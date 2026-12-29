# ==========================================
# 檔名: vitals_only_triage.py
# 用途: 院前「純生命徵象模式 (Vitals-Only Mode)」推論後端、三層聯動 12 導程 ECG 補測觸發引擎與低飽和臨床 UI 元件
# 架構設計:
#   1. 後端推論: 載入 5-Fold XGB_NoNaN (中位數折內補值，避免 MNAR 缺失捷徑膨脹) + OOF 校準參數 + OOF 90% 敏感度錨定 T_low
#   2. 三層聯動觸發規則:
#        Layer 1: 模型 DCA 灰區 (T_low <= p < T_DCA) 與高風險區 (p >= T_DCA) + 關鍵體徵缺漏 >= 2 項不確定性觸發
#        Layer 2: 臨床紅旗硬規則 (數值紅旗 Hard Override + 主訴／症狀快選紅旗 + 高齡邊界交互條件)
#        Layer 3: 重大外傷優先降級 (Load-and-Go Guard) + 單次暫緩補測與原因紀錄 (Audit Log / Feasibility)
#   3. 視覺設計: 低飽和莫蘭迪四階色票 (#6E8B74 / #C88A36 / #B3544D / #5C768D)，3 秒內可掃讀，呈現具體觸發理由，絕無過度保證字眼
# ==========================================
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import streamlit as st

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except Exception:
    xgb = None
    HAS_XGBOOST = False


# 低飽和莫蘭迪臨床色票（救護車夜間照明防視覺疲勞）
VO_COLOR_L0 = "#6E8B74"        # 莫蘭迪鼠尾草綠
VO_BG_L0 = "#F3F5F4"           # 淺灰底
VO_COLOR_L1 = "#C88A36"        # 低飽和琥珀橘黃
VO_BG_L1 = "#FBF6EC"           # 暖米底
VO_COLOR_L2 = "#B3544D"        # 莫蘭迪磚紅
VO_BG_L2 = "#FAF2F0"           # 淺陶底
VO_COLOR_TRAUMA = "#5C768D"    # 岩灰藍 (創傷優先降級)
VO_BG_TRAUMA = "#F2F5F7"       # 淺灰底

# 核心 24h 急性任務索引 (與 app_prehospital_cdss.py 同步)
ACUTE_COMPOSITE_INDICES = [0, 1, 2, 3, 4, 5, 6, 8]
# 心因性／血流動力學不穩／心跳停止核心觸發終點 (T03 升壓劑, T04 強心劑, T06 心搏停止, T09 1天內死亡)
CARDIAC_HEMODYNAMIC_INDICES = [2, 3, 5, 8]

SHORT_TASK_ZH = {
    0: "嚴重低血氧",
    1: "ECMO",
    2: "血管升壓素",
    3: "強心劑",
    4: "機械呼吸",
    5: "心搏停止",
    6: "24h入ICU",
    7: "ICU住院",
    8: "1天內死亡",
    9: "7天內死亡",
    10: "28天內死亡",
    11: "90天內死亡",
    12: "180天內死亡",
    13: "365天內死亡",
    14: "住院死亡",
}
SHORT_TASK_EN = {
    0: "Hypoxemia",
    1: "ECMO",
    2: "Vasopressors",
    3: "Inotropes",
    4: "Mech. Vent.",
    5: "Cardiac Arrest",
    6: "ICU 24h",
    7: "ICU Stay",
    8: "1d Mortality",
    9: "7d Mortality",
    10: "28d Mortality",
    11: "90d Mortality",
    12: "180d Mortality",
    13: "365d Mortality",
    14: "In-Hosp Mort",
}

SYMPTOM_RED_FLAGS = [
    (
        "chest_pain",
        "胸痛／胸悶／壓迫感（含放射至下巴／左肩／上背）",
        "Chest pain / pressure (or jaw / left shoulder / upper back radiation)",
        "主訴胸痛／胸悶",
        "Chest pain / pressure",
    ),
    (
        "dyspnea_diaphoresis",
        "突發性呼吸困難、無明確誘因之冒冷汗（盜汗）",
        "Sudden dyspnea or unexplained diaphoresis (cold sweats)",
        "突發喘／冒冷汗",
        "Sudden dyspnea / diaphoresis",
    ),
    (
        "syncope_palpitation",
        "昏厥（Syncope）、近昏厥或突發性心悸",
        "Syncope, presyncope, or sudden palpitations",
        "昏厥／突發心悸",
        "Syncope / palpitations",
    ),
    (
        "atypical_acs",
        "高風險族群（≥65歲／糖尿病／女性）不明原因上腹痛、噁心嘔吐伴極度倦怠",
        "High-risk group (≥65y / DM / female) unexplained epigastric pain, nausea/vomiting + severe fatigue",
        "高風險非典型 ACS 症狀",
        "High-risk atypical ACS",
    ),
]

DEFER_REASONS = [
    ("short_eta", "路程短於 5 分鐘", "Transport ETA < 5 min"),
    ("trauma_priority", "創傷優先處置（Load-and-Go）", "Trauma / Load-and-Go priority"),
    ("agitation_refusal", "病患躁動／拒測", "Patient agitation / refusal"),
    ("crew_space_limit", "現場人力或車內空間受限", "Limited crew or ambulance space"),
    ("other", "其他現場因素", "Other operational constraint"),
]


def _tr(zh: str, en: str, lang: Optional[str] = None) -> str:
    cur_l = lang if lang is not None else st.session_state.get("cdss_lang", "zh")
    return zh if cur_l == "zh" else en


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _apply_monotonicity(probs: np.ndarray) -> np.ndarray:
    is_1d = (probs.ndim == 1)
    out = np.atleast_2d(np.copy(probs)).astype(np.float32)
    if out.shape[1] >= 15:
        out[:, 8:14] = np.maximum.accumulate(out[:, 8:14], axis=1)
        out[:, 7] = np.maximum(out[:, 7], out[:, 6])
    return out[0] if is_1d else out


def _apply_composite_cal(probs_1d: np.ndarray, comp_temp: float, comp_bias: float) -> float:
    sub = np.clip(np.asarray(probs_1d, dtype=np.float64)[ACUTE_COMPOSITE_INDICES], 1e-6, 1.0 - 1e-6)
    ru = float(np.clip(1.0 - np.prod(1.0 - sub), 1e-6, 1.0 - 1e-6))
    lg = float(np.log(ru / (1.0 - ru)))
    return float(_sigmoid_np(np.array([lg / float(comp_temp) + float(comp_bias)], dtype=np.float64))[0])


@st.cache_resource(show_spinner=False)
def load_vitals_only_xgb_bundle(model_dir_str: str, mtime_sig: float = 0.0) -> dict:
    """載入 5-Fold XGB_NoNaN 純生命徵象模型套件與 OOF 90% 敏感度錨點。"""
    _ = mtime_sig
    model_dir = Path(model_dir_str)
    vo_dir = model_dir / "vitals_only_xgb_nonan_v4_3"
    art_path = vo_dir / "vitals_only_xgb_nonan_artifacts_v4_3.npz"
    meta_path = vo_dir / "vitals_only_xgb_nonan_meta_v4_3.json"
    boosters_dir = vo_dir / "boosters"

    out = {
        "available": False,
        "has_live_boosters": False,
        "source": "unavailable",
        "n_folds": 5,
        "num_tasks": 15,
        "boosters": [],
        "error": None,
    }

    if art_path.exists():
        try:
            z = np.load(art_path, allow_pickle=True)
            meta = {}
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)

            n_folds = int(meta.get("n_folds", z["fold_medians"].shape[0]))
            num_tasks = int(meta.get("num_tasks", len(z["final_temps"])))
            out.update({
                "available": True,
                "source": "xgb_nonan_bundle",
                "n_folds": n_folds,
                "num_tasks": num_tasks,
                "feature_names": [str(x) for x in z["feature_names"].tolist()],
                "fold_medians": z["fold_medians"].astype(np.float32),
                "const_fallback_logits": z["const_fallback_logits"].astype(np.float32),
                "final_temps": z["final_temps"].astype(np.float32),
                "final_biases": z["final_biases"].astype(np.float32),
                "comp_temp": float(z["comp_temp"].item()),
                "comp_bias": float(z["comp_bias"].item()),
                "t_low_90": z["t_low_90"].astype(np.float32),
                "t_low_95": z["t_low_95"].astype(np.float32),
                "t_low_90_npv": z["t_low_90_npv"].astype(np.float32),
                "t_low_95_npv": z["t_low_95_npv"].astype(np.float32),
                "comp_t_low_90": float(z["comp_t_low_90"].item()),
                "comp_t_low_95": float(z["comp_t_low_95"].item()),
                "comp_t_low_90_npv": float(z["comp_t_low_90_npv"].item()),
                "oof_task_sorted": z["oof_task_sorted"].astype(np.float32),
                "oof_comp_sorted": z["oof_comp_sorted"].astype(np.float32),
                "test_probs_cal": z["test_probs_cal"].astype(np.float32),
                "test_comp_probs": z["test_comp_probs"].astype(np.float32),
                "test_aucs": z["test_aucs"].astype(np.float32),
                "test_aps": z["test_aps"].astype(np.float32),
                "comp_test_auc": float(z["comp_test_auc"].item()),
                "comp_test_ap": float(z["comp_test_ap"].item()),
                "meta": meta,
            })

            if HAS_XGBOOST and boosters_dir.exists():
                boosters = []
                all_loaded = True
                for f_idx in range(n_folds):
                    fold_models = []
                    for t_i in range(num_tasks):
                        ubj_path = boosters_dir / f"fold{f_idx + 1}_task{t_i + 1:02d}.ubj"
                        if ubj_path.exists():
                            b = xgb.Booster()
                            b.load_model(str(ubj_path))
                            fold_models.append(b)
                        elif np.isfinite(out["const_fallback_logits"][f_idx, t_i]):
                            fold_models.append(None)
                        else:
                            all_loaded = False
                            fold_models.append(None)
                    boosters.append(fold_models)
                out["boosters"] = boosters
                out["has_live_boosters"] = bool(all_loaded)
            return out
        except Exception as exc:
            out["error"] = str(exc)

    # Fallback: 讀取既有 baseline_xgb_preds_v4_3.npz 供靜態查表
    base_npz = model_dir / "baselines" / "baseline_xgb_preds_v4_3.npz"
    if base_npz.exists():
        try:
            zb = np.load(base_npz, allow_pickle=True)
            if "test_r0_probs_xgb_nonan" in zb and "oof_probs_xgb_nonan" in zb:
                oof_p = zb["oof_probs_xgb_nonan"].astype(np.float32)
                te_p = zb["test_r0_probs_xgb_nonan"].astype(np.float32)
                te_comp = zb["test_comp_r0_xgb_nonan"].astype(np.float32) if "test_comp_r0_xgb_nonan" in zb else None
                out.update({
                    "available": True,
                    "has_live_boosters": False,
                    "source": "baseline_npz_lookup_only",
                    "feature_names": [str(x) for x in zb["feature_names"].tolist()] if "feature_names" in zb else [],
                    "oof_task_sorted": np.sort(oof_p, axis=0),
                    "oof_comp_sorted": None,
                    "test_probs_cal": te_p,
                    "test_comp_probs": te_comp,
                    "t_low_90": np.full(15, np.nan, dtype=np.float32),
                    "t_low_95": np.full(15, np.nan, dtype=np.float32),
                    "comp_t_low_90": float("nan"),
                    "comp_t_low_95": float("nan"),
                    "test_aucs": np.full(15, np.nan, dtype=np.float32),
                    "comp_test_auc": float("nan"),
                    "comp_test_ap": float("nan"),
                })
        except Exception as exc:
            out["error"] = str(exc)

    return out


def build_vitals_only_feature_vector(
    demo_cont_vec: np.ndarray,
    clin_cat_vec: np.ndarray,
    clin_cont_full_vec: np.ndarray,
    schema: dict,
    derived_names: list,
) -> np.ndarray:
    """組合與 XGB_NoNaN 訓練 100% 同步的 13 維院前表格向量。"""
    parts = []
    demo_cont_names = list(schema.get("demo_cont_features", []))
    if len(demo_cont_names) > 0:
        parts.append(np.asarray(demo_cont_vec[:len(demo_cont_names)], dtype=np.float32))

    all_clin_cat_names = list(schema.get("clin_cat_features", []))
    for i, name in enumerate(all_clin_cat_names):
        if name.startswith("vitals_acuity"):
            continue
        v = float(clin_cat_vec[i]) if i < len(clin_cat_vec) else np.nan
        parts.append(np.array([v], dtype=np.float32))

    raw_k = int(schema["clin_cont_raw_count"])
    n_keep = raw_k + len(derived_names)
    parts.append(np.asarray(clin_cont_full_vec[:n_keep], dtype=np.float32))
    return np.concatenate(parts, axis=0).astype(np.float32)


def run_vitals_only_xgb_inference(
    bundle: dict,
    x_vec: np.ndarray,
    selected_test_row: Optional[int] = None,
    enforce_monotonicity: bool = True,
) -> dict:
    """
    對單筆病患執行 5-Fold XGB_NoNaN 即時推論 (支援手動微調數值)。
    若未載入即時 Booster 權重，退回查表 test_probs_cal。
    """
    num_tasks = int(bundle.get("num_tasks", 15))
    n_folds = int(bundle.get("n_folds", 5))

    if bundle.get("has_live_boosters", False) and HAS_XGBOOST:
        fold_medians = bundle["fold_medians"]
        const_lg = bundle["const_fallback_logits"]
        temps = bundle["final_temps"]
        biases = bundle["final_biases"]
        boosters = bundle["boosters"]

        fold_probs_list = []
        for f_idx in range(n_folds):
            xf = np.asarray(x_vec, dtype=np.float32).copy()
            nan_m = np.isnan(xf)
            if np.any(nan_m):
                xf[nan_m] = fold_medians[f_idx][nan_m]
            dmat = xgb.DMatrix(xf.reshape(1, -1))
            raw_lg = np.zeros(num_tasks, dtype=np.float32)
            for t_i in range(num_tasks):
                b = boosters[f_idx][t_i]
                if b is not None:
                    best_it = getattr(b, "best_iteration", None)
                    if best_it is not None and int(best_it) >= 0:
                        raw_lg[t_i] = float(
                            b.predict(dmat, output_margin=True, iteration_range=(0, int(best_it) + 1))[0]
                        )
                    else:
                        raw_lg[t_i] = float(b.predict(dmat, output_margin=True)[0])
                elif np.isfinite(const_lg[f_idx, t_i]):
                    raw_lg[t_i] = float(const_lg[f_idx, t_i])
                else:
                    raw_lg[t_i] = -4.0
            cal_lg = raw_lg / temps + biases
            p_f = _sigmoid_np(cal_lg).astype(np.float32)
            if enforce_monotonicity:
                p_f = _apply_monotonicity(p_f)
            fold_probs_list.append(p_f)

        fold_probs = np.stack(fold_probs_list, axis=0)
        mean_prob = np.mean(fold_probs, axis=0).astype(np.float32)
        if enforce_monotonicity:
            mean_prob = _apply_monotonicity(mean_prob)
        std_prob = np.std(fold_probs, axis=0).astype(np.float32)

        comp_t = float(bundle["comp_temp"])
        comp_b = float(bundle["comp_bias"])
        comp_prob = _apply_composite_cal(mean_prob, comp_t, comp_b)
        fold_comp_probs = np.array(
            [_apply_composite_cal(fold_probs[k], comp_t, comp_b) for k in range(n_folds)],
            dtype=np.float32,
        )
        comp_prob_std = float(np.std(fold_comp_probs))

        return {
            "mean_prob": mean_prob,
            "std_prob": std_prob,
            "fold_probs": fold_probs,
            "comp_prob": comp_prob,
            "fold_comp_probs": fold_comp_probs,
            "comp_prob_std": comp_prob_std,
            "used_live_inference": True,
        }

    # Lookup fallback
    if (
        bundle.get("test_probs_cal") is not None
        and selected_test_row is not None
        and 0 <= selected_test_row < len(bundle["test_probs_cal"])
    ):
        mean_prob = bundle["test_probs_cal"][selected_test_row].astype(np.float32)
        comp_prob = (
            float(bundle["test_comp_probs"][selected_test_row])
            if bundle.get("test_comp_probs") is not None
            else float(1.0 - np.prod(1.0 - np.clip(mean_prob[ACUTE_COMPOSITE_INDICES], 1e-6, 1.0 - 1e-6)))
        )
        fold_probs = np.repeat(mean_prob[None, :], n_folds, axis=0)
        return {
            "mean_prob": mean_prob,
            "std_prob": np.zeros(num_tasks, dtype=np.float32),
            "fold_probs": fold_probs,
            "comp_prob": comp_prob,
            "fold_comp_probs": np.full(n_folds, comp_prob, dtype=np.float32),
            "comp_prob_std": 0.0,
            "used_live_inference": False,
        }

    raise RuntimeError("Vitals-Only XGBoost bundle is unavailable.")


def extract_raw_vitals_dict(
    demo_cont_vec: np.ndarray,
    clin_cont_full_vec: np.ndarray,
    schema: dict,
    derived_names: list,
) -> dict:
    """從原始連續特徵萃取 HR、SBP、DBP、SpO2、RR、Temp、Glucose、Age、SI、MAP。"""
    orig_raw_k = int(schema["clin_cont_raw_count"])
    all_names = list(schema["clin_cont_features"][:orig_raw_k]) + list(derived_names)

    def _get(prefix: str) -> float:
        for idx, nm in enumerate(all_names):
            if nm.startswith(prefix) and idx < len(clin_cont_full_vec):
                v = float(clin_cont_full_vec[idx])
                return v if np.isfinite(v) else float("nan")
        return float("nan")

    hr = _get("vitals_heartrate")
    sbp = _get("vitals_sbp")
    dbp = _get("vitals_dbp")
    spo2 = _get("vitals_o2sat")
    rr = _get("vitals_resprate")
    temp = _get("vitals_temperature")
    glucose = _get("labvalues_glucose")
    si = _get("derived_shock_index")
    if (not np.isfinite(si)) and np.isfinite(hr) and np.isfinite(sbp) and sbp > 20.0:
        si = float(hr / sbp)
    map_v = _get("derived_map")
    if (not np.isfinite(map_v)) and np.isfinite(sbp) and np.isfinite(dbp):
        map_v = float((sbp + 2.0 * dbp) / 3.0)
    age = float(demo_cont_vec[0]) if (demo_cont_vec is not None and len(demo_cont_vec) > 0 and np.isfinite(demo_cont_vec[0])) else float("nan")

    return {
        "age": age,
        "hr": hr,
        "sbp": sbp,
        "dbp": dbp,
        "spo2": spo2,
        "rr": rr,
        "temp": temp,
        "glucose": glucose,
        "shock_index": si,
        "map": map_v,
    }


def evaluate_vitals_only_ecg_trigger(
    vitals: dict,
    mean_prob: np.ndarray,
    comp_prob: float,
    dca_th_high: np.ndarray,
    comp_th_dca: float,
    t_low_90: Optional[np.ndarray],
    t_low_95: Optional[np.ndarray],
    comp_t_low_90: float,
    comp_t_low_95: float,
    t_low_mode: str = "OOF_90",          # "OOF_90" | "OOF_95" | "HALF_DCA"
    endpoint_scope: str = "CARDIAC_CORE", # "CARDIAC_CORE" | "ALL_ACUTE8"
    gcs_status: str = "UNENTERED",       # "UNENTERED" | "MISSING" | "VALUE"
    gcs_value: Optional[int] = None,
    known_chronic_lung: bool = False,
    symptom_flags: Optional[dict] = None,
    load_and_go_trauma: bool = False,
    lang: str = "zh",
) -> dict:
    """
    三層聯動院前 12 導程 ECG 補測觸發引擎：
      Layer 1: 模型 DCA 灰區 (T_low <= p < T_DCA) 與高風險 (p >= T_DCA) + 關鍵生命徵象缺漏 >= 2 項
      Layer 2: 臨床紅旗硬規則 (純數值紅旗 Hard Override + 主訴快選紅旗 + 高齡邊界條件)
      Layer 3: 重大外傷優先降級 (Load-and-Go Guard)
    回傳結構化決策結果 (raw_level, effective_tier, reason_chips, detail_rows, t_low_vec, ...)。
    """
    symptom_flags = symptom_flags or {}

    hr = vitals.get("hr", float("nan"))
    sbp = vitals.get("sbp", float("nan"))
    spo2 = vitals.get("spo2", float("nan"))
    rr = vitals.get("rr", float("nan"))
    temp = vitals.get("temp", float("nan"))
    age = vitals.get("age", float("nan"))
    si = vitals.get("shock_index", float("nan"))
    map_v = vitals.get("map", float("nan"))

    # ---------- 1) 計算各終點 T_low 與模型分區 ----------
    t_low_vec = np.zeros(len(dca_th_high), dtype=np.float32)
    for t_i in range(len(dca_th_high)):
        t_dca = float(dca_th_high[t_i])
        if t_low_mode == "OOF_90" and t_low_90 is not None and np.isfinite(t_low_90[t_i]):
            raw_tl = float(t_low_90[t_i])
        elif t_low_mode == "OOF_95" and t_low_95 is not None and np.isfinite(t_low_95[t_i]):
            raw_tl = float(t_low_95[t_i])
        else:
            raw_tl = 0.5 * t_dca
        t_low_vec[t_i] = float(np.clip(min(raw_tl, t_dca * 0.95), 1e-5, t_dca * 0.95))

    if t_low_mode == "OOF_90" and np.isfinite(comp_t_low_90):
        comp_t_low = float(np.clip(min(comp_t_low_90, comp_th_dca * 0.95), 1e-4, comp_th_dca * 0.95))
    elif t_low_mode == "OOF_95" and np.isfinite(comp_t_low_95):
        comp_t_low = float(np.clip(min(comp_t_low_95, comp_th_dca * 0.95), 1e-4, comp_th_dca * 0.95))
    else:
        comp_t_low = float(np.clip(0.5 * comp_th_dca, 1e-4, comp_th_dca * 0.95))

    watch_indices = CARDIAC_HEMODYNAMIC_INDICES if endpoint_scope == "CARDIAC_CORE" else ACUTE_COMPOSITE_INDICES

    model_high_endpoints = []
    model_grey_endpoints = []
    endpoint_audit_rows = []

    # 24h 複合終點
    comp_zone = "HIGH" if comp_prob >= comp_th_dca else ("GREY" if comp_prob >= comp_t_low else "LOW")
    if comp_zone == "HIGH":
        model_high_endpoints.append(_tr("24h 複合急重症", "24h Acute Composite", lang))
    elif comp_zone == "GREY":
        model_grey_endpoints.append(_tr("24h 複合急重症", "24h Acute Composite", lang))
    endpoint_audit_rows.append({
        "endpoint": _tr("24h 急重症複合", "24h Composite", lang),
        "prob": float(comp_prob),
        "t_low": float(comp_t_low),
        "t_dca": float(comp_th_dca),
        "zone": comp_zone,
    })

    for t_i in watch_indices:
        p_val = float(mean_prob[t_i])
        td = float(dca_th_high[t_i])
        tl = float(t_low_vec[t_i])
        zn = "HIGH" if p_val >= td else ("GREY" if p_val >= tl else "LOW")
        t_lbl = SHORT_TASK_ZH[t_i] if lang == "zh" else SHORT_TASK_EN[t_i]
        if zn == "HIGH":
            model_high_endpoints.append(t_lbl)
        elif zn == "GREY":
            model_grey_endpoints.append(t_lbl)
        endpoint_audit_rows.append({
            "endpoint": f"T{t_i + 1:02d} {t_lbl}",
            "prob": p_val,
            "t_low": tl,
            "t_dca": td,
            "zone": zn,
        })

    # ---------- 2) 關鍵生命徵象缺漏觸發 (>= 2 項 -> 灰區) ----------
    missing_key_labels = []
    if not np.isfinite(hr):
        missing_key_labels.append(_tr("心率", "HR", lang))
    if not np.isfinite(sbp):
        missing_key_labels.append(_tr("血壓", "SBP", lang))
    if not np.isfinite(spo2):
        missing_key_labels.append("SpO₂")
    if not np.isfinite(rr):
        missing_key_labels.append(_tr("呼吸速率", "RR", lang))
    if gcs_status == "MISSING":
        missing_key_labels.append("GCS")
    missing_trigger = (len(missing_key_labels) >= 2)

    # ---------- 3) 臨床紅旗硬規則 (Hard Override -> Level 2) ----------
    hard_red_chips = []
    hard_red_details = []
    febrile_tachy_note = None
    is_fever = bool(np.isfinite(temp) and temp >= 38.0)

    # (a) 心率極端異常
    if np.isfinite(hr) and hr < 50.0:
        hard_red_chips.append(_tr(f"顯著心搏過緩 HR {hr:.0f}", f"Bradycardia HR {hr:.0f}", lang))
        hard_red_details.append(_tr(f"心率 {hr:.0f} bpm < 50（顯著心搏過緩）", f"HR {hr:.0f} bpm < 50 (significant bradycardia)", lang))
    elif np.isfinite(hr) and hr >= 120.0:
        if not is_fever:
            hard_red_chips.append(_tr(f"非發燒心搏過速 HR {hr:.0f}", f"Non-febrile Tachy HR {hr:.0f}", lang))
            hard_red_details.append(_tr(f"心率 {hr:.0f} bpm ≥ 120 且無明顯發燒", f"HR {hr:.0f} bpm ≥ 120 without documented fever", lang))
        else:
            febrile_tachy_note = _tr(
                f"心率 {hr:.0f} bpm 合併發燒（體溫 {temp:.1f}°C ≥ 38.0°C），不單獨觸發非發燒性心搏過速紅旗，仍計入休克指數與模型評估。",
                f"HR {hr:.0f} bpm with fever ({temp:.1f}°C ≥ 38.0°C): excluded from non-febrile tachycardia override, still evaluated via Shock Index & model.",
                lang,
            )

    # (b) 休克或低灌流徵象
    if np.isfinite(sbp) and sbp < 90.0:
        hard_red_chips.append(_tr(f"低血壓 SBP {sbp:.0f}", f"Hypotension SBP {sbp:.0f}", lang))
        hard_red_details.append(_tr(f"收縮壓 {sbp:.0f} mmHg < 90（低灌流警示）", f"SBP {sbp:.0f} mmHg < 90 (hypoperfusion alert)", lang))
    if np.isfinite(si) and si >= 0.9:
        hard_red_chips.append(_tr(f"休克指數 ≥ 0.9 ({si:.2f})", f"Shock Index ≥ 0.9 ({si:.2f})", lang))
        hard_red_details.append(_tr(f"休克指數 SI = {si:.2f} ≥ 0.9（隱性休克紅旗）", f"Shock Index SI = {si:.2f} ≥ 0.9 (occult shock flag)", lang))

    # (c) 低血氧
    if np.isfinite(spo2) and 10.0 < spo2 < 92.0 and (not known_chronic_lung):
        hard_red_chips.append(_tr(f"低血氧 SpO₂ {spo2:.0f}%", f"Hypoxemia SpO₂ {spo2:.0f}%", lang))
        hard_red_details.append(_tr(f"血氧 SpO₂ = {spo2:.0f}% < 92%（無已知慢性肺病基準）", f"SpO₂ = {spo2:.0f}% < 92% (no known chronic lung baseline)", lang))

    # (d) 意識改變 GCS < 15 合併心率或血壓邊界異常
    if gcs_status == "VALUE" and gcs_value is not None and gcs_value < 15:
        borderline_circ = (
            (np.isfinite(hr) and (hr < 60.0 or hr >= 100.0))
            or (np.isfinite(sbp) and (sbp < 100.0 or sbp >= 180.0))
            or (np.isfinite(map_v) and map_v < 70.0)
        )
        if borderline_circ:
            hard_red_chips.append(_tr(f"意識改變 GCS {gcs_value} 伴循環異常", f"Altered GCS {gcs_value} + HR/BP", lang))
            hard_red_details.append(_tr(
                f"GCS = {gcs_value} (<15) 合併心率或血壓邊界異常",
                f"GCS = {gcs_value} (<15) with borderline HR or BP",
                lang,
            ))

    # (e) 主訴／症狀紅旗
    for key, _, _, chip_zh, chip_en in SYMPTOM_RED_FLAGS:
        if symptom_flags.get(key, False):
            hard_red_chips.append(_tr(chip_zh, chip_en, lang))
            hard_red_details.append(_tr(f"EMT 快選主訴紅旗：{chip_zh}", f"EMT symptom red flag: {chip_en}", lang))

    # ---------- 4) 高齡邊界交互條件 (Age >= 65 + 輕度異常 -> Level 1 灰區建議補測) ----------
    elderly_borderline_chips = []
    elderly_borderline_details = []
    if np.isfinite(age) and age >= 65.0:
        if np.isfinite(hr) and hr >= 100.0:
            elderly_borderline_chips.append(_tr("高齡伴邊界心率", "Age ≥65 + HR ≥100", lang))
            elderly_borderline_details.append(_tr(f"年齡 {age:.0f} 歲 (≥65) 伴心率 {hr:.0f} bpm (≥100)", f"Age {age:.0f} (≥65) with HR {hr:.0f} bpm (≥100)", lang))
        if np.isfinite(sbp) and 90.0 <= sbp <= 100.0:
            elderly_borderline_chips.append(_tr("高齡伴邊界血壓", "Age ≥65 + SBP 90–100", lang))
            elderly_borderline_details.append(_tr(f"年齡 {age:.0f} 歲 (≥65) 伴收縮壓 {sbp:.0f} mmHg (90–100)", f"Age {age:.0f} (≥65) with SBP {sbp:.0f} mmHg (90–100)", lang))
        if np.isfinite(rr) and rr >= 22.0:
            elderly_borderline_chips.append(_tr("高齡伴呼吸偏快", "Age ≥65 + RR ≥22", lang))
            elderly_borderline_details.append(_tr(f"年齡 {age:.0f} 歲 (≥65) 伴呼吸速率 {rr:.0f}/min (≥22)", f"Age {age:.0f} (≥65) with RR {rr:.0f}/min (≥22)", lang))

    # ---------- 5) 綜合分級與動態理由標籤組裝 ----------
    level2_model_hit = len(model_high_endpoints) > 0
    level2_redflag_hit = len(hard_red_chips) > 0
    level1_grey_hit = len(model_grey_endpoints) > 0
    level1_elderly_hit = len(elderly_borderline_chips) > 0

    if level2_redflag_hit or level2_model_hit:
        raw_level = 2
    elif level1_grey_hit or level1_elderly_hit or missing_trigger:
        raw_level = 1
    else:
        raw_level = 0

    # 組裝簡短理由晶片 (1–3 個優先呈現，不黑箱)
    reason_chips = []
    if load_and_go_trauma and raw_level >= 1:
        reason_chips.append(_tr("重大外傷模式", "Major Trauma Guard", lang))

    for c in hard_red_chips:
        if c not in reason_chips:
            reason_chips.append(c)

    if level2_model_hit:
        top_ep = "／".join(model_high_endpoints[:2]) if lang == "zh" else " / ".join(model_high_endpoints[:2])
        reason_chips.append(_tr(f"{top_ep}高於 DCA 閾值", f"{top_ep} ≥ DCA Threshold", lang))
    elif level1_grey_hit:
        top_ep = "／".join(model_grey_endpoints[:2]) if lang == "zh" else " / ".join(model_grey_endpoints[:2])
        reason_chips.append(_tr(f"模型風險接近警戒線（{top_ep}）", f"Grey-zone risk ({top_ep})", lang))

    for c in elderly_borderline_chips:
        if c not in reason_chips:
            reason_chips.append(c)

    if missing_trigger:
        miss_join = "／".join(missing_key_labels[:2]) if lang == "zh" else "/".join(missing_key_labels[:2])
        suffix = f" +{len(missing_key_labels) - 2}" if len(missing_key_labels) > 2 else ""
        reason_chips.append(_tr(f"{miss_join}{suffix}欄位未測得", f"Missing {miss_join}{suffix}", lang))

    effective_tier = "TRAUMA_DOWNGRADED" if (load_and_go_trauma and raw_level >= 1) else f"LEVEL_{raw_level}"

    return {
        "raw_level": raw_level,
        "effective_tier": effective_tier,
        "reason_chips": reason_chips,
        "hard_red_chips": hard_red_chips,
        "hard_red_details": hard_red_details,
        "elderly_borderline_details": elderly_borderline_details,
        "model_high_endpoints": model_high_endpoints,
        "model_grey_endpoints": model_grey_endpoints,
        "missing_key_labels": missing_key_labels,
        "missing_trigger": missing_trigger,
        "febrile_tachy_note": febrile_tachy_note,
        "t_low_vec": t_low_vec,
        "comp_t_low": comp_t_low,
        "endpoint_audit_rows": endpoint_audit_rows,
    }


def _render_html(html: str) -> None:
    """去除每行縮排與空行後輸出至 st.markdown，避免 CommonMark 將空行後的縮排 HTML 誤判為程式碼區塊。"""
    clean_html = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(clean_html, unsafe_allow_html=True)


def _render_reason_chips_html(chips: list[str], accent: str, max_show: int = 3) -> str:
    if not chips:
        return ""
    shown = chips[:max_show]
    extra = len(chips) - len(shown)
    parts = [
        (
            f"<span style='display:inline-block; background-color: rgba(255,255,255,0.85); "
            f"border: 1px solid {accent}; color: {accent}; font-weight: 700; "
            f"font-size: 0.84rem; padding: 2px 10px; border-radius: 999px; margin: 2px 6px 4px 0;'>"
            f"[{c}]</span>"
        )
        for c in shown
    ]
    if extra > 0:
        parts.append(
            f"<span style='display:inline-block; background-color: rgba(255,255,255,0.7); "
            f"border: 1px dashed {accent}; color: {accent}; font-weight: 600; "
            f"font-size: 0.80rem; padding: 2px 8px; border-radius: 999px; margin: 2px 6px 4px 0;'>"
            f"+{extra}</span>"
        )
    return "<div style='margin: 6px 0 8px 0;'>" + "".join(parts) + "</div>"


def render_vitals_only_persistent_header(
    on_import_ecg: Callable[[], None],
    lang: str = "zh",
    used_live_inference: bool = True,
):
    """所有層級常駐的頂部模式徽章＋右側 [＋ 匯入 12 導程 ECG] 一鍵升級按鈕。"""
    c_badge, c_btn = st.columns([3.3, 1.35], vertical_alignment="center")
    with c_badge:
        engine_note = (
            _tr("XGB_NoNaN 5-Fold 即時推論", "XGB_NoNaN 5-Fold Live", lang)
            if used_live_inference
            else _tr("XGB_NoNaN 離線查表", "XGB_NoNaN Lookup", lang)
        )
        _render_html(
            f"""
            <div style="background-color:#EEF2F5; border:1px solid #C6D1DC; border-left:5px solid #4A6FA5;
                        border-radius:8px; padding:10px 14px; font-size:0.92rem; color:#243447;">
                <span style="display:inline-block; background:#4A6FA5; color:#FFFFFF; font-weight:700;
                             font-size:0.80rem; padding:2px 9px; border-radius:4px; margin-right:8px;">
                    {_tr('模式：僅生命徵象初評 (Vitals-Only)', 'Mode: Vitals-Only Initial Triage', lang)}
                </span>
                <span>
                    {_tr('點擊右側 <strong>[＋ 匯入 12 導程 ECG]</strong> 可保留現有數值並即時升級為多模態評估。',
                         'Click <strong>[＋ Import 12-Lead ECG]</strong> to preserve current values and upgrade immediately to multimodal assessment.', lang)}
                </span>
                <span style="color:#5B6D80; font-size:0.80rem; margin-left:6px;">({engine_note})</span>
            </div>
            """
        )
    with c_btn:
        if st.button(
            _tr("＋ 匯入 12 導程 ECG", "＋ Import 12-Lead ECG", lang),
            type="primary",
            width="stretch",
            key="vo_top_import_ecg_btn",
        ):
            on_import_ecg()


def render_vitals_only_ecg_trigger_banner(
    trigger_res: dict,
    case_key: str,
    on_import_ecg: Callable[[], None],
    on_log_deferral: Callable[[str, str, str], None],
    lang: str = "zh",
):
    """
    渲染三級觸發矩陣＋創傷降級特例之低飽和莫蘭迪臨床橫幅，
    並內建「單次暫緩補測＋原因紀錄」反疲勞護欄。
    """
    tier = trigger_res["effective_tier"]
    chips = trigger_res["reason_chips"]

    defer_state_map = st.session_state.setdefault("v43_vo_deferred_cases", {})
    deferred_entry = defer_state_map.get(case_key)

    # 若此個案已點選「暫緩補測」，改呈現不阻斷之精簡已記錄條（仍隨時可補測匯入）
    if deferred_entry is not None and tier != "LEVEL_0":
        c_msg, c_act1, c_act2 = st.columns([3.0, 1.15, 0.85], vertical_alignment="center")
        with c_msg:
            _render_html(
                f"""
                <div style="background-color:#F4F5F6; border:1px solid #C9D1D9; border-left:5px solid {VO_COLOR_TRAUMA};
                            border-radius:8px; padding:10px 14px; margin:8px 0; color:#334155; font-size:0.90rem;">
                    <strong>{_tr('⏸️ 已記錄暫緩補測 12 導程 ECG', '⏸️ 12-Lead ECG Deferred (Logged)', lang)}</strong>
                    ｜{_tr('原因：', 'Reason: ', lang)}<code>{deferred_entry['reason_label']}</code>
                    ｜{_tr('時間：', 'Time: ', lang)}{deferred_entry['timestamp']}
                    <div style="font-size:0.82rem; color:#52606D; margin-top:3px;">
                        {_tr('原觸發層級：', 'Original Trigger: ', lang)}{deferred_entry['orig_tier']}
                        {_tr(' — 若病患症狀變化或車況穩定，可隨時點擊右側補測匯入。',
                             ' — Reassess and import 12-lead ECG anytime if symptoms change or transport stabilizes.', lang)}
                    </div>
                </div>
                """
            )
        with c_act1:
            if st.button(
                _tr("＋ 改為匯入 ECG", "＋ Import ECG Now", lang),
                type="secondary",
                width="stretch",
                key=f"vo_undefer_import_{case_key}",
            ):
                on_import_ecg()
        with c_act2:
            if st.button(
                _tr("恢復警示", "Restore", lang),
                width="stretch",
                key=f"vo_restore_banner_{case_key}",
            ):
                defer_state_map.pop(case_key, None)
                st.rerun()
        return

    # 依四階矩陣設定視覺配置與文案（嚴格避免「安全」「已排除心臟病」等過度保證用語）
    if tier == "LEVEL_0":
        accent, bg = VO_COLOR_L0, VO_BG_L0
        badge_txt = _tr("Level 0｜低風險初評", "Level 0 | Low-Risk Initial Screen", lang)
        title_txt = _tr("生命徵象初評未見顯著惡化特徵", "Initial Vital Signs Show No Prominent Deterioration Features", lang)
        body_txt = _tr(
            "<strong>盲區提醒：</strong>目前缺少心電圖資訊，無法排除早期心肌缺血或陣發性心律不整；"
            "若病患主訴胸悶、冒冷汗或症狀變化，請直接補測 12 導程心電圖。",
            "<strong>Blind-Spot Disclosure:</strong> Without ECG waveform data, early myocardial ischemia or paroxysmal arrhythmia cannot be ruled out; "
            "if chest discomfort, diaphoresis, or symptom change occurs, obtain a 12-lead ECG directly.",
            lang,
        )
        primary_lbl = None
        secondary_import_lbl = _tr("補測並匯入 12 導程 ECG", "Obtain & Import 12-Lead ECG", lang)
        defer_btn_lbl = None
    elif tier == "LEVEL_1":
        accent, bg = VO_COLOR_L1, VO_BG_L1
        badge_txt = _tr("Level 1｜灰區建議補測", "Level 1 | Grey-Zone ECG Recommended", lang)
        title_txt = _tr("評估落於風險灰區：建議補測 12 導程心電圖以精準分流", "Assessment in Risk Grey Zone: 12-Lead ECG Recommended for Accurate Triage", lang)
        body_txt = _tr(
            "單靠目前生命徵象無法明確區分低／高風險。若現場時間與人力允許，補做 12 導程心電圖可大幅提升心因性惡化辨識準確度。",
            "Vital signs alone cannot reliably separate low vs. high risk. If scene time and crew permit, acquiring a 12-lead ECG substantially improves cardiac deterioration discrimination.",
            lang,
        )
        primary_lbl = _tr("立即匯入 12 導程 ECG", "Import 12-Lead ECG Now", lang)
        secondary_import_lbl = None
        defer_btn_lbl = _tr("暫不施作（記錄原因）", "Defer ECG (Log Reason)", lang)
    elif tier == "LEVEL_2":
        accent, bg = VO_COLOR_L2, VO_BG_L2
        badge_txt = _tr("Level 2｜強烈建議補測與預警", "Level 2 | Strongly Recommend ECG & Pre-Alert", lang)
        title_txt = _tr("偵測到心因／惡化紅旗：強烈建議執行 12 導程心電圖", "Cardiac / Deterioration Red Flag Detected: 12-Lead ECG Strongly Recommended", lang)
        body_txt = _tr(
            "請以不延誤後送為原則，於現場或行車中完成 12 導程心電圖，並同步檢視是否需啟動院前急診預警。",
            "Without delaying transport, obtain a 12-lead ECG on scene or en route and evaluate pre-hospital ED pre-notification.",
            lang,
        )
        primary_lbl = _tr("匯入 12 導程 ECG 升級評估", "Import 12-Lead ECG & Upgrade", lang)
        secondary_import_lbl = None
        defer_btn_lbl = _tr("無法施作／優先後送", "Unable / Prioritize Transport", lang)
    else:  # TRAUMA_DOWNGRADED
        accent, bg = VO_COLOR_TRAUMA, VO_BG_TRAUMA
        badge_txt = _tr("創傷優先降級｜Load-and-Go 護欄", "Trauma Priority Downgrade | Load-and-Go Guard", lang)
        title_txt = _tr("創傷處置優先｜行車穩定後再評估是否補測心電圖", "Trauma Care Priority | Re-evaluate ECG Once Transport Stabilizes", lang)
        body_txt = _tr(
            "系統已偵測到生命徵象異常，但請優先維持氣道、止血與快速後送（Load-and-Go）；"
            "僅在車上人力餘裕或懷疑鈍性心臟損傷時再補做心電圖。",
            "Abnormal vital signs detected, but prioritize airway, hemorrhage control, and rapid transport (Load-and-Go); "
            "obtain an ECG en route only if crew bandwidth permits or blunt cardiac injury is suspected.",
            lang,
        )
        primary_lbl = None
        secondary_import_lbl = _tr("車上穩定後匯入 12 導程 ECG", "Import 12-Lead ECG En Route", lang)
        defer_btn_lbl = _tr("記錄優先後送（暫緩補測）", "Log Load-and-Go Deferral", lang)

    chips_html = _render_reason_chips_html(chips, accent=accent, max_show=3)
    pad_y = "11px 16px" if tier in ("LEVEL_0", "TRAUMA_DOWNGRADED") else "14px 18px"
    title_sz = "1.06rem" if tier in ("LEVEL_0", "TRAUMA_DOWNGRADED") else "1.18rem"

    _render_html(
        f"""
        <div style="border-left: 6px solid {accent}; background-color: {bg};
                    border-top: 1px solid rgba(0,0,0,0.06); border-right: 1px solid rgba(0,0,0,0.06);
                    border-bottom: 1px solid rgba(0,0,0,0.06);
                    padding: {pad_y}; border-radius: 8px; margin: 10px 0 8px 0;">
            <div style="font-size: 0.80rem; font-weight: 700; color: {accent}; letter-spacing: 0.4px; margin-bottom: 2px;">
                {badge_txt}
            </div>
            <div style="font-size: {title_sz}; font-weight: 800; color: #1F2933; margin-bottom: 4px;">
                {title_txt}
            </div>
            {chips_html}
            <div style="font-size: 0.91rem; color: #334155; line-height: 1.48;">
                {body_txt}
            </div>
        </div>
        """
    )

    # 行動按鈕列
    if tier == "LEVEL_0":
        c_sp, c_btn = st.columns([2.8, 1.4])
        with c_btn:
            if st.button(secondary_import_lbl, width="stretch", key=f"vo_l0_import_{case_key}"):
                on_import_ecg()
    else:
        c_act1, c_act2, c_sp = st.columns([1.45, 1.35, 1.4])
        with c_act1:
            btn_lbl = primary_lbl if primary_lbl is not None else secondary_import_lbl
            btn_type = "primary" if primary_lbl is not None else "secondary"
            if st.button(btn_lbl, type=btn_type, width="stretch", key=f"vo_banner_import_{case_key}"):
                on_import_ecg()
        with c_act2:
            defer_open_key = f"vo_defer_open_{case_key}"
            if st.button(defer_btn_lbl, width="stretch", key=f"vo_banner_defer_toggle_{case_key}"):
                st.session_state[defer_open_key] = not st.session_state.get(defer_open_key, False)

        if st.session_state.get(f"vo_defer_open_{case_key}", False):
            with st.container(border=True):
                st.caption(_tr(
                    "📝 記錄暫緩補測原因（單次降噪，同時累積院前真實世界可行性 Feasibility 數據）：",
                    "📝 Log ECG deferral reason (single-click suppression + prospective EMS feasibility logging):",
                    lang,
                ))
                d_col1, d_col2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
                with d_col1:
                    r_keys = [r[0] for r in DEFER_REASONS]
                    r_map = {r[0]: _tr(r[1], r[2], lang) for r in DEFER_REASONS}
                    default_r = "trauma_priority" if tier == "TRAUMA_DOWNGRADED" else r_keys[0]
                    sel_reason = st.selectbox(
                        _tr("暫緩原因", "Deferral Reason", lang),
                        options=r_keys,
                        index=r_keys.index(default_r),
                        format_func=lambda k: r_map[k],
                        key=f"vo_defer_reason_sel_{case_key}",
                    )
                with d_col2:
                    if st.button(
                        _tr("✓ 確認暫緩並記錄", "✓ Confirm & Log", lang),
                        width="stretch",
                        key=f"vo_defer_confirm_{case_key}",
                    ):
                        ts = time.strftime("%H:%M:%S")
                        reason_lbl = r_map[sel_reason]
                        defer_state_map[case_key] = {
                            "reason_code": sel_reason,
                            "reason_label": reason_lbl,
                            "orig_tier": tier,
                            "reasons": "; ".join(chips),
                            "timestamp": ts,
                        }
                        st.session_state[f"vo_defer_open_{case_key}"] = False
                        on_log_deferral(sel_reason, reason_lbl, tier)
                        st.rerun()

    if trigger_res.get("febrile_tachy_note"):
        st.caption(f"🌡️ {trigger_res['febrile_tachy_note']}")


def read_vitals_only_emt_state(case_key: str) -> dict:
    """從 st.session_state 預讀 EMT 單鍵快選狀態，讓三級觸發橫幅可置頂於 3 秒內掃讀並即時同步點擊。"""
    symptom_flags = {
        s_key: bool(st.session_state.get(f"vo_sym_{case_key}_{s_key}", False))
        for s_key, _, _, _, _ in SYMPTOM_RED_FLAGS
    }
    sel_gcs = str(st.session_state.get(f"vo_gcs_{case_key}", "UNENTERED"))
    if sel_gcs == "UNENTERED":
        gcs_status, gcs_val = "UNENTERED", None
    elif sel_gcs == "MISSING":
        gcs_status, gcs_val = "MISSING", None
    else:
        gcs_status = "VALUE"
        try:
            gcs_val = int(sel_gcs.split("-")[0])
        except ValueError:
            gcs_status, gcs_val = "UNENTERED", None

    return {
        "symptom_flags": symptom_flags,
        "gcs_status": gcs_status,
        "gcs_value": gcs_val,
        "known_chronic_lung": bool(st.session_state.get(f"vo_copd_{case_key}", False)),
        "load_and_go_trauma": bool(st.session_state.get(f"vo_load_and_go_{case_key}", False)),
    }


def render_vitals_only_emt_quick_inputs(
    case_key: str,
    vitals: dict,
    is_dataset_trauma: bool,
    is_female: bool = False,
    lang: str = "zh",
) -> dict:
    """
    渲染單鍵快選 EMT 現場臨床紅旗標籤、選填 GCS、已知慢性肺病基準、與重大外傷 Load-and-Go 護欄。
    所有欄位均為「不強制輸入」，3 秒內可單鍵點選完成。
    """
    age_v = vitals.get("age", float("nan"))
    high_risk_atypical_hint = bool((np.isfinite(age_v) and age_v >= 65.0) or is_female)

    with st.expander(
        _tr(
            "🩺 EMT 現場快選：主訴紅旗、GCS 與重大外傷優先護欄（選填，單鍵觸發）",
            "🩺 EMT Quick-Select: Symptom Red Flags, Optional GCS & Load-and-Go Trauma Guard",
            lang,
        ),
        expanded=True,
    ):
        col_sym, col_guard = st.columns([2.25, 1.35])

        symptom_flags = {}
        with col_sym:
            st.markdown(
                f"<div style='font-size:0.86rem; font-weight:700; color:#334155; margin-bottom:4px;'>"
                f"{_tr('🚩 主訴／症狀紅旗（點選任一項立即升級 Level 2 強烈建議補測）', '🚩 Symptom Red Flags (Any selection triggers Level 2 Hard Override)', lang)}"
                f"</div>",
                unsafe_allow_html=True,
            )
            sc1, sc2 = st.columns(2)
            for idx, (s_key, lbl_zh, lbl_en, _, _) in enumerate(SYMPTOM_RED_FLAGS):
                target_col = sc1 if (idx % 2 == 0) else sc2
                with target_col:
                    lbl_txt = _tr(lbl_zh, lbl_en, lang)
                    if s_key == "atypical_acs" and high_risk_atypical_hint:
                        lbl_txt += _tr(" ⭐(符合高風險族群)", " ⭐(High-risk profile)", lang)
                    symptom_flags[s_key] = st.checkbox(
                        lbl_txt,
                        value=False,
                        key=f"vo_sym_{case_key}_{s_key}",
                    )

        with col_guard:
            st.markdown(
                f"<div style='font-size:0.86rem; font-weight:700; color:#334155; margin-bottom:4px;'>"
                f"{_tr('🛡️ 意識狀態、慢性肺病基準與創傷護欄', '🛡️ GCS, Chronic Lung Baseline & Trauma Guard', lang)}"
                f"</div>",
                unsafe_allow_html=True,
            )
            gcs_opts = ["UNENTERED", "15", "14", "13", "12", "9-11", "3-8", "MISSING"]
            gcs_labels = {
                "UNENTERED": _tr("未填寫（預設不計入缺漏）", "Not entered (ignored)", lang),
                "15": _tr("GCS 15（意識清楚）", "GCS 15 (Alert)", lang),
                "14": _tr("GCS 14（輕度嗜睡／混亂）", "GCS 14 (Mild confusion)", lang),
                "13": _tr("GCS 13（意識改變）", "GCS 13 (Altered)", lang),
                "12": _tr("GCS 12（中度意識改變）", "GCS 12 (Moderate AMS)", lang),
                "9-11": _tr("GCS 9–11（顯著意識下降）", "GCS 9–11 (Marked AMS)", lang),
                "3-8": _tr("GCS ≤ 8（重度昏迷）", "GCS ≤ 8 (Coma)", lang),
                "MISSING": _tr("無法評估／缺漏（計入缺漏不確定性）", "Unassessable / Missing (counts as missing)", lang),
            }
            sel_gcs = st.selectbox(
                _tr("GCS 意識評分（選填）", "GCS Score (Optional)", lang),
                options=gcs_opts,
                index=0,
                format_func=lambda k: gcs_labels[k],
                key=f"vo_gcs_{case_key}",
            )
            if sel_gcs == "UNENTERED":
                gcs_status, gcs_val = "UNENTERED", None
            elif sel_gcs == "MISSING":
                gcs_status, gcs_val = "MISSING", None
            else:
                gcs_status = "VALUE"
                gcs_val = int(sel_gcs.split("-")[0])

            known_chronic_lung = st.checkbox(
                _tr("已知慢性肺病基準值（如 COPD，不以 SpO₂ < 92% 觸發紅旗）", "Known chronic lung baseline (e.g., COPD; exempt SpO₂ < 92%)", lang),
                value=False,
                key=f"vo_copd_{case_key}",
            )

            trauma_hint = _tr("（資料集標記為創傷個案）", " (Dataset trauma flag=1)", lang) if is_dataset_trauma else ""
            load_and_go = st.checkbox(
                _tr(f"🚑 重大外傷／活動性大出血／氣道受阻（啟用 Load-and-Go 降級護欄）{trauma_hint}",
                    f"🚑 Major Trauma / Active Hemorrhage / Airway Obstruction (Load-and-Go Guard){trauma_hint}",
                    lang),
                value=False,
                key=f"vo_load_and_go_{case_key}",
                help=_tr(
                    "勾選後抑制阻斷式高警示，改以岩灰藍精簡條提醒優先止血、維持氣道與快速後送，避免延誤黃金時間。",
                    "Suppresses blocking alerts into a compact slate-blue reminder to prioritize airway, bleeding control, and rapid transport.",
                    lang,
                ),
            )

    return {
        "symptom_flags": symptom_flags,
        "gcs_status": gcs_status,
        "gcs_value": gcs_val,
        "known_chronic_lung": known_chronic_lung,
        "load_and_go_trauma": load_and_go,
    }


def render_vitals_only_trigger_audit_expander(
    trigger_res: dict,
    t_low_mode: str,
    endpoint_scope: str,
    lang: str = "zh",
):
    """可折疊呈現各終點機率 vs T_low (OOF 90% 敏感度) vs T_DCA 灰區稽核表，確保零黑箱感。"""
    mode_lbl = {
        "OOF_90": _tr("OOF 90% 敏感度錨定", "OOF 90% Sensitivity Anchor", lang),
        "OOF_95": _tr("OOF 95% 敏感度錨定", "OOF 95% Sensitivity Anchor", lang),
        "HALF_DCA": _tr("比例縮放 (0.5 × T_DCA)", "Proportional (0.5 × T_DCA)", lang),
    }.get(t_low_mode, t_low_mode)

    with st.expander(
        _tr(
            f"🔎 檢視三層觸發規則判定明細（灰區下緣：{mode_lbl}）",
            f"🔎 Inspect 3-Layer Trigger Breakdown (T_low: {mode_lbl})",
            lang,
        ),
        expanded=False,
    ):
        rows = trigger_res.get("endpoint_audit_rows", [])
        if rows:
            zone_map = {
                "HIGH": _tr("🔴 高風險 (≥ T_DCA)", "🔴 High (≥ T_DCA)", lang),
                "GREY": _tr("🟡 模型灰區 (T_low ~ T_DCA)", "🟡 Grey Zone (T_low–T_DCA)", lang),
                "LOW": _tr("🟢 低風險初評 (< T_low)", "🟢 Low-Risk (< T_low)", lang),
            }
            df_aud = pd.DataFrame([
                {
                    _tr("監測終點", "Monitored Endpoint", lang): r["endpoint"],
                    _tr("XGB_NoNaN 校準機率 p", "XGB_NoNaN Cal Prob p", lang): f"{r['prob'] * 100:.2f}%",
                    _tr("灰區下緣 T_low", "Grey Lower T_low", lang): f"{r['t_low'] * 100:.2f}%",
                    _tr("DCA 警戒線 T_DCA", "DCA Threshold T_DCA", lang): f"{r['t_dca'] * 100:.2f}%",
                    _tr("落點分區", "Zone", lang): zone_map.get(r["zone"], r["zone"]),
                }
                for r in rows
            ])
            st.dataframe(df_aud, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(_tr("**臨床紅旗硬規則（Level 2 Hard Override）**", "**Clinical Red Flags (Level 2 Hard Override)**", lang))
            if trigger_res["hard_red_details"]:
                for d in trigger_res["hard_red_details"]:
                    st.markdown(f"- 🔴 {d}")
            else:
                st.caption(_tr("未命中數值或主訴硬紅旗。", "No numeric or symptom hard red flags triggered.", lang))
        with c2:
            st.markdown(_tr("**灰區輔助條件（高齡邊界／欄位缺失）**", "**Grey-Zone Modifiers (Elderly Borderline / Missingness)**", lang))
            has_any = False
            for d in trigger_res["elderly_borderline_details"]:
                st.markdown(f"- 🟡 {d}")
                has_any = True
            if trigger_res["missing_trigger"]:
                miss_str = "、".join(trigger_res["missing_key_labels"]) if lang == "zh" else ", ".join(trigger_res["missing_key_labels"])
                st.markdown(_tr(
                    f"- 🟡 關鍵生命徵象缺漏 {len(trigger_res['missing_key_labels'])} 項（{miss_str}）→ 自動納入灰區",
                    f"- 🟡 {len(trigger_res['missing_key_labels'])} key vitals missing ({miss_str}) → auto grey-zone",
                    lang,
                ))
                has_any = True
            if not has_any:
                st.caption(_tr("無高齡邊界交互條件或 ≥2 項關鍵體徵缺漏。", "No elderly borderline interaction or ≥2 missing key vitals.", lang))

        # 呈現本階段已累積的暫緩紀錄（可行性稽核）
        defer_log = st.session_state.get("v43_vo_defer_history", [])
        if defer_log:
            st.divider()
            st.markdown(_tr(f"**📋 本次工作階段暫緩補測紀錄（可行性 Feasibility 數據，共 {len(defer_log)} 筆）**",
                            f"**📋 Session ECG Deferral Feasibility Log ({len(defer_log)} records)**", lang))
            st.dataframe(pd.DataFrame(defer_log), width="stretch", hide_index=True)


def render_multimodal_upgrade_delta_banner(
    snapshot: dict,
    cur_comp_prob: float,
    cur_t06_prob: float,
    cur_comp_level: int,
    on_return_vitals_only: Callable[[], None],
    lang: str = "zh",
):
    """從純生命徵象模式點擊 [＋ 匯入 12 導程 ECG] 升級後，於多模態畫面頂部顯示即時風險重分類對照條。"""
    prev_comp = float(snapshot.get("comp_prob", float("nan")))
    prev_t06 = float(snapshot.get("t06_prob", float("nan")))
    d_comp = (cur_comp_prob - prev_comp) * 100.0
    d_t06 = (cur_t06_prob - prev_t06) * 100.0
    tier_txt = (
        _tr("🔴 紅燈高危", "🔴 Red", lang) if cur_comp_level == 2
        else (_tr("🟡 黃燈警戒", "🟡 Yellow", lang) if cur_comp_level == 1 else _tr("🟢 綠燈低危", "🟢 Green", lang))
    )

    c_info, c_back = st.columns([3.4, 1.2], vertical_alignment="center")
    with c_info:
        _render_html(
            f"""
            <div style="background-color:#EFF5F9; border:1px solid #B8CFE0; border-left:5px solid #4A6FA5;
                        border-radius:8px; padding:10px 14px; margin-bottom:10px; font-size:0.90rem; color:#1E293B;">
                <strong>{_tr('⚡ 已匯入 12 導程 ECG 並即時升級為 v4.3 多模態評估（保留所有生命徵象數值）',
                             '⚡ Upgraded from Vitals-Only to v4.3 Multimodal Assessment (All Vitals Preserved)', lang)}</strong><br/>
                <span style="color:#334155;">
                    {_tr('24h 複合風險：', '24h Composite: ', lang)}<code>{prev_comp * 100:.1f}% → {cur_comp_prob * 100:.1f}%</code> ({d_comp:+.1f}%) ｜
                    {_tr('T06 心搏停止：', 'T06 Cardiac Arrest: ', lang)}<code>{prev_t06 * 100:.2f}% → {cur_t06_prob * 100:.2f}%</code> ({d_t06:+.2f}%) ｜
                    {_tr('多模態燈號：', 'Multimodal Tier: ', lang)}<strong>{tier_txt}</strong>
                </span>
            </div>
            """
        )
    with c_back:
        if st.button(
            _tr("↩ 返回純生命徵象初評", "↩ Back to Vitals-Only", lang),
            width="stretch",
            key="vo_back_to_vitals_only_btn",
        ):
            on_return_vitals_only()
