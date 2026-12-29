# ==========================================
# 檔名: train_vitals_only_xgb_v4_3.py
# 用途: 訓練並封裝 v4.3 純生命徵象初評模式 (Vitals-Only Mode) 專用之 5-Fold XGB_NoNaN 模型套件
# 設計原則 (100% 對齊 compare_tabular_xgb_v4_3.py 與 app_prehospital_cdss.py):
#   1. 採用與 v4.3 完全相同之病患層級 StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
#   2. 採用 13 維院前表格特徵 (age, clin_is_trauma, 7 first vitals/glucose, 4 derived indices)
#      並於折內以訓練集各欄中位數補值 (XGB_NoNaN)，杜絕缺失值 MNAR 捷徑膨脹
#   3. 儲存 5-Fold × 15 任務之 UBJSON 模型權重 (vitals_only_xgb_nonan_models_v4_3.npz)、
#      各折中位數補值向量、Logit 校準參數 (Temp/Bias)、24h 複合校準參數、OOF 參考分佈，
#      以及 OOF 90% / 95% 敏感度錨定灰區下緣 T_low 與各終點盛行率／測試集指標
#   4. 產出後自動與既有 baseline_xgb_preds_v4_3.npz 進行逐點同步驗算 (max |ΔP| < 1e-5)
# ==========================================
import os
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 5
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
V43_MODEL_DIR = DATA_DIR / "saved_models_dual_debiased_v4_3"
OUT_DIR = V43_MODEL_DIR / "vitals_only_xgb_nonan_v4_3"
BASELINE_NPZ_PATH = V43_MODEL_DIR / "baselines" / "baseline_xgb_preds_v4_3.npz"

XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": 5,
    "min_child_weight": 10.0,
    "subsample": 0.80,
    "colsample_bytree": 0.80,
    "reg_lambda": 2.0,
    "reg_alpha": 0.1,
    "early_stopping_rounds": 40,
    "n_jobs": -1,
}

CAL_MIN_POS_STD_REG = 25
CAL_L2_TEMP_SMALL = 0.15
CAL_L2_TEMP_STD = 0.01
CAL_L2_BIAS = 1e-6

TASK_NAMES = [
    "deterioration_severe_hypoxemia",       # 0: T01
    "deterioration_ecmo",                   # 1: T02
    "deterioration_vasopressors",           # 2: T03
    "deterioration_inotropes",              # 3: T04
    "deterioration_mechanical_ventilation", # 4: T05
    "deterioration_cardiac_arrest",         # 5: T06
    "deterioration_icu_24h",                # 6: T07
    "deterioration_icu_stay",               # 7: T08
    "deterioration_mortality_1d",           # 8: T09
    "deterioration_mortality_7d",           # 9: T10
    "deterioration_mortality_28d",          # 10: T11
    "deterioration_mortality_90d",          # 11: T12
    "deterioration_mortality_180d",         # 12: T13
    "deterioration_mortality_365d",         # 13: T14
    "deterioration_mortality_stay",         # 14: T15
]

ACUTE_COMPOSITE_INDICES = [0, 1, 2, 3, 4, 5, 6, 8]
ACUTE_CRITICAL_MASK_INDICES = [6, 8]

TASK_DCA_RED_NNA = {
    0: 40.0, 1: 100.0, 2: 15.0, 3: 25.0, 4: 6.0, 5: 20.0,
    6: 3.0, 7: 2.5, 8: 20.0, 9: 8.0, 10: 5.0, 11: 4.0,
    12: 3.5, 13: 3.0, 14: 150.0,
}


def get_patient_groups(df: pd.DataFrame) -> np.ndarray:
    for col in ("subject_id", "general_subject_id", "patient_id"):
        if col in df.columns:
            return df[col].values
    raise KeyError("DataFrame missing patient ID column")


def build_rarest_positive_strat_target(Y: np.ndarray) -> np.ndarray:
    n_samples = Y.shape[0]
    pos_counts = np.nansum(Y == 1, axis=0)
    rarity_order = np.argsort(pos_counts)
    strat_y = np.zeros(n_samples, dtype=np.int64)
    for task_idx in rarity_order:
        assign_mask = (strat_y == 0) & (Y[:, task_idx] == 1)
        strat_y[assign_mask] = task_idx + 1
    return strat_y


def append_derived_prehospital_vitals(clin_cont_raw: np.ndarray, clin_cont_names: list, raw_count: int):
    raw_names = clin_cont_names[:raw_count]

    def find_col(prefix: str):
        for idx, name in enumerate(raw_names):
            if name.startswith(prefix):
                return idx
        return None

    hr_i = find_col("vitals_heartrate")
    rr_i = find_col("vitals_resprate")
    spo2_i = find_col("vitals_o2sat")
    sbp_i = find_col("vitals_sbp")
    dbp_i = find_col("vitals_dbp")

    derived_cols, derived_names = [], []
    if hr_i is not None and sbp_i is not None:
        hr, sbp = clin_cont_raw[:, hr_i], clin_cont_raw[:, sbp_i]
        valid = (~np.isnan(hr)) & (~np.isnan(sbp)) & (sbp > 20.0)
        si = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        si[valid] = np.clip(hr[valid] / np.clip(sbp[valid], 40.0, 300.0), 0.1, 4.0)
        derived_cols.append(si)
        derived_names.append("derived_shock_index")

    if sbp_i is not None and dbp_i is not None:
        sbp, dbp = clin_cont_raw[:, sbp_i], clin_cont_raw[:, dbp_i]
        valid = (~np.isnan(sbp)) & (~np.isnan(dbp))
        pp = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        pp[valid] = np.clip(sbp[valid] - dbp[valid], -20.0, 200.0)
        map_v = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        map_v[valid] = np.clip((sbp[valid] + 2.0 * dbp[valid]) / 3.0, 20.0, 220.0)
        derived_cols.extend([pp, map_v])
        derived_names.extend(["derived_pulse_pressure", "derived_map"])

    if spo2_i is not None and rr_i is not None:
        spo2, rr = clin_cont_raw[:, spo2_i], clin_cont_raw[:, rr_i]
        valid = (~np.isnan(spo2)) & (~np.isnan(rr)) & (rr > 0.0)
        rox = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        rox[valid] = np.clip(spo2[valid] / np.clip(rr[valid], 4.0, 80.0), 0.5, 25.0)
        derived_cols.append(rox)
        derived_names.append("derived_spo2_rr_ratio")

    if len(derived_cols) == 0:
        return clin_cont_raw[:, :raw_count].astype(np.float32), raw_names

    derived_mat = np.column_stack(derived_cols).astype(np.float32)
    return np.hstack([clin_cont_raw[:, :raw_count], derived_mat]).astype(np.float32), raw_names + derived_names


def extract_prehospital_tabular_matrix(df: pd.DataFrame, schema: dict):
    parts, feat_names = [], []
    demo_cont_names = list(schema["demo_cont_features"])
    if len(demo_cont_names) > 0:
        parts.append(np.asarray(df["demo_cont_features"].tolist(), dtype=np.float32))
        feat_names.extend(demo_cont_names)

    all_clin_cat_names = list(schema["clin_cat_features"])
    if len(all_clin_cat_names) > 0:
        clin_cat_full = np.asarray(df["clin_cat_features"].tolist(), dtype=np.float32)
        for i, name in enumerate(all_clin_cat_names):
            if name.startswith("vitals_acuity"):
                continue
            parts.append(clin_cat_full[:, i:i + 1])
            feat_names.append(name)

    all_clin_cont_names = list(schema["clin_cont_features"])
    raw_k = int(schema["clin_cont_raw_count"])
    clin_cont_full = np.asarray(df["clin_cont_features"].tolist(), dtype=np.float32)
    clin_cont_der, clin_names_der = append_derived_prehospital_vitals(clin_cont_full, all_clin_cont_names, raw_k)
    parts.append(clin_cont_der)
    feat_names.extend(clin_names_der)

    X = np.hstack(parts).astype(np.float32)
    Y = np.asarray(df["label"].tolist(), dtype=np.float32)
    return X, Y, feat_names


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def apply_clinical_monotonicity(probs: np.ndarray) -> np.ndarray:
    out = np.copy(probs)
    if out.ndim == 2 and out.shape[1] >= 15:
        out[:, 8:14] = np.maximum.accumulate(out[:, 8:14], axis=1)
        out[:, 7] = np.maximum(out[:, 7], out[:, 6])
    return out


def fit_logit_calibrator_v41(y_true: np.ndarray, raw_logits: np.ndarray):
    n_tasks = raw_logits.shape[1]
    temps = np.ones(n_tasks, dtype=np.float32)
    biases = np.zeros(n_tasks, dtype=np.float32)

    for t in range(n_tasks):
        mask = ~np.isnan(y_true[:, t]) & np.isfinite(raw_logits[:, t])
        if np.sum(mask) < 30 or len(np.unique(y_true[mask, t])) < 2:
            continue
        yt = y_true[mask, t].astype(np.float64)
        lg = raw_logits[mask, t].astype(np.float64)
        n_pos = int(np.sum(yt == 1))
        prev = float(np.mean(yt))

        base_reg = CAL_L2_TEMP_SMALL if n_pos < CAL_MIN_POS_STD_REG else CAL_L2_TEMP_STD
        temp_reg = base_reg * max(prev, 1e-3)
        bias_reg = CAL_L2_BIAS

        init_p = float(np.clip(np.mean(sigmoid_np(lg)), 1e-5, 1.0 - 1e-5))
        init_bias = float(np.clip(
            math.log(max(prev, 1e-5) / max(1.0 - prev, 1e-5)) - math.log(init_p / (1.0 - init_p)), -5.0, 3.0
        ))

        def nll_obj(params):
            log_temp, bias = params
            temp = np.exp(np.clip(log_temp, -1.5, 1.5))
            scaled = lg / temp + bias
            loss = np.maximum(scaled, 0.0) - scaled * yt + np.log1p(np.exp(-np.abs(scaled)))
            return float(np.mean(loss)) + temp_reg * (log_temp ** 2) + bias_reg * (bias ** 2)

        res = minimize(nll_obj, x0=[0.0, init_bias], method="BFGS")
        temps[t] = float(np.exp(np.clip(res.x[0], -1.5, 1.5)))
        biases[t] = float(np.clip(res.x[1], -6.0, 4.0))

    return temps, biases


def apply_logit_calibrator(raw_logits: np.ndarray, temps: np.ndarray, biases: np.ndarray) -> np.ndarray:
    cal_logits = raw_logits / temps.reshape(1, -1) + biases.reshape(1, -1)
    return apply_clinical_monotonicity(sigmoid_np(cal_logits).astype(np.float32))


def compute_composite_binary_label(Y_mat: np.ndarray) -> np.ndarray:
    sub = Y_mat[:, ACUTE_COMPOSITE_INDICES]
    all_nan = np.all(np.isnan(sub), axis=-1)
    any_pos = np.any(sub == 1, axis=-1)
    crit_nan = np.any(np.isnan(Y_mat[:, ACUTE_CRITICAL_MASK_INDICES]), axis=-1)
    indet = all_nan | ((~any_pos) & crit_nan)
    return np.where(indet, np.nan, any_pos.astype(np.float32)).astype(np.float32)


def fit_composite_params(y_tv_comp: np.ndarray, oof_probs: np.ndarray) -> tuple:
    sub = np.clip(oof_probs[:, ACUTE_COMPOSITE_INDICES].astype(np.float64), 1e-6, 1.0 - 1e-6)
    ru_oof = np.clip(1.0 - np.prod(1.0 - sub, axis=-1), 1e-6, 1.0 - 1e-6)
    m = ~np.isnan(y_tv_comp) & np.isfinite(ru_oof)
    if np.sum(m) < 50 or len(np.unique(y_tv_comp[m])) < 2:
        return 1.0, 0.0
    yt = (y_tv_comp[m] > 0.5).astype(np.float64)
    lg = np.log(ru_oof[m] / (1.0 - ru_oof[m]))
    prev = float(np.clip(np.mean(yt), 1e-5, 1.0 - 1e-5))
    init_p = float(np.clip(np.mean(ru_oof[m]), 1e-5, 1.0 - 1e-5))
    b0 = float(np.clip(math.log(prev / (1.0 - prev)) - math.log(init_p / (1.0 - init_p)), -4.0, 4.0))

    def obj(params):
        lt, b = params
        t = np.exp(np.clip(lt, -1.5, 1.5))
        s = lg / t + b
        return float(np.mean(np.maximum(s, 0.0) - s * yt + np.log1p(np.exp(-np.abs(s))))) + 0.005 * (lt ** 2) + 1e-6 * (b ** 2)

    res = minimize(obj, x0=[0.0, b0], method="BFGS")
    return float(np.exp(np.clip(res.x[0], -1.5, 1.5))), float(np.clip(res.x[1], -6.0, 4.0))


def apply_composite_params(probs: np.ndarray, temp: float, bias: float) -> np.ndarray:
    sub = np.clip(probs[:, ACUTE_COMPOSITE_INDICES].astype(np.float64), 1e-6, 1.0 - 1e-6)
    ru = np.clip(1.0 - np.prod(1.0 - sub, axis=-1), 1e-6, 1.0 - 1e-6)
    lg = np.log(ru / (1.0 - ru))
    return sigmoid_np(lg / float(temp) + float(bias)).astype(np.float32)


def compute_oof_sensitivity_anchor(y_true: np.ndarray, y_prob: np.ndarray, target_sens: float = 0.90) -> dict:
    """在 OOF 驗證集上尋找達到 target_sens 敏感度的最高門檻機率 T_low 及其對應 NPV / 覆蓋率。"""
    m = ~np.isnan(y_true) & np.isfinite(y_prob)
    yt = (y_true[m] > 0.5).astype(np.int32)
    yp = y_prob[m].astype(np.float64)
    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return {"threshold": 0.01, "sens": float("nan"), "spec": float("nan"), "npv": float("nan")}
    fpr, tpr, ths = roc_curve(yt, yp)
    hits = np.where(tpr >= target_sens)[0]
    idx = int(hits[0]) if len(hits) > 0 else len(ths) - 1
    th = float(ths[idx])
    if not np.isfinite(th):
        th = float(np.min(yp))
    pred_neg = yp < th
    n_neg = int(np.sum(pred_neg))
    tn = int(np.sum(pred_neg & (yt == 0)))
    npv = float(tn / n_neg) if n_neg > 0 else 1.0
    return {
        "threshold": th,
        "sens": float(tpr[idx]),
        "spec": float(1.0 - fpr[idx]),
        "npv": npv,
    }


def main():
    t0_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boosters_dir = OUT_DIR / "boosters"
    boosters_dir.mkdir(parents=True, exist_ok=True)

    print("📦 載入 MIMIC-IV v3 Trauma 資料集與 Schema...")
    with open(DATA_DIR / "feature_schema_v3_trauma.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    tv_df = pd.read_pickle(DATA_DIR / "train_val_df_v3_trauma.pkl")
    te_df = pd.read_pickle(DATA_DIR / "test_df_v3_trauma.pkl")

    X_tv, Y_tv, feat_names = extract_prehospital_tabular_matrix(tv_df, schema)
    X_te, Y_te, _ = extract_prehospital_tabular_matrix(te_df, schema)
    print(f"   TrainVal: {X_tv.shape} | Test: {X_te.shape} | Features ({len(feat_names)}): {feat_names}")

    groups_tv = get_patient_groups(tv_df)
    strat_y = build_rarest_positive_strat_target(Y_tv)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_splits = list(sgkf.split(X_tv, strat_y, groups_tv))

    n_tv, num_tasks = Y_tv.shape
    n_te = len(X_te)
    oof_logits = np.full((n_tv, num_tasks), np.nan, dtype=np.float32)
    test_fold_logits = np.zeros((N_FOLDS, n_te, num_tasks), dtype=np.float32)
    fold_medians = np.zeros((N_FOLDS, X_tv.shape[1]), dtype=np.float32)
    const_fallback_logits = np.full((N_FOLDS, num_tasks), np.nan, dtype=np.float32)

    print("\n🚀 訓練 5-Fold × 15 任務 XGB_NoNaN 並匯出 UBJSON 權重...")
    for f_idx, (tr_idx, va_idx) in enumerate(fold_splits):
        t0 = time.time()
        X_tr = X_tv[tr_idx].copy()
        X_va = X_tv[va_idx].copy()
        X_te_f = X_te.copy()

        col_med = np.nanmedian(X_tr, axis=0)
        col_med = np.where(np.isnan(col_med), 0.0, col_med).astype(np.float32)
        fold_medians[f_idx] = col_med

        for mat in (X_tr, X_va, X_te_f):
            m_nan = np.isnan(mat)
            if np.any(m_nan):
                mat[m_nan] = np.take(col_med, np.where(m_nan)[1])

        for t_i in range(num_tasks):
            y_tr_col = Y_tv[tr_idx, t_i]
            y_va_col = Y_tv[va_idx, t_i]
            m_tr = ~np.isnan(y_tr_col)
            m_va = ~np.isnan(y_va_col)
            yt_tr = (y_tr_col[m_tr] > 0.5).astype(np.int32)
            yt_va = (y_va_col[m_va] > 0.5).astype(np.int32)

            if len(np.unique(yt_tr)) < 2 or len(np.unique(yt_va)) < 2:
                prev = float(np.clip(np.mean(yt_tr) if len(yt_tr) > 0 else 0.01, 1e-5, 1.0 - 1e-5))
                const_lg = math.log(prev / (1.0 - prev))
                const_fallback_logits[f_idx, t_i] = const_lg
                oof_logits[va_idx, t_i] = const_lg
                test_fold_logits[f_idx, :, t_i] = const_lg
                continue

            clf = xgb.XGBClassifier(
                **XGB_PARAMS,
                random_state=SEED + f_idx * 100 + t_i,
            )
            clf.fit(
                X_tr[m_tr], yt_tr,
                eval_set=[(X_va[m_va], yt_va)],
                verbose=False,
            )
            model_path = boosters_dir / f"fold{f_idx + 1}_task{t_i + 1:02d}.ubj"
            clf.get_booster().save_model(str(model_path))

            oof_logits[va_idx, t_i] = clf.predict(X_va, output_margin=True).astype(np.float32)
            test_fold_logits[f_idx, :, t_i] = clf.predict(X_te_f, output_margin=True).astype(np.float32)

        va_aucs = [
            roc_auc_score(Y_tv[va_idx, t][~np.isnan(Y_tv[va_idx, t])], sigmoid_np(oof_logits[va_idx, t][~np.isnan(Y_tv[va_idx, t])]))
            for t in range(num_tasks)
            if len(np.unique(Y_tv[va_idx, t][~np.isnan(Y_tv[va_idx, t])])) > 1
        ]
        print(f"  ✅ Fold {f_idx + 1}/{N_FOLDS} 完成 ({time.time() - t0:5.1f}s) | Val Macro ROC-AUC: {np.mean(va_aucs):.4f}")

    # Cross-fitted OOF calibrated probabilities + Final calibrator
    oof_probs_cal = np.full_like(oof_logits, np.nan, dtype=np.float32)
    for f_idx, (tr_idx, va_idx) in enumerate(fold_splits):
        f_t, f_b = fit_logit_calibrator_v41(Y_tv[tr_idx], oof_logits[tr_idx])
        oof_probs_cal[va_idx] = apply_logit_calibrator(oof_logits[va_idx], f_t, f_b)

    final_temps, final_biases = fit_logit_calibrator_v41(Y_tv, oof_logits)
    te_fold_cal = np.stack(
        [apply_logit_calibrator(test_fold_logits[k], final_temps, final_biases) for k in range(N_FOLDS)],
        axis=0,
    )
    te_probs_cal = apply_clinical_monotonicity(np.mean(te_fold_cal, axis=0).astype(np.float32))

    # 24h Acute Composite calibrator
    y_tv_comp = compute_composite_binary_label(Y_tv)
    y_te_comp = compute_composite_binary_label(Y_te)
    comp_temp, comp_bias = fit_composite_params(y_tv_comp, oof_probs_cal)
    oof_comp_probs = apply_composite_params(oof_probs_cal, comp_temp, comp_bias)
    te_comp_probs = apply_composite_params(te_probs_cal, comp_temp, comp_bias)

    # Verify sync with baseline_xgb_preds_v4_3.npz
    sync_info = {"baseline_found": False}
    if BASELINE_NPZ_PATH.exists():
        z_base = np.load(BASELINE_NPZ_PATH)
        if "test_r0_probs_xgb_nonan" in z_base and "oof_probs_xgb_nonan" in z_base:
            diff_te = float(np.max(np.abs(te_probs_cal - z_base["test_r0_probs_xgb_nonan"])))
            diff_oof = float(np.max(np.abs(oof_probs_cal - z_base["oof_probs_xgb_nonan"])))
            diff_comp = float(np.max(np.abs(te_comp_probs - z_base["test_comp_r0_xgb_nonan"]))) if "test_comp_r0_xgb_nonan" in z_base else float("nan")
            sync_info = {
                "baseline_found": True,
                "max_abs_diff_test": diff_te,
                "max_abs_diff_oof": diff_oof,
                "max_abs_diff_comp": diff_comp,
            }
            print(f"\n🔍 與既有 baseline_xgb_preds_v4_3.npz 同步驗算:")
            print(f"   max |ΔP_test| = {diff_te:.8f} | max |ΔP_oof| = {diff_oof:.8f} | max |ΔP_comp| = {diff_comp:.8f}")

    # Compute OOF 90% and 95% sensitivity T_low anchors for all 15 tasks + COMP_24H
    t_low_90 = np.zeros(num_tasks, dtype=np.float32)
    t_low_95 = np.zeros(num_tasks, dtype=np.float32)
    t_low_90_npv = np.zeros(num_tasks, dtype=np.float32)
    t_low_95_npv = np.zeros(num_tasks, dtype=np.float32)
    test_aucs = np.full(num_tasks, np.nan, dtype=np.float32)
    test_aps = np.full(num_tasks, np.nan, dtype=np.float32)
    oof_task_sorted = np.zeros((n_tv, num_tasks), dtype=np.float32)

    print("\n📐 OOF 敏感度錨定 T_low 彙整 (XGB_NoNaN):")
    for t_i in range(num_tasks):
        a90 = compute_oof_sensitivity_anchor(Y_tv[:, t_i], oof_probs_cal[:, t_i], target_sens=0.90)
        a95 = compute_oof_sensitivity_anchor(Y_tv[:, t_i], oof_probs_cal[:, t_i], target_sens=0.95)
        t_low_90[t_i] = a90["threshold"]
        t_low_95[t_i] = a95["threshold"]
        t_low_90_npv[t_i] = a90["npv"]
        t_low_95_npv[t_i] = a95["npv"]
        oof_task_sorted[:, t_i] = np.sort(oof_probs_cal[:, t_i])

        m_te = ~np.isnan(Y_te[:, t_i])
        if len(np.unique(Y_te[m_te, t_i])) >= 2:
            test_aucs[t_i] = float(roc_auc_score(Y_te[m_te, t_i], te_probs_cal[m_te, t_i]))
            test_aps[t_i] = float(average_precision_score(Y_te[m_te, t_i], te_probs_cal[m_te, t_i]))
        t_dca = 1.0 / TASK_DCA_RED_NNA[t_i]
        print(
            f"   T{t_i + 1:02d}: T_low(90%Se)={t_low_90[t_i] * 100:6.3f}% (NPV={t_low_90_npv[t_i] * 100:5.2f}%) | "
            f"T_low(95%Se)={t_low_95[t_i] * 100:6.3f}% | T_DCA={t_dca * 100:5.2f}% | Test AUC={test_aucs[t_i]:.4f}"
        )

    c90 = compute_oof_sensitivity_anchor(y_tv_comp, oof_comp_probs, target_sens=0.90)
    c95 = compute_oof_sensitivity_anchor(y_tv_comp, oof_comp_probs, target_sens=0.95)
    oof_comp_sorted = np.sort(oof_comp_probs.astype(np.float32))
    m_c_te = ~np.isnan(y_te_comp)
    comp_test_auc = float(roc_auc_score(y_te_comp[m_c_te], te_comp_probs[m_c_te]))
    comp_test_ap = float(average_precision_score(y_te_comp[m_c_te], te_comp_probs[m_c_te]))
    print(
        f"   COMP_24H: T_low(90%Se)={c90['threshold'] * 100:6.3f}% (NPV={c90['npv'] * 100:5.2f}%) | "
        f"T_low(95%Se)={c95['threshold'] * 100:6.3f}% | Test AUC={comp_test_auc:.4f} | Test AP={comp_test_ap:.4f}"
    )

    # Save calibration, anchors, medians, OOF sorted distributions, and test reference preds
    artifacts_npz = OUT_DIR / "vitals_only_xgb_nonan_artifacts_v4_3.npz"
    np.savez_compressed(
        artifacts_npz,
        feature_names=np.asarray(feat_names),
        fold_medians=fold_medians,
        const_fallback_logits=const_fallback_logits,
        final_temps=final_temps,
        final_biases=final_biases,
        comp_temp=np.float32(comp_temp),
        comp_bias=np.float32(comp_bias),
        t_low_90=t_low_90,
        t_low_95=t_low_95,
        t_low_90_npv=t_low_90_npv,
        t_low_95_npv=t_low_95_npv,
        comp_t_low_90=np.float32(c90["threshold"]),
        comp_t_low_95=np.float32(c95["threshold"]),
        comp_t_low_90_npv=np.float32(c90["npv"]),
        comp_t_low_95_npv=np.float32(c95["npv"]),
        oof_task_sorted=oof_task_sorted,
        oof_comp_sorted=oof_comp_sorted,
        test_probs_cal=te_probs_cal,
        test_comp_probs=te_comp_probs,
        test_aucs=test_aucs,
        test_aps=test_aps,
        comp_test_auc=np.float32(comp_test_auc),
        comp_test_ap=np.float32(comp_test_ap),
    )

    meta = {
        "model_type": "XGB_NoNaN_5Fold",
        "version": "v4.3",
        "n_folds": N_FOLDS,
        "num_tasks": num_tasks,
        "seed": SEED,
        "feature_names": feat_names,
        "task_names": TASK_NAMES,
        "comp_temp": float(comp_temp),
        "comp_bias": float(comp_bias),
        "comp_t_low_90": float(c90["threshold"]),
        "comp_t_low_95": float(c95["threshold"]),
        "comp_t_low_90_npv": float(c90["npv"]),
        "comp_test_auc": float(comp_test_auc),
        "comp_test_ap": float(comp_test_ap),
        "macro_test_auc": float(np.nanmean(test_aucs)),
        "sync_with_baseline_npz": sync_info,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(OUT_DIR / "vitals_only_xgb_nonan_meta_v4_3.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 全部封裝完成：{OUT_DIR}（耗時 {time.time() - t0_all:.1f}s）")


if __name__ == "__main__":
    main()
