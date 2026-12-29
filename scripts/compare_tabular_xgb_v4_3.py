# ==========================================
# 檔名: run_baseline_tabular_xgb_v4_3.py
# 用途: v4.3 同基準內部對照組 — 純表格 5-Fold XGBoost 三大切片完整驗證
# 設計原則 (100% 對齊 train_atten_film_1DAE_v4_3.py 與 app_prehospital_cdss_v4_3.py):
#   1. 嚴格使用完全相同的 train_val_df_v3_trauma.pkl / test_df_v3_trauma.pkl 與
#      StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) 病患層級切分
#   2. 嚴格使用與 v4.3 表格分支 100% 相同的 13 維院前特徵:
#        - 年齡 (1) + 創傷標記 (1) + 7 項首次體徵/血糖 + 4 項衍生生理指標
#        - 100% 盲蔽性別與種族、移除 ESI、移除 45 種院內抽血趨勢、移除 *_nan 旗標
#   3. 一次訓練兩組純表格 XGBoost 對照:
#        - XGB_Tab_NoNaN     : 嚴格等價 v4.3 折內中位數補值 (無原生 NaN 分支)
#        - XGB_Tab_NativeNaN : 保留原始 NaN 交給 XGBoost 原生缺失分支 (量化樹模型吃 MNAR 捷徑上限)
#   4. 一次產出三大驗證切片 (全數配對 1,000 次分層 Bootstrap + BH-FDR 檢定):
#        - Slice 1 [Full Test, N=25,896]         : 全體獨立測試集 R0 完整輸入基準對比
#        - Slice 2 [Complete-Vitals Subgroup]    : 6 項生命徵象全齊之無 MNAR 乾淨對照切片
#                                                  (另同步回報非全缺體徵 n≈19,648 與 Trauma 次群組)
#        - Slice 3 [R2 No-Vitals Stress Test]    : 遮蔽全部 6 項生命徵象 + 4 項衍生指標之院前剛貼片壓力測試，
#                                                  量化 AUC 跌幅、Pred/True MNAR 膨脹倍率與 DCA 假警報，
#                                                  並自動對接 v4.3 R2 OOF 截距校正預測 (novitals_calibrator_v4_3.npz)
# ==========================================
import os
import math
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError("❌ 請先在環境中安裝 xgboost (`pip install xgboost` 或 `conda install -c conda-forge xgboost`)。") from e

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = [
    "PingFang TC", "Heiti TC", "Arial Unicode MS",
    "Noto Sans CJK TC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# ==========================================
# 1. 路徑與常數設定 (100% 同步 v4.3)
# ==========================================
CONFIG = {
    "seed": 42,
    "n_folds": 5,
    "data_dir": os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")),
    "train_val_pkl_name": "train_val_df_v3_trauma.pkl",
    "test_pkl_name": "test_df_v3_trauma.pkl",
    "schema_json_name": "feature_schema_v3_trauma.json",
    "v43_model_dir_name": "saved_models_dual_debiased_v4_3",
    "out_subdir": "baselines",

    # XGBoost 超參數 (針對不平衡臨床表格資料之穩健設定)
    "xgb_params": {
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
    },

    # 與 v4.3 相同之校準正則化與 Bootstrap 設定
    "cal_min_pos_std_reg": 25,
    "cal_l2_temp_small": 0.15,
    "cal_l2_temp_std": 0.01,
    "cal_l2_bias": 1e-6,
    "n_bootstrap": 1000,
}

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

TASK_SHORT_EN = [
    "T01 Hypoxemia", "T02 ECMO", "T03 Vasopressors", "T04 Inotropes",
    "T05 Mech. Vent.", "T06 Cardiac Arrest", "T07 ICU 24h", "T08 ICU Stay",
    "T09 Mort 1d", "T10 Mort 7d", "T11 Mort 28d", "T12 Mort 90d",
    "T13 Mort 180d", "T14 Mort 365d", "T15 In-Hosp Mort",
]

PRIMARY_VITAL_PREFIXES = (
    "vitals_temperature", "vitals_heartrate", "vitals_resprate",
    "vitals_o2sat", "vitals_sbp", "vitals_dbp",
)
R2_MASK_PREFIXES = PRIMARY_VITAL_PREFIXES + ("derived_",)

RARE_PR_AUC_TASK_INDICES = [0, 1, 2, 3, 5, 8, 14]
ACUTE_COMPOSITE_INDICES = [0, 1, 2, 3, 4, 5, 6, 8]
ACUTE_CRITICAL_MASK_INDICES = [6, 8]  # T07 icu_24h, T09 mortality_1d

# 臨床 DCA 紅線 NNA (對齊 app_prehospital_cdss_v4_3.py)
TASK_DCA_RED_NNA = {
    0: 40.0, 1: 100.0, 2: 15.0, 3: 25.0, 4: 6.0, 5: 20.0,
    6: 3.0, 7: 2.5, 8: 20.0, 9: 8.0, 10: 5.0, 11: 4.0,
    12: 3.5, 13: 3.0, 14: 150.0,
}

COLOR_RED = "#B85042"
COLOR_YELLOW = "#D49A4A"
COLOR_GREEN = "#6B9080"
COLOR_SLATE = "#4A6FA5"
COLOR_NAVY = "#1D3557"
COLOR_TEAL = "#2A9D8F"


# ==========================================
# 2. 與 v4.3 100% 同步的切分、特徵、校準與統計檢定函式
# ==========================================
def get_patient_groups(df: pd.DataFrame) -> np.ndarray:
    for col in ("subject_id", "general_subject_id", "patient_id"):
        if col in df.columns:
            return df[col].values
    raise KeyError("❌ DataFrame 找不到病患 ID 欄位 (subject_id / general_subject_id / patient_id)！")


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
    """
    萃取與 v4.3 表格分支 100% 相同資訊集合之院前特徵矩陣:
      [demographics_age, clin_is_trauma, 7 first vitals/glucose, 4 derived indices]
      (不含 gender/ethnicity、不含 ESI、不含 *_nan 旗標)
    """
    parts, feat_names = [], []

    demo_cont_names = list(schema["demo_cont_features"])
    if len(demo_cont_names) > 0:
        demo_cont = np.asarray(df["demo_cont_features"].tolist(), dtype=np.float32)
        parts.append(demo_cont)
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


def compute_adaptive_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    mask = ~np.isnan(y_true) & np.isfinite(y_prob)
    yt, yp = y_true[mask], y_prob[mask]
    if len(yt) == 0:
        return float("nan")
    edges = np.unique(np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return float(abs(np.mean(yt) - np.mean(yp)))
    bin_ids = np.digitize(yp, edges[1:-1], right=True)
    ece, n = 0.0, len(yt)
    for b in range(len(edges) - 1):
        bm = (bin_ids == b)
        if np.any(bm):
            ece += (np.sum(bm) / n) * abs(float(np.mean(yt[bm])) - float(np.mean(yp[bm])))
    return float(ece)


def compute_pred_true_ratio(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    mask = ~np.isnan(y_true) & np.isfinite(y_prob)
    if not np.any(mask):
        return float("nan")
    yt = (y_true[mask] > 0.5).astype(np.float64)
    prev = float(np.mean(yt))
    if prev <= 1e-8:
        return float("nan")
    return float(np.mean(y_prob[mask]) / prev)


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

        base_reg = CONFIG["cal_l2_temp_small"] if n_pos < CONFIG["cal_min_pos_std_reg"] else CONFIG["cal_l2_temp_std"]
        temp_reg = base_reg * max(prev, 1e-3)
        bias_reg = CONFIG["cal_l2_bias"]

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


def dca_metrics(y_true: np.ndarray, probs: np.ndarray, pt: float) -> tuple:
    """回傳 (net_benefit_per_1000, fp_count)。"""
    m = ~np.isnan(y_true) & np.isfinite(probs)
    yt = (y_true[m] > 0.5).astype(np.int32)
    yp = probs[m]
    if len(yt) == 0:
        return float("nan"), 0
    pred = yp >= pt
    tp = float(np.sum(pred & (yt == 1)))
    fp = float(np.sum(pred & (yt == 0)))
    odds = pt / (1.0 - pt)
    nb1k = 1000.0 * ((tp / len(yt)) - (fp / len(yt)) * odds)
    return float(nb1k), int(round(fp))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_v = np.empty(m, dtype=np.float64)
    out_v[order] = adj
    q[valid] = out_v
    return q


def paired_bootstrap_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """配對分層 Bootstrap 檢定 Model A (v4.3) − Model B (Baseline) 之 ΔROC-AUC 與 ΔPR-AUC。"""
    mask = ~np.isnan(y_true) & np.isfinite(prob_a) & np.isfinite(prob_b)
    yt = (y_true[mask] > 0.5).astype(np.int32)
    pa = prob_a[mask].astype(np.float64)
    pb = prob_b[mask].astype(np.float64)
    if len(np.unique(yt)) < 2:
        return {k: float("nan") for k in ("d_auc", "d_auc_lo", "d_auc_hi", "p_auc", "d_ap", "d_ap_lo", "d_ap_hi", "p_ap")}

    obs_d_auc = float(roc_auc_score(yt, pa) - roc_auc_score(yt, pb))
    obs_d_ap = float(average_precision_score(yt, pa) - average_precision_score(yt, pb))

    rng = np.random.default_rng(seed)
    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    b_d_auc = np.empty(n_boot, dtype=np.float64)
    b_d_ap = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        s_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([s_pos, s_neg])
        y_b = yt[idx]
        b_d_auc[b] = roc_auc_score(y_b, pa[idx]) - roc_auc_score(y_b, pb[idx])
        b_d_ap[b] = average_precision_score(y_b, pa[idx]) - average_precision_score(y_b, pb[idx])

    p_auc = float(min(1.0, 2.0 * min((np.sum(b_d_auc <= 0.0) + 1) / (n_boot + 1), (np.sum(b_d_auc >= 0.0) + 1) / (n_boot + 1))))
    p_ap = float(min(1.0, 2.0 * min((np.sum(b_d_ap <= 0.0) + 1) / (n_boot + 1), (np.sum(b_d_ap >= 0.0) + 1) / (n_boot + 1))))

    return {
        "d_auc": obs_d_auc,
        "d_auc_lo": float(np.percentile(b_d_auc, 2.5)),
        "d_auc_hi": float(np.percentile(b_d_auc, 97.5)),
        "p_auc": p_auc,
        "d_ap": obs_d_ap,
        "d_ap_lo": float(np.percentile(b_d_ap, 2.5)),
        "d_ap_hi": float(np.percentile(b_d_ap, 97.5)),
        "p_ap": p_ap,
    }


def evaluate_slice_table(
    slice_name: str,
    Y_eval: np.ndarray,
    y_comp_eval: np.ndarray,
    p_nonan: np.ndarray,
    p_native: np.ndarray,
    p_v43: np.ndarray,
    p_comp_nonan: np.ndarray,
    p_comp_native: np.ndarray,
    p_comp_v43: np.ndarray,
    n_boot: int = 1000,
    seed_offset: int = 0,
    p_nonan_r0: np.ndarray = None,
    p_native_r0: np.ndarray = None,
    p_v43_r0: np.ndarray = None,
) -> pd.DataFrame:
    """
    對任意測試集切片 (Slice 1 全體 / Slice 2 完整體徵 / Slice 3 R2 缺體徵) 統一產出
    15 任務 + MACRO + 24h 複合終點之完整評估與配對 Bootstrap + BH-FDR 表。
    """
    rows = []
    has_v43 = (p_v43 is not None)

    for t_i in range(len(TASK_NAMES)):
        yt = Y_eval[:, t_i]
        m = ~np.isnan(yt)
        n_valid = int(np.sum(m))
        n_pos = int(np.sum(yt[m] > 0.5))
        has_both = (n_valid > 0 and n_pos > 0 and n_pos < n_valid)
        prev = float(n_pos / max(n_valid, 1))
        pt_red = 1.0 / TASK_DCA_RED_NNA[t_i]

        def _metrics_for(probs_arr):
            if probs_arr is None or not has_both:
                return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), 0
            auc_v = float(roc_auc_score(yt[m], probs_arr[m, t_i]))
            ap_v = float(average_precision_score(yt[m], probs_arr[m, t_i]))
            ece_v = compute_adaptive_ece(yt, probs_arr[:, t_i])
            rat_v = compute_pred_true_ratio(yt, probs_arr[:, t_i])
            nb_v, fp_v = dca_metrics(yt, probs_arr[:, t_i], pt_red)
            return auc_v, ap_v, ece_v, rat_v, nb_v, fp_v

        a_nn, ap_nn, ece_nn, rat_nn, nb_nn, fp_nn = _metrics_for(p_nonan)
        a_na, ap_na, ece_na, rat_na, nb_na, fp_na = _metrics_for(p_native)
        a_v4, ap_v4, ece_v4, rat_v4, nb_v4, fp_v4 = _metrics_for(p_v43)

        row = {
            "slice": slice_name,
            "row_type": "TASK",
            "task_id": f"Task_{t_i+1:02d}",
            "task_name": TASK_NAMES[t_i],
            "label_en": TASK_SHORT_EN[t_i],
            "n_valid_test": n_valid,
            "n_pos_test": n_pos,
            "prev_pct": 100.0 * prev,
            "xgb_nonan_auc": a_nn,
            "xgb_nonan_ap": ap_nn,
            "xgb_nonan_ece": ece_nn,
            "xgb_nonan_pred_true": rat_nn,
            "xgb_nonan_dca_nb1k": nb_nn,
            "xgb_nonan_dca_fp": fp_nn,
            "xgb_native_auc": a_na,
            "xgb_native_ap": ap_na,
            "xgb_native_ece": ece_na,
            "xgb_native_pred_true": rat_na,
            "xgb_native_dca_nb1k": nb_na,
            "xgb_native_dca_fp": fp_na,
            "v43_auc": a_v4,
            "v43_ap": ap_v4,
            "v43_ece": ece_v4,
            "v43_pred_true": rat_v4,
            "v43_dca_nb1k": nb_v4,
            "v43_dca_fp": fp_v4,
        }

        if p_nonan_r0 is not None and has_both:
            row["xgb_nonan_auc_drop"] = a_nn - float(roc_auc_score(yt[m], p_nonan_r0[m, t_i]))
        if p_native_r0 is not None and has_both:
            row["xgb_native_auc_drop"] = a_na - float(roc_auc_score(yt[m], p_native_r0[m, t_i]))
        if p_v43_r0 is not None and has_v43 and has_both:
            row["v43_auc_drop"] = a_v4 - float(roc_auc_score(yt[m], p_v43_r0[m, t_i]))

        if has_v43 and has_both:
            b_nn = paired_bootstrap_diff(yt, p_v43[:, t_i], p_nonan[:, t_i], n_boot=n_boot, seed=CONFIG["seed"] + seed_offset + t_i)
            b_na = paired_bootstrap_diff(yt, p_v43[:, t_i], p_native[:, t_i], n_boot=n_boot, seed=CONFIG["seed"] + seed_offset + 500 + t_i)
            row.update({
                "delta_auc_vs_nonan": b_nn["d_auc"],
                "delta_auc_vs_nonan_lo": b_nn["d_auc_lo"],
                "delta_auc_vs_nonan_hi": b_nn["d_auc_hi"],
                "p_auc_vs_nonan": b_nn["p_auc"],
                "delta_ap_vs_nonan": b_nn["d_ap"],
                "p_ap_vs_nonan": b_nn["p_ap"],
                "delta_auc_vs_native": b_na["d_auc"],
                "delta_auc_vs_native_lo": b_na["d_auc_lo"],
                "delta_auc_vs_native_hi": b_na["d_auc_hi"],
                "p_auc_vs_native": b_na["p_auc"],
                "delta_ap_vs_native": b_na["d_ap"],
                "p_ap_vs_native": b_na["p_ap"],
            })
        else:
            for k in (
                "delta_auc_vs_nonan", "delta_auc_vs_nonan_lo", "delta_auc_vs_nonan_hi", "p_auc_vs_nonan",
                "delta_ap_vs_nonan", "p_ap_vs_nonan",
                "delta_auc_vs_native", "delta_auc_vs_native_lo", "delta_auc_vs_native_hi", "p_auc_vs_native",
                "delta_ap_vs_native", "p_ap_vs_native",
            ):
                row[k] = float("nan")
        rows.append(row)

    df_tasks = pd.DataFrame(rows)
    df_tasks["fdr_q_auc_vs_nonan"] = bh_fdr(df_tasks["p_auc_vs_nonan"].values)
    df_tasks["fdr_q_ap_vs_nonan"] = bh_fdr(df_tasks["p_ap_vs_nonan"].values)
    df_tasks["fdr_q_auc_vs_native"] = bh_fdr(df_tasks["p_auc_vs_native"].values)
    df_tasks["fdr_q_ap_vs_native"] = bh_fdr(df_tasks["p_ap_vs_native"].values)

    # Macro Mean row
    macro_row = {
        "slice": slice_name,
        "row_type": "MACRO",
        "task_id": "MACRO",
        "task_name": "macro_mean_15_tasks",
        "label_en": "MACRO MEAN (15 Tasks)",
        "n_valid_test": int(len(Y_eval)),
        "n_pos_test": int(df_tasks["n_pos_test"].sum()),
        "prev_pct": float(df_tasks["prev_pct"].mean()),
    }
    mean_cols = [
        "xgb_nonan_auc", "xgb_nonan_ap", "xgb_nonan_ece", "xgb_nonan_pred_true", "xgb_nonan_dca_nb1k",
        "xgb_native_auc", "xgb_native_ap", "xgb_native_ece", "xgb_native_pred_true", "xgb_native_dca_nb1k",
        "v43_auc", "v43_ap", "v43_ece", "v43_pred_true", "v43_dca_nb1k",
        "delta_auc_vs_nonan", "delta_ap_vs_nonan", "delta_auc_vs_native", "delta_ap_vs_native",
    ]
    for opt_c in ("xgb_nonan_auc_drop", "xgb_native_auc_drop", "v43_auc_drop"):
        if opt_c in df_tasks.columns:
            mean_cols.append(opt_c)
    for col in mean_cols:
        macro_row[col] = float(df_tasks[col].mean())
    for fp_col in ("xgb_nonan_dca_fp", "xgb_native_dca_fp", "v43_dca_fp"):
        macro_row[fp_col] = int(df_tasks[fp_col].sum())

    # 24h Acute Composite row
    mc = ~np.isnan(y_comp_eval)
    n_c_valid = int(np.sum(mc))
    n_c_pos = int(np.sum(y_comp_eval[mc] > 0.5))
    c_both = (n_c_valid > 0 and n_c_pos > 0 and n_c_pos < n_c_valid)

    def _comp_m(pc):
        if pc is None or not c_both:
            return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), 0
        nb_v, fp_v = dca_metrics(y_comp_eval, pc, 1.0 / 3.0)
        return (
            float(roc_auc_score(y_comp_eval[mc], pc[mc])),
            float(average_precision_score(y_comp_eval[mc], pc[mc])),
            compute_adaptive_ece(y_comp_eval, pc),
            compute_pred_true_ratio(y_comp_eval, pc),
            nb_v,
            fp_v,
        )

    ca_nn, cap_nn, ce_nn, cr_nn, cnb_nn, cfp_nn = _comp_m(p_comp_nonan)
    ca_na, cap_na, ce_na, cr_na, cnb_na, cfp_na = _comp_m(p_comp_native)
    ca_v4, cap_v4, ce_v4, cr_v4, cnb_v4, cfp_v4 = _comp_m(p_comp_v43)

    comp_row = {
        "slice": slice_name,
        "row_type": "COMP24H",
        "task_id": "COMP_24H",
        "task_name": "composite_24h_core_acute",
        "label_en": "24h Core Composite (8)",
        "n_valid_test": n_c_valid,
        "n_pos_test": n_c_pos,
        "prev_pct": 100.0 * float(n_c_pos / max(n_c_valid, 1)),
        "xgb_nonan_auc": ca_nn, "xgb_nonan_ap": cap_nn, "xgb_nonan_ece": ce_nn, "xgb_nonan_pred_true": cr_nn, "xgb_nonan_dca_nb1k": cnb_nn, "xgb_nonan_dca_fp": cfp_nn,
        "xgb_native_auc": ca_na, "xgb_native_ap": cap_na, "xgb_native_ece": ce_na, "xgb_native_pred_true": cr_na, "xgb_native_dca_nb1k": cnb_na, "xgb_native_dca_fp": cfp_na,
        "v43_auc": ca_v4, "v43_ap": cap_v4, "v43_ece": ce_v4, "v43_pred_true": cr_v4, "v43_dca_nb1k": cnb_v4, "v43_dca_fp": cfp_v4,
    }
    if p_comp_v43 is not None and c_both:
        bc_nn = paired_bootstrap_diff(y_comp_eval, p_comp_v43, p_comp_nonan, n_boot=n_boot, seed=CONFIG["seed"] + seed_offset + 901)
        bc_na = paired_bootstrap_diff(y_comp_eval, p_comp_v43, p_comp_native, n_boot=n_boot, seed=CONFIG["seed"] + seed_offset + 902)
        comp_row.update({
            "delta_auc_vs_nonan": bc_nn["d_auc"], "delta_auc_vs_nonan_lo": bc_nn["d_auc_lo"], "delta_auc_vs_nonan_hi": bc_nn["d_auc_hi"],
            "p_auc_vs_nonan": bc_nn["p_auc"], "fdr_q_auc_vs_nonan": bc_nn["p_auc"], "delta_ap_vs_nonan": bc_nn["d_ap"], "p_ap_vs_nonan": bc_nn["p_ap"],
            "delta_auc_vs_native": bc_na["d_auc"], "delta_auc_vs_native_lo": bc_na["d_auc_lo"], "delta_auc_vs_native_hi": bc_na["d_auc_hi"],
            "p_auc_vs_native": bc_na["p_auc"], "fdr_q_auc_vs_native": bc_na["p_auc"], "delta_ap_vs_native": bc_na["d_ap"], "p_ap_vs_native": bc_na["p_ap"],
        })

    return pd.concat([df_tasks, pd.DataFrame([macro_row, comp_row])], ignore_index=True)


# ==========================================
# 3. 5-Fold XGBoost 訓練與 R0 / R2 推論校準引擎
# ==========================================
def run_5fold_xgb_variant(
    variant_name: str,
    X_tv: np.ndarray,
    Y_tv: np.ndarray,
    X_test_r0: np.ndarray,
    X_test_r2: np.ndarray,
    fold_splits: list,
    impute_median: bool = True,
):
    n_tv, num_tasks = Y_tv.shape
    n_te = len(X_test_r0)
    n_folds = len(fold_splits)

    oof_logits = np.full((n_tv, num_tasks), np.nan, dtype=np.float32)
    test_r0_fold_logits = np.zeros((n_folds, n_te, num_tasks), dtype=np.float32)
    test_r2_fold_logits = np.zeros((n_folds, n_te, num_tasks), dtype=np.float32)

    print(f"\n================ 訓練 5-Fold 純表格對照組: {variant_name} (impute_median={impute_median}) ================")
    t_start_all = time.time()

    for f_idx, (tr_idx, va_idx) in enumerate(fold_splits):
        t0 = time.time()
        X_tr = X_tv[tr_idx].copy()
        X_va = X_tv[va_idx].copy()
        X_te_r0 = X_test_r0.copy()
        X_te_r2 = X_test_r2.copy()

        if impute_median:
            col_med = np.nanmedian(X_tr, axis=0)
            col_med = np.where(np.isnan(col_med), 0.0, col_med).astype(np.float32)
            for mat in (X_tr, X_va, X_te_r0, X_te_r2):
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
                oof_logits[va_idx, t_i] = const_lg
                test_r0_fold_logits[f_idx, :, t_i] = const_lg
                test_r2_fold_logits[f_idx, :, t_i] = const_lg
                continue

            clf = xgb.XGBClassifier(
                **CONFIG["xgb_params"],
                random_state=CONFIG["seed"] + f_idx * 100 + t_i,
            )
            clf.fit(
                X_tr[m_tr], yt_tr,
                eval_set=[(X_va[m_va], yt_va)],
                verbose=False,
            )
            oof_logits[va_idx, t_i] = clf.predict(X_va, output_margin=True).astype(np.float32)
            test_r0_fold_logits[f_idx, :, t_i] = clf.predict(X_te_r0, output_margin=True).astype(np.float32)
            test_r2_fold_logits[f_idx, :, t_i] = clf.predict(X_te_r2, output_margin=True).astype(np.float32)

        va_aucs = [
            roc_auc_score(Y_tv[va_idx, t][~np.isnan(Y_tv[va_idx, t])], sigmoid_np(oof_logits[va_idx, t][~np.isnan(Y_tv[va_idx, t])]))
            for t in range(num_tasks)
            if len(np.unique(Y_tv[va_idx, t][~np.isnan(Y_tv[va_idx, t])])) > 1
        ]
        print(f"  ✅ Fold {f_idx+1}/{n_folds} 完成 ({time.time()-t0:5.1f}s) | Val Raw Macro ROC-AUC: {np.mean(va_aucs):.4f}")

    # Cross-Fitted (LOFO) Logit 校準 + 機率空間 5-Fold 集成 + 臨床單調性約束
    oof_probs_cal = np.full_like(oof_logits, np.nan, dtype=np.float32)
    for f_idx, (tr_idx, va_idx) in enumerate(fold_splits):
        f_t, f_b = fit_logit_calibrator_v41(Y_tv[tr_idx], oof_logits[tr_idx])
        oof_probs_cal[va_idx] = apply_logit_calibrator(oof_logits[va_idx], f_t, f_b)

    final_temps, final_biases = fit_logit_calibrator_v41(Y_tv, oof_logits)
    te_r0_fold_cal = np.stack(
        [apply_logit_calibrator(test_r0_fold_logits[k], final_temps, final_biases) for k in range(n_folds)],
        axis=0,
    )
    te_r2_fold_cal = np.stack(
        [apply_logit_calibrator(test_r2_fold_logits[k], final_temps, final_biases) for k in range(n_folds)],
        axis=0,
    )
    te_r0_probs_cal = apply_clinical_monotonicity(np.mean(te_r0_fold_cal, axis=0).astype(np.float32))
    te_r2_probs_cal = apply_clinical_monotonicity(np.mean(te_r2_fold_cal, axis=0).astype(np.float32))
    print(f"🎯 {variant_name} 全 5 折訓練與 R0/R2 推論完成，總耗時 {time.time()-t_start_all:.1f}s")
    return oof_probs_cal, te_r0_probs_cal, te_r2_probs_cal, final_temps, final_biases


# ==========================================
# 4. 視覺化輸出 (300 DPI Morandi 論文對照圖)
# ==========================================
def plot_slice_comparison_figure(df_cmp: pd.DataFrame, out_png: Path, suptitle: str, subtitle: str):
    rows_plot = df_cmp[df_cmp["row_type"].isin(["TASK", "MACRO", "COMP24H"])].reset_index(drop=True)
    y = np.arange(len(rows_plot))
    labels = rows_plot["label_en"].tolist()

    auc_no_nan = rows_plot["xgb_nonan_auc"].values.astype(float)
    auc_native = rows_plot["xgb_native_auc"].values.astype(float)
    auc_v43 = rows_plot["v43_auc"].values.astype(float)

    d_no_nan = rows_plot["delta_auc_vs_nonan"].values.astype(float)
    d_lo = rows_plot["delta_auc_vs_nonan_lo"].values.astype(float)
    d_hi = rows_plot["delta_auc_vs_nonan_hi"].values.astype(float)
    q_no_nan = rows_plot["fdr_q_auc_vs_nonan"].values.astype(float)

    d_nat = rows_plot["delta_auc_vs_native"].values.astype(float)
    d_nat_lo = rows_plot["delta_auc_vs_native_lo"].values.astype(float)
    d_nat_hi = rows_plot["delta_auc_vs_native_hi"].values.astype(float)

    fig = plt.figure(figsize=(16.2, 9.6), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.04], wspace=0.08, left=0.16, right=0.975, top=0.85, bottom=0.17)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)

    for ax in (ax1, ax2):
        for sep in (5.5, 7.5, 14.5):
            ax.axhline(sep, color="#495057", ls="--" if sep < 14 else "-", lw=1.1 if sep < 14 else 1.4, alpha=0.8)
        ax.axhspan(14.55, len(rows_plot) - 0.5, color="#EEF3F8", alpha=0.75, zorder=0)

    for i in range(len(rows_plot)):
        vals_i = [v for v in (auc_no_nan[i], auc_native[i], auc_v43[i]) if np.isfinite(v)]
        if len(vals_i) >= 2:
            ax1.plot([min(vals_i), max(vals_i)], [y[i], y[i]], color="#ADB5BD", lw=2.0, zorder=2)

    m_nonan = float(df_cmp.loc[df_cmp["task_id"] == "MACRO", "xgb_nonan_auc"].iloc[0])
    m_nat = float(df_cmp.loc[df_cmp["task_id"] == "MACRO", "xgb_native_auc"].iloc[0])
    m_v43 = float(df_cmp.loc[df_cmp["task_id"] == "MACRO", "v43_auc"].iloc[0])

    ax1.scatter(auc_no_nan, y, s=62, color=COLOR_YELLOW, edgecolor="#7F5539", marker="D", lw=0.8, zorder=4,
                label=f"Tabular XGBoost (Median Imp., No NaN Flags; Macro {m_nonan:.3f})")
    ax1.scatter(auc_native, y, s=62, color=COLOR_GREEN, edgecolor="#2D4739", marker="^", lw=0.8, zorder=5,
                label=f"Tabular XGBoost (Native NaN Branch / MNAR; Macro {m_nat:.3f})")
    ax1.scatter(auc_v43, y, s=74, color=COLOR_NAVY, edgecolor="white", marker="o", lw=0.9, zorder=6,
                label=f"v4.3 Multimodal (12-Lead ECG + Tab, No NaN Flags; Macro {m_v43:.3f})")

    ax1.set_xlim(0.50, 0.995)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.1, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Hold-out Test ROC-AUC", fontsize=10.0, fontweight="bold")
    ax1.set_title("(A) Same-Benchmark Discrimination: Tabular XGBoost vs. v4.3", fontsize=11.4, fontweight="bold", pad=10)
    ax1.grid(axis="x", ls=":", alpha=0.55)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.085), ncol=1, fontsize=8.2, frameon=True, facecolor="#FAFAFA")

    ax2.axvline(0.0, color="#6C757D", ls="--", lw=1.1, zorder=2)
    dy = 0.16
    ax2.errorbar(
        d_no_nan, y - dy,
        xerr=[np.maximum(0, d_no_nan - d_lo), np.maximum(0, d_hi - d_no_nan)],
        fmt="s", color=COLOR_RED, ecolor=COLOR_RED, elinewidth=1.5, capsize=2.8, markersize=5.6, zorder=6,
        label=f"v4.3 − XGBoost (Median Imp., No NaN Flags; Macro {m_v43 - m_nonan:+.3f})",
    )
    ax2.errorbar(
        d_nat, y + dy,
        xerr=[np.maximum(0, d_nat - d_nat_lo), np.maximum(0, d_nat_hi - d_nat)],
        fmt="o", color=COLOR_SLATE, ecolor=COLOR_SLATE, elinewidth=1.35, capsize=2.6, markersize=5.0, zorder=5,
        label=f"v4.3 − XGBoost (Native NaN Branch; Macro {m_v43 - m_nat:+.3f})",
    )

    for i in range(len(rows_plot)):
        if np.isfinite(d_no_nan[i]):
            qv = q_no_nan[i]
            star = "***" if (np.isfinite(qv) and qv < 0.005) else ("*" if (np.isfinite(qv) and qv < 0.05) else "")
            x_pos = (d_hi[i] if np.isfinite(d_hi[i]) else d_no_nan[i]) + 0.006
            ax2.text(x_pos, y[i] - dy, f"{d_no_nan[i]:+.3f}{star}", va="center", ha="left",
                     fontsize=7.9, fontweight="bold" if star else "normal", color="#8C2D23" if star else "#495057")

    all_lo_vals = np.concatenate([d_lo, d_nat_lo, d_no_nan, d_nat])
    all_hi_vals = np.concatenate([d_hi, d_nat_hi, d_no_nan, d_nat])
    finite_lo = all_lo_vals[np.isfinite(all_lo_vals)]
    finite_hi = all_hi_vals[np.isfinite(all_hi_vals)]
    x2_lo = min(-0.025, float(np.min(finite_lo)) - 0.015) if len(finite_lo) > 0 else -0.03
    x2_hi = max(0.15, float(np.max(finite_hi)) + 0.052) if len(finite_hi) > 0 else 0.20
    ax2.set_xlim(x2_lo, x2_hi)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", left=False)
    ax2.set_xlabel("Paired Bootstrap ΔROC-AUC (95% CI, 1,000 Resamples)", fontsize=10.0, fontweight="bold")
    ax2.set_title("(B) Incremental Value of 12-Lead ECG + Multimodal Architecture", fontsize=11.4, fontweight="bold", pad=10)
    ax2.grid(axis="x", ls=":", alpha=0.55)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.085), ncol=1, fontsize=8.2, frameon=True, facecolor="#FAFAFA")

    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.955, color="#111111")
    fig.text(0.54, 0.908, subtitle, ha="center", va="center", fontsize=8.9, color="#495057")
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"📈 已輸出 300 DPI 對照圖: {out_png}")


def plot_three_slices_executive_figure(
    df_s1: pd.DataFrame,
    df_s2: pd.DataFrame,
    df_s3: pd.DataFrame,
    n_full: int,
    n_complete: int,
    out_png: Path,
    v43_r2_uncal_t06_ratio: float = np.nan,
):
    """
    3-Panel 論文總覽圖:
      (A) 三大切片 Macro ROC-AUC 對比 (Full / Complete-Vitals Clean / R2 No-Vitals)
      (B) 三大切片 24h Acute Composite ROC-AUC 對比
      (C) Slice 3 (R2 No-Vitals) 隱性 MNAR 機率膨脹倍率 (Macro Pred/True 與 T06 Cardiac Arrest Pred/True)
    """
    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(17.2, 5.8),
        gridspec_kw={"width_ratios": [1.15, 1.15, 1.0], "wspace": 0.25},
        facecolor="white",
    )

    def _get(df, tid, col):
        sub = df.loc[df["task_id"] == tid, col]
        return float(sub.iloc[0]) if len(sub) > 0 and np.isfinite(sub.iloc[0]) else np.nan

    x_sl = np.arange(3)
    w = 0.25
    sl_labels = [
        f"Slice 1: Full Test\n(R0, N={n_full:,})",
        f"Slice 2: Complete Vitals\n(Clean No-MNAR, n={n_complete:,})",
        f"Slice 3: No-Vitals Stress\n(R2, N={n_full:,})",
    ]
    v_nn = [_get(df_s1, "MACRO", "xgb_nonan_auc"), _get(df_s2, "MACRO", "xgb_nonan_auc"), _get(df_s3, "MACRO", "xgb_nonan_auc")]
    v_na = [_get(df_s1, "MACRO", "xgb_native_auc"), _get(df_s2, "MACRO", "xgb_native_auc"), _get(df_s3, "MACRO", "xgb_native_auc")]
    v_43 = [_get(df_s1, "MACRO", "v43_auc"), _get(df_s2, "MACRO", "v43_auc"), _get(df_s3, "MACRO", "v43_auc")]

    b1 = axA.bar(x_sl - w, v_nn, width=w, color=COLOR_YELLOW, alpha=0.90, edgecolor="#7F5539", lw=0.7, label="XGBoost (Median Imp., No NaN)")
    b2 = axA.bar(x_sl,     v_na, width=w, color=COLOR_GREEN,  alpha=0.88, edgecolor="#2D4739", lw=0.7, label="XGBoost (Native NaN / MNAR)")
    b3 = axA.bar(x_sl + w, v_43, width=w, color=COLOR_NAVY,   alpha=0.94, edgecolor="white",   lw=0.7, label="v4.3 Multimodal (ECG + Tab)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                axA.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    max_a = max([v for v in (v_nn + v_na + v_43) if np.isfinite(v)] + [0.90])
    axA.set_xticks(x_sl)
    axA.set_xticklabels(sl_labels, fontsize=7.8, fontweight="bold")
    axA.set_ylim(0.50, min(1.03, max(0.95, max_a + 0.065)))
    axA.set_ylabel("Macro ROC-AUC (15 Tasks)", fontsize=9.5, fontweight="bold")
    axA.set_title("(A) Macro ROC-AUC Across 3 Evaluation Slices", fontsize=10.6, fontweight="bold", pad=10)
    axA.grid(axis="y", ls=":", alpha=0.5)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=1, fontsize=7.6, frameon=True, facecolor="#FAFAFA")

    c_nn = [_get(df_s1, "COMP_24H", "xgb_nonan_auc"), _get(df_s2, "COMP_24H", "xgb_nonan_auc"), _get(df_s3, "COMP_24H", "xgb_nonan_auc")]
    c_na = [_get(df_s1, "COMP_24H", "xgb_native_auc"), _get(df_s2, "COMP_24H", "xgb_native_auc"), _get(df_s3, "COMP_24H", "xgb_native_auc")]
    c_43 = [_get(df_s1, "COMP_24H", "v43_auc"), _get(df_s2, "COMP_24H", "v43_auc"), _get(df_s3, "COMP_24H", "v43_auc")]

    cb1 = axB.bar(x_sl - w, c_nn, width=w, color=COLOR_YELLOW, alpha=0.90, edgecolor="#7F5539", lw=0.7, label="XGBoost (Median Imp., No NaN)")
    cb2 = axB.bar(x_sl,     c_na, width=w, color=COLOR_GREEN,  alpha=0.88, edgecolor="#2D4739", lw=0.7, label="XGBoost (Native NaN / MNAR)")
    cb3 = axB.bar(x_sl + w, c_43, width=w, color=COLOR_TEAL,   alpha=0.94, edgecolor="white",   lw=0.7, label="v4.3 Multimodal (ECG + Tab)")
    for bars in (cb1, cb2, cb3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                axB.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    max_b = max([v for v in (c_nn + c_na + c_43) if np.isfinite(v)] + [0.90])
    axB.set_xticks(x_sl)
    axB.set_xticklabels(sl_labels, fontsize=7.8, fontweight="bold")
    axB.set_ylim(0.50, min(1.03, max(0.95, max_b + 0.065)))
    axB.set_ylabel("24h Core Composite ROC-AUC (8 Acute Tasks)", fontsize=9.5, fontweight="bold")
    axB.set_title("(B) 24h Acute Composite Across 3 Slices", fontsize=10.6, fontweight="bold", pad=10)
    axB.grid(axis="y", ls=":", alpha=0.5)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=1, fontsize=7.6, frameon=True, facecolor="#FAFAFA")

    x_inf = np.arange(2)
    r_nn = [_get(df_s3, "MACRO", "xgb_nonan_pred_true"), _get(df_s3, "Task_06", "xgb_nonan_pred_true")]
    r_na = [_get(df_s3, "MACRO", "xgb_native_pred_true"), _get(df_s3, "Task_06", "xgb_native_pred_true")]
    r_43 = [_get(df_s3, "MACRO", "v43_pred_true"), _get(df_s3, "Task_06", "v43_pred_true")]

    axC.axhspan(0.90, 1.10, color="#E8F5E9", alpha=0.70, zorder=0, label="Ideal ±10% Band (1.0×)")
    axC.axhline(1.0, color=COLOR_TEAL, ls="--", lw=1.2, zorder=1)
    rb1 = axC.bar(x_inf - w, r_nn, width=w, color=COLOR_YELLOW, alpha=0.90, edgecolor="#7F5539", lw=0.7, zorder=3, label="XGBoost R2 (NoNaN)")
    rb2 = axC.bar(x_inf,     r_na, width=w, color=COLOR_RED,    alpha=0.88, edgecolor="#7A1C1C", lw=0.7, zorder=3, label="XGBoost R2 (NativeNaN)")
    rb3 = axC.bar(x_inf + w, r_43, width=w, color=COLOR_TEAL,   alpha=0.96, edgecolor="white",   lw=0.7, zorder=3, label="v4.3 R2 + OOF Recal")
    for bars in (rb1, rb2, rb3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                axC.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    if np.isfinite(v43_r2_uncal_t06_ratio):
        axC.scatter([1 + w], [v43_r2_uncal_t06_ratio], color="#7A1C1C", marker="x", s=60, lw=1.9, zorder=5,
                    label=f"v4.3 R2 Uncal T06 ({v43_r2_uncal_t06_ratio:.2f}×)")
    max_r = max([v for v in (r_nn + r_na + r_43 + [v43_r2_uncal_t06_ratio]) if np.isfinite(v)] + [2.0])
    axC.set_xticks(x_inf)
    axC.set_xticklabels(["15-Task Macro\nPred / True", "T06 Cardiac Arrest\nPred / True"], fontsize=8.4, fontweight="bold")
    axC.set_ylim(0.0, max_r * 1.24)
    axC.set_ylabel("Mean Predicted / Observed Ratio (1.0× = Ideal)", fontsize=9.2, fontweight="bold")
    axC.set_title("(C) R2 No-Vitals MNAR Calibration Inflation", fontsize=10.6, fontweight="bold", pad=10)
    axC.grid(axis="y", ls=":", alpha=0.5)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=2, fontsize=7.1, frameon=True, facecolor="#FAFAFA")

    fig.suptitle("Three-Slice Same-Benchmark Audit: Pure Tabular XGBoost vs. v4.3 Multimodal CDSS",
                 fontsize=13.4, fontweight="bold", y=0.975, color="#111111")
    fig.subplots_adjust(left=0.055, right=0.98, top=0.875, bottom=0.255, wspace=0.25)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"📈 已輸出 300 DPI 三切片總覽圖: {out_png}")


# ==========================================
# 5. 主執行流程
# ==========================================
def main():
    data_dir = Path(CONFIG["data_dir"])
    v43_dir = data_dir / CONFIG["v43_model_dir_name"]
    out_dir = v43_dir / CONFIG["out_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / CONFIG["schema_json_name"], "r", encoding="utf-8") as f:
        schema = json.load(f)
    assert schema["task_names"] == TASK_NAMES, "❌ schema 任務順序與 TASK_NAMES 不一致！"

    df_tv = pd.read_pickle(data_dir / CONFIG["train_val_pkl_name"]).reset_index(drop=True)
    df_te = pd.read_pickle(data_dir / CONFIG["test_pkl_name"]).reset_index(drop=True)
    groups_tv = get_patient_groups(df_tv)
    groups_te = get_patient_groups(df_te)
    assert len(set(groups_tv).intersection(set(groups_te))) == 0, "❌ TrainVal 與 Test 病患重疊！"

    X_tv, Y_tv, feat_names = extract_prehospital_tabular_matrix(df_tv, schema)
    X_te_r0, Y_te, feat_names_te = extract_prehospital_tabular_matrix(df_te, schema)
    assert feat_names == feat_names_te

    vital6_cols = [i for i, nm in enumerate(feat_names) if any(nm.startswith(p) for p in PRIMARY_VITAL_PREFIXES)]
    r2_mask_cols = [i for i, nm in enumerate(feat_names) if any(nm.startswith(p) for p in R2_MASK_PREFIXES)]
    assert len(vital6_cols) == 6, f"❌ 預期找到 6 項原始生命徵象，實際找到 {len(vital6_cols)}: {[feat_names[i] for i in vital6_cols]}"

    complete_all6_mask = ~np.any(np.isnan(X_te_r0[:, vital6_cols]), axis=1)
    has_any_vital_mask = ~np.all(np.isnan(X_te_r0[:, vital6_cols]), axis=1)
    X_te_r2 = X_te_r0.copy()
    X_te_r2[:, r2_mask_cols] = np.nan

    print(f"📊 院前精簡表格特徵 ({len(feat_names)} 維): {feat_names}")
    print(f"   TrainVal: {X_tv.shape} | Hold-out Test (Slice 1): {X_te_r0.shape}")
    print(f"   Slice 2 Complete-Vitals (6 項全齊，無 MNAR 捷徑): n = {int(complete_all6_mask.sum()):,} ({100.0*complete_all6_mask.mean():.1f}%)")
    print(f"   Reference Has-Any-Vital (非 6 項全缺，對應 Tab 5): n = {int(has_any_vital_mask.sum()):,} ({100.0*has_any_vital_mask.mean():.1f}%)")
    print(f"   Slice 3 R2 No-Vitals 遮蔽欄位 ({len(r2_mask_cols)} 維): {[feat_names[i] for i in r2_mask_cols]}")

    strat_y_tv = build_rarest_positive_strat_target(Y_tv)
    sgkf = StratifiedGroupKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_splits = list(sgkf.split(df_tv, strat_y_tv, groups=groups_tv))

    oof_nonan, te_r0_nonan, te_r2_nonan, _, _ = run_5fold_xgb_variant(
        "XGB_Tab_NoNaN", X_tv, Y_tv, X_te_r0, X_te_r2, fold_splits, impute_median=True
    )
    oof_native, te_r0_native, te_r2_native, _, _ = run_5fold_xgb_variant(
        "XGB_Tab_NativeNaN", X_tv, Y_tv, X_te_r0, X_te_r2, fold_splits, impute_median=False
    )

    deploy_npz_path = v43_dir / "deployment_calibration_and_preds_v4_3.npz"
    if not deploy_npz_path.exists():
        raise FileNotFoundError(f"❌ 找不到 v4.3 部署檔 {deploy_npz_path}！")
    v43_npz = np.load(deploy_npz_path)
    oof_v43 = v43_npz["oof_probs_cal"].astype(np.float32)
    te_r0_v43 = v43_npz["test_probs_cal"].astype(np.float32)

    te_r2_v43 = None
    v43_r2_comp_t, v43_r2_comp_b = None, None
    novitals_npz_path = v43_dir / "novitals_calibrator_v4_3.npz"
    if novitals_npz_path.exists():
        nv_npz = np.load(novitals_npz_path, allow_pickle=True)
        if "test_novitals_probs_cal" in nv_npz:
            te_r2_v43 = nv_npz["test_novitals_probs_cal"].astype(np.float32)
            v43_r2_comp_t = float(nv_npz["novitals_comp_temp"].item()) if "novitals_comp_temp" in nv_npz else None
            v43_r2_comp_b = float(nv_npz["novitals_comp_bias"].item()) if "novitals_comp_bias" in nv_npz else None
            print(f"✅ 已載入 v4.3 R2 OOF 截距校正預測檔: {novitals_npz_path.name} (形狀 {te_r2_v43.shape})")
    else:
        print(f"⚠️ 未找到 {novitals_npz_path.name}，Slice 3 將僅輸出 XGBoost R2 數據。")

    v43_r2_uncal_t06_ratio = np.nan
    recal_csv_path = v43_dir / "stress_test" / "v4_3_novitals_oof_recal_validation.csv"
    if recal_csv_path.exists():
        df_rc_ref = pd.read_csv(recal_csv_path)
        t06_rc = df_rc_ref[df_rc_ref["task_id"] == "Task_06"]
        if len(t06_rc) > 0 and "R2_before_ratio_prev" in t06_rc.columns:
            v43_r2_uncal_t06_ratio = float(t06_rc["R2_before_ratio_prev"].iloc[0])

    y_tv_comp = compute_composite_binary_label(Y_tv)
    y_te_comp = compute_composite_binary_label(Y_te)

    c_t_nn, c_b_nn = fit_composite_params(y_tv_comp, oof_nonan)
    c_t_na, c_b_na = fit_composite_params(y_tv_comp, oof_native)
    c_t_v4, c_b_v4 = fit_composite_params(y_tv_comp, oof_v43)

    p_comp_r0_nonan = apply_composite_params(te_r0_nonan, c_t_nn, c_b_nn)
    p_comp_r0_native = apply_composite_params(te_r0_native, c_t_na, c_b_na)
    p_comp_r0_v43 = apply_composite_params(te_r0_v43, c_t_v4, c_b_v4)

    p_comp_r2_nonan = apply_composite_params(te_r2_nonan, c_t_nn, c_b_nn)
    p_comp_r2_native = apply_composite_params(te_r2_native, c_t_na, c_b_na)
    p_comp_r2_v43 = (
        apply_composite_params(
            te_r2_v43,
            v43_r2_comp_t if v43_r2_comp_t is not None else c_t_v4,
            v43_r2_comp_b if v43_r2_comp_b is not None else c_b_v4,
        )
        if te_r2_v43 is not None else None
    )

    print(f"\n🔬 執行 Slice 1 [Full Hold-out Test, N={len(Y_te):,}] 配對 Bootstrap ({CONFIG['n_bootstrap']} 次)...")
    df_s1 = evaluate_slice_table(
        "Slice1_Full_Test_R0",
        Y_te, y_te_comp,
        te_r0_nonan, te_r0_native, te_r0_v43,
        p_comp_r0_nonan, p_comp_r0_native, p_comp_r0_v43,
        n_boot=CONFIG["n_bootstrap"], seed_offset=0,
    )

    print(f"🔬 執行 Slice 2 [Complete-Vitals Clean Subgroup, n={int(complete_all6_mask.sum()):,}] 配對 Bootstrap ({CONFIG['n_bootstrap']} 次)...")
    df_s2 = evaluate_slice_table(
        "Slice2_Complete_All6_Vitals",
        Y_te[complete_all6_mask], y_te_comp[complete_all6_mask],
        te_r0_nonan[complete_all6_mask], te_r0_native[complete_all6_mask], te_r0_v43[complete_all6_mask],
        p_comp_r0_nonan[complete_all6_mask], p_comp_r0_native[complete_all6_mask], p_comp_r0_v43[complete_all6_mask],
        n_boot=CONFIG["n_bootstrap"], seed_offset=2000,
    )

    print(f"🔬 執行 Slice 3 [R2 No-Vitals Stress Test, N={len(Y_te):,}] 配對 Bootstrap ({CONFIG['n_bootstrap']} 次)...")
    df_s3 = evaluate_slice_table(
        "Slice3_R2_No_All_Vitals",
        Y_te, y_te_comp,
        te_r2_nonan, te_r2_native, te_r2_v43,
        p_comp_r2_nonan, p_comp_r2_native, p_comp_r2_v43,
        n_boot=CONFIG["n_bootstrap"], seed_offset=4000,
        p_nonan_r0=te_r0_nonan, p_native_r0=te_r0_native, p_v43_r0=te_r0_v43,
    )

    overview_rows = []
    for sl_lbl, df_sl in [
        (f"Slice 1: Full Test (R0, N={len(Y_te):,})", df_s1),
        (f"Slice 2: Complete All-6 Vitals (Clean No-MNAR, n={int(complete_all6_mask.sum()):,})", df_s2),
        (f"Slice 3: No-Vitals Stress Test (R2, N={len(Y_te):,})", df_s3),
    ]:
        mr = df_sl[df_sl["task_id"] == "MACRO"].iloc[0]
        cr = df_sl[df_sl["task_id"] == "COMP_24H"].iloc[0]
        t06 = df_sl[df_sl["task_id"] == "Task_06"].iloc[0]
        t_only = df_sl[df_sl["row_type"] == "TASK"]
        n_sig_nn = int(np.sum(t_only["fdr_q_auc_vs_nonan"].values < 0.05))
        n_sig_na = int(np.sum(t_only["fdr_q_auc_vs_native"].values < 0.05))
        overview_rows.append({
            "slice": sl_lbl,
            "n_samples": int(mr["n_valid_test"]),
            "xgb_nonan_macro_auc": float(mr["xgb_nonan_auc"]),
            "xgb_native_macro_auc": float(mr["xgb_native_auc"]),
            "v43_macro_auc": float(mr["v43_auc"]),
            "delta_macro_vs_nonan": float(mr["delta_auc_vs_nonan"]),
            "sig_tasks_vs_nonan": f"{n_sig_nn}/15",
            "delta_macro_vs_native": float(mr["delta_auc_vs_native"]),
            "sig_tasks_vs_native": f"{n_sig_na}/15",
            "xgb_nonan_comp24h_auc": float(cr["xgb_nonan_auc"]),
            "xgb_native_comp24h_auc": float(cr["xgb_native_auc"]),
            "v43_comp24h_auc": float(cr["v43_auc"]),
            "xgb_nonan_macro_pred_true": float(mr["xgb_nonan_pred_true"]),
            "xgb_native_macro_pred_true": float(mr["xgb_native_pred_true"]),
            "v43_macro_pred_true": float(mr["v43_pred_true"]),
            "xgb_nonan_t06_pred_true": float(t06["xgb_nonan_pred_true"]),
            "xgb_native_t06_pred_true": float(t06["xgb_native_pred_true"]),
            "v43_t06_pred_true": float(t06["v43_pred_true"]),
        })
    df_overview = pd.DataFrame(overview_rows)

    def _sub_summary(mask_sub):
        res = []
        for probs in (te_r0_nonan, te_r0_native, te_r0_v43):
            aucs, r_aps = [], []
            for t_i in range(len(TASK_NAMES)):
                ms = mask_sub & (~np.isnan(Y_te[:, t_i]))
                if len(np.unique(Y_te[ms, t_i])) > 1:
                    aucs.append(roc_auc_score(Y_te[ms, t_i], probs[ms, t_i]))
                    if t_i in RARE_PR_AUC_TASK_INDICES:
                        r_aps.append(average_precision_score(Y_te[ms, t_i], probs[ms, t_i]))
            res.append((float(np.mean(aucs)), float(np.mean(r_aps))))
        return res

    print("\n---------------- 輔助次群組 Macro ROC-AUC / Rare PR-AUC ----------------")
    extra_masks = [("Has-Any-Vital", has_any_vital_mask)]
    if "is_trauma" in df_te.columns:
        extra_masks.extend([
            ("Trauma", df_te["is_trauma"].values == 1),
            ("Non-Trauma", df_te["is_trauma"].values == 0),
        ])
    for lbl, m_sub in extra_masks:
        (a1, r1), (a2, r2), (a3, r3) = _sub_summary(m_sub)
        print(f"  [{lbl:13s} n={int(m_sub.sum()):5,}] XGB_NoNaN AUC={a1:.4f} (RarePR {r1:.4f}) | XGB_NativeNaN AUC={a2:.4f} (RarePR {r2:.4f}) | v4.3 AUC={a3:.4f} (RarePR {r3:.4f})")

    csv_s1 = out_dir / "baseline_xgb_vs_v4_3_comparison.csv"
    csv_s2 = out_dir / "baseline_xgb_vs_v4_3_complete_vitals.csv"
    csv_s3 = out_dir / "baseline_xgb_vs_v4_3_r2_novitals.csv"
    csv_ov = out_dir / "baseline_xgb_vs_v4_3_3slices_overview.csv"
    npz_out = out_dir / "baseline_xgb_preds_v4_3.npz"
    png_s1 = out_dir / "baseline_xgb_vs_v4_3_comparison.png"
    png_s2 = out_dir / "baseline_xgb_vs_v4_3_complete_vitals.png"
    png_3s = out_dir / "baseline_xgb_vs_v4_3_3slices_summary.png"

    df_s1.to_csv(csv_s1, index=False)
    df_s2.to_csv(csv_s2, index=False)
    df_s3.to_csv(csv_s3, index=False)
    df_overview.to_csv(csv_ov, index=False)

    np.savez_compressed(
        npz_out,
        feature_names=np.array(feat_names),
        complete_all6_mask=complete_all6_mask,
        has_any_vital_mask=has_any_vital_mask,
        oof_probs_xgb_nonan=oof_nonan,
        test_r0_probs_xgb_nonan=te_r0_nonan,
        test_r2_probs_xgb_nonan=te_r2_nonan,
        oof_probs_xgb_native=oof_native,
        test_r0_probs_xgb_native=te_r0_native,
        test_r2_probs_xgb_native=te_r2_native,
        test_comp_r0_xgb_nonan=p_comp_r0_nonan,
        test_comp_r0_xgb_native=p_comp_r0_native,
        test_comp_r0_v43=p_comp_r0_v43,
        test_comp_r2_xgb_nonan=p_comp_r2_nonan,
        test_comp_r2_xgb_native=p_comp_r2_native,
    )

    plot_slice_comparison_figure(
        df_s1, png_s1,
        suptitle=f"Slice 1 — Full Hold-out Test Comparison: Tabular XGBoost vs. v4.3 Multimodal (N = {len(Y_te):,})",
        subtitle="Identical 5-Fold StratifiedGroupKFold splits & 13 pre-hospital tabular features (No-ESI, no labs, blinded gender/ethnicity)",
    )
    plot_slice_comparison_figure(
        df_s2, png_s2,
        suptitle=f"Slice 2 — Complete-Vitals Clean Subgroup (Anti-MNAR Shortcut Audit, n = {int(complete_all6_mask.sum()):,})",
        subtitle="Restricted to visits with all 6 primary triage vitals recorded (eliminating all-6-missing crash-arrival MNAR shortcuts)",
    )
    plot_three_slices_executive_figure(
        df_s1, df_s2, df_s3,
        n_full=len(Y_te), n_complete=int(complete_all6_mask.sum()),
        out_png=png_3s, v43_r2_uncal_t06_ratio=v43_r2_uncal_t06_ratio,
    )

    print("\n================ 三切片同基準驗證總結 (XGBoost vs. v4.3) ================")
    for _, r in df_overview.iterrows():
        print(f"\n📌 {r['slice']}")
        print(f"   Macro AUC (15 tasks) : XGB_NoNaN = {r['xgb_nonan_macro_auc']:.4f} | XGB_NativeNaN = {r['xgb_native_macro_auc']:.4f} | v4.3 = {r['v43_macro_auc']:.4f}")
        print(f"   ΔMacro AUC (v4.3 −)  : vs NoNaN {r['delta_macro_vs_nonan']:+.4f} ({r['sig_tasks_vs_nonan']} FDR q<0.05) | vs NativeNaN {r['delta_macro_vs_native']:+.4f} ({r['sig_tasks_vs_native']} FDR q<0.05)")
        print(f"   24h Composite AUC    : XGB_NoNaN = {r['xgb_nonan_comp24h_auc']:.4f} | XGB_NativeNaN = {r['xgb_native_comp24h_auc']:.4f} | v4.3 = {r['v43_comp24h_auc']:.4f}")
        print(f"   Macro Pred/True      : XGB_NoNaN = {r['xgb_nonan_macro_pred_true']:.2f}× | XGB_NativeNaN = {r['xgb_native_macro_pred_true']:.2f}× | v4.3 = {r['v43_macro_pred_true']:.2f}×")
        print(f"   T06 Arrest Pred/True : XGB_NoNaN = {r['xgb_nonan_t06_pred_true']:.2f}× | XGB_NativeNaN = {r['xgb_native_t06_pred_true']:.2f}× | v4.3 = {r['v43_t06_pred_true']:.2f}×")

    print(f"\n✅ 全部輸出已存至目錄: {out_dir}")
    print(f"   • {csv_ov.name} (三切片精簡總覽表)")
    print(f"   • {csv_s1.name} / {csv_s2.name} / {csv_s3.name}")
    print(f"   • {png_3s.name} / {png_s1.name} / {png_s2.name}")


if __name__ == "__main__":
    main()
