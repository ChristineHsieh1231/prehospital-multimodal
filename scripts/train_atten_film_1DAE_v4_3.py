# ==========================================
# 檔名: train_atten_film_1DAE_v4_3.py
# 模型版本: v4.3 (方案 A：全 5-Fold 統一中庸 Embedding 初始化尺度 + 完整超參一致性防呆)
# 基準架構: 去 missing_mask + 去 vitals_acuity ESI + Modality Dropout + v3 無洩漏創傷特徵對接
# v4.3 核心更新 (修正 v4.2 5-Fold Embedding 尺度不一致與 std=0.05 過度壓制創傷特徵問題):
#   1. 統一全 5-Fold clin_cat_embeddings 初始化為中庸尺度 std=0.20 (並將 missing token index=0 歸零)，
#      兼顧初期破冰穩定度與創傷特徵之線性/反事實訊噪比
#   2. 保留 Epoch 1 鞍點守衛 (saddle_check_epoch=1, saddle_auc_floor=0.72, max_saddle_restarts=4)
#   3. 新增超參指紋防呆 (dae_sha256 + cat_emb_init_std + model_version)，嚴格杜絕跨折混搭不同超參權重
#   4. 每折訓練完自動印出 clin_cat_embeddings 尺度與 Trauma Token 距離，即時驗證 5 折表徵一致性
# ==========================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import resource
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    _target = min(65536, _hard) if _hard != resource.RLIM_INFINITY else 65536
    if _soft < _target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_target, _hard))
except Exception:
    pass

import copy
import gc
import hashlib
import json
import shutil
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import iirnotch, butter, freqz
from scipy.optimize import minimize

import multiprocessing
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, brier_score_loss

multiprocessing.set_start_method("spawn", force=True)
warnings.filterwarnings("ignore")
torch.multiprocessing.set_sharing_strategy("file_system")

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# MIMIC-IV-ECG 原生 12 導程通道順序 (已由 Goldberger 物理定律驗證: index 4 = aVF, index 5 = aVL)
LEAD_NAMES = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]

# 嚴格對齊階段 1 的 15 項任務順序
TASK_NAMES = [
    "deterioration_severe_hypoxemia",       # 0: Task_01
    "deterioration_ecmo",                   # 1: Task_02
    "deterioration_vasopressors",           # 2: Task_03
    "deterioration_inotropes",              # 3: Task_04
    "deterioration_mechanical_ventilation", # 4: Task_05
    "deterioration_cardiac_arrest",         # 5: Task_06
    "deterioration_icu_24h",                # 6: Task_07
    "deterioration_icu_stay",               # 7: Task_08
    "deterioration_mortality_1d",           # 8: Task_09
    "deterioration_mortality_7d",           # 9: Task_10
    "deterioration_mortality_28d",          # 10: Task_11
    "deterioration_mortality_90d",          # 11: Task_12
    "deterioration_mortality_180d",         # 12: Task_13
    "deterioration_mortality_365d",         # 13: Task_14
    "deterioration_mortality_stay",         # 14: Task_15
]

# 稀有/極度不平衡任務索引 (參與綜合 Checkpoint 評分的 Rare PR-AUC 子集)
RARE_PR_AUC_TASK_INDICES = [0, 1, 2, 3, 5, 8, 14]

# 分級臨床檢傷閾值搜尋規格: (beta, min_specificity, min_recall)
TASK_TRIAGE_CONFIG = {
    1:  (1.5, 0.965, 0.08),  # deterioration_ecmo
    3:  (1.2, 0.960, 0.08),  # deterioration_inotropes
    0:  (1.5, 0.930, 0.10),  # deterioration_severe_hypoxemia
    5:  (2.0, 0.935, 0.12),  # deterioration_cardiac_arrest
    8:  (2.0, 0.935, 0.12),  # deterioration_mortality_1d
    2:  (1.2, 0.950, 0.10),  # deterioration_vasopressors
    4:  (1.0, 0.955, 0.10),  # deterioration_mechanical_ventilation
    6:  (0.8, 0.960, 0.10),  # deterioration_icu_24h
    7:  (0.6, 0.965, 0.10),  # deterioration_icu_stay
    9:  (0.8, 0.960, 0.10),  # deterioration_mortality_7d
    10: (0.75, 0.960, 0.10), # deterioration_mortality_28d
    11: (0.75, 0.960, 0.10), # deterioration_mortality_90d
    12: (0.75, 0.960, 0.10), # deterioration_mortality_180d
    13: (0.75, 0.960, 0.10), # deterioration_mortality_365d
    14: (1.2, 0.960, 0.10),  # deterioration_mortality_stay
}

# 針對極高危急性 (Task 06) 與超稀有 (Task 15) 任務之防歸零護欄與分層 Bootstrap 中位數定錨設定
TASK_REDLINE_GUARDRAILS = {
    5: {  # Task_06: deterioration_cardiac_arrest
        "max_specificity": 0.982,
        "min_alert_rate": 0.018,
        "n_bootstrap": 200,
    },
    14: {  # Task_15: deterioration_mortality_stay
        "max_specificity": 0.985,
        "min_alert_rate": 0.015,
        "n_bootstrap": 200,
    },
}

# ==========================================
# 1. 超參數與路徑設定區
# ==========================================
CONFIG = {
    "model_version": "v4.3",
    "seed": 42,
    "n_folds": 5,

    # --- 階段 1 (v3 Trauma) 與階段 2 (DAE v2) 輸出路徑 ---
    "data_dir": os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")),
    "train_val_pkl_name": "train_val_df_v3_trauma.pkl",
    "test_pkl_name": "test_df_v3_trauma.pkl",
    "schema_json_name": "feature_schema_v3_trauma.json",
    "pretrained_dae_path": str(Path(os.environ.get("ECG_WEIGHTS_DIR", str(Path(__file__).resolve().parent.parent / "weights"))) / "morphology_dae_qrs_gate_v2_best.pth"),
    "pretrained_dae_cfg_path": str(Path(os.environ.get("ECG_WEIGHTS_DIR", str(Path(__file__).resolve().parent.parent / "weights"))) / "morphology_dae_qrs_gate_v2_config.json"),
    "save_dir_name": "saved_models_dual_debiased_v4_3",

    # --- DAE v2 預設對齊值 (啟動時由 morphology_dae_qrs_gate_v2_config.json 自動同步) ---
    "dae_base_ch": 32,
    "qrs_gate_thresh": 1.20,
    "qrs_gate_init_scale": 0.85,
    "ecg_clip_value": 12.0,
    "lead_names": LEAD_NAMES,

    # --- 多模態與殘差門控 PLR 參數 ---
    "in_channels": 12,
    "hidden_channels": 64,
    "d_model": 128,
    "n_heads": 4,
    "transformer_layers": 2,
    "dropout": 0.30,
    "num_tasks": 15,
    "cat_num_embeddings": 16,
    "cat_emb_dim": 4,
    "cat_emb_init_std": 0.20,         # [v4.3 方案 A] 統一中庸尺度初始化 clin_cat_embeddings，兼顧破冰穩定度與創傷訊噪比
    "plr_n_frequencies": 6,
    "plr_embed_dim": 6,
    "plr_sigma": 0.10,
    "plr_init_gate": 0.10,
    "clin_col_dropout": 0.12,
    "modality_dropout": 0.25,
    "use_missing_flags": False,
    "drop_esi": True,
    "use_trauma": True,
    "tab_zero_aug_prob": 0.15,
    "use_derived_vitals": True,

    # --- 訓練期延遲去偏誤參數 (推論期 100% 盲於性別/種族) ---
    "debias_age": False,
    "debias_start_epoch": 2.0,
    "adv_lambda_max": 0.30,
    "adv_loss_weight": 0.10,
    "cov_debias_weight": 0.20,
    "mono_loss_weight": 0.05,

    # --- 濾波後 ECG 幾何增強 + 濾波前物理假影 ---
    "ecg_shift_max": 400,
    "ecg_shift_prob": 0.65,
    "ecg_scale_low": 0.85,
    "ecg_scale_high": 1.15,
    "ecg_scale_prob": 0.65,
    "ecg_time_mask_prob": 0.25,
    "artifact_aug_prob": 0.40,
    "artifact_amp_scale_pos": 1.00,

    # --- DataLoader、15-Epoch Cosine 排程、延遲 EMA 與 Epoch 1 鞍點守衛 ---
    "batch_size": 256,
    "train_workers": 4,
    "eval_workers": 2,
    "epochs": 15,
    "warmup_epochs": 1.5,
    "lr_backbone": 1.5e-4,
    "lr_head": 4.5e-4,
    "min_lr_ratio": 0.02,
    "weight_decay": 1e-2,
    "max_grad_norm": 1.0,
    "cont_clip_value": 5.0,
    "early_stopping_patience": 5,
    "prior_bias_min": -3.8,
    "prior_bias_max": -0.5,
    "use_ema": True,
    "ema_start_epoch": 3,
    "ema_decay": 0.985,
    "saddle_check_epoch": 1,          # [修復] 提前至 Epoch 1 檢查，立即攔截慢熱折數
    "saddle_auc_floor": 0.72,         # [修復] 提高破冰門檻，未達 0.72 立刻重啟
    "max_saddle_restarts": 4,         # [修復] 允許最多重啟 4 次確保每折都順利破冰
    "pos_weight_dampen": 0.5,
    "pos_weight_max": 12.0,

    # --- Asymmetric Focal Loss 參數 ---
    "use_asymmetric_focal": True,
    "focal_gamma_pos": 0.5,
    "focal_gamma_neg": 1.5,
    "focal_loss_weight": 0.35,

    # --- 修復版校準正則化 ---
    "cal_min_pos_std_reg": 25,
    "cal_l2_temp_small": 0.15,
    "cal_l2_temp_std": 0.01,
    "cal_l2_bias": 1e-6,

    # --- 集成推論模式 (先單折校準轉機率再平均) ---
    "ensemble_prob_space": True,
}


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_mimic_lead_order(npy_path: Path, sample_indices: np.ndarray, n_check: int = 200):
    """開機物理定律驗算: 確認 mimic_ecg.npy 嚴格符合 MIMIC-IV 原生順序 [I, II, III, aVR, aVF, aVL, V1..V6]。"""
    mm = np.load(str(npy_path), mmap_mode="r")
    transpose_needed = (mm.shape[1] == 5000)
    pick = sample_indices[:min(n_check, len(sample_indices))]
    batch = np.array(mm[pick], dtype=np.float32)
    del mm
    if transpose_needed:
        batch = batch.transpose(0, 2, 1)
    batch = np.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)

    L1, L2, L3 = batch[:, 0], batch[:, 1], batch[:, 2]
    ch3, ch4, ch5 = batch[:, 3], batch[:, 4], batch[:, 5]
    avl_th = L1 - 0.5 * L2
    avf_th = L2 - 0.5 * L1

    err_ein = float(np.mean(np.abs(L2 - L1 - L3)))
    err_avr = float(np.mean(np.abs(ch3 + 0.5 * (L1 + L2))))
    err_mimic = float(np.mean(np.abs(ch4 - avf_th)) + np.mean(np.abs(ch5 - avl_th)))
    err_std = float(np.mean(np.abs(ch4 - avl_th)) + np.mean(np.abs(ch5 - avf_th)))
    print(
        f"🔍 [階段 3 導程物理驗算 ({len(pick)} 筆)] "
        f"|II-I-III|={err_ein:.4f} mV, |aVR+0.5(I+II)|={err_avr:.4f} mV | "
        f"[4=aVF,5=aVL] 誤差={err_mimic:.4f} mV vs. [4=aVL,5=aVF] 誤差={err_std:.4f} mV"
    )
    if err_mimic >= err_std:
        raise ValueError(
            f"❌ 導程順序驗算失敗！資料檔似乎為 [4=aVL, 5=aVF] ({err_std:.4f} < {err_mimic:.4f})，與 MIMIC 原生順序不符！"
        )
    print(f"✅ 確認資料導程順序 100% 符合 MIMIC-IV 原生排列: {LEAD_NAMES}")


def sync_dae_v2_config():
    cfg_path = Path(CONFIG["pretrained_dae_cfg_path"])
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            dae_cfg = json.load(f)
        CONFIG["dae_base_ch"] = int(dae_cfg.get("base_ch", CONFIG["dae_base_ch"]))
        CONFIG["qrs_gate_thresh"] = float(dae_cfg.get("qrs_gate_thresh", CONFIG["qrs_gate_thresh"]))
        CONFIG["qrs_gate_init_scale"] = float(dae_cfg.get("qrs_gate_init_scale", CONFIG["qrs_gate_init_scale"]))
        CONFIG["ecg_clip_value"] = float(dae_cfg.get("ecg_clip_value", CONFIG["ecg_clip_value"]))
        dae_leads = dae_cfg.get("lead_names")
        dae_verified = bool(dae_cfg.get("lead_order_verified", False))
        if dae_leads is not None and dae_leads != LEAD_NAMES:
            raise ValueError(f"❌ DAE v2 config 導程順序 {dae_leads} 與階段 3 {LEAD_NAMES} 不一致！")
        print(
            f"🔗 已自動同步階段 2 DAE v2 設定: base_ch={CONFIG['dae_base_ch']}, "
            f"gate_thresh={CONFIG['qrs_gate_thresh']}, init_scale={CONFIG['qrs_gate_init_scale']}, "
            f"ecg_clip=±{CONFIG['ecg_clip_value']}, lead_order_verified={dae_verified}"
        )
    else:
        print(f"⚠️ 未找到 {cfg_path}，將使用 CONFIG 內建預設值。")


# ==========================================
# 2. 資料萃取 (v3 Trauma 對接)、無洩漏院前衍生特徵、Fold 內補值與校準工具
# ==========================================
def get_patient_groups(df: pd.DataFrame) -> np.ndarray:
    for col in ("subject_id", "general_subject_id", "patient_id"):
        if col in df.columns:
            print(f"🔒 嚴格使用 '{col}' 作為 Patient-level 分組依據 (獨立病患數: {df[col].nunique():,})")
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


def _encode_cat_matrix(raw_list, n_cols: int, max_emb: int) -> np.ndarray:
    if n_cols == 0:
        return np.zeros((len(raw_list), 0), dtype=np.int64)
    arr = np.asarray(raw_list, dtype=np.float32)
    is_nan = np.isnan(arr)
    filled = np.rint(np.nan_to_num(arr, nan=0.0)).astype(np.int64) + 1
    filled = np.where(is_nan, 0, np.clip(filled, 1, max_emb - 1))
    return filled.astype(np.int64)


def _extract_float_matrix(raw_list, n_cols: int) -> np.ndarray:
    if n_cols == 0:
        return np.zeros((len(raw_list), 0), dtype=np.float32)
    return np.asarray(raw_list, dtype=np.float32)


def append_derived_prehospital_vitals(
    clin_cont_raw: np.ndarray,
    clin_cont_names: list,
    raw_count: int,
):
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

    derived_cols = []
    derived_names = []

    if hr_i is not None and sbp_i is not None:
        hr = clin_cont_raw[:, hr_i]
        sbp = clin_cont_raw[:, sbp_i]
        valid = (~np.isnan(hr)) & (~np.isnan(sbp)) & (sbp > 20.0)
        si = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        si[valid] = np.clip(hr[valid] / np.clip(sbp[valid], 40.0, 300.0), 0.1, 4.0)
        derived_cols.append(si)
        derived_names.append("derived_shock_index")

    if sbp_i is not None and dbp_i is not None:
        sbp = clin_cont_raw[:, sbp_i]
        dbp = clin_cont_raw[:, dbp_i]
        valid = (~np.isnan(sbp)) & (~np.isnan(dbp))
        pp = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        pp[valid] = np.clip(sbp[valid] - dbp[valid], -20.0, 200.0)
        map_v = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        map_v[valid] = np.clip((sbp[valid] + 2.0 * dbp[valid]) / 3.0, 20.0, 220.0)
        derived_cols.extend([pp, map_v])
        derived_names.extend(["derived_pulse_pressure", "derived_map"])

    if spo2_i is not None and rr_i is not None:
        spo2 = clin_cont_raw[:, spo2_i]
        rr = clin_cont_raw[:, rr_i]
        valid = (~np.isnan(spo2)) & (~np.isnan(rr)) & (rr > 0.0)
        rox = np.full(len(clin_cont_raw), np.nan, dtype=np.float32)
        rox[valid] = np.clip(spo2[valid] / np.clip(rr[valid], 4.0, 80.0), 0.5, 25.0)
        derived_cols.append(rox)
        derived_names.append("derived_spo2_rr_ratio")

    if len(derived_cols) == 0:
        return clin_cont_raw, raw_count, []

    derived_mat = np.column_stack(derived_cols).astype(np.float32)
    new_mat = np.hstack([clin_cont_raw[:, :raw_count], derived_mat, clin_cont_raw[:, raw_count:]])
    return new_mat.astype(np.float32), raw_count + len(derived_cols), derived_names


def extract_v3_trauma_matrices(
    df: pd.DataFrame,
    schema: dict,
    add_derived: bool = True,
    use_missing_flags: bool = False,
    drop_esi: bool = True,
    use_trauma: bool = True,
):
    max_emb = CONFIG["cat_num_embeddings"]
    demo_cat = _encode_cat_matrix(df["demo_cat_features"].tolist(), len(schema["demo_cat_features"]), max_emb)
    demo_cont = _extract_float_matrix(df["demo_cont_features"].tolist(), len(schema["demo_cont_features"]))

    all_clin_cat_names = list(schema["clin_cat_features"])
    clin_cat_full = _encode_cat_matrix(df["clin_cat_features"].tolist(), len(all_clin_cat_names), max_emb)
    keep_cat_idx = []
    kept_clin_cat_names = []
    for i, name in enumerate(all_clin_cat_names):
        if drop_esi and name.startswith("vitals_acuity"):
            continue
        if (not use_trauma) and name == "clin_is_trauma":
            continue
        keep_cat_idx.append(i)
        kept_clin_cat_names.append(name)

    if len(keep_cat_idx) > 0:
        clin_cat = clin_cat_full[:, keep_cat_idx].copy()
    else:
        clin_cat = np.zeros((len(df), 0), dtype=np.int64)

    all_clin_cont_names = list(schema["clin_cont_features"])
    clin_cont = _extract_float_matrix(df["clin_cont_features"].tolist(), len(all_clin_cont_names))
    raw_k = int(schema["clin_cont_raw_count"])

    if (not use_trauma) and ("clin_is_trauma" in all_clin_cont_names[:raw_k]):
        t_idx = all_clin_cont_names.index("clin_is_trauma")
        keep_cont_idx = [i for i in range(len(all_clin_cont_names)) if i != t_idx]
        clin_cont = clin_cont[:, keep_cont_idx].copy()
        all_clin_cont_names = [all_clin_cont_names[i] for i in keep_cont_idx]
        raw_k -= 1

    derived_names = []
    if add_derived:
        clin_cont, raw_k, derived_names = append_derived_prehospital_vitals(
            clin_cont, all_clin_cont_names, raw_k
        )

    if not use_missing_flags:
        clin_cont = clin_cont[:, :raw_k].copy()

    Y = _extract_float_matrix(df["label"].tolist(), len(schema["task_names"]))
    return demo_cat, demo_cont, clin_cat, clin_cont, Y, raw_k, derived_names, kept_clin_cat_names


def fit_and_apply_fold_scaler(
    train_mat: np.ndarray,
    val_mat: np.ndarray,
    test_mat: np.ndarray,
    scale_first_k: int,
    clip_v: float,
):
    if train_mat.shape[1] == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return train_mat.copy(), val_mat.copy(), test_mat.copy(), empty, empty, empty

    tr = train_mat.copy().astype(np.float32)
    va = val_mat.copy().astype(np.float32)
    te = test_mat.copy().astype(np.float32)

    k = min(scale_first_k, tr.shape[1])
    medians = np.zeros(k, dtype=np.float32)
    means = np.zeros(k, dtype=np.float32)
    stds = np.ones(k, dtype=np.float32)

    if k > 0:
        col_med = np.nanmedian(tr[:, :k], axis=0)
        medians = np.where(np.isnan(col_med), 0.0, col_med).astype(np.float32)

        for mat in (tr, va, te):
            sub = mat[:, :k]
            nan_mask = np.isnan(sub)
            if np.any(nan_mask):
                sub[nan_mask] = np.take(medians, np.where(nan_mask)[1])

        means = np.mean(tr[:, :k], axis=0).astype(np.float32)
        stds = (np.std(tr[:, :k], axis=0) + 1e-6).astype(np.float32)

        for mat in (tr, va, te):
            mat[:, :k] = np.clip((mat[:, :k] - means) / stds, -clip_v, clip_v)

    if tr.shape[1] > k:
        for mat in (tr, va, te):
            mat[:, k:] = np.nan_to_num(mat[:, k:], nan=0.0)

    return tr, va, te, medians, means, stds


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def apply_clinical_monotonicity(probs: np.ndarray) -> np.ndarray:
    out = np.copy(probs)
    if out.ndim != 2 or out.shape[1] < 15:
        return out
    out[:, 8:14] = np.maximum.accumulate(out[:, 8:14], axis=1)
    out[:, 7] = np.maximum(out[:, 7], out[:, 6])
    return out


def compute_adaptive_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    mask = ~np.isnan(y_true) & np.isfinite(y_prob)
    yt = y_true[mask]
    yp = y_prob[mask]
    if len(yt) == 0:
        return np.nan
    edges = np.unique(np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return float(abs(np.mean(yt) - np.mean(yp)))
    bin_ids = np.digitize(yp, edges[1:-1], right=True)
    ece = 0.0
    n = len(yt)
    for b in range(len(edges) - 1):
        bm = (bin_ids == b)
        if np.any(bm):
            ece += (np.sum(bm) / n) * abs(float(np.mean(yt[bm])) - float(np.mean(yp[bm])))
    return float(ece)


def compute_multitask_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    n_tasks = y_true.shape[1]
    task_aucs = np.full(n_tasks, np.nan, dtype=np.float64)
    task_aps = np.full(n_tasks, np.nan, dtype=np.float64)

    for i in range(n_tasks):
        mask = ~np.isnan(y_true[:, i]) & np.isfinite(y_prob[:, i])
        if np.sum(mask) == 0:
            continue
        yt = y_true[mask, i]
        yp = y_prob[mask, i]
        if len(np.unique(yt)) > 1:
            task_aucs[i] = roc_auc_score(yt, yp)
            task_aps[i] = average_precision_score(yt, yp)

    macro_auc = float(np.nanmean(task_aucs)) if not np.all(np.isnan(task_aucs)) else np.nan
    macro_ap = float(np.nanmean(task_aps)) if not np.all(np.isnan(task_aps)) else np.nan
    rare_ap = (
        float(np.nanmean(task_aps[RARE_PR_AUC_TASK_INDICES]))
        if not np.all(np.isnan(task_aps[RARE_PR_AUC_TASK_INDICES]))
        else np.nan
    )
    return task_aucs, task_aps, macro_auc, macro_ap, rare_ap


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
        init_bias = float(np.clip(math.log(max(prev, 1e-5) / max(1.0 - prev, 1e-5)) - math.log(init_p / (1.0 - init_p)), -5.0, 3.0))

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


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 0.5,
    min_specificity: float = 0.97,
    min_recall: float = 0.05,
):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0

    p = precisions[:-1]
    r = recalls[:-1]
    th = thresholds

    f1_scores = (2.0 * p * r) / (p + r + 1e-10)
    f1_idx = int(np.argmax(f1_scores))

    neg_probs = y_prob[y_true == 0]
    spec_floor = float(np.quantile(neg_probs, min_specificity)) if len(neg_probs) > 0 else 0.5

    beta_sq = beta ** 2
    f_beta_scores = ((1.0 + beta_sq) * p * r) / (beta_sq * p + r + 1e-10)

    valid_mask = (th >= spec_floor) & (r >= min_recall)
    if np.any(valid_mask):
        clin_idx = int(np.argmax(np.where(valid_mask, f_beta_scores, -1.0)))
    else:
        valid_mask2 = (th >= spec_floor)
        if np.any(valid_mask2):
            clin_idx = int(np.argmax(np.where(valid_mask2, f_beta_scores, -1.0)))
        else:
            clin_idx = int(np.argmax(f_beta_scores))

    return (
        float(th[clin_idx]), float(f_beta_scores[clin_idx]), float(p[clin_idx]), float(r[clin_idx]),
        float(th[f1_idx]), float(f1_scores[f1_idx]), float(p[f1_idx]), float(r[f1_idx]),
    )


def find_guardrailed_bootstrap_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 1.0,
    min_specificity: float = 0.95,
    min_recall: float = 0.05,
    max_specificity: float = 0.985,
    min_alert_rate: float = 0.015,
    n_bootstrap: int = 200,
    seed: int = 42,
):
    yt = (y_true > 0.5).astype(np.int32)
    yp = y_prob.astype(np.float64)

    prec_all, rec_all, thr_all = precision_recall_curve(yt, yp)
    if len(thr_all) == 0:
        return 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0

    p_a, r_a, t_a = prec_all[:-1], rec_all[:-1], thr_all
    f1_all = (2.0 * p_a * r_a) / (p_a + r_a + 1e-10)
    f1_idx = int(np.argmax(f1_all))
    f1_th, best_f1, f1_prec, f1_rec = (
        float(t_a[f1_idx]), float(f1_all[f1_idx]), float(p_a[f1_idx]), float(r_a[f1_idx])
    )

    beta_sq = beta ** 2

    def _solve_one(y_b: np.ndarray, p_b: np.ndarray) -> float:
        p_neg = p_b[y_b == 0]
        if len(p_neg) == 0:
            return 0.5
        thr_low = float(np.quantile(p_neg, min_specificity))
        thr_high_sp = float(np.quantile(p_neg, max_specificity))
        thr_high_alert = float(np.quantile(p_b, 1.0 - min_alert_rate))
        thr_high = min(thr_high_sp, thr_high_alert)

        if thr_low >= thr_high:
            return float(thr_high)

        pr, rc, th = precision_recall_curve(y_b, p_b)
        if len(th) == 0:
            return float(thr_high)
        pr, rc = pr[:-1], rc[:-1]
        fb = ((1.0 + beta_sq) * pr * rc) / (beta_sq * pr + rc + 1e-10)

        valid = (th >= thr_low) & (th <= thr_high) & (rc >= min_recall)
        if np.any(valid):
            return float(th[int(np.argmax(np.where(valid, fb, -1.0)))])

        valid2 = (th >= thr_low) & (th <= thr_high)
        if np.any(valid2):
            return float(th[int(np.argmax(np.where(valid2, fb, -1.0)))])

        return float(0.5 * (thr_low + thr_high))

    rng = np.random.default_rng(seed)
    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]

    boot_thrs = []
    for _ in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        boot_thrs.append(_solve_one(yt[idx], yp[idx]))

    clin_th = float(np.median(boot_thrs))

    pred_pos = (yp >= clin_th)
    tp = int(np.sum(pred_pos & (yt == 1)))
    fp = int(np.sum(pred_pos & (yt == 0)))
    fn = int(np.sum((~pred_pos) & (yt == 1)))
    clin_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    clin_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    clin_fb = ((1.0 + beta_sq) * clin_prec * clin_rec) / (beta_sq * clin_prec + clin_rec + 1e-10)

    return clin_th, float(clin_fb), float(clin_prec), float(clin_rec), f1_th, best_f1, f1_prec, f1_rec


def compute_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    mask = ~np.isnan(y_true) & np.isfinite(y_prob)
    if np.sum(mask) == 0 or len(np.unique(y_true[mask])) < 2:
        return np.nan, np.nan, np.nan
    yt = (y_true[mask] > 0.5).astype(np.int32)
    yp = y_prob[mask]
    fpr, tpr, thresholds = roc_curve(yt, yp)
    idx = int(np.argmax(tpr - fpr))
    th = float(thresholds[idx])
    if not np.isfinite(th):
        th = float(np.median(yp))
    return th, float(tpr[idx]), float(1.0 - fpr[idx])


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float):
    mask = ~np.isnan(y_true) & np.isfinite(y_prob)
    yt = (y_true[mask] > 0.5).astype(np.int32)
    yp = (y_prob[mask] >= threshold).astype(np.int32)
    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, spec, f1


def calculate_task_pos_weights(Y_train: np.ndarray, dampen_factor: float = 0.5, max_w: float = 12.0) -> torch.Tensor:
    n_tasks = Y_train.shape[1]
    weights = np.ones(n_tasks, dtype=np.float32)
    for i in range(n_tasks):
        col = Y_train[:, i]
        valid = col[~np.isnan(col)]
        n_pos = np.sum(valid == 1)
        n_neg = np.sum(valid == 0)
        if n_pos > 0:
            weights[i] = np.clip((float(n_neg) / float(n_pos)) ** dampen_factor, 1.0, max_w)
    return torch.tensor(weights, dtype=torch.float32)


# ==========================================
# 3. 多模態 Dataset 封裝
# ==========================================
class MultimodalPrehospitalDatasetV41(Dataset):
    def __init__(self, df, ecg_npy_path, demo_cat, demo_cont, clin_cat, clin_cont, labels):
        self.ecg_npy_path = str(ecg_npy_path)
        _dummy = np.load(self.ecg_npy_path, mmap_mode="r")
        self.transpose_needed = (_dummy.shape[1] == 5000)
        del _dummy

        self.mmap_data = None
        self.indices = df["npy_index"].values.astype(np.int64)
        self.demo_cat = demo_cat
        self.demo_cont = demo_cont
        self.clin_cat = clin_cat
        self.clin_cont = clin_cont
        self.labels = labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if self.mmap_data is None:
            self.mmap_data = np.load(self.ecg_npy_path, mmap_mode="r")

        ecg_raw = self.mmap_data[self.indices[idx]]
        if self.transpose_needed:
            ecg_raw = ecg_raw.T  # (12, 5000)

        return (
            torch.from_numpy(np.array(ecg_raw, dtype=np.float32)),
            torch.tensor(self.demo_cat[idx], dtype=torch.long),
            torch.tensor(self.demo_cont[idx], dtype=torch.float32),
            torch.tensor(self.clin_cat[idx], dtype=torch.long),
            torch.tensor(self.clin_cont[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )

    def close(self):
        if self.mmap_data is not None:
            del self.mmap_data
            self.mmap_data = None


# ==========================================
# 4. 前端零相位濾波 + 預訓練 QRS-Gated DAE v2
# ==========================================
class GPUZeroPhaseFilter(nn.Module):
    def __init__(self, seq_len=5000, pad_len=300, fs=500.0):
        super().__init__()
        self.seq_len = seq_len
        self.pad_len = pad_len
        self.padded_len = seq_len + 2 * pad_len
        nyq = 0.5 * fs

        b_notch, a_notch = iirnotch(60.0 / nyq, Q=30.0)
        b_hp, a_hp = butter(2, 0.5 / nyq, btype="highpass")

        n_freqs = self.padded_len // 2 + 1
        _, h_notch = freqz(b_notch, a_notch, worN=n_freqs, fs=fs)
        _, h_hp = freqz(b_hp, a_hp, worN=n_freqs, fs=fs)

        mag_sq = (np.abs(h_notch) ** 2) * (np.abs(h_hp) ** 2)
        mag_sq[0] = 0.0
        self.register_buffer("freq_response", torch.tensor(mag_sq, dtype=torch.float32).view(1, 1, -1))

    @torch.no_grad()
    def forward(self, x):
        x = x.float()
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x - x.mean(dim=-1, keepdim=True)
        x_pad = F.pad(x, (self.pad_len, self.pad_len), mode="reflect")
        X_fft = torch.fft.rfft(x_pad, n=self.padded_len, dim=-1)
        X_filt = X_fft * self.freq_response
        x_clean = torch.fft.irfft(X_filt, n=self.padded_len, dim=-1)
        x_clean = x_clean[..., self.pad_len : self.pad_len + self.seq_len]

        base_wander = F.avg_pool1d(F.pad(x_clean, (100, 100), mode="reflect"), kernel_size=201, stride=1)
        base_wander = F.avg_pool1d(F.pad(base_wander, (50, 50), mode="reflect"), kernel_size=101, stride=1)
        return x_clean - base_wander


class SmoothGateSkip(nn.Module):
    def __init__(self, ch, pool_k=7, gate_thresh=1.20, init_scale=0.85):
        super().__init__()
        self.gate_thresh = float(gate_thresh)
        self.smooth = nn.AvgPool1d(kernel_size=pool_k, stride=1, padding=pool_k // 2)
        bg_k = (pool_k * 5) | 1
        self.bg_pool = nn.AvgPool1d(kernel_size=bg_k, stride=1, padding=bg_k // 2)
        self.scale = nn.Parameter(torch.ones(1, ch, 1) * init_scale)

    def forward(self, skip_feat):
        low_freq = self.smooth(skip_feat)
        qrs_slope_energy = torch.abs(skip_feat - low_freq)
        bg_energy = self.bg_pool(qrs_slope_energy) + 1e-4
        rel_energy = qrs_slope_energy / bg_energy
        qrs_gate = torch.sigmoid((rel_energy - self.gate_thresh) * 3.0)
        gated_feat = qrs_gate * skip_feat + (1.0 - qrs_gate) * 0.15 * low_freq
        return gated_feat * self.scale


class DAEConvBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, k=5, dilation=1):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=pad, dilation=dilation, bias=False),
            nn.InstanceNorm1d(out_ch, eps=1e-4, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=k, padding=pad, dilation=dilation, bias=False),
            nn.InstanceNorm1d(out_ch, eps=1e-4, affine=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MorphologyPreservingDAE(nn.Module):
    def __init__(self, in_channels=12, out_channels=12, base_ch=32, gate_thresh=1.20, init_scale=0.85):
        super().__init__()
        self.enc1 = DAEConvBlock1D(in_channels, base_ch, k=7)
        self.pool1 = nn.MaxPool1d(2)
        self.enc2 = DAEConvBlock1D(base_ch, base_ch * 2, k=5)
        self.pool2 = nn.MaxPool1d(2)
        self.enc3 = DAEConvBlock1D(base_ch * 2, base_ch * 4, k=5)
        self.pool3 = nn.MaxPool1d(2)
        self.bottleneck = DAEConvBlock1D(base_ch * 4, base_ch * 8, k=5, dilation=2)

        self.skip3 = SmoothGateSkip(base_ch * 4, pool_k=5, gate_thresh=gate_thresh, init_scale=init_scale)
        self.skip2 = SmoothGateSkip(base_ch * 2, pool_k=7, gate_thresh=gate_thresh, init_scale=init_scale)
        self.skip1 = SmoothGateSkip(base_ch, pool_k=9, gate_thresh=gate_thresh, init_scale=init_scale)

        self.up3 = nn.ConvTranspose1d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = DAEConvBlock1D(base_ch * 8, base_ch * 4, k=5)
        self.up2 = nn.ConvTranspose1d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = DAEConvBlock1D(base_ch * 4, base_ch * 2, k=5)
        self.up1 = nn.ConvTranspose1d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = DAEConvBlock1D(base_ch * 2, base_ch, k=5)
        self.out_conv = nn.Conv1d(base_ch, out_channels, kernel_size=3, padding=1)

    def forward_with_latent(self, x):
        orig_len = x.shape[-1]
        pad_len = (8 - (orig_len % 8)) % 8
        if pad_len > 0:
            x = F.pad(x, (0, pad_len), mode="reflect")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)[..., :e3.shape[-1]]
        d3 = self.dec3(torch.cat([d3, self.skip3(e3)], dim=1))
        d2 = self.up2(d3)[..., :e2.shape[-1]]
        d2 = self.dec2(torch.cat([d2, self.skip2(e2)], dim=1))
        d1 = self.up1(d2)[..., :e1.shape[-1]]
        d1 = self.dec1(torch.cat([d1, self.skip1(e1)], dim=1))

        out = self.out_conv(d1)[..., :orig_len]
        return out, b[..., :orig_len // 8]


# ==========================================
# 5. 低頻溫和 PLR、ResNet-SE、多尺度膨脹殘差、池化、GRL 與延遲 EMA
# ==========================================
class PLRNumericalEmbedding(nn.Module):
    def __init__(self, n_features: int, n_frequencies: int = 6, d_embedding: int = 6, sigma: float = 0.10):
        super().__init__()
        self.coefficients = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.weight = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_embedding))
        self.bias = nn.Parameter(torch.zeros(n_features, d_embedding))
        bound = 1.0 / math.sqrt(2 * n_frequencies)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor, col_drop_mask: torch.Tensor = None) -> torch.Tensor:
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.coefficients.unsqueeze(0)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        emb = F.gelu(torch.einsum("bfk,fkd->bfd", periodic, self.weight) + self.bias.unsqueeze(0))
        if col_drop_mask is not None:
            emb = emb * col_drop_mask.unsqueeze(-1)
        return emb.reshape(x.size(0), -1)


class ResSEBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 1, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        se_mid = max(16, out_ch // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_ch, se_mid, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(se_mid, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = out * self.se(out)
        return self.act(out + self.shortcut(x))


class MultiScaleDilatedContext1D(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.15):
        super().__init__()
        mid = d_model // 2
        self.b1 = nn.Conv1d(d_model, mid, kernel_size=5, padding=2, dilation=1, bias=False)
        self.b2 = nn.Conv1d(d_model, mid, kernel_size=5, padding=4, dilation=2, bias=False)
        self.b4 = nn.Conv1d(d_model, mid, kernel_size=5, padding=8, dilation=4, bias=False)
        self.fuse = nn.Sequential(
            nn.BatchNorm1d(mid * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(mid * 3, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = torch.cat([self.b1(x), self.b2(x), self.b4(x)], dim=1)
        return self.act(x + self.fuse(ms))


class RobustQuantileAttnPool1D(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.attn_scorer = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, ecg_seq: torch.Tensor) -> torch.Tensor:
        L = ecg_seq.size(1)
        ecg_avg = ecg_seq.mean(dim=1)
        attn_weights = F.softmax(self.attn_scorer(ecg_seq), dim=1)
        ecg_attn_pool = torch.sum(ecg_seq * attn_weights, dim=1)
        robust_center = 0.5 * (ecg_avg + ecg_attn_pool)

        k_trim = max(2, int(round(L * 0.02)))
        k_high = min(L, max(k_trim + 6, int(round(L * 0.12))))
        topk_vals, _ = torch.topk(ecg_seq, k=k_high, dim=1)
        ecg_trimmed_quantile = topk_vals[:, k_trim:k_high, :].mean(dim=1)
        return torch.cat([robust_center, ecg_trimmed_quantile], dim=-1)


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd=0.1):
    return _GradReverse.apply(x, lambd)


class GroupedTaskHead(nn.Module):
    def __init__(self, d_model: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        mid_dim = max(32, d_model // 2)
        self.net = nn.Sequential(
            nn.Linear(d_model, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(mid_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.985):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for p_ema, p_src in zip(self.ema.parameters(), model.parameters()):
            if p_src.requires_grad and p_ema.dtype.is_floating_point:
                p_ema.mul_(d).add_(p_src.detach(), alpha=1.0 - d)
        for b_ema, b_src in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b_src)


# ==========================================
# 6. 主模型: DebiasedPrehospitalCrossAttnNetV41 (鞍點修復穩定版)
# ==========================================
class DebiasedPrehospitalCrossAttnNetV41(nn.Module):
    def __init__(
        self,
        num_demo_cat: int,
        num_demo_cont: int,
        num_clin_cat: int,
        num_clin_cont: int,
        num_clin_cont_raw: int,
        in_channels: int,
        hidden_channels: int,
        d_model: int,
        n_heads: int,
        transformer_layers: int,
        num_tasks: int,
        cat_num_embeddings: int,
        cat_emb_dim: int,
        dropout: float,
        cat_emb_init_std: float = 0.20,
        plr_n_frequencies: int = 6,
        plr_embed_dim: int = 6,
        plr_sigma: float = 0.10,
        plr_init_gate: float = 0.10,
        clin_col_dropout: float = 0.12,
        modality_dropout: float = 0.25,
        tab_zero_aug_prob: float = 0.15,
        debias_age: bool = False,
        dae_base_ch: int = 32,
        qrs_gate_thresh: float = 1.20,
        qrs_gate_init_scale: float = 0.85,
        ecg_clip_value: float = 12.0,
    ):
        super().__init__()
        self.num_demo_cat = num_demo_cat
        self.num_demo_cont = num_demo_cont
        self.num_clin_cat = num_clin_cat
        self.num_clin_cont = num_clin_cont
        self.num_clin_cont_raw = num_clin_cont_raw
        self.num_clin_nan_flags = num_clin_cont - num_clin_cont_raw
        self.num_tasks = num_tasks
        self.clin_col_dropout = clin_col_dropout
        self.modality_dropout = modality_dropout
        self.tab_zero_aug_prob = tab_zero_aug_prob
        self.debias_age = debias_age
        self.ecg_clip_value = ecg_clip_value

        # 1. 凍結前端濾波 + 預訓練 DAE v2
        self.frontend_filter = GPUZeroPhaseFilter(seq_len=5000, pad_len=300, fs=500.0)
        self.pretrained_dae = MorphologyPreservingDAE(
            in_channels=in_channels,
            out_channels=in_channels,
            base_ch=dae_base_ch,
            gate_thresh=qrs_gate_thresh,
            init_scale=qrs_gate_init_scale,
        )
        for p in self.pretrained_dae.parameters():
            p.requires_grad = False

        self.dae_latent_proj = nn.Sequential(
            nn.Conv1d(dae_base_ch * 8, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # 2. 可訓練 1D ResNet-SE 編碼器 + 多尺度膨脹 + 2 層 Transformer
        self.ecg_encoder = nn.Sequential(
            ResSEBlock1D(in_channels, hidden_channels, kernel_size=15, stride=2, dropout=dropout * 0.3),
            ResSEBlock1D(hidden_channels, hidden_channels * 2, kernel_size=9, stride=2, dropout=dropout * 0.3),
            ResSEBlock1D(hidden_channels * 2, d_model, kernel_size=7, stride=2, dropout=dropout * 0.3),
        )
        self.ecg_multiscale = MultiScaleDilatedContext1D(d_model, dropout=dropout * 0.5)

        self.token_downsample = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout * 0.5,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ecg_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=transformer_layers, enable_nested_tensor=False
        )
        self.ecg_seq_norm = nn.LayerNorm(d_model)

        # 3. 真實物理電壓幅度分支 (12 導程 log_std + 12 導程 log_p2p = 24 維)
        self.ecg_amp_proj = nn.Sequential(
            nn.BatchNorm1d(in_channels * 2),
            nn.Linear(in_channels * 2, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        self.robust_ecg_pool = RobustQuantileAttnPool1D(d_model)
        self.ecg_global_proj = nn.Sequential(
            nn.Linear(d_model * 2 + d_model // 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # 4. 乾淨臨床主分支 + 小尺度初始化 clin_cat_embeddings + 低頻 PLR 殘差門控
        self.clin_cat_embeddings = nn.ModuleList([
            nn.Embedding(cat_num_embeddings, cat_emb_dim) for _ in range(num_clin_cat)
        ])
        for emb in self.clin_cat_embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=cat_emb_init_std)
            with torch.no_grad():
                emb.weight[0].zero_()  # index 0 為缺值/tab_zero_aug 保留位，初始化歸零避免引入雜訊

        age_in_clin = num_demo_cont if (not debias_age) else 0
        self.num_plr_scalars = num_clin_cont_raw + age_in_clin

        clin_base_in_dim = num_clin_cat * cat_emb_dim + num_clin_cont + age_in_clin
        self.clin_base_proj = nn.Sequential(
            nn.LayerNorm(clin_base_in_dim),
            nn.Linear(clin_base_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        if self.num_plr_scalars > 0:
            self.plr_embed = PLRNumericalEmbedding(
                n_features=self.num_plr_scalars,
                n_frequencies=plr_n_frequencies,
                d_embedding=plr_embed_dim,
                sigma=plr_sigma,
            )
            self.plr_proj = nn.Sequential(
                nn.LayerNorm(self.num_plr_scalars * plr_embed_dim),
                nn.Linear(self.num_plr_scalars * plr_embed_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.plr_gate = nn.Parameter(torch.ones(1, d_model) * plr_init_gate)
        else:
            self.plr_embed = None
            self.plr_proj = None
            self.plr_gate = None

        self.clin_out_norm = nn.LayerNorm(d_model)

        # 5. Cross-Attention + FiLM 調制 + 可學習臨床直通殘差門控
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(d_model)

        self.film_generator = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        nn.init.zeros_(self.film_generator[-1].weight)
        nn.init.zeros_(self.film_generator[-1].bias)

        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.clin_skip_gate = nn.Parameter(torch.ones(1, d_model) * 0.30)

        # 6. 僅供「訓練期」使用的受保護屬性對抗頭
        self.adv_demo_cat_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(d_model // 2, cat_num_embeddings),
            ) for _ in range(num_demo_cat)
        ])
        self.adv_demo_age_head = (
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, num_demo_cont),
            ) if (debias_age and num_demo_cont > 0) else None
        )

        # 7. 三組臨床語意分組任務頭
        self.head_acute = GroupedTaskHead(d_model, 6, dropout=dropout)
        self.head_icu = GroupedTaskHead(d_model, 2, dropout=dropout)
        self.head_mortality = GroupedTaskHead(d_model, 7, dropout=dropout)

    def init_prior_biases(
        self,
        Y_train: np.ndarray,
        pos_weights: torch.Tensor = None,
        min_bias: float = -3.8,
        max_bias: float = -0.5,
    ):
        priors = np.full(self.num_tasks, 0.05, dtype=np.float32)
        for t in range(self.num_tasks):
            col = Y_train[:, t]
            valid = col[~np.isnan(col)]
            if len(valid) > 0:
                priors[t] = float(np.clip(np.mean(valid == 1), 1e-4, 0.5))

        if pos_weights is not None:
            pw = pos_weights.detach().cpu().numpy().astype(np.float32)
            eff_w = np.clip(pw, 1.0, 12.0) ** 0.85
            biases = np.log((eff_w * priors) / np.maximum(1.0 - priors, 1e-4))
        else:
            biases = np.log(priors / (1.0 - priors))

        biases = np.clip(biases, min_bias, max_bias)
        with torch.no_grad():
            for head, sl in (
                (self.head_acute, slice(0, 6)),
                (self.head_icu, slice(6, 8)),
                (self.head_mortality, slice(8, 15)),
            ):
                last_lin = head.net[-1]
                last_lin.weight.mul_(0.20)
                last_lin.bias.copy_(
                    torch.tensor(biases[sl], dtype=last_lin.bias.dtype, device=last_lin.bias.device)
                )

    def load_pretrained_morphology_dae(self, weight_path: str, device):
        path_obj = Path(weight_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"❌ 找不到階段 2 DAE v2 權重檔: {weight_path}")
        state_dict = torch.load(path_obj, map_location=device, weights_only=True)
        self.pretrained_dae.load_state_dict(state_dict, strict=True)
        self.pretrained_dae.eval()
        for p in self.pretrained_dae.parameters():
            p.requires_grad = False
        print(f"✅ 成功載入並凍結階段 2 零洩漏 DAE v2 權重: {path_obj}")

    def keep_pretrained_dae_eval(self):
        self.pretrained_dae.eval()

    def get_adv_param_ids(self):
        adv_params = list(self.adv_demo_cat_heads.parameters())
        if self.adv_demo_age_head is not None:
            adv_params.extend(list(self.adv_demo_age_head.parameters()))
        return {id(p) for p in adv_params}

    @torch.no_grad()
    def _augment_filtered_ecg(self, ecg_filt: torch.Tensor) -> torch.Tensor:
        B, C, L = ecg_filt.shape
        device = ecg_filt.device

        max_shift = CONFIG["ecg_shift_max"]
        if max_shift > 0 and CONFIG["ecg_shift_prob"] > 0.0:
            ecg_pad = F.pad(ecg_filt, (max_shift, max_shift), mode="reflect")
            shifts = torch.randint(-max_shift, max_shift + 1, (B, 1, 1), device=device)
            do_shift = (torch.rand(B, 1, 1, device=device) < CONFIG["ecg_shift_prob"]).long()
            offsets = max_shift + shifts * do_shift
            base_idx = torch.arange(L, device=device).view(1, 1, L)
            gather_idx = (base_idx + offsets).expand(B, C, L)
            ecg_filt = torch.gather(ecg_pad, dim=-1, index=gather_idx)

        if CONFIG["ecg_scale_prob"] > 0.0:
            scale = torch.empty(B, 1, 1, device=device).uniform_(CONFIG["ecg_scale_low"], CONFIG["ecg_scale_high"])
            do_scale = (torch.rand(B, 1, 1, device=device) < CONFIG["ecg_scale_prob"])
            ecg_filt = torch.where(do_scale, ecg_filt * scale, ecg_filt)

        return ecg_filt

    @torch.no_grad()
    def _mask_denoised_ecg(self, ecg_denoised: torch.Tensor) -> torch.Tensor:
        if CONFIG["ecg_time_mask_prob"] <= 0.0:
            return ecg_denoised
        B, C, L = ecg_denoised.shape
        device = ecg_denoised.device
        apply_m = (torch.rand(B, 1, 1, device=device) < CONFIG["ecg_time_mask_prob"])
        if not apply_m.any() or L <= 300:
            return ecg_denoised
        t_idx = torch.arange(L, device=device).view(1, 1, L)
        m_len = torch.randint(125, 275, (B, 1, 1), device=device)
        m_start = torch.randint(0, L - 275, (B, 1, 1), device=device)
        in_mask = apply_m & (t_idx >= m_start) & (t_idx < (m_start + m_len))
        return ecg_denoised.masked_fill(in_mask, 0.0)

    def forward(
        self,
        ecg_raw: torch.Tensor,
        x_demo_cont: torch.Tensor,
        x_clin_cat: torch.Tensor,
        x_clin_cont: torch.Tensor,
        grl_lambda: float = 0.0,
        return_rep: bool = False,
    ):
        with torch.no_grad():
            self.pretrained_dae.eval()
            ecg_filt = self.frontend_filter(ecg_raw.float())
            if self.training:
                ecg_filt = self._augment_filtered_ecg(ecg_filt)

            means = ecg_filt.mean(dim=-1, keepdim=True)
            raw_stds = ecg_filt.std(dim=-1, keepdim=True)
            stds = torch.clamp(raw_stds, min=1e-2)

            p2p = ecg_filt.amax(dim=-1) - ecg_filt.amin(dim=-1)
            log_stds = torch.log(torch.clamp(raw_stds.squeeze(-1), min=1e-3, max=20.0))
            log_p2p = torch.log(torch.clamp(p2p, min=1e-3, max=40.0))
            ecg_amp_feats = torch.cat([log_stds, log_p2p], dim=-1)

            ecg_norm = torch.clamp(
                (ecg_filt - means) / stds,
                min=-self.ecg_clip_value,
                max=self.ecg_clip_value,
            )

            use_dae_amp = ecg_raw.device.type in ("mps", "cuda")
            with torch.autocast(device_type=ecg_raw.device.type, dtype=torch.bfloat16, enabled=use_dae_amp):
                ecg_denoised, dae_bottleneck = self.pretrained_dae.forward_with_latent(ecg_norm)
            ecg_denoised = ecg_denoised.float()
            dae_bottleneck = dae_bottleneck.float()

            if self.training:
                ecg_denoised = self._mask_denoised_ecg(ecg_denoised)

        h_625 = self.ecg_encoder(ecg_denoised) + self.dae_latent_proj(dae_bottleneck)
        h_625 = self.ecg_multiscale(h_625)

        ecg_seq = self.token_downsample(h_625).transpose(1, 2)
        seq_len = ecg_seq.size(1)
        ecg_seq = ecg_seq + self.pos_embedding[:, :seq_len, :]
        ecg_seq = self.ecg_seq_norm(self.ecg_transformer(ecg_seq))

        ecg_pooled_2d = self.robust_ecg_pool(ecg_seq)
        h_ecg_amp = self.ecg_amp_proj(ecg_amp_feats)
        h_ecg_global = self.ecg_global_proj(torch.cat([ecg_pooled_2d, h_ecg_amp], dim=-1))

        if self.training and self.tab_zero_aug_prob > 0.0:
            drop_tab = (torch.rand(x_clin_cont.size(0), 1, device=x_clin_cont.device) < self.tab_zero_aug_prob)
            if self.num_clin_cat > 0:
                x_clin_cat = torch.where(drop_tab, torch.zeros_like(x_clin_cat), x_clin_cat)
            if self.num_clin_cont_raw > 0:
                x_clin_cont = torch.where(drop_tab, torch.zeros_like(x_clin_cont), x_clin_cont)

        base_parts = []
        if self.num_clin_cat > 0:
            clin_cat_embs = [emb(x_clin_cat[:, i]) for i, emb in enumerate(self.clin_cat_embeddings)]
            if self.training and self.clin_col_dropout > 0.0:
                for i in range(len(clin_cat_embs)):
                    m = (torch.rand(x_clin_cat.size(0), 1, device=x_clin_cat.device) > self.clin_col_dropout).float()
                    clin_cat_embs[i] = (clin_cat_embs[i] * m) / (1.0 - self.clin_col_dropout)
            base_parts.extend(clin_cat_embs)

        x_num_list = []
        if self.num_clin_cont_raw > 0:
            x_num_list.append(x_clin_cont[:, :self.num_clin_cont_raw])
        if (not self.debias_age) and self.num_demo_cont > 0:
            x_num_list.append(x_demo_cont)

        x_num_raw = torch.cat(x_num_list, dim=-1) if len(x_num_list) > 0 else None
        num_mask = None
        if x_num_raw is not None:
            if self.training and self.clin_col_dropout > 0.0:
                num_mask = (torch.rand_like(x_num_raw) > self.clin_col_dropout).float()
                scale = 1.0 / (1.0 - self.clin_col_dropout)
                base_parts.append(x_num_raw * num_mask * scale)
            else:
                base_parts.append(x_num_raw)

        if self.num_clin_nan_flags > 0:
            x_flags = x_clin_cont[:, self.num_clin_cont_raw:]
            if self.training and self.clin_col_dropout > 0.0:
                mf = (torch.rand_like(x_flags) > self.clin_col_dropout).float()
                x_flags = (x_flags * mf) / (1.0 - self.clin_col_dropout)
            base_parts.append(x_flags)

        h_clin_base = self.clin_base_proj(torch.cat(base_parts, dim=-1))

        if self.plr_embed is not None and x_num_raw is not None:
            plr_feat = self.plr_embed(x_num_raw, col_drop_mask=num_mask)
            if num_mask is not None:
                plr_feat = plr_feat / (1.0 - self.clin_col_dropout)
            h_clin_plr = self.plr_proj(plr_feat)
            h_clin = self.clin_out_norm(h_clin_base + self.plr_gate * h_clin_plr)
        else:
            h_clin = h_clin_base

        mod_keep = None
        if self.training and self.modality_dropout > 0.0:
            mod_keep = (torch.rand(h_clin.size(0), 1, device=h_clin.device) > self.modality_dropout).float()
            h_clin = h_clin * mod_keep

        q_vec = torch.where(h_clin.abs().sum(dim=-1, keepdim=True) > 1e-6, h_clin, h_ecg_global)
        attn_out, _ = self.cross_attn(query=q_vec.unsqueeze(1), key=ecg_seq, value=ecg_seq)
        h_ecg_pure = self.attn_norm(h_ecg_global + attn_out.squeeze(1))

        film_params = self.film_generator(h_clin)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        gamma = 0.35 * torch.tanh(gamma)
        beta = 0.35 * torch.tanh(beta)
        if mod_keep is not None:
            gamma = gamma * mod_keep
            beta = beta * mod_keep
        h_ecg_modulated = (1.0 + gamma) * h_ecg_pure + beta

        h_fused = (
            h_ecg_pure
            + self.clin_skip_gate * h_clin
            + self.fusion_mlp(torch.cat([h_ecg_pure, h_ecg_modulated, h_clin], dim=-1))
        )

        logits = torch.cat([
            self.head_acute(h_fused),
            self.head_icu(h_fused),
            self.head_mortality(h_fused),
        ], dim=-1)

        if self.training:
            h_rev = grad_reverse(h_fused, lambd=grl_lambda)
            adv_cat_logits = [head(h_rev) for head in self.adv_demo_cat_heads]
            adv_age_pred = self.adv_demo_age_head(h_rev) if self.adv_demo_age_head is not None else None
            return logits, h_fused, adv_cat_logits, adv_age_pred

        if return_rep:
            return logits, h_fused
        return logits


# v4.3 正式別名（保留 V41 名稱供既有評估/推論腳本相容匯入）
DebiasedPrehospitalCrossAttnNetV43 = DebiasedPrehospitalCrossAttnNetV41


# ==========================================
# 7. 濾波前物理肢體電極假影注入器
# ==========================================
@torch.no_grad()
def inject_symmetric_limb_artifact(
    ecg: torch.Tensor,
    y: torch.Tensor,
    prob: float = 0.30,
    amp_scale_pos: float = 0.80,
) -> torch.Tensor:
    ecg = torch.nan_to_num(ecg, nan=0.0, posinf=0.0, neginf=0.0)
    B, C, L = ecg.shape
    device = ecg.device

    apply_mask = (torch.rand(B, 1, 1, device=device) < prob).float()
    if apply_mask.sum() == 0:
        return ecg

    has_pos = (torch.nansum((y > 0.5).float(), dim=-1) > 0)
    amp_scale = torch.where(has_pos, amp_scale_pos, 1.0).view(B, 1, 1)

    lead_std = torch.clamp(ecg.std(dim=-1, keepdim=True), min=0.05, max=1.5).mean(dim=1, keepdim=True)
    t = torch.linspace(0, 10.0, L, device=device).view(1, 1, L)

    c1 = torch.empty(B, 1, 1, device=device).uniform_(0.8, 9.2)
    w1 = torch.empty(B, 1, 1, device=device).uniform_(0.12, 0.35)
    a1 = torch.empty(B, 1, 1, device=device).uniform_(-1.4, 1.4) * lead_std
    dip = a1 * torch.exp(-((t - c1) / w1) ** 2)

    freq = torch.empty(B, 1, 1, device=device).uniform_(0.8, 2.2)
    wander = 0.30 * lead_std * torch.sin(2 * math.pi * freq * t)
    emg = 0.40 * lead_std * torch.randn(B, 1, L, device=device) * torch.exp(-((t - c1) / (w1 * 3.0)) ** 2)

    raw_artifact = (dip + wander + emg) * amp_scale * apply_mask

    elec_choice = torch.randint(0, 3, (B,), device=device)
    coupling_table = torch.tensor([
        [-1.0, -1.0,  0.0,  1.0, -0.5, -0.5, 0., 0., 0., 0., 0., 0.],  # RA
        [ 1.0,  0.0, -1.0, -0.5, -0.5,  1.0, 0., 0., 0., 0., 0., 0.],  # LA
        [ 0.0,  1.0,  1.0, -0.5,  1.0, -0.5, 0., 0., 0., 0., 0., 0.],  # LL
    ], dtype=ecg.dtype, device=device)
    coupler = coupling_table[elec_choice].unsqueeze(-1)
    return ecg + coupler * raw_artifact


# ==========================================
# 8. 任務均權多任務損失 + 批次協方差去相關懲罰
# ==========================================
class MaskedMultiTaskLossV41(nn.Module):
    def __init__(
        self,
        pos_weights: torch.Tensor,
        use_asymmetric_focal: bool = True,
        gamma_pos: float = 0.5,
        gamma_neg: float = 1.5,
        focal_weight: float = 0.35,
        mono_weight: float = 0.05,
    ):
        super().__init__()
        self.register_buffer("pos_weights", pos_weights)
        self.use_asymmetric_focal = use_asymmetric_focal
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.focal_weight = focal_weight
        self.mono_weight = mono_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        valid_mask = ~torch.isnan(targets)
        if valid_mask.sum() == 0:
            return logits.sum() * 0.0

        raw_binary = (torch.nan_to_num(targets, nan=0.0) > 0.5).float()

        bce_weighted = F.binary_cross_entropy_with_logits(
            logits, raw_binary, pos_weight=self.pos_weights, reduction="none"
        )
        if self.use_asymmetric_focal:
            bce_unweighted = F.binary_cross_entropy_with_logits(logits, raw_binary, reduction="none")
            probs_det = torch.sigmoid(logits).detach()
            pt = probs_det * raw_binary + (1.0 - probs_det) * (1.0 - raw_binary)
            gamma = raw_binary * self.gamma_pos + (1.0 - raw_binary) * self.gamma_neg
            focal_factor = torch.pow(torch.clamp(1.0 - pt, min=1e-4, max=1.0), gamma)
            pos_scale = raw_binary * torch.clamp(self.pos_weights, min=1.0, max=8.0).unsqueeze(0) + (1.0 - raw_binary)
            asym_focal = pos_scale * focal_factor * bce_unweighted
            combined = (1.0 - self.focal_weight) * bce_weighted + self.focal_weight * asym_focal
        else:
            combined = bce_weighted

        valid_f = valid_mask.float()
        task_counts = valid_f.sum(dim=0)
        active = task_counts > 0
        per_task_loss = (combined * valid_f).sum(dim=0) / torch.clamp(task_counts, min=1.0)
        cls_loss = per_task_loss[active].mean()

        if self.mono_weight > 0.0 and logits.shape[1] >= 15:
            probs = torch.sigmoid(logits)
            mort_viol = F.relu(probs[:, 8:13] - probs[:, 9:14]).mean()
            icu_viol = F.relu(probs[:, 6] - probs[:, 7]).mean()
            return cls_loss + self.mono_weight * (mort_viol + icu_viol)

        return cls_loss


def compute_batch_cov_debias_loss(
    h_rep: torch.Tensor,
    x_demo_cat: torch.Tensor,
    x_demo_cont: torch.Tensor = None,
    debias_age: bool = False,
) -> torch.Tensor:
    h = h_rep.float()
    loss = h.new_tensor(0.0)
    n_terms = 0

    for c_i in range(x_demo_cat.shape[1]):
        y_c = x_demo_cat[:, c_i]
        valid = y_c > 0
        if int(valid.sum()) < 16:
            continue
        yv = y_c[valid]
        uniq = torch.unique(yv)
        if len(uniq) < 2:
            continue

        hv = h[valid]
        hv = (hv - hv.mean(dim=0, keepdim=True)) / (hv.std(dim=0, keepdim=True) + 1e-4)

        oh = (yv.unsqueeze(1) == uniq.unsqueeze(0)).float()
        oh = (oh - oh.mean(dim=0, keepdim=True)) / (oh.std(dim=0, keepdim=True) + 1e-4)

        corr = (hv.T @ oh) / float(hv.size(0))
        loss = loss + (corr ** 2).mean()
        n_terms += 1

    if debias_age and x_demo_cont is not None and x_demo_cont.shape[1] > 0:
        hv = (h - h.mean(dim=0, keepdim=True)) / (h.std(dim=0, keepdim=True) + 1e-4)
        av = x_demo_cont.float()
        av = (av - av.mean(dim=0, keepdim=True)) / (av.std(dim=0, keepdim=True) + 1e-4)
        corr = (hv.T @ av) / float(hv.size(0))
        loss = loss + (corr ** 2).mean()
        n_terms += 1

    return loss / max(n_terms, 1)


# ==========================================
# 9. 學習率排程與數值安全訓練 / 驗證迴圈
# ==========================================
def build_step_warmup_cosine_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.02):
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model, ema_helper, main_params, adv_params,
    dataloader, optimizer, scheduler, criterion, device,
    epoch, total_epochs, max_grad_norm=1.0
):
    model.train()
    model.keep_pretrained_dae_eval()

    num_batches = len(dataloader)
    total_steps = total_epochs * num_batches
    debias_start_steps = int(CONFIG["debias_start_epoch"] * num_batches)

    total_loss = 0.0
    valid_samples = 0
    skipped_batches = 0
    all_probs, all_targets = [], []

    for batch_idx, (ecg, x_d_cat, x_d_cont, x_c_cat, x_c_cont, y) in enumerate(dataloader):
        global_step = epoch * num_batches + batch_idx

        if global_step < debias_start_steps:
            ramp = 0.0
        else:
            p = float(global_step - debias_start_steps) / max(1, total_steps - debias_start_steps)
            ramp = 2.0 / (1.0 + math.exp(-6.0 * p)) - 1.0

        grl_lambda = CONFIG["adv_lambda_max"] * ramp
        cov_weight = CONFIG["cov_debias_weight"] * ramp

        ecg = ecg.to(device, non_blocking=True)
        x_d_cat = x_d_cat.to(device, non_blocking=True)
        x_d_cont = x_d_cont.to(device, non_blocking=True)
        x_c_cat = x_c_cat.to(device, non_blocking=True)
        x_c_cont = x_c_cont.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        ecg = inject_symmetric_limb_artifact(
            ecg, y,
            prob=CONFIG["artifact_aug_prob"],
            amp_scale_pos=CONFIG["artifact_amp_scale_pos"],
        )

        optimizer.zero_grad(set_to_none=True)

        logits, h_fused, adv_cat_logits, adv_age_pred = model(
            ecg, x_d_cont, x_c_cat, x_c_cont, grl_lambda=grl_lambda
        )

        logits_fp32 = logits.float()
        task_loss = criterion(logits_fp32, y)

        adv_loss = torch.tensor(0.0, device=device)
        adv_terms = 0
        for c_i, c_logit in enumerate(adv_cat_logits):
            target_c = x_d_cat[:, c_i]
            valid_c = target_c > 0
            if valid_c.any():
                adv_loss = adv_loss + F.cross_entropy(c_logit.float()[valid_c], target_c[valid_c])
                adv_terms += 1
        if adv_age_pred is not None and x_d_cont.shape[1] > 0:
            adv_loss = adv_loss + F.smooth_l1_loss(adv_age_pred.float(), x_d_cont.float())
            adv_terms += 1
        if adv_terms > 0:
            adv_loss = adv_loss / adv_terms

        cov_loss = (
            compute_batch_cov_debias_loss(h_fused, x_d_cat, x_d_cont, debias_age=CONFIG["debias_age"])
            if cov_weight > 0.0 else torch.tensor(0.0, device=device)
        )

        loss = task_loss + CONFIG["adv_loss_weight"] * adv_loss + cov_weight * cov_loss
        if not torch.isfinite(loss):
            skipped_batches += 1
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            continue

        loss.backward()

        main_gn = torch.nn.utils.clip_grad_norm_(main_params, max_norm=max_grad_norm)
        adv_gn = (
            torch.nn.utils.clip_grad_norm_(adv_params, max_norm=max_grad_norm)
            if len(adv_params) > 0 else torch.tensor(0.0, device=device)
        )
        if (not torch.isfinite(main_gn)) or (not torch.isfinite(adv_gn)):
            skipped_batches += 1
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            continue

        optimizer.step()
        scheduler.step()
        if ema_helper is not None:
            ema_helper.update(model)

        bs = ecg.size(0)
        total_loss += task_loss.item() * bs
        valid_samples += bs
        all_probs.append(torch.sigmoid(logits_fp32).detach().cpu().numpy())
        all_targets.append(y.cpu().numpy())

    if skipped_batches > 0:
        print(f"    ⚠️ Epoch {epoch+1:02d} 攔截並跳過 {skipped_batches}/{num_batches} 個非有限 Loss/Grad 批次")

    if len(all_probs) == 0:
        nan_arr = np.full(CONFIG["num_tasks"], np.nan, dtype=np.float64)
        return float("nan"), nan_arr, nan_arr, float("nan"), float("nan"), float("nan")

    avg_loss = total_loss / max(1, valid_samples)
    y_prob = np.vstack(all_probs)
    y_true = np.vstack(all_targets)
    task_aucs, task_aps, macro_auc, macro_ap, rare_ap = compute_multitask_metrics(y_true, y_prob)
    return avg_loss, task_aucs, task_aps, macro_auc, macro_ap, rare_ap


@torch.no_grad()
def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_logits, all_targets = [], []

    for ecg, _, x_d_cont, x_c_cat, x_c_cont, y in dataloader:
        ecg = ecg.to(device, non_blocking=True)
        x_d_cont = x_d_cont.to(device, non_blocking=True)
        x_c_cat = x_c_cat.to(device, non_blocking=True)
        x_c_cont = x_c_cont.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(ecg, x_d_cont, x_c_cat, x_c_cont, grl_lambda=0.0)
        logits_fp32 = logits.float()
        if criterion is not None:
            total_loss += criterion(logits_fp32, y).item() * ecg.size(0)

        all_logits.append(logits_fp32.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / max(len(dataloader.dataset), 1) if criterion is not None else 0.0
    y_logits = np.vstack(all_logits).astype(np.float32)
    y_probs = sigmoid_np(y_logits).astype(np.float32)
    y_true = np.vstack(all_targets)
    task_aucs, task_aps, macro_auc, macro_ap, rare_ap = compute_multitask_metrics(y_true, y_probs)
    return avg_loss, task_aucs, task_aps, macro_auc, macro_ap, rare_ap, y_true, y_logits, y_probs


# ==========================================
# 10. Learning Curve 繪圖
# ==========================================
def _pad_curves_locf(curves_list, max_epochs: int):
    aligned = np.zeros((len(curves_list), max_epochs), dtype=np.float64)
    for i, c in enumerate(curves_list):
        L = len(c)
        aligned[i, :L] = c
        if L < max_epochs:
            aligned[i, L:] = c[-1]
    return aligned


def export_learning_curves(
    fold_train_losses, fold_val_losses,
    fold_train_macro_aucs, fold_val_macro_aucs,
    fold_val_rare_aps,
    task_history_train_auc, task_history_val_auc,
    save_dir: Path, num_tasks: int = 15, max_epochs: int = 15,
):
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    for f_idx in range(len(fold_train_losses)):
        ep_x = range(1, len(fold_train_losses[f_idx]) + 1)
        c = colors[f_idx % len(colors)]
        axes[0].plot(ep_x, fold_train_losses[f_idx], label=f"F{f_idx+1} Tr", color=c, linestyle="-", alpha=0.55)
        axes[0].plot(ep_x, fold_val_losses[f_idx], label=f"F{f_idx+1} Va", color=c, linestyle="--", alpha=0.8)
        axes[1].plot(ep_x, fold_train_macro_aucs[f_idx], label=f"F{f_idx+1} Tr", color=c, linestyle="-", alpha=0.55)
        axes[1].plot(ep_x, fold_val_macro_aucs[f_idx], label=f"F{f_idx+1} Va", color=c, linestyle="--", alpha=0.8)
        axes[2].plot(ep_x, fold_val_rare_aps[f_idx], label=f"F{f_idx+1} Va RarePR", color=c, linestyle="--", alpha=0.8)

    if len(fold_val_macro_aucs) > 0:
        full_x = np.arange(1, max_epochs + 1)
        axes[1].plot(full_x, _pad_curves_locf(fold_val_macro_aucs, max_epochs).mean(axis=0),
                     label="Mean Val (LOCF)", color="black", linewidth=2.5)
        axes[2].plot(full_x, _pad_curves_locf(fold_val_rare_aps, max_epochs).mean(axis=0),
                     label="Mean Val (LOCF)", color="black", linewidth=2.5)

    axes[0].set_title("v4.3 Loss Curve", fontsize=12, fontweight="bold")
    axes[1].set_title("v4.3 Macro ROC-AUC (15 Tasks)", fontsize=12, fontweight="bold")
    axes[2].set_title("v4.3 Rare Tasks Val PR-AUC", fontsize=12, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Epochs")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)

    plt.tight_layout()
    overall_path = save_dir / "multimodal_v4_3_overall_learning_curve.png"
    plt.savefig(overall_path, dpi=150)
    plt.close()
    print(f"📈 已輸出整體 Learning Curve: {overall_path}")

    for t_idx in range(num_tasks):
        plt.figure(figsize=(10, 5.5))
        for f_idx in range(len(task_history_train_auc[t_idx])):
            tr_c = task_history_train_auc[t_idx][f_idx]
            va_c = task_history_val_auc[t_idx][f_idx]
            ep_x = range(1, len(tr_c) + 1)
            c = colors[f_idx % len(colors)]
            plt.plot(ep_x, tr_c, label=f"F{f_idx+1} Train", color=c, linestyle="-", alpha=0.65)
            plt.plot(ep_x, va_c, label=f"F{f_idx+1} Val", color=c, linestyle="--", alpha=0.85)
        plt.title(f"v4.3 Task {t_idx+1:02d} ({TASK_NAMES[t_idx]}) ROC-AUC Curve", fontsize=12, fontweight="bold")
        plt.xlabel("Epochs")
        plt.ylabel("ROC-AUC")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(save_dir / f"multimodal_v4_3_task_{t_idx+1:02d}_learning_curve.png", dpi=150)
        plt.close()


# ==========================================
# 11. 主執行流程
# ==========================================
def main():
    seed_everything(CONFIG["seed"])
    sync_dae_v2_config()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 已啟用 Apple Silicon MPS GPU (凍結 DAE 推論 bfloat16 + 主網路 FP32 + 延遲 EMA)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("🚀 已啟用 NVIDIA CUDA GPU (凍結 DAE 推論 bfloat16 + 主網路 FP32 + 延遲 EMA)")
    else:
        device = torch.device("cpu")
        print("⚠️ 使用 CPU 執行運算")

    data_dir = Path(CONFIG["data_dir"])
    memmap_file = data_dir / "mimic_ecg.npy"
    if not memmap_file.exists():
        raise FileNotFoundError(
            f"❌ 找不到原始心電圖檔 {memmap_file}！(為避免雙重濾波，本腳本禁止退回讀取離線濾波檔)"
        )

    tv_path = data_dir / CONFIG["train_val_pkl_name"]
    test_path = data_dir / CONFIG["test_pkl_name"]
    schema_path = data_dir / CONFIG["schema_json_name"]
    for p in (tv_path, test_path, schema_path):
        if not p.exists():
            raise FileNotFoundError(f"❌ 找不到階段 1 (v3 Trauma) 輸出檔 {p}！請先執行 tabular_data_v3_trauma.py。")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    assert schema["task_names"] == TASK_NAMES, "❌ feature_schema_v3_trauma.json 的任務順序與 TASK_NAMES 不一致！"

    df_train_val = pd.read_pickle(tv_path).reset_index(drop=True)
    df_test = pd.read_pickle(test_path).reset_index(drop=True)
    groups_tv = get_patient_groups(df_train_val)
    groups_test = get_patient_groups(df_test)
    assert len(set(groups_tv).intersection(set(groups_test))) == 0, "❌ TrainVal 與 Test 偵測到病患重疊！"

    (
        demo_cat_tv, demo_cont_tv_raw, clin_cat_tv, clin_cont_tv_raw,
        Y_tv, clin_cont_raw_k, derived_names, kept_clin_cat_names
    ) = extract_v3_trauma_matrices(
        df_train_val, schema,
        add_derived=CONFIG["use_derived_vitals"],
        use_missing_flags=CONFIG["use_missing_flags"],
        drop_esi=CONFIG["drop_esi"],
        use_trauma=CONFIG["use_trauma"],
    )
    (
        demo_cat_te, demo_cont_te_raw, clin_cat_te, clin_cont_te_raw,
        Y_test, clin_cont_raw_k_te, _, kept_clin_cat_names_te
    ) = extract_v3_trauma_matrices(
        df_test, schema,
        add_derived=CONFIG["use_derived_vitals"],
        use_missing_flags=CONFIG["use_missing_flags"],
        drop_esi=CONFIG["drop_esi"],
        use_trauma=CONFIG["use_trauma"],
    )
    assert clin_cont_raw_k == clin_cont_raw_k_te
    assert kept_clin_cat_names == kept_clin_cat_names_te

    num_demo_cat = demo_cat_tv.shape[1]
    num_demo_cont = demo_cont_tv_raw.shape[1]
    num_clin_cat = clin_cat_tv.shape[1]
    num_clin_cont = clin_cont_tv_raw.shape[1]
    num_tasks = Y_tv.shape[1]

    print(
        f"📊 v4.3 特徵結構 | Protected Demo(Cat:{num_demo_cat}, 推論期 100% 盲蔽) | "
        f"Clin(Cat:{num_clin_cat} {kept_clin_cat_names}, ContRaw+Derived:{clin_cont_raw_k}, "
        f"NanFlags:{num_clin_cont - clin_cont_raw_k}) | Derived: {derived_names}"
    )

    verify_mimic_lead_order(memmap_file, df_train_val["npy_index"].values, n_check=200)

    dae_weight_path = Path(CONFIG["pretrained_dae_path"])
    if not dae_weight_path.exists():
        raise FileNotFoundError(f"❌ 找不到階段 2 DAE v2 權重檔: {dae_weight_path}")
    current_dae_sha256 = compute_file_sha256(dae_weight_path)
    print(f"🔑 當前 DAE v2 權重指紋 (SHA256 前12碼): {current_dae_sha256[:12]}")

    model_save_dir = data_dir / CONFIG["save_dir_name"]
    model_save_dir.mkdir(parents=True, exist_ok=True)

    stale_found = False
    for f_check in range(1, CONFIG["n_folds"] + 1):
        mp_check = model_save_dir / f"debiased_cross_attn_v4_3_fold{f_check}_meta.npz"
        if mp_check.exists():
            m_tmp = np.load(mp_check)
            saved_sha = str(m_tmp["dae_sha256"].item()) if "dae_sha256" in m_tmp else ""
            saved_emb_std = float(m_tmp["cat_emb_init_std"].item()) if "cat_emb_init_std" in m_tmp else -1.0
            saved_ver = str(m_tmp["model_version"].item()) if "model_version" in m_tmp else ""
            if (
                saved_sha != current_dae_sha256
                or abs(saved_emb_std - float(CONFIG["cat_emb_init_std"])) > 1e-6
                or saved_ver != CONFIG["model_version"]
            ):
                stale_found = True
                break

    if stale_found:
        backup_dir = model_save_dir / f"backup_old_dae_{time.strftime('%Y%m%d_%H%M%S')}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        moved = 0
        for item in model_save_dir.iterdir():
            if item.is_file():
                shutil.move(str(item), str(backup_dir / item.name))
                moved += 1
        print(f"📦 偵測到舊版 DAE 訓練之歷史檔，已自動備份 {moved} 個檔案至: {backup_dir}")

    with open(model_save_dir / "v4_3_run_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **CONFIG,
                "dae_weight_sha256": current_dae_sha256,
                "lead_order_verified": True,
                "trauma_source_mode": schema.get("trauma_source_mode", "unknown"),
                "trauma_feature_group": schema.get("trauma_feature_group", "unknown"),
                "kept_clin_cat_names": kept_clin_cat_names,
                "derived_vital_names": derived_names,
                "clin_cont_raw_k_with_derived": clin_cont_raw_k,
                "task_redline_guardrails": {f"Task_{k+1:02d}": v for k, v in TASK_REDLINE_GUARDRAILS.items()},
            },
            f, indent=2, ensure_ascii=False,
        )

    strat_y_tv = build_rarest_positive_strat_target(Y_tv)
    sgkf = StratifiedGroupKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_splits = list(sgkf.split(df_train_val, strat_y_tv, groups=groups_tv))

    oof_logits_raw = np.full_like(Y_tv, np.nan, dtype=np.float32)
    test_fold_logits_raw = []
    best_epochs_per_fold = []

    fold_train_losses, fold_val_losses = [], []
    fold_train_macro_aucs, fold_val_macro_aucs, fold_val_rare_aps = [], [], []
    task_history_train_auc = {i: [] for i in range(num_tasks)}
    task_history_val_auc = {i: [] for i in range(num_tasks)}

    print("\n================ 啟動 5-Fold v4.3 無洩漏多模態訓練 (方案 A: 全 5 折統一 cat_emb_init_std=0.20 + Epoch 1 鞍點守衛) ================")

    for fold, (train_idx, val_idx) in enumerate(fold_splits):
        assert len(set(groups_tv[train_idx]).intersection(set(groups_tv[val_idx]))) == 0
        print(f"\n--- [Fold {fold+1}/{CONFIG['n_folds']}] Train={len(train_idx):,} 筆 | Val={len(val_idx):,} 筆 ---")

        best_model_path = model_save_dir / f"debiased_cross_attn_v4_3_fold{fold+1}.pth"
        meta_save_path = model_save_dir / f"debiased_cross_attn_v4_3_fold{fold+1}_meta.npz"

        if best_model_path.exists() and meta_save_path.exists():
            meta = np.load(meta_save_path)
            saved_sha = str(meta["dae_sha256"].item()) if "dae_sha256" in meta else ""
            saved_emb_std = float(meta["cat_emb_init_std"].item()) if "cat_emb_init_std" in meta else -1.0
            saved_ver = str(meta["model_version"].item()) if "model_version" in meta else ""
            if (
                saved_sha == current_dae_sha256
                and abs(saved_emb_std - float(CONFIG["cat_emb_init_std"])) <= 1e-6
                and saved_ver == CONFIG["model_version"]
            ):
                print(
                    f"⏭️ 偵測到 Fold {fold+1} 已使用相同 {CONFIG['model_version']} / DAE ({current_dae_sha256[:8]}) / "
                    f"EmbStd={CONFIG['cat_emb_init_std']:.2f} 訓練完成，直接載入 raw logits..."
                )
                oof_logits_raw[val_idx] = meta["val_logits_raw"]
                test_fold_logits_raw.append(meta["test_logits_raw"])
                best_epochs_per_fold.append(int(meta["best_epoch"]))
                continue

        clip_v = CONFIG["cont_clip_value"]
        d_tr, d_va, d_te, d_med, d_mean, d_std = fit_and_apply_fold_scaler(
            demo_cont_tv_raw[train_idx], demo_cont_tv_raw[val_idx], demo_cont_te_raw,
            scale_first_k=num_demo_cont, clip_v=clip_v,
        )
        c_tr, c_va, c_te, c_med, c_mean, c_std = fit_and_apply_fold_scaler(
            clin_cont_tv_raw[train_idx], clin_cont_tv_raw[val_idx], clin_cont_te_raw,
            scale_first_k=clin_cont_raw_k, clip_v=clip_v,
        )

        fold_train_dataset = MultimodalPrehospitalDatasetV41(
            df=df_train_val.iloc[train_idx].reset_index(drop=True),
            ecg_npy_path=memmap_file,
            demo_cat=demo_cat_tv[train_idx], demo_cont=d_tr,
            clin_cat=clin_cat_tv[train_idx], clin_cont=c_tr,
            labels=Y_tv[train_idx],
        )
        fold_val_dataset = MultimodalPrehospitalDatasetV41(
            df=df_train_val.iloc[val_idx].reset_index(drop=True),
            ecg_npy_path=memmap_file,
            demo_cat=demo_cat_tv[val_idx], demo_cont=d_va,
            clin_cat=clin_cat_tv[val_idx], clin_cont=c_va,
            labels=Y_tv[val_idx],
        )
        fold_test_dataset = MultimodalPrehospitalDatasetV41(
            df=df_test, ecg_npy_path=memmap_file,
            demo_cat=demo_cat_te, demo_cont=d_te,
            clin_cat=clin_cat_te, clin_cont=c_te,
            labels=Y_test,
        )

        train_loader = DataLoader(
            fold_train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,
            num_workers=CONFIG["train_workers"], pin_memory=False, drop_last=True,
            prefetch_factor=2, persistent_workers=(CONFIG["train_workers"] > 0),
        )
        val_loader = DataLoader(
            fold_val_dataset, batch_size=CONFIG["batch_size"], shuffle=False,
            num_workers=CONFIG["eval_workers"], pin_memory=False, persistent_workers=False,
        )
        test_loader = DataLoader(
            fold_test_dataset, batch_size=CONFIG["batch_size"], shuffle=False,
            num_workers=CONFIG["eval_workers"], pin_memory=False, persistent_workers=False,
        )

        pos_weights = calculate_task_pos_weights(
            Y_tv[train_idx], dampen_factor=CONFIG["pos_weight_dampen"], max_w=CONFIG["pos_weight_max"]
        ).to(device)
        criterion = MaskedMultiTaskLossV41(
            pos_weights=pos_weights,
            use_asymmetric_focal=CONFIG["use_asymmetric_focal"],
            gamma_pos=CONFIG["focal_gamma_pos"],
            gamma_neg=CONFIG["focal_gamma_neg"],
            focal_weight=CONFIG["focal_loss_weight"],
            mono_weight=CONFIG["mono_loss_weight"],
        )

        best_epoch = 1
        tr_loss_hist, va_loss_hist = [], []
        tr_macro_hist, va_macro_hist, va_rare_ap_hist = [], [], []
        fold_tr_task_hist = [[] for _ in range(num_tasks)]
        fold_va_task_hist = [[] for _ in range(num_tasks)]

        for attempt in range(CONFIG["max_saddle_restarts"] + 1):
            attempt_seed = CONFIG["seed"] + fold + 100 * attempt
            seed_everything(attempt_seed)
            if attempt > 0:
                print(f"  🔄 [鞍點守衛觸發] 重新初始化 Fold {fold+1} (Attempt {attempt+1}, seed={attempt_seed})...")
                if best_model_path.exists():
                    best_model_path.unlink()

            model = DebiasedPrehospitalCrossAttnNetV41(
                num_demo_cat=num_demo_cat,
                num_demo_cont=num_demo_cont,
                num_clin_cat=num_clin_cat,
                num_clin_cont=num_clin_cont,
                num_clin_cont_raw=clin_cont_raw_k,
                in_channels=CONFIG["in_channels"],
                hidden_channels=CONFIG["hidden_channels"],
                d_model=CONFIG["d_model"],
                n_heads=CONFIG["n_heads"],
                transformer_layers=CONFIG["transformer_layers"],
                num_tasks=num_tasks,
                cat_num_embeddings=CONFIG["cat_num_embeddings"],
                cat_emb_dim=CONFIG["cat_emb_dim"],
                cat_emb_init_std=CONFIG["cat_emb_init_std"],
                dropout=CONFIG["dropout"],
                plr_n_frequencies=CONFIG["plr_n_frequencies"],
                plr_embed_dim=CONFIG["plr_embed_dim"],
                plr_sigma=CONFIG["plr_sigma"],
                plr_init_gate=CONFIG["plr_init_gate"],
                clin_col_dropout=CONFIG["clin_col_dropout"],
                modality_dropout=CONFIG["modality_dropout"],
                tab_zero_aug_prob=CONFIG["tab_zero_aug_prob"],
                debias_age=CONFIG["debias_age"],
                dae_base_ch=CONFIG["dae_base_ch"],
                qrs_gate_thresh=CONFIG["qrs_gate_thresh"],
                qrs_gate_init_scale=CONFIG["qrs_gate_init_scale"],
                ecg_clip_value=CONFIG["ecg_clip_value"],
            ).to(device)

            model.load_pretrained_morphology_dae(CONFIG["pretrained_dae_path"], device)
            model.keep_pretrained_dae_eval()
            model.init_prior_biases(
                Y_tv[train_idx],
                pos_weights=pos_weights,
                min_bias=CONFIG["prior_bias_min"],
                max_bias=CONFIG["prior_bias_max"],
            )

            ema_helper = None

            backbone_modules = [
                model.ecg_encoder, model.dae_latent_proj, model.ecg_multiscale,
                model.token_downsample, model.ecg_transformer,
            ]
            backbone_params = [p for m in backbone_modules for p in m.parameters() if p.requires_grad]
            backbone_ids = {id(p) for p in backbone_params}
            frozen_ids = {id(p) for p in model.parameters() if not p.requires_grad}
            adv_ids = model.get_adv_param_ids()

            head_params = [p for p in model.parameters() if id(p) not in backbone_ids and id(p) not in frozen_ids]
            main_params = [p for p in model.parameters() if p.requires_grad and id(p) not in adv_ids]
            adv_params = [p for p in model.parameters() if p.requires_grad and id(p) in adv_ids]

            optimizer = torch.optim.AdamW([
                {"params": backbone_params, "lr": CONFIG["lr_backbone"]},
                {"params": head_params, "lr": CONFIG["lr_head"]},
            ], weight_decay=CONFIG["weight_decay"])

            total_steps = CONFIG["epochs"] * len(train_loader)
            warmup_steps = int(CONFIG["warmup_epochs"] * len(train_loader))
            scheduler = build_step_warmup_cosine_scheduler(
                optimizer, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=CONFIG["min_lr_ratio"]
            )

            best_composite_score = -1.0
            best_epoch = 1
            patience_counter = 0

            tr_loss_hist, va_loss_hist = [], []
            tr_macro_hist, va_macro_hist, va_rare_ap_hist = [], [], []
            fold_tr_task_hist = [[] for _ in range(num_tasks)]
            fold_va_task_hist = [[] for _ in range(num_tasks)]
            hit_saddle = False

            for epoch in range(CONFIG["epochs"]):
                t0 = time.time()

                if CONFIG["use_ema"] and ema_helper is None and (epoch + 1) >= CONFIG["ema_start_epoch"]:
                    ema_helper = ModelEMA(model, decay=CONFIG["ema_decay"])

                tr_loss, tr_task_aucs, _, tr_macro_auc, _, _ = train_one_epoch(
                    model, ema_helper, main_params, adv_params,
                    train_loader, optimizer, scheduler, criterion, device,
                    epoch=epoch, total_epochs=CONFIG["epochs"], max_grad_norm=CONFIG["max_grad_norm"],
                )

                eval_net = ema_helper.ema if ema_helper is not None else model
                eval_tag = "EMA" if ema_helper is not None else "Raw"
                va_loss, va_task_aucs, _, va_macro_auc, va_macro_ap, va_rare_ap, _, _, _ = evaluate_model(
                    eval_net, val_loader, criterion, device
                )
                elapsed = time.time() - t0

                tr_loss_hist.append(tr_loss)
                va_loss_hist.append(va_loss)
                tr_macro_hist.append(tr_macro_auc)
                va_macro_hist.append(va_macro_auc)
                va_rare_ap_hist.append(va_rare_ap)
                for t_i in range(num_tasks):
                    fold_tr_task_hist[t_i].append(tr_task_aucs[t_i])
                    fold_va_task_hist[t_i].append(va_task_aucs[t_i])

                composite_score = 0.5 * va_macro_auc + 0.5 * va_rare_ap
                mark = ""
                if np.isfinite(composite_score) and composite_score > best_composite_score + 1e-4:
                    best_composite_score = composite_score
                    best_epoch = epoch + 1
                    patience_counter = 0
                    torch.save(eval_net.state_dict(), best_model_path)
                    mark = " ⭐"
                else:
                    patience_counter += 1

                print(
                    f"  Epoch {epoch+1:02d}/{CONFIG['epochs']:02d} ({elapsed:5.1f}s) | "
                    f"Train Loss:{tr_loss:.4f} (AUC:{tr_macro_auc:.4f}) | "
                    f"Val({eval_tag}) Loss:{va_loss:.4f} (AUC:{va_macro_auc:.4f}, PR:{va_macro_ap:.4f}, "
                    f"RarePR:{va_rare_ap:.4f}, Score:{composite_score:.4f}){mark}"
                )

                if (
                    (epoch + 1) == CONFIG["saddle_check_epoch"]
                    and (not np.isfinite(va_macro_auc) or va_macro_auc < CONFIG["saddle_auc_floor"])
                    and attempt < CONFIG["max_saddle_restarts"]
                ):
                    print(
                        f"  ⚠️ Epoch {epoch+1} Val AUC={va_macro_auc:.4f} < {CONFIG['saddle_auc_floor']:.2f}，"
                        f"判定陷入初期慢熱/鞍點，立即重啟本折！"
                    )
                    hit_saddle = True
                    break

                if patience_counter >= CONFIG["early_stopping_patience"]:
                    print(f"  ⏹️ 觸發 Early Stopping (Best Epoch: {best_epoch}, Best Score: {best_composite_score:.4f})")
                    break

            if not hit_saddle:
                break

            del model, ema_helper, optimizer, scheduler
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            gc.collect()

        if not best_model_path.exists():
            raise RuntimeError(f"❌ Fold {fold+1} 未能產生有效 Checkpoint！")

        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        _, _, _, best_va_auc, best_va_ap, best_va_rare_ap, _, val_logits_raw, _ = evaluate_model(
            model, val_loader, None, device
        )
        _, _, _, fold_te_auc, fold_te_ap, _, _, test_logits_raw, _ = evaluate_model(
            model, test_loader, None, device
        )
        print(
            f"  ✅ Fold {fold+1} Best Checkpoint (Epoch {best_epoch}) 推論完成 | "
            f"Val AUC:{best_va_auc:.4f} (PR:{best_va_ap:.4f}, RarePR:{best_va_rare_ap:.4f}) | "
            f"Single-Fold Test AUC:{fold_te_auc:.4f} (PR:{fold_te_ap:.4f})"
        )

        # 監控本折學習後之 clin_cat_embeddings 權重尺度與 Trauma(1 vs 2) Token 距離，驗證 5 折一致度
        learned_emb_std = float("nan")
        learned_trauma_dist = float("nan")
        if len(model.clin_cat_embeddings) > 0:
            emb_ws = [e.weight.detach().float().cpu().numpy() for e in model.clin_cat_embeddings]
            learned_emb_std = float(np.mean([np.std(w[1:]) for w in emb_ws]))
            tr_col = next((i for i, nm in enumerate(kept_clin_cat_names) if "trauma" in nm.lower()), 0)
            w_tr = emb_ws[tr_col]
            if w_tr.shape[0] >= 3:
                learned_trauma_dist = float(np.linalg.norm(w_tr[2] - w_tr[1]))
            print(
                f"  🔎 Fold {fold+1} Embedding 健檢 | init_std={CONFIG['cat_emb_init_std']:.2f} → "
                f"learned_std={learned_emb_std:.4f} | Trauma(1 vs 2) L2_dist={learned_trauma_dist:.4f}"
            )

        np.savez_compressed(
            meta_save_path,
            val_logits_raw=val_logits_raw.astype(np.float32),
            test_logits_raw=test_logits_raw.astype(np.float32),
            best_epoch=np.int32(best_epoch),
            demo_cont_median=d_med, demo_cont_mean=d_mean, demo_cont_std=d_std,
            clin_cont_median=c_med, clin_cont_mean=c_mean, clin_cont_std=c_std,
            clin_cont_raw_k=np.int32(clin_cont_raw_k),
            dae_sha256=np.array(current_dae_sha256),
            cat_emb_init_std=np.float32(CONFIG["cat_emb_init_std"]),
            learned_cat_emb_std=np.float32(learned_emb_std),
            learned_trauma_emb_dist=np.float32(learned_trauma_dist),
            model_version=np.array(CONFIG["model_version"]),
        )

        oof_logits_raw[val_idx] = val_logits_raw
        test_fold_logits_raw.append(test_logits_raw)
        best_epochs_per_fold.append(best_epoch)

        fold_train_losses.append(tr_loss_hist)
        fold_val_losses.append(va_loss_hist)
        fold_train_macro_aucs.append(tr_macro_hist)
        fold_val_macro_aucs.append(va_macro_hist)
        fold_val_rare_aps.append(va_rare_ap_hist)
        for t_i in range(num_tasks):
            task_history_train_auc[t_i].append(fold_tr_task_hist[t_i])
            task_history_val_auc[t_i].append(fold_va_task_hist[t_i])

        if getattr(train_loader, "_iterator", None) is not None:
            train_loader._iterator._shutdown_workers()
            train_loader._iterator = None
        fold_train_dataset.close()
        fold_val_dataset.close()
        fold_test_dataset.close()

        del model, ema_helper, optimizer, scheduler, train_loader, val_loader, test_loader
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()

    if len(fold_train_losses) > 0:
        export_learning_curves(
            fold_train_losses, fold_val_losses,
            fold_train_macro_aucs, fold_val_macro_aucs,
            fold_val_rare_aps,
            task_history_train_auc, task_history_val_auc,
            save_dir=model_save_dir, num_tasks=num_tasks, max_epochs=CONFIG["epochs"],
        )

    # ==========================================
    # 12. 修復版 Cross-Fitted (LOFO) Logit 校準 + 機率空間集成 + 護欄紅線驗證
    # ==========================================
    print("\n--- 執行修復版 Cross-Fitted (LOFO) 校準 + 各折先校準再機率空間集成 (消除 Jensen 尾端低估) ---")
    oof_probs_cal = np.full_like(oof_logits_raw, np.nan, dtype=np.float32)
    lofo_fold_temps = np.ones((CONFIG["n_folds"], num_tasks), dtype=np.float32)
    lofo_fold_biases = np.zeros((CONFIG["n_folds"], num_tasks), dtype=np.float32)

    for fold, (train_idx, val_idx) in enumerate(fold_splits):
        f_temps, f_biases = fit_logit_calibrator_v41(Y_tv[train_idx], oof_logits_raw[train_idx])
        lofo_fold_temps[fold] = f_temps
        lofo_fold_biases[fold] = f_biases
        oof_probs_cal[val_idx] = apply_logit_calibrator(oof_logits_raw[val_idx], f_temps, f_biases)

    final_temps, final_biases = fit_logit_calibrator_v41(Y_tv, oof_logits_raw)

    test_fold_logits_stack = np.stack(test_fold_logits_raw, axis=0).astype(np.float32)
    mean_test_logits_raw = np.mean(test_fold_logits_stack, axis=0).astype(np.float32)

    oof_probs_raw_mono = apply_clinical_monotonicity(sigmoid_np(oof_logits_raw).astype(np.float32))
    ensemble_test_probs_raw = apply_clinical_monotonicity(
        np.mean(sigmoid_np(test_fold_logits_stack), axis=0).astype(np.float32)
    )

    if CONFIG["ensemble_prob_space"]:
        test_fold_probs_cal = np.stack(
            [apply_logit_calibrator(test_fold_logits_stack[k], final_temps, final_biases) for k in range(CONFIG["n_folds"])],
            axis=0,
        )
        ensemble_test_probs_cal = apply_clinical_monotonicity(
            np.mean(test_fold_probs_cal, axis=0).astype(np.float32)
        )
        ensemble_mode_str = "prob_avg_after_fold_cal"
    else:
        ensemble_test_probs_cal = apply_logit_calibrator(mean_test_logits_raw, final_temps, final_biases)
        ensemble_mode_str = "logit_avg_before_cal"

    _, _, oof_raw_macro_auc, oof_raw_macro_ap, oof_raw_rare_ap = compute_multitask_metrics(Y_tv, oof_probs_raw_mono)
    oof_aucs, oof_aps, oof_macro_auc, oof_macro_ap, oof_rare_ap = compute_multitask_metrics(Y_tv, oof_probs_cal)
    test_aucs, test_aps, test_macro_auc, test_macro_ap, test_rare_ap = compute_multitask_metrics(Y_test, ensemble_test_probs_cal)

    print(f"\n================ 15 項惡化指數評估總結 (v4.3 | {ensemble_mode_str}) ================")
    summary_rows = []
    youden_thresholds = np.full(num_tasks, np.nan, dtype=np.float32)
    youden_oof_recalls = np.full(num_tasks, np.nan, dtype=np.float32)
    youden_oof_specs = np.full(num_tasks, np.nan, dtype=np.float32)

    for t_idx in range(num_tasks):
        mask_val = ~np.isnan(Y_tv[:, t_idx])
        mask_te = ~np.isnan(Y_test[:, t_idx])
        t_beta, t_spec, t_rec = TASK_TRIAGE_CONFIG.get(t_idx, (0.5, 0.97, 0.05))
        guardrail = TASK_REDLINE_GUARDRAILS.get(t_idx, None)

        clin_th, clin_fb, clin_prec, clin_rec = (np.nan, np.nan, np.nan, np.nan)
        f1_th, best_f1, f1_prec, f1_rec = (np.nan, np.nan, np.nan, np.nan)
        te_clin_p, te_clin_r, te_clin_sp, te_clin_f1 = (np.nan, np.nan, np.nan, np.nan)
        y_th, y_rec, y_sp = (np.nan, np.nan, np.nan)
        te_y_p, te_y_r, te_y_sp = (np.nan, np.nan, np.nan)

        if np.sum(mask_val) > 0 and len(np.unique(Y_tv[mask_val, t_idx])) > 1:
            if guardrail is not None:
                (
                    clin_th, clin_fb, clin_prec, clin_rec,
                    f1_th, best_f1, f1_prec, f1_rec,
                ) = find_guardrailed_bootstrap_threshold(
                    Y_tv[mask_val, t_idx], oof_probs_cal[mask_val, t_idx],
                    beta=t_beta,
                    min_specificity=t_spec,
                    min_recall=t_rec,
                    max_specificity=guardrail["max_specificity"],
                    min_alert_rate=guardrail["min_alert_rate"],
                    n_bootstrap=guardrail["n_bootstrap"],
                    seed=CONFIG["seed"] + t_idx,
                )
            else:
                (
                    clin_th, clin_fb, clin_prec, clin_rec,
                    f1_th, best_f1, f1_prec, f1_rec,
                ) = find_optimal_threshold(
                    Y_tv[mask_val, t_idx], oof_probs_cal[mask_val, t_idx],
                    beta=t_beta, min_specificity=t_spec, min_recall=t_rec,
                )

            te_clin_p, te_clin_r, te_clin_sp, te_clin_f1 = evaluate_at_threshold(
                Y_test[:, t_idx], ensemble_test_probs_cal[:, t_idx], clin_th
            )

            raw_y_th, y_rec, y_sp = compute_youden_threshold(
                Y_tv[mask_val, t_idx], oof_probs_cal[mask_val, t_idx]
            )
            y_th = float(min(raw_y_th, clin_th * 0.90)) if np.isfinite(raw_y_th) and np.isfinite(clin_th) else raw_y_th
            youden_thresholds[t_idx] = y_th
            youden_oof_recalls[t_idx] = y_rec
            youden_oof_specs[t_idx] = y_sp
            if np.isfinite(y_th):
                te_y_p, te_y_r, te_y_sp, _ = evaluate_at_threshold(
                    Y_test[:, t_idx], ensemble_test_probs_cal[:, t_idx], y_th
                )

        yt_te = Y_test[mask_te, t_idx]
        yp_te = ensemble_test_probs_cal[mask_te, t_idx]
        te_prev = float(np.mean(yt_te)) if len(yt_te) > 0 else np.nan
        te_oe = float(np.mean(yp_te) / max(te_prev, 1e-8)) if len(yt_te) > 0 else np.nan
        te_ece = compute_adaptive_ece(yt_te, yp_te)
        te_brier = float(brier_score_loss(yt_te, yp_te)) if len(yt_te) > 0 else np.nan

        tag = " [護欄]" if guardrail is not None else ""
        print(
            f"Task {t_idx+1:02d} ({TASK_NAMES[t_idx]:36s}) | "
            f"[OOF] AUC:{oof_aucs[t_idx]:.4f}, PR:{oof_aps[t_idx]:.4f} | "
            f"[Test] AUC:{test_aucs[t_idx]:.4f}, PR:{test_aps[t_idx]:.4f} | "
            f"Pred/True:{te_oe:4.2f}x, ECE:{te_ece:.4f} | "
            f"黃線:{y_th:.3f}(R:{te_y_r:.2f},Sp:{te_y_sp:.2f}) | "
            f"紅線:{clin_th:.3f}(P:{te_clin_p:.2f},R:{te_clin_r:.2f},Sp:{te_clin_sp:.2f}){tag}"
        )
        summary_rows.append({
            "task_id": f"Task_{t_idx+1:02d}",
            "task_name": TASK_NAMES[t_idx],
            "triage_beta": t_beta,
            "triage_min_specificity": t_spec,
            "cal_temp": float(final_temps[t_idx]),
            "cal_bias": float(final_biases[t_idx]),
            "val_oof_roc_auc": oof_aucs[t_idx],
            "val_oof_pr_auc": oof_aps[t_idx],
            "youden_threshold": y_th,
            "optimal_threshold": clin_th,
            "f1_balanced_threshold": f1_th,
            "val_precision": clin_prec,
            "val_recall": clin_rec,
            "val_best_f1": best_f1,
            "test_roc_auc": test_aucs[t_idx],
            "test_pr_auc": test_aps[t_idx],
            "test_brier_cal": te_brier,
            "test_adaptive_ece_cal": te_ece,
            "test_pred_to_true_ratio": te_oe,
            "test_youden_precision": te_y_p,
            "test_youden_recall": te_y_r,
            "test_youden_specificity": te_y_sp,
            "test_triage_precision": te_clin_p,
            "test_triage_recall": te_clin_r,
            "test_triage_specificity": te_clin_sp,
            "test_triage_f1": te_clin_f1,
        })

    # 創傷 vs 非創傷分層評估 (Subgroup Analysis)
    if "is_trauma" in df_test.columns:
        trauma_mask = (df_test["is_trauma"].values == 1)
        non_trauma_mask = ~trauma_mask
        _, _, tr_auc, tr_ap, tr_rare = compute_multitask_metrics(
            Y_test[trauma_mask], ensemble_test_probs_cal[trauma_mask]
        )
        _, _, ntr_auc, ntr_ap, ntr_rare = compute_multitask_metrics(
            Y_test[non_trauma_mask], ensemble_test_probs_cal[non_trauma_mask]
        )
        print("-----------------------------------------------------------------------------------------------------------")
        print(f"🩹 [Test Subgroup: Trauma     (n={int(trauma_mask.sum()):5,})] ROC-AUC: {tr_auc:.4f} | PR-AUC: {tr_ap:.4f} | Rare PR-AUC: {tr_rare:.4f}")
        print(f"🫀 [Test Subgroup: Non-Trauma (n={int(non_trauma_mask.sum()):5,})] ROC-AUC: {ntr_auc:.4f} | PR-AUC: {ntr_ap:.4f} | Rare PR-AUC: {ntr_rare:.4f}")

    summary_csv_path = model_save_dir / "multimodal_v4_3_evaluation_summary.csv"
    deploy_npz_path = model_save_dir / "deployment_calibration_and_preds_v4_3.npz"
    for target_p in (summary_csv_path, deploy_npz_path):
        bak_p = target_p.with_name(target_p.name + ".pre_postproc_bak")
        if target_p.exists() and not bak_p.exists():
            shutil.copy2(target_p, bak_p)
            print(f"📦 已自動備份原檔至: {bak_p.name}")

    np.savez_compressed(
        deploy_npz_path,
        model_version=np.array(CONFIG["model_version"]),
        cat_emb_init_std=np.float32(CONFIG["cat_emb_init_std"]),
        dae_sha256=np.array(current_dae_sha256),
        ensemble_mode=np.array(ensemble_mode_str),
        final_temps=final_temps,
        final_biases=final_biases,
        lofo_fold_temps=lofo_fold_temps,
        lofo_fold_biases=lofo_fold_biases,
        youden_thresholds=youden_thresholds,
        youden_oof_recalls=youden_oof_recalls,
        youden_oof_specs=youden_oof_specs,
        oof_logits_raw=oof_logits_raw,
        oof_probs_cal=oof_probs_cal,
        test_fold_logits_raw=test_fold_logits_stack,
        test_logits_raw=mean_test_logits_raw,
        test_probs_raw=ensemble_test_probs_raw,
        test_probs_cal=ensemble_test_probs_cal,
    )

    with open(model_save_dir / "fold_cal_params_v4_3.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_version": CONFIG["model_version"],
                "cat_emb_init_std": float(CONFIG["cat_emb_init_std"]),
                "ensemble_mode": ensemble_mode_str,
                "dae_sha256": current_dae_sha256,
                "final_temps": [float(x) for x in final_temps],
                "final_biases": [float(x) for x in final_biases],
                "lofo_fold_temps": [[float(x) for x in row] for row in lofo_fold_temps],
                "lofo_fold_biases": [[float(x) for x in row] for row in lofo_fold_biases],
                "task_redline_guardrails": {f"Task_{k+1:02d}": v for k, v in TASK_REDLINE_GUARDRAILS.items()},
            },
            f, indent=2, ensure_ascii=False,
        )

    mean_ece = float(np.nanmean([r["test_adaptive_ece_cal"] for r in summary_rows]))
    mean_brier = float(np.nanmean([r["test_brier_cal"] for r in summary_rows]))
    mean_oe = float(np.nanmean([r["test_pred_to_true_ratio"] for r in summary_rows]))

    print("-----------------------------------------------------------------------------------------------------------")
    print(f"📊 [未校準 Raw OOF]   ROC-AUC: {oof_raw_macro_auc:.4f} | PR-AUC: {oof_raw_macro_ap:.4f} | Rare PR-AUC: {oof_raw_rare_ap:.4f}")
    print(f"🏆 [Cross-Fit OOF]   ROC-AUC: {oof_macro_auc:.4f} | PR-AUC: {oof_macro_ap:.4f} | Rare PR-AUC: {oof_rare_ap:.4f}")
    print(f"🏆 [Hold-out Test]   ROC-AUC: {test_macro_auc:.4f} | PR-AUC: {test_macro_ap:.4f} | Rare PR-AUC: {test_rare_ap:.4f}")
    print(f"🎯 [Test 校準指標]   Mean Brier: {mean_brier:.5f} | Mean Adap-ECE: {mean_ece:.5f} | Mean Pred/True: {mean_oe:.2f}x")
    print(f"📌 各折最佳 Epoch: {best_epochs_per_fold}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"\n🎉 完整 v4.3 評估彙整表與部署校準檔已輸出至: {summary_csv_path}")


if __name__ == "__main__":
    main()