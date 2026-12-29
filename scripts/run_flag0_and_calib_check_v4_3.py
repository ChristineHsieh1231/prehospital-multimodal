#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v4.3 Missing-Vitals Flag=0 (Pre-Hospital Neutral Mode) & Calibration Verification
=================================================================================
Directly tests whether setting vital-sign missingness flags (*_nan = 0.0) when
vitals are "not yet measured" pre-hospital eliminates the MIMIC-IV-ED MNAR
resuscitation-bay probability inflation (especially T06 Cardiac Arrest, T04
Inotropes, T05 Mech. Ventilation) and restores PR-AUC / Brier / ECE.

Fixes calibration loading to match v4.3 deployment artifacts:
  - Auto-discovers `deployment_calibration_and_preds_v4_3_round3.npz` or
    `deployment_calibration_and_preds_v4_3.npz`
  - Reads `final_temps` & `final_biases` (plus fallback aliases)
  - Applies per-fold logit calibration `sigmoid(z_fold / T + b)` BEFORE
    5-fold probability averaging (matching `app_prehospital_cdss_v4_3.py`)
  - Applies clinical monotonicity constraints (ICU: T08 >= T07; Mortality:
    T14 >= T13 >= T12 >= T11 >= T10 >= T09)

Fast non-shuffled 6-regime evaluation on full Hold-out Test Set (N = 25,896):
  R0_Full                  : Original ECG + Full Tabular
  R1_No_Hemo_Flag1         : Original ECG + Hemo NaN (*_nan = 1.0, MNAR)
  R1_No_Hemo_Flag0         : Original ECG + Hemo NaN (*_nan = 0.0, Pre-hosp Neutral)
  R2_No_All_Vitals_Flag1   : Original ECG + All Vitals NaN (*_nan = 1.0, MNAR)
  R2_No_All_Vitals_Flag0   : Original ECG + All Vitals NaN (*_nan = 0.0, Pre-hosp Neutral)
  R3_ECG_Only_Flag0        : Original ECG + All Tabular Masked (*_nan = 0.0)

Outputs saved to --out_dir (default:
  <ECG_DATA_DIR>/saved_models_dual_debiased_v4_3/stress_test/):
  1. v4_3_flag0_calib_comparison.csv   (15 tasks + MACRO_MEAN wide table)
  2. v4_3_flag0_calib_probs.npz        (calibrated probs + raw ensemble logits + y_true)

Usage:
  python run_flag0_and_calib_check_v4_3.py --dry_run
  caffeinate -i python run_flag0_and_calib_check_v4_3.py
"""

from pathlib import Path
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import re
import glob
import json
import time
import inspect
import argparse
import importlib.util
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

# ==============================================================================
# 1. Default Paths & Canonical 15-Task Order
# ==============================================================================
DEFAULT_DATA_DIR = os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data"))
DEFAULT_MODEL_DIR = os.path.join(DEFAULT_DATA_DIR, "saved_models_dual_debiased_v4_3")
DEFAULT_OUT_DIR = os.path.join(DEFAULT_MODEL_DIR, "stress_test")
DEFAULT_SCHEMA_FILE = "feature_schema_v3_trauma.json"
DEFAULT_TEST_DF_FILE = "test_df_v3_trauma.pkl"
DEFAULT_ECG_NPY_FILE = "mimic_ecg.npy"
DEFAULT_RUN_CONFIG_FILE = "v4_3_run_config.json"

CANONICAL_15_TASKS = [
    "deterioration_severe_hypoxemia",        # 0: T01
    "deterioration_ecmo",                    # 1: T02
    "deterioration_vasopressors",            # 2: T03
    "deterioration_inotropes",               # 3: T04
    "deterioration_mechanical_ventilation",  # 4: T05
    "deterioration_cardiac_arrest",          # 5: T06
    "deterioration_icu_24h",                 # 6: T07
    "deterioration_icu_stay",                # 7: T08
    "deterioration_mortality_1d",            # 8: T09
    "deterioration_mortality_7d",            # 9: T10
    "deterioration_mortality_28d",           # 10: T11
    "deterioration_mortality_90d",           # 11: T12
    "deterioration_mortality_180d",          # 12: T13
    "deterioration_mortality_365d",          # 13: T14
    "deterioration_mortality_stay",          # 14: T15
]

# (regime_name, mask_mode, masked_nan_flag_value)
REGIME_SPECS = [
    ("R0_Full",                "none",      1.0),
    ("R1_No_Hemo_Flag1",       "no_hemo",   1.0),
    ("R1_No_Hemo_Flag0",       "no_hemo",   0.0),
    ("R2_No_All_Vitals_Flag1", "no_vitals", 1.0),
    ("R2_No_All_Vitals_Flag0", "no_vitals", 0.0),
    ("R3_ECG_Only_Flag0",      "all_tab",   0.0),
]

HEMO_PATTERNS = [
    r"(^|_)hr($|_)", r"heart_?rate", r"pulse($|_)",
    r"(^|_)sbp($|_)", r"(^|_)dbp($|_)", r"(^|_)mbp($|_)", r"(^|_)map($|_)",
    r"systolic", r"diastolic", r"blood_?pressure", r"(^|_)bp($|_)",
    r"shock_?index", r"(^|_)si($|_)", r"modified_?si", r"msi($|_)",
    r"pulse_?pressure", r"(^|_)pp($|_)", r"rpp($|_)",
    r"tachy", r"brady", r"hypotens", r"hypertens",
]

OTHER_VITAL_PATTERNS = [
    r"(^|_)rr($|_)", r"resp", r"resprate",
    r"spo2", r"o2sat", r"o2_?sat", r"oxygen", r"sat($|_)",
    r"temp($|_)", r"temperature",
    r"pain($|_)", r"acuity", r"(^|_)esi($|_)", r"triage",
    r"rox($|_)", r"spo2_?rr", r"o2_?rr", r"qsofa", r"news", r"mews",
]

GLUCOSE_PATTERNS = [
    r"gluc", r"blood_?sugar", r"(^|_)bg($|_)",
]

MISSING_SUFFIX_PATTERN = re.compile(r"(_nan|_missing|_isna|_isnull|_miss)$", re.IGNORECASE)
BINARY_INDICATOR_PATTERN = re.compile(r"(^|_)is_|(_flag|_ind)$", re.IGNORECASE)


# ==============================================================================
# 2. Metrics, Monotonicity, Paired Bootstrap (ROC-AUC & PR-AUC), BH-FDR
# ==============================================================================
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=False)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return np.nan
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = np.sum(mask)
        if cnt > 0:
            ece += (cnt / n) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def enforce_clinical_monotonicity(probs: np.ndarray, task_names: List[str]) -> np.ndarray:
    """
    Enforces clinical subset monotonicity matching `app_prehospital_cdss_v4_3.py`:
      - ICU: P(ICU_stay) >= P(ICU_24h)
      - Mortality timeline: P(365d) >= P(180d) >= P(90d) >= P(28d) >= P(7d) >= P(1d)
    """
    out = np.array(probs, dtype=np.float64, copy=True)
    name_to_idx = {n: i for i, n in enumerate(task_names)}

    if "deterioration_icu_24h" in name_to_idx and "deterioration_icu_stay" in name_to_idx:
        i24 = name_to_idx["deterioration_icu_24h"]
        ist = name_to_idx["deterioration_icu_stay"]
        out[:, ist] = np.maximum(out[:, ist], out[:, i24])

    mort_chain = [
        "deterioration_mortality_1d",
        "deterioration_mortality_7d",
        "deterioration_mortality_28d",
        "deterioration_mortality_90d",
        "deterioration_mortality_180d",
        "deterioration_mortality_365d",
    ]
    present = [name_to_idx[m] for m in mort_chain if m in name_to_idx]
    for k in range(1, len(present)):
        out[:, present[k]] = np.maximum(out[:, present[k]], out[:, present[k - 1]])

    return out


def safe_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    yt = y_true[valid].astype(np.int32)
    yp = np.clip(y_prob[valid].astype(np.float64), 1e-7, 1.0 - 1e-7)
    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return {
            "auc": np.nan, "pr_auc": np.nan, "brier": np.nan, "ece": np.nan,
            "mean_p": np.nan, "p90": np.nan, "p99": np.nan,
        }
    q90, q99 = np.percentile(yp, [90, 99])
    return {
        "auc": float(roc_auc_score(yt, yp)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
        "ece": compute_ece(yt, yp, n_bins=15),
        "mean_p": float(np.mean(yp)),
        "p90": float(q90),
        "p99": float(q99),
    }


def paired_bootstrap_diff(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    metric: str = "pr_auc",
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    valid = np.isfinite(y_true) & np.isfinite(p_a) & np.isfinite(p_b)
    yt = y_true[valid].astype(np.int32)
    pa = p_a[valid].astype(np.float64)
    pb = p_b[valid].astype(np.float64)
    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return np.nan, np.nan, np.nan, np.nan

    score_fn = average_precision_score if metric == "pr_auc" else roc_auc_score
    point_diff = float(score_fn(yt, pa) - score_fn(yt, pb))
    if n_boot <= 0:
        return point_diff, np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_boot, dtype=np.float64)
    valid_draws = 0
    attempts = 0
    max_attempts = n_boot * 5

    while valid_draws < n_boot and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        diffs[valid_draws] = score_fn(yb, pa[idx]) - score_fn(yb, pb[idx])
        valid_draws += 1

    diffs = diffs[:valid_draws]
    if len(diffs) < 20:
        return point_diff, np.nan, np.nan, np.nan

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_le = (np.sum(diffs <= 0.0) + 1.0) / (len(diffs) + 1.0)
    p_ge = (np.sum(diffs >= 0.0) + 1.0) / (len(diffs) + 1.0)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return point_diff, float(ci_lo), float(ci_hi), p_val


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid_idx = np.where(np.isfinite(p))[0]
    m = len(valid_idx)
    if m == 0:
        return q
    pv = p[valid_idx]
    order = np.argsort(pv)
    ranked_p = pv[order]
    adj = ranked_p * m / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    q_valid = np.empty(m, dtype=np.float64)
    q_valid[order] = adj
    q[valid_idx] = q_valid
    return q


# ==============================================================================
# 3. Masking Engine (Supports Flag=1.0 MNAR vs Flag=0.0 Pre-Hospital Neutral)
# ==============================================================================
def _matches_any(col: str, patterns: List[str]) -> bool:
    cl = col.lower()
    return any(re.search(pat, cl) is not None for pat in patterns)


def classify_column_mask_membership(
    col: str,
    group: str,
    mask_glucose_in_r2: bool = False,
) -> Dict[str, bool]:
    is_hemo = _matches_any(col, HEMO_PATTERNS)
    is_other_vital = _matches_any(col, OTHER_VITAL_PATTERNS)
    is_glucose = _matches_any(col, GLUCOSE_PATTERNS)

    if group.startswith("demo"):
        return {"none": False, "no_hemo": False, "no_vitals": False, "all_tab": True}

    mask_in_hemo = bool(is_hemo)
    mask_in_vitals = bool(is_hemo or is_other_vital or (mask_glucose_in_r2 and is_glucose))
    return {"none": False, "no_hemo": mask_in_hemo, "no_vitals": mask_in_vitals, "all_tab": True}


def apply_raw_dataframe_mask(
    df: pd.DataFrame,
    schema: Dict[str, Any],
    mask_mode: str,
    nan_flag_value: float = 1.0,
    mask_glucose_in_r2: bool = False,
) -> pd.DataFrame:
    """
    Applies masking in RAW DataFrame space BEFORE `extract_v3_trauma_matrices`:
      - Masked continuous raw values -> np.nan (imputed to fold median)
      - Masked missingness flags (*_nan / *_missing) -> `nan_flag_value` (1.0=MNAR, 0.0=Pre-hosp Neutral)
      - Masked categorical columns -> 0
    """
    if mask_mode == "none":
        return df

    masked_df = df.copy()
    groups = ["demo_cat_features", "demo_cont_features", "clin_cat_features", "clin_cont_features"]

    for group in groups:
        cols = schema.get(group, [])
        if not cols:
            continue
        is_cat = "cat" in group

        if group in masked_df.columns:
            mat = np.stack(masked_df[group].values).astype(np.int64 if is_cat else np.float64, copy=True)
            if mat.ndim == 1:
                mat = mat[:, None]
            for j, col in enumerate(cols):
                flags = classify_column_mask_membership(col, group, mask_glucose_in_r2=mask_glucose_in_r2)
                if not flags[mask_mode]:
                    continue
                if is_cat:
                    mat[:, j] = 0
                elif MISSING_SUFFIX_PATTERN.search(col):
                    mat[:, j] = float(nan_flag_value)
                elif BINARY_INDICATOR_PATTERN.search(col):
                    mat[:, j] = 0.0
                else:
                    mat[:, j] = np.nan
            masked_df[group] = list(mat)
        else:
            for col in cols:
                if col not in masked_df.columns:
                    continue
                flags = classify_column_mask_membership(col, group, mask_glucose_in_r2=mask_glucose_in_r2)
                if not flags[mask_mode]:
                    continue
                if is_cat:
                    masked_df[col] = 0
                elif MISSING_SUFFIX_PATTERN.search(col):
                    masked_df[col] = float(nan_flag_value)
                elif BINARY_INDICATOR_PATTERN.search(col):
                    masked_df[col] = 0.0
                else:
                    masked_df[col] = np.nan

    return masked_df


def enforce_post_extract_derived_mask(
    demo_cat: np.ndarray,
    demo_cont: np.ndarray,
    clin_cat: np.ndarray,
    clin_cont: np.ndarray,
    raw_k: int,
    derived_names: List[str],
    mask_mode: str,
    nan_flag_value: float = 1.0,
    mask_glucose_in_r2: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if mask_mode == "none":
        return demo_cat, demo_cont, clin_cat, clin_cont

    demo_cat = np.array(demo_cat, copy=True)
    demo_cont = np.array(demo_cont, dtype=np.float32, copy=True)
    clin_cat = np.array(clin_cat, copy=True)
    clin_cont = np.array(clin_cont, dtype=np.float32, copy=True)

    n_der = len(derived_names)
    if n_der > 0 and raw_k >= n_der:
        der_start = raw_k - n_der
        for j, d_name in enumerate(derived_names):
            flags = classify_column_mask_membership(
                d_name, "clin_cont_derived", mask_glucose_in_r2=mask_glucose_in_r2
            )
            if flags[mask_mode]:
                clin_cont[:, der_start + j] = np.nan

    if mask_mode == "all_tab":
        demo_cat[:] = 0
        demo_cont[:] = np.nan
        clin_cat[:] = 0
        if raw_k > 0:
            clin_cont[:, :raw_k] = np.nan
        if raw_k < clin_cont.shape[1]:
            clin_cont[:, raw_k:] = float(nan_flag_value)

    return demo_cat, demo_cont, clin_cat, clin_cont


# ==============================================================================
# 4. Auto-Discovery of v4.3 Train Script, Calibration Keys, Meta & Models
# ==============================================================================
def find_train_script(explicit_path: Optional[str], data_dir: str, model_dir: str) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    # Prioritize exact v4.3 filename `train_atten_film_1DAE_v4_3.py`
    script_names = [
        "train_atten_film_1DAE_v4_3.py",
        "train_atten_film_1DAE_v4_3_trauma.py",
    ]
    search_dirs = [
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__)),
        os.path.join(os.path.dirname(data_dir), "practice"),
        model_dir,
        data_dir,
        os.path.dirname(data_dir),
    ]
    for sname in script_names:
        for d in search_dirs:
            if not d:
                continue
            cand = os.path.join(d, sname)
            if os.path.isfile(cand):
                return cand
            for hit in glob.glob(os.path.join(d, "*", sname)):
                if os.path.isfile(hit):
                    return hit

    raise FileNotFoundError(
        "Could not locate `train_atten_film_1DAE_v4_3.py`. Pass `--train_script /path/to/train_atten_film_1DAE_v4_3.py`."
    )


def import_module_from_path(py_path: str, module_name: str = "v4_3_train_mod"):
    parent_dir = os.path.dirname(os.path.abspath(py_path))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    spec = importlib.util.spec_from_file_location(module_name, py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_schema(schema_path: str) -> Dict[str, Any]:
    with open(schema_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def _pick(keys, default=None):
        for k in keys:
            if k in raw:
                return raw[k]
        return default if default is not None else []

    schema = dict(raw)
    schema["demo_cat_features"] = list(_pick(["demo_cat_features", "demo_cat_cols", "demo_cat"], []))
    schema["demo_cont_features"] = list(_pick(["demo_cont_features", "demo_cont_cols", "demo_cont"], []))
    schema["clin_cat_features"] = list(_pick(["clin_cat_features", "clin_cat_cols", "clin_cat"], []))
    schema["clin_cont_features"] = list(_pick(["clin_cont_features", "clin_cont_cols", "clin_cont"], []))
    schema["cat_cardinalities"] = raw.get("cat_cardinalities", raw.get("cardinalities", {}))
    schema["task_names"] = list(_pick(["task_names", "target_cols", "targets"], CANONICAL_15_TASKS))
    return schema


def call_extract_matrices(
    train_mod: Any,
    df: pd.DataFrame,
    schema: Dict[str, Any],
    run_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    fn = getattr(train_mod, "extract_v3_trauma_matrices", None)
    if fn is None:
        fn = getattr(train_mod, "extract_v2_matrices", None)
    if fn is None:
        raise AttributeError("Neither `extract_v3_trauma_matrices` nor `extract_v2_matrices` found in train module.")

    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    cfg_pool: Dict[str, Any] = {}
    if isinstance(run_cfg, dict):
        cfg_pool.update(run_cfg)
        for sub in ("data_config", "feature_config", "args", "config", "hyperparams"):
            if isinstance(run_cfg.get(sub), dict):
                cfg_pool.update(run_cfg[sub])

    kw: Dict[str, Any] = {}
    for idx, p in enumerate(params):
        if idx == 0 or p in ("df", "dataframe"):
            kw[p] = df
        elif p in ("schema", "feature_schema"):
            kw[p] = schema
        elif p in cfg_pool:
            kw[p] = cfg_pool[p]

    out = fn(**kw)
    return {
        "demo_cat": np.asarray(out[0], dtype=np.int64),
        "demo_cont": np.asarray(out[1], dtype=np.float32),
        "clin_cat": np.asarray(out[2], dtype=np.int64),
        "clin_cont": np.asarray(out[3], dtype=np.float32),
        "Y": np.asarray(out[4], dtype=np.float32),
        "raw_k": int(out[5]) if len(out) > 5 and np.isscalar(out[5]) else np.asarray(out[3]).shape[1],
        "derived_names": list(out[6]) if len(out) > 6 and out[6] is not None else [],
        "kept_clin_cat_names": list(out[7]) if len(out) > 7 and out[7] is not None else list(schema["clin_cat_features"]),
        "extractor_name": fn.__name__,
    }


def detect_ecg_indices(df: pd.DataFrame, ecg_mmap: np.ndarray, explicit_col: Optional[str] = None) -> Tuple[np.ndarray, str]:
    n_total = ecg_mmap.shape[0]
    if explicit_col:
        vals = df[explicit_col].to_numpy(dtype=np.int64)
        return vals, explicit_col
    for col in ("npy_index", "ecg_index", "ecg_idx", "npy_idx", "memmap_idx", "signal_idx"):
        if col in df.columns:
            vals = df[col].to_numpy(dtype=np.int64)
            if vals.min() >= 0 and vals.max() < n_total:
                print(f"[INFO] Mapped ECG memmap rows via `{col}` (range {vals.min()}..{vals.max()}).")
                return vals, col
    raise ValueError(f"Could not find `npy_index` in test_df columns: {list(df.columns)}")


def load_fold_meta(model_dir: str, fold: int, ckpt: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    candidates = [
        os.path.join(model_dir, f"debiased_cross_attn_v4_3_fold{fold}_meta.npz"),
        os.path.join(model_dir, f"fold{fold}_meta.npz"),
    ] + sorted(glob.glob(os.path.join(model_dir, f"*fold{fold}*meta*.npz")))

    for path in candidates:
        if os.path.isfile(path):
            z = np.load(path, allow_pickle=True)
            for k in z.files:
                meta[k] = z[k]
            meta["_source_path"] = path
            break
    return meta


def _find_meta_array(meta: Dict[str, Any], names: List[str]) -> Optional[np.ndarray]:
    for name in names:
        for k, v in meta.items():
            if k.lower() == name.lower():
                return np.asarray(v, dtype=np.float32).reshape(-1)
    return None


def standardize_fold_matrices(
    mats: Dict[str, Any],
    meta: Dict[str, Any],
    demo_cards: List[int],
    clin_cards: List[int],
) -> Dict[str, np.ndarray]:
    demo_cat = np.array(mats["demo_cat"], dtype=np.int64, copy=True)
    demo_cont = np.array(mats["demo_cont"], dtype=np.float32, copy=True)
    clin_cat = np.array(mats["clin_cat"], dtype=np.int64, copy=True)
    clin_cont = np.array(mats["clin_cont"], dtype=np.float32, copy=True)

    raw_k = int(mats.get("raw_k", clin_cont.shape[1]))
    for rk_key in ("clin_cont_raw_k", "raw_k"):
        if rk_key in meta:
            raw_k = int(np.asarray(meta[rk_key]).reshape(-1)[0])
            break

    # 1) demo_cont
    if demo_cont.shape[1] > 0:
        d_med = _find_meta_array(meta, ["demo_cont_median", "demo_cont_medians", "demo_median"])
        d_mean = _find_meta_array(meta, ["demo_cont_mean", "demo_cont_means", "demo_mean"])
        d_std = _find_meta_array(meta, ["demo_cont_std", "demo_cont_stds", "demo_std"])
        k_d = min(len(d_mean) if d_mean is not None else demo_cont.shape[1], demo_cont.shape[1])
        sub = demo_cont[:, :k_d]
        if d_med is not None and len(d_med) >= k_d:
            nan_m = ~np.isfinite(sub)
            if nan_m.any():
                sub[nan_m] = np.take(d_med[:k_d], np.where(nan_m)[1])
        else:
            sub = np.nan_to_num(sub, nan=0.0)
        if d_mean is not None and d_std is not None and len(d_std) >= k_d:
            safe_std = np.where(d_std[:k_d] > 1e-6, d_std[:k_d], 1.0)
            sub = (sub - d_mean[:k_d]) / safe_std
        demo_cont[:, :k_d] = np.clip(np.nan_to_num(sub, nan=0.0), -10.0, 10.0)

    # 2) clin_cont[:raw_k] standardized, clin_cont[raw_k:] binary flags untouched
    if clin_cont.shape[1] > 0:
        c_med = _find_meta_array(meta, ["clin_cont_median", "clin_cont_medians", "clin_median"])
        c_mean = _find_meta_array(meta, ["clin_cont_mean", "clin_cont_means", "clin_mean"])
        c_std = _find_meta_array(meta, ["clin_cont_std", "clin_cont_stds", "clin_std"])
        k_c = min(raw_k, len(c_mean) if c_mean is not None else raw_k, clin_cont.shape[1])
        if k_c > 0:
            sub = clin_cont[:, :k_c]
            if c_med is not None and len(c_med) >= k_c:
                nan_m = ~np.isfinite(sub)
                if nan_m.any():
                    sub[nan_m] = np.take(c_med[:k_c], np.where(nan_m)[1])
            else:
                sub = np.nan_to_num(sub, nan=0.0)
            if c_mean is not None and c_std is not None and len(c_std) >= k_c:
                safe_std = np.where(c_std[:k_c] > 1e-6, c_std[:k_c], 1.0)
                sub = (sub - c_mean[:k_c]) / safe_std
            clin_cont[:, :k_c] = np.clip(np.nan_to_num(sub, nan=0.0), -10.0, 10.0)
        if k_c < clin_cont.shape[1]:
            clin_cont[:, k_c:] = np.nan_to_num(clin_cont[:, k_c:], nan=0.0)

    # 3) clamp categorical indices
    for j in range(demo_cat.shape[1]):
        demo_cat[:, j] = np.maximum(demo_cat[:, j], 0)
        if j < len(demo_cards) and demo_cards[j] > 0:
            demo_cat[:, j] = np.minimum(demo_cat[:, j], demo_cards[j] - 1)
    for j in range(clin_cat.shape[1]):
        clin_cat[:, j] = np.maximum(clin_cat[:, j], 0)
        if j < len(clin_cards) and clin_cards[j] > 0:
            clin_cat[:, j] = np.minimum(clin_cat[:, j], clin_cards[j] - 1)

    return {"demo_cat": demo_cat, "demo_cont": demo_cont, "clin_cat": clin_cat, "clin_cont": clin_cont}


def infer_cat_cardinalities_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Tuple[List[int], List[int]]:
    def _sort_key(k: str):
        nums = [int(x) for x in re.findall(r"\d+", k)]
        return (nums if nums else [0], k)
    demo_cards, clin_cards = [], []
    for k in sorted([k for k in state_dict if "demo" in k.lower() and "emb" in k.lower() and k.endswith(".weight")], key=_sort_key):
        if state_dict[k].ndim == 2:
            demo_cards.append(int(state_dict[k].shape[0]))
    for k in sorted([k for k in state_dict if "clin" in k.lower() and "emb" in k.lower() and k.endswith(".weight")], key=_sort_key):
        if state_dict[k].ndim == 2:
            clin_cards.append(int(state_dict[k].shape[0]))
    return demo_cards, clin_cards


def build_and_load_fold_model(
    model_cls: Any,
    ckpt_path: str,
    base_mats: Dict[str, Any],
    run_cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any], List[int], List[int]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    else:
        raise ValueError(f"Unexpected checkpoint type: {type(ckpt)}")
    state_dict = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    demo_cards, clin_cards = infer_cat_cardinalities_from_state_dict(state_dict)

    sig = inspect.signature(model_cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self"}
    pool: Dict[str, Any] = {}
    if isinstance(run_cfg, dict):
        pool.update(run_cfg)
        for sub_k in ("model_kwargs", "model_config", "arch", "hyperparams"):
            if isinstance(run_cfg.get(sub_k), dict):
                pool.update(run_cfg[sub_k])
    if isinstance(ckpt, dict):
        for sub_k in ("model_kwargs", "model_config", "config", "hparams"):
            if isinstance(ckpt.get(sub_k), dict):
                pool.update(ckpt[sub_k])

    structural = {
        "num_demo_cat": demo_cards if demo_cards else base_mats["demo_cat"].shape[1],
        "num_demo_cont": base_mats["demo_cont"].shape[1],
        "num_clin_cat": clin_cards if clin_cards else base_mats["clin_cat"].shape[1],
        "num_clin_cont": base_mats["clin_cont"].shape[1],
        "num_clin_cont_raw": int(base_mats["raw_k"]),
        "clin_cont_raw_k": int(base_mats["raw_k"]),
        "demo_cat_dims": demo_cards,
        "clin_cat_dims": clin_cards,
        "demo_cat_cardinalities": demo_cards,
        "clin_cat_cardinalities": clin_cards,
        "num_tasks": base_mats["Y"].shape[1],
        "n_tasks": base_mats["Y"].shape[1],
        "cat_emb_init_std": pool.get("cat_emb_init_std", 0.20),
    }

    kwargs = {}
    for p_name in valid_params:
        if p_name in pool:
            kwargs[p_name] = pool[p_name]
        elif p_name in structural:
            p_obj = sig.parameters[p_name]
            val = structural[p_name]
            if isinstance(val, list) and (p_obj.annotation is int or isinstance(p_obj.default, int)):
                val = len(val)
            kwargs[p_name] = val

    model = model_cls(**kwargs)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model, ckpt, demo_cards, clin_cards


def load_v43_calibration(
    model_dir: str,
    explicit_calib_path: Optional[str],
    n_folds: int,
    n_tasks: int,
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """
    Locates v4.3 deployment calibration .npz and loads `final_temps` & `final_biases`
    (with automatic fallback to per-fold or alias key names).
    Returns: (temps, biases, cal_mode, source_path)
      - temps shape: (n_folds, n_tasks) if per_fold, else (1, n_tasks)
      - biases shape: same
      - cal_mode: 'per_fold_params' | 'shared_per_fold_apply' | 'none'
    """
    candidates = []
    if explicit_calib_path:
        candidates.append(explicit_calib_path)
    candidates += [
        os.path.join(model_dir, "deployment_calibration_and_preds_v4_3_round3.npz"),
        os.path.join(model_dir, "deployment_calibration_and_preds_v4_3.npz"),
    ]
    candidates += sorted(glob.glob(os.path.join(model_dir, "*deployment_calibration*.npz")))
    candidates += sorted(glob.glob(os.path.join(model_dir, "*calib*.npz")))

    calib_path = None
    for p in candidates:
        if p and os.path.isfile(p):
            calib_path = p
            break

    if calib_path is None:
        raise FileNotFoundError(
            f"No deployment calibration .npz found in {model_dir}. "
            f"Pass `--calib_npz /path/to/deployment_calibration_and_preds_v4_3*.npz`."
        )

    z = np.load(calib_path, allow_pickle=True)
    print(f"[CALIB] Found {os.path.basename(calib_path)} | keys = {list(z.files)}")

    # Search exact v4.3 keys FIRST (`final_temps` / `final_biases`), then fold-wise / aliases
    temp_keys = ["fold_temps", "oof_temps", "final_temps", "cal_temps", "temps", "temperatures", "T"]
    bias_keys = ["fold_biases", "oof_biases", "final_biases", "cal_biases", "biases", "b"]

    temps, t_key_used = None, None
    for tk in temp_keys:
        if tk in z.files:
            arr = np.asarray(z[tk], dtype=np.float64)
            if arr.shape == (n_folds, n_tasks) or arr.reshape(-1).shape == (n_tasks,):
                temps, t_key_used = arr, tk
                break

    biases, b_key_used = None, None
    for bk in bias_keys:
        if bk in z.files:
            arr = np.asarray(z[bk], dtype=np.float64)
            if arr.shape == (n_folds, n_tasks) or arr.reshape(-1).shape == (n_tasks,):
                biases, b_key_used = arr, bk
                break

    if temps is None:
        raise KeyError(
            f"Could not find temperature array matching shape ({n_tasks},) or ({n_folds}, {n_tasks}) "
            f"in {calib_path}. Available keys & shapes: "
            + ", ".join(f"{k}:{np.asarray(z[k]).shape}" for k in z.files)
        )

    if biases is None:
        biases = np.zeros_like(temps, dtype=np.float64)
        b_key_used = "<zeros>"

    # Print parameter diagnostics
    print(f"[CALIB] Loaded temps `{t_key_used}` {temps.shape} (min={temps.min():.3f}, max={temps.max():.3f})")
    print(f"[CALIB] Loaded biases `{b_key_used}` {biases.shape} (min={biases.min():.3f}, max={biases.max():.3f})")

    if temps.shape == (n_folds, n_tasks):
        if biases.shape != (n_folds, n_tasks):
            biases = np.broadcast_to(biases.reshape(1, n_tasks), (n_folds, n_tasks)).copy()
        return temps, biases, "per_fold_params", calib_path

    # Shared (15,) parameters applied per fold BEFORE probability averaging (matching app_prehospital_cdss_v4_3.py)
    return temps.reshape(1, n_tasks), biases.reshape(1, n_tasks), "shared_per_fold_apply", calib_path


def apply_logit_calibration(logits: np.ndarray, temp: np.ndarray, bias: np.ndarray) -> np.ndarray:
    safe_t = np.where(np.abs(temp) > 1e-6, temp, 1.0)
    z = np.clip(logits / safe_t + bias, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


# ==============================================================================
# 5. Forward Pass Engine
# ==============================================================================
def call_model_forward(model, b_ecg, b_demo_cat, b_demo_cont, b_clin_cat, b_clin_cont) -> torch.Tensor:
    sig = inspect.signature(model.forward)
    mapping = {
        "ecg_raw": b_ecg, "ecg": b_ecg, "x_ecg": b_ecg,
        "x_demo_cat": b_demo_cat, "demo_cat": b_demo_cat,
        "x_demo_cont": b_demo_cont, "demo_cont": b_demo_cont,
        "x_clin_cat": b_clin_cat, "clin_cat": b_clin_cat,
        "x_clin_cont": b_clin_cont, "clin_cont": b_clin_cont,
        "grl_lambda": 0.0, "debias_scale": 1.0,
    }
    kw = {p: mapping[p] for p in sig.parameters if p in mapping}
    out = model(**kw)
    if isinstance(out, dict):
        return out.get("logits", out.get("task_logits", next(iter(out.values()))))
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _try_build_native_dataset(train_mod, base_df, ecg_npy_path, std_mats, y_true):
    ds_cls = getattr(train_mod, "MultimodalPrehospitalDatasetV41", None)
    if ds_cls is None:
        return None
    sig = inspect.signature(ds_cls.__init__)
    params = [p for p in sig.parameters if p != "self"]
    mapping = {
        "df": base_df, "dataframe": base_df,
        "ecg_npy_path": ecg_npy_path, "ecg_path": ecg_npy_path, "npy_path": ecg_npy_path,
        "demo_cat": std_mats["demo_cat"], "x_demo_cat": std_mats["demo_cat"],
        "demo_cont": std_mats["demo_cont"], "x_demo_cont": std_mats["demo_cont"],
        "clin_cat": std_mats["clin_cat"], "x_clin_cat": std_mats["clin_cat"],
        "clin_cont": std_mats["clin_cont"], "x_clin_cont": std_mats["clin_cont"],
        "labels": y_true, "y": y_true, "targets": y_true,
        "is_train": False, "augment": False, "training": False,
    }
    kw = {}
    for p in params:
        if p in mapping:
            kw[p] = mapping[p]
        elif sig.parameters[p].default is inspect.Parameter.empty:
            return None
    try:
        return ds_cls(**kw)
    except Exception:
        return None


@torch.no_grad()
def predict_single_fold(
    model: torch.nn.Module,
    train_mod: Any,
    base_df: pd.DataFrame,
    ecg_npy_path: str,
    ecg_mmap: np.ndarray,
    ecg_indices: np.ndarray,
    std_mats: Dict[str, np.ndarray],
    y_true: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    ds = _try_build_native_dataset(train_mod, base_df, ecg_npy_path, std_mats, y_true)
    if ds is not None:
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        chunks = []
        for batch in loader:
            if isinstance(batch, dict):
                b_ecg = batch.get("ecg", batch.get("ecg_raw")).to(device)
                b_demo_cat = batch.get("demo_cat", batch.get("x_demo_cat", torch.zeros((len(b_ecg), 0), dtype=torch.long))).to(device)
                b_demo_cont = batch.get("demo_cont", batch.get("x_demo_cont")).to(device)
                b_clin_cat = batch.get("clin_cat", batch.get("x_clin_cat")).to(device)
                b_clin_cont = batch.get("clin_cont", batch.get("x_clin_cont")).to(device)
            elif len(batch) >= 6:
                b_ecg, b_demo_cat, b_demo_cont, b_clin_cat, b_clin_cont = [b.to(device) for b in batch[:5]]
            elif len(batch) == 5:
                b_ecg = batch[0].to(device)
                b_demo_cat = torch.zeros((len(b_ecg), 0), dtype=torch.long, device=device)
                b_demo_cont, b_clin_cat, b_clin_cont = batch[1].to(device), batch[2].to(device), batch[3].to(device)
            else:
                raise RuntimeError(f"Unexpected batch format from native Dataset (len={len(batch)})")
            lg = call_model_forward(model, b_ecg, b_demo_cat, b_demo_cont, b_clin_cat, b_clin_cont)
            chunks.append(lg.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    # Memmap fallback
    n = len(ecg_indices)
    t_dc = torch.from_numpy(std_mats["demo_cat"])
    t_dco = torch.from_numpy(std_mats["demo_cont"])
    t_cc = torch.from_numpy(std_mats["clin_cat"])
    t_cco = torch.from_numpy(std_mats["clin_cont"])
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        ecg_np = np.array(ecg_mmap[ecg_indices[start:end]], dtype=np.float32, copy=True)
        if ecg_np.ndim == 3 and ecg_np.shape[1] != 12 and ecg_np.shape[2] == 12:
            ecg_np = np.transpose(ecg_np, (0, 2, 1))
        ecg_np = np.nan_to_num(ecg_np, nan=0.0, posinf=0.0, neginf=0.0)
        lg = call_model_forward(
            model, torch.from_numpy(ecg_np).to(device),
            t_dc[start:end].to(device), t_dco[start:end].to(device),
            t_cc[start:end].to(device), t_cco[start:end].to(device),
        )
        chunks.append(lg.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


# ==============================================================================
# 6. Summary Builder & Deployment Verdict
# ==============================================================================
def build_comparison_table(
    y_true: np.ndarray,
    probs_by_regime: Dict[str, np.ndarray],
    task_names: List[str],
    out_dir: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    rows = []
    for i, t_name in enumerate(task_names):
        yt = y_true[:, i]
        valid = np.isfinite(yt)
        n_eval = int(valid.sum())
        n_pos = int(np.nansum(yt[valid]))
        prev = float(n_pos / n_eval) if n_eval > 0 else np.nan

        rec: Dict[str, Any] = {
            "task_id": f"Task_{i + 1:02d}",
            "task_name": t_name,
            "n_eval": n_eval,
            "n_pos": n_pos,
            "prevalence": prev,
        }

        for r_name, _, _ in REGIME_SPECS:
            m = safe_metrics(yt, probs_by_regime[r_name][:, i])
            rec[f"{r_name}_auc"] = m["auc"]
            rec[f"{r_name}_pr"] = m["pr_auc"]
            rec[f"{r_name}_brier"] = m["brier"]
            rec[f"{r_name}_ece"] = m["ece"]
            rec[f"{r_name}_mean_p"] = m["mean_p"]
            rec[f"{r_name}_p90"] = m["p90"]
            rec[f"{r_name}_p99"] = m["p99"]

        # Probability inflation ratios relative to R0_Full and true prevalence
        r0_mp = rec["R0_Full_mean_p"]
        rec["R0_cal_ratio_vs_prev"] = (r0_mp / prev) if (prev and prev > 0) else np.nan
        rec["R2_Flag1_inflation_vs_R0"] = (rec["R2_No_All_Vitals_Flag1_mean_p"] / r0_mp) if (r0_mp and r0_mp > 0) else np.nan
        rec["R2_Flag0_inflation_vs_R0"] = (rec["R2_No_All_Vitals_Flag0_mean_p"] / r0_mp) if (r0_mp and r0_mp > 0) else np.nan

        # Paired Bootstrap: R2_Flag0 minus R2_Flag1 (PR-AUC and ROC-AUC)
        d_pr, pr_lo, pr_hi, pr_p = paired_bootstrap_diff(
            yt,
            probs_by_regime["R2_No_All_Vitals_Flag0"][:, i],
            probs_by_regime["R2_No_All_Vitals_Flag1"][:, i],
            metric="pr_auc", n_boot=n_boot, seed=seed + i,
        )
        d_auc, auc_lo, auc_hi, auc_p = paired_bootstrap_diff(
            yt,
            probs_by_regime["R2_No_All_Vitals_Flag0"][:, i],
            probs_by_regime["R2_No_All_Vitals_Flag1"][:, i],
            metric="roc_auc", n_boot=n_boot, seed=seed + 100 + i,
        )
        rec["delta_R2_Flag0_vs_Flag1_pr"] = d_pr
        rec["delta_R2_Flag0_vs_Flag1_pr_ci_lo"] = pr_lo
        rec["delta_R2_Flag0_vs_Flag1_pr_ci_hi"] = pr_hi
        rec["delta_R2_Flag0_vs_Flag1_pr_p"] = pr_p

        rec["delta_R2_Flag0_vs_Flag1_auc"] = d_auc
        rec["delta_R2_Flag0_vs_Flag1_auc_ci_lo"] = auc_lo
        rec["delta_R2_Flag0_vs_Flag1_auc_ci_hi"] = auc_hi
        rec["delta_R2_Flag0_vs_Flag1_auc_p"] = auc_p

        rec["delta_R2_Flag0_vs_Flag1_brier"] = rec["R2_No_All_Vitals_Flag0_brier"] - rec["R2_No_All_Vitals_Flag1_brier"]
        rec["delta_R2_Flag0_vs_Flag1_ece"] = rec["R2_No_All_Vitals_Flag0_ece"] - rec["R2_No_All_Vitals_Flag1_ece"]

        # Also record R1_Flag0 vs R1_Flag1 PR-AUC & Brier delta
        rec["delta_R1_Flag0_vs_Flag1_pr"] = rec["R1_No_Hemo_Flag0_pr"] - rec["R1_No_Hemo_Flag1_pr"]
        rec["delta_R1_Flag0_vs_Flag1_brier"] = rec["R1_No_Hemo_Flag0_brier"] - rec["R1_No_Hemo_Flag1_brier"]

        rows.append(rec)

    df = pd.DataFrame(rows)
    df["delta_R2_Flag0_vs_Flag1_pr_fdr_q"] = benjamini_hochberg(df["delta_R2_Flag0_vs_Flag1_pr_p"].to_numpy())
    df["delta_R2_Flag0_vs_Flag1_auc_fdr_q"] = benjamini_hochberg(df["delta_R2_Flag0_vs_Flag1_auc_p"].to_numpy())

    # Append MACRO_MEAN row
    macro = {"task_id": "MACRO", "task_name": "MACRO_MEAN_15_TASKS"}
    for col in df.columns:
        if col in ("task_id", "task_name"):
            continue
        if col in ("n_eval", "n_pos"):
            macro[col] = int(df[col].mean())
        elif col.endswith("_p") or col.endswith("_fdr_q"):
            macro[col] = np.nan
        else:
            macro[col] = float(df[col].mean(skipna=True))
    df = pd.concat([df, pd.DataFrame([macro])], ignore_index=True)

    out_csv = os.path.join(out_dir, "v4_3_flag0_calib_comparison.csv")
    df.to_csv(out_csv, index=False, float_format="%.6f")
    print(f"\n[SAVED] Flag0 + Calib Comparison CSV : {out_csv}")
    return df


# ==============================================================================
# 7. CLI Entrypoint
# ==============================================================================
def select_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(
        description="v4.3 Flag=0 Pre-Hospital Neutral Mode & Calibration Audit"
    )
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model_dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train_script", type=str, default=None)
    parser.add_argument("--calib_npz", type=str, default=None)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--no_monotonicity", action="store_true",
                        help="Skip clinical monotonicity projection after calibration")
    parser.add_argument("--mask_glucose_in_r2", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = select_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    print("=======================================================================")
    print(f" v4.3 Flag=0 Neutral Mode & Calibration Check | Device: {device}")
    print("=======================================================================")

    # 1) Schema & run config
    schema_path = os.path.join(args.data_dir, DEFAULT_SCHEMA_FILE)
    if not os.path.isfile(schema_path):
        schema_path = os.path.join(args.model_dir, DEFAULT_SCHEMA_FILE)
    schema = load_schema(schema_path)

    run_cfg = {}
    run_cfg_path = os.path.join(args.model_dir, DEFAULT_RUN_CONFIG_FILE)
    if os.path.isfile(run_cfg_path):
        with open(run_cfg_path, "r", encoding="utf-8") as f:
            run_cfg = json.load(f)

    # 2) Import v4.3 model & extractor
    train_script_path = find_train_script(args.train_script, args.data_dir, args.model_dir)
    print(f"[INFO] Train module : {train_script_path}")
    train_mod = import_module_from_path(train_script_path)
    model_cls = getattr(train_mod, "DebiasedPrehospitalCrossAttnNetV43")

    # 3) Load test_df & mimic_ecg.npy
    test_df = pd.read_pickle(os.path.join(args.data_dir, DEFAULT_TEST_DF_FILE))
    if args.dry_run:
        test_df = test_df.iloc[:256].copy()
        args.n_boot = min(args.n_boot, 50)
        print("[DRY-RUN] Subsampled test_df to 256 rows, n_boot=50.")

    ecg_npy_path = os.path.join(args.data_dir, DEFAULT_ECG_NPY_FILE)
    ecg_mmap = np.load(ecg_npy_path, mmap_mode="r")
    ecg_indices, _ = detect_ecg_indices(test_df, ecg_mmap)

    # 4) Extract raw matrices for all 6 regimes
    raw_mats_by_regime: Dict[str, Dict[str, Any]] = {}
    for r_name, m_mode, flag_val in REGIME_SPECS:
        mdf = apply_raw_dataframe_mask(
            test_df, schema, mask_mode=m_mode, nan_flag_value=flag_val,
            mask_glucose_in_r2=args.mask_glucose_in_r2,
        )
        ex = call_extract_matrices(train_mod, mdf, schema, run_cfg)
        dc, dco, cc, cco = enforce_post_extract_derived_mask(
            ex["demo_cat"], ex["demo_cont"], ex["clin_cat"], ex["clin_cont"],
            raw_k=ex["raw_k"], derived_names=ex["derived_names"],
            mask_mode=m_mode, nan_flag_value=flag_val,
            mask_glucose_in_r2=args.mask_glucose_in_r2,
        )
        ex.update({"demo_cat": dc, "demo_cont": dco, "clin_cat": cc, "clin_cont": cco})
        raw_mats_by_regime[r_name] = ex

    base_mats = raw_mats_by_regime["R0_Full"]
    y_true = base_mats["Y"]
    n_samples, n_tasks = y_true.shape

    mod_tasks = getattr(train_mod, "TASK_NAMES", None)
    if mod_tasks is not None and len(mod_tasks) == n_tasks:
        task_names = list(mod_tasks)
    else:
        task_names = CANONICAL_15_TASKS[:n_tasks]

    # Audit: verify Flag1 vs Flag0 differ ONLY in the *_nan binary flags (raw_k:)
    rk = base_mats["raw_k"]
    print("\n--- Flag=1 vs Flag=0 Matrix Verification ---")
    for r_name, _, _ in REGIME_SPECS:
        c = raw_mats_by_regime[r_name]["clin_cont"]
        raw_nan_pct = float(np.isnan(c[:, :rk]).mean() * 100.0) if rk > 0 else 0.0
        flag_mean = float(np.nanmean(c[:, rk:])) if rk < c.shape[1] else 0.0
        print(f"  {r_name:<24s} | clin_cont[:raw_k] NaN={raw_nan_pct:5.1f}% | clin_cont[raw_k:] mean={flag_mean:.4f}")
    assert np.array_equal(
        np.nan_to_num(raw_mats_by_regime["R2_No_All_Vitals_Flag1"]["clin_cont"][:, :rk], nan=-999.0),
        np.nan_to_num(raw_mats_by_regime["R2_No_All_Vitals_Flag0"]["clin_cont"][:, :rk], nan=-999.0),
    ), "R2_Flag1 and R2_Flag0 must have identical continuous values before flags!"
    print("--------------------------------------------\n")

    # 5) Load exact v4.3 calibration parameters (`final_temps`, `final_biases`)
    cal_temps, cal_biases, cal_mode, calib_path = load_v43_calibration(
        args.model_dir, args.calib_npz, n_folds=len(args.folds), n_tasks=n_tasks
    )

    # 6) Run 5-fold inference (no shuffled ECGs -> very fast)
    ens_probs_accum = {r_name: np.zeros((n_samples, n_tasks), dtype=np.float64) for r_name, _, _ in REGIME_SPECS}
    ens_logits_accum = {r_name: np.zeros((n_samples, n_tasks), dtype=np.float64) for r_name, _, _ in REGIME_SPECS}

    for f_i, fold in enumerate(args.folds):
        ckpt_path = os.path.join(args.model_dir, f"debiased_cross_attn_v4_3_fold{fold}.pth")
        print(f"[Fold {fold}/{len(args.folds)}] Running 6 regimes ...")
        model, ckpt, demo_cards, clin_cards = build_and_load_fold_model(
            model_cls, ckpt_path, base_mats, run_cfg, device
        )
        meta = load_fold_meta(args.model_dir, fold, ckpt)

        t_fold = cal_temps[f_i] if cal_mode == "per_fold_params" else cal_temps[0]
        b_fold = cal_biases[f_i] if cal_mode == "per_fold_params" else cal_biases[0]

        for r_name, _, _ in REGIME_SPECS:
            t_r = time.time()
            std_mats = standardize_fold_matrices(raw_mats_by_regime[r_name], meta, demo_cards, clin_cards)
            logits = predict_single_fold(
                model, train_mod, test_df, ecg_npy_path, ecg_mmap, ecg_indices,
                std_mats, y_true, device=device, batch_size=args.batch_size,
            )
            # Match app_prehospital_cdss_v4_3.py: calibrate each fold's logits -> probability -> average across folds
            p_cal = apply_logit_calibration(logits, t_fold, b_fold)
            ens_probs_accum[r_name] += p_cal / len(args.folds)
            ens_logits_accum[r_name] += logits / len(args.folds)
            print(f"    - {r_name:<24s} ({time.time() - t_r:.1f}s)")

        del model, ckpt
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # Apply clinical monotonicity constraints (unless --no_monotonicity)
    probs_by_regime = {}
    for r_name, _, _ in REGIME_SPECS:
        p = ens_probs_accum[r_name]
        if not args.no_monotonicity:
            p = enforce_clinical_monotonicity(p, task_names)
        probs_by_regime[r_name] = p

    # Save calibrated probabilities & raw mean logits
    out_npz = os.path.join(args.out_dir, "v4_3_flag0_calib_probs.npz")
    np.savez_compressed(
        out_npz,
        y_true=y_true,
        task_names=np.array(task_names),
        cal_temps=cal_temps,
        cal_biases=cal_biases,
        calib_source=np.array(os.path.basename(calib_path)),
        **{f"prob_{k}": v.astype(np.float32) for k, v in probs_by_regime.items()},
        **{f"mean_logit_{k}": v.astype(np.float32) for k, v in ens_logits_accum.items()},
    )
    print(f"\n[SAVED] Calibrated Probs NPZ : {out_npz}")

    # 7) Build comparison CSV & print focused deployment verdict
    df = build_comparison_table(
        y_true=y_true, probs_by_regime=probs_by_regime, task_names=task_names,
        out_dir=args.out_dir, n_boot=args.n_boot, seed=args.seed,
    )

    disp_cols = [
        "task_id", "prevalence", "R0_Full_mean_p",
        "R0_Full_pr", "R2_No_All_Vitals_Flag1_pr", "R2_No_All_Vitals_Flag0_pr",
        "delta_R2_Flag0_vs_Flag1_pr", "delta_R2_Flag0_vs_Flag1_pr_fdr_q",
        "R2_Flag1_inflation_vs_R0", "R2_Flag0_inflation_vs_R0",
        "R0_Full_ece", "R2_No_All_Vitals_Flag1_ece", "R2_No_All_Vitals_Flag0_ece",
    ]
    print("\n============= v4.3 CALIBRATED FLAG=1 vs FLAG=0 COMPARISON =============")
    print(df[disp_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=======================================================================")

    # Focused spotlight on T06 Cardiac Arrest, T04 Inotropes, T05 Mech. Ventilation, and MACRO
    print("\n[DEPLOYMENT VERDICT SPOTLIGHT]")
    for tid in ["Task_06", "Task_04", "Task_05", "Task_03", "MACRO"]:
        row = df.loc[df["task_id"] == tid].iloc[0]
        print(
            f"  {tid:<7s} ({row['task_name']:<36s}) | "
            f"PR-AUC: R0={row['R0_Full_pr']:.4f}, Flag1={row['R2_No_All_Vitals_Flag1_pr']:.4f} -> "
            f"Flag0={row['R2_No_All_Vitals_Flag0_pr']:.4f} (Delta={row['delta_R2_Flag0_vs_Flag1_pr']:+.4f}) | "
            f"Inflation vs R0: Flag1={row['R2_Flag1_inflation_vs_R0']:.2f}x -> Flag0={row['R2_Flag0_inflation_vs_R0']:.2f}x | "
            f"ECE: R0={row['R0_Full_ece']:.4f}, Flag1={row['R2_No_All_Vitals_Flag1_ece']:.4f} -> Flag0={row['R2_No_All_Vitals_Flag0_ece']:.4f}"
        )
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
