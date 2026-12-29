#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v4.3 5-Fold Multimodal Pre-Hospital ECG CDSS — Missing-Vitals Modality Stress Test
==================================================================================
Evaluates the genuine compensatory capability of the 12-lead ECG branch when
hemodynamic / triage vital signs are absent at inference time, WITHOUT retraining.

Aligned directly to `train_atten_film_1DAE_v4_3_trauma.py`:
  - Reads packed list columns (`demo_cat_features`, `demo_cont_features`,
    `clin_cat_features`, `clin_cont_features`, `label`) & `npy_index` from
    `test_df_v3_trauma.pkl`.
  - Applies zero-leakage masking BEFORE `extract_v3_trauma_matrices` so derived
    physiological features (Shock Index, PP, MAP, SpO2/RR) and ESI/Trauma filters
    match training 100%, then double-verifies masked derived columns post-extraction.
  - Preserves `clin_cont_raw_k` boundary during fold-wise standardization from
    `*_meta.npz` so binary flags (`clin_is_trauma`, `*_nan`) are NEVER Z-scored.
  - Uses `MultimodalPrehospitalDatasetV41` (if available) for bit-exact ECG loading.

Regimes evaluated (all on the same Hold-out Test Set, 5-Fold Ensemble):
  R0_Full               : Original 12-lead ECG + Full Tabular
  R1_No_Hemo            : Original 12-lead ECG + Hemodynamics masked (HR, SBP, DBP + derived SI/PP/MAP + flags)
  R1s_No_Hemo_ShufECG   : Shuffled ECG (K seeds) + Hemodynamics masked (control for R1)
  R2_No_All_Vitals      : Original 12-lead ECG + All Vitals & Acuity/ESI masked (keeps Age, Sex, Trauma, Glucose)
  R3_ECG_Only           : Original 12-lead ECG + ALL Tabular features masked (demo + clin)
  R4_TabOnly_ShufECG    : Shuffled ECG (K seeds) + Full Tabular (control for R0)
  R5_No_Vitals_ShufECG  : Shuffled ECG (K seeds) + All Vitals & Acuity/ESI masked (control for R2)

Key Paired Bootstrap Contrasts (1,000 resamples, two-sided p + BH-FDR q):
  - delta_ecg_full       = AUC(R0_Full)          - AUC(R4_TabOnly_ShufECG)
  - delta_ecg_hemo_comp  = AUC(R1_No_Hemo)       - AUC(R1s_No_Hemo_ShufECG)
  - delta_ecg_vital_comp = AUC(R2_No_All_Vitals) - AUC(R5_No_Vitals_ShufECG)

Outputs saved automatically to --out_dir (default:
  <ECG_DATA_DIR>/saved_models_dual_debiased_v4_3/stress_test/):
  1. v4_3_modality_stress_test_summary.csv     (15 tasks + MACRO_MEAN wide table)
  2. v4_3_modality_stress_test_long.csv        (tidy task x regime metrics)
  3. v4_3_modality_stress_test_mask_audit.csv  (exact column-by-column masking audit)
  4. v4_3_modality_stress_test_probs.npz       (cached ensemble probabilities & y_true)

Usage:
  # 1) Quick 256-sample dry run & masking audit (recommended first)
  python run_modality_stress_test_v4_3.py --dry_run

  # 2) Full 5-fold Hold-out Test Set evaluation
  caffeinate -i python run_modality_stress_test_v4_3.py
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
DEFAULT_CALIB_FILE = "deployment_calibration_and_preds_v4_3_round3.npz"
DEFAULT_RUN_CONFIG_FILE = "v4_3_run_config.json"

CANONICAL_15_TASKS = [
    "deterioration_severe_hypoxemia",
    "deterioration_ecmo",
    "deterioration_vasopressors",
    "deterioration_inotropes",
    "deterioration_mechanical_ventilation",
    "deterioration_cardiac_arrest",
    "deterioration_icu_24h",
    "deterioration_icu_stay",
    "deterioration_mortality_1d",
    "deterioration_mortality_7d",
    "deterioration_mortality_28d",
    "deterioration_mortality_90d",
    "deterioration_mortality_180d",
    "deterioration_mortality_365d",
    "deterioration_mortality_stay",
]

REGIME_SPECS = [
    # (regime_name, tab_mask_mode, shuffle_ecg)
    ("R0_Full",              "none",       False),
    ("R1_No_Hemo",           "no_hemo",    False),
    ("R1s_No_Hemo_ShufECG",  "no_hemo",    True),
    ("R2_No_All_Vitals",     "no_vitals",  False),
    ("R3_ECG_Only",          "all_tab",    False),
    ("R4_TabOnly_ShufECG",   "none",       True),
    ("R5_No_Vitals_ShufECG", "no_vitals",  True),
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
# 2. Utility Functions: Metrics, ECE, Paired Bootstrap, BH-FDR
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
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def safe_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    yt = y_true[valid].astype(np.int32)
    yp = np.clip(y_prob[valid].astype(np.float64), 1e-7, 1.0 - 1e-7)
    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return {"auc": np.nan, "pr_auc": np.nan, "brier": np.nan, "ece": np.nan}
    return {
        "auc": float(roc_auc_score(yt, yp)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
        "ece": compute_ece(yt, yp, n_bins=15),
    }


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    valid = np.isfinite(y_true) & np.isfinite(p_a) & np.isfinite(p_b)
    yt = y_true[valid].astype(np.int32)
    pa = p_a[valid].astype(np.float64)
    pb = p_b[valid].astype(np.float64)

    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return np.nan, np.nan, np.nan, np.nan

    point_diff = float(roc_auc_score(yt, pa) - roc_auc_score(yt, pb))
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
        diffs[valid_draws] = roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])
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
# 3. Feature Classification & Zero-Leakage Masking (Packed & Flat DataFrames)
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
        return {
            "none": False,
            "no_hemo": False,
            "no_vitals": False,
            "all_tab": True,
        }

    mask_in_hemo = bool(is_hemo)
    mask_in_vitals = bool(is_hemo or is_other_vital or (mask_glucose_in_r2 and is_glucose))
    return {
        "none": False,
        "no_hemo": mask_in_hemo,
        "no_vitals": mask_in_vitals,
        "all_tab": True,
    }


def build_mask_audit_table(
    schema: Dict[str, Any],
    derived_names: Optional[List[str]] = None,
    mask_glucose_in_r2: bool = False,
) -> pd.DataFrame:
    rows = []
    for group in ["demo_cat_features", "demo_cont_features", "clin_cat_features", "clin_cont_features"]:
        for col in schema.get(group, []):
            flags = classify_column_mask_membership(col, group, mask_glucose_in_r2=mask_glucose_in_r2)
            rows.append({
                "feature_group": group,
                "column": col,
                "is_missing_flag": bool(MISSING_SUFFIX_PATTERN.search(col)),
                "mask_in_R0_Full": flags["none"],
                "mask_in_R1_No_Hemo": flags["no_hemo"],
                "mask_in_R2_No_All_Vitals": flags["no_vitals"],
                "mask_in_R3_ECG_Only": flags["all_tab"],
            })
    if derived_names:
        for col in derived_names:
            flags = classify_column_mask_membership(col, "clin_cont_derived", mask_glucose_in_r2=mask_glucose_in_r2)
            rows.append({
                "feature_group": "clin_cont_derived",
                "column": col,
                "is_missing_flag": False,
                "mask_in_R0_Full": flags["none"],
                "mask_in_R1_No_Hemo": flags["no_hemo"],
                "mask_in_R2_No_All_Vitals": flags["no_vitals"],
                "mask_in_R3_ECG_Only": flags["all_tab"],
            })
    return pd.DataFrame(rows)


def apply_raw_dataframe_mask(
    df: pd.DataFrame,
    schema: Dict[str, Any],
    mask_mode: str,
    mask_glucose_in_r2: bool = False,
) -> pd.DataFrame:
    """
    Applies zero-leakage masking in RAW DataFrame space BEFORE `extract_v3_trauma_matrices`.
    Automatically handles BOTH:
      (A) Packed list columns (v3_trauma format: `df['clin_cont_features']` is a Series of lists), AND
      (B) Flat column format (`df['vitals_heartrate_first']` is a top-level column).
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

        # Case A: Packed list column exists directly in DataFrame (standard test_df_v3_trauma.pkl)
        if group in masked_df.columns:
            mat = np.stack(masked_df[group].values).astype(np.int64 if is_cat else np.float64, copy=True)
            if mat.ndim == 1:
                mat = mat[:, None]
            if mat.shape[1] != len(cols):
                raise ValueError(
                    f"Packed column `{group}` has width {mat.shape[1]}, expected {len(cols)} from schema."
                )

            for j, col in enumerate(cols):
                flags = classify_column_mask_membership(col, group, mask_glucose_in_r2=mask_glucose_in_r2)
                if not flags[mask_mode]:
                    continue
                if is_cat:
                    mat[:, j] = 0
                elif MISSING_SUFFIX_PATTERN.search(col):
                    mat[:, j] = 1.0
                elif BINARY_INDICATOR_PATTERN.search(col):
                    # Binary clinical flags (e.g., clin_is_trauma in R3_ECG_Only) -> neutral 0.0
                    mat[:, j] = 0.0
                else:
                    mat[:, j] = np.nan

            # Repack back into list-per-row Series matching original test_df schema
            masked_df[group] = list(mat)

        # Case B: Flat top-level columns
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
                    masked_df[col] = 1.0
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
    mask_glucose_in_r2: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Safety net after `extract_v3_trauma_matrices`:
    Guarantees that any derived vital columns (Shock Index, PP, MAP, SpO2/RR) are strictly
    NaN under R1/R2 even if `append_derived_prehospital_vitals` internally applied a fallback,
    and guarantees R3_ECG_Only zeroes/NaNs every single tabular slot.
    """
    if mask_mode == "none":
        return demo_cat, demo_cont, clin_cat, clin_cont

    demo_cat = np.array(demo_cat, copy=True)
    demo_cont = np.array(demo_cont, dtype=np.float32, copy=True)
    clin_cat = np.array(clin_cat, copy=True)
    clin_cont = np.array(clin_cont, dtype=np.float32, copy=True)

    # Derived features sit at the tail of the continuous block [raw_k - n_der : raw_k]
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

    return demo_cat, demo_cont, clin_cat, clin_cont


# ==============================================================================
# 4. Dynamic Import & Auto-Discovery of v4.3 Train Script, Schema, Meta & Calib
# ==============================================================================
def find_train_script(explicit_path: Optional[str], data_dir: str, model_dir: str) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    script_names = ("train_atten_film_1DAE_v4_3.py", "train_atten_film_1DAE_v4_3_trauma.py")
    search_dirs = [
        os.path.dirname(os.path.abspath(__file__)),
        os.getcwd(),
        model_dir,
        data_dir,
        os.path.dirname(data_dir),
        os.path.join(os.path.dirname(data_dir), "scripts"),
    ]
    for script_name in script_names:
        for d in search_dirs:
            if not d:
                continue
            candidate = os.path.join(d, script_name)
            if os.path.isfile(candidate):
                return candidate
            for hit in glob.glob(os.path.join(d, "*", script_name)):
                if os.path.isfile(hit):
                    return hit

    raise FileNotFoundError(
        "Could not locate `train_atten_film_1DAE_v4_3.py`. Please pass its exact path via `--train_script /path/to/train_atten_film_1DAE_v4_3.py`."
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
    """
    Calls `train_mod.extract_v3_trauma_matrices` (or `extract_v2_matrices`) dynamically,
    honoring boolean flags stored in `v4_3_run_config.json` (e.g., drop_esi, use_trauma,
    drop_missing_flags). Falls back cleanly to direct packed-list unpacking if absent.
    """
    fn = getattr(train_mod, "extract_v3_trauma_matrices", None)
    if fn is None:
        fn = getattr(train_mod, "extract_v2_matrices", None)

    if fn is not None:
        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        kw: Dict[str, Any] = {}

        # Gather config values from run_cfg (top-level or nested)
        cfg_pool: Dict[str, Any] = {}
        if isinstance(run_cfg, dict):
            cfg_pool.update(run_cfg)
            for sub in ("data_config", "feature_config", "args", "config", "hyperparams"):
                if isinstance(run_cfg.get(sub), dict):
                    cfg_pool.update(run_cfg[sub])

        for idx, p in enumerate(params):
            if idx == 0 or p in ("df", "dataframe"):
                kw[p] = df
            elif p in ("schema", "feature_schema"):
                kw[p] = schema
            elif p in cfg_pool:
                kw[p] = cfg_pool[p]
            # Otherwise let function's own v4.3 default stand!

        out = fn(**kw)
        if not isinstance(out, (tuple, list)):
            raise ValueError(f"Unexpected return type from {fn.__name__}: {type(out)}")

        # Canonical v4.3 return:
        # (demo_cat, demo_cont, clin_cat, clin_cont, Y, raw_k, derived_names, kept_clin_cat_names)
        res = {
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
        return res

    # Fallback: direct packed-list extraction
    def _unpack(group: str, is_cat: bool) -> np.ndarray:
        if group in df.columns:
            arr = np.stack(df[group].values)
            if arr.ndim == 1:
                arr = arr[:, None]
            return arr.astype(np.int64 if is_cat else np.float32)
        cols = schema.get(group, [])
        if not cols:
            return np.zeros((len(df), 0), dtype=np.int64 if is_cat else np.float32)
        return df[cols].to_numpy(dtype=np.int64 if is_cat else np.float32)

    if "label" in df.columns:
        Y = np.stack(df["label"].values).astype(np.float32)
    elif "labels" in df.columns:
        Y = np.stack(df["labels"].values).astype(np.float32)
    else:
        t_cols = [c for c in CANONICAL_15_TASKS if c in df.columns]
        if not t_cols:
            raise ValueError("Could not find `label` column or `deterioration_*` target columns in test_df.")
        Y = df[t_cols].to_numpy(dtype=np.float32)

    clin_cont = _unpack("clin_cont_features", is_cat=False)
    raw_k = sum(
        1 for c in schema["clin_cont_features"]
        if not MISSING_SUFFIX_PATTERN.search(c) and not BINARY_INDICATOR_PATTERN.search(c)
    )
    return {
        "demo_cat": _unpack("demo_cat_features", is_cat=True),
        "demo_cont": _unpack("demo_cont_features", is_cat=False),
        "clin_cat": _unpack("clin_cat_features", is_cat=True),
        "clin_cont": clin_cont,
        "Y": Y,
        "raw_k": raw_k,
        "derived_names": [],
        "kept_clin_cat_names": list(schema["clin_cat_features"]),
        "extractor_name": "fallback_unpacker",
    }


def detect_ecg_indices(
    df: pd.DataFrame,
    ecg_mmap: np.ndarray,
    explicit_col: Optional[str] = None,
    allow_df_index: bool = False,
) -> np.ndarray:
    """
    Locates the exact row-index mapping into `mimic_ecg.npy` (`npy_index` in v4.3).
    Refuses to silently fall back to DataFrame index `0..N-1` unless `--allow_df_index` is set.
    """
    n_total_ecg = ecg_mmap.shape[0]
    if explicit_col:
        if explicit_col not in df.columns:
            raise KeyError(f"--ecg_idx_col `{explicit_col}` not in test_df columns: {list(df.columns)}")
        vals = df[explicit_col].to_numpy(dtype=np.int64)
        print(f"[INFO] Mapped ECG memmap rows via `{explicit_col}` (range {vals.min()}..{vals.max()}).")
        return vals

    candidate_cols = [
        "npy_index", "ecg_index", "ecg_idx", "npy_idx",
        "memmap_idx", "signal_idx", "waveform_idx", "file_idx", "row_idx",
    ]
    for col in candidate_cols:
        if col in df.columns:
            vals = df[col].to_numpy(dtype=np.int64)
            if vals.min() >= 0 and vals.max() < n_total_ecg:
                print(f"[INFO] Mapped ECG memmap rows via column `{col}` (range {vals.min()}..{vals.max()}).")
                return vals

    if allow_df_index and np.issubdtype(df.index.dtype, np.integer):
        vals = df.index.to_numpy(dtype=np.int64)
        if vals.min() >= 0 and vals.max() < n_total_ecg:
            print(f"[WARN] Mapped ECG memmap rows via DataFrame index (range {vals.min()}..{vals.max()}).")
            return vals

    raise ValueError(
        f"Could not find `npy_index` (or any ECG index column) in test_df!\n"
        f"Available columns: {list(df.columns)}\n"
        f"Pass `--ecg_idx_col <col_name>` (or `--allow_df_index` only if df.index truly indexes mimic_ecg.npy)."
    )


def load_fold_meta(model_dir: str, fold: int, ckpt: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    candidates = [
        os.path.join(model_dir, f"debiased_cross_attn_v4_3_fold{fold}_meta.npz"),
        os.path.join(model_dir, f"fold{fold}_meta.npz"),
        os.path.join(model_dir, f"meta_fold{fold}.npz"),
        os.path.join(model_dir, f"scaler_fold{fold}.npz"),
    ]
    candidates += sorted(glob.glob(os.path.join(model_dir, f"*fold{fold}*meta*.npz")))
    candidates += sorted(glob.glob(os.path.join(model_dir, f"*fold_{fold}*meta*.npz")))

    for path in candidates:
        if os.path.isfile(path):
            z = np.load(path, allow_pickle=True)
            for k in z.files:
                meta[k] = z[k]
            meta["_source_path"] = path
            print(f"    [META] Loaded {os.path.basename(path)} | keys={list(z.files)}")
            break

    if isinstance(ckpt, dict):
        for k in list(ckpt.keys()):
            if any(tok in k.lower() for tok in ["median", "mean", "std", "scaler", "raw_k", "cardinal"]):
                meta.setdefault(k, ckpt[k])

    return meta


def _find_meta_array(meta: Dict[str, Any], names: List[str]) -> Optional[np.ndarray]:
    for name in names:
        for k, v in meta.items():
            if k.lower() == name.lower():
                arr = np.asarray(v, dtype=np.float32).reshape(-1)
                return arr
    return None


def standardize_fold_matrices(
    mats: Dict[str, np.ndarray],
    meta: Dict[str, Any],
    demo_cards: List[int],
    clin_cards: List[int],
) -> Dict[str, np.ndarray]:
    """
    Replicates v4.3 fold-wise standardization from `_meta.npz`:
      - `demo_cont`: impute NaN with `demo_cont_median`, then Z-score with `demo_cont_mean/std`.
      - `clin_cont[:, :raw_k]`: impute NaN with `clin_cont_median`, then Z-score with `clin_cont_mean/std`.
      - `clin_cont[:, raw_k:]` (binary flags like `clin_is_trauma` & `*_nan`): ONLY `nan_to_num(0.0)`, NO Z-score!
      - `demo_cat` / `clin_cat`: clamp cleanly to valid embedding range `[0, card - 1]`.
    """
    demo_cat = np.array(mats["demo_cat"], dtype=np.int64, copy=True)
    demo_cont = np.array(mats["demo_cont"], dtype=np.float32, copy=True)
    clin_cat = np.array(mats["clin_cat"], dtype=np.int64, copy=True)
    clin_cont = np.array(mats["clin_cont"], dtype=np.float32, copy=True)

    # Determine exact raw_k from meta.npz (takes priority) or extracted raw_k
    raw_k = int(mats.get("raw_k", clin_cont.shape[1]))
    for rk_key in ("clin_cont_raw_k", "raw_k"):
        if rk_key in meta:
            raw_k = int(np.asarray(meta[rk_key]).reshape(-1)[0])
            break

    # 1) Standardize demo_cont
    if demo_cont.shape[1] > 0:
        d_med = _find_meta_array(meta, ["demo_cont_median", "demo_cont_medians", "demo_median", "demo_medians"])
        d_mean = _find_meta_array(meta, ["demo_cont_mean", "demo_cont_means", "demo_mean", "demo_means"])
        d_std = _find_meta_array(meta, ["demo_cont_std", "demo_cont_stds", "demo_std", "demo_stds"])

        k_d = len(d_mean) if d_mean is not None else demo_cont.shape[1]
        k_d = min(k_d, demo_cont.shape[1])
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
        if k_d < demo_cont.shape[1]:
            demo_cont[:, k_d:] = np.nan_to_num(demo_cont[:, k_d:], nan=0.0)

    # 2) Standardize clin_cont[:, :raw_k] ONLY; keep clin_cont[:, raw_k:] as binary flags
    if clin_cont.shape[1] > 0:
        c_med = _find_meta_array(meta, ["clin_cont_median", "clin_cont_medians", "clin_median", "clin_medians"])
        c_mean = _find_meta_array(meta, ["clin_cont_mean", "clin_cont_means", "clin_mean", "clin_means"])
        c_std = _find_meta_array(meta, ["clin_cont_std", "clin_cont_stds", "clin_std", "clin_stds"])

        k_c = raw_k
        if c_mean is not None:
            k_c = min(k_c, len(c_mean), clin_cont.shape[1])
        else:
            k_c = min(k_c, clin_cont.shape[1])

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

    # 3) Clamp categorical indices safely
    for j in range(demo_cat.shape[1]):
        demo_cat[:, j] = np.maximum(demo_cat[:, j], 0)
        if j < len(demo_cards) and demo_cards[j] > 0:
            demo_cat[:, j] = np.minimum(demo_cat[:, j], demo_cards[j] - 1)
    for j in range(clin_cat.shape[1]):
        clin_cat[:, j] = np.maximum(clin_cat[:, j], 0)
        if j < len(clin_cards) and clin_cards[j] > 0:
            clin_cat[:, j] = np.minimum(clin_cat[:, j], clin_cards[j] - 1)

    return {
        "demo_cat": demo_cat,
        "demo_cont": demo_cont,
        "clin_cat": clin_cat,
        "clin_cont": clin_cont,
    }


def infer_cat_cardinalities_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
) -> Tuple[List[int], List[int]]:
    def _sort_key(k: str):
        nums = [int(x) for x in re.findall(r"\d+", k)]
        return (nums if nums else [0], k)

    demo_cards, clin_cards = [], []
    demo_keys = sorted(
        [k for k in state_dict.keys() if "demo" in k.lower() and "emb" in k.lower() and k.endswith(".weight")],
        key=_sort_key,
    )
    clin_keys = sorted(
        [k for k in state_dict.keys() if "clin" in k.lower() and "emb" in k.lower() and k.endswith(".weight")],
        key=_sort_key,
    )
    for k in demo_keys:
        if state_dict[k].ndim == 2:
            demo_cards.append(int(state_dict[k].shape[0]))
    for k in clin_keys:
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
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        raise ValueError(f"Unexpected checkpoint object type: {type(ckpt)}")

    clean_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    state_dict = clean_sd

    demo_cards, clin_cards = infer_cat_cardinalities_from_state_dict(state_dict)

    sig = inspect.signature(model_cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self"}

    n_demo_cat = base_mats["demo_cat"].shape[1]
    n_demo_cont = base_mats["demo_cont"].shape[1]
    n_clin_cat = base_mats["clin_cat"].shape[1]
    n_clin_cont = base_mats["clin_cont"].shape[1]
    n_clin_cont_raw = int(base_mats["raw_k"])
    n_tasks = base_mats["Y"].shape[1]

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
        "num_demo_cat": demo_cards if demo_cards else n_demo_cat,
        "num_demo_cont": n_demo_cont,
        "num_clin_cat": clin_cards if clin_cards else n_clin_cat,
        "num_clin_cont": n_clin_cont,
        "num_clin_cont_raw": n_clin_cont_raw,
        "clin_cont_raw_k": n_clin_cont_raw,
        "demo_cat_dims": demo_cards,
        "clin_cat_dims": clin_cards,
        "demo_cat_cardinalities": demo_cards,
        "clin_cat_cardinalities": clin_cards,
        "num_tasks": n_tasks,
        "n_tasks": n_tasks,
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
    missing_k, unexpected_k = model.load_state_dict(state_dict, strict=False)
    if missing_k:
        print(f"    [WARN] {os.path.basename(ckpt_path)} missing keys ({len(missing_k)}): {missing_k[:5]}")
    if unexpected_k:
        print(f"    [WARN] {os.path.basename(ckpt_path)} unexpected keys ({len(unexpected_k)}): {unexpected_k[:5]}")
    model.to(device)
    model.eval()
    return model, ckpt, demo_cards, clin_cards


def call_model_forward(
    model: torch.nn.Module,
    b_ecg: torch.Tensor,
    b_demo_cat: torch.Tensor,
    b_demo_cont: torch.Tensor,
    b_clin_cat: torch.Tensor,
    b_clin_cont: torch.Tensor,
) -> torch.Tensor:
    sig = inspect.signature(model.forward)
    params = list(sig.parameters.keys())
    mapping = {
        "ecg_raw": b_ecg,
        "ecg": b_ecg,
        "x_ecg": b_ecg,
        "x_demo_cat": b_demo_cat,
        "demo_cat": b_demo_cat,
        "x_demo_cont": b_demo_cont,
        "demo_cont": b_demo_cont,
        "x_clin_cat": b_clin_cat,
        "clin_cat": b_clin_cat,
        "x_clin_cont": b_clin_cont,
        "clin_cont": b_clin_cont,
        "grl_lambda": 0.0,
        "debias_scale": 1.0,
    }
    kw = {p: mapping[p] for p in params if p in mapping}
    out = model(**kw)
    if isinstance(out, dict):
        return out.get("logits", out.get("task_logits", next(iter(out.values()))))
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def load_calibration_params(
    calib_path: str,
    n_folds: int,
    n_tasks: int,
    use_calib: bool = True,
) -> Tuple[np.ndarray, np.ndarray, str]:
    if not use_calib or not os.path.isfile(calib_path):
        return np.ones((n_folds, n_tasks), dtype=np.float32), np.zeros((n_folds, n_tasks), dtype=np.float32), "none"

    z = np.load(calib_path, allow_pickle=True)
    temps = z["cal_temps"] if "cal_temps" in z.files else None
    biases = z["cal_biases"] if "cal_biases" in z.files else None
    if temps is None:
        return np.ones((n_folds, n_tasks), dtype=np.float32), np.zeros((n_folds, n_tasks), dtype=np.float32), "none"

    temps = np.asarray(temps, dtype=np.float32)
    biases = np.asarray(biases, dtype=np.float32) if biases is not None else np.zeros_like(temps)

    if temps.shape == (n_folds, n_tasks):
        print(f"[INFO] Loaded per-fold calibrator from {os.path.basename(calib_path)} {temps.shape}.")
        return temps, biases, "per_fold"
    if temps.reshape(-1).shape == (n_tasks,):
        print(f"[INFO] Loaded ensemble-level calibrator from {os.path.basename(calib_path)} ({n_tasks},).")
        return temps.reshape(1, n_tasks), biases.reshape(1, n_tasks), "ensemble"

    print(f"[WARN] Unexpected calibrator shape {temps.shape}; falling back to uncalibrated sigmoid.")
    return np.ones((n_folds, n_tasks), dtype=np.float32), np.zeros((n_folds, n_tasks), dtype=np.float32), "none"


def apply_calibration(logits: np.ndarray, temp: np.ndarray, bias: np.ndarray) -> np.ndarray:
    safe_t = np.where(np.abs(temp) > 1e-6, temp, 1.0)
    z = np.clip(logits / safe_t + bias, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


# ==============================================================================
# 5. Core Inference Engine (Uses Native Dataset if Available for Exact ECG Prep)
# ==============================================================================
def _try_build_native_dataset(
    train_mod: Any,
    base_df: pd.DataFrame,
    ecg_npy_path: str,
    std_mats: Dict[str, np.ndarray],
    y_true: np.ndarray,
    ecg_idx_col: str,
    ecg_perm: Optional[np.ndarray],
):
    """
    Attempts to instantiate `train_mod.MultimodalPrehospitalDatasetV41` so ECG loading,
    filtering, transpose, and preprocessing are 100% bit-exact with training.
    Returns dataset object or None if signature cannot be auto-bound.
    """
    ds_cls = getattr(train_mod, "MultimodalPrehospitalDatasetV41", None)
    if ds_cls is None:
        return None

    df_use = base_df
    if ecg_perm is not None:
        df_use = base_df.copy()
        df_use[ecg_idx_col] = base_df[ecg_idx_col].to_numpy()[ecg_perm]

    sig = inspect.signature(ds_cls.__init__)
    params = [p for p in sig.parameters.keys() if p != "self"]
    mapping = {
        "df": df_use,
        "dataframe": df_use,
        "ecg_npy_path": ecg_npy_path,
        "ecg_path": ecg_npy_path,
        "npy_path": ecg_npy_path,
        "demo_cat": std_mats["demo_cat"],
        "x_demo_cat": std_mats["demo_cat"],
        "demo_cont": std_mats["demo_cont"],
        "x_demo_cont": std_mats["demo_cont"],
        "clin_cat": std_mats["clin_cat"],
        "x_clin_cat": std_mats["clin_cat"],
        "clin_cont": std_mats["clin_cont"],
        "x_clin_cont": std_mats["clin_cont"],
        "labels": y_true,
        "y": y_true,
        "targets": y_true,
        "is_train": False,
        "augment": False,
        "training": False,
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
def predict_single_fold_regime(
    model: torch.nn.Module,
    train_mod: Any,
    base_df: pd.DataFrame,
    ecg_npy_path: str,
    ecg_mmap: np.ndarray,
    ecg_indices: np.ndarray,
    ecg_idx_col: Optional[str],
    std_mats: Dict[str, np.ndarray],
    y_true: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    ecg_perm: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Runs batched inference for one fold and returns raw logits (N, 15)."""
    # Path 1: Native Dataset (guarantees 100% identical ECG preprocessing)
    if ecg_idx_col is not None:
        ds = _try_build_native_dataset(
            train_mod, base_df, ecg_npy_path, std_mats, y_true, ecg_idx_col, ecg_perm
        )
        if ds is not None:
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            logits_chunks = []
            for batch in loader:
                if isinstance(batch, dict):
                    b_ecg = batch.get("ecg", batch.get("ecg_raw")).to(device)
                    b_demo_cat = batch.get("demo_cat", batch.get("x_demo_cat", torch.zeros((len(b_ecg), 0), dtype=torch.long))).to(device)
                    b_demo_cont = batch.get("demo_cont", batch.get("x_demo_cont")).to(device)
                    b_clin_cat = batch.get("clin_cat", batch.get("x_clin_cat")).to(device)
                    b_clin_cont = batch.get("clin_cont", batch.get("x_clin_cont")).to(device)
                elif isinstance(batch, (tuple, list)):
                    # Common Dataset tuple returns:
                    # (ecg, demo_cat, demo_cont, clin_cat, clin_cont, y) or (ecg, demo_cont, clin_cat, clin_cont, y)
                    if len(batch) >= 6:
                        b_ecg, b_demo_cat, b_demo_cont, b_clin_cat, b_clin_cont = (
                            batch[0].to(device), batch[1].to(device), batch[2].to(device),
                            batch[3].to(device), batch[4].to(device),
                        )
                    elif len(batch) == 5:
                        b_ecg = batch[0].to(device)
                        b_demo_cat = torch.zeros((len(b_ecg), 0), dtype=torch.long, device=device)
                        b_demo_cont, b_clin_cat, b_clin_cont = (
                            batch[1].to(device), batch[2].to(device), batch[3].to(device),
                        )
                    else:
                        raise RuntimeError(f"Unexpected native Dataset batch length: {len(batch)}")
                else:
                    raise RuntimeError(f"Unexpected native Dataset batch type: {type(batch)}")

                logits = call_model_forward(model, b_ecg, b_demo_cat, b_demo_cont, b_clin_cat, b_clin_cont)
                logits_chunks.append(logits.detach().cpu().numpy().astype(np.float32))
            return np.concatenate(logits_chunks, axis=0)

    # Path 2: Direct memmap batching fallback (with channel-first transpose & NaN clean)
    n = len(ecg_indices)
    idx_use = ecg_indices[ecg_perm] if ecg_perm is not None else ecg_indices
    t_demo_cat = torch.from_numpy(std_mats["demo_cat"])
    t_demo_cont = torch.from_numpy(std_mats["demo_cont"])
    t_clin_cat = torch.from_numpy(std_mats["clin_cat"])
    t_clin_cont = torch.from_numpy(std_mats["clin_cont"])

    logits_chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_idx = idx_use[start:end]
        ecg_np = np.array(ecg_mmap[b_idx], dtype=np.float32, copy=True)
        if ecg_np.ndim == 3 and ecg_np.shape[1] != 12 and ecg_np.shape[2] == 12:
            ecg_np = np.transpose(ecg_np, (0, 2, 1))
        ecg_np = np.nan_to_num(ecg_np, nan=0.0, posinf=0.0, neginf=0.0)

        b_ecg = torch.from_numpy(ecg_np).to(device)
        b_demo_cat = t_demo_cat[start:end].to(device)
        b_demo_cont = t_demo_cont[start:end].to(device)
        b_clin_cat = t_clin_cat[start:end].to(device)
        b_clin_cont = t_clin_cont[start:end].to(device)

        logits = call_model_forward(model, b_ecg, b_demo_cat, b_demo_cont, b_clin_cat, b_clin_cont)
        logits_chunks.append(logits.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(logits_chunks, axis=0)


# ==============================================================================
# 6. Summary Statistics & CSV Export
# ==============================================================================
def summarize_and_export(
    y_true: np.ndarray,
    probs_by_regime: Dict[str, np.ndarray],
    task_names: List[str],
    out_dir: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)
    wide_rows = []
    long_rows = []

    for t_idx, t_name in enumerate(task_names):
        yt = y_true[:, t_idx]
        valid = np.isfinite(yt)
        n_eval = int(valid.sum())
        n_pos = int(np.nansum(yt[valid]))
        prev = float(n_pos / n_eval) if n_eval > 0 else np.nan

        rec: Dict[str, Any] = {
            "task_id": f"Task_{t_idx + 1:02d}",
            "task_name": t_name,
            "n_eval": n_eval,
            "n_pos": n_pos,
            "prevalence": prev,
        }

        for r_name, _, _ in REGIME_SPECS:
            yp = probs_by_regime[r_name][:, t_idx]
            m = safe_metrics(yt, yp)
            rec[f"{r_name}_auc"] = m["auc"]
            rec[f"{r_name}_pr"] = m["pr_auc"]
            rec[f"{r_name}_brier"] = m["brier"]
            rec[f"{r_name}_ece"] = m["ece"]

            long_rows.append({
                "task_id": rec["task_id"],
                "task_name": t_name,
                "regime": r_name,
                "n_eval": n_eval,
                "n_pos": n_pos,
                "roc_auc": m["auc"],
                "pr_auc": m["pr_auc"],
                "brier": m["brier"],
                "ece": m["ece"],
            })

        contrasts = [
            ("delta_ecg_full",       "R0_Full",          "R4_TabOnly_ShufECG"),
            ("delta_ecg_hemo_comp",  "R1_No_Hemo",       "R1s_No_Hemo_ShufECG"),
            ("delta_ecg_vital_comp", "R2_No_All_Vitals", "R5_No_Vitals_ShufECG"),
        ]
        for c_key, r_a, r_b in contrasts:
            diff, lo, hi, pval = paired_bootstrap_auc_diff(
                yt,
                probs_by_regime[r_a][:, t_idx],
                probs_by_regime[r_b][:, t_idx],
                n_boot=n_boot,
                seed=seed + t_idx,
            )
            rec[c_key] = diff
            rec[f"{c_key}_ci_lo"] = lo
            rec[f"{c_key}_ci_hi"] = hi
            rec[f"{c_key}_p"] = pval

        rec["drop_no_hemo"] = rec["R1_No_Hemo_auc"] - rec["R0_Full_auc"]
        rec["drop_no_vitals"] = rec["R2_No_All_Vitals_auc"] - rec["R0_Full_auc"]
        rec["drop_ecg_only"] = rec["R3_ECG_Only_auc"] - rec["R0_Full_auc"]
        rec["brier_drift_no_vitals"] = rec["R2_No_All_Vitals_brier"] - rec["R0_Full_brier"]

        wide_rows.append(rec)

    summary_df = pd.DataFrame(wide_rows)
    for c_key in ("delta_ecg_full", "delta_ecg_hemo_comp", "delta_ecg_vital_comp"):
        summary_df[f"{c_key}_fdr_q"] = benjamini_hochberg(summary_df[f"{c_key}_p"].to_numpy())

    macro = {"task_id": "MACRO", "task_name": "MACRO_MEAN_15_TASKS"}
    for col in summary_df.columns:
        if col in ("task_id", "task_name"):
            continue
        if col in ("n_eval", "n_pos"):
            macro[col] = int(summary_df[col].mean())
        elif col.endswith("_p") or col.endswith("_fdr_q"):
            macro[col] = np.nan
        else:
            macro[col] = float(summary_df[col].mean(skipna=True))
    summary_df = pd.concat([summary_df, pd.DataFrame([macro])], ignore_index=True)

    long_df = pd.DataFrame(long_rows)
    summary_csv = os.path.join(out_dir, "v4_3_modality_stress_test_summary.csv")
    long_csv = os.path.join(out_dir, "v4_3_modality_stress_test_long.csv")
    summary_df.to_csv(summary_csv, index=False, float_format="%.6f")
    long_df.to_csv(long_csv, index=False, float_format="%.6f")

    print(f"\n[SAVED] Summary CSV : {summary_csv}")
    print(f"[SAVED] Long CSV    : {long_csv}")
    return summary_df, long_df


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
        description="v4.3 5-Fold Multimodal Pre-Hospital ECG Modality Stress Test"
    )
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model_dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train_script", type=str, default=None,
                        help="Path to train_atten_film_1DAE_v4_3_trauma.py")
    parser.add_argument("--ecg_idx_col", type=str, default=None,
                        help="Optional explicit column name mapping test_df to mimic_ecg.npy (default: auto-detect npy_index)")
    parser.add_argument("--allow_df_index", action="store_true",
                        help="Allow falling back to DataFrame index if npy_index column is absent")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_shuffle_seeds", type=int, default=5)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--mask_glucose_in_r2", action="store_true",
                        help="Also mask initial glucose in R2/R5")
    parser.add_argument("--no_calib", action="store_true",
                        help="Disable deployment temperature/bias calibration")
    parser.add_argument("--dry_run", action="store_true",
                        help="Quick end-to-end audit on first 256 test samples")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    t0 = time.time()
    device = select_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print("==================================================================")
    print(f" v4.3 Modality Stress Test | Device: {device} | Folds: {args.folds}")
    print("==================================================================")

    # 1) Load schema & run_config
    schema_path = os.path.join(args.data_dir, DEFAULT_SCHEMA_FILE)
    if not os.path.isfile(schema_path):
        schema_path = os.path.join(args.model_dir, DEFAULT_SCHEMA_FILE)
    schema = load_schema(schema_path)
    print(f"[INFO] Loaded schema from     : {schema_path}")

    run_cfg: Dict[str, Any] = {}
    run_cfg_path = os.path.join(args.model_dir, DEFAULT_RUN_CONFIG_FILE)
    if os.path.isfile(run_cfg_path):
        with open(run_cfg_path, "r", encoding="utf-8") as f:
            run_cfg = json.load(f)
        print(f"[INFO] Loaded run config from : {run_cfg_path}")

    # 2) Import v4.3 training module FIRST so we reuse its exact matrix extractor & Dataset
    train_script_path = find_train_script(args.train_script, args.data_dir, args.model_dir)
    print(f"[INFO] Importing v4.3 module  : {train_script_path}")
    train_mod = import_module_from_path(train_script_path)
    if not hasattr(train_mod, "DebiasedPrehospitalCrossAttnNetV43"):
        raise AttributeError(f"`DebiasedPrehospitalCrossAttnNetV43` not found in {train_script_path}.")
    model_cls = getattr(train_mod, "DebiasedPrehospitalCrossAttnNetV43")

    # 3) Load test DataFrame & ECG memmap
    test_df_path = os.path.join(args.data_dir, DEFAULT_TEST_DF_FILE)
    test_df = pd.read_pickle(test_df_path)
    print(f"[INFO] Loaded test_df         : {test_df_path} | shape={test_df.shape}")
    print(f"[INFO] test_df columns        : {list(test_df.columns)}")

    if args.dry_run:
        test_df = test_df.iloc[:256].copy()
        args.n_boot = min(args.n_boot, 50)
        args.n_shuffle_seeds = min(args.n_shuffle_seeds, 2)
        print("[DRY-RUN] Subsampled test_df to 256 rows, n_boot=50, n_shuffle_seeds=2.")
    elif args.max_samples is not None:
        test_df = test_df.iloc[:args.max_samples].copy()
        print(f"[INFO] Subsampled test_df to {len(test_df)} rows.")

    ecg_npy_path = os.path.join(args.data_dir, DEFAULT_ECG_NPY_FILE)
    ecg_mmap = np.load(ecg_npy_path, mmap_mode="r")
    print(f"[INFO] Opened ECG memmap      : {ecg_npy_path} | shape={ecg_mmap.shape}, dtype={ecg_mmap.dtype}")

    # Detect exact ECG index column (`npy_index`)
    ecg_idx_col = args.ecg_idx_col
    if ecg_idx_col is None:
        for cand in ("npy_index", "ecg_index", "ecg_idx", "npy_idx"):
            if cand in test_df.columns:
                ecg_idx_col = cand
                break
    ecg_indices = detect_ecg_indices(
        test_df, ecg_mmap, explicit_col=ecg_idx_col, allow_df_index=args.allow_df_index
    )

    # 4) Extract raw matrices across all 4 tabular masking modes using v4.3's native extractor
    raw_mats_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in ("none", "no_hemo", "no_vitals", "all_tab"):
        masked_df = apply_raw_dataframe_mask(
            test_df, schema, mask_mode=mode, mask_glucose_in_r2=args.mask_glucose_in_r2
        )
        extracted = call_extract_matrices(train_mod, masked_df, schema, run_cfg)
        d_cat, d_cont, c_cat, c_cont = enforce_post_extract_derived_mask(
            extracted["demo_cat"], extracted["demo_cont"],
            extracted["clin_cat"], extracted["clin_cont"],
            raw_k=extracted["raw_k"],
            derived_names=extracted["derived_names"],
            mask_mode=mode,
            mask_glucose_in_r2=args.mask_glucose_in_r2,
        )
        extracted["demo_cat"] = d_cat
        extracted["demo_cont"] = d_cont
        extracted["clin_cat"] = c_cat
        extracted["clin_cont"] = c_cont
        raw_mats_by_mode[mode] = extracted

    base_mats = raw_mats_by_mode["none"]
    y_true = base_mats["Y"]
    n_samples, n_tasks = y_true.shape

    # Resolve canonical task names
    mod_tasks = getattr(train_mod, "TASK_NAMES", None)
    if mod_tasks is not None and len(mod_tasks) == n_tasks:
        task_names = list(mod_tasks)
    elif len(schema["task_names"]) == n_tasks:
        task_names = list(schema["task_names"])
    else:
        task_names = CANONICAL_15_TASKS[:n_tasks]

    print(
        f"[INFO] Extracted via `{base_mats['extractor_name']}` | N={n_samples}, Tasks={n_tasks} | "
        f"demo_cat={base_mats['demo_cat'].shape[1]}, demo_cont={base_mats['demo_cont'].shape[1]}, "
        f"clin_cat={base_mats['clin_cat'].shape[1]} ({base_mats['kept_clin_cat_names']}), "
        f"clin_cont={base_mats['clin_cont'].shape[1]} (raw_k={base_mats['raw_k']}, derived={base_mats['derived_names']})"
    )

    # 5) Save & print complete column + post-extraction verification audit
    audit_df = build_mask_audit_table(
        schema, derived_names=base_mats["derived_names"], mask_glucose_in_r2=args.mask_glucose_in_r2
    )
    audit_csv = os.path.join(args.out_dir, "v4_3_modality_stress_test_mask_audit.csv")
    audit_df.to_csv(audit_csv, index=False)
    print(f"[SAVED] Mask Audit CSV : {audit_csv}")

    print("\n--- Post-Extraction Matrix Masking Verification ---")
    for mode in ("none", "no_hemo", "no_vitals", "all_tab"):
        m = raw_mats_by_mode[mode]
        rk = m["raw_k"]
        clin_raw_nan_pct = float(np.isnan(m["clin_cont"][:, :rk]).mean() * 100.0) if rk > 0 else 0.0
        demo_nan_pct = float(np.isnan(m["demo_cont"]).mean() * 100.0) if m["demo_cont"].shape[1] > 0 else 0.0
        clin_cat_zero_pct = float((m["clin_cat"] == 0).mean() * 100.0) if m["clin_cat"].shape[1] > 0 else 0.0
        print(
            f"  mode={mode:<10s} | clin_cont[:raw_k] NaN={clin_raw_nan_pct:5.1f}% | "
            f"demo_cont NaN={demo_nan_pct:5.1f}% | clin_cat==0: {clin_cat_zero_pct:5.1f}%"
        )
    print("---------------------------------------------------\n")

    # Sanity check: ensure masking actually modified matrices
    if np.array_equal(
        np.nan_to_num(raw_mats_by_mode["none"]["clin_cont"], nan=-999.0),
        np.nan_to_num(raw_mats_by_mode["no_hemo"]["clin_cont"], nan=-999.0),
    ):
        raise RuntimeError(
            "CRITICAL AUDIT FAILURE: `no_hemo` clin_cont matrix is identical to `none`! "
            "Check column names in feature_schema_v3_trauma.json."
        )

    # 6) Pre-generate deterministic ECG permutations shared across folds
    shuffle_perms = [
        np.random.default_rng(args.seed + 1000 + s).permutation(n_samples)
        for s in range(args.n_shuffle_seeds)
    ]

    # 7) Load calibration parameters
    calib_path = os.path.join(args.model_dir, DEFAULT_CALIB_FILE)
    cal_temps, cal_biases, cal_mode = load_calibration_params(
        calib_path, n_folds=len(args.folds), n_tasks=n_tasks, use_calib=not args.no_calib
    )

    # 8) Run 5-fold inference across all 7 regimes
    fold_logits_accum = {
        r_name: np.zeros((n_samples, n_tasks), dtype=np.float64)
        for r_name, _, _ in REGIME_SPECS
    }
    fold_probs_accum = {
        r_name: np.zeros((n_samples, n_tasks), dtype=np.float64)
        for r_name, _, _ in REGIME_SPECS
    }

    for f_i, fold in enumerate(args.folds):
        ckpt_path = os.path.join(args.model_dir, f"debiased_cross_attn_v4_3_fold{fold}.pth")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        print(f"\n[Fold {fold}/{len(args.folds)}] Loading {os.path.basename(ckpt_path)} ...")
        model, ckpt, demo_cards, clin_cards = build_and_load_fold_model(
            model_cls, ckpt_path, base_mats, run_cfg, device
        )
        meta = load_fold_meta(args.model_dir, fold, ckpt)

        std_mats_by_mode = {
            mode: standardize_fold_matrices(raw_mats_by_mode[mode], meta, demo_cards, clin_cards)
            for mode in ("none", "no_hemo", "no_vitals", "all_tab")
        }

        for r_name, tab_mode, do_shuffle in REGIME_SPECS:
            t_r = time.time()
            if do_shuffle:
                seed_logits = []
                for perm in shuffle_perms:
                    lg = predict_single_fold_regime(
                        model=model, train_mod=train_mod, base_df=test_df,
                        ecg_npy_path=ecg_npy_path, ecg_mmap=ecg_mmap,
                        ecg_indices=ecg_indices, ecg_idx_col=ecg_idx_col,
                        std_mats=std_mats_by_mode[tab_mode], y_true=y_true,
                        device=device, batch_size=args.batch_size, ecg_perm=perm,
                    )
                    seed_logits.append(lg)
                mean_lg = np.mean(seed_logits, axis=0)
            else:
                mean_lg = predict_single_fold_regime(
                    model=model, train_mod=train_mod, base_df=test_df,
                    ecg_npy_path=ecg_npy_path, ecg_mmap=ecg_mmap,
                    ecg_indices=ecg_indices, ecg_idx_col=ecg_idx_col,
                    std_mats=std_mats_by_mode[tab_mode], y_true=y_true,
                    device=device, batch_size=args.batch_size, ecg_perm=None,
                )

            fold_logits_accum[r_name] += mean_lg / len(args.folds)
            if cal_mode == "per_fold":
                p_fold = apply_calibration(mean_lg, cal_temps[f_i], cal_biases[f_i])
            else:
                p_fold = apply_calibration(mean_lg, np.ones(n_tasks), np.zeros(n_tasks))
            fold_probs_accum[r_name] += p_fold / len(args.folds)
            print(f"    - {r_name:<22s} done ({time.time() - t_r:.1f}s)")

        del model, ckpt, std_mats_by_mode
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # Final ensemble probabilities
    probs_by_regime: Dict[str, np.ndarray] = {}
    for r_name, _, _ in REGIME_SPECS:
        if cal_mode == "ensemble":
            probs_by_regime[r_name] = apply_calibration(
                fold_logits_accum[r_name], cal_temps[0], cal_biases[0]
            )
        else:
            probs_by_regime[r_name] = fold_probs_accum[r_name]

    # Save cached probabilities
    npz_out = os.path.join(args.out_dir, "v4_3_modality_stress_test_probs.npz")
    np.savez_compressed(
        npz_out,
        y_true=y_true,
        task_names=np.array(task_names),
        **{f"prob_{k}": v.astype(np.float32) for k, v in probs_by_regime.items()},
    )
    print(f"\n[SAVED] Cached Probs : {npz_out}")

    # 9) Compute metrics, paired bootstrap tests, BH-FDR, and export CSVs
    print(f"\n[INFO] Running Paired Bootstrap (n_boot={args.n_boot}) & exporting CSV tables...")
    summary_df, _ = summarize_and_export(
        y_true=y_true,
        probs_by_regime=probs_by_regime,
        task_names=task_names,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    # 10) Executive console report + Baseline Alignment Check
    disp_cols = [
        "task_id", "task_name",
        "R0_Full_auc", "R1_No_Hemo_auc", "R2_No_All_Vitals_auc", "R3_ECG_Only_auc",
        "delta_ecg_full", "delta_ecg_hemo_comp", "delta_ecg_vital_comp", "delta_ecg_vital_comp_fdr_q",
    ]
    print("\n================ v4.3 MODALITY STRESS TEST SUMMARY ================")
    print(summary_df[disp_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("===================================================================")

    macro_row = summary_df.loc[summary_df["task_id"] == "MACRO"].iloc[0]
    print(
        f"[SANITY CHECK] R0_Full Macro ROC-AUC = {macro_row['R0_Full_auc']:.4f} | "
        f"PR-AUC = {macro_row['R0_Full_pr']:.4f} "
        f"(Full Hold-out v4.3 reference: ROC-AUC ~0.8406, PR-AUC ~0.2241)"
    )
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
