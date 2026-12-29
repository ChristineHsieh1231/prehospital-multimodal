#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v4.3 OOF Calibrator Fitting for Pre-Hospital Missing-Vitals Mode (R2_No_All_Vitals)
===================================================================================
Strictly zero-leakage out-of-fold (OOF) recalibration on `train_val_df_v3_trauma.pkl`
to eliminate the implicit median-imputation MNAR shortcut (e.g., T06 Cardiac Arrest
1.90x probability inflation when vitals are "not yet measured" pre-hospital).

Workflow:
  1. Reconstructs the exact 5-fold patient-level StratifiedGroupKFold split of
     `train_val_df_v3_trauma.pkl` and VERIFIES alignment against `oof_logits_raw`
     inside `deployment_calibration_and_preds_v4_3.npz` (max |delta logit| check).
  2. Masks all 6 raw vital signs (Temp, HR, RR, SpO2, SBP, DBP) + 4 derived vitals
     (Shock Index, Pulse Pressure, MAP, SpO2/RR) to NaN (imputed to fold median),
     keeping Age, Trauma, and Glucose intact (matching R2_No_All_Vitals).
  3. Runs each fold checkpoint ONLY on its own held-out OOF validation split to
     collect zero-leakage `oof_logits_novitals_raw` (N_tv, 15).
  4. Fits OOF Missing-Vitals Calibration Parameters:
       - Primary (Recommended): Intercept-only shift `novitals_biases` keeping
         `final_temps` fixed (`delta_b = novitals_biases - final_biases`), strictly
         convex BFGS NLL minimization -> prevents rare-task slope overfitting while
         restoring Calibration-in-the-Large (Pred/True ~ 1.00x).
       - Diagnostic Reference: 2-parameter `(novitals_temps_2p, novitals_biases_2p)`.
       - Refits the 24h Composite Calibrator `(novitals_comp_temp, novitals_comp_bias)`
         and exports OOF Risk Percentile reference arrays (`novitals_oof_comp_sorted`,
         `novitals_oof_task_sorted`) for seamless Streamlit CDSS integration.
  5. Evaluates the OOF-fitted calibrator on the independent Hold-out Test Set
     (`test_df_v3_trauma.pkl`) using 5-fold probability-space averaging (matching
     `app_prehospital_cdss_v4_3.py` 100%) and exports a publication-ready audit CSV.

Outputs saved automatically:
  1. <ECG_DATA_DIR>/saved_models_dual_debiased_v4_3/novitals_calibrator_v4_3.npz
  2. <ECG_DATA_DIR>/saved_models_dual_debiased_v4_3/novitals_calibrator_v4_3.json
  3. <ECG_DATA_DIR>/saved_models_dual_debiased_v4_3/stress_test/v4_3_novitals_oof_recal_validation.csv

Usage:
  # Quick dry-run verification (32 samples/fold probe + small subsample)
  python fit_novitals_calibrator_v4_3.py --dry_run

  # Full OOF fitting + Hold-out Test validation (recommended)
  caffeinate -i python fit_novitals_calibrator_v4_3.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import re
import glob
import json
import math
import time
import inspect
import hashlib
import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

# ==============================================================================
# 1. Default Paths & Constants (100% Aligned with v4.3 & app_prehospital_cdss_v4_3)
# ==============================================================================
DEFAULT_DATA_DIR = os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data"))
DEFAULT_MODEL_DIR = os.path.join(DEFAULT_DATA_DIR, "saved_models_dual_debiased_v4_3")
DEFAULT_STRESS_DIR = os.path.join(DEFAULT_MODEL_DIR, "stress_test")
DEFAULT_SCHEMA_FILE = "feature_schema_v3_trauma.json"
DEFAULT_TRAIN_VAL_FILE = "train_val_df_v3_trauma.pkl"
DEFAULT_TEST_FILE = "test_df_v3_trauma.pkl"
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

ACUTE_COMPOSITE_INDICES = [0, 1, 2, 3, 4, 5, 6, 8]

# Matching TASK_DCA_NNA_CONFIG in app_prehospital_cdss_v4_3.py (Red NNA -> p_t = 1/NNA)
TASK_DCA_RED_NNA = {
    0: 40.0,   # T01: 2.5%
    1: 100.0,  # T02: 1.0%
    2: 15.0,   # T03: 6.7%
    3: 25.0,   # T04: 4.0%
    4: 6.0,    # T05: 16.7%
    5: 20.0,   # T06: 5.0%
    6: 3.0,    # T07: 33.3%
    7: 2.5,    # T08: 40.0%
    8: 20.0,   # T09: 5.0%
    9: 8.0,    # T10: 12.5%
    10: 5.0,   # T11: 20.0%
    11: 4.0,   # T12: 25.0%
    12: 3.5,   # T13: 28.6%
    13: 3.0,   # T14: 33.3%
    14: 150.0, # T15: 0.67%
}

VITAL_PATTERNS = [
    r"(^|_)hr($|_)", r"heart_?rate", r"pulse($|_)",
    r"(^|_)sbp($|_)", r"(^|_)dbp($|_)", r"(^|_)mbp($|_)", r"(^|_)map($|_)",
    r"systolic", r"diastolic", r"blood_?pressure", r"(^|_)bp($|_)",
    r"shock_?index", r"(^|_)si($|_)", r"modified_?si", r"msi($|_)",
    r"pulse_?pressure", r"(^|_)pp($|_)", r"rpp($|_)",
    r"(^|_)rr($|_)", r"resp", r"resprate",
    r"spo2", r"o2sat", r"o2_?sat", r"oxygen", r"sat($|_)",
    r"temp($|_)", r"temperature",
    r"pain($|_)", r"acuity", r"(^|_)esi($|_)", r"triage",
    r"rox($|_)", r"spo2_?rr", r"o2_?rr", r"qsofa", r"news", r"mews",
]
GLUCOSE_PATTERNS = [r"gluc", r"blood_?sugar", r"(^|_)bg($|_)"]
MISSING_SUFFIX_PATTERN = re.compile(r"(_nan|_missing|_isna|_isnull|_miss)$", re.IGNORECASE)


# ==============================================================================
# 2. Math, Calibration, Monotonicity & Composite Helpers
# ==============================================================================
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def apply_clinical_monotonicity(probs: np.ndarray) -> np.ndarray:
    is_1d = (probs.ndim == 1)
    out = np.atleast_2d(np.copy(probs)).astype(np.float32)
    if out.shape[1] >= 15:
        out[:, 8:14] = np.maximum.accumulate(out[:, 8:14], axis=1)
        out[:, 7] = np.maximum(out[:, 7], out[:, 6])
    return out[0] if is_1d else out


def apply_logit_calibrator(
    raw_logits: np.ndarray,
    temps: np.ndarray,
    biases: np.ndarray,
    enforce_monotonicity: bool = True,
) -> np.ndarray:
    is_1d = (raw_logits.ndim == 1)
    lg = np.atleast_2d(raw_logits).astype(np.float64)
    t = np.where(np.abs(temps) > 1e-6, temps, 1.0).reshape(1, -1)
    b = biases.reshape(1, -1)
    probs = sigmoid_np(lg / t + b).astype(np.float32)
    if enforce_monotonicity:
        probs = apply_clinical_monotonicity(probs)
    return probs[0] if is_1d else probs


def fit_intercept_only_calibrator(
    y_true: np.ndarray,
    oof_logits: np.ndarray,
    fixed_temps: np.ndarray,
    base_biases: np.ndarray,
    l2_delta_b: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly convex 1-parameter intercept recalibration on OOF logits with fixed T:
      min_{b_k}  mean_i BCE(sigmoid(z_{ik} / T_k + b_k), y_{ik}) + l2 * (b_k - b_base_k)^2
    Guarantees exact Calibration-in-the-Large (mean pred prob == true OOF prevalence)
    with zero risk of slope overfitting on rare tasks.
    Returns: (novitals_biases, delta_biases)
    """
    n_tasks = y_true.shape[1]
    new_biases = np.asarray(base_biases, dtype=np.float64).copy()

    for k in range(n_tasks):
        yt = y_true[:, k]
        lg = oof_logits[:, k]
        valid = np.isfinite(yt) & np.isfinite(lg)
        if valid.sum() < 50 or len(np.unique(yt[valid])) < 2:
            continue

        yk = (yt[valid] > 0.5).astype(np.float64)
        tk = float(fixed_temps[k]) if abs(fixed_temps[k]) > 1e-6 else 1.0
        zk = lg[valid].astype(np.float64) / tk
        b0 = float(base_biases[k])

        def obj_and_grad(params):
            b = float(params[0])
            s = np.clip(zk + b, -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-s))
            nll = float(np.mean(np.maximum(s, 0.0) - s * yk + np.log1p(np.exp(-np.abs(s)))))
            loss = nll + l2_delta_b * ((b - b0) ** 2)
            grad = float(np.mean(p - yk)) + 2.0 * l2_delta_b * (b - b0)
            return loss, np.array([grad], dtype=np.float64)

        res = minimize(obj_and_grad, x0=np.array([b0]), jac=True, method="BFGS")
        new_biases[k] = float(np.clip(res.x[0], -8.0, 4.0))

    delta_biases = new_biases - np.asarray(base_biases, dtype=np.float64)
    return new_biases.astype(np.float32), delta_biases.astype(np.float32)


def fit_2param_calibrator(
    y_true: np.ndarray,
    oof_logits: np.ndarray,
    base_temps: np.ndarray,
    base_biases: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """2-parameter (Temp, Bias) diagnostic recalibrator matching v4.3 `fit_logit_calibrator_v41`."""
    n_tasks = y_true.shape[1]
    out_t = np.asarray(base_temps, dtype=np.float64).copy()
    out_b = np.asarray(base_biases, dtype=np.float64).copy()

    for k in range(n_tasks):
        yt = y_true[:, k]
        lg = oof_logits[:, k]
        valid = np.isfinite(yt) & np.isfinite(lg)
        if valid.sum() < 50 or len(np.unique(yt[valid])) < 2:
            continue
        yk = (yt[valid] > 0.5).astype(np.float64)
        zk = lg[valid].astype(np.float64)
        n_pos = max(1.0, float(yk.sum()))
        l2_t = 0.01 if n_pos < 200 else 0.002
        init_log_t = float(np.log(max(base_temps[k], 0.25)))
        init_b = float(base_biases[k])

        def nll_obj(params):
            log_t, b = float(params[0]), float(params[1])
            t = np.exp(np.clip(log_t, -1.5, 1.5))
            s = np.clip(zk / t + b, -35.0, 35.0)
            nll = float(np.mean(np.maximum(s, 0.0) - s * yk + np.log1p(np.exp(-np.abs(s)))))
            return nll + l2_t * ((log_t - init_log_t) ** 2) + 1e-6 * ((b - init_b) ** 2)

        res = minimize(nll_obj, x0=[init_log_t, init_b], method="BFGS")
        out_t[k] = float(np.exp(np.clip(res.x[0], -1.5, 1.5)))
        out_b[k] = float(np.clip(res.x[1], -8.0, 4.0))

    return out_t.astype(np.float32), out_b.astype(np.float32)


def compute_composite_raw_union(probs: np.ndarray, indices=ACUTE_COMPOSITE_INDICES) -> np.ndarray:
    p2d = np.atleast_2d(probs).astype(np.float64)
    sub = np.clip(p2d[:, indices], 1e-6, 1.0 - 1e-6)
    return np.clip(1.0 - np.prod(1.0 - sub, axis=-1), 1e-6, 1.0 - 1e-6).astype(np.float32)


def compute_composite_binary_label(Y_mat: np.ndarray, indices=ACUTE_COMPOSITE_INDICES) -> np.ndarray:
    y2d = np.atleast_2d(Y_mat).astype(np.float32)
    sub = y2d[:, indices]
    all_nan = np.all(np.isnan(sub), axis=-1)
    any_pos = np.any(sub == 1, axis=-1)
    return np.where(all_nan, np.nan, any_pos.astype(np.float32)).astype(np.float32)


def fit_composite_calibrator(y_comp: np.ndarray, raw_union: np.ndarray) -> Tuple[float, float]:
    """Exact copy of `fit_composite_calibrator` from `app_prehospital_cdss_v4_3.py`."""
    mask = ~np.isnan(y_comp) & np.isfinite(raw_union)
    if int(np.sum(mask)) < 50 or len(np.unique(y_comp[mask])) < 2:
        return 1.0, 0.0

    yt = (y_comp[mask] > 0.5).astype(np.float64)
    ru = np.clip(raw_union[mask].astype(np.float64), 1e-6, 1.0 - 1e-6)
    lg = np.log(ru / (1.0 - ru))

    prev = float(np.clip(np.mean(yt), 1e-5, 1.0 - 1e-5))
    init_p = float(np.clip(np.mean(ru), 1e-5, 1.0 - 1e-5))
    init_bias = float(np.clip(math.log(prev / (1.0 - prev)) - math.log(init_p / (1.0 - init_p)), -4.0, 4.0))

    def nll_obj(params):
        log_t, b = params
        t = np.exp(np.clip(log_t, -1.5, 1.5))
        s = lg / t + b
        loss = np.maximum(s, 0.0) - s * yt + np.log1p(np.exp(-np.abs(s)))
        return float(np.mean(loss)) + 0.005 * (log_t ** 2) + 1e-6 * (b ** 2)

    res = minimize(nll_obj, x0=[0.0, init_bias], method="BFGS")
    return float(np.exp(np.clip(res.x[0], -1.5, 1.5))), float(np.clip(res.x[1], -6.0, 4.0))


def apply_composite_calibrator(probs: np.ndarray, temp: float, bias: float, indices=ACUTE_COMPOSITE_INDICES) -> np.ndarray:
    ru = compute_composite_raw_union(np.atleast_2d(probs), indices=indices).astype(np.float64)
    ru = np.clip(ru, 1e-6, 1.0 - 1e-6)
    lg = np.log(ru / (1.0 - ru))
    return sigmoid_np(lg / float(temp) + float(bias)).astype(np.float32)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bids = np.digitize(yp, bins[1:-1], right=False)
    n = len(yt)
    if n == 0:
        return np.nan
    return float(sum((bids == b).sum() / n * abs(yt[bids == b].mean() - yp[bids == b].mean()) for b in range(n_bins) if (bids == b).sum() > 0))


# ==============================================================================
# 3. Masking, Dynamic Model Loading & Exact OOF Split Alignment
# ==============================================================================
def _matches_any(col: str, patterns: List[str]) -> bool:
    cl = col.lower()
    return any(re.search(p, cl) is not None for p in patterns)


def mask_all_vitals_in_df(df: pd.DataFrame, schema: Dict[str, Any], mask_glucose: bool = False) -> pd.DataFrame:
    """Masks all 6 vital signs (+ acuity if present) to NaN in raw DataFrame space."""
    masked = df.copy()
    for group in ("clin_cat_features", "clin_cont_features"):
        cols = schema.get(group, [])
        if not cols:
            continue
        is_cat = "cat" in group
        if group in masked.columns:
            mat = np.stack(masked[group].values).astype(np.int64 if is_cat else np.float64, copy=True)
            if mat.ndim == 1:
                mat = mat[:, None]
            for j, col in enumerate(cols):
                is_vit = _matches_any(col, VITAL_PATTERNS) or (mask_glucose and _matches_any(col, GLUCOSE_PATTERNS))
                if not is_vit:
                    continue
                if is_cat:
                    mat[:, j] = 0
                elif MISSING_SUFFIX_PATTERN.search(col):
                    mat[:, j] = 0.0
                else:
                    mat[:, j] = np.nan
            masked[group] = list(mat)
    return masked


def enforce_derived_vitals_nan(clin_cont: np.ndarray, raw_k: int, derived_names: List[str]) -> np.ndarray:
    out = np.array(clin_cont, dtype=np.float32, copy=True)
    n_der = len(derived_names)
    if n_der > 0 and raw_k >= n_der:
        der_start = raw_k - n_der
        for j, d_name in enumerate(derived_names):
            if _matches_any(d_name, VITAL_PATTERNS):
                out[:, der_start + j] = np.nan
    return out


def find_train_script(explicit_path: Optional[str], data_dir: str, model_dir: str) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    for sname in ("train_atten_film_1DAE_v4_3.py", "train_atten_film_1DAE_v4_3_trauma.py"):
        for d in (
            os.getcwd(),
            os.path.dirname(os.path.abspath(__file__)),
            os.path.join(os.path.dirname(data_dir), "practice"),
            model_dir,
            data_dir,
        ):
            if not d:
                continue
            cand = os.path.join(d, sname)
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError("Could not locate `train_atten_film_1DAE_v4_3.py`. Pass `--train_script /path/to/file.py`.")


def import_module_from_path(py_path: str, name: str = "v43_train_mod"):
    parent = os.path.dirname(os.path.abspath(py_path))
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, py_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def call_extract_matrices(train_mod: Any, df: pd.DataFrame, schema: Dict[str, Any], run_cfg: Dict[str, Any]) -> Dict[str, Any]:
    fn = getattr(train_mod, "extract_v3_trauma_matrices", getattr(train_mod, "extract_v2_matrices", None))
    if fn is None:
        raise AttributeError("extract_v3_trauma_matrices not found in train script.")
    sig = inspect.signature(fn)
    pool = dict(run_cfg) if isinstance(run_cfg, dict) else {}
    for sub in ("data_config", "feature_config", "args", "config", "hyperparams"):
        if isinstance(pool.get(sub), dict):
            pool.update(pool[sub])
    kw = {}
    for idx, p in enumerate(sig.parameters.keys()):
        if idx == 0 or p in ("df", "dataframe"):
            kw[p] = df
        elif p in ("schema", "feature_schema"):
            kw[p] = schema
        elif p in pool:
            kw[p] = pool[p]
    out = fn(**kw)
    return {
        "demo_cat": np.asarray(out[0], dtype=np.int64),
        "demo_cont": np.asarray(out[1], dtype=np.float32),
        "clin_cat": np.asarray(out[2], dtype=np.int64),
        "clin_cont": np.asarray(out[3], dtype=np.float32),
        "Y": np.asarray(out[4], dtype=np.float32),
        "raw_k": int(out[5]) if len(out) > 5 and np.isscalar(out[5]) else np.asarray(out[3]).shape[1],
        "derived_names": list(out[6]) if len(out) > 6 and out[6] is not None else [],
    }


def _fallback_rarest_strat_target(Y: np.ndarray) -> np.ndarray:
    """Fallback matching `build_rarest_positive_strat_target` (assigns each row its rarest positive task ID, else 0)."""
    n, k = Y.shape
    prev = np.array([np.nanmean(Y[:, j] == 1) for j in range(k)])
    order = np.argsort(prev)  # rarest first
    strat = np.zeros(n, dtype=np.int64)
    for rank_id, t_idx in enumerate(order, start=1):
        hit = (Y[:, t_idx] == 1) & (strat == 0)
        strat[hit] = rank_id
    return strat


def build_fold_model(model_cls, ckpt_path: str, base_mats: Dict[str, Any], run_cfg: Dict[str, Any], device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}

    def _skey(k):
        nums = [int(x) for x in re.findall(r"\d+", k)]
        return (nums if nums else [0], k)

    demo_cards = [int(sd[k].shape[0]) for k in sorted([k for k in sd if "demo" in k.lower() and "emb" in k.lower() and k.endswith(".weight")], key=_skey) if sd[k].ndim == 2]
    clin_cards = [int(sd[k].shape[0]) for k in sorted([k for k in sd if "clin" in k.lower() and "emb" in k.lower() and k.endswith(".weight")], key=_skey) if sd[k].ndim == 2]

    sig = inspect.signature(model_cls.__init__)
    pool = dict(run_cfg) if isinstance(run_cfg, dict) else {}
    for sub in ("model_kwargs", "model_config", "arch", "hyperparams"):
        if isinstance(pool.get(sub), dict):
            pool.update(pool[sub])
    structural = {
        "num_demo_cat": demo_cards if demo_cards else base_mats["demo_cat"].shape[1],
        "num_demo_cont": base_mats["demo_cont"].shape[1],
        "num_clin_cat": clin_cards if clin_cards else base_mats["clin_cat"].shape[1],
        "num_clin_cont": base_mats["clin_cont"].shape[1],
        "num_clin_cont_raw": int(base_mats["raw_k"]),
        "clin_cont_raw_k": int(base_mats["raw_k"]),
        "num_tasks": base_mats["Y"].shape[1],
        "cat_emb_init_std": pool.get("cat_emb_init_std", 0.20),
    }
    kw = {}
    for p_name in set(sig.parameters.keys()) - {"self"}:
        if p_name in pool:
            kw[p_name] = pool[p_name]
        elif p_name in structural:
            p_obj = sig.parameters[p_name]
            val = structural[p_name]
            if isinstance(val, list) and (p_obj.annotation is int or isinstance(p_obj.default, int)):
                val = len(val)
            kw[p_name] = val

    model = model_cls(**kw)
    model.load_state_dict(sd, strict=False)
    model.to(device)
    model.eval()
    return model, demo_cards, clin_cards


def load_fold_meta(model_dir: str, fold: int) -> Dict[str, Any]:
    for cand in (
        os.path.join(model_dir, f"debiased_cross_attn_v4_3_fold{fold}_meta.npz"),
        os.path.join(model_dir, f"fold{fold}_meta.npz"),
    ):
        if os.path.isfile(cand):
            z = np.load(cand, allow_pickle=True)
            return {k: z[k] for k in z.files}
    raise FileNotFoundError(f"Meta file not found for fold {fold} in {model_dir}")


def standardize_subset(
    mats: Dict[str, Any],
    row_idx: np.ndarray,
    meta: Dict[str, Any],
    demo_cards: List[int],
    clin_cards: List[int],
    clip_v: float = 5.0,
) -> Dict[str, np.ndarray]:
    dc = np.array(mats["demo_cat"][row_idx], dtype=np.int64, copy=True)
    dco = np.array(mats["demo_cont"][row_idx], dtype=np.float32, copy=True)
    cc = np.array(mats["clin_cat"][row_idx], dtype=np.int64, copy=True)
    cco = np.array(mats["clin_cont"][row_idx], dtype=np.float32, copy=True)

    raw_k = int(np.asarray(meta.get("clin_cont_raw_k", mats["raw_k"])).reshape(-1)[0])

    if dco.shape[1] > 0:
        d_med = np.asarray(meta["demo_cont_median"], dtype=np.float32).reshape(-1)
        d_mean = np.asarray(meta["demo_cont_mean"], dtype=np.float32).reshape(-1)
        d_std = np.asarray(meta["demo_cont_std"], dtype=np.float32).reshape(-1)
        k_d = min(len(d_mean), dco.shape[1])
        sub = dco[:, :k_d]
        nm = ~np.isfinite(sub)
        if nm.any():
            sub[nm] = np.take(d_med[:k_d], np.where(nm)[1])
        sub = (sub - d_mean[:k_d]) / np.where(d_std[:k_d] > 1e-6, d_std[:k_d], 1.0)
        dco[:, :k_d] = np.clip(np.nan_to_num(sub, nan=0.0), -clip_v, clip_v)

    if cco.shape[1] > 0:
        c_med = np.asarray(meta["clin_cont_median"], dtype=np.float32).reshape(-1)
        c_mean = np.asarray(meta["clin_cont_mean"], dtype=np.float32).reshape(-1)
        c_std = np.asarray(meta["clin_cont_std"], dtype=np.float32).reshape(-1)
        k_c = min(raw_k, len(c_mean), cco.shape[1])
        if k_c > 0:
            sub = cco[:, :k_c]
            nm = ~np.isfinite(sub)
            if nm.any():
                sub[nm] = np.take(c_med[:k_c], np.where(nm)[1])
            sub = (sub - c_mean[:k_c]) / np.where(c_std[:k_c] > 1e-6, c_std[:k_c], 1.0)
            cco[:, :k_c] = np.clip(np.nan_to_num(sub, nan=0.0), -clip_v, clip_v)
        if k_c < cco.shape[1]:
            cco[:, k_c:] = np.nan_to_num(cco[:, k_c:], nan=0.0)

    for j in range(dc.shape[1]):
        dc[:, j] = np.clip(dc[:, j], 0, (demo_cards[j] - 1) if j < len(demo_cards) else 15)
    for j in range(cc.shape[1]):
        cc[:, j] = np.clip(cc[:, j], 0, (clin_cards[j] - 1) if j < len(clin_cards) else 15)

    return {"demo_cat": dc, "demo_cont": dco, "clin_cat": cc, "clin_cont": cco}


@torch.no_grad()
def predict_logits_subset(
    model: torch.nn.Module,
    ecg_mmap: np.ndarray,
    npy_indices: np.ndarray,
    std_mats: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    sig = inspect.signature(model.forward)
    params = list(sig.parameters.keys())
    n = len(npy_indices)
    t_dc = torch.from_numpy(std_mats["demo_cat"])
    t_dco = torch.from_numpy(std_mats["demo_cont"])
    t_cc = torch.from_numpy(std_mats["clin_cat"])
    t_cco = torch.from_numpy(std_mats["clin_cont"])

    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        ecg_np = np.array(ecg_mmap[npy_indices[start:end]], dtype=np.float32, copy=True)
        if ecg_np.ndim == 3 and ecg_np.shape[1] != 12 and ecg_np.shape[2] == 12:
            ecg_np = np.transpose(ecg_np, (0, 2, 1))
        ecg_np = np.nan_to_num(ecg_np, nan=0.0, posinf=0.0, neginf=0.0)

        mapping = {
            "ecg_raw": torch.from_numpy(ecg_np).to(device),
            "x_demo_cat": t_dc[start:end].to(device),
            "x_demo_cont": t_dco[start:end].to(device),
            "x_clin_cat": t_cc[start:end].to(device),
            "x_clin_cont": t_cco[start:end].to(device),
            "grl_lambda": 0.0,
            "debias_scale": 1.0,
        }
        kw = {p: mapping[p] for p in params if p in mapping}
        out = model(**kw)
        logits = out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, (tuple, list)) else out)
        chunks.append(logits.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def resolve_verified_oof_splits(
    train_val_df: pd.DataFrame,
    Y_tv: np.ndarray,
    tv_r0_mats: Dict[str, Any],
    tv_npy_indices: np.ndarray,
    oof_logits_ref: Optional[np.ndarray],
    train_mod: Any,
    model_cls: Any,
    model_dir: str,
    run_cfg: Dict[str, Any],
    ecg_mmap: np.ndarray,
    device: torch.device,
) -> List[np.ndarray]:
    """
    Reconstructs the exact 5-fold patient-level StratifiedGroupKFold validation indices
    and verifies Fold 1 against `oof_logits_raw` in `deployment_calibration_and_preds_v4_3.npz`
    on a 32-sample probe so ZERO patient leakage is guaranteed.
    """
    seed = int(run_cfg.get("seed", 42))
    groups = train_val_df["subject_id"].to_numpy()
    strat_fn = getattr(train_mod, "build_rarest_positive_strat_target", _fallback_rarest_strat_target)
    strat_y = strat_fn(Y_tv)

    # Candidate splitters in priority order
    candidate_configs = [
        ("StratifiedGroupKFold(shuffle=True, seed)", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)),
        ("StratifiedGroupKFold(shuffle=False)",      StratifiedGroupKFold(n_splits=5, shuffle=False)),
    ]

    if oof_logits_ref is None or oof_logits_ref.shape != Y_tv.shape:
        print("[WARN] `oof_logits_raw` not available for probe verification; using primary StratifiedGroupKFold(shuffle=True).")
        _, sgkf = candidate_configs[0]
        return [val_idx for _, val_idx in sgkf.split(train_val_df, strat_y, groups)]

    # Load Fold 1 once for 32-sample alignment probe
    ckpt1 = os.path.join(model_dir, "debiased_cross_attn_v4_3_fold1.pth")
    m1, d_cards, c_cards = build_fold_model(model_cls, ckpt1, tv_r0_mats, run_cfg, device)
    meta1 = load_fold_meta(model_dir, 1)
    clip_v = float(run_cfg.get("cont_clip_value", 5.0))

    best_splits, best_err, best_name = None, float("inf"), ""
    for cfg_name, sgkf in candidate_configs:
        splits = [val_idx for _, val_idx in sgkf.split(train_val_df, strat_y, groups)]
        probe_idx = splits[0][:32]
        std_probe = standardize_subset(tv_r0_mats, probe_idx, meta1, d_cards, c_cards, clip_v=clip_v)
        lg_probe = predict_logits_subset(m1, ecg_mmap, tv_npy_indices[probe_idx], std_probe, device=device, batch_size=32)
        max_err = float(np.max(np.abs(lg_probe - oof_logits_ref[probe_idx])))
        print(f"[OOF-PROBE] {cfg_name:<42s} -> Fold 1 max |Δlogit| = {max_err:.6f}")
        if max_err < best_err:
            best_err, best_splits, best_name = max_err, splits, cfg_name

    del m1
    if device.type == "mps":
        torch.mps.empty_cache()

    if best_err > 5e-2:
        raise RuntimeError(
            f"OOF split alignment probe FAILED (best max |Δlogit| = {best_err:.4f} via {best_name})! "
            f"Refusing to fit calibrator on mismatched folds to prevent data leakage."
        )
    print(f"[VERIFIED] Exact 5-fold OOF alignment confirmed via `{best_name}` (max |Δlogit| = {best_err:.6f}).")
    return best_splits


# ==============================================================================
# 4. Main Pipeline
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
        description="Fit zero-leakage OOF Missing-Vitals (R2_No_All_Vitals) Calibrator for v4.3"
    )
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model_dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out_stress_dir", type=str, default=DEFAULT_STRESS_DIR)
    parser.add_argument("--train_script", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--mask_glucose", action="store_true",
                        help="Also mask initial glucose (default: False, matching R2_No_All_Vitals)")
    parser.add_argument("--use_2param", action="store_true",
                        help="Deploy 2-parameter (Temp + Bias) instead of default Intercept-Only (recommended: False)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Fast dry run on 200 OOF samples/fold & 256 test samples (does NOT overwrite production calibrator)")
    args = parser.parse_args()

    t0 = time.time()
    device = select_device(args.device)
    os.makedirs(args.out_stress_dir, exist_ok=True)

    print("=========================================================================")
    print(f" v4.3 Zero-Leakage OOF Missing-Vitals Calibrator Fitting | Device: {device}")
    print("=========================================================================")

    # 1) Load schema, run_config, and deployment baseline calibration
    schema_path = os.path.join(args.data_dir, DEFAULT_SCHEMA_FILE)
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    run_cfg = {}
    run_cfg_path = os.path.join(args.model_dir, DEFAULT_RUN_CONFIG_FILE)
    if os.path.isfile(run_cfg_path):
        with open(run_cfg_path, "r", encoding="utf-8") as f:
            run_cfg = json.load(f)
    clip_v = float(run_cfg.get("cont_clip_value", 5.0))

    deploy_npz_path = os.path.join(args.model_dir, "deployment_calibration_and_preds_v4_3.npz")
    if not os.path.isfile(deploy_npz_path):
        deploy_npz_path = os.path.join(args.model_dir, "deployment_calibration_and_preds_v4_3_round3.npz")
    deploy_npz = np.load(deploy_npz_path, allow_pickle=True)
    final_temps = deploy_npz["final_temps"].astype(np.float32)
    final_biases = deploy_npz["final_biases"].astype(np.float32)
    oof_logits_ref = deploy_npz["oof_logits_raw"].astype(np.float32) if "oof_logits_raw" in deploy_npz else None
    ref_test_probs_cal = deploy_npz["test_probs_cal"].astype(np.float32) if "test_probs_cal" in deploy_npz else None
    dae_sha256 = str(deploy_npz["dae_sha256"].item()) if "dae_sha256" in deploy_npz else ""
    print(f"[INFO] Loaded baseline calibration from: {os.path.basename(deploy_npz_path)} (dae_sha256={dae_sha256[:12]})")

    # 2) Import v4.3 train module
    train_script_path = find_train_script(args.train_script, args.data_dir, args.model_dir)
    print(f"[INFO] Train module : {train_script_path}")
    train_mod = import_module_from_path(train_script_path)
    model_cls = getattr(train_mod, "DebiasedPrehospitalCrossAttnNetV43")

    # 3) Load TrainVal (OOF), Hold-out Test, and ECG memmap
    tv_df = pd.read_pickle(os.path.join(args.data_dir, DEFAULT_TRAIN_VAL_FILE)).reset_index(drop=True)
    test_df = pd.read_pickle(os.path.join(args.data_dir, DEFAULT_TEST_FILE)).reset_index(drop=True)
    ecg_mmap = np.load(os.path.join(args.data_dir, DEFAULT_ECG_NPY_FILE), mmap_mode="r")
    print(f"[INFO] TrainVal N={len(tv_df):,} | Hold-out Test N={len(test_df):,} | ECG shape={ecg_mmap.shape}")

    tv_npy_idx = tv_df["npy_index"].to_numpy(dtype=np.int64)
    test_npy_idx = test_df["npy_index"].to_numpy(dtype=np.int64)

    # Extract R0 (for OOF split probe) and R2_No_All_Vitals matrices
    tv_r0_mats = call_extract_matrices(train_mod, tv_df, schema, run_cfg)
    Y_tv = tv_r0_mats["Y"]
    n_tv, n_tasks = Y_tv.shape

    # 4) Resolve & probe-verify exact 5-fold patient-level OOF splits
    oof_splits = resolve_verified_oof_splits(
        tv_df, Y_tv, tv_r0_mats, tv_npy_idx, oof_logits_ref,
        train_mod, model_cls, args.model_dir, run_cfg, ecg_mmap, device,
    )

    # Build R2_No_All_Vitals masked matrices for TrainVal and Test
    print("[INFO] Masking all 6 vital signs + 4 derived vitals (R2_No_All_Vitals) on TrainVal & Test...")
    tv_r2_df = mask_all_vitals_in_df(tv_df, schema, mask_glucose=args.mask_glucose)
    tv_r2_mats = call_extract_matrices(train_mod, tv_r2_df, schema, run_cfg)
    tv_r2_mats["clin_cont"] = enforce_derived_vitals_nan(
        tv_r2_mats["clin_cont"], tv_r2_mats["raw_k"], tv_r2_mats["derived_names"]
    )

    test_r2_df = mask_all_vitals_in_df(test_df, schema, mask_glucose=args.mask_glucose)
    test_r2_mats = call_extract_matrices(train_mod, test_r2_df, schema, run_cfg)
    test_r2_mats["clin_cont"] = enforce_derived_vitals_nan(
        test_r2_mats["clin_cont"], test_r2_mats["raw_k"], test_r2_mats["derived_names"]
    )
    Y_test = test_r2_mats["Y"]

    if args.dry_run:
        oof_splits = [sp[:200] for sp in oof_splits]
        test_sub_idx = np.arange(min(256, len(test_df)))
        print("[DRY-RUN] Subsampled to 200 OOF samples/fold & 256 test samples.")
    else:
        test_sub_idx = np.arange(len(test_df))

    # 5) Collect OOF R2 raw logits (each fold runs ONLY on its held-out val_idx)
    #    AND collect 5-fold Hold-out Test R2 raw logits (each fold runs on test_sub_idx)
    oof_r2_logits = np.full((n_tv, n_tasks), np.nan, dtype=np.float32)
    test_r2_fold_logits = np.zeros((5, len(test_sub_idx), n_tasks), dtype=np.float32)

    for f_i, fold in enumerate(range(1, 6)):
        t_f = time.time()
        val_idx = oof_splits[f_i]
        ckpt_path = os.path.join(args.model_dir, f"debiased_cross_attn_v4_3_fold{fold}.pth")
        model, d_cards, c_cards = build_fold_model(model_cls, ckpt_path, tv_r2_mats, run_cfg, device)
        meta = load_fold_meta(args.model_dir, fold)

        # (a) OOF Validation split inference
        std_val = standardize_subset(tv_r2_mats, val_idx, meta, d_cards, c_cards, clip_v=clip_v)
        lg_val = predict_logits_subset(model, ecg_mmap, tv_npy_idx[val_idx], std_val, device=device, batch_size=args.batch_size)
        oof_r2_logits[val_idx] = lg_val

        # (b) Hold-out Test inference
        std_te = standardize_subset(test_r2_mats, test_sub_idx, meta, d_cards, c_cards, clip_v=clip_v)
        lg_te = predict_logits_subset(model, ecg_mmap, test_npy_idx[test_sub_idx], std_te, device=device, batch_size=args.batch_size)
        test_r2_fold_logits[f_i] = lg_te

        print(f"  [Fold {fold}/5] OOF val n={len(val_idx):,} + Test n={len(test_sub_idx):,} done ({time.time() - t_f:.1f}s)")
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # Keep only rows evaluated in OOF (all rows in full run, 1000 rows in dry_run)
    oof_eval_mask = np.all(np.isfinite(oof_r2_logits), axis=1)
    Y_oof_eval = Y_tv[oof_eval_mask]
    lg_oof_eval = oof_r2_logits[oof_eval_mask]
    print(f"\n[INFO] Fitting OOF Missing-Vitals calibrator on N_oof = {len(Y_oof_eval):,} patients...")

    # 6) Fit Intercept-Only (primary) and 2-Parameter (diagnostic) calibrators strictly on OOF
    nv_biases_1p, delta_b_1p = fit_intercept_only_calibrator(Y_oof_eval, lg_oof_eval, final_temps, final_biases)
    nv_temps_2p, nv_biases_2p = fit_2param_calibrator(Y_oof_eval, lg_oof_eval, final_temps, final_biases)

    if args.use_2param:
        deploy_nv_temps = nv_temps_2p
        deploy_nv_biases = nv_biases_2p
        cal_mode_label = "2param_temp_and_bias"
    else:
        deploy_nv_temps = final_temps.copy()
        deploy_nv_biases = nv_biases_1p.copy()
        cal_mode_label = "intercept_only_fixed_T"

    # Compute OOF calibrated probabilities under No-Vitals mode + refit 24h Composite Calibrator
    oof_probs_nv_cal = apply_logit_calibrator(lg_oof_eval, deploy_nv_temps, deploy_nv_biases, enforce_monotonicity=True)
    Y_comp_oof = compute_composite_binary_label(Y_oof_eval, indices=ACUTE_COMPOSITE_INDICES)
    raw_union_nv_oof = compute_composite_raw_union(oof_probs_nv_cal, indices=ACUTE_COMPOSITE_INDICES)
    nv_comp_temp, nv_comp_bias = fit_composite_calibrator(Y_comp_oof, raw_union_nv_oof)
    oof_comp_nv_probs = apply_composite_calibrator(oof_probs_nv_cal, nv_comp_temp, nv_comp_bias, indices=ACUTE_COMPOSITE_INDICES)

    nv_oof_comp_sorted = np.sort(oof_comp_nv_probs[np.isfinite(oof_comp_nv_probs)]).astype(np.float32)
    nv_oof_task_sorted = np.sort(np.nan_to_num(oof_probs_nv_cal, nan=0.0), axis=0).astype(np.float32)

    print(f"[INFO] Active mode: `{cal_mode_label}` | Composite Calibrator: T={nv_comp_temp:.4f}, b={nv_comp_bias:+.4f}")

    # 7) Evaluate on independent Hold-out Test Set (matching app_prehospital_cdss_v4_3 prob-space ensemble!)
    def _ens_prob_space(fold_lg, temps, biases):
        fp = np.stack([apply_logit_calibrator(fold_lg[k], temps, biases, enforce_monotonicity=True) for k in range(5)], axis=0)
        return apply_clinical_monotonicity(np.mean(fp, axis=0))

    test_r2_before = _ens_prob_space(test_r2_fold_logits, final_temps, final_biases)
    test_r2_after_1p = _ens_prob_space(test_r2_fold_logits, final_temps, nv_biases_1p)
    test_r2_after_2p = _ens_prob_space(test_r2_fold_logits, nv_temps_2p, nv_biases_2p)
    test_r2_deploy = test_r2_after_2p if args.use_2param else test_r2_after_1p
    test_r0_ref = ref_test_probs_cal[test_sub_idx] if ref_test_probs_cal is not None else None
    Y_te_sub = Y_test[test_sub_idx]

    val_rows = []
    for k, t_name in enumerate(CANONICAL_15_TASKS):
        yt = Y_te_sub[:, k]
        valid = np.isfinite(yt)
        yk = yt[valid].astype(np.int32)
        prev = float(yk.mean()) if len(yk) > 0 else np.nan
        thr_dca = 1.0 / TASK_DCA_RED_NNA[k]

        def _eval_one(yp_all):
            if yp_all is None or len(yk) == 0 or len(np.unique(yk)) < 2:
                return dict(auc=np.nan, pr=np.nan, brier=np.nan, ece=np.nan, mp=np.nan, ratio=np.nan, alert=np.nan, sens=np.nan, ppv=np.nan, fp=0, nb=np.nan)
            yp = np.clip(yp_all[valid].astype(np.float64), 1e-7, 1.0 - 1e-7)
            pred = (yp >= thr_dca).astype(np.int32)
            tp = int(((pred == 1) & (yk == 1)).sum())
            fp = int(((pred == 1) & (yk == 0)).sum())
            nb = (tp / len(yk)) - (fp / len(yk)) * (thr_dca / (1.0 - thr_dca))
            return dict(
                auc=float(roc_auc_score(yk, yp)),
                pr=float(average_precision_score(yk, yp)),
                brier=float(brier_score_loss(yk, yp)),
                ece=compute_ece(yk, yp, n_bins=15),
                mp=float(yp.mean()),
                ratio=float(yp.mean() / prev) if prev > 0 else np.nan,
                alert=float(pred.mean() * 100.0),
                sens=float(tp / max(1, yk.sum()) * 100.0),
                ppv=float(tp / max(1, tp + fp) * 100.0) if (tp + fp) > 0 else 0.0,
                fp=fp,
                nb=float(nb * 1000.0),
            )

        m_r0 = _eval_one(test_r0_ref[:, k] if test_r0_ref is not None else None)
        m_bef = _eval_one(test_r2_before[:, k])
        m_aft = _eval_one(test_r2_deploy[:, k])
        m_2p = _eval_one(test_r2_after_2p[:, k])

        val_rows.append({
            "task_id": f"Task_{k+1:02d}",
            "task_name": t_name,
            "prevalence": prev,
            "dca_red_thr": thr_dca,
            "base_temp": float(final_temps[k]),
            "base_bias": float(final_biases[k]),
            "novitals_temp": float(deploy_nv_temps[k]),
            "novitals_bias": float(deploy_nv_biases[k]),
            "delta_bias_oof": float(delta_b_1p[k]),
            "R0_ratio_prev": m_r0["ratio"],
            "R2_before_ratio_prev": m_bef["ratio"],
            "R2_after_ratio_prev": m_aft["ratio"],
            "R0_ece": m_r0["ece"],
            "R2_before_ece": m_bef["ece"],
            "R2_after_ece": m_aft["ece"],
            "R2_2param_ece": m_2p["ece"],
            "R0_brier": m_r0["brier"],
            "R2_before_brier": m_bef["brier"],
            "R2_after_brier": m_aft["brier"],
            "R2_before_auc": m_bef["auc"],
            "R2_after_auc": m_aft["auc"],
            "R2_before_pr": m_bef["pr"],
            "R2_after_pr": m_aft["pr"],
            "R0_dca_alert_pct": m_r0["alert"],
            "R2_before_dca_alert_pct": m_bef["alert"],
            "R2_after_dca_alert_pct": m_aft["alert"],
            "R0_dca_ppv_pct": m_r0["ppv"],
            "R2_before_dca_ppv_pct": m_bef["ppv"],
            "R2_after_dca_ppv_pct": m_aft["ppv"],
            "R0_dca_fp": m_r0["fp"],
            "R2_before_dca_fp": m_bef["fp"],
            "R2_after_dca_fp": m_aft["fp"],
            "R0_dca_nb_1000": m_r0["nb"],
            "R2_before_dca_nb_1000": m_bef["nb"],
            "R2_after_dca_nb_1000": m_aft["nb"],
        })

    val_df = pd.DataFrame(val_rows)
    macro = {"task_id": "MACRO", "task_name": "MACRO_MEAN_15_TASKS"}
    for col in val_df.columns:
        if col not in ("task_id", "task_name"):
            macro[col] = float(val_df[col].mean(skipna=True))
    val_df = pd.concat([val_df, pd.DataFrame([macro])], ignore_index=True)

    # 8) Export artifacts (skip overwriting production files during --dry_run)
    suffix = "_dryrun" if args.dry_run else ""
    out_csv = os.path.join(args.out_stress_dir, f"v4_3_novitals_oof_recal_validation{suffix}.csv")
    val_df.to_csv(out_csv, index=False, float_format="%.6f")
    print(f"\n[SAVED] Hold-out Validation CSV : {out_csv}")

    out_npz = os.path.join(args.model_dir, f"novitals_calibrator_v4_3{suffix}.npz")
    out_json = os.path.join(args.model_dir, f"novitals_calibrator_v4_3{suffix}.json")

    np.savez_compressed(
        out_npz,
        model_version=np.array("v4.3"),
        cal_mode=np.array(cal_mode_label),
        dae_sha256=np.array(dae_sha256),
        n_oof_fitted=np.array(int(len(Y_oof_eval))),
        mask_glucose=np.array(bool(args.mask_glucose)),
        novitals_temps=deploy_nv_temps.astype(np.float32),
        novitals_biases=deploy_nv_biases.astype(np.float32),
        delta_biases_1p=delta_b_1p.astype(np.float32),
        novitals_biases_1p=nv_biases_1p.astype(np.float32),
        novitals_temps_2p=nv_temps_2p.astype(np.float32),
        novitals_biases_2p=nv_biases_2p.astype(np.float32),
        novitals_comp_temp=np.array(float(nv_comp_temp), dtype=np.float32),
        novitals_comp_bias=np.array(float(nv_comp_bias), dtype=np.float32),
        novitals_oof_comp_sorted=nv_oof_comp_sorted,
        novitals_oof_task_sorted=nv_oof_task_sorted,
        test_novitals_probs_cal=test_r2_deploy.astype(np.float32),
    )

    meta_json = {
        "model_version": "v4.3",
        "cal_mode": cal_mode_label,
        "dae_sha256": dae_sha256,
        "n_oof_fitted": int(len(Y_oof_eval)),
        "mask_glucose": bool(args.mask_glucose),
        "novitals_comp_temp": round(float(nv_comp_temp), 6),
        "novitals_comp_bias": round(float(nv_comp_bias), 6),
        "task_names": CANONICAL_15_TASKS,
        "base_temps": [round(float(x), 5) for x in final_temps],
        "base_biases": [round(float(x), 5) for x in final_biases],
        "novitals_temps": [round(float(x), 5) for x in deploy_nv_temps],
        "novitals_biases": [round(float(x), 5) for x in deploy_nv_biases],
        "delta_biases_oof": [round(float(x), 5) for x in delta_b_1p],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta_json, f, indent=2, ensure_ascii=False)

    print(f"[SAVED] Deployment Calibrator NPZ  : {out_npz}")
    print(f"[SAVED] Deployment Calibrator JSON : {out_json}")

    # 9) Executive Console Report
    disp = [
        "task_id", "delta_bias_oof",
        "R0_ratio_prev", "R2_before_ratio_prev", "R2_after_ratio_prev",
        "R0_ece", "R2_before_ece", "R2_after_ece",
        "R2_before_dca_alert_pct", "R2_after_dca_alert_pct",
        "R2_before_dca_nb_1000", "R2_after_dca_nb_1000",
    ]
    print("\n============== v4.3 OOF MISSING-VITALS RECALIBRATION AUDIT ==============")
    print(val_df[disp].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=========================================================================")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
