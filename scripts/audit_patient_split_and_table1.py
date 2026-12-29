#!/usr/bin/env python3
"""
Pre-hospital Multimodal ECG (v4.3) — Patient-Level Split & Table 1 Audit Script
===============================================================================
用途：
1. 驗證 TrainVal / Hold-out Test 與 5-Fold 的病人層級 (subject_id) 零重疊，並印出
   可直接填入論文 Section 2.1 的獨立病人數與紀錄數。
2. 計算 15 項惡化任務 (T01–T15) 與 24h Core Acute Composite 的有效樣本數、NaN 遮罩率、
   陽性數 Event n 與盛行率 (%)，以及各折罕見事件分佈。
3. （選用）若提供 Hold-out Test 預測檔，自動計算 1,000 次 Bootstrap 95% CI
   （同時支援 Record-level Stratified 與 Patient-clustered 兩種口徑）、PR-AUC、
   Fold Lift、Pred/True、15-bin Adap-ECE、Brier Score 與 BSS，並直接輸出 LaTeX Table 1。
4. （選用）若提供 DAE 預訓練索引/病人清單，驗證其與 Hold-out Test 零病人重疊。

使用範例：
  # 情境 A：只查看資料檔內的切分與 15 項 Event n (%)（若資料檔已含 split/fold 欄位或另外提供索引）
  python audit_patient_split_and_table1.py --data /path/to/mds_ed.csv

  # 情境 B：指定已存檔的 trainval/test 索引（支援 .npy / .npz / .csv / .json / .parquet）
  python audit_patient_split_and_table1.py \
      --data /path/to/mds_ed.csv \
      --split-file /path/to/splits.npz

  # 情境 C：同時載入 v4.3 Hold-out Test 預測結果，一鍵算出 95% CI 與 LaTeX Table 1
  python audit_patient_split_and_table1.py \
      --data /path/to/mds_ed.csv \
      --split-file /path/to/splits.npz \
      --preds /path/to/v43_test_preds.npz \
      --bootstrap-mode both \
      --n-boot 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# =============================================================================
# 1. 預設路徑與設定（也可直接改這裡，不用每次打命令列參數）
# =============================================================================
DEFAULT_CONFIG = {
    "data_path": "",          # e.g., "/path/to/mimic_mds_ed/mds_ed.csv"
    "split_file": "",         # 選填: 儲存 trainval_idx / test_idx / fold_ids 的 .npz/.csv/.json
    "preds_path": "",         # 選填: Hold-out test 預測機率檔 (.npz/.npy/.csv/.parquet)
    "dae_ids_path": "",       # 選填: DAE 預訓練用的 subject_id 或 row index 檔，驗證零洩漏
    "subject_col": "",        # 留空會自動偵測 (subject_id / patient_id)
    "visit_col": "",          # 留空會自動偵測 (stay_id / ed_stay_id / hadm_id)
    "split_col": "",          # 若 data_path 內已有 split 欄 (如 train/val/test)，留空自動偵測
    "fold_col": "",           # 若 data_path 內已有 fold 欄 (0..4 / -1)，留空自動偵測
    "random_state": 42,
    "n_splits": 5,
    "test_fold_index": 0,     # 若用 5-fold StratifiedGroupKFold 切出 80/20 時的測試折編號
    "n_boot": 1000,
    "bootstrap_mode": "both", # "record" | "patient" | "both"
    "ece_bins": 15,
}

TASKS_15: List[Tuple[str, str, str]] = [
    ("T01", "deterioration_severe_hypoxemia",       "Severe hypoxemia"),
    ("T02", "deterioration_ecmo",                   "ECMO"),
    ("T03", "deterioration_vasopressors",           "Vasopressors"),
    ("T04", "deterioration_inotropes",              "Inotropes"),
    ("T05", "deterioration_mechanical_ventilation", "Mechanical ventilation"),
    ("T06", "deterioration_cardiac_arrest",         "Cardiac arrest"),
    ("T07", "deterioration_icu_24h",                "ICU within 24\\,h"),
    ("T08", "deterioration_icu_stay",               "ICU stay overall"),
    ("T09", "deterioration_mortality_1d",           "Mortality (1\\,d)"),
    ("T10", "deterioration_mortality_7d",           "Mortality (7\\,d)"),
    ("T11", "deterioration_mortality_28d",          "Mortality (28\\,d)"),
    ("T12", "deterioration_mortality_90d",          "Mortality (90\\,d)"),
    ("T13", "deterioration_mortality_180d",         "Mortality (180\\,d)"),
    ("T14", "deterioration_mortality_365d",         "Mortality (365\\,d)"),
    ("T15", "deterioration_mortality_stay",         "Mortality (in-stay)"),
]

ACUTE_8_COLS = [
    "deterioration_severe_hypoxemia",
    "deterioration_ecmo",
    "deterioration_vasopressors",
    "deterioration_inotropes",
    "deterioration_mechanical_ventilation",
    "deterioration_cardiac_arrest",
    "deterioration_icu_24h",
    "deterioration_mortality_1d",
]


# =============================================================================
# 2. 輔助載入與自動偵測函式
# =============================================================================
def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到檔案: {p}")
    ext = p.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(p, low_memory=False)
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(p)
    if ext == ".feather":
        return pd.read_feather(p)
    if ext in (".pkl", ".pickle"):
        return pd.read_pickle(p)
    raise ValueError(f"不支援的表格格式: {ext}")


def detect_column(df: pd.DataFrame, user_col: str, candidates: List[str], required: bool = False) -> Optional[str]:
    if user_col:
        if user_col in df.columns:
            return user_col
        raise KeyError(f"指定的欄位 '{user_col}' 不在資料表中。可用欄位前 20 個: {list(df.columns[:20])}")
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"無法自動偵測欄位（候選: {candidates}）。請用參數明確指定。")
    return None


def resolve_task_columns(df: pd.DataFrame) -> Dict[str, str]:
    """將 T01..T15 對應到資料表中的實際欄位名稱（支援有/無 deterioration_ 前綴）。"""
    resolved = {}
    lower_map = {c.lower(): c for c in df.columns}
    for code, full_name, _ in TASKS_15:
        short_name = full_name.replace("deterioration_", "")
        if full_name.lower() in lower_map:
            resolved[code] = lower_map[full_name.lower()]
        elif short_name.lower() in lower_map:
            resolved[code] = lower_map[short_name.lower()]
        else:
            raise KeyError(f"資料表缺少任務欄位 {code}: '{full_name}' (或 '{short_name}')")
    return resolved


def compute_rarest_positive_strat_label(df: pd.DataFrame, task_col_map: Dict[str, str]) -> np.ndarray:
    """
    為每筆紀錄（或每位病人）產生「最罕見陽性事件」分層標籤：
    0 代表全部 15 項皆非陽性；1..15 對應陽性事件中全體盛行率最低者。
    """
    cols = [task_col_map[code] for code, _, _ in TASKS_15]
    y_mat = df[cols].to_numpy(dtype=np.float64)
    pos_counts = np.nansum(y_mat == 1.0, axis=0)
    # 依陽性數由少到多排序（最罕見優先）
    rarity_order = np.argsort(pos_counts)
    strat = np.zeros(len(df), dtype=np.int64)
    for rank, col_idx in enumerate(rarity_order, start=1):
        mask = (y_mat[:, col_idx] == 1.0) & (strat == 0)
        strat[mask] = rank
    return strat


def build_24h_composite_label(df: pd.DataFrame, task_col_map: Dict[str, str]) -> np.ndarray:
    """
    依論文 Section 2.1 定義建立 8-task 24-hour Core Acute Composite：
    - T01..T07 與 T09 任一為 1 -> 1.0
    - 非陽性者，僅當關鍵時間戳任務 (T07 或 T09) 為 NaN 時標為 NaN；
      保留輕症快速離院導致 T01 為 NaN 的紀錄作為 0.0 (陰性)。
    """
    code_list = ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T09"]
    mat = np.column_stack([df[task_col_map[c]].to_numpy(dtype=np.float64) for c in code_list])
    any_pos = np.any(mat == 1.0, axis=1)
    t07_nan = np.isnan(df[task_col_map["T07"]].to_numpy(dtype=np.float64))
    t09_nan = np.isnan(df[task_col_map["T09"]].to_numpy(dtype=np.float64))

    comp = np.zeros(len(df), dtype=np.float64)
    comp[any_pos] = 1.0
    comp[(~any_pos) & (t07_nan | t09_nan)] = np.nan
    return comp


# =============================================================================
# 3. 切分載入或重建邏輯
# =============================================================================
def load_or_build_splits(
    df: pd.DataFrame,
    subject_col: str,
    task_col_map: Dict[str, str],
    split_file: str = "",
    split_col: Optional[str] = None,
    fold_col: Optional[str] = None,
    random_state: int = 42,
    n_splits: int = 5,
    test_fold_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """
    回傳:
      trainval_idx: np.ndarray (int indices into df)
      test_idx:     np.ndarray (int indices into df)
      trainval_folds: Optional[np.ndarray] (與 trainval_idx 等長，值為 0..n_splits-1)
      source_desc:  str (說明切分來源)
    """
    n = len(df)
    all_idx = np.arange(n)

    # 優先 1: 使用者明確提供外部 split_file
    if split_file:
        p = Path(split_file)
        if not p.exists():
            raise FileNotFoundError(f"找不到 split_file: {p}")
        ext = p.suffix.lower()
        if ext == ".npz":
            z = np.load(p, allow_pickle=True)
            keys = list(z.keys())
            tv_key = next((k for k in ["trainval_idx", "train_val_idx", "dev_idx", "train_idx"] if k in z), None)
            te_key = next((k for k in ["test_idx", "holdout_idx", "hold_out_idx"] if k in z), None)
            if tv_key is None or te_key is None:
                raise KeyError(f".npz 找不到 trainval_idx/test_idx，現有 keys: {keys}")
            trainval_idx = np.asarray(z[tv_key], dtype=np.int64)
            test_idx = np.asarray(z[te_key], dtype=np.int64)
            fold_key = next((k for k in ["trainval_folds", "folds", "fold_ids", "cv_folds"] if k in z), None)
            tv_folds = np.asarray(z[fold_key]) if fold_key is not None else None
            if tv_folds is not None and len(tv_folds) == n:
                tv_folds = tv_folds[trainval_idx]
            return trainval_idx, test_idx, tv_folds, f"外部 NPZ 檔 ({p.name})"

        elif ext == ".json":
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if "test_idx" in obj and ("trainval_idx" in obj or "train_idx" in obj):
                tv_idx = np.asarray(obj.get("trainval_idx", obj.get("train_idx")), dtype=np.int64)
                te_idx = np.asarray(obj["test_idx"], dtype=np.int64)
                tv_folds = np.asarray(obj["trainval_folds"]) if "trainval_folds" in obj else None
                return tv_idx, te_idx, tv_folds, f"外部 JSON 索引 ({p.name})"
            if "test_subject_ids" in obj:
                te_subs = set(obj["test_subject_ids"])
                is_test = df[subject_col].isin(te_subs).to_numpy()
                return all_idx[~is_test], all_idx[is_test], None, f"外部 JSON 病人清單 ({p.name})"
            raise KeyError(f"無法解析 JSON 切分格式，現有 keys: {list(obj.keys())}")

        elif ext in (".csv", ".parquet", ".pq"):
            sdf = load_table(str(p))
            if len(sdf) == n:
                s_col = detect_column(sdf, "", ["split", "dataset", "set", "partition"])
                f_col = detect_column(sdf, "", ["fold", "cv_fold", "strat_fold"])
                if s_col is not None:
                    vals = sdf[s_col].astype(str).str.lower()
                    is_test = vals.isin(["test", "holdout", "hold_out", "hold-out"]).to_numpy()
                    tv_idx = all_idx[~is_test]
                    te_idx = all_idx[is_test]
                    tv_folds = sdf.loc[~is_test, f_col].to_numpy() if f_col is not None else None
                    return tv_idx, te_idx, tv_folds, f"外部表格 ({p.name}, col={s_col})"
            raise ValueError(f"無法解析外部切分表 {p.name}（行數 {len(sdf)} vs 資料表 {n}）")

    # 優先 2: 資料表本身已有 split / fold 欄位
    if split_col is not None:
        vals = df[split_col].astype(str).str.lower()
        is_test = vals.isin(["test", "holdout", "hold_out", "hold-out"]).to_numpy()
        if is_test.any() and (~is_test).any():
            tv_idx = all_idx[~is_test]
            te_idx = all_idx[is_test]
            tv_folds = df.loc[~is_test, fold_col].to_numpy() if fold_col is not None else None
            return tv_idx, te_idx, tv_folds, f"資料表內建欄位 ({split_col})"

    if fold_col is not None:
        fvals = df[fold_col].to_numpy()
        # 常見慣例：fold == -1 或 fold == 10 或字串 'test' 為測試集
        is_test = (pd.Series(fvals).astype(str).str.lower().isin(["-1", "test", "holdout"])).to_numpy()
        if is_test.any() and (~is_test).any():
            tv_idx = all_idx[~is_test]
            te_idx = all_idx[is_test]
            return tv_idx, te_idx, fvals[~is_test], f"資料表內建 Fold 欄位 ({fold_col})"

    # 優先 3: 依論文方法以 StratifiedGroupKFold (80/20 + 5-fold, random_state=42) 重建
    print("\n[提示] 未偵測到已存切分檔或內建 split 欄位，將依論文設定以 StratifiedGroupKFold(5, random_state=42) 重建 80/20 與 5-fold。")
    print("       ※ 若你實際訓練時的 80/20 切分有固定存檔，強烈建議加上 --split-file 以 100% 對齊 103,161 / 25,896！\n")
    groups = df[subject_col].to_numpy()
    strat_y = compute_rarest_positive_strat_label(df, task_col_map)

    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    outer_splits = list(outer_sgkf.split(all_idx, strat_y, groups))
    trainval_idx, test_idx = outer_splits[test_fold_index]

    inner_sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    tv_folds = np.full(len(trainval_idx), -1, dtype=np.int64)
    tv_strat_y = strat_y[trainval_idx]
    tv_groups = groups[trainval_idx]
    for f_i, (_, val_rel) in enumerate(inner_sgkf.split(trainval_idx, tv_strat_y, tv_groups)):
        tv_folds[val_rel] = f_i

    return trainval_idx, test_idx, tv_folds, f"程式重建 StratifiedGroupKFold (seed={random_state}, test_fold={test_fold_index})"


# =============================================================================
# 4. 指標與 Bootstrap 95% CI 計算
# =============================================================================
def adaptive_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """15-bin 等人數自適應 ECE（回傳比例，例如 0.00427 代表 0.427%）。"""
    order = np.argsort(y_prob)
    y_t = y_true[order]
    y_p = y_prob[order]
    bins = np.array_split(np.arange(len(y_t)), n_bins)
    ece = 0.0
    n = len(y_t)
    for b in bins:
        if len(b) == 0:
            continue
        ece += (len(b) / n) * abs(float(np.mean(y_t[b])) - float(np.mean(y_p[b])))
    return float(ece)


def bootstrap_auc_pr_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subject_ids: np.ndarray,
    n_boot: int = 1000,
    mode: str = "record",
    seed: int = 42,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    計算 ROC-AUC 與 PR-AUC (Average Precision) 的 95% 百分位信賴區間。
    - mode == "record":  分層紀錄層級重抽 (stratified record-level bootstrap)
    - mode == "patient": 病人群聚重抽 (patient-clustered bootstrap)
    """
    rng = np.random.default_rng(seed)
    aucs, prs = [], []

    if mode == "record":
        pos_idx = np.where(y_true == 1)[0]
        neg_idx = np.where(y_true == 0)[0]
        n_pos, n_neg = len(pos_idx), len(neg_idx)
        for _ in range(n_boot):
            b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
            b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
            idx = np.concatenate([b_pos, b_neg])
            yt, yp = y_true[idx], y_prob[idx]
            aucs.append(roc_auc_score(yt, yp))
            prs.append(average_precision_score(yt, yp))

    elif mode == "patient":
        # 預先依病人 ID 聚合對應的列索引以加速群聚重抽
        df_tmp = pd.DataFrame({"sid": subject_ids, "idx": np.arange(len(y_true))})
        grouped_idx = [g["idx"].to_numpy() for _, g in df_tmp.groupby("sid", sort=False)]
        n_pat = len(grouped_idx)
        for _ in range(n_boot):
            chosen_pats = rng.integers(0, n_pat, size=n_pat)
            idx = np.concatenate([grouped_idx[i] for i in chosen_pats])
            yt = y_true[idx]
            if yt.min() == yt.max():
                continue
            yp = y_prob[idx]
            aucs.append(roc_auc_score(yt, yp))
            prs.append(average_precision_score(yt, yp))
    else:
        raise ValueError(f"不支援的 bootstrap mode: {mode}")

    auc_ci = (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))
    pr_ci = (float(np.percentile(prs, 2.5)), float(np.percentile(prs, 97.5)))
    return auc_ci, pr_ci


def load_predictions(preds_path: str, n_test: int) -> np.ndarray:
    """
    載入 Hold-out Test 預測機率，回傳 shape = (n_test, 15) 的 float64 陣列。
    支援 .npy / .npz / .csv / .parquet。
    """
    p = Path(preds_path)
    if not p.exists():
        raise FileNotFoundError(f"找不到預測檔: {p}")
    ext = p.suffix.lower()

    if ext == ".npy":
        arr = np.load(p)
    elif ext == ".npz":
        z = np.load(p, allow_pickle=True)
        cand = next((k for k in ["test_probs", "probs", "y_prob", "y_pred", "preds", "prob"] if k in z), None)
        if cand is None:
            raise KeyError(f".npz 找不到預測矩陣，現有 keys: {list(z.keys())}")
        arr = z[cand]
    elif ext in (".csv", ".parquet", ".pq"):
        pdf = load_table(str(p))
        cols = []
        lower_map = {c.lower(): c for c in pdf.columns}
        for code, full_name, _ in TASKS_15:
            short_name = full_name.replace("deterioration_", "")
            matched = next(
                (lower_map[c] for c in [full_name.lower(), f"prob_{full_name}".lower(),
                                        f"pred_{full_name}".lower(), short_name.lower(),
                                        f"prob_{short_name}".lower(), code.lower()]
                 if c in lower_map),
                None,
            )
            if matched is None:
                raise KeyError(f"預測表找不到 {code} ({full_name}) 欄位")
            cols.append(matched)
        arr = pdf[cols].to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"不支援的預測檔格式: {ext}")

    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape[0] != n_test or arr.shape[1] < 15:
        raise ValueError(f"預測矩陣維度 {arr.shape} 與 Hold-out Test ({n_test}, 15) 不符！")
    return arr[:, :15]


# =============================================================================
# 5. DAE 預訓練防洩漏檢核（選用）
# =============================================================================
def audit_dae_leakage(dae_ids_path: str, df: pd.DataFrame, subject_col: str, test_subjects: set) -> None:
    p = Path(dae_ids_path)
    if not p.exists():
        print(f"[警告] 找不到 DAE 檔案: {p}")
        return
    ext = p.suffix.lower()
    if ext == ".npy":
        raw = np.load(p, allow_pickle=True)
    elif ext == ".npz":
        z = np.load(p, allow_pickle=True)
        first_k = list(z.keys())[0]
        raw = z[first_k]
    elif ext in (".csv", ".parquet", ".pq"):
        ddf = load_table(str(p))
        sc = detect_column(ddf, "", [subject_col, "subject_id", "patient_id", "row_idx", "idx"], required=True)
        raw = ddf[sc].to_numpy()
    elif ext == ".json":
        with open(p, "r", encoding="utf-8") as f:
            raw = np.asarray(json.load(f))
    else:
        raise ValueError(f"不支援的 DAE 清單格式: {ext}")

    all_subs = set(df[subject_col].unique())
    raw_set = set(raw.tolist())
    # 判斷內容是 subject_id 還是 row index
    if len(raw_set & all_subs) > 0:
        dae_subs = raw_set
        kind = "subject_id"
    else:
        dae_subs = set(df.iloc[np.asarray(raw, dtype=np.int64)][subject_col].unique())
        kind = "row_idx -> subject_id"

    overlap = dae_subs & test_subjects
    print("=" * 92)
    print(f"🔒 [DAE 預訓練防洩漏檢核] 來源: {p.name} ({kind})")
    print(f"   DAE 預訓練獨立病人數 : {len(dae_subs):,}")
    print(f"   與 Hold-out Test 重疊: {len(overlap):,} 位病人 -> {'✅ 零洩漏 (PASS)' if len(overlap) == 0 else '❌ 發現重疊 (FAIL)!'}")
    print("=" * 92)


# =============================================================================
# 6. 主程式流程
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Audit patient-level splits, 15-task prevalence, and Table 1 95% CIs.")
    parser.add_argument("--data", default=DEFAULT_CONFIG["data_path"], help="mds_ed.csv 或 .parquet 路徑")
    parser.add_argument("--split-file", default=DEFAULT_CONFIG["split_file"], help="已存切分檔 (.npz/.csv/.json)")
    parser.add_argument("--preds", default=DEFAULT_CONFIG["preds_path"], help="Hold-out test 預測檔 (.npz/.npy/.csv)")
    parser.add_argument("--dae-ids", default=DEFAULT_CONFIG["dae_ids_path"], help="DAE 預訓練病人/索引清單（驗證零洩漏）")
    parser.add_argument("--subject-col", default=DEFAULT_CONFIG["subject_col"], help="病人 ID 欄位名")
    parser.add_argument("--visit-col", default=DEFAULT_CONFIG["visit_col"], help="就診 ID 欄位名")
    parser.add_argument("--split-col", default=DEFAULT_CONFIG["split_col"], help="內建 split 欄位名")
    parser.add_argument("--fold-col", default=DEFAULT_CONFIG["fold_col"], help="內建 fold 欄位名")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["random_state"], help="隨機種子 (預設 42)")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_CONFIG["n_boot"], help="Bootstrap 次數 (預設 1000)")
    parser.add_argument("--bootstrap-mode", choices=["record", "patient", "both"], default=DEFAULT_CONFIG["bootstrap_mode"])
    parser.add_argument("--ece-bins", type=int, default=DEFAULT_CONFIG["ece_bins"], help="Adap-ECE 分箱數 (預設 15)")
    args = parser.parse_args()

    if not args.data:
        print("請透過 --data 指定 mds_ed.csv / .parquet 路徑，或在程式頂端 DEFAULT_CONFIG['data_path'] 填入路徑。")
        sys.exit(1)

    df = load_table(args.data)
    subject_col = detect_column(df, args.subject_col, ["subject_id", "patient_id", "pat_id"], required=True)
    visit_col = detect_column(df, args.visit_col, ["stay_id", "ed_stay_id", "hadm_id", "visit_id"], required=False)
    split_col = detect_column(df, args.split_col, ["split", "dataset", "partition"], required=False)
    fold_col = detect_column(df, args.fold_col, ["fold", "cv_fold", "strat_fold"], required=False)
    task_col_map = resolve_task_columns(df)

    trainval_idx, test_idx, tv_folds, split_src = load_or_build_splits(
        df=df,
        subject_col=subject_col,
        task_col_map=task_col_map,
        split_file=args.split_file,
        split_col=split_col,
        fold_col=fold_col,
        random_state=args.seed,
        n_splits=5,
        test_fold_index=DEFAULT_CONFIG["test_fold_index"],
    )

    df_tv = df.iloc[trainval_idx]
    df_te = df.iloc[test_idx]

    all_subs = set(df[subject_col].unique())
    tv_subs = set(df_tv[subject_col].unique())
    te_subs = set(df_te[subject_col].unique())
    overlap_tv_te = tv_subs & te_subs

    # -------------------------------------------------------------------------
    # A. 病人層級切分總覽（對應論文 Section 2.1）
    # -------------------------------------------------------------------------
    print("\n" + "=" * 92)
    print(f"📋 SECTION 2.1 — PATIENT-LEVEL SPLIT AUDIT  (來源: {split_src})")
    print("=" * 92)
    visit_str = f" | 獨立就診數 ({visit_col}): {df[visit_col].nunique():,}" if visit_col else ""
    print(f"全資料集 (Total)    : {len(df):>8,} 筆紀錄 | {len(all_subs):>7,} 位獨立病人 (平均 {len(df)/len(all_subs):.2f} 筆/人){visit_str}")
    print(f"開發集   (TrainVal) : {len(df_tv):>8,} 筆紀錄 ({len(df_tv)/len(df)*100:5.2f}%) | {len(tv_subs):>7,} 位獨立病人 ({len(tv_subs)/len(all_subs)*100:5.2f}%)")
    print(f"測試集   (Hold-out) : {len(df_te):>8,} 筆紀錄 ({len(df_te)/len(df)*100:5.2f}%) | {len(te_subs):>7,} 位獨立病人 ({len(te_subs)/len(all_subs)*100:5.2f}%)")
    print(f"TrainVal ∩ Test 重疊: {len(overlap_tv_te)} 位病人 -> {'✅ ZERO OVERLAP (PASS)' if len(overlap_tv_te) == 0 else '❌ LEAKAGE DETECTED!'}")

    if len(df_tv) != 103161 or len(df_te) != 25896:
        print(f"  [注意] 目前紀錄數 ({len(df_tv):,} / {len(df_te):,}) 與論文手稿 (103,161 / 25,896) 略有差異，")
        print("         若想完全對齊原實驗切分，請以 --split-file 傳入原始儲存的索引檔。")

    if tv_folds is not None:
        uniq_folds = sorted(pd.unique(tv_folds))
        fold_sub_sets = {}
        print("\n--- TrainVal 內 5-Fold 病人分佈 ---")
        for f_id in uniq_folds:
            f_mask = (tv_folds == f_id)
            f_subs = set(df_tv.iloc[f_mask][subject_col].unique())
            fold_sub_sets[f_id] = f_subs
            print(f"  Fold {f_id}: {int(f_mask.sum()):>7,} 筆紀錄 | {len(f_subs):>6,} 位獨立病人")
        max_pair_ov = 0
        for i_idx in range(len(uniq_folds)):
            for j_idx in range(i_idx + 1, len(uniq_folds)):
                ov = len(fold_sub_sets[uniq_folds[i_idx]] & fold_sub_sets[uniq_folds[j_idx]])
                max_pair_ov = max(max_pair_ov, ov)
        print(f"  跨折兩兩病人重疊上限: {max_pair_ov} -> {'✅ ZERO FOLD OVERLAP (PASS)' if max_pair_ov == 0 else '❌ FOLD OVERLAP!'}")

    print("\n📌 [可直接貼回論文 Section 2.1 的數據]")
    print(
        f"TrainVal: n = {len(df_tv):,} records ({len(tv_subs):,} unique patients) | "
        f"Hold-out Test: N = {len(df_te):,} records ({len(te_subs):,} unique patients)"
    )

    if args.dae_ids:
        audit_dae_leakage(args.dae_ids, df, subject_col, te_subs)

    # -------------------------------------------------------------------------
    # B. 15 項任務 + 24h Composite 事件數與盛行率（對應 Table 1 Event n (%)）
    # -------------------------------------------------------------------------
    print("\n" + "=" * 114)
    print("📊 TABLE 1 — 15 ENDPOINTS + 24H COMPOSITE EVENT COUNTS & PREVALENCE (Hold-out Test vs. TrainVal)")
    print("=" * 114)
    header = (
        f"{'Task':<5} {'Endpoint':<38} | "
        f"{'Test Valid':>10} {'NaN%':>6} {'Test Pos n (%)':>18} | "
        f"{'TV Pos n (%)':>18}"
    )
    print(header)
    print("-" * 114)

    table1_stats = []
    for code, full_name, display_name in TASKS_15:
        col = task_col_map[code]
        y_te = df_te[col].to_numpy(dtype=np.float64)
        y_tv = df_tv[col].to_numpy(dtype=np.float64)

        te_valid = int(np.sum(~np.isnan(y_te)))
        te_nan_pct = (len(y_te) - te_valid) / len(y_te) * 100.0
        te_pos = int(np.nansum(y_te == 1.0))
        te_prev = te_pos / te_valid * 100.0 if te_valid > 0 else 0.0

        tv_valid = int(np.sum(~np.isnan(y_tv)))
        tv_pos = int(np.nansum(y_tv == 1.0))
        tv_prev = tv_pos / tv_valid * 100.0 if tv_valid > 0 else 0.0

        print(
            f"{code:<5} {full_name:<38} | "
            f"{te_valid:>10,} {te_nan_pct:>5.1f}% {te_pos:>7,} ({te_prev:>6.2f}%) | "
            f"{tv_pos:>7,} ({tv_prev:>6.2f}%)"
        )
        table1_stats.append({
            "code": code,
            "full_name": full_name,
            "display_name": display_name,
            "te_valid": te_valid,
            "te_pos": te_pos,
            "te_prev": te_prev,
            "tv_pos": tv_pos,
            "tv_prev": tv_prev,
        })

    # 24h Core Acute Composite
    comp_te = build_24h_composite_label(df_te, task_col_map)
    comp_tv = build_24h_composite_label(df_tv, task_col_map)
    c_te_valid = int(np.sum(~np.isnan(comp_te)))
    c_te_nan_pct = (len(comp_te) - c_te_valid) / len(comp_te) * 100.0
    c_te_pos = int(np.nansum(comp_te == 1.0))
    c_te_prev = c_te_pos / c_te_valid * 100.0
    c_tv_valid = int(np.sum(~np.isnan(comp_tv)))
    c_tv_pos = int(np.nansum(comp_tv == 1.0))
    c_tv_prev = c_tv_pos / c_tv_valid * 100.0
    print("-" * 114)
    print(
        f"{'COMP':<5} {'24h_core_acute_composite (8 tasks)':<38} | "
        f"{c_te_valid:>10,} {c_te_nan_pct:>5.1f}% {c_te_pos:>7,} ({c_te_prev:>6.2f}%) | "
        f"{c_tv_pos:>7,} ({c_tv_prev:>6.2f}%)"
    )

    # 若有 5-fold，印出各折最罕見任務 (T02, T04, T06, T15) 陽性分佈
    if tv_folds is not None:
        print("\n--- 罕見任務在 TrainVal 5 折內的陽性分佈（確認 StratifiedGroupKFold 平衡度） ---")
        for code in ["T01", "T02", "T04", "T06", "T15"]:
            col = task_col_map[code]
            counts = []
            for f_id in sorted(pd.unique(tv_folds)):
                sub_y = df_tv.iloc[tv_folds == f_id][col].to_numpy(dtype=np.float64)
                counts.append(int(np.nansum(sub_y == 1.0)))
            print(f"  {code} ({col:<38}): per-fold pos = {counts} (sum={sum(counts):,})")

    # -------------------------------------------------------------------------
    # C. 若提供 Hold-out Test 預測檔，計算 95% CI、BSS、Lift 與 LaTeX 輸出
    # -------------------------------------------------------------------------
    if args.preds:
        probs = load_predictions(args.preds, len(df_te))
        te_sub_arr = df_te[subject_col].to_numpy()
        modes = ["record", "patient"] if args.bootstrap_mode == "both" else [args.bootstrap_mode]

        print("\n" + "=" * 126)
        print(f"🎯 HOLD-OUT TEST METRICS & {args.n_boot}-RESAMPLE 95% CI (Bootstrap mode: {args.bootstrap_mode})")
        print("=" * 126)

        latex_rows = []
        for idx_t, item in enumerate(table1_stats):
            code = item["code"]
            col = task_col_map[code]
            y_all = df_te[col].to_numpy(dtype=np.float64)
            valid_mask = ~np.isnan(y_all)
            yt = y_all[valid_mask].astype(np.int64)
            yp = probs[valid_mask, idx_t]
            sids = te_sub_arr[valid_mask]

            auc = float(roc_auc_score(yt, yp))
            pr = float(average_precision_score(yt, yp))
            prev = float(np.mean(yt))
            lift = pr / prev if prev > 0 else np.nan
            pred_true = float(np.mean(yp) / prev) if prev > 0 else np.nan
            ece = adaptive_ece(yt, yp, n_bins=args.ece_bins) * 100.0
            brier = float(brier_score_loss(yt, yp))
            brier_null = prev * (1.0 - prev)
            bss = 1.0 - (brier / brier_null) if brier_null > 0 else np.nan

            ci_texts = []
            primary_ci = None
            for m in modes:
                auc_ci, pr_ci = bootstrap_auc_pr_ci(
                    yt, yp, sids, n_boot=args.n_boot, mode=m, seed=args.seed + idx_t
                )
                ci_texts.append(f"[{m}] AUC CI:({auc_ci[0]:.4f}–{auc_ci[1]:.4f}) PR CI:({pr_ci[0]:.4f}–{pr_ci[1]:.4f})")
                if primary_ci is None:
                    primary_ci = auc_ci

            print(
                f"{code} | Pos:{item['te_pos']:>5,} ({item['te_prev']:>5.2f}%) | "
                f"AUC:{auc:.4f} PR:{pr:.4f} (Lift:{lift:>5.1f}x) | "
                f"P/T:{pred_true:.2f}x ECE:{ece:.2f}% Brier:{brier:.4f} BSS:{bss:+.3f} | "
                + " ; ".join(ci_texts)
            )
            latex_rows.append(
                f"{code} {item['display_name']} & {item['te_pos']:,} ({item['te_prev']:.2f}\\%) & "
                f"{auc:.4f} ({primary_ci[0]:.4f}--{primary_ci[1]:.4f}) & {pr:.4f} ({lift:.1f}$\\times$) & "
                f"{pred_true:.2f}$\\times$ & {ece:.2f} & {bss:+.3f} \\\\"
            )

        print("\n📌 [可直接貼入 LaTeX Table 1 的重點欄位 (Endpoint | Event n (%) | Test AUC (95% CI) | PR (Lift) | Pred/True | ECE | BSS)]")
        for r in latex_rows:
            print(r)
    else:
        print("\n[提示] 如需同步算出各任務 Test AUROC 95% CI（record-level / patient-clustered）與 BSS，")
        print("       請加上參數 --preds /path/to/v43_test_probs.npz 再執行一次。")


if __name__ == "__main__":
    main()
