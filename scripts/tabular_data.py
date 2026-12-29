# ==========================================
# 檔名: tabular_data_v3_trauma.py
# 適用資料集: PhysioNet Multimodal Emergency Benchmark (MDS-ED v1.0.0) - mds_ed.csv
# 更新重點 (v3 - 無洩漏創傷標籤整合版):
#   1. 依據 NTDS 標準從急診端 ICD 代碼 (嚴格限定 ED-only 欄位，如 ed_diag_ed) 建立二元創傷特徵 `clin_is_trauma`，
#      並完全禁用住院/出院後診斷 (ed_diag_hosp / all_diag_hosp / all_diag_all)，避免未來資訊洩漏。
#   2. 嚴格排除非急性外傷雜訊：
#      - ICD-10: 僅納 S00-S99, T07, T14, T20-T28, T30-T32，並排除 7th char 為 D(後續追蹤)/S(後遺症)、
#        T36-T65(中毒)、T80-T88(醫療併發症)。
#      - ICD-9 : 僅納 800-904, 910-959，並排除 905-909(後遺症)、960-995(中毒)、996-999(醫療併發症)。
#   3. 支援三種防洩漏模式 (TRAUMA_SOURCE_MODE):
#      - "ed_icd_only"         : 僅用急診端 ICD (預設，符合標準創傷定義且禁用住院 ICD)
#      - "chiefcomplaint_only" : 僅用檢傷主訴關鍵字 (最嚴格 100% 到院當下無時間洩漏)
#      - "ed_icd_and_cc"       : 急診 ICD 與檢傷主訴交集 (最高精準度，排除隱性/偶然發現外傷)
#   4. 禁止為 `clin_is_trauma` 建立 `_nan` 缺失指示欄，避免產生「缺診斷碼=危急捷徑」的 Shortcut Learning。
#   5. 保留 `is_trauma` 獨立欄位供下游分層評估 (Trauma vs Non-Trauma Subgroup Analysis)，
#      並於打包完成後移除所有原始 ICD / 診斷欄位，杜絕任何洩漏進模型。
#   6. 維持 v2 的零洩漏病患層級 80/20 切分 (StratifiedGroupKFold) 與 1-to-1 npy_index 綁定。
# ==========================================
import ast
import json
import os
import re
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

# --- Configuration ---
DATA_PATH = Path(os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
SEED = 42
INTRODUCE_NAN_COLUMNS = True

# 創傷欄位防洩漏設定
# 可選: "ed_icd_only" | "chiefcomplaint_only" | "ed_icd_and_cc"
TRAUMA_SOURCE_MODE = "ed_icd_only"

# 創傷特徵放入模型哪個分支: "clin_cat" (類別特徵) 或 "clin_cont" (二元數值特徵 0.0/1.0)
# 若下游模型設定為 Clin(Cat:0)，可改為 "clin_cont" 直接併入連續特徵分支
TRAUMA_FEATURE_GROUP = "clin_cat"

# 嚴格鎖定 15 項任務順序 (與下游分組頭、單調性約束 100% 對齊)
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

# --- LEAK-FREE AMBULANCE WHITELIST ---
AMBULANCE_STATIC_PREFIXES = [
    "demographics_age",
    "demographics_gender",
    "demographics_ethnicity",
    "vitals_acuity",
]

AMBULANCE_FIRST_PREFIXES = [
    "vitals_heartrate",
    "vitals_resprate",
    "vitals_o2sat",
    "vitals_sbp",
    "vitals_dbp",
    "vitals_temperature",
    "labvalues_glucose",
]

ETHNICITY_COLS = [
    "demographics_ethnicity_asian",
    "demographics_ethnicity_black/african",
    "demographics_ethnicity_hispanic/latino",
    "demographics_ethnicity_other",
    "demographics_ethnicity_white",
]

# --- NTDS 急性創傷 ICD 正則規則 (嚴格排除中毒、醫療併發症與後遺症) ---
# ICD-10: S00-S99, T07, T14, T20-T28, T30-T32
ICD10_TRAUMA_PREFIX_RE = re.compile(r"^(S\d{2}|T07|T14|T2[0-8]|T3[0-2])", re.IGNORECASE)
# ICD-9 : 800-904, 910-959 (排除 905-909 後遺症、960-995 中毒、996-999 醫療併發症)
ICD9_TRAUMA_PREFIX_RE = re.compile(r"^(8\d{2}|90[0-4]|9[1-5]\d)", re.IGNORECASE)

# 檢傷主訴 (Triage Chief Complaint) 急性創傷關鍵字
TRAUMA_CC_RE = re.compile(
    r"\b(?:"
    r"trauma|fall|fell|mvc|mva|ped\s*struck|pedestrian|motorcycle|bike\s*crash|"
    r"assault|gsw|gunshot|stab|stabbing|laceration|lac|fracture|fx|"
    r"burn|burns|head\s*injury|blunt|penetrating|crush|amputation|"
    r"dislocation|sprain|wound|avulsion|bite|abrasion|contusion|injury"
    r")\b",
    re.IGNORECASE,
)

# 嚴禁使用的未來/住院診斷欄位關鍵字 (防時間洩漏黑名單)
FORBIDDEN_HOSP_DIAG_SUBSTRINGS = (
    "ed_diag_hosp",
    "all_diag_hosp",
    "all_diag_all",
    "hosp_diag",
    "discharge_diag",
)


def parse_icd_cell(cell) -> List[str]:
    """將儲存格 (Python list 字串、list/ndarray 或逗號/空白分隔字串) 安全解析為乾淨的 ICD 代碼清單。"""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    if isinstance(cell, (list, tuple, set, np.ndarray)):
        raw_items = list(cell)
    else:
        text = str(cell).strip()
        if not text or text.lower() in ("nan", "none", "[]", "null"):
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                raw_items = parsed if isinstance(parsed, (list, tuple, set)) else [parsed]
            except (ValueError, SyntaxError):
                raw_items = re.split(r"[,;|\s]+", text.strip("[]"))
        else:
            raw_items = re.split(r"[,;|\s]+", text)

    cleaned = []
    for item in raw_items:
        code = str(item).strip().strip("'\"").replace(".", "").upper()
        if code:
            cleaned.append(code)
    return cleaned


def is_acute_trauma_icd_code(code: str) -> bool:
    """
    判斷單一 ICD-10 / ICD-9 代碼是否屬於 NTDS 急性創傷：
    - ICD-10: S00-S99, T07, T14, T20-T28, T30-T32，且若長度 >= 7 時排除第 7 碼為 D(後續) / S(後遺症)
    - ICD-9 : 800-904, 910-959
    """
    if not code:
        return False
    if ICD10_TRAUMA_PREFIX_RE.match(code):
        # ICD-10 外傷 7th character: A/B/C = 急性初診; D..R = 後續追蹤; S = 後遺症
        if len(code) >= 7 and code[6] in ("D", "S"):
            return False
        return True
    if ICD9_TRAUMA_PREFIX_RE.match(code):
        return True
    return False


def detect_ed_icd_columns(df: pd.DataFrame) -> Tuple[Optional[str], List[str], List[str]]:
    """
    偵測 MDS-ED (mds_ed.csv) 中的急診端 ICD 欄位，並列出被封鎖的住院/全院診斷欄位。
    回傳: (單一字串/清單型 ED ICD 欄名, 多熱編碼型 ED ICD 欄名列表, 被封鎖的住院診斷欄名列表)
    """
    blocked_cols = [
        c for c in df.columns
        if any(bad in c.lower() for bad in FORBIDDEN_HOSP_DIAG_SUBSTRINGS)
    ]

    # 1. 優先尋找 MDS-ED 標準急診診斷清單欄位 (如 ed_diag_ed / general_ed_diag_ed)
    preferred_ed_list_cols = [
        "ed_diag_ed",
        "general_ed_diag_ed",
        "diagnoses_ed_icd",
        "ed_icd_codes",
        "icd_ed",
    ]
    for cand in preferred_ed_list_cols:
        if cand in df.columns:
            return cand, [], blocked_cols

    # 模糊搜尋名稱含 ed_diag 但不含 hosp / all_diag 的欄位
    for c in df.columns:
        cl = c.lower()
        if ("ed_diag" in cl or "ed_icd" in cl) and not any(bad in cl for bad in FORBIDDEN_HOSP_DIAG_SUBSTRINGS):
            if df[c].dtype == object:
                return c, [], blocked_cols

    # 2. 備援：若 MDS-ED 已展開成多熱 (multi-hot) 欄位，例如 diagnoses_ed_S06 / ed_diag_S06
    multihot_ed_cols = []
    for c in df.columns:
        cl = c.lower()
        if any(bad in cl for bad in FORBIDDEN_HOSP_DIAG_SUBSTRINGS):
            continue
        if cl.startswith(("ed_diag_", "diagnoses_ed_", "icd_ed_")):
            suffix = c.split("_")[-1].replace(".", "").upper()
            if is_acute_trauma_icd_code(suffix):
                multihot_ed_cols.append(c)

    return None, multihot_ed_cols, blocked_cols


def detect_chiefcomplaint_column(df: pd.DataFrame) -> Optional[str]:
    """偵測檢傷主訴欄位 (100% 到院當下可用，零時間洩漏)。"""
    for cand in (
        "chiefcomplaint",
        "general_chiefcomplaint",
        "vitals_chiefcomplaint",
        "triage_chiefcomplaint",
        "ed_chiefcomplaint",
    ):
        if cand in df.columns:
            return cand
    for c in df.columns:
        if "chiefcomplaint" in c.lower() or "chief_complaint" in c.lower():
            return c
    return None


def extract_leak_free_trauma_flag(df_raw: pd.DataFrame, mode: str = "ed_icd_only") -> np.ndarray:
    """
    逐列萃取無洩漏創傷二元標籤 (0.0 / 1.0，不回傳 NaN 以避免缺失捷徑)。
    """
    ed_list_col, ed_multihot_cols, blocked_cols = detect_ed_icd_columns(df_raw)
    cc_col = detect_chiefcomplaint_column(df_raw)

    print("\n--- 創傷欄位 (clin_is_trauma) 防洩漏萃取檢查 ---")
    print(f"  🧭 萃取模式 (TRAUMA_SOURCE_MODE): {mode}")
    print(f"  🚫 已封鎖的住院/未來診斷欄位 ({len(blocked_cols)} 個): {blocked_cols}")

    icd_flag = None
    if mode in ("ed_icd_only", "ed_icd_and_cc"):
        if ed_list_col is not None:
            print(f"  ✅ 使用急診端 ICD 清單欄位: '{ed_list_col}'")
            icd_flag = np.array(
                [
                    1.0 if any(is_acute_trauma_icd_code(code) for code in parse_icd_cell(val)) else 0.0
                    for val in df_raw[ed_list_col].values
                ],
                dtype=np.float32,
            )
        elif ed_multihot_cols:
            print(f"  ✅ 使用急診端 Multi-hot 創傷 ICD 欄位 ({len(ed_multihot_cols)} 欄)")
            sub_mat = df_raw[ed_multihot_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
            icd_flag = (sub_mat.max(axis=1) > 0).astype(np.float32)
        else:
            raise KeyError(
                "❌ 在 mds_ed.csv 找不到急診端 ICD 欄位 (例如 'ed_diag_ed' 或 'general_ed_diag_ed')！\n"
                "   為避免時間洩漏，本腳本禁止自動回退至住院診斷 (ed_diag_hosp / all_diag_hosp)。\n"
                "   請檢查 mds_ed.csv 欄位名稱，或將 TRAUMA_SOURCE_MODE 改為 'chiefcomplaint_only'。"
            )

    cc_flag = None
    if mode in ("chiefcomplaint_only", "ed_icd_and_cc"):
        if cc_col is None:
            raise KeyError(
                "❌ 模式需要檢傷主訴欄位，但在 mds_ed.csv 找不到 chiefcomplaint 欄位！"
            )
        print(f"  ✅ 使用檢傷主訴欄位 (100% 到院前可用): '{cc_col}'")
        cc_flag = (
            df_raw[cc_col]
            .fillna("")
            .astype(str)
            .str.contains(TRAUMA_CC_RE)
            .astype(np.float32)
            .values
        )

    if mode == "ed_icd_only":
        trauma_flag = icd_flag
    elif mode == "chiefcomplaint_only":
        trauma_flag = cc_flag
    elif mode == "ed_icd_and_cc":
        trauma_flag = ((icd_flag > 0.5) & (cc_flag > 0.5)).astype(np.float32)
    else:
        raise ValueError(f"❌ 不支援的 TRAUMA_SOURCE_MODE: {mode}")

    n_pos = int(trauma_flag.sum())
    prev = 100.0 * n_pos / max(len(trauma_flag), 1)
    print(f"  🩹 創傷陽性筆數: {n_pos:,} / {len(trauma_flag):,} ({prev:.2f}%)")
    return trauma_flag


def get_patient_groups(df: pd.DataFrame) -> np.ndarray:
    for col in ("subject_id", "general_subject_id", "patient_id"):
        if col in df.columns:
            print(f"🔒 使用 '{col}' 作為 Patient-level 分組依據 (獨立病患數: {df[col].nunique():,})")
            return df[col].values
    raise KeyError("❌ DataFrame 找不到 'subject_id' / 'general_subject_id' / 'patient_id' 欄位！")


def build_rarest_positive_strat_target(Y: np.ndarray) -> np.ndarray:
    """
    為每筆樣本指定其「最稀有陽性任務」作為分層標籤 (0 = 無陽性事件, 1..15 = 該樣本命中的最稀有任務)，
    讓 StratifiedGroupKFold 在 TrainVal / Test 切分中盡可能維持極稀有任務的盛行率一致。
    """
    n_samples, n_tasks = Y.shape
    pos_counts = np.nansum(Y == 1, axis=0)
    rarity_order = np.argsort(pos_counts)

    strat_y = np.zeros(n_samples, dtype=np.int64)
    for task_idx in rarity_order:
        is_pos = (Y[:, task_idx] == 1)
        assign_mask = (strat_y == 0) & is_pos
        strat_y[assign_mask] = task_idx + 1
    return strat_y


def main():
    raw_csv_path = DATA_PATH / "mds_ed.csv"
    print(f"📂 讀取原始臨床資料: {raw_csv_path}")
    df_raw = pd.read_csv(raw_csv_path, low_memory=False)

    if "Unnamed: 0" in df_raw.columns:
        df_raw.drop("Unnamed: 0", axis=1, inplace=True)

    df_diags = df_raw.copy()
    # 嚴格綁定與 mimic_ecg.npy 完全一致的 0..N-1 索引
    df_diags["npy_index"] = np.arange(len(df_diags), dtype=np.int64)

    # 0. 在清除診斷欄位前，先逐列萃取無洩漏創傷特徵 (不依賴跨筆統計，零 Train/Test 洩漏)
    trauma_flag = extract_leak_free_trauma_flag(df_diags, mode=TRAUMA_SOURCE_MODE)
    df_diags["clin_is_trauma"] = trauma_flag
    # 額外保留一份獨立 metadata 欄位，供下游 Subgroup Analysis (Trauma vs Non-Trauma) 使用
    df_diags["is_trauma"] = trauma_flag.astype(np.int8)

    # 徹底清除所有原始 ICD / 住院診斷欄位，杜絕任何未來資訊殘留在輸出 pkl 中
    diag_cols_to_purge = [
        c for c in df_diags.columns
        if any(k in c.lower() for k in ("_diag_", "diag_ed", "diag_hosp", "all_diag", "diagnoses_", "icd_"))
    ]
    if diag_cols_to_purge:
        df_diags.drop(columns=diag_cols_to_purge, inplace=True)
        print(f"🧹 已清除 {len(diag_cols_to_purge)} 個原始診斷/ICD 欄位，防止下游意外讀取。")

    # 1. 白名單篩選院前無洩漏特徵
    input_prefixes = ("biometrics_", "demographics_", "labvalues_", "vitals_")
    all_clinical_cols = [c for c in df_diags.columns if c.startswith(input_prefixes)]

    ambulance_cols = []
    for c in all_clinical_cols:
        if any(c.startswith(prefix) for prefix in AMBULANCE_STATIC_PREFIXES):
            ambulance_cols.append(c)
        elif any(c.startswith(prefix) for prefix in AMBULANCE_FIRST_PREFIXES) and c.endswith("_first"):
            ambulance_cols.append(c)

    cols_to_drop = [c for c in all_clinical_cols if c not in ambulance_cols]
    df_diags.drop(columns=cols_to_drop, inplace=True)
    print(f"✅ 移除 {len(cols_to_drop)} 個院內/洩漏欄位，保留 {len(ambulance_cols)} 個院前欄位 + 1 個創傷欄位。")

    # 2. 向量化種族欄位轉換 (與原邏輯 100% 一致：取首個為 1 的索引，全 0 則歸為 3='other')
    eth_mat = np.column_stack([
        pd.to_numeric(df_diags[c], errors="coerce").fillna(0.0).values
        if c in df_diags.columns else np.zeros(len(df_diags), dtype=np.float32)
        for c in ETHNICITY_COLS
    ])
    has_eth = eth_mat.sum(axis=1) > 0
    df_diags["demographics_ethnicity"] = np.where(
        has_eth, np.argmax(eth_mat > 0, axis=1), 3
    ).astype(np.float32)
    df_diags.drop(columns=[c for c in ETHNICITY_COLS if c in df_diags.columns], inplace=True)

    # 確保所有數值特徵均為數值型態 (保留 NaN，絕不在此處全域補中位數)
    current_input_cols = [c for c in df_diags.columns if c.startswith(input_prefixes)]
    for c in current_input_cols:
        df_diags[c] = pd.to_numeric(df_diags[c], errors="coerce").astype(np.float32)

    # 3. 明確分離「人口學受保護屬性 (demo)」與「臨床生理特徵 (clin)」
    demo_cols = [c for c in current_input_cols if c.startswith("demographics_")]
    clin_cols = [c for c in current_input_cols if not c.startswith("demographics_")]

    demo_cat_features, demo_cont_features = [], []
    for c in demo_cols:
        n_unique = df_diags[c].nunique(dropna=True)
        if c == "demographics_age" or n_unique >= 10:
            demo_cont_features.append(c)
        else:
            demo_cat_features.append(c)

    clin_cat_features, clin_cont_raw_features = [], []
    for c in clin_cols:
        n_unique = df_diags[c].nunique(dropna=True)
        if n_unique < 10 and not c.startswith("labvalues"):
            clin_cat_features.append(c)
        else:
            clin_cont_raw_features.append(c)

    # 為原始生理特徵建立逐列 _nan 指示欄 (零統計洩漏，僅依單筆資料判斷)
    # 注意：刻意在加入 clin_is_trauma 之前建立 _nan 旗標，避免對創傷標籤產生缺失捷徑
    clin_nan_features = []
    if INTRODUCE_NAN_COLUMNS:
        nan_dict = {}
        for c in clin_cat_features + clin_cont_raw_features:
            nan_col = f"{c}_nan"
            nan_dict[nan_col] = df_diags[c].isna().astype(np.float32)
            clin_nan_features.append(nan_col)
        df_diags = pd.concat([df_diags, pd.DataFrame(nan_dict, index=df_diags.index)], axis=1)

    # 將 clin_is_trauma 放入指定特徵分支 (不產生 clin_is_trauma_nan)
    if TRAUMA_FEATURE_GROUP == "clin_cat":
        clin_cat_features.append("clin_is_trauma")
    elif TRAUMA_FEATURE_GROUP == "clin_cont":
        clin_cont_raw_features.append("clin_is_trauma")
    else:
        raise ValueError(f"❌ 不支援的 TRAUMA_FEATURE_GROUP: {TRAUMA_FEATURE_GROUP}")

    clin_cont_features = clin_cont_raw_features + clin_nan_features

    print("\n--- 特徵分組結構 (零洩漏、不補值) ---")
    print(f"  [Demo Cat  ({len(demo_cat_features):2d})]: {demo_cat_features}")
    print(f"  [Demo Cont ({len(demo_cont_features):2d})]: {demo_cont_features}")
    print(f"  [Clin Cat  ({len(clin_cat_features):2d})]: {clin_cat_features}")
    print(f"  [Clin Cont ({len(clin_cont_features):2d})]: {clin_cont_features}")

    # 打包成 list 欄位
    df_diags["demo_cat_features"] = df_diags[demo_cat_features].values.tolist()
    df_diags["demo_cont_features"] = df_diags[demo_cont_features].values.tolist()
    df_diags["clin_cat_features"] = df_diags[clin_cat_features].values.tolist()
    df_diags["clin_cont_features"] = df_diags[clin_cont_features].values.tolist()

    raw_feature_cols_to_drop = demo_cat_features + demo_cont_features + clin_cat_features + clin_cont_features
    df_diags.drop(columns=raw_feature_cols_to_drop, inplace=True)

    # 4. 嚴格依 TASK_NAMES 順序萃取 15 項目標標籤
    missing_tasks = [t for t in TASK_NAMES if t not in df_diags.columns]
    if missing_tasks:
        raise KeyError(f"❌ mds_ed.csv 缺少以下目標任務欄位: {missing_tasks}")

    for c in TASK_NAMES:
        df_diags[c] = pd.to_numeric(df_diags[c], errors="coerce").replace(-999.0, np.nan).astype(np.float32)

    Y_all = df_diags[TASK_NAMES].values.astype(np.float32)
    df_diags["label"] = Y_all.tolist()

    # 移除所有原始 deterioration_* 欄位 (包含非白名單者)
    all_det_cols = [c for c in df_diags.columns if c.startswith("deterioration_")]
    df_diags.drop(columns=all_det_cols, inplace=True)

    # 統一移除 general_ 前綴
    df_diags.columns = [x.replace("general_", "") for x in df_diags.columns]

    # 5. 執行嚴格的 Stratified Patient-level 80/20 切分
    print("\n--- 執行 Stratified Patient-level 切分 (80% TrainVal / 20% Test) ---")
    groups_all = get_patient_groups(df_diags)
    strat_y = build_rarest_positive_strat_target(Y_all)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_val_idx, test_idx = next(sgkf.split(df_diags, strat_y, groups=groups_all))

    # 嚴格驗證零病患重疊
    tv_patients = set(groups_all[train_val_idx])
    test_patients = set(groups_all[test_idx])
    assert len(tv_patients.intersection(test_patients)) == 0, "❌ 偵測到病患跨集洩漏！"

    df_train_val = df_diags.iloc[train_val_idx].reset_index(drop=True)
    df_test = df_diags.iloc[test_idx].reset_index(drop=True)

    tv_trauma = int(df_train_val["is_trauma"].sum())
    te_trauma = int(df_test["is_trauma"].sum())
    print(f"✅ 切分完成 (零病患重疊): TrainVal={len(df_train_val):,} 筆 ({len(tv_patients):,} 人) | "
          f"Test={len(df_test):,} 筆 ({len(test_patients):,} 人)")
    print(f"🩹 創傷分佈檢查: TrainVal={tv_trauma:,} ({100.0 * tv_trauma / len(df_train_val):.2f}%) | "
          f"Test={te_trauma:,} ({100.0 * te_trauma / len(df_test):.2f}%)")

    print("\n--- 各任務 TrainVal vs Test 陽性筆數與盛行率檢查 ---")
    Y_tv = Y_all[train_val_idx]
    Y_te = Y_all[test_idx]
    for i, t_name in enumerate(TASK_NAMES):
        tv_valid = Y_tv[~np.isnan(Y_tv[:, i]), i]
        te_valid = Y_te[~np.isnan(Y_te[:, i]), i]
        tv_pos = int(np.sum(tv_valid == 1))
        te_pos = int(np.sum(te_valid == 1))
        tv_prev = 100.0 * tv_pos / max(len(tv_valid), 1)
        te_prev = 100.0 * te_pos / max(len(te_valid), 1)
        print(f"  Task {i+1:02d} ({t_name:36s}) | "
              f"TrainVal: {tv_pos:5d} ({tv_prev:5.2f}%) | Test: {te_pos:4d} ({te_prev:5.2f}%)")

    # 6. 輸出資料檔與 Schema 驗證檔 (v3 避免覆蓋 v2 既有產物)
    full_out = DATA_PATH / "df_cleaned_memmap_v3_trauma.pkl"
    tv_out = DATA_PATH / "train_val_df_v3_trauma.pkl"
    test_out = DATA_PATH / "test_df_v3_trauma.pkl"
    schema_out = DATA_PATH / "feature_schema_v3_trauma.json"

    df_diags.to_pickle(full_out)
    df_train_val.to_pickle(tv_out)
    df_test.to_pickle(test_out)

    schema = {
        "seed": SEED,
        "trauma_source_mode": TRAUMA_SOURCE_MODE,
        "trauma_feature_group": TRAUMA_FEATURE_GROUP,
        "num_samples_total": int(len(df_diags)),
        "num_samples_train_val": int(len(df_train_val)),
        "num_samples_test": int(len(df_test)),
        "trauma_count_train_val": tv_trauma,
        "trauma_count_test": te_trauma,
        "demo_cat_features": demo_cat_features,
        "demo_cont_features": demo_cont_features,
        "clin_cat_features": clin_cat_features,
        "clin_cont_features": clin_cont_features,
        "clin_cont_raw_count": len(clin_cont_raw_features),
        "clin_nan_flag_count": len(clin_nan_features),
        "task_names": TASK_NAMES,
    }
    with open(schema_out, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    print(f"\n🎉 階段 1 (v3 Trauma) 完成！已輸出:")
    print(f"  - 全量表: {full_out}")
    print(f"  - TrainVal: {tv_out}")
    print(f"  - Test: {test_out}")
    print(f"  - Schema: {schema_out}")


if __name__ == "__main__":
    main()
