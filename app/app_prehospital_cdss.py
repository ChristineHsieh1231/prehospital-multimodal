# ==========================================
# 檔名: app_prehospital_cdss.py
# 系統: 救護到院前 12 導程心電圖與多模態惡化預警臨床決策支援系統 (v4.3 24h 複合風險＋DCA 檢傷版)
# 核心升級 (100% 對齊 train_atten_film_1DAE_v4_3.py + pretrain_morphology_dae_v2.py + tabular_data_v3_trauma.py):
#   0. aVF/aVL 導程物理順序全面對齊 MIMIC-IV 原生排列 ['I','II','III','aVR','aVF','aVL','V1'~'V6']：
#        • 內建 DAE v2 SHA256 與 v4.3 跨折超參指紋 (model_version + cat_emb_init_std=0.20) 實質比對
#        • 含各折 meta.npz 之 mtime 自動快取刷新、任務順序防呆與快速啟動
#   1. 載入 saved_models_dual_debiased_v4_3 5-Fold 權重 (DebiasedPrehospitalCrossAttnNetV43)，
#      全 5 折統一中庸 Embedding 初始化 (cat_emb_init_std=0.20)，消除創傷特徵跨折兩極化並大幅提升創傷次群組 Rare PR-AUC
#   2. 同步新版後處理校準與護欄紅線機制：
#        • 自動偵測 deployment_calibration_and_preds_v4_3.npz / fold_cal_params_v4_3.json 之 ensemble_mode，
#          採「各折先校準轉機率再於機率空間平均」(消除 Task 06/15 之 Jensen 尾端低估)
#        • 自動載入 Task 06 / Task 15 防歸零護欄＋分層 Bootstrap 中位數紅線設定
#   3. 整合「DCA 臨床淨效益閾值 / 受控風險百分位 / 官方雙閾值」三區段交通燈臨床決策機制
#   4. ECG 定位分頁上方常駐標準臨床 12 導程心電圖 (3×4＋10s 節律條，1:1 紅格紙與定標方波)，已移除原 ECG 與頻譜分頁
#   5. TCAV 面板原生支援「5-Fold 跨折彙整摘要 CSV」(Mean ± SD、同向共識星號、防撞字 X 軸與跨折穩定性附圖)，已移除雙重去偏誤區塊
#   6. 新增 Tab 3「資料集與分佈」：對齊 MDS-ED 論文詳述 15 項 Label 定義、MIMIC-IV Tabular Data 分佈視覺化，以及與原論文之 ECG 處理方法／架構對比
#   7. 完整支援繁體中文 / English 全介面與所有圖表即時切換（共 5 個分頁：風險檢傷 / ECG定位 / 資料集與分佈 / TCAV概念分析 / 壓力測試與消融對照）
# ==========================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import hashlib
import hmac
import inspect
import io
import json
import math
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from scipy.signal import iirnotch, butter, freqz
from scipy.optimize import minimize
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import streamlit as st
_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
from ecg_3layer_xai_tab import (
    render_ecg_3layer_xai_tab,
    inject_morandi_xai_css,
)
from gcx_population_tab import render_gcx_population_section_v43
from audit_logger import log_event
from vitals_only_triage import (
    load_vitals_only_xgb_bundle,
    build_vitals_only_feature_vector,
    run_vitals_only_xgb_inference,
    extract_raw_vitals_dict,
    evaluate_vitals_only_ecg_trigger,
    read_vitals_only_emt_state,
    render_vitals_only_persistent_header,
    render_vitals_only_ecg_trigger_banner,
    render_vitals_only_emt_quick_inputs,
    render_vitals_only_trigger_audit_expander,
    render_multimodal_upgrade_delta_banner,
)

plt.rcParams["font.sans-serif"] = [
    "PingFang TC", "Heiti TC", "Arial Unicode MS",
    "Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans", "Droid Sans Fallback"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# ==========================================
# 1. 頁面設定、色票與常數定義
# ==========================================
st.set_page_config(
    page_title="Pre-hospital ECG & Multimodal Deterioration CDSS (v4.3)",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)


DEFAULT_APP_PASSWORD = ""  # Optional: set CDSS_APP_PASSWORD env var or .streamlit/secrets.toml [APP_PASSWORD]


def _resolve_app_password() -> str:
    """依序自 Streamlit secrets、環境變數、或程式碼預設值讀取系統存取密碼。"""
    try:
        secret_pwd = st.secrets.get("APP_PASSWORD", None)
        if secret_pwd is not None and str(secret_pwd).strip() != "":
            return str(secret_pwd)
    except Exception:
        pass

    env_pwd = os.environ.get("CDSS_APP_PASSWORD", "").strip()
    if env_pwd:
        return env_pwd
    return DEFAULT_APP_PASSWORD


# ==========================================
# 0. 雙語核心 (zh / en) 與系統開頭密碼閘門
# ==========================================
def get_lang() -> str:
    return st.session_state.get("cdss_lang", "zh")


def tr(zh: str, en: str) -> str:
    """依據目前語系回傳繁體中文或英文。"""
    return zh if get_lang() == "zh" else en


def _synced_selectbox(
    label: str,
    options: list,
    state_key: str,
    format_func=None,
    default=None,
    on_change=None,
    **kwargs,
):
    """
    語言同步防殘留 selectbox：以 `state_key` 儲存語系無關的邏輯值，
    實際元件使用含語系後綴之 `w_key = f"{state_key}__w_{cur_lang}"`，
    切換繁中／英文時強制重新掛載前端下拉選單，徹底避免舊語系文字殘留並 100% 保留選取狀態。
    """
    cur_l = get_lang()
    fallback = default if (default is not None and default in options) else (options[0] if len(options) > 0 else None)
    cur_val = st.session_state.get(state_key, fallback)
    if len(options) > 0 and cur_val not in options:
        cur_val = fallback
    st.session_state[state_key] = cur_val

    w_key = f"{state_key}__w_{cur_l}"
    if st.session_state.get(w_key) != cur_val:
        st.session_state[w_key] = cur_val

    def _on_w_change():
        new_v = st.session_state.get(w_key, fallback)
        if new_v is None and None not in options:
            new_v = fallback
        st.session_state[state_key] = new_v
        if on_change is not None:
            on_change()

    kwargs.pop("index", None)
    return st.selectbox(
        label,
        options=options,
        format_func=format_func if format_func is not None else (lambda x: str(x)),
        key=w_key,
        on_change=_on_w_change,
        **kwargs,
    )


def _synced_radio(
    label: str,
    options: list,
    state_key: str,
    format_func=None,
    default=None,
    on_change=None,
    **kwargs,
):
    """
    語言同步防殘留 radio：切換語系時以語系專屬 key 重新掛載前端選項文字，並無縫保留目前選取項目。
    """
    cur_l = get_lang()
    fallback = default if (default is not None and default in options) else (options[0] if len(options) > 0 else None)
    cur_val = st.session_state.get(state_key, fallback)
    if len(options) > 0 and cur_val not in options:
        cur_val = fallback
    st.session_state[state_key] = cur_val

    w_key = f"{state_key}__w_{cur_l}"
    if st.session_state.get(w_key) != cur_val:
        st.session_state[w_key] = cur_val

    def _on_w_change():
        new_v = st.session_state.get(w_key, fallback)
        if new_v is None and None not in options:
            new_v = fallback
        st.session_state[state_key] = new_v
        if on_change is not None:
            on_change()

    kwargs.pop("index", None)
    return st.radio(
        label,
        options=options,
        format_func=format_func if format_func is not None else (lambda x: str(x)),
        key=w_key,
        on_change=_on_w_change,
        **kwargs,
    )


TASK_CLINICAL_NAMES_EN = {
    "Task_01": "01 Severe Hypoxemia",
    "Task_02": "02 ECMO",
    "Task_03": "03 Vasopressors",
    "Task_04": "04 Inotropes",
    "Task_05": "05 Mechanical Ventilation",
    "Task_06": "06 Cardiac Arrest",
    "Task_07": "07 ICU Admission (24h)",
    "Task_08": "08 ICU Stay",
    "Task_09": "09 Mortality (1d)",
    "Task_10": "10 Mortality (7d)",
    "Task_11": "11 Mortality (28d)",
    "Task_12": "12 Mortality (90d)",
    "Task_13": "13 Mortality (180d)",
    "Task_14": "14 Mortality (365d)",
    "Task_15": "15 In-Hospital Mortality",
}

FEATURE_EN_LABELS = {
    "demographics_age": "Age (years)",
    "demographics_gender": "Gender (Blinded at Inference)",
    "demographics_ethnicity": "Ethnicity (Blinded at Inference)",
    "vitals_acuity": "ED Triage Acuity (ESI)",
    "clin_is_trauma": "Trauma Status",
    "vitals_temperature_first": "First Temperature",
    "vitals_heartrate_first": "First Heart Rate (bpm)",
    "vitals_resprate_first": "First Resp Rate (/min)",
    "vitals_o2sat_first": "First SpO₂ (%)",
    "vitals_sbp_first": "First SBP (mmHg)",
    "vitals_dbp_first": "First DBP (mmHg)",
    "labvalues_glucose_first": "First Glucose (mg/dL)",
    "derived_shock_index": "Shock Index (HR / SBP)",
    "derived_pulse_pressure": "Pulse Pressure (SBP - DBP)",
    "derived_map": "Mean Arterial Pressure (MAP)",
    "derived_spo2_rr_ratio": "SpO₂ / RR Ratio",
}


TASK_SHORT_ZH = {
    "Task_01": "嚴重低血氧",
    "Task_02": "ECMO",
    "Task_03": "血管升壓素",
    "Task_04": "強心劑",
    "Task_05": "機械呼吸",
    "Task_06": "心搏停止",
    "Task_07": "ICU24h",
    "Task_08": "ICU住院",
    "Task_09": "1d死亡",
    "Task_10": "7d死亡",
    "Task_11": "28d死亡",
    "Task_12": "90d死亡",
    "Task_13": "180d死亡",
    "Task_14": "365d死亡",
    "Task_15": "住院死亡",
}

TASK_SHORT_EN = {
    "Task_01": "Hypoxemia",
    "Task_02": "ECMO",
    "Task_03": "Vasopressors",
    "Task_04": "Inotropes",
    "Task_05": "Mech. Vent.",
    "Task_06": "Arrest",
    "Task_07": "ICU 24h",
    "Task_08": "ICU Stay",
    "Task_09": "Mort 1d",
    "Task_10": "Mort 7d",
    "Task_11": "Mort 28d",
    "Task_12": "Mort 90d",
    "Task_13": "Mort 180d",
    "Task_14": "Mort 365d",
    "Task_15": "In-Hosp Mort",
}

ETHNICITY_LABELS_ZH = {0: "亞裔 (Asian)", 1: "非裔 (Black/African)", 2: "拉丁裔 (Hispanic/Latino)", 3: "其他 (Other)", 4: "白人 (White)"}
ETHNICITY_LABELS_EN = {0: "Asian", 1: "Black/African", 2: "Hispanic/Latino", 3: "Other", 4: "White"}
GENDER_LABELS_ZH = {0: "女性 (0)", 1: "男性 (1)"}
GENDER_LABELS_EN = {0: "Female (0)", 1: "Male (1)"}


def get_task_short_name(task_id: str, lang: str = None) -> str:
    cur_l = lang if lang is not None else get_lang()
    if cur_l == "en":
        return TASK_SHORT_EN.get(task_id, task_id)
    return TASK_SHORT_ZH.get(task_id, task_id)


def get_task_name(task_id: str, lang: str = None) -> str:
    cur_l = lang if lang is not None else get_lang()
    if cur_l == "en":
        return TASK_CLINICAL_NAMES_EN.get(task_id, task_id)
    return TASK_CLINICAL_NAMES.get(task_id, task_id)


def get_feature_label(feat_key: str, lang: str = None) -> str:
    cur_l = lang if lang is not None else get_lang()
    if cur_l == "en":
        return FEATURE_EN_LABELS.get(feat_key, feat_key)
    return FEATURE_ZH_LABELS.get(feat_key, feat_key)


def _mpl_safe_text(text: str) -> str:
    """移除 macOS Heiti TC 缺字之符號（如 U+2082 下標 2 與 U+30FB 片假名中點），避免 Matplotlib 缺字警告。"""
    return str(text).replace("\u2082", "2").replace("\u30fb", "，")


def get_gender_label(val: int, lang: str = None) -> str:
    cur_l = lang if lang is not None else get_lang()
    tbl = GENDER_LABELS_EN if cur_l == "en" else GENDER_LABELS_ZH
    return tbl.get(val, str(val))


def get_ethnicity_label(val: int, lang: str = None) -> str:
    cur_l = lang if lang is not None else get_lang()
    tbl = ETHNICITY_LABELS_EN if cur_l == "en" else ETHNICITY_LABELS_ZH
    return tbl.get(val, str(val))


def require_password_gate():
    """未驗證前阻擋載入資料與模型，並隱藏側邊欄，驗證通過後才放行主介面。"""
    if "cdss_lang" not in st.session_state:
        st.session_state["cdss_lang"] = "zh"

    expected_pwd = _resolve_app_password()
    if not expected_pwd:
        st.session_state["cdss_authenticated"] = True
        return

    if st.session_state.get("cdss_authenticated", False):
        return

    st.markdown(
        """
        <style>
            [data-testid="stSidebar"], [data-testid="collapsedControl"] {
                display: none;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, col_center, _ = st.columns([1.0, 1.35, 1.0])
    with col_center:
        lang = st.radio(
            "🌐 介面語言 / Language",
            options=["zh", "en"],
            format_func=lambda x: "繁體中文" if x == "zh" else "English",
            horizontal=True,
            key="cdss_lang",
        )
        st.markdown(tr(
            "## 🔒 到院前 ECG 多模態預警系統 (v4.3)",
            "## 🔒 Pre-hospital ECG & Multimodal Deterioration CDSS (v4.3)",
        ))
        st.caption(tr(
            "本系統含獨立測試集病患波形與臨床特徵，請先輸入存取密碼以啟用推論介面。",
            "This system contains hold-out test patient waveforms and clinical features. Please enter the access password to continue.",
        ))

        with st.form("cdss_login_form", clear_on_submit=True):
            entered_pwd = st.text_input(
                tr("存取密碼", "Access Password"),
                type="password",
                placeholder=tr("請輸入系統存取密碼後按 Enter", "Enter access password and press Enter"),
            )
            submitted = st.form_submit_button(tr("🔓 登入系統", "🔓 Sign In"), width="stretch")

        if submitted:
            expected_pwd = _resolve_app_password()
            if hmac.compare_digest(entered_pwd, expected_pwd):
                st.session_state["cdss_authenticated"] = True
                st.session_state["cdss_login_attempts"] = 0
                st.session_state["v43_tcav_lang"] = lang
                log_event("AUTH_SUCCESS", f"password_ok | lang={lang}")
                st.rerun()
            else:
                attempts = int(st.session_state.get("cdss_login_attempts", 0)) + 1
                st.session_state["cdss_login_attempts"] = attempts
                log_event("AUTH_FAILED", f"attempt={attempts} | lang={lang}")
                st.error(tr(
                    f"❌ 密碼錯誤，請重新輸入。（累計失敗 {attempts} 次）",
                    f"❌ Incorrect password. Please try again. (Failed attempts: {attempts})",
                ))

    st.stop()


# 低視覺疲勞且維持明確紅/黃/綠交通燈語意之臨床色票
COLOR_RED = "#B85042"       # 高確信警報 (Rule-in)
COLOR_YELLOW = "#D49A4A"    # 中度警戒 (高敏感篩檢區)
COLOR_GREEN = "#6B9080"     # 低風險 (Rule-out)
COLOR_SLATE = "#4A6FA5"     # 主曲線 / 系統藍灰
COLOR_MUTED_GRAY = "#9E9E9E"

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", str(REPO_ROOT / "data")))
WEIGHT_DIR = Path(os.environ.get("ECG_WEIGHTS_DIR", str(REPO_ROOT / "weights")))

MODEL_DIR = DATA_DIR / "saved_models_dual_debiased_v4_3"
RUN_CONFIG_PATH = MODEL_DIR / "v4_3_run_config.json"
DAE_CFG_PATH = WEIGHT_DIR / "morphology_dae_qrs_gate_v2_config.json"
DAE_WEIGHT_PATH = WEIGHT_DIR / "morphology_dae_qrs_gate_v2_best.pth"
SUMMARY_CSV_PATH = MODEL_DIR / "multimodal_v4_3_evaluation_summary.csv"
DEPLOY_CAL_PATH = MODEL_DIR / "deployment_calibration_and_preds_v4_3.npz"
FOLD_CAL_JSON_PATH = MODEL_DIR / "fold_cal_params_v4_3.json"
NOVITALS_CAL_NPZ_PATH = MODEL_DIR / "novitals_calibrator_v4_3.npz"
NOVITALS_CAL_JSON_PATH = MODEL_DIR / "novitals_calibrator_v4_3.json"
SCHEMA_PATH = DATA_DIR / "feature_schema_v3_trauma.json"
TRAIN_VAL_PKL_NAME = "train_val_df_v3_trauma.pkl"
TEST_PKL_NAME = "test_df_v3_trauma.pkl"
FOLD_WEIGHT_PREFIX = "debiased_cross_attn_v4_3"
TCAV_DIR = MODEL_DIR / "tcav_analysis"
GCX_DIR = MODEL_DIR / "gcx_task06_multimodal"
STRESS_TEST_DIR = MODEL_DIR / "stress_test"
STRESS_SUMMARY_PATH = STRESS_TEST_DIR / "v4_3_modality_stress_test_summary.csv"
NOVITALS_RECAL_CSV_PATH = STRESS_TEST_DIR / "v4_3_novitals_oof_recal_validation.csv"
BASELINES_DIR = MODEL_DIR / "baselines"
XGB_OVERVIEW_CSV_PATH = BASELINES_DIR / "baseline_xgb_vs_v4_3_3slices_overview.csv"
XGB_SLICE1_CSV_PATH = BASELINES_DIR / "baseline_xgb_vs_v4_3_comparison.csv"
XGB_SLICE2_CSV_PATH = BASELINES_DIR / "baseline_xgb_vs_v4_3_complete_vitals.csv"
XGB_SLICE3_CSV_PATH = BASELINES_DIR / "baseline_xgb_vs_v4_3_r2_novitals.csv"
ABLATION_LC_DIR = DATA_DIR / "saved_models_ablation_late_concat_v4_3"
ABL_LC_OVERVIEW_CSV_PATH = ABLATION_LC_DIR / "ablation_full_4models_3slices_overview.csv"
ABL_LC_SLICE1_CSV_PATH = ABLATION_LC_DIR / "ablation_late_concat_vs_v4_3_summary.csv"
ABL_LC_SLICE2_CSV_PATH = ABLATION_LC_DIR / "ablation_late_concat_vs_v4_3_complete_vitals.csv"
ABL_LC_SLICE3_CSV_PATH = ABLATION_LC_DIR / "ablation_late_concat_vs_v4_3_r2_novitals.csv"

# 100% 對齊 MIMIC-IV 原生導程順序與 v4.3 導程物理驗算 (Index 4 = aVF, Index 5 = aVL)
LEAD_NAMES = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]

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

TASK_CLINICAL_NAMES = {
    "Task_01": "01 嚴重低血氧 (Severe Hypoxemia)",
    "Task_02": "02 葉克膜 (ECMO)",
    "Task_03": "03 血管升壓素 (Vasopressors)",
    "Task_04": "04 強心劑 (Inotropes)",
    "Task_05": "05 機械輔助呼吸 (Mechanical Ventilation)",
    "Task_06": "06 心搏停止 (Cardiac Arrest)",
    "Task_07": "07 24小時內入加護病房 (ICU 24h)",
    "Task_08": "08 加護病房住院 (ICU Stay)",
    "Task_09": "09 1天內死亡 (Mortality 1d)",
    "Task_10": "10 7天內死亡 (Mortality 7d)",
    "Task_11": "11 28天內死亡 (Mortality 28d)",
    "Task_12": "12 90天內死亡 (Mortality 90d)",
    "Task_13": "13 180天內死亡 (Mortality 180d)",
    "Task_14": "14 365天內死亡 (Mortality 365d)",
    "Task_15": "15 住院期間死亡 (Mortality Stay)",
}

TASK_TRIAGE_CONFIG = {
    0:  (1.5, 0.930, 0.10),
    1:  (1.5, 0.965, 0.08),
    2:  (1.2, 0.950, 0.10),
    3:  (1.2, 0.960, 0.08),
    4:  (1.0, 0.955, 0.10),
    5:  (2.0, 0.935, 0.12),
    6:  (0.8, 0.960, 0.10),
    7:  (0.6, 0.965, 0.10),
    8:  (2.0, 0.935, 0.12),
    9:  (0.8, 0.960, 0.10),
    10: (0.75, 0.960, 0.10),
    11: (0.75, 0.960, 0.10),
    12: (0.75, 0.960, 0.10),
    13: (0.75, 0.960, 0.10),
    14: (1.2, 0.960, 0.10),  # 與新版 train_atten_film_1DAE_v4_3.py 防歸零護欄設定同步
}

# 臨床淨效益閾值 (DCA) 各任務預設 NNA (Number Needed to Alert): (nna_red, nna_yellow)
# 轉換公式: p_t = 1 / NNA (願意容忍 NNA-1 次假警報以攔截 1 次真實惡化)
TASK_DCA_NNA_CONFIG = {
    0:  (40.0, 120.0),   # 01 嚴重低血氧 (Red: 2.5%, Yellow: 0.83%)
    1:  (100.0, 300.0),  # 02 葉克膜 (Red: 1.0%, Yellow: 0.33%)
    2:  (15.0, 50.0),    # 03 血管升壓素 (Red: 6.7%, Yellow: 2.0%)
    3:  (25.0, 80.0),    # 04 強心劑 (Red: 4.0%, Yellow: 1.25%)
    4:  (6.0, 20.0),     # 05 機械輔助呼吸 (Red: 16.7%, Yellow: 5.0%)
    5:  (20.0, 100.0),   # 06 心搏停止 (Red: 5.0%, Yellow: 1.0%)
    6:  (3.0, 8.0),      # 07 24h入ICU (Red: 33.3%, Yellow: 12.5%)
    7:  (2.5, 6.0),      # 08 ICU住院 (Red: 40.0%, Yellow: 16.7%)
    8:  (20.0, 80.0),    # 09 1天內死亡 (Red: 5.0%, Yellow: 1.25%)
    9:  (8.0, 25.0),     # 10 7天內死亡 (Red: 12.5%, Yellow: 4.0%)
    10: (5.0, 15.0),     # 11 28天內死亡 (Red: 20.0%, Yellow: 6.7%)
    11: (4.0, 10.0),     # 12 90天內死亡 (Red: 25.0%, Yellow: 10.0%)
    12: (3.5, 8.0),      # 13 180天內死亡 (Red: 28.6%, Yellow: 12.5%)
    13: (3.0, 7.0),      # 14 365天內死亡 (Red: 33.3%, Yellow: 14.3%)
    14: (150.0, 500.0),  # 15 住院期間死亡 (Red: 0.67%, Yellow: 0.20%)
}

DEFAULT_DCA_COMP_NNA_RED = 3.0       # 24h 複合紅燈 NNA = 3 (p_t = 33.3%)
DEFAULT_DCA_COMP_NNA_YELLOW = 8.0    # 24h 複合黃燈 NNA = 8 (p_t = 12.5%)


FEATURE_ZH_LABELS = {
    "demographics_age": "年齡 (Age, 歲)",
    "demographics_gender": "性別 (Gender — 推論期盲蔽)",
    "demographics_ethnicity": "種族 (Ethnicity — 推論期盲蔽)",
    "vitals_acuity": "急診檢傷級數 (ESI Acuity)",
    "clin_is_trauma": "創傷狀態 (Trauma)",
    "vitals_temperature_first": "首次體溫 (Temperature)",
    "vitals_heartrate_first": "首次心率 (Heart Rate, bpm)",
    "vitals_resprate_first": "首次呼吸速率 (Resp Rate, /min)",
    "vitals_o2sat_first": "首次血氧飽和度 (SpO₂, %)",
    "vitals_sbp_first": "首次收縮壓 (SBP, mmHg)",
    "vitals_dbp_first": "首次舒張壓 (DBP, mmHg)",
    "labvalues_glucose_first": "首次血糖 (Glucose, mg/dL)",
    "derived_shock_index": "衍生休克指數 (Shock Index = HR/SBP)",
    "derived_pulse_pressure": "衍生脈壓差 (Pulse Pressure = SBP-DBP)",
    "derived_map": "衍生平均動脈壓 (MAP = (SBP+2·DBP)/3)",
    "derived_spo2_rr_ratio": "衍生血氧呼吸比 (SpO₂ / RR)",
}

# 臨床任務分層 (聚焦院前 24h 核心急重症，將住院與遠期預後收合以消除多任務誤報雜訊)
ACUTE_COMPOSITE_INDICES = [0, 1, 2, 3, 4, 5, 6, 8]   # 8 項核心急重症: 低血氧/ECMO/升壓/強心/插管/驟停/ICU24h/1d死亡
ACUTE_CRITICAL_MASK_INDICES = [6, 8]                 # T07 icu_24h, T09 mortality_1d: 1.5h 窗內已入 ICU/死亡之遮蔽不可當陰性
# 院前缺生命徵象模式（R2_No_All_Vitals）三級操作防呆邊界（源自 Modality Stress Test N=25,896 實證）
PRE_HOSP_VITAL_PREFIXES = (
    "vitals_temperature", "vitals_heartrate", "vitals_resprate",
    "vitals_o2sat", "vitals_sbp", "vitals_dbp",
)
NOVITALS_ABSTAIN_INDICES = [0, 1]                    # 紅燈主動棄權: T01 嚴重低血氧 (缺SpO2 AUC=0.621), T02 ECMO (罕見n=29)
NOVITALS_DEGRADED_INDICES = [2, 3, 6, 7]             # 黃燈降級催測血壓: T03 升壓劑, T04 強心劑, T07 ICU 24h, T08 ICU Stay
NOVITALS_GREEN_INDICES = [4, 5, 8, 9, 10, 11, 12, 13, 14]  # 綠燈獨立補位: T05 插管, T06 心搏停止, T09-T15 死亡率
SHORT_STAY_INDICES = [7, 9, 14]                      # 3 項住院與短期追蹤: ICU Stay / 7d死亡 / 住院死亡
LONG_TERM_INDICES = [10, 11, 12, 13]                 # 4 項遠期預後: 28d / 90d / 180d / 365d 死亡
SECONDARY_TASK_INDICES = SHORT_STAY_INDICES + LONG_TERM_INDICES

DEFAULT_RED_QUOTA_PCT = 3.0                          # 預設紅燈配額: 全體急診前 3% (PR >= 97)
DEFAULT_YELLOW_QUOTA_PCT = 10.0                      # 預設黃燈配額: 全體急診前 10% (PR >= 90)

# 側邊欄「全測試集標籤分類檢索」每頁顯示筆數 (分頁瀏覽可無卡頓覆蓋全部數萬筆測試集個案)
TEST_CATALOG_PAGE_SIZE = 200

ETHNICITY_LABELS = {0: "Asian", 1: "Black/African", 2: "Hispanic/Latino", 3: "Other", 4: "White"}
GENDER_LABELS = {0: "Female (0)", 1: "Male (1)"}

DEFAULT_V43_CONFIG = {
    "model_version": "v4.3",
    "in_channels": 12,
    "hidden_channels": 64,
    "d_model": 128,
    "n_heads": 4,
    "transformer_layers": 2,
    "dropout": 0.30,
    "num_tasks": 15,
    "cat_num_embeddings": 16,
    "cat_emb_dim": 4,
    "cat_emb_init_std": 0.20,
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
    "debias_age": False,
    "dae_base_ch": 32,
    "qrs_gate_thresh": 1.20,
    "qrs_gate_init_scale": 0.85,
    "ecg_clip_value": 12.0,
    "cont_clip_value": 5.0,
    "ensemble_prob_space": True,
}


# ==========================================
# 2. v4.3 資料編碼、衍生生理特徵、校準、單調性與 Youden's J 計算
# ==========================================
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def apply_clinical_monotonicity(probs: np.ndarray) -> np.ndarray:
    """
    與 train_atten_film_1DAE_v4_3.py 100% 等價之臨床單調性約束:
      1. 死亡風險時間軸遞增: P(1d) <= P(7d) <= P(28d) <= P(90d) <= P(180d) <= P(365d)
      2. ICU 包含性: P(icu_stay) >= P(icu_24h)
    """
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
    lg = np.atleast_2d(raw_logits).astype(np.float32)
    cal_logits = lg / temps.reshape(1, -1) + biases.reshape(1, -1)
    probs = sigmoid_np(cal_logits).astype(np.float32)
    if enforce_monotonicity:
        probs = apply_clinical_monotonicity(probs)
    return probs[0] if is_1d else probs


def encode_cat_row(raw_vec: np.ndarray, max_emb: int = 16) -> np.ndarray:
    arr = np.asarray(raw_vec, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int64)
    is_nan = np.isnan(arr)
    filled = np.rint(np.nan_to_num(arr, nan=0.0)).astype(np.int64) + 1
    filled = np.where(is_nan, 0, np.clip(filled, 1, max_emb - 1))
    return filled.astype(np.int64)


def append_derived_prehospital_vitals(
    clin_cont_raw: np.ndarray,
    clin_cont_names: list,
    raw_count: int,
):
    """與 train_atten_film_1DAE_v4_3.py 100% 同步之 4 項院前衍生生理指標計算。"""
    is_1d = (clin_cont_raw.ndim == 1)
    mat = np.atleast_2d(clin_cont_raw).astype(np.float32)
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
        hr, sbp = mat[:, hr_i], mat[:, sbp_i]
        valid = (~np.isnan(hr)) & (~np.isnan(sbp)) & (sbp > 20.0)
        si = np.full(len(mat), np.nan, dtype=np.float32)
        si[valid] = np.clip(hr[valid] / np.clip(sbp[valid], 40.0, 300.0), 0.1, 4.0)
        derived_cols.append(si)
        derived_names.append("derived_shock_index")

    if sbp_i is not None and dbp_i is not None:
        sbp, dbp = mat[:, sbp_i], mat[:, dbp_i]
        valid = (~np.isnan(sbp)) & (~np.isnan(dbp))
        pp = np.full(len(mat), np.nan, dtype=np.float32)
        pp[valid] = np.clip(sbp[valid] - dbp[valid], -20.0, 200.0)
        map_v = np.full(len(mat), np.nan, dtype=np.float32)
        map_v[valid] = np.clip((sbp[valid] + 2.0 * dbp[valid]) / 3.0, 20.0, 220.0)
        derived_cols.extend([pp, map_v])
        derived_names.extend(["derived_pulse_pressure", "derived_map"])

    if spo2_i is not None and rr_i is not None:
        spo2, rr = mat[:, spo2_i], mat[:, rr_i]
        valid = (~np.isnan(spo2)) & (~np.isnan(rr)) & (rr > 0.0)
        rox = np.full(len(mat), np.nan, dtype=np.float32)
        rox[valid] = np.clip(spo2[valid] / np.clip(rr[valid], 4.0, 80.0), 0.5, 25.0)
        derived_cols.append(rox)
        derived_names.append("derived_spo2_rr_ratio")

    if len(derived_cols) == 0:
        return (mat[0] if is_1d else mat), raw_count, []

    derived_mat = np.column_stack(derived_cols).astype(np.float32)
    new_mat = np.hstack([mat[:, :raw_count], derived_mat, mat[:, raw_count:]]).astype(np.float32)
    return (new_mat[0] if is_1d else new_mat), raw_count + len(derived_cols), derived_names


def apply_single_scaler(
    vec: np.ndarray,
    medians: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    scale_first_k: int,
    clip_v: float = 5.0,
) -> np.ndarray:
    """與 fit_and_apply_fold_scaler 100% 等價之單筆標準化 (僅縮放前 k 維，保留 NaN 旗標原值)。"""
    out = np.asarray(vec, dtype=np.float32).copy()
    if out.size == 0:
        return out
    k = min(int(scale_first_k), out.size)
    if k > 0:
        sub = out[:k]
        nan_mask = np.isnan(sub)
        if np.any(nan_mask):
            sub[nan_mask] = medians[:k][nan_mask]
        out[:k] = np.clip((sub - means[:k]) / stds[:k], -clip_v, clip_v)
    if out.size > k:
        out[k:] = np.nan_to_num(out[k:], nan=0.0)
    return out.astype(np.float32)


def compute_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    """計算 OOF Youden's J (max(TPR + TNR - 1)) 作為三區段交通燈之「黃燈高敏感篩檢線 τ_low」。"""
    mask = ~np.isnan(y_true) & np.isfinite(y_prob)
    if np.sum(mask) == 0 or len(np.unique(y_true[mask])) < 2:
        return 0.05, np.nan, np.nan
    yt = (y_true[mask] > 0.5).astype(np.int32)
    yp = y_prob[mask]
    fpr, tpr, thresholds = roc_curve(yt, yp)
    idx = int(np.argmax(tpr - fpr))
    th = float(thresholds[idx])
    if not np.isfinite(th):
        th = float(np.median(yp))
    return th, float(tpr[idx]), float(1.0 - fpr[idx])


def compute_composite_raw_union(probs: np.ndarray, indices=ACUTE_COMPOSITE_INDICES) -> np.ndarray:
    """由多項獨立校準機率合成 24h 核心急重症聯集原始分數: 1 - prod(1 - p_i)。"""
    is_1d = (probs.ndim == 1)
    p2d = np.atleast_2d(probs).astype(np.float64)
    sub = np.clip(p2d[:, indices], 1e-6, 1.0 - 1e-6)
    union_p = 1.0 - np.prod(1.0 - sub, axis=-1)
    union_p = np.clip(union_p, 1e-6, 1.0 - 1e-6).astype(np.float32)
    return float(union_p[0]) if is_1d else union_p


def compute_composite_binary_label(
    Y_mat: np.ndarray,
    indices=ACUTE_COMPOSITE_INDICES,
    critical_mask_indices=ACUTE_CRITICAL_MASK_INDICES,
) -> np.ndarray:
    """
    定義 24h 核心急重症複合真值：
      - 8 項任一項為 1 → 1（明確陽性）
      - 若無任何陽性，且 8 項全為 NaN 或關鍵事件（T07 icu_24h / T09 mortality_1d）為 NaN
        （到院 1.5h 內已入 ICU 或死亡）→ NaN（避免誤算成陰性／假陽性）
      - 其餘情況（含僅 T01=NaN、代表 1.5h 內輕症快速離院無後續 SpO₂ 紀錄者）→ 0
    """
    is_1d = (Y_mat.ndim == 1)
    y2d = np.atleast_2d(Y_mat).astype(np.float32)
    sub = y2d[:, indices]
    all_nan = np.all(np.isnan(sub), axis=-1)
    any_pos = np.any(sub == 1, axis=-1)

    crit_idx = [i for i in (critical_mask_indices or []) if (i in indices and i < y2d.shape[1])]
    if len(crit_idx) > 0:
        crit_nan = np.any(np.isnan(y2d[:, crit_idx]), axis=-1)
    else:
        crit_nan = np.zeros(y2d.shape[0], dtype=bool)

    indeterminate = all_nan | ((~any_pos) & crit_nan)
    out = np.where(indeterminate, np.nan, any_pos.astype(np.float32)).astype(np.float32)
    return float(out[0]) if is_1d else out


def fit_composite_calibrator(y_comp: np.ndarray, raw_union: np.ndarray) -> tuple:
    """
    嚴格僅在 TrainVal OOF 上對聯集原始分數做 2 參數 Logit 校準 (Temp, Bias)，
    消除跨任務正相關造成 Noisy-OR 高估，確保 24h 複合機率對齊真實急診複合盛行率。
    """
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
    temp = float(np.exp(np.clip(res.x[0], -1.5, 1.5)))
    bias = float(np.clip(res.x[1], -6.0, 4.0))
    return temp, bias


def apply_composite_calibrator(
    probs: np.ndarray,
    temp: float,
    bias: float,
    indices=ACUTE_COMPOSITE_INDICES,
) -> np.ndarray:
    """將 15 項校準機率映射為已校準的 24h 急重症複合機率。"""
    is_1d = (probs.ndim == 1)
    ru = compute_composite_raw_union(np.atleast_2d(probs), indices=indices).astype(np.float64)
    ru = np.clip(ru, 1e-6, 1.0 - 1e-6)
    lg = np.log(ru / (1.0 - ru))
    cal_p = sigmoid_np(lg / float(temp) + float(bias)).astype(np.float32)
    return float(cal_p[0]) if is_1d else cal_p


def lookup_percentile_from_sorted(sorted_ref: np.ndarray, val: float) -> float:
    """由已排序之 OOF 參考分佈快速查表計算精確風險百分位 PR (0.0 ~ 100.0)。"""
    if sorted_ref is None or len(sorted_ref) == 0 or not np.isfinite(val):
        return float("nan")
    pos = int(np.searchsorted(sorted_ref, float(val), side="right"))
    return float(np.clip(100.0 * pos / len(sorted_ref), 0.0, 100.0))


def format_top_rank(pr: float) -> str:
    """將風險百分位 PR 轉為臨床直覺的 Top X% 排名文字。"""
    if not np.isfinite(pr):
        return "-"
    top_pct = max(0.1, 100.0 - float(pr))
    if top_pct < 10.0:
        return f"Top {top_pct:.1f}%"
    return f"Top {top_pct:.0f}%"


def evaluate_quota_stratification(
    y_true_bin: np.ndarray,
    probs: np.ndarray,
    oof_sorted_ref: np.ndarray,
    red_quota_pct: float = 3.0,
    yellow_quota_pct: float = 10.0,
) -> dict:
    """
    嚴格以 OOF 風險百分位定錨紅/黃燈切點，評估獨立測試集在受控警報配額下的
    陽性預測值 (PPV)、事件捕獲率 (Recall)、基線富集倍數 (Lift) 與綠燈排除安全度 (NPV)。
    """
    if y_true_bin is None or probs is None or oof_sorted_ref is None or len(oof_sorted_ref) == 0:
        return None
    mask = ~np.isnan(y_true_bin) & np.isfinite(probs)
    if int(np.sum(mask)) == 0:
        return None

    yt = (y_true_bin[mask] > 0.5).astype(np.int32)
    yp = probs[mask].astype(np.float64)
    n_valid = int(len(yt))
    n_pos = int(np.sum(yt == 1))
    prev = float(n_pos / max(n_valid, 1))

    th_red = float(np.quantile(oof_sorted_ref, np.clip(1.0 - red_quota_pct / 100.0, 0.0, 1.0)))
    th_yellow = float(np.quantile(oof_sorted_ref, np.clip(1.0 - yellow_quota_pct / 100.0, 0.0, 1.0)))
    th_yellow = min(th_yellow, th_red)

    roc_auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")
    pr_auc = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")

    in_red = yp >= th_red
    in_yr = yp >= th_yellow
    in_green = ~in_yr

    n_red = int(np.sum(in_red))
    tp_red = int(np.sum(in_red & (yt == 1)))
    red_ppv = tp_red / n_red if n_red > 0 else 0.0
    red_cap = tp_red / n_pos if n_pos > 0 else 0.0
    red_lift = red_ppv / max(prev, 1e-8)

    n_yr = int(np.sum(in_yr))
    tp_yr = int(np.sum(in_yr & (yt == 1)))
    yr_ppv = tp_yr / n_yr if n_yr > 0 else 0.0
    yr_cap = tp_yr / n_pos if n_pos > 0 else 0.0
    yr_lift = yr_ppv / max(prev, 1e-8)

    n_green = int(np.sum(in_green))
    tn_green = int(np.sum(in_green & (yt == 0)))
    green_npv = tn_green / n_green if n_green > 0 else 1.0

    return {
        "n_valid": n_valid,
        "n_pos": n_pos,
        "prev_pct": 100.0 * prev,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "th_red": th_red,
        "th_yellow": th_yellow,
        "red_alert_pct": 100.0 * n_red / max(n_valid, 1),
        "red_ppv_pct": 100.0 * red_ppv,
        "red_capture_pct": 100.0 * red_cap,
        "red_lift": red_lift,
        "yr_alert_pct": 100.0 * n_yr / max(n_valid, 1),
        "yr_ppv_pct": 100.0 * yr_ppv,
        "yr_capture_pct": 100.0 * yr_cap,
        "yr_lift": yr_lift,
        "green_npv_pct": 100.0 * green_npv,
    }

def compute_dca_net_benefit(y_true_bin: np.ndarray, probs: np.ndarray, pt: float) -> dict:
    """
    計算 Decision Curve Analysis (Vickers & Elkin, 2006) 臨床淨效益:
      NB_model(p_t) = TP/N - (FP/N) * (p_t / (1 - p_t))
      NB_all(p_t)   = Prev - (1 - Prev) * (p_t / (1 - p_t))
    """
    if y_true_bin is None or probs is None:
        return None
    mask = ~np.isnan(y_true_bin) & np.isfinite(probs)
    if int(np.sum(mask)) == 0:
        return None
    yt = (y_true_bin[mask] > 0.5).astype(np.int32)
    yp = probs[mask].astype(np.float64)
    n = float(len(yt))
    prev = float(np.mean(yt == 1))
    pt_c = float(np.clip(pt, 1e-4, 0.999))
    odds = pt_c / (1.0 - pt_c)

    pred = yp >= pt_c
    tp = float(np.sum(pred & (yt == 1)))
    fp = float(np.sum(pred & (yt == 0)))
    nb_model = (tp / n) - (fp / n) * odds
    nb_all = prev - (1.0 - prev) * odds
    nb_gain = nb_model - max(0.0, nb_all)
    net_interventions_avoided_per_100 = 100.0 * (nb_model - nb_all) / max(odds, 1e-6)
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(np.sum(yt == 1)) if np.sum(yt == 1) > 0 else 0.0
    alert_rate = (tp + fp) / n
    return {
        "pt": pt_c,
        "nna": 1.0 / pt_c,
        "nb_model": nb_model,
        "nb_all": nb_all,
        "nb_gain": nb_gain,
        "avoided_per_100": net_interventions_avoided_per_100,
        "ppv_pct": 100.0 * ppv,
        "recall_pct": 100.0 * rec,
        "alert_pct": 100.0 * alert_rate,
    }



def localize_test_catalog_labels(catalog: dict, lang: str = None) -> dict:
    """依據目前語系動態產生測試集標籤分類名稱，避免被 @st.cache_resource 快取鎖死。"""
    cur_l = lang if lang is not None else get_lang()
    is_zh = (cur_l == "zh")
    cat_indices = catalog["category_indices"]
    labels = {
        "ALL": (
            f"🌐 全部測試集個案 ({len(cat_indices['ALL']):,} 筆)"
            if is_zh else f"🌐 All Hold-out Test Cases ({len(cat_indices['ALL']):,})"
        ),
        "COMP_POS": (
            f"🔴 任一 24h 核心急重症 ({len(cat_indices['COMP_POS']):,} 筆)"
            if is_zh else f"🔴 Any 24h Core Acute Event ({len(cat_indices['COMP_POS']):,})"
        ),
        "MULTI_ACUTE": (
            f"🔥 多重 24h 急重症 ≥2項 ({len(cat_indices['MULTI_ACUTE']):,} 筆)"
            if is_zh else f"🔥 Multiple 24h Acute Events ≥2 ({len(cat_indices['MULTI_ACUTE']):,})"
        ),
        "NO_ACUTE": (
            f"⚪ 無 24h 急重症・全部 ({len(cat_indices['NO_ACUTE']):,} 筆)"
            if is_zh else f"⚪ No 24h Acute Event (All) ({len(cat_indices['NO_ACUTE']):,})"
        ),
        "SEC_ONLY": (
            f"🟠 僅住院/遠期惡化・無24h ({len(cat_indices['SEC_ONLY']):,} 筆)"
            if is_zh else f"🟠 In-Hosp / Long-Term Only ({len(cat_indices['SEC_ONLY']):,})"
        ),
        "ALL_NEG": (
            f"🟢 15項全陰性・無惡化 ({len(cat_indices['ALL_NEG']):,} 筆)"
            if is_zh else f"🟢 All 15 Negative / No Event ({len(cat_indices['ALL_NEG']):,})"
        ),
    }
    if "TRAUMA_POS" in cat_indices:
        labels["TRAUMA_POS"] = (
            f"🩹 急性創傷個案・Trauma ({len(cat_indices['TRAUMA_POS']):,} 筆)"
            if is_zh else f"🩹 Acute Trauma Cases ({len(cat_indices['TRAUMA_POS']):,})"
        )
    if "TRAUMA_NEG" in cat_indices:
        labels["TRAUMA_NEG"] = (
            f"🫀 非創傷個案・Non-Trauma ({len(cat_indices['TRAUMA_NEG']):,} 筆)"
            if is_zh else f"🫀 Non-Trauma Cases ({len(cat_indices['TRAUMA_NEG']):,})"
        )
    for t_i in range(len(TASK_NAMES)):
        key_t = f"TASK_{t_i:02d}"
        if key_t in cat_indices:
            cnt = len(cat_indices[key_t])
            grp_tag = "24h" if t_i in ACUTE_COMPOSITE_INDICES else ("後續" if is_zh else "Post")
            short_nm = get_task_name(f"Task_{t_i+1:02d}", lang=cur_l).split(" (")[0]
            labels[key_t] = (
                f"🏷️ [{grp_tag}] {short_nm} ({cnt:,} 筆)"
                if is_zh else f"🏷️ [{grp_tag}] {short_nm} ({cnt:,})"
            )
    return labels


def build_test_label_catalog(
    n_test: int,
    test_y_matrix: np.ndarray,
    test_comp_probs: np.ndarray,
    oof_comp_sorted: np.ndarray,
    test_probs_matrix: np.ndarray = None,
    oof_task_sorted: np.ndarray = None,
    test_is_trauma: np.ndarray = None,
) -> dict:
    """
    為整個獨立測試集建立向量化標籤分類檢索索引 (涵蓋全部 N_test 筆個案)：
      - 綜合分類：全部測試集、任一 24h 核心急重症、多重急重症 (≥2 項)、無 24h 急重症、僅住院/遠期惡化、15 項全陰性
      - 個別標籤：Task 01 ~ Task 15 各自陽性個案 (GT = 1)
      - 標籤顯示文字已改由 localize_test_catalog_labels() 動態產生，支援即時中英切換
    """
    n_test = int(max(0, n_test))
    all_idx = np.arange(n_test, dtype=np.int32)

    if test_y_matrix is not None and len(test_y_matrix) == n_test:
        y_mat = test_y_matrix.astype(np.float32)
        comp_y = compute_composite_binary_label(y_mat, indices=ACUTE_COMPOSITE_INDICES)
        acute_cnt = np.nansum(y_mat[:, ACUTE_COMPOSITE_INDICES] == 1, axis=1).astype(np.int16)
        sec_cnt = np.nansum(y_mat[:, SECONDARY_TASK_INDICES] == 1, axis=1).astype(np.int16)
        all_neg = (np.nansum(y_mat == 1, axis=1) == 0) & (comp_y == 0)
    else:
        y_mat = None
        comp_y = np.full(n_test, np.nan, dtype=np.float32)
        acute_cnt = np.zeros(n_test, dtype=np.int16)
        sec_cnt = np.zeros(n_test, dtype=np.int16)
        all_neg = np.zeros(n_test, dtype=bool)

    if test_comp_probs is not None and len(test_comp_probs) == n_test:
        comp_probs = test_comp_probs.astype(np.float32)
    else:
        comp_probs = np.full(n_test, np.nan, dtype=np.float32)

    comp_prs = np.full(n_test, np.nan, dtype=np.float32)
    if oof_comp_sorted is not None and len(oof_comp_sorted) > 0 and n_test > 0:
        valid_c = np.isfinite(comp_probs)
        if np.any(valid_c):
            pos_c = np.searchsorted(oof_comp_sorted, comp_probs[valid_c], side="right")
            comp_prs[valid_c] = np.clip(100.0 * pos_c / len(oof_comp_sorted), 0.0, 100.0).astype(np.float32)

    n_tasks = len(TASK_NAMES)
    if (
        test_probs_matrix is not None
        and test_probs_matrix.ndim == 2
        and test_probs_matrix.shape[0] == n_test
    ):
        task_probs = test_probs_matrix.astype(np.float32)
        n_tasks = task_probs.shape[1]
    else:
        task_probs = np.full((n_test, n_tasks), np.nan, dtype=np.float32)

    task_prs = np.full((n_test, n_tasks), np.nan, dtype=np.float32)
    if (
        oof_task_sorted is not None
        and oof_task_sorted.ndim == 2
        and oof_task_sorted.shape[0] > 0
        and n_test > 0
    ):
        n_oof_rows = float(oof_task_sorted.shape[0])
        for t_i in range(min(n_tasks, oof_task_sorted.shape[1])):
            col_p = task_probs[:, t_i]
            valid_t = np.isfinite(col_p)
            if np.any(valid_t):
                pos_t = np.searchsorted(oof_task_sorted[:, t_i], col_p[valid_t], side="right")
                task_prs[valid_t, t_i] = np.clip(100.0 * pos_t / n_oof_rows, 0.0, 100.0).astype(np.float32)

    category_indices = {
        "ALL": all_idx,
        "COMP_POS": np.where(comp_y == 1)[0].astype(np.int32),
        "MULTI_ACUTE": np.where(acute_cnt >= 2)[0].astype(np.int32),
        "NO_ACUTE": np.where(comp_y == 0)[0].astype(np.int32),
        "SEC_ONLY": np.where((comp_y == 0) & (sec_cnt >= 1))[0].astype(np.int32),
        "ALL_NEG": np.where(all_neg)[0].astype(np.int32),
    }

    category_order = ["ALL", "COMP_POS", "MULTI_ACUTE", "NO_ACUTE", "SEC_ONLY", "ALL_NEG"]
    if test_is_trauma is not None and len(test_is_trauma) == n_test:
        tr_arr = np.asarray(test_is_trauma)
        category_indices["TRAUMA_POS"] = np.where(tr_arr == 1)[0].astype(np.int32)
        category_indices["TRAUMA_NEG"] = np.where(tr_arr == 0)[0].astype(np.int32)
        category_order = ["ALL", "TRAUMA_POS", "TRAUMA_NEG", "COMP_POS", "MULTI_ACUTE", "NO_ACUTE", "SEC_ONLY", "ALL_NEG"]

    for t_i in range(len(TASK_NAMES)):
        key_t = f"TASK_{t_i:02d}"
        if y_mat is not None and t_i < y_mat.shape[1]:
            idx_t = np.where(y_mat[:, t_i] == 1)[0].astype(np.int32)
        else:
            idx_t = np.zeros((0,), dtype=np.int32)
        category_indices[key_t] = idx_t
        category_order.append(key_t)

    catalog = {
        "n_test": n_test,
        "y_matrix": y_mat,
        "comp_y": comp_y,
        "acute_cnt": acute_cnt,
        "sec_cnt": sec_cnt,
        "all_neg": all_neg,
        "comp_probs": comp_probs,
        "comp_prs": comp_prs,
        "task_probs": task_probs,
        "task_prs": task_prs,
        "category_order": category_order,
        "category_indices": category_indices,
    }
    catalog["category_labels"] = localize_test_catalog_labels(catalog, lang="zh")
    return catalog


def augment_catalog_with_fp_fn(
    catalog: dict,
    comp_th_red: float,
    comp_th_yellow: float,
    t06_th_red: float,
    t06_th_yellow: float,
    lang: str = None,
) -> dict:
    """
    依據當前作用中之檢傷閾值（DCA / PR 配額 / 官方雙閾值）與當前語系，即時為測試集標籤分類
    注入「假陽性 (FP)」與「假陰性 (FN)」檢索分類，並動態更新所有類別標籤文字。
    """
    cur_l = lang if lang is not None else get_lang()
    is_zh = (cur_l == "zh")

    cat_indices = dict(catalog["category_indices"])
    cat_labels = localize_test_catalog_labels(catalog, lang=cur_l)
    base_order = list(catalog["category_order"])

    comp_y = catalog["comp_y"]
    comp_p = catalog["comp_probs"]
    y_mat = catalog["y_matrix"]
    task_p = catalog["task_probs"]

    valid_comp = np.isfinite(comp_y) & np.isfinite(comp_p)
    fp_comp_red = np.where(valid_comp & (comp_y == 0) & (comp_p >= comp_th_red))[0].astype(np.int32)
    fp_comp_any = np.where(valid_comp & (comp_y == 0) & (comp_p >= comp_th_yellow))[0].astype(np.int32)
    fn_comp = np.where(valid_comp & (comp_y == 1) & (comp_p < comp_th_yellow))[0].astype(np.int32)

    if y_mat is not None and y_mat.shape[1] > 5 and task_p is not None and task_p.shape[1] > 5:
        y_t06 = y_mat[:, 5]
        p_t06 = task_p[:, 5]
        valid_t06 = np.isfinite(y_t06) & np.isfinite(p_t06)
        fp_t06 = np.where(valid_t06 & (y_t06 == 0) & (p_t06 >= t06_th_red))[0].astype(np.int32)
        fn_t06 = np.where(valid_t06 & (y_t06 == 1) & (p_t06 < t06_th_yellow))[0].astype(np.int32)
    else:
        fp_t06 = np.zeros((0,), dtype=np.int32)
        fn_t06 = np.zeros((0,), dtype=np.int32)

    cat_indices["FP_COMP_RED"] = fp_comp_red
    cat_indices["FP_COMP_ANY"] = fp_comp_any
    cat_indices["FN_COMP"] = fn_comp
    cat_indices["FP_T06"] = fp_t06
    cat_indices["FN_T06"] = fn_t06

    cat_labels["FP_COMP_RED"] = (
        f"⚡ 假陽性・24h紅燈誤報 ({len(fp_comp_red):,} 筆)"
        if is_zh else f"⚡ FP: 24h Red Alert ({len(fp_comp_red):,})"
    )
    cat_labels["FP_COMP_ANY"] = (
        f"🟡 假陽性・24h黃/紅燈誤報 ({len(fp_comp_any):,} 筆)"
        if is_zh else f"🟡 FP: 24h Yellow/Red ({len(fp_comp_any):,})"
    )
    cat_labels["FN_COMP"] = (
        f"🕳️ 假陰性・24h綠燈漏報 ({len(fn_comp):,} 筆)"
        if is_zh else f"🕳️ FN: 24h Green Miss ({len(fn_comp):,})"
    )
    cat_labels["FP_T06"] = (
        f"⚡ 假陽性・T06心搏停止紅燈誤報 ({len(fp_t06):,} 筆)"
        if is_zh else f"⚡ FP: T06 Arrest Red ({len(fp_t06):,})"
    )
    cat_labels["FN_T06"] = (
        f"🕳️ 假陰性・T06心搏停止綠燈漏報 ({len(fn_t06):,} 筆)"
        if is_zh else f"🕳️ FN: T06 Arrest Green ({len(fn_t06):,})"
    )

    fp_fn_keys = ["FP_COMP_RED", "FP_COMP_ANY", "FN_COMP", "FP_T06", "FN_T06"]
    cleaned_order = [k for k in base_order if k not in fp_fn_keys]
    insert_pos = cleaned_order.index("COMP_POS") if "COMP_POS" in cleaned_order else 1
    new_order = cleaned_order[:insert_pos] + fp_fn_keys + cleaned_order[insert_pos:]

    out = dict(catalog)
    out["category_indices"] = cat_indices
    out["category_labels"] = cat_labels
    out["category_order"] = new_order
    return out


def filter_test_catalog(
    catalog: dict,
    category_key: str,
    zone_key: str,
    sort_key: str,
    red_quota_pct: float = DEFAULT_RED_QUOTA_PCT,
    yellow_quota_pct: float = DEFAULT_YELLOW_QUOTA_PCT,
    lang: str = None,
) -> tuple:
    """
    依標籤分類、風險分層 (紅/黃/綠) 與排序方式，向量化檢索全部符合條件之測試集索引。
    回傳: (filtered_indices, active_prs, active_probs, pr_scope_label, single_task_idx)
    """
    cur_l = lang if lang is not None else get_lang()
    is_zh = (cur_l == "zh")
    base_idx = catalog["category_indices"].get(category_key, catalog["category_indices"]["ALL"])

    single_task_idx = None
    if category_key.startswith("TASK_"):
        single_task_idx = int(category_key.split("_")[1])
        active_prs = catalog["task_prs"][:, single_task_idx]
        active_probs = catalog["task_probs"][:, single_task_idx]
        short_nm = get_task_name(f"Task_{single_task_idx+1:02d}", lang=cur_l).split(" (")[0]
        pr_scope_label = f"{short_nm} 單項風險" if is_zh else f"{short_nm} Risk"
    elif category_key in ("FP_T06", "FN_T06"):
        single_task_idx = 5
        active_prs = catalog["task_prs"][:, 5]
        active_probs = catalog["task_probs"][:, 5]
        pr_scope_label = "06 心搏停止 單項風險" if is_zh else "06 Cardiac Arrest Risk"
    else:
        active_prs = catalog["comp_prs"]
        active_probs = catalog["comp_probs"]
        pr_scope_label = "24h 複合風險" if is_zh else "24h Composite Risk"

    if len(base_idx) == 0:
        return base_idx, active_prs, active_probs, pr_scope_label, single_task_idx

    r_cut = 100.0 - float(red_quota_pct)
    y_cut = min(r_cut, 100.0 - float(yellow_quota_pct))
    sub_prs = active_prs[base_idx]
    has_prs = bool(np.any(np.isfinite(sub_prs)))

    if zone_key != "ALL_ZONES" and has_prs:
        if zone_key == "RED":
            z_mask = np.isfinite(sub_prs) & (sub_prs >= r_cut)
        elif zone_key == "YELLOW":
            z_mask = np.isfinite(sub_prs) & (sub_prs >= y_cut) & (sub_prs < r_cut)
        elif zone_key == "RED_OR_YELLOW":
            z_mask = np.isfinite(sub_prs) & (sub_prs >= y_cut)
        elif zone_key == "GREEN":
            z_mask = np.isfinite(sub_prs) & (sub_prs < y_cut)
        else:
            z_mask = np.ones(len(base_idx), dtype=bool)
        filt_idx = base_idx[z_mask]
    else:
        filt_idx = base_idx

    if len(filt_idx) <= 1:
        return filt_idx, active_prs, active_probs, pr_scope_label, single_task_idx

    if sort_key == "IDX_ASC":
        ordered_idx = np.sort(filt_idx)
    elif sort_key == "COMP_DESC":
        scores = np.nan_to_num(catalog["comp_probs"][filt_idx], nan=-1.0)
        ordered_idx = filt_idx[np.argsort(-scores, kind="stable")]
    elif sort_key == "RISK_ASC":
        scores = np.nan_to_num(active_probs[filt_idx], nan=2.0)
        ordered_idx = filt_idx[np.argsort(scores, kind="stable")]
    else:
        scores = np.nan_to_num(active_probs[filt_idx], nan=-1.0)
        ordered_idx = filt_idx[np.argsort(-scores, kind="stable")]

    return ordered_idx.astype(np.int32), active_prs, active_probs, pr_scope_label, single_task_idx


def format_catalog_case_label(
    rank_no: int,
    test_idx: int,
    catalog: dict,
    active_prs: np.ndarray,
    active_probs: np.ndarray,
    single_task_idx,
    red_quota_pct: float = DEFAULT_RED_QUOTA_PCT,
    yellow_quota_pct: float = DEFAULT_YELLOW_QUOTA_PCT,
    lang: str = None,
) -> str:
    """為當前分頁內單筆檢索結果產出簡明燈號、排名與實際結局文字（支援中英切換）。"""
    cur_l = lang if lang is not None else get_lang()
    is_zh = (cur_l == "zh")

    r_cut = 100.0 - float(red_quota_pct)
    y_cut = min(r_cut, 100.0 - float(yellow_quota_pct))
    pr_val = float(active_prs[test_idx]) if test_idx < len(active_prs) else float("nan")
    prob_val = float(active_probs[test_idx]) if test_idx < len(active_probs) else float("nan")

    if np.isfinite(pr_val):
        icon = "🔴" if pr_val >= r_cut else ("🟡" if pr_val >= y_cut else "🟢")
        rank_str = format_top_rank(pr_val)
    else:
        icon = "📌"
        rank_str = f"P={prob_val*100:.1f}%" if np.isfinite(prob_val) else "-"

    prob_str = f" ({prob_val*100:.1f}%)" if (single_task_idx is not None and np.isfinite(prob_val)) else ""

    gt_desc = "未標註" if is_zh else "Unlabeled"
    y_mat = catalog["y_matrix"]
    if y_mat is not None and test_idx < len(y_mat):
        y_row = y_mat[test_idx]
        acute_hits = [
            get_task_short_name(f"Task_{t_i+1:02d}", lang=cur_l)
            for t_i in ACUTE_COMPOSITE_INDICES
            if np.isfinite(y_row[t_i]) and y_row[t_i] == 1
        ]
        if len(acute_hits) > 0:
            prefix = "急:" if is_zh else "Acute:"
            gt_desc = prefix + "/".join(acute_hits[:2]) + (f"+{len(acute_hits)-2}" if len(acute_hits) > 2 else "")
        else:
            sec_hits = [
                get_task_short_name(f"Task_{t_i+1:02d}", lang=cur_l)
                for t_i in SECONDARY_TASK_INDICES
                if np.isfinite(y_row[t_i]) and y_row[t_i] == 1
            ]
            if len(sec_hits) > 0:
                prefix = "後續:" if is_zh else "Post:"
                gt_desc = f"{prefix}{sec_hits[0]}" + (f"+{len(sec_hits)-1}" if len(sec_hits) > 1 else "")
            elif any((ci < len(y_row) and np.isnan(y_row[ci])) for ci in ACUTE_CRITICAL_MASK_INDICES):
                gt_desc = "窗前遮蔽(T07/09)" if is_zh else "Masked(T07/09)"
            elif np.any(np.isfinite(y_row[ACUTE_COMPOSITE_INDICES])):
                gt_desc = "15項全陰性" if is_zh else "All 15 Neg"

    return f"{rank_no:04d}｜{icon} #{test_idx}｜{rank_str}{prob_str}｜{gt_desc}"

# ==========================================
# 3. 模型架構定義 (100% 對齊 train_atten_film_1DAE_v4_3.py + DAE v2)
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
        self.last_qrs_gate = None
        self.last_rel_energy = None

    def forward(self, skip_feat):
        low_freq = self.smooth(skip_feat)
        qrs_slope_energy = torch.abs(skip_feat - low_freq)
        bg_energy = self.bg_pool(qrs_slope_energy) + 1e-4
        rel_energy = qrs_slope_energy / bg_energy
        qrs_gate = torch.sigmoid((rel_energy - self.gate_thresh) * 3.0)
        self.last_qrs_gate = qrs_gate.detach()
        self.last_rel_energy = rel_energy.detach()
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


class GroupedTaskHead(nn.Module):
    def __init__(self, d_model: int, out_dim: int, dropout: float = 0.30):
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


class DebiasedPrehospitalCrossAttnNetV43(nn.Module):
    def __init__(
        self,
        num_demo_cat: int,
        num_demo_cont: int,
        num_clin_cat: int,
        num_clin_cont: int,
        num_clin_cont_raw: int,
        in_channels: int = 12,
        hidden_channels: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        transformer_layers: int = 2,
        num_tasks: int = 15,
        cat_num_embeddings: int = 16,
        cat_emb_dim: int = 4,
        dropout: float = 0.30,
        cat_emb_init_std: float = 0.20,
        plr_n_frequencies: int = 6,
        plr_embed_dim: int = 6,
        plr_sigma: float = 0.10,
        plr_init_gate: float = 0.10,
        clin_col_dropout: float = 0.12,
        modality_dropout: float = 0.12,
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
        self.debias_age = debias_age
        self.ecg_clip_value = ecg_clip_value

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

        self.clin_cat_embeddings = nn.ModuleList([
            nn.Embedding(cat_num_embeddings, cat_emb_dim) for _ in range(num_clin_cat)
        ])
        for emb in self.clin_cat_embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=cat_emb_init_std)
            with torch.no_grad():
                emb.weight[0].zero_()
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

        self.head_acute = GroupedTaskHead(d_model, 6, dropout=dropout)
        self.head_icu = GroupedTaskHead(d_model, 2, dropout=dropout)
        self.head_mortality = GroupedTaskHead(d_model, 7, dropout=dropout)

    @torch.no_grad()
    def forward_explain(
        self,
        ecg_raw: torch.Tensor,
        x_demo_cont: torch.Tensor,
        x_clin_cat: torch.Tensor,
        x_clin_cont: torch.Tensor,
        force_pure_ecg: bool = False,
    ):
        self.eval()
        ecg_filt = self.frontend_filter(ecg_raw.float())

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
            ecg_denoised_norm, dae_bottleneck = self.pretrained_dae.forward_with_latent(ecg_norm)
        ecg_denoised_norm = ecg_denoised_norm.float()
        dae_bottleneck = dae_bottleneck.float()
        ecg_denoised_mv = ecg_denoised_norm * stds + means

        dae_skip1_gate = self.pretrained_dae.skip1.last_qrs_gate
        if dae_skip1_gate is not None:
            dae_gate_1d = dae_skip1_gate.float().mean(dim=1)[..., :ecg_raw.shape[-1]]
        else:
            dae_gate_1d = torch.zeros((ecg_raw.size(0), ecg_raw.size(-1)), device=ecg_raw.device)

        h_625 = self.ecg_encoder(ecg_denoised_norm) + self.dae_latent_proj(dae_bottleneck)
        h_625 = self.ecg_multiscale(h_625)

        ecg_seq = self.token_downsample(h_625).transpose(1, 2)
        seq_len = ecg_seq.size(1)
        ecg_seq = ecg_seq + self.pos_embedding[:, :seq_len, :]
        ecg_seq = self.ecg_seq_norm(self.ecg_transformer(ecg_seq))

        ecg_pooled_2d = self.robust_ecg_pool(ecg_seq)
        h_ecg_amp = self.ecg_amp_proj(ecg_amp_feats)
        h_ecg_global = self.ecg_global_proj(torch.cat([ecg_pooled_2d, h_ecg_amp], dim=-1))

        if force_pure_ecg:
            h_clin_base = torch.zeros_like(h_ecg_global)
            h_clin_plr = torch.zeros_like(h_ecg_global)
            h_clin = torch.zeros_like(h_ecg_global)
        else:
            base_parts = []
            if self.num_clin_cat > 0:
                base_parts.extend([emb(x_clin_cat[:, i]) for i, emb in enumerate(self.clin_cat_embeddings)])

            x_num_list = []
            if self.num_clin_cont_raw > 0:
                x_num_list.append(x_clin_cont[:, :self.num_clin_cont_raw])
            if (not self.debias_age) and self.num_demo_cont > 0:
                x_num_list.append(x_demo_cont)
            x_num_raw = torch.cat(x_num_list, dim=-1) if len(x_num_list) > 0 else None
            if x_num_raw is not None:
                base_parts.append(x_num_raw)

            if self.num_clin_nan_flags > 0:
                base_parts.append(x_clin_cont[:, self.num_clin_cont_raw:])

            h_clin_base = self.clin_base_proj(torch.cat(base_parts, dim=-1))
            if self.plr_embed is not None and x_num_raw is not None:
                plr_feat = self.plr_embed(x_num_raw)
                h_clin_plr = self.plr_proj(plr_feat)
                h_clin = self.clin_out_norm(h_clin_base + self.plr_gate * h_clin_plr)
            else:
                h_clin_plr = torch.zeros_like(h_clin_base)
                h_clin = h_clin_base

        is_clin_active = bool(h_clin.abs().sum().item() > 1e-6)
        q_vec = h_clin if is_clin_active else h_ecg_global

        attn_out, attn_weights = self.cross_attn(
            query=q_vec.unsqueeze(1), key=ecg_seq, value=ecg_seq,
            need_weights=True, average_attn_weights=False,
        )
        h_ecg_pure = self.attn_norm(h_ecg_global + attn_out.squeeze(1))

        film_params = self.film_generator(h_clin)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        gamma = 0.35 * torch.tanh(gamma)
        beta = 0.35 * torch.tanh(beta)
        if not is_clin_active:
            gamma = torch.zeros_like(gamma)
            beta = torch.zeros_like(beta)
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
        raw_probs = torch.sigmoid(logits)

        return {
            "logits": logits,
            "raw_probs": raw_probs,
            "ecg_filt": ecg_filt,
            "ecg_denoised_mv": ecg_denoised_mv,
            "attn_weights": attn_weights.squeeze(2),
            "gamma": gamma,
            "beta": beta,
            "dae_gate_1d": dae_gate_1d,
            "ecg_amp_feats": ecg_amp_feats,
            "h_ecg_pure": h_ecg_pure,
            "h_ecg_modulated": h_ecg_modulated,
            "h_clin": h_clin,
            "h_clin_base": h_clin_base,
            "h_clin_plr": h_clin_plr,
            "h_fused": h_fused,
            "is_clin_active": is_clin_active,
        }


# ==========================================
# 4. 資源、設定檔、v2 資料集、Fold 統計與雙閾值載入
# ==========================================
def get_v43_artifact_signature() -> tuple:
    """追蹤關鍵模型權重、各折 meta、後處理參數與評估檔 mtime，更新檔案後自動令 Streamlit 快取失效。"""
    tracked = (
        [
            RUN_CONFIG_PATH,
            DAE_CFG_PATH,
            DAE_WEIGHT_PATH,
            SUMMARY_CSV_PATH,
            DEPLOY_CAL_PATH,
            FOLD_CAL_JSON_PATH,
            NOVITALS_CAL_NPZ_PATH,
            NOVITALS_CAL_JSON_PATH,
            STRESS_SUMMARY_PATH,
            NOVITALS_RECAL_CSV_PATH,
            XGB_OVERVIEW_CSV_PATH,
            XGB_SLICE1_CSV_PATH,
            XGB_SLICE2_CSV_PATH,
            XGB_SLICE3_CSV_PATH,
            ABL_LC_OVERVIEW_CSV_PATH,
            ABL_LC_SLICE1_CSV_PATH,
            ABL_LC_SLICE2_CSV_PATH,
            ABL_LC_SLICE3_CSV_PATH,
            SCHEMA_PATH,
        ]
        + [MODEL_DIR / f"{FOLD_WEIGHT_PREFIX}_fold{f}.pth" for f in range(1, 6)]
        + [MODEL_DIR / f"{FOLD_WEIGHT_PREFIX}_fold{f}_meta.npz" for f in range(1, 6)]
    )
    return tuple(round(p.stat().st_mtime, 2) if p.exists() else -1.0 for p in tracked)


def compute_file_sha256_prefix(path: Path, n_chars: int = 12) -> str:
    if not path.exists():
        return "N/A"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


@st.cache_data
def load_v43_configs(artifact_sig: tuple):
    cfg = dict(DEFAULT_V43_CONFIG)
    cfg["lead_order_verified"] = False
    if DAE_CFG_PATH.exists():
        with open(DAE_CFG_PATH, "r", encoding="utf-8") as f:
            dae_cfg = json.load(f)
        cfg["dae_base_ch"] = int(dae_cfg.get("base_ch", cfg["dae_base_ch"]))
        cfg["qrs_gate_thresh"] = float(dae_cfg.get("qrs_gate_thresh", cfg["qrs_gate_thresh"]))
        cfg["qrs_gate_init_scale"] = float(dae_cfg.get("qrs_gate_init_scale", cfg["qrs_gate_init_scale"]))
        cfg["ecg_clip_value"] = float(dae_cfg.get("ecg_clip_value", cfg["ecg_clip_value"]))
        if "lead_order_verified" in dae_cfg:
            cfg["lead_order_verified"] = bool(dae_cfg["lead_order_verified"])
    if RUN_CONFIG_PATH.exists():
        with open(RUN_CONFIG_PATH, "r", encoding="utf-8") as f:
            run_cfg = json.load(f)
        cfg.update(run_cfg)

    cfg["dae_sha256_live"] = compute_file_sha256_prefix(DAE_WEIGHT_PATH, 12)

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    return cfg, schema


@st.cache_data
def load_evaluation_summary(baseline_prev_pct: tuple, artifact_sig: tuple) -> pd.DataFrame:
    if SUMMARY_CSV_PATH.exists():
        df_sum = pd.read_csv(SUMMARY_CSV_PATH)
    else:
        rows = []
        for t_i, t_name in enumerate(TASK_NAMES):
            t_beta, t_spec, _ = TASK_TRIAGE_CONFIG[t_i]
            rows.append({
                "task_id": f"Task_{t_i+1:02d}",
                "task_name": t_name,
                "triage_beta": t_beta,
                "triage_min_specificity": t_spec,
                "cal_temp": 1.0,
                "cal_bias": 0.0,
                "val_oof_roc_auc": np.nan,
                "val_oof_pr_auc": np.nan,
                "youden_threshold": np.nan,
                "optimal_threshold": 0.20,
                "f1_balanced_threshold": np.nan,
                "val_precision": np.nan,
                "val_recall": np.nan,
                "val_best_f1": np.nan,
                "test_roc_auc": np.nan,
                "test_pr_auc": np.nan,
                "test_brier_cal": np.nan,
                "test_adaptive_ece_cal": np.nan,
                "test_pred_to_true_ratio": np.nan,
                "test_youden_precision": np.nan,
                "test_youden_recall": np.nan,
                "test_youden_specificity": np.nan,
                "test_triage_precision": np.nan,
                "test_triage_recall": np.nan,
                "test_triage_specificity": np.nan,
                "test_triage_f1": np.nan,
            })
        df_sum = pd.DataFrame(rows)

    df_sum = df_sum.sort_values("task_id").reset_index(drop=True)
    if "task_name" in df_sum.columns and len(df_sum) == len(TASK_NAMES):
        assert df_sum["task_name"].tolist() == TASK_NAMES, (
            tr(f"❌ {SUMMARY_CSV_PATH.name} 的任務順序與 TASK_NAMES 不一致！", f"❌ Task order in {SUMMARY_CSV_PATH.name} does not match TASK_NAMES!")
        )
    df_sum["clinical_name"] = df_sum["task_id"].map(lambda x: TASK_CLINICAL_NAMES.get(x, x))
    df_sum["baseline_prev_pct"] = np.asarray(baseline_prev_pct, dtype=np.float32)[:len(df_sum)]
    return df_sum


@st.cache_resource
def load_datasets_and_calibration(cfg: dict, schema: dict, artifact_sig: tuple):
    raw_ecg_file = DATA_DIR / "mimic_ecg.npy"
    if not raw_ecg_file.exists():
        raise FileNotFoundError(tr(f"❌ 找不到原始心電圖檔 {raw_ecg_file} (v4.3 必須使用未離線濾波之 mimic_ecg.npy)。", f"❌ Raw ECG file not found: {raw_ecg_file} (v4.3 requires unfiltered mimic_ecg.npy)."))
    ecg_mmap = np.load(raw_ecg_file, mmap_mode="r")
    transpose_needed = (ecg_mmap.shape[1] == 5000)

    tv_pkl_name = cfg.get("train_val_pkl_name", TRAIN_VAL_PKL_NAME)
    te_pkl_name = cfg.get("test_pkl_name", TEST_PKL_NAME)
    train_val_df = pd.read_pickle(DATA_DIR / tv_pkl_name).reset_index(drop=True)
    test_df = pd.read_pickle(DATA_DIR / te_pkl_name).reset_index(drop=True)

    Y_tv = np.asarray(train_val_df["label"].tolist(), dtype=np.float32)
    num_tasks = Y_tv.shape[1]
    baseline_prev_pct = np.zeros(num_tasks, dtype=np.float32)
    for t_i in range(num_tasks):
        valid = Y_tv[~np.isnan(Y_tv[:, t_i]), t_i]
        baseline_prev_pct[t_i] = 100.0 * float(np.mean(valid == 1)) if len(valid) > 0 else 0.0

    drop_esi = bool(cfg.get("drop_esi", not cfg.get("use_clin_cat", True)))
    use_trauma = bool(cfg.get("use_trauma", True))

    all_clin_cat_names = list(schema["clin_cat_features"])
    keep_clin_cat_idx, kept_clin_cat_names = [], []
    for c_i, c_name in enumerate(all_clin_cat_names):
        if drop_esi and c_name.startswith("vitals_acuity"):
            continue
        if (not use_trauma) and c_name == "clin_is_trauma":
            continue
        keep_clin_cat_idx.append(c_i)
        kept_clin_cat_names.append(c_name)

    demo_cont_tv_raw = np.asarray(train_val_df["demo_cont_features"].tolist(), dtype=np.float32)
    clin_cont_tv_raw = np.asarray(train_val_df["clin_cont_features"].tolist(), dtype=np.float32)
    all_clin_cont_names = list(schema["clin_cont_features"])
    orig_raw_k = int(schema["clin_cont_raw_count"])

    if (not use_trauma) and ("clin_is_trauma" in all_clin_cont_names[:orig_raw_k]):
        t_rm_idx = all_clin_cont_names.index("clin_is_trauma")
        keep_cont_idx = [i for i in range(len(all_clin_cont_names)) if i != t_rm_idx]
        clin_cont_tv_raw = clin_cont_tv_raw[:, keep_cont_idx].copy()
        all_clin_cont_names = [all_clin_cont_names[i] for i in keep_cont_idx]
        orig_raw_k -= 1

    if cfg.get("use_derived_vitals", True):
        clin_cont_tv_full, clin_cont_raw_k, derived_names = append_derived_prehospital_vitals(
            clin_cont_tv_raw, all_clin_cont_names, orig_raw_k
        )
    else:
        clin_cont_tv_full, clin_cont_raw_k, derived_names = clin_cont_tv_raw, orig_raw_k, []

    # [v4.3 去缺失捷徑] 若訓練期關閉 nan_flags，同步裁切後段缺失遮罩，確保推論輸入維度 100% 對齊
    if not cfg.get("use_missing_flags", True):
        clin_cont_tv_full = clin_cont_tv_full[:, :clin_cont_raw_k].copy()

    demo_global_med = np.nanmedian(demo_cont_tv_raw, axis=0).astype(np.float32) if demo_cont_tv_raw.shape[1] > 0 else np.zeros((0,), dtype=np.float32)
    demo_global_mean = np.nanmean(demo_cont_tv_raw, axis=0).astype(np.float32) if demo_cont_tv_raw.shape[1] > 0 else np.zeros((0,), dtype=np.float32)
    demo_global_std = (np.nanstd(demo_cont_tv_raw, axis=0) + 1e-6).astype(np.float32) if demo_cont_tv_raw.shape[1] > 0 else np.ones((0,), dtype=np.float32)

    clin_global_med = np.nanmedian(clin_cont_tv_full[:, :clin_cont_raw_k], axis=0).astype(np.float32)
    clin_global_mean = np.nanmean(clin_cont_tv_full[:, :clin_cont_raw_k], axis=0).astype(np.float32)
    clin_global_std = (np.nanstd(clin_cont_tv_full[:, :clin_cont_raw_k], axis=0) + 1e-6).astype(np.float32)

    fold_scalers = {}
    fold_dae_hashes = {}
    fold_emb_stds = {}
    fold_versions = {}
    for f_num in range(1, 6):
        meta_path = MODEL_DIR / f"{FOLD_WEIGHT_PREFIX}_fold{f_num}_meta.npz"
        if meta_path.exists():
            meta = np.load(meta_path)
            fold_scalers[f_num] = {
                "demo_median": meta["demo_cont_median"].astype(np.float32),
                "demo_mean": meta["demo_cont_mean"].astype(np.float32),
                "demo_std": meta["demo_cont_std"].astype(np.float32),
                "clin_median": meta["clin_cont_median"].astype(np.float32),
                "clin_mean": meta["clin_cont_mean"].astype(np.float32),
                "clin_std": meta["clin_cont_std"].astype(np.float32),
                "clin_raw_k": int(meta["clin_cont_raw_k"]),
            }
            if "dae_sha256" in meta:
                h_str = str(meta["dae_sha256"].item()).strip()
                if h_str:
                    fold_dae_hashes[f_num] = h_str[:12]
            if "cat_emb_init_std" in meta:
                fold_emb_stds[f_num] = round(float(meta["cat_emb_init_std"].item()), 4)
            if "model_version" in meta:
                v_str = str(meta["model_version"].item()).strip()
                if v_str:
                    fold_versions[f_num] = v_str

    final_temps = np.ones(num_tasks, dtype=np.float32)
    final_biases = np.zeros(num_tasks, dtype=np.float32)
    oof_probs_cal = None
    ref_test_probs_cal = None
    npz_youden_thresholds = None
    npz_youden_recalls = None
    npz_youden_specs = None
    json_dae_hash = None
    deploy_dae_hash = None
    has_full_calibration = False
    # 預設先檢查部署檔內是否含新版 ensemble_mode，若為舊版 npz 則自動退回 logit_avg_before_cal 確保同步
    ensemble_mode = None
    guardrail_tasks = dict(cfg.get("task_redline_guardrails", {}))

    if FOLD_CAL_JSON_PATH.exists():
        with open(FOLD_CAL_JSON_PATH, "r", encoding="utf-8") as f:
            fold_cal_json = json.load(f)
        if "ensemble_mode" in fold_cal_json:
            ensemble_mode = str(fold_cal_json["ensemble_mode"])
        if "task_redline_guardrails" in fold_cal_json:
            guardrail_tasks = dict(fold_cal_json["task_redline_guardrails"])
        if "dae_sha256" in fold_cal_json and str(fold_cal_json["dae_sha256"]).strip():
            json_dae_hash = str(fold_cal_json["dae_sha256"]).strip()[:12]

    if DEPLOY_CAL_PATH.exists():
        cal_npz = np.load(DEPLOY_CAL_PATH)
        final_temps = cal_npz["final_temps"].astype(np.float32)
        final_biases = cal_npz["final_biases"].astype(np.float32)
        if "oof_probs_cal" in cal_npz:
            oof_probs_cal = cal_npz["oof_probs_cal"].astype(np.float32)
        if "test_probs_cal" in cal_npz:
            ref_test_probs_cal = cal_npz["test_probs_cal"].astype(np.float32)
        if "youden_thresholds" in cal_npz:
            npz_youden_thresholds = cal_npz["youden_thresholds"].astype(np.float32)
        if "youden_oof_recalls" in cal_npz:
            npz_youden_recalls = cal_npz["youden_oof_recalls"].astype(np.float32)
        if "youden_oof_specs" in cal_npz:
            npz_youden_specs = cal_npz["youden_oof_specs"].astype(np.float32)
        if "dae_sha256" in cal_npz:
            h_str = str(cal_npz["dae_sha256"].item()).strip()
            if h_str:
                deploy_dae_hash = h_str[:12]
        if "ensemble_mode" in cal_npz:
            ensemble_mode = str(cal_npz["ensemble_mode"].item())
        elif ensemble_mode is None:
            ensemble_mode = "logit_avg_before_cal"
        has_full_calibration = True
    elif SUMMARY_CSV_PATH.exists():
        df_tmp = pd.read_csv(SUMMARY_CSV_PATH).sort_values("task_id")
        if "cal_temp" in df_tmp.columns and "cal_bias" in df_tmp.columns:
            final_temps = df_tmp["cal_temp"].values.astype(np.float32)
            final_biases = df_tmp["cal_bias"].values.astype(np.float32)
            has_full_calibration = True

    if ensemble_mode is None:
        ensemble_mode = "prob_avg_after_fold_cal" if cfg.get("ensemble_prob_space", True) else "logit_avg_before_cal"

    # 跨組件 DAE v2 SHA256 指紋實質比對 (硬碟 DAE 權重 / run_config / fold_cal_json / deploy_npz / 各折 meta)
    dae_hash_sources = {}
    live_fp = str(cfg.get("dae_sha256_live", "")).strip()
    if live_fp and live_fp != "N/A":
        dae_hash_sources["DAE_weight_file"] = live_fp[:12]
    run_fp = str(cfg.get("dae_weight_sha256", cfg.get("dae_sha256", ""))).strip()
    if run_fp and run_fp != "N/A":
        dae_hash_sources["run_config"] = run_fp[:12]
    if json_dae_hash:
        dae_hash_sources["fold_cal_json"] = json_dae_hash
    if deploy_dae_hash:
        dae_hash_sources["deploy_npz"] = deploy_dae_hash
    for f_num, h_val in sorted(fold_dae_hashes.items()):
        dae_hash_sources[f"Fold{f_num}_meta"] = h_val

    unique_fps = sorted(set(dae_hash_sources.values()))
    emb_std_sources = {"run_config": round(float(cfg.get("cat_emb_init_std", 0.20)), 4)}
    for f_num, e_val in sorted(fold_emb_stds.items()):
        emb_std_sources[f"Fold{f_num}_meta"] = e_val
    unique_emb_stds = sorted(set(emb_std_sources.values()))
    unique_versions = sorted(set(fold_versions.values()))

    dae_hash_info = {
        "consistent": len(unique_fps) <= 1,
        "primary_fp": dae_hash_sources.get("DAE_weight_file", unique_fps[0] if unique_fps else "N/A"),
        "sources": dae_hash_sources,
        "unique_fps": unique_fps,
        "n_checked": len(dae_hash_sources),
        "emb_std_consistent": len(unique_emb_stds) <= 1,
        "emb_std_val": unique_emb_stds[0] if unique_emb_stds else float(cfg.get("cat_emb_init_std", 0.20)),
        "emb_std_sources": emb_std_sources,
        "fold_versions": unique_versions,
    }

    # 載入三區段交通燈之「黃燈高敏感篩檢線 τ_low」
    # 優先直接讀取新版 CSV / NPZ 已算好之 Youden 閾值與 OOF 指標，省略啟動時重複計算 15 次 OOF roc_curve
    youden_thresholds = np.full(num_tasks, 0.05, dtype=np.float32)
    youden_recalls = np.full(num_tasks, np.nan, dtype=np.float32)
    youden_specs = np.full(num_tasks, np.nan, dtype=np.float32)

    df_sum_tmp = load_evaluation_summary(tuple(baseline_prev_pct.tolist()), artifact_sig)
    rule_in_thresholds = df_sum_tmp["optimal_threshold"].values.astype(np.float32)
    csv_has_youden = (
        "youden_threshold" in df_sum_tmp.columns
        and len(df_sum_tmp) == num_tasks
        and bool(np.all(np.isfinite(df_sum_tmp["youden_threshold"].values)))
    )
    npz_has_youden = (
        npz_youden_thresholds is not None
        and len(npz_youden_thresholds) == num_tasks
        and bool(np.all(np.isfinite(npz_youden_thresholds)))
    )
    npz_has_youden_metrics = (
        npz_youden_recalls is not None
        and npz_youden_specs is not None
        and len(npz_youden_recalls) == num_tasks
        and len(npz_youden_specs) == num_tasks
    )

    if (csv_has_youden or npz_has_youden) and npz_has_youden_metrics:
        youden_thresholds = (
            df_sum_tmp["youden_threshold"].values.astype(np.float32)
            if csv_has_youden
            else npz_youden_thresholds.copy()
        )
        youden_recalls = npz_youden_recalls.copy()
        youden_specs = npz_youden_specs.copy()
    elif oof_probs_cal is not None and oof_probs_cal.shape == Y_tv.shape:
        # 向下相容舊版 npz (缺少 youden_oof_recalls / specs 時才即時補算)
        for t_i in range(num_tasks):
            th_y, rec_y, sp_y = compute_youden_threshold(Y_tv[:, t_i], oof_probs_cal[:, t_i])
            if csv_has_youden:
                youden_thresholds[t_i] = float(df_sum_tmp["youden_threshold"].iloc[t_i])
            elif npz_youden_thresholds is not None and np.isfinite(npz_youden_thresholds[t_i]):
                youden_thresholds[t_i] = float(npz_youden_thresholds[t_i])
            else:
                youden_thresholds[t_i] = float(min(th_y, rule_in_thresholds[t_i] * 0.90))
            youden_recalls[t_i] = rec_y
            youden_specs[t_i] = sp_y
    elif csv_has_youden:
        youden_thresholds = df_sum_tmp["youden_threshold"].values.astype(np.float32)
    elif npz_has_youden:
        youden_thresholds = npz_youden_thresholds.copy()
    else:
        youden_thresholds = np.clip(rule_in_thresholds * 0.45, 1e-5, 0.95).astype(np.float32)

    dims = {
        "num_demo_cat": len(schema["demo_cat_features"]),
        "num_demo_cont": len(schema["demo_cont_features"]),
        "num_clin_cat": len(kept_clin_cat_names),
        "keep_clin_cat_idx": keep_clin_cat_idx,
        "kept_clin_cat_names": kept_clin_cat_names,
        "num_clin_cont": int(clin_cont_tv_full.shape[1]),
        "num_clin_cont_raw": int(clin_cont_raw_k),
        "orig_clin_cont_raw_k": orig_raw_k,
        "derived_names": derived_names,
        "num_tasks": num_tasks,
    }
    global_scaler = {
        "demo_median": demo_global_med,
        "demo_mean": demo_global_mean,
        "demo_std": demo_global_std,
        "clin_median": clin_global_med,
        "clin_mean": clin_global_mean,
        "clin_std": clin_global_std,
        "clin_raw_k": int(clin_cont_raw_k),
    }

    # 建構零洩漏 OOF 風險百分位查表與 24h 核心急重症複合校準器 (嚴格僅使用 TrainVal OOF)
    Y_comp_tv = compute_composite_binary_label(Y_tv, indices=ACUTE_COMPOSITE_INDICES)
    valid_comp_tv = Y_comp_tv[~np.isnan(Y_comp_tv)]
    comp_baseline_prev_pct = 100.0 * float(np.mean(valid_comp_tv == 1)) if len(valid_comp_tv) > 0 else 0.0

    Y_test_mat = np.asarray(test_df["label"].tolist(), dtype=np.float32) if "label" in test_df.columns else None
    Y_comp_test = (
        compute_composite_binary_label(Y_test_mat, indices=ACUTE_COMPOSITE_INDICES)
        if Y_test_mat is not None else None
    )

    has_oof_ref = (oof_probs_cal is not None and oof_probs_cal.shape == Y_tv.shape)
    if has_oof_ref:
        raw_union_oof = compute_composite_raw_union(oof_probs_cal, indices=ACUTE_COMPOSITE_INDICES)
        comp_cal_temp, comp_cal_bias = fit_composite_calibrator(Y_comp_tv, raw_union_oof)
        oof_comp_probs = apply_composite_calibrator(
            oof_probs_cal, comp_cal_temp, comp_cal_bias, indices=ACUTE_COMPOSITE_INDICES
        )
        oof_comp_sorted = np.sort(oof_comp_probs[np.isfinite(oof_comp_probs)]).astype(np.float32)
        oof_task_sorted = np.sort(np.nan_to_num(oof_probs_cal, nan=0.0), axis=0).astype(np.float32)
        test_comp_probs = (
            apply_composite_calibrator(
                ref_test_probs_cal, comp_cal_temp, comp_cal_bias, indices=ACUTE_COMPOSITE_INDICES
            )
            if ref_test_probs_cal is not None else None
        )
    else:
        comp_cal_temp, comp_cal_bias = 1.0, 0.0
        oof_comp_sorted = None
        oof_task_sorted = None
        test_comp_probs = (
            compute_composite_raw_union(ref_test_probs_cal, indices=ACUTE_COMPOSITE_INDICES)
            if ref_test_probs_cal is not None else None
        )

    test_is_trauma_arr = test_df["is_trauma"].values if "is_trauma" in test_df.columns else None
    test_catalog = build_test_label_catalog(
        n_test=len(test_df),
        test_y_matrix=Y_test_mat,
        test_comp_probs=test_comp_probs,
        oof_comp_sorted=oof_comp_sorted,
        test_probs_matrix=ref_test_probs_cal,
        oof_task_sorted=oof_task_sorted,
        test_is_trauma=test_is_trauma_arr,
    )

    # 載入 OOF 零洩漏擬合之「院前缺生命徵象專屬校準器」(novitals_calibrator_v4_3.npz)
    novitals_cal = {
        "available": False,
        "cal_mode": "not_fitted",
        "dae_sha256": "",
        "dae_consistent": True,
        "n_oof_fitted": 0,
        "mask_glucose": False,
        "temps": final_temps.copy(),
        "biases": final_biases.copy(),
        "delta_biases": np.zeros(num_tasks, dtype=np.float32),
        "comp_temp": float(comp_cal_temp),
        "comp_bias": float(comp_cal_bias),
        "oof_comp_sorted": oof_comp_sorted,
        "oof_task_sorted": oof_task_sorted,
        "test_comp_probs": None,
        "source_name": NOVITALS_CAL_NPZ_PATH.name,
    }
    if NOVITALS_CAL_NPZ_PATH.exists():
        try:
            nv_npz = np.load(NOVITALS_CAL_NPZ_PATH, allow_pickle=True)
            nv_t = nv_npz["novitals_temps"].astype(np.float32)
            nv_b = nv_npz["novitals_biases"].astype(np.float32)
            if nv_t.shape == (num_tasks,) and nv_b.shape == (num_tasks,):
                nv_sha = str(nv_npz["dae_sha256"].item()).strip()[:12] if "dae_sha256" in nv_npz else ""
                primary_fp = str(dae_hash_info.get("primary_fp", "")).strip()[:12]
                nv_comp_t = float(nv_npz["novitals_comp_temp"].item()) if "novitals_comp_temp" in nv_npz else float(comp_cal_temp)
                nv_comp_b = float(nv_npz["novitals_comp_bias"].item()) if "novitals_comp_bias" in nv_npz else float(comp_cal_bias)
                nv_test_comp_p = (
                    apply_composite_calibrator(
                        nv_npz["test_novitals_probs_cal"].astype(np.float32),
                        nv_comp_t, nv_comp_b, indices=ACUTE_COMPOSITE_INDICES,
                    )
                    if "test_novitals_probs_cal" in nv_npz else None
                )
                novitals_cal.update({
                    "available": True,
                    "cal_mode": str(nv_npz["cal_mode"].item()) if "cal_mode" in nv_npz else "intercept_only_fixed_T",
                    "dae_sha256": nv_sha,
                    "dae_consistent": (not nv_sha) or (not primary_fp) or (primary_fp == "N/A") or (nv_sha == primary_fp),
                    "n_oof_fitted": int(nv_npz["n_oof_fitted"].item()) if "n_oof_fitted" in nv_npz else 0,
                    "mask_glucose": bool(nv_npz["mask_glucose"].item()) if "mask_glucose" in nv_npz else False,
                    "temps": nv_t,
                    "biases": nv_b,
                    "delta_biases": (
                        nv_npz["delta_biases_1p"].astype(np.float32)
                        if "delta_biases_1p" in nv_npz else (nv_b - final_biases).astype(np.float32)
                    ),
                    "comp_temp": nv_comp_t,
                    "comp_bias": nv_comp_b,
                    "oof_comp_sorted": (
                        nv_npz["novitals_oof_comp_sorted"].astype(np.float32)
                        if "novitals_oof_comp_sorted" in nv_npz else oof_comp_sorted
                    ),
                    "oof_task_sorted": (
                        nv_npz["novitals_oof_task_sorted"].astype(np.float32)
                        if "novitals_oof_task_sorted" in nv_npz else oof_task_sorted
                    ),
                    "test_comp_probs": nv_test_comp_p,
                })
        except Exception as e_nv:
            novitals_cal["load_error"] = str(e_nv)

    dataset_profile = build_mimic_dataset_profile(
        train_val_df=train_val_df,
        test_df=test_df,
        Y_tv=Y_tv,
        Y_test=Y_test_mat,
        schema=schema,
        cfg=cfg,
    )

    oof_ref_bundle = {
        "has_oof_ref": has_oof_ref,
        "comp_cal_temp": float(comp_cal_temp),
        "comp_cal_bias": float(comp_cal_bias),
        "comp_baseline_prev_pct": float(comp_baseline_prev_pct),
        "oof_comp_sorted": oof_comp_sorted,
        "oof_task_sorted": oof_task_sorted,
        "test_comp_y": Y_comp_test,
        "test_comp_probs": test_comp_probs,
        "test_y_matrix": Y_test_mat,
        "test_catalog": test_catalog,
        "novitals_cal": novitals_cal,
        "dataset_profile": dataset_profile,
    }

    return (
        ecg_mmap,
        transpose_needed,
        test_df,
        dims,
        global_scaler,
        fold_scalers,
        baseline_prev_pct,
        has_full_calibration,
        final_temps,
        final_biases,
        ref_test_probs_cal,
        youden_thresholds,
        youden_recalls,
        youden_specs,
        ensemble_mode,
        guardrail_tasks,
        dae_hash_info,
        oof_ref_bundle,
    )


@st.cache_resource
def load_5fold_v43_models(cfg: dict, dims: dict, artifact_sig: tuple):
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    models = []
    loaded_folds = []
    for fold in range(1, 6):
        ckpt_path = MODEL_DIR / f"{FOLD_WEIGHT_PREFIX}_fold{fold}.pth"
        if ckpt_path.exists():
            m = DebiasedPrehospitalCrossAttnNetV43(
                num_demo_cat=dims["num_demo_cat"],
                num_demo_cont=dims["num_demo_cont"],
                num_clin_cat=dims["num_clin_cat"],
                num_clin_cont=dims["num_clin_cont"],
                num_clin_cont_raw=dims["num_clin_cont_raw"],
                in_channels=int(cfg["in_channels"]),
                hidden_channels=int(cfg["hidden_channels"]),
                d_model=int(cfg["d_model"]),
                n_heads=int(cfg["n_heads"]),
                transformer_layers=int(cfg["transformer_layers"]),
                num_tasks=dims["num_tasks"],
                cat_num_embeddings=int(cfg["cat_num_embeddings"]),
                cat_emb_dim=int(cfg["cat_emb_dim"]),
                dropout=float(cfg["dropout"]),
                cat_emb_init_std=float(cfg.get("cat_emb_init_std", 0.20)),
                plr_n_frequencies=int(cfg["plr_n_frequencies"]),
                plr_embed_dim=int(cfg["plr_embed_dim"]),
                plr_sigma=float(cfg["plr_sigma"]),
                plr_init_gate=float(cfg["plr_init_gate"]),
                clin_col_dropout=float(cfg["clin_col_dropout"]),
                modality_dropout=float(cfg["modality_dropout"]),
                debias_age=bool(cfg["debias_age"]),
                dae_base_ch=int(cfg["dae_base_ch"]),
                qrs_gate_thresh=float(cfg["qrs_gate_thresh"]),
                qrs_gate_init_scale=float(cfg["qrs_gate_init_scale"]),
                ecg_clip_value=float(cfg["ecg_clip_value"]),
            ).to(device)
            state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            m.load_state_dict(state_dict, strict=True)
            m.eval()
            models.append(m)
            loaded_folds.append(fold)

    return models, loaded_folds, device


# ==========================================
# 5. 生理危急值檢查、5-Fold 推論、雙閾值視覺化與 ST-T 保真去噪引擎
# ==========================================
def analyze_prehospital_vitals_v2(
    demo_cont_vec: np.ndarray,
    clin_cont_full_vec: np.ndarray,
    schema: dict,
    derived_names: list,
    global_scaler: dict,
    ecg_12lead: np.ndarray,
    fs: float = 500.0,
    lang: str = None,
):
    cur_l = lang if lang is not None else get_lang()
    is_zh = (cur_l == "zh")

    orig_raw_k = int(schema["clin_cont_raw_count"])
    raw_names = schema["clin_cont_features"][:orig_raw_k]
    all_raw_plus_derived_names = raw_names + derived_names

    def get_val(prefix: str):
        for idx, name in enumerate(all_raw_plus_derived_names):
            if name.startswith(prefix):
                v = float(clin_cont_full_vec[idx])
                return v if np.isfinite(v) else np.nan
        return np.nan

    hr = get_val("vitals_heartrate")
    spo2 = get_val("vitals_o2sat")
    sbp = get_val("vitals_sbp")
    dbp = get_val("vitals_dbp")
    glu = get_val("labvalues_glucose")
    shock_index = get_val("derived_shock_index")
    pulse_pressure = get_val("derived_pulse_pressure")
    map_val = get_val("derived_map")
    spo2_rr = get_val("derived_spo2_rr_ratio")

    nan_flag_names = schema["clin_cont_features"][orig_raw_k:]
    nan_flag_vals = clin_cont_full_vec[len(all_raw_plus_derived_names):]
    missing_names = [
        get_feature_label(n.replace("_nan", ""), lang=cur_l)
        for n, f_v in zip(nan_flag_names, nan_flag_vals)
        if np.isfinite(f_v) and f_v >= 0.5
    ]

    if ecg_12lead is not None:
        diff_sq = np.sum(np.diff(ecg_12lead[6:12], axis=-1) ** 2, axis=0)
        win = int(0.06 * fs) | 1
        env = np.convolve(diff_sq, np.ones(win) / win, mode="same")
        thresh = np.percentile(env, 88)
        peaks = []
        min_dist = int(0.28 * fs)
        for idx in range(win, len(env) - win):
            if env[idx] > thresh and env[idx] == np.max(env[idx - 15 : idx + 15]):
                if len(peaks) == 0 or (idx - peaks[-1]) > min_dist:
                    peaks.append(idx)
        ecg_hr = float(60.0 / np.median(np.diff(peaks) / fs)) if len(peaks) >= 3 else np.nan
    else:
        ecg_hr = np.nan

    alerts_red, alerts_yellow = [], []
    if np.isfinite(shock_index) and shock_index >= 0.9:
        alerts_red.append(
            f"🚨 **休克指數偏高 (Shock Index = {shock_index:.2f} ≥ 0.9)**：心率 ({hr:.0f}) 相對收縮壓 ({sbp:.0f}) 過高，高度疑似隱性休克或灌流不足。"
            if is_zh else
            f"🚨 **Elevated Shock Index (SI = {shock_index:.2f} ≥ 0.9)**: Heart rate ({hr:.0f} bpm) is high relative to SBP ({sbp:.0f} mmHg), strongly suggesting occult shock or hypoperfusion."
        )
    if np.isfinite(map_val) and map_val < 65.0:
        alerts_red.append(
            f"🚨 **平均動脈壓過低 (MAP = {map_val:.1f} mmHg < 65)**：重要器官灌流壓不足（SBP {sbp:.0f} / DBP {dbp:.0f}）。"
            if is_zh else
            f"🚨 **Low Mean Arterial Pressure (MAP = {map_val:.1f} mmHg < 65)**: Inadequate vital-organ perfusion pressure (SBP {sbp:.0f} / DBP {dbp:.0f})."
        )
    if np.isfinite(spo2) and 10 < spo2 < 92:
        alerts_red.append(
            f"🚨 **低血氧警示 (SpO₂ = {spo2:.0f}% < 92%)**：與呼吸衰竭／嚴重低血氧 (Task 01) 高度相關。"
            if is_zh else
            f"🚨 **Hypoxemia Alert (SpO₂ = {spo2:.0f}% < 92%)**: Strongly associated with respiratory failure / severe hypoxemia (Task 01)."
        )
    if np.isfinite(glu) and 5 < glu < 70:
        alerts_red.append(
            f"🚨 **急性低血糖警示 (Glucose = {glu:.0f} mg/dL < 70)**：請立即排除低血糖所致之意識改變或交感代償性頻脈。"
            if is_zh else
            f"🚨 **Acute Hypoglycemia Alert (Glucose = {glu:.0f} mg/dL < 70)**: Immediately rule out hypoglycemia-induced altered mental status or compensatory tachycardia."
        )

    if np.isfinite(hr) and np.isfinite(ecg_hr) and hr > 20:
        hr_diff = abs(ecg_hr - hr)
        if hr_diff >= 20.0:
            alerts_yellow.append(
                f"⚡ **跨模態心率不一致 (差距 {hr_diff:.0f} bpm)**：救護紀錄心率 `{hr:.0f} bpm`，但心電圖 R-R 心率約 `{ecg_hr:.0f} bpm`，請確認是否為脈搏短絀或量測干擾。"
                if is_zh else
                f"⚡ **Cross-Modal HR Discrepancy (Δ = {hr_diff:.0f} bpm)**: Recorded HR is `{hr:.0f} bpm`, while ECG R-R HR is ~`{ecg_hr:.0f} bpm`. Verify pulse deficit or measurement artifact."
            )

    if len(missing_names) >= 3 and ecg_12lead is not None:
        alerts_yellow.append(
            f"⚠️ **救護現場多項生理特徵缺失 ({len(missing_names)} 項未紀錄)**：模型目前高度仰賴 12 導程心電圖特徵。"
            if is_zh else
            f"⚠️ **Multiple Missing Pre-hospital Vitals ({len(missing_names)} unrecorded)**: The model is currently relying heavily on 12-lead ECG features."
        )

    c_mean, c_std = global_scaler["clin_mean"], global_scaler["clin_std"]
    for idx, name in enumerate(raw_names):
        v = clin_cont_full_vec[idx]
        if np.isfinite(v):
            z = (v - c_mean[idx]) / c_std[idx]
            if abs(z) >= 4.0:
                f_lbl = get_feature_label(name, lang=cur_l)
                alerts_yellow.append(
                    f"⚠️ **特徵數值偏離常態分佈 ({f_lbl} = {v:.1f}, Z={z:+.1f}σ)**：接近模型 `±5σ` 截斷邊界（開發集均值 {c_mean[idx]:.1f}）。"
                    if is_zh else
                    f"⚠️ **Out-of-Range Feature Value ({f_lbl} = {v:.1f}, Z={z:+.1f}σ)**: Near the model's `±5σ` clip boundary (training mean {c_mean[idx]:.1f})."
                )

    vitals_summary = {
        "shock_index": shock_index,
        "pulse_pressure": pulse_pressure,
        "map": map_val,
        "spo2_rr": spo2_rr,
        "ecg_hr": ecg_hr,
        "tab_hr": hr,
        "missing_count": len(missing_names),
        "age": float(demo_cont_vec[0]) if demo_cont_vec.size > 0 and np.isfinite(demo_cont_vec[0]) else np.nan,
    }
    return vitals_summary, alerts_red, alerts_yellow


def simulate_single_electrode_artifact(ecg_raw_np: np.ndarray, electrode: str = "None", severity: float = 1.0, fs: float = 500.0):
    if electrode == "None" or severity <= 0.0:
        return ecg_raw_np

    ecg_out = ecg_raw_np.copy()
    L = ecg_out.shape[-1]
    t = np.arange(L, dtype=np.float32) / fs
    rng = np.random.RandomState(42)

    dip1 = -0.30 * severity * np.exp(-((t - 2.5) / 0.18) ** 2)
    dip2 = 0.22 * severity * np.exp(-((t - 7.0) / 0.22) ** 2)
    wander = 0.08 * severity * np.sin(2 * np.pi * 1.4 * t)
    emg = 0.07 * severity * rng.randn(L).astype(np.float32) * (
        np.exp(-((t - 2.5) / 0.55) ** 2) + np.exp(-((t - 7.0) / 0.55) ** 2)
    )
    art = dip1 + dip2 + wander + emg

    # 100% 符合 MIMIC-IV 導程順序 [I, II, III, aVR, aVF, aVL, V1..V6] 之 Goldberger 耦合係數:
    # aVR = RA - 0.5(LA+LL), aVF(ch4) = LL - 0.5(RA+LA), aVL(ch5) = LA - 0.5(RA+LL)
    if electrode == "RA (右上肢貼片晃動)":
        coupler = np.array([-1.0, -1.0, 0.0, 1.0, -0.5, -0.5, 0., 0., 0., 0., 0., 0.], dtype=np.float32)
    elif electrode == "LA (左上肢貼片晃動)":
        coupler = np.array([1.0, 0.0, -1.0, -0.5, -0.5, 1.0, 0., 0., 0., 0., 0., 0.], dtype=np.float32)
    elif electrode == "LL (左下肢貼片晃動)":
        coupler = np.array([0.0, 1.0, 1.0, -0.5, 1.0, -0.5, 0., 0., 0., 0., 0., 0.], dtype=np.float32)
    else:
        return ecg_out

    return ecg_out + coupler[:, None] * art[None, :]


def calibrate_fold_logits_v43(
    fold_logits: np.ndarray,
    temps: np.ndarray,
    biases: np.ndarray,
    apply_calibration: bool = True,
    enforce_monotonicity: bool = True,
    ensemble_prob_space: bool = True,
) -> tuple:
    """由各折原始 Logits (n_folds, 15) 立即計算校準後之集成機率、跨折 SD 與各折機率（零額外前向推論）。"""
    fold_probs_list = []
    for k in range(fold_logits.shape[0]):
        lg_np = fold_logits[k]
        if apply_calibration:
            fp = apply_logit_calibrator(lg_np, temps, biases, enforce_monotonicity=enforce_monotonicity)
        else:
            fp = sigmoid_np(lg_np).astype(np.float32)
            if enforce_monotonicity:
                fp = apply_clinical_monotonicity(fp)
        fold_probs_list.append(fp)

    fold_probs = np.stack(fold_probs_list, axis=0)
    if ensemble_prob_space:
        ensemble_prob = np.mean(fold_probs, axis=0).astype(np.float32)
        if enforce_monotonicity:
            ensemble_prob = apply_clinical_monotonicity(ensemble_prob)
    else:
        mean_logits_raw = np.mean(fold_logits, axis=0).astype(np.float32)
        if apply_calibration:
            ensemble_prob = apply_logit_calibrator(
                mean_logits_raw, temps, biases, enforce_monotonicity=enforce_monotonicity
            )
        else:
            ensemble_prob = sigmoid_np(mean_logits_raw).astype(np.float32)
            if enforce_monotonicity:
                ensemble_prob = apply_clinical_monotonicity(ensemble_prob)
    return ensemble_prob, np.std(fold_probs, axis=0), fold_probs


def run_ensemble_inference_v43(
    models,
    loaded_folds,
    device,
    ecg_raw_np: np.ndarray,
    demo_cont_raw_np: np.ndarray,
    clin_cat_encoded_np: np.ndarray,
    clin_cont_with_derived_np: np.ndarray,
    fold_scalers: dict,
    global_scaler: dict,
    final_temps: np.ndarray,
    final_biases: np.ndarray,
    clip_v: float = 5.0,
    apply_calibration: bool = True,
    enforce_monotonicity: bool = True,
    force_pure_ecg: bool = False,
    ensemble_prob_space: bool = True,
    return_fold_logits: bool = False,
):
    ecg_t = torch.from_numpy(ecg_raw_np).unsqueeze(0).float().to(device)
    clin_cat_t = torch.from_numpy(clin_cat_encoded_np).unsqueeze(0).long().to(device)

    fold_logits_list, fold_probs_cal_list, fold_attns, gamma_norms = [], [], [], []
    filt_mv, denoised_mv, dae_gate_np = None, None, None

    for m, f_num in zip(models, loaded_folds):
        sc = fold_scalers.get(f_num, global_scaler)
        d_scaled = apply_single_scaler(
            demo_cont_raw_np, sc["demo_median"], sc["demo_mean"], sc["demo_std"],
            scale_first_k=demo_cont_raw_np.size, clip_v=clip_v,
        )
        c_scaled = apply_single_scaler(
            clin_cont_with_derived_np, sc["clin_median"], sc["clin_mean"], sc["clin_std"],
            scale_first_k=sc["clin_raw_k"], clip_v=clip_v,
        )

        d_t = torch.from_numpy(d_scaled).unsqueeze(0).float().to(device)
        c_t = torch.from_numpy(c_scaled).unsqueeze(0).float().to(device)

        out = m.forward_explain(ecg_t, d_t, clin_cat_t, c_t, force_pure_ecg=force_pure_ecg)
        lg_np = out["logits"].squeeze(0).cpu().numpy().astype(np.float32)
        fold_logits_list.append(lg_np)

        if apply_calibration:
            f_prob = apply_logit_calibrator(lg_np, final_temps, final_biases, enforce_monotonicity=enforce_monotonicity)
        else:
            f_prob = sigmoid_np(lg_np).astype(np.float32)
            if enforce_monotonicity:
                f_prob = apply_clinical_monotonicity(f_prob)
        fold_probs_cal_list.append(f_prob)

        fold_attns.append(out["attn_weights"].squeeze(0).cpu().numpy())
        gamma_norms.append(float(out["gamma"].abs().mean().cpu().item()))
        if denoised_mv is None:
            denoised_mv = out["ecg_denoised_mv"].squeeze(0).cpu().numpy()
            filt_mv = out["ecg_filt"].squeeze(0).cpu().numpy()
            dae_gate_np = out["dae_gate_1d"].squeeze(0).cpu().numpy()

    fold_logits = np.stack(fold_logits_list, axis=0)
    fold_probs = np.stack(fold_probs_cal_list, axis=0)

    if ensemble_prob_space:
        # 新版同步：各折先各自校準轉機率，再於機率空間平均，消除稀有任務 (Task 06 / 15) 的 Jensen 尾端低估
        ensemble_prob = np.mean(fold_probs, axis=0).astype(np.float32)
        if enforce_monotonicity:
            ensemble_prob = apply_clinical_monotonicity(ensemble_prob)
    else:
        # 舊版相容路徑：Logit 空間先平均再校準
        mean_logits_raw = np.mean(fold_logits, axis=0).astype(np.float32)
        if apply_calibration:
            ensemble_prob = apply_logit_calibrator(
                mean_logits_raw, final_temps, final_biases, enforce_monotonicity=enforce_monotonicity
            )
        else:
            ensemble_prob = sigmoid_np(mean_logits_raw).astype(np.float32)
            if enforce_monotonicity:
                ensemble_prob = apply_clinical_monotonicity(ensemble_prob)

    base_ret = (
        ensemble_prob,
        np.std(fold_probs, axis=0),
        fold_probs,
        filt_mv,
        denoised_mv,
        np.mean(np.stack(fold_attns, axis=0), axis=0),
        float(np.mean(gamma_norms)),
        dae_gate_np,
    )
    if return_fold_logits:
        return base_ret + (fold_logits,)
    return base_ret


def plot_5fold_traffic_light_distribution(df_plot: pd.DataFrame, loaded_folds: list, lang: str = None):
    """三區段雙閾值交通燈 5-Fold 機率分佈與跨折共識圖 (同時標示 τ_low 黃燈線與 τ_high 紅燈線，支援中英切換)。"""
    is_zh = ((lang if lang is not None else get_lang()) == "zh")
    n_tasks = len(df_plot)
    x = np.arange(n_tasks)
    fold_cols = [f"fold{f}_prob" for f in loaded_folds]
    fold_matrix = df_plot[fold_cols].values.T

    fig, (ax_bar, ax_hm) = plt.subplots(
        2, 1, figsize=(15.5, 8.5),
        gridspec_kw={"height_ratios": [2.3, 1.15]},
        sharex=True,
    )

    th_low = df_plot["th_low"].values
    th_high = df_plot["th_high"].values
    for i in range(n_tasks):
        ax_bar.bar(
            x[i], max(0.0, th_high[i] - th_low[i]), bottom=th_low[i],
            width=0.72, color=COLOR_YELLOW, alpha=0.14, edgecolor="none", zorder=1,
            label=("[黃] 中度警戒帶 [τ_low, τ_high]" if is_zh else "[Yellow] Alert Band [τ_low, τ_high]") if i == 0 else None,
        )

    bar_colors = [
        COLOR_RED if lv == 2 else (COLOR_YELLOW if lv == 1 else COLOR_GREEN)
        for lv in df_plot["risk_level"]
    ]

    ax_bar.bar(
        x, df_plot["pred_prob"], width=0.46, color=bar_colors, alpha=0.48,
        edgecolor=bar_colors, linewidth=1.6, zorder=2,
        label=(
            "5-Fold 集成校準機率 (紅=Rule-in, 黃=中度警戒, 綠=Rule-out)"
            if is_zh else "5-Fold Ensemble Cal Prob (Red=Rule-in, Yellow=Alert, Green=Rule-out)"
        ),
    )
    ax_bar.errorbar(
        x, df_plot["pred_prob"], yerr=df_plot["pred_std"],
        fmt="none", ecolor="#333333", elinewidth=1.6, capsize=3.5, capthick=1.3, zorder=4,
        label="跨 Fold 標準差 (±1 SD)" if is_zh else "Inter-Fold SD (±1 SD)",
    )

    fold_palette = ["#4A6FA5", "#8E6C88", "#4F9DA6", "#C87D65", "#7B8D6A"]
    fold_markers = ["o", "s", "^", "D", "v"]
    offsets = np.linspace(-0.15, 0.15, len(loaded_folds))

    for f_i, f_num in enumerate(loaded_folds):
        f_probs = df_plot[f"fold{f_num}_prob"].values
        ax_bar.scatter(
            x + offsets[f_i], f_probs,
            color=fold_palette[f_i % len(fold_palette)],
            marker=fold_markers[f_i % len(fold_markers)],
            s=36, alpha=0.90, edgecolors="white", linewidths=0.5, zorder=5,
            label=f"Fold {f_num}",
        )

    ax_bar.scatter(
        x, th_low, color="#B87D28", marker="_", s=300, linewidths=2.4, zorder=6,
        label="[黃] 篩檢線 τ_low (Youden's J)" if is_zh else "[Yellow] τ_low (Youden's J)",
    )
    ax_bar.scatter(
        x, th_high, color="#7A1C1C", marker="_", s=340, linewidths=2.8, zorder=7,
        label="[紅] 處置線 τ_high (v4.3 Rule-in)" if is_zh else "[Red] τ_high (v4.3 Rule-in)",
    )

    for idx_t in range(n_tasks):
        gt_v = df_plot["ground_truth"].iloc[idx_t]
        max_y = max(
            float(df_plot["pred_prob"].iloc[idx_t] + df_plot["pred_std"].iloc[idx_t]),
            float(th_high[idx_t]),
            float(np.nanmax(fold_matrix[:, idx_t])),
        )
        if gt_v == 1:
            ax_bar.text(
                idx_t, min(max_y + 0.03, 0.98), "★GT=1",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLOR_RED,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#FDF2F0", edgecolor=COLOR_RED, alpha=0.9),
            )

    y_upper = max(float(np.nanmax(fold_matrix)) * 1.18, float(th_high.max()) * 1.18, 0.25)
    ax_bar.set_ylim(0, min(1.05, y_upper))
    ax_bar.set_ylabel("校準預測機率 (Calibrated Prob)" if is_zh else "Calibrated Probability", fontweight="bold")
    ax_bar.set_title(
        (
            f"{n_tasks} 項急診惡化任務 — 三區段雙閾值交通燈 (綠 < τ_low | 黃 τ_low~τ_high | 紅 ≥ τ_high) 與 5-Fold 分佈"
            if is_zh else
            f"{n_tasks} Deterioration Tasks — 3-Zone Traffic Light (Green < τ_low | Yellow τ_low–τ_high | Red ≥ τ_high) & 5-Fold Spread"
        ),
        fontsize=12.5, fontweight="bold",
    )
    ax_bar.legend(loc="upper right", ncol=4, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)
    ax_bar.grid(True, linestyle="--", alpha=0.35)

    th_low_row = th_low[None, :] + 1e-8
    th_high_row = th_high[None, :] + 1e-8
    zone_score = np.where(
        fold_matrix < th_low_row,
        fold_matrix / th_low_row,
        np.where(
            fold_matrix < th_high_row,
            1.0 + (fold_matrix - th_low_row) / np.maximum(th_high_row - th_low_row, 1e-6),
            2.0 + np.clip((fold_matrix - th_high_row) / th_high_row, 0.0, 1.0),
        ),
    )

    im = ax_hm.imshow(zone_score, aspect="auto", cmap="RdYlGn_r", vmin=0.0, vmax=2.6)
    ax_hm.set_yticks(np.arange(len(loaded_folds)))
    ax_hm.set_yticklabels([f"Fold {f}" for f in loaded_folds], fontweight="bold", fontsize=9)
    ax_hm.set_ylabel("5-Fold 燈號共識\n(綠 / 黃 / 紅)" if is_zh else "5-Fold Consensus\n(G / Y / R)", fontweight="bold", fontsize=9)

    for r_i in range(fold_matrix.shape[0]):
        for c_i in range(fold_matrix.shape[1]):
            p_val = fold_matrix[r_i, c_i]
            zs = zone_score[r_i, c_i]
            if is_zh:
                tag = "紅" if zs >= 2.0 else ("黃" if zs >= 1.0 else "綠")
            else:
                tag = "R" if zs >= 2.0 else ("Y" if zs >= 1.0 else "G")
            txt_color = "white" if zs >= 2.15 or zs <= 0.30 else "#1A1A1A"
            weight_str = "bold" if zs >= 1.0 else "normal"
            ax_hm.text(
                c_i, r_i, f"{p_val:.3f}\n[{tag}]",
                ha="center", va="center", fontsize=7.5, color=txt_color, fontweight=weight_str,
            )

    ax_hm.set_xticks(x)
    ax_hm.set_xticklabels(df_plot["clinical_name"], rotation=28, ha="right", fontsize=8.8, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax_hm, orientation="vertical", fraction=0.018, pad=0.01)
    cbar.set_ticks([0.5, 1.5, 2.3])
    cbar.set_ticklabels(["[綠] 低", "[黃] 警戒", "[紅] 警報"] if is_zh else ["[G] Low", "[Y] Monitor", "[R] Alert"])

    plt.tight_layout()
    return fig


def plot_composite_percentile_gauge(
    comp_pr: float,
    fold_comp_prs: np.ndarray,
    loaded_folds: list,
    red_quota_pct: float,
    yellow_quota_pct: float,
    comp_prob: float,
    comp_baseline_prev_pct: float,
    lang: str = None,
):
    """Morandi 配色 24h 複合急重症風險百分位量表 (PR 0 ~ 100)，標示受控警報配額與 5-Fold 分佈（支援中英切換）。"""
    is_zh = ((lang if lang is not None else get_lang()) == "zh")
    y_cut = 100.0 - float(yellow_quota_pct)
    r_cut = 100.0 - float(red_quota_pct)
    if y_cut > r_cut:
        y_cut = r_cut

    fig, ax = plt.subplots(figsize=(13.2, 2.45))
    ax.barh(0, y_cut, left=0.0, height=0.42, color=COLOR_GREEN, alpha=0.35, edgecolor="none")
    ax.barh(0, max(0.0, r_cut - y_cut), left=y_cut, height=0.42, color=COLOR_YELLOW, alpha=0.42, edgecolor="none")
    ax.barh(0, 100.0 - r_cut, left=r_cut, height=0.42, color=COLOR_RED, alpha=0.46, edgecolor="none")

    ax.axvline(y_cut, color="#9C6B21", linestyle="--", linewidth=1.4, zorder=3)
    ax.axvline(r_cut, color="#7A1C1C", linestyle="--", linewidth=1.6, zorder=3)

    ax.text(
        y_cut * 0.5, -0.34,
        f"[綠] 常規監護 (PR < {y_cut:.0f})" if is_zh else f"[Green] Routine (PR < {y_cut:.0f})",
        ha="center", va="top", fontsize=8.5, color="#496659", fontweight="bold",
    )
    if (r_cut - y_cut) >= 3.0:
        ax.text(
            0.5 * (y_cut + r_cut), -0.34,
            f"[黃] 前 {yellow_quota_pct:.0f}%" if is_zh else f"[Yellow] Top {yellow_quota_pct:.0f}%",
            ha="center", va="top", fontsize=8.5, color="#8C5E1A", fontweight="bold",
        )
    ax.text(
        min(99.5, 0.5 * (r_cut + 100.0)), -0.34,
        f"[紅] 前 {red_quota_pct:.1f}%" if is_zh else f"[Red] Top {red_quota_pct:.1f}%",
        ha="right" if (100.0 - r_cut) < 5 else "center", va="top", fontsize=8.5, color="#8C2D23", fontweight="bold",
    )

    fold_palette = ["#4A6FA5", "#8E6C88", "#4F9DA6", "#C87D65", "#7B8D6A"]
    if fold_comp_prs is not None and len(fold_comp_prs) > 0:
        y_jit = np.linspace(-0.10, 0.10, len(fold_comp_prs))
        for idx_f, (f_pr, f_num) in enumerate(zip(fold_comp_prs, loaded_folds)):
            if np.isfinite(f_pr):
                ax.scatter(
                    f_pr, y_jit[idx_f], s=42, color=fold_palette[idx_f % len(fold_palette)],
                    edgecolors="white", linewidths=0.7, alpha=0.92, zorder=5, label=f"F{f_num}",
                )

    if np.isfinite(comp_pr):
        pt_color = COLOR_RED if comp_pr >= r_cut else (COLOR_YELLOW if comp_pr >= y_cut else COLOR_GREEN)
        ax.axvline(comp_pr, color=pt_color, linewidth=2.6, zorder=6)
        ax.scatter([comp_pr], [0.0], s=145, marker="D", color=pt_color, edgecolors="white", linewidths=1.5, zorder=7)

        ha_dir = "right" if comp_pr > 78.0 else ("left" if comp_pr < 22.0 else "center")
        x_txt = comp_pr - 1.2 if comp_pr > 78.0 else (comp_pr + 1.2 if comp_pr < 22.0 else comp_pr)
        lift_v = comp_prob / max(comp_baseline_prev_pct / 100.0, 1e-5)
        badge_txt = (
            f"當前病患: PR {comp_pr:.1f} ({format_top_rank(comp_pr)}) | 複合機率 {comp_prob*100:.1f}% ({lift_v:.1f}x 基線)"
            if is_zh else
            f"Patient: PR {comp_pr:.1f} ({format_top_rank(comp_pr)}) | Composite Prob {comp_prob*100:.1f}% ({lift_v:.1f}x Base)"
        )
        ax.text(
            x_txt, 0.31, badge_txt,
            ha=ha_dir, va="bottom", fontsize=9.2, fontweight="bold", color="#1F2421",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FAFAF8", edgecolor=pt_color, linewidth=1.2),
            zorder=8,
        )

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-0.56, 0.62)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, y_cut, r_cut, 100])
    ax.set_xticklabels(["0", "25", "50", "75", f"{y_cut:.0f}", f"{r_cut:.1f}", "100"], fontsize=8.5)
    ax.set_xlabel(
        "急診全體病患風險百分位 (OOF Risk Percentile, PR 0–100)"
        if is_zh else "ED Population Risk Percentile (OOF Reference, PR 0–100)",
        fontsize=9.2, fontweight="bold",
    )
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    plt.tight_layout()
    return fig


def plot_5fold_percentile_distribution(
    df_plot: pd.DataFrame,
    loaded_folds: list,
    red_quota_pct: float,
    yellow_quota_pct: float,
    title_scope: str = None,
    lang: str = None,
):
    """以統一的 OOF 風險百分位 (PR 0–100) 呈現各任務風險排名與 5-Fold 共識（支援中英切換）。"""
    is_zh = ((lang if lang is not None else get_lang()) == "zh")
    if title_scope is None:
        title_scope = "院前 24h 核心急重症 (8 項)" if is_zh else "24h Core Acute Tasks (8)"

    n_tasks = len(df_plot)
    x = np.arange(n_tasks)
    fold_pr_cols = [f"fold{f}_pr" for f in loaded_folds]
    fold_pr_mat = df_plot[fold_pr_cols].values.T

    y_cut = 100.0 - float(yellow_quota_pct)
    r_cut = 100.0 - float(red_quota_pct)
    if y_cut > r_cut:
        y_cut = r_cut

    fig, (ax_bar, ax_hm) = plt.subplots(
        2, 1, figsize=(15.2, 8.2),
        gridspec_kw={"height_ratios": [2.25, 1.15]},
        sharex=True,
    )

    ax_bar.axhspan(
        y_cut, r_cut, color=COLOR_YELLOW, alpha=0.14, zorder=0,
        label=(
            f"[黃] 警戒帶 Top {yellow_quota_pct:.0f}% (PR {y_cut:.0f}~{r_cut:.1f})"
            if is_zh else f"[Yellow] Alert Band Top {yellow_quota_pct:.0f}% (PR {y_cut:.0f}–{r_cut:.1f})"
        ),
    )
    ax_bar.axhspan(
        r_cut, 100.0, color=COLOR_RED, alpha=0.12, zorder=0,
        label=(
            f"[紅] 處置帶 Top {red_quota_pct:.1f}% (PR >= {r_cut:.1f})"
            if is_zh else f"[Red] Action Band Top {red_quota_pct:.1f}% (PR >= {r_cut:.1f})"
        ),
    )
    ax_bar.axhline(y_cut, color="#9C6B21", linestyle="--", linewidth=1.4, zorder=2)
    ax_bar.axhline(r_cut, color="#7A1C1C", linestyle="--", linewidth=1.7, zorder=2)

    bar_colors = [
        COLOR_RED if lv == 2 else (COLOR_YELLOW if lv == 1 else COLOR_GREEN)
        for lv in df_plot["risk_level"]
    ]
    prs = df_plot["risk_pr"].values
    ax_bar.bar(
        x, prs, width=0.48, color=bar_colors, alpha=0.58,
        edgecolor=bar_colors, linewidth=1.5, zorder=3,
        label="5-Fold 集成風險百分位 (PR)" if is_zh else "5-Fold Ensemble Risk PR",
    )

    fold_palette = ["#4A6FA5", "#8E6C88", "#4F9DA6", "#C87D65", "#7B8D6A"]
    fold_markers = ["o", "s", "^", "D", "v"]
    offsets = np.linspace(-0.15, 0.15, len(loaded_folds))
    for f_i, f_num in enumerate(loaded_folds):
        ax_bar.scatter(
            x + offsets[f_i], fold_pr_mat[f_i],
            color=fold_palette[f_i % len(fold_palette)],
            marker=fold_markers[f_i % len(fold_markers)],
            s=34, alpha=0.88, edgecolors="white", linewidths=0.5, zorder=5,
            label=f"Fold {f_num}",
        )

    for idx_t in range(n_tasks):
        pr_v = float(prs[idx_t]) if np.isfinite(prs[idx_t]) else 0.0
        lift_v = float(df_plot["baseline_lift"].iloc[idx_t])
        gt_v = df_plot["ground_truth"].iloc[idx_t]
        max_y = max(pr_v, float(np.nanmax(fold_pr_mat[:, idx_t])) if np.any(np.isfinite(fold_pr_mat[:, idx_t])) else pr_v)

        lbl_lines = f"{format_top_rank(pr_v)}\n({lift_v:.1f}x)"
        ax_bar.text(
            idx_t, min(max_y + 1.8, 102.5), lbl_lines,
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#2B2D2F",
        )
        if gt_v == 1:
            ax_bar.text(
                idx_t, 109.5, "★GT=1",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=COLOR_RED,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FDF2F0", edgecolor=COLOR_RED, alpha=0.92),
            )

    ax_bar.set_ylim(0, 117.5)
    ax_bar.set_yticks([0, 25, 50, 75, y_cut, r_cut, 100])
    ax_bar.set_ylabel("OOF 風險百分位 (PR 0–100)" if is_zh else "OOF Risk Percentile (PR 0–100)", fontweight="bold")
    ax_bar.set_title(
        (
            f"{title_scope} — 風險百分位排名 (Top % / 相對基線倍數) 與 5-Fold 燈號共識"
            if is_zh else
            f"{title_scope} — Risk Percentile Ranking (Top % / Baseline Lift) & 5-Fold Consensus"
        ),
        fontsize=12.3, fontweight="bold",
    )
    ax_bar.legend(loc="lower right", ncol=4, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)

    zone_score = np.where(
        fold_pr_mat < y_cut,
        fold_pr_mat / max(y_cut, 1e-6),
        np.where(
            fold_pr_mat < r_cut,
            1.0 + (fold_pr_mat - y_cut) / max(r_cut - y_cut, 1e-6),
            2.0 + np.clip((fold_pr_mat - r_cut) / max(100.0 - r_cut, 1e-6), 0.0, 1.0),
        ),
    )

    im = ax_hm.imshow(zone_score, aspect="auto", cmap="RdYlGn_r", vmin=0.0, vmax=2.6)
    ax_hm.set_yticks(np.arange(len(loaded_folds)))
    ax_hm.set_yticklabels([f"Fold {f}" for f in loaded_folds], fontweight="bold", fontsize=9)
    ax_hm.set_ylabel("5-Fold 共識\n(Top % / 燈號)" if is_zh else "5-Fold Consensus\n(Top % / Tier)", fontweight="bold", fontsize=9)

    for r_i in range(fold_pr_mat.shape[0]):
        for c_i in range(fold_pr_mat.shape[1]):
            f_pr = fold_pr_mat[r_i, c_i]
            zs = zone_score[r_i, c_i]
            if is_zh:
                tag = "紅" if zs >= 2.0 else ("黃" if zs >= 1.0 else "綠")
            else:
                tag = "R" if zs >= 2.0 else ("Y" if zs >= 1.0 else "G")
            txt_color = "white" if zs >= 2.15 or zs <= 0.30 else "#1A1A1A"
            weight_str = "bold" if zs >= 1.0 else "normal"
            top_s = f"{max(0.1, 100.0 - f_pr):.1f}%" if np.isfinite(f_pr) else "-"
            ax_hm.text(
                c_i, r_i, f"Top {top_s}\n[{tag}]",
                ha="center", va="center", fontsize=7.5, color=txt_color, fontweight=weight_str,
            )

    ax_hm.set_xticks(x)
    ax_hm.set_xticklabels(df_plot["clinical_name"], rotation=26, ha="right", fontsize=8.8, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax_hm, orientation="vertical", fraction=0.018, pad=0.01)
    cbar.set_ticks([0.5, 1.5, 2.3])
    cbar.set_ticklabels(["[綠] 低", "[黃] 警戒", "[紅] 處置"] if is_zh else ["[G] Low", "[Y] Monitor", "[R] Action"])

    plt.tight_layout()
    return fig



# ==========================================
# 6A. 資料集 Label 詳述與 MIMIC-IV Tabular Data 分佈視覺化面板 (Tab 3)
# 參考文獻: Alcaraz, Bouma & Strodthoff, Computers in Biology and Medicine 192 (2025) 110196 (MDS-ED)
# ==========================================
MDS_ED_PAPER_SUMMARY = {
    "citation_short": "Alcaraz, Bouma & Strodthoff, Comput. Biol. Med. 192 (2025) 110196",
    "doi": "10.1016/j.compbiomed.2025.110196",
    "physionet_doi": "10.13026/p90d-vd84",
    "paper_samples": 129057,
    "paper_patients": 71098,
    "paper_visits": 121195,
    "paper_window_min": 90,
    "paper_tabular_features": 470,
    "paper_macro_auroc_det": 0.9115,
    "paper_ecg_only_auroc_det": 0.8565,
    "paper_cr_only_auroc_det": 0.8365,
}

# 100% 對應 MDS-ED 論文 Table C.7、Appendix C 與 Table 4（依 TASK_NAMES 順序 0~14）
MDS_ED_LABEL_SPECS = [
    {
        "task_id": "Task_01",
        "task_name": "deterioration_severe_hypoxemia",
        "group_key": "ACUTE",
        "group_zh": "急性臨床惡化 (24h)",
        "group_en": "Clinical Deterioration (24h)",
        "window_zh": "到院 1.5h 後至 24h 內",
        "window_en": "1.5h–24h post-arrival",
        "criteria_zh": "24 小時內任一血氧飽和度 SpO₂ ≤ 85%",
        "criteria_en": "Oxygen saturation SpO₂ ≤ 85% within 24 h",
        "source_table": "MIMIC-IV-ED: vitalsign.csv",
        "time_precision_zh": "精確時間戳記",
        "time_precision_en": "Exact timestamp",
        "paper_n": 555,
        "paper_auroc": 0.6980,
    },
    {
        "task_id": "Task_02",
        "task_name": "deterioration_ecmo",
        "group_key": "ACUTE",
        "group_zh": "急性臨床惡化 (24h)",
        "group_en": "Clinical Deterioration (24h)",
        "window_zh": "就診當日或隔日",
        "window_en": "Same day or next day",
        "criteria_zh": "ICD-9: 3961, 3965, 3966；ICD-10-PCS: 5A1221Z, 5A1522G, 5A1522H, 5A15223, 5A1522F, 5A15A2F, 5A15A2G, 5A15A2H",
        "criteria_en": "ICD-9: 3961, 3965, 3966; ICD-10-PCS: 5A1221Z, 5A1522G, 5A1522H, 5A15223, 5A1522F, 5A15A2F, 5A15A2G, 5A15A2H",
        "source_table": "MIMIC-IV: procedures_icd.csv",
        "time_precision_zh": "日期近似 (當日/隔日)",
        "time_precision_en": "Date-level (same/next day)",
        "paper_n": 166,
        "paper_auroc": 0.9355,
    },
    {
        "task_id": "Task_03",
        "task_name": "deterioration_vasopressors",
        "group_key": "ACUTE",
        "group_zh": "急性臨床惡化 (24h)",
        "group_en": "Clinical Deterioration (24h)",
        "window_zh": "到院 1.5h 後至 24h 內",
        "window_en": "1.5h–24h post-arrival",
        "criteria_zh": "24h 內給藥：epinephrine, norepinephrine, vasopressin, dobutamine, dopamine 或 phenylephrine",
        "criteria_en": "Within 24 h: epinephrine, norepinephrine, vasopressin, dobutamine, dopamine, or phenylephrine",
        "source_table": "MIMIC-IV-ED: pyxis.csv",
        "time_precision_zh": "精確給藥時間",
        "time_precision_en": "Exact Pyxis timestamp",
        "paper_n": 1171,
        "paper_auroc": 0.9239,
    },
    {
        "task_id": "Task_04",
        "task_name": "deterioration_inotropes",
        "group_key": "ACUTE",
        "group_zh": "急性臨床惡化 (24h)",
        "group_en": "Clinical Deterioration (24h)",
        "window_zh": "到院 1.5h 後至 24h 內",
        "window_en": "1.5h–24h post-arrival",
        "criteria_zh": "24h 內給藥：epinephrine, dobutamine 或 dopamine",
        "criteria_en": "Within 24 h: epinephrine, dobutamine, or dopamine",
        "source_table": "MIMIC-IV-ED: pyxis.csv",
        "time_precision_zh": "精確給藥時間",
        "time_precision_en": "Exact Pyxis timestamp",
        "paper_n": 375,
        "paper_auroc": 0.9400,
    },
    {
        "task_id": "Task_05",
        "task_name": "deterioration_mechanical_ventilation",
        "group_key": "ACUTE",
        "group_zh": "急性臨床惡化 (24h)",
        "group_en": "Clinical Deterioration (24h)",
        "window_zh": "就診當日或隔日",
        "window_en": "Same day or next day",
        "criteria_zh": "ICD-9: 9670, 9671, 9672；ICD-10-PCS: 5A1935Z, 5A1945Z, 5A1955Z",
        "criteria_en": "ICD-9: 9670, 9671, 9672; ICD-10-PCS: 5A1935Z, 5A1945Z, 5A1955Z",
        "source_table": "MIMIC-IV: procedures_icd.csv",
        "time_precision_zh": "日期近似 (當日/隔日)",
        "time_precision_en": "Date-level (same/next day)",
        "paper_n": 4223,
        "paper_auroc": 0.9590,
    },
    {
        "task_id": "Task_06",
        "task_name": "deterioration_cardiac_arrest",
        "group_key": "ACUTE",
        "group_zh": "急性臨床惡化 (24h)",
        "group_en": "Clinical Deterioration (24h)",
        "window_zh": "就診當日或隔日",
        "window_en": "Same day or next day",
        "criteria_zh": "院內心搏停止 (IHCA) 診斷碼 — ICD-9: 4275, V1253；ICD-10-CM: I469, I462, I468",
        "criteria_en": "In-Hospital Cardiac Arrest (IHCA) — ICD-9: 4275, V1253; ICD-10-CM: I469, I462, I468",
        "source_table": "MIMIC-IV-ED: diagnosis.csv & MIMIC-IV: diagnoses_icd.csv",
        "time_precision_zh": "日期近似 (當日/隔日)",
        "time_precision_en": "Date-level (same/next day)",
        "paper_n": 623,
        "paper_auroc": 0.9859,
    },
    {
        "task_id": "Task_07",
        "task_name": "deterioration_icu_24h",
        "group_key": "ICU",
        "group_zh": "加護病房收治 (ICU)",
        "group_en": "ICU Admission",
        "window_zh": "到院 24 小時內",
        "window_en": "Within 24 h of arrival",
        "criteria_zh": "急診到院 24 小時內轉入 ICU",
        "criteria_en": "Admitted to ICU within 24 h of ED arrival",
        "source_table": "MIMIC-IV: icustays.csv",
        "time_precision_zh": "精確入室時間",
        "time_precision_en": "Exact ICU intime",
        "paper_n": 15677,
        "paper_auroc": 0.9147,
    },
    {
        "task_id": "Task_08",
        "task_name": "deterioration_icu_stay",
        "group_key": "ICU",
        "group_zh": "加護病房收治 (ICU)",
        "group_en": "ICU Admission",
        "window_zh": "該次住院全程",
        "window_en": "Entire index stay",
        "criteria_zh": "該次急診／住院期間任一時點轉入 ICU",
        "criteria_en": "Any ICU admission during the index hospital stay",
        "source_table": "MIMIC-IV: icustays.csv",
        "time_precision_zh": "精確入室時間",
        "time_precision_en": "Exact ICU intime",
        "paper_n": 18860,
        "paper_auroc": 0.8979,
    },
    {
        "task_id": "Task_09",
        "task_name": "deterioration_mortality_1d",
        "group_key": "MORT",
        "group_zh": "死亡率追蹤 (Mortality)",
        "group_en": "Mortality",
        "window_zh": "到院 24 小時內 (1d)",
        "window_en": "Within 24 h (1 day)",
        "criteria_zh": "到院 1 日內全因死亡（依死亡日期與出院後 1 年追蹤驗證）",
        "criteria_en": "All-cause death within 1 day of ED arrival (1-year post-discharge follow-up)",
        "source_table": "MIMIC-IV: patients.csv / admissions.csv",
        "time_precision_zh": "死亡日期驗證",
        "time_precision_en": "Validated death date",
        "paper_n": 816,
        "paper_auroc": 0.9600,
    },
    {
        "task_id": "Task_10",
        "task_name": "deterioration_mortality_7d",
        "group_key": "MORT",
        "group_zh": "死亡率追蹤 (Mortality)",
        "group_en": "Mortality",
        "window_zh": "到院 7 天內",
        "window_en": "Within 7 days",
        "criteria_zh": "到院 7 日內全因死亡",
        "criteria_en": "All-cause death within 7 days of ED arrival",
        "source_table": "MIMIC-IV: patients.csv / admissions.csv",
        "time_precision_zh": "死亡日期驗證",
        "time_precision_en": "Validated death date",
        "paper_n": 2273,
        "paper_auroc": 0.9429,
    },
    {
        "task_id": "Task_11",
        "task_name": "deterioration_mortality_28d",
        "group_key": "MORT",
        "group_zh": "死亡率追蹤 (Mortality)",
        "group_en": "Mortality",
        "window_zh": "到院 28 天內",
        "window_en": "Within 28 days",
        "criteria_zh": "到院 28 日內全因死亡（論文 Table 4 與資料集定義為 28 天）",
        "criteria_en": "All-cause death within 28 days of ED arrival (Table 4 & dataset definition)",
        "source_table": "MIMIC-IV: patients.csv / admissions.csv",
        "time_precision_zh": "死亡日期驗證",
        "time_precision_en": "Validated death date",
        "paper_n": 5150,
        "paper_auroc": 0.9115,
    },
    {
        "task_id": "Task_12",
        "task_name": "deterioration_mortality_90d",
        "group_key": "MORT",
        "group_zh": "死亡率追蹤 (Mortality)",
        "group_en": "Mortality",
        "window_zh": "到院 90 天內",
        "window_en": "Within 90 days",
        "criteria_zh": "到院 90 日內全因死亡（含出院後追蹤）",
        "criteria_en": "All-cause death within 90 days of ED arrival (incl. post-discharge)",
        "source_table": "MIMIC-IV: patients.csv / admissions.csv",
        "time_precision_zh": "死亡日期驗證",
        "time_precision_en": "Validated death date",
        "paper_n": 9297,
        "paper_auroc": 0.8952,
    },
    {
        "task_id": "Task_13",
        "task_name": "deterioration_mortality_180d",
        "group_key": "MORT",
        "group_zh": "死亡率追蹤 (Mortality)",
        "group_en": "Mortality",
        "window_zh": "到院 180 天內",
        "window_en": "Within 180 days",
        "criteria_zh": "到院 180 日內全因死亡（半年預後）",
        "criteria_en": "All-cause death within 180 days of ED arrival (6-month outcome)",
        "source_table": "MIMIC-IV: patients.csv / admissions.csv",
        "time_precision_zh": "死亡日期驗證",
        "time_precision_en": "Validated death date",
        "paper_n": 12839,
        "paper_auroc": 0.8894,
    },
    {
        "task_id": "Task_14",
        "task_name": "deterioration_mortality_365d",
        "group_key": "MORT",
        "group_zh": "死亡率追蹤 (Mortality)",
        "group_en": "Mortality",
        "window_zh": "到院 365 天內",
        "window_en": "Within 365 days",
        "criteria_zh": "到院 365 日內全因死亡（1 年追蹤上限）",
        "criteria_en": "All-cause death within 365 days of ED arrival (1-year follow-up)",
        "source_table": "MIMIC-IV: patients.csv / admissions.csv",
        "time_precision_zh": "死亡日期驗證",
        "time_precision_en": "Validated death date",
        "paper_n": 17756,
        "paper_auroc": 0.8768,
    },
    {
        "task_id": "Task_15",
        "task_name": "deterioration_mortality_stay",
        "group_key": "MORT",
        "group_zh": "死亡率追蹤 (Mortality)",
        "group_en": "Mortality",
        "window_zh": "該次急診／住院期間",
        "window_en": "During index stay",
        "criteria_zh": "於最終出院時間前發生院內死亡（結合 admissions 出院時間戳計算）",
        "criteria_en": "In-hospital death prior to final discharge (using admissions dischtime)",
        "source_table": "MIMIC-IV: admissions.csv / patients.csv",
        "time_precision_zh": "精確出院時間",
        "time_precision_en": "Discharge datetime",
        "paper_n": 99,
        "paper_auroc": 0.9423,
    },
]

# 對應論文 Appendix C (Table C.9 & C.10) 異常值過濾門檻與 v4.3 院前衍生規則
MDS_ED_FEATURE_META = {
    "demographics_age": {
        "unit_zh": "歲", "unit_en": "yrs",
        "paper_ref": "Med 64 (SD 28); ≥18 yrs",
        "clean_rule_zh": "收案門檻 Age ≥ 18 歲",
        "clean_rule_en": "Inclusion: Age ≥ 18 yrs",
        "clin_lines": [(75.0, "75y DNR")],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "vitals_temperature_first": {
        "unit_zh": "°C / °F", "unit_en": "°C / °F",
        "paper_ref": "Med 36.6 °C (IQR 0.55)",
        "clean_rule_zh": "移除 <50°F 或 >150°F（論文轉 °C）",
        "clean_rule_en": "Drop <50°F or >150°F (paper converts to °C)",
        "clin_lines": [],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "vitals_heartrate_first": {
        "unit_zh": "bpm", "unit_en": "bpm",
        "paper_ref": "Med 84 (IQR 30)",
        "clean_rule_zh": "移除 >700 bpm（論文 Table C.9）",
        "clean_rule_en": "Drop >700 bpm (Table C.9)",
        "clin_lines": [(100.0, "100")],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "vitals_resprate_first": {
        "unit_zh": "/min", "unit_en": "/min",
        "paper_ref": "Med 18 (IQR 4)",
        "clean_rule_zh": "移除 >300 /min（論文 Table C.9）",
        "clean_rule_en": "Drop >300 /min (Table C.9)",
        "clin_lines": [(22.0, "22")],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "vitals_o2sat_first": {
        "unit_zh": "%", "unit_en": "%",
        "paper_ref": "Med 99 (IQR 3)",
        "clean_rule_zh": "移除 <0% 或 >100%（論文 Table C.9）",
        "clean_rule_en": "Drop <0% or >100% (Table C.9)",
        "clin_lines": [(92.0, "92%")],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "vitals_sbp_first": {
        "unit_zh": "mmHg", "unit_en": "mmHg",
        "paper_ref": "Med 130 (IQR 35)",
        "clean_rule_zh": "移除 >500 mmHg（論文 Table C.9）",
        "clean_rule_en": "Drop >500 mmHg (Table C.9)",
        "clin_lines": [(90.0, "90")],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "vitals_dbp_first": {
        "unit_zh": "mmHg", "unit_en": "mmHg",
        "paper_ref": "Med 73 (IQR 23)",
        "clean_rule_zh": "移除 >500 mmHg（論文 Table C.9）",
        "clean_rule_en": "Drop >500 mmHg (Table C.9)",
        "clin_lines": [],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "labvalues_glucose_first": {
        "unit_zh": "mg/dL", "unit_en": "mg/dL",
        "paper_ref": "Med 113 (IQR 50)",
        "clean_rule_zh": "移除 >2000 mg/dL（論文 Table C.10）",
        "clean_rule_en": "Drop >2000 mg/dL (Table C.10)",
        "clin_lines": [(70.0, "70")],
        "role_zh": "模型輸入 (PLR)", "role_en": "Model Input (PLR)",
    },
    "derived_shock_index": {
        "unit_zh": "ratio", "unit_en": "ratio",
        "paper_ref": "v4.3 Pre-hospital Derived",
        "clean_rule_zh": "HR / clip(SBP, 40–300)，截斷 [0.1, 4.0]",
        "clean_rule_en": "HR / clip(SBP, 40–300), clipped [0.1, 4.0]",
        "clin_lines": [(0.9, "0.9")],
        "role_zh": "v4.3 衍生輸入", "role_en": "v4.3 Derived Input",
    },
    "derived_pulse_pressure": {
        "unit_zh": "mmHg", "unit_en": "mmHg",
        "paper_ref": "v4.3 Pre-hospital Derived",
        "clean_rule_zh": "SBP − DBP，截斷 [−20, 200]",
        "clean_rule_en": "SBP − DBP, clipped [−20, 200]",
        "clin_lines": [],
        "role_zh": "v4.3 衍生輸入", "role_en": "v4.3 Derived Input",
    },
    "derived_map": {
        "unit_zh": "mmHg", "unit_en": "mmHg",
        "paper_ref": "v4.3 Pre-hospital Derived",
        "clean_rule_zh": "(SBP + 2·DBP) / 3，截斷 [20, 220]",
        "clean_rule_en": "(SBP + 2·DBP) / 3, clipped [20, 220]",
        "clin_lines": [(65.0, "65")],
        "role_zh": "v4.3 衍生輸入", "role_en": "v4.3 Derived Input",
    },
    "derived_spo2_rr_ratio": {
        "unit_zh": "ratio", "unit_en": "ratio",
        "paper_ref": "v4.3 Pre-hospital Derived",
        "clean_rule_zh": "SpO₂ / clip(RR, 4–80)，截斷 [0.5, 25.0]",
        "clean_rule_en": "SpO₂ / clip(RR, 4–80), clipped [0.5, 25.0]",
        "clin_lines": [],
        "role_zh": "v4.3 衍生輸入", "role_en": "v4.3 Derived Input",
    },
}


def _summarize_cont_feature_bins(
    tv_vals: np.ndarray,
    te_vals: np.ndarray,
    comp_y_all: np.ndarray,
    feat_key: str,
    n_bins: int = 36,
) -> dict:
    """向量化預計算單一連續特徵之統計量與 4 組直方圖計數 (All / TrainVal / Test / 24h Acute Pos vs Neg)。"""
    tv_a = np.asarray(tv_vals, dtype=np.float32)
    te_a = np.asarray(te_vals, dtype=np.float32)
    all_a = np.concatenate([tv_a, te_a], axis=0)

    n_all = len(all_a)
    n_tv = len(tv_a)
    n_te = len(te_a)

    v_all = all_a[np.isfinite(all_a)]
    v_tv = tv_a[np.isfinite(tv_a)]
    v_te = te_a[np.isfinite(te_a)]

    miss_all_pct = 100.0 * float(n_all - len(v_all)) / max(n_all, 1)
    miss_tv_pct = 100.0 * float(n_tv - len(v_tv)) / max(n_tv, 1)
    miss_te_pct = 100.0 * float(n_te - len(v_te)) / max(n_te, 1)

    if len(v_all) == 0:
        return {
            "feat_key": feat_key, "n_valid": 0, "n_total": n_all,
            "miss_all_pct": miss_all_pct, "miss_tv_pct": miss_tv_pct, "miss_te_pct": miss_te_pct,
            "min": np.nan, "p01": np.nan, "p25": np.nan, "median": np.nan,
            "p75": np.nan, "iqr": np.nan, "p99": np.nan, "max": np.nan,
            "mean": np.nan, "std": np.nan,
            "edges": None, "hist_all": None, "hist_tv": None, "hist_te": None,
            "hist_pos": None, "hist_neg": None,
            "pos_median": np.nan, "neg_median": np.nan, "detected_unit": "",
        }

    q_vals = np.percentile(v_all, [0.5, 1.0, 25.0, 50.0, 75.0, 99.0, 99.5])
    lo_vis, hi_vis = float(q_vals[0]), float(q_vals[6])
    if hi_vis <= lo_vis + 1e-6:
        lo_vis, hi_vis = float(np.min(v_all)), float(np.max(v_all))
    if hi_vis <= lo_vis + 1e-6:
        lo_vis, hi_vis = lo_vis - 1.0, hi_vis + 1.0

    if feat_key == "vitals_o2sat_first":
        lo_vis = max(75.0, min(lo_vis, 90.0))
        hi_vis = 100.0
    elif feat_key == "demographics_age":
        lo_vis = max(18.0, float(np.min(v_all)))
        hi_vis = min(102.0, float(np.max(v_all)))

    edges = np.linspace(lo_vis, hi_vis, n_bins + 1, dtype=np.float64)
    hist_all, _ = np.histogram(v_all, bins=edges)
    hist_tv, _ = np.histogram(v_tv, bins=edges)
    hist_te, _ = np.histogram(v_te, bins=edges)

    pos_mask = np.isfinite(all_a) & (comp_y_all == 1)
    neg_mask = np.isfinite(all_a) & (comp_y_all == 0)
    v_pos = all_a[pos_mask]
    v_neg = all_a[neg_mask]
    hist_pos, _ = np.histogram(v_pos, bins=edges) if len(v_pos) > 0 else (np.zeros(n_bins, dtype=np.int64), edges)
    hist_neg, _ = np.histogram(v_neg, bins=edges) if len(v_neg) > 0 else (np.zeros(n_bins, dtype=np.int64), edges)

    detected_unit = ""
    if feat_key == "vitals_temperature_first":
        detected_unit = "°F" if float(q_vals[3]) > 50.0 else "°C"

    return {
        "feat_key": feat_key,
        "n_valid": int(len(v_all)),
        "n_total": int(n_all),
        "miss_all_pct": miss_all_pct,
        "miss_tv_pct": miss_tv_pct,
        "miss_te_pct": miss_te_pct,
        "min": float(np.min(v_all)),
        "p01": float(q_vals[1]),
        "p25": float(q_vals[2]),
        "median": float(q_vals[3]),
        "p75": float(q_vals[4]),
        "iqr": float(q_vals[4] - q_vals[2]),
        "p99": float(q_vals[5]),
        "max": float(np.max(v_all)),
        "mean": float(np.mean(v_all)),
        "std": float(np.std(v_all)),
        "edges": edges,
        "hist_all": hist_all.astype(np.int64),
        "hist_tv": hist_tv.astype(np.int64),
        "hist_te": hist_te.astype(np.int64),
        "hist_pos": hist_pos.astype(np.int64),
        "hist_neg": hist_neg.astype(np.int64),
        "pos_median": float(np.median(v_pos)) if len(v_pos) > 0 else np.nan,
        "neg_median": float(np.median(v_neg)) if len(v_neg) > 0 else np.nan,
        "detected_unit": detected_unit,
    }


def build_mimic_dataset_profile(
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    Y_tv: np.ndarray,
    Y_test: np.ndarray,
    schema: dict,
    cfg: dict,
) -> dict:
    """
    於資料載入階段一次性預計算完整 MIMIC-IV / MDS-ED Tabular Data 與 15 項 Label 統計摘要，
    僅保存精簡統計與分箱結果（數 KB 記憶體），供 Tab 3 即時零延遲繪圖與雙語呈現。
    """
    n_tv = int(len(train_val_df))
    n_te = int(len(test_df))
    n_total = n_tv + n_te

    n_unique_patients = None
    if "subject_id" in train_val_df.columns and "subject_id" in test_df.columns:
        n_unique_patients = int(pd.concat([train_val_df["subject_id"], test_df["subject_id"]], ignore_index=True).nunique(dropna=True))

    n_unique_visits = None
    for v_col in ("stay_id", "ed_stay_id", "hadm_id"):
        if v_col in train_val_df.columns and v_col in test_df.columns:
            n_unique_visits = int(pd.concat([train_val_df[v_col], test_df[v_col]], ignore_index=True).nunique(dropna=True))
            break

    Y_all = np.concatenate([Y_tv, Y_test], axis=0) if (Y_test is not None and len(Y_test) == n_te) else Y_tv
    comp_y_tv = compute_composite_binary_label(Y_tv, indices=ACUTE_COMPOSITE_INDICES)
    comp_y_te = (
        compute_composite_binary_label(Y_test, indices=ACUTE_COMPOSITE_INDICES)
        if (Y_test is not None and len(Y_test) == n_te) else np.full(n_te, np.nan, dtype=np.float32)
    )
    comp_y_all = np.concatenate([comp_y_tv, comp_y_te], axis=0)

    valid_comp_all = comp_y_all[np.isfinite(comp_y_all)]
    comp_pos_all = int(np.sum(valid_comp_all == 1))
    comp_prev_all_pct = 100.0 * comp_pos_all / max(len(valid_comp_all), 1)

    label_stats = []
    num_tasks = Y_tv.shape[1]
    for t_i in range(num_tasks):
        y_t_tv = Y_tv[:, t_i]
        y_t_te = Y_test[:, t_i] if (Y_test is not None and Y_test.shape[1] > t_i) else np.full(n_te, np.nan, dtype=np.float32)
        y_t_all = np.concatenate([y_t_tv, y_t_te], axis=0)

        val_tv = y_t_tv[np.isfinite(y_t_tv)]
        val_te = y_t_te[np.isfinite(y_t_te)]
        val_all = y_t_all[np.isfinite(y_t_all)]

        pos_tv = int(np.sum(val_tv == 1))
        pos_te = int(np.sum(val_te == 1))
        pos_all = int(np.sum(val_all == 1))

        label_stats.append({
            "task_idx": t_i,
            "task_id": f"Task_{t_i+1:02d}",
            "task_name": TASK_NAMES[t_i] if t_i < len(TASK_NAMES) else f"Task_{t_i+1:02d}",
            "pos_all": pos_all,
            "valid_all": int(len(val_all)),
            "prev_all_pct": 100.0 * pos_all / max(len(val_all), 1),
            "mask_all_pct": 100.0 * float(n_total - len(val_all)) / max(n_total, 1),
            "pos_tv": pos_tv,
            "prev_tv_pct": 100.0 * pos_tv / max(len(val_tv), 1),
            "pos_te": pos_te,
            "prev_te_pct": 100.0 * pos_te / max(len(val_te), 1),
        })

    demo_cat_tv = np.asarray(train_val_df["demo_cat_features"].tolist(), dtype=np.float32)
    demo_cat_te = np.asarray(test_df["demo_cat_features"].tolist(), dtype=np.float32)

    clin_cat_tv = np.asarray(train_val_df["clin_cat_features"].tolist(), dtype=np.float32)
    clin_cat_te = np.asarray(test_df["clin_cat_features"].tolist(), dtype=np.float32)

    def _cat_counts(arr_tv, arr_te, codes):
        out = {}
        for c in codes:
            c_tv = int(np.sum(np.isfinite(arr_tv) & (np.rint(arr_tv) == c)))
            c_te = int(np.sum(np.isfinite(arr_te) & (np.rint(arr_te) == c)))
            out[int(c)] = {"all": c_tv + c_te, "tv": c_tv, "te": c_te}
        m_tv = int(np.sum(~np.isfinite(arr_tv)))
        m_te = int(np.sum(~np.isfinite(arr_te)))
        out["missing"] = {"all": m_tv + m_te, "tv": m_tv, "te": m_te}
        return out

    cat_distributions = {}
    for d_i, d_name in enumerate(schema.get("demo_cat_features", [])):
        if "gender" in d_name:
            cat_distributions["gender"] = _cat_counts(demo_cat_tv[:, d_i], demo_cat_te[:, d_i], [0, 1])
        elif "ethnicity" in d_name:
            cat_distributions["ethnicity"] = _cat_counts(demo_cat_tv[:, d_i], demo_cat_te[:, d_i], [0, 1, 2, 3, 4])

    for c_i, c_name in enumerate(schema.get("clin_cat_features", [])):
        if c_name.startswith("vitals_acuity"):
            cat_distributions["esi"] = _cat_counts(clin_cat_tv[:, c_i], clin_cat_te[:, c_i], [1, 2, 3, 4, 5])
        elif c_name == "clin_is_trauma":
            cat_distributions["trauma"] = _cat_counts(clin_cat_tv[:, c_i], clin_cat_te[:, c_i], [0, 1])

    if "trauma" not in cat_distributions and "is_trauma" in train_val_df.columns and "is_trauma" in test_df.columns:
        cat_distributions["trauma"] = _cat_counts(
            pd.to_numeric(train_val_df["is_trauma"], errors="coerce").values.astype(np.float32),
            pd.to_numeric(test_df["is_trauma"], errors="coerce").values.astype(np.float32),
            [0, 1],
        )

    demo_cont_tv = np.asarray(train_val_df["demo_cont_features"].tolist(), dtype=np.float32)
    demo_cont_te = np.asarray(test_df["demo_cont_features"].tolist(), dtype=np.float32)
    cont_profiles = {}
    cont_order = []

    for d_i, d_name in enumerate(schema.get("demo_cont_features", [])):
        cont_profiles[d_name] = _summarize_cont_feature_bins(
            demo_cont_tv[:, d_i], demo_cont_te[:, d_i], comp_y_all, d_name, n_bins=34
        )
        cont_order.append(d_name)

    age_quantiles_paper = None
    if "demographics_age" in cont_profiles:
        age_all = np.concatenate([demo_cont_tv[:, 0], demo_cont_te[:, 0]], axis=0)
        age_v = age_all[np.isfinite(age_all)]
        n_av = max(len(age_v), 1)
        age_quantiles_paper = [
            ("18–49", int(np.sum((age_v >= 18) & (age_v <= 49))), 100.0 * float(np.sum((age_v >= 18) & (age_v <= 49))) / n_av),
            ("50–64", int(np.sum((age_v >= 50) & (age_v <= 64))), 100.0 * float(np.sum((age_v >= 50) & (age_v <= 64))) / n_av),
            ("65–77", int(np.sum((age_v >= 65) & (age_v <= 77))), 100.0 * float(np.sum((age_v >= 65) & (age_v <= 77))) / n_av),
            ("78+",   int(np.sum(age_v >= 78)),                  100.0 * float(np.sum(age_v >= 78)) / n_av),
        ]

    raw_clin_names_all = list(schema["clin_cont_features"])
    orig_k = int(schema["clin_cont_raw_count"])
    clin_tv_raw = np.asarray(train_val_df["clin_cont_features"].tolist(), dtype=np.float32)
    clin_te_raw = np.asarray(test_df["clin_cont_features"].tolist(), dtype=np.float32)

    clin_tv_der, _, der_names = append_derived_prehospital_vitals(clin_tv_raw, raw_clin_names_all, orig_k)
    clin_te_der, _, _ = append_derived_prehospital_vitals(clin_te_raw, raw_clin_names_all, orig_k)
    all_raw_and_der_names = raw_clin_names_all[:orig_k] + der_names

    for f_i, f_name in enumerate(all_raw_and_der_names):
        if f_i < clin_tv_der.shape[1] and f_i < clin_te_der.shape[1]:
            cont_profiles[f_name] = _summarize_cont_feature_bins(
                clin_tv_der[:, f_i], clin_te_der[:, f_i], comp_y_all, f_name, n_bins=36
            )
            cont_order.append(f_name)

    vital_idx_list = [
        i for i in range(orig_k)
        if any(raw_clin_names_all[i].startswith(pfx) for pfx in PRE_HOSP_VITAL_PREFIXES)
    ]
    all_6_miss_pct = np.nan
    all_6_miss_n = 0
    t06_rate_miss6 = np.nan
    t06_rate_has_vitals = np.nan
    if len(vital_idx_list) > 0:
        vit_all = np.concatenate([clin_tv_raw[:, vital_idx_list], clin_te_raw[:, vital_idx_list]], axis=0)
        miss6_mask = np.all(np.isnan(vit_all), axis=1)
        all_6_miss_n = int(np.sum(miss6_mask))
        all_6_miss_pct = 100.0 * all_6_miss_n / max(n_total, 1)
        if Y_all.shape[1] > 5:
            y06 = Y_all[:, 5]
            m_pos6 = miss6_mask & np.isfinite(y06)
            m_hasv = (~miss6_mask) & np.isfinite(y06)
            if np.any(m_pos6):
                t06_rate_miss6 = 100.0 * float(np.mean(y06[m_pos6] == 1))
            if np.any(m_hasv):
                t06_rate_has_vitals = 100.0 * float(np.mean(y06[m_hasv] == 1))

    return {
        "n_total": n_total,
        "n_tv": n_tv,
        "n_te": n_te,
        "n_unique_patients": n_unique_patients,
        "n_unique_visits": n_unique_visits,
        "comp_pos_all": comp_pos_all,
        "comp_prev_all_pct": comp_prev_all_pct,
        "label_stats": label_stats,
        "cat_distributions": cat_distributions,
        "age_quantiles_paper": age_quantiles_paper,
        "cont_profiles": cont_profiles,
        "cont_order": cont_order,
        "all_6_miss_n": all_6_miss_n,
        "all_6_miss_pct": all_6_miss_pct,
        "t06_rate_miss6": t06_rate_miss6,
        "t06_rate_has_vitals": t06_rate_has_vitals,
    }


def plot_label_prevalence_and_masking(profile: dict, df_summary: pd.DataFrame = None, lang: str = "zh"):
    """繪製 15 項臨床惡化 Label 盛行率 (TrainVal vs. Test) 與收案窗前遮蔽率 (NaN Masking) 雙面板圖。"""
    is_zh = (lang == "zh")
    lstats = profile["label_stats"]
    n_t = len(lstats)
    y = np.arange(n_t)

    labels_y = []
    for i, st_row in enumerate(lstats):
        tid = st_row["task_id"]
        short_nm = get_task_short_name(tid, lang=lang)
        labels_y.append(f"T{i+1:02d}  {short_nm}")

    prev_tv = np.array([r["prev_tv_pct"] for r in lstats], dtype=float)
    prev_te = np.array([r["prev_te_pct"] for r in lstats], dtype=float)
    pos_all = np.array([r["pos_all"] for r in lstats], dtype=int)
    mask_pct = np.array([r["mask_all_pct"] for r in lstats], dtype=float)
    grp_keys = [MDS_ED_LABEL_SPECS[i]["group_key"] if i < len(MDS_ED_LABEL_SPECS) else "MORT" for i in range(n_t)]

    grp_colors = {
        "ACUTE": COLOR_RED,
        "ICU": COLOR_YELLOW,
        "MORT": COLOR_SLATE,
    }
    bar_colors = [grp_colors[g] for g in grp_keys]

    fig = plt.figure(figsize=(15.8, 7.8), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.55, 0.85], wspace=0.10, left=0.145, right=0.975, top=0.84, bottom=0.13)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)

    h = 0.36
    ax1.barh(y - h / 2, prev_tv, height=h, color=bar_colors, alpha=0.86,
             label="開發集盛行率 (TrainVal, 80%)" if is_zh else "TrainVal Prevalence (80%)")
    ax1.barh(y + h / 2, prev_te, height=h, color="#495057", alpha=0.42, edgecolor="#343A40", linewidth=0.6,
             label="獨立測試集盛行率 (Hold-out Test, 20%)" if is_zh else "Hold-out Test Prevalence (20%)")

    for i in range(n_t):
        mx = max(prev_tv[i], prev_te[i])
        ax1.text(
            mx + 0.28, y[i],
            f"{prev_tv[i]:.2f}% / {prev_te[i]:.2f}%  (n={pos_all[i]:,})",
            va="center", ha="left", fontsize=8.1, color="#212529", fontweight="bold" if prev_tv[i] < 1.0 else "normal",
        )

    for sep in (5.5, 7.5):
        ax1.axhline(sep, color="#495057", ls="--", lw=1.1, alpha=0.75)
        ax2.axhline(sep, color="#495057", ls="--", lw=1.1, alpha=0.75)

    max_prev = float(max(np.max(prev_tv), np.max(prev_te), 1.0))
    ax1.set_xlim(0, max_prev * 1.44)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_y, fontsize=9.2, fontweight="bold", color="#212529")
    ax1.invert_yaxis()
    ax1.set_xlabel("陽性事件盛行率 Prevalence (%)" if is_zh else "Positive Event Prevalence (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "A. 15 項臨床惡化標籤盛行率分佈（TrainVal vs. Test 層化對齊）"
        if is_zh else "(A) 15 Deterioration Label Prevalences (TrainVal vs. Hold-out Test)",
        fontsize=11.2, fontweight="bold", pad=10, color="#1F2421",
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    grp_patches = [
        patches.Patch(facecolor=COLOR_RED, alpha=0.86, label="急性臨床惡化 (T01–T06)" if is_zh else "Clinical Deterioration (T01–T06)"),
        patches.Patch(facecolor=COLOR_YELLOW, alpha=0.86, label="加護病房收治 (T07–T08)" if is_zh else "ICU Admission (T07–T08)"),
        patches.Patch(facecolor=COLOR_SLATE, alpha=0.86, label="死亡率追蹤 (T09–T15)" if is_zh else "Mortality (T09–T15)"),
        patches.Patch(facecolor="#495057", alpha=0.42, edgecolor="#343A40", label="獨立測試集 (Test)" if is_zh else "Hold-out Test"),
    ]
    ax1.legend(handles=grp_patches, loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    ax2.barh(y, mask_pct, height=0.56, color=COLOR_GREEN, alpha=0.78, edgecolor="#3E5C4E", linewidth=0.6)
    max_m = max(float(np.max(mask_pct)), 1.0)
    for i in range(n_t):
        ax2.text(
            mask_pct[i] + max_m * 0.03, y[i],
            f"{mask_pct[i]:.2f}%",
            va="center", ha="left", fontsize=8.2, color="#2B3033",
        )
    ax2.set_xlim(0, max_m * 1.32)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", left=False)
    ax2.set_xlabel("標籤遮蔽率 NaN Masked (%)" if is_zh else "Masked Label Rate (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "B. 收案窗前已發生／不確定之遮蔽比例 (NaN)"
        if is_zh else "(B) Pre-Window Masked / Indeterminate Labels (%)",
        fontsize=11.0, fontweight="bold", pad=10, color="#1F2421",
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    if is_zh:
        fig.suptitle(
            f"MIMIC-IV (MDS-ED) 15 項臨床惡化標籤盛行率與遮蔽機制概覽 (N = {profile['n_total']:,})",
            fontsize=13.5, fontweight="bold", y=0.955, color="#111111",
        )
        sub = "盛行率橫跨極罕見 (<0.5%：ECMO、心搏停止、低血氧、住院死亡) 至中高度 (>10%：ICU、365d 死亡)；面板 B 含 1.5h 窗前事件與無法判定者（如 T01 輕症快速離院無後續 SpO2）"
    else:
        fig.suptitle(
            f"MIMIC-IV (MDS-ED) 15 Deterioration Labels — Prevalence & Pre-Window Masking (N = {profile['n_total']:,})",
            fontsize=13.5, fontweight="bold", y=0.955, color="#111111",
        )
        sub = "Prevalence spans ultra-rare (<0.5%: ECMO, IHCA, hypoxemia, in-stay mortality) to common (>10%: ICU, 365d mortality); Panel B covers pre-window events & indeterminate targets (e.g., T01 fast discharge without follow-up SpO2)"
    fig.text(0.55, 0.903, sub, ha="center", va="center", fontsize=8.9, color="#495057")
    return fig


def plot_mimic_demographics_and_categorical(
    profile: dict,
    split_mode: str = "all",
    cur_patient_age: float = np.nan,
    lang: str = "zh",
):
    """繪製 MIMIC-IV 人口學與類別特徵 4 宮格分佈圖 (Age、Gender、Ethnicity、Trauma & ESI)。"""
    is_zh = (lang == "zh")
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4), gridspec_kw={"width_ratios": [1.35, 0.85, 1.25, 1.15]}, facecolor="white")

    # 1) Age distribution
    ax_age = axes[0]
    age_p = profile["cont_profiles"].get("demographics_age")
    if age_p is not None and age_p["edges"] is not None:
        edges = age_p["edges"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges) * 0.92
        if split_mode == "tv_vs_test":
            d_tv = age_p["hist_tv"] / max(np.sum(age_p["hist_tv"]) * np.mean(np.diff(edges)), 1e-8)
            d_te = age_p["hist_te"] / max(np.sum(age_p["hist_te"]) * np.mean(np.diff(edges)), 1e-8)
            ax_age.bar(centers, d_tv, width=widths, color=COLOR_SLATE, alpha=0.50, label="TrainVal")
            ax_age.step(centers, d_te, where="mid", color=COLOR_RED, lw=1.8, label="Test")
            ax_age.set_ylabel("機率密度 Density" if is_zh else "Density", fontsize=8.8, fontweight="bold")
        elif split_mode == "acute_pos_vs_neg":
            d_neg = age_p["hist_neg"] / max(np.sum(age_p["hist_neg"]) * np.mean(np.diff(edges)), 1e-8)
            d_pos = age_p["hist_pos"] / max(np.sum(age_p["hist_pos"]) * np.mean(np.diff(edges)), 1e-8)
            ax_age.bar(centers, d_neg, width=widths, color=COLOR_GREEN, alpha=0.45, label="無 24h 急重症" if is_zh else "No 24h Acute")
            ax_age.step(centers, d_pos, where="mid", color=COLOR_RED, lw=2.0, label="24h 急重症 (+)" if is_zh else "24h Acute (+)")
            ax_age.set_ylabel("機率密度 Density" if is_zh else "Density", fontsize=8.8, fontweight="bold")
        else:
            ax_age.bar(centers, age_p["hist_all"] / 1000.0, width=widths, color=COLOR_SLATE, alpha=0.78, edgecolor="white", lw=0.4)
            ax_age.set_ylabel("樣本數 (千筆)" if is_zh else "Samples (×1k)", fontsize=8.8, fontweight="bold")

        ax_age.axvline(age_p["median"], color="#1D3557", ls="--", lw=1.3, label=f"Med {age_p['median']:.0f}")
        ax_age.axvline(75.0, color=COLOR_YELLOW, ls=":", lw=1.6, label="75y DNR")
        if np.isfinite(cur_patient_age):
            ax_age.axvline(cur_patient_age, color=COLOR_RED, ls="-", lw=2.0, label=f"{'病患' if is_zh else 'Case'} {cur_patient_age:.0f}")
        ax_age.set_xlabel("年齡 Age (歲)" if is_zh else "Age (years)", fontsize=9.0, fontweight="bold")
        ax_age.set_title(
            f"年齡分佈 (Med {age_p['median']:.0f}, IQR {age_p['iqr']:.0f})" if is_zh else f"Age (Med {age_p['median']:.0f}, IQR {age_p['iqr']:.0f})",
            fontsize=10.3, fontweight="bold",
        )
        ax_age.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.88)
        ax_age.grid(axis="y", ls=":", alpha=0.45)

    # 2) Gender (Blinded)
    ax_gen = axes[1]
    gen_d = profile["cat_distributions"].get("gender")
    if gen_d is not None:
        g_codes = [0, 1]
        g_lbls = [get_gender_label(c, lang=lang).split(" (")[0] for c in g_codes]
        g_vals = np.array([gen_d[c]["all"] for c in g_codes], dtype=float)
        g_pct = 100.0 * g_vals / max(np.sum(g_vals), 1.0)
        bars_g = ax_gen.bar(g_lbls, g_pct, width=0.52, color=[COLOR_GREEN, COLOR_SLATE], alpha=0.84)
        for b, pct, cnt in zip(bars_g, g_pct, g_vals):
            ax_gen.text(b.get_x() + b.get_width() / 2, pct + 1.5, f"{pct:.1f}%\n({int(cnt):,})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_gen.set_ylim(0, 74)
        ax_gen.set_ylabel("比例 (%)" if is_zh else "Proportion (%)", fontsize=8.8, fontweight="bold")
        ax_gen.set_title("性別 (推論盲蔽)" if is_zh else "Gender (Blinded)", fontsize=10.3, fontweight="bold")
        ax_gen.grid(axis="y", ls=":", alpha=0.45)

    # 3) Ethnicity (Blinded)
    ax_eth = axes[2]
    eth_d = profile["cat_distributions"].get("ethnicity")
    if eth_d is not None:
        e_codes = [4, 1, 2, 3, 0]
        e_lbls = [get_ethnicity_label(c, lang=lang).split(" (")[0] for c in e_codes]
        e_vals = np.array([eth_d[c]["all"] for c in e_codes], dtype=float)
        e_pct = 100.0 * e_vals / max(np.sum(e_vals), 1.0)
        ye = np.arange(len(e_codes))
        ax_eth.barh(ye, e_pct, height=0.58, color=["#4A6FA5", "#6B9080", "#D49A4A", "#9E9E9E", "#8E6C88"], alpha=0.86)
        for idx_e, (pct, cnt) in enumerate(zip(e_pct, e_vals)):
            ax_eth.text(pct + 1.2, idx_e, f"{pct:.1f}% ({int(cnt):,})", va="center", ha="left", fontsize=7.8, fontweight="bold")
        ax_eth.set_yticks(ye)
        ax_eth.set_yticklabels(e_lbls, fontsize=8.5, fontweight="bold")
        ax_eth.invert_yaxis()
        ax_eth.set_xlim(0, max(float(np.max(e_pct)) * 1.52, 25.0))
        ax_eth.set_xlabel("比例 (%)" if is_zh else "Proportion (%)", fontsize=8.8, fontweight="bold")
        ax_eth.set_title("種族分佈 (推論盲蔽)" if is_zh else "Ethnicity (Blinded)", fontsize=10.3, fontweight="bold")
        ax_eth.grid(axis="x", ls=":", alpha=0.45)

    # 4) ESI Acuity (No-ESI) + Trauma
    ax_cat = axes[3]
    esi_d = profile["cat_distributions"].get("esi")
    tr_d = profile["cat_distributions"].get("trauma")
    if esi_d is not None:
        e_lvls = [1, 2, 3, 4, 5]
        e_cnts = np.array([esi_d[c]["all"] for c in e_lvls], dtype=float)
        e_pcts = 100.0 * e_cnts / max(np.sum(e_cnts), 1.0)
        bars_esi = ax_cat.bar([f"ESI {c}" for c in e_lvls], e_pcts, width=0.56,
                              color=[COLOR_RED, COLOR_YELLOW, COLOR_SLATE, COLOR_GREEN, COLOR_MUTED_GRAY], alpha=0.84)
        for b, pct in zip(bars_esi, e_pcts):
            ax_cat.text(b.get_x() + b.get_width() / 2, pct + 1.2, f"{pct:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax_cat.set_ylim(0, max(float(np.max(e_pcts)) * 1.25, 25.0))
        ax_cat.set_ylabel("比例 (%)" if is_zh else "Proportion (%)", fontsize=8.8, fontweight="bold")
        tr_note = ""
        if tr_d is not None:
            tr_tot = tr_d[0]["all"] + tr_d[1]["all"]
            tr_pct = 100.0 * tr_d[1]["all"] / max(tr_tot, 1)
            tr_note = f" | Trauma {tr_pct:.1f}%"
        ax_cat.set_title(
            (f"ESI 檢傷 (v4.3 移除){tr_note}" if is_zh else f"ESI Triage (Dropped){tr_note}"),
            fontsize=9.8, fontweight="bold",
        )
        ax_cat.grid(axis="y", ls=":", alpha=0.45)
    elif tr_d is not None:
        t_lbls = ["非創傷" if is_zh else "Non-Trauma", "急性創傷" if is_zh else "Trauma"]
        t_vals = np.array([tr_d[0]["all"], tr_d[1]["all"]], dtype=float)
        t_pct = 100.0 * t_vals / max(np.sum(t_vals), 1.0)
        bars_t = ax_cat.bar(t_lbls, t_pct, width=0.5, color=[COLOR_SLATE, COLOR_RED], alpha=0.84)
        for b, pct, cnt in zip(bars_t, t_pct, t_vals):
            ax_cat.text(b.get_x() + b.get_width() / 2, pct + 1.5, f"{pct:.1f}%\n({int(cnt):,})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_cat.set_ylim(0, 112)
        ax_cat.set_title("創傷比例 (NTDS ICD)" if is_zh else "Trauma Ratio (NTDS ICD)", fontsize=10.3, fontweight="bold")
        ax_cat.grid(axis="y", ls=":", alpha=0.45)

    plt.tight_layout()
    return fig


def plot_mimic_tabular_continuous_grid(
    profile: dict,
    split_mode: str = "all",
    cur_patient_vals: dict = None,
    show_cur_patient: bool = True,
    lang: str = "zh",
):
    """繪製 11 項院前連續特徵（7 項首次生命徵象/血糖 + 4 項衍生生理指標）之多宮格分佈圖。"""
    is_zh = (lang == "zh")
    feat_keys = [k for k in profile["cont_order"] if k != "demographics_age" and k in profile["cont_profiles"]]
    n_f = len(feat_keys)
    n_cols = 4
    n_rows = max(1, math.ceil(n_f / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16.5, 3.35 * n_rows), facecolor="white")
    axes_flat = np.atleast_1d(axes).ravel()

    for idx_f, fk in enumerate(feat_keys):
        ax = axes_flat[idx_f]
        fp = profile["cont_profiles"][fk]
        edges = fp["edges"]
        if edges is None:
            ax.set_visible(False)
            continue

        centers = 0.5 * (edges[:-1] + edges[1:])
        dx = float(np.mean(np.diff(edges)))
        widths = np.diff(edges) * 0.92
        is_derived = fk.startswith("derived_")
        base_col = COLOR_GREEN if is_derived else COLOR_SLATE

        if split_mode == "tv_vs_test":
            d_tv = fp["hist_tv"] / max(float(np.sum(fp["hist_tv"])) * dx, 1e-8)
            d_te = fp["hist_te"] / max(float(np.sum(fp["hist_te"])) * dx, 1e-8)
            ax.bar(centers, d_tv, width=widths, color=base_col, alpha=0.48)
            ax.step(centers, d_te, where="mid", color=COLOR_RED, lw=1.75)
        elif split_mode == "acute_pos_vs_neg":
            d_neg = fp["hist_neg"] / max(float(np.sum(fp["hist_neg"])) * dx, 1e-8)
            d_pos = fp["hist_pos"] / max(float(np.sum(fp["hist_pos"])) * dx, 1e-8)
            ax.bar(centers, d_neg, width=widths, color=COLOR_GREEN, alpha=0.42)
            ax.step(centers, d_pos, where="mid", color=COLOR_RED, lw=1.9)
            ax.fill_between(centers, 0, d_pos, step="mid", color=COLOR_RED, alpha=0.14)
        else:
            ax.bar(centers, fp["hist_all"] / 1000.0, width=widths, color=base_col, alpha=0.78, edgecolor="white", lw=0.35)

        ax.axvline(fp["median"], color="#1D3557", ls="--", lw=1.25, alpha=0.9)

        meta = MDS_ED_FEATURE_META.get(fk, {})
        clin_lines = list(meta.get("clin_lines", []))
        if fk == "vitals_temperature_first":
            if fp["detected_unit"] == "°F":
                clin_lines = [(96.8, "96.8°F"), (100.4, "100.4°F")]
            else:
                clin_lines = [(36.0, "36°C"), (38.0, "38°C")]
        for c_val, c_txt in clin_lines:
            if edges[0] <= c_val <= edges[-1]:
                ax.axvline(c_val, color=COLOR_YELLOW, ls=":", lw=1.55)
                ylim_hi = ax.get_ylim()[1]
                ax.text(c_val, ylim_hi * 0.94, f" {c_txt}", fontsize=7.0, color="#8C5E1A", fontweight="bold", va="top")

        if show_cur_patient and cur_patient_vals is not None and fk in cur_patient_vals:
            pv = cur_patient_vals[fk]
            if np.isfinite(pv):
                pv_c = float(np.clip(pv, edges[0], edges[-1]))
                ax.axvline(pv_c, color=COLOR_RED, ls="-", lw=2.0, zorder=6)
                ylim_hi = ax.get_ylim()[1]
                ax.scatter([pv_c], [ylim_hi * 0.88], color=COLOR_RED, marker="v", s=40, zorder=7)

        f_lbl = _mpl_safe_text(get_feature_label(fk, lang=lang).split(" (")[0])
        unit_s = fp["detected_unit"] if fp["detected_unit"] else (meta.get("unit_zh", "") if is_zh else meta.get("unit_en", ""))
        ax.set_title(f"{f_lbl} ({unit_s})" if unit_s else f_lbl, fontsize=9.8, fontweight="bold", color="#1F2421", pad=5)

        if split_mode == "acute_pos_vs_neg" and np.isfinite(fp["pos_median"]) and np.isfinite(fp["neg_median"]):
            stat_txt = f"Pos Med: {fp['pos_median']:.1f}\nNeg Med: {fp['neg_median']:.1f}\nNaN: {fp['miss_all_pct']:.1f}%"
        else:
            stat_txt = f"Med: {fp['median']:.1f} (IQR {fp['iqr']:.1f})\nNaN: {fp['miss_all_pct']:.1f}%"

        ax.text(
            0.97, 0.95, stat_txt,
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color="#2B3033",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAF8", edgecolor="#CED4DA", alpha=0.90),
        )
        if idx_f % n_cols == 0:
            ax.set_ylabel(("樣本數 (千)" if is_zh else "Count (×1k)") if split_mode == "all" else ("密度" if is_zh else "Density"), fontsize=8.4, fontweight="bold")
        ax.tick_params(labelsize=7.8)
        ax.grid(axis="y", ls=":", alpha=0.4)

    for k_empty in range(n_f, len(axes_flat)):
        ax_e = axes_flat[k_empty]
        ax_e.axis("off")
        if k_empty == n_f:
            legend_items = [
                patches.Patch(facecolor=COLOR_SLATE, alpha=0.78, label="首次生命徵象 / 血糖 (原始)" if is_zh else "First Vitals / Glucose (Raw)"),
                patches.Patch(facecolor=COLOR_GREEN, alpha=0.78, label="v4.3 院前衍生指標 (4 項)" if is_zh else "v4.3 Derived Indices (4)"),
            ]
            if split_mode == "tv_vs_test":
                legend_items = [
                    patches.Patch(facecolor=COLOR_SLATE, alpha=0.48, label="開發集 TrainVal (80%)"),
                    plt.Line2D([0], [0], color=COLOR_RED, lw=1.8, label="獨立測試集 Hold-out Test (20%)"),
                ]
            elif split_mode == "acute_pos_vs_neg":
                legend_items = [
                    patches.Patch(facecolor=COLOR_GREEN, alpha=0.42, label="無 24h 急重症 (GT=0)" if is_zh else "No 24h Acute (GT=0)"),
                    plt.Line2D([0], [0], color=COLOR_RED, lw=2.0, label="發生 24h 急重症 (GT=1)" if is_zh else "24h Acute Event (GT=1)"),
                ]
            legend_items.extend([
                plt.Line2D([0], [0], color="#1D3557", ls="--", lw=1.3, label="全體中位數 (Median)" if is_zh else "Overall Median"),
                plt.Line2D([0], [0], color=COLOR_YELLOW, ls=":", lw=1.6, label="臨床警戒參考線" if is_zh else "Clinical Reference Line"),
            ])
            if show_cur_patient:
                legend_items.append(plt.Line2D([0], [0], color=COLOR_RED, lw=2.0, marker="v", markersize=5, label="當前選中病患數值" if is_zh else "Selected Patient Value"))
            ax_e.legend(handles=legend_items, loc="center", fontsize=8.8, frameon=True, facecolor="#FAFAF8", edgecolor="#CED4DA", title="圖例說明" if is_zh else "Legend", title_fontsize=9.5)

    mode_sub = {
        "all": "全體樣本直方圖（顯示 P0.5–P99.5 區間以防極端離群值壓縮視角）" if is_zh else "Full Cohort Histograms (P0.5–P99.5 visual range to prevent extreme-outlier compression)",
        "tv_vs_test": "TrainVal (80%) 與 Hold-out Test (20%) 密度疊圖 — 驗證分層切分零分佈偏移" if is_zh else "TrainVal (80%) vs. Hold-out Test (20%) Density Overlay — Verifying Zero Split Shift",
        "acute_pos_vs_neg": "24h 核心急重症陽性 (紅線) vs. 陰性 (綠底) 生理特徵分佈對比" if is_zh else "24h Core Acute Event Positive (Red) vs. Negative (Green) Physiological Shift",
    }.get(split_mode, "")

    fig.suptitle(
        (f"MIMIC-IV 院前連續型 Tabular 特徵分佈 (7 項原始首次生理/血糖 ＋ 4 項衍生指標，N = {profile['n_total']:,})"
         if is_zh else f"MIMIC-IV Pre-hospital Continuous Tabular Distributions (7 First Vitals/Glucose + 4 Derived, N = {profile['n_total']:,})"),
        fontsize=13.2, fontweight="bold", y=0.985, color="#111111",
    )
    fig.text(0.5, 0.942, mode_sub, ha="center", va="center", fontsize=9.0, color="#495057")
    plt.tight_layout(rect=[0, 0, 1, 0.925])
    return fig


def plot_mimic_missingness_overview(profile: dict, lang: str = "zh"):
    """繪製 MIMIC-IV Tabular 特徵缺失率 (TrainVal vs. Test) 橫條圖，標示全 6 項生命徵象同時缺漏之 MNAR 現象。"""
    is_zh = (lang == "zh")
    feat_keys = [k for k in profile["cont_order"] if k in profile["cont_profiles"]]
    items = [(k, profile["cont_profiles"][k]["miss_tv_pct"], profile["cont_profiles"][k]["miss_te_pct"]) for k in feat_keys]
    items.sort(key=lambda x: x[1], reverse=True)

    names = [_mpl_safe_text(get_feature_label(k, lang=lang).split(" (")[0]) for k, _, _ in items]
    m_tv = np.array([v1 for _, v1, _ in items], dtype=float)
    m_te = np.array([v2 for _, _, v2 in items], dtype=float)
    y = np.arange(len(items))

    fig, ax = plt.subplots(figsize=(13.5, 4.3), facecolor="white")
    h = 0.36
    ax.barh(y - h / 2, m_tv, height=h, color=COLOR_SLATE, alpha=0.84, label="TrainVal 缺失率 (%)" if is_zh else "TrainVal Missing (%)")
    ax.barh(y + h / 2, m_te, height=h, color=COLOR_YELLOW, alpha=0.88, label="Hold-out Test 缺失率 (%)" if is_zh else "Test Missing (%)")

    for i in range(len(items)):
        mx = max(m_tv[i], m_te[i])
        ax.text(mx + 0.6, y[i], f"{m_tv[i]:.1f}% / {m_te[i]:.1f}%", va="center", ha="left", fontsize=8.0, color="#2B3033")

    if np.isfinite(profile["all_6_miss_pct"]):
        ax.axvline(profile["all_6_miss_pct"], color=COLOR_RED, ls="--", lw=1.6,
                   label=(f"6 項生命徵象全數缺失 ({profile['all_6_miss_pct']:.1f}%，MNAR 核心群)"
                          if is_zh else f"All 6 Vitals Missing Simultaneously ({profile['all_6_miss_pct']:.1f}%, MNAR Cohort)"))

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(float(np.max(m_tv)) * 1.25, 35.0))
    ax.set_xlabel("缺失比例 Missing Rate (%)" if is_zh else "Missing Rate (%)", fontsize=9.5, fontweight="bold")
    ax.set_title(
        "MIMIC-IV 院前 Tabular 特徵缺失率分佈（TrainVal vs. Hold-out Test）"
        if is_zh else "MIMIC-IV Pre-hospital Tabular Missingness Profile (TrainVal vs. Hold-out Test)",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")
    ax.grid(axis="x", ls=":", alpha=0.5)
    plt.tight_layout()
    return fig



# ==========================================
# 6A-2. 與原論文 (MDS-ED, CBM 2025) 設計邊界與 ECG 處理流程對照（無跨基準 AUROC 評比）
# ==========================================
MDS_ED_ECG_METHOD_ROWS = [
    (
        "臨床場域與表格特徵邊界",
        "Clinical Scope & Tabular Inputs",
        "<strong>急診院內 90 分鐘基準</strong>：納入 <code>470</code> 維院內檢驗與生命徵象趨勢（含 45 種抽血如 Lactate/Troponin T、美制 ESI），並保留 <code>binary NaN mask</code> 缺失旗標（Appendix A 顯示移除會微降 AUROC）。",
        "<strong>In-ED 90-min benchmark</strong>: uses <code>470</code> in-ED features (45 lab trends incl. Lactate/Troponin T, vital trends, ESI) plus <code>binary NaN masks</code> (Appendix A shows omitting masks slightly lowers AUROC).",
        "<strong>救護車到院前精簡欄位</strong>：排除院內抽血趨勢與 ESI，僅留首次體徵／血糖＋4 項即時衍生指標＋創傷標記；主動關閉 <code>*_nan</code> 旗標、推論期 100% 盲蔽性別／種族。",
        "<strong>Pre-hospital ambulance scope</strong>: excludes lab trends and ESI; retains first vitals/glucose + 4 derived indices + trauma flag; disables <code>*_nan</code> flags and blinds gender/ethnicity at inference.",
        "因輸入資訊量與防捷徑哲學不同，兩者不適合直接以絕對 AUROC 評比，屬「院內上限基準 → 院前落地轉譯」關係。",
        "Different input bounds and anti-shortcut goals preclude apples-to-apples AUROC ranking; frames in-ED reference → EMS deployment.",
    ),
    (
        "輸入波形與導程物理驗算",
        "Raw Waveform & Lead Order",
        "採用 <code>MIMIC-IV-ECG</code> 單筆 10 秒 12 導程波形（正文未詳述取樣率與導程物理順序檢驗）。",
        "Uses single 10 s 12-lead waveforms from <code>MIMIC-IV-ECG</code> (sampling rate and lead-order physics verification not detailed in text).",
        "直接讀取未離線濾波之 <code>mimic_ecg.npy</code>（<code>12×5000</code>, <code>500 Hz</code>），強制對齊原生順序並以 <strong>Einthoven / Goldberger 物理公式</strong>驗算（<code>4=aVF, 5=aVL</code>）。",
        "Loads unfiltered <code>mimic_ecg.npy</code> (<code>12×5000</code>, <code>500 Hz</code>) aligned to native order with <strong>Einthoven/Goldberger verification</strong> (<code>4=aVF, 5=aVL</code>).",
        "避免外部院所匯出 XML/SCP-ECG 常見之 <code>aVL/aVF</code> 順序顛倒。",
        "Prevents common <code>aVL/aVF</code> lead-swap errors across hospital ECG exporters.",
    ),
    (
        "ECG 訊號表徵方式",
        "ECG Signal Representation",
        "設兩組獨立基線：<code>XGBoost</code> 吃 8 項機器量測間期／電軸特徵；<code>S4</code> 吃 10 秒 12 導程原始波形。",
        "Evaluates two separate baselines: <code>XGBoost</code> on 8 vendor interval/axis features vs. <code>S4</code> on raw 10 s 12-lead waveforms.",
        "不依賴廠牌機器量測表，直接從 12 導程波形學習表徵，並另建<strong>物理電壓側分支</strong>（<code>log std</code> 與 <code>log p2p</code>，共 24 維）。",
        "Avoids vendor interval parsers by learning from 12-lead waveforms directly, paired with a <strong>24-dim physical amplitude side-branch</strong> (<code>log std</code>, <code>log p2p</code>).",
        "免除跨廠牌間期演算法差異，保留 ST-T 細微形態與真實電壓幅度（波形貢獻以 Tab 5 打亂 ECG 負控制驗證）。",
        "Eliminates vendor parser dependency while preserving ST-T morphology and true amplitude (audited via Tab 5 shuffled-ECG controls).",
    ),
    (
        "前端濾波與基線漂移",
        "Frontend Filtering & Baseline",
        "正文未記載額外帶通／陷波濾波或基線剝離步驟（資料清理集中於表格異常值排除與補值）。",
        "No additional notch/high-pass filtering or baseline removal is described in the paper (cleaning focuses on tabular outliers & imputation).",
        "內建 <code>GPUZeroPhaseFilter</code>：鏡像填充 (<code>pad=300</code>)＋FFT 零相位 <code>60 Hz</code> 陷波 (<code>Q=30</code>) × 2 階 <code>0.5 Hz</code> 高通＋雙層滑動平均基線剝離 (<code>k=201, 101</code>)。",
        "Built-in <code>GPUZeroPhaseFilter</code>: reflect pad (<code>300</code>) + zero-phase FFT <code>60 Hz</code> notch (<code>Q=30</code>) × 2nd-order <code>0.5 Hz</code> HP + dual MA baseline removal (<code>k=201, 101</code>).",
        "維持零相位響應，移除呼吸漂移與 60 Hz 市電干擾同時不扭曲 ST 段。",
        "Removes drift and 60 Hz mains noise with zero phase distortion to preserve ST segments.",
    ),
    (
        "降噪機制與波形預訓練",
        "Denoising & Pretraining",
        "未導入去噪自編碼器或自監督波形預訓練；S4 編碼器採端對端隨機初始化訓練（20 epochs）。",
        "No denoising autoencoder or self-supervised waveform pretraining reported; S4 encoder trains end-to-end from scratch (20 epochs).",
        "前置凍結式自監督 <code>MorphologyPreservingDAE</code>（<code>QRS-Gated DAE v2</code>, <code>base_ch=32</code>）搭配 <code>SmoothGateSkip</code> (<code>thresh=1.20</code>)，同步輸出降噪波形與 <code>256</code> 維 bottleneck 特徵；具 SHA256 指紋核對。",
        "Frozen self-supervised <code>MorphologyPreservingDAE</code> (<code>QRS-Gated DAE v2</code>, <code>base_ch=32</code>) with <code>SmoothGateSkip</code> (<code>thresh=1.20</code>), outputting denoised ECG + <code>256</code>-ch latent; SHA256-verified.",
        "壓抑救護車肌電／震動假影並保護陡峭 QRS 尖峰與 ST-T 寬波。",
        "Suppresses EMS EMG/motion noise while protecting sharp QRS spikes and ST-T morphology.",
    ),
    (
        "幅值正規化方式",
        "Amplitude Normalization",
        "論文正文未明確說明原始 ECG 波形之逐導程正規化或截斷閾值。",
        "Per-lead waveform normalization or clipping thresholds are not explicitly specified in the manuscript.",
        "逐導程 Z-score：<code>(x − μ) / clamp(σ, min=1e-2)</code> 截斷於 <code>±12.0</code> 送入 DAE/編碼器；同時將真實 <code>raw_stds</code> 與 <code>p2p</code> 獨立送入 <code>ecg_amp_proj</code>。",
        "Per-lead z-score <code>(x − μ) / clamp(σ, min=1e-2)</code> clipped to <code>±12.0</code> before DAE/encoder, while routing true <code>raw_stds</code> &amp; <code>p2p</code> to <code>ecg_amp_proj</code>.",
        "穩定訓練梯度，又避免 Z-score 抹平心室肥大或低電壓的臨床振幅線索。",
        "Stabilizes gradients without erasing clinically meaningful LVH or low-voltage amplitude.",
    ),
    (
        "ECG 骨幹編碼器",
        "Signal Backbone Encoder",
        "<strong>4 層 S4 結構化狀態空間模型</strong>（<code>d_model=512</code>, <code>state_size=8</code>，Table D.11）；波形表徵為單層輸出向量。",
        "<strong>4-layer S4</strong> state-space model (<code>d_model=512</code>, <code>state_size=8</code>, Table D.11) producing a single waveform representation.",
        "<code>ResSEBlock1D</code> (<code>12→64→128→128</code>, <code>k=15/9/7</code>, <code>s=2</code>)＋<code>dae_latent_proj</code> 殘差融合＋<code>MultiScaleDilatedContext1D</code> (<code>d=1,2,4</code>)＋2 層 <code>Transformer</code> (<code>d=128, h=4</code>)＋<code>RobustQuantileAttnPool1D</code>。",
        "<code>ResSEBlock1D</code> (<code>12→64→128→128</code>, <code>k=15/9/7</code>, <code>s=2</code>) + <code>dae_latent_proj</code> + <code>MultiScaleDilatedContext1D</code> (<code>d=1,2,4</code>) + 2L <code>Transformer</code> (<code>d=128, h=4</code>) + <code>RobustQuantileAttnPool1D</code>.",
        "結合局部波形卷積、長程節律注意力與極值抗噪池化（減緩單拍雜訊主導）。",
        "Combines local morphology CNNs, rhythm attention, and trimmed-quantile pooling for artifact robustness.",
    ),
    (
        "多模態融合與缺值退化",
        "Fusion & Missing-Modality Handling",
        "<strong>晚期串接 (Concatenation)</strong>：S4 波形向量與 3 層 MLP 直接拼接輸出（論文 2.3 節將進階融合列為未來工作）。",
        "<strong>Late concatenation</strong> of S4 ECG embedding and 3-layer MLP tabular embedding (Sec. 2.3 defers advanced fusion to future work).",
        "<strong>Cross-Attention</strong>（純 ECG 時退回自查詢）＋<strong>Bounded Residual FiLM</strong> (<code>0.35·tanh</code>)＋<code>clin_skip_gate</code>＋3 組分群任務頭（急性 6 / ICU 2 / 死亡 7）。",
        "<strong>Cross-Attention</strong> (self-query in pure-ECG mode) + <strong>Bounded Residual FiLM</strong> (<code>0.35·tanh</code>) + <code>clin_skip_gate</code> + 3 grouped heads (6 / 2 / 7).",
        "缺體徵時可優雅退化至純 ECG 推論，並讓血壓／年齡動態調變 ECG 關注區。",
        "Degrades gracefully in pure-ECG mode and lets vitals/age dynamically modulate ECG focus.",
    ),
    (
        "訓練、校準與決策閾值",
        "Split, Calibration & Triage",
        "20 折層化切分（<code>18:1:1</code>）、<code>AdamW</code> (<code>lr=1e-3, wd=1e-3</code>)、<code>bs=64</code>、20 epochs、BCE loss；主要回報排序指標 Macro AUROC（未詳述校準或單調性）。",
        "20 stratified folds (<code>18:1:1</code>), <code>AdamW</code> (<code>lr=1e-3, wd=1e-3</code>), <code>bs=64</code>, 20 epochs, BCE loss; reports ranking Macro AUROC (no calibration/monotonicity reported).",
        "<strong>5-Fold 集成</strong>＋獨立測試集；採<strong>機率空間集成</strong>（各折先 Logit <code>T/b</code> 校準再平均）＋臨床單調性約束＋DCA / NNA 與 OOF 百分位檢傷＋缺生命徵象專屬 OOF 截距校正。",
        "<strong>5-Fold ensemble</strong> + hold-out test; <strong>probability-space ensembling</strong> (per-fold Logit <code>T/b</code> calibration before averaging) + monotonicity + DCA/NNA &amp; OOF percentile triage + no-vitals OOF intercept recalibration.",
        "消除尾端低估與死亡率時間倒掛，將排序分數轉化為可校準的臨床警報決策。",
        "Mitigates tail underestimation and timeline inversions while turning scores into calibrated DCA alerts.",
    ),
    (
        "捷徑學習檢驗與可解釋性",
        "Shortcut Auditing & XAI",
        "未檢驗捷徑學習（MNAR 缺失編碼、電極假影、高齡 DNR 偏誤）；正文 4.4 節將 XAI、穩健性與因果歸因列為<strong>未來工作</strong>。",
        "Does not audit shortcut learning (MNAR missingness, electrode artifacts, elderly DNR bias); Sec. 4.4 leaves XAI, robustness, and causality as <strong>future work</strong>.",
        "系統性驗證：Goldberger 單極貼片晃動模擬、5-Fold 雙層 TCAV（<code>Limb_Artifact</code> 與 <code>SI ⊥ HR</code>）、Tab 5 模態缺值／隱性 MNAR 壓力測試，及 Tab 2 <strong>3×4 標準 12 導程紅格圖＋三層因果遮蔽定位</strong>。",
        "Comprehensive audits: Goldberger electrode artifact simulation, 5-Fold dual-layer TCAV (<code>Limb_Artifact</code> &amp; <code>SI ⊥ HR</code>), Tab 5 modality/MNAR stress testing, and Tab 2 <strong>3×4 red-grid ECG + 3-layer causal localization</strong>.",
        "確保模型學到的是真實生理訊號而非醫院流程或雜訊捷徑，並提供醫師可核實的讀片證據。",
        "Verifies reliance on true physiological cues over EHR/noise shortcuts and provides clinician-verifiable localization.",
    ),
]


def plot_ecg_pipeline_and_paper_comparison(df_summary: pd.DataFrame = None, lang: str = "zh"):
    """
    繪製「MDS-ED 原論文 (CBM 2025) vs. 本系統 v4.3 院前版」雙軌處理流程與設計邊界對照圖。
    僅呈現管線與設計邊界差異，不並列不同特徵空間之絕對 AUROC 以免造成跨基準誤讀。
    """
    is_zh = (lang == "zh")
    fig, ax_flow = plt.subplots(figsize=(16.6, 5.45), facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.815, bottom=0.115)

    ax_flow.set_xlim(0, 100)
    ax_flow.set_ylim(0, 26.8)
    ax_flow.axis("off")

    def _draw_step(ax, x, y, w, h, title, sub, fc, ec, title_col="#1F2421", sub_col="#495057", fs_t=8.6, fs_s=7.2):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=title_col, zorder=3)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=fs_s, color=sub_col, linespacing=1.24, zorder=3)

    def _draw_arrow(ax, x0, y0, x1, y1, color="#6C757D", lw=1.5):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.36,head_length=0.52", color=color, lw=lw),
            zorder=1,
        )

    # Row 1: Original Paper (MDS-ED — In-ED 90-min Benchmark)
    row1_y, bh = 16.0, 6.8
    ax_flow.text(
        0.5, row1_y + bh + 1.35,
        "① 原論文院內基準流程｜MDS-ED (Alcaraz et al., CBM 2025) — 急診 90 分鐘內 470 維特徵＋12 導程 ECG"
        if is_zh else
        "① Original In-ED Benchmark Pipeline | MDS-ED (Alcaraz et al., CBM 2025) — 470 In-ED Features + 12-Lead ECG",
        fontsize=10.5, fontweight="bold", color="#495057", va="bottom", ha="left",
    )

    paper_boxes = [
        (0.5,  14.2, "MIMIC-IV-ECG\n10s 12 導程" if is_zh else "MIMIC-IV-ECG\n10s 12-Lead",
         "未詳述導程物理驗算" if is_zh else "Lead order not specified", "#F1F3F5", "#ADB5BD"),
        (17.5, 14.2, "前端濾波／降噪" if is_zh else "Filtering / Denoise",
         "正文未記載額外濾波\n或自監督預訓練" if is_zh else "No extra filter or\npretraining reported", "#F8F9FA", "#CED4DA"),
        (34.5, 15.2, "4-Layer S4\n(或 8 維 ECG 特徵)" if is_zh else "4-Layer S4\n(or 8 ECG Feat.)",
         "d=512, state=8\n端對端訓練 (20 ep)" if is_zh else "d=512, state=8\nFrom scratch (20 ep)", "#EBF1F6", COLOR_SLATE),
        (52.5, 17.5, "晚期串接 (Concat)" if is_zh else "Late Concatenation",
         "＋3 層 MLP (470 維院內\n趨勢 / ESI / NaN mask)" if is_zh else "+ 3L MLP (470 in-ED\ntrends / ESI / NaN mask)", "#EBF1F6", COLOR_SLATE),
        (72.8, 12.8, "BCE Loss\n15 項任務輸出" if is_zh else "BCE Loss\n15-Task Output",
         "20 折 (18:1:1)\n未詳述校準／單調性" if is_zh else "20 folds (18:1:1)\nNo cal. reported", "#F1F3F5", "#868E96"),
        (88.2, 11.3, "未涵蓋／Future Work" if is_zh else "Deferred Scope",
         "捷徑審計 / 進階融合\nXAI 與因果歸因" if is_zh else "Shortcut audits / XAI\nadv. fusion deferred", "#F8F9FA", "#ADB5BD"),
    ]
    for idx_b, (bx, bw, bt, bs, fc, ec) in enumerate(paper_boxes):
        _draw_step(ax_flow, bx, row1_y, bw, bh, bt, bs, fc, ec, fs_t=8.3, fs_s=7.0)
        if idx_b < len(paper_boxes) - 1:
            nx = paper_boxes[idx_b + 1][0]
            _draw_arrow(ax_flow, bx + bw + 0.35, row1_y + bh / 2, nx - 0.35, row1_y + bh / 2, color="#868E96")

    # Divider line between pipelines
    ax_flow.axhline(13.0, color="#DEE2E6", ls="--", lw=1.1, xmin=0.0, xmax=1.0)

    # Row 2: v4.3 Pre-hospital Framework
    row2_y = 2.0
    ax_flow.text(
        0.5, row2_y + bh + 1.35,
        "② 本系統院前落地流程｜v4.3 院前架構 — 13 項檢傷特徵（無 ESI / 抽血趨勢 / *_nan 旗標；盲蔽性別種族）"
        if is_zh else
        "② Proposed Pre-Hospital Pipeline | v4.3 Framework — 13 Triage Features (No ESI / Labs / *_nan Flags; Blinded Demographics)",
        fontsize=10.5, fontweight="bold", color="#2B4C3F", va="bottom", ha="left",
    )

    v43_boxes = [
        (0.5,  14.2, "原始 12 導程 ECG\n12×5000 (500 Hz)" if is_zh else "Raw 12-Lead ECG\n12×5000 (500 Hz)",
         "Einthoven/Goldberger\n物理驗算 (4=aVF, 5=aVL)" if is_zh else "Einthoven/Goldberger\nverified (4=aVF, 5=aVL)", "#F2F7F4", COLOR_GREEN),
        (17.5, 14.2, "零相位前端濾波" if is_zh else "Zero-Phase Filter",
         "60Hz 陷波＋0.5Hz HP\n＋雙 MA 基線剝離" if is_zh else "60Hz notch + 0.5Hz HP\n+ dual MA baseline", "#F2F7F4", COLOR_GREEN),
        (34.5, 15.2, "QRS-Gated DAE v2\n＋電壓側分支" if is_zh else "QRS-Gated DAE v2\n+ Amp Side-Branch",
         "凍結降噪 + 256 維潛層\nz-score (±12) + log σ/P2P" if is_zh else "Frozen denoise + 256d\nz-score (±12) + log σ/P2P", "#FBF7EE", COLOR_YELLOW),
        (52.5, 17.5, "ResNet-SE + Dilated\n+ 2L-Transformer" if is_zh else "ResNet-SE + Dilated\n+ 2L-Transformer",
         "k=15/9/7, d=1,2,4\nQuantile-Attn Pool" if is_zh else "k=15/9/7, d=1,2,4\nQuantile-Attn Pool", "#EBF1F6", COLOR_SLATE),
        (72.8, 12.8, "Cross-Attn +\nBounded FiLM" if is_zh else "Cross-Attn +\nBounded FiLM",
         "0.35·tanh 調變\n3 分群頭 (6/2/7)" if is_zh else "0.35·tanh modulation\n3 grouped heads (6/2/7)", "#EBF1F6", COLOR_SLATE),
        (88.2, 11.3, "校準＋審計＋XAI" if is_zh else "Cal. + Audits + XAI",
         "5F 機率 / DCA / OOF\n壓力測試 + TCAV + GCX" if is_zh else "5F Prob / DCA / OOF\nStress + TCAV + GCX", "#FAF2F0", COLOR_RED),
    ]
    for idx_b, (bx, bw, bt, bs, fc, ec) in enumerate(v43_boxes):
        _draw_step(ax_flow, bx, row2_y, bw, bh, bt, bs, fc, ec, fs_t=8.1, fs_s=6.8)
        if idx_b < len(v43_boxes) - 1:
            nx = v43_boxes[idx_b + 1][0]
            _draw_arrow(ax_flow, bx + bw + 0.35, row2_y + bh / 2, nx - 0.35, row2_y + bh / 2, color=COLOR_GREEN)

    if is_zh:
        fig.suptitle(
            "MDS-ED 原論文 (2025) vs. v4.3 院前架構 — 設計邊界與 ECG 處理管線對照",
            fontsize=13.8, fontweight="bold", y=0.955, color="#111111",
        )
        fig.text(
            0.5, 0.885,
            "沿用相同 MIMIC-IV 15 項臨床惡化終點，但將研究問題由「院內 470 維特徵基準」轉譯至「救護車院前降噪、防捷徑審計與 TCAV/GCX 可解釋性」",
            ha="center", va="center", fontsize=9.0, color="#495057",
        )
        foot_txt = (
            "註：兩系統在特徵可用邊界（470 維院內抽血趨勢＋ESI＋NaN 旗標 vs. 13 項院前檢傷特徵）與捷徑防範策略上完全不同，故不直接並列比較絕對 AUROC；"
            "同基準 v4.3 審計詳見論文 Figs. 2–6 與 Tables 3–4。"
        )
    else:
        fig.suptitle(
            "Original MDS-ED Paper (2025) vs. v4.3 Pre-Hospital Framework — Design Boundaries & ECG Pipeline",
            fontsize=13.8, fontweight="bold", y=0.955, color="#111111",
        )
        fig.text(
            0.5, 0.885,
            "Shares the same MIMIC-IV 15 deterioration endpoints while shifting scope from an in-ED 470-feature benchmark to pre-hospital denoising, anti-shortcut auditing, and TCAV/GCX explainability",
            ha="center", va="center", fontsize=8.8, color="#495057",
        )
        foot_txt = (
            "Note: Because feature scope (470 in-ED lab/vital trends + ESI + NaN masks vs. 13 pre-hospital triage features) and anti-shortcut constraints differ fundamentally, "
            "absolute AUROCs are intentionally not pitted side-by-side. See Figs. 2–6 and Tables 3–4 for same-benchmark v4.3 audits."
        )
    fig.text(0.5, 0.030, foot_txt, fontsize=7.8, color="#5C636A", va="bottom", ha="center", style="italic")
    return fig

def render_dataset_overview_tab_v43(
    profile: dict,
    df_summary: pd.DataFrame,
    schema: dict,
    cfg: dict,
    cur_patient_vals: dict = None,
    cur_patient_age: float = np.nan,
    selected_test_row: int = 0,
):
    """Tab 3: 參考 MDS-ED 論文 (Alcaraz et al., CBM 2025) 呈現 15 項 Label 詳述與 MIMIC-IV Tabular Data 分佈視覺化。"""
    is_ui_zh = (get_lang() == "zh")
    st.subheader(tr(
        "📊 資料集標籤詳述與 MIMIC-IV Tabular Data 分佈總覽 (MDS-ED 基準)",
        "📊 Dataset Label Specifications & MIMIC-IV Tabular Distributions (MDS-ED Benchmark)",
    ))
    st.caption(tr(
        "對齊基準論文 Alcaraz, Bouma & Strodthoff (*Computers in Biology and Medicine*, 2025, 192:110196) 詳述 15 項臨床惡化標籤定義、來源資料表與遮蔽規則，"
        "並直接針對本系統載入之 MIMIC-IV 開發集與獨立測試集呈現人口學、生命徵象、衍生指標、缺失型態分佈，以及與原論文之 ECG 處理方法對比。",
        "Grounded in Alcaraz, Bouma & Strodthoff (*Computers in Biology and Medicine*, 2025, 192:110196), detailing all 15 clinical deterioration label definitions, source tables, and masking rules, "
        "alongside empirical distributions of MIMIC-IV demographics, vital signs, derived indices, missingness patterns, and an ECG processing comparison against the original paper.",
    ))

    if profile is None:
        st.warning(tr("⚠️ 尚未建立資料集統計摘要，請點擊側邊欄「🔄 重載最新權重」。", "⚠️ Dataset profile not built yet. Please click '🔄 Reload Weights' in the sidebar."))
        return

    pt_str = (
        f"{profile['n_unique_patients']:,}" if profile["n_unique_patients"] is not None
        else f"{MDS_ED_PAPER_SUMMARY['paper_patients']:,}*"
    )
    vis_str = (
        f"{profile['n_unique_visits']:,}" if profile["n_unique_visits"] is not None
        else f"{MDS_ED_PAPER_SUMMARY['paper_visits']:,}*"
    )
    mnar_ratio = (
        profile["t06_rate_miss6"] / max(profile["t06_rate_has_vitals"], 1e-6)
        if (np.isfinite(profile["t06_rate_miss6"]) and np.isfinite(profile["t06_rate_has_vitals"]))
        else np.nan
    )
    c1_t = tr("MIMIC-IV 總樣本規模", "MIMIC-IV Cohort Size")
    c1_v = f"N = {profile['n_total']:,}"
    c1_s = (
        f"TrainVal {profile['n_tv']:,} (80%) ｜ Test {profile['n_te']:,} (20%)<br>病患 {pt_str} 人 ｜ 就診 {vis_str} 次"
        if is_ui_zh else
        f"TrainVal {profile['n_tv']:,} (80%) | Test {profile['n_te']:,} (20%)<br>{pt_str} patients | {vis_str} visits"
    )
    c2_t = tr("特徵採集窗與 v4.3 院前精簡", "Collection Window & v4.3 Scope")
    c2_v = tr("到院 90 分鐘內", "First 90 min ED")
    c2_s = (
        "10s 12導程 ECG (500 Hz) ＋ 首次體徵/血糖<br>精簡自論文 470 維院內趨勢 → 11 連續＋創傷"
        if is_ui_zh else
        "10s 12-lead ECG (500 Hz) + first vitals/glucose<br>Distilled from 470 ED trends → 11 cont + trauma"
    )
    c3_t = tr("24h 核心急重症複合盛行率", "24h Core Acute Composite Prev.")
    c3_v = f"{profile['comp_prev_all_pct']:.2f}%"
    c3_s = (
        f"合計 {profile['comp_pos_all']:,} 筆 (整合 8 項核心急重症)<br>15 項單任務盛行率跨度 0.08% – 14.6%"
        if is_ui_zh else
        f"{profile['comp_pos_all']:,} positive cases (8 acute tasks)<br>15 single tasks span 0.08% – 14.6%"
    )
    c4_t = tr("全 6 項生命徵象同時缺失 (MNAR)", "All-6 Vitals Missing (MNAR)")
    c4_v = f"{profile['all_6_miss_pct']:.1f}%" if np.isfinite(profile["all_6_miss_pct"]) else "N/A"
    c4_s = (
        (f"共 {profile['all_6_miss_n']:,} 筆全缺檢傷體徵<br>T06 驟停率高 {mnar_ratio:.1f} 倍 ({profile['t06_rate_miss6']:.2f}% vs {profile['t06_rate_has_vitals']:.2f}%)"
         if np.isfinite(mnar_ratio) else f"共 {profile['all_6_miss_n']:,} 筆全缺檢傷體徵")
        if is_ui_zh else
        (f"{profile['all_6_miss_n']:,} visits missing all 6 vitals<br>T06 arrest {mnar_ratio:.1f}× higher ({profile['t06_rate_miss6']:.2f}% vs {profile['t06_rate_has_vitals']:.2f}%)"
         if np.isfinite(mnar_ratio) else f"{profile['all_6_miss_n']:,} visits missing all 6 vitals")
    )

    cards_html = (
        '<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:12px; margin:6px 0 16px 0;">'
        '<div style="border:1px solid rgba(49,51,63,0.16); background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c1_t}</div>'
        f'<div style="font-size:1.46rem; font-weight:800; color:#1F2421; line-height:1.25;">{c1_v}</div>'
        f'<div style="font-size:0.79rem; color:#5C636A; margin-top:6px; line-height:1.45;">{c1_s}</div>'
        '</div>'
        '<div style="border:1px solid rgba(49,51,63,0.16); background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c2_t}</div>'
        f'<div style="font-size:1.46rem; font-weight:800; color:#1F2421; line-height:1.25;">{c2_v}</div>'
        f'<div style="font-size:0.79rem; color:#5C636A; margin-top:6px; line-height:1.45;">{c2_s}</div>'
        '</div>'
        '<div style="border:1px solid rgba(49,51,63,0.16); background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c3_t}</div>'
        f'<div style="font-size:1.46rem; font-weight:800; color:#1F2421; line-height:1.25;">{c3_v}</div>'
        f'<div style="font-size:0.79rem; color:#5C636A; margin-top:6px; line-height:1.45;">{c3_s}</div>'
        '</div>'
        '<div style="border:1px solid rgba(49,51,63,0.16); background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c4_t}</div>'
        f'<div style="font-size:1.46rem; font-weight:800; color:#1F2421; line-height:1.25;">{c4_v}</div>'
        f'<div style="font-size:0.79rem; color:#5C636A; margin-top:6px; line-height:1.45;">{c4_s}</div>'
        '</div>'
        '</div>'
    )
    if hasattr(st, "html"):
        st.html(cards_html)
    else:
        st.markdown(cards_html, unsafe_allow_html=True)

    data_fig_lang = get_lang()
    col_d1, col_d2 = st.columns([1.35, 1.65])
    with col_d1:
        dist_mode = _synced_selectbox(
            tr("Tabular 分佈檢視模式", "Tabular Distribution View"),
            options=["all", "tv_vs_test", "acute_pos_vs_neg"],
            state_key="v43_data_dist_mode",
            format_func=lambda k: (
                tr("📊 全體樣本分佈", "📊 Full Cohort") if k == "all"
                else (tr("⚖️ TrainVal vs. Test 對照", "⚖️ TrainVal vs. Test") if k == "tv_vs_test"
                      else tr("🔥 24h 急重症陽性 vs. 陰性", "🔥 24h Acute Pos vs. Neg"))
            ),
            default="all",
        )
    with col_d2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        show_cur_pt = st.checkbox(
            tr(f"📍 在分佈圖中標記當前病患位置 (Test #{selected_test_row})", f"📍 Overlay Current Patient Value (Test #{selected_test_row})"),
            value=True,
            key="v43_data_show_cur_pt",
        )

    st.markdown(tr(
        "#### 🏷️ 1. 15 項臨床惡化標籤詳述（對照 MDS-ED 論文 Table C.7 & Table 4）",
        "#### 🏷️ 1. Detailed Specifications of the 15 Deterioration Labels (MDS-ED Table C.7 & Table 4)",
    ))

    fig_lbl = plot_label_prevalence_and_masking(profile, df_summary=df_summary, lang=data_fig_lang)
    st.pyplot(fig_lbl)
    buf_lbl = io.BytesIO()
    fig_lbl.savefig(buf_lbl, format="png", dpi=300, facecolor="white")
    buf_lbl.seek(0)
    st.download_button(
        label=tr("⬇️ 下載 300 DPI 標籤盛行率與遮蔽圖 (PNG)", "⬇️ Download 300 DPI Label Prevalence Chart (PNG)"),
        data=buf_lbl,
        file_name=f"mimic_v4_3_label_prevalence_{data_fig_lang}.png",
        mime="image/png",
        key="dl_data_fig_lbl",
    )
    plt.close(fig_lbl)

    v43_auc_map = {}
    if df_summary is not None and "task_id" in df_summary.columns and "test_roc_auc" in df_summary.columns:
        v43_auc_map = dict(zip(df_summary["task_id"], df_summary["test_roc_auc"]))

    td_s = "padding:8px 10px; border-top:1px solid rgba(49,51,63,0.13); vertical-align:top; word-break:break-word; overflow-wrap:anywhere;"
    th_s = "padding:9px 10px; font-weight:700; color:#495057; text-align:left;"
    lbl_rows_html = []
    for i, spec in enumerate(MDS_ED_LABEL_SPECS):
        lstat = profile["label_stats"][i]
        tid = spec["task_id"]
        t_disp = get_task_name(tid, lang=get_lang())
        grp_disp = spec["group_zh"] if is_ui_zh else spec["group_en"]
        win_disp = spec["window_zh"] if is_ui_zh else spec["window_en"]
        crit_disp = spec["criteria_zh"] if is_ui_zh else spec["criteria_en"]
        prec_disp = spec["time_precision_zh"] if is_ui_zh else spec["time_precision_en"]
        v43_auc = v43_auc_map.get(tid, np.nan)
        v43_auc_s = f"<strong>{v43_auc:.4f}</strong>" if np.isfinite(v43_auc) else "-"
        prev_s = f"{lstat['prev_all_pct']:.2f}%<br><span style='color:#6C757D; font-size:0.78rem;'>(n={lstat['pos_all']:,}｜NaN {lstat['mask_all_pct']:.1f}%)</span>"
        badge_col = COLOR_RED if spec["group_key"] == "ACUTE" else (COLOR_YELLOW if spec["group_key"] == "ICU" else COLOR_SLATE)
        row_bg = "rgba(49,51,63,0.025)" if i % 2 == 1 else "transparent"
        lbl_rows_html.append(
            f'<tr style="background-color:{row_bg};">'
            f'<td style="{td_s} font-weight:700; border-left:4px solid {badge_col};">{t_disp}</td>'
            f'<td style="{td_s}"><strong>{grp_disp}</strong><br><span style="color:#5C636A; font-size:0.80rem;">{win_disp}</span></td>'
            f'<td style="{td_s} font-size:0.85rem;">{crit_disp}</td>'
            f'<td style="{td_s} font-size:0.82rem; color:#495057;"><code>{spec["source_table"]}</code><br>{prec_disp}</td>'
            f'<td style="{td_s} text-align:right; font-size:0.84rem;">{prev_s}</td>'
            f'<td style="{td_s} text-align:right; font-size:0.86rem;">{v43_auc_s}</td>'
            '</tr>'
        )

    lbl_table_html = (
        '<div style="width:100%; overflow-x:auto; border:1px solid rgba(49,51,63,0.16); border-radius:10px; margin:8px 0 12px 0;">'
        '<table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:0.87rem; line-height:1.48; white-space:normal;">'
        '<colgroup><col style="width:18%;"><col style="width:14%;"><col style="width:29%;"><col style="width:18%;"><col style="width:12%;"><col style="width:9%;"></colgroup>'
        '<thead><tr style="background-color:rgba(49,51,63,0.05);">'
        f'<th style="{th_s}">{tr("任務與指標名稱", "Task & Endpoint")}</th>'
        f'<th style="{th_s}">{tr("分類與時間窗", "Category & Window")}</th>'
        f'<th style="{th_s}">{tr("論文定義標準與 ICD / 藥物代碼 (Table C.7)", "Label Definition & ICD / Drug Codes (Table C.7)")}</th>'
        f'<th style="{th_s}">{tr("MIMIC 資料來源與時間精度", "MIMIC Source & Timing")}</th>'
        f'<th style="{th_s} text-align:right;">{tr("實測盛行率", "Cohort Prev.")}</th>'
        f'<th style="{th_s} text-align:right;">{tr("v4.3 院前 AUC", "v4.3 Test AUC")}</th>'
        '</tr></thead>'
        f'<tbody>{"".join(lbl_rows_html)}</tbody>'
        '</table></div>'
    )
    if hasattr(st, "html"):
        st.html(lbl_table_html)
    else:
        st.markdown(lbl_table_html, unsafe_allow_html=True)

    st.caption(tr(
        "註：v4.3 沿用 MDS-ED 15 項臨床惡化終點定義，但刻意限制輸入為**救護車到院前可取得之 13 項精簡特徵（No-ESI、無院內 45 項抽血趨勢、盲蔽性別種族、關閉缺失旗標）＋ 12 導程 ECG**以確保院前可落地性。",
        "Note: v4.3 adopts the 15 MDS-ED deterioration endpoint definitions while restricting inputs to **13 pre-hospital available triage features (No-ESI, no 45 in-ED lab trends, blinded gender/ethnicity, no NaN flags) + 12-lead ECG** for ambulance deployability.",
    ))

    with st.expander(tr(
        "📖 論文標註方法學與資料建構細節（Appendix C & D：1.5h 遮蔽機制、日期近似與 v4.3 差異）",
        "📖 Paper Labeling Methodology & Cohort Construction Details (Appendix C & D)",
    ), expanded=False):
        st.markdown(tr(
            """
            1. **收案標準與資料整合（Fig. 2）**：整合 `MIMIC-IV`、`MIMIC-IV-ED`、`MIMIC-IV-ECG` 與 `MIMIC-IV-ECG-ICD` 四大來源，篩選 **≥ 18 歲成人急診病患**且於**到院 90 分鐘（1.5 小時）內完成 10 秒 12 導程 ECG**，共收錄 **129,057 筆樣本**（71,098 位病患、121,195 次就診）。
            2. **專家共識失代償定義**：15 項惡化標籤建基於生理失代償專家共識（Mitchell et al., *Crit. Care Explor.* 2022），涵蓋 6 項 24h 急性器官支持／惡化、2 項 ICU 收治與 7 項短中長期死亡率。
            3. **單任務遮蔽機制（Per-Task Masking Token / `NaN`，Appendix C & D）**：涵蓋兩種情境——① 單一事件於到院 1.5 小時收案窗內即已發生（例如 `T07/T09` 窗內已入 ICU 或死亡）；② **目標事件無法明確判定**（例如 `T01 嚴重低血氧` 須查核 1.5h–24h 之急診後續 SpO₂ 紀錄，故 1.5 小時內**輕症快速離院、無後續血氧紀錄**者亦會標為 `NaN`，使 `T01` 遮蔽率達 31.9%）。論文僅排除該任務並保留其餘有效標籤；本系統 24h 複合真值亦配合僅在無陽性但 `T07 / T09 = NaN` 時標為 `NaN`，完整保留 `T01 = NaN` 之輕症陰性母體。
            4. **時間精度與出院追蹤限制**：`機械通氣 (T05)`、`ECMO (T02)` 與 `院內心搏停止 (T06)` 來自帳務診斷／處置碼表，缺乏精確時分戳記，故論文採「就診當日或隔日」近似；死亡日期則經外部追蹤驗證至最後出院後 **1 年（365 天）**。
            5. **v4.3 院前模型相較原論文之關鍵臨床調整**：
               * **移除院內抽血趨勢與美制 ESI**：排除 45 項需院內送檢之抽血指標趨勢與美國 5 級 ESI，改加入 4 項院前即時可算之生理衍生指標（`Shock Index`、`Pulse Pressure`、`MAP`、`SpO₂/RR`）與 `NTDS ICD 創傷標記`。
               * **去缺失捷徑（`NanFlags = 0`）與受保護屬性盲蔽**：論文 Appendix A 指出移除 `*_nan` 缺失旗標會使 AUROC 略降約 0.013，但本系統為避免模型依賴「檢傷漏填＝危重」之醫院流程捷徑（MNAR），主動關閉缺失旗標並於推論期 100% 盲蔽性別與種族，另於 Tab 5 提供院前缺生命徵象專屬 OOF 截距校正。
            """,
            """
            1. **Inclusion & Multi-Source Linkage (Fig. 2)**: Links `MIMIC-IV`, `MIMIC-IV-ED`, `MIMIC-IV-ECG`, and `MIMIC-IV-ECG-ICD` for adult ED visits (**Age ≥ 18**) with a 10-second 12-lead ECG recorded within **90 minutes (1.5 h)** of ED arrival (**129,057 samples**, 71,098 patients, 121,195 visits).
            2. **Expert Consensus Decompensation Targets**: All 15 labels follow physiological decompensation consensus (Mitchell et al., *Crit. Care Explor.* 2022): 6 acute 24h events, 2 ICU admission targets, and 7 mortality horizons.
            3. **Per-Task Masking Token (`NaN`, Appendix C & D)**: Covers two cases—(a) events occurring *before* the 1.5 h feature window ends (e.g., early ICU/death in `T07/T09`), and (b) **indeterminate outcomes** (notably `T01 severe hypoxemia`, where low-acuity patients discharged within 1.5 h lack follow-up ED SpO₂ records in `vitalsign.csv`, accounting for 31.9% `NaN`). Only that task is masked during training/evaluation; v4.3's 24h composite label likewise marks non-positive cases as `NaN` only when `T07`/`T09` are masked, preserving low-acuity `T01=NaN` negatives.
            4. **Timestamp Precision & Follow-up**: `MV (T05)`, `ECMO (T02)`, and `IHCA (T06)` lack exact hour/minute timestamps in ICD tables and are approximated as same-day or next-day; mortality dates are validated up to **1 year post-discharge**.
            5. **v4.3 Pre-hospital Adaptations vs. Full MDS-ED**:
               * **Pre-hospital Feature Subset**: Drops 45 in-ED lab trends and US-specific ESI; adds 4 ambulance-computable derived indices (`Shock Index`, `Pulse Pressure`, `MAP`, `SpO₂/RR`) and an NTDS-based `Trauma` indicator.
               * **Anti-Shortcut & Fairness Design**: While paper Appendix A shows omitting binary `*_nan` masks slightly lowers AUROC (~0.013), v4.3 disables `*_nan` flags to curb EHR process shortcuts (MNAR), strictly blinds gender/ethnicity at inference, and pairs this with OOF no-vitals recalibration (Tab 5).
            """,
        ))

    st.divider()

    st.markdown(tr(
        "#### 👥 2. MIMIC-IV 人口學與類別特徵分佈（對照論文 Table C.8）",
        "#### 👥 2. MIMIC-IV Demographics & Categorical Feature Distributions (Table C.8)",
    ))
    fig_demo = plot_mimic_demographics_and_categorical(
        profile, split_mode=dist_mode,
        cur_patient_age=cur_patient_age if show_cur_pt else np.nan,
        lang=data_fig_lang,
    )
    st.pyplot(fig_demo)
    buf_demo = io.BytesIO()
    fig_demo.savefig(buf_demo, format="png", dpi=300, facecolor="white")
    buf_demo.seek(0)
    st.download_button(
        label=tr("⬇️ 下載 300 DPI 人口學與類別分佈圖 (PNG)", "⬇️ Download 300 DPI Demographics Chart (PNG)"),
        data=buf_demo,
        file_name=f"mimic_v4_3_demographics_{dist_mode}_{data_fig_lang}.png",
        mime="image/png",
        key="dl_data_fig_demo",
    )
    plt.close(fig_demo)

    if profile.get("age_quantiles_paper"):
        q_parts = [f"`{rng}`: **{pct:.1f}%** ({cnt:,})" for rng, cnt, pct in profile["age_quantiles_paper"]]
        st.caption(tr(
            "📌 **年齡四分區實測分佈（對齊論文 Table C.8 區間）**：" + " ｜ ".join(q_parts),
            "📌 **Empirical Age Quartile Bins (Aligned with Table C.8)**: " + " | ".join(q_parts),
        ))

    st.divider()

    st.markdown(tr(
        "#### 📈 3. MIMIC-IV 連續型生命徵象、血糖與院前衍生指標分佈（對照論文 Table C.9 & C.10）",
        "#### 📈 3. MIMIC-IV Continuous Vitals, Glucose & Pre-hospital Derived Distributions (Table C.9 & C.10)",
    ))
    fig_cont = plot_mimic_tabular_continuous_grid(
        profile, split_mode=dist_mode,
        cur_patient_vals=cur_patient_vals,
        show_cur_patient=show_cur_pt,
        lang=data_fig_lang,
    )
    st.pyplot(fig_cont)
    buf_cont = io.BytesIO()
    fig_cont.savefig(buf_cont, format="png", dpi=300, facecolor="white")
    buf_cont.seek(0)
    st.download_button(
        label=tr("⬇️ 下載 300 DPI 連續特徵分佈總覽圖 (PNG)", "⬇️ Download 300 DPI Continuous Features Grid (PNG)"),
        data=buf_cont,
        file_name=f"mimic_v4_3_tabular_cont_{dist_mode}_{data_fig_lang}.png",
        mime="image/png",
        key="dl_data_fig_cont",
    )
    plt.close(fig_cont)

    st.divider()

    st.markdown(tr(
        "#### 🧩 4. 特徵缺失型態分析與完整 Tabular 統計摘要表",
        "#### 🧩 4. Feature Missingness Profile & Summary Statistics Table",
    ))
    fig_miss = plot_mimic_missingness_overview(profile, lang=data_fig_lang)
    st.pyplot(fig_miss)
    plt.close(fig_miss)

    c_feat = tr("特徵名稱", "Feature")
    c_role = tr("v4.3 角色", "v4.3 Role")
    c_unit = tr("單位", "Unit")
    c_n = tr("有效筆數", "Valid N")
    c_miss = tr("缺失率 (%)", "Missing (%)")
    c_med = tr("中位數 (IQR)", "Median (IQR)")
    c_msd = tr("均值 ± SD", "Mean ± SD")
    c_rng = tr("範圍 (Min ~ Max)", "Range (Min–Max)")
    c_posneg = tr("24h 急重症中位數 (陽/陰)", "24h Acute Med (Pos/Neg)")
    c_rule = tr("論文異常值清理 / 衍生規則", "Paper Outlier / Derived Rule")

    stat_rows = []
    for fk in profile["cont_order"]:
        fp = profile["cont_profiles"][fk]
        meta = MDS_ED_FEATURE_META.get(fk, {})
        u_s = fp["detected_unit"] if fp["detected_unit"] else (meta.get("unit_zh", "") if is_ui_zh else meta.get("unit_en", ""))
        pn_s = (
            f"{fp['pos_median']:.2f} / {fp['neg_median']:.2f}"
            if (np.isfinite(fp["pos_median"]) and np.isfinite(fp["neg_median"])) else "-"
        )
        stat_rows.append({
            c_feat: get_feature_label(fk, lang=get_lang()),
            c_role: meta.get("role_zh", "") if is_ui_zh else meta.get("role_en", ""),
            c_unit: u_s,
            c_n: f"{fp['n_valid']:,}",
            c_miss: fp["miss_all_pct"],
            c_med: f"{fp['median']:.2f} ({fp['iqr']:.2f})" if np.isfinite(fp["median"]) else "-",
            c_msd: f"{fp['mean']:.2f} ± {fp['std']:.2f}" if np.isfinite(fp["mean"]) else "-",
            c_rng: f"{fp['min']:.1f} ~ {fp['max']:.1f}" if np.isfinite(fp["min"]) else "-",
            c_posneg: pn_s,
            c_rule: meta.get("clean_rule_zh", "") if is_ui_zh else meta.get("clean_rule_en", ""),
        })
    df_tab_stats = pd.DataFrame(stat_rows)
    st.dataframe(
        df_tab_stats.style.format({c_miss: "{:.2f}%"}, na_rep="-"),
        width="stretch", hide_index=True, height=455,
    )

    st.divider()

    # =========================================================
    # Section 5: 與原論文 (MDS-ED, CBM 2025) 設計邊界與 ECG 處理流程對照
    # =========================================================
    st.markdown(tr(
        "#### ⚡ 5. 與原論文 (MDS-ED, CBM 2025) 設計邊界與 ECG 處理流程對照",
        "#### ⚡ 5. Design Boundaries & ECG Pipeline Comparison vs. MDS-ED Paper (CBM 2025)",
    ))
    st.caption(tr(
        "本系統沿用 MDS-ED 原論文（Alcaraz et al., CBM 2025）之資料來源與 15 項臨床惡化終點，但研究定位截然不同：原論文建立的是**急診院內 470 維特徵＋缺失旗標之效能上限基準**，"
        "v4.3 則聚焦**救護車到院前之精簡特徵、防捷徑學習（去缺失旗標／抗假影／盲蔽受保護屬性）、機率校準與臨床可解釋定位**。因輸入基準與防捷徑目標不同，此處著重管線與設計邊界對照，不直接以絕對 AUROC 評比。",
        "v4.3 adopts MDS-ED's cohort and 15 deterioration endpoints (Alcaraz et al., CBM 2025) under a fundamentally different clinical scope: whereas MDS-ED establishes an **in-ED 470-feature benchmark (with NaN masks)**, "
        "v4.3 targets **pre-hospital ambulance deployment with anti-shortcut safeguards, EMS denoising, probability calibration, and causal XAI**. Because input spaces and safety constraints differ, this section compares pipeline boundaries rather than pitting absolute AUROCs.",
    ))

    fig_ecg_cmp = plot_ecg_pipeline_and_paper_comparison(df_summary=df_summary, lang=data_fig_lang)
    st.pyplot(fig_ecg_cmp)
    buf_ecmp = io.BytesIO()
    fig_ecg_cmp.savefig(buf_ecmp, format="png", dpi=300, facecolor="white")
    buf_ecmp.seek(0)
    st.download_button(
        label=tr("⬇️ 下載 300 DPI 設計邊界與 ECG 處理流程對照圖 (PNG)", "⬇️ Download 300 DPI Pipeline & Boundary Comparison Figure (PNG)"),
        data=buf_ecmp,
        file_name=f"mds_ed_vs_v4_3_ecg_pipeline_{data_fig_lang}.png",
        mime="image/png",
        key="dl_data_fig_ecg_cmp",
    )
    plt.close(fig_ecg_cmp)

    ecg_cmp_rows_html = []
    for idx_m, (dim_zh, dim_en, p_zh, p_en, v_zh, v_en, r_zh, r_en) in enumerate(MDS_ED_ECG_METHOD_ROWS):
        row_bg = "rgba(49,51,63,0.025)" if idx_m % 2 == 1 else "transparent"
        border_col = COLOR_RED if idx_m in (0, len(MDS_ED_ECG_METHOD_ROWS) - 1) else COLOR_SLATE
        ecg_cmp_rows_html.append(
            f'<tr style="background-color:{row_bg};">'
            f'<td style="{td_s} font-weight:700; border-left:4px solid {border_col};">{dim_zh if is_ui_zh else dim_en}</td>'
            f'<td style="{td_s} font-size:0.84rem;">{p_zh if is_ui_zh else p_en}</td>'
            f'<td style="{td_s} font-size:0.84rem;">{v_zh if is_ui_zh else v_en}</td>'
            f'<td style="{td_s} font-size:0.83rem; color:#495057;">{r_zh if is_ui_zh else r_en}</td>'
            '</tr>'
        )

    ecg_cmp_table_html = (
        '<div style="width:100%; overflow-x:auto; border:1px solid rgba(49,51,63,0.16); border-radius:10px; margin:8px 0 12px 0;">'
        '<table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:0.87rem; line-height:1.5; white-space:normal;">'
        '<colgroup><col style="width:16%;"><col style="width:27%;"><col style="width:34%;"><col style="width:23%;"></colgroup>'
        '<thead><tr style="background-color:rgba(49,51,63,0.05);">'
        f'<th style="{th_s}">{tr("對比面向", "Dimension")}</th>'
        f'<th style="{th_s}">{tr("原論文 MDS-ED (2025)", "Original MDS-ED Paper (2025)")}</th>'
        f'<th style="{th_s}">{tr("本系統 v4.3 院前版", "This System (v4.3 Pre-hospital)")}</th>'
        f'<th style="{th_s}">{tr("設計考量與臨床意義", "Design Rationale")}</th>'
        '</tr></thead>'
        f'<tbody>{"".join(ecg_cmp_rows_html)}</tbody>'
        '</table></div>'
    )
    if hasattr(st, "html"):
        st.html(ecg_cmp_table_html)
    else:
        st.markdown(ecg_cmp_table_html, unsafe_allow_html=True)

    st.info(tr(
        "📌 **為何不直接與原論文比較 AUROC？**：原論文針對急診院內場景納入 470 維抽血與生命徵象趨勢、ESI 及 `*_nan` 缺失旗標，且未執行捷徑學習或電極假影審計；"
        "v4.3 則主動移除院內抽血、ESI 與缺失旗標，專注於救護車院前可落地性與安全性。因此本系統的實證比較基準係設定於**相同院前輸入條件下的內部對照組**——"
        "請見 **Tab 4（5-Fold 雙層 TCAV 驗證假影不變性與休克解耦）** 及 **Tab 5（缺體徵壓力測試、打亂 ECG 負控制 `R0−R4 = +0.128` / `R2−R5 = +0.188`，以及 OOF 缺值截距校正之假警報降幅與 DCA 淨效益）**。",
        "📌 **Why Not Compare Absolute AUROC Directly?**: MDS-ED targets the in-ED setting using 470 lab/vital trends, ESI, and binary `*_nan` masks without shortcut or artifact audits, "
        "whereas v4.3 intentionally drops labs, ESI, and missingness flags for ambulance deployability and safety. Accordingly, v4.3 is evaluated against **same-benchmark internal controls**—"
        "see **Tab 4 (5-Fold Dual-Layer TCAV for artifact invariance & shock decoupling)** and **Tab 5 (No-vitals stress test, shuffled-ECG controls `R0−R4 = +0.128` / `R2−R5 = +0.188`, and OOF intercept recalibration DCA net benefit)**.",
    ))

    st.divider()

    # =========================================================
    # Section 6: 給臨床醫師的資料集與分佈解讀說明
    # =========================================================
    st.markdown(tr(
        "#### 🩺 6. 給臨床醫師的資料集與分佈解讀說明",
        "#### 🩺 6. Clinical Interpretation Guide: Dataset, Prevalence & Distributions",
    ))
    st.caption(tr(
        "彙整急診臨床判讀本資料集時最常遇到的 6 個實務疑問——涵蓋極低盛行率與指標判讀、檢傷缺值（MNAR）現象、1.5h 遮蔽規則、標籤時間精度與院前特徵邊界。",
        "Addresses 6 common clinical questions when interpreting this dataset—covering low-prevalence metrics, informative missingness (MNAR), 1.5 h masking, label timing precision, and pre-hospital feature scope.",
    ))

    _miss6_pct_s = f"{profile['all_6_miss_pct']:.1f}%" if np.isfinite(profile["all_6_miss_pct"]) else "24.1%"
    _miss6_n_s = f"{profile['all_6_miss_n']:,}" if profile.get("all_6_miss_n", 0) > 0 else "N/A"
    _mnar_x_s = f"{mnar_ratio:.1f}" if np.isfinite(mnar_ratio) else "8.1"
    _t06_m_s = f"{profile['t06_rate_miss6']:.2f}%" if np.isfinite(profile["t06_rate_miss6"]) else "1.62%"
    _t06_v_s = f"{profile['t06_rate_has_vitals']:.2f}%" if np.isfinite(profile["t06_rate_has_vitals"]) else "0.20%"
    _comp_prev_s = f"{profile['comp_prev_all_pct']:.2f}%"

    data_clin_rows = (
        [
            (
                "1. 罕見急重症（盛行率 <0.5%）的「準確率」很高，是被低盛行率灌水的嗎？",
                "15 項標籤盛行率跨度極大：<strong>ECMO、心搏停止 (IHCA)、嚴重低血氧、住院死亡</strong>均低於 <code>0.5%</code>，而 ICU 收治與 365 天死亡超過 <code>10%</code>（24h 複合盛行率為 <strong>" + _comp_prev_s + "</strong>）。在 0.5% 盛行率下，若只看傳統 Overall Accuracy，全部猜陰性就能拿到 99.5%；即使 ROC-AUC 高達 0.94，放寬警報線仍會產生不少絕對假陽性。",
                "<strong>不要用 Overall Accuracy 或單看 NPV 評估極罕見任務</strong>。臨床看 Tab 1 與 Tab 5 時，請並看「<strong>ROC-AUC（排序力）＋ PR-AUC 相對盛行率倍數（Lift）＋ 風險百分位 Top % ＋ DCA 淨效益</strong>」——這四項無法靠低盛行率混過去。",
                "Saito &amp; Rehmsmeier (2015);<br>Vickers &amp; Elkin (2006)",
            ),
            (
                "2. 為何「6 項生命徵象全缺」反而心搏停止率高出 " + _mnar_x_s + " 倍？",
                "本資料集中有 <strong>" + _miss6_pct_s + "</strong>（" + _miss6_n_s + " 筆）完全沒有紀錄急診首次生命徵象，其 T06 心搏停止發生率達 <strong>" + _t06_m_s + "</strong>，是有體徵族群（" + _t06_v_s + "）的 <strong>" + _mnar_x_s + " 倍</strong>。",
                "這反映急診真實流程之<strong>非隨機缺失（MNAR）</strong>：瀕死或 OHCA/IHCA 個案常直接推進急救室，來不及在檢傷系統鍵入體徵。v4.3 主動關閉 <code>*_nan</code> 旗標防捷徑，並在救護現場「剛貼片尚未量測」時，改由側邊欄啟用<strong>院前缺生命徵象模式（OOF 截距校正）</strong>壓低假紅燈。",
                "Sperrin et al. (2020);<br>Agniel et al. (2018)",
            ),
            (
                "3. 標籤圖面板 B 的「NaN 遮蔽比例」（尤以 T01 達 31.9%）代表漏標或全都是已缺氧嗎？",
                "都不是漏標，也不代表逾三成病患一進門就缺氧。MDS-ED 原論文（Appendix C &amp; D）將 <code>NaN</code> 單任務遮蔽用於兩種情境：① 事件在到院 90 分鐘（1.5 小時）特徵採集窗內即已發生（如極少數 <code>T07/T09</code> 窗內已入 ICU 或死亡）；② <strong>無法明確判定目標狀態</strong>——<code>T01 嚴重低血氧</code> 須查詢 1.5h–24h 之急診後續 SpO₂ 紀錄，因此 <strong>1.5 小時內輕症快速離院、無後續急診血氧紀錄者</strong>亦會標為 <code>T01 = NaN</code>（實測此族群佔測試集 31.9% 且偏向低風險），其餘 14 項仍保留有效標籤。",
                "既杜絕「事件已發生才拿後續數據預測」的<strong>時間洩漏（Target Leakage）</strong>，也避免對無後續 SpO₂ 紀錄的離院者強行補標。本系統 24h 複合評估已保留 <code>T01 = NaN</code> 輕症陰性母體，僅在無陽性但 <code>T07 / T09 = NaN</code>（早發危重）時標為 <code>NaN</code>，避免將 90 分鐘內已入 ICU／死亡個案誤計為假陽性。",
                "Alcaraz et al. (2025, App. C &amp; D);<br>Mitchell et al. (2022)",
            ),
            (
                "4. 插管、ECMO 與心搏停止的時間窗為何寫「當日或隔日」？",
                "<code>T01 低血氧</code>、<code>T03/T04 升壓強心劑</code> 與 <code>T07/T08 ICU</code> 來自具精確時分戳記的監測／給藥表；但 <code>T02 ECMO</code>、<code>T05 機械通氣</code> 與 <code>T06 心搏停止</code> 係從帳務 ICD 處置與診斷碼表萃取，僅有日期精度，故採「就診當日或隔日」近似。",
                "臨床判讀 <code>T02 / T05 / T06</code> 機率時，應將其視為「<strong>急性早期惡化與升級處置風險</strong>」，而非精確到分鐘的倒數計時；同時 <code>T02 ECMO</code> 測試集陽性極少，解讀不確定性較高。",
                "Alcaraz et al. (2025, App. C);<br>Johnson et al. (2023)",
            ),
            (
                "5. 為何分佈圖要特別看「24h 急重症陽性 vs. 陰性」與「75 歲參考線」？",
                "切換上方「🔥 24h 急重症陽性 vs. 陰性」可直觀看見陽性族群在<strong>休克指數（≥0.9）、MAP（&lt;65）、呼吸速率（&gt;22）、SpO₂（&lt;92%）與高齡</strong>呈現顯著右移或左移；同時 TrainVal 與 Test 疊圖完全重疊，證實 80/20 分層切分無分佈偏移。",
                "圖中標記的 <code>75y DNR</code> 虛線對應 Tab 4 TCAV 發現：≥75 歲病患在死亡率風險大幅上升，但插管／升壓劑等侵入性處置率因保守治療與 DNR 偏好反而下降，<strong>高齡個案務必優先判讀 24h 複合燈號與死亡率指標</strong>。",
                "Alcaraz et al. (2025);<br>Allgöwer &amp; Burri (1967)",
            ),
            (
                "6. 面對急診同儕詢問「為何不用原論文的 470 維特徵」時，核心理由是什麼？",
                "原論文納入急診 90 分鐘內 45 種抽血趨勢（如 Lactate、Troponin T）、美制 ESI 與 <code>*_nan</code> 旗標，屬院內資訊全開基準；v4.3 則只保留救護車上即時可測之首次體徵、4 項衍生生理指標、創傷標記與 12 導程 ECG，並補上零相位濾波、QRS 閘門降噪與三層因果定位。",
                "兩者解決不同場域問題：院內資料多但救護車拿不到，且直接吃 <code>*_nan</code> 易把醫院流程當捷徑。v4.3 選擇以<strong>同院前基準下的內部對照（Tab 4 TCAV ＋ Tab 5 壓力測試／DCA）</strong>證明 ECG 實質補位與防假影穩健性。",
                "Alcaraz et al. (2025);<br>Sperrin et al. (2020)",
            ),
        ]
        if is_ui_zh
        else [
            (
                "1. Are high scores on ultra-rare outcomes (<0.5%) inflated by low prevalence?",
                "Prevalence spans from <code>&lt;0.5%</code> (<strong>ECMO, IHCA, severe hypoxemia, in-stay mortality</strong>) to <code>&gt;10%</code> (ICU stay, 365d mortality; 24h composite prevalence <strong>" + _comp_prev_s + "</strong>). At 0.5% prevalence, a trivial all-negative model gets 99.5% overall accuracy, and even an AUROC of 0.94 can yield many false positives if thresholds are loose.",
                "<strong>Avoid raw Accuracy or NPV alone on rare events.</strong> Read Tab 1 &amp; Tab 5 using <strong>ROC-AUC (ranking) + PR-AUC lift over prevalence + OOF risk percentile + DCA net benefit</strong>—metrics that cannot be gamed by low prevalence.",
                "Saito &amp; Rehmsmeier (2015);<br>Vickers &amp; Elkin (2006)",
            ),
            (
                "2. Why do visits missing all 6 vitals have " + _mnar_x_s + "× higher cardiac arrest rates?",
                "<strong>" + _miss6_pct_s + "</strong> (" + _miss6_n_s + ") of records lack all 6 triage vital signs, showing a <strong>" + _t06_m_s + "</strong> T06 arrest rate vs. " + _t06_v_s + " among complete-vital visits (<strong>" + _mnar_x_s + "×</strong> higher).",
                "This reflects real-world <strong>informative missingness (MNAR)</strong>: crash arrivals bypass routine triage entry. v4.3 disables <code>*_nan</code> flags to curb shortcuts and provides <strong>Pre-hospital No-Vitals Mode (OOF intercept recalibration)</strong> when vitals simply have not been measured yet en route.",
                "Sperrin et al. (2020);<br>Agniel et al. (2018)",
            ),
            (
                "3. Does Panel B's NaN masking rate (31.9% in T01) mean missing data or early hypoxemia?",
                "Neither missing labels nor 31.9% immediate hypoxemia. Per MDS-ED (Appendix C &amp; D), per-task <code>NaN</code> masking covers two cases: (1) events already occurring inside the 90-min (1.5 h) feature window (e.g., rare early <code>T07/T09</code> ICU/death), and (2) <strong>indeterminate targets</strong>—<code>T01 severe hypoxemia</code> requires follow-up ED SpO₂ during 1.5h–24h, so <strong>low-acuity patients discharged within 1.5 h without subsequent ED SpO₂ records</strong> are marked <code>T01 = NaN</code> (31.9% of Test, predominantly low-risk) while keeping the other 14 labels valid.",
                "Prevents <strong>target leakage</strong> from already-occurred events without guessing missing follow-up SpO₂. For 24h composite evaluation, v4.3 preserves low-acuity <code>T01 = NaN</code> negatives and marks non-positive cases as <code>NaN</code> only when critical <code>T07/T09</code> are masked, avoiding counting early crash arrivals as false positives.",
                "Alcaraz et al. (2025, App. C &amp; D);<br>Mitchell et al. (2022)",
            ),
            (
                "4. Why are MV, ECMO, and IHCA labeled 'same day or next day'?",
                "<code>T01</code>, <code>T03/T04</code>, and <code>T07/T08</code> come from timestamped monitoring/Pyxis/ICU tables, whereas <code>T02 ECMO</code>, <code>T05 MV</code>, and <code>T06 IHCA</code> derive from billing ICD tables that only record dates.",
                "Interpret <code>T02 / T05 / T06</code> probabilities as <strong>early acute-phase escalation risk</strong> rather than an exact minute-level countdown, and note higher statistical uncertainty for ultra-rare ECMO.",
                "Alcaraz et al. (2025, App. C);<br>Johnson et al. (2023)",
            ),
            (
                "5. How should clinicians read the distribution overlays and 75y reference line?",
                "Switching to '🔥 24h Acute Pos vs. Neg' reveals clear physiological shifts in <strong>Shock Index (≥0.9), MAP (&lt;65), RR (&gt;22), SpO₂ (&lt;92%), and Age</strong>, while 'TrainVal vs. Test' confirms zero split drift.",
                "The dashed <code>75y DNR</code> line links to Tab 4 TCAV findings: mortality rises sharply with age, yet invasive interventions (MV, vasopressors) decrease due to DNR/conservative-care ceilings. <strong>For patients ≥75y, prioritize the 24h composite tier and mortality endpoints.</strong>",
                "Alcaraz et al. (2025);<br>Allgöwer &amp; Burri (1967)",
            ),
            (
                "6. Why drop the paper's 470 in-ED features and avoid direct AUROC ranking?",
                "MDS-ED includes 45 serial lab trends (Lactate, Troponin T), US ESI, and <code>*_nan</code> flags available only inside the ED. v4.3 restricts inputs to ambulance-ready vitals, 4 derived indices, trauma flag, and 12-lead ECG, adding zero-phase filtering, QRS-gated denoising, and causal XAI.",
                "The two systems solve different deployment regimes. Rather than chasing in-ED AUROC with hospital shortcuts, v4.3 validates ECG utility and safety via <strong>same-benchmark internal audits (Tab 4 TCAV + Tab 5 Stress Test &amp; DCA)</strong>.",
                "Alcaraz et al. (2025);<br>Sperrin et al. (2020)",
            ),
        ]
    )

    td_ci = (
        "padding:10px 12px; border-top:1px solid rgba(49,51,63,0.14); "
        "vertical-align:top; word-break:break-word; overflow-wrap:anywhere;"
    )
    th_ci = "padding:10px 12px; font-weight:700; color:#495057; text-align:left;"
    data_ci_rows_html = "".join(
        (
            f'<tr style="background-color:{"rgba(49,51,63,0.025)" if idx_r % 2 == 1 else "transparent"};">'
            f'<td style="{td_ci} font-weight:600;">{q}</td>'
            f'<td style="{td_ci}">{ev}</td>'
            f'<td style="{td_ci}">{imp}</td>'
            f'<td style="{td_ci} font-size:0.84rem; color:#555B61;">{ref}</td>'
            "</tr>"
        )
        for idx_r, (q, ev, imp, ref) in enumerate(data_clin_rows)
    )
    data_ci_html = (
        '<div style="width:100%; overflow-x:auto; border:1px solid rgba(49,51,63,0.16); border-radius:10px; margin:6px 0 14px 0;">'
        '<table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:0.90rem; line-height:1.55; white-space:normal;">'
        '<colgroup><col style="width:19%;"><col style="width:33%;"><col style="width:31%;"><col style="width:17%;"></colgroup>'
        '<thead><tr style="background-color:rgba(49,51,63,0.05);">'
        f'<th style="{th_ci}">{tr("臨床常見疑問", "Clinical Question")}</th>'
        f'<th style="{th_ci}">{tr("資料集實測證據與標註事實", "Dataset Evidence & Labeling Facts")}</th>'
        f'<th style="{th_ci}">{tr("給醫師的實務解讀與提醒", "Practical Clinical Takeaway")}</th>'
        f'<th style="{th_ci}">{tr("文獻依據 (Reference)", "Reference")}</th>'
        '</tr></thead>'
        f'<tbody>{data_ci_rows_html}</tbody>'
        '</table></div>'
    )
    if hasattr(st, "html"):
        st.html(data_ci_html)
    else:
        st.markdown(data_ci_html, unsafe_allow_html=True)

    with st.expander(tr(
        "📚 方法與參考文獻 (References — MDS-ED 基準論文、MIMIC-IV 與生理失代償共識)",
        "📚 Methods & References (MDS-ED Benchmark Paper, MIMIC-IV & Decompensation Consensus)",
    ), expanded=False):
        st.markdown(
            """
            * **MDS-ED Benchmark Paper (Primary Reference)**: Alcaraz, J. M. L., Bouma, H., & Strodthoff, N. (2025). Enhancing clinical decision support with physiological waveforms — A multimodal benchmark in emergency care. *Computers in Biology and Medicine*, 192, 110196. DOI: `10.1016/j.compbiomed.2025.110196`
            * **MDS-ED PhysioNet Dataset**: Alcaraz, J. M. L., & Strodthoff, N. (2024). MIMIC-IV-Ext-MDS-ED: Multimodal Decision Support in the Emergency Department (version 1.0.0). *PhysioNet*. DOI: `10.13026/p90d-vd84`
            * **Physiological Decompensation Consensus**: Mitchell, O. J. L., Dewan, M., Wolfe, H. A., et al. (2022). Defining physiological decompensation: An expert consensus and retrospective outcome validation. *Critical Care Explorations*, 4(4), e0677. DOI: `10.1097/cce.0000000000000677`
            * **MIMIC-IV & MIMIC-IV-ECG Source Databases**: Johnson, A. E. W., et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10, 1; Gow, B., et al. (2023). MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (v1.0). *PhysioNet*. DOI: `10.13026/4NQG-SB35`
            * **MIMIC-IV-ECG-ICD Stratified Splits**: Strodthoff, N., Lopez Alcaraz, J. M., & Haverkamp, W. (2024). Prospects for artificial intelligence-enhanced electrocardiogram as a unified screening tool for cardiac and non-cardiac conditions. *European Heart Journal – Digital Health*, ztae039.
            * **S4 State-Space Backbone (MDS-ED)**: Gu, A., Goel, K., & Ré, C. (2022). Efficiently modeling long sequences with structured state spaces. *ICLR 2022*; Mehari, T., & Strodthoff, N. (2023). Towards quantitative precision for ECG analysis. *IEEE JBHI*.
            * **Zero-Phase Filtering, DAE & FiLM Fusion (v4.3)**: Gustafsson, F. (1996). Determining the initial states in forward-backward filtering. *IEEE Trans. Signal Process.*, 44(4), 988–992; Vincent, P., et al. (2008). Extracting and composing robust features with denoising autoencoders. *ICML 2008*; Perez, E., et al. (2018). FiLM: Visual reasoning with a general conditioning layer. *AAAI 2018*.
            * **Rare-Event Metrics, DCA & Informative Missingness**: Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432; Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis. *Medical Decision Making*, 26(6), 565–574; Sperrin, M., et al. (2020). Missing data should be handled differently for prediction than for description or causal explanation. *J. Clin. Epidemiol.*, 125, 183–187; Agniel, D., et al. (2018). Biases in EHR data due to healthcare system processes. *BMJ*, 361, k1479; Allgöwer, M., & Burri, C. (1967). Schockindex. *Dtsch. Med. Wochenschr.*, 92(43), 1947–1950.
            """
        )


# ==========================================
# 6B. TCAV 雙層概念可解釋性載入、視覺化與臨床解讀面板
# ==========================================
TCAV_CONCEPT_ORDER = [
    "Tachycardia",
    "Elderly",
    "Shock_Index",
    "SI_orth_HR",
    "Trauma",
    "Limb_Artifact",
]

TCAV_TASK_LABELS_EN = {
    "deterioration_severe_hypoxemia": "T01  Severe Hypoxemia",
    "deterioration_ecmo": "T02  ECMO",
    "deterioration_vasopressors": "T03  Vasopressors",
    "deterioration_inotropes": "T04  Inotropes",
    "deterioration_mechanical_ventilation": "T05  Mech. Ventilation",
    "deterioration_cardiac_arrest": "T06  Cardiac Arrest",
    "deterioration_icu_24h": "T07  ICU Admission (24h)",
    "deterioration_icu_stay": "T08  ICU Stay (Any)",
    "deterioration_mortality_1d": "T09  Mortality (1-day)",
    "deterioration_mortality_7d": "T10  Mortality (7-day)",
    "deterioration_mortality_28d": "T11  Mortality (28-day)",
    "deterioration_mortality_90d": "T12  Mortality (90-day)",
    "deterioration_mortality_180d": "T13  Mortality (180-day)",
    "deterioration_mortality_365d": "T14  Mortality (365-day)",
    "deterioration_mortality_stay": "T15  In-Hospital Mortality",
}

TCAV_TASK_LABELS_ZH = {
    "deterioration_severe_hypoxemia": "T01  嚴重低血氧",
    "deterioration_ecmo": "T02  葉克膜 (ECMO)",
    "deterioration_vasopressors": "T03  血管升壓劑",
    "deterioration_inotropes": "T04  強心劑",
    "deterioration_mechanical_ventilation": "T05  機械通氣插管",
    "deterioration_cardiac_arrest": "T06  心搏停止",
    "deterioration_icu_24h": "T07  24h 入住 ICU",
    "deterioration_icu_stay": "T08  住院期間 ICU",
    "deterioration_mortality_1d": "T09  1 日內死亡",
    "deterioration_mortality_7d": "T10  7 日內死亡",
    "deterioration_mortality_28d": "T11  28 日內死亡",
    "deterioration_mortality_90d": "T12  90 日內死亡",
    "deterioration_mortality_180d": "T13  180 日內死亡",
    "deterioration_mortality_365d": "T14  365 日內死亡",
    "deterioration_mortality_stay": "T15  住院期間死亡",
}

TCAV_CONCEPT_LABELS_EN = {
    "Tachycardia": "Tachycardia\n(HR ≥ 100)",
    "Elderly": "Elderly\n(Age ≥ 75)",
    "Shock_Index": "Shock Index\n(SI ≥ 0.9)",
    "SI_orth_HR": "SI ⊥ HR\n(Orthogonal)",
    "Trauma": "Acute Trauma\n(ED ICD)",
    "Limb_Artifact": "Limb Artifact\n(Invariance)",
}

TCAV_CONCEPT_LABELS_ZH = {
    "Tachycardia": "心搏過速\n(HR ≥ 100)",
    "Elderly": "高齡族群\n(≥ 75 歲)",
    "Shock_Index": "休克指數\n(SI ≥ 0.9)",
    "SI_orth_HR": "純灌流休克\n(SI ⊥ HR)",
    "Trauma": "急性創傷\n(Trauma)",
    "Limb_Artifact": "肢體假影\n(不變性檢驗)",
}


def discover_tcav_csv_files(tcav_dir: Path) -> list:
    """自動掃描 tcav_analysis 目錄內所有 TCAV 結果 CSV（優先順序：5-Fold 彙整摘要 > 雙層單折 > 單層單折）。"""
    found = []
    search_dirs = [tcav_dir, Path(".")]
    seen = set()
    for d in search_dirs:
        if d.exists() and d.is_dir():
            for pat in ("*5fold_dual_layer_summary.csv", "*dual_layer_results.csv", "tcav_*_results.csv"):
                for p in sorted(d.glob(pat)):
                    if "all_folds" in p.name:
                        continue
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        found.append(p)
    return found


@st.cache_data
def load_tcav_csv(csv_path_str: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(csv_path_str)
    if "layer" not in df.columns:
        df["layer"] = "h_ecg_global"
    if "consensus_stars" in df.columns:
        df["consensus_stars"] = df["consensus_stars"].fillna("")
    return df


def _is_5fold_summary_df(df: pd.DataFrame) -> bool:
    return ("cav_acc_mean" in df.columns) and ("tcav_sd_interfold" in df.columns)


def _format_tcav_x_labels(sub: pd.DataFrame, concepts: list, concept_map: dict, cav_acc_gate: float, is_5fold: bool):
    """精簡防撞字 X 軸標籤（移除重複 'Acc:' 前綴，由圖例統一標註底行為 CAV 驗證準確率）。"""
    if is_5fold:
        acc_m_map = sub.groupby("concept")["cav_acc_mean"].first().to_dict()
        acc_s_map = sub.groupby("concept")["cav_acc_sd"].first().to_dict()
        x_tick_labels = []
        for c_name in concepts:
            m_pct = acc_m_map.get(c_name, 0.0) * 100.0
            s_pct = acc_s_map.get(c_name, 0.0) * 100.0
            disp = concept_map.get(c_name, c_name)
            if acc_m_map.get(c_name, 0.0) < cav_acc_gate:
                x_tick_labels.append(f"{disp}\n[{m_pct:.1f}±{s_pct:.1f}%]")
            else:
                x_tick_labels.append(f"{disp}\n{m_pct:.1f}±{s_pct:.1f}%")
        return x_tick_labels, acc_m_map

    acc_map = sub.groupby("concept")["cav_acc"].first().to_dict()
    x_tick_labels = []
    for c_name in concepts:
        acc_pct = acc_map.get(c_name, 0.0) * 100.0
        disp = concept_map.get(c_name, c_name)
        if acc_map.get(c_name, 0.0) < cav_acc_gate:
            x_tick_labels.append(f"{disp}\n[{acc_pct:.1f}%]")
        else:
            x_tick_labels.append(f"{disp}\n{acc_pct:.1f}%")
    return x_tick_labels, acc_map


def plot_tcav_dual_layer_figure(
    df: pd.DataFrame,
    lang: str = "zh",
    cav_acc_gate: float = 0.60,
    title_suffix: str = "5-Fold Ensemble Mean ± SD",
    show_sd_in_cell: bool = True,
):
    """
    繪製防重疊 Colorbar + 防撞字 X 軸 + CAV Accuracy Gate 斜線 N/A 遮蔽之雙層 TCAV 熱力圖。
    同時自動相容 v4.3 5-Fold 彙整摘要表 (Mean ± SD + 共識星號) 與單折結果表 (FDR q)。
    """
    is_zh = (lang == "zh")
    is_5fold = _is_5fold_summary_df(df)
    task_map = TCAV_TASK_LABELS_ZH if is_zh else TCAV_TASK_LABELS_EN
    concept_map = TCAV_CONCEPT_LABELS_ZH if is_zh else TCAV_CONCEPT_LABELS_EN

    avail_layers = [ly for ly in ["h_ecg_global", "h_fused"] if ly in df["layer"].unique()]
    if not avail_layers:
        avail_layers = list(df["layer"].unique())[:2]
    concepts = [c for c in TCAV_CONCEPT_ORDER if c in df["concept"].unique()]
    for c in df["concept"].unique():
        if c not in concepts:
            concepts.append(c)

    eval_src_map = df.groupby("task_name")["eval_source"].first().to_dict() if "eval_source" in df.columns else {}
    y_labels = []
    for t in TASK_NAMES:
        lbl = task_map.get(t, t)
        if str(eval_src_map.get(t, "")).startswith("TopRisk"):
            lbl += " †"
        y_labels.append(lbl)

    is_dual = (len(avail_layers) == 2)
    if is_dual:
        fig_h = 10.2 if (is_5fold and show_sd_in_cell) else 9.3
        fig = plt.figure(figsize=(19.0, fig_h), facecolor="white")
        gs = gridspec.GridSpec(
            1, 5,
            width_ratios=[1.0, 0.075, 1.0, 0.038, 0.034],
            left=0.155, right=0.918, top=0.845, bottom=0.175,
            wspace=0.0,
        )
        ax_left = fig.add_subplot(gs[0, 0])
        ax_right = fig.add_subplot(gs[0, 2], sharey=ax_left)
        cax = fig.add_subplot(gs[0, 4])
        axes = [ax_left, ax_right]
    else:
        fig = plt.figure(figsize=(11.2, 9.2), facecolor="white")
        gs = gridspec.GridSpec(
            1, 3,
            width_ratios=[1.0, 0.045, 0.042],
            left=0.25, right=0.86, top=0.84, bottom=0.17,
            wspace=0.0,
        )
        ax_only = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[0, 2])
        axes = [ax_only]

    layer_titles = (
        {
            "h_ecg_global": "A. 融合前純 ECG 表徵 (h_ecg_global)",
            "h_fused": "B. 多模態融合後表徵 (h_fused：ECG + 生命徵象 + 創傷)",
        }
        if is_zh
        else {
            "h_ecg_global": "A. Pre-Fusion ECG Representation (h_ecg_global)",
            "h_fused": "B. Post-Fusion Multimodal Representation (h_fused)",
        }
    )

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#E9ECEF")

    im = None
    for panel_idx, (ax, layer) in enumerate(zip(axes, avail_layers)):
        sub = df[df["layer"] == layer]
        piv_score = sub.pivot(index="task_name", columns="concept", values="tcav_mean").loc[TASK_NAMES, concepts]
        x_tick_labels, acc_map = _format_tcav_x_labels(sub, concepts, concept_map, cav_acc_gate, is_5fold)

        if is_5fold:
            piv_sd = sub.pivot(index="task_name", columns="concept", values="tcav_sd_interfold").loc[TASK_NAMES, concepts]
            piv_stars = sub.pivot(index="task_name", columns="concept", values="consensus_stars").loc[TASK_NAMES, concepts].fillna("")
        else:
            piv_q = sub.pivot(index="task_name", columns="concept", values="fdr_q").loc[TASK_NAMES, concepts]

        raw_vals = piv_score.values.astype(float)
        mask_weak = np.zeros_like(raw_vals, dtype=bool)
        for c_idx, c_name in enumerate(concepts):
            if acc_map.get(c_name, 0.0) < cav_acc_gate:
                mask_weak[:, c_idx] = True

        masked_data = np.ma.masked_where(mask_weak, raw_vals)
        im = ax.imshow(masked_data, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

        n_rows, n_cols = raw_vals.shape
        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
        ax.tick_params(which="minor", bottom=False, left=False)

        for split_y in (5.5, 7.5):
            ax.axhline(split_y, color="#2B2D42", linewidth=2.0, zorder=5)

        for c_idx, c_name in enumerate(concepts):
            is_weak = acc_map.get(c_name, 0.0) < cav_acc_gate
            if is_weak:
                rect = patches.Rectangle(
                    (c_idx - 0.5, -0.5), 1.0, n_rows,
                    facecolor="#ECEFF1", edgecolor="#B0BEC5",
                    hatch="///", linewidth=0.9, zorder=3, alpha=0.88,
                )
                ax.add_patch(rect)
                for r in range(n_rows):
                    ax.text(
                        c_idx, r, "N/A",
                        ha="center", va="center", color="#607D8B",
                        fontsize=8.3, fontweight="bold", zorder=4,
                    )
            else:
                for r in range(n_rows):
                    val = raw_vals[r, c_idx]
                    txt_color = "white" if (val >= 0.73 or val <= 0.27) else "#1A1A1A"
                    if is_5fold:
                        stars = str(piv_stars.values[r, c_idx])
                        sd = float(piv_sd.values[r, c_idx])
                        if show_sd_in_cell:
                            ax.text(
                                c_idx, r - 0.14, f"{val:.2f}{stars}",
                                ha="center", va="center", color=txt_color,
                                fontsize=8.6, fontweight="bold" if stars else "normal", zorder=4,
                            )
                            ax.text(
                                c_idx, r + 0.22, f"±{sd:.2f}",
                                ha="center", va="center", color=txt_color,
                                fontsize=6.9, alpha=0.88, zorder=4,
                            )
                        else:
                            ax.text(
                                c_idx, r, f"{val:.2f}{stars}",
                                ha="center", va="center", color=txt_color,
                                fontsize=8.8, fontweight="bold" if stars else "normal", zorder=4,
                            )
                    else:
                        qv = piv_q.values[r, c_idx]
                        stars = "***" if qv < 0.001 else ("**" if qv < 0.01 else ("*" if qv < 0.05 else ""))
                        ax.text(
                            c_idx, r, f"{val:.2f}{stars}",
                            ha="center", va="center", color=txt_color,
                            fontsize=8.8, fontweight="bold" if stars else "normal", zorder=4,
                        )

        ax.set_xticklabels(x_tick_labels, fontsize=8.1, fontweight="bold", rotation=0, ha="center", linespacing=1.22)
        ax.tick_params(axis="x", pad=6)
        for tick_lbl, c_name in zip(ax.get_xticklabels(), concepts):
            if acc_map.get(c_name, 0.0) < cav_acc_gate:
                tick_lbl.set_color("#607D8B")
        ax.set_title(layer_titles.get(layer, layer), fontsize=12.0, fontweight="bold", pad=12, color="#1F2421")

        for spine in ax.spines.values():
            spine.set_edgecolor("#495057")
            spine.set_linewidth(1.1)

        if panel_idx == 0:
            ax.set_yticklabels(y_labels, fontsize=9.4, fontweight="bold", color="#212529")
            ax.tick_params(axis="y", pad=5)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", left=False)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    if is_zh:
        cbar.set_ticklabels(["0.00 (負向)", "0.25", "0.50 (中性)", "0.75", "1.00 (正向)"])
        cbar.set_label("5-Fold 平均 TCAV 方向敏感度分數" if is_5fold else "TCAV 方向敏感度分數 (Score)", fontsize=10.0, fontweight="bold", labelpad=10)
    else:
        cbar.set_ticklabels(["0.00 (Neg)", "0.25", "0.50 (Neu)", "0.75", "1.00 (Pos)"])
        cbar.set_label("5-Fold Mean TCAV Sensitivity Score" if is_5fold else "TCAV Sensitivity Score", fontsize=10.0, fontweight="bold", labelpad=10)
    cbar.ax.tick_params(labelsize=8.8)

    gate_pct = int(round(cav_acc_gate * 100))
    if is_zh:
        fig.suptitle(
            f"v4.3 ({title_suffix}) — 多模態融合前後臨床概念敏感度對比 (TCAV 雙層分析)",
            fontsize=14.0, fontweight="bold", y=0.955, color="#111111",
        )
        if is_5fold:
            n_f = int(df["n_folds"].max()) if "n_folds" in df.columns else 5
            subtitle = (
                f"跨折同向共識顯著性（≥ 4/{n_f} Folds BH-FDR，每折 N=20 次 CAV）：* q < 0.05，** q < 0.01，*** q < 0.001  |  "
                f"平均 CAV 驗證準確率 < {gate_pct}% 遮蔽為 N/A"
            )
            footnote = (
                "註：X 軸底行數值為 5-Fold CAV 驗證準確率 (Mean±SD%)；水平實線區隔「急性器官支持 (T01–T06)」「ICU 收治 (T07–T08)」「死亡率 (T09–T15)」。"
                "† 表示極稀有任務採集成高風險前 200 筆 (TopRisk_200_Ens) 評估。"
            )
        else:
            subtitle = (
                f"統計顯著性（BH-FDR 校正，N=20 次 CAV 抽樣）：* q < 0.05，** q < 0.01，*** q < 0.001  |  "
                f"CAV 驗證準確率 < {gate_pct}% 欄位以斜線 N/A 遮蔽"
            )
            footnote = (
                "註：X 軸底行數值為 CAV 驗證準確率 (%)；水平實線區隔「急性器官支持 (T01–T06)」「ICU 收治 (T07–T08)」「死亡率 (T09–T15)」。"
                "† 表示極稀有任務採高風險前 200 筆評估。"
            )
    else:
        fig.suptitle(
            f"Concept-Based Interpretability Before and After Multimodal Fusion (v4.3, {title_suffix})",
            fontsize=14.0, fontweight="bold", y=0.955, color="#111111",
        )
        if is_5fold:
            n_f = int(df["n_folds"].max()) if "n_folds" in df.columns else 5
            subtitle = (
                f"Direction-consistent consensus (≥ 4/{n_f} folds BH-FDR, N = 20 CAV runs/fold): * q < 0.05, ** q < 0.01, *** q < 0.001  |  "
                f"Mean CAV validation accuracy < {gate_pct}% masked as N/A"
            )
            footnote = (
                "Bottom row on X-axis: 5-Fold CAV Val Acc (Mean±SD%). Horizontal dividers separate Acute Support (T01–T06), ICU (T07–T08), and Mortality (T09–T15). "
                "† Evaluated on Top-200 ensemble high-risk cohort."
            )
        else:
            subtitle = (
                f"BH-FDR adjusted significance (N = 20 CAV runs): * q < 0.05, ** q < 0.01, *** q < 0.001  |  "
                f"Concepts with CAV validation accuracy < {gate_pct}% are hatched & masked as N/A"
            )
            footnote = (
                "Bottom row on X-axis: CAV Val Acc (%). Horizontal dividers separate Acute Organ Support (T01–T06), ICU Admission (T07–T08), and Mortality (T09–T15). "
                "† Evaluated on top-200 highest-risk test samples."
            )

    fig.text(0.535 if is_dual else 0.55, 0.905, subtitle, ha="center", va="center", fontsize=9.5, color="#495057")
    fig.text(0.155 if is_dual else 0.25, 0.024, footnote, ha="left", va="center", fontsize=8.5, color="#6C757D", style="italic")
    return fig


def plot_tcav_stability_figure(
    df: pd.DataFrame,
    lang: str = "zh",
    cav_acc_gate: float = 0.60,
):
    """繪製 v4.3 5-Fold 跨折穩定性熱力圖（呈現 Inter-Fold SD 與達顯著 Fold 比例 k/5）。"""
    is_zh = (lang == "zh")
    task_map = TCAV_TASK_LABELS_ZH if is_zh else TCAV_TASK_LABELS_EN
    concept_map = TCAV_CONCEPT_LABELS_ZH if is_zh else TCAV_CONCEPT_LABELS_EN
    n_folds_total = int(df["n_folds"].max()) if "n_folds" in df.columns else 5

    avail_layers = [ly for ly in ["h_ecg_global", "h_fused"] if ly in df["layer"].unique()]
    concepts = [c for c in TCAV_CONCEPT_ORDER if c in df["concept"].unique()]

    eval_src_map = df.groupby("task_name")["eval_source"].first().to_dict() if "eval_source" in df.columns else {}
    y_labels = [
        task_map.get(t, t) + (" †" if str(eval_src_map.get(t, "")).startswith("TopRisk") else "")
        for t in TASK_NAMES
    ]

    fig = plt.figure(figsize=(19.0, 9.8), facecolor="white")
    gs = gridspec.GridSpec(
        1, 5,
        width_ratios=[1.0, 0.075, 1.0, 0.038, 0.034],
        left=0.155, right=0.918, top=0.845, bottom=0.175,
        wspace=0.0,
    )
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 2], sharey=ax_left)
    cax = fig.add_subplot(gs[0, 4])
    axes = [ax_left, ax_right]

    layer_titles = (
        {
            "h_ecg_global": "A. 融合前 ECG 跨折穩定性 (h_ecg_global)",
            "h_fused": "B. 多模態融合後跨折穩定性 (h_fused)",
        }
        if is_zh
        else {
            "h_ecg_global": "A. Pre-Fusion ECG Inter-Fold Stability (h_ecg_global)",
            "h_fused": "B. Post-Fusion Multimodal Inter-Fold Stability (h_fused)",
        }
    )

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#E9ECEF")
    im = None

    for panel_idx, (ax, layer) in enumerate(zip(axes, avail_layers)):
        sub = df[df["layer"] == layer]
        piv_sd = sub.pivot(index="task_name", columns="concept", values="tcav_sd_interfold").loc[TASK_NAMES, concepts]
        piv_nsig = sub.pivot(index="task_name", columns="concept", values="n_sig_05").loc[TASK_NAMES, concepts]
        x_tick_labels, acc_map = _format_tcav_x_labels(sub, concepts, concept_map, cav_acc_gate, is_5fold=True)

        sd_vals = piv_sd.values.astype(float)
        mask_weak = np.zeros_like(sd_vals, dtype=bool)
        for c_idx, c_name in enumerate(concepts):
            if acc_map.get(c_name, 0.0) < cav_acc_gate:
                mask_weak[:, c_idx] = True

        im = ax.imshow(np.ma.masked_where(mask_weak, sd_vals), cmap=cmap, vmin=0.0, vmax=0.20, aspect="auto")
        n_rows, n_cols = sd_vals.shape
        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
        ax.tick_params(which="minor", bottom=False, left=False)

        for split_y in (5.5, 7.5):
            ax.axhline(split_y, color="#2B2D42", linewidth=2.0, zorder=5)

        for c_idx, c_name in enumerate(concepts):
            if acc_map.get(c_name, 0.0) < cav_acc_gate:
                rect = patches.Rectangle(
                    (c_idx - 0.5, -0.5), 1.0, n_rows,
                    facecolor="#ECEFF1", edgecolor="#B0BEC5",
                    hatch="///", linewidth=0.9, zorder=3, alpha=0.88,
                )
                ax.add_patch(rect)
                for r in range(n_rows):
                    ax.text(c_idx, r, "N/A", ha="center", va="center", color="#607D8B", fontsize=8.3, fontweight="bold", zorder=4)
            else:
                for r in range(n_rows):
                    sd = float(sd_vals[r, c_idx])
                    k = int(piv_nsig.values[r, c_idx])
                    txt_color = "white" if sd >= 0.13 else "#1A1A1A"
                    ax.text(c_idx, r - 0.14, f"±{sd:.3f}", ha="center", va="center", color=txt_color, fontsize=8.3, fontweight="bold" if sd <= 0.05 else "normal", zorder=4)
                    ax.text(c_idx, r + 0.22, f"({k}/{n_folds_total} sig)", ha="center", va="center", color=txt_color, fontsize=6.9, alpha=0.90, zorder=4)

        ax.set_xticklabels(x_tick_labels, fontsize=8.1, fontweight="bold", rotation=0, ha="center", linespacing=1.22)
        ax.tick_params(axis="x", pad=6)
        for tick_lbl, c_name in zip(ax.get_xticklabels(), concepts):
            if acc_map.get(c_name, 0.0) < cav_acc_gate:
                tick_lbl.set_color("#607D8B")
        ax.set_title(layer_titles.get(layer, layer), fontsize=12.0, fontweight="bold", pad=12, color="#1F2421")

        if panel_idx == 0:
            ax.set_yticklabels(y_labels, fontsize=9.4, fontweight="bold", color="#212529")
            ax.tick_params(axis="y", pad=5)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", left=False)

    cbar = fig.colorbar(im, cax=cax, extend="max")
    cbar.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20])
    if is_zh:
        cbar.set_ticklabels(["0.00 (極穩)", "0.05", "0.10", "0.15", "≥0.20"])
        cbar.set_label("5-Fold 跨折標準差 (Inter-Fold SD)", fontsize=10.0, fontweight="bold", labelpad=10)
        fig.suptitle(f"v4.3 ({n_folds_total}-Fold) — TCAV 跨折穩定性與顯著一致性檢驗", fontsize=14.0, fontweight="bold", y=0.955, color="#111111")
        subtitle = "色階代表 5 折間標準差（越淺越穩，SD ≤ 0.05 以粗體標示）；括號為同向達 BH-FDR q < 0.05 之 Fold 數"
    else:
        cbar.set_ticklabels(["0.00 (Stable)", "0.05", "0.10", "0.15", "≥0.20"])
        cbar.set_label("Inter-Fold Standard Deviation (SD)", fontsize=10.0, fontweight="bold", labelpad=10)
        fig.suptitle(f"v4.3 ({n_folds_total}-Fold) — Inter-Fold Stability & Consensus Reproducibility", fontsize=14.0, fontweight="bold", y=0.955, color="#111111")
        subtitle = "Color encodes inter-fold SD across 5 folds (lighter = more consistent; bold denotes SD ≤ 0.05). Parentheses indicate direction-consistent BH-FDR q < 0.05 folds."
    fig.text(0.535, 0.905, subtitle, ha="center", va="center", fontsize=9.5, color="#495057")
    return fig


def plot_tcav_cav_acc_comparison(df: pd.DataFrame, cav_acc_gate: float = 0.60, lang: str = None):
    """繪製各臨床概念於融合前 (h_ecg_global) 與融合後 (h_fused) 之 CAV 線性可分準確率對比圖（支援 5-Fold ±SD 誤差線與中英切換）。"""
    is_zh = ((lang if lang is not None else get_lang()) == "zh")
    is_5fold = _is_5fold_summary_df(df)
    concepts = [c for c in TCAV_CONCEPT_ORDER if c in df["concept"].unique()]
    val_col = "cav_acc_mean" if is_5fold else "cav_acc"
    acc_piv = df.pivot_table(index="concept", columns="layer", values=val_col, aggfunc="first").reindex(concepts)
    sd_piv = (
        df.pivot_table(index="concept", columns="layer", values="cav_acc_sd", aggfunc="first").reindex(concepts)
        if is_5fold else None
    )

    x = np.arange(len(concepts))
    fig, ax = plt.subplots(figsize=(12.2, 4.2), facecolor="white")
    has_pre = "h_ecg_global" in acc_piv.columns
    has_post = "h_fused" in acc_piv.columns

    if has_pre and has_post:
        w = 0.35
        yerr_pre = (sd_piv["h_ecg_global"].values * 100.0) if sd_piv is not None else None
        yerr_post = (sd_piv["h_fused"].values * 100.0) if sd_piv is not None else None
        b1 = ax.bar(
            x - w / 2, acc_piv["h_ecg_global"] * 100.0, yerr=yerr_pre, capsize=3,
            width=w, color=COLOR_SLATE, alpha=0.85,
            label="融合前純 ECG (h_ecg_global)" if is_zh else "Pre-Fusion ECG (h_ecg_global)",
        )
        b2 = ax.bar(
            x + w / 2, acc_piv["h_fused"] * 100.0, yerr=yerr_post, capsize=3,
            width=w, color=COLOR_GREEN, alpha=0.92,
            label="融合後多模態 (h_fused)" if is_zh else "Post-Fusion Multimodal (h_fused)",
        )
        for bars, err_arr in ((b1, yerr_pre), (b2, yerr_post)):
            for idx_b, bar in enumerate(bars):
                h = bar.get_height()
                if np.isfinite(h):
                    pad = (float(err_arr[idx_b]) if err_arr is not None and np.isfinite(err_arr[idx_b]) else 0.0) + 1.4
                    lbl = f"{h:.1f}±{err_arr[idx_b]:.1f}%" if (is_5fold and err_arr is not None) else f"{h:.1f}%"
                    ax.text(bar.get_x() + bar.get_width() / 2, h + pad, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    else:
        col = acc_piv.columns[0]
        yerr_c = (sd_piv[col].values * 100.0) if sd_piv is not None else None
        bars = ax.bar(x, acc_piv[col] * 100.0, yerr=yerr_c, capsize=3, width=0.48, color=COLOR_SLATE, alpha=0.88, label=col)
        for idx_b, bar in enumerate(bars):
            h = bar.get_height()
            if np.isfinite(h):
                pad = (float(yerr_c[idx_b]) if yerr_c is not None and np.isfinite(yerr_c[idx_b]) else 0.0) + 1.4
                ax.text(bar.get_x() + bar.get_width() / 2, h + pad, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.axhline(
        cav_acc_gate * 100.0, color=COLOR_RED, linestyle="--", linewidth=1.5,
        label=f"CAV 有效門檻 ({cav_acc_gate*100:.0f}%)" if is_zh else f"CAV Validity Gate ({cav_acc_gate*100:.0f}%)",
    )
    ax.axhline(50.0, color=COLOR_MUTED_GRAY, linestyle=":", linewidth=1.2, label="隨機基準線 (50%)" if is_zh else "Chance Baseline (50%)")

    concept_tbl = TCAV_CONCEPT_LABELS_ZH if is_zh else TCAV_CONCEPT_LABELS_EN
    short_labels = [concept_tbl.get(c, c).split("\n")[0] for c in concepts]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 116)
    ax.set_ylabel("CAV 驗證準確率 (%)" if is_zh else "CAV Validation Accuracy (%)", fontweight="bold")
    if is_zh:
        title_str = "5-Fold 各臨床概念線性可分性變化 (Mean ± SD%，CAV Accuracy Gate 驗證)" if is_5fold else "各臨床概念線性可分性變化 (CAV Accuracy Gate 驗證)"
    else:
        title_str = "5-Fold Linear Separability by Clinical Concept (Mean ± SD%, CAV Gate)" if is_5fold else "Linear Separability by Clinical Concept (CAV Accuracy Gate)"
    ax.set_title(title_str, fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    plt.tight_layout()
    return fig


def render_tcav_dashboard_v43(tcav_dir: Path):
    """Tab 4: v4.3 雙層 TCAV 5-Fold 概念可解釋性視覺化與醫師白話驗證面板（完整雙語版）。"""
    st.subheader(tr(
        "👓 全局概念可解釋性驗證 (v4.3 5-Fold TCAV：融合前 ECG vs. 融合後多模態)",
        "👓 Global Concept Interpretability (v4.3 5-Fold TCAV: Pre-Fusion ECG vs. Post-Fusion Multimodal)",
    ))
    st.caption(tr(
        "透過 Testing with Concept Activation Vectors (Kim et al., 2018) 跨 5 折量化 15 項惡化任務對臨床概念之方向敏感度，"
        "驗證「純 ECG 老化表型」「休克解耦」「假影不變性」「統一尺度創傷特徵」與「高齡 DNR 紀錄偏誤」。",
        "Quantifies directional sensitivity of all 15 deterioration tasks to clinical concepts across 5 folds via TCAV (Kim et al., 2018), "
        "validating ECG aging phenotypes, shock decoupling, artifact invariance, unified-scale trauma features, and elderly DNR bias.",
    ))

    csv_files = discover_tcav_csv_files(tcav_dir)
    if len(csv_files) == 0:
        st.info(tr(
            f"ℹ️ 尚未在 `{tcav_dir}` 找到 v4.3 TCAV 分析結果檔 (`*5fold_dual_layer_summary.csv` 或 `*dual_layer_results.csv`)。\n\n"
            "請先執行 `python run_tcav_v4_3_5fold.py` 產出 5-Fold 雙層 TCAV 結果 CSV 後，點擊側邊欄「🔄 重載最新權重」即可顯示。",
            f"ℹ️ No v4.3 TCAV result files (`*5fold_dual_layer_summary.csv` or `*dual_layer_results.csv`) found in `{tcav_dir}`.\n\n"
            "Please run `python run_tcav_v4_3_5fold.py` first, then click '🔄 Reload Weights' in the sidebar.",
        ))
        return

    col_c1, col_c2, col_c3 = st.columns([1.8, 1.2, 1.1])
    with col_c1:
        selected_csv = _synced_selectbox(
            tr("選擇 TCAV 結果檔（預設優先 5-Fold 彙整版）", "Select TCAV Result CSV (5-Fold Summary Preferred)"),
            options=csv_files,
            state_key="v43_tcav_csv_sel",
            format_func=lambda p: f"⭐ {p.name}" if "5fold_dual_layer_summary" in p.name else p.name,
            default=csv_files[0],
        )
    with col_c2:
        cav_acc_gate = st.slider(
            tr("CAV Accuracy Gate 遮蔽門檻", "CAV Accuracy Gate Threshold"),
            min_value=0.50, max_value=0.80, value=0.60, step=0.05,
            help=tr(
                "線性分類器驗證準確率低於此門檻之概念（如接近 50% 的肢體假影）將自動以斜線 N/A 遮蔽，防止偽顯著誤讀。",
                "Concepts with linear CAV validation accuracy below this threshold (e.g., ~50% limb artifacts) are hatched and masked as N/A.",
            ),
            key="v43_tcav_gate",
        )
    with col_c3:
        tcav_lang = _synced_radio(
            tr("圖表語系", "Figure Language"),
            options=["zh", "en"],
            state_key="v43_tcav_lang",
            format_func=lambda x: tr("繁體中文（簡報）", "繁體中文 (Slides)") if x == "zh" else tr("English（論文）", "English (Paper)"),
            default=get_lang(),
            horizontal=True,
        )

    df_tcav = load_tcav_csv(str(selected_csv), round(selected_csv.stat().st_mtime, 2))
    is_5fold = _is_5fold_summary_df(df_tcav)
    has_fused = "h_fused" in df_tcav["layer"].unique()
    has_pre = "h_ecg_global" in df_tcav["layer"].unique()

    with st.expander(tr("📋 核心概念定義與臨床意義（六大概念來源說明）", "📋 Concept Definitions & Clinical Sources (6 Concepts)"), expanded=False):
        st.markdown(tr(
            """
            * **💓 Tachycardia（心搏過速）**：來源自急診首次心率（`HR ≥ 100 bpm` vs. `60–90 bpm`）；反映交感神經代償、發燒、疼痛或早期循環壓力之心搏加速狀態。
            * **👴 Elderly（高齡族群）**：來源自人口學年齡（`Age ≥ 75 歲` vs. `≤ 50 歲`）；反映高齡生理儲備下降，以及臨床常見之 DNR／保守治療決策背景。
            * **📉 Shock Index（休克指數）**：來源自首次心率與收縮壓之衍生比值（`SI = HR / SBP ≥ 0.90` vs. `≤ 0.70`）；用於早期偵測隱性休克與血行動力學灌流不足。
            * **💉 SI ⊥ HR（正交化純灌流休克）**：由休克指數概念向量透過 Gram-Schmidt 正交化扣除心搏過速方向所得；用以區隔獨立於心率之外的純低血壓／低灌流訊號。
            * **🩹 Trauma（急性創傷）**：來源自急診診斷碼對應之創傷標記（NTDS ICD 定義，`is_trauma = 1` vs. `0`）；用於區分急性外傷與內科急症之病程與分流需求。
            * **🛡️ Limb Artifact（肢體電極假影）**：來源自對乾淨 12 導程 ECG 合成注入之單極肢體貼片晃動與肌電干擾（對照原始乾淨波形）；作為負控制概念，檢驗模型對救護車顛簸假影之抗干擾能力。
            """,
            """
            * **💓 Tachycardia**: Derived from first ED heart rate (`HR ≥ 100 bpm` vs. `60–90 bpm`); reflects sympathetic compensation, fever, pain, or early circulatory stress.
            * **👴 Elderly**: Derived from patient age (`Age ≥ 75 yrs` vs. `≤ 50 yrs`); reflects reduced physiological reserve and common DNR / conservative-care documentation patterns.
            * **📉 Shock Index**: Derived ratio of heart rate to systolic BP (`SI = HR / SBP ≥ 0.90` vs. `≤ 0.70`); screens for occult shock and hemodynamic hypoperfusion.
            * **💉 SI ⊥ HR (Orthogonalized Perfusion Shock)**: Obtained via Gram-Schmidt orthogonalization removing the tachycardia direction from Shock Index, isolating pure low-BP / hypoperfusion signal.
            * **🩹 Acute Trauma**: Derived from NTDS ICD-based ED trauma flag (`is_trauma = 1` vs. `0`); distinguishes acute traumatic injury from medical emergencies.
            * **🛡️ Limb Artifact**: Synthetically injected unipolar limb-electrode motion & EMG interference vs. clean 12-lead ECGs; serves as a negative control for ambulance motion invariance.
            """,
        ))

    if is_5fold:
        col_o1, col_o2 = st.columns([1.2, 1.5])
        with col_o1:
            tcav_view_mode = _synced_radio(
                tr("顯示圖表類型", "Heatmap Type"),
                options=["mean_heatmap", "stability_heatmap"],
                state_key="v43_tcav_view_mode",
                format_func=lambda x: tr("📊 5-Fold 平均敏感度熱力圖", "📊 5-Fold Mean Sensitivity") if x == "mean_heatmap" else tr("📐 5-Fold 跨折穩定性熱力圖 (SD)", "📐 5-Fold Inter-Fold Stability (SD)"),
                default="mean_heatmap",
                horizontal=True,
            )
        with col_o2:
            show_sd_in_cell = st.checkbox(
                tr("格內顯示跨折標準差 (±SD)", "Show inter-fold ±SD inside cells"),
                value=True,
                disabled=(tcav_view_mode != "mean_heatmap"),
                key="v43_tcav_show_sd",
            )
    else:
        tcav_view_mode = "mean_heatmap"
        show_sd_in_cell = False

    if is_5fold:
        fold_tag = "5-Fold 集成平均 ± SD" if tcav_lang == "zh" else "5-Fold Ensemble Mean ± SD"
    else:
        m_fold = re.search(r"fold(\d+)", selected_csv.name.lower())
        fold_tag = f"Fold {m_fold.group(1)}" if m_fold else selected_csv.stem.replace("tcav_v4_3_", "")

    if tcav_view_mode == "stability_heatmap" and is_5fold:
        fig_tcav = plot_tcav_stability_figure(df_tcav, lang=tcav_lang, cav_acc_gate=cav_acc_gate)
        dl_name = f"tcav_v4_3_5fold_stability_{tcav_lang}_gate{int(round(cav_acc_gate*100))}.png"
    else:
        fig_tcav = plot_tcav_dual_layer_figure(
            df_tcav, lang=tcav_lang, cav_acc_gate=cav_acc_gate,
            title_suffix=fold_tag, show_sd_in_cell=show_sd_in_cell,
        )
        dl_name = f"tcav_v4_3_dual_layer_{tcav_lang}_gate{int(round(cav_acc_gate*100))}.png"

    st.pyplot(fig_tcav)

    png_buf = io.BytesIO()
    fig_tcav.savefig(png_buf, format="png", dpi=300, facecolor="white")
    png_buf.seek(0)
    st.download_button(
        label=tr("⬇️ 下載高解析度 300 DPI 熱力圖 (PNG)", "⬇️ Download 300 DPI Heatmap (PNG)"),
        data=png_buf,
        file_name=dl_name,
        mime="image/png",
    )
    plt.close(fig_tcav)

    st.divider()

    fig_acc = plot_tcav_cav_acc_comparison(df_tcav, cav_acc_gate=cav_acc_gate, lang=tcav_lang)
    st.pyplot(fig_acc)
    plt.close(fig_acc)

    is_ui_zh = (get_lang() == "zh")
    st.markdown(tr(
        "#### 🩺 給臨床醫師的 8 項核心驗證解讀 (v4.3 5-Fold 跨折實證)",
        "#### 🩺 8 Key Clinical Validation Findings (v4.3 5-Fold Consensus)",
    ))
    clin_interp_rows = (
        [
            (
                "1. 真的懂休克，還是只會看心跳快？",
                "剝離心率之正交軸 <strong>SI ⊥ HR</strong> 於升壓劑達 <strong>0.96±0.03***</strong>、嚴重低血氧 <strong>0.85±0.10***</strong>、強心劑 <strong>0.83±0.09***</strong>（全 5/5 折一致），表現全面強於且穩於未剝離心率之原始 Shock Index。",
                "精準區隔「單純發燒／緊張頻脈」與「低血壓灌流衰竭」，確認模型抓到的是實質血行動力學休克核心。",
                "Allgöwer &amp; Burri (1967);<br>Rady et al. (1994);<br>Kim et al. (2018)",
            ),
            (
                "2. 救護車顛簸假影會造成假警報嗎？",
                "<strong>Limb Artifact</strong> 跨 5 折平均 CAV Acc 僅 <strong>52.4±2.5% → 47.0±1.3%</strong>（全 5 折均未達 60% 線性可分門檻，遮蔽為 N/A）。",
                "經 QRS-Gated DAE v2 降噪後，模型對肢體電極晃動具完整不變性，杜絕救護車假影捷徑學習（Shortcut Learning）。",
                "Geirhos et al. (2020);<br>Kligfield et al. (2007);<br>Chiang et al. (2019)",
            ),
            (
                "3. v4.3 統一尺度後創傷特徵如何作用？",
                "<strong>Trauma</strong> CAV Acc 由融合前 <strong>49.6±1.7%</strong> 躍升至融合後 <strong>80.1±4.3%</strong>（全 5 折 ≥76%）；血管升壓劑呈負向 <strong>0.33±0.16*</strong>，且創傷次群組 Rare PR-AUC 提升至 <strong>0.2658</strong>。",
                "全 5 折穩定吸收創傷情境，能區分急性創傷以止血／輸血優先的處置路徑，與內科敗血性休克仰賴升壓劑之臨床差異。",
                "ACS-COT (NTDS);<br>Rossaint et al. (2023);<br>Singer et al. (2016)",
            ),
            (
                "4. 模型有哪些已知偏誤須防呆？",
                "融合後 <strong>Elderly</strong> 於 1d–365d 死亡率達 <strong>0.91–0.98***</strong>（SD 0.016–0.036），但機械通氣僅 <strong>0.04±0.01***</strong>、升壓劑 <strong>0.21±0.10***</strong>、強心劑 <strong>0.22±0.06***</strong>。",
                "反映急診高齡 DNR／保守治療天花板偏誤；Tab 1 已內建 ≥75 歲防呆提示，臨床應優先參考 24h 複合燈號與死亡率指標。",
                "Attia et al. (2019);<br>Lima et al. (2021);<br>Agniel et al. (2018)",
            ),
            (
                "5. 沒輸入體徵或年齡時，純 ECG 還能看懂什麼？",
                "融合前 <code>h_ecg_global</code> 僅憑 12 導程波形，CAV Acc 即達心搏過速 <strong>83.3±0.9%</strong>、高齡 <strong>80.7±1.1%</strong>、休克指數 <strong>78.8±1.0%</strong>；純 ECG 高齡表徵於心搏停止達 <strong>0.70±0.05*</strong>、1d–365d 死亡率達 <strong>0.75–0.80</strong>（4–5/5 折一致）。",
                "證實救護現場來不及輸入體徵或年齡（Modality Dropout／純 ECG 盲測模式）時，模型仍能直接自心電圖波形擷取電生理老化（ECG-Age）與隱性循環負荷。",
                "Attia et al. (2019);<br>Lima et al. (2021);<br>Neverova et al. (2016)",
            ),
            (
                "6. 多模態融合前後，判斷邏輯出現什麼質變？",
                "跨折共識顯著格數由融合前 <strong>7/60</strong> 躍升至融合後 <strong>29/75</strong>，並出現明確「方向反轉」：高齡於心搏停止由 <strong>0.70* → 0.37**</strong>（Δ=−0.33）、插管由 <strong>0.64 → 0.04***</strong>（Δ=−0.60）；休克軸於升壓／強心由 <strong>0.40–0.42</strong> 翻轉為 <strong>0.83–0.96***</strong>。",
                "純 ECG 反映的是「生物學脆弱度」；經 FiLM 與 Cross-Attention 融合年齡與血壓後，模型才將「生物死亡風險」與「侵入處置偏好／低灌流休克」徹底分離。",
                "Perez et al. (2018);<br>Agniel et al. (2018);<br>Alcaraz &amp; Strodthoff (2024)",
            ),
            (
                "7. 為何危重休克／驟停反對「心跳快」呈強負向？",
                "融合後 <strong>Tachycardia</strong> 在 5 項危重器官衰竭全面呈強負向：心搏停止 <strong>0.06±0.04***</strong>、強心劑 <strong>0.13±0.05***</strong>、ECMO <strong>0.17±0.15***</strong>、升壓劑 <strong>0.17±0.10***</strong>、插管 <strong>0.22±0.17***</strong>；剝離心率為 <strong>SI ⊥ HR</strong> 後敏感度即全面回升（心搏停止 <strong>0.28*** → 0.58</strong>、強心劑 <strong>0.63 → 0.83***</strong>）。",
                "解開熱力圖藍色區域疑惑：模型並非邏輯顛倒，而是捕捉到瀕死心搏過緩、高度房室傳導阻滯、缺氧性緩脈與 β-blocker 抑制下之相對緩脈（Relative Bradycardia）。",
                "Demetriades et al. (1998);<br>Andersen et al. (2019);<br>Rady et al. (1994)",
            ),
            (
                "8. 為何必須 5-Fold 集成，不能只信單一模型？",
                "5 折單折 Test AUC 高度收斂（<strong>0.830–0.838</strong>），核心生理因果軸極穩（<strong>10 格 SD ≤ 0.05</strong>，如高齡死亡率 SD 0.016–0.036、升壓劑 <code>SI ⊥ HR</code> SD 0.025）；但次要非因果關聯仍有 <strong>25/75 格 SD ≥ 0.25</strong>（如心搏過速／休克指數對 ICU 與短期死亡率）。",
                "實證深度學習「欠規格化（Underspecification）」現象：單一 Fold 易在次要特徵出現個別方向偏移，臨床落地必須仰賴 5-Fold 集成與跨折共識濾除單折雜訊。",
                "D&#39;Amour et al. (2022);<br>Lakshminarayanan et al. (2017)",
            ),
        ]
        if is_ui_zh
        else [
            (
                "1. Does it capture true shock or just tachycardia?",
                "Orthogonal <strong>SI ⊥ HR</strong> reaches <strong>0.96±0.03***</strong> (vasopressors), <strong>0.85±0.10***</strong> (severe hypoxemia), and <strong>0.83±0.09***</strong> (inotropes) across 5/5 folds—consistently stronger and steadier than raw Shock Index.",
                "Distinguishes benign fever/anxiety tachycardia from true hypotensive hypoperfusion, confirming hemodynamic shock representation.",
                "Allgöwer &amp; Burri (1967);<br>Rady et al. (1994);<br>Kim et al. (2018)",
            ),
            (
                "2. Can ambulance limb artifacts trigger false alarms?",
                "<strong>Limb Artifact</strong> mean CAV Acc remains <strong>52.4±2.5% → 47.0±1.3%</strong> (below the 60% separability gate in all 5 folds; hatched as N/A).",
                "Following QRS-Gated DAE v2 denoising, the model is invariant to electrode wobble, avoiding shortcut learning from transport vibration.",
                "Geirhos et al. (2020);<br>Kligfield et al. (2007);<br>Chiang et al. (2019)",
            ),
            (
                "3. How does unified-scale trauma act in v4.3?",
                "<strong>Trauma</strong> CAV Acc rises from <strong>49.6±1.7%</strong> pre-fusion to <strong>80.1±4.3%</strong> post-fusion (≥76% across all 5 folds); negative for vasopressors (<strong>0.33±0.16*</strong>), lifting trauma subgroup Rare PR-AUC to <strong>0.2658</strong>.",
                "Consistently absorbs trauma context, separating hemorrhage/transfusion care pathways from medical septic shock vasopressor use.",
                "ACS-COT (NTDS);<br>Rossaint et al. (2023);<br>Singer et al. (2016)",
            ),
            (
                "4. What known biases require guardrails?",
                "Post-fusion <strong>Elderly</strong> reaches <strong>0.91–0.98***</strong> (SD 0.016–0.036) on 1d–365d mortality, yet only <strong>0.04±0.01***</strong> on MV, <strong>0.21±0.10***</strong> on vasopressors, and <strong>0.22±0.06***</strong> on inotropes.",
                "Reflects ED DNR / conservative-care ceiling bias; Tab 1 triggers guardrails for age ≥75 to prioritize 24h composite risk and mortality endpoints.",
                "Attia et al. (2019);<br>Lima et al. (2021);<br>Agniel et al. (2018)",
            ),
            (
                "5. What can pure ECG see without vitals or age?",
                "Pre-fusion <code>h_ecg_global</code> achieves CAV Acc of <strong>83.3±0.9%</strong> (tachycardia), <strong>80.7±1.1%</strong> (elderly), and <strong>78.8±1.0%</strong> (SI); ECG-only elderly scores hit <strong>0.70±0.05*</strong> (arrest) and <strong>0.75–0.80</strong> (mortality, 4–5/5 folds).",
                "Confirms 12-lead waveforms encode electrophysiological aging (ECG-Age) and occult circulatory load when vitals or age are unavailable.",
                "Attia et al. (2019);<br>Lima et al. (2021);<br>Neverova et al. (2016)",
            ),
            (
                "6. How does reasoning shift after fusion?",
                "Consensus-significant cells rise from <strong>7/60 → 29/75</strong> with clear sign reversals: elderly on arrest <strong>0.70* → 0.37**</strong> (Δ=−0.33), MV <strong>0.64 → 0.04***</strong> (Δ=−0.60); shock on vaso/inotropes <strong>0.40–0.42 → 0.83–0.96***</strong>.",
                "Pure ECG reflects biological frailty; fusing age and BP via FiLM and Cross-Attention separates mortality risk from invasive-care preference and hypoperfusion shock.",
                "Perez et al. (2018);<br>Agniel et al. (2018);<br>Alcaraz &amp; Strodthoff (2024)",
            ),
            (
                "7. Why is tachycardia strongly negative in critical collapse?",
                "Post-fusion <strong>Tachycardia</strong> is negative across 5 critical failures: arrest <strong>0.06±0.04***</strong>, inotropes <strong>0.13±0.05***</strong>, ECMO <strong>0.17±0.15***</strong>, vaso <strong>0.17±0.10***</strong>, MV <strong>0.22±0.17***</strong>; orthogonal <strong>SI ⊥ HR</strong> rebounds (arrest <strong>0.28*** → 0.58</strong>, inotropes <strong>0.63 → 0.83***</strong>).",
                "Captures peri-arrest/hypoxic bradycardia, high-grade AV block, and beta-blocker relative bradycardia rather than inverted logic.",
                "Demetriades et al. (1998);<br>Andersen et al. (2019);<br>Rady et al. (1994)",
            ),
            (
                "8. Why require a 5-fold ensemble instead of one fold?",
                "Per-fold Test AUC converges tightly (<strong>0.830–0.838</strong>) with stable core axes (<strong>10 cells SD ≤ 0.05</strong>, e.g., <code>SI ⊥ HR</code> vaso SD 0.025), yet <strong>25/75 cells show SD ≥ 0.25</strong> on secondary associations.",
                "Illustrates model underspecification; clinical deployment should rely on 5-fold ensembles and cross-fold consensus to filter single-fold noise.",
                "D&#39;Amour et al. (2022);<br>Lakshminarayanan et al. (2017)",
            ),
        ]
    )
    td_base = (
        "padding:10px 12px; border-top:1px solid rgba(49,51,63,0.14); "
        "vertical-align:top; word-break:break-word; overflow-wrap:anywhere;"
    )
    rows_html = "".join(
        (
            f'<tr style="background-color:{"rgba(49,51,63,0.025)" if idx_r % 2 == 1 else "transparent"};">'
            f'<td style="{td_base} font-weight:600;">{q}</td>'
            f'<td style="{td_base}">{ev}</td>'
            f'<td style="{td_base}">{imp}</td>'
            f'<td style="{td_base} font-size:0.84rem; color:#555B61;">{ref}</td>'
            "</tr>"
        )
        for idx_r, (q, ev, imp, ref) in enumerate(clin_interp_rows)
    )
    th_style = "padding:10px 12px; font-weight:700; color:#495057; text-align:left;"
    clin_interp_html = (
        '<div style="width:100%; overflow-x:auto; border:1px solid rgba(49,51,63,0.16); border-radius:10px; margin:6px 0 14px 0;">'
        '<table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:0.90rem; line-height:1.55; white-space:normal;">'
        '<colgroup><col style="width:18%;"><col style="width:34%;"><col style="width:30%;"><col style="width:18%;"></colgroup>'
        '<thead><tr style="background-color:rgba(49,51,63,0.05);">'
        f'<th style="{th_style}">{tr("臨床驗證問題", "Clinical Question")}</th>'
        f'<th style="{th_style}">{tr("v4.3 5-Fold 雙層 TCAV 關鍵證據", "v4.3 5-Fold Dual-Layer TCAV Evidence")}</th>'
        f'<th style="{th_style}">{tr("臨床意涵", "Clinical Implication")}</th>'
        f'<th style="{th_style}">{tr("文獻依據 (Reference)", "Reference")}</th>'
        '</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        '</table></div>'
    )
    if hasattr(st, "html"):
        st.html(clin_interp_html)
    else:
        st.markdown(clin_interp_html, unsafe_allow_html=True)

    with st.expander(tr(
        "🔍 展開檢視：各臨床概念 15 項任務融合前後明細 (Pre → Post Δ 與跨折顯著性)",
        "🔍 Expand: 15-Task Pre → Post TCAV Details by Concept & Inter-Fold Significance",
    ), expanded=False):
        avail_concepts = [c for c in TCAV_CONCEPT_ORDER if c in df_tcav["concept"].unique()]
        c_lbl_tbl = TCAV_CONCEPT_LABELS_ZH if is_ui_zh else TCAV_CONCEPT_LABELS_EN
        t_lbl_tbl = TCAV_TASK_LABELS_ZH if is_ui_zh else TCAV_TASK_LABELS_EN
        picked_c = _synced_selectbox(
            tr("篩選臨床概念", "Filter Clinical Concept"),
            options=avail_concepts,
            state_key="v43_tcav_detail_concept",
            format_func=lambda c: f"{c} — {c_lbl_tbl.get(c, c).replace(chr(10), ' ')}",
        )
        sub_c = df_tcav[df_tcav["concept"] == picked_c].copy()
        if has_pre and has_fused:
            p_pre = sub_c[sub_c["layer"] == "h_ecg_global"].set_index("task_name")
            p_post = sub_c[sub_c["layer"] == "h_fused"].set_index("task_name")
            rows_det = []
            c_task = tr("任務", "Task")
            c_src = tr("評估來源", "Eval Cohort")
            c_pre_t = tr("融合前 TCAV (5F)", "Pre-Fusion TCAV (5F)")
            c_pre_sig = tr("融合前顯著折數", "Pre Sig Folds")
            c_post_t = tr("融合後 TCAV (5F)", "Post-Fusion TCAV (5F)")
            c_post_sig = tr("融合後顯著折數", "Post Sig Folds")
            c_delta = tr("融合前後 Δ", "Δ (Post−Pre)")
            c_pre_s = tr("融合前 TCAV", "Pre-Fusion TCAV")
            c_pre_q = tr("融合前 FDR q", "Pre FDR q")
            c_post_s = tr("融合後 TCAV", "Post-Fusion TCAV")
            c_post_q = tr("融合後 FDR q", "Post FDR q")
            for t_nm in TASK_NAMES:
                r_pre = p_pre.loc[t_nm]
                r_post = p_post.loc[t_nm]
                if is_5fold:
                    n_f = int(r_post.get("n_folds", 5))
                    rows_det.append({
                        c_task: t_lbl_tbl.get(t_nm, t_nm),
                        c_src: f"{r_post['eval_source']} (n={int(r_post.get('n_eval', 0))})",
                        c_pre_t: f"{r_pre['tcav_mean']:.2f} ± {r_pre['tcav_sd_interfold']:.2f} {r_pre.get('consensus_stars', '')}".strip(),
                        c_pre_sig: f"{int(r_pre.get('n_sig_05', 0))}/{n_f}",
                        c_post_t: f"{r_post['tcav_mean']:.2f} ± {r_post['tcav_sd_interfold']:.2f} {r_post.get('consensus_stars', '')}".strip(),
                        c_post_sig: f"{int(r_post.get('n_sig_05', 0))}/{n_f}",
                        c_delta: float(r_post["tcav_mean"] - r_pre["tcav_mean"]),
                    })
                else:
                    rows_det.append({
                        c_task: t_lbl_tbl.get(t_nm, t_nm),
                        c_src: f"{r_post['eval_source']} (n={int(r_post['n_eval'])})",
                        c_pre_s: f"{r_pre['tcav_mean']:.2f} ± {r_pre['tcav_std']:.2f}",
                        c_pre_q: r_pre["fdr_q"],
                        c_post_s: f"{r_post['tcav_mean']:.2f} ± {r_post['tcav_std']:.2f}",
                        c_post_q: r_post["fdr_q"],
                        c_delta: float(r_post["tcav_mean"] - r_pre["tcav_mean"]),
                    })
            det_df = pd.DataFrame(rows_det)
            fmt_dict = {c_delta: "{:+.2f}"} if is_5fold else {c_pre_q: "{:.2e}", c_post_q: "{:.2e}", c_delta: "{:+.2f}"}
            st.dataframe(det_df.style.format(fmt_dict), width="stretch", hide_index=True, height=560)
        else:
            st.dataframe(sub_c, width="stretch", hide_index=True)



# ==========================================
# 6C. 模態壓力測試、OOF 缺值校正與四模型消融對照面板 (Tab 5 — 精簡整合版)
# ==========================================
STRESS_TASK_LABELS_ZH = {
    "deterioration_severe_hypoxemia": "T01  嚴重低血氧",
    "deterioration_ecmo": "T02  葉克膜 (ECMO)",
    "deterioration_vasopressors": "T03  血管升壓劑",
    "deterioration_inotropes": "T04  強心劑",
    "deterioration_mechanical_ventilation": "T05  機械通氣插管",
    "deterioration_cardiac_arrest": "T06  心搏停止",
    "deterioration_icu_24h": "T07  24h 入住 ICU",
    "deterioration_icu_stay": "T08  住院期間 ICU",
    "deterioration_mortality_1d": "T09  1 日內死亡",
    "deterioration_mortality_7d": "T10  7 日內死亡",
    "deterioration_mortality_28d": "T11  28 日內死亡",
    "deterioration_mortality_90d": "T12  90 日內死亡",
    "deterioration_mortality_180d": "T13  180 日內死亡",
    "deterioration_mortality_365d": "T14  365 日內死亡",
    "deterioration_mortality_stay": "T15  住院期間死亡",
}

STRESS_TASK_LABELS_EN = {
    "deterioration_severe_hypoxemia": "T01  Severe Hypoxemia",
    "deterioration_ecmo": "T02  ECMO",
    "deterioration_vasopressors": "T03  Vasopressors",
    "deterioration_inotropes": "T04  Inotropes",
    "deterioration_mechanical_ventilation": "T05  Mech. Ventilation",
    "deterioration_cardiac_arrest": "T06  Cardiac Arrest",
    "deterioration_icu_24h": "T07  ICU Admission (24h)",
    "deterioration_icu_stay": "T08  ICU Stay (Any)",
    "deterioration_mortality_1d": "T09  Mortality (1-day)",
    "deterioration_mortality_7d": "T10  Mortality (7-day)",
    "deterioration_mortality_28d": "T11  Mortality (28-day)",
    "deterioration_mortality_90d": "T12  Mortality (90-day)",
    "deterioration_mortality_180d": "T13  Mortality (180-day)",
    "deterioration_mortality_365d": "T14  Mortality (365-day)",
    "deterioration_mortality_stay": "T15  In-Hospital Mortality",
}

XGB_BASELINE_FILENAMES = {
    "overview": "baseline_xgb_vs_v4_3_3slices_overview.csv",
    "slice1": "baseline_xgb_vs_v4_3_comparison.csv",
    "slice2": "baseline_xgb_vs_v4_3_complete_vitals.csv",
    "slice3": "baseline_xgb_vs_v4_3_r2_novitals.csv",
}

ABLATION_LC_FILENAMES = {
    "overview": "ablation_full_4models_3slices_overview.csv",
    "slice1": "ablation_late_concat_vs_v4_3_summary.csv",
    "slice2": "ablation_late_concat_vs_v4_3_complete_vitals.csv",
    "slice3": "ablation_late_concat_vs_v4_3_r2_novitals.csv",
}


def discover_stress_test_files(stress_dir: Path, model_dir: Path) -> tuple:
    """自動掃描模態壓力測試摘要 CSV 與 OOF 缺值校正驗證 CSV。"""
    search_dirs = [stress_dir, model_dir, Path(_APP_DIR), Path(".")]
    summary_path, recal_path = None, None
    for d in search_dirs:
        if d is not None and d.exists() and d.is_dir():
            cand_s = d / "v4_3_modality_stress_test_summary.csv"
            if summary_path is None and cand_s.exists():
                summary_path = cand_s
            cand_r = d / "v4_3_novitals_oof_recal_validation.csv"
            if recal_path is None and cand_r.exists():
                recal_path = cand_r
    return summary_path, recal_path


def discover_xgb_baseline_files(baselines_dir: Path = None, model_dir: Path = None, stress_dir: Path = None) -> dict:
    """自動掃描純表格 XGBoost 三切片對照結果 CSV。"""
    cand_dirs = [d for d in (baselines_dir, model_dir, stress_dir, Path(_APP_DIR), Path(".")) if d is not None and d.exists() and d.is_dir()]
    found = {k: None for k in XGB_BASELINE_FILENAMES}
    for k, fname in XGB_BASELINE_FILENAMES.items():
        for d in cand_dirs:
            cand = d / fname
            if cand.exists():
                found[k] = cand
                break
    return found


def discover_ablation_lc_files(
    ablation_dir: Path = None,
    baselines_dir: Path = None,
    model_dir: Path = None,
    stress_dir: Path = None,
) -> dict:
    """自動掃描參數對齊 Late Concatenation 消融實驗 CSV。"""
    cand_dirs = [
        d for d in (
            ablation_dir,
            (model_dir / "ablation_late_concat") if model_dir is not None else None,
            baselines_dir, model_dir, stress_dir, Path(_APP_DIR), Path("."),
        )
        if d is not None and d.exists() and d.is_dir()
    ]
    found = {k: None for k in ABLATION_LC_FILENAMES}
    for k, fname in ABLATION_LC_FILENAMES.items():
        for d in cand_dirs:
            cand = d / fname
            if cand.exists():
                found[k] = cand
                break
    return found


@st.cache_data
def load_stress_csv(csv_path_str: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(csv_path_str)


def _split_tasks_and_macro(df: pd.DataFrame) -> tuple:
    tasks = df[df["task_id"] != "MACRO"].copy()
    if "task_name" in tasks.columns:
        order_map = {t: i for i, t in enumerate(TASK_NAMES)}
        tasks["_ord"] = tasks["task_name"].map(lambda x: order_map.get(x, 99))
        tasks = tasks.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    else:
        tasks = tasks.sort_values("task_id").reset_index(drop=True)
    macro_rows = df[df["task_id"] == "MACRO"]
    macro = macro_rows.iloc[0] if len(macro_rows) > 0 else None
    return tasks, macro


def _bench_val(df: pd.DataFrame, tid: str, col: str) -> float:
    if df is None or col not in df.columns:
        return float("nan")
    sub = df.loc[df["task_id"] == tid, col]
    if len(sub) == 0:
        return float("nan")
    try:
        v = float(sub.iloc[0])
        return v if np.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def plot_stress_test_clinician_figure(df_stress: pd.DataFrame, lang: str = "zh"):
    """繪製雙面板模態壓力測試與 ECG 跨模態主動補位圖（無重疊底置圖例 + 三級操作色帶）。"""
    is_zh = (lang == "zh")
    tasks, macro = _split_tasks_and_macro(df_stress)
    lbl_map = STRESS_TASK_LABELS_ZH if is_zh else STRESS_TASK_LABELS_EN
    y_labels = [lbl_map.get(t, t) for t in tasks["task_name"]]
    has_macro = macro is not None
    if has_macro:
        y_labels.append("全部 15 項任務平均 (MACRO)" if is_zh else "MACRO MEAN (15 Tasks)")

    n_rows = len(y_labels)
    y = np.arange(n_rows)

    def _arr(col):
        vals = tasks[col].values.astype(float)
        return np.append(vals, float(macro[col])) if has_macro else vals

    r0_auc = _arr("R0_Full_auc")
    r2_auc = _arr("R2_No_All_Vitals_auc")
    r3_auc = _arr("R3_ECG_Only_auc")
    r4_auc = _arr("R4_TabOnly_ShufECG_auc")
    r5_auc = _arr("R5_No_Vitals_ShufECG_auc")

    d_full = _arr("delta_ecg_full")
    d_full_lo = _arr("delta_ecg_full_ci_lo")
    d_full_hi = _arr("delta_ecg_full_ci_hi")
    d_vit = _arr("delta_ecg_vital_comp")
    d_vit_lo = _arr("delta_ecg_vital_comp_ci_lo")
    d_vit_hi = _arr("delta_ecg_vital_comp_ci_hi")
    q_vit = np.append(tasks["delta_ecg_vital_comp_fdr_q"].values.astype(float), np.nan) if has_macro else tasks["delta_ecg_vital_comp_fdr_q"].values.astype(float)

    fig = plt.figure(figsize=(16.0, 9.6), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.14, 1.02], wspace=0.07, left=0.17, right=0.975, top=0.845, bottom=0.215)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)

    for ax in (ax1, ax2):
        for yi in NOVITALS_ABSTAIN_INDICES:
            ax.axhspan(yi - 0.45, yi + 0.45, color="#FDECEC", alpha=0.60, zorder=0)
        for yi in NOVITALS_DEGRADED_INDICES:
            ax.axhspan(yi - 0.45, yi + 0.45, color="#FFF6E5", alpha=0.60, zorder=0)
        if has_macro:
            ax.axhspan(n_rows - 1.45, n_rows - 0.50, color="#EEF3F8", alpha=0.90, zorder=0)
        for sep in (5.5, 7.5):
            ax.axhline(sep, color="#495057", lw=1.05, ls="--", zorder=2)
        if has_macro:
            ax.axhline(n_rows - 1.5, color="#495057", lw=1.45, ls="-", zorder=2)

    for i in range(n_rows):
        lw_seg = 3.1 if (has_macro and i == n_rows - 1) else 2.1
        ax1.plot([r5_auc[i], r2_auc[i]], [y[i], y[i]], color="#2A9D8F", lw=lw_seg, alpha=0.68, zorder=3)
        ax1.plot([r2_auc[i], r0_auc[i]], [y[i], y[i]], color="#1D3557", lw=lw_seg, alpha=0.88, zorder=3)

    m_r0 = float(macro["R0_Full_auc"]) if has_macro else float(np.mean(r0_auc))
    m_r2 = float(macro["R2_No_All_Vitals_auc"]) if has_macro else float(np.mean(r2_auc))
    m_r3 = float(macro["R3_ECG_Only_auc"]) if has_macro else float(np.mean(r3_auc))
    m_r4 = float(macro["R4_TabOnly_ShufECG_auc"]) if has_macro else float(np.mean(r4_auc))
    m_r5 = float(macro["R5_No_Vitals_ShufECG_auc"]) if has_macro else float(np.mean(r5_auc))

    ax1.scatter(r5_auc, y, s=55, color="#6C757D", marker="x", lw=1.6, zorder=4,
                label=f"R5 缺體徵＋打亂ECG (平均 {m_r5:.3f})" if is_zh else f"R5: No Vitals + Shuffled ECG (Macro {m_r5:.3f})")
    ax1.scatter(r4_auc, y, s=52, color="#E9C46A", edgecolor="#7F5539", marker="D", lw=0.8, zorder=5,
                label=f"R4 僅表格＋打亂ECG (平均 {m_r4:.3f})" if is_zh else f"R4: Tabular Only + Shuffled ECG (Macro {m_r4:.3f})")
    ax1.scatter(r3_auc, y, s=54, color=COLOR_GREEN, edgecolor="#2D4739", marker="^", lw=0.8, zorder=5,
                label=f"R3 純 12 導程 ECG (平均 {m_r3:.3f})" if is_zh else f"R3: Pure 12-Lead ECG Only (Macro {m_r3:.3f})")
    ax1.scatter(r2_auc, y, s=66, color="#2A9D8F", edgecolor="#14524B", marker="s", lw=0.9, zorder=6,
                label=f"R2 缺全生命徵象＋真實ECG (平均 {m_r2:.3f})" if is_zh else f"R2: No All Vitals + Real ECG (Macro {m_r2:.3f})")
    ax1.scatter(r0_auc, y, s=74, color="#1D3557", edgecolor="white", marker="o", lw=0.9, zorder=7,
                label=f"R0 完整多模態基準 (平均 {m_r0:.3f})" if is_zh else f"R0: Full Multimodal Baseline (Macro {m_r0:.3f})")

    if has_macro:
        ax1.text(r0_auc[-1] + 0.010, n_rows - 1, f"{r0_auc[-1]:.3f}", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#1D3557")
        ax1.text(r5_auc[-1] - 0.010, n_rows - 1, f"{r5_auc[-1]:.3f}", va="center", ha="right", fontsize=8.6, fontweight="bold", color="#495057")

    ax1.set_xlim(0.50, 0.995)
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=9.2, fontweight="bold", color="#212529")
    ax1.invert_yaxis()
    ax1.set_xlabel("獨立測試集判別力 ROC-AUC" if is_zh else "Hold-out Test ROC-AUC", fontsize=10.2, fontweight="bold")
    ax1.set_title("A. 不同缺值情境下的模型判別力對比" if is_zh else "(A) Discrimination Across Modality Ablation Regimes",
                  fontsize=11.6, fontweight="bold", pad=12, color="#1F2421")
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.098), ncol=2, fontsize=8.1, frameon=True, facecolor="#FAFAFA", edgecolor="#CED4DA")

    ax2.axvline(0.0, color="#6C757D", ls="--", lw=1.0, zorder=2)
    dy = 0.17
    m_df = float(macro["delta_ecg_full"]) if has_macro else float(np.mean(d_full))
    m_dv = float(macro["delta_ecg_vital_comp"]) if has_macro else float(np.mean(d_vit))

    ax2.errorbar(
        d_full, y - dy,
        xerr=[np.maximum(0, d_full - d_full_lo), np.maximum(0, d_full_hi - d_full)],
        fmt="o", color=COLOR_SLATE, ecolor=COLOR_SLATE, elinewidth=1.4, capsize=2.8, markersize=5.4, zorder=5,
        label=f"完整資料下 ECG 增益 (R0−R4，平均 +{m_df:.3f})" if is_zh else rf"$\Delta$AUC$_{{\mathrm{{ECG}}|\mathrm{{Full}}}}$ (R0 $-$ R4; Macro +{m_df:.3f})",
    )
    ax2.errorbar(
        d_vit, y + dy,
        xerr=[np.maximum(0, d_vit - d_vit_lo), np.maximum(0, d_vit_hi - d_vit)],
        fmt="s", color=COLOR_RED, ecolor=COLOR_RED, elinewidth=1.6, capsize=2.8, markersize=5.8, zorder=6,
        label=f"缺體徵下 ECG 邊際增益 (R2−R5，平均 +{m_dv:.3f})" if is_zh else rf"$\Delta$AUC$_{{\mathrm{{ECG}}|\mathrm{{NoVitals}}}}$ (R2 $-$ R5; Macro +{m_dv:.3f})",
    )

    for i in range(n_rows):
        if has_macro and i == n_rows - 1:
            ax2.text(d_vit_hi[i] + 0.009, y[i] + dy, f"+{d_vit[i]:.3f}", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#9B2226")
            ax2.text(d_full_hi[i] + 0.009, y[i] - dy, f"+{d_full[i]:.3f}", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#1D3557")
        else:
            qv = q_vit[i]
            star = "***" if qv < 0.005 else ("*" if qv < 0.05 else " ns")
            ax2.text(
                d_vit_hi[i] + 0.009, y[i] + dy, f"+{d_vit[i]:.3f}{star}",
                va="center", ha="left", fontsize=8.0,
                fontweight="bold" if qv < 0.05 else "normal",
                color="#9B2226" if qv < 0.05 else "#6C757D",
            )

    ax2.set_xlim(-0.07, 0.455)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", left=False)
    ax2.set_xlabel("配對 Bootstrap ΔROC-AUC (95% 信賴區間，1,000 次重抽)" if is_zh else r"Paired Bootstrap $\Delta$ROC-AUC (95% CI, 1,000 Resamples)",
                   fontsize=10.2, fontweight="bold")
    ax2.set_title("B. 12 導程 ECG 邊際貢獻（完整輸入 vs. 缺體徵）" if is_zh else "(B) ECG Marginal Gain & Cross-Modal Compensation",
                  fontsize=11.6, fontweight="bold", pad=12, color="#1F2421")
    ax2.grid(axis="x", linestyle=":", alpha=0.55)

    tier_patches = [
        patches.Patch(facecolor="#FDECEC", edgecolor=COLOR_RED, lw=0.7,
                      label="第三級：缺值棄權 (T01 低血氧、T02 ECMO)" if is_zh else "Tier 3: Abstain (T01, T02)"),
        patches.Patch(facecolor="#FFF6E5", edgecolor=COLOR_YELLOW, lw=0.7,
                      label="第二級：血壓敏感降級 (T03/T04/T07/T08)" if is_zh else "Tier 2: BP-Degraded (T03, T04, T07, T08)"),
        patches.Patch(facecolor="white", edgecolor=COLOR_GREEN, lw=0.7,
                      label="第一級：低降幅任務 (其餘 9 項)" if is_zh else "Tier 1: Low-Drop ECG Backup (9 tasks)"),
    ]
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(handles=h2 + tier_patches, loc="upper center", bbox_to_anchor=(0.50, -0.098), ncol=2,
               fontsize=8.0, frameon=True, facecolor="#FAFAFA", edgecolor="#CED4DA")

    n_sig14 = int(np.sum(tasks["delta_ecg_vital_comp_fdr_q"].values < 0.05))
    if is_zh:
        fig.suptitle("v4.3 院前缺值模態壓力測試與 12 導程 ECG 邊際貢獻 (獨立測試集 N = 25,896)",
                     fontsize=13.8, fontweight="bold", y=0.955, color="#111111")
        sub_txt = f"BH-FDR 校正顯著性 (R2 vs. R5 缺體徵 ECG 增益)：*** q < 0.005，* q < 0.05（共 {n_sig14}/15 項達顯著），ns = 未達顯著 (T02 ECMO, n=29)"
    else:
        fig.suptitle("Pre-Hospital Modality Stress Test & Cross-Modal ECG Compensation in v4.3 (Hold-out Test, N = 25,896)",
                     fontsize=13.8, fontweight="bold", y=0.955, color="#111111")
        sub_txt = f"BH-FDR adjusted significance (R2 vs. R5): *** q < 0.005, * q < 0.05 ({n_sig14}/15 tasks significant), ns = not significant (T02 ECMO, n = 29)"
    fig.text(0.56, 0.908, sub_txt, ha="center", va="center", fontsize=9.2, color="#495057")
    return fig


def plot_novitals_recal_clinician_figure(df_recal: pd.DataFrame, lang: str = "zh", view_mode: str = "dca_and_ratio"):
    """繪製 OOF 缺值截距校正成效圖（提供「校準倍率 + DCA 臨床淨效益」或「ECE 誤差對比」雙視角）。"""
    is_zh = (lang == "zh")
    tasks, macro = _split_tasks_and_macro(df_recal)
    has_macro = macro is not None
    x16 = np.arange(16 if has_macro else 15)
    x_short = [f"T{i+1:02d}" for i in range(15)] + (["平均" if is_zh else "MAC"] if has_macro else [])

    def _arr(col):
        vals = tasks[col].values.astype(float)
        return np.append(vals, float(macro[col])) if has_macro else vals

    if view_mode == "ece_compare":
        fig, axC = plt.subplots(figsize=(14.8, 5.2), facecolor="white")
        w = 0.27
        ece_bef = _arr("R2_before_ece") * 100.0
        ece_2p = _arr("R2_2param_ece") * 100.0
        ece_1p = _arr("R2_after_ece") * 100.0
        m_bef = float(macro["R2_before_ece"]) * 100.0 if has_macro else float(np.mean(ece_bef))
        m_2p = float(macro["R2_2param_ece"]) * 100.0 if has_macro else float(np.mean(ece_2p))
        m_1p = float(macro["R2_after_ece"]) * 100.0 if has_macro else float(np.mean(ece_1p))
        drop_pct = (1.0 - m_1p / max(m_bef, 1e-8)) * 100.0

        if has_macro:
            axC.axvline(14.5, color="#6C757D", ls="-", lw=1.0, zorder=1)
        axC.bar(x16 - w, ece_bef, width=w, color="#E76F51", alpha=0.86,
                label=f"R2 校正前 (平均 {m_bef:.2f}%)" if is_zh else f"R2 Before Recal (Macro {m_bef:.2f}%)")
        axC.bar(x16, ece_2p, width=w, color="#E9C46A", alpha=0.90,
                label=f"R2＋雙參數 OOF (平均 {m_2p:.2f}%)" if is_zh else f"R2 + 2-Param OOF (Macro {m_2p:.2f}%)")
        axC.bar(x16 + w, ece_1p, width=w, color="#2A9D8F", alpha=0.96,
                label=f"R2＋單參數固定 T 截距校正 (平均 {m_1p:.2f}%，降 {drop_pct:.1f}%)" if is_zh else f"R2 + 1-Param Fixed-T OOF (Macro {m_1p:.2f}%, −{drop_pct:.1f}%)")
        if has_macro:
            axC.annotate(
                f"{m_bef:.2f}% → {m_1p:.2f}%\n(−{drop_pct:.1f}%)",
                xy=(15 + w, ece_1p[-1] + 0.02), xytext=(14.95, 0.90),
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1B6B61",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F5E9", edgecolor="#2A9D8F", lw=0.85),
                arrowprops=dict(arrowstyle="->", color="#1B6B61", lw=0.95),
            )
        axC.set_xticks(x16)
        axC.set_xticklabels(x_short, fontsize=8.6, fontweight="bold")
        axC.set_xlim(-0.7, len(x16) - 0.2)
        axC.set_ylim(0, max(1.70, float(np.nanmax(ece_bef)) * 1.18))
        axC.set_ylabel("預期校準誤差 ECE (%) — 越低越準" if is_zh else "Expected Calibration Error, ECE (%)", fontsize=9.8, fontweight="bold")
        axC.set_title(
            "獨立測試集校準誤差 (ECE)：校正前 vs. 雙參數 vs. 單參數固定 T 截距校正"
            if is_zh else "Hold-out Test ECE: Uncalibrated vs. 2-Parameter vs. Fixed-T 1-Parameter Recalibration",
            fontsize=11.5, fontweight="bold", pad=10,
        )
        axC.grid(axis="y", linestyle=":", alpha=0.55)
        axC.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white")
        plt.tight_layout()
        return fig

    fig, (axB, axD) = plt.subplots(1, 2, figsize=(15.6, 5.8), gridspec_kw={"width_ratios": [1.12, 1.0]}, facecolor="white")

    r0_rat = _arr("R0_ratio_prev")
    bef_rat = _arr("R2_before_ratio_prev")
    aft_rat = _arr("R2_after_ratio_prev")

    axB.axhspan(0.90, 1.10, color="#E8F5E9", alpha=0.65, zorder=0,
                label="理想 ±10% 校準帶" if is_zh else "Ideal ±10% Calibration Band")
    axB.axhline(1.0, color="#2A9D8F", ls="--", lw=1.2, zorder=1)
    if has_macro:
        axB.axvline(14.5, color="#6C757D", ls="-", lw=1.0, zorder=1)
    for i in range(len(x16)):
        axB.plot([x16[i], x16[i]], [bef_rat[i], aft_rat[i]], color="#ADB5BD", lw=1.6, zorder=2)

    m_r0r = float(macro["R0_ratio_prev"]) if has_macro else float(np.mean(r0_rat))
    m_bfr = float(macro["R2_before_ratio_prev"]) if has_macro else float(np.mean(bef_rat))
    m_afr = float(macro["R2_after_ratio_prev"]) if has_macro else float(np.mean(aft_rat))

    axB.scatter(x16, bef_rat, s=60, color=COLOR_RED, marker="^", zorder=4,
                label=f"R2 校正前 (平均 {m_bfr:.2f}x)" if is_zh else f"R2 Before Recal (Macro {m_bfr:.2f}x)")
    axB.scatter(x16, r0_rat, s=54, color="#1D3557", marker="o", facecolors="none", lw=1.4, zorder=5,
                label=f"R0 完整基準 (平均 {m_r0r:.2f}x)" if is_zh else f"R0 Full Reference (Macro {m_r0r:.2f}x)")
    axB.scatter(x16, aft_rat, s=56, color="#2A9D8F", marker="s", edgecolor="white", lw=0.6, zorder=6,
                label=f"R2＋OOF 截距校正 (平均 {m_afr:.2f}x)" if is_zh else f"R2 + OOF Intercept Recal (Macro {m_afr:.2f}x)")

    axB.annotate(f"{bef_rat[3]:.2f}x→{aft_rat[3]:.2f}x", xy=(3, bef_rat[3]), xytext=(1.2, min(1.90, bef_rat[3] + 0.11)),
                 fontsize=7.9, fontweight="bold", color="#9B2226", arrowprops=dict(arrowstyle="->", color="#9B2226", lw=0.85))
    axB.annotate(f"{bef_rat[5]:.2f}x→{aft_rat[5]:.2f}x", xy=(5, bef_rat[5]), xytext=(5.7, min(1.88, bef_rat[5] + 0.11)),
                 fontsize=7.9, fontweight="bold", color="#9B2226", arrowprops=dict(arrowstyle="->", color="#9B2226", lw=0.85))

    axB.set_xticks(x16)
    axB.set_xticklabels(x_short, fontsize=8.3, fontweight="bold")
    axB.set_ylim(0.70, 1.98)
    axB.set_ylabel("平均預測機率 / 真實發生率 (Pred/True)" if is_zh else "Pred / True Prevalence Ratio", fontsize=9.6, fontweight="bold")
    axB.set_title("A. 平均預測機率／真實盛行率比值（1.0x 為理想對齊）" if is_zh else "(A) Calibration-in-the-Large Before vs. After Recalibration",
                  fontsize=11.0, fontweight="bold", pad=10)
    axB.grid(axis="y", linestyle=":", alpha=0.55)
    axB.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    sel_idx = [2, 3, 4, 5, 8]
    sel_names = (
        ["T03 升壓劑\n(紅線 6.7%)", "T04 強心劑\n(紅線 4.0%)", "T05 插管\n(紅線 16.7%)", "T06 心搏停止\n(紅線 5.0%)", "T09 1日死亡\n(紅線 5.0%)"]
        if is_zh
        else ["T03 Vaso\n($p_t$=6.7%)", "T04 Inotr\n($p_t$=4.0%)", "T05 MV\n($p_t$=16.7%)", "T06 Arrest\n($p_t$=5.0%)", "T09 M1d\n($p_t$=5.0%)"]
    )
    nb_r0 = [float(tasks.loc[i, "R0_dca_nb_1000"]) for i in sel_idx]
    nb_bef = [float(tasks.loc[i, "R2_before_dca_nb_1000"]) for i in sel_idx]
    nb_aft = [float(tasks.loc[i, "R2_after_dca_nb_1000"]) for i in sel_idx]
    fp_pct = [
        (float(tasks.loc[i, "R2_after_dca_fp"]) - float(tasks.loc[i, "R2_before_dca_fp"])) / max(1.0, float(tasks.loc[i, "R2_before_dca_fp"])) * 100.0
        for i in sel_idx
    ]

    xd = np.arange(len(sel_idx))
    wd = 0.25
    axD.bar(xd - wd, nb_r0, width=wd, color="#1D3557", alpha=0.88, label="R0 完整多模態" if is_zh else "R0 Full Multimodal")
    axD.bar(xd, nb_bef, width=wd, color="#E76F51", alpha=0.88, label="R2 校正前" if is_zh else "R2 Before Recal")
    axD.bar(xd + wd, nb_aft, width=wd, color="#2A9D8F", alpha=0.96, label="R2＋OOF 截距校正" if is_zh else "R2 + OOF Intercept Recal")
    axD.axhline(0.0, color="#333333", lw=1.0)

    for j in range(len(sel_idx)):
        top_y = max(nb_r0[j], nb_bef[j], nb_aft[j])
        axD.text(xd[j] + wd + 0.02, nb_aft[j] + 0.16, f"{nb_aft[j]:+.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1B6B61")
        axD.text(xd[j], (nb_bef[j] - 0.18) if nb_bef[j] < 0 else (nb_bef[j] + 0.16),
                 f"{nb_bef[j]:+.2f}", ha="center", va="top" if nb_bef[j] < 0 else "bottom", fontsize=7.4, color="#9B2226")
        badge_lbl = f"假陽性 {fp_pct[j]:.0f}%" if is_zh else f"FP {fp_pct[j]:.0f}%"
        axD.text(xd[j] + 0.08, top_y + (0.88 if j != 2 else 0.72), badge_lbl,
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1D3557",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#EEF3F8", edgecolor="#A8DADC", lw=0.7))

    axD.set_xticks(xd)
    axD.set_xticklabels(sel_names, fontsize=8.5, fontweight="bold")
    axD.set_ylim(-0.95, max(10.3, max(nb_r0) * 1.24))
    axD.set_ylabel("DCA 臨床淨效益（每千名病患）" if is_zh else "DCA Net Benefit per 1,000 Patients", fontsize=9.6, fontweight="bold")
    axD.set_title("B. 固定 DCA 紅線之臨床淨效益與假陽性變化" if is_zh else "(B) Fixed-Threshold DCA Net Benefit & False-Positive Change",
                  fontsize=11.0, fontweight="bold", pad=10)
    axD.grid(axis="y", linestyle=":", alpha=0.55)
    axD.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout()
    return fig


def plot_4model_three_slices_figure(
    xgb_dfs: dict,
    abl_dfs: dict,
    lang: str = "zh",
):
    """
    3-Panel 四模型 × 三切片總覽圖（Morandi 配色）:
      (A) 15 任務 Macro ROC-AUC (XGB_NoNaN / XGB_NativeNaN / Late Concat / v4.3)
      (B) 24h 核心急重症複合終點 ROC-AUC (4 模型)
      (C) 15-bin Adaptive ECE 機率校準誤差對比 (Macro ECE 與 24h Comp ECE — 凸顯 v4.3 較 Late Concat 校準優勢)
    """
    is_zh = (lang == "zh")
    has_xgb = (xgb_dfs is not None and xgb_dfs.get("s1") is not None)
    has_abl = (abl_dfs is not None and abl_dfs.get("s1") is not None)

    ref_s1 = abl_dfs["s1"] if has_abl else xgb_dfs["s1"]
    ref_s2 = abl_dfs["s2"] if has_abl else xgb_dfs["s2"]
    n_full = int(_bench_val(ref_s1, "MACRO", "n_valid_test")) if np.isfinite(_bench_val(ref_s1, "MACRO", "n_valid_test")) else 25896
    n_comp = int(_bench_val(ref_s2, "MACRO", "n_valid_test")) if np.isfinite(_bench_val(ref_s2, "MACRO", "n_valid_test")) else 14400

    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(17.6, 6.1),
        gridspec_kw={"width_ratios": [1.18, 1.15, 1.10], "wspace": 0.25},
        facecolor="white",
    )

    x_sl = np.arange(3)
    sl_labels = (
        [
            f"Slice 1：全體 R0\n(同母體 N={n_full:,})",
            f"Slice 2：體徵全齊次群組\n(n={n_comp:,}，僅組內比較)",
            f"Slice 3：院前缺體徵 R2\n(同母體 N={n_full:,})",
        ]
        if is_zh
        else [
            f"Slice 1: Full R0\n(Full N={n_full:,})",
            f"Slice 2: Clean Subgroup\n(n={n_comp:,}; Within-Slice)",
            f"Slice 3: No-Vitals R2\n(Full N={n_full:,})",
        ]
    )

    def _s3(dfs, tid, col):
        return [_bench_val(dfs["s1"], tid, col), _bench_val(dfs["s2"], tid, col), _bench_val(dfs["s3"], tid, col)]

    # Build model series dynamically
    series_a, series_b = [], []
    if has_xgb:
        series_a.append((_s3(xgb_dfs, "MACRO", "xgb_nonan_auc"), "#C9A25E", "#7F5539", "XGBoost (中位數 / NoNaN)" if is_zh else "XGBoost (Median / NoNaN)"))
        series_a.append((_s3(xgb_dfs, "MACRO", "xgb_native_auc"), COLOR_GREEN, "#2D4739", "XGBoost (原生NaN / MNAR)" if is_zh else "XGBoost (NativeNaN / MNAR)"))
        series_b.append((_s3(xgb_dfs, "COMP_24H", "xgb_nonan_auc"), "#C9A25E", "#7F5539", "XGBoost (NoNaN)"))
        series_b.append((_s3(xgb_dfs, "COMP_24H", "xgb_native_auc"), COLOR_GREEN, "#2D4739", "XGBoost (NativeNaN)"))
    if has_abl:
        series_a.append((_s3(abl_dfs, "MACRO", "lc_auc"), COLOR_SLATE, "#2B4570", "Late Concat (參數對齊 297.6k)" if is_zh else "Late Concat (Param-Matched)"))
        series_b.append((_s3(abl_dfs, "COMP_24H", "lc_auc"), COLOR_SLATE, "#2B4570", "Late Concat (297.6k)"))

    v43_src = abl_dfs if has_abl else xgb_dfs
    series_a.append((_s3(v43_src, "MACRO", "v43_auc"), "#1D3557", "white", "v4.3 (Cross-Attn＋FiLM 298.0k)" if is_zh else "v4.3 (Cross-Attn + FiLM)"))
    series_b.append((_s3(v43_src, "COMP_24H", "v43_auc"), "#2A9D8F", "white", "v4.3 (Cross-Attn＋FiLM)" if is_zh else "v4.3 (Cross-Attn + FiLM)"))

    n_m = len(series_a)
    w = 0.76 / n_m
    offsets = np.linspace(-0.5 * (n_m - 1) * w, 0.5 * (n_m - 1) * w, n_m)

    for ax_sub in (axA, axB, axC):
        ax_sub.axvspan(0.52, 1.48, color="#F1F5F2", alpha=0.72, zorder=0)
        ax_sub.axvline(0.52, color="#ADB5BD", ls="--", lw=0.9, zorder=1)
        ax_sub.axvline(1.48, color="#ADB5BD", ls="--", lw=0.9, zorder=1)

    for (vals, fc, ec, lbl), off in zip(series_a, offsets):
        bars = axA.bar(x_sl + off, vals, width=w * 0.94, color=fc, alpha=0.92, edgecolor=ec, lw=0.65, label=lbl, zorder=3)
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                axA.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    all_a = [v for vs, _, _, _ in series_a for v in vs if np.isfinite(v)]
    axA.set_xticks(x_sl)
    axA.set_xticklabels(sl_labels, fontsize=7.8, fontweight="bold")
    axA.set_ylim(max(0.55, min(all_a) - 0.06), min(0.98, max(all_a) + 0.055))
    axA.set_ylabel("15 項任務平均 ROC-AUC" if is_zh else "Macro ROC-AUC (15 Tasks)", fontsize=9.3, fontweight="bold")
    axA.set_title("A. 三切片 15 任務 Macro ROC-AUC" if is_zh else "(A) Macro ROC-AUC Across 3 Slices", fontsize=10.6, fontweight="bold", pad=10)
    axA.grid(axis="y", ls=":", alpha=0.5)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=2, fontsize=7.2, frameon=True, facecolor="#FAFAFA", edgecolor="#CED4DA")

    for (vals, fc, ec, lbl), off in zip(series_b, offsets):
        bars = axB.bar(x_sl + off, vals, width=w * 0.94, color=fc, alpha=0.92, edgecolor=ec, lw=0.65, label=lbl, zorder=3)
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                axB.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    all_b = [v for vs, _, _, _ in series_b for v in vs if np.isfinite(v)]
    axB.set_xticks(x_sl)
    axB.set_xticklabels(sl_labels, fontsize=7.8, fontweight="bold")
    axB.set_ylim(max(0.55, min(all_b) - 0.06), min(0.98, max(all_b) + 0.055))
    axB.set_ylabel("24h 複合急重症 ROC-AUC (8 項)" if is_zh else "24h Core Composite ROC-AUC (8 Tasks)", fontsize=9.3, fontweight="bold")
    axB.set_title("B. 三切片 24h 核心急重症複合終點" if is_zh else "(B) 24h Acute Composite Across 3 Slices", fontsize=10.6, fontweight="bold", pad=10)
    axB.grid(axis="y", ls=":", alpha=0.5)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=2, fontsize=7.2, frameon=True, facecolor="#FAFAFA", edgecolor="#CED4DA")

    # Panel C: Calibration ECE (%) across 3 slices (24h Composite ECE & Macro ECE — highlights v4.3's calibration edge over LC & XGB)
    ece_series = []
    if has_xgb:
        ece_series.append((
            [v * 100.0 for v in _s3(xgb_dfs, "COMP_24H", "xgb_native_ece")],
            COLOR_GREEN, "#2D4739", "XGBoost NativeNaN (24h Comp)" if is_zh else "XGB NativeNaN (Comp)",
        ))
    if has_abl:
        ece_series.append((
            [v * 100.0 for v in _s3(abl_dfs, "COMP_24H", "lc_ece")],
            COLOR_SLATE, "#2B4570", "Late Concat (24h Comp)" if is_zh else "Late Concat (Comp)",
        ))
    ece_series.append((
        [v * 100.0 for v in _s3(v43_src, "COMP_24H", "v43_ece")],
        "#2A9D8F", "white", "v4.3 Cross-Attn+FiLM (24h Comp)" if is_zh else "v4.3 (Comp)",
    ))
    n_e = len(ece_series)
    we = 0.72 / n_e
    e_offs = np.linspace(-0.5 * (n_e - 1) * we, 0.5 * (n_e - 1) * we, n_e)
    for (vals, fc, ec, lbl), off in zip(ece_series, e_offs):
        bars = axC.bar(x_sl + off, vals, width=we * 0.92, color=fc, alpha=0.92, edgecolor=ec, lw=0.65, label=lbl, zorder=3)
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                axC.text(b.get_x() + b.get_width() / 2, h + 0.04, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    all_c = [v for vs, _, _, _ in ece_series for v in vs if np.isfinite(v)]
    axC.set_xticks(x_sl)
    axC.set_xticklabels(sl_labels, fontsize=7.8, fontweight="bold")
    axC.set_ylim(0, max(all_c) * 1.24 if all_c else 2.5)
    axC.set_ylabel("24h 複合 15-bin Adaptive ECE (%) — 越低越準" if is_zh else "24h Composite Adaptive ECE (%) — Lower is Better", fontsize=8.9, fontweight="bold")
    if has_abl:
        lc_m_r0 = _bench_val(abl_dfs["s1"], "MACRO", "lc_ece") * 100.0
        v4_m_r0 = _bench_val(abl_dfs["s1"], "MACRO", "v43_ece") * 100.0
        ece_drop_r0 = (1.0 - v4_m_r0 / max(lc_m_r0, 1e-8)) * 100.0
        c_title = (
            f"C. 機率校準誤差 ECE（R0 Macro 降 {ece_drop_r0:.1f}%）"
            if is_zh else f"(C) Calibration ECE (R0 Macro −{ece_drop_r0:.1f}% vs. LC)"
        )
    else:
        c_title = "C. 機率校準誤差 15-bin ECE (%)" if is_zh else "(C) Calibration Error (15-bin ECE %)"
    axC.set_title(c_title, fontsize=10.4, fontweight="bold", pad=10)
    axC.grid(axis="y", ls=":", alpha=0.5)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=1, fontsize=7.4, frameon=True, facecolor="#FAFAFA", edgecolor="#CED4DA")

    if is_zh:
        fig.suptitle("四模型 × 三切片同基準驗證：純表格 XGBoost、參數對齊 Late Concat vs. v4.3 多模態系統",
                     fontsize=13.4, fontweight="bold", y=0.975, color="#111111")
        sub_txt = "Slice 1 與 Slice 3 同為 N=25,896 可跨情境對照；綠底 Slice 2 (n=14,400) 樣本數與嚴重度光譜不同，僅供組內四模型橫向比較，不跨切片比 AUROC"
    else:
        fig.suptitle("Four-Model × Three-Slice Same-Benchmark Audit: XGBoost, Param-Matched Late Concat & v4.3",
                     fontsize=13.4, fontweight="bold", y=0.975, color="#111111")
        sub_txt = "Slices 1 & 3 share the full cohort (N=25,896); shaded Slice 2 (n=14,400) differs in sample size & severity spectrum—compare models strictly within Slice 2"
    fig.text(0.5, 0.918, sub_txt, ha="center", va="center", fontsize=8.6, color="#495057")
    fig.subplots_adjust(left=0.052, right=0.982, top=0.84, bottom=0.255, wspace=0.25)
    return fig


def plot_4model_r2_mnar_dca_figure(
    xgb_s3: pd.DataFrame,
    abl_s3: pd.DataFrame,
    v43_r2_uncal_t06_ratio: float = np.nan,
    v43_r2_uncal_t06_fp: float = np.nan,
    lang: str = "zh",
):
    """
    2-Panel R2 缺體徵臨床決策與跨架構 MNAR 校準總覽:
      (A) 關鍵急重症與 24h 複合之 DCA 臨床淨效益 (XGB_NativeNaN vs. Late Concat+OOF vs. v4.3+OOF)
      (B) T06 心搏停止 MNAR 膨脹與假陽性對比 (XGB NoN/Nat → LC 未校/OOF → v4.3 未校/OOF)
    """
    is_zh = (lang == "zh")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16.2, 5.7), gridspec_kw={"width_ratios": [1.28, 1.08]}, facecolor="white")

    sel_ids = ["Task_03", "Task_05", "Task_06", "Task_07", "Task_09", "COMP_24H"]
    sel_lbls = (
        ["T03 升壓劑\n(6.7%)", "T05 插管\n(16.7%)", "T06 驟停\n(5.0%)", "T07 ICU24h\n(33.3%)", "T09 1d死亡\n(5.0%)", "24h 複合\n(33.3%)"]
        if is_zh
        else ["T03 Vaso\n(6.7%)", "T05 MV\n(16.7%)", "T06 Arrest\n(5.0%)", "T07 ICU24h\n(33.3%)", "T09 M1d\n(5.0%)", "24h Comp\n(33.3%)"]
    )
    x = np.arange(len(sel_ids))
    v43_df = abl_s3 if abl_s3 is not None else xgb_s3

    bars_spec = []
    if xgb_s3 is not None:
        bars_spec.append(([_bench_val(xgb_s3, t, "xgb_native_dca_nb1k") for t in sel_ids], COLOR_RED, "#7A1C1C", "XGBoost R2 (NativeNaN)"))
    if abl_s3 is not None:
        bars_spec.append(([_bench_val(abl_s3, t, "lc_dca_nb1k") for t in sel_ids], COLOR_SLATE, "#2B4570", "Late Concat R2 (＋OOF 校正)" if is_zh else "Late Concat R2 (+OOF)"))
    bars_spec.append(([_bench_val(v43_df, t, "v43_dca_nb1k") for t in sel_ids], "#2A9D8F", "white", "v4.3 R2 (＋OOF 校正)" if is_zh else "v4.3 R2 (+OOF)"))

    n_b = len(bars_spec)
    w = 0.76 / n_b
    offs = np.linspace(-0.5 * (n_b - 1) * w, 0.5 * (n_b - 1) * w, n_b)
    all_nb = []
    for (vals, fc, ec, lbl), off in zip(bars_spec, offs):
        axL.bar(x + off, vals, width=w * 0.94, color=fc, alpha=0.92, edgecolor=ec, lw=0.7, label=lbl)
        all_nb.extend([v for v in vals if np.isfinite(v)])
        for j, v in enumerate(vals):
            if np.isfinite(v) and (fc == "#2A9D8F" or v < 0):
                axL.text(x[j] + off, v + (0.45 if v >= 0 else -0.55), f"{v:+.1f}",
                         ha="center", va="bottom" if v >= 0 else "top",
                         fontsize=7.3, fontweight="bold", color="#1B6B61" if v >= 0 else "#9B2226")
    axL.axhline(0.0, color="#333333", lw=1.0)
    axL.set_xticks(x)
    axL.set_xticklabels(sel_lbls, fontsize=8.3, fontweight="bold")
    axL.set_ylim(min(-4.2, min(all_nb) - 2.0), max(all_nb) * 1.18 if all_nb else 25.0)
    axL.set_ylabel("DCA 臨床淨效益（每千名病患）" if is_zh else "DCA Net Benefit per 1,000 Patients", fontsize=9.4, fontweight="bold")
    axL.set_title("A. R2 缺體徵固定紅線 DCA 淨效益（負值＝不如不報）" if is_zh else "(A) R2 No-Vitals DCA Net Benefit (<0 = Harmful)", fontsize=10.6, fontweight="bold", pad=10)
    axL.grid(axis="y", ls=":", alpha=0.5)
    axL.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Cross-architecture T06 MNAR Pred/True & FP count in R2
    p_items = []
    if xgb_s3 is not None:
        p_items.append(("XGB R2\nNoNaN", _bench_val(xgb_s3, "Task_06", "xgb_nonan_pred_true"), _bench_val(xgb_s3, "Task_06", "xgb_nonan_dca_fp"), "#C9A25E"))
        p_items.append(("XGB R2\nNative", _bench_val(xgb_s3, "Task_06", "xgb_native_pred_true"), _bench_val(xgb_s3, "Task_06", "xgb_native_dca_fp"), COLOR_RED))
    if abl_s3 is not None:
        if "lc_uncal_pred_true" in abl_s3.columns:
            p_items.append(("LC R2\n未校正" if is_zh else "LC R2\nUncal", _bench_val(abl_s3, "Task_06", "lc_uncal_pred_true"), _bench_val(abl_s3, "Task_06", "lc_uncal_dca_fp"), "#D98A6C"))
        p_items.append(("LC R2\n＋OOF" if is_zh else "LC R2\n+OOF", _bench_val(abl_s3, "Task_06", "lc_pred_true"), _bench_val(abl_s3, "Task_06", "lc_dca_fp"), COLOR_SLATE))
    if np.isfinite(v43_r2_uncal_t06_ratio):
        p_items.append(("v4.3 R2\n未校正" if is_zh else "v4.3 R2\nUncal", v43_r2_uncal_t06_ratio, v43_r2_uncal_t06_fp, "#C46D5E"))
    p_items.append(("v4.3 R2\n＋OOF" if is_zh else "v4.3 R2\n+OOF", _bench_val(v43_df, "Task_06", "v43_pred_true"), _bench_val(v43_df, "Task_06", "v43_dca_fp"), "#2A9D8F"))

    xr = np.arange(len(p_items))
    axR.axhspan(0.90, 1.10, color="#E8F5E9", alpha=0.72, zorder=0, label="理想 ±10% 校準帶 (1.0x)" if is_zh else "Ideal ±10% Band (1.0x)")
    axR.axhline(1.0, color="#2A9D8F", ls="--", lw=1.2, zorder=1)
    rats = [it[1] for it in p_items]
    bars_r = axR.bar(xr, rats, width=0.58, color=[it[3] for it in p_items], alpha=0.92, edgecolor="#495057", lw=0.7, zorder=3)
    for b, (_, rv, fpv, _) in zip(bars_r, p_items):
        if np.isfinite(rv):
            fp_s = f"\n({int(round(fpv)):,} FP)" if np.isfinite(fpv) else ""
            axR.text(
                b.get_x() + b.get_width() / 2, rv + 0.06, f"{rv:.2f}x{fp_s}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1F2421", zorder=6,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.80),
            )
    axR.set_xticks(xr)
    axR.set_xticklabels([it[0] for it in p_items], fontsize=8.0, fontweight="bold")
    axR.set_ylim(0, max([r for r in rats if np.isfinite(r)] + [2.2]) * 1.26)
    axR.set_ylabel("T06 心搏停止 Pred / True 比值（括號為 5% 紅線 FP）" if is_zh else "T06 Cardiac Arrest Pred/True Ratio (FP at 5%)", fontsize=9.1, fontweight="bold")
    axR.set_title("B. 跨架構 R2 MNAR 膨脹與單參數 OOF 校正修復" if is_zh else "(B) Cross-Architecture R2 MNAR Inflation & OOF Recalibration", fontsize=10.4, fontweight="bold", pad=10)
    axR.grid(axis="y", ls=":", alpha=0.5)
    axR.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    plt.tight_layout()
    return fig


def plot_paired_forest_r0_r2(
    df_s1: pd.DataFrame,
    df_s3: pd.DataFrame,
    mode: str = "vs_xgb",
    lang: str = "zh",
):
    """
    2-Panel 配對 Bootstrap ΔROC-AUC 森林圖（左 R0 完整輸入，右 R2 缺體徵壓測）:
      - mode="vs_xgb" : v4.3 − XGBoost NativeNaN (含 NoNaN 參考點)
      - mode="vs_lc"  : v4.3 − Late Concatenation (並於圖右標註 R0 ECE 降幅)
    """
    is_zh = (lang == "zh")
    lbl_map = STRESS_TASK_LABELS_ZH if is_zh else STRESS_TASK_LABELS_EN

    rows1 = df_s1[df_s1["row_type"].isin(["TASK", "MACRO", "COMP24H"])].reset_index(drop=True)
    rows3 = df_s3[df_s3["row_type"].isin(["TASK", "MACRO", "COMP24H"])].reset_index(drop=True)
    y = np.arange(len(rows1))
    labels = []
    for _, r in rows1.iterrows():
        if r["row_type"] == "MACRO":
            labels.append("全部 15 項平均 (MACRO)" if is_zh else "MACRO MEAN (15 Tasks)")
        elif r["row_type"] == "COMP24H":
            labels.append("24h 核心急重症複合 (8)" if is_zh else "24h Core Composite (8)")
        else:
            labels.append(lbl_map.get(r["task_name"], str(r["label_en"])))

    if mode == "vs_xgb":
        d_col, lo_col, hi_col, q_col = "delta_auc_vs_native", "delta_auc_vs_native_lo", "delta_auc_vs_native_hi", "fdr_q_auc_vs_native"
        t_left = "A. Slice 1 全體測試集 (R0)：v4.3 − XGBoost NativeNaN" if is_zh else "(A) Slice 1 Full Test (R0): v4.3 − XGBoost NativeNaN"
        t_right = "B. Slice 3 院前缺體徵 (R2)：v4.3 − XGBoost NativeNaN" if is_zh else "(B) Slice 3 No-Vitals (R2): v4.3 − XGBoost NativeNaN"
        sup = "單任務配對 Bootstrap ΔROC-AUC：v4.3 vs. 純表格 XGBoost（左 R0 / 右 R2）" if is_zh else "Per-Task Paired Bootstrap ΔROC-AUC: v4.3 vs. Pure-Tabular XGBoost (R0 & R2)"
        sub = "1,000 次配對分層重抽 + BH-FDR 校正（*** q < 0.005，* q < 0.05）；R0 12/15 顯著、R2 13/15 顯著" if is_zh else "1,000 paired stratified resamples + BH-FDR (*** q < 0.005, * q < 0.05); 12/15 sig in R0, 13/15 sig in R2"
    else:
        d_col, lo_col, hi_col, q_col = "delta_auc_v43_minus_lc", "delta_auc_ci_lo", "delta_auc_ci_hi", "fdr_q_auc"
        t_left = "A. Slice 1 全體測試集 (R0)：v4.3 − Late Concat" if is_zh else "(A) Slice 1 Full Test (R0): v4.3 − Late Concat"
        t_right = "B. Slice 3 院前缺體徵 (R2)：v4.3 − Late Concat" if is_zh else "(B) Slice 3 No-Vitals (R2): v4.3 − Late Concat"
        sup = "參數對齊架構消融：v4.3 (Cross-Attn＋FiLM) vs. Late Concatenation（左 R0 / 右 R2）" if is_zh else "Param-Matched Fusion Ablation: v4.3 (Cross-Attn+FiLM) vs. Late Concatenation (R0 & R2)"
        lc_ece_r0 = _bench_val(df_s1, "MACRO", "lc_ece") * 100.0
        v4_ece_r0 = _bench_val(df_s1, "MACRO", "v43_ece") * 100.0
        n_ece_win = int(np.sum(df_s1[df_s1["row_type"] == "TASK"]["v43_ece"].values < df_s1[df_s1["row_type"] == "TASK"]["lc_ece"].values))
        sub = (
            f"融合參數對齊 (298.0k vs. 297.6k)：判別力 0/15 達 FDR 顯著差異（統計等效），但 v4.3 於 R0 降低 Macro ECE 25.3% ({lc_ece_r0:.3f}% → {v4_ece_r0:.3f}%，{n_ece_win}/15 項更低)"
            if is_zh else
            f"Matched fusion params (298.0k vs. 297.6k): equivalent ROC-AUC (0/15 FDR sig), while v4.3 cuts R0 Macro ECE by 25.3% ({lc_ece_r0:.3f}% → {v4_ece_r0:.3f}%, lower on {n_ece_win}/15 tasks)"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 9.2), sharey=True, facecolor="white")
    for ax, rdf, ttl in [(ax1, rows1, t_left), (ax2, rows3, t_right)]:
        for sep in (5.5, 7.5, 14.5):
            ax.axhline(sep, color="#495057", ls="--" if sep < 14 else "-", lw=1.1 if sep < 14 else 1.4, alpha=0.8)
        ax.axhspan(14.55, len(rdf) - 0.5, color="#EEF3F8", alpha=0.78, zorder=0)
        ax.axvline(0.0, color="#6C757D", ls="--", lw=1.15, zorder=2)

        d = rdf[d_col].values.astype(float)
        lo = rdf[lo_col].values.astype(float)
        hi = rdf[hi_col].values.astype(float)
        q = rdf[q_col].values.astype(float)

        for i in range(len(rdf)):
            if np.isfinite(d[i]):
                is_sig = (np.isfinite(q[i]) and q[i] < 0.05)
                col = COLOR_RED if (d[i] > 0 and is_sig) else (COLOR_SLATE if (d[i] < 0 and is_sig) else ("#1D3557" if rdf.iloc[i]["row_type"] != "TASK" else "#7A8B99"))
                if np.isfinite(lo[i]) and np.isfinite(hi[i]):
                    ax.errorbar(d[i], y[i], xerr=[[max(0.0, d[i] - lo[i])], [max(0.0, hi[i] - d[i])]],
                                fmt="o", color=col, ecolor=col, elinewidth=1.55, capsize=2.8, markersize=5.8, zorder=5)
                else:
                    ax.scatter([d[i]], [y[i]], color=col, marker="D", s=64, zorder=5)
                star = "***" if (np.isfinite(q[i]) and q[i] < 0.005) else ("*" if is_sig else "")
                xpos = (hi[i] if np.isfinite(hi[i]) else d[i]) + (0.006 if mode == "vs_xgb" else 0.0025)
                fmt_s = f"{d[i]:+.3f}{star}" if mode == "vs_xgb" else f"{d[i]:+.4f}{star}"
                ax.text(xpos, y[i], fmt_s, va="center", ha="left",
                        fontsize=7.8, fontweight="bold" if (star or rdf.iloc[i]["row_type"] != "TASK") else "normal", color=col)

        fin_lo = np.concatenate([lo, d])[np.isfinite(np.concatenate([lo, d]))]
        fin_hi = np.concatenate([hi, d])[np.isfinite(np.concatenate([hi, d]))]
        pad_r = 0.052 if mode == "vs_xgb" else 0.016
        pad_l = 0.015 if mode == "vs_xgb" else 0.008
        ax.set_xlim(min(-0.025 if mode == "vs_xgb" else -0.020, float(np.min(fin_lo)) - pad_l) if len(fin_lo) else -0.03,
                    max(0.05 if mode == "vs_xgb" else 0.025, float(np.max(fin_hi)) + pad_r) if len(fin_hi) else 0.08)
        ax.set_xlabel("配對 Bootstrap ΔROC-AUC (95% CI, 1,000 次重抽)" if is_zh else "Paired Bootstrap ΔROC-AUC (95% CI, 1,000 Resamples)", fontsize=9.8, fontweight="bold")
        ax.set_title(ttl, fontsize=11.0, fontweight="bold", pad=10)
        ax.grid(axis="x", ls=":", alpha=0.55)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax1.invert_yaxis()
    fig.suptitle(sup, fontsize=13.3, fontweight="bold", y=0.962, color="#111111")
    fig.text(0.54, 0.916, sub, ha="center", va="center", fontsize=8.6, color="#495057")
    fig.subplots_adjust(left=0.16, right=0.978, top=0.87, bottom=0.095, wspace=0.07)
    return fig



def _fmt_num(val: float, fmt: str, fallback: str = "-") -> str:
    try:
        v = float(val)
        return format(v, fmt) if np.isfinite(v) else fallback
    except Exception:
        return fallback


def _render_4model_experiment_storyboard(xgb_dfs: dict, abl_dfs: dict, is_ui_zh: bool):
    """在 Tab 5 Section 1 頂部以 Morandi 卡片生動呈現「四位選手 × 三大考場」實驗設計與融合層結構透視。"""
    ref_s1 = abl_dfs["s1"] if (abl_dfs is not None and abl_dfs.get("s1") is not None) else (xgb_dfs["s1"] if xgb_dfs is not None else None)
    ref_s2 = abl_dfs["s2"] if (abl_dfs is not None and abl_dfs.get("s2") is not None) else (xgb_dfs["s2"] if xgb_dfs is not None else None)
    n_full = int(_bench_val(ref_s1, "MACRO", "n_valid_test")) if np.isfinite(_bench_val(ref_s1, "MACRO", "n_valid_test")) else 25896
    n_comp = int(_bench_val(ref_s2, "MACRO", "n_valid_test")) if np.isfinite(_bench_val(ref_s2, "MACRO", "n_valid_test")) else 14400

    if is_ui_zh:
        models_cards = [
            (
                "#C9A25E", "#FCF9F2", "① XGBoost (NoNaN)", "只看檢傷單的保守派",
                "純 <strong>13 維院前表格</strong>＋中位數補值，<strong>沒看心電圖</strong>、不開缺失分支；用來量測「不靠捷徑、只看體徵數字」的底線實力。",
                "輸入：13 維表格｜無 ECG",
            ),
            (
                COLOR_GREEN, "#F3F8F5", "② XGBoost (NativeNaN)", "會讀空白格的流程精算派",
                "同 13 維表格，但允許決策樹<strong>原生走 NaN 分支</strong>（抓「沒填體徵＝急推急救室」MNAR 捷徑）；代表純表格開捷徑的上限。",
                "輸入：13 維表格＋原生 NaN 分支",
            ),
            (
                COLOR_SLATE, "#F2F5FA", "③ Late Concat (297.6k)", "各自濃縮再釘合的雙軌派",
                "吃<strong>完全相同</strong>的 DAE v2 降噪 ECG 與 PLR 表格編碼器，各自壓成 128 維摘要後頭尾拼接（<code>256→768→128</code>）；<strong>融合參數刻意對齊 v4.3（−0.13%）</strong>，專檢驗是否靠疊參數取勝。",
                "融合層：297,600 參數｜靜態拼接",
            ),
            (
                "#1D3557", "#EEF4F7", "④ v4.3 (298.0k)", "帶著體徵當探照燈掃 ECG",
                "相同參數預算，但保留 ECG 時間序列 token：先用血壓／年齡做 <strong>Cross-Attention</strong> 鎖定關鍵心拍，再以 <strong>Bounded FiLM</strong>（<code>0.35·tanh</code>）有界旋鈕微調，穩住機率校準與可解釋性。",
                "融合層：297,984 參數｜風險輔助（非診斷）",
            ),
        ]
        slices_cards = [
            (
                "#1D3557", "🏟️ 考場一｜Slice 1 全體實戰 (R0)", f"同母體 N = {n_full:,}",
                "真實急診原貌（含 24.1% 全缺體徵急搶群）→ 與考場三同母體，檢驗「完整排序力、12 導程波形淨增益與機率校準」。",
            ),
            (
                COLOR_GREEN, "🧼 考場二｜Slice 2 無捷徑純淨子群", f"次群組 n = {n_comp:,} (55.6%)",
                "剔除所有漏填體徵個案（連帶移出 <strong>91.4%</strong> 心搏停止），徹底沒收 MNAR 捷徑 → <strong>樣本數與嚴重度不同，僅做組內四模型橫向比拚，不跨切片比 AUROC</strong>。",
            ),
            (
                COLOR_RED, "🚑 考場三｜Slice 3 救護車剛貼片壓測 (R2)", f"同母體 N = {n_full:,}",
                "在同母體清空全部 6 項體徵模擬「剛貼上貼片、還沒量血壓血氧」→ 檢驗誰會爆發假警報，誰能靠 ECG 頂住並被 OOF 校正救回。",
            ),
        ]
        sec_m_lbl = "🧩 四套同台評比模型（100% 相同 5-Fold 病患切分、同 13 維院前特徵：無 ESI、無抽血趨勢、盲蔽性別種族；皆為風險分層輔助工具，無診斷權限）"
        sec_s_lbl = "🎯 三大臨床考場（考場一與考場三為同母體 N=25,896 主對照；考場二為 n=14,400 純淨次群組，僅於組內橫向對照）"
    else:
        models_cards = [
            (
                "#C9A25E", "#FCF9F2", "① XGBoost (NoNaN)", "Chart-Only Conservative",
                "Pure <strong>13 pre-hospital features</strong> + median imputation, <strong>no ECG</strong> and no explicit missingness splits; sets the shortcut-free tabular floor.",
                "Input: 13d Tabular | No ECG",
            ),
            (
                COLOR_GREEN, "#F3F8F5", "② XGBoost (NativeNaN)", "Workflow-Aware Tree",
                "Same 13 features, but enables <strong>native NaN tree splits</strong> (capturing the 'uncharted vitals = crash bay' MNAR shortcut); represents the shortcut-enabled tabular ceiling.",
                "Input: 13d Tabular + Native NaN",
            ),
            (
                COLOR_SLATE, "#F2F5FA", "③ Late Concat (297.6k)", "Stapled Two-Track Summary",
                "Shares the <strong>exact same</strong> DAE v2 ECG and PLR tabular encoders; compresses each into a 128d summary and staples them (<code>256→768→128</code>) with <strong>matched params (−0.13%)</strong> to rule out capacity inflation.",
                "Fusion: 297,600 params | Static Concat",
            ),
            (
                "#1D3557", "#EEF4F7", "④ v4.3 (298.0k)", "Vitals-Guided ECG Spotlight",
                "Equal parameter budget, but keeps ECG temporal tokens: clinical vitals act as a spotlight via <strong>Cross-Attention</strong>, then apply a <strong>Bounded FiLM</strong> safety dial (<code>0.35·tanh</code>) for sharper calibration &amp; XAI.",
                "Fusion: 297,984 params | Risk Support (Non-Dx)",
            ),
        ]
        slices_cards = [
            (
                "#1D3557", "🏟️ Arena 1 | Slice 1 Full Test (R0)", f"Full N = {n_full:,}",
                "Real-world ED cohort (incl. 24.1% all-6-missing crash arrivals) → same cohort as Arena 3; benchmarks overall discrimination, waveform gain &amp; calibration.",
            ),
            (
                COLOR_GREEN, "🧼 Arena 2 | Slice 2 Complete-6 Vitals", f"Subgroup n = {n_comp:,} (55.6%)",
                "Removes all missing-vital visits (removing <strong>91.4%</strong> of arrests) to strip away MNAR shortcuts → <strong>different N &amp; severity spectrum: compare models strictly within-slice, never vertically against Slices 1/3</strong>.",
            ),
            (
                COLOR_RED, "🚑 Arena 3 | Slice 3 Pre-Measurement EMS (R2)", f"Full N = {n_full:,}",
                "Masks all 6 vitals on the same full cohort to simulate initial lead placement before BP/SpO₂ → exposes false-alarm meltdowns &amp; OOF recalibration recovery.",
            ),
        ]
        sec_m_lbl = "🧩 Four Contender Models (Identical 5-Fold Splits & 13 Pre-Hospital Features: No-ESI, No Lab Trends, Blinded Demographics; Risk-Support Tools Only, Non-Diagnostic)"
        sec_s_lbl = "🎯 Three Clinical Arenas (Arenas 1 & 3 share full N=25,896; Arena 2 is an n=14,400 shortcut-free subgroup compared strictly within-slice)"

    m_html_items = "".join(
        f'<div style="border:1px solid rgba(49,51,63,0.14); border-top:4px solid {bc}; background:{bg}; padding:10px 12px; border-radius:9px; display:flex; flex-direction:column; justify-content:space-between;">'
        f'<div>'
        f'<div style="font-size:0.86rem; font-weight:800; color:{bc};">{title}</div>'
        f'<div style="font-size:0.78rem; font-weight:700; color:#495057; margin:2px 0 6px 0;">「{role}」</div>'
        f'<div style="font-size:0.81rem; color:#2B3033; line-height:1.48;">{desc}</div>'
        f'</div>'
        f'<div style="margin-top:8px; padding-top:6px; border-top:1px dashed rgba(49,51,63,0.16); font-size:0.75rem; font-weight:700; color:#555B61;">{tag}</div>'
        f'</div>'
        for bc, bg, title, role, desc, tag in models_cards
    )
    s_html_items = "".join(
        f'<div style="border:1px solid rgba(49,51,63,0.14); border-left:4px solid {bc}; background:#FAFAF8; padding:9px 12px; border-radius:8px;">'
        f'<div style="display:flex; justify-content:space-between; align-items:baseline; gap:6px; margin-bottom:4px;">'
        f'<span style="font-size:0.84rem; font-weight:800; color:{bc};">{title}</span>'
        f'<span style="font-size:0.75rem; font-weight:700; color:#555B61; background:rgba(49,51,63,0.07); padding:1px 6px; border-radius:10px;">{badge}</span>'
        f'</div>'
        f'<div style="font-size:0.80rem; color:#2B3033; line-height:1.45;">{desc}</div>'
        f'</div>'
        for bc, title, badge, desc in slices_cards
    )

    storyboard_html = (
        f'<div style="font-size:0.85rem; font-weight:700; color:#343A40; margin:2px 0 6px 0;">{sec_m_lbl}</div>'
        f'<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:10px; margin-bottom:11px;">{m_html_items}</div>'
        f'<div style="font-size:0.85rem; font-weight:700; color:#343A40; margin:2px 0 6px 0;">{sec_s_lbl}</div>'
        f'<div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:10px; margin-bottom:10px;">{s_html_items}</div>'
    )
    if hasattr(st, "html"):
        st.html(storyboard_html)
    else:
        st.markdown(storyboard_html, unsafe_allow_html=True)

    with st.expander(tr(
        "🧬 結構透視：Late Concatenation vs. v4.3 (Cross-Attention + Bounded FiLM) 融合層到底差在哪？",
        "🧬 Architecture Peek: Late Concatenation vs. v4.3 (Cross-Attention + Bounded FiLM)",
    ), expanded=False):
        if is_ui_zh:
            arch_html = (
                '<div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:12px; margin:4px 0;">'
                f'<div style="border:1px solid rgba(74,111,165,0.35); border-top:4px solid {COLOR_SLATE}; background:#F6F8FB; padding:12px 14px; border-radius:10px;">'
                f'<div style="font-size:0.93rem; font-weight:800; color:{COLOR_SLATE}; margin-bottom:6px;">🅰️ Late Concatenation（晚期串接｜297,600 參數）</div>'
                '<div style="font-size:0.82rem; color:#495057; margin-bottom:8px;">比喻：波形管線與表格管線<strong>各自關門壓出一張 128 字濃縮紙條</strong>，彼此不互動，最後把兩張紙直接釘在一起送進寬網路算風險分。</div>'
                '<div style="background:white; border:1px solid #DEE2E6; border-radius:8px; padding:9px 11px; font-family:monospace; font-size:0.79rem; line-height:1.58; color:#212529;">'
                'ECG 波形 → DAE v2 + ResSE + 2L-Trans → <strong>h_ecg_global [128]</strong><br>'
                '13 維表格 → PLR + Trauma Emb → <strong>h_clin [128]</strong><br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓ <em>直接頭尾拼接 Concat [256]</em><br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>MLP (256 → 768 → 128)</strong> → h_fused → 15 項任務頭'
                '</div>'
                '<div style="font-size:0.80rem; color:#2B3033; margin-top:8px; line-height:1.48;">'
                '• <strong>優點</strong>：結構單純、排序力極強（R0 AUC <code>0.8413</code> 與 v4.3 等效），證明大幅贏過 XGBoost 的功臣是前端降噪波形管線。<br>'
                '• <strong>限制</strong>：壓成單一向量後失去「依血壓／年齡重讀特定心拍」能力；無約束寬 MLP 較容易放大極端值，使 15-bin ECE 偏高（R0 <code>0.572%</code>）。'
                '</div></div>'
                '<div style="border:1px solid rgba(29,53,87,0.35); border-top:4px solid #1D3557; background:#F1F6F8; padding:12px 14px; border-radius:10px;">'
                '<div style="font-size:0.93rem; font-weight:800; color:#1D3557; margin-bottom:6px;">🅱️ v4.3 Cross-Attention + Bounded FiLM（297,984 參數，僅 +0.13%）</div>'
                '<div style="font-size:0.82rem; color:#495057; margin-bottom:8px;">比喻：先把「休克低血壓／高齡／創傷」當成<strong>探照燈線索</strong>，回頭在 10 秒心電圖裡逐拍聚焦關鍵片段，再用<strong>有刻度的防爆旋鈕（<code>0.35·tanh</code>）</strong>微調各通道音量，避免尾端風險值失控亂飆。</div>'
                '<div style="background:white; border:1px solid #DEE2E6; border-radius:8px; padding:9px 11px; font-family:monospace; font-size:0.79rem; line-height:1.58; color:#212529;">'
                'ECG 時間序列 <strong>ecg_seq [T×128]</strong> ← <strong>Cross-Attn (Q=h_clin)</strong> → h_ecg_pure<br>'
                'h_clin → <strong>Bounded FiLM</strong>：<code>γ, β = 0.35·tanh(·)</code> 調變 h_ecg_pure<br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓ <em>殘差融合 + clin_skip_gate</em><br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>h_fused = h_ecg_pure + gate·h_clin + MLP</strong> → 15 項任務頭'
                '</div>'
                '<div style="font-size:0.80rem; color:#2B3033; margin-top:8px; line-height:1.48;">'
                '• <strong>校準優勢</strong>：<code>0.35·tanh</code> 有界調變抑制極端尾端過度自信，<strong>R0 Macro ECE 降 25.3%（14/15 任務勝）</strong>，24h 複合 ECE 跨三切片降 <strong>20.2%–32.2%</strong>。<br>'
                '• <strong>臨床可解釋性</strong>：原生輸出跨模態時間注意力與 FiLM 調變強度，且純 ECG 時優雅退化（<code>γ=β=0</code>）。'
                '</div></div>'
                '</div>'
            )
        else:
            arch_html = (
                '<div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:12px; margin:4px 0;">'
                f'<div style="border:1px solid rgba(74,111,165,0.35); border-top:4px solid {COLOR_SLATE}; background:#F6F8FB; padding:12px 14px; border-radius:10px;">'
                f'<div style="font-size:0.93rem; font-weight:800; color:{COLOR_SLATE}; margin-bottom:6px;">🅰️ Late Concatenation (297,600 Fusion Params)</div>'
                '<div style="font-size:0.82rem; color:#495057; margin-bottom:8px;">Analogy: Waveform and tabular branches each compress their inputs into a closed-door 128d summary note without talking, then staple both notes together for risk scoring.</div>'
                '<div style="background:white; border:1px solid #DEE2E6; border-radius:8px; padding:9px 11px; font-family:monospace; font-size:0.79rem; line-height:1.58; color:#212529;">'
                'ECG Waveform → DAE v2 + ResSE + 2L-Trans → <strong>h_ecg_global [128]</strong><br>'
                '13d Tabular  → PLR + Trauma Emb → <strong>h_clin [128]</strong><br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓ <em>Concat [256]</em><br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>MLP (256 → 768 → 128)</strong> → h_fused → 15 Task Heads'
                '</div>'
                '<div style="font-size:0.80rem; color:#2B3033; margin-top:8px; line-height:1.48;">'
                '• <strong>Strength</strong>: Matches v4.3 in ranking AUC (R0 <code>0.8413</code>), proving the big jump over XGBoost comes from the denoised 12-lead ECG pipeline itself.<br>'
                '• <strong>Limitation</strong>: Cannot re-attend to ECG beats conditioned on shock/age; unconstrained wide MLP yields higher calibration error (R0 ECE <code>0.572%</code>).'
                '</div></div>'
                '<div style="border:1px solid rgba(29,53,87,0.35); border-top:4px solid #1D3557; background:#F1F6F8; padding:12px 14px; border-radius:10px;">'
                '<div style="font-size:0.93rem; font-weight:800; color:#1D3557; margin-bottom:6px;">🅱️ v4.3 Cross-Attention + Bounded FiLM (297,984 Params, +0.13%)</div>'
                '<div style="font-size:0.82rem; color:#495057; margin-bottom:8px;">Analogy: Uses shock/age/trauma cues as a <strong>spotlight query</strong> to focus on key beats along the 10s ECG, then tunes channel gain with a <strong>bounded safety dial (<code>0.35·tanh</code>)</strong> to keep risk scores calibrated.</div>'
                '<div style="background:white; border:1px solid #DEE2E6; border-radius:8px; padding:9px 11px; font-family:monospace; font-size:0.79rem; line-height:1.58; color:#212529;">'
                'ECG Tokens <strong>ecg_seq [T×128]</strong> ← <strong>Cross-Attn (Q=h_clin)</strong> → h_ecg_pure<br>'
                'h_clin → <strong>Bounded FiLM</strong>: <code>γ, β = 0.35·tanh(·)</code> modulates h_ecg_pure<br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓ <em>Residual Fusion + clin_skip_gate</em><br>'
                '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>h_fused = h_ecg_pure + gate·h_clin + MLP</strong> → 15 Task Heads'
                '</div>'
                '<div style="font-size:0.80rem; color:#2B3033; margin-top:8px; line-height:1.48;">'
                '• <strong>Calibration Edge</strong>: Bounded <code>0.35·tanh</code> dampens tail overconfidence—cutting <strong>R0 Macro ECE by 25.3% (14/15 tasks)</strong> and 24h Composite ECE by <strong>20.2%–32.2%</strong> across all 3 slices.<br>'
                '• <strong>Interpretability</strong>: Native temporal cross-attention weights + graceful zero-modulation fallback in pure-ECG mode.'
                '</div></div>'
                '</div>'
            )
        if hasattr(st, "html"):
            st.html(arch_html)
        else:
            st.markdown(arch_html, unsafe_allow_html=True)


def _render_bench_chart_story_box(
    bench_view: str,
    xgb_dfs: dict,
    abl_dfs: dict,
    is_ui_zh: bool,
    v43_uncal_t06_rat: float = np.nan,
):
    """依據使用者目前選取的對照圖表 (bench_view)，即時產出對應數據的生動臨床讀圖導覽框。"""
    has_xgb = (xgb_dfs is not None and xgb_dfs.get("s1") is not None)
    has_abl = (abl_dfs is not None and abl_dfs.get("s1") is not None)
    ref_s1 = abl_dfs["s1"] if has_abl else (xgb_dfs["s1"] if has_xgb else None)
    ref_s2 = abl_dfs["s2"] if has_abl else (xgb_dfs["s2"] if has_xgb else None)
    ref_s3 = abl_dfs["s3"] if has_abl else (xgb_dfs["s3"] if has_xgb else None)

    accent = "#1D3557"
    bg = "#F4F7FA"
    title = ""
    bullets = []

    if bench_view == "overview_4m":
        accent, bg = "#1D3557", "#F4F7FA"
        v4_r0 = _bench_val(ref_s1, "MACRO", "v43_auc")
        v4_r2 = _bench_val(ref_s3, "MACRO", "v43_auc")
        xn_r0 = _bench_val(xgb_dfs["s1"], "MACRO", "xgb_native_auc") if has_xgb else np.nan
        xn_r2 = _bench_val(xgb_dfs["s3"], "MACRO", "xgb_native_auc") if has_xgb else np.nan
        lc_r0 = _bench_val(abl_dfs["s1"], "MACRO", "lc_auc") if has_abl else np.nan
        t06_x2 = _bench_val(xgb_dfs["s2"], "Task_06", "xgb_native_auc") if has_xgb else np.nan
        t06_42 = _bench_val(ref_s2, "Task_06", "v43_auc")
        lc_e1 = _bench_val(abl_dfs["s1"], "MACRO", "lc_ece") * 100.0 if has_abl else np.nan
        v4_e1 = _bench_val(ref_s1, "MACRO", "v43_ece") * 100.0
        lc_c1 = _bench_val(abl_dfs["s1"], "COMP_24H", "lc_ece") * 100.0 if has_abl else np.nan
        v4_c1 = _bench_val(ref_s1, "COMP_24H", "v43_ece") * 100.0
        lc_c2 = _bench_val(abl_dfs["s2"], "COMP_24H", "lc_ece") * 100.0 if has_abl else np.nan
        v4_c2 = _bench_val(ref_s2, "COMP_24H", "v43_ece") * 100.0
        lc_c3 = _bench_val(abl_dfs["s3"], "COMP_24H", "lc_ece") * 100.0 if has_abl else np.nan
        v4_c3 = _bench_val(ref_s3, "COMP_24H", "v43_ece") * 100.0
        n_ece_w = int(np.sum(abl_dfs["s1"][abl_dfs["s1"]["row_type"] == "TASK"]["v43_ece"].values < abl_dfs["s1"][abl_dfs["s1"]["row_type"] == "TASK"]["lc_ece"].values)) if has_abl else 14
        ece_drop_pct = (1.0 - v4_e1 / max(lc_e1, 1e-8)) * 100.0 if (np.isfinite(v4_e1) and np.isfinite(lc_e1)) else np.nan

        if is_ui_zh:
            title = "🔍 讀圖導覽｜三張圖看懂「波形價值」與「融合架構價值」的精準分工"
            bullets = [
                f"<strong>看 Panel A &amp; B（同切片內判別力階梯）</strong>：在同母體全測試集（N=25,896）中，從純表格 XGBoost（R0 <code>{_fmt_num(xn_r0, '.3f')}</code> → R2 暴跌至 <code>{_fmt_num(xn_r2, '.3f')}</code>）躍升至多模態 Late Concat（<code>{_fmt_num(lc_r0, '.3f')}</code>）與 v4.3（<code>{_fmt_num(v4_r0, '.3f')}</code>，R2 穩守 <code>{_fmt_num(v4_r2, '.3f')}</code>），形成一道清晰斷層——證明大幅領先源自<strong>「降噪 12 導程心電圖管線」</strong>本身。綠底 <strong>Slice 2 (n=14,400)</strong> 樣本數與嚴重度光譜不同，請<strong>僅於該切片內橫向比對四個模型</strong>（組內 T06 心搏停止：v4.3 <code>{_fmt_num(t06_42, '.3f')}</code> vs. XGBoost <code>{_fmt_num(t06_x2, '.3f')}</code>，勿直接拿 Slice 2 跟 Slice 1 跨切片比高低）。",
                f"<strong>看 Panel C（校準誤差才是分水嶺）</strong>：既然 Late Concat 與 v4.3 排序力相當（融合參數也完全對齊），為何還需要 Cross-Attention + Bounded FiLM？答案就在最右圖——<strong>柱子越矮越準</strong>！v4.3 把 24h 複合校準誤差在三個考場全面壓低（R0 <code>{_fmt_num(lc_c1, '.2f')}%→{_fmt_num(v4_c1, '.2f')}%</code>、Slice 2 <code>{_fmt_num(lc_c2, '.2f')}%→{_fmt_num(v4_c2, '.2f')}%</code>、R2 <code>{_fmt_num(lc_c3, '.2f')}%→{_fmt_num(v4_c3, '.2f')}%</code>，降幅 <strong>20%–32%</strong>），15 項任務 Macro ECE 更在 R0 壓低 <strong>{_fmt_num(ece_drop_pct, '.1f')}%</strong>（<code>{_fmt_num(lc_e1, '.2f')}%→{_fmt_num(v4_e1, '.2f')}%</code>，<strong>{n_ece_w}/15 項勝出</strong>）。",
                "<strong>一句話帶走</strong>：12 導程 ECG 讓你「<strong>看得更準（AUC 大躍升）</strong>」，Bounded FiLM 讓你「<strong>報得更穩（校準誤差大降、尾端不亂飆）</strong>」。",
            ]
        else:
            title = "🔍 How to Read This Chart | Separating Waveform Value (Panels A–B) from Fusion Value (Panel C)"
            bullets = [
                f"<strong>Panels A &amp; B (Within-Slice Discrimination Cliff)</strong>: On the full cohort (N=25,896), jumping from pure-tabular XGBoost (R0 <code>{_fmt_num(xn_r0, '.3f')}</code> → R2 <code>{_fmt_num(xn_r2, '.3f')}</code>) to Late Concat (<code>{_fmt_num(lc_r0, '.3f')}</code>) and v4.3 (<code>{_fmt_num(v4_r0, '.3f')}</code>; R2 <code>{_fmt_num(v4_r2, '.3f')}</code>) proves the leap comes from the <strong>denoised 12-lead ECG pipeline</strong>. Shaded <strong>Slice 2 (n=14,400)</strong> differs in sample size &amp; severity spectrum—compare models strictly within Slice 2 (e.g., T06 arrest <code>{_fmt_num(t06_42, '.3f')}</code> vs. XGB <code>{_fmt_num(t06_x2, '.3f')}</code>), never vertically against Slice 1.",
                f"<strong>Panel C (Where Cross-Attn + Bounded FiLM Earns Its Keep)</strong>: At identical parameter count, lower bars mean sharper probabilities. v4.3 cuts 24h Composite ECE by <strong>20%–32%</strong> across every slice (R0 <code>{_fmt_num(lc_c1, '.2f')}%→{_fmt_num(v4_c1, '.2f')}%</code>, Slice 2 <code>{_fmt_num(lc_c2, '.2f')}%→{_fmt_num(v4_c2, '.2f')}%</code>, R2 <code>{_fmt_num(lc_c3, '.2f')}%→{_fmt_num(v4_c3, '.2f')}%</code>) and lowers R0 Macro ECE by <strong>{_fmt_num(ece_drop_pct, '.1f')}%</strong> (lower on <strong>{n_ece_w}/15</strong> tasks).",
                "<strong>Takeaway</strong>: Denoised 12-lead ECG drives the <strong>ranking leap</strong>; Bounded FiLM + Cross-Attention delivers <strong>superior calibration and native temporal XAI</strong> at zero extra parameter cost.",
            ]

    elif bench_view == "r2_mnar_dca":
        accent, bg = COLOR_RED, "#FBF5F4"
        nb_c24_x = _bench_val(xgb_dfs["s3"], "COMP_24H", "xgb_native_dca_nb1k") if has_xgb else np.nan
        nb_c24_4 = _bench_val(ref_s3, "COMP_24H", "v43_dca_nb1k")
        nb_t05_x = _bench_val(xgb_dfs["s3"], "Task_05", "xgb_native_dca_nb1k") if has_xgb else np.nan
        nb_t05_4 = _bench_val(ref_s3, "Task_05", "v43_dca_nb1k")
        nb_t06_x = _bench_val(xgb_dfs["s3"], "Task_06", "xgb_native_dca_nb1k") if has_xgb else np.nan
        nb_t06_4 = _bench_val(ref_s3, "Task_06", "v43_dca_nb1k")
        fp_x_nat = int(round(_bench_val(xgb_dfs["s3"], "Task_06", "xgb_native_dca_fp"))) if has_xgb else 2007
        fp_x_non = int(round(_bench_val(xgb_dfs["s3"], "Task_06", "xgb_nonan_dca_fp"))) if has_xgb else 2003
        pt_x_non = _bench_val(xgb_dfs["s3"], "Task_06", "xgb_nonan_pred_true") if has_xgb else 2.37
        pt_x_nat = _bench_val(xgb_dfs["s3"], "Task_06", "xgb_native_pred_true") if has_xgb else 2.42
        pt_lc_u = _bench_val(abl_dfs["s3"], "Task_06", "lc_uncal_pred_true") if has_abl else 1.81
        fp_lc_u = int(round(_bench_val(abl_dfs["s3"], "Task_06", "lc_uncal_dca_fp"))) if has_abl else 1293
        pt_lc_c = _bench_val(abl_dfs["s3"], "Task_06", "lc_pred_true") if has_abl else 0.90
        fp_lc_c = int(round(_bench_val(abl_dfs["s3"], "Task_06", "lc_dca_fp"))) if has_abl else 628
        pt_43_c = _bench_val(ref_s3, "Task_06", "v43_pred_true")
        fp_43_c = int(round(_bench_val(ref_s3, "Task_06", "v43_dca_fp")))
        u43_s = f"{v43_uncal_t06_rat:.2f}x" if np.isfinite(v43_uncal_t06_rat) else "1.90x"
        fp_drop_vs_x = (1.0 - fp_43_c / max(fp_x_nat, 1)) * 100.0

        if is_ui_zh:
            title = "🔍 讀圖導覽｜救護車剛貼片（還沒量體徵）為何純表格會「警報崩盤」？"
            bullets = [
                f"<strong>看左圖（0 線以下＝幫倒忙）</strong>：DCA 淨效益跌破黑線 <code>0</code> 代表假警報代價已大過抓到的真重症——「還不如完全不要開警報」。在沒量生命徵象時，XGBoost 於 24h 複合（<code>{_fmt_num(nb_c24_x, '+.1f')}</code>）、T05 插管（<code>{_fmt_num(nb_t05_x, '+.1f')}</code>）與 T06 心搏停止（<code>{_fmt_num(nb_t06_x, '+.1f')}</code>）全面轉負；反觀 v4.3 + OOF 穩守 <strong>{_fmt_num(nb_c24_4, '+.1f')} / {_fmt_num(nb_t05_4, '+.1f')} / {_fmt_num(nb_t06_4, '+.1f')}</strong>。",
                f"<strong>看右圖（破解「中位數補值就沒事」迷思）</strong>：很多人以為把 <code>NaN</code> 補成中位數就能關掉缺失捷徑，但請看最左兩根——<code>XGB NoNaN ({_fmt_num(pt_x_non, '.2f')}x, {fp_x_non:,} FP)</code> 竟和開捷徑的 <code>XGB Native ({_fmt_num(pt_x_nat, '.2f')}x, {fp_x_nat:,} FP)</code> 幾乎一樣爆衝！因為決策樹只需兩刀就能鎖定「精準等於中位數的那一群點質量」。",
                f"<strong>看右圖後四根（跨架構 OOF 截距校正一針見效）</strong>：未校正前，Late Concat（<code>{_fmt_num(pt_lc_u, '.2f')}x</code>, {fp_lc_u:,} FP）與 v4.3（<code>{u43_s}</code>）同樣會被隱性 MNAR 拉高；但只要套上零洩漏<strong>單參數 OOF 截距校正</strong>，兩者立刻精準拉回綠色 ±10% 理想帶（<code>{_fmt_num(pt_lc_c, '.2f')}x</code> / <code>{_fmt_num(pt_43_c, '.2f')}x</code>），v4.3 假警報更降至 <strong>{fp_43_c:,}</strong>（較 XGBoost 大減 <strong>{fp_drop_vs_x:.1f}%</strong>，且少於 Late Concat 之 {fp_lc_c:,}）。",
            ]
        else:
            title = "🔍 How to Read This Chart | Why Trees Melt Down Without Vitals & How OOF Recalibration Fixes Both Deep Models"
            bullets = [
                f"<strong>Left Panel (Below 0 = Net Clinical Harm)</strong>: Negative DCA means false alarms outweigh true detections. Without vitals, XGBoost turns harmful on 24h Composite (<code>{_fmt_num(nb_c24_x, '+.1f')}</code>), intubation (<code>{_fmt_num(nb_t05_x, '+.1f')}</code>), and arrest (<code>{_fmt_num(nb_t06_x, '+.1f')}</code>), whereas v4.3 + OOF stays strongly positive (<strong>{_fmt_num(nb_c24_4, '+.1f')} / {_fmt_num(nb_t05_4, '+.1f')} / {_fmt_num(nb_t06_4, '+.1f')}</strong>).",
                f"<strong>Right Panel (Median Imputation Does Not Shield Trees)</strong>: <code>XGB NoNaN ({_fmt_num(pt_x_non, '.2f')}x, {fp_x_non:,} FP)</code> inflates nearly as badly as <code>XGB Native ({_fmt_num(pt_x_nat, '.2f')}x, {fp_x_nat:,} FP)</code> because axis-aligned splits easily isolate the exact median point-mass.",
                f"<strong>Cross-Architecture OOF Fix</strong>: Both Late Concat (<code>{_fmt_num(pt_lc_u, '.2f')}x → {_fmt_num(pt_lc_c, '.2f')}x</code>, {fp_lc_u:,}→{fp_lc_c:,} FP) and v4.3 (<code>{u43_s} → {_fmt_num(pt_43_c, '.2f')}x</code>, <strong>{fp_43_c:,} FP, −{fp_drop_vs_x:.1f}%</strong> vs. XGBoost) snap cleanly into the green ±10% calibration band via the exact same 1-parameter OOF intercept shift.",
            ]

    elif bench_view == "forest_xgb":
        accent, bg = COLOR_GREEN, "#F3F8F5"
        d_t06_r0 = _bench_val(xgb_dfs["s1"], "Task_06", "delta_auc_vs_native")
        d_t06_r2 = _bench_val(xgb_dfs["s3"], "Task_06", "delta_auc_vs_native")
        d_t09_r0 = _bench_val(xgb_dfs["s1"], "Task_09", "delta_auc_vs_native")
        d_t09_r2 = _bench_val(xgb_dfs["s3"], "Task_09", "delta_auc_vs_native")
        d_mac_r0 = _bench_val(xgb_dfs["s1"], "MACRO", "delta_auc_vs_native")
        d_mac_r2 = _bench_val(xgb_dfs["s3"], "MACRO", "delta_auc_vs_native")
        if is_ui_zh:
            title = "🔍 讀圖導覽｜點越往右紅＝12 導程心電圖越不可或缺（v4.3 − XGBoost）"
            bullets = [
                f"<strong>全面右移的壓倒性紅點</strong>：虛線 <code>0.00</code> 代表兩者打平；只要紅點與 95% 信賴區間整條落在虛線右側，就是統計顯著勝出（BH-FDR q &lt; 0.05）。在完整輸入 R0 有 <strong>12/15</strong> 項顯著勝出（平均 <strong>{_fmt_num(d_mac_r0, '+.3f')}</strong>），缺體徵 R2 更擴大到 <strong>13/15</strong> 項顯著（平均 <strong>{_fmt_num(d_mac_r2, '+.3f')}</strong>）。",
                f"<strong>心臟急症與短期死亡率增益最劇烈</strong>：T06 心搏停止（R0 <code>{_fmt_num(d_t06_r0, '+.3f')}</code> → R2 <strong>{_fmt_num(d_t06_r2, '+.3f')}</strong>）與 T09 1 日死亡（R0 <code>{_fmt_num(d_t09_r0, '+.3f')}</code> → R2 <strong>{_fmt_num(d_t09_r2, '+.3f')}</strong>）在右圖大幅向右拉開，直觀體現心電圖對隱性心電不穩定與老化脆弱度的即時偵測力。",
                "<strong>誠實的灰色不顯著邊界</strong>：最上方 <code>T01 嚴重低血氧</code> 與 <code>T02 ECMO</code>（測試集僅 29 例）橫跨 0 線，正好印證生理常識——心電圖不能取代血氧夾，也對應本系統的第三級棄權護欄。",
            ]
        else:
            title = "🔍 How to Read This Forest Plot | Red Dots Right of 0.00 = Statistically Significant ECG Gains"
            bullets = [
                f"<strong>Broad, Consistent Rightward Shift</strong>: Points with 95% CIs strictly right of <code>0.00</code> mark BH-FDR significant wins—<strong>12/15</strong> tasks in R0 (Macro <strong>{_fmt_num(d_mac_r0, '+.3f')}</strong>) expanding to <strong>13/15</strong> in R2 (Macro <strong>{_fmt_num(d_mac_r2, '+.3f')}</strong>).",
                f"<strong>Largest Gains in Collapse &amp; Acute Mortality</strong>: T06 Cardiac Arrest (<code>{_fmt_num(d_t06_r0, '+.3f')} → {_fmt_num(d_t06_r2, '+.3f')}</code>) and T09 1-day Mortality (<code>{_fmt_num(d_t09_r0, '+.3f')} → {_fmt_num(d_t09_r2, '+.3f')}</code>) widen dramatically once vitals are absent.",
                "<strong>Physiologically Honest Gray Dots</strong>: <code>T01 Hypoxemia</code> and ultra-rare <code>T02 ECMO</code> (n=29) cross zero—matching clinical reality that ECG cannot replace pulse oximetry and motivating Tier 3 abstention.",
            ]

    else:  # forest_lc
        accent, bg = COLOR_SLATE, "#F2F5FA"
        d_m1 = _bench_val(abl_dfs["s1"], "MACRO", "delta_auc_v43_minus_lc")
        d_m3 = _bench_val(abl_dfs["s3"], "MACRO", "delta_auc_v43_minus_lc")
        d_c1 = _bench_val(abl_dfs["s1"], "COMP_24H", "delta_auc_v43_minus_lc")
        d_c3 = _bench_val(abl_dfs["s3"], "COMP_24H", "delta_auc_v43_minus_lc")
        lc_e1 = _bench_val(abl_dfs["s1"], "MACRO", "lc_ece") * 100.0
        v4_e1 = _bench_val(abl_dfs["s1"], "MACRO", "v43_ece") * 100.0
        ece_drop_pct = (1.0 - v4_e1 / max(lc_e1, 1e-8)) * 100.0 if (np.isfinite(v4_e1) and np.isfinite(lc_e1)) else np.nan
        n_ece_w = int(np.sum(abl_dfs["s1"][abl_dfs["s1"]["row_type"] == "TASK"]["v43_ece"].values < abl_dfs["s1"][abl_dfs["s1"]["row_type"] == "TASK"]["lc_ece"].values))
        if is_ui_zh:
            title = "🔍 讀圖導覽｜為何「全部灰點緊貼 0.00」反而是關鍵的嚴謹證據？"
            bullets = [
                f"<strong>科學拆解：把「波形功勞」和「融合層功勞」切乾淨</strong>：融合層參數量精準鎖齊後（298.0k vs. 297.6k），兩者在 R0（<code>{_fmt_num(d_m1, '+.4f')}</code>）與 R2（<code>{_fmt_num(d_m3, '+.4f')}</code>）全部 <strong>0/15 項達 FDR 顯著差異</strong>——直接排除「只是多疊參數才變強」的可能，證實真正拉開純表格 XGBoost 差距的是<strong>降噪 12 導程表徵與防捷徑訓練管線</strong>。",
                f"<strong>看不見在 AUC、卻決定臨床警報品質的差異</strong>：在相同排序力下，v4.3 於最關鍵的第一線 <strong>24h 複合急重症</strong>在 R0（<code>{_fmt_num(d_c1, '+.4f')}</code>）與 R2（<code>{_fmt_num(d_c3, '+.4f')}</code>）皆呈一致微幅正向，且將 15-bin Macro ECE 壓低 <strong>{_fmt_num(ece_drop_pct, '.1f')}%</strong>（<code>{_fmt_num(lc_e1, '.3f')}% → {_fmt_num(v4_e1, '.3f')}%</code>，<strong>{n_ece_w}/15 項更低</strong>），同時保留原生時間注意力可解釋性。",
                "<strong>核心結論</strong>：在等參數量條件下，v4.3 呈現「排序力等效、校準全面更優、可解釋性原生內建」，清楚界定跨注意力融合的實質臨床價值。",
            ]
        else:
            title = "🔍 How to Read This Ablation Forest Plot | Why Tight Clustering Around 0.00 Is a Scientific Strength"
            bullets = [
                f"<strong>Clean Attribution of Gains</strong>: With fusion parameters strictly matched (298.0k vs. 297.6k), discrimination is statistically indistinguishable (<strong>0/15 FDR sig</strong>; R0 <code>{_fmt_num(d_m1, '+.4f')}</code>, R2 <code>{_fmt_num(d_m3, '+.4f')}</code>), ruling out parameter-count inflation and attributing the leap over XGBoost to the <strong>denoised ECG pipeline</strong>.",
                f"<strong>Where v4.3 Quietly Wins</strong>: At equal ranking power, v4.3 stays directionally higher on the frontline <strong>24h Acute Composite</strong> (R0 <code>{_fmt_num(d_c1, '+.4f')}</code>, R2 <code>{_fmt_num(d_c3, '+.4f')}</code>), cuts R0 Macro ECE by <strong>{_fmt_num(ece_drop_pct, '.1f')}%</strong> (<code>{_fmt_num(lc_e1, '.3f')}% → {_fmt_num(v4_e1, '.3f')}%</code>, lower on <strong>{n_ece_w}/15</strong> tasks), and preserves native temporal cross-attention XAI.",
                "<strong>Key Takeaway</strong>: Under matched capacity, v4.3 delivers equivalent ranking with superior probability calibration and built-in temporal interpretability.",
            ]

    li_html = "".join(f'<li style="margin-bottom:5px;">{b}</li>' for b in bullets)
    story_box = (
        f'<div style="border:1px solid rgba(49,51,63,0.14); border-left:4px solid {accent}; background:{bg}; '
        f'padding:11px 14px; border-radius:9px; margin:8px 0 6px 0;">'
        f'<div style="font-size:0.89rem; font-weight:800; color:{accent}; margin-bottom:6px;">{title}</div>'
        f'<ul style="margin:0; padding-left:18px; font-size:0.84rem; color:#2B3033; line-height:1.52;">{li_html}</ul>'
        f'</div>'
    )
    if hasattr(st, "html"):
        st.html(story_box)
    else:
        st.markdown(story_box, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _render_tab5_bench_png_cached(
    bench_view: str,
    xgb_s1_sig,
    xgb_s2_sig,
    xgb_s3_sig,
    abl_s1_sig,
    abl_s2_sig,
    abl_s3_sig,
    v43_uncal_t06_rat: float,
    v43_uncal_t06_fp: float,
    lang: str,
) -> bytes:
    """快取渲染 Tab 5 四模型對照圖為 240 DPI PNG bytes，讓頁面與分頁切換完全零重繪、零延遲。"""
    xgb_dfs = None
    if xgb_s1_sig is not None and xgb_s2_sig is not None and xgb_s3_sig is not None:
        xgb_dfs = {
            "s1": pd.read_csv(xgb_s1_sig[0]),
            "s2": pd.read_csv(xgb_s2_sig[0]),
            "s3": pd.read_csv(xgb_s3_sig[0]),
        }
    abl_dfs = None
    if abl_s1_sig is not None and abl_s2_sig is not None and abl_s3_sig is not None:
        abl_dfs = {
            "s1": pd.read_csv(abl_s1_sig[0]),
            "s2": pd.read_csv(abl_s2_sig[0]),
            "s3": pd.read_csv(abl_s3_sig[0]),
        }

    if bench_view == "overview_4m":
        fig = plot_4model_three_slices_figure(xgb_dfs, abl_dfs, lang=lang)
    elif bench_view == "r2_mnar_dca":
        fig = plot_4model_r2_mnar_dca_figure(
            xgb_dfs["s3"] if xgb_dfs is not None else None,
            abl_dfs["s3"] if abl_dfs is not None else None,
            v43_r2_uncal_t06_ratio=v43_uncal_t06_rat,
            v43_r2_uncal_t06_fp=v43_uncal_t06_fp,
            lang=lang,
        )
    elif bench_view == "forest_xgb":
        fig = plot_paired_forest_r0_r2(xgb_dfs["s1"], xgb_dfs["s3"], mode="vs_xgb", lang=lang)
    else:
        fig = plot_paired_forest_r0_r2(abl_dfs["s1"], abl_dfs["s3"], mode="vs_lc", lang=lang)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=240, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def _render_tab5_stress_png_cached(
    st_view: str,
    stress_sig,
    recal_sig,
    lang: str,
) -> bytes:
    """快取渲染 Tab 5 模態壓力測試與 OOF 校正圖為 240 DPI PNG bytes，搭配前端分頁達到零重跑切換。"""
    if st_view == "stress_r0_r5":
        df_s = pd.read_csv(stress_sig[0])
        fig = plot_stress_test_clinician_figure(df_s, lang=lang)
    elif st_view == "oof_dca_ratio":
        df_r = pd.read_csv(recal_sig[0])
        fig = plot_novitals_recal_clinician_figure(df_r, lang=lang, view_mode="dca_and_ratio")
    else:
        df_r = pd.read_csv(recal_sig[0])
        fig = plot_novitals_recal_clinician_figure(df_r, lang=lang, view_mode="ece_compare")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=240, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _render_stress_chart_story_box(
    st_view: str,
    df_stress: pd.DataFrame,
    df_recal: pd.DataFrame,
    is_ui_zh: bool,
):
    """依據 Tab 5 Section 2 各張圖表 (stress_r0_r5 / oof_dca_ratio / oof_ece)，產出對應數據的臨床讀圖導覽框。"""
    tasks_s, macro_s = _split_tasks_and_macro(df_stress) if df_stress is not None else (None, None)
    tasks_r, macro_r = _split_tasks_and_macro(df_recal) if df_recal is not None else (None, None)

    def _s_val(row_or_df, col, idx=None):
        try:
            if row_or_df is None:
                return np.nan
            if idx is not None:
                return float(row_or_df.loc[idx, col])
            return float(row_or_df[col])
        except Exception:
            return np.nan

    accent, bg, title, bullets = "#1D3557", "#F4F7FA", "", []

    if st_view == "stress_r0_r5":
        accent, bg = "#1D3557", "#F4F7FA"
        m_r0 = _s_val(macro_s, "R0_Full_auc")
        m_r2 = _s_val(macro_s, "R2_No_All_Vitals_auc")
        m_r3 = _s_val(macro_s, "R3_ECG_Only_auc")
        m_r5 = _s_val(macro_s, "R5_No_Vitals_ShufECG_auc")
        m_df = _s_val(macro_s, "delta_ecg_full")
        m_dv = _s_val(macro_s, "delta_ecg_vital_comp")
        n_sig14 = int(np.sum(tasks_s["delta_ecg_vital_comp_fdr_q"].values < 0.05)) if tasks_s is not None else 14
        t01_r2 = _s_val(tasks_s, "R2_No_All_Vitals_auc", 0)
        t03_r0 = _s_val(tasks_s, "R0_Full_auc", 2)
        t03_r2 = _s_val(tasks_s, "R2_No_All_Vitals_auc", 2)
        t06_r2 = _s_val(tasks_s, "R2_No_All_Vitals_auc", 5)
        t06_dv = _s_val(tasks_s, "delta_ecg_vital_comp", 5)

        if is_ui_zh:
            title = "🔍 讀圖導覽｜兩張圖看懂「拔掉體徵掉多少」與「心電圖怎麼主動補位」"
            bullets = [
                f"<strong>看 Panel A（彩點＋線段＋三色底紋）</strong>：每列從右到左代表資訊越來越少——深藍圓點 <code>R0 ({_fmt_num(m_r0, '.3f')})</code> 是完整輸入，藍綠方塊 <code>R2 ({_fmt_num(m_r2, '.3f')})</code> 是「剛貼片、還沒量 6 項生命徵象」，灰色 <code>× R5 ({_fmt_num(m_r5, '.3f')})</code> 則是連心電圖也打亂。<strong>深藍短線（R0→R2）越短＝缺體徵越穩</strong>：白底第一級（如 T06 心搏停止仍守 <strong>{_fmt_num(t06_r2, '.3f')}</strong>）幾乎沒掉分；淺黃第二級（如 T03 升壓劑 <code>{_fmt_num(t03_r0, '.3f')}→{_fmt_num(t03_r2, '.3f')}</code>）須催測血壓；粉紅第三級（T01 嚴重低血氧掉至 <code>{_fmt_num(t01_r2, '.3f')}</code>、T02 ECMO 僅 29 例）則誠實蓋牌棄權。",
                f"<strong>看 Panel B（為何紅方塊全面跑到藍圓點右邊？）</strong>：藍圓點是「體徵齊全時，ECG 多幫的幅度（<code>R0−R4</code>，平均 <strong>+{_fmt_num(m_df, '.3f')}</strong>）」；紅方塊是「沒量體徵時，ECG 獨自撐住的幅度（<code>R2−R5</code>，平均躍升至 <strong>+{_fmt_num(m_dv, '.3f')}</strong>，<strong>{n_sig14}/15 項達統計顯著</strong>，T06 驟停更達 <strong>+{_fmt_num(t06_dv, '.3f')}</strong>）」。紅點右移正是<strong>跨模態主動補位</strong>的直接證據——當血壓／血氧還沒到場，12 導程波形會自動接棒。",
                f"<strong>一句話帶走</strong>：就算只剩 12 導程心電圖（<code>R3 {_fmt_num(m_r3, '.3f')}</code>），模型對驟停、插管與死亡率仍具高分流力；但波形取代不了血氧夾與血壓計，務必依三色底紋執行分級防呆。",
            ]
        else:
            title = "🔍 How to Read This Chart | Degradation Without Vitals (Panel A) & Active ECG Backup (Panel B)"
            bullets = [
                f"<strong>Panel A (Dots, Segments &amp; Tier Shading)</strong>: Moving right-to-left removes inputs—navy circle <code>R0 ({_fmt_num(m_r0, '.3f')})</code> is full multimodal, teal square <code>R2 ({_fmt_num(m_r2, '.3f')})</code> masks all 6 vitals, and gray <code>× R5 ({_fmt_num(m_r5, '.3f')})</code> also shuffles ECG. <strong>Shorter navy segments (R0→R2) mean higher resilience</strong>: white Tier 1 tasks (e.g., T06 arrest <strong>{_fmt_num(t06_r2, '.3f')}</strong>) barely move; amber Tier 2 (T03 vasopressors <code>{_fmt_num(t03_r0, '.3f')}→{_fmt_num(t03_r2, '.3f')}</code>) prompt BP measurement; pink Tier 3 (T01 hypoxemia <code>{_fmt_num(t01_r2, '.3f')}</code>, ultra-rare T02 ECMO) abstain honestly.",
                f"<strong>Panel B (Why Red Squares Shift Right of Blue Circles)</strong>: Blue circles show ECG gain with full vitals (<code>R0−R4</code>, Macro <strong>+{_fmt_num(m_df, '.3f')}</strong>), whereas red squares show ECG gain without vitals (<code>R2−R5</code>, jumping to <strong>+{_fmt_num(m_dv, '.3f')}</strong>, <strong>{n_sig14}/15</strong> FDR-significant, T06 <strong>+{_fmt_num(t06_dv, '.3f')}</strong>)—directly verifying <strong>cross-modal ECG compensation</strong>.",
                f"<strong>Takeaway</strong>: Pure 12-lead ECG (<code>R3 {_fmt_num(m_r3, '.3f')}</code>) sustains strong triage ranking for collapse, intubation, and mortality, while 3-tier guardrails enforce pulse oximetry and BP cuff boundaries.",
            ]

    elif st_view == "oof_dca_ratio":
        accent, bg = "#2A9D8F", "#F2F8F7"
        m_bef_r = _s_val(macro_r, "R2_before_ratio_prev")
        m_aft_r = _s_val(macro_r, "R2_after_ratio_prev")
        t04_bef = _s_val(tasks_r, "R2_before_ratio_prev", 3)
        t04_aft = _s_val(tasks_r, "R2_after_ratio_prev", 3)
        t06_bef = _s_val(tasks_r, "R2_before_ratio_prev", 5)
        t06_aft = _s_val(tasks_r, "R2_after_ratio_prev", 5)
        t06_nb_b = _s_val(tasks_r, "R2_before_dca_nb_1000", 5)
        t06_nb_a = _s_val(tasks_r, "R2_after_dca_nb_1000", 5)
        t06_fp_b = _s_val(tasks_r, "R2_before_dca_fp", 5)
        t06_fp_a = _s_val(tasks_r, "R2_after_dca_fp", 5)
        t06_fp_drop = (1.0 - t06_fp_a / max(t06_fp_b, 1.0)) * 100.0 if (np.isfinite(t06_fp_a) and np.isfinite(t06_fp_b)) else np.nan
        t05_fp_b = _s_val(tasks_r, "R2_before_dca_fp", 4)
        t05_fp_a = _s_val(tasks_r, "R2_after_dca_fp", 4)
        t05_fp_drop = (1.0 - t05_fp_a / max(t05_fp_b, 1.0)) * 100.0 if (np.isfinite(t05_fp_a) and np.isfinite(t05_fp_b)) else np.nan
        t09_fp_b = _s_val(tasks_r, "R2_before_dca_fp", 8)
        t09_fp_a = _s_val(tasks_r, "R2_after_dca_fp", 8)
        t09_fp_drop = (1.0 - t09_fp_a / max(t09_fp_b, 1.0)) * 100.0 if (np.isfinite(t09_fp_a) and np.isfinite(t09_fp_b)) else np.nan

        if is_ui_zh:
            title = "🔍 讀圖導覽｜單參數 OOF 截距校正如何把「救護車剛貼片假紅燈」拉回正軌？"
            bullets = [
                f"<strong>看 Panel A（紅三角掉進綠色 ±10% 理想帶）</strong>：虛線 <code>1.0x</code> 代表「模型平均報出的風險＝真實發生率」。沒做校正時，清空 6 項體徵會觸發隱性急搶先驗（MNAR），讓紅三角全面往上飄（15 項平均 <code>{_fmt_num(m_bef_r, '.2f')}x</code>，尤以 T04 強心劑 <strong>{_fmt_num(t04_bef, '.2f')}x</strong>、T06 心搏停止 <strong>{_fmt_num(t06_bef, '.2f')}x</strong> 最嚴重）；套用零洩漏 OOF 截距校正後，藍綠方塊幾乎全數精準落回綠色 <code>0.90x–1.10x</code> 帶（平均 <strong>{_fmt_num(m_aft_r, '.2f')}x</strong>，T04 <code>→{_fmt_num(t04_aft, '.2f')}x</code>、T06 <code>→{_fmt_num(t06_aft, '.2f')}x</code>）。",
                f"<strong>看 Panel B（橘柱 → 綠柱＋頂部假陽性降幅徽章）</strong>：在固定 DCA 臨床紅線下，未校正 R2（橘柱）於 T06 心搏停止甚至跌破 0 線（<code>{_fmt_num(t06_nb_b, '+.2f')}</code>/千人，代表假警報干擾大於抓到的真驟停）；校正後（綠柱）立即翻正回升至 <strong>{_fmt_num(t06_nb_a, '+.2f')}</strong>/千人，同時假陽性全面驟降——T06 大減 <strong>{_fmt_num(t06_fp_drop, '.0f')}%</strong>、T09 1 日死亡減 <strong>{_fmt_num(t09_fp_drop, '.0f')}%</strong>、T05 插管減 <strong>{_fmt_num(t05_fp_drop, '.0f')}%</strong>。",
                "<strong>一句話帶走</strong>：截距校正完全不改 AUROC 排序順序，只把「被空白體徵墊高的虛胖機率」壓回真實水位，讓救護現場在固定紅線下不爆發警報疲勞。",
            ]
        else:
            title = "🔍 How to Read This Chart | How OOF Intercept Recalibration Tames Pre-Measurement False Alarms"
            bullets = [
                f"<strong>Panel A (Red Triangles Dropping Into the Green ±10% Band)</strong>: <code>1.0x</code> marks ideal calibration-in-the-large. Masking vitals triggers the implicit crash-bay MNAR prior, inflating red triangles (Macro <code>{_fmt_num(m_bef_r, '.2f')}x</code>, T04 <strong>{_fmt_num(t04_bef, '.2f')}x</strong>, T06 <strong>{_fmt_num(t06_bef, '.2f')}x</strong>). Zero-leakage OOF intercept recalibration pulls teal squares cleanly into the <code>0.90x–1.10x</code> band (Macro <strong>{_fmt_num(m_aft_r, '.2f')}x</strong>; T04 <code>→{_fmt_num(t04_aft, '.2f')}x</code>, T06 <code>→{_fmt_num(t06_aft, '.2f')}x</code>).",
                f"<strong>Panel B (Orange → Teal Bars &amp; FP Drop Badges)</strong>: At fixed action thresholds, uncalibrated R2 turns harmful on T06 arrest (<code>{_fmt_num(t06_nb_b, '+.2f')}</code>/1k). OOF recalibration restores positive net benefit (<strong>{_fmt_num(t06_nb_a, '+.2f')}</strong>/1k) while slashing false positives by <strong>{_fmt_num(t06_fp_drop, '.0f')}%</strong> on T06, <strong>{_fmt_num(t09_fp_drop, '.0f')}%</strong> on T09, and <strong>{_fmt_num(t05_fp_drop, '.0f')}%</strong> on T05.",
                "<strong>Takeaway</strong>: Intercept shifting preserves exact AUROC ranking while stripping away MNAR probability inflation so fixed-threshold EMS alerts stay actionable.",
            ]

    else:  # oof_ece
        accent, bg = COLOR_YELLOW, "#FCF8F0"
        m_bef_e = _s_val(macro_r, "R2_before_ece") * 100.0
        m_2p_e = _s_val(macro_r, "R2_2param_ece") * 100.0
        m_1p_e = _s_val(macro_r, "R2_after_ece") * 100.0
        drop_pct = (1.0 - m_1p_e / max(m_bef_e, 1e-8)) * 100.0 if (np.isfinite(m_1p_e) and np.isfinite(m_bef_e)) else np.nan

        if is_ui_zh:
            title = "🔍 讀圖導覽｜為何「單參數固定溫度 T」比「雙參數重擬合」更穩、更準？"
            bullets = [
                f"<strong>看柱子高度（越矮＝機率越誠實）</strong>：每組三根柱依序為「橘紅＝R2 校正前（平均 <code>{_fmt_num(m_bef_e, '.2f')}%</code>）」「黃＝雙參數重擬合 T+b（平均 <code>{_fmt_num(m_2p_e, '.2f')}%</code>）」「藍綠＝本系統採用之<strong>單參數固定 T 截距校正</strong>（平均 <strong>{_fmt_num(m_1p_e, '.2f')}%</strong>，總降幅 <strong>−{_fmt_num(drop_pct, '.1f')}%</strong>）」。",
                "<strong>為何不重調溫度斜率 T？</strong>：缺體徵造成的本質偏移是「群體先驗基準水位上移（截距偏移）」，而非風險排序斜率失真；在 T02 ECMO、T04 強心劑、T06 心搏停止等極罕見任務上，若在 OOF 硬重估雙參數（T＋b），斜率反而容易對尾端少數樣本過擬合。鎖定原本校準好的溫度 T、僅調整單一截距 <code>Δb</code>，既極簡又跨 15 項任務一致壓低 ECE。",
                "<strong>一句話帶走</strong>：每項任務只需 <strong>1 個零洩漏 OOF 偏移常數</strong>就能把缺體徵校準誤差砍半以上，部署成本趨近於零，且已證實在 Late Concat 與 v4.3 跨架構皆有效。",
            ]
        else:
            title = "🔍 How to Read This Chart | Why 1-Parameter Fixed-T Beats 2-Parameter Refitting"
            bullets = [
                f"<strong>Lower Bars = Better Calibration</strong>: Each task compares uncalibrated R2 (orange, Macro <code>{_fmt_num(m_bef_e, '.2f')}%</code>), 2-parameter OOF refit (yellow, Macro <code>{_fmt_num(m_2p_e, '.2f')}%</code>), and our <strong>1-parameter fixed-T intercept shift</strong> (teal, Macro <strong>{_fmt_num(m_1p_e, '.2f')}%</strong>, a <strong>−{_fmt_num(drop_pct, '.1f')}%</strong> error reduction).",
                "<strong>Why Freeze Temperature T?</strong>: Missing vitals induce a prior-level intercept shift rather than a slope distortion. On ultra-rare events (ECMO, inotropes, arrest), refitting slope T risks overfitting tail noise, whereas adjusting a single intercept <code>Δb</code> corrects calibration cleanly across all 15 tasks.",
                "<strong>Takeaway</strong>: One zero-leakage OOF scalar per task eliminates over half of the no-vitals calibration error with near-zero deployment overhead and generalizes across fusion architectures.",
            ]

    li_html = "".join(f'<li style="margin-bottom:5px;">{b}</li>' for b in bullets)
    story_box = (
        f'<div style="border:1px solid rgba(49,51,63,0.14); border-left:4px solid {accent}; background:{bg}; '
        f'padding:11px 14px; border-radius:9px; margin:8px 0 6px 0;">'
        f'<div style="font-size:0.89rem; font-weight:800; color:{accent}; margin-bottom:6px;">{title}</div>'
        f'<ul style="margin:0; padding-left:18px; font-size:0.84rem; color:#2B3033; line-height:1.52;">{li_html}</ul>'
        f'</div>'
    )
    if hasattr(st, "html"):
        st.html(story_box)
    else:
        st.markdown(story_box, unsafe_allow_html=True)


def render_stress_test_dashboard_v43(
    stress_dir: Path,
    model_dir: Path,
    baselines_dir: Path = None,
    ablation_dir: Path = None,
):
    """Tab 5: 院前模態壓力測試、OOF 缺值校準與四模型消融對照整合面板（前端分頁零重跑切換＋快取 PNG＋雙語臨床解讀）。"""
    is_ui_zh = (get_lang() == "zh")

    st.subheader(tr(
        "🧪 壓力測試、OOF 缺值校正與四模型消融對照（獨立測試集 N = 25,896）",
        "🧪 Pre-hospital Stress Test, OOF Recalibration & 4-Model Ablation Audit (N = 25,896)",
    ))
    st.caption(tr(
        "同切分、同 13 維院前欄位（No-ESI、無抽血、盲蔽性別種族）全面對照純表格 5-Fold XGBoost、參數對齊 Late Concatenation 與 v4.3，並呈現 R0–R5 模態壓力測試與單參數 OOF 缺值截距校正實證。下方圖表與明細表採瀏覽器端分頁快取，切換分頁無須重新執行運算。",
        "Same-benchmark 5-fold audit comparing pure-tabular XGBoost, parameter-matched Late Concatenation, and v4.3 across three slices, paired with R0–R5 modality stress tests and OOF no-vitals intercept recalibration. Figures and tables are cached into client-side tabs for instant switching without Python reruns.",
    ))

    # 1) 自動探索全部 CSV
    summary_path, recal_path = discover_stress_test_files(stress_dir, model_dir)
    xgb_files = discover_xgb_baseline_files(baselines_dir=baselines_dir, model_dir=model_dir, stress_dir=stress_dir)
    abl_files = discover_ablation_lc_files(ablation_dir=ablation_dir, baselines_dir=baselines_dir, model_dir=model_dir, stress_dir=stress_dir)

    def _file_sig(p):
        return (str(p.resolve()), round(p.stat().st_mtime, 2)) if (p is not None and p.exists()) else None

    stress_sig = _file_sig(summary_path)
    recal_sig = _file_sig(recal_path)

    df_stress = load_stress_csv(stress_sig[0], stress_sig[1]) if stress_sig is not None else None
    tasks_s, macro_s = _split_tasks_and_macro(df_stress) if df_stress is not None else (None, None)

    df_recal = load_stress_csv(recal_sig[0], recal_sig[1]) if recal_sig is not None else None
    tasks_r, macro_r = _split_tasks_and_macro(df_recal) if df_recal is not None else (None, None)

    has_xgb = all(xgb_files[k] is not None for k in ("slice1", "slice2", "slice3"))
    xgb_s1_sig = _file_sig(xgb_files["slice1"]) if has_xgb else None
    xgb_s2_sig = _file_sig(xgb_files["slice2"]) if has_xgb else None
    xgb_s3_sig = _file_sig(xgb_files["slice3"]) if has_xgb else None
    xgb_dfs = (
        {
            "ov": load_stress_csv(str(xgb_files["overview"]), round(xgb_files["overview"].stat().st_mtime, 2)) if xgb_files["overview"] is not None else None,
            "s1": load_stress_csv(xgb_s1_sig[0], xgb_s1_sig[1]),
            "s2": load_stress_csv(xgb_s2_sig[0], xgb_s2_sig[1]),
            "s3": load_stress_csv(xgb_s3_sig[0], xgb_s3_sig[1]),
        }
        if has_xgb else None
    )

    has_abl = all(abl_files[k] is not None for k in ("slice1", "slice2", "slice3"))
    abl_s1_sig = _file_sig(abl_files["slice1"]) if has_abl else None
    abl_s2_sig = _file_sig(abl_files["slice2"]) if has_abl else None
    abl_s3_sig = _file_sig(abl_files["slice3"]) if has_abl else None
    abl_dfs = (
        {
            "ov": load_stress_csv(str(abl_files["overview"]), round(abl_files["overview"].stat().st_mtime, 2)) if abl_files["overview"] is not None else None,
            "s1": load_stress_csv(abl_s1_sig[0], abl_s1_sig[1]),
            "s2": load_stress_csv(abl_s2_sig[0], abl_s2_sig[1]),
            "s3": load_stress_csv(abl_s3_sig[0], abl_s3_sig[1]),
        }
        if has_abl else None
    )

    if df_stress is None and not has_xgb and not has_abl:
        st.info(tr(
            f"ℹ️ 尚未偵測到壓力測試或對照組結果檔。請先執行 `run_modality_stress_test_v4_3.py`、`run_baseline_tabular_xgb_v4_3.py` 或 `train_ablation_late_concat_v4_3.py`，再點擊側邊欄「🔄 重載最新權重」。",
            "ℹ️ No stress-test or benchmark CSV files found. Please run the evaluation scripts and click '🔄 Reload Weights' in the sidebar.",
        ))
        return

    # 圖表語系自動跟隨側邊欄全站語系切換
    stress_lang = get_lang()

    # 2) Section 1: 四模型 × 三切片對照與參數對齊融合消融（純前端 st.tabs 零重跑切換＋快取 PNG）
    _v43_uncal_t06_rat = float(tasks_r.loc[5, "R2_before_ratio_prev"]) if (tasks_r is not None and len(tasks_r) > 5 and "R2_before_ratio_prev" in tasks_r.columns) else np.nan
    _v43_uncal_t06_fp = float(tasks_r.loc[5, "R2_before_dca_fp"]) if (tasks_r is not None and len(tasks_r) > 5 and "R2_before_dca_fp" in tasks_r.columns) else np.nan

    if has_xgb or has_abl:
        st.markdown(tr(
            "#### 🏆 1. 四模型 × 三切片同基準對照與架構消融（XGBoost / Late Concat / v4.3）",
            "#### 🏆 1. Four-Model × Three-Slice Benchmark & Fusion Ablation (XGBoost / Late Concat / v4.3)",
        ))
        _render_4model_experiment_storyboard(xgb_dfs, abl_dfs, is_ui_zh=is_ui_zh)

        bench_specs = [
            ("overview_4m", tr("📊 四模型三切片總覽（AUC＋ECE）", "📊 4-Model 3-Slice Overview (AUC + ECE)"), f"v4_3_4models_3slices_overview_{stress_lang}.png"),
            ("r2_mnar_dca", tr("⚖️ R2 缺體徵：DCA 與跨架構 MNAR 修復", "⚖️ R2 No-Vitals: DCA & Cross-Arch MNAR"), f"v4_3_4models_r2_mnar_dca_{stress_lang}.png"),
        ]
        if has_xgb:
            bench_specs.append(("forest_xgb", tr("🌲 單任務森林圖：v4.3 vs. XGBoost", "🌲 Per-Task Forest: v4.3 vs. XGBoost"), f"v4_3_vs_xgb_forest_r0_r2_{stress_lang}.png"))
        if has_abl:
            bench_specs.append(("forest_lc", tr("🔬 架構消融森林圖：v4.3 vs. Late Concat", "🔬 Ablation Forest: v4.3 vs. Late Concat"), f"v4_3_vs_late_concat_forest_r0_r2_{stress_lang}.png"))

        bench_tabs = st.tabs([lbl for _, lbl, _ in bench_specs])
        for tab_obj, (bv_key, _, dl_b) in zip(bench_tabs, bench_specs):
            with tab_obj:
                png_b = _render_tab5_bench_png_cached(
                    bench_view=bv_key,
                    xgb_s1_sig=xgb_s1_sig,
                    xgb_s2_sig=xgb_s2_sig,
                    xgb_s3_sig=xgb_s3_sig,
                    abl_s1_sig=abl_s1_sig,
                    abl_s2_sig=abl_s2_sig,
                    abl_s3_sig=abl_s3_sig,
                    v43_uncal_t06_rat=_v43_uncal_t06_rat,
                    v43_uncal_t06_fp=_v43_uncal_t06_fp,
                    lang=stress_lang,
                )
                st.image(png_b, width="stretch")
                st.download_button(
                    label=tr("⬇️ 下載高解析度四模型對照圖 (PNG)", "⬇️ Download High-Res Benchmark Figure (PNG)"),
                    data=png_b,
                    file_name=dl_b,
                    mime="image/png",
                    key=f"dl_bench_fig_{bv_key}_{stress_lang}",
                )
                _render_bench_chart_story_box(
                    bench_view=bv_key,
                    xgb_dfs=xgb_dfs,
                    abl_dfs=abl_dfs,
                    is_ui_zh=is_ui_zh,
                    v43_uncal_t06_rat=_v43_uncal_t06_rat,
                )

    # 3) Section 2: v4.3 模態壓力測試 (R0–R5) 與 OOF 缺值校準（純前端 st.tabs 零重跑切換＋各圖專屬讀圖導覽）
    if df_stress is not None:
        st.divider()
        st.markdown(tr(
            "#### 📈 2. v4.3 模態遮蔽壓力測試（R0–R5）、OOF 校正與三級防呆邊界",
            "#### 📈 2. v4.3 Modality Stress Test (R0–R5), OOF Recalibration & 3-Tier Guardrails",
        ))
        st.caption(tr(
            "情境定義：`R0` 完整多模態｜`R1` 缺血壓/心率｜`R2` 缺全 6 項生命徵象（剛貼片）｜`R3` 純 12 導程 ECG｜`R4`/`R5` 打亂 ECG 負控制（用於量化 `R0−R4` 與 `R2−R5` 波形淨增益）。",
            "Regimes: `R0` Full multimodal | `R1` No hemodynamics | `R2` No all 6 vitals (pre-measurement EMS) | `R3` Pure 12-lead ECG | `R4`/`R5` Shuffled ECG controls (`R0−R4`, `R2−R5`).",
        ))

        st_specs = [
            ("stress_r0_r5", tr("📈 R0–R5 模態遮蔽與 ECG 邊際貢獻", "📈 R0–R5 Modality Ablation & ECG Gain"), f"v4_3_modality_stress_test_{stress_lang}.png"),
        ]
        if df_recal is not None:
            st_specs.extend([
                ("oof_dca_ratio", tr("🛡️ OOF 截距校正前後（Pred/True＋DCA）", "🛡️ OOF Recalibration (Pred/True + DCA)"), f"v4_3_novitals_oof_recal_dca_{stress_lang}.png"),
                ("oof_ece", tr("📐 OOF 校準誤差對比（單參數 vs. 雙參數 ECE）", "📐 OOF ECE Comparison (1-Param vs. 2-Param)"), f"v4_3_novitals_oof_recal_ece_{stress_lang}.png"),
            ])

        st_tabs = st.tabs([lbl for _, lbl, _ in st_specs])
        for tab_obj, (sv_key, _, dl_s) in zip(st_tabs, st_specs):
            with tab_obj:
                png_s = _render_tab5_stress_png_cached(
                    st_view=sv_key,
                    stress_sig=stress_sig,
                    recal_sig=recal_sig,
                    lang=stress_lang,
                )
                st.image(png_s, width="stretch")
                st.download_button(
                    label=tr("⬇️ 下載高解析度壓力測試／校正圖 (PNG)", "⬇️ Download High-Res Stress / Recalibration Figure (PNG)"),
                    data=png_s,
                    file_name=dl_s,
                    mime="image/png",
                    key=f"dl_stress_fig_{sv_key}_{stress_lang}",
                )
                _render_stress_chart_story_box(
                    st_view=sv_key,
                    df_stress=df_stress,
                    df_recal=df_recal,
                    is_ui_zh=is_ui_zh,
                )

        # 精簡三級操作邊界卡片
        if is_ui_zh:
            tier_html = (
                '<div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin:10px 0 6px 0;">'
                f'<div style="border-left:4px solid {COLOR_GREEN}; background:#F2F7F4; padding:9px 12px; border-radius:8px; font-size:0.84rem; line-height:1.45;">'
                '<strong style="color:#3E5C4E;">🟢 第一級：ECG 補位（9 項）</strong><br>T05 插管、T06 驟停 (AUC 0.939)、T09–T15 死亡率（R2 降幅 0.010–0.016），搭配 OOF 截距校正輔助排序。</div>'
                f'<div style="border-left:4px solid {COLOR_YELLOW}; background:#FBF7EE; padding:9px 12px; border-radius:8px; font-size:0.84rem; line-height:1.45;">'
                '<strong style="color:#8C5E1A;">🟡 第二級：血壓敏感降級（4 項）</strong><br>T03 升壓劑 (−0.053)、T04 強心劑 (−0.036)、T07/T08 ICU (−0.025)，介面提示優先補測血壓。</div>'
                f'<div style="border-left:4px solid {COLOR_RED}; background:#FAF2F0; padding:9px 12px; border-radius:8px; font-size:0.84rem; line-height:1.45;">'
                '<strong style="color:#8C2D23;">⛔ 第三級：缺值棄權（2 項）</strong><br>T01 嚴重低血氧 (缺 SpO₂ 僅 0.621)、T02 ECMO (n=29)，未測 SpO₂/RR 前預設蓋牌棄權。</div>'
                '</div>'
            )
        else:
            tier_html = (
                '<div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin:10px 0 6px 0;">'
                f'<div style="border-left:4px solid {COLOR_GREEN}; background:#F2F7F4; padding:9px 12px; border-radius:8px; font-size:0.84rem; line-height:1.45;">'
                '<strong style="color:#3E5C4E;">🟢 Tier 1: ECG Backup (9)</strong><br>T05 MV, T06 Arrest (0.939), T09–T15 Mortality (R2 drop 0.010–0.016); early ranking with OOF recal.</div>'
                f'<div style="border-left:4px solid {COLOR_YELLOW}; background:#FBF7EE; padding:9px 12px; border-radius:8px; font-size:0.84rem; line-height:1.45;">'
                '<strong style="color:#8C5E1A;">🟡 Tier 2: BP-Degraded (4)</strong><br>T03 Vaso (−0.053), T04 Inotropes (−0.036), T07/T08 ICU (−0.025); UI flags “Measure BP First”.</div>'
                f'<div style="border-left:4px solid {COLOR_RED}; background:#FAF2F0; padding:9px 12px; border-radius:8px; font-size:0.84rem; line-height:1.45;">'
                '<strong style="color:#8C2D23;">⛔ Tier 3: Abstain (2)</strong><br>T01 Hypoxemia (0.621 w/o SpO₂), T02 ECMO (n=29); hidden until SpO₂ / RR are measured.</div>'
                '</div>'
            )
        if hasattr(st, "html"):
            st.html(tier_html)
        else:
            st.markdown(tier_html, unsafe_allow_html=True)

    # 4) Section 3: 精簡 5 點核心審計結論
    st.divider()
    st.markdown(tr(
        "#### 🩺 3. 核心臨床與方法學審計結論（5 項重點）",
        "#### 🩺 3. Key Clinical & Methodological Audit Takeaways (5 Points)",
    ))
    audit_rows = (
        [
            (
                "1. 12 導程 ECG 實質增益<br>（vs. 純表格 XGBoost）",
                "同 13 維院前欄位下，<code>v4.3</code> 於 R0 全測試集以 <strong>0.8406</strong> 顯著擊敗 <code>XGB_NoNaN</code> (0.7900) 與含原生缺失分支之 <code>XGB_NativeNaN</code> (0.7926，<strong>12/15 q&lt;0.05</strong>，DCA <strong>2.04×</strong>，T06 PR-AUC <strong>3.25×</strong>)。剔除全缺 MNAR 捷徑（Slice 2，n=14,400，91.4% 驟停已移出）後仍勝 <strong>+0.039</strong>；XGBoost T06 崩跌至 <code>0.628–0.645</code>，而 <code>v4.3</code> 穩守 <strong>0.819</strong>。",
                "證實波形增益非來自弱基線；另透明揭露關閉 <code>*_nan</code> 旗標使極低危體徵全齊子群（T06 僅 12 例、0.083%）呈保守比值放大（<code>4.25×</code>，實際 ECE 僅 <code>0.287%</code>、平均預測 0.354%），屬反捷徑校準權衡。",
            ),
            (
                "2. 參數對齊架構消融<br>（vs. Late Concatenation）",
                "精準對齊融合層參數量（<code>v4.3 298.0k</code> vs. <code>LC 297.6k</code>，−0.13%）後，三切片判別力 <strong>0/15 項達 BH-FDR 顯著差異</strong>（R0 <code>0.8406</code> vs <code>0.8413</code>；R2 <code>0.8220</code> vs <code>0.8216</code>），但 <code>v4.3</code> 全面降低 15-bin 校準誤差：<strong>R0 Macro ECE 降 25.3%</strong>（0.427% vs 0.572%，<strong>14/15 任務更低</strong>），<strong>24h 複合 ECE 跨三切片降 20.2%–32.2%</strong>。",
                "證實較 XGBoost 的大幅增益主要源自「降噪 12 導程表徵＋防捷徑管線」本身；而 <code>Cross-Attention + Bounded FiLM</code> 以相同參數預算換得更優機率校準與原生跨模態時間注意力可解釋性。",
            ),
            (
                "3. 院前缺體徵（R2）與<br>跨架構 MNAR 截距校正",
                "遮蔽 6 項生命徵象後，純表格 XGBoost 重摔 <code>−0.068</code> AUC、<code>NoNaN</code> 與 <code>NativeNaN</code> 照樣觸發 T06 膨脹 <strong>2.37× / 2.42×</strong>（FP 2,007），且 24h 複合（<code>−2.38</code>）、T05（<code>−1.23</code>）與 T06（<code>−1.38</code>）DCA 淨效益全轉負；反觀 <code>Late Concat</code>（T06 <code>1.81×→0.90×</code>, FP −51.4%）與 <code>v4.3</code>（<code>1.71×→0.90×</code>, FP 575 較 XGB 減 <strong>71.4%</strong>, Macro DCA <strong>17.6×</strong>）皆獲單參數 OOF 校正修復。",
                "中位數補值無法替軸對齊樹模型消除點質量 MNAR 捷徑；同時證明「單參數固定溫度 T OOF 截距校正」具跨深度融合架構之普適有效性。",
            ),
            (
                "4. ECG 主動補位邊界<br>（R0–R5 與三級防呆）",
                "打亂 ECG 負控制證實缺體徵下 12 導程波形淨貢獻 <strong>+0.188 AUC</strong>（14/15 項顯著，高於 R0 之 +0.128），但高度依賴血氧／血壓的項目降幅最大（T01 剩 0.621、T03 降 −0.053）。",
                "心電圖無法取代血氧夾與血壓計，須嚴格執行「第一級 ECG 補位／第二級催測血壓／第三級棄權（T01、T02）」分級邊界。",
            ),
            (
                "5. 救護車現場模式切換",
                "6 個空白體徵格在輸入空間外觀相同，但急診訓練資料中全缺體徵群（24.1%）的心搏停止率為有體徵群的 <strong>8.1 倍</strong>（1.62% vs 0.20%）。",
                "<strong>兩秒切換口訣</strong>：休克瀕死「<strong>測不到</strong>」→ 維持標準模式；剛貼片「<strong>還沒量</strong>」→ 啟用側邊欄<strong>院前缺生命徵象模式（OOF 校正）</strong>。",
            ),
        ]
        if is_ui_zh
        else [
            (
                "1. 12-Lead ECG Gain<br>(vs. Tabular XGBoost)",
                "On identical 13 pre-hospital features, <code>v4.3</code> (<strong>0.8406</strong>) beats both <code>XGB_NoNaN</code> (0.7900) and shortcut-enabled <code>XGB_NativeNaN</code> (0.7926; <strong>12/15 q&lt;0.05</strong>, DCA <strong>2.04×</strong>, T06 PR-AUC <strong>3.25×</strong>). In the clean all-6-vitals subgroup (n=14,400, 91.4% of arrests removed), <code>v4.3</code> stays ahead by <strong>+0.039</strong> while XGB T06 collapses to <code>0.628–0.645</code> vs. <strong>0.819</strong>.",
                "Confirms waveform gains beyond strong tabular baselines; disabling <code>*_nan</code> flags creates an honest low-prevalence ratio trade-off on Slice 2 T06 (12 cases, 0.083%: <code>4.25×</code> ratio, <code>0.287%</code> ECE).",
            ),
            (
                "2. Param-Matched Ablation<br>(vs. Late Concatenation)",
                "Matching fusion parameters (<code>v4.3 298.0k</code> vs. <code>LC 297.6k</code>, −0.13%) yields statistically equivalent discrimination (<strong>0/15 FDR sig</strong> across all 3 slices: R0 <code>0.8406</code> vs <code>0.8413</code>; R2 <code>0.8220</code> vs <code>0.8216</code>), yet <code>v4.3</code> cuts <strong>R0 Macro ECE by 25.3%</strong> (0.427% vs 0.572%, lower on <strong>14/15</strong> tasks) and <strong>24h Composite ECE by 20.2%–32.2%</strong>.",
                "Shows gains over XGBoost arise from the denoised ECG pipeline rather than parameter count, while <code>Cross-Attn + Bounded FiLM</code> improves calibration and native temporal interpretability at equal budget.",
            ),
            (
                "3. No-Vitals Stress (R2) &<br>Cross-Arch MNAR Recal",
                "Masking vitals drops XGBoost by <code>−0.068</code> AUC, triggers T06 inflation in both <code>NoNaN</code> (<strong>2.37×</strong>) and <code>NativeNaN</code> (<strong>2.42×</strong>, 2,007 FP), and turns 24h Comp (<code>−2.38</code>), T05 (<code>−1.23</code>), and T06 (<code>−1.38</code>) net benefit negative. Single-parameter fixed-T OOF recalibration fixes both <code>Late Concat</code> (T06 <code>1.81×→0.90×</code>, FP −51.4%) and <code>v4.3</code> (<code>1.71×→0.90×</code>, 575 FP, <strong>−71.4%</strong> vs XGB, <strong>17.6×</strong> Macro DCA).",
                "Median imputation fails to shield trees from point-mass MNAR shortcuts, whereas OOF intercept recalibration generalizes across multimodal fusion architectures.",
            ),
            (
                "4. ECG Compensation &<br>3-Tier Boundaries",
                "Shuffled-ECG controls verify <strong>+0.188 AUC</strong> waveform gain in R2 (14/15 sig, up from +0.128 in R0), while SpO₂/BP-dependent targets degrade most (T01 0.621; T03 −0.053).",
                "ECG cannot replace pulse oximetry or BP cuffs—enforcing ECG Backup (9), BP-Degraded (4), and Abstain (T01/T02) guardrails.",
            ),
            (
                "5. Field Mode Selection",
                "Six blank fields look identical numerically, yet all-6-missing ED visits (24.1%) carry an <strong>8.1×</strong> higher arrest rate (1.62% vs 0.20%).",
                "<strong>Rule of thumb:</strong> unmeasurable shock → Standard Mode; pre-measurement lead placement → <strong>Pre-hospital No-Vitals Mode (OOF recal)</strong>.",
            ),
        ]
    )
    td_s = "padding:9px 11px; border-top:1px solid rgba(49,51,63,0.14); vertical-align:top; word-break:break-word; overflow-wrap:anywhere;"
    th_s = "padding:9px 11px; font-weight:700; color:#495057; text-align:left;"
    audit_rows_html = "".join(
        f'<tr style="background-color:{"rgba(49,51,63,0.025)" if i % 2 == 1 else "transparent"};">'
        f'<td style="{td_s} font-weight:700;">{a}</td>'
        f'<td style="{td_s}">{b}</td>'
        f'<td style="{td_s}">{c}</td></tr>'
        for i, (a, b, c) in enumerate(audit_rows)
    )
    audit_html = (
        '<div style="width:100%; overflow-x:auto; border:1px solid rgba(49,51,63,0.16); border-radius:10px; margin:6px 0 12px 0;">'
        '<table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:0.89rem; line-height:1.52; white-space:normal;">'
        '<colgroup><col style="width:19%;"><col style="width:46%;"><col style="width:35%;"></colgroup>'
        '<thead><tr style="background-color:rgba(49,51,63,0.05);">'
        f'<th style="{th_s}">{tr("審計面向", "Audit Dimension")}</th>'
        f'<th style="{th_s}">{tr("實測證據 (N = 25,896)", "Empirical Evidence (N = 25,896)")}</th>'
        f'<th style="{th_s}">{tr("臨床與論文意涵", "Clinical & Paper Implication")}</th>'
        '</tr></thead>'
        f'<tbody>{audit_rows_html}</tbody></table></div>'
    )
    if hasattr(st, "html"):
        st.html(audit_html)
    else:
        st.markdown(audit_html, unsafe_allow_html=True)

    # 5) Section 4: 給臨床醫師的壓力測試與消融實驗解讀（對齊 Tab 3 / Tab 4 白話臨床 Q&A 格式）
    st.divider()
    st.markdown(tr(
        "#### 🩺 4. 給臨床醫師的壓力測試與消融實驗解讀",
        "#### 🩺 4. Clinician Interpretation Guide: Stress Test, Ablation & Calibration",
    ))
    st.caption(tr(
        "以急診與救護實務視角回應 6 個最常見判讀疑問——涵蓋 12 導程波形淨價值、Slice 2 次群組解讀原則、校準誤差意義、現場模式切換與 DCA 淨效益判讀。",
        "Addresses 6 practical clinical questions—covering 12-lead ECG incremental value, Slice 2 within-slice interpretation, calibration error meaning, ambulance mode switching, and DCA net benefit.",
    ))

    tab5_clin_rows = (
        [
            (
                "1. 救護現場已有體徵，多做一張 12 導程 ECG 到底多幫了什麼？",
                "在完全相同的 13 維院前資料下，加入降噪 12 導程 ECG 後有 <strong>12/15 項急重症顯著勝出</strong>純表格 XGBoost（T06 心搏停止 PR-AUC 提升 <strong>3.25 倍</strong>、DCA 淨效益提升 <strong>2.04 倍</strong>）；在尚未量到血壓血氧的 R2 情境下，ECG 更獨自貢獻 <strong>+0.188 AUC</strong>（14/15 項顯著）。",
                "體徵多半反映「已經失代償的結果」，而 12 導程波形可提早反映心肌缺血、傳導阻滯與電生理脆弱度。本系統僅為<strong>風險分層輔助工具（不具醫療診斷權限）</strong>，紅燈應作為提早備妥氣道／急救資源的提示，最終處置仍以醫師判讀為準。",
                "Alcaraz et al. (2025);<br>Chen &amp; Guestrin (2016)",
            ),
            (
                "2. 為何 Slice 2（體徵全齊）的 AUROC 看起來比 Slice 1 低？是模型變不準嗎？",
                "Slice 2 刻意排除所有漏填體徵的急搶個案（樣本縮至 <code>n = 14,400</code>，並移出 <strong>91.4%</strong> 心搏停止，僅餘 12 例），整體病患嚴重度分佈（光譜）與 Slice 1 截然不同。",
                "<strong>不可跨切片直接比較 Slice 2 與 Slice 1/3 的 AUROC 高低</strong>。Slice 2 的用途是「沒收缺值捷徑後，在同一個乾淨考場裡橫向比拚四套模型」：同組內純表格 XGBoost 的心搏停止排序崩跌至 <code>0.628–0.645</code>，v4.3 仍穩守 <strong>0.819</strong>（組內勝 +0.173），證實 ECG 確實能找出隱性驟停風險。",
                "Sperrin et al. (2020);<br>Ransohoff &amp; Feinstein (1978)",
            ),
            (
                "3. 既然簡單拼接（Late Concat）跟 v4.3 排序分數相近，為何選用 v4.3？",
                "融合參數刻意鎖齊（297.6k vs. 298.0k）後，兩者 ROC-AUC 統計等效（0/15 項顯著差異），但 v4.3 透過有界調變（<code>0.35·tanh</code>）將 R0 全任務機率校準誤差 <strong>ECE 壓低 25.3%</strong>（<strong>14/15 項更準</strong>），24h 複合急重症 ECE 跨三切片降 <strong>20.2%–32.2%</strong>。",
                "排序力決定「誰排前面」，但校準度才決定「報 20% 風險時，現實中是否真有約兩成惡化」。v4.3 能壓抑尾端過度自信、讓固定門檻的警報更穩，且原生提供時間注意力熱區供醫師核對波形。",
                "Van Calster et al. (2019);<br>Perez et al. (2018)",
            ),
            (
                "4. 救護車剛貼片、還沒量血壓血氧時，為何一定要切換「院前缺生命徵象模式」？",
                "MIMIC-IV 訓練資料裡「6 項體徵全缺」的急診訪次（24.1%）多為瀕死急推急救室，心搏停止率是一般族群的 <strong>8.1 倍</strong>；若直接用標準模式跑「還沒量」的病患，T06 風險會相對 R0 膨脹至 <strong>1.90×</strong>（Pred/True <strong>1.71×</strong>）。開啟單參數 OOF 截距校正後，Pred/True 立即拉回 <strong>0.90×–1.00×</strong>，心搏停止假陽性大減 <strong>58.2%</strong>（較純表格 XGBoost 少 <strong>71.4%</strong>）。",
                "請記住現場兩秒切換原則：病患休克瀕死「<strong>測不到</strong>」→ 維持標準模式；救護剛貼片「<strong>還沒量</strong>」→ 開啟側邊欄<strong>院前缺生命徵象模式（OOF 校正）</strong>，避免救護車上假警報狂響造成警報疲勞。",
                "Agniel et al. (2018);<br>Van Calster et al. (2019)",
            ),
            (
                "5. 尚未取得 SpO₂ 與血壓前，哪些指標可先參考、哪些應暫緩判讀？",
                "壓力測試顯示缺體徵時 <strong>T05 插管、T06 心搏停止（AUC 0.939）與 T09–T15 死亡率</strong>降幅僅 0.010–0.016；但 <strong>T03 升壓劑（−0.053）與 T04 強心劑（−0.036）</strong>高度依賴血壓，<strong>T01 嚴重低血氧（0.621）與 T02 ECMO（n=29）</strong>則失去可靠判別力。",
                "心電圖無法取代血氧夾與血壓計。缺體徵模式下介面已內建<strong>三級操作邊界</strong>：第一級（9 項）可先輔助分流排序、第二級（升壓／強心／ICU）提示優先補測血壓、第三級（低血氧／ECMO）自動蓋牌棄權直到補齊 SpO₂/RR。",
                "Neverova et al. (2016);<br>Alcaraz et al. (2025)",
            ),
            (
                "6. 圖表上 DCA 臨床淨效益「跌破 0（負值）」在急診實務上代表什麼？",
                "在固定臨床紅線（24h 複合 33.3%、T05 插管 16.7%、T06 驟停 5.0%）下，缺體徵時純表格 XGBoost 的 DCA 淨效益全面轉負（<code>−2.38 / −1.23 / −1.38</code> 每千人）；而 v4.3＋OOF 穩守正淨效益（<strong>+21.9 / +6.4 / +1.9</strong> 每千人）。",
                "DCA 淨效益為負代表「為抓到 1 位真重症所引發的假警報干擾成本，已經超過預設臨床容忍度——開啟該警報反而幫倒忙」。唯有維持正 DCA 淨效益，系統才具備臨床分流與提早備援的實際價值。",
                "Vickers &amp; Elkin (2006);<br>Saito &amp; Rehmsmeier (2015)",
            ),
        ]
        if is_ui_zh
        else [
            (
                "1. If triage vitals are available, what incremental value does a 12-lead ECG add?",
                "Using the exact same 13 pre-hospital fields, adding the denoised 12-lead ECG significantly outperforms pure-tabular XGBoost on <strong>12/15 endpoints</strong> (T06 cardiac arrest PR-AUC <strong>3.25×</strong>, DCA net benefit <strong>2.04×</strong>); when vitals are not yet measured (R2), ECG alone adds <strong>+0.188 AUC</strong> (14/15 significant).",
                "Vital signs often reflect already-manifested decompensation, whereas 12-lead waveforms detect occult ischemia, conduction instability, and electrophysiological frailty earlier. This tool provides <strong>non-diagnostic risk stratification only</strong>; final clinical decisions remain with the clinician.",
                "Alcaraz et al. (2025);<br>Chen &amp; Guestrin (2016)",
            ),
            (
                "2. Why does Slice 2 (complete vitals) show a lower AUROC than Slice 1? Is the model worse?",
                "Slice 2 restricts evaluation to visits with all 6 vitals recorded (<code>n = 14,400</code>), excluding <strong>91.4%</strong> of crash-arrival cardiac arrests (leaving only 12 cases) and fundamentally altering the case-mix severity spectrum.",
                "<strong>Never compare Slice 2 AUROC vertically against Slices 1 or 3.</strong> Slice 2 tests how the four models rank <em>within</em> a shortcut-free cohort: pure-tabular XGBoost collapses to <code>0.628–0.645</code> on T06 arrest while v4.3 holds <strong>0.819</strong> (+0.173 within-slice), proving genuine ECG detection of occult arrest risk.",
                "Sperrin et al. (2020);<br>Ransohoff &amp; Feinstein (1978)",
            ),
            (
                "3. If Late Concat achieves a similar AUROC to v4.3, why prefer v4.3?",
                "With fusion parameters strictly matched (297.6k vs. 298.0k), discrimination is statistically equivalent (0/15 FDR sig), yet v4.3's bounded modulation (<code>0.35·tanh</code>) cuts R0 Macro calibration error <strong>ECE by 25.3%</strong> (better on <strong>14/15 tasks</strong>) and 24h Composite ECE by <strong>20.2%–32.2%</strong> across all 3 slices.",
                "AUROC measures ranking, whereas calibration determines whether a predicted 20% risk truly corresponds to ~20% observed deterioration. Better calibration stabilizes fixed-threshold alerts and pairs with native temporal attention for waveform verification.",
                "Van Calster et al. (2019);<br>Perez et al. (2018)",
            ),
            (
                "4. Why switch to Pre-hospital No-Vitals Mode right after ECG lead placement?",
                "In MIMIC-IV training data, visits missing all 6 vitals (24.1%) represent acute crash arrivals with an <strong>8.1×</strong> higher arrest rate; applying Standard Mode to simply unmeasured EMS patients inflates T06 predictions to <strong>1.90×</strong> relative to R0 (Pred/True <strong>1.71×</strong>). Single-parameter OOF intercept recalibration restores Pred/True to <strong>0.90×–1.00×</strong> and cuts T06 false positives by <strong>58.2%</strong> (<strong>−71.4%</strong> vs. XGBoost).",
                "Two-second field rule: shock/unmeasurable vitals → keep Standard Mode; initial lead placement before BP/SpO₂ measurement → toggle <strong>Pre-hospital No-Vitals Mode (OOF recal)</strong> to prevent alarm fatigue.",
                "Agniel et al. (2018);<br>Van Calster et al. (2019)",
            ),
            (
                "5. Without SpO₂ or BP yet, which risk outputs are usable and which must wait?",
                "In R2 stress testing, <strong>T05 intubation, T06 arrest (AUC 0.939), and T09–T15 mortality</strong> drop by only 0.010–0.016, whereas <strong>T03 vasopressors (−0.053) and T04 inotropes (−0.036)</strong> rely heavily on BP, and <strong>T01 hypoxemia (0.621) / T02 ECMO (n=29)</strong> lose clinical reliability.",
                "An ECG cannot replace pulse oximetry or a BP cuff. No-Vitals Mode enforces <strong>3-tier guardrails</strong>: Tier 1 (9 tasks) for early triage ranking, Tier 2 (BP-sensitive) prompting BP measurement, and Tier 3 (T01/T02) abstaining until SpO₂/RR are entered.",
                "Neverova et al. (2016);<br>Alcaraz et al. (2025)",
            ),
            (
                "6. What does a negative DCA Net Benefit (< 0) mean at the bedside?",
                "At fixed clinical action thresholds (24h Comp 33.3%, T05 16.7%, T06 5.0%), pure-tabular XGBoost turns negative without vitals (<code>−2.38 / −1.23 / −1.38</code> per 1k), whereas v4.3 + OOF maintains strong positive net benefit (<strong>+21.9 / +6.4 / +1.9</strong> per 1k).",
                "Negative DCA means the burden of false alarms exceeds the clinical value of true alerts—triggering alerts does more harm than silence. Positive DCA confirms real triage benefit at the chosen action threshold.",
                "Vickers &amp; Elkin (2006);<br>Saito &amp; Rehmsmeier (2015)",
            ),
        ]
    )

    td_c5 = "padding:10px 12px; border-top:1px solid rgba(49,51,63,0.14); vertical-align:top; word-break:break-word; overflow-wrap:anywhere;"
    th_c5 = "padding:10px 12px; font-weight:700; color:#495057; text-align:left;"
    c5_rows_html = "".join(
        f'<tr style="background-color:{"rgba(49,51,63,0.025)" if idx_r % 2 == 1 else "transparent"};">'
        f'<td style="{td_c5} font-weight:600;">{q}</td>'
        f'<td style="{td_c5}">{ev}</td>'
        f'<td style="{td_c5}">{imp}</td>'
        f'<td style="{td_c5} font-size:0.84rem; color:#555B61;">{ref}</td></tr>'
        for idx_r, (q, ev, imp, ref) in enumerate(tab5_clin_rows)
    )
    c5_table_html = (
        '<div style="width:100%; overflow-x:auto; border:1px solid rgba(49,51,63,0.16); border-radius:10px; margin:6px 0 14px 0;">'
        '<table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:0.90rem; line-height:1.55; white-space:normal;">'
        '<colgroup><col style="width:19%;"><col style="width:33%;"><col style="width:31%;"><col style="width:17%;"></colgroup>'
        '<thead><tr style="background-color:rgba(49,51,63,0.05);">'
        f'<th style="{th_c5}">{tr("臨床常見疑問", "Clinical Question")}</th>'
        f'<th style="{th_c5}">{tr("實驗實測證據 (N = 25,896)", "Empirical Evidence (N = 25,896)")}</th>'
        f'<th style="{th_c5}">{tr("給醫師的實務解讀與提醒", "Practical Clinical Takeaway")}</th>'
        f'<th style="{th_c5}">{tr("文獻依據 (Reference)", "Reference")}</th>'
        '</tr></thead>'
        f'<tbody>{c5_rows_html}</tbody></table></div>'
    )
    if hasattr(st, "html"):
        st.html(c5_table_html)
    else:
        st.markdown(c5_table_html, unsafe_allow_html=True)

    # 6) 單一整合明細表折疊區（改用前端 st.tabs，切換各明細表同樣無須重跑）
    with st.expander(tr(
        "🔍 展開檢視：四模型三切片與 15 項任務完整數值明細表",
        "🔍 Expand: Complete 4-Model × 3-Slice & 15-Task Numerical Tables",
    ), expanded=False):
        tbl_specs = []
        if has_abl or has_xgb:
            tbl_specs.extend([
                ("overview_4m", tr("📋 四模型總覽", "📋 4-Model Overview")),
                ("slice1", tr("Slice 1 (全體 R0)", "Slice 1 (Full R0)")),
                ("slice2", tr("Slice 2 (體徵全齊)", "Slice 2 (Complete-6)")),
                ("slice3", tr("Slice 3 (缺體徵 R2)", "Slice 3 (No-Vitals R2)")),
            ])
        if df_stress is not None:
            tbl_specs.append(("stress_r0_r5", tr("🧪 R0–R5 壓力測試", "🧪 R0–R5 Stress & OOF")))

        t_lbl_tbl = STRESS_TASK_LABELS_ZH if is_ui_zh else STRESS_TASK_LABELS_EN
        tbl_tabs = st.tabs([lbl for _, lbl in tbl_specs])

        for t_tab, (tbl_sel, _) in zip(tbl_tabs, tbl_specs):
            with t_tab:
                if tbl_sel == "overview_4m":
                    ov_rows = []
                    for sk, sl_zh, sl_en in [
                        ("s1", "Slice 1：全體測試集 (R0)", "Slice 1: Full Test (R0)"),
                        ("s2", "Slice 2：6 項體徵全齊 (無 MNAR)", "Slice 2: Complete All-6 Vitals"),
                        ("s3", "Slice 3：院前缺體徵 (R2＋OOF)", "Slice 3: No-Vitals (R2 + OOF)"),
                    ]:
                        r_ref = abl_dfs[sk] if has_abl else xgb_dfs[sk]
                        row_o = {
                            tr("切片", "Slice"): sl_zh if is_ui_zh else sl_en,
                            "N": int(_bench_val(r_ref, "MACRO", "n_valid_test")),
                        }
                        if has_xgb:
                            row_o["XGB NoNaN AUC"] = _bench_val(xgb_dfs[sk], "MACRO", "xgb_nonan_auc")
                            row_o["XGB Native AUC"] = _bench_val(xgb_dfs[sk], "MACRO", "xgb_native_auc")
                        if has_abl:
                            row_o["LC AUC"] = _bench_val(abl_dfs[sk], "MACRO", "lc_auc")
                        row_o["v4.3 AUC"] = _bench_val(r_ref, "MACRO", "v43_auc")
                        if has_abl:
                            row_o["Δ(v4.3−LC)"] = _bench_val(abl_dfs[sk], "MACRO", "delta_auc_v43_minus_lc")
                            row_o["Macro ECE (LC→v4.3)"] = f"{_bench_val(abl_dfs[sk], 'MACRO', 'lc_ece')*100:.2f}% → {_bench_val(abl_dfs[sk], 'MACRO', 'v43_ece')*100:.2f}%"
                            row_o["24h Comp ECE (LC→v4.3)"] = f"{_bench_val(abl_dfs[sk], 'COMP_24H', 'lc_ece')*100:.2f}% → {_bench_val(abl_dfs[sk], 'COMP_24H', 'v43_ece')*100:.2f}%"
                        row_o["24h Comp AUC (v4.3)"] = _bench_val(r_ref, "COMP_24H", "v43_auc")
                        row_o["24h Comp NB/1k (v4.3)"] = _bench_val(r_ref, "COMP_24H", "v43_dca_nb1k")
                        row_o["T06 Pred/True (v4.3)"] = f"{_bench_val(r_ref, 'Task_06', 'v43_pred_true'):.2f}x"
                        ov_rows.append(row_o)
                    df_ov_disp = pd.DataFrame(ov_rows)
                    fmt_ov = {c: "{:.4f}" for c in ("XGB NoNaN AUC", "XGB Native AUC", "LC AUC", "v4.3 AUC", "24h Comp AUC (v4.3)") if c in df_ov_disp.columns}
                    if "Δ(v4.3−LC)" in df_ov_disp.columns:
                        fmt_ov["Δ(v4.3−LC)"] = "{:+.4f}"
                    fmt_ov["24h Comp NB/1k (v4.3)"] = "{:+.2f}"
                    st.dataframe(df_ov_disp.style.format(fmt_ov, na_rep="-"), width="stretch", hide_index=True)

                elif tbl_sel in ("slice1", "slice2", "slice3"):
                    sk = "s1" if tbl_sel == "slice1" else ("s2" if tbl_sel == "slice2" else "s3")
                    df_x = xgb_dfs[sk] if has_xgb else None
                    df_a = abl_dfs[sk] if has_abl else None
                    df_base = df_a if df_a is not None else df_x
                    disp_rows = []
                    for idx_r in range(len(df_base)):
                        rb = df_base.iloc[idx_r]
                        tid = rb["task_id"]
                        if rb["row_type"] == "MACRO":
                            nm = "全部 15 項平均 (MACRO)" if is_ui_zh else "MACRO MEAN (15 Tasks)"
                        elif rb["row_type"] == "COMP24H":
                            nm = "24h 核心急重症複合 (8)" if is_ui_zh else "24h Core Composite (8)"
                        else:
                            nm = t_lbl_tbl.get(rb["task_name"], str(rb["label_en"]))
                        d_row = {
                            tr("任務", "Task"): nm,
                            tr("陽性數", "Pos"): int(rb["n_pos_test"]),
                        }
                        if df_x is not None:
                            d_row["XGB Nat AUC"] = _bench_val(df_x, tid, "xgb_native_auc")
                        if df_a is not None:
                            d_row["LC AUC"] = _bench_val(df_a, tid, "lc_auc")
                        d_row["v4.3 AUC"] = _bench_val(df_base, tid, "v43_auc")
                        if df_x is not None:
                            d_row["Δ vs XGB (q)"] = (
                                f"{_bench_val(df_x, tid, 'delta_auc_vs_native'):+.3f} ({_bench_val(df_x, tid, 'fdr_q_auc_vs_native'):.3f})"
                                if np.isfinite(_bench_val(df_x, tid, "fdr_q_auc_vs_native"))
                                else f"{_bench_val(df_x, tid, 'delta_auc_vs_native'):+.3f}"
                            )
                        if df_a is not None:
                            d_row["Δ vs LC (q)"] = (
                                f"{_bench_val(df_a, tid, 'delta_auc_v43_minus_lc'):+.4f} ({_bench_val(df_a, tid, 'fdr_q_auc'):.2f})"
                                if np.isfinite(_bench_val(df_a, tid, "fdr_q_auc"))
                                else f"{_bench_val(df_a, tid, 'delta_auc_v43_minus_lc'):+.4f}"
                            )
                            d_row["ECE% (LC→v4.3)"] = f"{_bench_val(df_a, tid, 'lc_ece')*100:.2f}% → {_bench_val(df_a, tid, 'v43_ece')*100:.2f}%"
                        elif df_x is not None:
                            d_row["ECE% (XGB→v4.3)"] = f"{_bench_val(df_x, tid, 'xgb_native_ece')*100:.2f}% → {_bench_val(df_x, tid, 'v43_ece')*100:.2f}%"
                        d_row["PR-AUC (v4.3)"] = _bench_val(df_base, tid, "v43_ap")
                        d_row["DCA NB/1k (v4.3)"] = _bench_val(df_base, tid, "v43_dca_nb1k")
                        d_row["Pred/True (v4.3)"] = f"{_bench_val(df_base, tid, 'v43_pred_true'):.2f}x"
                        disp_rows.append(d_row)
                    df_sl_disp = pd.DataFrame(disp_rows)
                    fmt_sl = {c: "{:.4f}" for c in ("XGB Nat AUC", "LC AUC", "v4.3 AUC", "PR-AUC (v4.3)") if c in df_sl_disp.columns}
                    fmt_sl["DCA NB/1k (v4.3)"] = "{:+.2f}"
                    st.dataframe(df_sl_disp.style.format(fmt_sl, na_rep="-"), width="stretch", hide_index=True, height=580)

                elif tbl_sel == "stress_r0_r5" and tasks_s is not None:
                    c_task = tr("任務", "Task")
                    c_tier = tr("院前分級", "Tier")
                    c_r0, c_r2, c_drop, c_r3, c_comp, c_q = "R0 AUC", "R2 AUC", "R2 Drop", "R3 ECG AUC", "ECG (R2−R5)", "FDR q"
                    detail_rows = []
                    for i in range(len(tasks_s)):
                        rs = tasks_s.iloc[i]
                        t_nm = rs["task_name"]
                        tier_str = (
                            tr("⛔ 棄權", "⛔ Abstain") if i in NOVITALS_ABSTAIN_INDICES
                            else (tr("🟡 缺血壓降級", "🟡 BP-Degraded") if i in NOVITALS_DEGRADED_INDICES else tr("🟢 ECG 補位", "🟢 ECG Backup"))
                        )
                        row_d = {
                            c_task: t_lbl_tbl.get(t_nm, t_nm),
                            c_tier: tier_str,
                            c_r0: float(rs["R0_Full_auc"]),
                            c_r2: float(rs["R2_No_All_Vitals_auc"]),
                            c_drop: float(rs["drop_no_vitals"]),
                            c_r3: float(rs["R3_ECG_Only_auc"]),
                            c_comp: float(rs["delta_ecg_vital_comp"]),
                            c_q: float(rs["delta_ecg_vital_comp_fdr_q"]),
                        }
                        if tasks_r is not None and i < len(tasks_r):
                            rr = tasks_r.iloc[i]
                            row_d.update({
                                "OOF Δb": float(rr["delta_bias_oof"]),
                                "Pred/True": f"{rr['R2_before_ratio_prev']:.2f}x → {rr['R2_after_ratio_prev']:.2f}x",
                                "ECE": f"{rr['R2_before_ece']*100:.2f}% → {rr['R2_after_ece']*100:.2f}%",
                                "FP": f"{int(round(rr['R2_before_dca_fp']))} → {int(round(rr['R2_after_dca_fp']))}",
                                "DCA NB/1k": f"{rr['R2_before_dca_nb_1000']:+.2f} → {rr['R2_after_dca_nb_1000']:+.2f}",
                            })
                        detail_rows.append(row_d)
                    det_df = pd.DataFrame(detail_rows)
                    fmt_d = {c_r0: "{:.4f}", c_r2: "{:.4f}", c_drop: "{:+.4f}", c_r3: "{:.4f}", c_comp: "{:+.4f}", c_q: "{:.3f}"}
                    if "OOF Δb" in det_df.columns:
                        fmt_d["OOF Δb"] = "{:+.4f}"
                    st.dataframe(det_df.style.format(fmt_d), width="stretch", hide_index=True, height=560)

    with st.expander(tr(
        "📚 參考文獻 (References — 基準對照、架構消融、MNAR 校準與 DCA)",
        "📚 References (Baselines, Fusion Ablation, MNAR Recalibration & DCA)",
    ), expanded=False):
        st.markdown(
            """
            * **Tabular Gradient Boosting (XGBoost)**: Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD 2016*, 785–794.
            * **MDS-ED Multimodal Benchmark**: Alcaraz, J. M. L., Bouma, H., & Strodthoff, N. (2025). Enhancing clinical decision support with physiological waveforms. *Computers in Biology and Medicine*, 192, 110196.
            * **FiLM Conditioning & Modality Dropout**: Perez, E., et al. (2018). FiLM: Visual reasoning with a general conditioning layer. *AAAI 2018*; Neverova, N., et al. (2016). Modality dropout. *IEEE TPAMI*, 38(8), 1692–1706.
            * **Implicit Missingness & Informative MNAR**: Le Morvan, M., et al. (2020). *AISTATS 2020*, PMLR 108; Van Ness, M., et al. (2023). *KDD 2023*; Sperrin, M., et al. (2020). *J. Clin. Epidemiol.*, 125, 183–187; Agniel, D., et al. (2018). *BMJ*, 361, k1479.
            * **Intercept Recalibration, DCA & BH-FDR**: Van Calster, B., et al. (2019). *BMC Medicine*, 17(1), 230; Vickers, A. J., & Elkin, E. B. (2006). *Med. Decis. Making*, 26(6), 565–574; Benjamini, Y., & Hochberg, Y. (1995). *JRSS-B*, 57(1), 289–300.
            """
        )


def _render_tab1_dca_interactive_panel(
    comp_prob: float,
    comp_level: int,
    comp_th_red: float,
    comp_th_yellow: float,
    dca_comp_nna_red: float,
    dca_comp_nna_yellow: float,
    dca_nna_scale: float,
    eff_high: np.ndarray,
    n_acute_red: int,
    n_acute_yellow: int,
    test_comp_y,
    active_test_comp_probs,
    lang: str,
):
    """Tab 1 專用：DCA 臨床警報閾值互動控制台（白話前因後果＋情境一鍵切換＋獨立測試集即時後果儀表）。"""
    is_zh = (lang == "zh")
    _min_dca_yel = max(float(dca_comp_nna_red) + 1.0, 4.0)

    def _apply_dca_preset(r_nna: float, y_nna: float, sc: float):
        st.session_state["v43_dca_comp_nna_red"] = float(r_nna)
        st.session_state["v43_dca_comp_nna_yellow"] = float(y_nna)
        st.session_state["v43_dca_nna_scale"] = float(sc)

    _exp_title = (
        "🎚️ 展開調整：DCA 臨床警報閾值互動控制台（救護車「防漏抓 vs. 少假警報」即時權衡）"
        if is_zh else
        "🎚️ Expand: Interactive DCA Alert Threshold Console (Live Trade-off: Catch More vs. Fewer False Alarms)"
    )
    with st.expander(_exp_title, expanded=False):

        # 1) 前因後果白話導覽卡
        if is_zh:
            story_html = (
                f'<div style="border:1px solid rgba(49,51,63,0.14); border-left:4px solid {COLOR_SLATE}; '
                'background:#F4F7FA; padding:10px 14px; border-radius:8px; margin:2px 0 12px 0; '
                'font-size:0.85rem; color:#2B3033; line-height:1.58;">'
                '<div style="margin-bottom:4px;"><strong style="color:#1D3557;">💡 前因（為何用 NNA 而不是死背一個機率數字？）</strong>：'
                '救護現場「多叫一次急救團隊」與「漏掉一位真急重症」的代價不同。<strong>NNA（Number Needed to Alert）</strong>直接代表團隊的臨床底線：'
                '「<strong>每響幾次警報，至少抓到 1 位真正惡化病患就值得</strong>」，系統隨即以 <code>觸發門檻 p_t = 1 ÷ NNA</code> 換算精準紅／黃線。</div>'
                '<div><strong style="color:#1D3557;">⚖️ 後果（拖曳拉桿會發生什麼事？）</strong>：'
                '<span style="color:#8C2D23; font-weight:700;">往右拉（NNA ↑ → 門檻 p_t ↓）</span>＝寧可多看不可漏抓 → <strong>捕獲更多真重症（Recall ↑）</strong>，但空跑假警報也會變多（PPV ↓）；'
                '<span style="color:#3E5C4E; font-weight:700;">往左拉（NNA ↓ → 門檻 p_t ↑）</span>＝非高把握不響鈴 → <strong>每次通報更精準少干擾（PPV ↑）</strong>，但邊緣個案可能降為黃／綠燈（Recall ↓）。</div>'
                '</div>'
            )
        else:
            story_html = (
                f'<div style="border:1px solid rgba(49,51,63,0.14); border-left:4px solid {COLOR_SLATE}; '
                'background:#F4F7FA; padding:10px 14px; border-radius:8px; margin:2px 0 12px 0; '
                'font-size:0.85rem; color:#2B3033; line-height:1.58;">'
                '<div style="margin-bottom:4px;"><strong style="color:#1D3557;">💡 Cause (Why NNA Instead of an Arbitrary Probability Cutoff?)</strong>: '
                'In EMS triage, false-alarm fatigue and missed deterioration carry asymmetric costs. <strong>NNA (Number Needed to Alert)</strong> encodes your exact clinical tolerance—'
                '"how many alerts you are willing to act on to catch 1 true acute event"—directly converting to <code>p_t = 1 ÷ NNA</code>.</div>'
                '<div><strong style="color:#1D3557;">⚖️ Effect (What Happens as You Drag?)</strong>: '
                '<span style="color:#8C2D23; font-weight:700;">Drag Right (NNA ↑ → p_t ↓)</span> = more sensitive → <strong>higher Recall</strong>, more false alarms (lower PPV); '
                '<span style="color:#3E5C4E; font-weight:700;">Drag Left (NNA ↓ → p_t ↑)</span> = stricter → <strong>higher PPV &amp; fewer interruptions</strong>, but borderline cases shift to yellow/green (lower Recall).</div>'
                '</div>'
            )
        if hasattr(st, "html"):
            st.html(story_html)
        else:
            st.markdown(story_html, unsafe_allow_html=True)

        # 2) 一鍵臨床情境預設按鈕
        p_col0, p_col1, p_col2, p_col3 = st.columns([1.05, 1.3, 1.35, 1.35])
        with p_col0:
            st.markdown(
                "<div style='padding-top:6px; font-size:0.84rem; font-weight:700; color:#495057;'>"
                + ("⚡ 快速切換情境：" if is_zh else "⚡ Quick Presets:")
                + "</div>",
                unsafe_allow_html=True,
            )
        with p_col1:
            st.button(
                "🎯 預設平衡 (3 / 8 / 1.0x)" if is_zh else "🎯 Balanced (3 / 8 / 1.0x)",
                key="v43_dca_preset_balanced",
                width="stretch",
                on_click=_apply_dca_preset,
                args=(DEFAULT_DCA_COMP_NNA_RED, DEFAULT_DCA_COMP_NNA_YELLOW, 1.00),
            )
        with p_col2:
            st.button(
                "🛡️ 高敏感防漏抓 (5 / 12 / 1.4x)" if is_zh else "🛡️ High-Recall (5 / 12 / 1.4x)",
                key="v43_dca_preset_sensitive",
                width="stretch",
                on_click=_apply_dca_preset,
                args=(5.0, 12.0, 1.40),
            )
        with p_col3:
            st.button(
                "🔇 精準少干擾 (2.5 / 6 / 0.8x)" if is_zh else "🔇 Low-Noise (2.5 / 6 / 0.8x)",
                key="v43_dca_preset_strict",
                width="stretch",
                on_click=_apply_dca_preset,
                args=(2.5, 6.0, 0.80),
            )

        # 3) 三支核心 DCA 拉桿（橫排三欄＋單一病患即時互動因果回饋）
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            st.slider(
                "🔴 24h 複合紅燈 NNA（每響幾次中 1 次值得通報）" if is_zh else "🔴 24h Composite Red NNA (Alerts per True Event)",
                min_value=2.0, max_value=10.0, step=0.5,
                key="v43_dca_comp_nna_red",
                help=(
                    "決定何時亮起 🔴 紅燈啟動急診急救備援。NNA 越大代表紅線門檻 p_t 越低、越容易提早通報。"
                    if is_zh else
                    "Controls the 🔴 Red resuscitation alert threshold (p_t = 1/NNA). Higher NNA lowers the cutoff for earlier activation."
                ),
            )
            red_pt_pct = 100.0 / max(dca_comp_nna_red, 1.05)
            diff_red_pp = (comp_prob - comp_th_red) * 100.0
            if comp_prob >= comp_th_red:
                pt_red_note = (
                    f"✅ 當前病患 <code>{comp_prob*100:.1f}%</code> 已跨過紅線（<code>+{diff_red_pp:.1f} pp</code>）→ <strong>亮紅燈</strong>"
                    if is_zh else
                    f"✅ Current case (<code>{comp_prob*100:.1f}%</code>) exceeds Red cutoff (<code>+{diff_red_pp:.1f} pp</code>) → <strong>RED</strong>"
                )
            else:
                need_r = 1.0 / max(comp_prob, 1e-4)
                flip_hint = (
                    f"（拉至 NNA ≥ {need_r:.1f} 即轉紅）" if need_r <= 10.0
                    else "（低於拉桿最大敏感度 10%）"
                ) if is_zh else (
                    f"(NNA ≥ {need_r:.1f} flips Red)" if need_r <= 10.0
                    else "(below max slider sensitivity 10%)"
                )
                pt_red_note = (
                    f"距紅線尚差 <code>{abs(diff_red_pp):.1f} pp</code> {flip_hint}"
                    if is_zh else
                    f"<code>{abs(diff_red_pp):.1f} pp</code> below Red cutoff {flip_hint}"
                )
            st.markdown(
                f"<div style='font-size:0.80rem; color:#4A4A4A; line-height:1.45; margin-top:-6px;'>"
                f"<strong>紅線門檻 <code>p_t ≥ {red_pt_pct:.1f}%</code></strong>（響 {dca_comp_nna_red:.1f} 次抓 1 位）<br>{pt_red_note}</div>",
                unsafe_allow_html=True,
            )

        with s_col2:
            st.slider(
                "🟡 24h 複合黃燈 NNA（密切監測容忍度）" if is_zh else "🟡 24h Composite Yellow NNA (Monitoring Tolerance)",
                min_value=_min_dca_yel, max_value=25.0, step=1.0,
                key="v43_dca_comp_nna_yellow",
                help=(
                    "決定何時亮起 🟡 黃燈加強車上監測與到院優先複評。自動鎖定高於紅燈 NNA，確保黃線永遠低於紅線。"
                    if is_zh else
                    "Controls the 🟡 Yellow close-monitoring cutoff (p_t = 1/NNA). Automatically kept above Red NNA."
                ),
            )
            yel_pt_pct = 100.0 / max(dca_comp_nna_yellow, 1.10)
            if comp_level == 2:
                pt_yel_note = (
                    "🔺 當前病患已超過黃線並達 <strong>紅燈區</strong>"
                    if is_zh else "🔺 Current case is above Yellow in the <strong>RED zone</strong>"
                )
            elif comp_level == 1:
                pt_yel_note = (
                    f"🟡 落於 <strong>黃燈監測帶</strong>（<code>{yel_pt_pct:.1f}%–{red_pt_pct:.1f}%</code>）"
                    if is_zh else f"🟡 In <strong>YELLOW watch band</strong> (<code>{yel_pt_pct:.1f}%–{red_pt_pct:.1f}%</code>)"
                )
            else:
                pt_yel_note = (
                    f"🟢 低於黃線 <code>{(comp_th_yellow - comp_prob)*100:.1f} pp</code> → <strong>綠燈常規監護</strong>"
                    if is_zh else f"🟢 <code>{(comp_th_yellow - comp_prob)*100:.1f} pp</code> below Yellow → <strong>GREEN</strong>"
                )
            st.markdown(
                f"<div style='font-size:0.80rem; color:#4A4A4A; line-height:1.45; margin-top:-6px;'>"
                f"<strong>黃線門檻 <code>p_t ≥ {yel_pt_pct:.1f}%</code></strong>（盯 {dca_comp_nna_yellow:.0f} 位抓 1 位）<br>{pt_yel_note}</div>",
                unsafe_allow_html=True,
            )

        with s_col3:
            st.slider(
                "🎛️ 細項 15 任務敏感度倍率（越大越容易亮燈）" if is_zh else "🎛️ 15-Task NNA Sensitivity Scale (Higher = More Sensitive)",
                min_value=0.50, max_value=2.00, step=0.10,
                key="v43_dca_nna_scale",
                help=(
                    "同步縮放下方 8 項核心急重症與 7 項遠期預後的個別 NNA（例如 1.5x 會把 T06 心搏停止紅線從 5.0% 降到 3.3%）。"
                    if is_zh else
                    "Uniformly scales per-task NNA across all 15 endpoints (e.g., 1.5x lowers T06 Cardiac Arrest red cutoff from 5.0% to 3.3%)."
                ),
            )
            t06_red_pct = float(eff_high[5]) * 100.0 if len(eff_high) > 5 else 5.0
            t05_red_pct = float(eff_high[4]) * 100.0 if len(eff_high) > 4 else 16.7
            st.markdown(
                f"<div style='font-size:0.80rem; color:#4A4A4A; line-height:1.45; margin-top:-6px;'>"
                + (
                    f"連動門檻：<strong>T06 驟停 ≥ <code>{t06_red_pct:.2f}%</code></strong> ｜ <strong>T05 插管 ≥ <code>{t05_red_pct:.1f}%</code></strong><br>"
                    f"此病患 8 項急重症亮燈：<strong>🔴 {n_acute_red} 項 ｜ 🟡 {n_acute_yellow} 項</strong>"
                    if is_zh else
                    f"Active cutoffs: <strong>T06 Arrest ≥ <code>{t06_red_pct:.2f}%</code></strong> | <strong>T05 MV ≥ <code>{t05_red_pct:.1f}%</code></strong><br>"
                    f"Acute 8 endpoints on this case: <strong>🔴 {n_acute_red} | 🟡 {n_acute_yellow}</strong>"
                )
                + "</div>",
                unsafe_allow_html=True,
            )

        # 4) 獨立測試集即時實戰後果條（拖動拉桿毫秒級重算全群體影響）
        dca_red_live = compute_dca_net_benefit(test_comp_y, active_test_comp_probs, comp_th_red)
        dca_yel_live = compute_dca_net_benefit(test_comp_y, active_test_comp_probs, comp_th_yellow)
        if dca_red_live is not None and dca_yel_live is not None:
            emp_nna_red = 100.0 / max(dca_red_live["ppv_pct"], 0.1)
            nb_r_1k = dca_red_live["nb_model"] * 1000.0
            nb_gain_1k = dca_red_live["nb_gain"] * 1000.0
            nb_ok = (dca_red_live["nb_model"] > 0.0) and (dca_red_live["nb_gain"] >= 0.0)
            nb_col = "#3E5C4E" if nb_ok else "#8C2D23"
            nb_tag = (
                f"✅ 淨效益為正（優於全通報/不通報 +{nb_gain_1k:.1f}/千人）" if nb_ok
                else f"⚠️ 假警報成本過高（相對基準 {nb_gain_1k:+.1f}/千人）"
            ) if is_zh else (
                f"✅ Positive net benefit (+{nb_gain_1k:.1f}/1k over baseline)" if nb_ok
                else f"⚠️ Excess false-alarm burden ({nb_gain_1k:+.1f}/1k)"
            )
            strip_hdr = (
                "📊 當前拉桿在獨立測試集（全體急診群體）之即時實戰後果："
                if is_zh else
                "📊 Live Hold-out Population Consequences at Current Slider Settings:"
            )
            cards_live = (
                f'<div style="margin-top:10px; padding-top:8px; border-top:1px dashed rgba(49,51,63,0.16);">'
                f'<div style="font-size:0.79rem; font-weight:700; color:#555B61; margin-bottom:6px;">{strip_hdr}</div>'
                '<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:8px;">'
                f'<div style="background:#FAF2F0; border:1px solid rgba(184,80,66,0.22); border-radius:8px; padding:8px 10px;">'
                f'<div style="font-size:0.75rem; color:#6E3B35; font-weight:700;">{"🔴 紅燈警報量 & 命中率" if is_zh else "🔴 Red Volume & PPV"}</div>'
                f'<div style="font-size:1.08rem; font-weight:800; color:#8C2D23;">{dca_red_live["alert_pct"]:.1f}% <span style="font-size:0.78rem; font-weight:600;">(PPV {dca_red_live["ppv_pct"]:.1f}%)</span></div>'
                f'<div style="font-size:0.74rem; color:#5C636A;">{"實測每響 " + f"{emp_nna_red:.1f}" + " 次中 1 位真重症" if is_zh else f"Empirical ~{emp_nna_red:.1f} alerts per true event"}</div></div>'
                f'<div style="background:#FAF2F0; border:1px solid rgba(184,80,66,0.22); border-radius:8px; padding:8px 10px;">'
                f'<div style="font-size:0.75rem; color:#6E3B35; font-weight:700;">{"🎯 紅燈真重症捕獲率" if is_zh else "🎯 Red Event Capture"}</div>'
                f'<div style="font-size:1.08rem; font-weight:800; color:#8C2D23;">{dca_red_live["recall_pct"]:.1f}%</div>'
                f'<div style="font-size:0.74rem; color:#5C636A;">{"提前通報啟動重症急救團隊" if is_zh else "Pre-notified for resuscitation"}</div></div>'
                f'<div style="background:#FBF7EE; border:1px solid rgba(212,154,74,0.28); border-radius:8px; padding:8px 10px;">'
                f'<div style="font-size:0.75rem; color:#7A5618; font-weight:700;">{"🟡 黃＋紅總攔截範圍" if is_zh else "🟡 Yellow+Red Coverage"}</div>'
                f'<div style="font-size:1.08rem; font-weight:800; color:#8C5E1A;">{dca_yel_live["recall_pct"]:.1f}% <span style="font-size:0.78rem; font-weight:600;">({"前" if is_zh else "Top"} {dca_yel_live["alert_pct"]:.1f}%)</span></div>'
                f'<div style="font-size:0.74rem; color:#5C636A;">{"車上密切監測＋優先複評涵蓋" if is_zh else "Captured by red + yellow watch"}</div></div>'
                f'<div style="background:#F2F7F4; border:1px solid rgba(107,144,128,0.28); border-radius:8px; padding:8px 10px;">'
                f'<div style="font-size:0.75rem; color:#3E5C4E; font-weight:700;">{"📐 紅線 DCA 臨床淨效益" if is_zh else "📐 Red DCA Net Benefit"}</div>'
                f'<div style="font-size:1.08rem; font-weight:800; color:{nb_col};">{nb_r_1k:+.1f} <span style="font-size:0.76rem; font-weight:600;">{"/千人" if is_zh else "/1k pts"}</span></div>'
                f'<div style="font-size:0.74rem; color:{nb_col};">{nb_tag}</div></div>'
                '</div></div>'
            )
            if hasattr(st, "html"):
                st.html(cards_live)
            else:
                st.markdown(cards_live, unsafe_allow_html=True)


# ==========================================
# 7. 主介面邏輯 (完整雙語版，5 分頁)
# ==========================================
def main():
    require_password_gate()
    inject_morandi_xai_css()

    cur_lang = get_lang()
    is_zh = (cur_lang == "zh")

    st.title(tr(
        "🚑 到院前 12 導程心電圖與多模態急診惡化預警系統 (v4.3 複合風險＋DCA 版)",
        "🚑 Pre-hospital 12-Lead ECG & Multimodal ED Deterioration CDSS (v4.3 Composite + DCA)",
    ))
    st.caption(tr(
        "架構：GPU 零相位濾波 + `QRS-Gated DAE v2 (aVF/aVL 修復版)` + 5-Fold `DebiasedPrehospitalCrossAttnNetV43` "
        "+ **24h 急重症複合風險主儀表 & OOF 受控警報配額（風險百分位 / 基線風險倍數）**",
        "Architecture: GPU Zero-Phase Filter + `QRS-Gated DAE v2 (aVF/aVL Fixed)` + 5-Fold `DebiasedPrehospitalCrossAttnNetV43` "
        "+ **24h Acute Composite Risk Dashboard & OOF Controlled Alert Quota (Percentile / Baseline Lift)**",
    ))

    if not SCHEMA_PATH.exists():
        st.error(tr(
            f"❌ 找不到 `{SCHEMA_PATH}`！請先確認階段 1 `tabular_data_v3_trauma.py` 已執行完成。",
            f"❌ `{SCHEMA_PATH}` not found! Please ensure Stage 1 `tabular_data_v3_trauma.py` has been executed.",
        ))
        return

    artifact_sig = get_v43_artifact_signature()
    cfg, schema = load_v43_configs(artifact_sig)
    (
        ecg_mmap,
        transpose_needed,
        test_df,
        dims,
        global_scaler,
        fold_scalers,
        baseline_prev_pct,
        has_full_calibration,
        final_temps,
        final_biases,
        ref_test_probs_cal,
        youden_thresholds,
        youden_recalls,
        youden_specs,
        ensemble_mode,
        guardrail_tasks,
        dae_hash_info,
        oof_ref_bundle,
    ) = load_datasets_and_calibration(cfg, schema, artifact_sig)

    df_summary = load_evaluation_summary(tuple(baseline_prev_pct.tolist()), artifact_sig)
    df_summary["clinical_name"] = df_summary["task_id"].map(lambda tid: get_task_name(tid, lang=cur_lang))
    models, loaded_folds, device = load_5fold_v43_models(cfg, dims, artifact_sig)

    if len(models) == 0:
        st.error(tr(
            f"❌ 在 `{MODEL_DIR}` 中找不到任何 v4.3 Fold 權重 (`{FOLD_WEIGHT_PREFIX}_fold1~5.pth`)！",
            f"❌ No v4.3 fold weights (`{FOLD_WEIGHT_PREFIX}_fold1~5.pth`) found in `{MODEL_DIR}`!",
        ))
        return

    use_prob_space_ensemble = (ensemble_mode == "prob_avg_after_fold_cal")

    # ---------------- 側邊欄 ----------------
    with st.sidebar:
        def _on_sidebar_lang_change():
            new_l = st.session_state["cdss_lang"]
            st.session_state["v43_tcav_lang"] = new_l

        st.radio(
            "🌐 介面語言 / Language",
            options=["zh", "en"],
            format_func=lambda x: "繁體中文" if x == "zh" else "English",
            horizontal=True,
            key="cdss_lang",
            on_change=_on_sidebar_lang_change,
        )

        st.header(tr("⚙️ 臨床檢傷設定 (v4.3)", "⚙️ Clinical Triage Settings (v4.3)"))
        cal_badge = (
            tr("✅ Cross-Fitted Logit 校準 + 臨床單調性", "✅ Cross-Fitted Logit Calibration + Monotonicity")
            if has_full_calibration
            else tr("⚠️ 未偵測全局校準檔", "⚠️ Global calibration file not found")
        )
        ens_badge = (
            tr("✅ 機率空間集成 (先單折校準再平均，防尾端低估)", "✅ Probability-Space Ensemble (Calibrate-then-Average)")
            if use_prob_space_ensemble
            else tr("ℹ️ Logit 平均後校準 (舊版 npz 相容模式)", "ℹ️ Logit-Average-then-Calibrate (Legacy Mode)")
        )
        dae_fp = dae_hash_info["primary_fp"]
        dae_fp_badge = (
            tr(f"✅ `{dae_fp}` (跨 {dae_hash_info['n_checked']} 項組件一致)", f"✅ `{dae_fp}` (Consistent across {dae_hash_info['n_checked']} artifacts)")
            if dae_hash_info["consistent"]
            else tr(f"❌ 指紋不一致 (`{' / '.join(dae_hash_info['unique_fps'])}`)", f"❌ Hash Mismatch (`{' / '.join(dae_hash_info['unique_fps'])}`)")
        )
        lead_badge = (
            tr("✅ 4=aVF, 5=aVL (物理驗算通過)", "✅ 4=aVF, 5=aVL (Physics Verified)")
            if cfg.get("lead_order_verified", False)
            else tr("ℹ️ MIMIC-IV 原生順序 (4=aVF, 5=aVL)", "ℹ️ MIMIC-IV Native Order (4=aVF, 5=aVL)")
        )
        guard_str = ", ".join(sorted(guardrail_tasks.keys())) if len(guardrail_tasks) > 0 else tr("無", "None")
        clin_cat_badge = ", ".join(dims["kept_clin_cat_names"]) if dims["num_clin_cat"] > 0 else tr("無 (純連續生理)", "None (Continuous Only)")
        esi_badge = "No-ESI" if bool(cfg.get("drop_esi", True)) else tr("含 ESI", "With ESI")
        emb_std_badge = (
            tr(f"✅ 統一 std={dae_hash_info['emb_std_val']:.2f}", f"✅ Unified std={dae_hash_info['emb_std_val']:.2f}")
            if dae_hash_info.get("emb_std_consistent", True)
            else tr("❌ 跨折不一致", "❌ Cross-fold mismatch")
        )

        with st.expander(tr(f"✅ 已載入 {len(models)} 個 v4.3 Fold 權重（點擊展開詳情）", f"✅ Loaded {len(models)} v4.3 Fold Weights (Details)"), expanded=False):
            st.success(
                f"{tr('模型', 'Model')}: `ResNet-SE + 2L-Transformer + PLR` (Folds: {loaded_folds})\n\n"
                f"{tr('導程', 'Leads')}: {lead_badge}\n\n"
                f"{tr('DAE v2 指紋', 'DAE v2 Hash')}: {dae_fp_badge}\n\n"
                f"{tr('集成', 'Ensemble')}: {ens_badge}\n\n"
                f"{tr('護欄紅線', 'Guardrails')}: `{guard_str}`\n\n"
                f"{tr('特徵', 'Features')}: `{'NanFlags=0' if not cfg.get('use_missing_flags', True) else 'NanFlags=On'} / {esi_badge} / Cat: {clin_cat_badge}`\n\n"
                f"{tr('Emb 尺度', 'Emb Init Scale')}: {emb_std_badge}\n\n"
                f"{tr('盲蔽', 'Blinding')}: `{tr('性別/種族 100% 盲蔽', 'Gender/Ethnicity 100% Blinded')}`\n\n{cal_badge}"
            )
            col_btn1, col_btn2 = st.columns([1.45, 1.0])
            with col_btn1:
                if st.button(tr("🔄 重載最新權重", "🔄 Reload Weights"), width="stretch"):
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.rerun()
            with col_btn2:
                if st.button(tr("🔒 登出鎖定", "🔒 Sign Out"), width="stretch"):
                    log_event("AUTH_LOGOUT", "manual_logout")
                    st.session_state["cdss_authenticated"] = False
                    st.rerun()

        if not dae_hash_info["consistent"]:
            def _fmt_hash_src(k_name: str) -> str:
                if k_name == "DAE_weight_file":
                    return tr("DAE 權重檔", "DAE Weights")
                return k_name
            mismatch_lines = "  \n".join(f"• `{_fmt_hash_src(k)}`: `{v}`" for k, v in dae_hash_info["sources"].items())
            st.error(tr(
                f"❌ **偵測到 DAE v2 權重指紋跨組件不一致！**\n\n"
                f"請確認硬碟中的 DAE 權重、各折 `meta.npz` 與校準檔皆來自同一版訓練：\n\n{mismatch_lines}",
                f"❌ **DAE v2 weight hash mismatch detected across artifacts!**\n\n"
                f"Please verify that the DAE weights, fold `meta.npz` files, and calibration artifacts come from the same training run:\n\n{mismatch_lines}",
            ))

        max_idx = len(test_df) - 1
        test_catalog = oof_ref_bundle["test_catalog"]

        if st.session_state.get("v43_test_row_input") is None:
            st.session_state["v43_test_row_input"] = 0
        try:
            _row_init_v = int(st.session_state["v43_test_row_input"])
        except (TypeError, ValueError):
            _row_init_v = 0
        st.session_state["v43_test_row_input"] = int(np.clip(_row_init_v, 0, max_idx))

        cur_red_q = float(st.session_state.get("v43_red_quota_pct", DEFAULT_RED_QUOTA_PCT))
        cur_yellow_q = max(float(st.session_state.get("v43_yellow_quota_pct", max(DEFAULT_YELLOW_QUOTA_PCT, cur_red_q + 2.0))), cur_red_q + 2.0)

        # 使用固定語系無關 key: DCA / PR / OFFICIAL
        cur_triage_mode = str(st.session_state.get("v43_triage_mode_key", "DCA"))
        cur_dca_r_nna = float(st.session_state.get("v43_dca_comp_nna_red", DEFAULT_DCA_COMP_NNA_RED))
        cur_dca_y_nna = max(float(st.session_state.get("v43_dca_comp_nna_yellow", DEFAULT_DCA_COMP_NNA_YELLOW)), cur_dca_r_nna + 1.0)
        cur_dca_scale = float(st.session_state.get("v43_dca_nna_scale", 1.0))
        cur_low_scale = float(st.session_state.get("v43_low_scale", 1.0))
        cur_high_scale = float(st.session_state.get("v43_high_scale", 1.0))

        _oof_comp_s = oof_ref_bundle["oof_comp_sorted"]
        _oof_task_s = oof_ref_bundle["oof_task_sorted"]
        _has_oof_s = bool(oof_ref_bundle["has_oof_ref"]) and (_oof_comp_s is not None)

        if cur_triage_mode == "DCA":
            _cat_comp_red = 1.0 / max(cur_dca_r_nna, 1.05)
            _cat_comp_yel = 1.0 / max(cur_dca_y_nna, 1.10)
            _cat_t06_red = 1.0 / max(TASK_DCA_NNA_CONFIG[5][0] * cur_dca_scale, 1.05)
            _cat_t06_yel = min(1.0 / max(TASK_DCA_NNA_CONFIG[5][1] * cur_dca_scale, 1.10), _cat_t06_red * 0.95)
            _cat_mode_short = "DCA"
        elif cur_triage_mode == "PR" and _has_oof_s:
            _cat_comp_red = float(np.quantile(_oof_comp_s, 1.0 - cur_red_q / 100.0))
            _cat_comp_yel = float(np.quantile(_oof_comp_s, 1.0 - cur_yellow_q / 100.0))
            _cat_t06_red = float(np.quantile(_oof_task_s[:, 5], 1.0 - cur_red_q / 100.0))
            _cat_t06_yel = float(np.quantile(_oof_task_s[:, 5], 1.0 - cur_yellow_q / 100.0))
            _cat_mode_short = f"PR Top {cur_red_q:.1f}%/{cur_yellow_q:.0f}%"
        else:
            _cat_comp_red = float(np.quantile(_oof_comp_s, 1.0 - cur_red_q / 100.0)) if _has_oof_s else 0.35
            _cat_comp_yel = float(np.quantile(_oof_comp_s, 1.0 - cur_yellow_q / 100.0)) if _has_oof_s else 0.15
            _cat_t06_red = float(np.clip(float(df_summary["optimal_threshold"].iloc[5]) * cur_high_scale, 2e-4, 0.999))
            _cat_t06_yel = float(np.clip(float(youden_thresholds[5]) * cur_low_scale, 1e-5, _cat_t06_red * 0.95))
            _cat_mode_short = tr("官方雙閾值", "Official Dual-Threshold")

        active_test_catalog = augment_catalog_with_fp_fn(
            test_catalog,
            comp_th_red=_cat_comp_red,
            comp_th_yellow=_cat_comp_yel,
            t06_th_red=_cat_t06_red,
            t06_th_yellow=_cat_t06_yel,
            lang=cur_lang,
        )

        # ---------------- 索引區 (常駐展開) ----------------
        st.subheader(tr(f"🔍 全測試集標籤分類檢索 ({len(test_df):,} 筆)", f"🔍 Hold-out Test Case Search ({len(test_df):,})"))

        cat_order = active_test_catalog["category_order"]
        cat_labels = active_test_catalog["category_labels"]
        if st.session_state.get("v43_search_cat") not in cat_order:
            st.session_state["v43_search_cat"] = "ALL"

        search_cat = _synced_selectbox(
            tr("📂 標籤分類", "📂 Label Category"),
            options=cat_order,
            state_key="v43_search_cat",
            format_func=lambda k: cat_labels[k],
            default="ALL",
        )
        if search_cat in ("FP_COMP_RED", "FP_COMP_ANY", "FN_COMP"):
            st.caption(tr(
                f"📌 假陽/假陰性基準（{_cat_mode_short}）：24h 紅線 ≥ `{_cat_comp_red*100:.1f}%`｜黃線 ≥ `{_cat_comp_yel*100:.1f}%`",
                f"📌 FP/FN Basis ({_cat_mode_short}): 24h Red ≥ `{_cat_comp_red*100:.1f}%` | Yellow ≥ `{_cat_comp_yel*100:.1f}%`",
            ))
        elif search_cat in ("FP_T06", "FN_T06"):
            st.caption(tr(
                f"📌 假陽/假陰性基準（{_cat_mode_short}）：T06 紅線 ≥ `{_cat_t06_red*100:.2f}%`｜黃線 ≥ `{_cat_t06_yel*100:.2f}%`",
                f"📌 FP/FN Basis ({_cat_mode_short}): T06 Red ≥ `{_cat_t06_red*100:.2f}%` | Yellow ≥ `{_cat_t06_yel*100:.2f}%`",
            ))

        zone_options = ["ALL_ZONES", "RED", "YELLOW", "RED_OR_YELLOW", "GREEN"]
        zone_labels = {
            "ALL_ZONES": tr("全部風險分層", "All Risk Tiers"),
            "RED": tr(f"🔴 僅紅燈 (Top {cur_red_q:.1f}%)", f"🔴 Red Only (Top {cur_red_q:.1f}%)"),
            "YELLOW": tr(f"🟡 僅黃燈 (Top {cur_red_q:.1f}%–{cur_yellow_q:.0f}%)", f"🟡 Yellow Only (Top {cur_red_q:.1f}%–{cur_yellow_q:.0f}%)"),
            "RED_OR_YELLOW": tr(f"🔴+🟡 紅或黃燈 (Top {cur_yellow_q:.0f}%)", f"🔴+🟡 Red or Yellow (Top {cur_yellow_q:.0f}%)"),
            "GREEN": tr(f"🟢 僅綠燈 (PR < {100.0 - cur_yellow_q:.0f})", f"🟢 Green Only (PR < {100.0 - cur_yellow_q:.0f})"),
        }
        if st.session_state.get("v43_search_zone") not in zone_options:
            st.session_state["v43_search_zone"] = "ALL_ZONES"

        search_zone = _synced_selectbox(
            tr("🚦 燈號篩選", "🚦 Traffic-Light Filter"),
            options=zone_options,
            state_key="v43_search_zone",
            format_func=lambda k: zone_labels[k],
            default="ALL_ZONES",
        )

        sort_options = ["SMART_DESC", "COMP_DESC", "RISK_ASC", "IDX_ASC"]
        sort_labels = {
            "SMART_DESC": (
                tr("風險高 → 低（單項優先）", "Risk High → Low (Task First)")
                if (search_cat.startswith("TASK_") or search_cat in ("FP_T06", "FN_T06"))
                else tr("24h 複合風險：高 → 低", "24h Composite Risk: High → Low")
            ),
            "COMP_DESC": tr("24h 複合風險：高 → 低", "24h Composite Risk: High → Low"),
            "RISK_ASC": tr("風險低 → 高", "Risk Low → High"),
            "IDX_ASC": tr("索引小 → 大", "Index Ascending"),
        }
        if st.session_state.get("v43_search_sort") not in sort_options:
            st.session_state["v43_search_sort"] = "SMART_DESC"

        search_sort = _synced_selectbox(
            tr("↕️ 排序方式", "↕️ Sort By"),
            options=sort_options,
            state_key="v43_search_sort",
            format_func=lambda k: sort_labels[k],
            default="SMART_DESC",
        )

        filtered_indices, active_prs, active_probs, pr_scope_label, single_task_idx = filter_test_catalog(
            active_test_catalog,
            category_key=search_cat,
            zone_key=search_zone,
            sort_key=search_sort,
            red_quota_pct=cur_red_q,
            yellow_quota_pct=cur_yellow_q,
            lang=cur_lang,
        )
        n_matched = int(len(filtered_indices))
        match_pct = 100.0 * n_matched / max(len(test_df), 1)

        cur_row_idx = int(st.session_state["v43_test_row_input"])
        match_pos_arr = np.where(filtered_indices == cur_row_idx)[0] if n_matched > 0 else np.zeros((0,), dtype=np.int64)
        cur_match_pos = int(match_pos_arr[0]) if len(match_pos_arr) > 0 else -1

        page_size = TEST_CATALOG_PAGE_SIZE
        n_pages = max(1, math.ceil(n_matched / page_size))
        cur_filter_sig = (search_cat, search_zone, search_sort, round(cur_red_q, 2), round(cur_yellow_q, 2), cur_triage_mode, round(_cat_comp_red, 4), round(_cat_comp_yel, 4), round(_cat_t06_red, 4))
        if st.session_state.get("v43_last_filter_sig") != cur_filter_sig:
            st.session_state["v43_last_filter_sig"] = cur_filter_sig
            st.session_state["v43_search_page"] = (cur_match_pos // page_size) + 1 if cur_match_pos >= 0 else 1

        if "v43_search_page" not in st.session_state:
            st.session_state["v43_search_page"] = 1
        st.session_state["v43_search_page"] = int(np.clip(int(st.session_state["v43_search_page"]), 1, n_pages))

        st.caption(
            tr(f"符合：**`{n_matched:,}`** / {len(test_df):,}（`{match_pct:.2f}%`）", f"Matched: **`{n_matched:,}`** / {len(test_df):,} (`{match_pct:.2f}%`)")
            + (tr(f"｜第 `{cur_match_pos + 1:,}` 筆", f" | #{cur_match_pos + 1:,}") if cur_match_pos >= 0 else "")
        )

        def _step_filtered_case(delta: int):
            if n_matched <= 0:
                return
            next_pos = (cur_match_pos + delta) % n_matched if cur_match_pos >= 0 else (0 if delta > 0 else n_matched - 1)
            next_idx = int(filtered_indices[next_pos])
            st.session_state["v43_test_row_input"] = next_idx
            st.session_state["v43_search_page"] = (next_pos // page_size) + 1
            st.session_state["v43_search_case_sel"] = next_idx

        col_nav1, col_nav2 = st.columns(2)
        with col_nav1:
            st.button(tr("◀ 上一筆", "◀ Prev"), width="stretch", disabled=(n_matched == 0), on_click=_step_filtered_case, args=(-1,))
        with col_nav2:
            st.button(tr("下一筆 ▶", "Next ▶"), width="stretch", disabled=(n_matched == 0), on_click=_step_filtered_case, args=(1,))

        if n_pages > 1:
            page_num = int(st.number_input(tr(f"頁碼 (1 ~ {n_pages})", f"Page (1 ~ {n_pages})"), min_value=1, max_value=n_pages, step=1, key="v43_search_page"))
        else:
            page_num = 1

        p_start = (page_num - 1) * page_size
        p_end = min(n_matched, p_start + page_size)
        page_indices = filtered_indices[p_start:p_end]

        page_label_map = {
            int(t_idx): format_catalog_case_label(
                rank_no=p_start + offset_i + 1,
                test_idx=int(t_idx),
                catalog=active_test_catalog,
                active_prs=active_prs,
                active_probs=active_probs,
                single_task_idx=single_task_idx,
                red_quota_pct=cur_red_q,
                yellow_quota_pct=cur_yellow_q,
                lang=cur_lang,
            )
            for offset_i, t_idx in enumerate(page_indices)
        }
        page_keys = ["CUSTOM"] + [int(i) for i in page_indices]
        st.session_state["v43_search_case_sel"] = cur_row_idx if cur_row_idx in page_label_map else "CUSTOM"

        def _on_search_case_change():
            sel_val = st.session_state.get("v43_search_case_sel", "CUSTOM")
            if sel_val is None or sel_val == "CUSTOM":
                return
            try:
                row_num = int(sel_val)
            except (TypeError, ValueError):
                return
            st.session_state["v43_test_row_input"] = int(np.clip(row_num, 0, max_idx))

        def _on_test_row_input_change():
            raw_v = st.session_state.get("v43_test_row_input", 0)
            if raw_v is None:
                st.session_state["v43_test_row_input"] = 0
                return
            try:
                row_v = int(raw_v)
            except (TypeError, ValueError):
                return
            if n_matched > 0:
                hit_pos = np.where(filtered_indices == row_v)[0]
                if len(hit_pos) > 0:
                    st.session_state["v43_search_page"] = (int(hit_pos[0]) // page_size) + 1

        if n_matched > 0:
            custom_placeholder = tr(
                f"— 選擇本頁個案（第 {p_start + 1:,}–{p_end:,} 筆，目前 #{cur_row_idx}）—",
                f"— Select Case ({p_start + 1:,}–{p_end:,}, Current #{cur_row_idx}) —",
            )
            _synced_selectbox(
                tr("📋 檢索結果清單", "📋 Search Results"),
                options=page_keys,
                state_key="v43_search_case_sel",
                format_func=lambda k: custom_placeholder if (k == "CUSTOM" or k is None) else page_label_map.get(k, f"#{k}"),
                default="CUSTOM",
                on_change=_on_search_case_change,
            )
        else:
            st.info(tr("此條件無符合個案，請放寬篩選。", "No matching cases. Please broaden the filters."))

        selected_test_row = int(
            st.number_input(
                tr(f"病患索引 (0 ~ {max_idx})", f"Patient Index (0 ~ {max_idx})"),
                min_value=0, max_value=max_idx, step=1,
                key="v43_test_row_input",
                on_change=_on_test_row_input_change,
            )
        )

        row_data = test_df.iloc[selected_test_row]
        study_id = row_data.get("study_id", selected_test_row)
        subject_id = row_data.get("subject_id", "N/A")
        npy_idx = int(row_data.get("npy_index", selected_test_row))
        log_event("VIEW_CASE", f"row={selected_test_row} | study_id={study_id} | subject_id={subject_id} | npy={npy_idx}", dedup_key="view_case")

        demo_cat_raw = np.asarray(row_data["demo_cat_features"], dtype=np.float32)
        demo_desc_parts = []
        for d_name, d_val in zip(schema["demo_cat_features"], demo_cat_raw):
            if np.isnan(d_val):
                lbl = tr("缺失", "Missing")
            elif "gender" in d_name:
                lbl = get_gender_label(int(round(d_val)), lang=cur_lang)
            elif "ethnicity" in d_name:
                lbl = get_ethnicity_label(int(round(d_val)), lang=cur_lang)
            else:
                lbl = str(int(round(d_val)))
            demo_desc_parts.append(f"{d_name.replace('demographics_', '')}: `{lbl}`")

        trauma_meta_str = ""
        if "is_trauma" in row_data.index and pd.notna(row_data["is_trauma"]):
            trauma_meta_str = tr(" ｜ 🩹 **急性創傷**", " | 🩹 **Acute Trauma**") if int(row_data["is_trauma"]) == 1 else tr(" ｜ 🫀 非創傷", " | 🫀 Non-Trauma")
        st.caption(
            f"Study `{study_id}` | Subject `{subject_id}` | NPY `{npy_idx}`{trauma_meta_str}  \n"
            f"{tr('盲蔽屬性', 'Blinded Attrs')}: {' / '.join(demo_desc_parts)}"
        )

        # ---------------- Tabular Data 折頁 ----------------
        raw_demo_cont = np.asarray(row_data["demo_cont_features"], dtype=np.float32)
        raw_clin_cat = np.asarray(row_data["clin_cat_features"], dtype=np.float32)
        raw_clin_cont = np.asarray(row_data["clin_cont_features"], dtype=np.float32)

        custom_demo_cont = raw_demo_cont.copy()
        custom_clin_cat = raw_clin_cat.copy()
        custom_clin_cont = raw_clin_cont.copy()

        orig_raw_k = dims["orig_clin_cont_raw_k"]
        clin_cont_names = schema["clin_cont_features"]
        nan_flag_names = clin_cont_names[orig_raw_k:]

        _tab_exp_title = (
            tr("🎛️ 院前生命徵象與創傷狀態微調 (No-ESI)", "🎛️ Pre-hospital Vitals & Trauma Override (No-ESI)")
            if dims["num_clin_cat"] > 0
            else tr("🎛️ 院前生命徵象微調 (純生理訊號)", "🎛️ Pre-hospital Vitals Override (Continuous)")
        )
        with st.expander(_tab_exp_title, expanded=False):
            enable_manual_override = st.toggle(
                tr("✏️ 啟用反事實微調 (覆寫原始數值)", "✏️ Enable Counterfactual Override"),
                value=False,
                help=tr("關閉時 100% 送入原始特徵，與離線 npz 完全一致。", "When off, raw test features are fed directly to match offline npz."),
            )
            if enable_manual_override:
                for i, d_name in enumerate(schema["demo_cont_features"]):
                    lbl = get_feature_label(d_name, lang=cur_lang)
                    is_miss_init = bool(np.isnan(raw_demo_cont[i]))
                    val_init = float(global_scaler["demo_median"][i] if is_miss_init else raw_demo_cont[i])
                    val_new = st.number_input(
                        f"{lbl} (Mean={global_scaler['demo_mean'][i]:.1f})",
                        value=val_init, step=1.0, format="%.2f",
                        key=f"v43_dcont_{selected_test_row}_{i}",
                    )
                    custom_demo_cont[i] = np.nan if (is_miss_init and np.isclose(val_new, val_init)) else val_new

                for orig_i, c_name in zip(dims["keep_clin_cat_idx"], dims["kept_clin_cat_names"]):
                    lbl = get_feature_label(c_name, lang=cur_lang)
                    is_miss_init = bool(np.isnan(raw_clin_cat[orig_i]))
                    raw_int = None if is_miss_init else int(round(float(raw_clin_cat[orig_i])))
                    if c_name == "clin_is_trauma":
                        opts = [0, 1, "MISSING"]
                        def_idx = 2 if is_miss_init else (1 if raw_int == 1 else 0)
                        chosen = _synced_radio(
                            f"🩹 {lbl}",
                            options=opts,
                            state_key=f"v43_trauma_{selected_test_row}_{orig_i}",
                            default=opts[def_idx],
                            format_func=lambda x: tr("非創傷 (Non-Trauma)", "Non-Trauma") if x == 0 else (tr("急性創傷 (Trauma)", "Acute Trauma") if x == 1 else tr("未知 / 遮蔽 (Token 0)", "Unknown / Masked (Token 0)")),
                            horizontal=True,
                        )
                        custom_clin_cat[orig_i] = np.nan if chosen == "MISSING" else float(chosen)
                    else:
                        base_vals = sorted(set([1, 2, 3, 4, 5] + ([raw_int] if raw_int is not None else [])))
                        opts = ["MISSING"] + base_vals
                        def_idx = 0 if is_miss_init else opts.index(raw_int)
                        chosen = _synced_selectbox(
                            lbl,
                            options=opts,
                            state_key=f"v43_ccat_{selected_test_row}_{orig_i}",
                            default=opts[def_idx],
                            format_func=lambda x: tr("缺失 (NaN)", "Missing (NaN)") if x == "MISSING" else tr(f"第 {x} 級", f"Level {x}"),
                        )
                        custom_clin_cat[orig_i] = np.nan if chosen == "MISSING" else float(chosen)
                        nan_col = f"{c_name}_nan"
                        if nan_col in nan_flag_names:
                            custom_clin_cont[orig_raw_k + nan_flag_names.index(nan_col)] = 1.0 if chosen == "MISSING" else 0.0

                for i in range(orig_raw_k):
                    c_name = clin_cont_names[i]
                    lbl = get_feature_label(c_name, lang=cur_lang)
                    is_miss_init = bool(np.isnan(raw_clin_cont[i]))
                    col_a, col_b = st.columns([2.2, 1.0])
                    with col_b:
                        mark_missing = st.checkbox(tr("缺失", "NaN"), value=is_miss_init, key=f"v43_cmiss_{selected_test_row}_{i}")
                    with col_a:
                        val_init = float(global_scaler["clin_median"][i] if is_miss_init else raw_clin_cont[i])
                        val_new = st.number_input(
                            f"{lbl} (Med={global_scaler['clin_median'][i]:.1f})",
                            value=val_init, step=1.0, format="%.2f",
                            disabled=mark_missing,
                            key=f"v43_ccont_{selected_test_row}_{i}",
                        )
                    custom_clin_cont[i] = np.nan if mark_missing else val_new
                    nan_col = f"{c_name}_nan"
                    if nan_col in nan_flag_names:
                        custom_clin_cont[orig_raw_k + nan_flag_names.index(nan_col)] = 1.0 if mark_missing else 0.0

        # ---------------- DCA / PR / 官方雙閾值折頁 ----------------
        has_oof_ref = bool(oof_ref_bundle["has_oof_ref"])
        with st.expander(tr("🚦 臨床淨效益閾值 (DCA / NNA) 與配額設定", "🚦 Clinical Net Benefit (DCA / NNA) & Quota"), expanded=False):
            triage_mode_keys = ["DCA", "PR", "OFFICIAL"] if has_oof_ref else ["DCA", "OFFICIAL"]
            triage_mode_labels = {
                "DCA": tr("臨床淨效益閾值（DCA / NNA，推薦）", "Decision Curve Analysis (DCA / NNA, Recommended)"),
                "PR": tr("受控警報配額（風險百分位 PR）", "Controlled Alert Quota (OOF Percentile)"),
                "OFFICIAL": tr("v4.3 官方雙閾值（Youden / Rule-in）", "v4.3 Official Dual-Threshold (Youden / Rule-in)"),
            }
            triage_mode = _synced_radio(
                tr("警報亮燈基準", "Alert Threshold Basis"),
                options=triage_mode_keys,
                state_key="v43_triage_mode_key",
                format_func=lambda k: triage_mode_labels[k],
                default="DCA",
                help=tr(
                    "DCA 模式以臨床「願意容忍幾次警報換取攔截 1 次惡化 (NNA)」反推絕對機率門檻 p_t = 1/NNA，不依賴資料集分佈。",
                    "DCA derives absolute probability thresholds p_t = 1/NNA from clinical alert tolerance (Number Needed to Alert), independent of cohort prevalence.",
                ),
            )
            use_dca_mode = (triage_mode == "DCA")
            use_percentile_mode = (triage_mode == "PR") and has_oof_ref

            # 初始化並安全夾限 DCA Session State（實際拉桿與互動說明位於 Tab 1 主畫面）
            if "v43_dca_comp_nna_red" not in st.session_state:
                st.session_state["v43_dca_comp_nna_red"] = float(DEFAULT_DCA_COMP_NNA_RED)
            _init_dca_r = float(st.session_state["v43_dca_comp_nna_red"])
            _init_dca_y_min = max(_init_dca_r + 1.0, 4.0)
            if "v43_dca_comp_nna_yellow" not in st.session_state:
                st.session_state["v43_dca_comp_nna_yellow"] = max(float(DEFAULT_DCA_COMP_NNA_YELLOW), _init_dca_y_min)
            elif float(st.session_state["v43_dca_comp_nna_yellow"]) < _init_dca_y_min:
                st.session_state["v43_dca_comp_nna_yellow"] = _init_dca_y_min
            if "v43_dca_nna_scale" not in st.session_state:
                st.session_state["v43_dca_nna_scale"] = 1.00

            if use_dca_mode:
                dca_comp_nna_red = float(st.session_state["v43_dca_comp_nna_red"])
                dca_comp_nna_yellow = float(st.session_state["v43_dca_comp_nna_yellow"])
                dca_nna_scale = float(st.session_state["v43_dca_nna_scale"])
                st.caption(tr(
                    f"🎚️ DCA 閾值拉桿與前因後果互動控制台已移至右側 **「🚑 風險檢傷 (Tab 1)」**。  \n"
                    f"目前作用中：🔴 `p_t = {100.0/dca_comp_nna_red:.1f}%` (NNA={dca_comp_nna_red:.1f}) ｜ "
                    f"🟡 `p_t = {100.0/dca_comp_nna_yellow:.1f}%` (NNA={dca_comp_nna_yellow:.0f}) ｜ 細項倍率 `{dca_nna_scale:.1f}x`",
                    f"🎚️ DCA threshold sliders & live impact console are now in **'🚑 Risk Triage (Tab 1)'**.  \n"
                    f"Active: 🔴 `p_t = {100.0/dca_comp_nna_red:.1f}%` (NNA={dca_comp_nna_red:.1f}) | "
                    f"🟡 `p_t = {100.0/dca_comp_nna_yellow:.1f}%` (NNA={dca_comp_nna_yellow:.0f}) | Scale `{dca_nna_scale:.1f}x`",
                ))
                red_quota_pct = float(st.session_state.get("v43_red_quota_pct", DEFAULT_RED_QUOTA_PCT))
                yellow_quota_pct = float(st.session_state.get("v43_yellow_quota_pct", DEFAULT_YELLOW_QUOTA_PCT))
                low_scale, high_scale = 1.0, 1.0
            else:
                dca_comp_nna_red = float(DEFAULT_DCA_COMP_NNA_RED)
                dca_comp_nna_yellow = float(DEFAULT_DCA_COMP_NNA_YELLOW)
                dca_nna_scale = 1.0
                if "v43_red_quota_pct" not in st.session_state:
                    st.session_state["v43_red_quota_pct"] = float(DEFAULT_RED_QUOTA_PCT)
                red_quota_pct = st.slider(
                    tr("🔴 紅燈配額：全體急診前 X%", "🔴 Red Quota: Top X% of ED"),
                    min_value=1.0, max_value=10.0, step=0.5, key="v43_red_quota_pct",
                )
                min_yel_quota = max(red_quota_pct + 2.0, 5.0)
                if "v43_yellow_quota_pct" not in st.session_state:
                    st.session_state["v43_yellow_quota_pct"] = max(float(DEFAULT_YELLOW_QUOTA_PCT), min_yel_quota)
                elif float(st.session_state["v43_yellow_quota_pct"]) < min_yel_quota:
                    st.session_state["v43_yellow_quota_pct"] = min_yel_quota
                yellow_quota_pct = st.slider(
                    tr("🟡 黃燈配額：全體急診前 X%", "🟡 Yellow Quota: Top X% of ED"),
                    min_value=min_yel_quota, max_value=25.0, step=1.0, key="v43_yellow_quota_pct",
                )
                st.caption(tr(
                    f"🔴 Top `{red_quota_pct:.1f}%` ｜ 🟡 Top `{yellow_quota_pct:.0f}%` ｜ 🟢 剩餘 `{100.0 - yellow_quota_pct:.0f}%`",
                    f"🔴 Top `{red_quota_pct:.1f}%` | 🟡 Top `{yellow_quota_pct:.0f}%` | 🟢 Remaining `{100.0 - yellow_quota_pct:.0f}%`",
                ))
                if not use_percentile_mode:
                    low_scale = st.slider(tr("🟡 黃燈倍率 (Youden ×)", "🟡 Yellow Scale (Youden ×)"), 0.50, 1.50, 1.00, 0.05, key="v43_low_scale")
                    high_scale = st.slider(tr("🔴 紅燈倍率 (Rule-in ×)", "🔴 Red Scale (Rule-in ×)"), 0.50, 1.50, 1.00, 0.05, key="v43_high_scale")
                else:
                    low_scale, high_scale = 1.0, 1.0
            enforce_monotonicity = st.toggle(tr("🔒 臨床單調性約束", "🔒 Clinical Monotonicity Constraint"), value=True)
            force_pure_ecg = st.toggle(tr("純心電圖推論模式 (遮蔽表格)", "Pure-ECG Mode (Mask Tabular)"), value=False)

        # ---------------- 院前純生命徵象初評模式折頁 (Vitals-Only Mode) ----------------
        _vo_art_path = MODEL_DIR / "vitals_only_xgb_nonan_v4_3" / "vitals_only_xgb_nonan_artifacts_v4_3.npz"
        _vo_mtime = float(_vo_art_path.stat().st_mtime) if _vo_art_path.exists() else 0.0
        vo_bundle = load_vitals_only_xgb_bundle(str(MODEL_DIR), mtime_sig=_vo_mtime)

        if "_vo_pending_mode" in st.session_state:
            st.session_state["v43_vitals_only_mode"] = bool(st.session_state.pop("_vo_pending_mode"))
        if "v43_vitals_only_mode" not in st.session_state:
            st.session_state["v43_vitals_only_mode"] = False

        with st.expander(
            tr("🩺 純生命徵象初評模式（Vitals-Only｜12 導程補測觸發）", "🩺 Vitals-Only Initial Mode (12-Lead ECG Trigger)"),
            expanded=bool(st.session_state.get("v43_vitals_only_mode", False)),
        ):
            if vo_bundle.get("available", False):
                _vo_auc_c = vo_bundle.get("comp_test_auc", float("nan"))
                _vo_live_tag = tr("即時 5-Fold 推論", "Live 5-Fold") if vo_bundle.get("has_live_boosters") else tr("離線查表", "Lookup")
                st.success(tr(
                    f"✅ 已載入 `XGB_NoNaN`（{_vo_live_tag}｜24h 複合 AUC `{_vo_auc_c:.4f}`｜中位數補值無 MNAR 膨脹）",
                    f"✅ `XGB_NoNaN` Loaded ({_vo_live_tag} | 24h Comp AUC `{_vo_auc_c:.4f}` | Median-imputed, MNAR-safe)",
                ))
            else:
                st.warning(tr(
                    "⚠️ 尚未偵測到 `vitals_only_xgb_nonan_v4_3` 模型套件，請先執行 `python scripts/train_vitals_only_xgb_v4_3.py`。",
                    "⚠️ `vitals_only_xgb_nonan_v4_3` bundle not found. Run `python scripts/train_vitals_only_xgb_v4_3.py`.",
                ))

            enable_vitals_only_mode = st.toggle(
                tr("🩺 啟用純生命徵象初評模式（尚未做 ECG）", "🩺 Enable Vitals-Only Mode (Pre-ECG)"),
                key="v43_vitals_only_mode",
                disabled=not vo_bundle.get("available", False),
                help=tr(
                    "模擬救護現場尚未執行 12 導程 ECG 之純生命徵象初評情境，採用「臨床紅旗硬規則＋模型 DCA 灰區（OOF 90% 敏感度錨定 T_low）＋創傷優先防干擾護欄」三層聯動觸發，並支援一鍵匯入 ECG 無縫升級多模態。",
                    "Simulates pre-ECG vitals-only triage with 3-layer triggers (Clinical Red-Flag Hard Override + OOF 90%-Sens DCA Grey Zone + Load-and-Go Trauma Guard) and one-click ECG upgrade.",
                ),
            )
            vo_t_low_mode = _synced_selectbox(
                tr("灰區下緣 T_low 訂法", "Grey-Zone Lower Bound (T_low)"),
                options=["OOF_90", "OOF_95", "HALF_DCA"],
                state_key="v43_vo_t_low_mode",
                format_func=lambda k: {
                    "OOF_90": tr("OOF 90% 敏感度錨定（推薦）", "OOF 90% Sensitivity Anchor (Recommended)"),
                    "OOF_95": tr("OOF 95% 敏感度錨定（更敏感）", "OOF 95% Sensitivity Anchor (Higher Sens)"),
                    "HALF_DCA": tr("比例縮放（0.5 × T_DCA）", "Proportional Scaling (0.5 × T_DCA)"),
                }[k],
                default="OOF_90",
                disabled=not enable_vitals_only_mode,
            )
            vo_endpoint_scope = _synced_selectbox(
                tr("模型灰區監測終點範圍", "Model Grey-Zone Endpoint Scope"),
                options=["CARDIAC_CORE", "ALL_ACUTE8"],
                state_key="v43_vo_endpoint_scope",
                format_func=lambda k: {
                    "CARDIAC_CORE": tr("心因／血流動力學＋24h 複合（防疲勞預設）", "Cardiac / Hemodynamic + 24h Composite (Default)"),
                    "ALL_ACUTE8": tr("全部 8 項 24h 核心急重症終點", "All 8 Core 24h Acute Endpoints"),
                }[k],
                default="CARDIAC_CORE",
                disabled=not enable_vitals_only_mode,
            )

        # ---------------- 院前缺生命徵象模式折頁 ----------------
        novitals_cal = oof_ref_bundle.get("novitals_cal", {"available": False})
        with st.expander(tr("🚑 院前缺生命徵象模式（尚未量測防呆）", "🚑 Pre-hospital No-Vitals Mode (OOF Recal)"), expanded=False):
            if novitals_cal.get("available", False):
                t06_db = float(novitals_cal["delta_biases"][5])
                nv_fp_ok = "✅" if novitals_cal.get("dae_consistent", True) else "⚠️"
                st.success(tr(
                    f"{nv_fp_ok} 已載入 OOF 缺值校準檔（`{novitals_cal['cal_mode']}`，N_oof=`{novitals_cal['n_oof_fitted']:,}`，T06 Δb=`{t06_db:+.3f}`）",
                    f"{nv_fp_ok} OOF No-Vitals Calibrator Loaded (`{novitals_cal['cal_mode']}`, N_oof=`{novitals_cal['n_oof_fitted']:,}`, T06 Δb=`{t06_db:+.3f}`)",
                ))
            else:
                st.warning(tr(
                    "⚠️ 尚未偵測到 `novitals_calibrator_v4_3.npz`。\n\n請先執行 `python fit_novitals_calibrator_v4_3.py` 產出 OOF 缺值校準檔，再點擊上方「🔄 重載最新權重」。",
                    "⚠️ `novitals_calibrator_v4_3.npz` not found.\n\nPlease run `python fit_novitals_calibrator_v4_3.py`, then click '🔄 Reload Weights' above.",
                ))

            enable_prehospital_novitals = st.toggle(
                tr("🚑 啟用院前缺生命徵象模式（尚未量測）", "🚑 Enable Pre-hospital No-Vitals Mode"),
                value=False,
                disabled=enable_vitals_only_mode,
                help=tr(
                    "模擬救護車剛貼上 12 導程貼片、尚未取得體溫／心率／呼吸／血氧／血壓的場景。"
                    "開啟後自動遮蔽 6 項生命徵象與 4 項衍生指標，並切換至零洩漏 OOF 缺值校準截距，消除中位數點質量 MNAR 1.90x 機率膨脹（尤其 T06 心搏停止）。",
                    "Simulates EMS arrival immediately after 12-lead ECG placement before vitals are measured. "
                    "Masks all 6 vital signs and 4 derived indices and applies OOF intercept recalibration to remove 1.90x MNAR probability inflation.",
                ),
            )
            if enable_vitals_only_mode:
                enable_prehospital_novitals = False
                force_pure_ecg = False
                st.caption(tr("ℹ️ 目前已啟用「純生命徵象初評模式」，已自動停用純 ECG 與缺體徵模式。", "ℹ️ Vitals-Only Mode is active; Pure-ECG and No-Vitals modes are suspended."))
            novitals_abstain_t01_t02 = st.checkbox(
                tr("⛔ 缺值主動棄權（隱藏 T01 低血氧 / T02 ECMO）", "⛔ Abstain on Missing Vitals (Hide T01 / T02)"),
                value=True,
                disabled=not enable_prehospital_novitals,
                help=tr(
                    "Stress Test 實證缺 SpO₂/RR 時 T01 AUC 僅 0.621、T02 極罕見，建議主動棄權改提示補測。",
                    "Stress testing showed T01 AUC drops to 0.621 without SpO₂/RR and T02 is ultra-rare (n=29); abstaining and prompting measurement is recommended.",
                ),
            )
            novitals_mask_glucose = st.checkbox(
                tr("連同遮蔽急診初測血糖 (Glucose)", "Also Mask First Glucose"),
                value=bool(novitals_cal.get("mask_glucose", False)),
                disabled=not enable_prehospital_novitals,
            )

        # ---------------- 救護車單極拉扯假影壓力測試折頁 ----------------
        with st.expander(tr("🧪 救護車單極拉扯假影壓力測試", "🧪 Ambulance Electrode Artifact Stress Test"), expanded=False):
            elec_map = {
                "None": tr("無假影 (None)", "None"),
                "RA (右上肢貼片晃動)": tr("RA (右上肢貼片晃動)", "RA (Right Arm Electrode)"),
                "LA (左上肢貼片晃動)": tr("LA (左上肢貼片晃動)", "LA (Left Arm Electrode)"),
                "LL (左下肢貼片晃動)": tr("LL (左下肢貼片晃動)", "LL (Left Leg Electrode)"),
            }
            sim_electrode = _synced_selectbox(
                tr("模擬肢體導極貼片晃動", "Simulate Limb Electrode Artifact"),
                options=list(elec_map.keys()),
                state_key="v43_sim_electrode",
                format_func=lambda k: elec_map[k],
                default="None",
            )
            sim_severity = st.slider(
                tr("假影劇烈程度 (Severity)", "Artifact Severity"), 0.0, 2.0, 1.0, step=0.25, disabled=(sim_electrode == "None")
            )

    # ---------------- 準備當前病患完整特徵與推論 ----------------
    ecg_sample_orig = np.array(ecg_mmap[npy_idx], dtype=np.float32)
    if transpose_needed:
        ecg_sample_orig = ecg_sample_orig.T
    ecg_sample = simulate_single_electrode_artifact(ecg_sample_orig, electrode=sim_electrode, severity=sim_severity)

    if len(dims["keep_clin_cat_idx"]) > 0:
        clin_cat_selected = custom_clin_cat[dims["keep_clin_cat_idx"]]
        clin_cat_encoded = encode_cat_row(clin_cat_selected, max_emb=int(cfg["cat_num_embeddings"]))
    else:
        clin_cat_encoded = np.zeros((0,), dtype=np.int64)

    vital_col_indices = [
        i for i in range(orig_raw_k)
        if any(clin_cont_names[i].startswith(pfx) for pfx in PRE_HOSP_VITAL_PREFIXES)
    ]
    all_6_vitals_originally_missing = (
        len(vital_col_indices) > 0 and bool(np.all(np.isnan(custom_clin_cont[vital_col_indices])))
    )

    if enable_prehospital_novitals:
        for v_i in vital_col_indices:
            custom_clin_cont[v_i] = np.nan
            nan_col = f"{clin_cont_names[v_i]}_nan"
            if nan_col in nan_flag_names:
                custom_clin_cont[orig_raw_k + nan_flag_names.index(nan_col)] = 0.0
        if novitals_mask_glucose:
            for g_i in range(orig_raw_k):
                if "glucose" in clin_cont_names[g_i].lower():
                    custom_clin_cont[g_i] = np.nan
                    nan_col = f"{clin_cont_names[g_i]}_nan"
                    if nan_col in nan_flag_names:
                        custom_clin_cont[orig_raw_k + nan_flag_names.index(nan_col)] = 0.0

    if cfg.get("use_derived_vitals", True):
        clin_cont_full, _, derived_names = append_derived_prehospital_vitals(custom_clin_cont, clin_cont_names, orig_raw_k)
    else:
        clin_cont_full, derived_names = custom_clin_cont.copy(), []

    vitals_info, tab_red_alerts, tab_yellow_alerts = analyze_prehospital_vitals_v2(
        custom_demo_cont,
        clin_cont_full,
        schema,
        derived_names,
        global_scaler,
        None if enable_vitals_only_mode else ecg_sample,
        lang=cur_lang,
    )
    clin_cont_model = (
        clin_cont_full[:dims["num_clin_cont_raw"]].copy()
        if not cfg.get("use_missing_flags", True)
        else clin_cont_full
    )
    y_true_np = np.asarray(row_data["label"], dtype=np.float32)

    use_novitals_recal = bool((not enable_vitals_only_mode) and enable_prehospital_novitals and (not force_pure_ecg) and novitals_cal.get("available", False))
    vo_inf_result = None
    unrecal_mean_prob = None

    if enable_vitals_only_mode and vo_bundle.get("available", False):
        vo_x_vec = build_vitals_only_feature_vector(
            custom_demo_cont, custom_clin_cat, clin_cont_full, schema, derived_names
        )
        vo_inf_result = run_vitals_only_xgb_inference(
            bundle=vo_bundle,
            x_vec=vo_x_vec,
            selected_test_row=selected_test_row,
            enforce_monotonicity=enforce_monotonicity,
        )
        mean_prob = vo_inf_result["mean_prob"]
        std_prob = vo_inf_result["std_prob"]
        fold_probs = vo_inf_result["fold_probs"]
        filt_ecg_np = denoised_ecg = attn_4heads = dae_gate_np = None
        film_mod = 0.0
        active_temps = vo_bundle.get("final_temps", final_temps)
        active_biases = vo_bundle.get("final_biases", final_biases)

        if (
            vo_bundle.get("test_probs_cal") is not None
            and not enable_manual_override
            and enforce_monotonicity
            and selected_test_row < len(vo_bundle["test_probs_cal"])
        ):
            vo_sync_err = float(np.max(np.abs(mean_prob - vo_bundle["test_probs_cal"][selected_test_row])))
            with st.sidebar:
                if vo_sync_err < 1e-3:
                    st.caption(tr(f"🟢 `XGB_NoNaN` 同步驗算通過 (max |ΔP| = `{vo_sync_err:.6f}`)", f"🟢 `XGB_NoNaN` sync verified (max |ΔP| = `{vo_sync_err:.6f}`)"))
                else:
                    st.warning(tr(f"⚠️ `XGB_NoNaN` 與基準存在偏差 (max |ΔP| = `{vo_sync_err:.4f}`)", f"⚠️ `XGB_NoNaN` deviation (max |ΔP| = `{vo_sync_err:.4f}`)"))
    else:
        active_temps = novitals_cal["temps"] if use_novitals_recal else final_temps
        active_biases = novitals_cal["biases"] if use_novitals_recal else final_biases

        mean_prob, std_prob, fold_probs, filt_ecg_np, denoised_ecg, attn_4heads, film_mod, dae_gate_np, fold_logits_raw = run_ensemble_inference_v43(
            models=models, loaded_folds=loaded_folds, device=device,
            ecg_raw_np=ecg_sample, demo_cont_raw_np=custom_demo_cont,
            clin_cat_encoded_np=clin_cat_encoded, clin_cont_with_derived_np=clin_cont_model,
            fold_scalers=fold_scalers, global_scaler=global_scaler,
            final_temps=active_temps, final_biases=active_biases,
            clip_v=float(cfg["cont_clip_value"]), apply_calibration=has_full_calibration,
            enforce_monotonicity=enforce_monotonicity, force_pure_ecg=force_pure_ecg,
            ensemble_prob_space=use_prob_space_ensemble, return_fold_logits=True,
        )
        if use_novitals_recal:
            unrecal_mean_prob, _, _ = calibrate_fold_logits_v43(
                fold_logits=fold_logits_raw, temps=final_temps, biases=final_biases,
                apply_calibration=has_full_calibration, enforce_monotonicity=enforce_monotonicity,
                ensemble_prob_space=use_prob_space_ensemble,
            )

        if (
            ref_test_probs_cal is not None and not enable_manual_override and not enable_prehospital_novitals
            and not force_pure_ecg and sim_electrode == "None" and enforce_monotonicity and selected_test_row < len(ref_test_probs_cal)
        ):
            max_sync_err = float(np.max(np.abs(mean_prob - ref_test_probs_cal[selected_test_row])))
            with st.sidebar:
                if max_sync_err < 1e-3:
                    st.caption(tr(f"🟢 離線 `npz` 同步驗算通過 (max |ΔP| = `{max_sync_err:.6f}`)", f"🟢 Offline `npz` sync verified (max |ΔP| = `{max_sync_err:.6f}`)"))
                else:
                    st.warning(tr(f"⚠️ 與離線 `npz` 存在偏差 (max |ΔP| = `{max_sync_err:.4f}`)", f"⚠️ Deviation from offline `npz` (max |ΔP| = `{max_sync_err:.4f}`)"))

    # ---------------- 24h 複合風險、OOF 風險百分位與三區段分級計算 ----------------
    results_df = df_summary.copy()
    if enable_vitals_only_mode and vo_bundle.get("available", False):
        oof_task_sorted = vo_bundle.get("oof_task_sorted", oof_ref_bundle["oof_task_sorted"])
        oof_comp_sorted = vo_bundle.get("oof_comp_sorted", oof_ref_bundle["oof_comp_sorted"])
        comp_temp = float(vo_bundle.get("comp_temp", oof_ref_bundle["comp_cal_temp"]))
        comp_bias = float(vo_bundle.get("comp_bias", oof_ref_bundle["comp_cal_bias"]))
        if vo_bundle.get("test_aucs") is not None and np.any(np.isfinite(vo_bundle["test_aucs"])):
            results_df["test_roc_auc"] = vo_bundle["test_aucs"]
    elif use_novitals_recal:
        oof_task_sorted = novitals_cal.get("oof_task_sorted", oof_ref_bundle["oof_task_sorted"])
        oof_comp_sorted = novitals_cal.get("oof_comp_sorted", oof_ref_bundle["oof_comp_sorted"])
        comp_temp = float(novitals_cal.get("comp_temp", oof_ref_bundle["comp_cal_temp"]))
        comp_bias = float(novitals_cal.get("comp_bias", oof_ref_bundle["comp_cal_bias"]))
    else:
        oof_task_sorted = oof_ref_bundle["oof_task_sorted"]
        oof_comp_sorted = oof_ref_bundle["oof_comp_sorted"]
        comp_temp = oof_ref_bundle["comp_cal_temp"]
        comp_bias = oof_ref_bundle["comp_cal_bias"]
    comp_baseline_prev_pct = oof_ref_bundle["comp_baseline_prev_pct"]

    comp_prob = apply_composite_calibrator(mean_prob, comp_temp, comp_bias, indices=ACUTE_COMPOSITE_INDICES)
    fold_comp_probs = np.array(
        [apply_composite_calibrator(fold_probs[k], comp_temp, comp_bias, indices=ACUTE_COMPOSITE_INDICES) for k in range(len(fold_probs))],
        dtype=np.float32,
    )
    comp_prob_std = float(np.std(fold_comp_probs))
    comp_baseline_lift = comp_prob / max(comp_baseline_prev_pct / 100.0, 1e-5)

    if has_oof_ref and oof_comp_sorted is not None:
        comp_pr = lookup_percentile_from_sorted(oof_comp_sorted, comp_prob)
        fold_comp_prs = np.array([lookup_percentile_from_sorted(oof_comp_sorted, float(fp)) for fp in fold_comp_probs], dtype=np.float32)
        comp_th_red = (1.0 / dca_comp_nna_red) if use_dca_mode else float(np.quantile(oof_comp_sorted, 1.0 - red_quota_pct / 100.0))
        comp_th_yellow = (1.0 / dca_comp_nna_yellow) if use_dca_mode else float(np.quantile(oof_comp_sorted, 1.0 - yellow_quota_pct / 100.0))
    else:
        comp_pr = float("nan")
        fold_comp_prs = np.full(len(loaded_folds), np.nan, dtype=np.float32)
        comp_th_red = (1.0 / dca_comp_nna_red) if use_dca_mode else 0.35
        comp_th_yellow = (1.0 / dca_comp_nna_yellow) if use_dca_mode else 0.15

    comp_level = 2 if comp_prob >= comp_th_red else (1 if comp_prob >= comp_th_yellow else 0)
    comp_status_label = (
        tr("🔴 高確信處置 (紅燈)", "🔴 High-Confidence Action (Red)") if comp_level == 2
        else (
            tr("🟡 密切監測警戒 (黃燈)", "🟡 Close Monitoring (Yellow)") if comp_level == 1
            else (
                tr("🟢 低風險初評 (僅生命徵象)", "🟢 Low-Risk Initial Screen (Vitals-Only)") if enable_vitals_only_mode
                else tr("🟢 低風險排除 (綠燈)", "🟢 Low-Risk Rule-out (Green)")
            )
        )
    )
    comp_action_label = (
        tr("提前通報急診啟動重症急救團隊，準備呼吸道／升壓與進階監測", "Pre-notify ED resuscitation team; prepare airway/vasopressor & advanced monitoring") if comp_level == 2
        else (
            tr("救護車持續監測生命徵象並依上方建議評估補測 12 導程，到院優先複評檢傷", "Continue vital-sign monitoring en route, evaluate 12-lead ECG per trigger above, priority ED reassessment") if (comp_level == 1 and enable_vitals_only_mode)
            else (
                tr("救護車持續監測 12 導程與生命徵象，到院優先複評檢傷", "Continuous 12-lead ECG & vitals monitoring en route; priority ED reassessment") if comp_level == 1
                else (
                    tr("維持常規監測；目前缺少 ECG 資訊，若主訴胸悶／冒冷汗或症狀變化請直接補測 12 導程", "Maintain routine monitoring; without ECG data, obtain a 12-lead ECG directly if chest pain, diaphoresis, or symptom change occurs") if enable_vitals_only_mode
                    else tr("維持常規救護監護與標準檢傷流程", "Maintain standard EMS monitoring and routine ED triage")
                )
            )
        )
    )

    comp_gt_val = compute_composite_binary_label(y_true_np, indices=ACUTE_COMPOSITE_INDICES)
    triggered_gt_acute_names = [get_task_name(f"Task_{i+1:02d}", lang=cur_lang) for i in ACUTE_COMPOSITE_INDICES if np.isfinite(y_true_np[i]) and y_true_np[i] == 1]
    _crit_masked_tags = [
        f"T{ci+1:02d}" for ci in ACUTE_CRITICAL_MASK_INDICES
        if ci < len(y_true_np) and np.isnan(y_true_np[ci])
    ]
    comp_gt_str = (
        tr(f"🔴 發生 24h 急重症 ({len(triggered_gt_acute_names)} 項)", f"🔴 24h Acute Event ({len(triggered_gt_acute_names)} tasks)") if comp_gt_val == 1
        else (
            tr("🟢 未發生 24h 急重症", "🟢 No 24h Acute Event") if comp_gt_val == 0
            else (
                tr(f"⚪ 窗前遮蔽 ({'/'.join(_crit_masked_tags)} NaN)", f"⚪ Pre-Window Masked ({'/'.join(_crit_masked_tags)} NaN)")
                if len(_crit_masked_tags) > 0 else tr("⚪ 未標註", "⚪ Unlabeled")
            )
        )
    )

    active_test_comp_probs = (
        vo_bundle["test_comp_probs"]
        if (enable_vitals_only_mode and vo_bundle.get("test_comp_probs") is not None)
        else (
            novitals_cal["test_comp_probs"]
            if (use_novitals_recal and novitals_cal.get("test_comp_probs") is not None)
            else oof_ref_bundle["test_comp_probs"]
        )
    )
    test_comp_stats = evaluate_quota_stratification(
        oof_ref_bundle["test_comp_y"], active_test_comp_probs, oof_comp_sorted,
        red_quota_pct=red_quota_pct, yellow_quota_pct=yellow_quota_pct,
    )

    raw_high_official = results_df["optimal_threshold"].values.astype(np.float32)
    raw_low_official = youden_thresholds.astype(np.float32)
    task_prs = np.full(len(results_df), np.nan, dtype=np.float32)
    quota_th_high = np.copy(raw_high_official)
    quota_th_low = np.copy(raw_low_official)

    if has_oof_ref and oof_task_sorted is not None:
        for t_i in range(len(results_df)):
            col_sorted = oof_task_sorted[:, t_i]
            task_prs[t_i] = lookup_percentile_from_sorted(col_sorted, float(mean_prob[t_i]))
            quota_th_high[t_i] = float(np.quantile(col_sorted, 1.0 - red_quota_pct / 100.0))
            quota_th_low[t_i] = float(np.quantile(col_sorted, 1.0 - yellow_quota_pct / 100.0))

    dca_th_high = np.array([1.0 / max(TASK_DCA_NNA_CONFIG[t_i][0] * dca_nna_scale, 1.05) for t_i in range(len(results_df))], dtype=np.float32)
    dca_th_low = np.array([1.0 / max(TASK_DCA_NNA_CONFIG[t_i][1] * dca_nna_scale, 1.10) for t_i in range(len(results_df))], dtype=np.float32)

    if use_dca_mode:
        eff_high = np.clip(dca_th_high, 2e-4, 0.999)
        eff_low = np.clip(np.minimum(dca_th_low, eff_high * 0.95), 1e-5, eff_high * 0.95)
    elif use_percentile_mode:
        eff_high = np.clip(quota_th_high, 2e-5, 0.999)
        eff_low = np.clip(np.minimum(quota_th_low, eff_high), 1e-5, eff_high)
    else:
        eff_high = np.clip(raw_high_official * high_scale, 2e-4, 0.999)
        eff_low = np.clip(raw_low_official * low_scale, 1e-5, eff_high * 0.95)

    results_df["task_idx"] = np.arange(len(results_df))
    results_df["task_group"] = [
        tr("24h核心急重症", "24h Acute") if i in ACUTE_COMPOSITE_INDICES
        else (tr("住院與短期追蹤", "In-Hospital / Short") if i in SHORT_STAY_INDICES else tr("遠期預後(28d-365d)", "Long-Term (28d-365d)"))
        for i in range(len(results_df))
    ]
    results_df["th_low"] = eff_low
    results_df["th_high"] = eff_high
    results_df["official_th_low"] = raw_low_official
    results_df["official_th_high"] = raw_high_official
    results_df["pred_prob"] = mean_prob
    results_df["pred_std"] = std_prob
    results_df["risk_pr"] = task_prs
    results_df["top_rank_str"] = [format_top_rank(pr) for pr in task_prs]

    baseline_prev_prob = np.clip(results_df["baseline_prev_pct"].values / 100.0, 1e-5, 1.0)
    results_df["baseline_lift"] = results_df["pred_prob"] / baseline_prev_prob

    for f_target in range(1, 6):
        col_name = f"fold{f_target}_prob"
        pr_col_name = f"fold{f_target}_pr"
        if f_target in loaded_folds:
            f_vec = fold_probs[loaded_folds.index(f_target)]
            results_df[col_name] = f_vec
            results_df[pr_col_name] = (
                [lookup_percentile_from_sorted(oof_task_sorted[:, t_i], float(f_vec[t_i])) for t_i in range(len(results_df))]
                if (has_oof_ref and oof_task_sorted is not None) else np.nan
            )
        else:
            results_df[col_name] = np.nan
            results_df[pr_col_name] = np.nan

    results_df["ratio_high"] = results_df["pred_prob"] / (results_df["th_high"] + 1e-8)
    results_df["ratio_low"] = results_df["pred_prob"] / (results_df["th_low"] + 1e-8)
    results_df["ground_truth"] = y_true_np

    if use_percentile_mode:
        y_cut_pr = 100.0 - float(yellow_quota_pct)
        r_cut_pr = 100.0 - float(red_quota_pct)
        risk_levels = np.where(results_df["risk_pr"].values >= r_cut_pr, 2, np.where(results_df["risk_pr"].values >= y_cut_pr, 1, 0))
    else:
        risk_levels = np.where(results_df["pred_prob"].values >= eff_high, 2, np.where(results_df["pred_prob"].values >= eff_low, 1, 0))

    results_df["risk_level"] = risk_levels
    results_df["abstained"] = False
    results_df["status"] = [
        tr("🔴 高確信處置", "🔴 Rule-in Action") if lv == 2 else (tr("🟡 密切監測", "🟡 Monitor") if lv == 1 else tr("🟢 常規監護", "🟢 Routine"))
        for lv in risk_levels
    ]
    results_df["clinical_action"] = [
        tr("🚨 提前通報啟動重症處置", "🚨 Pre-notify Resuscitation Team") if lv == 2 else (tr("👀 救護車密切監測 / 優先複評", "👀 Close Monitoring / Priority Reassess") if lv == 1 else tr("✓ 常規監護", "✓ Routine Care"))
        for lv in risk_levels
    ]
    if enable_prehospital_novitals:
        for deg_i in NOVITALS_DEGRADED_INDICES:
            results_df.loc[deg_i, "clinical_action"] = str(results_df.loc[deg_i, "clinical_action"]) + tr("｜⚠️ 缺血壓降級，請優先補測 BP", " | ⚠️ BP-Degraded, Measure BP First")
        if novitals_abstain_t01_t02:
            for abs_i in NOVITALS_ABSTAIN_INDICES:
                results_df.loc[abs_i, "abstained"] = True
                results_df.loc[abs_i, "risk_level"] = -1
                results_df.loc[abs_i, "status"] = tr("⛔ 缺值棄權", "⛔ Abstained")
                results_df.loc[abs_i, "top_rank_str"] = tr("棄權", "Abstain")
                results_df.loc[abs_i, "clinical_action"] = (
                    tr("⛔ 需補測 SpO₂ / 呼吸速率方可評估低血氧", "⛔ Measure SpO₂ / RR to evaluate hypoxemia") if abs_i == 0
                    else tr("⛔ 極罕見事件且缺生命徵象，暫不輸出", "⛔ Rare event without vitals; abstained")
                )

    results_df["ground_truth_str"] = [
        tr("🔴 陽性 (1)", "🔴 Pos (1)") if v == 1 else (tr("🟢 陰性 (0)", "🟢 Neg (0)") if v == 0 else tr("⚪ 未標註", "⚪ N/A"))
        for v in y_true_np
    ]

    results_df["sort_score"] = np.where(
        results_df["abstained"].values, -999.0,
        (results_df["risk_level"] * 200.0 + results_df["risk_pr"].fillna(0.0) + np.minimum(results_df["baseline_lift"], 50.0) * 0.01)
        if has_oof_ref else (results_df["risk_level"] * 100.0 + results_df["ratio_high"]),
    )

    acute_df = results_df[results_df["task_idx"].isin(ACUTE_COMPOSITE_INDICES)].copy()
    acute_sorted = acute_df.sort_values(by="sort_score", ascending=False).reset_index(drop=True)
    secondary_df = results_df[results_df["task_idx"].isin(SECONDARY_TASK_INDICES)].copy()
    secondary_sorted = secondary_df.sort_values(by="sort_score", ascending=False).reset_index(drop=True)
    sorted_res = results_df.sort_values(by="sort_score", ascending=False).reset_index(drop=True)

    non_abstained_acute = acute_sorted[~acute_sorted["abstained"]]
    top_acute_row = non_abstained_acute.iloc[0] if len(non_abstained_acute) > 0 else acute_sorted.iloc[0]
    n_acute_red = int((acute_df["risk_level"].values == 2).sum())
    n_acute_yellow = int((acute_df["risk_level"].values == 1).sum())

    # ---------------- 純生命徵象模式：全站頂部常駐徽章＋三層觸發計算 ----------------
    vo_case_key = f"row{selected_test_row}_study{study_id}"
    vo_trigger_res = None
    vo_raw_vitals = None
    vo_is_dataset_trauma = bool("is_trauma" in row_data.index and pd.notna(row_data["is_trauma"]) and int(row_data["is_trauma"]) == 1)
    vo_is_female = False
    for _dn, _dv in zip(schema["demo_cat_features"], demo_cat_raw):
        if "gender" in _dn and np.isfinite(_dv) and int(round(_dv)) == 0:
            vo_is_female = True

    def _upgrade_vitals_only_to_multimodal():
        st.session_state["v43_vo_upgrade_snapshot"] = {
            "row": int(selected_test_row),
            "comp_prob": float(comp_prob),
            "t06_prob": float(mean_prob[5]),
            "tier": vo_trigger_res["effective_tier"] if vo_trigger_res else "UNKNOWN",
            "reasons": vo_trigger_res["reason_chips"] if vo_trigger_res else [],
        }
        log_event(
            "ECG_UPGRADE",
            f"row={selected_test_row} | study_id={study_id} | prev_tier={st.session_state['v43_vo_upgrade_snapshot']['tier']} | vo_comp={comp_prob:.4f} | vo_t06={float(mean_prob[5]):.4f}",
        )
        st.session_state["_vo_pending_mode"] = False
        st.rerun()

    def _return_to_vitals_only_mode():
        st.session_state["_vo_pending_mode"] = True
        st.rerun()

    if enable_vitals_only_mode and vo_bundle.get("available", False):
        vo_raw_vitals = extract_raw_vitals_dict(custom_demo_cont, clin_cont_full, schema, derived_names)
        vo_emt_state = read_vitals_only_emt_state(vo_case_key)
        vo_trigger_res = evaluate_vitals_only_ecg_trigger(
            vitals=vo_raw_vitals,
            mean_prob=mean_prob,
            comp_prob=comp_prob,
            dca_th_high=dca_th_high,
            comp_th_dca=1.0 / max(dca_comp_nna_red, 1.05),
            t_low_90=vo_bundle.get("t_low_90"),
            t_low_95=vo_bundle.get("t_low_95"),
            comp_t_low_90=float(vo_bundle.get("comp_t_low_90", float("nan"))),
            comp_t_low_95=float(vo_bundle.get("comp_t_low_95", float("nan"))),
            t_low_mode=vo_t_low_mode,
            endpoint_scope=vo_endpoint_scope,
            gcs_status=vo_emt_state["gcs_status"],
            gcs_value=vo_emt_state["gcs_value"],
            known_chronic_lung=vo_emt_state["known_chronic_lung"],
            symptom_flags=vo_emt_state["symptom_flags"],
            load_and_go_trauma=vo_emt_state["load_and_go_trauma"],
            lang=cur_lang,
        )
        render_vitals_only_persistent_header(
            on_import_ecg=_upgrade_vitals_only_to_multimodal,
            lang=cur_lang,
            used_live_inference=bool(vo_inf_result.get("used_live_inference", False)) if vo_inf_result else False,
        )

    # ---------------- 主頁頂部：3 格 KPI ----------------
    kpi1, kpi2, kpi3 = st.columns(3)
    comp_rank_badge = f"{format_top_rank(comp_pr)} (PR {comp_pr:.1f})" if np.isfinite(comp_pr) else f"P={comp_prob*100:.1f}%"
    kpi1.metric(
        tr("🚑 24h 急重症複合燈號", "🚑 24h Acute Composite Tier"),
        f"{'🔴' if comp_level == 2 else ('🟡' if comp_level == 1 else '🟢')} {comp_rank_badge}",
        delta=tr(f"機率 {comp_prob*100:.1f}% ({comp_baseline_lift:.1f}x)｜急性 🔴{n_acute_red} 🟡{n_acute_yellow}", f"Prob {comp_prob*100:.1f}% ({comp_baseline_lift:.1f}x) | Acute 🔴{n_acute_red} 🟡{n_acute_yellow}"),
        delta_color="inverse" if comp_level > 0 else "off",
    )
    si_str = f"SI {vitals_info['shock_index']:.2f}" if np.isfinite(vitals_info["shock_index"]) else "SI N/A"
    map_str = f"MAP {vitals_info['map']:.0f}" if np.isfinite(vitals_info["map"]) else "MAP N/A"
    kpi2_val = (
        tr("純生命徵象 (Vitals-Only)", "Vitals-Only (Pre-ECG)") if enable_vitals_only_mode
        else (
            tr("Pure-ECG 盲測", "Pure-ECG Blind") if force_pure_ecg
            else (tr("院前缺生命徵象 (OOF校正)", "No-Vitals (OOF Recal)") if use_novitals_recal
                  else (tr("院前缺生命徵象 (未校正)", "No-Vitals (Uncal)") if enable_prehospital_novitals else f"{si_str} | {map_str}"))
        )
    )
    kpi2_delta = (
        tr(f"{si_str} | {map_str}｜缺漏 {vitals_info['missing_count']} 項", f"{si_str} | {map_str} | Missing: {vitals_info['missing_count']}")
        if enable_vitals_only_mode
        else tr(f"FiLM |γ|={film_mod:.3f}｜缺失特徵 {vitals_info['missing_count']} 項", f"FiLM |γ|={film_mod:.3f} | Missing: {vitals_info['missing_count']}")
    )
    kpi2.metric(
        tr("🧬 生理危急 / 評估模式", "🧬 Vitals / Assessment Mode") if enable_vitals_only_mode else tr("🧬 生理危急 / FiLM 調變", "🧬 Vitals / FiLM Modulation"),
        kpi2_val,
        delta=kpi2_delta,
        delta_color="off",
    )
    mean_test_auc = results_df["test_roc_auc"].mean()
    comp_test_auc_str = (
        f"24h AUC {test_comp_stats['roc_auc']:.4f}"
        if (test_comp_stats is not None and np.isfinite(test_comp_stats["roc_auc"]))
        else (f"15-Task AUC {mean_test_auc:.4f}" if np.isfinite(mean_test_auc) else "AUC N/A")
    )
    comp_test_pr_str = (
        f"Comp PR {test_comp_stats['pr_auc']:.3f} | 15-Task AUC {mean_test_auc:.4f}"
        if (test_comp_stats is not None and np.isfinite(test_comp_stats["pr_auc"]) and np.isfinite(mean_test_auc))
        else ("XGB_NoNaN Hold-out" if enable_vitals_only_mode else "v4.3 Hold-out Test")
    )
    kpi3.metric(
        tr("🏆 XGB_NoNaN 純體徵測試驗證", "🏆 XGB_NoNaN Vitals-Only Validation") if enable_vitals_only_mode else tr("🏆 v4.3 獨立測試集驗證", "🏆 v4.3 Hold-out Validation"),
        comp_test_auc_str,
        delta=comp_test_pr_str,
        delta_color="off",
    )

    # ---------------- 主頁面中央：5 個分頁（Tab 3 為資料集與分佈總覽） ----------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        tr("🚑 風險檢傷", "🚑 Risk Triage"),
        tr("🎯 ECG定位", "🎯 ECG Attribution"),
        tr("📊 資料集與分佈", "📊 Dataset & Labels"),
        tr("👓 TCAV概念分析", "👓 TCAV Analysis"),
        tr("🧪 壓力測試與消融對照", "🧪 Stress & Ablation"),
    ])

    # =========================================================
    # Tab 1: 風險檢傷
    # =========================================================
    with tab1:
        if enable_vitals_only_mode and vo_trigger_res is not None:
            def _on_vo_log_deferral(reason_code: str, reason_label: str, orig_tier: str):
                hist = st.session_state.setdefault("v43_vo_defer_history", [])
                hist.append({
                    tr("個案索引", "Row"): int(selected_test_row),
                    "Study ID": str(study_id),
                    tr("原觸發層級", "Trigger Tier"): orig_tier,
                    tr("暫緩原因", "Deferral Reason"): reason_label,
                    tr("記錄時間", "Time"): time.strftime("%H:%M:%S"),
                })
                log_event(
                    "ECG_DEFERRED",
                    f"row={selected_test_row} | study_id={study_id} | tier={orig_tier} | reason={reason_code} ({reason_label})",
                )

            render_vitals_only_ecg_trigger_banner(
                trigger_res=vo_trigger_res,
                case_key=vo_case_key,
                on_import_ecg=_upgrade_vitals_only_to_multimodal,
                on_log_deferral=_on_vo_log_deferral,
                lang=cur_lang,
            )
            render_vitals_only_emt_quick_inputs(
                case_key=vo_case_key,
                vitals=vo_raw_vitals,
                is_dataset_trauma=vo_is_dataset_trauma,
                is_female=vo_is_female,
                lang=cur_lang,
            )
            render_vitals_only_trigger_audit_expander(
                trigger_res=vo_trigger_res,
                t_low_mode=vo_t_low_mode,
                endpoint_scope=vo_endpoint_scope,
                lang=cur_lang,
            )
        elif (
            (not enable_vitals_only_mode)
            and isinstance(st.session_state.get("v43_vo_upgrade_snapshot"), dict)
            and st.session_state["v43_vo_upgrade_snapshot"].get("row") == int(selected_test_row)
        ):
            render_multimodal_upgrade_delta_banner(
                snapshot=st.session_state["v43_vo_upgrade_snapshot"],
                cur_comp_prob=comp_prob,
                cur_t06_prob=float(mean_prob[5]),
                cur_comp_level=comp_level,
                on_return_vitals_only=_return_to_vitals_only_mode,
                lang=cur_lang,
            )

        if enable_prehospital_novitals:
            if use_novitals_recal and unrecal_mean_prob is not None:
                unrecal_comp_p = apply_composite_calibrator(unrecal_mean_prob, oof_ref_bundle["comp_cal_temp"], oof_ref_bundle["comp_cal_bias"], indices=ACUTE_COMPOSITE_INDICES)
                t06_before_p = float(unrecal_mean_prob[5]) * 100.0
                t06_after_p = float(mean_prob[5]) * 100.0
                t06_db_val = float(novitals_cal["delta_biases"][5])
                st.success(tr(
                    f"🚑 **院前缺生命徵象模式已啟用（套用零洩漏 OOF 缺值截距校正｜`{novitals_cal['cal_mode']}`）**  \n"
                    f"• **即時 MNAR 膨脹校正對照**：T06 心搏停止 `{t06_before_p:.2f}% → {t06_after_p:.2f}%`（OOF Δb = `{t06_db_val:+.3f}`）｜"
                    f"24h 複合風險 `{unrecal_comp_p*100:.1f}% → {comp_prob*100:.1f}%`  \n"
                    f"• **臨床三級操作防呆**：🟢 獨立補位（T05 插管／T06 驟停／T09–15 死亡）｜"
                    f"🟡 缺血壓降級＋優先補測 BP（T03 升壓／T04 強心／T07–08 ICU）｜"
                    f"⛔ {'已主動棄權 T01 低血氧 / T02 ECMO（需補測 SpO₂/RR）' if novitals_abstain_t01_t02 else 'T01/T02 數值僅供參考（缺 SpO₂ 精度大幅下降）'}",
                    f"🚑 **Pre-hospital No-Vitals Mode Active (Zero-Leakage OOF Intercept Recal | `{novitals_cal['cal_mode']}`)**  \n"
                    f"• **Live MNAR Inflation Adjustment**: T06 Cardiac Arrest `{t06_before_p:.2f}% → {t06_after_p:.2f}%` (OOF Δb = `{t06_db_val:+.3f}`) | "
                    f"24h Composite `{unrecal_comp_p*100:.1f}% → {comp_prob*100:.1f}%`  \n"
                    f"• **3-Tier Operational Guardrails**: 🟢 ECG Backup (T05 MV / T06 Arrest / T09–15 Mortality) | "
                    f"🟡 BP-Degraded, Measure BP First (T03 Vaso / T04 Inotropes / T07–08 ICU) | "
                    f"⛔ {'Abstaining on T01 Hypoxemia / T02 ECMO (measure SpO₂/RR)' if novitals_abstain_t01_t02 else 'T01/T02 values shown for reference only (low accuracy w/o SpO₂)'}",
                ))
            else:
                st.warning(tr(
                    "🚑 **院前缺生命徵象模式已啟用（尚未載入 OOF 缺值校準檔）**："
                    "已遮蔽 6 項生命徵象並套用三級操作防呆，但因尚未產出 `novitals_calibrator_v4_3.npz`，"
                    "T06 心搏停止仍可能受中位數點質量 MNAR 效應產生約 1.9x 機率膨脹。請先執行 `python fit_novitals_calibrator_v4_3.py`。",
                    "🚑 **Pre-hospital No-Vitals Mode Active (No OOF Calibrator Loaded)**: "
                    "All 6 vitals are masked with 3-tier guardrails, but without `novitals_calibrator_v4_3.npz`, "
                    "T06 Cardiac Arrest may still exhibit ~1.9x MNAR inflation. Please run `python fit_novitals_calibrator_v4_3.py`.",
                ))
        elif all_6_vitals_originally_missing and (not force_pure_ecg) and (not enable_vitals_only_mode):
            st.info(tr(
                "🩺 **偵測到本個案 6 項檢傷生命徵象全數缺失（MNAR 情境判別提醒）**："
                "在 MIMIC-IV-ED 中，全生命徵象缺漏病患多屬直接推進急救室之極危重族群（T06 心搏停止風險高 8.1 倍）。"
                "若現場屬「**末梢休克測不到血壓／血氧**」，請維持目前標準模式保留高危警示；"
                "若僅為「**救護現場尚未量測**」，請開啟側邊欄 **🚑 院前缺生命徵象模式** 以套用 OOF 缺值截距校正並消除假警報膨脹。",
                "🩺 **All 6 Triage Vital Signs Missing (MNAR Context Reminder)**: "
                "In MIMIC-IV-ED, visits with all 6 vitals missing are frequently crash arrivals (8.1× higher T06 arrest rate). "
                "Keep **Standard Mode** if unmeasurable due to peripheral shock; enable **🚑 Pre-hospital No-Vitals Mode** in the sidebar if simply not yet measured en route.",
            ))

        if enable_vitals_only_mode:
            # 純生命徵象模式下，紅旗已整合至上方三級補測橫幅，僅保留非重複之危急低血糖／極端離群值提醒以防警示疲勞
            for msg in tab_red_alerts:
                if ("低血糖" in msg) or ("Hypoglycemia" in msg):
                    st.error(msg)
            for msg in tab_yellow_alerts:
                if ("偏離常態" in msg) or ("Out-of-Range" in msg):
                    st.warning(msg)
        else:
            for msg in tab_red_alerts:
                st.error(msg)
            for msg in tab_yellow_alerts:
                st.warning(msg)

        # --- 高齡 DNR / 保守治療紀錄偏誤防呆提示（雙分支） ---
        age_cur = vitals_info.get("age", np.nan)
        if (not force_pure_ecg) and np.isfinite(age_cur) and age_cur >= 75.0:
            mort_1d_row = results_df.iloc[8]
            mort_7d_row = results_df.iloc[9]
            invasive_levels = results_df.iloc[[2, 3, 4]]["risk_level"].values
            high_mort_signal = (
                comp_level >= 1
                or int(mort_1d_row["risk_level"]) >= 1
                or int(mort_7d_row["risk_level"]) >= 1
                or (np.isfinite(mort_1d_row["risk_pr"]) and float(mort_1d_row["risk_pr"]) >= 75.0)
                or (np.isfinite(mort_7d_row["risk_pr"]) and float(mort_7d_row["risk_pr"]) >= 75.0)
            )
            if high_mort_signal and np.all(invasive_levels == 0):
                st.warning(tr(
                    f"👴 **高齡 DNR／保守治療防呆提示（Age = {age_cur:.0f} 歲）**："
                    f"本個案短期死亡或複合風險偏高（1日死亡 `{mort_1d_row['pred_prob']*100:.1f}%`｜7日死亡 `{mort_7d_row['pred_prob']*100:.1f}%`），"
                    f"但侵入性維生處置（插管／升壓／強心）均為綠燈。TCAV 驗證顯示，訓練資料中 ≥75 歲族群受 DNR/DNI 與保守治療決策影響，"
                    f"會系統性壓低侵入性處置歷史機率（v4.3 5-Fold 機械通氣 TCAV `0.04`、升壓劑 `0.21`）；"
                    f"**請勿將低處置機率誤判為低風險，臨床應以「24h 複合風險燈號」與「死亡率指標」為主。**",
                    f"👴 **Elderly DNR / Conservative-Care Guardrail (Age = {age_cur:.0f})**: "
                    f"Short-term mortality or composite risk is elevated (1d Mortality `{mort_1d_row['pred_prob']*100:.1f}%` | 7d Mortality `{mort_7d_row['pred_prob']*100:.1f}%`), "
                    f"yet invasive support endpoints (MV / Vaso / Inotropes) are all green. TCAV confirms DNR/conservative care in training data systematically suppresses invasive intervention probabilities for patients ≥75 (MV TCAV `0.04`, Vaso `0.21`). "
                    f"**Do not interpret low intervention probabilities as low risk; prioritize the 24h Composite Tier and Mortality endpoints.**",
                ))
            else:
                st.info(tr(
                    f"👴 **高齡個案判讀提醒（Age = {age_cur:.0f} 歲 ≥ 75）**：訓練資料中 ≥75 歲高齡族群含較高比例 DNR／保守治療紀錄，侵入性維生處置（T03 升壓劑、T04 強心劑、T05 機械通氣）機率可能偏低，建議優先參考 **24h 複合風險** 與 **死亡率指標（T09–T15）**。",
                    f"👴 **Elderly Guardrail (Age = {age_cur:.0f} ≥ 75)**: Due to DNR/conservative-care patterns in training data, invasive intervention probabilities (T03–T05) may be suppressed. Prioritize **24h Composite Risk** and **Mortality (T09–T15)**.",
                ))

        card_accent = COLOR_RED if comp_level == 2 else (COLOR_YELLOW if comp_level == 1 else COLOR_GREEN)
        card_bg = "#FAF2F0" if comp_level == 2 else ("#FBF7EE" if comp_level == 1 else "#F2F7F4")
        gt_sep = "、" if is_zh else ", "
        gt_detail_html = (
            f"<div style='margin-top:6px; font-size:0.88rem; color:#4A4A4A;'>"
            f"<strong>{tr('實際急診結局 (Hold-out GT)：', 'Hold-out Ground Truth: ')}</strong>{comp_gt_str}"
            + (f" — {gt_sep.join(triggered_gt_acute_names)}" if len(triggered_gt_acute_names) > 0 else "")
            + "</div>"
        )
        st.markdown(
            f"""
            <div style="border-left: 6px solid {card_accent}; background-color: {card_bg};
                        padding: 16px 20px; border-radius: 8px; margin-bottom: 14px;">
                <div style="font-size: 0.85rem; color: #5C636A; font-weight: 600; letter-spacing: 0.3px;">
                    {tr('院前 24 小時急重症複合風險決策（整合 8 項核心急性惡化指標）', 'Pre-hospital 24h Acute Composite Risk Decision (8 Core Deterioration Endpoints)')}
                </div>
                <div style="font-size: 1.48rem; font-weight: 800; color: {card_accent}; margin: 4px 0 6px 0;">
                    {comp_status_label} | {format_top_rank(comp_pr)} (PR {comp_pr:.1f})
                </div>
                <div style="display: flex; flex-wrap: wrap; gap: 18px; font-size: 0.96rem; color: #262A2C; margin-bottom: 8px;">
                    <span><strong>{tr('相對基線倍數：', 'Baseline Lift: ')}</strong>{comp_baseline_lift:.1f}x ({tr('急診基線', 'ED Base')} {comp_baseline_prev_pct:.1f}%)</span>
                    <span><strong>{tr('24h 複合發生機率：', '24h Composite Prob: ')}</strong>{comp_prob*100:.1f}% ± {comp_prob_std*100:.1f}%</span>
                    <span><strong>{tr('首要急性因子：', 'Top Acute Driver: ')}</strong>{top_acute_row['clinical_name']} ({top_acute_row['top_rank_str']})</span>
                </div>
                <div style="font-size: 0.93rem; color: #2F3437;">
                    <strong>{tr('建議處置：', 'Recommended Action: ')}</strong>{comp_action_label}
                </div>
                {gt_detail_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if use_dca_mode:
            _render_tab1_dca_interactive_panel(
                comp_prob=comp_prob,
                comp_level=comp_level,
                comp_th_red=comp_th_red,
                comp_th_yellow=comp_th_yellow,
                dca_comp_nna_red=dca_comp_nna_red,
                dca_comp_nna_yellow=dca_comp_nna_yellow,
                dca_nna_scale=dca_nna_scale,
                eff_high=eff_high,
                n_acute_red=n_acute_red,
                n_acute_yellow=n_acute_yellow,
                test_comp_y=oof_ref_bundle["test_comp_y"],
                active_test_comp_probs=active_test_comp_probs,
                lang=cur_lang,
            )
        else:
            st.caption(tr(
                "ℹ️ 目前側邊欄為非 DCA 模式（受控配額／官方雙閾值）；切回 **DCA / NNA 模式** 即可於此處即時拖曳 DCA 警報閾值拉桿。",
                "ℹ️ Sidebar is currently in non-DCA mode (Quota / Official); switch back to **DCA / NNA mode** to use the interactive threshold sliders here.",
            ))

        st.markdown(tr("#### 🎯 24h 複合風險百分位量表 (OOF Risk Percentile)", "#### 🎯 24h Composite Risk Percentile Gauge (OOF Reference)"))
        if has_oof_ref and oof_comp_sorted is not None:
            fig_gauge = plot_composite_percentile_gauge(
                comp_pr=comp_pr, fold_comp_prs=fold_comp_prs, loaded_folds=loaded_folds,
                red_quota_pct=red_quota_pct, yellow_quota_pct=yellow_quota_pct,
                comp_prob=comp_prob, comp_baseline_prev_pct=comp_baseline_prev_pct,
                lang=cur_lang,
            )
            st.pyplot(fig_gauge)
            plt.close(fig_gauge)
        else:
            st.info(tr("ℹ️ 未偵測到 OOF 校準分佈檔，無法繪製風險百分位量表。", "ℹ️ OOF calibration distribution not found; unable to render percentile gauge."))

        _strat_exp_title = (
            tr(
                f"📊 當前配額之實戰分層效能 (Hold-out Test｜24h 複合 ROC-AUC {test_comp_stats['roc_auc']:.4f} / PR-AUC {test_comp_stats['pr_auc']:.4f})",
                f"📊 Hold-out Test Stratification Performance (24h Composite ROC-AUC {test_comp_stats['roc_auc']:.4f} / PR-AUC {test_comp_stats['pr_auc']:.4f})",
            )
            if (test_comp_stats is not None and np.isfinite(test_comp_stats["roc_auc"]))
            else tr("📊 當前配額之實戰分層效能 (Hold-out Test)", "📊 Hold-out Test Stratification Performance")
        )
        with st.expander(_strat_exp_title, expanded=False):
            if test_comp_stats is not None:
                st.caption(tr(
                    f"24h 複合終點獨立測試集驗證（n = {test_comp_stats['n_valid']:,}，複合盛行率 `{test_comp_stats['prev_pct']:.1f}%`｜"
                    f"ROC-AUC **`{test_comp_stats['roc_auc']:.4f}`**｜PR-AUC **`{test_comp_stats['pr_auc']:.4f}`**）",
                    f"24h Composite Hold-out Validation (n = {test_comp_stats['n_valid']:,}, Prevalence `{test_comp_stats['prev_pct']:.1f}%` | "
                    f"ROC-AUC **`{test_comp_stats['roc_auc']:.4f}`** | PR-AUC **`{test_comp_stats['pr_auc']:.4f}`**)",
                ))
                c_tier = tr("風險分層 (OOF 定錨)", "Risk Tier (OOF Anchored)")
                c_ppv = tr("實際發生率 (PPV)", "Event Rate (PPV)")
                c_lift = tr("風險富集", "Risk Lift")
                c_cap = tr("捕獲急重症比例", "Acute Capture / NPV")
                strat_table = pd.DataFrame([
                    {
                        c_tier: tr(f"🔴 紅燈區 (Top {red_quota_pct:.1f}%)", f"🔴 Red Zone (Top {red_quota_pct:.1f}%)"),
                        c_ppv: f"{test_comp_stats['red_ppv_pct']:.1f}%",
                        c_lift: f"{test_comp_stats['red_lift']:.1f}x",
                        c_cap: f"{test_comp_stats['red_capture_pct']:.1f}%",
                    },
                    {
                        c_tier: tr(f"🟡 黃+紅區 (Top {yellow_quota_pct:.0f}%)", f"🟡 Yellow+Red Zone (Top {yellow_quota_pct:.0f}%)"),
                        c_ppv: f"{test_comp_stats['yr_ppv_pct']:.1f}%",
                        c_lift: f"{test_comp_stats['yr_lift']:.1f}x",
                        c_cap: f"{test_comp_stats['yr_capture_pct']:.1f}%",
                    },
                    {
                        c_tier: tr(f"🟢 綠燈區 (剩餘 {100.0 - yellow_quota_pct:.0f}%)", f"🟢 Green Zone (Remaining {100.0 - yellow_quota_pct:.0f}%)"),
                        c_ppv: f"{100.0 - test_comp_stats['green_npv_pct']:.1f}%",
                        c_lift: "-",
                        c_cap: tr(f"排除安全度 NPV {test_comp_stats['green_npv_pct']:.1f}%", f"Rule-out NPV {test_comp_stats['green_npv_pct']:.1f}%"),
                    },
                ])
                st.dataframe(strat_table, width="stretch", hide_index=True, height=150)
                if use_dca_mode:
                    dca_red_res = compute_dca_net_benefit(oof_ref_bundle["test_comp_y"], active_test_comp_probs, comp_th_red)
                    dca_yel_res = compute_dca_net_benefit(oof_ref_bundle["test_comp_y"], active_test_comp_probs, comp_th_yellow)
                    if dca_red_res is not None and dca_yel_res is not None:
                        st.info(tr(
                            f"📐 **DCA 臨床淨效益驗證 (Hold-out Test)**：\n\n• 🔴 紅線 `p_t="
                            f"{dca_red_res['pt'] * 100:.1f}%` (NNA={dca_red_res['nna']:.1f})：Net Benefit = **`"
                            f"{dca_red_res['nb_model']:.4f}`** (優於 Treat-All/None **`+{dca_red_res['nb_gain']:.4f}`**，PPV `{dca_red_res['ppv_pct']:.1f}%` / Recall `{dca_red_res['recall_pct']:.1f}%`)\n\n• 🟡 黃線 `p_t="
                            f"{dca_yel_res['pt'] * 100:.1f}%` (NNA={dca_yel_res['nna']:.0f})：Net Benefit = **`"
                            f"{dca_yel_res['nb_model']:.4f}`** (優於 Treat-All/None **`+{dca_yel_res['nb_gain']:.4f}`**，每 100 名病患減少 **`{dca_yel_res['avoided_per_100']:.1f}`** 次無效處置)",
                            f"📐 **DCA Clinical Net Benefit Validation (Hold-out Test)**:\n\n• 🔴 Red Threshold `p_t="
                            f"{dca_red_res['pt'] * 100:.1f}%` (NNA={dca_red_res['nna']:.1f}): Net Benefit = **`"
                            f"{dca_red_res['nb_model']:.4f}`** (Gain over Treat-All/None **`+{dca_red_res['nb_gain']:.4f}`**, PPV `{dca_red_res['ppv_pct']:.1f}%` / Recall `{dca_red_res['recall_pct']:.1f}%`)\n\n• 🟡 Yellow Threshold `p_t="
                            f"{dca_yel_res['pt'] * 100:.1f}%` (NNA={dca_yel_res['nna']:.0f}): Net Benefit = **`"
                            f"{dca_yel_res['nb_model']:.4f}`** (Gain over Treat-All/None **`+{dca_yel_res['nb_gain']:.4f}`**, **`{dca_yel_res['avoided_per_100']:.1f}`** net unnecessary alerts avoided per 100 patients)",
                        ))

                else:
                    st.caption(tr(
                        f"💡 **臨床判讀提醒**：低盛行率急診事件中，單次檢傷著重「風險排序與資源分流」。在當前設定下，僅優先通報前 `"
                        f"{yellow_quota_pct:.0f}%` 病患即可攔截全體 **`{test_comp_stats['yr_capture_pct']:.1f}%`** 的 24h 急重症個案，其餘綠燈群排除安全度達 **`"
                        f"{test_comp_stats['green_npv_pct']:.1f}%`**。",
                        f"💡 **Clinical Note**: For low-prevalence ED deterioration, triage prioritizes risk ranking and resource allocation. Flagging the top `"
                        f"{yellow_quota_pct:.0f}%` captures **`{test_comp_stats['yr_capture_pct']:.1f}%`** of all 24h acute events while maintaining **`{test_comp_stats['green_npv_pct']:.1f}%`** rule-out NPV in the green tier.",
                    ))
            else:
                st.info(tr(
                    "ℹ️ 尚未載入測試集複合參考預測，請確認 `deployment_calibration_and_preds_v4_3.npz` 完整。",
                    "ℹ️ Hold-out composite reference predictions not loaded; please verify `deployment_calibration_and_preds_v4_3.npz`.",
                ))

        st.divider()

        dv1, dv2, dv3, dv4 = st.columns(4)
        dv1.metric(tr("休克指數 (Shock Index)", "Shock Index (HR/SBP)"), f"{vitals_info['shock_index']:.2f}" if np.isfinite(vitals_info["shock_index"]) else "N/A")
        dv2.metric(tr("脈壓差 (Pulse Pressure)", "Pulse Pressure"), f"{vitals_info['pulse_pressure']:.0f} mmHg" if np.isfinite(vitals_info["pulse_pressure"]) else "N/A")
        dv3.metric(tr("平均動脈壓 (MAP)", "Mean Arterial Pressure"), f"{vitals_info['map']:.1f} mmHg" if np.isfinite(vitals_info["map"]) else "N/A")
        dv4.metric(tr("血氧呼吸比 (SpO₂ / RR)", "SpO₂ / RR Ratio"), f"{vitals_info['spo2_rr']:.2f}" if np.isfinite(vitals_info["spo2_rr"]) else "N/A")

        st.divider()

        mode_tag = (
            tr(f"DCA 臨床淨效益閾值 (NNA 倍率 {dca_nna_scale:.1f}x)", f"DCA Net Benefit (NNA Scale {dca_nna_scale:.1f}x)")
            if use_dca_mode
            else (
                tr(f"受控配額: 紅 Top {red_quota_pct:.1f}% / 黃 Top {yellow_quota_pct:.0f}%", f"Quota: Red Top {red_quota_pct:.1f}% / Yellow Top {yellow_quota_pct:.0f}%")
                if use_percentile_mode
                else tr("v4.3 官方雙閾值", "v4.3 Official Dual-Threshold")
            )
        )
        st.subheader(tr(
            f"🚨 院前 24h 核心急重症細項（8 項，依風險百分位排序｜{mode_tag}）",
            f"🚨 24h Core Acute Deterioration Endpoints (8 Tasks, Ranked by PR | {mode_tag})",
        ))
        acute_display_cols = ["status", "clinical_name", "top_rank_str", "risk_pr", "baseline_lift", "pred_prob", "pred_std", "ground_truth_str", "clinical_action", "test_roc_auc"]
        acute_table_df = acute_sorted[acute_display_cols].copy()
        if enable_prehospital_novitals and novitals_abstain_t01_t02:
            abs_mask = acute_sorted["abstained"].values
            for num_col in ("risk_pr", "baseline_lift", "pred_prob", "pred_std"):
                acute_table_df.loc[abs_mask, num_col] = np.nan

        col_rename_acute = {
            "status": tr("燈號", "Tier"),
            "clinical_name": tr("院前 24h 核心急重症 (8 Tasks)", "24h Acute Endpoint (8 Tasks)"),
            "top_rank_str": tr("全體急診排名", "ED Rank"),
            "risk_pr": tr("風險百分位 (PR)", "Risk PR"),
            "baseline_lift": tr("相對基線倍數", "Baseline Lift"),
            "pred_prob": tr("5-Fold校準機率", "5-Fold Cal Prob"),
            "pred_std": tr("跨Fold SD", "Fold SD"),
            "ground_truth_str": tr("實際結局 (GT)", "Ground Truth"),
            "clinical_action": tr("建議處置", "Clinical Action"),
            "test_roc_auc": "Test ROC-AUC",
        }
        st.dataframe(
            acute_table_df.rename(columns=col_rename_acute).style.format({
                col_rename_acute["risk_pr"]: "{:.1f}",
                col_rename_acute["baseline_lift"]: "{:.1f}x",
                col_rename_acute["pred_prob"]: "{:.4f}",
                col_rename_acute["pred_std"]: "{:.4f}",
                "Test ROC-AUC": "{:.4f}",
            }, na_rep="-"),
            width="stretch", height=330, hide_index=True,
        )

        st.divider()

        col_vis_hdr, col_vis_opt1, col_vis_opt2 = st.columns([1.8, 1.15, 1.15])
        with col_vis_hdr:
            st.subheader(tr("📊 風險分佈與 5-Fold 共識視覺化", "📊 Risk Distribution & 5-Fold Consensus"))
        with col_vis_opt1:
            vis_scope = _synced_radio(
                tr("顯示任務範圍", "Task Scope"),
                options=["ACUTE8", "ALL15"],
                state_key="v43_vis_scope",
                format_func=lambda k: tr("聚焦 8 項 24h 核心急重症", "8 Core 24h Acute Tasks") if k == "ACUTE8" else tr("展開全部 15 項任務", "All 15 Tasks"),
                default="ACUTE8", horizontal=True,
            )
        with col_vis_opt2:
            vis_metric_opts = ["PR", "PROB"] if has_oof_ref else ["PROB"]
            vis_metric = _synced_radio(
                tr("Y 軸尺度", "Y-Axis Scale"),
                options=vis_metric_opts,
                state_key="v43_vis_metric",
                format_func=lambda k: tr("風險百分位 (PR 0–100)", "Risk Percentile (PR 0–100)") if k == "PR" else tr("絕對校準機率 (Prob)", "Calibrated Probability"),
                default=vis_metric_opts[0], horizontal=True,
            )

        plot_df = acute_sorted if vis_scope == "ACUTE8" else sorted_res
        if vis_metric == "PR" and has_oof_ref:
            fig_5fold_dist = plot_5fold_percentile_distribution(
                plot_df, loaded_folds=loaded_folds, red_quota_pct=red_quota_pct, yellow_quota_pct=yellow_quota_pct,
                title_scope=tr("院前 24h 核心急重症 (8 項)", "24h Core Acute Tasks (8)") if vis_scope == "ACUTE8" else tr("全部 15 項惡化任務", "All 15 Deterioration Tasks"),
                lang=cur_lang,
            )
        else:
            fig_5fold_dist = plot_5fold_traffic_light_distribution(plot_df, loaded_folds, lang=cur_lang)
        st.pyplot(fig_5fold_dist)
        plt.close(fig_5fold_dist)

        n_sec_red = int((secondary_df["risk_level"].values == 2).sum())
        n_sec_yellow = int((secondary_df["risk_level"].values == 1).sum())
        with st.expander(
            tr(
                f"🏥 展開檢視：住院期間與遠期預後指標 (其餘 7 項：ICU Stay、7d–365d 死亡、住院死亡｜🔴{n_sec_red} 🟡{n_sec_yellow})",
                f"🏥 Expand: In-Hospital & Long-Term Outcomes (Remaining 7 Tasks: ICU Stay, 7d–365d / In-Hosp Mortality | 🔴{n_sec_red} 🟡{n_sec_yellow})",
            ),
            expanded=False,
        ):
            st.caption(tr(
                "遠期死亡率（28d–365d）與住院期間結局受院內後續診療影響較大，預設收合以保持院前 24h 檢傷主視覺聚焦。",
                "Long-term mortality (28d–365d) and in-hospital outcomes are heavily influenced by downstream inpatient care; collapsed by default to keep pre-hospital 24h triage focused.",
            ))
            sec_cols = ["task_group", "status", "clinical_name", "top_rank_str", "risk_pr", "baseline_lift", "pred_prob", "pred_std", "ground_truth_str", "test_roc_auc"]
            sec_rename = {
                "task_group": tr("分類", "Group"),
                "status": tr("燈號", "Tier"),
                "clinical_name": tr("指標名稱", "Endpoint"),
                "top_rank_str": tr("全體急診排名", "ED Rank"),
                "risk_pr": tr("風險百分位 (PR)", "Risk PR"),
                "baseline_lift": tr("相對基線倍數", "Baseline Lift"),
                "pred_prob": tr("5-Fold校準機率", "5-Fold Cal Prob"),
                "pred_std": tr("跨Fold SD", "Fold SD"),
                "ground_truth_str": tr("實際結局 (GT)", "Ground Truth"),
                "test_roc_auc": "Test ROC-AUC",
            }
            st.dataframe(
                secondary_sorted[sec_cols].rename(columns=sec_rename).style.format({
                    sec_rename["risk_pr"]: "{:.1f}",
                    sec_rename["baseline_lift"]: "{:.1f}x",
                    sec_rename["pred_prob"]: "{:.4f}",
                    sec_rename["pred_std"]: "{:.4f}",
                    "Test ROC-AUC": "{:.4f}",
                }, na_rep="-"),
                width="stretch", height=300, hide_index=True,
            )

        with st.expander(tr(
            "🔍 展開檢視：v4.3 全 15 項官方雙閾值、校準參數 (Temp/Bias) 與測試集捕獲率明細表",
            "🔍 Expand: Full 15-Task Official Thresholds, Calibration Parameters (Temp/Bias) & Hold-out Capture Rates",
        ), expanded=False):
            test_y_mat = oof_ref_bundle["test_y_matrix"]
            cap_red_list, cap_yr_list = [], []
            for t_i in range(len(results_df)):
                if (
                    has_oof_ref
                    and oof_task_sorted is not None
                    and ref_test_probs_cal is not None
                    and test_y_mat is not None
                ):
                    st_t = evaluate_quota_stratification(
                        test_y_mat[:, t_i],
                        ref_test_probs_cal[:, t_i],
                        oof_task_sorted[:, t_i],
                        red_quota_pct=red_quota_pct,
                        yellow_quota_pct=yellow_quota_pct,
                    )
                    cap_red_list.append(st_t["red_capture_pct"] if st_t is not None else np.nan)
                    cap_yr_list.append(st_t["yr_capture_pct"] if st_t is not None else np.nan)
                else:
                    cap_red_list.append(np.nan)
                    cap_yr_list.append(np.nan)

            m_grp = tr("分類", "Group")
            m_name = tr("臨床惡化指標", "Endpoint")
            m_anchor = tr("紅線定錨方式", "Redline Anchor")
            m_prev = tr("基線盛行率(%)", "Base Prev (%)")
            m_rank = tr("當前排名", "Current Rank")
            m_prob = tr("5-Fold集成機率", "5-Fold Prob")
            m_cap_r = tr(f"Test Top {red_quota_pct:.1f}% 捕獲(%)", f"Test Top {red_quota_pct:.1f}% Capture (%)")
            m_cap_y = tr(f"Test Top {yellow_quota_pct:.0f}% 捕獲(%)", f"Test Top {yellow_quota_pct:.0f}% Capture (%)")
            m_th_l = tr("官方黃線 τ_low", "Official τ_low")
            m_th_h = tr("官方紅線 τ_high", "Official τ_high")
            m_prs = tr("紅燈 Test P / R / Sp", "Red Test P / R / Sp")
            m_temp = tr("校準溫度 T", "Cal Temp T")
            m_bias = tr("校準偏置 b", "Cal Bias b")

            method_df = pd.DataFrame({
                m_grp: results_df["task_group"],
                m_name: results_df["clinical_name"],
                m_anchor: [
                    tr("🛡️ 護欄 + Bootstrap", "🛡️ Guardrail + Bootstrap") if tid in guardrail_tasks else tr("標準分級檢傷", "Standard Triage")
                    for tid in results_df["task_id"]
                ],
                m_prev: results_df["baseline_prev_pct"],
                m_rank: results_df["top_rank_str"],
                m_prob: results_df["pred_prob"],
                m_cap_r: cap_red_list,
                m_cap_y: cap_yr_list,
                m_th_l: results_df["official_th_low"],
                m_th_h: results_df["official_th_high"],
                m_prs: [
                    f"{p:.3f} / {r:.3f} / {s:.3f}" if np.isfinite(p) else "-"
                    for p, r, s in zip(
                        results_df.get("test_triage_precision", np.full(15, np.nan)),
                        results_df.get("test_triage_recall", np.full(15, np.nan)),
                        results_df.get("test_triage_specificity", np.full(15, np.nan)),
                    )
                ],
                m_temp: active_temps,
                m_bias: active_biases,
                "Test Adap-ECE": results_df["test_adaptive_ece_cal"] if "test_adaptive_ece_cal" in results_df.columns else np.nan,
                "Test Pred/True": results_df["test_pred_to_true_ratio"] if "test_pred_to_true_ratio" in results_df.columns else np.nan,
            })
            st.dataframe(
                method_df.style.format({
                    m_prev: "{:.3f}%",
                    m_prob: "{:.4f}",
                    m_cap_r: "{:.1f}%",
                    m_cap_y: "{:.1f}%",
                    m_th_l: "{:.4f}",
                    m_th_h: "{:.4f}",
                    m_temp: "{:.3f}",
                    m_bias: "{:+.3f}",
                    "Test Adap-ECE": "{:.5f}",
                    "Test Pred/True": "{:.2f}x",
                }, na_rep="-"),
                width="stretch", height=585, hide_index=True,
            )

        with st.expander(tr(
            "📚 方法與參考文獻 (References — 檢傷、機率校準、DCA 與創傷定義)",
            "📚 Methods & References (Triage, Calibration, DCA & Trauma Definitions)",
        ), expanded=False):
            st.markdown(
                """
                * **Decision Curve Analysis (DCA / Net Benefit / NNA)**: Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*, 26(6), 565–574.
                * **Probability Calibration & Adaptive ECE**: Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*, PMLR 70:1321–1330; Nixon, J., Dusenberry, M. W., Zhang, L., Jerfel, G., & Tran, D. (2019). Measuring calibration in deep learning. *CVPR Workshops*.
                * **Youden's J Screening Threshold**: Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*, 3(1), 32–35.
                * **Shock Index & SpO₂/RR Derived Features**: Allgöwer, M., & Burri, C. (1967). Schockindex. *Deutsche Medizinische Wochenschrift*, 92(43), 1947–1950; Roca, O., et al. (2016). Predicting success of high-flow nasal cannula in pneumonia patients with hypoxemic respiratory failure: The utility of the ROX index. *Journal of Critical Care*, 35, 200–205.
                * **Multimodal ED Datasets & NTDS Trauma Criteria**: Johnson, A. E. W., et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10, 1; Gow, B., et al. (2023). MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (v1.0). *PhysioNet*; Alcaraz, J. M. L., & Strodthoff, N. (2024). MDS-ED: Multimodal Decision Support in the Emergency Department. *PhysioNet*; ACS-COT *National Trauma Data Standard (NTDS)*.
                """
            )

    # =========================================================
    # Tab 2: ECG 12 導程閱片與三層因果定位（原 Tab 3）
    # =========================================================
    with tab2:
        if enable_vitals_only_mode:
            st.markdown(
                f"""
                <div style="border-left: 6px solid #5C768D; background-color: #F2F5F7;
                            padding: 18px 22px; border-radius: 8px; margin: 12px 0;">
                    <div style="font-size: 1.12rem; font-weight: 800; color: #1F2933; margin-bottom: 6px;">
                        {tr('🩺 目前處於「純生命徵象初評模式 (Vitals-Only)」— 尚未匯入 12 導程心電圖波形',
                            '🩺 Currently in Vitals-Only Initial Mode — 12-Lead ECG Not Yet Imported')}
                    </div>
                    <div style="font-size: 0.93rem; color: #334155; line-height: 1.55;">
                        {tr('本模式嚴格不使用 12 導程心電圖波形推論。當救護現場完成補測後，點擊下方按鈕（或頁面頂部 <strong>[＋ 匯入 12 導程 ECG]</strong>）即可保留現有生命徵象數值，立即升級為 v4.3 多模態評估並開啟標準 3×4 紅格紙閱片與三層因果定位。',
                            'This mode strictly excludes 12-lead ECG waveforms from inference. Once obtained on scene or en route, click below (or <strong>[＋ Import 12-Lead ECG]</strong> at the top) to preserve current vitals and immediately unlock v4.3 multimodal assessment, standard 3×4 ECG display, and 3-layer causal attribution.')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                tr("＋ 匯入 12 導程 ECG 並開啟波形與三層定位", "＋ Import 12-Lead ECG & Open Waveform Attribution"),
                type="primary",
                key="vo_tab2_import_ecg_btn",
            ):
                _upgrade_vitals_only_to_multimodal()
        else:
            xai_mode_desc = (
                tr("純心電圖盲測模式 (h_clin = 0)", "Pure-ECG Blind Mode (h_clin = 0)") if force_pure_ecg
                else (
                    tr("院前缺生命徵象模式（OOF 截距校正）", "Pre-hospital No-Vitals Mode (OOF Recal)") if use_novitals_recal
                    else (tr("院前缺生命徵象模式（未校正）", "Pre-hospital No-Vitals Mode (Uncal)") if enable_prehospital_novitals else tr("完整多模態模式", "Full Multimodal Mode"))
                )
            )
            xai_kwargs = dict(
                models=models, loaded_folds=loaded_folds, device=device,
                ecg_filt=filt_ecg_np, demo_cont_raw_np=custom_demo_cont,
                clin_cat_encoded_np=clin_cat_encoded, clin_cont_model_np=clin_cont_model,
                fold_scalers=fold_scalers, global_scaler=global_scaler,
                active_temps=active_temps, active_biases=active_biases,
                th_low_arr=results_df["th_low"].values, th_high_arr=results_df["th_high"].values,
                y_true_np=y_true_np, sample_idx=selected_test_row, study_id=study_id,
                clip_v=float(cfg["cont_clip_value"]), apply_calibration=has_full_calibration,
                enforce_monotonicity=enforce_monotonicity, force_pure_ecg=force_pure_ecg,
                ensemble_prob_space=use_prob_space_ensemble, mode_desc=xai_mode_desc, default_task_idx=5,
                ecg_raw=ecg_sample, ecg_denoised=denoised_ecg,
            )
            try:
                sig_xai = inspect.signature(render_ecg_3layer_xai_tab)
                accepts_lang = ("lang" in sig_xai.parameters) or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_xai.parameters.values()
                )
            except Exception:
                accepts_lang = False

            if accepts_lang:
                xai_kwargs["lang"] = cur_lang
            elif not is_zh:
                st.caption("ℹ️ Note: Internal labels and plots inside this tab are rendered by external module `ecg_3layer_xai_tab.py`.")

            render_ecg_3layer_xai_tab(**xai_kwargs)

            st.divider()
            render_gcx_population_section_v43(
                gcx_dir=GCX_DIR,
                model_dir=MODEL_DIR,
                selected_test_row=selected_test_row,
                lang=cur_lang,
            )

    # =========================================================
    # Tab 3: 資料集 Label 詳述與 MIMIC-IV Tabular Data 分佈視覺化
    # =========================================================
    with tab3:
        cur_pt_vals = {}
        all_pt_cont_names = clin_cont_names[:orig_raw_k] + derived_names
        for _fi, _fn in enumerate(all_pt_cont_names):
            if _fi < len(clin_cont_full):
                cur_pt_vals[_fn] = float(clin_cont_full[_fi])
        render_dataset_overview_tab_v43(
            profile=oof_ref_bundle.get("dataset_profile"),
            df_summary=df_summary,
            schema=schema,
            cfg=cfg,
            cur_patient_vals=cur_pt_vals,
            cur_patient_age=vitals_info.get("age", np.nan),
            selected_test_row=selected_test_row,
        )

    # =========================================================
    # Tab 4: TCAV 概念分析（已移除下方 v4.3 雙重去偏誤機制）
    # =========================================================
    with tab4:
        render_tcav_dashboard_v43(TCAV_DIR)

        with st.expander(tr(
            "📚 方法與參考文獻 (References — TCAV、臨床生理驗證、多模態融合與欠規格化)",
            "📚 Methods & References (TCAV, Physiology Validation, Multimodal Fusion & Underspecification)",
        ), expanded=False):
            st.markdown(
                """
                * **Testing with Concept Activation Vectors (TCAV)**: Kim, B., Wattenberg, M., Gilmer, J., Cai, C., Wexler, J., Viegas, F., & Sayres, R. (2018). Interpretability beyond feature attribution: Quantitative testing with concept activation vectors (TCAV). *ICML 2018*, PMLR 80:2668–2677.
                * **Benjamini–Hochberg FDR**: Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300.
                * **Shock Index & Perfusion**: Allgöwer, M., & Burri, C. (1967). Schockindex. *DMW*, 92(43), 1947–1950; Rady, M. Y., et al. (1994). A comparison of the shock index and conventional vital signs in the ED. *Annals of Emergency Medicine*, 24(4), 685–690.
                * **Relative Bradycardia & Cardiac Arrest**: Demetriades, D., et al. (1998). Relative bradycardia in patients with traumatic hypotension. *Journal of Trauma*, 45(3), 534–539; Andersen, L. W., et al. (2019). In-hospital cardiac arrest: a review. *JAMA*, 321(12), 1200–1210.
                * **Shortcut Learning & ECG Denoising**: Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2(11), 665–673; Kligfield, P., et al. (2007). *Circulation*, 115(10), 1306–1324; Chiang, H.-T., et al. (2019). *IEEE Access*, 7, 60806–60813.
                * **Trauma vs. Sepsis Shock Guidelines**: ACS-COT *NTDS Data Dictionary*; Rossaint, R., et al. (2023). European guideline on management of major bleeding following trauma (6th ed.). *Critical Care*, 27, 80; Singer, M., et al. (2016). Sepsis-3. *JAMA*, 315(8), 801–810.
                * **ECG-Age & EHR Process Bias**: Attia, Z. I., et al. (2019). *Circ. Arrhythm. Electrophysiol.*, 12(9), e007284; Lima, E. M., et al. (2021). *Nature Communications*, 12, 5117; Agniel, D., Kohane, I. S., & Weber, G. M. (2018). *BMJ*, 361, k1479.
                * **FiLM, Modality Dropout & MDS-ED**: Perez, E., et al. (2018). *AAAI*; Neverova, N., et al. (2016). *IEEE TPAMI*, 38(8), 1692–1706; Alcaraz, J. M. L., & Strodthoff, N. (2024). *PhysioNet*.
                * **Underspecification & Deep Ensembles**: D'Amour, A., et al. (2022). *JMLR*, 23(226), 1–61; Lakshminarayanan, B., et al. (2017). *NeurIPS*, 30.
                """
            )

    # =========================================================
    # Tab 5: 壓力測試與消融對照
    # =========================================================
    with tab5:
        render_stress_test_dashboard_v43(STRESS_TEST_DIR, MODEL_DIR, baselines_dir=BASELINES_DIR, ablation_dir=ABLATION_LC_DIR)


if __name__ == "__main__":
    main()
