# ==========================================
# 檔名: ecg_3layer_xai_tab.py
# 功能: 供 app_prehospital_cdss_v4_3.py (v4.3 主系統) 直接掛載之「Tab 3：ECG 三層因果定位（按需運算）」模組
# 整合設計優勢:
#   1. 零重複載入：直接共用主系統已快取之 5-Fold models、fold_scalers、filt_ecg_np 與校準參數
#   2. 100% 狀態同步：自動連動側邊欄「個案檢索」「反事實微調」「院前缺生命徵象 OOF 校準」「純 ECG 模式」「電極假影測試」
#   3. 按需執行＋Session 快取：未按下「執行三層定位」前零額外推論開銷，不拖慢 Tab 1 日常檢傷瀏覽速度
#   4. 零棄用警示：全面採用 Streamlit width="stretch"，按鈕維持系統預設，控制項採莫蘭迪鼠尾草綠
#   5. 完整中英雙語支援：自動接收主程式傳入之 lang="zh" | "en"（或讀取 st.session_state["cdss_lang"]），切換語系免重算快取
#   6. 紅格讀片同步採用 QRS-Gated DAE v2 波形（2×2 Median Beat、Lead II 10s 節律條、全 12 導程 4×3 Median Beat）
# 參考文獻:
#   - Bender et al., IEEE JBHI 2023 (DOI: 10.1109/JBHI.2023.3271858)
#   - Wagner et al., Comput Biol Med 2024; 176: 108525 (DOI: 10.1016/j.compbiomed.2024.108525)
#   - Hempel et al., IEEE EMBC 2024
# ==========================================
import hashlib
import math
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import torch.nn.functional as F

try:
    import neurokit2 as nk
    HAS_NEUROKIT = True
except ImportError:
    HAS_NEUROKIT = False

LEAD_NAMES = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]
TASK_NAMES = [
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


FS = 500.0
SEQ_LEN = 5000
CARDIAC_ARREST_IDX = 5  # Task 06

# 莫蘭迪／大地色介面系統 ＋ 標準臨床心電圖紅格紙配色
MORANDI = {
    "bg_soft": "#FAF8F5",
    "sidebar": "#F2EFE9",
    "card_bg": "#FFFFFF",
    "warm_card": "#F8F5EF",
    "border": "#E2DCD2",
    "ink": "#3D405B",         # 深岩藍灰
    "muted": "#6D727E",       # 次要說明灰
    "pos": "#C85A3F",         # 陶土磚紅 (推升風險 / 因果正向貢獻)
    "neg": "#52796F",         # 鼠尾草綠 (保護性 / 負向貢獻)
    "amber": "#C99A4E",       # 暖砂金 (原生 Attention / 黃線)
    "ctrl_on": "#6E8E7F",     # 莫蘭迪鼠尾草綠 (Radio / Toggle / Focus 啟用色，徹底取代預設亮紅)
    "ctrl_off": "#D8D2C8",    # 莫蘭迪暖灰 (Toggle / Radio 未啟用底色)
    "ctrl_border": "#B7AFA3", # 莫蘭迪邊框灰
    "btn_bg": "#E5A342",      # 莫蘭迪暖橘黃按鈕主色
    "btn_hover": "#D18F2E",   # 莫蘭迪暖橘黃懸停
    "btn_active": "#B87B22",  # 莫蘭迪暖橘黃點擊
    "btn_text": "#2B2112",    # 深暖棕字 (高對比度 > 7:1)
    "grid": "#E6E1D8",
    # 標準臨床 ECG 紙色
    "ecg_paper": "#FFF9F8",
    "ecg_minor": "rgba(225, 130, 130, 0.22)",
    "ecg_major": "rgba(205, 92, 92, 0.45)",
    "ecg_trace": "#1E2233",
}


def _resolve_lang(lang: str = None) -> str:
    if lang in ("zh", "en"):
        return lang
    return "en" if st.session_state.get("cdss_lang", "zh") == "en" else "zh"


def _tr(zh: str, en: str, lang: str = None) -> str:
    return zh if _resolve_lang(lang) == "zh" else en


TASK_ZH_MAP = {
    "deterioration_severe_hypoxemia":       "Task 01｜重度低血氧",
    "deterioration_ecmo":                   "Task 02｜ECMO 啟動",
    "deterioration_vasopressors":           "Task 03｜升壓劑需求",
    "deterioration_inotropes":              "Task 04｜強心劑需求",
    "deterioration_mechanical_ventilation": "Task 05｜插管／機械通氣",
    "deterioration_cardiac_arrest":         "Task 06｜24h 心搏停止",
    "deterioration_icu_24h":                "Task 07｜24h 轉入 ICU",
    "deterioration_icu_stay":               "Task 08｜住院期間轉入 ICU",
    "deterioration_mortality_1d":           "Task 09｜1 日內死亡",
    "deterioration_mortality_7d":           "Task 10｜7 日內死亡",
    "deterioration_mortality_28d":          "Task 11｜28 日內死亡",
    "deterioration_mortality_90d":          "Task 12｜90 日內死亡",
    "deterioration_mortality_180d":         "Task 13｜180 日內死亡",
    "deterioration_mortality_365d":         "Task 14｜365 日內死亡",
    "deterioration_mortality_stay":         "Task 15｜住院期間死亡",
}

TASK_EN_MAP = {
    "deterioration_severe_hypoxemia":       "Task 01 | Severe Hypoxemia",
    "deterioration_ecmo":                   "Task 02 | ECMO",
    "deterioration_vasopressors":           "Task 03 | Vasopressors",
    "deterioration_inotropes":              "Task 04 | Inotropes",
    "deterioration_mechanical_ventilation": "Task 05 | Mechanical Ventilation",
    "deterioration_cardiac_arrest":         "Task 06 | 24h Cardiac Arrest",
    "deterioration_icu_24h":                "Task 07 | 24h ICU Admission",
    "deterioration_icu_stay":               "Task 08 | ICU Stay (Any)",
    "deterioration_mortality_1d":           "Task 09 | 1-Day Mortality",
    "deterioration_mortality_7d":           "Task 10 | 7-Day Mortality",
    "deterioration_mortality_28d":          "Task 11 | 28-Day Mortality",
    "deterioration_mortality_90d":          "Task 12 | 90-Day Mortality",
    "deterioration_mortality_180d":         "Task 13 | 180-Day Mortality",
    "deterioration_mortality_365d":         "Task 14 | 365-Day Mortality",
    "deterioration_mortality_stay":         "Task 15 | In-Hospital Mortality",
}


def _get_task_label(task_name: str, lang: str = None) -> str:
    if _resolve_lang(lang) == "en":
        return TASK_EN_MAP.get(task_name, task_name)
    return TASK_ZH_MAP.get(task_name, task_name)


# 嚴格對齊 MIMIC-IV 原生順序: ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]
# index 4 = aVF, index 5 = aVL
ANATOMICAL_WALLS = [
    ("下壁 (II, III, aVF)",       "Inferior (II, III, aVF)",       [1, 2, 4]),
    ("前壁／中隔 (V1–V4)",        "Anterior/Septal (V1–V4)",       [6, 7, 8, 9]),
    ("側壁 (I, aVL, V5, V6)",     "Lateral (I, aVL, V5, V6)",      [0, 5, 10, 11]),
    ("aVR (主幹／廣泛缺血參考)",  "aVR (LM / Diffuse Ischemia)",   [3]),
]

WALL_SHORT_ZH = {
    0: "下壁",
    1: "前壁／中隔",
    2: "側壁",
    3: "aVR",
}
WALL_SHORT_EN = {
    0: "Inferior",
    1: "Anterior/Septal",
    2: "Lateral",
    3: "aVR",
}

LEAD_TO_WALL = {}
LEAD_TO_WALL_IDX = {}
for _wi, (_w_zh, _w_en, _l_idxs) in enumerate(ANATOMICAL_WALLS):
    for _li in _l_idxs:
        LEAD_TO_WALL[_li] = _w_zh
        LEAD_TO_WALL_IDX[_li] = _wi


def _get_wall_label(wall_idx: int, lang: str = None) -> str:
    return ANATOMICAL_WALLS[wall_idx][0] if _resolve_lang(lang) == "zh" else ANATOMICAL_WALLS[wall_idx][1]


def _get_wall_short(wall_idx: int, lang: str = None) -> str:
    return WALL_SHORT_ZH[wall_idx] if _resolve_lang(lang) == "zh" else WALL_SHORT_EN[wall_idx]


WAVE_SEGMENTS = [
    ("P",   "P 波",     "心房去極化"),
    ("PR",  "PR 段",    "房室傳導等電位"),
    ("QRS", "QRS 波群", "心室去極化"),
    ("ST",  "ST 段",    "心室早期復極 (J–J+80ms)"),
    ("T",   "T 波",     "心室復極"),
]

WAVE_SEGMENTS_EN = {
    "P":   ("P Wave",      "Atrial depolarization"),
    "PR":  ("PR Segment",  "AV conduction isoelectric"),
    "QRS": ("QRS Complex", "Ventricular depolarization"),
    "ST":  ("ST Segment",  "Early repolarization (J–J+80ms)"),
    "T":   ("T Wave",      "Ventricular repolarization"),
}


def _get_seg_label(seg_key: str, lang: str = None) -> str:
    if _resolve_lang(lang) == "en":
        return WAVE_SEGMENTS_EN[seg_key][0]
    for k, zh, _ in WAVE_SEGMENTS:
        if k == seg_key:
            return zh
    return seg_key


def _get_seg_desc(seg_key: str, lang: str = None) -> str:
    if _resolve_lang(lang) == "en":
        return WAVE_SEGMENTS_EN[seg_key][1]
    for k, _, desc in WAVE_SEGMENTS:
        if k == seg_key:
            return desc
    return seg_key


# 標準 4×3 臨床 12 導程排版順序 (每欄為一組解剖導程)
STANDARD_12_GRID_ORDER = [
    [0, 3, 6, 9],   # Row 1: I,   aVR, V1, V4
    [1, 5, 7, 10],  # Row 2: II,  aVL, V2, V5  (注意 MIMIC-IV index 5 = aVL!)
    [2, 4, 8, 11],  # Row 3: III, aVF, V3, V6  (注意 MIMIC-IV index 4 = aVF!)
]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _apply_clinical_monotonicity(probs: np.ndarray) -> np.ndarray:
    out = np.copy(probs)
    if out.ndim != 2 or out.shape[1] < 15:
        return out
    out[:, 8:14] = np.maximum.accumulate(out[:, 8:14], axis=1)
    out[:, 7] = np.maximum(out[:, 7], out[:, 6])
    return out


def _apply_single_scaler(
    vec: np.ndarray,
    medians: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    scale_first_k: int,
    clip_v: float = 5.0,
) -> np.ndarray:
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


def inject_morandi_xai_css():
    """為主系統移除 Streamlit 預設亮紅控制項（Radio/Toggle/Tag 改莫蘭迪鼠尾草綠），按鈕維持系統預設樣式。"""
    st.markdown(
        f"""
        <style>
            :root, .stApp {{
                --primary-color: {MORANDI['ctrl_on']} !important;
                accent-color: {MORANDI['ctrl_on']} !important;
            }}
            label[data-baseweb="radio"]:has(input:checked) > div:first-child,
            label[data-baseweb="radio"]:has(input[aria-checked="true"]) > div:first-child,
            label[data-baseweb="checkbox"]:has(input:checked) > div:first-child,
            label[data-baseweb="checkbox"]:has(input[aria-checked="true"]) > div:first-child {{
                background-color: {MORANDI['ctrl_on']} !important;
                border-color: {MORANDI['ctrl_on']} !important;
            }}
            span[data-baseweb="tag"] {{
                background-color: {MORANDI['ctrl_on']} !important;
                color: #FFFFFF !important;
                font-weight: 600 !important;
                border: 1px solid {MORANDI['neg']} !important;
            }}
            span[data-baseweb="tag"] svg {{
                fill: #FFFFFF !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@torch.no_grad()
def _compute_dae_denoised_mv(
    models: list,
    device: torch.device,
    ecg_filt: np.ndarray,
) -> np.ndarray:
    """若呼叫端未傳入 ecg_denoised，直接以已載入模型之 pretrained_dae 還原 QRS-Gated DAE v2 波形 (mV)。"""
    ecg_t = torch.from_numpy(np.asarray(ecg_filt, dtype=np.float32)).unsqueeze(0).to(device)
    means = ecg_t.mean(dim=-1, keepdim=True)
    stds = torch.clamp(ecg_t.std(dim=-1, keepdim=True), min=1e-2)
    use_dae_amp = device.type in ("mps", "cuda")

    outs = []
    for m in models:
        if getattr(m, "pretrained_dae", None) is None:
            continue
        m.eval()
        ecg_norm = torch.clamp(
            (ecg_t - means) / stds,
            min=-m.ecg_clip_value,
            max=m.ecg_clip_value,
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_dae_amp):
            denoised_norm, _ = m.pretrained_dae.forward_with_latent(ecg_norm)
        denoised_mv = (denoised_norm.float() * stds + means).squeeze(0).cpu().numpy()
        outs.append(denoised_mv)

    if len(outs) == 0:
        return np.asarray(ecg_filt, dtype=np.float32)
    return np.mean(np.stack(outs, axis=0), axis=0).astype(np.float32)


def _compute_median_beat_from_ecg(
    ecg_12: np.ndarray,
    rpeaks: np.ndarray,
    fs: float = 500.0,
):
    """依據既定 R-peak 索引在任意 12 導程波形（例如 QRS-Gated DAE v2）上建立對齊之 Median Beat (-220ms ~ +420ms)。"""
    if ecg_12 is None or rpeaks is None or len(rpeaks) == 0:
        return None, None
    ecg_arr = np.nan_to_num(np.asarray(ecg_12, dtype=np.float32), nan=0.0)
    L = ecg_arr.shape[1]
    pre = int(round(0.220 * fs))
    post = int(round(0.420 * fs))
    beats = [
        ecg_arr[:, int(rp) - pre : int(rp) + post]
        for rp in rpeaks
        if int(rp) - pre >= 0 and int(rp) + post <= L
    ]
    if len(beats) == 0:
        return None, None
    return (
        np.median(np.stack(beats, axis=0), axis=0).astype(np.float32),
        np.linspace(-220.0, 420.0, pre + post),
    )


@torch.no_grad()
def forward_from_filtered_ecg_with_xai(
    model,
    ecg_filt: torch.Tensor,
    x_demo_cont: torch.Tensor,
    x_clin_cat: torch.Tensor,
    x_clin_cont: torch.Tensor,
    force_pure_ecg: bool = False,
    amp_neutralize_lead_mask: torch.Tensor = None,
    return_attention: bool = False,
):
    """
    與主系統 DebiasedPrehospitalCrossAttnNetV43.forward_explain() 100% 數值對齊，
    並支援：
      1) Batch 批次遮蔽推論 (一次處理 18~58 組遮蔽波形)
      2) BatchNorm running_mean 電壓常模中和 (防止遮蔽導程 0 mV 造成平線假象)
      3) force_pure_ecg=True 時嚴格比照主系統設 h_clin = 0, gamma = 0, beta = 0
    """
    model.eval()
    means = ecg_filt.mean(dim=-1, keepdim=True)
    raw_stds = ecg_filt.std(dim=-1, keepdim=True)
    stds = torch.clamp(raw_stds, min=1e-2)

    p2p = ecg_filt.amax(dim=-1) - ecg_filt.amin(dim=-1)
    log_stds = torch.log(torch.clamp(raw_stds.squeeze(-1), min=1e-3, max=20.0))
    log_p2p = torch.log(torch.clamp(p2p, min=1e-3, max=40.0))
    ecg_amp_feats = torch.cat([log_stds, log_p2p], dim=-1)

    if amp_neutralize_lead_mask is not None and amp_neutralize_lead_mask.any():
        bn_mean = model.ecg_amp_proj[0].running_mean.to(ecg_amp_feats.device, dtype=ecg_amp_feats.dtype)
        mask_24 = torch.cat([amp_neutralize_lead_mask, amp_neutralize_lead_mask], dim=-1)
        ecg_amp_feats = torch.where(mask_24, bn_mean.unsqueeze(0).expand_as(ecg_amp_feats), ecg_amp_feats)

    ecg_norm = torch.clamp(
        (ecg_filt - means) / stds,
        min=-model.ecg_clip_value,
        max=model.ecg_clip_value,
    )

    use_dae_amp = ecg_filt.device.type in ("mps", "cuda")
    with torch.autocast(device_type=ecg_filt.device.type, dtype=torch.bfloat16, enabled=use_dae_amp):
        ecg_denoised, dae_bottleneck = model.pretrained_dae.forward_with_latent(ecg_norm)
    ecg_denoised = ecg_denoised.float()
    dae_bottleneck = dae_bottleneck.float()

    h_625 = model.ecg_encoder(ecg_denoised) + model.dae_latent_proj(dae_bottleneck)
    h_625 = model.ecg_multiscale(h_625)

    ecg_seq = model.token_downsample(h_625).transpose(1, 2)
    seq_len = ecg_seq.size(1)
    ecg_seq = ecg_seq + model.pos_embedding[:, :seq_len, :]
    ecg_seq = model.ecg_seq_norm(model.ecg_transformer(ecg_seq))

    pool_attn_w = F.softmax(model.robust_ecg_pool.attn_scorer(ecg_seq), dim=1)
    ecg_pooled_2d = model.robust_ecg_pool(ecg_seq)
    h_ecg_amp = model.ecg_amp_proj(ecg_amp_feats)
    h_ecg_global = model.ecg_global_proj(torch.cat([ecg_pooled_2d, h_ecg_amp], dim=-1))

    if force_pure_ecg:
        h_clin = torch.zeros_like(h_ecg_global)
        is_clin_active = False
    else:
        base_parts = []
        if model.num_clin_cat > 0:
            base_parts.extend([emb(x_clin_cat[:, i]) for i, emb in enumerate(model.clin_cat_embeddings)])

        x_num_list = []
        if model.num_clin_cont_raw > 0:
            x_num_list.append(x_clin_cont[:, : model.num_clin_cont_raw])
        if (not model.debias_age) and model.num_demo_cont > 0:
            x_num_list.append(x_demo_cont)
        x_num_raw = torch.cat(x_num_list, dim=-1) if len(x_num_list) > 0 else None
        if x_num_raw is not None:
            base_parts.append(x_num_raw)

        if model.num_clin_nan_flags > 0:
            base_parts.append(x_clin_cont[:, model.num_clin_cont_raw :])

        h_clin_base = model.clin_base_proj(torch.cat(base_parts, dim=-1))
        if model.plr_embed is not None and x_num_raw is not None:
            plr_feat = model.plr_embed(x_num_raw)
            h_clin_plr = model.plr_proj(plr_feat)
            h_clin = model.clin_out_norm(h_clin_base + model.plr_gate * h_clin_plr)
        else:
            h_clin = h_clin_base
        is_clin_active = bool(h_clin.abs().sum().item() > 1e-6)

    q_vec = h_clin if is_clin_active else h_ecg_global
    attn_out, cross_attn_w = model.cross_attn(
        query=q_vec.unsqueeze(1),
        key=ecg_seq,
        value=ecg_seq,
        need_weights=True,
        average_attn_weights=True,
    )
    h_ecg_pure = model.attn_norm(h_ecg_global + attn_out.squeeze(1))

    if is_clin_active:
        film_params = model.film_generator(h_clin)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        gamma = 0.35 * torch.tanh(gamma)
        beta = 0.35 * torch.tanh(beta)
    else:
        gamma = torch.zeros_like(h_ecg_pure)
        beta = torch.zeros_like(h_ecg_pure)
    h_ecg_modulated = (1.0 + gamma) * h_ecg_pure + beta

    h_fused = (
        h_ecg_pure
        + model.clin_skip_gate * h_clin
        + model.fusion_mlp(torch.cat([h_ecg_pure, h_ecg_modulated, h_clin], dim=-1))
    )

    logits = torch.cat(
        [model.head_acute(h_fused), model.head_icu(h_fused), model.head_mortality(h_fused)],
        dim=-1,
    )
    if return_attention:
        return logits, pool_attn_w.squeeze(-1), cross_attn_w.squeeze(1)
    return logits


@torch.no_grad()
def predict_ensemble_batch_cdss(
    models: list,
    loaded_folds: list,
    device: torch.device,
    ecg_filt_batch: np.ndarray,
    demo_cont_raw_np: np.ndarray,
    clin_cat_encoded_np: np.ndarray,
    clin_cont_model_np: np.ndarray,
    fold_scalers: dict,
    global_scaler: dict,
    active_temps: np.ndarray,
    active_biases: np.ndarray,
    clip_v: float = 5.0,
    apply_calibration: bool = True,
    enforce_monotonicity: bool = True,
    force_pure_ecg: bool = False,
    ensemble_prob_space: bool = True,
    amp_neutralize_mask_np: np.ndarray = None,
    return_attention: bool = False,
):
    B = ecg_filt_batch.shape[0]
    ecg_t = torch.from_numpy(ecg_filt_batch.astype(np.float32)).to(device)
    clin_cat_t = torch.from_numpy(clin_cat_encoded_np).unsqueeze(0).long().to(device).expand(B, -1)
    mask_t = (
        torch.from_numpy(amp_neutralize_mask_np.astype(bool)).to(device)
        if amp_neutralize_mask_np is not None
        else None
    )

    fold_logits_list, fold_probs_list = [], []
    pool_attns, cross_attns = [], []

    for m, f_num in zip(models, loaded_folds):
        sc = fold_scalers.get(f_num, global_scaler)
        d_scaled = _apply_single_scaler(
            demo_cont_raw_np, sc["demo_median"], sc["demo_mean"], sc["demo_std"],
            scale_first_k=demo_cont_raw_np.size, clip_v=clip_v,
        )
        c_scaled = _apply_single_scaler(
            clin_cont_model_np, sc["clin_median"], sc["clin_mean"], sc["clin_std"],
            scale_first_k=sc["clin_raw_k"], clip_v=clip_v,
        )
        d_t = torch.from_numpy(d_scaled).unsqueeze(0).float().to(device).expand(B, -1)
        c_t = torch.from_numpy(c_scaled).unsqueeze(0).float().to(device).expand(B, -1)

        if return_attention:
            lg, p_att, c_att = forward_from_filtered_ecg_with_xai(
                m, ecg_t, d_t, clin_cat_t, c_t,
                force_pure_ecg=force_pure_ecg,
                amp_neutralize_lead_mask=mask_t,
                return_attention=True,
            )
            pool_attns.append(p_att.cpu().numpy())
            cross_attns.append(c_att.cpu().numpy())
        else:
            lg = forward_from_filtered_ecg_with_xai(
                m, ecg_t, d_t, clin_cat_t, c_t,
                force_pure_ecg=force_pure_ecg,
                amp_neutralize_lead_mask=mask_t,
                return_attention=False,
            )

        lg_np = lg.cpu().numpy().astype(np.float32)
        fold_logits_list.append(lg_np)

        if apply_calibration:
            cal_lg = lg_np / active_temps.reshape(1, -1) + active_biases.reshape(1, -1)
            fp = _sigmoid_np(cal_lg).astype(np.float32)
        else:
            fp = _sigmoid_np(lg_np).astype(np.float32)
        if enforce_monotonicity:
            fp = _apply_clinical_monotonicity(fp)
        fold_probs_list.append(fp)

    fold_logits_arr = np.stack(fold_logits_list, axis=0)
    fold_probs_arr = np.stack(fold_probs_list, axis=0)

    if ensemble_prob_space:
        probs_ens = np.mean(fold_probs_arr, axis=0).astype(np.float32)
        if enforce_monotonicity:
            probs_ens = _apply_clinical_monotonicity(probs_ens)
    else:
        mean_lg = np.mean(fold_logits_arr, axis=0).astype(np.float32)
        if apply_calibration:
            mean_cal = mean_lg / active_temps.reshape(1, -1) + active_biases.reshape(1, -1)
            probs_ens = _sigmoid_np(mean_cal).astype(np.float32)
        else:
            probs_ens = _sigmoid_np(mean_lg).astype(np.float32)
        if enforce_monotonicity:
            probs_ens = _apply_clinical_monotonicity(probs_ens)

    mean_cal_logits = (
        np.mean(fold_logits_arr, axis=0) / active_temps.reshape(1, -1) + active_biases.reshape(1, -1)
        if apply_calibration
        else np.mean(fold_logits_arr, axis=0)
    ).astype(np.float32)

    if return_attention:
        return (
            probs_ens,
            mean_cal_logits,
            np.mean(np.stack(pool_attns, axis=0), axis=0),
            np.mean(np.stack(cross_attns, axis=0), axis=0),
        )
    return probs_ens, mean_cal_logits


def delineate_patient_ecg(ecg_filt: np.ndarray, fs: float = 500.0) -> dict:
    """
    依序嘗試 Lead II, V5, V2, I 偵測 R-peaks 並以 DWT 界定各心搏之 P, PR, QRS, ST, T 區間。
    同時補齊缺失端點之生理學安全備援，確保每拍皆有連續無重疊的五段波。
    """
    L = ecg_filt.shape[1]
    if not HAS_NEUROKIT:
        return {"ok": False, "reason": _tr("未安裝 neurokit2", "neurokit2 is not installed")}

    chosen_lead = None
    rpeaks = np.array([], dtype=int)
    waves = {}
    for lead_i in (1, 10, 7, 0):  # II, V5, V2, I
        sig = ecg_filt[lead_i].astype(np.float64)
        if not np.all(np.isfinite(sig)) or np.std(sig) < 1e-4:
            continue
        try:
            _, info = nk.ecg_peaks(sig, sampling_rate=int(fs), method="neurokit")
            rp = np.asarray(info["ECG_R_Peaks"], dtype=int)
            rp = rp[(rp > int(0.18 * fs)) & (rp < L - int(0.38 * fs))]
            if len(rp) >= 3:
                _, w = nk.ecg_delineate(sig, rp, sampling_rate=int(fs), method="dwt")
                chosen_lead = lead_i
                rpeaks = rp
                waves = w
                break
        except Exception:
            continue

    if chosen_lead is None or len(rpeaks) < 3:
        return {"ok": False, "reason": _tr("心搏 R 波偵測不足 (< 3 拍)", "Insufficient R-peaks detected (< 3 beats)")}

    def _clean(key, n):
        arr = waves.get(key, [])
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(min(n, len(arr))):
            if arr[i] is not None and np.isfinite(arr[i]):
                out[i] = float(arr[i])
        return out

    n_beats = len(rpeaks)
    p_on = _clean("ECG_P_Onsets", n_beats)
    p_off = _clean("ECG_P_Offsets", n_beats)
    r_on = _clean("ECG_R_Onsets", n_beats)
    r_off = _clean("ECG_R_Offsets", n_beats)
    t_on = _clean("ECG_T_Onsets", n_beats)
    t_pk = _clean("ECG_T_Peaks", n_beats)
    t_off = _clean("ECG_T_Offsets", n_beats)

    # 構建逐拍安全五波段區間 (samples)
    seg_intervals = {k: [] for k, _, _ in WAVE_SEGMENTS}
    rel_bounds_ms = {k: [] for k, _, _ in WAVE_SEGMENTS}

    ms = fs / 1000.0
    for i in range(n_beats):
        rp = int(rpeaks[i])
        prev_lim = int((rpeaks[i - 1] + rp) // 2) if i > 0 else 0
        next_lim = int((rp + rpeaks[i + 1]) // 2) if i < n_beats - 1 else (L - 1)

        # QRS 邊界
        ron = int(r_on[i]) if (np.isfinite(r_on[i]) and 10 <= rp - r_on[i] <= 120 * ms) else int(rp - 45 * ms)
        roff = int(r_off[i]) if (np.isfinite(r_off[i]) and 10 <= r_off[i] - rp <= 140 * ms) else int(rp + 55 * ms)
        ron = max(prev_lim + 2, min(ron, rp - 5))
        roff = max(rp + 5, min(roff, next_lim - 10))

        # P 波與 PR 段邊界
        poff = int(p_off[i]) if (np.isfinite(p_off[i]) and prev_lim < p_off[i] < ron - 4) else int(ron - 40 * ms)
        pon = int(p_on[i]) if (np.isfinite(p_on[i]) and prev_lim <= p_on[i] < poff - 10) else int(poff - 95 * ms)
        pon = max(prev_lim, min(pon, ron - int(45 * ms)))
        poff = max(pon + int(25 * ms), min(poff, ron - int(15 * ms)))

        # ST 段 (J 點至 J+80ms，或至 T_onset) 與 T 波
        st_end_default = int(roff + 80 * ms)
        ton = int(t_on[i]) if (np.isfinite(t_on[i]) and roff + int(35 * ms) <= t_on[i] <= roff + int(140 * ms)) else st_end_default
        st_e = min(ton, int(roff + 95 * ms), next_lim - int(50 * ms))
        st_e = max(roff + int(25 * ms), st_e)

        toff = int(t_off[i]) if (np.isfinite(t_off[i]) and st_e + int(40 * ms) <= t_off[i] <= min(next_lim, roff + int(360 * ms))) else min(next_lim, int(roff + 280 * ms))
        toff = max(st_e + int(40 * ms), min(toff, next_lim))

        beat_segs = {
            "P":   (pon, poff),
            "PR":  (poff, ron),
            "QRS": (ron, roff),
            "ST":  (roff, st_e),
            "T":   (st_e, toff),
        }
        for sk, (s_i, e_i) in beat_segs.items():
            if e_i - s_i >= 4:
                seg_intervals[sk].append((s_i, e_i))
                rel_bounds_ms[sk].append(((s_i - rp) * 1000.0 / fs, (e_i - rp) * 1000.0 / fs))

    # 計算中位數波段相對 R 波之毫秒起迄 (供 Median Beat 高亮底色使用)
    median_rel_ms = {}
    for sk, _, _ in WAVE_SEGMENTS:
        if len(rel_bounds_ms[sk]) > 0:
            arr = np.asarray(rel_bounds_ms[sk], dtype=np.float64)
            median_rel_ms[sk] = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
        else:
            median_rel_ms[sk] = None

    return {
        "ok": True,
        "anchor_lead": chosen_lead,
        "rpeaks": rpeaks,
        "p_on": p_on,
        "r_on": r_on,
        "r_off": r_off,
        "t_pk": t_pk,
        "t_off": t_off,
        "seg_intervals": seg_intervals,
        "median_rel_ms": median_rel_ms,
    }


def smooth_linear_bridge_occlude(
    ecg_filt: np.ndarray,
    intervals: list,
    lead_indices: list = None,
) -> np.ndarray:
    """
    平滑線性橋接遮蔽 (Linear Bridge Interpolation)：
    將指定導程與心搏波段 [s, e] 以端點線性插值平順接起，避免垂直切斷產生高頻階梯假影。
    """
    out = ecg_filt.copy()
    leads = list(range(12)) if lead_indices is None else list(lead_indices)
    L = out.shape[1]
    for s, e in intervals:
        s_c = max(0, min(int(s), L - 2))
        e_c = max(s_c + 1, min(int(e), L - 1))
        n_pts = e_c - s_c + 1
        alpha = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
        for ch in leads:
            v0 = out[ch, s_c]
            v1 = out[ch, e_c]
            out[ch, s_c : e_c + 1] = v0 + (v1 - v0) * alpha
    return out


def smooth_window_occlude(ecg_filt: np.ndarray, start_idx: int, end_idx: int, taper_samples: int = 15) -> np.ndarray:
    """用於 10 秒逐秒因果時間軸之餘弦平滑窗遮蔽，無邊界階梯假影。"""
    out = ecg_filt.copy()
    L = out.shape[1]
    s = max(0, int(start_idx))
    e = min(L, int(end_idx))
    w_len = e - s
    if w_len <= 4:
        return out
    mask = np.ones(w_len, dtype=np.float32)
    t = min(taper_samples, w_len // 4)
    if t > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, t, dtype=np.float32)))
        mask[:t] = ramp
        mask[-t:] = ramp[::-1]
    out[:, s:e] = out[:, s:e] * (1.0 - mask[None, :])
    return out


def measure_12lead_clinical_metrics(ecg_filt: np.ndarray, delin: dict, fs: float = 500.0) -> dict:
    """第三層：在病患真實 12 導程濾波後心電圖上萃取標準急診心臟學指標。"""
    metrics = {
        "HR_bpm": np.nan,
        "RR_SDNN_ms": np.nan,
        "PR_ms": np.nan,
        "QRS_ms": np.nan,
        "QT_ms": np.nan,
        "QTcF_ms": np.nan,
        "Sokolow_Lyon_mV": np.nan,
        "Limb_Max_P2P_mV": float(np.max(np.ptp(ecg_filt[:6], axis=-1))),
        "Precordial_Max_P2P_mV": float(np.max(np.ptp(ecg_filt[6:], axis=-1))),
        "Low_Voltage_Limb": False,
        "Low_Voltage_Precordial": False,
        "per_lead": {},
        "median_beat": None,
        "t_ms": None,
    }
    metrics["Low_Voltage_Limb"] = bool(metrics["Limb_Max_P2P_mV"] < 0.50)
    metrics["Low_Voltage_Precordial"] = bool(metrics["Precordial_Max_P2P_mV"] < 1.00)

    if not delin.get("ok", False):
        for ch in range(12):
            metrics["per_lead"][ch] = {
                "lead": LEAD_NAMES[ch],
                "wall": LEAD_TO_WALL[ch],
                "ST_mV": np.nan,
                "T_mV": np.nan,
                "R_mV": np.nan,
                "P2P_mV": float(np.ptp(ecg_filt[ch])),
            }
        return metrics

    rpeaks = delin["rpeaks"]
    p_on = delin["p_on"]
    r_on = delin["r_on"]
    r_off = delin["r_off"]
    t_pk = delin["t_pk"]
    t_off = delin["t_off"]
    n_beats = len(rpeaks)
    ms_per_s = 1000.0 / fs
    L = ecg_filt.shape[1]

    # 心率與間期
    rr_ms = np.diff(rpeaks) * ms_per_s
    valid_rr = rr_ms[(rr_ms >= 250.0) & (rr_ms <= 2200.0)]
    mean_rr = np.nan
    if len(valid_rr) >= 2:
        mean_rr = float(np.median(valid_rr))
        metrics["HR_bpm"] = float(60000.0 / mean_rr)
        metrics["RR_SDNN_ms"] = float(np.std(valid_rr, ddof=1))

    pr_v = (r_on - p_on) * ms_per_s
    pr_v = pr_v[np.isfinite(pr_v) & (pr_v >= 60.0) & (pr_v <= 400.0)]
    if len(pr_v) > 0:
        metrics["PR_ms"] = float(np.median(pr_v))

    qrs_v = (r_off - r_on) * ms_per_s
    qrs_v = qrs_v[np.isfinite(qrs_v) & (qrs_v >= 40.0) & (qrs_v <= 260.0)]
    if len(qrs_v) > 0:
        metrics["QRS_ms"] = float(np.median(qrs_v))

    qt_v = (t_off - r_on) * ms_per_s
    qt_v = qt_v[np.isfinite(qt_v) & (qt_v >= 200.0) & (qt_v <= 720.0)]
    if len(qt_v) > 0:
        qt_med = float(np.median(qt_v))
        metrics["QT_ms"] = qt_med
        if np.isfinite(mean_rr) and mean_rr > 0:
            metrics["QTcF_ms"] = float(qt_med / ((mean_rr / 1000.0) ** (1.0 / 3.0)))

    # 計算 12 導程 Median Beat (-220ms ~ +420ms)
    mb, t_ms = _compute_median_beat_from_ecg(ecg_filt, rpeaks, fs=fs)
    if mb is not None:
        metrics["median_beat"] = mb
        metrics["t_ms"] = t_ms

    # 逐導程量測 ST(J+60ms), T 振幅, R 振幅與 Sokolow-Lyon
    j60 = int(round(0.060 * fs))
    half_10 = int(round(0.010 * fs))
    sokolow_beats = []

    for ch in range(12):
        sig = ecg_filt[ch].astype(np.float64)
        st_l, t_l, r_l = [], [], []
        for i in range(n_beats):
            rp = int(rpeaks[i])
            ron = int(r_on[i]) if np.isfinite(r_on[i]) else (rp - int(0.045 * fs))
            roff = int(r_off[i]) if np.isfinite(r_off[i]) else (rp + int(0.055 * fs))
            iso_s = max(0, ron - int(0.050 * fs))
            iso_e = max(iso_s + 2, ron - int(0.010 * fs))
            if iso_e >= L:
                continue
            base = float(np.median(sig[iso_s:iso_e]))
            r_l.append(float(np.max(sig[max(0, rp - half_10) : min(L, rp + half_10 + 1)]) - base))
            st_idx = roff + j60
            if 5 <= st_idx < L - 5:
                st_l.append(float(np.median(sig[st_idx - 2 : st_idx + 3]) - base))
            if np.isfinite(t_pk[i]):
                tp = int(t_pk[i])
                if half_10 <= tp < L - half_10:
                    t_l.append(float(np.mean(sig[tp - half_10 : tp + half_10 + 1]) - base))
            else:
                # 備援：取 [roff+100ms, roff+260ms] 極值點
                ts, te = roff + int(0.100 * fs), min(L, roff + int(0.260 * fs))
                if te - ts > 10:
                    seg_t = sig[ts:te] - base
                    t_l.append(float(seg_t[int(np.argmax(np.abs(seg_t)))]))

        metrics["per_lead"][ch] = {
            "lead": LEAD_NAMES[ch],
            "wall": LEAD_TO_WALL[ch],
            "ST_mV": float(np.median(st_l)) if len(st_l) > 0 else np.nan,
            "T_mV": float(np.median(t_l)) if len(t_l) > 0 else np.nan,
            "R_mV": float(np.median(r_l)) if len(r_l) > 0 else np.nan,
            "P2P_mV": float(np.ptp(sig)),
        }

    # Sokolow-Lyon (|S_V1| + max(R_V5, R_V6))
    for i in range(n_beats):
        rp = int(rpeaks[i])
        ron = max(0, int(r_on[i]) if np.isfinite(r_on[i]) else (rp - int(0.045 * fs)))
        roff = min(L - 1, int(r_off[i]) if np.isfinite(r_off[i]) else (rp + int(0.055 * fs)))
        iso_s, iso_e = max(0, ron - int(0.050 * fs)), max(2, ron - int(0.010 * fs))
        if roff <= ron + 2 or iso_e >= L:
            continue
        b_v1 = float(np.median(ecg_filt[6, iso_s:iso_e]))
        b_v5 = float(np.median(ecg_filt[10, iso_s:iso_e]))
        b_v6 = float(np.median(ecg_filt[11, iso_s:iso_e]))
        s_v1 = abs(min(0.0, float(np.min(ecg_filt[6, ron:roff]) - b_v1)))
        r_v5 = max(0.0, float(np.max(ecg_filt[10, ron:roff]) - b_v5))
        r_v6 = max(0.0, float(np.max(ecg_filt[11, ron:roff]) - b_v6))
        sokolow_beats.append(s_v1 + max(r_v5, r_v6))
    if len(sokolow_beats) > 0:
        metrics["Sokolow_Lyon_mV"] = float(np.median(sokolow_beats))

    return metrics


def _add_ecg_paper_grid(fig: go.Figure, row: int, col: int, x_min: float, x_max: float, y_min: float, y_max: float, x_is_ms: bool = True):
    """套用標準臨床心電圖紙刻度：40 ms / 0.1 mV 細格，200 ms / 0.5 mV 粗格。"""
    dtick_x_major = 200.0 if x_is_ms else 0.20
    dtick_x_minor = 40.0 if x_is_ms else 0.04
    fig.update_xaxes(
        range=[x_min, x_max],
        dtick=dtick_x_major,
        showgrid=True,
        gridcolor=MORANDI["ecg_major"],
        gridwidth=1.0,
        minor=dict(dtick=dtick_x_minor, showgrid=True, gridcolor=MORANDI["ecg_minor"], gridwidth=0.6),
        zeroline=False,
        row=row, col=col,
    )
    fig.update_yaxes(
        range=[y_min, y_max],
        dtick=0.5,
        showgrid=True,
        gridcolor=MORANDI["ecg_major"],
        gridwidth=1.0,
        minor=dict(dtick=0.1, showgrid=True, gridcolor=MORANDI["ecg_minor"], gridwidth=0.6),
        zeroline=True,
        zerolinecolor="rgba(140, 60, 60, 0.35)",
        zerolinewidth=0.8,
        row=row, col=col,
    )


def _get_cached_12lead_metrics(sample_idx: int, ecg_filt: np.ndarray) -> dict:
    """快取單筆病患之 12 導程基本間期量測 (HR/PR/QRS/QTcF)，切換增益或節律導程時免重複界定。"""
    h = hashlib.sha1()
    h.update(f"{sample_idx}".encode("utf-8"))
    h.update(np.nan_to_num(ecg_filt[:, ::25].astype(np.float32), nan=0.0).tobytes())
    fp = h.hexdigest()[:14]

    cache_key = "cdss_ecg12_metrics_cache"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = {}
    if fp not in st.session_state[cache_key]:
        delin = delineate_patient_ecg(ecg_filt, fs=FS)
        cm = measure_12lead_clinical_metrics(ecg_filt, delin, fs=FS)
        if len(st.session_state[cache_key]) >= 10:
            oldest = next(iter(st.session_state[cache_key]))
            del st.session_state[cache_key][oldest]
        st.session_state[cache_key][fp] = cm
    return st.session_state[cache_key][fp]


def build_standard_12lead_ecg_chart(
    ecg_12: np.ndarray,
    fs: float = 500.0,
    gain_mm_per_mv: float = 10.0,
    rhythm_lead_idx: int = 1,
    clin_metrics: dict = None,
    source_tag: str = "Filtered",
    lang: str = None,
) -> go.Figure:
    """
    繪製符合急診／心臟科醫師閱讀習慣之標準臨床 12 導程心電圖 (3×4 + 10s 節律條)：
      - 排版：Col 1 (0–2.5s): I, II, III | Col 2 (2.5–5.0s): aVR, aVL, aVF |
              Col 3 (5.0–7.5s): V1, V2, V3 | Col 4 (7.5–10.0s): V4, V5, V6
              Row 4 (0–10.0s): 連續 10 秒節律條 (預設 Lead II)
      - 座標：統一以公釐 (mm) 繪製並鎖定 1:1 比例 (25 mm/s；1 mm 細格 = 0.04s / 0.1mV，5 mm 粗格 = 0.20s / 0.5mV)
      - 內建每列左側 1.0 mV × 0.20 s 標準定標方波與 2.5s 導程切換刻度
    """
    is_zh = (_resolve_lang(lang) == "zh")
    ecg_arr = np.nan_to_num(np.asarray(ecg_12, dtype=np.float32), nan=0.0)
    n_samples = ecg_arr.shape[1]
    speed_mm_per_s = 25.0
    x_offset_mm = 10.0  # 左側留 10 mm 放置 1 mV 定標方波

    # 4 條等電位基線全數對齊 5 mm 粗格線 (間距 35 mm = 3.5 mV)
    row_y_bases = [125.0, 90.0, 55.0, 20.0]
    cal_h_mm = 1.0 * float(gain_mm_per_mv)

    fig = go.Figure()

    # 1) 每列左側標準 1.0 mV × 0.20 s (5 mm 寬) 定標方波
    cal_x, cal_y = [], []
    for yb in row_y_bases:
        cal_x.extend([2.0, 3.0, 3.0, 8.0, 8.0, 9.0, None])
        cal_y.extend([yb, yb, yb + cal_h_mm, yb + cal_h_mm, yb, yb, None])
    fig.add_trace(
        go.Scatter(
            x=cal_x, y=cal_y, mode="lines",
            line=dict(color=MORANDI["ecg_trace"], width=1.4),
            showlegend=False, hoverinfo="skip",
        )
    )

    # 2) 3×4 主導程波形 (每欄 2.5 秒同步時間窗，嚴格依 STANDARD_12_GRID_ORDER 對應 MIMIC-IV 4=aVF, 5=aVL)
    seg_samples = int(round(2.5 * fs))
    for r_i in range(3):
        yb = row_y_bases[r_i]
        for c_i in range(4):
            ch = STANDARD_12_GRID_ORDER[r_i][c_i]
            s_idx = min(c_i * seg_samples, max(0, n_samples - 2))
            e_idx = min((c_i + 1) * seg_samples, n_samples)
            if e_idx <= s_idx:
                continue

            sig = ecg_arr[ch, s_idx:e_idx]
            sig_centered = sig - float(np.median(sig))
            t_sec = np.arange(s_idx, e_idx, dtype=np.float32) / fs
            x_mm = x_offset_mm + t_sec * speed_mm_per_s
            y_mm = yb + sig_centered * float(gain_mm_per_mv)

            lead_nm = LEAD_NAMES[ch]
            hover_tpl = (
                f"<b>Lead {lead_nm}</b><br>時間: %{{customdata[0]:.2f}} s<br>"
                f"電壓: %{{customdata[1]:+.3f}} mV (%{{customdata[2]:+.2f}} mm)<extra></extra>"
                if is_zh else
                f"<b>Lead {lead_nm}</b><br>Time: %{{customdata[0]:.2f}} s<br>"
                f"Voltage: %{{customdata[1]:+.3f}} mV (%{{customdata[2]:+.2f}} mm)<extra></extra>"
            )
            fig.add_trace(
                go.Scatter(
                    x=x_mm, y=y_mm, mode="lines",
                    line=dict(color="#111318", width=1.35),
                    showlegend=False,
                    customdata=np.stack([t_sec, sig_centered, sig_centered * 10.0], axis=-1),
                    hovertemplate=hover_tpl,
                )
            )

            # 導程名稱標籤
            col_x0 = x_offset_mm + c_i * 2.5 * speed_mm_per_s
            fig.add_annotation(
                x=col_x0 + 1.8, y=yb + 12.0,
                text=f"<b>{lead_nm}</b>",
                xanchor="left", yanchor="middle",
                showarrow=False,
                font=dict(size=12, color="#1A1D24"),
                bgcolor="rgba(255, 249, 248, 0.78)",
                borderpad=1.5,
            )

            # 欄間導程切換垂直短刻度 (2.5s / 5.0s / 7.5s)
            if c_i > 0:
                fig.add_trace(
                    go.Scatter(
                        x=[col_x0, col_x0], y=[yb - 4.5, yb + 4.5],
                        mode="lines",
                        line=dict(color="#5C636A", width=1.2),
                        showlegend=False, hoverinfo="skip",
                    )
                )

    # 3) 第 4 列：連續 10 秒節律條 (預設 Lead II)
    yb_rhy = row_y_bases[3]
    sig_rhy = ecg_arr[rhythm_lead_idx]
    sig_rhy_c = sig_rhy - float(np.median(sig_rhy))
    t_full = np.arange(n_samples, dtype=np.float32) / fs
    x_rhy_mm = x_offset_mm + t_full * speed_mm_per_s
    y_rhy_mm = yb_rhy + sig_rhy_c * float(gain_mm_per_mv)
    rhy_nm = LEAD_NAMES[rhythm_lead_idx]

    fig.add_trace(
        go.Scatter(
            x=x_rhy_mm, y=y_rhy_mm, mode="lines",
            line=dict(color="#111318", width=1.35),
            showlegend=False,
            customdata=np.stack([t_full, sig_rhy_c, sig_rhy_c * 10.0], axis=-1),
            hovertemplate=(
                f"<b>{rhy_nm} (10s 節律條)</b><br>時間: %{{customdata[0]:.2f}} s<br>"
                f"電壓: %{{customdata[1]:+.3f}} mV (%{{customdata[2]:+.2f}} mm)<extra></extra>"
                if is_zh else
                f"<b>{rhy_nm} (10s Rhythm)</b><br>Time: %{{customdata[0]:.2f}} s<br>"
                f"Voltage: %{{customdata[1]:+.3f}} mV (%{{customdata[2]:+.2f}} mm)<extra></extra>"
            ),
        )
    )
    fig.add_annotation(
        x=x_offset_mm + 1.8, y=yb_rhy + 12.0,
        text=f"<b>{rhy_nm}</b> ({'10s 節律條' if is_zh else '10s Rhythm'})",
        xanchor="left", yanchor="middle",
        showarrow=False,
        font=dict(size=12, color="#1A1D24"),
        bgcolor="rgba(255, 249, 248, 0.78)",
        borderpad=1.5,
    )

    # 底部秒數參考標記
    for sec_mark in (0.0, 2.5, 5.0, 7.5, 10.0):
        fig.add_annotation(
            x=x_offset_mm + sec_mark * speed_mm_per_s, y=2.0,
            text=f"{sec_mark:.1f}s",
            xanchor="center", yanchor="bottom",
            showarrow=False,
            font=dict(size=9.5, color="#7A4949"),
            bgcolor="rgba(255, 249, 248, 0.72)",
        )

    # 標頭實測間期摘要
    hdr_parts = []
    if clin_metrics is not None:
        if np.isfinite(clin_metrics.get("HR_bpm", np.nan)):
            hdr_parts.append(f"HR {clin_metrics['HR_bpm']:.0f} bpm")
        if np.isfinite(clin_metrics.get("PR_ms", np.nan)):
            hdr_parts.append(f"PR {clin_metrics['PR_ms']:.0f} ms")
        if np.isfinite(clin_metrics.get("QRS_ms", np.nan)):
            hdr_parts.append(f"QRS {clin_metrics['QRS_ms']:.0f} ms")
        if np.isfinite(clin_metrics.get("QT_ms", np.nan)) and np.isfinite(clin_metrics.get("QTcF_ms", np.nan)):
            hdr_parts.append(f"QT/QTcF {clin_metrics['QT_ms']:.0f}/{clin_metrics['QTcF_ms']:.0f} ms")
    meta_str = " ｜ ".join(hdr_parts) if hdr_parts else ("間期自動量測不足" if is_zh else "Intervals N/A")
    spec_str = f"25 mm/s  ·  {gain_mm_per_mv:.0f} mm/mV  ·  {source_tag}"
    title_txt = (
        f"標準 12 導程心電圖 (3×4＋{rhy_nm} 節律條)  —  {meta_str}  [{spec_str}]"
        if is_zh else
        f"Standard 12-Lead ECG (3×4 + {rhy_nm} Rhythm)  —  {meta_str}  [{spec_str}]"
    )

    fig.update_xaxes(
        range=[0.0, 265.0],
        tickmode="linear", tick0=0.0, dtick=5.0,
        showticklabels=False,
        showgrid=True, gridcolor="rgba(204, 76, 76, 0.50)", gridwidth=1.0,
        minor=dict(tick0=0.0, dtick=1.0, showgrid=True, gridcolor="rgba(229, 128, 128, 0.25)", gridwidth=0.6),
        zeroline=False,
    )
    fig.update_yaxes(
        range=[0.0, 150.0],
        tickmode="linear", tick0=0.0, dtick=5.0,
        showticklabels=False,
        showgrid=True, gridcolor="rgba(204, 76, 76, 0.50)", gridwidth=1.0,
        minor=dict(tick0=0.0, dtick=1.0, showgrid=True, gridcolor="rgba(229, 128, 128, 0.25)", gridwidth=0.6),
        zeroline=False,
        scaleanchor="x", scaleratio=1.0, constrain="domain",
    )
    fig.update_layout(
        height=680,
        margin=dict(l=12, r=12, t=46, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor=MORANDI["ecg_paper"],
        title=dict(text=title_txt, font=dict(size=13.2, color=MORANDI["ink"]), x=0.0),
        dragmode="zoom",
    )
    return fig


def _render_clinical_12lead_ecg_section(
    ecg_filt: np.ndarray,
    sample_idx: int,
    ecg_raw: np.ndarray = None,
    ecg_denoised: np.ndarray = None,
    cached_clin_metrics: dict = None,
    lang: str = None,
):
    """在 ECG 定位分頁最上方常駐顯示標準臨床 12 導程心電圖 (支援即時切換波形來源、增益與節律導程)。"""
    cur_l = _resolve_lang(lang)
    cm = cached_clin_metrics if cached_clin_metrics is not None else _get_cached_12lead_metrics(sample_idx, ecg_filt)

    st.markdown(_tr(
        "#### 🫀 標準 12 導程心電圖（臨床 3×4 排版＋10 秒節律條）",
        "#### 🫀 Standard 12-Lead ECG (Clinical 3×4 Format + 10s Rhythm Strip)",
        cur_l,
    ))

    src_options = ["FILT"]
    if ecg_denoised is not None:
        src_options.append("DAE")
    if ecg_raw is not None:
        src_options.append("RAW")
    src_labels = {
        "FILT": _tr("零相位濾波（標準診斷）", "Zero-Phase Filtered (Diagnostic)", cur_l),
        "DAE": _tr("QRS-Gated DAE v2（模型輸入）", "QRS-Gated DAE v2 (Model Input)", cur_l),
        "RAW": _tr("原始波形（未濾波）", "Raw Unfiltered", cur_l),
    }

    c_e1, c_e2, c_e3 = st.columns([1.6, 1.0, 1.0])
    with c_e1:
        ecg_src = st.selectbox(
            _tr("波形來源", "Waveform Source"),
            options=src_options,
            format_func=lambda k: src_labels[k],
            index=0,
            key="xai3_ecg12_source",
        )
    with c_e2:
        gain_mm = st.selectbox(
            _tr("振幅增益 (Gain)", "Amplitude Gain"),
            options=[10.0, 5.0, 20.0],
            format_func=lambda g: f"{g:.0f} mm/mV" + (_tr("（標準）", " (Std)", cur_l) if g == 10.0 else ""),
            index=0,
            key="xai3_ecg12_gain",
        )
    with c_e3:
        rhythm_lead = st.selectbox(
            _tr("底部 10 秒節律條導程", "Bottom 10s Rhythm Lead"),
            options=LEAD_NAMES,
            index=1,  # 預設 Lead II
            key="xai3_ecg12_rhythm_lead",
        )

    selected_ecg = ecg_filt
    if ecg_src == "DAE" and ecg_denoised is not None:
        selected_ecg = ecg_denoised
    elif ecg_src == "RAW" and ecg_raw is not None:
        selected_ecg = ecg_raw

    fig_12std = build_standard_12lead_ecg_chart(
        ecg_12=selected_ecg,
        fs=FS,
        gain_mm_per_mv=float(gain_mm),
        rhythm_lead_idx=LEAD_NAMES.index(rhythm_lead),
        clin_metrics=cm,
        source_tag=src_labels[ecg_src],
        lang=cur_l,
    )
    st.plotly_chart(fig_12std, width="stretch")
    st.divider()


def _resolve_median_beat_for_plot(xai: dict, ecg_denoised: np.ndarray = None):
    """優先取得 QRS-Gated DAE v2 對應之 12 導程 Median Beat，若不可得則退回濾波版 Median Beat。"""
    cm = xai["clin_metrics"]
    delin = xai["delin"]

    if ecg_denoised is not None and delin.get("ok", False):
        mb_dae, t_ms_dae = _compute_median_beat_from_ecg(ecg_denoised, delin["rpeaks"], fs=FS)
        if mb_dae is not None:
            return mb_dae, t_ms_dae, True

    if xai.get("median_beat_dae") is not None and cm.get("t_ms") is not None:
        return xai["median_beat_dae"], cm["t_ms"], True

    if xai.get("ecg_denoised") is not None and delin.get("ok", False):
        mb_dae, t_ms_dae = _compute_median_beat_from_ecg(xai["ecg_denoised"], delin["rpeaks"], fs=FS)
        if mb_dae is not None:
            xai["median_beat_dae"] = mb_dae
            return mb_dae, t_ms_dae, True

    return cm["median_beat"], cm["t_ms"], False


def build_redgrid_top4_median_beat_chart(
    xai: dict,
    selected_leads: list,
    ecg_denoised: np.ndarray = None,
    lang: str = None,
) -> go.Figure:
    """
    核心視覺圖：2×2 標準紅格心電圖 Median Beat（優先使用 QRS-Gated DAE v2 波形），
    依各該壁面之 2D `Wall × Wave Segment` 因果風險貢獻上色高亮 P/PR/QRS/ST/T 波段（支援中英切換）。
    """
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")
    cm = xai["clin_metrics"]
    mb, t_ms, use_dae = _resolve_median_beat_for_plot(xai, ecg_denoised=ecg_denoised)
    delin = xai["delin"]
    mat_ws = xai["mat_wall_seg_dp"]
    lead_df = xai["df_leads"].set_index("lead_idx")

    titles = []
    for ch in selected_leads:
        pm = cm["per_lead"][ch]
        dp_l = float(lead_df.loc[ch, "delta_p"])
        st_s = f"ST {pm['ST_mV']*10:+.2f}mm" if np.isfinite(pm["ST_mV"]) else "ST N/A"
        t_s = f"T {pm['T_mV']*10:+.2f}mm" if np.isfinite(pm["T_mV"]) else "T N/A"
        w_short = _get_wall_short(LEAD_TO_WALL_IDX[ch], lang=cur_l)
        if is_zh:
            titles.append(f"Lead {LEAD_NAMES[ch]} [{w_short}] ｜ 遮蔽ΔP={dp_l:+.3f} ｜ {st_s}, {t_s}")
        else:
            titles.append(f"Lead {LEAD_NAMES[ch]} [{w_short}] | Occl ΔP={dp_l:+.3f} | {st_s}, {t_s}")

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=titles,
        horizontal_spacing=0.08,
        vertical_spacing=0.18,
    )

    max_pos_ws = float(np.max(np.maximum(mat_ws, 0.0))) if mat_ws is not None else 0.0
    src_badge = " (QRS-Gated DAE v2)" if use_dae else ""

    for k, ch in enumerate(selected_leads):
        r_i, c_i = k // 2 + 1, k % 2 + 1
        y = np.nan_to_num(np.asarray(mb[ch], dtype=np.float32), nan=0.0)
        y_lo = math.floor((float(np.min(y)) - 0.25) * 2.0) / 2.0
        y_hi = math.ceil((float(np.max(y)) + 0.25) * 2.0) / 2.0
        y_lo = min(y_lo, -0.5)
        y_hi = max(y_hi, 0.5)

        _add_ecg_paper_grid(fig, r_i, c_i, -220.0, 420.0, y_lo, y_hi, x_is_ms=True)

        if delin["ok"] and mat_ws is not None:
            wi = LEAD_TO_WALL_IDX[ch]
            for si, (sk, _, _) in enumerate(WAVE_SEGMENTS):
                bounds = delin["median_rel_ms"].get(sk)
                if bounds is None:
                    continue
                x0, x1 = max(-220.0, bounds[0]), min(420.0, bounds[1])
                if x1 <= x0:
                    continue
                val_dp = float(mat_ws[wi, si])
                norm_a = 0.0
                if val_dp > 0 and max_pos_ws > 1e-6:
                    norm_a = min(1.0, val_dp / max_pos_ws)
                    alpha = 0.06 + 0.36 * norm_a
                    fill_c = f"rgba(200, 90, 63, {alpha:.2f})"
                elif val_dp < -1e-4 and max_pos_ws > 1e-6:
                    norm_a = min(1.0, abs(val_dp) / max_pos_ws)
                    fill_c = f"rgba(82, 121, 111, {0.06 + 0.22 * norm_a:.2f})"
                else:
                    fill_c = "rgba(180, 180, 180, 0.04)"

                fig.add_vrect(
                    x0=x0, x1=x1, fillcolor=fill_c, line_width=0, layer="below",
                    row=r_i, col=c_i,
                )
                lbl_txt = f"{sk}<br>{val_dp:+.3f}" if (val_dp > 0.005 or norm_a >= 0.45 if val_dp > 0 and max_pos_ws > 1e-6 else False) else sk
                lbl_col = MORANDI["pos"] if (val_dp > 0 and max_pos_ws > 1e-6 and val_dp / max_pos_ws >= 0.45) else MORANDI["muted"]
                fig.add_annotation(
                    x=0.5 * (x0 + x1), y=y_hi - 0.06 * (y_hi - y_lo),
                    text=f"<b>{lbl_txt}</b>",
                    showarrow=False,
                    font=dict(size=9.5, color=lbl_col),
                    row=r_i, col=c_i,
                )

        hover_tpl = (
            f"Lead {LEAD_NAMES[ch]}{src_badge}<br>時間: %{{x:.0f}} ms<br>電壓: %{{y:+.3f}} mV (%{{customdata:+.2f}} mm)<extra></extra>"
            if is_zh else
            f"Lead {LEAD_NAMES[ch]}{src_badge}<br>Time: %{{x:.0f}} ms<br>Voltage: %{{y:+.3f}} mV (%{{customdata:+.2f}} mm)<extra></extra>"
        )
        fig.add_trace(
            go.Scatter(
                x=t_ms, y=y, mode="lines",
                line=dict(color=MORANDI["ecg_trace"], width=2.2),
                showlegend=False,
                hovertemplate=hover_tpl,
                customdata=y * 10.0,
            ),
            row=r_i, col=c_i,
        )
        fig.update_yaxes(title_text="mV" if c_i == 1 else "", row=r_i, col=c_i)
        fig.update_xaxes(
            title_text=("相對 R 波時間 (ms)" if is_zh else "Time Relative to R-Peak (ms)") if r_i == 2 else "",
            row=r_i, col=c_i,
        )

    title_zh = (
        "標準紅格心電圖 Median Beat（QRS-Gated DAE v2）— 壁面 × 波段因果定位高亮（越紅＝抹平該波段後風險下降越多）"
        if use_dae else
        "標準紅格心電圖 Median Beat — 壁面 × 波段因果定位高亮（越紅＝抹平該波段後風險下降越多）"
    )
    title_en = (
        "Standard Red-Grid Median Beat (QRS-Gated DAE v2) — Wall × Wave Segment Causal Highlight (Redder = Larger Risk Drop Upon Smoothing)"
        if use_dae else
        "Standard Red-Grid Median Beat — Wall × Wave Segment Causal Highlight (Redder = Larger Risk Drop Upon Smoothing)"
    )

    fig.update_layout(
        height=560,
        margin=dict(l=46, r=20, t=64, b=46),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor=MORANDI["ecg_paper"],
        title=dict(
            text=title_zh if is_zh else title_en,
            font=dict(size=14, color=MORANDI["ink"]),
            x=0.0,
        ),
    )
    return fig


def build_10s_rhythm_attention_chart(
    xai: dict,
    ecg_denoised: np.ndarray = None,
    lang: str = None,
) -> go.Figure:
    """10 秒 Lead II 標準紅格節律條（QRS-Gated DAE v2）＋ 逐秒因果風險降幅 ＋ 原生 Transformer Attention（支援中英切換）。"""
    is_zh = (_resolve_lang(lang) == "zh")
    dae_arr = ecg_denoised if ecg_denoised is not None else xai.get("ecg_denoised", None)
    use_dae = dae_arr is not None

    ecg_ii = np.nan_to_num(
        np.asarray(dae_arr[1] if use_dae else xai["ecg_filt"][1], dtype=np.float32),
        nan=0.0,
    )
    t_s = np.arange(len(ecg_ii), dtype=np.float32) / FS
    sec_dp = xai["sec_causal_dp"]

    p_att = xai["pool_attn_1d"]
    c_att = xai["cross_attn_1d"]
    comb_att = 0.5 * (p_att / (p_att.max() + 1e-8) + c_att / (c_att.max() + 1e-8))
    t_tok = np.linspace(0.0, 10.0, len(comb_att))

    strip_title_zh = (
        "Lead II 10 秒節律條 — QRS-Gated DAE v2（紅底＝遮蔽該秒後風險顯著下降之高因果貢獻區間）"
        if use_dae else
        "Lead II 10 秒節律條（紅底＝遮蔽該秒後風險顯著下降之高因果貢獻區間）"
    )
    strip_title_en = (
        "Lead II 10-Second Rhythm Strip — QRS-Gated DAE v2 (Red Shading = High-Contribution Intervals Where Occlusion Drops Risk)"
        if use_dae else
        "Lead II 10-Second Rhythm Strip (Red Shading = High-Contribution Intervals Where Occlusion Drops Risk)"
    )

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.08,
        subplot_titles=[
            strip_title_zh if is_zh else strip_title_en,
            (
                "逐秒因果風險降幅 ΔP（柱狀）對照 模型原生 Attention 權重（折線）"
                if is_zh else
                "Per-Second Causal Risk Drop ΔP (Bars) vs. Native Model Attention (Line)"
            ),
        ],
    )

    y_lo = min(-0.5, math.floor((float(np.min(ecg_ii)) - 0.2) * 2.0) / 2.0)
    y_hi = max(0.5, math.ceil((float(np.max(ecg_ii)) + 0.2) * 2.0) / 2.0)
    _add_ecg_paper_grid(fig, 1, 1, 0.0, 10.0, y_lo, y_hi, x_is_ms=False)

    max_dp = float(np.max(np.maximum(sec_dp, 0.0)))
    for s in range(10):
        if sec_dp[s] > 0 and max_dp > 1e-6:
            frac = sec_dp[s] / max_dp
            if frac >= 0.35:
                fig.add_vrect(
                    x0=float(s), x1=float(s + 1),
                    fillcolor=f"rgba(200, 90, 63, {0.08 + 0.26 * frac:.2f})",
                    line_width=0, layer="below", row=1, col=1,
                )

    trace_name = (
        "Lead II (QRS-Gated DAE v2)"
        if use_dae else
        ("Lead II 真實波形" if is_zh else "Lead II Waveform")
    )
    fig.add_trace(
        go.Scatter(
            x=t_s, y=ecg_ii, mode="lines",
            line=dict(color=MORANDI["ecg_trace"], width=1.45),
            name=trace_name,
            hovertemplate=(
                "時間: %{x:.2f} s<br>電壓: %{y:+.3f} mV<extra></extra>"
                if is_zh else "Time: %{x:.2f} s<br>Voltage: %{y:+.3f} mV<extra></extra>"
            ),
        ),
        row=1, col=1,
    )

    sec_centers = np.arange(10) + 0.5
    bar_colors = [MORANDI["pos"] if v >= 0 else MORANDI["neg"] for v in sec_dp]
    fig.add_trace(
        go.Bar(
            x=sec_centers, y=sec_dp, width=0.72,
            marker_color=bar_colors, opacity=0.78,
            name="1 秒遮蔽因果 ΔP" if is_zh else "1s Occlusion Causal ΔP",
            hovertemplate=(
                "區間 %{x:.1f}s ±0.5s<br>遮蔽後風險降幅 ΔP = %{y:+.4f}<extra></extra>"
                if is_zh else "Window %{x:.1f}s ±0.5s<br>Risk Drop ΔP = %{y:+.4f}<extra></extra>"
            ),
        ),
        row=2, col=1,
    )
    att_scale = max(max_dp, 0.01)
    fig.add_trace(
        go.Scatter(
            x=t_tok, y=comb_att * att_scale, mode="lines",
            line=dict(color=MORANDI["amber"], width=2.0),
            name="模型原生 Attention (縮放疊加)" if is_zh else "Native Attention (Scaled)",
            hovertemplate=(
                "時間: %{x:.2f} s<br>正規化 Attention: %{customdata:.2f}<extra></extra>"
                if is_zh else "Time: %{x:.2f} s<br>Normalized Attention: %{customdata:.2f}<extra></extra>"
            ),
            customdata=comb_att,
        ),
        row=2, col=1,
    )

    fig.update_yaxes(title_text="mV", row=1, col=1)
    fig.update_yaxes(title_text="因果 ΔP" if is_zh else "Causal ΔP", gridcolor=MORANDI["grid"], griddash="dot", row=2, col=1)
    fig.update_xaxes(
        title_text=(
            "時間 (秒，標準 25 mm/s 格線：每粗格 = 0.20 s)"
            if is_zh else "Time (s; Standard 25 mm/s Paper: 0.20 s per Major Box)"
        ),
        row=2, col=1,
    )
    fig.update_layout(
        height=440,
        margin=dict(l=46, r=20, t=54, b=44),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor=MORANDI["ecg_paper"],
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0, font=dict(size=11)),
    )
    fig.update_layout(xaxis2=dict(showgrid=True, gridcolor=MORANDI["grid"]))
    return fig


def build_full_12lead_redgrid_chart(
    xai: dict,
    ecg_denoised: np.ndarray = None,
    lang: str = None,
) -> go.Figure:
    """標準臨床 4×3 12 導程 Median Beat 全覽圖（優先使用 QRS-Gated DAE v2 波形，附單導程因果 ΔP，支援中英切換）。"""
    is_zh = (_resolve_lang(lang) == "zh")
    cm = xai["clin_metrics"]
    mb, t_ms, use_dae = _resolve_median_beat_for_plot(xai, ecg_denoised=ecg_denoised)
    lead_df = xai["df_leads"].set_index("lead_idx")

    flat_leads = [ch for row in STANDARD_12_GRID_ORDER for ch in row]
    titles = []
    for ch in flat_leads:
        dp = float(lead_df.loc[ch, "delta_p"])
        st_v = cm["per_lead"][ch]["ST_mV"]
        st_s = f"ST {st_v*10:+.1f}mm" if np.isfinite(st_v) else ""
        titles.append(f"<b>{LEAD_NAMES[ch]}</b> (ΔP={dp:+.3f} {st_s})")

    fig = make_subplots(rows=3, cols=4, subplot_titles=titles, horizontal_spacing=0.05, vertical_spacing=0.14)
    max_dp = float(np.max(np.maximum(lead_df["delta_p"].values, 0.0)))
    src_badge = " [DAE v2]" if use_dae else ""

    for r_i in range(3):
        for c_i in range(4):
            ch = STANDARD_12_GRID_ORDER[r_i][c_i]
            y = np.nan_to_num(np.asarray(mb[ch], dtype=np.float32), nan=0.0)
            y_lo = min(-0.5, math.floor((float(np.min(y)) - 0.15) * 2.0) / 2.0)
            y_hi = max(0.5, math.ceil((float(np.max(y)) + 0.15) * 2.0) / 2.0)
            _add_ecg_paper_grid(fig, r_i + 1, c_i + 1, -220.0, 420.0, y_lo, y_hi, x_is_ms=True)

            dp = float(lead_df.loc[ch, "delta_p"])
            trace_col = MORANDI["pos"] if (dp > 0 and max_dp > 1e-6 and dp / max_dp >= 0.60) else MORANDI["ecg_trace"]
            fig.add_trace(
                go.Scatter(
                    x=t_ms, y=y, mode="lines",
                    line=dict(color=trace_col, width=1.9),
                    showlegend=False,
                    hovertemplate=f"{LEAD_NAMES[ch]}{src_badge}: %{{x:.0f}}ms, %{{y:+.3f}}mV<extra></extra>",
                ),
                row=r_i + 1, col=c_i + 1,
            )

    title_zh = (
        "全 12 導程標準 4×3 Median Beat 全覽（QRS-Gated DAE v2｜磚紅曲線＝該導程單獨遮蔽因果影響居前）"
        if use_dae else
        "全 12 導程標準 4×3 Median Beat 全覽（磚紅曲線＝該導程單獨遮蔽因果影響居前）"
    )
    title_en = (
        "Full 12-Lead Standard 4×3 Median Beat Overview (QRS-Gated DAE v2 | Terracotta = Top Single-Lead Causal Contributors)"
        if use_dae else
        "Full 12-Lead Standard 4×3 Median Beat Overview (Terracotta = Top Single-Lead Causal Contributors)"
    )

    fig.update_layout(
        height=640,
        margin=dict(l=36, r=16, t=54, b=32),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor=MORANDI["ecg_paper"],
        title=dict(
            text=title_zh if is_zh else title_en,
            font=dict(size=13.5, color=MORANDI["ink"]),
        ),
    )
    return fig


def build_layer1_wall_and_lead_charts(xai: dict, lang: str = None):
    """第一層：解剖壁面＋電壓分支歸因圖、與 12 單導程排序圖（支援中英切換）。"""
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")
    df_w = xai["df_walls"].copy()
    df_w["wall_disp"] = [_get_wall_label(i, lang=cur_l) for i in range(len(df_w))]
    amp = xai["amp_branch_impact"]
    amp_label = "物理電壓分支 (整體振幅)" if is_zh else "Physical Voltage Branch (Amplitude)"
    amp_row = pd.DataFrame([{
        "wall_disp": amp_label,
        "delta_p": amp["delta_p"],
        "rel_drop_pct": amp["rel_drop_pct"],
        "delta_logit": amp["delta_logit"],
    }])
    w_plot = pd.concat([df_w[["wall_disp", "delta_p", "rel_drop_pct", "delta_logit"]], amp_row], ignore_index=True)
    w_plot = w_plot.iloc[::-1].reset_index(drop=True)

    fig_wall = go.Figure()
    colors_w = [
        MORANDI["amber"] if nm == amp_label else (MORANDI["pos"] if v >= 0 else MORANDI["neg"])
        for nm, v in zip(w_plot["wall_disp"], w_plot["delta_p"])
    ]
    fig_wall.add_trace(
        go.Bar(
            y=w_plot["wall_disp"],
            x=w_plot["delta_p"],
            orientation="h",
            marker_color=colors_w,
            text=[f"{dp:+.4f} ({pct:+.1f}%)" for dp, pct in zip(w_plot["delta_p"], w_plot["rel_drop_pct"])],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>遮蔽後風險變化 ΔP = %{x:+.4f}<br>ΔLogit = %{customdata:+.3f}<extra></extra>"
                if is_zh else
                "<b>%{y}</b><br>Risk Drop ΔP = %{x:+.4f}<br>ΔLogit = %{customdata:+.3f}<extra></extra>"
            ),
            customdata=w_plot["delta_logit"],
        )
    )
    fig_wall.add_vline(x=0, line_color=MORANDI["ink"], line_width=1.1)
    fig_wall.update_layout(
        height=340, margin=dict(l=12, r=80, t=46, b=40),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        title=dict(
            text=(
                "解剖壁面遮蔽 & 電壓分支因果貢獻 (ΔP)"
                if is_zh else "Anatomical Wall Occlusion & Voltage Branch Impact (ΔP)"
            ),
            font=dict(size=13.5, color=MORANDI["ink"]),
        ),
        xaxis=dict(
            title=(
                "遮蔽後風險降幅 ΔP = P_orig - P_occluded（正值＝推升警報）"
                if is_zh else "Risk Drop ΔP = P_orig − P_occluded (Positive = Drives Risk Up)"
            ),
            gridcolor=MORANDI["grid"], griddash="dot",
        ),
    )

    df_l = xai["df_leads"].sort_values("delta_p", ascending=True).reset_index(drop=True)
    fig_lead = go.Figure()
    fig_lead.add_trace(
        go.Bar(
            y=[f"Lead {l} ({_get_wall_short(LEAD_TO_WALL_IDX[int(li)], lang=cur_l)})" for l, li in zip(df_l["lead"], df_l["lead_idx"])],
            x=df_l["delta_p"],
            orientation="h",
            marker_color=[MORANDI["pos"] if v >= 0 else MORANDI["neg"] for v in df_l["delta_p"]],
            text=[f"{v:+.4f}" for v in df_l["delta_p"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>單導程遮蔽 ΔP = %{x:+.4f}<br>ST = %{customdata[0]:+.2f} mm, T = %{customdata[1]:+.2f} mm<extra></extra>"
                if is_zh else
                "<b>%{y}</b><br>Single-Lead Occl ΔP = %{x:+.4f}<br>ST = %{customdata[0]:+.2f} mm, T = %{customdata[1]:+.2f} mm<extra></extra>"
            ),
            customdata=np.stack([df_l["ST_mm"].fillna(0), df_l["T_mm"].fillna(0)], axis=-1),
        )
    )
    fig_lead.add_vline(x=0, line_color=MORANDI["ink"], line_width=1.1)
    fig_lead.update_layout(
        height=420, margin=dict(l=12, r=60, t=46, b=40),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        title=dict(
            text="12 單導程因果重要度排序 (ΔP)" if is_zh else "12 Single-Lead Causal Importance Ranking (ΔP)",
            font=dict(size=13.5, color=MORANDI["ink"]),
        ),
        xaxis=dict(
            title="單導程遮蔽後風險降幅 ΔP" if is_zh else "Single-Lead Occlusion Risk Drop ΔP",
            gridcolor=MORANDI["grid"], griddash="dot",
        ),
    )
    return fig_wall, fig_lead


def build_2d_wall_segment_heatmap(xai: dict, lang: str = None) -> go.Figure:
    """2D 因果定位矩陣：4 解剖壁面 × 5 心搏波段 (ΔP)（支援中英切換）。"""
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")
    mat = xai["mat_wall_seg_dp"]
    x_labels = [
        f"{_get_seg_label(s[0], lang=cur_l)}<br>({s[0]})" if is_zh else f"{_get_seg_label(s[0], lang=cur_l)}"
        for s in WAVE_SEGMENTS
    ]
    y_labels = [_get_wall_label(i, lang=cur_l) for i in range(len(ANATOMICAL_WALLS))]
    zmax = max(float(np.max(np.abs(mat))), 0.005)

    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=x_labels,
            y=y_labels,
            colorscale=[[0.0, "#52796F"], [0.5, "#FAF8F5"], [1.0, "#C85A3F"]],
            zmin=-zmax,
            zmax=zmax,
            text=[[f"{v:+.4f}" for v in row] for row in mat],
            texttemplate="%{text}",
            textfont=dict(size=11.5, color=MORANDI["ink"]),
            colorbar=dict(title="ΔP"),
            hovertemplate=(
                "壁面：%{y}<br>波段：%{x}<br>平滑抹平後風險降幅 ΔP = %{z:+.4f}<extra></extra>"
                if is_zh else
                "Wall: %{y}<br>Segment: %{x}<br>Risk Drop ΔP After Smoothing = %{z:+.4f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=16, r=20, t=54, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        title=dict(
            text=(
                "2D 解剖壁面 × 心搏波段 因果定位熱力圖（鎖定特定壁面的特定波段）"
                if is_zh else
                "2D Wall × Wave Segment Causal Heatmap (Localizing Specific Segments per Wall)"
            ),
            font=dict(size=14, color=MORANDI["ink"]),
        ),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def build_layer2_seg_and_aopc_charts(xai: dict, lang: str = None):
    """第二層：全局 5 波段平滑遮蔽圖 ＋ AOPC 忠實度驗證曲線（支援中英切換）。"""
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")
    df_s = xai["df_segs"]
    fig_seg = go.Figure()
    if df_s is not None:
        fig_seg.add_trace(
            go.Bar(
                x=[
                    f"{_get_seg_label(r['seg_key'], lang=cur_l)}<br>({_get_seg_desc(r['seg_key'], lang=cur_l)})"
                    for _, r in df_s.iterrows()
                ],
                y=df_s["delta_p"],
                marker_color=[MORANDI["pos"] if v >= 0 else MORANDI["neg"] for v in df_s["delta_p"]],
                text=[f"{dp:+.4f}<br>({pct:+.1f}%)" for dp, pct in zip(df_s["delta_p"], df_s["rel_drop_pct"])],
                textposition="outside",
                hovertemplate=(
                    "<b>%{x}</b><br>全 12 導程平滑抹平 ΔP = %{y:+.4f}<br>ΔLogit = %{customdata:+.3f}<extra></extra>"
                    if is_zh else
                    "<b>%{x}</b><br>12-Lead Smooth Occlusion ΔP = %{y:+.4f}<br>ΔLogit = %{customdata:+.3f}<extra></extra>"
                ),
                customdata=df_s["delta_logit"],
            )
        )
        fig_seg.add_hline(y=0, line_color=MORANDI["ink"], line_width=1.0)
    fig_seg.update_layout(
        height=370, margin=dict(l=16, r=16, t=54, b=46),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        title=dict(
            text=(
                "全 12 導程波段平滑遮蔽歸因（線性橋接無階梯假影）"
                if is_zh else "Global 12-Lead Wave Segment Attribution (Artifact-Free Linear Bridge)"
            ),
            font=dict(size=13.5, color=MORANDI["ink"]),
        ),
        yaxis=dict(
            title="抹平後風險降幅 ΔP" if is_zh else "Risk Drop ΔP After Smoothing",
            gridcolor=MORANDI["grid"], griddash="dot",
        ),
    )

    k_axis = list(range(0, 13))
    fig_aopc = go.Figure()
    fig_aopc.add_trace(
        go.Scatter(
            x=k_axis, y=xai["guided_probs"], mode="lines+markers",
            name=(
                f"依本系統因果排序遮蔽 (AOPC={xai['aopc_guided']:+.4f})"
                if is_zh else f"Causal-Ranked Occlusion (AOPC={xai['aopc_guided']:+.4f})"
            ),
            line=dict(color=MORANDI["pos"], width=2.8),
            marker=dict(size=7),
        )
    )
    fig_aopc.add_trace(
        go.Scatter(
            x=k_axis, y=xai["rand_probs_mean"], mode="lines+markers",
            name=(
                f"隨機順序遮蔽基線 (AOPC={xai['aopc_random']:+.4f})"
                if is_zh else f"Random Order Baseline (AOPC={xai['aopc_random']:+.4f})"
            ),
            line=dict(color=MORANDI["muted"], width=2.0, dash="dash"),
            marker=dict(size=6, symbol="diamond"),
        )
    )
    fig_aopc.update_layout(
        height=370, margin=dict(l=16, r=16, t=54, b=46),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        title=dict(
            text=(
                "忠實度驗證曲線（AOPC：紅線掉得比灰線越快，定位越可信）"
                if is_zh else "Faithfulness Curve (AOPC: Steeper Red Drop = More Faithful Attribution)"
            ),
            font=dict(size=13.5, color=MORANDI["ink"]),
        ),
        xaxis=dict(
            title="累積遮蔽導程數 (k = 0 → 12 導程)" if is_zh else "Cumulative Occluded Leads (k = 0 → 12)",
            dtick=2, gridcolor=MORANDI["grid"], griddash="dot",
        ),
        yaxis=dict(
            title="剩餘校準風險 P" if is_zh else "Remaining Calibrated Risk P",
            gridcolor=MORANDI["grid"], griddash="dot",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=10.5)),
    )
    return fig_seg, fig_aopc


def build_smooth_occlusion_preview(xai: dict, seg_key: str, lead_idx: int, lang: str = None) -> go.Figure:
    """讓醫師親眼確認波段遮蔽採用線性平滑橋接，無人工切斷懸崖假影（支援中英切換）。"""
    is_zh = (_resolve_lang(lang) == "zh")
    rpeaks = xai["delin"]["rpeaks"]
    rp = int(rpeaks[len(rpeaks) // 2])
    s = max(0, rp - int(0.25 * FS))
    e = min(SEQ_LEN, rp + int(0.45 * FS))
    t_ms = (np.arange(s, e) - rp) * 1000.0 / FS

    y_orig = xai["ecg_filt"][lead_idx, s:e]
    y_occ = xai["seg_preview_ecgs"][seg_key][lead_idx, s:e]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t_ms, y=y_orig, mode="lines",
        name="原始真實波形" if is_zh else "Original Waveform",
        line=dict(color=MORANDI["ecg_trace"], width=2.2),
    ))
    fig.add_trace(go.Scatter(
        x=t_ms, y=y_occ, mode="lines",
        name=f"平滑橋接抹平 [{seg_key}] 後" if is_zh else f"After Linear-Bridge Occlusion [{seg_key}]",
        line=dict(color=MORANDI["pos"], width=2.0, dash="dash"),
    ))
    fig.update_layout(
        height=260, margin=dict(l=40, r=16, t=42, b=36),
        paper_bgcolor="#FFFFFF", plot_bgcolor=MORANDI["ecg_paper"],
        title=dict(
            text=(
                f"防假影檢核：Lead {LEAD_NAMES[lead_idx]} 平滑線性橋接遮蔽 [{seg_key}] 前後對照"
                if is_zh else
                f"Artifact Check: Lead {LEAD_NAMES[lead_idx]} Before vs. After Linear-Bridge Occlusion [{seg_key}]"
            ),
            font=dict(size=12.5, color=MORANDI["ink"]),
        ),
        xaxis=dict(title="相對 R 波時間 (ms)" if is_zh else "Time Relative to R-Peak (ms)", gridcolor=MORANDI["ecg_major"]),
        yaxis=dict(title="mV", gridcolor=MORANDI["ecg_major"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def run_three_layer_localization_from_cdss(
    models: list,
    loaded_folds: list,
    device: torch.device,
    ecg_filt: np.ndarray,
    demo_cont_raw_np: np.ndarray,
    clin_cat_encoded_np: np.ndarray,
    clin_cont_model_np: np.ndarray,
    fold_scalers: dict,
    global_scaler: dict,
    active_temps: np.ndarray,
    active_biases: np.ndarray,
    sample_idx: int,
    task_idx: int,
    clip_v: float = 5.0,
    apply_calibration: bool = True,
    enforce_monotonicity: bool = True,
    force_pure_ecg: bool = False,
    ensemble_prob_space: bool = True,
    neutralize_occ_amp: bool = True,
    ecg_denoised: np.ndarray = None,
) -> dict:
    t0 = time.time()
    ecg_filt = np.asarray(ecg_filt, dtype=np.float32)
    delin = delineate_patient_ecg(ecg_filt, fs=FS)
    clin_metrics = measure_12lead_clinical_metrics(ecg_filt, delin, fs=FS)

    dae_arr = (
        np.asarray(ecg_denoised, dtype=np.float32)
        if ecg_denoised is not None
        else (_compute_dae_denoised_mv(models, device, ecg_filt) if len(models) > 0 else None)
    )
    median_beat_dae = None
    if dae_arr is not None and delin.get("ok", False):
        median_beat_dae, _ = _compute_median_beat_from_ecg(dae_arr, delin["rpeaks"], fs=FS)

    common_kw = dict(
        models=models,
        loaded_folds=loaded_folds,
        device=device,
        demo_cont_raw_np=demo_cont_raw_np,
        clin_cat_encoded_np=clin_cat_encoded_np,
        clin_cont_model_np=clin_cont_model_np,
        fold_scalers=fold_scalers,
        global_scaler=global_scaler,
        active_temps=active_temps,
        active_biases=active_biases,
        clip_v=clip_v,
        apply_calibration=apply_calibration,
        enforce_monotonicity=enforce_monotonicity,
        force_pure_ecg=force_pure_ecg,
        ensemble_prob_space=ensemble_prob_space,
    )

    # Batch 1: Baseline + 4 Walls + 12 Single Leads + Amplitude-Neutralized
    b1_ecgs = [ecg_filt]
    b1_masks = [np.zeros(12, dtype=bool)]
    for _, _, l_idxs in ANATOMICAL_WALLS:
        occ = ecg_filt.copy()
        occ[l_idxs, :] = 0.0
        m = np.zeros(12, dtype=bool)
        if neutralize_occ_amp:
            m[l_idxs] = True
        b1_ecgs.append(occ)
        b1_masks.append(m)

    for ch in range(12):
        occ = ecg_filt.copy()
        occ[ch, :] = 0.0
        m = np.zeros(12, dtype=bool)
        if neutralize_occ_amp:
            m[ch] = True
        b1_ecgs.append(occ)
        b1_masks.append(m)

    b1_ecgs.append(ecg_filt.copy())
    b1_masks.append(np.ones(12, dtype=bool))

    p1, lg1, pool_att_all, cross_att_all = predict_ensemble_batch_cdss(
        ecg_filt_batch=np.stack(b1_ecgs, axis=0),
        amp_neutralize_mask_np=np.stack(b1_masks, axis=0),
        return_attention=True,
        **common_kw,
    )

    p_base = float(p1[0, task_idx])
    lg_base = float(lg1[0, task_idx])
    pool_attn_1d = pool_att_all[0]
    cross_attn_1d = cross_att_all[0]

    wall_rows = []
    for i_w, (w_zh, w_en, l_idxs) in enumerate(ANATOMICAL_WALLS):
        p_occ = float(p1[1 + i_w, task_idx])
        lg_occ = float(lg1[1 + i_w, task_idx])
        dp = p_base - p_occ
        wall_rows.append({
            "wall_zh": w_zh,
            "wall_en": w_en,
            "leads": [LEAD_NAMES[c] for c in l_idxs],
            "lead_indices": l_idxs,
            "p_occ": p_occ,
            "delta_p": dp,
            "rel_drop_pct": 100.0 * dp / max(p_base, 1e-6),
            "delta_logit": lg_base - lg_occ,
        })
    df_walls = pd.DataFrame(wall_rows)

    lead_rows = []
    for ch in range(12):
        p_occ = float(p1[5 + ch, task_idx])
        lg_occ = float(lg1[5 + ch, task_idx])
        dp = p_base - p_occ
        pm = clin_metrics["per_lead"][ch]
        lead_rows.append({
            "lead_idx": ch,
            "lead": LEAD_NAMES[ch],
            "wall_zh": LEAD_TO_WALL[ch],
            "p_occ": p_occ,
            "delta_p": dp,
            "rel_drop_pct": 100.0 * dp / max(p_base, 1e-6),
            "delta_logit": lg_base - lg_occ,
            "ST_mm": pm["ST_mV"] * 10.0 if np.isfinite(pm["ST_mV"]) else np.nan,
            "T_mm": pm["T_mV"] * 10.0 if np.isfinite(pm["T_mV"]) else np.nan,
            "R_mm": pm["R_mV"] * 10.0 if np.isfinite(pm["R_mV"]) else np.nan,
            "P2P_mV": pm["P2P_mV"],
        })
    df_leads = pd.DataFrame(lead_rows)

    p_amp_neut = float(p1[17, task_idx])
    lg_amp_neut = float(lg1[17, task_idx])
    amp_branch_impact = {
        "p_neutral": p_amp_neut,
        "delta_p": p_base - p_amp_neut,
        "rel_drop_pct": 100.0 * (p_base - p_amp_neut) / max(p_base, 1e-6),
        "delta_logit": lg_base - lg_amp_neut,
    }

    # Batch 2: 5 Global Segments + 4x5 Wall x Segment Matrix
    df_segs = None
    mat_wall_seg_dp = None
    mat_wall_seg_dlg = None
    seg_preview_ecgs = {}

    if delin["ok"]:
        b2_ecgs = []
        for sk, szh, sdesc in WAVE_SEGMENTS:
            occ_s = smooth_linear_bridge_occlude(ecg_filt, delin["seg_intervals"][sk], lead_indices=None)
            b2_ecgs.append(occ_s)
            seg_preview_ecgs[sk] = occ_s
        for _, _, l_idxs in ANATOMICAL_WALLS:
            for sk, _, _ in WAVE_SEGMENTS:
                occ_ws = smooth_linear_bridge_occlude(ecg_filt, delin["seg_intervals"][sk], lead_indices=l_idxs)
                b2_ecgs.append(occ_ws)

        p2, lg2 = predict_ensemble_batch_cdss(
            ecg_filt_batch=np.stack(b2_ecgs, axis=0),
            amp_neutralize_mask_np=None,
            return_attention=False,
            **common_kw,
        )

        seg_rows = []
        for i_s, (sk, szh, sdesc) in enumerate(WAVE_SEGMENTS):
            p_occ = float(p2[i_s, task_idx])
            lg_occ = float(lg2[i_s, task_idx])
            dp = p_base - p_occ
            seg_rows.append({
                "seg_key": sk,
                "seg_zh": szh,
                "seg_desc": sdesc,
                "p_occ": p_occ,
                "delta_p": dp,
                "rel_drop_pct": 100.0 * dp / max(p_base, 1e-6),
                "delta_logit": lg_base - lg_occ,
            })
        df_segs = pd.DataFrame(seg_rows)

        mat_wall_seg_dp = np.zeros((len(ANATOMICAL_WALLS), len(WAVE_SEGMENTS)), dtype=np.float32)
        mat_wall_seg_dlg = np.zeros((len(ANATOMICAL_WALLS), len(WAVE_SEGMENTS)), dtype=np.float32)
        ptr = len(WAVE_SEGMENTS)
        for i_w in range(len(ANATOMICAL_WALLS)):
            for i_s in range(len(WAVE_SEGMENTS)):
                mat_wall_seg_dp[i_w, i_s] = p_base - float(p2[ptr, task_idx])
                mat_wall_seg_dlg[i_w, i_s] = lg_base - float(lg2[ptr, task_idx])
                ptr += 1

    # Batch 3: 10-Second Causal Timeline + AOPC Curve
    b3_ecgs = []
    b3_masks = []
    for sec in range(10):
        b3_ecgs.append(smooth_window_occlude(ecg_filt, sec * 500, (sec + 1) * 500, taper_samples=20))
        b3_masks.append(np.zeros(12, dtype=bool))

    lead_order_guided = df_leads.sort_values("delta_p", ascending=False)["lead_idx"].tolist()
    rng = np.random.default_rng(42 + int(sample_idx))
    n_rand = 3
    rand_orders = [rng.permutation(12).tolist() for _ in range(n_rand)]

    for k in range(1, 13):
        occ_leads = lead_order_guided[:k]
        occ = ecg_filt.copy()
        occ[occ_leads, :] = 0.0
        m = np.zeros(12, dtype=bool)
        if neutralize_occ_amp:
            m[occ_leads] = True
        b3_ecgs.append(occ)
        b3_masks.append(m)

    for r_ord in rand_orders:
        for k in range(1, 13):
            occ_leads = r_ord[:k]
            occ = ecg_filt.copy()
            occ[occ_leads, :] = 0.0
            m = np.zeros(12, dtype=bool)
            if neutralize_occ_amp:
                m[occ_leads] = True
            b3_ecgs.append(occ)
            b3_masks.append(m)

    p3, _ = predict_ensemble_batch_cdss(
        ecg_filt_batch=np.stack(b3_ecgs, axis=0),
        amp_neutralize_mask_np=np.stack(b3_masks, axis=0),
        return_attention=False,
        **common_kw,
    )

    sec_causal_dp = np.array([p_base - float(p3[s, task_idx]) for s in range(10)], dtype=np.float32)
    guided_probs = np.array([p_base] + [float(p3[10 + k, task_idx]) for k in range(12)], dtype=np.float32)

    rand_curves = []
    for r_i in range(n_rand):
        base_off = 10 + 12 + r_i * 12
        rand_curves.append([p_base] + [float(p3[base_off + k, task_idx]) for k in range(12)])
    rand_probs_mean = np.mean(np.asarray(rand_curves, dtype=np.float32), axis=0)

    return {
        "sample_idx": sample_idx,
        "task_idx": task_idx,
        "ecg_filt": ecg_filt,
        "ecg_denoised": dae_arr,
        "median_beat_dae": median_beat_dae,
        "p_base": p_base,
        "lg_base": lg_base,
        "delin": delin,
        "clin_metrics": clin_metrics,
        "df_walls": df_walls,
        "df_leads": df_leads,
        "amp_branch_impact": amp_branch_impact,
        "df_segs": df_segs,
        "mat_wall_seg_dp": mat_wall_seg_dp,
        "mat_wall_seg_dlg": mat_wall_seg_dlg,
        "seg_preview_ecgs": seg_preview_ecgs,
        "pool_attn_1d": pool_attn_1d,
        "cross_attn_1d": cross_attn_1d,
        "sec_causal_dp": sec_causal_dp,
        "guided_probs": guided_probs,
        "rand_probs_mean": rand_probs_mean,
        "aopc_guided": float(np.mean(p_base - guided_probs[1:])),
        "aopc_random": float(np.mean(p_base - rand_probs_mean[1:])),
        "lead_order_guided": lead_order_guided,
        "elapsed_sec": time.time() - t0,
    }


def _generate_bedside_summary(xai: dict, y_th: float, r_th: float, lang: str = None) -> dict:
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")
    p_base = xai["p_base"]
    if p_base >= r_th:
        zone_lbl, zone_color = ("紅線高危警示" if is_zh else "Red High-Risk Alert"), MORANDI["pos"]
    elif p_base >= y_th:
        zone_lbl, zone_color = ("黃線警戒觀察" if is_zh else "Yellow Caution Zone"), MORANDI["amber"]
    else:
        zone_lbl, zone_color = ("綠線低風險區" if is_zh else "Green Low-Risk Zone"), MORANDI["neg"]

    df_w = xai["df_walls"].copy()
    df_w["wall_idx"] = list(range(len(df_w)))
    df_w = df_w.sort_values("delta_p", ascending=False).reset_index(drop=True)
    top_w, sec_w = df_w.iloc[0], df_w.iloc[1]
    top_w_lbl = _get_wall_label(int(top_w["wall_idx"]), lang=cur_l)
    sec_w_lbl = _get_wall_label(int(sec_w["wall_idx"]), lang=cur_l)

    wall_parts = []
    if top_w["delta_p"] > 0:
        wall_parts.append(
            f"**{top_w_lbl}**（遮蔽後風險下降 {top_w['rel_drop_pct']:.1f}%，ΔP={top_w['delta_p']:+.3f}）"
            if is_zh else
            f"**{top_w_lbl}** (risk drops {top_w['rel_drop_pct']:.1f}% when occluded, ΔP={top_w['delta_p']:+.3f})"
        )
    if sec_w["delta_p"] > 0 and sec_w["rel_drop_pct"] >= 10.0:
        wall_parts.append(
            f"**{sec_w_lbl}**（下降 {sec_w['rel_drop_pct']:.1f}%）"
            if is_zh else f"**{sec_w_lbl}** (−{sec_w['rel_drop_pct']:.1f}%)"
        )
    sep_list = "、" if is_zh else "; "
    wall_text = (
        sep_list.join(wall_parts)
        if wall_parts
        else (
            "單一壁面遮蔽未造成顯著風險下降（訊號分散或由生命徵象主導）"
            if is_zh else "No single anatomical wall dominates risk drop (diffuse ECG changes or driven by vital signs)"
        )
    )

    seg_text = "因 R 波界定點不足，無法切分波段" if is_zh else "Wave delineation unavailable (insufficient R-peaks)"
    hotspot_text = ""
    if xai["df_segs"] is not None:
        df_s = xai["df_segs"].sort_values("delta_p", ascending=False).reset_index(drop=True)
        top_s, sec_s = df_s.iloc[0], df_s.iloc[1]
        top_s_lbl = _get_seg_label(top_s["seg_key"], lang=cur_l)
        sec_s_lbl = _get_seg_label(sec_s["seg_key"], lang=cur_l)
        s_parts = []
        if top_s["delta_p"] > 0:
            s_parts.append(
                f"**{top_s_lbl}**（抹平後風險下降 {top_s['rel_drop_pct']:.1f}%，ΔP={top_s['delta_p']:+.3f}）"
                if is_zh else
                f"**{top_s_lbl}** (risk drops {top_s['rel_drop_pct']:.1f}% when smoothed, ΔP={top_s['delta_p']:+.3f})"
            )
        if sec_s["delta_p"] > 0 and sec_s["rel_drop_pct"] >= 8.0:
            s_parts.append(
                f"**{sec_s_lbl}**（下降 {sec_s['rel_drop_pct']:.1f}%）"
                if is_zh else f"**{sec_s_lbl}** (−{sec_s['rel_drop_pct']:.1f}%)"
            )
        seg_text = (
            sep_list.join(s_parts)
            if s_parts
            else ("各單一波段抹平影響皆微幅（< 8%）" if is_zh else "Single-segment smoothing effects are all minor (< 8%)")
        )

        mat = xai["mat_wall_seg_dp"]
        wi, si = divmod(int(np.argmax(mat)), mat.shape[1])
        if mat[wi, si] > 0:
            w_h = _get_wall_label(wi, lang=cur_l)
            s_h = _get_seg_label(WAVE_SEGMENTS[si][0], lang=cur_l)
            hotspot_text = (
                f" 2D 因果最高熱點落於 **{w_h} 之 {s_h}**（單區抹平 ΔP={mat[wi, si]:+.3f}）。"
                if is_zh else
                f" Top 2D hotspot: **{w_h} — {s_h}** (single-region ΔP={mat[wi, si]:+.3f})."
            )

    amp_imp = xai["amp_branch_impact"]
    if amp_imp["delta_p"] > 0.005:
        amp_text = (
            f"真實電壓幅度分支正向推升風險（中和為常模均值後風險下降 {amp_imp['rel_drop_pct']:.1f}%，ΔP={amp_imp['delta_p']:+.3f}）。"
            if is_zh else
            f"Physical voltage amplitude branch drives risk upward (neutralizing to population mean drops risk by {amp_imp['rel_drop_pct']:.1f}%, ΔP={amp_imp['delta_p']:+.3f})."
        )
    elif amp_imp["delta_p"] < -0.005:
        amp_text = (
            f"真實電壓幅度分支偏向保護性（中和後風險微升 {-amp_imp['delta_p']:.3f}）。"
            if is_zh else
            f"Physical voltage amplitude branch is mildly protective (neutralizing increases risk by {-amp_imp['delta_p']:.3f})."
        )
    else:
        amp_text = (
            "真實電壓幅度分支對此個案影響中性（主要依賴波形形態）。"
            if is_zh else
            "Physical voltage amplitude branch is neutral for this case (driven primarily by waveform morphology)."
        )

    cm = xai["clin_metrics"]
    lead_meas = []
    for ch in top_w["lead_indices"]:
        pm = cm["per_lead"][ch]
        st_mm = pm["ST_mV"] * 10.0 if np.isfinite(pm["ST_mV"]) else np.nan
        t_mm = pm["T_mV"] * 10.0 if np.isfinite(pm["T_mV"]) else np.nan
        if np.isfinite(st_mm) and np.isfinite(t_mm):
            lead_meas.append(f"Lead {LEAD_NAMES[ch]}: ST {st_mm:+.2f} mm / T {t_mm:+.2f} mm")
    lead_meas_str = (
        ("；" if is_zh else "; ").join(lead_meas)
        if lead_meas
        else ("該壁面無法穩定界定 J+60ms ST/T 值" if is_zh else "Unable to reliably measure J+60ms ST/T on this wall")
    )

    global_flags = []
    if np.isfinite(cm["HR_bpm"]):
        if is_zh:
            tag = "（心搏過速）" if cm["HR_bpm"] >= 100 else ("（心搏過緩）" if cm["HR_bpm"] < 60 else "")
            global_flags.append(f"心率 {cm['HR_bpm']:.0f} bpm{tag}")
        else:
            tag = " (Tachycardia)" if cm["HR_bpm"] >= 100 else (" (Bradycardia)" if cm["HR_bpm"] < 60 else "")
            global_flags.append(f"HR {cm['HR_bpm']:.0f} bpm{tag}")
    if np.isfinite(cm["QRS_ms"]):
        tag = ("（寬 QRS）" if is_zh else " (Wide QRS)") if cm["QRS_ms"] >= 120 else ""
        global_flags.append(f"QRS {cm['QRS_ms']:.0f} ms{tag}")
    if np.isfinite(cm["QTcF_ms"]):
        tag = ("（QTcF 延長）" if is_zh else " (Prolonged QTcF)") if cm["QTcF_ms"] >= 460 else ""
        global_flags.append(f"QTcF {cm['QTcF_ms']:.0f} ms{tag}")
    if np.isfinite(cm["Sokolow_Lyon_mV"]):
        global_flags.append(f"Sokolow-Lyon {cm['Sokolow_Lyon_mV']:.2f} mV ({cm['Sokolow_Lyon_mV']*10:.1f} mm)")
    if cm["Low_Voltage_Limb"]:
        global_flags.append("符合肢體導程低電壓 (<0.5 mV)" if is_zh else "Limb-lead low voltage (<0.5 mV)")

    return {
        "zone_lbl": zone_lbl,
        "zone_color": zone_color,
        "wall_text": wall_text,
        "seg_text": seg_text,
        "hotspot_text": hotspot_text,
        "amp_text": amp_text,
        "top_wall_meas": lead_meas_str,
        "global_meas": (" ｜ " if is_zh else " | ").join(global_flags) if global_flags else ("無完整間期量測" if is_zh else "Incomplete interval measurements"),
    }


def _compute_state_fingerprint(
    sample_idx: int,
    task_idx: int,
    ecg_filt: np.ndarray,
    demo_cont: np.ndarray,
    clin_cat: np.ndarray,
    clin_cont: np.ndarray,
    active_temps: np.ndarray,
    active_biases: np.ndarray,
    force_pure_ecg: bool,
    neutralize_occ_amp: bool,
) -> str:
    h = hashlib.sha1()
    h.update(f"{sample_idx}|{task_idx}|{force_pure_ecg}|{neutralize_occ_amp}|5fold".encode("utf-8"))
    for arr in (ecg_filt[:, ::25], demo_cont, clin_cat, clin_cont, active_temps, active_biases):
        h.update(np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=-9999.0).tobytes())
    return h.hexdigest()[:16]


def _render_xai3_clinician_guide(lang: str = None):
    """渲染與 Tab 4 (TCAV) / Tab 5 (缺值壓力測試) 同風格之臨床醫師讀片解讀說明與參考文獻（支援中英切換）。"""
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")
    st.markdown(_tr("#### 🩺 給臨床醫師的 5 項讀片解讀說明", "#### 🩺 5 Reading Guide Takeaways for Clinicians", cur_l))
    xai_interp_rows = (
        [
            (
                "1. 為何紅底常標在 ST/T 段，而不是跳最高的那根 R 波？",
                "本系統採<strong>解剖壁面遮蔽</strong>與<strong>波段平滑抹平</strong>，直接計算「移除該區域後，模型風險真實下降多少 (<code>ΔP</code>)」，而非傳統 <code>Gradient × Input</code> 或 <code>DeepSHAP</code> 熱力圖。",
                "傳統梯度法會乘上電壓振幅，天生偏好高尖 R 波而忽略貼近基線的 ST/PR 段；因果遮蔽則對齊急診讀片習慣，能直接抓出真正推升風險的 ST 偏移、T 波倒置或傳導異常。",
                "Bender et al. (2023);<br>Wagner et al. (2024)",
            ),
            (
                "2. 把導程遮成平線，模型不會誤以為心跳停止嗎？",
                "遮蔽任一導程或壁面時，系統同步將該導程於物理電壓分支 (<code>ecg_amp_proj</code>) 的 <code>log_std / log_p2p</code> 中和為訓練集常模均值（BatchNorm <code>running_mean</code>），並另外單獨拆出「物理電壓分支」歸因。",
                "避免 <code>0 mV</code> 落入極端離群值而被誤讀為心室停搏（Asystole）或極端低電壓；導程排序純粹反映解剖形態貢獻，低電壓／左心室肥大貢獻則於獨立柱狀一目了然。",
                "Wagner et al. (2024);<br>Kligfield et al. (2007)",
            ),
            (
                "3. 抹平 P / PR / QRS / ST / T 時，邊界會不會切出假訊號？",
                "波段遮蔽不採直接歸零，而是針對每拍界定端點以<strong>線性橋接插值（Linear Bridge）</strong>平順接起，避免垂直斷層觸發前端 <code>SmoothGateSkip</code> DAE 的高頻斜率閘門。",
                "可展開下方「防假影線性橋接遮蔽前後對照」目視確認波形過渡平滑，確保 ST 或 T 波的 <code>ΔP</code> 並非人工切斷假影所致。",
                "Bender et al. (2023);<br>Hempel et al. (2024)",
            ),
            (
                "4. 怎麼確認這張定位圖不是「看圖說故事」？",
                "系統即時繪製 <strong>AOPC 忠實度驗證曲線</strong>（依本系統排序逐一遮蔽 1→12 導程的紅線 vs. 隨機順序遮蔽的灰虛線）；若紅線掉得比灰線越快（<code>AOPC_guided &gt; AOPC_random</code>），代表定位越忠實。",
                "若某區域呈現<strong>鼠尾草綠（負 ΔP）</strong>，代表抹平該處反而使風險上升——亦即該處波形屬「保護性／令人安心」的正常表徵，並非程式異常。",
                "Samek et al. (2017);<br>Wagner et al. (2024)",
            ),
            (
                "5. 為何有時單一壁面降幅不大？該怎麼配合判讀？",
                "常見兩種情境：① 風險來自<strong>廣泛性變化</strong>（全導程頻脈、廣泛 ST 壓低、整體低電壓）或表格生命徵象主導（如嚴重低血壓／高休克指數）；② 關鍵異常屬<strong>陣發性心律不整</strong>（可對照 10 秒節律條的逐秒 ΔP 與原生 Attention）。",
                "若懷疑主要由生命徵象驅動，可開啟側邊欄「純心電圖推論模式」對照純波形定位；臨床決策仍須核對紅格圖上之真實實測 <strong>ST(mm)、T 振幅、QRS 與 QTcF</strong>。",
                "Hempel et al. (2024);<br>Bender et al. (2023)",
            ),
        ]
        if is_zh
        else [
            (
                "1. Why highlight ST/T segments instead of the tallest R-peak?",
                "This module uses <strong>anatomical wall occlusion</strong> and <strong>smooth wave-segment ablation</strong> to measure actual risk drop (<code>ΔP</code>) upon removal, rather than <code>Gradient × Input</code> or <code>DeepSHAP</code>.",
                "Gradient-based maps scale with amplitude and favor tall R-peaks while missing near-baseline ST/PR shifts; causal occlusion aligns with ED ECG reading to pinpoint ST deviations, T-wave inversions, and conduction changes.",
                "Bender et al. (2023);<br>Wagner et al. (2024)",
            ),
            (
                "2. Won't flattening a lead look like asystole to the model?",
                "When occluding any lead or wall, its physical amplitude features (<code>log_std / log_p2p</code> in <code>ecg_amp_proj</code>) are neutralized to the training population mean (BatchNorm <code>running_mean</code>), while the voltage branch is audited separately.",
                "Prevents <code>0 mV</code> from acting as an extreme out-of-distribution asystole / low-voltage outlier; lead rankings isolate pure morphology, while low-voltage / LVH impact appears on its own bar.",
                "Wagner et al. (2024);<br>Kligfield et al. (2007)",
            ),
            (
                "3. Could segment occlusion introduce artificial step edges?",
                "Instead of zeroing out segments, beat boundaries are connected via <strong>Linear Bridge interpolation</strong> so abrupt vertical cliffs never trigger the frontend <code>SmoothGateSkip</code> DAE high-frequency gate.",
                "Inspect the 'Linear-Bridge Occlusion Preview' expander below to visually verify smooth transitions and confirm that ST/T <code>ΔP</code> values reflect real morphology.",
                "Bender et al. (2023);<br>Hempel et al. (2024)",
            ),
            (
                "4. How do I verify this localization is faithful?",
                "The <strong>AOPC faithfulness curve</strong> compares cumulative 1→12 lead occlusion in causal order (red) vs. random order (dashed gray); steeper red drops (<code>AOPC_guided &gt; AOPC_random</code>) confirm faithful localization.",
                "<strong>Sage-green regions (negative ΔP)</strong> indicate that removing the waveform increases predicted risk—meaning that segment carries protective / reassuring normal features.",
                "Samek et al. (2017);<br>Wagner et al. (2024)",
            ),
            (
                "5. What if no single anatomical wall shows a large drop?",
                "Two common scenarios: ① Risk is driven by <strong>diffuse changes</strong> (global tachycardia, widespread ST depression, diffuse low voltage) or tabular vitals (severe hypotension / high Shock Index); ② Key findings are <strong>paroxysmal rhythm events</strong> (check the 10-second strip).",
                "Toggle 'Pure-ECG Mode' in the sidebar to isolate waveform-only attribution, and always cross-check measured <strong>ST (mm), T amplitude, QRS, and QTcF</strong> on the red-grid strip.",
                "Hempel et al. (2024);<br>Bender et al. (2023)",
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
        for idx_r, (q, ev, imp, ref) in enumerate(xai_interp_rows)
    )
    th_style = "padding:10px 12px; font-weight:700; color:#495057; text-align:left;"
    interp_html = (
        '<div style="width:100%; overflow-x:auto; border:1px solid rgba(49,51,63,0.16); border-radius:10px; margin:6px 0 14px 0;">'
        '<table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:0.90rem; line-height:1.55; white-space:normal;">'
        '<colgroup><col style="width:20%;"><col style="width:32%;"><col style="width:31%;"><col style="width:17%;"></colgroup>'
        '<thead><tr style="background-color:rgba(49,51,63,0.05);">'
        f'<th style="{th_style}">{_tr("臨床讀片最常問", "Common Reading Question", cur_l)}</th>'
        f'<th style="{th_style}">{_tr("本系統如何定位與量化", "How This Module Localizes & Quantifies", cur_l)}</th>'
        f'<th style="{th_style}">{_tr("給醫師的床邊判讀提醒", "Bedside Interpretation Tip", cur_l)}</th>'
        f'<th style="{th_style}">{_tr("文獻依據 (Reference)", "Reference", cur_l)}</th>'
        '</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        '</table></div>'
    )
    if hasattr(st, "html"):
        st.html(interp_html)
    else:
        st.markdown(interp_html, unsafe_allow_html=True)

    with st.expander(_tr(
        "📚 方法與參考文獻 (References — ECG 因果遮蔽、波段平滑橋接與 AOPC 忠實度)",
        "📚 Methods & References (Causal ECG Occlusion, Linear-Bridge Smoothing & AOPC Faithfulness)",
        cur_l,
    ), expanded=False):
        st.markdown(
            """
            * **12-Lead ECG Clinical Feature Validation**: Bender, T., Beinecke, J. M., Krefting, D., et al. (2023). Analysis of a Deep Learning Model for 12-Lead ECG Classification Reveals Learned Features Similar to Diagnostic Criteria. *IEEE Journal of Biomedical and Health Informatics*, 28(1), 184–195. DOI: `10.1109/JBHI.2023.3271858`
            * **ECG XAI Benchmarks, Gradient Bias & Causal Occlusion**: Wagner, P., Mehari, T., Haverkamp, W., & Strodthoff, N. (2024). Explaining deep learning for ECG analysis: Building blocks for auditing and knowledge discovery. *Computers in Biology and Medicine*, 176, 108525. DOI: `10.1016/j.compbiomed.2024.108525`
            * **Evidence-Based ECG Interpretability**: Hempel, P., Bender, T., & Spicher, N. (2024). Enhancing explainability in ECG analysis through evidence-based AI interpretability. *IEEE EMBC 2024*.
            * **AOPC Perturbation Faithfulness Metric**: Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the visualization of what a deep neural network has learned. *IEEE TNNLS*, 28(11), 2660–2673.
            * **12-Lead ECG Measurement & Lead Physics**: Kligfield, P., Gettes, L. S., Bailey, J. J., et al. (2007). Recommendations for the standardization and interpretation of the electrocardiogram: Part I. *Circulation*, 115(10), 1306–1324.
            """
        )


def _render_xai3_summary_cards_html(
    xai: dict,
    summary: dict,
    y_th: float,
    r_th: float,
    top_w_idx: int,
    top_w_row,
    top_s_lbl: str,
    top_s_pct: str,
    lang: str = None,
):
    """採用與 Tab 5 一致之無截斷 4 欄 HTML 摘要卡（支援中英切換）。"""
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")
    top_w_short = _get_wall_short(top_w_idx, lang=cur_l)
    top_w_sub = (
        f"遮蔽後風險降 {top_w_row['rel_drop_pct']:.1f}%<br>ΔP = {top_w_row['delta_p']:+.4f}"
        if is_zh else
        f"Risk drop: {top_w_row['rel_drop_pct']:.1f}%<br>ΔP = {top_w_row['delta_p']:+.4f}"
    )
    top_s_sub = (
        (f"{top_s_pct}<br>線性橋接平滑抹平" if is_zh else f"{top_s_pct}<br>Linear-bridge smoothing")
        if top_s_pct
        else ("此個案 R 波界定數不足" if is_zh else "Insufficient R-peaks")
    )
    aopc_diff = float(xai["aopc_guided"] - xai["aopc_random"])
    aopc_badge = (
        ("優於隨機排序" if is_zh else "Beats Random")
        if aopc_diff > 0
        else ("接近隨機基線" if is_zh else "Near Random")
    )

    c1_hdr = _tr("目標任務校準風險", "Target Calibrated Risk", cur_l)
    c1_sub = (
        f"黃線 {y_th*100:.2f}% ｜ 紅線 {r_th*100:.2f}%"
        if is_zh else f"Yellow {y_th*100:.2f}% | Red {r_th*100:.2f}%"
    )
    c2_hdr = _tr("第一層｜主導解剖壁面", "Layer 1 | Dominant Wall", cur_l)
    c3_hdr = _tr("第二層｜主導心搏波段", "Layer 2 | Dominant Segment", cur_l)
    c4_hdr = _tr("定位忠實度 (AOPC)", "Faithfulness (AOPC)", cur_l)
    c4_sub = (
        f"隨機基線 {xai['aopc_random']:+.4f}（{aopc_badge}）"
        if is_zh else f"Random {xai['aopc_random']:+.4f} ({aopc_badge})"
    )

    cards_html = (
        '<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:12px; margin:8px 0 14px 0;">'
        f'<div style="border:1px solid rgba(49,51,63,0.16); border-top:4px solid {summary["zone_color"]}; background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c1_hdr}</div>'
        f'<div style="font-size:1.38rem; font-weight:800; color:#1F2421; line-height:1.25;">{xai["p_base"]*100:.2f}% <span style="font-size:0.86rem; color:{summary["zone_color"]};">({summary["zone_lbl"]})</span></div>'
        f'<div style="font-size:0.80rem; color:#5C636A; margin-top:6px; line-height:1.45;">{c1_sub}</div>'
        '</div>'
        '<div style="border:1px solid rgba(49,51,63,0.16); background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c2_hdr}</div>'
        f'<div style="font-size:1.38rem; font-weight:800; color:#1F2421; line-height:1.25;">{top_w_short}</div>'
        f'<div style="font-size:0.80rem; color:#5C636A; margin-top:6px; line-height:1.45;">{top_w_sub}</div>'
        '</div>'
        '<div style="border:1px solid rgba(49,51,63,0.16); background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c3_hdr}</div>'
        f'<div style="font-size:1.38rem; font-weight:800; color:#1F2421; line-height:1.25;">{top_s_lbl}</div>'
        f'<div style="font-size:0.80rem; color:#5C636A; margin-top:6px; line-height:1.45;">{top_s_sub}</div>'
        '</div>'
        '<div style="border:1px solid rgba(49,51,63,0.16); background:#FAFAF8; padding:12px 14px; border-radius:10px;">'
        f'<div style="font-size:0.82rem; font-weight:700; color:#555B61; margin-bottom:4px;">{c4_hdr}</div>'
        f'<div style="font-size:1.38rem; font-weight:800; color:#1F2421; line-height:1.25;">{xai["aopc_guided"]:+.4f}</div>'
        f'<div style="font-size:0.80rem; color:#5C636A; margin-top:6px; line-height:1.45;">{c4_sub}</div>'
        '</div>'
        '</div>'
    )
    if hasattr(st, "html"):
        st.html(cards_html)
    else:
        st.markdown(cards_html, unsafe_allow_html=True)


def render_ecg_3layer_xai_tab(
    models: list,
    loaded_folds: list,
    device: torch.device,
    ecg_filt: np.ndarray,
    demo_cont_raw_np: np.ndarray,
    clin_cat_encoded_np: np.ndarray,
    clin_cont_model_np: np.ndarray,
    fold_scalers: dict,
    global_scaler: dict,
    active_temps: np.ndarray,
    active_biases: np.ndarray,
    th_low_arr: np.ndarray,
    th_high_arr: np.ndarray,
    y_true_np: np.ndarray,
    sample_idx: int,
    study_id="N/A",
    clip_v: float = 5.0,
    apply_calibration: bool = True,
    enforce_monotonicity: bool = True,
    force_pure_ecg: bool = False,
    ensemble_prob_space: bool = True,
    mode_desc: str = "完整多模態模式",
    default_task_idx: int = CARDIAC_ARREST_IDX,
    lang: str = None,
    ecg_raw: np.ndarray = None,
    ecg_denoised: np.ndarray = None,
):
    """
    主程式 ECG 12 導程閱片與三層因果定位獨立入口函式（完整中英雙語版）：
      - 最上方常駐顯示符合醫師閱讀習慣之標準臨床 12 導程心電圖 (3×4＋10 秒節律條)
      - 紅格 2×2 Median Beat、Lead II 10 秒節律條與全 12 導程 4×3 Median Beat 全面採用 QRS-Gated DAE v2 波形
      - 自動接受 lang="zh" | "en"（若未傳入則讀取 st.session_state["cdss_lang"]）
      - 按需點擊運算＋Session 指紋快取，切換語言時直接以目標語系重繪圖文、免重算模型
    """
    cur_l = _resolve_lang(lang)
    is_zh = (cur_l == "zh")

    st.subheader(_tr("🎯 ECG 12 導程閱片與三層因果定位", "🎯 12-Lead ECG Review & 3-Layer Causal Attribution", cur_l))
    st.caption(_tr(
        f"當前個案：**Test #{sample_idx}**（Study `{study_id}`）｜推論模式：**{mode_desc}**｜"
        "上方即時顯示標準臨床 12 導程心電圖，下方可按需執行解剖壁面遮蔽、平滑波段遮蔽與紅格實測綁定。",
        f"Current Case: **Test #{sample_idx}** (Study `{study_id}`) | Mode: **{mode_desc}** | "
        "Standard clinical 12-lead ECG is shown above; run on-demand anatomical wall occlusion and segment ablation below.",
        cur_l,
    ))

    _render_clinical_12lead_ecg_section(
        ecg_filt=ecg_filt,
        sample_idx=sample_idx,
        ecg_raw=ecg_raw,
        ecg_denoised=ecg_denoised,
        lang=cur_l,
    )

    if not HAS_NEUROKIT:
        st.error(_tr(
            "❌ 尚未安裝 `neurokit2`，請於終端機執行 `pip install neurokit2` 後重啟。",
            "❌ `neurokit2` is not installed. Please run `pip install neurokit2` and restart.",
            cur_l,
        ))
        return

    with st.container(border=True):
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2.1, 1.15, 1.45])
        with c_ctrl1:
            task_idx = int(
                st.selectbox(
                    _tr("定位目標任務", "Target Task"),
                    options=list(range(len(TASK_NAMES))),
                    format_func=lambda idx: _get_task_label(TASK_NAMES[idx], lang=cur_l),
                    index=int(default_task_idx),
                    key="xai3_task_idx_sel",
                )
            )
            chosen_task_lbl = _get_task_label(TASK_NAMES[task_idx], lang=cur_l)
        with c_ctrl2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            neutralize_occ_amp = st.toggle(
                _tr("常模電壓中和", "Neutralize Voltage"),
                value=True,
                help=_tr(
                    "遮蔽導程時以訓練集 BatchNorm running_mean 中和電壓特徵，避免 0 mV 平線假象。",
                    "Neutralizes occluded leads' physical voltage features using training BatchNorm running_mean to avoid 0 mV asystole artifacts.",
                    cur_l,
                ),
                key="xai3_amp_neut",
            )
        with c_ctrl3:
            st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
            run_clicked = st.button(
                _tr(f"🎯 執行 #{sample_idx} 因果定位", f"🎯 Run Attribution #{sample_idx}", cur_l),
                key="xai3_run_btn",
                width="stretch",
            )

    state_fp = _compute_state_fingerprint(
        sample_idx=sample_idx,
        task_idx=task_idx,
        ecg_filt=ecg_filt,
        demo_cont=demo_cont_raw_np,
        clin_cat=clin_cat_encoded_np,
        clin_cont=clin_cont_model_np,
        active_temps=active_temps,
        active_biases=active_biases,
        force_pure_ecg=force_pure_ecg,
        neutralize_occ_amp=neutralize_occ_amp,
    )

    cache_key = "cdss_xai3_cache"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = {}

    if run_clicked:
        with st.spinner(_tr(
            f"正在對 Test #{sample_idx}（{chosen_task_lbl}）執行 {len(models)}-Fold 三層因果定位與 12 導程實測...",
            f"Running {len(models)}-Fold 3-layer causal attribution & 12-lead measurements for Test #{sample_idx} ({chosen_task_lbl})...",
            cur_l,
        )):
            xai_res = run_three_layer_localization_from_cdss(
                models=models,
                loaded_folds=loaded_folds,
                device=device,
                ecg_filt=ecg_filt,
                demo_cont_raw_np=demo_cont_raw_np,
                clin_cat_encoded_np=clin_cat_encoded_np,
                clin_cont_model_np=clin_cont_model_np,
                fold_scalers=fold_scalers,
                global_scaler=global_scaler,
                active_temps=active_temps,
                active_biases=active_biases,
                sample_idx=sample_idx,
                task_idx=task_idx,
                clip_v=clip_v,
                apply_calibration=apply_calibration,
                enforce_monotonicity=enforce_monotonicity,
                force_pure_ecg=force_pure_ecg,
                ensemble_prob_space=ensemble_prob_space,
                neutralize_occ_amp=neutralize_occ_amp,
                ecg_denoised=ecg_denoised,
            )
            if len(st.session_state[cache_key]) >= 5:
                oldest_k = next(iter(st.session_state[cache_key]))
                del st.session_state[cache_key][oldest_k]
            st.session_state[cache_key][state_fp] = xai_res

    xai = st.session_state[cache_key].get(state_fp, None)
    if xai is None:
        st.info(_tr(
            "💡 **按需運算保護**：為維持 Tab 1 切換病患的極速反應，單筆三層因果定位（需批次評估 4 壁面 × 5 波段與 AOPC 曲線）採點擊觸發。"
            f"請確認上方目標任務後，點擊 **「🎯 執行 #{sample_idx} 因果定位」**（全 5-Fold 集成約 2–4 秒）。",
            "💡 **On-Demand Compute Guard**: To keep patient browsing instant in Tab 1, 3-layer causal attribution (4 walls × 5 segments + AOPC curve) runs on click. "
            f"Confirm the target task above and click **'🎯 Run Attribution #{sample_idx}'** (~2–4 s for 5-Fold ensemble).",
            cur_l,
        ))
        st.divider()
        _render_xai3_clinician_guide(lang=cur_l)
        return

    # 確保無論新算或舊快取皆具備 QRS-Gated DAE v2 波形（mV）供三張紅格圖使用
    active_dae_ecg = ecg_denoised if ecg_denoised is not None else xai.get("ecg_denoised", None)
    if active_dae_ecg is None and len(models) > 0:
        active_dae_ecg = _compute_dae_denoised_mv(models, device, ecg_filt)
    if active_dae_ecg is not None:
        xai["ecg_denoised"] = active_dae_ecg

    y_th = float(th_low_arr[task_idx])
    r_th = float(th_high_arr[task_idx])
    summary = _generate_bedside_summary(xai, y_th=y_th, r_th=r_th, lang=cur_l)
    y_true_val = float(y_true_np[task_idx]) if y_true_np is not None and task_idx < len(y_true_np) else np.nan
    y_true_str = (
        _tr("真實發生 (y=1)", "Event Occurred (y=1)", cur_l)
        if y_true_val == 1
        else (_tr("未發生 (y=0)", "No Event (y=0)", cur_l) if y_true_val == 0 else _tr("未標註", "Unlabeled", cur_l))
    )

    st.caption(_tr(
        f"已完成定位｜Test #{sample_idx}｜結局：**{y_true_str}**｜折數：`{loaded_folds}`｜耗時：{xai['elapsed_sec']:.2f} 秒",
        f"Completed | Test #{sample_idx} | Ground Truth: **{y_true_str}** | Folds: `{loaded_folds}` | Elapsed: {xai['elapsed_sec']:.2f} s",
        cur_l,
    ))

    df_w_ranked = xai["df_walls"].copy()
    df_w_ranked["wall_idx"] = list(range(len(df_w_ranked)))
    top_w_row = df_w_ranked.sort_values("delta_p", ascending=False).iloc[0]
    top_w_idx = int(top_w_row["wall_idx"])

    if xai["df_segs"] is not None:
        top_s_row = xai["df_segs"].sort_values("delta_p", ascending=False).iloc[0]
        top_s_lbl = _get_seg_label(top_s_row["seg_key"], lang=cur_l)
        top_s_pct = (
            f"抹平後風險降 {top_s_row['rel_drop_pct']:.1f}%"
            if is_zh else f"Risk drop: {top_s_row['rel_drop_pct']:.1f}%"
        )
    else:
        top_s_lbl = "N/A"
        top_s_pct = ""

    _render_xai3_summary_cards_html(
        xai=xai,
        summary=summary,
        y_th=y_th,
        r_th=r_th,
        top_w_idx=top_w_idx,
        top_w_row=top_w_row,
        top_s_lbl=top_s_lbl,
        top_s_pct=top_s_pct,
        lang=cur_l,
    )

    st.markdown(
        f"""
        <div style="
            background-color: #FFFFFF;
            border: 1px solid {MORANDI['border']};
            border-left: 5px solid {summary['zone_color']};
            border-radius: 10px;
            padding: 14px 18px;
            margin: 6px 0 14px 0;
            line-height: 1.65;
        ">
            <div style="font-size: 0.82rem; color: {MORANDI['muted']}; font-weight: 700; margin-bottom: 4px;">
                {_tr("床邊讀片整合摘要（Where ＋ What 實測綁定，100% 源自病患真實心電圖）", "Bedside Integrated Summary (Where + What Grounded 100% in Patient ECG Measurements)", cur_l)}
            </div>
            <div><b>{_tr("1. 解剖壁面鎖定：", "1. Anatomical Wall: ", cur_l)}</b>{summary['wall_text']}{"。" if is_zh else "."}</div>
            <div><b>{_tr("2. 波段形態鎖定：", "2. Wave Segment: ", cur_l)}</b>{summary['seg_text']}{"。" if is_zh else "."}{summary['hotspot_text']}</div>
            <div><b>{_tr("3. 電壓分支檢核：", "3. Voltage Branch: ", cur_l)}</b>{summary['amp_text']}</div>
            <div style="margin-top: 6px; padding-top: 6px; border-top: 1px dashed {MORANDI['border']};">
                <b>{_tr("4. 該鎖定壁面實測數值：", "4. Target Wall Measurements: ", cur_l)}</b>{summary['top_wall_meas']}<br>
                <b>{_tr("5. 全心電圖實測間期與電壓：", "5. Global ECG Intervals & Voltage: ", cur_l)}</b>{summary['global_meas']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(_tr(
        "#### 🩺 1. 標準紅格心電圖讀片（QRS-Gated DAE v2｜壁面 × 波段因果高亮 & 10 秒節律條）",
        "#### 🩺 1. Standard Red-Grid ECG Review (QRS-Gated DAE v2 | Wall × Segment Highlight & 10s Rhythm Strip)",
        cur_l,
    ))
    if xai["clin_metrics"]["median_beat"] is not None:
        default_top4 = xai["df_leads"].sort_values("delta_p", ascending=False)["lead_idx"].tolist()[:4]
        chosen_lead_names = st.multiselect(
            _tr(
                "選擇 2×2 紅格放大檢視之 4 個導程（預設自動鎖定因果影響最高之前 4 導程）",
                "Select 4 Leads for 2×2 Red-Grid Zoom (Defaults to Top 4 Causal Leads)",
                cur_l,
            ),
            options=LEAD_NAMES,
            default=[LEAD_NAMES[c] for c in default_top4],
            max_selections=4,
            key=f"xai3_top4_{sample_idx}_{task_idx}",
        )
        sel_idxs = [LEAD_NAMES.index(nm) for nm in chosen_lead_names]
        while len(sel_idxs) < 4:
            for cand in default_top4:
                if cand not in sel_idxs:
                    sel_idxs.append(cand)
                    if len(sel_idxs) == 4:
                        break
        st.plotly_chart(
            build_redgrid_top4_median_beat_chart(xai, sel_idxs, ecg_denoised=active_dae_ecg, lang=cur_l),
            width="stretch",
        )
    else:
        st.warning(_tr(
            "此個案 R 波界定數不足，略過 Median Beat，請直接檢視下方 10 秒節律條與解剖壁面遮蔽。",
            "Insufficient R-peaks for Median Beat; please review the 10-second rhythm strip and wall occlusion below.",
            cur_l,
        ))

    st.plotly_chart(
        build_10s_rhythm_attention_chart(xai, ecg_denoised=active_dae_ecg, lang=cur_l),
        width="stretch",
    )

    if xai["clin_metrics"]["median_beat"] is not None:
        with st.expander(_tr(
            "展開完整 12 導程標準 4×3 紅格全覽圖（QRS-Gated DAE v2）",
            "Expand Full 12-Lead Standard 4×3 Red-Grid Overview (QRS-Gated DAE v2)",
            cur_l,
        ), expanded=False):
            st.plotly_chart(
                build_full_12lead_redgrid_chart(xai, ecg_denoised=active_dae_ecg, lang=cur_l),
                width="stretch",
            )

    st.divider()

    st.markdown(_tr(
        "#### 🧭 2. 解剖壁面、單導程排序與 2D 壁面 × 波段因果熱力圖",
        "#### 🧭 2. Anatomical Wall, Single-Lead Ranking & 2D Wall × Segment Heatmap",
        cur_l,
    ))
    fig_wall, fig_lead = build_layer1_wall_and_lead_charts(xai, lang=cur_l)
    col_l, col_r = st.columns([1.05, 1.0])
    with col_l:
        st.plotly_chart(fig_wall, width="stretch")
        if xai["mat_wall_seg_dp"] is not None:
            st.plotly_chart(build_2d_wall_segment_heatmap(xai, lang=cur_l), width="stretch")
    with col_r:
        st.plotly_chart(fig_lead, width="stretch")

    st.divider()

    st.markdown(_tr(
        "#### 📐 3. 心搏波段平滑遮蔽與忠實度驗證（AOPC 曲線）",
        "#### 📐 3. Smooth Wave-Segment Ablation & Faithfulness Verification (AOPC Curve)",
        cur_l,
    ))
    fig_seg, fig_aopc = build_layer2_seg_and_aopc_charts(xai, lang=cur_l)
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        st.plotly_chart(fig_seg, width="stretch")
    with c_s2:
        st.plotly_chart(fig_aopc, width="stretch")

    if xai["delin"]["ok"] and len(xai["seg_preview_ecgs"]) > 0:
        with st.expander(_tr("檢視防假影線性橋接遮蔽前後波形對照", "Preview Artifact-Free Linear-Bridge Occlusion Waveform", cur_l), expanded=False):
            p_c1, p_c2 = st.columns(2)
            with p_c1:
                prev_seg = st.selectbox(_tr("選擇波段", "Select Segment", cur_l), [s[0] for s in WAVE_SEGMENTS], index=3, key="xai3_prev_seg")
            with p_c2:
                prev_lead = st.selectbox(_tr("選擇導程", "Select Lead", cur_l), LEAD_NAMES, index=10, key="xai3_prev_lead")
            st.plotly_chart(
                build_smooth_occlusion_preview(xai, prev_seg, LEAD_NAMES.index(prev_lead), lang=cur_l),
                width="stretch",
            )

    st.divider()

    _render_xai3_clinician_guide(lang=cur_l)

    c_lead = _tr("導程", "Lead", cur_l)
    c_wall = _tr("解剖壁面", "Anatomical Wall", cur_l)
    c_st = _tr("實測 ST J+60ms (mm)", "Measured ST J+60ms (mm)", cur_l)
    c_t = _tr("實測 T 振幅 (mm)", "Measured T Amp (mm)", cur_l)
    c_r = _tr("實測 R 振幅 (mm)", "Measured R Amp (mm)", cur_l)
    c_p2p = _tr("峰對峰電壓 (mV)", "Peak-to-Peak (mV)", cur_l)
    c_dp = _tr("單導程遮蔽 ΔP", "Lead Occlusion ΔP", cur_l)
    c_rel = _tr("相對風險降幅 (%)", "Relative Drop (%)", cur_l)
    c_dlg = _tr("單導程 ΔLogit", "Lead ΔLogit", cur_l)

    tbl_src = xai["df_leads"].copy()
    tbl_src["wall_disp"] = [_get_wall_label(LEAD_TO_WALL_IDX[int(li)], lang=cur_l) for li in tbl_src["lead_idx"]]
    tbl = tbl_src[["lead", "wall_disp", "ST_mm", "T_mm", "R_mm", "P2P_mV", "delta_p", "rel_drop_pct", "delta_logit"]].rename(
        columns={
            "lead": c_lead,
            "wall_disp": c_wall,
            "ST_mm": c_st,
            "T_mm": c_t,
            "R_mm": c_r,
            "P2P_mV": c_p2p,
            "delta_p": c_dp,
            "rel_drop_pct": c_rel,
            "delta_logit": c_dlg,
        }
    )
    with st.expander(_tr(
        "🔍 展開檢視：全 12 導程真實量測數值 × 單導程因果歸因對照表",
        "🔍 Expand: 12-Lead Measured ECG Metrics × Single-Lead Causal Attribution Table",
        cur_l,
    ), expanded=False):
        st.dataframe(
            tbl,
            width="stretch",
            hide_index=True,
            column_config={
                c_st: st.column_config.NumberColumn(format="%+.2f"),
                c_t: st.column_config.NumberColumn(format="%+.2f"),
                c_r: st.column_config.NumberColumn(format="%+.2f"),
                c_p2p: st.column_config.NumberColumn(format="%.2f"),
                c_dp: st.column_config.NumberColumn(format="%+.4f"),
                c_rel: st.column_config.NumberColumn(format="%+.1f%%"),
                c_dlg: st.column_config.NumberColumn(format="%+.3f"),
            },
        )
        st.download_button(
            label=_tr(
                f"⬇️ 下載 Test #{sample_idx} 12 導程因果定位與實測表 (CSV)",
                f"⬇️ Download Test #{sample_idx} 12-Lead Attribution & Measurements (CSV)",
                cur_l,
            ),
            data=tbl.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"ecg_3layer_xai_sample_{sample_idx}_task_{task_idx+1:02d}.csv",
            mime="text/csv",
            key="xai3_dl_csv",
        )