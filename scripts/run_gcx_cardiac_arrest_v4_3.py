# ==========================================
# 檔名: run_gcx_cardiac_arrest_v4_3_v2.py
# 功能: v4.3 多模態模型 Task 06 (deterioration_cardiac_arrest)
#       論文定稿版兩階段生成式反事實 ECG (GCX v2) ＋ 群體臨床特徵統計驗證
# 參考架構: Jang et al., Scientific Reports 2025 (15: 23608)
# v2 核心升級:
#   1. 非對稱分層隊列＋絕對校準機率目標:
#      - Positive CF 隊列: 低風險陰性對照 (y=0, p_orig<=0.015) → 推升至紅線區 (p_target=0.12，避開 ~0.21 天花板)
#      - Negative CF 隊列: 高風險真陽性個案 (y=1, p_orig>=Youden 黃線) → 壓低至安全區 (p_target=0.005)
#   2. 頻域與平滑正則收緊 (0.5–18 Hz 軟帶通 + 強化 TV/Manifold 正則) ＋ 逐樣本達標後早停凍結 (防 Adam 動量漂移)
#   3. 固定原 R 波錨點形態量測 (Anchor_*) 搭配 獨立重測節律／間期指標 (Indep_*)，排除界定器漂移與加法能量假象
#   4. 敏感度分析：同步輸出「全隊列」與「高保真有效子集 (Pearson r >= 0.92 且跨閾值)」之配對統計與雙向鏡像圖
# 相依模組: train_atten_film_1DAE_v4_3.py (須置於同目錄)
# ==========================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import torch
import torch.nn.functional as F

try:
    import neurokit2 as nk
except ImportError as e:
    raise ImportError("❌ 請先安裝 neurokit2：pip install neurokit2") from e

from train_atten_film_1DAE_v4_3 import (
    CONFIG,
    LEAD_NAMES,
    TASK_NAMES,
    DebiasedPrehospitalCrossAttnNetV41,
    extract_v3_trauma_matrices,
    sync_dae_v2_config,
)

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CARDIAC_ARREST_IDX = 5  # Task_06: deterioration_cardiac_arrest
FS = 500.0

# 莫蘭迪／大地色視覺配色
PALETTE = {
    "orig": "#3D405B",   # 深岩藍灰
    "pos":  "#C85A3F",   # 陶土磚紅 (Positive CF: 風險升高)
    "neg":  "#52796F",   # 鼠尾草綠 (Negative CF: 風險降低)
    "gold": "#E9C46A",   # 暖沙金 (雙向鏡像標註)
    "grid": "#D8D4CC",
}

# 兩大指標群組 (用於分群繪圖與論文分表)
ANCHOR_MORPH_FEATURES = [
    "Anchor_ST_II_mV",
    "Anchor_ST_V5_mV",
    "Anchor_ST_V2_mV",
    "Anchor_ST_aVR_mV",
    "Anchor_T_amp_II_mV",
    "Anchor_T_amp_V2_mV",
    "Anchor_T_amp_V5_mV",
    "Anchor_T_area_II_mVms",
    "Anchor_T_area_V5_mVms",
    "Anchor_R_amp_II_mV",
    "Anchor_QRS_area_II_mVms",
    "Anchor_QRS_area_V2_mVms",
    "Anchor_Sokolow_Lyon_mV",
]

INDEP_RHYTHM_FEATURES = [
    "Indep_HR_bpm",
    "Indep_RR_SDNN_ms",
    "Indep_RR_RMSSD_ms",
    "Indep_PR_ms",
    "Indep_QRS_ms",
    "Indep_QT_ms",
    "Indep_QTcF_ms",
    "Indep_ST_II_mV",
    "Indep_ST_V5_mV",
    "Indep_T_amp_II_mV",
    "Indep_T_to_R_ratio_II",
]


# ==========================================
# 1. 資料標準化與 v4.3 集成模型載入工具
# ==========================================
def prob_to_logit(p: float) -> float:
    p_c = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return math.log(p_c / (1.0 - p_c))


def apply_saved_fold_scaler(
    mat_raw: np.ndarray,
    medians: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    scale_first_k: int,
    clip_v: float,
) -> np.ndarray:
    if mat_raw.shape[1] == 0:
        return mat_raw.copy().astype(np.float32)
    out = mat_raw.copy().astype(np.float32)
    k = min(int(scale_first_k), out.shape[1])
    if k > 0:
        sub = out[:, :k]
        nan_mask = np.isnan(sub)
        if np.any(nan_mask):
            sub[nan_mask] = np.take(medians, np.where(nan_mask)[1])
        out[:, :k] = np.clip((out[:, :k] - means) / stds, -clip_v, clip_v)
    if out.shape[1] > k:
        out[:, k:] = np.nan_to_num(out[:, k:], nan=0.0)
    return out


def load_v43_ensemble_and_test_data(folds: list, device: torch.device):
    sync_dae_v2_config()
    data_dir = Path(CONFIG["data_dir"])
    save_dir = data_dir / CONFIG["save_dir_name"]

    run_cfg_path = save_dir / "v4_3_run_config.json"
    if run_cfg_path.exists():
        with open(run_cfg_path, "r", encoding="utf-8") as f:
            run_cfg = json.load(f)
    else:
        run_cfg = dict(CONFIG)

    schema_path = data_dir / run_cfg["schema_json_name"]
    test_pkl_path = data_dir / run_cfg["test_pkl_name"]
    memmap_path = data_dir / "mimic_ecg.npy"
    deploy_npz_path = save_dir / "deployment_calibration_and_preds_v4_3.npz"
    summary_csv_path = save_dir / "multimodal_v4_3_evaluation_summary.csv"

    for p in (schema_path, test_pkl_path, memmap_path, deploy_npz_path):
        if not p.exists():
            raise FileNotFoundError(f"❌ 找不到必要檔案: {p}")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    df_test = pd.read_pickle(test_pkl_path).reset_index(drop=True)
    (
        demo_cat_te,
        demo_cont_te_raw,
        clin_cat_te,
        clin_cont_te_raw,
        Y_test,
        clin_cont_raw_k,
        derived_names,
        kept_clin_cat_names,
    ) = extract_v3_trauma_matrices(
        df_test,
        schema,
        add_derived=run_cfg["use_derived_vitals"],
        use_missing_flags=run_cfg["use_missing_flags"],
        drop_esi=run_cfg["drop_esi"],
        use_trauma=run_cfg["use_trauma"],
    )

    deploy_npz = np.load(deploy_npz_path)
    final_temps = deploy_npz["final_temps"].astype(np.float32)
    final_biases = deploy_npz["final_biases"].astype(np.float32)
    test_probs_cal = deploy_npz["test_probs_cal"].astype(np.float32)
    youden_th = float(deploy_npz["youden_thresholds"][CARDIAC_ARREST_IDX])

    redline_th = 0.05
    if summary_csv_path.exists():
        sum_df = pd.read_csv(summary_csv_path)
        row = sum_df[sum_df["task_name"] == TASK_NAMES[CARDIAC_ARREST_IDX]]
        if len(row) > 0 and np.isfinite(row["optimal_threshold"].iloc[0]):
            redline_th = float(row["optimal_threshold"].iloc[0])

    models = []
    fold_tab_data = []
    clip_v = float(run_cfg["cont_clip_value"])

    for f_idx in folds:
        ckpt_path = save_dir / f"debiased_cross_attn_v4_3_fold{f_idx}.pth"
        meta_path = save_dir / f"debiased_cross_attn_v4_3_fold{f_idx}_meta.npz"
        if not ckpt_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"❌ 找不到 Fold {f_idx} 權重或 meta: {ckpt_path}")

        meta = np.load(meta_path)
        d_te_scaled = apply_saved_fold_scaler(
            demo_cont_te_raw,
            meta["demo_cont_median"],
            meta["demo_cont_mean"],
            meta["demo_cont_std"],
            scale_first_k=demo_cont_te_raw.shape[1],
            clip_v=clip_v,
        )
        c_te_scaled = apply_saved_fold_scaler(
            clin_cont_te_raw,
            meta["clin_cont_median"],
            meta["clin_cont_mean"],
            meta["clin_cont_std"],
            scale_first_k=int(meta["clin_cont_raw_k"]),
            clip_v=clip_v,
        )

        model = DebiasedPrehospitalCrossAttnNetV41(
            num_demo_cat=demo_cat_te.shape[1],
            num_demo_cont=demo_cont_te_raw.shape[1],
            num_clin_cat=clin_cat_te.shape[1],
            num_clin_cont=clin_cont_te_raw.shape[1],
            num_clin_cont_raw=clin_cont_raw_k,
            in_channels=int(run_cfg["in_channels"]),
            hidden_channels=int(run_cfg["hidden_channels"]),
            d_model=int(run_cfg["d_model"]),
            n_heads=int(run_cfg["n_heads"]),
            transformer_layers=int(run_cfg["transformer_layers"]),
            num_tasks=int(run_cfg["num_tasks"]),
            cat_num_embeddings=int(run_cfg["cat_num_embeddings"]),
            cat_emb_dim=int(run_cfg["cat_emb_dim"]),
            cat_emb_init_std=float(run_cfg["cat_emb_init_std"]),
            dropout=float(run_cfg["dropout"]),
            plr_n_frequencies=int(run_cfg["plr_n_frequencies"]),
            plr_embed_dim=int(run_cfg["plr_embed_dim"]),
            plr_sigma=float(run_cfg["plr_sigma"]),
            plr_init_gate=float(run_cfg["plr_init_gate"]),
            clin_col_dropout=float(run_cfg["clin_col_dropout"]),
            modality_dropout=float(run_cfg["modality_dropout"]),
            tab_zero_aug_prob=float(run_cfg["tab_zero_aug_prob"]),
            debias_age=bool(run_cfg["debias_age"]),
            dae_base_ch=int(run_cfg["dae_base_ch"]),
            qrs_gate_thresh=float(run_cfg["qrs_gate_thresh"]),
            qrs_gate_init_scale=float(run_cfg["qrs_gate_init_scale"]),
            ecg_clip_value=float(run_cfg["ecg_clip_value"]),
        ).to(device)

        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        models.append(model)
        fold_tab_data.append({
            "demo_cont": d_te_scaled,
            "clin_cat": clin_cat_te,
            "clin_cont": c_te_scaled,
        })

    print(
        f"✅ 已載入 {len(models)} 折 v4.3 模型 (Folds={folds}) | "
        f"Test 筆數={len(df_test):,} | Task 06 黃線={youden_th:.4f}, 紅線={redline_th:.4f}"
    )

    return {
        "models": models,
        "fold_tab_data": fold_tab_data,
        "df_test": df_test,
        "memmap_path": memmap_path,
        "Y_test": Y_test,
        "test_probs_cal": test_probs_cal,
        "cal_temp": float(final_temps[CARDIAC_ARREST_IDX]),
        "cal_bias": float(final_biases[CARDIAC_ARREST_IDX]),
        "youden_th": youden_th,
        "redline_th": redline_th,
        "save_dir": save_dir,
    }


# ==========================================
# 2. 可微分前向封裝 + 0.5–18 Hz 軟帶通 + 物理導程約束
# ==========================================
def forward_differentiable_from_filtered_ecg(
    model: DebiasedPrehospitalCrossAttnNetV41,
    ecg_filt: torch.Tensor,
    x_demo_cont: torch.Tensor,
    x_clin_cat: torch.Tensor,
    x_clin_cont: torch.Tensor,
):
    means = ecg_filt.mean(dim=-1, keepdim=True)
    raw_stds = torch.sqrt(ecg_filt.var(dim=-1, unbiased=True, keepdim=True) + 1e-8)
    stds = torch.clamp(raw_stds, min=1e-2)

    p2p = ecg_filt.amax(dim=-1) - ecg_filt.amin(dim=-1)
    log_stds = torch.log(torch.clamp(raw_stds.squeeze(-1), min=1e-3, max=20.0))
    log_p2p = torch.log(torch.clamp(p2p, min=1e-3, max=40.0))
    ecg_amp_feats = torch.cat([log_stds, log_p2p], dim=-1)

    ecg_norm = torch.clamp(
        (ecg_filt - means) / stds,
        min=-model.ecg_clip_value,
        max=model.ecg_clip_value,
    )

    ecg_denoised, dae_bottleneck = model.pretrained_dae.forward_with_latent(ecg_norm)

    h_625 = model.ecg_encoder(ecg_denoised) + model.dae_latent_proj(dae_bottleneck)
    h_625 = model.ecg_multiscale(h_625)

    ecg_seq = model.token_downsample(h_625).transpose(1, 2)
    seq_len = ecg_seq.size(1)
    ecg_seq = ecg_seq + model.pos_embedding[:, :seq_len, :]
    ecg_seq = model.ecg_seq_norm(model.ecg_transformer(ecg_seq))

    ecg_pooled_2d = model.robust_ecg_pool(ecg_seq)
    h_ecg_amp = model.ecg_amp_proj(ecg_amp_feats)
    h_ecg_global = model.ecg_global_proj(torch.cat([ecg_pooled_2d, h_ecg_amp], dim=-1))

    base_parts = []
    if model.num_clin_cat > 0:
        clin_cat_embs = [emb(x_clin_cat[:, i]) for i, emb in enumerate(model.clin_cat_embeddings)]
        base_parts.extend(clin_cat_embs)

    x_num_list = []
    if model.num_clin_cont_raw > 0:
        x_num_list.append(x_clin_cont[:, :model.num_clin_cont_raw])
    if (not model.debias_age) and model.num_demo_cont > 0:
        x_num_list.append(x_demo_cont)
    x_num_raw = torch.cat(x_num_list, dim=-1) if len(x_num_list) > 0 else None
    if x_num_raw is not None:
        base_parts.append(x_num_raw)

    if model.num_clin_nan_flags > 0:
        base_parts.append(x_clin_cont[:, model.num_clin_cont_raw:])

    h_clin_base = model.clin_base_proj(torch.cat(base_parts, dim=-1))
    if model.plr_embed is not None and x_num_raw is not None:
        plr_feat = model.plr_embed(x_num_raw, col_drop_mask=None)
        h_clin_plr = model.plr_proj(plr_feat)
        h_clin = model.clin_out_norm(h_clin_base + model.plr_gate * h_clin_plr)
    else:
        h_clin = h_clin_base

    q_vec = torch.where(h_clin.abs().sum(dim=-1, keepdim=True) > 1e-6, h_clin, h_ecg_global)
    attn_out, _ = model.cross_attn(query=q_vec.unsqueeze(1), key=ecg_seq, value=ecg_seq)
    h_ecg_pure = model.attn_norm(h_ecg_global + attn_out.squeeze(1))

    film_params = model.film_generator(h_clin)
    gamma, beta = torch.chunk(film_params, 2, dim=-1)
    gamma = 0.35 * torch.tanh(gamma)
    beta = 0.35 * torch.tanh(beta)
    h_ecg_modulated = (1.0 + gamma) * h_ecg_pure + beta

    h_fused = (
        h_ecg_pure
        + model.clin_skip_gate * h_clin
        + model.fusion_mlp(torch.cat([h_ecg_pure, h_ecg_modulated, h_clin], dim=-1))
    )

    logits = torch.cat([
        model.head_acute(h_fused),
        model.head_icu(h_fused),
        model.head_mortality(h_fused),
    ], dim=-1)

    return logits, ecg_norm, ecg_denoised


def build_bandpass_freq_mask(
    seq_len: int,
    fs: float,
    low_hz: float = 0.5,
    high_hz: float = 18.0,
    device=None,
):
    """[v2 升級] 將高頻截止收緊至 18 Hz，保留 P/QRS/ST/T 主能量並阻絕 8–20 Hz 鋸齒雜訊。"""
    freqs = torch.fft.rfftfreq(seq_len, d=1.0 / fs, device=device)
    hp = torch.sigmoid((freqs - low_hz) / 0.15)
    lp = torch.sigmoid((high_hz - freqs) / 1.50)
    mask = hp * lp
    mask[0] = 0.0
    return mask.view(1, 1, -1)


def expand_8_to_12_mimic_leads(delta_8: torch.Tensor) -> torch.Tensor:
    """嚴格依 MIMIC-IV 原生順序 [I, II, III, aVR, aVF, aVL, V1..V6] 展開。"""
    d_I = delta_8[:, 0:1, :]
    d_II = delta_8[:, 1:2, :]
    d_III = d_II - d_I
    d_aVR = -0.5 * (d_I + d_II)
    d_aVF = d_II - 0.5 * d_I   # index 4 = aVF
    d_aVL = d_I - 0.5 * d_II   # index 5 = aVL
    d_V = delta_8[:, 2:8, :]   # V1..V6
    return torch.cat([d_I, d_II, d_III, d_aVR, d_aVF, d_aVL, d_V], dim=1)


# ==========================================
# 3. 階段一：v2 反事實生成器 (絕對機率目標 + 逐樣本早停凍結)
# ==========================================
def generate_counterfactual_batch_v2(
    models: list,
    ecg_filt_orig: torch.Tensor,
    fold_tabs_batch: list,
    cal_temp: float,
    cal_bias: float,
    direction: str,
    target_prob: float,
    steps: int = 150,
    lr: float = 0.008,
    max_freq_hz: float = 18.0,
    w_l1: float = 0.30,
    w_l2: float = 1.80,
    w_tv: float = 5.00,
    w_manifold: float = 1.00,
    max_amp_mv: float = 0.65,
    valid_polish_patience: int = 18,
):
    """
    direction='pos': 推升至 mean_prob >= target_prob (例: 0.12)
    direction='neg': 壓低至 mean_prob <= target_prob (例: 0.005)
    [v2 機制]:
      - 達標後保留一小段平滑修整期以壓低 RMSE/TV；
      - 一旦達標且平滑正則不再改善達 valid_polish_patience 步，立刻凍結該樣本參數（含阻斷 Adam 動量漂移）。
    """
    assert direction in ("pos", "neg")
    device = ecg_filt_orig.device
    B, _, L = ecg_filt_orig.shape
    freq_mask = build_bandpass_freq_mask(L, FS, low_hz=0.5, high_hz=max_freq_hz, device=device)

    target_logit_val = prob_to_logit(target_prob)
    margin_logit = 0.12
    if direction == "pos":
        opt_target_logit = target_logit_val + margin_logit
    else:
        opt_target_logit = target_logit_val - margin_logit

    with torch.no_grad():
        orig_cal_probs = []
        for m, tab in zip(models, fold_tabs_batch):
            lg, _, _ = forward_differentiable_from_filtered_ecg(
                m, ecg_filt_orig, tab["demo_cont"], tab["clin_cat"], tab["clin_cont"]
            )
            c_lg = lg[:, CARDIAC_ARREST_IDX] / cal_temp + cal_bias
            orig_cal_probs.append(torch.sigmoid(c_lg))
        orig_prob = torch.stack(orig_cal_probs, dim=0).mean(dim=0)

    delta_raw = torch.zeros((B, 8, L), dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([delta_raw], lr=lr)

    best_ecg_cf = ecg_filt_orig.detach().clone()
    best_prob = orig_prob.detach().clone()
    best_valid_flag = torch.zeros((B,), dtype=torch.bool, device=device)
    best_valid_reg = torch.full((B,), float("inf"), device=device)
    best_fallback_obj = torch.full((B,), float("inf"), device=device)
    best_step = torch.zeros((B,), dtype=torch.long, device=device)

    frozen_mask = torch.zeros((B,), dtype=torch.bool, device=device)
    frozen_delta = torch.zeros_like(delta_raw.detach())
    no_improve_valid_steps = torch.zeros((B,), dtype=torch.long, device=device)

    for step in range(steps):
        if frozen_mask.all():
            break

        optimizer.zero_grad(set_to_none=True)

        D_fft = torch.fft.rfft(delta_raw, dim=-1)
        delta_8 = torch.fft.irfft(D_fft * freq_mask, n=L, dim=-1)
        delta_8 = max_amp_mv * torch.tanh(delta_8 / max_amp_mv)
        delta_12 = expand_8_to_12_mimic_leads(delta_8)
        ecg_cf = ecg_filt_orig + delta_12

        fold_cal_logits = []
        fold_cal_probs = []
        manifold_loss_vec = None
        for idx_m, (m, tab) in enumerate(zip(models, fold_tabs_batch)):
            lg, ecg_norm, ecg_denoised = forward_differentiable_from_filtered_ecg(
                m, ecg_cf, tab["demo_cont"], tab["clin_cat"], tab["clin_cont"]
            )
            c_lg = lg[:, CARDIAC_ARREST_IDX] / cal_temp + cal_bias
            fold_cal_logits.append(c_lg)
            fold_cal_probs.append(torch.sigmoid(c_lg))
            if idx_m == 0:
                manifold_loss_vec = F.mse_loss(ecg_denoised, ecg_norm, reduction="none").mean(dim=(1, 2))

        mean_cal_logit = torch.stack(fold_cal_logits, dim=0).mean(dim=0)
        mean_prob = torch.stack(fold_cal_probs, dim=0).mean(dim=0)

        if direction == "pos":
            cls_loss_vec = F.relu(opt_target_logit - mean_cal_logit)
            is_valid_now = (mean_prob >= target_prob)
        else:
            cls_loss_vec = F.relu(mean_cal_logit - opt_target_logit)
            is_valid_now = (mean_prob <= target_prob)

        l1_vec = delta_12.abs().mean(dim=(1, 2))
        l2_vec = (delta_12 ** 2).mean(dim=(1, 2))
        tv_vec = ((delta_12[:, :, 1:] - delta_12[:, :, :-1]) ** 2).mean(dim=(1, 2)) * 25.0
        reg_vec = w_l1 * l1_vec + w_l2 * l2_vec + w_tv * tv_vec + w_manifold * manifold_loss_vec
        total_vec = cls_loss_vec + reg_vec

        with torch.no_grad():
            active = ~frozen_mask

            better_valid = active & is_valid_now & ((~best_valid_flag) | (reg_vec < best_valid_reg - 1e-4))
            if better_valid.any():
                best_valid_flag = torch.where(better_valid, torch.ones_like(best_valid_flag), best_valid_flag)
                best_valid_reg = torch.where(better_valid, reg_vec, best_valid_reg)
                best_prob = torch.where(better_valid, mean_prob, best_prob)
                best_ecg_cf[better_valid] = ecg_cf.detach()[better_valid]
                best_step = torch.where(better_valid, torch.full_like(best_step, step + 1), best_step)
                no_improve_valid_steps = torch.where(better_valid, torch.zeros_like(no_improve_valid_steps), no_improve_valid_steps)

            stalled_valid = active & best_valid_flag & (~better_valid)
            no_improve_valid_steps = torch.where(stalled_valid, no_improve_valid_steps + 1, no_improve_valid_steps)

            better_fallback = active & (~best_valid_flag) & (total_vec < best_fallback_obj)
            if better_fallback.any():
                best_fallback_obj = torch.where(better_fallback, total_vec, best_fallback_obj)
                best_prob = torch.where(better_fallback, mean_prob, best_prob)
                best_ecg_cf[better_fallback] = ecg_cf.detach()[better_fallback]
                best_step = torch.where(better_fallback, torch.full_like(best_step, step + 1), best_step)

            newly_frozen = active & best_valid_flag & (no_improve_valid_steps >= valid_polish_patience)
            if newly_frozen.any():
                frozen_mask = frozen_mask | newly_frozen
                frozen_delta[newly_frozen] = delta_raw.detach()[newly_frozen]

        active_f = (~frozen_mask).float()
        if active_f.sum() == 0:
            break
        loss = (total_vec * active_f).sum() / active_f.sum()
        loss.backward()

        with torch.no_grad():
            if frozen_mask.any():
                delta_raw.grad[frozen_mask] = 0.0
        torch.nn.utils.clip_grad_norm_([delta_raw], max_norm=1.5)
        optimizer.step()

        # 防止 Adam 殘留一階/二階動量推動已凍結樣本
        with torch.no_grad():
            if frozen_mask.any():
                delta_raw.data[frozen_mask] = frozen_delta[frozen_mask]

    return (
        best_ecg_cf.detach().cpu().numpy(),
        orig_prob.detach().cpu().numpy(),
        best_prob.detach().cpu().numpy(),
        best_step.detach().cpu().numpy(),
    )


# ==========================================
# 4. 階段二：固定原 R 波錨點形態量測 (Anchor_*) ＋ 獨立重測節律／間期 (Indep_*)
# ==========================================
def _detect_lead_ii_fiducials(lead_ii: np.ndarray, fs: float = 500.0):
    lead_ii = np.asarray(lead_ii, dtype=np.float64)
    if not np.all(np.isfinite(lead_ii)) or np.std(lead_ii) < 1e-4:
        return None
    try:
        _, peak_info = nk.ecg_peaks(lead_ii, sampling_rate=int(fs), method="neurokit")
        rpeaks = np.asarray(peak_info["ECG_R_Peaks"], dtype=int)
        rpeaks = rpeaks[(rpeaks > int(0.15 * fs)) & (rpeaks < len(lead_ii) - int(0.40 * fs))]
        if len(rpeaks) < 3:
            return None
        _, waves = nk.ecg_delineate(lead_ii, rpeaks, sampling_rate=int(fs), method="dwt")

        def _clean(key):
            arr = waves.get(key, [])
            return np.array([x if (x is not None and np.isfinite(x)) else np.nan for x in arr], dtype=np.float64)

        return {
            "rpeaks": rpeaks,
            "p_on": _clean("ECG_P_Onsets"),
            "r_on": _clean("ECG_R_Onsets"),
            "r_off": _clean("ECG_R_Offsets"),
            "t_pk": _clean("ECG_T_Peaks"),
            "t_off": _clean("ECG_T_Offsets"),
        }
    except Exception:
        return None


def _measure_anchor_morphology(ecg_12: np.ndarray, fiducials: dict, fs: float = 500.0) -> dict:
    """
    使用「原始 ECG 的固定 R-peak / QRS onset / QRS offset / T-peak 索引」
    在完全相同的心搏時間窗內測量 ST、T 波振幅與面積、QRS 面積與 Sokolow-Lyon 電壓，
    徹底排除界定演算法漂移造成的假差異。
    """
    out = {k: np.nan for k in ANCHOR_MORPH_FEATURES}
    if fiducials is None:
        return out

    L = ecg_12.shape[1]
    rpeaks = fiducials["rpeaks"]
    r_on = fiducials["r_on"]
    r_off = fiducials["r_off"]
    t_pk = fiducials["t_pk"]
    n_beats = min(len(rpeaks), len(r_on), len(r_off))
    if n_beats < 2:
        return out

    # MIMIC-IV 導程索引: II=1, aVR=3, V1=6, V2=7, V5=10, V6=11
    l_ii = ecg_12[1].astype(np.float64)
    l_avr = ecg_12[3].astype(np.float64)
    l_v1 = ecg_12[6].astype(np.float64)
    l_v2 = ecg_12[7].astype(np.float64)
    l_v5 = ecg_12[10].astype(np.float64)
    l_v6 = ecg_12[11].astype(np.float64)

    dt_ms = 1000.0 / fs
    j60 = int(round(0.060 * fs))
    t_win_start = int(round(0.080 * fs))
    t_win_end = int(round(0.300 * fs))
    half_10ms = int(round(0.010 * fs))

    st_ii, st_v2, st_v5, st_avr = [], [], [], []
    t_amp_ii, t_amp_v2, t_amp_v5 = [], [], []
    t_area_ii, t_area_v5 = [], []
    r_amp_ii, qrs_area_ii, qrs_area_v2, sokolow = [], [], [], []

    for i in range(n_beats):
        rp = int(rpeaks[i])
        ron = int(r_on[i]) if np.isfinite(r_on[i]) else (rp - int(0.04 * fs))
        roff = int(r_off[i]) if np.isfinite(r_off[i]) else (rp + int(0.05 * fs))
        ron = max(0, min(ron, L - 2))
        roff = max(ron + 2, min(roff, L - 1))

        iso_s = max(0, ron - int(0.050 * fs))
        iso_e = max(iso_s + 2, ron - int(0.010 * fs))
        if iso_e >= L:
            continue

        b_ii = float(np.median(l_ii[iso_s:iso_e]))
        b_avr = float(np.median(l_avr[iso_s:iso_e]))
        b_v1 = float(np.median(l_v1[iso_s:iso_e]))
        b_v2 = float(np.median(l_v2[iso_s:iso_e]))
        b_v5 = float(np.median(l_v5[iso_s:iso_e]))
        b_v6 = float(np.median(l_v6[iso_s:iso_e]))

        rs, re = max(0, rp - half_10ms), min(L, rp + half_10ms + 1)
        r_amp_ii.append(float(np.max(l_ii[rs:re]) - b_ii))

        qrs_area_ii.append(float(np.sum(np.abs(l_ii[ron:roff] - b_ii)) * dt_ms))
        qrs_area_v2.append(float(np.sum(np.abs(l_v2[ron:roff] - b_v2)) * dt_ms))
        s_v1 = abs(min(0.0, float(np.min(l_v1[ron:roff] - b_v1))))
        r_v5 = max(0.0, float(np.max(l_v5[ron:roff] - b_v5)))
        r_v6 = max(0.0, float(np.max(l_v6[ron:roff] - b_v6)))
        sokolow.append(s_v1 + max(r_v5, r_v6))

        st_idx = roff + j60
        if 5 <= st_idx < L - 5:
            st_ii.append(float(np.median(l_ii[st_idx - 2 : st_idx + 3]) - b_ii))
            st_v2.append(float(np.median(l_v2[st_idx - 2 : st_idx + 3]) - b_v2))
            st_v5.append(float(np.median(l_v5[st_idx - 2 : st_idx + 3]) - b_v5))
            st_avr.append(float(np.median(l_avr[st_idx - 2 : st_idx + 3]) - b_avr))

        if i < len(t_pk) and np.isfinite(t_pk[i]):
            tp = int(t_pk[i])
            if half_10ms <= tp < L - half_10ms:
                ts, te = tp - half_10ms, tp + half_10ms + 1
                t_amp_ii.append(float(np.mean(l_ii[ts:te]) - b_ii))
                t_amp_v2.append(float(np.mean(l_v2[ts:te]) - b_v2))
                t_amp_v5.append(float(np.mean(l_v5[ts:te]) - b_v5))

        ta_s = roff + t_win_start
        ta_e = roff + t_win_end
        if ta_e < L:
            t_area_ii.append(float(np.sum(l_ii[ta_s:ta_e] - b_ii) * dt_ms))
            t_area_v5.append(float(np.sum(l_v5[ta_s:ta_e] - b_v5) * dt_ms))

    def _med(lst):
        return float(np.median(lst)) if len(lst) > 0 else np.nan

    out["Anchor_ST_II_mV"] = _med(st_ii)
    out["Anchor_ST_V5_mV"] = _med(st_v5)
    out["Anchor_ST_V2_mV"] = _med(st_v2)
    out["Anchor_ST_aVR_mV"] = _med(st_avr)
    out["Anchor_T_amp_II_mV"] = _med(t_amp_ii)
    out["Anchor_T_amp_V2_mV"] = _med(t_amp_v2)
    out["Anchor_T_amp_V5_mV"] = _med(t_amp_v5)
    out["Anchor_T_area_II_mVms"] = _med(t_area_ii)
    out["Anchor_T_area_V5_mVms"] = _med(t_area_v5)
    out["Anchor_R_amp_II_mV"] = _med(r_amp_ii)
    out["Anchor_QRS_area_II_mVms"] = _med(qrs_area_ii)
    out["Anchor_QRS_area_V2_mVms"] = _med(qrs_area_v2)
    out["Anchor_Sokolow_Lyon_mV"] = _med(sokolow)
    return out


def _measure_independent_rhythm_and_intervals(ecg_12: np.ndarray, fiducials: dict, fs: float = 500.0) -> dict:
    """獨立界定節律與間期指標 (HR, RR_SDNN, RR_RMSSD, PR, QRS, QT, QTcF, Indep ST/T)。"""
    out = {k: np.nan for k in INDEP_RHYTHM_FEATURES}
    if fiducials is None:
        return out

    rpeaks = fiducials["rpeaks"]
    p_on = fiducials["p_on"]
    r_on = fiducials["r_on"]
    r_off = fiducials["r_off"]
    t_off = fiducials["t_off"]
    n_beats = min(len(rpeaks), len(r_on), len(r_off))
    if n_beats < 2:
        return out

    ms_per_sample = 1000.0 / fs
    rr_ms = np.diff(rpeaks) * ms_per_sample
    valid_rr = rr_ms[(rr_ms >= 250.0) & (rr_ms <= 2200.0)]
    mean_rr_ms = np.nan
    if len(valid_rr) >= 2:
        mean_rr_ms = float(np.median(valid_rr))
        out["Indep_HR_bpm"] = float(60000.0 / mean_rr_ms)
        out["Indep_RR_SDNN_ms"] = float(np.std(valid_rr, ddof=1))
        if len(valid_rr) >= 3:
            out["Indep_RR_RMSSD_ms"] = float(np.sqrt(np.mean(np.diff(valid_rr) ** 2)))

    if len(p_on) >= n_beats:
        pr_vals = (r_on[:n_beats] - p_on[:n_beats]) * ms_per_sample
        pr_vals = pr_vals[(pr_vals >= 60.0) & (pr_vals <= 400.0)]
        if len(pr_vals) > 0:
            out["Indep_PR_ms"] = float(np.median(pr_vals))

    qrs_vals = (r_off[:n_beats] - r_on[:n_beats]) * ms_per_sample
    qrs_vals = qrs_vals[(qrs_vals >= 40.0) & (qrs_vals <= 260.0)]
    if len(qrs_vals) > 0:
        out["Indep_QRS_ms"] = float(np.median(qrs_vals))

    if len(t_off) >= n_beats:
        qt_vals = (t_off[:n_beats] - r_on[:n_beats]) * ms_per_sample
        qt_vals = qt_vals[(qt_vals >= 200.0) & (qt_vals <= 720.0)]
        if len(qt_vals) > 0:
            qt_med = float(np.median(qt_vals))
            out["Indep_QT_ms"] = qt_med
            if np.isfinite(mean_rr_ms) and mean_rr_ms > 0:
                out["Indep_QTcF_ms"] = float(qt_med / ((mean_rr_ms / 1000.0) ** (1.0 / 3.0)))

    indep_m = _measure_anchor_morphology(ecg_12, fiducials, fs=fs)
    out["Indep_ST_II_mV"] = indep_m["Anchor_ST_II_mV"]
    out["Indep_ST_V5_mV"] = indep_m["Anchor_ST_V5_mV"]
    out["Indep_T_amp_II_mV"] = indep_m["Anchor_T_amp_II_mV"]
    r_amp = indep_m["Anchor_R_amp_II_mV"]
    t_amp = indep_m["Anchor_T_amp_II_mV"]
    if np.isfinite(r_amp) and np.isfinite(t_amp) and abs(r_amp) > 0.05:
        out["Indep_T_to_R_ratio_II"] = float(t_amp / abs(r_amp))

    return out


def extract_paired_ecg_features(ecg_orig: np.ndarray, ecg_cf: np.ndarray, fs: float = 500.0):
    """回傳 (feats_orig, feats_cf, orig_rpeaks)：同時包含固定錨點與獨立重測兩套指標。"""
    fid_orig = _detect_lead_ii_fiducials(ecg_orig[1], fs=fs)
    fid_cf = _detect_lead_ii_fiducials(ecg_cf[1], fs=fs)

    f_orig = {}
    f_orig.update(_measure_anchor_morphology(ecg_orig, fid_orig, fs=fs))
    f_orig.update(_measure_independent_rhythm_and_intervals(ecg_orig, fid_orig, fs=fs))

    f_cf = {}
    f_cf.update(_measure_anchor_morphology(ecg_cf, fid_orig, fs=fs))
    f_cf.update(_measure_independent_rhythm_and_intervals(ecg_cf, fid_cf, fs=fs))

    orig_rpeaks = fid_orig["rpeaks"] if fid_orig is not None else np.array([], dtype=int)
    return f_orig, f_cf, orig_rpeaks


# ==========================================
# 5. 配對統計檢定 (Wilcoxon + Rank-Biserial r + BH-FDR) 與敏感度分析
# ==========================================
def benjamini_hochberg_fdr(pvals: np.ndarray) -> np.ndarray:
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
    out_v = np.empty_like(pv)
    out_v[order] = adj
    q[valid] = out_v
    return q


def run_paired_population_stats(
    df_orig: pd.DataFrame,
    df_cf: pd.DataFrame,
    cohort_label: str,
    subset_label: str,
    row_mask: np.ndarray = None,
) -> pd.DataFrame:
    feature_cols = ANCHOR_MORPH_FEATURES + INDEP_RHYTHM_FEATURES
    if row_mask is not None:
        d0 = df_orig.loc[row_mask].reset_index(drop=True)
        d1 = df_cf.loc[row_mask].reset_index(drop=True)
    else:
        d0 = df_orig
        d1 = df_cf

    rows = []
    for col in feature_cols:
        x0 = d0[col].values.astype(np.float64)
        x1 = d1[col].values.astype(np.float64)
        valid = np.isfinite(x0) & np.isfinite(x1)
        n = int(np.sum(valid))
        group = "Anchor_Morphology" if col.startswith("Anchor_") else "Indep_Rhythm_Interval"
        if n < 10:
            rows.append({
                "cohort": cohort_label, "subset": subset_label, "group": group,
                "feature": col, "n_valid": n,
                "orig_median": np.nan, "cf_median": np.nan,
                "delta_median": np.nan, "delta_iqr": np.nan,
                "pct_increase": np.nan, "rank_biserial_r": np.nan, "p_value": np.nan,
            })
            continue

        d = x1[valid] - x0[valid]
        nz = d[d != 0.0]
        if len(nz) < 5:
            pval, r_rb = 1.0, 0.0
        else:
            res = stats.wilcoxon(x1[valid], x0[valid], zero_method="wilcox", alternative="two-sided")
            pval = float(res.pvalue)
            ranks = stats.rankdata(np.abs(nz))
            w_pos = float(np.sum(ranks[nz > 0]))
            w_neg = float(np.sum(ranks[nz < 0]))
            r_rb = (w_pos - w_neg) / max(w_pos + w_neg, 1e-12)

        q25, q75 = np.percentile(d, [25, 75])
        rows.append({
            "cohort": cohort_label,
            "subset": subset_label,
            "group": group,
            "feature": col,
            "n_valid": n,
            "orig_median": float(np.median(x0[valid])),
            "cf_median": float(np.median(x1[valid])),
            "delta_median": float(np.median(d)),
            "delta_iqr": float(q75 - q25),
            "pct_increase": float(100.0 * np.mean(d > 0)),
            "rank_biserial_r": float(r_rb),
            "p_value": pval,
        })

    out_df = pd.DataFrame(rows)
    out_df["fdr_q_value"] = benjamini_hochberg_fdr(out_df["p_value"].values)
    out_df["sig"] = np.where(
        out_df["fdr_q_value"] < 0.001, "***",
        np.where(out_df["fdr_q_value"] < 0.01, "**",
                 np.where(out_df["fdr_q_value"] < 0.05, "*", "ns"))
    )
    return out_df


def build_bidirectional_summary(stats_pos: pd.DataFrame, stats_neg: pd.DataFrame) -> pd.DataFrame:
    cols = ["feature", "group", "n_valid", "orig_median", "cf_median", "delta_median", "rank_biserial_r", "fdr_q_value", "sig"]
    m = stats_pos[cols].merge(
        stats_neg[["feature", "n_valid", "orig_median", "cf_median", "delta_median", "rank_biserial_r", "fdr_q_value", "sig"]],
        on="feature",
        suffixes=("_pos", "_neg"),
    )
    m["bidirectional_mirror"] = (
        (m["rank_biserial_r_pos"] * m["rank_biserial_r_neg"] < 0)
        & (m["fdr_q_value_pos"] < 0.05)
        & (m["fdr_q_value_neg"] < 0.05)
    )
    return m


# ==========================================
# 6. 視覺化：單方向高保真個案疊圖 + 雙面板森林圖 + 品質健檢圖
# ==========================================
def compute_median_beat(ecg_12: np.ndarray, rpeaks: np.ndarray, pre_ms: int = 200, post_ms: int = 400):
    pre = int(round(pre_ms * FS / 1000.0))
    post = int(round(post_ms * FS / 1000.0))
    beats = []
    for rp in rpeaks:
        if rp - pre >= 0 and rp + post <= ecg_12.shape[1]:
            beats.append(ecg_12[:, rp - pre : rp + post])
    if len(beats) == 0:
        return None, None
    t_ms = np.linspace(-pre_ms, post_ms, pre + post)
    return t_ms, np.median(np.stack(beats, axis=0), axis=0)


def plot_representative_case_v2(case: dict, direction: str, out_path: Path):
    ecg_orig = case["ecg_orig"]
    ecg_cf = case["ecg_cf"]
    rpeaks = case["rpeaks"]
    cf_color = PALETTE["pos"] if direction == "pos" else PALETTE["neg"]
    cf_label = f"Positive CF (Risk ↑, P={case['p_cf']:.3f})" if direction == "pos" else f"Negative CF (Risk ↓, P={case['p_cf']:.3f})"

    fig = plt.figure(figsize=(16, 9.5), facecolor="white")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1.1, 1.05], hspace=0.44, wspace=0.28)

    plot_leads = [1, 6, 7, 10, 0, 3, 8, 9]  # II, V1, V2, V5, I, aVR, V3, V4
    t_ms, mb_orig = compute_median_beat(ecg_orig, rpeaks)
    _, mb_cf = compute_median_beat(ecg_cf, rpeaks)

    for idx_plot, lead_i in enumerate(plot_leads):
        ax = fig.add_subplot(gs[idx_plot // 4, idx_plot % 4])
        if mb_orig is not None:
            ax.plot(t_ms, mb_orig[lead_i], color=PALETTE["orig"], lw=2.0, label="Original")
            ax.plot(t_ms, mb_cf[lead_i], color=cf_color, lw=1.9, ls="--", label=cf_label)
            ax.fill_between(t_ms, mb_orig[lead_i], mb_cf[lead_i], color=cf_color, alpha=0.16)
        ax.axvline(0, color="#999999", lw=0.7, ls=":")
        ax.set_title(f"Median Beat — Lead {LEAD_NAMES[lead_i]}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time rel. to R-peak (ms)", fontsize=8)
        ax.set_ylabel("mV", fontsize=8)
        ax.grid(True, color=PALETTE["grid"], ls=":", alpha=0.8)
        if idx_plot == 0:
            ax.legend(fontsize=7.5, frameon=True, loc="upper right")

    ax_strip = fig.add_subplot(gs[2, :])
    n_5s = int(5.0 * FS)
    t_5s = np.arange(n_5s) / FS
    ax_strip.plot(t_5s, ecg_orig[1, :n_5s], color=PALETTE["orig"], lw=1.6, label=f"Original (P={case['p_orig']:.3f})")
    ax_strip.plot(t_5s, ecg_cf[1, :n_5s], color=cf_color, lw=1.45, ls="--", alpha=0.92, label=cf_label)
    ax_strip.set_title("5-Second Rhythm Strip Overlay — Lead II (0.5–18 Hz Smooth Counterfactual)", fontsize=10.5, fontweight="bold")
    ax_strip.set_xlabel("Time (s)", fontsize=9)
    ax_strip.set_ylabel("Amplitude (mV)", fontsize=9)
    ax_strip.grid(True, color=PALETTE["grid"], ls=":", alpha=0.8)
    ax_strip.legend(ncol=2, fontsize=8.8, loc="upper right")

    cohort_str = "Cohort A: Risk Induction (Control y=0 → Redline)" if direction == "pos" else "Cohort B: Risk Mitigation (Cardiac Arrest y=1 → Safe)"
    st_ii_d = case["delta_st_ii"]
    st_v5_d = case["delta_st_v5"]
    st_txt = f"ΔAnchor ST_II={st_ii_d:+.3f} mV, ΔAnchor ST_V5={st_v5_d:+.3f} mV" if (np.isfinite(st_ii_d) and np.isfinite(st_v5_d)) else ""

    fig.suptitle(
        f"GCX v2 Counterfactual ECG — {cohort_str} | Test Sample #{case['sample_idx']}\n"
        f"Calibrated Risk: {case['p_orig']:.3f} → {case['p_cf']:.3f} | "
        f"Pearson r={case['corr']:.3f} | RMSE={case['rmse_mV']:.4f} mV | {st_txt}",
        fontsize=12, fontweight="bold", y=0.985,
    )
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_population_effect_sizes_v2(
    bi_full: pd.DataFrame,
    bi_hifi: pd.DataFrame,
    out_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.6), facecolor="white")
    groups = [
        ("Anchor_Morphology", "A. Fixed-Anchor Morphology (Original R-Peak Windows)\nZero Delineator Drift"),
        ("Indep_Rhythm_Interval", "B. Independent Rhythm & Interval Delineation\nCross-Check & Electrophysiology Intervals"),
    ]

    for ax, (g_name, title) in zip(axes, groups):
        sub_f = bi_full[bi_full["group"] == g_name].copy()
        sub_h = bi_hifi[bi_hifi["group"] == g_name].set_index("feature")
        sub_f["sort_key"] = sub_f["rank_biserial_r_pos"].abs() + sub_f["rank_biserial_r_neg"].abs()
        sub_f = sub_f.sort_values("sort_key", ascending=True).reset_index(drop=True)

        y_pos = np.arange(len(sub_f))
        h = 0.36

        ax.barh(y_pos + h / 2, sub_f["rank_biserial_r_pos"], height=h, color=PALETTE["pos"], alpha=0.86,
                label="Cohort A: Positive CF vs Orig (Low-Risk → Redline, Full)")
        ax.barh(y_pos - h / 2, sub_f["rank_biserial_r_neg"], height=h, color=PALETTE["neg"], alpha=0.86,
                label="Cohort B: Negative CF vs Orig (High-Risk TP → Safe, Full)")

        hifi_rp = [sub_h.loc[f, "rank_biserial_r_pos"] if f in sub_h.index else np.nan for f in sub_f["feature"]]
        hifi_rn = [sub_h.loc[f, "rank_biserial_r_neg"] if f in sub_h.index else np.nan for f in sub_f["feature"]]
        ax.scatter(hifi_rp, y_pos + h / 2, marker="D", s=34, color="#5A1E12", zorder=5, label="HiFi Valid Subset (r≥0.92)")
        ax.scatter(hifi_rn, y_pos - h / 2, marker="D", s=34, color="#1D3A33", zorder=5)

        for i, row in sub_f.iterrows():
            if bool(row["bidirectional_mirror"]):
                ax.axhspan(i - 0.46, i + 0.46, color=PALETTE["gold"], alpha=0.28, zorder=0)
            rp, rn = row["rank_biserial_r_pos"], row["rank_biserial_r_neg"]
            if np.isfinite(rp) and row["sig_pos"] != "ns":
                ax.text(rp + (0.025 if rp >= 0 else -0.025), i + h / 2, row["sig_pos"],
                        va="center", ha="left" if rp >= 0 else "right", fontsize=8.5, color=PALETTE["pos"], fontweight="bold")
            if np.isfinite(rn) and row["sig_neg"] != "ns":
                ax.text(rn + (0.025 if rn >= 0 else -0.025), i - h / 2, row["sig_neg"],
                        va="center", ha="left" if rn >= 0 else "right", fontsize=8.5, color=PALETTE["neg"], fontweight="bold")

        ax.axvline(0.0, color="#333333", lw=1.0)
        ax.set_yticks(y_pos)
        clean_labels = [f.replace("Anchor_", "").replace("Indep_", "") for f in sub_f["feature"]]
        ax.set_yticklabels(clean_labels, fontsize=9.2)
        ax.set_xlim(-1.08, 1.08)
        ax.set_xlabel("Paired Rank-Biserial Effect Size (r)  [+ Increase / - Decrease]", fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.grid(axis="x", color=PALETTE["grid"], ls=":", alpha=0.85)
        if g_name == "Anchor_Morphology":
            ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle(
        "GCX v2 Population Validation — Cardiac Arrest (Task 06)\n"
        "Gold Band = Strictly Bidirectional Mirror-Consistent Features (Opposite Signs & Both BH-FDR q < 0.05) | Diamonds = High-Fidelity Subset",
        fontsize=12, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_quality_audit_v2(df_q_pos: pd.DataFrame, df_q_neg: pd.DataFrame, redline_th: float, youden_th: float, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), facecolor="white")

    ax = axes[0]
    sc1 = ax.scatter(df_q_pos["p_orig"], df_q_pos["p_cf"], c=df_q_pos["corr"], cmap="RdYlGn",
                     vmin=0.85, vmax=1.0, s=36, alpha=0.85, edgecolors="#333333", linewidths=0.35, label="Cohort A: Positive CF (y=0)")
    ax.scatter(df_q_neg["p_orig"], df_q_neg["p_cf"], c=df_q_neg["corr"], cmap="RdYlGn",
               vmin=0.85, vmax=1.0, marker="s", s=34, alpha=0.85, edgecolors="#1D3A33", linewidths=0.5, label="Cohort B: Negative CF (y=1)")
    ax.plot([0, 0.22], [0, 0.22], ls="--", color="#888888", lw=1.0)
    ax.axhline(redline_th, ls=":", color=PALETTE["pos"], lw=1.2, label=f"Redline ({redline_th:.3f})")
    ax.axhline(youden_th, ls=":", color="#B58900", lw=1.1, label=f"Youden ({youden_th:.3f})")
    cbar = plt.colorbar(sc1, ax=ax)
    cbar.set_label("Waveform Fidelity (Pearson r)", fontsize=9)
    ax.set_xlim(-0.005, 0.22)
    ax.set_ylim(-0.005, 0.22)
    ax.set_xlabel("Original Calibrated Risk (p_orig)")
    ax.set_ylabel("Counterfactual Calibrated Risk (p_cf)")
    ax.set_title("A. Risk Shift vs. Waveform Fidelity (No Ceiling Saturation)", fontsize=10.5, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(loc="center right", fontsize=8)

    ax2 = axes[1]
    bins = np.linspace(0.80, 1.0, 26)
    ax2.hist(df_q_pos["corr"].clip(0.80, 1.0), bins=bins, alpha=0.65, color=PALETTE["pos"],
             label=f"Cohort A PosCF (med r={df_q_pos['corr'].median():.3f}, RMSE={df_q_pos['rmse_mV'].median():.4f} mV)")
    ax2.hist(df_q_neg["corr"].clip(0.80, 1.0), bins=bins, alpha=0.65, color=PALETTE["neg"],
             label=f"Cohort B NegCF (med r={df_q_neg['corr'].median():.3f}, RMSE={df_q_neg['rmse_mV'].median():.4f} mV)")
    ax2.axvline(0.92, ls="--", color="#333333", lw=1.2, label="HiFi Threshold (r = 0.92)")
    ax2.set_xlabel("Pearson Correlation (Original vs. Counterfactual 12-Lead ECG)")
    ax2.set_ylabel("Count")
    ax2.set_title("B. Waveform Fidelity Distribution Across Cohorts", fontsize=10.5, fontweight="bold")
    ax2.grid(True, ls=":", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


# ==========================================
# 7. 單一隊列執行引擎
# ==========================================
def run_cohort_gcx(
    cohort_indices: np.ndarray,
    direction: str,
    target_prob: float,
    cross_threshold: float,
    bundle: dict,
    args,
    device: torch.device,
):
    models = bundle["models"]
    fold_tab_data = bundle["fold_tab_data"]
    df_test = bundle["df_test"]
    y_ca = bundle["Y_test"][:, CARDIAC_ARREST_IDX]
    cal_temp = bundle["cal_temp"]
    cal_bias = bundle["cal_bias"]

    mm = np.load(str(bundle["memmap_path"]), mmap_mode="r")
    transpose_needed = (mm.shape[1] == 5000)

    def load_raw_ecg_batch(df_indices):
        npy_idx = df_test["npy_index"].values[df_indices]
        arr = np.array(mm[npy_idx], dtype=np.float32)
        if transpose_needed:
            arr = arr.transpose(0, 2, 1)
        return torch.from_numpy(arr).to(device)

    def build_fold_tabs_batch(df_indices):
        tabs = []
        for ftab in fold_tab_data:
            d_cont = torch.tensor(ftab["demo_cont"][df_indices], dtype=torch.float32, device=device)
            c_cat = torch.tensor(ftab["clin_cat"][df_indices], dtype=torch.long, device=device)
            c_cont = torch.tensor(ftab["clin_cont"][df_indices], dtype=torch.float32, device=device)
            if args.ecg_only:
                d_cont = torch.zeros_like(d_cont)
                c_cat = torch.zeros_like(c_cat)
                c_cont = torch.zeros_like(c_cont)
            tabs.append({"demo_cont": d_cont, "clin_cat": c_cat, "clin_cont": c_cont})
        return tabs

    rows_orig, rows_cf, qual_logs = [], [], []
    candidate_cases = []

    t0 = time.time()
    n_batches = math.ceil(len(cohort_indices) / args.batch_size)
    tag = "Cohort A [PosCF: Low-Risk → Redline]" if direction == "pos" else "Cohort B [NegCF: High-Risk TP → Safe]"
    print(f"\n--- 開始執行 {tag} | N={len(cohort_indices)} | Target P={target_prob:.4f} ---")

    for b_i in range(n_batches):
        sl = slice(b_i * args.batch_size, (b_i + 1) * args.batch_size)
        b_indices = cohort_indices[sl]
        b_ecg_raw = load_raw_ecg_batch(b_indices)
        b_tabs = build_fold_tabs_batch(b_indices)

        with torch.no_grad():
            b_ecg_filt = models[0].frontend_filter(b_ecg_raw)

        cf_np, p_orig_np, p_cf_np, best_steps_np = generate_counterfactual_batch_v2(
            models=models,
            ecg_filt_orig=b_ecg_filt,
            fold_tabs_batch=b_tabs,
            cal_temp=cal_temp,
            cal_bias=cal_bias,
            direction=direction,
            target_prob=target_prob,
            steps=args.steps,
            lr=args.lr,
            max_freq_hz=args.max_freq_hz,
            w_l1=args.w_l1,
            w_l2=args.w_l2,
            w_tv=args.w_tv,
            w_manifold=args.w_manifold,
            max_amp_mv=args.max_amp_mv,
            valid_polish_patience=args.polish_patience,
        )
        orig_np = b_ecg_filt.detach().cpu().numpy()

        for k in range(len(b_indices)):
            s_idx = int(b_indices[k])
            yt = float(y_ca[s_idx])
            f_o, f_c, orig_rpeaks = extract_paired_ecg_features(orig_np[k], cf_np[k], fs=FS)

            for d_out, p_val in ((f_o, p_orig_np[k]), (f_c, p_cf_np[k])):
                d_out["sample_idx"] = s_idx
                d_out["y_true"] = yt
                d_out["p_orig"] = float(p_orig_np[k])
                d_out["p_cf"] = float(p_val)

            rows_orig.append(f_o)
            rows_cf.append(f_c)

            rmse_mv = float(np.sqrt(np.mean((cf_np[k] - orig_np[k]) ** 2)))
            corr_val = float(np.corrcoef(orig_np[k].ravel(), cf_np[k].ravel())[0, 1])
            delta_p = float(p_cf_np[k] - p_orig_np[k])
            crossed = (p_cf_np[k] >= cross_threshold) if direction == "pos" else (p_cf_np[k] <= cross_threshold)
            hifi_valid = bool(crossed and (corr_val >= args.min_corr))

            qual_logs.append({
                "sample_idx": s_idx,
                "y_true": yt,
                "p_orig": float(p_orig_np[k]),
                "p_cf": float(p_cf_np[k]),
                "delta_p": delta_p,
                "rmse_mV": rmse_mv,
                "corr": corr_val,
                "best_step": int(best_steps_np[k]),
                "crossed_threshold": bool(crossed),
                "hifi_valid": hifi_valid,
            })

            if hifi_valid and len(orig_rpeaks) >= 4:
                score = abs(delta_p) * corr_val
                candidate_cases.append((score, {
                    "sample_idx": s_idx,
                    "y_true": yt,
                    "p_orig": float(p_orig_np[k]),
                    "p_cf": float(p_cf_np[k]),
                    "corr": corr_val,
                    "rmse_mV": rmse_mv,
                    "ecg_orig": orig_np[k].copy(),
                    "ecg_cf": cf_np[k].copy(),
                    "rpeaks": orig_rpeaks.copy(),
                    "delta_st_ii": float(f_c["Anchor_ST_II_mV"] - f_o["Anchor_ST_II_mV"])
                    if (np.isfinite(f_c["Anchor_ST_II_mV"]) and np.isfinite(f_o["Anchor_ST_II_mV"])) else np.nan,
                    "delta_st_v5": float(f_c["Anchor_ST_V5_mV"] - f_o["Anchor_ST_V5_mV"])
                    if (np.isfinite(f_c["Anchor_ST_V5_mV"]) and np.isfinite(f_o["Anchor_ST_V5_mV"])) else np.nan,
                }))
                candidate_cases.sort(key=lambda x: x[0], reverse=True)
                candidate_cases = candidate_cases[:12]

        elapsed = time.time() - t0
        print(
            f"  Batch {b_i+1:02d}/{n_batches:02d} ({elapsed:5.1f}s) | "
            f"Mean P: {p_orig_np.mean():.4f} → {p_cf_np.mean():.4f} | "
            f"Avg BestStep: {best_steps_np.mean():.1f}"
        )

    del mm
    top_cases = [c for _, c in candidate_cases[:6]]
    return pd.DataFrame(rows_orig), pd.DataFrame(rows_cf), pd.DataFrame(qual_logs), top_cases


# ==========================================
# 8. 主執行流程
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="GCX v2 (Publication-Ready): Task 06 Cardiac Arrest")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="使用之折數")
    parser.add_argument("--n_pos_controls", type=int, default=240, help="Cohort A (Positive CF) 低風險陰性對照樣本數")
    parser.add_argument("--pos_max_orig_p", type=float, default=0.015, help="Cohort A 原始風險上限 (預設 0.015)")
    parser.add_argument("--pos_target_prob", type=float, default=0.12, help="Cohort A 目標推升機率 (跨紅線且遠離 0.21 天花板)")
    parser.add_argument("--neg_min_orig_p", type=float, default=-1.0, help="Cohort B 原始風險下限 (-1 表示自動採用 Youden 黃線)")
    parser.add_argument("--neg_target_prob", type=float, default=0.005, help="Cohort B 目標壓低機率 (安全區)")
    parser.add_argument("--n_neg_max", type=int, default=0, help="Cohort B 上限筆數 (0 表示納入全部符合條件之 y=1 個案)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.008)
    parser.add_argument("--max_freq_hz", type=float, default=18.0)
    parser.add_argument("--w_l1", type=float, default=0.30)
    parser.add_argument("--w_l2", type=float, default=1.80)
    parser.add_argument("--w_tv", type=float, default=5.00)
    parser.add_argument("--w_manifold", type=float, default=1.00)
    parser.add_argument("--max_amp_mv", type=float, default=0.65)
    parser.add_argument("--polish_patience", type=int, default=18)
    parser.add_argument("--min_corr", type=float, default=0.92, help="高保真敏感度分析之 Pearson r 門檻")
    parser.add_argument("--ecg_only", action="store_true", help="表格歸零之純 ECG 對照實驗")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 使用 Apple Silicon MPS (FP32 可微分模式)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("🚀 使用 NVIDIA CUDA")
    else:
        device = torch.device("cpu")
        print("⚠️ 使用 CPU")

    bundle = load_v43_ensemble_and_test_data(args.folds, device)
    Y_test = bundle["Y_test"]
    p_all = bundle["test_probs_cal"][:, CARDIAC_ARREST_IDX]
    y_ca = Y_test[:, CARDIAC_ARREST_IDX]
    youden_th = bundle["youden_th"]
    redline_th = bundle["redline_th"]

    out_dir = bundle["save_dir"] / ("gcx_v2_task06_ecg_only" if args.ecg_only else "gcx_v2_task06_multimodal")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 建立非對稱分層隊列
    rng = np.random.default_rng(args.seed)
    valid_idx = np.where(~np.isnan(y_ca) & np.isfinite(p_all))[0]

    neg_pool = valid_idx[(y_ca[valid_idx] == 0) & (p_all[valid_idx] <= args.pos_max_orig_p)]
    if len(neg_pool) < args.n_pos_controls:
        all_neg = valid_idx[y_ca[valid_idx] == 0]
        neg_pool = all_neg[np.argsort(p_all[all_neg])[:args.n_pos_controls]]
        cohort_pos_idx = np.sort(neg_pool)
    else:
        cohort_pos_idx = np.sort(rng.choice(neg_pool, size=args.n_pos_controls, replace=False))

    neg_min_p = youden_th if args.neg_min_orig_p < 0 else args.neg_min_orig_p
    pos_pool = valid_idx[(y_ca[valid_idx] == 1) & (p_all[valid_idx] >= neg_min_p)]
    if len(pos_pool) < 20:
        pos_pool = valid_idx[y_ca[valid_idx] == 1]
    if args.n_neg_max > 0 and len(pos_pool) > args.n_neg_max:
        cohort_neg_idx = np.sort(rng.choice(pos_pool, size=args.n_neg_max, replace=False))
    else:
        cohort_neg_idx = np.sort(pos_pool)

    pos_target_p = max(args.pos_target_prob, min(redline_th * 1.15, 0.14))
    neg_target_p = min(args.neg_target_prob, youden_th * 0.5)

    print(
        f"📊 [GCX v2 非對稱隊列]\n"
        f"  • Cohort A (Positive CF | 低風險陰性對照 y=0): N={len(cohort_pos_idx)}, "
        f"Median p_orig={np.median(p_all[cohort_pos_idx]):.4f} → Target ≥ {pos_target_p:.4f} (紅線={redline_th:.4f})\n"
        f"  • Cohort B (Negative CF | 高風險真陽性 y=1):   N={len(cohort_neg_idx)}, "
        f"Median p_orig={np.median(p_all[cohort_neg_idx]):.4f} → Target ≤ {neg_target_p:.4f} (黃線={youden_th:.4f})\n"
        f"  • 頻帶與正則: 0.5–{args.max_freq_hz:.1f} Hz | w_l1={args.w_l1}, w_l2={args.w_l2}, "
        f"w_tv={args.w_tv}, w_manifold={args.w_manifold}, lr={args.lr}"
    )

    # 2. 前向一致性快速自檢
    mm_chk = np.load(str(bundle["memmap_path"]), mmap_mode="r")
    tr_chk = (mm_chk.shape[1] == 5000)
    chk_ids = cohort_neg_idx[:4]
    arr_chk = np.array(mm_chk[bundle["df_test"]["npy_index"].values[chk_ids]], dtype=np.float32)
    del mm_chk
    if tr_chk:
        arr_chk = arr_chk.transpose(0, 2, 1)
    ecg_chk = torch.from_numpy(arr_chk).to(device)
    ft0 = bundle["fold_tab_data"][0]
    d_c = torch.tensor(ft0["demo_cont"][chk_ids], dtype=torch.float32, device=device)
    c_k = torch.tensor(ft0["clin_cat"][chk_ids], dtype=torch.long, device=device)
    c_c = torch.tensor(ft0["clin_cont"][chk_ids], dtype=torch.float32, device=device)
    with torch.no_grad():
        m0 = bundle["models"][0]
        lg_orig = m0(ecg_chk, d_c, c_k, c_c)
        lg_diff, _, _ = forward_differentiable_from_filtered_ecg(m0, m0.frontend_filter(ecg_chk), d_c, c_k, c_c)
        print(f"🔎 可微分前向封裝自檢 | Max |Logit_orig - Logit_diff| = {(lg_orig - lg_diff).abs().max().item():.5f}")

    # 3. 執行 Cohort A (Positive CF) 與 Cohort B (Negative CF)
    df_pos_orig, df_pos_cf, df_q_pos, top_pos_cases = run_cohort_gcx(
        cohort_indices=cohort_pos_idx,
        direction="pos",
        target_prob=pos_target_p,
        cross_threshold=redline_th,
        bundle=bundle,
        args=args,
        device=device,
    )
    df_neg_orig, df_neg_cf, df_q_neg, top_neg_cases = run_cohort_gcx(
        cohort_indices=cohort_neg_idx,
        direction="neg",
        target_prob=neg_target_p,
        cross_threshold=youden_th,
        bundle=bundle,
        args=args,
        device=device,
    )

    # 4. 儲存原始與反事實特徵及品質表
    df_q_pos.to_csv(out_dir / "gcx_v2_quality_cohortA_posCF.csv", index=False)
    df_q_neg.to_csv(out_dir / "gcx_v2_quality_cohortB_negCF.csv", index=False)
    df_pos_orig.to_csv(out_dir / "gcx_v2_features_cohortA_orig.csv", index=False)
    df_pos_cf.to_csv(out_dir / "gcx_v2_features_cohortA_posCF.csv", index=False)
    df_neg_orig.to_csv(out_dir / "gcx_v2_features_cohortB_orig.csv", index=False)
    df_neg_cf.to_csv(out_dir / "gcx_v2_features_cohortB_negCF.csv", index=False)

    # 5. 全隊列 vs 高保真有效子集 敏感度統計檢定
    stats_pos_full = run_paired_population_stats(df_pos_orig, df_pos_cf, "CohortA_PosCF", "Full")
    stats_neg_full = run_paired_population_stats(df_neg_orig, df_neg_cf, "CohortB_NegCF", "Full")

    mask_pos_hifi = df_q_pos["hifi_valid"].values
    mask_neg_hifi = df_q_neg["hifi_valid"].values
    stats_pos_hifi = run_paired_population_stats(df_pos_orig, df_pos_cf, "CohortA_PosCF", f"HiFi_r>={args.min_corr}", mask_pos_hifi)
    stats_neg_hifi = run_paired_population_stats(df_neg_orig, df_neg_cf, "CohortB_NegCF", f"HiFi_r>={args.min_corr}", mask_neg_hifi)

    pd.concat([stats_pos_full, stats_neg_full], ignore_index=True).to_csv(out_dir / "gcx_v2_stats_full_cohort.csv", index=False)
    pd.concat([stats_pos_hifi, stats_neg_hifi], ignore_index=True).to_csv(out_dir / "gcx_v2_stats_hifi_valid.csv", index=False)

    bi_full = build_bidirectional_summary(stats_pos_full, stats_neg_full)
    bi_hifi = build_bidirectional_summary(stats_pos_hifi, stats_neg_hifi)
    bi_full.to_csv(out_dir / "gcx_v2_bidirectional_summary_full.csv", index=False)
    bi_hifi.to_csv(out_dir / "gcx_v2_bidirectional_summary_hifi.csv", index=False)

    # 6. 輸出高解析度圖表
    for i, c in enumerate(top_pos_cases):
        plot_representative_case_v2(c, "pos", out_dir / f"gcx_v2_cohortA_posCF_case_{i+1:02d}_sample_{c['sample_idx']}.png")
    for i, c in enumerate(top_neg_cases):
        plot_representative_case_v2(c, "neg", out_dir / f"gcx_v2_cohortB_negCF_case_{i+1:02d}_sample_{c['sample_idx']}.png")

    plot_population_effect_sizes_v2(bi_full, bi_hifi, out_dir / "gcx_v2_population_effect_sizes.png")
    plot_quality_audit_v2(df_q_pos, df_q_neg, redline_th, youden_th, out_dir / "gcx_v2_quality_audit.png")

    # 7. 終端機列印論文核心摘要
    print("\n================ GCX v2 生成品質總結 (Task 06: Cardiac Arrest) ================")
    print(
        f"• Cohort A (PosCF, N={len(df_q_pos)}): 跨紅線成功率={100*df_q_pos['crossed_threshold'].mean():.1f}% | "
        f"HiFi有效率(r≥{args.min_corr})={100*df_q_pos['hifi_valid'].mean():.1f}% ({int(mask_pos_hifi.sum())}/{len(df_q_pos)}) | "
        f"Median P: {df_q_pos['p_orig'].median():.4f} → {df_q_pos['p_cf'].median():.4f} | "
        f"Median r={df_q_pos['corr'].median():.4f} | Median RMSE={df_q_pos['rmse_mV'].median():.4f} mV"
    )
    print(
        f"• Cohort B (NegCF, N={len(df_q_neg)}): 跨黃線成功率={100*df_q_neg['crossed_threshold'].mean():.1f}% | "
        f"HiFi有效率(r≥{args.min_corr})={100*df_q_neg['hifi_valid'].mean():.1f}% ({int(mask_neg_hifi.sum())}/{len(df_q_neg)}) | "
        f"Median P: {df_q_neg['p_orig'].median():.4f} → {df_q_neg['p_cf'].median():.4f} | "
        f"Median r={df_q_neg['corr'].median():.4f} | Median RMSE={df_q_neg['rmse_mV'].median():.4f} mV"
    )

    show_bi = [
        "feature", "delta_median_pos", "rank_biserial_r_pos", "sig_pos",
        "delta_median_neg", "rank_biserial_r_neg", "sig_neg", "bidirectional_mirror"
    ]
    print("\n================ 雙向鏡像群體統計摘要 — 全隊列 (Full Cohort) ================")
    print(bi_full[show_bi].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n================ 雙向鏡像群體統計摘要 — 高保真有效子集 (r >= {args.min_corr}) ================")
    print(bi_hifi[show_bi].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n🎉 GCX v2 全部統計表與高解析度論文圖表已輸出至: {out_dir}")


if __name__ == "__main__":
    main()