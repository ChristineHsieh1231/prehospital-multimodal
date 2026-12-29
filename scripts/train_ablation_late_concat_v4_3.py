# ==========================================
# 檔名: train_ablation_late_concat_v4_3.py
# 用途: v4.3 同基準單變因架構消融實驗 — 參數對齊 Late Concatenation Fusion (256→768→128)
# 設計原則 (100% 複用 train_atten_film_1DAE_v4_3.py，嚴格單一變因控制):
#   - 保持完全相同：
#       1. train_val_df_v3_trauma.pkl / test_df_v3_trauma.pkl 與 5-Fold StratifiedGroupKFold (seed=42)
#       2. 凍結前端 GPUZeroPhaseFilter + 同一顆 QRS-Gated DAE v2 權重 (SHA256 核對) + 導程物理驗算
#       3. 完全相同之 ECG 編碼器 (ResSE + MultiScaleDilated + 2L-Transformer + RobustQuantileAttnPool + 24d Amp)
#       4. 完全相同之臨床表格編碼器 (cat_emb_init_std=0.20 + 低頻門控 PLR + Modality Dropout 0.25 + 無 *_nan 旗標)
#       5. 完全相同之延遲對抗去偏誤、Asymmetric Focal Loss、EMA、Epoch 1 鞍點守衛、Logit 校準與機率空間集成
#   - 唯一架構變因 (預設嚴格參數對齊，排除「參數較多所以贏」之質疑):
#       移除 Cross-Attention (66,048) + attn_norm (256) + Bounded FiLM (99,328) + fusion_mlp (132,224) + clin_skip_gate (128)
#       [合計 297,984 融合層參數]
#       替換為同深度 2 層晚期串接 MLP: 256 → 768 → 128 [合計 297,600 融合層參數，僅差 -384 / -0.13%]
#       (若欲比較原輕量級 256→256→128 [99,456 參數]，可加 --param-mode light 隔離輸出)
#   - 輸出隔離於 data/saved_models_ablation_late_concat_v4_3/，絕不覆蓋 v4.3 正式權重。
#   - 訓練完成後自動執行完整三切片 + 模態補償控制 + 4 模型總覽 (1,000 次配對 Bootstrap + BH-FDR):
#       - Slice 1 [Full Test R0, N=25,896]        : ROC-AUC / PR-AUC / ECE / Pred/True / DCA NB/1k / 24h 複合
#       - Slice 2 [Complete All-6 Vitals, n≈14.4k]: 無 MNAR 捷徑乾淨對照 (檢驗 T06 排序與反捷徑權衡)
#       - Slice 3 [R2 No-Vitals, N=25,896]        : 同時回報「未校正」與「單參數固定 T OOF 截距校正」公平對比
#       - Modality Controls [R3 / R4 / R5]        : 純 ECG (R3)、打亂 ECG 淨增益 (R0−R4, R2−R5)
#       - 自動整合 baselines/ 下之 XGBoost CSV 產出 4 模型三切片總覽表與兩張 300 DPI Morandi 論文圖
# 常用執行指令:
#   python train_ablation_late_concat_v4_3.py                   # 預設參數對齊版 5-Fold 訓練＋完整評估
#   python train_ablation_late_concat_v4_3.py --eval-only       # 僅針對既有 5 折權重／meta 重算評估與繪圖
#   python train_ablation_late_concat_v4_3.py --param-mode light # 選跑輕量級 256→256→128 (另存獨立資料夾)
# ==========================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gc
import json
import math
import time
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

import train_atten_film_1DAE_v4_3 as base_v43

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = [
    "PingFang TC", "Heiti TC", "Arial Unicode MS",
    "Noto Sans CJK TC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

PRIMARY_VITAL_PREFIXES = (
    "vitals_temperature", "vitals_heartrate", "vitals_resprate",
    "vitals_o2sat", "vitals_sbp", "vitals_dbp",
)
R2_MASK_PREFIXES = PRIMARY_VITAL_PREFIXES + ("derived_",)

TASK_SHORT_EN = [
    "T01 Hypoxemia", "T02 ECMO", "T03 Vasopressors", "T04 Inotropes",
    "T05 Mech. Vent.", "T06 Cardiac Arrest", "T07 ICU 24h", "T08 ICU Stay",
    "T09 Mort 1d", "T10 Mort 7d", "T11 Mort 28d", "T12 Mort 90d",
    "T13 Mort 180d", "T14 Mort 365d", "T15 In-Hosp Mort",
]

RARE_PR_AUC_TASK_INDICES = [0, 1, 2, 3, 5, 8, 14]
ACUTE_COMPOSITE_INDICES = [0, 1, 2, 3, 4, 5, 6, 8]
ACUTE_CRITICAL_MASK_INDICES = [6, 8]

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
COLOR_GRAY = "#7A8B99"


class LateConcatPrehospitalNetV43(base_v43.DebiasedPrehospitalCrossAttnNetV41):
    def __init__(self, *args, param_mode: str = "matched", **kwargs):
        self.param_mode = str(param_mode)
        super().__init__(*args, **kwargs)
        d_model = int(kwargs.get("d_model", 128))
        dropout = float(kwargs.get("dropout", 0.30))

        del self.cross_attn
        del self.attn_norm
        del self.film_generator
        del self.fusion_mlp
        del self.clin_skip_gate

        hidden_dim = (d_model * 6) if self.param_mode == "matched" else (d_model * 2)
        self.late_concat_mlp = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(
        self,
        ecg_raw: torch.Tensor,
        x_demo_cont: torch.Tensor,
        x_clin_cat: torch.Tensor,
        x_clin_cont: torch.Tensor,
        grl_lambda: float = 0.0,
        return_rep: bool = False,
        force_pure_ecg: bool = False,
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

        if force_pure_ecg:
            h_clin = torch.zeros_like(h_ecg_global)
        else:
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

            if self.training and self.modality_dropout > 0.0:
                mod_keep = (torch.rand(h_clin.size(0), 1, device=h_clin.device) > self.modality_dropout).float()
                h_clin = h_clin * mod_keep

        h_fused = self.late_concat_mlp(torch.cat([h_ecg_global, h_clin], dim=-1))

        logits = torch.cat([
            self.head_acute(h_fused),
            self.head_icu(h_fused),
            self.head_mortality(h_fused),
        ], dim=-1)

        if self.training:
            h_rev = base_v43.grad_reverse(h_fused, lambd=grl_lambda)
            adv_cat_logits = [head(h_rev) for head in self.adv_demo_cat_heads]
            adv_age_pred = self.adv_demo_age_head(h_rev) if self.adv_demo_age_head is not None else None
            return logits, h_fused, adv_cat_logits, adv_age_pred

        if return_rep:
            return logits, h_fused
        return logits


def count_module_params(mod: nn.Module, trainable_only: bool = True) -> int:
    return int(sum(p.numel() for p in mod.parameters() if (not trainable_only or p.requires_grad)))


def summarize_fusion_param_parity(model_lc: LateConcatPrehospitalNetV43, model_kwargs: dict) -> dict:
    tmp_v43 = base_v43.DebiasedPrehospitalCrossAttnNetV41(**model_kwargs)
    v43_fusion = (
        count_module_params(tmp_v43.cross_attn)
        + count_module_params(tmp_v43.attn_norm)
        + count_module_params(tmp_v43.film_generator)
        + count_module_params(tmp_v43.fusion_mlp)
        + int(tmp_v43.clin_skip_gate.numel())
    )
    lc_fusion = count_module_params(model_lc.late_concat_mlp)
    v43_total_tr = count_module_params(tmp_v43, trainable_only=True)
    lc_total_tr = count_module_params(model_lc, trainable_only=True)
    del tmp_v43
    return {
        "v43_fusion_params": v43_fusion,
        "lc_fusion_params": lc_fusion,
        "fusion_diff": lc_fusion - v43_fusion,
        "fusion_diff_pct": 100.0 * (lc_fusion - v43_fusion) / max(v43_fusion, 1),
        "v43_total_trainable": v43_total_tr,
        "lc_total_trainable": lc_total_tr,
    }


def apply_fold_scaler(mat: np.ndarray, medians: np.ndarray, means: np.ndarray, stds: np.ndarray, scale_first_k: int, clip_v: float) -> np.ndarray:
    if mat.shape[1] == 0:
        return mat.copy().astype(np.float32)
    out = mat.copy().astype(np.float32)
    k = min(int(scale_first_k), out.shape[1])
    if k > 0:
        sub = out[:, :k]
        nan_mask = np.isnan(sub)
        if np.any(nan_mask):
            sub[nan_mask] = np.take(medians[:k], np.where(nan_mask)[1])
        out[:, :k] = np.clip((sub - means[:k]) / stds[:k], -clip_v, clip_v)
    if out.shape[1] > k:
        out[:, k:] = np.nan_to_num(out[:, k:], nan=0.0)
    return out


def make_deranged_permutation(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    if n > 1:
        same = np.where(perm == np.arange(n))[0]
        for idx in same:
            swap_j = (idx + 1) % n
            perm[idx], perm[swap_j] = perm[swap_j], perm[idx]
    return perm


@torch.no_grad()
def evaluate_logits_custom(model, dataloader, device, force_pure_ecg: bool = False):
    model.eval()
    all_logits = []
    for ecg, _, x_d_cont, x_c_cat, x_c_cont, _ in dataloader:
        ecg = ecg.to(device, non_blocking=True)
        x_d_cont = x_d_cont.to(device, non_blocking=True)
        x_c_cat = x_c_cat.to(device, non_blocking=True)
        x_c_cont = x_c_cont.to(device, non_blocking=True)
        logits = model(ecg, x_d_cont, x_c_cat, x_c_cont, grl_lambda=0.0, force_pure_ecg=force_pure_ecg)
        all_logits.append(logits.float().cpu().numpy())
    return np.vstack(all_logits).astype(np.float32)


def fit_intercept_only_fixed_t(y_true: np.ndarray, raw_logits_r2: np.ndarray, fixed_temps: np.ndarray, base_biases: np.ndarray) -> tuple:
    n_tasks = raw_logits_r2.shape[1]
    new_biases = base_biases.copy().astype(np.float32)
    delta_b = np.zeros(n_tasks, dtype=np.float32)
    for t in range(n_tasks):
        mask = ~np.isnan(y_true[:, t]) & np.isfinite(raw_logits_r2[:, t])
        if np.sum(mask) < 30 or len(np.unique(y_true[mask, t])) < 2:
            continue
        yt = (y_true[mask, t] > 0.5).astype(np.float64)
        scaled_lg = raw_logits_r2[mask, t].astype(np.float64) / float(fixed_temps[t])
        b0 = float(base_biases[t])

        def nll_obj(b_arr):
            b = float(b_arr[0])
            s = scaled_lg + b
            loss = np.maximum(s, 0.0) - s * yt + np.log1p(np.exp(-np.abs(s)))
            return float(np.mean(loss)) + 1e-6 * ((b - b0) ** 2)

        res = minimize(nll_obj, x0=[b0], method="BFGS")
        b_hat = float(np.clip(res.x[0], -8.0, 5.0))
        new_biases[t] = b_hat
        delta_b[t] = b_hat - b0
    return new_biases, delta_b


def compute_composite_binary_label(Y_mat: np.ndarray) -> np.ndarray:
    sub = Y_mat[:, ACUTE_COMPOSITE_INDICES]
    all_nan = np.all(np.isnan(sub), axis=-1)
    any_pos = np.any(sub == 1, axis=-1)
    crit_nan = np.any(np.isnan(Y_mat[:, ACUTE_CRITICAL_MASK_INDICES]), axis=-1)
    indet = all_nan | ((~any_pos) & crit_nan)
    return np.where(indet, np.nan, any_pos.astype(np.float32)).astype(np.float32)


def fit_composite_params(y_tv_comp: np.ndarray, oof_probs: np.ndarray) -> tuple:
    sub = np.clip(oof_probs[:, ACUTE_COMPOSITE_INDICES].astype(np.float64), 1e-6, 1.0 - 1e-6)
    ru = np.clip(1.0 - np.prod(1.0 - sub, axis=-1), 1e-6, 1.0 - 1e-6)
    m = ~np.isnan(y_tv_comp) & np.isfinite(ru)
    if np.sum(m) < 50 or len(np.unique(y_tv_comp[m])) < 2:
        return 1.0, 0.0
    yt = (y_tv_comp[m] > 0.5).astype(np.float64)
    lg = np.log(ru[m] / (1.0 - ru[m]))
    prev = float(np.clip(np.mean(yt), 1e-5, 1.0 - 1e-5))
    init_p = float(np.clip(np.mean(ru[m]), 1e-5, 1.0 - 1e-5))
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
    return base_v43.sigmoid_np(lg / float(temp) + float(bias)).astype(np.float32)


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


def dca_metrics(y_true: np.ndarray, probs: np.ndarray, pt: float) -> tuple:
    m = ~np.isnan(y_true) & np.isfinite(probs)
    yt = (y_true[m] > 0.5).astype(np.int32)
    yp = probs[m]
    if len(yt) == 0:
        return float("nan"), 0
    pred = yp >= pt
    tp = float(np.sum(pred & (yt == 1)))
    fp = float(np.sum(pred & (yt == 0)))
    odds = pt / (1.0 - pt)
    return float(1000.0 * ((tp / len(yt)) - (fp / len(yt)) * odds)), int(round(fp))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    adj = np.minimum.accumulate((pv[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_v = np.empty(m, dtype=np.float64)
    out_v[order] = adj
    q[valid] = out_v
    return q


def paired_bootstrap_diff(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    mask = ~np.isnan(y_true) & np.isfinite(prob_a) & np.isfinite(prob_b)
    yt = (y_true[mask] > 0.5).astype(np.int32)
    pa, pb = prob_a[mask].astype(np.float64), prob_b[mask].astype(np.float64)
    if len(np.unique(yt)) < 2:
        return {k: float("nan") for k in ("d_auc", "d_auc_lo", "d_auc_hi", "p_auc", "d_ap", "d_ap_lo", "d_ap_hi", "p_ap")}
    obs_d_auc = float(roc_auc_score(yt, pa) - roc_auc_score(yt, pb))
    obs_d_ap = float(average_precision_score(yt, pa) - average_precision_score(yt, pb))
    rng = np.random.default_rng(seed)
    pos_i, neg_i = np.where(yt == 1)[0], np.where(yt == 0)[0]
    n_pos, n_neg = len(pos_i), len(neg_i)
    b_auc = np.empty(n_boot, dtype=np.float64)
    b_ap = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_i, n_pos, replace=True), rng.choice(neg_i, n_neg, replace=True)])
        yb = yt[idx]
        b_auc[b] = roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx])
        b_ap[b] = average_precision_score(yb, pa[idx]) - average_precision_score(yb, pb[idx])
    p_auc = float(min(1.0, 2.0 * min((np.sum(b_auc <= 0.0) + 1) / (n_boot + 1), (np.sum(b_auc >= 0.0) + 1) / (n_boot + 1))))
    p_ap = float(min(1.0, 2.0 * min((np.sum(b_ap <= 0.0) + 1) / (n_boot + 1), (np.sum(b_ap >= 0.0) + 1) / (n_boot + 1))))
    return {
        "d_auc": obs_d_auc, "d_auc_lo": float(np.percentile(b_auc, 2.5)), "d_auc_hi": float(np.percentile(b_auc, 97.5)), "p_auc": p_auc,
        "d_ap": obs_d_ap, "d_ap_lo": float(np.percentile(b_ap, 2.5)), "d_ap_hi": float(np.percentile(b_ap, 97.5)), "p_ap": p_ap,
    }


def evaluate_ablation_slice(
    slice_name: str,
    Y_eval: np.ndarray,
    y_comp_eval: np.ndarray,
    p_lc: np.ndarray,
    p_v43: np.ndarray,
    pc_lc: np.ndarray,
    pc_v43: np.ndarray,
    n_boot: int = 1000,
    seed_offset: int = 0,
    p_lc_uncal: np.ndarray = None,
    p_lc_r0: np.ndarray = None,
    p_v43_r0: np.ndarray = None,
    p_lc_r4: np.ndarray = None,
    p_lc_r5: np.ndarray = None,
) -> pd.DataFrame:
    rows = []
    num_tasks = Y_eval.shape[1]
    for t_i in range(num_tasks):
        yt = Y_eval[:, t_i]
        m = ~np.isnan(yt)
        n_val, n_pos = int(np.sum(m)), int(np.sum(yt[m] > 0.5))
        ok = (n_val > 0 and n_pos > 0 and n_pos < n_val)
        pt_red = 1.0 / TASK_DCA_RED_NNA[t_i]

        def _m(arr):
            if arr is None or not ok:
                return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), 0
            nb, fp = dca_metrics(yt, arr[:, t_i], pt_red)
            return (
                float(roc_auc_score(yt[m], arr[m, t_i])),
                float(average_precision_score(yt[m], arr[m, t_i])),
                compute_adaptive_ece(yt, arr[:, t_i]),
                compute_pred_true_ratio(yt, arr[:, t_i]),
                nb, fp,
            )

        a_lc, ap_lc, ece_lc, pt_lc, nb_lc, fp_lc = _m(p_lc)
        a_v4, ap_v4, ece_v4, pt_v4, nb_v4, fp_v4 = _m(p_v43)

        row = {
            "slice": slice_name, "row_type": "TASK",
            "task_id": f"Task_{t_i+1:02d}", "task_name": base_v43.TASK_NAMES[t_i], "label_en": TASK_SHORT_EN[t_i],
            "n_valid_test": n_val, "n_pos_test": n_pos, "prev_pct": 100.0 * n_pos / max(n_val, 1),
            "lc_auc": a_lc, "lc_ap": ap_lc, "lc_ece": ece_lc, "lc_pred_true": pt_lc, "lc_dca_nb1k": nb_lc, "lc_dca_fp": fp_lc,
            "v43_auc": a_v4, "v43_ap": ap_v4, "v43_ece": ece_v4, "v43_pred_true": pt_v4, "v43_dca_nb1k": nb_v4, "v43_dca_fp": fp_v4,
        }
        if p_lc_uncal is not None and ok:
            _, _, ece_u, pt_u, nb_u, fp_u = _m(p_lc_uncal)
            row.update({"lc_uncal_ece": ece_u, "lc_uncal_pred_true": pt_u, "lc_uncal_dca_nb1k": nb_u, "lc_uncal_dca_fp": fp_u})
        if p_lc_r0 is not None and ok:
            row["lc_auc_drop"] = a_lc - float(roc_auc_score(yt[m], p_lc_r0[m, t_i]))
        if p_v43_r0 is not None and p_v43 is not None and ok:
            row["v43_auc_drop"] = a_v4 - float(roc_auc_score(yt[m], p_v43_r0[m, t_i]))
        if p_lc_r4 is not None and ok:
            row["lc_delta_ecg_full"] = a_lc - float(roc_auc_score(yt[m], p_lc_r4[m, t_i]))
        if p_lc_r5 is not None and ok:
            row["lc_delta_ecg_novitals"] = a_lc - float(roc_auc_score(yt[m], p_lc_r5[m, t_i]))

        if p_v43 is not None and ok:
            bt = paired_bootstrap_diff(yt, p_v43[:, t_i], p_lc[:, t_i], n_boot=n_boot, seed=42 + seed_offset + t_i)
            row.update({
                "delta_auc_v43_minus_lc": bt["d_auc"], "delta_auc_ci_lo": bt["d_auc_lo"], "delta_auc_ci_hi": bt["d_auc_hi"], "p_auc": bt["p_auc"],
                "delta_ap_v43_minus_lc": bt["d_ap"], "delta_ap_ci_lo": bt["d_ap_lo"], "delta_ap_ci_hi": bt["d_ap_hi"], "p_ap": bt["p_ap"],
            })
        else:
            for k in ("delta_auc_v43_minus_lc", "delta_auc_ci_lo", "delta_auc_ci_hi", "p_auc",
                      "delta_ap_v43_minus_lc", "delta_ap_ci_lo", "delta_ap_ci_hi", "p_ap"):
                row[k] = float("nan")
        rows.append(row)

    df_t = pd.DataFrame(rows)
    df_t["fdr_q_auc"] = bh_fdr(df_t["p_auc"].values)
    df_t["fdr_q_ap"] = bh_fdr(df_t["p_ap"].values)

    macro = {
        "slice": slice_name, "row_type": "MACRO", "task_id": "MACRO",
        "task_name": "macro_mean_15_tasks", "label_en": "MACRO MEAN (15 Tasks)",
        "n_valid_test": int(len(Y_eval)), "n_pos_test": int(df_t["n_pos_test"].sum()), "prev_pct": float(df_t["prev_pct"].mean()),
    }
    mean_cols = [
        "lc_auc", "lc_ap", "lc_ece", "lc_pred_true", "lc_dca_nb1k",
        "v43_auc", "v43_ap", "v43_ece", "v43_pred_true", "v43_dca_nb1k",
        "delta_auc_v43_minus_lc", "delta_ap_v43_minus_lc",
    ]
    for oc in ("lc_uncal_ece", "lc_uncal_pred_true", "lc_uncal_dca_nb1k",
               "lc_auc_drop", "v43_auc_drop", "lc_delta_ecg_full", "lc_delta_ecg_novitals"):
        if oc in df_t.columns:
            mean_cols.append(oc)
    for col in mean_cols:
        macro[col] = float(df_t[col].mean())
    for fc in ("lc_dca_fp", "v43_dca_fp", "lc_uncal_dca_fp"):
        if fc in df_t.columns:
            macro[fc] = int(df_t[fc].sum())

    mc = ~np.isnan(y_comp_eval)
    n_cv, n_cp = int(np.sum(mc)), int(np.sum(y_comp_eval[mc] > 0.5))
    c_ok = (n_cv > 0 and n_cp > 0 and n_cp < n_cv)

    def _cm(arr):
        if arr is None or not c_ok:
            return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), 0
        nb, fp = dca_metrics(y_comp_eval, arr, 1.0 / 3.0)
        return (
            float(roc_auc_score(y_comp_eval[mc], arr[mc])),
            float(average_precision_score(y_comp_eval[mc], arr[mc])),
            compute_adaptive_ece(y_comp_eval, arr),
            compute_pred_true_ratio(y_comp_eval, arr),
            nb, fp,
        )

    ca_lc, cap_lc, ce_lc, cr_lc, cnb_lc, cfp_lc = _cm(pc_lc)
    ca_v4, cap_v4, ce_v4, cr_v4, cnb_v4, cfp_v4 = _cm(pc_v43)
    comp = {
        "slice": slice_name, "row_type": "COMP24H", "task_id": "COMP_24H",
        "task_name": "composite_24h_core_acute", "label_en": "24h Core Composite (8)",
        "n_valid_test": n_cv, "n_pos_test": n_cp, "prev_pct": 100.0 * n_cp / max(n_cv, 1),
        "lc_auc": ca_lc, "lc_ap": cap_lc, "lc_ece": ce_lc, "lc_pred_true": cr_lc, "lc_dca_nb1k": cnb_lc, "lc_dca_fp": cfp_lc,
        "v43_auc": ca_v4, "v43_ap": cap_v4, "v43_ece": ce_v4, "v43_pred_true": cr_v4, "v43_dca_nb1k": cnb_v4, "v43_dca_fp": cfp_v4,
    }
    if pc_v43 is not None and c_ok:
        bc = paired_bootstrap_diff(y_comp_eval, pc_v43, pc_lc, n_boot=n_boot, seed=42 + seed_offset + 901)
        comp.update({
            "delta_auc_v43_minus_lc": bc["d_auc"], "delta_auc_ci_lo": bc["d_auc_lo"], "delta_auc_ci_hi": bc["d_auc_hi"],
            "p_auc": bc["p_auc"], "fdr_q_auc": bc["p_auc"],
            "delta_ap_v43_minus_lc": bc["d_ap"], "delta_ap_ci_lo": bc["d_ap_lo"], "delta_ap_ci_hi": bc["d_ap_hi"],
            "p_ap": bc["p_ap"], "fdr_q_ap": bc["p_ap"],
        })

    return pd.concat([df_t, pd.DataFrame([macro, comp])], ignore_index=True)


def plot_ablation_three_slices_summary(
    df_s1: pd.DataFrame,
    df_s2: pd.DataFrame,
    df_s3: pd.DataFrame,
    out_png: Path,
    n_full: int,
    n_complete: int,
    param_info: dict,
    xgb_ov_df: pd.DataFrame = None,
    v43_r2_ecg_comp: float = np.nan,
):
    def _g(df, tid, col):
        sub = df.loc[df["task_id"] == tid, col]
        return float(sub.iloc[0]) if (len(sub) > 0 and np.isfinite(sub.iloc[0])) else np.nan

    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(17.6, 6.0),
        gridspec_kw={"width_ratios": [1.22, 1.15, 1.02], "wspace": 0.25},
        facecolor="white",
    )

    x_sl = np.arange(3)
    sl_labels = [
        f"Slice 1: Full Test\n(R0, N={n_full:,})",
        f"Slice 2: Complete Vitals\n(Clean, n={n_complete:,})",
        f"Slice 3: No-Vitals Stress\n(R2 + OOF Recal, N={n_full:,})",
    ]
    has_xgb = (xgb_ov_df is not None and len(xgb_ov_df) >= 3)

    lc_mac = [_g(df_s1, "MACRO", "lc_auc"), _g(df_s2, "MACRO", "lc_auc"), _g(df_s3, "MACRO", "lc_auc")]
    v4_mac = [_g(df_s1, "MACRO", "v43_auc"), _g(df_s2, "MACRO", "v43_auc"), _g(df_s3, "MACRO", "v43_auc")]
    lc_c24 = [_g(df_s1, "COMP_24H", "lc_auc"), _g(df_s2, "COMP_24H", "lc_auc"), _g(df_s3, "COMP_24H", "lc_auc")]
    v4_c24 = [_g(df_s1, "COMP_24H", "v43_auc"), _g(df_s2, "COMP_24H", "v43_auc"), _g(df_s3, "COMP_24H", "v43_auc")]

    if has_xgb:
        w = 0.24
        xgb_mac = xgb_ov_df["xgb_native_macro_auc"].values[:3].astype(float)
        xgb_c24 = xgb_ov_df["xgb_native_comp24h_auc"].values[:3].astype(float)
        series_a = [
            (x_sl - w, xgb_mac, COLOR_GREEN, "XGBoost (NativeNaN, 13d Tab)"),
            (x_sl,     lc_mac,  COLOR_YELLOW, "Late Concat (Param-Matched)"),
            (x_sl + w, v4_mac,  COLOR_NAVY,   "v4.3 (Cross-Attn + FiLM)"),
        ]
        series_b = [
            (x_sl - w, xgb_c24, COLOR_GREEN, "XGBoost (NativeNaN)"),
            (x_sl,     lc_c24,  COLOR_YELLOW, "Late Concat (Param-Matched)"),
            (x_sl + w, v4_c24,  COLOR_TEAL,   "v4.3 (Cross-Attn + FiLM)"),
        ]
    else:
        w = 0.30
        series_a = [
            (x_sl - w / 2, lc_mac, COLOR_YELLOW, "Late Concat (Param-Matched)"),
            (x_sl + w / 2, v4_mac, COLOR_NAVY,   "v4.3 (Cross-Attn + FiLM)"),
        ]
        series_b = [
            (x_sl - w / 2, lc_c24, COLOR_YELLOW, "Late Concat (Param-Matched)"),
            (x_sl + w / 2, v4_c24, COLOR_TEAL,   "v4.3 (Cross-Attn + FiLM)"),
        ]

    for pos, vals, col, lbl in series_a:
        bars = axA.bar(pos, vals, width=w, color=col, alpha=0.91, edgecolor="white", lw=0.7, label=lbl)
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                axA.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    all_a = [v for _, vs, _, _ in series_a for v in vs if np.isfinite(v)]
    axA.set_xticks(x_sl)
    axA.set_xticklabels(sl_labels, fontsize=7.8, fontweight="bold")
    axA.set_ylim(max(0.55, min(all_a) - 0.08), min(1.02, max(all_a) + 0.06))
    axA.set_ylabel("Macro ROC-AUC (15 Tasks)", fontsize=9.5, fontweight="bold")
    axA.set_title("(A) Macro ROC-AUC Across 3 Slices", fontsize=10.8, fontweight="bold", pad=10)
    axA.grid(axis="y", ls=":", alpha=0.5)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=1, fontsize=7.6, frameon=True, facecolor="#FAFAFA")

    for pos, vals, col, lbl in series_b:
        bars = axB.bar(pos, vals, width=w, color=col, alpha=0.91, edgecolor="white", lw=0.7, label=lbl)
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                axB.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    all_b = [v for _, vs, _, _ in series_b for v in vs if np.isfinite(v)]
    axB.set_xticks(x_sl)
    axB.set_xticklabels(sl_labels, fontsize=7.8, fontweight="bold")
    axB.set_ylim(max(0.55, min(all_b) - 0.08), min(1.02, max(all_b) + 0.06))
    axB.set_ylabel("24h Core Composite ROC-AUC (8 Tasks)", fontsize=9.5, fontweight="bold")
    axB.set_title("(B) 24h Acute Composite Across 3 Slices", fontsize=10.8, fontweight="bold", pad=10)
    axB.grid(axis="y", ls=":", alpha=0.5)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=1, fontsize=7.6, frameon=True, facecolor="#FAFAFA")

    lc_r2_nb = [_g(df_s3, "MACRO", "lc_dca_nb1k"), _g(df_s3, "Task_06", "lc_dca_nb1k"), _g(df_s3, "COMP_24H", "lc_dca_nb1k")]
    v4_r2_nb = [_g(df_s3, "MACRO", "v43_dca_nb1k"), _g(df_s3, "Task_06", "v43_dca_nb1k"), _g(df_s3, "COMP_24H", "v43_dca_nb1k")]
    xc = np.arange(3)
    wc = 0.31
    b_lcn = axC.bar(xc - wc / 2, lc_r2_nb, width=wc, color=COLOR_YELLOW, alpha=0.90, edgecolor="#7F5539", lw=0.7, label="Late Concat R2 (+OOF Recal)")
    b_v4n = axC.bar(xc + wc / 2, v4_r2_nb, width=wc, color=COLOR_TEAL,   alpha=0.95, edgecolor="white",   lw=0.7, label="v4.3 R2 (+OOF Recal)")
    axC.axhline(0.0, color="#333333", lw=0.9)
    for bars in (b_lcn, b_v4n):
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                axC.text(b.get_x() + b.get_width() / 2, h + (0.4 if h >= 0 else -0.6), f"{h:+.1f}",
                         ha="center", va="bottom" if h >= 0 else "top", fontsize=7.6, fontweight="bold")
    all_c = [v for v in (lc_r2_nb + v4_r2_nb) if np.isfinite(v)]
    axC.set_xticks(xc)
    axC.set_xticklabels(["15-Task\nMacro NB", "T06 Arrest\nNB (pt=5%)", "24h Comp\nNB (pt=33%)"], fontsize=8.2, fontweight="bold")
    axC.set_ylim(min(-1.5, min(all_c) - 2.0), max(all_c) * 1.24 + 1.0)
    axC.set_ylabel("R2 DCA Net Benefit / 1,000 Patients", fontsize=9.2, fontweight="bold")
    comp_note = ""
    lc_r2_r5 = _g(df_s3, "MACRO", "lc_delta_ecg_novitals")
    if np.isfinite(lc_r2_r5):
        comp_note = f"\nECG Gain (R2−R5): LC {lc_r2_r5:+.3f}" + (f" vs v4.3 {v43_r2_ecg_comp:+.3f}" if np.isfinite(v43_r2_ecg_comp) else "")
    axC.set_title(f"(C) R2 No-Vitals DCA Net Benefit{comp_note}", fontsize=9.8, fontweight="bold", pad=10)
    axC.grid(axis="y", ls=":", alpha=0.5)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=1, fontsize=7.6, frameon=True, facecolor="#FAFAFA")

    fig.suptitle(
        "Single-Variable Fusion Architecture Ablation: Late Concatenation vs. v4.3 Cross-Attention + Bounded FiLM",
        fontsize=13.2, fontweight="bold", y=0.975, color="#111111",
    )
    fig.text(
        0.5, 0.918,
        f"Identical 5-Fold splits, DAE v2 & encoders | Fusion params: Late Concat {param_info['lc_fusion_params']:,} vs. v4.3 {param_info['v43_fusion_params']:,} ({param_info['fusion_diff_pct']:+.2f}%)",
        ha="center", va="center", fontsize=8.8, color="#495057",
    )
    fig.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.255, wspace=0.25)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"📈 已輸出 300 DPI 消融三切片總覽圖: {out_png}")


def plot_ablation_forest_r0_r2(df_s1: pd.DataFrame, df_s3: pd.DataFrame, out_png: Path):
    rows1 = df_s1[df_s1["row_type"].isin(["TASK", "MACRO", "COMP24H"])].reset_index(drop=True)
    rows3 = df_s3[df_s3["row_type"].isin(["TASK", "MACRO", "COMP24H"])].reset_index(drop=True)
    y = np.arange(len(rows1))
    labels = rows1["label_en"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 9.2), sharey=True, facecolor="white")
    for ax, rows_df, title_txt in [
        (ax1, rows1, "(A) Slice 1 — Full Input (R0): v4.3 − Late Concat"),
        (ax2, rows3, "(B) Slice 3 — No-Vitals Stress (R2): v4.3 − Late Concat"),
    ]:
        for sep in (5.5, 7.5, 14.5):
            ax.axhline(sep, color="#495057", ls="--" if sep < 14 else "-", lw=1.1 if sep < 14 else 1.4, alpha=0.8)
        ax.axhspan(14.55, len(rows_df) - 0.5, color="#EEF3F8", alpha=0.78, zorder=0)
        ax.axvline(0.0, color="#6C757D", ls="--", lw=1.15, zorder=2)

        d = rows_df["delta_auc_v43_minus_lc"].values.astype(float)
        lo = rows_df["delta_auc_ci_lo"].values.astype(float)
        hi = rows_df["delta_auc_ci_hi"].values.astype(float)
        q = rows_df["fdr_q_auc"].values.astype(float)

        for i in range(len(rows_df)):
            if np.isfinite(d[i]):
                is_sig = (np.isfinite(q[i]) and q[i] < 0.05)
                col = COLOR_RED if (d[i] > 0 and is_sig) else (COLOR_SLATE if (d[i] < 0 and is_sig) else COLOR_GRAY)
                if np.isfinite(lo[i]) and np.isfinite(hi[i]):
                    ax.errorbar(d[i], y[i], xerr=[[max(0.0, d[i] - lo[i])], [max(0.0, hi[i] - d[i])]],
                                fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.0, markersize=6.0, zorder=5)
                else:
                    ax.scatter([d[i]], [y[i]], color=col, marker="D", s=64, zorder=5)
                star = "***" if (np.isfinite(q[i]) and q[i] < 0.005) else ("*" if is_sig else "")
                xpos = (hi[i] if np.isfinite(hi[i]) else d[i]) + 0.003
                ax.text(xpos, y[i], f"{d[i]:+.4f}{star}", va="center", ha="left",
                        fontsize=7.8, fontweight="bold" if star else "normal", color=col)

        fin_lo = np.concatenate([lo, d])[np.isfinite(np.concatenate([lo, d]))]
        fin_hi = np.concatenate([hi, d])[np.isfinite(np.concatenate([hi, d]))]
        ax.set_xlim(min(-0.025, float(np.min(fin_lo)) - 0.01) if len(fin_lo) else -0.03,
                    max(0.04, float(np.max(fin_hi)) + 0.032) if len(fin_hi) else 0.08)
        ax.set_xlabel("Paired Bootstrap ΔROC-AUC (v4.3 − Late Concat, 95% CI)", fontsize=9.8, fontweight="bold")
        ax.set_title(title_txt, fontsize=11.0, fontweight="bold", pad=10)
        ax.grid(axis="x", ls=":", alpha=0.55)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.1, fontweight="bold")
    ax1.invert_yaxis()
    fig.suptitle("Per-Task Architecture Ablation Forest Plot (Paired Bootstrap, 1,000 Resamples, BH-FDR)",
                 fontsize=13.3, fontweight="bold", y=0.965, color="#111111")
    fig.subplots_adjust(left=0.145, right=0.975, top=0.89, bottom=0.10, wspace=0.08)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"📈 已輸出 300 DPI 消融森林圖: {out_png}")


def parse_args():
    parser = argparse.ArgumentParser(description="v4.3 Late Concatenation Single-Variable Fusion Ablation")
    parser.add_argument("--param-mode", choices=["matched", "light"], default="matched",
                        help="matched=256->768->128 (297.6k params vs v4.3 298.0k); light=256->256->128 (99.5k params)")
    parser.add_argument("--eval-only", action="store_true",
                        help="跳過訓練，僅載入既有 5 折權重／meta 執行三切片評估與繪圖")
    parser.add_argument("--n-boot", type=int, default=1000, help="配對分層 Bootstrap 重抽次數")
    return parser.parse_args()


def main():
    args = parse_args()
    param_mode = args.param_mode
    save_dir_name = (
        "saved_models_ablation_late_concat_v4_3"
        if param_mode == "matched"
        else "saved_models_ablation_late_concat_light_v4_3"
    )
    version_tag = f"v4.3_ablation_late_concat_{param_mode}"

    CFG = base_v43.CONFIG
    base_v43.seed_everything(CFG["seed"])
    base_v43.sync_dae_v2_config()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"🚀 [Late-Concat Ablation | mode={param_mode}] 啟用 Apple Silicon MPS GPU")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 [Late-Concat Ablation | mode={param_mode}] 啟用 NVIDIA CUDA GPU")
    else:
        device = torch.device("cpu")
        print(f"⚠️ [Late-Concat Ablation | mode={param_mode}] 使用 CPU")

    data_dir = Path(CFG["data_dir"])
    v43_dir = data_dir / CFG["save_dir_name"]
    memmap_file = data_dir / "mimic_ecg.npy"
    with open(data_dir / CFG["schema_json_name"], "r", encoding="utf-8") as f:
        schema = json.load(f)
    assert schema["task_names"] == base_v43.TASK_NAMES

    df_train_val = pd.read_pickle(data_dir / CFG["train_val_pkl_name"]).reset_index(drop=True)
    df_test = pd.read_pickle(data_dir / CFG["test_pkl_name"]).reset_index(drop=True)
    groups_tv = base_v43.get_patient_groups(df_train_val)
    groups_test = base_v43.get_patient_groups(df_test)
    assert len(set(groups_tv).intersection(set(groups_test))) == 0, "❌ TrainVal 與 Test 病患重疊！"

    (
        demo_cat_tv, demo_cont_tv_raw, clin_cat_tv, clin_cont_tv_raw,
        Y_tv, clin_cont_raw_k, derived_names, _,
    ) = base_v43.extract_v3_trauma_matrices(
        df_train_val, schema,
        add_derived=CFG["use_derived_vitals"],
        use_missing_flags=CFG["use_missing_flags"],
        drop_esi=CFG["drop_esi"],
        use_trauma=CFG["use_trauma"],
    )
    (
        demo_cat_te, demo_cont_te_raw, clin_cat_te, clin_cont_te_raw,
        Y_test, clin_cont_raw_k_te, _, _,
    ) = base_v43.extract_v3_trauma_matrices(
        df_test, schema,
        add_derived=CFG["use_derived_vitals"],
        use_missing_flags=CFG["use_missing_flags"],
        drop_esi=CFG["drop_esi"],
        use_trauma=CFG["use_trauma"],
    )
    assert clin_cont_raw_k == clin_cont_raw_k_te

    orig_clin_names = list(schema["clin_cont_features"])[:int(schema["clin_cont_raw_count"])]
    full_clin_names = orig_clin_names + derived_names
    vital6_cols = [i for i, nm in enumerate(full_clin_names) if any(nm.startswith(p) for p in PRIMARY_VITAL_PREFIXES)]
    r2_mask_cols = [i for i, nm in enumerate(full_clin_names) if any(nm.startswith(p) for p in R2_MASK_PREFIXES)]
    assert len(vital6_cols) == 6, f"❌ 預期 6 項原始生命徵象，實際 {len(vital6_cols)}: {[full_clin_names[i] for i in vital6_cols]}"

    complete_all6_mask = ~np.any(np.isnan(clin_cont_te_raw[:, vital6_cols]), axis=1)
    shuf_perm_te = make_deranged_permutation(len(df_test), seed=CFG["seed"])
    df_test_shuf = df_test.copy()
    df_test_shuf["npy_index"] = df_test["npy_index"].values[shuf_perm_te]

    print(f"🔎 Slice 2 Complete All-6 Vitals: n={int(complete_all6_mask.sum()):,} ({100.0*complete_all6_mask.mean():.1f}%)")
    print(f"🔎 Slice 3 R2 遮蔽欄位 ({len(r2_mask_cols)} 維): {[full_clin_names[i] for i in r2_mask_cols]}")

    base_v43.verify_mimic_lead_order(memmap_file, df_train_val["npy_index"].values, n_check=200)
    current_dae_sha256 = base_v43.compute_file_sha256(Path(CFG["pretrained_dae_path"]))

    save_dir = data_dir / save_dir_name
    save_dir.mkdir(parents=True, exist_ok=True)

    strat_y_tv = base_v43.build_rarest_positive_strat_target(Y_tv)
    sgkf = StratifiedGroupKFold(n_splits=CFG["n_folds"], shuffle=True, random_state=CFG["seed"])
    fold_splits = list(sgkf.split(df_train_val, strat_y_tv, groups=groups_tv))

    num_demo_cat, num_demo_cont = demo_cat_tv.shape[1], demo_cont_tv_raw.shape[1]
    num_clin_cat, num_clin_cont = clin_cat_tv.shape[1], clin_cont_tv_raw.shape[1]
    num_tasks = Y_tv.shape[1]

    model_kwargs = dict(
        num_demo_cat=num_demo_cat, num_demo_cont=num_demo_cont,
        num_clin_cat=num_clin_cat, num_clin_cont=num_clin_cont,
        num_clin_cont_raw=clin_cont_raw_k,
        in_channels=CFG["in_channels"], hidden_channels=CFG["hidden_channels"],
        d_model=CFG["d_model"], n_heads=CFG["n_heads"],
        transformer_layers=CFG["transformer_layers"], num_tasks=num_tasks,
        cat_num_embeddings=CFG["cat_num_embeddings"], cat_emb_dim=CFG["cat_emb_dim"],
        cat_emb_init_std=CFG["cat_emb_init_std"], dropout=CFG["dropout"],
        plr_n_frequencies=CFG["plr_n_frequencies"], plr_embed_dim=CFG["plr_embed_dim"],
        plr_sigma=CFG["plr_sigma"], plr_init_gate=CFG["plr_init_gate"],
        clin_col_dropout=CFG["clin_col_dropout"], modality_dropout=CFG["modality_dropout"],
        tab_zero_aug_prob=CFG["tab_zero_aug_prob"], debias_age=CFG["debias_age"],
        dae_base_ch=CFG["dae_base_ch"], qrs_gate_thresh=CFG["qrs_gate_thresh"],
        qrs_gate_init_scale=CFG["qrs_gate_init_scale"], ecg_clip_value=CFG["ecg_clip_value"],
    )

    _tmp_lc = LateConcatPrehospitalNetV43(param_mode=param_mode, **model_kwargs)
    param_info = summarize_fusion_param_parity(_tmp_lc, model_kwargs)
    del _tmp_lc
    print(
        f"⚖️ 融合層參數量對齊查核 ({param_mode}): Late Concat = {param_info['lc_fusion_params']:,} | "
        f"v4.3 = {param_info['v43_fusion_params']:,} (差 {param_info['fusion_diff']:+,} / {param_info['fusion_diff_pct']:+.2f}%)\n"
        f"   總可訓練參數量: Late Concat = {param_info['lc_total_trainable']:,} | v4.3 = {param_info['v43_total_trainable']:,}"
    )

    oof_r0_logits = np.full_like(Y_tv, np.nan, dtype=np.float32)
    oof_r2_logits = np.full_like(Y_tv, np.nan, dtype=np.float32)
    te_r0_folds, te_r2_folds, te_r3_folds, te_r4_folds, te_r5_folds = [], [], [], [], []
    best_epochs = []

    print(f"\n================ 5-Fold Late-Concatenation 消融實驗 ({save_dir.name}) ================")

    required_meta_keys = (
        "val_logits_raw", "val_r2_logits_raw",
        "test_logits_raw", "test_r2_logits_raw",
        "test_r3_logits_raw", "test_r4_logits_raw", "test_r5_logits_raw",
        "best_epoch", "dae_sha256", "cat_emb_init_std", "model_version",
    )

    for fold, (train_idx, val_idx) in enumerate(fold_splits):
        print(f"\n--- [Late-Concat Fold {fold+1}/{CFG['n_folds']}] Train={len(train_idx):,} | Val={len(val_idx):,} ---")
        best_model_path = save_dir / f"ablation_late_concat_v4_3_fold{fold+1}.pth"
        meta_save_path = save_dir / f"ablation_late_concat_v4_3_fold{fold+1}_meta.npz"

        cache_hit = False
        if best_model_path.exists() and meta_save_path.exists():
            meta = np.load(meta_save_path)
            if (
                all(k in meta for k in required_meta_keys)
                and str(meta["dae_sha256"].item()) == current_dae_sha256
                and str(meta["model_version"].item()) == version_tag
                and abs(float(meta["cat_emb_init_std"].item()) - float(CFG["cat_emb_init_std"])) <= 1e-6
            ):
                print(f"⏭️ Fold {fold+1} 完整快取驗證通過，直接載入 R0/R2/R3/R4/R5 raw logits...")
                oof_r0_logits[val_idx] = meta["val_logits_raw"]
                oof_r2_logits[val_idx] = meta["val_r2_logits_raw"]
                te_r0_folds.append(meta["test_logits_raw"])
                te_r2_folds.append(meta["test_r2_logits_raw"])
                te_r3_folds.append(meta["test_r3_logits_raw"])
                te_r4_folds.append(meta["test_r4_logits_raw"])
                te_r5_folds.append(meta["test_r5_logits_raw"])
                best_epochs.append(int(meta["best_epoch"]))
                cache_hit = True
        if cache_hit:
            continue

        clip_v = CFG["cont_clip_value"]
        d_tr, d_va, d_te, d_med, d_mean, d_std = base_v43.fit_and_apply_fold_scaler(
            demo_cont_tv_raw[train_idx], demo_cont_tv_raw[val_idx], demo_cont_te_raw,
            scale_first_k=num_demo_cont, clip_v=clip_v,
        )
        c_tr, c_va, c_te, c_med, c_mean, c_std = base_v43.fit_and_apply_fold_scaler(
            clin_cont_tv_raw[train_idx], clin_cont_tv_raw[val_idx], clin_cont_te_raw,
            scale_first_k=clin_cont_raw_k, clip_v=clip_v,
        )

        clin_va_r2_raw = clin_cont_tv_raw[val_idx].copy()
        clin_va_r2_raw[:, r2_mask_cols] = np.nan
        c_va_r2 = apply_fold_scaler(clin_va_r2_raw, c_med, c_mean, c_std, clin_cont_raw_k, clip_v)

        clin_te_r2_raw = clin_cont_te_raw.copy()
        clin_te_r2_raw[:, r2_mask_cols] = np.nan
        c_te_r2 = apply_fold_scaler(clin_te_r2_raw, c_med, c_mean, c_std, clin_cont_raw_k, clip_v)

        df_va_fold = df_train_val.iloc[val_idx].reset_index(drop=True)
        ds_va_r0 = base_v43.MultimodalPrehospitalDatasetV41(df_va_fold, memmap_file, demo_cat_tv[val_idx], d_va, clin_cat_tv[val_idx], c_va, Y_tv[val_idx])
        ds_va_r2 = base_v43.MultimodalPrehospitalDatasetV41(df_va_fold, memmap_file, demo_cat_tv[val_idx], d_va, clin_cat_tv[val_idx], c_va_r2, Y_tv[val_idx])
        ds_te_r0 = base_v43.MultimodalPrehospitalDatasetV41(df_test, memmap_file, demo_cat_te, d_te, clin_cat_te, c_te, Y_test)
        ds_te_r2 = base_v43.MultimodalPrehospitalDatasetV41(df_test, memmap_file, demo_cat_te, d_te, clin_cat_te, c_te_r2, Y_test)
        ds_te_r4 = base_v43.MultimodalPrehospitalDatasetV41(df_test_shuf, memmap_file, demo_cat_te, d_te, clin_cat_te, c_te, Y_test)
        ds_te_r5 = base_v43.MultimodalPrehospitalDatasetV41(df_test_shuf, memmap_file, demo_cat_te, d_te, clin_cat_te, c_te_r2, Y_test)

        val_r0_loader = DataLoader(ds_va_r0, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["eval_workers"])
        val_r2_loader = DataLoader(ds_va_r2, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["eval_workers"])
        te_r0_loader = DataLoader(ds_te_r0, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["eval_workers"])
        te_r2_loader = DataLoader(ds_te_r2, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["eval_workers"])
        te_r4_loader = DataLoader(ds_te_r4, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["eval_workers"])
        te_r5_loader = DataLoader(ds_te_r5, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["eval_workers"])

        can_reuse_weights = False
        if args.eval_only and best_model_path.exists():
            can_reuse_weights = True
        elif best_model_path.exists() and meta_save_path.exists():
            m_chk = np.load(meta_save_path)
            if (
                str(m_chk["dae_sha256"].item()) == current_dae_sha256
                and str(m_chk["model_version"].item()) == version_tag
            ):
                can_reuse_weights = True

        best_epoch = 1
        train_loader, ds_tr = None, None
        model = None

        if can_reuse_weights:
            print(f"🔁 載入既有權重 ({best_model_path.name})，補算完整 R0/R2/R3/R4/R5 與 Val R2 Logits...")
            model = LateConcatPrehospitalNetV43(param_mode=param_mode, **model_kwargs).to(device)
            model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True), strict=True)
            if meta_save_path.exists():
                m_old = np.load(meta_save_path)
                best_epoch = int(m_old["best_epoch"]) if "best_epoch" in m_old else 1
        elif args.eval_only:
            raise FileNotFoundError(f"❌ --eval-only 模式下找不到 Fold {fold+1} 權重: {best_model_path}")
        else:
            ds_tr = base_v43.MultimodalPrehospitalDatasetV41(
                df_train_val.iloc[train_idx].reset_index(drop=True), memmap_file,
                demo_cat_tv[train_idx], d_tr, clin_cat_tv[train_idx], c_tr, Y_tv[train_idx],
            )
            train_loader = DataLoader(
                ds_tr, batch_size=CFG["batch_size"], shuffle=True,
                num_workers=CFG["train_workers"], pin_memory=False, drop_last=True,
                prefetch_factor=2, persistent_workers=(CFG["train_workers"] > 0),
            )
            pos_weights = base_v43.calculate_task_pos_weights(
                Y_tv[train_idx], dampen_factor=CFG["pos_weight_dampen"], max_w=CFG["pos_weight_max"]
            ).to(device)
            criterion = base_v43.MaskedMultiTaskLossV41(
                pos_weights=pos_weights,
                use_asymmetric_focal=CFG["use_asymmetric_focal"],
                gamma_pos=CFG["focal_gamma_pos"],
                gamma_neg=CFG["focal_gamma_neg"],
                focal_weight=CFG["focal_loss_weight"],
                mono_weight=CFG["mono_loss_weight"],
            )

            for attempt in range(CFG["max_saddle_restarts"] + 1):
                attempt_seed = CFG["seed"] + fold + 100 * attempt
                base_v43.seed_everything(attempt_seed)
                if attempt > 0 and best_model_path.exists():
                    best_model_path.unlink()

                model = LateConcatPrehospitalNetV43(param_mode=param_mode, **model_kwargs).to(device)
                model.load_pretrained_morphology_dae(CFG["pretrained_dae_path"], device)
                model.keep_pretrained_dae_eval()
                model.init_prior_biases(Y_tv[train_idx], pos_weights=pos_weights,
                                        min_bias=CFG["prior_bias_min"], max_bias=CFG["prior_bias_max"])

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
                    {"params": backbone_params, "lr": CFG["lr_backbone"]},
                    {"params": head_params, "lr": CFG["lr_head"]},
                ], weight_decay=CFG["weight_decay"])

                total_steps = CFG["epochs"] * len(train_loader)
                warmup_steps = int(CFG["warmup_epochs"] * len(train_loader))
                scheduler = base_v43.build_step_warmup_cosine_scheduler(
                    optimizer, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=CFG["min_lr_ratio"]
                )

                best_score, best_epoch, patience = -1.0, 1, 0
                hit_saddle = False
                for epoch in range(CFG["epochs"]):
                    t0 = time.time()
                    if CFG["use_ema"] and ema_helper is None and (epoch + 1) >= CFG["ema_start_epoch"]:
                        ema_helper = base_v43.ModelEMA(model, decay=CFG["ema_decay"])

                    base_v43.train_one_epoch(
                        model, ema_helper, main_params, adv_params,
                        train_loader, optimizer, scheduler, criterion, device,
                        epoch=epoch, total_epochs=CFG["epochs"], max_grad_norm=CFG["max_grad_norm"],
                    )
                    eval_net = ema_helper.ema if ema_helper is not None else model
                    _, _, _, va_auc, va_ap, va_rare_ap, _, _, _ = base_v43.evaluate_model(
                        eval_net, val_r0_loader, criterion, device
                    )
                    score = 0.5 * va_auc + 0.5 * va_rare_ap
                    mark = ""
                    if np.isfinite(score) and score > best_score + 1e-4:
                        best_score, best_epoch, patience = score, epoch + 1, 0
                        torch.save(eval_net.state_dict(), best_model_path)
                        mark = " ⭐"
                    else:
                        patience += 1

                    print(f"  Ep {epoch+1:02d}/{CFG['epochs']:02d} ({time.time()-t0:5.1f}s) | ValAUC:{va_auc:.4f} PR:{va_ap:.4f} RarePR:{va_rare_ap:.4f}{mark}")

                    if (
                        (epoch + 1) == CFG["saddle_check_epoch"]
                        and (not np.isfinite(va_auc) or va_auc < CFG["saddle_auc_floor"])
                        and attempt < CFG["max_saddle_restarts"]
                    ):
                        print(f"  ⚠️ Epoch 1 鞍點守衛觸發 (Val AUC={va_auc:.4f})，重啟 Fold {fold+1}")
                        hit_saddle = True
                        break
                    if patience >= CFG["early_stopping_patience"]:
                        print(f"  ⏹️ Early Stopping (Best Ep {best_epoch})")
                        break

                if not hit_saddle:
                    break
                del model, ema_helper, optimizer, scheduler
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                gc.collect()

            model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True), strict=True)

        val_r0_lg = evaluate_logits_custom(model, val_r0_loader, device, force_pure_ecg=False)
        val_r2_lg = evaluate_logits_custom(model, val_r2_loader, device, force_pure_ecg=False)
        te_r0_lg = evaluate_logits_custom(model, te_r0_loader, device, force_pure_ecg=False)
        te_r2_lg = evaluate_logits_custom(model, te_r2_loader, device, force_pure_ecg=False)
        te_r3_lg = evaluate_logits_custom(model, te_r0_loader, device, force_pure_ecg=True)
        te_r4_lg = evaluate_logits_custom(model, te_r4_loader, device, force_pure_ecg=False)
        te_r5_lg = evaluate_logits_custom(model, te_r5_loader, device, force_pure_ecg=False)

        def _quick_auc(y_mat, lg_mat):
            return float(np.mean([
                roc_auc_score(y_mat[~np.isnan(y_mat[:, t]), t], base_v43.sigmoid_np(lg_mat[~np.isnan(y_mat[:, t]), t]))
                for t in range(num_tasks) if len(np.unique(y_mat[~np.isnan(y_mat[:, t]), t])) > 1
            ]))

        print(
            f"  ✅ Fold {fold+1} Best Ep {best_epoch} | Val R0:{_quick_auc(Y_tv[val_idx], val_r0_lg):.4f} | "
            f"Test R0:{_quick_auc(Y_test, te_r0_lg):.4f} | R2:{_quick_auc(Y_test, te_r2_lg):.4f} | "
            f"R3:{_quick_auc(Y_test, te_r3_lg):.4f} | R4:{_quick_auc(Y_test, te_r4_lg):.4f} | R5:{_quick_auc(Y_test, te_r5_lg):.4f}"
        )

        np.savez_compressed(
            meta_save_path,
            val_logits_raw=val_r0_lg,
            val_r2_logits_raw=val_r2_lg,
            test_logits_raw=te_r0_lg,
            test_r2_logits_raw=te_r2_lg,
            test_r3_logits_raw=te_r3_lg,
            test_r4_logits_raw=te_r4_lg,
            test_r5_logits_raw=te_r5_lg,
            best_epoch=np.int32(best_epoch),
            dae_sha256=np.array(current_dae_sha256),
            cat_emb_init_std=np.float32(CFG["cat_emb_init_std"]),
            param_mode=np.array(param_mode),
            fusion_params=np.int64(param_info["lc_fusion_params"]),
            total_trainable_params=np.int64(param_info["lc_total_trainable"]),
            model_version=np.array(version_tag),
        )
        oof_r0_logits[val_idx] = val_r0_lg
        oof_r2_logits[val_idx] = val_r2_lg
        te_r0_folds.append(te_r0_lg)
        te_r2_folds.append(te_r2_lg)
        te_r3_folds.append(te_r3_lg)
        te_r4_folds.append(te_r4_lg)
        te_r5_folds.append(te_r5_lg)
        best_epochs.append(best_epoch)

        if train_loader is not None and getattr(train_loader, "_iterator", None) is not None:
            train_loader._iterator._shutdown_workers()
            train_loader._iterator = None
        for ds in (ds_tr, ds_va_r0, ds_va_r2, ds_te_r0, ds_te_r2, ds_te_r4, ds_te_r5):
            if ds is not None:
                ds.close()
        del model, val_r0_loader, val_r2_loader, te_r0_loader, te_r2_loader, te_r4_loader, te_r5_loader
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()

    n_folds = CFG["n_folds"]
    oof_r0_probs_lofo = np.full_like(oof_r0_logits, np.nan, dtype=np.float32)
    oof_r2_probs_lofo = np.full_like(oof_r2_logits, np.nan, dtype=np.float32)
    for tr_idx, va_idx in fold_splits:
        ft, fb = base_v43.fit_logit_calibrator_v41(Y_tv[tr_idx], oof_r0_logits[tr_idx])
        oof_r0_probs_lofo[va_idx] = base_v43.apply_logit_calibrator(oof_r0_logits[va_idx], ft, fb)
        nv_b_f, _ = fit_intercept_only_fixed_t(Y_tv[tr_idx], oof_r2_logits[tr_idx], ft, fb)
        oof_r2_probs_lofo[va_idx] = base_v43.apply_logit_calibrator(oof_r2_logits[va_idx], ft, nv_b_f)

    final_temps, final_biases = base_v43.fit_logit_calibrator_v41(Y_tv, oof_r0_logits)
    r2_biases_1p, r2_delta_b = fit_intercept_only_fixed_t(Y_tv, oof_r2_logits, final_temps, final_biases)

    def _ens_prob(fold_list, temps, biases):
        stk = np.stack(fold_list, axis=0).astype(np.float32)
        return base_v43.apply_clinical_monotonicity(
            np.mean([base_v43.apply_logit_calibrator(stk[k], temps, biases) for k in range(n_folds)], axis=0).astype(np.float32)
        )

    te_r0_cal = _ens_prob(te_r0_folds, final_temps, final_biases)
    te_r2_uncal = _ens_prob(te_r2_folds, final_temps, final_biases)
    te_r2_cal = _ens_prob(te_r2_folds, final_temps, r2_biases_1p)
    te_r3_cal = _ens_prob(te_r3_folds, final_temps, final_biases)
    te_r4_cal = _ens_prob(te_r4_folds, final_temps, final_biases)
    te_r5_cal = _ens_prob(te_r5_folds, final_temps, r2_biases_1p)

    y_tv_comp = compute_composite_binary_label(Y_tv)
    y_te_comp = compute_composite_binary_label(Y_test)
    lc_ct0, lc_cb0 = fit_composite_params(y_tv_comp, oof_r0_probs_lofo)
    lc_ct2, lc_cb2 = fit_composite_params(y_tv_comp, oof_r2_probs_lofo)
    pc_r0_lc = apply_composite_params(te_r0_cal, lc_ct0, lc_cb0)
    pc_r2_lc = apply_composite_params(te_r2_cal, lc_ct2, lc_cb2)

    v43_r0_cal, v43_r2_cal, pc_r0_v43, pc_r2_v43 = None, None, None, None
    v4_ct0, v4_cb0 = 1.0, 0.0
    v43_deploy_path = v43_dir / "deployment_calibration_and_preds_v4_3.npz"
    if v43_deploy_path.exists():
        npz_v43 = np.load(v43_deploy_path)
        oof_v43 = npz_v43["oof_probs_cal"].astype(np.float32)
        v43_r0_cal = npz_v43["test_probs_cal"].astype(np.float32)
        v4_ct0, v4_cb0 = fit_composite_params(y_tv_comp, oof_v43)
        pc_r0_v43 = apply_composite_params(v43_r0_cal, v4_ct0, v4_cb0)

    v43_nv_path = v43_dir / "novitals_calibrator_v4_3.npz"
    if v43_nv_path.exists():
        npz_nv = np.load(v43_nv_path, allow_pickle=True)
        if "test_novitals_probs_cal" in npz_nv:
            v43_r2_cal = npz_nv["test_novitals_probs_cal"].astype(np.float32)
            v4_ct2 = float(npz_nv["novitals_comp_temp"].item()) if "novitals_comp_temp" in npz_nv else v4_ct0
            v4_cb2 = float(npz_nv["novitals_comp_bias"].item()) if "novitals_comp_bias" in npz_nv else v4_cb0
            pc_r2_v43 = apply_composite_params(v43_r2_cal, v4_ct2, v4_cb2)
            print(f"✅ 已載入 v4.3 R2 OOF 校正預測檔: {v43_nv_path.name}")
    else:
        print(f"⚠️ 未找到 {v43_nv_path.name}，Slice 3 將僅回報 Late Concat 指標。")

    v43_r2_ecg_comp = np.nan
    stress_csv_path = v43_dir / "stress_test" / "v4_3_modality_stress_test_summary.csv"
    if stress_csv_path.exists():
        df_st_ref = pd.read_csv(stress_csv_path)
        mr_st = df_st_ref[df_st_ref["task_id"] == "MACRO"]
        if len(mr_st) > 0 and "delta_ecg_vital_comp" in mr_st.columns:
            v43_r2_ecg_comp = float(mr_st["delta_ecg_vital_comp"].iloc[0])

    print(f"\n🔬 執行三切片配對 Bootstrap 檢定 ({args.n_boot} 次重抽)...")
    df_s1 = evaluate_ablation_slice(
        "Slice1_Full_Test_R0", Y_test, y_te_comp,
        te_r0_cal, v43_r0_cal, pc_r0_lc, pc_r0_v43,
        n_boot=args.n_boot, seed_offset=0, p_lc_r4=te_r4_cal,
    )
    df_s2 = evaluate_ablation_slice(
        "Slice2_Complete_All6_Vitals", Y_test[complete_all6_mask], y_te_comp[complete_all6_mask],
        te_r0_cal[complete_all6_mask], v43_r0_cal[complete_all6_mask] if v43_r0_cal is not None else None,
        pc_r0_lc[complete_all6_mask], pc_r0_v43[complete_all6_mask] if pc_r0_v43 is not None else None,
        n_boot=args.n_boot, seed_offset=2000,
    )
    df_s3 = evaluate_ablation_slice(
        "Slice3_R2_No_All_Vitals", Y_test, y_te_comp,
        te_r2_cal, v43_r2_cal, pc_r2_lc, pc_r2_v43,
        n_boot=args.n_boot, seed_offset=4000,
        p_lc_uncal=te_r2_uncal, p_lc_r0=te_r0_cal, p_v43_r0=v43_r0_cal, p_lc_r5=te_r5_cal,
    )

    np.savez_compressed(
        save_dir / "deployment_calibration_and_preds_late_concat_v4_3.npz",
        model_version=np.array(version_tag),
        param_mode=np.array(param_mode),
        dae_sha256=np.array(current_dae_sha256),
        lc_fusion_params=np.int64(param_info["lc_fusion_params"]),
        v43_fusion_params=np.int64(param_info["v43_fusion_params"]),
        complete_all6_mask=complete_all6_mask,
        final_temps=final_temps,
        final_biases=final_biases,
        novitals_biases_1p=r2_biases_1p,
        novitals_delta_b_1p=r2_delta_b,
        oof_r0_logits_raw=oof_r0_logits,
        oof_r2_logits_raw=oof_r2_logits,
        test_r0_probs_cal=te_r0_cal,
        test_r2_probs_uncal=te_r2_uncal,
        test_r2_probs_cal=te_r2_cal,
        test_r3_probs_cal=te_r3_cal,
        test_r4_probs_cal=te_r4_cal,
        test_r5_probs_cal=te_r5_cal,
        test_comp_r0_probs=pc_r0_lc,
        test_comp_r2_probs=pc_r2_lc,
        best_epochs=np.array(best_epochs, dtype=np.int32),
    )

    csv_s1 = save_dir / "ablation_late_concat_vs_v4_3_summary.csv"
    csv_s2 = save_dir / "ablation_late_concat_vs_v4_3_complete_vitals.csv"
    csv_s3 = save_dir / "ablation_late_concat_vs_v4_3_r2_novitals.csv"
    df_s1.to_csv(csv_s1, index=False)
    df_s2.to_csv(csv_s2, index=False)
    df_s3.to_csv(csv_s3, index=False)

    xgb_ov_path = v43_dir / "baselines" / "baseline_xgb_vs_v4_3_3slices_overview.csv"
    xgb_ov_df = pd.read_csv(xgb_ov_path) if xgb_ov_path.exists() else None
    ov_rows = []
    for idx_sl, (sl_lbl, df_sl) in enumerate([
        (f"Slice 1: Full Test (R0, N={len(Y_test):,})", df_s1),
        (f"Slice 2: Complete All-6 Vitals (Clean, n={int(complete_all6_mask.sum()):,})", df_s2),
        (f"Slice 3: No-Vitals Stress Test (R2 + OOF Recal, N={len(Y_test):,})", df_s3),
    ]):
        mr = df_sl[df_sl["task_id"] == "MACRO"].iloc[0]
        cr = df_sl[df_sl["task_id"] == "COMP_24H"].iloc[0]
        t06 = df_sl[df_sl["task_id"] == "Task_06"].iloc[0]
        t_only = df_sl[df_sl["row_type"] == "TASK"]
        n_sig_auc = int(np.sum(t_only["fdr_q_auc"].values < 0.05))
        n_sig_ap = int(np.sum(t_only["fdr_q_ap"].values < 0.05))
        row_ov = {
            "slice": sl_lbl,
            "n_samples": int(mr["n_valid_test"]),
            "lc_macro_auc": float(mr["lc_auc"]),
            "v43_macro_auc": float(mr["v43_auc"]),
            "delta_macro_v43_minus_lc": float(mr["delta_auc_v43_minus_lc"]),
            "sig_auc_tasks_v43_vs_lc": f"{n_sig_auc}/15",
            "lc_macro_ap": float(mr["lc_ap"]),
            "v43_macro_ap": float(mr["v43_ap"]),
            "sig_ap_tasks_v43_vs_lc": f"{n_sig_ap}/15",
            "lc_comp24h_auc": float(cr["lc_auc"]),
            "v43_comp24h_auc": float(cr["v43_auc"]),
            "lc_macro_dca_nb1k": float(mr["lc_dca_nb1k"]),
            "v43_macro_dca_nb1k": float(mr["v43_dca_nb1k"]),
            "lc_comp24h_dca_nb1k": float(cr["lc_dca_nb1k"]),
            "v43_comp24h_dca_nb1k": float(cr["v43_dca_nb1k"]),
            "lc_macro_pred_true": float(mr["lc_pred_true"]),
            "v43_macro_pred_true": float(mr["v43_pred_true"]),
            "lc_t06_pred_true": float(t06["lc_pred_true"]),
            "v43_t06_pred_true": float(t06["v43_pred_true"]),
            "lc_t06_fp": int(t06["lc_dca_fp"]),
            "v43_t06_fp": int(t06["v43_dca_fp"]),
        }
        if xgb_ov_df is not None and idx_sl < len(xgb_ov_df):
            xr = xgb_ov_df.iloc[idx_sl]
            row_ov["xgb_nonan_macro_auc"] = float(xr["xgb_nonan_macro_auc"])
            row_ov["xgb_native_macro_auc"] = float(xr["xgb_native_macro_auc"])
            row_ov["xgb_native_comp24h_auc"] = float(xr["xgb_native_comp24h_auc"])
        ov_rows.append(row_ov)
    df_ov = pd.DataFrame(ov_rows)
    csv_ov = save_dir / "ablation_full_4models_3slices_overview.csv"
    df_ov.to_csv(csv_ov, index=False)

    plot_ablation_three_slices_summary(
        df_s1, df_s2, df_s3,
        out_png=save_dir / "ablation_late_concat_vs_v4_3_3slices_summary.png",
        n_full=len(Y_test), n_complete=int(complete_all6_mask.sum()),
        param_info=param_info, xgb_ov_df=xgb_ov_df, v43_r2_ecg_comp=v43_r2_ecg_comp,
    )
    plot_ablation_forest_r0_r2(
        df_s1, df_s3,
        out_png=save_dir / "ablation_late_concat_vs_v4_3_forest_r0_r2.png",
    )

    print(f"\n================ Late-Concatenation 消融實驗總結 (mode={param_mode}) ================")
    print(f"  Best Epochs per fold : {best_epochs}")
    print(f"  Fusion Params        : Late Concat {param_info['lc_fusion_params']:,} vs. v4.3 {param_info['v43_fusion_params']:,} ({param_info['fusion_diff_pct']:+.2f}%)")
    mr_s1 = df_s1[df_s1["task_id"] == "MACRO"].iloc[0]
    mr_s3 = df_s3[df_s3["task_id"] == "MACRO"].iloc[0]
    r3_auc = float(np.mean([
        roc_auc_score(Y_test[~np.isnan(Y_test[:, t]), t], te_r3_cal[~np.isnan(Y_test[:, t]), t])
        for t in range(num_tasks) if len(np.unique(Y_test[~np.isnan(Y_test[:, t]), t])) > 1
    ]))
    print(f"  LC Pure ECG (R3) AUC : {r3_auc:.4f}")
    print(f"  LC ECG Gain (R0−R4)  : {mr_s1['lc_delta_ecg_full']:+.4f} | (R2−R5): {mr_s3['lc_delta_ecg_novitals']:+.4f}")
    if np.isfinite(v43_r2_ecg_comp):
        print(f"  v4.3 ECG Gain (R2−R5): {v43_r2_ecg_comp:+.4f}")
    for _, r in df_ov.iterrows():
        print(f"\n📌 {r['slice']}")
        xgb_txt = f"XGB_Nat {r['xgb_native_macro_auc']:.4f} | " if "xgb_native_macro_auc" in r and np.isfinite(r["xgb_native_macro_auc"]) else ""
        print(f"   Macro AUC (15)     : {xgb_txt}LC {r['lc_macro_auc']:.4f} | v4.3 {r['v43_macro_auc']:.4f} (Δ={r['delta_macro_v43_minus_lc']:+.4f}, {r['sig_auc_tasks_v43_vs_lc']} q<0.05)")
        print(f"   Macro PR-AUC (15)  : LC {r['lc_macro_ap']:.4f} | v4.3 {r['v43_macro_ap']:.4f} ({r['sig_ap_tasks_v43_vs_lc']} q<0.05)")
        print(f"   24h Comp AUC (8)   : LC {r['lc_comp24h_auc']:.4f} | v4.3 {r['v43_comp24h_auc']:.4f}")
        print(f"   Macro DCA NB / 1k  : LC {r['lc_macro_dca_nb1k']:+.2f} | v4.3 {r['v43_macro_dca_nb1k']:+.2f}")
        print(f"   T06 Pred/True / FP : LC {r['lc_t06_pred_true']:.2f}x ({r['lc_t06_fp']} FP) | v4.3 {r['v43_t06_pred_true']:.2f}x ({r['v43_t06_fp']} FP)")
    if "lc_uncal_pred_true" in mr_s3 and np.isfinite(mr_s3["lc_uncal_pred_true"]):
        print(f"\n   [LC R2 MNAR Recal] Macro Pred/True: {mr_s3['lc_uncal_pred_true']:.2f}x → {mr_s3['lc_pred_true']:.2f}x | ECE: {mr_s3['lc_uncal_ece']*100:.3f}% → {mr_s3['lc_ece']*100:.3f}%")
    print(f"\n✅ 全部消融結果與 300 DPI 圖表已存至: {save_dir}")
    print(f"   • {csv_ov.name}")
    print(f"   • {csv_s1.name} / {csv_s2.name} / {csv_s3.name}")


if __name__ == "__main__":
    main()
