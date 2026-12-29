# ==========================================
# 檔名: run_tcav_v4_3_5fold.py
# 功能: 針對 v4.3 (方案 A：全 5-Fold 統一 cat_emb_init_std=0.20) 模型，自動依序對
#       「融合前 h_ecg_global」與「融合後 h_fused」執行 TCAV 推論、單折 BH-FDR 顯著性檢定與 5-Fold 跨折彙整
#       （確保 5 個 Fold 使用完全相同的概念樣本池、合成假影種子與 TopRisk_200_Ens 評估世代）
# 輸出 (存於 saved_models_dual_debiased_v4_3/tcav_analysis/):
#   1. tcav_v4_3_fold{1..5}_dual_layer_results.csv  (各 Fold 雙層 15 任務 x 6 概念完整統計表)
#   2. tcav_v4_3_5fold_dual_layer_all_folds.csv     (5-Fold 合併長表)
#   3. tcav_v4_3_5fold_dual_layer_summary.csv       (5-Fold 平均 ± 跨折 SD 與同向共識顯著性摘要表)
#   4. tcav_v4_3_5fold_dual_layer_heatmap.png       (5-Fold 融合前後並排快速檢視熱力圖，已修正 Colorbar 防重疊)
# ==========================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch

# 匯入 v4.3 訓練腳本中的模型與前處理工具 (請確保同目錄下有 train_atten_film_1DAE_v4_3.py)
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_atten_film_1DAE_v4_3 import (
    DebiasedPrehospitalCrossAttnNetV43,
    TASK_NAMES,
    extract_v3_trauma_matrices,
    inject_symmetric_limb_artifact,
)

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ==========================================
# 1. 路徑與 TCAV 實驗參數設定
# ==========================================
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
MODEL_DIR = DATA_DIR / "saved_models_dual_debiased_v4_3"
OUT_DIR = MODEL_DIR / "tcav_analysis"

DEFAULT_FOLDS = [1, 2, 3, 4, 5]
N_CAV_RUNS = 20                 # 每個概念在各 Fold 訓練 20 組獨立 CAV 以計算統計顯著性
CONCEPT_POOL_SIZE = 400         # 每個概念正/負樣本池抽樣上限 (每輪隨機抽 150 vs 150)
CAV_SAMPLES_PER_SIDE = 150
EVAL_MAX_SAMPLES = 300          # 每個任務計算方向導數的最大樣本數
BATCH_SIZE = 64
SEED = 42
CONSENSUS_MIN_FOLDS = 4         # 5-Fold 同向共識顯著性門檻 (預設 >= 4/5 Folds 各自通過 BH-FDR)
LAYERS = ["h_ecg_global", "h_fused"]
CONCEPT_ORDER = ["Tachycardia", "Elderly", "Shock_Index", "SI_orth_HR", "Limb_Artifact", "Trauma"]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def clear_device_cache(device):
    gc.collect()
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def apply_scaler(mat: np.ndarray, med: np.ndarray, mean: np.ndarray, std: np.ndarray, k: int, clip_v: float):
    out = mat.copy().astype(np.float32)
    if k > 0 and out.shape[1] > 0:
        sub = out[:, :k]
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            sub[nan_m] = np.take(med[:k], np.where(nan_m)[1])
        out[:, :k] = np.clip((sub - mean[:k]) / std[:k], -clip_v, clip_v)
    if out.shape[1] > k:
        out[:, k:] = np.nan_to_num(out[:, k:], nan=0.0)
    return out


def load_ecg_batch(ecg_mmap, npy_indices, transpose_needed: bool) -> torch.Tensor:
    arr = np.array(ecg_mmap[npy_indices], dtype=np.float32)
    if transpose_needed:
        arr = arr.transpose(0, 2, 1)  # (B, 12, 5000)
    return torch.from_numpy(arr)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


@torch.no_grad()
def extract_dual_layer_reps(
    model, ecg_mmap, transpose_needed, npy_idx_all,
    d_cont, c_cat, c_cont, sample_indices, device,
    inject_artifact=False, artifact_seed=None
) -> dict:
    """單次前向傳播同步擷取 h_ecg_global (N, 128) 與 h_fused (N, 128)。"""
    model.eval()
    captured = {}

    def _hook(_mod, _inp, out):
        captured["h_ecg_global"] = out.detach().cpu().numpy()

    handle = model.ecg_global_proj.register_forward_hook(_hook)
    feats_ecg, feats_fused = [], []
    try:
        for batch_i, start in enumerate(range(0, len(sample_indices), BATCH_SIZE)):
            idx = sample_indices[start:start + BATCH_SIZE]
            ecg = load_ecg_batch(ecg_mmap, npy_idx_all[idx], transpose_needed).to(device)
            if inject_artifact:
                # 固定每次 batch 的假影隨機種子，確保 5 個 Fold 看到一致的合成肢體假影分佈
                if artifact_seed is not None:
                    torch.manual_seed(artifact_seed + batch_i)
                dummy_y = torch.zeros((ecg.size(0), 15), device=device)
                ecg = inject_symmetric_limb_artifact(ecg, dummy_y, prob=1.0, amp_scale_pos=1.0)
            xd = torch.from_numpy(d_cont[idx]).to(device)
            xcc = torch.from_numpy(c_cat[idx]).to(device)
            xc = torch.from_numpy(c_cont[idx]).to(device)

            _, h_fused = model(ecg, xd, xcc, xc, grl_lambda=0.0, return_rep=True)
            feats_ecg.append(captured["h_ecg_global"])
            feats_fused.append(h_fused.detach().cpu().numpy())
    finally:
        handle.remove()

    return {
        "h_ecg_global": np.vstack(feats_ecg).astype(np.float32),
        "h_fused": np.vstack(feats_fused).astype(np.float32),
    }


def compute_dual_layer_gradients(
    model, ecg_mmap, transpose_needed, npy_idx_all,
    d_cont, c_cat, c_cont, sample_indices, task_idx: int, device
) -> dict:
    """單次反向傳播同步計算指定任務 logit 對 h_ecg_global 與 h_fused 的梯度。"""
    model.eval()
    captured = {}

    def _hook(_mod, _inp, out):
        out.retain_grad()
        captured["h_ecg_global"] = out

    handle = model.ecg_global_proj.register_forward_hook(_hook)
    grads_ecg, grads_fused = [], []
    try:
        for start in range(0, len(sample_indices), BATCH_SIZE):
            idx = sample_indices[start:start + BATCH_SIZE]
            ecg = load_ecg_batch(ecg_mmap, npy_idx_all[idx], transpose_needed).to(device)
            xd = torch.from_numpy(d_cont[idx]).to(device)
            xcc = torch.from_numpy(c_cat[idx]).to(device)
            xc = torch.from_numpy(c_cont[idx]).to(device)

            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits, h_fused = model(ecg, xd, xcc, xc, grl_lambda=0.0, return_rep=True)
                h_fused.retain_grad()
                target_sum = logits[:, task_idx].sum()
                target_sum.backward()

            grads_ecg.append(captured["h_ecg_global"].grad.detach().cpu().numpy())
            grads_fused.append(h_fused.grad.detach().cpu().numpy())
    finally:
        handle.remove()

    return {
        "h_ecg_global": np.vstack(grads_ecg).astype(np.float32),
        "h_fused": np.vstack(grads_fused).astype(np.float32),
    }


def train_cav_ensemble(pos_feats: np.ndarray, neg_feats: np.ndarray, n_runs: int = 20, seed: int = 42):
    """訓練多組線性 CAV，回傳正規化後的 CAV 矩陣 (n_runs, D) 與平均驗證準確率。"""
    rng = np.random.default_rng(seed)
    cavs, accs = [], []
    n_pos = min(CAV_SAMPLES_PER_SIDE, len(pos_feats))
    n_neg = min(CAV_SAMPLES_PER_SIDE, len(neg_feats))

    for r in range(n_runs):
        p_idx = rng.choice(len(pos_feats), size=n_pos, replace=(len(pos_feats) < n_pos))
        n_idx = rng.choice(len(neg_feats), size=n_neg, replace=(len(neg_feats) < n_neg))
        X = np.vstack([pos_feats[p_idx], neg_feats[n_idx]])
        y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])

        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed + r)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed + r)
        clf.fit(X_tr_s, y_tr)
        accs.append(float(clf.score(X_va_s, y_va)))

        w = clf.coef_[0] / (scaler.scale_ + 1e-8)
        w = w / (np.linalg.norm(w) + 1e-8)
        cavs.append(w.astype(np.float32))

    return np.stack(cavs, axis=0), float(np.mean(accs))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR 校正。"""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def build_model_from_cfg(cfg: dict, demo_cat_te, demo_cont_te_raw, clin_cat_te, clin_cont_te_raw, clin_cont_raw_k, num_tasks, device):
    return DebiasedPrehospitalCrossAttnNetV43(
        num_demo_cat=demo_cat_te.shape[1],
        num_demo_cont=demo_cont_te_raw.shape[1],
        num_clin_cat=clin_cat_te.shape[1],
        num_clin_cont=clin_cont_te_raw.shape[1],
        num_clin_cont_raw=clin_cont_raw_k,
        in_channels=int(cfg["in_channels"]),
        hidden_channels=int(cfg["hidden_channels"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        transformer_layers=int(cfg["transformer_layers"]),
        num_tasks=num_tasks,
        cat_num_embeddings=int(cfg["cat_num_embeddings"]),
        cat_emb_dim=int(cfg["cat_emb_dim"]),
        cat_emb_init_std=float(cfg.get("cat_emb_init_std", 0.20)),
        dropout=float(cfg["dropout"]),
        plr_n_frequencies=int(cfg["plr_n_frequencies"]),
        plr_embed_dim=int(cfg["plr_embed_dim"]),
        plr_sigma=float(cfg["plr_sigma"]),
        plr_init_gate=float(cfg["plr_init_gate"]),
        clin_col_dropout=float(cfg["clin_col_dropout"]),
        modality_dropout=float(cfg["modality_dropout"]),
        tab_zero_aug_prob=float(cfg["tab_zero_aug_prob"]),
        debias_age=bool(cfg["debias_age"]),
        dae_base_ch=int(cfg["dae_base_ch"]),
        qrs_gate_thresh=float(cfg["qrs_gate_thresh"]),
        qrs_gate_init_scale=float(cfg["qrs_gate_init_scale"]),
        ecg_clip_value=float(cfg["ecg_clip_value"]),
    ).to(device)


def run_single_fold_tcav(
    fold: int,
    cfg: dict,
    model_dir: Path,
    ecg_mmap,
    transpose_needed: bool,
    npy_idx_all: np.ndarray,
    demo_cat_te: np.ndarray,
    demo_cont_te_raw: np.ndarray,
    clin_cat_te: np.ndarray,
    clin_cont_te_raw: np.ndarray,
    clin_cont_raw_k: int,
    Y_test: np.ndarray,
    concept_pools: dict,
    art_idx: np.ndarray,
    task_eval_cohorts: dict,
    device,
    n_cav_runs: int = N_CAV_RUNS,
    seed: int = SEED,
) -> pd.DataFrame:
    """在指定 Fold 模型上同步計算雙層 CAV 與 15 項任務的 TCAV 顯著性統計。"""
    print(f"\n==========================================")
    print(f"🚀 [Fold {fold}] 啟動 v4.3 雙層 TCAV 推論 (h_ecg_global + h_fused)")
    print(f"==========================================")

    meta = np.load(model_dir / f"debiased_cross_attn_v4_3_fold{fold}_meta.npz")
    clip_v = float(cfg["cont_clip_value"])
    d_te = apply_scaler(
        demo_cont_te_raw, meta["demo_cont_median"], meta["demo_cont_mean"], meta["demo_cont_std"],
        k=demo_cont_te_raw.shape[1], clip_v=clip_v,
    )
    c_te = apply_scaler(
        clin_cont_te_raw, meta["clin_cont_median"], meta["clin_cont_mean"], meta["clin_cont_std"],
        k=int(meta["clin_cont_raw_k"]), clip_v=clip_v,
    )

    model = build_model_from_cfg(
        cfg, demo_cat_te, demo_cont_te_raw, clin_cat_te, clin_cont_te_raw,
        clin_cont_raw_k, Y_test.shape[1], device
    )
    ckpt_path = model_dir / f"debiased_cross_attn_v4_3_fold{fold}.pth"
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    model.eval()
    init_std_meta = float(meta["cat_emb_init_std"].item()) if "cat_emb_init_std" in meta else float(cfg.get("cat_emb_init_std", 0.20))
    print(f"✅ [Fold {fold}] 成功載入權重: {ckpt_path.name} (init_std={init_std_meta:.2f})")

    cav_dict = {layer: {} for layer in LAYERS}
    cav_acc_dict = {layer: {} for layer in LAYERS}

    print(f"--- [Fold {fold}] 階段 1: 同步萃取雙層概念表徵並訓練線性 CAV (N={n_cav_runs}) ---")
    for c_name, (pos_idx, neg_idx) in concept_pools.items():
        pos_reps = extract_dual_layer_reps(
            model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_te, c_te, pos_idx, device
        )
        neg_reps = extract_dual_layer_reps(
            model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_te, c_te, neg_idx, device
        )
        acc_strs = []
        for layer in LAYERS:
            cavs, acc = train_cav_ensemble(pos_reps[layer], neg_reps[layer], n_runs=n_cav_runs, seed=seed)
            cav_dict[layer][c_name] = cavs
            cav_acc_dict[layer][c_name] = acc
            acc_strs.append(f"{layer}={acc:.3f}")
        print(f"  • {c_name:14s} | CAV Acc: {' | '.join(acc_strs)}")

    # 各層獨立正交化 Shock Index ⊥ Tachycardia
    for layer in LAYERS:
        v_si = cav_dict[layer]["Shock_Index"]
        v_hr = cav_dict[layer]["Tachycardia"]
        proj = np.sum(v_si * v_hr, axis=1, keepdims=True) * v_hr
        v_orth = v_si - proj
        v_orth = v_orth / (np.linalg.norm(v_orth, axis=1, keepdims=True) + 1e-8)
        cav_dict[layer]["SI_orth_HR"] = v_orth.astype(np.float32)
        cav_acc_dict[layer]["SI_orth_HR"] = cav_acc_dict[layer]["Shock_Index"]

    # Limb Artifact 概念 (同批樣本注入假影 vs 原始乾淨)
    art_pos_reps = extract_dual_layer_reps(
        model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_te, c_te, art_idx, device,
        inject_artifact=True, artifact_seed=seed + 1000
    )
    art_neg_reps = extract_dual_layer_reps(
        model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_te, c_te, art_idx, device,
        inject_artifact=False
    )
    acc_strs = []
    for layer in LAYERS:
        cavs_art, acc_art = train_cav_ensemble(art_pos_reps[layer], art_neg_reps[layer], n_runs=n_cav_runs, seed=seed)
        cav_dict[layer]["Limb_Artifact"] = cavs_art
        cav_acc_dict[layer]["Limb_Artifact"] = acc_art
        acc_strs.append(f"{layer}={acc_art:.3f}")
    print(f"  • {'Limb_Artifact':14s} | CAV Acc: {' | '.join(acc_strs)}")

    print(f"--- [Fold {fold}] 階段 2: 計算 15 項任務雙層方向導數與 TCAV 顯著性 ---")
    rows = []
    for t_i, t_name in enumerate(TASK_NAMES):
        eval_idx, eval_src = task_eval_cohorts[t_name]
        dual_grads = compute_dual_layer_gradients(
            model, ecg_mmap, transpose_needed, npy_idx_all,
            d_te, clin_cat_te, c_te, eval_idx, task_idx=t_i, device=device
        )

        for layer in LAYERS:
            grads = dual_grads[layer]
            for c_name in CONCEPT_ORDER:
                dd = grads @ cav_dict[layer][c_name].T
                tcav_scores = np.mean(dd > 0.0, axis=0)
                mean_s = float(np.mean(tcav_scores))
                std_s = float(np.std(tcav_scores, ddof=1))
                _, pval = stats.ttest_1samp(tcav_scores, popmean=0.5)
                pval = float(pval) if np.isfinite(pval) else 1.0

                rows.append({
                    "fold": fold,
                    "layer": layer,
                    "task_id": f"Task_{t_i+1:02d}",
                    "task_name": t_name,
                    "eval_source": eval_src,
                    "n_eval": int(len(eval_idx)),
                    "concept": c_name,
                    "cav_acc": cav_acc_dict[layer][c_name],
                    "tcav_mean": mean_s,
                    "tcav_std": std_s,
                    "p_value": pval,
                })
        print(f"  ✅ [Fold {fold}] Task {t_i+1:02d} ({t_name:36s}) | N={len(eval_idx)} ({eval_src})")

    df_fold = pd.DataFrame(rows)
    df_fold["fdr_q"] = 1.0
    for layer in LAYERS:
        m = df_fold["layer"] == layer
        df_fold.loc[m, "fdr_q"] = bh_fdr(df_fold.loc[m, "p_value"].values)

    del model
    clear_device_cache(device)
    return df_fold


def aggregate_5fold_results(all_df: pd.DataFrame, consensus_min_folds: int = CONSENSUS_MIN_FOLDS) -> pd.DataFrame:
    """
    彙整 5-Fold 雙層 TCAV 結果：
      - 計算跨折平均 tcav_mean、跨折標準差 tcav_sd_interfold、5-Fold 平均 CAV 驗證準確率 cav_acc_mean ± cav_acc_sd
      - 同向共識顯著性 (consensus_stars)：至少 >= consensus_min_folds 個 Fold 與 5-Fold 平均同向且各自通過 BH-FDR
    """
    summary_rows = []
    for layer in LAYERS:
        for t_i, t_name in enumerate(TASK_NAMES):
            for c_name in CONCEPT_ORDER:
                g = all_df[
                    (all_df["layer"] == layer)
                    & (all_df["task_name"] == t_name)
                    & (all_df["concept"] == c_name)
                ]
                if g.empty:
                    continue

                n_folds = int(len(g))
                tcav_mean = float(g["tcav_mean"].mean())
                tcav_sd = float(g["tcav_mean"].std(ddof=1)) if n_folds > 1 else 0.0
                tcav_within = float(g["tcav_std"].mean()) if "tcav_std" in g.columns else np.nan

                cav_acc_mean = float(g["cav_acc"].mean())
                cav_acc_sd = float(g["cav_acc"].std(ddof=1)) if n_folds > 1 else 0.0
                cav_acc_min = float(g["cav_acc"].min())

                # 同向共識檢定 (避免正負相反的 Fold 互相抵銷仍被誤標顯著)
                overall_dir = 1.0 if tcav_mean >= 0.5 else -1.0
                same_dir = ((g["tcav_mean"] - 0.5) * overall_dir) > 0.0
                n_same_dir = int(same_dir.sum())
                n_sig_05 = int((same_dir & (g["fdr_q"] < 0.05)).sum())
                n_sig_01 = int((same_dir & (g["fdr_q"] < 0.01)).sum())
                n_sig_001 = int((same_dir & (g["fdr_q"] < 0.001)).sum())

                eff_min = min(consensus_min_folds, n_folds)
                if n_sig_001 >= eff_min:
                    stars = "***"
                elif n_sig_01 >= eff_min:
                    stars = "**"
                elif n_sig_05 >= eff_min:
                    stars = "*"
                else:
                    stars = ""

                sources = g["eval_source"].astype(str).tolist()
                n_toprisk = sum(s.startswith("TopRisk") for s in sources)
                eval_src = sources[0] if len(set(sources)) == 1 else (
                    f"TopRisk_Mixed({n_toprisk}/{n_folds})" if n_toprisk > 0 else sources[0]
                )

                summary_rows.append({
                    "layer": layer,
                    "task_id": f"Task_{t_i+1:02d}",
                    "task_name": t_name,
                    "eval_source": eval_src,
                    "n_eval": int(round(g["n_eval"].mean())) if "n_eval" in g.columns else 0,
                    "concept": c_name,
                    "n_folds": n_folds,
                    "cav_acc_mean": cav_acc_mean,
                    "cav_acc_sd": cav_acc_sd,
                    "cav_acc_min": cav_acc_min,
                    "tcav_mean": tcav_mean,
                    "tcav_sd_interfold": tcav_sd,
                    "tcav_min": float(g["tcav_mean"].min()),
                    "tcav_max": float(g["tcav_mean"].max()),
                    "tcav_std_within_mean": tcav_within,
                    "fdr_q_median": float(g["fdr_q"].median()),
                    "fdr_q_max": float(g["fdr_q"].max()),
                    "n_same_dir": n_same_dir,
                    "n_sig_05": n_sig_05,
                    "n_sig_01": n_sig_01,
                    "n_sig_001": n_sig_001,
                    "consensus_stars": stars,
                })

    return pd.DataFrame(summary_rows)


def plot_dual_layer_5fold_quick_heatmap(
    df_sum: pd.DataFrame,
    save_path: Path,
    consensus_min_folds: int = CONSENSUS_MIN_FOLDS,
):
    """繪製 5-Fold 平均 h_ecg_global (左) 與 h_fused (右) 快速檢視熱力圖（獨立 GridSpec Colorbar 零重疊）。"""
    n_folds_total = int(df_sum["n_folds"].max())
    fig = plt.figure(figsize=(20.5, 9.8), facecolor="white")
    gs = fig.add_gridspec(
        1, 5,
        width_ratios=[1.0, 0.05, 1.0, 0.035, 0.032],
        wspace=0.0,
        left=0.145, right=0.925, top=0.86, bottom=0.155,
    )
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 2], sharey=ax_left)
    cax = fig.add_subplot(gs[0, 4])
    axes = [ax_left, ax_right]

    layer_titles = {
        "h_ecg_global": "Pre-Fusion ECG 表徵 (h_ecg_global)",
        "h_fused": "Post-Fusion 多模態表徵 (h_fused)",
    }

    im = None
    for panel_idx, (ax, layer) in enumerate(zip(axes, LAYERS)):
        sub = df_sum[df_sum["layer"] == layer]
        piv_score = sub.pivot(index="task_name", columns="concept", values="tcav_mean").loc[TASK_NAMES, CONCEPT_ORDER]
        piv_sd = sub.pivot(index="task_name", columns="concept", values="tcav_sd_interfold").loc[TASK_NAMES, CONCEPT_ORDER]
        piv_stars = sub.pivot(index="task_name", columns="concept", values="consensus_stars").loc[TASK_NAMES, CONCEPT_ORDER].fillna("")
        acc_m_map = sub.groupby("concept")["cav_acc_mean"].first().to_dict()
        acc_s_map = sub.groupby("concept")["cav_acc_sd"].first().to_dict()

        im = ax.imshow(piv_score.values, cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")

        x_labels = []
        for c in CONCEPT_ORDER:
            m_pct = acc_m_map[c] * 100.0
            s_pct = acc_s_map[c] * 100.0
            weak_tag = " [弱]" if m_pct < 60.0 else ""
            x_labels.append(f"{c}\n({m_pct:.1f}±{s_pct:.1f}%{weak_tag})")

        ax.set_xticks(np.arange(len(CONCEPT_ORDER)))
        ax.set_xticklabels(x_labels, fontsize=8.4, fontweight="bold", rotation=16, ha="right")

        for r in range(len(TASK_NAMES)):
            for c_idx, c_name in enumerate(CONCEPT_ORDER):
                val = piv_score.values[r, c_idx]
                sd = piv_sd.values[r, c_idx]
                stars = str(piv_stars.values[r, c_idx])
                is_weak = (acc_m_map[c_name] < 0.60)
                txt_color = "white" if (val >= 0.72 or val <= 0.28) else "#1A1A1A"
                alpha_txt = 0.50 if is_weak else 1.0
                ax.text(
                    c_idx, r, f"{val:.2f}{stars}\n±{sd:.2f}",
                    ha="center", va="center", color=txt_color, alpha=alpha_txt,
                    fontsize=7.8, fontweight="bold" if (stars and not is_weak) else "normal",
                )

        ax.set_title(layer_titles[layer], fontsize=12.5, fontweight="bold", pad=10)
        if panel_idx == 1:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", left=False)

    ax_left.set_yticks(np.arange(len(TASK_NAMES)))
    ax_left.set_yticklabels(
        [f"T{i+1:02d} {t.replace('deterioration_', '')}" for i, t in enumerate(TASK_NAMES)],
        fontsize=9.3, fontweight="bold",
    )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("5-Fold Mean TCAV Score (0.5 = 無方向性敏感)", fontweight="bold")
    fig.suptitle(
        f"v4.3 ({n_folds_total}-Fold 平均 ± SD) — 融合前後 TCAV 顯著性對比 (h_ecg_global vs. h_fused)\n"
        f"(同向共識 ≥ {consensus_min_folds}/{n_folds_total} Folds BH-FDR: * q<0.05, ** q<0.01, *** q<0.001 | 每折 N={N_CAV_RUNS} CAV runs | [弱] 表示平均 CAV Acc < 60%)",
        fontsize=13.0, fontweight="bold", y=0.965,
    )
    fig.savefig(save_path, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"📊 已輸出 5-Fold 雙層對比快速檢視熱力圖: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="v4.3 5-Fold 雙層 TCAV 自動推論與跨折彙整腳本")
    parser.add_argument("--folds", type=int, nargs="+", default=DEFAULT_FOLDS, help="要執行的 Fold 清單（預設 1 2 3 4 5）")
    parser.add_argument("--data_dir", type=str, default=str(DATA_DIR), help="資料根目錄")
    parser.add_argument("--model_dir", type=str, default=str(MODEL_DIR), help="v4.3 模型目錄")
    parser.add_argument("--out_dir", type=str, default="", help="輸出目錄（預設為 model_dir/tcav_analysis）")
    parser.add_argument("--n_cav_runs", type=int, default=N_CAV_RUNS, help="每折每個概念的 CAV 訓練次數（預設 20）")
    parser.add_argument("--consensus_min_folds", type=int, default=CONSENSUS_MIN_FOLDS, help="星號共識門檻（預設 >= 4/5 Folds）")
    parser.add_argument("--skip_existing", action="store_true", help="若某 Fold 的 CSV 已存在則直接讀取不重跑")
    parser.add_argument("--aggregate_only", action="store_true", help="僅彙整現有的 Fold 1–5 CSV，不執行模型推論")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (model_dir / "tcav_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_dfs = []

    if args.aggregate_only:
        print("📂 僅執行 v4.3 5-Fold CSV 彙整模式 (--aggregate_only)...")
        for fold in args.folds:
            csv_path = out_dir / f"tcav_v4_3_fold{fold}_dual_layer_results.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"❌ 找不到 Fold {fold} 結果檔: {csv_path}")
            df_f = pd.read_csv(csv_path)
            df_f["fold"] = fold
            fold_dfs.append(df_f)
    else:
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        device = get_device()
        print(f"⚙️  啟動 v4.3 5-Fold 雙層 TCAV 流水線 | Device={device} | Folds={args.folds} | N_CAV_RUNS={args.n_cav_runs}")

        with open(model_dir / "v4_3_run_config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)
        with open(data_dir / "feature_schema_v3_trauma.json", "r", encoding="utf-8") as f:
            schema = json.load(f)

        # 1. 單次載入 Hold-out Test Set 與 ECG memmap（5 個 Fold 共用）
        df_test = pd.read_pickle(data_dir / "test_df_v3_trauma.pkl").reset_index(drop=True)
        ecg_mmap = np.load(data_dir / "mimic_ecg.npy", mmap_mode="r")
        transpose_needed = (ecg_mmap.shape[1] == 5000)
        npy_idx_all = df_test["npy_index"].values.astype(np.int64)

        (
            demo_cat_te, demo_cont_te_raw, clin_cat_te, clin_cont_te_raw,
            Y_test, clin_cont_raw_k, derived_names, _kept_clin_cat_names
        ) = extract_v3_trauma_matrices(
            df_test, schema,
            add_derived=cfg["use_derived_vitals"],
            use_missing_flags=cfg["use_missing_flags"],
            drop_esi=cfg["drop_esi"],
            use_trauma=cfg["use_trauma"],
        )

        # 2. 預先建立全 5-Fold 共用的概念正負樣本池與評估世代（消除跨折抽樣雜訊）
        orig_raw_k = int(schema["clin_cont_raw_count"])
        raw_names = schema["clin_cont_features"][:orig_raw_k] + derived_names
        hr_col = clin_cont_te_raw[:, raw_names.index("vitals_heartrate_first")]
        si_col = clin_cont_te_raw[:, raw_names.index("derived_shock_index")]
        age_col = demo_cont_te_raw[:, 0]
        trauma_col = df_test["is_trauma"].values

        rng = np.random.default_rng(SEED)

        def _pick(mask):
            idx = np.where(mask)[0]
            return rng.choice(idx, size=min(CONCEPT_POOL_SIZE, len(idx)), replace=False)

        concept_pools = {
            "Tachycardia": (_pick(hr_col >= 100.0), _pick((hr_col >= 60.0) & (hr_col <= 90.0))),
            "Elderly": (_pick(age_col >= 75.0), _pick((age_col > 0.0) & (age_col <= 50.0))),
            "Shock_Index": (_pick(si_col >= 0.90), _pick((si_col > 0.0) & (si_col <= 0.70))),
            "Trauma": (_pick(trauma_col == 1), _pick(trauma_col == 0)),
        }
        art_idx = rng.choice(len(df_test), size=CONCEPT_POOL_SIZE, replace=False)

        # 計算 v4.3 5-Fold Ensemble 機率空間平均，為極稀有任務 (<30 例) 建立全 5-Fold 一致的 TopRisk_200 世代
        ens_probs_list = []
        for f_idx in args.folds:
            m_tmp = np.load(model_dir / f"debiased_cross_attn_v4_3_fold{f_idx}_meta.npz")
            ens_probs_list.append(sigmoid_np(m_tmp["test_logits_raw"]))
        ens_probs_mean = np.mean(ens_probs_list, axis=0)

        task_eval_cohorts = {}
        for t_i, t_name in enumerate(TASK_NAMES):
            pos_idx = np.where(Y_test[:, t_i] == 1)[0]
            if len(pos_idx) >= 30:
                eval_idx = rng.choice(pos_idx, size=min(EVAL_MAX_SAMPLES, len(pos_idx)), replace=False)
                eval_src = "GT_Pos"
            else:
                eval_idx = np.argsort(-ens_probs_mean[:, t_i])[:200]
                eval_src = "TopRisk_200_Ens"
            task_eval_cohorts[t_name] = (eval_idx, eval_src)

        # 3. 逐一執行各 Fold 並保存單折 CSV
        for fold in args.folds:
            fold_csv_path = out_dir / f"tcav_v4_3_fold{fold}_dual_layer_results.csv"
            if args.skip_existing and fold_csv_path.exists():
                print(f"⏭️  [Fold {fold}] 已存在結果檔，略過推論並直接載入: {fold_csv_path.name}")
                df_f = pd.read_csv(fold_csv_path)
                df_f["fold"] = fold
                fold_dfs.append(df_f)
                continue

            df_f = run_single_fold_tcav(
                fold=fold,
                cfg=cfg,
                model_dir=model_dir,
                ecg_mmap=ecg_mmap,
                transpose_needed=transpose_needed,
                npy_idx_all=npy_idx_all,
                demo_cat_te=demo_cat_te,
                demo_cont_te_raw=demo_cont_te_raw,
                clin_cat_te=clin_cat_te,
                clin_cont_te_raw=clin_cont_te_raw,
                clin_cont_raw_k=clin_cont_raw_k,
                Y_test=Y_test,
                concept_pools=concept_pools,
                art_idx=art_idx,
                task_eval_cohorts=task_eval_cohorts,
                device=device,
                n_cav_runs=args.n_cav_runs,
                seed=SEED,
            )
            df_f.to_csv(fold_csv_path, index=False)
            print(f"💾 [Fold {fold}] 單折結果已儲存: {fold_csv_path.name}")
            fold_dfs.append(df_f)

    # 4. 彙整 5-Fold 長表與統計摘要表，並繪製快速檢視熱力圖
    all_df = pd.concat(fold_dfs, ignore_index=True)
    summary_df = aggregate_5fold_results(all_df, consensus_min_folds=args.consensus_min_folds)

    all_csv_path = out_dir / "tcav_v4_3_5fold_dual_layer_all_folds.csv"
    sum_csv_path = out_dir / "tcav_v4_3_5fold_dual_layer_summary.csv"
    png_path = out_dir / "tcav_v4_3_5fold_dual_layer_heatmap.png"

    all_df.to_csv(all_csv_path, index=False)
    summary_df.to_csv(sum_csv_path, index=False)
    plot_dual_layer_5fold_quick_heatmap(summary_df, png_path, consensus_min_folds=args.consensus_min_folds)

    print("\n🎉 v4.3 5-Fold 雙層 TCAV 推論與彙整全部完成！輸出檔案:")
    print(f"  1. 5-Fold 合併長表 : {all_csv_path}")
    print(f"  2. 5-Fold 統計摘要 : {sum_csv_path}")
    print(f"  3. 快速檢視熱力圖  : {png_path}")
    print("👉 接著請執行 plot_tcav_dual_layer_5fold_v4_3_pub.py 產出論文投稿級向量 PDF 與跨折穩定性附圖。")


if __name__ == "__main__":
    main()
