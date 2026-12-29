# ==========================================
# 檔名: diagnose_trauma_cav_5fold_v4_3.py
# 功能: 針對 v4.3 (方案 A：全 5-Fold 統一 cat_emb_init_std=0.20) 模型，複驗 Trauma 特徵跨折一致性：
#   Check 1: 檢查各 Fold 權重檔 (.pth) 之 clin_cat_embeddings 尺度 (排除 index=0 缺值位) 與精準 Trauma(Non vs Pos) Token L2 距離
#   Check 2: 線性探針 (LogReg) vs. 非線性探針 (RBF-SVM) 對比（驗證線性可分度是否於全 5 折收斂）
#   Check 3: 反事實干預測試 (固定 ECG 與生命徵象，僅翻轉 is_trauma 0 <-> 1)，量測 ||Δh_fused|| 與 |Δprob|
#   Check 4: 計算 h_fused 中 Trauma 正負兩群的訊噪比 (Fisher Ratio = ||μ1-μ0|| / pooled_std)
#   自動驗收: 結尾印出 5 折最大/最小比值與 v4.2 歷史基線對照，確認是否消除 16 倍兩極化落差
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
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_atten_film_1DAE_v4_3 import (
    DebiasedPrehospitalCrossAttnNetV43,
    TASK_NAMES,
    extract_v3_trauma_matrices,
)

DEFAULT_DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
DEFAULT_MODEL_DIR = DEFAULT_DATA_DIR / "saved_models_dual_debiased_v4_3"

FOLDS = [1, 2, 3, 4, 5]
POOL_SIZE = 400
BATCH_SIZE = 64
SEED = 42


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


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
        arr = arr.transpose(0, 2, 1)
    return torch.from_numpy(arr)


@torch.no_grad()
def forward_hfused_and_probs(model, ecg_mmap, transpose_needed, npy_idx_all, d_cont, c_cat, c_cont, indices, device):
    model.eval()
    reps, probs = [], []
    for start in range(0, len(indices), BATCH_SIZE):
        idx = indices[start:start + BATCH_SIZE]
        ecg = load_ecg_batch(ecg_mmap, npy_idx_all[idx], transpose_needed).to(device)
        xd = torch.from_numpy(d_cont[idx]).to(device)
        xcc = torch.from_numpy(c_cat[idx]).to(device)
        xc = torch.from_numpy(c_cont[idx]).to(device)
        logits, h_fused = model(ecg, xd, xcc, xc, grl_lambda=0.0, return_rep=True)
        reps.append(h_fused.detach().cpu().numpy())
        probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.vstack(reps).astype(np.float32), np.vstack(probs).astype(np.float32)


def inspect_trauma_weights(
    state_dict: dict,
    trauma_cat_col: int | None,
    val_non: int = 1,
    val_pos: int = 2,
):
    """掃描 clin_cat_embeddings 權重尺度 (排除 index=0 缺值位，對齊訓練腳本健檢口徑) 與精準 Trauma Token 距離。"""
    cat_emb_keys = [
        k for k in state_dict.keys()
        if ("clin_cat_embeddings" in k and k.endswith(".weight"))
        or ("clin_cat" in k and "weight" in k)
    ]
    cat_emb_keys = list(dict.fromkeys(cat_emb_keys))

    all_emb_std = []
    trauma_emb_dist = np.nan
    trauma_emb_rms = np.nan

    for k in cat_emb_keys:
        w = state_dict[k].detach().float().cpu().numpy()
        # 排除 index=0 (缺值／tab_zero_aug 保留位)，與 train_atten_film_1DAE_v4_3.py 健檢口徑完全對齊
        w_eff = w[1:] if (w.ndim == 2 and w.shape[0] > 1) else w
        all_emb_std.append(float(np.std(w_eff)))

    if trauma_cat_col is not None and len(cat_emb_keys) > 0:
        matched = [k for k in cat_emb_keys if f".{trauma_cat_col}." in k]
        w_tr = None
        if matched:
            w_tr = state_dict[matched[0]].detach().float().cpu().numpy()
        elif len(cat_emb_keys) == 1:
            w_tr = state_dict[cat_emb_keys[0]].detach().float().cpu().numpy()

        if w_tr is not None and w_tr.ndim == 2 and max(val_non, val_pos) < w_tr.shape[0]:
            trauma_emb_dist = float(np.linalg.norm(w_tr[val_pos] - w_tr[val_non]))
            trauma_emb_rms = float(np.linalg.norm(w_tr[1:]) / np.sqrt(w_tr[1:].size))

    return {
        "n_cat_emb_tensors": len(cat_emb_keys),
        "cat_emb_mean_std": float(np.mean(all_emb_std)) if all_emb_std else np.nan,
        "trauma_emb_dist": trauma_emb_dist,
        "trauma_emb_rms": trauma_emb_rms,
    }


def main():
    parser = argparse.ArgumentParser(description="v4.3 5-Fold Trauma 表徵與反事實干預一致性診斷腳本")
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR), help="資料根目錄")
    parser.add_argument("--model_dir", type=str, default=str(DEFAULT_MODEL_DIR), help="v4.3 模型目錄")
    parser.add_argument("--folds", type=int, nargs="+", default=FOLDS, help="要檢驗的 Fold 清單（預設 1 2 3 4 5）")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    out_csv = model_dir / "tcav_analysis" / "diagnose_trauma_5fold_v4_3_report.csv"

    device = get_device()
    rng = np.random.default_rng(SEED)

    with open(model_dir / "v4_3_run_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(data_dir / "feature_schema_v3_trauma.json", "r", encoding="utf-8") as f:
        schema = json.load(f)

    print(
        f"🚀 啟動 v4.3 5-Fold Trauma 診斷 | Device={device} | "
        f"Config init_std={cfg.get('cat_emb_init_std', 'N/A')} | Folds={args.folds}"
    )

    df_test = pd.read_pickle(data_dir / "test_df_v3_trauma.pkl").reset_index(drop=True)
    ecg_mmap = np.load(data_dir / "mimic_ecg.npy", mmap_mode="r")
    transpose_needed = (ecg_mmap.shape[1] == 5000)
    npy_idx_all = df_test["npy_index"].values.astype(np.int64)

    (
        demo_cat_te, demo_cont_te_raw, clin_cat_te, clin_cont_te_raw,
        Y_test, clin_cont_raw_k, derived_names, kept_clin_cat_names
    ) = extract_v3_trauma_matrices(
        df_test, schema,
        add_derived=cfg["use_derived_vitals"],
        use_missing_flags=cfg["use_missing_flags"],
        drop_esi=cfg["drop_esi"],
        use_trauma=cfg["use_trauma"],
    )

    # 自動偵測 is_trauma 所在分支（clin_cat 或 clin_cont）
    trauma_cat_col = None
    for i, name in enumerate(kept_clin_cat_names):
        if "trauma" in str(name).lower():
            trauma_cat_col = i
            break

    orig_raw_k = int(schema["clin_cont_raw_count"])
    raw_names = schema["clin_cont_features"][:orig_raw_k] + derived_names
    trauma_cont_col = None
    for i, name in enumerate(raw_names):
        if "trauma" in str(name).lower():
            trauma_cont_col = i
            break

    if trauma_cat_col is None and trauma_cont_col is None:
        is_tr_vec = df_test["is_trauma"].values.astype(np.float32)
        for j in range(clin_cont_te_raw.shape[1]):
            if np.allclose(np.nan_to_num(clin_cont_te_raw[:, j]), is_tr_vec):
                trauma_cont_col = j
                break

    print(f"🔎 偵測結果 | kept_clin_cat_names={kept_clin_cat_names}")
    print(f"🔎 trauma_cat_col={trauma_cat_col} | trauma_cont_col={trauma_cont_col}")

    trauma_col = df_test["is_trauma"].values
    pos_idx = rng.choice(np.where(trauma_col == 1)[0], size=min(POOL_SIZE, int((trauma_col == 1).sum())), replace=False)
    neg_idx = rng.choice(np.where(trauma_col == 0)[0], size=min(POOL_SIZE, int((trauma_col == 0).sum())), replace=False)
    cf_idx = neg_idx[:200]  # 反事實測試固定取 200 筆非創傷樣本，強制翻轉成創傷

    clin_cat_t0 = clin_cat_te.copy()
    clin_cat_t1 = clin_cat_te.copy()
    clin_cont_raw_t0 = clin_cont_te_raw.copy()
    clin_cont_raw_t1 = clin_cont_te_raw.copy()

    val_non, val_pos = 1, 2
    if trauma_cat_col is not None:
        val_non = int(np.median(clin_cat_te[trauma_col == 0, trauma_cat_col]))
        val_pos = int(np.median(clin_cat_te[trauma_col == 1, trauma_cat_col]))
        print(f"🔎 clin_cat trauma 類別編碼: Non-Trauma={val_non}, Trauma={val_pos}")
        clin_cat_t0[:, trauma_cat_col] = val_non
        clin_cat_t1[:, trauma_cat_col] = val_pos
    elif trauma_cont_col is not None:
        clin_cont_raw_t0[:, trauma_cont_col] = 0.0
        clin_cont_raw_t1[:, trauma_cont_col] = 1.0

    idx_t03 = TASK_NAMES.index("deterioration_vasopressors")
    idx_t06 = TASK_NAMES.index("deterioration_cardiac_arrest")
    idx_t14 = TASK_NAMES.index("deterioration_mortality_365d")

    records = []
    for fold in args.folds:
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
        c_t0 = apply_scaler(
            clin_cont_raw_t0, meta["clin_cont_median"], meta["clin_cont_mean"], meta["clin_cont_std"],
            k=int(meta["clin_cont_raw_k"]), clip_v=clip_v,
        )
        c_t1 = apply_scaler(
            clin_cont_raw_t1, meta["clin_cont_median"], meta["clin_cont_mean"], meta["clin_cont_std"],
            k=int(meta["clin_cont_raw_k"]), clip_v=clip_v,
        )

        model = DebiasedPrehospitalCrossAttnNetV43(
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
            num_tasks=Y_test.shape[1],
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

        ckpt_path = model_dir / f"debiased_cross_attn_v4_3_fold{fold}.pth"
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=True)
        model.eval()

        # Check 1: 權重尺度與精準 Trauma Token 距離
        w_info = inspect_trauma_weights(sd, trauma_cat_col, val_non=val_non, val_pos=val_pos)

        # Check 2 & 4: 線性探針 vs. RBF-SVM + Fisher SNR
        h_pos, _ = forward_hfused_and_probs(model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_te, c_te, pos_idx, device)
        h_neg, _ = forward_hfused_and_probs(model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_te, c_te, neg_idx, device)

        X = np.vstack([h_pos, h_neg])
        y = np.concatenate([np.ones(len(h_pos)), np.zeros(len(h_neg))])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

        lin_acc = float(cross_val_score(
            make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
            X, y, cv=cv
        ).mean())
        rbf_acc = float(cross_val_score(
            make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma="scale")),
            X, y, cv=cv
        ).mean())

        centroid_dist = float(np.linalg.norm(h_pos.mean(axis=0) - h_neg.mean(axis=0)))
        within_rms = float(np.sqrt(0.5 * (np.sum(np.var(h_pos, axis=0)) + np.sum(np.var(h_neg, axis=0)))))
        fisher_snr = centroid_dist / (within_rms + 1e-8)

        # Check 3: 反事實干預 (固定 ECG 與生命徵象，僅翻轉 is_trauma 0 -> 1)
        h_t0, p_t0 = forward_hfused_and_probs(model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_t0, c_t0, cf_idx, device)
        h_t1, p_t1 = forward_hfused_and_probs(model, ecg_mmap, transpose_needed, npy_idx_all, d_te, clin_cat_t1, c_t1, cf_idx, device)

        dh_l2 = float(np.linalg.norm(h_t1 - h_t0, axis=1).mean())
        h_norm = float(np.linalg.norm(h_t0, axis=1).mean())
        dh_rel = dh_l2 / (h_norm + 1e-8)

        dp_all = float(np.abs(p_t1 - p_t0).mean())
        dp_t03 = float((p_t1[:, idx_t03] - p_t0[:, idx_t03]).mean())
        dp_t06 = float((p_t1[:, idx_t06] - p_t0[:, idx_t06]).mean())
        dp_t14 = float((p_t1[:, idx_t14] - p_t0[:, idx_t14]).mean())

        rec = {
            "fold": fold,
            "lin_acc": lin_acc,
            "rbf_acc": rbf_acc,
            "nonlin_gain": rbf_acc - lin_acc,
            "fisher_snr": fisher_snr,
            "cat_emb_std": w_info["cat_emb_mean_std"],
            "trauma_emb_dist": w_info["trauma_emb_dist"],
            "cf_dh_l2": dh_l2,
            "cf_dh_rel_pct": dh_rel * 100.0,
            "cf_abs_dprob_all": dp_all,
            "cf_dprob_T03_vaso": dp_t03,
            "cf_dprob_T06_arrest": dp_t06,
            "cf_dprob_T14_m365": dp_t14,
        }
        records.append(rec)
        print(
            f"[Fold {fold}] Lin={lin_acc*100:.1f}% | RBF={rbf_acc*100:.1f}% | "
            f"SNR={fisher_snr:.3f} | EmbStd={w_info['cat_emb_mean_std']:.4f} | "
            f"TrDist={w_info['trauma_emb_dist']:.4f} | Δh_rel={dh_rel*100:.2f}% | |Δp|={dp_all:.4f}"
        )

        del model, sd
        gc.collect()
        if device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    df_out = pd.DataFrame(records)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)

    print("\n================ v4.3 5-Fold Trauma 一致性診斷總表 ================")
    print(df_out.round(4).to_string(index=False))

    # 自動驗收摘要 (對標 v4.2 歷史失衡指標)
    lin_min, lin_max = df_out["lin_acc"].min() * 100.0, df_out["lin_acc"].max() * 100.0
    emb_ratio = df_out["cat_emb_std"].max() / max(df_out["cat_emb_std"].min(), 1e-8)
    dh_ratio = df_out["cf_dh_rel_pct"].max() / max(df_out["cf_dh_rel_pct"].min(), 1e-8)
    dp_ratio = df_out["cf_abs_dprob_all"].max() / max(df_out["cf_abs_dprob_all"].min(), 1e-8)

    print("\n================ v4.3 跨折收斂自動驗收 ================")
    print(f"• 線性探針準確率 (lin_acc) : {df_out['lin_acc'].mean()*100:.1f}% ± {df_out['lin_acc'].std(ddof=1)*100:.1f}% "
          f"(區間 {lin_min:.1f}%–{lin_max:.1f}% | 門檻 ≥ 85%: {'✅ 通過' if lin_min >= 85.0 else '⚠️ 留意'})")
    print(f"• Embedding 尺度 max/min  : {emb_ratio:.2f}x (v4.2 曾為 16.4x | {'✅ 收斂' if emb_ratio <= 2.0 else '⚠️ 偏大'})")
    print(f"• 反事實 Δh_rel max/min   : {dh_ratio:.2f}x (v4.2 曾為 8.0x  | {'✅ 收斂' if dh_ratio <= 2.0 else '⚠️ 偏大'})")
    print(f"• 反事實 |Δp| max/min     : {dp_ratio:.2f}x (v4.2 曾為 10.8x | {'✅ 收斂' if dp_ratio <= 2.5 else '⚠️ 偏大'})")
    print(f"\n💾 v4.3 診斷報表已儲存至: {out_csv}")


if __name__ == "__main__":
    main()
