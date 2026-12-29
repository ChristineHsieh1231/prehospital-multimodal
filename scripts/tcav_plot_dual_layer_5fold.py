# ==========================================
# 檔名: plot_tcav_dual_layer_5fold_v4_3_pub.py
# 功能: v4.3 5-Fold 彙整版論文／簡報級雙層 TCAV 顯著性對比熱力圖繪製腳本
#       1. 支援直接讀取 v4.3 5-Fold summary CSV，或自動掃描 Fold 1–5 單折 CSV 即時彙整
#       2. 徹底修正 X 軸標籤撞字問題：加寬畫布與欄距、精簡準確率行格式 (82.8±0.7%) 並由圖例統一說明，
#          確保相鄰概念欄位及左右子圖間保留充足白邊，零重疊
#       3. 內建 5-Fold 平均 CAV Accuracy Gate (< 60% 自動灰底斜線遮蔽為 N/A)
#       4. 格子顯示 5-Fold 平均 ± 跨折 SD 與同向共識顯著性星號 (≥ 4/5 Folds BH-FDR)
#       5. 輸出論文投稿級英文主圖 + 附錄跨折穩定性圖 (300 DPI PNG + 向量 PDF)，並支援 --with_zh 加印中文簡報版
# ==========================================
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

# 跨平台字體與向量 PDF TrueType 嵌入設定
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "PingFang TC", "Noto Sans CJK TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# ==========================================
# 1. 路徑與視覺化參數設定
# ==========================================
MAC_TCAV_DIR = (
    Path(os.environ.get("ECG_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
    / "saved_models_dual_debiased_v4_3"
    / "tcav_analysis"
)
DEFAULT_SUMMARY_NAME = "tcav_v4_3_5fold_dual_layer_summary.csv"
DEFAULT_FOLD_PATTERN = "tcav_v4_3_fold{fold}_dual_layer_results.csv"

MODEL_VERSION_LABEL = "v4.3"
CAV_ACC_GATE = 0.60         # 5-Fold 平均 CAV 驗證準確率門檻 (< 60% 視為概念不可線性分離)
CONSENSUS_MIN_FOLDS = 4     # 跨折同向共識門檻 (預設 >= 4/5 Folds 通過 BH-FDR)
N_CAV_RUNS = 20

TASK_ORDER = [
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

TASK_DISPLAY_EN = {
    "deterioration_severe_hypoxemia": "T01  Severe Hypoxemia",
    "deterioration_ecmo": "T02  ECMO",
    "deterioration_vasopressors": "T03  Vasopressors",
    "deterioration_inotropes": "T04  Inotropes",
    "deterioration_mechanical_ventilation": "T05  Mech. Ventilation",
    "deterioration_cardiac_arrest": "T06  Cardiac Arrest",
    "deterioration_icu_24h": "T07  ICU Admission (24h)",
    "deterioration_icu_stay": "T08  ICU Stay (Total)",
    "deterioration_mortality_1d": "T09  Mortality (1d)",
    "deterioration_mortality_7d": "T10  Mortality (7d)",
    "deterioration_mortality_28d": "T11  Mortality (28d)",
    "deterioration_mortality_90d": "T12  Mortality (90d)",
    "deterioration_mortality_180d": "T13  Mortality (180d)",
    "deterioration_mortality_365d": "T14  Mortality (365d)",
    "deterioration_mortality_stay": "T15  In-Hospital Mortality",
}

TASK_DISPLAY_ZH = {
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

CONCEPT_ORDER = [
    "Tachycardia",
    "Elderly",
    "Shock_Index",
    "SI_orth_HR",
    "Limb_Artifact",
    "Trauma",
]

CONCEPT_DISPLAY_EN = {
    "Tachycardia": "Tachycardia\n(HR ≥ 100)",
    "Elderly": "Elderly\n(Age ≥ 75)",
    "Shock_Index": "Shock Index\n(SI ≥ 0.9)",
    "SI_orth_HR": "SI ⊥ HR\n(Orthogonal)",
    "Limb_Artifact": "Limb Artifact\n(Synthetic)",
    "Trauma": "Trauma\n(ED ICD)",
}

CONCEPT_DISPLAY_ZH = {
    "Tachycardia": "心搏過速\n(HR ≥ 100)",
    "Elderly": "高齡族群\n(≥ 75 歲)",
    "Shock_Index": "休克指數\n(SI ≥ 0.9)",
    "SI_orth_HR": "純灌流休克\n(SI ⊥ HR)",
    "Limb_Artifact": "肢體假影\n(合成對照)",
    "Trauma": "急性創傷\n(ED ICD)",
}

LAYERS = ["h_ecg_global", "h_fused"]


def aggregate_fold_csvs(tcav_dir: Path, folds: list[int], pattern: str, consensus_min_folds: int) -> pd.DataFrame:
    """當 summary CSV 尚不存在時，直接掃描 Fold 1–5 單折 CSV 即時計算彙整表。"""
    dfs = []
    for f in folds:
        p = tcav_dir / pattern.format(fold=f)
        if not p.exists():
            raise FileNotFoundError(f"❌ 找不到 Fold {f} TCAV CSV: {p}")
        sub = pd.read_csv(p)
        sub["fold"] = f
        dfs.append(sub)
    all_df = pd.concat(dfs, ignore_index=True)

    rows = []
    for layer in LAYERS:
        for t_i, t_name in enumerate(TASK_ORDER):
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
                cav_acc_mean = float(g["cav_acc"].mean())
                cav_acc_sd = float(g["cav_acc"].std(ddof=1)) if n_folds > 1 else 0.0

                overall_dir = 1.0 if tcav_mean >= 0.5 else -1.0
                same_dir = ((g["tcav_mean"] - 0.5) * overall_dir) > 0.0
                n_sig_05 = int((same_dir & (g["fdr_q"] < 0.05)).sum())
                n_sig_01 = int((same_dir & (g["fdr_q"] < 0.01)).sum())
                n_sig_001 = int((same_dir & (g["fdr_q"] < 0.001)).sum())

                eff_min = min(consensus_min_folds, n_folds)
                stars = (
                    "***" if n_sig_001 >= eff_min
                    else ("**" if n_sig_01 >= eff_min else ("*" if n_sig_05 >= eff_min else ""))
                )
                sources = g["eval_source"].astype(str).tolist() if "eval_source" in g.columns else [""]
                eval_src = sources[0] if len(set(sources)) == 1 else "TopRisk_Mixed"

                rows.append({
                    "layer": layer,
                    "task_id": f"Task_{t_i+1:02d}",
                    "task_name": t_name,
                    "eval_source": eval_src,
                    "concept": c_name,
                    "n_folds": n_folds,
                    "cav_acc_mean": cav_acc_mean,
                    "cav_acc_sd": cav_acc_sd,
                    "tcav_mean": tcav_mean,
                    "tcav_sd_interfold": tcav_sd,
                    "n_sig_05": n_sig_05,
                    "n_sig_01": n_sig_01,
                    "n_sig_001": n_sig_001,
                    "consensus_stars": stars,
                })

    summary_df = pd.DataFrame(rows)
    out_sum = tcav_dir / DEFAULT_SUMMARY_NAME
    summary_df.to_csv(out_sum, index=False)
    print(f"✅ 已由 Fold {folds} 單折 CSV 自動彙整並儲存: {out_sum}")
    return summary_df


def recompute_consensus_stars(df_sum: pd.DataFrame, consensus_min_folds: int) -> pd.DataFrame:
    """允許使用者在繪圖階段透過 --consensus_min_folds 動態覆寫星號門檻。"""
    df = df_sum.copy()
    if {"n_sig_05", "n_sig_01", "n_sig_001", "n_folds"}.issubset(df.columns):
        stars_list = []
        for row in df.itertuples(index=False):
            eff_min = min(consensus_min_folds, int(row.n_folds))
            if int(row.n_sig_001) >= eff_min:
                stars_list.append("***")
            elif int(row.n_sig_01) >= eff_min:
                stars_list.append("**")
            elif int(row.n_sig_05) >= eff_min:
                stars_list.append("*")
            else:
                stars_list.append("")
        df["consensus_stars"] = stars_list
    else:
        df["consensus_stars"] = df["consensus_stars"].fillna("")
    return df


def build_task_labels(df_sum: pd.DataFrame, lang: str = "en") -> list[str]:
    """自動依據 eval_source 替採用 TopRisk_200 的極稀有任務加上 † 符號。"""
    task_map = TASK_DISPLAY_ZH if lang == "zh" else TASK_DISPLAY_EN
    eval_src_map = df_sum.groupby("task_name")["eval_source"].first().to_dict() if "eval_source" in df_sum.columns else {}
    labels = []
    for t in TASK_ORDER:
        lbl = task_map[t]
        if str(eval_src_map.get(t, "")).startswith("TopRisk"):
            lbl += " †"
        labels.append(lbl)
    return labels


def format_compact_x_labels(sub: pd.DataFrame, cav_gate: float, lang: str = "en"):
    """
    產生防撞字 X 軸標籤：
      - 去掉每欄重複的 'Acc: ' 前綴，改以精簡格式 '82.8±0.7%'（低於門檻為 '[55.2±2.7%]'），
        並於副標題／底部圖例統一標註底行為 5-Fold CAV 驗證準確率，徹底杜絕橫向字元重疊。
    """
    concept_map = CONCEPT_DISPLAY_ZH if lang == "zh" else CONCEPT_DISPLAY_EN
    acc_m_map = sub.groupby("concept")["cav_acc_mean"].first().to_dict()
    acc_s_map = sub.groupby("concept")["cav_acc_sd"].first().to_dict()
    labels = []
    for c_name in CONCEPT_ORDER:
        m_pct = acc_m_map[c_name] * 100.0
        s_pct = acc_s_map[c_name] * 100.0
        disp = concept_map[c_name]
        if acc_m_map[c_name] < cav_gate:
            labels.append(f"{disp}\n[{m_pct:.1f}±{s_pct:.1f}%]")
        else:
            labels.append(f"{disp}\n{m_pct:.1f}±{s_pct:.1f}%")
    return labels, acc_m_map


def plot_publication_dual_layer_5fold_tcav(
    df_sum: pd.DataFrame,
    png_path: Path,
    pdf_path: Path | None = None,
    cav_gate: float = CAV_ACC_GATE,
    consensus_min_folds: int = CONSENSUS_MIN_FOLDS,
    show_sd: bool = True,
    lang: str = "en",
):
    """繪製論文級 v4.3 5-Fold 平均 (±SD) 雙層 TCAV 顯著性對比熱力圖。"""
    is_zh = (lang == "zh")
    df_sum = recompute_consensus_stars(df_sum, consensus_min_folds)
    n_rows = len(TASK_ORDER)
    n_cols = len(CONCEPT_ORDER)
    n_folds_total = int(df_sum["n_folds"].max())
    y_labels = build_task_labels(df_sum, lang=lang)

    layer_titles = (
        {
            "h_ecg_global": "(A) 融合前純 ECG 表徵 ($h_{\\mathrm{ecg\\_global}}$)",
            "h_fused": "(B) 多模態融合後表徵 ($h_{\\mathrm{fused}}$)",
        }
        if is_zh
        else {
            "h_ecg_global": "(A) Pre-Fusion ECG Representation ($h_{\\mathrm{ecg\\_global}}$)",
            "h_fused": "(B) Post-Fusion Multimodal Representation ($h_{\\mathrm{fused}}$)",
        }
    )

    # 加寬畫布 (19.2 in) 與左右子圖間距 (0.075)，搭配獨立 Colorbar 欄位，徹底消除 X 軸撞字與右側重疊
    fig_h = 10.4 if show_sd else 9.4
    fig = plt.figure(figsize=(19.2, fig_h), facecolor="white")
    gs = fig.add_gridspec(
        1, 5,
        width_ratios=[1.0, 0.075, 1.0, 0.038, 0.034],
        wspace=0.0,
        left=0.155,
        right=0.922,
        top=0.855,
        bottom=0.175,
    )
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 2], sharey=ax_left)
    cax = fig.add_subplot(gs[0, 4])
    axes = [ax_left, ax_right]

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#EAECEF")

    im_ref = None
    for ax, layer in zip(axes, LAYERS):
        sub = df_sum[df_sum["layer"] == layer]
        piv_score = sub.pivot(index="task_name", columns="concept", values="tcav_mean").loc[TASK_ORDER, CONCEPT_ORDER]
        piv_sd = sub.pivot(index="task_name", columns="concept", values="tcav_sd_interfold").loc[TASK_ORDER, CONCEPT_ORDER]
        piv_stars = sub.pivot(index="task_name", columns="concept", values="consensus_stars").loc[TASK_ORDER, CONCEPT_ORDER].fillna("")
        x_tick_labels, acc_m_map = format_compact_x_labels(sub, cav_gate, lang=lang)

        masked_vals = piv_score.values.astype(float).copy()
        weak_cols = []
        for c_i, c_name in enumerate(CONCEPT_ORDER):
            if acc_m_map[c_name] < cav_gate:
                masked_vals[:, c_i] = np.nan
                weak_cols.append(c_i)

        im = ax.imshow(
            np.ma.masked_invalid(masked_vals),
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
        )
        im_ref = im

        for c_i in weak_cols:
            rect = Rectangle(
                (c_i - 0.5, -0.5),
                1.0,
                n_rows,
                facecolor="#E5E7EB",
                edgecolor="#9CA3AF",
                hatch="///",
                linewidth=0.8,
                alpha=0.55,
                zorder=2,
            )
            ax.add_patch(rect)

        ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.1, zorder=3)
        ax.tick_params(which="minor", bottom=False, left=False)

        for r in range(n_rows):
            for c_i, c_name in enumerate(CONCEPT_ORDER):
                if acc_m_map[c_name] < cav_gate:
                    ax.text(
                        c_i, r, "N/A",
                        ha="center", va="center",
                        color="#6B7280", fontsize=8.5, fontstyle="italic",
                        zorder=4,
                    )
                else:
                    val = piv_score.values[r, c_i]
                    sd = piv_sd.values[r, c_i]
                    stars = str(piv_stars.values[r, c_i])
                    txt_color = "white" if (val >= 0.72 or val <= 0.28) else "#111827"
                    if show_sd:
                        ax.text(
                            c_i, r - 0.14, f"{val:.2f}{stars}",
                            ha="center", va="center",
                            color=txt_color, fontsize=8.8,
                            fontweight="bold" if stars else "normal",
                            zorder=4,
                        )
                        ax.text(
                            c_i, r + 0.22, f"±{sd:.2f}",
                            ha="center", va="center",
                            color=txt_color, fontsize=7.0, alpha=0.88,
                            zorder=4,
                        )
                    else:
                        ax.text(
                            c_i, r, f"{val:.2f}{stars}",
                            ha="center", va="center",
                            color=txt_color, fontsize=9.0,
                            fontweight="bold" if stars else "normal",
                            zorder=4,
                        )

        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(x_tick_labels, fontsize=8.2, fontweight="bold", linespacing=1.22)
        ax.tick_params(axis="x", pad=6)
        for tick_lbl, c_name in zip(ax.get_xticklabels(), CONCEPT_ORDER):
            if acc_m_map[c_name] < cav_gate:
                tick_lbl.set_color("#6B7280")

        ax.set_title(layer_titles[layer], fontsize=12.0, fontweight="bold", pad=12)

        for sep_y in [5.5, 7.5]:
            ax.axhline(sep_y, color="#374151", linewidth=1.5, linestyle="--", zorder=5)

    ax_left.set_yticks(np.arange(n_rows))
    ax_left.set_yticklabels(y_labels, fontsize=9.6, fontweight="bold")
    plt.setp(ax_right.get_yticklabels(), visible=False)
    ax_right.tick_params(axis="y", left=False)

    cbar = fig.colorbar(im_ref, cax=cax)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    if is_zh:
        cbar.set_ticklabels(["0.00 (負向)", "0.25", "0.50 (中性)", "0.75", "1.00 (正向)"])
        cbar.set_label("5-Fold 平均 TCAV 方向敏感度分數", fontsize=10.3, fontweight="bold", labelpad=10)
    else:
        cbar.set_label(
            "5-Fold Mean TCAV Score  (0.5 = Neutral / No Directional Sensitivity)",
            fontsize=10.3, fontweight="bold", labelpad=10,
        )
    cbar.ax.tick_params(labelsize=9)

    gate_pct = int(round(cav_gate * 100))
    if is_zh:
        fig.suptitle(
            f"{MODEL_VERSION_LABEL} ({n_folds_total}-Fold 集成平均 ± SD) — 多模態融合前後臨床概念敏感度對比 (TCAV)",
            fontsize=14.2, fontweight="bold", y=0.955,
        )
        fig.text(
            0.535, 0.912,
            f"跨折同向共識顯著性 (≥ {consensus_min_folds}/{n_folds_total} Folds BH-FDR，每折 N={N_CAV_RUNS} 次 CAV)："
            "* q < 0.05，** q < 0.01，*** q < 0.001   |   † 極稀有任務採集成高風險前 200 筆樣本評估",
            ha="center", va="center", fontsize=9.4, color="#374151",
        )
        na_label = (
            f"N/A (斜線遮蔽)：5-Fold 平均 CAV 驗證準確率 < {gate_pct}%，表示該層無法線性分離此概念（如假影不變性／融合前無創傷表徵）  |  "
            "X 軸底行數值為 5-Fold CAV 驗證準確率 (Mean ± SD%)"
        )
    else:
        fig.suptitle(
            f"{MODEL_VERSION_LABEL} ({n_folds_total}-Fold Ensemble Mean ± SD) — Pre-Fusion vs. Post-Fusion Concept Sensitivity (TCAV)",
            fontsize=14.2, fontweight="bold", y=0.955,
        )
        fig.text(
            0.535, 0.912,
            f"Direction-consistent consensus (≥ {consensus_min_folds}/{n_folds_total} folds BH-FDR, N={N_CAV_RUNS} CAV runs/fold):  "
            "* q < 0.05,  ** q < 0.01,  *** q < 0.001   |   "
            "† Evaluated on Top-200 ensemble high-risk cohort",
            ha="center", va="center", fontsize=9.3, color="#374151",
        )
        na_label = (
            f"N/A (Mean CAV Val Acc < {gate_pct}%): Concept not linearly separable in this layer (e.g., Artifact Invariance / Pre-Fusion Trauma)  |  "
            "Bottom row on X-axis: 5-Fold CAV Val Acc (Mean ± SD%)"
        )

    na_patch = Patch(facecolor="#E5E7EB", edgecolor="#9CA3AF", hatch="///", label=na_label)
    fig.legend(
        handles=[na_patch],
        loc="lower center",
        bbox_to_anchor=(0.535, 0.016),
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#D1D5DB",
        fontsize=9.0,
    )

    fig.savefig(png_path, dpi=300, facecolor="white")
    if pdf_path is not None:
        fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"✅ 已輸出 {MODEL_VERSION_LABEL} 5-Fold 主圖 ({lang}):\n  - PNG (300 DPI): {png_path}" + (f"\n  - PDF (Vector) : {pdf_path}" if pdf_path else ""))


def plot_publication_5fold_stability(
    df_sum: pd.DataFrame,
    png_path: Path,
    pdf_path: Path | None = None,
    cav_gate: float = CAV_ACC_GATE,
    lang: str = "en",
):
    """繪製附錄級 v4.3 5-Fold 跨折穩定性熱力圖（呈現 Inter-Fold SD 與同向達 q<0.05 之 Fold 數 k/5）。"""
    is_zh = (lang == "zh")
    n_rows = len(TASK_ORDER)
    n_cols = len(CONCEPT_ORDER)
    n_folds_total = int(df_sum["n_folds"].max())
    y_labels = build_task_labels(df_sum, lang=lang)

    layer_titles = (
        {
            "h_ecg_global": "(A) 融合前 ECG 跨折穩定性 ($h_{\\mathrm{ecg\\_global}}$)",
            "h_fused": "(B) 多模態融合後跨折穩定性 ($h_{\\mathrm{fused}}$)",
        }
        if is_zh
        else {
            "h_ecg_global": "(A) Pre-Fusion ECG Inter-Fold Stability ($h_{\\mathrm{ecg\\_global}}$)",
            "h_fused": "(B) Post-Fusion Multimodal Inter-Fold Stability ($h_{\\mathrm{fused}}$)",
        }
    )

    fig = plt.figure(figsize=(19.2, 10.0), facecolor="white")
    gs = fig.add_gridspec(
        1, 5,
        width_ratios=[1.0, 0.075, 1.0, 0.038, 0.034],
        wspace=0.0,
        left=0.155,
        right=0.922,
        top=0.855,
        bottom=0.175,
    )
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 2], sharey=ax_left)
    cax = fig.add_subplot(gs[0, 4])
    axes = [ax_left, ax_right]

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#EAECEF")
    vmax_sd = 0.20

    im_ref = None
    for ax, layer in zip(axes, LAYERS):
        sub = df_sum[df_sum["layer"] == layer]
        piv_sd = sub.pivot(index="task_name", columns="concept", values="tcav_sd_interfold").loc[TASK_ORDER, CONCEPT_ORDER]
        piv_nsig = sub.pivot(index="task_name", columns="concept", values="n_sig_05").loc[TASK_ORDER, CONCEPT_ORDER]
        x_tick_labels, acc_m_map = format_compact_x_labels(sub, cav_gate, lang=lang)

        masked_sd = piv_sd.values.astype(float).copy()
        weak_cols = []
        for c_i, c_name in enumerate(CONCEPT_ORDER):
            if acc_m_map[c_name] < cav_gate:
                masked_sd[:, c_i] = np.nan
                weak_cols.append(c_i)

        im = ax.imshow(
            np.ma.masked_invalid(masked_sd),
            cmap=cmap,
            vmin=0.0,
            vmax=vmax_sd,
            aspect="auto",
        )
        im_ref = im

        for c_i in weak_cols:
            rect = Rectangle(
                (c_i - 0.5, -0.5),
                1.0,
                n_rows,
                facecolor="#E5E7EB",
                edgecolor="#9CA3AF",
                hatch="///",
                linewidth=0.8,
                alpha=0.55,
                zorder=2,
            )
            ax.add_patch(rect)

        ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.1, zorder=3)
        ax.tick_params(which="minor", bottom=False, left=False)

        for r in range(n_rows):
            for c_i, c_name in enumerate(CONCEPT_ORDER):
                if acc_m_map[c_name] < cav_gate:
                    ax.text(
                        c_i, r, "N/A",
                        ha="center", va="center",
                        color="#6B7280", fontsize=8.5, fontstyle="italic",
                        zorder=4,
                    )
                else:
                    sd = piv_sd.values[r, c_i]
                    k = int(piv_nsig.values[r, c_i])
                    txt_color = "white" if sd >= 0.13 else "#111827"
                    ax.text(
                        c_i, r - 0.14, f"±{sd:.3f}",
                        ha="center", va="center",
                        color=txt_color, fontsize=8.4,
                        fontweight="bold" if sd <= 0.05 else "normal",
                        zorder=4,
                    )
                    ax.text(
                        c_i, r + 0.22, f"({k}/{n_folds_total} sig)",
                        ha="center", va="center",
                        color=txt_color, fontsize=7.0, alpha=0.90,
                        zorder=4,
                    )

        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(x_tick_labels, fontsize=8.2, fontweight="bold", linespacing=1.22)
        ax.tick_params(axis="x", pad=6)
        for tick_lbl, c_name in zip(ax.get_xticklabels(), CONCEPT_ORDER):
            if acc_m_map[c_name] < cav_gate:
                tick_lbl.set_color("#6B7280")

        ax.set_title(layer_titles[layer], fontsize=11.8, fontweight="bold", pad=12)

        for sep_y in [5.5, 7.5]:
            ax.axhline(sep_y, color="#374151", linewidth=1.5, linestyle="--", zorder=5)

    ax_left.set_yticks(np.arange(n_rows))
    ax_left.set_yticklabels(y_labels, fontsize=9.6, fontweight="bold")
    plt.setp(ax_right.get_yticklabels(), visible=False)
    ax_right.tick_params(axis="y", left=False)

    cbar = fig.colorbar(im_ref, cax=cax, extend="max")
    cbar.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20])
    if is_zh:
        cbar.set_ticklabels(["0.00 (極穩)", "0.05", "0.10", "0.15", "≥0.20"])
        cbar.set_label("5-Fold 跨折標準差 (Inter-Fold SD)", fontsize=10.3, fontweight="bold", labelpad=10)
    else:
        cbar.set_ticklabels(["0.00 (Stable)", "0.05", "0.10", "0.15", "≥0.20"])
        cbar.set_label("Inter-Fold Standard Deviation (SD)", fontsize=10.3, fontweight="bold", labelpad=10)
    cbar.ax.tick_params(labelsize=9)

    gate_pct = int(round(cav_gate * 100))
    if is_zh:
        fig.suptitle(
            f"附錄圖：{MODEL_VERSION_LABEL} ({n_folds_total}-Fold) — TCAV 跨折穩定性與顯著一致性檢驗",
            fontsize=14.0, fontweight="bold", y=0.955,
        )
        fig.text(
            0.535, 0.912,
            "色階代表 5 個 Fold 間 TCAV 分數標準差（越淺越穩定，SD ≤ 0.05 以粗體標示）   |   括號為同向達 BH-FDR q < 0.05 之 Fold 數",
            ha="center", va="center", fontsize=9.4, color="#374151",
        )
        na_label = (
            f"N/A (5-Fold 平均 CAV 準確率 < {gate_pct}%)：因該層無穩定線性概念表徵而遮蔽  |  "
            "X 軸底行數值為 5-Fold CAV 驗證準確率 (Mean ± SD%)"
        )
    else:
        fig.suptitle(
            f"Supplementary: {MODEL_VERSION_LABEL} ({n_folds_total}-Fold) — Inter-Fold Stability & Consensus Reproducibility",
            fontsize=13.8, fontweight="bold", y=0.955,
        )
        fig.text(
            0.535, 0.912,
            "Color encodes inter-fold SD across 5 folds (lighter = more consistent; bold denotes SD ≤ 0.05)   |   "
            "Parentheses indicate folds reaching direction-consistent BH-FDR q < 0.05",
            ha="center", va="center", fontsize=9.3, color="#374151",
        )
        na_label = (
            f"N/A (5-Fold Mean CAV Val Acc < {gate_pct}%): Masked due to non-separable concept representation  |  "
            "Bottom row on X-axis: 5-Fold CAV Val Acc (Mean ± SD%)"
        )

    na_patch = Patch(facecolor="#E5E7EB", edgecolor="#9CA3AF", hatch="///", label=na_label)
    fig.legend(
        handles=[na_patch],
        loc="lower center",
        bbox_to_anchor=(0.535, 0.016),
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#D1D5DB",
        fontsize=9.0,
    )

    fig.savefig(png_path, dpi=300, facecolor="white")
    if pdf_path is not None:
        fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"✅ 已輸出 {MODEL_VERSION_LABEL} 5-Fold 附錄穩定性圖 ({lang}):\n  - PNG (300 DPI): {png_path}" + (f"\n  - PDF (Vector) : {pdf_path}" if pdf_path else ""))


def main():
    parser = argparse.ArgumentParser(description="繪製 v4.3 5-Fold 彙整版論文級雙層 TCAV 主圖與跨折穩定性附圖")
    parser.add_argument("--summary_csv", type=str, default="", help="5-Fold summary CSV 路徑（留空自動搜尋）")
    parser.add_argument("--tcav_dir", type=str, default="", help="TCAV CSV 所在資料夾")
    parser.add_argument("--out_dir", type=str, default="", help="輸出資料夾（預設同 CSV 所在目錄）")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="自動彙整時的 Fold 清單")
    parser.add_argument("--gate", type=float, default=CAV_ACC_GATE, help="5-Fold 平均 CAV Accuracy Gate（預設 0.60）")
    parser.add_argument("--consensus_min_folds", type=int, default=CONSENSUS_MIN_FOLDS, help="星號共識門檻（預設 4）")
    parser.add_argument("--no_sd", action="store_true", help="主圖格子內隱藏 ±SD，僅顯示平均分數與星號")
    parser.add_argument("--with_zh", action="store_true", help="額外輸出中文簡報版 PNG 主圖與附圖")
    args = parser.parse_args()

    # 自動偵測 TCAV 目錄 (Mac SSD 優先，其次當前目錄)
    if args.tcav_dir:
        tcav_dir = Path(args.tcav_dir)
    elif MAC_TCAV_DIR.exists():
        tcav_dir = MAC_TCAV_DIR
    else:
        tcav_dir = Path(".")

    summary_path = Path(args.summary_csv) if args.summary_csv else (tcav_dir / DEFAULT_SUMMARY_NAME)
    if summary_path.exists():
        df_sum = pd.read_csv(summary_path)
    else:
        df_sum = aggregate_fold_csvs(tcav_dir, args.folds, DEFAULT_FOLD_PATTERN, args.consensus_min_folds)

    out_dir = Path(args.out_dir) if args.out_dir else summary_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 論文主圖 (英文 300 DPI PNG + 向量 PDF)
    plot_publication_dual_layer_5fold_tcav(
        df_sum,
        png_path=out_dir / "tcav_v4_3_5fold_dual_layer_pub.png",
        pdf_path=out_dir / "tcav_v4_3_5fold_dual_layer_pub.pdf",
        cav_gate=args.gate,
        consensus_min_folds=args.consensus_min_folds,
        show_sd=not args.no_sd,
        lang="en",
    )

    # 2. 附錄跨折穩定性圖 (英文 300 DPI PNG + 向量 PDF)
    plot_publication_5fold_stability(
        df_sum,
        png_path=out_dir / "tcav_v4_3_5fold_stability_pub.png",
        pdf_path=out_dir / "tcav_v4_3_5fold_stability_pub.pdf",
        cav_gate=args.gate,
        lang="en",
    )

    # 3. 選用：中文簡報版 PNG
    if args.with_zh:
        plot_publication_dual_layer_5fold_tcav(
            df_sum,
            png_path=out_dir / "tcav_v4_3_5fold_dual_layer_slide_zh.png",
            pdf_path=None,
            cav_gate=args.gate,
            consensus_min_folds=args.consensus_min_folds,
            show_sd=not args.no_sd,
            lang="zh",
        )
        plot_publication_5fold_stability(
            df_sum,
            png_path=out_dir / "tcav_v4_3_5fold_stability_slide_zh.png",
            pdf_path=None,
            cav_gate=args.gate,
            lang="zh",
        )


if __name__ == "__main__":
    main()
