"""
Revised Supplementary Figures S8–S10 — 100% aligned with native plot_phase4.py,
plot_phase5.py, and plot_phase5_cst_audit.py style:
- Strict 6-color Morandi palette ONLY (blue, pale_blue, red, peach, gray, dark_gray)
- White-edge borderless bars & markers, 100% frameless legends, zero heavy boxes/footnotes
- Identical scale-invariant typography ratios to Fig4new & Fig5new (Arial; Title 16, Label 15, Tick 13, Panel 18)
- Lossless vector-rescaled PDFs sized cleanly for Advanced Science two-column SI width (7.100 in)
- 600 DPI PNGs rendered directly from final vector PDFs via PyMuPDF (fitz)
- Exports composite, lettered panels/, clean no-letter panels_for_ppt/, source_data/, and auto-syncs to Wiley_AS_R1/SIfigures/
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import fitz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import spearmanr

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
REV_DIR = ROOT / "outputs" / "revision_as_v1"
FINAL_DIR = REV_DIR / "final_tables"
WS1A_DIR = REV_DIR / "workstream1a"
WS1B_DIR = REV_DIR / "workstream1b"
WS1C_DIR = REV_DIR / "workstream1c"
WS2_DIR = REV_DIR / "workstream2"
WS3_DIR = REV_DIR / "workstream3_cst"
FIG_ROOT = REV_DIR / "figures_r1"
WILEY_SI_DIR = Path(r"D:\论文写作\超表面统一\超表面+llm\论文草稿\草稿\投稿AS\返修R1\Wiley_AS_R1\SIfigures")

# === Strict native 6-color Morandi palette ===
PALETTE = {
    "blue": "#81AFD4",
    "pale_blue": "#CAE0E8",
    "red": "#DE7C7D",
    "peach": "#FBCFBB",
    "gray": "#CBCBCB",
    "dark_gray": "#4D4D4D",
}
C_BLUE = PALETTE["blue"]
C_PALE_BLUE = PALETTE["pale_blue"]
C_RED = PALETTE["red"]
C_PEACH = PALETTE["peach"]
C_GRAY = PALETTE["gray"]
C_DARK = PALETTE["dark_gray"]
C_ROSE_TXT = "#9E3B3E"  # Strictly text-only emphasis harmonized with PALETTE["red"]

# === Exact native typography (matching Fig4new & Fig5new virtual canvas 15.6 in) ===
SAVE_DPI = 600
TITLE_FS = 16.0
LABEL_FS = 15.0
TICK_FS = 13.0
PANEL_FS = 18.0
LEGEND_FS = 11.8
ANNOT_FS = 11.2


def setup_basic_matplotlib() -> None:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "Arial"


def style_axis(
    ax: plt.Axes,
    *,
    y_lim: tuple[float, float] | None = None,
    x_grid: bool = False,
    y_grid: bool = True,
    label_fs: float = LABEL_FS,
    tick_fs: float = TICK_FS,
) -> None:
    if y_grid:
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.28, zorder=0)
    if x_grid:
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.7, alpha=0.22, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", labelsize=tick_fs, width=1.0, length=4)
    ax.xaxis.label.set_size(label_fs)
    ax.yaxis.label.set_size(label_fs)
    if y_lim is not None:
        ax.set_ylim(*y_lim)


def add_panel_label(ax: plt.Axes, label: str, *, x: float = -0.14, y: float = 1.09) -> None:
    if not label:
        return
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_FS,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
        zorder=30,
    )


def save_standalone(fig: plt.Figure, out_stem: Path) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="This figure includes Axes that are not compatible with tight_layout.*")
        fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".png"), dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def finalize_composite(fig: plt.Figure, out_dir: Path, name: str, target_w_in: float, target_h_in: float) -> None:
    raw_pdf = out_dir / f"_{name}_raw.pdf"
    final_pdf = out_dir / f"{name}.pdf"
    final_png = out_dir / f"{name}.png"
    fig.savefig(raw_pdf, dpi=SAVE_DPI)
    plt.close(fig)

    src = fitz.open(raw_pdf)
    dst = fitz.open()
    rect = fitz.Rect(0, 0, target_w_in * 72.0, target_h_in * 72.0)
    page = dst.new_page(width=rect.width, height=rect.height)
    page.show_pdf_page(rect, src, 0)
    dst.save(final_pdf, garbage=4, deflate=True)
    dst.close()
    src.close()
    raw_pdf.unlink(missing_ok=True)

    doc = fitz.open(final_pdf)
    pix = doc[0].get_pixmap(dpi=SAVE_DPI, alpha=False)
    pix.save(str(final_png))
    doc.close()

    WILEY_SI_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_pdf, WILEY_SI_DIR / f"{name}.pdf")


# =====================================================================
# FigS8new: 3-LLM Attribution CIs, Decoding Ablation, 10-Seed & Tiers
# =====================================================================
def build_figs8() -> None:
    out_dir = FIG_ROOT / "FigS8new"
    panel_dir = out_dir / "panels"
    ppt_dir = out_dir / "panels_for_ppt"
    data_dir = out_dir / "source_data"
    for d in (out_dir, panel_dir, ppt_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    t2 = pd.read_csv(FINAL_DIR / "table2_paired_bootstrap_ci_3llm.csv")
    t3 = pd.read_csv(FINAL_DIR / "table3_decoding_ablation_3llm_200q.csv")
    df10_seed = pd.read_csv(WS1C_DIR / "r2_4_fewshot_10seeds_by_seed.csv")
    df10_cmp = pd.read_csv(WS1C_DIR / "r2_4_fewshot_3vs10seeds_comparison.csv")

    def draw_s8_a(ax: plt.Axes, *, panel: str = "") -> None:
        pairs = [
            ("Indep_Exposed_3seeds_N1500", "DeepSeek", "Fixed_H200", "Indep: DeepSeek − H-200"),
            ("Indep_Exposed_3seeds_N1500", "GLM51", "Fixed_H200", "Indep: GLM-5.1 − H-200"),
            ("Indep_Exposed_3seeds_N1500", "Gemini", "Fixed_H200", "Indep: Gemini − H-200"),
            ("Indep_Exposed_3seeds_N1500", "DeepSeek", "Preview_Greedy", "Indep: DeepSeek − Prev.G"),
            ("Indep_Exposed_3seeds_N1500", "GLM51", "Preview_Greedy", "Indep: GLM-5.1 − Prev.G"),
            ("Indep_Exposed_3seeds_N1500", "Gemini", "Preview_Greedy", "Indep: Gemini − Prev.G"),
            ("Nested_Sequential_3seeds_N1500", "DeepSeek_Seq", "Fixed_H200", "Seq(3s): DeepSeek − H-200"),
            ("Nested_Sequential_3seeds_N1500", "Gemini_Seq", "Fixed_H200", "Seq(3s): Gemini − H-200"),
            ("Nested_Sequential_Seed48_N500", "GLM51_Seq", "Fixed_H200", "Seq(s48): GLM-5.1 − H-200"),
            ("Nested_Sequential_3seeds_N1500", "DeepSeek_Seq", "Seq_Rule", "Seq(3s): DeepSeek − Rule"),
            ("Nested_Sequential_3seeds_N1500", "Gemini_Seq", "Seq_Rule", "Seq(3s): Gemini − Rule"),
        ]
        rows = []
        for blk, pa, pb, lbl in pairs:
            r = t2[
                (t2["block"] == blk)
                & (t2["policy_A"] == pa)
                & (t2["policy_B"] == pb)
                & (t2["metric"] == "final_target_domain_success_at_50")
            ].iloc[0]
            rows.append(
                {
                    "label": lbl,
                    "diff": float(r["diff_A_minus_B"]),
                    "lo": float(r["ci95_low"]),
                    "hi": float(r["ci95_high"]),
                    "is_vs_h200": "H-200" in lbl,
                }
            )
        dfp = pd.DataFrame(rows)
        dfp.to_csv(data_dir / "figs8_panel_a_paired_bootstrap_ci.csv", index=False)

        y = np.arange(len(dfp))[::-1]
        ax.axvline(0.0, color=C_DARK, linestyle="--", linewidth=1.2, zorder=2)
        for yi, (_, r) in zip(y, dfp.iterrows()):
            col = C_RED if r["is_vs_h200"] else C_BLUE
            xerr = [[max(0.0, r["diff"] - r["lo"])], [max(0.0, r["hi"] - r["diff"])]]
            ax.errorbar(
                r["diff"],
                yi,
                xerr=xerr,
                fmt="o",
                color=col,
                ecolor=col,
                markeredgecolor="white",
                markeredgewidth=0.9,
                markersize=8.2,
                elinewidth=2.3,
                capsize=4.0,
                zorder=5,
            )
            txt = f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
            ax.text(r["hi"] + 0.008, yi, txt, va="center", ha="left", fontsize=10.6, color="#222222")

        ax.set_yticks(y)
        ax.set_yticklabels(dfp["label"], fontsize=11.8)
        ax.set_xlim(-0.025, 0.315)
        ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
        ax.set_xlabel("Paired ΔTarget S@50 (95% bootstrap CI)")
        ax.set_title("Paired query-level bootstrap CIs (B = 10,000)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, x_grid=True, y_grid=False)
        if panel:
            add_panel_label(ax, panel, x=-0.587, y=1.10)

    def draw_s8_b(ax: plt.Axes, *, panel: str = "") -> None:
        t3.to_csv(data_dir / "figs8_panel_b_decoding_ablation.csv", index=False)
        models = ["DeepSeek (deepseek-chat)", "GLM-5.1 (glm-5.1)", "Gemini-3.5-flash-lite"]
        short_m = ["DeepSeek", "GLM-5.1", "Gemini-3.5-lite"]
        cfgs = [
            ("T=0.0, top_p=default, max_tok=512 (matched 200q)", "T=0.0, 512 tok", C_BLUE),
            ("T=0.3, top_p=default, max_tok=512", "T=0.3, 512 tok", C_PALE_BLUE),
            ("T=0.7, top_p=default, max_tok=512", "T=0.7, 512 tok", C_PEACH),
            ("T=0.3, top_p=0.9, max_tok=1024", "T=0.3, p=0.9, 1024", C_RED),
        ]
        x = np.arange(len(models))
        w = 0.195
        for idx, (cfg_full, cfg_lbl, col) in enumerate(cfgs):
            vals, agrees = [], []
            for m in models:
                r = t3[(t3["model"] == m) & (t3["decoding_config"] == cfg_full)].iloc[0]
                vals.append(float(r["Target_S50"]))
                agrees.append(float(r["Action_agreement_vs_T0"]))
            offs = x + (idx - 1.5) * w
            ax.bar(offs, vals, width=w, color=col, edgecolor="white", linewidth=0.9, label=cfg_lbl, zorder=3)
            for xi, v, ag in zip(offs, vals, agrees):
                ax.text(xi, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=10.2, rotation=90, color="#222222")
                if idx > 0:
                    ax.text(xi, 0.36, f"{ag*100:.0f}%", ha="center", va="center", fontsize=10.4, color="#222222", rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(short_m, fontsize=TICK_FS)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Target-H Target S@50 (200q)")
        ax.set_title("Decoding-parameter invariance across 3 LLMs", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, y_lim=(0.0, 1.28), y_grid=True)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.50, 1.02),
            ncol=2,
            frameon=False,
            fontsize=11.4,
            columnspacing=1.2,
            handlelength=1.4,
        )
        ax.text(
            0.50,
            0.76,
            "Inside bars: agreement vs T=0.0 (89%–98%; fallback ≤ 1%)",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.2,
            color="#444444",
            zorder=8,
        )
        if panel:
            add_panel_label(ax, panel, x=-0.16, y=1.10)

    def draw_s8_c(ax: plt.Axes, *, panel: str = "") -> None:
        sub_s = df10_seed[
            (df10_seed["target_domain"] == "target_h")
            & (df10_seed["method"] == "domain_aware")
            & (df10_seed["sampling_mode"] == "strictly_nested")
        ].copy()
        sub_c = df10_cmp[
            (df10_cmp["target_domain"] == "target_h")
            & (df10_cmp["method"] == "domain_aware")
            & (df10_cmp["sampling_mode"] == "strictly_nested")
        ].copy()
        sub_s.to_csv(data_dir / "figs8_panel_c_10seed_trajectories.csv", index=False)

        ks = [0, 20, 50, 100, 200]
        x = np.arange(len(ks))
        for _, grp in sub_s.groupby("seed"):
            g = grp.set_index("fewshot_size").loc[ks]
            ax.plot(x, g["target_domain_success_at_50"], color=C_GRAY, linewidth=1.15, alpha=0.72, zorder=2)

        gc = sub_c.set_index("fewshot_size").loc[ks]
        y10 = gc["mean_10seeds_target_s50"].to_numpy(float)
        ci10 = gc["ci95_hw_10seeds"].to_numpy(float)
        y3 = gc["mean_3seeds_target_s50"].to_numpy(float)

        ax.fill_between(x, y10 - ci10, y10 + ci10, color=C_PALE_BLUE, alpha=0.55, zorder=3, label="10-seed 95% CI (±0.028 at k=20; ≤0.015, k≥50)")
        ax.plot(
            x,
            y10,
            color=C_BLUE,
            marker="o",
            markersize=7.8,
            markeredgecolor="white",
            markeredgewidth=0.9,
            linewidth=2.4,
            label="10-seed mean (seeds 48–57)",
            zorder=5,
        )
        ax.plot(
            x,
            y3,
            color=C_RED,
            marker="s",
            markersize=6.8,
            markeredgecolor="white",
            markeredgewidth=0.9,
            linewidth=2.0,
            linestyle="--",
            label="3-seed mean (|Δ| < 0.015)",
            zorder=6,
        )

        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Target-H memory size k (strictly nested)")
        ax.set_ylabel("Domain-aware Target S@50")
        ax.set_title("10-seed vs 3-seed sampling variance (N = 3,720)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, y_lim=(-0.02, 0.62), y_grid=True)
        ax.legend(loc="upper left", frameon=False, fontsize=11.4, labelspacing=0.32)
        if panel:
            add_panel_label(ax, panel, x=-0.16, y=1.10)

    def draw_s8_d(ax: plt.Axes, *, panel: str = "") -> None:
        runs = [
            ("Seq-Rule (det)", WS2_DIR / "det_seq_rule_nested_500_s48_50" / "query_results.csv"),
            ("DeepSeek", WS2_DIR / "deepseek_seq_nested_500_s48_50_t0" / "query_results.csv"),
            ("Gemini-3.5-lite", WS2_DIR / "gemini_seq_nested_500_s48_50_t0" / "query_results.csv"),
            ("GLM-5.1 (0% fb)", WS2_DIR / "glm51_seq_nested_500_s48_50_t0" / "query_results.csv"),
        ]
        tiers = [20, 50, 100, 200]
        t_cols = [C_BLUE, C_PALE_BLUE, C_PEACH, C_RED]
        rows = []
        for name, p in runs:
            df = pd.read_csv(p)
            df = df[(df["target_domain"] == "target_h") & (df["seed"] == 48)]
            row = {"policy": name}
            for k in tiers:
                row[f"k={k}"] = float((df["cumulative_acquired_samples"] == k).mean() * 100.0)
            rows.append(row)
        dfp = pd.DataFrame(rows)
        dfp.to_csv(data_dir / "figs8_panel_d_sequential_stop_tiers.csv", index=False)

        y = np.arange(len(dfp))[::-1]
        left = np.zeros(len(dfp))
        for k, col in zip(tiers, t_cols):
            vals = dfp[f"k={k}"].to_numpy(float)
            ax.barh(y, vals, left=left, height=0.56, color=col, edgecolor="white", linewidth=1.2, label=f"k = {k}", zorder=3)
            for yi, l_i, v_i in zip(y, left, vals):
                if v_i >= 7.0:
                    ax.text(l_i + v_i / 2, yi, f"{v_i:.1f}%", ha="center", va="center", fontsize=11.0, color="#222222", zorder=5)
            left += vals

        ax.set_yticks(y)
        ax.set_yticklabels(dfp["policy"], fontsize=12.4)
        ax.set_xlim(0, 101)
        ax.set_xlabel("Share of Target-H queries stopping at tier k (%)")
        ax.set_title("Prospective sequential stopping tiers (seed 48)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, x_grid=True, y_grid=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=4, frameon=False, fontsize=11.6, columnspacing=1.2)
        if panel:
            add_panel_label(ax, panel, x=-0.257, y=1.10)

    # Full 2x2 composite at virtual 15.6 x 10.75 in -> rescaled to exact 7.100 x 4.892 in
    fig = plt.figure(figsize=(15.6, 10.75))
    ax_a = fig.add_axes([0.195, 0.565, 0.295, 0.365])
    ax_b = fig.add_axes([0.585, 0.565, 0.390, 0.365])
    ax_c = fig.add_axes([0.085, 0.115, 0.395, 0.340])
    ax_d = fig.add_axes([0.615, 0.135, 0.360, 0.320])

    draw_s8_a(ax_a, panel="a")
    draw_s8_b(ax_b, panel="b")
    draw_s8_c(ax_c, panel="c")
    draw_s8_d(ax_d, panel="d")
    finalize_composite(fig, out_dir, "FigS8new", 7.100, 7.100 * (10.75 / 15.6))

    for stem, fsz, fn, letter in [
        ("FigS8new_panel_a", (8.2, 5.2), draw_s8_a, "a"),
        ("FigS8new_panel_b", (7.2, 4.9), draw_s8_b, "b"),
        ("FigS8new_panel_c", (7.2, 4.9), draw_s8_c, "c"),
        ("FigS8new_panel_d", (7.4, 4.6), draw_s8_d, "d"),
    ]:
        f, ax = plt.subplots(figsize=fsz)
        fn(ax, panel=letter)
        save_standalone(f, panel_dir / stem)
        f, ax = plt.subplots(figsize=fsz)
        fn(ax, panel="")
        save_standalone(f, ppt_dir / stem)


# =====================================================================
# FigS9new: 54-Case CST Deep-Dive (Convergence, Steepness, Batch 1, Audit20)
# =====================================================================
def build_figs9() -> None:
    out_dir = FIG_ROOT / "FigS9new"
    panel_dir = out_dir / "panels"
    ppt_dir = out_dir / "panels_for_ppt"
    data_dir = out_dir / "source_data"
    for d in (out_dir, panel_dir, ppt_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    b3 = pd.read_csv(WS3_DIR / "analysis" / "batch3_convergence_results.csv")
    b2 = pd.read_csv(WS3_DIR / "analysis" / "batch2_stratified_replay_results.csv")
    t6 = pd.read_csv(FINAL_DIR / "table6_cst_convergence_and_bandedge_diagnostic.csv")
    a20_sum = pd.read_csv(WS1A_DIR / "r1_major5_cst_audit20_summary.csv")

    def draw_s9_a(ax: plt.Axes, *, panel: str = "") -> None:
        b3.to_csv(data_dir / "figs9_panel_a_batch3_convergence.csv", index=False)
        modes = ["fast_31", "fast_301", "adapt3to5_31"]
        mlbls = ["fast_31\n(1-pass, 31 pt)", "fast_301\n(1-pass, 301 pt)", "adapt3to5_31\n(3–5 pass, 31 pt)"]
        th = b3[b3["target_domain"] == "target_h"].set_index("stratum").loc[modes]
        ts = b3[b3["target_domain"] == "target_self"].set_index("stratum").loc[modes]

        x = np.arange(len(modes))
        w = 0.26
        ax.bar(x - w, th["cst_vs_target_mse"], width=w, color=C_RED, edgecolor="white", linewidth=0.9, label="Target-H CST vs target", zorder=3)
        ax.bar(x, th["cst_vs_offline_mse"], width=w, color=C_PEACH, edgecolor="white", linewidth=0.9, label="Target-H CST vs stored", zorder=3)
        ax.bar(x + w, ts["cst_vs_target_mse"], width=w, color=C_BLUE, edgecolor="white", linewidth=0.9, label="Target-Self CST vs target", zorder=3)

        for xi, v1, v2, v3 in zip(x, th["cst_vs_target_mse"], th["cst_vs_offline_mse"], ts["cst_vs_target_mse"]):
            ax.text(xi - w, v1 * 1.38, f"{v1:.1e}", ha="center", va="bottom", fontsize=10.2, rotation=24, color="#222222")
            ax.text(xi, v2 * 1.38, f"{v2:.1e}", ha="center", va="bottom", fontsize=10.2, rotation=24, color="#222222")
            ax.text(xi + w, v3 * 1.38, f"{v3:.1e}", ha="center", va="bottom", fontsize=10.2, rotation=24, color="#222222")

        ax.axhline(0.03, color=C_RED, linestyle=":", linewidth=1.4, zorder=2)
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(mlbls, fontsize=12.0)
        ax.set_ylabel("Full-band amplitude MSE")
        ax.set_title("Mesh & frequency-grid convergence (Batch 3, N=6)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, y_grid=True)
        ax.legend(loc="upper right", frameon=False, fontsize=11.2, labelspacing=0.28)
        if panel:
            add_panel_label(ax, panel, x=-0.16, y=1.10)

    def draw_s9_b(ax: plt.Axes, *, panel: str = "") -> None:
        spec_dir = WS3_DIR / "batch2_stratified_replay_16" / "spectra"
        rows = []
        for _, r in b2.iterrows():
            sp = pd.read_csv(spec_dir / f"{r['case_id']}_spectra.csv")
            f = sp["frequency_thz"].to_numpy(float)
            off = sp["candidate_amplitude"].to_numpy(float)
            max_slope = float(np.max(np.abs(np.diff(off) / np.diff(f))))
            rows.append(
                {
                    "case_id": r["case_id"],
                    "stratum": r["stratum"],
                    "max_dAdf": max_slope,
                    "cst_vs_off": float(r["cst_vs_offline_mse"]),
                }
            )
        dfd = pd.DataFrame(rows)
        dfd.to_csv(data_dir / "figs9_panel_b_steepness_vs_cst.csv", index=False)
        rho, pval = spearmanr(dfd["max_dAdf"], dfd["cst_vs_off"])

        for st, col, mk in [("low", C_BLUE, "o"), ("near", C_PEACH, "s"), ("fail", C_RED, "D")]:
            sub = dfd[dfd["stratum"] == st]
            ax.scatter(
                sub["max_dAdf"],
                sub["cst_vs_off"],
                color=col,
                edgecolor="white",
                linewidth=0.9,
                marker=mk,
                s=105,
                alpha=0.95,
                label=f"Stratum: {st} (n={len(sub)})",
                zorder=5,
            )

        z = np.polyfit(dfd["max_dAdf"], np.log10(dfd["cst_vs_off"]), 1)
        xs = np.linspace(dfd["max_dAdf"].min(), dfd["max_dAdf"].max(), 50)
        ax.plot(xs, 10 ** (z[0] * xs + z[1]), color=C_DARK, linestyle="--", linewidth=1.5, alpha=0.82, zorder=3)

        ax.set_yscale("log")
        ax.set_ylim(7e-3, 0.45)
        ax.set_xlabel(r"Stored-spectrum steepness $\max |dA/df|$ ($\mathrm{THz}^{-1}$)")
        ax.set_ylabel("CST vs stored-corpus MSE")
        ax.set_title("Sharp-resonance sensitivity in Batch 2 (N = 16)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, x_grid=True, y_grid=True)
        ax.text(0.04, 0.94, f"Spearman ρ = {rho:+.3f}\n(p = {pval:.2e})", transform=ax.transAxes, ha="left", va="top", fontsize=11.8, color="#222222")
        ax.legend(loc="lower right", frameon=False, fontsize=11.4, labelspacing=0.28)
        if panel:
            add_panel_label(ax, panel, x=-0.16, y=1.10)

    def draw_s9_c(ax: plt.Axes, *, panel: str = "") -> None:
        b1_int = t6[t6["dataset"].str.startswith("batch1_")].copy().reset_index(drop=True)
        b1_int.to_csv(data_dir / "figs9_panel_c_batch1_12cases.csv", index=False)

        short_ids = [
            cid.replace("b1_", "").replace("_target_h_", " H-").replace("_source_", " S-").replace("_q", " q")
            for cid in b1_int["case_id"]
        ]
        y = np.arange(len(b1_int))[::-1]
        h = 0.39
        ax.barh(y + h / 2, b1_int["offline_vs_target_mse"], height=h, color=C_BLUE, edgecolor="white", linewidth=0.7, zorder=3)
        bar_cols = [C_PALE_BLUE if ok else C_RED for ok in b1_int["pass_interior"]]
        ax.barh(y - h / 2, b1_int["cst_vs_target_interior"], height=h, color=bar_cols, edgecolor="white", linewidth=0.7, zorder=3)

        ax.axvline(0.03, color=C_RED, linestyle="--", linewidth=1.5, zorder=5)
        ax.text(0.035, 11.2, "τ = 0.03", color=C_ROSE_TXT, fontsize=11.4, fontweight="bold", va="center")

        ax.set_xscale("log")
        ax.set_xlim(1.5e-5, 0.55)
        ax.set_ylim(-0.75, 11.9)
        ax.set_yticks(y)
        ax.set_yticklabels(short_ids, fontsize=10.8)
        ax.set_xlabel("Amplitude MSE vs target (log scale)")
        ax.set_title("Batch 1: PNN-refined PSO & CMA-ES (N = 12)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, x_grid=True, y_grid=False)

        handles = [
            Patch(facecolor=C_BLUE, edgecolor="white", label="PNN predicted"),
            Patch(facecolor=C_PALE_BLUE, edgecolor="white", label="CST pass (≤0.03)"),
            Patch(facecolor=C_RED, edgecolor="white", label="CST fail (>0.03)"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=3, frameon=False, fontsize=11.0, columnspacing=1.0, handlelength=1.3)
        if panel:
            add_panel_label(ax, panel, x=-0.452, y=1.10)

    def draw_s9_d(ax: plt.Axes, *, panel: str = "") -> None:
        a20_sum.to_csv(data_dir / "figs9_panel_d_audit20_full_criteria.csv", index=False)
        groups = [
            ("Target-H\nvalid (n=8)", "target_h_domain_valid"),
            ("Target-Self\nvalid (n=8)*", "target_self_domain_valid"),
            ("Topology-invalid\nsource (n=4)", "target_h_topology_invalid_source"),
        ]
        x = np.arange(len(groups))
        w = 0.26
        mse_r, full_r, joint_r = [], [], []
        for _, gkey in groups:
            r = a20_sum[a20_sum["group"] == gkey].iloc[0]
            n = float(r["n"])
            mse_r.append(float(r["cst_pass_mse"]) / n)
            full_r.append(float(r["cst_pass_full"]) / n)
            joint_r.append(float(r["cst_valid_joint_full"]) / n)

        ax.bar(x - w, mse_r, width=w, color=C_BLUE, edgecolor="white", linewidth=0.9, label="CST MSE ≤ 0.03 only", zorder=3)
        ax.bar(x, full_r, width=w, color=C_PEACH, edgecolor="white", linewidth=0.9, label="CST full (MSE + f0 + BW)", zorder=3)
        ax.bar(x + w, joint_r, width=w, color=C_RED, edgecolor="white", linewidth=0.9, label="Joint (full + domain-valid)", zorder=3)

        for xi, v1, v2, v3 in zip(x, mse_r, full_r, joint_r):
            ax.text(xi - w, v1 + 0.025, f"{v1*100:.0f}%", ha="center", va="bottom", fontsize=11.2, color="#222222")
            ax.text(xi, v2 + 0.025, f"{v2*100:.0f}%", ha="center", va="bottom", fontsize=11.2, color="#222222")
            ax.text(xi + w, v3 + 0.025, f"{v3*100:.0f}%", ha="center", va="bottom", fontsize=11.2, fontweight="bold", color="#222222")

        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=12.0)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Fraction passing CST criterion")
        ax.set_title("Full-criteria re-audit of Audit20 (N = 20)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, y_lim=(0.0, 1.42), y_grid=True)
        ax.legend(loc="upper right", bbox_to_anchor=(1.00, 1.00), ncol=1, frameon=False, fontsize=11.2, labelspacing=0.25)
        if panel:
            add_panel_label(ax, panel, x=-0.16, y=1.10)

    # Full 2x2 composite at virtual 15.6 x 10.90 in -> rescaled to exact 7.100 x 4.961 in
    fig = plt.figure(figsize=(15.6, 10.90))
    ax_a = fig.add_axes([0.085, 0.565, 0.390, 0.365])
    ax_b = fig.add_axes([0.575, 0.565, 0.395, 0.365])
    ax_c = fig.add_axes([0.165, 0.125, 0.315, 0.345])
    ax_d = fig.add_axes([0.575, 0.125, 0.395, 0.345])

    draw_s9_a(ax_a, panel="a")
    draw_s9_b(ax_b, panel="b")
    draw_s9_c(ax_c, panel="c")
    draw_s9_d(ax_d, panel="d")
    finalize_composite(fig, out_dir, "FigS9new", 7.100, 7.100 * (10.90 / 15.6))

    for stem, fsz, fn, letter in [
        ("FigS9new_panel_a", (7.4, 4.9), draw_s9_a, "a"),
        ("FigS9new_panel_b", (7.4, 4.9), draw_s9_b, "b"),
        ("FigS9new_panel_c", (8.0, 5.4), draw_s9_c, "c"),
        ("FigS9new_panel_d", (7.4, 4.9), draw_s9_d, "d"),
    ]:
        f, ax = plt.subplots(figsize=fsz)
        fn(ax, panel=letter)
        save_standalone(f, panel_dir / stem)
        f, ax = plt.subplots(figsize=fsz)
        fn(ax, panel="")
        save_standalone(f, ppt_dir / stem)


# =====================================================================
# FigS10new: Final Geometry (R1-M7), Target-Self (R1-M8), Metalens (R1-M9)
# =====================================================================
def build_figs10() -> None:
    out_dir = FIG_ROOT / "FigS10new"
    panel_dir = out_dir / "panels"
    ppt_dir = out_dir / "panels_for_ppt"
    data_dir = out_dir / "source_data"
    for d in (out_dir, panel_dir, ppt_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    t4 = pd.read_csv(FINAL_DIR / "table4_final_geometry_selection_3llm.csv")
    df_m8 = pd.read_csv(WS1B_DIR / "r1_major8_distance_controlled_retrieval.csv")
    df_m9 = pd.read_csv(WS1B_DIR / "r1_major9_metalens_deterministic_comparison.csv")
    df_m9_cst = pd.read_csv(WS1B_DIR / "r1_major9_metalens_cst_focusing_metrics.csv")

    def draw_s10_a(ax: plt.Axes, *, panel: str = "") -> None:
        sub = t4[t4["sampling_mode"] == "independent"].copy()
        sub.to_csv(data_dir / "figs10_panel_a_final_geometry_selection.csv", index=False)

        stages = [
            ("Direct\nRank-1", "Direct_Rank1_TS"),
            ("Domain-\nfilt. R1", "DomainFiltered_Rank1_TS"),
            ("PNN-\nrerank", "PNN_Reranked_Top1_TS"),
            ("Mem-MSE\nTop-1", "Memory_MSE_Top1_TS"),
            ("Mem-Full\n(=S@50)", "Memory_FullCriteria_Top1_TS"),
        ]
        pols = [
            ("Fixed_H200", "Fixed H-200", C_GRAY, "o", "--"),
            ("DeepSeek_exposed", "DeepSeek", C_BLUE, "s", "-"),
            ("GLM51_exposed", "GLM-5.1", C_PEACH, "^", "-"),
            ("Gemini_exposed", "Gemini-3.5-lite", C_DARK, "D", "-"),
            ("Preview_Greedy", "Preview-greedy", C_RED, "o", ":"),
        ]
        x = np.arange(len(stages))
        for pkey, plbl, col, mk, ls in pols:
            r = sub[sub["policy"] == pkey].iloc[0]
            ys = [float(r[c]) for _, c in stages]
            ax.plot(
                x,
                ys,
                color=col,
                marker=mk,
                markersize=7.6,
                markeredgecolor="white",
                markeredgewidth=0.9,
                linewidth=2.2,
                linestyle=ls,
                label=plbl,
                zorder=5 if "Preview" not in plbl else 6,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in stages], fontsize=11.0)
        ax.set_ylabel("Final single-geometry success")
        ax.set_title("Pool recovery vs final rule (seed 48)", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, y_lim=(0.20, 0.88), y_grid=True)
        ax.legend(loc="lower right", frameon=False, fontsize=11.0, labelspacing=0.25)
        if panel:
            add_panel_label(ax, panel, x=-0.18, y=1.10)

    def draw_s10_b(ax: plt.Axes, *, panel: str = "") -> None:
        df_m8.to_csv(data_dir / "figs10_panel_b_distance_controlled.csv", index=False)

        for dom, lbl, col, mk in [
            ("target_self", "Target-Self (0.5–1.0 THz)", C_BLUE, "o"),
            ("target_h", "Target-H (30–60 THz H)", C_RED, "D"),
            ("source", "Source (30–60 THz cyl.)", C_DARK, "s"),
        ]:
            sub = df_m8[df_m8["domain"] == dom].sort_values("exclusion_radius_delta")
            if len(sub) == 0:
                continue
            ax.plot(
                sub["exclusion_radius_delta"],
                sub["top1_success_nominal"],
                color=col,
                marker=mk,
                markersize=7.6,
                markeredgecolor="white",
                markeredgewidth=0.9,
                linewidth=2.3,
                label=lbl,
                zorder=5,
            )

        ax.set_xlabel("Excluded neighbor radius δ (norm. L2)")
        ax.set_ylabel("Top-1 engineering success")
        ax.set_title("Distance-controlled redundancy audit", fontsize=TITLE_FS, fontweight="normal", pad=8)
        style_axis(ax, x_grid=True, y_grid=True, y_lim=(0.0, 1.10))
        ax.text(
            0.04,
            0.88,
            r"Target-Self: 0 duplicates, $p/\lambda \leq 0.01$" + "\n" + r"Span = 0.0085; worst MSE $\leq 7.2\times10^{-5}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.6,
            color="#333333",
            zorder=8,
        )
        ax.legend(loc="lower left", frameon=False, fontsize=11.0, labelspacing=0.28)
        if panel:
            add_panel_label(ax, panel, x=-0.18, y=1.10)

    def draw_s10_c(ax: plt.Axes, *, panel: str = "") -> None:
        df_m9.to_csv(data_dir / "figs10_panel_c_metalens_pareto.csv", index=False)
        df_m9_cst.to_csv(data_dir / "figs10_panel_c_metalens_cst_focus.csv", index=False)

        det = df_m9[df_m9["selector"].str.startswith("Det-")].sort_values("mean_phase_err_rad")
        ax.plot(
            det["mean_phase_err_rad"] * 1e3,
            det["mean_amplitude"],
            color=C_DARK,
            marker="o",
            markersize=6.2,
            markeredgecolor="white",
            markeredgewidth=0.8,
            linewidth=2.0,
            linestyle="-",
            label="Det. Pareto sweep (w=0..∞)",
            zorder=4,
        )

        specials = [
            ("Manual (rank-0, w=0.15)", "Manual\n(f=80 μm, 1.82×)", C_GRAY, C_DARK, "s", 125, (20, -24), "#333333", "normal"),
            ("GLM-5.1 (LLM)", "GLM-5.1 (27/31=w0.05)\n(Δz=+15.6 μm, 1.29×)", C_RED, "white", "^", 145, (18, -6), C_ROSE_TXT, "bold"),
            ("DeepSeek (LLM)", "DeepSeek (29/31=MinPh)\n(Δr=7.0 μm, 1.04×)", C_BLUE, "white", "D", 135, (14, -18), "#224C70", "bold"),
        ]
        for key, lbl, col, ecol, mk, sz, (dx, dy), tcol, wt in specials:
            r = df_m9[df_m9["selector"] == key].iloc[0]
            px, py = float(r["mean_phase_err_rad"]) * 1e3, float(r["mean_amplitude"])
            ax.scatter(px, py, color=col, edgecolor=ecol, linewidth=1.1, marker=mk, s=sz, zorder=7)
            ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=10.4,
                color=tcol,
                fontweight=wt,
                arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.0, shrinkA=2, shrinkB=5),
                zorder=9,
            )

        ax.set_xlabel("Mean aperture phase error (mrad)")
        ax.set_ylabel("Mean element amplitude")
        ax.set_title("Metalens Pareto & CST focus check", fontsize=TITLE_FS, fontweight="normal", pad=8)
        ax.set_xlim(0.2, 16.8)
        style_axis(ax, x_grid=True, y_grid=True, y_lim=(0.812, 0.948))
        ax.legend(loc="lower right", frameon=False, fontsize=10.8)
        if panel:
            add_panel_label(ax, panel, x=-0.18, y=1.10)

    # Full 1x3 composite at virtual 16.8 x 5.6 in -> rescaled to exact 7.100 x 2.367 in
    fig = plt.figure(figsize=(16.8, 5.6))
    ax_a = fig.add_axes([0.062, 0.19, 0.258, 0.68])
    ax_b = fig.add_axes([0.392, 0.19, 0.258, 0.68])
    ax_c = fig.add_axes([0.722, 0.19, 0.258, 0.68])

    draw_s10_a(ax_a, panel="a")
    draw_s10_b(ax_b, panel="b")
    draw_s10_c(ax_c, panel="c")
    finalize_composite(fig, out_dir, "FigS10new", 7.100, 7.100 * (5.6 / 16.8))

    for stem, fsz, fn, letter in [
        ("FigS10new_panel_a", (6.6, 4.8), draw_s10_a, "a"),
        ("FigS10new_panel_b", (6.6, 4.8), draw_s10_b, "b"),
        ("FigS10new_panel_c", (6.8, 4.8), draw_s10_c, "c"),
    ]:
        f, ax = plt.subplots(figsize=fsz)
        fn(ax, panel=letter)
        save_standalone(f, panel_dir / stem)
        f, ax = plt.subplots(figsize=fsz)
        fn(ax, panel="")
        save_standalone(f, ppt_dir / stem)


def main() -> None:
    setup_basic_matplotlib()
    build_figs8()
    print("Generated strict-Morandi FigS8new")
    build_figs9()
    print("Generated strict-Morandi FigS9new")
    build_figs10()
    print("Generated strict-Morandi FigS10new")
    print(f"Synced FigS8new–FigS10new PDFs to {WILEY_SI_DIR}")


if __name__ == "__main__":
    main()
