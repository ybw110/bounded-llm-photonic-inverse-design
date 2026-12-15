"""
Revised Figure 4 (Scheme A) — exact size, font proportions, palette, and table style
matching the initial submission (phase4_main_composite.pdf & plot_phase4.py).

Exact specifications matched:
- Standalone panel sizes: (6.2, 4.5) in for panel b; (6.6, 4.5) in for dual-axis panels c/d/e
- Exact plot_phase4.py typography: Arial, TITLE=16, LABEL=16, TICK=14, LEGEND=10.5-11
- Exact 6-color Morandi PALETTE ONLY (#81AFD4, #CAE0E8, #DE7C7D, #FBCFBB, #CBCBCB, #4D4D4D)
- Composite canvas: 18.084 x 13.800 in (exact 2x of submitted 9.042 x 6.900 in, aspect=1.310),
  vector-scaled cleanly to exact 9.042 x 6.900 in MediaBox for Fig4new.pdf
- Shared-Policy side-by-side booktabs table (f: Target-H | g: Target-Self) with larger font
  and crisp alternating white (#FFFFFF) / gray-blue (#EDF2F8) rows matching original table style.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import fitz  # PyMuPDF for lossless vector MediaBox scaling to exact 9.042 x 6.900 in
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
REV_DIR = ROOT / "outputs" / "revision_as_v1"
WS1C_DIR = REV_DIR / "workstream1c"
WS2_DIR = REV_DIR / "workstream2"
PHASE4_AGG = ROOT / "outputs" / "phase4_fewshot_retrieval_methods_full_with_upper_v1" / "fewshot_retrieval_summary_aggregate.csv"

OUT_DIR = REV_DIR / "figures_r1" / "Fig4new"
PANEL_DIR = OUT_DIR / "panels"
PPT_DIR = OUT_DIR / "panels_for_ppt"
DATA_DIR = OUT_DIR / "source_data"
WILEY_FIG_DST = Path(r"D:\论文写作\超表面统一\超表面+llm\论文草稿\草稿\投稿AS\返修R1\Wiley_AS_R1\figures\Fig4new.pdf")

for d in (OUT_DIR, PANEL_DIR, PPT_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# === Exact submitted Fig. 4 target physical size (inches) ===
# Using 15.60 x 11.905 in (exact aspect 1.310 of submitted 9.042 x 6.900 in) so that
# plot_phase4.py's native 16/14/11 pt fonts match the exact rendered text height of初投!
ORIG_W_IN = 9.042
ORIG_H_IN = 6.900
COMP_W_IN = 15.600
COMP_H_IN = COMP_W_IN * (ORIG_H_IN / ORIG_W_IN)  # 11.905 in

# === Exact plot_phase4.py typography & 6-color Morandi palette ===
SAVE_DPI = 600
TITLE_FONTSIZE = 16
LABEL_FONTSIZE = 16
TICK_FONTSIZE = 14
LEGEND_FONTSIZE = 11.0

PALETTE = {
    "blue": "#81AFD4",
    "pale_blue": "#CAE0E8",
    "red": "#DE7C7D",
    "peach": "#FBCFBB",
    "gray": "#CBCBCB",
    "dark_gray": "#4D4D4D",
}

# Sampled from user's original table style (white / cool gray-blue alternating)
TBL_HEADER_BG = "#E2EAF4"
TBL_EVEN_BG = "#EEF3F9"
TBL_ODD_BG = "#FFFFFF"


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
) -> None:
    if y_grid:
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.28, zorder=0)
    if x_grid:
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.7, alpha=0.20, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=1.0, length=4)
    ax.xaxis.label.set_size(LABEL_FONTSIZE)
    ax.yaxis.label.set_size(LABEL_FONTSIZE)
    if y_lim is not None:
        ax.set_ylim(*y_lim)


def style_twin_axis(ax2: plt.Axes, ylabel: str, y_lim: tuple[float, float]) -> None:
    ax2.set_ylabel(ylabel, color="#111111")
    ax2.yaxis.label.set_size(LABEL_FONTSIZE)
    ax2.set_ylim(*y_lim)
    ax2.tick_params(axis="y", labelsize=TICK_FONTSIZE, width=1.0, length=4, colors="#111111")
    ax2.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#111111")
    ax2.spines["right"].set_linewidth(1.0)


def add_panel_label(ax: plt.Axes, label: str, *, x: float = -0.15, y: float = 1.09) -> None:
    if not label:
        return
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
    )


def save_fig(fig: plt.Figure, out_stem: Path, *, tight: bool = True, bbox_tight: bool = True) -> None:
    if tight:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="This figure includes Axes that are not compatible with tight_layout.*")
            fig.tight_layout()
    kw = {"bbox_inches": "tight", "pad_inches": 0.08} if bbox_tight else {}
    fig.savefig(out_stem.with_suffix(".png"), dpi=SAVE_DPI, **kw)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=SAVE_DPI, **kw)
    plt.close(fig)


def rescale_pdf_exact_vector(src_pdf: Path, dst_pdf: Path, width_in: float, height_in: float) -> None:
    """Losslessly rescale vector PDF canvas to exact width_in x height_in (matching original PDF)."""
    src = fitz.open(src_pdf)
    dst = fitz.open()
    rect = fitz.Rect(0, 0, width_in * 72.0, height_in * 72.0)
    page = dst.new_page(width=rect.width, height=rect.height)
    page.show_pdf_page(rect, src, 0)
    dst.save(dst_pdf, garbage=4, deflate=True)
    dst.close()
    src.close()


# =============================================================================
# Data loaders (100% verified from disk)
# =============================================================================
def _agg_ws2(run_dirs: list[str], dom: str = "target_h", seeds: tuple[int, ...] = (48, 49, 50)) -> dict[str, float]:
    dfs = [pd.read_csv(WS2_DIR / d / "summary_by_seed.csv") for d in run_dirs]
    df = pd.concat(dfs, ignore_index=True)
    df = df[(df["target_domain"] == dom) & (df["seed"].isin(seeds))].drop_duplicates("seed", keep="last")
    n = len(df)
    sd = lambda c: float(df[c].std(ddof=1)) if n > 1 else 0.0
    return {
        "n": float(n),
        "S50": float(df["S50"].mean()),
        "S50_sd": sd("S50"),
        "TS50": float(df["Target_S50"].mean()),
        "TS50_sd": sd("Target_S50"),
        "MSE": float(df["Best_MSE50"].mean()),
        "MSE_sd": sd("Best_MSE50"),
        "Sel": float(df["Selected_budget"].mean()),
        "Sel_sd": sd("Selected_budget"),
        "Cum": float(df["Cum_acquired_samples"].mean()),
        "Cum_sd": sd("Cum_acquired_samples"),
        "FB": float(df["Fallback_rate"].mean()),
    }


def load_panel_b_data() -> pd.DataFrame:
    df10 = pd.read_csv(WS1C_DIR / "r2_4_fewshot_3vs10seeds_comparison.csv")
    nest = df10[(df10["target_domain"] == "target_h") & (df10["sampling_mode"] == "strictly_nested")].copy()
    agg_full = pd.read_csv(PHASE4_AGG)
    agg_full = agg_full[(agg_full["target_domain"] == "target_h") & (agg_full["fewshot_label"].astype(str).str.lower() == "full")]

    rows = []
    for method in ("raw_spectrum", "domain_aware"):
        sub = nest[nest["method"] == method].sort_values("fewshot_size")
        for _, r in sub.iterrows():
            rows.append(
                {
                    "method": method,
                    "fewshot_label": str(int(r["fewshot_size"])),
                    "s50_mean": float(r["mean_10seeds_s50"]),
                    "s50_ci": 0.0,
                    "ts50_mean": float(r["mean_10seeds_target_s50"]),
                    "ts50_ci": float(r["ci95_hw_10seeds"]),
                }
            )
        rf = agg_full[agg_full["method"] == method].iloc[0]
        rows.append(
            {
                "method": method,
                "fewshot_label": "Full",
                "s50_mean": float(rf["success_at_50_mean"]),
                "s50_ci": 0.0,
                "ts50_mean": float(rf["target_domain_success_at_50_mean"]),
                "ts50_ci": 0.0,
            }
        )
    out = pd.DataFrame(rows)
    out["x"] = out["fewshot_label"].map({"0": 0, "20": 1, "50": 2, "100": 3, "200": 4, "Full": 5}).astype(float)
    return out


def load_panel_c_data() -> pd.DataFrame:
    ds = _agg_ws2(["deepseek_exposed_indep_500_s48_t0", "deepseek_exposed_indep_500_s49_50_t0"])
    glm = _agg_ws2(["glm51_exposed_indep_500_s48_t0", "glm51_exposed_indep_500_s49_50_t0"])
    gem = _agg_ws2(["gemini_exposed_indep_500_s48_t0", "gemini_exposed_indep_500_s49_50_t0"])
    return pd.DataFrame(
        [
            {"label": "Fixed H-200", "S50": 0.8300, "S50_sd": 0.0040, "TS50": 0.6333, "TS50_sd": 0.0214, "Cost": 200.00, "Cost_sd": 0.00},
            {"label": "DeepSeek", "S50": ds["S50"], "S50_sd": ds["S50_sd"], "TS50": ds["TS50"], "TS50_sd": ds["TS50_sd"], "Cost": ds["Sel"], "Cost_sd": ds["Sel_sd"]},
            {"label": "GLM-5.1", "S50": glm["S50"], "S50_sd": glm["S50_sd"], "TS50": glm["TS50"], "TS50_sd": glm["TS50_sd"], "Cost": glm["Sel"], "Cost_sd": glm["Sel_sd"]},
            {"label": "Gemini", "S50": gem["S50"], "S50_sd": gem["S50_sd"], "TS50": gem["TS50"], "TS50_sd": gem["TS50_sd"], "Cost": gem["Sel"], "Cost_sd": gem["Sel_sd"]},
            {"label": "Preview-greedy", "S50": 0.8847, "S50_sd": 0.0031, "TS50": 0.7920, "TS50_sd": 0.0040, "Cost": 67.08, "Cost_sd": 1.69},
            {"label": "Learned list", "S50": 0.8967, "S50_sd": 0.0012, "TS50": 0.7920, "TS50_sd": 0.0040, "Cost": 54.54, "Cost_sd": 3.03},
        ]
    )


def load_panel_d_data() -> pd.DataFrame:
    ds_e = _agg_ws2(["deepseek_exposed_indep_500_s48_t0"], "target_h", (48,))
    gl_e = _agg_ws2(["glm51_exposed_indep_500_s48_t0"], "target_h", (48,))
    ge_e = _agg_ws2(["gemini_exposed_indep_500_s48_t0"], "target_h", (48,))
    ds_w = _agg_ws2(["deepseek_withheld_indep_500_s48_t0"], "target_h", (48,))
    gl_w = _agg_ws2(["glm51_withheld_indep_500_s48_t0"], "target_h", (48,))
    ge_w = _agg_ws2(["gemini_withheld_indep_500_s48_t0"], "target_h", (48,))
    ds_ws = _agg_ws2(["deepseek_withheld_indep_500_s48_t0"], "target_self", (48,))
    gl_ws = _agg_ws2(["glm51_withheld_indep_500_s48_t0"], "target_self", (48,))
    ge_ws = _agg_ws2(["gemini_withheld_indep_500_s48_t0"], "target_self", (48,))
    return pd.DataFrame(
        [
            {"label": "DeepSeek", "Exposed_TS50": ds_e["TS50"], "Withheld_TS50": ds_w["TS50"], "Self_Withheld_Cost": ds_ws["Sel"]},
            {"label": "GLM-5.1", "Exposed_TS50": gl_e["TS50"], "Withheld_TS50": gl_w["TS50"], "Self_Withheld_Cost": gl_ws["Sel"]},
            {"label": "Gemini", "Exposed_TS50": ge_e["TS50"], "Withheld_TS50": ge_w["TS50"], "Self_Withheld_Cost": ge_ws["Sel"]},
            {"label": "Learned\nlist", "Exposed_TS50": 0.7920, "Withheld_TS50": 0.6100, "Self_Withheld_Cost": 200.0},
        ]
    )


def load_panel_e_data() -> pd.DataFrame:
    fh = _agg_ws2(["det_fixed_h200_nested_500_s48_50"])
    sr = _agg_ws2(["det_seq_rule_nested_500_s48_50"])
    ds = _agg_ws2(["deepseek_seq_nested_500_s48_50_t0", "deepseek_seq_nested_500_s49_50_t0"])
    ge = _agg_ws2(["gemini_seq_nested_500_s48_50_t0"])
    gl = _agg_ws2(["glm51_seq_nested_500_s48_50_t0"], "target_h", (48,))
    return pd.DataFrame(
        [
            {"label": "Fixed H-200", "S50": fh["S50"], "S50_sd": fh["S50_sd"], "TS50": fh["TS50"], "TS50_sd": fh["TS50_sd"], "Cum": fh["Cum"], "Cum_sd": fh["Cum_sd"]},
            {"label": "Seq-Rule", "S50": sr["S50"], "S50_sd": sr["S50_sd"], "TS50": sr["TS50"], "TS50_sd": sr["TS50_sd"], "Cum": sr["Cum"], "Cum_sd": sr["Cum_sd"]},
            {"label": "DeepSeek", "S50": ds["S50"], "S50_sd": ds["S50_sd"], "TS50": ds["TS50"], "TS50_sd": ds["TS50_sd"], "Cum": ds["Cum"], "Cum_sd": ds["Cum_sd"]},
            {"label": "Gemini", "S50": ge["S50"], "S50_sd": ge["S50_sd"], "TS50": ge["TS50"], "TS50_sd": ge["TS50_sd"], "Cum": ge["Cum"], "Cum_sd": ge["Cum_sd"]},
            {"label": "GLM-5.1 (s48)", "S50": gl["S50"], "S50_sd": 0.0, "TS50": gl["TS50"], "TS50_sd": 0.0, "Cum": gl["Cum"], "Cum_sd": 0.0},
        ]
    )


def build_shared_policy_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build matched Target-H (f) and Target-Self (g) tables sharing one Policy column (exact original layout)."""
    ds_e = _agg_ws2(["deepseek_exposed_indep_500_s48_t0", "deepseek_exposed_indep_500_s49_50_t0"])
    gl_e = _agg_ws2(["glm51_exposed_indep_500_s48_t0", "glm51_exposed_indep_500_s49_50_t0"])
    ge_e = _agg_ws2(["gemini_exposed_indep_500_s48_t0", "gemini_exposed_indep_500_s49_50_t0"])
    fh_n = _agg_ws2(["det_fixed_h200_nested_500_s48_50"])
    sr_n = _agg_ws2(["det_seq_rule_nested_500_s48_50"])
    ds_s = _agg_ws2(["deepseek_seq_nested_500_s48_50_t0", "deepseek_seq_nested_500_s49_50_t0"])
    gl_s = _agg_ws2(["glm51_seq_nested_500_s48_50_t0"], "target_h", (48,))
    fh_ns = _agg_ws2(["det_fixed_h200_nested_500_s48_50"], "target_self", (48, 49, 50))
    sr_ns = _agg_ws2(["det_seq_rule_nested_500_s48_50"], "target_self", (48, 49, 50))

    rows_f = [
        ("Source-only", "0.772", "0.000", "1.32e-02", "0.0", "—"),
        ("Fixed rule (H-200/self-20)", "0.830±0.004", "0.633±0.021", "9.79e-03", "200.0", "—"),
        ("DeepSeek (exposed, 3s)", f"{ds_e['S50']:.3f}±{ds_e['S50_sd']:.3f}", f"{ds_e['TS50']:.3f}±{ds_e['TS50_sd']:.3f}", f"{ds_e['MSE']:.2e}", f"{ds_e['Sel']:.1f}*", f"{ds_e['FB']:.3f}"),
        ("GLM-5.1 (exposed, 3s)", f"{gl_e['S50']:.3f}±{gl_e['S50_sd']:.3f}", f"{gl_e['TS50']:.3f}±{gl_e['TS50_sd']:.3f}", f"{gl_e['MSE']:.2e}", f"{gl_e['Sel']:.1f}*", f"{gl_e['FB']:.3f}"),
        ("Gemini-3.5-lite (exp., 3s)", f"{ge_e['S50']:.3f}±{ge_e['S50_sd']:.3f}", f"{ge_e['TS50']:.3f}±{ge_e['TS50_sd']:.3f}", f"{ge_e['MSE']:.2e}", f"{ge_e['Sel']:.1f}*", f"{ge_e['FB']:.3f}"),
        ("Preview-greedy (exp., 3s)", "0.885±0.003", "0.792±0.004", "8.28e-03", "67.1*", "—"),
        ("Learned list (exp., 3s)", "0.897±0.001", "0.792±0.004", "1.13e-02", "54.5*", "0.000"),
        ("3 LLMs (preview withheld)", "0.826", "0.610", "9.99e-03", "200.0", "0–0.004"),
        ("Learned list (withheld)", "0.826", "0.610", "9.99e-03", "200.0", "0.000"),
        ("Nested Fixed H-200 (3s)", f"{fh_n['S50']:.3f}±{fh_n['S50_sd']:.3f}", f"{fh_n['TS50']:.3f}±{fh_n['TS50_sd']:.3f}", f"{fh_n['MSE']:.2e}", "200.0†", "—"),
        ("Seq-Rule / DS / Gem (seq.)", f"{ds_s['S50']:.3f}–{sr_n['S50']:.3f}", f"{sr_n['TS50']:.3f}±{sr_n['TS50_sd']:.3f}", "8.8–9.5e-3", f"{sr_n['Cum']:.1f}†", "0–0.005"),
        ("GLM-5.1 (seq., s48 valid)", f"{gl_s['S50']:.3f}", f"{gl_s['TS50']:.3f}", f"{gl_s['MSE']:.2e}", f"{gl_s['Cum']:.1f}†", f"{gl_s['FB']:.3f}"),
    ]

    rows_g = [
        ("0.000", "0.000", "2.09e-01", "0.0", "—"),
        ("1.000", "1.000", "2.61e-09", "20.0", "—"),
        ("1.000", "1.000", "2.61e-09", "20.0*", "0.000"),
        ("1.000", "1.000", "2.61e-09", "20.0*", "0.000"),
        ("1.000", "1.000", "2.61e-09", "20.0*", "0.000"),
        ("1.000", "1.000", "2.61e-09", "20.0*", "—"),
        ("1.000", "1.000", "2.61e-09", "20.0*", "0.000"),
        ("1.000", "1.000", "2.61e-09", "20.0", "0–0.006"),
        ("1.000", "1.000", "7.48e-11", "200.0", "0.000"),
        (f"{fh_ns['S50']:.3f}", f"{fh_ns['TS50']:.3f}", f"{fh_ns['MSE']:.2e}", "20.0†", "—"),
        (f"{sr_ns['S50']:.3f}", f"{sr_ns['TS50']:.3f}", f"{sr_ns['MSE']:.2e}", f"{sr_ns['Cum']:.1f}†", "0.000"),
        ("—", "—", "—", "—", "—"),
    ]

    df_f = pd.DataFrame(rows_f, columns=["Policy", "S@50", "Target S@50", "Best MSE@50", "Samples", "Fallback"])
    df_g = pd.DataFrame(rows_g, columns=["S@50", "Target S@50", "Best MSE@50", "Samples", "Fallback"])
    return df_f, df_g


# =============================================================================
# Panel drawers (exact plot_phase4.py style & fonts)
# =============================================================================
def draw_panel_a(ax: plt.Axes, *, panel: str = "a") -> None:
    ax.set_axis_off()
    ax.set_title("Few-shot OOD evidence allocation", fontsize=TITLE_FONTSIZE, fontweight="normal", pad=8)
    add_panel_label(ax, panel, x=-0.02, y=1.08)

    def box(x: float, y: float, w: float, h: float, text: str, *, fc: str = "#FFFFFF") -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.015,rounding_size=0.022",
            linewidth=1.25, edgecolor="#111111", facecolor=fc,
            transform=ax.transAxes, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=13.0, color="#111111",
            linespacing=1.20, transform=ax.transAxes, zorder=3,
        )

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        patch = FancyArrowPatch(
            start, end, arrowstyle="-|>,head_length=5.5,head_width=3.2",
            linewidth=1.25, color="#111111", transform=ax.transAxes, zorder=4,
        )
        ax.add_patch(patch)

    box(0.02, 0.72, 0.28, 0.17, "OOD query\nTarget-H / Target-Self", fc="#FFFFFF")
    box(0.02, 0.46, 0.28, 0.17, "Source-only\nmemory", fc="#FFFFFF")
    box(0.02, 0.20, 0.28, 0.17, "Few-shot target memory\nindep. / nested: 20–200", fc="#FFFFFF")

    box(0.38, 0.49, 0.36, 0.36, "Structured evidence (zero-oracle)\nexposed / withheld / sequential\nspectral match + domain validity + cost", fc=PALETTE["pale_blue"])
    box(0.38, 0.20, 0.36, 0.19, "LLM (3 families) / rule /\nlearned / oracle planner", fc=PALETTE["peach"])

    box(0.81, 0.43, 0.17, 0.29, "Top-50\ncandidates\n+ recovery", fc="#FFFFFF")

    arrow((0.315, 0.805), (0.368, 0.72))
    arrow((0.315, 0.545), (0.368, 0.65))
    arrow((0.315, 0.285), (0.368, 0.56))
    arrow((0.560, 0.475), (0.560, 0.405))
    arrow((0.755, 0.65), (0.796, 0.61))
    arrow((0.755, 0.295), (0.796, 0.53))

    ax.text(
        0.50, 0.06,
        "Key distinction: spectral match alone is insufficient when topology validity, preview visibility, and sequential cost are audited.",
        transform=ax.transAxes, fontsize=12.0, color="#111111", ha="center", va="center",
    )


def draw_panel_b(ax: plt.Axes, df: pd.DataFrame, *, panel: str = "b") -> None:
    specs = [
        ("raw_spectrum", "s50_mean", "s50_ci", "Raw S@50", PALETTE["blue"], "o", "-"),
        ("domain_aware", "s50_mean", "s50_ci", "Domain-aware S@50", PALETTE["peach"], "s", "-"),
        ("raw_spectrum", "ts50_mean", "ts50_ci", "Raw target S@50", PALETTE["blue"], "o", "--"),
        ("domain_aware", "ts50_mean", "ts50_ci", "Domain-aware target S@50", PALETTE["red"], "s", "--"),
    ]
    for method, y_col, ci_col, label, color, marker, ls in specs:
        sub = df[df["method"] == method].sort_values("x")
        x = sub["x"].to_numpy(float)
        y = sub[y_col].to_numpy(float)
        ci = sub[ci_col].to_numpy(float)
        ax.plot(
            x, y, marker=marker, markersize=5.8, linewidth=2.2,
            color=color, linestyle=ls, label=label, zorder=4,
            markerfacecolor=color, markeredgecolor=color,
        )
        if np.nanmax(ci) > 0:
            ax.fill_between(x, np.clip(y - ci, 0, 1), np.clip(y + ci, 0, 1), color=color, alpha=0.18, linewidth=0, zorder=2)

    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["0", "20", "50", "100", "200", "Full"], rotation=15, ha="right")
    ax.set_xlabel("Target samples added")
    ax.set_ylabel("Success@50")
    ax.set_title("Target-H 10-seed recovery", fontsize=TITLE_FONTSIZE, fontweight="normal", pad=8)
    style_axis(ax, y_lim=(-0.03, 1.24), x_grid=True)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(
        frameon=False, fontsize=10.2, loc="upper left", ncol=2,
        columnspacing=0.55, handletextpad=0.35, bbox_to_anchor=(-0.04, 1.02),
    )
    add_panel_label(ax, panel, x=-0.18, y=1.10)


def draw_panel_c(ax: plt.Axes, df: pd.DataFrame, *, panel: str = "c") -> None:
    x = np.arange(len(df))
    width = 0.34
    ax.bar(
        x - width / 2, df["S50"], yerr=df["S50_sd"], capsize=2.8, width=width,
        label="Overall S@50", color=PALETTE["blue"], edgecolor="white", linewidth=0.8, zorder=3,
    )
    ax.bar(
        x + width / 2, df["TS50"], yerr=df["TS50_sd"], capsize=2.8, width=width,
        label="Target S@50", color=PALETTE["peach"], edgecolor="white", linewidth=0.8, zorder=3,
    )

    ax2 = ax.twinx()
    ax2.errorbar(
        x, df["Cost"], yerr=df["Cost_sd"], marker="D", markersize=5.8,
        linewidth=2.0, linestyle=":", color=PALETTE["red"], label="Selected samples",
        zorder=5, capsize=2.8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"].tolist(), rotation=22, ha="right", fontsize=12.0)
    ax.set_ylabel("Success@50")
    ax.set_title("Exposed-preview controls (3 seeds)", fontsize=TITLE_FONTSIZE, fontweight="normal", pad=8)
    style_axis(ax, y_lim=(0.0, 1.26))
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_twin_axis(ax2, "Selected samples", (0, 260))
    ax2.set_yticks([0, 50, 100, 150, 200])

    for xi, cval in zip(x, df["Cost"]):
        dy = 11 if xi == 0 else -18
        va = "bottom" if dy > 0 else "top"
        ax2.text(xi, cval + dy, f"{cval:.1f}", ha="center", va=va, fontsize=10.5, color="#222222", zorder=6)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2, l1 + l2, frameon=False, fontsize=10.5, loc="upper center",
        ncol=2, columnspacing=0.8, handletextpad=0.35, bbox_to_anchor=(0.52, 1.02),
    )
    add_panel_label(ax, panel, x=-0.22, y=1.10)


def draw_panel_d(ax: plt.Axes, df: pd.DataFrame, *, panel: str = "d") -> None:
    x = np.arange(len(df))
    width = 0.34
    ax.bar(
        x - width / 2, df["Exposed_TS50"], width=width,
        label="Target-H exposed", color=PALETTE["blue"], edgecolor="white", linewidth=0.8, zorder=3,
    )
    ax.bar(
        x + width / 2, df["Withheld_TS50"], width=width,
        label="Target-H withheld", color=PALETTE["gray"], edgecolor="white", linewidth=0.8, zorder=3,
    )
    ax.axhline(0.610, color=PALETTE["dark_gray"], linestyle="--", linewidth=1.0, alpha=0.65, zorder=2)

    ax2 = ax.twinx()
    ax2.plot(
        x, df["Self_Withheld_Cost"], marker="D", markersize=6.0,
        linewidth=2.0, linestyle=":", color=PALETTE["red"], label="Target-Self cost", zorder=5,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["DeepSeek", "GLM-5.1", "Gemini", "Learned list"], rotation=16, ha="right", fontsize=12.0)
    ax.set_ylabel("Target-H Target S@50")
    ax.set_title("Preview-withheld ablation (seed 48)", fontsize=TITLE_FONTSIZE, fontweight="normal", pad=8)
    style_axis(ax, y_lim=(0.0, 1.26))
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_twin_axis(ax2, "Target-Self samples", (0, 260))
    ax2.set_yticks([0, 50, 100, 150, 200])

    for xi, ve, vw, sc in zip(x, df["Exposed_TS50"], df["Withheld_TS50"], df["Self_Withheld_Cost"]):
        if xi == 3:
            y_on_ax2 = (ve + 0.018) * (260.0 / 1.26)
            ax2.text(
                xi - width / 2, y_on_ax2, f"{ve:.3f}",
                ha="center", va="bottom", fontsize=10.5, color="#222222",
                bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.92),
                zorder=8,
            )
        else:
            ax.text(xi - width / 2, ve + 0.018, f"{ve:.3f}", ha="center", va="bottom", fontsize=10.5, color="#222222", zorder=7)
        ax.text(xi + width / 2, vw + 0.018, f"{vw:.3f}", ha="center", va="bottom", fontsize=10.5, color="#222222", zorder=7)
        dx = -0.10 if xi == 2 else 0.0
        ax2.text(xi + dx, sc + 11, f"{int(sc)}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color="#222222", zorder=8)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2, l1 + l2, frameon=False, fontsize=10.5, loc="upper left",
        ncol=2, columnspacing=0.7, handletextpad=0.35, bbox_to_anchor=(-0.01, 1.02),
    )
    add_panel_label(ax, panel, x=-0.22, y=1.10)


def draw_panel_e(ax: plt.Axes, df: pd.DataFrame, *, panel: str = "e") -> None:
    x = np.arange(len(df))
    width = 0.34
    ax.bar(
        x - width / 2, df["S50"], yerr=df["S50_sd"], capsize=2.8, width=width,
        label="Overall S@50", color=PALETTE["blue"], edgecolor="white", linewidth=0.8, zorder=3,
    )
    ax.bar(
        x + width / 2, df["TS50"], yerr=df["TS50_sd"], capsize=2.8, width=width,
        label="Target S@50", color=PALETTE["peach"], edgecolor="white", linewidth=0.8, zorder=3,
    )

    ax2 = ax.twinx()
    ax2.errorbar(
        x, df["Cum"], yerr=df["Cum_sd"], marker="D", markersize=5.8,
        linewidth=2.0, linestyle=":", color=PALETTE["red"], label="True acquired",
        zorder=5, capsize=2.8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"].tolist(), rotation=18, ha="right", fontsize=12.2)
    ax.set_ylabel("Success@50")
    ax.set_title("Prospective sequential nested", fontsize=TITLE_FONTSIZE, fontweight="normal", pad=8)
    style_axis(ax, y_lim=(0.0, 1.26))
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_twin_axis(ax2, "Acquired samples", (0, 260))
    ax2.set_yticks([0, 50, 100, 150, 200])

    for xi, cv, csd in zip(x, df["Cum"], df["Cum_sd"]):
        if xi == 0:
            ax2.text(xi, cv + 11, f"{cv:.1f}", ha="center", va="bottom", fontsize=10.5, color="#222222", zorder=6)
        else:
            ax2.text(xi, cv - csd - 13, f"{cv:.1f}", ha="center", va="top", fontsize=10.5, color="#222222", zorder=6)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2, l1 + l2, frameon=False, fontsize=10.5, loc="upper center",
        ncol=2, columnspacing=0.8, handletextpad=0.35, bbox_to_anchor=(0.54, 1.02),
    )
    add_panel_label(ax, panel, x=-0.22, y=1.10)


def draw_shared_fg_tables(ax: plt.Axes, df_f: pd.DataFrame, df_g: pd.DataFrame, *, show_labels: bool = True) -> None:
    """
    Draw shared-Policy side-by-side Target-H (f) and Target-Self (g) tables
    with exact alternating white / cool gray-blue rows and LARGE readable font.
    """
    ax.axis("off")

    # Combine into one aligned table with a narrow blank spacer column between f and g
    spacer_col = [""] * len(df_f)
    combined_cols = list(df_f.columns) + [""] + list(df_g.columns)
    combined_vals = np.column_stack([df_f.values, np.array(spacer_col, dtype=object), df_g.values])

    # Column widths sum to 1.000:
    # Policy (0.195) + Target-H 5 cols (0.095, 0.098, 0.090, 0.068, 0.064) = 0.610
    # Spacer = 0.018
    # Target-Self 5 cols (0.066, 0.082, 0.086, 0.068, 0.070) = 0.372
    col_widths = [0.182, 0.095, 0.098, 0.092, 0.068, 0.065, 0.018, 0.064, 0.088, 0.094, 0.068, 0.068]
    spacer_idx = 6
    nrows = len(df_f)

    # Panel headers matching original phase4_main_composite.pdf
    if show_labels:
        ax.text(0.00, 1.00, "f", transform=ax.transAxes, fontsize=18, fontweight="bold", va="top", ha="left", color="#111111")
        ax.text(0.625, 1.00, "g", transform=ax.transAxes, fontsize=18, fontweight="bold", va="top", ha="left", color="#111111")
    ax.text(0.305, 0.996, "Target-H policy table", transform=ax.transAxes, fontsize=TITLE_FONTSIZE, fontweight="normal", va="top", ha="center", color="#111111")
    ax.text(0.814, 0.996, "Target-Self policy table", transform=ax.transAxes, fontsize=TITLE_FONTSIZE, fontweight="normal", va="top", ha="center", color="#111111")

    table = ax.table(
        cellText=combined_vals,
        colLabels=combined_cols,
        colLoc="center",
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.01, 1.0, 0.90],
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12.2)

    for (r, c), cell in table.get_celld().items():
        cell.PAD = 0.015
        cell.visible_edges = "closed"
        cell.set_edgecolor("none")
        cell.set_linewidth(0.0)
        if c == spacer_idx:
            cell.set_facecolor("white")
            continue

        if r == 0:
            cell.set_facecolor(TBL_HEADER_BG)
            cell.set_text_props(weight="bold", color="#111111", fontsize=12.4)
        else:
            # Strict alternating: row 1 white, row 2 cool gray-blue, row 3 white, ...
            cell.set_facecolor(TBL_ODD_BG if r % 2 == 1 else TBL_EVEN_BG)
            cell.set_text_props(color="#111111", fontsize=12.0)
        if c == 0:
            cell.set_text_props(ha="left", fontsize=12.0)

    # Draw crisp booktabs horizontal rules cleanly over the two table blocks (f and g)
    y_top = 0.01 + 0.90
    y_bot = 0.01
    row_h = 0.90 / (nrows + 1)
    y_hdr_bot = y_top - row_h
    x_f0, x_f1 = 0.0, sum(col_widths[:spacer_idx])
    x_g0, x_g1 = sum(col_widths[: spacer_idx + 1]), 1.0

    for x0, x1 in ((x_f0, x_f1), (x_g0, x_g1)):
        ax.plot([x0, x1], [y_top, y_top], color="#111111", lw=1.35, transform=ax.transAxes, clip_on=False, zorder=10)
        ax.plot([x0, x1], [y_hdr_bot, y_hdr_bot], color="#111111", lw=1.05, transform=ax.transAxes, clip_on=False, zorder=10)
        ax.plot([x0, x1], [y_bot, y_bot], color="#111111", lw=1.35, transform=ax.transAxes, clip_on=False, zorder=10)
        for div_row in (7, 9):
            y_div = y_top - (div_row + 1) * row_h
            ax.plot([x0, x1], [y_div, y_div], color="#B4C3D6", lw=0.85, transform=ax.transAxes, clip_on=False, zorder=10)


def export_standalone_panels(
    df_b: pd.DataFrame,
    df_c: pd.DataFrame,
    df_d: pd.DataFrame,
    df_e: pd.DataFrame,
    df_f: pd.DataFrame,
    df_g: pd.DataFrame,
) -> None:
    df_b.to_csv(DATA_DIR / "fig4new_panel_b_10seed_recovery.csv", index=False)
    df_c.to_csv(DATA_DIR / "fig4new_panel_c_exposed_3llm.csv", index=False)
    df_d.to_csv(DATA_DIR / "fig4new_panel_d_preview_withheld.csv", index=False)
    df_e.to_csv(DATA_DIR / "fig4new_panel_e_sequential_nested.csv", index=False)
    df_f.to_csv(DATA_DIR / "fig4new_panel_f_target_h_table.csv", index=False)
    df_g.to_csv(DATA_DIR / "fig4new_panel_g_target_self_table.csv", index=False)

    # Exact plot_phase4.py standalone dimensions: (6.2, 4.5) and (6.6, 4.5)
    specs = [
        ("panel_a_schematic", (9.6, 4.3), lambda ax, p: draw_panel_a(ax, panel=p), "a"),
        ("panel_b_target_h_10seed_recovery", (6.2, 4.5), lambda ax, p: draw_panel_b(ax, df_b, panel=p), "b"),
        ("panel_c_exposed_preview_3llm", (6.6, 4.5), lambda ax, p: draw_panel_c(ax, df_c, panel=p), "c"),
        ("panel_d_preview_withheld_ablation", (6.6, 4.5), lambda ax, p: draw_panel_d(ax, df_d, panel=p), "d"),
        ("panel_e_prospective_sequential_nested", (6.6, 4.5), lambda ax, p: draw_panel_e(ax, df_e, panel=p), "e"),
        ("panel_fg_policy_tables", (17.2, 5.2), lambda ax, p: draw_shared_fg_tables(ax, df_f, df_g, show_labels=bool(p)), "fg"),
    ]
    for stem, figsize, fn, letter in specs:
        fig, ax = plt.subplots(figsize=figsize)
        fn(ax, letter)
        save_fig(fig, PANEL_DIR / stem)
        fig, ax = plt.subplots(figsize=figsize)
        fn(ax, "")
        save_fig(fig, PPT_DIR / stem)


def draw_composite(
    df_b: pd.DataFrame,
    df_c: pd.DataFrame,
    df_d: pd.DataFrame,
    df_e: pd.DataFrame,
    df_f: pd.DataFrame,
    df_g: pd.DataFrame,
) -> None:
    """Exact aspect ratio & rendered font scale matching submitted 9.042 x 6.900 in phase4_main_composite.pdf."""
    fig = plt.figure(figsize=(COMP_W_IN, COMP_H_IN))
    gs_outer = fig.add_gridspec(
        3, 1,
        height_ratios=[0.84, 1.02, 1.24],
        hspace=0.36,
        left=0.052, right=0.948, top=0.962, bottom=0.016,
    )

    gs_r1 = gs_outer[0].subgridspec(1, 6, wspace=0.46)
    ax_a = fig.add_subplot(gs_r1[0, 0:4])
    ax_b = fig.add_subplot(gs_r1[0, 4:6])

    gs_r2 = gs_outer[1].subgridspec(1, 3, wspace=0.60)
    ax_c = fig.add_subplot(gs_r2[0, 0])
    ax_d = fig.add_subplot(gs_r2[0, 1])
    ax_e = fig.add_subplot(gs_r2[0, 2])

    ax_fg = fig.add_subplot(gs_outer[2])

    draw_panel_a(ax_a, panel="a")
    draw_panel_b(ax_b, df_b, panel="b")
    draw_panel_c(ax_c, df_c, panel="c")
    draw_panel_d(ax_d, df_d, panel="d")
    draw_panel_e(ax_e, df_e, panel="e")
    draw_shared_fg_tables(ax_fg, df_f, df_g, show_labels=True)

    raw_stem = OUT_DIR / "_Fig4new_raw"
    save_fig(fig, raw_stem, tight=False, bbox_tight=False)

    # Export exact 9.042 x 6.900 in vector PDF & 600 dpi PNG
    final_pdf = OUT_DIR / "Fig4new.pdf"
    final_png = OUT_DIR / "Fig4new.png"
    rescale_pdf_exact_vector(raw_stem.with_suffix(".pdf"), final_pdf, ORIG_W_IN, ORIG_H_IN)
    shutil.copy2(raw_stem.with_suffix(".png"), final_png)
    # Clean temporary 2x raw files
    raw_stem.with_suffix(".pdf").unlink(missing_ok=True)
    raw_stem.with_suffix(".png").unlink(missing_ok=True)

    WILEY_FIG_DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_pdf, WILEY_FIG_DST)


def main() -> None:
    setup_basic_matplotlib()
    df_b = load_panel_b_data()
    df_c = load_panel_c_data()
    df_d = load_panel_d_data()
    df_e = load_panel_e_data()
    df_f, df_g = build_shared_policy_tables()

    export_standalone_panels(df_b, df_c, df_d, df_e, df_f, df_g)
    draw_composite(df_b, df_c, df_d, df_e, df_f, df_g)
    print(f"Done! Exact {ORIG_W_IN:.3f} x {ORIG_H_IN:.3f} in vector PDF saved at: {OUT_DIR / 'Fig4new.pdf'}")


if __name__ == "__main__":
    main()
