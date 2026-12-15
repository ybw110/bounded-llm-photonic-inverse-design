"""
Revised Figure 5 — 100% aligned with original plot_phase5.py and plot_phase5_cst_audit.py
native style, exact 6-color Morandi palette, unit-cell geometry insets, and exact physical
dimensions matching submitted phase5_main_composite.pdf (7.100 x 6.055 in).

Architecture (exact 4-row layout matching submitted Fig. 5):
- Row 1 (a): User's custom 3D closed-loop CST workflow illustration (preserved intact)
- Row 2 (b, c): Closed-loop CST validation table (with Case 1 adaptive mesh row) + log-y MSE audit
- Row 3 (d, e, f, g): Four unit-cell spectrum overlays with gold/cream top-view geometry insets;
                      Panel d overlays Batch-3 adaptive 3-5 pass mesh eliminating the 60 THz spike (58x drop)
- Row 4 (h, i, j, k): Upgraded 4-panel statistical & physical-grounding strip (exact 18.5 x 4.5 in):
                      h: 48-case Offline/PNN-to-CST transfer (Retrieval n=24 rho=0.894 + PNN PSO/CMA n=12 + Self n=8 + Invalid n=4)
                      i: CST error by 5 audit cohorts (boxplot + white-edge strip)
                      j: Stratified CST pass rate (MSE <= 0.03)
                      k: CST-calibrated physical yield Pareto (N=1,500; tau_stop=0.005 strict dominance)

Outputs:
- Full 4-row composite: Fig5new.png & Fig5new.pdf (exact 7.100 x 6.055 in; synced to Wiley_AS_R1/figures/Fig5new.pdf)
- Ready-to-drop-in PPT strips: strip_bcdefg_phase5_main.png/.pdf (18.5 x 8.4 in) & strip_hijk_cst_audit_48cases.png/.pdf (18.5 x 4.5 in)
- Standalone panels with letters (panels/) and clean no-letter versions (panels_for_ppt/)
- Source-data CSVs (source_data/)
"""

from __future__ import annotations

import shutil
import sys
import warnings
from pathlib import Path

import fitz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
sys.path.insert(0, str(ROOT))

# Reuse exact original data loading helpers from plot_phase5.py
import plot_phase5 as orig_p5  # noqa: E402

REV_DIR = ROOT / "outputs" / "revision_as_v1"
FINAL_DIR = REV_DIR / "final_tables"
WS1A_DIR = REV_DIR / "workstream1a"
WS3_DIR = REV_DIR / "workstream3_cst"

ADAPT_H_CSV = WS3_DIR / "batch3_convergence_6" / "cst_results" / "b3_target_h_rep1_adapt3to5_31_cst_spectrum.csv"
TABLE6_CSV = FINAL_DIR / "table6_cst_convergence_and_bandedge_diagnostic.csv"
TABLE5C_CSV = FINAL_DIR / "table5c_cst_calibrated_stopping_pareto_3seeds.csv"
AUDIT20_CSV = WS1A_DIR / "r1_major5_cst_audit20_full_criteria.csv"
BATCH1_CSV = WS3_DIR / "analysis" / "batch1_pnn_refined_results.csv"

UPLOADED_PANEL_A = Path(
    r"C:\Users\Administrator\.gemini\antigravity\brain\0f739236-d832-4f06-b27a-95d90d3cc769\.user_uploaded\media_1797325068549_c0557b4a.jpg"
)

OUT_DIR = REV_DIR / "figures_r1" / "Fig5new"
PANEL_DIR = OUT_DIR / "panels"
PPT_DIR = OUT_DIR / "panels_for_ppt"
DATA_DIR = OUT_DIR / "source_data"
WILEY_FIG_DST = Path(r"D:\论文写作\超表面统一\超表面+llm\论文草稿\草稿\投稿AS\返修R1\Wiley_AS_R1\figures\Fig5new.pdf")

for d in (OUT_DIR, PANEL_DIR, PPT_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# === Exact submitted Fig. 5 physical size (inches) ===
ORIG_W_IN = 7.100
ORIG_H_IN = 6.055
COMP_W_IN = 18.500
COMP_H_IN = COMP_W_IN * (ORIG_H_IN / ORIG_W_IN)  # 15.777 in (exact aspect 1.1726)

# === Exact original typography & strict 6-color Morandi palette ===
SAVE_DPI = 600
TITLE_FONTSIZE = 16
LABEL_FONTSIZE = 16
TICK_FONTSIZE = 14
PANEL_FONTSIZE = 18

AUDIT_TITLE_FS = 16
AUDIT_LABEL_FS = 15
AUDIT_TICK_FS = 13
AUDIT_VALUE_FS = 12
AUDIT_LEGEND_FS = 11.5

PALETTE = {
    "blue": "#81AFD4",
    "pale_blue": "#CAE0E8",
    "red": "#DE7C7D",
    "peach": "#FBCFBB",
    "gray": "#CBCBCB",
    "dark_gray": "#4D4D4D",
}
ADAPT_ROSE = "#9E3B3E"  # Deeper rose-red strictly harmonized with PALETTE["red"] for adaptive curve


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
    label_fs: float = LABEL_FONTSIZE,
    tick_fs: float = TICK_FONTSIZE,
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


def add_panel_label(ax: plt.Axes, label: str, *, x: float = -0.12, y: float = 1.08) -> None:
    if not label:
        return
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_FONTSIZE,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
        zorder=30,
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
    src = fitz.open(src_pdf)
    dst = fitz.open()
    rect = fitz.Rect(0, 0, width_in * 72.0, height_in * 72.0)
    page = dst.new_page(width=rect.width, height=rect.height)
    page.show_pdf_page(rect, src, 0)
    dst.save(dst_pdf, garbage=4, deflate=True)
    dst.close()
    src.close()


# =============================================================================
# Data loaders for upgraded Panels b-g and h-k
# =============================================================================
def load_audit48_dataframe() -> pd.DataFrame:
    """Combine all 48 unique unit-cell CST audits:
    - 24 Target-H retrieval (8 Audit20 + 16 Batch 2 stratified: 14 low, 6 near, 4 fail)
    - 12 Batch 1 PNN-refined PSO/CMA-ES (4 Target-H PSO, 4 Target-H CMA-ES, 4 Source PSO)
    - 8 Audit20 Target-Self valid
    - 4 Audit20 Target-H topology-invalid
    """
    t6 = pd.read_csv(TABLE6_CSV)
    a20 = pd.read_csv(AUDIT20_CSV)
    b1 = pd.read_csv(BATCH1_CSV)

    rows = []
    # 1. Target-H retrieval (24 cases)
    retr = t6[t6["dataset"].isin(["phase5_audit20_target_h", "batch2_stratified_replay"])].copy()
    for _, r in retr.iterrows():
        st = str(r["stratum"])
        cohort = {"low": "Retr. low", "near": "Retr. near", "fail": "Retr. fail"}[st]
        rows.append(
            {
                "case_id": str(r["case_id"]),
                "scatter_group": "H retr. (n=24)",
                "cohort": cohort,
                "offline_mse": float(r["offline_vs_target_mse"]),
                "cst_mse_full": float(r["cst_vs_target_full"]),
                "cst_mse_interior": float(r["cst_vs_target_interior"]),
                "offline_pass_mse": float(r["offline_vs_target_mse"]) <= 0.03,
                "cst_pass_mse": bool(r["pass_interior"]),
            }
        )

    # 2. PNN-refined PSO/CMA-ES (12 cases)
    b1_map = b1.set_index("case_id")["offline_pass_mse"].to_dict()
    pnn = t6[t6["dataset"].str.startswith("batch1_")].copy()
    for _, r in pnn.iterrows():
        cid = str(r["case_id"])
        rows.append(
            {
                "case_id": cid,
                "scatter_group": "PNN opt. (n=12)",
                "cohort": "PNN opt.",
                "offline_mse": float(r["offline_vs_target_mse"]),
                "cst_mse_full": float(r["cst_vs_target_full"]),
                "cst_mse_interior": float(r["cst_vs_target_interior"]),
                "offline_pass_mse": bool(b1_map.get(cid, float(r["offline_vs_target_mse"]) <= 0.03)),
                "cst_pass_mse": bool(r["pass_interior"]),
            }
        )

    # 3. Target-Self valid (8 cases) & Target-H topology-invalid (4 cases) from Audit20
    for _, r in a20.iterrows():
        grp = str(r["group"])
        if grp == "target_self_domain_valid":
            rows.append(
                {
                    "case_id": str(r["case_id"]),
                    "scatter_group": "Self valid (n=8)",
                    "cohort": "Self valid",
                    "offline_mse": float(r["offline_mse"]),
                    "cst_mse_full": float(r["cst_mse"]),
                    "cst_mse_interior": float(r["cst_mse"]),
                    "offline_pass_mse": True,
                    "cst_pass_mse": bool(r["cst_pass_mse"]),
                }
            )
        elif grp == "target_h_topology_invalid_source":
            rows.append(
                {
                    "case_id": str(r["case_id"]),
                    "scatter_group": "H invalid (n=4)",
                    "cohort": "H invalid",
                    "offline_mse": float(r["offline_mse"]),
                    "cst_mse_full": float(r["cst_mse"]),
                    "cst_mse_interior": float(r["cst_mse"]),
                    "offline_pass_mse": True,
                    "cst_pass_mse": bool(r["cst_pass_mse"]),
                }
            )

    df = pd.DataFrame(rows)
    df["offline_mse_plot"] = df["offline_mse"].clip(lower=1e-14)
    df["cst_mse_plot"] = df["cst_mse_interior"].clip(lower=1e-14)
    return df


# =============================================================================
# Row 1: Panel a (User's custom 3D closed-loop CST diagram)
# =============================================================================
def draw_panel_a_uploaded(ax: plt.Axes, *, panel: str = "a") -> None:
    ax.set_axis_off()
    im = Image.open(UPLOADED_PANEL_A).convert("RGB")
    ax.imshow(im, interpolation="lanczos")
    ax.text(
        -0.025,
        1.02,
        panel,
        transform=ax.transAxes,
        fontsize=PANEL_FONTSIZE,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
    )
    ax.text(
        0.04,
        -0.022,
        "Closed-loop CST unit-cell validation workflow",
        transform=ax.transAxes,
        fontsize=14.0,
        va="top",
        ha="left",
        color="#111111",
    )


# =============================================================================
# Row 2 & 3: Panels b-g (exact plot_phase5.py style + Case 1 adaptive overlay)
# =============================================================================
def draw_panel_b_overview(ax: plt.Axes, cases: pd.DataFrame, *, panel_label: str | None = "b") -> None:
    """Exact plot_phase5.py draw_workflow_overview with adaptive Case 1 MSE noted transparently."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if panel_label:
        add_panel_label(ax, panel_label, x=-0.05, y=1.06)

    ax.set_title("Closed-loop CST validation", fontsize=TITLE_FONTSIZE, fontweight="normal", pad=2)

    box_y = 0.745
    box_h = 0.145
    boxes = [
        (0.03, box_y, 0.25, box_h, "LLM-selected\ncandidate", PALETTE["pale_blue"]),
        (0.37, box_y, 0.25, box_h, "CST unit-cell\nsolver", PALETTE["peach"]),
        (0.71, box_y, 0.25, box_h, "Spectrum\nMSE audit", PALETTE["blue"]),
    ]
    for x, y, w, h, label, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.012,rounding_size=0.018",
                facecolor=color, edgecolor=PALETTE["dark_gray"], linewidth=1.0, alpha=0.92,
            )
        )
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=13.2, color="#111111")

    arrow_y = box_y + box_h / 2
    for sx, ex in [(0.292, 0.358), (0.632, 0.698)]:
        ax.add_patch(
            FancyArrowPatch(
                (sx, arrow_y), (ex, arrow_y),
                arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color=PALETTE["dark_gray"],
            )
        )

    table_rows = cases[cases["case_id"].isin(orig_p5.CASE_ORDER_ALL)].copy()
    table_rows["display"] = table_rows["case_id"].map(orig_p5.CASE_LABELS)
    table_rows = table_rows.sort_values("case_order", kind="stable")

    header_y = 0.625
    first_row_y = 0.550
    row_gap = 0.098
    row_height = 0.080
    header_fs = 13.8
    row_fs = 13.4

    ax.text(0.04, header_y, "Case", fontsize=header_fs, color=PALETTE["dark_gray"], ha="left", va="center", weight="bold")
    ax.text(0.15, header_y, "Domain", fontsize=header_fs, color=PALETTE["dark_gray"], ha="left", va="center", weight="bold")
    ax.text(0.36, header_y, "Plan", fontsize=header_fs, color=PALETTE["dark_gray"], ha="left", va="center", weight="bold")
    ax.text(0.50, header_y, "n", fontsize=header_fs, color=PALETTE["dark_gray"], ha="left", va="center", weight="bold")
    ax.text(0.62, header_y, "CST MSE (vs target)", fontsize=header_fs, color=PALETTE["dark_gray"], ha="left", va="center", weight="bold")

    for i, (_, row) in enumerate(table_rows.iterrows()):
        y = first_row_y - i * row_gap
        fill = "#EBF2F8" if i % 2 == 0 else "#FFFFFF"
        ax.add_patch(
            FancyBboxPatch(
                (0.025, y - row_height / 2), 0.945, row_height,
                boxstyle="round,pad=0.004,rounding_size=0.008",
                facecolor=fill, edgecolor="none", alpha=0.95,
            )
        )
        cid = str(row["case_id"])
        domain = orig_p5.DOMAIN_LABELS.get(row["target_domain"], row["target_domain"])
        if cid == "case_005_target_h_q0287_domain_aware_fs200":
            domain = "Target-H (SI)"
        method_raw = str(row.get("final_method", ""))
        method = {"domain_aware": "DA", "raw_spectrum": "Raw"}.get(method_raw, method_raw.replace("_", "-"))
        fewshot = str(row.get("final_fewshot_label", row.get("final_fewshot_cost", "")))
        mse_str = orig_p5.sci_label(float(row["cst_vs_target_amp_mse"]))
        if cid == "case_001_target_h_q0028_domain_aware_fs100":
            mse_str = "2.46e-2 (adapt: 1.19e-3)"

        ax.text(0.04, y, str(row["display"]).replace("Case ", "C"), fontsize=row_fs, ha="left", va="center", color="#111111")
        ax.text(0.15, y, domain, fontsize=row_fs, ha="left", va="center", color="#111111")
        ax.text(0.36, y, method, fontsize=row_fs, ha="left", va="center", color="#111111")
        ax.text(0.50, y, fewshot, fontsize=row_fs, ha="left", va="center", color="#111111")
        ax.text(0.62, y, mse_str, fontsize=row_fs, ha="left", va="center", color="#111111")

    ax.text(
        0.04, 0.025,
        "C1 adapt.: 3–5 pass adaptive mesh removes 60 THz edge spike; C5: extended SI check.",
        fontsize=11.0, color=PALETTE["dark_gray"], ha="left", va="bottom",
    )


def draw_panel_c_mse_audit(
    ax: plt.Axes,
    cases: pd.DataFrame,
    *,
    panel_label: str | None = "c",
    compact: bool = True,
) -> pd.DataFrame:
    """Exact plot_phase5.py draw_mse_audit with Case 1 (adapt.) inserted right beside Case 1."""
    rows_raw = cases[cases["case_id"].isin(orig_p5.CASE_ORDER_ALL)].copy().sort_values("case_order", kind="stable")
    t6 = pd.read_csv(TABLE6_CSV)
    r_ad = t6[t6["case_id"] == "b3_target_h_rep1_adapt3to5_31"].iloc[0]

    plot_rows = []
    for _, r in rows_raw.iterrows():
        lbl = orig_p5.CASE_LABELS.get(r["case_id"], r["case_id"])
        plot_rows.append(
            {
                "label": lbl,
                "off_vs_tgt": float(r["candidate_vs_target_amp_mse"]),
                "cst_vs_tgt": float(r["cst_vs_target_amp_mse"]),
                "cst_vs_off": float(r["cst_vs_candidate_amp_mse"]),
            }
        )
        if r["case_id"] == "case_001_target_h_q0028_domain_aware_fs100":
            plot_rows.append(
                {
                    "label": "Case 1 (adapt.)",
                    "off_vs_tgt": float(r_ad["offline_vs_target_mse"]),
                    "cst_vs_tgt": float(r_ad["cst_vs_target_full"]),
                    "cst_vs_off": float(r_ad["cst_vs_offline_full"]),
                }
            )
    dfp = pd.DataFrame(plot_rows)
    x = np.arange(len(dfp), dtype=float)
    width = 0.25

    bars1 = ax.bar(x - width, dfp["off_vs_tgt"], width=width, color=PALETTE["blue"], edgecolor="white", linewidth=0.8, label="Offline vs target", zorder=3)
    bars2 = ax.bar(x, dfp["cst_vs_tgt"], width=width, color=PALETTE["red"], edgecolor="white", linewidth=0.8, label="CST vs target", zorder=3)
    bars3 = ax.bar(x + width, dfp["cst_vs_off"], width=width, color=PALETTE["peach"], edgecolor="white", linewidth=0.8, label="CST vs offline", zorder=3)

    all_v = np.concatenate([dfp["off_vs_tgt"].to_numpy(), dfp["cst_vs_tgt"].to_numpy(), dfp["cst_vs_off"].to_numpy()])
    pos = all_v[np.isfinite(all_v) & (all_v > 0)]
    ax.set_ylim(float(pos.min()) / 4.0, float(pos.max()) * 6.0)
    ax.set_yscale("log")
    ax.set_title("CST error audit", fontsize=TITLE_FONTSIZE, fontweight="normal", pad=8)
    ax.set_ylabel("Amplitude MSE")
    ax.set_xlabel("Validation case", labelpad=2)
    ax.set_xticks(x)
    ax.set_xticklabels(dfp["label"].tolist(), rotation=18, ha="right", fontsize=12.0)
    style_axis(ax, y_grid=True)

    ax.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.42 if compact else -0.36),
        fontsize=12.8 if compact else 14.0, ncol=3, borderaxespad=0.0,
        handlelength=1.6, columnspacing=1.4,
    )
    for bars, vals in [(bars1, dfp["off_vs_tgt"]), (bars2, dfp["cst_vs_tgt"]), (bars3, dfp["cst_vs_off"])]:
        for bar, val in zip(bars, vals):
            if val <= 0 or not np.isfinite(val):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2, val * 1.45,
                orig_p5.mantissa_label(float(val)),
                ha="center", va="bottom", fontsize=11.0 if compact else 12.2, color="#222222",
            )
    if panel_label:
        add_panel_label(ax, panel_label, x=-0.09, y=1.08)
    return dfp


def draw_panel_spectrum(
    ax: plt.Axes,
    row: pd.Series,
    *,
    panel_label: str | None = None,
    show_legend: bool = False,
    compact: bool = True,
    overlay_adaptive: bool = False,
) -> None:
    """Exact plot_phase5.py draw_spectrum_overlay (preserving gold/cream geometry inset) + adaptive overlay on Case 1."""
    spectra, cst = orig_p5.load_spectrum_pair(row)
    freq = spectra["frequency_thz"].to_numpy(dtype=float)
    target = spectra["target_amplitude"].to_numpy(dtype=float)
    candidate = spectra["candidate_amplitude"].to_numpy(dtype=float)
    cst_freq = cst["frequency_thz"].to_numpy(dtype=float)
    cst_amp = cst["cst_amplitude"].to_numpy(dtype=float)

    marker_step = max(1, len(cst_freq) // 28)

    ax.plot(freq, target, color=PALETTE["dark_gray"], linewidth=2.2, label="Target", zorder=3)
    ax.plot(freq, candidate, color=PALETTE["blue"], linewidth=2.2, linestyle="--", label="Offline", zorder=4)
    ax.plot(
        cst_freq, cst_amp,
        color=PALETTE["red"], linewidth=1.8, linestyle=":" if overlay_adaptive else "-",
        marker="o", markersize=3.2, markevery=marker_step,
        label="CST (fast)" if (overlay_adaptive or show_legend) else "CST",
        zorder=5,
    )

    if overlay_adaptive:
        ad = pd.read_csv(ADAPT_H_CSV)
        ax.plot(
            ad["frequency_thz"].to_numpy(float),
            ad["cst_amplitude"].to_numpy(float),
            color=ADAPT_ROSE,
            linewidth=2.0,
            marker="^",
            markersize=3.8,
            markevery=2,
            label="CST (adapt.)",
            zorder=6,
        )
    elif show_legend:
        # Dummy handle on panel g so the shared 4-item legend defines CST (adapt.) cleanly
        ax.plot([], [], color=ADAPT_ROSE, linewidth=2.0, marker="^", markersize=4.0, label="CST (adapt., d)")

    case_label = orig_p5.CASE_LABELS.get(row["case_id"], row["case_id"])
    domain = orig_p5.DOMAIN_LABELS.get(row["target_domain"], row["target_domain"])
    structure = orig_p5.STRUCTURE_LABELS.get(row["structure_type"], row["structure_type"])
    method_raw = str(row.get("final_method", ""))
    method = {"domain_aware": "DA", "raw_spectrum": "Raw"}.get(method_raw, method_raw.replace("_", "-"))
    fewshot = str(row.get("final_fewshot_label", ""))

    ax.set_title(f"{case_label} | {domain} {structure} | {method}-{fewshot}", fontsize=15.0 if compact else TITLE_FONTSIZE, fontweight="normal", pad=8)
    ax.set_xlabel("Frequency (THz)")
    ax.set_ylabel("Amplitude")

    orig_p5.draw_structure_inset(ax, row, loc="lower left", compact=compact)

    if overlay_adaptive:
        info_text = (
            f"Offline MSE {orig_p5.sci_label(float(row['candidate_vs_target_amp_mse']))}\n"
            f"CST fast {orig_p5.sci_label(float(row['cst_vs_target_amp_mse']))}\n"
            f"CST adapt 1.19e-3"
        )
    else:
        info_text = (
            f"Offline MSE {orig_p5.sci_label(float(row['candidate_vs_target_amp_mse']))}\n"
            f"CST MSE {orig_p5.sci_label(float(row['cst_vs_target_amp_mse']))}"
        )

    ax.text(
        0.48 if compact else 0.45,
        0.055,
        info_text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11.0 if overlay_adaptive else (11.8 if compact else 12.0),
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#D0D0D0", "alpha": 0.88},
        zorder=8,
    )

    style_axis(ax, x_grid=False, y_grid=True, y_lim=(-0.04, 1.08))
    if panel_label:
        add_panel_label(ax, panel_label)
    if show_legend:
        anchor = (0.93, 0.86) if overlay_adaptive else (1.00, 0.90)
        ax.legend(
            frameon=False,
            loc="upper right",
            bbox_to_anchor=anchor,
            fontsize=10.8 if compact else 12.2,
            labelspacing=0.25,
            handlelength=1.8,
        )


# =============================================================================
# Row 4: Panels h-k (exact plot_phase5_cst_audit.py style, 18.5 x 4.5 in)
# =============================================================================
SCATTER_SPECS = [
    ("H retr. (n=24)", PALETTE["red"], "o", 72),
    ("PNN opt. (n=12)", PALETTE["dark_gray"], "^", 76),
    ("Self valid (n=8)", PALETTE["blue"], "s", 68),
    ("H invalid (n=4)", PALETTE["peach"], "X", 84),
]

COHORT_ORDER = ["Self valid", "Retr. low", "Retr. near", "Retr. fail", "PNN opt."]
COHORT_COLORS = {
    "Self valid": PALETTE["blue"],
    "Retr. low": PALETTE["pale_blue"],
    "Retr. near": PALETTE["peach"],
    "Retr. fail": PALETTE["red"],
    "PNN opt.": PALETTE["gray"],
}
COHORT_POINT_COLORS = {
    "Self valid": PALETTE["blue"],
    "Retr. low": PALETTE["blue"],
    "Retr. near": PALETTE["peach"],
    "Retr. fail": PALETTE["red"],
    "PNN opt.": PALETTE["dark_gray"],
}
COHORT_MARKERS = {
    "Self valid": "s",
    "Retr. low": "o",
    "Retr. near": "o",
    "Retr. fail": "o",
    "PNN opt.": "^",
}


def draw_panel_h_scatter48(ax: plt.Axes, df48: pd.DataFrame, *, panel: str = "h") -> None:
    """Exact plot_phase5_cst_audit.py draw_scatter_offline_vs_cst upgraded to N=48."""
    threshold = 0.03
    for grp, col, mk, sz in SCATTER_SPECS:
        sub = df48[df48["scatter_group"] == grp]
        ax.scatter(
            sub["offline_mse_plot"],
            sub["cst_mse_plot"],
            s=sz,
            marker=mk,
            color=col,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
            label=grp,
            zorder=5 if "PNN" in grp else 4,
        )

    vmin, vmax = 1e-14, 1.0
    ax.plot([vmin, vmax], [vmin, vmax], color=PALETTE["dark_gray"], linestyle="--", linewidth=1.2, label="y = x", zorder=2)
    ax.axhline(threshold, color=PALETTE["red"], linestyle=":", linewidth=1.2, zorder=9)
    ax.axvline(threshold, color=PALETTE["red"], linestyle=":", linewidth=1.2, zorder=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xticks([1e-14, 1e-10, 1e-6, 1e-2])
    ax.set_yticks([1e-14, 1e-10, 1e-6, 1e-2])
    ax.set_xlabel("Offline / PNN MSE")
    ax.set_ylabel("CST vs target MSE")
    ax.set_title("Offline/PNN-to-CST (N=48)", fontsize=AUDIT_TITLE_FS, fontweight="normal", pad=10)
    style_axis(ax, x_grid=True, y_grid=True, label_fs=AUDIT_LABEL_FS, tick_fs=AUDIT_TICK_FS)

    # Clean frameless Spearman note in open upper-left space (no box!)
    ax.text(0.04, 0.94, "Retr. ρ = 0.894\n(p = 4.0e-9)", transform=ax.transAxes, fontsize=10.8, va="top", ha="left", color="#222222")
    leg = ax.legend(frameon=False, fontsize=10.0, loc="lower right", handletextpad=0.25, labelspacing=0.24, borderaxespad=0.18)
    leg.set_zorder(20)
    add_panel_label(ax, panel, x=-0.16, y=1.10)


def draw_panel_i_box48(ax: plt.Axes, df48: pd.DataFrame, *, panel: str = "i") -> None:
    """Exact plot_phase5_cst_audit.py _draw_box_strip upgraded to 5 stratified cohorts."""
    threshold = 0.03
    rng = np.random.default_rng(48)
    positions = np.arange(len(COHORT_ORDER), dtype=float)
    data = [df48[df48["cohort"] == g]["cst_mse_plot"].to_numpy(float) for g in COHORT_ORDER]

    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.2},
        boxprops={"linewidth": 1.0, "edgecolor": PALETTE["dark_gray"]},
        whiskerprops={"linewidth": 1.0, "color": PALETTE["dark_gray"]},
        capprops={"linewidth": 1.0, "color": PALETTE["dark_gray"]},
    )
    for patch, grp in zip(box["boxes"], COHORT_ORDER):
        patch.set_facecolor(COHORT_COLORS[grp])
        patch.set_alpha(0.62)

    for x, grp, vals in zip(positions, COHORT_ORDER, data):
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax.scatter(
            np.full(len(vals), x) + jitter,
            vals,
            s=46,
            marker=COHORT_MARKERS[grp],
            color=COHORT_POINT_COLORS[grp],
            edgecolor="white",
            linewidth=0.65,
            alpha=0.95,
            zorder=4,
        )

    ax.axhline(threshold, color=PALETTE["red"], linestyle=":", linewidth=1.2, label="τ = 0.03", zorder=9)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 0.65)
    ax.set_xticks(positions)
    ax.set_xticklabels(COHORT_ORDER, rotation=24, ha="right", fontsize=11.8)
    ax.set_ylabel("CST vs target MSE")
    ax.set_title("CST error by audit cohort", fontsize=AUDIT_TITLE_FS, fontweight="normal", pad=10)
    style_axis(ax, y_grid=True, label_fs=AUDIT_LABEL_FS, tick_fs=AUDIT_TICK_FS)

    # Clean n=... labels placed in open space below/above each box
    n_pos = [(0, 1.0e-5, "bottom"), (1, 1.5e-4, "top"), (2, 3.8e-3, "top"), (3, 3.8e-2, "top"), (4, 1.8e-3, "top")]
    for idx, y_lbl, va in n_pos:
        ax.text(idx, y_lbl, f"n={len(data[idx])}", ha="center", va=va, fontsize=10.2, color="#333333", zorder=10)

    leg = ax.legend(frameon=False, fontsize=11.0, loc="lower right", bbox_to_anchor=(1.00, 0.02))
    leg.set_zorder(20)
    add_panel_label(ax, panel, x=-0.16, y=1.10)


def draw_panel_j_retention(ax: plt.Axes, df48: pd.DataFrame, *, panel: str = "j") -> pd.DataFrame:
    """Exact plot_phase5_cst_audit.py draw_success_bar upgraded to stratified cohorts + PNN offline-pass."""
    rows = []
    for grp in COHORT_ORDER:
        sub = df48[df48["cohort"] == grp]
        if grp == "PNN opt.":
            sub = sub[sub["offline_pass_mse"]]  # 10 offline-MSE-passing PNN-refined cases -> 5/10 = 50%
        n_tot = len(sub)
        n_pass = int(sub["cst_pass_mse"].sum())
        rows.append({"cohort": grp, "n_pass": n_pass, "n_total": n_tot, "pass_rate": n_pass / n_tot})
    dfp = pd.DataFrame(rows)

    x = np.arange(len(dfp), dtype=float)
    bars = ax.bar(
        x,
        dfp["pass_rate"],
        width=0.62,
        color=[COHORT_COLORS[g] for g in dfp["cohort"]],
        edgecolor="white",
        linewidth=0.9,
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["Self valid", "Retr. low", "Retr. near", "Retr. fail", "PNN pass*"], rotation=24, ha="right", fontsize=11.8)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("CST pass rate\n(MSE ≤ 0.03)")
    ax.set_title("Physical retention by stratum", fontsize=AUDIT_TITLE_FS, fontweight="normal", pad=10)
    style_axis(ax, y_grid=True, label_fs=AUDIT_LABEL_FS, tick_fs=AUDIT_TICK_FS)

    for bar, (_, r) in zip(bars, dfp.iterrows()):
        h = float(r["pass_rate"])
        lbl = f"{h:.2f}\n({int(r['n_pass'])}/{int(r['n_total'])})"
        if h >= 0.45:
            ax.text(bar.get_x() + bar.get_width() / 2, h - 0.05, lbl, ha="center", va="top", fontsize=10.5, color="#222222", zorder=10)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, lbl, ha="center", va="bottom", fontsize=10.5, color="#222222", zorder=10)

    add_panel_label(ax, panel, x=-0.18, y=1.10)
    return dfp


def draw_panel_k_pareto(ax: plt.Axes, df5c: pd.DataFrame, *, panel: str = "k") -> None:
    """CST-calibrated physical yield Pareto (N=1,500) in strict 6-color Morandi plot_phase5_cst_audit.py style."""
    fh = df5c[df5c["policy"] == "Fixed_H200"].iloc[0]
    seq = df5c[df5c["policy"] != "Fixed_H200"].copy().sort_values("cum_acquired_mean")

    x_fh, y_fh = float(fh["cum_acquired_mean"]), float(fh["expected_CST_3bin"])
    xs = seq["cum_acquired_mean"].to_numpy(float)
    ys = seq["expected_CST_3bin"].to_numpy(float)
    pols = seq["policy"].tolist()

    # Subtle shaded dominance region (lower cost AND higher physical yield than Fixed H-200)
    ax.axvspan(100, x_fh, ymin=(y_fh - 0.345) / (0.450 - 0.345), ymax=1.0, color=PALETTE["pale_blue"], alpha=0.28, zorder=1)
    ax.axhline(y_fh, color=PALETTE["dark_gray"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax.axvline(x_fh, color=PALETTE["dark_gray"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    ax.plot(xs, ys, color=PALETTE["blue"], linewidth=2.2, zorder=4, label=r"Seq. sweep ($\tau_{\mathrm{stop}}$)")
    for x, y, pol in zip(xs, ys, pols):
        if pol == "Seq_0.005":
            ax.scatter([x], [y], s=115, marker="D", color=PALETTE["red"], edgecolor="white", linewidth=0.9, zorder=6)
        else:
            ax.scatter([x], [y], s=68, marker="o", color=PALETTE["blue"], edgecolor="white", linewidth=0.9, zorder=5)

    ax.scatter([x_fh], [y_fh], s=155, marker="*", color=PALETTE["dark_gray"], edgecolor="white", linewidth=0.8, zorder=7, label="Fixed H-200")

    # Crisp non-overlapping point annotations
    ann = {
        "Seq_0.030": (4, -12, "left", "top", "0.030", "#333333", "normal"),
        "Seq_0.015": (5, -10, "left", "top", "0.015", "#333333", "normal"),
        "Seq_0.010": (6, -5, "left", "top", "0.010", "#333333", "normal"),
        "Seq_0.005": (0, 8, "center", "bottom", "τ=0.005", ADAPT_ROSE, "bold"),
        "Seq_0.001": (0, 8, "center", "bottom", "0.001", "#333333", "normal"),
    }
    for x, y, pol in zip(xs, ys, pols):
        dx, dy, ha, va, txt, col, wt = ann[pol]
        ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=10.5, color=col, fontweight=wt, zorder=10)

    ax.set_xlim(100, 210)
    ax.set_ylim(0.345, 0.450)
    ax.set_xticks([100, 125, 150, 175, 200])
    ax.set_yticks([0.36, 0.38, 0.40, 0.42, 0.44])
    ax.set_xlabel("True acquired samples")
    ax.set_ylabel("CST-calibrated yield")
    ax.set_title("Calibrated physical Pareto", fontsize=AUDIT_TITLE_FS, fontweight="normal", pad=10)
    style_axis(ax, x_grid=True, y_grid=True, label_fs=AUDIT_LABEL_FS, tick_fs=AUDIT_TICK_FS)

    leg = ax.legend(frameon=False, fontsize=10.2, loc="lower right", bbox_to_anchor=(0.90, 0.02), handletextpad=0.3, borderaxespad=0.15)
    leg.set_zorder(20)
    add_panel_label(ax, panel, x=-0.18, y=1.10)


# =============================================================================
# Strip & standalone exporters + full 4-row exact-size composite
# =============================================================================
def export_strips_and_panels(cases: pd.DataFrame, df48: pd.DataFrame, df5c: pd.DataFrame) -> None:
    main_rows = cases[cases["case_id"].isin(orig_p5.CASE_ORDER_MAIN)].copy().sort_values("case_order", kind="stable").reset_index(drop=True)

    # 1. Upgraded b-g strip (exact plot_phase5.py 18.5 x 8.4 in geometry!)
    fig_bg = plt.figure(figsize=(18.5, 8.4))
    gs = GridSpec(2, 4, figure=fig_bg, wspace=0.30, hspace=0.52, height_ratios=[1.0, 1.0])
    draw_panel_b_overview(fig_bg.add_subplot(gs[0, 0:2]), cases, panel_label="b")
    gs_c = gs[0, 2:4].subgridspec(2, 20, height_ratios=[0.78, 0.14], hspace=0.0, wspace=0.0)
    df_c = draw_panel_c_mse_audit(fig_bg.add_subplot(gs_c[0, 2:20]), cases, panel_label="c", compact=True)
    for lbl, col_idx, (_, row) in zip(["d", "e", "f", "g"], [0, 1, 2, 3], main_rows.iterrows()):
        draw_panel_spectrum(
            fig_bg.add_subplot(gs[1, col_idx]),
            row,
            panel_label=lbl,
            show_legend=(lbl == "g"),
            compact=True,
            overlay_adaptive=(lbl == "d"),
        )
    fig_bg.subplots_adjust(left=0.043, right=0.992, bottom=0.145, top=0.94)
    save_fig(fig_bg, OUT_DIR / "strip_bcdefg_phase5_main", tight=False, bbox_tight=True)

    # 2. Upgraded h-k strip (exact plot_phase5_cst_audit.py 18.5 x 4.5 in geometry!)
    fig_hk = plt.figure(figsize=(18.5, 4.5))
    axes_hk = [
        fig_hk.add_axes([0.055, 0.27, 0.195, 0.56]),
        fig_hk.add_axes([0.305, 0.27, 0.185, 0.56]),
        fig_hk.add_axes([0.550, 0.27, 0.185, 0.56]),
        fig_hk.add_axes([0.795, 0.27, 0.185, 0.56]),
    ]
    draw_panel_h_scatter48(axes_hk[0], df48, panel="h")
    draw_panel_i_box48(axes_hk[1], df48, panel="i")
    df_j = draw_panel_j_retention(axes_hk[2], df48, panel="j")
    draw_panel_k_pareto(axes_hk[3], df5c, panel="k")
    save_fig(fig_hk, OUT_DIR / "strip_hijk_cst_audit_48cases", tight=False, bbox_tight=False)

    # Save source CSVs
    df_c.to_csv(DATA_DIR / "fig5new_panel_c_mse_audit.csv", index=False)
    df48.to_csv(DATA_DIR / "fig5new_panels_hi_audit48.csv", index=False)
    df_j.to_csv(DATA_DIR / "fig5new_panel_j_retention.csv", index=False)
    df5c.to_csv(DATA_DIR / "fig5new_panel_k_pareto.csv", index=False)

    # 3. Standalone individual panels (lettered in panels/, clean no-letter in panels_for_ppt/)
    standalone_specs = [
        ("panel_b_closed_loop_overview", (8.8, 4.4), lambda ax, p: draw_panel_b_overview(ax, cases, panel_label=p or None), "b"),
        ("panel_c_cst_error_audit", (8.6, 4.6), lambda ax, p: draw_panel_c_mse_audit(ax, cases, panel_label=p or None, compact=False), "c"),
        ("panel_d_case1_adaptive_overlay", (6.8, 4.5), lambda ax, p: draw_panel_spectrum(ax, main_rows.iloc[0], panel_label=p or None, show_legend=True, compact=True, overlay_adaptive=True), "d"),
        ("panel_e_case2_target_h", (6.8, 4.5), lambda ax, p: draw_panel_spectrum(ax, main_rows.iloc[1], panel_label=p or None, show_legend=False, compact=True, overlay_adaptive=False), "e"),
        ("panel_f_case3_target_self", (6.8, 4.5), lambda ax, p: draw_panel_spectrum(ax, main_rows.iloc[2], panel_label=p or None, show_legend=False, compact=True, overlay_adaptive=False), "f"),
        ("panel_g_case4_target_self", (6.8, 4.5), lambda ax, p: draw_panel_spectrum(ax, main_rows.iloc[3], panel_label=p or None, show_legend=True, compact=True, overlay_adaptive=False), "g"),
        ("panel_h_offline_pnn_vs_cst_48", (6.6, 4.5), lambda ax, p: draw_panel_h_scatter48(ax, df48, panel=p), "h"),
        ("panel_i_cst_error_cohorts_48", (6.6, 4.5), lambda ax, p: draw_panel_i_box48(ax, df48, panel=p), "i"),
        ("panel_j_physical_retention", (6.6, 4.5), lambda ax, p: draw_panel_j_retention(ax, df48, panel=p), "j"),
        ("panel_k_calibrated_pareto", (6.6, 4.5), lambda ax, p: draw_panel_k_pareto(ax, df5c, panel=p), "k"),
    ]
    for stem, figsize, fn, letter in standalone_specs:
        fig, ax = plt.subplots(figsize=figsize)
        fn(ax, letter)
        save_fig(fig, PANEL_DIR / stem)
        fig, ax = plt.subplots(figsize=figsize)
        fn(ax, "")
        save_fig(fig, PPT_DIR / stem)


def draw_full_composite(cases: pd.DataFrame, df48: pd.DataFrame, df5c: pd.DataFrame) -> None:
    """Assemble exact 4-row Fig. 5 (a + b-c + d-g + h-k) at exact aspect 7.100 x 6.055 in."""
    main_rows = cases[cases["case_id"].isin(orig_p5.CASE_ORDER_MAIN)].copy().sort_values("case_order", kind="stable").reset_index(drop=True)

    fig = plt.figure(figsize=(COMP_W_IN, COMP_H_IN))

    # Row 1 (a): top strip [left, bottom, width, height]
    ax_a = fig.add_axes([0.032, 0.794, 0.955, 0.198])
    draw_panel_a_uploaded(ax_a, panel="a")

    # Row 2 (b, c)
    ax_b = fig.add_axes([0.032, 0.540, 0.455, 0.200])
    draw_panel_b_overview(ax_b, cases, panel_label="b")

    ax_c = fig.add_axes([0.560, 0.584, 0.422, 0.154])
    draw_panel_c_mse_audit(ax_c, cases, panel_label="c", compact=True)

    # Row 3 (d, e, f, g): 4 spectrum overlays with exact geometry insets
    w3 = 0.196
    x3_starts = [0.052, 0.296, 0.540, 0.784]
    for lbl, x0, (_, row) in zip(["d", "e", "f", "g"], x3_starts, main_rows.iterrows()):
        ax_s = fig.add_axes([x0, 0.278, w3, 0.174])
        draw_panel_spectrum(
            ax_s,
            row,
            panel_label=lbl,
            show_legend=(lbl == "g"),
            compact=True,
            overlay_adaptive=(lbl == "d"),
        )

    # Row 4 (h, i, j, k): exact plot_phase5_cst_audit.py 4-panel horizontal row
    w4 = 0.186
    x4_starts = [0.056, 0.304, 0.550, 0.794]
    draw_panel_h_scatter48(fig.add_axes([x4_starts[0], 0.052, w4, 0.160]), df48, panel="h")
    draw_panel_i_box48(fig.add_axes([x4_starts[1], 0.052, w4, 0.160]), df48, panel="i")
    draw_panel_j_retention(fig.add_axes([x4_starts[2], 0.052, w4, 0.160]), df48, panel="j")
    draw_panel_k_pareto(fig.add_axes([x4_starts[3], 0.052, w4, 0.160]), df5c, panel="k")

    raw_stem = OUT_DIR / "_Fig5new_raw"
    save_fig(fig, raw_stem, tight=False, bbox_tight=False)

    final_pdf = OUT_DIR / "Fig5new.pdf"
    final_png = OUT_DIR / "Fig5new.png"
    rescale_pdf_exact_vector(raw_stem.with_suffix(".pdf"), final_pdf, ORIG_W_IN, ORIG_H_IN)
    doc = fitz.open(final_pdf)
    pix = doc[0].get_pixmap(dpi=SAVE_DPI, alpha=False)
    pix.save(str(final_png))
    doc.close()
    raw_stem.with_suffix(".pdf").unlink(missing_ok=True)
    raw_stem.with_suffix(".png").unlink(missing_ok=True)

    WILEY_FIG_DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_pdf, WILEY_FIG_DST)


def main() -> None:
    setup_basic_matplotlib()
    metrics = orig_p5.load_metrics_table()
    cases = orig_p5.load_candidates_table(metrics)
    df48 = load_audit48_dataframe()
    df5c = pd.read_csv(TABLE5C_CSV)

    export_strips_and_panels(cases, df48, df5c)
    draw_full_composite(cases, df48, df5c)
    print(f"Successfully generated 1:1 style-matched Fig5new ({ORIG_W_IN:.3f} x {ORIG_H_IN:.3f} in) at: {OUT_DIR}")


if __name__ == "__main__":
    main()
