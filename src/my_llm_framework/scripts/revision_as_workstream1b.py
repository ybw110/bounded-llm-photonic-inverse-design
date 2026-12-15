"""Workstream 1B local analyses for Advanced Science revision:
1. R1-Major-8: Geometry-level redundancy assessment and distance-controlled
   retrieval evaluation for Source, Target-H, and Target-Self (explaining Target-Self saturation).
2. R1-Major-9: Deterministic metalens selectors over the exact 31x6 candidate pool
   (pure min-phase, weighted phase-amplitude Pareto sweep, max-amp) plus full CST
   focusing diagnostics (actual focal spot position, transverse FWHM on |E|^2,
   near-axis focal energy fraction / focusing-efficiency proxy).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from my_llm_framework.config import load_config
from my_llm_framework.data.processed import load_processed_split
from my_llm_framework.evaluation.metrics import is_success, spectrum_metric_bundle
from my_llm_framework.scripts.evaluate_retrieval_baselines import thresholds_for_domain
from my_llm_framework.scripts.plot_phase5_hero_field import _read_field_ascii

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
OUT_DIR = ROOT / "outputs" / "revision_as_v1" / "workstream1b"


def _pairwise_min_l2(query_x: np.ndarray, bank_x: np.ndarray, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_dist, argmin_idx) in Euclidean distance from each query to bank."""
    q = query_x.astype(np.float64)
    b = bank_x.astype(np.float64)
    b_norm = np.sum(b * b, axis=1, keepdims=True).T
    min_d = np.empty(len(q), dtype=np.float64)
    min_i = np.empty(len(q), dtype=np.int64)
    for s in range(0, len(q), batch_size):
        e = min(s + batch_size, len(q))
        qb = q[s:e]
        q_norm = np.sum(qb * qb, axis=1, keepdims=True)
        d2 = np.maximum(q_norm + b_norm - 2.0 * (qb @ b.T), 0.0)
        idx = np.argmin(d2, axis=1)
        min_i[s:e] = idx
        min_d[s:e] = np.sqrt(d2[np.arange(e - s), idx])
    return min_d, min_i


def run_r1_major8_geometry_redundancy(cfg: dict[str, Any]) -> None:
    """Assess geometry-level redundancy & run distance-controlled evaluation across all 3 domains."""
    processed_root = ROOT / cfg["processed_root"]
    summary_rows: list[dict[str, Any]] = []
    dist_ctrl_rows: list[dict[str, Any]] = []

    for domain in ["source", "target_h", "target_self"]:
        active_dim = int(cfg["domains"][domain]["active_param_dim"])
        thresholds = thresholds_for_domain(cfg, domain)
        tr = load_processed_split(processed_root, domain, "train")
        te = load_processed_split(processed_root, domain, "test")

        tr_p_norm = tr["params"][:, :active_dim]
        te_p_norm = te["params"][:, :active_dim]
        tr_p_raw = tr["params_raw"][:, :active_dim]
        te_p_raw = te["params_raw"][:, :active_dim]
        tr_amp = np.abs(tr["spectra"]).astype(np.float64)
        te_amp = np.abs(te["spectra"]).astype(np.float64)
        freq = te["frequency"]

        # 1. Parameter-space nearest neighbor distance (normalized [0,1]^d and raw physical units)
        nn_p_norm_d, nn_p_idx = _pairwise_min_l2(te_p_norm, tr_p_norm)
        nn_p_raw_d, _ = _pairwise_min_l2(te_p_raw, tr_p_raw)

        # 2. Spectral amplitude nearest neighbor MSE (and its parameter distance!)
        # Compute via matrix op on amplitudes
        b_norm = np.sum(tr_amp * tr_amp, axis=1, keepdims=True).T
        nn_amp_mse = np.empty(len(te_amp), dtype=np.float64)
        nn_amp_idx = np.empty(len(te_amp), dtype=np.int64)
        F = tr_amp.shape[1]
        for s in range(0, len(te_amp), 512):
            e = min(s + 512, len(te_amp))
            qb = te_amp[s:e]
            q_norm = np.sum(qb * qb, axis=1, keepdims=True)
            d2 = np.maximum(q_norm + b_norm - 2.0 * (qb @ tr_amp.T), 0.0) / F
            idx = np.argmin(d2, axis=1)
            nn_amp_idx[s:e] = idx
            nn_amp_mse[s:e] = d2[np.arange(e - s), idx]

        # Parameter distance to the spectral nearest neighbor
        spec_nn_param_dist = np.linalg.norm(te_p_norm - tr_p_norm[nn_amp_idx], axis=1)

        # Unique rounded geometry vectors in train & exact duplicate check between train and test
        tr_tuples = {tuple(np.round(row, 6)) for row in tr_p_raw}
        te_exact_dup = sum(1 for row in te_p_raw if tuple(np.round(row, 6)) in tr_tuples)

        # Amplitude dynamic range across the dataset (CRITICAL physical explanation for Target-Self!)
        amp_range_all = float(te_amp.max() - te_amp.min())
        amp_std_across_samples = float(np.std(te_amp))
        amp_mean_per_sample_span = float(np.mean(te_amp.max(axis=1) - te_amp.min(axis=1)))

        summary_rows.append(
            {
                "domain": domain,
                "active_dim": active_dim,
                "n_train": len(tr_p_norm),
                "n_test": len(te_p_norm),
                "exact_param_duplicates_in_train": int(te_exact_dup),
                "param_nn_norm_min": float(np.min(nn_p_norm_d)),
                "param_nn_norm_p05": float(np.percentile(nn_p_norm_d, 5)),
                "param_nn_norm_median": float(np.median(nn_p_norm_d)),
                "param_nn_norm_p95": float(np.percentile(nn_p_norm_d, 95)),
                "frac_param_nn_below_0p02": float(np.mean(nn_p_norm_d < 0.02)),
                "frac_param_nn_below_0p05": float(np.mean(nn_p_norm_d < 0.05)),
                "param_nn_raw_median": float(np.median(nn_p_raw_d)),
                "spec_nn_amp_mse_median": float(np.median(nn_amp_mse)),
                "spec_nn_param_dist_median": float(np.median(spec_nn_param_dist)),
                "test_amp_global_min": float(te_amp.min()),
                "test_amp_global_max": float(te_amp.max()),
                "test_amp_global_range": amp_range_all,
                "test_amp_global_std": amp_std_across_samples,
                "test_amp_mean_curve_span": amp_mean_per_sample_span,
                "theoretical_worst_amp_mse_upper": float(amp_range_all**2),
            }
        )

        # 3. Distance-controlled evaluation: mask out ANY train entry within normalized param L2 < delta
        # Evaluate raw-spectrum Top-1 retrieval success & MSE as a function of exclusion radius delta!
        tr_ri = np.hstack([np.real(tr["spectra"]), np.imag(tr["spectra"])]).astype(np.float64)
        te_ri = np.hstack([np.real(te["spectra"]), np.imag(te["spectra"])]).astype(np.float64)
        mean_ri = tr_ri.mean(axis=0, keepdims=True)
        std_ri = tr_ri.std(axis=0, keepdims=True) + 1e-8
        tr_ri_n = (tr_ri - mean_ri) / std_ri
        te_ri_n = (te_ri - mean_ri) / std_ri

        # Use up to 551 queries (all of Target-Self, first 551 of Source/Target-H for matched fast audit)
        n_eval = min(len(te_p_norm), 551)
        deltas = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
        b_ri_norm = np.sum(tr_ri_n * tr_ri_n, axis=1, keepdims=True).T
        b_p_norm = np.sum(tr_p_norm * tr_p_norm, axis=1, keepdims=True).T

        # Precompute matrices for n_eval queries
        q_ri = te_ri_n[:n_eval]
        q_p = te_p_norm[:n_eval].astype(np.float64)
        spec_d2 = np.maximum(np.sum(q_ri * q_ri, axis=1, keepdims=True) + b_ri_norm - 2.0 * (q_ri @ tr_ri_n.T), 0.0)
        param_d = np.sqrt(np.maximum(np.sum(q_p * q_p, axis=1, keepdims=True) + b_p_norm - 2.0 * (q_p @ tr_p_norm.astype(np.float64).T), 0.0))

        for delta in deltas:
            masked_d2 = np.where(param_d >= delta, spec_d2, np.inf)
            valid_q = np.isfinite(masked_d2).any(axis=1)
            top1_idx = np.argmin(masked_d2, axis=1)
            mses = []
            succs = []
            strict_1e6 = []
            for i in range(n_eval):
                if not valid_q[i]:
                    continue
                cand_spec = tr["spectra"][top1_idx[i]]
                m = spectrum_metric_bundle(cand_spec, te["spectra"][i], freq)
                mses.append(m["amplitude_mse"])
                succs.append(is_success(m, thresholds))
                strict_1e6.append(m["amplitude_mse"] < 1e-6)
            dist_ctrl_rows.append(
                {
                    "domain": domain,
                    "exclusion_radius_delta": delta,
                    "n_eval": int(len(mses)),
                    "top1_success_nominal": float(np.mean(succs)) if succs else np.nan,
                    "top1_mse_below_1e6": float(np.mean(strict_1e6)) if strict_1e6 else np.nan,
                    "top1_median_amp_mse": float(np.median(mses)) if mses else np.nan,
                    "top1_mean_amp_mse": float(np.mean(mses)) if mses else np.nan,
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    dc_df = pd.DataFrame(dist_ctrl_rows)
    sum_df.to_csv(OUT_DIR / "r1_major8_geometry_redundancy_summary.csv", index=False)
    dc_df.to_csv(OUT_DIR / "r1_major8_distance_controlled_retrieval.csv", index=False)

    print("\n=== [R1-Major-8] Geometry Redundancy & Spectral Dynamic Range Audit ===")
    print(sum_df.to_string(index=False))
    print("\n=== [R1-Major-8] Distance-Controlled Retrieval (Masking Train Neighbors Within Normalized Param L2 < delta) ===")
    print(dc_df.to_string(index=False))


def _compute_fwhm_1d(x: np.ndarray, intensity: np.ndarray, peak_idx: int) -> float:
    """Compute FWHM around peak_idx via linear interpolation on 1D intensity profile."""
    peak_val = float(intensity[peak_idx])
    if peak_val <= 0:
        return float("nan")
    half = 0.5 * peak_val
    # Search left
    x_left = float("nan")
    for i in range(peak_idx, 0, -1):
        if intensity[i - 1] <= half <= intensity[i]:
            t = (half - intensity[i - 1]) / max(intensity[i] - intensity[i - 1], 1e-12)
            x_left = float(x[i - 1] + t * (x[i] - x[i - 1]))
            break
    # Search right
    x_right = float("nan")
    for i in range(peak_idx, len(intensity) - 1):
        if intensity[i + 1] <= half <= intensity[i]:
            t = (half - intensity[i + 1]) / max(intensity[i] - intensity[i + 1], 1e-12)
            x_right = float(x[i + 1] - t * (x[i + 1] - x[i]))
            break
    if np.isfinite(x_left) and np.isfinite(x_right):
        return float(x_right - x_left)
    return float("nan")


def run_r1_major9_metalens_baselines_and_focusing() -> None:
    """1. Deterministic metalens selectors on identical 31x6 candidate pool;
       2. Full CST focusing metrics (focal position, FWHM on |E|^2, focal energy ratio).
    """
    manual_dir = ROOT / "outputs" / "phase6_metalens_manual_source_v1"
    deepseek_dir = ROOT / "outputs" / "phase6_metalens_deepseek_source_v1"
    glm_dir = ROOT / "outputs" / "phase6_metalens_glm51_source_v1"

    pool = pd.read_csv(manual_dir / "phase6_device_candidate_pool.csv")
    # Build deterministic selectors over the EXACT top-6 pool
    selectors: dict[str, pd.DataFrame] = {}

    # Existing policies loaded from saved outputs
    selectors["Manual (rank-0, w=0.15)"] = pd.read_csv(manual_dir / "phase6_metalens_units.csv")
    selectors["DeepSeek (LLM)"] = pd.read_csv(deepseek_dir / "phase6_metalens_units.csv")
    selectors["GLM-5.1 (LLM)"] = pd.read_csv(glm_dir / "phase6_metalens_units.csv")

    # Deterministic pure phase-error minimizer
    det_min_phase = (
        pool.sort_values(["unit_id", "phase_error_rad", "selected_amplitude"], ascending=[True, True, False], kind="stable")
        .groupby("unit_id", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    selectors["Det-MinPhase (w=0.00)"] = det_min_phase

    # Deterministic weighted phase-amplitude sweep: score = |dphi| + w * (1 - A)
    for w in [0.01, 0.02, 0.05, 0.10, 0.25, 0.50]:
        tmp = pool.copy()
        tmp["_obj"] = tmp["phase_error_rad"] + w * (1.0 - tmp["selected_amplitude"])
        sel = (
            tmp.sort_values(["unit_id", "_obj", "phase_error_rad"], ascending=[True, True, True], kind="stable")
            .groupby("unit_id", as_index=False)
            .head(1)
            .reset_index(drop=True)
        )
        selectors[f"Det-Weighted (w={w:.2f})"] = sel

    # Deterministic max-amplitude selector
    det_max_amp = (
        pool.sort_values(["unit_id", "selected_amplitude", "phase_error_rad"], ascending=[True, False, True], kind="stable")
        .groupby("unit_id", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    selectors["Det-MaxAmp"] = det_max_amp

    # Compute design metrics & mirror symmetry & rank agreement with DeepSeek / GLM-5.1
    ds_ranks = selectors["DeepSeek (LLM)"].sort_values("unit_id")["candidate_rank"].to_numpy()
    glm_ranks = selectors["GLM-5.1 (LLM)"].sort_values("unit_id")["candidate_rank"].to_numpy()

    design_rows: list[dict[str, Any]] = []
    for name, df in selectors.items():
        df = df.sort_values("unit_id").reset_index(drop=True)
        ranks = df["candidate_rank"].to_numpy()
        # Check mirror symmetry: unit i vs unit (30 - i)
        n_u = len(df)
        sym_pairs = sum(1 for i in range(n_u // 2) if int(df.loc[i, "source_index"]) == int(df.loc[n_u - 1 - i, "source_index"]))
        design_rows.append(
            {
                "selector": name,
                "mean_phase_err_rad": float(df["phase_error_rad"].mean()),
                "max_phase_err_rad": float(df["phase_error_rad"].max()),
                "mean_amplitude": float(df["selected_amplitude"].mean()),
                "min_amplitude": float(df["selected_amplitude"].min()),
                "mean_orig_score_w015": float(df["candidate_score"].mean()),
                "non_rank0_units": int((ranks != 0).sum()),
                "mirror_symmetric_pairs_of_15": int(sym_pairs),
                "match_deepseek_units_of_31": int((ranks == ds_ranks).sum()),
                "match_glm51_units_of_31": int((ranks == glm_ranks).sum()),
            }
        )

    design_df = pd.DataFrame(design_rows)
    design_df.to_csv(OUT_DIR / "r1_major9_metalens_deterministic_comparison.csv", index=False)
    print("\n=== [R1-Major-9] Metalens Deterministic vs. LLM Selectors Over Shared 31x6 Pool ===")
    print(design_df.to_string(index=False))

    # 2. Focusing diagnostics from the 3 non-fast substrate-2um CST field maps
    wavelength_um = 299.792458 / 48.0  # 6.2457 um at 48 THz
    designed_f = 80.0
    aperture_half = 52.5  # 105 um total aperture

    runs = [
        ("Manual", manual_dir / "cst_results_nonfast_substrate2_execute" / "phase5_hero_metalens_field_export_expected"),
        ("DeepSeek", deepseek_dir / "cst_results_nonfast_substrate2_execute" / "phase5_hero_metalens_field_export_expected"),
        ("GLM-5.1", glm_dir / "cst_results_nonfast_substrate2_execute" / "phase5_hero_metalens_field_export_expected"),
    ]
    parsed = {}
    for label, path in runs:
        f_df = _read_field_ascii(path)
        piv = f_df.pivot_table(index="z", columns="x", values="field_abs", aggfunc="mean").sort_index().sort_index(axis=1)
        parsed[label] = (piv.columns.to_numpy(dtype=float), piv.index.to_numpy(dtype=float), piv.to_numpy(dtype=float))

    # Common normalization scale on |E| across all 3 maps (matches manuscript)
    # Wait: manuscript normalizes relative to focal-plane / common ref; let's compute both raw and normalized ratios (ratios are scale-invariant!)
    focus_rows: list[dict[str, Any]] = []
    for label, (x, z, E_abs) in parsed.items():
        I = E_abs**2  # optical intensity proportional to |E|^2
        dx = float(np.median(np.diff(x)))

        # Designed focal plane z = 80 um
        z80_idx = int(np.argmin(np.abs(z - designed_f)))
        z80_val = float(z[z80_idx])
        I_z80 = I[z80_idx, :]
        E_z80 = E_abs[z80_idx, :]

        # Restrict peak search at z=80 to within aperture (|x| <= 52.5) and near-axis (|x| <= 10)
        ap_mask = np.abs(x) <= aperture_half
        near_x_mask = np.abs(x) <= 10.0
        z_win_mask = (z >= 60.0) & (z <= 105.0)

        # Restricted near-axis near-focal window: |x|<=10, 60<=z<=105
        sub_I = np.where(z_win_mask[:, None] & near_x_mask[None, :], I, -np.inf)
        rz_idx, rx_idx = np.unravel_index(int(np.argmax(sub_I)), sub_I.shape)
        x_peak_win = float(x[rx_idx])
        z_peak_win = float(z[rz_idx])
        I_at_zpeak = I[rz_idx, :]

        # FWHM on intensity |E|^2 at z=z_peak_win (around x_peak_win) and at z=80 (around peak within |x|<=10)
        fwhm_zpeak = _compute_fwhm_1d(x, I_at_zpeak, int(rx_idx))
        # At z=80, peak within near-axis |x|<=10
        sub_z80_near = np.where(near_x_mask, I_z80, -np.inf)
        x80_near_idx = int(np.argmax(sub_z80_near))
        fwhm_z80_near = _compute_fwhm_1d(x, I_z80, x80_near_idx)

        # Aperture-integrated intensity at z=80 and z=z_peak_win
        total_I_z80_ap = float(np.sum(I_z80[ap_mask]))
        total_I_zpeak_ap = float(np.sum(I_at_zpeak[ap_mask]))

        # Relative focusing-efficiency proxies (power within focal spot / total power across aperture plane):
        # (a) within |x - x_peak| <= 1.5 * FWHM (standard 3*FWHM window!)
        if np.isfinite(fwhm_zpeak):
            spot_mask_3fwhm = np.abs(x - x_peak_win) <= 1.5 * fwhm_zpeak
            eff_3fwhm_zpeak = float(np.sum(I_at_zpeak[spot_mask_3fwhm]) / max(total_I_zpeak_ap, 1e-12))
        else:
            eff_3fwhm_zpeak = float("nan")

        # (b) fixed physical near-axis focal aperture |x| <= 10 um (approx +/- 1.6 lambda) at z=80 and z=z_peak
        eff_near10_z80 = float(np.sum(I_z80[near_x_mask]) / max(total_I_z80_ap, 1e-12))
        eff_near10_zpeak = float(np.sum(I_at_zpeak[near_x_mask]) / max(total_I_zpeak_ap, 1e-12))

        # (c) Strehl-like peak-to-mean intensity enhancement in aperture at z=80 and z=z_peak
        enh_z80_onaxis = float(I_z80[int(np.argmin(np.abs(x)))] / max(np.mean(I_z80[ap_mask]), 1e-12))
        enh_zpeak_win = float(I[rz_idx, rx_idx] / max(np.mean(I_at_zpeak[ap_mask]), 1e-12))

        focus_rows.append(
            {
                "selector": label,
                "wavelength_um": round(wavelength_um, 4),
                "grid_dx_um": round(dx, 3),
                "designed_f_um": designed_f,
                "win_peak_x_um": round(x_peak_win, 3),
                "win_peak_z_um": round(z_peak_win, 3),
                "axial_shift_dz_um": round(z_peak_win - designed_f, 3),
                "lateral_shift_dx_um": round(x_peak_win, 3),
                "radial_focus_err_um": round(float(np.hypot(x_peak_win, z_peak_win - designed_f)), 3),
                "fwhm_at_zpeak_um": round(fwhm_zpeak, 3) if np.isfinite(fwhm_zpeak) else np.nan,
                "fwhm_at_zpeak_lambda": round(fwhm_zpeak / wavelength_um, 3) if np.isfinite(fwhm_zpeak) else np.nan,
                "fwhm_at_z80_near_um": round(fwhm_z80_near, 3) if np.isfinite(fwhm_z80_near) else np.nan,
                "power_frac_3fwhm_at_zpeak": round(eff_3fwhm_zpeak, 4) if np.isfinite(eff_3fwhm_zpeak) else np.nan,
                "power_frac_absx_le10_z80": round(eff_near10_z80, 4),
                "power_frac_absx_le10_zpeak": round(eff_near10_zpeak, 4),
                "intensity_enh_onaxis_z80": round(enh_z80_onaxis, 4),
                "intensity_enh_peak_zpeak": round(enh_zpeak_win, 4),
                "raw_peak_E_win": round(float(E_abs[rz_idx, rx_idx]), 4),
                "raw_center_E_z80": round(float(E_z80[int(np.argmin(np.abs(x)))]), 4),
            }
        )

    focus_df = pd.DataFrame(focus_rows)
    focus_df.to_csv(OUT_DIR / "r1_major9_metalens_cst_focusing_metrics.csv", index=False)
    print("\n=== [R1-Major-9] Metalens CST Focusing Diagnostics (|E|^2 Intensity, lambda=6.246 um) ===")
    print(focus_df.to_string(index=False))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "experiment_v1.json")
    run_r1_major8_geometry_redundancy(cfg)
    run_r1_major9_metalens_baselines_and_focusing()
    print(f"\nSaved Workstream 1B outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
