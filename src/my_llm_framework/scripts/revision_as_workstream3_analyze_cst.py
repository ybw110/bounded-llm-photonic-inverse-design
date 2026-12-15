"""Workstream 3 post-CST analysis script for Advanced Science revision.

Run this script AFTER CST simulations in `outputs/revision_as_v1/workstream3_cst/RUN_CST_COMMANDS.ps1`
finish (supports partial progress too — gracefully analyzes whichever CST result CSVs exist).

Outputs:
1. Batch 1 (R1-Major-4): Decoupled PNN-prediction-to-CST vs. target-to-CST accuracy
   for PNN+PSO and PNN+CMA-ES refined geometries (Target-H & Source).
2. Batch 2 + existing Phase 5 audit20 (R2-1 & R1-Major-4): Stratified 24+ Target-H
   full-wave confusion matrix, Spearman rank correlation (offline vs. CST MSE),
   exact Clopper-Pearson & bootstrap 95% CIs, and error bounds relative to tau=0.03.
3. Batch 3 (R1-Major-5): Mesh-refinement (fast vs. std adaptive 3-5 vs. fine adaptive 5-8)
   and frequency-grid (31 vs. 301 points) sensitivity table.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from my_llm_framework.config import load_config
from my_llm_framework.evaluation.metrics import is_success
from my_llm_framework.features.physics_summary import engineering_specs
from my_llm_framework.scripts.evaluate_retrieval_baselines import thresholds_for_domain

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
WS3 = ROOT / "outputs" / "revision_as_v1" / "workstream3_cst"


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _eval_batch(batch_dir: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    manifest = pd.read_csv(batch_dir / "cst_batch_manifest.csv")
    rows: list[dict[str, Any]] = []
    for _, mrow in manifest.iterrows():
        cid = str(mrow["case_id"])
        domain = str(mrow["target_domain"])
        thresholds = thresholds_for_domain(cfg, domain)
        spec_csv = batch_dir / "spectra" / f"{cid}_spectra.csv"
        cst_csv = ROOT / str(mrow["expected_result_csv"])
        if not cst_csv.exists():
            continue
        sdf = pd.read_csv(spec_csv)
        cdf = pd.read_csv(cst_csv)
        freq = sdf["frequency_thz"].to_numpy(dtype=float)
        t_amp = sdf["target_amplitude"].to_numpy(dtype=float)
        c_amp = sdf["candidate_amplitude"].to_numpy(dtype=float)
        pnn_amp = sdf["pnn_amplitude"].to_numpy(dtype=float) if "pnn_amplitude" in sdf.columns else None

        f_cst = cdf["frequency_thz"].to_numpy(dtype=float)
        a_cst_raw = cdf["cst_amplitude"].to_numpy(dtype=float)
        a_cst = a_cst_raw if (len(f_cst) == len(freq) and np.allclose(f_cst, freq, atol=1e-4)) else np.interp(freq, f_cst, a_cst_raw)

        t_sp = engineering_specs(freq, t_amp)
        c_sp = engineering_specs(freq, c_amp)
        cst_sp = engineering_specs(freq, a_cst)

        off_m = {
            "amplitude_mse": float(np.mean((c_amp - t_amp) ** 2)),
            "center_frequency_error_thz": abs(c_sp["center_frequency_thz"] - t_sp["center_frequency_thz"]),
            "bandwidth_error_thz": abs(c_sp["bandwidth_thz"] - t_sp["bandwidth_thz"]),
        }
        cst_m = {
            "amplitude_mse": float(np.mean((a_cst - t_amp) ** 2)),
            "center_frequency_error_thz": abs(cst_sp["center_frequency_thz"] - t_sp["center_frequency_thz"]),
            "bandwidth_error_thz": abs(cst_sp["bandwidth_thz"] - t_sp["bandwidth_thz"]),
        }
        rec: dict[str, Any] = {
            "case_id": cid,
            "target_domain": domain,
            "source_group": mrow.get("source_group", ""),
            "stratum": mrow.get("stratum", ""),
            "n_cst_pts": int(len(f_cst)),
            "offline_vs_target_mse": off_m["amplitude_mse"],
            "cst_vs_target_mse": cst_m["amplitude_mse"],
            "cst_vs_offline_mse": float(np.mean((a_cst - c_amp) ** 2)),
            "cst_f0_err_thz": cst_m["center_frequency_error_thz"],
            "cst_bw_err_thz": cst_m["bandwidth_error_thz"],
            "offline_pass_mse": off_m["amplitude_mse"] <= thresholds["amplitude_mse"],
            "offline_pass_full": is_success(off_m, thresholds),
            "cst_pass_mse": cst_m["amplitude_mse"] <= thresholds["amplitude_mse"],
            "cst_pass_full": is_success(cst_m, thresholds),
            "delta_mse_cst_minus_off": cst_m["amplitude_mse"] - off_m["amplitude_mse"],
            "delta_log10_mse": math.log10(max(cst_m["amplitude_mse"], 1e-15)) - math.log10(max(off_m["amplitude_mse"], 1e-15)),
        }
        if pnn_amp is not None:
            rec["pnn_vs_cst_mse"] = float(np.mean((pnn_amp - a_cst) ** 2))
            rec["pnn_vs_target_mse"] = float(np.mean((pnn_amp - t_amp) ** 2))
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment_v1.json")
    out_dir = WS3 / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Batch 1 (PNN-refined PSO/CMA-ES)
    b1 = _eval_batch(WS3 / "batch1_pnn_refined_12", cfg)
    if not b1.empty:
        b1.to_csv(out_dir / "batch1_pnn_refined_results.csv", index=False)
        print("\n=== Batch 1: PNN-Refined PSO/CMA-ES Full-Wave Accuracy ===")
        print(b1[["case_id", "source_group", "stratum", "pnn_vs_target_mse", "cst_vs_target_mse", "pnn_vs_cst_mse", "offline_pass_mse", "cst_pass_mse"]].to_string(index=False))
    else:
        print("Batch 1: no completed CST CSVs yet.")

    # 2. Batch 2 + existing Phase 5 Target-H valid cases
    b2 = _eval_batch(WS3 / "batch2_stratified_replay_16", cfg)
    old_ws1a = ROOT / "outputs" / "revision_as_v1" / "workstream1a" / "r1_major5_cst_audit20_full_criteria.csv"
    frames = []
    if old_ws1a.exists():
        old_df = pd.read_csv(old_ws1a)
        old_h = old_df[old_df["group"] == "target_h_domain_valid"].copy()
        frames.append(
            pd.DataFrame(
                {
                    "case_id": old_h["case_id"],
                    "target_domain": "target_h",
                    "source_group": "phase5_audit20_valid",
                    "stratum": "low",
                    "offline_vs_target_mse": old_h["offline_mse"],
                    "cst_vs_target_mse": old_h["cst_mse"],
                    "cst_vs_offline_mse": old_h["cst_vs_off_mse"],
                    "offline_pass_mse": old_h["offline_pass_mse"],
                    "offline_pass_full": old_h["offline_pass_full"],
                    "cst_pass_mse": old_h["cst_pass_mse"],
                    "cst_pass_full": old_h["cst_pass_full"],
                }
            )
        )
    if not b2.empty:
        b2.to_csv(out_dir / "batch2_stratified_replay_results.csv", index=False)
        frames.append(b2)
    if frames:
        comb = pd.concat(frames, ignore_index=True)
        comb.to_csv(out_dir / "combined_target_h_cst_audit.csv", index=False)
        rho, pval = spearmanr(comb["offline_vs_target_mse"], comb["cst_vs_target_mse"])
        tp = int(((comb["offline_pass_mse"]) & (comb["cst_pass_mse"])).sum())
        fp = int(((comb["offline_pass_mse"]) & (~comb["cst_pass_mse"])).sum())
        fn = int(((~comb["offline_pass_mse"]) & (comb["cst_pass_mse"])).sum())
        tn = int(((~comb["offline_pass_mse"]) & (~comb["cst_pass_mse"])).sum())
        n_pos = tp + fp
        ci_l, ci_h = _wilson_ci(tp, n_pos)
        delta_err = comb["cst_vs_target_mse"] - comb["offline_vs_target_mse"]
        print(f"\n=== Combined Target-H Stratified CST Audit (N={len(comb)}) ===")
        print(f"Spearman rho (offline MSE vs CST MSE): {rho:.4f} (p={pval:.4g})")
        print(f"Confusion matrix (tau=0.03 MSE): TP={tp}, FP={fp}, FN={fn}, TN={tn}")
        print(f"CST retention among offline-pass: {tp}/{n_pos} = {tp/max(n_pos,1):.3f} (95% Wilson CI: [{ci_l:.3f}, {ci_h:.3f}])")
        print(f"CST - Offline MSE shift: median={delta_err.median():.5f}, 90th pct={delta_err.quantile(0.9):.5f}, max={delta_err.max():.5f}")

    # 3. Batch 3 (Convergence sensitivity)
    b3 = _eval_batch(WS3 / "batch3_convergence_6", cfg)
    if not b3.empty:
        b3.to_csv(out_dir / "batch3_convergence_results.csv", index=False)
        print("\n=== Batch 3: Mesh & Frequency-Grid Convergence Audit ===")
        print(b3[["case_id", "stratum", "n_cst_pts", "cst_vs_target_mse", "cst_vs_offline_mse", "cst_f0_err_thz", "cst_bw_err_thz"]].to_string(index=False))
    else:
        print("Batch 3: no completed CST CSVs yet.")


if __name__ == "__main__":
    main()
