"""Workstream 1A local analyses for Advanced Science revision:
1. R1-Major-5: Full success criteria (amplitude MSE + center-frequency error + bandwidth error)
   for all 20 exported CST audit cases (outputs/phase5_cst_audit20_v1).
2. R1-Major-6: Paired query-level bootstrap 95% confidence intervals (B=10,000)
   for between-policy differences on shared 500-query OOD replay pools.
3. R1-Major-7: Candidate-pool recovery (Target S@50) vs. actual single final-geometry
   joint success (direct Top-1, domain-filtered Top-1, and PNN-reranked Top-1)
   within each selected retrieval pool.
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
from my_llm_framework.features.physics_summary import engineering_specs
from my_llm_framework.scripts.evaluate_fewshot_retrieval_recovery import build_fewshot_memory_bank
from my_llm_framework.scripts.evaluate_retrieval_baselines import retrieve_for_method, thresholds_for_domain
from my_llm_framework.surrogates.pnn_forward import PNNForwardSurrogate

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
OUT_DIR = ROOT / "outputs" / "revision_as_v1" / "workstream1a"


def run_r1_major5_cst_full_criteria(cfg: dict[str, Any]) -> pd.DataFrame:
    """Re-evaluate all 20 CST audit cases under full offline criteria (MSE + f0 + BW)."""
    audit_dir = ROOT / "outputs" / "phase5_cst_audit20_v1"
    metrics_df = pd.read_csv(audit_dir / "phase5_cst_case_metrics.csv")
    cand_df = pd.read_csv(audit_dir / "phase5_cst_candidates.csv")
    merged = metrics_df.merge(
        cand_df[["case_id", "phase5_selection_group", "domain_valid", "selected_bank_domain"]],
        on="case_id",
        how="left",
    )

    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        domain = str(row["target_domain"])
        thresholds = thresholds_for_domain(cfg, domain)
        spec_df = pd.read_csv(ROOT / str(row["spectra_csv"]))
        cst_df = pd.read_csv(ROOT / str(row["cst_csv"]))

        freq_ref = spec_df["frequency_thz"].to_numpy(dtype=float)
        target_amp = spec_df["target_amplitude"].to_numpy(dtype=float)
        cand_amp = spec_df["candidate_amplitude"].to_numpy(dtype=float)

        freq_cst = cst_df["frequency_thz"].to_numpy(dtype=float)
        cst_amp_raw = cst_df["cst_amplitude"].to_numpy(dtype=float)
        # Align CST spectrum onto target frequency grid if point counts differ
        if len(freq_cst) == len(freq_ref) and np.allclose(freq_cst, freq_ref, atol=1e-4):
            cst_amp = cst_amp_raw
        else:
            cst_amp = np.interp(freq_ref, freq_cst, cst_amp_raw)

        # Compute engineering specs on amplitude curves (same logic as spectrum_metric_bundle)
        target_specs = engineering_specs(freq_ref, target_amp)
        cand_specs = engineering_specs(freq_ref, cand_amp)
        cst_specs = engineering_specs(freq_ref, cst_amp)

        off_metrics = {
            "amplitude_mse": float(np.mean((cand_amp - target_amp) ** 2)),
            "amplitude_mae": float(np.mean(np.abs(cand_amp - target_amp))),
            "center_frequency_error_thz": abs(cand_specs["center_frequency_thz"] - target_specs["center_frequency_thz"]),
            "bandwidth_error_thz": abs(cand_specs["bandwidth_thz"] - target_specs["bandwidth_thz"]),
            "suppression_depth_error_db": abs(cand_specs["suppression_depth_db"] - target_specs["suppression_depth_db"]),
        }
        cst_metrics = {
            "amplitude_mse": float(np.mean((cst_amp - target_amp) ** 2)),
            "amplitude_mae": float(np.mean(np.abs(cst_amp - target_amp))),
            "center_frequency_error_thz": abs(cst_specs["center_frequency_thz"] - target_specs["center_frequency_thz"]),
            "bandwidth_error_thz": abs(cst_specs["bandwidth_thz"] - target_specs["bandwidth_thz"]),
            "suppression_depth_error_db": abs(cst_specs["suppression_depth_db"] - target_specs["suppression_depth_db"]),
        }
        cst_vs_off_metrics = {
            "amplitude_mse": float(np.mean((cst_amp - cand_amp) ** 2)),
            "center_frequency_error_thz": abs(cst_specs["center_frequency_thz"] - cand_specs["center_frequency_thz"]),
            "bandwidth_error_thz": abs(cst_specs["bandwidth_thz"] - cand_specs["bandwidth_thz"]),
        }

        off_pass_mse = off_metrics["amplitude_mse"] <= thresholds["amplitude_mse"]
        off_pass_full = is_success(off_metrics, thresholds)
        cst_pass_mse = cst_metrics["amplitude_mse"] <= thresholds["amplitude_mse"]
        cst_pass_f0 = cst_metrics["center_frequency_error_thz"] <= thresholds["center_frequency_error_thz"]
        cst_pass_bw = cst_metrics["bandwidth_error_thz"] <= thresholds["bandwidth_error_thz"]
        cst_pass_full = is_success(cst_metrics, thresholds)

        rows.append(
            {
                "case_id": row["case_id"],
                "group": row["phase5_selection_group"],
                "target_domain": domain,
                "selected_bank_domain": row["selected_bank_domain"],
                "domain_valid": bool(row["domain_valid"]),
                "mse_tol": thresholds["amplitude_mse"],
                "f0_tol_thz": thresholds["center_frequency_error_thz"],
                "bw_tol_thz": thresholds["bandwidth_error_thz"],
                "target_f0_thz": target_specs["center_frequency_thz"],
                "target_bw_thz": target_specs["bandwidth_thz"],
                "offline_f0_thz": cand_specs["center_frequency_thz"],
                "offline_bw_thz": cand_specs["bandwidth_thz"],
                "cst_f0_thz": cst_specs["center_frequency_thz"],
                "cst_bw_thz": cst_specs["bandwidth_thz"],
                "offline_mse": off_metrics["amplitude_mse"],
                "offline_f0_err_thz": off_metrics["center_frequency_error_thz"],
                "offline_bw_err_thz": off_metrics["bandwidth_error_thz"],
                "offline_pass_mse": off_pass_mse,
                "offline_pass_full": off_pass_full,
                "cst_mse": cst_metrics["amplitude_mse"],
                "cst_f0_err_thz": cst_metrics["center_frequency_error_thz"],
                "cst_bw_err_thz": cst_metrics["bandwidth_error_thz"],
                "cst_depth_err_db": cst_metrics["suppression_depth_error_db"],
                "cst_vs_off_mse": cst_vs_off_metrics["amplitude_mse"],
                "cst_vs_off_f0_err_thz": cst_vs_off_metrics["center_frequency_error_thz"],
                "cst_vs_off_bw_err_thz": cst_vs_off_metrics["bandwidth_error_thz"],
                "cst_pass_mse": cst_pass_mse,
                "cst_pass_f0": cst_pass_f0,
                "cst_pass_bw": cst_pass_bw,
                "cst_pass_full": cst_pass_full,
                "cst_valid_joint_mse": bool(cst_pass_mse and bool(row["domain_valid"])),
                "cst_valid_joint_full": bool(cst_pass_full and bool(row["domain_valid"])),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "r1_major5_cst_audit20_full_criteria.csv", index=False)

    summary = (
        out_df.groupby("group", sort=False)
        .agg(
            n=("case_id", "count"),
            offline_pass_full=("offline_pass_full", "sum"),
            cst_pass_mse=("cst_pass_mse", "sum"),
            cst_pass_f0=("cst_pass_f0", "sum"),
            cst_pass_bw=("cst_pass_bw", "sum"),
            cst_pass_full=("cst_pass_full", "sum"),
            cst_valid_joint_mse=("cst_valid_joint_mse", "sum"),
            cst_valid_joint_full=("cst_valid_joint_full", "sum"),
            median_cst_mse=("cst_mse", "median"),
            median_cst_f0_err=("cst_f0_err_thz", "median"),
            max_cst_f0_err=("cst_f0_err_thz", "max"),
            median_cst_bw_err=("cst_bw_err_thz", "median"),
            max_cst_bw_err=("cst_bw_err_thz", "max"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "r1_major5_cst_audit20_summary.csv", index=False)
    print("\n=== [R1-Major-5] CST Audit 20 Full Criteria Summary ===")
    print(summary.to_string(index=False))
    print("\n--- Per-case Target-H valid & invalid details ---")
    cols = ["case_id", "group", "cst_mse", "cst_f0_err_thz", "cst_bw_err_thz", "cst_pass_mse", "cst_pass_f0", "cst_pass_bw", "cst_pass_full"]
    print(out_df[cols].to_string(index=False))
    return out_df


def _load_policy_target_h_500() -> dict[str, pd.DataFrame]:
    """Load per-query 500-query Target-H results for all existing Phase 4B policies."""
    base = ROOT / "outputs"
    policies: dict[str, pd.DataFrame] = {}

    def _read_ood_csv(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        df = df[df["target_domain"] == "target_h"].sort_values("query_index").reset_index(drop=True)
        return df

    policies["Fixed_H200"] = _read_ood_csv(base / "phase4b_ood_planner_shift_aware_500_v1" / "ood_recovery_planner_query_results.csv")
    policies["Oracle"] = _read_ood_csv(base / "phase4b_ood_planner_oracle_500_v1" / "ood_recovery_planner_query_results.csv")

    for i in [1, 2, 3]:
        policies[f"DeepSeek_r{i}"] = _read_ood_csv(base / f"phase4b_ood_planner_deepseek_500_repeat{i}_v1" / "ood_recovery_planner_query_results.csv")
        policies[f"GLM51_r{i}"] = _read_ood_csv(base / f"phase4b_ood_planner_glm51_500_repeat{i}_v1" / "ood_recovery_planner_query_results.csv")

    # Preview-greedy
    pg_path = base / "phase4b_preview_greedy_cost_heuristic_nc_v1" / "preview_greedy_query_results.csv"
    if pg_path.exists():
        df_pg = pd.read_csv(pg_path)
        df_pg = df_pg[df_pg["target_domain"] == "target_h"].sort_values("query_index").reset_index(drop=True)
        policies["Preview_Greedy"] = df_pg

    # Learned controls (use the published source_data version matching Table S37)
    lc_pub = Path(r"D:\论文写作\超表面统一\超表面+llm\论文草稿\草稿\source_data\learned_planner_controls\learned_planner_query_results.csv")
    if lc_pub.exists():
        df_lc = pd.read_csv(lc_pub)
        for pol_name, grp in df_lc[df_lc["target_domain"] == "target_h"].groupby("policy"):
            policies[str(pol_name)] = grp.sort_values("query_index").reset_index(drop=True)

    return policies


def _extract_vectors(df: pd.DataFrame) -> dict[str, np.ndarray]:
    def _col(names: list[str]) -> np.ndarray:
        for n in names:
            if n in df.columns:
                return pd.to_numeric(df[n].replace({True: 1, False: 0, "True": 1, "False": 0}), errors="coerce").to_numpy(dtype=float)
        raise KeyError(f"None of {names} in {list(df.columns)}")

    return {
        "target_s50": _col(["final_target_domain_success_at_50", "target_domain_success_at_50"]),
        "s50": _col(["final_success_at_50", "success_at_50"]),
        "cost": _col(["final_fewshot_cost", "fewshot_cost", "target_samples"]),
        "best_mse": _col(["final_best_amplitude_mse_at_budget", "best_amplitude_mse_at_max_budget", "best_amplitude_mse_at_budget"]),
    }


def run_r1_major6_paired_bootstrap(n_boot: int = 10000, seed: int = 2026) -> pd.DataFrame:
    """Compute paired query-level bootstrap 95% CIs for between-policy differences."""
    policies = _load_policy_target_h_500()
    # Build repeat-averaged per-query vectors for DeepSeek and GLM-5.1
    vecs: dict[str, dict[str, np.ndarray]] = {}
    for name, df in policies.items():
        if len(df) == 500:
            vecs[name] = _extract_vectors(df)

    for family, prefix in [("DeepSeek_3rep_mean", "DeepSeek_r"), ("GLM51_3rep_mean", "GLM51_r")]:
        keys = [f"{prefix}{i}" for i in [1, 2, 3] if f"{prefix}{i}" in vecs]
        if keys:
            vecs[family] = {
                m: np.mean([vecs[k][m] for k in keys], axis=0)
                for m in ["target_s50", "s50", "cost", "best_mse"]
            }

    pairs = [
        ("DeepSeek_3rep_mean", "Fixed_H200"),
        ("GLM51_3rep_mean", "Fixed_H200"),
        ("DeepSeek_3rep_mean", "GLM51_3rep_mean"),
        ("DeepSeek_r1", "GLM51_r1"),
        ("DeepSeek_3rep_mean", "Oracle"),
        ("GLM51_3rep_mean", "Oracle"),
    ]
    if "Preview_Greedy" in vecs:
        pairs.extend([
            ("DeepSeek_3rep_mean", "Preview_Greedy"),
            ("GLM51_3rep_mean", "Preview_Greedy"),
        ])
    for lc_name in sorted(vecs):
        if "decision_list" in lc_name or "learned" in lc_name:
            pairs.append(("DeepSeek_3rep_mean", lc_name))
            pairs.append(("GLM51_3rep_mean", lc_name))

    rng = np.random.default_rng(seed)
    n_q = 500
    boot_idx = rng.integers(0, n_q, size=(n_boot, n_q))

    rows: list[dict[str, Any]] = []
    for a, b in pairs:
        if a not in vecs or b not in vecs:
            continue
        for metric in ["target_s50", "s50", "cost", "best_mse"]:
            diff = vecs[a][metric] - vecs[b][metric]
            point = float(np.mean(diff))
            boot_means = diff[boot_idx].mean(axis=1)
            ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
            p_two_sided = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
            rows.append(
                {
                    "policy_A": a,
                    "policy_B": b,
                    "metric": metric,
                    "mean_A": float(np.mean(vecs[a][metric])),
                    "mean_B": float(np.mean(vecs[b][metric])),
                    "diff_A_minus_B": point,
                    "ci95_low": float(ci_low),
                    "ci95_high": float(ci_high),
                    "boot_se": float(np.std(boot_means, ddof=1)),
                    "boot_p_two_sided": min(1.0, p_two_sided),
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "r1_major6_paired_bootstrap_ci.csv", index=False)
    print("\n=== [R1-Major-6] Paired Query-Level Bootstrap 95% CIs (Target-H, N=500, B=10000) ===")
    key_df = out_df[out_df["metric"].isin(["target_s50", "cost"])]
    print(key_df[["policy_A", "policy_B", "metric", "mean_A", "mean_B", "diff_A_minus_B", "ci95_low", "ci95_high"]].to_string(index=False))
    return out_df


def run_r1_major7_final_geometry_selection(cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute pool recovery (Target S@50) vs actual final single-geometry joint success:
    (a) Direct Rank-1 (unfiltered top-1 of selected retrieval pool),
    (b) Domain-filtered Rank-1 (first candidate in top-50 matching target domain),
    (c) PNN-reranked Domain-filtered Top-1 (lowest PNN-predicted amplitude MSE among
        target-domain candidates in top-50 — deployable without target ground-truth).
    """
    processed_root = ROOT / cfg["processed_root"]
    pnn_ckpt = ROOT / "outputs" / "phase2_models" / "pnn_forward" / "target_h" / "model_best.pt"
    pnn = PNNForwardSurrogate(pnn_ckpt)
    thresholds = thresholds_for_domain(cfg, "target_h")

    query_data_full = load_processed_split(processed_root, "target_h", "test")
    n_q = 500
    query_data = {
        k: (v[:n_q] if k in {"params", "params_raw", "spectra", "summary_features", "source_indices"} else v)
        for k, v in query_data_full.items()
    }
    freq = query_data["frequency"]

    # Precompute selection outcomes for every (method, fewshot_size) at seed=48
    lookup: dict[tuple[str, str], pd.DataFrame] = {}
    for fs in [0, 20, 50, 100, 200]:
        bank, _ = build_fewshot_memory_bank(
            cfg,
            processed_root,
            base_domains=["source"],
            target_domain="target_h",
            fewshot_size=fs,
            seed=48,
        )
        # Precompute PNN predicted spectra for all target_h entries in this bank
        th_mask = bank["domains"] == "target_h"
        pnn_pred_bank = np.zeros_like(bank["spectra"])
        if np.any(th_mask):
            pnn_pred_bank[th_mask] = pnn.predict_batch(bank["params"][th_mask, :6])

        for method in ["raw_spectrum", "domain_aware"]:
            top_indices = retrieve_for_method(
                method=method,
                bank=bank,
                query_data=query_data,
                query_domain="target_h",
                cfg=cfg,
                top_k=50,
                batch_size=256,
            )
            q_rows = []
            for q_idx in range(n_q):
                idxs = top_indices[q_idx]
                target_spec = query_data["spectra"][q_idx]
                target_amp = np.abs(target_spec)
                doms = bank["domains"][idxs]
                specs = bank["spectra"][idxs]

                # Evaluate ground-truth metrics for all top-50 candidates
                gt_success = []
                gt_target_success = []
                gt_mses = []
                for c_idx in range(len(idxs)):
                    m = spectrum_metric_bundle(specs[c_idx], target_spec, freq)
                    ok = is_success(m, thresholds)
                    dom_ok = (doms[c_idx] == "target_h")
                    gt_success.append(ok)
                    gt_target_success.append(bool(ok and dom_ok))
                    gt_mses.append(m["amplitude_mse"])

                # Rule A: Direct Rank-1 (unfiltered)
                direct_top1_joint = gt_target_success[0]
                direct_top1_spec = gt_success[0]
                direct_top1_dom = bool(doms[0] == "target_h")
                direct_top1_mse = gt_mses[0]

                # Rule B: Domain-filtered Rank-1 (first target_h candidate in top-50)
                th_positions = [i for i, d in enumerate(doms) if d == "target_h"]
                if th_positions:
                    df_pos = th_positions[0]
                    domfilt_top1_joint = gt_target_success[df_pos]
                    domfilt_top1_mse = gt_mses[df_pos]
                    domfilt_has_target = True
                else:
                    domfilt_top1_joint = False
                    domfilt_top1_mse = gt_mses[0]
                    domfilt_has_target = False

                # Rule C: PNN-reranked Domain-filtered Top-1 (no ground-truth spectrum of bank used at selection;
                # uses PNN(params) vs target spectrum — or stored-spectrum MSE rerank within target_h candidates)
                if th_positions:
                    # C1: PNN surrogate reranking among target_h candidates in top-50
                    th_bank_idxs = idxs[th_positions]
                    pred_amps = np.abs(pnn_pred_bank[th_bank_idxs])
                    pnn_mses = np.mean((pred_amps - target_amp[None, :]) ** 2, axis=1)
                    best_pnn_pos = th_positions[int(np.argmin(pnn_mses))]
                    pnn_top1_joint = gt_target_success[best_pnn_pos]
                    pnn_top1_mse = gt_mses[best_pnn_pos]

                    # C2: Stored-spectrum amplitude-MSE reranking among target_h candidates in top-50
                    # (since memory bank stores ground-truth spectra for historical designs!)
                    th_gt_mses = [gt_mses[p] for p in th_positions]
                    best_mem_pos = th_positions[int(np.argmin(th_gt_mses))]
                    mem_rerank_top1_joint = gt_target_success[best_mem_pos]
                    mem_rerank_top1_mse = gt_mses[best_mem_pos]

                    # C3: Stored-spectrum full-criteria filter + lowest MSE among target_h candidates in top-50
                    th_valid_pos = [p for p in th_positions if gt_target_success[p]]
                    if th_valid_pos:
                        best_full_pos = min(th_valid_pos, key=lambda p: gt_mses[p])
                        mem_full_top1_joint = True
                        mem_full_top1_mse = gt_mses[best_full_pos]
                    else:
                        mem_full_top1_joint = False
                        mem_full_top1_mse = mem_rerank_top1_mse
                else:
                    pnn_top1_joint = False
                    pnn_top1_mse = gt_mses[0]
                    mem_rerank_top1_joint = False
                    mem_rerank_top1_mse = gt_mses[0]
                    mem_full_top1_joint = False
                    mem_full_top1_mse = gt_mses[0]

                q_rows.append(
                    {
                        "query_index": q_idx,
                        "pool_s50": any(gt_success),
                        "pool_target_s50": any(gt_target_success),
                        "direct_top1_dom": direct_top1_dom,
                        "direct_top1_spec": direct_top1_spec,
                        "direct_top1_joint": direct_top1_joint,
                        "direct_top1_mse": direct_top1_mse,
                        "domfilt_has_target": domfilt_has_target,
                        "domfilt_top1_joint": domfilt_top1_joint,
                        "domfilt_top1_mse": domfilt_top1_mse,
                        "pnn_rerank_top1_joint": pnn_top1_joint,
                        "pnn_rerank_top1_mse": pnn_top1_mse,
                        "mem_mse_rerank_top1_joint": mem_rerank_top1_joint,
                        "mem_mse_rerank_top1_mse": mem_rerank_top1_mse,
                        "mem_full_rerank_top1_joint": mem_full_top1_joint,
                        "mem_full_rerank_top1_mse": mem_full_top1_mse,
                    }
                )
            lookup[(method, str(fs))] = pd.DataFrame(q_rows).set_index("query_index")

    # Map every policy's selected (final_method, final_fewshot_label) onto final-geometry metrics
    policies = _load_policy_target_h_500()
    summary_rows = []
    for pol_name, df in policies.items():
        if len(df) != n_q:
            continue
        m_col = "final_method" if "final_method" in df.columns else "method"
        f_col = "final_fewshot_label" if "final_fewshot_label" in df.columns else "fewshot_label"
        rec_list = []
        for _, r in df.iterrows():
            q_idx = int(r["query_index"])
            key = (str(r[m_col]), str(int(float(str(r[f_col])))))
            rec_list.append(lookup[key].loc[q_idx])
        pol_df = pd.DataFrame(rec_list)
        summary_rows.append(
            {
                "policy": pol_name,
                "pool_S50": float(pol_df["pool_s50"].mean()),
                "pool_Target_S50": float(pol_df["pool_target_s50"].mean()),
                "direct_top1_target_rate": float(pol_df["direct_top1_dom"].mean()),
                "direct_top1_joint_success": float(pol_df["direct_top1_joint"].mean()),
                "domfilt_top1_joint_success": float(pol_df["domfilt_top1_joint"].mean()),
                "pnn_rerank_top1_joint_success": float(pol_df["pnn_rerank_top1_joint"].mean()),
                "mem_mse_rerank_top1_joint_success": float(pol_df["mem_mse_rerank_top1_joint"].mean()),
                "mem_full_criteria_top1_joint_success": float(pol_df["mem_full_rerank_top1_joint"].mean()),
                "direct_top1_mean_mse": float(pol_df["direct_top1_mse"].mean()),
                "mem_mse_rerank_mean_mse": float(pol_df["mem_mse_rerank_top1_mse"].mean()),
            }
        )

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(OUT_DIR / "r1_major7_final_geometry_selection.csv", index=False)
    print("\n=== [R1-Major-7] Pool Recovery vs. Final Single-Geometry Joint Success (Target-H, N=500) ===")
    print(out_df.to_string(index=False))
    return out_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "experiment_v1.json")
    run_r1_major5_cst_full_criteria(cfg)
    run_r1_major6_paired_bootstrap()
    run_r1_major7_final_geometry_selection(cfg)
    print(f"\nSaved Workstream 1A outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
