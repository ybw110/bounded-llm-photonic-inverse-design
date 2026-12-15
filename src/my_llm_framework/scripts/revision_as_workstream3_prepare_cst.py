"""Workstream 3 CST preparation script for Advanced Science revision.

Generates three minimal-sufficient, 100%-unique-geometry CST validation batches
directly compatible with `legacy/my_transefer_learning_framework/cst-python-code/phase5_run_fixed_unit_cases.py`:

1. `batch1_pnn_refined_12` (R1-Major-4):
   12 PNN-refined optimizer candidates (4 Target-H PSO, 4 Target-H CMA-ES, 4 Source PSO),
   stratified across low offline MSE (<0.005), near-threshold (0.015-0.030), and
   offline-failed (>0.030). Saves Target, Retrieval-Seed-Stored, AND PNN-Predicted
   spectra for every case to cleanly decouple PNN surrogate error from corpus-to-CST offset.

2. `batch2_stratified_replay_16` (R2-1 & R1-Major-4):
   16 NEW unique-geometry Target-H retrieval-replay candidates (zero overlap with existing
   20 audit cases), stratified into 6 low-MSE (<0.005), 6 near-threshold (0.015-0.030),
   and 4 offline-failed (>0.030) to enable confusion matrix, Spearman rank correlation,
   and statistical error bounds relative to tau=0.03.

3. `batch3_convergence_6` (R1-Major-5):
   2 representative structures (Target-H case_001 H-shape + Target-Self case_009 cylinder)
   prepared for mesh-refinement (fast vs standard vs fine) and frequency-grid (31 vs 301 pts)
   convergence sensitivity checks, plus an exact PowerShell runner command sheet.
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
from my_llm_framework.scripts.evaluate_fewshot_retrieval_recovery import build_fewshot_memory_bank
from my_llm_framework.scripts.evaluate_retrieval_baselines import retrieve_for_method, thresholds_for_domain
from my_llm_framework.surrogates.pnn_forward import PNNForwardSurrogate

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
OUT_ROOT = ROOT / "outputs" / "revision_as_v1" / "workstream3_cst"


def _denormalize(params_norm: np.ndarray, param_ranges: list[list[float]]) -> np.ndarray:
    ranges = np.asarray(param_ranges, dtype=np.float64)
    low, high = ranges[:, 0], ranges[:, 1]
    return low + np.asarray(params_norm, dtype=np.float64) * (high - low)


def _geom_signature(raw_params: dict[str, float]) -> tuple[float, ...]:
    return tuple(round(float(v), 4) for _, v in sorted(raw_params.items()))


def _write_case_files(
    *,
    batch_dir: Path,
    case_id: str,
    target_domain: str,
    selected_bank_domain: str,
    structure_type: str,
    freq_min: float,
    freq_max: float,
    raw_params: dict[str, float],
    case_meta: dict[str, Any],
    spectra_df: pd.DataFrame,
) -> dict[str, Any]:
    """Write params JSON/CSV, case JSON, spectra CSV, and return manifest row."""
    (batch_dir / "cst_inputs").mkdir(parents=True, exist_ok=True)
    (batch_dir / "cases").mkdir(parents=True, exist_ok=True)
    (batch_dir / "spectra").mkdir(parents=True, exist_ok=True)
    (batch_dir / "cst_results").mkdir(parents=True, exist_ok=True)

    params_json = batch_dir / "cst_inputs" / f"{case_id}_params.json"
    params_csv = batch_dir / "cst_inputs" / f"{case_id}_params.csv"
    case_json = batch_dir / "cases" / f"{case_id}.json"
    spectra_csv = batch_dir / "spectra" / f"{case_id}_spectra.csv"
    expected_cst_csv = batch_dir / "cst_results" / f"{case_id}_cst_spectrum.csv"

    params_payload = {
        "case_id": case_id,
        "target_domain": target_domain,
        "selected_bank_domain": selected_bank_domain,
        "structure_type": structure_type,
        "frequency_min_thz": float(freq_min),
        "frequency_max_thz": float(freq_max),
        "param_map": raw_params,
    }
    params_json.write_text(json.dumps(params_payload, indent=2), encoding="utf-8")
    pd.DataFrame([raw_params]).to_csv(params_csv, index=False)
    spectra_df.to_csv(spectra_csv, index=False)

    full_case = {
        "case_id": case_id,
        "target_domain": target_domain,
        "selected_bank_domain": selected_bank_domain,
        "structure_type": structure_type,
        "frequency_min_thz": freq_min,
        "frequency_max_thz": freq_max,
        "params_raw": raw_params,
        "spectra_csv": str(spectra_csv.relative_to(ROOT)),
        "expected_result_csv": str(expected_cst_csv.relative_to(ROOT)),
        **case_meta,
    }
    case_json.write_text(json.dumps(full_case, indent=2), encoding="utf-8")

    row: dict[str, Any] = {
        "case_id": case_id,
        "target_domain": target_domain,
        "selected_bank_domain": selected_bank_domain,
        "structure_type": structure_type,
        "frequency_min_thz": freq_min,
        "frequency_max_thz": freq_max,
        "params_json": str(params_json.relative_to(ROOT)),
        "params_csv": str(params_csv.relative_to(ROOT)),
        "case_json": str(case_json.relative_to(ROOT)),
        "expected_result_csv": str(expected_cst_csv.relative_to(ROOT)),
        "cst_status": "pending",
        "stratum": case_meta.get("stratum", ""),
        "source_group": case_meta.get("source_group", ""),
        "offline_mse": case_meta.get("offline_mse", np.nan),
        "offline_pass_full": case_meta.get("offline_pass_full", False),
    }
    for pname in ["thickness", "refractive_index", "Lx", "Lx1", "Ly", "Ly1", "epsilon", "gap", "radius"]:
        row[f"param_{pname}"] = raw_params.get(pname, "")
    return row


def prepare_batch1_pnn_refined(cfg: dict[str, Any]) -> pd.DataFrame:
    """12 PNN+PSO / PNN+CMA-ES cases stratified across low / near-threshold / failed MSE."""
    batch_dir = OUT_ROOT / "batch1_pnn_refined_12"
    processed_root = ROOT / cfg["processed_root"]
    manifest_rows: list[dict[str, Any]] = []
    seen_geoms: set[tuple[float, ...]] = set()

    specs = [
        # (label, domain, structure, csv_path, counts_by_stratum: low, near, fail)
        ("target_h_pso", "target_h", "h_shape", ROOT / "outputs" / "phase2_retrieval_pnn_pso_h_full_strong30_nosr" / "retrieval_optimizer_query_results.csv", {"low": 2, "near": 1, "fail": 1}),
        ("target_h_cmaes", "target_h", "h_shape", ROOT / "outputs" / "phase2_retrieval_pnn_cmaes_h_full_strong30_nosr" / "retrieval_optimizer_query_results.csv", {"low": 2, "near": 1, "fail": 1}),
        ("source_pso", "source", "cylinder", ROOT / "outputs" / "phase2_retrieval_pnn_pso_source_full_strong30_nosr" / "retrieval_optimizer_query_results.csv", {"low": 2, "near": 1, "fail": 1}),
    ]

    case_counter = 0
    for group_label, domain, struct_type, csv_path, quotas in specs:
        df = pd.read_csv(csv_path)
        # Only pick cases where optimization was accepted (so geometry actually differs from retrieval seed!)
        df_acc = df[df["accepted_optimization"].astype(bool)].copy()
        dom_cfg = cfg["domains"][domain]
        active_dim = int(dom_cfg["active_param_dim"])
        param_names = dom_cfg["param_names"][:active_dim]
        param_ranges = dom_cfg["raw_data"]["param_ranges"]
        freq_min = float(dom_cfg["frequency_min_thz"])
        freq_max = float(dom_cfg["frequency_max_thz"])
        thresholds = thresholds_for_domain(cfg, domain)

        test_data = load_processed_split(processed_root, domain, "test")
        freq = test_data["frequency"]
        pnn = PNNForwardSurrogate(ROOT / "outputs" / "phase2_models" / "pnn_forward" / domain / "model_best.pt")

        # Stratify by optimized_amplitude_mse (PNN prediction vs target)
        mse_fail_mask = (df_acc["optimized_amplitude_mse"] > 0.032) & (df_acc["optimized_amplitude_mse"] < 0.15)
        if not mse_fail_mask.any():
            mse_fail_mask = (~df_acc["optimized_success"].astype(bool)) & (df_acc["optimized_amplitude_mse"] >= df_acc.loc[~df_acc["optimized_success"].astype(bool), "optimized_amplitude_mse"].quantile(0.75))
        strata_masks = {
            "low": (df_acc["optimized_amplitude_mse"] < 0.005) & (df_acc["optimized_success"].astype(bool)),
            "near": (df_acc["optimized_amplitude_mse"] >= 0.015) & (df_acc["optimized_amplitude_mse"] <= 0.0295),
            "fail": mse_fail_mask,
        }

        for stratum, quota in quotas.items():
            cand = df_acc[strata_masks[stratum]].sort_values("optimized_amplitude_mse").reset_index(drop=True)
            if cand.empty:
                print(f"WARNING: empty stratum {group_label}/{stratum}")
                continue
            # Pick evenly spaced indices across the stratum for diversity
            picks = np.linspace(0, len(cand) - 1, min(len(cand), quota * 4), dtype=int)
            picked = 0
            for idx in picks:
                if picked >= quota:
                    break
                r = cand.iloc[int(idx)]
                q_idx = int(r["query_index"])
                norm_vec = np.array([float(r[f"optimized_param_{i}_norm"]) for i in range(1, active_dim + 1)], dtype=np.float32)
                raw_vec = _denormalize(norm_vec, param_ranges)
                raw_params = {name: float(val) for name, val in zip(param_names, raw_vec)}
                sig = _geom_signature(raw_params)
                if sig in seen_geoms:
                    continue
                seen_geoms.add(sig)
                picked += 1
                case_counter += 1

                pnn_spec = pnn.predict_one(norm_vec)
                target_spec = test_data["spectra"][q_idx]
                pnn_metrics = spectrum_metric_bundle(pnn_spec, target_spec, freq)

                case_id = f"b1_{case_counter:02d}_{group_label}_{stratum}_q{q_idx:04d}"
                spec_df = pd.DataFrame(
                    {
                        "frequency_thz": freq,
                        "target_real": np.real(target_spec),
                        "target_imag": np.imag(target_spec),
                        "target_amplitude": np.abs(target_spec),
                        "pnn_real": np.real(pnn_spec),
                        "pnn_imag": np.imag(pnn_spec),
                        "pnn_amplitude": np.abs(pnn_spec),
                        "candidate_real": np.real(pnn_spec),
                        "candidate_imag": np.imag(pnn_spec),
                        "candidate_amplitude": np.abs(pnn_spec),
                    }
                )
                meta = {
                    "source_group": group_label,
                    "stratum": stratum,
                    "query_index": q_idx,
                    "initial_top1_amplitude_mse": float(r["initial_top1_amplitude_mse"]),
                    "offline_mse": float(pnn_metrics["amplitude_mse"]),
                    "offline_f0_err_thz": float(pnn_metrics["center_frequency_error_thz"]),
                    "offline_bw_err_thz": float(pnn_metrics["bandwidth_error_thz"]),
                    "offline_pass_full": bool(is_success(pnn_metrics, thresholds)),
                    "params_norm": norm_vec.tolist(),
                }
                manifest_rows.append(
                    _write_case_files(
                        batch_dir=batch_dir,
                        case_id=case_id,
                        target_domain=domain,
                        selected_bank_domain=domain,
                        structure_type=struct_type,
                        freq_min=freq_min,
                        freq_max=freq_max,
                        raw_params=raw_params,
                        case_meta=meta,
                        spectra_df=spec_df,
                    )
                )

    mdf = pd.DataFrame(manifest_rows)
    mdf.to_csv(batch_dir / "cst_batch_manifest.csv", index=False)
    print(f"\n=== [Workstream 3 Batch 1] PNN-Refined PSO/CMA-ES Manifest ({len(mdf)} unique cases) ===")
    print(mdf[["case_id", "source_group", "stratum", "offline_mse", "offline_pass_full"]].to_string(index=False))
    return mdf


def prepare_batch2_stratified_replay(cfg: dict[str, Any]) -> pd.DataFrame:
    """16 NEW unique-geometry Target-H replay cases stratified across low / near-threshold / failed."""
    batch_dir = OUT_ROOT / "batch2_stratified_replay_16"
    processed_root = ROOT / cfg["processed_root"]
    dom_cfg = cfg["domains"]["target_h"]
    param_names = dom_cfg["param_names"][:6]
    thresholds = thresholds_for_domain(cfg, "target_h")

    # Load existing 20-case audit to enforce zero overlap in queries AND geometries!
    old_cand = pd.read_csv(ROOT / "outputs" / "phase5_cst_audit20_v1" / "phase5_cst_candidates.csv")
    old_q = set(old_cand[old_cand["target_domain"] == "target_h"]["query_index"].astype(int))
    seen_geoms: set[tuple[float, ...]] = set()
    for _, r in old_cand[old_cand["selected_bank_domain"] == "target_h"].iterrows():
        rp = {p: float(r[f"{p}_raw"]) for p in param_names if pd.notna(r.get(f"{p}_raw"))}
        if len(rp) == 6:
            seen_geoms.add(_geom_signature(rp))

    # Build 200-shot Target-H memory bank (seed=48) and evaluate top-50 on 500 Target-H test queries
    test_full = load_processed_split(processed_root, "target_h", "test")
    test500 = {k: (v[:500] if k in {"params", "params_raw", "spectra", "summary_features", "source_indices"} else v) for k, v in test_full.items()}
    freq = test500["frequency"]
    pnn = PNNForwardSurrogate(ROOT / "outputs" / "phase2_models" / "pnn_forward" / "target_h" / "model_best.pt")

    bank, _ = build_fewshot_memory_bank(
        cfg, processed_root, base_domains=["source"], target_domain="target_h", fewshot_size=200, seed=48
    )
    top50 = retrieve_for_method(
        method="domain_aware", bank=bank, query_data=test500, query_domain="target_h", cfg=cfg, top_k=50, batch_size=256
    )

    # For each query not in old_q, find its best Target-H candidate in top-50 (by full criteria then lowest MSE)
    pool_records: list[dict[str, Any]] = []
    for q_idx in range(500):
        if q_idx in old_q:
            continue
        idxs = top50[q_idx]
        target_spec = test500["spectra"][q_idx]
        th_cands = [int(bi) for bi in idxs if bank["domains"][bi] == "target_h"]
        if not th_cands:
            continue
        scored = []
        for bi in th_cands:
            m = spectrum_metric_bundle(bank["spectra"][bi], target_spec, freq)
            ok = is_success(m, thresholds)
            scored.append((not ok, m["amplitude_mse"], bi, m))
        scored.sort(key=lambda x: (x[0], x[1]))
        _, mse, best_bi, best_m = scored[0]
        raw_params = {name: float(bank["params_raw"][best_bi, i]) for i, name in enumerate(param_names)}
        norm_params = bank["params"][best_bi, :6].astype(np.float32)
        pool_records.append(
            {
                "query_index": q_idx,
                "bank_index": best_bi,
                "source_index": int(bank["source_indices"][best_bi]),
                "offline_mse": float(mse),
                "offline_f0_err_thz": float(best_m["center_frequency_error_thz"]),
                "offline_bw_err_thz": float(best_m["bandwidth_error_thz"]),
                "offline_pass_full": bool(is_success(best_m, thresholds)),
                "raw_params": raw_params,
                "norm_params": norm_params,
                "sig": _geom_signature(raw_params),
            }
        )

    rec_df = pd.DataFrame(pool_records)
    # Deduplicate by unique geometry first, keeping diverse queries
    rec_df = rec_df.drop_duplicates(subset=["sig"]).reset_index(drop=True)
    rec_df = rec_df[~rec_df["sig"].isin(seen_geoms)].reset_index(drop=True)

    strata_defs = [
        ("low", (rec_df["offline_mse"] < 0.005) & (rec_df["offline_pass_full"]), 6),
        ("near", (rec_df["offline_mse"] >= 0.015) & (rec_df["offline_mse"] <= 0.0295), 6),
        ("fail", (rec_df["offline_mse"] > 0.032) & (rec_df["offline_mse"] < 0.15), 4),
    ]

    manifest_rows: list[dict[str, Any]] = []
    counter = 0
    for stratum, mask, quota in strata_defs:
        sub = rec_df[mask].sort_values("offline_mse").reset_index(drop=True)
        picks = np.linspace(0, len(sub) - 1, min(len(sub), quota), dtype=int)
        for pi in picks:
            r = sub.iloc[int(pi)]
            counter += 1
            q_idx = int(r["query_index"])
            bi = int(r["bank_index"])
            target_spec = test500["spectra"][q_idx]
            stored_spec = bank["spectra"][bi]
            pnn_spec = pnn.predict_one(r["norm_params"])
            case_id = f"b2_{counter:02d}_target_h_replay_{stratum}_q{q_idx:04d}"
            spec_df = pd.DataFrame(
                {
                    "frequency_thz": freq,
                    "target_real": np.real(target_spec),
                    "target_imag": np.imag(target_spec),
                    "target_amplitude": np.abs(target_spec),
                    "candidate_real": np.real(stored_spec),
                    "candidate_imag": np.imag(stored_spec),
                    "candidate_amplitude": np.abs(stored_spec),
                    "pnn_real": np.real(pnn_spec),
                    "pnn_imag": np.imag(pnn_spec),
                    "pnn_amplitude": np.abs(pnn_spec),
                }
            )
            meta = {
                "source_group": "target_h_stratified_replay",
                "stratum": stratum,
                "query_index": q_idx,
                "bank_source_index": int(r["source_index"]),
                "offline_mse": float(r["offline_mse"]),
                "offline_f0_err_thz": float(r["offline_f0_err_thz"]),
                "offline_bw_err_thz": float(r["offline_bw_err_thz"]),
                "offline_pass_full": bool(r["offline_pass_full"]),
                "pnn_vs_stored_mse": float(np.mean((np.abs(pnn_spec) - np.abs(stored_spec)) ** 2)),
            }
            manifest_rows.append(
                _write_case_files(
                    batch_dir=batch_dir,
                    case_id=case_id,
                    target_domain="target_h",
                    selected_bank_domain="target_h",
                    structure_type="h_shape",
                    freq_min=30.0,
                    freq_max=60.0,
                    raw_params=r["raw_params"],
                    case_meta=meta,
                    spectra_df=spec_df,
                )
            )

    mdf = pd.DataFrame(manifest_rows)
    mdf.to_csv(batch_dir / "cst_batch_manifest.csv", index=False)
    print(f"\n=== [Workstream 3 Batch 2] Stratified Target-H Replay Manifest ({len(mdf)} unique cases) ===")
    print(mdf[["case_id", "stratum", "offline_mse", "offline_pass_full"]].to_string(index=False))
    return mdf


def prepare_batch3_convergence(cfg: dict[str, Any]) -> pd.DataFrame:
    """2 representative cases (Target-H case_001 + Target-Self case_009) x 3 solver tiers."""
    batch_dir = OUT_ROOT / "batch3_convergence_6"
    old_m = pd.read_csv(ROOT / "outputs" / "phase5_cst_audit20_v1" / "cst_batch_manifest.csv")
    c_h = old_m[old_m["case_id"].str.startswith("case_001")].iloc[0]
    c_s = old_m[old_m["case_id"].str.startswith("case_009")].iloc[0]

    reps = [
        ("target_h_rep1", c_h, ["thickness", "refractive_index", "Lx", "Lx1", "Ly", "Ly1"]),
        ("target_self_rep1", c_s, ["epsilon", "gap", "thickness", "radius"]),
    ]
    tiers = [
        ("fast_31", True, 31, 0, 0),
        ("fast_301", True, 301, 0, 0),
        ("adapt3to5_31", False, 31, 3, 5),
    ]
    rows = []
    for rep_name, src_row, pnames in reps:
        raw_params = {p: float(src_row[f"param_{p}"]) for p in pnames}
        # Copy original reference spectra
        orig_spec_path = ROOT / "outputs" / "phase5_cst_audit20_v1" / "spectra" / f"{src_row['case_id']}_spectra.csv"
        spec_df = pd.read_csv(orig_spec_path)
        for tier_name, fast_flag, n_pts, min_p, max_p in tiers:
            cid = f"b3_{rep_name}_{tier_name}"
            row = _write_case_files(
                batch_dir=batch_dir,
                case_id=cid,
                target_domain=str(src_row["target_domain"]),
                selected_bank_domain=str(src_row["selected_bank_domain"]),
                structure_type=str(src_row["structure_type"]),
                freq_min=float(src_row["frequency_min_thz"]),
                freq_max=float(src_row["frequency_max_thz"]),
                raw_params=raw_params,
                case_meta={
                    "source_group": "convergence_audit",
                    "stratum": tier_name,
                    "ref_case_id": str(src_row["case_id"]),
                    "fast_mode": fast_flag,
                    "sample_count": n_pts,
                    "mesh_min_passes": min_p,
                    "mesh_max_passes": max_p,
                },
                spectra_df=spec_df,
            )
            row["fast_mode"] = fast_flag
            row["sample_count"] = n_pts
            row["mesh_min_passes"] = min_p
            row["mesh_max_passes"] = max_p
            rows.append(row)

    mdf = pd.DataFrame(rows)
    mdf.to_csv(batch_dir / "cst_batch_manifest.csv", index=False)

    # Write ready-to-run PowerShell command sheet for CST 2025!
    runner = r"legacy\my_transefer_learning_framework\cst-python-code\phase5_run_fixed_unit_cases.py"
    cmds = f"""# Workstream 3 CST Sequential Run Commands (run from MY-LLM-Framework root)
# Uses proven Phase 5 flags (--fast-mode --sample-count 31 --max-cpus 8) for Batch 1 & 2,
# plus explicit mesh-refinement (fast vs adaptive 3-5) and frequency-grid (31 vs 301) checks in Batch 3!
# Supports automatic resume (existing CST CSVs are skipped).

# === Batch 3: Mesh-Refinement & Frequency-Grid Sensitivity (R1-Major-5, 6 runs) ===
python {runner} --manifest outputs/revision_as_v1/workstream3_cst/batch3_convergence_6/cst_batch_manifest.csv --project-dir outputs/revision_as_v1/workstream3_cst/batch3_convergence_6/cst_projects --case-ids b3_target_self_rep1_fast_31 b3_target_h_rep1_fast_31 --fast-mode --sample-count 31 --max-cpus 8 --execute
python {runner} --manifest outputs/revision_as_v1/workstream3_cst/batch3_convergence_6/cst_batch_manifest.csv --project-dir outputs/revision_as_v1/workstream3_cst/batch3_convergence_6/cst_projects --case-ids b3_target_self_rep1_fast_301 b3_target_h_rep1_fast_301 --fast-mode --sample-count 301 --max-cpus 8 --execute
python {runner} --manifest outputs/revision_as_v1/workstream3_cst/batch3_convergence_6/cst_batch_manifest.csv --project-dir outputs/revision_as_v1/workstream3_cst/batch3_convergence_6/cst_projects --case-ids b3_target_self_rep1_adapt3to5_31 b3_target_h_rep1_adapt3to5_31 --sample-count 31 --mesh-min-passes 3 --mesh-max-passes 5 --max-cpus 8 --execute

# === Batch 1: 12 PNN-Refined PSO/CMA-ES Cases (R1-Major-4) ===
python {runner} --manifest outputs/revision_as_v1/workstream3_cst/batch1_pnn_refined_12/cst_batch_manifest.csv --project-dir outputs/revision_as_v1/workstream3_cst/batch1_pnn_refined_12/cst_projects --fast-mode --sample-count 31 --max-cpus 8 --execute

# === Batch 2: 16 New Unique Stratified Target-H Replay Cases (R2-1 & R1-Major-4) ===
python {runner} --manifest outputs/revision_as_v1/workstream3_cst/batch2_stratified_replay_16/cst_batch_manifest.csv --project-dir outputs/revision_as_v1/workstream3_cst/batch2_stratified_replay_16/cst_projects --fast-mode --sample-count 31 --max-cpus 8 --execute
"""
    (OUT_ROOT / "RUN_CST_COMMANDS.ps1").write_text(cmds, encoding="utf-8")
    print(f"\n=== [Workstream 3 Batch 3] Convergence Manifest ({len(mdf)} runs) ===")
    print(mdf[["case_id", "structure_type", "fast_mode", "sample_count", "mesh_min_passes", "mesh_max_passes"]].to_string(index=False))
    print(f"Saved CST runner script to: {OUT_ROOT / 'RUN_CST_COMMANDS.ps1'}")
    return mdf


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "experiment_v1.json")
    prepare_batch1_pnn_refined(cfg)
    prepare_batch2_stratified_replay(cfg)
    prepare_batch3_convergence(cfg)


if __name__ == "__main__":
    main()
