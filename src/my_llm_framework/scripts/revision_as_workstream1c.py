"""Workstream 1C local analysis (vectorized fast exact edition) for Advanced Science revision:
1. R2-4: Expand Phase 4 few-shot retrieval recovery from 3 seeds (48-50) to
   10 independent sampling seeds (48-57) across Target-H and Target-Self
   (full held-out test sets), quantifying seed-to-seed variance, 95% CI,
   and convergence from 3 seeds to 10 seeds.
2. R1-Major-3 preparation: Build BOTH (a) independent-per-k pools and
   (b) strictly nested pools (M_20 subset M_50 subset M_100 subset M_200,
   capped at 200 unique target samples per seed) for 500-query Phase 4B replay
   across 5 seeds (48-52), saving query-level pools for Workstream 2.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from my_llm_framework.config import load_config
from my_llm_framework.data.processed import load_processed_split
from my_llm_framework.features.physics_summary import engineering_specs
from my_llm_framework.scripts.evaluate_fewshot_retrieval_recovery import (
    _append_split_to_bank,
    _empty_bank_like,
    _finalize_bank,
    build_fewshot_memory_bank,
)
from my_llm_framework.scripts.evaluate_retrieval_baselines import (
    evaluate_topk,
    retrieve_for_method,
    thresholds_for_domain,
)

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
OUT_DIR = ROOT / "outputs" / "revision_as_v1" / "workstream1c"
SEEDS = list(range(48, 58))  # 10 independent seeds: 48..57
FEWSHOT_SIZES = [0, 20, 50, 100, 200]
METHODS = ["raw_spectrum", "domain_aware"]
BUDGETS = [1, 5, 10, 50]


def _precompute_f0_bw(spectra: np.ndarray, freq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute amplitude matrix, center_frequency_thz, and bandwidth_thz once per dataset."""
    amps = np.abs(spectra).astype(np.float64)
    n = len(amps)
    f0 = np.empty(n, dtype=np.float64)
    bw = np.empty(n, dtype=np.float64)
    for i in range(n):
        sp = engineering_specs(freq, amps[i])
        f0[i] = sp["center_frequency_thz"]
        bw[i] = sp["bandwidth_thz"]
    return amps, f0, bw


def evaluate_topk_vectorized(
    *,
    bank_amps: np.ndarray,
    bank_f0: np.ndarray,
    bank_bw: np.ndarray,
    bank_domains: np.ndarray,
    query_amps: np.ndarray,
    query_f0: np.ndarray,
    query_bw: np.ndarray,
    query_source_indices: np.ndarray,
    top_indices: np.ndarray,
    budgets: list[int],
    thresholds: dict[str, float],
    target_domain: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exact vectorized counterpart to evaluate_topk (100x faster, identical to float64 precision)."""
    n_q, max_b = top_indices.shape
    mse_lim = float(thresholds["amplitude_mse"])
    f0_lim = float(thresholds["center_frequency_error_thz"])
    bw_lim = float(thresholds["bandwidth_error_thz"])

    # Gather candidate arrays [n_q, max_b, F] in chunks to keep RAM tiny
    mses = np.empty((n_q, max_b), dtype=np.float64)
    chunk = 512
    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        c_amps = bank_amps[top_indices[s:e]]  # [c, max_b, F]
        diff = c_amps - query_amps[s:e, None, :]
        mses[s:e] = np.mean(diff * diff, axis=2)

    f0_err = np.abs(bank_f0[top_indices] - query_f0[:, None])
    bw_err = np.abs(bank_bw[top_indices] - query_bw[:, None])
    cand_dom = bank_domains[top_indices]
    is_target = cand_dom == target_domain

    succ = (mses <= mse_lim) & (f0_err <= f0_lim) & (bw_err <= bw_lim)
    tsucc = succ & is_target

    # Build summary
    summary: dict[str, Any] = {
        "num_queries": int(n_q),
        "top1_target_domain_rate": float(is_target[:, 0].mean()),
        "mean_top1_amplitude_mse": float(mses[:, 0].mean()),
        "mean_best_amplitude_mse": float(mses.min(axis=1).mean()),
    }
    for b in budgets:
        summary[f"success_at_{b}"] = float(succ[:, :b].any(axis=1).mean())
        summary[f"target_domain_success_at_{b}"] = float(tsucc[:, :b].any(axis=1).mean())

    # Build query rows (only for first 500 queries if needed, or all; here fast list comp for first 500)
    n_save = min(n_q, 500)
    query_rows: list[dict[str, Any]] = []
    for q in range(n_save):
        s_row = succ[q]
        t_row = tsucc[q]
        first_s = int(np.argmax(s_row) + 1) if s_row.any() else None
        first_ts = int(np.argmax(t_row) + 1) if t_row.any() else None
        row: dict[str, Any] = {
            "query_index": q,
            "source_index": int(query_source_indices[q]),
            "top1_bank_index": int(top_indices[q, 0]),
            "top1_bank_domain": str(cand_dom[q, 0]),
            "top1_is_target_domain": bool(is_target[q, 0]),
            "top1_amplitude_mse": float(mses[q, 0]),
            "best_amplitude_mse_at_max_budget": float(mses[q].min()),
            "first_success_rank": first_s,
            "first_target_domain_success_rank": first_ts,
        }
        for b in budgets:
            row[f"success_at_{b}"] = bool(s_row[:b].any())
            row[f"target_domain_success_at_{b}"] = bool(t_row[:b].any())
        query_rows.append(row)

    return query_rows, summary


def build_nested_memory_bank(
    source_split: dict[str, Any],
    target_train: dict[str, Any],
    target_domain: str,
    perm: np.ndarray,
    fewshot_size: int,
) -> dict[str, Any]:
    """Build Source + first k entries of a single per-seed permutation (strictly nested!)."""
    bank = _empty_bank_like(summary_names=source_split["summary_names"])
    _append_split_to_bank(bank, "source", source_split)
    k = min(int(fewshot_size), len(perm))
    if k > 0:
        idx = np.sort(perm[:k].astype(np.int64))
        _append_split_to_bank(bank, target_domain, target_train, idx)
    return _finalize_bank(bank)


def run_10seed_evaluation(cfg: dict[str, Any]) -> None:
    t0 = time.time()
    processed_root = ROOT / cfg["processed_root"]
    source_train = load_processed_split(processed_root, "source", "train")
    src_amps, src_f0, src_bw = _precompute_f0_bw(source_train["spectra"], source_train["frequency"])
    print(f"Precomputed Source train f0/bw ({len(src_amps)} samples) in {time.time()-t0:.1f}s", flush=True)

    summary_rows: list[dict[str, Any]] = []
    nested_query_rows_500: list[dict[str, Any]] = []
    indep_query_rows_500: list[dict[str, Any]] = []

    for target_domain in ["target_h", "target_self"]:
        target_train = load_processed_split(processed_root, target_domain, "train")
        query_data_full = load_processed_split(processed_root, target_domain, "test")
        thresholds = thresholds_for_domain(cfg, target_domain)
        n_target_train = len(target_train["params"])

        tt_amps, tt_f0, tt_bw = _precompute_f0_bw(target_train["spectra"], target_train["frequency"])
        q_amps, q_f0, q_bw = _precompute_f0_bw(query_data_full["spectra"], query_data_full["frequency"])

        # Exactness self-check against original evaluate_topk on 50 queries
        chk_bank, _ = build_fewshot_memory_bank(
            cfg, processed_root, base_domains=["source"], target_domain=target_domain, fewshot_size=20, seed=48
        )
        rng_chk = np.random.default_rng(48)
        chk_idx = np.sort(rng_chk.choice(n_target_train, 20, replace=False).astype(np.int64))
        b_amps_chk = np.vstack([src_amps, tt_amps[chk_idx]])
        b_f0_chk = np.concatenate([src_f0, tt_f0[chk_idx]])
        b_bw_chk = np.concatenate([src_bw, tt_bw[chk_idx]])
        q50 = {k: (v[:50] if k in {"params", "params_raw", "spectra", "summary_features", "source_indices"} else v) for k, v in query_data_full.items()}
        top50 = retrieve_for_method(method="domain_aware", bank=chk_bank, query_data=q50, query_domain=target_domain, cfg=cfg, top_k=50, batch_size=256)
        _, ref_sum = evaluate_topk(bank=chk_bank, query_data=q50, top_indices=top50, budgets=BUDGETS, thresholds=thresholds, target_domain=target_domain)
        _, vec_sum = evaluate_topk_vectorized(
            bank_amps=b_amps_chk, bank_f0=b_f0_chk, bank_bw=b_bw_chk, bank_domains=chk_bank["domains"],
            query_amps=q_amps[:50], query_f0=q_f0[:50], query_bw=q_bw[:50], query_source_indices=q50["source_indices"],
            top_indices=top50, budgets=BUDGETS, thresholds=thresholds, target_domain=target_domain,
        )
        for key in ["success_at_1", "success_at_50", "target_domain_success_at_1", "target_domain_success_at_50"]:
            assert abs(ref_sum[key] - vec_sum[key]) < 1e-12, f"Mismatch on {target_domain} {key}: {ref_sum[key]} vs {vec_sum[key]}"
        print(f"Verified exact vectorized match on {target_domain} (50q check passed!)", flush=True)

        zero_cache: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}

        for sampling_mode in ["independent_per_k", "strictly_nested"]:
            for seed in SEEDS:
                rng_perm = np.random.default_rng(seed)
                perm = rng_perm.permutation(n_target_train)

                for fs in FEWSHOT_SIZES:
                    if fs == 0 and len(zero_cache) == len(METHODS):
                        bank = None
                        b_amps = b_f0 = b_bw = None
                    else:
                        if fs == 0:
                            idx = np.asarray([], dtype=np.int64)
                        elif sampling_mode == "independent_per_k":
                            rng_k = np.random.default_rng(seed)
                            idx = np.sort(rng_k.choice(n_target_train, size=min(fs, n_target_train), replace=False).astype(np.int64))
                        else:
                            idx = np.sort(perm[: min(fs, n_target_train)].astype(np.int64))

                        bank = _empty_bank_like(summary_names=source_train["summary_names"])
                        _append_split_to_bank(bank, "source", source_train)
                        if len(idx) > 0:
                            _append_split_to_bank(bank, target_domain, target_train, idx)
                        bank = _finalize_bank(bank)
                        b_amps = np.vstack([src_amps, tt_amps[idx]]) if len(idx) > 0 else src_amps
                        b_f0 = np.concatenate([src_f0, tt_f0[idx]]) if len(idx) > 0 else src_f0
                        b_bw = np.concatenate([src_bw, tt_bw[idx]]) if len(idx) > 0 else src_bw

                    for method in METHODS:
                        if fs == 0 and method in zero_cache:
                            q_rows, summary = zero_cache[method]
                        else:
                            assert bank is not None and b_amps is not None and b_f0 is not None and b_bw is not None
                            top_indices = retrieve_for_method(
                                method=method,
                                bank=bank,
                                query_data=query_data_full,
                                query_domain=target_domain,
                                cfg=cfg,
                                top_k=50,
                                batch_size=512,
                            )
                            q_rows, summary = evaluate_topk_vectorized(
                                bank_amps=b_amps,
                                bank_f0=b_f0,
                                bank_bw=b_bw,
                                bank_domains=bank["domains"],
                                query_amps=q_amps,
                                query_f0=q_f0,
                                query_bw=q_bw,
                                query_source_indices=query_data_full["source_indices"],
                                top_indices=top_indices,
                                budgets=BUDGETS,
                                thresholds=thresholds,
                                target_domain=target_domain,
                            )
                            if fs == 0:
                                zero_cache[method] = (q_rows, summary)

                        summary_rows.append(
                            {
                                "sampling_mode": sampling_mode,
                                "target_domain": target_domain,
                                "method": method,
                                "fewshot_size": fs,
                                "seed": seed,
                                "num_queries": int(summary["num_queries"]),
                                "success_at_1": float(summary["success_at_1"]),
                                "target_domain_success_at_1": float(summary["target_domain_success_at_1"]),
                                "success_at_5": float(summary["success_at_5"]),
                                "target_domain_success_at_5": float(summary["target_domain_success_at_5"]),
                                "success_at_10": float(summary["success_at_10"]),
                                "target_domain_success_at_10": float(summary["target_domain_success_at_10"]),
                                "success_at_50": float(summary["success_at_50"]),
                                "target_domain_success_at_50": float(summary["target_domain_success_at_50"]),
                                "top1_target_domain_rate": float(summary["top1_target_domain_rate"]),
                                "mean_top1_amplitude_mse": float(summary["mean_top1_amplitude_mse"]),
                                "mean_best_amplitude_mse": float(summary["mean_best_amplitude_mse"]),
                            }
                        )
                        if seed in {48, 49, 50, 51, 52}:
                            target_list = nested_query_rows_500 if sampling_mode == "strictly_nested" else indep_query_rows_500
                            for qr in q_rows:
                                rec = dict(qr)
                                rec.update(
                                    {
                                        "target_domain": target_domain,
                                        "method": method,
                                        "fewshot_label": str(fs),
                                        "requested_fewshot_size": fs,
                                        "effective_fewshot_size": min(fs, n_target_train),
                                        "seed": seed,
                                        "sampling_mode": sampling_mode,
                                    }
                                )
                                target_list.append(rec)
                print(f"Done: {target_domain} | {sampling_mode} | seed={seed} ({time.time()-t0:.1f}s)", flush=True)

    by_seed_df = pd.DataFrame(summary_rows)
    by_seed_df.to_csv(OUT_DIR / "r2_4_fewshot_10seeds_by_seed.csv", index=False)

    nest_df = pd.DataFrame(nested_query_rows_500)
    indep_df = pd.DataFrame(indep_query_rows_500)
    nest_df.to_csv(OUT_DIR / "phase4_nested_500q_5seeds_pool.csv", index=False)
    indep_df.to_csv(OUT_DIR / "phase4_indep_500q_5seeds_pool.csv", index=False)

    # Aggregate 3-seed (48-50) vs 10-seed (48-57)
    agg_rows: list[dict[str, Any]] = []
    for (mode, dom, method, fs), grp in by_seed_df.groupby(
        ["sampling_mode", "target_domain", "method", "fewshot_size"], sort=False
    ):
        g3 = grp[grp["seed"].isin([48, 49, 50])]
        v3 = g3["target_domain_success_at_50"].to_numpy()
        v10 = grp["target_domain_success_at_50"].to_numpy()
        s10 = grp["success_at_50"].to_numpy()
        m10 = grp["mean_top1_amplitude_mse"].to_numpy()
        se10 = float(np.std(v10, ddof=1) / np.sqrt(len(v10)))
        ci95_hw = 2.2622 * se10
        agg_rows.append(
            {
                "sampling_mode": mode,
                "target_domain": dom,
                "method": method,
                "fewshot_size": fs,
                "mean_3seeds_target_s50": float(np.mean(v3)),
                "std_3seeds_target_s50": float(np.std(v3, ddof=1)),
                "mean_10seeds_target_s50": float(np.mean(v10)),
                "std_10seeds_target_s50": float(np.std(v10, ddof=1)),
                "se_10seeds_target_s50": se10,
                "ci95_hw_10seeds": ci95_hw,
                "abs_diff_3vs10": abs(float(np.mean(v10) - np.mean(v3))),
                "min_10seeds_target_s50": float(np.min(v10)),
                "max_10seeds_target_s50": float(np.max(v10)),
                "mean_10seeds_s50": float(np.mean(s10)),
                "mean_10seeds_top1_mse": float(np.mean(m10)),
            }
        )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(OUT_DIR / "r2_4_fewshot_3vs10seeds_comparison.csv", index=False)
    print("\n=== [R2-4] 3-Seed vs 10-Seed Target-H & Target-Self Comparison ===")
    print(agg_df.to_string(index=False))

    # Nested vs Independent replay ceilings + prospective sequential stopping across 5 seeds (48..52)
    oracle_rows = []
    for label, pool_df in [("strictly_nested", nest_df), ("independent_per_k", indep_df)]:
        sub_h = pool_df[pool_df["target_domain"] == "target_h"].copy()
        for seed, sgrp in sub_h.groupby("seed"):
            f200_da = sgrp[(sgrp["method"] == "domain_aware") & (sgrp["fewshot_label"] == "200")]
            f200_raw = sgrp[(sgrp["method"] == "raw_spectrum") & (sgrp["fewshot_label"] == "200")]
            o_ts50, o_s50, o_cost, seq_ts50, seq_cum_cost = [], [], [], [], []
            for _, qgrp in sgrp.groupby("query_index"):
                q2 = qgrp.copy()
                q2["_ts"] = q2["target_domain_success_at_50"].astype(int)
                q2["_s"] = q2["success_at_50"].astype(int)
                q2["_t1"] = q2["top1_is_target_domain"].astype(int)
                q2["_c"] = q2["requested_fewshot_size"].astype(int)
                q2["_bm"] = q2["best_amplitude_mse_at_max_budget"].astype(float)
                best = q2.sort_values(
                    ["_ts", "_s", "_t1", "_c", "_bm"],
                    ascending=[False, False, False, True, True],
                    kind="stable",
                ).iloc[0]
                o_ts50.append(int(best["_ts"]))
                o_s50.append(int(best["_s"]))
                o_cost.append(int(best["_c"]))

                found = False
                cum = 0
                for k in [0, 20, 50, 100, 200]:
                    step_rows = q2[q2["_c"] == k]
                    cum = k if label == "strictly_nested" else (cum + k)
                    if (step_rows["_ts"] == 1).any():
                        found = True
                        break
                seq_ts50.append(int(found))
                seq_cum_cost.append(cum)

            oracle_rows.append(
                {
                    "sampling_mode": label,
                    "seed": int(seed),
                    "fixed_da_200_target_s50": float(f200_da["target_domain_success_at_50"].mean()),
                    "fixed_raw_200_target_s50": float(f200_raw["target_domain_success_at_50"].mean()),
                    "oracle_target_s50": float(np.mean(o_ts50)),
                    "oracle_s50": float(np.mean(o_s50)),
                    "oracle_selected_cost": float(np.mean(o_cost)),
                    "prospective_seq_target_s50": float(np.mean(seq_ts50)),
                    "prospective_seq_cum_cost": float(np.mean(seq_cum_cost)),
                }
            )
    or_df = pd.DataFrame(oracle_rows)
    or_df.to_csv(OUT_DIR / "r1_major3_nested_vs_independent_oracle.csv", index=False)
    print("\n=== [R1-Major-3] Strictly Nested vs. Independent-Per-k Ceiling (Target-H, 500q x 5 seeds) ===")
    print(or_df.to_string(index=False))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "experiment_v1.json")
    run_10seed_evaluation(cfg)
    print(f"\nSaved Workstream 1C outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
