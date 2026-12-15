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
from my_llm_framework.scripts.revision_as_workstream1c import build_nested_memory_bank
from my_llm_framework.surrogates.pnn_forward import PNNForwardSurrogate


ROOT = Path(__file__).resolve().parents[3]
WS1A_DIR = ROOT / "outputs" / "revision_as_v1" / "workstream1a"
WS1C_DIR = ROOT / "outputs" / "revision_as_v1" / "workstream1c"
WS2_DIR = ROOT / "outputs" / "revision_as_v1" / "workstream2"
WS3_DIR = ROOT / "outputs" / "revision_as_v1" / "workstream3_cst" / "analysis"
OUT_DIR = ROOT / "outputs" / "revision_as_v1" / "final_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _bool_col(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(
        s.replace({True: 1, False: 0, "True": 1, "False": 0, "true": 1, "false": 0}),
        errors="coerce",
    ).to_numpy(dtype=float)


def _load_ws2_concat(run_dirs: list[str], target_domain: str = "target_h", seeds: list[int] | None = None) -> pd.DataFrame:
    frames = []
    for d in run_dirs:
        p = WS2_DIR / d / "query_results.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError(f"No query_results.csv found in {run_dirs}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["target_domain"] == target_domain].copy()
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
    df = df.sort_values(["seed", "query_index"]).reset_index(drop=True)
    return df


def _load_indep_det_baseline(policy: str, seeds: list[int], target_domain: str = "target_h") -> pd.DataFrame:
    """Build deterministic independent-pool baselines (fixed_h200, preview_greedy, oracle) directly from the independent pool CSV."""
    pool = pd.read_csv(
        ROOT / "outputs" / "phase4_fewshot_retrieval_methods_full_with_upper_v1" / "fewshot_retrieval_query_results.csv"
    )
    pool = pool[
        (pool["target_domain"] == target_domain)
        & (pool["seed"].isin(seeds))
        & (pool["requested_fewshot_size"].isin([0, 20, 50, 100, 200]))
        & (pool["method"].isin(["raw_spectrum", "domain_aware"]))
    ].copy()
    # Keep first 500 queries per seed matching Workstream 2
    q_keep = sorted(pool["query_index"].unique())[:500]
    pool = pool[pool["query_index"].isin(q_keep)].copy()

    rows = []
    for (seed, q_idx), grp in pool.groupby(["seed", "query_index"]):
        if policy == "fixed_h200":
            fs = 20 if target_domain == "target_self" else 200
            r = grp[(grp["method"] == "domain_aware") & (grp["requested_fewshot_size"] == fs)].iloc[0]
            cum_acq = float(fs)
        elif policy == "preview_greedy":
            # Same deterministic rule as Workstream 2: smallest budget achieving target_domain_success_at_50,
            # breaking ties by domain_aware > raw_spectrum and lowest best_mse; otherwise lowest best_mse.
            g = grp.copy()
            g["method_pref"] = (g["method"] != "domain_aware").astype(int)
            g_succ = g[g["target_domain_success_at_50"] == 1]
            if len(g_succ) > 0:
                r = g_succ.sort_values(
                    ["requested_fewshot_size", "best_amplitude_mse_at_max_budget", "method_pref"]
                ).iloc[0]
            else:
                r = g.sort_values(
                    ["best_amplitude_mse_at_max_budget", "requested_fewshot_size", "method_pref"]
                ).iloc[0]
            cum_acq = 368.0
        elif policy == "oracle":
            g = grp.copy()
            g["method_pref"] = (g["method"] != "domain_aware").astype(int)
            g_succ = g[g["target_domain_success_at_50"] == 1]
            if len(g_succ) > 0:
                r = g_succ.sort_values(
                    ["requested_fewshot_size", "best_amplitude_mse_at_max_budget", "method_pref"]
                ).iloc[0]
            else:
                r = g.sort_values(
                    ["requested_fewshot_size", "best_amplitude_mse_at_max_budget", "method_pref"]
                ).iloc[0]
            cum_acq = 368.0
        else:
            raise ValueError(policy)
        rows.append(
            {
                "seed": int(seed),
                "query_index": int(q_idx),
                "final_method": str(r["method"]),
                "final_fewshot_size": int(r["requested_fewshot_size"]),
                "selected_memory_budget": float(r["requested_fewshot_size"]),
                "cumulative_acquired_samples": float(cum_acq),
                "final_success_at_50": float(r["success_at_50"]),
                "final_target_domain_success_at_50": float(r["target_domain_success_at_50"]),
                "final_target_domain_success_at_1": float(r["target_domain_success_at_1"]),
                "final_best_amplitude_mse_at_50": float(r["best_amplitude_mse_at_max_budget"]),
                "used_fallback": False,
            }
        )
    return pd.DataFrame(rows).sort_values(["seed", "query_index"]).reset_index(drop=True)


def build_table1_master_summary() -> pd.DataFrame:
    """Master table across all 3 LLMs + deterministic + learned controls, flagging validity clearly."""
    specs = [
        # Independent exposed_preview (Target-H, seeds 48,49,50)
        ("Indep | exposed_preview", "Fixed H-200 (rule)", "det_indep", "fixed_h200", [48, 49, 50], "target_h", "valid"),
        ("Indep | exposed_preview", "Preview-greedy (det)", "det_indep", "preview_greedy", [48, 49, 50], "target_h", "valid"),
        ("Indep | exposed_preview", "DeepSeek (de-leaked)", "ws2", ["deepseek_exposed_indep_500_s48_t0", "deepseek_exposed_indep_500_s49_50_t0"], [48, 49, 50], "target_h", "valid"),
        ("Indep | exposed_preview", "GLM-5.1 (de-leaked)", "ws2", ["glm51_exposed_indep_500_s48_t0", "glm51_exposed_indep_500_s49_50_t0"], [48, 49, 50], "target_h", "valid"),
        ("Indep | exposed_preview", "Gemini-3.5-flash-lite", "ws2", ["gemini_exposed_indep_500_s48_t0", "gemini_exposed_indep_500_s49_50_t0"], [48, 49, 50], "target_h", "valid"),
        # Independent preview_withheld (Target-H, seed 48)
        ("Indep | preview_withheld", "DeepSeek (withheld)", "ws2", ["deepseek_withheld_indep_500_s48_t0"], [48], "target_h", "valid"),
        ("Indep | preview_withheld", "GLM-5.1 (withheld)", "ws2", ["glm51_withheld_indep_500_s48_t0"], [48], "target_h", "valid"),
        ("Indep | preview_withheld", "Gemini-3.5-flash-lite (withheld)", "ws2", ["gemini_withheld_indep_500_s48_t0"], [48], "target_h", "valid"),
        # Independent preview_withheld (Target-Self, seed 48)
        ("Indep | preview_withheld (Target-Self)", "DeepSeek (withheld)", "ws2", ["deepseek_withheld_indep_500_s48_t0"], [48], "target_self", "valid"),
        ("Indep | preview_withheld (Target-Self)", "GLM-5.1 (withheld)", "ws2", ["glm51_withheld_indep_500_s48_t0"], [48], "target_self", "valid"),
        ("Indep | preview_withheld (Target-Self)", "Gemini-3.5-flash-lite (withheld)", "ws2", ["gemini_withheld_indep_500_s48_t0"], [48], "target_self", "valid"),
        # Strictly nested exposed_preview (Target-H, seeds 48,49,50)
        ("Nested | exposed_preview", "Fixed H-200 (rule)", "ws2", ["det_fixed_h200_nested_500_s48_50"], [48, 49, 50], "target_h", "valid"),
        ("Nested | exposed_preview", "Preview-greedy (det)", "ws2", ["det_preview_greedy_nested_500_s48_50"], [48, 49, 50], "target_h", "valid"),
        ("Nested | exposed_preview", "DeepSeek (de-leaked)", "ws2", ["deepseek_exposed_nested_500_s48_50_t0"], [48, 49, 50], "target_h", "valid"),
        ("Nested | exposed_preview", "GLM-5.1 (de-leaked)", "ws2", ["glm51_exposed_nested_500_s48_50_t0"], [48, 49, 50], "target_h", "valid"),
        ("Nested | exposed_preview", "Gemini-3.5-flash-lite", "ws2", ["gemini_exposed_nested_500_s48_50_t0"], [48, 49, 50], "target_h", "valid"),
        # Strictly nested prospective sequential_nested (Target-H)
        ("Nested | sequential_nested", "Fixed H-200 (rule)", "ws2", ["det_fixed_h200_nested_500_s48_50"], [48, 49, 50], "target_h", "valid"),
        ("Nested | sequential_nested", "Sequential rule (det)", "ws2", ["det_seq_rule_nested_500_s48_50"], [48, 49, 50], "target_h", "valid"),
        ("Nested | sequential_nested", "Gemini-3.5-flash-lite (3 seeds)", "ws2", ["gemini_seq_nested_500_s48_50_t0"], [48, 49, 50], "target_h", "valid"),
        ("Nested | sequential_nested", "DeepSeek (3 seeds)", "ws2", ["deepseek_seq_nested_500_s48_50_t0"], [48, 49, 50], "target_h", "valid"),
        ("Nested | sequential_nested", "GLM-5.1 (seed 48 valid, 0% fb)", "ws2", ["glm51_seq_nested_500_s48_50_t0"], [48], "target_h", "valid_seed48_only_s49_50_quota"),
    ]

    rows = []
    for setting, label, src_type, src_ref, seeds, dom, status in specs:
        if src_type == "det_indep":
            df = _load_indep_det_baseline(src_ref, seeds=seeds, target_domain=dom)
        else:
            df = _load_ws2_concat(src_ref, target_domain=dom, seeds=seeds)
        per_seed = df.groupby("seed").agg(
            s50=("final_success_at_50", "mean"),
            ts50=("final_target_domain_success_at_50", "mean"),
            ts1=("final_target_domain_success_at_1", "mean"),
            sel_budget=("selected_memory_budget", "mean"),
            cum_acq=("cumulative_acquired_samples", "mean"),
            fb=("used_fallback", "mean"),
        )
        rows.append(
            {
                "setting": setting,
                "policy": label,
                "target_domain": dom,
                "n_seeds": int(len(per_seed)),
                "n_queries_total": int(len(df)),
                "S50_mean": float(per_seed["s50"].mean()),
                "Target_S50_mean": float(per_seed["ts50"].mean()),
                "Target_S50_sd": float(per_seed["ts50"].std(ddof=1)) if len(per_seed) > 1 else 0.0,
                "Direct_Top1_TS_mean": float(per_seed["ts1"].mean()),
                "Selected_budget_mean": float(per_seed["sel_budget"].mean()),
                "Selected_budget_sd": float(per_seed["sel_budget"].std(ddof=1)) if len(per_seed) > 1 else 0.0,
                "Cum_acquired_mean": float(per_seed["cum_acq"].mean()),
                "Cum_acquired_sd": float(per_seed["cum_acq"].std(ddof=1)) if len(per_seed) > 1 else 0.0,
                "Fallback_rate_mean": float(per_seed["fb"].mean()),
                "audit_status": status,
            }
        )

    # Also append published learned decision-list controls (seed 48) for completeness
    lc_pub = Path(r"D:\论文写作\超表面统一\超表面+llm\论文草稿\草稿\source_data\learned_planner_controls\learned_planner_query_results.csv")
    if lc_pub.exists():
        dflc = pd.read_csv(lc_pub)
        for pol, dom, setting in [
            ("learned_decision_list_exposed", "target_h", "Indep | exposed_preview (seed 48 ref)"),
            ("learned_decision_list_preview_withheld", "target_h", "Indep | preview_withheld"),
            ("learned_decision_list_preview_withheld", "target_self", "Indep | preview_withheld (Target-Self)"),
        ]:
            sub = dflc[(dflc["policy"] == pol) & (dflc["target_domain"] == dom)]
            if len(sub) > 0:
                rows.append(
                    {
                        "setting": setting,
                        "policy": pol,
                        "target_domain": dom,
                        "n_seeds": 1,
                        "n_queries_total": int(len(sub)),
                        "S50_mean": float(_bool_col(sub["final_success_at_50"]).mean()),
                        "Target_S50_mean": float(_bool_col(sub["final_target_domain_success_at_50"]).mean()),
                        "Target_S50_sd": 0.0,
                        "Direct_Top1_TS_mean": np.nan,
                        "Selected_budget_mean": float(sub["final_fewshot_cost"].mean()),
                        "Selected_budget_sd": 0.0,
                        "Cum_acquired_mean": 368.0 if "exposed" in pol else float(sub["final_fewshot_cost"].mean()),
                        "Cum_acquired_sd": 0.0,
                        "Fallback_rate_mean": 0.0,
                        "audit_status": "published_table_s37",
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "table1_workstream2_3llm_master_summary.csv", index=False)
    return out


def build_table2_paired_bootstrap_3llm(n_boot: int = 10000, seed: int = 2026) -> pd.DataFrame:
    """Paired query-level bootstrap 95% CIs across all 3 de-leaked LLMs and deterministic baselines."""
    rng = np.random.default_rng(seed)

    def _run_pairs(block_name: str, dfs: dict[str, pd.DataFrame], pairs: list[tuple[str, str]], metrics: list[str]) -> list[dict[str, Any]]:
        out_rows = []
        n_q = len(next(iter(dfs.values())))
        boot_idx = rng.integers(0, n_q, size=(n_boot, n_q))
        for a, b in pairs:
            da, db = dfs[a], dfs[b]
            assert (da["seed"].to_numpy() == db["seed"].to_numpy()).all()
            assert (da["query_index"].to_numpy() == db["query_index"].to_numpy()).all()
            for m in metrics:
                va = _bool_col(da[m]) if da[m].dtype == object or da[m].dtype == bool else da[m].to_numpy(dtype=float)
                vb = _bool_col(db[m]) if db[m].dtype == object or db[m].dtype == bool else db[m].to_numpy(dtype=float)
                diff = va - vb
                pt = float(diff.mean())
                bmeans = diff[boot_idx].mean(axis=1)
                lo, hi = np.percentile(bmeans, [2.5, 97.5])
                p2 = float(2.0 * min(np.mean(bmeans <= 0.0), np.mean(bmeans >= 0.0)))
                out_rows.append(
                    {
                        "block": block_name,
                        "n_paired": int(n_q),
                        "policy_A": a,
                        "policy_B": b,
                        "metric": m,
                        "mean_A": float(va.mean()),
                        "mean_B": float(vb.mean()),
                        "diff_A_minus_B": pt,
                        "ci95_low": float(lo),
                        "ci95_high": float(hi),
                        "boot_p_two_sided": min(1.0, p2),
                    }
                )
        return out_rows

    all_rows: list[dict[str, Any]] = []

    # Block 1: Independent exposed_preview, 3 seeds pooled (N=1500)
    indep_dfs = {
        "Fixed_H200": _load_indep_det_baseline("fixed_h200", [48, 49, 50]),
        "Preview_Greedy": _load_indep_det_baseline("preview_greedy", [48, 49, 50]),
        "DeepSeek": _load_ws2_concat(["deepseek_exposed_indep_500_s48_t0", "deepseek_exposed_indep_500_s49_50_t0"], "target_h", [48, 49, 50]),
        "GLM51": _load_ws2_concat(["glm51_exposed_indep_500_s48_t0", "glm51_exposed_indep_500_s49_50_t0"], "target_h", [48, 49, 50]),
        "Gemini": _load_ws2_concat(["gemini_exposed_indep_500_s48_t0", "gemini_exposed_indep_500_s49_50_t0"], "target_h", [48, 49, 50]),
    }
    all_rows.extend(
        _run_pairs(
            "Indep_Exposed_3seeds_N1500",
            indep_dfs,
            [
                ("DeepSeek", "Fixed_H200"),
                ("GLM51", "Fixed_H200"),
                ("Gemini", "Fixed_H200"),
                ("DeepSeek", "Preview_Greedy"),
                ("GLM51", "Preview_Greedy"),
                ("Gemini", "Preview_Greedy"),
                ("DeepSeek", "GLM51"),
                ("DeepSeek", "Gemini"),
                ("GLM51", "Gemini"),
            ],
            ["final_target_domain_success_at_50", "selected_memory_budget"],
        )
    )

    # Block 2: Strictly nested exposed_preview, 3 seeds pooled (N=1500)
    nest_exp_dfs = {
        "Fixed_H200": _load_ws2_concat(["det_fixed_h200_nested_500_s48_50"], "target_h", [48, 49, 50]),
        "Preview_Greedy": _load_ws2_concat(["det_preview_greedy_nested_500_s48_50"], "target_h", [48, 49, 50]),
        "DeepSeek": _load_ws2_concat(["deepseek_exposed_nested_500_s48_50_t0"], "target_h", [48, 49, 50]),
        "GLM51": _load_ws2_concat(["glm51_exposed_nested_500_s48_50_t0"], "target_h", [48, 49, 50]),
        "Gemini": _load_ws2_concat(["gemini_exposed_nested_500_s48_50_t0"], "target_h", [48, 49, 50]),
    }
    all_rows.extend(
        _run_pairs(
            "Nested_Exposed_3seeds_N1500",
            nest_exp_dfs,
            [
                ("DeepSeek", "Fixed_H200"),
                ("GLM51", "Fixed_H200"),
                ("Gemini", "Fixed_H200"),
                ("DeepSeek", "Preview_Greedy"),
                ("GLM51", "Preview_Greedy"),
                ("Gemini", "Preview_Greedy"),
                ("DeepSeek", "GLM51"),
                ("Gemini", "GLM51"),
            ],
            ["final_target_domain_success_at_50", "selected_memory_budget"],
        )
    )

    # Block 3: Prospective sequential_nested, 3 seeds pooled (N=1500): Gemini, DeepSeek & Seq_Rule vs Fixed_H200
    nest_seq_dfs = {
        "Fixed_H200": _load_ws2_concat(["det_fixed_h200_nested_500_s48_50"], "target_h", [48, 49, 50]),
        "Seq_Rule": _load_ws2_concat(["det_seq_rule_nested_500_s48_50"], "target_h", [48, 49, 50]),
        "Gemini_Seq": _load_ws2_concat(["gemini_seq_nested_500_s48_50_t0"], "target_h", [48, 49, 50]),
        "DeepSeek_Seq": _load_ws2_concat(["deepseek_seq_nested_500_s48_50_t0"], "target_h", [48, 49, 50]),
    }
    all_rows.extend(
        _run_pairs(
            "Nested_Sequential_3seeds_N1500",
            nest_seq_dfs,
            [
                ("Gemini_Seq", "Fixed_H200"),
                ("DeepSeek_Seq", "Fixed_H200"),
                ("Seq_Rule", "Fixed_H200"),
                ("Gemini_Seq", "Seq_Rule"),
                ("DeepSeek_Seq", "Seq_Rule"),
                ("DeepSeek_Seq", "Gemini_Seq"),
            ],
            ["final_target_domain_success_at_50", "cumulative_acquired_samples"],
        )
    )

    # Block 4: Prospective sequential_nested, seed 48 (N=500): all 3 LLMs (incl. GLM-5.1 0%-fb seed 48) vs Fixed_H200 & Seq_Rule
    nest_seq_s48 = {
        "Fixed_H200": _load_ws2_concat(["det_fixed_h200_nested_500_s48_50"], "target_h", [48]),
        "Seq_Rule": _load_ws2_concat(["det_seq_rule_nested_500_s48_50"], "target_h", [48]),
        "Gemini_Seq": _load_ws2_concat(["gemini_seq_nested_500_s48_50_t0"], "target_h", [48]),
        "DeepSeek_Seq": _load_ws2_concat(["deepseek_seq_nested_500_s48_50_t0"], "target_h", [48]),
        "GLM51_Seq": _load_ws2_concat(["glm51_seq_nested_500_s48_50_t0"], "target_h", [48]),
    }
    all_rows.extend(
        _run_pairs(
            "Nested_Sequential_Seed48_N500",
            nest_seq_s48,
            [
                ("GLM51_Seq", "Fixed_H200"),
                ("GLM51_Seq", "Seq_Rule"),
                ("GLM51_Seq", "DeepSeek_Seq"),
                ("GLM51_Seq", "Gemini_Seq"),
            ],
            ["final_target_domain_success_at_50", "cumulative_acquired_samples"],
        )
    )

    out = pd.DataFrame(all_rows)
    out.to_csv(OUT_DIR / "table2_paired_bootstrap_ci_3llm.csv", index=False)
    return out


def build_table3_decoding_ablation_3llm() -> pd.DataFrame:
    """Matched 200-query decoding ablation across DeepSeek, GLM-5.1, and Gemini-3.5-flash-lite."""
    models = [
        ("DeepSeek (deepseek-chat)", "deepseek_exposed_indep_500_s48_t0", "deepseek_exposed_indep_200_s48_t03", "deepseek_exposed_indep_200_s48_t07", "deepseek_exposed_indep_200_s48_t03_topp09_tok1024"),
        ("GLM-5.1 (glm-5.1)", "glm51_exposed_indep_500_s48_t0", "glm51_exposed_indep_200_s48_t03", "glm51_exposed_indep_200_s48_t07", "glm51_exposed_indep_200_s48_t03_topp09_tok1024"),
        ("Gemini-3.5-flash-lite", "gemini_exposed_indep_500_s48_t0", "gemini_exposed_indep_200_s48_t03", "gemini_exposed_indep_200_s48_t07", "gemini_exposed_indep_200_s48_t03_topp09_tok1024"),
    ]
    rows = []
    for label, d_t0, d_t03, d_t07, d_topp in models:
        df03 = _load_ws2_concat([d_t03], "target_h", [48])
        q_set = set(df03["query_index"].tolist())
        configs = [
            ("T=0.0, top_p=default, max_tok=512 (matched 200q)", d_t0),
            ("T=0.3, top_p=default, max_tok=512", d_t03),
            ("T=0.7, top_p=default, max_tok=512", d_t07),
            ("T=0.3, top_p=0.9, max_tok=1024", d_topp),
        ]
        t0_actions = None
        for cfg_name, dname in configs:
            df = _load_ws2_concat([dname], "target_h", [48])
            df = df[df["query_index"].isin(q_set)].sort_values("query_index").reset_index(drop=True)
            acts = (df["final_method"].astype(str) + "@" + df["final_fewshot_size"].astype(str)).to_numpy()
            if t0_actions is None:
                t0_actions = acts
            agree = float(np.mean(acts == t0_actions))
            rows.append(
                {
                    "model": label,
                    "decoding_config": cfg_name,
                    "n_queries": int(len(df)),
                    "S50": float(df["final_success_at_50"].mean()),
                    "Target_S50": float(df["final_target_domain_success_at_50"].mean()),
                    "Selected_budget": float(df["selected_memory_budget"].mean()),
                    "Fallback_rate": float(_bool_col(df["used_fallback"]).mean()),
                    "Action_agreement_vs_T0": agree,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "table3_decoding_ablation_3llm_200q.csv", index=False)
    return out


def _precompute_target_h_pool_details(cfg: dict[str, Any], seed: int, sampling_mode: str) -> dict[tuple[str, int], pd.DataFrame]:
    """For a given (seed, sampling_mode), compute per-query single-geometry selection outcomes AND exact best target-domain offline MSE."""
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

    # Build nested permutation once if needed
    source_train = load_processed_split(processed_root, "source", "train")
    th_train = load_processed_split(processed_root, "target_h", "train")
    rng = np.random.default_rng(seed)
    nested_perm = rng.permutation(len(th_train["params"]))

    lookup: dict[tuple[str, int], pd.DataFrame] = {}
    for fs in [0, 20, 50, 100, 200]:
        if sampling_mode == "independent":
            bank, _ = build_fewshot_memory_bank(
                cfg,
                processed_root,
                base_domains=["source"],
                target_domain="target_h",
                fewshot_size=fs,
                seed=seed,
            )
        else:
            bank = build_nested_memory_bank(source_train, th_train, "target_h", nested_perm, fs)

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

                gt_target_success = []
                gt_mses = []
                for k_i in range(len(idxs)):
                    m = spectrum_metric_bundle(specs[k_i], target_spec, freq)
                    ok = is_success(m, thresholds)
                    is_t = doms[k_i] == "target_h"
                    gt_target_success.append(bool(ok and is_t))
                    gt_mses.append(float(m["amplitude_mse"]))

                gt_ts_arr = np.asarray(gt_target_success, dtype=bool)
                gt_mse_arr = np.asarray(gt_mses, dtype=float)
                th_pos = np.where(doms == "target_h")[0]

                best_t_mse = float(np.min(gt_mse_arr[th_pos])) if len(th_pos) > 0 else np.inf
                best_t_succ_mse = float(np.min(gt_mse_arr[gt_ts_arr])) if np.any(gt_ts_arr) else np.inf

                pool_ts50 = bool(np.any(gt_ts_arr))
                direct_top1_ts = bool(gt_ts_arr[0])
                dom_filt_top1_ts = bool(gt_ts_arr[th_pos[0]]) if len(th_pos) > 0 else False

                if len(th_pos) > 0:
                    pnn_amps = np.abs(pnn_pred_bank[idxs[th_pos]])
                    pnn_mses = np.mean((pnn_amps - target_amp[None, :]) ** 2, axis=1)
                    pnn_best_pos = int(th_pos[int(np.argmin(pnn_mses))])
                    pnn_top1_ts = bool(gt_ts_arr[pnn_best_pos])

                    mem_mses = gt_mse_arr[th_pos]
                    mem_best_pos = int(th_pos[int(np.argmin(mem_mses))])
                    mem_mse_top1_ts = bool(gt_ts_arr[mem_best_pos])

                    # Deployable full-criteria + min-MSE over stored memory spectra
                    pass_pos = [int(p) for p in th_pos if gt_ts_arr[p]]
                    if pass_pos:
                        best_pass = min(pass_pos, key=lambda p: gt_mse_arr[p])
                        mem_full_top1_ts = bool(gt_ts_arr[best_pass])
                    else:
                        mem_full_top1_ts = False
                else:
                    pnn_top1_ts = False
                    mem_mse_top1_ts = False
                    mem_full_top1_ts = False

                q_rows.append(
                    {
                        "query_index": int(q_idx),
                        "pool_ts50": pool_ts50,
                        "direct_top1_ts": direct_top1_ts,
                        "dom_filt_top1_ts": dom_filt_top1_ts,
                        "pnn_top1_ts": pnn_top1_ts,
                        "mem_mse_top1_ts": mem_mse_top1_ts,
                        "mem_full_top1_ts": mem_full_top1_ts,
                        "best_target_mse50": best_t_mse,
                        "best_target_succ_mse50": best_t_succ_mse,
                    }
                )
            lookup[(method, fs)] = pd.DataFrame(q_rows).set_index("query_index")
    return lookup


def build_table4_and_table5(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Table 4 (R1-Major-7 final geometry selection on de-leaked 3 LLMs) and
    Table 5 (R2-1/R1-Major-4 CST-calibrated physical re-scoring + safety-margin sensitivity)."""
    # Precompute independent seed 48 and nested seed 48 (500q each — fast & exact)
    lookups = {
        ("independent", 48): _precompute_target_h_pool_details(cfg, seed=48, sampling_mode="independent"),
        ("nested", 48): _precompute_target_h_pool_details(cfg, seed=48, sampling_mode="nested"),
    }

    # Load 24-case empirical CST audit to calibrate stratum retention probabilities
    cst24 = pd.read_csv(WS3_DIR / "combined_target_h_cst_audit.csv")
    # Partition offline_vs_target_mse into 3 bins matching our stratified design:
    # Bin 1: <= 0.005 (low, N=14: 11/14 pass)
    # Bin 2: (0.005, 0.030] (near, N=6: 1/6 pass)
    # Bin 3: > 0.030 (fail, N=4: 0/4 pass)
    b1_pass = _bool_col(cst24.loc[cst24["offline_vs_target_mse"] <= 0.005, "cst_pass_mse"])
    b2_pass = _bool_col(cst24.loc[(cst24["offline_vs_target_mse"] > 0.005) & (cst24["offline_vs_target_mse"] <= 0.030), "cst_pass_mse"])
    b3_pass = _bool_col(cst24.loc[cst24["offline_vs_target_mse"] > 0.030, "cst_pass_mse"])
    p_low, p_near, p_fail = float(b1_pass.mean()), float(b2_pass.mean()), float(b3_pass.mean())

    # Sub-binning low into <=0.001 (10/11) and (0.001, 0.005] (1/3) as a sensitivity check
    b1a_pass = _bool_col(cst24.loc[cst24["offline_vs_target_mse"] <= 0.001, "cst_pass_mse"])
    b1b_pass = _bool_col(cst24.loc[(cst24["offline_vs_target_mse"] > 0.001) & (cst24["offline_vs_target_mse"] <= 0.005), "cst_pass_mse"])

    policy_specs = [
        # Independent seed 48
        ("independent", 48, "Fixed_H200", _load_indep_det_baseline("fixed_h200", [48])),
        ("independent", 48, "Preview_Greedy", _load_indep_det_baseline("preview_greedy", [48])),
        ("independent", 48, "DeepSeek_exposed", _load_ws2_concat(["deepseek_exposed_indep_500_s48_t0"], "target_h", [48])),
        ("independent", 48, "GLM51_exposed", _load_ws2_concat(["glm51_exposed_indep_500_s48_t0"], "target_h", [48])),
        ("independent", 48, "Gemini_exposed", _load_ws2_concat(["gemini_exposed_indep_500_s48_t0"], "target_h", [48])),
        ("independent", 48, "DeepSeek_withheld", _load_ws2_concat(["deepseek_withheld_indep_500_s48_t0"], "target_h", [48])),
        # Nested seed 48
        ("nested", 48, "Fixed_H200", _load_ws2_concat(["det_fixed_h200_nested_500_s48_50"], "target_h", [48])),
        ("nested", 48, "Preview_Greedy", _load_ws2_concat(["det_preview_greedy_nested_500_s48_50"], "target_h", [48])),
        ("nested", 48, "Seq_Rule", _load_ws2_concat(["det_seq_rule_nested_500_s48_50"], "target_h", [48])),
        ("nested", 48, "DeepSeek_exposed", _load_ws2_concat(["deepseek_exposed_nested_500_s48_50_t0"], "target_h", [48])),
        ("nested", 48, "GLM51_exposed", _load_ws2_concat(["glm51_exposed_nested_500_s48_50_t0"], "target_h", [48])),
        ("nested", 48, "Gemini_exposed", _load_ws2_concat(["gemini_exposed_nested_500_s48_50_t0"], "target_h", [48])),
        ("nested", 48, "Gemini_seq_nested", _load_ws2_concat(["gemini_seq_nested_500_s48_50_t0"], "target_h", [48])),
        ("nested", 48, "DeepSeek_seq_nested", _load_ws2_concat(["deepseek_seq_nested_500_s48_50_t0"], "target_h", [48])),
        ("nested", 48, "GLM51_seq_nested", _load_ws2_concat(["glm51_seq_nested_500_s48_50_t0"], "target_h", [48])),
    ]

    t4_rows = []
    t5_rows = []
    per_policy_mse: dict[tuple[str, str], np.ndarray] = {}
    per_policy_ts50: dict[tuple[str, str], np.ndarray] = {}

    rng = np.random.default_rng(2026)
    n_boot = 5000
    q_boot_idx = rng.integers(0, 500, size=(n_boot, 500))
    # Resample the empirical CST audit bins jointly to reflect finite-sample CST calibration uncertainty (N=24)
    p_low_boot = rng.binomial(len(b1_pass), p_low, size=n_boot) / len(b1_pass)
    p_near_boot = rng.binomial(len(b2_pass), p_near, size=n_boot) / len(b2_pass)
    p_fail_boot = rng.binomial(len(b3_pass), p_fail, size=n_boot) / len(b3_pass)

    for smode, sd, pname, dfp in policy_specs:
        lk = lookups[(smode, sd)]
        recs = []
        for _, r in dfp.iterrows():
            key = (str(r["final_method"]), int(r["final_fewshot_size"]))
            q_i = int(r["query_index"])
            recs.append(lk[key].loc[q_i].to_dict())
        rdf = pd.DataFrame(recs)

        t4_rows.append(
            {
                "sampling_mode": smode,
                "seed": sd,
                "policy": pname,
                "selected_budget": float(dfp["selected_memory_budget"].mean()),
                "cum_acquired": float(dfp["cumulative_acquired_samples"].mean()),
                "Pool_Target_S50": float(rdf["pool_ts50"].mean()),
                "Direct_Rank1_TS": float(rdf["direct_top1_ts"].mean()),
                "DomainFiltered_Rank1_TS": float(rdf["dom_filt_top1_ts"].mean()),
                "PNN_Reranked_Top1_TS": float(rdf["pnn_top1_ts"].mean()),
                "Memory_MSE_Top1_TS": float(rdf["mem_mse_top1_ts"].mean()),
                "Memory_FullCriteria_Top1_TS": float(rdf["mem_full_top1_ts"].mean()),
            }
        )

        # For CST physical calibration, use best_target_mse50 (the best target-domain candidate in the chosen top-50 pool)
        bmse = rdf["best_target_mse50"].to_numpy(dtype=float)
        ts50 = rdf["pool_ts50"].to_numpy(dtype=bool)
        per_policy_mse[(smode, pname)] = bmse
        per_policy_ts50[(smode, pname)] = ts50

        is_low = bmse <= 0.005
        is_near = (bmse > 0.005) & (bmse <= 0.030)
        is_fail = bmse > 0.030

        # Point estimate of CST-calibrated expected pass rate (MSE < 0.03)
        exp_cst = float(np.mean(is_low * p_low + is_near * p_near + is_fail * p_fail))
        # Joint bootstrap 95% CI (query sampling + finite N=24 CST calibration uncertainty)
        frac_low_b = is_low[q_boot_idx].mean(axis=1)
        frac_near_b = is_near[q_boot_idx].mean(axis=1)
        frac_fail_b = is_fail[q_boot_idx].mean(axis=1)
        exp_cst_b = frac_low_b * p_low_boot + frac_near_b * p_near_boot + frac_fail_b * p_fail_boot
        lo, hi = np.percentile(exp_cst_b, [2.5, 97.5])

        # Finer 4-bin sensitivity check (<=0.001, 0.001-0.005, 0.005-0.03, >0.03)
        exp_cst_4bin = float(
            np.mean(
                (bmse <= 0.001) * float(b1a_pass.mean())
                + ((bmse > 0.001) & (bmse <= 0.005)) * float(b1b_pass.mean())
                + is_near * p_near
                + is_fail * p_fail
            )
        )

        t5_rows.append(
            {
                "sampling_mode": smode,
                "seed": sd,
                "policy": pname,
                "offline_TS50_tau003": float(ts50.mean()),
                "offline_TargetMSE_le_003": float(np.mean(bmse <= 0.030)),
                "offline_TargetMSE_le_001": float(np.mean(bmse <= 0.010)),
                "offline_TargetMSE_le_0005": float(np.mean(bmse <= 0.005)),
                "offline_TargetMSE_le_0001": float(np.mean(bmse <= 0.001)),
                "frac_low_le0005": float(is_low.mean()),
                "frac_near_0005_003": float(is_near.mean()),
                "frac_fail_gt003": float(is_fail.mean()),
                "expected_CST_pass_3bin": exp_cst,
                "expected_CST_ci95_low": float(lo),
                "expected_CST_ci95_high": float(hi),
                "expected_CST_pass_4bin": exp_cst_4bin,
            }
        )

    # Also compute paired physical gain (A - Fixed_H200) under joint bootstrap for key policies!
    diff_rows = []
    for smode, pol_list in [
        ("independent", ["Preview_Greedy", "DeepSeek_exposed", "GLM51_exposed", "Gemini_exposed"]),
        ("nested", ["Preview_Greedy", "Seq_Rule", "DeepSeek_exposed", "GLM51_exposed", "Gemini_exposed", "Gemini_seq_nested", "DeepSeek_seq_nested", "GLM51_seq_nested"]),
    ]:
        bmse_ref = per_policy_mse[(smode, "Fixed_H200")]
        low_ref = bmse_ref <= 0.005
        near_ref = (bmse_ref > 0.005) & (bmse_ref <= 0.030)
        for p in pol_list:
            bmse_a = per_policy_mse[(smode, p)]
            low_a = bmse_a <= 0.005
            near_a = (bmse_a > 0.005) & (bmse_a <= 0.030)
            d_low = (low_a.astype(float) - low_ref.astype(float))
            d_near = (near_a.astype(float) - near_ref.astype(float))
            pt_diff = float(np.mean(d_low * p_low + d_near * p_near))
            b_diff = d_low[q_boot_idx].mean(axis=1) * p_low_boot + d_near[q_boot_idx].mean(axis=1) * p_near_boot
            d_lo, d_hi = np.percentile(b_diff, [2.5, 97.5])
            # Also safety-margin tau<=0.005 paired diff
            pt_005 = float(d_low.mean())
            b_005 = d_low[q_boot_idx].mean(axis=1)
            lo_005, hi_005 = np.percentile(b_005, [2.5, 97.5])
            diff_rows.append(
                {
                    "sampling_mode": smode,
                    "policy_A": p,
                    "policy_B": "Fixed_H200",
                    "delta_expected_CST_3bin": pt_diff,
                    "delta_CST_ci95_low": float(d_lo),
                    "delta_CST_ci95_high": float(d_hi),
                    "delta_safe_margin_le0005": pt_005,
                    "delta_safe0005_ci95_low": float(lo_005),
                    "delta_safe0005_ci95_high": float(hi_005),
                }
            )

    t4 = pd.DataFrame(t4_rows)
    t5 = pd.DataFrame(t5_rows)
    t5_diff = pd.DataFrame(diff_rows)
    t4.to_csv(OUT_DIR / "table4_final_geometry_selection_3llm.csv", index=False)
    t5.to_csv(OUT_DIR / "table5_cst_calibrated_policy_rescoring.csv", index=False)
    t5_diff.to_csv(OUT_DIR / "table5b_cst_calibrated_paired_gains.csv", index=False)
    return t4, t5


def main() -> None:
    cfg = load_config(ROOT / "configs" / "experiment_v1.json")
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 280)

    t1 = build_table1_master_summary()
    print("=== TABLE 1: 3-LLM Workstream 2 Master Summary ===")
    print(t1[["setting", "policy", "n_seeds", "Target_S50_mean", "Target_S50_sd", "Selected_budget_mean", "Cum_acquired_mean", "Fallback_rate_mean", "audit_status"]].to_string(index=False))

    t2 = build_table2_paired_bootstrap_3llm()
    print("\n=== TABLE 2: Paired Query-Level Bootstrap 95% CIs (3 De-leaked LLMs) ===")
    print(t2[["block", "policy_A", "policy_B", "metric", "mean_A", "mean_B", "diff_A_minus_B", "ci95_low", "ci95_high"]].to_string(index=False))

    t3 = build_table3_decoding_ablation_3llm()
    print("\n=== TABLE 3: Matched 200-Query Decoding Ablation (All 3 LLMs) ===")
    print(t3.to_string(index=False))

    t4, t5 = build_table4_and_table5(cfg)
    print("\n=== TABLE 4: Final Single-Geometry Selection (De-leaked 3 LLMs, Seed 48) ===")
    print(t4.to_string(index=False))

    print("\n=== TABLE 5: CST-Calibrated Physical Policy Re-scoring (N=24 Stratified Calibration) ===")
    print(t5[["sampling_mode", "policy", "offline_TS50_tau003", "offline_TargetMSE_le_0005", "offline_TargetMSE_le_0001", "expected_CST_pass_3bin", "expected_CST_ci95_low", "expected_CST_ci95_high", "expected_CST_pass_4bin"]].to_string(index=False))

    t5b = pd.read_csv(OUT_DIR / "table5b_cst_calibrated_paired_gains.csv")
    print("\n=== TABLE 5B: Paired Physical CST-Calibrated Gains vs Fixed H-200 ===")
    print(t5b.to_string(index=False))
    print(f"\nSaved all final tables to: {OUT_DIR}")


if __name__ == "__main__":
    main()
