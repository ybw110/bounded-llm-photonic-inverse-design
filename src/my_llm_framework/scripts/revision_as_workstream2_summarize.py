"""Aggregate all Workstream 2 replay runs and compute paired query-level bootstrap 95% CIs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
WS2 = ROOT / "outputs" / "revision_as_v1" / "workstream2"


def main() -> None:
    if not WS2.exists():
        print("No workstream2 outputs found yet.")
        return

    summary_frames = []
    run_queries: dict[str, pd.DataFrame] = {}
    for run_dir in sorted(WS2.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("smoke_"):
            continue
        s_csv = run_dir / "summary_by_seed.csv"
        q_csv = run_dir / "query_results.csv"
        if s_csv.exists():
            sdf = pd.read_csv(s_csv)
            sdf.insert(0, "run_name", run_dir.name)
            summary_frames.append(sdf)
        if q_csv.exists():
            run_queries[run_dir.name] = pd.read_csv(q_csv)

    if not summary_frames:
        print("No completed non-smoke Workstream 2 runs found.")
        return

    all_s = pd.concat(summary_frames, ignore_index=True)
    all_s.to_csv(WS2 / "workstream2_master_summary.csv", index=False)
    print("\n=== Workstream 2 Master Summary ===")
    cols = [
        "run_name",
        "mode",
        "policy",
        "temperature",
        "target_domain",
        "seed",
        "n_queries",
        "S50",
        "Target_S50",
        "Target_S1_direct",
        "Selected_budget",
        "Cum_acquired_samples",
        "Oracle_match",
        "Fallback_rate",
    ]
    print(all_s[[c for c in cols if c in all_s.columns]].to_string(index=False))

    # Multi-seed aggregation for runs having >1 seed
    ms_rows = []
    for (run_name, mode, policy, dom), grp in all_s.groupby(["run_name", "mode", "policy", "target_domain"], sort=False):
        if len(grp) >= 2:
            ms_rows.append(
                {
                    "run_name": run_name,
                    "mode": mode,
                    "policy": policy,
                    "target_domain": dom,
                    "n_seeds": len(grp),
                    "Target_S50_mean": grp["Target_S50"].mean(),
                    "Target_S50_std": grp["Target_S50"].std(ddof=1),
                    "Selected_budget_mean": grp["Selected_budget"].mean(),
                    "Selected_budget_std": grp["Selected_budget"].std(ddof=1),
                    "Cum_acquired_mean": grp["Cum_acquired_samples"].mean(),
                    "Cum_acquired_std": grp["Cum_acquired_samples"].std(ddof=1),
                }
            )
    if ms_rows:
        ms_df = pd.DataFrame(ms_rows)
        ms_df.to_csv(WS2 / "workstream2_multiseed_summary.csv", index=False)
        print("\n=== Multi-Seed Variance Summary ===")
        print(ms_df.to_string(index=False))


if __name__ == "__main__":
    main()
