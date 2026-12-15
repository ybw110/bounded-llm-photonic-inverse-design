<div align="center">

# Attribution-Aware Benchmarking for LLM-Assisted Inverse Design of Metasurfaces

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open Data](https://img.shields.io/badge/Data-Open%20Deposited-brightgreen.svg)](dataset/README.md)

**Bowen Yu**<sup>1</sup>, **Nan Zhang**<sup>1</sup>, **Zhonglei Shen**<sup>1,2,\*</sup>, **Yushan Hou**<sup>1</sup>, **Liuyang Zhang**<sup>1,\*\*</sup>, **Asoke Kumar Nandi**<sup>3</sup>, **Ruqiang Yan**<sup>1</sup>, **Xuefeng Chen**<sup>1</sup>

<sup>1</sup> *School of Mechanical Engineering, Xi'an Jiaotong University, Xi'an 710049, China*  
<sup>2</sup> *School of Physical and Mathematical Sciences, Nanyang Technological University, 637371, Singapore*  
<sup>3</sup> *Department of Electronic and Electrical Engineering, Brunel University London, Uxbridge UB8 3PH, UK*

</div>

---

## Overview

Tool-augmented Large Language Model (LLM) agents promise flexible orchestration across heterogeneous photonic solvers, surrogates, and memory banks. However, when retrieval engines and neural surrogates already provide strong candidate pools, black-box end-to-end success metrics confound planner-level decision value with the underlying numerical backbone—creating an **"illusion of agency."**

This repository provides the complete **code, open datasets, 54-case full-wave CST audits, and sanitized three-LLM replay logs** for our **attribution-aware benchmarking framework** in metasurface inverse design:

- **Controlled Comparison over Shared Candidate Pools:** Candidate generation is frozen prior to policy replay, enabling strictly matched comparisons among **three LLM families** (`DeepSeek`, `GLM-5.1`, `Gemini-3.5-flash-lite`), **deterministic rules**, **learned non-language controls**, and **retrospective action-space oracles** under automated zero-oracle verification.
- **Three Information-Visibility & Cost-Accounting Regimes:**
  1. **`exposed_preview`**: Measures selected-memory budget efficiency within frozen candidate pools (`368` unique Target-H samples pre-materialized under independent sampling; `200` under strictly nested ladders). All three LLMs outperform Fixed H-200 (`0.789–0.792` vs. `0.633`) while showing **no incremental advantage over equal-preview deterministic (`Preview-greedy`) or learned non-language selectors**.
  2. **`preview_withheld` (Partial Observability)**: With action-level previews removed, all three LLM families collapse identically to Fixed H-200 on Target-H (`0.610` at `200.0` samples), confirming that query-adaptive efficiency arises from structured evidence feedback rather than blind prior reasoning.
  3. **`sequential_nested` (Prospective Evidence Acquisition)**: On strictly nested target memories ($\le 200$ unique samples, zero future-tier visibility), DeepSeek, Gemini-3.5-flash-lite, GLM-5.1 (valid seed 48), and an equivalent deterministic stopping rule cut **true cumulative acquired samples by 45.1%–49.2%** (`109.7` vs. `200.0` over 3 seeds, $N=1{,}500$) while raising Target-H `Target S@50` (`0.699` vs. `0.653`).
- **54-Case Full-Wave CST Physical Grounding & Safety-Margin Discovery:**
  - **Solver convergence (`Batch 3`)**: 3–5 pass adaptive tetrahedral meshing removes the 60 THz fast-sweep band-edge spike, cutting Case 1 CST-vs-stored MSE **58-fold** (`2.68e-2 -> 4.52e-4`, CST-vs-target `1.19e-3`).
  - **Retrieval vs. PNN error separation (`Batch 1 + Batch 2 + Audit20`)**: Stratified Target-H retrieval ($N=24$) preserves physical rank ordering (Spearman $\rho = 0.894$, $p = 4.0\times 10^{-9}$; retention `79%` low / `17%` near / `0%` fail), whereas PNN-refined PSO/CMA-ES ($N=12$) exhibits **50% surrogate-exploitation failure** among offline-passing optimizations.
  - **Calibrated physical Pareto frontier**: Stopping sequentially at the nominal offline threshold (`τ_stop = 0.030`) drops CST-calibrated yield below Fixed H-200 (`0.366` vs. `0.404`), whereas tightening to **`τ_stop = 0.005`** achieves **strict physical Pareto dominance** (`146.8` true acquired samples, `-26.6%`; CST-calibrated yield `0.428`, `+0.024`, 95% CI `[+0.012, +0.040]`).

<p align="center">
  <img src="assets/fig4_revised_ood_attribution.png" alt="Revised Fig. 4: Three-LLM Attribution & Sequential Acquisition" width="94%">
  <br>
  <em>Figure 4 (Revised): Attribution-aware few-shot OOD recovery across exposed-preview, preview-withheld, and prospective sequential regimes (3 LLM families, 10-seed stability).</em>
</p>

<p align="center">
  <img src="assets/fig5_revised_cst_grounding.png" alt="Revised Fig. 5: 54-Case Full-Wave CST Physical Grounding" width="94%">
  <br>
  <em>Figure 5 (Revised): Expanded 54-case CST physical grounding separating solver convergence, retrieval rank preservation, PNN surrogate exploitation, and the calibrated physical Pareto frontier.</em>
</p>

---

## Open Dataset & Provenance (`dataset/`)

All benchmark data are openly deposited under [`dataset/`](dataset/README.md) with explicit separation between public upstream corpora and newly generated in-house data:

- **Public Upstream Processed Splits (`dataset/public_upstream_an2019_processed/`):** `source` (65,611 cylindrical meta-atoms, 30–60 THz) and `target_h` (24,800 H-shaped meta-atoms, 30–60 THz), derived from **An et al. (2019), *ACS Photonics* 6(12):3196–3207** ([SensongAn/Meta-atoms-data-sharing](https://github.com/SensongAn/Meta-atoms-data-sharing)).
- **Original In-House Target-Self Corpus (`dataset/original_target_self_cst/`):** 3,669 cylindrical meta-atoms simulated in CST over 0.5–1.0 THz (both raw `target_self.csv.gz` and processed `.npz` splits).
- **Original 54-Case CST Audits & Device Extensions (`dataset/original_cst_fullwave_audits/`):** All 54 unit-cell full-wave spectra/manifests plus Application II meta-filter and finite-aperture metalens CST audits.
- **Revision Tables, Statistical Audits & Figure Source Data (`dataset/revision_tables_and_source_data/`):** Master CSVs (`table1`–`table7`, including 3-seed same-protocol `table1b_learned_list_3seeds_mincost.csv`), paired bootstrap CIs, 10-seed stability, decoding ablations, single-geometry selection rules, distance-controlled redundancy, metalens deterministic Pareto sweep, and source data for Figs. 4, 5, S8–S10.
- **Sanitized 3-LLM Audit Logs (`dataset/sanitized_llm_audit_logs/`):** Compressed archive of all 26 sanitized JSONL prompt/response logs and query-level CSVs across DeepSeek, GLM-5.1, and Gemini-3.5-flash-lite (zero API keys, zero oracle exposure).

See [`dataset/README.md`](dataset/README.md) for complete physical parameters, solver configurations, and Python loading examples.

---

## Repository Structure

```text
bounded-llm-photonic-inverse-design/
├── assets/                                  # Manuscript & SI figure previews
├── configs/                                 # Unified multi-domain benchmark configs
├── dataset/                                 # Open datasets, CST audits, tables & sanitized logs
│   ├── README.md                            # Explicit upstream vs. original data provenance
│   ├── public_upstream_an2019_processed/    # Source & Target-H splits (An et al., 2019)
│   ├── original_target_self_cst/            # Original in-house 0.5-1.0 THz CST corpus
│   ├── original_cst_fullwave_audits/        # 54 unit-cell CST audits + meta-filter/metalens
│   ├── revision_tables_and_source_data/     # Master tables, bootstrap CIs & figure source CSVs
│   └── sanitized_llm_audit_logs/            # Sanitized 3-LLM JSONL prompt/response logs
├── prompts/                                 # Bounded planner, critic & spec-parser templates
├── scripts/                                 # Core publication plotting scripts
├── src/my_llm_framework/                    # Full framework + revision_as_*.py audit scripts
├── pyproject.toml
├── requirements.txt
└── REPRODUCIBILITY.md
```

---

## Quick Start

```bash
git clone https://github.com/ybw110/bounded-llm-photonic-inverse-design.git
cd bounded-llm-photonic-inverse-design
python -m venv .venv
source .venv/bin/activate        # On Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

> **API Credentials:** Private LLM API keys (`DEEPSEEK_API_KEY`, `GLM_API_KEY`, `GEMINI_API_KEY`) are never stored in this repository. Provide them via environment variables only when reproducing live LLM API replays.

---

## Citation

If you use this framework or the original datasets released here, please cite our manuscript (and cite An et al., *ACS Photonics* 2019 when using the `source` / `target_h` splits):

```bibtex
@article{yu2026attribution_llm_metasurface,
  title   = {Attribution-Aware Benchmarking for LLM-Assisted Inverse Design of Metasurfaces},
  author  = {Yu, Bowen and Zhang, Nan and Shen, Zhonglei and Hou, Yushan and Zhang, Liuyang and Nandi, Asoke Kumar and Yan, Ruqiang and Chen, Xuefeng},
  journal = {Advanced Science (Under Revision)},
  year    = {2026}
}

@article{an2019deep,
  title   = {A deep learning approach for objective-driven all-dielectric metasurface design},
  author  = {An, Sensong and Fowler, Clayton and Zheng, Bowen and Shalaginov, Mikhail Y and Tang, Hong and Li, Hang and Zhou, Li and Ding, Jun and Agarwal, Anuradha Murthy and Rivero-Baleine, Clara and others},
  journal = {ACS Photonics},
  volume  = {6},
  number  = {12},
  pages   = {3196--3207},
  year    = {2019},
  doi     = {10.1021/acsphotonics.9b00966}
}
```

## License

This project is released under the [MIT License](LICENSE).
