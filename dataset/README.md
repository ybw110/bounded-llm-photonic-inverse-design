# Open Dataset & Provenance Guide

This directory openly archives all processed corpora, newly generated in-house electromagnetic simulation data, full-wave CST validation exports, frozen replay pools, sanitized multi-provider LLM audit logs, and figure source data supporting the manuscript:

> **Attribution-Aware Benchmarking for LLM-Assisted Inverse Design of Metasurfaces** (*Advanced Science*, Revised Submission 2026)

To ensure strict provenance transparency, **public upstream data** and **original data newly generated in this study** are separated into distinct subdirectories below.

---

## 1. Provenance Summary: Public Upstream vs. Original Data

| Subdirectory | Origin / Attribution | Domain & Contents | Records / Runs | Format & Size |
| :--- | :--- | :--- | :---: | :--- |
| `public_upstream_an2019_processed/source/` | **Public upstream dataset**: An et al. (2019), *ACS Photonics* 6(12):3196–3207 ([SensongAn/Meta-atoms-data-sharing](https://github.com/SensongAn/Meta-atoms-data-sharing), raw `cylinder.mat`) | Same-domain high-index dielectric cylinders (30–60 THz, CST Microwave Studio), partitioned 70/15/15 (seed 48) with 31-pt complex spectra & 10D physics summaries | 65,611 (`45,928 / 9,842 / 9,841`) | `.npz` (17.6 MB) |
| `public_upstream_an2019_processed/target_h/` | **Public upstream dataset**: An et al. (2019), *ACS Photonics* 6(12):3196–3207 ([SensongAn/Meta-atoms-data-sharing](https://github.com/SensongAn/Meta-atoms-data-sharing), raw `H.mat`) | Topology-shift H-shaped dielectric meta-atoms (30–60 THz, CST Microwave Studio), partitioned 70/15/15 (seed 48) | 24,800 (`17,360 / 3,720 / 3,720`) | `.npz` (6.7 MB) |
| `original_target_self_cst/` | **Original data generated in this study** (Xi'an Jiaotong University; CST Studio Suite frequency-domain tetrahedral solver) | Permittivity/frequency-shift cylindrical meta-atoms (`0.50–1.00 THz`, $\varepsilon \in [3.5, 5.0]$, $2.0\,\mu\text{m}$ $\text{SiO}_2$ substrate, deep-subwavelength $p/\lambda \le 0.01$) | 3,669 (`2,568 / 550 / 551`) | Raw `target_self.csv.gz` (21.9 MB) + `.npz` (0.9 MB) |
| `original_cst_fullwave_audits/` | **Original data generated in this study** (CST Studio Suite 2025, automated Python FEM scripts) | **54 unit-cell full-wave audits** (Audit20 + 12 PNN-refined PSO/CMA-ES + 16 stratified Target-H retrievals + 6 mesh/grid convergence audits) + **Application II** meta-filter & 31-element metalens CST exports | 54 unit-cell + device audits | `.csv` / `.json` (~2.0 MB) |
| `revision_tables_and_source_data/` | **Original benchmark outputs generated in this study** | Master tables (`table1`–`table7`, including `table1b_learned_list_3seeds_mincost.csv`), paired bootstrap 95% CIs ($B=10{,}000$), 10-seed stability, decoding ablations, final single-geometry rules, distance-controlled redundancy, metalens Pareto sweep, 5-seed frozen pools (`.csv.gz`), and per-panel figure source data (`Fig4new`, `Fig5new`, `FigS8new`–`FigS10new`) | All manuscript & SI tables/figures | `.csv` / `.csv.gz` (~3.5 MB) |
| `sanitized_llm_audit_logs/` | **Original LLM replay logs generated in this study** | Complete sanitized prompt/response JSONL logs and query-level CSVs across **DeepSeek (`deepseek-chat`)**, **GLM-5.1 (`glm-5.1`)**, and **Google Gemini (`gemini-3.5-flash-lite`)** covering `exposed_preview`, `preview_withheld`, `sequential_nested`, and decoding ablations (zero API keys, zero oracle exposure) | 26 audited replay runs | `.tar.gz` (1.8 MB) |

> **Note on raw upstream `.mat` files:** The unprocessed upstream MATLAB archives (`cylinder.mat`, 288 MB; `H.mat`, 109 MB) exceed GitHub's 100 MB single-file limit and remain directly downloadable from the original authors' repository at [https://github.com/SensongAn/Meta-atoms-data-sharing](https://github.com/SensongAn/Meta-atoms-data-sharing). The exact processed train/validation/test `.npz` splits (`source_indices` preserved for zero-overlap auditability) are hosted directly in `public_upstream_an2019_processed/`.

---

## 2. Physical & Solver Specifications

- **Source (`cylinder.mat`, An et al. 2019):** 30–60 THz (301 raw points downsampled by stride 10 to 31 points, $\Delta f = 1.0\text{ THz}$); lossless dielectric cylinders on $\text{SiO}_2$ substrate; $\varepsilon \in [12.0, 25.0]$, $g \in [0.10, 1.55]\,\mu\text{m}$, $h \in [0.50, 1.55]\,\mu\text{m}$, $r \in [0.10, 1.05]\,\mu\text{m}$, $P = 2r + g$.
- **Target-H (`H.mat`, An et al. 2019):** 30–60 THz (301 → 31 points, $\Delta f = 1.0\text{ THz}$); lossless H-shaped dielectric resonators on $\text{SiO}_2$; $h \in [0.50, 1.00]\,\mu\text{m}$, $n \in [3.50, 5.00]$, $L_x, L_{x1} \in [0.50, 0.90]\,\mu\text{m}$, $L_y, L_{y1} \in [0.50, 2.70]\,\mu\text{m}$.
- **Target-Self (`target_self.csv`, original):** 0.50–1.00 THz (301 → 31 points, $\Delta f = 0.0165\text{ THz}$); low-index cylinders ($\varepsilon \in [3.50, 5.00]$, $g \in [0.10, 1.55]\,\mu\text{m}$, $h \in [0.50, 1.55]\,\mu\text{m}$, $r \in [0.10, 1.05]\,\mu\text{m}$) on $2.0\,\mu\text{m}$ $\text{SiO}_2$ ($\varepsilon_r = 1.96$).
- **CST Studio Suite 2025 Unit-Cell Solver:** HF Frequency Domain second-order tetrahedral FEM (`OrderTet = Second`, `AccuracyTet = 1e-4`, `AccuracyROM = 1e-4`), `periodic` $x/y$ boundaries, `open` $Z_{\min}/Z_{\max}$ (`ZminSpace = 500 μm`, `ZmaxSpace = 700 μm`), normal $x$-polarized plane wave, far-field transmission probe `E-Field (0, 0, 2000 μm)(X) [pw]`, comparing 1-pass `fast_31` / `fast_301` against 3–5 pass adaptive mesh refinement (`adapt3to5_31`, `All S-Parameters = 0.01` over 2 passes).

---

## 3. Quick Loading Example (Python)

```python
import gzip
import numpy as np
import pandas as pd

# Load processed Target-H split (derived from An et al., 2019)
th_test = np.load("dataset/public_upstream_an2019_processed/target_h/test.npz", allow_pickle=True)
print("Target-H test shapes:", th_test["params_raw"].shape, th_test["spectra_real"].shape)

# Load original raw Target-Self CST corpus
with gzip.open("dataset/original_target_self_cst/raw/target_self.csv.gz", "rt") as f:
    df_self = pd.read_csv(f)
print("Original Target-Self shape:", df_self.shape)

# Load 54-case CST convergence & stratified audit master table
df_cst = pd.read_csv("dataset/revision_tables_and_source_data/final_tables/table6_cst_convergence_and_bandedge_diagnostic.csv")
print(df_cst.head())
```

---

## 4. Citation & Upstream Attribution

If you use the `source` or `target_h` splits, please cite both our work and the original upstream dataset paper:

- **Upstream Meta-Atom Corpus:** An, S. et al. *A Deep Learning Approach for Objective-Driven All-Dielectric Metasurface Design.* **ACS Photonics** 6(12), 3196–3207 (2019). DOI: `10.1021/acsphotonics.9b00966`. Repository: `https://github.com/SensongAn/Meta-atoms-data-sharing`.
- **This Benchmark & Original Datasets:** Yu, B. et al. *Attribution-Aware Benchmarking for LLM-Assisted Inverse Design of Metasurfaces.* (2026). Repository: `https://github.com/ybw110/bounded-llm-photonic-inverse-design`.
