# GraphGuard v2 — Strictly Causal Temporal Graph Fraud & AML Engine

**Core Research Engine for Real-Time Financial Crime Detection (DSSC 5112 Final Project & Master's Thesis Foundation)**

GraphGuard v2 upgrades the original 72k-row synthetic proof-of-concept (`v1_baseline_poc/`) into a modular, tested, multi-domain fraud and anti-money-laundering (AML) suite evaluated across **6 benchmarks and 14,159,668 chronological events** backed by a persistent **DuckDB + Parquet analytical lakehouse**.

---

## Architecture Overview

```text
01_graphguard_causal_aml_engine/
├── pyproject.toml
├── src/graphguard/
│   ├── data/ingest_lakehouse.py        # Streaming Kaggle -> sorted Parquet + DuckDB views & registry
│   ├── features/causal_engine.py       # O(N log N) pure-NumPy causal (< t) graph, velocity & 2-hop engine
│   ├── verification/causality.py       # Bitwise future-perturbation invariance (atol=0, rtol=0) & cold-start tests
│   ├── models/
│   │   ├── gbdt_suite.py               # Logistic, HGB, LightGBM, XGBoost, CatBoost + convex Val-only ensemble
│   │   └── causal_gnn.py               # Pure-PyTorch TabularResMLP, Directed CausalGraphSAGE, CausalGATv2 + Focal Loss
│   ├── calibration/thresholds.py       # Static Val FPR thresholds, RollingQuantileCalibrator & PSI drift monitor
│   ├── explain/xai.py                  # TreeSHAP global/group attribution, local reason codes & deletion fidelity
│   └── eval/run_all_benchmarks.py      # Reproducible 6-benchmark runner with DuckDB persistence & bootstrap 95% CIs
├── tests/                              # 21 pytest checks (causality, calibration, GBDT, GNN, TreeSHAP)
├── scripts/generate_charts.py          # Regenerates all 3 publication-grade figures in ../assets/
├── evidence/
│   ├── lakehouse_registry.json         # Exact DuckDB view metadata (14.09M rows + 234k directed edges)
│   └── benchmark_results_v2.json       # Verified 6-benchmark metrics, CIs, TreeSHAP & drift audit
├── docs/ACADEMIC_LITERATURE_AND_KAZAKHSTAN_IMPACT.md
└── v1_baseline_poc/                    # Original 72k synthetic PoC, 1.85M Sparkov script & 11-slide defense PDF
```

---

## Engineering Guarantees

1. **Strict Temporal Causality (`< t`, Label-Free State):** Every entity count, rolling velocity window (`1h / 24h / 7d`), burst ratio, directed flow imbalance, reciprocity flag, and 2-hop counterparty mean degree uses strictly past events (`< t`) and zero fraud labels. Automated tests (`verify_strict_causality`) perturb all rows `>= cut` and assert exact bitwise equality (`atol=0, rtol=0`) on earlier rows.
2. **Collision-Free High-Cardinality Scaling:** Uses `np.lexsort` and SplitMix64 exact-verified pair lookups with O(N log N) NumPy group primitives — processing **6.36M PaySim P2P rows across 9.07M unique accounts in 32.57s (`195,360 rows/sec`)**, **1.85M Sparkov rows in 1.31s**, and **590k IEEE-CIS rows in 0.55s**.
3. **Pure-PyTorch Directed Causal GNNs:** `CausalGraphSAGE` and `CausalGATv2` (Brody et al., ICLR 2022) enforce `time[src] <= time[dst]` message filtering and export penultimate embeddings for **Hybrid GNN + GBDT Stacking** on explicit directed graphs (Elliptic).
4. **Anti-Leakage Controls:**
   - PaySim drops all four balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) to eliminate deterministic simulator drain leakage.
   - IEEE-CIS reports a dedicated **Unseen-Card Cold-Start Audit** (`1,210` test txns, `46` frauds).
   - Elliptic enforces Weber et al. (2019) chronological splits (`1–30` Train, `31–34` Val, `35–49` Test) plus a **post-shutdown audit (`43–49`)**.
5. **Operational Calibration & Regulatory XAI:** Compares static validation thresholds against strictly causal `RollingQuantileCalibrator` under drift, measures paired bootstrap 95% CIs (`B=300`), and verifies `TreeSHAP` deletion fidelity across top-100 alerts.

---

## Verified Key Findings (Summary)

| Benchmark | Tier | Rows | Baseline (Local/Tab LGBM) | GraphGuard v2 Best / Ens | Lift / Key Gain |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Elliptic Bitcoin** | Tier 1 (Real Graph) | 203,769 (+234k edges) | AP `0.7731` | Hybrid Ens `0.7838` (CatBoost `0.7981`) | `+0.011` CI `[+0.004, +0.018]` |
| **IEEE-CIS (Vesta)** | Tier 1 (Real E-Comm) | 590,540 | AP `0.4894` | Ens `0.4910` (Unseen Cards `0.6384 -> 0.6753`) | `+5.8%` on cold-start cards |
| **Sparkov Cards** | Tier 2 (Simulator) | 1,852,394 | AP `0.7678` | Ens `0.9584` (XGB `0.9576`) | `+24.8%` rel; FN@0.5% `328 -> 54` (`-84%`) |
| **IBM AML HI-Small** | Tier 2 (Simulator) | 5,078,345 | AP `0.1449` | Ens `0.7607` (CatBoost `0.7610`) | **5.25x AP**; FN@0.5% `730 -> 174` (`-76%`) |
| **PaySim P2P** *(no balances)* | Tier 2 (Simulator) | 6,362,620 | AP `0.3789` | Ens `0.4043` (XGB `0.4577`) | `+6.7%` (Ens) / `+20.8%` (XGB) |
| **Controlled Drift Lab** | Tier 3 (3-seed Shift) | 72,000 | Tab LR `0.0584` | Graph LR `0.0827` | Rolling FPR `1.89% -> 1.03%` |

*(Full 54-row per-model breakdown, ROC-AUC, Recall/FPR@1%, Recall/FN@0.5%, PSI, and TreeSHAP fidelity are stored in `evidence/benchmark_results_v2.json`.)*

---

## Quick Start

```bash
cd 01_graphguard_causal_aml_engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest matplotlib

# 1. Verify all 21 causality, calibration, GBDT, GNN & TreeSHAP unit tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q

# 2. (Optional) Regenerate the 3 portfolio charts from saved verified evidence
python3 scripts/generate_charts.py

# 3. (Optional) Ingest raw public datasets from Kaggle API (~1.6 GB Parquet) into DuckDB
# Requires ~/.kaggle/kaggle.json (never commit credentials!)
export GRAPHGUARD_LAKEHOUSE="$HOME/.cache/graphguard_lakehouse"
python3 src/graphguard/data/ingest_lakehouse.py

# 4. Run full 6-benchmark suite (~15 min on Apple Silicon M3)
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u src/graphguard/eval/run_all_benchmarks.py
```

For an instant 1-second terminal visualization of the `v1` baseline proof-of-concept and 1.85M Sparkov run:

```bash
cd v1_baseline_poc
python3 demo_visual.py --saved
python3 demo_visual.py --sparkov
```
