<div align="center">

# GraphGuard AML & AI Research Portfolio

**Strictly Causal Temporal Graph Fraud Detection · Anti-Money Laundering (AML) · Deep Learning · Intelligent Agent Systems**

*Kazakh-British Technical University (KBTU) · MSc in Computer Science & Data Analytics · Fall 2026*  
*Author: **Namazbek Bekzhanov** (`25MD0317`) — Master's Thesis & Applied AI Research Showcase*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Causal%20GNNs-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Parquet%20Lakehouse-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Polars](https://img.shields.io/badge/Polars-High--Speed%20ETL-CD792C?style=for-the-badge&logo=polars&logoColor=white)](https://pola.rs/)
[![Events](https://img.shields.io/badge/Benchmarked-14.16M%20Events-0D9488?style=for-the-badge)](#cross-dataset-benchmark-results-1416m-events)
[![Tests](https://img.shields.io/badge/Causality%20Tests-21%2F21%20Passed-10B981?style=for-the-badge)](#reproducibility--quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=for-the-badge)](./LICENSE)

</div>

---

> **Research Mission:** Building **leakage-free, explainable, low-latency financial-crime defense systems** spanning real-time card fraud, multi-bank AML dropper networks, instant mobile P2P transfers, deep sequence modeling, and autonomous multi-agent investigation workflows — aligned with the real-world needs of Kazakhstan's banking and FinTech ecosystem.

---

## End-to-End GraphGuard v2 Architecture

```mermaid
flowchart LR
    A["DuckDB + Parquet Lakehouse<br/>14.09M Rows · 234K Directed Edges<br/>(Elliptic · IEEE-CIS · Sparkov · IBM AML · PaySim)"] --> B["Strictly Causal Engine (< t)<br/>O(N log N) NumPy · Label-Free State<br/>1h/24h/7d Velocity · 2-Hop · Directed Flow"]
    B --> C{"Automated Causality Gate<br/>verify_strict_causality()<br/>atol=0 · rtol=0"}
    C -->|Passed| D["Hybrid Model Stack<br/>LightGBM · XGBoost · CatBoost<br/>CausalGraphSAGE · CausalGATv2"]
    D --> E["Drift-Resistant Calibration<br/>Frozen Val Threshold vs.<br/>RollingQuantileCalibrator + PSI"]
    E --> F["Regulatory Explainability (XAI)<br/>TreeSHAP Group Attribution<br/>Top-100 Alert Deletion Fidelity"]
    F --> G["BI Risk Ops & Agentic Triage<br/>CFPB Star Schema (TMDL)<br/>ReAct / BDI Multi-Agent Layer"]
```

---

## Cross-Dataset Benchmark Results (14.16M Events)

Every dataset is strictly separated by **data origin** (*Real-World Financial Data* vs. *Large-Scale Public Simulators* vs. *Controlled Drift Lab*), split **chronologically**, and audited against common benchmark leakage traps.

### Visual Overview

![GraphGuard v2 Cross-Dataset Test Average Precision](assets/graphguard_cross_dataset_ap.png)

### Verified Benchmark Matrix

| Tier & Benchmark | Domain & Graph Modality | Total Events | Baseline (Local / Tab LGBM) | GraphGuard v2 Ensemble (Best Single) | Operational Impact & Verification |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Tier 1 · Elliptic** *(Real-World)* | Explicit directed Bitcoin illicit graph (`234,355` real edges, steps `1–30 / 31–34 / 35–49`) | **203,769** *(46,564 labeled)* | AP `0.7731`<br/>AUC `0.9226` | **Hybrid Ens `0.7838`**<br/>*(CatBoost `0.7981`, CausalGraphSAGE `0.5997`, CausalGATv2 `0.5336`)* | Bootstrap 95% CI vs local: **`[+0.004, +0.018]`**<br/>TreeSHAP fidelity gap: **`+0.586`** |
| **Tier 1 · IEEE-CIS** *(Real-World)* | Heterogeneous card–address–device–email e-commerce (`Vesta Corp.`) | **590,540** *(3.50% fraud)* | AP `0.4894`<br/>AUC `0.8929` | **Ens `0.4910`**<br/>*(Recall@0.5% `38.6% → 40.4%`, FN `1,892 → 1,839`)* | **Unseen-Card Cold-Start AP:** `0.6384 → 0.6753` (**+5.8%**)<br/>FE: `0.55s` |
| **Tier 2 · Sparkov** *(Simulator)* | Retail card–merchant spatio-temporal bipartite graph (`999` cards, `693` merchants) | **1,852,394** *(0.52% fraud)* | AP `0.7678`<br/>AUC `0.9921` | **Ens `0.9584`**<br/>*(XGB `0.9576`, Cat `0.9509`)* | **+24.8% rel AP**; FN@0.5% **`328 → 54` (-84%)**<br/>Bootstrap CI: **`[+0.151, +0.209]`** · FE: `1.31s` |
| **Tier 2 · IBM AML HI-Small** *(Simulator)* | Multi-bank directed account-to-account AML multigraph (`directed=True`) | **5,078,345** *(0.10% illicit)* | AP `0.1449`<br/>AUC `0.9102` | **Ens `0.7607`**<br/>*(CatBoost `0.7610`, XGB `0.6648`)* | **5.25x AP lift**; FN@0.5% **`730 → 174` (-76%)**<br/>Bootstrap CI: **`[+0.542, +0.620]`** |
| **Tier 2 · PaySim P2P** *(Simulator)* | Mobile-money P2P transfers (**all 4 raw balance-drain columns DROPPED**) | **6,362,620** *(0.13% fraud)* | AP `0.3789`<br/>AUC `0.9373` | **Ens `0.4043`**<br/>*(XGB `0.4577`, Recall@1% `55.5% → 72.4%`)* | Anti-leakage balance-free protocol<br/>FE: **`32.57s` (`195,360 rows/sec`, 9.07M accounts)** |
| **Tier 3 · Controlled Drift Lab** *(3-seed)* | Synthetic bipartite device-sharing ring under `+20%` late-period shift | **72,000** *(3 × 24k)* | Tab LR AP `0.0584` | **Graph LR AP `0.0827`**<br/>*(+41.6% rel)* | Static FPR `1.89%` → **Rolling FPR `1.03%`**<br/>*(Zero test labels used!)* |

> **Honest Methodology & Zero-Overclaiming Statement:**  
> - **Tier 1 (`Elliptic`, `IEEE-CIS`)** contains real-world anonymized financial transactions. On `IEEE-CIS`, raw tabular/C/D count baselines are already strong, so overall AP lift is modest (`+0.3%`, 95% CI spans zero), while cold-start **unseen cards** gain `+5.8%`.  
> - **Tier 2 (`Sparkov`, `IBM AML HI-Small`, `PaySim`)** are large-scale realistic public *simulators* — not private bank logs. On `PaySim`, we deliberately drop `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest` to prevent the trivial zero-balance drain artifact common in public notebooks.  
> - All 54 model benchmark rows and exact CIs are persisted in [`01_graphguard_causal_aml_engine/evidence/benchmark_results_v2.json`](01_graphguard_causal_aml_engine/evidence/benchmark_results_v2.json).

---

## Drift Calibration & Regulatory Explainability (XAI)

<table>
  <tr>
    <td width="50%">
      <img src="assets/graphguard_drift_calibration.png" alt="Static vs Causal Rolling Quantile Calibration"/>
      <br/><sub><b>Figure 2.</b> Replacing static frozen thresholds with strictly causal <code>RollingQuantileCalibrator</code> pulls drifting FPR back toward the 1.0% operational SLA budget using zero test labels (e.g., Drift Lab <code>1.89% → 1.03%</code>, IBM AML <code>2.01% → 0.94%</code>, Sparkov <code>1.03% → 0.78%</code>).</sub>
    </td>
    <td width="50%">
      <img src="assets/graphguard_treeshap_groups.png" alt="TreeSHAP Feature Family Attribution and Deletion Fidelity"/>
      <br/><sub><b>Figure 3.</b> Formal <code>TreeSHAP</code> attribution proves causal graph histories carry <b>77.1%</b> of model signal on multi-bank AML (<code>IBM AML</code>: 61.5% entity history + 10.6% 2-hop/directed flow + 5.1% velocity) and <b>57.6%</b> on <code>Sparkov</code>, with positive deletion fidelity across top-100 alerts.</sub>
    </td>
  </tr>
</table>

---

## Kazakhstan National Financial Security Alignment

Each module maps directly to high-priority financial-crime challenges in Kazakhstan's digital banking ecosystem:

| Pillar | National Context (Kazakhstan) | Portfolio Benchmark & Capability |
| :--- | :--- | :--- |
| **Inter-Bank Anti-Fraud** | NBK Anti-Fraud Center (*Антифрод-центр НБРК*) | Real-time card & e-commerce scoring under strict `≤ 1.0% / 0.5%` FPR budgets (**IEEE-CIS**, **Sparkov**) |
| **AML & Dropper Networks** | Financial Monitoring Agency (*АФМ РК / AFMRK*) | Multi-bank directed account graphs, fan-in/fan-out layering, and reciprocity motifs (**IBM AML 5.08M**) |
| **Instant Mobile P2P** | Kaspi / Halyk-scale high-velocity P2P transfers | Leakage-free directed transfer graphs across 9.07M unique accounts (**PaySim 6.36M**) |
| **Virtual Asset Compliance** | AIFC crypto-to-fiat gateways & FATF Travel Rule | Real-world blockchain illicit-transaction detection & post-shutdown audit (**Elliptic 203k**) |
| **Risk Governance & Ops** | Banking executive reporting & auditability | Star-schema BI monitoring (**CFPB 462k**) + **TreeSHAP** reason codes + **Multi-Agent** alert triage |

---

## Portfolio Map — Curated Semester & Thesis Works

| Module | Focus Area | Highlights & Key Artifacts |
| :--- | :--- | :--- |
| **[`01_graphguard_causal_aml_engine/`](01_graphguard_causal_aml_engine/)** | **Fraud Detection · AML · Graph ML · Deep Learning** | Modular Python package (`duckdb`, `polars`, `lightgbm`, `xgboost`, `catboost`, pure-PyTorch `CausalGraphSAGE` & `CausalGATv2`, `shap`), 21/21 `pytest` tests, 6-benchmark evidence JSON, 11-slide defense deck (`v1_baseline_poc/GraphGuard_Final_Presentation.pdf`), and Kazakhstan impact synthesis. |
| **[`02_banking_fintech_risk_monitor/`](02_banking_fintech_risk_monitor/)** | **Financial Risk BI · Data Engineering** | End-to-end ETL over **462,295 real CFPB banking & FinTech complaints (2023–2026)**, BI-as-Code Power BI Project (`.pbip` / TMDL Kimball Star Schema, 34 DAX measures), SLA vs. monetary-relief risk audit, and January 2025 Block/Zelle surge investigation. |
| **[`03_deep_learning_mamba_ssm/`](03_deep_learning_mamba_ssm/)** | **Deep Learning · Sequence Modeling** | Research digest & technical deck on **Mamba Selective State-Space Models ($O(L)$ linear-time sequence modeling)** — evaluating SSMs as scalable alternatives to $O(L^2)$ Transformers for long-horizon payment streams. |
| **[`04_intelligent_agent_systems/`](04_intelligent_agent_systems/)** | **Intelligent Systems · Multi-Agent AI** | Four progressive systems labs: rational reflex agents (`lab01a`), 5-architecture shootout & **ReAct LLM reasoning agent** with failure-mode analysis (`lab01b`), **PSO / Boids Swarm Intelligence** (`lab02`), and **BDI multi-agent coordination** (`bdi_multiagent_architecture`). |

---

## Reproducibility & Quick Start

```bash
# Clone the portfolio repository
git clone https://github.com/mrnamazbek/graphguard-aml-ai-research.git
cd graphguard-aml-ai-research/01_graphguard_causal_aml_engine

# Install isolated environment & run strict causality/calibration/GNN/XAI test suite
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest matplotlib
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q
# Expected: 21 passed

# Run instant visual terminal dashboards for the v1 baseline & 1.85M Sparkov benchmarks
cd v1_baseline_poc
python3 demo_visual.py --saved
python3 demo_visual.py --sparkov
```

> **Note on datasets & credentials:** Raw multi-hundred-MB CSV/Parquet files and local DuckDB binaries are intentionally excluded via `.gitignore`. Full ingestion instructions using your own `~/.kaggle/kaggle.json` are documented in [`01_graphguard_causal_aml_engine/README.md`](01_graphguard_causal_aml_engine/README.md).

---

## Selected Academic References

- **Weber et al. (2019)** — *Anti-Money Laundering in Bitcoin: Experimenting with GCNs for Financial Forensics* (Elliptic), KDD Workshop.
- **Lopez-Rojas, Elmir, Axelsson (2016)** — *PaySim: A Financial Mobile Money Simulator for Fraud Detection*, EMSS.
- **Altman et al. (2023)** — *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models* (IBM AMLworld), NeurIPS Datasets & Benchmarks.
- **Hamilton, Ying, Leskovec (2017)** — *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS.
- **Brody, Alon, Yahav (2022)** — *How Attentive are Graph Attention Networks?* (GATv2), ICLR.
- **Egressy et al. (2024)** — *Provably Powerful Graph Neural Networks for Directed Multigraphs* (Multi-GNN), AAAI.
- **Gu & Dao (2023/2024)** — *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, arXiv:2312.00752.
- **Lundberg et al. (2020)** — *From local explanations to global understanding with explainable AI for trees* (TreeSHAP), Nature Machine Intelligence.
- **Angelopoulos et al. (2024)** — *Conformal Risk Control*, ICLR.
- **Dal Pozzolo et al. (2018)** — *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy*, IEEE TNNLS.

---

<div align="center">

**Namazbek Bekzhanov** · MSc CSDA, KBTU · Data Engineering · ML / Graph AI · AML & Financial Security  
[GitHub Profile](https://github.com/mrnamazbek) · Licensed under [MIT](LICENSE)

</div>
