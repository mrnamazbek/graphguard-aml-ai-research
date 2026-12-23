<a id="readme-top"></a>

<div align="center">

<!-- Dual-Theme Animated Hero Banner (Self-Contained SVG, Zero External Scripts) -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/readme/hero-light.svg" />
  <img alt="GraphGuard v2 — AML and AI Research Portfolio: Strictly Causal Temporal Graph Fraud Detection across 14.16M events" src="assets/readme/hero-light.svg" width="100%" />
</picture>

<br/><br/>

<!-- Primary Status & Research Badges -->
[![Events Benchmarked](https://img.shields.io/badge/Benchmarked-14.16M%20Events-0D9488?style=for-the-badge)](#benchmarks)
[![Causality Tests](https://img.shields.io/badge/Causality%20Tests-21%2F21%20Passed-10B981?style=for-the-badge)](#quick-start)
[![KBTU Research](https://img.shields.io/badge/KBTU-MSc%20CSDA%20Fall%202026-0284C7?style=for-the-badge)](#kazakhstan-impact)
[![GitHub Stars](https://img.shields.io/github/stars/mrnamazbek/graphguard-aml-ai-research?style=for-the-badge&color=F59E0B&label=Stars)](https://github.com/mrnamazbek/graphguard-aml-ai-research/stargazers)
[![Last Commit](https://img.shields.io/github/last-commit/mrnamazbek/graphguard-aml-ai-research?style=for-the-badge&color=4F46E5&label=Updated)](https://github.com/mrnamazbek/graphguard-aml-ai-research/commits/main)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=for-the-badge)](LICENSE)

<!-- Core Stack Pill Row -->
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Causal%20GNNs-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Parquet%20Lakehouse-FFF000?style=flat-square&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Polars](https://img.shields.io/badge/Polars-Streaming%20ETL-CD792C?style=flat-square&logo=polars&logoColor=white)](https://pola.rs/)
[![NumPy](https://img.shields.io/badge/NumPy-O(N%20log%20N)%20Kernels-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Metrics%20%26%20Baselines-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-02569B?style=flat-square)](#benchmarks)
[![XGBoost](https://img.shields.io/badge/XGBoost-GBDT-1B5E20?style=flat-square)](#benchmarks)
[![CatBoost](https://img.shields.io/badge/CatBoost-GBDT-B45309?style=flat-square)](#benchmarks)
[![TreeSHAP](https://img.shields.io/badge/TreeSHAP-XAI%20Fidelity-4F46E5?style=flat-square)](#calibration-xai)
[![Power BI TMDL](https://img.shields.io/badge/Power%20BI-PBIP%20%2F%20TMDL-D97706?style=flat-square)](#portfolio)

<br/>

<!-- Quick-Jump Navigation Pill Bar -->
<p>
  <a href="#overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#architecture"><b>Architecture</b></a> &nbsp;·&nbsp;
  <a href="#benchmarks"><b>Benchmarks (14.16M)</b></a> &nbsp;·&nbsp;
  <a href="#calibration-xai"><b>Calibration &amp; XAI</b></a> &nbsp;·&nbsp;
  <a href="#kazakhstan-impact"><b>Kazakhstan Impact</b></a> &nbsp;·&nbsp;
  <a href="#portfolio"><b>Portfolio (4 Modules)</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#references"><b>References &amp; Cite</b></a>
</p>

<!-- Dual-Theme Executive KPI Telemetry Ribbon -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/kpi-strip-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/readme/kpi-strip-light.svg" />
  <img alt="KPI Telemetry: 14.16M events benchmarked, 5.25x IBM AML AP lift, -84% missed frauds on Sparkov at 0.5% FPR, 1.42M rows/sec peak causal feature speed, 21/21 causality and XAI tests passed" src="assets/readme/kpi-strip-light.svg" width="100%" />
</picture>

</div>

<br/>

<details>
<summary><b>📑 Table of Contents — Click to Expand Full Navigation</b></summary>

- [1. Research Mission &amp; Core Challenges](#overview)
  - [Problem → Solution Architecture](#overview)
- [2. End-to-End Architecture &amp; Formal Invariants](#architecture)
  - [Engineering Guarantees Matrix](#engineering-guarantees)
  - [Interactive Mermaid Flowchart &amp; Mathematical Foundations](#architecture-blueprints)
- [3. Cross-Dataset Benchmark Results (14.16M Events)](#benchmarks)
  - [Visual Overview &amp; Verified 6-Benchmark Matrix](#benchmarks)
  - [Honest Methodology &amp; Zero-Overclaiming Statement](#methodology-statement)
  - [Full 54-Row Multi-Model Ablation Breakdown](#ablation-breakdown)
  - [Subgroup Audits, Bootstrap 95% CIs &amp; Throughput Telemetry](#audit-telemetry)
- [4. Drift Calibration &amp; Regulatory Explainability (XAI)](#calibration-xai)
- [5. Kazakhstan National Financial Security Alignment](#kazakhstan-impact)
- [6. Portfolio Map — 4 Curated Applied AI Modules](#portfolio)
  - [Module 04 Visual Gallery](#module-04-gallery)
  - [Repository Directory Map &amp; Technology Stack](#repo-structure)
- [7. Reproducibility, Quick Start &amp; Research Roadmap](#quick-start)
  - [Extended Reproduction Runbooks](#extended-runbooks)
  - [Research &amp; Engineering Roadmap](#roadmap)
- [8. Academic References &amp; BibTeX Citation](#references)

</details>

---

<a id="overview"></a>

## 1. Research Mission &amp; Core Challenges

> [!IMPORTANT]
> **Research Mission:** Building **leakage-free, explainable, low-latency financial-crime defense systems** spanning real-time card fraud, multi-bank AML dropper networks, instant mobile P2P transfers, deep linear-time sequence modeling, and autonomous multi-agent investigation workflows — aligned directly with the operational needs of Kazakhstan's banking and FinTech ecosystem.

Public fraud and AML benchmarks frequently inflate scores through hidden look-ahead leakage, deterministic simulator artifacts, or uncalibrated test-set thresholds. GraphGuard v2 treats financial-crime ML as a **strict causal systems engineering** problem:

<table>
  <tr>
    <td width="33%" valign="top">
      <h4>⚠️ 1. Temporal Leakage Trap</h4>
      <p><b>Problem:</b> Standard graph encoders, global scalers, and target-encoded aggregates leak future edges or post-transaction balance drains (<code>newbalanceOrig == 0</code>), producing unrealistically high offline AUC that collapses in production.</p>
      <p><b>Solution:</b> A label-free, strictly past-only (<code>&lt; t</code>) <code>O(N log N)</code> NumPy engine audited by automated future-perturbation gates (<code>atol=0, rtol=0</code>) — with all 4 raw PaySim balance columns deliberately dropped.</p>
    </td>
    <td width="33%" valign="top">
      <h4>📉 2. Threshold Drift Under Shift</h4>
      <p><b>Problem:</b> Static thresholds tuned on validation data breach analyst false-positive SLA budgets (<code>≤ 1.0% FPR</code>) as soon as transaction volume, fraud prevalence, or attack rings shift over time.</p>
      <p><b>Solution:</b> Strictly causal <code>RollingQuantileCalibrator</code> paired with live Population Stability Index (<code>PSI</code>) monitoring — recalibrating alert budgets using <b>zero test labels</b> (e.g., IBM AML FPR <code>2.01% → 0.94%</code>).</p>
    </td>
    <td width="33%" valign="top">
      <h4>🔍 3. Regulatory Black-Box Risk</h4>
      <p><b>Problem:</b> Banking compliance teams and financial regulators cannot freeze citizen accounts or file suspicious-activity reports (SARs) without faithful, human-auditable reason codes.</p>
      <p><b>Solution:</b> Formal <code>TreeSHAP</code> feature-family attribution plus empirical <b>top-100 alert deletion fidelity</b> verification — confirming causal graph history drives <b>77.1%</b> of signal on multi-bank AML.</p>
    </td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/divider-light.svg" />
    <img alt="" src="assets/readme/divider-light.svg" width="100%" />
  </picture>
</p>

<a id="architecture"></a>

## 2. End-to-End Architecture &amp; Formal Invariants

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/architecture-light.svg" />
    <img alt="End-to-End GraphGuard v2 6-Stage Causal Pipeline: DuckDB + Parquet Lakehouse, Strictly Causal Engine, Automated Causality Gate, Hybrid GBDT and GNN Model Stack, Calibration and TreeSHAP XAI, BI Risk Ops and Agentic Triage" src="assets/readme/architecture-light.svg" width="100%" />
  </picture>
</p>

<a id="engineering-guarantees"></a>

### Engineering Guarantees Matrix

| Guarantee | Core Implementation | Verification Proof / Telemetry |
| :--- | :--- | :--- |
| **Strict Temporal Causality (`< t`)** | `causal_engine.py` computes entity counts, `1h/24h/7d` velocity windows, burst ratios, directed flow imbalance, reciprocity flags, and 2-hop counterparty degree using strictly prior events and **zero fraud labels**. | `verify_strict_causality()` perturbs all rows `≥ cut` and asserts bitwise equality (`atol=0, rtol=0`) across `21/21` `pytest` checks. |
| **Collision-Free High-Cardinality Scaling** | Vectorized `np.lexsort` and exact-verified `SplitMix64` pair lookups in `O(N log N)` NumPy group primitives — zero hash-collision drift on millions of accounts. | **Sparkov `1.85M` in `1.31s` (`1.42M rows/s`)** · **IEEE-CIS `590k` in `0.55s` (`1.08M rows/s`)** · **PaySim `6.36M` / `9.07M` accounts in `32.57s` (`195k rows/s`)**. |
| **Pure-PyTorch Directed Causal GNNs** | `CausalGraphSAGE` (Hamilton et al., 2017) and `CausalGATv2` (Brody et al., 2022) enforce `time[src] ≤ time[dst]` message filtering with focal loss and penultimate embedding export. | Evaluated on real directed Bitcoin graph (`Elliptic`: `203,769` nodes, `234,355` edges) inside a **Hybrid GNN + GBDT Stacking** ensemble. |
| **Devil's-Advocate Anti-Leakage Controls** | PaySim drops all 4 deterministic balance-drain columns; IEEE-CIS isolates unseen-card cold-start transactions; Elliptic enforces Weber et al. (2019) chronological splits (`1–30 / 31–34 / 35–49`). | Explicit **3-tier data-origin separation** (*Real-World* vs. *Public Simulators* vs. *Controlled Drift Lab*) + post-shutdown audit (`steps 43–49`). |
| **Operational Calibration &amp; XAI** | Compares frozen Validation FPR thresholds (`1.0%` &amp; `0.5%`) against strictly causal `RollingQuantileCalibrator`, `PSI` score drift tracking, paired bootstrap CIs (`B=300`), and `TreeSHAP` deletion fidelity. | All **54 primary benchmark rows** + 9 Drift Lab runs persisted in [`benchmark_results_v2.json`](01_graphguard_causal_aml_engine/evidence/benchmark_results_v2.json). |

<a id="architecture-blueprints"></a>

<details>
<summary><b>🔬 Deep Dive — Layered Mermaid Diagram &amp; Formal Mathematical Foundations</b></summary>

#### Layered System Flow (High-Contrast Dual-Mode Mermaid)

```mermaid
flowchart TB
    subgraph L1["1 · Lakehouse & Ingestion Layer"]
        A1["Real-World Financial Data<br/>Elliptic 203K (+234K edges) · IEEE-CIS 590K"]
        A2["Large-Scale Public Simulators<br/>Sparkov 1.85M · IBM AML 5.08M · PaySim 6.36M"]
    end

    subgraph L2["2 · Strictly Causal Feature Engine (&lt; t)"]
        B1["DuckDB + Sorted Parquet Views<br/>(14.09M lakehouse rows · 0 null timestamps)"]
        B2["O(N log N) NumPy + SplitMix64<br/>1h/24h/7d Velocity · 2-Hop · Directed Flow"]
        B3{"Causality Gate<br/>verify_strict_causality()<br/>atol = 0 · rtol = 0"}
    end

    subgraph L3["3 · Hybrid Modeling Stack"]
        C1["GBDT Suite<br/>LightGBM · XGBoost · CatBoost"]
        C2["Pure-PyTorch Directed GNNs<br/>CausalGraphSAGE · CausalGATv2 · ResMLP"]
        C3["Val-Only Convex Ensemble<br/>&amp; Hybrid GNN+GBDT Stacking"]
    end

    subgraph L4["4 · Governance, XAI &amp; Agentic Ops"]
        D1["Drift Control<br/>RollingQuantileCalibrator + PSI"]
        D2["Regulatory XAI<br/>TreeSHAP + Top-100 Deletion Fidelity"]
        D3["BI Risk Ops &amp; Agents<br/>CFPB 462K (TMDL) · Mamba SSM · ReAct / BDI"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2
    B2 --> B3
    B3 -->|PASS| C1
    B3 -->|PASS| C2
    C1 --> C3
    C2 --> C3
    C3 --> D1
    C3 --> D2
    D1 --> D3
    D2 --> D3

    classDef lake fill:#0369A1,stroke:#0284C7,color:#FFFFFF,stroke-width:1.5px;
    classDef causal fill:#0F766E,stroke:#14B8A6,color:#FFFFFF,stroke-width:1.5px;
    classDef gate fill:#047857,stroke:#10B981,color:#FFFFFF,stroke-width:2px;
    classDef model fill:#4338CA,stroke:#6366F1,color:#FFFFFF,stroke-width:1.5px;
    classDef gov fill:#B45309,stroke:#F59E0B,color:#FFFFFF,stroke-width:1.5px;

    class A1,A2,B1 lake;
    class B2 causal;
    class B3 gate;
    class C1,C2,C3 model;
    class D1,D2,D3 gov;
```

#### Formal Mathematical Invariants

1. **Strict Temporal Causality &amp; Future-Perturbation Invariance:**  
   For every transaction $e_i = (u_i, v_i, t_i, \mathbf{z}_i)$ ordered chronologically, causal features depend solely on past unlabeled events:

   ```math
   \mathbf{x}_i^{\text{causal}} = \Phi\!\left(\{(u_j, v_j, t_j, \mathbf{z}_j) : t_j < t_i\}\right), \qquad \left\|\Phi(\mathcal{E})_{< t^*} - \Phi\!\left(\mathcal{E}_{< t^*} \cup \widetilde{\mathcal{E}}_{\ge t^*}\right)_{< t^*}\right\|_{\infty} = 0
   ```

2. **Causal Directed Message Passing (GraphSAGE / GATv2):**  
   In explicit directed transaction graphs, neighbor aggregation filters strictly backward in time to prevent acausal reverse leakage:

   ```math
   \mathcal{N}_{\text{causal}}(v) = \left\{\, u \in \mathcal{N}_{\text{in}}(v) \;:\; t_u \le t_v \,\right\}
   ```

3. **Zero-Label Rolling Quantile Alert-Budget Calibration:**  
   To preserve an operational false-positive budget $\alpha \in \{0.5\%, 1.0\%\}$ under non-stationary drift without accessing test labels, the dynamic threshold tracks the sliding causal window of prior unlabeled scores:

   ```math
   \tau_t = Q_{1 - \alpha}\!\left(\{\, s_{t-W},\, s_{t-W+1},\, \dots,\, s_{t-1} \,\}\right)
   ```

</details>

<p align="right"><sub><a href="#readme-top">Back to top ↑</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/divider-light.svg" />
    <img alt="" src="assets/readme/divider-light.svg" width="100%" />
  </picture>
</p>

<a id="benchmarks"></a>

## 3. Cross-Dataset Benchmark Results (14.16M Events)

Every dataset is strictly separated by **data origin** (*Real-World Financial Data* vs. *Large-Scale Public Simulators* vs. *Controlled Drift Lab*), split **chronologically**, and audited against common benchmark leakage traps.

### Visual Overview

<p align="center">
  <img src="assets/graphguard_cross_dataset_ap.png" alt="GraphGuard v2 Cross-Dataset Fraud and AML Benchmark — Test Average Precision (PR-AUC) across 14.16M events" width="100%" />
  <br/><sub><b>Figure 1.</b> Chronological Test Average Precision (PR-AUC) comparing Tabular / Local LightGBM baselines against GraphGuard v2 strictly causal graph ensembles across Tier 1 (real-world) and Tier 2 (large-scale simulator) benchmarks.</sub>
</p>

### Verified 6-Benchmark Matrix

| Tier &amp; Benchmark | Domain &amp; Graph Modality | Total Events | Baseline *(Local / Tab LGBM)* | GraphGuard v2 Ensemble *(Best Single)* | Operational Impact &amp; Verification |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Tier 1 · Elliptic** *(Real-World)* | Explicit directed Bitcoin illicit graph (`234,355` real edges, steps `1–30 / 31–34 / 35–49`) | **203,769** *(46,564 labeled)* | AP `0.7731`<br/>AUC `0.9226` | **Hybrid Ens `0.7838`**<br/>*(CatBoost `0.7981`, GraphSAGE `0.5997`, GATv2 `0.5336`)* | Bootstrap 95% CI vs. local: **`[+0.004, +0.018]`**<br/>TreeSHAP fidelity gap: **`+0.586`** |
| **Tier 1 · IEEE-CIS** *(Real-World)* | Heterogeneous card–address–device–email e-commerce *(Vesta Corp.)* | **590,540** *(3.50% fraud)* | AP `0.4894`<br/>AUC `0.8929` | **Ens `0.4910`**<br/>*(Rec@0.5% `38.6% → 40.4%`, FN `1,892 → 1,839`)* | **Unseen-Card Cold-Start AP:** `0.6384 → 0.6753` (**+5.8%**)<br/>FE: **`0.55s`** (`1.08M rows/s`) |
| **Tier 2 · Sparkov** *(Simulator)* | Retail card–merchant spatio-temporal bipartite graph (`999` cards, `693` merchants) | **1,852,394** *(0.52% fraud)* | AP `0.7678`<br/>AUC `0.9921` | **Ens `0.9584`**<br/>*(XGB `0.9576`, CatBoost `0.9509`)* | **+24.8% rel AP** · FN@0.5%: **`328 → 54` (-84%)**<br/>CI: **`[+0.151, +0.209]`** · FE: **`1.31s`** (`1.42M/s`) |
| **Tier 2 · IBM AML HI-Small** *(Simulator)* | Multi-bank directed account-to-account AML multigraph (`directed=True`) | **5,078,345** *(0.10% illicit)* | AP `0.1449`<br/>AUC `0.9102` | **Ens `0.7607`**<br/>*(CatBoost `0.7610`, XGB `0.6648`)* | **5.25x AP lift** · FN@0.5%: **`730 → 174` (-76%)**<br/>CI: **`[+0.542, +0.620]`** · FE: `154.94s` |
| **Tier 2 · PaySim P2P** *(Simulator)* | Mobile-money P2P transfers (**all 4 raw balance-drain columns DROPPED**) | **6,362,620** *(0.13% fraud)* | AP `0.3789`<br/>AUC `0.9373` | **Ens `0.4043`**<br/>*(XGB `0.4577`, Rec@1% `55.5% → 72.4%`)* | Anti-leakage balance-free protocol<br/>FE: **`32.57s`** (`195,359 rows/s`, `9.07M` accounts) |
| **Tier 3 · Controlled Drift Lab** *(3-seed)* | Synthetic bipartite device-sharing ring under `+20%` late-period shift | **72,000** *(3 × 24k)* | Tab LR AP `0.0584` | **Graph LR AP `0.0827`**<br/>*(+41.6% rel · Graph LGBM `0.0710`)* | Static FPR `1.89%` → **Rolling FPR `1.03%`**<br/>*(Zero test labels used!)* |

<a id="methodology-statement"></a>

> [!NOTE]
> **Honest Methodology &amp; Zero-Overclaiming Statement**
> - **Tier 1 (`Elliptic`, `IEEE-CIS`)** contains real-world anonymized financial transactions. On `IEEE-CIS`, Vesta's raw `C`/`D` count baselines are already strong, so overall AP lift is modest (`+0.3%`, 95% CI `[-0.005, +0.007]` spans zero), whereas cold-start **unseen cards** gain **`+5.8%`**. On `PaySim`, ensemble CI `[-0.010, +0.047]` also spans zero while single `XGBoost` hits `0.4577` (`+20.8%` over baseline LGBM).
> - **Tier 2 (`Sparkov`, `IBM AML HI-Small`, `PaySim`)** are large-scale realistic public *simulators* — not private bank logs. On `PaySim`, we deliberately drop `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest` to prevent the trivial zero-balance drain artifact common in public notebooks.
> - All **54 primary model rows**, 9 Drift Lab seed evaluations, and exact confidence intervals are persisted in [`01_graphguard_causal_aml_engine/evidence/benchmark_results_v2.json`](01_graphguard_causal_aml_engine/evidence/benchmark_results_v2.json).

<a id="ablation-breakdown"></a>

<details>
<summary><b>📊 Full 54-Row Multi-Model Ablation Breakdown (Elliptic · IEEE-CIS · Sparkov · IBM AML · PaySim)</b></summary>

#### Elliptic Bitcoin Graph (`203,769` nodes · `234,355` directed edges)

| Model | Test AP | ROC-AUC | Rec@0.5% | FN@0.5% | Static → Rolling FPR@1% | Score PSI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_logistic_local_93d` | `0.2179` | `0.8477` | `2.5%` | `1056` | `4.59%` → `1.75%` | `0.123` |
| `baseline_lgbm_local_93d` | `0.7731` | `0.9226` | `67.8%` | `349` | `2.03%` → `0.28%` | `0.305` |
| `gbdt_lgbm_graph_165d` | `0.7884` | `0.9284` | `72.3%` | `300` | `2.66%` → `0.31%` | `0.185` |
| `gbdt_xgboost_graph_165d` | `0.7767` | `0.9087` | `72.2%` | `301` | `2.53%` → `0.21%` | `0.233` |
| **`gbdt_catboost_graph_165d`** | **`0.7981`** | **`0.9340`** | **`72.8%`** | **`295`** | `1.32%` → `0.32%` | `0.136` |
| `neural_resmlp_165d` | `0.5382` | `0.8662` | `21.7%` | `848` | `0.78%` → `0.23%` | `0.088` |
| `gnn_causal_graphsage` | `0.5997` | `0.8792` | `34.6%` | `708` | `0.65%` → `0.14%` | `0.134` |
| `gnn_causal_gatv2` | `0.5336` | `0.8758` | `37.6%` | `676` | `2.00%` → `0.21%` | `0.197` |
| `hybrid_gnn_lgbm` | `0.7857` | `0.9278` | `69.1%` | `335` | `1.79%` → `0.22%` | `0.142` |
| **`graphguard_hybrid_ensemble`** | **`0.7838`** | `0.9241` | `69.6%` | `329` | `1.71%` → `0.24%` | `0.133` |

#### IEEE-CIS E-Commerce (`590,540` real transactions)

| Model | Test AP | ROC-AUC | Rec@0.5% | FN@0.5% | Static → Rolling FPR@1% | Score PSI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_logistic_tab` | `0.1890` | `0.7672` | `6.8%` | `2872` | `0.52%` → `0.75%` | `0.004` |
| `baseline_hgb_tab` | `0.4728` | `0.8857` | `38.3%` | `1901` | `1.68%` → `0.22%` | `0.006` |
| `baseline_lgbm_tab` | `0.4894` | `0.8929` | `38.6%` | `1892` | `1.43%` → `0.23%` | `0.006` |
| `baseline_xgb_tab` | **`0.4965`** | `0.8918` | `38.6%` | `1893` | `1.32%` → `0.22%` | `0.006` |
| `baseline_cat_tab` | `0.4663` | `0.8784` | `37.2%` | `1937` | `1.32%` → `0.28%` | `0.009` |
| `graphguard_logistic` | `0.2190` | `0.7760` | `10.4%` | `2761` | `0.97%` → `0.68%` | `0.005` |
| `graphguard_hgb` | `0.4775` | `0.8849` | `39.9%` | `1853` | `1.59%` → `0.24%` | `0.010` |
| `graphguard_lgbm` | `0.4828` | `0.8851` | `39.9%` | `1852` | `1.60%` → `0.23%` | `0.016` |
| `graphguard_xgb` | `0.4853` | `0.8865` | `40.0%` | `1851` | `1.53%` → `0.24%` | `0.020` |
| `graphguard_cat` | `0.4485` | `0.8687` | `39.4%` | `1868` | `1.77%` → `0.31%` | `0.021` |
| **`graphguard_ensemble`** | `0.4910` | `0.8893` | **`40.4%`** | **`1839`** | `1.60%` → `0.22%` | `0.020` |

#### Sparkov Retail Card Fraud (`1,852,394` transactions)

| Model | Test AP | ROC-AUC | Rec@0.5% | FN@0.5% | Static → Rolling FPR@1% | Score PSI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_logistic_tab` | `0.3274` | `0.8974` | `46.3%` | `1151` | `1.02%` → `1.02%` | `0.000` |
| `baseline_hgb_tab` | `0.7806` | `0.9915` | `85.0%` | `321` | `0.98%` → `0.83%` | `0.000` |
| `baseline_lgbm_tab` | `0.7678` | `0.9921` | `84.7%` | `328` | `0.99%` → `0.82%` | `0.000` |
| `baseline_xgb_tab` | `0.7895` | `0.9956` | `86.0%` | `301` | `0.97%` → `0.87%` | `0.000` |
| `baseline_cat_tab` | `0.7822` | `0.9937` | `85.0%` | `322` | `0.97%` → `0.85%` | `0.000` |
| `graphguard_logistic` | `0.5596` | `0.9578` | `70.6%` | `631` | `1.04%` → `0.97%` | `0.000` |
| `graphguard_hgb` | `0.1393` | `0.8952` | `53.5%` | `998` | `1.59%` → `0.95%` | `0.089` |
| `graphguard_lgbm` | `0.9239` | `0.9970` | `96.3%` | `79` | `1.64%` → `0.89%` | `0.022` |
| `graphguard_xgb` | `0.9576` | **`0.9986`** | **`97.8%`** | **`47`** | `0.94%` → `0.72%` | `0.077` |
| `graphguard_cat` | `0.9509` | `0.9978` | `96.5%` | `75` | `0.90%` → `0.73%` | `0.022` |
| **`graphguard_ensemble`** | **`0.9584`** | `0.9982` | `97.5%` | `54` | `1.03%` → `0.78%` | `0.012` |

#### IBM AML HI-Small Multi-Bank Graph (`5,078,345` transactions)

| Model | Test AP | ROC-AUC | Rec@0.5% | FN@0.5% | Static → Rolling FPR@1% | Score PSI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_logistic_tab` | `0.0085` | `0.8365` | `1.4%` | `1539` | `0.32%` → `1.03%` | `0.064` |
| `baseline_hgb_tab` | `0.1278` | `0.8984` | `51.0%` | `765` | `2.22%` → `1.27%` | `0.023` |
| `baseline_lgbm_tab` | `0.1449` | `0.9102` | `53.2%` | `730` | `1.73%` → `1.31%` | `0.002` |
| `baseline_xgb_tab` | `0.1990` | `0.9527` | `61.4%` | `603` | `2.30%` → `0.99%` | `0.024` |
| `baseline_cat_tab` | `0.0706` | `0.9290` | `17.7%` | `1285` | `0.19%` → `1.66%` | `0.131` |
| `graphguard_logistic` | `0.2913` | `0.9773` | `62.0%` | `593` | `0.41%` → `0.97%` | `0.262` |
| `graphguard_hgb` | `0.1418` | `0.8576` | `72.1%` | `436` | `2.35%` → `2.17%` | `0.130` |
| `graphguard_lgbm` | `0.5988` | `0.9436` | `72.1%` | `436` | `1.19%` → `2.98%` | `0.002` |
| `graphguard_xgb` | `0.6648` | `0.9829` | `80.1%` | `311` | `2.71%` → `0.96%` | `0.066` |
| **`graphguard_cat`** | **`0.7610`** | `0.9901` | `88.1%` | `186` | `1.50%` → `0.95%` | `0.025` |
| **`graphguard_ensemble`** | `0.7607` | **`0.9908`** | **`88.9%`** | **`174`** | `2.01%` → `0.94%` | `0.056` |

#### PaySim Mobile Money P2P — Balance-Leakage-Free Protocol (`6,362,620` transactions)

| Model | Test AP | ROC-AUC | Rec@0.5% | FN@0.5% | Static → Rolling FPR@1% | Score PSI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_logistic_tab` | `0.0794` | `0.8845` | `10.9%` | `3570` | `0.39%` → `0.96%` | `0.076` |
| `baseline_hgb_tab` | `0.1608` | `0.8855` | `47.5%` | `2103` | `1.57%` → `1.97%` | `0.020` |
| `baseline_lgbm_tab` | `0.3789` | `0.9373` | `50.9%` | `1967` | `1.75%` → `1.32%` | `0.015` |
| `baseline_xgb_tab` | `0.2225` | `0.9488` | `53.8%` | `1853` | `2.03%` → `1.61%` | `0.053` |
| `baseline_cat_tab` | `0.0070` | `0.6476` | `0.0%` | `4008` | `0.00%` → `77.95%` | `0.034` |
| `graphguard_logistic` | `0.2425` | `0.9091` | `33.4%` | `2669` | `0.81%` → `0.98%` | `0.027` |
| `graphguard_hgb` | `0.1332` | `0.7698` | `40.4%` | `2387` | `1.32%` → `1.49%` | `0.064` |
| `graphguard_lgbm` | `0.1874` | `0.9340` | `49.8%` | `2012` | `0.70%` → `1.52%` | `0.011` |
| **`graphguard_xgb`** | **`0.4577`** | **`0.9696`** | `59.9%` | `1608` | `0.92%` → `1.11%` | `0.034` |
| `graphguard_cat` | `0.3568` | `0.9561` | `59.2%` | `1635` | `2.00%` → `1.27%` | `0.079` |
| **`graphguard_ensemble`** | `0.4043` | `0.9623` | **`60.0%`** | **`1605`** | `2.02%` → `1.16%` | `0.039` |

<sub>*Note: `baseline_cat_tab` on PaySim collapsed without balance or graph features (degenerate validation score distribution causing rolling quantile expansion). GraphGuard's causal features completely stabilize CatBoost (`0.0070 → 0.3568` AP).*</sub>

</details>

<a id="audit-telemetry"></a>

<details>
<summary><b>🧪 Deep Dive — Subgroup Audits, Paired Bootstrap 95% CIs &amp; Throughput Telemetry</b></summary>

#### Paired Bootstrap 95% Confidence Intervals (`B=300`, Δ Test AP vs. Local/Tabular LGBM)

| Benchmark | Comparison | Mean Δ AP | 95% CI Lower | 95% CI Upper | Statistically Clear? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Elliptic** | Hybrid Ens vs. Local LGBM (`93d`) | `+0.0106` | `+0.0035` | `+0.0184` | ✅ Yes |
| **IEEE-CIS** | GraphGuard Ens vs. Tab LGBM | `+0.0016` | `-0.0055` | `+0.0070` | ⚪ Spans 0 *(see Cold-Start)* |
| **Sparkov** | GraphGuard Ens vs. Tab LGBM | `+0.1784` | `+0.1511` | `+0.2088` | ✅ Yes |
| **IBM AML HI-Small** | GraphGuard Ens vs. Tab LGBM | `+0.5834` | `+0.5423` | `+0.6195` | ✅ Yes |
| **PaySim P2P** | GraphGuard Ens vs. Tab LGBM | `+0.0187` | `-0.0100` | `+0.0467` | ⚪ Spans 0 *(XGB `0.4577`)* |

#### Specialized Hard-Regime Audits

- **Elliptic Post-Shutdown Audit (`steps 43–49`, Dark-Market Collapse):** `6,687` labeled nodes (`169` illicit). **Hybrid Ensemble AP `0.0358`** outperforms **CausalGATv2 `0.0341`** and **Local LightGBM `0.0328`** under severe concept shift.
- **IEEE-CIS Unseen-Card Cold-Start Subgroup:** `1,210` test transactions (`46` frauds) on cards absent from training. **GraphGuard Ens AP `0.6753`** vs. **Tabular LGBM `0.6384`** (**`+5.8%` relative lift**; seen-card baseline `0.4872 → 0.4882`).

#### Causal Feature Engineering Throughput (`O(N log N)` NumPy + `SplitMix64`)

| Benchmark | Rows Processed | Causal FE Time | FE Throughput | Full Suite Runtime |
| :--- | ---: | ---: | ---: | ---: |
| **Sparkov** | `1,852,394` | `1.31 s` | **`1,417,914 rows/s`** | `147.10 s` |
| **IEEE-CIS** | `590,540` | `0.55 s` | **`1,077,782 rows/s`** | `106.52 s` |
| **PaySim P2P** | `6,362,620` | `32.57 s` | **`195,359 rows/s`** | `247.90 s` |
| **IBM AML HI-Small** | `5,078,345` | `154.94 s` | `32,776 rows/s` | `391.65 s` |
| **Elliptic** *(precomputed graph)* | `203,769` | — | — | `128.50 s` |
| **Controlled Drift Lab** *(3 seeds)* | `72,000` | — | — | `2.07 s` |

</details>

<p align="right"><sub><a href="#readme-top">Back to top ↑</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/divider-light.svg" />
    <img alt="" src="assets/readme/divider-light.svg" width="100%" />
  </picture>
</p>

<a id="calibration-xai"></a>

## 4. Drift Calibration &amp; Regulatory Explainability (XAI)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/graphguard_drift_calibration.png" alt="Operational Guardrail Audit: Static Frozen Threshold vs. Causal Rolling Quantile Calibration"/>
      <br/><sub><b>Figure 2.</b> Replacing static frozen thresholds with strictly causal <code>RollingQuantileCalibrator</code> pulls drifting FPR back toward the <code>1.0%</code> operational SLA budget using <b>zero test labels</b> (Drift Lab <code>1.89% → 1.03%</code>, IBM AML <code>2.01% → 0.94%</code>, Sparkov <code>1.03% → 0.78%</code>, PaySim <code>2.02% → 1.16%</code>).</sub>
    </td>
    <td width="50%" valign="top">
      <img src="assets/graphguard_treeshap_groups.png" alt="TreeSHAP Attribution by Feature Family and Top-100 Alert Deletion Fidelity"/>
      <br/><sub><b>Figure 3.</b> Formal <code>TreeSHAP</code> attribution proves causal graph histories carry <b>77.1%</b> of model signal on multi-bank AML (<code>IBM AML</code>: 61.5% entity history + 10.6% 2-hop/directed flow + 5.1% velocity) and <b>57.6%</b> on <code>Sparkov</code>, with positive deletion fidelity across top-100 alerts.</sub>
    </td>
  </tr>
</table>

### TreeSHAP Attribution &amp; Top-100 Alert Deletion Fidelity

| Benchmark | Raw / Local Tabular | Entity &amp; 1-Hop History | Velocity (`1h/24h/7d`) | 2-Hop &amp; Directed Flow | Top-3 Deleted Drop | Random-3 Drop | Fidelity Gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Elliptic** *(Real Graph)* | `72.8%` | `27.2%` *(1-hop agg)* | — | — | `0.591` | `0.005` | **`+0.586`** |
| **IEEE-CIS** *(Real E-Comm)* | `72.7%` | `19.6%` | `4.8%` | `2.9%` | `0.370` | `0.033` | **`+0.336`** |
| **Sparkov** *(Cards)* | `42.4%` | `31.9%` | **`24.2%`** | `1.5%` | `0.178` | `0.028` | **`+0.150`** |
| **IBM AML HI-Small** | `22.9%` | **`61.5%`** | `5.1%` | **`10.6%`** | `0.006` | `-0.048` | **`+0.054`** |
| **PaySim P2P** *(No Bal.)* | `70.0%` | `29.2%` | `0.7%` | `0.0%` | `0.001` | `-0.004` | **`+0.005`** |

<p align="right"><sub><a href="#readme-top">Back to top ↑</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/divider-light.svg" />
    <img alt="" src="assets/readme/divider-light.svg" width="100%" />
  </picture>
</p>

<a id="kazakhstan-impact"></a>

## 5. Kazakhstan National Financial Security Alignment

Each module maps directly to high-priority financial-crime defense challenges in Kazakhstan's digital banking ecosystem *(full literature review in [`ACADEMIC_LITERATURE_AND_KAZAKHSTAN_IMPACT.md`](01_graphguard_causal_aml_engine/docs/ACADEMIC_LITERATURE_AND_KAZAKHSTAN_IMPACT.md))*:

| Pillar | National Context (Kazakhstan) | Portfolio Benchmark &amp; Capability |
| :--- | :--- | :--- |
| **🛡️ Inter-Bank Anti-Fraud** | NBK Anti-Fraud Center (*Антифрод-центр НБРК*) | Real-time card &amp; e-commerce scoring under strict `≤ 1.0% / 0.5%` FPR budgets (**IEEE-CIS**, **Sparkov**) |
| **🕸️ AML &amp; Dropper Networks** | Financial Monitoring Agency (*АФМ РК / AFMRK*) | Multi-bank directed account graphs, fan-in/fan-out layering &amp; reciprocity motifs (**IBM AML `5.08M`**) |
| **⚡ Instant Mobile P2P** | Kaspi / Halyk-scale high-velocity P2P transfers | Leakage-free directed transfer graphs across **`9.07M` unique accounts** (**PaySim `6.36M`**) |
| **🪙 Virtual Asset Compliance** | AIFC crypto-to-fiat gateways &amp; FATF Travel Rule | Real-world blockchain illicit-transaction detection &amp; post-shutdown audit (**Elliptic `203k`**) |
| **📊 Risk Governance &amp; Ops** | Banking executive reporting &amp; auditability | Star-schema BI monitoring (**CFPB `462k`**) + **TreeSHAP** reason codes + **Multi-Agent** alert triage |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/divider-light.svg" />
    <img alt="" src="assets/readme/divider-light.svg" width="100%" />
  </picture>
</p>

<a id="portfolio"></a>

## 6. Portfolio Map — 4 Curated Applied AI Modules

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>01 · GraphGuard Causal AML Engine</h3>
      <p><b>Focus:</b> Fraud Detection · AML · Graph ML · Deep Learning<br/>
      <b>Path:</b> <a href="01_graphguard_causal_aml_engine/"><code>01_graphguard_causal_aml_engine/</code></a></p>
      <ul>
        <li>Modular Python package (<code>duckdb</code>, <code>polars</code>, <code>lightgbm</code>, <code>xgboost</code>, <code>catboost</code>, pure-PyTorch <code>CausalGraphSAGE</code> &amp; <code>CausalGATv2</code>, <code>shap</code>).</li>
        <li><b>21/21</b> automated causality, calibration, GNN &amp; TreeSHAP unit tests.</li>
        <li>Verified 6-benchmark evidence JSON (<code>14.16M</code> events) + 11-slide defense deck (<code>v1_baseline_poc/GraphGuard_Final_Presentation.pdf</code>).</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>02 · US Banking &amp; FinTech Risk Monitor</h3>
      <p><b>Focus:</b> Financial Risk BI · Data Engineering · SLA Audit<br/>
      <b>Path:</b> <a href="02_banking_fintech_risk_monitor/"><code>02_banking_fintech_risk_monitor/</code></a></p>
      <ul>
        <li>Automated REST API ETL over <b>462,295 real CFPB complaints (2023–2026)</b> across 12 institutions (6 Tier-1 Banks, 4 FinTech/P2P, 2 Credit Bureaus).</li>
        <li>BI-as-Code Power BI Project (<code>.pbip</code> / <b>TMDL Kimball Star Schema</b>, <b>34 DAX measures</b>).</li>
        <li>SLA vs. monetary-relief risk audit + January 2025 Block/Zelle surge investigation (<code>62,386</code> complaints in one month).</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>03 · Deep Learning: Mamba SSM</h3>
      <p><b>Focus:</b> Deep Learning · Linear-Time Sequence Modeling<br/>
      <b>Path:</b> <a href="03_deep_learning_mamba_ssm/"><code>03_deep_learning_mamba_ssm/</code></a></p>
      <ul>
        <li>Research synthesis &amp; technical presentation on <b>Mamba Selective State-Space Models</b> (Gu &amp; Dao, 2023/2024).</li>
        <li>Evaluates input-dependent selection &amp; hardware-aware parallel scans (<code>O(L)</code> vs. Transformer <code>O(L²)</code>) for long-horizon payment event streams.</li>
        <li>Includes <code>Mamba_TSIS_1_Page_Summary.pdf</code> and <code>Mamba_TSIS_Presentation.pdf</code>.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>04 · Intelligent Agent Systems</h3>
      <p><b>Focus:</b> Multi-Agent AI · LLM Reasoning · Swarm Optimization<br/>
      <b>Path:</b> <a href="04_intelligent_agent_systems/"><code>04_intelligent_agent_systems/</code></a></p>
      <ul>
        <li><code>lab01a</code>: Rational &amp; reflex agents (100-trial PEAS evaluation).</li>
        <li><code>lab01b</code>: 5-architecture shootout (<b>450 trials</b>) + <b>ReAct LLM agent</b> with 3 concrete failure modes.</li>
        <li><code>lab02</code>: <b>PSO &amp; Reynolds Boids</b> swarm intelligence (30-trial sensitivity benchmarks).</li>
        <li><code>bdi_multiagent_architecture</code>: Formal <b>BDI</b> role coordination &amp; defense PDF.</li>
      </ul>
    </td>
  </tr>
</table>

<a id="module-04-gallery"></a>

<details>
<summary><b>🖼️ Module 04 Visual Gallery — Multi-Agent Shootout &amp; Swarm Convergence Plots</b></summary>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="04_intelligent_agent_systems/lab01b_react_reasoning_agents/figures/benchmark_steps_by_grid.png" alt="Lab 01b 5-architecture benchmark steps and completion across 5x5, 10x10, and 15x15 grids"/>
      <br/><sub><b>Lab 01b (450 Trials).</b> Mean steps and % cleaned across <code>5×5</code>, <code>10×10</code>, and <code>15×15</code> grids (15% walls). Goal/Utility/Model-Based agents hit <b>100% completion</b> while memoryless baselines drop to 0%.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="04_intelligent_agent_systems/lab02_swarm_intelligence/figures/pso_convergence_comparison.png" alt="Lab 02 PSO Swarm Intelligence vs. Random Search convergence curves on Sphere and Rastrigin functions"/>
      <br/><sub><b>Lab 02 (30 Monte Carlo Trials).</b> PSO achieves <code>4.38e-12</code> mean best fitness on Sphere 2D vs. <code>1.08e-02</code> Random Search — a <b>10-order-of-magnitude</b> gain under identical <code>3,030</code>-evaluation budgets.</sub>
    </td>
  </tr>
</table>

</details>

<a id="repo-structure"></a>

<details>
<summary><b>🗂️ Repository Structure Tree &amp; Full-Stack Technology Matrix</b></summary>

```text
graphguard-aml-ai-research/
├── README.md                                  # Dual-theme showcase, benchmarks, audits & citation
├── LICENSE                                    # MIT License (Copyright 2026 Namazbek Bekzhanov)
├── assets/
│   ├── graphguard_cross_dataset_ap.png        # Fig 1: Cross-dataset PR-AUC benchmark
│   ├── graphguard_drift_calibration.png       # Fig 2: Static vs. Rolling Quantile FPR SLA audit
│   ├── graphguard_treeshap_groups.png         # Fig 3: TreeSHAP attribution & deletion fidelity
│   └── readme/                                # 10 bespoke dark/light self-contained animated SVGs
│       ├── hero-{dark,light}.svg
│       ├── kpi-strip-{dark,light}.svg
│       ├── architecture-{dark,light}.svg
│       ├── divider-{dark,light}.svg
│       └── footer-{dark,light}.svg
├── 01_graphguard_causal_aml_engine/           # Core research engine (GraphGuard v2)
│   ├── pyproject.toml
│   ├── src/graphguard/                        # data, features, verification, models, calibration, explain, eval
│   ├── tests/                                 # 21 pytest checks (causality, calibration, GNN, TreeSHAP)
│   ├── scripts/generate_charts.py             # Regenerates the 3 publication-grade matplotlib figures
│   ├── evidence/                              # lakehouse_registry.json & benchmark_results_v2.json
│   ├── docs/ACADEMIC_LITERATURE_AND_KAZAKHSTAN_IMPACT.md
│   └── v1_baseline_poc/                       # Original 72k PoC, Sparkov script & 11-slide defense PDF
├── 02_banking_fintech_risk_monitor/           # 462,295 CFPB complaints · BI-as-Code (.pbip / TMDL / 34 DAX)
│   ├── src/                                   # fetch_cfpb_data.py, profile_cfpb_stats.py, build_cfpb_endterm_pbip.py
│   ├── powerbi_project/                       # SemanticModel (TMDL) + Report (PBIR)
│   └── docs/ENDTERM_FULL_EXPLANATION.md
├── 03_deep_learning_mamba_ssm/                # Mamba Selective SSM 1-page summary & presentation PDFs
└── 04_intelligent_agent_systems/              # 4 labs: Rational, ReAct LLM, PSO/Boids Swarm & BDI MAS
```

| Layer | Technologies | Role in Portfolio |
| :--- | :--- | :--- |
| **Lakehouse &amp; ETL** | `DuckDB`, `Polars`, `Parquet`, CFPB REST API | Chronologically sorted analytical views (`14.09M` rows + `462k` complaints) |
| **Causal Feature Kernels** | `Python 3.12`, `NumPy` (`lexsort`, `SplitMix64`) | Collision-free `O(N log N)` velocity, 2-hop &amp; directed-flow features (`< t`) |
| **Modeling &amp; Graph AI** | `LightGBM`, `XGBoost`, `CatBoost`, `PyTorch` | GBDT suite + pure-PyTorch `CausalGraphSAGE`, `CausalGATv2`, `TabularResMLP` |
| **Calibration, XAI &amp; BI** | `TreeSHAP`, `RollingQuantileCalibrator`, `PSI`, `Power BI` (`TMDL`/`DAX`) | Zero-label SLA control, deletion fidelity &amp; Kimball Star Schema governance |
| **Verification &amp; Research** | `pytest`, `matplotlib`, `Mamba SSM`, `ReAct`, `PSO`/`Boids`, `BDI` | Bitwise causality tests (`atol=0`), publication visuals &amp; multi-agent triage |

</details>

<p align="right"><sub><a href="#readme-top">Back to top ↑</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/divider-light.svg" />
    <img alt="" src="assets/readme/divider-light.svg" width="100%" />
  </picture>
</p>

<a id="quick-start"></a>

## 7. Reproducibility, Quick Start &amp; Research Roadmap

```bash
# 1. Clone the portfolio repository
git clone https://github.com/mrnamazbek/graphguard-aml-ai-research.git
cd graphguard-aml-ai-research/01_graphguard_causal_aml_engine

# 2. Install isolated environment & run strict causality/calibration/GNN/XAI test suite
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest matplotlib
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q
# Expected: 21 passed

# 3. Launch instant 1-second visual terminal dashboards (uses saved verified evidence)
cd v1_baseline_poc
python3 demo_visual.py --saved
python3 demo_visual.py --sparkov
```

> [!TIP]
> **Zero-Download Reviewer Walkthrough:** You can run the `21/21` `pytest` causality &amp; calibration test suite and both `demo_visual.py` terminal dashboards immediately after cloning — no Kaggle download or GPU required.

<a id="extended-runbooks"></a>

<details>
<summary><b>⚙️ Extended Runbooks — Charts, Full Kaggle Lakehouse, CFPB &amp; Agent Labs</b></summary>

```bash
# Regenerate all 3 publication-grade figures in assets/ from saved benchmark_results_v2.json
cd 01_graphguard_causal_aml_engine
python3 scripts/generate_charts.py

# Ingest full public datasets from Kaggle API (~1.6 GB Parquet) into DuckDB (requires ~/.kaggle/kaggle.json)
export GRAPHGUARD_LAKEHOUSE="$HOME/.cache/graphguard_lakehouse"
python3 src/graphguard/data/ingest_lakehouse.py

# Re-run the full 6-benchmark suite (~15 min on Apple Silicon M3)
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u src/graphguard/eval/run_all_benchmarks.py

# Reproduce Module 02 (CFPB Banking & FinTech Risk Monitor)
cd ../02_banking_fintech_risk_monitor
python3 src/fetch_cfpb_data.py
python3 src/profile_cfpb_stats.py

# Reproduce Module 04 (Intelligent Agent Labs)
cd ../04_intelligent_agent_systems/lab01b_react_reasoning_agents && python3 run_lab1b.py
cd ../lab02_swarm_intelligence && python3 swarm_lab2.py
```

</details>

> [!WARNING]
> **Dataset &amp; Credential Hygiene:** Raw multi-hundred-MB CSV/Parquet files and local DuckDB binaries are intentionally excluded via `.gitignore`. Never commit `~/.kaggle/kaggle.json` or `.env` files. Full ingestion instructions are documented in [`01_graphguard_causal_aml_engine/README.md`](01_graphguard_causal_aml_engine/README.md).

<a id="roadmap"></a>

### Research &amp; Engineering Roadmap

- [x] **Strictly causal `O(N log N)` NumPy feature engine** with automated bitwise future-perturbation gates (`atol=0, rtol=0`)
- [x] **6-benchmark, 14.16M-event evaluation** with 3-tier origin separation, DuckDB + Parquet lakehouse, and paired bootstrap 95% CIs
- [x] **Pure-PyTorch directed `CausalGraphSAGE` &amp; `CausalGATv2`** with hybrid GNN+GBDT stacking on Elliptic
- [x] **Zero-label `RollingQuantileCalibrator`**, `PSI` drift audit, and `TreeSHAP` top-100 deletion fidelity
- [x] **Cross-domain portfolio integration:** CFPB BI-as-Code (`462k`), Mamba SSM digest, and 4 Intelligent Agent labs
- [ ] **Streaming Mamba-SSM transaction encoder** replacing fixed velocity summaries on long-horizon P2P histories
- [ ] **Conformal Risk Control (CRC)** finite-sample guarantees integrated with online AML alert-budget queues
- [ ] **Autonomous ReAct / BDI analyst co-pilot** converting `TreeSHAP` reason codes into structured SAR investigation drafts
- [ ] **Temporal GNN scaling** (`TGN` / `Multi-GNN`) with mini-batch causal neighbor sampling on full multi-bank AML graphs

<p align="right"><sub><a href="#readme-top">Back to top ↑</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/divider-light.svg" />
    <img alt="" src="assets/readme/divider-light.svg" width="100%" />
  </picture>
</p>

<a id="references"></a>

## 8. Academic References &amp; BibTeX Citation

| Category | Authors &amp; Year | Title &amp; Venue |
| :--- | :--- | :--- |
| **Benchmarks** | Weber et al. (2019) | *Anti-Money Laundering in Bitcoin: Experimenting with GCNs for Financial Forensics* (Elliptic), KDD Workshop |
| **Benchmarks** | Lopez-Rojas, Elmir, Axelsson (2016) | *PaySim: A Financial Mobile Money Simulator for Fraud Detection*, EMSS |
| **Benchmarks** | Altman et al. (2023) | *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models* (IBM AMLworld), NeurIPS D&amp;B |
| **Graph ML** | Hamilton, Ying, Leskovec (2017) | *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS |
| **Graph ML** | Brody, Alon, Yahav (2022) | *How Attentive are Graph Attention Networks?* (GATv2), ICLR |
| **Graph ML** | Egressy et al. (2024) | *Provably Powerful Graph Neural Networks for Directed Multigraphs* (Multi-GNN), AAAI |
| **Sequence ML** | Gu &amp; Dao (2023/2024) | *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, arXiv:2312.00752 |
| **Explainability** | Lundberg et al. (2020) | *From local explanations to global understanding with explainable AI for trees* (TreeSHAP), Nature Machine Intelligence |
| **Calibration** | Angelopoulos et al. (2024) | *Conformal Risk Control*, ICLR |
| **Fraud Systems** | Dal Pozzolo et al. (2018) | *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy*, IEEE TNNLS |

### Cite This Portfolio

```bibtex
@misc{bekzhanov2026graphguard,
  author       = {Bekzhanov, Namazbek},
  title        = {GraphGuard v2: Strictly Causal Temporal Graph Fraud Detection and AML Research Portfolio},
  year         = {2026},
  institution  = {Kazakh-British Technical University (KBTU)},
  howpublished = {\url{https://github.com/mrnamazbek/graphguard-aml-ai-research}},
  note         = {MSc in Computer Science and Data Analytics, Fall 2026. 14.16M-event 6-benchmark suite.}
}
```

<br/>

<!-- Dual-Theme Animated Wave Footer -->
<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/footer-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/readme/footer-light.svg" />
  <img alt="GraphGuard AML and AI Research Portfolio — Namazbek Bekzhanov, MSc CSDA, KBTU" src="assets/readme/footer-light.svg" width="100%" />
</picture>

<br/><br/>

[GitHub Profile](https://github.com/mrnamazbek) &nbsp;·&nbsp;
[MIT License](LICENSE) &nbsp;·&nbsp;
[Benchmark Evidence JSON](01_graphguard_causal_aml_engine/evidence/benchmark_results_v2.json) &nbsp;·&nbsp;
[Kazakhstan Impact Review](01_graphguard_causal_aml_engine/docs/ACADEMIC_LITERATURE_AND_KAZAKHSTAN_IMPACT.md) &nbsp;·&nbsp;
[Back to Top ↑](#readme-top)

</div>
