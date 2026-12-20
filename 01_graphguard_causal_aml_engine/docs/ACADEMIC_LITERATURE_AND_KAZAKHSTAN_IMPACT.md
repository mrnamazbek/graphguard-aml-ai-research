# GraphGuard v2 — Academic SOTA Review, Methodology & Kazakhstan National Impact

**Course:** DSSC 5112 — Artificial Intelligence (KBTU SITE, Fall 2026)  
**Instructor:** Prof. Assel Akzhalova  
**Team:** Namazbek Bekzhanov, Yeldos Anarbayev, Didar Auesbay, Shyntas Bidaishiev, Ibragim Anzir

---

## 1. Strategic Motivation: National Financial Security in Kazakhstan

Kazakhstan operates one of the most digitized retail payment and instant-transfer ecosystems in Eurasia, with rapid adoption of mobile P2P transfers, QR acquiring, digital banking, and regulated virtual-asset gateways (AIFC). This speed amplifies five interconnected financial-crime threats that GraphGuard v2 directly addresses across a unified 6-benchmark, ~14.1M-transaction DuckDB + Parquet analytical lakehouse:

| Pillar | National Context (Kazakhstan) | GraphGuard v2 Benchmark | Graph Modality |
| :--- | :--- | :--- | :--- |
| **1. National Anti-Fraud Center (Антифрод-центр НБРК)** | Real-time inter-bank card & retail scoring under strict false-positive budgets (`<= 1%` / `<= 0.5%` FPR) so legitimate citizens are not falsely blocked. | **IEEE-CIS (590k real)** + **Sparkov (1.85M)** | Heterogeneous card–device–email–merchant graph |
| **2. Anti-Money Laundering & Dropper Networks (АФМ РК / AFMRK)** | Multi-bank "drop" (дроппер) accounts, fan-in/fan-out cash layering, and cyclic transfers across domestic and cross-border banks. | **IBM AML HI-Small (5.08M)** | Multi-bank directed account-to-account multigraph |
| **3. Instant Mobile P2P Transfers** | High-frequency P2P transfer & cash-out chains across mobile banking super-apps (Kaspi/Halyk-scale throughput). | **PaySim Mobile Money (6.36M)** (raw balance-drain fields dropped to prevent simulator leakage) | Directed P2P sender-to-receiver transfer graph |
| **4. E-Commerce & Cross-Border Card Acquiring** | Shared-device rings, compromised cards, and unseen cold-start cards hitting local acquiring banks. | **IEEE-CIS (590k real)** (including unseen-card subgroup audit) | Card + device + email + address entity graph |
| **5. AIFC Virtual Asset & Crypto Compliance** | Monitoring crypto-to-fiat on/off-ramps and illicit multi-hop blockchain clusters under FATF Travel Rule standards. | **Elliptic Bitcoin Graph (203k real nodes, 234k real edges)** | Explicit real-world directed transaction graph |

---

## 2. Scientific Rigor & Anti-Leakage Protocol (Devil's Advocate Controls)

Every benchmark in GraphGuard v2 obeys five non-negotiable academic controls:

1. **Strict Temporal Causality (`< t`, Label-Free State):** All entity histories, multi-scale velocity windows (`1h / 24h / 7d`), directed flow motifs, and 2-hop neighborhood aggregations are computed strictly from prior events (`< t`) using zero fraud labels. Automated unit tests (`verify_strict_causality`) perturb future rows `>= cut` and assert exact bitwise equality (`atol=0, rtol=0`) for all earlier rows `< cut`.
2. **Real-World vs. Realistic Simulator Separation:** Results are explicitly stratified into **Tier 1 (Real-World Data: IEEE-CIS, Elliptic)**, **Tier 2 (Large-Scale Realistic Public Simulators: IBM AML HI-Small, PaySim, Sparkov)**, and **Tier 3 (Controlled Causal-Drift Lab: Synthetic 72k 3-seed)**.
3. **PaySim Balance-Leakage Elimination:** Standard PaySim benchmarks often achieve artificial 99.9% AUC by exploiting deterministic post-transaction balance-drain columns (`newbalanceOrig == 0`). GraphGuard v2 explicitly **drops all four balance columns** (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) in the primary benchmark so models rely strictly on realistic pre-transaction amount, type, and causal directed graph history.
4. **Elliptic Dark-Market Shutdown Audit:** Following Weber et al. (2019), Elliptic is split strictly chronologically (`steps 1–30` Train, `31–34` Val, `35–49` Test) with causal-only edges (`time[u] <= time[v]`), plus explicit reporting on post-shutdown steps `43–49`.
5. **Drift-Resistant Calibration & Uncertainty:** Every model is evaluated by **Average Precision (PR-AUC)**, **Recall @ 1.0% & 0.5% FPR** (using frozen Validation thresholds), **Rolling Quantile Alert-Budget Calibration** under shift, **paired bootstrap 95% confidence intervals** (`B=1000`), and **TreeSHAP deletion fidelity** across top-100 test alerts.

---

## 3. Verified Literature & SOTA Foundations (2016–2025)

### Benchmarks
- **Lopez-Rojas, Elmir, Axelsson (2016):** *PaySim: A Financial Mobile Money Simulator for Fraud Detection*, EMSS.
- **Weber et al. (2019):** *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics* (Elliptic), KDD Workshop on Anomaly Detection in Finance.
- **Jesus et al. (2022):** *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation* (BAF), NeurIPS Datasets & Benchmarks.
- **Huang et al. (2022):** *DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection* (DGraphFin), NeurIPS Datasets & Benchmarks.
- **Altman et al. (2023):** *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models* (IBM AMLworld), NeurIPS Datasets & Benchmarks.

### Graph Neural Networks & Hybrid GBDT Architectures
- **Hamilton, Ying, Leskovec (2017):** *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS.
- **Schlichtkrull et al. (2018):** *Modeling Relational Data with Graph Convolutional Networks* (R-GCN), ESWC.
- **Xu et al. (2020) / Rossi et al. (2020):** *TGAT* (ICLR 2020) and *TGN* (ICML Workshop 2020) — continuous-time temporal graph representation learning.
- **Dou et al. (2020) / Liu et al. (2021):** *CARE-GNN* (CIKM 2020) and *PC-GNN* (WWW 2021) — camouflage- and imbalance-aware fraud GNNs.
- **Ivanov & Prokhorenkova (2021):** *Boosting Graph Neural Networks* (BGNN), ICLR — motivating our Hybrid GNN-Embedding + GBDT Stacking architecture.
- **Brody, Alon, Yahav (2022):** *How Attentive are Graph Attention Networks?* (GATv2), ICLR — dynamic graph attention implemented in GraphGuard v2.
- **Tang et al. (2022) / Gao et al. (2023):** *BWGNN* (ICML 2022) and *GHRN* (WWW 2023) — addressing heterophily in fraud graphs.
- **Egressy et al. (2024):** *Provably Powerful Graph Neural Networks for Directed Multigraphs* (Multi-GNN), AAAI — motivating bidirectional/reverse message passing and directed flow features for AML.
- **Duan et al. (2024):** *CaT-GNN: Enhancing Credit Card Fraud Detection via Causal Temporal Graph Neural Networks*, arXiv:2402.14708.

### Operational Calibration, Drift & Regulatory Explainability
- **Dal Pozzolo et al. (2018):** *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy*, IEEE TNNLS (alert budget & verification latency).
- **Ying et al. (2019) / Yuan et al. (2021):** *GNNExplainer* (NeurIPS 2019) and *SubgraphX* (ICML 2021).
- **Lundberg et al. (2020):** *From local explanations to global understanding with explainable AI for trees* (TreeSHAP), Nature Machine Intelligence.
- **Angelopoulos et al. (2024):** *Conformal Risk Control*, ICLR (motivating online rolling quantile risk control under temporal shift).
