# US Banking & FinTech Risk Monitor (2023–2026)

Executive-grade Business Intelligence & Risk Analytics pipeline tracking **462,295 real consumer financial complaints** pulled from the official **US Consumer Financial Protection Bureau (CFPB) API** across 12 major institutions (6 Tier-1 Banks, 4 FinTech/P2P platforms, 2 Credit Bureaus) and 4 core retail products.

## Key Engineering Highlights
- **Automated Public API ETL (`src/fetch_cfpb_data.py`):** Paginated, reproducible extraction from the official CFPB API into clean relational tables.
- **BI-as-Code Architecture (`powerbi_project/`):** Version-controlled Power BI Project (`.pbip`) with **Kimball Star Schema** (`FactComplaints` + `DimDate`, `DimCompany`, `DimProduct`, `DimState`) and **34 explicit DAX measures** written in TMDL.
- **Fraud Dispute & Operational Risk Audit (`docs/ENDTERM_FULL_EXPLANATION.md`):**
  - Separates **Timely Response SLA** (administrative deadline compliance) from actual **Monetary Relief / Resolution** outcomes.
  - Explicitly documents keyword-based Fraud Dispute proxy limits, product-mix confounding between FinTech P2P platforms and traditional banks, and the January 2025 Block/Zelle complaint surge (`62,386` complaints in one month).

## Structure
- `src/fetch_cfpb_data.py` — CFPB REST API ingestion script
- `src/profile_cfpb_stats.py` — Automated statistical audit & validation checks
- `src/build_cfpb_endterm_pbip.py` — Programmatic PBIP/TMDL/PBIR report generator
- `powerbi_project/` — Star Schema semantic model (TMDL) and multi-page visual layout (PBIR)
- `docs/ENDTERM_FULL_EXPLANATION.md` — Full methodology, DAX documentation, and independent audit notes
