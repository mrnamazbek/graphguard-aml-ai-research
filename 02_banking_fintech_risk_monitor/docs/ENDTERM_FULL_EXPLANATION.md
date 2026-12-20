
# US Banking & FinTech Risk Monitor (2023–2026)
## Complete Dataset, Data Model, Visualization & Methodology Explanation

**Course:** DSSC 5109 — Data Visualization (Prof. Tamara E. Savina)  
**Team:** Group 3 — Namazbek Bekzhanov (`25MD0317`), Yeldos Anarbayev (`25MD0316`), Didar Auyesbay (`25MD0303`), Shyntas Bidaishiev (`25MD0291`), Ibragim Anzir (`25MD0311`)  
**Project Folder:** `endterm_cfpb_risk_monitor/` (`US_Banking_FinTech_Risk_Monitor.pbip` and exported Windows `.pbix`)  
**Document Purpose:** Standalone plain-English reference for our professor and Group 3 teammates explaining our data source, exact scope, preprocessing steps, Kimball Star Schema data model, all 34 DAX measures, every visualization across all 9 report pages, verified findings vs. assumptions, methodological limitations, and a step-by-step glossary of terms.

> **Important Note on Neutralized Visual Titles in the Windows `.pbix` Copy**  
> After copying and saving the Power BI project into a standalone Windows `.pbix` file, some long narrative visual titles from the source PBIP report definition (`US_Banking_FinTech_Risk_Monitor.Report/`) were shortened or neutralized (for example, to plain metric/axis titles instead of full insight headlines). Because of this, Section 5 identifies **every visual by its exact page, screen position, chart type, underlying data fields, and analytical purpose**—so both the professor and every teammate can locate and read any visual immediately even when its title text differs between the `.pbip` source and the Windows `.pbix` copy.

---

## Table of Contents

1. [Executive Summary & Business Objective](#1-executive-summary--business-objective)
2. [Dataset Source, Exact Scope & Date Range](#2-dataset-source-exact-scope--date-range)
3. [Data Preprocessing Pipeline (Power Query / M)](#3-data-preprocessing-pipeline-power-query--m)
4. [Data Model (Kimball Star Schema) & Complete DAX Measure Catalog](#4-data-model-kimball-star-schema--complete-dax-measure-catalog)
5. [Page-by-Page & Visual-by-Visual Guide (All 9 Pages)](#5-page-by-page--visual-by-visual-guide-all-9-pages)
6. [Evidence Audit: Verified Findings vs. Assumptions](#6-evidence-audit-verified-findings-vs-assumptions)
7. [Important Methodological Limitations & Metric Caveats](#7-important-methodological-limitations--metric-caveats)
8. [Accessible Step-by-Step Glossary of BI, DAX & Domain Terms](#8-accessible-step-by-step-glossary-of-bi-dax--domain-terms)

---

## 1. Executive Summary & Business Objective

### What This Dashboard Is Built to Answer
The **US Banking & FinTech Risk Monitor (2023–2026)** analyzes **462,295 real consumer financial complaints** submitted to the United States federal financial regulator—the **Consumer Financial Protection Bureau (CFPB)**—between **January 1, 2023 and December 11, 2026**.

Rather than presenting a flat summary of complaint counts, the report is designed as an executive risk and consumer-protection monitor answering five core business questions (matching our 5 main analytical pages):

1. **Dynamics & Growth (`Executive Overview`):** How did complaint volume and fraud-related disputes evolve from 2023 through 2026 across major banks, FinTech/P2P platforms, and credit benchmarks?
2. **Geographic Risk (`US Geo Risk`):** Where are complaints concentrated in raw numbers versus **population-normalized per-100,000 resident rates** (avoiding the classic mistake of mistaking a population map for a risk map)?
3. **Institution Benchmarking & SLA (`Bank & FinTech SLA`):** How do Tier-1 banks compare against FinTech/P2P platforms on complaint volume, timely regulatory response (**SLA**), monetary reimbursement (**Monetary Relief %**), and fraud dispute share?
4. **Product & Root-Cause Structure (`Product & Fraud Risk`):** Which banking products and specific consumer issues drive total complaint volume versus fraud/scam intensity?
5. **Intake Channels, Outcomes & Vulnerable Consumers (`Channels & Escalation` + `Measure Check`):** Which submission channels yield higher consumer relief, how heavily are vulnerable groups (*Older Americans* and *Servicemembers*) affected, and how do our DAX time-intelligence and inactive-date calculations behave on an auditable grid?

### Core Design Principles Applied
- **Kimball Star Schema:** 1 central fact table (`FactComplaints`), 4 clean dimension tables (`DimDate`, `DimCompany`, `DimProduct`, `DimState`), and 1 dedicated `_Measures` table holding 34 formatted DAX measures.
- **Visual Hierarchy (F-Pattern Layout):** On all five main pages, global filters sit in a fixed left sidebar, executive KPI cards sit across the top ribbon, the primary insight visual sits prominently top-left/top, and supporting rankings sit below or to the right.
- **60-30-10 Color Discipline:** Light neutral slate canvas (`#F4F6F9`), crisp white visual cards (`#FFFFFF`), Deep Institutional Teal (`#0F766E`) for baseline volume, Warm Amber (`#D97706`) for FinTech/relief contrast, and Crimson (`#DC2626`) reserved strictly for fraud and per-capita risk alerts.
- **Progressive Disclosure:** Two hidden Report-Page Tooltips (`TT_Company`, `TT_State`) and one Drill-through page (`Institution Deep-Dive`) keep main pages uncluttered while enabling deeper inspection.

---

## 2. Dataset Source, Exact Scope & Date Range

### 2.1 Primary Data Source & Extraction Evidence
- **Official Source:** US Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database public REST API:  
  `https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/`
- **Extraction Script:** `fetch_cfpb_data.py` (extracted on **December 12, 2026**).
- **Primary Local File:** `data/cfpb_raw_complaints_2023_2026.csv` (`116,252,174 bytes` / `110.9 MB`, UTF-8 CSV, 14 raw columns, **462,295 unique complaint rows**, verified zero duplicate `Complaint ID` values).
- **Supplemental Reference Tables (Curated Dimensions):**
  1. `data/dim_companies_reference.csv` — 12 selected institutions mapped from raw CFPB legal entity names (`CompanyRaw`) to clean display names (`CompanyName`), `InstitutionType`, `PeerGroup`, and `HQState`.
  2. `data/dim_products_reference.csv` — 4 core retail banking & payment products mapped from raw CFPB labels (`ProductRaw`) to short display names (`ProductShort`), `ProductGroup`, and display `SortOrder`.
  3. `data/dim_us_states_reference.csv` — 53 rows: 50 US states + District of Columbia (`DC`) + Puerto Rico (`PR`) with **US Census Bureau 2024 population estimates** (`Population2024`, summing to `343,314,283` residents across the 52 mapped jurisdictions), plus 1 catch-all row `"OTHER"` (`Population2024 = 0`) for military/overseas/missing codes.

### 2.2 Exact Scope: Extract Snapshot of Defined Scope (Not a Random Sample)
A frequent question from professors is whether `462,295` rows represents a random sample or the full live CFPB database. The accurate answer has two parts:

| Level of CFPB Data (2023–2026) | Reported Complaint Count | What It Contains |
|---|---:|---|
| **1. Entire CFPB Public Archive (2023–2026)** | `16,623,088` | Every US financial company and every CFPB product at the time of inspection. Roughly `14.11M` (`~85%`) of the archive is automated *Credit reporting* disputes against credit bureaus—which would overwhelm retail banking & FinTech analysis. |
| **2. All US Companies in Our 4 Core Products (2023–2026)** | `812,039` | Institutions nationwide matching our 4 selected retail banking & payment product labels (*Credit card*, *Checking or savings account*, *Money transfer / virtual currency / money service*, *Mortgage*) at the time of extraction. |
| **3. Our Project Scope (12 Institutions × 4 Products)** | **`462,295`** | **Point-in-time extract snapshot** pulled from the CFPB API on December 12, 2026 (no random sampling was applied by our script) matching our 12 selected institutions and 4 exact product labels from `2023-01-01` through `2026-12-11` (`56.9%` of the `812,039` count across those 4 product labels). |

**Conclusion on Scope:** `462,295` is an **unsampled point-in-time extract snapshot** for our defined peer filter (12 major institutions × 4 exact CFPB product strings) as of December 12, 2026—**not** a guarantee of the full current live CFPB database (which continues to add and update records retroactively). In addition, `Credit card` records in this local extract begin on **August 17, 2023**, because CFPB previously used the combined label `"Credit card or prepaid card"`. Relative to the entire US financial system, this dataset is a **purposive peer-benchmark slice**, not a random sample of all US banks or all CFPB products.

### 2.3 Selected 12 Institutions (`data/dim_companies_reference.csv`)

| Clean Name (`CompanyName`) | Raw CFPB Entity (`CompanyRaw`) | Institution Type | Peer Group | HQ | Verified Complaints |
|---|---|---|---|---|---:|
| **Block (Cash App)** | `Block, Inc.` | FinTech & P2P | Digital Wallet / P2P | CA | 66,117 |
| **JPMorgan Chase** | `JPMORGAN CHASE & CO.` | Tier-1 Bank | Universal Bank | NY | 60,164 |
| **Wells Fargo** | `WELLS FARGO & COMPANY` | Tier-1 Bank | Universal Bank | CA | 56,344 |
| **Capital One** | `CAPITAL ONE FINANCIAL CORPORATION` | Tier-1 Bank | Card & Retail Bank | VA | 50,836 |
| **Bank of America** | `BANK OF AMERICA, NATIONAL ASSOCIATION` | Tier-1 Bank | Universal Bank | NC | 49,235 |
| **Citibank** | `CITIBANK, N.A.` | Tier-1 Bank | Universal Bank | NY | 43,682 |
| **PayPal / Venmo** | `Paypal Holdings, Inc` | FinTech & P2P | Digital Wallet / P2P | CA | 26,774 |
| **Chime** | `Chime Financial Inc` | FinTech & P2P | Neobank | CA | 25,150 |
| **Synchrony Financial** | `SYNCHRONY FINANCIAL` | Credit & Bureau | Retail Credit | CT | 23,948 |
| **Zelle (EWS)** | `Early Warning Services, LLC` | FinTech & P2P | P2P Payment Rail | AZ | 23,287 |
| **Equifax** | `EQUIFAX, INC.` | Credit & Bureau | Credit Bureau | GA | 19,179 |
| **American Express** | `AMERICAN EXPRESS COMPANY` | Tier-1 Bank | Premium Cards | NY | 17,579 |

*Group Totals:* **Tier-1 Bank** (6 firms) = `277,840` (`60.1%`); **FinTech & P2P** (4 firms) = `141,328` (`30.6%`); **Credit & Bureau** (2 firms) = `43,127` (`9.3%`).

### 2.4 Selected 4 Products (`data/dim_products_reference.csv`)

| Short Name (`ProductShort`) | Raw CFPB Product (`ProductRaw`) | Product Group | Sort Order | Verified Complaints | Share |
|---|---|---|---:|---:|---:|
| **Credit Card** | `Credit card` | Cards & Credit | 1 | 170,434 | 36.9% |
| **Checking & Savings** | `Checking or savings account` | Core Deposits | 2 | 157,714 | 34.1% |
| **Money Transfer & P2P** | `Money transfer, virtual currency, or money service` | Payments & FinTech | 3 | 122,312 | 26.5% |
| **Mortgage** | `Mortgage` | Home Lending | 4 | 11,835 | 2.6% |

### 2.5 Exact Date Range & Data Completeness
- **Verified Date Range:** Both `Date received` and `Date sent to company` span **`2023-01-01` through `2026-12-11`**.
- **2023 vs. 2024 Taxonomy Break (Critical):** In our local extract, records under the product label `Credit card` start on **August 17, 2023** (`2023-08-17`), because CFPB previously grouped card complaints under `"Credit card or prepaid card"`. Therefore, **2023 and 2024 are not fully comparable**, and the `+46.4%` jump from `2023` (`57,005`) to `2024` (`83,440`) must **not** be interpreted as pure real-world complaint growth.
- **Data Integrity Audit:** `0` malformed/unparseable dates and `0` broken company or product foreign keys. Note that in `Sub-issue` and `Issue`, the literal text string `"None"` represents a **missing value** (not a populated issue category).
- **Incomplete Final Month (Critical):** Because the API pull occurred on December 12, 2026, **December 2026 contains only 11 days (`1,699` complaints)** compared to full months immediately prior (`2026-08: 13,034`, `2026-09: 13,651`, `2026-10: 15,297`, `2026-11: 14,652`). Consequently, the final point on monthly time-series charts drops sharply due to right-censoring (partial-month cutoff), not a real collapse in complaints.

---

## 3. Data Preprocessing Pipeline (Power Query / M)

All data cleaning and feature engineering is performed **reproducibly inside Power Query (M language)** rather than by hand-editing spreadsheets. The exact M code lives in `US_Banking_FinTech_Risk_Monitor.SemanticModel/definition/expressions.tmdl` and `tables/FactComplaints.tmdl`.

### Step-by-Step Transformation Logic

1. **Portable Folder Parameter (`DataFolderPath`):**
   - Defined in `expressions.tmdl` as `DataFolderPath = "C:\CFPB_Risk_Monitor"`.
   - Every table constructs its file path dynamically: `Text.TrimEnd(DataFolderPath, "\") & "\data\<filename>.csv"`.
   - *Why it matters:* Any teammate or professor can move the folder anywhere on Windows and update one parameter (`Home -> Transform data -> Edit parameters`) without editing individual queries.

2. **CSV Ingestion & Header Promotion:**
   - Loads `cfpb_raw_complaints_2023_2026.csv` with UTF-8 encoding (`Encoding=65001`), comma delimiter, `QuoteStyle.Csv`, and promotes headers.

3. **ISO Date Parsing & Integer Surrogate Date Keys:**
   - Extracts the first 10 characters (`YYYY-MM-DD`) of `Date received` and `Date sent to company` using `Date.FromText(Text.Start(..., 10), "en-US")` into `DateReceived` and `DateSent`.
   - Generates two integer surrogate keys (`YYYYMMDD`, e.g., `20250115`):
     - `DateReceivedKey = Year * 10000 + Month * 100 + Day`
     - `DateSentKey = Year * 10000 + Month * 100 + Day`
   - *Why it matters:* Joining `FactComplaints` to `DimDate` on integer keys (`Int64`) is compact and standard in Star Schema design.

4. **Dispatch Lag Calculation (`DispatchLagDays`):**
   - Formula: `List.Max({0, Duration.Days([DateSent] - [DateReceived])})`.
   - Floors negative anomalies at `0`. Measures how many calendar days elapsed between the consumer submitting the complaint to CFPB and CFPB forwarding it to the company (**not** how long the bank took to resolve it).

5. **Geographic State Normalization (`StateCode` -> `"OTHER"`):**
   - Checks each row's `State` against a whitelist of 52 valid codes (`50 US states + DC + PR`).
   - All remaining **`5,230` rows (`1.13%`)**—specifically `None` (`4,904`), military mail codes `AE` (`123`), `AP` (`83`), `AA` (`10`), and non-PR territories `VI` (`44`), `GU` (`29`), `USMOI` (`23`), `AS` (`9`), `MP` (`5`)—are mapped to `"OTHER"`.
   - *Why it matters:* Guarantees **100% referential integrity** against `DimState` so Power BI never creates ugly `(Blank)` entries in slicers, tables, or maps.

6. **Consumer Vulnerability Tag Cleaning (`ConsumerTag` & `IsVulnerableFlag`):**
   - Null, empty, or `"None"` tags (`397,547` rows) are standardized to `"Standard Consumer"`.
   - Preserves CFPB's optional consumer tags: `"Older American"` (`30,531`), `"Servicemember"` (`27,269`), and `"Older American, Servicemember"` (`6,948`) — totaling **`64,748` tagged cases (`14.01%`)**.
   - Sets `IsVulnerableFlag = 1` whenever `ConsumerTag <> "Standard Consumer"`, else `0`.
   - *Important Caveat:* Absence of a CFPB vulnerability tag (`"Standard Consumer"`) is **not proof that the consumer is not vulnerable**; it only indicates that no tag was recorded on the complaint.

7. **Keyword-Based Fraud & Unauthorized Activity Proxy (`IsFraudFlag` & `FraudCategory`):**
   - Concatenates `Issue` + `" "` + `Sub-issue` in lowercase and checks whether **any** of 8 keywords appear as substrings:  
     `"fraud"`, `"scam"`, `"unauthorized"`, `"identity theft"`, `"not authorized"`, `"stolen"`, `"phishing"`, `"imposter"`.
   - If matched (`58,915` rows, `12.74%`), sets `IsFraudFlag = 1` and `FraudCategory = "Fraud / Unauthorized"`; otherwise `0` and `"Non-Fraud Dispute"`.
   - *Important Caveat:* This is a transparent text proxy, not a verified legal determination of fraud (see Section 7.2 for why Credit Cards show only `0.3%` under this rule).

8. **Binary Indicator Flags for Fast VertiPaq Aggregation:**
   - `IsTimelyFlag`: `1` if `Timely response? = "Yes"`, else `0`.
   - `IsMonetaryReliefFlag`: `1` if `Company response to consumer = "Closed with monetary relief"`, else `0`.
   - `IsNonMonetaryReliefFlag`: `1` if `Company response to consumer = "Closed with non-monetary relief"`, else `0`.
   - All 5 binary flags and all 5 foreign key columns (`DateReceivedKey`, `DateSentKey`, `Company`, `Product`, `StateCode`) are marked `isHidden` in the semantic model so report consumers use clean dimension fields and explicit DAX measures only.

9. **Column Renaming & Explicit Typing:**
   - Renames raw CFPB headers to clean camel/PascalCase (`ComplaintID`, `SubProduct`, `SubIssue`, `SubmittedVia`, `Outcome`, `TimelyResponse`), selects the exact 20 output columns, and enforces strict `Int64` and `text` data types.

---

## 4. Data Model (Kimball Star Schema) & Complete DAX Measure Catalog

### 4.1 Star Schema Architecture
Evidence files: `US_Banking_FinTech_Risk_Monitor.SemanticModel/definition/model.tmdl`, `relationships.tmdl`, `diagramLayout.json`, and `tables/*.tmdl`.

- **Model Settings:** `discourageImplicitMeasures` is enabled (forcing explicit, auditable DAX measures instead of ad-hoc implicit aggregations).
- **6 Tables Total:**
  - **Fact Table (`FactComplaints`, 462,295 rows, 20 columns):** One row per unique CFPB complaint (`ComplaintID`).
  - **Dimension 1 (`DimDate`, DAX calculated table, 1,461 days `2023-01-01` to `2026-12-31`):** Marked `dataCategory: Time`; includes `Date` (`isKey`), `DateKey`, `Year`, `Quarter` (sorted by hidden `QuarterNumber`), `MonthName` & `MonthShort` (sorted by hidden `MonthNumber`), `YearMonth` (sorted by hidden `YearMonthSort`), `DayName`, `IsWeekend`, and a 3-level **`Calendar Hierarchy`** (`Year -> Quarter -> Month`).
  - **Dimension 2 (`DimCompany`, 12 rows):** `CompanyRaw` (hidden join key), `CompanyName`, `InstitutionType`, `PeerGroup`, `HQState`.
  - **Dimension 3 (`DimProduct`, 4 rows):** `ProductRaw` (hidden join key), `ProductShort` (sorted by hidden `SortOrder`), `ProductGroup`, `SortOrder`.
  - **Dimension 4 (`DimState`, 53 rows):** `StateCode`, `StateName`, `FullLocation` (all three tagged `dataCategory: StateOrProvince` for Bing/Azure map geocoding), `CensusRegion`, `CensusDivision`, `Population2024`.
  - **Measure Container (`_Measures`):** Empty placeholder table holding all **34 DAX measures** organized into **5 Display Folders**.

### 4.2 Relationships (`relationships.tmdl`)

| # | From (Many Side — Fact) | To (One Side — Dimension) | Cardinality & Filter Direction | Status | Purpose |
|---|---|---|---|---|---|
| 1 | `FactComplaints[DateReceivedKey]` | `DimDate[DateKey]` | Many-to-One (`* : 1`), Single | **Active** | Default calendar filter (date CFPB received the complaint). |
| 2 | `FactComplaints[DateSentKey]` | `DimDate[DateKey]` | Many-to-One (`* : 1`), Single | **Inactive** | Role-playing date; activated on demand via `USERELATIONSHIP` in `Complaints by Date Sent`. |
| 3 | `FactComplaints[Company]` | `DimCompany[CompanyRaw]` | Many-to-One (`* : 1`), Single | **Active** | Filters facts by institution name, type, peer group, and HQ state. |
| 4 | `FactComplaints[Product]` | `DimProduct[ProductRaw]` | Many-to-One (`* : 1`), Single | **Active** | Filters facts by standardized product short name and product group. |
| 5 | `FactComplaints[StateCode]` | `DimState[StateCode]` | Many-to-One (`* : 1`), Single | **Active** | Filters facts by US state, Census region/division, and 2024 population. |

### 4.3 Complete Catalog of All 34 DAX Measures (`tables/_Measures.tmdl`)

#### Folder 1: `01. Volume & Growth` (10 Measures)

| Measure Name | Format | Exact DAX Formula | Plain-English Meaning |
|---|---|---|---|
| `Total Complaints` | `#,0` | `COUNTROWS(FactComplaints)` | Total number of complaints in the current filter context (unfiltered total: `462,295`). |
| `Complaints PY` | `#,0` | `CALCULATE([Total Complaints], SAMEPERIODLASTYEAR(DimDate[Date]))` | Complaints during the exact same calendar dates one year earlier (Prior Year). |
| `YoY Change %` | `+0.0%;-0.0%;0.0%` | `DIVIDE([Total Complaints] - [Complaints PY], [Complaints PY])` | Percentage change versus the prior year. **Caution:** `2023` and `2024` are not fully comparable (`Credit card` starts `2023-08-17`), so do not read `+46.4%` as real growth; `2026` is also partial (through Dec 11), and unfiltered multi-year views compare 4 years against 3 (see Sections 7.1 and 7.3). |
| `Complaints YTD` | `#,0` | `TOTALYTD([Total Complaints], DimDate[Date])` | Cumulative Year-to-Date complaints from January 1 up to the latest date in the current row/filter. |
| `Complaints YTD PY` | `#,0` | `VAR MaxDateInData = CALCULATE(MAX(DimDate[Date]), ALLSELECTED(FactComplaints))` ... `DATESBETWEEN(DimDate[Date], StartOfPY, EndOfPY)` | Prior-Year YTD measure that takes `MAX(DimDate[Date])` from the calendar table rather than fact dates. **Verified in Windows PBIX (`Measure Check`, row `2026`):** `Complaints YTD = 144,758` vs. `Complaints YTD PY = 177,092` (full 2025)—so it is **not** a same-date comparison because 2026 is incomplete. |
| `YTD YoY Growth %` | `+0.0%;-0.0%;0.0%` | `DIVIDE([Complaints YTD] - [Complaints YTD PY], [Complaints YTD PY])` | YTD Year-over-Year growth derived from `Complaints YTD` and `Complaints YTD PY`. Because `Complaints YTD PY` evaluates to full-year 2025 (`177,092`) on row `2026`, this is **not** a same-date comparison on incomplete 2026, and **this measure is not included in the `Measure Check` matrix**. |
| `Complaints PM` | `#,0` | `CALCULATE([Total Complaints], DATEADD(DimDate[Date], -1, MONTH))` | Complaints in the immediately preceding calendar month (Prior Month). |
| `MoM Change %` | `+0.0%;-0.0%;0.0%` | `DIVIDE([Total Complaints] - [Complaints PM], [Complaints PM])` | Month-over-Month percentage change. |
| `% of Total Complaints` | `0.0%` | `DIVIDE([Total Complaints], CALCULATE([Total Complaints], ALLSELECTED(FactComplaints)))` | Share of complaints relative to all currently slicer-selected complaints (respects page slicers, ignores single-row visual context). |
| `Active Institutions` | `0` | `DISTINCTCOUNT(FactComplaints[Company])` | Count of distinct companies with at least one complaint in the current filter (`12` unfiltered). |

#### Folder 2: `02. SLA & Resolution` (10 Measures)

| Measure Name | Format | Exact DAX Formula | Plain-English Meaning |
|---|---|---|---|
| `Timely Responses` | `#,0` | `SUM(FactComplaints[IsTimelyFlag])` | Number of complaints where CFPB marked `Timely response? = "Yes"` (`460,292`). |
| `Late Responses` | `#,0` | `[Total Complaints] - [Timely Responses]` | Number of complaints where `Timely response? = "No"` (`2,003` total SLA breaches). |
| `SLA Timely %` | `0.00%` | `DIVIDE([Timely Responses], [Total Complaints])` | Share of complaints receiving a timely procedural response (`99.57%`). **Not** customer satisfaction or financial resolution (see Section 7.4). |
| `Monetary Relief Cases` | `#,0` | `SUM(FactComplaints[IsMonetaryReliefFlag])` | Complaints closed with direct money returned/credited to the consumer (`55,647`). |
| `Monetary Relief %` | `0.0%` | `DIVIDE([Monetary Relief Cases], [Total Complaints])` | Share of **all** complaints—including still-open `In progress` cases—resulting in monetary relief (`12.04%`). |
| `Non-Monetary Relief Cases` | `#,0` | `SUM(FactComplaints[IsNonMonetaryReliefFlag])` | Complaints closed with non-cash relief such as fee waivers, account corrections, or credit-report updates (`40,947`). |
| `Non-Monetary Relief %` | `0.0%` | `DIVIDE([Non-Monetary Relief Cases], [Total Complaints])` | Share of complaints closing with non-monetary relief (`8.86%`). |
| `Total Relief %` | `0.0%` | `DIVIDE([Monetary Relief Cases] + [Non-Monetary Relief Cases], [Total Complaints])` | Combined share of complaints delivering either monetary or non-monetary relief (`20.90%`). |
| `In Progress Backlog` | `#,0` | `CALCULATE([Total Complaints], FactComplaints[Outcome] = "In progress")` | Count of still-open complaints awaiting final company resolution (`9,125`, or `1.97%`). |
| `Avg Dispatch Lag (Days)` | `0.00` | `AVERAGE(FactComplaints[DispatchLagDays])` | Mean calendar days between `DateReceived` and `DateSent` (`0.95` days). Measures **CFPB routing speed**, not company resolution duration. |

#### Folder 3: `03. Fraud & Risk` (7 Measures)

| Measure Name | Format | Exact DAX Formula | Plain-English Meaning |
|---|---|---|---|
| `Fraud Disputes` | `#,0` | `SUM(FactComplaints[IsFraudFlag])` | Count of complaints matching our 8-keyword fraud/scam/unauthorized proxy (`58,915`). |
| `Fraud Dispute %` | `0.0%` | `DIVIDE([Fraud Disputes], [Total Complaints])` | Percentage of complaints flagged by the 8-keyword proxy (`12.74%`). This is a **keyword proxy, not an objective measure of fraud risk**, and aggregate peer comparisons depend heavily on product mix (see Section 7.2). |
| `Vulnerable Consumer Cases` | `#,0` | `SUM(FactComplaints[IsVulnerableFlag])` | Complaints explicitly tagged as *Older American*, *Servicemember*, or both (`64,748`). |
| `Vulnerable Share %` | `0.0%` | `DIVIDE([Vulnerable Consumer Cases], [Total Complaints])` | Share of complaints with a CFPB vulnerability tag (`14.01%`). Absence of a tag is **not proof** that the consumer is not vulnerable. |
| `FinTech Complaints` | `#,0` | `CALCULATE([Total Complaints], DimCompany[InstitutionType] = "FinTech & P2P")` | Total complaints restricted to the 4 FinTech & P2P platforms (`141,328`). |
| `Tier-1 Bank Complaints` | `#,0` | `CALCULATE([Total Complaints], DimCompany[InstitutionType] = "Tier-1 Bank")` | Total complaints restricted to the 6 Tier-1 banks (`277,840`). |
| `Company Risk Rank` | `0` | `IF(HASONEVALUE(DimCompany[CompanyName]), RANKX(ALLSELECTED(DimCompany[CompanyName]), [Total Complaints], , DESC, DENSE))` | Dense rank (`1` = highest complaint count) **strictly by number of complaints (`Total Complaints`)**, not a composite risk score; returns blank on subtotal/grand-total rows via `HASONEVALUE`. |

#### Folder 4: `04. Geographic Risk` (3 Measures)

| Measure Name | Format | Exact DAX Formula | Plain-English Meaning |
|---|---|---|---|
| `States Covered` | `0` | `CALCULATE(DISTINCTCOUNT(DimState[StateCode]), DimState[StateCode] <> "OTHER")` | Count of mapped US jurisdictions excluding the `"OTHER"` bucket (`52` = 50 states + DC + PR). |
| `US Population Covered` | `#,0` | `CALCULATE(SUM(DimState[Population2024]), DimState[Population2024] > 0)` | Sum of 2024 US Census population across states in the current filter (`343,314,283` across all 52 jurisdictions). |
| `Complaints per 100k` | `0.0` | `VAR Pop = [US Population Covered] RETURN IF(Pop > 0, DIVIDE([Total Complaints], Pop / 100000))` | Cumulative 4-year complaint density per 100,000 residents. Enables fair comparison between small jurisdictions (DC, NV) and populous states (CA, TX). |

#### Folder 5: `05. Inactive Date & Titles` (4 Measures)

| Measure Name | Format | Exact DAX Formula | Plain-English Meaning |
|---|---|---|---|
| `Complaints by Date Sent` | `#,0` | `CALCULATE([Total Complaints], USERELATIONSHIP(FactComplaints[DateSentKey], DimDate[DateKey]))` | Activates the inactive `DateSentKey -> DimDate[DateKey]` relationship to count complaints by the date CFPB forwarded them to the bank instead of the date received. |
| `Tooltip Company Header` | Text | `SELECTEDVALUE(DimCompany[CompanyName], "Institution Overview") & " · " & SELECTEDVALUE(DimCompany[InstitutionType], "All Peers")` | Dynamic title string rendered at the top of the hidden `TT_Company` tooltip page. |
| `Tooltip State Header` | Text | `SELECTEDVALUE(DimState[StateName], "US Geographic Overview") & " (" & SELECTEDVALUE(DimState[CensusRegion], "All Regions") & ")"` | Dynamic title string rendered at the top of the hidden `TT_State` tooltip page. |
| `Drillthrough Header` | Text | `"Deep-Dive: " & COALESCE(SELECTEDVALUE(DimCompany[CompanyName]), SELECTEDVALUE(DimProduct[ProductShort]), "All Banking & FinTech Institutions")` | Dynamic banner heading on Page 6 (`Institution Deep-Dive`) reflecting whichever company or product is currently filtered. |

---

## 5. Page-by-Page & Visual-by-Visual Guide (All 9 Pages)

### Shared Navigation & Sidebar (Present on Pages 1–5)
Every main analytical page (`Pages 1–5`, `1920 × 1080` canvas) shares an identical **left sidebar (`x = 20, width = 250`)** so the audience never has to re-learn where filters live:
- **Top-left Branded Header Box:** Displays the page title, subtitle, and `Group 3 · CFPB 2023–2026`.
- **Slicer 1 (`Year` — Horizontal tiles):** `DimDate[Year]` (`2023`, `2024`, `2025`, `2026`), `Not Blank` filter.
- **Slicer 2 (`Institution Type`):** `DimCompany[InstitutionType]` (*Tier-1 Bank*, *FinTech & P2P*, *Credit & Bureau*), `Not Blank` filter.
- **Slicer 3 (`Product Line`):** `DimProduct[ProductShort]` (*Credit Card*, *Checking & Savings*, *Money Transfer & P2P*, *Mortgage*), `Not Blank` filter.
- **Slicer 4 (`Dispute Classification`):** `FactComplaints[FraudCategory]` (*Fraud / Unauthorized*, *Non-Fraud Dispute*), `Not Blank` filter.

*Note on Windows PBIX Titles:* In the tables below, each visual is identified by its **Position & Visual Type** and **Exact Fields** first, followed by its original PBIP analytical intent, so you can read the report cleanly even if the Windows `.pbix` copy displays shortened/neutralized headers.

---

### Page 1: `Executive Overview` (Dynamics & Spikes, 2023–2026)

**Goal of This Page:** Establish the macro storyline in 30 seconds—total complaint volume, multi-year acceleration (especially the January 2025 spike), institution-group split, product mix, and institution rankings.

| Position & Visual Type | Data Fields / Measures | What We Want to Show & How to Read It | Verified Numbers (Unfiltered) |
|---|---|---|---|
| **Top Ribbon (`ov06`) — 5-Card KPI Strip** | `Total Complaints`, `YoY Change %`, `Monetary Relief %`, `SLA Timely %`, `Fraud Dispute %` | Executive health check across volume, growth, reimbursement, procedural timeliness, and keyword-flagged fraud share. **Reading tip:** When no single year is selected, `YoY Change %` compares 4 years (`2023–2026`) against `2023–2025` (`+45.6%`) because 2022 has no data. Also note that `2024` vs `2023` (`+46.4%`) is **not fully comparable** because local `Credit card` records start on `2023-08-17` (do not interpret `+46.4%` as real growth), and `2026` is partial through Dec 11. | `462,295` total; `12.0%` monetary relief; `99.57%` SLA timely; `12.7%` fraud-keyword share. |
| **Top-Left Hero (`ov07`) — Line & Clustered Column Combo Chart** | X-axis: `DimDate[YearMonth]` (sorted chronologically). Columns (left Y-axis): `Total Complaints`. Line (right Y-axis): `Fraud Dispute %`. | Dual-axis trajectory showing **how complaint volume (teal bars)** and **keyword-flagged fraud share (crimson line)** moved month by month from `2023-01` to `2026-12`. Look for the `Credit card` taxonomy start in August 2023, the vertical surge in `2025-01` (`62,386` complaints—an extreme outlier), and the sharp right-edge drop in `2026-12` (`1,699`, caused by partial 11-day coverage). | Annual totals: `2023: 57,005` (incomplete `Credit card` before `2023-08-17`); `2024: 83,440` (`+46.4%` not fully comparable to 2023); `2025: 177,092 (+112.2%)`; `2026 (to Dec 11): 144,758`. Peak month: `2025-01 (62,386)`. |
| **Top-Right (`ov08`) — Horizontal Clustered Bar Chart (Amber)** | Y-axis: `DimCompany[InstitutionType]`. X-axis: `Total Complaints` (sorted descending). | Compares the three institution categories. Highlights that just 4 FinTech/P2P platforms generate nearly a third of all complaints alongside the 6 largest US retail banks. | `Tier-1 Bank: 277,840 (60.1%)`; `FinTech & P2P: 141,328 (30.6%)`; `Credit & Bureau: 43,127 (9.3%)`. |
| **Bottom-Left (`ov09`) — Horizontal Clustered Bar Chart (Teal)** | Y-axis: `DimProduct[ProductShort]`. X-axis: `Total Complaints` (sorted descending). | Shows volume concentration across the 4 retail banking products. Clicking any bar cross-filters the entire page (e.g., clicking *Money Transfer & P2P* immediately isolates the Jan 2025 spike). | `Credit Card: 170,434 (36.9%)`; `Checking & Savings: 157,714 (34.1%)`; `Money Transfer & P2P: 122,312 (26.5%)`; `Mortgage: 11,835 (2.6%)`. |
| **Bottom-Right (`ov10`) — Horizontal Clustered Bar Chart (Dark Teal) + `TT_Company` Tooltip** | Y-axis: `DimCompany[CompanyName]`. X-axis: `Total Complaints` (sorted descending). Hover triggers hidden `TT_Company`. | Ranks all 12 institutions by total complaint volume. Hovering any bar pops up the `TT_Company` mini-dashboard with that firm's relief rate, fraud share, and monthly trend. | Top 3: `Block (Cash App): 66,117`; `JPMorgan Chase: 60,164`; `Wells Fargo: 56,344`. Bottom 2: `Equifax: 19,179`; `American Express: 17,579`. |

---

### Page 2: `US Geo Risk` (State Footprint & Population-Normalized Risk)

**Goal of This Page:** Show where complaints occur geographically while explicitly correcting for population size so small high-risk jurisdictions are not hidden behind populous states like California and Texas.

| Position & Visual Type | Data Fields / Measures | What We Want to Show & How to Read It | Verified Numbers (Unfiltered) |
|---|---|---|---|
| **Top Ribbon (`go06`) — 4-Card KPI Strip** | `States Covered`, `Total Complaints`, `Complaints per 100k`, `Monetary Relief %` | Geographic summary across all 52 mapped jurisdictions (`50 states + DC + PR`). **Transparency note:** This KPI strip does not exclude `"OTHER"` (`5,230` rows), so national `Complaints per 100k` reads `134.7` (vs. `133.1` excluding `"OTHER"`—a `+1.5` / `+1.1%` difference). | `52` states/jurisdictions covered; `462,295` complaints; `134.7` per 100k; `12.0%` monetary relief. |
| **Left Hero (`go07`) — Filled Choropleth Map + `TT_State` Tooltip** | Location: `DimState[FullLocation]`. Legend/Color: `DimState[CensusRegion]`. Tooltips: `Total Complaints`, `Complaints per 100k`, `Monetary Relief %`, `Fraud Dispute %` + custom `TT_State` page. Visual filter: `StateCode <> "OTHER"`. | Displays the US footprint grouped by US Census Region (*South*, *West*, *Northeast*, *Midwest*, *Territory*). Hovering over any state opens the `TT_State` card showing that state's complaint count, per-100k density, monetary relief rate, and product breakdown. | Covers `52` jurisdictions (`457,065` mapped rows; `5,230` `"OTHER"` rows excluded from map). |
| **Top-Right (`go08`) — Horizontal Clustered Bar Chart (Crimson) + `TT_State` Tooltip** | Y-axis: `DimState[StateName]`. X-axis: `Complaints per 100k` (sorted descending). Visual filter: `StateCode <> "OTHER"`. | **The analytical centerpiece of Page 2:** Replaces raw population volume with 4-year complaint density per 100,000 US Census residents. While California (`66,618`) and Texas (`47,377`) lead raw volume, per-capita ranking exposes **District of Columbia**, **Nevada**, and **Georgia** as the highest-intensity risk hotspots. | Top per-100k: `DC: 302.5 (2,124 cases)`; `Nevada: 205.9 (6,729)`; `Georgia: 197.2 (22,052)`; `Florida: 185.5 (43,366)`; `New York: 185.5 (36,847)`; `Delaware: 174.2`; `New Jersey: 169.4`; `California: 168.9 (66,618)`. |
| **Bottom-Right (`go09`) — Horizontal Clustered Bar Chart (Teal)** | Y-axis: `DimState[CensusRegion]`. X-axis: `Total Complaints` (sorted descending). Visual filter: `StateCode <> "OTHER"`. | Aggregates raw volume by macro US Census Region to support regional compliance staffing decisions. | `South: 194,099` (`10.4%` relief); `West: 110,277` (`15.0%` relief); `Northeast: 83,200` (`13.8%` relief); `Midwest: 68,837` (`10.1%` relief); `Territory/PR: 652` (`11.5%` relief). |

---

### Page 3: `Bank & FinTech SLA` (Institution Benchmarking, Relief & Risk Matrix)

**Goal of This Page:** Expose the structural divergence between **procedural timeliness** (`SLA Timely %`, nearly 100% everywhere) and **substantive consumer reimbursement** (`Monetary Relief %`, ranging from `0.0%` to `31.6%`, computed across all complaints including `In progress`), while comparing institution peers cautiously across volume and keyword-flagged fraud share.

| Position & Visual Type | Data Fields / Measures | What We Want to Show & How to Read It | Verified Numbers (Unfiltered) |
|---|---|---|---|
| **Top Ribbon (`sl06`) — 5-Card KPI Strip** | `SLA Timely %`, `Late Responses`, `Monetary Relief Cases`, `Monetary Relief %`, `Avg Dispatch Lag (Days)` | Juxtaposes procedural compliance (`99.57%` timely, `2,003` late, `0.95` days CFPB routing lag) directly against financial remediation (`55,647` monetary relief cases = `12.0%` across all complaints including open `In progress` cases). | `99.57%` SLA timely; `2,003` late responses; `55,647` monetary relief cases; `12.0%` monetary relief rate; `0.95` days avg dispatch lag. |
| **Top Hero (`sl07`) — Bubble Scatter Plot (Risk Matrix) + `TT_Company` Tooltip** | Details/Bubbles: `DimCompany[CompanyName]`. Legend/Color: `DimCompany[InstitutionType]`. X-axis: `Total Complaints`. Y-axis: `Monetary Relief %`. Bubble Size: `Fraud Dispute %`. Hover triggers `TT_Company`. | Maps all 12 institutions simultaneously on **4 dimensions**: volume (left-to-right), consumer cash reimbursement (bottom-to-top), keyword-flagged fraud share (bubble area), and business model (color). **How to read carefully:** *Bottom-right large bubbles* combine high complaint volume, high keyword-flagged fraud share, and low monetary relief (e.g., **Block/Cash App**); *Top-middle/right* show higher reimbursement peers (**Bank of America**, **Citibank**). **Important caution:** Do **not** conclude that FinTechs are objectively "2.7x riskier"—the aggregate `24.0%` vs. `8.9%` keyword-proxy gap depends heavily on **product mix** (FinTechs skew toward P2P transfers where CFPB uses an explicit `"Fraud or scam"` label), and within *Money Transfer & P2P* the comparison changes (see Section 7.2). | Aggregate **FinTech & P2P**: `24.0%` keyword-flagged fraud share (product-mix dependent), `4.1%` monetary relief. Aggregate **Tier-1 Bank**: `8.9%` keyword-flagged fraud share, `16.6%` monetary relief. |
| **Bottom (`sl08`) — Multi-Metric Matrix Scorecard** | Rows: `DimCompany[CompanyName]` -> `DimCompany[InstitutionType]`. Columns: `Total Complaints`, `Monetary Relief %`, `Non-Monetary Relief %`, `SLA Timely %`, `Fraud Dispute %`, `Avg Dispatch Lag (Days)`, `Company Risk Rank`. Sorted descending by `Total Complaints`. | Auditable side-by-side peer scorecard allowing exact numerical comparison across all 12 firms. Note that `Company Risk Rank` ranks institutions **strictly by complaint count (`Total Complaints`)**, not by an overall risk score. **Important Drill-through Note:** Because Page 6 (`Institution Deep-Dive`) currently binds two separate tables (`DimCompany[CompanyName]` + `DimProduct[ProductShort]`), right-clicking a company row in Power BI Desktop may not display the `Drill through` menu unless `ProductShort` is also in context or removed from Page 6's drill-through well (see Section 7.7). | Highlights: `Block (Cash App)`: `66,117` vol, `0.1%` MonRel, `98.72%` SLA, `22.4%` fraud-keyword; `Bank of America`: `49,235` vol, `31.6%` MonRel, `98.73%` SLA, `12.9%` fraud-keyword; `Citibank`: `43,682` vol, `26.8%` MonRel, `100.00%` SLA, `3.1%` fraud-keyword; `PayPal / Venmo`: `26,774` vol, `15.2%` MonRel, `99.98%` SLA, `36.6%` fraud-keyword; `Zelle (EWS)`: `23,287` vol, `0.0%` MonRel, `99.99%` SLA, `12.1%` fraud-keyword. |

---

### Page 4: `Product & Fraud Risk` (Product-to-Issue Risk Concentration)

**Goal of This Page:** Decompose total complaints into specific root-cause issues and contrast **volume-heavy products** against **fraud-intensive products**.

| Position & Visual Type | Data Fields / Measures | What We Want to Show & How to Read It | Verified Numbers (Unfiltered) |
|---|---|---|---|
| **Top Ribbon (`pr06`) — 4-Card KPI Strip** | `Fraud Disputes`, `Fraud Dispute %`, `Total Complaints`, `Monetary Relief %` | Tracks the exact subset of disputes flagged by our keyword fraud proxy relative to the full portfolio. | `58,915` fraud-flagged disputes (`12.7%` of `462,295`); `12.0%` overall monetary relief. |
| **Left Hero (`pr07`) — Hierarchical Treemap** | Group (color block): `DimProduct[ProductShort]`. Details (nested rectangles): `FactComplaints[Issue]`. Values (area): `Total Complaints`. | Visualizes two levels at once—**which product** a complaint belongs to (major colored blocks) and **which exact issue** dominates inside each product (nested tiles). Larger rectangle area = more complaints. Clicking any tile cross-filters the top-right Issue chart and bottom-right Fraud % chart. | Largest nested combinations: *Checking & Savings -> Managing an account*; *Money Transfer & P2P -> Other transaction problem* and *Fraud or scam*; *Credit Card -> Problem with a purchase shown on your statement*. |
| **Top-Right (`pr08`) — Horizontal Clustered Bar Chart (Teal)** | Y-axis: `FactComplaints[Issue]`. X-axis: `Total Complaints` (sorted descending). | Ranks specific consumer issues across all selected products. Reveals operational friction (*Managing an account*, *Other transaction problem*, *Statement purchase disputes*) alongside explicit *Fraud or scam* reports. | Top 5 Issues: `Managing an account: 91,578 (19.8%)`; `Other transaction problem: 57,753 (12.5%)`; `Problem with a purchase shown on your statement: 48,362 (10.5%)`; `Fraud or scam: 24,387 (5.3%)`; `Problem with a lender or other company charging your account: 21,969 (4.8%)`. |
| **Bottom-Right (`pr09`) — Horizontal Clustered Bar Chart (Crimson)** | Y-axis: `DimProduct[ProductShort]`. X-axis: `Fraud Dispute %` (sorted descending). | Compares keyword-detected fraud share across the 4 product lines. Shows that **Money Transfer & P2P** carries dramatically higher explicit fraud/scam tagging than deposit accounts or cards. **Must pair with Limitation 7.2:** Credit Cards appear at `0.3%` largely because CFPB labels card billing disputes as *"Problem with a purchase shown on your statement"* rather than using the word *"fraud"*. | `Money Transfer & P2P: 32.0%`; `Checking & Savings: 12.2%`; `Credit Card: 0.3%` (keyword proxy undercount); `Mortgage: 0.1%`. |

---

### Page 5: `Channels & Escalation` (Intake Channels, Outcomes & Vulnerable Consumers)

**Goal of This Page:** Examine **how** complaints arrive (submission channel), **how** they end (company outcome), whether certain channels achieve higher financial relief, and where protected consumer groups (*Older Americans* and *Servicemembers*) are most exposed.

| Position & Visual Type | Data Fields / Measures | What We Want to Show & How to Read It | Verified Numbers (Unfiltered) |
|---|---|---|---|
| **Top Ribbon (`ch06`) — 4-Card KPI Strip** | `Total Complaints`, `Vulnerable Consumer Cases`, `Vulnerable Share %`, `In Progress Backlog` | Tracks CFPB-tagged vulnerable cases (`64,748` = `14.0%`; absence of a tag does not prove absence of vulnerability) and open unresolved cases (`9,125` `In progress`). | `462,295` total; `64,748` tagged vulnerable cases (`14.0%`); `9,125` in-progress backlog (`1.97%`). |
| **Top-Left (`ch07`) — Horizontal Clustered Bar Chart (Teal)** | Y-axis: `FactComplaints[SubmittedVia]`. X-axis: `Total Complaints` (sorted descending). | Shows intake volume by channel. Over 9 out of 10 complaints arrive via the CFPB public web portal. | `Web: 424,611 (91.8%)`; `Phone: 17,553 (3.8%)`; `Referral: 16,475 (3.6%)`; `Postal mail: 3,656 (0.8%)`. |
| **Top-Right (`ch08`) — Horizontal Clustered Bar Chart (Amber)** | Y-axis: `FactComplaints[SubmittedVia]`. X-axis: `Monetary Relief %` (sorted descending). | Tests whether all channels produce equal financial outcomes. **Key insight:** Although `Web` drives `91.8%` of volume, **regulatory Referrals (`17.5%`)** and **Phone (`14.4%`)** achieve noticeably higher monetary relief rates than `Web` (`11.7%`). | `Referral: 17.5%`; `Phone: 14.4%`; `Postal mail: 14.0%`; `Web: 11.7%`. |
| **Bottom-Left (`ch09`) — Horizontal Clustered Bar Chart (Slate)** | Y-axis: `FactComplaints[Outcome]`. X-axis: `Total Complaints` (sorted descending). | Shows the final resolution status reported by institutions. Demonstrates that **77.1%** of consumers receive only a written explanation with no financial or non-financial remedy. | `Closed with explanation: 356,558 (77.13%)`; `Closed with monetary relief: 55,647 (12.04%)`; `Closed with non-monetary relief: 40,947 (8.86%)`; `In progress: 9,125 (1.97%)`; `Untimely response: 18 (0.00%)`. |
| **Bottom-Right (`ch10`) — Product Escalation Matrix** | Rows: `DimProduct[ProductShort]`. Columns: `Total Complaints`, `Monetary Relief %`, `Non-Monetary Relief %`, `Fraud Dispute %`, `SLA Timely %`, `Vulnerable Share %`. Sorted descending by `Total Complaints`. | Cross-tabulates every major risk and consumer-protection metric by product. Highlights that **Mortgage**—despite having the smallest volume (`11,835`)—has by far the highest **Vulnerable Consumer Share (`28.9%`)** and the lowest **Monetary Relief % (`2.7%`)**. | `Credit Card`: `16.3%` MonRel, `16.4%` NonMon, `15.9%` Vuln; `Checking & Savings`: `14.1%` MonRel, `5.0%` NonMon, `14.0%` Vuln; `Money Transfer & P2P`: `4.2%` MonRel, `3.8%` NonMon, `9.9%` Vuln; `Mortgage`: `2.7%` MonRel, `4.4%` NonMon, `28.9%` Vuln. |

---

### Page 6: `Institution Deep-Dive` (Dedicated Drill-Through Detail Page)

**Goal of This Page:** Provide a focused, single-entity diagnostic workspace (monthly trajectory vs. prior year, top root causes, and outcome distribution) without cluttering the executive summary pages.

- **Page Configuration (`p0600000000000000006/page.json`):** Configured as a Power BI `Drillthrough` page binding two fields: `DimCompany[CompanyName]` and `DimProduct[ProductShort]`.
- **Visual Inventory:**
  1. **Top-Left (`dd01`) — Back Action Button (`actionButton`):** Built-in `Back` navigation button returning the presenter to the previous page (`Ctrl+Click` in Desktop).
  2. **Top-Center (`dd02`) — Dynamic Header Card:** Displays `Drillthrough Header` (`"Deep-Dive: <CompanyName or ProductShort>"`).
  3. **Top-Right (`dd03`) — 4-Card KPI Strip:** `Total Complaints`, `Monetary Relief %`, `SLA Timely %`, `Fraud Dispute %` scoped to the active drill-through filter.
  4. **Middle Full-Width (`dd04`) — Multi-Series Line Chart:** X-axis: `DimDate[YearMonth]`; Y-axis: `Total Complaints` vs. `Complaints PY`. Lets the viewer inspect month-by-month acceleration against the exact same month one year earlier for a single bank or product.
  5. **Bottom-Left (`dd05`) — Horizontal Bar Chart (Teal):** `FactComplaints[Issue]` × `Total Complaints` (top issues for the selected entity).
  6. **Bottom-Right (`dd06`) — Horizontal Bar Chart (Amber):** `FactComplaints[Outcome]` × `Total Complaints` (resolution breakdown for the selected entity).
- **Operational Note for Live Demo:** See **Section 7.7** regarding why right-clicking a company on `Bank & FinTech SLA` may not open Drill-through when two fields from different tables are bound, and how to demonstrate this page cleanly via its Filters pane if needed without modifying the model beforehand.

---

### Page 7: `Measure Check` (DAX Audit & Inactive `USERELATIONSHIP` Verification Page)

**Goal of This Page:** Give the professor a transparent, spreadsheet-style audit table to verify that every DAX time-intelligence measure (`PY`, `YoY %`, `YTD`, `YTD PY`), rate measure (`SLA Timely %`, `Monetary Relief %`, `Fraud Dispute %`), and our inactive-date relationship (`USERELATIONSHIP`) calculate accurately with zero formula errors.

- **Visual Inventory:**
  1. **Top Banner (`mc01`):** Title banner describing the DAX audit scope (`Active DateReceived vs. Inactive DateSent (USERELATIONSHIP), YoY, YTD & SLA Metrics`).
  2. **Full-Page Matrix (`mc02`, `pivotTable`):**
     - **Rows (Expandable Hierarchy):** `DimDate[Year]` -> `DimDate[MonthName]` (properly sorted January–December via `MonthNumber`).
     - **10 Columns:** `Total Complaints`, `Complaints PY`, `YoY Change %`, `Complaints YTD`, `Complaints YTD PY`, `Complaints by Date Sent`, `SLA Timely %`, `Monetary Relief %`, `Fraud Dispute %`, `Avg Dispatch Lag (Days)`.
- **How to Read & Defend This Page:**
  - Compare `Total Complaints` (counted by `DateReceivedKey`, active relationship) side-by-side with `Complaints by Date Sent` (counted by `DateSentKey` via `USERELATIONSHIP`). Small month-boundary shifts occur whenever a complaint is received on the last day of a month (e.g., Jan 31) and dispatched by CFPB on the 1st of the next month (Feb 1), while the grand total across the full window stays identical (`462,295`).
  - **Verified Behavior & Caveats on `Measure Check` (Windows PBIX):** (1) In row `2026`, **`Complaints YTD = 144,758`**, **`Complaints YTD PY = 177,092` (full 2025)**, and annual **`YoY Change % = -18.3%`**—because the DAX formula evaluates `MAX(DimDate[Date])` on the calendar table, `Complaints YTD PY` does **not** cut off 2025 at December 11, so this is **not a same-date comparison** (2026 is incomplete); (2) **`YTD YoY Growth %` is not present in the `Measure Check` matrix** (it exists in `_Measures`, but is not among the 10 columns of `mc02`).

---

### Pages 8 & 9 (Hidden Report-Page Tooltips): `TT_Company` and `TT_State`

Both pages are sized at **`440 × 300 px`** and marked `HiddenInViewMode` (`type: "Tooltip"`). They do not clutter the bottom tab bar in reading mode; instead, Power BI renders them dynamically whenever the user hovers over a linked chart.

| Hidden Tooltip Page | Triggered From | Visual Contents | Purpose |
|---|---|---|---|
| **Page 8: `TT_Company`** (`t0100000000000000001`) | Hovering any company bar on Page 1 (`ov10`) or any bubble on Page 3 (`sl07`) | 1. Dynamic header (`Tooltip Company Header`)<br>2. 3-KPI strip (`Total Complaints`, `Monetary Relief %`, `Fraud Dispute %`)<br>3. Mini monthly trend line (`DimDate[YearMonth]` × `Total Complaints`) | Lets the audience instantly inspect an institution's 4-year trend and relief/fraud trade-off without leaving the main page. |
| **Page 9: `TT_State`** (`t0200000000000000002`) | Hovering any state on Page 2's US Map (`go07`) or Per-100k Bar Chart (`go08`) | 1. Dynamic header (`Tooltip State Header`)<br>2. 3-KPI strip (`Total Complaints`, `Complaints per 100k`, `Monetary Relief %`)<br>3. Mini horizontal bar chart (`DimProduct[ProductShort]` × `Total Complaints`) | Reveals whether a high-risk state (e.g., DC, NV, GA) is driven by Credit Cards, Checking, or P2P transfers in a single hover. |

---

## 6. Evidence Audit: Verified Findings vs. Assumptions

To maintain academic rigor, the table below strictly separates **directly verified facts** (confirmed from project CSVs, Power Query M, TMDL, and PBIR JSON) from **assumptions or external interpretations** that cannot be proved from this dataset alone.

### 6.1 Verified Findings (Directly Evidenced in Project Files)

| # | Verified Finding | Exact Project Evidence Source |
|---|---|---|
| 1 | Local extract snapshot (`Dec 12, 2026`) contains **462,295 unique complaints** (`2023-01-01` to `2026-12-11`) across 12 institutions and 4 exact product labels (`56.9%` of `812,039` complaints across those 4 product labels at extraction time, vs. `16.62M` in the broader CFPB archive dominated by credit reporting). This is a static snapshot, not a guarantee of the full current live CFPB database. | `data/cfpb_raw_complaints_2023_2026.csv`, `fetch_cfpb_data.py`, `ENDTERM_DEFENSE_GUIDE.md` |
| 2 | Annual extract totals: `57,005` (2023, with `Credit card` starting only on `2023-08-17`), `83,440` (2024; `+46.4%` vs. 2023 is **not** comparable real growth), `177,092` (2025, `+112.2%`), and `144,758` (2026 through Dec 11). **Verified in Windows PBIX (`Measure Check`, row `2026`):** `Complaints YTD = 144,758`, `Complaints YTD PY = 177,092` (full 2025), and annual `YoY Change % = -18.3%`—not a same-date comparison because 2026 is incomplete (raw CSV Jan 1–Dec 11 comparison vs. 2025's `169,665` is `-14.7%`). | `data/cfpb_raw_complaints_2023_2026.csv`, `_Measures.tmdl`, Windows PBIX (`Measure Check`) |
| 3 | The **January 2025 spike (`62,386` complaints in a single month)** was heavily concentrated: **`76.6%` (`47,799` cases)** came from just two firms—**Block, Inc. (`31,078`)** and **Early Warning Services / Zelle (`16,721`)**—overwhelmingly in `Money transfer` (`48,731`) and `Other transaction problem` (`42,257`). | `data/cfpb_raw_complaints_2023_2026.csv` |
| 4 | **Peer-Group Contrast (Within Our 12-Firm Scope, Product-Mix Dependent):** In aggregate across all 4 products, the 4 FinTech/P2P platforms show **`24.0%` keyword-flagged fraud share** and **`4.1%` monetary relief**, whereas the 6 Tier-1 banks show **`8.9%` keyword-flagged fraud share** and **`16.6%` monetary relief**. Because `Fraud Dispute %` is a keyword proxy heavily shaped by product mix—and the comparison changes within *Money Transfer & P2P*—this must **not** be presented as proof that FinTechs are "2.7x riskier". | `data/cfpb_raw_complaints_2023_2026.csv`, `data/dim_companies_reference.csv`, `FactComplaints.tmdl` |
| 5 | **Population normalization changes geographic rankings:** Raw volume leaders are CA (`66,618`), TX (`47,377`), FL (`43,366`), NY (`36,847`), GA (`22,052`); per-100k leaders are **DC (`302.5`)**, **Nevada (`205.9`)**, and **Georgia (`197.2`)** vs. California (`168.9`) and Texas (`151.4`). | `data/cfpb_raw_complaints_2023_2026.csv`, `data/dim_us_states_reference.csv`, `_Measures.tmdl` |
| 6 | **Timely response is not resolution:** `99.57%` (`460,292`) have `Timely response? = "Yes"`, yet `76.79%` (`355,015`) of all complaints are *Timely + Closed with explanation only*, and **`9,125` (`1.97%`) are `In progress` (still unresolved) yet marked `Timely = Yes`**. | `data/cfpb_raw_complaints_2023_2026.csv`, `FactComplaints.tmdl` |
| 7 | **Zero AI attribution markers in project artifacts:** Read-only inspection of CSV data, Power Query M, TMDL definitions, PBIR JSON, and Python scripts confirmed zero synthetic AI watermarks or AI-generated rows; the `462,295` rows are a point-in-time extract snapshot from the official CFPB API. | `FactComplaints.tmdl`, `Dim*.tmdl`, `_Measures.tmdl`, `fetch_cfpb_data.py` |

### 6.2 Assumptions & Unverified External Context (Must Be Stated Honestly)

| # | Statement / Context | Why It Is an Assumption (Not Proved by Our Data) |
|---|---|---|
| 1 | **Causes of the January 2025 Block + Zelle surge** (e.g., regulatory enforcement publicity, social-media campaigns, viral templates, or operational outages). | Our CSV confirms *who* (`Block` + `Zelle`) and *what* (`Money transfer` / `Other transaction problem`), but CFPB structured fields do not include external root-cause proof without reading consumer narratives or CFPB press releases. |
| 2 | **Why FinTechs grant lower monetary relief than Tier-1 banks** (e.g., authorized P2P scam liability rules under Regulation E vs. unauthorized card fraud protections under Regulation Z, or smaller customer-remediation budgets). | Financially plausible industry context, **not** directly proved by the structured CFPB table (which does not record legal fault, Regulation E/Z applicability, or dollar amounts lost). |
| 3 | **True complaint rate per customer / per transaction.** | CFPB does not publish customer counts or transaction volumes per bank. Therefore, Block (`66.1K`) having more complaints than Amex (`17.6K`) measures **raw complaint volume**, not necessarily a higher complaint rate per active user. |
| 4 | **Whether `Closed with explanation` means the consumer lost unfairly.** | CFPB does not validate the factual merits of every complaint. Some `Closed with explanation` cases may reflect valid bank policy, duplicate submissions, or misunderstandings, while others reflect unresolved consumer grievances. |
| 5 | **Population denominator accuracy for 2023, 2025, and 2026.** | `DimState[Population2024]` applies a static 2024 US Census estimate across all four years (`2023–2026`), assuming minor year-to-year state population shifts do not materially alter relative state rankings. |

---

## 7. Important Methodological Limitations & Metric Caveats

Presenting these limitations proactively demonstrates analytical maturity and directly prevents misinterpretation by stakeholders.

### 7.1 Selected Scope, Extract Snapshot & 2023–2024 Taxonomy Break
- **Purposive Scope:** Our report intentionally scopes to **12 major institutions** (6 Tier-1 banks, 4 FinTech/P2P platforms, 2 credit/bureau benchmarks) and **4 exact retail banking & payment product labels**, excluding thousands of smaller US banks, credit unions, and the `14.11M` *Credit reporting* complaints (`~85%` of the broader CFPB archive).
- **Static Extract Snapshot:** The `462,295` rows represent a **point-in-time extract snapshot** pulled on December 12, 2026—**not** a guarantee of the full current live CFPB database (where records are continuously added, updated, or reclassified).
- **2023 vs. 2024 Non-Comparability (`2023-08-17`):** In our local extract, `Credit card` records start on **August 17, 2023** because CFPB previously used the combined label `"Credit card or prepaid card"`. Therefore, **2023 and 2024 are not fully comparable**, and `+46.4%` (`2023 -> 2024`) must **not** be interpreted as real complaint growth.
- **Implication:** Group averages (`Tier-1 Bank` vs. `FinTech & P2P`) describe **our 12 benchmark peers in this extract snapshot**, not the entire US banking industry.

### 7.2 Keyword-Based Fraud Proxy Is Not Objective Risk (Product-Mix & Taxonomy Effects)
- `IsFraudFlag` is a **keyword proxy, not an objective measure of fraud risk**: it flags rows only when `Issue` or `Sub-issue` contains one of 8 substrings (`fraud`, `scam`, `unauthorized`, `identity theft`, `not authorized`, `stolen`, `phishing`, `imposter`). Note also that the literal string `"None"` in `Sub-issue` or `Issue` represents a **missing value**, not a real category.
- **Product-Mix Confounding (`FinTech 24.0%` vs. `Tier-1 Bank 8.9%`):** The aggregate FinTech vs. Bank gap depends heavily on **product mix**—FinTechs are concentrated in *Money Transfer & P2P* (where CFPB provides an explicit `"Fraud or scam"` issue, `24,387` cases), whereas Tier-1 banks carry large volumes of *Credit Card* disputes filed under `"Problem with a purchase shown on your statement"` (`48,362` cases), `"Other features, terms, or problems"` (`20,373`), and `"Fees or interest"` (`16,385`) without matching our 8 keywords (leaving Credit Cards at `0.3%` and Mortgages at `0.1%`).
- **Comparison Changes Inside Money Transfers:** When compared strictly within *Money Transfer & P2P*, the FinTech vs. Bank comparison changes substantially. **Do not claim that FinTechs are "2.7x riskier" than banks** based on the aggregate keyword proxy.

### 7.3 Incomplete 2026 Data, `Complaints YTD PY` Formula Caveat & `Measure Check` Columns
- Data extraction ended on **December 11, 2026**, leaving `20` calendar days missing from December 2026 (`2026-12` has only `1,699` rows vs. `14,652` in `2026-11`), creating an artificial cliff on monthly charts (`Page 1`, `Page 6`, `TT_Company`).
- Unadjusted full-year `YoY Change %` for `2026` reads **`-18.3%`** (`144,758` vs. `177,092`), whereas comparing raw Jan 1 – Dec 11 counts in the CSV yields **`-14.7%`** (`144,758` vs. `169,665`).
- **Two Verified DAX / Report Caveats (Windows PBIX -> `Measure Check`):**
  1. **Confirmed behavior of `Complaints YTD PY` on row `2026`:** `Complaints YTD = 144,758`, **`Complaints YTD PY = 177,092` (full 2025)**, and annual **`YoY Change % = -18.3%`**. Because the formula uses `MAX(DimDate[Date])` from the calendar table rather than fact dates, it does **not** cut off 2025 at December 11—therefore this is **not a same-date comparison**, as 2026 is incomplete.
  2. **`YTD YoY Growth %` is not displayed in the `Measure Check` matrix (`mc02`):** it is defined in `_Measures`, but the 10 columns shown on `Measure Check` do not include it.

### 7.4 `Timely response?` (`SLA Timely %`) Is NOT Resolution or Customer Satisfaction
This is the single most misleading metric in CFPB data if read naively. Our verified cross-tabulation across all `462,295` rows proves why:

| `Outcome` (`Company response to consumer`) | `Timely = Yes` | `Timely = No` | Total Rows | Share of Total |
|---|---:|---:|---:|---:|
| `Closed with explanation` | 355,015 (`76.79%`) | 1,543 (`0.33%`) | 356,558 | 77.13% |
| `Closed with monetary relief` | 55,289 (`11.96%`) | 358 (`0.08%`) | 55,647 | 12.04% |
| `Closed with non-monetary relief` | 40,863 (`8.84%`) | 84 (`0.02%`) | 40,947 | 8.86% |
| **`In progress` (Still Unresolved!)** | **`9,125` (`1.97%`)** | `0` (`0.00%`) | `9,125` | `1.97%` |
| `Untimely response` | `0` (`0.00%`) | `18` (`0.00%`) | `18` | `0.00%` |
| **Grand Total** | **460,292 (`99.57%`)** | **2,003 (`0.43%`)** | **462,295** | **100.00%** |

**Three Crucial Takeaways From This Table:**
1. **`SLA Timely %` (`99.57%`) measures only procedural speed**—that the institution responded to CFPB within the standard 15-day window (or sent an "In progress" interim notice within 15 days). It does **not** mean the customer got their money back or was satisfied.
2. **Open `In progress` cases (`9,125`) are counted as Timely = Yes** *and* sit inside the denominator of `Monetary Relief %` (slightly depressing relief rates for recent months whose cases have not closed yet).
3. **The `Outcome` bar chart (`Page 5`) shows only `18` rows labeled `"Untimely response"`**, hiding `99.1%` of the **`2,003` true late responses** (`Timely = No`), because most late responses eventually close and get overwritten with `Closed with explanation` or relief statuses. Always use `Late Responses` (`2,003`) from `Page 3`, never the `18` rows in `Outcome`.

**Additional Metric & Tag Caveats to Keep in Mind:**
- **`Monetary Relief %` denominator:** Calculated across **all** complaints—including still-open `In progress` cases (`9,125`)—not only closed complaints.
- **Vulnerability tags (`ConsumerTag` / `Vulnerable Share %`):** Absence of a CFPB tag (`"Standard Consumer"`) is **not proof** that the consumer is not vulnerable; tags are optional/incomplete indicators.
- **`Company Risk Rank`:** Despite the word *Risk* in the measure name, it ranks companies **solely by complaint count (`Total Complaints`)**, not by composite risk.
- **Literal `"None"` strings:** In `Sub-issue` and `Issue`, the text string `"None"` means **missing value**.

### 7.5 `Avg Dispatch Lag (Days)` Is CFPB Forwarding Speed, Not Bank Resolution Time
- `DispatchLagDays = MAX(0, DateSent - DateReceived)` averages **`0.95` days**.
- CFPB's public dataset does **not** contain a `"Date Closed"` column. Therefore, `Avg Dispatch Lag (Days)` measures how fast **CFPB** forwarded the ticket to the company—**not** how many days the bank spent investigating or paying the customer.

### 7.6 `Complaints per 100k`: 4-Year Cumulative Rate & `1.13%` `"OTHER"` Numerator Bias
- When no year slicer is selected, `Complaints per 100k` divides **4 years of cumulative complaints** (`2023–2026`) by a single-year 2024 population figure. To read an *annual* per-100k rate, select one year (e.g., `2025`) in the Year slicer.
- On Page 2's top KPI card (`go06`), `[Total Complaints]` includes the `5,230` (`1.13%`) `"OTHER"` state rows while `[US Population Covered]` excludes `"OTHER"` (`Population2024 = 0`). That makes the national KPI card display **`134.7`** per 100k instead of **`133.1`** (`+1.5` / `+1.14%` numerator bias). Individual state bars (`go08`) and state tooltips (`TT_State`) are **not** affected because they filter to one specific state at a time.

### 7.7 Windows `.pbix` Copy: Neutralized Visual Titles & Multi-Table Drill-Through Behavior
- **Neutralized Titles:** When transferring/saving the PBIP report to the Windows `.pbix` copy, some long narrative titles were replaced by shorter/neutral labels. Use **Section 5** of this guide to map every chart unambiguously by page, screen position, chart type, and fields.
- **Drill-Through Caveat (`Page 6`):** In the PBIP definition (`p0600000000000000006/page.json`), `Institution Deep-Dive` defines two Drill-through fields from two different dimension tables: `DimCompany[CompanyName]` and `DimProduct[ProductShort]`. In Power BI Desktop, binding drill-through fields across two unrelated dimensions can prevent the right-click **Drill through** context menu from appearing on visuals that only display `CompanyName` (such as `sl08`, the `Bank & FinTech SLA` matrix scorecard).
  - *Workaround during defense (without altering the model):* Navigate directly to the `Institution Deep-Dive` tab and select any company or product in the right-hand **Filters** pane—all 6 visuals and the dynamic `Drillthrough Header` update immediately.

---

## 8. Accessible Step-by-Step Glossary of BI, DAX & Domain Terms

Written in plain English so every team member can explain technical terms confidently during Q&A.

| Term | Plain-English Meaning | How We Used It in This Project |
|---|---|---|
| **CFPB** | **Consumer Financial Protection Bureau** — the US federal government agency that collects consumer complaints against banks, card issuers, and FinTechs and forwards them for mandatory company response. | Official primary source of all `462,295` records (`2023–2026`). |
| **Star Schema (Kimball Model)** | A clean database/BI layout with one central **Fact** table (events/transactions) surrounded by descriptive **Dimension** tables (Who, What, Where, When), connected by 1-to-Many single-direction arrows. | `FactComplaints` in the center surrounded by `DimDate`, `DimCompany`, `DimProduct`, and `DimState`. |
| **Fact Table vs. Dimension Table** | A **Fact table** stores measurable events (rows you count or sum, like complaints). A **Dimension table** stores descriptive attributes you filter or group by (bank name, product, state, calendar month). | `FactComplaints` (`462,295` rows) vs. `DimCompany` (`12`), `DimProduct` (`4`), `DimState` (`53`), `DimDate` (`1,461`). |
| **Surrogate Key (`DateKey`)** | A clean numeric ID (like `20250115`) created specifically to join tables reliably instead of joining on messy text or raw timestamps. | `DateReceivedKey` and `DateSentKey` join `FactComplaints` to `DimDate[DateKey]`. |
| **Referential Integrity** | Guaranteeing that every foreign key in the Fact table matches a real row in its Dimension table—preventing `(Blank)` rows in charts and slicers. | Mapping `5,230` unknown/military/territory codes to `"OTHER"` in `FactComplaints` and adding `"OTHER"` to `DimState`. |
| **Power Query (M Language)** | Power BI's built-in ETL (*Extract, Transform, Load*) engine that cleans raw CSV files automatically every time you click **Refresh**. | Parses dates, computes `DispatchLagDays`, normalizes `StateCode`, builds keyword fraud flags, and enforces column types. |
| **Parameter (`DataFolderPath`)** | A reusable variable in Power Query so file paths are stored in one place rather than hardcoded inside every table query. | Set once to `C:\CFPB_Risk_Monitor` (or any teammate's folder) to refresh all 4 CSVs cleanly. |
| **DAX (Data Analysis Expressions)** | Power BI's formula language used to calculate dynamic business metrics on top of the Star Schema. | Powers all `34` explicit measures inside the `_Measures` table. |
| **Measure vs. Calculated Column** | A **Calculated Column** computes row-by-row during refresh and takes RAM (good for slicers/categories like `FraudCategory`). A **Measure** calculates dynamically at query time based on active slicers/filters (essential for ratios like `Monetary Relief %` and `Complaints per 100k`). | Binary flags (`IsFraudFlag`) are created in Power Query; all ratios, YoY, YTD, ranks, and per-100k metrics are DAX Measures. |
| **Implicit vs. Explicit Measure** | **Implicit** = dragging a raw numeric column onto a chart and letting Power BI guess Sum/Average. **Explicit** = writing a named, formatted DAX measure. | `discourageImplicitMeasures` is turned on so every chart uses audited explicit measures from `_Measures`. |
| **Active vs. Inactive Relationship (`USERELATIONSHIP`)** | Power BI allows only **one active** relationship between two tables at a time. A second date column connects via an **inactive** dashed line and is temporarily switched on inside a specific DAX measure using `USERELATIONSHIP(...)`. | `DateReceivedKey` is active by default; `DateSentKey` is inactive and activated by `Complaints by Date Sent` on `Measure Check`. |
| **Time Intelligence (`SAMEPERIODLASTYEAR`, `TOTALYTD`, `DATEADD`)** | Built-in DAX functions that shift a calendar filter backward by a year or month, or accumulate from January 1—requiring a continuous Date table marked as a Date table (`DimDate`). | Used in `Complaints PY`, `YoY Change %`, `Complaints YTD`, `Complaints YTD PY`, and `Complaints PM`. |
| **Slicer & Cross-Filtering** | A **Slicer** is an on-canvas filter widget (like our 4 left-sidebar boxes). **Cross-filtering** means clicking a bar/slice in one chart automatically filters all other charts on that page. | Clicking `FinTech & P2P` on Page 1 immediately recalculates the KPI cards, monthly combo chart, product bars, and company rankings. |
| **Report-Page Tooltip vs. Drill-Through** | A **Report-Page Tooltip** is a mini visual card that pops up automatically on **mouse hover** (`TT_Company`, `TT_State`). **Drill-Through** navigates to a full dedicated detail page (`Institution Deep-Dive`) filtered to a single chosen item. | Both implement **Progressive Disclosure**: high-level clarity first, rich detail on demand. |
| **Choropleth Map & Per-100k Normalization** | A **Choropleth Map** shades geographic regions by a value. **Per-100k Normalization** divides event counts by `(Population / 100,000)` so populous states do not automatically look riskier than smaller states. | Page 2 contrasts raw state totals (`CA`, `TX`) against per-100k intensity (`DC 302.5`, `NV 205.9`, `GA 197.2`). |
| **Treemap** | A space-filling rectangle chart where large colored blocks represent parent groups and nested smaller rectangles represent sub-categories proportional to their size. | Page 4 (`pr07`) maps `ProductShort` -> `Issue` by `Total Complaints`. |
| **Scatter / Bubble Risk Matrix** | A 2D plot comparing two numeric metrics on X and Y, plus a 3rd metric via bubble size and a 4th category via color. | Page 3 (`sl07`): X = `Total Complaints`, Y = `Monetary Relief %`, Size = `Fraud Dispute %`, Color = `InstitutionType`. |
| **SLA (Service Level Agreement) vs. Monetary Relief** | **SLA Timely %** measures only whether the company replied within CFPB's procedural deadline. **Monetary Relief %** measures whether the consumer actually received money back (refund, credit, or reimbursement). | The central business contrast of Page 3: `99.57%` timely SLA vs. `12.04%` monetary relief overall (`4.1%` for FinTechs). |
| **Proxy Metric & Right-Censoring** | A **Proxy Metric** approximates a concept that isn't directly labeled (e.g., keyword matching for fraud). **Right-Censoring** occurs when the final time period is cut off early (`Dec 11, 2026`), causing an artificial drop at the right edge of a trend chart. | Explicitly documented in Sections 7.2 and 7.3 so neither metric is misread as ground truth. |
