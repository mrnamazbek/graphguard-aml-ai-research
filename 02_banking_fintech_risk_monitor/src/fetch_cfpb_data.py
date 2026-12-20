#!/usr/bin/env python3
"""Download 100% real official CFPB 2023-2026 Banking & FinTech complaint data
and generate clean enrichment reference tables (Company & US State Population).

Source: Consumer Financial Protection Bureau (CFPB) Official API
URL: https://www.consumerfinance.gov/data-research/consumer-complaints/
"""

import csv
import json
import os
import subprocess
import time
import urllib.parse
from collections import Counter, defaultdict

OUT_DIR = os.environ.get("CFPB_OUT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(OUT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

PRODUCTS = [
    "Checking or savings account",
    "Credit card",
    "Money transfer, virtual currency, or money service",
    "Mortgage",
]

# 12 iconic institutions: 6 Tier-1 Banks, 4 FinTech/P2P, 2 Credit/Bureau benchmarks
COMPANIES = [
    # (Exact CFPB Legal Name, Clean Display Name, Institution Type, Peer Group, HQ State)
    ("JPMORGAN CHASE & CO.", "JPMorgan Chase", "Tier-1 Bank", "Universal Bank", "NY"),
    ("BANK OF AMERICA, NATIONAL ASSOCIATION", "Bank of America", "Tier-1 Bank", "Universal Bank", "NC"),
    ("WELLS FARGO & COMPANY", "Wells Fargo", "Tier-1 Bank", "Universal Bank", "CA"),
    ("CITIBANK, N.A.", "Citibank", "Tier-1 Bank", "Universal Bank", "NY"),
    ("CAPITAL ONE FINANCIAL CORPORATION", "Capital One", "Tier-1 Bank", "Card & Retail Bank", "VA"),
    ("AMERICAN EXPRESS COMPANY", "American Express", "Tier-1 Bank", "Premium Cards", "NY"),
    ("Block, Inc.", "Block (Cash App)", "FinTech & P2P", "Digital Wallet / P2P", "CA"),
    ("Paypal Holdings, Inc", "PayPal / Venmo", "FinTech & P2P", "Digital Wallet / P2P", "CA"),
    ("Chime Financial Inc", "Chime", "FinTech & P2P", "Neobank", "CA"),
    ("Early Warning Services, LLC", "Zelle (EWS)", "FinTech & P2P", "P2P Payment Rail", "AZ"),
    ("SYNCHRONY FINANCIAL", "Synchrony Financial", "Credit & Bureau", "Retail Credit", "CT"),
    ("EQUIFAX, INC.", "Equifax", "Credit & Bureau", "Credit Bureau", "GA"),
]

# Official US Census Bureau 2024 state population estimates (50 states + DC + PR)
US_STATES = [
    ("AL", "Alabama", "South", "East South Central", 5157699),
    ("AK", "Alaska", "West", "Pacific", 740133),
    ("AZ", "Arizona", "West", "Mountain", 7582384),
    ("AR", "Arkansas", "South", "West South Central", 3088354),
    ("CA", "California", "West", "Pacific", 39431263),
    ("CO", "Colorado", "West", "Mountain", 5957493),
    ("CT", "Connecticut", "Northeast", "New England", 3675069),
    ("DE", "Delaware", "South", "South Atlantic", 1051917),
    ("DC", "District of Columbia", "South", "South Atlantic", 702250),
    ("FL", "Florida", "South", "South Atlantic", 23372215),
    ("GA", "Georgia", "South", "South Atlantic", 11180878),
    ("HI", "Hawaii", "West", "Pacific", 1446146),
    ("ID", "Idaho", "West", "Mountain", 2001619),
    ("IL", "Illinois", "Midwest", "East North Central", 12710158),
    ("IN", "Indiana", "Midwest", "East North Central", 6924275),
    ("IA", "Iowa", "Midwest", "West North Central", 3241488),
    ("KS", "Kansas", "Midwest", "West North Central", 2970606),
    ("KY", "Kentucky", "South", "East South Central", 4588372),
    ("LA", "Louisiana", "South", "West South Central", 4597740),
    ("ME", "Maine", "Northeast", "New England", 1405012),
    ("MD", "Maryland", "South", "South Atlantic", 6263220),
    ("MA", "Massachusetts", "Northeast", "New England", 7136171),
    ("MI", "Michigan", "Midwest", "East North Central", 10140459),
    ("MN", "Minnesota", "Midwest", "West North Central", 5793151),
    ("MS", "Mississippi", "South", "East South Central", 2943045),
    ("MO", "Missouri", "Midwest", "West North Central", 6245466),
    ("MT", "Montana", "West", "Mountain", 1137233),
    ("NE", "Nebraska", "Midwest", "West North Central", 2005465),
    ("NV", "Nevada", "West", "Mountain", 3267467),
    ("NH", "New Hampshire", "Northeast", "New England", 1409032),
    ("NJ", "New Jersey", "Northeast", "Middle Atlantic", 9500851),
    ("NM", "New Mexico", "West", "Mountain", 2130256),
    ("NY", "New York", "Northeast", "Middle Atlantic", 19867248),
    ("NC", "North Carolina", "South", "South Atlantic", 11046024),
    ("ND", "North Dakota", "Midwest", "West North Central", 796568),
    ("OH", "Ohio", "Midwest", "East North Central", 11883304),
    ("OK", "Oklahoma", "South", "West South Central", 4095393),
    ("OR", "Oregon", "West", "Pacific", 4272371),
    ("PA", "Pennsylvania", "Northeast", "Middle Atlantic", 13078751),
    ("RI", "Rhode Island", "Northeast", "New England", 1112308),
    ("SC", "South Carolina", "South", "South Atlantic", 5478831),
    ("SD", "South Dakota", "Midwest", "West North Central", 924669),
    ("TN", "Tennessee", "South", "East South Central", 7227750),
    ("TX", "Texas", "South", "West South Central", 31290831),
    ("UT", "Utah", "West", "Mountain", 3503613),
    ("VT", "Vermont", "Northeast", "New England", 648493),
    ("VA", "Virginia", "South", "South Atlantic", 8811195),
    ("WA", "Washington", "West", "Pacific", 7958180),
    ("WV", "West Virginia", "South", "South Atlantic", 1769979),
    ("WI", "Wisconsin", "Midwest", "East North Central", 5960975),
    ("WY", "Wyoming", "West", "Mountain", 587618),
    ("PR", "Puerto Rico", "Territory", "Caribbean", 3203295),
]


def fetch_company_csv(legal_name: str, idx: int) -> tuple[str, str, int]:
    tmp_path = os.path.join(DATA_DIR, f"_tmp_{idx:02d}.csv")
    if os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 10000:
        with open(tmp_path, encoding="utf-8", errors="replace") as f:
            lines = sum(1 for _ in f) - 1
        return legal_name, tmp_path, lines

    params = [
        ("format", "csv"),
        ("no_aggs", "true"),
        ("date_received_min", "2023-01-01"),
        ("date_received_max", "2026-12-12"),
        ("company", legal_name),
    ]
    for prod in PRODUCTS:
        params.append(("product", prod))
    qs = urllib.parse.urlencode(params)
    url = f"https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/?{qs}"
    for attempt in range(4):
        res = subprocess.run(["curl", "-sS", "--fail", url, "-o", tmp_path])
        if res.returncode == 0 and os.path.getsize(tmp_path) > 1000:
            break
        wait = 6 * (attempt + 1)
        print(f"  [RETRY] {legal_name} attempt {attempt+1} failed, sleeping {wait}s...")
        time.sleep(wait)
    else:
        raise RuntimeError(f"Failed to download {legal_name}")
    with open(tmp_path, encoding="utf-8", errors="replace") as f:
        lines = sum(1 for _ in f) - 1
    return legal_name, tmp_path, lines


def write_reference_tables() -> None:
    comp_path = os.path.join(DATA_DIR, "dim_companies_reference.csv")
    with open(comp_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["CompanyRaw", "CompanyName", "InstitutionType", "PeerGroup", "HQState"])
        for row in COMPANIES:
            w.writerow(row)

    state_path = os.path.join(DATA_DIR, "dim_us_states_reference.csv")
    with open(state_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["StateCode", "StateName", "FullLocation", "CensusRegion", "CensusDivision", "Population2024"])
        for code, name, reg, div, pop in US_STATES:
            w.writerow([code, name, f"{name}, USA", reg, div, pop])


def main() -> None:
    write_reference_tables()
    tmp_files = []
    print("Fetching/reusing 12 institutions from official CFPB API (2023-01-01 to 2026-12-12)...")
    for i, c in enumerate(COMPANIES):
        already = os.path.isfile(os.path.join(DATA_DIR, f"_tmp_{i:02d}.csv")) and os.path.getsize(os.path.join(DATA_DIR, f"_tmp_{i:02d}.csv")) > 10000
        legal, tmp_path, n = fetch_company_csv(c[0], i)
        tag = "CACHED" if already else "FETCHED"
        print(f"  [{tag:7s}] {legal:45s} -> {n:>7,} rows")
        tmp_files.append(tmp_path)
        if not already:
            time.sleep(3)

    # Combine into one clean UTF-8 raw CSV (preserving authentic CFPB columns, deduplicating by Complaint ID)
    raw_out = os.path.join(DATA_DIR, "cfpb_raw_complaints_2023_2026.csv")
    seen_ids = set()
    header = None
    total_rows = 0
    keep_cols = [
        "Complaint ID",
        "Date received",
        "Date sent to company",
        "Company",
        "Product",
        "Sub-product",
        "Issue",
        "Sub-issue",
        "State",
        "ZIP code",
        "Tags",
        "Submitted via",
        "Company response to consumer",
        "Timely response?",
    ]

    with open(raw_out, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(keep_cols)
        for tf in sorted(tmp_files):
            with open(tf, encoding="utf-8", errors="replace", newline="") as fin:
                reader = csv.DictReader(fin)
                for row in reader:
                    cid = (row.get("Complaint ID") or "").strip()
                    if not cid or cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    writer.writerow([(row.get(c) or "").strip() for c in keep_cols])
                    total_rows += 1
            os.remove(tf)

    mb = os.path.getsize(raw_out) / (1024 * 1024)
    print(f"\nCombined clean raw CFPB CSV: {raw_out}")
    print(f"Total unique official complaints: {total_rows:,} rows ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
