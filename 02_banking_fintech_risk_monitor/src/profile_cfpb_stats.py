#!/usr/bin/env python3
"""Compute verified exact business metrics from cfpb_raw_complaints_2023_2026.csv
to ground Power BI executive titles and defense insights."""

import csv
import json
import os
from collections import Counter, defaultdict
from datetime import datetime

DATA_DIR = os.environ.get(
    "CFPB_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)

FRAUD_KW = (
    "fraud",
    "scam",
    "unauthorized",
    "identity theft",
    "not authorized",
    "stolen",
    "phishing",
    "imposter",
)

def is_fraud(issue: str, sub_issue: str) -> bool:
    txt = f"{issue} {sub_issue}".lower()
    return any(k in txt for k in FRAUD_KW)

def prod_short(p: str) -> str:
    if p == "Checking or savings account":
        return "Checking & Savings"
    if p == "Credit card":
        return "Credit Card"
    if p.startswith("Money transfer"):
        return "Money Transfer & P2P"
    return p

# Load reference tables
comp_map = {}
with open(os.path.join(DATA_DIR, "dim_companies_reference.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        comp_map[r["CompanyRaw"]] = r

state_map = {}
with open(os.path.join(DATA_DIR, "dim_us_states_reference.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        state_map[r["StateCode"]] = {**r, "Population2024": int(r["Population2024"])}

total = 0
min_d, max_d = "9999-99-99", "0000-00-00"
by_year = Counter()
by_ym = Counter()
by_prod = Counter()
by_prod_fraud = Counter()
by_comp = Counter()
by_comp_mon = Counter()
by_comp_nonmon = Counter()
by_comp_timely = Counter()
by_comp_fraud = Counter()
by_type = Counter()
by_type_mon = Counter()
by_type_fraud = Counter()
by_state = Counter()
by_region = Counter()
by_issue = Counter()
by_channel = Counter()
by_channel_mon = Counter()
by_outcome = Counter()
timely_yes = 0
mon_relief = 0
nonmon_relief = 0
fraud_cnt = 0
lag_sum = 0
lag_cnt = 0
vuln_cnt = 0

with open(os.path.join(DATA_DIR, "cfpb_raw_complaints_2023_2026.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        total += 1
        dr = r["Date received"][:10]
        ds = r["Date sent to company"][:10]
        if dr < min_d: min_d = dr
        if dr > max_d: max_d = dr
        yr = dr[:4]
        ym = dr[:7]
        by_year[yr] += 1
        by_ym[ym] += 1

        comp_raw = r["Company"]
        cinfo = comp_map.get(comp_raw, {"CompanyName": comp_raw, "InstitutionType": "Other"})
        cname = cinfo["CompanyName"]
        itype = cinfo["InstitutionType"]
        ps = prod_short(r["Product"])
        iss = r["Issue"] or "Other"
        st = r["State"]
        ch = r["Submitted via"] or "Other"
        out = r["Company response to consumer"] or "Other"
        tim = r["Timely response?"] == "Yes"
        fr = is_fraud(r["Issue"], r["Sub-issue"])
        mon = out == "Closed with monetary relief"
        nonmon = out == "Closed with non-monetary relief"

        by_prod[ps] += 1
        by_comp[cname] += 1
        by_type[itype] += 1
        by_issue[iss] += 1
        by_channel[ch] += 1
        by_outcome[out] += 1

        if st in state_map:
            by_state[st] += 1
            by_region[state_map[st]["CensusRegion"]] += 1

        if tim:
            timely_yes += 1
            by_comp_timely[cname] += 1
        if mon:
            mon_relief += 1
            by_comp_mon[cname] += 1
            by_type_mon[itype] += 1
            by_channel_mon[ch] += 1
        if nonmon:
            nonmon_relief += 1
            by_comp_nonmon[cname] += 1
        if fr:
            fraud_cnt += 1
            by_prod_fraud[ps] += 1
            by_comp_fraud[cname] += 1
            by_type_fraud[itype] += 1
        if r["Tags"] and r["Tags"] != "None":
            vuln_cnt += 1

        try:
            d1 = datetime.strptime(dr, "%Y-%m-%d")
            d2 = datetime.strptime(ds, "%Y-%m-%d")
            lag = max(0, (d2 - d1).days)
            lag_sum += lag
            lag_cnt += 1
        except Exception:
            pass

print(f"TOTAL COMPLAINTS: {total:,} ({min_d} to {max_d})")
print(f"Timely SLA: {timely_yes/total*100:.2f}% ({total-timely_yes:,} late)")
print(f"Monetary Relief: {mon_relief:,} ({mon_relief/total*100:.2f}%) | Non-Monetary: {nonmon_relief:,} ({nonmon_relief/total*100:.2f}%)")
print(f"Fraud/Unauthorized Disputes: {fraud_cnt:,} ({fraud_cnt/total*100:.2f}%)")
print(f"Vulnerable Tags (Older/Servicemember): {vuln_cnt:,} ({vuln_cnt/total*100:.2f}%)")
print(f"Avg Dispatch Lag: {lag_sum/max(1,lag_cnt):.2f} days")

print("\n=== BY YEAR ===")
for y in sorted(by_year):
    print(f"  {y}: {by_year[y]:,}")
peak_ym, peak_v = by_ym.most_common(1)[0]
print(f"  Peak Month: {peak_ym} ({peak_v:,})")

print("\n=== BY INSTITUTION TYPE ===")
for t, v in by_type.most_common():
    print(f"  {t:20s}: {v:>7,} ({v/total*100:5.1f}%) | MonRelief: {by_type_mon[t]/v*100:5.1f}% | Fraud: {by_type_fraud[t]/v*100:5.1f}%")

print("\n=== BY COMPANY (12) ===")
for c, v in by_comp.most_common():
    print(f"  {c:22s}: {v:>7,} | MonRel: {by_comp_mon[c]/v*100:5.1f}% | SLA: {by_comp_timely[c]/v*100:6.2f}% | Fraud: {by_comp_fraud[c]/v*100:5.1f}%")

print("\n=== BY PRODUCT ===")
for p, v in by_prod.most_common():
    print(f"  {p:25s}: {v:>7,} ({v/total*100:5.1f}%) | Fraud: {by_prod_fraud[p]/v*100:5.1f}%")

print("\n=== TOP 8 ISSUES ===")
for iss, v in by_issue.most_common(8):
    print(f"  {iss:60s}: {v:>7,} ({v/total*100:4.1f}%)")

print("\n=== TOP 8 STATES BY VOLUME ===")
for st, v in by_state.most_common(8):
    per100k = v / (state_map[st]["Population2024"] / 100000)
    print(f"  {st} ({state_map[st]['StateName']:15s}): {v:>7,} | {per100k:6.1f} per 100k")

print("\n=== TOP 8 STATES PER 100K ===")
per100k_list = sorted(
    [(st, v, v / (state_map[st]["Population2024"] / 100000)) for st, v in by_state.items()],
    key=lambda x: x[2],
    reverse=True,
)
for st, v, rate in per100k_list[:8]:
    print(f"  {st} ({state_map[st]['StateName']:20s}): {rate:6.1f} per 100k ({v:,} total)")

print("\n=== BY CHANNEL ===")
for ch, v in by_channel.most_common():
    print(f"  {ch:15s}: {v:>7,} ({v/total*100:5.1f}%) | MonRel: {by_channel_mon[ch]/v*100:5.1f}%")

print("\n=== BY OUTCOME ===")
for o, v in by_outcome.most_common():
    print(f"  {o:35s}: {v:>7,} ({v/total*100:5.1f}%)")
