#!/usr/bin/env python3
"""Generate publication-grade 180-DPI portfolio figures from benchmark_results_v2.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_ROOT.parent
RESULTS_JSON = ENGINE_ROOT / "evidence" / "benchmark_results_v2.json"
ASSETS_DIR = REPO_ROOT / "assets"

# Clean executive palette matching GraphGuard defense deck
BG = "#FFFFFF"
PANEL = "#F8FAFC"
GRID = "#E2E8F0"
INK = "#0F172A"
MUTED = "#475569"
TEAL = "#0D9488"
EMERALD = "#10B981"
SLATE = "#64748B"
AMBER = "#D97706"
RED = "#DC2626"
INDIGO = "#4F46E5"
SKY = "#0284C7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
})


def make_cross_dataset_ap(data: dict) -> Path:
    bm = data["benchmarks"]
    labels = [
        "Elliptic\n(203k REAL\ngraph)",
        "IEEE-CIS\n(590k REAL\ne-commerce)",
        "IEEE-CIS\nUnseen Cards\n(cold-start)",
        "Sparkov\n(1.85M\ncard retail)",
        "IBM AML\n(5.08M\nmulti-bank)",
        "PaySim\n(6.36M P2P\nno balances)",
    ]

    base_vals = [
        bm["elliptic"]["models"]["baseline_lgbm_local_93d"]["test_ap"],
        bm["ieee_cis"]["models"]["baseline_lgbm_tab"]["test_ap"],
        bm["ieee_cis"]["unseen_card_subgroup_audit"]["unseen_tab_lgbm_ap"],
        bm["sparkov"]["models"]["baseline_lgbm_tab"]["test_ap"],
        bm["ibm_aml"]["models"]["baseline_lgbm_tab"]["test_ap"],
        bm["paysim"]["models"]["baseline_lgbm_tab"]["test_ap"],
    ]
    gg_vals = [
        bm["elliptic"]["models"]["graphguard_hybrid_ensemble"]["test_ap"],
        bm["ieee_cis"]["models"]["graphguard_ensemble"]["test_ap"],
        bm["ieee_cis"]["unseen_card_subgroup_audit"]["unseen_graph_ens_ap"],
        bm["sparkov"]["models"]["graphguard_ensemble"]["test_ap"],
        bm["ibm_aml"]["models"]["graphguard_ensemble"]["test_ap"],
        bm["paysim"]["models"]["graphguard_ensemble"]["test_ap"],
    ]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.6, 5.4), dpi=180)
    b1 = ax.bar(x - w / 2, base_vals, width=w, color=SLATE, edgecolor="none", label="Tabular / Local LightGBM Baseline", zorder=3)
    b2 = ax.bar(x + w / 2, gg_vals, width=w, color=TEAL, edgecolor="none", label="GraphGuard v2 (Causal Graph + Ensemble)", zorder=3)

    ax.grid(axis="y", color=GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, color=INK, fontweight="medium")
    ax.set_ylabel("Test Average Precision (PR-AUC) — Higher Is Better", fontsize=10, color=INK, fontweight="bold")
    ax.set_title(
        "GraphGuard v2 Cross-Dataset Fraud & AML Benchmark (14.16M Events · Strictly Causal < t)",
        fontsize=12.8,
        fontweight="bold",
        color=INK,
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Value labels + lift pills
    for i, (bv, gv) in enumerate(zip(base_vals, gg_vals)):
        ax.text(x[i] - w / 2, bv + 0.015, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.8, color=MUTED, fontweight="bold")
        ax.text(x[i] + w / 2, gv + 0.015, f"{gv:.3f}", ha="center", va="bottom", fontsize=7.8, color=INK, fontweight="bold")
        if bv > 0:
            rel = (gv / bv - 1.0) * 100.0
            top = max(bv, gv) + 0.068
            badge_col = "#047857" if rel >= 0 else RED
            badge_bg = "#ECFDF5" if rel >= 0 else "#FEF2F2"
            sign = "+" if rel >= 0 else ""
            lift_txt = f"{gv / bv:.2f}x" if rel >= 100 else f"{sign}{rel:.1f}%"
            ax.text(
                x[i],
                min(top, 1.07),
                lift_txt,
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=badge_col,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": badge_bg, "edgecolor": badge_col, "linewidth": 0.7},
            )

    # Visual separator between Tier 1 (Real-World) and Tier 2 (Public Simulators)
    ax.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax.text(1.0, 1.115, "TIER 1: REAL-WORLD FINANCIAL DATA", ha="center", va="top", fontsize=7.8, fontweight="bold", color=MUTED)
    ax.text(4.0, 1.115, "TIER 2: PUBLIC SIMULATOR BENCHMARKS", ha="center", va="top", fontsize=7.8, fontweight="bold", color=MUTED)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9.5)
    fig.text(
        0.5,
        0.01,
        "Note: Elliptic uses Hybrid CausalGraphSAGE/GATv2 + GBDT Ensemble. PaySim drops all 4 raw balance columns to prevent simulator leakage.",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    out = ASSETS_DIR / "graphguard_cross_dataset_ap.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def make_drift_calibration(data: dict) -> Path:
    bm = data["benchmarks"]
    dl = bm["synthetic_drift_lab"]["summary_3seed_mean"]

    labels = [
        "Drift Lab\nGraph LR\n(+20% shift)",
        "Drift Lab\nGraph LGBM\n(+20% shift)",
        "Elliptic\nHybrid Ens\n(steps 35-49)",
        "IEEE-CIS\nEnsemble\n(temporal)",
        "Sparkov\nEnsemble\n(1.85M)",
        "IBM AML\nEnsemble\n(5.08M)",
        "PaySim\nEnsemble\n(6.36M)",
    ]
    static_fpr = [
        dl["graph_logistic_static_fpr"] * 100,
        dl["graph_lgbm_static_fpr"] * 100,
        bm["elliptic"]["models"]["graphguard_hybrid_ensemble"]["static_at_1pct"]["fpr"] * 100,
        bm["ieee_cis"]["models"]["graphguard_ensemble"]["static_at_1pct"]["fpr"] * 100,
        bm["sparkov"]["models"]["graphguard_ensemble"]["static_at_1pct"]["fpr"] * 100,
        bm["ibm_aml"]["models"]["graphguard_ensemble"]["static_at_1pct"]["fpr"] * 100,
        bm["paysim"]["models"]["graphguard_ensemble"]["static_at_1pct"]["fpr"] * 100,
    ]
    rolling_fpr = [
        dl["graph_logistic_rolling_fpr"] * 100,
        dl["graph_lgbm_rolling_fpr"] * 100,
        bm["elliptic"]["models"]["graphguard_hybrid_ensemble"]["rolling_at_1pct"]["fpr"] * 100,
        bm["ieee_cis"]["models"]["graphguard_ensemble"]["rolling_at_1pct"]["fpr"] * 100,
        bm["sparkov"]["models"]["graphguard_ensemble"]["rolling_at_1pct"]["fpr"] * 100,
        bm["ibm_aml"]["models"]["graphguard_ensemble"]["rolling_at_1pct"]["fpr"] * 100,
        bm["paysim"]["models"]["graphguard_ensemble"]["rolling_at_1pct"]["fpr"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.36
    ymax = max(max(static_fpr), max(rolling_fpr), 1.5) * 1.24

    fig, ax = plt.subplots(figsize=(11.4, 5.0), dpi=180)
    ax.bar(x - w / 2, static_fpr, width=w, color=AMBER, label="Static Frozen Validation Threshold (<=1.0% Val FPR)", zorder=3)
    ax.bar(x + w / 2, rolling_fpr, width=w, color=TEAL, label="Rolling Quantile Calibration (strictly causal, zero labels)", zorder=3)
    ax.axhline(1.0, color=RED, linestyle="--", linewidth=1.4, label="1.0% FPR Operational SLA Guardrail", zorder=4)

    for i, (sf, rf) in enumerate(zip(static_fpr, rolling_fpr)):
        ax.text(x[i] - w / 2, sf + ymax * 0.015, f"{sf:.2f}%", ha="center", va="bottom", fontsize=7.5, color="#92400E", fontweight="bold")
        ax.text(x[i] + w / 2, rf + ymax * 0.015, f"{rf:.2f}%", ha="center", va="bottom", fontsize=7.5, color="#115E59", fontweight="bold")

    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, color=INK)
    ax.set_ylabel("Test False Positive Rate (%)", fontsize=9.8, color=INK, fontweight="bold")
    ax.set_title(
        "Operational Guardrail Audit: Static Frozen Threshold vs. Causal Rolling Quantile Calibration",
        fontsize=12.4,
        fontweight="bold",
        color=INK,
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.8)

    plt.tight_layout(rect=(0, 0.03, 1, 1))
    out = ASSETS_DIR / "graphguard_drift_calibration.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def make_treeshap_groups(data: dict) -> Path:
    bm = data["benchmarks"]
    keys = ["ieee_cis", "sparkov", "ibm_aml", "paysim"]
    titles = [
        "IEEE-CIS\n(590k real)",
        "Sparkov\n(1.85M)",
        "IBM AML\n(5.08M)",
        "PaySim\n(6.36M)",
    ]
    groups = [
        ("tabular", "Raw Tabular Features", SLATE),
        ("entity_history", "Entity & Edge History (< t)", TEAL),
        ("velocity_windows", "Velocity Windows (1h/24h/7d)", SKY),
        ("graph_2hop_directed", "2-Hop & Directed Flow (< t)", INDIGO),
    ]

    x = np.arange(len(keys))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})

    bottom = np.zeros(len(keys))
    for gkey, glabel, gcol in groups:
        vals = np.array([bm[k]["treeshap"]["group_importance_pct"].get(gkey, 0.0) for k in keys])
        ax1.bar(x, vals, width=0.58, bottom=bottom, color=gcol, label=glabel, zorder=3)
        for i, v in enumerate(vals):
            if v >= 7.0:
                ax1.text(x[i], bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(titles, fontsize=9, color=INK)
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("Share of Total |TreeSHAP| (%)", fontsize=9.8, fontweight="bold", color=INK)
    ax1.set_title("TreeSHAP Attribution by Feature Family", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.3)

    # Right panel: Deletion Fidelity across top-100 alerts
    fid_top = [bm[k]["treeshap"]["deletion_fidelity"]["top3_shap_drop"] for k in keys]
    fid_rnd = [bm[k]["treeshap"]["deletion_fidelity"]["random3_drop"] for k in keys]
    w = 0.34
    ax2.bar(x - w / 2, fid_top, width=w, color=EMERALD, label="Top-3 SHAP Deleted (drop)", zorder=3)
    ax2.bar(x + w / 2, fid_rnd, width=w, color=SLATE, label="3 Random Features Deleted", zorder=3)
    ax2.axhline(0.0, color="#94A3B8", linewidth=0.9)
    for i, (tv, rv) in enumerate(zip(fid_top, fid_rnd)):
        ax2.text(x[i] - w / 2, tv + 0.012 if tv >= 0 else tv - 0.03, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.6, color="#065F46", fontweight="bold")
        ax2.text(x[i] + w / 2, rv + 0.012 if rv >= 0 else rv - 0.03, f"{rv:.2f}", ha="center", va="bottom", fontsize=7.6, color=MUTED, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(titles, fontsize=9, color=INK)
    ax2.set_ylabel("Mean Score Drop on Top-100 Alerts", fontsize=9.8, fontweight="bold", color=INK)
    ax2.set_title("TreeSHAP Deletion Fidelity (Higher = More Faithful)", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ymax_f = max(max(fid_top), max(fid_rnd), 0.1) * 1.28
    ymin_f = min(min(fid_top), min(fid_rnd), 0.0) - 0.04
    ax2.set_ylim(ymin_f, ymax_f)
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=8.3)

    plt.tight_layout(rect=(0, 0.04, 1, 1))
    out = ASSETS_DIR / "graphguard_treeshap_groups.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    for fn in (make_cross_dataset_ap, make_drift_calibration, make_treeshap_groups):
        p = fn(data)
        print(f"Saved: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
