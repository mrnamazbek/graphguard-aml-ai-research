#!/usr/bin/env python3
"""GraphGuard v2 — 1.85M Realistic Credit Card Fraud Benchmark (Sparkov Dataset).
Strictly causal (read-before-write, < t only, zero labels in graph state) with automated leakage check.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import os

DEFAULT_DATA_DIR = Path(
    os.environ.get("GRAPHGUARD_SPARKOV_DIR", str(Path.home() / ".cache" / "graphguard_lakehouse" / "raw" / "sparkov_data"))
)

TAB_COLS = ["log_amt", "hour", "is_night", "dow", "log_city_pop", "dist_km", "cat_code"]
CARD_GRAPH_COLS = [
    "card_log_seen", "card_mean_log_amt", "card_amt_ratio",
    "card_log_gap", "card_distinct_merch", "card_night_rate",
]
MERCH_EDGE_COLS = [
    "merch_log_seen", "merch_mean_log_amt", "merch_amt_ratio",
    "merch_log_gap", "merch_distinct_cards",
    "cm_log_seen", "cm_log_gap", "ccat_log_seen", "ccat_amt_ratio",
]
GRAPH_COLS = CARD_GRAPH_COLS + MERCH_EDGE_COLS


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_causal_features(df: pd.DataFrame) -> np.ndarray:
    """Compute 7 tabular + 15 strictly causal (< t, label-free) typed graph features."""
    n = len(df)
    amt = df["amt"].to_numpy(dtype=np.float64)
    log_amt = np.log1p(np.maximum(amt, 0.0))
    unix_t = df["unix_time"].to_numpy(dtype=np.int64)
    hour = ((unix_t // 3600) % 24).astype(np.float64)
    is_night = ((hour < 6) | (hour >= 22)).astype(np.float64)
    dow = ((unix_t // 86400 + 3) % 7).astype(np.float64)
    log_city_pop = np.log1p(np.maximum(df["city_pop"].to_numpy(dtype=np.float64), 0.0))
    dist_km = haversine_km(
        df["lat"].to_numpy(dtype=np.float64),
        df["long"].to_numpy(dtype=np.float64),
        df["merch_lat"].to_numpy(dtype=np.float64),
        df["merch_long"].to_numpy(dtype=np.float64),
    )
    cat_code = df["cat_id"].to_numpy(dtype=np.float64)

    # Helper df with integer entity IDs (strictly sorted chronologically before calling)
    work = pd.DataFrame({
        "card": df["card_id"].to_numpy(dtype=np.int32),
        "merch": df["merch_id"].to_numpy(dtype=np.int32),
        "cat": df["cat_id"].to_numpy(dtype=np.int32),
        "t": unix_t,
        "log_amt": log_amt,
        "is_night": is_night,
    })

    # --- 1. Card history (< t) ---
    gc = work.groupby("card", sort=False)
    c_cnt = gc.cumcount().to_numpy(dtype=np.float64)  # strictly prior count (0 for first event)
    c_sum_amt = gc["log_amt"].cumsum().to_numpy(dtype=np.float64) - log_amt
    c_mean_amt = np.divide(c_sum_amt, c_cnt, out=np.zeros(n), where=c_cnt > 0)
    c_amt_ratio = np.where(c_cnt > 0, log_amt - c_mean_amt, 0.0)
    c_prev_t = gc["t"].shift(1).to_numpy(dtype=np.float64)
    c_gap = np.where(c_cnt > 0, np.log1p(np.maximum(unix_t - c_prev_t, 0.0)), 0.0)
    c_sum_night = gc["is_night"].cumsum().to_numpy(dtype=np.float64) - is_night
    c_night_rate = np.divide(c_sum_night, c_cnt, out=np.zeros(n), where=c_cnt > 0)

    # Prior distinct merchants per card (< t)
    cm_key = work["card"].to_numpy(dtype=np.int64) * 100000 + work["merch"].to_numpy(dtype=np.int64)
    work["cm"] = cm_key
    is_new_cm = (~work["cm"].duplicated()).astype(np.int32)
    work["is_new_cm"] = is_new_cm
    c_dist_m = work.groupby("card", sort=False)["is_new_cm"].cumsum().to_numpy(dtype=np.float64) - is_new_cm.to_numpy(dtype=np.float64)

    # --- 2. Merchant history (< t) ---
    gm = work.groupby("merch", sort=False)
    m_cnt = gm.cumcount().to_numpy(dtype=np.float64)
    m_sum_amt = gm["log_amt"].cumsum().to_numpy(dtype=np.float64) - log_amt
    m_mean_amt = np.divide(m_sum_amt, m_cnt, out=np.zeros(n), where=m_cnt > 0)
    m_amt_ratio = np.where(m_cnt > 0, log_amt - m_mean_amt, 0.0)
    m_prev_t = gm["t"].shift(1).to_numpy(dtype=np.float64)
    m_gap = np.where(m_cnt > 0, np.log1p(np.maximum(unix_t - m_prev_t, 0.0)), 0.0)
    m_dist_c = work.groupby("merch", sort=False)["is_new_cm"].cumsum().to_numpy(dtype=np.float64) - is_new_cm.to_numpy(dtype=np.float64)

    # --- 3. Typed Edges: (Card, Merchant) & (Card, Category) (< t) ---
    gcm = work.groupby("cm", sort=False)
    cm_cnt = gcm.cumcount().to_numpy(dtype=np.float64)
    cm_prev_t = gcm["t"].shift(1).to_numpy(dtype=np.float64)
    cm_gap = np.where(cm_cnt > 0, np.log1p(np.maximum(unix_t - cm_prev_t, 0.0)), 0.0)

    ccat_key = work["card"].to_numpy(dtype=np.int64) * 100 + work["cat"].to_numpy(dtype=np.int64)
    work["ccat"] = ccat_key
    gcc = work.groupby("ccat", sort=False)
    ccat_cnt = gcc.cumcount().to_numpy(dtype=np.float64)
    ccat_sum_amt = gcc["log_amt"].cumsum().to_numpy(dtype=np.float64) - log_amt
    ccat_mean_amt = np.divide(ccat_sum_amt, ccat_cnt, out=np.zeros(n), where=ccat_cnt > 0)
    ccat_amt_ratio = np.where(ccat_cnt > 0, log_amt - ccat_mean_amt, 0.0)

    X = np.column_stack([
        # 7 Tabular
        log_amt, hour, is_night, dow, log_city_pop, dist_km, cat_code,
        # 6 Card Graph
        np.log1p(c_cnt), c_mean_amt, c_amt_ratio, c_gap, np.log1p(c_dist_m), c_night_rate,
        # 9 Merchant + Typed Edge Graph
        np.log1p(m_cnt), m_mean_amt, m_amt_ratio, m_gap, np.log1p(m_dist_c),
        np.log1p(cm_cnt), cm_gap, np.log1p(ccat_cnt), ccat_amt_ratio,
    ]).astype(np.float32)
    return X


def check_causality(df_sample: pd.DataFrame) -> None:
    """Assert future perturbations cannot move any earlier graph feature."""
    sub = df_sample.iloc[:2000].copy().reset_index(drop=True)
    base_X = build_causal_features(sub)
    cut = 1200
    fut = sub.copy()
    fut.loc[cut:, "amt"] = fut.loc[cut:, "amt"] + 5000.0
    fut_X = build_causal_features(fut)
    np.testing.assert_allclose(base_X[:cut], fut_X[:cut], rtol=0, atol=0)
    # First event must have zero graph history
    np.testing.assert_allclose(base_X[0, len(TAB_COLS):], np.zeros(len(GRAPH_COLS), dtype=np.float32))


def threshold_for_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float = 0.01) -> float:
    neg = np.sort(score[y == 0])
    tolerated = int(np.floor(max_fpr * len(neg)))
    return float(neg[max(0, len(neg) - tolerated - 1)])


def operating(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, score > thr, labels=[0, 1]).ravel()]
    return {
        "recall": tp / max(1, tp + fn),
        "fpr": fp / max(1, fp + tn),
        "precision": tp / max(1, tp + fp),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=Path("evidence_sparkov"))
    args = p.parse_args()

    t0 = time.perf_counter()
    usecols = [
        "trans_date_trans_time", "cc_num", "merchant", "category", "amt",
        "lat", "long", "city_pop", "unix_time", "merch_lat", "merch_long", "is_fraud",
    ]
    print("Loading Sparkov 1.85M dataset (fraudTrain.csv + fraudTest.csv)...")
    tr_df = pd.read_csv(args.data_dir / "fraudTrain.csv", usecols=usecols)
    te_df = pd.read_csv(args.data_dir / "fraudTest.csv", usecols=usecols)
    tr_df["is_test_file"] = 0
    te_df["is_test_file"] = 1
    df = pd.concat([tr_df, te_df], ignore_index=True)
    df = df.sort_values("unix_time", kind="mergesort").reset_index(drop=True)

    # Encode entities cleanly
    df["card_id"] = pd.factorize(df["cc_num"], sort=False)[0].astype(np.int32)
    df["merch_id"] = pd.factorize(df["merchant"], sort=False)[0].astype(np.int32)
    df["cat_id"] = pd.factorize(df["category"], sort=False)[0].astype(np.int32)

    print(f"Total rows: {len(df):,} | Cards: {df['card_id'].nunique():,} | Merchants: {df['merch_id'].nunique():,} | Categories: {df['cat_id'].nunique()}")
    print("Running check_causality() unit test...")
    check_causality(df)
    print("check_causality() PASSED (zero future leakage verified).")

    tf0 = time.perf_counter()
    X_all = build_causal_features(df)
    feat_sec = time.perf_counter() - tf0
    print(f"Built 22 features across {len(df):,} rows in {feat_sec:.2f}s ({len(df)/feat_sec:,.0f} rows/sec).")

    y = df["is_fraud"].to_numpy(dtype=np.int8)
    # Chronological split: Train = first 80% of fraudTrain (~1.04M), Val = last 20% of fraudTrain (~259k), Test = entire fraudTest (555.7k)
    n_train_file = int((df["is_test_file"] == 0).sum())
    train_end = int(n_train_file * 0.80)
    val_end = n_train_file

    s_tr = slice(0, train_end)
    s_va = slice(train_end, val_end)
    s_te = slice(val_end, len(df))

    idx_tab = list(range(0, len(TAB_COLS)))
    idx_card_only = list(range(0, len(TAB_COLS) + len(CARD_GRAPH_COLS)))
    idx_full = list(range(0, len(TAB_COLS) + len(GRAPH_COLS)))

    specs = [
        ("logistic_tabular", make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, random_state=42)), idx_tab),
        ("logistic_graph", make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, random_state=42)), idx_full),
        ("hgb_tabular", HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, learning_rate=0.08, l2_regularization=1.0, random_state=42), idx_tab),
        ("hgb_graph_card_only", HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, learning_rate=0.08, l2_regularization=1.0, random_state=42), idx_card_only),
        ("hgb_graph", HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, learning_rate=0.08, l2_regularization=1.0, random_state=42), idx_full),
    ]

    results = {}
    fitted_hgb_graph = None
    for name, mdl, cols in specs:
        tm0 = time.perf_counter()
        mdl.fit(X_all[s_tr][:, cols], y[s_tr])
        val_sc = mdl.predict_proba(X_all[s_va][:, cols])[:, 1]
        te_sc = mdl.predict_proba(X_all[s_te][:, cols])[:, 1]
        thr_1 = threshold_for_fpr(y[s_va], val_sc, max_fpr=0.01)
        thr_05 = threshold_for_fpr(y[s_va], val_sc, max_fpr=0.005)
        ap = float(average_precision_score(y[s_te], te_sc))
        op1 = operating(y[s_te], te_sc, thr_1)
        op05 = operating(y[s_te], te_sc, thr_05)
        elapsed = time.perf_counter() - tm0
        results[name] = {
            "dims": len(cols),
            "test_ap": ap,
            "val_fpr_at_1pct_thr": operating(y[s_va], val_sc, thr_1)["fpr"],
            "threshold_1pct": thr_1,
            "test_at_1pct_val_thr": op1,
            "test_at_05pct_val_thr": op05,
            "train_eval_sec": round(elapsed, 2),
        }
        print(
            f"  {name:<22} ({len(cols):2d}d) | Test AP={ap:.4f} | "
            f"Recall@1%={op1['recall']*100:5.1f}% | FPR={op1['fpr']*100:4.2f}% | "
            f"Prec={op1['precision']*100:5.1f}% | {elapsed:.1f}s"
        )
        if name == "hgb_graph":
            fitted_hgb_graph = (mdl, te_sc, thr_1)

    # Sensitivity trace on a true positive in Test
    mdl_g, te_sc_g, thr_g = fitted_hgb_graph
    tp_idx = np.where((y[s_te] == 1) & (te_sc_g > thr_g))[0]
    trace = None
    if len(tp_idx):
        k = int(tp_idx[0])
        row_vec = X_all[val_end + k].copy()
        zero_graph = row_vec.copy()
        zero_graph[len(TAB_COLS):] = 0.0
        sc_zero = float(mdl_g.predict_proba(zero_graph.reshape(1, -1))[0, 1])
        trace = {
            "test_row_global": val_end + k,
            "full_score": float(te_sc_g[k]),
            "graph_zeroed_score": sc_zero,
            "threshold_1pct": thr_g,
            "relative_drop_pct": round((sc_zero - float(te_sc_g[k])) / float(te_sc_g[k]) * 100, 1),
        }

    # Single-row local inference latency (400 events)
    lats = []
    for j in range(400):
        x1 = X_all[val_end + j : val_end + j + 1]
        ts = time.perf_counter_ns()
        mdl_g.predict_proba(x1)
        lats.append((time.perf_counter_ns() - ts) / 1_000_000)

    summary = {
        "dataset": "Sparkov Credit Card Fraud (Kaggle kartik2112/fraud-detection)",
        "total_rows": int(len(df)),
        "entities": {
            "cards": int(df["card_id"].nunique()),
            "merchants": int(df["merch_id"].nunique()),
            "categories": int(df["cat_id"].nunique()),
        },
        "splits": {
            "train": {"n": int(train_end), "frauds": int(y[s_tr].sum()), "prevalence": float(y[s_tr].mean())},
            "validation": {"n": int(val_end - train_end), "frauds": int(y[s_va].sum()), "prevalence": float(y[s_va].mean())},
            "test": {"n": int(len(df) - val_end), "frauds": int(y[s_te].sum()), "prevalence": float(y[s_te].mean())},
        },
        "feature_engineering_sec": round(feat_sec, 2),
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "models": results,
        "sensitivity_trace": trace,
        "local_scoring_latency_ms": {
            "observations": 400,
            "p50": round(float(np.percentile(lats, 50)), 3),
            "p95": round(float(np.percentile(lats, 95)), 3),
            "p99": round(float(np.percentile(lats, 99)), 3),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sparkov_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out / 'sparkov_results.json'} (total {summary['total_runtime_sec']}s)")


if __name__ == "__main__":
    main()
