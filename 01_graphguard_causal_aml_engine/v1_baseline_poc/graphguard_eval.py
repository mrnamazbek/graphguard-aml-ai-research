#!/usr/bin/env python3
"""GraphGuard: reproducible SYNTHETIC-only causal graph-feature validation."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["log_amount", "night", "online"]
RELATIONS = {"card": (0, 384), "device": (1, 480), "merchant": (2, 128)}
FIELDS = ("log_seen", "log_distinct_partners", "mean_log_amount", "online_rate", "log_gap")


def simulate(n, seed):
    """Synthetic IDs and labels; do not interpret simulator coefficients as real-world facts."""
    r = np.random.default_rng(seed)
    cards = r.integers(0, 384, n)
    online = r.random(n) < 0.67
    home = cards + 1
    shared = r.random(n) < (0.08 + 0.20 * online)
    device_stress = r.random(n) < (0.25 + 0.20 * (np.arange(n) >= int(n * .85)))
    ring = shared & device_stress
    public = r.integers(385, 464, n)
    strained = r.integers(464, 480, n)
    chosen = np.where(ring, strained, public)
    dev = np.where(shared, chosen, home)
    merchant = r.integers(0, 128, n)
    times = np.cumsum(r.integers(2, 20, n))
    night = (times // 3600) % 24 < 6
    amount = r.normal(3.8 + .28 * online + .26 * ring, .88, n)
    risky_merchants = merchant < 12
    z = -4.47 + .58 * (amount - 4) + .28 * night + .43 * online + 1.60 * ring + .48 * risky_merchants
    label = (r.random(n) < 1 / (1 + np.exp(-z))).astype(np.int8)
    return np.column_stack((cards, dev, merchant)), times, np.column_stack((amount, night, online)), label


class CausalGraph:
    """Bipartite history: score before updating, no labels enter the state."""

    def __init__(self):
        self.state = {}
        for key, (_, size) in RELATIONS.items():
            self.state[key] = (np.zeros(size, dtype=int), [set() for _ in range(size)],
                               np.zeros(size), np.zeros(size), np.zeros(size, dtype=int))

    def features(self, ids, t, row):
        answer = []
        for key, (index, _) in RELATIONS.items():
            count, partners, total, online, last = self.state[key]
            i = ids[index]
            c = count[i]
            answer.extend((np.log1p(c), np.log1p(len(partners[i])), total[i] / c if c else 0.0,
                           online[i] / c if c else 0.0, np.log1p(t - last[i]) if c else 0.0))
        return np.array(answer)

    def observe(self, ids, t, row):
        for key, (index, _) in RELATIONS.items():
            count, partners, total, online, last = self.state[key]
            i = ids[index]
            partner = ids[1] if index == 0 else ids[0]
            count[i] += 1
            partners[i].add(partner)
            total[i] += row[0]
            online[i] += row[2]
            last[i] = t


def graph_features(ids, times, tab):
    g = CausalGraph()
    blocks = []
    for v, t, x in zip(ids, times, tab):
        blocks.append(g.features(v, t, x))
        g.observe(v, t, x)
    return np.array(blocks)


def check_causality(ids, times, tab, features, train_end):
    # An arbitrary change to every later input cannot move earlier features.
    cut = min(train_end, 500)
    future = tab.copy()
    future[cut:, 0] += 100
    selftest = graph_features(ids[:cut + 3], times[:cut + 3], future[:cut + 3])
    np.testing.assert_array_equal(features[:cut], selftest[:cut])
    np.testing.assert_array_equal(features[0], np.zeros(len(RELATIONS) * len(FIELDS)))
    # A current observation cannot be its own history.
    probe = CausalGraph()
    v, t, x = ids[0], times[0], tab[0]
    before = probe.features(v, t, x)
    probe.observe(v, t, x)
    after = probe.features(v, t + 1, x)
    assert np.all(before[::5] == 0) and np.all(after[::5] > 0)


def models(seed):
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=350, random_state=seed))
    hgb = lambda: HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                               learning_rate=.08, l2_regularization=1.0, early_stopping=False,
                                               random_state=seed)
    return {"logistic_tabular": (lr(), "tab"), "hgb_tabular": (hgb(), "tab"),
            "logistic_graph": (lr(), "full"), "hgb_graph": (hgb(), "full"),
            "hgb_graph_no_device": (hgb(), "no_device")}


def threshold_for_fpr(y, score, max_fpr=.01):
    negative = np.sort(score[y == 0])
    if not len(negative):
        raise ValueError("No negatives in validation.")
    tolerated = int(np.floor(max_fpr * len(negative)))
    return float(negative[max(0, len(negative) - tolerated - 1)])


def operating(y, scores, threshold):
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, scores > threshold, labels=[0, 1]).ravel()]
    return {"recall": tp / (tp + fn), "fpr": fp / (fp + tn),
            "precision": tp / max(1, tp + fp), "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def latency(model, ids, times, tab, split, limit=400):
    g = CausalGraph()
    for v, t, row in zip(ids[:split], times[:split], tab[:split]):
        g.observe(v, t, row)
    result = []
    for v, t, row in zip(ids[split:split+limit], times[split:split+limit], tab[split:split+limit]):
        start = time.perf_counter_ns()
        x = np.concatenate((row, g.features(v, t, row))).reshape(1, -1)
        model.predict_proba(x)
        g.observe(v, t, row)
        result.append((time.perf_counter_ns() - start) / 1_000_000)
    return {"observations": len(result), "p50_ms": float(np.percentile(result, 50)),
            "p95_ms": float(np.percentile(result, 95)), "p99_ms": float(np.percentile(result, 99)),
            "boundary": "local graph snapshot + one model score + one history update; excludes network, I/O, XAI"}


def study(seed, n):
    ids, times, tab, y = simulate(n, seed)
    train_end, val_end = int(.7 * n), int(.85 * n)
    gr = graph_features(ids, times, tab)
    check_causality(ids, times, tab, gr, train_end)
    slices = {"train": slice(0, train_end), "validation": slice(train_end, val_end), "test": slice(val_end, n)}
    inputs = {"tab": tab, "full": np.column_stack((tab, gr)),
              "no_device": np.column_stack((tab, gr[:, :5], gr[:, 10:]))}
    answers, fitted = {}, {}
    for key, (model, mode) in models(seed).items():
        X = inputs[mode]
        model.fit(X[slices["train"]], y[slices["train"]])
        validation = model.predict_proba(X[slices["validation"]])[:, 1]
        test = model.predict_proba(X[slices["test"]])[:, 1]
        threshold = threshold_for_fpr(y[slices["validation"]], validation)
        test_metrics = operating(y[slices["test"]], test, threshold)
        answers[key] = {"test_ap": float(average_precision_score(y[slices["test"]], test)),
                        "threshold_validation": threshold,
                        "validation_fpr": operating(y[slices["validation"]], validation, threshold)["fpr"],
                        "test": test_metrics}
        fitted[key] = model
    lat = latency(fitted["hgb_graph"], ids, times, tab, val_end)
    test_scores = fitted["hgb_graph"].predict_proba(inputs["full"][slices["test"]])[:, 1]
    choices = np.where((y[val_end:] == 1) & (test_scores > answers["hgb_graph"]["threshold_validation"]))[0]
    explanation = None
    if len(choices):
        i = val_end + int(choices[0])
        old = inputs["full"][i].copy()
        removed = old.copy()
        removed[8:13] = 0
        altered = fitted["hgb_graph"].predict_proba(removed.reshape(1, -1))[0, 1]
        explanation = {"row": i, "score": float(test_scores[i-val_end]),
                       "score_device_history_zeroed": float(altered),
                       "prior_device_count": int(round(np.expm1(old[8]))),
                       "prior_device_distinct_cards": int(round(np.expm1(old[9]))),
                       "caveat": "one example, feature perturbation; not causal or GNNExplainer"}
    return {"seed": seed, "n": n, "splits": {part: {"n": len(y[s]),
            "frauds": int(y[s].sum()), "prevalence": float(y[s].mean())} for part, s in slices.items()},
            "models": answers, "latency": lat, "explanation": explanation}


def produce(n, seeds, dest):
    runs = [study(seed, n) for seed in seeds]
    model_names = runs[0]["models"]
    def summarize(items):
        return {"mean": mean(items), "sd": stdev(items) if len(items) > 1 else None}
    metrics = {key: {
        "ap": summarize([run["models"][key]["test_ap"] for run in runs]),
        **{metric: summarize([run["models"][key]["test"][metric] for run in runs])
           for metric in ("recall", "fpr", "precision")},
    } for key in model_names}
    gap = summarize([run["models"]["hgb_graph"]["test_ap"] - run["models"]["hgb_tabular"]["test_ap"]
                     for run in runs])
    record = {"data": "fully synthetic, no external transaction data",
              "software": {"python": platform.python_version(), "numpy": np.__version__,
                           "scikit-learn": sklearn.__version__, "machine": platform.machine()},
              "latency_limit": "not a deployment SLA", "runs": runs, "aggregate": metrics,
              "paired_ap_difference_graph_hgb_minus_tabular_hgb": gap}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with (dest / "results.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["seed", "model", "test_ap", "validation_threshold", "validation_fpr", "test_recall", "test_fpr",
                      "test_precision", "tp", "fp", "tn", "fn"])
        for run in runs:
            for key, m in run["models"].items():
                out.writerow([run["seed"], key, m["test_ap"], m["threshold_validation"], m["validation_fpr"],
                              *[m["test"][field] for field in ("recall", "fpr", "precision", "tp", "fp", "tn", "fn")]])
    for key, metric in metrics.items():
        print(key, "AP=%.3f" % metric["ap"]["mean"], "Recall=%.3f" % metric["recall"]["mean"],
              "FPR=%.3f" % metric["fpr"]["mean"])
    print("Paired mean AP delta:", round(gap["mean"], 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=24000)
    p.add_argument("--seeds", nargs="+", type=int, default=[21, 42, 84])
    p.add_argument("--out", type=Path, default=Path("evidence"))
    args = p.parse_args()
    if args.n < 1000:
        p.error("--n must be at least 1000")
    produce(args.n, args.seeds, args.out)
