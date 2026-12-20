"""Formal TreeSHAP attribution & top-K alert deletion fidelity reporting."""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import shap


def _to_numpy_2d(X: Any) -> np.ndarray:
    if hasattr(X, "to_numpy"):
        arr = X.to_numpy()
    else:
        arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D X_sample, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _predict_scores(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return np.asarray(proba[:, 1], dtype=np.float64)
        return np.asarray(proba.ravel(), dtype=np.float64)
    return np.asarray(model.predict(X), dtype=np.float64).ravel()


def _normalize_feature_groups(
    feature_names: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]] | Mapping[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Support either {group: [features]} or {feature: group} mappings."""
    feat_to_group: dict[str, str] = {}
    group_order: list[str] = []

    if feature_groups:
        first_val = next(iter(feature_groups.values()))
        if isinstance(first_val, str):
            for feat, grp in feature_groups.items():  # type: ignore[union-attr]
                feat_to_group[str(feat)] = str(grp)
                if grp not in group_order:
                    group_order.append(str(grp))
        else:
            for grp, feats in feature_groups.items():  # type: ignore[union-attr]
                grp_str = str(grp)
                if grp_str not in group_order:
                    group_order.append(grp_str)
                for feat in feats:  # type: ignore[union-attr]
                    feat_to_group[str(feat)] = grp_str

    for name in feature_names:
        if name not in feat_to_group:
            feat_to_group[name] = "other"
            if "other" not in group_order:
                group_order.append("other")

    return feat_to_group, group_order


def _normalize_shap_array(raw_shap: Any, n_rows: int, n_cols: int) -> np.ndarray:
    """Normalize TreeSHAP output (list / 3D / 2D) into 2D positive-class (N, F) array."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) >= 2 else raw_shap[0], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)

    if arr.ndim == 3:
        arr = arr[:, :, 1] if arr.shape[2] >= 2 else arr[:, :, 0]
    if arr.shape != (n_rows, n_cols):
        raise ValueError(f"Unexpected SHAP shape {arr.shape}, expected {(n_rows, n_cols)}")
    return arr


def _compute_shap_matrix(model: Any, X_arr: np.ndarray) -> np.ndarray:
    n_rows, n_cols = X_arr.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            explainer = shap.TreeExplainer(model)
            raw = explainer.shap_values(X_arr)
            return _normalize_shap_array(raw, n_rows, n_cols)
        except Exception:
            bg = X_arr[: min(64, n_rows)]
            explainer = shap.Explainer(lambda z: _predict_scores(model, z), bg)
            return _normalize_shap_array(explainer(X_arr).values, n_rows, n_cols)


def compute_treeshap_report(
    model: Any,
    X_sample: Any,
    feature_names: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]] | Mapping[str, str],
    top_k_alerts: int = 100,
    scores: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute global, group-level, local reason codes, and deletion fidelity via TreeSHAP."""
    X_arr = _to_numpy_2d(X_sample)
    names = [str(f) for f in feature_names]
    n_rows, n_cols = X_arr.shape
    if len(names) != n_cols:
        raise ValueError(f"len(feature_names)={len(names)} != X_sample.shape[1]={n_cols}")

    feat_to_group, group_order = _normalize_feature_groups(names, feature_groups)
    shap_matrix = _compute_shap_matrix(model, X_arr)
    abs_shap = np.abs(shap_matrix)

    # 1. Global top-15 features by mean(|SHAP|)
    mean_abs = abs_shap.mean(axis=0)
    top_global_idx = np.argsort(-mean_abs)[: min(15, n_cols)]
    global_top_features = [
        {
            "feature": names[i],
            "mean_abs_shap": float(mean_abs[i]),
            "group": feat_to_group[names[i]],
        }
        for i in top_global_idx
    ]

    # 2. Group importance % (sums to 100.0)
    group_totals = {grp: 0.0 for grp in group_order}
    for j, name in enumerate(names):
        group_totals[feat_to_group[name]] += float(abs_shap[:, j].sum())
    grand_total = sum(group_totals.values())
    if grand_total > 0.0:
        group_importance_pct = {
            grp: float(100.0 * val / grand_total) for grp, val in group_totals.items()
        }
    else:
        uniform = 100.0 / max(len(group_totals), 1)
        group_importance_pct = {grp: uniform for grp in group_totals}

    # 3. Local top-5 reason codes for the highest-risk alerts
    pred_scores = (
        np.asarray(scores, dtype=np.float64).ravel()
        if scores is not None
        else _predict_scores(model, X_arr)
    )
    if len(pred_scores) != n_rows:
        raise ValueError("scores length must match X_sample rows.")

    alert_order = np.argsort(-pred_scores)
    n_alerts = min(int(top_k_alerts), n_rows)
    alert_indices = alert_order[:n_alerts]

    local_alert_reasons: list[dict[str, Any]] = []
    for row_idx in alert_indices[: min(10, n_alerts)]:
        row_shap = shap_matrix[row_idx]
        top5_feats = np.argsort(-np.abs(row_shap))[: min(5, n_cols)]
        local_alert_reasons.append(
            {
                "row_index": int(row_idx),
                "score": float(pred_scores[row_idx]),
                "top_reasons": [
                    {
                        "feature": names[j],
                        "group": feat_to_group[names[j]],
                        "shap_value": float(row_shap[j]),
                        "feature_value": float(X_arr[row_idx, j]),
                    }
                    for j in top5_feats
                ],
            }
        )

    # 4. Deletion fidelity over top_k_alerts: top-3 SHAP masking vs random-3 masking
    baseline = np.nanmedian(X_arr, axis=0)
    baseline = np.where(np.isnan(baseline), 0.0, baseline).astype(np.float32)

    X_alerts = X_arr[alert_indices].copy()
    orig_alert_scores = _predict_scores(model, X_alerts)
    k_del = min(3, n_cols)

    X_masked_top3 = X_alerts.copy()
    for pos, row_idx in enumerate(alert_indices):
        # Mask top-3 positive risk-driving features for each high-risk alert
        del_cols = np.argsort(-shap_matrix[row_idx])[:k_del]
        X_masked_top3[pos, del_cols] = baseline[del_cols]
    masked_top3_scores = _predict_scores(model, X_masked_top3)
    top3_shap_drop = float(np.mean(orig_alert_scores - masked_top3_scores))

    rng = np.random.default_rng(seed)
    n_trials = 5
    rand_drops: list[float] = []
    for _ in range(n_trials):
        X_masked_rand = X_alerts.copy()
        for pos in range(n_alerts):
            rand_cols = rng.choice(n_cols, size=k_del, replace=False)
            X_masked_rand[pos, rand_cols] = baseline[rand_cols]
        masked_rand_scores = _predict_scores(model, X_masked_rand)
        rand_drops.append(float(np.mean(orig_alert_scores - masked_rand_scores)))

    random3_drop = float(np.mean(rand_drops))
    fidelity_gap = float(top3_shap_drop - random3_drop)

    return {
        "global_top_features": global_top_features,
        "group_importance_pct": group_importance_pct,
        "local_alert_reasons": local_alert_reasons,
        "deletion_fidelity": {
            "n_alerts": int(n_alerts),
            "mean_orig_score": float(np.mean(orig_alert_scores)),
            "top3_shap_drop": top3_shap_drop,
            "random3_drop": random3_drop,
            "fidelity_gap": fidelity_gap,
        },
    }
