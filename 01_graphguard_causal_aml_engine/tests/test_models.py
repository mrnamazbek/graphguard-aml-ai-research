"""Fast unit tests for GraphGuard v2 models, causal GNNs, ensemble, and TreeSHAP."""

from __future__ import annotations

import numpy as np
import pytest

# Import GBDT suite before PyTorch to avoid arm64 macOS OpenMP threadpool conflicts.
from graphguard.models import (
    CausalGATv2,
    CausalGraphSAGE,
    FocalLoss,
    TabularResMLP,
    build_calibrated_ensemble,
    build_causal_sequence_edges,
    extract_gnn_embeddings,
    filter_causal_edges,
    fit_predict_causal_gnn,
    fit_predict_gbdt_suite,
)
from graphguard.explain import compute_treeshap_report
import torch


def _make_synthetic_fraud(n: int = 360, d: int = 16, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    signal = 1.6 * X[:, 0] + 1.3 * X[:, 4] - 1.1 * X[:, 8] + 0.9 * X[:, 12]
    probs = 1.0 / (1.0 + np.exp(-(signal - 1.2)))
    y = rng.binomial(1, probs).astype(np.int64)
    # Ensure both classes exist in each split
    y[0], y[1] = 0, 1
    y[180], y[181] = 0, 1
    y[270], y[271] = 0, 1
    return (
        X[:180],
        y[:180],
        X[180:270],
        y[180:270],
        X[270:],
        y[270:],
    )


def test_gbdt_suite_and_ensemble_fast():
    X_tr, y_tr, X_va, y_va, X_te, _ = _make_synthetic_fraud()
    suite = fit_predict_gbdt_suite(X_tr, y_tr, X_va, y_va, X_te, seed=42, fast=True)

    expected_models = {"logistic", "hgb", "lightgbm", "xgboost", "catboost"}
    assert set(suite.keys()) == expected_models

    val_dict = {}
    test_dict = {}
    for name, res in suite.items():
        val_s = res["val_scores"]
        test_s = res["test_scores"]
        assert val_s.shape == (len(X_va),)
        assert test_s.shape == (len(X_te),)
        assert np.all((val_s >= 0.0) & (val_s <= 1.0))
        assert np.all((test_s >= 0.0) & (test_s <= 1.0))
        assert res["fit_sec"] >= 0.0
        assert res["model"] is not None
        val_dict[name] = val_s
        test_dict[name] = test_s

    ens = build_calibrated_ensemble(val_dict, y_va, test_dict)
    assert ens["name"] == "graphguard_ensemble"
    assert set(ens["weights"].keys()) == {"lightgbm", "xgboost", "catboost"}
    weights = np.array(list(ens["weights"].values()))
    assert np.all(weights >= 0.0)
    assert np.isclose(weights.sum(), 1.0, atol=1e-6)
    assert np.all((ens["val_scores"] >= 0.0) & (ens["val_scores"] <= 1.0))
    assert np.all((ens["test_scores"] >= 0.0) & (ens["test_scores"] <= 1.0))


def test_filter_causal_edges_and_sequence_builder():
    node_times = torch.tensor([1, 2, 3, 2, 5], dtype=torch.long)
    # Edges: (0->1: valid), (2->1: FUTURE->PAST invalid!), (3->1: valid <=), (4->0: invalid), (1->3: valid <=)
    edge_index = torch.tensor(
        [
            [0, 2, 3, 4, 1],
            [1, 1, 1, 0, 3],
        ],
        dtype=torch.long,
    )
    filtered_le = filter_causal_edges(edge_index, node_times, strict=False)
    assert filtered_le.shape == (2, 3)
    assert torch.all(node_times[filtered_le[0]] <= node_times[filtered_le[1]])

    filtered_lt = filter_causal_edges(edge_index, node_times, strict=True)
    assert filtered_lt.shape == (2, 1)
    assert filtered_lt[:, 0].tolist() == [0, 1]

    seq_edges = build_causal_sequence_edges(
        node_times=np.array([10, 20, 30, 15]),
        entity_ids=np.array([7, 7, 7, 9]),
        max_prev=2,
        strict=True,
    )
    assert seq_edges.shape == (2, 3)  # 0->1, 1->2, 0->2
    assert np.all(np.array([10, 20, 30, 15])[seq_edges[0].numpy()] < np.array([10, 20, 30, 15])[seq_edges[1].numpy()])


@pytest.mark.parametrize("model_cls", [TabularResMLP, CausalGraphSAGE, CausalGATv2])
def test_causal_gnn_forward_backward_embeddings_and_causality(model_cls):
    torch.manual_seed(42)
    n_nodes, in_dim, hidden_dim = 40, 10, 16
    x = torch.randn(n_nodes, in_dim)
    y = torch.randint(0, 2, (n_nodes,), dtype=torch.float32)
    node_times = torch.arange(n_nodes, dtype=torch.long)

    # Mix valid causal edges (u < v) and future-leaking edges (u > v)
    causal_src = torch.arange(0, 30)
    causal_dst = causal_src + 5
    future_src = torch.tensor([35, 38, 39])
    future_dst = torch.tensor([2, 5, 10])
    edge_index = torch.stack(
        [torch.cat([causal_src, future_src]), torch.cat([causal_dst, future_dst])]
    )

    model = model_cls(in_channels=in_dim, hidden_channels=hidden_dim, dropout=0.0)
    loss_fn = FocalLoss(alpha=0.25, gamma=2.0, pos_weight=2.0)

    model.train()
    logits = model(x, edge_index, node_times=node_times)
    assert logits.shape == (n_nodes,)
    loss = loss_fn(logits, y)
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None

    # Embeddings extraction
    emb = extract_gnn_embeddings(model, x, edge_index, node_times=node_times)
    assert emb.shape == (n_nodes, hidden_dim)
    assert np.isfinite(emb).all()

    # Future-perturbation invariance for nodes with t < cut=20
    cut = 20
    x_pert = x.clone()
    x_pert[node_times >= cut] += 50.0
    emb_base = extract_gnn_embeddings(model, x, edge_index, node_times=node_times)
    emb_pert = extract_gnn_embeddings(model, x_pert, edge_index, node_times=node_times)
    np.testing.assert_allclose(emb_base[:cut], emb_pert[:cut], rtol=0.0, atol=1e-6)


def test_fit_predict_causal_gnn_smoke():
    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_synthetic_fraud(n=360, d=16, seed=7)
    # Split 60/60/60
    X = np.vstack([X_tr[:60], X_va[:60], X_te[:60]])
    y = np.concatenate([y_tr[:60], y_va[:60], y_te[:60]])
    n = len(X)
    tr_m = np.zeros(n, dtype=bool)
    va_m = np.zeros(n, dtype=bool)
    te_m = np.zeros(n, dtype=bool)
    tr_m[:60] = True
    va_m[60:120] = True
    te_m[120:] = True

    times = np.arange(n, dtype=np.int64)
    ei = build_causal_sequence_edges(times, np.zeros(n, dtype=np.int64), max_prev=2)
    res = fit_predict_causal_gnn(
        arch="causal_gatv2",
        X=X,
        y=y,
        train_mask=tr_m,
        val_mask=va_m,
        test_mask=te_m,
        edge_index=ei,
        node_times=times,
        hidden_channels=16,
        heads=4,
        epochs=6,
        patience=4,
        seed=42,
    )
    assert res["val_scores"].shape == (60,)
    assert res["test_scores"].shape == (60,)
    assert res["val_embeddings"].shape == (60, 16)
    assert np.all((res["test_scores"] >= 0.0) & (res["test_scores"] <= 1.0))


def test_treeshap_report_and_deletion_fidelity():
    X_tr, y_tr, X_va, y_va, X_te, _ = _make_synthetic_fraud(n=360, d=16, seed=11)
    suite = fit_predict_gbdt_suite(X_tr, y_tr, X_va, y_va, X_te, seed=11, fast=True)
    lgb_model = suite["lightgbm"]["model"]

    feature_names = [f"f_{i}" for i in range(16)]
    feature_groups = {
        "tabular": feature_names[0:4],
        "entity_history": feature_names[4:8],
        "velocity_windows": feature_names[8:12],
        "graph_2hop_directed": feature_names[12:16],
    }
    report = compute_treeshap_report(
        model=lgb_model,
        X_sample=X_te,
        feature_names=feature_names,
        feature_groups=feature_groups,
        top_k_alerts=40,
        scores=suite["lightgbm"]["test_scores"],
    )

    assert len(report["global_top_features"]) == 15
    grp_pct = report["group_importance_pct"]
    assert set(grp_pct.keys()) == {
        "tabular",
        "entity_history",
        "velocity_windows",
        "graph_2hop_directed",
    }
    assert np.isclose(sum(grp_pct.values()), 100.0, atol=1e-4)
    assert len(report["local_alert_reasons"]) > 0
    assert len(report["local_alert_reasons"][0]["top_reasons"]) == 5

    fid = report["deletion_fidelity"]
    assert fid["n_alerts"] == 40
    assert fid["top3_shap_drop"] > fid["random3_drop"]
    assert fid["fidelity_gap"] > 0.0
