"""SOTA GBDT & linear baseline model suite plus leakage-free convex ensemble."""

from __future__ import annotations

import sys
import time
from typing import Any, Sequence

_TORCH_LOADED_BEFORE_LGB = sys.platform == "darwin" and "torch" in sys.modules

import catboost as cb
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_ENSEMBLE_PRIORITY: tuple[str, ...] = (
    "lightgbm",
    "xgboost",
    "catboost",
    "causal_gnn",
    "causal_gatv2",
    "causal_graphsage",
)


def _to_numpy_2d(X: Any, dtype: np.dtype = np.float32) -> np.ndarray:
    """Convert array-like / pandas / polars table to contiguous 2D numpy array."""
    if hasattr(X, "to_numpy"):
        arr = X.to_numpy()
    else:
        arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=dtype)


def _to_numpy_1d(y: Any, dtype: np.dtype = np.int64) -> np.ndarray:
    """Convert target vector to contiguous 1D numpy array."""
    if hasattr(y, "to_numpy"):
        arr = y.to_numpy()
    else:
        arr = np.asarray(y)
    return np.ascontiguousarray(arr.ravel(), dtype=dtype)


def _predict_pos_proba(model: Any, X: np.ndarray) -> np.ndarray:
    """Return calibrated/raw positive-class probability scores clipped to [0, 1]."""
    probs = model.predict_proba(X)[:, 1]
    return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)


def fit_predict_gbdt_suite(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    X_test: Any,
    seed: int = 42,
    fast: bool = False,
    max_trees: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit logistic, HGB, LightGBM, XGBoost, and CatBoost strictly on Train/Val.

    Early stopping uses (X_val, y_val) ONLY. Test features are used exclusively
    for final one-shot inference after fitting completes.
    """
    X_tr = _to_numpy_2d(X_train, dtype=np.float32)
    X_va = _to_numpy_2d(X_val, dtype=np.float32)
    X_te = _to_numpy_2d(X_test, dtype=np.float32)
    y_tr = _to_numpy_1d(y_train, dtype=np.int64)
    y_va = _to_numpy_1d(y_val, dtype=np.int64)

    n_jobs = 1 if fast else 4
    lgb_n_jobs = 1 if (fast or _TORCH_LOADED_BEFORE_LGB) else 4
    n_trees = max_trees if max_trees is not None else (60 if fast else 600)
    early_rounds = 15 if fast else min(35, max(15, n_trees // 8))
    results: dict[str, dict[str, Any]] = {}

    # 1. Logistic Regression (train-only imputer + scaler, zero leakage)
    t0 = time.perf_counter()
    logistic_model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=150 if fast else 300, random_state=seed)),
        ]
    )
    logistic_model.fit(X_tr, y_tr)
    results["logistic"] = {
        "val_scores": _predict_pos_proba(logistic_model, X_va),
        "test_scores": _predict_pos_proba(logistic_model, X_te),
        "fit_sec": float(time.perf_counter() - t0),
        "model": logistic_model,
    }

    # 2. HistGradientBoostingClassifier
    t0 = time.perf_counter()
    hgb_model = HistGradientBoostingClassifier(
        max_iter=min(n_trees, 200),
        learning_rate=0.06,
        max_leaf_nodes=31 if fast else 63,
        random_state=seed,
    )
    hgb_model.fit(X_tr, y_tr)
    results["hgb"] = {
        "val_scores": _predict_pos_proba(hgb_model, X_va),
        "test_scores": _predict_pos_proba(hgb_model, X_te),
        "fit_sec": float(time.perf_counter() - t0),
        "model": hgb_model,
    }

    # 3. LightGBM with validation PR-AUC early stopping
    t0 = time.perf_counter()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=n_trees,
        learning_rate=0.05,
        num_leaves=31 if fast else 63,
        subsample_for_bin=50000 if fast else 200000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=seed,
        n_jobs=lgb_n_jobs,
        verbose=-1,
    )
    lgb_model.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=early_rounds, verbose=False)],
    )
    results["lightgbm"] = {
        "val_scores": _predict_pos_proba(lgb_model, X_va),
        "test_scores": _predict_pos_proba(lgb_model, X_te),
        "fit_sec": float(time.perf_counter() - t0),
        "model": lgb_model,
    }

    # 4. XGBoost with validation AUCPR early stopping
    t0 = time.perf_counter()
    xgb_model = xgb.XGBClassifier(
        n_estimators=n_trees,
        learning_rate=0.05,
        max_depth=5 if fast else 7,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=early_rounds,
        random_state=seed,
        n_jobs=lgb_n_jobs,
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    results["xgboost"] = {
        "val_scores": _predict_pos_proba(xgb_model, X_va),
        "test_scores": _predict_pos_proba(xgb_model, X_te),
        "fit_sec": float(time.perf_counter() - t0),
        "model": xgb_model,
    }

    # 5. CatBoost with validation PRAUC early stopping
    t0 = time.perf_counter()
    cb_model = cb.CatBoostClassifier(
        iterations=n_trees,
        learning_rate=0.06,
        depth=4 if fast else 6,
        eval_metric="PRAUC",
        early_stopping_rounds=early_rounds,
        random_seed=seed,
        thread_count=n_jobs,
        verbose=0,
        allow_writing_files=False,
    )
    cb_model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    results["catboost"] = {
        "val_scores": _predict_pos_proba(cb_model, X_va),
        "test_scores": _predict_pos_proba(cb_model, X_te),
        "fit_sec": float(time.perf_counter() - t0),
        "model": cb_model,
    }

    return results


def build_calibrated_ensemble(
    val_scores_dict: dict[str, np.ndarray],
    y_val: Any,
    test_scores_dict: dict[str, np.ndarray],
    candidate_models: Sequence[str] | None = None,
    l2_reg: float = 1e-3,
) -> dict[str, Any]:
    """Learn non-negative convex ensemble weights strictly on validation data.

    Never touches test labels. Combines top diverse models (LightGBM, XGBoost,
    CatBoost, and optionally Causal GNN) into ``graphguard_ensemble``.
    """
    shared = set(val_scores_dict.keys()) & set(test_scores_dict.keys())
    if not shared:
        raise ValueError("val_scores_dict and test_scores_dict share no common model keys.")

    if candidate_models is not None:
        selected = [m for m in candidate_models if m in shared]
    else:
        selected = [m for m in DEFAULT_ENSEMBLE_PRIORITY if m in shared]
        if not selected:
            selected = sorted(shared)

    if not selected:
        raise ValueError("No requested candidate models found in score dictionaries.")

    y_va = _to_numpy_1d(y_val, dtype=np.int64)
    P_val = np.column_stack([np.clip(np.asarray(val_scores_dict[m], dtype=np.float64), 1e-7, 1.0 - 1e-7) for m in selected])
    P_test = np.column_stack([np.clip(np.asarray(test_scores_dict[m], dtype=np.float64), 1e-7, 1.0 - 1e-7) for m in selected])

    n_models = len(selected)
    if n_models == 1 or len(np.unique(y_va)) < 2:
        weights = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    else:
        uniform = np.full(n_models, 1.0 / n_models, dtype=np.float64)

        def _objective(theta: np.ndarray) -> float:
            w = softmax(theta)
            blend = np.clip(P_val @ w, 1e-7, 1.0 - 1e-7)
            loss = log_loss(y_va, blend, labels=[0, 1])
            reg = l2_reg * float(np.sum((w - uniform) ** 2))
            return float(loss + reg)

        opt = minimize(_objective, np.zeros(n_models, dtype=np.float64), method="BFGS")
        weights = softmax(opt.x)
        weights = weights / weights.sum()

    ens_val = np.clip(P_val @ weights, 0.0, 1.0)
    ens_test = np.clip(P_test @ weights, 0.0, 1.0)

    return {
        "name": "graphguard_ensemble",
        "val_scores": ens_val,
        "test_scores": ens_test,
        "weights": {name: float(w) for name, w in zip(selected, weights)},
    }
