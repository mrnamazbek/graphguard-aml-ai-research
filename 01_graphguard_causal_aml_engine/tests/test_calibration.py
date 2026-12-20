"""Unit tests for static validation thresholding, causal rolling calibration, and PSI."""

from __future__ import annotations

import time

import numpy as np
import pytest

from graphguard.calibration.thresholds import (
    RollingQuantileCalibrator,
    psi,
    threshold_for_fpr,
)


def test_threshold_for_fpr_respects_budget_and_ties() -> None:
    rng = np.random.default_rng(123)
    y_val = np.zeros(2000, dtype=np.int64)
    y_val[:40] = 1
    scores = rng.beta(1.5, 10.0, size=2000)
    scores[:40] = rng.beta(8.0, 2.0, size=40)

    thr = threshold_for_fpr(y_val, scores, max_fpr=0.01)
    empirical_fpr = float((scores[y_val == 0] >= thr).mean())
    assert empirical_fpr <= 0.01
    assert empirical_fpr >= 0.008

    # Tie-heavy negative scores must still satisfy <= max_fpr strictly
    tied_y = np.array([0] * 100 + [1] * 10)
    tied_scores = np.array([0.5] * 100 + [0.9] * 10)
    tied_thr = threshold_for_fpr(tied_y, tied_scores, max_fpr=0.05)
    assert float((tied_scores[tied_y == 0] >= tied_thr).mean()) <= 0.05


@pytest.mark.parametrize("update_every", [1, 500])
def test_rolling_calibrator_strict_causality(update_every: int) -> None:
    rng = np.random.default_rng(99)
    scores = rng.uniform(0.0, 1.0, size=2500)
    cut_idx = 1200

    cal_orig = RollingQuantileCalibrator(
        target_alert_rate=0.02,
        window_size=800,
        min_history=200,
        init_threshold=0.95,
        update_every=update_every,
    )
    flags_orig, thr_orig = cal_orig.predict(scores, return_thresholds=True)

    scores_pert = scores.copy()
    scores_pert[cut_idx:] = 0.9999
    cal_pert = RollingQuantileCalibrator(
        target_alert_rate=0.02,
        window_size=800,
        min_history=200,
        init_threshold=0.95,
        update_every=update_every,
    )
    flags_pert, thr_pert = cal_pert.predict(scores_pert, return_thresholds=True)

    assert np.array_equal(flags_orig[:cut_idx], flags_pert[:cut_idx])
    assert np.array_equal(thr_orig[:cut_idx], thr_pert[:cut_idx])


def test_rolling_calibrator_recovers_fpr_under_20pct_drift() -> None:
    rng = np.random.default_rng(42)
    # Validation split (1% fraud)
    n_val = 20_000
    y_val = (rng.random(n_val) < 0.01).astype(np.int64)
    val_scores = np.where(
        y_val == 1,
        rng.normal(0.85, 0.08, size=n_val),
        rng.normal(0.25, 0.10, size=n_val),
    )
    val_scores = np.clip(val_scores, 0.0, 1.0)
    init_thr = threshold_for_fpr(y_val, val_scores, max_fpr=0.01)

    # Drifted test stream: +20% upward covariate/score shift across negatives & positives
    n_test = 60_000
    y_test = (rng.random(n_test) < 0.01).astype(np.int64)
    test_scores_raw = np.where(
        y_test == 1,
        rng.normal(0.85, 0.08, size=n_test),
        rng.normal(0.25, 0.10, size=n_test),
    )
    test_scores = np.clip(test_scores_raw + 0.20, 0.0, 1.0)

    # Static threshold suffers severe FPR explosion under +20% drift
    static_fpr = float((test_scores[y_test == 0] >= init_thr).mean())
    assert static_fpr > 0.10

    # PSI flags the major shift (> 0.2)
    drift_psi = psi(val_scores, test_scores)
    assert drift_psi > 0.2
    assert psi(val_scores, val_scores) == 0.0

    # Causal rolling quantile calibrator adapts using ONLY past test scores (zero labels!)
    calibrator = RollingQuantileCalibrator(
        target_alert_rate=0.01,
        window_size=5000,
        min_history=500,
        init_threshold=init_thr,
        update_every=250,
    )
    flags = calibrator.predict(test_scores)

    # Evaluate post-adaptation region (after initial window warm-up)
    post = slice(6000, None)
    adapted_fpr = float((flags[post][y_test[post] == 0]).mean())
    assert adapted_fpr <= 0.01 + 0.005


def test_rolling_calibrator_500k_throughput() -> None:
    rng = np.random.default_rng(7)
    scores = rng.random(500_000)
    calibrator = RollingQuantileCalibrator(
        target_alert_rate=0.01,
        window_size=5000,
        min_history=500,
        init_threshold=0.99,
        update_every=500,
    )
    t0 = time.perf_counter()
    flags = calibrator.predict(scores)
    elapsed = time.perf_counter() - t0

    assert flags.shape == (500_000,)
    assert elapsed < 0.25  # typically < 0.05s on M3


def test_predict_one_matches_predict_batch() -> None:
    rng = np.random.default_rng(5)
    scores = rng.random(300)

    c1 = RollingQuantileCalibrator(
        target_alert_rate=0.05, window_size=50, min_history=20, init_threshold=0.9, update_every=1
    )
    c2 = RollingQuantileCalibrator(
        target_alert_rate=0.05, window_size=50, min_history=20, init_threshold=0.9, update_every=1
    )

    f_batch, t_batch = c1.predict(scores, return_thresholds=True)
    f_stream = []
    t_stream = []
    for s in scores:
        flag, thr = c2.predict_one(float(s))
        f_stream.append(flag)
        t_stream.append(thr)

    assert np.array_equal(f_batch, np.array(f_stream))
    assert np.array_equal(t_batch, np.array(t_stream))
