"""Static and strictly causal online score threshold calibration & PSI drift detection."""

from __future__ import annotations

import numpy as np


def threshold_for_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.01,
) -> float:
    """Compute a static validation threshold guaranteeing empirical FPR <= max_fpr.

    Uses only negative validation examples (`y_true == 0`) with tie-safe
    selection via `np.nextafter`.

    Args:
        y_true: Binary validation labels (0 = negative, 1 = positive).
        scores: Predicted risk scores on the validation split.
        max_fpr: Target maximum false positive rate in `(0, 1)`.

    Returns:
        Threshold `thr` such that `(scores[y_true == 0] >= thr).mean() <= max_fpr`.
    """
    y_arr = np.asarray(y_true)
    s_arr = np.asarray(scores, dtype=np.float64)
    if y_arr.ndim != 1 or s_arr.ndim != 1 or y_arr.shape[0] != s_arr.shape[0]:
        raise ValueError("y_true and scores must be 1D arrays of equal length.")
    if y_arr.shape[0] == 0:
        raise ValueError("y_true and scores must be non-empty.")
    if not (0.0 < max_fpr < 1.0):
        raise ValueError(f"max_fpr must be in (0, 1), got {max_fpr}.")

    neg_scores = s_arr[y_arr == 0]
    if neg_scores.size == 0:
        raise ValueError("Validation split must contain at least one negative example (y_true == 0).")

    sorted_neg = np.sort(neg_scores)
    n_neg = sorted_neg.size
    max_fp = int(np.floor(max_fpr * n_neg))

    if max_fp <= 0:
        return float(np.nextafter(sorted_neg[-1], np.inf))
    if max_fp >= n_neg:
        return float(sorted_neg[0])

    cutoff_idx = n_neg - max_fp - 1
    return float(np.nextafter(sorted_neg[cutoff_idx], np.inf))


class RollingQuantileCalibrator:
    """Strictly causal online threshold controller using a rolling score ring buffer.

    For each incoming score (or chunk of size `update_every`), predictions
    `flag_t = (score_t >= thr_t)` use ONLY past scores `< t` stored in the rolling
    window (or `init_threshold` while `n_seen < min_history`). Observed scores are
    appended to the ring buffer AFTER prediction, ensuring zero future leakage and
    zero test-label usage.
    """

    def __init__(
        self,
        target_alert_rate: float = 0.01,
        window_size: int = 5000,
        min_history: int = 500,
        init_threshold: float | None = None,
        update_every: int = 1,
    ) -> None:
        if not (0.0 < target_alert_rate < 1.0):
            raise ValueError(f"target_alert_rate must be in (0, 1), got {target_alert_rate}.")
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}.")
        if min_history < 0:
            raise ValueError(f"min_history must be >= 0, got {min_history}.")
        if update_every <= 0:
            raise ValueError(f"update_every must be positive, got {update_every}.")

        self.target_alert_rate = float(target_alert_rate)
        self.window_size = int(window_size)
        self.min_history = int(min_history)
        self.init_threshold = None if init_threshold is None else float(init_threshold)
        self.update_every = int(update_every)

        self._buf = np.empty(self.window_size, dtype=np.float64)
        self._pos = 0
        self._count = 0
        self._n_seen = 0
        self._current_threshold: float = (
            self.init_threshold if self.init_threshold is not None else float("inf")
        )

    @property
    def n_seen(self) -> int:
        """Total number of scores observed so far."""
        return self._n_seen

    @property
    def current_threshold(self) -> float:
        """Current causal decision threshold based only on past scores."""
        return self._current_threshold

    def reset(self) -> None:
        """Reset internal ring buffer and counters to initial warm-up state."""
        self._pos = 0
        self._count = 0
        self._n_seen = 0
        self._current_threshold = (
            self.init_threshold if self.init_threshold is not None else float("inf")
        )

    def _compute_threshold(self) -> float:
        if self._n_seen < self.min_history or self._count == 0:
            return self.init_threshold if self.init_threshold is not None else float("inf")
        active = self._buf if self._count == self.window_size else self._buf[: self._count]
        q_idx = int(np.ceil((1.0 - self.target_alert_rate) * active.size)) - 1
        q_idx = max(0, min(q_idx, active.size - 1))
        # np.partition runs in O(W) vs O(W log W) sort for high-throughput recalibration
        return float(np.partition(active, q_idx)[q_idx])

    def _append_chunk(self, chunk: np.ndarray) -> None:
        m = chunk.size
        if m == 0:
            return
        if m >= self.window_size:
            self._buf[:] = chunk[-self.window_size :]
            self._pos = 0
            self._count = self.window_size
        else:
            first = min(m, self.window_size - self._pos)
            self._buf[self._pos : self._pos + first] = chunk[:first]
            rem = m - first
            if rem > 0:
                self._buf[:rem] = chunk[first:]
            self._pos = (self._pos + m) % self.window_size
            self._count = min(self.window_size, self._count + m)
        self._n_seen += m

    def predict_one(self, score: float) -> tuple[bool, float]:
        """Predict alert flag for a single incoming score, then update buffer."""
        if self._n_seen % self.update_every == 0:
            self._current_threshold = self._compute_threshold()
        thr = self._current_threshold
        flag = bool(score >= thr)
        self._buf[self._pos] = float(score)
        self._pos = (self._pos + 1) % self.window_size
        if self._count < self.window_size:
            self._count += 1
        self._n_seen += 1
        return flag, thr

    def predict(
        self,
        scores: np.ndarray,
        *,
        return_thresholds: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run strictly causal calibration over a stream of test scores.

        Args:
            scores: 1D array of incoming risk scores in temporal order.
            return_thresholds: If True, also return the per-event thresholds used.

        Returns:
            Boolean alert array `flags` (or `(flags, thresholds)` if `return_thresholds=True`).
        """
        s_arr = np.asarray(scores, dtype=np.float64)
        if s_arr.ndim != 1:
            raise ValueError("scores must be a 1D array.")
        n = s_arr.size
        flags = np.empty(n, dtype=bool)
        thresholds = np.empty(n, dtype=np.float64) if return_thresholds else None

        step = self.update_every
        for start in range(0, n, step):
            end = min(start + step, n)
            thr = self._compute_threshold()
            self._current_threshold = thr
            chunk = s_arr[start:end]
            flags[start:end] = chunk >= thr
            if thresholds is not None:
                thresholds[start:end] = thr
            self._append_chunk(chunk)

        if thresholds is not None:
            return flags, thresholds
        return flags


def psi(
    ref_scores: np.ndarray,
    cur_scores: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current scores.

    Args:
        ref_scores: Baseline (e.g. validation) scores defining quantile bin edges.
        cur_scores: Current/production scores to compare against baseline.
        n_bins: Number of quantile bins.
        eps: Floor probability to avoid `log(0)` when bins are empty.

    Returns:
        Non-negative PSI value (`0.0` when distributions match; `> 0.2` indicates major shift).
    """
    ref = np.asarray(ref_scores, dtype=np.float64)
    cur = np.asarray(cur_scores, dtype=np.float64)
    if ref.ndim != 1 or cur.ndim != 1:
        raise ValueError("ref_scores and cur_scores must be 1D arrays.")
    if ref.size == 0 or cur.size == 0:
        raise ValueError("ref_scores and cur_scores must be non-empty.")
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        # Degenerate constant reference scores: fall back to two-sided threshold around value
        val = float(edges[0])
        edges = np.array([-np.inf, val, np.inf], dtype=np.float64)
    else:
        edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts.astype(np.float64) / ref.size, eps, None)
    cur_pct = np.clip(cur_counts.astype(np.float64) / cur.size, eps, None)

    value = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, value)
