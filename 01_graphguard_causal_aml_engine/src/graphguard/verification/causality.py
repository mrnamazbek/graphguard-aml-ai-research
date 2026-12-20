"""Automated future-perturbation invariance and cold-start causality checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

_COLD_START_ZEROS: tuple[str, ...] = (
    "src_log_seen",
    "dst_log_seen",
    "edge_log_seen",
    "src_mean_log_amt",
    "dst_mean_log_amt",
    "src_log_gap",
    "dst_log_gap",
    "edge_log_gap",
    "src_distinct_dst",
    "dst_distinct_src",
    "src_cnt_w1",
    "src_amt_w1",
    "src_cnt_w2",
    "src_amt_w2",
    "src_cnt_w3",
    "dst_cnt_w1",
    "dst_cnt_w2",
    "src_burst_1_24",
    "src_amt_burst_1_24",
    "dst_prev_src_mean_deg",
    "src_prev_dst_mean_deg",
    "src_in_seen",
    "src_in_amt",
    "src_net_flow",
    "is_reciprocal_edge",
    "aux_log_seen",
    "aux_distinct_src",
    "src_aux_log_seen",
)

_COLD_START_ONES: tuple[str, ...] = (
    "src_is_new",
    "dst_is_new",
    "edge_is_new",
    "src_amt_ratio",
    "dst_amt_ratio",
    "src_fan_ratio",
)


def _extract_matrix(
    output: pl.DataFrame | pd.DataFrame | tuple[np.ndarray, Sequence[str]] | np.ndarray,
    feature_names: Sequence[str] | None,
) -> tuple[np.ndarray, list[str]]:
    """Extract a 2D float64 matrix and column names from build_fn output."""
    if isinstance(output, pl.DataFrame):
        return output.to_numpy().astype(np.float64, copy=False), list(output.columns)
    if isinstance(output, pd.DataFrame):
        return output.to_numpy(dtype=np.float64, copy=False), list(output.columns)
    if isinstance(output, tuple) and len(output) == 2:
        arr, cols = output
        return np.asarray(arr, dtype=np.float64), list(cols)
    if isinstance(output, np.ndarray):
        cols = list(feature_names) if feature_names is not None else [f"f_{i}" for i in range(output.shape[1])]
        return np.asarray(output, dtype=np.float64), cols
    raise TypeError(f"Unsupported build_fn return type: {type(output)!r}")


def _perturb_future_rows(
    df: pl.DataFrame | pd.DataFrame | Mapping[str, Any],
    cut_idx: int,
    *,
    ts_col: str,
    src_col: str,
    dst_col: str,
    amt_col: str,
    aux_col: str,
) -> pl.DataFrame | pd.DataFrame | dict[str, np.ndarray]:
    """Return a copy of df with all rows >= cut_idx perturbed while preserving monotonic ts."""
    if isinstance(df, pl.DataFrame):
        n = df.height
        mask = np.arange(n) >= cut_idx
        updates: list[pl.Series] = []
        if amt_col in df.columns:
            amt = df[amt_col].to_numpy().astype(np.float64, copy=True)
            amt[mask] = amt[mask] * 3.7 + 123.45
            updates.append(pl.Series(amt_col, amt))
        if dst_col in df.columns:
            dst = df[dst_col].to_numpy().astype(np.int64, copy=True)
            # Mix an adversarial reverse-edge target from row 0 (if available) and large offset
            src_0 = int(df[src_col][0]) if src_col in df.columns else 0
            dst[mask] = dst[mask] + 1_000_000_007
            dst[cut_idx] = src_0
            updates.append(pl.Series(dst_col, dst))
        if ts_col in df.columns:
            ts = df[ts_col].to_numpy().astype(np.int64, copy=True)
            ts[mask] = ts[mask] + 500_000
            updates.append(pl.Series(ts_col, ts))
        if aux_col in df.columns:
            aux = df[aux_col].to_numpy().astype(np.int64, copy=True)
            aux[mask] = aux[mask] + 999_999
            updates.append(pl.Series(aux_col, aux))
        return df.with_columns(updates)

    if isinstance(df, pd.DataFrame):
        pert = df.copy(deep=True)
        sl = slice(cut_idx, None)
        if amt_col in pert.columns:
            pert.iloc[sl, pert.columns.get_loc(amt_col)] = (
                pert.iloc[sl, pert.columns.get_loc(amt_col)].to_numpy(dtype=np.float64) * 3.7 + 123.45
            )
        if dst_col in pert.columns:
            dst_vals = pert.iloc[sl, pert.columns.get_loc(dst_col)].to_numpy(dtype=np.int64) + 1_000_000_007
            if src_col in pert.columns:
                dst_vals[0] = int(pert.iloc[0, pert.columns.get_loc(src_col)])
            pert.iloc[sl, pert.columns.get_loc(dst_col)] = dst_vals
        if ts_col in pert.columns:
            pert.iloc[sl, pert.columns.get_loc(ts_col)] = (
                pert.iloc[sl, pert.columns.get_loc(ts_col)].to_numpy(dtype=np.int64) + 500_000
            )
        if aux_col in pert.columns:
            pert.iloc[sl, pert.columns.get_loc(aux_col)] = (
                pert.iloc[sl, pert.columns.get_loc(aux_col)].to_numpy(dtype=np.int64) + 999_999
            )
        return pert

    if isinstance(df, Mapping):
        pert_dict = {k: np.array(v, copy=True) for k, v in df.items()}
        if amt_col in pert_dict:
            pert_dict[amt_col][cut_idx:] = pert_dict[amt_col][cut_idx:] * 3.7 + 123.45
        if dst_col in pert_dict:
            pert_dict[dst_col][cut_idx:] = pert_dict[dst_col][cut_idx:] + 1_000_000_007
            if src_col in pert_dict:
                pert_dict[dst_col][cut_idx] = int(pert_dict[src_col][0])
        if ts_col in pert_dict:
            pert_dict[ts_col][cut_idx:] = pert_dict[ts_col][cut_idx:] + 500_000
        if aux_col in pert_dict:
            pert_dict[aux_col][cut_idx:] = pert_dict[aux_col][cut_idx:] + 999_999
        return pert_dict

    raise TypeError(f"Unsupported df type: {type(df)!r}")


def verify_strict_causality(
    build_fn: Callable[[Any], Any],
    df: pl.DataFrame | pd.DataFrame | Mapping[str, Any],
    cut_idx: int,
    *,
    feature_names: Sequence[str] | None = None,
    ts_col: str = "ts",
    src_col: str = "src_id",
    dst_col: str = "dst_id",
    amt_col: str = "amt",
    aux_col: str = "aux_id",
) -> dict[str, Any]:
    """Verify strict causality (< t only) via future-perturbation invariance and cold-start checks.

    Checks performed:
    1. All output entries are finite (no NaN or Inf) in both original and perturbed runs.
    2. Prefix `[:cut_idx]` is bit-identical (`np.array_equal`, atol=0, rtol=0) after
       perturbing `amt`, `dst_id`, `ts`, and `aux_id` for all rows `>= cut_idx`.
    3. Row 0 exhibits exact zero-history / cold-start values.

    Raises:
        ValueError: If `cut_idx` is out of range.
        AssertionError: If any causality, finiteness, or cold-start check fails.
    """
    n_rows = len(df[ts_col]) if isinstance(df, Mapping) else len(df)
    if not (0 < cut_idx < n_rows):
        raise ValueError(f"cut_idx must satisfy 0 < cut_idx < {n_rows}, got {cut_idx}.")

    X_orig, cols = _extract_matrix(build_fn(df), feature_names)
    df_pert = _perturb_future_rows(
        df,
        cut_idx,
        ts_col=ts_col,
        src_col=src_col,
        dst_col=dst_col,
        amt_col=amt_col,
        aux_col=aux_col,
    )
    X_pert, cols_pert = _extract_matrix(build_fn(df_pert), feature_names)

    if cols != cols_pert:
        raise AssertionError(f"Feature columns changed under future perturbation: {cols} vs {cols_pert}")

    if not np.isfinite(X_orig).all():
        bad = np.argwhere(~np.isfinite(X_orig))[:5]
        raise AssertionError(f"Non-finite values found in X_orig at indices {bad.tolist()}")
    if not np.isfinite(X_pert).all():
        bad = np.argwhere(~np.isfinite(X_pert))[:5]
        raise AssertionError(f"Non-finite values found in X_pert at indices {bad.tolist()}")

    prefix_orig = X_orig[:cut_idx]
    prefix_pert = X_pert[:cut_idx]
    if not np.array_equal(prefix_orig, prefix_pert):
        diff_mask = prefix_orig != prefix_pert
        diff_locs = np.argwhere(diff_mask)[:5]
        details = [
            (int(r), cols[int(c)], float(prefix_orig[r, c]), float(prefix_pert[r, c]))
            for r, c in diff_locs
        ]
        raise AssertionError(
            f"Future leakage detected! Prefix [: {cut_idx}] is not bit-identical. "
            f"First diffs (row, col, orig, pert): {details}"
        )

    col_to_idx = {name: idx for idx, name in enumerate(cols)}
    for name in _COLD_START_ZEROS:
        if name in col_to_idx:
            val = float(X_orig[0, col_to_idx[name]])
            if val != 0.0:
                raise AssertionError(f"Cold-start violation at row 0: {name}={val} (expected 0.0)")
    for name in _COLD_START_ONES:
        if name in col_to_idx:
            val = float(X_orig[0, col_to_idx[name]])
            if val != 1.0:
                raise AssertionError(f"Cold-start violation at row 0: {name}={val} (expected 1.0)")

    return {
        "passed": True,
        "n_rows": n_rows,
        "n_features": len(cols),
        "cut_idx": cut_idx,
    }
