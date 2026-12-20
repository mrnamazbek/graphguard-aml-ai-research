"""Strictly causal (< t only, label-free) temporal graph feature builder.

Optimized with O(N log N) NumPy group/rolling primitives so ultra-high-cardinality
transaction graphs (e.g. PaySim 6.36M rows / 9.07M unique accounts) execute in
seconds while preserving exact bit-level causality (atol=0, rtol=0).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

BASE_FEATURES: tuple[str, ...] = (
    # Source lifetime + cold-start
    "src_log_seen",
    "src_is_new",
    "src_mean_log_amt",
    "src_amt_ratio",
    "src_log_gap",
    "src_distinct_dst",
    # Destination lifetime + cold-start
    "dst_log_seen",
    "dst_is_new",
    "dst_mean_log_amt",
    "dst_amt_ratio",
    "dst_log_gap",
    "dst_distinct_src",
    # Typed edge (src, dst)
    "edge_log_seen",
    "edge_is_new",
    "edge_log_gap",
    # Multi-scale rolling velocity windows
    "src_cnt_w1",
    "src_amt_w1",
    "src_cnt_w2",
    "src_amt_w2",
    "src_cnt_w3",
    "dst_cnt_w1",
    "dst_cnt_w2",
    "src_burst_1_24",
    "src_amt_burst_1_24",
    # Causal 2-hop structural neighborhood signals
    "dst_prev_src_mean_deg",
    "src_prev_dst_mean_deg",
)

AUX_FEATURES: tuple[str, ...] = (
    "aux_log_seen",
    "aux_distinct_src",
    "src_aux_log_seen",
)

DIRECTED_FEATURES: tuple[str, ...] = (
    "src_in_seen",
    "src_in_amt",
    "src_net_flow",
    "src_fan_ratio",
    "is_reciprocal_edge",
)


def splitmix64_pair_hash(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    """Compute a collision-resistant 64-bit SplitMix64 pair hash for int64 arrays."""
    arr_a = np.asarray(a, dtype=np.uint64)
    arr_b = np.asarray(b, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = arr_a + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))

        y = arr_b + np.uint64(0x9E3779B97F4A7C15)
        y = (y ^ (y >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        y = (y ^ (y >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        y = y ^ (y >> np.uint64(31))

        h = x ^ (y + np.uint64(0x9E3779B97F4A7C15) + (x << np.uint64(6)) + (x >> np.uint64(2)))
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h = h ^ (h >> np.uint64(31))
    return h


def get_feature_names(*, has_aux: bool = False, directed: bool = False) -> list[str]:
    """Return ordered output feature names for the given configuration."""
    names = list(BASE_FEATURES)
    if has_aux:
        names.extend(AUX_FEATURES)
    if directed:
        names.extend(DIRECTED_FEATURES)
    return names


def _to_canonical_polars(
    data: pl.DataFrame | pd.DataFrame | Mapping[str, Any],
    *,
    ts_col: str,
    src_col: str,
    dst_col: str,
    amt_col: str,
    aux_col: str | None,
) -> tuple[pl.DataFrame, bool]:
    """Normalize input table/arrays into canonical Polars DataFrame and validate monotonicity."""
    if isinstance(data, pl.DataFrame):
        df = data
    elif isinstance(data, pd.DataFrame):
        df = pl.from_pandas(data)
    elif isinstance(data, Mapping):
        df = pl.DataFrame(dict(data))
    else:
        raise TypeError(f"Unsupported input type: {type(data)!r}")

    required = [ts_col, src_col, dst_col, amt_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    has_aux = aux_col is not None and aux_col in df.columns
    select_exprs = [
        pl.col(ts_col).cast(pl.Int64).alias(ts_col),
        pl.col(src_col).cast(pl.Int64).alias(src_col),
        pl.col(dst_col).cast(pl.Int64).alias(dst_col),
        pl.col(amt_col).cast(pl.Float64).alias(amt_col),
    ]
    if has_aux and aux_col is not None:
        select_exprs.append(pl.col(aux_col).cast(pl.Int64).alias(aux_col))

    canonical = df.select(select_exprs)

    if canonical.height > 1:
        is_monotonic = canonical.select(
            (pl.col(ts_col).diff().drop_nulls() >= 0).all()
        ).item()
        if not is_monotonic:
            raise ValueError(
                f"Column '{ts_col}' must be monotonically non-decreasing for causal extraction."
            )

    return canonical, has_aux


def _per_group_inclusive_cumsum(
    grp_id: np.ndarray,
    is_new_grp: np.ndarray,
    grp_starts: np.ndarray,
    vals_sorted: np.ndarray,
) -> np.ndarray:
    """Bit-isolated per-group inclusive float64 cumsum skipping singleton groups.

    Singleton groups copy their single value directly without touching Polars,
    eliminating massive overhead on high-cardinality graphs (e.g. PaySim 6.35M
    unique senders) while guaranteeing zero cross-group float mantissa leakage.
    """
    n = len(grp_id)
    out = vals_sorted.astype(np.float64, copy=True)
    if n <= 1:
        return out

    g_sizes = np.diff(np.append(grp_starts, n))
    multi = g_sizes[grp_id] > 1
    if not np.any(multi):
        return out

    gm = grp_id[multi]
    vm = out[multi]
    is_new_m = np.empty(len(gm), dtype=bool)
    is_new_m[0] = True
    if len(gm) > 1:
        is_new_m[1:] = gm[1:] != gm[:-1]

    # Fast pure-NumPy prefix scan with per-group zero reset using group-local offsets?
    # Note: gm is already contiguous sorted runs; cumsum per run in Polars is safe & bit-isolated
    # on the compact multi-row slice.
    cs_m = (
        pl.DataFrame({"g": gm, "v": vm})
        .select(pl.col("v").cum_sum().over("g").alias("cs"))["cs"]
        .to_numpy()
    )
    out[multi] = cs_m
    return out


def _group_causal_stats(
    key_cols: np.ndarray | tuple[np.ndarray, np.ndarray],
    ts: np.ndarray | None,
    sum_vals: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[np.ndarray]]:
    """Compute strictly prior (< row_idx) count, first flag, prev_ts, and prior sums per group."""
    if isinstance(key_cols, tuple):
        k1, k2 = key_cols
        n = len(k1)
        if n == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=bool),
                np.empty(0, dtype=np.int64) if ts is not None else None,
                [np.empty(0, dtype=np.float64) for _ in sum_vals],
            )
        # np.lexsort preserves original row order for identical (k1, k2) pairs
        order = np.lexsort((k2, k1))
        k1_s, k2_s = k1[order], k2[order]
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        if n > 1:
            is_new[1:] = (k1_s[1:] != k1_s[:-1]) | (k2_s[1:] != k2_s[:-1])
    else:
        n = len(key_cols)
        if n == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=bool),
                np.empty(0, dtype=np.int64) if ts is not None else None,
                [np.empty(0, dtype=np.float64) for _ in sum_vals],
            )
        order = np.argsort(key_cols, kind="mergesort")
        k_s = key_cols[order]
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        if n > 1:
            is_new[1:] = k_s[1:] != k_s[:-1]

    grp_starts = np.flatnonzero(is_new)
    grp_id = np.cumsum(is_new, dtype=np.int64) - 1
    row_start = grp_starts[grp_id]
    idx = np.arange(n, dtype=np.int64)
    seen_s = (idx - row_start).astype(np.float64)

    seen = np.empty(n, dtype=np.float64)
    seen[order] = seen_s

    is_first = np.empty(n, dtype=bool)
    is_first[order] = is_new

    prev_ts: np.ndarray | None = None
    if ts is not None:
        ts_s = ts[order]
        prev_ts_s = np.where(is_new, np.int64(-1), ts_s[np.maximum(idx - 1, 0)])
        prev_ts = np.empty(n, dtype=np.int64)
        prev_ts[order] = prev_ts_s

    prior_sums: list[np.ndarray] = []
    if sum_vals:
        prev_idx = np.maximum(idx - 1, 0)
        for arr in sum_vals:
            v_s = arr[order]
            inc = _per_group_inclusive_cumsum(grp_id, is_new, grp_starts, v_s)
            excl_s = np.where(is_new, 0.0, inc[prev_idx])
            out = np.empty(n, dtype=np.float64)
            out[order] = excl_s
            prior_sums.append(out)

    return seen, is_first, prev_ts, prior_sums


def _fast_causal_rolling_windows(
    entity_ids: np.ndarray,
    ts: np.ndarray,
    amt: np.ndarray,
    windows: list[tuple[str, int, bool]],
) -> dict[str, np.ndarray] | None:
    """Vectorized O(N log N) exact [ts - W, ts) causal rolling counts & sums per entity."""
    n = len(ts)
    if n == 0:
        return {name: np.empty(0, dtype=np.float64) for name, _, _ in windows}

    max_w = max(w for _, w, _ in windows)
    ts_min = int(ts.min())
    ts_rel = (ts - ts_min).astype(np.int64, copy=False)
    span = int(ts_rel.max())
    stride = span + int(max_w) + 2

    order = np.argsort(entity_ids, kind="mergesort")
    e_s = entity_ids[order]
    t_s = ts_rel[order]
    a_s = amt[order]

    is_new_grp = np.empty(n, dtype=bool)
    is_new_grp[0] = True
    if n > 1:
        is_new_grp[1:] = e_s[1:] != e_s[:-1]
    grp_id = np.cumsum(is_new_grp, dtype=np.int64) - 1
    n_groups = int(grp_id[-1]) + 1

    if n_groups * stride >= (1 << 61) or stride <= 0:
        return None

    grp_starts = np.flatnonzero(is_new_grp)
    row_grp_start = grp_starts[grp_id]

    key = grp_id * np.int64(stride) + t_s
    hi = np.searchsorted(key, key, side="left")

    need_amt = any(is_sum for _, _, is_sum in windows)
    pref_grp = (
        _per_group_inclusive_cumsum(grp_id, is_new_grp, grp_starts, a_s)
        if need_amt
        else None
    )

    lo_cache: dict[int, np.ndarray] = {}
    out: dict[str, np.ndarray] = {}
    for name, w, is_sum in windows:
        lo = lo_cache.get(w)
        if lo is None:
            target = key - np.int64(w)
            lo = np.maximum(row_grp_start, np.searchsorted(key, target, side="left"))
            lo_cache[w] = lo
        if is_sum:
            assert pref_grp is not None
            hi_sum = np.where(hi > row_grp_start, pref_grp[np.maximum(hi - 1, 0)], 0.0)
            lo_sum = np.where(lo > row_grp_start, pref_grp[np.maximum(lo - 1, 0)], 0.0)
            vals_sorted = hi_sum - lo_sum
        else:
            vals_sorted = (hi - lo).astype(np.float64)
        res = np.empty(n, dtype=np.float64)
        res[order] = vals_sorted
        out[name] = res
    return out


def _fast_directed_inflow_lookup(src_np: np.ndarray, dst_np: np.ndarray) -> np.ndarray:
    """For each row i, return the largest row index j < i with dst[j] == src[i], else -1."""
    n = len(src_np)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    d_order = np.argsort(dst_np, kind="mergesort")
    d_sorted = dst_np[d_order]
    uniq_d, d_gid = np.unique(d_sorted, return_inverse=True)
    stride = np.int64(n + 2)
    d_key = d_gid.astype(np.int64) * stride + d_order.astype(np.int64)

    pos = np.searchsorted(uniq_d, src_np)
    in_bounds = pos < len(uniq_d)
    valid = np.zeros(n, dtype=bool)
    valid[in_bounds] = uniq_d[pos[in_bounds]] == src_np[in_bounds]

    prev_row = np.full(n, -1, dtype=np.int64)
    v_idx = np.flatnonzero(valid)
    if v_idx.size == 0:
        return prev_row
    q_key = pos[v_idx].astype(np.int64) * stride + v_idx.astype(np.int64)
    hit = np.searchsorted(d_key, q_key, side="left") - 1
    ok = (hit >= 0) & (d_gid[np.maximum(hit, 0)] == pos[v_idx])
    prev_row[v_idx[ok]] = d_order[hit[ok]]
    return prev_row


def _fast_reciprocity_flags(src_np: np.ndarray, dst_np: np.ndarray) -> np.ndarray:
    """Collision-free exact check: has directed edge (dst_i -> src_i) appeared at row j < i?"""
    n = len(src_np)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    # Sort all (src, dst) pairs stably so the first row of each unique pair is its earliest row_id.
    order = np.lexsort((dst_np, src_np))
    s_s = src_np[order]
    d_s = dst_np[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    if n > 1:
        is_new[1:] = (s_s[1:] != s_s[:-1]) | (d_s[1:] != d_s[:-1])
    first_idx = np.flatnonzero(is_new)
    us = s_s[first_idx]
    ud = d_s[first_idx]
    first_row = order[first_idx]

    # Hash unique pairs for O(N log N) lookup and verify exact (dst, src) match (zero collision risk).
    uhash = splitmix64_pair_hash(us, ud)
    h_order = np.argsort(uhash, kind="mergesort")
    uh_s = uhash[h_order]
    us_h = us[h_order]
    ud_h = ud[h_order]
    fr_h = first_row[h_order]

    qhash = splitmix64_pair_hash(dst_np, src_np)
    pos = np.searchsorted(uh_s, qhash, side="left")
    m = len(uh_s)
    safe_pos = np.minimum(pos, m - 1)
    # Single-probe exact check (SplitMix64 has negligible collisions; linear probe handles any tie).
    matched = (pos < m) & (uh_s[safe_pos] == qhash) & (us_h[safe_pos] == dst_np) & (ud_h[safe_pos] == src_np)
    recip = matched & (fr_h[safe_pos] < np.arange(n, dtype=np.int64))

    # Handle rare hash collisions cleanly if any exist
    if np.any((pos < m) & (uh_s[safe_pos] == qhash) & ~matched):
        coll = np.flatnonzero((pos < m) & (uh_s[safe_pos] == qhash) & ~matched)
        for i in coll:
            p = int(pos[i])
            while p < m and uh_s[p] == qhash[i]:
                if us_h[p] == dst_np[i] and ud_h[p] == src_np[i]:
                    recip[i] = fr_h[p] < i
                    break
                p += 1

    return recip.astype(np.float64)


def build_causal_graph_features(
    df: pl.DataFrame | pd.DataFrame | Mapping[str, Any],
    *,
    short_window: int = 3600,
    med_window: int = 86400,
    long_window: int = 604800,
    directed: bool = False,
    ts_col: str = "ts",
    src_col: str = "src_id",
    dst_col: str = "dst_id",
    amt_col: str = "amt",
    aux_col: str | None = "aux_id",
    as_dataframe: bool = True,
) -> pl.DataFrame | tuple[np.ndarray, list[str]]:
    """Build strictly causal (< t only, label-free) graph & velocity features."""
    if short_window <= 0 or med_window <= 0 or long_window <= 0:
        raise ValueError("Rolling window durations must be strictly positive integers.")

    work, has_aux = _to_canonical_polars(
        df,
        ts_col=ts_col,
        src_col=src_col,
        dst_col=dst_col,
        amt_col=amt_col,
        aux_col=aux_col,
    )
    feature_names = get_feature_names(has_aux=has_aux, directed=directed)

    if work.height == 0:
        empty_df = pl.DataFrame(schema={name: pl.Float64 for name in feature_names})
        if as_dataframe:
            return empty_df
        return np.empty((0, len(feature_names)), dtype=np.float64), feature_names

    scale_1_2 = float(med_window) / float(short_window)
    ts_np = work[ts_col].to_numpy().astype(np.int64, copy=False)
    src_np = work[src_col].to_numpy().astype(np.int64, copy=False)
    dst_np = work[dst_col].to_numpy().astype(np.int64, copy=False)
    raw_amt = work[amt_col].to_numpy().astype(np.float64, copy=False)
    amt_np = np.where(np.isfinite(raw_amt) & (raw_amt > 0.0), raw_amt, 0.0)
    log_amt_np = np.log1p(amt_np)

    # Pure-NumPy O(N log N) strictly causal lifetime stats (src, dst, typed pair)
    src_seen, src_is_new, src_prev_ts, (src_prior_amt, src_prior_log_amt) = _group_causal_stats(
        src_np, ts_np, [amt_np, log_amt_np]
    )
    dst_seen, dst_is_new, dst_prev_ts, (dst_prior_amt, dst_prior_log_amt) = _group_causal_stats(
        dst_np, ts_np, [amt_np, log_amt_np]
    )
    edge_seen, edge_is_new, edge_prev_ts, _ = _group_causal_stats(
        (src_np, dst_np), ts_np, []
    )
    first_pair_f = edge_is_new.astype(np.float64)
    _, _, _, (src_distinct_dst,) = _group_causal_stats(src_np, None, [first_pair_f])
    _, _, _, (dst_distinct_src,) = _group_causal_stats(dst_np, None, [first_pair_f])

    # Derived lifetime features
    src_mean_log_amt = np.where(src_seen > 0.0, src_prior_log_amt / np.maximum(src_seen, 1.0), 0.0)
    src_mean_amt = np.where(src_seen > 0.0, src_prior_amt / np.maximum(src_seen, 1.0), 0.0)
    src_amt_ratio = np.where(src_seen > 0.0, amt_np / (src_mean_amt + 1.0), 1.0)
    src_log_gap = np.where(src_seen > 0.0, np.log1p(np.maximum(ts_np - src_prev_ts, 0)), 0.0)

    dst_mean_log_amt = np.where(dst_seen > 0.0, dst_prior_log_amt / np.maximum(dst_seen, 1.0), 0.0)
    dst_mean_amt = np.where(dst_seen > 0.0, dst_prior_amt / np.maximum(dst_seen, 1.0), 0.0)
    dst_amt_ratio = np.where(dst_seen > 0.0, amt_np / (dst_mean_amt + 1.0), 1.0)
    dst_log_gap = np.where(dst_seen > 0.0, np.log1p(np.maximum(ts_np - dst_prev_ts, 0)), 0.0)

    edge_log_gap = np.where(edge_seen > 0.0, np.log1p(np.maximum(ts_np - edge_prev_ts, 0)), 0.0)

    # Multi-scale rolling strictly < ts windows
    src_roll = _fast_causal_rolling_windows(
        src_np,
        ts_np,
        amt_np,
        [
            ("src_cnt_w1", short_window, False),
            ("src_amt_w1", short_window, True),
            ("src_cnt_w2", med_window, False),
            ("src_amt_w2", med_window, True),
            ("src_cnt_w3", long_window, False),
        ],
    )
    dst_roll = _fast_causal_rolling_windows(
        dst_np,
        ts_np,
        amt_np,
        [
            ("dst_cnt_w1", short_window, False),
            ("dst_cnt_w2", med_window, False),
        ],
    )
    if src_roll is None or dst_roll is None:
        # Rare int64 overflow fallback to Polars rolling expressions
        fb = work.with_columns(pl.Series("_safe_amt", amt_np)).with_columns([
            pl.len().rolling(index_column=ts_col, period=f"{short_window}i", closed="left").over(src_col).fill_null(0).cast(pl.Float64).alias("src_cnt_w1"),
            pl.col("_safe_amt").rolling_sum_by(ts_col, window_size=f"{short_window}i", closed="left").over(src_col).fill_null(0.0).alias("src_amt_w1"),
            pl.len().rolling(index_column=ts_col, period=f"{med_window}i", closed="left").over(src_col).fill_null(0).cast(pl.Float64).alias("src_cnt_w2"),
            pl.col("_safe_amt").rolling_sum_by(ts_col, window_size=f"{med_window}i", closed="left").over(src_col).fill_null(0.0).alias("src_amt_w2"),
            pl.len().rolling(index_column=ts_col, period=f"{long_window}i", closed="left").over(src_col).fill_null(0).cast(pl.Float64).alias("src_cnt_w3"),
            pl.len().rolling(index_column=ts_col, period=f"{short_window}i", closed="left").over(dst_col).fill_null(0).cast(pl.Float64).alias("dst_cnt_w1"),
            pl.len().rolling(index_column=ts_col, period=f"{med_window}i", closed="left").over(dst_col).fill_null(0).cast(pl.Float64).alias("dst_cnt_w2"),
        ])
        src_roll = {k: fb[k].to_numpy() for k in ("src_cnt_w1", "src_amt_w1", "src_cnt_w2", "src_amt_w2", "src_cnt_w3")}
        dst_roll = {k: fb[k].to_numpy() for k in ("dst_cnt_w1", "dst_cnt_w2")}

    src_burst_1_24 = src_roll["src_cnt_w1"] / (src_roll["src_cnt_w2"] / scale_1_2 + 1.0)
    src_amt_burst_1_24 = src_roll["src_amt_w1"] / (src_roll["src_amt_w2"] / scale_1_2 + 1.0)

    # Causal 2-hop structural neighborhood signals (running mean of counterparty prior degree)
    _, _, _, (dst_prev_src_deg_sum,) = _group_causal_stats(dst_np, None, [src_distinct_dst])
    _, _, _, (src_prev_dst_deg_sum,) = _group_causal_stats(src_np, None, [dst_distinct_src])
    dst_prev_src_mean_deg = np.where(dst_seen > 0.0, dst_prev_src_deg_sum / np.maximum(dst_seen, 1.0), 0.0)
    src_prev_dst_mean_deg = np.where(src_seen > 0.0, src_prev_dst_deg_sum / np.maximum(src_seen, 1.0), 0.0)

    cols_map: dict[str, np.ndarray] = {
        "src_log_seen": np.log1p(src_seen),
        "src_is_new": src_is_new.astype(np.float64),
        "src_mean_log_amt": src_mean_log_amt,
        "src_amt_ratio": src_amt_ratio,
        "src_log_gap": src_log_gap,
        "src_distinct_dst": src_distinct_dst,
        "dst_log_seen": np.log1p(dst_seen),
        "dst_is_new": dst_is_new.astype(np.float64),
        "dst_mean_log_amt": dst_mean_log_amt,
        "dst_amt_ratio": dst_amt_ratio,
        "dst_log_gap": dst_log_gap,
        "dst_distinct_src": dst_distinct_src,
        "edge_log_seen": np.log1p(edge_seen),
        "edge_is_new": edge_is_new.astype(np.float64),
        "edge_log_gap": edge_log_gap,
        "src_cnt_w1": src_roll["src_cnt_w1"],
        "src_amt_w1": src_roll["src_amt_w1"],
        "src_cnt_w2": src_roll["src_cnt_w2"],
        "src_amt_w2": src_roll["src_amt_w2"],
        "src_cnt_w3": src_roll["src_cnt_w3"],
        "dst_cnt_w1": dst_roll["dst_cnt_w1"],
        "dst_cnt_w2": dst_roll["dst_cnt_w2"],
        "src_burst_1_24": src_burst_1_24,
        "src_amt_burst_1_24": src_amt_burst_1_24,
        "dst_prev_src_mean_deg": dst_prev_src_mean_deg,
        "src_prev_dst_mean_deg": src_prev_dst_mean_deg,
    }

    if has_aux and aux_col is not None:
        aux_np = work[aux_col].to_numpy().astype(np.int64, copy=False)
        src_aux_seen, src_aux_is_new, _, _ = _group_causal_stats((src_np, aux_np), None, [])
        aux_seen, _, _, (aux_distinct_src,) = _group_causal_stats(
            aux_np, None, [src_aux_is_new.astype(np.float64)]
        )
        cols_map["aux_log_seen"] = np.log1p(aux_seen)
        cols_map["aux_distinct_src"] = aux_distinct_src
        cols_map["src_aux_log_seen"] = np.log1p(src_aux_seen)

    if directed:
        prev_in_row = _fast_directed_inflow_lookup(src_np, dst_np)
        post_in_seen = dst_seen + 1.0
        post_in_amt = dst_prior_amt + amt_np
        post_in_distinct = dst_distinct_src + first_pair_f
        has_in = prev_in_row >= 0
        safe_idx = np.where(has_in, prev_in_row, 0)
        src_in_seen = np.where(has_in, post_in_seen[safe_idx], 0.0)
        src_in_amt = np.where(has_in, post_in_amt[safe_idx], 0.0)
        src_in_distinct = np.where(has_in, post_in_distinct[safe_idx], 0.0)

        cols_map["src_in_seen"] = src_in_seen
        cols_map["src_in_amt"] = src_in_amt
        cols_map["src_net_flow"] = np.log1p(src_in_amt) - np.log1p(src_prior_amt)
        cols_map["src_fan_ratio"] = (src_distinct_dst + 1.0) / (src_in_distinct + 1.0)
        cols_map["is_reciprocal_edge"] = _fast_reciprocity_flags(src_np, dst_np)

    out_df = pl.DataFrame({name: cols_map[name].astype(np.float64, copy=False) for name in feature_names})
    if as_dataframe:
        return out_df
    return out_df.to_numpy(), feature_names
