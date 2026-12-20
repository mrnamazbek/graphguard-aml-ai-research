"""Comprehensive unit tests for causal graph feature engineering & verification."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest

from graphguard.features.causal_engine import (
    build_causal_graph_features,
    get_feature_names,
    splitmix64_pair_hash,
)
from graphguard.verification.causality import verify_strict_causality


def _make_synthetic_events(
    n: int = 1200,
    *,
    seed: int = 7,
    include_aux: bool = True,
    with_ties: bool = True,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    increments = rng.integers(0 if with_ties else 1, 1800, size=n, dtype=np.int64)
    ts = np.cumsum(increments)
    src_id = rng.integers(1, 45, size=n, dtype=np.int64)
    dst_id = rng.integers(1, 45, size=n, dtype=np.int64)
    amt = np.round(rng.lognormal(mean=3.5, sigma=1.1, size=n), 2)
    data: dict[str, np.ndarray] = {
        "ts": ts,
        "src_id": src_id,
        "dst_id": dst_id,
        "amt": amt,
    }
    if include_aux:
        data["aux_id"] = rng.integers(100, 125, size=n, dtype=np.int64)
    return pl.DataFrame(data)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("include_aux", [False, True])
def test_strict_causality_future_perturbation_invariance(directed: bool, include_aux: bool) -> None:
    df = _make_synthetic_events(n=1500, seed=11, include_aux=include_aux, with_ties=True)
    report = verify_strict_causality(
        lambda d: build_causal_graph_features(
            d,
            short_window=3600,
            med_window=86400,
            long_window=604800,
            directed=directed,
        ),
        df,
        cut_idx=750,
    )
    assert report["passed"] is True
    assert report["n_features"] == len(get_feature_names(has_aux=include_aux, directed=directed))


def test_causality_accepts_pandas_and_dict_equivalently() -> None:
    df_pl = _make_synthetic_events(n=400, seed=21, include_aux=True, with_ties=True)
    df_pd = df_pl.to_pandas()
    data_dict = {col: df_pl[col].to_numpy() for col in df_pl.columns}

    out_pl = build_causal_graph_features(df_pl, directed=True).to_numpy()
    out_pd = build_causal_graph_features(df_pd, directed=True).to_numpy()
    out_dict, cols = build_causal_graph_features(data_dict, directed=True, as_dataframe=False)

    assert np.array_equal(out_pl, out_pd)
    assert np.array_equal(out_pl, out_dict)
    assert len(cols) == out_pl.shape[1]

    # Verify causality helper directly on Pandas & dict inputs too
    verify_strict_causality(lambda d: build_causal_graph_features(d, directed=True), df_pd, cut_idx=200)
    verify_strict_causality(lambda d: build_causal_graph_features(d, directed=True), data_dict, cut_idx=200)


def test_exact_hand_computed_features_directed_and_2hop() -> None:
    # Hand-crafted 5-event directed timeline (windows: 10, 240, 1000)
    # Row 0: t=100, 1 -> 2, amt=10, aux=9
    # Row 1: t=105, 1 -> 3, amt=20, aux=9
    # Row 2: t=108, 2 -> 1, amt=30, aux=8   (reciprocal of 1->2!)
    # Row 3: t=112, 1 -> 2, amt=40, aux=7   (outside w1=10 for row 0 at t=100? 112-10=102, so row 0 excluded, row 1 at 105 included!)
    # Row 4: t=120, 4 -> 2, amt=50, aux=9   (2-hop: dst=2 previously saw src=1 at row 0 (deg=0) and row 3 (deg=2))
    df = pl.DataFrame(
        {
            "ts": [100, 105, 108, 112, 120],
            "src_id": [1, 1, 2, 1, 4],
            "dst_id": [2, 3, 1, 2, 2],
            "amt": [10.0, 20.0, 30.0, 40.0, 50.0],
            "aux_id": [9, 9, 8, 7, 9],
        }
    )
    feats = build_causal_graph_features(
        df,
        short_window=10,
        med_window=240,
        long_window=1000,
        directed=True,
    )

    # Row 0: pure cold-start
    assert feats[0, "src_log_seen"] == 0.0
    assert feats[0, "src_is_new"] == 1.0
    assert feats[0, "edge_is_new"] == 1.0
    assert feats[0, "is_reciprocal_edge"] == 0.0

    # Row 2: 2 -> 1 is reciprocal because 1 -> 2 happened at row 0; src=2 has 1 incoming (amt=10 from row 0)
    assert feats[2, "is_reciprocal_edge"] == 1.0
    assert feats[2, "src_in_seen"] == 1.0
    assert feats[2, "src_in_amt"] == 10.0
    assert feats[2, "src_net_flow"] == pytest.approx(math.log1p(10.0) - math.log1p(0.0))
    assert feats[2, "src_fan_ratio"] == pytest.approx((0.0 + 1.0) / (1.0 + 1.0))

    # Row 3: t=112, src=1 -> dst=2. Window w1=10 covers [102, 112) => row 1 (ts=105, amt=20) only!
    assert feats[3, "src_cnt_w1"] == 1.0
    assert feats[3, "src_amt_w1"] == 20.0
    assert feats[3, "src_cnt_w2"] == 2.0
    assert feats[3, "src_amt_w2"] == 30.0
    assert feats[3, "edge_log_seen"] == pytest.approx(math.log1p(1.0))
    assert feats[3, "edge_is_new"] == 0.0
    assert feats[3, "edge_log_gap"] == pytest.approx(math.log1p(12.0))
    assert feats[3, "src_distinct_dst"] == 2.0  # saw dst=2 and dst=3 before row 3
    # Row 3 also has incoming 2->1 from row 2 (amt=30)
    assert feats[3, "src_in_seen"] == 1.0
    assert feats[3, "src_in_amt"] == 30.0
    assert feats[3, "is_reciprocal_edge"] == 1.0

    # Row 4: dst=2 previously transacted with src=1 at row 0 (src_distinct_dst=0) and row 3 (src_distinct_dst=2)
    assert feats[4, "dst_prev_src_mean_deg"] == pytest.approx((0.0 + 2.0) / 2.0)
    # aux=9 appeared at row 0 (src=1) and row 1 (src=1) => aux_seen=2, aux_distinct_src=1, src=4 with aux=9 is new
    assert feats[4, "aux_log_seen"] == pytest.approx(math.log1p(2.0))
    assert feats[4, "aux_distinct_src"] == 1.0
    assert feats[4, "src_aux_log_seen"] == 0.0


def test_collision_free_large_entity_ids() -> None:
    # Under naive `src * 100000 + dst`, (10_000_001, 5) == 1_000_000_100_005 and (10_000_000, 100_005) collide!
    # Also (1, 10_000_005) vs (101, 5) under base-100000!
    df = pl.DataFrame(
        {
            "ts": [10, 20, 30, 40],
            "src_id": [10_000_001, 10_000_000, 1, 10_000_001],
            "dst_id": [5, 100_005, 10_000_005, 5],
            "amt": [10.0, 20.0, 30.0, 40.0],
        }
    )
    feats = build_causal_graph_features(df, directed=False)
    # Row 1 and Row 2 MUST be treated as brand-new edges despite naive composite key collisions
    assert feats[1, "edge_is_new"] == 1.0
    assert feats[1, "edge_log_seen"] == 0.0
    assert feats[2, "edge_is_new"] == 1.0
    assert feats[2, "edge_log_seen"] == 0.0
    # Row 3 repeats exact (10_000_001, 5) from Row 0
    assert feats[3, "edge_is_new"] == 0.0
    assert feats[3, "edge_log_seen"] == pytest.approx(math.log1p(1.0))

    # SplitMix64 pair hash must also distinguish all these pairs + reversed directions
    a = np.array([10_000_001, 10_000_000, 1, 5, 10_000_005], dtype=np.int64)
    b = np.array([5, 100_005, 10_000_005, 10_000_001, 1], dtype=np.int64)
    hashes = splitmix64_pair_hash(a, b)
    assert len(set(hashes.tolist())) == len(a)


def test_validation_and_empty_dataframe() -> None:
    empty_df = pl.DataFrame(
        schema={"ts": pl.Int64, "src_id": pl.Int64, "dst_id": pl.Int64, "amt": pl.Float64}
    )
    out = build_causal_graph_features(empty_df, directed=True)
    assert out.height == 0
    assert out.columns == get_feature_names(has_aux=False, directed=True)

    non_monotonic = pl.DataFrame(
        {"ts": [10, 5, 20], "src_id": [1, 1, 1], "dst_id": [2, 2, 2], "amt": [1.0, 2.0, 3.0]}
    )
    with pytest.raises(ValueError, match="monotonically"):
        build_causal_graph_features(non_monotonic)
