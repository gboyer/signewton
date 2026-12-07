# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Unit sanity tests for grid_resample ladders, operators, and algorithms."""

from __future__ import annotations

import numpy as np

from grid_resample.algorithms import (
    biased_prune,
    full_tree,
    full_tree_local,
    sparse_tree,
    uniform_grid,
)
from grid_resample.ladders import (
    HOUR,
    LADDER_1_2,
    LADDER_1_2_5,
    LADDER_1_5,
    LADDER_10,
    LADDER_10_STRICT,
    LADDER_POW2,
    SEC,
    grid_levels,
    is_strictly_nested,
)
from grid_resample.operators import (
    apply_operator,
    eval_piecewise_linear,
)


def test_ladders() -> None:
    assert is_strictly_nested(LADDER_1_5)
    assert is_strictly_nested(LADDER_1_2)
    assert is_strictly_nested(LADDER_10)
    assert is_strictly_nested(LADDER_10_STRICT)
    assert is_strictly_nested(LADDER_POW2)
    assert not is_strictly_nested(LADDER_1_2_5)
    print("[PASS] ladder divisibility checks")


def test_linear_ramp_exactness() -> None:
    t0 = 1_790_035_200 * SEC
    t_ns = t0 + np.arange(3601, dtype=np.int64) * SEC
    x = 2115.0 + 0.01 * np.arange(3601, dtype=np.float64)

    # Uniform grid: all 4 operators must reproduce the ramp with near-zero error
    g_unif = t0 + np.arange(0, 3601, 60, dtype=np.int64) * SEC
    for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
        y = apply_operator(op, t_ns, x, g_unif)
        rmse, max_e = eval_piecewise_linear(t_ns, x, g_unif, y)
        assert rmse < 1e-9, f"uniform {op} rmse={rmse}"
        assert max_e < 1e-8, f"uniform {op} max_e={max_e}"

    # Non-uniform grid: interp, l2_refit, huber_refit must be exact (<1e-9)
    g_nonunif = np.array([t_ns[0], t_ns[100], t_ns[1500], t_ns[2200], t_ns[-1]], dtype=np.int64)
    for op in ("interp", "l2_refit", "huber_refit"):
        y = apply_operator(op, t_ns, x, g_nonunif)
        rmse, max_e = eval_piecewise_linear(t_ns, x, g_nonunif, y)
        assert rmse < 1e-9, f"nonunif {op} rmse={rmse}"
        assert max_e < 1e-8, f"nonunif {op} max_e={max_e}"
    print("[PASS] linear ramp exactness (including large offset 2115.0)")


def test_epoch_alignment_and_algorithms() -> None:
    t0 = 1_790_035_200 * SEC + 370 * 1_000_000  # non-aligned start (+370ms)
    n = 7200
    t_ns = t0 + np.arange(n, dtype=np.int64) * SEC
    s = np.arange(n, dtype=np.float64)
    x = 50.0 + 10.0 * np.sin(2.0 * np.pi * s / 1800.0)
    x[3000:3015] += 80.0 * np.exp(-np.arange(15) / 3.0)  # transient burst

    for fn in (
        lambda: full_tree(t_ns, x, ladder=LADDER_1_5, operator="interp"),
        lambda: full_tree(t_ns, x, ladder=LADDER_1_5, operator="l2_refit"),
        lambda: sparse_tree(t_ns, x, ladder=LADDER_1_5, operator="interp"),
        lambda: biased_prune(t_ns, x, ladder=LADDER_1_5, operator="interp", level_bias=2.0),
        lambda: uniform_grid(t_ns, x, ladder=LADDER_1_5, operator="interp"),
    ):
        res = fn()
        assert res.times[0] == t_ns[0] and res.times[-1] == t_ns[-1]
        assert np.all(np.diff(res.times) > 0)
        assert np.all(np.isfinite(res.values))
        assert np.isfinite(res.rmse) and np.isfinite(res.max_error)
        # All interior timestamps must divide by at least the finest active step (1s)
        lvls = grid_levels(res.times[1:-1], LADDER_1_5)
        assert np.all(lvls >= 0), f"unaligned interior tick in {res.method}"

    # Non-nested ladder test
    res_nn = full_tree(t_ns, x, ladder=LADDER_1_2_5, ladder_name="1_2_5", operator="interp")
    assert np.all(np.diff(res_nn.times) > 0) and np.all(np.isfinite(res_nn.values))
    print("[PASS] epoch alignment and algorithm smoke checks")


def test_nan_gaps_and_irregular_conditioning() -> None:
    t0 = 1_790_035_200 * SEC
    n = 3600
    t_ns = t0 + np.arange(n, dtype=np.int64) * SEC
    s = np.arange(n, dtype=np.float64)
    x = 100.0 + 5.0 * np.sin(2.0 * np.pi * s / 600.0)
    x[1200:1500] = np.nan  # 5-minute gap

    for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
        res = full_tree(t_ns, x, ladder=LADDER_1_5, operator=op)
        in_gap = (res.times > t_ns[1200]) & (res.times < t_ns[1499])
        if np.any(in_gap):
            assert np.all(np.isnan(res.values[in_gap])), f"{op} hallucinated inside NaN gap"
        outside = (res.times <= t_ns[1199]) | (res.times >= t_ns[1500])
        assert np.all(np.isfinite(res.values[outside])), f"{op} leaked NaN outside gap"

    # Sparse / jittered timestamps where some grid cells have zero samples
    rng = np.random.default_rng(42)
    t_irr = t0 + np.cumsum(rng.integers(50, 2500, size=1000)) * 1_000_000  # 50ms to 2.5s
    x_irr = 20.0 + np.sin((t_irr - t0) * 1e-9 / 100.0)
    g_coarse = t0 + np.arange(0, int((t_irr[-1] - t0) // SEC), 5, dtype=np.int64) * SEC
    g_coarse = g_coarse[(g_coarse > t_irr[0]) & (g_coarse < t_irr[-1])]
    g_coarse = np.unique(np.concatenate([[t_irr[0]], g_coarse, [t_irr[-1]]]))
    for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
        y = apply_operator(op, t_irr, x_irr, g_coarse)
        assert np.all(np.isfinite(y)), f"irregular {op} produced non-finite"
        assert np.max(np.abs(y - 20.0)) < 5.0, f"irregular {op} blew up: {np.max(np.abs(y - 20.0))}"
    print("[PASS] NaN gap preservation and irregular-grid conditioning")


def test_partition_independence() -> None:
    t0 = 1_790_035_200 * SEC  # UTC 00:00:00
    n = 86_400
    t_ns = t0 + np.arange(n, dtype=np.int64) * SEC
    s = np.arange(n, dtype=np.float64)
    x = 20.0 * np.sin(2.0 * np.pi * s / 7200.0)
    x[10_000:10_300] += 50.0 * np.sin(2.0 * np.pi * np.arange(300) / 30.0)

    tol = 0.5
    whole = full_tree_local(t_ns, x, tol, ladder=LADDER_1_5, max_step_ns=HOUR)

    # Run independently on each 1h block [k*3600, (k+1)*3600] (including right boundary sample)
    pieces = []
    for h in range(24):
        lo = h * 3600
        hi = min((h + 1) * 3600 + 1, n)
        sub = full_tree_local(
            t_ns[lo:hi], x[lo:hi], tol, ladder=LADDER_1_5, min_step_ns=SEC, max_step_ns=HOUR
        )
        pieces.append(sub.times)
    stitched = np.unique(np.concatenate(pieces))
    assert np.array_equal(whole.times, stitched), (
        f"partition mismatch: whole={len(whole.times)} stitched={len(stitched)}"
    )
    print(f"[PASS] partition independence (exact match: {len(whole.times)} timestamps)")


if __name__ == "__main__":
    test_ladders()
    test_linear_ramp_exactness()
    test_epoch_alignment_and_algorithms()
    test_nan_gaps_and_irregular_conditioning()
    test_partition_independence()
    print("ALL SMOKE TESTS PASSED")
