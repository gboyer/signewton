# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tests for joint signewton.prune + signewton.codec pipelining."""

import dataclasses
import datetime
import warnings
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pytest

import signewton.codec
import signewton.prune

NS = 1_000_000_000
T0 = 1_790_035_200 * NS


def _interp_max_error(
    orig_t: np.ndarray, orig_x: np.ndarray, kept_t: np.ndarray, kept_x: np.ndarray
) -> float:
    """Maximum absolute deviation of original samples from linear interpolation of kept points."""
    ot = orig_t.view(np.int64) if orig_t.dtype.kind == "M" else orig_t
    kt = kept_t.view(np.int64) if kept_t.dtype.kind == "M" else kept_t
    interp = np.interp(ot.astype(np.float64), kt.astype(np.float64), kept_x)
    return float(np.max(np.abs(orig_x - interp)))


def _interp_max_error_gapped(
    orig_t: np.ndarray, orig_x: np.ndarray, kept_t: np.ndarray, kept_x: np.ndarray
) -> float:
    """Independent per-finite-run np.interp max deviation across gapped signals."""
    ot = (orig_t.view(np.int64) if orig_t.dtype.kind == "M" else orig_t).astype(
        np.float64
    )
    kt = (kept_t.view(np.int64) if kept_t.dtype.kind == "M" else kept_t).astype(
        np.float64
    )
    worst = 0.0
    fin_k = np.isfinite(kept_x)
    i = 0
    nk = len(kept_x)
    while i < nk:
        if not fin_k[i]:
            i += 1
            continue
        j = i
        while j < nk and fin_k[j]:
            j += 1
        t_seg = kt[i:j]
        v_seg = kept_x[i:j]
        mask = np.isfinite(orig_x) & (ot >= t_seg[0]) & (ot <= t_seg[-1])
        if np.any(mask):
            pred = np.interp(ot[mask], t_seg, v_seg)
            worst = max(worst, float(np.max(np.abs(orig_x[mask] - pred))))
        i = j
    return worst


def _max_block_floor(
    vals: np.ndarray, block_sizes: np.ndarray, max_bits: int = 16
) -> float:
    div = 65535.0 if max_bits >= 16 else (2.0**max_bits - 0.5)
    worst = 0.0
    off = 0
    for sz in block_sizes.tolist():
        blk = vals[off : off + sz]
        off += sz
        fin = blk[np.isfinite(blk)]
        if len(fin):
            worst = max(worst, float(np.ptp(fin)) / div)
    return worst


def test_pruned_codec_tolerance_and_to_series_input():
    rng = np.random.default_rng(7)
    n = 400
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    x = 10.0 * np.sin(np.arange(n) / 25.0) + rng.normal(0.0, 0.1, n)

    p = signewton.prune.prune(t, x)
    assert p.rmse > 0.0
    tol = p.codec_tolerance()
    assert tol == pytest.approx(signewton.prune.DEFAULT_CODEC_TOLERANCE_RATIO * p.rmse)
    assert p.codec_tolerance(0.0) == 0.0

    si = p.to_series_input()
    assert isinstance(si, signewton.codec.SeriesInput)
    assert si.absolute_tolerance == tol
    assert si.noise_floor_sigma == 0.0
    np.testing.assert_array_equal(si.values, p.values)
    np.testing.assert_array_equal(si.times, p.times)

    # Custom block_sizes and max_error passed through
    si2 = p.to_series_input(0.5, block_sizes=[len(p)], max_error=p.max_error + 0.01)
    assert si2.block_sizes == [len(p)]
    assert si2.absolute_tolerance <= 0.01 + 1e-15

    # rmse == 0 -> 0.0
    p_const = signewton.prune.prune(t[:20], np.full(20, 5.0))
    assert p_const.rmse == 0.0
    assert p_const.codec_tolerance() == 0.0

    # include_regular_intervals -> 0.0
    p_iv = signewton.prune.prune(
        t, x, include_regular_intervals=np.timedelta64(60, "s")
    )
    assert p_iv.codec_tolerance() == 0.0

    # max_error slack capping (stored from prune() and overridden via kwarg, including 0.0)
    p_me = signewton.prune.prune(t, x, max_error=0.25)
    assert p_me.codec_tolerance(10.0) <= max(0.0, 0.25 - p_me.max_error) + 1e-15
    assert p.codec_tolerance(10.0, max_error=p.max_error) == 0.0
    assert p.codec_tolerance(10.0, max_error=0.0) == 0.0


@pytest.mark.parametrize("bad_bool", [True, np.bool_(False)])
def test_codec_tolerance_rejects_bool(bad_bool: Any):
    t = (T0 + np.arange(30) * NS).view("datetime64[ns]")
    p = signewton.prune.prune(t, np.sin(np.arange(30) / 5.0))
    with pytest.raises(TypeError):
        p.codec_tolerance(bad_bool)
    with pytest.raises(TypeError):
        p.codec_tolerance(max_error=bad_bool)


@pytest.mark.parametrize("bad_val", [-0.1, np.nan, np.inf])
def test_codec_tolerance_rejects_invalid_float(bad_val: float):
    t = (T0 + np.arange(30) * NS).view("datetime64[ns]")
    p = signewton.prune.prune(t, np.sin(np.arange(30) / 5.0))
    with pytest.raises(ValueError):
        p.codec_tolerance(bad_val)
    with pytest.raises(ValueError):
        p.codec_tolerance(max_error=bad_val)


def test_encode_group_options_time_units_and_bounds():
    rng = np.random.default_rng(11)
    n = 600
    t_ns = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    x = 50.0 + 8.0 * np.sin(np.arange(n) / 30.0) + rng.normal(0.0, 0.05, n)

    # Fixed block_len + tag
    enc_fixed = signewton.prune.encode_group(t_ns, x, block_len=64, tag="TI-101")
    assert isinstance(enc_fixed, signewton.prune.EncodedPrunedGroup)
    assert isinstance(enc_fixed.diagnostics, signewton.prune.PruneDiagnostics)
    assert isinstance(enc_fixed.group, signewton.codec.EncodedGroup)
    assert enc_fixed.group.tags == ("TI-101",)
    assert enc_fixed.group.series_block_counts is not None
    assert enc_fixed.diagnostics.max_error_met is True
    assert enc_fixed.diagnostics.max_error_exceeded is None
    dec_fixed = signewton.codec.decode_group(enc_fixed.group.payload)
    assert dec_fixed.tags == ("TI-101",)
    assert dec_fixed.times is not None and dec_fixed.times.dtype == t_ns.dtype
    assert len(dec_fixed.values) < n
    assert enc_fixed.diagnostics.kept_count == len(dec_fixed.values)
    p_ref = signewton.prune.prune(t_ns, x)
    floor = _max_block_floor(dec_fixed.values, dec_fixed.block_sizes, 16)
    assert _interp_max_error(t_ns, x, dec_fixed.times, dec_fixed.values) <= (
        p_ref.max_error + max(p_ref.codec_tolerance(), floor) + 1e-12
    )

    # Default TimeBlockSizing
    enc_auto = signewton.prune.encode_group(t_ns, x)
    assert enc_auto.group.tags is None
    dec_auto = signewton.codec.decode_group(enc_auto.group.payload)
    assert dec_auto.times is not None and dec_auto.times.dtype == t_ns.dtype
    assert np.sum(dec_auto.block_sizes) == len(dec_auto.values)

    # Custom TimeBlockSizing and integer ticks with time_unit
    t_ticks = np.arange(n, dtype=np.int64) * 10
    sizing = signewton.codec.TimeBlockSizing(
        preferred_size=25, preferred_durations=(np.timedelta64(600, "s"),)
    )
    enc_ticks = signewton.prune.encode_group(
        t_ticks, x, block_sizing=sizing, time_unit="s"
    )
    dec_ticks = signewton.codec.decode_group(enc_ticks.group.payload)
    assert dec_ticks.times is not None
    assert dec_ticks.times.dtype == np.dtype("datetime64[s]")
    expected_sizes = signewton.codec.time_block_sizes(dec_ticks.times, sizing)
    assert len(dec_ticks.block_sizes) > 1
    np.testing.assert_array_equal(dec_ticks.block_sizes, expected_sizes)

    # Mutual exclusion of block_len and non-default block_sizing
    with pytest.raises(ValueError, match="not both"):
        signewton.prune.encode_group(t_ns, x, block_len=50, block_sizing=sizing)


def test_direct_90_10_split_equivalence():
    """encode_group(..., max_error=E) matches manual 90/10 prune + noise_floor=0 encode."""
    rng = np.random.default_rng(88)
    n = 500
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    x = 25.0 + 10.0 * np.sin(np.arange(n) / 25.0) + rng.normal(0.0, 0.2, n)
    bound = 1.2
    params = signewton.codec.Params(noise_floor_sigma=0.8)

    enc_pipe = signewton.prune.encode_group(
        t, x, block_len=64, params=params, max_error=bound
    )

    p_90 = signewton.prune.prune(t, x, max_error=0.90 * bound)
    tol = min(0.35 * p_90.rmse, max(0.0, bound - p_90.max_error))
    enc_manual = signewton.codec.encode_group(
        p_90.values,
        dataclasses.replace(params, noise_floor_sigma=0.0),
        block_len=64,
        times=p_90.times,
        absolute_tolerance=tol,
    )
    assert enc_pipe.group.payload == enc_manual.payload


def test_end_to_end_max_error_when_slack_above_codec_floor():
    """When leftover slack exceeds block_range / 65535, end-to-end max_error holds with 0 violations."""
    rng = np.random.default_rng(2026)
    n = 1200
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    noisy = 100.0 + 20.0 * np.sin(np.arange(n) / 50.0) + rng.normal(0.0, 1.0, n)

    with pytest.warns(UserWarning, match="below the noise"):
        enc_tight = signewton.prune.encode_group(
            t,
            noisy,
            block_len=256,
            params=signewton.codec.Params(noise_floor_sigma=1.0),
            max_error=0.4,
        )
    assert enc_tight.diagnostics.max_error_met is True
    assert enc_tight.diagnostics.max_error_exceeded is None
    dec_tight = signewton.codec.decode_group(enc_tight.group.payload)
    assert dec_tight.times is not None
    assert _interp_max_error(t, noisy, dec_tight.times, dec_tight.values) <= 0.4 + 1e-12

    enc_loose = signewton.prune.encode_group(
        t,
        noisy,
        block_len=256,
        params=signewton.codec.Params(noise_floor_sigma=1.0),
        max_error=2.5,
    )
    assert enc_loose.diagnostics.max_error_met is True
    dec_loose = signewton.codec.decode_group(enc_loose.group.payload)
    assert dec_loose.times is not None
    assert _interp_max_error(t, noisy, dec_loose.times, dec_loose.values) <= 2.5 + 1e-12

    with pytest.warns(UserWarning, match="below the noise"):
        enc_tag = signewton.prune.encode_tagged(
            {
                "TIGHT": signewton.prune.PruneSeriesInput(noisy, t, max_error=0.4),
                "LOOSE": signewton.prune.PruneSeriesInput(noisy, t, max_error=2.5),
            },
            params=signewton.codec.Params(noise_floor_sigma=1.0),
            block_sizing=256,
            order="input",
        )
    assert isinstance(enc_tag, signewton.prune.EncodedPrunedTagged)
    assert isinstance(enc_tag.diagnostics, Mapping)
    split = signewton.codec.decode_group(enc_tag.group.payload).series()
    for tag, bound in [("TIGHT", 0.4), ("LOOSE", 2.5)]:
        assert enc_tag.diagnostics[tag].max_error_met is True
        part = split[tag]
        assert part.times is not None
        assert _interp_max_error(t, noisy, part.times, part.values) <= bound + 1e-12, (
            f"{tag} bound={bound} violated"
        )


def test_floor_reserve_pressure_signal_and_50_50_cap():
    """Tight bounds reserve global_floor up to 50/50 (including ratio=0 and intervals) and cap at 50/50."""
    n = 2000
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    pressure = 5.0 + 5.0 * np.sin(2.0 * np.pi * np.arange(n) / 400.0)

    cases: list[tuple[float, np.timedelta64 | None]] = [
        (0.35, None),
        (0.0, None),
        (0.35, np.timedelta64(600, "s")),
    ]
    for ratio, iv in cases:
        with warnings.catch_warnings(record=True) as caught_p:
            warnings.simplefilter("always")
            enc_p = signewton.prune.encode_group(
                t,
                pressure,
                block_len=256,
                max_error=0.001,
                codec_tolerance_ratio=ratio,
                include_regular_intervals=iv,
            )
        assert not any("codec precision floor" in str(w.message) for w in caught_p)
        assert enc_p.diagnostics.max_error_met is True
        assert enc_p.diagnostics.max_error_exceeded is None
        assert enc_p.diagnostics.pruned_max_error <= 0.001
        dec_p = signewton.codec.decode_group(enc_p.group.payload)
        assert dec_p.times is not None
        assert (
            _interp_max_error(t, pressure, dec_p.times, dec_p.values) <= 0.001 + 1e-12
        )

    # max_error_codec_fraction=0.0 explicitly disables all reserve -> codec floor overshoots & warns
    with warnings.catch_warnings(record=True) as caught_f0:
        warnings.simplefilter("always")
        enc_f0 = signewton.prune.encode_group(
            t, pressure, block_len=256, max_error=0.001, max_error_codec_fraction=0.0
        )
    assert enc_f0.diagnostics.max_error_met is False
    assert enc_f0.diagnostics.max_error_exceeded is not None
    assert any("codec precision floor" in str(w.message) for w in caught_f0)

    # When global_floor > 0.50*E, reserve caps at 50/50 instead of squeezing pruner down to 0
    x = 1000.0 * np.sin(np.arange(n) / 40.0)
    e_cap = 0.04  # global_floor ~= 0.0305 > 0.5 * 0.04 = 0.02
    enc_cap = signewton.prune.encode_group(t, x, block_len=256, max_error=e_cap)
    p_half = signewton.prune.prune(t, x, max_error=0.5 * e_cap)
    assert enc_cap.diagnostics.kept_count == len(p_half)


@pytest.mark.parametrize(
    ("amp", "bound"),
    [(1000.0, 0.005), (1000.0, 0.002), (100.0, 0.0005), (50.0, 0.0)],
)
def test_codec_floor_overshoot_warns_when_floor_exceeds_50_50_budget(
    amp: float, bound: float
):
    """When floor > 0.5*E on continuous floats, codec rounding exceeds E, flips diagnostics, and warns."""
    n = 2000
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    x = amp * np.sin(np.arange(n) / 40.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enc = signewton.prune.encode_group(t, x, block_len=256, max_error=bound)
    dec = signewton.codec.decode_group(enc.group.payload)
    assert dec.times is not None
    err = _interp_max_error(t, x, dec.times, dec.values)
    assert err > bound
    assert enc.diagnostics.max_error_met is False
    assert enc.diagnostics.max_error_exceeded == pytest.approx(err)
    assert any("codec precision floor" in str(w.message) for w in caught)

    # Same check through encode_tagged with tag attribution
    with warnings.catch_warnings(record=True) as caught_tag:
        warnings.simplefilter("always")
        enc_t = signewton.prune.encode_tagged(
            {"S": signewton.prune.PruneSeriesInput(x, t, max_error=bound)},
            block_sizing=256,
        )
    dec_t = signewton.codec.decode_group(enc_t.group.payload).series()["S"]
    assert dec_t.times is not None
    err_t = _interp_max_error(t, x, dec_t.times, dec_t.values)
    assert err_t > bound
    assert enc_t.diagnostics["S"].max_error_met is False
    assert enc_t.diagnostics["S"].max_error_exceeded == pytest.approx(err_t)
    assert any(
        "codec precision floor" in str(w.message) and "'S'" in str(w.message)
        for w in caught_tag
    )


def test_exact_decimal_grid_does_not_false_warn_on_tight_max_error():
    """When vertices sit on an exact 2-decimal grid within 16 bits, max_error=0.0 is exact and silent."""
    rng = np.random.default_rng(515)
    n = 400
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    dec_grid = np.round(10.0 * np.sin(np.arange(n) / 15.0) + rng.normal(0.0, 0.8, n), 2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enc = signewton.prune.encode_group(t, dec_grid, max_error=0.0)
    assert enc.diagnostics.max_error_met is True
    assert enc.diagnostics.max_error_exceeded is None
    dec = signewton.codec.decode_group(enc.group.payload)
    assert dec.times is not None
    assert _interp_max_error(t, dec_grid, dec.times, dec.values) == 0.0
    assert not any("codec precision floor" in str(w.message) for w in caught)
    assert any("below the noise" in str(w.message) for w in caught)


@pytest.mark.parametrize("seed", [0, 1, 121, 188])
def test_zero_fraction_obeys_pruned_plus_codec_floor_bound(seed: int):
    """With max_error_codec_fraction=0.0, total error is bounded by E + block_range/65535
    and warns/flips diagnostics if and only if true end-to-end max_error exceeds E."""
    rng = np.random.default_rng(seed)
    n = 400
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    noisy = 10.0 * np.sin(np.arange(n) / 15.0) + rng.normal(0.0, 0.8, n)
    bound = 1.5

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enc = signewton.prune.encode_group(
            t, noisy, max_error=bound, max_error_codec_fraction=0.0
        )
    dec = signewton.codec.decode_group(enc.group.payload)
    assert dec.times is not None
    floor = _max_block_floor(dec.values, dec.block_sizes, 16)
    err = _interp_max_error(t, noisy, dec.times, dec.values)
    assert err <= bound + floor + 1e-12
    warned = any("codec precision floor" in str(w.message) for w in caught)
    exceeded = err > bound * (1.0 + 1e-12)
    assert warned == exceeded
    assert enc.diagnostics.max_error_met == (not exceeded)
    if exceeded:
        assert enc.diagnostics.max_error_exceeded == pytest.approx(err)
    else:
        assert enc.diagnostics.max_error_exceeded is None
    if seed in (121, 188):
        assert exceeded
        assert warned


def test_codec_floor_warning_has_no_false_positives_or_negatives():
    """Across 200 seeds with max_error_codec_fraction=0.0, the warning fires iff end-to-end err > E."""
    n = 400
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    bound = 1.5
    exceeded_count = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        noisy = 10.0 * np.sin(np.arange(n) / 15.0) + rng.normal(0.0, 0.8, n)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            enc = signewton.prune.encode_group(
                t, noisy, max_error=bound, max_error_codec_fraction=0.0
            )
        dec = signewton.codec.decode_group(enc.group.payload)
        assert dec.times is not None
        floor = _max_block_floor(dec.values, dec.block_sizes, 16)
        err = _interp_max_error(t, noisy, dec.times, dec.values)
        assert err <= bound + floor + 1e-12
        exceeded = err > bound * (1.0 + 1e-12)
        warned = any("codec precision floor" in str(w.message) for w in caught)
        assert warned == exceeded, (
            f"seed={seed}: warned={warned}, err={err}, bound={bound}"
        )
        if exceeded:
            exceeded_count += 1
    assert exceeded_count > 0


def test_mixed_encode_tagged_and_orders():
    rng = np.random.default_rng(33)
    n = 500
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    sig_a = 10.0 * np.sin(np.arange(n) / 20.0) + rng.normal(0.0, 0.05, n)
    sig_b = np.round(5.0 + 0.1 * np.cos(np.arange(n) / 15.0), 2)
    sig_c = 20.0 + np.cumsum(rng.normal(0.0, 0.1, n))

    p_c = signewton.prune.prune(t, sig_c, max_error=0.3)
    inputs: dict[
        str, signewton.prune.PruneSeriesInput | signewton.codec.SeriesInput
    ] = {
        "B_RAW_EXPLICIT": signewton.codec.SeriesInput(
            sig_b, t, block_sizes=[250, 250], noise_floor_sigma=0.0
        ),
        "M_MANUAL_PRUNED": p_c.to_series_input(),
        "Z_RAW_AUTO": signewton.codec.SeriesInput(sig_b, t, absolute_tolerance=0.02),
        "A_PRUNE": signewton.prune.PruneSeriesInput(sig_a, t, max_error=0.2),
    }

    orders: tuple[Literal["shape", "tag", "input"], ...] = ("shape", "tag", "input")
    seen_orders: dict[str, tuple[str, ...] | None] = {}
    for order in orders:
        enc = signewton.prune.encode_tagged(inputs, order=order)
        seen_orders[order] = enc.group.tags
        assert set(enc.diagnostics) == {"A_PRUNE"}
        dec = signewton.codec.decode_group(enc.group.payload)
        assert dec.tags == enc.group.tags
        if order == "input":
            assert enc.group.tags == tuple(inputs)
        elif order == "tag":
            assert list(enc.group.tags or ()) == sorted(inputs, key=str.encode)
        split = dec.series()
        assert set(split) == set(inputs)
        np.testing.assert_array_equal(split["B_RAW_EXPLICIT"].values, sig_b)
        assert split["B_RAW_EXPLICIT"].block_sizes.tolist() == [250, 250]
        assert split["A_PRUNE"].times is not None
        assert (
            _interp_max_error(t, sig_a, split["A_PRUNE"].times, split["A_PRUNE"].values)
            <= 0.2 + 1e-12
        )
        assert split["M_MANUAL_PRUNED"].times is not None
        assert (
            _interp_max_error(
                t,
                sig_c,
                split["M_MANUAL_PRUNED"].times,
                split["M_MANUAL_PRUNED"].values,
            )
            <= 0.3 + 1e-12
        )
    # "shape" sorts by residual width (putting widest "A_PRUNE" after narrow "Z_RAW_AUTO")
    assert seen_orders["shape"] is not None
    assert seen_orders["shape"] != seen_orders["tag"]
    assert seen_orders["shape"] != seen_orders["input"]
    assert seen_orders["shape"].index("Z_RAW_AUTO") < seen_orders["shape"].index(
        "A_PRUNE"
    )


def test_include_regular_intervals_exactness_and_refit():
    rng = np.random.default_rng(77)
    n = 300
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    x = np.round(50.0 + 10.0 * np.sin(np.arange(n) / 18.0) + rng.normal(0.0, 0.2, n), 2)
    step = np.timedelta64(60, "s")

    enc = signewton.prune.encode_group(
        t,
        x,
        include_regular_intervals=step,
        params=signewton.codec.Params(noise_floor_sigma=1.0),
    )
    dec = signewton.codec.decode_group(enc.group.payload)
    assert dec.times is not None
    p_ref = signewton.prune.prune(t, x, include_regular_intervals=step)
    np.testing.assert_array_equal(dec.times, p_ref.times)
    np.testing.assert_array_equal(dec.values, p_ref.values)

    # Also test datetime.timedelta in encode_tagged and integer-tick interval + refit
    enc_td = signewton.prune.encode_tagged(
        {
            "TD": signewton.prune.PruneSeriesInput(
                x, t, include_regular_intervals=datetime.timedelta(seconds=60)
            )
        }
    )
    split_td = signewton.codec.decode_group(enc_td.group.payload).series()["TD"]
    assert split_td.times is not None
    np.testing.assert_array_equal(split_td.times, p_ref.times)
    np.testing.assert_array_equal(split_td.values, p_ref.values)

    t_s = np.arange(n, dtype=np.int64)
    p_ref_s = signewton.prune.prune(t_s, x, include_regular_intervals=60)
    enc_tag = signewton.prune.encode_tagged(
        {
            "IV": signewton.prune.PruneSeriesInput(
                x, t_s, include_regular_intervals=60
            ),
            "REFIT": signewton.prune.PruneSeriesInput(
                x, t_s, refit=True, max_error=0.8
            ),
        },
        time_unit="s",
        order="input",
    )
    split = signewton.codec.decode_group(enc_tag.group.payload).series()
    assert split["IV"].times is not None
    np.testing.assert_array_equal(split["IV"].times.view(np.int64), p_ref_s.times)
    np.testing.assert_array_equal(split["IV"].values, p_ref_s.values)
    assert split["REFIT"].times is not None
    assert (
        _interp_max_error(
            t_s, x, split["REFIT"].times.view(np.int64), split["REFIT"].values
        )
        <= 0.8 + 1e-12
    )


@pytest.mark.parametrize("seed", [515, 123])
def test_mixed_raw_inherits_noise_floor_while_pruned_disables_it(seed: int):
    rng = np.random.default_rng(seed)
    t = (T0 + np.arange(400) * NS).view("datetime64[ns]")
    noisy = 10.0 * np.sin(np.arange(400) / 15.0) + rng.normal(0.0, 0.8, 400)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enc_mix = signewton.prune.encode_tagged(
            {
                "PRUNED": signewton.prune.PruneSeriesInput(
                    noisy, t, max_error=0.25, codec_tolerance_ratio=0.0
                ),
                "RAW": signewton.codec.SeriesInput(noisy, t),
            },
            params=signewton.codec.Params(noise_floor_sigma=1.0),
            block_sizing=400,
            order="input",
        )
    assert any("below the noise" in str(w.message) for w in caught)
    split_mix = signewton.codec.decode_group(enc_mix.group.payload).series()
    pruned_part = split_mix["PRUNED"]
    assert pruned_part.times is not None
    err = _interp_max_error(t, noisy, pruned_part.times, pruned_part.values)
    # Floor reserve applies even with codec_tolerance_ratio=0.0 -> meets 0.25 with no floor warning
    assert err <= 0.25 + 1e-12
    assert enc_mix.diagnostics["PRUNED"].max_error_met is True
    assert enc_mix.diagnostics["PRUNED"].max_error_exceeded is None
    assert not any("codec precision floor" in str(w.message) for w in caught)
    assert "RAW" not in enc_mix.diagnostics
    alone_raw = signewton.codec.decode_group(
        signewton.codec.encode_blocks(
            noisy, [400], signewton.codec.Params(noise_floor_sigma=1.0), times=t
        ).payload
    )
    np.testing.assert_array_equal(split_mix["RAW"].values, alone_raw.values)


def test_pipeline_empty_short_constant_nan_and_relaxation():
    rng = np.random.default_rng(515)
    t = (T0 + np.arange(400) * NS).view("datetime64[ns]")
    noisy = 10.0 * np.sin(np.arange(400) / 15.0) + rng.normal(0.0, 0.8, 400)
    dec_grid = np.round(noisy, 2)

    # Empty: TimeBlockSizing returns 0-block group; block_len rejects empty
    enc_empty = signewton.prune.encode_group(t[:0], noisy[:0])
    assert len(signewton.codec.decode_group(enc_empty.group.payload).values) == 0
    with pytest.raises(ValueError, match="non-empty"):
        signewton.prune.encode_group(t[:0], noisy[:0], block_len=16)

    # Short lengths 1..3
    for k in (1, 2, 3):
        dec_k = signewton.codec.decode_group(
            signewton.prune.encode_group(t[:k], dec_grid[:k]).group.payload
        )
        np.testing.assert_array_equal(dec_k.values, dec_grid[:k])

    # Constant & all-NaN & gapped
    dec_const = signewton.codec.decode_group(
        signewton.prune.encode_group(t[:100], np.full(100, 7.25)).group.payload
    )
    assert np.all(dec_const.values == 7.25)

    dec_nan = signewton.codec.decode_group(
        signewton.prune.encode_group(t[:50], np.full(50, np.nan)).group.payload
    )
    assert np.isnan(dec_nan.values).all()

    gapped = noisy[:120].copy()
    gapped[30:40] = np.nan
    gapped[75:80] = np.inf
    enc_gap = signewton.prune.encode_tagged(
        {"GAP": signewton.prune.PruneSeriesInput(gapped, t[:120], max_error=0.5)}
    )
    dec_gap = signewton.codec.decode_group(enc_gap.group.payload).series()["GAP"]
    assert np.isnan(dec_gap.values).any()
    assert dec_gap.times is not None
    err_gap = _interp_max_error_gapped(t[:120], gapped, dec_gap.times, dec_gap.values)
    assert enc_gap.diagnostics["GAP"].max_error_met == (err_gap <= 0.5 * (1.0 + 1e-12))

    # Tight max_points triggers relaxation -> diagnostics and warning report end-to-end unmet max_error
    with warnings.catch_warnings(record=True) as caught_relax:
        warnings.simplefilter("always")
        enc_relax = signewton.prune.encode_group(t, noisy, max_error=0.5, max_points=20)
    dec_relax = signewton.codec.decode_group(enc_relax.group.payload)
    assert len(dec_relax.values) <= 20
    assert dec_relax.times is not None
    err_relax = _interp_max_error(t, noisy, dec_relax.times, dec_relax.values)
    assert err_relax > 0.5
    assert enc_relax.diagnostics.max_error_met is False
    assert enc_relax.diagnostics.max_error_exceeded == pytest.approx(err_relax)
    assert any("below the noise" in str(w.message) for w in caught_relax)
    assert any("max_error=0.5 not met" in str(w.message) for w in caught_relax)

    # codec_tolerance_ratio=0.0 still works
    enc_r0 = signewton.prune.encode_group(t, noisy, codec_tolerance_ratio=0.0)
    assert len(signewton.codec.decode_group(enc_r0.group.payload).values) > 0


def test_refit_and_tagged_warning_attribution():
    """Refit pushing past max_error reports max_error_met=False and warns; encode_tagged names only the failing tag."""
    rng = np.random.default_rng(1)
    n = 400
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    noisy = 10.0 * np.sin(np.arange(n) / 15.0) + rng.normal(0.0, 0.8, n)

    with warnings.catch_warnings(record=True) as caught_refit:
        warnings.simplefilter("always")
        enc_refit = signewton.prune.encode_group(t, noisy, max_error=1.0, refit=True)
    dec_refit = signewton.codec.decode_group(enc_refit.group.payload)
    assert dec_refit.times is not None
    err_refit = _interp_max_error(t, noisy, dec_refit.times, dec_refit.values)
    assert err_refit > 1.0
    assert enc_refit.diagnostics.max_error_met is False
    assert enc_refit.diagnostics.max_error_exceeded == pytest.approx(err_refit)
    assert any(
        ("max_error=1" in str(w.message))
        and ("not met" in str(w.message) or "refit" in str(w.message))
        for w in caught_refit
    )

    with warnings.catch_warnings(record=True) as caught_tag:
        warnings.simplefilter("always")
        enc_tag = signewton.prune.encode_tagged(
            {
                "OK_SERIES": signewton.prune.PruneSeriesInput(noisy, t, max_error=2.5),
                "PRESSURE_BAD": signewton.prune.PruneSeriesInput(
                    noisy, t, max_error=0.5, max_points=20
                ),
                "RAW_SER": signewton.codec.SeriesInput(noisy, t),
            }
        )
    assert enc_tag.diagnostics["OK_SERIES"].max_error_met is True
    assert enc_tag.diagnostics["OK_SERIES"].max_error_exceeded is None
    assert enc_tag.diagnostics["PRESSURE_BAD"].max_error_met is False
    assert enc_tag.diagnostics["PRESSURE_BAD"].max_error_exceeded is not None
    assert "RAW_SER" not in enc_tag.diagnostics
    bad_msgs = [str(w.message) for w in caught_tag if "not met" in str(w.message)]
    assert len(bad_msgs) == 1
    assert "'PRESSURE_BAD'" in bad_msgs[0]
    assert "OK_SERIES" not in bad_msgs[0]
    assert "RAW_SER" not in bad_msgs[0]


def test_pipeline_max_points_gap_warning():
    t = (T0 + np.arange(200) * NS).view("datetime64[ns]")
    x = np.sin(np.arange(200) / 10.0)
    x[50:55] = np.nan
    with pytest.warns(UserWarning, match="max_points"):
        signewton.prune.encode_group(t, x, max_points=4)
    with pytest.warns(UserWarning, match="max_points"):
        signewton.prune.encode_tagged(
            {"G": signewton.prune.PruneSeriesInput(x, t, max_points=4)}
        )


@pytest.mark.parametrize("bad_frac", [-0.01, 1.0, 1.5, np.nan, np.inf])
def test_pipeline_rejects_invalid_max_error_codec_fraction(bad_frac: float):
    t = (T0 + np.arange(50) * NS).view("datetime64[ns]")
    x = np.sin(np.arange(50) / 10.0)
    with pytest.raises(ValueError):
        signewton.prune.PruneSeriesInput(x, t, max_error_codec_fraction=bad_frac)
    with pytest.raises(ValueError):
        signewton.prune.encode_group(t, x, max_error_codec_fraction=bad_frac)


@pytest.mark.parametrize("bad_ratio", [-0.1, np.nan, np.inf])
def test_pipeline_rejects_invalid_codec_tolerance_ratio(bad_ratio: float):
    t = (T0 + np.arange(50) * NS).view("datetime64[ns]")
    x = np.sin(np.arange(50) / 10.0)
    with pytest.raises(ValueError):
        signewton.prune.PruneSeriesInput(x, t, codec_tolerance_ratio=bad_ratio)
    with pytest.raises(ValueError):
        signewton.prune.encode_group(t, x, codec_tolerance_ratio=bad_ratio)


@pytest.mark.parametrize(
    "field",
    [
        "max_error_codec_fraction",
        "codec_tolerance_ratio",
        "max_points",
        "max_error",
        "error_per_point",
        "noise_floor",
    ],
)
def test_prune_series_input_rejects_bool_fields(field: str):
    t = (T0 + np.arange(50) * NS).view("datetime64[ns]")
    x = np.sin(np.arange(50) / 10.0)
    kwargs: dict[str, Any] = {field: True}
    with pytest.raises(TypeError):
        signewton.prune.PruneSeriesInput(x, t, **kwargs)


def test_pipeline_rejects_invalid_combinations_and_types():
    t = (T0 + np.arange(100) * NS).view("datetime64[ns]")
    x = np.sin(np.arange(100) / 10.0)

    # refit + include_regular_intervals
    with pytest.raises(ValueError, match="refit"):
        signewton.prune.PruneSeriesInput(
            x, t, refit=True, include_regular_intervals=np.timedelta64(10, "s")
        )
    with pytest.raises(ValueError, match="refit"):
        signewton.prune.encode_group(
            t, x, refit=True, include_regular_intervals=np.timedelta64(10, "s")
        )

    # Interval type / unit errors and string coercion
    with pytest.raises(TypeError):
        signewton.prune.encode_group(t, x, include_regular_intervals=10)
    with pytest.raises(TypeError):
        signewton.prune.encode_group(
            np.arange(100, dtype=np.int64),
            x,
            time_unit="s",
            include_regular_intervals=datetime.timedelta(seconds=10),
        )
    with pytest.raises(TypeError):
        signewton.prune.encode_tagged(
            {
                "BAD": signewton.prune.PruneSeriesInput(
                    x, t, include_regular_intervals=10
                )
            }
        )
    with pytest.raises(ValueError, match="whole number"):
        signewton.prune.encode_group(
            np.arange(100, dtype=np.int64),
            x,
            time_unit="s",
            include_regular_intervals=10.5,
        )
    bad_str: Any = "10"
    with pytest.raises(TypeError):
        signewton.prune.PruneSeriesInput(
            x, np.arange(100, dtype=np.int64), include_regular_intervals=bad_str
        )

    # Mismatched / missing time_unit
    with pytest.raises(ValueError, match="same unit"):
        signewton.prune.encode_tagged(
            {
                "S": signewton.prune.PruneSeriesInput(
                    x[:10], t[:10].astype("datetime64[s]")
                ),
                "NS": signewton.prune.PruneSeriesInput(x[:10], t[:10]),
            }
        )
    with pytest.raises(ValueError, match="time_unit"):
        signewton.prune.encode_group(np.arange(20, dtype=np.int64), x[:20])

    # time_error > 0 rejected when pruning, allowed on all-raw encode_tagged
    with pytest.raises(ValueError, match="time_error"):
        signewton.prune.encode_group(
            t, x, params=signewton.codec.Params(time_error=0.05)
        )
    with pytest.raises(ValueError, match="time_error"):
        signewton.prune.encode_tagged(
            {"P": signewton.prune.PruneSeriesInput(x, t)},
            params=signewton.codec.Params(time_error=0.05),
        )
    enc_raw = signewton.prune.encode_tagged(
        {"R": signewton.codec.SeriesInput(x, t)},
        params=signewton.codec.Params(time_error=0.05),
    )
    assert enc_raw.diagnostics == {}
    assert len(signewton.codec.decode_group(enc_raw.group.payload).values) == len(x)

    # Non-PruneSeriesInput/SeriesInput & empty mapping
    bad_series: Any = {"BAD": (x, t)}
    with pytest.raises(TypeError):
        signewton.prune.encode_tagged(bad_series)
    with pytest.raises(ValueError):
        signewton.prune.encode_tagged({})
