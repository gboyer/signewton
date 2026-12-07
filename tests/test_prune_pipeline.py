# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tests for joint signewton.prune + signewton.codec pipelining."""

import datetime
from typing import Any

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

    # max_error slack capping (stored from prune() and overridden via kwarg)
    p_me = signewton.prune.prune(t, x, max_error=0.25)
    assert p_me.codec_tolerance(10.0) <= max(0.0, 0.25 - p_me.max_error) + 1e-15
    assert p.codec_tolerance(10.0, max_error=p.max_error) == 0.0

    # Invalid argument rejections (including bool)
    for bad_val in (True, np.bool_(False)):
        bad_bool: Any = bad_val
        with pytest.raises(TypeError):
            p.codec_tolerance(bad_bool)
        with pytest.raises(TypeError):
            p.codec_tolerance(max_error=bad_bool)
    for bad_val in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            p.codec_tolerance(bad_val)
        with pytest.raises(ValueError):
            p.codec_tolerance(max_error=bad_val)


def test_encode_group_options_and_time_units():
    rng = np.random.default_rng(11)
    n = 600
    t_ns = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    x = 50.0 + 8.0 * np.sin(np.arange(n) / 30.0) + rng.normal(0.0, 0.05, n)

    # Fixed block_len + tag
    enc_fixed = signewton.prune.encode_group(t_ns, x, block_len=64, tag="TI-101")
    assert enc_fixed.tags == ("TI-101",)
    assert enc_fixed.series_block_counts is not None
    dec_fixed = signewton.codec.decode_group(enc_fixed.payload)
    assert dec_fixed.tags == ("TI-101",)
    assert dec_fixed.times is not None and dec_fixed.times.dtype == t_ns.dtype
    assert len(dec_fixed.values) < n

    # Default TimeBlockSizing
    enc_auto = signewton.prune.encode_group(t_ns, x)
    assert enc_auto.tags is None
    dec_auto = signewton.codec.decode_group(enc_auto.payload)
    assert dec_auto.times is not None and dec_auto.times.dtype == t_ns.dtype
    assert np.sum(dec_auto.block_sizes) == len(dec_auto.values)

    # Custom TimeBlockSizing and integer ticks with time_unit
    t_ticks = np.arange(n, dtype=np.int64) * 10
    sizing = signewton.codec.TimeBlockSizing(
        preferred_size=50, preferred_durations=(np.timedelta64(600, "s"),)
    )
    enc_ticks = signewton.prune.encode_group(
        t_ticks, x, block_sizing=sizing, time_unit="s"
    )
    dec_ticks = signewton.codec.decode_group(enc_ticks.payload)
    assert dec_ticks.times is not None
    assert dec_ticks.times.dtype == np.dtype("datetime64[s]")

    # Mutual exclusion of block_len and non-default block_sizing
    with pytest.raises(ValueError, match="not both"):
        signewton.prune.encode_group(t_ns, x, block_len=50, block_sizing=sizing)


def test_end_to_end_max_error_strict_on_noisy_signals():
    """90/10 budget split + noise_floor_sigma=0.0 ensures zero max_error violations even when sigma > max_error."""
    rng = np.random.default_rng(2026)
    n = 1200
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    # White noise sigma = 1.0
    noisy = 100.0 + 20.0 * np.sin(np.arange(n) / 50.0) + rng.normal(0.0, 1.0, n)

    # Test both sigma > max_error (0.4 < 1.0) and sigma < max_error (2.5 > 1.0)
    with pytest.warns(UserWarning, match="below the noise"):
        enc_tight = signewton.prune.encode_group(
            t,
            noisy,
            block_len=256,
            params=signewton.codec.Params(noise_floor_sigma=1.0),
            max_error=0.4,
        )
    dec_tight = signewton.codec.decode_group(enc_tight.payload)
    assert dec_tight.times is not None
    err_tight = _interp_max_error(t, noisy, dec_tight.times, dec_tight.values)
    assert err_tight <= 0.4 + 1e-12, f"max_error=0.4 violated: {err_tight}"

    enc_loose = signewton.prune.encode_group(
        t,
        noisy,
        block_len=256,
        params=signewton.codec.Params(noise_floor_sigma=1.0),
        max_error=2.5,
    )
    dec_loose = signewton.codec.decode_group(enc_loose.payload)
    assert dec_loose.times is not None
    err_loose = _interp_max_error(t, noisy, dec_loose.times, dec_loose.values)
    assert err_loose <= 2.5 + 1e-12, f"max_error=2.5 violated: {err_loose}"

    # Verify the same strict guarantee inside encode_tagged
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
    split = signewton.codec.decode_group(enc_tag.payload).series()
    for tag, bound in [("TIGHT", 0.4), ("LOOSE", 2.5)]:
        part = split[tag]
        assert part.times is not None
        err = _interp_max_error(t, noisy, part.times, part.values)
        assert err <= bound + 1e-12, f"{tag} bound={bound} violated: {err}"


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
        "A_PRUNE": signewton.prune.PruneSeriesInput(sig_a, t, max_error=0.2),
        "B_RAW_EXPLICIT": signewton.codec.SeriesInput(
            sig_b, t, block_sizes=[250, 250], noise_floor_sigma=0.0
        ),
        "C_MANUAL_PRUNED": p_c.to_series_input(),
        "D_RAW_AUTO": signewton.codec.SeriesInput(sig_b, t, absolute_tolerance=0.02),
    }

    for order in ("shape", "tag", "input"):
        enc = (
            signewton.prune.encode_tagged(inputs, order="shape")
            if order == "shape"
            else signewton.prune.encode_tagged(inputs, order="tag")
            if order == "tag"
            else signewton.prune.encode_tagged(inputs, order="input")
        )
        dec = signewton.codec.decode_group(enc.payload)
        assert dec.tags == enc.tags
        if order == "input":
            assert enc.tags == tuple(inputs)
        elif order == "tag":
            assert list(enc.tags or ()) == sorted(inputs, key=str.encode)
        split = dec.series()
        assert set(split) == set(inputs)
        np.testing.assert_array_equal(split["B_RAW_EXPLICIT"].values, sig_b)
        assert split["B_RAW_EXPLICIT"].block_sizes.tolist() == [250, 250]
        assert split["A_PRUNE"].times is not None
        assert (
            _interp_max_error(t, sig_a, split["A_PRUNE"].times, split["A_PRUNE"].values)
            <= 0.2 + 1e-12
        )
        assert split["C_MANUAL_PRUNED"].times is not None
        assert (
            _interp_max_error(
                t,
                sig_c,
                split["C_MANUAL_PRUNED"].times,
                split["C_MANUAL_PRUNED"].values,
            )
            <= 0.3 + 1e-12
        )


def test_include_regular_intervals_exactness_and_refit():
    rng = np.random.default_rng(77)
    # 300 seconds = 5 minutes of 1-second data
    n = 300
    t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
    # Exact 2-decimal values so 16-bit lossless grid holds interval open/min/max with 0 drift
    x = np.round(50.0 + 10.0 * np.sin(np.arange(n) / 18.0) + rng.normal(0.0, 0.2, n), 2)
    step = np.timedelta64(60, "s")

    enc = signewton.prune.encode_group(
        t,
        x,
        include_regular_intervals=step,
        params=signewton.codec.Params(noise_floor_sigma=1.0),
    )
    dec = signewton.codec.decode_group(enc.payload)
    assert dec.times is not None
    # Each 60s bucket's first, min, max must survive with 0 drift
    p_ref = signewton.prune.prune(t, x, include_regular_intervals=step)
    np.testing.assert_array_equal(dec.times, p_ref.times)
    np.testing.assert_array_equal(dec.values, p_ref.values)

    # Also via encode_tagged with integer ticks and datetime.timedelta
    t_s = np.arange(n, dtype=np.int64)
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
    split = signewton.codec.decode_group(enc_tag.payload).series()
    np.testing.assert_array_equal(split["IV"].values, p_ref.values)
    assert split["REFIT"].times is not None
    assert (
        _interp_max_error(
            t_s, x, split["REFIT"].times.view(np.int64), split["REFIT"].values
        )
        <= 0.8 + 1e-12
    )


def test_pipeline_warnings_and_validation():
    t = (T0 + np.arange(200) * NS).view("datetime64[ns]")
    x = np.sin(np.arange(200) / 10.0)
    x[50:55] = np.nan

    # max_points exceeded by gaps warns in both encode_group and encode_tagged
    with pytest.warns(UserWarning, match="max_points"):
        signewton.prune.encode_group(t, x, max_points=4)
    with pytest.warns(UserWarning, match="max_points"):
        signewton.prune.encode_tagged(
            {"G": signewton.prune.PruneSeriesInput(x, t, max_points=4)}
        )

    # Invalid max_error_codec_fraction and codec_tolerance_ratio
    for bad_frac in (-0.01, 1.0, 1.5, np.nan, np.inf):
        with pytest.raises(ValueError):
            signewton.prune.PruneSeriesInput(x, t, max_error_codec_fraction=bad_frac)
        with pytest.raises(ValueError):
            signewton.prune.encode_group(t, x, max_error_codec_fraction=bad_frac)
    for bad_val in (True, np.bool_(True)):
        bad_bool: Any = bad_val
        with pytest.raises(TypeError):
            signewton.prune.PruneSeriesInput(x, t, max_error_codec_fraction=bad_bool)
        with pytest.raises(TypeError):
            signewton.prune.PruneSeriesInput(x, t, codec_tolerance_ratio=bad_bool)
        with pytest.raises(TypeError):
            signewton.prune.PruneSeriesInput(x, t, max_points=bad_bool)
        with pytest.raises(TypeError):
            signewton.prune.PruneSeriesInput(x, t, max_error=bad_bool)
        with pytest.raises(TypeError):
            signewton.prune.PruneSeriesInput(x, t, error_per_point=bad_bool)
        with pytest.raises(TypeError):
            signewton.prune.PruneSeriesInput(x, t, noise_floor=bad_bool)

    for bad_ratio in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            signewton.prune.PruneSeriesInput(x, t, codec_tolerance_ratio=bad_ratio)
        with pytest.raises(ValueError):
            signewton.prune.encode_group(t, x, codec_tolerance_ratio=bad_ratio)

    # refit + include_regular_intervals rejected
    with pytest.raises(ValueError, match="refit"):
        signewton.prune.PruneSeriesInput(
            x, t, refit=True, include_regular_intervals=np.timedelta64(10, "s")
        )
    with pytest.raises(ValueError, match="refit"):
        signewton.prune.encode_group(
            t, x, refit=True, include_regular_intervals=np.timedelta64(10, "s")
        )

    # Mismatched include_regular_intervals type
    with pytest.raises(TypeError):
        signewton.prune.encode_group(t, x, include_regular_intervals=10)
    with pytest.raises(TypeError):
        signewton.prune.encode_group(
            np.arange(200, dtype=np.int64),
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

    # Non-PruneSeriesInput/SeriesInput rejected
    bad_series: Any = {"BAD": (x, t)}
    with pytest.raises(TypeError):
        signewton.prune.encode_tagged(bad_series)
    with pytest.raises(ValueError):
        signewton.prune.encode_tagged({})


def test_pipeline_edge_cases_and_relaxation():
    rng = np.random.default_rng(515)
    t = (T0 + np.arange(400) * NS).view("datetime64[ns]")
    noisy = 10.0 * np.sin(np.arange(400) / 15.0) + rng.normal(0.0, 0.8, 400)

    # max_error=0.0 keeps all points (tol=0.0): exact on decimal grids, 16-bit fine_bound on continuous floats
    dec_grid = np.round(noisy, 2)
    with pytest.warns(UserWarning, match="below the noise"):
        enc_zero_dec = signewton.prune.encode_group(t, dec_grid, max_error=0.0)
    dec_zd = signewton.codec.decode_group(enc_zero_dec.payload)
    assert dec_zd.times is not None
    assert _interp_max_error(t, dec_grid, dec_zd.times, dec_zd.values) == 0.0

    fine_bound = float(np.ptp(noisy)) / 65535.0
    with pytest.warns(UserWarning, match="below the noise"):
        enc_zero = signewton.prune.encode_group(t, noisy, max_error=0.0)
    dec_zero = signewton.codec.decode_group(enc_zero.payload)
    assert dec_zero.times is not None
    assert (
        _interp_max_error(t, noisy, dec_zero.times, dec_zero.values)
        <= fine_bound + 1e-12
    )

    with pytest.warns(UserWarning, match="below the noise"):
        enc_zero_tag = signewton.prune.encode_tagged(
            {"Z": signewton.prune.PruneSeriesInput(dec_grid, t, max_error=0.0)}
        )
    dec_zt = signewton.codec.decode_group(enc_zero_tag.payload).series()["Z"]
    assert dec_zt.times is not None
    assert _interp_max_error(t, dec_grid, dec_zt.times, dec_zt.values) == 0.0

    # Tight max_points triggers relaxation cleanly with max_error
    with pytest.warns(UserWarning, match="below the noise"):
        enc_relax = signewton.prune.encode_group(t, noisy, max_error=0.5, max_points=12)
    dec_relax = signewton.codec.decode_group(enc_relax.payload)
    assert len(dec_relax.values) <= 12

    # codec_tolerance_ratio=0.0 and max_error_codec_fraction=0.0
    enc_r0 = signewton.prune.encode_group(t, noisy, codec_tolerance_ratio=0.0)
    dec_r0 = signewton.codec.decode_group(enc_r0.payload)
    assert len(dec_r0.values) > 0
    enc_f0 = signewton.prune.encode_group(
        t, noisy, max_error=1.5, max_error_codec_fraction=0.0
    )
    dec_f0 = signewton.codec.decode_group(enc_f0.payload)
    assert dec_f0.times is not None
    assert _interp_max_error(t, noisy, dec_f0.times, dec_f0.values) <= 1.5 + 1e-12

    # Empty, short (1, 2, 3), constant, and all-NaN / gapped inputs
    enc_empty = signewton.prune.encode_group(t[:0], noisy[:0])
    assert len(signewton.codec.decode_group(enc_empty.payload).values) == 0
    with pytest.raises(ValueError, match="non-empty"):
        signewton.prune.encode_group(t[:0], noisy[:0], block_len=16)

    for k in (1, 2, 3):
        dec_k = signewton.codec.decode_group(
            signewton.prune.encode_group(t[:k], dec_grid[:k]).payload
        )
        np.testing.assert_array_equal(dec_k.values, dec_grid[:k])
        dec_kf = signewton.codec.decode_group(
            signewton.prune.encode_group(t[:k], noisy[:k]).payload
        )
        bound_k = float(np.ptp(noisy[:k])) / 65535.0 if k > 1 else 0.0
        assert np.all(np.abs(dec_kf.values - noisy[:k]) <= bound_k + 1e-12)

    const_x = np.full(100, 7.25)
    dec_const = signewton.codec.decode_group(
        signewton.prune.encode_group(t[:100], const_x).payload
    )
    assert np.all(dec_const.values == 7.25)

    all_nan = np.full(50, np.nan)
    dec_nan = signewton.codec.decode_group(
        signewton.prune.encode_group(t[:50], all_nan).payload
    )
    assert np.isnan(dec_nan.values).all()

    gapped = noisy[:120].copy()
    gapped[30:40] = np.nan
    enc_gap = signewton.prune.encode_tagged(
        {"GAP": signewton.prune.PruneSeriesInput(gapped, t[:120])}
    )
    assert np.isnan(signewton.codec.decode_group(enc_gap.payload).values).any()

    # Mismatched time units, missing time_unit, non-integer float interval, string coercion
    with pytest.raises(ValueError, match="same unit"):
        signewton.prune.encode_tagged(
            {
                "S": signewton.prune.PruneSeriesInput(
                    noisy[:10], t[:10].astype("datetime64[s]")
                ),
                "NS": signewton.prune.PruneSeriesInput(noisy[:10], t[:10]),
            }
        )
    with pytest.raises(ValueError, match="time_unit"):
        signewton.prune.encode_group(np.arange(20, dtype=np.int64), noisy[:20])
    with pytest.raises(ValueError, match="whole number"):
        signewton.prune.encode_group(
            np.arange(20, dtype=np.int64),
            noisy[:20],
            time_unit="s",
            include_regular_intervals=10.5,
        )
    bad_str: Any = "10"
    with pytest.raises(TypeError):
        signewton.prune.PruneSeriesInput(
            noisy[:20], np.arange(20, dtype=np.int64), include_regular_intervals=bad_str
        )

    # time_error > 0 rejected when pruning, allowed on all-raw encode_tagged
    with pytest.raises(ValueError, match="time_error"):
        signewton.prune.encode_group(
            t, noisy, params=signewton.codec.Params(time_error=0.05)
        )
    with pytest.raises(ValueError, match="time_error"):
        signewton.prune.encode_tagged(
            {"P": signewton.prune.PruneSeriesInput(noisy, t)},
            params=signewton.codec.Params(time_error=0.05),
        )
    enc_raw_te = signewton.prune.encode_tagged(
        {"R": signewton.codec.SeriesInput(noisy, t)},
        params=signewton.codec.Params(time_error=0.05),
    )
    assert len(signewton.codec.decode_group(enc_raw_te.payload).values) == len(noisy)

    # Mixed PruneSeriesInput + raw SeriesInput(noise_floor_sigma=None) under Params(noise_floor_sigma=1.0):
    # pruned series uses 0.0 (no codec noise coarsening), raw series inherits 1.0.
    with pytest.warns(UserWarning, match="below the noise"):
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
    split_mix = signewton.codec.decode_group(enc_mix.payload).series()
    assert split_mix["PRUNED"].times is not None
    assert (
        _interp_max_error(
            t, noisy, split_mix["PRUNED"].times, split_mix["PRUNED"].values
        )
        <= 0.25 + 1e-12
    )
    alone_raw = signewton.codec.decode_group(
        signewton.codec.encode_blocks(
            noisy, [400], signewton.codec.Params(noise_floor_sigma=1.0), times=t
        ).payload
    )
    np.testing.assert_array_equal(split_mix["RAW"].values, alone_raw.values)
