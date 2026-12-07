# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""prune(): the points that carry a series' shape, read as straight lines between
them, with optional guards. rank() and Ranking are its steps, for experimental/;
not part of the API."""

import datetime
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, overload

import numpy as np
import numpy.typing as npt

from signewton.codec import _args, _format, _group, _sizing
from signewton.codec._compress import _rust
from signewton.codec._sizing import DEFAULT_TIME_BLOCK_SIZING, TimeBlockSizing
from signewton.codec._types import (
    DEFAULT_EFFORT,
    DEFAULT_PARAMS,
    EncodedGroup,
    Params,
    SeriesInput,
    TimeUnit,
    check_effort,
)

IntervalLike = float | np.timedelta64 | datetime.timedelta

ERROR_AT_A_TENTH = 0.005
"""The default exchange rate of error for points,
error_per_point = ERROR_AT_A_TENTH / (n / 10) for n input points: an RMSE of 0.5% of
the block's scale (1%-trimmed time-weighted mean absolute deviation from the median)
accepted at a tenth of the points (1.4e-5 for an hour of 1 s scans). A rate, not a
count: simple blocks stop well before n / 10 and complex ones go past. Scaled by n, it
keeps about as many points per hour in long blocks as in short ones, but fewer per
hour at a slower sampling rate. Better: choose error_per_point = (the relative RMSE
you'd accept) / (at how many points)."""

DEFAULT_NOISE_FLOOR = 1.05
"""Default noise-floor multiplier: reads RMSE above ``1.05 * σ`` so noisy blocks stop
reliably on the noise floor even when the empirical σ estimate sits a few percent below
the curve's residual RMSE. Pass ``noise_floor=0`` to disable."""

NOISE_MIN_POINTS = 128
"""max_error's warning that it is below the noise needs this many points for the noise
estimate."""

DEFAULT_CODEC_TOLERANCE_RATIO: float = 0.35
"""Default multiplier mapping ``pruned.rmse`` to codec ``absolute_tolerance``."""

DEFAULT_MAX_ERROR_CODEC_FRACTION: float = 0.10
"""Default fraction of ``max_error`` reserved for codec quantization (90/10 split)."""

MAX_AUTO_CODEC_FRACTION: float = 0.50
"""Cap on the fraction of ``max_error`` automatically shifted to the codec (50/50 split)
when the global codec precision floor exceeds ``max_error_codec_fraction * E``."""


def _check_optional_error_per_point(error_per_point: float | None) -> float | None:
    if error_per_point is None:
        return None
    if isinstance(error_per_point, (bool, np.bool_)):
        raise TypeError("error_per_point must be a float, not bool")
    epp = float(error_per_point)
    if not epp >= 0.0:
        raise ValueError("error_per_point must be non-negative (0 to inf)")
    return epp


def _check_optional_max_points(max_points: int | None) -> int | None:
    if max_points is None:
        return None
    if isinstance(max_points, (bool, np.bool_)):
        raise TypeError("max_points must be an int, not bool")
    if not isinstance(max_points, (int, np.integer)):
        raise TypeError(f"max_points must be an int, got {type(max_points).__name__}")
    mp = int(max_points)
    if mp < 0:
        raise ValueError(f"max_points must be non-negative, got {mp}")
    return mp


def _check_optional_max_error(max_error: float | None) -> float | None:
    if max_error is None:
        return None
    if isinstance(max_error, (bool, np.bool_)):
        raise TypeError("max_error must be a float, not bool")
    me = float(max_error)
    if not (np.isfinite(me) and me >= 0.0):
        raise ValueError("max_error must be finite and non-negative")
    return me


def _check_codec_tolerance_ratio(ratio: float) -> float:
    if isinstance(ratio, (bool, np.bool_)):
        raise TypeError("codec_tolerance_ratio must be a float, not bool")
    r = float(ratio)
    if not (np.isfinite(r) and r >= 0.0):
        raise ValueError("codec_tolerance_ratio must be finite and non-negative")
    return r


def _check_max_error_codec_fraction(fraction: float) -> float:
    if isinstance(fraction, (bool, np.bool_)):
        raise TypeError("max_error_codec_fraction must be a float, not bool")
    f = float(fraction)
    if not (np.isfinite(f) and 0.0 <= f < 1.0):
        raise ValueError("max_error_codec_fraction must be finite and in [0, 1)")
    return f


def _emit_prune_warnings(
    n_kept: int,
    noise_val: float,
    n_live: int,
    min_points: int,
    gaps: int,
    intervals: int,
    span: float,
    max_points_met: bool,
    mp: int | None,
    me: float | None,
    pruned_max_error: float = 0.0,
    max_error_exceeded: float | None = None,
    *,
    tag: str | None = None,
    refit: bool = False,
) -> None:
    prefix = f"prune [{tag!r}]" if tag is not None else "prune"
    if not max_points_met:
        why = [f"{gaps} for gaps (non-finite values)"] if gaps else []
        why += [f"{intervals} for include_regular_intervals"] if intervals else []
        warnings.warn(
            f"{prefix}: {n_kept} points kept, over max_points={mp}: the required "
            f"points alone are {min_points} ({', '.join(why)})",
            stacklevel=3,
        )
    if me is not None and span > 0.0 and n_live >= NOISE_MIN_POINTS and me < noise_val:
        warnings.warn(
            f"{prefix}: max_error={me:g} is below the noise (σ ≈ {noise_val:.3g}): "
            "the max_error pass keeps about half the points or more",
            stacklevel=3,
        )
    if me is not None and max_error_exceeded is not None:
        if pruned_max_error > me * (1.0 + 1e-12):
            warnings.warn(
                f"{prefix}: max_error={me:g} not met (end-to-end "
                f"max_error={max_error_exceeded:.6g}, pruned={pruned_max_error:.6g})",
                stacklevel=3,
            )
        elif refit:
            warnings.warn(
                f"{prefix}: refit/codec quantization pushed end-to-end max_error to "
                f"{max_error_exceeded:.6g} (pruned={pruned_max_error:.6g}), "
                f"exceeding max_error={me:g}",
                stacklevel=3,
            )
        else:
            warnings.warn(
                f"{prefix}: codec quantization pushed end-to-end max_error to "
                f"{max_error_exceeded:.6g} (pruned={pruned_max_error:.6g}), "
                f"exceeding max_error={me:g} "
                "(codec precision floor is block_range / "
                "bits_divisor(max_quantize_bits)); "
                "use smaller blocks or a looser max_error",
                stacklevel=3,
            )


def _noise_floor_multiplier(noise_floor: float) -> float:
    """Validate ``noise_floor`` (finite non-negative float, rejecting bool)."""
    if isinstance(noise_floor, (bool, np.bool_)):
        raise TypeError(
            "noise_floor must be a float multiplier (0 to disable), not bool"
        )
    m = float(noise_floor)
    if not (np.isfinite(m) and m >= 0.0):
        raise ValueError("noise_floor must be a finite non-negative number")
    return m


def default_error_per_point(n: int) -> float:
    """error_per_point when none is given, for n input points: ERROR_AT_A_TENTH at a
    tenth of them."""
    return ERROR_AT_A_TENTH / (max(int(n), 1) / 10)


@dataclass(frozen=True, eq=False)
class Pruned:
    """What prune() kept, the errors it leaves, and which of the asks were met."""

    times: np.ndarray
    """The kept points' times, sorted, in the input's dtype."""
    values: np.ndarray
    """Their values: the samples, or with refit=True the refit ones (the first, last,
    minimum and maximum points and the points around gaps keep their samples)."""
    noise: float
    """The input's white-noise σ, estimated (value units): the rmse pass's noise floor;
    0 on irregular archives without a scan cadence."""
    rmse: float
    """The time-weighted RMSE of the kept points' lines against the input's, in value
    units."""
    max_error: float
    """The largest distance, in value, of any input point from the kept points'
    lines."""
    rmse_met: bool
    """The rmse pass kept every point error_per_point asked for: max_points didn't cut
    it."""
    max_error_met: bool
    """No input point strays further than max_error from the kept lines (True without
    max_error)."""
    max_points_met: bool
    """At most max_points were kept: False only when the points around gaps alone exceed
    it."""
    _max_error_limit: float | None = field(default=None, repr=False)
    _has_regular_intervals: bool = field(default=False, repr=False)

    def __len__(self) -> int:
        return len(self.times)

    def codec_tolerance(
        self,
        ratio: float = DEFAULT_CODEC_TOLERANCE_RATIO,
        *,
        max_error: float | None = None,
    ) -> float:
        """Recommended codec ``absolute_tolerance`` from this prune's residual RMSE."""
        r = _check_codec_tolerance_ratio(ratio)
        me = _check_optional_max_error(max_error)
        if self.rmse == 0.0 or r == 0.0 or self._has_regular_intervals:
            return 0.0
        tol = r * self.rmse
        limit = me if me is not None else self._max_error_limit
        if limit is not None:
            tol = min(tol, max(0.0, limit - self.max_error))
        return float(tol)

    def to_series_input(
        self,
        ratio: float = DEFAULT_CODEC_TOLERANCE_RATIO,
        *,
        block_sizes: npt.ArrayLike | None = None,
        max_error: float | None = None,
    ) -> SeriesInput:
        """Converts this pruned series into a ``SeriesInput`` for ``encode_tagged``."""
        tol = self.codec_tolerance(ratio, max_error=max_error)
        return SeriesInput(
            self.values,
            self.times,
            block_sizes=block_sizes,
            absolute_tolerance=tol,
            noise_floor_sigma=0.0,
        )


@dataclass(frozen=True)
class PruneDiagnostics:
    """Per-series diagnostics from pruning inside ``encode_group`` or ``encode_tagged``.

    Attributes:
        kept_count: Number of pruned samples kept for encoding.
        rmse: Time-weighted RMS error left by pruning (physical units).
        pruned_max_error: Largest deviation left by the pruner before encoding
            (physical units).
        noise: Estimated white-noise standard deviation of the series.
        rmse_met: Whether the pruner's RMSE selection fit within ``max_points``.
        max_error_met: Whether the compressed output's end-to-end max interpolation
            error met ``max_error`` (``True`` when unset or exceeded is ``None``).
        max_points_met: Whether ``kept_count <= max_points`` (or ``True`` when unset).
        max_error_exceeded: Measured end-to-end max interpolation error whenever it
            exceeded ``max_error`` (whether due to ``max_points`` relaxation,
            ``refit``, or codec quantization), or ``None`` when within budget or unset.
    """

    kept_count: int
    rmse: float
    pruned_max_error: float
    noise: float
    rmse_met: bool
    max_error_met: bool
    max_points_met: bool
    max_error_exceeded: float | None = None


@dataclass(frozen=True)
class EncodedPrunedGroup:
    """Result of :func:`signewton.prune.encode_group`.

    Attributes:
        group: The compressed block group (``.payload``, block stats, optional tag).
        diagnostics: Pruning and end-to-end error compliance diagnostics.
    """

    group: EncodedGroup
    diagnostics: PruneDiagnostics


@dataclass(frozen=True)
class EncodedPrunedTagged:
    """Result of :func:`signewton.prune.encode_tagged`.

    Attributes:
        group: The multi-series compressed block group.
        diagnostics: Mapping from tag name to :class:`PruneDiagnostics` for pruned
            series (pass-through ``SeriesInput`` tags are omitted).
    """

    group: EncodedGroup
    diagnostics: Mapping[str, PruneDiagnostics]


@dataclass(frozen=True)
class PruneSeriesInput:
    """Input data and per-series pruning + codec pipeline options for
    ``encode_tagged``.
    """

    values: npt.ArrayLike
    times: npt.ArrayLike
    error_per_point: float | None = None
    max_points: int | None = None
    max_error: float | None = None
    refit: bool = False
    noise_floor: float = DEFAULT_NOISE_FLOOR
    include_regular_intervals: IntervalLike | None = None
    codec_tolerance_ratio: float = DEFAULT_CODEC_TOLERANCE_RATIO
    max_error_codec_fraction: float = DEFAULT_MAX_ERROR_CODEC_FRACTION

    def __post_init__(self) -> None:
        if not isinstance(self.refit, (bool, np.bool_)):
            raise TypeError("refit must be a bool")
        if self.refit and self.include_regular_intervals is not None:
            raise ValueError(
                "refit can't be combined with include_regular_intervals: refit values "
                "could stray past an interval's minimum or maximum, which then "
                "wouldn't read back exactly"
            )
        _check_optional_error_per_point(self.error_per_point)
        _check_optional_max_points(self.max_points)
        _check_optional_max_error(self.max_error)
        _noise_floor_multiplier(self.noise_floor)
        _check_codec_tolerance_ratio(self.codec_tolerance_ratio)
        _check_max_error_codec_fraction(self.max_error_codec_fraction)
        iv = self.include_regular_intervals
        if iv is not None:
            if isinstance(iv, (bool, np.bool_)):
                raise TypeError(
                    "include_regular_intervals must be a finite positive number or "
                    "timedelta, not bool"
                )
            if isinstance(iv, (np.timedelta64, datetime.timedelta)):
                step = np.timedelta64(iv)
                if np.datetime_data(step.dtype)[0] in ("Y", "M"):
                    raise ValueError(
                        "include_regular_intervals can't be in months or years: they "
                        "aren't one length"
                    )
                if not step > np.timedelta64(0, "s"):
                    raise ValueError("include_regular_intervals must be positive")
            else:
                if not isinstance(iv, (int, float, np.integer, np.floating)):
                    raise TypeError(
                        "include_regular_intervals must be a finite positive number or "
                        "timedelta"
                    )
                v = float(iv)
                if not (np.isfinite(v) and v > 0.0):
                    raise ValueError(
                        "include_regular_intervals must be finite and positive"
                    )


def _max_error_kernel(
    tau: np.ndarray, y: np.ndarray, keep: np.ndarray, tol: float
) -> np.ndarray:
    """Split every segment of ``keep`` straying further than ``tol`` via Rust farthest
    reach."""
    return _rust.prune_max_error(
        np.ascontiguousarray(tau, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(keep, dtype=np.int64),
        float(tol),
    )


def _trim_aad_scale(
    tau_live: np.ndarray, x_live: np.ndarray, lo: float, hi: float
) -> tuple[float, float]:
    """Return (median, scale) for finite values in ``x_live`` via Rust 1%-trimmed
    AAD."""
    med, scale = _rust.prune_trim_aad_scale(
        np.ascontiguousarray(tau_live, dtype=np.float64),
        np.ascontiguousarray(x_live, dtype=np.float64),
        float(lo),
        float(hi),
    )
    return float(med), float(scale)


def _noise(times: npt.ArrayLike, tau: np.ndarray, y: npt.ArrayLike) -> float:
    """White-noise σ of ``y`` at ``times`` (float offsets ``tau``) via Rust."""
    t = np.asarray(times)
    tau_arr = np.ascontiguousarray(tau, dtype=np.float64)
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    if np.issubdtype(t.dtype, np.datetime64) or np.issubdtype(t.dtype, np.timedelta64):
        t = t.view(np.int64)
    if np.issubdtype(t.dtype, np.signedinteger):
        return float(
            _rust.prune_noise_i64(
                np.ascontiguousarray(t, dtype=np.int64), tau_arr, y_arr
            )
        )
    if np.issubdtype(t.dtype, np.unsignedinteger):
        return float(
            _rust.prune_noise_u64(
                np.ascontiguousarray(t, dtype=np.uint64), tau_arr, y_arr
            )
        )
    return float(
        _rust.prune_noise_f64(np.ascontiguousarray(t, dtype=np.float64), tau_arr, y_arr)
    )


@dataclass(frozen=True, eq=False)
class Ranking:
    """Every point of a series ordered by significance, and the error of keeping each
    count.

    Indices are into the input. The inside of a run of non-finite values (all but its
    first point) is never kept, since a kept non-finite value holds until the next kept
    point: `n` counts the points that can be. Keeping k points keeps the `required`
    ones (first, last, minimum, maximum, the first point of each gap with the finite
    points just before and after it, and with include_regular_intervals the first,
    minimum and maximum of each interval) and the k - len(required) last removed; a
    smaller set is always a subset of a larger one.

    Errors here are time-weighted RMSE of the kept points' lines against the input's,
    relative to the block's scale (1%-trimmed time-weighted mean absolute deviation from
    the median), as the error_per_point rule reads them: `relative_rmse(k)`,
    `relative_error(keep)`. prune() reports them in value units.
    """

    n: int
    gaps: int
    """How many of the required points are there for gaps (beyond first, last, minimum
    and maximum)."""
    intervals: int
    """How many are there for include_regular_intervals (beyond the block's first, last,
    minimum and maximum; a point that is both counts here, not in gaps)."""
    _required: np.ndarray = field(
        repr=False
    )  # indices into the keepable points, as are the next two
    _removed: np.ndarray = field(repr=False)
    _sq_error: np.ndarray = field(
        repr=False
    )  # [r]: mean squared error after r removals, in _work_scale² units
    _tau: np.ndarray = field(repr=False)  # empty when no removal costs anything
    _y: np.ndarray = field(
        repr=False
    )  # centered and divided by _work_scale; non-finite as is
    _live: np.ndarray = field(repr=False)  # the keepable points' indices into the input
    _span: float = field(repr=False)  # the block's normalization scale (trim_aad_1%)
    _noise: float = field(
        default=0.0, repr=False
    )  # the white-noise σ, relative to _span
    _size: int = field(
        default=0, repr=False
    )  # the input's length, for the default error_per_point
    _offset: float = field(
        default=0.0, repr=False
    )  # origin subtracted before dividing by _work_scale
    _work_scale: float = field(
        default=0.0, repr=False
    )  # internal kernel scale (>= _span; caps |_y| <= 1e100)

    @property
    def noise(self) -> float:
        """The input's white-noise σ, estimated in value units by signewton.codec's
        shared Rust noise estimator (12th-order differences with whiteness gating on
        regular cadences; 2nd divided differences with 90%-cadence and whiteness gating
        on irregular times; 0 for short series under 128 regular / 256 irregular points
        or irregular archives without a cadence)."""
        return self._noise * self._span

    @property
    def min_points(self) -> int:
        return len(self._required)

    @property
    def required(self) -> np.ndarray:
        """Indices always kept, sorted."""
        return np.asarray(self._live[self._required])

    @property
    def removed(self) -> np.ndarray:
        """The other keepable indices in removal order: least significant first."""
        return np.asarray(self._live[self._removed])

    @overload
    def relative_rmse(self, k: None = None) -> np.ndarray: ...

    @overload
    def relative_rmse(self, k: int) -> float: ...

    def relative_rmse(self, k: int | None = None) -> float | np.ndarray:
        """Relative RMSE of keeping k points (min_points <= k <= n), or of every count
        as an array indexed by k (nan below min_points)."""
        ratio = self._work_scale / self._span if self._span > 0.0 else 1.0
        if k is not None:
            return (
                float(np.sqrt(max(float(self._sq_error[self.n - self._clip(k)]), 0.0)))
                * ratio
            )
        e = np.sqrt(np.maximum(self._sq_error, 0.0)) * ratio
        out = np.full(self.n + 1, np.nan)
        out[self.min_points :] = e[::-1]
        return out

    def top(self, k: int) -> np.ndarray:
        """Sorted indices of the k most significant points (k is clipped to
        [min_points, n])."""
        return np.asarray(self._live[self._top(k)])

    def count(
        self,
        error_per_point: float | None = None,
        noise_floor: float = DEFAULT_NOISE_FLOOR,
    ) -> int:
        """The first count k where the relative RMSE falls below error_per_point times
        the points added beyond the required ones: where the error left and the points
        spent, at that exchange rate, meet. More points for a complex block, fewer for a
        simple one, sublinearly; a fixed rate hardly depends on the sampling rate
        (report/prune.html, "amortized"). At 0 points are free: every point (n); at inf
        none is worth its price: the required points alone (min_points). None:
        default_error_per_point of the input's length.

        noise_floor: finite non-negative multiplier (default ``DEFAULT_NOISE_FLOOR`` =
        1.05; 0.0 disables the floor). Reads the RMSE as √(e² - (m·σ)²), σ the estimated
        white noise (`noise`), so points that only trace the noise aren't bought. Once
        the stopping count is found, count() rewinds to the earliest count up to it that
        achieves the minimum raw RMSE (strictly lossless and monotone in
        ``error_per_point``)."""
        if error_per_point is None:
            epp = default_error_per_point(self._size)
        else:
            if isinstance(error_per_point, (bool, np.bool_)):
                raise TypeError("error_per_point must be a float, not bool")
            epp = float(error_per_point)
        if not epp >= 0.0:
            raise ValueError("error_per_point must be non-negative (0 to inf)")
        mult = _noise_floor_multiplier(noise_floor)
        e_raw = self.relative_rmse()[self.min_points :]
        floor = mult * self._noise
        if floor > 0.0:
            above = e_raw > floor
            ratio = np.where(above, floor / np.where(above, e_raw, 1.0), 1.0)
            e = np.where(
                above, e_raw * np.sqrt(np.maximum(1.0 - ratio * ratio, 0.0)), 0.0
            )
        else:
            e = e_raw
        ok = np.flatnonzero(e < epp * np.arange(1, len(e) + 1))
        if not len(ok):
            return self.n
        idx = int(ok[0])
        if idx > 0:
            idx = int(np.argmin(e_raw[: idx + 1]))
        return self.min_points + idx

    def refine(self, keep: npt.ArrayLike, passes: int = 2) -> np.ndarray:
        """keep (sorted indices of at least the required points) with each other point
        moved to where it fits best between its neighbours, `passes` times over: about
        10-30% lower error, no longer nested. O(n) per pass."""
        return np.asarray(self._live[self._refine(self._local(keep), passes)])

    def relative_error(self, keep: npt.ArrayLike) -> float:
        """Relative time-weighted RMSE of any sorted subset that includes the required
        points."""
        return self.errors(keep)[0]

    def errors(
        self, keep: npt.ArrayLike, values: np.ndarray | None = None
    ) -> tuple[float, float]:
        """(time-weighted RMSE, largest deviation of any point) of the kept points'
        lines, at `values` (from refit()) or their samples, relative to the block's
        scale (1%-trimmed time-weighted mean absolute deviation from the median)."""
        local = np.ascontiguousarray(self._local(keep), dtype=np.int64)
        if not len(self._tau):
            return 0.0, 0.0
        vals = (
            np.ascontiguousarray(self._y[local], dtype=np.float64)
            if values is None
            else np.ascontiguousarray(values, dtype=np.float64)
        )
        sq, worst = _rust.prune_errors(
            np.ascontiguousarray(self._tau, dtype=np.float64),
            np.ascontiguousarray(self._y, dtype=np.float64),
            local,
            vals,
        )
        ratio = self._work_scale / self._span if self._span > 0.0 else 1.0
        return float(np.sqrt(max(sq, 0.0))) * ratio, float(worst) * ratio

    def select(
        self,
        error_per_point: float | None = None,
        max_points: int | None = None,
        max_error: float | None = None,
        noise_floor: float = DEFAULT_NOISE_FLOOR,
    ) -> tuple[np.ndarray, bool]:
        """(the sorted indices prune() keeps, whether the rmse pass kept all it asked
        for)."""
        keep, rmse_met = self._select(
            error_per_point, max_points, max_error, noise_floor
        )
        return np.asarray(self._live[keep]), rmse_met

    def refit(self, keep: npt.ArrayLike) -> np.ndarray:
        """Values (centered at the block's median, relative to the block's scale) at the
        kept points whose lines fit the input best in time-weighted L2, the required
        points keeping their samples. O(n)."""
        local = np.ascontiguousarray(self._local(keep), dtype=np.int64)
        if not len(self._tau):
            return np.asarray(self._y[local])
        fixed = np.zeros(self.n, np.bool_)
        fixed[self._required] = True
        return _rust.prune_refit(
            np.ascontiguousarray(self._tau, dtype=np.float64),
            np.ascontiguousarray(self._y, dtype=np.float64),
            local,
            fixed,
        )

    # the same in indices into the keepable points

    def _local(self, keep: npt.ArrayLike) -> np.ndarray:
        return np.asarray(np.searchsorted(self._live, np.asarray(keep, np.int64)))

    def _clip(self, k: int) -> int:
        return int(min(max(int(k), self.min_points), self.n))

    def _top(self, k: int) -> np.ndarray:
        mask = np.ones(self.n, bool)
        mask[self._removed[: self.n - self._clip(k)]] = False
        return np.flatnonzero(mask)

    def _refine(self, keep: npt.ArrayLike, passes: int = 2) -> np.ndarray:
        out = np.ascontiguousarray(keep, dtype=np.int64)
        if len(self._tau):
            fixed = np.zeros(self.n, np.bool_)
            fixed[self._required] = True
            return _rust.prune_refine(
                np.ascontiguousarray(self._tau, dtype=np.float64),
                np.ascontiguousarray(self._y, dtype=np.float64),
                out,
                fixed,
                int(passes),
            )
        return out

    def _select(
        self,
        error_per_point: float | None,
        max_points: int | None,
        max_error: float | None,
        noise_floor: float = DEFAULT_NOISE_FLOOR,
    ) -> tuple[np.ndarray, bool]:
        if max_points is None:
            cap = self.n
        else:
            if isinstance(max_points, (bool, np.bool_)):
                raise TypeError("max_points must be an int, not bool")
            cap = int(max_points)
        if max_error is not None:
            if isinstance(max_error, (bool, np.bool_)):
                raise TypeError("max_error must be a float, not bool")
            me = float(max_error)
            if not (np.isfinite(me) and me >= 0.0):
                raise ValueError("max_error must be finite and non-negative")
        else:
            me = None
        wanted = self.count(error_per_point, noise_floor)
        if (
            self.min_points > cap
        ):  # the gaps alone exceed it: they win, and nothing is added
            return self._required, wanted == self.min_points
        k = min(wanted, cap)
        if me is None or not len(self._tau):
            return self._refine(self._top(k)), k == wanted
        tol = me / self._work_scale

        def build(k_pts: int) -> np.ndarray:
            return _max_error_kernel(
                self._tau, self._y, self._refine(self._top(k_pts)), tol
            )

        # 1. can max_error be met within the cap at all, from the required points alone?
        keep = build(self.min_points)
        if len(keep) > cap:
            return self._relax(tol, cap), wanted == self.min_points
        # 2. it can: the rmse pass takes the rest, least significant points giving way
        full = build(k)
        if len(full) <= cap:
            return full, k == wanted
        lo, hi = self.min_points, k
        while hi - lo > 1:
            mid = (lo + hi) // 2
            mid_keep = build(mid)
            if len(mid_keep) <= cap:
                lo, keep = mid, mid_keep
            else:
                hi = mid
        return keep, False

    def _relax(self, tol: float, cap: int) -> np.ndarray:
        """The max_error pass from the required points at about the smallest tolerance
        above tol that fits in cap points (a bisection to 0.1%; its count isn't quite
        monotone in the tolerance): about the tightest bound on every point's error the
        cap allows."""
        base = np.ascontiguousarray(self._required, dtype=np.int64)
        tau = np.ascontiguousarray(self._tau, dtype=np.float64)
        y = np.ascontiguousarray(self._y, dtype=np.float64)
        hi = _rust.prune_errors(tau, y, base, y[base])[1]
        best = base
        lo = tol if tol > 0 else hi * 1e-12
        while hi > lo * 1.001:
            mid = float(np.sqrt(lo * hi))
            keep = _max_error_kernel(tau, y, base, mid)
            if len(keep) <= cap:
                hi, best = mid, keep
            else:
                lo = mid
        return best


def _prepare_times_and_interval(
    t: np.ndarray,
    include_regular_intervals: IntervalLike | None,
) -> tuple[Literal["i64", "u64", "f64"], np.ndarray, int | None, float | None]:
    """Convert ``t`` and ``include_regular_intervals`` into Rust axis kind, array, and
    interval."""
    if t.dtype.kind in "mM":
        iv_int: int | None = None
        if include_regular_intervals is not None:
            if not isinstance(
                include_regular_intervals, (np.timedelta64, datetime.timedelta)
            ):
                raise TypeError(
                    "include_regular_intervals must be a timedelta64 for datetime64 "
                    "or timedelta64 times"
                )
            step = np.timedelta64(include_regular_intervals)
            s_unit = np.datetime_data(step.dtype)[0]
            if s_unit in ("Y", "M"):
                raise ValueError(
                    "include_regular_intervals can't be in months or years: they "
                    "aren't one length"
                )
            if not step > np.timedelta64(0, "s"):
                raise ValueError("include_regular_intervals must be positive")
            t_unit = np.datetime_data(t.dtype)[0]
            if t_unit == "":
                iv_int = int(step.view(np.int64))
                return "i64", np.ascontiguousarray(t.view(np.int64)), iv_int, None
            common_unit = np.datetime_data(
                np.result_type(np.dtype(f"m8[{t_unit}]"), step.dtype)
            )[0]
            if common_unit != t_unit:
                t = t.astype(f"{t.dtype.kind}8[{common_unit}]")
                t_unit = common_unit
            iv_int = int(step.astype(f"m8[{t_unit}]").view(np.int64))
        return (
            "i64",
            np.ascontiguousarray(t.view(np.int64), dtype=np.int64),
            iv_int,
            None,
        )

    if isinstance(include_regular_intervals, (np.timedelta64, datetime.timedelta)):
        raise TypeError(
            "include_regular_intervals must be a number, in the times' units, for "
            "numeric times"
        )
    iv_float_arg: float | None = None
    iv_int_arg: int | None = None
    iv_exact: int | None = None
    if include_regular_intervals is not None:
        if isinstance(include_regular_intervals, (bool, np.bool_)):
            raise TypeError(
                "include_regular_intervals must be a finite positive number, not bool"
            )
        iv_val = float(include_regular_intervals)
        if not (np.isfinite(iv_val) and iv_val > 0.0):
            raise ValueError("include_regular_intervals must be finite and positive")
        iv_float_arg = iv_val
        if isinstance(include_regular_intervals, (int, np.integer)):
            iv_exact = int(include_regular_intervals)
        elif iv_val.is_integer():
            iv_exact = int(iv_val)

    if np.issubdtype(t.dtype, np.signedinteger):
        if iv_exact is not None and -(1 << 63) <= iv_exact < (1 << 63):
            iv_int_arg = iv_exact
            iv_float_arg = None
        return (
            "i64",
            np.ascontiguousarray(t, dtype=np.int64),
            iv_int_arg,
            iv_float_arg,
        )
    if np.issubdtype(t.dtype, np.unsignedinteger):
        if iv_exact is not None and 0 <= iv_exact < (1 << 63):
            iv_int_arg = iv_exact
            iv_float_arg = None
        return (
            "u64",
            np.ascontiguousarray(t, dtype=np.uint64),
            iv_int_arg,
            iv_float_arg,
        )
    return (
        "f64",
        np.ascontiguousarray(t, dtype=np.float64),
        None,
        iv_float_arg,
    )


def rank(
    times: npt.ArrayLike,
    values: npt.ArrayLike,
    include_regular_intervals: IntervalLike | None = None,
) -> Ranking:
    """Rank the points (times[i], values[i]) of a series read as straight lines between
    them.

    times: non-decreasing, datetime64 or numbers (repeated times are allowed: a vertical
    step).
    values: floats, same length. A run of non-finite values is a gap: its first point
    and the finite points around it are kept, and a kept non-finite value holds until
    the next kept point.
    include_regular_intervals: also require the first, minimum and maximum of each
    interval of this length (prune()).
    """
    x = np.ascontiguousarray(values, dtype=np.float64)
    t = np.asarray(times)
    if x.ndim != 1 or t.shape != (len(x),):
        raise ValueError("times and values must be 1-D arrays of the same length")
    kind, t_arr, iv_int, iv_float = _prepare_times_and_interval(
        t, include_regular_intervals
    )
    if kind == "i64":
        res = _rust.prune_rank_i64(t_arr, x, iv_int, iv_float)
    elif kind == "u64":
        res = _rust.prune_rank_u64(t_arr, x, iv_int, iv_float)
    else:
        res = _rust.prune_rank_f64(t_arr, x, iv_int, iv_float)
    (
        n_live,
        gaps,
        intervals,
        required,
        removed,
        sq_error,
        tau,
        y,
        live,
        span,
        noise_rel,
        size,
        offset,
        work_scale,
    ) = res
    return Ranking(
        n_live,
        gaps,
        intervals,
        required,
        removed,
        sq_error,
        tau,
        y,
        live,
        float(span),
        float(noise_rel),
        int(size),
        float(offset),
        float(work_scale),
    )


def prune(
    times: npt.ArrayLike,
    values: npt.ArrayLike,
    error_per_point: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    refit: bool = False,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    include_regular_intervals: IntervalLike | None = None,
) -> Pruned:
    """The points to keep of a series read as straight lines between them: a Pruned with
    their times and values, the RMS and largest error they leave, and which of the asks
    were met.

    Two passes choose them. The rmse pass ranks every point by how much it lowers the
    time-weighted RMSE and keeps as many as error_per_point asks for, above the noise
    floor; the max_error pass then adds points wherever a kept line strays further than
    max_error from the input.

    error_per_point: the rmse pass keeps the first count where the time-weighted RMSE
        left, relative to the block's scale (1%-trimmed time-weighted mean absolute
        deviation from the median), falls below this many times the points added: an
        exchange rate, best chosen as (the relative RMSE you'd accept) / (at how many
        points), e.g. 0.01 / 360 for 1% of scale at 360 points. A rate, not a count: a
        simple block stops sooner, a complex one goes on (cap it with max_points). 0
        keeps every point (with max_points: the best max_points); inf none beyond the
        required ones (with max_error: the max_error pass alone). None (the default):
        ERROR_AT_A_TENTH / (len(values) / 10), 0.5% of the block's scale at a tenth of
        the points; scaled by the length, it keeps about the same density in long blocks
        as in short ones, but fewer points per hour at a slower sampling rate.
    noise_floor: finite non-negative multiplier (default ``DEFAULT_NOISE_FLOOR`` = 1.05;
        0.0 disables the floor). The rmse pass reads its RMSE above the input's white
        noise, √(rmse² - (m·σ)²) with σ estimated by signewton.codec's shared
        noise-floor estimator (`noise` of the result), so it doesn't keep points that
        only trace the noise: a quiet block of noise keeps about a tenth as many. Smooth
        and quantized signals hardly change (σ is about 0). Only on raw scans: σ is 0
        (no floor) unless at least 90% of intervals follow one scan cadence
        (0.5×–1.5× the median scan interval), so a swinging-door or deadband archive,
        whose points look like noise but aren't, is left alone; pass 0 for an archive
        on a regular grid (an interpolated or resampled one) or other already-compressed
        input. Narrow spikes on the noise are cheap in a time-weighted RMSE either way:
        max_error (a few σ) keeps them.
    max_points: a hard cap on the points kept (at least 4: the first, last, minimum and
        maximum).
    max_error: no input point strays further than this, in value units, from the kept
        lines: each line that strays further is split by farthest reach (from each kept
        point, the line to the farthest point it can reach within max_error; 4% more
        points than the fewest on slow process data). If that exceeds max_points, the
        rmse pass gives way, least significant points first, while max_error still
        holds; if max_error can't be met within max_points even without the rmse pass,
        it is relaxed to the smallest bound the cap allows (`max_error` of the result is
        bound reached). A max_error below the noise's σ keeps about half the points or
        more, and warns. signewton/prune/README.md, "How the guards work", has the
        details and their costs.
    refit: experimental: instead of the samples, values at the kept times that fit the
        input best in time-weighted L2 (lower RMSE, mostly on smooth or step-like
        signals); the first, last, minimum and maximum points and the points around gaps
        keep their samples. max_error isn't checked again: `max_error_met` says whether
        it still holds. Not with include_regular_intervals.
    include_regular_intervals: also keep the first point and the minimum and maximum of
        each interval of this length (a timedelta64 for datetime64 times, a number in
        the times' units otherwise), aligned to multiples of it from 0 (the Unix epoch
        for datetime64): np.timedelta64(1, "h") keeps each clock hour's first, minimum
        and maximum (UTC), so they can be read back exactly from the kept points. Like
        the block's own required points, they cost nothing in the rmse pass's exchange
        rate, and they are kept past max_points if need be (with a warning). Not with
        refit: it keeps these points' samples but its other values can stray past them
        (as they can past the block's own range), so the minimum and maximum wouldn't
        read back exactly.

    The first, last, minimum and maximum points are always kept. A run of non-finite
    values (a gap) keeps its first point and the finite points just before and after it,
    past max_points if need be (with a warning, and `max_points_met` False); a kept
    non-finite value holds until the next kept point.
    """
    if refit and include_regular_intervals is not None:
        raise ValueError(
            "refit can't be combined with include_regular_intervals: refit values "
            "could stray past an interval's minimum or maximum, which then wouldn't "
            "read back exactly"
        )
    t = np.asarray(times)
    x = np.ascontiguousarray(values, dtype=np.float64)
    if x.ndim != 1 or t.shape != (len(x),):
        raise ValueError("times and values must be 1-D arrays of the same length")

    epp = _check_optional_error_per_point(error_per_point)
    mp = _check_optional_max_points(max_points)
    if mp is not None and mp < min(4, len(x)):
        raise ValueError(
            "max_points must be at least 4 (the first, last, minimum and maximum "
            "points)"
        )
    me = _check_optional_max_error(max_error)

    mult = _noise_floor_multiplier(noise_floor)
    kind, t_arr, iv_int, iv_float = _prepare_times_and_interval(
        t, include_regular_intervals
    )
    if kind == "i64":
        res = _rust.prune_i64(
            t_arr, x, epp, mp, me, bool(refit), mult, iv_int, iv_float
        )
    elif kind == "u64":
        res = _rust.prune_u64(
            t_arr, x, epp, mp, me, bool(refit), mult, iv_int, iv_float
        )
    else:
        res = _rust.prune_f64(
            t_arr, x, epp, mp, me, bool(refit), mult, iv_int, iv_float
        )
    (
        idx,
        out,
        noise_val,
        rmse,
        worst,
        rmse_met,
        max_error_met,
        max_points_met,
        gaps,
        intervals,
        min_points,
        span,
        n_live,
    ) = res

    _emit_prune_warnings(
        len(idx),
        float(noise_val),
        int(n_live),
        int(min_points),
        int(gaps),
        int(intervals),
        float(span),
        bool(max_points_met),
        mp,
        me,
    )
    return Pruned(
        t[idx],
        out,
        float(noise_val),
        float(rmse),
        float(worst),
        bool(rmse_met),
        bool(max_error_met),
        bool(max_points_met),
        _max_error_limit=me,
        _has_regular_intervals=include_regular_intervals is not None,
    )


def _interval_ticks(
    t_raw: np.ndarray,
    include_regular_intervals: IntervalLike | None,
    unit_code: int,
) -> int | None:
    if include_regular_intervals is None:
        return None
    if t_raw.dtype.kind == "M":
        if not isinstance(
            include_regular_intervals, (np.timedelta64, datetime.timedelta)
        ):
            raise TypeError(
                "include_regular_intervals must be a timedelta64 for datetime64 "
                "or timedelta64 times"
            )
        return _sizing._to_pos_duration_ticks(
            include_regular_intervals, unit_code, "include_regular_intervals"
        )
    if isinstance(include_regular_intervals, (np.timedelta64, datetime.timedelta)):
        raise TypeError(
            "include_regular_intervals must be a number, in the times' units, "
            "for numeric times"
        )
    if isinstance(include_regular_intervals, (bool, np.bool_)):
        raise TypeError(
            "include_regular_intervals must be a finite positive number, not bool"
        )
    if isinstance(include_regular_intervals, (int, np.integer)):
        return _sizing._to_pos_duration_ticks(
            int(include_regular_intervals), unit_code, "include_regular_intervals"
        )
    if not isinstance(include_regular_intervals, (float, np.floating)):
        raise TypeError(
            "include_regular_intervals must be a positive whole number of ticks"
        )
    val = float(include_regular_intervals)
    if np.isfinite(val) and val > 0.0 and val.is_integer():
        return _sizing._to_pos_duration_ticks(
            int(val), unit_code, "include_regular_intervals"
        )
    raise ValueError(
        "include_regular_intervals must be a positive whole number of ticks, "
        f"got {include_regular_intervals!r}"
    )


def _resolve_block_sizing(
    block_sizing: int | TimeBlockSizing,
    unit_code: int,
) -> tuple[int | None, int, np.ndarray | None, int]:
    if isinstance(block_sizing, TimeBlockSizing):
        durations = np.array(
            sorted(
                {
                    _sizing._to_pos_duration_ticks(d, unit_code, "preferred_durations")
                    for d in block_sizing.preferred_durations
                }
            ),
            dtype=np.int64,
        )
        return (
            None,
            int(block_sizing.preferred_size),
            durations,
            int(block_sizing.max_block_len),
        )
    _args.fixed_sizes(0, block_sizing)
    return int(block_sizing), 0, None, _format.MAX_BLOCK_LEN


def encode_group(
    times: npt.ArrayLike,
    values: npt.ArrayLike,
    *,
    block_len: int | None = None,
    block_sizing: int | TimeBlockSizing = DEFAULT_TIME_BLOCK_SIZING,
    params: Params = DEFAULT_PARAMS,
    time_unit: TimeUnit | None = None,
    tag: str | None = None,
    effort: int = DEFAULT_EFFORT,
    error_per_point: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    refit: bool = False,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    include_regular_intervals: IntervalLike | None = None,
    codec_tolerance_ratio: float = DEFAULT_CODEC_TOLERANCE_RATIO,
    max_error_codec_fraction: float = DEFAULT_MAX_ERROR_CODEC_FRACTION,
) -> EncodedPrunedGroup:
    """Prunes ``(times, values)`` and encodes the kept points into one compressed block
    group in a single GIL-detached Rust call.

    Sets ``noise_floor_sigma=0.0`` on the codec (requiring ``params.time_error == 0.0``)
    and uses ``0.35 * pruned.rmse`` as ``absolute_tolerance`` (0 when ``rmse == 0`` or
    ``include_regular_intervals`` is set), and splits ``max_error=E`` 90/10 between
    pruner and codec (shifting up to 50/50 automatically when the global codec precision
    floor ``range / bits_divisor(max_quantize_bits)`` exceeds ``0.1 * E``). Sets
    ``diagnostics.max_error_met`` / ``diagnostics.max_error_exceeded`` and emits a
    ``UserWarning`` if end-to-end max error exceeds ``max_error`` (due to relaxation,
    ``refit``, or the codec precision floor).
    """
    if not isinstance(refit, (bool, np.bool_)):
        raise TypeError("refit must be a bool")
    if refit and include_regular_intervals is not None:
        raise ValueError(
            "refit can't be combined with include_regular_intervals: refit values "
            "could stray past an interval's minimum or maximum, which then wouldn't "
            "read back exactly"
        )
    if block_len is not None:
        if block_sizing is not DEFAULT_TIME_BLOCK_SIZING:
            raise ValueError("specify either block_len or block_sizing, not both")
        _args.fixed_sizes(0, block_len)
        effective_sizing: int | TimeBlockSizing = int(block_len)
    else:
        effective_sizing = block_sizing

    if params.time_error != 0.0:
        raise ValueError("time_error must be 0 when pruning")
    if times is None:
        raise ValueError("times is required")
    x = _args.as_series(values, allow_empty=True)
    t_raw = np.asarray(times)
    ticks, unit_code = _args.series_ticks(times, time_unit, x.shape[0])
    assert ticks is not None

    epp = _check_optional_error_per_point(error_per_point)
    mp = _check_optional_max_points(max_points)
    if mp is not None and mp < min(4, len(x)):
        raise ValueError(
            "max_points must be at least 4 (the first, last, minimum and maximum "
            "points)"
        )
    me = _check_optional_max_error(max_error)
    mult = _noise_floor_multiplier(noise_floor)
    ratio = _check_codec_tolerance_ratio(codec_tolerance_ratio)
    frac = _check_max_error_codec_fraction(max_error_codec_fraction)
    iv_ticks = _interval_ticks(t_raw, include_regular_intervals, unit_code)
    fixed_bl, pref_size, pref_durs, max_bl = _resolve_block_sizing(
        effective_sizing, unit_code
    )
    eff = check_effort(effort)
    min_bits, max_bits, orders_mask, _, target_bits, grids = _group.kernel_args(params)

    (
        (payload, block_min, block_max, block_mean, starts),
        (
            noise_val,
            n_kept,
            n_live,
            min_points,
            gaps,
            intervals,
            span,
            pruned_rmse,
            pruned_max_error,
            rmse_met,
            e2e_max_error_met,
            max_points_met,
            max_error_exceeded,
        ),
    ) = _rust.prune_encode_group(
        np.ascontiguousarray(ticks, np.int64),
        x,
        unit_code,
        fixed_bl,
        pref_size,
        pref_durs,
        max_bl,
        float(params.time_error),
        min_bits,
        max_bits,
        orders_mask,
        target_bits,
        grids,
        eff,
        tag,
        epp,
        mp,
        me,
        bool(refit),
        mult,
        iv_ticks,
        ratio,
        frac,
    )
    _emit_prune_warnings(
        n_kept,
        noise_val,
        n_live,
        min_points,
        gaps,
        intervals,
        span,
        max_points_met,
        mp,
        me,
        pruned_max_error,
        max_error_exceeded,
        tag=tag,
        refit=bool(refit),
    )
    start_times = None if starts is None else starts.view(_group.time_dtype(unit_code))
    if tag is None:
        encoded = EncodedGroup(payload, block_min, block_max, block_mean, start_times)
    else:
        counts = np.array([block_min.shape[0]], np.int64)
        encoded = EncodedGroup(
            payload, block_min, block_max, block_mean, start_times, (tag,), counts
        )
    diagnostics = PruneDiagnostics(
        kept_count=int(n_kept),
        rmse=float(pruned_rmse),
        pruned_max_error=float(pruned_max_error),
        noise=float(noise_val),
        rmse_met=bool(rmse_met),
        max_error_met=bool(e2e_max_error_met),
        max_points_met=bool(max_points_met),
        max_error_exceeded=(
            None if max_error_exceeded is None else float(max_error_exceeded)
        ),
    )
    return EncodedPrunedGroup(group=encoded, diagnostics=diagnostics)


def encode_tagged(
    series: Mapping[str, PruneSeriesInput | SeriesInput],
    params: Params = DEFAULT_PARAMS,
    *,
    block_sizing: int | TimeBlockSizing = DEFAULT_TIME_BLOCK_SIZING,
    time_unit: TimeUnit | None = None,
    effort: int = DEFAULT_EFFORT,
    order: Literal["shape", "tag", "input"] = "shape",
) -> EncodedPrunedTagged:
    """Prunes (where ``PruneSeriesInput`` is given) and encodes multiple tagged series
    into one block group in a single GIL-detached Rust call.

    Accepts both ``PruneSeriesInput`` (pruned with ``noise_floor_sigma=0.0`` and 90/10
    ``max_error`` splitting, automatically shifted up to 50/50 for the codec precision
    floor; requires ``params.time_error == 0.0`` when any series is pruned) and
    pass-through ``SeriesInput``. Populates ``diagnostics[tag]`` for each pruned
    series and warns (naming the tag) if end-to-end max error exceeds ``max_error``.
    """
    if not isinstance(block_sizing, TimeBlockSizing):
        _args.fixed_sizes(0, block_sizing)
    tags = list(series)
    if not tags:
        raise ValueError("a tagged block group holds 1 to 65535 series, got 0")
    if params.time_error != 0.0 and any(
        isinstance(series[tag], PruneSeriesInput) for tag in tags
    ):
        raise ValueError("time_error must be 0 when pruning")

    eff = check_effort(effort)
    arrays: list[np.ndarray] = []
    ticks_list: list[np.ndarray] = []
    sample_counts: list[int] = []
    explicit_blocks: list[np.ndarray] = []
    explicit_counts: list[int] = []
    should_prune: list[bool] = []
    raw_tolerances: list[float] = []
    raw_noise_factors: list[float] = []
    epps: list[float | None] = []
    mps: list[int | None] = []
    mes: list[float | None] = []
    refits: list[bool] = []
    prune_nfs: list[float] = []
    iv_ticks_list: list[int | None] = []
    ratios: list[float] = []
    fracs: list[float] = []

    unit_code: int | None = None
    for tag in tags:
        item = series[tag]
        if not isinstance(item, (PruneSeriesInput, SeriesInput)):
            raise TypeError(
                f"series[{tag!r}] must be a PruneSeriesInput or SeriesInput, "
                f"got {type(item).__name__}"
            )
        if item.times is None:
            raise ValueError(f"series {tag!r}: times is required for encode_tagged")
        arr = _args.as_series(item.values, allow_empty=True)
        t_raw = np.asarray(item.times)
        ticks, code = _args.series_ticks(item.times, time_unit, arr.shape[0])
        assert ticks is not None
        if unit_code is not None and code != unit_code:
            raise ValueError("all series must have times of the same unit")
        unit_code = code

        arrays.append(arr)
        ticks_list.append(ticks)
        sample_counts.append(arr.shape[0])

        if isinstance(item, PruneSeriesInput):
            if item.max_points is not None and item.max_points < min(4, arr.shape[0]):
                raise ValueError(
                    "max_points must be at least 4 (the first, last, minimum and "
                    "maximum points)"
                )
            iv_ticks = _interval_ticks(t_raw, item.include_regular_intervals, code)
            should_prune.append(True)
            explicit_counts.append(-1)
            raw_tolerances.append(0.0)
            raw_noise_factors.append(-1.0)
            epps.append(_check_optional_error_per_point(item.error_per_point))
            mps.append(_check_optional_max_points(item.max_points))
            mes.append(_check_optional_max_error(item.max_error))
            refits.append(bool(item.refit))
            prune_nfs.append(_noise_floor_multiplier(item.noise_floor))
            iv_ticks_list.append(iv_ticks)
            ratios.append(_check_codec_tolerance_ratio(item.codec_tolerance_ratio))
            fracs.append(_check_max_error_codec_fraction(item.max_error_codec_fraction))
        else:
            should_prune.append(False)
            if item.block_sizes is not None:
                sizes = _args.as_block_sizes(item.block_sizes)
                if int(sizes.sum()) != arr.shape[0]:
                    raise ValueError(
                        f"series {tag!r}: block_sizes don't add up to its samples"
                    )
                explicit_blocks.append(sizes)
                explicit_counts.append(int(sizes.shape[0]))
            else:
                explicit_counts.append(-1)
            raw_tolerances.append(float(item.absolute_tolerance))
            raw_noise_factors.append(
                -1.0
                if item.noise_floor_sigma is None
                else float(item.noise_floor_sigma)
            )
            epps.append(None)
            mps.append(None)
            mes.append(None)
            refits.append(False)
            prune_nfs.append(DEFAULT_NOISE_FLOOR)
            iv_ticks_list.append(None)
            ratios.append(DEFAULT_CODEC_TOLERANCE_RATIO)
            fracs.append(DEFAULT_MAX_ERROR_CODEC_FRACTION)

    resolved_unit = unit_code or 0
    fixed_bl, pref_size, pref_durs, max_bl = _resolve_block_sizing(
        block_sizing, resolved_unit
    )
    flat_explicit = (
        np.ascontiguousarray(np.concatenate(explicit_blocks), np.int64)
        if explicit_blocks
        else np.empty(0, np.int64)
    )
    (
        (payload, block_min, block_max, block_mean, starts),
        stored_order,
        stored_counts,
        diags,
    ) = _rust.prune_encode_tagged(
        tags,
        np.ascontiguousarray(np.concatenate(arrays), np.float64),
        np.ascontiguousarray(np.concatenate(ticks_list), np.int64),
        np.array(sample_counts, np.int64),
        flat_explicit,
        np.array(explicit_counts, np.int64),
        should_prune,
        resolved_unit,
        fixed_bl,
        pref_size,
        pref_durs,
        max_bl,
        float(params.time_error),
        *_group.kernel_args(params),
        eff,
        order,
        np.array(raw_tolerances, np.float64),
        np.array(raw_noise_factors, np.float64),
        epps,
        mps,
        mes,
        refits,
        np.array(prune_nfs, np.float64),
        iv_ticks_list,
        np.array(ratios, np.float64),
        np.array(fracs, np.float64),
    )

    diag_map: dict[str, PruneDiagnostics] = {}
    for idx, diag in enumerate(diags):
        if diag is not None:
            (
                noise_val,
                n_kept,
                n_live,
                min_points,
                gaps,
                intervals,
                span,
                pruned_rmse,
                pruned_max_error,
                rmse_met,
                e2e_max_error_met,
                max_points_met,
                max_error_exceeded,
            ) = diag
            _emit_prune_warnings(
                n_kept,
                noise_val,
                n_live,
                min_points,
                gaps,
                intervals,
                span,
                max_points_met,
                mps[idx],
                mes[idx],
                pruned_max_error,
                max_error_exceeded,
                tag=tags[idx],
                refit=refits[idx],
            )
            diag_map[tags[idx]] = PruneDiagnostics(
                kept_count=int(n_kept),
                rmse=float(pruned_rmse),
                pruned_max_error=float(pruned_max_error),
                noise=float(noise_val),
                rmse_met=bool(rmse_met),
                max_error_met=bool(e2e_max_error_met),
                max_points_met=bool(max_points_met),
                max_error_exceeded=(
                    None if max_error_exceeded is None else float(max_error_exceeded)
                ),
            )

    start_times = (
        None if starts is None else starts.view(_group.time_dtype(resolved_unit))
    )
    stored_list = stored_order.tolist()
    encoded = EncodedGroup(
        payload,
        block_min,
        block_max,
        block_mean,
        start_times,
        tuple(tags[i] for i in stored_list),
        stored_counts,
    )
    return EncodedPrunedTagged(
        group=encoded,
        diagnostics=MappingProxyType(diag_map),
    )
