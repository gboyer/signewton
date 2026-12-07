# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Prune a time series to the points that carry its shape, read as straight lines
between them.

A prepass for storage and processing, not a codec: the output is a subset of the input
points, far fewer of them. By default the count adapts to the data (the rmse pass): the
time-weighted RMSE relative to the block's scale (1%-trimmed time-weighted mean absolute
deviation from the median) traded against the points spent at a fixed rate (by default
0.5% of the scale at a tenth of the points), read above the block's own white noise (the
noise floor: points that only trace the noise aren't bought). Two optional guards bound
it: max_error (the max_error pass adds points until no input point strays further) and
max_points, a hard cap. The first and last points (for stitching blocks back together)
and the minimum and maximum are always kept, and with include_regular_intervals the
first, minimum and maximum of each interval.

    import signewton.prune

    p = signewton.prune.prune(t, x)  # p.times, p.values, p.rmse, p.max_error, p.noise
    p = signewton.prune.prune(
        t, x, max_points=500, max_error=0.5
    )  # p.rmse_met, p.max_error_met
    p = signewton.prune.prune(
        t, x, error_per_point=0.01 / 360, max_points=720
    )  # 1% of scale at 360 points, at most 720
    p = signewton.prune.prune(
        t, x, error_per_point=0, max_points=36
    )  # the best 36 points
    p = signewton.prune.prune(
        t, x, error_per_point=np.inf, max_error=0.5
    )  # the max_error pass alone
    p = signewton.prune.prune(
        t, x, include_regular_intervals=np.timedelta64(1, "h")
    )  # each hour's first, min, max
"""

from ._api import (
    DEFAULT_CODEC_TOLERANCE_RATIO,
    DEFAULT_MAX_ERROR_CODEC_FRACTION,
    DEFAULT_NOISE_FLOOR,
    ERROR_AT_A_TENTH,
    MAX_AUTO_CODEC_FRACTION,
    EncodedPrunedGroup,
    EncodedPrunedTagged,
    Pruned,
    PruneDiagnostics,
    PruneSeriesInput,
    encode_group,
    encode_tagged,
    prune,
)

__all__ = [
    "DEFAULT_CODEC_TOLERANCE_RATIO",
    "DEFAULT_MAX_ERROR_CODEC_FRACTION",
    "DEFAULT_NOISE_FLOOR",
    "ERROR_AT_A_TENTH",
    "EncodedPrunedGroup",
    "EncodedPrunedTagged",
    "MAX_AUTO_CODEC_FRACTION",
    "PruneDiagnostics",
    "PruneSeriesInput",
    "Pruned",
    "encode_group",
    "encode_tagged",
    "prune",
]
