# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Type stubs for the ``signewton_rs`` Rust extension."""

from typing import Literal

import numpy as np
import numpy.typing as npt

INTERFACE_VERSION: int
FLUSH_MIN_DENSITY: int
FLUSH_MIN_PLANE_BYTES: int
SERIES_FLUSH_MIN_BYTES: int
BYTE_PLANES_BIT: int
BYTE_PLANES_MAX_SHARE: float
TRIAL_MIN_PLANE_BYTES: int
ENTROPY_FLUSH_PENALTY_BYTES: int
NOISE_GATE: float

def decode_group(
    payload: bytes,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
    int,
    npt.NDArray[np.int64],
    tuple[list[str], npt.NDArray[np.int64]] | None,
]: ...
def encode_group(
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    ticks: npt.NDArray[np.int64] | None,
    time_unit: int,
    time_error: float,
    snap: bool,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    absolute_tolerance: float,
    effort: int,
    tag: str | None = None,
) -> tuple[
    bytes,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def encode_tagged_group(
    tags: list[str],
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    series_block_counts: npt.NDArray[np.int64],
    ticks: npt.NDArray[np.int64] | None,
    time_unit: int,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    absolute_tolerances: npt.NDArray[np.float64],
    effort: int,
    order: str,
    noise_factors: npt.NDArray[np.float64] | None = None,
) -> tuple[
    tuple[
        bytes,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64] | None,
    ],
    npt.NDArray[np.int64],
]: ...
def update_group(
    payload: bytes,
    indices: npt.NDArray[np.int64],
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    ticks: npt.NDArray[np.int64] | None,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    absolute_tolerance: float,
    effort: int,
) -> tuple[
    bytes,
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def split_tagged_group(
    payload: bytes,
    tags: list[str] | None,
    effort: int,
    keep_tag: bool,
) -> list[tuple[str, bytes]]: ...
def slice_group_blocks(
    payload: bytes,
    start_block: int,
    end_block: int,
    effort: int,
) -> bytes: ...
def concat_groups(
    payloads: list[bytes],
    effort: int,
) -> bytes: ...
def upsert_group(
    payload: bytes,
    samples: npt.NDArray[np.float64],
    ticks: npt.NDArray[np.int64],
    delete_ranges_flat: npt.NDArray[np.int64],
    start_time: int | None,
    end_time: int | None,
    fixed_block_len: int | None,
    preferred_size: int,
    preferred_durations: npt.NDArray[np.int64] | None,
    max_block_len: int,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    absolute_tolerance: float,
    effort: int,
) -> tuple[
    bytes,
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def snap_ticks(
    ticks: npt.NDArray[np.int64],
    block_sizes: npt.NDArray[np.int64],
    time_error: float,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]: ...
def time_block_sizes(
    ticks: npt.NDArray[np.int64],
    preferred_size: int,
    preferred_durations: npt.NDArray[np.int64],
    max_block_len: int,
) -> npt.NDArray[np.int64]: ...
def contiguous_ranges(
    ticks: npt.NDArray[np.int64],
    max_gap: int | None = None,
    deadband: int | None = None,
) -> npt.NDArray[np.int64]: ...
def effort_policy(effort: int) -> tuple[str, bool, list[int]]: ...
def estimate_noise(
    samples: npt.NDArray[np.float64],
    ticks: npt.NDArray[np.int64] | None = None,
) -> tuple[float, float]: ...
def simd_path() -> Literal["neon", "sse2", "scalar"]: ...
def zstd_version() -> tuple[int, int, int]: ...
def prune_i64(
    times: npt.NDArray[np.int64],
    values: npt.NDArray[np.float64],
    error_per_point: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    refit: bool = False,
    noise_floor: float = 1.05,
    include_regular_intervals_int: int | None = None,
    include_regular_intervals_float: float | None = None,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    float,
    float,
    float,
    bool,
    bool,
    bool,
    int,
    int,
    int,
    float,
    int,
]: ...
def prune_u64(
    times: npt.NDArray[np.uint64],
    values: npt.NDArray[np.float64],
    error_per_point: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    refit: bool = False,
    noise_floor: float = 1.05,
    include_regular_intervals_int: int | None = None,
    include_regular_intervals_float: float | None = None,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    float,
    float,
    float,
    bool,
    bool,
    bool,
    int,
    int,
    int,
    float,
    int,
]: ...
def prune_f64(
    times: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    error_per_point: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    refit: bool = False,
    noise_floor: float = 1.05,
    include_regular_intervals_int: int | None = None,
    include_regular_intervals_float: float | None = None,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    float,
    float,
    float,
    bool,
    bool,
    bool,
    int,
    int,
    int,
    float,
    int,
]: ...
def prune_rank_i64(
    times: npt.NDArray[np.int64],
    values: npt.NDArray[np.float64],
    include_regular_intervals_int: int | None = None,
    include_regular_intervals_float: float | None = None,
) -> tuple[
    int,
    int,
    int,
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    float,
    float,
    int,
    float,
    float,
]: ...
def prune_rank_u64(
    times: npt.NDArray[np.uint64],
    values: npt.NDArray[np.float64],
    include_regular_intervals_int: int | None = None,
    include_regular_intervals_float: float | None = None,
) -> tuple[
    int,
    int,
    int,
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    float,
    float,
    int,
    float,
    float,
]: ...
def prune_rank_f64(
    times: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    include_regular_intervals_int: int | None = None,
    include_regular_intervals_float: float | None = None,
) -> tuple[
    int,
    int,
    int,
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    float,
    float,
    int,
    float,
    float,
]: ...
def prune_refine(
    tau: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    keep: npt.NDArray[np.int64],
    fixed: npt.NDArray[np.bool_],
    passes: int,
) -> npt.NDArray[np.int64]: ...
def prune_errors(
    tau: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    keep: npt.NDArray[np.int64],
    values: npt.NDArray[np.float64],
) -> tuple[float, float]: ...
def prune_max_error(
    tau: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    keep: npt.NDArray[np.int64],
    tol: float,
) -> npt.NDArray[np.int64]: ...
def prune_refit(
    tau: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    keep: npt.NDArray[np.int64],
    fixed: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]: ...
def prune_trim_aad_scale(
    tau_live: npt.NDArray[np.float64],
    x_live: npt.NDArray[np.float64],
    lo: float,
    hi: float,
) -> tuple[float, float]: ...
def prune_noise_i64(
    times: npt.NDArray[np.int64],
    tau: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
) -> float: ...
def prune_noise_u64(
    times: npt.NDArray[np.uint64],
    tau: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
) -> float: ...
def prune_noise_f64(
    times: npt.NDArray[np.float64],
    tau: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
) -> float: ...
def prune_encode_group(
    ticks: npt.NDArray[np.int64],
    values: npt.NDArray[np.float64],
    time_unit: int,
    fixed_block_len: int | None,
    preferred_size: int,
    preferred_durations: npt.NDArray[np.int64] | None,
    max_block_len: int,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    target_bits: float,
    grids: int,
    effort: int,
    tag: str | None = None,
    error_per_point: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    refit: bool = False,
    noise_floor: float = 1.05,
    include_regular_intervals: int | None = None,
    codec_tolerance_ratio: float = 0.35,
    max_error_codec_fraction: float = 0.10,
) -> tuple[
    tuple[
        bytes,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64] | None,
    ],
    tuple[
        float,
        int,
        int,
        int,
        int,
        int,
        float,
        float,
        float,
        bool,
        bool,
        bool,
        float | None,
    ],
]: ...
def prune_encode_tagged(
    tags: list[str],
    samples: npt.NDArray[np.float64],
    ticks: npt.NDArray[np.int64],
    sample_counts: npt.NDArray[np.int64],
    explicit_block_sizes: npt.NDArray[np.int64],
    explicit_block_counts: npt.NDArray[np.int64],
    should_prune: list[bool],
    time_unit: int,
    fixed_block_len: int | None,
    preferred_size: int,
    preferred_durations: npt.NDArray[np.int64] | None,
    max_block_len: int,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    effort: int,
    order: str,
    absolute_tolerances: npt.NDArray[np.float64],
    noise_factors: npt.NDArray[np.float64],
    error_per_points: list[float | None],
    max_points_list: list[int | None],
    max_errors: list[float | None],
    refits: list[bool],
    prune_noise_floors: npt.NDArray[np.float64],
    include_regular_intervals: list[int | None],
    codec_tolerance_ratios: npt.NDArray[np.float64],
    max_error_codec_fractions: npt.NDArray[np.float64],
) -> tuple[
    tuple[
        bytes,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64] | None,
    ],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    list[
        tuple[
            float,
            int,
            int,
            int,
            int,
            int,
            float,
            float,
            float,
            bool,
            bool,
            bool,
            float | None,
        ]
        | None
    ],
]: ...
