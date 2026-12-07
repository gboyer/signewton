# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Epoch-aligned time-step ladders for multi-resolution grid resampling."""

from __future__ import annotations

import numpy as np

NS = 1
US = 1_000
MS = 1_000_000
SEC = 1_000_000_000
MIN = 60 * SEC
HOUR = 3600 * SEC
DAY = 86400 * SEC

# Shared human-friendly macro ladder: 1s -> 5s -> 15s -> 1m -> 5m -> 15m -> 1h -> 4h.
# Every adjacent pair divides cleanly: 5, 3, 4, 5, 3, 4, 4.
MACRO_STEPS: tuple[int, ...] = (
    1 * SEC,
    5 * SEC,
    15 * SEC,
    1 * MIN,
    5 * MIN,
    15 * MIN,
    1 * HOUR,
    4 * HOUR,
)

# Strictly nested sub-second 10^p * {1, 5} (branching factors: 5, 2, 5, 2, ...).
_SUBSEC_1_5: tuple[int, ...] = tuple(
    mult * (10**p) for p in range(9) for mult in (1, 5)
)

# Strictly nested sub-second 10^p * {1, 2} (branching factors: 2, 5, 2, 5, ...; includes 20ms=50Hz, 200ms=5Hz).
_SUBSEC_1_2: tuple[int, ...] = tuple(
    mult * (10**p) for p in range(9) for mult in (1, 2)
)

# Strictly nested powers of 10 sub-second (10^p for p = 0..8).
_SUBSEC_10: tuple[int, ...] = tuple(10**p for p in range(9))

# Non-nested 1-2-5 sub-second (5*10^p is NOT divisible by 2*10^p).
_SUBSEC_1_2_5: tuple[int, ...] = tuple(
    mult * (10**p) for p in range(9) for mult in (1, 2, 5)
)


LADDER_1_5: tuple[int, ...] = _SUBSEC_1_5 + MACRO_STEPS
LADDER_1_2: tuple[int, ...] = _SUBSEC_1_2 + MACRO_STEPS
LADDER_10: tuple[int, ...] = _SUBSEC_10 + MACRO_STEPS
LADDER_10_STRICT: tuple[int, ...] = _SUBSEC_10 + (
    1 * SEC,
    10 * SEC,
    1 * MIN,
    10 * MIN,
    1 * HOUR,
    4 * HOUR,
)
LADDER_1_2_5: tuple[int, ...] = _SUBSEC_1_2_5 + MACRO_STEPS

# Dyadic reference ladder anchored at 1s: 1s / 2^k (exact integer ns up to 2^9 = 512 Hz)
# plus 1s * 2^k up to 4*4096s (~4.55h) or 16384s.
# Wait: 10^9 = 2^9 * 5^9, so 1s / 2^k is an exact integer ns for k <= 9!
# Extending finer with 1ns * 2^m gives non-divisible transition unless we stick to 10^9 // 2^k for k=9..0.
# For k=0..9: 1s/512 = 1_953_125 ns (~512 Hz) up to 1s; and 1s * 2^0..2^14 (16384s ~ 4.55h).
LADDER_POW2: tuple[int, ...] = tuple(
    [SEC // (1 << k) for k in range(9, 0, -1)]
    + [SEC * (1 << k) for k in range(0, 15)]
)

LADDERS: dict[str, tuple[int, ...]] = {
    "1_5": LADDER_1_5,
    "1_2": LADDER_1_2,
    "10": LADDER_10,
    "10_strict": LADDER_10_STRICT,
    "pow2": LADDER_POW2,
    "1_2_5": LADDER_1_2_5,
}


def is_strictly_nested(ladder: tuple[int, ...] | list[int]) -> bool:
    """Return True iff every adjacent pair satisfies d_{k+1} > d_k and d_{k+1} % d_k == 0."""
    if len(ladder) < 2:
        return True
    return all(
        ladder[i + 1] > ladder[i] and ladder[i + 1] % ladder[i] == 0
        for i in range(len(ladder) - 1)
    )


def format_step(ns: int) -> str:
    """Human-readable label for a nanosecond step."""
    if ns >= DAY and ns % DAY == 0:
        return f"{ns // DAY}d"
    if ns >= HOUR and ns % HOUR == 0:
        return f"{ns // HOUR}h"
    if ns >= MIN and ns % MIN == 0:
        return f"{ns // MIN}m"
    if ns >= SEC and ns % SEC == 0:
        return f"{ns // SEC}s"
    if ns >= MS and ns % MS == 0:
        return f"{ns // MS}ms"
    if ns >= US and ns % US == 0:
        return f"{ns // US}us"
    return f"{ns}ns"


def grid_levels(ticks_ns: np.ndarray, ladder: tuple[int, ...]) -> np.ndarray:
    """For each int64 nanosecond tick, return the index of the coarsest ladder step dividing it (-1 if none)."""
    n = len(ticks_ns)
    out = np.full(n, -1, dtype=np.int64)
    # Check from finest to coarsest or coarsest to finest:
    # Since a nested ladder has d_k | d_{k+1}, checking ascending updates until a non-divisor;
    # for non-nested ladders we must check all steps from coarsest down.
    nested = is_strictly_nested(ladder)
    if nested:
        for lvl, step in enumerate(ladder):
            if lvl == 0:
                mask = (ticks_ns % step) == 0
            else:
                # Only ticks divisible by previous step can be divisible by step
                prev = out == (lvl - 1)
                if not np.any(prev):
                    break
                mask = prev & ((ticks_ns % step) == 0)
            out[mask] = lvl
    else:
        for lvl in range(len(ladder) - 1, -1, -1):
            step = ladder[lvl]
            mask = (out < 0) & ((ticks_ns % step) == 0)
            out[mask] = lvl
    return out


def finest_step_for_data(
    times_ns: np.ndarray,
    ladder: tuple[int, ...],
    *,
    min_step_ns: int | None = None,
) -> int:
    """Choose a sensible finest step in ``ladder`` for the data's native cadence.

    Picks the coarsest ladder step <= median(dt) (so 1 Hz -> 1s, 100 Hz -> 10ms, ~50 Hz -> 20ms or 10ms),
    clamped to ``min_step_ns`` if provided. If median(dt) is smaller than ladder[0], returns ladder[0].
    """
    if min_step_ns is not None:
        for s in ladder:
            if s >= min_step_ns:
                return s
        return ladder[-1]
    if len(times_ns) < 2:
        return ladder[0]
    dt = np.diff(times_ns)
    pos = dt[dt > 0]
    if len(pos) == 0:
        return ladder[0]
    med_dt = float(np.median(pos))
    chosen = ladder[0]
    for s in ladder:
        if s <= med_dt * 1.0001:
            chosen = s
        else:
            break
    return chosen


def active_ladder(
    times_ns: np.ndarray,
    ladder: tuple[int, ...] = LADDER_1_5,
    *,
    min_step_ns: int | None = None,
    max_step_ns: int = 4 * HOUR,
) -> tuple[int, ...]:
    """Slice ``ladder`` to [finest_step, coarsest_step] appropriate for ``times_ns``."""
    finest = finest_step_for_data(times_ns, ladder, min_step_ns=min_step_ns)
    span = int(times_ns[-1] - times_ns[0]) if len(times_ns) >= 2 else 0
    sub = [s for s in ladder if finest <= s <= max_step_ns]
    if not sub:
        return (finest,)
    # Keep at most one step >= span so root level covers the interval cleanly without empty macro levels.
    if span > 0:
        trimmed = [s for s in sub if s <= span]
        if len(trimmed) < len(sub):
            trimmed.append(sub[len(trimmed)])
        sub = trimmed
    return tuple(sub)
