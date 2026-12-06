# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""White-noise level estimation for signewton.prune's RMSE noise floor.

Delegates directly to ``signewton.codec``'s Rust noise estimator (``signewton_rs.estimate_noise``)
so ``signewton.codec`` and ``signewton.prune`` share one implementation:

- Regular-cadence series use 12th-order differences with lag-1/lag-2/long-lag whiteness
  gating, lower-subband anti-alias fallback, and a first-difference step cap.
- Irregular-timestamp series are gated by the exact-median cadence check (accepting up to 10%
  dropped scans or symmetric clock jitter up to ~50%, while rejecting value-selected archives
  and Poisson arrivals) and use normalized second divided differences with exact per-pair
  lag-1/lag-2 whiteness and lags 4..=7 decay gating.
"""

import numpy as np
import numpy.typing as npt

from signewton.codec._compress import _rust

TICKS = float(1 << 52)
"""Times from 0 to 1 as int64 ticks for irregular cadence detection (interval ratios to 2^-52)."""


def noise(times: npt.ArrayLike, tau: np.ndarray, y: np.ndarray) -> float:
    """White-noise σ of ``y`` at ``times`` (float offsets ``tau``, non-decreasing, last positive), or 0.0."""
    n = len(y)
    if n < 128 or len(tau) != n or tau[-1] <= 0.0:
        return 0.0

    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    t = np.asarray(times)
    if np.issubdtype(t.dtype, np.datetime64) or np.issubdtype(t.dtype, np.timedelta64):
        t = t.view(np.int64)

    ticks: np.ndarray | None
    if np.issubdtype(t.dtype, np.integer):
        if np.issubdtype(t.dtype, np.signedinteger):
            u_t = t.astype(np.int64, copy=False).view(np.uint64)
        else:
            u_t = t.astype(np.uint64, copy=False)
        u_off = u_t - u_t[0]
        dt_u = np.diff(u_off)
        if int(dt_u[0]) > 0 and bool(np.all(dt_u == dt_u[0])):
            ticks = None
        elif int(u_off[-1]) < (1 << 62):
            ticks = np.ascontiguousarray(u_off, dtype=np.int64)
        else:
            ticks = np.ascontiguousarray(np.round(tau * (TICKS / tau[-1])), dtype=np.int64)
    else:
        t_f64 = np.asarray(t, dtype=np.float64)
        dt = np.diff(tau)
        med_dt = float(np.median(dt))
        eps_tol = (
            8.0
            * float(np.finfo(np.float64).eps)
            * max(abs(float(t_f64[0])), abs(float(t_f64[-1])))
        )
        tol = max(1e-9 * med_dt, eps_tol)
        if med_dt > 0.0 and bool(np.all(np.abs(dt - med_dt) <= tol)):
            ticks = None
        else:
            ticks = np.ascontiguousarray(np.round(tau * (TICKS / tau[-1])), dtype=np.int64)

    sigma, rho_share = _rust.estimate_noise(y_arr, ticks)
    if rho_share > _rust.NOISE_GATE and sigma > 0.0:
        return float(sigma)
    return 0.0
