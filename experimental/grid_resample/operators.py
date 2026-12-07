# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Resampling operators and piecewise-linear evaluation kernels."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def resample_interp(t_ns: np.ndarray, x: np.ndarray, g_ns: np.ndarray) -> np.ndarray:
    """NaN-aware linear interpolation from sorted (t_ns, x) onto sorted g_ns."""
    n = len(t_ns)
    m = len(g_ns)
    out = np.full(m, np.nan, dtype=np.float64)
    if n == 0 or m == 0:
        return out

    j = 0
    for k in range(m):
        g = g_ns[k]
        if g < t_ns[0] or g > t_ns[n - 1]:
            continue
        if j + 16 < n and t_ns[j + 16] < g:
            lo = j + 16
            hi = n - 1
            while lo < hi:
                mid = (lo + hi + 1) >> 1
                if t_ns[mid] < g:
                    lo = mid
                else:
                    hi = mid - 1
            j = lo
        while j + 1 < n and t_ns[j + 1] < g:
            j += 1
        # Now t_ns[j] <= g (if g >= t_ns[0]) and either j+1 == n or g <= t_ns[j+1].
        if t_ns[j] == g:
            # Handle possible duplicate timestamps at g by taking finite mean.
            acc = 0.0
            cnt = 0
            p = j
            while p < n and t_ns[p] == g:
                if np.isfinite(x[p]):
                    acc += x[p]
                    cnt += 1
                p += 1
            if cnt > 0:
                out[k] = acc / cnt
            continue
        if j + 1 < n and t_ns[j + 1] == g:
            acc = 0.0
            cnt = 0
            p = j + 1
            while p < n and t_ns[p] == g:
                if np.isfinite(x[p]):
                    acc += x[p]
                    cnt += 1
                p += 1
            if cnt > 0:
                out[k] = acc / cnt
            continue
        # Strictly inside (t_ns[j], t_ns[j+1]); advance past any duplicate t_ns[j].
        jl = j
        while jl + 1 < n and t_ns[jl + 1] == t_ns[j]:
            jl += 1
        if jl + 1 >= n:
            continue
        x0 = x[jl]
        x1 = x[jl + 1]
        if np.isfinite(x0) and np.isfinite(x1):
            dt = float(t_ns[jl + 1] - t_ns[jl])
            alpha = float(g - t_ns[jl]) / dt
            out[k] = x0 + alpha * (x1 - x0)
    return out


@njit(cache=True)
def _centered_stats(x: np.ndarray) -> tuple[float, float]:
    """Return (offset, max_abs_centered) over finite elements of x."""
    acc = 0.0
    cnt = 0
    for i in range(len(x)):
        if np.isfinite(x[i]):
            acc += x[i]
            cnt += 1
    if cnt == 0:
        return 0.0, 0.0
    mean = acc / cnt
    scale = 0.0
    for i in range(len(x)):
        if np.isfinite(x[i]):
            d = abs(x[i] - mean)
            if d > scale:
                scale = d
    return mean, scale


@njit(cache=True)
def resample_hat_avg(t_ns: np.ndarray, x: np.ndarray, g_ns: np.ndarray) -> np.ndarray:
    """Anti-aliased local triangular (hat) integral average centered at each g_ns[s].

    Integrates phi_s(t) * x(t) / integral(phi_s(t)) over finite piecewise-linear input segments.
    Falls back to resample_interp where a hat's support has zero finite duration.
    """
    m = len(g_ns)
    n = len(t_ns)
    y_interp = resample_interp(t_ns, x, g_ns)
    if m < 2 or n < 2:
        return y_interp

    offset, _ = _centered_stats(x)
    num = np.zeros(m, dtype=np.float64)
    den = np.zeros(m, dtype=np.float64)

    s = 0
    for j in range(n - 1):
        xa = x[j]
        xb = x[j + 1]
        if not (np.isfinite(xa) and np.isfinite(xb)):
            continue
        ta = t_ns[j]
        tb = t_ns[j + 1]
        if tb <= ta:
            continue
        xc0 = xa - offset
        xc1 = xb - offset
        dt_in = float(tb - ta)

        while s < m - 1 and g_ns[s + 1] <= ta:
            s += 1
        cur_s = s
        while cur_s < m - 1 and g_ns[cur_s] < tb:
            ga = g_ns[cur_s]
            gb = g_ns[cur_s + 1]
            u = ta if ta > ga else ga
            v = tb if tb < gb else gb
            if v > u:
                w = float(gb - ga)
                h = float(v - u) * 1e-9
                r0 = float(u - ga) / w
                r1 = float(v - ga) / w
                l0 = 1.0 - r0
                l1 = 1.0 - r1
                xu = xc0 + (xc1 - xc0) * (float(u - ta) / dt_in)
                xv = xc0 + (xc1 - xc0) * (float(v - ta) / dt_in)
                den[cur_s] += 0.5 * h * (l0 + l1)
                den[cur_s + 1] += 0.5 * h * (r0 + r1)
                num[cur_s] += h * (2.0 * l0 * xu + l0 * xv + l1 * xu + 2.0 * l1 * xv) / 6.0
                num[cur_s + 1] += h * (2.0 * r0 * xu + r0 * xv + r1 * xu + 2.0 * r1 * xv) / 6.0
            if tb <= gb:
                break
            cur_s += 1

    out = np.empty(m, dtype=np.float64)
    for k in range(m):
        if k == 0 or k == m - 1 or not np.isfinite(y_interp[k]):
            out[k] = y_interp[k]
        elif den[k] > 0.0:
            out[k] = offset + num[k] / den[k]
        else:
            out[k] = y_interp[k]
    return out


@njit(cache=True)
def _solve_tridiagonal(
    diag: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve tridiagonal system in-place via Thomas algorithm (strictly positive diag)."""
    k = len(diag)
    d = diag.copy()
    r = rhs.copy()
    for s in range(1, k):
        if lower[s] != 0.0:
            m = lower[s] / d[s - 1]
            d[s] -= m * upper[s - 1]
            r[s] -= m * r[s - 1]
    c = np.empty(k, dtype=np.float64)
    c[k - 1] = r[k - 1] / d[k - 1]
    for s in range(k - 2, -1, -1):
        c[s] = (r[s] - (upper[s] * c[s + 1] if upper[s] != 0.0 else 0.0)) / d[s]
    return c


@njit(cache=True)
def resample_l2_refit(t_ns: np.ndarray, x: np.ndarray, g_ns: np.ndarray) -> np.ndarray:
    """Continuous time-weighted L2 projection onto the piecewise-linear hat spline at g_ns.

    Solves the symmetric positive-definite tridiagonal Gram system in O(n + m).
    Nodes in gaps stay NaN; under-constrained nodes (no finite segment support) fall back to interp.
    """
    m = len(g_ns)
    n = len(t_ns)
    y_interp = resample_interp(t_ns, x, g_ns)
    if m < 2 or n < 2:
        return y_interp

    offset, _ = _centered_stats(x)
    diag = np.zeros(m, dtype=np.float64)
    off = np.zeros(m, dtype=np.float64)
    rhs = np.zeros(m, dtype=np.float64)

    s = 0
    for j in range(n - 1):
        xa = x[j]
        xb = x[j + 1]
        if not (np.isfinite(xa) and np.isfinite(xb)):
            continue
        ta = t_ns[j]
        tb = t_ns[j + 1]
        if tb <= ta:
            continue
        xc0 = xa - offset
        xc1 = xb - offset
        dt_in = float(tb - ta)

        while s < m - 1 and g_ns[s + 1] <= ta:
            s += 1
        cur_s = s
        while cur_s < m - 1 and g_ns[cur_s] < tb:
            ga = g_ns[cur_s]
            gb = g_ns[cur_s + 1]
            # Only couple if both endpoints of this cell are finite on interp
            if np.isfinite(y_interp[cur_s]) and np.isfinite(y_interp[cur_s + 1]):
                u = ta if ta > ga else ga
                v = tb if tb < gb else gb
                if v > u:
                    w = float(gb - ga)
                    h = float(v - u) * 1e-9
                    r0 = float(u - ga) / w
                    r1 = float(v - ga) / w
                    l0 = 1.0 - r0
                    l1 = 1.0 - r1
                    xu = xc0 + (xc1 - xc0) * (float(u - ta) / dt_in)
                    xv = xc0 + (xc1 - xc0) * (float(v - ta) / dt_in)
                    diag[cur_s] += h * (l0 * l0 + l0 * l1 + l1 * l1) / 3.0
                    diag[cur_s + 1] += h * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0
                    off[cur_s] += h * (2.0 * l0 * r0 + l0 * r1 + l1 * r0 + 2.0 * l1 * r1) / 6.0
                    rhs[cur_s] += h * (2.0 * l0 * xu + l0 * xv + l1 * xu + 2.0 * l1 * xv) / 6.0
                    rhs[cur_s + 1] += h * (2.0 * r0 * xu + r0 * xv + r1 * xu + 2.0 * r1 * xv) / 6.0
            if tb <= gb:
                break
            cur_s += 1

    # Pin NaN nodes and nodes with zero/tiny support to y_interp
    max_diag = 0.0
    for k in range(m):
        if diag[k] > max_diag:
            max_diag = diag[k]
    diag_floor = max_diag * 1e-12

    pinned = np.zeros(m, dtype=np.bool_)
    for k in range(m):
        if not np.isfinite(y_interp[k]) or diag[k] <= diag_floor:
            pinned[k] = True

    lower = np.zeros(m, dtype=np.float64)
    upper = np.zeros(m, dtype=np.float64)
    for k in range(m):
        if pinned[k]:
            diag[k] = 1.0
            rhs[k] = (y_interp[k] - offset) if np.isfinite(y_interp[k]) else 0.0
        else:
            if k > 0 and not pinned[k - 1]:
                lower[k] = off[k - 1]
            elif k > 0 and pinned[k - 1] and np.isfinite(y_interp[k - 1]):
                rhs[k] -= off[k - 1] * (y_interp[k - 1] - offset)
            if k < m - 1 and not pinned[k + 1]:
                upper[k] = off[k]
            elif k < m - 1 and pinned[k + 1] and np.isfinite(y_interp[k + 1]):
                rhs[k] -= off[k] * (y_interp[k + 1] - offset)

    c = _solve_tridiagonal(diag, lower, upper, rhs)
    out = np.empty(m, dtype=np.float64)
    for k in range(m):
        if not np.isfinite(y_interp[k]):
            out[k] = np.nan
        else:
            out[k] = offset + c[k]
    return out


@njit(cache=True)
def _local_median_init(
    t_ns: np.ndarray, x: np.ndarray, g_ns: np.ndarray, y_interp: np.ndarray
) -> np.ndarray:
    """Robust per-node initial estimate using median of finite samples in [g_{s-1}, g_{s+1}]."""
    m = len(g_ns)
    n = len(t_ns)
    out = y_interp.copy()
    left = 0
    right = 0
    for s in range(m):
        if not np.isfinite(y_interp[s]):
            continue
        lo_t = g_ns[s - 1] if s > 0 else g_ns[0]
        hi_t = g_ns[s + 1] if s < m - 1 else g_ns[m - 1]
        while left < n and t_ns[left] < lo_t:
            left += 1
        if right < left:
            right = left
        while right < n and t_ns[right] <= hi_t:
            right += 1
        cnt = 0
        for j in range(left, right):
            if np.isfinite(x[j]):
                cnt += 1
        if cnt >= 3:
            buf = np.empty(cnt, dtype=np.float64)
            p = 0
            for j in range(left, right):
                if np.isfinite(x[j]):
                    buf[p] = x[j]
                    p += 1
            out[s] = float(np.median(buf))
    return out


@njit(cache=True)
def _eval_at_samples(
    t_ns: np.ndarray, x: np.ndarray, g_ns: np.ndarray, y_g: np.ndarray
) -> np.ndarray:
    """Evaluate piecewise-linear (g_ns, y_g) at each t_ns[j]; NaN if out of range or bracketed by NaN."""
    n = len(t_ns)
    m = len(g_ns)
    pred = np.full(n, np.nan, dtype=np.float64)
    if m == 0:
        return pred
    s = 0
    for j in range(n):
        t = t_ns[j]
        if t < g_ns[0] or t > g_ns[m - 1] or not np.isfinite(x[j]):
            continue
        while s + 1 < m and g_ns[s + 1] < t:
            s += 1
        if g_ns[s] == t:
            pred[j] = y_g[s]
        elif s + 1 < m and g_ns[s + 1] == t:
            pred[j] = y_g[s + 1]
        elif s + 1 < m and np.isfinite(y_g[s]) and np.isfinite(y_g[s + 1]):
            w = float(g_ns[s + 1] - g_ns[s])
            a = float(t - g_ns[s]) / w
            pred[j] = y_g[s] + a * (y_g[s + 1] - y_g[s])
    return pred


@njit(cache=True)
def _weighted_tridiag_step(
    t_ns: np.ndarray,
    x: np.ndarray,
    wt: np.ndarray,
    g_ns: np.ndarray,
    y_interp: np.ndarray,
    offset: float,
) -> np.ndarray:
    """One weighted discrete trapezoidal-point tridiagonal L2 solve on (g_ns, x, wt)."""
    m = len(g_ns)
    n = len(t_ns)
    diag = np.zeros(m, dtype=np.float64)
    off = np.zeros(m, dtype=np.float64)
    rhs = np.zeros(m, dtype=np.float64)

    s = 0
    for j in range(n):
        w_j = wt[j]
        if w_j <= 0.0 or not np.isfinite(x[j]):
            continue
        t = t_ns[j]
        if t < g_ns[0] or t > g_ns[m - 1]:
            continue
        while s + 1 < m and g_ns[s + 1] < t:
            s += 1
        if s + 1 >= m:
            s = m - 2
        ga = g_ns[s]
        gb = g_ns[s + 1]
        if not (np.isfinite(y_interp[s]) and np.isfinite(y_interp[s + 1])):
            continue
        gw = float(gb - ga)
        if gw <= 0.0:
            continue
        r = float(t - ga) / gw
        if r < 0.0:
            r = 0.0
        elif r > 1.0:
            r = 1.0
        l = 1.0 - r
        xc = x[j] - offset
        diag[s] += w_j * l * l
        diag[s + 1] += w_j * r * r
        off[s] += w_j * l * r
        rhs[s] += w_j * l * xc
        rhs[s + 1] += w_j * r * xc

    max_diag = 0.0
    for k in range(m):
        if diag[k] > max_diag:
            max_diag = diag[k]
    diag_floor = max_diag * 1e-12

    pinned = np.zeros(m, dtype=np.bool_)
    for k in range(m):
        if not np.isfinite(y_interp[k]) or diag[k] <= diag_floor:
            pinned[k] = True

    lower = np.zeros(m, dtype=np.float64)
    upper = np.zeros(m, dtype=np.float64)
    for k in range(m):
        if pinned[k]:
            diag[k] = 1.0
            rhs[k] = (y_interp[k] - offset) if np.isfinite(y_interp[k]) else 0.0
        else:
            if k > 0 and not pinned[k - 1]:
                lower[k] = off[k - 1]
            elif k > 0 and pinned[k - 1] and np.isfinite(y_interp[k - 1]):
                rhs[k] -= off[k - 1] * (y_interp[k - 1] - offset)
            if k < m - 1 and not pinned[k + 1]:
                upper[k] = off[k]
            elif k < m - 1 and pinned[k + 1] and np.isfinite(y_interp[k + 1]):
                rhs[k] -= off[k] * (y_interp[k + 1] - offset)

    c = _solve_tridiagonal(diag, lower, upper, rhs)
    out = np.empty(m, dtype=np.float64)
    for k in range(m):
        if not np.isfinite(y_interp[k]):
            out[k] = np.nan
        else:
            out[k] = offset + c[k]
    return out


@njit(cache=True)
def resample_huber_refit(
    t_ns: np.ndarray,
    x: np.ndarray,
    g_ns: np.ndarray,
    n_iter: int = 6,
    huber_k: float = 2.5,
) -> np.ndarray:
    """Huber-weighted IRLS piecewise-linear refit onto g_ns, initialized by local medians."""
    n = len(t_ns)
    m = len(g_ns)
    y_interp = resample_interp(t_ns, x, g_ns)
    if m < 2 or n < 2:
        return y_interp

    offset, sig_scale = _centered_stats(x)
    base_wt = np.zeros(n, dtype=np.float64)
    total_w = 0.0
    for j in range(n - 1):
        if np.isfinite(x[j]) and np.isfinite(x[j + 1]) and t_ns[j + 1] > t_ns[j]:
            h = 0.5 * float(t_ns[j + 1] - t_ns[j]) * 1e-9
            base_wt[j] += h
            base_wt[j + 1] += h
            total_w += 2.0 * h
    if total_w <= 0.0:
        return y_interp

    y_cur = _local_median_init(t_ns, x, g_ns, y_interp)
    wt = base_wt.copy()

    for _ in range(n_iter):
        pred = _eval_at_samples(t_ns, x, g_ns, y_cur)
        # Collect finite residuals for robust MAD scale
        res_buf = np.empty(n, dtype=np.float64)
        rc = 0
        for j in range(n):
            if np.isfinite(pred[j]) and np.isfinite(x[j]) and base_wt[j] > 0.0:
                res_buf[rc] = abs(x[j] - pred[j])
                rc += 1
        if rc == 0:
            break
        mad = float(np.median(res_buf[:rc])) * 1.4826
        scale = max(mad, 1e-6 * max(sig_scale, 1.0))
        delta = huber_k * scale
        for j in range(n):
            if np.isfinite(pred[j]) and np.isfinite(x[j]) and base_wt[j] > 0.0:
                r = abs(x[j] - pred[j])
                if r > delta:
                    wt[j] = base_wt[j] * (delta / r)
                else:
                    wt[j] = base_wt[j]
            else:
                wt[j] = 0.0
        y_cur = _weighted_tridiag_step(t_ns, x, wt, g_ns, y_interp, offset)
    return y_cur


@njit(cache=True)
def eval_piecewise_linear(
    t_ns: np.ndarray,
    x: np.ndarray,
    g_ns: np.ndarray,
    y_g: np.ndarray,
) -> tuple[float, float]:
    """Exact continuous time-weighted RMSE and max sample error of (g_ns, y_g) vs (t_ns, x)."""
    n = len(t_ns)
    m = len(g_ns)
    if n < 2 or m < 2:
        return 0.0, 0.0

    sq = 0.0
    dur = 0.0
    worst = 0.0

    # Sample-wise max_err
    s = 0
    for j in range(n):
        if not np.isfinite(x[j]):
            continue
        t = t_ns[j]
        if t < g_ns[0] or t > g_ns[m - 1]:
            worst = np.inf
            continue
        while s + 1 < m and g_ns[s + 1] < t:
            s += 1
        if g_ns[s] == t:
            yg = y_g[s]
        elif s + 1 < m and g_ns[s + 1] == t:
            yg = y_g[s + 1]
        elif s + 1 < m and np.isfinite(y_g[s]) and np.isfinite(y_g[s + 1]):
            yg = y_g[s] + (y_g[s + 1] - y_g[s]) * (float(t - g_ns[s]) / float(g_ns[s + 1] - g_ns[s]))
        else:
            yg = np.nan
        if np.isfinite(yg):
            d = abs(x[j] - yg)
            if d > worst:
                worst = d

    # Continuous L2 integral over merged sub-intervals
    s = 0
    for j in range(n - 1):
        xa = x[j]
        xb = x[j + 1]
        if not (np.isfinite(xa) and np.isfinite(xb)):
            continue
        ta = t_ns[j]
        tb = t_ns[j + 1]
        if tb <= ta:
            continue
        dt_in = float(tb - ta)
        while s < m - 1 and g_ns[s + 1] <= ta:
            s += 1
        cur_s = s
        while cur_s < m - 1 and g_ns[cur_s] < tb:
            ga = g_ns[cur_s]
            gb = g_ns[cur_s + 1]
            ya = y_g[cur_s]
            yb = y_g[cur_s + 1]
            if np.isfinite(ya) and np.isfinite(yb):
                u = ta if ta > ga else ga
                v = tb if tb < gb else gb
                if v > u:
                    dt_g = float(gb - ga)
                    xu = xa + (xb - xa) * (float(u - ta) / dt_in)
                    xv = xa + (xb - xa) * (float(v - ta) / dt_in)
                    yu = ya + (yb - ya) * (float(u - ga) / dt_g)
                    yv = ya + (yb - ya) * (float(v - ga) / dt_g)
                    d0 = xu - yu
                    d1 = xv - yv
                    h = float(v - u) * 1e-9
                    sq += h * (d0 * d0 + d0 * d1 + d1 * d1) / 3.0
                    dur += h
            if tb <= gb:
                break
            cur_s += 1

    if dur <= 0.0:
        return 0.0, float(worst)
    return float(np.sqrt(max(sq, 0.0) / dur)), float(worst)


def apply_operator(
    op_name: str, t_ns: np.ndarray, x: np.ndarray, g_ns: np.ndarray
) -> np.ndarray:
    """Dispatch resampling operator by name."""
    if op_name == "interp":
        return resample_interp(t_ns, x, g_ns)
    if op_name == "hat_avg":
        return resample_hat_avg(t_ns, x, g_ns)
    if op_name == "l2_refit":
        return resample_l2_refit(t_ns, x, g_ns)
    if op_name == "huber_refit":
        return resample_huber_refit(t_ns, x, g_ns)
    raise ValueError(f"Unknown operator {op_name!r}")
