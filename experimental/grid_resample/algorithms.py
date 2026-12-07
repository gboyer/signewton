# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Epoch-aligned adaptive grid resampling algorithms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from signewton.prune._api import (
    DEFAULT_NOISE_FLOOR,
    _noise as estimate_prune_noise,
    _trim_aad_scale,
    default_error_per_point,
)

from .ladders import (
    LADDER_1_5,
    active_ladder,
    grid_levels,
)
from .operators import apply_operator, eval_piecewise_linear, resample_interp

# Column indices matching signewton.prune._rank
_L, _SU, _SW, _SUU, _SWW, _SUW, _ERR = range(7)
_D = 4


@dataclass(frozen=True)
class GridResult:
    times: np.ndarray  # int64 ns ticks
    values: np.ndarray  # float64
    rmse: float
    max_error: float
    noise: float
    scale: float
    method: str
    ladder_name: str
    k_curve: np.ndarray | None = None
    rmse_curve: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.times)


def compute_scale_and_noise(
    t_ns: np.ndarray, x: np.ndarray
) -> tuple[float, float, float]:
    """Return (trim_aad_scale, noise_sigma_abs, total_finite_dur_s) matching signewton.prune."""
    n = len(t_ns)
    if n < 2:
        return 1.0, 0.0, 0.0
    span_t = float(t_ns[-1] - t_ns[0])
    if span_t <= 0.0:
        return 1.0, 0.0, 0.0
    tau = (t_ns - t_ns[0]).astype(np.float64) / span_t
    fin = np.isfinite(x)
    if not np.any(fin):
        return 1.0, 0.0, 0.0
    lo = float(np.min(x[fin]))
    hi = float(np.max(x[fin]))
    _, scale = _trim_aad_scale(tau, x, lo, hi)
    if not (np.isfinite(scale) and scale > 0.0):
        scale = max(hi - lo, 1.0)
    sigma = estimate_prune_noise(t_ns, tau, x)
    # Compute finite duration in seconds
    dt = np.diff(t_ns).astype(np.float64) * 1e-9
    both_fin = fin[:-1] & fin[1:] & (dt > 0.0)
    dur_s = float(np.sum(dt[both_fin]))
    return float(scale), float(sigma), dur_s


def stopping_index(
    k_arr: np.ndarray,
    rmse_arr: np.ndarray,
    scale: float,
    sigma: float,
    error_per_point: float,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
) -> int:
    """Apply signewton.prune's exact noise-floored stopping rule + monotone rewind."""
    if len(k_arr) <= 1:
        return 0
    e_raw = rmse_arr / scale
    floor = noise_floor * (sigma / scale)
    if floor > 0.0:
        above = e_raw > floor
        ratio = np.where(above, floor / np.where(above, e_raw, 1.0), 1.0)
        e = np.where(
            above, e_raw * np.sqrt(np.maximum(1.0 - ratio * ratio, 0.0)), 0.0
        )
    else:
        e = e_raw
    k0 = k_arr[0]
    pts_added = np.maximum(1, k_arr - k0 + 1)
    ok = np.flatnonzero(e < error_per_point * pts_added)
    if not len(ok):
        return len(k_arr) - 1
    idx = int(ok[0])
    if idx > 0:
        idx = int(np.argmin(e_raw[: idx + 1]))
    return idx


# ---------------------------------------------------------------------------
# Numba cell & tree helpers
# ---------------------------------------------------------------------------


@njit(cache=True)
def _eval_cell_interp(
    t_ns: np.ndarray,
    x: np.ndarray,
    a_ns: int,
    b_ns: int,
    ya: float,
    yb: float,
    j_hint: int,
) -> tuple[float, float, bool, int]:
    """Compute (sse, max_err, has_nan_mix, next_j_hint) over [a_ns, b_ns] for line (a_ns, ya)->(b_ns, yb)."""
    n = len(t_ns)
    j = j_hint
    if j + 16 < n and t_ns[j + 16] <= a_ns:
        lo = j + 16
        hi = n - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if t_ns[mid] <= a_ns:
                lo = mid
            else:
                hi = mid - 1
        j = lo
    while j + 1 < n and t_ns[j + 1] <= a_ns:
        j += 1
    next_hint = j

    if not (np.isfinite(ya) and np.isfinite(yb)):
        # Check whether any finite sample lies inside [a_ns, b_ns]
        has_fin = False
        has_nan = True
        p = j
        while p < n and t_ns[p] <= b_ns:
            if t_ns[p] >= a_ns and np.isfinite(x[p]):
                has_fin = True
                break
            p += 1
        return 0.0, 0.0, (has_fin and has_nan), next_hint

    dt_cell = float(b_ns - a_ns)
    if dt_cell <= 0.0:
        return 0.0, 0.0, False, next_hint

    sse = 0.0
    worst = 0.0
    has_fin = False
    has_nan = False

    # Sample max_err check
    p = j
    while p < n and t_ns[p] <= b_ns:
        if t_ns[p] >= a_ns:
            if np.isfinite(x[p]):
                has_fin = True
                yg = ya + (yb - ya) * (float(t_ns[p] - a_ns) / dt_cell)
                d = abs(x[p] - yg)
                if d > worst:
                    worst = d
            else:
                has_nan = True
        p += 1

    # Continuous L2 error over input segments overlapping [a_ns, b_ns]
    p = j
    while p < n - 1 and t_ns[p] < b_ns:
        ta = t_ns[p]
        tb = t_ns[p + 1]
        if tb > a_ns and tb > ta:
            xa = x[p]
            xb = x[p + 1]
            if np.isfinite(xa) and np.isfinite(xb):
                u = ta if ta > a_ns else a_ns
                v = tb if tb < b_ns else b_ns
                if v > u:
                    dt_in = float(tb - ta)
                    xu = xa + (xb - xa) * (float(u - ta) / dt_in)
                    xv = xa + (xb - xa) * (float(v - ta) / dt_in)
                    yu = ya + (yb - ya) * (float(u - a_ns) / dt_cell)
                    yv = ya + (yb - ya) * (float(v - a_ns) / dt_cell)
                    d0 = xu - yu
                    d1 = xv - yv
                    h = float(v - u) * 1e-9
                    sse += h * (d0 * d0 + d0 * d1 + d1 * d1) / 3.0
            else:
                has_nan = True
        p += 1

    return max(0.0, sse), worst, (has_fin and has_nan), next_hint


@njit(cache=True)
def _interior_multiples(a_ns: int, b_ns: int, step_ns: int) -> np.ndarray:
    """All integer multiples of step_ns strictly inside (a_ns, b_ns)."""
    if b_ns - a_ns <= 1:
        return np.empty(0, dtype=np.int64)
    # floor division for possibly negative epoch timestamps
    first = (a_ns // step_ns + 1) * step_ns
    last = ((b_ns - 1) // step_ns) * step_ns
    if first > last:
        return np.empty(0, dtype=np.int64)
    cnt = (last - first) // step_ns + 1
    out = np.empty(cnt, dtype=np.int64)
    for i in range(cnt):
        out[i] = first + i * step_ns
    return out


@njit(cache=True)
def _max_heap_push(
    hk: np.ndarray, hi: np.ndarray, size: int, key: float, idx: int
) -> int:
    k = size
    while k > 0:
        par = (k - 1) >> 1
        if hk[par] > key or (hk[par] == key and hi[par] < idx):
            break
        hk[k] = hk[par]
        hi[k] = hi[par]
        k = par
    hk[k] = key
    hi[k] = idx
    return size + 1


@njit(cache=True)
def _max_heap_pop(
    hk: np.ndarray, hi: np.ndarray, size: int
) -> tuple[float, int, int]:
    top_k = hk[0]
    top_i = hi[0]
    size -= 1
    if size > 0:
        ck = hk[size]
        ci = hi[size]
        k = 0
        while True:
            c = (k << 1) + 1
            if c >= size:
                break
            best = c
            if c + 1 < size and (
                hk[c + 1] > hk[c] or (hk[c + 1] == hk[c] and hi[c + 1] < hi[c])
            ):
                best = c + 1
            if ck > hk[best] or (ck == hk[best] and ci < hi[best]):
                break
            hk[k] = hk[best]
            hi[k] = hi[best]
            k = best
        hk[k] = ck
        hi[k] = ci
    return top_k, top_i, size


@njit(cache=True)
def _full_tree_run_njit(
    t_ns: np.ndarray,
    x: np.ndarray,
    ladder: np.ndarray,
    total_dur_s: float,
    max_points_cap: int,
    stop_rmse: float,
    max_error_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build best-first adaptive grid tree.

    Returns (final_grid_ns, k_curve, rmse_curve, max_err_curve) plus split trace.
    Wait: since we may want any point along the trajectory (e.g. for stopping rule rewind),
    we return (all_vertices_ns, split_parent_a_idx?, no: just record the sequence of
    added vertices `(split_offset, split_count)` or rebuild cleanly!).
    Actually: recording added_pts_ns + split_k_sizes lets Python reconstruct ANY prefix
    in O(K) slices!
    """
    L_top = len(ladder) - 1
    t0 = t_ns[0]
    t1 = t_ns[-1]

    # Build initial coarse partition at ladder[L_top]
    mids = _interior_multiples(t0, t1, ladder[L_top])
    n_init_pts = 2 + len(mids)
    init_pts = np.empty(n_init_pts, dtype=np.int64)
    init_pts[0] = t0
    for i in range(len(mids)):
        init_pts[1 + i] = mids[i]
    init_pts[n_init_pts - 1] = t1
    init_vals = resample_interp(t_ns, x, init_pts)

    # Preallocate cell pools (upper bound on cells expanded)
    cap_cells = max(1024, min(len(t_ns) * 3 + n_init_pts, 600_000))
    c_a = np.empty(cap_cells, dtype=np.int64)
    c_b = np.empty(cap_cells, dtype=np.int64)
    c_ya = np.empty(cap_cells, dtype=np.float64)
    c_yb = np.empty(cap_cells, dtype=np.float64)
    c_lvl = np.empty(cap_cells, dtype=np.int64)
    c_sse = np.empty(cap_cells, dtype=np.float64)
    c_maxe = np.empty(cap_cells, dtype=np.float64)
    c_nan = np.zeros(cap_cells, dtype=np.bool_)
    c_hint = np.zeros(cap_cells, dtype=np.int64)
    c_child_lvl = np.empty(cap_cells, dtype=np.int64)
    c_child_sse = np.empty(cap_cells, dtype=np.float64)
    c_child_npts = np.empty(cap_cells, dtype=np.int64)
    c_alive = np.ones(cap_cells, dtype=np.bool_)

    hk = np.empty(cap_cells, dtype=np.float64)
    hi = np.empty(cap_cells, dtype=np.int64)
    hsize = 0

    # Helper inline logic via loop over created cells:
    n_cells = 0
    total_sse = 0.0
    j_hint = 0
    for i in range(n_init_pts - 1):
        cid = n_cells
        n_cells += 1
        c_a[cid] = init_pts[i]
        c_b[cid] = init_pts[i + 1]
        c_ya[cid] = init_vals[i]
        c_yb[cid] = init_vals[i + 1]
        c_lvl[cid] = L_top
        sse, me, nmix, j_hint = _eval_cell_interp(
            t_ns, x, c_a[cid], c_b[cid], c_ya[cid], c_yb[cid], j_hint
        )
        c_sse[cid] = sse
        c_maxe[cid] = me
        c_nan[cid] = nmix
        c_hint[cid] = j_hint
        total_sse += sse

        # Precompute best next split level < L_top
        clvl = L_top - 1
        found = False
        while clvl >= 0:
            sub_pts = _interior_multiples(c_a[cid], c_b[cid], ladder[clvl])
            if len(sub_pts) > 0:
                sub_vals = resample_interp(t_ns, x, sub_pts)
                csse_sum = 0.0
                ch = c_hint[cid]
                m_sub = len(sub_pts)
                for k in range(m_sub + 1):
                    pa = c_a[cid] if k == 0 else sub_pts[k - 1]
                    pb = c_b[cid] if k == m_sub else sub_pts[k]
                    pya = c_ya[cid] if k == 0 else sub_vals[k - 1]
                    pyb = c_yb[cid] if k == m_sub else sub_vals[k]
                    csse, _, _, ch = _eval_cell_interp(t_ns, x, pa, pb, pya, pyb, ch)
                    csse_sum += csse
                c_child_lvl[cid] = clvl
                c_child_sse[cid] = csse_sum
                c_child_npts[cid] = m_sub
                found = True
                break
            clvl -= 1
        if found and (sse > 0.0 or nmix or me > 0.0):
            gain = (sse - csse_sum) / float(c_child_npts[cid])
            if nmix:
                gain += 1e30
            elif max_error_tol >= 0.0 and me > max_error_tol:
                gain += 1e20 * (me - max_error_tol)
            elif gain <= 0.0 and sse > 0.0:
                gain = 1e-12 * sse / float(c_child_npts[cid])
            hsize = _max_heap_push(hk, hi, hsize, gain, cid)

    # Track split history so any prefix gives exact grid timestamps
    max_steps = cap_cells
    k_hist = np.empty(max_steps, dtype=np.int64)
    rmse_hist = np.empty(max_steps, dtype=np.float64)
    added_pts = np.empty(cap_cells * 5, dtype=np.int64)
    added_counts = np.empty(max_steps, dtype=np.int64)

    cur_k = n_init_pts
    step = 0
    k_hist[0] = cur_k
    rmse_hist[0] = np.sqrt(max(total_sse, 0.0) / total_dur_s) if total_dur_s > 0.0 else 0.0
    added_counts[0] = 0
    added_pos = 0
    step = 1

    while hsize > 0:
        if max_points_cap > 0 and cur_k >= max_points_cap:
            break
        cur_rmse = rmse_hist[step - 1]
        if stop_rmse >= 0.0 and cur_rmse <= stop_rmse:
            break

        _, cid, hsize = _max_heap_pop(hk, hi, hsize)
        if not c_alive[cid]:
            continue
        c_alive[cid] = False

        clvl = c_child_lvl[cid]
        sub_pts = _interior_multiples(c_a[cid], c_b[cid], ladder[clvl])
        m_sub = len(sub_pts)
        if m_sub == 0:
            continue
        if n_cells + m_sub + 1 >= cap_cells or added_pos + m_sub >= len(added_pts):
            break

        sub_vals = resample_interp(t_ns, x, sub_pts)
        for i in range(m_sub):
            added_pts[added_pos + i] = sub_pts[i]
        added_pos += m_sub
        added_counts[step] = m_sub

        total_sse -= c_sse[cid]
        ch = c_hint[cid]
        for k in range(m_sub + 1):
            nc = n_cells
            n_cells += 1
            c_a[nc] = c_a[cid] if k == 0 else sub_pts[k - 1]
            c_b[nc] = c_b[cid] if k == m_sub else sub_pts[k]
            c_ya[nc] = c_ya[cid] if k == 0 else sub_vals[k - 1]
            c_yb[nc] = c_yb[cid] if k == m_sub else sub_vals[k]
            c_lvl[nc] = clvl
            c_alive[nc] = True
            sse, me, nmix, ch = _eval_cell_interp(
                t_ns, x, c_a[nc], c_b[nc], c_ya[nc], c_yb[nc], ch
            )
            c_sse[nc] = sse
            c_maxe[nc] = me
            c_nan[nc] = nmix
            c_hint[nc] = ch
            total_sse += sse

            # Look ahead 1 level down for this child
            nlvl = clvl - 1
            found = False
            while nlvl >= 0:
                gpts = _interior_multiples(c_a[nc], c_b[nc], ladder[nlvl])
                if len(gpts) > 0:
                    gvals = resample_interp(t_ns, x, gpts)
                    gsse_sum = 0.0
                    gh = c_hint[nc]
                    mg = len(gpts)
                    for gk in range(mg + 1):
                        ga = c_a[nc] if gk == 0 else gpts[gk - 1]
                        gb = c_b[nc] if gk == mg else gpts[gk]
                        gya = c_ya[nc] if gk == 0 else gvals[gk - 1]
                        gyb = c_yb[nc] if gk == mg else gvals[gk]
                        gsse, _, _, gh = _eval_cell_interp(t_ns, x, ga, gb, gya, gyb, gh)
                        gsse_sum += gsse
                    c_child_lvl[nc] = nlvl
                    c_child_sse[nc] = gsse_sum
                    c_child_npts[nc] = mg
                    found = True
                    break
                nlvl -= 1
            if found and (sse > 0.0 or nmix or me > 0.0):
                gain = (sse - gsse_sum) / float(c_child_npts[nc])
                if nmix:
                    gain += 1e30
                elif max_error_tol >= 0.0 and me > max_error_tol:
                    gain += 1e20 * (me - max_error_tol)
                elif gain <= 0.0 and sse > 0.0:
                    gain = 1e-12 * sse / float(c_child_npts[nc])
                hsize = _max_heap_push(hk, hi, hsize, gain, nc)

        cur_k += m_sub
        k_hist[step] = cur_k
        rmse_hist[step] = np.sqrt(max(total_sse, 0.0) / total_dur_s) if total_dur_s > 0.0 else 0.0
        step += 1

    return (
        init_pts,
        added_pts[:added_pos],
        added_counts[:step],
        k_hist[:step],
        rmse_hist[:step],
    )


def _reconstruct_grid_at_step(
    init_pts: np.ndarray,
    added_pts: np.ndarray,
    added_counts: np.ndarray,
    step_idx: int,
) -> np.ndarray:
    n_add = int(np.sum(added_counts[: step_idx + 1]))
    if n_add == 0:
        return init_pts.copy()
    all_pts = np.concatenate([init_pts, added_pts[:n_add]])
    all_pts.sort()
    # Unique in case of non-nested ladder coincidence
    return np.unique(all_pts)


def full_tree(
    t_ns: np.ndarray,
    x: np.ndarray,
    *,
    ladder: tuple[int, ...] = LADDER_1_5,
    ladder_name: str = "1_5",
    operator: str = "interp",
    error_per_point: float | None = None,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    target_rmse: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    min_step_ns: int | None = None,
    max_step_ns: int = 4 * 3600 * 1_000_000_000,
) -> GridResult:
    """Epoch-aligned hierarchical best-first tree resampling."""
    t_ns = np.ascontiguousarray(t_ns, dtype=np.int64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    scale, sigma, dur_s = compute_scale_and_noise(t_ns, x)
    if error_per_point is None:
        error_per_point = default_error_per_point(len(t_ns))

    act = active_ladder(t_ns, ladder, min_step_ns=min_step_ns, max_step_ns=max_step_ns)
    ladder_arr = np.array(act, dtype=np.int64)

    # Bound expansion if target_rmse or error_per_point allows early exit
    if target_rmse is not None:
        cap = max_points if max_points is not None else 0
        stop_r = float(target_rmse)
    elif max_points is not None and error_per_point == 0.0:
        cap = int(max_points)
        stop_r = -1.0
    else:
        # Run enough splits to cover the stopping point + rewind margin.
        # Rough cap: min(len(t_ns), 250_000) unless max_points is set.
        cap = int(max_points) * 2 if max_points is not None else min(len(t_ns) * 2, 250_000)
        stop_r = -1.0

    me_tol = -1.0 if max_error is None else float(max_error)
    init_pts, added_pts, added_counts, k_hist, rmse_hist = _full_tree_run_njit(
        t_ns, x, ladder_arr, dur_s, cap, stop_r, me_tol
    )

    if target_rmse is not None:
        ok = np.flatnonzero(rmse_hist <= target_rmse)
        s_idx = int(ok[0]) if len(ok) else len(k_hist) - 1
    elif max_points is not None and error_per_point == 0.0:
        ok = np.flatnonzero(k_hist <= max_points)
        s_idx = int(ok[-1]) if len(ok) else 0
    else:
        s_idx = stopping_index(k_hist, rmse_hist, scale, sigma, error_per_point, noise_floor)
        if max_points is not None and k_hist[s_idx] > max_points:
            ok = np.flatnonzero(k_hist <= max_points)
            s_idx = int(ok[-1]) if len(ok) else 0

    g_ns = _reconstruct_grid_at_step(init_pts, added_pts, added_counts, s_idx)

    # If max_error guard is requested and operator is interp, ensure cell max_err <= max_error
    # (the heap already prioritized me > max_error, so if s_idx stopped early via epp, expand until met)
    if max_error is not None and operator == "interp":
        _, me_cur = eval_piecewise_linear(t_ns, x, g_ns, resample_interp(t_ns, x, g_ns))
        while me_cur > max_error and s_idx + 1 < len(k_hist):
            if max_points is not None and k_hist[s_idx + 1] > max_points:
                break
            s_idx += 1
            g_ns = _reconstruct_grid_at_step(init_pts, added_pts, added_counts, s_idx)
            _, me_cur = eval_piecewise_linear(t_ns, x, g_ns, resample_interp(t_ns, x, g_ns))

    vals = apply_operator(operator, t_ns, x, g_ns)
    rmse, max_err = eval_piecewise_linear(t_ns, x, g_ns, vals)
    return GridResult(
        times=g_ns,
        values=vals,
        rmse=rmse,
        max_error=max_err,
        noise=sigma,
        scale=scale,
        method=f"full_tree({operator})",
        ladder_name=ladder_name,
        k_curve=k_hist,
        rmse_curve=rmse_hist,
    )


# ---------------------------------------------------------------------------
# Local-threshold (partition-independent) full_tree mode for Experiment 5
# ---------------------------------------------------------------------------


@njit(cache=True)
def _local_dfs_cell(
    t_ns: np.ndarray,
    x: np.ndarray,
    a_ns: int,
    b_ns: int,
    ya: float,
    yb: float,
    lvl: int,
    ladder: np.ndarray,
    local_rmse_tol: float,
    out_pts: np.ndarray,
    out_pos: int,
) -> int:
    sse, _, nmix, _ = _eval_cell_interp(t_ns, x, a_ns, b_ns, ya, yb, 0)
    dur_cell = float(b_ns - a_ns) * 1e-9
    cell_rmse = np.sqrt(sse / dur_cell) if dur_cell > 0.0 else 0.0
    if lvl <= 0 or (cell_rmse <= local_rmse_tol and not nmix):
        return out_pos
    # Find next level < lvl that splits (a_ns, b_ns)
    nlvl = lvl - 1
    while nlvl >= 0:
        sub = _interior_multiples(a_ns, b_ns, ladder[nlvl])
        if len(sub) > 0:
            sub_vals = resample_interp(t_ns, x, sub)
            m = len(sub)
            for k in range(m + 1):
                pa = a_ns if k == 0 else sub[k - 1]
                pb = b_ns if k == m else sub[k]
                pya = ya if k == 0 else sub_vals[k - 1]
                pyb = yb if k == m else sub_vals[k]
                out_pos = _local_dfs_cell(
                    t_ns, x, pa, pb, pya, pyb, nlvl, ladder, local_rmse_tol, out_pts, out_pos
                )
                if k < m:
                    out_pts[out_pos] = sub[k]
                    out_pos += 1
            return out_pos
        nlvl -= 1
    return out_pos


def full_tree_local(
    t_ns: np.ndarray,
    x: np.ndarray,
    local_rmse_tol: float,
    *,
    ladder: tuple[int, ...] = LADDER_1_5,
    ladder_name: str = "1_5",
    operator: str = "interp",
    min_step_ns: int | None = None,
    max_step_ns: int = 3600 * 1_000_000_000,
) -> GridResult:
    """Partition-independent top-down DFS tree: splits any cell whose local RMSE > local_rmse_tol."""
    t_ns = np.ascontiguousarray(t_ns, dtype=np.int64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    scale, sigma, _ = compute_scale_and_noise(t_ns, x)
    act = active_ladder(t_ns, ladder, min_step_ns=min_step_ns, max_step_ns=max_step_ns)
    ladder_arr = np.array(act, dtype=np.int64)
    L_top = len(ladder_arr) - 1

    mids = _interior_multiples(int(t_ns[0]), int(t_ns[-1]), int(ladder_arr[L_top]))
    init_pts = np.concatenate([[t_ns[0]], mids, [t_ns[-1]]]).astype(np.int64)
    init_vals = resample_interp(t_ns, x, init_pts)

    cap = max(4096, int((t_ns[-1] - t_ns[0]) // ladder_arr[0]) + 16)
    cap = min(cap, 2_000_000)
    out_pts = np.empty(cap, dtype=np.int64)
    pos = 0
    for i in range(len(init_pts) - 1):
        out_pts[pos] = init_pts[i]
        pos += 1
        pos = _local_dfs_cell(
            t_ns,
            x,
            int(init_pts[i]),
            int(init_pts[i + 1]),
            float(init_vals[i]),
            float(init_vals[i + 1]),
            L_top,
            ladder_arr,
            float(local_rmse_tol),
            out_pts,
            pos,
        )
    out_pts[pos] = init_pts[-1]
    pos += 1
    g_ns = np.unique(out_pts[:pos])
    vals = apply_operator(operator, t_ns, x, g_ns)
    rmse, max_err = eval_piecewise_linear(t_ns, x, g_ns, vals)
    return GridResult(
        times=g_ns,
        values=vals,
        rmse=rmse,
        max_error=max_err,
        noise=sigma,
        scale=scale,
        method=f"full_tree_local({operator})",
        ladder_name=ladder_name,
    )


# ---------------------------------------------------------------------------
# Unified Continuous-L2 Grid Rank Kernel (for sparse_tree and biased_prune)
# ---------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _weighted_key(raw_delta: float, weight: float) -> float:
    if raw_delta > 0.0:
        return raw_delta * weight
    if raw_delta < 0.0:
        return raw_delta / weight
    return 0.0


@njit(cache=True, inline="always")
def _k_less(
    ka: float, la: int, ia: int, kb: float, lb: int, ib: int
) -> bool:
    if ka != kb:
        return ka < kb
    if la != lb:
        return la < lb
    return ia < ib


@njit(cache=True, inline="always")
def _k_sift_up(
    hk: np.ndarray,
    hl: np.ndarray,
    hi: np.ndarray,
    pos: np.ndarray,
    k: int,
    ck: float,
    cl: int,
    ci: int,
) -> None:
    while k > 0:
        par = (k - 1) // _D
        if not _k_less(ck, cl, ci, hk[par], hl[par], hi[par]):
            break
        hk[k] = hk[par]
        hl[k] = hl[par]
        hi[k] = hi[par]
        pos[hi[k]] = k
        k = par
    hk[k] = ck
    hl[k] = cl
    hi[k] = ci
    pos[ci] = k


@njit(cache=True, inline="always")
def _k_sift_down(
    hk: np.ndarray,
    hl: np.ndarray,
    hi: np.ndarray,
    pos: np.ndarray,
    k: int,
    ck: float,
    cl: int,
    ci: int,
    size: int,
) -> None:
    while True:
        c = _D * k + 1
        if c >= size:
            break
        best = c
        for e in range(c + 1, min(c + _D, size)):
            if _k_less(hk[e], hl[e], hi[e], hk[best], hl[best], hi[best]):
                best = e
        if not _k_less(hk[best], hl[best], hi[best], ck, cl, ci):
            break
        hk[k] = hk[best]
        hl[k] = hl[best]
        hi[k] = hi[best]
        pos[hi[k]] = k
        k = best
    hk[k] = ck
    hl[k] = cl
    hi[k] = ci
    pos[ci] = k


@njit(cache=True, inline="always")
def _chord_error(
    L: float, Suu: float, Sww: float, Suw: float, du: float, dw: float
) -> float:
    if du <= 0.0:
        return 0.0
    s = dw / du
    e = Sww - 2.0 * s * Suw + s * s * Suu
    return max(0.0, e)


@njit(cache=True, inline="always")
def _merged_error(
    tau: np.ndarray, y: np.ndarray, M: np.ndarray, p: int, i: int, q: int
) -> float:
    a = tau[i] - tau[p]
    b = y[i] - y[p]
    suu = M[p, _SUU] + M[i, _SUU] + 2.0 * a * M[i, _SU] + a * a * M[i, _L]
    sww = M[p, _SWW] + M[i, _SWW] + 2.0 * b * M[i, _SW] + b * b * M[i, _L]
    suw = M[p, _SUW] + M[i, _SUW] + a * M[i, _SW] + b * M[i, _SU] + a * b * M[i, _L]
    return _chord_error(
        M[p, _L] + M[i, _L], suu, sww, suw, tau[q] - tau[p], y[q] - y[p]
    )


@njit(cache=True)
def grid_rank_kernel(
    t_ns: np.ndarray,
    x: np.ndarray,
    g_ns: np.ndarray,
    y_g: np.ndarray,
    removable: np.ndarray,
    levels: np.ndarray,
    level_bias: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Bottom-up greedy removal over grid points (g_ns, y_g) using exact continuous-L2 moments
    against raw (t_ns, x). Returns (removal_order, sse_after_each_removal, initial_sse)."""
    m = len(g_ns)
    n = len(t_ns)
    t0 = g_ns[0]
    tau_g = (g_ns - t0).astype(np.float64) * 1e-9

    M = np.zeros((m, 8), dtype=np.float64)
    prv = np.empty(m, dtype=np.int64)
    nxt = np.empty(m, dtype=np.int64)
    for s in range(m):
        prv[s] = s - 1
        nxt[s] = s + 1

    # Accumulate continuous moments of (t_ns, x) into grid segments [g_ns[s], g_ns[s+1]]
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
                    xu = xa + (xb - xa) * (float(u - ta) / dt_in)
                    xv = xa + (xb - xa) * (float(v - ta) / dt_in)
                    u_loc = float(u - ga) * 1e-9
                    v_loc = float(v - ga) * 1e-9
                    du = v_loc - u_loc
                    w0 = xu - ya
                    w1 = xv - ya
                    M[cur_s, _L] += du
                    M[cur_s, _SU] += du * 0.5 * (u_loc + v_loc)
                    M[cur_s, _SW] += du * 0.5 * (w0 + w1)
                    M[cur_s, _SUU] += du * (u_loc * u_loc + u_loc * v_loc + v_loc * v_loc) / 3.0
                    M[cur_s, _SWW] += du * (w0 * w0 + w0 * w1 + w1 * w1) / 3.0
                    M[cur_s, _SUW] += du * (
                        2.0 * u_loc * w0 + u_loc * w1 + v_loc * w0 + 2.0 * v_loc * w1
                    ) / 6.0
            if tb <= gb:
                break
            cur_s += 1

    init_sse = 0.0
    for s in range(m - 1):
        if np.isfinite(y_g[s]) and np.isfinite(y_g[s + 1]):
            err = _chord_error(
                M[s, _L],
                M[s, _SUU],
                M[s, _SWW],
                M[s, _SUW],
                tau_g[s + 1] - tau_g[s],
                y_g[s + 1] - y_g[s],
            )
            M[s, _ERR] = err
            init_sse += err

    # Precompute level weights
    max_lvl = 0
    for i in range(m):
        if levels[i] > max_lvl:
            max_lvl = levels[i]
    weights = np.ones(max_lvl + 2, dtype=np.float64)
    if level_bias != 1.0:
        for l in range(1, max_lvl + 2):
            weights[l] = weights[l - 1] * level_bias

    hk = np.empty(m, dtype=np.float64)
    hl = np.empty(m, dtype=np.int64)
    hi = np.empty(m, dtype=np.int64)
    pos = np.full(m, -1, dtype=np.int64)
    size = 0
    for i in range(1, m - 1):
        if removable[i]:
            raw_d = _merged_error(tau_g, y_g, M, i - 1, i, i + 1) - M[i - 1, _ERR] - M[i, _ERR]
            lvl = max(0, levels[i])
            hk[size] = _weighted_key(raw_d, weights[lvl])
            hl[size] = lvl
            hi[size] = i
            pos[i] = size
            size += 1
    for k in range((size - 2) // _D, -1, -1):
        _k_sift_down(hk, hl, hi, pos, k, hk[k], hl[k], hi[k], size)

    order = np.empty(size, dtype=np.int64)
    sse_after = np.empty(size, dtype=np.float64)
    cur_sse = init_sse
    for r in range(size):
        i = hi[0]
        order[r] = i
        pos[i] = -1
        size -= 1
        if size > 0:
            _k_sift_down(hk, hl, hi, pos, 0, hk[size], hl[size], hi[size], size)
        p, q = prv[i], nxt[i]
        raw_d = _merged_error(tau_g, y_g, M, p, i, q) - M[p, _ERR] - M[i, _ERR]
        cur_sse += raw_d
        sse_after[r] = max(0.0, cur_sse)

        # Merge segment i into segment p
        a = tau_g[i] - tau_g[p]
        b = y_g[i] - y_g[p]
        Li, Sui, Swi = M[i, _L], M[i, _SU], M[i, _SW]
        M[p, _SUU] += M[i, _SUU] + 2.0 * a * Sui + a * a * Li
        M[p, _SWW] += M[i, _SWW] + 2.0 * b * Swi + b * b * Li
        M[p, _SUW] += M[i, _SUW] + a * Swi + b * Sui + a * b * Li
        M[p, _SU] += Sui + a * Li
        M[p, _SW] += Swi + b * Li
        M[p, _L] += Li
        M[p, _ERR] = _chord_error(
            M[p, _L], M[p, _SUU], M[p, _SWW], M[p, _SUW], tau_g[q] - tau_g[p], y_g[q] - y_g[p]
        )
        nxt[p] = q
        prv[q] = p
        for j in (p, q):
            k = pos[j]
            if k >= 0:
                rd = _merged_error(tau_g, y_g, M, prv[j], j, nxt[j]) - M[prv[j], _ERR] - M[j, _ERR]
                lvl = max(0, levels[j])
                key = _weighted_key(rd, weights[lvl])
                if _k_less(key, lvl, j, hk[k], hl[k], j):
                    _k_sift_up(hk, hl, hi, pos, k, key, lvl, j)
                else:
                    _k_sift_down(hk, hl, hi, pos, k, key, lvl, j, size)
    return order, sse_after, init_sse


def _rank_grid_select(
    t_ns: np.ndarray,
    x: np.ndarray,
    base_g_ns: np.ndarray,
    *,
    ladder: tuple[int, ...],
    ladder_name: str,
    method_name: str,
    operator: str,
    level_bias: float,
    anchor_step_ns: int | None,
    error_per_point: float | None,
    noise_floor: float,
    target_rmse: float | None,
    max_points: int | None,
    scale: float,
    sigma: float,
    dur_s: float,
) -> GridResult:
    """Shared selection logic over any base grid using grid_rank_kernel."""
    y_base = resample_interp(t_ns, x, base_g_ns)
    m = len(base_g_ns)
    levels = grid_levels(base_g_ns, ladder)

    # Determine required / non-removable vertices (endpoints, gap edges, min/max, optional anchors)
    removable = np.ones(m, dtype=np.bool_)
    removable[0] = False
    removable[m - 1] = False
    fin = np.isfinite(y_base)
    if np.any(fin):
        fin_idx = np.flatnonzero(fin)
        removable[fin_idx[int(np.argmin(y_base[fin]))]] = False
        removable[fin_idx[int(np.argmax(y_base[fin]))]] = False
    for i in range(m):
        if not fin[i]:
            removable[i] = False
            if i > 0:
                removable[i - 1] = False
            if i + 1 < m:
                removable[i + 1] = False
    if anchor_step_ns is not None:
        removable &= (base_g_ns % anchor_step_ns) != 0

    order, sse_after, init_sse = grid_rank_kernel(
        t_ns, x, base_g_ns, y_base, removable, levels, float(level_bias)
    )
    n_rem = len(order)
    min_k = m - n_rem
    # Build ascending k_curve from min_k to m
    sse_seq = np.empty(n_rem + 1, dtype=np.float64)
    sse_seq[0] = init_sse
    if n_rem > 0:
        sse_seq[1:] = sse_after
    rmse_desc = np.sqrt(np.maximum(sse_seq, 0.0) / dur_s) if dur_s > 0.0 else np.zeros_like(sse_seq)
    rmse_curve = rmse_desc[::-1]
    k_curve = np.arange(min_k, m + 1, dtype=np.int64)

    if error_per_point is None:
        error_per_point = default_error_per_point(len(t_ns))

    if target_rmse is not None:
        ok = np.flatnonzero(rmse_curve <= target_rmse)
        idx = int(ok[0]) if len(ok) else len(k_curve) - 1
    elif max_points is not None and error_per_point == 0.0:
        idx = int(np.clip(max_points - min_k, 0, len(k_curve) - 1))
    else:
        idx = stopping_index(k_curve, rmse_curve, scale, sigma, error_per_point, noise_floor)
        if max_points is not None and k_curve[idx] > max_points:
            idx = max(0, int(max_points) - min_k)

    k_keep = int(k_curve[idx])
    drop_cnt = m - k_keep
    keep_mask = np.ones(m, dtype=np.bool_)
    if drop_cnt > 0:
        keep_mask[order[:drop_cnt]] = False
    g_ns = base_g_ns[keep_mask]
    vals = apply_operator(operator, t_ns, x, g_ns)
    rmse, max_err = eval_piecewise_linear(t_ns, x, g_ns, vals)
    return GridResult(
        times=g_ns,
        values=vals,
        rmse=rmse,
        max_error=max_err,
        noise=sigma,
        scale=scale,
        method=method_name,
        ladder_name=ladder_name,
        k_curve=k_curve,
        rmse_curve=rmse_curve,
    )


def sparse_tree(
    t_ns: np.ndarray,
    x: np.ndarray,
    *,
    ladder: tuple[int, ...] = LADDER_1_5,
    ladder_name: str = "1_5",
    operator: str = "interp",
    error_per_point: float | None = None,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    target_rmse: float | None = None,
    max_points: int | None = None,
    anchor_step_ns: int | None = None,
    min_step_ns: int | None = None,
    init_factor: float = 0.5,
) -> GridResult:
    """Build a slightly finer full_tree, then collapse redundant siblings bottom-up."""
    t_ns = np.ascontiguousarray(t_ns, dtype=np.int64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    scale, sigma, dur_s = compute_scale_and_noise(t_ns, x)
    if error_per_point is None:
        error_per_point = default_error_per_point(len(t_ns))

    if target_rmse is not None:
        init_res = full_tree(
            t_ns,
            x,
            ladder=ladder,
            ladder_name=ladder_name,
            operator="interp",
            target_rmse=target_rmse * init_factor,
            min_step_ns=min_step_ns,
        )
    else:
        init_res = full_tree(
            t_ns,
            x,
            ladder=ladder,
            ladder_name=ladder_name,
            operator="interp",
            error_per_point=error_per_point * init_factor,
            noise_floor=noise_floor,
            max_points=max_points * 3 if max_points is not None else None,
            min_step_ns=min_step_ns,
        )
    tag = "sparse_anchored" if anchor_step_ns is not None else "sparse_tree"
    return _rank_grid_select(
        t_ns,
        x,
        init_res.times,
        ladder=ladder,
        ladder_name=ladder_name,
        method_name=f"{tag}({operator})",
        operator=operator,
        level_bias=1.0,
        anchor_step_ns=anchor_step_ns,
        error_per_point=error_per_point,
        noise_floor=noise_floor,
        target_rmse=target_rmse,
        max_points=max_points,
        scale=scale,
        sigma=sigma,
        dur_s=dur_s,
    )


def biased_prune(
    t_ns: np.ndarray,
    x: np.ndarray,
    *,
    ladder: tuple[int, ...] = LADDER_1_5,
    ladder_name: str = "1_5",
    operator: str = "interp",
    level_bias: float = 2.0,
    error_per_point: float | None = None,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    target_rmse: float | None = None,
    max_points: int | None = None,
    min_step_ns: int | None = None,
) -> GridResult:
    """Snap to finest ladder step, then bottom-up prune with coarseness preference (level_bias^level)."""
    t_ns = np.ascontiguousarray(t_ns, dtype=np.int64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    scale, sigma, dur_s = compute_scale_and_noise(t_ns, x)
    act = active_ladder(t_ns, ladder, min_step_ns=min_step_ns)
    finest = act[0]
    mids = _interior_multiples(int(t_ns[0]), int(t_ns[-1]), int(finest))
    base_g = np.concatenate([[t_ns[0]], mids, [t_ns[-1]]]).astype(np.int64)

    return _rank_grid_select(
        t_ns,
        x,
        base_g,
        ladder=ladder,
        ladder_name=ladder_name,
        method_name=f"biased_prune(b={level_bias:g},{operator})",
        operator=operator,
        level_bias=level_bias,
        anchor_step_ns=None,
        error_per_point=error_per_point,
        noise_floor=noise_floor,
        target_rmse=target_rmse,
        max_points=max_points,
        scale=scale,
        sigma=sigma,
        dur_s=dur_s,
    )


def uniform_grid(
    t_ns: np.ndarray,
    x: np.ndarray,
    *,
    ladder: tuple[int, ...] = LADDER_1_5,
    ladder_name: str = "1_5",
    operator: str = "interp",
    error_per_point: float | None = None,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    target_rmse: float | None = None,
    max_points: int | None = None,
    min_step_ns: int | None = None,
) -> GridResult:
    """Pick the coarsest fixed step on ``ladder`` meeting target_rmse or stopping rule."""
    t_ns = np.ascontiguousarray(t_ns, dtype=np.int64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    scale, sigma, _ = compute_scale_and_noise(t_ns, x)
    if error_per_point is None:
        error_per_point = default_error_per_point(len(t_ns))

    act = active_ladder(t_ns, ladder, min_step_ns=min_step_ns)
    candidates: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    # Evaluate from coarsest to finest so k_curve is ascending
    for step_ns in reversed(act):
        mids = _interior_multiples(int(t_ns[0]), int(t_ns[-1]), int(step_ns))
        g_ns = np.concatenate([[t_ns[0]], mids, [t_ns[-1]]]).astype(np.int64)
        vals = apply_operator(operator, t_ns, x, g_ns)
        rmse, max_err = eval_piecewise_linear(t_ns, x, g_ns, vals)
        candidates.append((g_ns, vals, rmse, max_err))

    k_curve = np.array([len(c[0]) for c in candidates], dtype=np.int64)
    rmse_curve = np.array([c[2] for c in candidates], dtype=np.float64)

    if target_rmse is not None:
        ok = np.flatnonzero(rmse_curve <= target_rmse)
        idx = int(ok[0]) if len(ok) else len(k_curve) - 1
    elif max_points is not None and error_per_point == 0.0:
        ok = np.flatnonzero(k_curve <= max_points)
        idx = int(ok[-1]) if len(ok) else 0
    else:
        idx = stopping_index(k_curve, rmse_curve, scale, sigma, error_per_point, noise_floor)
        if max_points is not None and k_curve[idx] > max_points:
            ok = np.flatnonzero(k_curve <= max_points)
            idx = int(ok[-1]) if len(ok) else 0

    g_ns, vals, rmse, max_err = candidates[idx]
    return GridResult(
        times=g_ns,
        values=vals,
        rmse=rmse,
        max_error=max_err,
        noise=sigma,
        scale=scale,
        method=f"uniform({operator})",
        ladder_name=ladder_name,
        k_curve=k_curve,
        rmse_curve=rmse_curve,
    )
