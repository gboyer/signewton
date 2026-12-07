// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Bottom-up point ranking, chord error accumulation, and local refinement kernels.

const HEAP_ARITY: usize = 4;

/// Cache-line aligned segment moments over local coordinates `(u = t - t_left, w = y - y_left)`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Segment {
    l: f64,
    su: f64,
    sw: f64,
    suu: f64,
    sww: f64,
    suw: f64,
    err: f64,
    _pad: f64,
}

/// `integral (w - s u)^2` over a span whose chord rises `dw` over `du`; 0 for a span of no duration.
#[inline(always)]
fn chord_error(suu: f64, sww: f64, suw: f64, du: f64, dw: f64) -> f64 {
    if du <= 0.0 {
        return 0.0;
    }
    let s = dw / du;
    let e = sww - 2.0 * s * suw + s * s * suu;
    if e > 0.0 {
        e
    } else {
        0.0
    }
}

/// `(key, index)` order: the lower key, then the lower index.
#[inline(always)]
fn less(ka: f64, ia: usize, kb: f64, ib: usize) -> bool {
    ka < kb || (ka == kb && ia < ib)
}

#[inline(always)]
fn sift_up(hk: &mut [f64], hi: &mut [usize], pos: &mut [usize], mut k: usize, ck: f64, ci: usize) {
    while k > 0 {
        let par = (k - 1) / HEAP_ARITY;
        if !less(ck, ci, hk[par], hi[par]) {
            break;
        }
        hk[k] = hk[par];
        hi[k] = hi[par];
        pos[hi[k]] = k;
        k = par;
    }
    hk[k] = ck;
    hi[k] = ci;
    pos[ci] = k;
}

#[inline(always)]
fn sift_down(
    hk: &mut [f64],
    hi: &mut [usize],
    pos: &mut [usize],
    mut k: usize,
    ck: f64,
    ci: usize,
    size: usize,
) {
    loop {
        let c = HEAP_ARITY * k + 1;
        if c >= size {
            break;
        }
        let mut best = c;
        let end = (c + HEAP_ARITY).min(size);
        for e in (c + 1)..end {
            if less(hk[e], hi[e], hk[best], hi[best]) {
                best = e;
            }
        }
        if !less(hk[best], hi[best], ck, ci) {
            break;
        }
        hk[k] = hk[best];
        hi[k] = hi[best];
        pos[hi[k]] = k;
        k = best;
    }
    hk[k] = ck;
    hi[k] = ci;
    pos[ci] = k;
}

/// Error of the chord `p -> q` over the segments `p -> i` and `i -> q` merged (without mutating).
#[inline(always)]
fn merged_error(tau: &[f64], y: &[f64], segs: &[Segment], p: usize, i: usize, q: usize) -> f64 {
    let a = tau[i] - tau[p];
    let b = y[i] - y[p];
    let si = &segs[i];
    let sp = &segs[p];
    let suu = sp.suu + si.suu + 2.0 * a * si.su + a * a * si.l;
    let sww = sp.sww + si.sww + 2.0 * b * si.sw + b * b * si.l;
    let suw = sp.suw + si.suw + a * si.sw + b * si.su + a * b * si.l;
    chord_error(suu, sww, suw, tau[q] - tau[p], y[q] - y[p])
}

/// Remove the removable points one at a time, always the one whose removal adds the least error
/// (tie-break: lower index).
///
/// Returns `(order, delta)` where `order` holds the points in removal order and `delta` holds what
/// each removal added to the integrated squared error. `tau` must be non-decreasing and `y` finite
/// wherever a removable point or its neighbours are.
pub fn rank_kernel(tau: &[f64], y: &[f64], removable: &[bool]) -> (Vec<usize>, Vec<f64>) {
    let n = tau.len();
    debug_assert_eq!(n, y.len());
    debug_assert_eq!(n, removable.len());

    let mut segs = vec![Segment::default(); n];
    let mut prv = Vec::with_capacity(n);
    let mut nxt = Vec::with_capacity(n);
    for j in 0..n {
        prv.push(j.wrapping_sub(1));
        nxt.push(j + 1);
    }
    for j in 0..n.saturating_sub(1) {
        let h = tau[j + 1] - tau[j];
        let d = y[j + 1] - y[j];
        segs[j] = Segment {
            l: h,
            su: h * h / 2.0,
            sw: h * d / 2.0,
            suu: h * h * h / 3.0,
            sww: h * d * d / 3.0,
            suw: h * h * d / 3.0,
            err: 0.0,
            _pad: 0.0,
        };
    }

    let mut hk = vec![0.0_f64; n];
    let mut hi = vec![0usize; n];
    let mut pos = vec![usize::MAX; n];
    let mut size = 0usize;

    if n >= 3 {
        for i in 1..(n - 1) {
            if removable[i] {
                hk[size] =
                    merged_error(tau, y, &segs, i - 1, i, i + 1) - segs[i - 1].err - segs[i].err;
                hi[size] = i;
                pos[i] = size;
                size += 1;
            }
        }
    }
    if size >= 2 {
        for k in (0..=(size - 2) / HEAP_ARITY).rev() {
            let ck = hk[k];
            let ci = hi[k];
            sift_down(&mut hk, &mut hi, &mut pos, k, ck, ci, size);
        }
    }

    let mut order = Vec::with_capacity(size);
    let mut delta = Vec::with_capacity(size);

    let total_removable = size;
    for _ in 0..total_removable {
        let i = hi[0];
        order.push(i);
        delta.push(hk[0]);
        pos[i] = usize::MAX;
        size -= 1;
        if size > 0 {
            let ck = hk[size];
            let ci = hi[size];
            sift_down(&mut hk, &mut hi, &mut pos, 0, ck, ci, size);
        }

        let p = prv[i];
        let q = nxt[i];
        let a = tau[i] - tau[p];
        let b = y[i] - y[p];
        let si = segs[i];
        let sp = &mut segs[p];
        sp.suu += si.suu + 2.0 * a * si.su + a * a * si.l;
        sp.sww += si.sww + 2.0 * b * si.sw + b * b * si.l;
        sp.suw += si.suw + a * si.sw + b * si.su + a * b * si.l;
        sp.su += si.su + a * si.l;
        sp.sw += si.sw + b * si.l;
        sp.l += si.l;
        sp.err = chord_error(sp.suu, sp.sww, sp.suw, tau[q] - tau[p], y[q] - y[p]);
        nxt[p] = q;
        prv[q] = p;

        for j in [p, q] {
            let k = pos[j];
            if k != usize::MAX {
                let key =
                    merged_error(tau, y, &segs, prv[j], j, nxt[j]) - segs[prv[j]].err - segs[j].err;
                if less(key, j, hk[k], j) {
                    sift_up(&mut hk, &mut hi, &mut pos, k, key, j);
                } else {
                    sift_down(&mut hk, &mut hi, &mut pos, k, key, j, size);
                }
            }
        }
    }

    (order, delta)
}

/// Computes `out[m - a] = error of chord a -> m` for every `m` in `(a, b]` (`forward == true`),
/// or of `m -> b` for every `m` in `[a, b)` (`forward == false`).
pub fn chord_errors(tau: &[f64], y: &[f64], a: usize, b: usize, out: &mut [f64], forward: bool) {
    let mut su = 0.0_f64;
    let mut sw = 0.0_f64;
    let mut suu = 0.0_f64;
    let mut sww = 0.0_f64;
    let mut suw = 0.0_f64;

    if forward {
        for m in (a + 1)..=b {
            let last = m - 1;
            let h = (tau[m] - tau[last]).abs();
            let u0 = (tau[last] - tau[a]).abs();
            let w0 = y[last] - y[a];
            let d = y[m] - y[last];
            su += h * u0 + h * h / 2.0;
            sw += h * w0 + h * d / 2.0;
            suu += h * (u0 * u0 + u0 * h + h * h / 3.0);
            sww += h * (w0 * w0 + w0 * d + d * d / 3.0);
            suw += h * (u0 * w0 + (u0 * d + w0 * h) / 2.0 + h * d / 3.0);
            let _ = (su, sw);
            out[m - a] = chord_error(suu, sww, suw, (tau[m] - tau[a]).abs(), y[m] - y[a]);
        }
    } else {
        for m in (a..b).rev() {
            let last = m + 1;
            let h = (tau[m] - tau[last]).abs();
            let u0 = (tau[last] - tau[b]).abs();
            let w0 = y[last] - y[b];
            let d = y[m] - y[last];
            su += h * u0 + h * h / 2.0;
            sw += h * w0 + h * d / 2.0;
            suu += h * (u0 * u0 + u0 * h + h * h / 3.0);
            sww += h * (w0 * w0 + w0 * d + d * d / 3.0);
            suw += h * (u0 * w0 + (u0 * d + w0 * h) / 2.0 + h * d / 3.0);
            let _ = (su, sw);
            out[m - a] = chord_error(suu, sww, suw, (tau[m] - tau[b]).abs(), y[m] - y[b]);
        }
    }
}

/// Move each kept point that isn't fixed to the position between its kept neighbours where the
/// two chords fit best, in order, for up to `passes` passes. Returns the number of passes made.
pub fn refine_kernel(
    tau: &[f64],
    y: &[f64],
    keep: &mut [usize],
    fixed: &[bool],
    passes: usize,
) -> usize {
    let n = tau.len();
    if keep.len() < 3 || passes == 0 {
        return 0;
    }
    let mut left = vec![0.0_f64; n];
    let mut right = vec![0.0_f64; n];

    for p in 0..passes {
        let mut moved = false;
        for j in 1..(keep.len() - 1) {
            let i = keep[j];
            if fixed[i] {
                continue;
            }
            let a = keep[j - 1];
            let b = keep[j + 1];
            if b - a < 3 {
                continue;
            }
            chord_errors(tau, y, a, b, &mut left, true);
            chord_errors(tau, y, a, b, &mut right, false);
            let mut best = i;
            let mut best_err = left[i - a] + right[i - a];
            for m in (a + 1)..b {
                let e = left[m - a] + right[m - a];
                if e < best_err {
                    best = m;
                    best_err = e;
                }
            }
            if best != i {
                keep[j] = best;
                moved = true;
            }
        }
        if !moved {
            return p + 1;
        }
    }
    passes
}
