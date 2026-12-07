// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Kernels for evaluating kept-subset error and enforcing `max_error` via farthest reach.

/// Distance of point `j` from the line `(tau[a], ya) -> (tau[b], yb)` (or vertical step span).
#[inline(always)]
fn deviation(tau: &[f64], y: &[f64], a: usize, b: usize, ya: f64, yb: f64, j: usize) -> f64 {
    let du = tau[b] - tau[a];
    if du <= 0.0 {
        let lo = ya.min(yb);
        let hi = ya.max(yb);
        return 0.0_f64.max(y[j] - hi).max(lo - y[j]);
    }
    (y[j] - (ya + (yb - ya) * ((tau[j] - tau[a]) / du))).abs()
}

/// Largest deviation of any input point strictly between kept points `a` and `b` from their chord.
#[inline]
fn worst_in_segment(tau: &[f64], y: &[f64], a: usize, b: usize) -> f64 {
    let mut best = 0.0_f64;
    for j in (a + 1)..b {
        best = best.max(deviation(tau, y, a, b, y[a], y[b], j));
    }
    best
}

/// Returns `(time-weighted MSE, max deviation)` of the piecewise-linear curve through `keep` at
/// values `c` (`y[keep]` or refit values) against `(tau, y)`, where `tau` spans `[0, 1]`.
pub fn errors_kernel(tau: &[f64], y: &[f64], keep: &[usize], c: &[f64]) -> (f64, f64) {
    debug_assert_eq!(keep.len(), c.len());
    let mut sq = 0.0_f64;
    let mut worst = 0.0_f64;

    for s in 0..keep.len().saturating_sub(1) {
        let a = keep[s];
        let b = keep[s + 1];
        let ya = c[s];
        let yb = c[s + 1];
        if !(ya.is_finite() && yb.is_finite()) {
            continue;
        }
        let du = tau[b] - tau[a];
        let slope = if du > 0.0 { (yb - ya) / du } else { 0.0 };
        let mut d0 = 0.0_f64;
        for j in a..=b {
            let d1 = if du > 0.0 {
                y[j] - ya - slope * (tau[j] - tau[a])
            } else {
                0.0
            };
            if j > a {
                sq += (tau[j] - tau[j - 1]) * (d0 * d0 + d0 * d1 + d1 * d1) / 3.0;
            }
            if a < j && j < b {
                worst = worst.max(deviation(tau, y, a, b, ya, yb, j));
            }
            d0 = d1;
        }
    }

    (sq.max(0.0), worst)
}

/// Farthest reach between kept points `a` and `b`, pushing intermediate anchors after `a` to `out`.
fn reach(tau: &[f64], y: &[f64], a: usize, b: usize, tol: f64, out: &mut Vec<usize>) {
    let mut anchor = a;
    loop {
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        let mut last = anchor + 1;
        let mut j = anchor + 1;
        while j <= b {
            let du = tau[j] - tau[anchor];
            if du <= 0.0 {
                break;
            }
            let s = (y[j] - y[anchor]) / du;
            if lo <= s && s <= hi {
                last = j;
            }
            lo = lo.max((y[j] - tol - y[anchor]) / du);
            hi = hi.min((y[j] + tol - y[anchor]) / du);
            if lo > hi {
                break;
            }
            j += 1;
        }
        if last >= b {
            return;
        }
        out.push(last);
        anchor = last;
    }
}

/// Splits every segment of `keep` (sorted) that strays further than `tol` from the input by
/// farthest reach, returning the augmented sorted kept indices.
pub fn max_error_kernel(tau: &[f64], y: &[f64], keep: &[usize], tol: f64) -> Vec<usize> {
    if keep.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(keep.len());
    for s in 0..(keep.len() - 1) {
        let a = keep[s];
        let b = keep[s + 1];
        out.push(a);
        if y[a].is_finite() && y[b].is_finite() && worst_in_segment(tau, y, a, b) > tol {
            reach(tau, y, a, b, tol, &mut out);
        }
    }
    out.push(keep[keep.len() - 1]);
    out
}
