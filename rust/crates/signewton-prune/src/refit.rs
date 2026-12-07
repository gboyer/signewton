// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Hat-function L2 refit kernel solving the pinned tridiagonal Gram system via Thomas algorithm.

/// Values at the kept points (`keep` sorted; `fixed[i]` pins point `i` to `y[i]`) whose
/// piecewise-linear interpolation minimizes time-weighted L2 error against `(tau, y)`.
pub fn refit_kernel(tau: &[f64], y: &[f64], keep: &[usize], fixed: &[bool]) -> Vec<f64> {
    let k = keep.len();
    if k == 0 {
        return Vec::new();
    }

    let mut diag = vec![0.0_f64; k];
    let mut off = vec![0.0_f64; k];
    let mut rhs = vec![0.0_f64; k];

    for s in 0..(k - 1) {
        let a = keep[s];
        let b = keep[s + 1];
        let w = tau[b] - tau[a];
        if w <= 0.0 || !(y[a].is_finite() && y[b].is_finite()) {
            continue;
        }
        for j in a..b {
            let h = tau[j + 1] - tau[j];
            let r0 = (tau[j] - tau[a]) / w;
            let r1 = (tau[j + 1] - tau[a]) / w;
            let l0 = 1.0 - r0;
            let l1 = 1.0 - r1;
            diag[s] += h * (l0 * l0 + l0 * l1 + l1 * l1) / 3.0;
            diag[s + 1] += h * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
            off[s] += h * (2.0 * l0 * r0 + l0 * r1 + l1 * r0 + 2.0 * l1 * r1) / 6.0;
            rhs[s] += h * (2.0 * l0 * y[j] + l0 * y[j + 1] + l1 * y[j] + 2.0 * l1 * y[j + 1]) / 6.0;
            rhs[s + 1] +=
                h * (2.0 * r0 * y[j] + r0 * y[j + 1] + r1 * y[j] + 2.0 * r1 * y[j + 1]) / 6.0;
        }
    }

    let mut lower = vec![0.0_f64; k];
    let mut upper = vec![0.0_f64; k];
    for s in 0..k {
        if fixed[keep[s]] || diag[s] <= 0.0 {
            diag[s] = 1.0;
            rhs[s] = y[keep[s]];
        } else {
            if s > 0 {
                lower[s] = off[s - 1];
            }
            if s + 1 < k {
                upper[s] = off[s];
            }
        }
    }

    for s in 1..k {
        if lower[s] != 0.0 {
            let m = lower[s] / diag[s - 1];
            diag[s] -= m * upper[s - 1];
            rhs[s] -= m * rhs[s - 1];
        }
    }

    let mut c = vec![0.0_f64; k];
    c[k - 1] = rhs[k - 1] / diag[k - 1];
    for s in (0..(k - 1)).rev() {
        let u = if upper[s] != 0.0 {
            upper[s] * c[s + 1]
        } else {
            0.0
        };
        c[s] = (rhs[s] - u) / diag[s];
    }
    c
}
