// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Weighted quantile and 1%-trimmed time-weighted AAD scale estimation.

/// O(n) 3-way weighted quickselect in place on `(xs, ws)` with `sum(ws) == 1`.
///
/// Returns `inf { x : F(x) >= target }`.
pub fn weighted_quantile_inplace(xs: &mut [f64], ws: &mut [f64], target: f64) -> f64 {
    debug_assert_eq!(xs.len(), ws.len());
    if xs.is_empty() {
        return 0.0;
    }

    let mut lo: isize = 0;
    let mut hi: isize = xs.len() as isize - 1;
    let mut acc = 0.0_f64;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;

    while lo < hi {
        // Deterministic xorshift64 random pivot to avoid O(n^2) splits on structured inputs.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let span = (hi - lo + 1) as u64;
        let p = (lo as usize) + (state % span) as usize;
        let pivot = xs[p];

        let mut lt = lo;
        let mut i = lo;
        let mut gt = hi;
        let mut w_lt = 0.0_f64;
        let mut w_eq = 0.0_f64;

        while i <= gt {
            let iu = i as usize;
            let v = xs[iu];
            if v < pivot {
                let ltu = lt as usize;
                w_lt += ws[iu];
                xs.swap(ltu, iu);
                ws.swap(ltu, iu);
                lt += 1;
                i += 1;
            } else if v > pivot {
                let gtu = gt as usize;
                xs.swap(iu, gtu);
                ws.swap(iu, gtu);
                gt -= 1;
            } else {
                w_eq += ws[iu];
                i += 1;
            }
        }

        if target < acc + w_lt || (target == acc + w_lt && target == 0.0) {
            hi = lt - 1;
        } else if target > acc + w_lt + w_eq && gt < hi {
            acc += w_lt + w_eq;
            lo = gt + 1;
        } else if target <= acc + w_lt && lt > lo {
            hi = lt - 1;
        } else {
            return pivot;
        }
    }

    xs[lo as usize]
}

/// O(n) weighted median and 1%-trimmed time-weighted AAD scale on finite segments of `x_live`.
///
/// Uses half-scaled differences whenever `hi - lo` overflows `f64` so `|v - med|` never produces
/// `inf` or `0.0 * inf = NaN`.
pub fn trim_aad_scale(tau_live: &[f64], x_live: &[f64], lo: f64, hi: f64) -> (f64, f64) {
    debug_assert_eq!(tau_live.len(), x_live.len());
    let span = hi - lo;
    let half_scale = !span.is_finite();
    let fallback_span = if half_scale {
        0.5 * hi - 0.5 * lo
    } else {
        span
    };

    let m = x_live.iter().filter(|v| v.is_finite()).count();
    if m == 0 {
        return (0.0, fallback_span);
    }

    let mut xs = Vec::with_capacity(m);
    let mut ws = vec![0.0_f64; m];
    let mut w_sum = 0.0_f64;
    let mut prev_fin = false;

    for (i, &val) in x_live.iter().enumerate() {
        let fin = val.is_finite();
        if fin {
            let k = xs.len();
            xs.push(val);
            if prev_fin {
                let h = 0.5 * (tau_live[i] - tau_live[i - 1]);
                ws[k - 1] += h;
                ws[k] += h;
                w_sum += 2.0 * h;
            }
        }
        prev_fin = fin;
    }

    if !(w_sum > 0.0) {
        let inv = 1.0 / (m as f64);
        ws.fill(inv);
    } else {
        // Compact strictly positive weights so zero-weight points cannot sit on CDF flats.
        let mut pos = 0usize;
        let inv = 1.0 / w_sum;
        for j in 0..m {
            if ws[j] > 0.0 {
                xs[pos] = xs[j];
                ws[pos] = ws[j] * inv;
                pos += 1;
            }
        }
        xs.truncate(pos);
        ws.truncate(pos);
    }

    let q50 = weighted_quantile_inplace(&mut xs, &mut ws, 0.50);
    let q01 = weighted_quantile_inplace(&mut xs, &mut ws, 0.01);
    let q99 = weighted_quantile_inplace(&mut xs, &mut ws, 0.99);

    let (mul, unscale) = if half_scale { (0.5, 2.0) } else { (1.0, 1.0) };
    let scaled_med = mul * q50;

    if q01 < q99 {
        let mut w_le_01 = 0.0_f64;
        let mut w_lt_99 = 0.0_f64;
        let mut mid_sum = 0.0_f64;
        for (&v, &w) in xs.iter().zip(ws.iter()) {
            if v <= q01 {
                w_le_01 += w;
            } else if v < q99 {
                w_lt_99 += w;
                mid_sum += w * (mul * v - scaled_med).abs();
            }
        }
        w_lt_99 += w_le_01;
        let trim_num = mid_sum
            + (w_le_01 - 0.01).max(0.0) * (mul * q01 - scaled_med).abs()
            + (0.99 - w_lt_99).max(0.0) * (mul * q99 - scaled_med).abs();
        let trim_aad = unscale * (trim_num / 0.98);
        if trim_aad.is_finite() && trim_aad > 0.0 {
            return (q50, trim_aad);
        }
    }

    let mut aad = 0.0_f64;
    for (&v, &w) in xs.iter().zip(ws.iter()) {
        aad += w * (mul * v - scaled_med).abs();
    }
    aad *= unscale;
    if aad.is_finite() && aad > 0.0 {
        return (q50, aad);
    }
    (q50, fallback_span)
}
