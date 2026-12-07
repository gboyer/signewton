// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Pure-Rust time-series pruning (`signewton.prune`) preserving piecewise-linear shape.

// Deliberate IEEE-754 NaN-rejecting guards: `!(x >= 0.0)` evaluates to `true` for `NaN`,
// matching Python's `not x >= 0` in numerical boundary checks.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod guard;
pub mod noise;
pub mod pipeline;
pub mod prune;
pub mod rank;
pub mod refit;
pub mod scale;

pub use pipeline::{
    encode_group, encode_tagged, prune_for_codec, EncodedPrunedGroup, EncodedPrunedTagged,
    PipelineError, PipelineOptions, PruneDiagnostics, PruneSeriesInput,
    DEFAULT_CODEC_TOLERANCE_RATIO, DEFAULT_MAX_ERROR_CODEC_FRACTION, MAX_AUTO_CODEC_FRACTION,
};
pub use prune::{
    default_error_per_point, prune, prune_axis, rank, rank_axis, PruneError, PruneOptions, Pruned,
    PrunedIndices, Ranking, RegularInterval, TimeAxis, DEFAULT_NOISE_FLOOR, ERROR_AT_A_TENTH,
    NOISE_MIN_POINTS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::{errors_kernel, max_error_kernel};
    use crate::noise::{
        estimate_prune_noise_f64, estimate_prune_noise_i64, estimate_prune_noise_u64,
    };
    use crate::scale::{trim_aad_scale, weighted_quantile_inplace};
    use std::f64::consts::PI;

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn uniform(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }

        fn normal(&mut self) -> f64 {
            let u1 = self.uniform().max(1e-300);
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }
    }

    fn exact_mse(t: &[f64], x: &[f64], keep: &[usize], values: Option<&[f64]>) -> f64 {
        let mut val_at = vec![0.0_f64; x.len()];
        match values {
            Some(vs) => {
                for (&k, &v) in keep.iter().zip(vs.iter()) {
                    val_at[k] = v;
                }
            }
            None => {
                for &k in keep {
                    val_at[k] = x[k];
                }
            }
        }
        let mut total = 0.0_f64;
        for s in 0..(keep.len() - 1) {
            let a = keep[s];
            let b = keep[s + 1];
            let va = val_at[a];
            let vb = val_at[b];
            if !(va.is_finite() && vb.is_finite()) {
                continue;
            }
            let du = t[b] - t[a];
            if du <= 0.0 {
                continue;
            }
            let slope = (vb - va) / du;
            for j in a..b {
                let h = t[j + 1] - t[j];
                if h == 0.0 {
                    continue;
                }
                let d0 = x[j] - (va + slope * (t[j] - t[a]));
                let d1 = x[j + 1] - (va + slope * (t[j + 1] - t[a]));
                total += h * (d0 * d0 + d0 * d1 + d1 * d1) / 3.0;
            }
        }
        total / (t[t.len() - 1] - t[0])
    }

    fn max_deviation(t: &[f64], x: &[f64], keep: &[usize], values: Option<&[f64]>) -> f64 {
        let mut val_at = vec![0.0_f64; x.len()];
        match values {
            Some(vs) => {
                for (&k, &v) in keep.iter().zip(vs.iter()) {
                    val_at[k] = v;
                }
            }
            None => {
                for &k in keep {
                    val_at[k] = x[k];
                }
            }
        }
        let mut worst = 0.0_f64;
        for s in 0..(keep.len() - 1) {
            let a = keep[s];
            let b = keep[s + 1];
            let va = val_at[a];
            let vb = val_at[b];
            if !(va.is_finite() && vb.is_finite()) {
                continue;
            }
            for j in (a + 1)..b {
                let d = if t[b] > t[a] {
                    (x[j] - (va + (vb - va) * (t[j] - t[a]) / (t[b] - t[a]))).abs()
                } else {
                    0.0_f64.max(x[j] - va.max(vb)).max(va.min(vb) - x[j])
                };
                worst = worst.max(d);
            }
        }
        worst
    }

    fn reference_trim_aad(t: &[f64], x: &[f64], lo: f64, hi: f64) -> (f64, Option<f64>, f64) {
        let n = x.len();
        let fin: Vec<bool> = x.iter().map(|v| v.is_finite()).collect();
        let mut w = vec![0.0_f64; n];
        for i in 0..(n - 1) {
            if fin[i] && fin[i + 1] {
                let half_dt = 0.5 * (t[i + 1] - t[i]);
                w[i] += half_dt;
                w[i + 1] += half_dt;
            }
        }
        let mut pairs: Vec<(f64, f64)> = x
            .iter()
            .zip(w.iter())
            .filter(|(&xv, _)| xv.is_finite())
            .map(|(&xv, &wv)| (xv, wv))
            .collect();
        let w_sum: f64 = pairs.iter().map(|p| p.1).sum();
        if !(w_sum > 0.0) {
            let inv = 1.0 / (pairs.len() as f64);
            for p in &mut pairs {
                p.1 = inv;
            }
        } else {
            for p in &mut pairs {
                p.1 /= w_sum;
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cw = Vec::with_capacity(pairs.len());
        let mut acc = 0.0_f64;
        for &(_, wv) in &pairs {
            acc += wv;
            cw.push(acc);
        }
        *cw.last_mut().unwrap() = 1.0;
        let j_med = cw.partition_point(|&c| c < 0.5);
        let ref_med = pairs[j_med].0;
        let tie_med = if j_med > 0 && (cw[j_med - 1] - 0.5).abs() < 1e-12 {
            Some(pairs[j_med - 1].0)
        } else {
            None
        };
        let mut ref_trim = 0.0_f64;
        let mut u_lo = 0.0_f64;
        for (idx, &(xv, _)) in pairs.iter().enumerate() {
            let u_hi = cw[idx];
            let ov = (u_hi.min(0.99) - u_lo.max(0.01)).max(0.0);
            ref_trim += ov * (xv - ref_med).abs();
            u_lo = u_hi;
        }
        ref_trim /= 0.98;
        let scale = if ref_trim > 0.0 {
            ref_trim
        } else {
            let aad: f64 = pairs
                .iter()
                .map(|&(xv, wv)| wv * (xv - ref_med).abs())
                .sum();
            if aad > 0.0 {
                aad
            } else {
                hi - lo
            }
        };
        (ref_med, tie_med, scale)
    }

    #[test]
    fn trim_aad_scale_matches_reference_and_fallbacks() {
        let mut rng = Rng::new(2026);
        let choices = [0.0, 0.25, 1.0, 5.0];
        for trial in 0..40 {
            let n = 5 + ((rng.next_u64() as usize) % 395);
            let mut t = Vec::with_capacity(n);
            let mut cur = 0.0_f64;
            for _ in 0..n {
                let u = rng.uniform();
                let step = if u < 0.1 {
                    choices[0]
                } else if u < 0.4 {
                    choices[1]
                } else if u < 0.8 {
                    choices[2]
                } else {
                    choices[3]
                };
                cur += step;
                t.push(cur);
            }
            if t[n - 1] == t[0] {
                t[n - 1] += 1.0;
            }
            let span_t = t[n - 1] - t[0];
            let t0 = t[0];
            for tv in &mut t {
                *tv = (*tv - t0) / span_t;
            }
            let mut x = Vec::with_capacity(n);
            for _ in 0..n {
                let val = match trial % 4 {
                    0 => 10.0 * rng.normal(),
                    1 => [-5.0, 0.0, 0.0, 0.0, 10.0][(rng.next_u64() as usize) % 5],
                    2 => 0.0,
                    _ => 100.0 + rng.normal(),
                };
                x.push(val);
            }
            if trial % 4 == 2 {
                let idx = (rng.next_u64() as usize) % n;
                x[idx] = 50.0;
            } else if trial % 4 == 3 {
                for xv in &mut x {
                    if rng.uniform() < 0.15 {
                        *xv = f64::NAN;
                    }
                }
            }
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            let mut fin_count = 0usize;
            for &xv in &x {
                if xv.is_finite() {
                    lo = lo.min(xv);
                    hi = hi.max(xv);
                    fin_count += 1;
                }
            }
            if fin_count < 2 || hi <= lo {
                continue;
            }
            let (med, scale) = trim_aad_scale(&t, &x, lo, hi);
            let (ref_med, tie_med, ref_scale) = reference_trim_aad(&t, &x, lo, hi);
            assert!(
                med == ref_med || tie_med == Some(med),
                "med={med} ref_med={ref_med} tie_med={tie_med:?}"
            );
            assert!(
                (scale - ref_scale).abs() <= 1e-12 * ref_scale.abs() + 1e-12,
                "scale={scale} ref_scale={ref_scale}"
            );
        }

        // All non-finite fallback.
        let t_all = [0.0, 0.5, 1.0];
        let x_nan = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        assert_eq!(trim_aad_scale(&t_all, &x_nan, 2.0, 7.0), (0.0, 5.0));

        // Zero-duration span fallback when all finite points share zero time weight.
        let t_zero = [0.0, 0.0, 0.0, 0.0];
        let x_zero = [1.0, 2.0, 3.0, 10.0];
        let (med_z, scale_z) = trim_aad_scale(&t_zero, &x_zero, 1.0, 10.0);
        assert!(med_z.is_finite() && scale_z > 0.0);

        // Weighted quantile boundary targets 0.0 and 1.0.
        let mut xs = [3.0, 1.0, 2.0, 1.0];
        let mut ws = [0.25, 0.25, 0.25, 0.25];
        assert_eq!(weighted_quantile_inplace(&mut xs, &mut ws, 0.0), 1.0);
        let mut xs2 = [3.0, 1.0, 2.0, 1.0];
        let mut ws2 = [0.25, 0.25, 0.25, 0.25];
        assert_eq!(weighted_quantile_inplace(&mut xs2, &mut ws2, 1.0), 3.0);
    }

    #[test]
    fn rank_rmse_nested_and_refine_match_brute_force() {
        let mut rng = Rng::new(7);
        let n = 300;
        let mut t = Vec::with_capacity(n);
        let mut cur = 1_790_035_200_000_000_000_i64;
        let mut x = Vec::with_capacity(n);
        let mut rw = 0.0_f64;
        for i in 0..n {
            cur += (1 + (rng.next_u64() % 19) as i64) * 1_000_000_000;
            rw += rng.normal();
            t.push(cur);
            x.push(rw + 5.0 * (i as f64 / 30.0).sin());
        }
        let tau: Vec<f64> = t.iter().map(|&tv| (tv - t[0]) as f64).collect();

        let r = rank(&t, &x, None).unwrap();
        assert_eq!(r.gaps, 0);
        assert_eq!(r.intervals, 0);
        assert_eq!(r.min_points(), 4);

        let mut prev = r.top(r.min_points());
        for k in [r.min_points(), 5, 20, 50, 150, 299, 300] {
            let keep = r.top(k);
            assert_eq!(keep.len(), k);
            let want = exact_mse(&tau, &x, &keep, None).sqrt() / r.span();
            let got = r.relative_rmse(k);
            assert!((got - want).abs() <= 1e-9 * want + 1e-12);
            if k > r.min_points() {
                for p in &prev {
                    assert!(keep.contains(p));
                }
            }
            prev = keep;
        }

        let curve = r.relative_rmse_all();
        assert!(curve[..r.min_points()].iter().all(|v| v.is_nan()));
        assert_eq!(curve[n], 0.0);

        for k in [10, 40, 120] {
            let keep = r.top(k);
            let better = r.refine(&keep, 2);
            assert_eq!(better.len(), k);
            assert!(better.windows(2).all(|w| w[1] > w[0]));
            for req in r.required() {
                assert!(better.contains(&req));
            }
            let (e_keep, _) = r.errors(&keep, None);
            let (e_better, _) = r.errors(&better, None);
            assert!(e_better <= e_keep + 1e-12);
            let want_better = exact_mse(&tau, &x, &better, None).sqrt() / r.span();
            assert!((e_better - want_better).abs() <= 1e-9 * want_better + 1e-12);
        }
    }

    #[test]
    fn lossless_rewind_and_noise_floor_multiplier() {
        let n = 400usize;
        let min_pts = 4usize;
        let len = n - min_pts + 1;
        let mut curve = vec![0.0_f64; len];
        for (i, v) in curve[..6].iter_mut().enumerate() {
            *v = 5.0 - (5.0 - 1.2) * (i as f64) / 5.0;
        }
        curve[6] = 1.03;
        for v in &mut curve[7..56] {
            *v = 1.045;
        }
        curve[56] = 1.03;
        let tail_len = len - 57;
        for (i, v) in curve[57..].iter_mut().enumerate() {
            *v = 0.99 * (1.0 - (i as f64) / ((tail_len - 1) as f64));
        }
        let sq_err: Vec<f64> = curve.iter().rev().map(|&v| v * v).collect();
        let r = Ranking::from_parts(
            n,
            0,
            0,
            (0..min_pts).collect(),
            (min_pts..n).collect(),
            sq_err,
            Vec::new(),
            vec![0.0; n],
            (0..n).collect(),
            1.0,
            1.0,
            n,
            0.0,
            1.0,
        );

        assert_eq!(r.count(Some(0.002), DEFAULT_NOISE_FLOOR).unwrap(), 10);
        assert_eq!(r.count(Some(0.0045), 1.0).unwrap(), 10);
        assert_eq!(r.count(Some(0.002), 1.0).unwrap(), 61);
        assert_eq!(r.count(Some(0.0), DEFAULT_NOISE_FLOOR).unwrap(), n);
        assert_eq!(
            r.count(Some(f64::INFINITY), DEFAULT_NOISE_FLOOR).unwrap(),
            min_pts
        );

        let k_12 = r.count(Some(0.002), 1.2).unwrap();
        let k_105 = r.count(Some(0.002), 1.05).unwrap();
        let k_10 = r.count(Some(0.002), 1.0).unwrap();
        let k_05 = r.count(Some(0.002), 0.5).unwrap();
        let k_00 = r.count(Some(0.002), 0.0).unwrap();
        assert!(k_12 <= k_105 && k_105 <= k_10 && k_10 <= k_05 && k_05 <= k_00);
    }

    #[test]
    fn refit_and_max_error_relax_match_requirements() {
        let mut rng = Rng::new(11);
        let n = 150usize;
        let t: Vec<i64> = (0..n as i64).map(|i| i * 10).collect();
        let mut x: Vec<f64> = (0..n)
            .map(|i| 1e6 + 5.0 * (i as f64 / 12.0).sin() + 0.1 * rng.normal())
            .collect();
        x[60..65].fill(f64::NAN);

        let plain = prune(&t, &x, &PruneOptions::default()).unwrap();
        let refitted = prune(
            &t,
            &x,
            &PruneOptions {
                refit: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(refitted.times, plain.times);
        assert!(refitted.rmse <= plain.rmse + 1e-12);
        let pos_60 = refitted.times.binary_search(&600).unwrap();
        assert!(refitted.values[pos_60].is_nan());
        assert!(refitted
            .values
            .iter()
            .enumerate()
            .all(|(i, v)| i == pos_60 || v.is_finite()));

        // max_error + tight max_points triggers _relax.
        let t_clean: Vec<i64> = (0..200).collect();
        let x_clean: Vec<f64> = (0..200)
            .map(|i| (i as f64 / 7.0).sin() * 4.0 + 0.3 * rng.normal())
            .collect();
        let tight = prune(
            &t_clean,
            &x_clean,
            &PruneOptions {
                max_error: Some(0.05),
                max_points: Some(12),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tight.len() <= 12);
        assert!(!tight.max_error_met);
        assert!(tight.max_points_met);
        assert!(tight.max_error > 0.05);

        // Zero max_error with enough points meets bound exactly.
        let exact = prune(
            &t_clean,
            &x_clean,
            &PruneOptions {
                error_per_point: Some(f64::INFINITY),
                max_error: Some(0.5),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(exact.max_error_met);
        assert!(exact.max_error <= 0.5 * (1.0 + 1e-12));
    }

    #[test]
    fn gaps_vertical_steps_and_errors_kernel() {
        // Non-finite gap runs and kind transitions.
        let t: Vec<i64> = (0..30).collect();
        let mut x: Vec<f64> = (0..30).map(|i| (i as f64 / 3.0).sin()).collect();
        x[5..9].fill(f64::NAN);
        x[12] = f64::INFINITY;
        x[13..15].fill(f64::NAN);
        x[29] = f64::NAN;

        let r = rank(&t, &x, None).unwrap();
        let req = r.required();
        for idx in [0, 4, 5, 9, 11, 12, 13, 15, 28, 29] {
            assert!(req.contains(&idx), "missing required {idx}");
        }
        let rem = r.removed();
        for interior in [6, 7, 8, 14] {
            assert!(!req.contains(&interior));
            assert!(!rem.contains(&interior));
        }

        let p = prune(&t, &x, &PruneOptions::default()).unwrap();
        assert!(p.rmse.is_finite() && p.max_error.is_finite());
        assert!(p.values[p.len() - 1].is_nan());

        // Vertical steps (repeated timestamps).
        let t_step = [0_i64, 1, 1, 2, 3, 3, 3, 4, 5, 6];
        let x_step = [0.0, 0.0, 4.0, 4.0, 1.0, 3.0, 0.0, 0.0, 2.0, 0.0];
        let r_step = rank(&t_step, &x_step, None).unwrap();
        let tau_step: Vec<f64> = t_step.iter().map(|&v| v as f64).collect();
        for k in r_step.min_points()..=r_step.n {
            let keep = r_step.top(k);
            let want = exact_mse(&tau_step, &x_step, &keep, None).sqrt() / r_step.span();
            assert!((r_step.relative_rmse(k) - want).abs() <= 1e-12);
        }
        for tol in [0.1, 0.5, 1.5] {
            let (keep, _) = r_step
                .select(Some(f64::INFINITY), None, Some(tol), DEFAULT_NOISE_FLOOR)
                .unwrap();
            let (_, worst_rel) = r_step.errors(&keep, None);
            assert!(worst_rel * r_step.span() <= tol + 1e-12);
            assert!(max_deviation(&tau_step, &x_step, &keep, None) <= tol + 1e-12);
        }

        // Direct errors_kernel + max_error_kernel sanity on vertical step.
        let tau_v = [0.0, 0.5, 0.5, 0.5, 1.0];
        let y_v = [0.0, 0.0, 1.0, 0.4, 1.0];
        let keep_v = [0, 1, 3, 4];
        let (_, w) = errors_kernel(&tau_v, &y_v, &keep_v, &[0.0, 0.0, 0.4, 1.0]);
        assert!((w - 0.6).abs() < 1e-12);
        let fixed_v = max_error_kernel(&tau_v, &y_v, &[0, 4], 0.1);
        assert!(fixed_v.contains(&1) && fixed_v.contains(&2) && fixed_v.contains(&3));
    }

    #[test]
    fn negative_timestamps_with_regular_intervals_and_u64() {
        // Pre-1970 negative timestamps: div_euclid floors toward -inf like Python floor_divide.
        let t_neg = [-13_i64, -10, -7, -1, 0, 2, 9, 10, 14];
        let x_neg = [3.0, 1.0, 4.0, 0.5, 2.0, 5.0, 1.5, 2.5, 0.0];
        // Intervals of 10: [-20, -10): {-13: idx 0}; [-10, 0): {-10: idx 1, -7: idx 2 (max=4), -1: idx 3 (min=0.5)};
        // [0, 10): {0: idx 4, 2: idx 5 (max=5), 9: idx 6 (min=1.5)}; [10, 20): {10: idx 7, 14: idx 8}
        let r = rank(&t_neg, &x_neg, Some(10)).unwrap();
        assert_eq!(r.required(), vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);

        // Pre-1970 negative timestamps with gaps and non-finite intervals.
        let t_gap = [-19_i64, -18, -15, -12, -5, -2, 3, 8];
        let x_gap = [f64::NAN, f64::NAN, 10.0, 2.0, f64::NAN, 7.0, 1.0, 4.0];
        // Live indices: 0 (nan), 2 (10.0), 3 (2.0), 4 (nan), 5 (7.0), 6 (1.0), 7 (4.0)
        // [-20, -10): first live=0, min=3 (2.0), max=2 (10.0)
        // [-10, 0): first live=4, min/max=5 (7.0)
        // [0, 10): first live=6 (min=1.0), max=7 (4.0)
        let r_gap = rank(&t_gap, &x_gap, Some(10)).unwrap();
        assert_eq!(r_gap.required(), vec![0, 2, 3, 4, 5, 6, 7]);
        assert_eq!(r_gap.gaps, 0);

        // Check gaps vs intervals attribution when a point is both in base/interval and gap.
        let t_attr: Vec<i64> = (0..20).collect();
        let mut x_attr: Vec<f64> = (0..20).map(|i| (i as f64 / 3.0).sin()).collect();
        x_attr[5] = f64::NAN;
        let r_no_iv = rank(&t_attr, &x_attr, None).unwrap();
        let r_iv = rank(&t_attr, &x_attr, Some(5)).unwrap();
        assert!(r_iv.gaps <= r_no_iv.gaps);
        assert_eq!(r_iv.min_points(), 4 + r_iv.intervals + r_iv.gaps);

        // UInt64 axis with RegularInterval::Float at epoch scale.
        let t_u64: Vec<u64> = (0..10).map(|i| 1_790_035_200_000_000_000_u64 + i).collect();
        let x_u64: Vec<f64> = (0..10).map(|i| (i as f64).sin()).collect();
        let r_u64 = rank_axis(
            TimeAxis::UInt64(&t_u64),
            &x_u64,
            Some(RegularInterval::Float(5.0)),
        )
        .unwrap();
        assert!(r_u64.required().contains(&5));
    }

    #[test]
    fn extreme_magnitudes_stay_finite() {
        let n = 1000usize;
        let t: Vec<f64> = (0..n).map(|i| i as f64 / ((n - 1) as f64)).collect();

        // 1e160 outlier on unit sine.
        let mut x1: Vec<f64> = t.iter().map(|&u| (2.0 * PI * 5.0 * u).sin()).collect();
        x1[500] = 1e160;
        let r1 = rank_axis(TimeAxis::Float64(&t), &x1, None).unwrap();
        assert!(r1.span().is_finite() && (r1.span() - 2.0 / PI).abs() < 0.05);
        assert!(r1.relative_rmse_all()[r1.min_points()..]
            .iter()
            .all(|v| v.is_finite()));
        let p1 = prune_axis(
            TimeAxis::Float64(&t),
            &x1,
            None,
            None,
            None,
            false,
            DEFAULT_NOISE_FLOOR,
            None,
        )
        .unwrap();
        assert!(p1.rmse.is_finite() && p1.max_error.is_finite());
        assert!(p1.values.iter().all(|v| v.is_finite()));

        // -1e308 + 1e300 * sin + 1e308 outlier.
        let mut x2: Vec<f64> = t
            .iter()
            .map(|&u| -1e308 + 1e300 * (2.0 * PI * 5.0 * u).sin())
            .collect();
        x2[500] = 1e308;
        let r2 = rank_axis(TimeAxis::Float64(&t), &x2, None).unwrap();
        let expected_span = 1e300 * 2.0 / PI;
        assert!(r2.span().is_finite() && (r2.span() - expected_span).abs() / expected_span < 0.05);
        let p2 = prune_axis(
            TimeAxis::Float64(&t),
            &x2,
            None,
            None,
            Some(1e299),
            false,
            DEFAULT_NOISE_FLOOR,
            None,
        )
        .unwrap();
        assert!(p2.rmse.is_finite() && p2.max_error.is_finite());
        assert!(p2.max_error <= 1e299 * (1.0 + 1e-12));
    }

    #[test]
    fn degenerate_short_constant_and_validation_errors() {
        for (t, x, expected_len) in [
            (vec![], vec![], 0usize),
            (vec![0_i64], vec![1.0], 1usize),
            (vec![0, 1], vec![1.0, 2.0], 2usize),
            (vec![0, 1, 2], vec![3.0, 3.0, 3.0], 2usize),
            (vec![5, 5, 5, 5], vec![1.0, 2.0, 3.0, 4.0], 2usize),
            (vec![5, 5, 5, 5], vec![1.0, 4.0, 0.0, 2.0], 4usize),
        ] {
            let p = prune(&t, &x, &PruneOptions::default()).unwrap();
            assert_eq!(p.len(), expected_len);
            assert_eq!(p.rmse, 0.0);
            assert_eq!(p.max_error, 0.0);
            assert!(p.rmse_met && p.max_error_met && p.max_points_met);
        }

        assert_eq!(
            prune(&[0, 1], &[1.0], &PruneOptions::default()),
            Err(PruneError::LengthMismatch {
                times: 2,
                values: 1
            })
        );
        assert_eq!(
            prune(&[0, 2, 1], &[0.0; 3], &PruneOptions::default()),
            Err(PruneError::NonDecreasingTimes)
        );
        assert_eq!(
            rank_axis(TimeAxis::Float64(&[0.0, f64::NAN, 2.0]), &[0.0; 3], None),
            Err(PruneError::NonFiniteTimes)
        );
        assert_eq!(
            prune(
                &[0, 1, 2, 3, 4],
                &[0.0; 5],
                &PruneOptions {
                    max_points: Some(3),
                    ..Default::default()
                }
            ),
            Err(PruneError::InvalidMaxPoints {
                max_points: 3,
                min_required: 4
            })
        );
        assert_eq!(
            prune(
                &[0, 1, 2, 3],
                &[0.0; 4],
                &PruneOptions {
                    max_error: Some(-1.0),
                    ..Default::default()
                }
            ),
            Err(PruneError::InvalidMaxError)
        );
        assert_eq!(
            prune(
                &[0, 1, 2, 3],
                &[0.0; 4],
                &PruneOptions {
                    noise_floor: f64::INFINITY,
                    ..Default::default()
                }
            ),
            Err(PruneError::InvalidNoiseFloor)
        );
        assert_eq!(
            prune(
                &[0, 1, 2, 3],
                &[0.0; 4],
                &PruneOptions {
                    error_per_point: Some(-0.1),
                    ..Default::default()
                }
            ),
            Err(PruneError::InvalidErrorPerPoint)
        );
        assert_eq!(
            prune(
                &[0, 1, 2, 3],
                &[0.0; 4],
                &PruneOptions {
                    refit: true,
                    include_regular_intervals: Some(2),
                    ..Default::default()
                }
            ),
            Err(PruneError::RefitWithRegularIntervals)
        );
        assert_eq!(
            rank(&[], &[], Some(0)),
            Err(PruneError::NonPositiveInterval)
        );
        assert_eq!(
            rank_axis(
                TimeAxis::Float64(&[]),
                &[],
                Some(RegularInterval::Float(f64::NAN))
            ),
            Err(PruneError::NonPositiveInterval)
        );
    }

    #[test]
    fn noise_wrappers_handle_regular_irregular_and_wide_u64() {
        let mut rng = Rng::new(77);
        let n = 2000usize;
        let y_noisy: Vec<f64> = (0..n)
            .map(|i| 10.0 * (2.0 * PI * (i as f64) / 25.0).sin() + 0.5 * rng.normal())
            .collect();

        let t_i64: Vec<i64> = (0..n as i64).map(|i| (i - 1000) * 1_000_000_000).collect();
        let tau_i64: Vec<f64> = (0..n).map(|i| (i as f64) * 1e9).collect();
        let sigma_i64 = estimate_prune_noise_i64(&t_i64, &tau_i64, &y_noisy);
        assert!((sigma_i64 - 0.5).abs() < 0.08, "sigma_i64={sigma_i64}");

        let t_epoch: Vec<f64> = (0..n).map(|i| 1.7e9 + (i as f64) * 0.01).collect();
        let tau_epoch: Vec<f64> = t_epoch.iter().map(|&v| v - t_epoch[0]).collect();
        let sigma_f64 = estimate_prune_noise_f64(&t_epoch, &tau_epoch, &y_noisy);
        assert!((sigma_f64 - sigma_i64).abs() < 1e-12);

        let step_wide: u64 = 1u64 << 52;
        let t_u64: Vec<u64> = (0..n as u64).map(|i| i * step_wide).collect();
        let tau_u64: Vec<f64> = (0..n).map(|i| (i as f64) * (step_wide as f64)).collect();
        let sigma_u64 = estimate_prune_noise_u64(&t_u64, &tau_u64, &y_noisy);
        assert!((sigma_u64 - sigma_i64).abs() < 1e-12);

        // Wide irregular u64 (>= 2^62) uses ticks_from_tau fallback cleanly.
        let mut t_u64_irreg = Vec::with_capacity(n);
        for (i, &base) in t_u64.iter().enumerate() {
            let jitter = rng.next_u64() % (1u64 << 50);
            let val = base + jitter;
            let prev = if i > 0 { t_u64_irreg[i - 1] } else { 0 };
            t_u64_irreg.push(val.max(prev));
        }
        let tau_u64_irreg: Vec<f64> = t_u64_irreg
            .iter()
            .map(|&v| (v - t_u64_irreg[0]) as f64)
            .collect();
        let y_white: Vec<f64> = (0..n).map(|_| 2.0 * rng.normal()).collect();
        let sigma_u64_irreg = estimate_prune_noise_u64(&t_u64_irreg, &tau_u64_irreg, &y_white);
        assert!(
            (sigma_u64_irreg - 2.0).abs() < 0.25,
            "sigma_u64_irreg={sigma_u64_irreg}"
        );
    }

    fn linear_interp_max_error(
        orig_t: &[i64],
        orig_x: &[f64],
        kept_t: &[i64],
        kept_x: &[f64],
    ) -> f64 {
        let mut worst = 0.0_f64;
        let mut k = 0usize;
        for (&ti, &xi) in orig_t.iter().zip(orig_x.iter()) {
            while k + 1 < kept_t.len() && kept_t[k + 1] < ti {
                k += 1;
            }
            let pred = if ti == kept_t[k] {
                kept_x[k]
            } else if k + 1 < kept_t.len() && ti == kept_t[k + 1] {
                kept_x[k + 1]
            } else {
                let dt = (kept_t[k + 1] - kept_t[k]) as f64;
                if dt == 0.0 {
                    kept_x[k]
                } else {
                    kept_x[k] + (kept_x[k + 1] - kept_x[k]) * ((ti - kept_t[k]) as f64) / dt
                }
            };
            worst = worst.max((xi - pred).abs());
        }
        worst
    }

    #[test]
    fn codec_tolerance_and_as_series_input_rules() {
        let mut rng = Rng::new(42);
        let n = 300usize;
        let t: Vec<i64> = (0..n as i64).map(|i| 1_700_000_000 + i).collect();
        let x: Vec<f64> = (0..n)
            .map(|i| 10.0 * (i as f64 / 20.0).sin() + 0.1 * rng.normal())
            .collect();

        let p = prune(&t, &x, &PruneOptions::default()).unwrap();
        assert!(p.rmse > 0.0);
        let tol = p
            .codec_tolerance(DEFAULT_CODEC_TOLERANCE_RATIO, None)
            .unwrap();
        assert!((tol - DEFAULT_CODEC_TOLERANCE_RATIO * p.rmse).abs() < 1e-12);
        assert_eq!(p.codec_tolerance(0.0, None).unwrap(), 0.0);

        let si = p.as_series_input(DEFAULT_CODEC_TOLERANCE_RATIO).unwrap();
        assert_eq!(si.absolute_tolerance, tol);
        assert_eq!(si.noise_floor_sigma, Some(0.0));

        // Zero RMSE -> 0.0 tolerance.
        let x_const = vec![3.0; 20];
        let p_const = prune(&t[..20], &x_const, &PruneOptions::default()).unwrap();
        assert_eq!(p_const.rmse, 0.0);
        assert_eq!(p_const.codec_tolerance(0.35, None).unwrap(), 0.0);

        // include_regular_intervals -> 0.0 tolerance.
        let p_iv = prune(
            &t,
            &x,
            &PruneOptions {
                include_regular_intervals: Some(60),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p_iv.codec_tolerance(0.35, None).unwrap(), 0.0);

        // max_error slack capping (stored and overridden).
        let tight_me = 0.25;
        let p_me = prune(
            &t,
            &x,
            &PruneOptions {
                max_error: Some(tight_me),
                ..Default::default()
            },
        )
        .unwrap();
        let capped = p_me.codec_tolerance(10.0, None).unwrap();
        assert!(capped <= (tight_me - p_me.max_error).max(0.0) + 1e-15);
        assert_eq!(p.codec_tolerance(10.0, Some(p.max_error)).unwrap(), 0.0);

        // Invalid ratio / max_error.
        assert_eq!(
            p.codec_tolerance(-0.1, None),
            Err(PruneError::InvalidCodecToleranceRatio)
        );
        assert_eq!(
            p.codec_tolerance(f64::NAN, None),
            Err(PruneError::InvalidCodecToleranceRatio)
        );
        assert_eq!(
            p.codec_tolerance(0.35, Some(-0.1)),
            Err(PruneError::InvalidMaxError)
        );
    }

    #[test]
    fn pipeline_90_10_max_error_guarantee_and_mixed_encode() {
        use signewton_codec::{
            decode_group, BlockSizing, EncodeOptions, Params, SeriesOrder, TaggedOptions, TimeUnit,
        };

        let mut rng = Rng::new(999);
        let n = 1000usize;
        let t: Vec<i64> = (0..n as i64).map(|i| 1_700_000_000 + i).collect();
        // Noisy signal with sigma = 1.0: tests both max_error < sigma and max_error > sigma.
        let noisy: Vec<f64> = (0..n)
            .map(|i| 50.0 + 15.0 * (i as f64 / 40.0).sin() + 1.0 * rng.normal())
            .collect();

        for &me in &[0.4, 2.0] {
            let enc = encode_group(
                &t,
                &noisy,
                TimeUnit::Seconds,
                BlockSizing::Fixed(256),
                &PruneOptions {
                    max_error: Some(me),
                    ..Default::default()
                },
                &PipelineOptions::default(),
                &EncodeOptions::default()
                    .with_params(Params::default().with_noise_floor_sigma(1.0))
                    .with_tag("noisy"),
            )
            .unwrap();
            assert!(enc.diagnostics.max_error_met);
            assert_eq!(enc.diagnostics.max_error_exceeded, None);
            let dec = decode_group(&enc.group.payload).unwrap();
            let dec_times = dec.times.as_deref().unwrap();
            let err = linear_interp_max_error(&t, &noisy, dec_times, &dec.values);
            assert!(
                err <= me * (1.0 + 1e-12),
                "max_error={me} violated end-to-end: err={err}"
            );
        }

        // Mixed tagged group: pruned series + raw pass-through series with explicit block_sizes.
        let raw_vals: Vec<f64> = (0..400).map(|i| (i % 50) as f64 * 0.1).collect();
        let raw_t = &t[..400];
        let enc_tagged = encode_tagged(
            &[
                (
                    "pruned_sig",
                    PruneSeriesInput::new_pruned(&noisy, &t).with_prune(Some(PruneOptions {
                        max_error: Some(0.5),
                        ..Default::default()
                    })),
                ),
                (
                    "raw_sig",
                    PruneSeriesInput::new_raw(&raw_vals, raw_t)
                        .with_block_sizes(&[200, 200])
                        .with_tolerance(0.01)
                        .with_noise_floor_sigma(0.0),
                ),
            ],
            TimeUnit::Seconds,
            &TaggedOptions::default().with_order(SeriesOrder::Input),
        )
        .unwrap();

        let dec_tagged = decode_group(&enc_tagged.group.payload).unwrap();
        assert!(enc_tagged.diagnostics[0].as_ref().unwrap().max_error_met);
        assert_eq!(
            enc_tagged.diagnostics[0]
                .as_ref()
                .unwrap()
                .max_error_exceeded,
            None
        );
        assert!(enc_tagged.diagnostics[1].is_none());
        let views = dec_tagged.series().unwrap();
        assert_eq!(views[0].tag, "pruned_sig");
        assert_eq!(views[1].tag, "raw_sig");
        let err_pruned =
            linear_interp_max_error(&t, &noisy, views[0].times.unwrap(), views[0].values);
        assert!(err_pruned <= 0.5 * (1.0 + 1e-12), "err={err_pruned}");
        for (&orig, &rec) in raw_vals.iter().zip(views[1].values.iter()) {
            assert!((orig - rec).abs() <= 0.01 + 1e-12);
        }

        // Invalid PipelineOptions rejected.
        assert_eq!(
            PipelineOptions::default()
                .with_max_error_codec_fraction(1.0)
                .validate(),
            Err(PruneError::InvalidMaxErrorCodecFraction)
        );
        assert_eq!(
            PipelineOptions::default()
                .with_max_error_codec_fraction(-0.1)
                .validate(),
            Err(PruneError::InvalidMaxErrorCodecFraction)
        );
        assert_eq!(
            PipelineOptions::default()
                .with_codec_tolerance_ratio(-0.1)
                .validate(),
            Err(PruneError::InvalidCodecToleranceRatio)
        );

        // Direct 90/10 split equivalence: prune_for_codec(max_error=e) matches prune(0.9*e).
        let e_split = 0.8;
        let p_90 = prune(
            &t,
            &noisy,
            &PruneOptions {
                max_error: Some(0.9 * e_split),
                ..Default::default()
            },
        )
        .unwrap();
        let (p_direct, tol_direct) = prune_for_codec(
            &t,
            &noisy,
            &PruneOptions {
                max_error: Some(e_split),
                ..Default::default()
            },
            &PipelineOptions::default(),
        )
        .unwrap();
        assert_eq!(p_direct.times, p_90.times);
        assert_eq!(p_direct.values, p_90.values);
        let expected_tol =
            (DEFAULT_CODEC_TOLERANCE_RATIO * p_90.rmse).min((e_split - p_90.max_error).max(0.0));
        assert!((tol_direct - expected_tol).abs() < 1e-12);

        // Relaxed max_points under 90/10 split recomputes max_error_met against caller's `e`:
        // construct `e` so 0.9*e forces relaxation to ~m inside (0.9*e, e).
        let smooth: Vec<f64> = (0..300)
            .map(|i| 10.0 * (2.0 * PI * (i as f64) / 75.0).sin())
            .collect();
        let t_s: Vec<i64> = (0..300).collect();
        let tight_cap = 16usize;
        let p_ref = prune(
            &t_s,
            &smooth,
            &PruneOptions {
                max_points: Some(tight_cap),
                max_error: Some(0.01),
                ..Default::default()
            },
        )
        .unwrap();
        let e_discrim = p_ref.max_error / 0.95;
        let (p_split, tol_split) = prune_for_codec(
            &t_s,
            &smooth,
            &PruneOptions {
                max_points: Some(tight_cap),
                max_error: Some(e_discrim),
                ..Default::default()
            },
            &PipelineOptions::default(),
        )
        .unwrap();
        assert!(
            p_split.max_error > 0.9 * e_discrim * (1.0 + 1e-12) && p_split.max_error < e_discrim,
            "expected relaxed max_error in (0.9*e, e), got {} for e={}",
            p_split.max_error,
            e_discrim
        );
        assert!(p_split.max_error_met);
        assert!(
            tol_split > 0.0 && tol_split <= (e_discrim - p_split.max_error) + 1e-12,
            "tol_split={tol_split}, e={e_discrim}, max_error={}",
            p_split.max_error
        );

        // time_error != 0.0 rejected when pruning.
        let err_te = encode_group(
            &t,
            &noisy,
            TimeUnit::Seconds,
            BlockSizing::Fixed(256),
            &PruneOptions::default(),
            &PipelineOptions::default(),
            &EncodeOptions::default().with_params(Params::default().with_time_error(0.05)),
        );
        assert!(err_te.is_err());
    }

    #[test]
    fn codec_floor_and_end_to_end_overshoot_helpers() {
        use crate::pipeline::{
            bits_divisor, end_to_end_max_error, global_codec_floor, max_block_codec_floor,
            measure_max_error_exceeded, prune_indices_for_codec_with_bits,
        };
        use signewton_codec::{
            decode_group, BlockSizing, EncodeOptions, FluxError, Params, SeriesOrder,
            TaggedOptions, TimeUnit,
        };
        use std::cell::Cell;

        // 1. bits_divisor values
        assert_eq!(bits_divisor(16), 65_535.0);
        assert_eq!(bits_divisor(20), 65_535.0);
        assert_eq!(bits_divisor(15), 32_767.5);
        assert_eq!(bits_divisor(8), 255.5);
        assert_eq!(bits_divisor(1), 1.5);

        // 2. max_block_codec_floor & global_codec_floor
        let vals = [0.0, 10.0, 5.0, f64::NAN, 100.0, 100.0, -50.0, 150.0];
        let floor = max_block_codec_floor(&vals, &[4, 2, 2], 16);
        assert!((floor - 200.0 / 65_535.0).abs() < 1e-15);
        assert!((global_codec_floor(&vals, 16) - 200.0 / 65_535.0).abs() < 1e-15);
        assert_eq!(max_block_codec_floor(&[7.0, 7.0, 7.0], &[3], 16), 0.0);
        let extreme_floor = max_block_codec_floor(&[-1e308, 1e308], &[2], 16);
        assert!(extreme_floor.is_finite() && extreme_floor > 0.0);

        // 3. end_to_end_max_error: interior interp, shifted vertices, duplicate t, NaNs, extremes
        let orig_t = [0_i64, 1, 2, 2, 3, 4];
        let orig_v = [0.0, 0.5, 1.0, 3.0, f64::NAN, 4.0];
        let kept = [0usize, 2, 3, 5];
        let decoded = [0.0, 1.2, 3.0, 4.0];
        let e2e = end_to_end_max_error(&orig_t, &orig_v, &kept, &decoded);
        assert!((e2e - 0.2).abs() < 1e-12, "e2e={e2e}");
        let e2e_extreme =
            end_to_end_max_error(&[0, 1, 2], &[-1e300, 0.0, 1e300], &[0, 2], &[-1e300, 1e300]);
        assert!(e2e_extreme.is_finite());

        // 4. measure_max_error_exceeded: fast paths must not decode; !pruned_max_error_met/refit decode; no false positives
        let called = Cell::new(false);
        let panic_decode = || -> Result<Vec<f64>, FluxError> {
            called.set(true);
            Err(FluxError::InvalidFormat("should not decode".to_string()))
        };
        assert_eq!(
            measure_max_error_exceeded(
                &[0, 1, 2],
                &[0.0, 0.0, 10.0],
                &[0, 2],
                &[0.0, 10.0],
                0.5,
                &[2],
                16,
                false,
                None,
                true,
                false,
                panic_decode,
            )
            .unwrap(),
            None
        );
        // floor = 10/65535 ~= 1.5e-4 <= slack = 0.5
        assert_eq!(
            measure_max_error_exceeded(
                &[0, 1, 2],
                &[0.0, 4.9, 10.0],
                &[0, 2],
                &[0.0, 10.0],
                0.5,
                &[2],
                16,
                false,
                Some(1.0),
                true,
                false,
                panic_decode,
            )
            .unwrap(),
            None
        );
        assert!(!called.get(), "fast paths must not invoke decode_fn");

        // !pruned_max_error_met ALWAYS decodes and reports true e2e overshoot when actual > E
        let relax_exceeded = measure_max_error_exceeded(
            &[0, 1, 2],
            &[0.0, 0.0, 10.0],
            &[0, 2],
            &[0.0, 10.0],
            5.0,
            &[2],
            16,
            false,
            Some(1.0),
            false,
            false,
            || Ok(vec![0.0, 10.0]),
        )
        .unwrap();
        assert!((relax_exceeded.unwrap() - 5.0).abs() < 1e-12);

        // refit=true decodes even when floor <= slack, catching vertex shifts past E
        let refit_exceeded = measure_max_error_exceeded(
            &[0, 1, 2],
            &[0.0, 5.0, 10.0],
            &[0, 1, 2],
            &[0.0, 5.4, 10.0],
            0.2,
            &[3],
            16,
            false,
            Some(0.3),
            true,
            true,
            || Ok(vec![0.0, 5.4, 10.0]),
        )
        .unwrap();
        assert!((refit_exceeded.unwrap() - 0.4).abs() < 1e-12);

        // Zero false positives when pruned_max_error + vertex_err > E yet true e2e <= E
        let fp_t = [0_i64, 1, 2];
        let fp_v = [0.0, 5.99, 10.0];
        let fp_kept = [0usize, 2];
        let no_fp = measure_max_error_exceeded(
            &fp_t,
            &fp_v,
            &fp_kept,
            &[0.0, 10.0],
            0.99,
            &[2],
            8,
            false,
            Some(1.0),
            true,
            false,
            || Ok(vec![0.0, 10.05]),
        )
        .unwrap();
        assert_eq!(no_fp, None, "must not report exceeded when true e2e <= E");

        let tp = measure_max_error_exceeded(
            &fp_t,
            &fp_v,
            &fp_kept,
            &[0.0, 10.0],
            0.99,
            &[2],
            8,
            false,
            Some(1.0),
            true,
            false,
            || Ok(vec![0.0, 9.8]),
        )
        .unwrap();
        assert!((tp.unwrap() - 1.09).abs() < 1e-12, "tp={tp:?}");

        // 5. Pressure sensor regime (0..10 bar, E=0.001): reserve widens from 0.1*E to global_floor so E holds!
        let n_p = 2000usize;
        let ts_p: Vec<i64> = (0..n_p as i64).map(|i| 1_700_000_000 + i).collect();
        let pressure: Vec<f64> = (0..n_p)
            .map(|i| 5.0 + 5.0 * (2.0 * PI * (i as f64) / 400.0).sin())
            .collect();
        let enc_p = encode_group(
            &ts_p,
            &pressure,
            TimeUnit::Seconds,
            BlockSizing::Fixed(256),
            &PruneOptions {
                max_error: Some(0.001),
                ..Default::default()
            },
            &PipelineOptions::default(),
            &EncodeOptions::default(),
        )
        .unwrap();
        assert!(enc_p.diagnostics.max_error_met);
        assert_eq!(enc_p.diagnostics.max_error_exceeded, None);
        assert!(enc_p.diagnostics.pruned_max_error <= 0.001);
        let dec_p = decode_group(&enc_p.group.payload).unwrap();
        let err_p = linear_interp_max_error(
            &ts_p,
            &pressure,
            dec_p.times.as_deref().unwrap(),
            &dec_p.values,
        );
        assert!(err_p <= 0.001 + 1e-12, "pressure err={err_p} > 0.001");

        // Floor reserve also applies with codec_tolerance_ratio=0 and with include_regular_intervals
        let enc_p_r0 = encode_group(
            &ts_p,
            &pressure,
            TimeUnit::Seconds,
            BlockSizing::Fixed(256),
            &PruneOptions {
                max_error: Some(0.001),
                ..Default::default()
            },
            &PipelineOptions::default().with_codec_tolerance_ratio(0.0),
            &EncodeOptions::default(),
        )
        .unwrap();
        assert!(enc_p_r0.diagnostics.max_error_met);
        assert_eq!(enc_p_r0.diagnostics.max_error_exceeded, None);

        let enc_p_iv = encode_group(
            &ts_p,
            &pressure,
            TimeUnit::Seconds,
            BlockSizing::Fixed(256),
            &PruneOptions {
                max_error: Some(0.001),
                include_regular_intervals: Some(600),
                ..Default::default()
            },
            &PipelineOptions::default(),
            &EncodeOptions::default(),
        )
        .unwrap();
        assert!(enc_p_iv.diagnostics.max_error_met);
        assert_eq!(enc_p_iv.diagnostics.max_error_exceeded, None);

        // 6. 50/50 cap & codec-floor exceedance reporting: global_floor > 0.5*E stops reserve at 0.5*E
        let amp1000: Vec<f64> = (0..n_p)
            .map(|i| 1000.0 * ((i as f64) / 40.0).sin())
            .collect();
        let e_cap = 0.04; // global_floor ~= 2000/65535 ~= 0.0305 > 0.5 * 0.04 = 0.02
        let (p_cap, _) = prune_indices_for_codec_with_bits(
            &ts_p,
            &amp1000,
            &PruneOptions {
                max_error: Some(e_cap),
                ..Default::default()
            },
            &PipelineOptions::default(),
            16,
        )
        .unwrap();
        let p_half = prune(
            &ts_p,
            &amp1000,
            &PruneOptions {
                max_error: Some(0.5 * e_cap),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p_cap.values, p_half.values, "reserve must cap at 50/50");

        let e_tight = 0.005;
        let enc_over = encode_group(
            &ts_p,
            &amp1000,
            TimeUnit::Seconds,
            BlockSizing::Fixed(256),
            &PruneOptions {
                max_error: Some(e_tight),
                ..Default::default()
            },
            &PipelineOptions::default(),
            &EncodeOptions::default(),
        )
        .unwrap();
        assert!(!enc_over.diagnostics.max_error_met);
        let dec_over = decode_group(&enc_over.group.payload).unwrap();
        let real_err = linear_interp_max_error(
            &ts_p,
            &amp1000,
            dec_over.times.as_deref().unwrap(),
            &dec_over.values,
        );
        assert!(real_err > e_tight);
        let reported = enc_over.diagnostics.max_error_exceeded.unwrap();
        assert!(
            (reported - real_err).abs() < 1e-12,
            "reported={reported} vs real={real_err}"
        );

        let enc_tag_over = encode_tagged(
            &[(
                "OV",
                PruneSeriesInput::new_pruned(&amp1000, &ts_p).with_prune(Some(PruneOptions {
                    max_error: Some(e_tight),
                    ..Default::default()
                })),
            )],
            TimeUnit::Seconds,
            &TaggedOptions::default()
                .with_block_sizing(BlockSizing::Fixed(256))
                .with_order(SeriesOrder::Input),
        )
        .unwrap();
        let diag_ov = enc_tag_over.diagnostics[0].as_ref().unwrap();
        assert!(!diag_ov.max_error_met);
        assert!((diag_ov.max_error_exceeded.unwrap() - real_err).abs() < 1e-12);

        // 7. Pruner-caused unmet max_error (tight max_points) is also reported in diagnostics
        let mut rng2 = Rng::new(77);
        let noisy2: Vec<f64> = (0..400)
            .map(|i| 10.0 * ((i as f64) / 15.0).sin() + 0.8 * rng2.normal())
            .collect();
        let ts2: Vec<i64> = (0..400).collect();
        let enc_relax = encode_group(
            &ts2,
            &noisy2,
            TimeUnit::Seconds,
            BlockSizing::Fixed(256),
            &PruneOptions {
                max_error: Some(0.5),
                max_points: Some(20),
                ..Default::default()
            },
            &PipelineOptions::default(),
            &EncodeOptions::default(),
        )
        .unwrap();
        assert!(!enc_relax.diagnostics.max_error_met);
        let dec_relax = decode_group(&enc_relax.group.payload).unwrap();
        let err_relax = linear_interp_max_error(
            &ts2,
            &noisy2,
            dec_relax.times.as_deref().unwrap(),
            &dec_relax.values,
        );
        assert!(err_relax > 0.5);
        assert!((enc_relax.diagnostics.max_error_exceeded.unwrap() - err_relax).abs() < 1e-12);

        // Ensure Params import isn't needed if not constructed here.
        let _ = Params::default();
    }
}
