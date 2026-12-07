// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Property and randomized fuzz tests for `signewton_prune` and `signewton_prune::pipeline`.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use signewton_codec::{decode_group, BlockSizing, EncodeOptions, Params, TaggedOptions, TimeUnit};
use signewton_prune::pipeline::{
    encode_group, encode_tagged, max_block_codec_floor, PipelineOptions, PruneDiagnostics,
    PruneSeriesInput,
};
use signewton_prune::{
    prune_axis, rank_axis, PruneOptions, RegularInterval, TimeAxis, DEFAULT_NOISE_FLOOR,
};

struct SplitMix64(u64);

impl SplitMix64 {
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

    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + ((self.next_u64() as usize) % (hi - lo))
    }

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo) as u64;
        lo + (self.next_u64() % span) as i64
    }

    fn bool(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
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

fn fuzz_iters() -> usize {
    std::env::var("SIGNEWTON_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(150)
}

fn fuzz_seed() -> u64 {
    std::env::var("SIGNEWTON_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0x516E_E070_9912_3456)
}

fn gen_values(rng: &mut SplitMix64, n: usize) -> Vec<f64> {
    match rng.range_usize(0, 7) {
        0 => vec![rng.normal() * 10.0; n], // constant
        1 => (0..n)
            .map(|i| 10.0 * ((i as f64) * 0.07).sin() + 0.2 * rng.normal())
            .collect(),
        2 => (0..n).map(|i| ((i as f64) * 0.1).round() / 10.0).collect(),
        3 => {
            // Gaps (NaN, +inf, -inf) mixed into sine.
            let mut v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.1).sin()).collect();
            let gaps = rng.range_usize(1, 5);
            for _ in 0..gaps {
                if n == 0 {
                    break;
                }
                let start = rng.range_usize(0, n);
                let len = rng.range_usize(1, 12).min(n - start);
                let fill = match rng.range_usize(0, 3) {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    _ => f64::NEG_INFINITY,
                };
                for slot in &mut v[start..start + len] {
                    *slot = fill;
                }
            }
            v
        }
        4 => {
            // Extreme magnitudes.
            let scale = if rng.bool(1, 2) { 1e300 } else { 1e-300 };
            (0..n).map(|_| rng.normal() * scale).collect()
        }
        5 => (0..n).map(|_| rng.normal()).collect(), // pure white noise
        _ => {
            // Steps + bursts.
            let mut v = Vec::with_capacity(n);
            let mut cur = 0.0_f64;
            for _ in 0..n {
                if rng.bool(1, 20) {
                    cur += rng.normal() * 25.0;
                }
                v.push(cur + rng.normal() * 0.1);
            }
            v
        }
    }
}

fn brute_max_dev_f64(tau_orig: &[f64], x: &[f64], kept_idx: &[usize], kept_vals: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for s in 0..kept_idx.len().saturating_sub(1) {
        let a = kept_idx[s];
        let b = kept_idx[s + 1];
        let va = kept_vals[s];
        let vb = kept_vals[s + 1];
        if !(va.is_finite() && vb.is_finite()) {
            continue;
        }
        let du = tau_orig[b] - tau_orig[a];
        for j in (a + 1)..b {
            let d = if du > 0.0 {
                let alpha = (tau_orig[j] - tau_orig[a]) / du;
                let pred = va * (1.0 - alpha) + vb * alpha;
                (x[j] - pred).abs()
            } else {
                let lo = va.min(vb);
                let hi = va.max(vb);
                0.0_f64.max(x[j] - hi).max(lo - x[j])
            };
            worst = worst.max(d);
        }
    }
    worst
}

#[test]
fn prop_prune_axis_invariants_across_axes_and_options() {
    let iters = fuzz_iters();
    let mut rng = SplitMix64::new(fuzz_seed());

    for iter in 0..iters {
        let n = if rng.bool(1, 15) {
            rng.range_usize(0, 6)
        } else {
            rng.range_usize(6, 400)
        };
        let vals = gen_values(&mut rng, n);
        let refit = rng.bool(1, 4);
        let epp = match rng.range_usize(0, 4) {
            0 => None,
            1 => Some(0.0),
            2 => Some(f64::INFINITY),
            _ => Some(rng.uniform() * 0.05),
        };
        let max_points = if rng.bool(1, 2) || n < 4 {
            None
        } else {
            Some(rng.range_usize(n.min(4), n + 10))
        };
        let max_error = if rng.bool(1, 2) {
            None
        } else {
            Some(rng.uniform() * 5.0)
        };
        let noise_floor = if rng.bool(1, 3) {
            0.0
        } else {
            DEFAULT_NOISE_FLOOR
        };
        let use_iv = !refit && n > 0 && rng.bool(1, 4);

        let kind = rng.range_usize(0, 3);
        let (res, tau_orig, required_from_rank, wanted, min_pts) = match kind {
            0 => {
                // Signed i64 (including negative start and occasional vertical steps).
                let mut ts = Vec::with_capacity(n);
                let mut cur = rng.range_i64(-10_000, 10_000);
                let regular = rng.bool(1, 2);
                let step = rng.range_i64(1, 100);
                for i in 0..n {
                    ts.push(cur);
                    if i + 1 < n {
                        if regular {
                            cur += step;
                        } else if rng.bool(1, 12) {
                            // duplicate timestamp (vertical step)
                        } else {
                            cur += rng.range_i64(1, 200);
                        }
                    }
                }
                let iv = use_iv.then(|| RegularInterval::Int(rng.range_i64(10, 500)));
                let r = rank_axis(TimeAxis::Int64(&ts), &vals, iv)
                    .unwrap_or_else(|e| panic!("iter {iter}: rank_axis i64 failed: {e}"));
                let wanted = r.count(epp, noise_floor).unwrap();
                let res = prune_axis(
                    TimeAxis::Int64(&ts),
                    &vals,
                    epp,
                    max_points,
                    max_error,
                    refit,
                    noise_floor,
                    iv,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: prune_axis i64 failed: {e}"));
                let tau: Vec<f64> = ts
                    .iter()
                    .map(|&v| (v.wrapping_sub(ts.first().copied().unwrap_or(0)) as u64) as f64)
                    .collect();
                (res, tau, r.required(), wanted, r.min_points())
            }
            1 => {
                // Wide u64.
                let mut ts = Vec::with_capacity(n);
                let mut cur = (1u64 << 61) + (rng.next_u64() % 1_000_000);
                for i in 0..n {
                    ts.push(cur);
                    if i + 1 < n {
                        cur = cur.saturating_add(1 + (rng.next_u64() % 500));
                    }
                }
                let iv = use_iv.then(|| RegularInterval::Int(rng.range_i64(10, 1000)));
                let r = rank_axis(TimeAxis::UInt64(&ts), &vals, iv)
                    .unwrap_or_else(|e| panic!("iter {iter}: rank_axis u64 failed: {e}"));
                let wanted = r.count(epp, noise_floor).unwrap();
                let res = prune_axis(
                    TimeAxis::UInt64(&ts),
                    &vals,
                    epp,
                    max_points,
                    max_error,
                    refit,
                    noise_floor,
                    iv,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: prune_axis u64 failed: {e}"));
                let tau: Vec<f64> = ts
                    .iter()
                    .map(|&v| (v - ts.first().copied().unwrap_or(0)) as f64)
                    .collect();
                (res, tau, r.required(), wanted, r.min_points())
            }
            _ => {
                // Float64 timestamps.
                let mut ts = Vec::with_capacity(n);
                let mut cur = (rng.uniform() - 0.5) * 1000.0;
                for i in 0..n {
                    ts.push(cur);
                    if i + 1 < n && !rng.bool(1, 15) {
                        cur += rng.uniform() * 10.0 + 1e-6;
                    }
                }
                let iv = use_iv.then(|| RegularInterval::Float(rng.uniform() * 50.0 + 1.0));
                let r = rank_axis(TimeAxis::Float64(&ts), &vals, iv)
                    .unwrap_or_else(|e| panic!("iter {iter}: rank_axis f64 failed: {e}"));
                let wanted = r.count(epp, noise_floor).unwrap();
                let res = prune_axis(
                    TimeAxis::Float64(&ts),
                    &vals,
                    epp,
                    max_points,
                    max_error,
                    refit,
                    noise_floor,
                    iv,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: prune_axis f64 failed: {e}"));
                let t0 = ts.first().copied().unwrap_or(0.0);
                let tau: Vec<f64> = ts.iter().map(|&v| v - t0).collect();
                (res, tau, r.required(), wanted, r.min_points())
            }
        };

        assert_eq!(res.indices.len(), res.values.len(), "iter {iter}");
        if n == 0 {
            assert!(res.indices.is_empty());
            continue;
        }
        // Strictly increasing indices in 0..n.
        for w in res.indices.windows(2) {
            assert!(w[0] < w[1], "iter {iter}: indices not strictly increasing");
        }
        assert!(*res.indices.last().unwrap() < n, "iter {iter}: index oob");

        // All required indices from rank_axis must be retained.
        let kept_set: BTreeSet<usize> = res.indices.iter().copied().collect();
        for req in required_from_rank {
            assert!(
                kept_set.contains(&req),
                "iter {iter}: missing required index {req}"
            );
        }
        assert!(res.rmse >= 0.0, "iter {iter}");
        assert!(res.max_error >= 0.0, "iter {iter}");
        if let Some(mp) = max_points {
            assert_eq!(res.max_points_met, res.indices.len() <= mp, "iter {iter}");
            if mp < min_pts {
                assert_eq!(res.rmse_met, wanted == min_pts, "iter {iter}");
            } else if max_error.is_none() {
                assert_eq!(res.rmse_met, wanted <= mp, "iter {iter}");
            }
        } else {
            assert!(
                res.rmse_met,
                "iter {iter}: unconstrained max_points should meet rmse"
            );
        }
        if let Some(me) = max_error {
            assert_eq!(
                res.max_error_met,
                res.max_error <= me * (1.0 + 1e-12),
                "iter {iter}: max_error_met={}, max_error={}, me={me}",
                res.max_error_met,
                res.max_error
            );
            if res.max_error_met {
                assert!(
                    res.max_error <= me * (1.0 + 1e-12),
                    "iter {iter}: max_error_met contradicts max_error={} > {me}",
                    res.max_error
                );
            }
            if max_points.is_none()
                && !refit
                && res.span.is_finite()
                && res.span < 1e100
                && me >= 1e-6 * res.span.max(1.0)
            {
                assert!(
                    res.max_error_met,
                    "iter {iter}: unconstrained should meet max_error={me}"
                );
            }
        } else {
            assert!(res.max_error_met, "iter {iter}");
        }

        // Brute-force max_error verification across ALL regimes (including gaps and refit).
        let brute = brute_max_dev_f64(&tau_orig, &vals, &res.indices, &res.values);
        let scale = res.max_error.max(brute).max(1.0);
        assert!(
            (res.max_error - brute).abs() <= 1e-9 * scale + 1e-12,
            "iter {iter}: max_error={} vs brute={brute}",
            res.max_error
        );
    }
}

/// Independent two-pointer interpolation evaluator over decoded `(dec_times, dec_vals)` (does
/// not share code with `pipeline::end_to_end_max_error` and handles non-finite gaps).
fn independent_e2e_max_error(
    orig_times: &[i64],
    orig_vals: &[f64],
    dec_times: &[i64],
    dec_vals: &[f64],
) -> f64 {
    if dec_times.is_empty() {
        return 0.0;
    }
    let mut worst = 0.0_f64;
    let mut s = 0usize;
    for (&ot, &ov) in orig_times.iter().zip(orig_vals.iter()) {
        if !ov.is_finite() {
            continue;
        }
        while s + 1 < dec_times.len() && dec_times[s + 1] <= ot {
            s += 1;
        }
        if ot == dec_times[s] {
            let dv = dec_vals[s];
            if dv.is_finite() {
                worst = worst.max((ov - dv).abs());
            }
        } else if ot > dec_times[s] && s + 1 < dec_times.len() {
            let va = dec_vals[s];
            let vb = dec_vals[s + 1];
            if va.is_finite() && vb.is_finite() {
                let dt = (dec_times[s + 1] - dec_times[s]) as f64;
                let alpha = (ot - dec_times[s]) as f64 / dt;
                let pred = va * (1.0 - alpha) + vb * alpha;
                worst = worst.max((ov - pred).abs());
            }
        }
    }
    worst
}

#[allow(clippy::too_many_arguments)]
fn check_pipeline_e2e_bounds(
    iter: usize,
    label: &str,
    orig_times: &[i64],
    orig_vals: &[f64],
    dec_times: &[i64],
    dec_vals: &[f64],
    dec_block_sizes: &[i64],
    me: Option<f64>,
    refit: bool,
    diag: &PruneDiagnostics,
) {
    let Some(e) = me else {
        assert!(diag.max_error_met, "iter {iter} ({label})");
        assert_eq!(diag.max_error_exceeded, None);
        return;
    };
    let err = independent_e2e_max_error(orig_times, orig_vals, dec_times, dec_vals);
    let scale = err.max(e).max(1.0);
    let exceeded = err > e * (1.0 + 1e-12);
    assert_eq!(
        diag.max_error_met, !exceeded,
        "iter {iter} ({label}): max_error_met={}, err={err}, e={e}",
        diag.max_error_met
    );
    assert_eq!(
        diag.max_error_exceeded.is_some(),
        exceeded,
        "iter {iter} ({label}): reported={:?}, err={err}, e={e}",
        diag.max_error_exceeded
    );
    if let Some(rep) = diag.max_error_exceeded {
        assert!(
            (rep - err).abs() <= 1e-10 * scale + 1e-12,
            "iter {iter} ({label}): rep={rep} vs indep err={err}"
        );
    }

    let bs_usize: Vec<usize> = dec_block_sizes.iter().map(|&b| b as usize).collect();
    let floor = max_block_codec_floor(dec_vals, &bs_usize, 16);
    if !refit && diag.pruned_max_error <= e * (1.0 + 1e-12) {
        assert!(
            err <= e + floor * 1.01 + 1e-9 * scale + 1e-12,
            "iter {iter} ({label}): err={err} > e={e} + floor={floor}"
        );
        let slack = (e - diag.pruned_max_error).max(0.0);
        if floor <= slack * (1.0 - 1e-6) {
            assert!(
                diag.max_error_met,
                "iter {iter} ({label}): floor={floor} <= slack={slack} yet max_error_met=false (err={err}, e={e})"
            );
        }
    }
}

#[test]
fn prop_pipeline_encode_roundtrip_mixed_tagged_and_group() {
    let iters = (fuzz_iters() / 3).max(20);
    let mut rng = SplitMix64::new(fuzz_seed() ^ 0xCAFE_BABE_1234_5678);

    for iter in 0..iters {
        let n = rng.range_usize(1, 350);
        let t: Vec<i64> = (0..n as i64).map(|i| 1_700_000_000 + i * 5).collect();
        let vals = gen_values(&mut rng, n);
        let me = rng.bool(2, 3).then(|| rng.uniform() * 2.0);
        let refit = rng.bool(1, 4);
        let mp = (rng.bool(1, 3) && n >= 4).then(|| rng.range_usize(4, n.clamp(5, 40)));
        let enc = encode_group(
            &t,
            &vals,
            TimeUnit::Seconds,
            if rng.bool(1, 2) {
                BlockSizing::Fixed(rng.range_usize(16, 128))
            } else {
                BlockSizing::default()
            },
            &PruneOptions {
                max_error: me,
                max_points: mp,
                refit,
                ..Default::default()
            },
            &PipelineOptions::default(),
            &EncodeOptions::default().with_params(Params::default().with_noise_floor_sigma(1.0)),
        )
        .unwrap_or_else(|e| panic!("iter {iter}: pipeline encode_group failed: {e}"));
        let dec = decode_group(&enc.group.payload).expect("decode_group succeeds");
        let dec_times = dec.times.as_deref().expect("decoded times present");
        assert_eq!(dec.values.len(), dec_times.len());
        check_pipeline_e2e_bounds(
            iter,
            "group",
            &t,
            &vals,
            dec_times,
            &dec.values,
            &dec.block_sizes,
            me,
            refit,
            &enc.diagnostics,
        );

        // Also test mixed pruned + raw encode_tagged.
        let raw_n = rng.range_usize(0, 200);
        let raw_t: Vec<i64> = (0..raw_n as i64).map(|i| 1_700_000_000 + i * 10).collect();
        let raw_v = gen_values(&mut rng, raw_n);
        let enc_tag = encode_tagged(
            &[
                (
                    "PRUNED",
                    PruneSeriesInput::new_pruned(&vals, &t).with_prune(Some(PruneOptions {
                        max_error: me,
                        max_points: mp,
                        refit,
                        ..Default::default()
                    })),
                ),
                (
                    "RAW",
                    PruneSeriesInput::new_raw(&raw_v, &raw_t)
                        .with_noise_floor_sigma(if rng.bool(1, 2) { 0.0 } else { 0.5 }),
                ),
            ],
            TimeUnit::Seconds,
            &TaggedOptions::default(),
        )
        .unwrap_or_else(|e| panic!("iter {iter}: pipeline encode_tagged failed: {e}"));
        let dec_tag = decode_group(&enc_tag.group.payload).expect("decode_group tagged succeeds");
        let views = dec_tag.series().unwrap();
        assert_eq!(views.len(), 2);
        let pruned_view = views.iter().find(|v| v.tag == "PRUNED").unwrap();
        check_pipeline_e2e_bounds(
            iter,
            "tagged",
            &t,
            &vals,
            pruned_view.times.unwrap(),
            pruned_view.values,
            pruned_view.block_sizes,
            me,
            refit,
            enc_tag.diagnostics[0].as_ref().unwrap(),
        );
        let raw_view = views.iter().find(|v| v.tag == "RAW").unwrap();
        assert_eq!(raw_view.values.len(), raw_n);
    }
}
