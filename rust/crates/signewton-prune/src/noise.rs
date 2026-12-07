// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! White-noise level estimation for `signewton_prune`, delegating to `signewton_codec`.

use signewton_codec::noise::{estimate_series_noise, NOISE_GATE};

/// Times from 0 to 1 as `i64` ticks for irregular cadence detection (`2^52`).
const TICKS: f64 = (1u64 << 52) as f64;

/// Minimum points required for noise estimation.
const MIN_NOISE_POINTS: usize = 128;

#[inline]
fn gate_noise(y: &[f64], ticks: &[i64]) -> f64 {
    let (sigma, rho_share) = estimate_series_noise(y, ticks);
    if rho_share > NOISE_GATE && sigma > 0.0 {
        sigma
    } else {
        0.0
    }
}

#[inline]
fn ticks_from_tau(tau: &[f64]) -> Vec<i64> {
    let scale = TICKS / tau[tau.len() - 1];
    tau.iter()
        .map(|&v| (v * scale).round_ties_even() as i64)
        .collect()
}

fn estimate_prune_noise_int(
    tau: &[f64],
    y: &[f64],
    regular: bool,
    span: u64,
    mut fill_ticks: impl FnMut(&mut Vec<i64>),
) -> f64 {
    if regular {
        return gate_noise(y, &[]);
    }
    if span < (1u64 << 62) {
        let mut ticks = Vec::with_capacity(y.len());
        fill_ticks(&mut ticks);
        return gate_noise(y, &ticks);
    }
    let ticks = ticks_from_tau(tau);
    gate_noise(y, &ticks)
}

/// Estimates white-noise sigma on signed 64-bit integer timestamps (non-decreasing).
pub fn estimate_prune_noise_i64(times: &[i64], tau: &[f64], y: &[f64]) -> f64 {
    let n = y.len();
    if n < MIN_NOISE_POINTS || times.len() != n || tau.len() != n || tau[n - 1] <= 0.0 {
        return 0.0;
    }
    let first = times[0] as u64;
    let span = (times[n - 1] as u64).wrapping_sub(first);
    let dt0 = (times[1] as u64).wrapping_sub(first);
    let regular = dt0 > 0
        && times
            .windows(2)
            .all(|w| (w[1] as u64).wrapping_sub(w[0] as u64) == dt0);
    estimate_prune_noise_int(tau, y, regular, span, |ticks| {
        ticks.extend(times.iter().map(|&t| (t as u64).wrapping_sub(first) as i64));
    })
}

/// Estimates white-noise sigma on unsigned 64-bit integer timestamps (non-decreasing).
pub fn estimate_prune_noise_u64(times: &[u64], tau: &[f64], y: &[f64]) -> f64 {
    let n = y.len();
    if n < MIN_NOISE_POINTS || times.len() != n || tau.len() != n || tau[n - 1] <= 0.0 {
        return 0.0;
    }
    let first = times[0];
    let span = times[n - 1].wrapping_sub(first);
    let dt0 = times[1].wrapping_sub(first);
    let regular = dt0 > 0 && times.windows(2).all(|w| w[1].wrapping_sub(w[0]) == dt0);
    estimate_prune_noise_int(tau, y, regular, span, |ticks| {
        ticks.extend(times.iter().map(|&t| t.wrapping_sub(first) as i64));
    })
}

/// Estimates white-noise sigma on finite non-decreasing float64 timestamps.
pub fn estimate_prune_noise_f64(times: &[f64], tau: &[f64], y: &[f64]) -> f64 {
    let n = y.len();
    if n < MIN_NOISE_POINTS || times.len() != n || tau.len() != n || tau[n - 1] <= 0.0 {
        return 0.0;
    }
    let mut dt: Vec<f64> = tau.windows(2).map(|w| w[1] - w[0]).collect();
    let m = dt.len();
    let med_dt = if m % 2 == 1 {
        *dt.select_nth_unstable_by(m / 2, f64::total_cmp).1
    } else {
        let hi = *dt.select_nth_unstable_by(m / 2, f64::total_cmp).1;
        let lo = *dt[..m / 2]
            .select_nth_unstable_by(m / 2 - 1, f64::total_cmp)
            .1;
        0.5 * (lo + hi)
    };
    let eps_tol = 8.0 * f64::EPSILON * times[0].abs().max(times[n - 1].abs());
    let tol = (1e-9 * med_dt).max(eps_tol);
    let is_regular = med_dt > 0.0 && tau.windows(2).all(|w| (w[1] - w[0] - med_dt).abs() <= tol);
    if is_regular {
        gate_noise(y, &[])
    } else {
        let ticks = ticks_from_tau(tau);
        gate_noise(y, &ticks)
    }
}
