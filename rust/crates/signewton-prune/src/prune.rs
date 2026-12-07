// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Public Rust API and pipeline for time-series pruning (`rank`, `prune`, `Ranking`, `Pruned`).

use std::fmt;

use crate::guard::{errors_kernel, max_error_kernel};
use crate::noise::{estimate_prune_noise_f64, estimate_prune_noise_i64, estimate_prune_noise_u64};
use crate::rank::{rank_kernel, refine_kernel};
use crate::refit::refit_kernel;
use crate::scale::trim_aad_scale;

/// Default relative RMSE exchange rate at a tenth of the points (`0.005`).
pub const ERROR_AT_A_TENTH: f64 = 0.005;

/// Default noise-floor multiplier (`1.05`). Pass `0.0` to disable.
pub const DEFAULT_NOISE_FLOOR: f64 = 1.05;

/// Minimum points required before a `max_error < noise` condition is considered active.
pub const NOISE_MIN_POINTS: usize = 128;

/// Default `error_per_point` for an input of length `n`: `ERROR_AT_A_TENTH / (max(n, 1) / 10)`.
pub fn default_error_per_point(n: usize) -> f64 {
    ERROR_AT_A_TENTH / ((n.max(1) as f64) / 10.0)
}

/// Validation errors returned by `rank` and `prune`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PruneError {
    LengthMismatch {
        times: usize,
        values: usize,
    },
    NonDecreasingTimes,
    NonFiniteTimes,
    InvalidMaxPoints {
        max_points: usize,
        min_required: usize,
    },
    InvalidMaxError,
    InvalidNoiseFloor,
    InvalidErrorPerPoint,
    RefitWithRegularIntervals,
    NonPositiveInterval,
    InvalidCodecToleranceRatio,
    InvalidMaxErrorCodecFraction,
}

impl fmt::Display for PruneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { times, values } => write!(
                f,
                "times and values must be 1-D arrays of the same length ({times} vs {values})"
            ),
            Self::NonDecreasingTimes => write!(f, "times must be non-decreasing"),
            Self::NonFiniteTimes => write!(f, "times must be finite and non-decreasing"),
            Self::InvalidMaxPoints {
                max_points,
                min_required,
            } => write!(
                f,
                "max_points ({max_points}) must be at least {min_required} (the first, last, minimum and maximum points)"
            ),
            Self::InvalidMaxError => write!(f, "max_error must be finite and non-negative"),
            Self::InvalidNoiseFloor => {
                write!(f, "noise_floor must be a finite non-negative number")
            }
            Self::InvalidErrorPerPoint => {
                write!(f, "error_per_point must be non-negative (0 to inf)")
            }
            Self::RefitWithRegularIntervals => write!(
                f,
                "refit can't be combined with include_regular_intervals: refit values could stray \
                 past an interval's minimum or maximum, which then wouldn't read back exactly"
            ),
            Self::NonPositiveInterval => {
                write!(f, "include_regular_intervals must be finite and positive")
            }
            Self::InvalidCodecToleranceRatio => {
                write!(
                    f,
                    "codec_tolerance_ratio must be finite and non-negative"
                )
            }
            Self::InvalidMaxErrorCodecFraction => {
                write!(
                    f,
                    "max_error_codec_fraction must be finite and in [0, 1)"
                )
            }
        }
    }
}

impl std::error::Error for PruneError {}

/// Borrowed timestamp slice supporting `i64`, `u64`, and `f64` axes.
#[derive(Debug, Clone, Copy)]
pub enum TimeAxis<'a> {
    Int64(&'a [i64]),
    UInt64(&'a [u64]),
    Float64(&'a [f64]),
}

impl TimeAxis<'_> {
    /// Number of timestamps on the axis.
    pub fn len(&self) -> usize {
        match self {
            Self::Int64(s) => s.len(),
            Self::UInt64(s) => s.len(),
            Self::Float64(s) => s.len(),
        }
    }

    /// Returns `true` if the time axis has zero points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Regular interval length aligned to zero for `include_regular_intervals`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegularInterval {
    Int(i64),
    Float(f64),
}

impl RegularInterval {
    fn validate(self) -> Result<Self, PruneError> {
        match self {
            Self::Int(step) if step > 0 => Ok(self),
            Self::Float(step) if step.is_finite() && step > 0.0 => Ok(self),
            _ => Err(PruneError::NonPositiveInterval),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum IntervalId {
    Int(i64),
    UInt(u64),
    Float(f64),
}

/// Strategy for grouping indices into regular intervals aligned to 0.
enum IntervalMapper<'a> {
    Int(&'a [i64], i64),
    IntFloat(&'a [i64], f64),
    UInt(&'a [u64], u64),
    UIntFloat(&'a [u64], f64),
    Float(&'a [f64], f64),
}

impl<'a> IntervalMapper<'a> {
    fn new(times: TimeAxis<'a>, interval: RegularInterval) -> Self {
        match (times, interval) {
            (TimeAxis::Int64(t), RegularInterval::Int(step)) => Self::Int(t, step),
            (TimeAxis::Int64(t), RegularInterval::Float(step)) => {
                // Exact integer division avoids float64 precision loss at epoch nanosecond scale.
                if step.fract() == 0.0 && step < 9_223_372_036_854_775_808.0 {
                    Self::Int(t, step as i64)
                } else {
                    Self::IntFloat(t, step)
                }
            }
            (TimeAxis::UInt64(t), RegularInterval::Int(step)) => Self::UInt(t, step as u64),
            (TimeAxis::UInt64(t), RegularInterval::Float(step)) => {
                if step.fract() == 0.0 && step < 18_446_744_073_709_551_616.0 {
                    Self::UInt(t, step as u64)
                } else {
                    Self::UIntFloat(t, step)
                }
            }
            (TimeAxis::Float64(t), RegularInterval::Int(step)) => Self::Float(t, step as f64),
            (TimeAxis::Float64(t), RegularInterval::Float(step)) => Self::Float(t, step),
        }
    }

    #[inline]
    fn id(&self, idx: usize) -> IntervalId {
        match *self {
            Self::Int(t, step) => IntervalId::Int(t[idx].div_euclid(step)),
            Self::IntFloat(t, step) => IntervalId::Float(((t[idx] as f64) / step).floor()),
            Self::UInt(t, step) => IntervalId::UInt(t[idx] / step),
            Self::UIntFloat(t, step) => IntervalId::Float(((t[idx] as f64) / step).floor()),
            Self::Float(t, step) => IntervalId::Float((t[idx] / step).floor()),
        }
    }
}

/// Validates `times` against length `n` and returns float64 offsets from `times[0]`.
fn compute_offsets(times: TimeAxis<'_>, n: usize) -> Result<Vec<f64>, PruneError> {
    if times.len() != n {
        return Err(PruneError::LengthMismatch {
            times: times.len(),
            values: n,
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut tau = Vec::with_capacity(n);
    tau.push(0.0);
    match times {
        TimeAxis::Int64(t) => {
            let mut acc = 0.0_f64;
            for w in t.windows(2) {
                if w[1] < w[0] {
                    return Err(PruneError::NonDecreasingTimes);
                }
                acc += (w[1].wrapping_sub(w[0]) as u64) as f64;
                tau.push(acc);
            }
        }
        TimeAxis::UInt64(t) => {
            let mut acc = 0.0_f64;
            for w in t.windows(2) {
                if w[1] < w[0] {
                    return Err(PruneError::NonDecreasingTimes);
                }
                acc += (w[1] - w[0]) as f64;
                tau.push(acc);
            }
        }
        TimeAxis::Float64(t) => {
            if !t[0].is_finite() {
                return Err(PruneError::NonFiniteTimes);
            }
            for &v in &t[1..] {
                if !v.is_finite() {
                    return Err(PruneError::NonFiniteTimes);
                }
            }
            for w in t.windows(2) {
                if w[1] < w[0] {
                    return Err(PruneError::NonDecreasingTimes);
                }
            }
            let t0 = t[0];
            for &v in &t[1..] {
                tau.push(v - t0);
            }
        }
    }
    Ok(tau)
}

/// Marks each regular interval's first keepable point, first finite minimum, and first finite
/// maximum in `base`.
fn mark_interval_points(
    times: TimeAxis<'_>,
    values: &[f64],
    live: &[usize],
    interval: RegularInterval,
    base: &mut [bool],
) {
    if live.is_empty() {
        return;
    }
    let mapper = IntervalMapper::new(times, interval);
    let mut cur_gid = mapper.id(live[0]);
    let mut first_live = true;
    let mut has_finite = false;
    let mut min_val = 0.0_f64;
    let mut min_idx = 0usize;
    let mut max_val = 0.0_f64;
    let mut max_idx = 0usize;

    for &idx in live {
        let gid = mapper.id(idx);
        if first_live || gid != cur_gid {
            if !first_live && has_finite {
                base[min_idx] = true;
                base[max_idx] = true;
            }
            base[idx] = true;
            cur_gid = gid;
            has_finite = false;
            first_live = false;
        }
        let val = values[idx];
        if val.is_finite() {
            if !has_finite {
                has_finite = true;
                min_val = val;
                min_idx = idx;
                max_val = val;
                max_idx = idx;
            } else {
                if val < min_val {
                    min_val = val;
                    min_idx = idx;
                }
                if val > max_val {
                    max_val = val;
                    max_idx = idx;
                }
            }
        }
    }

    if !first_live && has_finite {
        base[min_idx] = true;
        base[max_idx] = true;
    }
}

/// Every keepable point of a series ordered by significance, and the error of keeping each count.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranking {
    pub n: usize,
    pub gaps: usize,
    pub intervals: usize,
    required_local: Vec<usize>,
    removed_local: Vec<usize>,
    sq_error: Vec<f64>,
    tau: Vec<f64>,
    y: Vec<f64>,
    live: Vec<usize>,
    span: f64,
    noise_rel: f64,
    size: usize,
    offset: f64,
    work_scale: f64,
}

impl Ranking {
    /// Constructs a `Ranking` directly from its internal components.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        n: usize,
        gaps: usize,
        intervals: usize,
        required_local: Vec<usize>,
        removed_local: Vec<usize>,
        sq_error: Vec<f64>,
        tau: Vec<f64>,
        y: Vec<f64>,
        live: Vec<usize>,
        span: f64,
        noise_rel: f64,
        size: usize,
        offset: f64,
        work_scale: f64,
    ) -> Self {
        Self {
            n,
            gaps,
            intervals,
            required_local,
            removed_local,
            sq_error,
            tau,
            y,
            live,
            span,
            noise_rel,
            size,
            offset,
            work_scale,
        }
    }

    pub fn tau(&self) -> &[f64] {
        &self.tau
    }

    pub fn y(&self) -> &[f64] {
        &self.y
    }

    pub fn live(&self) -> &[usize] {
        &self.live
    }

    pub fn required_local(&self) -> &[usize] {
        &self.required_local
    }

    pub fn removed_local(&self) -> &[usize] {
        &self.removed_local
    }

    pub fn sq_error(&self) -> &[f64] {
        &self.sq_error
    }

    pub fn span(&self) -> f64 {
        self.span
    }

    pub fn noise_rel(&self) -> f64 {
        self.noise_rel
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn offset(&self) -> f64 {
        self.offset
    }

    pub fn work_scale(&self) -> f64 {
        self.work_scale
    }

    /// Number of required points always kept.
    pub fn min_points(&self) -> usize {
        self.required_local.len()
    }

    /// Estimated white-noise standard deviation in value units (0.0 if none).
    pub fn noise(&self) -> f64 {
        self.noise_rel * self.span
    }

    /// Sorted input indices always kept.
    pub fn required(&self) -> Vec<usize> {
        self.required_local.iter().map(|&i| self.live[i]).collect()
    }

    /// Keepable input indices in removal order: least significant first.
    pub fn removed(&self) -> Vec<usize> {
        self.removed_local.iter().map(|&i| self.live[i]).collect()
    }

    #[inline]
    fn scale_ratio(&self) -> f64 {
        if self.span > 0.0 {
            self.work_scale / self.span
        } else {
            1.0
        }
    }

    #[inline]
    fn clip_k(&self, k: usize) -> usize {
        k.clamp(self.min_points(), self.n)
    }

    /// Relative RMSE of keeping every count `0..=n` (`NaN` below `min_points()`).
    pub fn relative_rmse_all(&self) -> Vec<f64> {
        let ratio = self.scale_ratio();
        let mut out = vec![f64::NAN; self.n + 1];
        let min_pts = self.min_points();
        for (dst, &sq) in out[min_pts..].iter_mut().zip(self.sq_error.iter().rev()) {
            let s = if sq > 0.0 { sq.sqrt() } else { 0.0 };
            *dst = s * ratio;
        }
        out
    }

    /// Relative RMSE of keeping `k` points (`k` clipped to `[min_points(), n]`).
    pub fn relative_rmse(&self, k: usize) -> f64 {
        let ratio = self.scale_ratio();
        let ck = self.clip_k(k);
        let sq = self.sq_error[self.n - ck];
        let s = if sq > 0.0 { sq.sqrt() } else { 0.0 };
        s * ratio
    }

    /// Sorted keepable-local indices of the `k` most significant points.
    pub fn top_local(&self, k: usize) -> Vec<usize> {
        let mut mask = vec![true; self.n];
        let drop_count = self.n - self.clip_k(k);
        for &idx in &self.removed_local[..drop_count] {
            mask[idx] = false;
        }
        let mut out = Vec::with_capacity(self.n - drop_count);
        for (i, &keep) in mask.iter().enumerate() {
            if keep {
                out.push(i);
            }
        }
        out
    }

    /// Sorted input indices of the `k` most significant points (`k` clipped to `[min_points(), n]`).
    pub fn top(&self, k: usize) -> Vec<usize> {
        self.top_local(k)
            .into_iter()
            .map(|i| self.live[i])
            .collect()
    }

    /// First count `k` where the noise-floored relative RMSE falls below `error_per_point` times
    /// the points added beyond `min_points()`, with strictly lossless rewind across dips.
    pub fn count(
        &self,
        error_per_point: Option<f64>,
        noise_floor: f64,
    ) -> Result<usize, PruneError> {
        let epp = error_per_point.unwrap_or_else(|| default_error_per_point(self.size));
        if !(epp >= 0.0) {
            return Err(PruneError::InvalidErrorPerPoint);
        }
        if !(noise_floor.is_finite() && noise_floor >= 0.0) {
            return Err(PruneError::InvalidNoiseFloor);
        }

        let ratio = self.scale_ratio();
        let floor = noise_floor * self.noise_rel;
        let len = self.sq_error.len();

        for i in 0..len {
            let sq = self.sq_error[len - 1 - i];
            let raw = (if sq > 0.0 { sq.sqrt() } else { 0.0 }) * ratio;
            let eff = if floor > 0.0 {
                if raw > floor {
                    let r = floor / raw;
                    raw * (1.0 - r * r).max(0.0).sqrt()
                } else {
                    0.0
                }
            } else {
                raw
            };
            if eff < epp * ((i + 1) as f64) {
                let mut best_idx = 0usize;
                let mut best_raw = f64::INFINITY;
                for j in 0..=i {
                    let sq_j = self.sq_error[len - 1 - j];
                    let raw_j = (if sq_j > 0.0 { sq_j.sqrt() } else { 0.0 }) * ratio;
                    if raw_j < best_raw {
                        best_raw = raw_j;
                        best_idx = j;
                    }
                }
                return Ok(self.min_points() + best_idx);
            }
        }
        Ok(self.n)
    }

    fn local_indices(&self, keep: &[usize]) -> Vec<usize> {
        keep.iter()
            .map(|&idx| self.live.binary_search(&idx).unwrap_or_else(|pos| pos))
            .collect()
    }

    fn fixed_mask(&self) -> Vec<bool> {
        let mut fixed = vec![false; self.n];
        for &i in &self.required_local {
            fixed[i] = true;
        }
        fixed
    }

    /// Refines keepable-local indices in place over `passes` passes.
    pub fn refine_local(&self, keep: &[usize], passes: usize) -> Vec<usize> {
        let mut out = keep.to_vec();
        if !self.tau.is_empty() {
            let fixed = self.fixed_mask();
            refine_kernel(&self.tau, &self.y, &mut out, &fixed, passes);
        }
        out
    }

    /// Moves each non-required kept point (input indices) to the best-fitting position between its
    /// neighbours for `passes` passes.
    pub fn refine(&self, keep: &[usize], passes: usize) -> Vec<usize> {
        let local = self.local_indices(keep);
        self.refine_local(&local, passes)
            .into_iter()
            .map(|i| self.live[i])
            .collect()
    }

    /// `(relative time-weighted RMSE, relative max deviation)` for `keep` (input indices) at
    /// `values` (normalized `y`-space, e.g. from `refit()`) or their samples.
    pub fn errors(&self, keep: &[usize], values: Option<&[f64]>) -> (f64, f64) {
        let local = self.local_indices(keep);
        if self.tau.is_empty() {
            return (0.0, 0.0);
        }
        let samples: Vec<f64>;
        let vals = match values {
            Some(v) => {
                assert_eq!(
                    v.len(),
                    local.len(),
                    "values length ({}) must match keep length ({})",
                    v.len(),
                    local.len()
                );
                v
            }
            None => {
                samples = local.iter().map(|&i| self.y[i]).collect();
                &samples
            }
        };
        let (sq, worst) = errors_kernel(&self.tau, &self.y, &local, vals);
        let ratio = self.scale_ratio();
        (sq.max(0.0).sqrt() * ratio, worst * ratio)
    }

    /// Optimal time-weighted L2 values (in normalized `y`-space) at `keep` (input indices),
    /// with required points pinned to their samples.
    pub fn refit(&self, keep: &[usize]) -> Vec<f64> {
        let local = self.local_indices(keep);
        if self.tau.is_empty() {
            return local.iter().map(|&i| self.y[i]).collect();
        }
        let fixed = self.fixed_mask();
        refit_kernel(&self.tau, &self.y, &local, &fixed)
    }

    fn relax(&self, tol: f64, cap: usize) -> Vec<usize> {
        let base = &self.required_local;
        let base_vals: Vec<f64> = base.iter().map(|&i| self.y[i]).collect();
        let mut hi = errors_kernel(&self.tau, &self.y, base, &base_vals).1;
        let mut best = base.clone();
        let mut lo = if tol > 0.0 { tol } else { hi * 1e-12 };
        while hi > lo * 1.001 {
            let mid = (lo * hi).sqrt();
            let keep = max_error_kernel(&self.tau, &self.y, base, mid);
            if keep.len() <= cap {
                hi = mid;
                best = keep;
            } else {
                lo = mid;
            }
        }
        best
    }

    /// Selects keepable-local indices and reports whether the RMSE pass kept all points it wanted.
    pub fn select_local(
        &self,
        error_per_point: Option<f64>,
        max_points: Option<usize>,
        max_error: Option<f64>,
        noise_floor: f64,
    ) -> Result<(Vec<usize>, bool), PruneError> {
        if let Some(me) = max_error {
            if !(me.is_finite() && me >= 0.0) {
                return Err(PruneError::InvalidMaxError);
            }
        }
        let cap = max_points.unwrap_or(self.n);
        let wanted = self.count(error_per_point, noise_floor)?;
        if self.min_points() > cap {
            return Ok((self.required_local.clone(), wanted == self.min_points()));
        }
        let k = wanted.min(cap);
        if max_error.is_none() || self.tau.is_empty() {
            return Ok((self.refine_local(&self.top_local(k), 2), k == wanted));
        }
        let tol = max_error.unwrap_or(0.0) / self.work_scale;
        let build = |k_pts: usize| -> Vec<usize> {
            let refined = self.refine_local(&self.top_local(k_pts), 2);
            max_error_kernel(&self.tau, &self.y, &refined, tol)
        };

        let mut keep = build(self.min_points());
        if keep.len() > cap {
            return Ok((self.relax(tol, cap), wanted == self.min_points()));
        }
        let full = build(k);
        if full.len() <= cap {
            return Ok((full, k == wanted));
        }
        let mut lo = self.min_points();
        let mut hi = k;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            let mid_keep = build(mid);
            if mid_keep.len() <= cap {
                lo = mid;
                keep = mid_keep;
            } else {
                hi = mid;
            }
        }
        Ok((keep, false))
    }

    /// Selects sorted input indices and reports whether the RMSE pass kept all points it wanted.
    pub fn select(
        &self,
        error_per_point: Option<f64>,
        max_points: Option<usize>,
        max_error: Option<f64>,
        noise_floor: f64,
    ) -> Result<(Vec<usize>, bool), PruneError> {
        let (keep, rmse_met) =
            self.select_local(error_per_point, max_points, max_error, noise_floor)?;
        Ok((keep.into_iter().map(|i| self.live[i]).collect(), rmse_met))
    }
}

/// Ranks every keepable point of `(times, values)` along a generic `TimeAxis`.
pub fn rank_axis(
    times: TimeAxis<'_>,
    values: &[f64],
    include_regular_intervals: Option<RegularInterval>,
) -> Result<Ranking, PruneError> {
    let n = values.len();
    let tau = compute_offsets(times, n)?;
    let validated_interval = match include_regular_intervals {
        Some(iv) => Some(iv.validate()?),
        None => None,
    };

    let mut base = vec![false; n];
    if n > 0 {
        base[0] = true;
        base[n - 1] = true;
    }

    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    let every = values.iter().all(|v| v.is_finite());

    let live: Vec<usize>;
    let mut start = Vec::new();
    let mut near = Vec::new();

    if every {
        live = (0..n).collect();
        if n > 0 {
            let mut low_idx = 0usize;
            let mut high_idx = 0usize;
            let mut low_val = values[0];
            let mut high_val = values[0];
            for (i, &v) in values.iter().enumerate().skip(1) {
                if v < low_val {
                    low_val = v;
                    low_idx = i;
                }
                if v > high_val {
                    high_val = v;
                    high_idx = i;
                }
            }
            base[low_idx] = true;
            base[high_idx] = true;
            lo = low_val;
            hi = high_val;
        }
    } else {
        let mut kind = Vec::with_capacity(n);
        let mut has_finite = false;
        let mut low_idx = 0usize;
        let mut high_idx = 0usize;
        let mut low_val = 0.0_f64;
        let mut high_val = 0.0_f64;

        for (i, &v) in values.iter().enumerate() {
            if v.is_finite() {
                kind.push(0u8);
                if !has_finite {
                    has_finite = true;
                    low_idx = i;
                    high_idx = i;
                    low_val = v;
                    high_val = v;
                } else {
                    if v < low_val {
                        low_val = v;
                        low_idx = i;
                    }
                    if v > high_val {
                        high_val = v;
                        high_idx = i;
                    }
                }
            } else if v.is_nan() {
                kind.push(1u8);
            } else if v > 0.0 {
                kind.push(2u8);
            } else {
                kind.push(3u8);
            }
        }

        if has_finite {
            base[low_idx] = true;
            base[high_idx] = true;
            lo = low_val;
            hi = high_val;
        }

        start = vec![false; n];
        near = vec![false; n];
        let mut live_vec = Vec::with_capacity(n);
        for i in 0..n {
            let fin = kind[i] == 0;
            if !fin && (i == 0 || kind[i] != kind[i - 1]) {
                start[i] = true;
            }
            if fin && ((i > 0 && kind[i - 1] != 0) || (i + 1 < n && kind[i + 1] != 0)) {
                near[i] = true;
            }
            if fin || start[i] {
                live_vec.push(i);
            }
        }
        live = live_vec;
    }

    let mut intervals = 0usize;
    if let Some(iv) = validated_interval {
        let block = base.clone();
        mark_interval_points(times, values, &live, iv, &mut base);
        for (&b, &prev) in base.iter().zip(block.iter()) {
            if b && !prev {
                intervals += 1;
            }
        }
    }

    let (req, gaps): (Vec<bool>, usize) = if every {
        (base, 0)
    } else {
        let mut gap_count = 0usize;
        for i in 0..n {
            if (start[i] || near[i]) && !base[i] {
                gap_count += 1;
            }
        }
        let req_live = live
            .iter()
            .map(|&i| base[i] || start[i] || near[i])
            .collect();
        (req_live, gap_count)
    };

    let m = live.len();
    let duration = if m > 0 {
        tau[live[m - 1]] - tau[live[0]]
    } else {
        0.0
    };

    let mut required_local = Vec::new();
    for (i, &r) in req.iter().enumerate() {
        if r {
            required_local.push(i);
        }
    }

    if m < 3 || duration <= 0.0 || hi <= lo {
        let mut rest = Vec::new();
        for (i, &r) in req.iter().enumerate() {
            if !r {
                rest.push(i);
            }
        }
        let sq_error = vec![0.0_f64; rest.len() + 1];
        return Ok(Ranking {
            n: m,
            gaps,
            intervals,
            required_local,
            removed_local: rest,
            sq_error,
            tau: Vec::new(),
            y: vec![0.0_f64; m],
            live,
            span: 0.0,
            noise_rel: 0.0,
            size: n,
            offset: 0.0,
            work_scale: 0.0,
        });
    }

    let tau0 = tau[live[0]];
    let t: Vec<f64> = live
        .iter()
        .map(|&idx| (tau[idx] - tau0) / duration)
        .collect();
    let x_live: Vec<f64> = live.iter().map(|&idx| values[idx]).collect();
    let (med, scale) = trim_aad_scale(&t, &x_live, lo, hi);
    let half_dev = (0.5 * hi - 0.5 * med)
        .abs()
        .max((0.5 * lo - 0.5 * med).abs());
    let work_scale = scale.max(half_dev * 2e-100);

    let y: Vec<f64> = if (hi - lo).is_finite() {
        x_live.iter().map(|&v| (v - med) / work_scale).collect()
    } else {
        let half_med = 0.5 * med;
        let half_ws = 0.5 * work_scale;
        x_live
            .iter()
            .map(|&v| (0.5 * v - half_med) / half_ws)
            .collect()
    };

    let removable: Vec<bool> = req.iter().map(|&r| !r).collect();
    let (order, delta) = if every {
        rank_kernel(&t, &y, &removable)
    } else {
        let y_fin: Vec<f64> = y
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
        rank_kernel(&t, &y_fin, &removable)
    };

    let mut sq_error = Vec::with_capacity(delta.len() + 1);
    sq_error.push(0.0);
    let mut acc = 0.0_f64;
    for d in delta {
        acc += d;
        sq_error.push(acc);
    }

    let noise_abs = match times {
        TimeAxis::Int64(ts) => estimate_prune_noise_i64(ts, &tau, values),
        TimeAxis::UInt64(ts) => estimate_prune_noise_u64(ts, &tau, values),
        TimeAxis::Float64(ts) => estimate_prune_noise_f64(ts, &tau, values),
    };

    Ok(Ranking {
        n: m,
        gaps,
        intervals,
        required_local,
        removed_local: order,
        sq_error,
        tau: t,
        y,
        live,
        span: scale,
        noise_rel: noise_abs / scale,
        size: n,
        offset: med,
        work_scale,
    })
}

/// Result of [`prune_axis`], carrying kept input indices and diagnostics without slicing `times`.
#[derive(Debug, Clone, PartialEq)]
pub struct PrunedIndices {
    pub indices: Vec<usize>,
    pub values: Vec<f64>,
    pub noise: f64,
    pub rmse: f64,
    pub max_error: f64,
    pub rmse_met: bool,
    pub max_error_met: bool,
    pub max_points_met: bool,
    pub gaps: usize,
    pub intervals: usize,
    pub min_points: usize,
    pub span: f64,
    pub n_live: usize,
    pub(crate) max_error_limit: Option<f64>,
    pub(crate) has_regular_intervals: bool,
}

impl PrunedIndices {
    /// Recommended codec `absolute_tolerance` from this prune's residual RMSE and error budget.
    pub fn codec_tolerance(&self, ratio: f64, max_error: Option<f64>) -> Result<f64, PruneError> {
        compute_codec_tolerance(
            self.rmse,
            self.max_error,
            self.has_regular_intervals,
            self.max_error_limit,
            ratio,
            max_error,
        )
    }
}

pub(crate) fn compute_codec_tolerance(
    rmse: f64,
    worst: f64,
    has_regular_intervals: bool,
    max_error_limit: Option<f64>,
    ratio: f64,
    max_error: Option<f64>,
) -> Result<f64, PruneError> {
    if !(ratio.is_finite() && ratio >= 0.0) {
        return Err(PruneError::InvalidCodecToleranceRatio);
    }
    if let Some(me) = max_error {
        if !(me.is_finite() && me >= 0.0) {
            return Err(PruneError::InvalidMaxError);
        }
    }
    if rmse == 0.0 || ratio == 0.0 || has_regular_intervals {
        return Ok(0.0);
    }
    let mut tol = ratio * rmse;
    if let Some(limit) = max_error.or(max_error_limit) {
        tol = tol.min((limit - worst).max(0.0));
    }
    Ok(tol)
}

/// Core pruning pipeline over a generic [`TimeAxis`] and optional [`RegularInterval`].
#[allow(clippy::too_many_arguments)]
pub fn prune_axis(
    times: TimeAxis<'_>,
    values: &[f64],
    error_per_point: Option<f64>,
    max_points: Option<usize>,
    max_error: Option<f64>,
    refit: bool,
    noise_floor: f64,
    include_regular_intervals: Option<RegularInterval>,
) -> Result<PrunedIndices, PruneError> {
    if refit && include_regular_intervals.is_some() {
        return Err(PruneError::RefitWithRegularIntervals);
    }
    let r = rank_axis(times, values, include_regular_intervals)?;
    if let Some(mp) = max_points {
        let min_req = values.len().min(4);
        if mp < min_req {
            return Err(PruneError::InvalidMaxPoints {
                max_points: mp,
                min_required: min_req,
            });
        }
    }
    if let Some(me) = max_error {
        if !(me.is_finite() && me >= 0.0) {
            return Err(PruneError::InvalidMaxError);
        }
    }

    let (keep, rmse_met) = r.select_local(error_per_point, max_points, max_error, noise_floor)?;
    let indices: Vec<usize> = keep.iter().map(|&k| r.live[k]).collect();
    let mut out: Vec<f64> = indices.iter().map(|&idx| values[idx]).collect();

    let mut rmse = 0.0_f64;
    let mut worst = 0.0_f64;
    if !r.tau.is_empty() {
        let mut c: Vec<f64> = keep.iter().map(|&k| r.y[k]).collect();
        if refit {
            let fixed = r.fixed_mask();
            c = refit_kernel(&r.tau, &r.y, &keep, &fixed);
            for (slot, (&k, &cv)) in out.iter_mut().zip(keep.iter().zip(c.iter())) {
                if !fixed[k] {
                    *slot = r.offset + cv * r.work_scale;
                }
            }
        }
        let (sq, w) = errors_kernel(&r.tau, &r.y, &keep, &c);
        rmse = sq.max(0.0).sqrt() * r.work_scale;
        worst = w * r.work_scale;
    }

    let max_error_met = max_error.is_none_or(|m| worst <= m * (1.0 + 1e-12));
    let max_points_met = max_points.is_none_or(|mp| indices.len() <= mp);

    Ok(PrunedIndices {
        indices,
        values: out,
        noise: r.noise(),
        rmse,
        max_error: worst,
        rmse_met,
        max_error_met,
        max_points_met,
        gaps: r.gaps,
        intervals: r.intervals,
        min_points: r.min_points(),
        span: r.span,
        n_live: r.n,
        max_error_limit: max_error,
        has_regular_intervals: include_regular_intervals.is_some(),
    })
}

/// Options for [`prune`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PruneOptions {
    pub error_per_point: Option<f64>,
    pub max_points: Option<usize>,
    pub max_error: Option<f64>,
    pub refit: bool,
    pub noise_floor: f64,
    pub include_regular_intervals: Option<i64>,
}

impl Default for PruneOptions {
    fn default() -> Self {
        Self {
            error_per_point: None,
            max_points: None,
            max_error: None,
            refit: false,
            noise_floor: DEFAULT_NOISE_FLOOR,
            include_regular_intervals: None,
        }
    }
}

/// Kept points, residual errors, and constraint status returned by [`prune`].
#[derive(Debug, Clone, PartialEq)]
pub struct Pruned {
    pub times: Vec<i64>,
    pub values: Vec<f64>,
    pub noise: f64,
    pub rmse: f64,
    pub max_error: f64,
    pub rmse_met: bool,
    pub max_error_met: bool,
    pub max_points_met: bool,
    pub(crate) max_error_limit: Option<f64>,
    pub(crate) has_regular_intervals: bool,
}

impl Pruned {
    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Recommended codec `absolute_tolerance` from this prune's residual RMSE and error budget.
    pub fn codec_tolerance(&self, ratio: f64, max_error: Option<f64>) -> Result<f64, PruneError> {
        compute_codec_tolerance(
            self.rmse,
            self.max_error,
            self.has_regular_intervals,
            self.max_error_limit,
            ratio,
            max_error,
        )
    }

    /// Converts this pruned series into a [`signewton_codec::SeriesInput`] with
    /// `absolute_tolerance` from [`Pruned::codec_tolerance`] and `noise_floor_sigma` disabled
    /// (`0.0`).
    pub fn as_series_input(
        &self,
        ratio: f64,
    ) -> Result<signewton_codec::SeriesInput<'_>, PruneError> {
        let tol = self.codec_tolerance(ratio, None)?;
        Ok(signewton_codec::SeriesInput::new(&self.values, &self.times)
            .with_tolerance(tol)
            .with_noise_floor_sigma(0.0))
    }
}

/// Ranks `(times, values)` for `i64` timestamps.
pub fn rank(
    times: &[i64],
    values: &[f64],
    include_regular_intervals: Option<i64>,
) -> Result<Ranking, PruneError> {
    rank_axis(
        TimeAxis::Int64(times),
        values,
        include_regular_intervals.map(RegularInterval::Int),
    )
}

/// Prunes `(times, values)` for `i64` timestamps according to `opts`.
pub fn prune(times: &[i64], values: &[f64], opts: &PruneOptions) -> Result<Pruned, PruneError> {
    let res = prune_axis(
        TimeAxis::Int64(times),
        values,
        opts.error_per_point,
        opts.max_points,
        opts.max_error,
        opts.refit,
        opts.noise_floor,
        opts.include_regular_intervals.map(RegularInterval::Int),
    )?;
    let kept_times = res.indices.iter().map(|&idx| times[idx]).collect();
    Ok(Pruned {
        times: kept_times,
        values: res.values,
        noise: res.noise,
        rmse: res.rmse,
        max_error: res.max_error,
        rmse_met: res.rmse_met,
        max_error_met: res.max_error_met,
        max_points_met: res.max_points_met,
        max_error_limit: res.max_error_limit,
        has_regular_intervals: res.has_regular_intervals,
    })
}
