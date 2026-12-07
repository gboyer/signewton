// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Joint `prune` + `codec` pipelining: 90/10 `max_error` budget splitting, per-series
//! `codec_tolerance`, and single-pass `encode_group` / `encode_tagged`.

use std::fmt;

use signewton_codec::api::{
    check_absolute_tolerance, check_noise_floor_sigma, decode_group as codec_decode_group,
    time_block_sizes_ticks,
};
use signewton_codec::encoder::EncodeParams;
use signewton_codec::format::MAX_BLOCK_LEN;
use signewton_codec::grids::{tolerance_exponent, tolerance_step, NO_FLOOR_EXP};
use signewton_codec::group::{self, BlockSizing as GroupBlockSizing, TaggedSeries};
use signewton_codec::{
    encode_blocks as codec_encode_blocks, encode_group as codec_encode_group, BlockSizing, Effort,
    EncodeOptions, EncodedGroup, FluxError, Params, SeriesOrder, TaggedOptions, TimeUnit,
};

use crate::prune::{
    prune_axis, PruneError, PruneOptions, Pruned, PrunedIndices, RegularInterval, TimeAxis,
};

/// Default ratio of pruned RMSE allowed as codec `absolute_tolerance` (`0.35`).
pub const DEFAULT_CODEC_TOLERANCE_RATIO: f64 = 0.35;

/// Default fraction of `max_error` reserved for codec quantization (`0.10`, 90/10 split).
pub const DEFAULT_MAX_ERROR_CODEC_FRACTION: f64 = 0.10;

/// Cap on the fraction of `max_error` automatically shifted to the codec (`0.50`, 50/50 split)
/// when the codec's global precision floor exceeds `max_error_codec_fraction * max_error`.
pub const MAX_AUTO_CODEC_FRACTION: f64 = 0.50;

/// Divisor of a block's range in the codec precision floor (`ENCODER.md §6`).
pub fn bits_divisor(max_bits: u8) -> f64 {
    if max_bits >= 16 {
        65_535.0
    } else {
        2.0_f64.powi(i32::from(max_bits)) - 0.5
    }
}

/// Largest per-block codec quantization half-step (`range / bits_divisor(max_bits)`) across
/// `block_sizes` using half-scaled arithmetic so extreme spans never overflow.
pub fn max_block_codec_floor(values: &[f64], block_sizes: &[usize], max_bits: u8) -> f64 {
    let div = bits_divisor(max_bits);
    let mut off = 0usize;
    let mut worst = 0.0_f64;
    for &sz in block_sizes {
        let end = off.saturating_add(sz).min(values.len());
        let block = &values[off..end];
        off = end;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in block {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if lo.is_finite() && hi.is_finite() && hi > lo {
            let half_range = 0.5 * hi - 0.5 * lo;
            worst = worst.max(2.0 * (half_range / div));
        }
    }
    worst
}

/// Whole-series codec precision floor (`global_range / bits_divisor(max_bits)`) using half-scaled
/// arithmetic so extreme spans never overflow.
pub fn global_codec_floor(values: &[f64], max_bits: u8) -> f64 {
    max_block_codec_floor(values, &[values.len()], max_bits)
}

/// Computes the exact end-to-end max interpolation error between original finite samples and the
/// piecewise-linear curve through `(orig_times[kept_indices], decoded_values)`.
pub fn end_to_end_max_error(
    orig_times: &[i64],
    orig_values: &[f64],
    kept_indices: &[usize],
    decoded_values: &[f64],
) -> f64 {
    if kept_indices.is_empty() || decoded_values.is_empty() {
        return 0.0;
    }
    debug_assert_eq!(kept_indices.len(), decoded_values.len());
    let mut worst = 0.0_f64;

    for (&k, &dv) in kept_indices.iter().zip(decoded_values.iter()) {
        let ov = orig_values[k];
        if ov.is_finite() && dv.is_finite() {
            worst = worst.max((ov - dv).abs());
        }
    }

    for s in 0..kept_indices.len().saturating_sub(1) {
        let a = kept_indices[s];
        let b = kept_indices[s + 1];
        let va = decoded_values[s];
        let vb = decoded_values[s + 1];
        if !(va.is_finite() && vb.is_finite()) {
            continue;
        }
        let du = (orig_times[b].wrapping_sub(orig_times[a]) as u64) as f64;
        for j in (a + 1)..b {
            let ov = orig_values[j];
            if !ov.is_finite() {
                continue;
            }
            if du > 0.0 {
                let alpha = ((orig_times[j].wrapping_sub(orig_times[a]) as u64) as f64) / du;
                let pred = va * (1.0 - alpha) + vb * alpha;
                worst = worst.max((ov - pred).abs());
            } else {
                let lo = va.min(vb);
                let hi = va.max(vb);
                worst = worst.max(0.0_f64.max(ov - hi).max(lo - ov));
            }
        }
    }

    worst
}

/// Checks whether the compressed curve's end-to-end max interpolation error exceeded
/// `requested_max_error`, returning `Some(actual_max_error)` when `actual > E * (1 + 1e-12)`.
///
/// Skips decoding on the common fast path where the pruner met `E`, `refit` is off,
/// `target_bits_per_sample` is unset, and `max_block_codec_floor <= (E - pruned_max_error)`.
/// Otherwise decodes once via `decode_fn` and measures true end-to-end error via
/// [`end_to_end_max_error`].
#[allow(clippy::too_many_arguments)]
pub fn measure_max_error_exceeded<F>(
    orig_times: &[i64],
    orig_values: &[f64],
    kept_indices: &[usize],
    pruned_values: &[f64],
    pruned_max_error: f64,
    block_sizes: &[usize],
    max_bits: u8,
    has_target_bits: bool,
    requested_max_error: Option<f64>,
    pruned_max_error_met: bool,
    refit: bool,
    decode_fn: F,
) -> Result<Option<f64>, FluxError>
where
    F: FnOnce() -> Result<Vec<f64>, FluxError>,
{
    let Some(e) = requested_max_error else {
        return Ok(None);
    };
    if pruned_max_error_met && !refit && !has_target_bits {
        let slack = (e - pruned_max_error).max(0.0);
        let floor = max_block_codec_floor(pruned_values, block_sizes, max_bits);
        if floor <= slack * (1.0 + 1e-12) {
            return Ok(None);
        }
    }
    let decoded = decode_fn()?;
    let actual = end_to_end_max_error(orig_times, orig_values, kept_indices, &decoded);
    if actual > e * (1.0 + 1e-12) {
        Ok(Some(actual))
    } else {
        Ok(None)
    }
}

/// Error returned by the joint `prune` + `codec` pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineError {
    Prune(PruneError),
    Codec(FluxError),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prune(err) => err.fmt(f),
            Self::Codec(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for PipelineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Prune(err) => Some(err),
            Self::Codec(err) => Some(err),
        }
    }
}

impl From<PruneError> for PipelineError {
    fn from(err: PruneError) -> Self {
        Self::Prune(err)
    }
}

impl From<FluxError> for PipelineError {
    fn from(err: FluxError) -> Self {
        Self::Codec(err)
    }
}

/// Options controlling joint `prune` -> `codec` tolerance derivation and `max_error` budget split.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineOptions {
    /// Multiplier `ratio * pruned.rmse` for codec `absolute_tolerance` (default `0.35`).
    pub codec_tolerance_ratio: f64,
    /// Fraction of `max_error` reserved for the codec when splitting the budget (`[0.0, 1.0)`,
    /// default `0.10`).
    pub max_error_codec_fraction: f64,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            codec_tolerance_ratio: DEFAULT_CODEC_TOLERANCE_RATIO,
            max_error_codec_fraction: DEFAULT_MAX_ERROR_CODEC_FRACTION,
        }
    }
}

impl PipelineOptions {
    /// Sets `codec_tolerance_ratio`.
    pub const fn with_codec_tolerance_ratio(mut self, ratio: f64) -> Self {
        self.codec_tolerance_ratio = ratio;
        self
    }

    /// Sets `max_error_codec_fraction`.
    pub const fn with_max_error_codec_fraction(mut self, fraction: f64) -> Self {
        self.max_error_codec_fraction = fraction;
        self
    }

    /// Validates both pipeline parameters.
    pub fn validate(&self) -> Result<(), PruneError> {
        if !(self.codec_tolerance_ratio.is_finite() && self.codec_tolerance_ratio >= 0.0) {
            return Err(PruneError::InvalidCodecToleranceRatio);
        }
        if !(self.max_error_codec_fraction.is_finite()
            && (0.0..1.0).contains(&self.max_error_codec_fraction))
        {
            return Err(PruneError::InvalidMaxErrorCodecFraction);
        }
        Ok(())
    }
}

/// Prunes `(times, values)` and derives the codec `absolute_tolerance` using `max_quantize_bits`
/// to reserve up to `MAX_AUTO_CODEC_FRACTION` (`50%`) of `max_error` when `global_codec_floor`
/// exceeds `max_error_codec_fraction * max_error`.
pub fn prune_indices_for_codec_with_bits(
    times: &[i64],
    values: &[f64],
    prune_opts: &PruneOptions,
    pipeline_opts: &PipelineOptions,
    max_quantize_bits: u8,
) -> Result<(PrunedIndices, f64), PruneError> {
    pipeline_opts.validate()?;
    if let Some(me) = prune_opts.max_error {
        if !(me.is_finite() && me >= 0.0) {
            return Err(PruneError::InvalidMaxError);
        }
    }
    if let (Some(e), true) = (
        prune_opts.max_error,
        pipeline_opts.max_error_codec_fraction > 0.0,
    ) {
        let tol_share = if prune_opts.include_regular_intervals.is_none()
            && pipeline_opts.codec_tolerance_ratio > 0.0
        {
            pipeline_opts.max_error_codec_fraction * e
        } else {
            0.0
        };
        let floor_reserve =
            global_codec_floor(values, max_quantize_bits).min(MAX_AUTO_CODEC_FRACTION * e);
        let codec_share = tol_share.max(floor_reserve);
        let prune_e = (e - codec_share).max(0.0);
        let mut res = prune_axis(
            TimeAxis::Int64(times),
            values,
            prune_opts.error_per_point,
            prune_opts.max_points,
            Some(prune_e),
            prune_opts.refit,
            prune_opts.noise_floor,
            prune_opts
                .include_regular_intervals
                .map(RegularInterval::Int),
        )?;
        res.max_error_limit = Some(e);
        res.max_error_met = res.max_error <= e * (1.0 + 1e-12);
        let tol = if res.has_regular_intervals
            || !res.max_error_met
            || pipeline_opts.codec_tolerance_ratio == 0.0
        {
            0.0
        } else {
            (pipeline_opts.codec_tolerance_ratio * res.rmse).min((e - res.max_error).max(0.0))
        };
        Ok((res, tol))
    } else {
        let res = prune_axis(
            TimeAxis::Int64(times),
            values,
            prune_opts.error_per_point,
            prune_opts.max_points,
            prune_opts.max_error,
            prune_opts.refit,
            prune_opts.noise_floor,
            prune_opts
                .include_regular_intervals
                .map(RegularInterval::Int),
        )?;
        let tol = res.codec_tolerance(pipeline_opts.codec_tolerance_ratio, prune_opts.max_error)?;
        Ok((res, tol))
    }
}

/// Prunes `(times, values)` and derives the codec `absolute_tolerance` using the default 16-bit
/// precision floor and 90/10 (up to 50/50) `max_error` budget split when applicable.
pub fn prune_indices_for_codec(
    times: &[i64],
    values: &[f64],
    prune_opts: &PruneOptions,
    pipeline_opts: &PipelineOptions,
) -> Result<(PrunedIndices, f64), PruneError> {
    prune_indices_for_codec_with_bits(times, values, prune_opts, pipeline_opts, 16)
}

/// Prunes `(times, values)` and derives the codec `absolute_tolerance` using the 90/10 `max_error`
/// budget split when applicable.
pub fn prune_for_codec(
    times: &[i64],
    values: &[f64],
    prune_opts: &PruneOptions,
    pipeline_opts: &PipelineOptions,
) -> Result<(Pruned, f64), PruneError> {
    let (res, tol) = prune_indices_for_codec(times, values, prune_opts, pipeline_opts)?;
    let kept_times = res.indices.iter().map(|&idx| times[idx]).collect();
    let pruned = Pruned {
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
    };
    Ok((pruned, tol))
}

/// Input entry for [`encode_tagged`], supporting either pruned or raw pass-through series.
#[derive(Debug, Clone, Copy)]
pub struct PruneSeriesInput<'a> {
    /// Float64 samples for this series.
    pub values: &'a [f64],
    /// Non-decreasing integer timestamp ticks, one per sample.
    pub times: &'a [i64],
    /// Pruning configuration (`None` passes the series through unpruned).
    pub prune: Option<PruneOptions>,
    /// Optional explicit per-block sample counts (only valid when `prune` is `None`).
    pub block_sizes: Option<&'a [usize]>,
    /// Codec `absolute_tolerance` used when `prune` is `None`.
    pub absolute_tolerance: f64,
    /// Codec `noise_floor_sigma` override used when `prune` is `None` (`None` inherits group).
    pub noise_floor_sigma: Option<f64>,
    /// Joint prune + codec options used when `prune` is `Some`.
    pub pipeline: PipelineOptions,
}

impl<'a> PruneSeriesInput<'a> {
    /// Creates a pruned [`PruneSeriesInput`] with default [`PruneOptions`] and
    /// [`PipelineOptions`].
    pub fn new_pruned(values: &'a [f64], times: &'a [i64]) -> Self {
        Self {
            values,
            times,
            prune: Some(PruneOptions::default()),
            block_sizes: None,
            absolute_tolerance: 0.0,
            noise_floor_sigma: Some(0.0),
            pipeline: PipelineOptions::default(),
        }
    }

    /// Creates a raw (unpruned) pass-through [`PruneSeriesInput`].
    pub fn new_raw(values: &'a [f64], times: &'a [i64]) -> Self {
        Self {
            values,
            times,
            prune: None,
            block_sizes: None,
            absolute_tolerance: 0.0,
            noise_floor_sigma: None,
            pipeline: PipelineOptions::default(),
        }
    }

    /// Sets [`PruneOptions`] (`Some` to prune, `None` for raw pass-through).
    pub const fn with_prune(mut self, prune: Option<PruneOptions>) -> Self {
        self.prune = prune;
        self
    }

    /// Sets explicit per-block sample counts (only valid when `prune` is `None`).
    pub const fn with_block_sizes(mut self, block_sizes: &'a [usize]) -> Self {
        self.block_sizes = Some(block_sizes);
        self
    }

    /// Sets the raw pass-through `absolute_tolerance`.
    pub const fn with_tolerance(mut self, absolute_tolerance: f64) -> Self {
        self.absolute_tolerance = absolute_tolerance;
        self
    }

    /// Sets the raw pass-through `noise_floor_sigma` override.
    pub const fn with_noise_floor_sigma(mut self, noise_floor_sigma: f64) -> Self {
        self.noise_floor_sigma = Some(noise_floor_sigma);
        self
    }

    /// Sets [`PipelineOptions`].
    pub const fn with_pipeline(mut self, pipeline: PipelineOptions) -> Self {
        self.pipeline = pipeline;
        self
    }
}

/// Per-series diagnostics from pruning inside [`encode_group`] or [`encode_tagged`].
#[derive(Debug, Clone, PartialEq)]
pub struct PruneDiagnostics {
    pub kept_count: usize,
    pub n_live: usize,
    pub min_points: usize,
    pub gaps: usize,
    pub intervals: usize,
    pub span: f64,
    pub noise: f64,
    pub rmse: f64,
    pub pruned_max_error: f64,
    pub rmse_met: bool,
    /// Whether end-to-end max interpolation error met `max_error` (`true` when unset or unmet == `None`).
    pub max_error_met: bool,
    pub max_points_met: bool,
    /// Measured end-to-end max interpolation error whenever it exceeded the requested `max_error`
    /// budget (whether due to `max_points` relaxation, `refit`, or codec quantization), or `None`
    /// when within budget or unset.
    pub max_error_exceeded: Option<f64>,
}

/// Result of [`encode_group`], containing the compressed block group and prune diagnostics.
#[derive(Debug, Clone)]
pub struct EncodedPrunedGroup {
    pub group: EncodedGroup,
    pub diagnostics: PruneDiagnostics,
}

/// Result of [`encode_tagged`], containing the compressed block group, stored series order, and
/// per-input-series prune diagnostics (`None` for raw pass-through entries).
#[derive(Debug, Clone)]
pub struct EncodedPrunedTagged {
    pub group: EncodedGroup,
    pub diagnostics: Vec<Option<PruneDiagnostics>>,
    pub series_order: Vec<usize>,
}

fn validate_group_sizing(sizing: &GroupBlockSizing) -> Result<(), FluxError> {
    match sizing {
        GroupBlockSizing::Fixed(bl) => {
            if *bl == 0 || *bl > MAX_BLOCK_LEN {
                return Err(FluxError::InvalidFormat(format!(
                    "block_len must be from 1 to {MAX_BLOCK_LEN}, got {bl}"
                )));
            }
            Ok(())
        }
        GroupBlockSizing::Time {
            preferred_size,
            preferred_durations,
            max_block_len,
        } => {
            if *preferred_size == 0 {
                return Err(FluxError::InvalidFormat(
                    "preferred_size must be a positive integer, got 0".to_string(),
                ));
            }
            if *max_block_len == 0 || *max_block_len > MAX_BLOCK_LEN {
                return Err(FluxError::InvalidFormat(format!(
                    "max_block_len must be an integer from 1 to {MAX_BLOCK_LEN}, got {max_block_len}"
                )));
            }
            if preferred_durations.is_empty() || preferred_durations.iter().any(|&d| d <= 0) {
                return Err(FluxError::InvalidFormat(
                    "preferred_durations must be non-empty positive integers".to_string(),
                ));
            }
            Ok(())
        }
    }
}

fn resolve_block_sizing(
    sizing: &BlockSizing,
    unit: TimeUnit,
) -> Result<GroupBlockSizing, FluxError> {
    match sizing {
        BlockSizing::Fixed(bl) => {
            sizing.validate()?;
            Ok(GroupBlockSizing::Fixed(*bl))
        }
        BlockSizing::Time(ts) => {
            let durs = ts.resolve_durations(unit)?;
            Ok(GroupBlockSizing::Time {
                preferred_size: ts.preferred_size,
                preferred_durations: durs,
                max_block_len: ts.max_block_len,
            })
        }
    }
}

fn fixed_block_sizes(n: usize, bl: usize) -> Vec<i64> {
    if n == 0 {
        return Vec::new();
    }
    let num_blocks = n.div_ceil(bl);
    let mut sizes = vec![bl as i64; num_blocks];
    sizes[num_blocks - 1] = (n - (num_blocks - 1) * bl) as i64;
    sizes
}

fn validate_raw_ticks(ticks: &[i64]) -> Result<(), FluxError> {
    if ticks.is_empty() {
        return Ok(());
    }
    if ticks[0] == i64::MIN {
        return Err(FluxError::InvalidFormat("times contain NaT".to_string()));
    }
    for i in 1..ticks.len() {
        if ticks[i] < ticks[i - 1] {
            return Err(FluxError::InvalidFormat(format!(
                "times decrease at index {i} ({} < {})",
                ticks[i],
                ticks[i - 1]
            )));
        }
    }
    Ok(())
}

/// Shared implementation for [`encode_group`] and Python `prune_encode_group` using pre-resolved
/// tick block sizing.
pub fn encode_group_with_sizing(
    times: &[i64],
    values: &[f64],
    unit: TimeUnit,
    sizing: &GroupBlockSizing,
    prune_opts: &PruneOptions,
    pipeline_opts: &PipelineOptions,
    encode_opts: &EncodeOptions<'_>,
) -> Result<EncodedPrunedGroup, PipelineError> {
    encode_opts.params.validate()?;
    if encode_opts.params.time_error != 0.0 {
        return Err(PipelineError::Codec(FluxError::InvalidFormat(
            "time_error must be 0 when pruning".to_string(),
        )));
    }
    validate_group_sizing(sizing)?;
    let (pruned, tol) = prune_indices_for_codec_with_bits(
        times,
        values,
        prune_opts,
        pipeline_opts,
        encode_opts.params.max_quantize_bits,
    )?;
    let kept_times: Vec<i64> = pruned.indices.iter().map(|&idx| times[idx]).collect();

    let mut codec_opts = encode_opts.clone();
    codec_opts.params.noise_floor_sigma = 0.0;
    codec_opts.times = Some((&kept_times, unit));
    codec_opts.absolute_tolerance = tol;

    let (enc, block_sizes_usize): (EncodedGroup, Vec<usize>) = match sizing {
        GroupBlockSizing::Fixed(block_len) => {
            let enc = codec_encode_group(&pruned.values, *block_len, &codec_opts)?;
            let sizes_i64 = fixed_block_sizes(kept_times.len(), *block_len);
            (enc, sizes_i64.iter().map(|&s| s as usize).collect())
        }
        GroupBlockSizing::Time {
            preferred_size,
            preferred_durations,
            max_block_len,
        } => {
            let sizes_i64 = time_block_sizes_ticks(
                &kept_times,
                *preferred_size,
                preferred_durations,
                *max_block_len,
            )?;
            let sizes_usize: Vec<usize> = sizes_i64.iter().map(|&s| s as usize).collect();
            let enc = codec_encode_blocks(&pruned.values, &sizes_usize, &codec_opts)?;
            (enc, sizes_usize)
        }
    };

    let exceeded = measure_max_error_exceeded(
        times,
        values,
        &pruned.indices,
        &pruned.values,
        pruned.max_error,
        &block_sizes_usize,
        codec_opts.params.max_quantize_bits,
        codec_opts.params.target_bits_per_sample.is_some(),
        prune_opts.max_error,
        pruned.max_error_met,
        prune_opts.refit,
        || codec_decode_group(&enc.payload).map(|d| d.values),
    )?;
    let e2e_met = prune_opts.max_error.is_none() || exceeded.is_none();

    let diagnostics = PruneDiagnostics {
        kept_count: pruned.indices.len(),
        n_live: pruned.n_live,
        min_points: pruned.min_points,
        gaps: pruned.gaps,
        intervals: pruned.intervals,
        span: pruned.span,
        noise: pruned.noise,
        rmse: pruned.rmse,
        pruned_max_error: pruned.max_error,
        rmse_met: pruned.rmse_met,
        max_error_met: e2e_met,
        max_points_met: pruned.max_points_met,
        max_error_exceeded: exceeded,
    };
    Ok(EncodedPrunedGroup {
        group: enc,
        diagnostics,
    })
}

/// Prunes `(times, values)` and encodes the kept points into a compressed block group.
///
/// Disables the codec's noise floor (`noise_floor_sigma = 0.0`), splits `max_error` 90/10 (or up
/// to 50/50 when `global_codec_floor` exceeds `0.1 * max_error`), and populates
/// `diagnostics.max_error_met` and `diagnostics.max_error_exceeded` whenever end-to-end max
/// interpolation error exceeds `max_error`.
pub fn encode_group(
    times: &[i64],
    values: &[f64],
    unit: TimeUnit,
    block_sizing: BlockSizing,
    prune_opts: &PruneOptions,
    pipeline_opts: &PipelineOptions,
    encode_opts: &EncodeOptions<'_>,
) -> Result<EncodedPrunedGroup, PipelineError> {
    let sizing = resolve_block_sizing(&block_sizing, unit)?;
    encode_group_with_sizing(
        times,
        values,
        unit,
        &sizing,
        prune_opts,
        pipeline_opts,
        encode_opts,
    )
}

enum PreparedEntry<'a> {
    Pruned {
        tag: &'a str,
        orig_times: &'a [i64],
        orig_values: &'a [f64],
        kept_indices: Vec<usize>,
        values: Vec<f64>,
        ticks: Vec<i64>,
        block_sizes: Vec<i64>,
        tol: (i16, f64),
        requested_max_error: Option<f64>,
        pruned_max_error_met: bool,
        refit: bool,
    },
    Raw {
        tag: &'a str,
        values: &'a [f64],
        ticks: &'a [i64],
        block_sizes: Vec<i64>,
        tol: (i16, f64),
        noise_factor: Option<f64>,
    },
}

/// Shared implementation for [`encode_tagged`] and Python `prune_encode_tagged` using pre-resolved
/// tick block sizing and pre-validated codec settings.
pub fn encode_tagged_with_sizing(
    series: &[(&str, PruneSeriesInput<'_>)],
    unit: TimeUnit,
    sizing: &GroupBlockSizing,
    params: &Params,
    effort: Effort,
    order: SeriesOrder,
) -> Result<EncodedPrunedTagged, PipelineError> {
    params.validate()?;
    validate_group_sizing(sizing)?;
    if params.time_error != 0.0 && series.iter().any(|(_, item)| item.prune.is_some()) {
        return Err(PipelineError::Codec(FluxError::InvalidFormat(
            "time_error must be 0 when pruning".to_string(),
        )));
    }

    let policy = effort.policy();
    let base_params = EncodeParams {
        min_bits: params.min_quantize_bits,
        max_bits: params.max_quantize_bits,
        orders_mask: params.diff_orders.mask(),
        noise_factor: params.noise_floor_sigma,
        target_bits: params.target_bits_per_sample.unwrap_or(0.0),
        grids: params.grids.to_code(),
        tolerance_exp: NO_FLOOR_EXP,
        tol_step: 0.0,
    };

    let n_series = series.len();
    let mut prepared = Vec::with_capacity(n_series);
    let mut diagnostics: Vec<Option<PruneDiagnostics>> = Vec::with_capacity(n_series);

    for &(tag, ref item) in series {
        if let Some(prune_opts) = item.prune {
            if item.block_sizes.is_some() {
                return Err(PipelineError::Codec(FluxError::InvalidFormat(format!(
                    "series {tag:?}: block_sizes cannot be set when prune is enabled"
                ))));
            }
            let (pruned, tol) = prune_indices_for_codec_with_bits(
                item.times,
                item.values,
                &prune_opts,
                &item.pipeline,
                params.max_quantize_bits,
            )?;
            let kept_times: Vec<i64> = pruned.indices.iter().map(|&idx| item.times[idx]).collect();
            let block_sizes = match sizing {
                GroupBlockSizing::Fixed(bl) => fixed_block_sizes(kept_times.len(), *bl),
                GroupBlockSizing::Time {
                    preferred_size,
                    preferred_durations,
                    max_block_len,
                } => time_block_sizes_ticks(
                    &kept_times,
                    *preferred_size,
                    preferred_durations,
                    *max_block_len,
                )?,
            };
            diagnostics.push(Some(PruneDiagnostics {
                kept_count: pruned.indices.len(),
                n_live: pruned.n_live,
                min_points: pruned.min_points,
                gaps: pruned.gaps,
                intervals: pruned.intervals,
                span: pruned.span,
                noise: pruned.noise,
                rmse: pruned.rmse,
                pruned_max_error: pruned.max_error,
                rmse_met: pruned.rmse_met,
                max_error_met: pruned.max_error_met,
                max_points_met: pruned.max_points_met,
                max_error_exceeded: None,
            }));
            prepared.push(PreparedEntry::Pruned {
                tag,
                orig_times: item.times,
                orig_values: item.values,
                kept_indices: pruned.indices,
                values: pruned.values,
                ticks: kept_times,
                block_sizes,
                tol: (tolerance_exponent(tol), tolerance_step(tol)),
                requested_max_error: prune_opts.max_error,
                pruned_max_error_met: pruned.max_error_met,
                refit: prune_opts.refit,
            });
        } else {
            let tol = check_absolute_tolerance(item.absolute_tolerance)?;
            let nf = item
                .noise_floor_sigma
                .map(check_noise_floor_sigma)
                .transpose()?;
            if item.times.len() != item.values.len() {
                return Err(PipelineError::Codec(FluxError::InvalidFormat(format!(
                    "series {tag:?}: {} times for {} samples",
                    item.times.len(),
                    item.values.len()
                ))));
            }
            let block_sizes = match item.block_sizes {
                Some(explicit) => {
                    let mut out = Vec::with_capacity(explicit.len());
                    let mut sum = 0usize;
                    for &sz in explicit {
                        if sz > MAX_BLOCK_LEN {
                            return Err(PipelineError::Codec(FluxError::InvalidFormat(format!(
                                "series {tag:?}: block sizes must be from 0 to {MAX_BLOCK_LEN}, got {sz}"
                            ))));
                        }
                        sum = sum.checked_add(sz).ok_or_else(|| {
                            PipelineError::Codec(FluxError::InvalidFormat(format!(
                                "series {tag:?}: block_sizes sum overflows"
                            )))
                        })?;
                        out.push(sz as i64);
                    }
                    if sum != item.values.len() {
                        return Err(PipelineError::Codec(FluxError::InvalidFormat(format!(
                            "series {tag:?}: block_sizes don't add up to its samples"
                        ))));
                    }
                    out
                }
                None => {
                    validate_raw_ticks(item.times)?;
                    match sizing {
                        GroupBlockSizing::Fixed(bl) => fixed_block_sizes(item.times.len(), *bl),
                        GroupBlockSizing::Time {
                            preferred_size,
                            preferred_durations,
                            max_block_len,
                        } => time_block_sizes_ticks(
                            item.times,
                            *preferred_size,
                            preferred_durations,
                            *max_block_len,
                        )?,
                    }
                }
            };
            diagnostics.push(None);
            prepared.push(PreparedEntry::Raw {
                tag,
                values: item.values,
                ticks: item.times,
                block_sizes,
                tol: (tolerance_exponent(tol), tolerance_step(tol)),
                noise_factor: nf,
            });
        }
    }

    let tagged: Vec<TaggedSeries<'_>> = prepared
        .iter()
        .map(|entry| match entry {
            PreparedEntry::Pruned {
                tag,
                values,
                ticks,
                block_sizes,
                tol,
                ..
            } => TaggedSeries {
                tag,
                samples: values,
                block_sizes,
                ticks: Some(ticks),
                tolerance: Some(*tol),
                noise_factor: Some(0.0),
            },
            PreparedEntry::Raw {
                tag,
                values,
                ticks,
                block_sizes,
                tol,
                noise_factor,
            } => TaggedSeries {
                tag,
                samples: values,
                block_sizes,
                ticks: Some(ticks),
                tolerance: Some(*tol),
                noise_factor: *noise_factor,
            },
        })
        .collect();

    let enc = group::encode_tagged_group(
        &tagged,
        unit.to_code(),
        params.time_error,
        &base_params,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
        order,
    )?;

    // Rare-path check: if any pruned series has a codec floor exceeding its leftover slack,
    // lazily decode the group once and record true end-to-end max error when it exceeds `E`.
    let mut decoded_cache: Option<(signewton_codec::DecodedGroup, Vec<(usize, usize)>)> = None;
    let has_target_bits = params.target_bits_per_sample.is_some();
    for (i, entry) in prepared.iter().enumerate() {
        let PreparedEntry::Pruned {
            orig_times,
            orig_values,
            kept_indices,
            values,
            block_sizes,
            requested_max_error,
            pruned_max_error_met,
            refit,
            ..
        } = entry
        else {
            continue;
        };
        let Some(diag) = diagnostics[i].as_mut() else {
            continue;
        };
        let sizes_usize: Vec<usize> = block_sizes.iter().map(|&s| s as usize).collect();
        let exceeded = measure_max_error_exceeded(
            orig_times,
            orig_values,
            kept_indices,
            values,
            diag.pruned_max_error,
            &sizes_usize,
            params.max_quantize_bits,
            has_target_bits,
            *requested_max_error,
            *pruned_max_error_met,
            *refit,
            || {
                if decoded_cache.is_none() {
                    let dec = codec_decode_group(&enc.group.payload)?;
                    let mut ranges = vec![(0usize, 0usize); n_series];
                    let counts = enc.group.series_block_counts.as_deref().unwrap_or(&[]);
                    let mut b_pos = 0usize;
                    let mut s_pos = 0usize;
                    for (&in_idx, &b_cnt) in enc.series_order.iter().zip(counts.iter()) {
                        let n_samp: usize = dec.block_sizes[b_pos..b_pos + b_cnt]
                            .iter()
                            .map(|&v| v as usize)
                            .sum();
                        ranges[in_idx] = (s_pos, s_pos + n_samp);
                        b_pos += b_cnt;
                        s_pos += n_samp;
                    }
                    decoded_cache = Some((dec, ranges));
                }
                let (ref dec, ref ranges) = decoded_cache.as_ref().unwrap();
                let (s0, s1) = ranges[i];
                Ok(dec.values[s0..s1].to_vec())
            },
        )?;
        diag.max_error_exceeded = exceeded;
        diag.max_error_met = requested_max_error.is_none() || exceeded.is_none();
    }

    Ok(EncodedPrunedTagged {
        group: enc.group,
        diagnostics,
        series_order: enc.series_order,
    })
}

/// Prunes (where `prune: Some`) and encodes multiple tagged series into a single compressed block
/// group.
pub fn encode_tagged(
    series: &[(&str, PruneSeriesInput<'_>)],
    unit: TimeUnit,
    opts: &TaggedOptions,
) -> Result<EncodedPrunedTagged, PipelineError> {
    let sizing = resolve_block_sizing(&opts.block_sizing, unit)?;
    encode_tagged_with_sizing(series, unit, &sizing, &opts.params, opts.effort, opts.order)
}
