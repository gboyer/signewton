// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Joint `prune` + `codec` pipelining: 90/10 `max_error` budget splitting, per-series
//! `codec_tolerance`, and single-pass `encode_group` / `encode_tagged`.

use std::fmt;

use signewton_codec::{
    encode_blocks as codec_encode_blocks, encode_group as codec_encode_group,
    encode_tagged as codec_encode_tagged, time_block_sizes, BlockSizing, EncodeOptions,
    EncodedGroup, FluxError, SeriesInput, TaggedOptions, TimeUnit,
};

use crate::prune::{
    prune_axis, PruneError, PruneOptions, Pruned, PrunedIndices, RegularInterval, TimeAxis,
};

/// Default ratio of pruned RMSE allowed as codec `absolute_tolerance` (`0.35`).
pub const DEFAULT_CODEC_TOLERANCE_RATIO: f64 = 0.35;

/// Default fraction of `max_error` reserved for codec quantization (`0.10`, 90/10 split).
pub const DEFAULT_MAX_ERROR_CODEC_FRACTION: f64 = 0.10;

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

/// Checks whether codec quantization pushed end-to-end error past `requested_max_error`.
///
/// Skips decoding completely unless the codec's precision floor (`range / bits_divisor(max_bits)`,
/// or any `target_bits_per_sample` cap) exceeds the leftover slack `(E - pruned_max_error)`.
/// On that rare path, decodes once via `decode_fn` and returns the measured vertex error if
/// `pruned_max_error + vertex_err > E * (1 + 1e-12)`, else `0.0`.
#[allow(clippy::too_many_arguments)]
pub fn measure_codec_vertex_overshoot<F>(
    pruned_values: &[f64],
    pruned_max_error: f64,
    block_sizes: &[usize],
    max_bits: u8,
    has_target_bits: bool,
    requested_max_error: Option<f64>,
    pruned_max_error_met: bool,
    decode_fn: F,
) -> Result<f64, FluxError>
where
    F: FnOnce() -> Result<Vec<f64>, FluxError>,
{
    let Some(e) = requested_max_error else {
        return Ok(0.0);
    };
    if !pruned_max_error_met {
        return Ok(0.0);
    }
    let slack = (e - pruned_max_error).max(0.0);
    let floor = if has_target_bits {
        f64::INFINITY
    } else {
        max_block_codec_floor(pruned_values, block_sizes, max_bits)
    };
    if floor <= slack * (1.0 + 1e-12) {
        return Ok(0.0);
    }
    let decoded = decode_fn()?;
    let mut max_vertex_err = 0.0_f64;
    for (&orig, &dec) in pruned_values.iter().zip(decoded.iter()) {
        if orig.is_finite() && dec.is_finite() {
            max_vertex_err = max_vertex_err.max((orig - dec).abs());
        }
    }
    if pruned_max_error + max_vertex_err > e * (1.0 + 1e-12) {
        Ok(max_vertex_err)
    } else {
        Ok(0.0)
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

/// Prunes `(times, values)` and derives the codec `absolute_tolerance` using the 90/10 `max_error`
/// budget split when applicable, returning `(PrunedIndices, codec_tolerance)`.
pub fn prune_indices_for_codec(
    times: &[i64],
    values: &[f64],
    prune_opts: &PruneOptions,
    pipeline_opts: &PipelineOptions,
) -> Result<(PrunedIndices, f64), PruneError> {
    pipeline_opts.validate()?;
    if let Some(me) = prune_opts.max_error {
        if !(me.is_finite() && me >= 0.0) {
            return Err(PruneError::InvalidMaxError);
        }
    }
    let split_budget = prune_opts.max_error.is_some()
        && prune_opts.include_regular_intervals.is_none()
        && pipeline_opts.codec_tolerance_ratio > 0.0
        && pipeline_opts.max_error_codec_fraction > 0.0;

    if split_budget {
        let e = prune_opts.max_error.unwrap();
        let prune_e = (1.0 - pipeline_opts.max_error_codec_fraction) * e;
        let mut res = prune_axis(
            TimeAxis::Int64(times),
            values,
            prune_opts.error_per_point,
            prune_opts.max_points,
            Some(prune_e),
            prune_opts.refit,
            prune_opts.noise_floor,
            None,
        )?;
        res.max_error_limit = Some(e);
        res.max_error_met = res.max_error <= e * (1.0 + 1e-12);
        let tol = if res.max_error_met {
            (pipeline_opts.codec_tolerance_ratio * res.rmse).min((e - res.max_error).max(0.0))
        } else {
            0.0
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

/// Prunes `(times, values)` and encodes the kept points into a compressed block group.
///
/// Always disables the codec's noise floor (`noise_floor_sigma = 0.0`) so codec quantization does
/// not coarsen pruned curves past their error budget.
pub fn encode_group(
    times: &[i64],
    values: &[f64],
    unit: TimeUnit,
    block_sizing: BlockSizing,
    prune_opts: &PruneOptions,
    pipeline_opts: &PipelineOptions,
    encode_opts: &EncodeOptions<'_>,
) -> Result<EncodedGroup, PipelineError> {
    encode_opts.params.validate()?;
    if encode_opts.params.time_error != 0.0 {
        return Err(PipelineError::Codec(FluxError::InvalidFormat(
            "time_error must be 0 when pruning".to_string(),
        )));
    }
    block_sizing.validate()?;
    let (pruned, tol) = prune_for_codec(times, values, prune_opts, pipeline_opts)?;

    let mut codec_opts = encode_opts.clone();
    codec_opts.params.noise_floor_sigma = 0.0;
    codec_opts.times = Some((&pruned.times, unit));
    codec_opts.absolute_tolerance = tol;

    match block_sizing {
        BlockSizing::Fixed(block_len) => {
            Ok(codec_encode_group(&pruned.values, block_len, &codec_opts)?)
        }
        BlockSizing::Time(ref ts) => {
            let sizes = time_block_sizes(&pruned.times, unit, ts)?;
            Ok(codec_encode_blocks(&pruned.values, &sizes, &codec_opts)?)
        }
    }
}

enum PreparedEntry<'a> {
    Pruned {
        tag: &'a str,
        pruned: Pruned,
        tolerance: f64,
    },
    Raw {
        tag: &'a str,
        input: &'a PruneSeriesInput<'a>,
    },
}

/// Prunes (where `prune: Some`) and encodes multiple tagged series into a single compressed block
/// group.
pub fn encode_tagged(
    series: &[(&str, PruneSeriesInput<'_>)],
    unit: TimeUnit,
    opts: &TaggedOptions,
) -> Result<EncodedGroup, PipelineError> {
    opts.params.validate()?;
    opts.block_sizing.validate()?;
    if opts.params.time_error != 0.0 && series.iter().any(|(_, item)| item.prune.is_some()) {
        return Err(PipelineError::Codec(FluxError::InvalidFormat(
            "time_error must be 0 when pruning".to_string(),
        )));
    }

    let mut prepared = Vec::with_capacity(series.len());
    for &(tag, ref item) in series {
        if let Some(prune_opts) = item.prune {
            if item.block_sizes.is_some() {
                return Err(PipelineError::Codec(FluxError::InvalidFormat(format!(
                    "series {tag:?}: block_sizes cannot be set when prune is enabled"
                ))));
            }
            let (pruned, tolerance) =
                prune_for_codec(item.times, item.values, &prune_opts, &item.pipeline)?;
            prepared.push(PreparedEntry::Pruned {
                tag,
                pruned,
                tolerance,
            });
        } else {
            prepared.push(PreparedEntry::Raw { tag, input: item });
        }
    }

    let mut codec_series: Vec<(&str, SeriesInput<'_>)> = Vec::with_capacity(prepared.len());
    for entry in &prepared {
        match entry {
            PreparedEntry::Pruned {
                tag,
                pruned,
                tolerance,
            } => {
                codec_series.push((
                    *tag,
                    SeriesInput::new(&pruned.values, &pruned.times)
                        .with_tolerance(*tolerance)
                        .with_noise_floor_sigma(0.0),
                ));
            }
            PreparedEntry::Raw { tag, input } => {
                let mut si = SeriesInput::new(input.values, input.times)
                    .with_tolerance(input.absolute_tolerance);
                if let Some(bs) = input.block_sizes {
                    si = si.with_block_sizes(bs);
                }
                if let Some(nf) = input.noise_floor_sigma {
                    si = si.with_noise_floor_sigma(nf);
                }
                codec_series.push((*tag, si));
            }
        }
    }

    Ok(codec_encode_tagged(&codec_series, unit, opts)?)
}
