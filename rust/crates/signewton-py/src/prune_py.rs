// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! PyO3 bindings for `signewton_prune` without holding the GIL.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::IntoPyObjectExt;
use signewton_codec::api::{DiffOrders, Effort, EncodeOptions, FluxError, Grids, Params, TimeUnit};
use signewton_codec::format::MAX_BLOCK_LEN;
use signewton_codec::group::{self, BlockSizing as GroupBlockSizing};
use signewton_prune::guard::{errors_kernel, max_error_kernel};
use signewton_prune::noise::{
    estimate_prune_noise_f64, estimate_prune_noise_i64, estimate_prune_noise_u64,
};
use signewton_prune::pipeline::{
    encode_group_with_sizing, encode_tagged_with_sizing, PipelineError, PipelineOptions,
    PruneSeriesInput, DEFAULT_CODEC_TOLERANCE_RATIO, DEFAULT_MAX_ERROR_CODEC_FRACTION,
};
use signewton_prune::rank::refine_kernel;
use signewton_prune::refit::refit_kernel;
use signewton_prune::scale::trim_aad_scale;
use signewton_prune::{
    prune_axis, rank_axis, PruneError, PruneOptions, RegularInterval, TimeAxis, DEFAULT_NOISE_FLOOR,
};

use crate::{decode_err_to_py, encoded_group_to_py, EncodedGroupPy};

// PyO3's `IntoPyObject` tuple impl stops at 12 elements, so >12-element tuples use `PyTuple::new`.

fn prune_err_to_py(err: PruneError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn pipeline_err_to_py(py: Python<'_>, err: PipelineError) -> PyErr {
    match err {
        PipelineError::Prune(e) => prune_err_to_py(e),
        PipelineError::Codec(e) => decode_err_to_py(py, e),
    }
}

fn resolve_py_group_sizing(
    fixed_block_len: Option<usize>,
    preferred_size: usize,
    preferred_durations: Option<Vec<i64>>,
    max_block_len: usize,
) -> PyResult<GroupBlockSizing> {
    match fixed_block_len {
        Some(bl) => Ok(GroupBlockSizing::Fixed(bl)),
        None => {
            let durs = preferred_durations.ok_or_else(|| {
                PyValueError::new_err("preferred_durations required when fixed_block_len is None")
            })?;
            Ok(GroupBlockSizing::Time {
                preferred_size,
                preferred_durations: durs,
                max_block_len,
            })
        }
    }
}

fn parse_regular_interval(
    interval_int: Option<i64>,
    interval_float: Option<f64>,
) -> PyResult<Option<RegularInterval>> {
    match (interval_int, interval_float) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "cannot specify both integer and float regular interval",
        )),
        (Some(step), None) => Ok(Some(RegularInterval::Int(step))),
        (None, Some(step)) => Ok(Some(RegularInterval::Float(step))),
        (None, None) => Ok(None),
    }
}

fn usize_slice_to_py<'py>(py: Python<'py>, indices: &[usize]) -> Bound<'py, PyArray1<i64>> {
    let v: Vec<i64> = indices.iter().map(|&i| i as i64).collect();
    PyArray1::from_vec(py, v)
}

fn validate_keep(keep: &[i64], n: usize) -> PyResult<Vec<usize>> {
    let mut out = Vec::with_capacity(keep.len());
    let mut prev: Option<usize> = None;
    for &k in keep {
        if k < 0 || (k as usize) >= n {
            return Err(PyValueError::new_err(format!(
                "keep index {k} out of bounds for length {n}"
            )));
        }
        let ku = k as usize;
        if let Some(p) = prev {
            if ku < p {
                return Err(PyValueError::new_err("keep indices must be sorted"));
            }
        }
        prev = Some(ku);
        out.push(ku);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_prune<'py>(
    py: Python<'py>,
    times: TimeAxis<'_>,
    values: &[f64],
    error_per_point: Option<f64>,
    max_points: Option<usize>,
    max_error: Option<f64>,
    refit: bool,
    noise_floor: f64,
    interval: Option<RegularInterval>,
) -> PyResult<Bound<'py, PyTuple>> {
    let res = py
        .detach(|| {
            prune_axis(
                times,
                values,
                error_per_point,
                max_points,
                max_error,
                refit,
                noise_floor,
                interval,
            )
        })
        .map_err(prune_err_to_py)?;
    PyTuple::new(
        py,
        [
            usize_slice_to_py(py, &res.indices).into_any(),
            PyArray1::from_vec(py, res.values).into_any(),
            res.noise.into_bound_py_any(py)?,
            res.rmse.into_bound_py_any(py)?,
            res.max_error.into_bound_py_any(py)?,
            res.rmse_met.into_bound_py_any(py)?,
            res.max_error_met.into_bound_py_any(py)?,
            res.max_points_met.into_bound_py_any(py)?,
            res.gaps.into_bound_py_any(py)?,
            res.intervals.into_bound_py_any(py)?,
            res.min_points.into_bound_py_any(py)?,
            res.span.into_bound_py_any(py)?,
            res.n_live.into_bound_py_any(py)?,
        ],
    )
}

fn run_rank<'py>(
    py: Python<'py>,
    times: TimeAxis<'_>,
    values: &[f64],
    interval: Option<RegularInterval>,
) -> PyResult<Bound<'py, PyTuple>> {
    let r = py
        .detach(|| rank_axis(times, values, interval))
        .map_err(prune_err_to_py)?;
    PyTuple::new(
        py,
        [
            r.n.into_bound_py_any(py)?,
            r.gaps.into_bound_py_any(py)?,
            r.intervals.into_bound_py_any(py)?,
            usize_slice_to_py(py, r.required_local()).into_any(),
            usize_slice_to_py(py, r.removed_local()).into_any(),
            PyArray1::from_slice(py, r.sq_error()).into_any(),
            PyArray1::from_slice(py, r.tau()).into_any(),
            PyArray1::from_slice(py, r.y()).into_any(),
            usize_slice_to_py(py, r.live()).into_any(),
            r.span().into_bound_py_any(py)?,
            r.noise_rel().into_bound_py_any(py)?,
            r.size().into_bound_py_any(py)?,
            r.offset().into_bound_py_any(py)?,
            r.work_scale().into_bound_py_any(py)?,
        ],
    )
}

#[pyfunction]
#[pyo3(signature = (
    times,
    values,
    error_per_point = None,
    max_points = None,
    max_error = None,
    refit = false,
    noise_floor = DEFAULT_NOISE_FLOOR,
    include_regular_intervals_int = None,
    include_regular_intervals_float = None,
))]
#[allow(clippy::too_many_arguments)]
fn prune_i64<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<i64>,
    values: PyReadonlyArray1<f64>,
    error_per_point: Option<f64>,
    max_points: Option<usize>,
    max_error: Option<f64>,
    refit: bool,
    noise_floor: f64,
    include_regular_intervals_int: Option<i64>,
    include_regular_intervals_float: Option<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let times = times.as_slice()?;
    let values = values.as_slice()?;
    let interval = parse_regular_interval(
        include_regular_intervals_int,
        include_regular_intervals_float,
    )?;
    run_prune(
        py,
        TimeAxis::Int64(times),
        values,
        error_per_point,
        max_points,
        max_error,
        refit,
        noise_floor,
        interval,
    )
}

#[pyfunction]
#[pyo3(signature = (
    times,
    values,
    error_per_point = None,
    max_points = None,
    max_error = None,
    refit = false,
    noise_floor = DEFAULT_NOISE_FLOOR,
    include_regular_intervals_int = None,
    include_regular_intervals_float = None,
))]
#[allow(clippy::too_many_arguments)]
fn prune_u64<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<u64>,
    values: PyReadonlyArray1<f64>,
    error_per_point: Option<f64>,
    max_points: Option<usize>,
    max_error: Option<f64>,
    refit: bool,
    noise_floor: f64,
    include_regular_intervals_int: Option<i64>,
    include_regular_intervals_float: Option<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let times = times.as_slice()?;
    let values = values.as_slice()?;
    let interval = parse_regular_interval(
        include_regular_intervals_int,
        include_regular_intervals_float,
    )?;
    run_prune(
        py,
        TimeAxis::UInt64(times),
        values,
        error_per_point,
        max_points,
        max_error,
        refit,
        noise_floor,
        interval,
    )
}

#[pyfunction]
#[pyo3(signature = (
    times,
    values,
    error_per_point = None,
    max_points = None,
    max_error = None,
    refit = false,
    noise_floor = DEFAULT_NOISE_FLOOR,
    include_regular_intervals_int = None,
    include_regular_intervals_float = None,
))]
#[allow(clippy::too_many_arguments)]
fn prune_f64<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<f64>,
    values: PyReadonlyArray1<f64>,
    error_per_point: Option<f64>,
    max_points: Option<usize>,
    max_error: Option<f64>,
    refit: bool,
    noise_floor: f64,
    include_regular_intervals_int: Option<i64>,
    include_regular_intervals_float: Option<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let times = times.as_slice()?;
    let values = values.as_slice()?;
    let interval = parse_regular_interval(
        include_regular_intervals_int,
        include_regular_intervals_float,
    )?;
    run_prune(
        py,
        TimeAxis::Float64(times),
        values,
        error_per_point,
        max_points,
        max_error,
        refit,
        noise_floor,
        interval,
    )
}

#[pyfunction]
#[pyo3(signature = (
    times,
    values,
    include_regular_intervals_int = None,
    include_regular_intervals_float = None,
))]
fn prune_rank_i64<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<i64>,
    values: PyReadonlyArray1<f64>,
    include_regular_intervals_int: Option<i64>,
    include_regular_intervals_float: Option<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let times = times.as_slice()?;
    let values = values.as_slice()?;
    let interval = parse_regular_interval(
        include_regular_intervals_int,
        include_regular_intervals_float,
    )?;
    run_rank(py, TimeAxis::Int64(times), values, interval)
}

#[pyfunction]
#[pyo3(signature = (
    times,
    values,
    include_regular_intervals_int = None,
    include_regular_intervals_float = None,
))]
fn prune_rank_u64<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<u64>,
    values: PyReadonlyArray1<f64>,
    include_regular_intervals_int: Option<i64>,
    include_regular_intervals_float: Option<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let times = times.as_slice()?;
    let values = values.as_slice()?;
    let interval = parse_regular_interval(
        include_regular_intervals_int,
        include_regular_intervals_float,
    )?;
    run_rank(py, TimeAxis::UInt64(times), values, interval)
}

#[pyfunction]
#[pyo3(signature = (
    times,
    values,
    include_regular_intervals_int = None,
    include_regular_intervals_float = None,
))]
fn prune_rank_f64<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<f64>,
    values: PyReadonlyArray1<f64>,
    include_regular_intervals_int: Option<i64>,
    include_regular_intervals_float: Option<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let times = times.as_slice()?;
    let values = values.as_slice()?;
    let interval = parse_regular_interval(
        include_regular_intervals_int,
        include_regular_intervals_float,
    )?;
    run_rank(py, TimeAxis::Float64(times), values, interval)
}

#[pyfunction]
fn prune_refine<'py>(
    py: Python<'py>,
    tau: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    keep: PyReadonlyArray1<i64>,
    fixed: PyReadonlyArray1<bool>,
    passes: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let tau = tau.as_slice()?;
    let y = y.as_slice()?;
    let keep = keep.as_slice()?;
    let fixed = fixed.as_slice()?;
    if tau.len() != y.len() {
        return Err(PyValueError::new_err("tau and y must have the same length"));
    }
    if fixed.len() != tau.len() {
        return Err(PyValueError::new_err(
            "fixed and tau must have the same length",
        ));
    }
    let mut keep_usize = validate_keep(keep, tau.len())?;
    py.detach(|| {
        refine_kernel(tau, y, &mut keep_usize, fixed, passes);
    });
    Ok(usize_slice_to_py(py, &keep_usize))
}

#[pyfunction]
fn prune_errors(
    py: Python<'_>,
    tau: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    keep: PyReadonlyArray1<i64>,
    values: PyReadonlyArray1<f64>,
) -> PyResult<(f64, f64)> {
    let tau = tau.as_slice()?;
    let y = y.as_slice()?;
    let keep = keep.as_slice()?;
    let values = values.as_slice()?;
    if tau.len() != y.len() {
        return Err(PyValueError::new_err("tau and y must have the same length"));
    }
    let keep_usize = validate_keep(keep, tau.len())?;
    if values.len() != keep_usize.len() {
        return Err(PyValueError::new_err(
            "values and keep must have the same length",
        ));
    }
    Ok(py.detach(|| errors_kernel(tau, y, &keep_usize, values)))
}

#[pyfunction]
fn prune_max_error<'py>(
    py: Python<'py>,
    tau: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    keep: PyReadonlyArray1<i64>,
    tol: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let tau = tau.as_slice()?;
    let y = y.as_slice()?;
    let keep = keep.as_slice()?;
    if tau.len() != y.len() {
        return Err(PyValueError::new_err("tau and y must have the same length"));
    }
    let keep_usize = validate_keep(keep, tau.len())?;
    let out = py.detach(|| max_error_kernel(tau, y, &keep_usize, tol));
    Ok(usize_slice_to_py(py, &out))
}

#[pyfunction]
fn prune_refit<'py>(
    py: Python<'py>,
    tau: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
    keep: PyReadonlyArray1<i64>,
    fixed: PyReadonlyArray1<bool>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let tau = tau.as_slice()?;
    let y = y.as_slice()?;
    let keep = keep.as_slice()?;
    let fixed = fixed.as_slice()?;
    if tau.len() != y.len() {
        return Err(PyValueError::new_err("tau and y must have the same length"));
    }
    if fixed.len() != tau.len() {
        return Err(PyValueError::new_err(
            "fixed and tau must have the same length",
        ));
    }
    let keep_usize = validate_keep(keep, tau.len())?;
    let out = py.detach(|| refit_kernel(tau, y, &keep_usize, fixed));
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn prune_trim_aad_scale(
    py: Python<'_>,
    tau_live: PyReadonlyArray1<f64>,
    x_live: PyReadonlyArray1<f64>,
    lo: f64,
    hi: f64,
) -> PyResult<(f64, f64)> {
    let tau_live = tau_live.as_slice()?;
    let x_live = x_live.as_slice()?;
    if tau_live.len() != x_live.len() {
        return Err(PyValueError::new_err(
            "tau_live and x_live must have the same length",
        ));
    }
    Ok(py.detach(|| trim_aad_scale(tau_live, x_live, lo, hi)))
}

#[pyfunction]
fn prune_noise_i64(
    py: Python<'_>,
    times: PyReadonlyArray1<i64>,
    tau: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
) -> PyResult<f64> {
    let times = times.as_slice()?;
    let tau = tau.as_slice()?;
    let y = y.as_slice()?;
    Ok(py.detach(|| estimate_prune_noise_i64(times, tau, y)))
}

#[pyfunction]
fn prune_noise_u64(
    py: Python<'_>,
    times: PyReadonlyArray1<u64>,
    tau: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
) -> PyResult<f64> {
    let times = times.as_slice()?;
    let tau = tau.as_slice()?;
    let y = y.as_slice()?;
    Ok(py.detach(|| estimate_prune_noise_u64(times, tau, y)))
}

#[pyfunction]
fn prune_noise_f64(
    py: Python<'_>,
    times: PyReadonlyArray1<f64>,
    tau: PyReadonlyArray1<f64>,
    y: PyReadonlyArray1<f64>,
) -> PyResult<f64> {
    let times = times.as_slice()?;
    let tau = tau.as_slice()?;
    let y = y.as_slice()?;
    Ok(py.detach(|| estimate_prune_noise_f64(times, tau, y)))
}

type PruneDiagTuple = (
    f64,
    usize,
    usize,
    usize,
    usize,
    usize,
    f64,
    bool,
    f64,
    Option<f64>,
);

type PruneEncodeTaggedPy<'py> = (
    EncodedGroupPy<'py>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Vec<Option<PruneDiagTuple>>,
);

#[pyfunction]
#[pyo3(signature = (
    ticks,
    values,
    time_unit,
    fixed_block_len,
    preferred_size,
    preferred_durations,
    max_block_len,
    time_error,
    min_bits,
    max_bits,
    orders_mask,
    target_bits,
    grids,
    effort,
    tag = None,
    error_per_point = None,
    max_points = None,
    max_error = None,
    refit = false,
    noise_floor = DEFAULT_NOISE_FLOOR,
    include_regular_intervals = None,
    codec_tolerance_ratio = DEFAULT_CODEC_TOLERANCE_RATIO,
    max_error_codec_fraction = DEFAULT_MAX_ERROR_CODEC_FRACTION,
))]
#[allow(clippy::too_many_arguments)]
fn prune_encode_group<'py>(
    py: Python<'py>,
    ticks: PyReadonlyArray1<i64>,
    values: PyReadonlyArray1<f64>,
    time_unit: u8,
    fixed_block_len: Option<usize>,
    preferred_size: usize,
    preferred_durations: Option<PyReadonlyArray1<i64>>,
    max_block_len: usize,
    time_error: f64,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    target_bits: f64,
    grids: u8,
    effort: u8,
    tag: Option<String>,
    error_per_point: Option<f64>,
    max_points: Option<usize>,
    max_error: Option<f64>,
    refit: bool,
    noise_floor: f64,
    include_regular_intervals: Option<i64>,
    codec_tolerance_ratio: f64,
    max_error_codec_fraction: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let ticks = ticks.as_slice()?;
    let values = values.as_slice()?;
    let durs_owned: Option<Vec<i64>> = preferred_durations
        .as_ref()
        .map(|a| a.as_slice().map(|s| s.to_vec()))
        .transpose()?;

    let unit = TimeUnit::from_code(time_unit).map_err(|e| decode_err_to_py(py, e))?;
    let orders = DiffOrders::from_mask(orders_mask).map_err(|e| decode_err_to_py(py, e))?;
    let grids_enum = Grids::from_code(grids).map_err(|e| decode_err_to_py(py, e))?;
    let effort_val = Effort::new(effort).map_err(|e| decode_err_to_py(py, e))?;
    let params = Params::default()
        .with_quantize_bits(min_bits, max_bits)
        .with_diff_orders(orders)
        .with_noise_floor_sigma(0.0)
        .with_target_bits_per_sample((target_bits != 0.0).then_some(target_bits))
        .with_grids(grids_enum)
        .with_time_error(time_error);
    params.validate().map_err(|e| decode_err_to_py(py, e))?;
    if time_error != 0.0 {
        return Err(PyValueError::new_err("time_error must be 0 when pruning"));
    }
    let sizing =
        resolve_py_group_sizing(fixed_block_len, preferred_size, durs_owned, max_block_len)?;

    let mut encode_opts = EncodeOptions::default()
        .with_params(params)
        .with_effort(effort_val);
    if let Some(ref t) = tag {
        encode_opts = encode_opts.with_tag(t.as_str());
    }
    let prune_opts = PruneOptions {
        error_per_point,
        max_points,
        max_error,
        refit,
        noise_floor,
        include_regular_intervals,
    };
    let pipeline_opts = PipelineOptions {
        codec_tolerance_ratio,
        max_error_codec_fraction,
    };

    let result = py
        .detach(|| {
            encode_group_with_sizing(
                ticks,
                values,
                unit,
                &sizing,
                &prune_opts,
                &pipeline_opts,
                &encode_opts,
            )
        })
        .map_err(|err| pipeline_err_to_py(py, err))?;

    let diag = result.diagnostics;
    let (payload_b, b_min, b_max, b_mean, b_starts) = encoded_group_to_py(py, result.group);
    PyTuple::new(
        py,
        [
            payload_b.into_any(),
            b_min.into_any(),
            b_max.into_any(),
            b_mean.into_any(),
            b_starts.into_bound_py_any(py)?,
            diag.noise.into_bound_py_any(py)?,
            diag.kept_count.into_bound_py_any(py)?,
            diag.n_live.into_bound_py_any(py)?,
            diag.min_points.into_bound_py_any(py)?,
            diag.gaps.into_bound_py_any(py)?,
            diag.intervals.into_bound_py_any(py)?,
            diag.span.into_bound_py_any(py)?,
            diag.max_points_met.into_bound_py_any(py)?,
            diag.max_error.into_bound_py_any(py)?,
            diag.codec_max_error_exceeded.into_bound_py_any(py)?,
        ],
    )
}

#[pyfunction]
#[pyo3(signature = (
    tags,
    samples,
    ticks,
    sample_counts,
    explicit_block_sizes,
    explicit_block_counts,
    should_prune,
    time_unit,
    fixed_block_len,
    preferred_size,
    preferred_durations,
    max_block_len,
    time_error,
    min_bits,
    max_bits,
    orders_mask,
    noise_factor,
    target_bits,
    grids,
    effort,
    order,
    absolute_tolerances,
    noise_factors,
    error_per_points,
    max_points_list,
    max_errors,
    refits,
    prune_noise_floors,
    include_regular_intervals,
    codec_tolerance_ratios,
    max_error_codec_fractions,
))]
#[allow(clippy::too_many_arguments)]
fn prune_encode_tagged<'py>(
    py: Python<'py>,
    tags: Vec<String>,
    samples: PyReadonlyArray1<f64>,
    ticks: PyReadonlyArray1<i64>,
    sample_counts: PyReadonlyArray1<i64>,
    explicit_block_sizes: PyReadonlyArray1<i64>,
    explicit_block_counts: PyReadonlyArray1<i64>,
    should_prune: Vec<bool>,
    time_unit: u8,
    fixed_block_len: Option<usize>,
    preferred_size: usize,
    preferred_durations: Option<PyReadonlyArray1<i64>>,
    max_block_len: usize,
    time_error: f64,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    effort: u8,
    order: &str,
    absolute_tolerances: PyReadonlyArray1<f64>,
    noise_factors: PyReadonlyArray1<f64>,
    error_per_points: Vec<Option<f64>>,
    max_points_list: Vec<Option<usize>>,
    max_errors: Vec<Option<f64>>,
    refits: Vec<bool>,
    prune_noise_floors: PyReadonlyArray1<f64>,
    include_regular_intervals: Vec<Option<i64>>,
    codec_tolerance_ratios: PyReadonlyArray1<f64>,
    max_error_codec_fractions: PyReadonlyArray1<f64>,
) -> PyResult<PruneEncodeTaggedPy<'py>> {
    let n_series = tags.len();
    let samples = samples.as_slice()?;
    let ticks = ticks.as_slice()?;
    let sample_counts = sample_counts.as_slice()?;
    let explicit_block_sizes = explicit_block_sizes.as_slice()?;
    let explicit_block_counts = explicit_block_counts.as_slice()?;
    let absolute_tolerances = absolute_tolerances.as_slice()?;
    let noise_factors = noise_factors.as_slice()?;
    let prune_noise_floors = prune_noise_floors.as_slice()?;
    let codec_tolerance_ratios = codec_tolerance_ratios.as_slice()?;
    let max_error_codec_fractions = max_error_codec_fractions.as_slice()?;
    let durs_owned: Option<Vec<i64>> = preferred_durations
        .as_ref()
        .map(|a| a.as_slice().map(|s| s.to_vec()))
        .transpose()?;

    if sample_counts.len() != n_series
        || explicit_block_counts.len() != n_series
        || should_prune.len() != n_series
        || absolute_tolerances.len() != n_series
        || noise_factors.len() != n_series
        || error_per_points.len() != n_series
        || max_points_list.len() != n_series
        || max_errors.len() != n_series
        || refits.len() != n_series
        || prune_noise_floors.len() != n_series
        || include_regular_intervals.len() != n_series
        || codec_tolerance_ratios.len() != n_series
        || max_error_codec_fractions.len() != n_series
    {
        return Err(PyValueError::new_err(
            "per-series argument lengths must match tags",
        ));
    }

    let total_samples = sample_counts
        .iter()
        .try_fold(0usize, |acc, &c| {
            usize::try_from(c).ok().and_then(|v| acc.checked_add(v))
        })
        .ok_or_else(|| PyValueError::new_err("sample_counts overflow or negative"))?;
    if total_samples != samples.len() || ticks.len() != samples.len() {
        return Err(PyValueError::new_err(
            "sample_counts, samples, and ticks lengths don't match",
        ));
    }

    let total_explicit_blocks = explicit_block_counts
        .iter()
        .try_fold(0usize, |acc, &c| {
            if c < 0 {
                Some(acc)
            } else {
                usize::try_from(c).ok().and_then(|v| acc.checked_add(v))
            }
        })
        .ok_or_else(|| PyValueError::new_err("explicit_block_counts overflow"))?;
    if total_explicit_blocks != explicit_block_sizes.len() {
        return Err(PyValueError::new_err(
            "explicit_block_counts and explicit_block_sizes don't match",
        ));
    }

    let unit = TimeUnit::from_code(time_unit).map_err(|e| decode_err_to_py(py, e))?;
    let effort_val = Effort::new(effort).map_err(|e| decode_err_to_py(py, e))?;
    let order = group::SeriesOrder::parse(order).map_err(PyValueError::new_err)?;
    let params = Params::default()
        .with_quantize_bits(min_bits, max_bits)
        .with_diff_orders(DiffOrders::from_mask(orders_mask).map_err(|e| decode_err_to_py(py, e))?)
        .with_noise_floor_sigma(noise_factor)
        .with_target_bits_per_sample((target_bits != 0.0).then_some(target_bits))
        .with_grids(Grids::from_code(grids).map_err(|e| decode_err_to_py(py, e))?)
        .with_time_error(time_error);
    let sizing =
        resolve_py_group_sizing(fixed_block_len, preferred_size, durs_owned, max_block_len)?;

    // Convert explicit block sizes to `Vec<usize>` per series (validating non-negative/<=MAX_BLOCK_LEN).
    let mut explicit_vecs: Vec<Option<Vec<usize>>> = Vec::with_capacity(n_series);
    let mut b_off = 0usize;
    for (i, &c_raw) in explicit_block_counts.iter().enumerate() {
        if c_raw < 0 {
            explicit_vecs.push(None);
        } else {
            let c = c_raw as usize;
            let mut v = Vec::with_capacity(c);
            for &sz in &explicit_block_sizes[b_off..b_off + c] {
                if sz < 0 || (sz as usize) > MAX_BLOCK_LEN {
                    return Err(decode_err_to_py(
                        py,
                        FluxError::InvalidFormat(format!(
                            "series {:?}: block sizes must be from 0 to {MAX_BLOCK_LEN}, got {sz}",
                            tags[i]
                        )),
                    ));
                }
                v.push(sz as usize);
            }
            b_off += c;
            explicit_vecs.push(Some(v));
        }
    }

    let mut inputs: Vec<(&str, PruneSeriesInput<'_>)> = Vec::with_capacity(n_series);
    let mut s_off = 0usize;
    for i in 0..n_series {
        let n = sample_counts[i] as usize;
        let s_vals = &samples[s_off..s_off + n];
        let s_ticks = &ticks[s_off..s_off + n];
        s_off += n;

        if should_prune[i] {
            if explicit_vecs[i].is_some() {
                return Err(decode_err_to_py(
                    py,
                    FluxError::InvalidFormat(format!(
                        "series {:?}: block_sizes cannot be set when pruning",
                        tags[i]
                    )),
                ));
            }
            let item = PruneSeriesInput::new_pruned(s_vals, s_ticks)
                .with_prune(Some(PruneOptions {
                    error_per_point: error_per_points[i],
                    max_points: max_points_list[i],
                    max_error: max_errors[i],
                    refit: refits[i],
                    noise_floor: prune_noise_floors[i],
                    include_regular_intervals: include_regular_intervals[i],
                }))
                .with_pipeline(PipelineOptions {
                    codec_tolerance_ratio: codec_tolerance_ratios[i],
                    max_error_codec_fraction: max_error_codec_fractions[i],
                });
            inputs.push((tags[i].as_str(), item));
        } else {
            let mut item =
                PruneSeriesInput::new_raw(s_vals, s_ticks).with_tolerance(absolute_tolerances[i]);
            if let Some(ref exp) = explicit_vecs[i] {
                item = item.with_block_sizes(exp.as_slice());
            }
            let nf_val = noise_factors[i];
            if !nf_val.is_finite() {
                return Err(decode_err_to_py(
                    py,
                    FluxError::InvalidFormat(format!(
                        "series {:?}: noise_floor_sigma must be finite, got {nf_val}",
                        tags[i]
                    )),
                ));
            }
            if nf_val >= 0.0 {
                item = item.with_noise_floor_sigma(nf_val);
            }
            inputs.push((tags[i].as_str(), item));
        }
    }

    let result = py
        .detach(|| encode_tagged_with_sizing(&inputs, unit, &sizing, &params, effort_val, order))
        .map_err(|err| pipeline_err_to_py(py, err))?;

    let diags: Vec<Option<PruneDiagTuple>> = result
        .diagnostics
        .into_iter()
        .map(|opt| {
            opt.map(|d| {
                (
                    d.noise,
                    d.kept_count,
                    d.n_live,
                    d.min_points,
                    d.gaps,
                    d.intervals,
                    d.span,
                    d.max_points_met,
                    d.max_error,
                    d.codec_max_error_exceeded,
                )
            })
        })
        .collect();
    let stored_order: Vec<i64> = result.series_order.iter().map(|&i| i as i64).collect();
    let stored_counts: Vec<i64> = result
        .group
        .series_block_counts
        .as_ref()
        .map(|v| v.iter().map(|&c| c as i64).collect())
        .unwrap_or_default();
    Ok((
        encoded_group_to_py(py, result.group),
        PyArray1::from_vec(py, stored_order),
        PyArray1::from_vec(py, stored_counts),
        diags,
    ))
}

/// Registers all `signewton_prune` bindings onto `m`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(prune_i64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_u64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_f64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_rank_i64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_rank_u64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_rank_f64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_refine, m)?)?;
    m.add_function(wrap_pyfunction!(prune_errors, m)?)?;
    m.add_function(wrap_pyfunction!(prune_max_error, m)?)?;
    m.add_function(wrap_pyfunction!(prune_refit, m)?)?;
    m.add_function(wrap_pyfunction!(prune_trim_aad_scale, m)?)?;
    m.add_function(wrap_pyfunction!(prune_noise_i64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_noise_u64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_noise_f64, m)?)?;
    m.add_function(wrap_pyfunction!(prune_encode_group, m)?)?;
    m.add_function(wrap_pyfunction!(prune_encode_tagged, m)?)?;
    Ok(())
}
