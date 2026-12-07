# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Empirical experiments evaluating epoch-aligned adaptive grid resampling."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

import signewton.codec
import signewton.prune
from signewton.codec import SeriesInput

# Add experimental root for tslab and public_datasets imports
EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from public_datasets.analyze import (  # noqa: E402
    load_skab,
    load_smartphone_imu,
    load_uci_air_quality,
    load_uci_hydraulic,
)
from tslab.common.historian import DAY_S, DAY_START_NS, SECOND_NS, TAGS  # noqa: E402
from tslab.prune.signals import (  # noqa: E402
    EXTRA,
    NOISY,
    OFFSET,
    pyrometer,
    scans,
)

from grid_resample.algorithms import (  # noqa: E402
    GridResult,
    biased_prune,
    full_tree,
    full_tree_local,
    sparse_tree,
    uniform_grid,
)
from grid_resample.ladders import (  # noqa: E402
    HOUR,
    LADDER_1_2,
    LADDER_1_2_5,
    LADDER_1_5,
    LADDER_10,
    LADDER_10_STRICT,
    LADDER_POW2,
    MIN,
    SEC,
)
from grid_resample.operators import (  # noqa: E402
    eval_piecewise_linear,
    resample_interp,
)

ALL_19_SIGNALS = TAGS + EXTRA + OFFSET + NOISY


def load_19_signals(day: int = 0) -> list[tuple[str, np.ndarray, np.ndarray]]:
    t_ns = DAY_START_NS + np.arange(DAY_S, dtype=np.int64) * SECOND_NS
    out = []
    for name in ALL_19_SIGNALS:
        x = scans(name, day).astype(np.float64)
        out.append((name, t_ns, x))
    return out


def make_async_19_signals(day: int = 0) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Create asynchronous multi-rate jittered versions of the 19 signals (0.2 Hz, 0.5 Hz, 1 Hz)."""
    rng = np.random.default_rng(20260)
    out = []
    t_orig = DAY_START_NS + np.arange(DAY_S, dtype=np.int64) * SECOND_NS
    for idx, name in enumerate(ALL_19_SIGNALS):
        x_1hz = scans(name, day).astype(np.float64)
        stride = (1, 2, 5)[idx % 3]
        sub_idx = np.arange(0, DAY_S, stride, dtype=np.int64)
        phase_ns = int((idx * 47_000_000) % 900_000_000)
        jitter_ns = rng.integers(-150_000_000, 150_000_001, size=len(sub_idx), dtype=np.int64)
        t_ns = DAY_START_NS + sub_idx * SECOND_NS + phase_ns + jitter_ns
        t_ns = np.maximum.accumulate(t_ns)
        for k in range(1, len(t_ns)):
            if t_ns[k] <= t_ns[k - 1]:
                t_ns[k] = t_ns[k - 1] + 1_000_000
        t_clipped = np.clip(t_ns, t_orig[0], t_orig[-1])
        x_sub = resample_interp(t_orig, x_1hz, t_clipped)
        out.append((name, t_clipped, x_sub))
    return out


def match_full_tree_l2_rmse(
    t_ns: np.ndarray,
    x: np.ndarray,
    target_rmse: float,
    *,
    ladder: tuple[int, ...] = LADDER_1_5,
    ladder_name: str = "1_5",
    min_step_ns: int | None = None,
) -> GridResult:
    """Find smallest k along full_tree's path whose l2_refit achieves <= target_rmse."""
    lo_r = target_rmse
    hi_r = target_rmse * 3.0
    best_res = full_tree(
        t_ns,
        x,
        ladder=ladder,
        ladder_name=ladder_name,
        operator="l2_refit",
        target_rmse=lo_r,
        min_step_ns=min_step_ns,
    )
    for _ in range(8):
        mid_r = 0.5 * (lo_r + hi_r)
        cand = full_tree(
            t_ns,
            x,
            ladder=ladder,
            ladder_name=ladder_name,
            operator="l2_refit",
            target_rmse=mid_r,
            min_step_ns=min_step_ns,
        )
        if cand.rmse <= target_rmse:
            if len(cand) <= len(best_res):
                best_res = cand
            lo_r = mid_r
        else:
            hi_r = mid_r
    return best_res


def match_rank_l2_rmse(
    fn: Any,
    t_ns: np.ndarray,
    x: np.ndarray,
    target_rmse: float,
    **kwargs: Any,
) -> GridResult:
    """Bisect target_rmse for sparse_tree / biased_prune with l2_refit."""
    lo_r = target_rmse
    hi_r = target_rmse * 2.5
    best: GridResult = fn(t_ns, x, operator="l2_refit", target_rmse=lo_r, **kwargs)
    for _ in range(7):
        mid_r = 0.5 * (lo_r + hi_r)
        cand: GridResult = fn(t_ns, x, operator="l2_refit", target_rmse=mid_r, **kwargs)
        if cand.rmse <= target_rmse:
            if len(cand) <= len(best):
                best = cand
            lo_r = mid_r
        else:
            hi_r = mid_r
    return best


def load_uci_hydraulic_corpus() -> list[tuple[str, np.ndarray, np.ndarray]]:
    ser = load_uci_hydraulic()
    dur_s = 12_000
    rate_hz = {
        "PS1_100Hz": 100,
        "EPS1_100Hz": 100,
        "FS1_10Hz": 10,
        "TS1_1Hz": 1,
        "VS1_1Hz": 1,
    }
    out = []
    for s in ser:
        hz = rate_hz[s.name]
        n = dur_s * hz
        vals = s.values[:n]
        step_ns = SEC // hz
        t_ns = DAY_START_NS + np.arange(len(vals), dtype=np.int64) * step_ns
        out.append((s.name, t_ns, vals))
    return out


def load_imu_corpus() -> list[tuple[str, np.ndarray, np.ndarray]]:
    ser = load_smartphone_imu()
    out = []
    for s in ser:
        assert s.times is not None
        t_ns = DAY_START_NS + s.times.astype("datetime64[ns]").view(np.int64)
        for i in range(1, len(t_ns)):
            if t_ns[i] <= t_ns[i - 1]:
                t_ns[i] = t_ns[i - 1] + 1_000_000
        out.append((s.name, t_ns, s.values))
    return out


def load_skab_corpus() -> list[tuple[str, np.ndarray, np.ndarray]]:
    ser = load_skab()
    out = []
    for s in ser:
        assert s.times is not None
        t_ns = s.times.astype("datetime64[ns]").view(np.int64)
        out.append((s.name, t_ns, s.values))
    return out


def multi_series_metrics(
    tag_names: list[str],
    series_times: list[np.ndarray],
    series_vals: list[np.ndarray],
    raw_total_samples: int,
) -> dict[str, float]:
    M = len(series_times)
    ks = [len(t) for t in series_times]
    sum_k = sum(ks)
    sets = [set(t.tolist()) for t in series_times]
    union_set: set[int] = set()
    counts: dict[int, int] = {}
    for s in sets:
        union_set |= s
        for tick in s:
            counts[tick] = counts.get(tick, 0) + 1
    union_k = len(union_set)
    density = sum_k / max(M * union_k, 1)
    shared_2plus = sum(1 for c in counts.values() if c >= 2) / max(union_k, 1)

    jaccards = []
    for i in range(M):
        for j in range(i + 1, M):
            inter = len(sets[i] & sets[j])
            uni = len(sets[i] | sets[j])
            jaccards.append(inter / max(uni, 1))
    mean_jacc = float(np.mean(jaccards)) if jaccards else 1.0

    inp = {
        tag: SeriesInput(vals, times.astype("datetime64[ns]"))
        for tag, times, vals in zip(tag_names, series_times, series_vals)
    }
    enc = signewton.codec.encode_tagged(inp)
    dec = signewton.codec.decode_group(enc.payload).series()
    for tag, times, vals in zip(tag_names, series_times, series_vals):
        dt = dec[tag].times
        assert dt is not None and np.array_equal(dt.view(np.int64), times)
        assert len(dec[tag].values) == len(vals)

    n_bytes = len(enc.payload)
    return {
        "sum_k": float(sum_k),
        "union_k": float(union_k),
        "density": density,
        "shared_2plus": shared_2plus,
        "mean_jaccard": mean_jacc,
        "bytes": float(n_bytes),
        "bits_per_raw": 8.0 * n_bytes / max(raw_total_samples, 1),
    }


# ---------------------------------------------------------------------------
# Structured collectors (shared between markdown dump and HTML report)
# ---------------------------------------------------------------------------


def collect_exp1() -> dict[str, Any]:
    print("Running Experiment 1: Single-Series Rate-Distortion & Sibling Tax...")
    sigs = load_19_signals(day=0)
    methods = [
        "prune",
        "prune_refit",
        "full_tree(interp)",
        "full_tree(l2)",
        "sparse_tree(interp)",
        "sparse_tree(l2)",
        "sparse_anch15m(interp)",
        "biased_b1(interp)",
        "biased_b2(interp)",
        "biased_b4(interp)",
        "biased_b2(l2)",
        "uniform(interp)",
    ]
    ratios: dict[str, list[float]] = {m: [] for m in methods}
    epp_methods = (
        "prune",
        "full_tree(interp)",
        "full_tree(l2)",
        "sparse_tree(interp)",
        "biased_b2(interp)",
        "uniform(interp)",
    )
    epp_ratios: dict[str, list[float]] = {m: [] for m in epp_methods}
    epp_rmse_ratios: dict[str, list[float]] = {m: [] for m in epp_methods}
    rows_eq_rmse = []
    signal_names = []

    for name, t_ns, x in sigs:
        signal_names.append(name)
        p = signewton.prune.prune(t_ns, x)
        p_ref = signewton.prune.prune(t_ns, x, refit=True)
        k_p = len(p)
        rmse_p = p.rmse

        ft_i = full_tree(t_ns, x, ladder=LADDER_1_5, operator="interp", target_rmse=rmse_p)
        ft_l = match_full_tree_l2_rmse(t_ns, x, rmse_p, ladder=LADDER_1_5)
        st_i = sparse_tree(t_ns, x, ladder=LADDER_1_5, operator="interp", target_rmse=rmse_p)
        st_l = match_rank_l2_rmse(sparse_tree, t_ns, x, rmse_p, ladder=LADDER_1_5)
        sa_i = sparse_tree(
            t_ns, x, ladder=LADDER_1_5, operator="interp", target_rmse=rmse_p, anchor_step_ns=15 * MIN
        )
        bp1_i = biased_prune(t_ns, x, ladder=LADDER_1_5, operator="interp", level_bias=1.0, target_rmse=rmse_p)
        bp2_i = biased_prune(t_ns, x, ladder=LADDER_1_5, operator="interp", level_bias=2.0, target_rmse=rmse_p)
        bp4_i = biased_prune(t_ns, x, ladder=LADDER_1_5, operator="interp", level_bias=4.0, target_rmse=rmse_p)
        bp2_l = match_rank_l2_rmse(biased_prune, t_ns, x, rmse_p, ladder=LADDER_1_5, level_bias=2.0)
        un_i = uniform_grid(t_ns, x, ladder=LADDER_1_5, operator="interp", target_rmse=rmse_p)

        res_map = {
            "prune": k_p,
            "prune_refit": len(p_ref),
            "full_tree(interp)": len(ft_i),
            "full_tree(l2)": len(ft_l),
            "sparse_tree(interp)": len(st_i),
            "sparse_tree(l2)": len(st_l),
            "sparse_anch15m(interp)": len(sa_i),
            "biased_b1(interp)": len(bp1_i),
            "biased_b2(interp)": len(bp2_i),
            "biased_b4(interp)": len(bp4_i),
            "biased_b2(l2)": len(bp2_l),
            "uniform(interp)": len(un_i),
        }
        for m, k_val in res_map.items():
            ratios[m].append(k_val / max(k_p, 1))
        rows_eq_rmse.append((name, k_p, rmse_p, res_map))

        ft_e = full_tree(t_ns, x, ladder=LADDER_1_5, operator="interp")
        ft_le = full_tree(t_ns, x, ladder=LADDER_1_5, operator="l2_refit")
        st_e = sparse_tree(t_ns, x, ladder=LADDER_1_5, operator="interp")
        bp2_e = biased_prune(t_ns, x, ladder=LADDER_1_5, operator="interp", level_bias=2.0)
        un_e = uniform_grid(t_ns, x, ladder=LADDER_1_5, operator="interp")
        for m, obj in (
            ("prune", p),
            ("full_tree(interp)", ft_e),
            ("full_tree(l2)", ft_le),
            ("sparse_tree(interp)", st_e),
            ("biased_b2(interp)", bp2_e),
            ("uniform(interp)", un_e),
        ):
            epp_ratios[m].append(len(obj) / max(k_p, 1))
            epp_rmse_ratios[m].append(obj.rmse / max(rmse_p, 1e-12))

    return {
        "methods": methods,
        "epp_methods": epp_methods,
        "signal_names": signal_names,
        "rows_eq_rmse": rows_eq_rmse,
        "ratios": ratios,
        "epp_ratios": epp_ratios,
        "epp_rmse_ratios": epp_rmse_ratios,
        "non_valve": np.array([n != "valve" for n in signal_names]),
    }


def _collect_corpus(
    corpus_name: str,
    corpus: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    ladder: tuple[int, ...] = LADDER_1_5,
    ladder_name: str = "1_5",
) -> dict[str, Any]:
    tags = [c[0] for c in corpus]
    raw_t = [c[1] for c in corpus]
    raw_x = [c[2] for c in corpus]
    raw_total = sum(len(x) for x in raw_x)

    pruned = [signewton.prune.prune(t, x) for t, x in zip(raw_t, raw_x)]
    target_rmses = [p.rmse for p in pruned]

    variants: list[tuple[str, list[np.ndarray], list[np.ndarray]]] = [
        ("raw", raw_t, raw_x),
        ("prune", [p.times for p in pruned], [p.values for p in pruned]),
    ]

    for mname, builder in (
        ("full_tree(i)", lambda t, x, r: full_tree(t, x, ladder=ladder, ladder_name=ladder_name, operator="interp", target_rmse=r)),
        ("full_tree(l2)", lambda t, x, r: match_full_tree_l2_rmse(t, x, r, ladder=ladder, ladder_name=ladder_name)),
        ("sparse_tree(i)", lambda t, x, r: sparse_tree(t, x, ladder=ladder, ladder_name=ladder_name, operator="interp", target_rmse=r)),
        ("sparse_tree(l2)", lambda t, x, r: match_rank_l2_rmse(sparse_tree, t, x, r, ladder=ladder, ladder_name=ladder_name)),
        ("sparse_anch15m(i)", lambda t, x, r: sparse_tree(t, x, ladder=ladder, ladder_name=ladder_name, operator="interp", target_rmse=r, anchor_step_ns=15 * MIN)),
        ("biased_b1(i)", lambda t, x, r: biased_prune(t, x, ladder=ladder, ladder_name=ladder_name, operator="interp", level_bias=1.0, target_rmse=r)),
        ("biased_b2(i)", lambda t, x, r: biased_prune(t, x, ladder=ladder, ladder_name=ladder_name, operator="interp", level_bias=2.0, target_rmse=r)),
        ("biased_b2(l2)", lambda t, x, r: match_rank_l2_rmse(biased_prune, t, x, r, ladder=ladder, ladder_name=ladder_name, level_bias=2.0)),
        ("biased_b4(i)", lambda t, x, r: biased_prune(t, x, ladder=ladder, ladder_name=ladder_name, operator="interp", level_bias=4.0, target_rmse=r)),
        ("uniform(i)", lambda t, x, r: uniform_grid(t, x, ladder=ladder, ladder_name=ladder_name, operator="interp", target_rmse=r)),
    ):
        ts_list, vs_list = [], []
        for t, x, r in zip(raw_t, raw_x, target_rmses):
            res = builder(t, x, r)
            ts_list.append(res.times)
            vs_list.append(res.values)
        variants.append((mname, ts_list, vs_list))

    rows = [(vname, multi_series_metrics(tags, ts_list, vs_list, raw_total)) for vname, ts_list, vs_list in variants]
    return {
        "name": corpus_name,
        "M": len(corpus),
        "raw_total": raw_total,
        "rows": rows,
    }


def collect_exp2() -> list[dict[str, Any]]:
    print("Running Experiment 2: Multi-Series Overlap & encode_tagged Bytes...")
    out = [
        _collect_corpus("2a. 19 Industrial Tags (1 Day, Synchronous 1 Hz)", load_19_signals(day=0)),
        _collect_corpus("2b. 19 Industrial Tags (1 Day, Async Multi-Rate Jittered 0.2/0.5/1 Hz)", make_async_19_signals(day=0)),
    ]
    hyd = load_uci_hydraulic_corpus()
    if hyd:
        out.append(_collect_corpus("2c. UCI Hydraulic (5 Channels, 100/10/1 Hz, 200 Cycles)", hyd))
    imu = load_imu_corpus()
    if imu:
        out.append(_collect_corpus("2d. Smartphone IMU (6 Channels, Real Jittered ~50 Hz)", imu))
    skab = load_skab_corpus()
    if skab:
        out.append(_collect_corpus("2e. SKAB Industrial (7 Channels, 1 Hz)", skab))
    return out


def collect_exp3() -> list[dict[str, Any]]:
    print("Running Experiment 3: Ladder Design Comparison...")
    ladders_to_test = [
        ("1_5 (nested)", LADDER_1_5),
        ("1_2 (nested)", LADDER_1_2),
        ("10+macro (nested)", LADDER_10),
        ("10_strict (nested)", LADDER_10_STRICT),
        ("pow2 (nested)", LADDER_POW2),
        ("1_2_5 (NON-nested)", LADDER_1_2_5),
    ]
    corpora = [("Async 19 Tags (0.2/0.5/1 Hz)", make_async_19_signals(day=0))]
    hyd = load_uci_hydraulic_corpus()
    if hyd:
        corpora.append(("UCI Hydraulic (100/10/1 Hz)", hyd))
    imu = load_imu_corpus()
    if imu:
        corpora.append(("Smartphone IMU (~50 Hz)", imu))

    out = []
    for cname, corpus in corpora:
        tags = [c[0] for c in corpus]
        raw_t = [c[1] for c in corpus]
        raw_x = [c[2] for c in corpus]
        raw_total = sum(len(x) for x in raw_x)
        pruned = [signewton.prune.prune(t, x) for t, x in zip(raw_t, raw_x)]
        target_rmses = [p.rmse for p in pruned]
        rows = []
        for lname, lad in ladders_to_test:
            for mname, fn in (
                ("full_tree(i)", lambda t, x, r, l=lad, ln=lname: full_tree(t, x, ladder=l, ladder_name=ln, operator="interp", target_rmse=r)),
                ("biased_b2(i)", lambda t, x, r, l=lad, ln=lname: biased_prune(t, x, ladder=l, ladder_name=ln, operator="interp", level_bias=2.0, target_rmse=r)),
            ):
                ts_l, vs_l = [], []
                for t, x, r in zip(raw_t, raw_x, target_rmses):
                    res = fn(t, x, r)
                    ts_l.append(res.times)
                    vs_l.append(res.values)
                rows.append((lname, mname, multi_series_metrics(tags, ts_l, vs_l, raw_total)))
        out.append({"name": cname, "rows": rows})
    return out


def collect_exp4() -> dict[str, list[dict[str, Any]]]:
    print("Running Experiment 4: Resampling Operators & Outliers...")
    t_ns = DAY_START_NS + np.arange(DAY_S, dtype=np.int64) * SECOND_NS
    x_clean = scans("furnace", 0).astype(np.float64)

    rows_4a: list[dict[str, Any]] = []
    for label, drop_idx in (("on 4h tick (12:00:00)", 12 * 3600), ("off coarse tick (12:00:07)", 12 * 3600 + 7)):
        x_bug = x_clean.copy()
        x_bug[drop_idx : drop_idx + 3] = 0.0
        p = signewton.prune.prune(t_ns, x_bug)
        rmse_c, me_c = eval_piecewise_linear(t_ns, x_clean, p.times, p.values)
        rows_4a.append({"placement": label, "method": "prune (default)", "k": len(p), "rmse_clean": rmse_c, "max_clean": me_c, "rmse_glitchy": p.rmse})

        for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
            res = full_tree(t_ns, x_bug, ladder=LADDER_1_5, operator=op)
            rc, mc = eval_piecewise_linear(t_ns, x_clean, res.times, res.values)
            rows_4a.append({"placement": label, "method": f"full_tree({op})", "k": len(res), "rmse_clean": rc, "max_clean": mc, "rmse_glitchy": res.rmse})

        for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
            res_c = full_tree(t_ns, x_bug, ladder=LADDER_1_5, operator=op, error_per_point=0.0, max_points=500)
            rc_c, mc_c = eval_piecewise_linear(t_ns, x_clean, res_c.times, res_c.values)
            rows_4a.append({"placement": label, "method": f"full_tree({op}, cap=500)", "k": len(res_c), "rmse_clean": rc_c, "max_clean": mc_c, "rmse_glitchy": res_c.rmse})

        p_me = signewton.prune.prune(t_ns, x_bug, max_error=1.0)
        rc_me, mc_me = eval_piecewise_linear(t_ns, x_clean, p_me.times, p_me.values)
        rows_4a.append({"placement": label, "method": "prune(max_error=1)", "k": len(p_me), "rmse_clean": rc_me, "max_clean": mc_me, "rmse_glitchy": p_me.rmse})
        ft_me = full_tree(t_ns, x_bug, ladder=LADDER_1_5, operator="interp", max_error=1.0)
        rc_fme, mc_fme = eval_piecewise_linear(t_ns, x_clean, ft_me.times, ft_me.values)
        rows_4a.append({"placement": label, "method": "full_tree(interp, max_error=1)", "k": len(ft_me), "rmse_clean": rc_fme, "max_clean": mc_fme, "rmse_glitchy": ft_me.rmse})

    rows_4b: list[dict[str, Any]] = []
    air = load_uci_air_quality()
    if air:
        for s in air:
            if s.name not in ("CO(GT)", "T"):
                continue
            assert s.times is not None
            at_ns = s.times.astype("datetime64[ns]").view(np.int64)
            ax = s.values.copy()
            ax_clean = np.where(ax == -200.0, np.nan, ax)
            p = signewton.prune.prune(at_ns, ax)
            rc, mc = eval_piecewise_linear(at_ns, ax_clean, p.times, p.values)
            rows_4b.append({"channel": s.name, "method": "prune", "k": len(p), "glitches": int(np.sum(p.values < -50.0)), "rmse_clean": rc, "max_clean": mc})
            for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
                res = full_tree(at_ns, ax, ladder=LADDER_1_5, operator=op)
                rc, mc = eval_piecewise_linear(at_ns, ax_clean, res.times, res.values)
                rows_4b.append({"channel": s.name, "method": f"full_tree({op})", "k": len(res), "glitches": int(np.sum(res.values < -50.0)), "rmse_clean": rc, "max_clean": mc})
            for op in ("interp", "l2_refit", "huber_refit"):
                res_c = full_tree(at_ns, ax, ladder=LADDER_1_5, operator=op, error_per_point=0.0, max_points=400)
                rc, mc = eval_piecewise_linear(at_ns, ax_clean, res_c.times, res_c.values)
                rows_4b.append({"channel": s.name, "method": f"full_tree({op}, cap=400)", "k": len(res_c), "glitches": int(np.sum(res_c.values < -50.0)), "rmse_clean": rc, "max_clean": mc})

    x_pyr, truth_pyr, centers = pyrometer(0)
    c_idx = np.clip(np.rint(centers).astype(int), 0, DAY_S - 1)
    true_base = np.median(truth_pyr)
    true_prom = truth_pyr[c_idx] - true_base

    def _peak_capture(g_ns: np.ndarray, y_g: np.ndarray) -> float:
        t_c = DAY_START_NS + c_idx.astype(np.int64) * SECOND_NS
        y_c = resample_interp(g_ns, y_g, t_c)
        return float(np.mean((y_c - true_base) >= 0.90 * true_prom))

    rows_4c: list[dict[str, Any]] = []
    for mode_label, me_arg in (("default (RMSE only)", None), ("max_error=20.0", 20.0)):
        p = signewton.prune.prune(t_ns, x_pyr, max_error=me_arg)
        rt, _ = eval_piecewise_linear(t_ns, truth_pyr, p.times, p.values)
        rows_4c.append({"mode": mode_label, "method": "prune", "k": len(p), "rmse_truth": rt, "peak_cap": _peak_capture(p.times, p.values)})
        for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
            res = full_tree(t_ns, x_pyr, ladder=LADDER_1_5, operator=op, max_error=me_arg)
            rt, _ = eval_piecewise_linear(t_ns, truth_pyr, res.times, res.values)
            rows_4c.append({"mode": mode_label, "method": f"full_tree({op})", "k": len(res), "rmse_truth": rt, "peak_cap": _peak_capture(res.times, res.values)})

    rows_4d: list[dict[str, Any]] = []
    x_wn = scans("white-noise", 0).astype(np.float64)
    truth_wn = np.zeros_like(x_wn)
    s_arr = np.arange(DAY_S, dtype=np.float64)
    rng_ns = np.random.default_rng(777)
    truth_ns = 100.0 * np.sin(2.0 * np.pi * s_arr / 1800.0)
    x_ns = truth_ns + rng_ns.normal(0.0, 5.0, DAY_S)

    for sname, xs, ts_truth in (("white-noise (σ=1)", x_wn, truth_wn), ("noisy-sine (σ=5)", x_ns, truth_ns)):
        p = signewton.prune.prune(t_ns, xs)
        rt, _ = eval_piecewise_linear(t_ns, ts_truth, p.times, p.values)
        rows_4d.append({"signal": sname, "method": "prune", "k": len(p), "rmse_raw": p.rmse, "rmse_truth": rt})
        pr = signewton.prune.prune(t_ns, xs, refit=True)
        rt_r, _ = eval_piecewise_linear(t_ns, ts_truth, pr.times, pr.values)
        rows_4d.append({"signal": sname, "method": "prune(refit=True)", "k": len(pr), "rmse_raw": pr.rmse, "rmse_truth": rt_r})
        for op in ("interp", "hat_avg", "l2_refit", "huber_refit"):
            res = full_tree(t_ns, xs, ladder=LADDER_1_5, operator=op)
            rt_g, _ = eval_piecewise_linear(t_ns, ts_truth, res.times, res.values)
            rows_4d.append({"signal": sname, "method": f"full_tree({op})", "k": len(res), "rmse_raw": res.rmse, "rmse_truth": rt_g})

    return {"exp4a": rows_4a, "exp4b": rows_4b, "exp4c": rows_4c, "exp4d": rows_4d}


def collect_exp5() -> dict[str, Any]:
    print("Running Experiment 5: Partition Independence & Speed...")
    t_ns = DAY_START_NS + np.arange(DAY_S, dtype=np.int64) * SECOND_NS
    x_vib = scans("vibration", 0).astype(np.float64)
    x_temp = scans("temperature", 0).astype(np.float64)

    part_rows = []
    for sname, x in (("vibration", x_vib), ("temperature", x_temp)):
        pw = signewton.prune.prune(t_ns, x)
        p_pieces = []
        for h in range(24):
            lo, hi = h * 3600, min((h + 1) * 3600 + 1, DAY_S)
            p_pieces.append(signewton.prune.prune(t_ns[lo:hi], x[lo:hi]).times)
        p_stitched = np.unique(np.concatenate(p_pieces))
        sw, ss = set(pw.times.tolist()), set(p_stitched.tolist())
        jacc = len(sw & ss) / max(len(sw | ss), 1)
        part_rows.append({"signal": sname, "method": "prune (default)", "whole_k": len(pw), "stitched_k": len(p_stitched), "overlap": jacc})

        tol = pw.rmse * 1.15
        fw = full_tree_local(t_ns, x, tol, ladder=LADDER_1_5, min_step_ns=SEC, max_step_ns=HOUR)
        f_pieces = []
        for h in range(24):
            lo, hi = h * 3600, min((h + 1) * 3600 + 1, DAY_S)
            f_pieces.append(
                full_tree_local(t_ns[lo:hi], x[lo:hi], tol, ladder=LADDER_1_5, min_step_ns=SEC, max_step_ns=HOUR).times
            )
        f_stitched = np.unique(np.concatenate(f_pieces))
        fsw, fss = set(fw.times.tolist()), set(f_stitched.tolist())
        fjacc = len(fsw & fss) / max(len(fsw | fss), 1)
        part_rows.append({"signal": sname, "method": "full_tree_local", "whole_k": len(fw), "stitched_k": len(f_stitched), "overlap": fjacc})

    # Warmup
    _ = signewton.prune.prune(t_ns, x_vib)
    _ = full_tree(t_ns, x_vib, operator="interp")
    _ = full_tree(t_ns, x_vib, operator="l2_refit")
    _ = full_tree(t_ns, x_vib, operator="huber_refit")
    _ = sparse_tree(t_ns, x_vib, operator="interp")
    _ = biased_prune(t_ns, x_vib, operator="interp", level_bias=2.0)
    _ = uniform_grid(t_ns, x_vib, operator="interp")

    sigs_bench = [scans(name, 0).astype(np.float64) for name in ("temperature", "vibration", "batch", "pyrometer")]
    runners = [
        ("prune", lambda x: signewton.prune.prune(t_ns, x)),
        ("prune(refit=True)", lambda x: signewton.prune.prune(t_ns, x, refit=True)),
        ("full_tree(interp)", lambda x: full_tree(t_ns, x, operator="interp")),
        ("full_tree(l2_refit)", lambda x: full_tree(t_ns, x, operator="l2_refit")),
        ("full_tree(huber_refit)", lambda x: full_tree(t_ns, x, operator="huber_refit")),
        ("sparse_tree(interp)", lambda x: sparse_tree(t_ns, x, operator="interp")),
        ("biased_prune(b=2, interp)", lambda x: biased_prune(t_ns, x, operator="interp", level_bias=2.0)),
        ("uniform_grid(interp)", lambda x: uniform_grid(t_ns, x, operator="interp")),
    ]
    timings = []
    for rname, rfn in runners:
        dts = []
        for _ in range(3):
            for xs in sigs_bench:
                t0 = time.perf_counter()
                rfn(xs)
                dts.append((time.perf_counter() - t0) * 1000.0)
        timings.append((rname, float(np.median(dts))))
    base_ms = timings[0][1]
    timing_rows = [(rname, ms, ms / base_ms) for rname, ms in timings]
    return {"partition": part_rows, "timings": timing_rows}


# ---------------------------------------------------------------------------
# Markdown formatter (writes results.md)
# ---------------------------------------------------------------------------


def format_exp1(e1: dict[str, Any], lines: list[str]) -> None:
    lines.append("## Experiment 1: Single-Series Rate-Distortion & Sibling Tax (19 Industrial 1-Day 1 Hz Signals)")
    lines.append("")
    lines.append("### 1a. Matched-RMSE Point Counts (`<= prune` RMSE)")
    lines.append("")
    lines.append("| Signal | prune k | prune RMSE | full_tree(i) | full_tree(l2) | sparse(i) | sparse(l2) | sparse_15m(i) | biased_b1(i) | biased_b2(i) | biased_b4(i) | biased_b2(l2) | uniform(i) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    cols = (
        "full_tree(interp)",
        "full_tree(l2)",
        "sparse_tree(interp)",
        "sparse_tree(l2)",
        "sparse_anch15m(interp)",
        "biased_b1(interp)",
        "biased_b2(interp)",
        "biased_b4(interp)",
        "biased_b2(l2)",
        "uniform(interp)",
    )
    for name, k_p, rmse_p, rm in e1["rows_eq_rmse"]:
        lines.append(
            f"| {name} | {k_p} | {rmse_p:.4g} | "
            + " | ".join(f"{rm[m]} ({rm[m]/k_p:.2f}x)" for m in cols)
            + " |"
        )
    lines.append("")
    lines.append("### 1b. Summary Across 19 Signals (Ratio `k / k_prune` at Matched RMSE)")
    lines.append("")
    lines.append("| Method | Median `k/k_prune` | Mean `k/k_prune` | Min | Max |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in e1["methods"]:
        arr = np.array(e1["ratios"][m])
        lines.append(f"| {m} | {np.median(arr):.2f}x | {np.mean(arr):.2f}x | {np.min(arr):.2f}x | {np.max(arr):.2f}x |")
    lines.append("")
    lines.append("### 1c. Equal `error_per_point` (Default `0.5% / (n/10)`, `noise_floor=1.05`)")
    lines.append("")
    lines.append("| Method | Median `k/k_prune` | Mean `k/k_prune` | Median `rmse/rmse_prune` | Mean `rmse/rmse_prune` (excl. exact-0 `valve`) |")
    lines.append("|---|---:|---:|---:|---:|")
    non_valve = e1["non_valve"]
    for m in e1["epp_methods"]:
        ka = np.array(e1["epp_ratios"][m])
        ra = np.array(e1["epp_rmse_ratios"][m])
        lines.append(f"| {m} | {np.median(ka):.2f}x | {np.mean(ka):.2f}x | {np.median(ra):.2f}x | {np.mean(ra[non_valve]):.2f}x |")
    lines.append("")


def format_exp2(e2: list[dict[str, Any]], lines: list[str]) -> None:
    lines.append("## Experiment 2: Multi-Series Timestamp Overlap & `encode_tagged` Storage")
    lines.append("")
    for corp in e2:
        lines.append(f"### {corp['name']} (M={corp['M']}, raw samples={corp['raw_total']:,})")
        lines.append("")
        lines.append("| Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | Mean Jaccard | `encode_tagged` B | Bits / Raw Sample |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for vname, m in corp["rows"]:
            lines.append(
                f"| {vname} | {int(m['sum_k']):,} | {int(m['union_k']):,} | {m['density']:.3f} | "
                f"{100*m['shared_2plus']:.1f}% | {m['mean_jaccard']:.3f} | {int(m['bytes']):,} | {m['bits_per_raw']:.3f} |"
            )
        lines.append("")


def format_exp3(e3: list[dict[str, Any]], lines: list[str]) -> None:
    lines.append("## Experiment 3: Ladder Design Comparison")
    lines.append("")
    for corp in e3:
        lines.append(f"### 3. {corp['name']}")
        lines.append("")
        lines.append("| Ladder | Method | `sum_k` | `union_k` | Wide Density | `shared>=2` | `encode_tagged` B |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for lname, mname, m in corp["rows"]:
            lines.append(
                f"| {lname} | {mname} | {int(m['sum_k']):,} | {int(m['union_k']):,} | "
                f"{m['density']:.3f} | {100*m['shared_2plus']:.1f}% | {int(m['bytes']):,} |"
            )
        lines.append("")


def format_exp4(e4: dict[str, list[dict[str, Any]]], lines: list[str]) -> None:
    lines.append("## Experiment 4: Resampling Operators & Outliers (Feature vs. Bug)")
    lines.append("")
    lines.append("### 4a. Phase-Dependent Outlier Lottery (`furnace` + 3s dropout to `0 °F`)")
    lines.append("")
    lines.append("| Placement | Method | k | RMSE vs Clean | MaxErr vs Clean | RMSE vs Glitchy |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in e4["exp4a"]:
        lines.append(f"| {r['placement']} | {r['method']} | {r['k']} | {r['rmse_clean']:.3f} | {r['max_clean']:.1f} | {r['rmse_glitchy']:.3f} |")
    lines.append("")
    if e4["exp4b"]:
        lines.append("### 4b. Real Glitches: UCI AirQuality (`-200` Sensor Error Codes)")
        lines.append("")
        lines.append("| Channel | Method | k | Glitches Kept (`val < -50`) | RMSE vs Clean (`x != -200`) | MaxErr vs Clean |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in e4["exp4b"]:
            lines.append(f"| {r['channel']} | {r['method']} | {r['k']} | {r['glitches']} | {r['rmse_clean']:.3f} | {r['max_clean']:.2f} |")
        lines.append("")
    lines.append("### 4c. Real Narrow Spikes vs. Noise Truth (`pyrometer`, 1-Day)")
    lines.append("")
    lines.append("| Mode | Method | k | RMSE vs Noise-Free Truth | Peaks Captured (>=90% height) |")
    lines.append("|---|---|---:|---:|---:|")
    for r in e4["exp4c"]:
        lines.append(f"| {r['mode']} | {r['method']} | {r['k']} | {r['rmse_truth']:.3f} | {100*r['peak_cap']:.1f}% |")
    lines.append("")
    lines.append("### 4d. Noise Attenuation Against Underlying Truth (`white-noise`, `noisy-sine`)")
    lines.append("")
    lines.append("| Signal | Method | k | RMSE vs Raw Scans | RMSE vs Noise-Free Truth |")
    lines.append("|---|---|---|---|---|")
    for r in e4["exp4d"]:
        lines.append(f"| {r['signal']} | {r['method']} | {r['k']} | {r['rmse_raw']:.4f} | {r['rmse_truth']:.4f} |")
    lines.append("")


def format_exp5(e5: dict[str, Any], lines: list[str]) -> None:
    lines.append("## Experiment 5: Partition Independence & Runtime")
    lines.append("")
    lines.append("### 5a. 24h Whole vs. 24 x 1h Independent Blocks")
    lines.append("")
    lines.append("| Signal | Method | Whole k | Stitched k | Exact Timestamp Overlap (Whole vs Stitched) |")
    lines.append("|---|---|---:|---:|---:|")
    for r in e5["partition"]:
        lines.append(f"| {r['signal']} | {r['method']} | {r['whole_k']} | {r['stitched_k']} | {100*r['overlap']:.1f}% |")
    lines.append("")
    lines.append("### 5b. Runtime per 1-Day 1 Hz Signal (86,400 samples, mean across 4 signals x 3 reps)")
    lines.append("")
    lines.append("| Method | ms / 86,400-sample day | Relative to `prune` |")
    lines.append("|---|---:|---:|")
    for rname, ms, rel in e5["timings"]:
        lines.append(f"| {rname} | {ms:.2f} ms | {rel:.2f}x |")
    lines.append("")


def main() -> None:
    lines: list[str] = [
        "# Epoch-Aligned Adaptive Grid Resampling: Prototype Evaluation",
        "",
        "Experimental evaluation across 19 synthetic industrial 1-day 1 Hz signals, asynchronous multi-rate variants,",
        "and real public multi-channel datasets (UCI Hydraulic, Smartphone IMU, SKAB, UCI AirQuality).",
        "",
    ]
    t_start = time.perf_counter()
    format_exp1(collect_exp1(), lines)
    format_exp2(collect_exp2(), lines)
    format_exp3(collect_exp3(), lines)
    format_exp4(collect_exp4(), lines)
    format_exp5(collect_exp5(), lines)
    elapsed = time.perf_counter() - t_start
    lines.append(f"_Total experiment wall time: {elapsed:.1f} s_")

    out_path = Path(__file__).resolve().parent / "results.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {elapsed:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
