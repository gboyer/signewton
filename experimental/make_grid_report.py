# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Generate the Epoch-Aligned Adaptive Grid Resampling experiment report -> report/grid.html + grid-*.svg.

    cd experimental && uv run python make_grid_report.py
"""

from __future__ import annotations

import html
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import _fresh_numba_cache  # noqa: E402, F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from grid_resample.algorithms import biased_prune
from grid_resample.ladders import LADDER_1_5, MIN, SEC
from grid_resample.run_experiments import (
    collect_exp1,
    collect_exp2,
    collect_exp3,
    collect_exp4,
    collect_exp5,
    make_async_19_signals,
    match_full_tree_l2_rmse,
    match_rank_l2_rmse,
)
from tslab.report.canonical import (
    C_PRIMARY,
    C_RAW,
    C_SECONDARY,
    C_SYNTH,
    C_TERTIARY,
    PALETTE,
    tidy_ax,
)
from tslab.report.page import clean_outputs, collapsible_table, save_fig, shell

import signewton.prune as sp

HERE = Path(__file__).resolve().parent
OUT = HERE / "report"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_hero_align() -> str:
    """Visual concept diagram: async jittered signal trace + cross-tag timestamp alignment raster."""
    async_sigs = dict((name, (t, x)) for name, t, x in make_async_19_signals(day=0))
    chosen = ["temperature", "flow", "batch", "compressor"]

    # Pick a 15-minute window where compressor has visible cycling transitions
    t_comp, x_comp = async_sigs["compressor"]
    p_comp = sp.prune(t_comp, x_comp)
    t_start = int(t_comp[0])
    best_h = 2
    best_cnt = -1
    for h in range(24):
        w0 = t_start + h * 3600 * SEC
        w1 = w0 + 15 * MIN
        cnt = int(np.sum((p_comp.times >= w0) & (p_comp.times <= w1)))
        if cnt > best_cnt:
            best_cnt = cnt
            best_h = h
    win0 = t_start + best_h * 3600 * SEC
    win1 = win0 + 15 * MIN

    pruned_map: dict[str, np.ndarray] = {}
    biased_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tree_map: dict[str, np.ndarray] = {}
    for name in chosen:
        t_ns, x = async_sigs[name]
        p = sp.prune(t_ns, x)
        bp = match_rank_l2_rmse(biased_prune, t_ns, x, p.rmse, ladder=LADDER_1_5, level_bias=2.0)
        ft = match_full_tree_l2_rmse(t_ns, x, p.rmse, ladder=LADDER_1_5)
        pruned_map[name] = p.times[(p.times >= win0) & (p.times <= win1)]
        m_bp = (bp.times >= win0) & (bp.times <= win1)
        biased_map[name] = (bp.times[m_bp], bp.values[m_bp])
        tree_map[name] = ft.times[(ft.times >= win0) & (ft.times <= win1)]

    fig, (ax_sig, ax_ras) = plt.subplots(
        2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.45]}, layout="constrained"
    )

    # Top: compressor trace
    m_raw = (t_comp >= win0) & (t_comp <= win1)
    t_min_raw = (t_comp[m_raw] - win0) / 60e9
    ax_sig.plot(t_min_raw, x_comp[m_raw], color=C_RAW, lw=1.0, alpha=0.85, label="raw jittered scans (1 s)")
    bp_t, bp_v = biased_map["compressor"]
    t_min_bp = (bp_t - win0) / 60e9
    ax_sig.plot(t_min_bp, bp_v, color=C_PRIMARY, lw=1.6, marker="o", ms=3.5, label="biased_b2(l2) on epoch grid")
    tidy_ax(ax_sig)
    ax_sig.set_ylabel("compressor (A)")
    ax_sig.set_title("15-minute window on asynchronous jittered telemetry (0.2 / 0.5 / 1 Hz + ±150 ms jitter)")
    ax_sig.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Bottom: alignment raster for 3 methods x 4 channels
    groups = [
        ("prune\n(0% shared)", [pruned_map[c] for c in chosen], C_SECONDARY),
        ("biased_b2(l2)\n(aligned, ~1× k)", [biased_map[c][0] for c in chosen], C_PRIMARY),
        ("full_tree(l2)\n(dense LOD)", [tree_map[c] for c in chosen], C_TERTIARY),
    ]
    y_ticks = []
    y_labels = []
    y = 0.0
    for g_idx, (g_label, tick_arrays, col) in enumerate(groups):
        y_start = y
        for c_idx, arr in enumerate(tick_arrays):
            ts_m = (arr - win0) / 60e9
            if len(ts_m):
                ax_ras.vlines(ts_m, y - 0.34, y + 0.34, color=col, lw=1.05, alpha=0.9)
            y_ticks.append(y)
            y_labels.append(chosen[c_idx])
            y += 1.0
        y_mid = 0.5 * (y_start + y - 1.0)
        ax_ras.text(
            -0.25,
            y_mid,
            g_label,
            ha="right",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )
        if g_idx < len(groups) - 1:
            ax_ras.axhline(y - 0.1, color="#cbd0d6", lw=0.9, ls="-")
            y += 0.8

    for m_tick in (0, 5, 10, 15):
        ax_ras.axvline(m_tick, color="#8a929e", lw=0.8, ls="--", alpha=0.55)
    for m_tick in range(1, 15):
        if m_tick % 5 != 0:
            ax_ras.axvline(m_tick, color="#cfd4dc", lw=0.5, ls=":", alpha=0.6)

    tidy_ax(ax_ras)
    ax_ras.set_yticks(y_ticks)
    ax_ras.set_yticklabels(y_labels, fontsize=8.5)
    ax_ras.set_xlim(-2.4, 15.2)
    ax_ras.set_xticks(range(0, 16, 1))
    ax_ras.set_xlabel("minutes within 15-minute window (dashed = 5m epoch boundaries; dotted = 1m)")
    ax_ras.set_title("Timestamp alignment across 4 independent asynchronous channels (vertical ticks = kept timestamps)")
    ax_ras.invert_yaxis()
    return save_fig(fig, OUT, "grid-hero-align", "Timestamp alignment raster across prune, biased_b2(l2), and full_tree(l2)")


def plot_cardinality(e1: dict[str, Any]) -> str:
    """Plot k / k_prune at matched RMSE across the 19 industrial 1-day signals."""
    sigs = [r[0] for r in e1["rows_eq_rmse"]]
    xs = np.arange(len(sigs))
    series = [
        ("full_tree(interp)", "full_tree(interp)", C_SYNTH, "o", 1.2),
        ("full_tree(l2)", "full_tree(l2)", C_SECONDARY, "s", 1.2),
        ("sparse_tree(interp)", "sparse_tree(interp)", "#2a78d6", "^", 1.2),
        ("biased_b2(interp)", "biased_b2(interp)", "#8c6d1f", "v", 1.1),
        ("sparse_tree(l2)", "sparse_tree(l2)", C_TERTIARY, "D", 1.5),
        ("biased_b2(l2)", "biased_b2(l2)", C_PRIMARY, "P", 1.6),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 4.9), layout="constrained")
    ax.axhline(1.0, color="#222222", ls="--", lw=1.1, label="prune parity (1.0×)")
    for key, label, col, mk, lw in series:
        ys = np.array(e1["ratios"][key], dtype=np.float64)
        med = float(np.median(ys))
        ax.plot(xs, ys, marker=mk, ms=5.2, lw=lw, color=col, alpha=0.9, label=f"{label} (med {med:.2f}×)")

    ax.set_yscale("log")
    ax.set_ylim(0.35, 3500)
    ax.set_xticks(xs)
    ax.set_xticklabels(sigs, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("kept points relative to prune (k / k_prune, log)")
    ax.set_title("Matched-RMSE point counts across 19 industrial 1-day 1 Hz signals")
    tidy_ax(ax)
    ax.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True)
    return save_fig(fig, OUT, "grid-cardinality", "Matched-RMSE point count ratios across 19 signals")


def plot_multiseries(e2: list[dict[str, Any]]) -> str:
    """Two-panel chart: encode_tagged bits/raw-sample and % shared>=2 timestamps across 5 corpora."""
    short_names = [
        "19 Sync\n(1 Hz)",
        "19 Async\n(0.2/0.5/1 Hz)",
        "UCI Hydraulic\n(100/10/1 Hz)",
        "Phone IMU\n(~50 Hz)",
        "SKAB\n(1 Hz)",
    ]
    methods_left = [
        ("raw", C_RAW),
        ("prune", "#222222"),
        ("full_tree(i)", C_SYNTH),
        ("sparse_tree(l2)", C_TERTIARY),
        ("biased_b2(i)", C_SECONDARY),
        ("biased_b2(l2)", C_PRIMARY),
    ]
    methods_right = [
        ("prune", "#222222"),
        ("full_tree(i)", C_SYNTH),
        ("sparse_tree(l2)", C_TERTIARY),
        ("biased_b2(i)", C_SECONDARY),
        ("biased_b2(l2)", C_PRIMARY),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), layout="constrained")
    xs = np.arange(len(e2))

    # Left panel: bits / raw sample
    w1 = 0.13
    for i, (mname, col) in enumerate(methods_left):
        vals = []
        for corp in e2:
            row_map = dict(corp["rows"])
            vals.append(row_map[mname]["bits_per_raw"])
        off = (i - (len(methods_left) - 1) / 2.0) * w1
        ax1.bar(xs + off, vals, w1, color=col, edgecolor="k", lw=0.35, label=mname)
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(short_names[: len(e2)], fontsize=8.5)
    ax1.set_ylabel("encode_tagged bits / raw sample (log)")
    ax1.set_title("Tagged bundle storage cost (at matched prune RMSE)")
    tidy_ax(ax1)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    # Right panel: % of union timestamps shared by >= 2 series
    w2 = 0.15
    for i, (mname, col) in enumerate(methods_right):
        vals = []
        for corp in e2:
            row_map = dict(corp["rows"])
            vals.append(100.0 * row_map[mname]["shared_2plus"])
        off = (i - (len(methods_right) - 1) / 2.0) * w2
        ax2.bar(xs + off, vals, w2, color=col, edgecolor="k", lw=0.35, label=mname)
    ax2.set_ylim(0, 112)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(short_names[: len(e2)], fontsize=8.5)
    ax2.set_ylabel("union timestamps shared by ≥ 2 series (%)")
    ax2.set_title("Cross-series timestamp overlap")
    tidy_ax(ax2)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    return save_fig(fig, OUT, "grid-multiseries", "Multi-series encode_tagged bits and shared timestamp overlap")


def plot_ladders(e3: list[dict[str, Any]]) -> str:
    """Three-panel ladder comparison on encode_tagged KB across Async 19, Hydraulic, and IMU."""
    fig, axes = plt.subplots(1, len(e3), figsize=(11.8, 4.4), layout="constrained")
    if len(e3) == 1:
        axes = [axes]
    ladder_labels = ["1_5", "1_2", "10+macro", "10_strict", "pow2", "1_2_5*"]
    ladder_keys = [
        "1_5 (nested)",
        "1_2 (nested)",
        "10+macro (nested)",
        "10_strict (nested)",
        "pow2 (nested)",
        "1_2_5 (NON-nested)",
    ]
    xs = np.arange(len(ladder_keys))
    w = 0.36
    for ax, corp in zip(axes, e3):
        lookup = {(ln, mn): m for ln, mn, m in corp["rows"]}
        ft_kb = [lookup[(lk, "full_tree(i)")]["bytes"] / 1024.0 for lk in ladder_keys]
        bp_kb = [lookup[(lk, "biased_b2(i)")]["bytes"] / 1024.0 for lk in ladder_keys]
        ax.bar(xs - w / 2, ft_kb, w, color=C_SYNTH, edgecolor="k", lw=0.35, label="full_tree(i)")
        ax.bar(xs + w / 2, bp_kb, w, color=C_PRIMARY, edgecolor="k", lw=0.35, label="biased_b2(i)")
        ax.set_xticks(xs)
        ax.set_xticklabels(ladder_labels, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("encode_tagged size (KiB)")
        ax.set_title(corp["name"], fontsize=9.8)
        tidy_ax(ax)
    axes[0].legend(loc="upper left", fontsize=8, frameon=True)
    return save_fig(fig, OUT, "grid-ladders", "Ladder comparison across multi-rate and jittered corpora")


def plot_outliers(e4: dict[str, list[dict[str, Any]]]) -> str:
    """Three-panel operator & outlier chart: phase lottery, AirQuality glitches, pyrometer + white-noise truth."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 4.4), layout="constrained")

    # Panel A: furnace cap=500 phase lottery
    ops = ["interp", "hat_avg", "l2_refit", "huber_refit"]
    map4a = {(r["placement"], r["method"]): r["rmse_clean"] for r in e4["exp4a"]}
    xs = np.arange(len(ops))
    w = 0.35
    on_vals = [map4a[("on 4h tick (12:00:00)", f"full_tree({op}, cap=500)")] for op in ops]
    off_vals = [map4a[("off coarse tick (12:00:07)", f"full_tree({op}, cap=500)")] for op in ops]
    ax1.bar(xs - w / 2, on_vals, w, color=C_SYNTH, edgecolor="k", lw=0.35, label="on 4h tick (12:00:00)")
    ax1.bar(xs + w / 2, off_vals, w, color=C_TERTIARY, edgecolor="k", lw=0.35, label="off coarse tick (12:00:07)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(ops, rotation=22, ha="right", fontsize=8)
    ax1.set_ylabel("RMSE vs clean furnace (°F)")
    ax1.set_title("Phase lottery (furnace cap=500)")
    tidy_ax(ax1)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)

    # Panel B: AirQuality CO(GT) -200 glitches (cap=400 vs adaptive)
    if e4["exp4b"]:
        map4b = {(r["channel"], r["method"]): r["rmse_clean"] for r in e4["exp4b"]}
        ops_b = ["interp", "l2_refit", "huber_refit"]
        xb = np.arange(len(ops_b))
        cap_vals = [map4b[("CO(GT)", f"full_tree({op}, cap=400)")] for op in ops_b]
        full_vals = [map4b[("CO(GT)", f"full_tree({op})")] for op in ops_b]
        ax2.bar(xb - w / 2, cap_vals, w, color=C_SECONDARY, edgecolor="k", lw=0.35, label="coarse root (4h, cap=400)")
        ax2.bar(xb + w / 2, full_vals, w, color=C_PRIMARY, edgecolor="k", lw=0.35, label="adaptive (zooms to 1h)")
        ax2.set_xticks(xb)
        ax2.set_xticklabels(ops_b, rotation=22, ha="right", fontsize=8)
        ax2.set_ylabel("RMSE vs clean readings")
        ax2.set_title("UCI AirQuality CO(GT) (−200 glitches)")
        tidy_ax(ax2)
        ax2.legend(loc="upper right", fontsize=7.8, frameon=True)
    else:
        ax2.plot([0, 1], [0, 0], color=C_RAW)
        ax2.set_title("UCI AirQuality unavailable")

    # Panel C: pyrometer (max_error=20) & white-noise truth RMSE
    map4c = {(r["mode"], r["method"]): r["rmse_truth"] for r in e4["exp4c"]}
    map4d = {(r["signal"], r["method"]): r["rmse_truth"] for r in e4["exp4d"]}
    m_keys = ["prune", "full_tree(interp)", "full_tree(hat_avg)", "full_tree(l2_refit)", "full_tree(huber_refit)"]
    m_labels = ["prune", "interp", "hat_avg", "l2_refit", "huber"]
    xc = np.arange(len(m_keys))
    pyr_v = [map4c[("max_error=20.0", k)] for k in m_keys]
    wn_v = [map4d[("white-noise (σ=1)", k)] for k in m_keys]
    ax3.bar(xc - w / 2, pyr_v, w, color=PALETTE[3], edgecolor="k", lw=0.35, label="pyrometer (max_err=20)")
    ax3.bar(xc + w / 2, wn_v, w, color=C_TERTIARY, edgecolor="k", lw=0.35, label="white-noise (σ=1)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(m_labels, rotation=22, ha="right", fontsize=8)
    ax3.set_ylabel("RMSE vs noise-free truth")
    ax3.set_title("Signal recovery vs underlying truth")
    tidy_ax(ax3)
    ax3.legend(loc="upper right", fontsize=7.8, frameon=True)

    return save_fig(fig, OUT, "grid-outliers", "Resampling operators and outlier behavior")


# ---------------------------------------------------------------------------
# HTML table helpers
# ---------------------------------------------------------------------------


def _table(headers: list[str], rows: list[list[str]], *, left_cols: set[int] | None = None) -> str:
    left = left_cols if left_cols is not None else {0}
    ths = "".join(
        f"<th{' class=l' if i in left else ''}>{html.escape(h)}</th>"
        for i, h in enumerate(headers)
    )
    trs = []
    for row in rows:
        tds = "".join(
            f"<td{' class=l' if i in left else ''}>{cell}</td>"
            for i, cell in enumerate(row)
        )
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><tr>{ths}</tr>{''.join(trs)}</table>"


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_report() -> None:
    clean_outputs(OUT, ("grid.html", "grid-*.svg"))
    t0 = time.perf_counter()

    e1 = collect_exp1()
    e2 = collect_exp2()
    e3 = collect_exp3()
    e4 = collect_exp4()
    e5 = collect_exp5()

    fig_hero = plot_hero_align()
    fig_card = plot_cardinality(e1)
    fig_multi = plot_multiseries(e2)
    fig_lad = plot_ladders(e3)
    fig_out = plot_outliers(e4)

    toc = [
        ("motivation", "1. Motivation & Design Axes", []),
        ("cardinality", "2. Single-Series Rate-Distortion & the 1.29σ Tax", []),
        ("multiseries", "3. Multi-Series Overlap & encode_tagged Storage", []),
        ("ladders", "4. Ladder Design & Strict Divisibility", []),
        ("operators", "5. Resampling Operators & Outliers: Feature vs. Bug", []),
        ("partition-speed", "6. Partition Independence & Runtime", []),
        ("takeaways", "7. Takeaways & Design Recommendation", []),
    ]

    intro = """<p><code>signewton.prune</code> keeps the minimal irregular timestamps that preserve a series's shape,
while <code>signewton.codec</code> compresses values and timestamps into self-describing block groups. This experiment
evaluates a potential third complement: <strong>epoch-aligned adaptive grid resampling</strong> onto a semi-geometric
multi-resolution ladder (e.g., <code>10^p·&#123;1,5&#125;</code> sub-second + <code>1s, 5s, 15s, 1m, 5m, 15m, 1h, 4h</code>),
so independently processed series share timestamps.</p>
<div class='kpi-grid'>
  <div class='kpi'>
    <div class='kpi-val'>−50% bytes</div>
    <div class='kpi-label'>Async multi-rate telemetry</div>
    <div class='kpi-sub'>508 KB vs. 1,007 KB for <code>prune</code> on jittered 0.2/0.5/1 Hz tags (<code>biased_b2(l2)</code>)</div>
  </div>
  <div class='kpi'>
    <div class='kpi-val'>0.97× median k</div>
    <div class='kpi-label'>Point count vs. <code>prune</code></div>
    <div class='kpi-sub'><code>biased_b2(l2)</code> &amp; <code>sparse_tree(l2)</code> (0.99×) eliminate the 9–166× point-sampling noise tax</div>
  </div>
  <div class='kpi'>
    <div class='kpi-val'>100.0%</div>
    <div class='kpi-label'>Partition-independent overlap</div>
    <div class='kpi-sub'>24h whole vs. 24×1h stitched with <code>full_tree_local</code> (vs. 20–64% for <code>prune</code>)</div>
  </div>
  <div class='kpi'>
    <div class='kpi-val'>0.017σ</div>
    <div class='kpi-label'>White-noise truth RMSE</div>
    <div class='kpi-sub'><code>l2_refit</code> denoises cleanly below σ; <code>interp</code> suffers a 1.29σ point-sampling floor</div>
  </div>
</div>
<p class='muted'><b>Prototype code:</b> <code>experimental/grid_resample/</code> &middot;
<b>Regenerate:</b> <code>cd experimental &amp;&amp; uv run python make_grid_report.py</code></p>"""

    sections: list[str] = []

    # 1. Motivation & Design Axes
    sections.append(f"""<h2 id='motivation'>1. Motivation &amp; Design Axes</h2>
<p>When multiple sensors run on unsynchronized clocks, jitter, or mixed cadences (e.g. 100 Hz pressure, 10 Hz flow,
1 Hz temperature), <code>signewton.prune</code> picks different irregular timestamps per channel (0% overlap on jittered
streams). Snapping each series onto a shared, epoch-aligned multi-resolution ladder offers three potential benefits:
cross-series alignment for wide-table joins and <code>encode_tagged</code> compression, hierarchical level-of-detail (LOD)
trees, and partition-independent tiling across chunk boundaries.</p>
<p>We prototype and compare four design axes against <code>signewton.prune</code> across 19 synthetic 1-day 1 Hz industrial
signals, an asynchronous multi-rate jittered variant (0.2/0.5/1 Hz with ±150 ms jitter), and four public multi-channel datasets
(<code>UCI Hydraulic</code>, <code>Smartphone IMU</code>, <code>SKAB Industrial</code>, and <code>UCI AirQuality</code>):</p>
<ul>
  <li><b>Subdivision structure:</b> <code>full_tree</code> (best-first split keeping all child siblings), <code>sparse_tree</code>
  (build tree then collapse flat siblings bottom-up, optionally anchoring coarse ticks), <code>biased_prune</code>
  (bottom-up greedy pruning on the finest grid with <code>level_bias<sup>L</sup></code> preference for coarse ticks), and <code>uniform</code>.</li>
  <li><b>Ladder stops:</b> strictly divisible chains (<code>1_5</code>, <code>1_2</code>, <code>10</code>, <code>10_strict</code>, <code>pow2</code>) vs. non-nested <code>1_2_5</code>.</li>
  <li><b>Resampling operators:</b> linear <code>interp</code>, local triangular <code>hat_avg</code>, tridiagonal <code>l2_refit</code>, and Huber IRLS <code>huber_refit</code>.</li>
  <li><b>Outlier handling:</b> accidental phase-lottery under <code>interp</code> vs. explicit robust fitting.</li>
</ul>
<figure class='figure-card'>
  {fig_hero}
  <figcaption><b>Concept illustration on 4 asynchronous jittered channels.</b> <code>prune</code> achieves minimum points
  per channel with zero cross-channel timestamp alignment. <code>biased_b2(l2)</code> keeps nearly the same point count
  while snapping every vertex onto shared epoch multiples (<code>5m</code>, <code>1m</code>, <code>15s</code>, <code>5s</code>),
  and <code>full_tree(l2)</code> maximizes dense shared vertical columns.</figcaption>
</figure>""")

    # 2. Single-Series Rate-Distortion
    sum_rows = []
    for m in e1["methods"]:
        arr = np.array(e1["ratios"][m])
        sum_rows.append([
            f"<code>{html.escape(m)}</code>",
            f"{np.median(arr):.2f}×",
            f"{np.mean(arr):.2f}×",
            f"{np.min(arr):.2f}×",
            f"{np.max(arr):.2f}×",
        ])
    sum_tbl = _table(["Method", "Median k / k_prune", "Mean k / k_prune", "Min", "Max"], sum_rows)

    eq_cols = (
        "full_tree(interp)",
        "full_tree(l2)",
        "sparse_tree(interp)",
        "sparse_tree(l2)",
        "biased_b2(interp)",
        "biased_b2(l2)",
        "uniform(interp)",
    )
    detail_rows = []
    for name, k_p, rmse_p, rm in e1["rows_eq_rmse"]:
        detail_rows.append(
            [html.escape(name), f"{k_p:,}", f"{rmse_p:.4g}"]
            + [f"{rm[c]:,} ({rm[c]/k_p:.2f}×)" for c in eq_cols]
        )
    detail_tbl = _table(
        ["Signal", "prune k", "prune RMSE", "full_tree(i)", "full_tree(l2)", "sparse(i)", "sparse(l2)", "biased_b2(i)", "biased_b2(l2)", "uniform(i)"],
        detail_rows,
    )

    epp_rows = []
    non_valve = e1["non_valve"]
    for m in e1["epp_methods"]:
        ka = np.array(e1["epp_ratios"][m])
        ra = np.array(e1["epp_rmse_ratios"][m])
        epp_rows.append([
            f"<code>{html.escape(m)}</code>",
            f"{np.median(ka):.2f}×",
            f"{np.mean(ka):.2f}×",
            f"{np.median(ra):.2f}×",
            f"{np.mean(ra[non_valve]):.2f}×",
        ])
    epp_tbl = _table(
        ["Method", "Median k/k_prune", "Mean k/k_prune", "Median RMSE/RMSE_prune", "Mean RMSE/RMSE_prune (excl. valve)"],
        epp_rows,
    )

    sections.append(f"""<h2 id='cardinality'>2. Single-Series Rate-Distortion &amp; the 1.29σ Tax</h2>
<p>Two distinct penalties drive up point counts on grid resamplers when matched to <code>prune</code>'s RMSE:</p>
<ol>
  <li><b>The sibling tax:</b> Splitting a cell in <code>full_tree</code> forces all sub-points at that level even across flat sub-spans, adding a <b>9.00× median</b> point penalty (<code>8.12×</code> with <code>l2_refit</code>).</li>
  <li><b>The √(5/3)σ ≈ 1.29σ point-sampling noise penalty:</b> Interpolating between raw samples of white noise σ leaves expected chord RMSE <code>√(5/3)σ ≈ 1.29σ</code>—strictly above <code>prune</code>'s <code>1.05σ</code> noise floor! Under <code>interp</code>, <em>no</em> coarse grid (<code>4h</code> down to <code>5s</code>) can reach the noise floor, forcing <code>full_tree(interp)</code> to split half the day to <code>1s</code> (<code>16,103</code> points on <code>white-noise</code> vs. <code>8</code> for <code>prune</code>, a <b>2,013×</b> blowup).</li>
</ol>
<p>Combining <b>sibling collapse or level-biased pruning</b> with <b><code>l2_refit</code></b> eliminates both penalties, bringing median cardinality down to <b>0.97×</b> (<code>biased_b2(l2)</code>) and <b>0.99×</b> (<code>sparse_tree(l2)</code>) of <code>prune</code>.</p>
<figure class='figure-card'>
  {fig_card}
  <figcaption><b>Matched-RMSE point ratios across 19 signals.</b> With <code>interp</code>, noisy and quiet-dither signals
  (<code>tank-level</code>, <code>motor-current</code>, <code>white-noise</code>, <code>level-quiet</code>) spike 50–2,013× above
  <code>prune</code>. <code>l2_refit</code> collapses the noise-floor penalty back to parity.</figcaption>
</figure>
{sum_tbl}
{collapsible_table("Per-signal matched-RMSE point counts (all 19 signals)", detail_tbl)}
{collapsible_table("Equal error_per_point stopping summary (default 0.5% / (n/10), noise_floor=1.05)", epp_tbl)}""")

    # 3. Multi-Series Overlap & encode_tagged
    multi_summary_rows = []
    for corp in e2:
        rmap = dict(corp["rows"])
        for mname in ("raw", "prune", "full_tree(i)", "sparse_tree(l2)", "biased_b2(i)", "biased_b2(l2)"):
            m = rmap[mname]
            multi_summary_rows.append([
                html.escape(corp["name"].split(". ", 1)[1]),
                f"<code>{html.escape(mname)}</code>",
                f"{int(m['sum_k']):,}",
                f"{int(m['union_k']):,}",
                f"{m['density']:.3f}",
                f"{100*m['shared_2plus']:.1f}%",
                f"{int(m['bytes']):,}",
                f"{m['bits_per_raw']:.3f}",
            ])
    multi_summary_tbl = _table(
        ["Corpus", "Method", "sum_k", "union_k", "Wide Density", "shared ≥ 2", "encode_tagged B", "Bits / Raw Sample"],
        multi_summary_rows,
        left_cols={0, 1},
    )

    per_corp_tables = []
    for corp in e2:
        crows = [
            [
                f"<code>{html.escape(vn)}</code>",
                f"{int(m['sum_k']):,}",
                f"{int(m['union_k']):,}",
                f"{m['density']:.3f}",
                f"{100*m['shared_2plus']:.1f}%",
                f"{m['mean_jaccard']:.3f}",
                f"{int(m['bytes']):,}",
                f"{m['bits_per_raw']:.3f}",
            ]
            for vn, m in corp["rows"]
        ]
        per_corp_tables.append(
            collapsible_table(
                f"{corp['name']} — all 12 methods (M={corp['M']}, {corp['raw_total']:,} raw samples)",
                _table(
                    ["Method", "sum_k", "union_k", "Wide Density", "shared ≥ 2", "Mean Jaccard", "encode_tagged B", "Bits/Raw"],
                    crows,
                ),
            )
        )

    sections.append(f"""<h2 id='multiseries'>3. Multi-Series Overlap &amp; <code>encode_tagged</code> Storage</h2>
<p>Evaluating actual <code>signewton.codec.encode_tagged</code> payloads (round-trip decoded and verified) at matched
<code>prune</code> RMSE reveals a crisp split by clock regularity:</p>
<ul>
  <li><b>Asynchronous / jittered multi-rate telemetry (19 Async 0.2/0.5/1 Hz):</b> <code>prune</code> yields <code>0.0%</code>
  shared timestamps and <code>1,007 KB</code>. <code>biased_b2(l2)</code> lifts shared timestamps to <b>100.0%</b> and cuts the
  bundle to <b>508 KB (−50%, 4.20 vs. 8.33 bps)</b>—even though it stores 3.1× as many points—because epoch-aligned
  timestamp deltas compress dramatically better than jittered irregular arrivals.</li>
  <li><b>Already-synchronous telemetry (19 Sync 1 Hz, UCI Hydraulic, SKAB):</b> <code>prune</code> remains smallest
  (<code>117 KB</code> vs. <code>176 KB</code> on 19 Sync; <code>381 KB</code> vs. <code>476 KB</code> on Hydraulic;
  <code>24.7 KB</code> vs. <code>29.3 KB</code> on SKAB).</li>
  <li><b>The <code>l2_refit</code> vs. exact-grid trade-off in <code>codec</code>:</b> On quantized sensor streams
  (e.g., <code>UCI Hydraulic</code>, <code>19 Sync</code>), <code>l2_refit</code> turns exact decimal/rational readings into
  continuous floats, preventing <code>signewton.codec</code>'s rational/decimal grid detector from firing. As a result,
  <code>biased_b2(l2)</code> keeps 24% fewer points than <code>biased_b2(i)</code> on Hydraulic (<code>237k</code> vs.
  <code>314k</code>) yet takes slightly <em>more</em> bytes (<code>481 KB</code> vs. <code>476 KB</code>). On jittered
  float IMU data (<code>Smartphone IMU</code>), where values have no decimal grid anyway, <code>sparse_tree(l2)</code>
  matches <code>prune</code> in both points (<code>2,556</code> vs. <code>2,627</code>) and bytes (<code>6,749</code> vs. <code>6,737 B</code>).</li>
</ul>
<figure class='figure-card'>
  {fig_multi}
  <figcaption><b>Tagged multi-series storage and timestamp overlap across 5 corpora.</b> Grid alignment shines when
  raw clocks are unsynchronized or jittered (<code>19 Async</code>) or when high wide-table density is desired (<code>full_tree</code>).</figcaption>
</figure>
{collapsible_table("Cross-corpus summary (key methods)", multi_summary_tbl)}
{''.join(per_corp_tables)}""")

    # 4. Ladder Design
    lad_tables = []
    for corp in e3:
        lrows = [
            [
                html.escape(ln),
                f"<code>{html.escape(mn)}</code>",
                f"{int(m['sum_k']):,}",
                f"{int(m['union_k']):,}",
                f"{m['density']:.3f}",
                f"{100*m['shared_2plus']:.1f}%",
                f"{int(m['bytes']):,}",
            ]
            for ln, mn, m in corp["rows"]
        ]
        lad_tables.append(
            collapsible_table(
                f"Ladder comparison — {corp['name']}",
                _table(["Ladder", "Method", "sum_k", "union_k", "Wide Density", "shared ≥ 2", "encode_tagged B"], lrows, left_cols={0, 1}),
            )
        )

    sections.append(f"""<h2 id='ladders'>4. Ladder Design &amp; Strict Divisibility</h2>
<p>All ladders share the human-friendly macro sequence <code>1s, 5s, 15s, 1m, 5m, 15m, 1h, 4h</code> (except
<code>10_strict</code>: <code>1s, 10s, 1m, 10m, 1h, 4h</code>, and dyadic <code>pow2</code>: <code>1s·2<sup>k</sup></code>),
varying only sub-second stops:</p>
<ul>
  <li><b>Strict divisibility (<code>d<sub>k+1</sub> % d<sub>k</sub> == 0</code>) matters:</b> Putting both <code>2</code> and
  <code>5</code> in sub-second steps (<code>1_2_5</code>) breaks nesting (<code>5 ms % 2 ms ≠ 0</code>), creating uneven
  cell edges (<code>5–6–8–10 ms</code>) when splitting and inflating <code>biased_b2</code> payloads on both
  <code>UCI Hydraulic</code> (<code>485 KB</code> vs. <code>476 KB</code>) and <code>Smartphone IMU</code> (<code>7,953 B</code> vs. <code>7,750 B</code>).</li>
  <li><b>Decimal-human (<code>1_5</code> / <code>1_2</code>) vs. <code>pow2</code>:</b> <code>pow2</code> fights 10 Hz/100 Hz
  engineering cadences on <code>UCI Hydraulic</code> (<code>739–976 KB</code> vs. <code>476–695 KB</code>), though its
  <code>2s, 4s, 8s</code> stops save ~11% over <code>1s, 5s, 15s</code> on <code>Async 19 Tags</code>. Between the nested
  sub-second options, <code>1_2</code> catches <code>20 ms</code> (50 Hz) cleanly for <code>full_tree</code> on Hydraulic
  (<code>622 KB</code> vs. <code>695 KB</code>), while <code>1_5</code> keeps higher <code>shared ≥ 2</code> overlap on
  mixed 0.2/0.5/1 Hz tags (<code>80.2%</code> vs. <code>48.0%</code>).</li>
</ul>
<figure class='figure-card'>
  {fig_lad}
  <figcaption><b>Ladder design vs. <code>encode_tagged</code> payload size.</b> Strict decimal/human nesting (<code>1_5</code>,
  <code>1_2</code>, <code>10</code>) beats <code>pow2</code> on 100/10/1 Hz industrial DAQ data and avoids the non-nested
  artifacts of <code>1_2_5</code>.</figcaption>
</figure>
{''.join(lad_tables)}""")

    # 5. Resampling Operators & Outliers
    t4a = _table(
        ["Placement", "Method", "k", "RMSE vs Clean", "MaxErr vs Clean", "RMSE vs Glitchy"],
        [
            [html.escape(r["placement"]), f"<code>{html.escape(r['method'])}</code>", f"{r['k']:,}", f"{r['rmse_clean']:.3f}", f"{r['max_clean']:.1f}", f"{r['rmse_glitchy']:.3f}"]
            for r in e4["exp4a"]
        ],
        left_cols={0, 1},
    )
    t4b = _table(
        ["Channel", "Method", "k", "Glitches Kept (val < −50)", "RMSE vs Clean", "MaxErr vs Clean"],
        [
            [html.escape(r["channel"]), f"<code>{html.escape(r['method'])}</code>", f"{r['k']:,}", f"{r['glitches']:,}", f"{r['rmse_clean']:.3f}", f"{r['max_clean']:.2f}"]
            for r in e4["exp4b"]
        ],
        left_cols={0, 1},
    ) if e4["exp4b"] else ""
    t4c = _table(
        ["Mode", "Method", "k", "RMSE vs Noise-Free Truth", "Peaks Captured (≥ 90% height)"],
        [
            [html.escape(r["mode"]), f"<code>{html.escape(r['method'])}</code>", f"{r['k']:,}", f"{r['rmse_truth']:.3f}", f"{100*r['peak_cap']:.1f}%"]
            for r in e4["exp4c"]
        ],
        left_cols={0, 1},
    )
    t4d = _table(
        ["Signal", "Method", "k", "RMSE vs Raw Scans", "RMSE vs Noise-Free Truth"],
        [
            [html.escape(r["signal"]), f"<code>{html.escape(r['method'])}</code>", f"{r['k']:,}", f"{r['rmse_raw']:.4f}", f"{r['rmse_truth']:.4f}"]
            for r in e4["exp4d"]
        ],
        left_cols={0, 1},
    )

    sections.append(f"""<h2 id='operators'>5. Resampling Operators &amp; Outliers: Feature vs. Bug</h2>
<p>Three clear behaviors emerged across the operator experiments:</p>
<ul>
  <li><b><code>hat_avg</code> is dominated:</b> On adaptive (non-uniform) grids, asymmetric hat supports bias linear ramps;
  on <code>UCI AirQuality</code> it smeared <code>−200</code> error codes into adjacent clean readings (<code>MaxErr = 67.3</code>
  vs. <code>2.1</code> for <code>interp</code>); on <code>noisy-sine</code> it had the worst truth RMSE (<code>7.35</code> vs. <code>2.34</code>).</li>
  <li><b>Accidental outlier removal is a bug (<code>interp</code> phase lottery):</b> Injecting a 3 s thermocouple dropout
  (<code>0 °F</code>) into <code>furnace</code> under a 500-point budget causes <code>full_tree(interp)</code> to retain the
  entire <code>2,109 °F</code> drop when placed at <code>12:00:00</code> (exact <code>4h</code> tick, clean RMSE <code>11.73</code>)
  and silently erase it when shifted 7 seconds to <code>12:00:07</code> (clean RMSE <code>0.52</code>).</li>
  <li><b>Adaptive refinement defeats post-hoc Huber at 1:1 raw spacing:</b> Without a coarse cap on <code>AirQuality</code>,
  <code>full_tree</code> zooms around <code>−200</code> glitches down to the native <code>1h</code> cadence. When one raw
  sample sits on each grid vertex, the hat Gram matrix becomes diagonal (<code>off = 0</code>), so <em>even
  <code>huber_refit</code> collapses to <code>c[s] = x[s] = −200</code></em> (keeping 642/642 glitches). Only when cells
  stay coarser than the glitch (<code>cap=400</code> on <code>4h</code> root cells, or off-tick <code>cap=500</code> on
  <code>furnace</code>) does <code>huber_refit</code> shine—cutting clean RMSE on <code>CO(GT)</code> by 4× vs. <code>interp</code>
  (<code>7.72</code> vs. <code>30.35</code>).</li>
  <li><b><code>l2_refit</code> + <code>max_error</code> on spikes + noise (<code>pyrometer</code>):</b> With
  <code>max_error=20</code>, <code>full_tree(l2_refit)</code> captures 100.0% of narrow hot-item peaks while reaching
  <code>0.633</code> RMSE vs. noise-free truth (roughly half of <code>prune</code>'s <code>1.155</code> and
  <code>interp</code>'s <code>1.530</code>).</li>
</ul>
<figure class='figure-card'>
  {fig_out}
  <figcaption><b>Operator &amp; outlier behavior.</b> Left: phase-dependent outlier lottery under <code>interp</code>.
  Middle: <code>huber_refit</code> cuts clean error 4× on coarse cells (<code>cap=400</code>), but collapses to diagonal
  1:1 passthrough once adaptive splitting reaches native 1h spacing. Right: <code>l2_refit</code> recovers underlying
  truth best on both spiky <code>pyrometer</code> and <code>white-noise</code>.</figcaption>
</figure>
{collapsible_table("4a. Phase-dependent outlier lottery (furnace + 3s dropout)", t4a)}
{collapsible_table("4b. Real glitches: UCI AirQuality (-200 error codes)", t4b) if t4b else ""}
{collapsible_table("4c. Real narrow spikes vs. noise truth (pyrometer)", t4c)}
{collapsible_table("4d. Noise attenuation against underlying truth (white-noise, noisy-sine)", t4d)}""")

    # 6. Partition Independence & Speed
    t5a = _table(
        ["Signal", "Method", "Whole 24h k", "Stitched 24×1h k", "Exact Timestamp Overlap"],
        [
            [html.escape(r["signal"]), f"<code>{html.escape(r['method'])}</code>", f"{r['whole_k']:,}", f"{r['stitched_k']:,}", f"{100*r['overlap']:.1f}%"]
            for r in e5["partition"]
        ],
        left_cols={0, 1},
    )
    t5b = _table(
        ["Method", "ms / 86,400-sample day", "Relative to prune"],
        [[f"<code>{html.escape(rn)}</code>", f"{ms:.2f} ms", f"{rel:.2f}×"] for rn, ms, rel in e5["timings"]],
    )
    sections.append(f"""<h2 id='partition-speed'>6. Partition Independence &amp; Runtime</h2>
<p>Using a fixed local cell-RMSE threshold (<code>full_tree_local</code>) makes subdivision decisions strictly local to each
epoch-aligned bracket, yielding <b>100.0% identical timestamps</b> between a single 24h pass and 24 independent 1h chunks
(versus <code>19.6%</code> and <code>64.4%</code> overlap for global bottom-up <code>prune</code>). In Numba prototype timings
across 86,400-sample 1-day signals, <code>full_tree</code> runs in <code>21–22 ms</code> (<code>1.08–1.13×</code> of
<code>prune</code>'s <code>19.5 ms</code>), and <code>biased_prune</code> / <code>sparse_tree</code> in <code>~29 ms</code> (<code>1.5×</code>).</p>
{t5a}
{t5b}""")

    # 7. Takeaways
    sections.append("""<h2 id='takeaways'>7. Takeaways &amp; Design Recommendation</h2>
<div class='callout'>
  <b>Verdict:</b> Keep <code>signewton.prune</code> as the minimum-cardinality single-series tool, and treat epoch-aligned
  grid resampling as a <b>complementary multi-series canonicalizer</b> (best suited to unsynchronized/jittered/multi-rate
  fusion, wide tables, and partition-independent tiling).
</div>
<ul>
  <li><b>Recommended structure:</b> Use <code>biased_prune</code> (mild <code>level_bias ≈ 2</code>) or <code>sparse_tree</code>
  with <code>l2_refit</code> as the default when aligned timestamps and low cardinality matter (~<code>0.97×</code> of
  <code>prune</code>'s points, −50% bytes vs. <code>prune</code> on async jittered telemetry). Reserve <code>full_tree</code>
  for workloads that specifically need wide-table density, strict LOD queries, or 100% stateless chunking—and drive splits
  by cell-L2 error rather than raw <code>interp</code> chords so noisy cells do not trigger the <code>1.29σ</code> blowup.</li>
  <li><b>Recommended ladder:</b> Stick to a <b>strictly divisible</b> ladder: <code>10^p·&#123;1, 5&#125;</code> (or
  <code>&#123;1, 2&#125;</code> if 50 Hz dominates) sub-second + <code>1s, 5s, 15s, 1m, 5m, 15m, 1h, 4h</code> (optionally
  extending to <code>1d</code> for multi-month series). Avoid non-nested <code>1-2-5</code>.</li>
  <li><b>Outliers &amp; exact grids:</b> Keep default resampling faithful (<code>interp</code> when preserving exact
  decimal/rational sensor grids matters for <code>codec</code>; <code>l2_refit</code> + <code>max_error</code> when signal
  fidelity and noise rejection matter). Make outlier suppression an <b>explicit opt-in</b> (Huber-scored tree splits +
  <code>huber_refit</code>, coarsened below single-sample glitch duration), never an accidental phase lottery.</li>
</ul>""")

    page_html = shell(
        "Epoch-Aligned Adaptive Grid Resampling",
        intro,
        toc,
        "\n".join(sections),
        active="experiments",
    )
    out_file = OUT / "grid.html"
    out_file.write_text(page_html, encoding="utf-8")
    print(f"Wrote {out_file} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    build_report()
