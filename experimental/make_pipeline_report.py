# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Generate the All Together report (report/pipeline.html + pipeline-*.svg):
end-to-end joint signewton.prune + signewton.codec on real multi-channel datasets.

    cd experimental && uv run python make_pipeline_report.py
"""

from __future__ import annotations

import html
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import signewton.codec as sc
import signewton.prune as sp
import zstandard
from matplotlib.lines import Line2D

from public_datasets import analyze
from tslab.report.canonical import (
    C_PRIMARY,
    C_RAW,
    C_SECONDARY,
    C_TERTIARY,
    PALETTE,
    _regular_times_ns,
    _time_scale,
    _to_ns,
    load_canonical,
    plot_zoom_expo,
    tidy_ax,
)
from tslab.report.page import clean_outputs, code_snippet, compare_tabs, save_fig, shell

HERE = Path(__file__).resolve().parent
OUT = HERE / "report"


def load_multichannel_bundles() -> list[dict[str, Any]]:
    """Load 4 real-world multi-channel bundles from the canonical cast (3 ideal + 1 counter-example)."""
    bundles: list[dict[str, Any]] = []

    # 1. UCI Power (7 channels, 48 h @ 1 min = 2,880 pts/ch = 20,160 total samples)
    pwr = analyze.load_uci_household_power()
    n_pwr = 2880
    bundles.append(
        {
            "key": "power",
            "label": "UCI Power (7 ch, 1 min)",
            "kind": "ideal",
            "channels": {s.name: (_to_ns(s.times[:n_pwr]), np.ascontiguousarray(s.values[:n_pwr])) for s in pwr},
            "note": "7 smart-meter channels over 48 h (regular 1-min clock + NaN gaps)",
        }
    )

    # 2. UCI Hydraulic (5 multi-rate channels: 3 cycles = 180 s -> 100/10/1 Hz)
    hyd = analyze.load_uci_hydraulic()
    hyd_chs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in hyd:
        if "100Hz" in s.name:
            n, fs = 18_000, 100.0
        elif "10Hz" in s.name:
            n, fs = 1_800, 10.0
        else:
            n, fs = 180, 1.0
        hyd_chs[s.name] = (_regular_times_ns(n, fs), np.ascontiguousarray(s.values[:n]))
    bundles.append(
        {
            "key": "hydraulic",
            "label": "UCI Hydraulic (5 ch, 1–100 Hz)",
            "kind": "ideal",
            "channels": hyd_chs,
            "note": "Multi-rate industrial hydraulic rig (3 complete 60-s cycles)",
        }
    )

    # 3. SKAB Industrial (7 channels, 1 h @ 1 Hz = 3,600 pts/ch = 25,200 total samples)
    skab = analyze.load_skab()
    n_skab = 3600
    bundles.append(
        {
            "key": "skab",
            "label": "SKAB Industrial (7 ch, 1 Hz)",
            "kind": "ideal",
            "channels": {s.name: (_to_ns(s.times[:n_skab]), np.ascontiguousarray(s.values[:n_skab])) for s in skab},
            "note": "7 water-plant PLC sensors over 1 h (real clock drops)",
        }
    )

    # 4. Counter-example: CWRU Vibration (2 channels, 12,000 pts @ 48 kHz = 250 ms)
    cwru = analyze.load_cwru()[:2]
    n_cwru = 12_000
    bundles.append(
        {
            "key": "cwru",
            "label": "CWRU Vibration (2 ch, 48 kHz — counter-example)",
            "kind": "counter",
            "channels": {
                s.name: (
                    _regular_times_ns(n_cwru, 48_000.0),
                    np.ascontiguousarray(s.values[:n_cwru]),
                )
                for s in cwru
            },
            "note": "High-frequency bearing vibration: skip pruning and use codec directly",
        }
    )

    return bundles


def eval_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Measure raw zstd, codec-only, naive prune+codec, and joint prune+codec on one bundle."""
    chs: dict[str, tuple[np.ndarray, np.ndarray]] = bundle["channels"]
    tot_n = sum(len(v) for _, v in chs.values())
    zcomp = zstandard.ZstdCompressor(level=3)

    # Raw zstd (float64 values + int64 timestamps)
    raw_bytes = b"".join(v.tobytes() + t.tobytes() for t, v in chs.values())
    raw_zstd_bps = 8.0 * len(zcomp.compress(raw_bytes)) / tot_n

    # Codec only (multi-series encode_tagged)
    t0 = time.perf_counter()
    tagged_raw = {tag: sc.SeriesInput(v, t.view("datetime64[ns]")) for tag, (t, v) in chs.items()}
    grp_codec = sc.encode_tagged(tagged_raw)
    t_codec_enc = time.perf_counter() - t0
    codec_bps = 8.0 * len(grp_codec.payload) / tot_n

    def _run_pipeline(theta: float | None, *, joint: bool) -> dict[str, Any]:
        pruned_ref: dict[str, sp.Pruned] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if joint:
                inputs_j = {
                    tag: sp.PruneSeriesInput(v, t.view("datetime64[ns]"), error_per_point=theta) for tag, (t, v) in chs.items()
                }
                t0 = time.perf_counter()
                res_j = sp.encode_tagged(inputs_j)
                enc_s = time.perf_counter() - t0
                grp = res_j.group
                kept_tot = sum(d.kept_count for d in res_j.diagnostics.values())
                for tag, (t_ns, v) in chs.items():
                    t_dt = t_ns.view("datetime64[ns]")
                    pruned_ref[tag] = sp.prune(t_dt, v) if theta is None else sp.prune(t_dt, v, error_per_point=theta)
            else:
                t0 = time.perf_counter()
                pruned_inputs: dict[str, sc.SeriesInput] = {}
                kept_tot = 0
                for tag, (t_ns, v) in chs.items():
                    t_dt = t_ns.view("datetime64[ns]")
                    res_p = sp.prune(t_dt, v) if theta is None else sp.prune(t_dt, v, error_per_point=theta)
                    pruned_ref[tag] = res_p
                    pruned_inputs[tag] = sc.SeriesInput(res_p.values, res_p.times)
                    kept_tot += len(res_p)
                grp = sc.encode_tagged(pruned_inputs)
                enc_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        dec = sc.decode_group(grp.payload)
        dec_series = dec.series()
        dec_s = time.perf_counter() - t1

        # Compute prune-only and end-to-end sample RMSE consistently onto original timestamps
        prune_rmses: list[float] = []
        total_rmses: list[float] = []
        for tag, (t_ns, v) in chs.items():
            pr_ref = pruned_ref[tag]
            ds = dec_series[tag]
            assert ds.times is not None
            assert len(ds.values) == len(pr_ref.values), (
                f"{tag}: joint={joint} len mismatch {len(ds.values)} vs {len(pr_ref.values)}"
            )
            finite = np.isfinite(v)
            span = float(np.max(v[finite]) - np.min(v[finite])) or 1.0
            interp_pr = np.interp(
                t_ns.astype(np.float64),
                pr_ref.times.view(np.int64).astype(np.float64),
                pr_ref.values.astype(np.float64),
            )
            prune_rmses.append(float(np.sqrt(np.mean((interp_pr[finite] - v[finite]) ** 2))) / span)

            dt_ns = ds.times.view(np.int64)
            dv = ds.values
            interp_dec = np.interp(t_ns.astype(np.float64), dt_ns.astype(np.float64), dv.astype(np.float64))
            tot_r = float(np.sqrt(np.mean((interp_dec[finite] - v[finite]) ** 2))) / span
            total_rmses.append(tot_r)

        bps = 8.0 * len(grp.payload) / tot_n
        return {
            "bytes": len(grp.payload),
            "bps": bps,
            "ratio_128": 128.0 / bps,
            "ratio_64": 64.0 / bps,
            "kept_pct": 100.0 * kept_tot / tot_n,
            "prune_rmse_pct": 100.0 * float(np.mean(prune_rmses)),
            "total_rmse_pct": 100.0 * float(np.mean(total_rmses)),
            "enc_ms": 1e3 * enc_s,
            "dec_ms": 1e3 * dec_s,
        }

    naive_def = _run_pipeline(None, joint=False)
    pipe_def = _run_pipeline(None, joint=True)
    pipe_coarse = _run_pipeline(0.001, joint=True)
    thetas = (1e-5, 5e-5, 2e-4, 5e-4, 1e-3, 3e-3, 1e-2)
    sweep_joint = [_run_pipeline(th, joint=True) for th in thetas]
    sweep_naive = [_run_pipeline(th, joint=False) for th in thetas]

    return {
        "key": bundle["key"],
        "label": bundle["label"],
        "kind": bundle["kind"],
        "n_channels": len(chs),
        "tot_n": tot_n,
        "raw_zstd_bps": raw_zstd_bps,
        "codec_bps": codec_bps,
        "codec_enc_ms": 1e3 * t_codec_enc,
        "naive_def": naive_def,
        "pipe_def": pipe_def,
        "pipe_coarse": pipe_coarse,
        "joint_saving_pct": 100.0 * (1.0 - pipe_def["bps"] / naive_def["bps"]),
        "sweep_joint": sweep_joint,
        "sweep_naive": sweep_naive,
    }


def build_pipeline_expo() -> str:
    """In-place compare tabs showing Joint Prune+Codec vs Coarse Prune+Codec vs Codec-only."""
    keys = ["power", "hydraulic", "skab"]
    loaded = [load_canonical(k) for k in keys]

    y_ylims = []
    for s in loaded:
        z0, z1 = s.zoom_slice
        seg = s.values[z0:z1]
        f = seg[np.isfinite(seg)]
        lo, hi = float(f.min()), float(f.max())
        pad = 0.08 * (hi - lo or 1.0)
        y_ylims.append((lo - pad, hi + pad))

    modes = [
        (
            "default",
            "Joint Prune + Codec",
            "prune_def",
            C_PRIMARY,
            "prune + codec (joint)",
        ),
        (
            "coarse",
            "Coarse Joint (θ=1e-3)",
            "prune_coarse",
            C_SECONDARY,
            "prune (coarse) + codec",
        ),
        ("codec", "Codec Only (no prune)", "codec_only", C_TERTIARY, "codec only"),
    ]

    tab_items: list[tuple[str, str, str]] = []
    for slug_name, pill_label, mode, color, comp_label in modes:
        rows: list[dict[str, Any]] = []
        bps_vals: list[float] = []
        kept_pcts: list[float] = []
        max_errs: list[float] = []
        for s, y_ylim in zip(loaded, y_ylims):
            o0, o1 = s.overview_slice
            z0, z1 = s.zoom_slice
            t_ov_ns = s.times_ns[o0:o1]
            x_ov = s.values[o0:o1]
            finite = np.isfinite(x_ov)
            span = float(np.max(x_ov[finite]) - np.min(x_ov[finite])) or 1.0

            if mode == "codec_only":
                grp = sc.encode_group(
                    x_ov,
                    block_len=min(1000, len(x_ov)),
                    times=t_ov_ns.view("datetime64[ns]"),
                )
                dec = sc.decode_group(grp.payload)
                y_rec_ov = dec.values
                kept_n = len(x_ov)
                pt_ns = t_ov_ns
                pv = y_rec_ov
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = sp.encode_group(
                        t_ov_ns.view("datetime64[ns]"),
                        x_ov,
                        block_len=min(1000, len(x_ov)),
                        error_per_point=None if mode == "prune_def" else 0.001,
                    )
                grp = res.group
                dec = sc.decode_group(grp.payload)
                assert dec.times is not None
                pt_ns = dec.times.view(np.int64)
                pv = dec.values
                y_rec_ov = np.interp(
                    t_ov_ns.astype(np.float64),
                    pt_ns.astype(np.float64),
                    pv.astype(np.float64),
                )
                y_rec_ov[~finite] = np.nan
                kept_n = res.diagnostics.kept_count

            bps_orig = 8.0 * len(grp.payload) / len(x_ov)
            bps_vals.append(bps_orig)
            kept_pcts.append(100.0 * kept_n / len(x_ov))
            ratio_128 = 128.0 / bps_orig
            diff = np.abs(y_rec_ov[finite] - x_ov[finite])
            rmse_pct = 100.0 * float(np.sqrt(np.mean(diff**2))) / span
            max_err = float(np.max(diff))
            max_errs.append(max_err)

            t0 = t_ov_ns[0]
            ov_scale = _time_scale(s.time_unit)
            zm_scale = _time_scale(s.zoom_time_unit)
            t_ov = (t_ov_ns - t0) / ov_scale

            lz0, lz1 = z0 - o0, z1 - o0
            t_zm_ns = t_ov_ns[lz0:lz1]
            t_zm = (t_zm_ns - t_zm_ns[0]) / zm_scale
            z_span_ov = ((t_zm_ns[0] - t0) / ov_scale, (t_zm_ns[-1] - t0) / ov_scale)

            row_d: dict[str, Any] = {
                "title": f"{s.label} — {bps_orig:.2f} bps ({ratio_128:.0f}×) · RMSE {rmse_pct:.2g}%",
                "zoom_title": (
                    f"Zoomed ({kept_n:,}/{len(x_ov):,} pts = {100.0 * kept_n / len(x_ov):.1f}% · max {max_err:.3g} {s.unit})"
                ),
                "t_ov": t_ov,
                "y_raw_ov": x_ov,
                "y_comp_ov": y_rec_ov,
                "t_zm": t_zm,
                "y_raw_zm": x_ov[lz0:lz1],
                "y_comp_zm": y_rec_ov[lz0:lz1],
                "zoom_span_ov": z_span_ov,
                "ov_xlabel": f"time ({s.time_unit})",
                "zm_xlabel": f"zoomed window ({s.zoom_time_unit})",
                "ylabel": s.unit,
                "y_ylim_zm": y_ylim,
                "is_synthetic": False,
            }
            if mode != "codec_only":
                in_zm = (pt_ns >= t_zm_ns[0]) & (pt_ns <= t_zm_ns[-1])
                row_d["kept_t_ov"] = (pt_ns - t0) / ov_scale
                row_d["kept_y_ov"] = pv
                row_d["kept_t_zm"] = (pt_ns[in_zm] - t_zm_ns[0]) / zm_scale
                row_d["kept_y_zm"] = pv[in_zm]
            rows.append(row_d)

        fig = plot_zoom_expo(
            rows,
            comp_color=color,
            comp_label=comp_label,
            show_kept_dots=(mode != "codec_only"),
        )
        img = save_fig(fig, OUT, f"pipeline-expo-{slug_name}", f"All Together Data Expo: {pill_label}")
        b_lo, b_hi = min(bps_vals), max(bps_vals)
        drop_lo, drop_hi = 100.0 - max(kept_pcts), 100.0 - min(kept_pcts)
        if slug_name == "default":
            cap = (
                f"<b>Joint Prune + Codec (<code>signewton.prune.encode_group</code>):</b> "
                f"Drops {drop_lo:.1f}–{drop_hi:.1f}% of redundant points on these active windows, "
                f"disables redundant codec noise estimation (<code>noise_floor_sigma=0</code>), and sets "
                f"codec <code>absolute_tolerance = 0.35 × pruned.rmse</code>—reaching <b>{b_lo:.2f}–{b_hi:.2f} "
                "bits/orig-sample</b> here while keeping end-to-end RMSE within ~1% of unquantized pruning."
            )
        elif slug_name == "coarse":
            cap = (
                f"<b>Coarse Joint (<code>θ=1e-3</code>):</b> Pushes storage down to "
                f"<b>{b_lo:.2f}–{b_hi:.2f} bits/original sample</b>, visibly simplifying small "
                "fluctuations in UCI Power and Hydraulic into straight chords while preserving every step and peak "
                "(SKAB's 1-h window already hits its noise floor at default settings, so both tabs keep the same 13 pts)."
            )
        else:
            exact_names = [s.label.split(" (")[0] for s, m in zip(loaded, max_errs) if m == 0.0]
            exact_note = (
                f"exact on {' &amp; '.join(exact_names)}; noise-floored within 16-bit precision elsewhere"
                if exact_names
                else "quantized within the noise floor"
            )
            cap = (
                f"<b>Codec Only (no prune):</b> Keeps 100% of timestamps and values ({exact_note}), "
                f"at <b>{b_lo:.2f}–{b_hi:.2f} bits/sample</b>. Compare against Joint Prune "
                "+ Codec to see the exact storage-vs-fidelity tradeoff."
            )
        tab_items.append((pill_label, img, cap))

    return compare_tabs("Compare pipeline stages in place:", tab_items)


def plot_waterfall(stats: list[dict[str, Any]]) -> str:
    """Grouped horizontal bar chart comparing bits per original sample across pipeline stages."""
    labels = [s["label"] for s in stats]
    y = np.arange(len(labels))
    h = 0.16

    fig, ax = plt.subplots(figsize=(11.2, 5.0), layout="constrained")
    ax.barh(
        y - 2.0 * h,
        [s["raw_zstd_bps"] for s in stats],
        height=h,
        color=C_RAW,
        label="raw (t, v) + zstd",
    )
    ax.barh(
        y - 1.0 * h,
        [s["codec_bps"] for s in stats],
        height=h,
        color=C_TERTIARY,
        label="signewton.codec only (multi-series)",
    )
    ax.barh(
        y + 0.0 * h,
        [s["naive_def"]["bps"] for s in stats],
        height=h,
        color="#8d96a5",
        label="naive prune → codec (no joint tol)",
    )
    ax.barh(
        y + 1.0 * h,
        [s["pipe_def"]["bps"] for s in stats],
        height=h,
        color=C_PRIMARY,
        label="joint sp.encode_tagged (default, 0.35·RMSE tol)",
    )
    ax.barh(
        y + 2.0 * h,
        [s["pipe_coarse"]["bps"] for s in stats],
        height=h,
        color=C_SECONDARY,
        label="joint sp.encode_tagged (coarse θ=1e-3)",
    )

    for yi, s in zip(y, stats):
        ax.text(
            s["raw_zstd_bps"] * 1.07,
            yi - 2.0 * h,
            f"{s['raw_zstd_bps']:.1f} bps",
            va="center",
            fontsize=7.6,
            color="#555",
        )
        ax.text(
            s["codec_bps"] * 1.07,
            yi - 1.0 * h,
            f"{s['codec_bps']:.2f} bps",
            va="center",
            fontsize=7.6,
            color=C_TERTIARY,
        )
        nd = s["naive_def"]
        ax.text(
            nd["bps"] * 1.07,
            yi + 0.0 * h,
            f"{nd['bps']:.2f} bps",
            va="center",
            fontsize=7.6,
            color="#555f6e",
        )
        pd = s["pipe_def"]
        ax.text(
            pd["bps"] * 1.07,
            yi + 1.0 * h,
            f"{pd['bps']:.2f} bps ({pd['ratio_128']:.0f}×, −{s['joint_saving_pct']:.0f}% vs naive)",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=C_PRIMARY,
        )
        pc = s["pipe_coarse"]
        ax.text(
            pc["bps"] * 1.07,
            yi + 2.0 * h,
            f"{pc['bps']:.2f} bps ({pc['ratio_128']:.0f}×)",
            va="center",
            fontsize=7.6,
            color=C_SECONDARY,
        )

    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.08, 320)
    ax.axvline(128.0, color="#aaa", lw=0.9, ls="--")
    ax.text(
        122.0,
        -0.48,
        "raw float64+int64 (128 bps)",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#666",
    )
    ax.set_xlabel("bits per original sample (log scale — left is smaller; ratios vs 128-bit raw)")
    ax.set_title(
        "Compounding compression: raw zstd → codec only → naive prune+codec → joint sp.encode_tagged",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.legend(loc="outside upper right", ncols=2, frameon=False, fontsize=8.2)
    tidy_ax(ax)
    return save_fig(
        fig,
        OUT,
        "pipeline-waterfall",
        "Compounding bits per original sample across pipeline stages",
    )


def plot_pipeline_rd(stats: list[dict[str, Any]]) -> str:
    """Error vs. size tradeoff: solid = joint sp.encode_tagged, dashed = naive prune -> codec."""
    fig, ax = plt.subplots(figsize=(11.0, 4.5), layout="constrained")
    handles: list[Line2D] = []
    for col, s in zip(PALETTE, stats):
        if s["kind"] == "counter":
            continue
        pts_j = sorted(s["sweep_joint"], key=lambda p: p["bps"])
        ax.plot(
            [p["bps"] for p in pts_j],
            [max(p["total_rmse_pct"], 1e-4) for p in pts_j],
            color=col,
            lw=1.9,
            marker="o",
            ms=4.5,
        )
        pts_n = sorted(s["sweep_naive"], key=lambda p: p["bps"])
        ax.plot(
            [p["bps"] for p in pts_n],
            [max(p["total_rmse_pct"], 1e-4) for p in pts_n],
            color=col,
            lw=1.3,
            ls="--",
            alpha=0.5,
        )
        pd = s["pipe_def"]
        ax.scatter(
            [pd["bps"]],
            [max(pd["total_rmse_pct"], 1e-4)],
            color=col,
            marker="D",
            s=68,
            edgecolor="k",
            lw=0.8,
            zorder=5,
        )
        handles.append(Line2D([0], [0], color=col, lw=1.9, marker="o", label=s["label"]))

    handles.extend(
        [
            Line2D(
                [0],
                [0],
                color="#444",
                lw=1.9,
                marker="D",
                label="solid + diamond = joint (0.35·RMSE tol)",
            ),
            Line2D(
                [0],
                [0],
                color="#444",
                lw=1.3,
                ls="--",
                alpha=0.6,
                label="dashed = naive prune → codec",
            ),
        ]
    )

    ax.set_yscale("log")
    ax.set_xlabel("total size: bits per original sample (linear — left is smaller)")
    ax.set_ylabel("end-to-end RMSE (% of range, log — down is less error)")
    ax.set_title(
        "Joint vs. naive prune+codec frontier (0.35·RMSE tolerance shifts left at matching accuracy)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8.4)
    tidy_ax(ax)
    return save_fig(
        fig,
        OUT,
        "pipeline-rd",
        "End-to-end error vs bits per original sample for joint vs naive prune + codec",
    )


def render_decomp_table(stats: list[dict[str, Any]]) -> str:
    h = [
        "<table><tr><th class='l'>multi-channel bundle</th><th>ch</th><th>orig samples</th>"
        "<th>raw zstd</th><th>codec only</th><th>naive prune+codec</th>"
        "<th>joint prune+codec</th><th>joint saving</th><th>ratio vs 128b</th>"
        "<th>pts kept</th><th>prune RMSE</th><th>total RMSE</th></tr>"
    ]
    for s in stats:
        nd = s["naive_def"]
        pd = s["pipe_def"]
        h.append(
            f"<tr><td class='l'><b>{html.escape(s['label'])}</b></td>"
            f"<td>{s['n_channels']}</td><td>{s['tot_n']:,}</td>"
            f"<td>{s['raw_zstd_bps']:.2f} bps</td><td>{s['codec_bps']:.2f} bps</td>"
            f"<td>{nd['bps']:.2f} bps</td>"
            f"<td><b>{pd['bps']:.2f} bps</b></td>"
            f"<td><b>−{s['joint_saving_pct']:.1f}%</b></td>"
            f"<td><b>{pd['ratio_128']:.0f}×</b></td>"
            f"<td>{pd['kept_pct']:.1f}%</td>"
            f"<td>{pd['prune_rmse_pct']:.3g}%</td>"
            f"<td><b>{pd['total_rmse_pct']:.3g}%</b></td></tr>"
        )
    h.append("</table>")
    return "".join(h)


def main() -> None:
    clean_outputs(OUT, ("pipeline.html", "pipeline-*.svg"))
    bundles = load_multichannel_bundles()
    stats = [eval_bundle(b) for b in bundles]

    ideal_stats = [s for s in stats if s["kind"] == "ideal"]
    bps_lo = min(s["pipe_def"]["bps"] for s in ideal_stats)
    bps_hi = max(s["pipe_def"]["bps"] for s in ideal_stats)
    sav_lo = min(s["joint_saving_pct"] for s in ideal_stats)
    sav_hi = max(s["joint_saving_pct"] for s in ideal_stats)
    drop_bundle_lo = 100.0 - max(s["pipe_def"]["kept_pct"] for s in ideal_stats)
    drop_bundle_hi = 100.0 - min(s["pipe_def"]["kept_pct"] for s in ideal_stats)
    skab = next(s for s in stats if s["key"] == "skab")
    cwru = next(s for s in stats if s["kind"] == "counter")

    expo_html = build_pipeline_expo()
    fig_waterfall = plot_waterfall(stats)
    fig_rd = plot_pipeline_rd(stats)
    decomp_tbl = render_decomp_table(stats)

    intro = f"""<p><code>signewton.prune</code> and <code>signewton.codec</code> run together in pure Rust as one
joint pipeline: <b>pruning</b> selects the piecewise-linear vertices, sets codec <code>noise_floor_sigma=0</code>
(skipping redundant noise estimation), and derives codec quantization tolerance (<code>0.35 × pruned.rmse</code>,
plus a 90/10 <code>max_error</code> budget split widened up to 50/50 for the codec precision floor). Chaining them on
multi-channel PLC and smart-meter bundles cuts storage by <b>{sav_lo:.0f}–{sav_hi:.0f}%</b> over naive uncoordinated
chaining, down to <b>{bps_lo:.2f}–{bps_hi:.2f} bits per original 128-bit <code>(t, v)</code> sample</b>.</p>
{
        code_snippet(
            "Quickstart",
            '''import signewton.prune as sp, signewton.codec as sc

# Single GIL-detached Rust call: prune slow tags + pass high-rate tags through
res = sp.encode_tagged({
    "temp":      sp.PruneSeriesInput(temp_vals, temp_t, max_error=0.5),
    "vibration": sc.SeriesInput(vib_vals, vib_t),  # optional unpruned pass-through
})
payload = res.group.payload
diag = res.diagnostics["temp"]       # kept_count, rmse, pruned_max_error, max_error_met

# Or pipeline manually when inspecting pruned points before multi-series packing:
# p = sp.prune(t, x, max_error=0.5); series_input = p.to_series_input()''',
        )
    }"""

    body = f"""<h2 id='expo'>1. Data expo: see the end-to-end error</h2>
<p>Zoomed-out overviews (left) and zoomed-in reconstructions with synchronized residuals (right) across three real
multi-channel public datasets. Flip between <b>Joint Prune + Codec</b>, <b>Coarse Joint</b>, and
<b>Codec Only</b> to see how joint <code>0.35 × rmse</code> quantization matches pruned fidelity at lower bitrate.</p>
{expo_html}

<h2 id='tradeoff'>2. Error vs. size tradeoffs &amp; compounding reduction</h2>
<p>Bits per <em>original</em> sample across the full multi-channel bundles (all channels + timestamps packed together),
comparing raw <code>zstd</code>, <code>signewton.codec</code> alone, naive <code>prune → codec</code>, and joint
<code>signewton.prune.encode_tagged</code>.</p>
{fig_waterfall}
<p>Sweeping <code>error_per_point</code> (θ) from 10<sup>−5</sup> to 10<sup>−2</sup> traces the Pareto frontier
for joint <code>sp.encode_tagged</code> (solid) vs. naive <code>prune → codec</code> (dashed).</p>
{fig_rd}

<h2 id='metrics'>3. Error decomposition &amp; hard <code>max_error</code> bounds</h2>
<p>Matching codec quantization tolerance to the pruner's own approximation error (<code>0.35 × pruned.rmse</code>,
step ≤ <code>0.70 × rmse</code>) trims an additional <b>{sav_lo:.1f}–{sav_hi:.1f}%</b> bytes beyond naive chaining while
keeping total end-to-end RMSE within a few percent of unquantized pruning:</p>
<ul>
  <li><b>No redundant work:</b> pruned series pass <code>noise_floor_sigma=0.0</code>, avoiding codec noise re-estimation
  on irregular pruned vertices (while pass-through <code>SeriesInput</code> entries in the same tagged group can still
  enable or override <code>noise_floor_sigma</code>).</li>
  <li><b>Hard <code>max_error=E</code> guarantees:</b> reserves
  <code>max(tol_share, min(0.50·E, global_floor))</code> for the codec precision floor
  <code>range / bits_divisor(max_quantize_bits)</code>—where <code>tol_share</code> is <code>0.10·E</code> by
  default and drops to <code>0</code> when <code>codec_tolerance_ratio=0</code> or
  <code>include_regular_intervals</code> is set (while the 50%-capped floor reserve
  <code>min(0.50·E, global_floor)</code> still applies in both cases unless
  <code>max_error_codec_fraction=0</code>)—and reports exact compliance in <code>res.diagnostics</code>
  (<code>pruned_max_error</code>, <code>max_error_met</code>, <code>max_error_exceeded</code>) with a tag-named
  warning if <code>max_points</code>, <code>refit</code>, or a precision floor above <code>0.50·E</code> pushes
  end-to-end error past <code>E</code>.</li>
</ul>
{decomp_tbl}
<p class='muted'><b>Note on SKAB bitrate:</b> SKAB's 7 PLC channels contain 251 clock drops on an irregular 1-Hz
grid, so irregular-time timestamps account for roughly 3 bps of its codec-only size ({skab["codec_bps"]:.2f} bps)
while stricter irregular-time noise gating retains {skab["pipe_def"]["kept_pct"]:.1f}% of vertices
({skab["naive_def"]["bps"]:.2f} bps naive). Applying the joint <code>0.35 × rmse</code> tolerance saves
{skab["joint_saving_pct"]:.1f}% down to <b>{skab["pipe_def"]["bps"]:.2f} bps</b> at virtually unchanged RMSE
({skab["pipe_def"]["prune_rmse_pct"]:.3g}% &rarr; {skab["pipe_def"]["total_rmse_pct"]:.3g}%).</p>
<div class='callout'>
  <b>Counter-example — {html.escape(cwru["label"].replace(" — counter-example", ""))}:</b> High-frequency oscillatory waveforms have few straight-line
  stretches, so default pruning still retains {cwru["pipe_def"]["kept_pct"]:.1f}% of points and reaches
  {cwru["pipe_def"]["bps"]:.2f} bps (vs {cwru["codec_bps"]:.2f} bps codec-only) while introducing
  {cwru["pipe_def"]["total_rmse_pct"]:.2g}% RMSE distortion on a signal where <code>signewton.codec</code> alone is
  lossless/near-exact. With <code>sp.encode_tagged</code>, pass high-frequency waveforms as raw <code>sc.SeriesInput</code>
  alongside <code>sp.PruneSeriesInput</code> slow channels in the same block group.
</div>

<h2 id='which-tool'>4. Deep dive: which tool should I use?</h2>
<table class='decision-table'>
  <tr><th class='l'>Workload</th><th class='l'>Recommended pipeline</th><th class='l'>Typical result</th><th class='l'>Explore</th></tr>
  <tr>
    <td class='l'><b>High-frequency waveforms</b><br><span class='muted'>Vibration, ECG, seismic, audio</span></td>
    <td class='l'><code>signewton.codec</code> only (or pass-through <code>SeriesInput</code>)</td>
    <td class='l'>4–9 bps (7–15× smaller), 0–0.003% RMSE, 2.5–5 GB/s decode</td>
    <td class='l'><a href='values.html'>Values &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Jittered IoT / host clocks</b><br><span class='muted'>Smartphone IMU, arrival timestamps</span></td>
    <td class='l'><code>Params(time_error=0.05)</code> (or <code>0.15</code> for heavy phone jitter)</td>
    <td class='l'>Snaps jitter to clean grid; irregular events stay exact</td>
    <td class='l'><a href='time.html'>Timestamps &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Slow / oversampled telemetry</b><br><span class='muted'>PLC, smart meters, SCADA, weather</span></td>
    <td class='l'><code>signewton.prune.encode_tagged</code> (<code>PruneSeriesInput</code>)</td>
    <td class='l'>{drop_bundle_lo:.0f}–{drop_bundle_hi:.0f}% fewer points; {bps_lo:.2f}–{bps_hi:.2f} bits/orig-sample</td>
    <td class='l'><a href='prune.html'>Prune &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Many tagged sensors / sparse archives</b><br><span class='muted'>Tens to thousands of channels</span></td>
    <td class='l'><code>signewton.codec.encode_tagged</code> (shape order, default)</td>
    <td class='l'>Up to −71% smaller on sparse tags; lazy per-tag decode</td>
    <td class='l'><a href='series.html'>Multi-Series &rarr;</a></td>
  </tr>
</table>"""

    toc = [
        ("expo", "1. Data expo: see the end-to-end error", []),
        ("tradeoff", "2. Error vs. size tradeoffs & compounding reduction", []),
        ("metrics", "3. Error decomposition & hard max_error bounds", []),
        ("which-tool", "4. Deep dive: which tool should I use?", []),
    ]
    out_html = OUT / "pipeline.html"
    out_html.write_text(
        shell(
            "All Together: joint prune + multi-series codec",
            intro,
            toc,
            body,
            active="pipeline",
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_html} (+ 5 SVG charts)")


if __name__ == "__main__":
    main()
