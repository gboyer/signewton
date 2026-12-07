# Epoch-Aligned Adaptive Grid Resampling (2026-12)

Exploratory study asking whether SigNewton benefits from a third complement to
`signewton.prune` and `signewton.codec`: resampling series onto a shared,
epoch-aligned multi-resolution time ladder so independent channels share timestamps.

The rendered report is `experimental/report/grid.html` (linked from
`experimental/report/experiments.html`), and raw markdown tables live in `results.md`.

## Files

- `ladders.py` — Strictly nested (`1_5`, `1_2`, `10`, `10_strict`, `pow2`) and non-nested (`1_2_5`) integer-ns time ladders.
- `operators.py` — Resampling operators (`interp`, `hat_avg`, `l2_refit`, `huber_refit`) and continuous piecewise-linear evaluation.
- `algorithms.py` — Grid selection architectures (`full_tree`, `full_tree_local`, `sparse_tree`, `biased_prune`, `uniform_grid`).
- `test_smoke.py` — Unit sanity checks (ladder divisibility, ramp exactness, NaN gaps, irregular conditioning, partition independence).
- `run_experiments.py` — Data collection and markdown table dump (`results.md`).

## Reproducing

From `experimental/`:

```sh
uv run --locked python -m grid_resample.test_smoke
uv run --locked python -m grid_resample.run_experiments
uv run --locked python make_grid_report.py
```

(Set `SIGNEWTON_DATA_DIR` if public datasets live outside `experimental/public_datasets/data`.)

## Key Findings

1. **Complementary niche, not a `prune` replacement:** On synchronous 1 Hz telemetry, `prune` stays smallest (`117 KB` vs `176 KB` for `biased_b2(l2)`). On asynchronous multi-rate jittered channels (`0.2/0.5/1 Hz`), aligning onto a shared grid cuts `encode_tagged` payload size by **50%** (`508 KB` vs `1,007 KB` for `prune`) while lifting shared timestamps from `0%` to `100%`.
2. **Point-sampling `√(5/3)σ` noise tax:** Interpolating raw noisy samples (`interp`) leaves `~1.29σ > 1.05σ` until hitting `1s`, forcing `full_tree(interp)` to keep `9.0×` median (`166×` mean) points vs `prune`. Switching to `l2_refit` with `biased_prune` or `sparse_tree` drops median cardinality to `0.97×–0.99×` of `prune`—at the cost of turning exact decimal/rational values into continuous floats.
3. **Strict divisibility matters:** `1s, 5s, 15s, 1m, 5m, 15m, 1h, 4h` + `10^p·{1,5}` (or `{1,2}` for 50 Hz) works cleanly; non-nested `1_2_5` breaks hierarchical alignment and slightly inflates payloads.
4. **Outlier removal must be explicit:** Under `interp` + tight caps, anomalies survive or vanish by clock-phase luck; at 1:1 raw spacing, even `huber_refit` collapses to diagonal weights and passes glitches through unchanged.
