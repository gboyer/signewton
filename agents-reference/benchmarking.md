# Benchmarking & Performance Measurement

The maintainer reference machine is a fanless **Apple M3 MacBook Air (4 P-cores + 4 E-cores)**. Strict environmental control is required so small codec speedups/regressions are not masked by battery throttling, thermal drift, or background load (adapt core counts and cooldowns for other hardware).

## Pre-Flight Checklist (Mandatory Before Timing Runs)

Run these checks before every timing benchmark:
```sh
pmset -g batt && uptime
sysctl -n hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu
```
1. **AC power only:** `pmset -g batt` must report `Now drawing from 'AC Power'`. If on battery, **stop and ask the user to plug in** rather than recording battery numbers.
2. **Low load average:** `uptime` 1-minute load average should be **`< 2.0`** before starting (wait for recent `cargo` builds, Spotlight indexing, or background tasks to settle).
3. **High-performance cores free:** The reference M3 has 4 P-cores (`hw.perflevel0.physicalcpu = 4`) and 4 E-cores (`hw.perflevel1.physicalcpu = 4`). Close or pause competing CPU-heavy workloads (other builds, parallel subagents, video calls, browser tabs). Never run two benchmarks concurrently.
4. **Rebuild release wheel first:** `uv sync --locked --reinstall-package signewton-rs` builds `signewton-rs` with `opt-level = 3`, `lto = "fat"`, `codegen-units = 1` (`rust/Cargo.toml`). Never compare debug/stale wheels against release numbers.

## Thermal & Measurement Hygiene on Fanless Laptops

- **Cooldown pauses:** The MacBook Air M3 has no fan. Back-to-back multi-minute runs can throttle throughput by **10–15%** (`docs/PERFORMANCE.md`). Allow **45–60 s** of idle cooldown before/between heavy runs (`bench/bench_gb.py`, `bench/stress.py`, `bench/multiseries.py`).
- **Same-session A/B comparisons:** When evaluating a change against `main` or a baseline commit, run baseline and candidate in the **same session**, alternating or separated by equal cooldowns, on the exact same inputs.
- **Reliable timing windows at Rust speed:** Pure-Rust encode runs ~1.4–2.0 GB/s (1T) and ~5–7 GB/s (4–8T); decode reaches ~6.4 GB/s (1T) and **~27 GB/s** (8T). A single 1 GiB per-signal decode (~71.5 MB) takes only ~11 ms, so unbatched passes suffer OS scheduler jitter.
  - `bench/bench_gb.py` enforces a per-sample timing floor via `--min-sample-s` (default **`0.25` s**), automatically batching fast calls (`math.ceil(min_sample_s / dt)`) while clearing references between calls to keep peak RAM bounded.
  - `bench/multiseries.py` uses `best_time(..., min_seconds=0.05)` with ≥ 5 reps.
  - For quick iteration, use smoke flags (`--gib 0.05 --reps 1 --min-sample-s 0.05` or `stress.py --scale 0.05` or `multiseries.py --quick`), then run the full suite once the change is ready.

## Benchmark Inventory & Measured Durations

All measured durations below were recorded on the reference Apple M3 (`AC Power`), Rust release build:

| Script / Command | Scope & Workload | Measured Duration | When to Run |
|---|---|---|---|
| `uv run python bench/time_axis.py` | Timestamp overhead across 12 clock shapes (1-min groups, 1T) | **~0.3 s** | Any change to time-axis encoding or `time_rounding`. |
| `uv run python bench/estimate.py` | Target bit-budget estimator vs actual zstd-3 size (1T) | **~0.7 s** | Changes to `target_bits_per_sample` or size estimator. |
| `uv run python bench/decimal_near_miss.py` | Decimal-grid near-miss early-exit cost (1T) | **~2.5 s** | Changes to decimal grid detection. |
| `uv run python bench/update.py` | `update` / `upsert` vs encode from scratch (1T, 300 reps) | **~3.6 s** | Changes to `update`, `upsert`, or `splice_body`. |
| `make public-bench` | Codec on all downloaded public datasets (`RESULTS.md` + `results.json`) | **~9.2 s** | Changes to codec compression ratio, quantization, or public datasets. |
| `uv run python bench/stress.py --scale 0.05` | 5% sensor fleet smoke (34.6 GB float64, 4 threads) | **~8.6 s** | Fast sanity check of multi-thread encode/decode scaling. |
| `uv run python bench/bench_gb.py --gib 0.05 --reps 1 --min-sample-s 0.05` | Quick smoke across all 15+3 signal types & 6 configs + 1/4/8T | **~11.7 s** | Fast sanity check during codec tuning before full 1 GiB run. |
| `uv run python bench/multiseries.py --quick` | Quick tagged multi-series scenarios (size + latency, 1T) | **~19.5 s** | Fast check when touching `encode_tagged` / `split_tagged`. |
| `uv run python bench/stress.py --scale 0.25` | Quarter-day stress (172.8 GB float64, 4 threads) | **~40 s** | Pre-merge check for multi-thread throughput (encode/decode GB/s). |
| `uv run python bench/prune.py --reps 3` | `rank` / `prune` / `max_error` / `refit` across 3.6k–1M pts; writes `bench/PRUNE_RESULTS.md` | **~45 s** | Changes to `signewton.prune` (default `--reps 5` takes ~75 s). |
| `uv run python bench/bench_gb.py` | Full **1.00 GiB** across 15+3 signals, 6 configs, 1/4/8T (`--reps 3 --min-sample-s 0.25`) | **~193 s (~3.2 min)** | Before merging major codec/grid/zstd changes or updating `bench/RESULTS.md`. |
| `uv run python bench/stress.py --breakdown` | Full **1-day** sensor fleet (691.2 GB float64, 4 threads) | **~2.5–3 min** *(extrapolated)* | Major encoder/decoder releases & `docs/PERFORMANCE.md` updates. |
| `uv run python bench/stress.py --times clock-mix` | Full **1-day** sensor fleet with exact timestamps (4 threads) | **~3.5–4 min** *(extrapolated)* | Major time-axis or full-day release benchmarks. |

*(In worktrees, pass `SIGNEWTON_DATA_DIR=<main-checkout>/experimental/public_datasets/data` when running `make public-bench` or `bench/multiseries.py` so real-world datasets are included.)*

## Recording Results

- **Codec GB & stress snapshots:** `bench/RESULTS.md`, `bench/STRESS_RESULTS.md`, `bench/UPDATE_RESULTS.md`, `bench/PRUNE_RESULTS.md`, `bench/MULTISERIES_RESULTS.md` + `bench/MULTISERIES_results.json`, and `docs/PERFORMANCE.md`.
- Always log in the snapshot header: **date**, **branch/commit**, **AC power confirmation**, **load average**, **machine/Python/Rust release status**, and exact CLI flags (e.g., `--min-sample-s 0.25`).
- The next `bench/RESULTS.md` snapshot recorded with `--min-sample-s` batching should note that its throughput numbers use batched timing and are not directly comparable with earlier unbatched snapshots.
- Note that `bench/prune.py` overwrites `bench/PRUNE_RESULTS.md` directly — revert it (`git checkout -- bench/PRUNE_RESULTS.md`) if you only ran it as a check and do not intend to update the snapshot.
