# Docs, Reports & GitHub Pages (`gh-pages`)

## Documentation Sync Map

Keep repository docs aligned whenever behavior, format, or performance changes:

| Change Area | Docs to Update |
|---|---|
| Wire format, framing, flags, error bounds | `docs/SPEC.md` and `signewton/codec/_reference_decoder.py` |
| Encoder heuristics, grid detection, effort levels | `docs/ENCODER.md`, `docs/TUNING.md` |
| Throughput, latency, stress/GB benchmarks | `docs/PERFORMANCE.md`, `bench/*_RESULTS.md`, `bench/MULTISERIES_results.json` |

## `experimental/` Formatting & Report Hygiene

- **88 vs 130 column lint/format config:** Root `pyproject.toml` uses `line-length = 88`, while `experimental/pyproject.toml` uses `line-length = 130` (and `make check` does not format-check `experimental/`). When editing `experimental/*.py`, always run `ruff check` and `ruff format` from **inside `experimental/`** (never root `ruff format`).
- **Prevent prose-vs-table drift:** Compute headline numbers, percentages, and ranges dynamically from the measured report stats rather than hardcoding them in HTML templates, and spot-check rendered prose against tables before publishing.

## Report Generators (`experimental/report/`)

Before running any report generator after Rust edits, ensure `experimental/` has the updated extension (`cd experimental && uv sync --locked --reinstall-package signewton-rs`). Run report scripts from `experimental/` (or via `make <target>` from repo root):

| Command | Outputs in `experimental/report/` | Upstream Inputs & When to Regenerate |
|---|---|---|
| `cd experimental && uv run python make_site.py` | `index.html`, `spec.html`, `experiments.html` | Changes to `docs/SPEC.md`, top-level homepage summary/hero links, or navigation across report pages. |
| `make public-report` (`make_public_report.py`) | `values.html`, `public.html`, `public-*.svg`, `values-*.svg` | Reads `experimental/public_datasets/results.json` + `datasets.json`. Re-run `make public-bench` first if codec/quantization/rational-grid detection changed. |
| `make series-report` (`make_series_report.py`) | `series.html`, `series-*.svg` | Reads `bench/MULTISERIES_results.json`. Re-run `uv run python bench/multiseries.py --out bench/MULTISERIES_results.json` first if tagged multi-series changed. |
| `make pipeline-report` (`make_pipeline_report.py`) | `pipeline.html`, `pipeline-*.svg` | Live run of joint `prune` + `codec`. Re-run when `signewton.prune` pipeline or `encode_tagged` changes. |
| `make grid-report` (`make_grid_report.py`) | `grid.html`, `grid-*.svg` | Epoch-aligned adaptive grid resampling study (`experimental/grid_resample/`). Also run `cd experimental && uv run python -m grid_resample.test_smoke` when touching `grid_resample/` or `signewton.prune` kernels it uses. |
| `cd experimental && uv run python make_prune_report.py` | `prune.html`, `prune-*.svg` | Changes to `signewton.prune` ranking/pruning/refit behavior. |
| `cd experimental && uv run python make_sdt_report.py` | `sdt.html`, `historian-*.svg` | Changes to codec handling of irregular swinging-door historian archives. |
| `cd experimental && uv run python make_time_report.py` | `time.html`, `time-*.svg` | Changes to time-axis compression or `Params.time_error`. **Timing-sensitive:** run on AC power under low load! |
| `cd experimental && uv run python make_report.py` | `codecs.html` + synthetic signal SVGs | Major codec rate/distortion changes on synthetic signals. |
| `cd experimental && uv run python make_rate_report.py` | `rate.html`, `rate-blocks.svg` | Changes to rate-control / `target_bits_per_sample` planning. |

## Updating GitHub Pages (`gh-pages`)

### When to Update `gh-pages`
Update `gh-pages` after merging significant changes to `main` that affect:
- `docs/SPEC.md` (rendered to `spec.html`)
- Codec/pruner compression ratios, error bounds, throughput numbers, or pipeline behavior shown on `index.html` or any `experimental/report/*.html` page
- Public-dataset or multi-series benchmark snapshots (`make public-bench` / `bench/multiseries.py`)

Always ask for explicit user approval before pushing `origin gh-pages`.

### Safe Worktree Publish Procedure
Never check out `gh-pages` in `<main-checkout>`. Publish from `<main-checkout>` using a temporary sibling worktree after `main` is updated and reports are regenerated:

```sh
# 1. From <main-checkout> on updated main, note the source commit SHA
cd <main-checkout>
git rev-parse --short main

# 2. Fetch and check out origin/gh-pages in a temporary sibling worktree
git fetch origin gh-pages
git worktree add ../<repo>-wt/gh-pages -B gh-pages origin/gh-pages

# 3. Sync generated reports and tslab (preserving root index.html and .nojekyll)
rsync -av --delete experimental/report/ ../<repo>-wt/gh-pages/report/
rsync -av --delete --exclude '__pycache__' --exclude '*.pyc' experimental/tslab/ ../<repo>-wt/gh-pages/tslab/

# 4. Review, commit with source SHA, and (with user approval) push
cd ../<repo>-wt/gh-pages
git status && git diff --stat
git add report tslab
git commit -m "Publish updated <pages> (generated from <main-short-sha>)"
git push origin gh-pages

# 5. Clean up the temporary worktree
cd <main-checkout>
git worktree remove ../<repo>-wt/gh-pages
```
