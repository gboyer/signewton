# SigNewton Agent Guidelines

Concise operating rules for coding agents working in this repository. Detailed playbooks live in `agents-reference/` (`CLAUDE.md` loads this file automatically via `@AGENTS.md`).

## Project Layout & Boundaries
- **`signewton/`**: Core Python package shipped in wheels/sdists (`signewton.codec` thin API + pure-Python `_reference_decoder.py` + `verify` suite, and `signewton.prune` + joint `prune`+`codec` pipeline). Zero `numba`. Maintain strict typing (`mypy --strict`, `ty`).
- **`rust/`**: Cargo workspace with pure-Rust `crates/signewton-codec` and `crates/signewton-prune` (zero Python deps), `crates/signewton-py` (`signewton-rs` PyO3 extension), and `fuzz/` (`cargo-fuzz` targets).
- **`bench/`**: Benchmark scripts and recorded `*_RESULTS.md` / JSON snapshots.
- **`experimental/`**: Separate `uv` project for research, public-dataset evaluation, and HTML/SVG report generation (`experimental/report/`). Not packaged in releases.
- **`docs/`**: Protocol and architecture docs (`SPEC.md`, `ENCODER.md`, `TUNING.md`, `PERFORMANCE.md`).
- **`agents-reference/`**: Thematic agent playbooks ([testing](agents-reference/testing.md), [benchmarking](agents-reference/benchmarking.md), [git & reviews](agents-reference/git-and-reviews.md), [reports & pages](agents-reference/reports-and-pages.md)).

## Environment & Build Habits
- Always use `uv` (`uv run`, `uv sync --locked`); never invoke bare `python` or `pip`.
- For `experimental/`, run from `experimental/` or use `uv run --locked --project experimental ...`.
- After editing Rust (`rust/crates/`), rebuild the Python extension in **both** envs before running Python tests, benchmarks, or reports:
  - Root env: `uv sync --locked --reinstall-package signewton-rs`
  - Experimental env: `cd experimental && uv sync --locked --reinstall-package signewton-rs`

## Core Coding Practices
- **Wire format parity**: Keep `docs/SPEC.md` and `signewton/codec/_reference_decoder.py` in lockstep with `rust/crates/signewton-codec` on any wire-format change.
- **PyO3 ABI & strict typing**: Keep `INTERFACE_VERSION` (`rust/crates/signewton-py/src/lib.rs`), `RUST_INTERFACE_VERSION` + `_RustAccelerator` (`signewton/codec/_compress.py`), and `rust/signewton_rs.pyi` in lockstep; keep orchestration in pure Rust (`signewton-codec`/`signewton-prune`) with thin PyO3 wrappers; pass `mypy --strict` and `ty check`.
- **Golden fixtures**: Never regenerate `tests/golden.json` or `tests/prune_golden.json` silently; confirm any change is an intentional, documented format/behavior update.

## Workflow Quick Reference

### Testing Cadence ([`agents-reference/testing.md`](agents-reference/testing.md))
- **Inner loop (~1–4 s):** Run targeted `uv run pytest tests/test_<area>.py -q` or `cargo test` while iterating.
- **Pre-commit / pre-merge:** Always run `make check` (~25 s); also run `make check-rust` (~4 s warm / ~15 s fresh) whenever touching `signewton/`, `rust/`, or encoding/decoding.
- **Deep validation:** Run `make fuzz-smoke` (~18 s fresh / ~1 s warm) and `make test-public` (~1 s; in worktrees pass `SIGNEWTON_DATA_DIR=<main-checkout>/experimental/public_datasets/data`) whenever touching wire format, quantization, codec, prune, or public-dataset code.

### Benchmarking ([`agents-reference/benchmarking.md`](agents-reference/benchmarking.md))
- **Pre-flight (reference machine: Apple M3 MacBook Air, 4 P-cores + 4 E-cores, fanless; adapt for other hosts):** Only run timing benchmarks on **AC power** (`pmset -g batt` → `AC Power`), **low load average** (`< 2.0`), **P-cores idle** (no concurrent builds/benchmarks), and **45–60 s cooldowns** between multi-minute runs.
- **Reliable timing windows:** Fast Rust paths (6–27 GB/s decode) need sufficiently long sample windows (`bench/bench_gb.py` defaults to `--min-sample-s 0.25`, taking ~3.2 min; use `--gib 0.05 --reps 1 --min-sample-s 0.05` or `bench/stress.py --scale 0.05` for ~10 s smoke checks).

### Git, Worktrees & Reviews ([`agents-reference/git-and-reviews.md`](agents-reference/git-and-reviews.md))
- **Worktrees & hygiene:** Never edit `main` directly by default; work in a sibling worktree (`../<repo>-wt/<branch-name>`) and push branches frequently — even after every commit (`git push -u origin <branch-name>`) — in case a local copy gets mangled. Stage explicit paths only (never `git add -A`, `git add .`, or `git commit -a`), and never `git stash` or touch another session's uncommitted edits.
- **Merging (semver litmus test):** Sync `main` into your branch and pass verification checks first. **Patch-level changes** ("last-point release": bug fixes, internal speedups with no API/output change, test-only additions, doc typos) may be fast-forward merged into `main` and pushed without asking (if `<main-checkout>` is clean; record `auto-merged as patch: <reason>`). **New features**, API/wire-format changes, changes to **intended or documented behavior**, and process/guideline doc changes require explicit user approval — **if unsure, ask**. Approving a `main` merge covers `git push origin main`; `origin/gh-pages` always requires explicit approval.
- **Default review log (`.review-log.md`):** Feature worktrees only (never `<main-checkout>`/`main`). An untracked `.review-log.md` at the worktree root lets **Claude Code** and **Antigravity** collaborate via atomic `printf` + quoted `<<'REVIEW_END'` appends (see [`agents-reference/git-and-reviews.md`](agents-reference/git-and-reviews.md)). **By default, when asked to review work with write tools active, append numbered items (`R1`, `R2`, …) to `.review-log.md`** (plus a concise chat summary), and surface `Needs User Decision` items to the user.

### Docs, Reports & GitHub Pages ([`agents-reference/reports-and-pages.md`](agents-reference/reports-and-pages.md))
- Keep `docs/` (`SPEC.md`, `ENCODER.md`, `TUNING.md`, `PERFORMANCE.md`) aligned with code and benchmark updates.
- Regenerate affected `experimental/report/` HTML/SVG artifacts (`make_site.py`, `make public-report`, `make series-report`, `make pipeline-report`, etc.) and update `gh-pages` (via a separate worktree, after approval) whenever significant changes affect them.
