# Testing Habits & Cadence

Match test cost to what changed and where you are in the edit loop. All runtimes below were measured on the reference Apple M3 MacBook Air (AC power).

## Tiered Test Matrix

| Tier | Command | Measured Time | When to Run |
|---|---|---|---|
| **0: Inner loop (Python)** | `uv run pytest tests/test_<area>.py -q` | ~2.4 s (`test_blocks.py`) | After each small edit to `signewton/` or `tests/`. |
| **0: Inner loop (Rust)** | `cd rust && cargo test -p signewton_codec` (or `signewton_prune`) | ~3.5 s (warm) | While iterating inside `rust/crates/`. |
| **1: Standard CI** | `make check` | ~25 s | Before committing or proposing a merge (`ruff check`, `ruff format --check`, `experimental/` syntax/undefined-name lint + `smoke.py`, `mypy --strict`, `ty check`, offline `pytest`). |
| **1: Rust CI** | `make check-rust` | ~4 s warm / ~15 s fresh | Whenever touching `signewton/`, `rust/`, or encoding/decoding (`cargo fmt --check`, `clippy -D warnings`, `cargo test` for codec & prune). |
| **1: Grid resample smoke** | `cd experimental && uv run python -m grid_resample.test_smoke` | ~1–2 s | When touching `experimental/grid_resample/` or `signewton.prune` kernels it uses. |
| **2: Fuzz smoke** | `make fuzz-smoke` | ~18 s fresh / ~1 s warm | Before merging changes to wire format, quantization, predictor, framing, `update`/`upsert`, or `prune`. Runs 1,000 release property/fuzz iters in Rust + 400 Python differential fuzz iters. |
| **2: Public datasets** | `SIGNEWTON_DATA_DIR=<main-checkout>/experimental/public_datasets/data make test-public` | ~1.2 s | When touching wire format, quantization, grid detection, `prune` pipeline, or dataset loaders. |
| **3: Deep fuzzing** | `RUSTC_BOOTSTRAP=1 cargo fuzz run -O -a -s none <target>` (see below) | Minutes–hours | Periodically after major parser, framing, or `splice_body` changes. |

## Important Gotchas

### Rebuilding `signewton-rs` & PyO3 ABI Lockstep
`cargo test` exercises only the pure-Rust crates (`signewton_codec`, `signewton_prune`); Python `pytest` imports the compiled extension installed in `.venv`. After any edit under `rust/crates/`, rebuild before running Python tests, benchmarks, or reports:
```sh
uv sync --locked --reinstall-package signewton-rs
cd experimental && uv sync --locked --reinstall-package signewton-rs
```
Whenever PyO3 signatures or exported constants/types change, update all three locations in lockstep:
1. `INTERFACE_VERSION` in `rust/crates/signewton-py/src/lib.rs`
2. `RUST_INTERFACE_VERSION` and the `_RustAccelerator` `Protocol` in `signewton/codec/_compress.py`
3. Type stubs in `rust/signewton_rs.pyi`

### Public Datasets in Worktrees
`tests/test_public_datasets.py` skips cleanly when `experimental/public_datasets/data/` is absent, so `make test-public` in a fresh worktree silently skips unless `SIGNEWTON_DATA_DIR` points at the downloaded datasets in `<main-checkout>`:
```sh
SIGNEWTON_DATA_DIR=<main-checkout>/experimental/public_datasets/data make test-public
```
Confirm the pytest summary shows no `skipped` count (pytest omits `skipped` when zero).

### Wire-Format & Golden-Test Discipline
- `signewton/codec/_reference_decoder.py` is an independent pure-Python reference decoder backing `docs/SPEC.md`. Every wire-format change must pass `tests/test_conformance.py`, `tests/test_reference_decoder.py`, and `tests/test_fuzz_diff.py` (which differentially fuzzes Rust vs reference decoder).
- Never regenerate `tests/golden.json` or `tests/prune_golden.json` to make a failing test pass without first verifying why bytes or outputs changed and confirming the change is intentional.

## Test & Review Rigor

- **Use an independent oracle, not the production helper.** Never assert correctness using the same helper function under test (e.g., checking a bound with the function that computed the bound makes the test circular).
- **Probe numerical and physical boundaries, not just easy interiors.** Explicitly test tight edges such as `max_error` near `range / 65535` (the 16-bit quantization floor), narrow relaxation windows (e.g., `0.9 * E < max_error < E`), and overflow/saturation limits.
- **Never silently skip hard regimes in property tests.** Do not filter out NaNs, gaps, irregular timestamps, or `refit=True` in randomized suites — those regimes are where regressions hide.
- **Test both directions of flags and warnings deterministically.** Avoid vacuous guards like `if err > bound: assert warning` when seeds never cross `bound`; construct deterministic cases that cross the threshold and assert both positive triggering and negative no-false-positive behavior.
- **Avoid duplicating pipeline logic across Rust and Python bindings.** Keep orchestration in pure Rust (`signewton-codec`, `signewton-prune`) with thin `signewton-py` wrappers so fixes cannot land in one binding while leaving another stale.

### Scaling Up Fuzzing (Tier 3)
- Increase `make fuzz-smoke` depth on demand via `SIGNEWTON_FUZZ_ITERS`:
  ```sh
  cd rust && SIGNEWTON_FUZZ_ITERS=20000 cargo test --release -p signewton_codec --test roundtrip_and_fuzz
  cd rust && SIGNEWTON_FUZZ_ITERS=10000 cargo test --release -p signewton_prune --test prop_and_fuzz
  SIGNEWTON_FUZZ_ITERS=2000 uv run pytest tests/test_fuzz_diff.py -q
  ```
- Coverage-guided `cargo-fuzz` targets live in `rust/fuzz/fuzz_targets/`: `decode_raw`, `decode_body`, `roundtrip`, `update_splice`. On Homebrew stable `rustc` (no `rustup` nightly or ASan runtime), run from `rust/`:
  ```sh
  cd rust && PATH="$HOME/.cargo/bin:$PATH" RUSTC_BOOTSTRAP=1 cargo fuzz run -O -a -s none <target> -- -max_total_time=600
  ```
  *(On toolchains with `rustup` nightly + ASan installed, `cargo +nightly fuzz run <target>` works too. Note that `decode_raw` must be seeded with real encoded payloads — from an empty corpus it stalls at ~34 coverage points.)*
