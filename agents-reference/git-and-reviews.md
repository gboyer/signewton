# Git Worktrees, Branching & Review Logs

## Worktree & Branch Workflow

1. **Keep `main` clean:** Never edit files or commit directly on `main` in `<main-checkout>` by default.
2. **One worktree per branch:** Create every coding branch in a sibling worktree directory outside the repository (e.g., `../<repo>-wt/<branch-name>`, avoiding `.worktrees/` inside `<main-checkout>`):
   ```sh
   git worktree add -b <branch-name> ../<repo>-wt/<branch-name> main
   cd ../<repo>-wt/<branch-name>
   uv sync --locked
   ```
3. **Stage explicit paths only:** Always run `git add <path>...`; **never** run `git add -A`, `git add .`, or `git commit -a`. When Claude Code and Antigravity share a worktree, sweeping adds can accidentally commit the other agent's half-finished edits.
4. **Never touch someone else's uncommitted edits:** **Never** run `git stash` or modify/discard uncommitted work that isn't yours (in `<main-checkout>` or a shared worktree) to land a branch — stop and ask the user.
5. **Push worktree branches frequently:** Push new feature branches early (`git push -u origin <branch-name>`) and push frequently — even after every commit — as well as between sessions or handoffs, so work is backed up on GitHub if a local copy gets mangled.
6. **Parallel experiments:** Feel free to maintain multiple parallel worktrees under `../<repo>-wt/` and merge promising changes into an integration branch before proposing a `main` merge.

## Merging into `main` & Cleanup

**Approval rule (semver litmus test: *"would this be a last-point / patch release?"*):**
- **Patch-level changes (may fast-forward merge & push without asking):** bug fixes, internal speedups with no API or output change, test-only additions, and doc typos — after syncing `main`, passing all applicable checks, and confirming `<main-checkout>` is clean with no one else's uncommitted edits. Record the decision in the merge summary (`auto-merged as patch: <reason>`).
- **Beyond patch (ask before merging into `main`):** new features, API or wire-format changes, changes to **intended or documented behavior**, and workflow/process doc changes (such as `AGENTS.md` / `agents-reference/`), unless the user explicitly authorized auto-merging for the current session.
- **Tiebreak:** **If unsure, treat it as a feature and ask.**
- **Approving a merge into `main` covers `git push origin main`.** Pushing `origin/gh-pages` or force-pushing always requires explicit user approval.

Before merging (or asking to merge) into `main`:
1. **Sync `main` into your branch first:** Check `git fetch && git log ..main`. If `main` has advanced since you branched, rebase onto or merge `main` into your worktree branch before running final checks (prevents cross-branch breakage such as `experimental/smoke.py` breaking after files are moved or deleted).
2. Run the applicable verification checks (`agents-reference/testing.md`: `make check`, plus `make check-rust`, `make fuzz-smoke`, `make test-public` as needed).
3. Check if benchmarks (`agents-reference/benchmarking.md`), `docs/`, or `experimental/report/` / `gh-pages` (`agents-reference/reports-and-pages.md`) need updates.
4. Commit cleanly on your worktree branch; if the change is beyond patch-level (or unsure), ask the user for approval before merging into `main`.

When ready to land into `main` (patch-level change, or user-approved):
1. Merge the worktree's branch into `main` in `<main-checkout>` (prefer `git merge --ff-only <branch>` after rebasing onto `main` when history is clean).
2. **Rebuild `<main-checkout>` environments after Rust/PyO3 or dependency changes:** If the merged branch touched `rust/`, PyO3 signatures, or `pyproject.toml`/`uv.lock`, run `uv sync --locked --reinstall-package signewton-rs` in both `<main-checkout>` and `<main-checkout>/experimental` (and run `make check` on `main` if warranted) so `<main-checkout>` does not hold a stale extension (`INTERFACE_VERSION` mismatch) before pushing or generating reports.
3. Push `main` to GitHub: `git push origin main`.
4. If significant changes affect published docs/reports, regenerate and update `gh-pages` (`agents-reference/reports-and-pages.md`, with user approval for pushing `origin gh-pages`).
5. Clean up the merged worktree and branch (after saving anything needed from `.review-log.md`):
   ```sh
   git worktree remove ../<repo>-wt/<branch-name>
   git branch -d <branch-name>
   git worktree prune
   ```

---

## Per-Worktree Untracked Review Log (`.review-log.md`)

Each active feature worktree has an optional, **untracked** `.review-log.md` at the worktree root (`<worktree>/.review-log.md`). It is listed in `.gitignore` (which `hatchling` also honors). **Never force-add (`git add -f`) `.review-log.md`.**

### Purpose
Allows **Claude Code** and **Antigravity** (or multiple review/author sessions) to collaborate in the same worktree asynchronously by appending to and watching `.review-log.md` without polluting git history.

### Default Behavior & Scope Guardrails
- **Feature worktrees only:** Never create `.review-log.md` in `<main-checkout>` (`main`) — only in feature worktrees.
- **Reviewer (Claude Code or Antigravity):** Whenever the user asks an agent to review work in a feature worktree and file-editing tools are active, **append a structured review entry to `<worktree>/.review-log.md` by default** (and still give a concise summary in chat). In read-only or plan-mode turns where file edits are disabled, report findings in chat and explicitly note that `.review-log.md` was not modified.
- **Author / Watcher:** When working on a branch or notified of changes to `.review-log.md`, read the latest `Reviewer` entries, address items (or mark declined ones as `Won't fix: <reason>`), and append a short `Author` response entry referencing item numbers (`R1`, `R2`, …) and commit SHAs. Reviewers should not re-raise a `Won't fix` item unless there is new evidence.
- **Escalate tradeoffs to the user:** Use status `Needs User Decision` whenever review surfaces genuine API, product, or UX tradeoffs (rather than letting Reviewer and Author agents silently pick a side in an autonomous loop).
- **Self-contained reproductions:** For `[blocking]` findings, include an inline minimal repro command or parameters + seed directly in `.review-log.md` — never rely on ephemeral `/tmp/` or tool-local scratchpad paths that other sessions cannot access.

### Append Format
Always append via a grouped `{ printf ...; cat <<'REVIEW_END' ... REVIEW_END; } >> .review-log.md` block — never read-and-rewrite the whole file (which would clobber concurrent appends), and never put `$(date ...)` inside a quoted heredoc (which writes literal text) or leave the body unquoted (which executes backticked paths). Using `printf` for the header with a quoted `REVIEW_END` body safely expands the timestamp/branch/SHA while keeping all Markdown backticks literal. Append `+dirty` after `%s@%s` when reviewing uncommitted changes, and number items (`R1`, `R2`, …):

```sh
{
  printf '## [%s] Claude Code | Antigravity (Reviewer | Author) — %s@%s\n' \
    "$(date '+%Y-%m-%d %H:%M')" "$(git branch --show-current)" "$(git rev-parse --short HEAD)"
  cat <<'REVIEW_END'
- **Scope:** <files, commit range, or topic>
- **Status:** Approve | Request Changes | Needs User Decision | Notes | Addressed
- **Items:**
  - R1 `[blocking|suggestion|nit]` `path/to/file.rs:123` — <finding, inline repro if blocking, and concrete fix (or Author outcome: fixed in <sha> / Won't fix: <reason>)>
---
REVIEW_END
} >> .review-log.md
```

### Lifecycle
- Optionally mine `.review-log.md` for key decisions, edge cases caught, and verification notes when drafting commit messages or merge summaries.
- **`git worktree remove` deletes the gitignored `.review-log.md` silently without warning** — save anything you want from it *before* removing the worktree (or delete it manually once the branch is merged).
