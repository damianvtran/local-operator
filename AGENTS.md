# Working on local-operator

Notes for agents and humans changing this codebase. For rewrite goals see `docs/REWRITE.md`; for verification records see `docs/VERIFICATION.md`.

For bounded allocation, costly-evidence preflight, and review convergence, read `guide://delivery` (packaged at `local_operator/guides/delivery/GUIDE.md`).

## Internationalization

- **All user-facing copy is keyed.** Never hardcode user-facing English in code (only exceptions: technical IDs, commands, flags, paths, dev log lines, and model-facing prompts). Record file-level exemptions in `i18n/allowlist.toml` or inline `# i18n: ignore <reason>`.
- **Translate every language in [`i18n/languages.json`](i18n/languages.json) before shipping.** Translations must be idiomatic (using `i18n/glossary.md` and `i18n/style-guides/<locale>.md`), preserve placeholders/ICU/plural arms and RTL rules, and pass an **independent** auditor.
- **Batch routine PR deltas:** For ≤ ~30 new/changed keys, translate all target locales in **one** single `i18n-translator` pass and audit all changed locales in **one** independent `i18n-auditor` pass — never fan out 7–14 parallel subagents for small PRs. Split per-locale only for bulk migrations (> ~50 keys) or bootstrapping a new language.
- **Gates (fast vs. authoritative):**
  - Fast parity/ratchet: `python scripts/i18n/generate.py --check && python scripts/i18n/check.py` (fails on allowance growth vs. PR base, but **skips absent namespaces**).
  - Authoritative coverage: `tests/unit/i18n/test_language_manifest.py` (checks exact missing keys per `(locale, namespace)` against `i18n/coverage-allowance.json`; fails on unlisted missing keys, stale entries, or unknown pairs so the allowance only shrinks). Any reviewed allowance addition requires an `owner` and `payoff` (ticket or ISO date).
- **Generated & append-only artifacts:** Never hand-edit `local_operator/i18n/data/shipped.json`. `i18n/audit-history.json` is immutable — append new receipts only via `scripts/i18n/ledger.py append` to `i18n/audit-history/<locale>/<namespace>.json`; never edit or regenerate `i18n/ledger.json` or `i18n/ledger/*.json`.
- HOWTO: [`docs/I18N.md`](docs/I18N.md). Contract: [`docs/design/i18n.md`](docs/design/i18n.md).

## Environment

### Isolated tests & inner loop

Every test block must create its own `ISO=$(mktemp -d)` — an empty `HOME` resolves to `/` on Python 3.14, and `LOCAL_OPERATOR_CONFIG_DIR` alone does **not** redirect cache or agent-home roots. `env -i` also strips `LOP_*` (child runtime/adoption flags), ambient `AWS_*`, and macOS `XPC_FLAGS` (launchd exports `XPC_FLAGS=0x2`, which breaks child DNS resolution; use `env -u XPC_FLAGS` whenever not using `env -i`). If `REAL CONFIG CHANGED DURING THIS TEST RUN` ever appears, it is post-mortem — restore live config from backup and discard that run's results.

```sh
# Targeted inner-loop unit run (-n 0 avoids the heavy-job slot and xdist startup)
ISO=$(mktemp -d)
env -i HOME="$ISO" LOCAL_OPERATOR_CONFIG_DIR="$ISO/.local-operator" \
  PATH="$PATH" TERM=xterm-256color \
  .venv/bin/python -m pytest tests/unit/<path> -n 0 -q

# E2E stage (deselected by default via -m "not e2e"; must run -n0 for faulthandler watchdog)
ISO=$(mktemp -d)
env -i HOME="$ISO" LOCAL_OPERATOR_CONFIG_DIR="$ISO/.local-operator" \
  PATH="$PATH" TERM=xterm-256color \
  .venv/bin/python -m pytest tests/e2e -m e2e -n0 -q
```

- **Targeted vs. full suite:** A full local unit run takes 40–55+ min under fleet load (mostly `tests/unit/tui`) — never run it in the inner loop. Select PR tests with `make test-affected` (`scripts/affected_tests.py`) and record `## Targeted test evidence` on the PR; `.github/workflows/full-suite.yml` runs the matrix at the merge gate (`make merge-gate PR=<n>`) and hourly/nightly on `main` (`docs/ci-merge-gate.md`).
- **E2E invariants:** `tests/e2e` hangs rather than asserting on deadlocks (`python -m tests.e2e.watchdog` prints dumps); its macOS leg is mandatory (BSD `close()` blocks behind `flock()`), pty tests guard terminal input, and `tui-e2e` must not `need` unit `test` or `pip-audit`.
- **Worker cap & diagnostics:** Root `conftest.py` (`pytest_xdist_auto_num_workers`) caps `-n auto` to 2–8 using CPU share + memory budget (`min(2048, total/8)` MB reserve; `LOCAL_OPERATOR_AGENT_SHELL=1` stops agent `CI=1` from claiming all cores; `--dist worksteal` is in `addopts`). Override with `PYTEST_XDIST_AUTO_NUM_WORKERS=N`, `-n N`, or `-n0`; silence banner with `PYTEST_QUIET_WORKER_CAP=1`. Local stall reporting defaults to 900 s (`LOCAL_OPERATOR_LOCAL_STALL_SECONDS=0` silences it without disabling `LOCAL_OPERATOR_TEST_TIMEOUT_SECONDS=1|<sec>`; inspect dumps with `python -m tests.shard_stall_watchdog`).
- **Heavy-job slot & shell guards:** `bash` auto-acquires the heavy-job slot for multi-worker/directory pytest, `affected_tests.py --run/--evidence`, and JS/iOS builds; targeted file/node-id `pytest -n 0` does not. Check `lop services status` or `kill -0 <pid>` — never loop on `pgrep -f` (matches its own command line). `tools/search_guard.py` requires `-maxdepth` at unbounded/repo/store roots (`LOCAL_OPERATOR_ALLOW_UNBOUNDED_SEARCH=1`); `tools/query_budget.py` warns at 10 s and kills query walks at 60 s (`LOCAL_OPERATOR_ALLOW_SLOW_QUERY=1`).
- **CI shards:** Reproduce a shard with `python scripts/shard_tests.py --shard <I> --total 6 --out <file>` and run with `--cov` (LPT packing reshuffles files when tests are added; confirm attribution on clean `origin/main`). Fix ambient-env test failures by scrubbing variables in test fixtures, not local workarounds.

### Lint, format, type-check & `run_bounded.py`

```sh
make check-changed   # scripts/ci_scope.py --since <merge-base> --run (narrows lint & non-boot type-check)

# Whole-tree CI gates (ALWAYS python -m / uvx; NEVER .venv/bin/<tool> — stale shebangs exit 126)
.venv/bin/python -m flake8 .
uvx --from black==26.1.0 black --check .
uvx isort==5.13.2 --check .
.venv/bin/python scripts/run_bounded.py --contract=command-status --timeout 1800 -- .venv/bin/python -m pyright --pythonpath .venv/bin/python .

# Targeted type-check for touched files
.venv/bin/python scripts/run_bounded.py --contract=command-status --timeout 300 -- .venv/bin/python -m pyright --pythonpath .venv/bin/python <path>
```

- **Seven gated jobs are never** run by `make check-changed` (CI-only): `cli-sanity`, `filesystem-boundaries-windows`, `packaging-smoke`, `packaging-smoke-build`, `pip-audit`, `server-sanity`, and `source-import-314` (run `scripts/smoke_wheel.py --wheel <wheel>` manually when needed). `make check-changed` also keeps `test`/`tui-e2e` whole-tree due to unresolved static-graph references.
- `scripts/run_bounded.py` runs in a dedicated process group, reaps survivors, enforces a `NODE_OPTIONS=--max-old-space-size=6144` floor, and requires `--contract=command-status` on macOS (`cleanup-required` exits 125 without a census backend). `rc=124` means the bound fired (raise via `make type-check BOUND_TIMEOUT=<sec>`); `--start-by` exits 79 if missed.
- Do not narrow `black`/`isort` or pass `--profile black`. Editing `[tool.pyright] exclude` in `pyproject.toml` **replaces** defaults — always retain `"**/node_modules"`, `"**/__pycache__"`, `"**/.*"`.

### Worktrees, isolation & shared-clone hygiene

```sh
git worktree add -b feat/<name> ~/local-operator/.worktrees/<name> main
cd ~/local-operator/.worktrees/<name>
uv venv --python 3.12 .venv && uv pip install -e ".[all,dev]" --python .venv/bin/python
.venv/bin/python -c "import local_operator; print(local_operator.__file__)"   # MUST point to this worktree
```

- **Every worktree owns its own `.venv` — never symlink `.venv`.** Editable finders hardcode the parent checkout and silently run `main`. JS trees share primary dependencies (or APFS clone for sibling worktrees). Keep worktrees in `~/local-operator/.worktrees/<name>` and reclaim with `git worktree remove` after merge (`scripts/worktree_janitor.py` lists removable ones).
- **Never install packages outside a project:** Check `npm prefix` / `pnpm root` before installing; one-off JS tools need a scratch directory with `npm init -y`. Report stray `~/package.json` or `~/node_modules`; never delete unasked.
- **Direct `lop` isolation:** When launching `lop` in a rig, `cd "$ISO"` (prevents reading `~/.local-operator/mcp.json` as project config), set both `HOME` and `LOCAL_OPERATOR_CONFIG_DIR`, strip `LOP_*` and `XPC_FLAGS`, never use `os.environ.get("LOCAL_OPERATOR_CONFIG_DIR")` as a fixture fallback, and verify write sites don't default to `~/.local-operator`. Redirected `HOME != real_home()` suppresses POSIX desktop notifications and hashes `browser_bridge` supervisor labels (prefer `python -m local_operator.browser_bridge.daemon --port <port>` in tests). Terminate host processes so forked standby runtimes exit.
- **Shared git state:** `refs/stash` is clone-wide — never use bare `git stash push`/`pop`; use `git stash create` + `git stash store -m "<why>" <id>` and `git stash apply <id>` (tracked files only). To inspect repo state, fetch first and read committed refs (`git -C ~/local-operator show origin/main:<path>` or a private `refs/lo-read/pr<n>` deleted afterwards — never `FETCH_HEAD` or the shared working tree).

## Releasing the stable `lop` runtime

`.venv/bin/local-operator` runs the checkout; `~/.local/bin/lop` runs the immutable generation at `~/.local/share/lop/current/bin/lop` (`~/.local/share/lop/generations/<stamp>-<sha-or-version>/`). Never repoint `lop` at `.venv`.

### Policy & gates

- **No version bumps in feature PRs:** `pyproject.toml` stays at the last released version (`version-bump-guard` blocks even `--admin` via required `CI Gate` under the branch ruleset; inspect rulesets via `gh api repos/damianvtran/local-operator/rules/branches/main`, not `/protection`). Every PR body includes `Release: <patch|minor> — <one-line user impact>`. Merge when clean; one **release owner** cuts a combined release per ~60-min window.
- **Mechanical bump PRs:** A `chore(release)` PR touching only the `version =` line in `pyproject.toml` is a mechanical change — a release bump runs seven checks (`changes`, `version-bump-guard`, `ci-gate`, plus four `release-gate.yml` jobs: `Release invariants` and Python 3.12/3.13/3.14 wheel smoke). **Seven checks appear only when the bump** branch is named `release-next*` (`release-gate.yml` triggers on `release-next*`). **Expect seven checks on this PR** before running `make merge-gate PR=<n>` (`Merge gate (full suite)` skips unit suites on version-only diffs and is required even for `--admin`); read the seven-check list cleanly instead of spinning multi-agent review ceremonies on a 1-line version bump.
- **PyPI 30 GiB cap & slim wheels:** `publish.yml` slims wheels (`scripts/slim_wheel.py`, AST-verified), uploads the sdist to the GitHub Release only, and hard-depends on `keyagent-macos` (`macos-15`, Radient Dev ID) before `pypi-publish`. `scripts/check_dist_size.py --runway` warns at <60 days and fails release gates at <21 days (flag retention to the operator; agents never delete PyPI releases).

### Step-by-step release procedure

1. **Check the window lock (list + `--jq`, never `--search`):**
   ```sh
   gh pr list --state open --limit 500 --json number,title,headRefName,createdAt \
     --jq '.[] | select((.headRefName | startswith("release-next") or startswith("release/claim")) or (.title | startswith("chore(release)")))'
   ```
   If open, `send` the owner (pid in PR body) your PR #, merge SHA, and `Release:` line — do not start a second release. Tie-break by earliest `createdAt`; adopt a dead owner only when its pid is absent from `lop sessions` **and** `updatedAt` + last owner comment are >15 min old.
2. **Claim the lock & land the bump PR** in a throwaway worktree (`~/local-operator/.worktrees/release-next`, branch `release-next*`):
   - Push an empty commit `chore(release): claim release window` as a draft PR (`--assignee damianvtran`) listing your session pid, window checklist, and draft `## Public release notes`; announce via `send`.
   - Once window PRs merge, pick ONE bump (minor only if a single PR clears the step-function bar; else patch), update `pyproject.toml`, `git commit --amend -am 'chore(release): bump version to X.Y.Z'`, `git push --force-with-lease origin release-next`, retitle PR, and `gh pr ready`. If `main` moved, **merge** `origin/main` into the bump branch (never rebase). Confirm all seven checks pass, run `make merge-gate PR=<n>`, and merge.
3. **Verify exact target & cut the GitHub Release** (never pre-create a bare tag — `publish.yml` triggers on release creation):
   ```sh
   git -C ~/local-operator fetch --tags origin main
   git -C ~/local-operator rev-parse origin/main   # copy literal merge-commit SHA (never bump-branch HEAD)
   git -C ~/local-operator log --oneline <last-tag>..<SHA>   # plain log; NEVER --merges (drops squashes)
   git -C ~/local-operator diff <last-tag>..<SHA> -- pyproject.toml   # only version = changed
   git -C ~/local-operator show origin/main:scripts/fast_gate_check.py | python3 - --local \
     --event release-check --release-check --repo damianvtran/local-operator --sha <SHA>
   gh release create vX.Y.Z --target <SHA> \
     --title 'X.Y.Z: <theme>' --notes-file "${LOCAL_OPERATOR_SCRATCHPAD:-/tmp}/lop-release-X.Y.Z-notes.md"
   ```
   Before cutting: verify every listed PR is in `<SHA>` (`git merge-base --is-ancestor <merge-sha> <SHA>`, falling back to PR-number match in `git log` if rewritten), and run `python scripts/i18n/generate.py --check && python scripts/i18n/check.py` (Python 3.12 + Node 24) in a clean worktree at `<SHA>`. Watch `publish.yml` to green and confirm the published release body matches `--notes-file`.
4. **Install & verify (REQUIRED — release is incomplete until verified):**
   `lop-update` has **no remote check** (it only refuses strict version downgrades unless `lop update --from-snapshot <ref> --allow-downgrade`), so advance and compare local `main` first:
   ```sh
   git -C ~/local-operator fetch origin
   git -C ~/local-operator update-ref refs/heads/main origin/main   # or merge --ff-only if main is checked out
   git -C ~/local-operator rev-parse --short main && git -C ~/local-operator rev-parse --short origin/main
   lop-update
   readlink ~/.local/share/lop/current
   cat "$(readlink ~/.local/share/lop/current)/tools/local-operator/.lop-source"
   cd /tmp && ~/.local/bin/lop --version && ~/.local/bin/lop update --check
   ```
   - On POSIX uv-tool hosts, `lop-update` installs an immutable generation and flips `current` atomically (no fleet drain; `update.keep_generations` prunes old builds). Mutable/in-place installs must wait until no session is `busy`.
   - **Dirty root checkout:** `lop-update` requires `-d "$REPO/.git"` (rejects worktrees via `LOCAL_OPERATOR_REPO`). Create a detached worktree `~/local-operator/.worktrees/lop-update-<suffix>` at `<SHA>`, `cd` into it, and run `~/.local/share/lop/current/bin/lop update --from-snapshot <SHA>` (pass a SHA/ref, **never** a directory path). Clone fallback: `~/local-operator/.worktrees/lop-update-clone-<suffix>`, advance its local `main`, and run `LOCAL_OPERATOR_REPO=<clone> lop-update`.
   - **Mesh peer owners:** Run steps 1–3 on the peer, delegate step 4 to a session on the head device (`sessions op=spawn peer=<head>` or `send peer=<head> session=<id>`), and report the head device's verified values.
5. **Cleanup & announce:** Remove `~/local-operator/.worktrees/release-next` and (only **after** step 4 verifies) the exact dirty-root worktree/clone you created; report — never delete — any other leftover `lop-update-clone-*`/`lop-release-*` directories. Post tag, release URL, `.lop-source`, and verified `lop --version` on every PR in the window and `send` contributors.

## Public release notes

Contract: [`.github/RELEASE_NOTES_TEMPLATE.md`](.github/RELEASE_NOTES_TEMPLATE.md) (desktop update cards render the GitHub Release body directly). Both the claim/bump PR's `## Public release notes` section (use `"Draft — contents not yet determined"` while claiming) and `--notes-file` must match verbatim, with the template's authoring instructions and checklist stripped from the published file.

- **What belongs:**
  - Short theme headline and 1–2 plain-language sentences describing user benefit.
  - Only nonempty `## New`, `## Fixed`, `## Improved` sections (never Major/Minor labels), accounting for every merged PR in the tagged window from its `Release:` line (missing lines must be added to the source PR before release).
  - Honest wording for internal-only (`"Internal maintenance only; no user-visible changes."`) or version-only (`"Version metadata only; no functional changes."`) windows, plus real user-facing limitations (e.g., companion app updates separately).
  - Standard install/upgrade blurb (including slimmed PyPI wheel / GitHub Release sdist note) and exact compare URL `.../<previous-tag>...<this-tag>`.
- **What never belongs** (keep in separate PR comments instead):
  - Agent/QA/design round narratives, CI counts, reviewer names, candidate/merge SHAs, branch names, residual-red classifications, internal IDs (PR/ticket/session/finding numbers), invented features/speedups, or claims that running sessions already upgraded.
- **Verification:** Complete the template's prepublish checklist in the release PR, compare the PR section and `--notes-file` side by side, and after publishing read `/repos/damianvtran/local-operator/releases/tags/<this-tag>` to confirm the live body matches.

## Releasing the browser extension to the Chrome Web Store

Separate track from the runtime, driven by two `workflow_dispatch` workflows using protected `chrome-web-store` / `chrome-web-store-production` environments (no local API credentials). **Bump `extension/manifest.json` and `extension/package.json` in the same PR that changes extension behavior** so every version pins one tree.

1. **Stage for review:**
   ```sh
   gh workflow run chrome-web-store.yml -R damianvtran/local-operator \
     --ref main -f ref=<origin/main sha> -f version=<manifest version>
   ```
   Builds, validates zip, and uploads with `STAGED_PUBLISH` (`PENDING_REVIEW`). Further uploads fail non-destructively with `HTTP 400 FAILED_PRECONDITION / NOT_UPDATEABLE`. **Never cancel a pending review** (forfeits queue position; `debugger` permission triggers multi-day manual review).
2. **Check status (read-only):** Inspect the hourly/manual `chrome-web-store-status.yml` artifact `chrome-web-store-status.json` (`submitted.state`, `expected_version_staged_at_full`); rejection reasons appear only in the CWS dashboard/email.
3. **Promote once `STAGED` at 100%:**
   ```sh
   gh workflow run chrome-web-store-promote.yml -R damianvtran/local-operator \
     --ref main -f version=<approved version>
   ```
   Skips build, verifies `STAGED` at 100% for `<version>`, publishes, and polls until `PUBLISHED`.
4. **Hard constraints & recordkeeping:**
   - Keep `PROTO_VERSION = 1` (bumping breaks store builds with 4001) and **never add fields to `Hello`** (`extra="forbid"` breaks older daemons); use additive `HelloAck` fields and daemon→extension events (absent `role` = driver; older builds ignore standby `role` frames and keep tab debugger banners).
   - `extension/manifest.dev.json` merges a public RSA `key` into local `node build.mjs` builds (never `--zip`/store builds) for a stable unpacked ID (`ijokelchmpajpdekmanpbhnnccbpoopl`). It is an identity, not a credential — **never auto-trust** it (still requires 6-digit pairing via `lop browser pair`). Manage multi-install pairing via `lop browser pair --list` / `--revoke` / `drive`.
   - Record every submit/promote on the PR (workflow run URL, exact API response, version, source commit) and update `docs/store/release-record.md` only once live on the public listing or after a successful publish call.

## Running commands and background processes

### Launching `lop` from an agent shell
- **Never launch an interactive TUI/CLI** (`lop`, `lop --resume <id>`, `--tui`) from an agent shell — `local_operator/agent_shell.py` refuses it for every agent shell, delegating or not.
- **Delegate with `task`, not `lop exec`.** Role (not nesting depth) decides who holds `task`; `wake` is pruned from every child session. `lop exec` is allowed only when the session holds `task` (`LOCAL_OPERATOR_AGENT_MAY_DELEGATE=1` from `ToolContext.may_delegate`; cleared to `""` on inherited env without `task`; omitted otherwise) and the operator explicitly asked for parallel/long-lived sessions. Poll running jobs with `lop exec --status <JOB_ID>`.
- **Origin stamping (`docs/EXEC.md`):** Agent-shell `exec` runs write `origin.json = resume.ORIGIN_AGENT_SHELL` in `session_factory._prepare` (excluded from `/resume`, desktop sidebar, and phone list; visible in `lop sessions`; resume via `lop exec --resume <id>`; never re-stamped on resume).
- **Opt-in visible workstreams:** Pass `lop exec --workstream` only when the operator asked for visible parallel workstreams (`resume.ORIGIN_AGENT_WORKSTREAM` in `USER_ORIGINS`, carries `opened_by`, written once at creation, does not imply `--control`).
- **Daemons strip markers:** `lop serve` (`cli.serve_command`) calls `agent_shell.drop_agent_shell_marker_from_environ` and drops `LOCAL_OPERATOR_ALLOW_NESTED_SESSION` at startup so daemon-minted operator chats stay visible (scope: serve only).
- **Harnesses and notifications:** Scripts spawning the real CLI must pass `agent_shell.harness_child_env()` (`LOCAL_OPERATOR_ALLOW_NESTED_SESSION=1` + `LOCAL_OPERATOR_NO_NOTIFICATIONS=1` / `tui.notify.ENV_DISABLE`) with isolated `HOME` + `LOCAL_OPERATOR_CONFIG_DIR`. In-process rigs call `tui.notify.suppress_notifications_for_process()`. Tests verifying notifications under mock/test hosting opt in via `tests/notification_opt_in.notification_path_opt_in` (`session.model_selection.ENV_ALLOW_TEST_HOSTING_NOTIFY`).

### Resource guards and process-group reaping
- **All memory guards key on owned footprint** (`ri_phys_footprint` on macOS, `Pss` on Linux), never `ps` RSS alone:
  - **Per-command (`memory_guard.Guard`):** Polls PG members without forking (`proc_listpids(PROC_PGRP_ONLY)` / `/proc`), charges `max(rss, footprint)`, warns at 80%, and kills the whole PG at the hard limit (`MEMORY LIMIT EXCEEDED`; raise via `memory_mb` or `bash.memory.limit_mb`). Size retries from the reported footprint rather than re-running blindly.
  - **Machine-wide (`session.runtime.machine_memory`):** Wake supervisor runs every minute; at 85% RAM it ends the single largest non-runtime descendant fragment under this config root and notifies/spools the owning session.
  - **Per-runtime (`session.runtime.runtime_memory`):** If a non-`kind=tui` runtime exceeds `session.runtime_memory.limit_mb` (default 8192 MiB, min 1024; toggle `session.runtime_memory.enabled`) for 3 passes over ≥120 s, the supervisor marks an involuntary stop, makes wakes/monitors dormant, SIGTERMs, and SIGKILLs after 30 s. Stop a busy runaway with `lop stop --force` or `sessions(op='stop', force=true)` — never bare `kill`.
- **Own your process group and reap every rig:** `timeout` bounds time, not memory. Cap custom runners (Node `--max-old-space-size`, worker caps), launch them in their own PG (`start_new_session=True`), and reap the exact PG/PID on exit — never leave runaway processes.
- **Detached runners (`scripts/run_bounded.py`, `docs/design/process-memory-guard.md`):** `bash` `memory_mb` does not cover `start_new_session=True` children. `run_bounded.py` guards its own child PG via inherited `LOCAL_OPERATOR_RESOLVED_MEMORY_MB` (default and `--contract=command-status`; exit 137 = `memory-policy`, 124 = timeout; verify `[run_bounded] memory budget …`). Under `env -i`, capture and pass `--memory-mb "$MEMORY_MB"` explicitly (cannot widen or disable a positive inherited budget).

### Branch-moving commands and status reads
- **One target, one invocation:** Issue `git push`, `git update-ref`, `git tag -f`, `gh pr merge`, and `gh release create` with one literal target (PR #, ref, SHA, or tag) — never in loops, batches, or `$(...)`/`$VAR` substitutions. Freeze the value in one command, inspect it, run the mutating command with the literal, and read back the resulting state.
- **Status reads name the ref:** Report PR, branch, or deploy state from a committed ref (`git show origin/main:<path>`, `gh`/API, or a worktree cut from `origin/main`), never a working checkout. Always name the ref and commit SHA (`origin/main @ <sha>`), check staleness via `git fetch` + `git rev-list --count HEAD..origin/main` (not `git status`), and if a claim came from a checkout, re-derive from the ref and state the correction explicitly.

## Review, merging, and versioning

### Two merge tiers and PR etiquette
- **Ruleset:** `main` requires 1 approving review (`required_approving_review_count: 1`, plus +1 for unattributed Copilot PRs); `.github/CODEOWNERS` is empty. Admin role bypasses `always`; write collaborators bypass `pull_request` only — verify live via `gh api repos/<owner>/<repo>/rulesets/<id>`.
- **Tier 1 (owner's PR, acting under the owner's account):** A clean, fresh, independent agent review plus green required CI is sufficient approval. GitHub forbids self-approval (`422`) and PR comments do not increment the review counter, so try a normal merge first; if refused solely for missing human approval, merge with `gh pr merge --admin` and **disclose plainly** on the PR (and release notes if shipped) that no human clicked approve and merge completed on the agent-review path because an account cannot approve its own PR. Never approve your own work, and never describe `--admin` as bypassing a broken control.
- **Tier 2 (outside contributor's PR):** Requires **both** a human collaborator approval **and** a clean independent agent review. **Never** use `--admin` on a Tier 2 PR.
- **No reviewers or `@`-tags:** In `damianvtran/local-operator`, open PRs **non-draft** (reserve draft for release-claim locks or intentionally paused stacks) and **never** add reviewers (`gh pr edit --add-reviewer`) or `@`-tag humans unless the operator explicitly asks on that PR.

### Required CI and 2-wave review discipline (`guide://delivery`)
- **Required checks (`docs/ci-merge-gate.md`):** Ruleset requires `CI Gate` (check the `changes` job summary — skipped ≠ tested) and `Merge gate (full suite)` (`full-suite.yml`, triggered by `labeled` once rounds are clean and head is final; arm via `ready-to-merge` or `make merge-gate PR=<n>`, taking `RERUN-FAILED` on unchanged red heads or `FRESH` on new heads / `MERGE_GATE_FRESH=1`). Never parse sharded `gh pr checks` rows with `awk '$2=="fail"'` (status sits in a later tab field — grep whole lines for `fail`/`pending` or use `--json`), and never gate a required workflow job on label name via `if:` (GitHub counts `skipped` as passing).
- **Skip multi-agent ceremonies on non-material PRs:** Mechanical edits (`chore(release)` version bumps, doc/comment typos, mechanical rebases) rely on deterministic CI and invariant checks instead of multi-agent review waves.
- **Wave 1 (thorough scoped pass):** Run consolidated `reviewer` (code diff + independent real-path QA) and, only when user-visible UI/UX changes, consolidated `designer` (visual craft + end-to-end UX) concurrently on one pushed head. Judge against the task's acceptance criteria; pre-existing or out-of-scope issues do not gate. Batch all findings and CI fixes into one remediation commit. **Clean rounds are terminal — never post an empty remediation comment.**
- **Wave 2 (focused delta verification):** Scope round N+1 to `<prev-head>..<head>`: run the same probe against `<prev-head>`, confirm added regression guards actually catch the defect, and assert painted output for UI changes. Skip streams whose surface did not move (backend/test-only fixes keep clean `designer` rounds valid). Defer remaining minors/nits rather than opening Wave 3+ unless a genuine BLOCKER remains.
- **SHA freshness and narrow proofs:** Terminal approval binds to a SHA; any subsequent product/test commit requires a fresh delta check. Two proofs preserve freshness without a new numbered round:
  - **Rebase/merge of `main`:** Run `python scripts/rebase_proof.py <old-head> <new-head> --base origin/main` and post `### Rebase proof`. `MECHANICAL` (exit 0) keeps code + QA fresh (green CI still guards cross-file breaks); `CONVERGENCE REVIEW NEEDED` (exit 1) triggers one delta convergence round.
  - The second exception is a **harness-only delta** (motivated by PR #156 (local-operator-mobile)): after a clean round on head `R`, run `python scripts/harness_delta_proof.py R H` (exit 0 requires every changed path under `.github/harness-paths` `harness:` globs; `tests/` is product in that manifest, never harness) and settle at the merge gate with one independent `### Harness delta check — R..H` checking for gate weakening or release/secret/signing impact (full details in `guide://delivery`).

### Versioning and security advisories
- **Versioning by materiality, not commit type:** The release owner chooses one bump per release window; PRs declare `Release: <patch|minor> — <impact>` in the PR body and never edit `pyproject.toml`.
  - **Patch (default):** Bug fixes, perf/reliability tuning, refactors, docs, and small `feat:` commits (even many bundled in one window). When in doubt, patch.
  - **Minor:** A material step-function capability nameable in the release title (`X.Y.0: <new thing>`, e.g., browser extension, mobile relay, P2P messaging).
  - **Major:** Only on explicit operator request.
- **Security advisories:** Read `docs/security-advisory-runbook.md` first and follow its phases in order — fix rides a normal release window (handler never bumps `pyproject.toml`), publish only after PyPI serves that version, request a CVE immediately, verify propagation (`GitHub Advisory Database`, `OSV`, `PyPI`, `pip-audit`, or record +3d/+14d follow-ups and PYSEC/Snyk escalation), and update `SECURITY.md`'s "Past advisories" table.

## macOS login items

- macOS Background Task Management (BTM) attributes LaunchAgents by the plist's `Program` key (not `ProgramArguments[0]`, `Label`, or filename); ordinary child processes create no BTM items.
- Every plist targets the CI-signed launcher (`packaging/macos/lop-launcher/launcher.c` → `~/.local/share/lop/bin/Local Operator.lopruntime`; `LOP_LAUNCHER_TARGET` for per-episode `com.local-operator.episode.<id>` jobs).
- `update.daemon_program()` selects the launcher only when `codesign` verifies team `SHA2U6KT7V` **and** exact leaf `Developer ID Application: Radient Inc. (SHA2U6KT7V)` (`procname.SIGNING_AUTHORITY` — team ID alone would match the retired personal cert), falling back to the `python3` shim otherwise.
- Only the Radient Inc. organization identity signs Local Operator code; CI asserts `procname.SIGNING_AUTHORITY` and local runtime signing refuses any other leaf.
- Never run `sfltool` (triggers an admin/Touch ID prompt); inspect BTM via `log show` filtering `BackgroundTaskManagementAgent` `"Posting advisory"` lines.
- Tests and rigs must never write to real `~/Library/LaunchAgents` (isolate `HOME`). Linux (systemd) has no BTM equivalent; Windows Authenticode launcher is deferred.

## Visual validation

Passing unit tests never prove layout, spacing, or animation look right — inspect rendered frames before claiming a UI change works (mobile relay UI: `docs/design/mobile-relay-guidelines.md`). When the desktop app advertises the `console` tool (`guide://console`, `docs/CONSOLE.md`), capture from the live console first (isolate `HOME`/config first; verify `rendered: "displayed"` vs `"offscreen"` and actual grid size). Otherwise, or for hand-constructed widget states, capture via Textual:

### Textual capture recipe (`run_test` + `save_capture` / `save_screenshot`)
- **Reuse existing shot scripts first** (`scripts/visual_gallery.py --list`; calibration in `docs/VISUAL_CAPTURE.md`): `scripts/ask_shot.py`, `scripts/approval_shot.py [focus]`, `scripts/ask_user_repro.py <out> 150x40 [ROW] [reveal]`, `scripts/ask_long_shot.py <out> 150x40 [ROW] [reveal]`, invoked as:
  ```sh
  env -u NO_COLOR TERM=xterm-256color .venv/bin/python scripts/ask_shot.py out.svg 100x30
  ```
- **Drive the real `OperatorApp`, never CSS-less test hosts:** Lightweight unit-test hosts (`_PanelHost` in `test_usage_panel.py`, `_PickerHost` in `test_session_picker.py`) omit `CSS_PATH` and **do not load `local_operator.tcss`**, so stylesheet changes never appear on them.
- **Isolate before importing and prefer `save_capture`:** Call `scripts.visual_capture.isolate_capture()` **before** importing app modules (isolates `HOME`, config, caches, and notifications; call `app._set_approve_all(False)` for approval gates so local `tool_approval_mode=auto` cannot hide prompts). Use `save_capture(app, path)` (faithful 8×17px cells, system monospace, `.geometry.json`); `app.save_screenshot(path)` stays for compatibility only (default Rich geometry is not faithful visual evidence):
  ```python
  import asyncio, sys
  sys.path.insert(0, "/path/to/local-operator")
  from scripts.visual_capture import isolate_capture, save_capture
  isolate_capture()  # BEFORE app imports
  from tests.unit.tui.test_app_pilot import FakeSession, _factory
  from local_operator.tui.app import OperatorApp

  async def main() -> None:
      app = OperatorApp(lambda: _factory(FakeSession()))
      async with app.run_test(size=(100, 30)) as pilot:
          await pilot.pause()  # drive state, keys, or push screen, then pause again
          save_capture(app, sys.argv[1])  # compat fallback: app.save_screenshot(sys.argv[1])

  asyncio.run(main())
  ```

### Rasterising, before/after, geometry, and browser surfaces
- **SVG → PNG:** Run `rsvg-convert "${LOCAL_OPERATOR_SCRATCHPAD:-/tmp}/before.svg" -o "${LOCAL_OPERATOR_SCRATCHPAD:-/tmp}/before.png"`. Keep one rasteriser across the before/after pair (`sips` is also headless-safe; never mix tools). **Never** use `qlmanage` (registers a foreground LaunchServices app and flashes Dock tiles) or `open` for agent evidence.
- **Always capture before AND after (shared-checkout git safety):** Capture `before.svg` before editing. In a shared checkout, never run whole-tree git commands (`git stash`, `git checkout --`, `restore`, `reset --hard`, `clean`, `git add -A`, `git commit -a`, or mutating `git fsck --lost-found`); `refs/stash` is repo-global — stage explicit pathspecs and undo mistakes via targeted reverse edits. For a post-edit before-frame, use a detached worktree:
  ```sh
  git worktree add --detach .worktrees/lo-before HEAD
  trap 'git worktree remove --force .worktrees/lo-before' EXIT
  ln -s ~/local-operator/.venv .worktrees/lo-before/.venv  # safe ONLY in this immediate throwaway tree
  ```
- **Verify geometry and animations:** Inspect `widget.size` (content box) vs `widget.styles.height` (border-box — pinned heights must include padding), `app.screen.virtual_size == app.screen.size` (screen must never scroll), `app.screen.show_vertical_scrollbar` (2-cell width loss), and `render_lines_for_test()` on `UsagePanel`/`SessionPickerScreen`. For animations/settling, save consecutive frames across `await pilot.pause()` to confirm zero post-paint reflow. Opt-in SVG goldens (`tests/unit/tui/__snapshots__`, `LO_RUN_SNAPSHOTS=1`, `--snapshot-update`) are local aids only, never CI or visual review substitutes.
- **Browser surfaces (native `browser` tool only for ordinary work):** Drive the paired browser through the native `browser` tool (`guide://browser`, never steal focus; `open -g -a "Google Chrome"` only wakes the paired browser). Reserve headless Chrome (`--headless=new`, unique `--user-data-dir`, `--remote-debugging-port=0` waiting for `$profile/DevToolsActivePort`, `--use-mock-keychain --password-store=basic`, CDP `Extensions.loadUnpacked` — `--load-extension` is silently ignored, verify `chrome.runtime.id` — and `Emulation.setDeviceMetricsOverride` — `--window-size` clamps ≥500w/−87h — own PG + profile-scoped reap asserting 0 survivors, short `/tmp` `TMPDIR` for 108-byte socket limit) strictly for unloaded `extension/dist` testing or `scripts/e2e/node_browser_harness.py --harness --storybook-dir <storybook-static>`. Never pair headful before with headless after.
- **Evidence goes on the PR, never into the repository:** Never commit SVGs/PNGs, logs, `bench/`, `docs/evidence/`, or `docs/assets/pr-*` to product branches (keep reusable rigs in `scripts/`/`scripts/repro/`, fixtures in `tests/fixtures/`). Upload/link images on the PR (`gh pr comment --body-file` posts Markdown only, not uploads), push to a never-merged testing branch, or note explicitly when an attachment is local-only.

## Timing, flakes, and performance assertions

- **Wait on the event, never on the clock:** No hard-coded elapsed bounds or fixed `asyncio.sleep(...)` waits in unit tests. Subscribe to publications via `ChangeSignal` + `wait_for` (`tests/unit/harness/test_comms.py`; watch the sources you need and `close()` in `finally:` — an unwatched `ChangeSignal()` stalls until `DEADLOCK_GUARD_S`), or bound in-process coroutines by loop turns (`MAX_PUMP_TURNS`). Deadlines are deadlock backstops, not assertions:
  ```python
  signal = ChangeSignal().watch_comms(comms).watch_session(parent)
  try:
      await wait_for(lambda: comms.session_dir_of(job_id) is not None, signal=signal)
  finally:
      signal.close()
  ```
- **Use injected fake clocks:** Test retry, timeout, backoff, and expiry behaviour with an injected fake clock rather than sleeping on wall time.
- **Prefer a structural invariant to a numeric wall-clock threshold:** Assert thread identity (`threading.get_ident()` != loop thread, e.g. `test_store_maintenance_callbacks_run_off_the_event_loop_thread`), call counts, timer identity, or structural spies (`tests/unit/session/test_launch_subagent.py`) whenever a structural fact expresses the property.
- **Measure CPU, not wall time — catastrophe ceilings only:** When a numeric bound is unavoidable, measure `time.thread_time()` (`LoopCpuProbe` in `tests/unit/tools/test_loop_liveness.py` records CPU only; `StallRecorder` in `tests/unit/test_tui_responsiveness.py` records CPU + wall). Because CPU time ignores blocking `time.sleep`, keep a wall-clock **catastrophe ceiling only** (seconds, not ms) where blocking sleeps matter.
- **Calibrate ceilings from CI, never from your laptop:** Derive any numeric ceiling from multiple CI runs, leave real headroom, and record the dataset and margin in the docstring. When a green tree trips a bound, reproduce and check `main` before raising it; whenever you widen a ceiling, document the regression class you stopped catching.
- **Prove tests and instruments can fail:**
  - Verify pytest's summary count (`N passed`), not exit 0 alone: in-process `main()` calling `os.execv` can stop pytest mid-run with exit 0 (guard self-re-exec via `procname.is_own_launch()`), and pipes like `| tail` mask exit codes.
  - Mutate or revert the fix to watch the guard fail, verify refusal/error paths still refuse where required, and push known-positive + known-negative canaries through custom probes/harnesses (watch for dead instruments, self-curing fixtures, and `screen.render_line(y)` outside a paint cycle).
  - Quote the query/basis beside every metric (e.g. `/System/Volumes/Data` not `/`; PyPI simple index not JSON API — index flips are non-atomic, expect one retry on `unsatisfiable`), sample well below the signal period, report ranges/percentiles (`p50`/`max`), distinguish `nodata`/tri-state `null` from pass/`false`, and withdraw (never defer) disproved findings.
- **Deadlocks:** There is no `pytest-timeout` in this suite (CI `test` job ceiling is `timeout-minutes: 25`). C-level/GIL deadlocks defeat Python probes and thread watchdogs; guard hangs with `tests/e2e/watchdog.py` (`faulthandler.dump_traceback_later` + `SIGALRM`, run in `tui-e2e` rather than under `-n auto`).

## Codebase conventions

### TUI conventions
- **Do not shadow Textual `Widget` APIs** (`query`, `visible`, `render`, `_render`) — use `visible_rows`, `filter_query`, `_card_text`.
- **Overlays float without disturbing layout:** Keep `overflow: hidden` on `Screen` so `toast`-layer cards cannot introduce a scrollbar, and call `event.stop()` in mouse handlers so one gesture does not move both card and transcript.
- **Wrapping vs clamping:** Overlay pickers (`model_picker.move`, `command_picker.move`) wrap on arrows and clamp on wheel/page. **Full-page** lists clamp arrows too: `/settings` (`SettingsView.action_move`), `/project show` (list cursor + board/timeline canvases; Home/End = cursor ends or canvas corners), and `session_picker._move_to`. Closed on-screen tab/pane sets (`←→`) always cycle.
- **One gesture owns the viewport:** Wheel and scrollbar move the viewport without moving the cursor; cursor keys scroll the cursor into view, and any key acting on an off-screen cursor must reveal-then-act on the first press.
- **Wheel-scroll traps:** Textual stops wheel events on `ScrollableContainer` while scrollable (widget `on_mouse_scroll_*` fires only at bounds/outside). Accumulate from `scroll_target_y` with `immediate=True` (never `scroll_relative`) and step by live `app.scroll_sensitivity_y`.
- **Rows and comments:** Welcome splash rests on the input card, so animated content must reserve its row even when empty. Comments explain *why* and constraints, not *what* the code does.

### Adding a configuration key
Every new config key must be registered in `local_operator/settings_io.py` (drives `/settings`, `lop config edit`/`list`) in the same change:
1. Add a `Setting` to `SETTINGS` inside a declared `Section` in `SECTIONS` with an honest uniform `Scope` (split sections if scopes differ).
2. Define a real module-level default constant beside the reader and map it in `_consumer_defaults()` in `tests/unit/test_settings_io.py`.
3. Spell `path=` deliberately: nested tuples (`("fork", "mode")`), except top-level literal dotted `display.*` keys read by `tui/settings.py`.
- `test_every_default_matches_its_consumer` enforces this by name; reserve `_NO_SINGLE_VALUE_CONSUMER` strictly for unset-means-inherit free-text keys, never to skip wiring.

### The ask queue
- `ask` is **non-blocking by default** (returns a receipt immediately; answers and timeout notices arrive as later turns; semantics in `docs/design/ask-nonblocking.md`). Blocking escape hatch: `LOP_ASK_NONBLOCKING=0` (`0`/`false`/`no`/`off`).
- `local_operator/asks/policy.py` (`enabled()`) is the single policy reader — select arms in tests via monkeypatch or env before import, never by adding a second read.
- **Dual token ledgers:** `scripts/bench_context_budget.py` measures the `ask` description + `system.md` paragraph, while `tests/unit/tools/test_tool_docs.py` (`MEASURED_TOKENS`) measures `tool://ask` verbatim. Re-measure both on both arms whenever editing either copy.
- Visual fixtures: `scripts/ask_queue_shot.py` (`bar`, `bar3`, `list`, `card`, `card-timeout`, `response`, `timeout`) and `scripts/mobile_asks_capture.py`.

### Credentials and secret store
- **Authority docs:** `guide://credentials` (`local_operator/guides/credentials/GUIDE.md`), `docs/design/secret-store.md`, and redaction policy `docs/security/redaction-policy.md` (owner `@damianvtran` — read before changing shapes or masking surfaces). Never describe the store as a "vault".
- **Keep four credential classes distinct:** provider API keys (encrypted store, reserved namespace), session credentials (`VariableStore._credentials`, memory-only, `bash`-injected), ordinary variables (denylist-filtered), and encrypted long-term secrets (`local_operator/secrets/`, accessed via `lop secret get` / eval library).
- **Plaintext `credentials.env` is retired and `local_operator/credentials.py` is deleted** (AST-enforced by `tests/unit/secrets/test_provider_namespace.py` and `test_no_reader_resolves_the_plaintext_file.py`). Only `secrets/legacy_env.py`'s `read_credentials` remains for `lop secret migrate-env` (must never create the file; returns `SecretStr`).
- **Reserved provider namespace (`LOP_PROVIDER_<ENV_KEY>`, `role="provider"`):** Derive via `provider_secret_name(env_key)`. Enforced on both read and write (agent ops refuse it). Resolution order: store row → `os.environ` via lazy `provider_env_key` / `provider_secret_value` in `providers/registry.py`.
- **Agent uses secrets it cannot read:** No surface returns secret values to the model/transcript (`secret` retrieve returns a receipt; eval passes bytes to the worker only; `eval_worker._scrub_secrets` inspects `sys.modules` for `local_operator.secrets.runtime` without importing crypto).
- **Three redaction sinks:** `redact_tool_result` (finished results), `_redact_tool_text` (pre-result UIs), `_PipeRedactor` (live streams, suffix-buffered). Register values in `VariableStore` (awaiting broker ack) before emitting output; build stream filters from `_stream_redaction_values` (never `credential_env()` alone) and fail closed while still draining pipes.

### QwenCloud console ticket
- User workflow: `guide://qwencloud` (`local_operator/guides/qwencloud/GUIDE.md`). Stores full-account `login_qwencloud_ticket` browser cookie for personal Token Plan `/usage` (value in `lop secret` as `QWENCLOUD_CONSOLE_TICKET`; metadata in `~/.local-operator/auth.db`; not a vault — state residual risk plainly).
- **CLI (stdin-only, never argv, no `get` verb; `status` uses retrieval-free `describe`):**
  ```sh
  printf %s '<TICKET>' | lop qwencloud-ticket set
  lop qwencloud-ticket status | rm | migrate
  ```
- **Validation & cache:** `set` rejects control/non-latin-1 chars, caps length at 4096, and requires metadata dir ≤ `0700` (`SecretStore._open` enforces its own mode). Ticket is excluded from usage cache keys, so `set`/`rm` call `_invalidate_cached_usage` explicitly (press `r` in `/usage` to force refresh).
- **Namespaced, not registered:** Stored under provider id `qwencloud-console` (absent from `PROVIDER_REGISTRY`) with `secret_name`, never `data["key"]` (legacy `data["ticket"]` stays readable), so it never satisfies `has_any_credential`/`is_usable` for chat traffic. It *augments* an `alibaba-token-plan` credential — without one, `/usage` shows nothing and `status` warns. Expiry returns HTTP 200 with `data.errorCode == "BailianGateway.Login.NotLogined"` and silently drops the 7-day window.
- **Consistency states:** Surface every state explicitly — metadata orphan (`status` warns, `/usage` prompts `set`), secret orphan (`rm` clears even without a row), locked store (`TicketStoreLocked` catching `BrokerDenied`/`BrokerLocked` → `lop secret unlock`), unreadable store (`TicketStoreUnreadable`, `include_disabled=True`; `rm` re-reads and exits non-zero if deletion cannot be proven).
- **Revocation, migration, and updates:** `rm` does not sign out the server session (state this on success). `migrate` writes secret → confirms via `describe` → strips `ticket` from row (preserving `captured_at`/`project_id`) → `VACUUM` + `PRAGMA wal_checkpoint(TRUNCATE)` (check busy return flag; verify plaintext removal across `auth.db`, `-wal`, and `-shm` with a before/after scan). `lop /update` / `uv tool upgrade` can overwrite a locally built fetcher.

### Usage analytics
- Shared ledger: `<config_dir>/analytics.db` (SQLite/WAL/0600); `/analytics /usage` grows to `max-width: 140` (keep `.analytics-panel` CSS and `AnalyticsScreen._card_width` aligned; drops cache column below `_WIDE_TABLE_MIN`).
- **Off critical path, single writer:** `SessionStreamFn._record_stream` (`model/configure.py`) snapshots char counts on-loop (`analytics.model.snapshot_component_chars`), then tokenises/writes on one `AnalyticsRecorder` daemon thread — never add a second writer thread (fresh-DB race). Reads open fresh `AnalyticsStore._read_connection`. Never raise into a turn.
- **Authoritative vs estimated:** Context component split (largest-remainder by char length) and dollar cost are labelled estimates. Price at **record** time via `SessionStreamFn._cost_micro` (`cost_for_usage`, integer `cost_micro` USD×1e6 + `cost_known`; unpriced → `$—`, partial → `$X+`), evaluating `ModelInfo.time_of_use` (`model/tariff.py`) at the call's `ts_ms` (`Usage.at_ms` for rehydrated calls; never scale provider-reported `usd_cost`).
- **Migrations & indexes:** New `COMPONENT_KEYS` (`c_<key>`) or columns require `_MIGRATION_COLUMNS` with a `DEFAULT` (`AnalyticsStore._migrate`). Indexes over migrated columns **must** go in `_OPTIONAL_INDEXES`, never `_SCHEMA` (`executescript(_SCHEMA)` runs before `_migrate` and aborts remaining DDL on `no such column`).
- **Fail-closed day rollup (`session_daily`):** Written inside `record_batch`, backfilled by `backfill_analytics_session_daily`, clamped to the ledger's `retention_days` (90). `aggregate()` serves from it only behind a fail-closed equivalence gate (`store.last_aggregate_source`, shared `_assemble_aggregate`) and recovers from `TZ` shifts and stale pre-rollup writers (`last_sweep_day`). Benchmark via `scripts/bench_panel_latency.py`.
- **One parentage rule (`store._PARENT_EDGE_SQL`):** Both `/analytics` and `/session` subtree walks resolve parentage through `store._PARENT_EDGE_SQL`; render children only as sub-rows of their root so per-session rows sum to the headline total.

### Tool-surface footprint ladder
Core tool schemas ride in the cache prefix on every API call in stable order (`tools/registry.py`; check live token cost with `/context`). Choose the highest (lowest-footprint) rung that fits:
1. **Extend an existing tool** (`bash`, `read`, `edit`, `grep`, `eval`) — default, zero new schema.
2. **Skill + `bash`** (`skill://` guide) — zero model-schema footprint.
3. **`createIf`-gated tool** in `TOOL_BUILDERS` (`tools/registry.py`) returning `None` when prerequisites are absent (e.g., `build_wake_tool`, `build_browser_tool`).
4. **MCP server** (`mcp://`, lazy discovery) — for integration-specific tools.
5. **New core tool** — last resort only for universally useful capabilities.

Gate on reachability or opt-in, never host identity; extend `TOOL_BUILDERS` rather than inventing a second gating mechanism.
