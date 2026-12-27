# Disk-pressure reclaim — `lop disk reclaim`

The sanctioned, measure-first, fail-closed way to recover disk. It exists so that
nobody needs an ad-hoc `rm -rf` / `shutil.rmtree` sweep under pressure (issue
#2676: one such sweep deleted a live runtime generation).

```
lop disk reclaim [--repo PATH]... [--go-build-cache] [--scratchpads]
                 [--build-output PATH]...
                 [--min-idle-minutes N] [--apply [--yes]] [--force] [--json]
```

* **Default is a dry run.** It lists what *would* be reclaimed and what is **kept,
  with the reason**, grouped by reason so you can act on a whole class. Nothing is
  removed.
* **`--apply`** re-prints the preview, asks for a typed `yes` (`--yes` skips the
  prompt for scripts), then removes **only the previewed items**, re-checking
  every condition at removal time. An item that stopped qualifying is skipped and
  reported.
* **`--json`** prints the receipt document for either mode. Apply also writes it
  to `<config>/disk-reclaim-receipts/<timestamp>-<pid>.json` — first as an
  *intent* before the first removal, then updated after each item — with
  `shutil.disk_usage` readings before and after. Every write records
  `confirmed: true` and the `confirmation` that authorised the run (`"--yes"` or
  `"typed"`), including the intent, so the file alone says how the removal was
  approved even if the process died mid-sweep. `apply()` refuses a provenance it
  does not recognise rather than writing one that guesses.
* Apply must record a build-output item as `in-flight` before the fresh
  eligibility checks. If that write fails, apply does not mutate that item.
  An `in-flight` item may still be in checks; if the process is killed, its
  effects are unknown and no terminal count is available. Later items still
  marked `planned` have not started.
  A handled interrupt during build-output work or a subsequent receipt write
  stops the batch and finalises it as `interrupted`, preserving known item
  outcomes (including `removed`). If the first interrupt occurs during the
  final write, apply tries that write once more. Finalisation is best-effort:
  hard kills, repeated interrupts, or power loss may leave a stale receipt.
  `evidence.entries_removed_observed` counts only successful `unlink` and
  `rmdir` returns, not bytes or inferred effects. Zero after an interrupt does
  not mean untouched: a syscall may take effect without returning.
  A `partial` batch status means the batch did not fully succeed, not that any
  particular tree was partially removed.
* Exit codes, in precedence order: `130` a handled build-output apply
  interruption; else `2` usage error, a **refused category** (including on a
  dry run), confirmation declined/unavailable, or an unwritable intent receipt;
  else `1` an item failed or was skipped at removal time, or a receipt update
  failed (`receipt_warnings` in the JSON, a `warning:` line on stderr); else `0`.
* Naming no category is a usage error. Nothing is defaulted or discovered.

## Sizes are measurements, not promises

Sizes are *allocated* bytes (`st_blocks*512`) from a bounded walk (`>=` means the
walk was truncated: a lower bound). Hardlinks, shared git objects, APFS clones and
block rounding mean **allocated or logical bytes are not reclaimed bytes**. The
only honest figure of what was freed is the receipt's before/after
`disk_usage`.

## Categories

### Linked git worktrees — `--repo PATH` (repeatable)

You name each repository; its registered *linked* worktrees are enumerated with
`git worktree list --porcelain`. The primary checkout is never a candidate and
nothing is removed except through `git worktree remove <path>` **without
`--force`** — git's own refusal is the last word. A worktree is reclaimable only
when **all** hold; the first that fails is the reported reason:

| Predicate | Kept as |
|---|---|
| git can inspect it; registration valid, directory exists, belongs to this repo | `uninspectable`, `invalid-registration` (never deleted or pruned here) |
| not locked (reason shown) | `locked` |
| not this process's cwd / the `--repo` argument | `cwd` |
| no process has its cwd inside it (`lsof`) | `in-use`; `lsof` unavailable → `in-use-unknown` |
| idle ≥ `--min-idle-minutes` (default and **floor 60**; lower is rejected, exit 2) | `recent`; walk bound hit or unreadable → `idle-unproven` |
| no git operation half-done (rebase/merge/cherry-pick/revert/bisect markers in its gitdir) | `operation-in-progress` |
| clean: `git status --porcelain --untracked-files=all --ignored` shows no changes | `dirty` |
| no **gitignored content** other than approved regenerable build/runtime directories (`.venv`, `__pycache__`, `node_modules`, `dist`) and no nested `.git` | `ignored-content` |
| pushed (HEAD contained in a remote-tracking ref, branch at HEAD) **or** merged (HEAD an ancestor of `origin/HEAD`\|`origin/main`\|`origin/master`) | `unpushed` |

*Why ignored content keeps the worktree.* Removal destroys nothing but the
working-tree directory (branch refs and objects stay in the shared repository), so
gitignored files are exactly what could be lost for good: a `.env`, a local
config, a nested repository with unpushed commits under an ignored `tmp/`.

*The one exception (operator-approved, 2026-12-26).* A worktree whose ONLY
gitignored entries are known-regenerable build/runtime directories is treated as
if it had none and continues through the remaining predicates. The approved set is
EXACTLY `.venv`, `__pycache__`, `node_modules` (directory or symlink) and `dist`:
a regular file carrying one of those names, any other ignored name, a symlink of
another name, a mixed set (e.g. `.venv` + `.env`) and any nested Git repository
(including one inside an approved directory) still keep the worktree as
`ignored-content`. Delete other caches yourself if you want that worktree
reclaimed.

*Repeated or overlapping `--repo` arguments* (the same repository, or a linked
worktree of it) are collapsed to one enumeration. `--min-idle-minutes` below 60 is
rejected by the planner itself, not only by the CLI. A moved HEAD between preview
and removal is skipped as `head-moved`.

*Idle* is the newest mtime of the worktree's admin files (`HEAD`, `index`,
`logs/HEAD` in its gitdir) and a bounded walk of the working tree (`.git`
skipped). *In use* is a positive signal only (`lsof` cwd table); when it cannot be
established the worktree is kept. Remote refs are as last fetched — no network is
used, which can only make "pushed/merged" more conservative.

**Tracked or unmerged worktree evidence is never cache.** A worktree with
unpushed commits, uncommitted changes or a lock is *kept*; deciding about it is
the owner's job. External hygiene tools must call this command (or stay
measure-only) rather than sweeping worktree directories themselves.

### Go build cache — `--go-build-cache`

Resolved with `go env GOCACHE` and refused unless it is an absolute, existing,
non-symlink directory that is not `/`, `$HOME` or a parent of it, does not contain
the config dir, and carries Go's marker `README` ("This directory holds cached
build artifacts from the Go build system"). Removed only with `go clean -cache`
run with an explicit minimal environment: `GOCACHE` pinned to the validated path,
`GOFLAGS` cleared and `GOENV=off` (so `GOFLAGS=-modcache` cannot widen the clean
to the module cache). Dry run measures only.

### Session scratchpads — `--scratchpads`

Composes with `lop sessions cleanup --scratchpads-only`: the same
`run_delegated_pass` dry-run preview, then a confirmed apply confined to the
previewed pads, under the same config policy, retention window
(`max_age_hours`), `--force` semantics and guards (live claim/lease, armed wake,
unread mail, current session, manifests). There is no retention override.
Transcripts, session records, config and credentials are never touched. The
build/cache vocabulary is the one in `local_operator/scratchpad.py`; Mongo and
other arbitrary data directories are deliberately **not** in it. This change added
`.gocache` and `gocache` (a pad-local `GOCACHE`); because the same vocabulary also
governs scratchpad *writes*, an agent can no longer write files under a directory
of those names (case-insensitive, and `gocache.<x>` via the dot boundary), exactly
like `node_modules` or `target` today.

### Project build output — `--build-output PATH` (repeatable)

You name each **project** directory; its build output is then considered, one
level deep, for the shape names below. Nothing is discovered and nothing is
defaulted: a folder called `build` that you did not point at is never examined.

A shape is only even a *candidate* when the named directory holds a manifest that
proves a project of that kind owns it. That gate is why this is safe on a machine
with non-technical users: `~/projects/build` with no manifest beside it is
somebody's data, not build output, so it is not a candidate at all — whatever it
contains and however large it is. Two locations are refused before the gate even
runs, because a manifest is not evidence about them: `$HOME` itself and the
standard data directories inside it (`Documents`, `Desktop`, `Downloads`,
`Movies`, `Music`, `Pictures`). Anything that drops a `package.json` at the top of
home would otherwise make `~/dist` reclaimable.

| Shape | Proven by a manifest in the project root | Producer processes |
|---|---|---|
| `target` | `Cargo.toml` | cargo, rustc, rustdoc, clippy-driver, sccache |
| `.next` | `package.json` | next, vite, tsc, webpack, esbuild |
| `build` | `CMakeLists.txt`, `build.gradle[.kts]`, `settings.gradle[.kts]`, `meson.build`, `Makefile`, `package.json`, `pyproject.toml`, `setup.py` | cmake, make, ninja, gradle, mvn, maven, xcodebuild |
| `dist` | `pyproject.toml`, `setup.py`, `package.json`, `Cargo.toml`, `tsconfig.json` | python, pip, uv, setuptools |

Adding an ecosystem is one row in `BUILD_OUTPUT_SHAPES`, not a new code path or a
second command. `node_modules`, `.venv` and any name outside that table are never
candidates. `node`, `npm`, `pnpm` and `yarn` are deliberately *not* producer
processes: they are far too common to be evidence, and the producers a build runs
(`next build` is `node .../.bin/next`) are attributable by themselves.

A candidate is reclaimable only when **all** hold; the first that fails is the
reported reason:

| Predicate | Kept as |
|---|---|
| it is not a symlink, and no path component down from the named root is one | `symlink` |
| it is not a mount point, and the walk does not cross onto another filesystem inside it | `mount-point` |
| it contains no `.git` entry (dir **or** the file a linked worktree carries) at its own root **or anywhere below it**, and is not itself a git directory (`--bare`, `--separate-git-dir`) | `git-repository` |
| its project root is not `$HOME` or a standard data directory (`Documents`, `Desktop`, `Downloads`, `Movies`, `Music`, `Pictures`), and it does not contain one of those directories | `protected-location` |
| idle: newest entry older than the window — `max(--min-idle-minutes, 360)`; lower is rejected, exit 2 | `recent`; unreadable or walk bound hit → `idle-unproven` |
| git tracks nothing inside it | `git-tracked`; git cannot answer → `git-unknown` |
| git ignores it | `git-not-ignored`; git cannot answer → `git-unknown` |
| no open handle beneath it (`lsof`), and no process working in it | `handles-open`; probe failed → `probe-failed` |
| no attributable build process (`ps` argv + `lsof` cwd) | `toolchain-running`; probe failed → `probe-failed` |

*Idle* is the newest entry in the tree, from the same bounded walk the other
categories use, so an all-ancient tree is judged on its newest file rather than on
the shape directory's own mtime. The window is six hours rather than the
worktree's one, because a build tree is written in bursts by a toolchain a wrapper
may be driving from elsewhere. *Attribution* is per candidate: a producer process
whose argv names the candidate or the project root, or whose cwd is at/under the
project root. A sibling checkout whose name merely extends this one is not
attributed, so a neighbour's compile does not freeze this project. The generic
names (`python`, `pip`, `uv`, `setuptools`) are attributed by **cwd only**:
`lop disk reclaim --build-output <root>` is itself a `python` process whose command
line contains the root, so argv attribution on those names would block every
reclaim the command makes — and the command's OWN process is excluded from both
tables by pid (as is the `lsof` sweep it spawns, which reports its own cwd), so
running it from inside the named root cannot attribute it to the tree either.

**This category is the one place the command deletes a tree itself.** No tool owns
the removal of build output (`cargo clean` knows only the `target` it created, and
nothing collects `.next`/`build`/`dist`), so `disk_pressure.remove_build_output`
exists, and it re-runs every predicate in this table at removal time, refuses a
symlink or mount point that appeared in between, never follows a symlink out of
the tree, and measures the tree immediately before deleting it. It is reachable
only from `apply`, for items the preview approved. A named root inside the config
dir is refused, at plan time and again at removal time: the sessions store and
every session scratchpad live there, and `--scratchpads` reclaims what belongs
below that path under its own guards. A named root that is `$HOME` or a standard
data directory is refused for the same class of reason: the manifest gate proves a
project owns a shape directory, and it must not be possible to make somebody's own
folder into one by leaving a `package.json` in it.

There are deliberately no settings for this category: the threshold *is* the
window above, dry-run *is* the command's default, and "enabled" *is* naming
`--build-output`. The output is English-only operator CLI text, like the rest of
this command.

## Removal history — `lop disk removals PATH`

Queries an exact path and returns a JSON array, newest receipt first. Use the
same absolute path shown by Git or cleanup; relative paths are resolved from the
CLI's working directory. `[]` means there is no recorded observation, not that
nothing was ever deleted. `removed_at` is UTC; `acting_session`,
`subagent_label`, `creating_owner`, `dirty` (tracked changes), and `untracked`
are `null` when unknown or inapplicable. `guard_decision` and `source` identify
which admission path permitted the observed effect. No command, arguments, Git
filenames, or guard explanation are stored in the receipt.

`guardrails/removed.sqlite` is append-only and is outside the session store;
expiring a delegated transcript does not delete its removal receipts. The
harness records pre-existing directories it could identify before the call and
saw absent after it settled, even when the call returned a nonzero exit. This
is not a filesystem watcher: computed paths, external deletions, and every
intermediate filesystem change are not observable. `git worktree prune` only
changes Git registration and does not take credit for an already missing
checkout. A quarantine move alone is not a completed removal. When observed
executions overlap on the same directory generation and the remover cannot be
proved, there is one receipt with `source: "overlap"`, `guard_decision:
"unknown"`, and no acting session or subagent label.

## Never touched

Transcripts, session records, config, credentials/secrets, arbitrary user files,
and the primary checkout.

## Implementation

`local_operator/disk_pressure.py` (planner, predicates, applier, receipt) and
`local_operator/disk_cli.py` (parser + presentation). Tests:
`tests/unit/test_disk_pressure.py`.
