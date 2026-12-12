# ============================================================================
# Local Operator Makefile
# ============================================================================
#
# This Makefile provides commands for development, testing, and running the
# Local Operator project. It includes targets for setting up the Python
# environment, running the server, executing tests, and maintaining code quality.
#
# Main targets:
# - install: Complete setup (Python + dependencies)
# - setup-python: Install pyenv and Python 3.12
# - server/dev-server: Run the server
# - test/coverage: Run tests
# - format/lint/type-check: Code quality tools
#

# Declare all targets as phony (not representing files)
.PHONY: server dev-server cli openapi test test-affected test-cached merge-gate fast-gate release-check coverage format lint type-check check-changed adapter-osworld security clean help setup-python install

# Default target when running 'make' without arguments
.DEFAULT_GOAL := help

# ============================================================================
# Setup Commands
# ============================================================================

# Install pyenv and Python 3.12 if not already installed
# This target ensures the correct Python version is available
setup-python: ## Install pyenv and Python 3.12 if not already installed
	@echo "Setting up Python environment..."
	@./scripts/install_pyenv.sh

# Complete installation target that depends on setup-python
# This will set up Python and install all project dependencies
install: setup-python ## Complete setup: install Python 3.12 and all dependencies
	@echo "Creating virtual environment in .venv..."
	@if command -v python3.12 >/dev/null 2>&1; then \
		python3.12 -m venv .venv; \
	else \
		echo "python3.12 not found in PATH, using pyenv to create virtual environment..."; \
		eval "$$(pyenv init -)" && pyenv shell 3.12 && python -m venv .venv; \
	fi
	@echo "Activating virtual environment and installing dependencies..."
	. .venv/bin/activate && pip install -e ".[dev]"

# ============================================================================
# Variables
# ============================================================================
# Python executable to use for commands
PYTHON := python3.12
# Test runner
PYTEST := pytest
# Directory for test coverage reports
COVERAGE_DIR := htmlcov
# Output file for OpenAPI specification
OPENAPI_OUTPUT := docs/openapi.json

# ============================================================================
# Server Commands
# ============================================================================
# Start the server without hot reload (for production-like environments)
server: ## Start the server
	local-operator serve

# Start the server with hot reload (for development)
dev-server: ## Start the server with hot reload
	local-operator serve --reload

# ============================================================================
# CLI Commands
# ============================================================================
# Start the CLI interface
cli: ## Start the CLI
	local-operator

# ============================================================================
# Documentation Commands
# ============================================================================
# Generate OpenAPI specification for API documentation
openapi: ## Generate OpenAPI specification
	$(PYTHON) -m local_operator.server.generate_openapi -o $(OPENAPI_OUTPUT)

# ============================================================================
# Testing Commands
# ============================================================================
# Run all tests
test: ## Run tests
	$(PYTEST)

# Generate test coverage report
coverage: ## Generate test coverage report
	$(PYTEST) --cov=local_operator --cov-report=html
	@echo "Coverage report generated in $(COVERAGE_DIR)/"

# ============================================================================
# Code Quality Commands
# ============================================================================
# Invoke formatters/linters the same way AGENTS.md documents the gates.
# Bare `.venv/bin/black` (and flake8/isort/pyright) console scripts carry a
# shebang baked in at install time; after a worktree that owned the venv
# is deleted they fail with `bad interpreter` and exit 126. `rc=126`
# disappears inside a pipeline (`cmd | tail` reports tail's 0), so a gate
# that never ran looks green. `python -m` uses the interpreter's module
# path; `uvx` fetches a pinned tool into an isolated cache. Neither reads
# those shebangs. black/isort are deliberately NOT in the dev extra, so
# format goes through uvx at the versions CI pins.
format: ## Format code with black and isort
	uvx --from black==26.1.0 black .
	uvx isort==5.13.2 .

# Run linting with flake8
lint: ## Run linting with flake8
	.venv/bin/python -m flake8 .

# Run exactly the CI gates this branch's diff can affect. The selector is
# `scripts/ci_scope.py` — the SAME module the workflow's `changes` job runs and
# whose flags gate its jobs — so the local answer and CI's answer cannot drift
# into two opinions about which gates a diff needs.
#
# `--since` is the merge base with `origin/main`, not `origin/main` itself: a
# plain two-dot diff against a moved `origin/main` sweeps in every commit main
# landed since this branch was cut and would run gates for work this branch
# never wrote (the same staleness `version-bump-guard` documents in ci.yml).
# The module adds the index, the working tree and untracked files on top.
#
# `.venv/bin/python ...` goes through the interpreter, and every gate the module
# then runs is spelled `python -m` or `uvx` for the #423 reason above: a bare
# `.venv/bin/flake8` can exit 126 and be swallowed by a pipeline.
# File-level narrowing happens inside that module (its fourth section), and it
# narrows ONLY where the selection can be proven complete: `lint` over the changed
# files, `type-check` over the changed files plus their reverse dependents. The two
# pytest jobs run whole-tree on this tree — the graph carries hundreds of references
# it cannot place (any one of them stops a selection), and a change inside the app
# boot closure always does. `--no-scope` runs the whole-tree commands anyway and
# `--dry-run` prints the plan without running it; falling back is printed with the
# trigger that caused it, and CI's full matrix stays the authoritative gate.
# AGENTS.md, "Scoping the inner loop", has the rule, the trigger list and the costs.
check-changed: ## Run the CI gates this branch's diff can affect
	@base="$$(git merge-base origin/main HEAD 2>/dev/null || git rev-parse origin/main)"; \
	echo "checking changes since $$base"; \
	.venv/bin/python scripts/ci_scope.py --since "$$base" --run

# Run the unit tests this branch's diff affects and print the PR evidence block.
# Pull-request CI no longer runs the unit suite (it runs on `main` in
# .github/workflows/full-suite.yml), so this is the targeted run a PR records
# under `## Targeted test evidence`. Same merge-base rule as check-changed;
# the selection rules and the always-on guard list live in the script.
#
# The pytest interpreter is $TEST_PYTHON, else this checkout's own .venv; the
# script refuses (exit 2, printing the uv commands that build it) when it is
# missing, too old, lacks pytest/xdist, or imports another checkout's
# local_operator. Every worktree owns its venv (AGENTS.md): no fallback to the
# primary checkout's. `PYTHON` is taken above, hence TEST_PYTHON. The script is
# stdlib-only, so it is launched with the first of $TEST_PYTHON, .venv and
# python3 that exists — only so that refusal can print.
#
# RESUME=1 continues an interrupted run from its per-test record (same head and
# selection only; the record path is printed at start). MEMORY_MB=N sets the
# run_bounded guard ceiling explicitly (0 = off); without it a missing or zero
# inherited budget defaults to the cgroup's memory.max (see the script).
#
# The run goes under `lop services heavy run` (the `lop` on PATH, never this
# checkout's own): it takes the node's heavy-job slot, queueing behind any
# holder, and runs in a `lop-heavy-*` systemd scope whose MemoryMax is the run's
# memory budget. Without that CLI or a usable scope it runs as before, on
# run_bounded's sampled guard, and says "not under heavy run: <reason>". HEAVY=0
# opts out of the wrapper for one run (--no-heavy-run).
#
# All three are honoured ONLY from the make command line ($(origin) "command
# line"): a RESUME, MEMORY_MB or HEAVY exported by a shell profile, CI job or
# wrapper must not silently reuse an old record's results, move the guard
# ceiling, or drop the node's slot and kernel ceiling. RESUME and HEAVY take
# exactly 1 (on) or 0 (off); anything else is refused, never read as either.
AFFECTED_RESUME = $(if $(filter command line,$(origin RESUME)),$(RESUME))
AFFECTED_MEMORY_MB = $(if $(filter command line,$(origin MEMORY_MB)),$(MEMORY_MB))
AFFECTED_HEAVY = $(if $(filter command line,$(origin HEAVY)),$(HEAVY))
#
# ISOLATED=<abs dir> runs the selector in isolated HOST STATE (HOME, config,
# XDG, TMPDIR, credential env; NOT a filesystem sandbox) under the node's one
# heavy slot: scripts/affected_isolated.py. TIMEOUT=<s> sets its RuntimeMaxSec.
# Branches on WHETHER ISOLATED was given on the command line, never on its
# value: `ISOLATED=` (a borrowed, unset $ISO) must reach the launcher and be
# refused, not silently run the host-env recipe. The values are DATA:
# $(value ...) keeps make from expanding them, `unexport` stops make from
# exporting (and so expanding, `$(shell ...)` included) the raw command-line
# variables into the recipe env, and the shell sees them only as "$$VAR".
AFFECTED_ISOLATED = $(filter command line,$(origin ISOLATED))
ifneq ($(AFFECTED_ISOLATED),)
unexport ISOLATED MEMORY_MB TIMEOUT
test-affected: export LOP_AFFECTED_ISO_ROOT = $(value ISOLATED)
test-affected: export LOP_AFFECTED_ISO_MEMORY_MB = $(if $(filter command line,$(origin MEMORY_MB)),$(value MEMORY_MB))
test-affected: export LOP_AFFECTED_ISO_TIMEOUT = $(if $(filter command line,$(origin TIMEOUT)),$(value TIMEOUT))
endif
test-affected: ## Run the tests this branch's diff affects; print PR evidence
	$(if $(filter-out 0 1,$(AFFECTED_RESUME)),@echo "test-affected: RESUME must be 1 or 0 (got '$(AFFECTED_RESUME)')" >&2; exit 2)
	$(if $(filter-out 0 1,$(AFFECTED_HEAVY)),@echo "test-affected: HEAVY must be 1 or 0 (got '$(AFFECTED_HEAVY)')" >&2; exit 2)
ifneq ($(AFFECTED_ISOLATED),)
	$(if $(filter 0,$(AFFECTED_HEAVY)),@echo "test-affected: ISOLATED= runs only under the node's heavy slot; HEAVY=0 is refused" >&2; exit 2)
	@base="$$(git merge-base origin/main HEAD 2>/dev/null || git rev-parse origin/main)"; \
	launcher=python3; \
	for candidate in "$$TEST_PYTHON" .venv/bin/python; do \
		if [ -n "$$candidate" ] && command -v "$$candidate" >/dev/null 2>&1; then \
			launcher="$$candidate"; break; \
		fi; \
	done; \
	"$$launcher" scripts/affected_isolated.py launch --since "$$base" \
		--iso-root "$$LOP_AFFECTED_ISO_ROOT" \
		--memory-mb "$$LOP_AFFECTED_ISO_MEMORY_MB" \
		--timeout "$$LOP_AFFECTED_ISO_TIMEOUT" \
		$(if $(filter 1,$(AFFECTED_RESUME)),--resume)
else
	@base="$$(git merge-base origin/main HEAD 2>/dev/null || git rev-parse origin/main)"; \
	launcher=python3; \
	for candidate in "$$TEST_PYTHON" .venv/bin/python; do \
		if [ -n "$$candidate" ] && command -v "$$candidate" >/dev/null 2>&1; then \
			launcher="$$candidate"; break; \
		fi; \
	done; \
	"$$launcher" scripts/affected_tests.py --since "$$base" --evidence \
		$(if $(filter 1,$(AFFECTED_RESUME)),--resume) \
		$(if $(filter 0,$(AFFECTED_HEAVY)),--no-heavy-run) \
		$(if $(AFFECTED_MEMORY_MB),--memory-mb "$(AFFECTED_MEMORY_MB)")
endif

# Run unit tests with content-addressed cross-branch caching (shared across local
# worktrees in ~/.cache/local-operator/test-cache/v1/). Pure in-process unit test
# files whose exact runtime + top-level-import + data + directory + env inputs are
# unchanged skip instantly; GUARD_TESTS, subprocess/walk tests, tests/e2e/, and
# any edited/impacted test always run. Pass TESTS="tests/unit/..." to target a
# directory or file, NO_CACHE=1 to bypass lookup, and PYTEST_ARGS="-k ..." for
# extra pytest flags; default runs the branch's affected selection.
test-cached: ## Run unit tests with cross-branch content-addressed caching
	@extra_flags=""; \
	if [ -n "$(NO_CACHE)" ] && [ "$(NO_CACHE)" != "0" ]; then extra_flags="--no-cache"; fi; \
	pytest_tail=""; \
	if [ -n "$(PYTEST_ARGS)" ]; then pytest_tail="-- $(PYTEST_ARGS)"; fi; \
	if [ -n "$(TESTS)" ]; then \
		.venv/bin/python scripts/test_cache.py run --python .venv/bin/python $$extra_flags $(TESTS) $$pytest_tail; \
	else \
		base="$$(git merge-base origin/main HEAD 2>/dev/null || git rev-parse origin/main)"; \
		.venv/bin/python scripts/test_cache.py run --python .venv/bin/python $$extra_flags --affected --since "$$base" $$pytest_tail; \
	fi

# RE-ARM THE MERGE GATE on PR=<number>.
#
# The full suite runs on a pull request ONLY for a `labeled` event, because
# running it per push is the cost this repository paid for years. That makes
# the gate's check a property of the SHA it ran on: any push AFTER the gate
# leaves `Merge gate (full suite)` unreported on the new head, where it sits in
# "Expected" and blocks the merge — correctly, since nothing verified that
# head. Re-dispatching the workflow by hand is not the narrow exit either: a
# `workflow_dispatch` DOES report this workflow's checks on the head (every run
# publishes the verdict of its own `needs`, which is why the gate carries no
# event guard), but dispatch is the `WIDE:` infra route and spends a full suite
# on purpose. Removing and re-adding the label is the narrow, documented exit
# from that block, and it is the REASON no `if:` in full-suite.yml may test the
# label's NAME: a job made conditional on a label reports `skipped` on runs
# started by another label, and GitHub counts `skipped` as a passed required
# check.
#
# It verifies what it armed instead of assuming: the PR must exist and be OPEN,
# removing an already-present label must actually succeed (otherwise the add is
# a no-op, no `labeled` event fires, and the head stays stuck in "Expected"),
# and the run it prints is resolved by head SHA + created-after timestamp —
# never `--limit 1`, whose single row is the PREVIOUS run on any re-arm. No new
# run within the bounded poll is an error with the next commands to run, not a
# `gh run watch null`.
#
# The run list is filtered by the SYSTEM `jq`, not by `gh --jq`: `gh` has no
# `--arg` flag and its `--jq` takes exactly one token, so a query needing three
# parameters cannot be expressed there at all. Measured on gh 2.100.0,
# `--jq --arg sha … --arg since … --arg prev …` exits 1 with `unknown flag:
# --arg`, and since the failed lookup was swallowed, `prev` stayed empty and the
# poll matched nothing — the ritual armed a real run and then reported that it
# had armed none, on every arming. `jq --arg` is the supported way to bind the
# values, and gh's `--json` output is what it consumes.
#
# Before any label write, look for live gates on this head. A status-filtered
# existence query needs only one result (not a bounded slice of old history).
# This guard is advisory and non-atomic: it reduces redundant queued runs but
# does not guarantee their absence, and is not a lock. Simultaneous direct label writes
# can still produce two runs; native per-ref concurrency remains the backstop.
# Retry transient lookups at most 3 times, 1 s apart, 5 s per request, sharing
# a 17 s total advisory budget (3*5 + 2*1), then warn and proceed. This is a
# small operator-wait policy budget, not a measured GitHub latency percentile.
# Auth failures refuse; unusable responses require the manual override. The explicit
# I_KNOW_A_GATE_RUN_EXISTS=1 override skips the lookup with a visible warning,
# so even an unreachable API cannot prevent an intentional arm.
#
# FAST-CI FIRST (GH #4194/#4215/#4145). Before ANY label write the ritual runs
# the same cost-gate helper the runner's `precondition` job runs
# (scripts/fast_gate_check.py --local) and REFUSES to arm unless `CI Gate` is
# already green on this exact head. Why: the runner check is fail-closed and
# deliberately never waits (a waiting precondition would hold a runner from the
# same saturated pool the pending ci.yml run is queued for; ci.yml pull_request
# runs measured 2026-11-17..18, n=140: median 46 min, p90 137 min, max 210 min
# created->completed). So arming early bought a red `Merge gate (full suite)`
# that looked like a test failure and a manual re-arm: 21 of 92 red gate runs
# 2026-11-15..18 were exactly `ci.yml run <id> is queued, not finished`.
# Refusing here costs no runner minutes and leaves no red check. Helper exit
# codes: 0 green -> arm; 1 not green (pending/red/absent) -> refuse, no label
# changed; 3 could not decide (API/token unavailable locally) -> warn and arm,
# because the runner still decides fail-closed and a local outage must not
# block an arm. FAST_GATE_HELPER is overridable only so the hygiene test can
# stub the decision; the runner never reads it.
# Helpers resolve from the checkout the gate is run IN (git root of the
# invocation cwd, which is also the repo `gh` acts on), not from the Makefile's
# own directory: `make -f <copy elsewhere>/Makefile merge-gate` used to look for
# scripts/ next to the copy, and a missing advisory helper read as a lookup
# outage that armed WITHOUT duplicate detection. Falls back to the Makefile's
# directory outside a git checkout (`:=` captures it before MAKEFILE_LIST grows).
MERGE_GATE_MAKEFILE_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
MERGE_GATE_ROOT = $(or $(shell git rev-parse --show-toplevel 2>/dev/null),$(MERGE_GATE_MAKEFILE_DIR))
FAST_GATE_HELPER ?= $(MERGE_GATE_ROOT)/scripts/fast_gate_check.py
# Not overridable: tests stub `gh` beneath it, never the advisory itself.
MERGE_GATE_ADVISORY_HELPER = $(MERGE_GATE_ROOT)/scripts/merge_gate_advisory.py
# Prints the triggered run and how to follow it.
# One-shot client check of the cost gate the full suite's `precondition` job
# enforces on the runner (scripts/fast_gate_check.py, GH #4074): is `CI Gate`
# green for this PR's exact head? Prints the verdict and exits; it NEVER waits
# (poll with `gh pr checks <n> --watch` or a monitor, not a sleeping runner or
# a blocked make). `make merge-gate` runs the same check itself before arming
# and refuses on a pending/red head, so this target is for a quick look.
fast-gate: ## Check fast CI is green for PR=<number>'s head (no waiting)
	@set -e; \
	if [ -z "$(PR)" ]; then echo "usage: make fast-gate PR=<number>" >&2; exit 2; fi; \
	spec="$$(gh pr view "$(PR)" --json headRefOid,headRepository,headRepositoryOwner \
	  --jq '.headRefOid + " " + .headRepositoryOwner.login + "/" + .headRepository.name')" \
	  || { echo "make fast-gate: PR #$(PR) not found" >&2; exit 1; }; \
	set -- $$spec; \
	repo="$$(gh repo view --json nameWithOwner --jq .nameWithOwner)"; \
	python3 "$(dir $(abspath $(lastword $(MAKEFILE_LIST))))scripts/fast_gate_check.py" --local \
	  --event pull_request --repo "$$repo" --pr "$(PR)" --head-sha "$$1" --head-repo "$$2"

# THE RELEASE PRE-CUT CHECK (GH #4074 cut 1). Ordinary main pushes are batched
# (the hourly schedule tests the newest tip), so "main was green recently" no
# longer proves the commit you tag was tested. Run this with the EXACT SHA you
# pass to `gh release create --target`; it exits 0 only when a full-suite run
# on that SHA concluded success with the full matrix (both Python legs, linux
# and macOS tui-e2e, coverage, a green aggregate). A batched/skipped run is a
# run-level "success" with nothing run, which is why the jobs are read.
# Deliberately NOT a step in publish.yml: that runs after the tag and Release
# exist, so a refusal there would strand a half-made release.
release-check: ## Refuse a release cut unless SHA=<40-hex> has a green full-matrix full-suite run
	@set -e; \
	if [ -z "$(SHA)" ]; then echo "usage: make release-check SHA=<40-hex main SHA>" >&2; exit 2; fi; \
	repo="$$(gh repo view --json nameWithOwner --jq .nameWithOwner)"; \
	python3 "$(dir $(abspath $(lastword $(MAKEFILE_LIST))))scripts/fast_gate_check.py" --local \
	  --event release-check --release-check --repo "$$repo" --sha "$(SHA)"

# RERUN-FAILED FIRST (GH #4074, cut 2). When the newest full-suite
# pull_request run for the PR's CURRENT head completed failure/cancelled/
# timed_out, the ritual runs `gh run rerun <id> --failed` instead of the label
# dance. Why: a red gate used to cost a whole new full run (190 of 539 gate
# runs failed, Nov 17-23), usually for one red shard. A failed-only rerun
# re-runs the failed and fail-fast-cancelled shards plus their dependents
# (coverage-report, the aggregate) and keeps the passing shards, all on the
# SAME run: same head SHA, same `changes` outputs (so the same `gate_base` merge
# tree), same carried precondition. Measured on run 45325871121 (PR #4508):
# attempt 1 had shard 3 failed and 0/2/4 cancelled; attempt 2 re-ran exactly
# those four, listed shards 1/5 + tui-e2e as carried `success`, and
# coverage-report combined attempt-1 coverage artifacts. The aggregate still
# passes only when every needed job of the run is success/skipped (see
# full-suite.yml `merge-gate`). Anything else takes the FRESH label arm below:
# a new head (no run for this SHA), a green or still-active newest run, a
# refused rerun (e.g. a run older than GitHub's 30-day rerun window), or
# MERGE_GATE_FRESH=1 (the owner wants the PR re-tested on today's main tip:
# a rerun keeps the original run's `gate_base`). The path taken is printed as
# `path: RERUN-FAILED` / `path: FRESH ...`. The duplicate-arm advisory and the
# fast-CI pre-check above run first on both paths, unchanged.
MERGE_GATE_FRESH ?=
merge-gate: ## Re-arm the full-suite merge gate on PR=<number>
	@set -e; \
	if [ -z "$(PR)" ]; then echo "usage: make merge-gate PR=<number>" >&2; exit 2; fi; \
	for helper in "$(FAST_GATE_HELPER)" "$(MERGE_GATE_ADVISORY_HELPER)"; do \
	  [ -f "$$helper" ] || { echo "make merge-gate: helper not found: $$helper (resolved from $(MERGE_GATE_ROOT)); run it from inside a local-operator checkout; no label changed" >&2; exit 1; }; \
	done; \
	command -v jq >/dev/null 2>&1 \
	  || { echo "make merge-gate: jq is required (the run list is filtered with 'jq --arg', which gh's --jq cannot take); install it, e.g. 'brew install jq'" >&2; exit 1; }; \
	spec="$$(gh pr view "$(PR)" --json state,headRefOid,headRefName,headRepository,headRepositoryOwner \
	  --jq '.state + " " + .headRefOid + " " + .headRefName + " " + .headRepositoryOwner.login + "/" + .headRepository.name')" \
	  || { echo "make merge-gate: PR #$(PR) not found (gh pr view failed); pass the number, e.g. PR=3631" >&2; exit 1; }; \
	set -- $$spec; state="$$1"; head_sha="$$2"; head="$$3"; head_repo="$$4"; \
	if [ "$$state" != "OPEN" ]; then \
	  echo "make merge-gate: PR #$(PR) is $$state, not OPEN; only an open PR can be re-armed" >&2; exit 1; \
	fi; \
	repo="$$(gh repo view --json nameWithOwner --jq .nameWithOwner)" || repo=""; \
	fast_rc=0; \
	fast_out="$$(python3 "$(FAST_GATE_HELPER)" --local --event pull_request --repo "$$repo" \
	  --pr "$(PR)" --head-sha "$$head_sha" --head-repo "$$head_repo" 2>&1)" || fast_rc=$$?; \
	if [ "$$fast_rc" = 0 ]; then \
	  printf '%s\n' "$$fast_out" | sed -n '/^FAST-CI/{p;q;}'; \
	elif [ "$$fast_rc" = 3 ]; then \
	  echo "WARNING: could not confirm fast CI locally; arming anyway, the runner's precondition still fails closed: $$(printf '%s\n' "$$fast_out" | sed -n '/^FAST-CI/{p;q;}')" >&2; \
	else \
	  echo "make merge-gate: NOT ARMED on PR #$(PR) ($$head_sha); no label changed. Arming now would only produce a red 'PRECONDITION NOT MET' gate." >&2; \
	  printf '%s\n' "$$fast_out" >&2; \
	  echo "  wait for CI Gate (gh pr checks $(PR) --watch, or a monitor), then re-run: make merge-gate PR=$(PR)" >&2; \
	  exit 1; \
	fi; \
	if [ "$(I_KNOW_A_GATE_RUN_EXISTS)" = "1" ]; then \
	  echo "WARNING: I_KNOW_A_GATE_RUN_EXISTS=1: existing-gate lookup did not run (skipped); intentionally arming without duplicate detection" >&2; \
	else \
	advisory_helper="$(MERGE_GATE_ADVISORY_HELPER)"; \
	advisory_deadline="$$(python3 -c 'import time; print(time.monotonic() + 17)')"; \
	for active_status in queued in_progress pending waiting requested; do \
	  if active="$$(python3 "$$advisory_helper" "$$advisory_deadline" \
	    gh run list --workflow=full-suite.yml --event=pull_request --branch "$$head" \
	    --commit "$$head_sha" --status "$$active_status" --limit=1 --json databaseId,url)"; then :; \
	  else \
	    if printf '%s\n' "$$active" | grep -Eiq 'HTTP 401|bad credentials|unauthori[sz]ed|authentication failed' \
	      || { printf '%s\n' "$$active" | grep -Eiq 'HTTP 403' && ! printf '%s\n' "$$active" | grep -Eiq 'rate.?limit'; }; then \
	      echo "make merge-gate: existing-gate lookup auth/permission failure: $$active; no label changed" >&2; exit 1; \
	    fi; \
	    if printf '%s\n' "$$active" | grep -Eiq 'rate.?limit|HTTP 429|HTTP 5[0-9][0-9]|timed? out|timeout|network|connection|no response|API unavailable|error connecting|no such host|TLS handshake|EOF' || [ -z "$$active" ]; then \
	      echo "WARNING: existing-gate lookup unavailable after bounded retry ($$active_status): $${active:-no response}; proceeding to arm without duplicate detection; manual recovery for an unusable lookup or owner-diagnosed stuck/invalid run: make merge-gate PR=$(PR) I_KNOW_A_GATE_RUN_EXISTS=1" >&2; \
	      break; \
	    fi; \
	    echo "make merge-gate: cannot check existing $$active_status gates (unrecognised response): $$active; no label changed; lane-owner manual recovery only: make merge-gate PR=$(PR) I_KNOW_A_GATE_RUN_EXISTS=1" >&2; exit 1; \
	  fi; \
	  active="$$(printf '%s\n' "$$active" | jq -er 'if type == "array" and all(.[]; type == "object" and (.databaseId | type == "number") and (.url | type == "string" and length > 0)) then (.[0] // empty | "\(.databaseId) \(.url)"), "" else error("malformed run response") end')" \
	    || { echo "make merge-gate: malformed existing-gate response; no label changed; lane-owner manual recovery only: make merge-gate PR=$(PR) I_KNOW_A_GATE_RUN_EXISTS=1" >&2; exit 1; }; \
	  if [ -n "$$active" ]; then \
	      echo "make merge-gate: refusing to arm PR #$(PR): $$active_status gate run $$active already exists for $$head_sha" >&2; \
	      echo "  follow that run; intentional duplicate only: make merge-gate PR=$(PR) I_KNOW_A_GATE_RUN_EXISTS=1" >&2; \
	      exit 1; \
	  fi; \
	done; \
	fi; \
	newest="$$(gh run list --workflow=full-suite.yml --event=pull_request --branch "$$head" --limit 20 \
	  --json databaseId,headSha,status,conclusion,attempt,url \
	  | jq -r --arg sha "$$head_sha" '[.[] | select(.headSha == $$sha)] | .[0] | select(. != null) | "\(.databaseId) \(.status // "-") \(.conclusion // "-") \(.attempt // 0) \(.url // "-")"')" || newest=""; \
	prev="$${newest%% *}"; \
	if [ -n "$$newest" ] && [ "$(MERGE_GATE_FRESH)" != "1" ]; then \
	  set -- $$newest; rr_id="$$1"; rr_status="$$2"; rr_conclusion="$$3"; rr_attempt="$$4"; rr_url="$$5"; \
	  if [ "$$rr_status" = completed ] && case "$$rr_conclusion" in failure|cancelled|timed_out) true;; *) false;; esac; then \
	    if rr_err="$$(gh run rerun "$$rr_id" --failed 2>&1)"; then \
	      rr_now=""; i=0; \
	      while [ $$i -lt 12 ]; do \
	        i=$$((i + 1)); \
	        rr_now="$$(gh run view "$$rr_id" --json attempt --jq .attempt 2>/dev/null)" || rr_now=""; \
	        if [ -n "$$rr_now" ] && [ "$$rr_now" -gt "$$rr_attempt" ] 2>/dev/null; then break; fi; \
	        rr_now=""; sleep 5; \
	      done; \
	      if [ -z "$$rr_now" ]; then \
	        echo "make merge-gate: gh accepted 'gh run rerun $$rr_id --failed' but the run's attempt did not move past $$rr_attempt within 60 s; no label changed" >&2; \
	        echo "  check: gh run view $$rr_id; a fresh run instead: make merge-gate PR=$(PR) MERGE_GATE_FRESH=1" >&2; \
	        exit 1; \
	      fi; \
	      echo "path: RERUN-FAILED (run $$rr_id was $$rr_conclusion on $$head_sha; attempt $$rr_attempt -> $$rr_now; passing shards kept, failed/cancelled shards and the aggregate re-run; no label changed)"; \
	      echo "re-armed the merge gate on PR #$(PR) ($$head)"; \
	      echo "  run:    $$rr_url"; \
	      echo "  follow: gh run watch $$rr_id --exit-status"; \
	      echo "  checks: gh pr checks $(PR)"; \
	      exit 0; \
	    fi; \
	    echo "path: FRESH (fallback): 'gh run rerun $$rr_id --failed' refused: $$(printf '%s' "$$rr_err" | tr '\n' ' ')" >&2; \
	  else \
	    echo "path: FRESH: newest gate run $$rr_id on $$head_sha is $$rr_status/$$rr_conclusion, not a completed failure/cancel to re-run"; \
	  fi; \
	elif [ "$(MERGE_GATE_FRESH)" = "1" ]; then \
	  echo "path: FRESH: MERGE_GATE_FRESH=1 asked for a whole new run"; \
	else \
	  echo "path: FRESH: no earlier gate run on $$head_sha (new head, or none listed)"; \
	fi; \
	since="$$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	gh label create ready-to-merge --color 0E8A16 \
	  --description "Run the full-suite merge gate on this PR" 2>/dev/null || true; \
	if gh pr view "$(PR)" --json labels --jq '.labels[].name' | grep -qx ready-to-merge; then \
	  gh pr edit "$(PR)" --remove-label ready-to-merge >/dev/null \
	    || { echo "make merge-gate: could not remove ready-to-merge from PR #$(PR); with the label still on, the add below is a no-op, no labeled event fires and no run starts" >&2; exit 1; }; \
	  sleep 3; \
	fi; \
	gh pr edit "$(PR)" --add-label ready-to-merge >/dev/null; \
	run=""; i=0; \
	while [ $$i -lt 12 ]; do \
	  i=$$((i + 1)); \
	  run="$$(gh run list --workflow=full-suite.yml --event=pull_request --branch "$$head" --limit 20 \
	    --json databaseId,url,headSha,createdAt \
	    | jq -r --arg sha "$$head_sha" --arg since "$$since" --arg prev "$$prev" \
	      '[.[] | select(.headSha == $$sha and .createdAt >= $$since and ((.databaseId | tostring) != $$prev))] | .[0] | select(. != null) | "\(.databaseId) \(.url)"')" || run=""; \
	  if [ -n "$$run" ]; then break; fi; \
	  sleep 5; \
	done; \
	if [ -z "$$run" ]; then \
	  echo "make merge-gate: armed ready-to-merge on PR #$(PR) ($$head), but no NEW full-suite pull_request run for $$head_sha appeared within 60 s; nothing would follow" >&2; \
	  echo "  check: gh run list --workflow=full-suite.yml --branch $$head --limit 5" >&2; \
	  echo "         (a GH_TOKEN that is an Actions token starts no workflow run from the edit)" >&2; \
	  echo "         gh pr checks $(PR)" >&2; \
	  exit 1; \
	fi; \
	echo "re-armed the merge gate on PR #$(PR) ($$head)"; \
	echo "  run:    $${run#* }"; \
	echo "  follow: gh run watch $${run%% *} --exit-status"; \
	echo "  checks: gh pr checks $(PR)"

# Run type checking with pyright
#
# Through `scripts/run_bounded.py`, not a bare `timeout`, and never unbounded.
# pyright is a Python wrapper around an npm/node analyzer that runs as a
# SEPARATE process, and the fleet has shown analyzers re-parented to launchd
# holding 1-2 GB each, one alive 81 minutes after its parent died. The wrapper
# puts the command in its own process group and signals the whole group on every
# exit path — including the two a bare `timeout` cannot cover: a descendant alive
# when the leader exits by itself, and a group that ignores SIGTERM (measured over
# a SIGTERM-ignoring tree: `timeout 3` fires at 3 s and then WAITS THE TREE OUT —
# 30 s for a 30 s tree, 300 s in an earlier run for a 300 s one — where the
# wrapper's SIGKILL escalation cleared the same tree in 5 s with `--grace 2`; the
# shipped `--grace` default of 10 takes ~13 s for it).
#
# The bound is generous on purpose: a whole-tree pyright measures 508 s quiet and
# 1170 s under load on this fleet, so a bound mirroring ci.yml's
# `timeout-minutes: 15` — which also covers checkout, install and the protocol-sync
# step — would red a gate CI passes. Timing out a legitimately slow host is worse
# than waiting for it, and the bound is overridable for a machine that needs more:
# `make type-check BOUND_TIMEOUT=3600`.
#
# Node heap headroom: whole-tree pyright runs the real analyzer in a node child
# whose default V8 old-space cap is ~4 GB (4192 MB measured on this host), and a
# bare local run can cross it under fleet load — measured: OOMed ~116 s in,
# `rc=250` out of the pyright wrapper. ci.yml's type-check job sets
# `NODE_OPTIONS=--max-old-space-size=8192` for the same reason (its 16 GB runner
# OOMed at heap 3885 MB, and later at 6 GB; CI's cap is larger than this local
# one on purpose, local runs stay memory-bounded). run_bounded sizes node's
# heap for BOTH this recipe and the scoped runner, raising a smaller caller cap
# without lowering a larger operator-set value; its constant is guarded by
# tests as a floor that ci.yml must not fall below.
BOUND_TIMEOUT ?= 1800

# --contract=command-status: the gate needs pyright's STATUS, not a cleanup
# certificate, and cleanup-required refuses before spawn on Darwin (no
# authoritative census backend). command-status still enforces the memory grant
# and sweeps the owned group; it never certifies cleanup (docs/design/run-bounded-contract.md).
type-check: ## Run type checking with pyright
	.venv/bin/python scripts/run_bounded.py --contract=command-status --timeout $(BOUND_TIMEOUT) -- .venv/bin/python -m pyright --pythonpath .venv/bin/python .

# Build the OSWorld V2 evaluation adapter: lock, wheel, and the workspace
# materialisation command. Deliberately NOT wired into CI's default job — the
# workspace step needs a human-accepted gated HF dataset and an HF_TOKEN, so
# this is a developer/operator command, not a gate.
adapter-osworld: ## Build the OSWorld V2 adapter wheel and print workspace steps
	cd benchmarks/osworld_v2_adapter && uv lock && uv build --wheel --out-dir dist/
	@echo "Wheel built under benchmarks/osworld_v2_adapter/dist/."
	@echo "Materialise the workspace (needs HF_TOKEN) with:"
	@echo "  python scripts/build_osworld_adapter.py --benchmark-release osworld-v2-2026.08.08 --out <workspace>"

# Run security audit with pip-audit
security: ## Run security audit with pip-audit
	pip-audit

# ============================================================================
# Cleanup Commands
# ============================================================================
# Clean up generated files and directories
clean: ## Clean up generated files
	rm -rf $(COVERAGE_DIR)
	rm -rf .pytest_cache
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# ============================================================================
# Help Command
# ============================================================================
# Display help information about available commands
help: ## Show this help message
	@echo "Local Operator Makefile Commands:"
	@echo
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
