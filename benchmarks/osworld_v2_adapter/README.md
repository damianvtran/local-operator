# OSWorld adapter for local-operator

A separately distributed evaluation adapter behind local-operator's verified
adapter boundary. The checked-in default manifest pins OSWorld 2.0
(`osworld-v2-2026.08.08`); the runner also supports [explicit OSWorld 2.1 release selection](#action-pacing-and-protocol-comparison).
The cloud-free slice — the complete adapter plus a `FakeProvider`,
proved end to end through the real `EpisodeRunner` with zero AWS spend — is
what CI exercises. `providers/aws.py` is the production backend: it launches
the guest on EC2 with boto3, leases it with an EventBridge TTL schedule, and
hands the instance to upstream's `DesktopEnv`. The published
[OSWorld 2.1 results and replay kit](../osworld_2_1/README.md) is separate from
this runnable adapter.

**This wheel drives no model and opens no sessions.** It is the environment
side of an episode — VM/guest plumbing, the providers, observation capture,
scoring — while the model side is `scripts/run_episode.py`, whose two
engagement arms (the reply-channel loop, and the SDK session arm,
`--engagement session`) are documented in `docs/benchmarks/osworld_2/README.md`
under "Engagement arms: reply and session". The harness surface this package
imports is the evaluation protocol boundary
(`local_operator.evaluation.adapters.api` and its siblings, `evaluation.protocol`,
`evaluation.evidence.models`, `evaluation.action_surface`, `evaluation.lifecycle`)
plus `local_operator.computer_input` and `local_operator.helpers` — by design:
session construction belongs to the driver process, never to the isolated
adapter worker.

## Retaining score diagnostics after a run

A selective seal that keeps `outcome.json` and events but drops the artifact
store can leave `score.details` pointing at bytes that disappear when the raw
run is cleaned up. `scripts/retain_score_detail.py` projects just that reference.
It uses the existing `EvidenceArtifactRef` digest and byte count, requires a
regular file at `artifacts/<lowercase-sha256>`, checks size and SHA-256, and
copies the exact bytes without overwriting anything. Its 1 MiB ceiling matches
OSWorld's scorer limit. Enable it only for finalized outcomes from a scorer
known to emit scrubbed `application/json` detail: a matching hash is not a
redaction or authenticity check. Do not feed it agent-supplied outcomes or paths.

For an operator-owned, post-exit campaign sealer, stage the helper next to the
sealer **after the active wave**. Both run on the ambient POSIX Python; no
adapter or harness install is needed. Keep the existing skip for already-sealed
bundles. Only after the normal outcome/events/judge directory rename **and**
successful results-ledger append, add this optional step (`sys` is the standard
library module):

```python
try:
    from retain_score_detail import publish_score_detail
except ImportError:
    print("   sealed: WARNING: optional score detail helper unavailable", file=sys.stderr)
else:
    publish_score_detail(outcome, run_dir, sealed_dir)
```

Here `outcome` is the parsed copied `outcome.json` (or `None` if there is no
outcome), and `run_dir` is the caller-owned run root, **not** the episode bundle
under `run_dir/evidence/`. The run-level `run_dir/artifacts/` is the declared
source; the helper does not search other locations. Within the caller-owned
`sealed_dir`, let only this helper create the `score-detail` child. It prepares
the receipt and any verified bytes in private staging and renames them into
place together. If that step raises an I/O error, it warns without logging
paths or content, and leaves the primary seal and ledger alone. It does not
replace an existing `score-detail` entry or backfill previously sealed bundles.

`score-detail/score-detail-receipt.json` records `retained`, `missing` (no
reference or no referenced file), or `refused` (with a reason, but no diagnostic
content). Retained bytes are under `score-detail/artifacts/<sha256>`. Keep this
private: the helper never enumerates or captures screenshots, process logs,
guest outputs, or other artifacts. This is a selective diagnostic capsule, not
full evidence verification, a new score, or a way to regrade stateful tasks
after the guest is gone.

Synthetic filesystem checks, from the repository root:

```sh
python3 -I -B -m unittest discover -s benchmarks/osworld_v2_adapter/scripts -p test_retain_score_detail.py -v
```

## Guest-local action-server supervision

During allocation, after disk preparation and **before task setup**, the adapter
uses the existing `/execute` endpoint to configure the action server's existing
private systemd service. Installation does not restart or signal a healthy
server. Discovery follows only the command's `/proc` ancestry and cgroup;
MainPID must be the server itself, stderr must already go to the journal, and
services with desktop-affecting start/stop hooks are refused. The effective
systemd configuration is verified after reload and on idempotent re-entry:
oneshot/unloaded units, an overridden restart policy or capture hook, nonempty
`RestartPreventExitStatus` exclusions, `ExitType=cgroup`, and service sandboxes
that could prevent diagnostic writes are refused. Existing exit-status exclusions
are not erased: their intent is unknown. Successful installation requires the
effective `RestartPreventExitStatus` to be empty and `ExitType` to be `main`. Shell/session-scope
launches and unsupported guests remain unchanged. No SSH, SSM or new credentials
are used; privilege escalation is the existing guest-preparation ladder.

`guest-supervisor-setup.json` records either `status: supervised` and the unit,
or **`status: supervision unavailable` with a reason**, once per provider. This
is an optional capability, never an allocation gate. The real benchmark AMI's
service layout is an **unverified deployment prerequisite** until that setup
record is inspected on a live run; cloud-free tests do not establish AMI coverage.

The systemd drop-in sets `Restart=always`, a one-second backoff and a three-start
per-hour limit (including starts already counted by systemd). Once the limit is
hit the unit stays failed; the adapter never resets it. `KillMode=process`
prevents service restarts from killing desktop applications descended from old
server requests. A fixed root-owned `ExecStopPost` helper retains the previous
process's `EXIT_CODE`, `EXIT_STATUS` (including signal names), `SERVICE_RESULT`
and a bounded journal tail in `/var/lib/lop-action-supervisor/<unit>.json`.
The exit fields are written before querying the journal; a journal failure retains
them and marks `journal_tail_status: unavailable`. The file is an initialized
`schema_version: 1` envelope containing `records`, the installation's
`baseline_nrestarts` / `baseline_active_enter`, and a total `captured_exits` count.
Reports independently query systemd's `NRestarts` and
`ActiveEnterTimestampMonotonic` and include them as `systemd_nrestarts` /
`systemd_active_enter`. A valid empty history proves no restart only when the
manager's generation still matches that baseline. A counter/history mismatch or
an activation change without a capture forces a fresh binding and records
`receipt_unavailable` with `receipt_failure: systemd_generation_disagreement`.
Thus ENOSPC/EROFS before the helper's first write cannot silently authorize input
against the old screen. Manual restarts/counter resets that cannot be correlated
also fail closed; this mechanism never resets systemd's counters. Only four records and 4096 tail characters per record are retained. This helper
writes harness diagnostics only; it does not touch desktop or task paths.

Before each action and observation the adapter checks for a new restart receipt.
A failed receipt read is retried once; if still unavailable, remaining input is
skipped and a fresh observation is required, just as for a restart. Evidence
marks `receipt_unavailable` and `read_failed`; failed reads never authorize input
on the old binding. Secret-withheld record payloads are marked `records_withheld`,
not silently represented as clean empty histories. A recovered action batch is **not replayed**: its remaining input is skipped and
the adapter returns a newly read observation, establishing a fresh binding before
more input can be accepted. Ambiguous failed input stays explicitly ambiguous in
`guest-supervisor-recovery.json`; recovery does not claim it was unapplied.
Recovery evidence includes the restart ID, exit status and secret-scrubbed stderr
tail. A bounded recovery wait ends a still-unreachable episode through the usual
guest-down diagnostics when the server ANSWERED but would not serve. When every
probe failed on the connect instead, the wait is what decides: the action is
attempted under the transport classifier rather than refused unseen. That
exhaustion record lists every probe's verdict (`probe_outcomes`), each entry
carrying `answered` plus either the transport `delivery`/`kind`/`errno`/
`error_class` or the `status` the server answered with, and its own `at_s` /
`timeout_s` -- so a future loss says WHICH element of the host-to-guest path
failed rather than only that it did. The record also states `budget_s`,
`probe_timeout_s` and `waited_s`, which is what distinguishes "gave up while
busy" from "wedged".
The last retrieved records are retained; the final
crash-loop record may exist only on the guest when the sole HTTP transport stays
down, and the evidence explicitly marks it **not retrieved**, not as a known
exit cause. A genuinely stopped EC2 instance is still reported as such by the
existing health probe.

## Guest-down health evidence

After an execute connection failure whose readiness check also fails, the AWS
provider saves `guest-health-execute.json` beside `guest-preparation.json` in the
episode cache. One shared four-second budget covers the EC2 instance-state
lookup and, only for a running instance, one read-only command over the existing
control-server transport. The command reports root disk free/total bytes,
`/proc/meminfo` memory/swap counters, and whether the action-server port has a
listening socket. No process arguments, environment values or arbitrary guest
output are retained. Probe errors/timeouts do not replace the original action
outcome; terminal diagnostics distinguish an absent/stopped/terminated instance
from a running instance whose guest channel cannot answer.

This evidence does **not** establish an independent recovery channel: the
adapter currently has neither SSH credentials nor an SSM-agent/service-unit
contract. The command endpoint is hosted by the same action server, so a dead
server cannot be restarted through it. An unreachable guest is not proof that
the service process is absent. No restart or successful recovery is claimed.
The existing console capture remains complementary out-of-band evidence.

## Why it is its own distribution

The adapter imports `local_operator.evaluation.adapters.api`, so it is coupled
to the harness protocol version and lives in-tree. But
`discovery.distribution_digest` pins the adapter by verifying every RECORD row
of the installed wheel — so it must be a *separate* distribution, or every
harness release would invalidate the adapter pin. Isolation comes from the
wheel + digest + isolated worker, not from the source's location.

## Computer input capability

The current source uses RPC 1.6 and explicitly advertises clipboard `paste_text`
with caller-chosen keys and overwrite policy. Native `type` remains ASCII-only
on this backend; Unicode requires the explicit paste action, never an automatic
fallback. See [the negotiated computer-input contract](../../docs/benchmarks/computer-input.md)
for limits, clipboard ownership, application semantics and frozen-environment
compatibility. Historical 0.1.1 environment examples below are not migration
instructions: new proofs need a newly built wheel and exact selector pins.

## Simulator answer ownership

RPC 1.6 advertises
`ask_user_answer_owner="adapter"` separately from `ask_user` support. The runner
locally registers the question, sends one existing `ask_user_exchange` request
with `answer=null`, and the adapter calls `provider.respond(prompt)` once. Only
the bounded, nonempty public reply returns, bound by `ask_id` and a canonical
request digest (episode, ask identity, exact prompt). Simulator profiles and
evaluator state never enter host model context. A missing simulator or provider
refusal cancels unscored, without publishing an answer. Explicit host responder
overrides are rejected before prepare; there is no host finish RPC or second
generation. Ambiguous generation timeouts poison the worker and require rescue,
never automatic regeneration.
Generic migrated adapters default to `ask_user_answer_owner="host"`; their
existing responder path is preserved, but refusal cannot publish a supplied
answer. Accepted exchanges still produce the ordinary public response artifact,
asking-turn `ask_answer`, and next model input before executing the ask batch.
RPC 1.5/1.6 mixtures fail negotiation before allocation. Build and pin a new
wheel/selector together; do not modify frozen environments or rescue pins.
This source change does not itself bump the distribution or publish an artifact.
See [offline answer-path verification](../../docs/benchmarks/adapter-user-answers.md)
for the baseline reproduction, installed-worker proofs, and release limitations.

## Prerequisite: the gated inputs, in a DURABLE root

OSWorld 2.0's 108 task classes and its 4.2 GB of assets are **gated** Hugging
Face datasets (`xlangai/osworld_v2_tasks`, `xlangai/osworld_v2_assets_gated`).
A human accepts the terms once and fetches them, together with the OSWorld
checkout at the pinned commit, into an **inputs root**:

```
$OSWORLD_INPUTS_ROOT/            (default ~/worktrees/osworld)
├── prepared/                    xlang-ai/OSWorld-V2 at d578d2d4 (git checkout)
│   └── benchmark_releases/osworld-v2-2026.08.08.json
└── gated/
    ├── tasks/task_*.py          108 task modules
    ├── tasks/manifests/task_hashes.json
    ├── manifests/assets.json    per-file sha256 of the asset snapshot
    └── assets/                  4.2 GB, served to the guest via OSWORLD_FILE_BASE_URL
```

**Never put the inputs root, the workspace, or a run's output under `/tmp`.**
macOS purges `/private/tmp` on disk pressure and on a periodic sweep with no
warning; a purge mid-run destroyed a previous paid pilot's prepared checkout,
its assets, its output directory, and left an EC2 instance running.

The build script (below) verifies every input against the committed pin
`config/release-v2026.08.08.json` — release manifest sha, task-hash manifest
sha, every task file sha, task count, prepared checkout commit — and refuses
(exit 4, naming the path) on any mismatch. It never downloads. The assets are
**not** copied into the workspace (the workspace cap is 4 GiB); the workspace
records their manifest sha in `inputs.json`, and the adapter re-verifies the
live root against it at every `reset_start`.

## Runtime helper packaging and pre-allocation checks

Upstream's pinned `osworld` wheel explicitly excludes `evaluation_examples`,
but 16 of the 108 release tasks import its runtime helper. Task 010 therefore
failed at `vendor_bridge.instantiate_task` before model spend, but **after** VM
allocation. A working task 001 was not evidence of complete dependency packaging.

The adapter wheel now owns the exact upstream namespace and three-file runtime
closure: `evaluation_examples/__init__.py`, `task_class/__init__.py`, and
`task_class/generated_task_utils.py`. They are byte-identical git objects from
`d578d2d4e0dc82b43e270fdaa7fa89d9708cd154`, with SHA-256s in the wheel's
`evaluation_examples/UPSTREAM.json` and the upstream Apache license in
`OSWORLD-LICENSE` (also included in wheel metadata). The helper SHA-256 is
`cf0945bc4cd15253631f41dfcd96ca0874116523f07fc34989cce2f23df1bbb0`.
All three Python files and provenance are covered by the adapter's RECORD and
`package_digest`. Do not reformat vendored source, install a namespace alias,
add `PYTHONPATH`, or copy gated task classes into this package. To update the
closure, audit all pinned task AST imports plus helper imports, copy the exact
required upstream git objects and package ancestors, update provenance, and
repeat the isolated import census. A release change is not a wildcard copy of
`evaluation_examples` (which also contains task classes and setup scripts).

Only when an AWS episode names its task at `reset_start`, before constructing
or allocating its provider, the adapter parses that task and the packaged helper
closure. Missing mandatory distributions or upstream runtime modules fail
locally. This does not execute task code, import dependency package initialisers,
run setup/evaluate, or scan anything on normal CLI/TUI startup. Stdlib imports
are admitted; `TYPE_CHECKING` bodies are skipped; imports guarded by an import
error handler are optional by upstream's contract. Third-party dynamic aliases
(such as `requests.packages`) are checked by distribution import root, not as
on-disk submodules. For pinned upstream package `from` imports, initializer
source declarations distinguish required child modules from ordinary exported
values; explicit re-exports also require their providing module. Initializers
are parsed, never executed. This cheap static presence check is not a general
Python execution or evaluator-correctness proof.

The release census has 94 mandatory module paths with no missing dependency in
the locked environment. Task 057 alone names absent `lpips`/`torch`, inside an
explicit `try/except Exception` fallback; they are **optional**, not grounds to
exclude that task or install heavyweight packages for tasks 010/080/103. All 108
task modules loaded in a fresh isolated subprocess with network and process
execution denied, inert controller settings, and no setup/evaluate calls.

## Instruction lifecycle: deferred metadata, one post-reset read

OSWorld task modules are not uniformly literal about their instructions: some
compute the text from profile/setup state, so a static parse can only see a
helper call or an imported name where the text should be. Two wrong answers
are available -- refusing the module, or folding a literal skeleton -- and
both have been ruled out. The static parse now DEFERS the instruction:
`TaskDescriptor.instruction` is `None` with `instruction_static=False`, and
nothing is executed (the AST walk is a data decision, never an interpreter).
Deferral is scoped to exactly this one field: every decision field --,
including any that references the instruction symbol -- still refuses when
it cannot resolve, before allocation, as before. The deferred descriptor is
evidence metadata only; no consumer feeds it to a model.

The authoritative text is read ONCE, after a successful `reset`, through
upstream's own accessor (`DesktopEnv._task_get(task_config, "instruction")`;
desktop_env.py:222-231 on the v2.1 pin, :217 on the 2.0 checkout). This is
deliberately not `env.instruction`: `_set_task_info` caches the mapping value
BEFORE setup, and `_get_obs` keeps serving that cache, so a profile-dependent
task's reset frame would carry the stale pre-setup text. The post-setup read
is what the published hybrid baselines use. The value is stored on the
provider and served on every observation (the observation builder only uses
it on sequence 0); the accessor is never called per frame.

A missing, blank or unreadable instruction is a REFUSAL, not a fallback: the
provider raises `InstructionUnavailable` inside `allocate` (the getter's own
exception is chained), and the adapter's initial-text gate independently
refuses any reset observation whose text is absent or blank. Both land before
the first model request, so an episode that cannot honestly show its task
fails as an apparatus error with `binary=None` -- never a scored 0, and never
the static descriptor or the stale cache in the model's context. The task
import trust boundary is unchanged: task modules still import ONLY in the
authorized adapter worker after the cleanup plan is durable (see the module
docstring of `taskfile.py`); deferral is not a sandbox and does not weaken
that boundary.

Neutral acceptance for this lifecycle (no VM, no model, no network):
`test_taskfile.py` pins the deferral and the strictness of everything else;
`test_aws_provider.py` pins the changing mapping value (post-setup text wins
the stale cache), the single read, and the None/blank/exception refusals;
`test_fake_end_to_end.py` drives the REAL adapter through the REAL
`EpisodeRunner` and pins that the full text reaches the first model request
and that a text-less reset fails before any model call with an unscored
crash artifact.

## Build, lock, install

```sh
cd benchmarks/osworld_v2_adapter

# 1. lock (in the source tree). The committed uv.lock pins the harness; bump
#    it so the locked local-operator is not the stale 0.44.26 (which predates
#    schema 1.2 the worker speaks).
uv lock --upgrade-package local-operator   # writes uv.lock (committed)

# 2. build the adapter wheel, including the pinned runtime helper closure.
#    No harness release/publish is needed for this adapter-only rebuild.
uv build --wheel --out-dir dist/

# 3. create the dedicated interpreter + install the locked set.
#    --copies is REQUIRED (python_executable must be a real file, not a
#    symlink — discovery._symlink_free), but current uv's `venv` has NO
#    `--copies` flag (that is uv pip's install link-mode). Use the stdlib
#    venv, which DOES copy. `--without-pip` because uv pip installs the rest
#    and the uv-managed interpreter's ensurepip can SIGABRT on macOS.
#
#    Invoke the venv module through the interpreter's REAL path, never through
#    a ~/.local/bin shim: venv records the invoking argv[0]'s directory as
#    `home` in pyvenv.cfg, and step 3a resolves libpython relative to it. A
#    shim directory holds no lib/, so the copy silently finds nothing.
VENV=/opt/lop-adapters/osworld-v2/0.1.1/venv
WS=~/worktrees/osworld/workspaces/0.1.1/workspace   # the digest-pinned dir itself
BASE=$(python3.12 -c 'import sys; print(sys.base_prefix)')   # e.g. ~/.local/share/uv/python/cpython-3.12.13-...
"$BASE/bin/python3.12" -m venv --copies --without-pip "$VENV"

# 3a. copy libpython beside the interpreter. REQUIRED on macOS and easy to
#     miss: `--copies` copies the python binary but NOT the shared library it
#     links, and the copied binary keeps `@rpath/libpython3.12.dylib` with an
#     rpath of `<venv>/lib`. Without this the interpreter aborts on every
#     invocation with "Library not loaded" (dyld) / SIGABRT, and uv reports
#     the opaque "Failed to inspect Python interpreter". A framework or
#     system python that links libpython by absolute path does not need it;
#     the uv-managed CPython this recipe uses does.
#     The copy is allowed to fail (a python that needs no dylib has none to
#     copy); the -V beside it is the real check and catches a genuine miss.
cp "$BASE/lib/libpython3.12.dylib" "$VENV/lib/" 2>/dev/null || true   # macOS only
"$VENV/bin/python3.12" -V   # must print the version, not abort
# (The single-wheel --no-deps install that used to follow belongs to the
#  superseded step 3b below: use scripts/build_osworld_arm.py, which installs
#  both wheels against a resolved closure.)

# 3b. install the locked set. SUPERSEDED -- read this before copying it.
#     The recipe that used to sit here was
#         uv export --frozen --no-emit-project --extra osworld --no-hashes \
#             -o "$VENV/build/requirements.locked.txt"
#         sed -i '' 's/^local-operator==.*/local-operator==<harness version>/' ...
#         uv pip install --no-deps --python "$VENV/bin/python3.12" \
#             -r "$VENV/build/requirements.locked.txt"
#     and it is exactly how main16 ended up with a missing `miniaudio`: a frozen
#     export replays the rows the LOCK knew about, `--no-deps` installs them
#     without resolving anything, and a harness that has since added a mandatory
#     dependency produces an arm whose own requirement is unmet. The sed also
#     rewrote evidence.
#
#     Use scripts/build_osworld_arm.py instead: it re-resolves the closure under
#     the committed overrides, keeps the raw pip-check output, and admits or
#     refuses the result under the reviewed policy --
#         python scripts/build_osworld_arm.py --source-sha <40-hex-main-commit> --plan ...
#         python scripts/build_osworld_arm.py --source-sha <40-hex-main-commit> \
#             --out <new arm dir> --execute --plan ...
#     See docs/benchmarks/osworld_2/arm-build.md for the sequence, the receipts
#     and what a build does NOT prove. Steps 3/3a above remain the venv recipe
#     the tool implements.

# 4. compute package_digest FIRST: it digests the installed wheel's RECORD and
#    does not depend on the workspace, while step 5's --package-digest does
#    depend on it. (Computing it after the build is what forces a second
#    build with the real value.)
PKG=$("$VENV/bin/python3.12" -c '
from pathlib import Path
from importlib.metadata import PathDistribution
from local_operator.evaluation.adapters.discovery import distribution_digest
import sysconfig
sp = Path(sysconfig.get_paths()["purelib"])
di = next(sp.glob("lop_osworld_v2_adapter-*.dist-info"))
print(distribution_digest(PathDistribution(di)))
')
echo "package_digest   $PKG"

# 5. materialise the workspace from the verified inputs root (no download;
#    writes adapter-release.json, benchmark_release.json, task_hashes.json,
#    adapter-provider.json, inputs.json, tasks/, all read-only).
#    --out is the WORKSPACE directory itself, not its parent: it is what the
#    selector's `workspace` field and workspace_digest address. Keep the
#    selector and build-output.json in the parent so they are not inside the
#    digest they describe.
#    Run it with the venv's interpreter (it imports the harness). --version
#    defaults to the adapter's own pyproject version and REFUSES a value that
#    disagrees with it unless --allow-version-mismatch is passed.
"$VENV/bin/python3.12" ~/local-operator/scripts/build_osworld_adapter.py \
    --benchmark-release osworld-v2-2026.08.08 \
    --inputs-root ~/worktrees/osworld \
    --package-digest "$PKG" \
    --out "$WS"

# 6. the remaining digest the AdapterSelector needs (release_digest is printed
#    by step 5 and written into adapter-release.json).
"$VENV/bin/python3.12" -c "
from local_operator.evaluation.adapters.discovery import workspace_digest
print('workspace_digest', workspace_digest('$WS'))
"
```

`release_digest` is our attestation of the build:
`sha256("lop-osworld-v2-adapter" || version || package_digest ||
benchmark_release_name || task_hash_manifest_sha256)`, written into both
`adapter-release.json` and the selector. It ties the harness build to the
benchmark release — the claim a leaderboard number must carry.

## One-time AWS prerequisites (operator, by hand, never automated)

The provider creates instances, volumes and one TTL schedule per episode. It
does NOT create IAM roles or security groups; those are one-time human steps.

1. **TTL role** → infra `AWS_SCHEDULER_ROLE_ARN`. A role trusted by
   `scheduler.amazonaws.com` (with an `aws:SourceAccount` condition) whose only
   permission is `ec2:TerminateInstances` on instances where
   `aws:ResourceTag/lop:adapter = osworld-v2`. The provider creates the schedule
   **immediately after `run_instances`, before waiting for readiness**, and a
   failure to create it terminates the instance and fails the episode — never a
   warning. Because the role is tag-scoped, the adapter tag MUST be on the
   instance at creation (it is, via `TagSpecifications`).
2. **Security group** → infra `AWS_SECURITY_GROUP_ID`. A pre-existing group in
   the default VPC allowing inbound TCP **5000** (guest control), **5910** (VNC,
   optional) and **9222** (Chrome DevTools) from the controller's current
   `/32`. The adapter does not create or repair groups yet; a residential or
   VPN address that changes mid-run makes the guest unreachable (see the
   previous pilot's "controller IP drift"). Re-check your address before a
   run.
3. **Subnet / region** → infra `AWS_SUBNET_ID`, `AWS_REGION=us-east-1`. The
   release AMI exists only in us-east-1; every client is built with an
   explicit region, so a profile whose default region differs is fine.
4. **Credentials** → secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
   (optional `AWS_SESSION_TOKEN`) in the harness credential store. Use a
   **scoped key**: `ec2:RunInstances, DescribeInstances, DescribeImages,
   DescribeVolumes, TerminateInstances, CreateTags`, `scheduler:CreateSchedule,
   DeleteSchedule, ListSchedules`, and `iam:PassRole` on the TTL role. An admin
   key works but should not be the one a worker subprocess holds.
   **Optional, read-only:** `ec2:GetConsoleOutput` and `ec2:GetConsoleScreenshot`
   let the adapter save the guest's console tail and screen when the guest goes
   unreachable (see "Lost-guest evidence" below). A key without them loses
   nothing else: the capture records `denied` and the episode proceeds.
5. **Guest settings** → infra `OSWORLD_CLIENT_PASSWORD`, `OSWORLD_FILE_BASE_URL`;
   optional `OSWORLD_INPUTS_ROOT` (default `~/worktrees/osworld`) and
   `OSWORLD_TTL_SECONDS` (default 7200). The password must be one the IMAGE
   accepts: it is what every privileged guest-preparation step escalates with
   (`sudo -n`, then this value, then upstream's documented defaults when this
   value is one of them), and a value the image rejects now **refuses the
   episode at preparation** — before the environment is built and before any
   model spend — instead of running into a guest whose root filesystem fills
   minutes later. The refusal names the failing step and this knob, and the
   partial `guest-preparation.json` stays in the episode's cache root. Optional
   `AWS_INSTANCE_TYPE`
   (purpose `benchmark_compute`) replaces the EC2 instance type for the
   benchmark VM; it **overrides a task's own `instance_type`**, because the
   task files are content-hash verified and cannot be edited to escape an
   infrastructure problem their author never saw. Omitting it reproduces the
   previous behaviour exactly. A malformed value is refused at `prepare`,
   before anything is allocated (shape only — a well-formed but nonexistent
   type still reaches `run_instances`). Reach for it when the default
   burstable `t3.xlarge` runs out of CPU credits — see "Burstable credit
   exhaustion" in `docs/benchmarks/osworld_2/README.md`.

   Optional `AWS_ROOT_VOLUME_SIZE` (purpose `benchmark_compute`, a whole
   number of GiB) replaces the root volume size for the benchmark VM. It
   follows `AWS_INSTANCE_TYPE` exactly: it **overrides a task's own
   `volume_size`**, for the same content-hash reason, and omitting it
   reproduces the previous behaviour exactly (the task's pin, else the AMI's
   own size resolved at launch). A non-integer, zero, negative, or
   out-of-range value is refused at `prepare` before anything is allocated;
   a size smaller than the AMI's own snapshot is refused at launch, with both
   numbers named, because establishing that floor needs a `describe_images`
   call `prepare` may not make. Reach for it when episodes die at a
   consistent wall-clock time — see "Disk exhaustion" in
   `docs/benchmarks/osworld_2/README.md`.

   **Both values require a workspace built from adapter source that supports
   them.** The source here gained them without a version bump (the bump would
   falsify the pilot's pinned attestation), so the shipped source and the
   digest-pinned `0.1.1` wheel are different code under one version string.
   Supplying one to a build that does not declare it is refused by the runner
   before `prepare` rather than silently ignored — an ignored override would
   put a false hardware claim into a sealed bundle.
6. **Judged tasks only** → secret `OSWORLD_EVAL_MODEL_API_KEY` plus infra
   `OSWORLD_EVAL_MODEL_PROVIDER` / `OSWORLD_EVAL_MODEL_NAME` (purpose
   `benchmark_judge`). A task whose source imports the judge client is
   **refused at preflight and again at `reset_start`** without them: OSWorld's
   `llm_metrics` returns `0.0` on any exception, and the previous pilot scored
   ~17% of its suite as silent zeros that way. The key is the one secret the
   worker writes into its own environment (OSWorld reads it from nowhere
   else); it is scrubbed on `close`.

   The provider VALUE is checked too, and the check is deliberately narrow:
   the value must be a **registered** provider name, or the known alias
   `openrouter` — normalised to `openai_compatible` plus
   `https://openrouter.ai/api/v1`, with an explicitly supplied
   `OSWORLD_EVAL_MODEL_BASE_URL` always winning — and an `openai_compatible`
   value must carry an endpoint. Case and surrounding space are normalised
   before the lookup, so `OpenRouter ` is the alias rather than a refusal. With
   no endpoint it does not reach a wrong-but-loud
   failure: the vendored `OpenAIBackend` forwards no base URL, the client
   targets `https://api.openai.com/v1/`, and the 401 is swallowed into the
   same silent zero (measured against the pinned tree; refused by name before
   allocation instead). The check reads the **same two channels the
   requirement accepts**, `--infra` and `--secret`: the judge reads the
   process environment and nothing else, so a provider supplied as a secret
   ref is written there for the episode and cleared again on `close`.

   **Not** checked, because no preflight can: a stale key, a model the
   provider will not serve, an unreachable endpoint, an outage. Those pass
   every static check — they construct a backend perfectly well — and then
   fail at call time inside the judge's fail-closed `except`. Preflight proves
   the judge is *addressed*; only the run proves it *answers*.

   Spend, measured rather than assumed: one judge call **per judged
   sub-check**, and each call is retried up to
   `OSWORLD_EVAL_MODEL_RETRY_ATTEMPTS` (default 3) times on a transient error.
   `task_003` defines two sub-checks (`rainy`, `snowy`) and takes both whenever
   the corresponding composite exists — measured as two requests per episode —
   so a judged episode now spends its judge call where it previously spent
   nothing and scored 0. The call is what the judge wiring was always for, and
   it is no longer silent.

7. **Anything else the task's own source declares** → the value that requirement
   names, as a `--secret` ref or an `--infra` value (the refusal names which, and
   which substitute will also do). A task whose controller reads a value when the
   guest's task object is instantiated is **refused at `reset_start`** without it:
   after the task is parsed, before the provider is constructed, so no guest is
   ever allocated. Measured before the check existed: 44 of the release's 108
   tasks declared a value nothing supplied and no existing check covered (40 of
   them `WEBSITE_HOST_SUFFIX`), and each allocated a desktop and then died inside
   vendor code — `task_016` raised `ValueError: WEBSITE_HOST_SUFFIX must be set in
   environment variables` from `aws.py:863 _start_desktop_env`, a traceback naming
   no adapter, with an instance left to tear down. Two rules keep the refusal
   honest rather than merely fast:
   * **A value with no channel is refused whether or not it is supplied.**
     `GITLAB_PRIVATE_TOKEN` was the case: `desktop_env/controllers/gitlab.py:19-23`
     reads it through `os.getenv` at import, and this build handed the vendor only
     the env-delivery allowlist plus the provider's own credentials, so supplying
     it changed nothing. The name is now ON that allowlist
     (`vendor_bridge.SECRET_ENV_NAMES`), installed in the worker before the first
     `desktop_env` import and scrubbed on close, so the two GitLab tasks
     (`task_026`, `task_041`) run when the operator supplies the token -- the
     refusal remains for any future name with no channel.
   * **A documented substitute satisfies what it stands in for.** The pinned
     simulator resolves its key through `model_client`'s fallback chain
     (`user_simulator.respond` passes no key when it has none, and the client then
     falls back to the judge key), so a supplied judge key satisfies
     `OSWORLD_USER_SIM_API_KEY`; only the absence of both is refused.
   `GOOGLE_ACCOUNT_CREDENTIALS` is declared OPTIONAL: a search of the pinned tree
   finds the name at no call site, and a required name the apparatus cannot
   consume is the anti-pattern this table already refuses for the legacy proxy
   pair. **Needs a wheel built from this source** — it is adapter code, so a wheel
   pinned before this change keeps the old behaviour.

## How secrets reach the worker

The worker is spawned with an environment built from a closed allowlist, so
nothing ambient carries a credential. Resolved secrets travel **only** on the
private RPC pipe, on `reset_start` (the side-effect boundary) and on
`begin_rescue` (a fresh worker tearing down from a persisted descriptor). They
are never on `prepare`, never in `rescue.json`, and the AWS values never touch
`os.environ`; the provider builds its boto3 session from them directly.

On the parent side the runner resolves `EpisodeSpec.secret_refs` through an
injected `SecretResolver` (`runner/secrets.py`) **after the handshake and
before the evidence writer opens**, so every resolved value is a redaction
canary from the bundle's first byte. A missing ref fails the episode
`failed_pre_bundle` with a diagnostic naming only the ref — before `prepare`,
before any descriptor is persisted, before anything is allocated. The
credential-store resolver (`runner/host_secrets.py`) is the only runner
module besides `provider_client.py` allowed near the store.

## Action pacing and protocol comparison

The evaluation runner seals the effective `OSWORLD_ACTION_SETTLE_POLICY` in
episode infra and manifest metadata. `throughput` is the default: it preserves
the legacy one-settle-per-model-batch behavior. `paper` is an opt-in mode that
settles for 3.0 seconds after each compiled nonterminal semantic action. A
`WAIT` runs for its requested duration first, then receives a separate 3.0 s
settle; a compound compiled scroll statement is one semantic action.

Both policies retain one observation/readback after each whole model batch.
Upstream OSWorld can expose/log intermediate states between primitive actions,
so paper mode provides settle-timing parity, not exact trajectory or
observation parity. Multi-action paper batches therefore add wall time and
provider execute overhead compared with throughput mode.

For current benchmark comparisons use release `osworld-v2.1` and its 500-step
headline budget explicitly (`--benchmark-release osworld-v2.1 --max-steps 500`);
the wrapper's ordinary defaults (25 steps and the older release) are not that
protocol. Upstream has no official wall-clock cap. The local five-hour
`--max-wall-s` watchdog is operational only, and any run truncated by it is
non-comparable to an uncapped benchmark score.

## Before any new EC2 run

**Adopt in fresh builds only.** Stop dispatch on old images; this does not
retrofit controllers or change in-flight episodes. Rebuild the adapter wheel
and host together, refresh the selector/digest as above, and retain old pinned
workers for rescue. For **native OSWorld-V2** (not the adapter's sealed
DesktopEnv), stage from `3d778a3c9a34a079316f70df023b166700445792`:

```sh
# From this directory. Output must not exist; source is read-only.
python scripts/stage_aws_manager.py "$UPSTREAM/desktop_env/providers/aws/manager.py" "$OVERLAY"
```

Bake **all three** output files into `desktop_env/providers/aws/` in the new
image. Verify imported `manager.py`, `provider.py` and `_lop_fleet.py` hashes
against the overlay and record them with the run. Staging pins the manager
and sibling provider SHA-256; it does not patch a running interpreter. Start a
fresh guest per episode. Native setup retries can replace their own guest once
per predecessor ID, retaining the episode tag. Each replacement reserves another
full lease **before** terminating the old guest. Allow for these in the budget;
a refusal is an infrastructure failure, not a score. Close normally on error.
Export `ENABLE_TTL=true` and an existing `AWS_SCHEDULER_ROLE_ARN` **before**
import. Verify tagging permissions on instances and volumes, `iam:PassRole`,
and a Scheduler role allowed to terminate native guests by `osworld:run` and
`osworld:episode`, **not** the adapter-only `lop:adapter` filter. Native lease
creation errors now reach upstream's terminate-on-error handler.

**One ledger per authorized run.** Before starting workers, choose public IDs
(alphanumeric first, then letters, digits or `_.:-`), an absolute path on a
durable, private controller-local disk outside all workspaces, and positive
whole instance-hours. Example for one 18,000 s watchdog + 900 s slack, rounded
up; this is not a default. From this directory, initialize **once**:

```sh
export OSWORLD_RUN_ID=matched-A OSWORLD_INSTANCE_HOURS=6
export OSWORLD_FLEET_LEDGER="$RUN_DIR/fleet.sqlite"
# Baseline: OSWORLD_GP3_TRIAL_MIBPS must be unset.
python src/lop_osworld_v2_adapter/fleet.py
```

Give **every** worker the same three values and file, including both arms,
restarts and retries. Use stable, globally unique episode IDs (arm/task/repeat,
not worker PID). Native controllers must set `OSWORLD_EPISODE_ID` separately
in each episode process before allocation. Both adapter arms **require** an
explicit `--episode-id` for fleet inputs. Reuse it on retries; change the repeat
number only for a new, separately budgeted episode. Reply accepts `--infra`
as below. Managed session owners **refuse** inline infra: use
`--infra-ref NAME=STORE_REF` for every input, including run, ledger, hours and
any trial value. With `--infra-ref OSWORLD_RUN_ID=…`, keep the episode ID
independent of the run ID: Reply rejects a redaction collision before allocation
because the episode ID appears in action evidence. The run ID still goes into
public tags and metadata; never use a secret as a run ID.

Missing, inconsistent or duplicate admission fails closed. After read-only
checks, a SQLite transaction charges the **full effective lease** before
each single-instance request
(native default 300 min). Budget for the sum across episodes, not peak workers.
No refunds, including early teardown and ambiguous failures. Inspect
`SELECT episode, replaces, seconds FROM leases` and reconcile tags, schedules and root
volumes before authorizing more work. Never reset, copy or move a live ledger.

This is a launch allowance, not a billing meter, account limit or distributed
lock. Independent ledgers, old builds and other controllers are not covered;
do not split a run across them or use network filesystems. A lost response or
crash before scheduling can still leave a guest: audit both resource types by
`osworld:run` (the adapter audit alone excludes native guests). Keep normal
cleanup and TTL. Roll back by stopping new dispatch and draining/rescuing with
the matching builds; restore the prior image offline, not for unguarded launches.

**Matched trial only:** for a separate labelled run set
`OSWORLD_GP3_TRIAL_MIBPS=250` (125–999) at init and on all native workers;
also pass `--infra OSWORLD_GP3_TRIAL_MIBPS=250` for adapter episodes. It is
recorded on both resources and in adapter metadata. Otherwise gp3 remains
1,000 MiB/s; keep 4,000 IOPS, size, instance type, tasks, model, timing,
concurrency and scoring fixed. Compare paired scores, setup/episode latency,
timeouts, guest failures, actual instance-hours and EBS cost per completion.
Keep trials out of official results; revert by omitting the knob on a new run.

## Running one episode

`scripts/run_episode.py` runs ONE episode end to end — real spawned worker,
real provider-backed model client, real credential store, sealed bundle — and
prints the `EpisodeOutcome` as JSON. It is an operator script, not a CLI
surface. Its `--run-root` must be durable (it refuses `/tmp`, `$TMPDIR` and
friends); `evidence/`, `artifacts/` and `rescue/<episode-id>/` are created
under it, so `<run-root>/rescue` is the inbox the sweep command below reads.

Secrets: every ref the task needs is either on `--secret-env NAME` (read from
the script's own environment, and only the names listed) or resolved from the
credential store's file (`~/.local-operator/credentials.env`, or
`--config-dir`) — the store resolver deliberately does NOT fall back to the
process environment, so a name absent from the file is missing even if the
shell happens to export it.
Both the AWS pair and the model client come from that same store. Use the
initialized fleet values above (non-secret) and a stable episode ID:

```sh
python ~/local-operator/scripts/run_episode.py \
    --selector ~/worktrees/osworld/workspaces/0.1.1/selector.json \
    --task-id task_001 --episode-id arm-task-001-1 \
    --infra "OSWORLD_RUN_ID=$OSWORLD_RUN_ID" \
    --infra "OSWORLD_INSTANCE_HOURS=$OSWORLD_INSTANCE_HOURS" \
    --infra "OSWORLD_FLEET_LEDGER=$OSWORLD_FLEET_LEDGER" \
    --route openrouter/google/gemini-3.8-flash \
    --run-root ~/worktrees/osworld/runs/$(date +%Y%m%d-%H%M%S) \
    --infra AWS_REGION=us-east-1 \
    --infra AWS_SUBNET_ID=subnet-f2f9adad \
    --infra AWS_SECURITY_GROUP_ID=<sg-id> \
    --infra AWS_SCHEDULER_ROLE_ARN=<role arn> \
    --infra OSWORLD_CLIENT_PASSWORD=<guest password> \
    --infra OSWORLD_FILE_BASE_URL=<asset mirror> \
    --infra OSWORLD_ACTION_SETTLE_POLICY=throughput \
    --benchmark-release osworld-v2.1 --max-steps 500 \
    --max-usd 0.50 --max-wall-s 18000 --keep-recent-frames 3
```

Exit 0 only on `completed`; 1 on any other terminal; 2 when a secret is
missing or unusable (named on stderr, value never printed) or the run root is
volatile. Run the leak audit before and after.

`--model-client scripted-finish` (with `--no-store`) exercises the plumbing —
spawn, secrets, frames, seal — with no provider call. Such a bundle verifies
like any other but seals `reportability_label: synthetic_model` (never
`reportable`) and carries `model_client` in its manifest metadata; it is not
a result and cannot be mistaken for one.

The sealed `requested_route.model_id` is a **lossless fold** of the model id
(`RouteIdentity` fields cannot carry `/`): `_` → `__`, `/` → `_s`, anything
else outside `[A-Za-z0-9.:-]` → `_x<hh>` per UTF-8 byte, so
`google/gemini-3.8-flash` seals as
`google_sgemini-3.8-flash` and `runner.route_ids.unfold_model_id`
recovers it exactly. The manifest metadata also carries the raw id as
`route_model_id`, so a reader never has to decode by hand.

## Teardown and rescue

`cleanup` reports `succeeded` only on **positive** evidence: `terminate`
polls `describe_instances` until the state is `terminated` (up to 55 s) and
otherwise reports `terminate-unconfirmed`, which keeps `rescue_required` set.
`DesktopEnv.close()` is never called — it terminates without confirming.

**Upstream is sealed after the first `reset`.** OSWorld's own allocation
paths — a second `reset` on a used env (`_revert_to_snapshot` →
`AWSProvider.revert_to_snapshot`), `manager.get_vm_path`, `_save_state`,
`close`/`stop_emulator` — would launch or release an instance with no
`ClientToken`, no `lop:adapter` tag and no TTL lease: invisible to the audit,
unreachable by rescue. The provider replaces every one of those methods on
the live env with a raiser (`UpstreamAllocationRefused`) before any boto3
call. One `reset` per episode is the contract; the harness runner only ever
issues one (`reset_start` is PREPARED→RUNNING once), and the seal is what
makes that a guarantee rather than a convention. A test statically scans
the pinned upstream for any method that reaches `run_instances`/
`terminate_instances`/`create_image` and asserts it is sealed.

If the parent dies mid-episode, `<rescue root>/<episode-id>/rescue.json`
names the episode's refs (for `run_episode.py` the rescue root is
`<run-root>/rescue`). A pending descriptor blocks another launch in that
slot. Do not delete it or change the episode ID to bypass the refusal. After
confirming no parent is still running in that root, sweep the inbox:

```sh
python ~/local-operator/scripts/osworld_rescue_sweep.py --rescue-root <run-root>/rescue
```

It spawns the exact pinned worker per descriptor, re-resolves the descriptor's
secret refs from the credential store, reconciles every action, and unlinks
the descriptor **only** when the aggregate is complete.

The sweep takes no `--region`, unlike the audit below: each descriptor
already carries the episode's `AWS_REGION` in its `infra_values`, and the
worker reconciles in that region. Passing one would only invite a mismatch
between where the operator thinks the instance is and where the descriptor
says it is.

The sweep re-hashes the pinned workspace before it will spawn the worker, so
the workspace must still match the selector's `workspace_digest`. Bytecode
caches never count: `__pycache__/` and `*.pyc` are excluded from the digest
by rule, and the worker is launched with `-B` so it writes none — upstream's
`instantiate_task` imports the task module from the workspace, and in the
first paid episode the cache that import left behind made the sweep refuse
("adapter workspace content digest differs") for an instance that was in
fact already terminated. Anything else that changes under the workspace is a
genuine drift and the sweep will (rightly) refuse; restore the workspace from
the verified inputs root and sweep again.

**Upstream's cache lives OUTSIDE the workspace for the same reason.**
`DesktopEnv`'s default `cache_dir="cache"` is resolved against the worker's
cwd — and the cwd IS the pinned workspace. The first paid episode's
`_download_setup` wrote `cache/001/…calendar.ics` and `…thunderbird-profile.tar.gz`
there, which the digest (correctly) does NOT ignore, so the rescue sweep
refused even though the instance was already terminated. The adapter now hands
`DesktopEnv` an ABSOLUTE, per-episode cache root at
`<artifact_root>/../osworld-cache/<episode_id>` — beside the artifact root, not
inside it (the bundle verifier walks the artifact directory and refuses any
non-digest entry), and per-episode so two episodes running the same task never
share a cache — upstream's `reset_cache_dir` only reassigns the attribute
(`controllers/setup.py:55-56`) and clears nothing, so the isolation has to come
from the path. The cache root is durable (it is a sibling under the run root,
which `run_episode.py` puts through `refuse_volatile_root`, so it can never be
`/tmp`) and is minted at `reset_start`, never in `prepare`.

**The episode's cache root is also its working directory.** Routing `cache_dir`
fixes the one write path we observed; it does not fix the class. Several
upstream helpers open a hard-coded RELATIVE name with the builtin `open` at
module scope — `temp.pdf` (`evaluators/metrics/vscode.py:210`),
`temp_extracted_<n>.jpeg` (`slides.py:2051`), an epub's `<name>.dir`
(`others.py:64-72`) — and they never consult the env object, so no attribute
the adapter installs on it can intercept them. Since a relative write resolves
against the cwd, `reset_start` moves the worker's cwd to the episode cache root
and `close` puts it back. Any relative write by any upstream path, known or
not, therefore lands in the episode's scratch dir rather than the pin. This is
safe because the workspace is never reached via the cwd: `instantiate_task`
loads task modules by absolute location, the worker runs with `-I` so the cwd
is not on `sys.path`, and both the worker's digest re-check and the rescue
sweep hash `selector.workspace`, an absolute path.

If a future upstream path still manages to write into the workspace, the
digest re-check is what surfaces it: the worker (and `sweep-rescue`) refuse
with `adapter workspace content digest differs`. Restore the workspace from
the verified inputs root and sweep again.

## Leak audit (operator command)

Every instance and volume this adapter creates carries `lop:adapter=osworld-v2`
and every lease uses the `lop-ttl-` prefix. Guarded leases use `lop-ttl-.<uuid>`
and the `lop:lease` tag so a duplicate's descriptor cannot clean up the winner.
An orphan schedule can have an unknown episode. Run the read-only inventory:

```sh
python ~/local-operator/scripts/osworld_tag_audit.py --region us-east-1
```

It prints `[]` and exits 0 when clean, otherwise lists what it found and exits
1. It never terminates anything. **Run it before and after every paid episode;
it must print `[]`.**

## Known scope limitations

- **Infeasible tasks are refused, not merely undocumented.** The runner returns
  on a `finish` batch without calling `execute` (episode.py:531-534), so the
  adapter never sees the terminal action and cannot push `DONE`/`FAIL` into
  OSWorld's `action_history`, which `evaluate()` reads to score `infeasible`
  tasks. An agent correctly declaring such a task infeasible would score 0. We
  will not fabricate a `FAIL` the agent never sent — that would be score fraud.
  `reset_start` therefore raises `InfeasibleTaskExcluded` **before allocating
  anything** when a task's evaluator declares `func: "infeasible"`, so an
  operator-built workspace containing one fails loudly instead of silently
  grading an honest refusal as a failure. Support lands when the terminal-claim
  gap is resolved.
- **Static parse coverage: 108 of 108 pinned tasks.** Task fields are read
  by AST, never by import, so a field bound through code is a refusal, not an
  execution. The closed set of shapes the parser folds — a module-level
  constant, an earlier class attribute, a parenthesised f-string over those,
  and `"...".strip()` — covers every task in the `v2026.08.08` corpus. Five
  tasks (015, 050, 056, 057, 072) interpolate an *imported* name into their
  `instruction`; their descriptor keeps the literal skeleton with
  `instruction_static=False`, which is honest because no harness decision
  reads the instruction text (OSWorld's live object supplies the real one at
  `reset`). `id` and `user_simulator` must resolve completely or the task is
  refused with the field named.
- **Guest disk reclamation runs before every episode's first observation.**
  The released AMI ships ~93% full and the guest's own snapd fills the rest from
  boot (measured 2026-09-21: ~10 GB of `*.partial` delta downloads in
  `/var/lib/snapd/snaps`, plus an `Auto-refresh 9 snaps` — NOT the 4096-byte
  `/var/lib/snapd/cache` an earlier revision named, and not the x11grab recorder
  the one before that named), which took the root filesystem to 0 bytes at
  ~t+383s and destroyed 7 of 8 episodes in a 424-466s window. `allocate`
  therefore aborts the in-flight auto-refresh, holds snap auto-refresh, and
  clears snapd's download scratch between guest readiness and upstream's
  `reset` — each privileged step as one `bash -c '<fragment>'` reached through
  the candidate ladder (`sudo -n`, then `OSWORLD_CLIENT_PASSWORD`, then
  upstream's documented defaults when that value is one of them), because the
  guest's control server is not root and anything the outer shell does itself
  happens unprivileged. It is conditional (below 12 GiB free), it never removes
  an installed snap or anything a task could need, and it writes
  `guest-preparation.json` — free space before and after, the disk geometry,
  every step's outcome, and the steps the episode was refused on — into the
  episode's cache root.

  **A rejected `OSWORLD_CLIENT_PASSWORD` now REFUSES the episode at
  preparation** (naming the failing step and the knob) rather than failing soft
  into a guest that dies minutes later: four paid episodes were lost that way.
  A step that did not land is the only thing that refuses — a guest that
  reclaimed successfully and is still short of free space (the measured normal
  state, ~2.2 GB free) continues. See "Guest disk reclamation at episode start"
  in `docs/benchmarks/osworld_2/README.md`, which also records that the earlier
  `x11grab`/ffmpeg and `/var/lib/snapd/cache` diagnoses were wrong and that
  `AWS_ROOT_VOLUME_SIZE` is inert.
- **Screenshot-only observations.** The a11y tree is not shipped as a frame
  (a geometry for an XML document is a fiction). Its presence is recorded in
  observation metadata; shipping it is a protocol addition, not a fake frame.
- **Temporary security groups and IP-drift repair are not automated.** The
  operator supplies a pre-existing group (`AWS_SECURITY_GROUP_ID`); a
  per-episode group with a `CleanupActionKind` of its own is a later PR.
- **The judge is refused, not wired.** Judged tasks fail preflight without the
  judge credential; running them through the judge with a receipt, and wiring
  `LLMUserSimulator` as the user responder, is a later PR.
- **TTL depends on the launcher.** `run_episode.py` supplies the wall budget
  plus 900 s unless explicitly overridden. Without `OSWORLD_TTL_SECONDS` on
  the wire the adapter itself defaults to 7200 s.

## Out of scope (permanently)

Multi-task run orchestration, leaderboard reporting/aggregation, and any CLI
or TUI surface.

## Lost-guest evidence

When the guest's control server stops answering, the instance is terminated
moments later and the reason the server died is otherwise unrecoverable (two
such losses in ~19 guest-hours were; EC2 status checks, CPU, network and disk
all read healthy). The AWS provider therefore saves what EC2 can still tell us
without the guest's help, **before** anything terminates it:

- `guest-console-observe.json` / `guest-console-execute.json` (plus a matching
  `-screenshot.jpg`) in the episode cache root, beside `guest-preparation.json`.
  `observe` is written the first time a screenshot read comes back frameless;
  `execute` when a batch's transport fails. Each stage is written at most once.
- The record holds `ec2:GetConsoleOutput(Latest=True)` text (the tail, scrubbed
  of credentials by the harness's shared credential-shape table plus the
  provider's own secret values, **before** it is size-bounded; withheld
  entirely if it cannot be vouched for) and, where the instance type supports
  it, `ec2:GetConsoleScreenshot`. Each artifact has a closed `status`
  (`captured` / `denied` / `timeout` / `error` / `empty` / `oversize` /
  `withheld`). `GetConsoleScreenshot` is called with `WakeUp` unset, so it never
  sends a keystroke to the guest.
- It cannot fail an episode or delay teardown: every call is bounded (10 s
  total), abandoned rather than awaited, and any failure becomes a status.

`execute` also now says whether a failed batch was **sent**. A connection that
was never established (refused, connect timeout, name resolution) sent no byte:
the message reads `guest action N was not sent (...)` and carries
`delivery=not_sent`. Everything else (a read timeout, a dropped or reset
connection, an HTTP error) stays `outcome is unknown ... delivery=ambiguous`
and is never replayed. Neither verdict permits replaying the whole batch.
Only a provably unsent request can be retried inside `AwsProvider.execute`: at
most four total sends (the first attempt plus three retries) with a 0.5 s /
1 s / 2 s backoff (plus up to 25% jitter), and only while a **wall-clock retry
window** (20 s per statement, started before the first send) has time left. The
window is what bounds a persistent fault, and it is not a nicety: with an
attempt-count bound alone, four attempts each spending the 90 s socket deadline
measured ~366 s per statement against the base's ~92 s. With the window, a
statement that ends in a terminal transport failure costs at most one attempt's
own deadline (~90 s, unchanged from a single send) plus the window; a fast
refusal still gets its full schedule (~3.5 s). A refused port and an
unreachable host (`EHOSTUNREACH`) are both retryable, because neither sent a
byte. The bounded liveness GET to `/platform` is taken once per statement and
is **evidence, not a veto**: it rides the same host-to-guest path as the request
that just failed, so a transient path failure fails the probe too, and
requiring it would turn exactly that blip into a dead episode. Each retry logs
the upcoming attempt number, `delivery=not_sent`, the exception class (never its
potentially sensitive text), whether readiness passed, the classifier's cause,
the errno and the delay taken; it also appends a ledger event to
`guest-transport-retries.json` in the episode cache root. The event holds
`statement`, `attempt` (the send about to happen), `delivery`, `cause`,
`errno`, `error_class`, `delay_ms`, and a `readiness` object stamped with the
attempt it was measured on plus the probe's own verdict and errno -- the probe
is not re-taken per retry, so the stamp is what stops a copy reading as a fresh
measurement. The ledger's `<n> retries, <m> recovered` is what tells a
post-mortem how much of a run's apparent transport loss was the network.
Exhaustion preserves the existing failed-action message (adding `transport
retries exhausted (N)`), console evidence, and the guest-down cause of death.

**The pre-action receipt check gets the same treatment.** Before an action it
waits for the control server with bounded backoff for up to 15 s of wall clock
(~7x the observed time for a blipped path to come back). Each probe gets the
watchdog's own 5 s bound, and asks `GET /platform` -- upstream's
`platform.system()`, no desktop work -- never `/terminal`. Upstream's
`/terminal` serialises the whole AT-SPI desktop tree whenever a terminal is
active; on a v2.1 guest it measured 0.06 s fresh, 4-6 s with a focused
terminal over other apps, and 8-31 s beside a concurrent `/accessibility`
read, while `/platform` stayed at 0.05-0.18 s in every state. Probing
`/terminal` mid-episode turned a live server into a ReadTimeout (ambiguous:
the path connected, the HTTP never answered) and refused the action unsent;
that was 7 of the 10 main16 "action bridge wedged" endings. `/terminal` stays
only as the allocation readiness check (`_ALLOCATION_READY_PATH`), upstream's
own `ensure_ready` admission on a fresh desktop. The probe is classification,
not a kill, so patience costs only time inside the fixed budget. Every
recovery record also says whether its `watchdog` block was read in that call
(`watchdog_source: fresh_receipt`) or re-emitted from the last successful read
(`cached_last_receipt`, with `watchdog_observed_at` and `watchdog_age_s`): a
cached `serving` is not evidence the watchdog sees the server now. If every probe in that
wait failed on the CONNECT -- `probe_outcomes` all `not_sent`, recorded as
`path_unreachable` -- nothing was learned about the server's generation, so the
action is compiled and attempted anyway and the transport classifier decides
what happened. That case used to end the episode without making a single
request, while reporting `connection could not be established` for an action it
had never attempted. If the server answered unhealthily (a non-200) or the
failure was post-handshake, the receipt is genuinely unavailable and the action
is not attempted: the message reads `guest action N was not attempted (...)` and
carries no `delivery=` token, because no delivery happened.
The `delivery=ambiguous` verdict
does feed exactly ONE gated harness measure: after such a failure the session
asks a single read-only question, `probe` -- a bounded GET to the guest's
liveness endpoint (`providers.aws._LIVENESS_PATH`) -- and only an ANSWERING
control server lets the episode continue, with the model told the batch's
effect is UNKNOWN and instructed to verify the screen before re-issuing
anything. A probe that cannot answer fails closed, and an adapter that does
not implement `probe` at all stays loadable and keeps its previous endings
(its one `probe` request is answered as an adapter error the caller reads as
"did not answer").
