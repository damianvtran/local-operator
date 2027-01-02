"""Suite-wide isolation from the developer's machine.

This file was previously a commented-out `event_loop` fixture — zero effective
lines — so NOTHING isolated the environment. Two defects of the same shape were
found in the same week as a result:

* a test patched ``exec_mode._ensure_logs_dir`` but not the ``LOGS_DIR``
  constant resolved from ``Path.home()`` at import time, so it passed on a
  machine that happened to have that directory and failed on a clean one;
* a test asserting a "missing API key" error failed on any machine that
  exported that provider's key, because ``AuthStore`` consults the process
  environment as one tier of its resolution cascade.

Both are the same root cause: the suite read ambient state. Isolating it once
here is the fix; per-test monkeypatching is a fix that has to be remembered
every time, and it was not.

Deliberately NOT isolated: ``OPENROUTER_API_KEY`` and the other keys are
cleared, which means a test that genuinely wants a live provider must set it
explicitly. That is the right default — a unit test reaching the network
because the developer happened to have a key exported is a worse failure than
one that has to opt in.
"""

from __future__ import annotations

import functools
import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any, Callable

import pytest

#: Environment variables that steer credential resolution, config discovery,
#: provider selection — or NAME A REAL-MACHINE RESOURCE. Any of these leaking
#: in from the developer's shell can change what the code under test does, or
#: point it at something live. ``tests/unit/test_ambient_env_isolation.py``
#: walks the package for every variable production code reads and fails when
#: one is neither here nor explained there; add new entries HERE when the
#: variable names a session, window, socket, directory or credential.
_AMBIENT_VARS = (
    "LOCAL_OPERATOR_CONFIG_DIR",
    # Read-only eval kernel confinement env vars (``tools/eval.py`` and
    # ``tools/eval_worker.py``). Inherited from an outer verifier process they
    # would confine ordinary unit-test eval kernels to an unexpected scratch
    # root or misreport kernel sandbox enforcement.
    "LOCAL_OPERATOR_EVAL_READONLY_ROOT",
    "LOCAL_OPERATOR_EVAL_READONLY_RT_DIR",
    "LOCAL_OPERATOR_EVAL_KERNEL_SANDBOX",
    # Inherited CA paths bypass Bridge's bundled trust store. Tests that
    # exercise explicit overrides must supply their own paths.
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    # Native plugin setup must not mistake the test runner's inherited GUI
    # session for a synthetic local owner/browser endpoint.
    "DISPLAY",
    "WAYLAND_DISPLAY",
    # The community pilot switch (``community.community_enabled``). Inherited
    # from a pilot machine's shell it would light ``/v1/desktop/community/*``,
    # the relay door and ``features.community`` in every cell, so the dark-by-
    # default assertions would pass the lit path; tests that need it on set it.
    "LOCAL_OPERATOR_COMMUNITY",
    # The loopback peer-uid check switch (``server/peer_check.py``). ``off``
    # waives the same-user rule, so a developer exporting it would make every
    # serve test admit what it should refuse and the enforcement assertions
    # pass the waived path; tests that need a mode pass it explicitly.
    "LOCAL_OPERATOR_PEER_UID_CHECK",
    # The Guard's host-can-answer capture (``guard/surface.py``,
    # ``HOST_CAN_ANSWER_ENV``). ``serve_command`` writes it only as ``0`` so a
    # ``--reload`` re-exec keeps a refusal; an inherited ``0`` (a test run from
    # inside a served daemon's shell) would make every cell refuse share-again
    # while looking like it tested the live-environment decision. The guard
    # tests that need it set it themselves and pop it afterwards.
    "LOCAL_OPERATOR_GUARD_HOST_CAN_ANSWER",
    # The remote-compute API override names the host that receives the
    # operator's Radient bearer. Inheriting a developer's staging value would
    # point the suite's remote-compute client at a real host; tests that cover
    # the override set their own loopback value.
    "LOP_REMOTE_COMPUTE_API_URL",
    # The working-set probe's host allowlist (``network/workset_probe.py``)
    # names REAL machines the probe may ssh into. A developer's value leaking
    # in would widen the allowlist the host-policy tests assert on and could
    # aim a probe at a real host; tests that cover the override set their own.
    "LOCAL_OPERATOR_MOVE_PROBE_HOSTS",
    # The working-set clone (``network/workset_transfer._run_clone``) keeps an
    # inherited GIT_SSH_COMMAND instead of forcing ``ssh -o BatchMode=yes``. A
    # developer's value (an agent-forwarding wrapper, a ProxyJump to a real
    # bastion) would replace the batch-mode default under test and could reach a
    # real machine; tests that cover the inherited case set their own.
    "GIT_SSH_COMMAND",
    # The per-build runtime image root (``procname.runtime_root``) is resolved
    # against the PASSWD home, not ``$HOME``, so redirecting HOME above cannot
    # keep a plant out of the operator's real ``~/.local/share/lop/runtime``.
    # Any test that reaches a spawn path plants one image there — measured, not
    # hypothetical: individual runs of ``test_daemon_plist_refresh.py``,
    # ``secrets/test_broker_sweep.py`` and ``test_update.py`` each published a
    # directory into the operator's real runtime root. The venv half of the same
    # plant is gated by ``refuse_real_venv_plant`` below. Inherited from a developer's shell
    # it steers where a test writes, so it is scrubbed like the rest and then
    # REPLACED with a per-test scratch root in ``isolate_environment`` (a
    # subprocess only sees an environment variable, not a monkeypatched
    # function).
    "LOCAL_OPERATOR_RUNTIME_ROOT",
    # The memory admission floor's escape hatch (``memory_guard.admission_check``):
    # an operator's inherited ``=0`` would waive the refusal the admission cells
    # assert, so it is scrubbed; a cell that needs a floor sets its own.
    "LOCAL_OPERATOR_ADMISSION_FLOOR_MB",
    # The heavy-job queue's node tuning knobs (``heavy_lease``): a node's
    # inherited slot count or wait would change how many leases a cell can take
    # and how long it queues. Scrubbed; lease cells set their own.
    "LOCAL_OPERATOR_HEAVY_JOB_SLOTS",
    "LOCAL_OPERATOR_HEAVY_JOB_WAIT_S",
    # The adopted-listener boot deadline (``cli.resolve_adopt_boot_deadline_seconds``):
    # an operator's inherited small value would make a test's adopted serve
    # exit early, changing what the serve cells assert. Scrubbed; deadline
    # cells set their own.
    "LOCAL_OPERATOR_SERVE_ADOPT_BOOT_DEADLINE_SECONDS",
    # Ready-successor reload handoff controls and internal bootstrap channel
    # (``server/reload.py``): an operator's exported handoff mode/override or
    # inherited socket/token variables would steer reload policy or cause an
    # unrelated test boot to dial a live predecessor's control socket. Scrubbed
    # here; handoff tests set their own values explicitly via monkeypatch.
    "LOCAL_OPERATOR_RELOAD_HANDOFF_MODE",
    "LOCAL_OPERATOR_RELOAD_ALLOW_PID_CHANGE",
    "LOCAL_OPERATOR_HANDOFF_SOCKET",
    "LOCAL_OPERATOR_HANDOFF_TOKEN",
    "LOCAL_OPERATOR_HANDOFF_TARGET_HOST",
    "LOCAL_OPERATOR_HANDOFF_TARGET_PORT",
    "LOCAL_OPERATOR_HANDOFF_LISTENER_INO",
    "LOCAL_OPERATOR_HANDOFF_PREDECESSOR_PID",
    # A suite launched from a leased command (a `pytest -n 8` through the bash
    # tool) inherits the operator's slot marker; it names the REAL lease dir, so
    # it can only fail verification here, but a cell asserting the queue must
    # not depend on that. Scrubbed; the re-entrancy cells set their own.
    "LOCAL_OPERATOR_HEAVY_LEASE",
    # The heavy-scope escape hatch (``heavy_scope.SCOPE_ENV``): an inherited
    # ``off`` would skip the scope in every cell (and ``require`` would refuse
    # them), silently changing the containment the heavy cells assert. Scrubbed;
    # the off/require cells set their own.
    "LOCAL_OPERATOR_HEAVY_SCOPE",
    # The bash tool's granted memory ceiling (``memory_guard.RESOLVED_MEMORY_MB_ENV``),
    # which ``heavy_scope.resolve_limits`` reuses as the scope's MemoryMax. A
    # suite launched through the bash tool or ``run_bounded`` inherits the REAL
    # machine's grant (e.g. 3926), so a limits cell would assert the operator's
    # ceiling instead of its own. Nothing else scrubbed it (``run_bounded`` cells
    # only ``delenv`` it locally), so it is scrubbed here; the inherited-ceiling
    # cells pass their own mapping or ``setenv``.
    "LOCAL_OPERATOR_RESOLVED_MEMORY_MB",
    # The SIGINFO sensor's off-switch (``siginfo``): an inherited ``off`` would
    # disable the sensor in every cell, silently waiving what the sensor cells
    # assert. Scrubbed; the sensor-specific cells set it explicitly via
    # monkeypatch.
    "LOCAL_OPERATOR_SIGINFO_SENSOR",
    # The >=32 MiB transcript-index subprocess offload escape hatch
    # (``session/transcript_index.py``). An inherited ``0`` would force every
    # index-refresh test onto the in-process path instead of the shipped
    # subprocess boundary; cells exercising the override set it via monkeypatch.
    "LOCAL_OPERATOR_INDEX_SUBPROCESS",
    # The POSIX nice override/escape hatch for spawned tool process groups
    # (``owned_process_group.TOOL_NICE_ENV``). Inheriting an operator's value
    # (e.g. ``0``/``off`` or a custom priority) would change the renice choice
    # that process-group tests assert; cells covering overrides set it via
    # monkeypatch.
    "LOCAL_OPERATOR_TOOL_NICE",
    # The open-frame trace names a real output file, read once at import.
    # Inheriting it could append test timings to the operator's trace; tests
    # that exercise tracing must opt in with their own isolated output path.
    "LOP_OPEN_TRACE",
    # Managed ownership descriptors address real processes/resources. Inherited
    # values can identify an operator's lease, not a fixture; scrub rather than
    # declaring them harmless. Tests opt in with their OWN bound owner values.
    "LOP_OWNED_LEASE_PATH",
    "LOP_OWNED_OWNER_ID",
    "LOP_OWNED_SOURCE_PIN",
    # The click ladder's launch rung looks for `local-operator-ui` on PATH,
    # which on a machine that has the app installed FINDS IT. A test that drives
    # `open_session` without doubling the rung therefore starts the operator's
    # real desktop app and leaves it running -- measured, not hypothetical: it
    # happened twice on this branch (a failing e2e click test, and two unit
    # tests about the terminal rung in tests/unit/tui/test_notify.py). Set in
    # `isolate_environment` below so the escape is closed for every test at once
    # rather than by each test remembering.
    "LOCAL_OPERATOR_NO_DESKTOP_LAUNCH",
    # Notification sounds (notifications/sound.py, play.py). The mute switch is
    # scrubbed so an inherited value cannot decide a test, and then RE-ARMED for
    # every test by the `_PROCESS_DESKTOP_GATES` loop in `isolate_environment`
    # (after this scrub), so the suite still never reaches the speakers. The
    # backend selector names a real-machine resource (`null` vs the default
    # audio device) and is scrubbed so a developer's shell cannot steer which
    # one a player child opens; sound tests pass it explicitly.
    "LOCAL_OPERATOR_NO_SOUND",
    "LOCAL_OPERATOR_SOUND_BACKEND",
    "LOCAL_OPERATOR_DESKTOP_TOKEN",
    # The DESCRIPTOR channel for the same bearer (``server/desktop.TOKEN_FD_ENV``,
    # #3039): a number naming an inherited pipe the daemon reads its bearer from at
    # serve start-up. Scrubbed, not explained as harmless: an inherited value names a
    # real descriptor of the parent process (a desktop-launched shell carries one), so
    # a test calling ``adopt_spawn_bearer`` would read -- and close or ``dup2`` over --
    # whatever that fd is in pytest, and open the plane on a token no test chose.
    "LOCAL_OPERATOR_DESKTOP_TOKEN_FD",
    "LOCAL_OPERATOR_DESKTOP_ORIGINS",
    # The static-route root allowlist (``server/utils/static_roots.ROOTS_ENV``),
    # a directory list that WIDENS what the server will serve. An inherited value
    # would make every server test's root set depend on the developer's shell --
    # and on an operator's machine it names real directories, so a test could be
    # made to serve files out of one.
    "LOCAL_OPERATOR_STATIC_ROOTS",
    # The unbounded-search guard's escape hatch (``tools/search_guard.ALLOW_ENV``).
    # An inherited value would waive the refusal every cell in
    # ``test_bash_search_interception.py`` asserts — the same ESCAPE-HATCH class
    # as ``ALLOW_NESTED_SESSION`` — so an operator's exported value must not
    # reach a test. (The guard itself reads only the command's own assignments,
    # never the process environment, but the name still has to be scrubbed.)
    "LOCAL_OPERATOR_ALLOW_UNBOUNDED_SEARCH",
    # The long-sleep guard's escape hatch (``tools/sleep_guard.ALLOW_ENV``),
    # the same ESCAPE-HATCH class and scrubbed for the same reason: an
    # inherited value would waive the refusal every cell in
    # ``test_bash_long_sleep_guard.py`` asserts. Read off the command's own
    # assignments only, never the process environment.
    "LOCAL_OPERATOR_ALLOW_LONG_SLEEP",
    # The queued-ask KILL SWITCH (``asks/policy.NONBLOCKING_ASK``, read from
    # ``LOP_ASK_NONBLOCKING``). The same ESCAPE-HATCH class as the two above,
    # and it scrubs for the opposite reason since the flip (2026-10-03): the
    # queue is the DEFAULT now, so an operator or a QA rig that exported a kill
    # value would silently move every queued-ask cell in the suite onto the
    # blocking path — the cells that pin the shipped behaviour would go green
    # while asserting the arm nobody runs. The blocking cells that DO mean it
    # set it through ``monkeypatch`` explicitly, which is also where the reason
    # is written down.
    "LOP_ASK_NONBLOCKING",
    # Voice Lock Stage B's local kill switch (``LOP_VOICE_LOCK_LIVE``, read by
    # ``server/routes/desktop_voice``). The same ESCAPE-HATCH class: a value
    # exported by an operator or a QA rig would turn the live loopback off in
    # every cell, so the cells that pin the shipped (on) path would assert the
    # 4501 refusal instead. Cells that mean the override set it via monkeypatch.
    "LOP_VOICE_LOCK_LIVE",
    # The ask GATE's kill switch (``asks/policy.ASK_GATE``, read from
    # ``LOP_ASK_GATE``). The same ESCAPE-HATCH class as the queue switch
    # beside it, and scrubbed for the same reason: the gate is the shipped
    # default, and an inherited kill value would silently move every
    # gate-driving cell (the e2e fork tapes included) onto the
    # no-fork path — green cells asserting an arm nobody runs. The cells
    # that DO mean gate-off set it through ``monkeypatch`` explicitly
    # (``test_ask_queue_e2e.py``'s autouse pin, ``test_ask_gate_e2e.py``'s
    # kill-switch cell), which is where that reason is written down.
    "LOP_ASK_GATE",
    # The warm-prefix project-sync check kill switch (``session/project_sync.py``,
    # read from ``LOP_PROJECT_SYNC_CHECK``). Same ESCAPE-HATCH class as
    # ``LOP_ASK_GATE`` beside it: the check is ON by default, so an inherited
    # kill value from the developer's shell must not silently skip it in unit
    # tests; kill-switch tests set it explicitly through ``monkeypatch``.
    "LOP_PROJECT_SYNC_CHECK",
    # The mid-turn stale-todo nudge kill switch (``session/session.py``, read
    # from ``LOP_TODO_STALE_NUDGE``). Same ESCAPE-HATCH class as
    # ``LOP_PROJECT_SYNC_CHECK`` above: the nudge is ON by default, so an
    # inherited kill value from the developer's shell must not silently disable
    # it in unit tests; kill-switch tests set it explicitly through
    # ``monkeypatch``.
    "LOP_TODO_STALE_NUDGE",
    # The quiet turn's kill switch (``tools/builtin.no_reply_enabled``, read
    # once at import from ``LOP_NO_REPLY``). Same ESCAPE-HATCH class as the two
    # above: silence is the shipped default, and an operator or a QA rig that
    # exported a kill value would silently unmount ``no_reply`` for every cell
    # in ``test_no_reply_tool.py``, ``test_attention_notify.py`` and the e2e
    # pair — green cells pinning a door nobody advertised, with the refusal
    # paths untested. The kill-switch cell sets the resolved constant through
    # ``monkeypatch`` explicitly, which is where that reason is written down.
    "LOP_NO_REPLY",
    # Inbox kill switch is sampled at import; inherited off must not disable
    # every test of the shipped tool. Explicit tests patch the resolved flag.
    "LOP_NOTIFY",
    # The turn-supplement kill switch (``supplements/policy.SUPPLEMENTS``, read from
    # ``LOP_SUPPLEMENTS``). The same ESCAPE-HATCH class as the ask gate: the feature is the
    # shipped default, and an inherited kill value would silently move every cell that
    # drives it onto the "nothing happens" arm while asserting the one nobody runs. Cells
    # that mean "off" set it through ``monkeypatch`` explicitly.
    "LOP_SUPPLEMENTS",
    # The soft query budget's escape hatch (``tools/query_budget.ALLOW_ENV``), the
    # same ESCAPE-HATCH class and scrubbed for the same reason: an inherited value
    # would waive the stop every cell in ``test_query_budget.py`` asserts. Read off
    # the command's own assignments only, never the process environment.
    "LOCAL_OPERATOR_ALLOW_SLOW_QUERY",
    # The subagent lane stall bound's override
    # (``session/subagent_ledger.LANE_BOUND_ENV``). An ESCAPE HATCH, and the same
    # class as the three above: an inherited value would WAIVE or move the lane
    # bound, so a machine carrying one would quietly disable the stall reading the
    # attribution cells assert (and the cells that mean to exercise a bound set it
    # deliberately, per test, which is the visible opt-in). Scrub it for every test
    # at once rather than trusting each cell to remember.
    "LOCAL_OPERATOR_SUBAGENT_LANE_BOUND_S",
    # An inherited cadence override makes checkpoint timing depend on the
    # developer's shell and can slow or starve tests. Tests needing a different
    # cadence set their own value explicitly.
    "LOCAL_OPERATOR_SUBAGENT_WIP_INTERVAL_S",
    # The episode boot's secret-resolution bound override
    # (``evaluation/runner/host_secrets.RESOLUTION_TIMEOUT_ENV``, read by the
    # evaluation host resolvers). The same ESCAPE-HATCH class as the lane bound
    # above: ``0`` WAIVES the bound and every other inherited value MOVES it, so
    # an operator's exported knob would silently change what every cell using
    # the resolvers exercises -- the budget cells would go green while asserting
    # a bound nobody runs (CI round 1 on PR #2575, 2026-10-17). Cells that mean
    # to exercise a bound set it through ``monkeypatch`` explicitly.
    "LOCAL_OPERATOR_SECRET_RESOLUTION_TIMEOUT_MS",
    # The Radient publish-preview budget (``clients/radient.PREVIEW_TIMEOUT_ENV``). The
    # same ESCAPE-HATCH class as the bound above: the value MOVES how long a preview may
    # take, so an inherited export would silently rewrite what every preview cell
    # measures -- and the resolver reads it per call, which is exactly why nothing but a
    # scrub can keep an operator's shell out of the reading. Cells that exercise a budget
    # set it through ``monkeypatch`` explicitly, as ``test_radient_preview.py`` does.
    "LOCAL_OPERATOR_RADIENT_PREVIEW_TIMEOUT_SECONDS",
    # The org destination guard's escape hatch (``providers/radient_credentials``
    # ``ORG_ALLOW_NONCANONICAL_ENV``): the explicit, OFF-by-default opt-in that
    # lets the CLI send a signed-in account's bearer to a NON-canonical hub. An
    # inherited value would waive the refusal the org-guard cells assert
    # (``test_cli_org_sharing.py::test_org_calls_refuse_a_non_canonical_hub_by_default``
    # among them) — the same ESCAPE-HATCH class as ``ALLOW_NESTED_SESSION`` — and
    # it is a name the harness's own QA rigs export, so an operator's shell
    # plausibly carries it. Cells that want it on set it through ``monkeypatch``
    # explicitly.
    "RADIENT_ORG_ALLOW_NONCANONICAL_BASE",
    # Radient Saver's process override (``saver/gate.py`` ``ENV_OVERRIDE``) beats
    # ``radient.saver.mode``: ``auto`` would turn the gate ON and route
    # conversation history to Radient's prepare route from any test that builds
    # a stream, and ``off`` would make every gate-on cell pass the gate-off
    # path. Either way an inherited value decides what a cell measures, the
    # escape-hatch class above. Cells set it through ``monkeypatch`` explicitly.
    "LOP_RADIENT_SAVER",
    # Privileged direct_ui control credential for the native Computer-Use
    # companion (``server/routes/desktop_computer.py``). An inherited shell
    # value would leak the operator's live companion control key into tests or
    # permit unintended direct_ui RPCs; tests supply a synthetic control key
    # via ``app.state.computer_control_key`` or ``monkeypatch`` explicitly.
    "LOCAL_OPERATOR_COMPUTER_CONTROL_KEY",
    # Explicit companion-binary override (``computer_use.backend.COMPANION_BIN_ENV``).
    # An inherited path would steer companion discovery -- and, on Linux, which
    # binary ``lop computer start``/auto-start verifies and launches -- in every
    # cell; tests that exercise the override set it through ``monkeypatch``.
    "LOCAL_OPERATOR_COMPUTER_BIN",
    # Electron AppImage mount root (``computer_use.backend.companion_path_candidates``).
    # An inherited value from a shell launched by an AppImage would add that
    # mount as a companion candidate in tests that assume the staged path only.
    "APPDIR",
    "LOCAL_OPERATOR_HOME",
    "LOCAL_OPERATOR_DEBUG",
    # Names the session a `lop secret` retrieval is attributed to in the audit
    # trail. Inherited from the operator's own runtime it would write their
    # real session id into a sandboxed store's audit rows.
    "LOCAL_OPERATOR_SESSION_ID",
    # The update window's bounds (``buildwatch.UPDATE_LOCK_S`` and its
    # heartbeat). They are read through ``buildwatch.update_lock_seconds()`` so
    # the e2e stage can fail a window inside its budget, which makes them an
    # ESCAPE HATCH over a rule the suite asserts — the same class as
    # ``ALLOW_NESTED_SESSION``. Inheriting either from an operator's shell would
    # move the bound the cells on the update window and its failure arm assert,
    # and the cells would keep passing while testing a window nothing ships.
    "LOP_UPDATE_LOCK_S",
    "LOP_UPDATE_LOCK_HEARTBEAT_S",
    # The daemon-refresh hand-off's process markers (``update._REFRESH_ROLE_ENV``
    # and ``_REFRESH_HANDOFF_ENV``). ROLE=worker is a SWITCH: it makes
    # ``_run_refresh_child`` skip the hand-off and run the refresh body
    # in-process, so a value inherited from an update the operator has running
    # would put every hand-off cell on the worker branch while it still looked
    # like it tested the hand-off. HANDOFF_AT moves the instant a child hands off
    # by. Cells that mean either set it through ``monkeypatch`` or an explicit
    # env map.
    "LOCAL_OPERATOR_REFRESH_ROLE",
    "LOCAL_OPERATOR_REFRESH_HANDOFF_AT",
    # The runtime standby's own off switch (`session/runtime/standby.py`,
    # ``DISABLE_ENV``), which the suite SETS for the processes it starts
    # (``_PROCESS_DESKTOP_GATES`` below) and must therefore also SCRUB. An
    # inherited value is the escape-hatch class this list exists for: every cell
    # that drives a warming point would take the disabled path while still
    # looking like it tested the feature. The standby's own tests clear it for the
    # children they explicitly want to warm.
    "LOP_RUNTIME_STANDBY_DISABLED",
    # WHO FORKS A RUNTIME (``session/runtime/session_host.SPAWN_AUTHORITY_ENV``).
    # An escape hatch in the strict sense: ``1`` sends every ``launch._spawn_runtime``
    # to a launchd-owned host instead of forking, so an inherited value would make
    # each engaging cell ask a host that does not exist and fail -- or, worse, reach
    # the operator's REAL host and fork a runtime into a store the cell does not own.
    # The host's own tests set it explicitly for the cells that mean to take that route.
    "LOP_SESSION_HOST",
    # The standby's idle window (``standby.STANDBY_IDLE_ENV``, agent review
    # round 1): it decides how long a spare waits before reaping itself, which
    # is the memory bound the standby cells and the lifecycle bench measure.
    # Inherited from the operator's shell it would move that bound under every
    # cell and under the bench's console — a REAL-MACHINE-resource name, so it
    # is scrubbed rather than explained.
    "LOP_STANDBY_IDLE_S",
    # The marker the desktop app injects into a console surface's environment
    # (design ui-console-tab §6.5), read by ``local_operator/terminals.py``'s
    # ``is_local_operator_console`` and therefore by
    # ``tui/glyphs._nerd_capable_terminal`` — the clause that tells a `lop` TUI
    # running inside one of those surfaces that the app renders PUA glyphs.
    # Agents DO run test suites from inside a console surface, and an inherited
    # value would hand every glyph/host-diagnosis assertion the app's answer
    # instead of the developer's terminal: a test asserting the plain table
    # would silently measure the Nerd one. It names a real machine resource (a
    # surface handle), so it is scrubbed rather than explained.
    "LOCAL_OPERATOR_CONSOLE_SURFACE",
    # The marker the harness's `bash` tool sets on every command it runs. It
    # now decides whether a `lop` invocation may open a session at all
    # (`local_operator/agent_shell.py`), so an inherited value would refuse the
    # sessions a spawned CLI is meant to build — the whole suite would be
    # testing the refusal on every real-CLI path instead of the feature under
    # it. The worker-count hook in the ROOT `conftest.py` reads it at COLLECTION
    # time and is unaffected by the fixture.
    "LOCAL_OPERATOR_AGENT_SHELL",
    # The escape hatch for that rule. Inherited, every guard test would assert
    # the allow path while looking like it tested the refusal, and a QA test
    # that meant to prove the refusal would prove nothing.
    "LOCAL_OPERATOR_ALLOW_NESTED_SESSION",
    # The mesh pairing seam. `lop network join --sas-stdin` refuses unless this
    # is set, because the design requires a human at BOTH devices to compare the
    # short authentication string: the seam exists so an end-to-end harness can
    # script the join, and setting it in production would waive that check
    # silently. It is therefore an ESCAPE HATCH over a rule the suite asserts —
    # the same class as `ALLOW_NESTED_SESSION` above. Inherited from an
    # operator's shell or from a rig, every cell about the human gate would take
    # the scripted path while looking like it tested the refusal, and the
    # SAS-mismatch arm would never be exercised. Scrubbed here, and a test that
    # needs the seam sets it explicitly.
    "LOP_NETWORK_TEST_MODE",
    # The spawn-lineage record (``macos_disclaim.ENV_SPAWN_CHAIN``): written into
    # every long-lived child's environment by ``spawn_disclaimed`` and read back
    # by the child's boot record and signal receipt. It names real processes (the
    # spawner and its ancestors), so a value inherited from the developer's shell
    # -- or from a lop session that launched pytest, which is the COMMON case,
    # since every runtime is born with one -- would be prepended to by every test
    # that spawns and asserted on by every test that reads a chain, making the
    # recorded lineage depend on who ran the suite. Tests that need a chain set it
    # explicitly.
    "LOP_SPAWN_CHAIN",
    # The delegation allowance the guard reads beside them: set by the `bash`
    # tool on commands run by a session that HOLDS `task`, and the second route
    # by which an agent's shell may legitimately open a session. An inherited
    # value is the ALLOW_NESTED_SESSION failure again — every guard test in the
    # suite would take the allow path while looking like it tested the refusal.
    # Tests that need it set it explicitly.
    "LOCAL_OPERATOR_AGENT_MAY_DELEGATE",
    # The session's own scratchpad root, exported to the `bash` child and the
    # `eval` worker in the same three arms as the allowance above (set / cleared
    # / omitted). It names a real machine resource — a directory inside ONE
    # session's store — so an inherited value would have the suite's children
    # writing into whichever session happened to launch pytest, and the OMITTED
    # arm would be untestable because the writer's presence test would see a
    # name it never set. Tests that need an arm set it explicitly.
    "LOCAL_OPERATOR_SCRATCHPAD",
    # The escape that waives the test-hosting rule, so a suite whose subject is a
    # notification frame can observe one (it answers "not a test session", and
    # the process kill switch still wins). An inherited value is the
    # ALLOW_NESTED_SESSION failure again, one layer down: every cell that asserts
    # the RULE — that a mock session is never announced by the TUI observer, the
    # feed or the bridge — would silently take the allow path while looking like
    # it tested the refusal, and the operator's own shell would be deciding what
    # the suite observes. Tests that need it set it through
    # `tests/notification_opt_in.notification_path_opt_in`.
    "LOCAL_OPERATOR_NOTIFY_TEST_HOSTING",
    # The escape hatch over the session store's LIVE-STORE guard
    # (``session/cleanup.py::ALLOW_TEST_STORE_DELETIONS_ENV``): a test process may
    # not delete a session directory, a pad's content or the handoff quarantine
    # from the operator's own ``~/.local-operator``, and this variable waives
    # that. An inherited value is the ALLOW_NESTED_SESSION failure exactly —
    # every refusal cell in ``test_cleanup_live_store_guard.py`` (and every
    # future one) would take the allow path while looking like it tested the
    # refusal, and the guard that exists because a lane's pytest run deleted a
    # real session would be proven by nothing. Scrubbed for the whole run; a
    # cell that means to exercise the opt-in sets it through ``monkeypatch``,
    # which is also where the reason is written down.
    "LOCAL_OPERATOR_ALLOW_TEST_STORE_DELETIONS",
    # An inherited activity descriptor could name a real observer or an unrelated
    # socket after descriptor reuse. Only a test's own explicit pair may opt in.
    "LOP_PUBLIC_ACTIVITY_FD",
    # Tests launched from a detached operator inherit these runtime-only flags.
    # They turn strict --resume validation into adoption of a brand-new id.
    "LOP_RUNTIME_ADOPT_SESSION",
    "LOP_RUNTIME_DEFER_MATERIALISE",
    "LOP_RUNTIME_GOAL_WAKE_DUE",
    # The wake supervisor's per-invocation ownership stamp (#3028,
    # ``wakes/owned_runtimes.OWNER_ENV``) and the flag that lets ``launch``
    # propagate it. serve() sets both in its own environment, so a suite run
    # from a shell (or an agent session) descended from a live supervisor
    # inherits them, and every runtime a test then spawns would carry the LIVE
    # supervisor's token: the cells that assert "only this invocation's
    # children are marked" would pass on inherited state, and a live supervisor's
    # stop sweep could match a test's child in a shared store.
    "LOP_WAKE_SUPERVISOR_ACTIVE",
    "LOP_WAKE_SUPERVISOR_OWNER",
    # The supervisor's own pid, the stamp gate (#3028 review r4). Inherited from
    # a live supervisor it is harmless on its own (no test process shares that
    # pid), but it belongs to the same live-machine state as the token.
    "LOP_WAKE_SUPERVISOR_PID",
    # "The supervisor started this runtime" (``owned_runtimes.SUPERVISOR_STARTED_ENV``):
    # inherited from a supervisor-started shell, every session a test loads would
    # pull its wakes forward (``harness.wake.take_supervisor_started``).
    "LOP_WAKE_SUPERVISOR_STARTED",
    # The team-bridge connector's supervision gate
    # (``team_bridge/connector/__main__._is_supervised``). All three decide
    # whether THIS process may exit and leave a service manager to restart it,
    # and all three are inherited by every descendant of the owning launchd job
    # or systemd unit (measured 2026-10-30: about ten processes under Local
    # Operator.app carry ``application.com.local-operator.<n>``, and the wakes
    # daemon's children carry ``com.local-operator.wakes``). Inherited into a
    # test, a connector would take the supervised path — self-exit, and trust a
    # restart that does not exist for it — so the cells that mean to exercise
    # either arm build their own environment map
    # (``test_connector_selfcheck.py``). Scrubbed rather than explained as
    # harmless: the name alone decides a process's lifetime, which is a rule
    # the suite asserts.
    #
    # The plist's / unit's own marker; required in addition to the supervisor's
    # stamp below, because a bare marker is inherited by unrelated descendants.
    "LOCAL_OPERATOR_CONNECTOR",
    # macOS: launchd stamps the owning job's label; must equal it EXACTLY.
    "XPC_SERVICE_NAME",
    # Linux: systemd's per-invocation id; presence is the whole test.
    "INVOCATION_ID",
    # The engage claim (``session/runtime/types.ENGAGED_ENV``), written by
    # ``launch._spawn_runtime`` for a warm and read at boot by
    # ``RuntimeServer``, which stamps ``SessionRecord.engaged_at`` from it. This
    # is the escape-hatch class the list exists for, and an inherited value would
    # be QUIET about it: every runtime a test constructs would arrive carrying a
    # keep-alive claim, so the cells that assert the ORDINARY drain — and the
    # LRU's population, which is read off other records — would take the
    # keep-alive path while looking like they tested the population the drain was
    # written for. A cell that wants a warmed runtime sets it through the
    # production spawn instead (``test_runtime_keep_alive`` does).
    "LOP_SESSION_ENGAGED",
    # The e2e stage's fake install prefix for the runtime self-refresh: a
    # runtime that inherited it would compare its boot stamp against a
    # directory the test owns rather than its real install, and could
    # retire (or refuse to) on a stranger's marker.
    "LOP_BUILD_PREFIX",
    # The generation layout's pointer override: it stands in for the install a
    # fresh `lop` would load, so an inherited value would make a spawned child
    # run out of a test's temporary generation instead of this machine's
    # install — or, worse, make `lop update` build into it.
    "LOP_INSTALL_ROOT",
    # A runtime child spawned by the mobile daemon (or by the desktop plane
    # birthing a draft) carries its session id, provider, model, reasoning level
    # and cwd here. A test suite run from inside such a session (agents do this)
    # inherited LOP_MOBILE_CHILD_RESUME and created THAT id inside its store
    # (QA round 1 of #645).
    "LOP_MOBILE_CHILD_RESUME",
    "LOP_MOBILE_CHILD_PROVIDER",
    "LOP_MOBILE_CHILD_MODEL",
    # The level the desktop plane pins for a draft born on a chosen model. An
    # inherited one makes every child the test process spawns construct its spec
    # at a stranger's reasoning level, which changes what a provider-call or
    # journal assertion measures while failing nothing by itself — the same
    # silent shape as RESUME above. It is read by
    # ``session/runtime/process.py``; the ambient-env test is what holds this
    # entry to that (QA round 1 of #1110).
    "LOP_MOBILE_CHILD_EFFORT",
    # The SPEED dial the desktop plane pins for a draft born on a chosen model
    # (ui#1265), read beside the level above and for the same reason: every
    # child the test process spawns would otherwise construct its spec at a
    # stranger's tier, so a provider-call or journal assertion measures the
    # operator's shell rather than the fixture -- and fails nothing by itself,
    # the same silent shape as RESUME and EFFORT (the fix for ui#1266 is what
    # gave this name a reader; the ambient-env test is what caught it missing
    # here). It is read by ``session/runtime/process.py``.
    "LOP_MOBILE_CHILD_FAST",
    "LOP_MODEL_SELECTION_OVERRIDE",
    # The eval worker's scrub-channel transport (R1). The parent sets it per
    # spawn, but a worker that inherited a STALE value from the operator's own
    # runtime would publish retrieved secret values onto whatever that number
    # names in the test process — an arbitrary fd, not the pipe the parent is
    # holding. The parent's explicit env override makes that unreachable in
    # practice; scrubbing it keeps the guarantee at the fixture rather than
    # resting on one caller always remembering to set it.
    "LOCAL_OPERATOR_EVAL_SCRUB_FD",
    # The eval worker's opt-out switch disabling tail discovery of workspace/host
    # ``site-packages`` (``tools/eval_worker.py::_DISABLE_EXTRA_SITE_PACKAGES_ENV``).
    # An inherited truthy value from a developer's shell would silently suppress
    # extra site-packages discovery across eval tests; cells covering the opt-out
    # pass it explicitly via ``environ`` or ``monkeypatch``.
    "LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES",
    # Explicit external Python interpreter override for ``eval``
    # (``tools/eval.py::_resolve_eval_python``). An inherited path from the
    # operator's shell would silently hijack eval spawns across unrelated tests;
    # tests exercising the override pass it explicitly via ``monkeypatch`` or
    # ``child_env``.
    "LOCAL_OPERATOR_EVAL_PYTHON",
    # Internal parent->worker bootstrap path carrying ``local_operator``'s
    # package directory into an external Python ``eval_worker.py``
    # (``tools/eval_worker.py::_bootstrap_external_lop_finder``). An inherited
    # value would install ``_LopOnlyFinder`` against a stranger's package tree.
    "LOCAL_OPERATOR_EVAL_PKG_DIR",
    # The ``serve`` daemon's announced bind address, read by ``server/app.py``'s
    # lifespan when it publishes the rendezvous record. ``announce_to_reload_child``
    # writes it straight to ``os.environ`` (the whole point of that channel is
    # that it survives into a reloader's child), so without scrubbing, a test
    # that announced a port would leak it into every later test in the same
    # xdist worker — and a test asserting a record's address would be asserting
    # one a stranger chose. The in-process announce is ``app.state`` and needs no
    # scrubbing; this is the ``--reload``-only channel.
    "LOCAL_OPERATOR_SERVE_ANNOUNCE",
    # The serve loop watchdog's restart history (epoch seconds, comma-joined),
    # carried across its self-exec so the restart budget survives the new image.
    # An inherited value would pre-spend a test's budget (or refuse a restart it
    # expects), and the watchdog writes it to the environ it is given, so it is
    # scrubbed rather than ``_HARMLESS``.
    "LOP_SERVE_WATCHDOG_RESTARTS",
    # FastAPI native OpenTelemetry auto-configuration opt-in
    # (``server/app.py._default_fastapi_telemetry_kwargs``). An ESCAPE HATCH
    # that waives the default telemetry-disable guard; an inherited truthy value
    # would re-enable FastAPI's auto-configuration across tests, so scrub it and
    # let opt-in cells set it explicitly via ``monkeypatch``.
    "FASTAPI_OTEL_AUTO_CONFIGURE",
    "LOP_MOBILE_CHILD_CWD",
    "LOP_MOBILE_PASSWORD",
    # The calling cmux workspace/surface. A headless fork e2e test inherited
    # these through an isolated HOME and renamed the operator's LIVE window
    # (#648). Nothing in a test may address a real pane.
    "CMUX_WORKSPACE_ID",
    "CMUX_SURFACE_ID",
    "CMUX_PANEL_ID",
    "CMUX_TAB_ID",
    "CMUX_SOCKET",
    # The calling Herdr pane: the identical hazard as CMUX_* — a test run from
    # inside a Herdr pane would take over that pane's Agents row and then
    # RELEASE it on exit. Nothing in a test may address a real Herdr pane.
    "HERDR_ENV",
    "HERDR_PANE_ID",
    "HERDR_BIN_PATH",
    "HERDR_SOCKET_PATH",
    "HERDR_TAB_ID",
    "HERDR_WORKSPACE_ID",
    # Redirects the imported user-scope instruction paths. HOME is already
    # scrubbed below, which covers the DEFAULT ``~/.agents/AGENTS.md``, but the
    # override names absolute paths and would survive that — a developer who
    # exports it gets a different prompt than CI from the same tree.
    "LOCAL_OPERATOR_ECOSYSTEM_INSTRUCTIONS",
    # The skill scanner's depth cap (``skills.discovery.SKILL_MAX_DEPTH_ENV``,
    # default 3), read at CALL time by both the walk and the fingerprint. It is
    # scrubbed rather than harmless-listed because the cells that assert the
    # DEFAULT walk (a flat root staying flat, a grouped skill at depth 2-3 being
    # found) measure that default: a developer who exports ``=1`` would make
    # every one of those cells discover only the flat skill while still looking
    # like it tested the grouped library. Tests that want a specific depth set
    # it through ``monkeypatch`` explicitly.
    "LOCAL_OPERATOR_SKILL_MAX_DEPTH",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    # SDK base-URL overrides read by ``model/configure.py`` for Anthropic,
    # OpenAI, and OpenRouter (including login flavours such as
    # ``anthropic-key`` / ``openai-api-key``). Inherited from a developer's
    # shell or an active matched-evaluation proxy, they would redirect
    # unit-test specs away from the registry defaults; tests covering the
    # overrides set them explicitly.
    "ANTHROPIC_BASE_URL",
    "OPENAI_BASE_URL",
    "OPENROUTER_API_BASE",
    "OPENROUTER_BASE_URL",
    # The provider registry's ONLY callable ``env_keys`` resolver prefers this
    # over the API key, so leaving it ambient can flip both the value a test
    # resolves and the credential KIND reported for it.
    "ANTHROPIC_OAUTH_TOKEN",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_AI_STUDIO_API_KEY",
    "GEMINI_API_KEY",
    # Google Vertex AI: the GCP project/location name real cloud resources a
    # developer's shell points at, the OAuth client pair is a credential, and
    # the token-URI overrides are ESCAPE HATCHES that waive the pinned
    # token-endpoint check the suite asserts.
    "GOOGLE_CLOUD_PROJECT",
    "VERTEX_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "VERTEX_LOCATION",
    "GOOGLE_VERTEX_OAUTH_CLIENT_ID",
    "GOOGLE_VERTEX_OAUTH_CLIENT_SECRET",
    "GOOGLE_VERTEX_TOKEN_URI",
    "GOOGLE_VERTEX_OAUTH_TOKEN_URI",
    "GOOGLE_VERTEX_ALLOW_CUSTOM_TOKEN_URI",
    # Connect with Gemini uses a distinct Desktop registration and binding.
    "LOP_GOOGLE_AI_ULTRA_OAUTH_CLIENT_ID",
    "LOP_GOOGLE_AI_ULTRA_OAUTH_CLIENT_SECRET",
    "XAI_API_KEY",
    # Amazon Bedrock (``providers/bedrock``). The bearer token is a live
    # credential; ``LOP_BEDROCK_AUTH`` is an ESCAPE HATCH that forces the auth
    # mode (bearer vs SigV4), so inheriting it would push every resolution cell
    # down one branch while it looked like it tested the selection; and
    # ``LOP_BEDROCK_ENDPOINT_URL`` names the host that receives signed requests,
    # so a developer's staging/VPC value would aim the suite at a real endpoint.
    "AWS_BEARER_TOKEN_BEDROCK",
    "LOP_BEDROCK_AUTH",
    "LOP_BEDROCK_ENDPOINT_URL",
    # botocore's default credential chain, which the Bedrock SigV4 path
    # resolves through. Production code does not read these by name (botocore
    # does), so the walker cannot demand them — but a developer's exported AWS
    # identity would otherwise sign a test's request with real keys or pick a
    # real profile/region. Tests that cover the chain set their own values.
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_CONFIG_FILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "KIMI_API_KEY",
    "MOONSHOT_API_KEY",
    "ALIBABA_CLOUD_API_KEY",
    "DASHSCOPE_API_KEY",
    "RADIENT_API_KEY",
    "SERPAPI_API_KEY",
    "TAVILY_API_KEY",
    "FAL_API_KEY",
    # FAL's own SDK env name, honoured by the FAL image rung after FAL_API_KEY:
    # an inherited one would light the FAL rung in every cell that asserts
    # which rungs exist.
    "FAL_KEY",
    # The audio rungs' BYOK probes fall back to an exported key (the image
    # lane's FAL/OpenAI rule), so an inherited one would light the ElevenLabs
    # rung in every cell that asserts which rungs exist.
    "ELEVENLABS_API_KEY",
    "ZAI_API_KEY",
    "HF_TOKEN",
    # The anchor's directory on Windows (`PROGRAMDATA`): an inherited value would
    # point the operator-authority ANCHOR — the root of trust every loosening is
    # verified against — at whatever directory the runner happens to name, in a
    # suite whose operator tests are supposed to be reading a throwaway one. It
    # is a MACHINE directory rather than a secret, so the remedy is scrubbing
    # (which makes `anchor_dir` fall back to the platform default) rather than a
    # `_HARMLESS` note: a variable that names where trust lives is exactly the
    # "redirectable anchor path" the design forbids, and the suite should not
    # inherit one either.
    "PROGRAMDATA",
    # The three package-manager config dirs the mobile installer reads to work out
    # where pnpm and corepack keep what they manage for THEMSELVES
    # (`mobile/install.py`'s `_pnpm_home`/`_corepack_home`, which the fetch guard
    # resolves through before it refuses a tree it could build in). Each NAMES A
    # REAL-MACHINE RESOURCE and each STEERS BEHAVIOUR: an inherited `PNPM_HOME`
    # moves both pnpm's tools directory — the one the guard reads to recognise a
    # seeded pin — and the content-addressable store every install on the machine
    # shares through hard links; `XDG_DATA_HOME` moves those two through pnpm's
    # own fallback order; `COREPACK_HOME` moves the cache a corepack fetch writes
    # into. A suite that inherited any of them would have its children resolving
    # against, and writing to, whatever the developer's shell happened to name.
    # Safe for the tests that exercise these homes: they set them with
    # `monkeypatch.setenv` or stub the resolver, never inherit one.
    "PNPM_HOME",
    "XDG_DATA_HOME",
    "COREPACK_HOME",
    # Aida's kill switch (``aida/state.ENV_DISABLE``). An inherited value is the
    # escape-hatch class this list exists for: every cell that asserts her
    # behaviour — session created, pinned, cadence armed, pause honoured — would
    # silently drive a disabled install while looking like it tested the
    # feature, and the zero-footprint cells would pass for the wrong reason.
    # The aida conftest clears it for its own package; this scrubs it everywhere.
    "LOCAL_OPERATOR_NO_AIDA",
    # The Librarian's kill switch (``librarian.state.ENV_DISABLE``) — the same
    # escape-hatch class as Aida's above, with the same failure mode: every cell
    # asserting her state, pause or organized count would silently drive a
    # disabled install and pass for the wrong reason. Tests that exercise the
    # disabled path set it deliberately with ``monkeypatch.setenv``.
    "LOCAL_OPERATOR_NO_LIBRARIAN",
    # The startup shortcut's inheritance marker (``helpers.PATH_PRIMED_ENV``,
    # the bulk-resume lane's C1 cut): set by
    # ``setup_cross_platform_environment`` once a lineage has captured the
    # login shell's PATH, and read back so every descendant SKIPS that
    # round-trip. Inherited, it is the escape-hatch class this list exists for,
    # one level down from the guards above: a cell that asserts the PATH PRIME
    # itself — that the shell capture ran and its PATH was adopted — would take
    # the skip arm while looking like it tested the prime. Cells that want a
    # primed lineage set it explicitly (the helpers tests do).
    "LOCAL_OPERATOR_PATH_PRIMED",
    # Foreign-harness stores: these name the operator's real Claude/Codex/omp
    # roots. Inherited, an import test would read (and could import FROM) the
    # live stores rather than its fixture. The harness-import fixtures set the
    # roots they use explicitly.
    "CLAUDE_CONFIG_DIR",
    "CODEX_HOME",
    "PI_CODING_AGENT_DIR",
    "PI_CONFIG_DIR",
    "OMP_PROFILE",
    "PI_PROFILE",
    # The brokered GitHub bearer's env names, read by the git credential helper
    # (``network/credentials/github.py``) and written into every bash child by the
    # session's injection (``tools/builtin.py``). They name a CREDENTIAL: an
    # operator or a QA rig with either exported would hand every helper cell a
    # live bearer, and the cells asserting "a device that borrows nothing gets no
    # env" would read the shell's answer instead of the code's. Scrubbed rather
    # than explained.
    "GH_TOKEN",
    "GITHUB_TOKEN",
    # Its companion: the diagnostic scope the same injection writes beside the
    # bearer (a sha256 of that token plus the designation digest). It authorizes
    # nothing, but it is CREDENTIAL-DERIVED and it moves the helper's stderr:
    # `_repository_diagnostic` prints the denied-repo hint only when the value
    # matches the token/list in play. Inherited from a lop session's bash child
    # it would ride along with a live bearer and let a "no context → no hint"
    # cell read the shell's value instead of the one it sets. Scrubbed, like
    # the bearer it describes.
    "LOCAL_OPERATOR_GITHUB_DIAGNOSTIC_SCOPE",
    # Attachment store layout toggle (``session/attachments.py``): enables 2-hex-prefix
    # shard directories on write. Inherited from an operator shell it would make flat-layout
    # default tests write into sharded subdirectories instead.
    "LOP_SHARD_ATTACHMENTS",
    # The OSC 8 hyperlink capability markers of the REAL terminal the suite is
    # run from (``terminals.py::is_hyperlinked``, the supplement file callouts'
    # paint decision): ``VTE_VERSION`` is exported by every VTE-based terminal
    # (GNOME Terminal, Tilix, gnome-console) and ``KONSOLE_VERSION`` by
    # Konsole, and both are READ as values -- a version integer compared
    # against a minimum -- so an inherited one moves the branch: a cell
    # painting through the ambient probe would take the link path on a VTE
    # host while CI takes plain text, green either way. Scrubbed rather than
    # explained: the probe's own cells pin ``is_hyperlinked`` through explicit
    # env maps (``test_link_targets.py``) and the callout cells pin
    # ``hyperlinks=`` (``test_supplement_surface.py``), so nothing needs a live
    # terminal's value to survive -- and with it scrubbed no unpinned cell can
    # silently measure the developer's machine as the terminal under test.
    "VTE_VERSION",
    "KONSOLE_VERSION",
    # The hyperlink escape hatch (``terminals.py::HYPERLINKS_ENV``), the same
    # ESCAPE-HATCH class as the ``ALLOW_*`` names above: it overrides BOTH
    # directions of the detection every ``is_hyperlinked`` cell asserts, so an
    # operator's exported value would move a cell onto a forced branch while
    # it still looked like it tested the probe. Cells that mean a forced
    # branch pass it in their own env map (``test_link_targets.py`` pins both
    # directions that way), which keeps the opt-in visible.
    "LOCAL_OPERATOR_HYPERLINKS",
    # Built-in plugin OAuth endpoints and client overrides (``plugins/oauth.py``).
    # Inherited from a developer's shell they would point tests at a real broker
    # or real GCP/Entra OAuth clients and secrets; tests that exercise overrides
    # set them explicitly via monkeypatch.
    "LOCAL_OPERATOR_OAUTH_BROKER_URL",
    "LOCAL_OPERATOR_GOOGLE_OAUTH_CLIENT_ID",
    "LOCAL_OPERATOR_GOOGLE_OAUTH_CLIENT_SECRET",
    "LOCAL_OPERATOR_MS_OAUTH_CLIENT_ID",
    "LOCAL_OPERATOR_MS_OAUTH_TENANT_ID",
    # Which lending device's bot the git remote helper uses (``forge/node_env.py``). Set by
    # ``forge-agent push --device`` for the git it starts, so a suite run from a git hook of such
    # a push would inherit it and pick the wrong one of two bots.
    "LOCAL_OPERATOR_FORGE_DEVICE",
    "LOP_CLOUD_GENERATION",
    "LOP_CLOUD_LOG_LEVEL",
    "LOP_CLOUD_REPO_REF",
    "LOP_CLOUD_REPO_SHA",
    "LOP_CLOUD_REPO_URL",
    # A Cloud supervisor's private answer socket must never select a test's session.
    "LOP_CLOUD_REQUEST_FD",
    "LOP_CLOUD_RESTORE",
    "LOP_CLOUD_SERVER_BASE_URL",
    "LOP_CLOUD_SESSION_ID",
    "LOP_CLOUD_WORKSPACE",
    "LOP_RUNNER_REEXECED",
    "LOP_RUN_TOKEN",
    "LOP_RUN_TOKEN_FD",
    "LOP_RUN_TOKEN_PARAMETER_ARN",
    # Tiktoken's local BPE cache directory overrides (``compaction/tokens.py``
    # ``has_local_tokenizer_cache``). Inheriting a host directory would make
    # offline/pre-READY tokenizer cache tests depend on the developer's machine.
    "TIKTOKEN_CACHE_DIR",
    "DATA_GYM_CACHE_DIR",
)

#: The two escape hatches that keep a test from reaching the developer's real
#: DESKTOP, set in the PROCESS environment at import time as well as per test by
#: ``isolate_environment``.
#:
#: WHY BOTH. ``monkeypatch.setenv`` in the autouse fixture is enough for the test
#: process itself and enough for a child that copies ``os.environ`` wholesale —
#: but the e2e and rig builders deliberately hand a child a FILTERED environment
#: (dropping ``CMUX_*``/``LOP_*``), and a builder that constructs its mapping
#: from scratch never sees a fixture's value at all. Those children are real
#: ``lop`` runtimes started against a scratch store, and a runtime with neither
#: switch announces a parked gate through ``detached_notify`` — a genuine
#: ``osascript display notification`` on this machine. Setting them here, at
#: import, means every child built from any spelling of the environment inherits
#: them, which is the only version of this gate a spawned process can honour.
#:
#: The fixture still sets them per test: a test that wants to exercise the
#: notification path unsets or monkeypatches around that (the visible, deliberate
#: opt-in), and that must keep working — a test that cleared the variable could
#: otherwise leave the suite's later tests un-gated in the same xdist worker.
_PROCESS_DESKTOP_GATES: tuple[tuple[str, str], ...] = (
    ("LOCAL_OPERATOR_NO_NOTIFICATIONS", "1"),
    ("LOCAL_OPERATOR_NO_DESKTOP_LAUNCH", "1"),
    # The speakers are the operator's just as the desktop is: a test that clears
    # the notification switch to exercise a banner leg must still never play a
    # notification sound (`notifications/sound.py`). A sound test opts in with
    # `LOCAL_OPERATOR_SOUND_BACKEND=null`, which needs no speakers.
    ("LOCAL_OPERATOR_NO_SOUND", "1"),
    # The runtime standby (``session/runtime/standby.py``) is an interpreter the
    # warming console FORKS and holds a private descriptor to: it is a child of
    # that host, publishes nothing until it is adopted, and exits the instant the
    # host's end of the channel closes. The suite drives ``cli.main()`` for
    # ``serve`` and the TUI launch, which are the two warming points, and a run
    # without this switch left real standbys running under roots the suite had
    # already deleted (measured on the branch that introduced them). The
    # standby's own tests clear it for the processes they start and reap.
    ("LOP_RUNTIME_STANDBY_DISABLED", "1"),
)


def arm_process_desktop_gates() -> None:
    """Set every process-wide desktop escape hatch, before anything else runs.

    Idempotent and safe to call twice (import time and ``pytest_configure``),
    which it deliberately is: conftest import order differs between a plain run
    and an xdist worker's, and a gate that depends on which of the two happened
    first is a gate that fails open on the path nobody tested.
    """
    for name, value in _PROCESS_DESKTOP_GATES:
        os.environ[name] = value


def scrub_import_time_environment() -> None:
    """Clear resource destinations before production modules capture them.

    A function-scoped fixture runs after collection: relay imports open_trace
    while collecting its tests, so clearing the variable in that fixture leaves
    the already-captured output path live. Match the desktop gates' import-time
    and configure-time protection without changing production's once-at-import
    semantics. A tracing test can still opt in afterward in its own subprocess.
    """
    os.environ.pop("LOP_OPEN_TRACE", None)


# At IMPORT, not only in a hook: a collection-time import (a module-scope helper,
# a fixture that builds a child env) runs before ``pytest_configure`` in a worker
# that receives already-collected items, and the whole point of setting it here
# is that no child can be spawned before it is in the environment.
arm_process_desktop_gates()
scrub_import_time_environment()


#: The venv this suite runs from, resolved before any test can patch
#: ``sys.prefix``. See :func:`refuse_real_venv_plant`.
_SUITE_PREFIX = os.path.realpath(sys.prefix)
#: The wrapper :func:`refuse_real_venv_plant` installed, so a second call is a no-op.
_GUARDED_LINK_PATH: Callable[[], Path | None] | None = None


def refuse_real_venv_plant() -> None:
    """Never re-point the suite's own ``<venv>/bin/Local Operator``.

    The per-test runtime root keeps the IMAGE out of the operator's tree, but
    the link that names it lives in ``sys.prefix``: a test reaching a spawn or
    plant path (``test_daemon_plist_refresh.py``, and the nested pytest in
    ``secrets/test_broker_sweep.py``, both reproduced it) re-pointed the
    worktree's real link at the per-test runtime root, and
    ``tmp_path_retention_policy = "failed"`` then deleted that root and left
    the link dangling. ``branded_link_path`` is where ``ensure_branded_interpreter``
    and ``should_reexec`` both learn where to plant, so for the suite's own
    prefix it answers ``None`` (rung 2).

    Keyed on the PATH rather than opt-in by marker: the cells that exercise the
    plant (``test_procname.py``'s ``branded`` fixture, the cross-tree cells)
    patch ``sys.prefix`` to a fake venv under ``tmp_path`` and pass through.
    Installed at IMPORT, not in a function-scoped fixture, because the nested
    run plants from a MODULE-scoped teardown, after every function-scoped patch
    has been undone. A test that monkeypatches ``branded_link_path`` gets this
    wrapper back on undo. A child that does not load this conftest is not
    covered.
    """
    global _GUARDED_LINK_PATH
    from local_operator import procname

    current = procname.branded_link_path
    if current is _GUARDED_LINK_PATH:
        return

    def guarded() -> Path | None:
        if os.path.realpath(sys.prefix) == _SUITE_PREFIX:
            return None
        return current()

    _GUARDED_LINK_PATH = guarded
    procname.branded_link_path = guarded


refuse_real_venv_plant()


class RuntimeRootEscape(RuntimeError):
    """A test could resolve a runtime root outside its own scratch tree."""


def _passwd_runtime_root() -> Path | None:
    """The operator's REAL runtime root, as ``procname.runtime_root`` derives it."""
    try:
        import pwd

        from local_operator.install_defaults import STABLE_ROOT_RELATIVE

        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    except Exception:  # noqa: BLE001 — no passwd entry: there is no real root to reach
        return None
    return home / STABLE_ROOT_RELATIVE / "runtime"


#: The operator's real runtime root, read ONCE at import — before any test can
#: monkeypatch ``pwd`` — so the guard below compares against the machine's root
#: and never against a fixture's fake passwd home.
_REAL_RUNTIME_ROOT = _passwd_runtime_root()
#: Every real-root answer the guard refused, in order. Production callers of
#: ``runtime_root`` swallow exceptions by design (a brand is decoration), so the
#: raise alone would be silent; this list is what makes the refusal LOUD — the
#: per-test check in ``isolate_environment`` and ``pytest_sessionfinish`` fail
#: the run on any entry. See :func:`drain_runtime_root_escapes`.
_RUNTIME_ROOT_ESCAPES: list[str] = []
#: The wrapper :func:`refuse_real_runtime_root` installed, so a second call is a no-op.
_GUARDED_RUNTIME_ROOT: Callable[[], Path | None] | None = None


def _is_within(path: Path, root: Path) -> bool:
    resolved = Path(os.path.realpath(path))
    bound = Path(os.path.realpath(root))
    return resolved == bound or bound in resolved.parents


def drain_runtime_root_escapes() -> list[str]:
    """Return and clear the recorded escapes (for the cells that provoke one)."""
    drained = list(_RUNTIME_ROOT_ESCAPES)
    _RUNTIME_ROOT_ESCAPES.clear()
    return drained


def refuse_real_runtime_root() -> None:
    """Make ``procname.runtime_root()`` refuse the operator's real root, process-wide.

    The per-test override in ``isolate_environment`` covers a test BODY. It does
    not cover code that runs while no function-scoped fixture is active —
    collection-time imports, a module- or session-scoped fixture's teardown
    (after every function-scoped ``monkeypatch`` has been undone), a hook. There
    the variable is back to whatever the process had, and an unset variable
    makes ``runtime_root()`` fall back to the passwd home — the operator's real
    ``~/.local/share/lop/runtime`` — with nothing failing: every production
    caller treats a missing brand as decoration and swallows the error.

    So the answer is checked at the one function every plant, sweep and repair
    asks. A real-root answer is recorded AND raised: the raise stops the write
    on every path that does not catch it, and the record fails the run on the
    paths that do. Installed at IMPORT for the same reason as
    :func:`refuse_real_venv_plant`. A test that monkeypatches ``runtime_root``
    gets this wrapper back on undo. A child process that does not load this
    conftest is covered by the import-time default root instead (see
    ``_SUITE_RUNTIME_ROOT``), not by this wrapper.
    """
    global _GUARDED_RUNTIME_ROOT
    from local_operator import procname

    current = procname.runtime_root
    if current is _GUARDED_RUNTIME_ROOT:
        return

    def guarded() -> Path | None:
        answer = current()
        if (
            answer is not None
            and _REAL_RUNTIME_ROOT is not None
            and _is_within(answer, _REAL_RUNTIME_ROOT)
        ):
            message = (
                f"procname.runtime_root() answered {answer}, inside the operator's REAL "
                f"runtime root {_REAL_RUNTIME_ROOT}; refused so nothing is planted, "
                "swept or replaced there. LOCAL_OPERATOR_RUNTIME_ROOT was "
                f"{os.environ.get('LOCAL_OPERATOR_RUNTIME_ROOT')!r}."
            )
            _RUNTIME_ROOT_ESCAPES.append(message)
            raise RuntimeRootEscape(message)
        return answer

    _GUARDED_RUNTIME_ROOT = guarded
    procname.runtime_root = guarded


def _make_suite_runtime_root() -> str:
    """A process-lifetime runtime root outside the operator's tree.

    Removed at interpreter exit rather than in ``pytest_sessionfinish``: every
    process that imports this module makes one — xdist workers, and nested runs
    that import a fixture from here without its hooks — and only ``atexit``
    reaches all of them.
    """
    import atexit
    import tempfile

    root = tempfile.mkdtemp(prefix="lop-test-runtime-")
    atexit.register(shutil.rmtree, root, True)
    return root


#: The runtime root this process (and every child it spawns) uses OUTSIDE a test
#: body. Set in the environment at import, replacing any inherited value, so a
#: child that never loads this conftest — and code that runs after a test's
#: ``monkeypatch`` is undone — still resolves a scratch root instead of falling
#: back to the passwd home. ``isolate_environment`` still gives each test its
#: own root on top of this; monkeypatch's undo restores THIS value, not "unset".
#: Removed at interpreter exit (see :func:`_make_suite_runtime_root`).
_SUITE_RUNTIME_ROOT = _make_suite_runtime_root()
os.environ["LOCAL_OPERATOR_RUNTIME_ROOT"] = _SUITE_RUNTIME_ROOT
refuse_real_runtime_root()


def assert_runtime_root_isolated(scratch: Path) -> Path:
    """Fail unless ``procname.runtime_root()`` resolves under ``scratch``.

    Checking that ``LOCAL_OPERATOR_RUNTIME_ROOT`` is SET is not enough: the
    failure this exists for was the code IGNORING it. A reviewer mutation that
    made ``runtime_root()`` skip the variable let ``test_procname.py`` fixtures
    delete and republish the operator's real ``~/.local/share/lop/runtime/<key>``
    — the image every venv on the machine executes. So this asks the function
    itself, compares its answer with the passwd-home root it would fall back
    to, and raises naming both paths before the test body can plant anything.
    """
    value = os.environ.get("LOCAL_OPERATOR_RUNTIME_ROOT", "")
    if not value:
        raise RuntimeRootEscape(
            "LOCAL_OPERATOR_RUNTIME_ROOT is unset or empty at fixture time; "
            "procname.runtime_root() would fall back to the operator's real root "
            f"{_passwd_runtime_root()}"
        )
    from local_operator import procname

    resolved = procname.runtime_root()
    if resolved is None:
        raise RuntimeRootEscape("procname.runtime_root() answered None under the suite's override")
    answer = Path(os.path.realpath(resolved))
    real = _passwd_runtime_root()
    if real is not None:
        real_resolved = Path(os.path.realpath(real))
        if answer == real_resolved or real_resolved in answer.parents:
            raise RuntimeRootEscape(
                f"procname.runtime_root() resolved to {answer}, the operator's REAL "
                f"runtime root ({real_resolved}); refusing to run a test that could "
                "plant or delete there"
            )
    bound = Path(os.path.realpath(scratch))
    if answer != bound and bound not in answer.parents:
        raise RuntimeRootEscape(
            f"procname.runtime_root() resolved to {answer}, outside this test's "
            f"scratch tree {bound}"
        )
    return resolved


class _BrokerFree:
    """A test-only no-spawn contract, NOT containment of native/fork callers.

    State outlives ordinary fixture patches. In particular, a caught refusal or
    a fixture finalizer cannot erase the evidence before the terminal audit.
    Discovery is deliberately separate from the legacy forgiving broker sweep:
    uncertainty here must fail, never turn into permission to signal a PID.
    """

    LIMIT = 4096

    def __init__(self, anchors: tuple[Path, ...]) -> None:
        self.anchors = tuple(path.absolute() for path in anchors)
        self.violations: list[str] = []
        self.candidates: set[Path] = set()
        self.artifacts: set[Path] = set()
        self.pytest_aliases: dict[Path, Path] = {}
        self.patch = pytest.MonkeyPatch()
        self.deriving = False
        self.session: pytest.Session | None = None
        from local_operator.secrets import protocol

        self.socket_path = protocol.socket_path
        self.lock_path = protocol.lock_path

    def fail(self, message: str) -> None:
        # Bounded diagnostics, but never drop the fact that the contract failed.
        if message not in self.violations and len(self.violations) < 64:
            self.violations.append(message)

    def owned(self, path: Path) -> bool:
        """Validate lexically BEFORE lstat; never resolve a foreign symlink."""
        if ".." in path.parts:
            self.fail("broker-free path contains parent traversal")
            return False
        path = path.absolute()
        anchor = next((root for root in self.anchors if path.is_relative_to(root)), None)
        if anchor is None:
            self.fail(f"broker-free foreign candidate: {path}")
            return False
        current = Path(path.anchor)
        try:
            for part in path.parts[1:]:
                current /= part
                try:
                    info = current.lstat()
                except FileNotFoundError:
                    break
                if stat.S_ISLNK(info.st_mode):
                    self.fail(f"broker-free symlink candidate: {current}")
                    return False
                if current != path and not stat.S_ISDIR(info.st_mode):
                    self.fail(f"broker-free non-directory ancestor: {current}")
                    return False
                if current.is_relative_to(anchor) and hasattr(os, "getuid"):
                    if info.st_uid != os.getuid():
                        self.fail(f"broker-free foreign-owned candidate: {current}")
                        return False
        except Exception as exc:  # noqa: BLE001 — uncertainty poisons the run
            self.fail(f"broker-free inspection failed: {type(exc).__name__}")
            return False
        return True

    def remember(self, base: Path | None) -> None:
        from local_operator.paths import config_dir

        candidate = Path(base if base is not None else config_dir()).absolute()
        if not self.owned(candidate):
            return
        if candidate not in self.candidates and len(self.candidates) >= self.LIMIT:
            self.fail("broker-free candidate limit reached")
            return
        self.candidates.add(candidate)
        # Existing pure protocol functions retain the exact fallback name even
        # when a finalizer deletes its config root. Never enumerate shared /tmp.
        try:
            self.deriving = True
            paths = (self.socket_path(candidate), self.lock_path(candidate))
        except Exception as exc:  # noqa: BLE001 — not an empty candidate set
            self.fail(f"broker-free derivation failed: {type(exc).__name__}")
            return
        finally:
            self.deriving = False
        self.artifacts.update(paths)

    def record_numbered(self, parent: Path, prefix: str, target: Path) -> None:
        """Record pytest's expected alias, never adopt the observed link value.

        mktemp's numbered-directory return is the provenance. Repeated prefixes
        update only the alias expectation; every numbered config/fallback name
        remains in candidates/artifacts, including after pytest deletes a dir.
        """
        parent = parent.absolute()
        target = target.absolute()
        prefix = os.path.normpath(prefix)
        if not self.owned(parent) or not self.owned(target):
            return
        if (
            prefix in (".", "..")
            or Path(prefix).name != prefix
            or target.parent != parent
            or not target.name.startswith(prefix)
            or not target.name[len(prefix) :].isdigit()
        ):
            self.fail("broker-free invalid pytest numbered-directory provenance")
            return
        self.remember(target)
        alias = parent / (prefix + "current")
        if alias not in self.pytest_aliases and len(self.pytest_aliases) >= self.LIMIT:
            self.fail("broker-free pytest alias limit reached")
            return
        self.pytest_aliases[alias] = target

    def audit_pytest_alias(self, alias: Path) -> None:
        """Validate an exact recorded leaf without resolving/traversing its target."""
        expected = self.pytest_aliases[alias]
        if not self.owned(alias.parent) or not self.owned(expected):
            return
        try:
            info = alias.lstat()
            if not stat.S_ISLNK(info.st_mode):
                self.fail("broker-free recorded pytest alias is not a symlink")
                return
            if hasattr(os, "getuid") and info.st_uid != os.getuid():
                self.fail("broker-free recorded pytest alias has foreign owner")
                return
            if os.readlink(alias) != str(expected):
                self.fail("broker-free recorded pytest alias target changed")
        except FileNotFoundError:
            # pytest creates convenience aliases best-effort. Missing aliases
            # do not remove the separately retained numbered target/fallbacks.
            return
        except Exception as exc:  # noqa: BLE001 — provenance uncertainty fails
            self.fail(f"broker-free pytest alias inspection failed: {type(exc).__name__}")

    def discover(self, roots: tuple[Path, ...]) -> None:
        """Bound each deterministic walk; callers never rescan basetemp per cell."""
        pending = list(sorted(set(roots), reverse=True))
        entries = 0
        while pending:
            root = pending.pop()
            if root in self.pytest_aliases:
                self.audit_pytest_alias(root)
                continue
            if not self.owned(root):
                continue
            self.remember(root)
            try:
                with os.scandir(root) as stream:
                    children = []
                    for child in stream:
                        entries += 1
                        if entries > self.LIMIT:
                            self.fail("broker-free discovery entry limit reached")
                            return
                        children.append(child)
                for child in sorted(children, key=lambda entry: entry.name, reverse=True):
                    path = Path(child.path)
                    if path in self.pytest_aliases:
                        self.audit_pytest_alias(path)
                        continue  # target is independent; never traverse an alias
                    if not self.owned(path):
                        continue
                    if child.is_dir(follow_symlinks=False):
                        pending.append(path)
            except FileNotFoundError:
                # The retained candidate and derived paths are still audited.
                continue
            except Exception as exc:  # noqa: BLE001 — inspection is fail-closed
                self.fail(f"broker-free discovery failed: {type(exc).__name__}")

    def audit(self) -> None:
        for alias in sorted(self.pytest_aliases):
            self.audit_pytest_alias(alias)
        for artifact in sorted(self.artifacts):
            if not self.owned(artifact):
                continue
            try:
                # Exact derived fallback paths can be outside owned roots. Do not
                # follow a socket/lock symlink or connect to a claimed broker.
                artifact.lstat()
            except FileNotFoundError:
                continue
            except Exception as exc:  # noqa: BLE001 — no status or signal fallback
                self.fail(f"broker-free artifact inspection failed: {type(exc).__name__}")
            else:
                self.fail(f"broker-free unexpected broker artifact: {artifact}")

    def deny_spawn(self, base: Path | None) -> None:
        self.remember(base)
        self.fail("broker-free denied _spawn_broker")
        raise RuntimeError("broker-free denied _spawn_broker")

    def install(self) -> None:
        """Combined setup for synthetic controls; real hooks split the phases."""
        self.install_broker_guards()
        self.install_subprocess_guard()

    def install_broker_guards(self) -> None:
        from local_operator.secrets import client, protocol

        state = self
        temporary = Path(os.environ["TMPDIR"])
        if not self.owned(temporary):
            raise pytest.UsageError("--broker-free TMPDIR must be inside an owned root")
        # Protocol fallbacks stay private even if a plugin cached system /tmp.
        self.patch.setattr(tempfile, "tempdir", str(temporary))

        def socket_path(base=None):
            if not state.deriving:
                state.remember(base)
            return state.socket_path(base)

        def lock_path(base=None):
            if not state.deriving:
                state.remember(base)
            return state.lock_path(base)

        self.patch.setattr(client, "_spawn_broker", self.deny_spawn)
        self.patch.setattr(protocol, "socket_path", socket_path)
        self.patch.setattr(protocol, "lock_path", lock_path)
        # client imported these by name before installation; patch both aliases
        # so late finalizers cannot derive an unrecorded fallback rendezvous.
        self.patch.setattr(client, "socket_path", socket_path)
        self.patch.setattr(client, "lock_path", lock_path)

        from _pytest.tmpdir import TempPathFactory

        original_mktemp = TempPathFactory.mktemp

        def mktemp(factory, basename, numbered=True):
            # getbasetemp() can recursively delete _given_basetemp on first
            # access. Inspect only initialized metadata before delegating.
            parent = getattr(factory, "_basetemp", None)
            if not isinstance(parent, Path) or not state.owned(parent):
                state.fail("broker-free uninitialized or unsupported pytest factory")
                raise RuntimeError("broker-free uninitialized or unsupported pytest factory")
            try:
                if not stat.S_ISDIR(parent.lstat().st_mode):
                    raise RuntimeError("temporary root is not a directory")
            except Exception as exc:  # noqa: BLE001 — stale roots must not initialize
                state.fail(f"broker-free stale pytest factory root: {type(exc).__name__}")
                raise RuntimeError("broker-free stale pytest factory root") from exc
            prefix = os.path.normpath(basename)
            if prefix in (".", "..") or Path(prefix).name != prefix:
                state.fail("broker-free invalid pytest temporary prefix")
                raise RuntimeError("broker-free invalid pytest temporary prefix")
            if not state.owned(parent) or not state.owned(parent / prefix):
                raise RuntimeError("broker-free foreign pytest temporary root")
            target = original_mktemp(factory, basename, numbered=numbered)
            if numbered:
                state.record_numbered(parent, basename, target)
            else:
                state.remember(target)
            return target

        self.patch.setattr(TempPathFactory, "mktemp", mktemp)

    def install_subprocess_guard(self) -> None:
        state = self

        class NoSubprocess(subprocess.Popen[bytes]):
            def __init__(self, *args, **kwargs):
                state.fail("broker-free denied subprocess.Popen")
                raise RuntimeError("broker-free denied subprocess.Popen")

        self.patch.setattr(subprocess, "Popen", NoSubprocess)


_BROKER_FREE: _BrokerFree | None = None


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--broker-free",
        action="store_true",
        default=False,
        help="Fail-closed in-process tests: no broker/subprocess; requires explicit -n0",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("broker_free"):
        for item in items:
            if item.get_closest_marker("allow_secret_broker"):
                raise pytest.UsageError("--broker-free conflicts with allow_secret_broker")


def pytest_unconfigure(config: pytest.Config) -> None:
    global _BROKER_FREE
    if _BROKER_FREE is not None:
        state = _BROKER_FREE
        try:
            # Other hooks/finalizers may run after sessionfinish and catch a
            # refusal. The final verdict must share the guard-removal boundary,
            # not discard a late ledger entry with an already-OK session.
            state.discover(state.anchors)
            state.audit()
            _broker_free_verdict(state)
        finally:
            state.patch.undo()
            _BROKER_FREE = None


def _broker_free_verdict(state: _BrokerFree) -> None:
    if state.violations:
        print("\n".join(state.violations), file=sys.stderr)
        if state.session is not None and state.session.exitstatus == pytest.ExitCode.OK:
            state.session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_configure(config: pytest.Config) -> None:
    """Re-assert the desktop gates once pytest owns the process.

    Cheap, and it covers the one case import-time cannot: a plugin or an earlier
    conftest that cleared the environment between this module's import and the
    session's first test.
    """
    arm_process_desktop_gates()
    scrub_import_time_environment()


@pytest.hookimpl(specname="pytest_configure", tryfirst=True)
def pytest_broker_free_prepare(config: pytest.Config) -> None:
    """Deny broker starts before trusted configure-time identity preflight.

    General subprocess denial starts in the late hook: the unchanged root
    identity check must still run its bounded -P interpreter probe. This leaves
    trusted CONFIGURE hooks unsealed, not an argv whitelist or OS containment.
    Arbitrary plugins/equal-priority later registration are outside this lease.
    """
    if config.getoption("broker_free"):
        arm_process_desktop_gates()
        scrub_import_time_environment()
        global _BROKER_FREE
        if config.getoption("numprocesses", default=None) != 0:
            raise pytest.UsageError("--broker-free requires explicit -n0 (no workers)")
        base = config.getoption("basetemp")
        home = os.environ.get("HOME")
        directory = os.environ.get("LOCAL_OPERATOR_CONFIG_DIR")
        temporary = os.environ.get("TMPDIR")
        if not isinstance(base, str) or not base or not home or not directory or not temporary:
            raise pytest.UsageError("--broker-free requires isolated HOME/config/TMPDIR/basetemp")
        if os.name != "nt":
            import pwd

            if Path(home).absolute() == Path(pwd.getpwuid(os.getuid()).pw_dir):
                raise pytest.UsageError("--broker-free refuses the account's real HOME")
        state = _BrokerFree((Path(base), Path(home)))
        for root in (Path(base), Path(home), Path(directory), Path(temporary)):
            if not state.owned(root):
                raise pytest.UsageError("; ".join(state.violations))
        _BROKER_FREE = state
        state.install_broker_guards()
        state.remember(Path(directory))


@pytest.hookimpl(specname="pytest_configure", trylast=True)
def pytest_broker_free_seal(config: pytest.Config) -> None:
    """Seal before collection, only after normal configure hooks succeeded.

    Historic configure hooks cannot be wrappers. Explicit phase priorities keep
    broker prevention active during preflight without weakening tree identity.
    """
    if config.getoption("broker_free"):
        if _BROKER_FREE is None:
            raise pytest.UsageError("broker-free early configuration did not complete")
        _BROKER_FREE.install_subprocess_guard()


@pytest.fixture(scope="session", autouse=True)
def warm_tiktoken_encoding() -> None:
    """Download the BPE table ONCE, before any test measures the event loop.

    ``tiktoken.get_encoding`` caches under ``tempfile.gettempdir()`` and
    DOWNLOADS the table on a miss. Measured here: 1239 ms cold, 0 ms warm. The
    compaction rulers call it inline on the event loop for small histories —
    correct, because the thread hop costs more than the encode it saves — but
    nothing in that threshold anticipated a multi-second network call hiding
    behind the first invocation.

    That made ``test_the_loop_stays_responsive_while_several_subagents_run``
    fail on CI and pass locally: a developer box has run the tokenizer before,
    a fresh runner has not. It is the same class of problem
    ``isolate_environment`` exists for — a test must not depend on ambient
    machine state, and "has this machine downloaded the BPE table?" is exactly
    that.

    Warming rather than loosening the assertion is deliberate. That bound is
    calibrated evidence (1353 ms before the compaction fix, 139 ms after), so
    widening it to swallow a cold download would blind it to the regression it
    exists to catch.

    Warmed through the project's own ``_get_encoding`` rather than by calling
    ``tiktoken.get_encoding`` directly, so it primes the module-level cache the
    rulers actually read as well as the on-disk BPE file. Under ``xdist`` each
    worker is its own process and runs this fixture itself; only the first pays
    the download, because the disk cache is shared.

    WHY THIS CHECKS THE CACHE FILE INSTEAD OF JUST CATCHING THE FAILURE. An
    earlier version wrapped the call in ``except Exception: pass``, reasoning
    that an offline box would simply fall through. It does not: with the
    network unreachable, ``_get_encoding()`` blocks for **75.7 s** (measured,
    via a dead proxy) inside urllib's retry ladder before giving up and
    returning ``None``. Swallowing the exception makes the fixture free only
    once it has already cost every offline test session more than a minute.
    tiktoken has no connect timeout to configure here, so the fix is not to
    catch the failure faster but to avoid attempting the download at all.

    So: derive the cache path exactly as tiktoken does — SHA-1 of the BPE URL,
    under ``TIKTOKEN_CACHE_DIR`` / ``DATA_GYM_CACHE_DIR`` / ``<tmp>/
    data-gym-cache`` — and warm ONLY when the file is already there. A machine
    with a cold cache and no network skips instantly and keeps the chars/4
    fallback it would have used anyway. A machine with a cold cache and a
    working network is the one case still paying the download, and it pays it
    inside whichever test touches the tokenizer first, exactly as before this
    fixture existed.

    ``LOCAL_OPERATOR_WARM_TIKTOKEN=1`` forces the download for a CI image that
    wants to populate the cache deliberately.
    """
    import hashlib
    import tempfile

    bpe_url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    cache_dir = (
        os.environ.get("TIKTOKEN_CACHE_DIR")
        or os.environ.get("DATA_GYM_CACHE_DIR")
        or os.path.join(tempfile.gettempdir(), "data-gym-cache")
    )
    cached = os.path.join(cache_dir, hashlib.sha1(bpe_url.encode()).hexdigest())
    if not os.path.exists(cached) and os.environ.get("LOCAL_OPERATOR_WARM_TIKTOKEN") != "1":
        return

    try:
        from local_operator.compaction.tokens import _get_encoding

        _get_encoding()
    except Exception:  # noqa: BLE001 — warming is an optimisation, never a gate
        pass


def _suspend_test_cache_recording(module_name: str) -> AbstractContextManager[None]:
    """Pause `ci_test_cache` during `sys.modules`-gated cross-test state resets.

    Suspends only when ``module_name`` is purely ambient (not already imported
    or executed by the current test). Looks up ``tests.ci_test_cache`` lazily
    so ordinary runs never import it.
    """
    mod: Any = sys.modules.get("tests.ci_test_cache")
    if mod is None:
        return nullcontext()
    return mod.suspend_recording(module_name)


@pytest.fixture(autouse=True)
def restore_active_locale() -> Iterator[None]:
    """Give every worker's next test English copy, including cached constants.

    The active locale is deliberately process-global: a live language switch
    updates every resolver and registered module constant. That same lifetime
    crosses test boundaries in xdist workers; fixing only known language tests
    leaves the next app/config-driven mutator free to contaminate unrelated
    English assertions (the marker receipt became ``1 image jointe`` in CI).

    Use the public setter, not a scalar monkeypatch: restoring the locale alone
    leaves constants materialised by refresh callbacks in the old language.
    The monkeypatch fixture below makes its undo precede this teardown, so
    refreshers read the real catalogue rather than a deleted fixture tree, and
    test-only callbacks/eligibility patches cannot participate in the reset.

    Skips importing ``local_operator.i18n.text`` when it is not yet in
    ``sys.modules``: an unimported module starts at ``"en"`` on first import,
    and the ``finally`` branch still checks ``sys.modules`` in case the test
    imported and mutated it.
    """
    text: Any = sys.modules.get("local_operator.i18n.text")
    if text is not None:
        with _suspend_test_cache_recording("local_operator.i18n.text"):
            text.set_active_locale("en")
    try:
        yield
    finally:
        text = sys.modules.get("local_operator.i18n.text")
        if text is not None:
            with _suspend_test_cache_recording("local_operator.i18n.text"):
                text.set_active_locale("en")


@pytest.fixture(autouse=True)
def restore_gil_switch_interval() -> Iterator[None]:
    """Undo an interactive entry point's process-global GIL-slice tuning.

    ``serve``/runtime/mobile/relay startup shortens ``sys.setswitchinterval``
    from 5 ms to 1 ms; tests that start a real serving loop would otherwise
    leave that change in the worker for every later test in the same process
    (and for ``pytest_sessionfinish``). Each test gets the interval it started
    with, whether it passes or fails.
    """
    previous = sys.getswitchinterval()
    try:
        yield
    finally:
        if sys.getswitchinterval() != previous:
            sys.setswitchinterval(previous)


@pytest.fixture(autouse=True)
def no_real_pkexec(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may launch the machine's real pkexec.

    ``elevate.pkexec_path`` resolves pkexec from FIXED system paths, not ``PATH``
    (agent review R1-5 on #3950), so the old way of hiding it — patching
    ``shutil.which`` — no longer does, and on a host with ``/usr/bin/pkexec`` (and
    passwordless sudo) a test that reached ``run_elevated`` would raise a real
    privileged prompt. The test-launcher-only seam is pinned to a path that does
    not exist; a test that wants a pkexec host points it at a shim of its own.
    """
    from local_operator.operator import elevate

    monkeypatch.setattr(
        elevate, "_PKEXEC_CANDIDATES_OVERRIDE", ("/nonexistent/lop-test-no-real-pkexec",)
    )


@pytest.fixture
def monkeypatch(restore_active_locale: None) -> Iterator[pytest.MonkeyPatch]:
    """Keep pytest's standard patch API, but declare locale teardown ordering.

    An autouse fixture alone does not guarantee this dependency: other autouse
    fixtures already request monkeypatch. Declaring it here ensures pytest
    unwinds ALL fixture-owned patches before running locale refresh callbacks,
    even when a test fails. This context has the same undo semantics as pytest's
    built-in fixture; it does not undo patches early from another finalizer.
    """
    with pytest.MonkeyPatch.context() as patch:
        yield patch


@pytest.fixture(autouse=True)
def isolate_environment(tmp_path_factory, monkeypatch):
    """Point HOME at a scratch dir and clear provider/config env vars.

    Autouse and function-scoped: every test gets a fresh HOME, so nothing can
    read or write the developer's real ``~/.local-operator`` (auth.db included)
    and no test can be made to pass by ambient credentials.

    Deliberately ONLY the environment. An earlier version also patched
    ``Path.home`` and ``os.path.expanduser``, which broke 38 tests: several set
    HOME themselves and assert on path shortening, and ``expanduser`` is called
    with ``Path`` objects as well as ``str``. ``Path.home()`` reads HOME on
    POSIX and USERPROFILE on Windows, so setting both is sufficient and leaves
    a test free to override HOME for its own purposes.
    """
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows equivalent
    # Check membership in ``os.environ`` before calling ``monkeypatch.delenv``:
    # ``_AMBIENT_VARS`` lists ~161 keys, nearly all absent in a clean test
    # worker, and ``MonkeyPatch.delenv(..., raising=False)`` is itself a no-op
    # for absent keys. Filtering on ``name in environ`` keeps 100% identical
    # isolation and teardown restore semantics while skipping ~160 redundant
    # ``monkeypatch`` method dispatches per test.
    environ = os.environ
    for name in _AMBIENT_VARS:
        if name in environ:
            monkeypatch.delenv(name, raising=False)
    # ...and give every test a runtime root under its OWN scratch tree. The
    # scrub above removes an inherited value; this is the positive half, and it
    # must come after the loop. See the entry's comment in ``_AMBIENT_VARS``
    # for what went wrong without it.
    runtime = tmp_path_factory.mktemp("runtime")
    monkeypatch.setenv("LOCAL_OPERATOR_RUNTIME_ROOT", str(runtime))
    # ...and prove the code HONOURS it before any test body runs: the variable
    # being set is not the guarantee, ``runtime_root()`` reading it is.
    assert_runtime_root_isolated(runtime)
    # The suite must never reach the operator's DESKTOP either. A runtime with
    # no attached client announces a parked gate through `detached_notify`,
    # which on darwin spawns a real `osascript display notification` — so six
    # tests driving real gates put 100 genuine toasts in Notification Centre,
    # titled "lop needs you" with fixture strings as bodies. Nothing in a
    # green suite reveals that: the spawn is fire-and-forget and its failure
    # is swallowed by design.
    #
    # This is the same defect class as the launchd escapes (a test reaching
    # the real machine through a side effect the assertions never look at),
    # and it gets the same answer: gate it centrally, once, for every test.
    # A test that specifically exercises the notification path unsets or
    # monkeypatches around this, which is the visible, deliberate opt-in.
    #
    # BOTH lines are also set at module import (`arm_process_desktop_gates`),
    # because a child spawned with a hand-built environment never sees a
    # fixture's value; what the fixture adds is the RESTORE — monkeypatch puts
    # these back after each test, so a test that cleared one cannot leave the
    # rest of the worker un-gated.
    monkeypatch.setenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", "1")
    # ...and the same gate for the OTHER way a test can reach the real desktop:
    # `lop resume-click` launches the desktop app when one is installed, and
    # `local-operator-ui` IS installed on the maintainer's machine. A test that
    # specifically exercises the launch ladder clears this (the visible,
    # deliberate opt-in, as with the line above).
    monkeypatch.setenv("LOCAL_OPERATOR_NO_DESKTOP_LAUNCH", "1")
    # ...AND RE-ASSERT EVERY PROCESS-WIDE GATE, because the scrub above UNSETS the
    # ones that are also in ``_AMBIENT_VARS``. A name can legitimately be in both
    # lists and two of them now are (``LOCAL_OPERATOR_NO_DESKTOP_LAUNCH`` and
    # ``LOP_RUNTIME_STANDBY_DISABLED``): the ambient list scrubs an inherited value
    # so the suite cannot be steered by the developer's shell, and this loop then
    # puts the SUITE's value back for the test, which is the state every cell is
    # written against. Doing it through ``monkeypatch`` is what makes it a
    # restore: a test that deliberately clears a gate cannot leave the rest of the
    # worker un-gated.
    for name, value in _PROCESS_DESKTOP_GATES:
        monkeypatch.setenv(name, value)
    escapes_before = len(_RUNTIME_ROOT_ESCAPES)
    yield home
    # LOUD, not silent: a production caller swallowed the guard's raise, so the
    # record is the only trace. Fail THIS test rather than let it pass.
    escaped = _RUNTIME_ROOT_ESCAPES[escapes_before:]
    if escaped:
        del _RUNTIME_ROOT_ESCAPES[escapes_before:]
        pytest.fail("test reached the operator's real runtime root:\n" + "\n".join(escaped))


@pytest.fixture(autouse=True)
def neutralise_runtime_path_prime(monkeypatch):
    """Keep ``launch._runtime_env`` from priming PATH through a real login shell.

    ``_runtime_env`` primes the operator's login PATH (``launch._prime_login_path``)
    because launchd/systemd daemons engage runtimes with a bare PATH. The suite
    scrubs ``LOCAL_OPERATOR_PATH_PRIMED`` (see ``isolate_environment``), so
    every cell that builds a runtime env would otherwise run a login shell AND
    have ``os.environ["PATH"]`` rewritten under it, unrestored at teardown:
    a cell that set a fake bin dir on PATH would silently lose it. Cells that
    assert the prime itself put the real function back (the module attribute
    captured at import time; ``test_runtime_env_login_path.py``).

    Importing ``launch`` here costs about half a second ONCE per worker process
    (measured with ``-X importtime``), not per test.
    """
    from local_operator.session.runtime import launch

    monkeypatch.setattr(launch, "_prime_login_path", lambda: None)


#: Set to ``True`` by :class:`_GuardedPopen` and the non-Popen child-spawn
#: wrappers whenever the current test spawns any real child process (via
#: ``subprocess.Popen``, ``os.fork``, ``os.forkpty`` / ``pty.fork``,
#: ``os.posix_spawn`` / ``os.posix_spawnp``, ``os.spawnv*``, ``os.system``, or
#: ``_posixsubprocess.fork_exec`` / ``multiprocessing``). Read by
#: :func:`_test_may_have_broker` to avoid walking ``tmp_path`` twice on every
#: pure-Python unit test that neither opts into ``allow_secret_broker`` nor
#: spawns a child process that could start ``brokerd`` out of process.
_SUBPROCESS_SPAWNED_IN_TEST = False

#: Baseline snapshot of ``local_operator.macos_disclaim._SPAWN_COUNT`` taken at
#: test start so disclaimed ``ctypes`` ``posix_spawn`` calls (which bypass
#: ``subprocess.Popen`` once the spawn-chain probe is cached) also arm the
#: per-test broker sweep without eagerly importing ``macos_disclaim``.
_MACOS_DISCLAIM_SPAWN_BASELINE = 0


def _macos_disclaim_spawn_count() -> int:
    mod = sys.modules.get("local_operator.macos_disclaim")
    if mod is None:
        return 0
    count = getattr(mod, "_SPAWN_COUNT", 0)
    return count if isinstance(count, int) else 0


def _wrap_child_spawn_hook(target: Any, attr: str) -> None:
    """Wrap one OS/stdlib child-spawning callable once to arm the broker sweep."""
    orig = getattr(target, attr, None)
    if orig is None or getattr(orig, "_lop_spawn_tracked", False):
        return

    @functools.wraps(orig)
    def _tracked_spawn(*args: Any, **kwargs: Any) -> Any:
        global _SUBPROCESS_SPAWNED_IN_TEST
        _SUBPROCESS_SPAWNED_IN_TEST = True
        return orig(*args, **kwargs)

    setattr(_tracked_spawn, "_lop_spawn_tracked", True)
    setattr(target, attr, _tracked_spawn)


def _install_non_popen_spawn_hooks() -> None:
    """Track non-``Popen`` child-spawn paths once per worker process.

    ``pty.fork`` delegates to ``os.forkpty`` / ``os.fork``; ``multiprocessing``
    ``spawn`` and ``forkserver`` contexts delegate to
    ``_posixsubprocess.fork_exec`` (and ``fork`` delegates to ``os.fork``).
    Wrapping these once at conftest load time adds zero per-test fixture
    overhead while ensuring no real child process can slip past
    :func:`_test_may_have_broker`.
    """
    for name in (
        "fork",
        "forkpty",
        "posix_spawn",
        "posix_spawnp",
        "spawnv",
        "spawnve",
        "system",
    ):
        _wrap_child_spawn_hook(os, name)
    try:
        import _posixsubprocess
    except ImportError:  # pragma: no cover - Windows
        return
    _wrap_child_spawn_hook(_posixsubprocess, "fork_exec")


_install_non_popen_spawn_hooks()


# Defined ONCE at module scope (rather than inside ``refuse_real_notifier_spawn``
# on every test — 60,000+ dynamic class + GenericAlias creations per full run).
# The base is the REAL ``subprocess.Popen`` captured at import time before any
# per-test monkeypatch runs.
class _GuardedPopen(subprocess.Popen[bytes]):
    """The notifier refusal, expressed as a Popen SUBCLASS — never a replacement.

    WHY NOT A FUNCTION (round-3 regression). Whatever occupies
    ``subprocess.Popen`` here IS Popen for every consumer in the process,
    and consumers subscript it at runtime — the ``mcp`` package evaluates
    ``subprocess.Popen[bytes]`` as its platform utility modules import,
    and the repo's own annotations name ``Popen[...]`` widely. A plain
    function answers the subscript — and ``isinstance()`` — with
    ``TypeError: 'function' object is not subscriptable``: a measured 35
    tests across the MCP auth and desktop catalog suites went red on the
    broken head. Subclassing keeps ``Popen[str]``, ``isinstance`` and
    ``issubclass`` working; the pin is
    ``test_click_durability.py::test_the_spawn_guard_keeps_the_popen_class_contract``.
    """

    def __init__(self, args, *rest, **kwargs):
        global _SUBPROCESS_SPAWNED_IN_TEST
        argv = [args] if isinstance(args, (str, bytes)) else list(args)
        name = os.path.basename(str(argv[0])) if argv else ""
        if name == "notifier" or name.startswith("notifier-"):
            child_env = kwargs.get("env")
            seam = (child_env if child_env is not None else os.environ).get(
                "LOCAL_OPERATOR_NOTIFIER_DRY_RUN"
            )
            if seam != "1":
                raise RuntimeError(
                    f"refusing to start {argv[0]!r} without "
                    "LOCAL_OPERATOR_NOTIFIER_DRY_RUN=1: the dry-run seam is the "
                    "only way a unit run reaches the notification helper (see "
                    "tests/conftest.py::refuse_real_notifier_spawn)"
                )
        if name == "osascript" and any("display notification" in str(arg) for arg in argv):
            raise RuntimeError(
                "refusing to spawn a real 'osascript display notification' from a "
                "test; stub the spawn instead (see "
                "tests/conftest.py::refuse_real_notifier_spawn)"
            )
        _SUBPROCESS_SPAWNED_IN_TEST = True
        super().__init__(args, *rest, **kwargs)


@pytest.fixture(autouse=True)
def refuse_real_notifier_spawn(monkeypatch):
    """Refuse to START a real notification helper from a unit test, except in dry-run.

    WHY A GUARD AT THE Popen BOUNDARY, ON TOP OF THE GATES ABOVE. The gates stop
    the PRODUCT from announcing — a runtime reads them before it calls
    ``detached_notify``. They mean nothing to a test that starts the
    notification HELPER itself: the macOS helper is a compiled Objective-C
    binary that talks to Notification Centre and reads none of them, and this
    suite compiles and runs that real binary. Its one safety story is the
    dry-run seam, ``LOCAL_OPERATOR_NOTIFIER_DRY_RUN=1``, which makes the helper
    report what it would do and exit before touching Notification Centre; the
    F7 pin in ``test_click_durability.py`` holds the seam to exactly ``"1"``.
    What this guard adds is the case a caller FORGETS: a spawn of a
    ``notifier``/``notifier-*`` child that does not declare the seam is refused
    here, for every test — instead of posting a banner to the developer's
    screen that no assertion ever notices. That failure mode is real and was
    seen on this feature: 2026-10-09 20:44:18, a compiled helper built from a
    source that had no seam reached Notification Centre and presented a banner.

    The ``osascript`` arm is the same rule for the fallback route: a test must
    stub ``notify._spawn_detached_ok`` (or ``subprocess`` itself) rather than
    spawn a real ``osascript -e 'display notification ...'``.

    A test that deliberately runs the real helper opts in the visible way the
    gates above document: pass ``LOCAL_OPERATOR_NOTIFIER_DRY_RUN=1`` in the
    child's environment. The pins are ``test_click_durability.py::
    test_a_unit_run_cannot_start_a_real_notifier_without_the_seam`` and, for
    the class contract, ``::test_the_spawn_guard_keeps_the_popen_class_contract``.
    """
    monkeypatch.setattr(subprocess, "Popen", _GuardedPopen)


@pytest.fixture(autouse=True)
def refuse_real_secret_broker_spawn(request, monkeypatch):
    """Refuse to START the secret broker from a unit test, unless the cell says so.

    WHY A GUARD AT THE SEAM, ON TOP OF THE PER-TEST CONFIG DIR. A store READ calls
    ``secrets.access.master_key_for`` -> ``secrets.client.ensure_broker``; on Linux
    and macOS that SPAWNS a detached ``python -m local_operator.secrets.brokerd``
    rooted at the config dir. In a unit test the config dir is ``tmp_path``, so the
    daemon outlives the test and keeps creating ``secrets/broker.sock`` and
    ``secrets/broker.lock`` while pytest's ``TemporaryDirectory`` is walking that
    directory. Measured 2026-10-20: ``OSError: [Errno 39] Directory not empty:
    '/tmp/tmp…/secrets'`` in the teardown of
    ``test_key_prompt.py::test_prompt_reads_from_piped_stdin_without_getpass`` (run
    39383034418, job 118496365150), and reproduced here as a live
    ``Local Operator [secret broker]`` pid (50373) after the cell had passed. The
    daemon also leaked for the rest of the worker's life, holding a store that no
    longer existed.

    THE FALLBACK IS THE DOCUMENTED ONE: ``ensure_broker`` returning False sends the
    caller to the key file in keyfile mode, which is exactly what a test with a
    fresh config root wants. Broker behaviour itself is still covered by the cells
    that opt in with ``@pytest.mark.allow_secret_broker``; those own their daemon's
    teardown. Same shape as ``refuse_real_notifier_spawn`` above: the production
    path stays intact, and a test must say when it means to exercise it.
    """
    if request.node.get_closest_marker("allow_secret_broker"):
        return
    from local_operator.secrets import client as secrets_client

    # Match the explicit broker budget keywords: secret access forwards its
    # shared deadline even when this guard selects the keyfile fallback. Accepting
    # that budget must never start a daemon or change the fallback result; avoid
    # **kwargs so future API drift still fails rather than silently going untested.
    monkeypatch.setattr(
        secrets_client,
        "ensure_broker",
        lambda base=None, *, timeout=None, deadline=None: False,
    )


@pytest.fixture(autouse=True)
def isolate_implicit_local_discovery(monkeypatch):
    """Keyless discovery must not read a developer's default-port runtimes.

    Activation now refreshes live capacity, unlike a hosted catalogue cache.
    Explicit test clients and configured random-port HTTP fixtures remain real;
    an implicit preset lookup gets the ordinary unavailable-server fallback.
    """
    from local_operator.model import discovery
    from local_operator.providers.local import LOCAL_PRESETS, resolve_base_url

    fetch = discovery.fetch_models

    def isolated(provider_id, **kwargs):
        if provider_id in LOCAL_PRESETS and kwargs.get("client") is None:
            endpoint = resolve_base_url(provider_id, override=kwargs.get("base_url"))
            if endpoint == LOCAL_PRESETS[provider_id][1]:
                return None
        return fetch(provider_id, **kwargs)

    monkeypatch.setattr(discovery, "fetch_models", isolated)


@pytest.fixture(autouse=True)
def reset_store_maintenance() -> Iterator[None]:
    """Give every test a process that has not yet swept the session store.

    ``session_factory`` runs its four whole-store maintenance passes ONCE per
    process (see ``_start_store_maintenance``): a store does not become dirty
    again because the user pressed ``/resume``, and re-sweeping cost every
    resume the full walk. That guard is module-global, so without this fixture
    the FIRST test to call ``_prepare`` in an interpreter is the only one whose
    sweeps run, and every later test silently gets a no-op — which is how
    ``test_prepare_store_scans_do_not_stall_the_loop`` fails only when it runs
    after ``test_prepare_claims_before_a_concurrent_sweep_can_reap_the_dir``
    and passes alone. Same class of leaked global state as the root logger
    below, answered the same way rather than per-test.

    Checks ``sys.modules`` rather than importing eagerly: if
    ``session_factory`` has not been imported yet, its maintenance latch is in
    its clean initial state, and ``finally`` still resets it if the test
    imports it mid-run.
    """
    mod: Any = sys.modules.get("local_operator.session_factory")
    if mod is not None:
        with _suspend_test_cache_recording("local_operator.session_factory"):
            mod.reset_store_maintenance_for_tests()
    try:
        yield
    finally:
        mod = sys.modules.get("local_operator.session_factory")
        if mod is not None:
            with _suspend_test_cache_recording("local_operator.session_factory"):
                mod.reset_store_maintenance_for_tests()


@pytest.fixture(autouse=True)
def reset_desktop_launch_capture() -> Iterator[None]:
    """Give every test a process whose desktop bearer has not been adopted.

    ``desktop.adopt_spawn_bearer`` latches the spawner's bearer in
    ``_SPAWN_BEARER`` once per process, and ``tests/unit/test_cli_serve.py`` and
    friends reach it in-process through ``cli.main()``, so without this reset a
    later test's ``monkeypatch.setenv`` of the token would be answered from an
    earlier test's latched value (or its absence).

    Checks ``sys.modules`` rather than importing eagerly: an unimported module
    cannot hold a latched bearer, and ``finally`` resets it if imported during
    the test.
    """
    desktop: Any = sys.modules.get("local_operator.server.desktop")
    if desktop is not None:
        desktop._SPAWN_BEARER = None
    try:
        yield
    finally:
        desktop = sys.modules.get("local_operator.server.desktop")
        if desktop is not None:
            desktop._SPAWN_BEARER = None


@pytest.fixture(autouse=True)
def reset_page_cache_between_tests() -> Iterator[None]:
    """Give every test a worker that has served no transcript page yet.

    ``local_operator.session.page_cache`` keys decoded pages on the journal's
    file identity, ``(directory, st_ino, st_size)``, in one process-wide cache
    (its module docstring argues why identity, not a generation counter, is the
    invalidation). That identity is right for the product and cross-test state
    for the suite: any later test that reads a journal can be answered from an
    earlier one's page.

    The collision is not hypothetical. CI run 38037554993 shard 3 (job
    114171921826) failed
    ``tests/unit/tui/test_subagent_view.py::test_the_no_fact_fallback_labels_an``
    ``envelope_by_its_own_kind``, parameter ``[False-False-Parent]``, serving
    an EARLIER parameter's page (``Parent · redirected`` where ``Parent`` was
    expected). This repo deletes a PASSING test's ``tmp_path``
    (``tmp_path_retention_policy = "failed"``) and ``_pytest.tmpdir`` numbers
    the next directory from the suffixes that still EXIST, so a later parameter
    gets the earlier one's path back; the kernel recycles the freed inode; and
    the two journals are byte-length twins. Same ``(directory, st_ino,
    st_size)``, different bytes, and the cached page answers — a hit the cache
    cannot tell from a hit on the current file. The in-place rewrite at an
    unchanged size, the other shape its docstring names, is the same defect one
    test drives deterministically; see
    ``tests/unit/session/test_page_cache_isolation.py``.

    Reset BEFORE and AFTER each test, like ``reset_store_maintenance``: before,
    so no test can be answered from another's cache; after, so nothing this
    test left can be served inside a teardown that follows. This replaces the
    file-local fixture ``tests/unit/session/test_page_cache.py`` carried — it
    was right, it was just scoped to the one file that already knew. It does
    not touch the product-side residual (a production fix changes the key and
    its cache semantics), which stays the page-cache owners' call.
    """
    mod: Any = sys.modules.get("local_operator.session.page_cache")
    if mod is not None:
        with _suspend_test_cache_recording("local_operator.session.page_cache"):
            mod.reset_page_cache()
    try:
        yield
    finally:
        mod = sys.modules.get("local_operator.session.page_cache")
        if mod is not None:
            with _suspend_test_cache_recording("local_operator.session.page_cache"):
                mod.reset_page_cache()


def _redaction_filter() -> logging.Filter | None:
    """``local_operator.mcp.redaction``'s filter, iff that module is imported.

    Read out of ``sys.modules`` rather than imported: this runs at the end of
    every test in the suite, and importing the MCP package for a test that never
    touches it would change what a run loads. Absent means there is no filter of
    that kind to drop.
    """
    module = sys.modules.get("local_operator.mcp.redaction")
    found = getattr(module, "_FILTER", None) if module is not None else None
    return found if isinstance(found, logging.Filter) else None


@contextmanager
def _root_logger_guard() -> Iterator[None]:
    """Snapshot the process-global logging state and put it back on exit.

    The body of :func:`restore_root_logger`, factored out so that a single test
    can cross a test boundary — see :func:`root_logger_guard` for why that
    matters.

    What is restored, and why each piece:

    * the root handler LIST and level, plus ``lastResort``, ``raiseExceptions``
      and ``Logger.addHandler``, which :mod:`local_operator.logger`'s silencing
      patches in place;
    * per handler, its FILTER LIST — because the handler list alone does not
      undo a filter. ``_pytest.logging``'s capture handlers are built ONCE for
      the session (``LoggingPlugin.caplog_handler`` / ``report_handler``) and
      the next test reuses the same object, so a filter added to one outlives
      the test that added it. That is reachable from ordinary code:
      ``local_operator.mcp.redaction.attach()`` — called whenever an MCP
      credential is resolved — puts its ``_FILTER`` on **every** root handler,
      and that filter rewrites the record in place, clearing ``exc_info`` (it
      renders the traceback into ``exc_text`` so a secret cannot be
      re-interpolated downstream by another formatter). Every later test in the
      worker that inspects ``caplog.records`` then sees ``exc_info=None`` where
      the record did carry one — the order-dependent failure of
      ``tests/unit/tui/test_projects_send.py::test_an_internal_fault_reaches_the_reader_as_a_sentence``
      in CI shard 2, which passes when it runs alone;
    * and, below that snapshot, the one filter that rewrite is known to come
      from — because a snapshot only undoes what happened *after* it was taken.
      A credential resolved by a module- or session-scoped fixture (or by any
      earlier hook in the same test's setup) attaches ``_FILTER`` *before* the
      snapshot, which then records it as "as I found it" and re-restores it in
      every later test of that worker: the leak would be sticky rather than
      cleared. No fixture in the tree does that today, so the strip is closing
      the class, not an instance. It is safe to strip because the filter is
      defence in depth, not the control: the source-side scrubs do the real
      work, every ``register()`` re-attaches through ``attach()``, and nothing
      downstream of a test may rely on a filter that outlived it.
    """
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    # Keyed by the handler OBJECT, and holding it alive for the guard's duration:
    # the session-lived capture handlers are the same objects the next test
    # uses, so an id-keyed (or reference-free) snapshot could miss them.
    saved_filters = {handler: list(handler.filters) for handler in saved_handlers}
    saved_level = root.level
    saved_last_resort = logging.lastResort
    saved_raise = logging.raiseExceptions
    saved_add_handler = logging.Logger.addHandler
    try:
        yield
    finally:
        logging.Logger.addHandler = saved_add_handler  # type: ignore[method-assign]
        logging.lastResort = saved_last_resort
        logging.raiseExceptions = saved_raise
        for handler, filters in saved_filters.items():
            handler.filters[:] = filters
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        # AFTER the list assign, so this runs over the restored set. The filter
        # is identified by identity, not by type: an unrelated filter of the
        # same class is somebody else's to keep.
        leak = _redaction_filter()
        if leak is not None:
            for handler in root.handlers:
                if any(f is leak for f in handler.filters):
                    handler.filters[:] = [f for f in handler.filters if f is not leak]


@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    """Give every test the process-global logging state back as it found it.

    Logging is the one piece of global state a Python test suite cannot avoid
    sharing, and this suite had no isolation for it at all. The failure that
    forced this fixture: importing ``local_operator.server.app`` — which
    collection does for the whole session the moment one server test module is
    selected — left a stderr ``StreamHandler`` on the root logger, so
    ``tests/unit/mcp/test_auth.py``'s "the browser's chatter goes to the LOG,
    not the terminal" assertion saw the log ON the terminal and failed. Alone
    it passed. That is the signature of leaked global state, and answering it
    per-test is a fix that has to be remembered every time.

    This replaces the identical fixtures that ``tests/unit/test_logger.py`` and
    ``tests/unit/tui/test_logger_silence.py`` each kept locally: they were
    right, they were just scoped to the two files that already knew. The work
    itself lives in :func:`_root_logger_guard`, which also documents what is
    restored and why each piece is there.
    """
    with _root_logger_guard():
        yield


@pytest.fixture
def root_logger_guard() -> Iterator[Callable[[], AbstractContextManager[None]]]:
    """Hand a test the autouse guard's own enter/exit, as a context manager.

    ``restore_root_logger`` only ever wraps ONE test, so a regression test for
    "what a test attaches must not reach the next one" could otherwise only be
    written as two tests — and pytest-xdist dispatches tests to workers
    individually (``-n auto --dist worksteal`` is this repo's own addopts), so
    the pair splits across workers and passes on the *unfixed* tree. The pin in
    ``tests/unit/test_root_logger_filter_isolation.py`` therefore crosses the
    boundary it asserts on inside a single test, using this.
    """
    yield _root_logger_guard


@pytest.fixture
def terminal_output(tmp_path) -> Iterator[Path]:
    """Everything written to file descriptor 2 during the test, as a file.

    For asserting that nothing reached the TERMINAL. Monkeypatching
    ``sys.stderr`` to a ``StringIO`` — the usual move, and the right one for an
    in-process ``StreamHandler`` — cannot see this: a spawned child inherits the
    DESCRIPTOR, not the Python object, so it paints the real screen while the
    buffer stays empty. A test built on the buffer passes with the defect fully
    present; that is how an MCP server's startup banner reached a user's boot
    splash with a green suite behind it.

    ``os.dup2`` and not ``contextlib.redirect_stderr`` for the same reason.
    Yields the sink path; read it back at the end of the test. Restored on the
    way out, including on failure, or pytest loses its own error stream.
    """
    path = tmp_path / "terminal-fd2.bin"
    sink = open(path, "wb")
    saved = os.dup(2)
    try:
        os.dup2(sink.fileno(), 2)
        yield path
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        sink.close()


@pytest.fixture(autouse=True)
def fresh_served_selectors(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start every test with no model selector recorded as served.

    ``failover._SERVED_SELECTORS`` is process-wide by design — a served id is
    proof the id exists for every session in the process — which makes it
    cross-test state: any test that streams a success on ``openai/gpt-4o``
    would turn a later test's flat unknown-model 400 on that id into a
    catalogue flap and re-ask it three times instead of aborting at once.
    Several suites drive ``stream_with_failover``, so the reset lives here
    rather than in one test module. Tests that need served evidence set it
    explicitly, which is also the honest way to state that precondition.

    Checks ``sys.modules`` rather than importing eagerly: an unimported
    ``failover`` module starts with an empty ``_SERVED_SELECTORS`` set, and
    ``finally`` clears it if the test imported and populated it.
    """
    failover: Any = sys.modules.get("local_operator.providers.failover")
    if failover is not None:
        monkeypatch.setattr(failover, "_SERVED_SELECTORS", set())
    try:
        yield
    finally:
        failover = sys.modules.get("local_operator.providers.failover")
        if failover is not None:
            failover._SERVED_SELECTORS = set()


#: Where `pytest_runtest_call` leaves the temp roots it saw while they existed.
#: Read back by `_secret_config_dirs` in the sweep's teardown; see that function
#: and the hook for why a path that can still be NAMED after its directory is
#: gone is the whole trick.
_SWEEP_ROOT_KEY: pytest.StashKey[tuple[Path, ...]] = pytest.StashKey()


def _test_may_have_broker(item: pytest.Item) -> bool:
    """True when ``item`` could plausibly have started a secret broker daemon.

    Why gate the per-test sweep instead of walking ``tmp_path`` twice on every
    single unit test:
    ``refuse_real_secret_broker_spawn`` already stubs ``ensure_broker`` in
    process on every test lacking ``@pytest.mark.allow_secret_broker``, so a
    test can only start a real ``brokerd`` daemon if (a) it opted in via
    ``@pytest.mark.allow_secret_broker``, or (b) it spawned a child process via
    ``subprocess.Popen``, ``macos_disclaim.spawn_disclaimed``, ``pty.fork`` /
    ``os.fork`` / ``os.forkpty``, ``os.posix_spawn*``, ``os.spawnv*``,
    ``os.system``, or ``multiprocessing`` / ``_posixsubprocess.fork_exec``, or
    (c) call-phase hooks already stashed ``_SWEEP_ROOT_KEY``. Skipping the
    recursive ``tmp_path.rglob("*")`` + socket probes when none of those
    occurred avoids ~120k redundant directory walks per full CI run while
    preserving 100% reaping for every broker-capable test (plus the session-end
    net in :func:`pytest_sessionfinish` remains as belt and braces).
    """
    if _SUBPROCESS_SPAWNED_IN_TEST:
        return True
    if _macos_disclaim_spawn_count() != _MACOS_DISCLAIM_SPAWN_BASELINE:
        return True
    get_marker = getattr(item, "get_closest_marker", None)
    if callable(get_marker) and get_marker("allow_secret_broker") is not None:
        return True
    stash = getattr(item, "stash", None)
    if stash is not None and stash.get(_SWEEP_ROOT_KEY, None) is not None:
        return True
    return False


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Reap this test's brokers, and record its temp roots, while both still exist.

    Two jobs, and the sweep's own teardown can do neither of them:

    * **Reap.** A config dir shallow enough that its socket lives INSIDE it —
      ``sun_path`` is 104 bytes, and Linux CI runs with ``TMPDIR=/tmp``, where a
      pytest basetemp is short enough to qualify — loses that socket file when
      pytest's ``tmp_path`` fixture removes the directory at ITS teardown. From
      then on nothing path-derived can reach the daemon, so a sweep running only
      at teardown cannot stop it: measured with ``--basetemp=/tmp/...``, one run
      of ``tests/unit/secrets/test_cli.py`` left 31 live key-holding brokers on
      exactly that layout. This is the last moment the socket exists in EVERY
      layout, so the reap for that case has to be here.

    * **Record.** `tmp_path` removes its own directory at ITS teardown whenever
      the retention policy is ``failed`` and the test passed — unconditionally,
      in pytest's own fixture generator (`_pytest/tmpdir.py`) — and it always
      tears down BEFORE an autouse fixture declared here: those are finalised
      last, because they are set up first. So by the time the sweep looked for
      its candidates, the directories a DEEP config dir's socket is derivable
      from were gone and ``rglob`` found nothing; measured on this machine, one
      run of ``tests/unit/secrets/test_cli.py`` left 28 live brokers that way.
      ``socket_path()`` is a pure function of the directory NAME, so recording
      the paths here lets the teardown sweep still reach a fallback-layout
      socket — and catch a broker a fixture finaliser restarts after this point.

    The teardown sweep stays: it is idempotent, and it is what covers that
    restart. The two together cover both layouts.
    """
    try:
        yield
    finally:
        if _BROKER_FREE is not None:
            roots = tuple(
                value for value in getattr(item, "funcargs", {}).values() if isinstance(value, Path)
            )
            _BROKER_FREE.discover(roots)
            _BROKER_FREE.audit()
        elif _test_may_have_broker(item):
            roots = _temp_roots(item)
            item.stash[_SWEEP_ROOT_KEY] = roots
            _record_for_session_sweep(roots)
            _reap_brokers_of_this_test(item)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[object]):
    report = yield
    if _BROKER_FREE is not None and _BROKER_FREE.violations:
        report.sections.append(("broker-free violations", "\n".join(_BROKER_FREE.violations)))
        if report.when == "teardown":
            report.outcome = "failed"
    return report


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef: pytest.FixtureDef[object], request: pytest.FixtureRequest):
    result = yield
    if _BROKER_FREE is not None and isinstance(result, Path):
        _BROKER_FREE.discover((result,))
    return result


#: Config dirs this worker's tests could have started a broker under, kept for
#: the session-end net below. A module-level set rather than a stash entry
#: because the net runs after every item's stash is out of reach, and a plain
#: set of paths is ~100 bytes per entry for a suite that creates a few thousand.
_SESSION_SWEEP_ROOTS: set[Path] = set()

#: This session's ``basetemp``, captured by the fixture below.
#:
#: Captured through the PUBLIC ``tmp_path_factory`` fixture rather than read off
#: ``config._tmp_path_factory`` at session end: that attribute is private (and
#: pyright rejects it), and building a second ``TempPathFactory`` from the config
#: would allocate a DIFFERENT basetemp than the one the tests actually used,
#: which would make the net walk an empty directory and silently reclaim nothing.
_SESSION_BASETEMP: Path | None = None


@pytest.fixture(scope="session", autouse=True)
def _capture_session_basetemp(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Record this session's basetemp for the session-end broker net.

    Session-scoped and autouse so it is resolved once per worker, at the first
    test, and costs nothing thereafter; ``getbasetemp()`` is what the factory has
    already computed for ``tmp_path``, so this creates no directory of its own.
    """
    global _SESSION_BASETEMP
    if _BROKER_FREE is not None:
        # This session-scoped dependency initializes before function-scoped
        # isolate_environment calls mktemp. Never call pytest's destructive
        # uninitialized getbasetemp path, even for a root we intended to own.
        parent = getattr(tmp_path_factory, "_basetemp", None)
        if parent is None:
            intended = getattr(tmp_path_factory, "_given_basetemp", None)
            if (
                not isinstance(intended, Path)
                or intended.absolute() != _BROKER_FREE.anchors[0]
                or not _BROKER_FREE.owned(intended)
            ):
                _BROKER_FREE.fail("broker-free unsupported initial pytest temporary root")
                raise RuntimeError("broker-free unsupported initial pytest temporary root")
            try:
                # exist_ok=False: refuse a stale/preexisting root rather than
                # letting getbasetemp remove it. No cleanup/restore is attempted.
                intended.mkdir(mode=0o700)
            except Exception as exc:  # noqa: BLE001 — initialization must fail visibly
                _BROKER_FREE.fail(f"broker-free initial root creation failed: {type(exc).__name__}")
                raise RuntimeError("broker-free initial root creation failed") from exc
            tmp_path_factory._basetemp = intended
            parent = intended
        if (
            not isinstance(parent, Path)
            or parent.absolute() != _BROKER_FREE.anchors[0]
            or not _BROKER_FREE.owned(parent)
        ):
            _BROKER_FREE.fail("broker-free invalid initialized session temporary root")
            raise RuntimeError("broker-free invalid initialized session temporary root")
        try:
            if not stat.S_ISDIR(parent.lstat().st_mode):
                raise RuntimeError("temporary root is not a directory")
        except Exception as exc:  # noqa: BLE001 — do not adopt missing/stale metadata
            _BROKER_FREE.fail(f"broker-free stale session temporary root: {type(exc).__name__}")
            raise RuntimeError("broker-free stale session temporary root") from exc
        _SESSION_BASETEMP = parent
        return
    with suppress(Exception):
        _SESSION_BASETEMP = tmp_path_factory.getbasetemp().resolve()


def _record_for_session_sweep(roots: tuple[Path, ...]) -> None:
    """Remember this test's temp roots for the session-end net, scoped to basetemp.

    THE BASETEMP FILTER IS THE SAFETY PROPERTY, and it is the same one the
    per-test sweep relies on: a path is recorded only when it lies under this
    run's own ``basetemp``, so the net can never reach the operator's real
    ``~/.local-operator`` or another agent's worktree — exactly the processes
    `stop_secret_brokers_started_by_this_test` documents it must not touch. The
    isolated HOME is deliberately NOT recorded: `isolate_environment` may point
    it outside basetemp, and the per-test reap already covers it while it exists.
    """
    base = _SESSION_BASETEMP
    if base is None:
        return
    for root in roots:
        with suppress(ValueError, OSError):
            if root.resolve().is_relative_to(base):
                _SESSION_SWEEP_ROOTS.add(root)


def _session_sweep_candidates(basetemp: Path | None) -> list[Path]:
    """Config dirs under ``basetemp`` that a session-end sweep should ask about.

    Two sources, because neither alone is complete:

    * the roots recorded per test, which is the only way to name a directory
      pytest has since RECLAIMED — a fallback-layout socket outlives its config
      dir, so the name is still enough to reach the daemon (see `_temp_roots`);
    * a walk of ``basetemp`` for ``secrets/`` directories, which is the only way
      to see a config dir that never belonged to any test's ``tmp_path`` at all.
      A module- or session-scoped fixture takes its directory from
      ``tmp_path_factory.mktemp``, so it appears in NO test's ``tmp_path`` and no
      per-test record can contain it. Measured: a broker started in a
      module-scoped fixture's teardown survived a full inner run.

    ``secrets/`` is the marker because it is what the store actually creates
    (`keys.secrets_dir`), so the walk names config dirs rather than guessing at
    directory shapes — the same argument `_secret_config_dirs` records for not
    hardcoding a list of known layouts. The walk runs ONCE per session, not per
    test, which is what keeps it affordable.
    """
    candidates = set(_SESSION_SWEEP_ROOTS)
    _SESSION_SWEEP_ROOTS.clear()
    if basetemp is not None:
        with suppress(Exception):
            from local_operator.secrets.keys import SECRETS_DIRNAME

            for marker in basetemp.rglob(SECRETS_DIRNAME):
                with suppress(OSError):
                    if marker.is_dir():
                        candidates.add(marker.parent)
    return sorted(candidates)


def _sweep_session_leftovers(basetemp: Path | None) -> int:
    """Stop every leftover broker under ``basetemp``; return how many it stopped.

    **Belt and braces, not the primary mechanism.** The call-phase reap is what
    stops brokers in practice, and the per-test teardown sweep covers a
    function-scoped finaliser that restarts one. This exists for what neither can
    structurally see: a broker whose config dir was never a test's ``tmp_path``
    (see `_session_sweep_candidates`). Issue #958 asked for a net that also
    *reports what it reclaimed*, so a non-zero count here is a signal that some
    path leaks past the per-test reap and should be traced, rather than a number
    quietly absorbed.

    THE BASETEMP SCOPE IS THE SAFETY PROPERTY, and it is the same one the
    per-test sweep rests on: every candidate lies under this run's own basetemp,
    so this can never reach the operator's real ``~/.local-operator`` or another
    agent's worktree. Without a basetemp there is nothing safe to scope to and
    the net does nothing at all.

    Returns the number of candidates this net actually STOPPED, which is the
    count worth reporting: candidates that were already clean are the expected
    case and say nothing, and a candidate the sweep declined to stop was never
    reclaimed.
    """
    if _BROKER_FREE is not None:
        if basetemp is not None:
            _BROKER_FREE.discover((basetemp,))
        _BROKER_FREE.audit()
        return 0
    if not _broker_daemon_is_available():
        return 0
    candidates = _session_sweep_candidates(basetemp)
    if not candidates:
        return 0
    try:
        from local_operator.secrets import client
        from local_operator.secrets.protocol import socket_path
    except Exception:  # noqa: BLE001 — a net that cannot load is simply absent
        return 0

    # The `socket_path(...).exists()` guard first, exactly as `_stop_brokers_in`
    # writes it twelve lines of code below: this candidate list is almost
    # entirely socket-less — measured at `pytest_sessionfinish` for
    # `tests/unit/secrets` alone, 784 recorded roots from 261 tests — and the
    # guard costs 7.4us against 199.4us for the protocol round trip (27x). Same
    # question, so the same cheap route to answering it.
    live: list[Path] = []
    for candidate in candidates:
        try:
            if not socket_path(candidate).exists():
                continue
            if client.is_running(candidate):
                live.append(candidate)
        except client.BrokerIncompatible:
            # A version-skewed daemon is LIVE and refusing, which `is_running`
            # re-raises rather than laundering into "unreachable". Swallowing it
            # here would hide exactly the leak this net exists to report AND skip
            # the one stop route that works on a skewed broker: `_stop_brokers_in`
            # asks `broker_status`, which synthesises a pid from the version
            # refusal precisely so a daemon that answers nothing else can still be
            # stopped. So it is a candidate like any other.
            live.append(candidate)
        except Exception:  # noqa: BLE001 — cleanup never fails a test
            continue
    if not live:
        return 0
    # Count what the stop path CONFIRMED gone, never what was merely considered.
    # The confirmation has to come from inside `_stop_brokers_in`: it is the only
    # place that knows which candidates it signalled and whether the daemon stopped
    # answering inside the bound, and by the time it returns it has removed every
    # candidate's fallback runtime dir. On the layout a real candidate takes that
    # directory IS the socket's parent — a pytest ``tmp_path``'s in-directory socket
    # path is ~145 bytes against the 103-byte ``sun_path`` limit, so the fallback is
    # the common case — and a re-probe here would then answer "not running" for the
    # "no socket file" reason and report a broker that is still alive, including one
    # the sweep DECLINED to signal (`pid <= 0`, `pid == os.getpid()`). Neither shape
    # is in the returned set.
    return len(_stop_brokers_in(live))


def _broker_is_still_up(candidate: Path) -> bool:
    """Is ``candidate``'s broker still answering, after a stop was attempted?

    This is the post-SIGTERM probe inside `_stop_brokers_in`'s wait loop, which
    is its only caller: a False answer here is what puts the candidate into the
    set `_stop_brokers_in` returns. The session-end net does not call
    this helper — it counts the set that function returns, and reports that.

    Conservative in the only direction that is honest: any failure to get an
    answer counts as STILL UP, so a broker enters the returned set only when a
    probe actually observed it gone. The net, which reports that set, therefore
    never claims a reclaim it could not observe, and the wait loop never lets a
    refusal escape cleanup. `is_running` deliberately re-raises
    `BrokerIncompatible`, and a skewed daemon that survived the stop is not a
    reclaim either.
    """
    from local_operator.secrets import client

    try:
        return client.is_running(candidate)
    except Exception:  # noqa: BLE001 — an unanswerable question is not a reclaim
        return True


#: Escapes the CONTROLLER learned of from xdist workers (see
#: :func:`pytest_testnodedown`), reported and failed in its own session finish.
_WORKER_RUNTIME_ROOT_ESCAPES: list[str] = []
#: The ``workeroutput`` key a worker ships its escape records under.
_RUNTIME_ROOT_ESCAPES_KEY = "lop_runtime_root_escapes"


def _fail_session_on_runtime_root_escapes(session: pytest.Session) -> None:
    """Fail the run for escapes recorded OUTSIDE any test body.

    Collection-time imports and wider-scoped teardowns have no test to fail, so
    the session fails instead. Under xdist this runs in each WORKER, and xdist
    reads a worker's exit status only to detect an interrupt, so a worker that
    sets it changes nothing (agent review round 5, MAJOR). A worker therefore
    ships its records to the controller in ``workeroutput``, and the controller
    — which also runs this hook — fails the run on them.
    """
    workeroutput = getattr(session.config, "workeroutput", None)
    if workeroutput is not None:
        workeroutput[_RUNTIME_ROOT_ESCAPES_KEY] = list(_RUNTIME_ROOT_ESCAPES)
        return
    escapes = _RUNTIME_ROOT_ESCAPES + _WORKER_RUNTIME_ROOT_ESCAPES
    if escapes:
        print(
            "[runtime-root] the suite reached the operator's real runtime root "
            "outside a test body:\n" + "\n".join(escapes),
            file=sys.stderr,
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object | None) -> None:
    """Collect a finished worker's escape records on the controller.

    ``optionalhook`` because xdist defines this hook, not pytest. A worker that
    died before its session finished sends no ``workeroutput``; the root
    conftest's own ``pytest_testnodedown`` already fails that run.
    """
    del error
    output = getattr(node, "workeroutput", None) or {}
    _WORKER_RUNTIME_ROOT_ESCAPES.extend(output.get(_RUNTIME_ROOT_ESCAPES_KEY, ()))


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Run the session-end broker net and say what it reclaimed.

    Written to ``sys.stderr`` rather than through the terminal reporter: under
    ``-n auto`` this hook runs in each xdist WORKER, which has no reporter
    plugin, and the worker's stderr is what ends up in the CI log where an
    orphaned-process report is actually read. Silent at zero — the expected
    outcome must not add a line to every run.
    """
    _fail_session_on_runtime_root_escapes(session)
    if _BROKER_FREE is not None:
        _BROKER_FREE.session = session
        _BROKER_FREE.discover(_BROKER_FREE.anchors)
        _BROKER_FREE.audit()
        # Preserve this Session through unconfigure, where guards are removed;
        # later hook/wrapper refusals must still affect the returned exit code.
        _broker_free_verdict(_BROKER_FREE)
        return
    with suppress(Exception):
        reclaimed = _sweep_session_leftovers(_SESSION_BASETEMP)
        if reclaimed:
            print(
                f"[broker-sweep] session-end net reclaimed {reclaimed} live broker(s) "
                "the per-test reap did not stop; see tests/conftest.py",
                file=sys.stderr,
            )


def _broker_daemon_is_available() -> bool:
    """Is there a broker daemon on this platform to sweep at all?

    A named seam rather than a bare ``os.name`` read inside the sweep, because the
    one platform where this is False is the one a developer's box cannot run:
    `test_broker_sweep.py` pins the guard by patching THIS and watching a real
    broker survive, which the bare form cannot be asked without having `pathlib`
    hand out `WindowsPath` objects on POSIX.
    """
    return os.name != "nt"


def _reap_brokers_of_this_test(item: pytest.Item) -> None:
    """Stop every broker reachable from this test's own temp roots.

    The isolated HOME is read off the fixture's VALUE rather than the module
    constant, because `isolate_environment` is what put it there; the candidate
    set is built by the same `_sweep_candidates` the teardown sweep uses, so the
    two can never drift into disagreeing about what this test owns.
    """
    if _BROKER_FREE is not None:
        roots = tuple(
            value for value in getattr(item, "funcargs", {}).values() if isinstance(value, Path)
        )
        _BROKER_FREE.discover(roots)
        _BROKER_FREE.audit()
        return
    home = getattr(item, "funcargs", {}).get("isolate_environment")
    _stop_brokers_in(_sweep_candidates(item, home if isinstance(home, Path) else None))


def _temp_roots(item: pytest.Item) -> tuple[Path, ...]:
    """``tmp_path`` and every directory under it, as they were at call time.

    Every directory, rather than a list of the shapes the suite is known to use:
    the module docstring of `_secret_config_dirs` records where a hardcoded list
    already failed. `Exception`, not `OSError`, for the same reason the sweep
    itself suppresses broadly — a test may have replaced the path machinery this
    walk depends on, and discovering nothing is the right failure here.

    ``tmp_path`` is named in ``funcargs`` for every test that REQUESTS it, but
    NOT for one that only receives it through a dynamically resolved fixture
    (``request.getfixturevalue``) — the network fixtures' house idiom
    (``devices`` and everything built on it). Measured on a ``secret_mesh``-shaped
    cell: 0 roots here, the candidate list collapsed to the single default-config
    entry, and the broker under the resolved root survived its test — the
    fixture-mediated leak of #2078/#2033. ``_resolved_tmp_path`` is the fallback
    for that shape.
    """
    tmp_path = getattr(item, "funcargs", {}).get("tmp_path")
    if not isinstance(tmp_path, Path):
        tmp_path = _resolved_tmp_path(item)
    if not isinstance(tmp_path, Path):
        return ()
    with suppress(Exception):
        if tmp_path.is_dir():
            return (tmp_path, *(child for child in tmp_path.rglob("*") if child.is_dir()))
    return ()


def _resolved_tmp_path(item: pytest.Item) -> Path | None:
    """The ``tmp_path`` THIS item had resolved, when ``funcargs`` does not name it.

    Read off the request tree's shared fixture map (``_fixture_defs`` on the
    item's top request): pytest creates ONE dict at the top request and passes it
    down by reference to every ``SubRequest`` (``fixtures.py``'s
    ``SubRequest.__init__``), and each resolution — including a dynamic
    ``request.getfixturevalue`` chain — records its value there. So the top
    request still names a ``tmp_path`` the item's static fixture closure never
    did.

    Private and read-only, both deliberate. There is no public query for "was
    this fixture already resolved": asking through ``getfixturevalue`` would
    CREATE a fresh directory for every test that never used one. If a pytest
    upgrade stops exposing the map, this degrades to ``None`` (the pre-fallback
    behaviour) and
    ``test_a_broker_under_a_fixture_mediated_root_is_dead_once_that_test_has_torn_down``
    reddens, rather than a leak resuming silently.
    """
    request = getattr(item, "funcargs", {}).get("request")
    fixture_defs = getattr(request, "_fixture_defs", None)
    fixturedef = fixture_defs.get("tmp_path") if isinstance(fixture_defs, dict) else None
    cached = getattr(fixturedef, "cached_result", None)
    if not isinstance(cached, tuple) or not cached:
        return None
    value = cached[0]
    return value if isinstance(value, Path) else None


@pytest.fixture(autouse=True)
def stop_secret_brokers_started_by_this_test(request, isolate_environment) -> Iterator[None]:
    """Kill any secret broker a test caused to start, and remove its runtime dir.

    **Why this is suite-wide rather than in ``tests/unit/secrets`` (QA Q7).** It
    began there, because retrieval lazily starts a daemon (design §13) and the
    CLI tests drive real ``lop secret`` subprocesses — a full run of that one
    directory left ~90 brokers alive, each holding a master key in memory and
    idling for 30 minutes. But the TUI now registers itself as a session at
    startup, so **TUI tests start brokers too**, and a fixture scoped to that
    directory could not see them: a full-tree run leaked live brokers parented
    to pytest workers plus their ``$TMPDIR/lop-secrets-<uid>-<digest>`` runtime
    directories. On the shared machine this repo is worked on, with many
    concurrent agent sessions, a leaked key-holding daemon is a resource an
    agent inflicts on the operator rather than a harmless artifact — so the
    sweep belongs where every test that CAN spawn one is covered, not where the
    tests that obviously do live.

    Scoped to this test's own config dirs, never a global sweep by process name:
    another xdist worker — or the operator's own live session — may legitimately
    be running a broker at that moment, and killing by name would take those
    down too.

    Teardown-only: each test gets fresh temporary directories, so there is
    nothing to clean up beforehand. The CANDIDATES are captured during the call
    phase (`pytest_runtest_call` below), because pytest reclaims `tmp_path`
    before this fixture is finalised — see `_temp_roots` for the measurement.
    """
    global _SUBPROCESS_SPAWNED_IN_TEST, _MACOS_DISCLAIM_SPAWN_BASELINE
    _SUBPROCESS_SPAWNED_IN_TEST = False
    _MACOS_DISCLAIM_SPAWN_BASELINE = _macos_disclaim_spawn_count()
    try:
        yield
    finally:
        try:
            if _BROKER_FREE is not None:
                _BROKER_FREE.discover((isolate_environment,))
                _BROKER_FREE.audit()
            elif _test_may_have_broker(request.node):
                candidates = _secret_config_dirs(request, isolate_environment)
                if candidates:
                    _stop_brokers_in(candidates)
        finally:
            _SUBPROCESS_SPAWNED_IN_TEST = False
            _MACOS_DISCLAIM_SPAWN_BASELINE = _macos_disclaim_spawn_count()


def _stop_brokers_in(candidates: list[Path]) -> set[Path]:
    """SIGTERM the broker in each candidate config dir, then drop its runtime dir.

    Returns the candidates whose broker was SIGNALLED and CONFIRMED gone — the
    daemon stopped answering inside the wait bound. Deliberately decided here rather
    than re-probed by the caller: the runtime-dir removal at the end deletes the
    fallback socket of every candidate it was handed, INCLUDING the ones it refused
    to signal, so after this returns a probe cannot tell a reaped broker from a
    declined one on the layout real candidates take. A declined candidate and an
    unconfirmable stop are both absent from the set, and neither is assumed dead.

    A function rather than an in-fixture loop so the behaviour is reachable from
    a test: `test_broker_sweep.py` drives it against a REAL broker, and against a
    real broker it must NOT touch. The safety property is the caller's — the
    candidate list is derived from the test's own temp roots, never from a
    process-name sweep — and this function is what makes that property testable
    rather than merely asserted in a docstring.

    The platform guard lives HERE rather than in each caller: this runs for every
    test, from the call phase and again from teardown, and the broker is a POSIX
    daemon — `client.py` imports `fcntl` and `peer.py` authenticates over a unix
    socket — so an unguarded call would raise `ModuleNotFoundError` for every
    test in a Windows run. It did exactly that on the `filesystem-boundaries-windows`
    job when the call-phase reap was added and this guard was still only in the
    fixture, which is the argument for one guard at the bottom of the stack
    rather than one per entry point.
    """
    if _BROKER_FREE is not None:
        if len(candidates) > _BROKER_FREE.LIMIT:
            _BROKER_FREE.fail("broker-free cleanup candidate limit reached")
        for candidate in candidates[: _BROKER_FREE.LIMIT]:
            _BROKER_FREE.remember(candidate)
        _BROKER_FREE.audit()
        return set()  # audit only, never a claim that an artifact was reclaimed
    if not _broker_daemon_is_available():
        return set()  # no daemon to stop, so nothing was confirmed gone

    # Imported here rather than at module scope: this conftest is loaded for
    # every test session, and the secrets client drags in fcntl/socket
    # machinery a run that touches no store never needs.
    from local_operator.secrets import client
    from local_operator.secrets.keys import secrets_dir
    from local_operator.secrets.protocol import _runtime_fallback_dir, socket_path

    # Candidates whose broker stopped answering inside the wait bound, i.e. the
    # only ones a caller may report as reclaimed. Populated BEFORE the runtime dirs
    # are removed, because that removal destroys the evidence.
    stopped: set[Path] = set()

    for candidate in candidates:
        # Only ask candidates that actually have a socket. A broker is a
        # per-config-dir singleton, so this is the complete question, and it
        # skips the connect attempt for the many directories that never held
        # one.
        #
        # Every filesystem call here is defensive because THIS RUNS AS TEARDOWN
        # FOR EVERY TEST, including tests that deliberately break the calls it
        # makes: `test_unexpected_exception_becomes_error_result` monkeypatches
        # `Path.exists` to raise, and monkeypatch has not unwound yet when an
        # autouse fixture declared here tears down. A cleanup fixture that can
        # fail a passing test is worse than the leak it prevents.
        try:
            if not socket_path(candidate).exists():
                continue
            status = client.broker_status(candidate)
        except Exception:  # noqa: BLE001 - see above; cleanup never fails a test
            continue
        if status is None:
            continue
        pid = status.get("pid")
        # Three refusals, because the third one is how this sweep killed the run
        # that was running it. `test_broker.py`'s `broker` fixture serves the
        # broker IN-PROCESS (`threading.Thread(target=loop, daemon=True)`), so its
        # status reports THIS test process's pid, and `kill(os.getpid(),
        # SIGTERM)` takes down the xdist worker — "worker 'gw0' crashed while
        # running ...", 17 failed across 3.12 shards 2 and 3, and a `-n0` run
        # with it. The old teardown-only sweep never met it because the fixture's
        # own teardown has already closed that socket by then; the call-phase
        # reap runs while the socket is up, which is exactly why it works. An
        # in-process broker dies with the process that owns it, so skipping it
        # loses nothing.
        #
        # `pid <= 0` is not a process at all: `kill(0, ...)` signals this
        # process's whole GROUP and `kill(-1, ...)` every process this user may
        # signal, neither of which is ever a broker to reap.
        if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
            continue
        with suppress(OSError):
            os.kill(pid, signal.SIGTERM)
        # Wait for the daemon to stop ANSWERING — but ask it through
        # `_broker_is_still_up` rather than `client.is_running` directly, because
        # the bare call RAISES for the one daemon that is still there to refuse:
        # `is_running` re-raises `BrokerIncompatible` on purpose (a version-skewed
        # broker is live, and answering False would launder it into
        # "unreachable"), and on the first poll after the signal such a daemon is
        # very likely still listening. That refusal then escaped cleanup — the
        # call-phase reap, which runs inside `finally` for every test — so a
        # version-skewed broker could fail an unrelated passing test. The helper
        # answers the same question with any failure to answer read as STILL UP,
        # which keeps this loop bounded by its deadline and keeps the broker's
        # fate honest: nothing here assumes the daemon died, and the set returned
        # below is what the session-end net reports.
        deadline = time.monotonic() + 5
        while True:
            if not _broker_is_still_up(candidate):
                # The probe that ends the wait IS the evidence, and it is taken
                # before the runtime-dir removal below takes the socket with it.
                stopped.add(candidate)
                break
            if time.monotonic() >= deadline:
                # Give up unconfirmed: the daemon never stopped answering, so
                # nothing is claimed about it. Not an error — cleanup never fails
                # a test, and the net reports only what it can observe.
                break
            time.sleep(0.05)

    # The fallback runtime dir is derived from the SECRETS dir and is created
    # for any config dir whose socket path would exceed sun_path — pytest's
    # tmp_path is routinely ~145 bytes against a 103-byte limit, so here that is
    # the common case rather than the exotic one. It is created even for a
    # config dir whose store was never initialised, hence the unconditional
    # removal. AFTER the broker is stopped, since the socket lives inside it —
    # which is also why the confirmed-stopped set above is built first.
    for candidate in candidates:
        # `Exception`, not `OSError`, for the reason above: a test may have
        # replaced the path machinery this line depends on.
        with suppress(Exception):
            shutil.rmtree(_runtime_fallback_dir(secrets_dir(candidate)), ignore_errors=True)

    return stopped


def _secret_config_dirs(request: pytest.FixtureRequest, home: Path) -> list[Path]:
    """Every directory this test could have used as a config dir.

    See `_sweep_candidates` for the three sources; this wrapper exists because
    the fixture has a `request` and the call-phase hook has an `item`.
    """
    return _sweep_candidates(request.node, home)


def _sweep_candidates(node: pytest.Item, home: Path | None) -> list[Path]:
    """Every directory this test could have used as a config dir.

    Three sources, all of them the test's OWN temp roots:

    * ``home/.local-operator`` — the config dir a test that leaves HOME alone
      resolves to, since `isolate_environment` points HOME at a scratch dir.
    * the roots `pytest_runtest_call` recorded while they existed, which is the
      only way to see a config dir pytest has since reclaimed (see `_temp_roots`).
    * whatever is still under ``tmp_path`` right now — the only source that is
      non-empty for a test that failed during setup and so never reached the call
      phase, and the only one that is fresh when this runs IN the call phase.

    Derived from the test's temporary directories rather than read back from
    ``LOCAL_OPERATOR_CONFIG_DIR``: ``monkeypatch`` has already undone the test's
    ``setenv`` by the time an autouse fixture declared here tears down, so the
    environment no longer names the directory the test actually used.

    Every directory under ``tmp_path`` is a candidate, because enumerating the
    known shapes does not hold. The suite uses ``tmp_path`` itself
    (``test_logger_silence`` points the override straight at it),
    ``tmp_path/config`` (the secrets conftest and ``test_cli``), and arbitrary
    depths — ``test_a_deep_config_dir_still_gets_a_bindable_socket`` nests one
    160 bytes down deliberately, and a hardcoded list silently missed it,
    leaking one runtime dir per run.

    Cheap because it only runs for a test that HAS a ``tmp_path``, and a test's
    tmp_path holds a handful of entries; the ~16k tests that never touch a
    store pay one ``getattr``.
    """
    candidates = [home / ".local-operator"] if isinstance(home, Path) else []
    candidates.extend(node.stash.get(_SWEEP_ROOT_KEY, ()))
    return candidates + [root for root in _temp_roots(node) if root not in set(candidates)]


# ---------------------------------------------------------------------------
# The approval gate's operator capability (issue #1310)
# ---------------------------------------------------------------------------
#
# ``RuntimeServer`` demands a per-session capability for an authority-INCREASING
# control request (`/approvals auto`, an approved card) and refuses one that does
# not present it. A test that builds a registrant IN THIS PROCESS is that
# runtime's console — its record carries ``os.getpid()``, which is the key
# ``AttachClient.connect`` resolves against — so it gets one from the fixture
# below. These live in the ROOT conftest rather than a package one because the
# same shape appears in ``tests/e2e`` (an assembled TUI answering a gate on a
# runtime this process built: ``test_reload_gate_delivery_e2e.py``).
#
# Tests that do NOT take ``operator_cap`` keep the capability-free registrant, and
# those are the ones that pin the refusal.


def _capability_api() -> (
    tuple[Callable[[], bytes], Callable[[int, bytes], None], Callable[[], None]]
):
    """``(mint, remember, reset)`` from the approval module.

    Imported here rather than at module scope for the same reason the rest of
    this file touches nothing but the stdlib and pytest: it is loaded for every
    collection in the suite, and ``harness.approval`` is a product module.
    """
    from local_operator.harness.approval import (
        mint_operator_cap,
        remember_operator_cap,
        reset_operator_caps_for_tests,
    )

    return mint_operator_cap, remember_operator_cap, reset_operator_caps_for_tests


@pytest.fixture(autouse=True)
def _close_shared_auth_stores_after_test() -> Iterator[None]:
    """Close process-wide shared AuthStores after each test so fds do not pile up.

    ``shared_auth_store()`` caches up to ``_SHARED_STORES_MAX`` open SQLite
    connections (each holding ``auth.db`` plus WAL/SHM descriptors) until
    ``atexit``. Because ``isolate_environment`` gives every test a fresh config
    root, a single xdist worker accumulates up to 32-48 descriptors across tests
    that never reopen the same root again.

    Checks ``sys.modules`` lazily and suspends ``ci_test_cache`` recording for
    ambient hits so unrelated tests never pick up a dependency on ``auth_store``.
    """
    yield
    auth_store: Any = sys.modules.get("local_operator.providers.auth_store")
    if auth_store is not None and getattr(auth_store, "_SHARED_STORES", None):
        with _suspend_test_cache_recording("local_operator.providers.auth_store"):
            auth_store.close_shared_auth_stores()


@pytest.fixture(autouse=True)
def _reset_library_indexer_after_test() -> Iterator[None]:
    """Stop lazily started LibraryIndexers and release idle library store keepers.

    ``library.service.list_assets()`` lazily starts the process-global
    ``LibraryIndexer`` (two daemon threads, an ``indexer.lock`` fd, and WAL
    keeper connections on ``library.sqlite3``). ``tests/unit/library/conftest.py``
    resets it inside that package, but tests outside it (e.g. librarian or
    server tests) reach ``service.list_assets()`` too and otherwise leak the
    lock fd, keeper connections, and daemon threads for the rest of the worker.

    Checks ``sys.modules`` lazily and suspends ``ci_test_cache`` recording so
    tests that never touched the library subsystem pay nothing and record no
    spurious dependency.
    """
    yield
    indexer: Any = sys.modules.get("local_operator.library.indexer")
    if indexer is not None and (
        getattr(indexer, "_INSTANCES", None) or getattr(indexer, "_LIVE", None)
    ):
        with _suspend_test_cache_recording("local_operator.library.indexer"):
            indexer.reset_for_tests()
    library_store: Any = sys.modules.get("local_operator.library.store")
    if library_store is not None and getattr(library_store, "_KEEPERS", None):
        with _suspend_test_cache_recording("local_operator.library.store"):
            library_store.release_keepers()
    library_metadata: Any = sys.modules.get("local_operator.library.metadata")
    if library_metadata is not None and getattr(library_metadata, "_KEEPERS", None):
        with _suspend_test_cache_recording("local_operator.library.metadata"):
            library_metadata.release_keepers()


@pytest.fixture(autouse=True)
def _reset_cloud_listing_cache_after_test() -> Iterator[None]:
    """Close the process-wide CloudListingCache sync-bridge loop after each test.

    ``CloudListingCache.list_sync()`` lazily starts a single daemon-thread
    event loop (``cloud-listing-loop`` + its selector/self-pipe FDs). Tests
    that reach ``cloud_listing_cache()`` indirectly (e.g. via ``remote_open``)
    without explicitly resetting it would otherwise leave that thread and its
    descriptors alive across the rest of the pytest worker.

    Checks ``sys.modules`` lazily and suspends ``ci_test_cache`` recording so
    tests that never imported ``cloud_facade`` pay nothing and record no
    spurious dependency.
    """
    yield
    mod: Any = sys.modules.get("local_operator.server.utils.cloud_facade")
    if mod is not None and getattr(mod, "_CLOUD_CACHE", None) is not None:
        with _suspend_test_cache_recording("local_operator.server.utils.cloud_facade"):
            mod.reset_cloud_listing_cache_for_tests()


@pytest.fixture(autouse=True)
def _isolated_operator_caps() -> Iterator[None]:
    """The operator capability table is process-global (issue #1310).

    Autouse, and reset at BOTH ends, because the failure mode of a leak is a
    later test whose ``AttachClient`` presents a capability the runtime it dials
    never received: that reads as a flake in whichever test happened to run
    next, not in the one that leaked. One entry per spawned runtime is the
    production shape, so nothing legitimate depends on surviving a test.

    Checks ``sys.modules`` rather than importing eagerly: an unimported
    ``harness.approval`` module starts with an empty table, and ``finally``
    resets it if the test imported and populated it.
    """
    approval: Any = sys.modules.get("local_operator.harness.approval")
    if approval is not None:
        with _suspend_test_cache_recording("local_operator.harness.approval"):
            approval.reset_operator_caps_for_tests()
    try:
        yield
    finally:
        approval = sys.modules.get("local_operator.harness.approval")
        if approval is not None:
            with _suspend_test_cache_recording("local_operator.harness.approval"):
                approval.reset_operator_caps_for_tests()


@pytest.fixture
def operator_cap() -> Iterator[bytes]:
    """The capability for an IN-PROCESS registrant, registered as this process's.

    A test that builds ``RuntimeServer(handle, kind="tui")`` directly is both
    the runtime and the console, and its record carries ``os.getpid()`` — the
    same key ``AttachClient.connect`` resolves against — so wiring the value
    under this process's pid is what makes a follower in the test capable of an
    authority-increasing op, exactly as the process that spawned a detached
    runtime is. Pass the returned value to the registrant:

    ``RuntimeServer(handle, kind="tui", operator_cap=operator_cap)``

    Tests that do NOT take this fixture keep the capability-free registrant, and
    are the ones that pin the refusal.
    """
    mint, remember, _reset = _capability_api()
    capability = mint()
    remember(os.getpid(), capability)
    yield capability
