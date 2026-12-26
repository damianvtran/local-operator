"""Persistent Python kernel tool (``eval``) — a session-scoped REPL.

WHY a kernel tool
-----------------
Modelling work constantly needs small computations — counts, sums, data
reshaping, checking a hypothesis about a library's behaviour — and paying a
``bash`` one-shot (spawn, import the interpreter fresh, recompute everything
from scratch on the next question) for each one is the expensive way. This
tool keeps ONE Python process per session whose namespace survives across
calls, so ``import``s amortise and intermediate state stays resident.

WHY these safety properties
---------------------------
* Arbitrary code execution, so ``approval_tier="exec"`` like bash.
* ``concurrency="exclusive"``: the namespace is STATE, and two parallel calls
  writing it would interleave variables the model believes are sequential.
  The registry never runs two ``eval`` calls at once.
* ``interruptible=True``: abort kills the worker. The code may be in any
  state mid-run, so the kernel is DISCARDED, not reused — a namespace that
  half-executed an abort is a corruptible witness. The same applies to a
  timeout and to a worker crash: every one of those paths reports honestly
  that session state was lost and the next call starts fresh.

Worker lifecycle is owned HERE, keyed by session: one kernel per
``context.session_id`` (object id as the fallback for hosts that pass no
id), an LRU cap so one process cannot farm kernels without bound, and
``spill_truncate`` for the 8 KiB result budget — the same contract every
other tool offers.

Idle reaping is split by OWNERSHIP, because a kernel-only clock measures the
wrong thing for a session kernel. A kernel whose session runtime declares it
(``context.kernel_managed_by_session``) lives exactly as long as that
runtime: the runtime already evaluates idleness continuously — no work in
flight, no wake due, no viewer — and closes the kernel from its dispose hook,
so the eval side keeps no timer that could fire DURING active work (the
measured incident: an 18.7-minute gap between cells mid-turn, read as idle by
the eval-side clock, refused the returning call on a kernel that had never
been idle at all). Only the no-session fallback keys (``ctx-<id>``) keep the
on-access timer (:data:`KERNEL_IDLE_SECONDS`); there is no owning lifetime to
anchor those to. Retirement never refuses a call either way: whatever retires
a kernel, the next call RUNS on a fresh one with a leading notice that the
earlier namespace is gone (see ``_LOST_KERNELS``) — "Code was NOT run" turned
a recoverable reset into a dead end in the middle of a task.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal as process_signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, NamedTuple, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from local_operator import procstate
from local_operator.agent_shell import AGENT_SHELL_ENV
from local_operator.atomic_files import atomic_write_text
from local_operator.guardrails import spawned as guard_spawned
from local_operator.harness.secret_sinks import refusal_text as _secret_sink_refusal
from local_operator.harness.secret_sinks import scan_python as _scan_secret_cell
from local_operator.harness.secret_sinks import steer_text as _secret_sink_steer
from local_operator.harness.types import (
    FAULT_ABORTED,
    FAULT_KEY,
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    CapturedFrame,
    Content,
    ImageContent,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.interpreter import SAFE_PATH_FLAG
from local_operator.scratchpad import (
    ensure_scratchpad_dir,
    scratchpad_dir_of,
    scratchpad_env_injection,
)
from local_operator.tools import shell_env
from local_operator.tools.builtin import (
    EVAL_ERROR_OUTPUT_LIMIT_CHARS,
    EVAL_OUTPUT_LIMIT_CHARS,
    TRACEBACK_TAIL_CHARS,
    _bash_output_summary,
    _display_target,
    _error,
    _eval_pad_write_check,
    _guard,
    _safe_cwd,
    _text,
    _validation_error,
    secret_redaction_live,
    session_id_env_injection,
    spill_truncate,
)
from local_operator.tools.confinement import confinement_of

#: Per-call wall clock. 120 s allows multi-step data/disk inspection scripts to
#: complete without premature kernel kills while still catching true runaways.
EVAL_DEFAULT_TIMEOUT_SECONDS = 120.0
#: Hard cap on the caller-chosen timeout — same role as bash's: a call longer
#: than this is a session bug, not a tool feature.
EVAL_MAX_TIMEOUT_SECONDS = 300.0
#: Cap for a BACKGROUND run. The foreground cap exists to stop one call
#: blocking a turn for minutes; a background job blocks nothing, so that reason
#: does not apply and holding it there would have contradicted the mode's own
#: description ("training, large fetches, polling loops" — none of which fit in
#: five minutes). Matches bash's background ceiling so the two modes agree.
EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS = 3600.0
#: A kernel untouched for this long is closed on the NEXT eval call — but only
#: for the no-session fallback keys (``ctx-<id>``): those have no owning
#: runtime lifetime to anchor to, and KERNEL_IDLE_SECONDS is deliberately
#: unchanged there (no measurement argues to move it). Kernels a session
#: runtime owns are never selected by the reaper at all (``_Kernel.managed``):
#: their life is the runtime's life, and the runtime's own, continuously
#: evaluated idle notion is what closes them, via the dispose hook. On-access
#: reaping rather than a background task: a timer would have to be owned by an
#: event loop that outlives sessions, and 5 minutes of staleness costs nothing
#: compared to the complexity of keeping one alive correctly.
KERNEL_IDLE_SECONDS = 5 * 60.0
#: Interpreter retention target, including busy/background workers. In-flight
#: work is never evicted to meet it; only idle namespaces are reclaimed. The
#: scheduler owns admission, while this target prevents keeping four additional
#: idle interpreters on top of a host's active workload.
MAX_KERNELS = 4
#: Stderr kept from a crashed worker: enough for the fatal exception, the
#: rest is gone with the process. Same value the guard uses for its
#: tracebacks, for the same reason.
_CRASH_STDERR_TAIL_CHARS = TRACEBACK_TAIL_CHARS


class EvalParams(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    code: str = Field(description="Python code to run in the persistent session kernel.")
    timeout: float = Field(
        default=EVAL_DEFAULT_TIMEOUT_SECONDS,
        gt=0,
        le=EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS,
        description=(
            "Max seconds before the kernel is killed (state is lost). "
            f"Foreground calls are capped at {EVAL_MAX_TIMEOUT_SECONDS:.0f}s; "
            f"background=true allows up to "
            f"{EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS:.0f}s."
        ),
    )

    @model_validator(mode="after")
    def _timeout_within_mode_cap(self) -> "EvalParams":
        """Hold foreground calls to the lower cap."""
        # The field bound has to admit the larger background ceiling, so the
        # foreground limit is enforced here instead of being quietly dropped.
        # Rejecting is the honest outcome: silently clamping would run the call
        # for a different duration than the caller asked for.
        if not self.background and self.timeout > EVAL_MAX_TIMEOUT_SECONDS:
            raise ValueError(
                f"timeout must be <= {EVAL_MAX_TIMEOUT_SECONDS:.0f}s for a "
                f"foreground call; pass background=true to run up to "
                f"{EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS:.0f}s as a job."
            )
        return self

    background: bool = Field(
        default=False,
        description=(
            "Run in a dedicated background kernel and return a job id (separate "
            "namespace; use jobs(op='peek'|'cancel'))."
        ),
    )


#: Tool name exposed by :func:`build_readonly_eval_tool`. Models see the
#: familiar ``"eval"`` tool name and ``show_image()`` helper while writes are
#: strictly confined to ``readonly_scratch_root`` across Linux Landlock, macOS
#: Seatbelt, and universal PEP 578 audit hooks.
READONLY_EVAL_TOOL_NAME = "eval"


class ReadonlyEvalParams(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    code: str = Field(description="Python code to run in the persistent read-only kernel.")
    timeout: float = Field(
        default=EVAL_DEFAULT_TIMEOUT_SECONDS,
        gt=0,
        le=EVAL_MAX_TIMEOUT_SECONDS,
        description=(
            "Max seconds before the kernel is killed (state is lost). "
            f"Capped at {EVAL_MAX_TIMEOUT_SECONDS:.0f}s."
        ),
    )


@dataclass(frozen=True)
class ReadonlyScriptResult:
    """Result of one ephemeral read-only script execution via :func:`run_readonly_eval_script`."""

    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    sandbox_mode: Literal["landlock", "seatbelt", "audithook_only"]


class _Kernel:
    """One live worker process plus its process-tree ownership and LRU state."""

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        *,
        windows_job: int | None = None,
        scrub_read: int | None = None,
        managed: bool = False,
        readonly: bool = False,
        sandbox_mode: str | None = None,
        temp_runtime_dir: Path | None = None,
    ) -> None:
        self.process = process
        # On Windows, closing this Job Object is the process-tree equivalent of
        # POSIX killpg. It is assigned before any user code can run.
        self.windows_job = windows_job
        # R1: read end of the pipe the worker publishes its retrieved-secret
        # values on. Held open for the kernel's life so a crash mid-cell still
        # has the full set; closed when the kernel is retired. ``None`` on a
        # platform where the side channel could not be set up — the crash path
        # then scrubs nothing, which is the pre-R1 behaviour and still safe.
        self.scrub_read = scrub_read
        # R9: the pipe is drained on the NORMAL path (after every exchange),
        # not only on the crash path. A pipe nothing reads is a fixed 64 KiB
        # CUMULATIVE budget on everything the worker will ever publish, and
        # the worker publishes from inside the retrieval; draining routinely
        # is what keeps that budget per-exchange instead of per-kernel.
        # Values accumulate here because a drain consumes them from the pipe,
        # so the crash path can no longer be the only reader of the full set.
        self.scrub_values: list[str] = []
        # Bytes of a record split across two reads. A drain can land
        # mid-record; the remainder is carried to the next one rather than
        # discarded, which would lose that value's scrub entry entirely.
        self.scrub_partial: bytes = b""
        self.last_used = time.monotonic()
        self.generation = uuid.uuid4().hex
        #: Whether a session runtime owns this kernel's lifetime, stamped at
        #: spawn from ``ToolContext.kernel_managed_by_session``. ``_reap_idle``
        #: must never close such a kernel: its kernel-only clock is wrong
        #: exactly when the runtime is busy (turns, subagents, tool calls).
        self.managed = managed
        self.readonly = readonly
        self.sandbox_mode = sandbox_mode
        self.temp_runtime_dir = temp_runtime_dir
        #: Latched once the cross-process restart marker for this generation
        #: has been written — set only on a SUCCESSFUL write, so a transient
        #: failure retries on the next completed exchange. One write per
        #: generation is all the marker needs: its single question is "did a
        #: kernel for this session exist before?".
        self.marker_written = False


#: Session key -> kernel, least-recently-used first. Process-wide on purpose:
#: the worker's namespace is per SESSION, and sessions outlive the tool
#: objects the registry builds for each of them.
_KERNELS: OrderedDict[str, _Kernel] = OrderedDict()

# A bounded receipt ledger outlives a retired interpreter. The next call
# RUNS — the old refusal stranded the model mid-task, and "Code was NOT run"
# is not an honest answer when the code could have run safely — but it runs
# on a FRESH kernel with the loss as the FIRST line of its result, before any
# decision can read the empty namespace: running code against a namespace
# that silently lost its variables can take a different branch or repeat
# external effects, and naming the reset is what keeps that failure loud.
# Mid-run losses do not come through here at all: the killing call reports
# them (``_lost_state_error``) and the next call is silently fresh.
_LOST_KERNELS: OrderedDict[str, str] = OrderedDict()
_ACTIVE_KERNELS: set[str] = set()
_CLOSE_ON_RETURN: set[str] = set()
#: Session keys this PROCESS has already spawned a managed kernel for. The
#: cross-process restart marker must announce a restart only for a key whose
#: kernel state this process never held: within one process every loss is
#: either reported on the killing call (abort/timeout/crash — the next call
#: is contractually silent) or recorded as a receipt, so a marker found for a
#: never-served key can only have been written by a PREVIOUS runtime. Without
#: this memo the marker would re-announce a restart after every ordinary
#: mid-run loss; with it, the notice stays confined to the case it names.
_SERVED_KERNEL_KEYS: set[str] = set()
_MAX_RESET_RECEIPTS = 4096
# Includes JSON's worst-case character escaping across all bounded worker
# output fields; tool-bridge requests have their smaller own protocol budget.
_PROTOCOL_FRAME_LIMIT = 32 * 1024 * 1024
#: Parent-side bounds for inline ``show_image()`` attachments. Explicit
#: ``max_edge`` clamps to ``[EVAL_IMAGE_MIN_EDGE, IMAGE_MAX_EDGE]``
#: (``[256, 1568]``); omitted ``max_edge`` defaults to
#: ``EVAL_IMAGE_DEFAULT_EDGE`` (``896``) on single-image calls,
#: ``EVAL_IMAGE_BATCH_DEFAULT_EDGE`` (``896``) on multi-image calls
#: (``2-4`` images), or ``EVAL_IMAGE_TALL_DOC_EDGE`` (``1280`` single /
#: ``896`` batch) for tall portrait text pages (``height > width`` and
#: ``height >= 1300``). When ``>= EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT`` (3)
#: images are queued in one cell without explicit ``max_edge``, up to
#: ``EVAL_IMAGE_CONTACT_SHEET_MAX_TILES`` (6) are auto-tiled into ONE tight
#: non-upscaling labeled contact sheet bounded to
#: ``EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE`` (``1280``).
EVAL_IMAGE_MIN_EDGE = 256
EVAL_IMAGE_DEFAULT_EDGE = 896
EVAL_IMAGE_BATCH_DEFAULT_EDGE = 896
EVAL_IMAGE_TALL_DOC_EDGE = 1280
EVAL_IMAGE_TALL_DOC_BATCH_EDGE = 896
EVAL_IMAGE_MAX_COUNT = 4
EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT = 3
EVAL_IMAGE_CONTACT_SHEET_MAX_TILES = 6
EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE = 1280
EVAL_IMAGE_FULL_FRAME_MIN_SHORT_EDGE = 500
EVAL_IMAGE_FULL_FRAME_MIN_LONG_EDGE = 900
EVAL_IMAGE_ULTRA_HIGH_RES_EDGE = 1600
EVAL_IMAGE_PAIR_FULL_FRAME_MAX_EDGE = 1024
#: Standard POSIX binary directories appended when probing host CLI tools so
#: minimal daemon PATH values still surface snap/Homebrew/local CLIs without
#: introducing any new environment variables.
_STANDARD_POSIX_BIN_DIRS: tuple[str, ...] = (
    "/snap/bin",
    "/usr/local/bin",
    "/opt/homebrew/bin",
)


class _ResolvedPython(NamedTuple):
    executable: str
    version: tuple[int, int]
    is_self: bool


#: Process-wide bounded cache for probed external Python interpreters.
#: Keyed by ``(os.path.abspath(candidate), st_mtime_ns, st_size)`` ->
#: ``((major, minor), real_prefix)`` or ``None`` for invalid/unsupported/<3.10.
_PYTHON_PROBE_CACHE: OrderedDict[tuple[str, int, int], tuple[tuple[int, int], str] | None] = (
    OrderedDict()
)
_PYTHON_PROBE_CACHE_MAX = 64
_PYTHON_PROBE_LOCK = threading.Lock()


def _is_isolated_lop_install() -> bool:
    """True when ``local_operator`` runs inside an isolated tool/generation venv."""
    # Editable developer checkouts live outside ``site-packages`` and expect
    # ``eval`` to stay on the checkout's own ``.venv`` unless a distinct
    # workspace venv or ``LOCAL_OPERATOR_EVAL_PYTHON`` is active. Installed
    # ``uv tool``/``pipx``/wheel/generation builds run inside a private venv where
    # users never install packages, so matching the ambient shell Python makes
    # ``eval`` and ``bash python3`` see the exact same installed packages.
    try:
        from local_operator import update as _update

        if _update._is_generation_install():
            return True
    except Exception:  # noqa: BLE001 — fail closed to non-isolated
        pass
    try:
        real_prefix = os.path.realpath(sys.prefix)
        real_base = os.path.realpath(sys.base_prefix)
    except OSError:
        return False
    if real_prefix == real_base:
        return False
    import local_operator

    pkg_file = getattr(local_operator, "__file__", None)
    if not pkg_file:
        return False
    try:
        real_pkg = os.path.realpath(pkg_file)
    except OSError:
        return False
    parts = set(Path(real_pkg).parts)
    return "site-packages" in parts or "dist-packages" in parts


def _probe_python_interpreter(candidate: str) -> tuple[tuple[int, int], str] | None:
    """Probe ``candidate`` once for ``(major, minor) >= (3, 10)`` and ``realpath(sys.prefix)``."""
    # Never dereferences ``candidate`` before invoking it: invoking a venv's
    # ``bin/python`` symlink preserves ``sys.prefix == <venv>``, whereas invoking
    # ``realpath(candidate)`` would lose the virtualenv. Omits ``-P`` so Python
    # 3.10 interpreters probe cleanly.
    try:
        abs_cand = os.path.abspath(candidate)
        st = os.stat(abs_cand)
        if not stat.S_ISREG(st.st_mode):
            return None
        if os.name != "nt" and not os.access(abs_cand, os.X_OK):
            return None
        cache_key = (abs_cand, st.st_mtime_ns, st.st_size)
    except OSError:
        return None

    with _PYTHON_PROBE_LOCK:
        if cache_key in _PYTHON_PROBE_CACHE:
            _PYTHON_PROBE_CACHE.move_to_end(cache_key)
            return _PYTHON_PROBE_CACHE[cache_key]

    probe_env = {
        k: v
        for k, v in os.environ.items()
        if k in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "HOME", "USERPROFILE", "LANG", "LC_ALL")
    }
    result: tuple[tuple[int, int], str] | None = None
    try:
        proc = subprocess.run(
            [
                abs_cand,
                "-c",
                (
                    "import os, sys; "
                    "print(sys.version_info[0], sys.version_info[1], os.path.realpath(sys.prefix))"
                ),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
            env=probe_env,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if lines:
                parts = lines[-1].split(None, 2)
                if len(parts) == 3:
                    major = int(parts[0])
                    minor = int(parts[1])
                    probed_prefix = parts[2].strip()
                    if (major, minor) >= (3, 10) and probed_prefix:
                        result = ((major, minor), probed_prefix)
    except (OSError, ValueError, subprocess.SubprocessError):
        result = None

    with _PYTHON_PROBE_LOCK:
        _PYTHON_PROBE_CACHE[cache_key] = result
        _PYTHON_PROBE_CACHE.move_to_end(cache_key)
        while len(_PYTHON_PROBE_CACHE) > _PYTHON_PROBE_CACHE_MAX:
            _PYTHON_PROBE_CACHE.popitem(last=False)
    return result


def _venv_python_executable(venv_dir: str) -> str | None:
    """Return the standard interpreter path inside ``venv_dir`` without dereferencing."""
    if os.name == "nt":
        cand = os.path.join(venv_dir, "Scripts", "python.exe")
        return cand if os.path.isfile(cand) else None
    for name in ("python", "python3"):
        cand = os.path.join(venv_dir, "bin", name)
        if os.path.isfile(cand):
            return cand
    return None


def _is_untrusted_ambient_candidate(candidate: str, cwd: str) -> bool:
    """Reject ambient ``PATH`` candidates inside ``cwd`` or group/world-writable."""
    try:
        cand_abs = os.path.abspath(candidate)
        cand_real = os.path.realpath(cand_abs)
    except OSError:
        return True

    if cwd:
        try:
            cwd_bases = {os.path.abspath(cwd), os.path.realpath(cwd)}
        except OSError:
            return True
        for base in cwd_bases:
            if not base or base == os.path.dirname(base):
                continue
            for check in (cand_abs, cand_real):
                try:
                    if os.path.commonpath([base, check]) == base:
                        return True
                except ValueError:
                    continue

    if os.name != "nt":
        try:
            st = os.stat(cand_abs)
            if not stat.S_ISREG(st.st_mode):
                return True
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                return True
            for parent_dir in {os.path.dirname(cand_abs), os.path.dirname(cand_real)}:
                if parent_dir:
                    pst = os.stat(parent_dir)
                    if pst.st_mode & stat.S_IWOTH:
                        return True
        except OSError:
            return True

    return False


def _resolve_eval_python(cwd: str, child_env: Mapping[str, str]) -> _ResolvedPython:
    """Resolve the Python interpreter for spawning ``eval_worker.py``."""
    # Discovery order:
    # 0. Opt-out: ``LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES`` -> ``sys.executable``.
    # 1. Explicit override: ``LOCAL_OPERATOR_EVAL_PYTHON`` (absolute path).
    # 2. Active ``VIRTUAL_ENV`` / ``CONDA_PREFIX`` in ``child_env``.
    # 3. Workspace venv (``<cwd>/.venv``, ``<cwd>/venv``) requiring ``pyvenv.cfg``.
    # 4. Ambient shell Python (ONLY when :func:`_is_isolated_lop_install` is True),
    # rejecting candidates inside ``cwd`` or group/world-writable binaries.
    # 5. Fallback: ``sys.executable``.
    self_version = (sys.version_info[0], sys.version_info[1])
    self_fallback = _ResolvedPython(sys.executable, self_version, True)

    opt_out_raw = (
        child_env["LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES"]
        if "LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES" in child_env
        else os.environ.get("LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES", "")
    )
    if str(opt_out_raw).strip().lower() in {"1", "true", "yes"}:
        return self_fallback

    try:
        self_real_prefix = os.path.realpath(sys.prefix)
    except OSError:
        self_real_prefix = sys.prefix

    def _same_prefix_dir(path: str) -> bool:
        try:
            return os.path.realpath(path) == self_real_prefix
        except OSError:
            return False

    # 1. Explicit override (absolute path).
    explicit_raw = (
        child_env["LOCAL_OPERATOR_EVAL_PYTHON"]
        if "LOCAL_OPERATOR_EVAL_PYTHON" in child_env
        else os.environ.get("LOCAL_OPERATOR_EVAL_PYTHON", "")
    )
    explicit = str(explicit_raw or "").strip()
    if explicit and os.path.isabs(explicit):
        probed = _probe_python_interpreter(explicit)
        if probed is not None:
            ver, real_prefix = probed
            if real_prefix == self_real_prefix:
                return self_fallback
            return _ResolvedPython(explicit, ver, False)

    # 2. Active VIRTUAL_ENV / CONDA_PREFIX in child_env.
    venv_env = str(child_env.get("VIRTUAL_ENV") or "").strip()
    if venv_env and not _same_prefix_dir(venv_env):
        has_venv_marker = (
            os.path.isfile(os.path.join(venv_env, "pyvenv.cfg"))
            or os.path.isfile(os.path.join(venv_env, "bin", "activate"))
            or os.path.isfile(os.path.join(venv_env, "Scripts", "activate"))
        )
        if has_venv_marker:
            cand = _venv_python_executable(venv_env)
            if cand:
                probed = _probe_python_interpreter(cand)
                if probed is not None and probed[1] != self_real_prefix:
                    return _ResolvedPython(cand, probed[0], False)

    conda_env = str(child_env.get("CONDA_PREFIX") or "").strip()
    if conda_env and not _same_prefix_dir(conda_env):
        if os.path.isdir(os.path.join(conda_env, "conda-meta")):
            cand = (
                os.path.join(conda_env, "python.exe")
                if os.name == "nt"
                else os.path.join(conda_env, "bin", "python")
            )
            if os.path.isfile(cand):
                probed = _probe_python_interpreter(cand)
                if probed is not None and probed[1] != self_real_prefix:
                    return _ResolvedPython(cand, probed[0], False)

    # 3. Workspace venv (<cwd>/.venv, <cwd>/venv) — strictly requires pyvenv.cfg.
    if cwd:
        for venv_name in (".venv", "venv"):
            venv_dir = os.path.join(cwd, venv_name)
            if _same_prefix_dir(venv_dir):
                continue
            if not os.path.isfile(os.path.join(venv_dir, "pyvenv.cfg")):
                continue
            cand = _venv_python_executable(venv_dir)
            if cand:
                probed = _probe_python_interpreter(cand)
                if probed is not None and probed[1] != self_real_prefix:
                    return _ResolvedPython(cand, probed[0], False)

    # 4. Ambient shell Python ONLY for isolated tool/generation installs.
    if _is_isolated_lop_install():
        ambient_candidates: list[str] = []
        path_env = child_env.get("PATH")
        w3 = shutil.which("python3", path=path_env)
        if w3:
            ambient_candidates.append(w3)
        if os.name == "nt":
            w_py = shutil.which("python", path=path_env)
            if w_py:
                ambient_candidates.append(w_py)
        else:
            if os.path.isfile("/usr/bin/python3"):
                ambient_candidates.append("/usr/bin/python3")

        seen_abs: set[str] = set()
        for cand in ambient_candidates:
            abs_cand = os.path.abspath(cand)
            if abs_cand in seen_abs:
                continue
            seen_abs.add(abs_cand)
            if _is_untrusted_ambient_candidate(cand, cwd):
                continue
            probed = _probe_python_interpreter(cand)
            if probed is not None and probed[1] != self_real_prefix:
                return _ResolvedPython(cand, probed[0], False)

    # 5. Fallback to lop's own interpreter.
    return self_fallback


def _is_path_within(candidate_real: str, root_real: str) -> bool:
    """Return True when ``candidate_real`` equals or lives under ``root_real``."""
    try:
        return os.path.commonpath([root_real, candidate_real]) == root_real
    except ValueError:
        return False


def _is_no_host_site_packages(env: Mapping[str, str]) -> bool:
    raw = (
        env["LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES"]
        if "LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES" in env
        else os.environ.get("LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES", "")
    )
    return str(raw).strip().lower() in {"1", "true", "yes"}


def _is_venv_prefix(prefix: Path) -> bool:
    """Return True when ``prefix`` is a virtual or conda environment root."""
    try:
        return (
            (prefix / "pyvenv.cfg").is_file()
            or (prefix / "conda-meta").is_dir()
            or (prefix / "bin" / "activate").is_file()
            or (prefix / "Scripts" / "activate").is_file()
        )
    except OSError:
        return False


def _pyvenv_cfg_version(prefix: Path) -> tuple[int, int] | None:
    """Parse ``(major, minor)`` from PEP 405 ``pyvenv.cfg`` when declared."""
    cfg = prefix / "pyvenv.cfg"
    try:
        if not cfg.is_file():
            return None
        raw = cfg.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in raw.splitlines():
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip().lower() not in {"version", "version_info"}:
            continue
        match = re.match(r"^\s*(\d+)\.(\d+)\b", val)
        if match is not None:
            return (int(match.group(1)), int(match.group(2)))
    return None


def _windows_venv_matches_abi(prefix: Path, target_version: tuple[int, int]) -> bool:
    """Verify a Windows venv's Python ``(major, minor)`` ABI matches ``target_version``."""
    venv_py = _venv_python_executable(str(prefix))
    if venv_py:
        probed = _probe_python_interpreter(venv_py)
        if probed is not None:
            return probed[0] == target_version
    cfg_ver = _pyvenv_cfg_version(prefix)
    if cfg_ver is not None:
        return cfg_ver == target_version
    return False


def _discover_ro_extra_site_packages(
    resolved: _ResolvedPython,
    cwd: str,
    env: Mapping[str, str],
    ro_root: Path | None,
) -> list[str]:
    """Discover exact-ABI read-only site-packages directories for an external Python.

    When an external Python runs ``eval_worker.py`` directly (``not resolved.is_self``),
    the worker skips its own private site-package hook to keep C-extension ABIs
    isolated. Surfacing exact ``(major, minor)`` venv, user-site, and system
    ``site-packages``/``dist-packages`` via ``PYTHONPATH`` (strictly preserving
    Python ``site.py`` precedence — venv first, then ``~/.local`` user-site, then
    system prefixes — strictly outside ``ro_root`` and excluding ``lop``'s private
    venv) lets both in-process imports and child subprocesses see installed packages
    without modifying ``eval_worker.py``.
    """
    if _is_no_host_site_packages(env):
        return []

    major, minor = resolved.version
    py_xy = f"python{major}.{minor}"
    candidates: list[Path] = []

    # Collect ``resolved``'s own prefixes and split venv vs non-venv system prefixes
    # so venv site-packages precede user-site while non-venv system prefixes follow
    # user-site (matching Python ``site.py`` precedence).
    resolved_own_prefixes: list[str] = []
    probed_self = _probe_python_interpreter(resolved.executable)
    if probed_self is not None and probed_self[1]:
        resolved_own_prefixes.append(probed_self[1])
    try:
        exe_parent_prefix = str(Path(os.path.abspath(resolved.executable)).parent.parent)
        if exe_parent_prefix:
            resolved_own_prefixes.append(exe_parent_prefix)
    except OSError:
        pass

    resolved_own_reals: set[str] = set()
    resolved_venv_prefixes: list[str] = []
    resolved_system_prefixes: list[str] = []
    for prefix_str in resolved_own_prefixes:
        try:
            resolved_own_reals.add(os.path.realpath(prefix_str))
        except OSError:
            pass
        if _is_venv_prefix(Path(prefix_str)):
            resolved_venv_prefixes.append(prefix_str)
        else:
            resolved_system_prefixes.append(prefix_str)

    def _add_prefix_sites(prefix_str: str, *, verify_nt_abi: bool = False) -> None:
        if not prefix_str:
            return
        prefix = Path(prefix_str)
        if os.name == "nt":
            if verify_nt_abi:
                try:
                    prefix_real = os.path.realpath(prefix_str)
                except OSError:
                    prefix_real = prefix_str
                if prefix_real not in resolved_own_reals and not _windows_venv_matches_abi(
                    prefix, (major, minor)
                ):
                    return
            candidates.append(prefix / "Lib" / "site-packages")
        else:
            candidates.append(prefix / "lib" / py_xy / "site-packages")
            candidates.append(prefix / "lib64" / py_xy / "site-packages")
            candidates.append(prefix / "lib" / py_xy / "dist-packages")

    # 1. Resolved interpreter's OWN venv site-packages first so venv packages are
    # never shadowed by older ambient user/system packages.
    for prefix_str in resolved_venv_prefixes:
        _add_prefix_sites(prefix_str)

    # 2. Active VIRTUAL_ENV matching the exact Python (major, minor) ABI.
    venv_env = str(env.get("VIRTUAL_ENV") or "").strip()
    if venv_env:
        _add_prefix_sites(venv_env, verify_nt_abi=True)

    # 3. Workspace venv (<cwd>/.venv, <cwd>/venv) requiring pyvenv.cfg.
    if cwd:
        for venv_name in (".venv", "venv"):
            venv_dir = Path(cwd) / venv_name
            if (venv_dir / "pyvenv.cfg").is_file():
                _add_prefix_sites(str(venv_dir), verify_nt_abi=True)

    # 4. User site-packages matching exact (major, minor) ABI.
    # Read strictly from the passed ``env`` mapping (never direct ``os.environ``)
    # so custom isolated environments never leak host APPDATA / HOME.
    if os.name == "nt":
        appdata = str(env.get("APPDATA") or "").strip()
        if appdata:
            candidates.append(Path(appdata) / "Python" / f"Python{major}{minor}" / "site-packages")
    else:
        home_env = str(env.get("HOME") or "").strip()
        if home_env:
            home_dir: Path | None = Path(home_env)
        else:
            try:
                home_dir = Path.home()
            except RuntimeError:
                home_dir = None
        if home_dir is not None:
            candidates.append(home_dir / ".local" / "lib" / py_xy / "site-packages")
            if sys.platform == "darwin":
                candidates.append(
                    home_dir
                    / "Library"
                    / "Python"
                    / f"{major}.{minor}"
                    / "lib"
                    / "python"
                    / "site-packages"
                )

    # 5. Non-venv system prefixes AFTER user site-packages (preserving site.py precedence).
    for prefix_str in resolved_system_prefixes:
        _add_prefix_sites(prefix_str)
    if os.name != "nt":
        candidates.extend(
            (
                Path("/usr/local/lib") / py_xy / "dist-packages",
                Path("/usr/local/lib") / py_xy / "site-packages",
                Path("/usr/lib") / py_xy / "dist-packages",
                Path("/usr/lib") / py_xy / "site-packages",
            )
        )
        if os.path.isfile("/usr/bin/python3"):
            sys_py3 = _probe_python_interpreter("/usr/bin/python3")
            if sys_py3 is not None and sys_py3[0] == (major, minor):
                candidates.append(Path("/usr/lib/python3/dist-packages"))

    ro_real = os.path.realpath(str(ro_root)) if ro_root is not None else None
    try:
        self_real_prefix = os.path.realpath(sys.prefix)
        self_real_base = os.path.realpath(sys.base_prefix)
    except OSError:
        self_real_prefix = sys.prefix
        self_real_base = sys.base_prefix
    exclude_self_venv = (not resolved.is_self) and (self_real_prefix != self_real_base)

    discovered: list[str] = []
    seen_real: set[str] = set()
    for cand in candidates:
        try:
            cand_str = str(cand)
            if not os.path.isdir(cand_str):
                continue
            cand_real = os.path.realpath(cand_str)
        except OSError:
            continue
        if cand_real in seen_real:
            continue
        if ro_real is not None and _is_path_within(cand_real, ro_real):
            continue
        if exclude_self_venv and _is_path_within(cand_real, self_real_prefix):
            continue
        seen_real.add(cand_real)
        discovered.append(cand_str)
    return discovered


def _apply_ro_pythonpath(
    env: dict[str, str],
    *,
    resolved: _ResolvedPython,
    cwd: str,
    ro_root: Path | None,
) -> None:
    """Expose exact-ABI read-only user/system site-packages in ``env`` for RO eval."""
    # Always sanitize pre-existing PYTHONPATH segments inside ``ro_root`` first,
    # even when ``extra_dirs`` is empty or host site-packages are opted out.
    ro_real = os.path.realpath(str(ro_root)) if ro_root is not None else None
    existing_raw = str(env.get("PYTHONPATH") or "")
    merged: list[str] = []
    seen_real: set[str] = set()
    for entry in existing_raw.split(os.pathsep):
        cleaned = entry.strip()
        if not cleaned:
            continue
        try:
            entry_real = os.path.realpath(cleaned)
        except OSError:
            continue
        if ro_real is not None and _is_path_within(entry_real, ro_real):
            continue
        if entry_real not in seen_real:
            seen_real.add(entry_real)
            merged.append(cleaned)
    if ro_real is not None and "PYTHONPATH" in env:
        if merged:
            env["PYTHONPATH"] = os.pathsep.join(merged)
        else:
            env.pop("PYTHONPATH", None)

    if _is_no_host_site_packages(env):
        return
    # Ensure inherited PYTHONNOUSERSITE (e.g. from uv/venv launchers) never
    # hides user-site packages installed with `pip install --user`.
    env.pop("PYTHONNOUSERSITE", None)
    if resolved.is_self:
        return

    extra_dirs = _discover_ro_extra_site_packages(resolved, cwd, env, ro_root)
    if not extra_dirs:
        return

    for extra in extra_dirs:
        try:
            extra_real = os.path.realpath(extra)
        except OSError:
            continue
        if extra_real not in seen_real:
            seen_real.add(extra_real)
            merged.append(extra)
    if merged:
        env["PYTHONPATH"] = os.pathsep.join(merged)


_CAPABILITY_PY_MODULES: tuple[str, ...] = (
    "PIL",
    "openpyxl",
    "lxml",
    "numpy",
    "scipy",
    "pandas",
    "fitz",
    "pypdf",
    "pdfplumber",
    "pdf2image",
    "cv2",
    "docx",
    "pptx",
    "nibabel",
    "trimesh",
    "matplotlib",
)

_CAPABILITY_CLI_TOOLS: tuple[str, ...] = (
    "soffice",
    "pdftoppm",
    "pdftotext",
    "pdfinfo",
    "ffmpeg",
    "ffprobe",
    "gs",
    "rsvg-convert",
    "blender",
    "freecadcmd",
)

_CAPABILITY_PROBE_SNIPPET = (
    "import importlib.util, json, sys; "
    "mods = sys.argv[1:]; "
    "out = []; "
    "\nfor m in mods:\n"
    "  try:\n"
    "    if importlib.util.find_spec(m) is not None: out.append(m)\n"
    "  except Exception:\n"
    "    pass\n"
    "print(json.dumps(out))"
)

_RUNTIME_CAP_CACHE_MAX = 32
_RUNTIME_CAP_CACHE_TTL_S = 300.0
_RUNTIME_CAP_LOCK = threading.Lock()
_RUNTIME_CAP_CACHE: OrderedDict[tuple[str, str, str], tuple[float, RuntimeCapabilities]] = (
    OrderedDict()
)


@dataclass(frozen=True)
class RuntimeCapabilities:
    """Cached snapshot of packages and CLI tools available in the target eval env."""

    python_executable: str
    python_installed: tuple[str, ...]
    python_missing: tuple[str, ...]
    cli_available: tuple[str, ...]

    def format_verifier_manifest(self) -> str:
        py_ok = ", ".join(self.python_installed) or "stdlib only"
        py_miss = ", ".join(self.python_missing) or "none"
        cli_ok = ", ".join(self.cli_available) or "none"
        return (
            "Runtime capabilities (ro-eval):\n"
            f"- Python installed: {py_ok} | NOT installed: {py_miss}\n"
            f"- CLI renderers/tools: {cli_ok} | Helpers: RO_SCRATCH_DIR "
            '(pathlib.Path; join with RO_SCRATCH_DIR / "file", never + str), '
            "ro_render_pages(path, dpi=150) (preconfigured for Office/PDF/SVG "
            "rendering; instant preflight cache hit) | Subprocesses: direct argv "
            "list ONLY (never shell=True); if invoking soffice directly, MUST pass "
            "--headless, --outdir str(RO_SCRATCH_DIR), "
            "-env:UserInstallation=(RO_SCRATCH_DIR / 'lo_profile').as_uri(), and "
            "env={**os.environ, 'HOME': str(RO_SCRATCH_DIR / 'lo_home')} (both dirs "
            "pre-created). Write temp files ONLY in RO_SCRATCH_DIR or "
            "tempfile.gettempdir() (never '/tmp/...')."
        )

    def format_kickoff_summary(self) -> str:
        py_ok = ", ".join(self.python_installed) or "stdlib"
        py_miss = ", ".join(self.python_missing) or "none"
        cli_ok = ", ".join(self.cli_available) or "none"
        return f"Runtime env: py={py_ok} | missing={py_miss} | cli={cli_ok}"


def probe_eval_runtime_capabilities(
    cwd: str,
    env: Mapping[str, str] | None = None,
    *,
    bypass_cache: bool = False,
) -> RuntimeCapabilities:
    """Probe the exact Python interpreter and CLI tools available to ``eval``.

    Uses :func:`_resolve_eval_python` so the probe reflects the actual target
    interpreter (workspace venv, ambient system Python, or self) rather than
    assuming ``lop``'s own environment. Cached per ``(executable, real_cwd,
    PATH)`` with a 5-minute TTL so repeated calls cost <0.1 ms; pass
    ``bypass_cache=True`` when mid-episode installs (e.g. ``pip install``)
    must be observed immediately.
    """
    effective_env: Mapping[str, str] = env if env is not None else os.environ
    resolved = _resolve_eval_python(cwd, effective_env)
    real_cwd = os.path.realpath(cwd) if cwd else ""
    path_env = str(effective_env.get("PATH") or os.environ.get("PATH") or "")
    cache_key = (resolved.executable, real_cwd, path_env)
    now = time.monotonic()

    if not bypass_cache:
        with _RUNTIME_CAP_LOCK:
            cached = _RUNTIME_CAP_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < _RUNTIME_CAP_CACHE_TTL_S:
                _RUNTIME_CAP_CACHE.move_to_end(cache_key)
                return cached[1]

    installed_set: set[str] = set()
    if resolved.is_self:
        if bypass_cache:
            importlib.invalidate_caches()
        for mod in _CAPABILITY_PY_MODULES:
            try:
                if importlib.util.find_spec(mod) is not None:
                    installed_set.add(mod)
            except Exception:  # noqa: BLE001 — broken package finder must not break probe
                continue
    else:
        try:
            probe_env = dict(effective_env)
            _apply_ro_pythonpath(probe_env, resolved=resolved, cwd=cwd, ro_root=None)
            proc = subprocess.run(
                [resolved.executable, "-c", _CAPABILITY_PROBE_SNIPPET, *_CAPABILITY_PY_MODULES],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
                env=probe_env,
                cwd=str(cwd) if cwd else None,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                if isinstance(parsed, list):
                    installed_set.update(str(m) for m in parsed if isinstance(m, str))
        except Exception:  # noqa: BLE001 — fail open with empty module list
            pass

    py_installed = tuple(m for m in _CAPABILITY_PY_MODULES if m in installed_set)
    py_missing = tuple(m for m in _CAPABILITY_PY_MODULES if m not in installed_set)
    path_parts = [p for p in path_env.split(os.pathsep) if p] if path_env else []
    seen_parts = set(path_parts)
    if os.name != "nt":
        for extra_dir in _STANDARD_POSIX_BIN_DIRS:
            if extra_dir not in seen_parts and os.path.isdir(extra_dir):
                path_parts.append(extra_dir)
                seen_parts.add(extra_dir)
    probe_path = os.pathsep.join(path_parts) if path_parts else None
    cli_available = tuple(
        tool for tool in _CAPABILITY_CLI_TOOLS if shutil.which(tool, path=probe_path) is not None
    )
    caps = RuntimeCapabilities(
        python_executable=resolved.executable,
        python_installed=py_installed,
        python_missing=py_missing,
        cli_available=cli_available,
    )

    with _RUNTIME_CAP_LOCK:
        _RUNTIME_CAP_CACHE[cache_key] = (now, caps)
        _RUNTIME_CAP_CACHE.move_to_end(cache_key)
        while len(_RUNTIME_CAP_CACHE) > _RUNTIME_CAP_CACHE_MAX:
            _RUNTIME_CAP_CACHE.popitem(last=False)
    return caps


def _record_reset(key: str, reason: str) -> None:
    _LOST_KERNELS[key] = reason
    _LOST_KERNELS.move_to_end(key)
    while len(_LOST_KERNELS) > _MAX_RESET_RECEIPTS:
        _LOST_KERNELS.popitem(last=False)


#: Name of the per-session restart marker inside the session directory. Public
#: because the session copy set has to CLASSIFY it: it travels with the session
#: (``network.sync.COPY_SET_NAMES``), so a moved session's first cell still gets
#: the restart notice instead of silently fresh state — which is why
#: ``tests/unit/network/test_sync_copy_set.py`` pins it against this module.
#: Its presence is the whole signal; the content (``generation``,
#: ``written_at_ms``) exists for debugging, not for logic.
KERNEL_MARKER_NAME = "eval-kernel.json"


def _marker_path(session_dir: str) -> str:
    return os.path.join(session_dir, KERNEL_MARKER_NAME)


def _read_marker(session_dir: str) -> bool:
    """Whether ``session_dir`` holds a readable restart marker."""
    # Best-effort by contract: absent, unreadable, or corrupt (anything that is
    # not a JSON object) reads as "no marker" — the marker can decorate a
    # result, it can never refuse a call or turn a healthy state into an error.
    # A valid object with unknown keys still counts: this file only ever has to
    # answer "did a kernel exist", and forward compatibility matters more than
    # schema policing for a signal that is purely advisory.
    try:
        with open(_marker_path(session_dir), encoding="utf-8") as handle:
            return isinstance(json.load(handle), dict)
    except (OSError, ValueError):
        return False


def _write_marker(session_dir: str, generation: str) -> bool:
    """Best-effort atomic restart-marker write; True when the file was replaced."""
    # Atomic (tmp + ``os.replace``) because a reader — this process or its
    # successor — must never see a half-written file and read "corrupt" where
    # the truth is "a kernel ran". The tmp name carries the pid so two runtimes
    # racing the same session's marker (a successor can start before the
    # predecessor's last write lands; last writer wins, both were real kernels)
    # never interleave inside one file. Returns False instead of raising: a
    # read-only or removed directory must never fail the call whose result is
    # already in hand, and the caller's latch stays open so the next completed
    # exchange retries.
    path = _marker_path(session_dir)
    try:
        atomic_write_text(
            path, json.dumps({"generation": generation, "written_at_ms": int(time.time() * 1000)})
        )
        return True
    except OSError:
        # The writer has already removed its own temp.
        return False


def _readonly_root_digest(readonly_scratch_root: Path | str) -> str:
    ro_root_real = Path(readonly_scratch_root).expanduser().resolve()
    return hashlib.sha256(str(ro_root_real).encode("utf-8")).hexdigest()[:12]


def _readonly_session_key(readonly_scratch_root: Path | str, context: ToolContext | None) -> str:
    """Isolated registry key for one read-only eval kernel."""
    # Scoping by both ``readonly_scratch_root`` digest and ``_session_key`` keeps
    # concurrent read-only children (e.g. parallel verifiers) isolated from each
    # other and from the parent session's read-write ``eval`` kernel.
    return f"ro:{_readonly_root_digest(readonly_scratch_root)}:{_session_key(context)}"


async def close_session_kernel(session_id: str) -> None:
    """Release a retired session's idle interpreter(s) and reset receipt.

    Session disposal first cancels its turn, but an eval may still be unwinding
    (or spawning). Mark that owner for retirement on return rather than killing
    an interpreter under a live protocol exchange. The in-flight call retains
    its normal abort/timeout ownership, and can never repopulate the idle pool.
    Also reaps any read-only kernels (``ro:<digest>:<session_id>``) belonging
    to ``session_id``.
    """
    matching_keys: list[str] = [session_id]
    seen: set[str] = {session_id}
    for store in (_KERNELS, _ACTIVE_KERNELS, _LOST_KERNELS, _SERVED_KERNEL_KEYS):
        for candidate in list(store):
            if candidate in seen:
                continue
            parts = candidate.split(":", 2)
            if len(parts) == 3 and parts[0] == "ro" and parts[2] == session_id:
                seen.add(candidate)
                matching_keys.append(candidate)

    kernels_to_close: list[_Kernel] = []
    for key in matching_keys:
        _LOST_KERNELS.pop(key, None)
        # The process's own history of this key ends here too: if the same process
        # ever serves the key again (a revived session), the marker file must read
        # as "a previous kernel existed" again — its state is gone with this one.
        # The marker FILE itself survives on purpose: a restart's first cell is
        # exactly who needs it (see the module docstring).
        _SERVED_KERNEL_KEYS.discard(key)
        if key in _ACTIVE_KERNELS:
            _CLOSE_ON_RETURN.add(key)
        kernel = _KERNELS.pop(key, None)
        if kernel is not None:
            kernels_to_close.append(kernel)
    for kernel in kernels_to_close:
        await _close_kernel(kernel)


async def close_readonly_kernel(
    readonly_scratch_root: Path | str,
    session_id: str | None = None,
) -> None:
    """Deterministically close read-only eval kernel(s) bound to ``readonly_scratch_root``.

    Callers owning an ephemeral scratch root (e.g. verification children) call
    this in ``finally:`` before deleting ``readonly_scratch_root`` so no worker
    process lingers holding open directory handles or memory.
    """
    prefix = f"ro:{_readonly_root_digest(readonly_scratch_root)}:"
    if session_id is not None:
        target_keys = [f"{prefix}{session_id}"]
    else:
        seen: set[str] = set()
        target_keys = []
        for store in (_KERNELS, _ACTIVE_KERNELS, _LOST_KERNELS, _SERVED_KERNEL_KEYS):
            for candidate in list(store):
                if candidate not in seen and candidate.startswith(prefix):
                    seen.add(candidate)
                    target_keys.append(candidate)

    kernels_to_close: list[_Kernel] = []
    for key in target_keys:
        _LOST_KERNELS.pop(key, None)
        _SERVED_KERNEL_KEYS.discard(key)
        if key in _ACTIVE_KERNELS:
            _CLOSE_ON_RETURN.add(key)
        kernel = _KERNELS.pop(key, None)
        if kernel is not None:
            kernels_to_close.append(kernel)
    for kernel in kernels_to_close:
        await _close_kernel(kernel)


#: References to in-flight reap tasks. A bare task can be garbage-collected
#: before it runs, which would strand the kill half-done — the same reason
#: bash keeps its reader tasks referenced.
_CLOSING: set[asyncio.Task[None]] = set()

#: Live background kernels by job id. These are deliberately NOT in
#: ``_KERNELS``: that registry is the per-SESSION namespace cache with its own
#: LRU and idle reaping, and a background job's kernel is owned by the job, not
#: the session. Tracked anyway so a background worker is never an untracked
#: process — the entry is removed as soon as the kernel is retired, on every
#: path (completion, timeout, cancel, pre-start teardown).
_BACKGROUND_KERNELS: dict[str, asyncio.subprocess.Process] = {}


class _WorkerCrash(Exception):
    """The worker died before answering a request; carries its stderr tail."""

    def __init__(self, stderr: str) -> None:
        super().__init__(stderr.strip() or "worker exited without a response")
        self.stderr = stderr


def _session_key(context: ToolContext | None) -> str:
    """Registry key for one session's kernel."""
    # ``id(context)`` is the documented fallback for hosts that pass no session
    # id — and because the context object is rebuilt every turn, that fallback
    # means a fresh kernel per call. Hosts that want persistence set
    # ``session_id``; the fallback only has to be deterministic within a call.
    if context is None:
        return "no-context"
    return context.session_id or f"ctx-{id(context):x}"


REMOVAL_CWD: ContextVar[tuple[str, str, float] | None] = ContextVar(
    "eval_removal_cwd", default=None
)


def removal_cwd(context: ToolContext | None, *, background: bool) -> tuple[str, str, float] | None:
    """Host-observed cwd and worker generation, never a Python-supplied reply."""
    key = _session_key(context)
    if not background and key in _ACTIVE_KERNELS:
        return None
    idle = None if background else _KERNELS.get(key)
    if idle is None or idle.process.returncode is not None:
        cwd = os.path.realpath(_safe_cwd(context))
        return (cwd, "fresh", 0.0) if os.path.isdir(cwd) else None
    pid = idle.process.pid
    last_used = idle.last_used
    try:
        if sys.platform.startswith("linux"):
            cwd = os.readlink(f"/proc/{pid}/cwd")
        elif sys.platform == "darwin":
            from local_operator.guardrails.provenance import _CWD_INVENTORY_TIMEOUT_S

            info = subprocess.check_output(
                ["/usr/sbin/lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn", "-w"],
                text=True,
                timeout=_CWD_INVENTORY_TIMEOUT_S,
                stderr=subprocess.DEVNULL,
            )
            candidates = [line[1:] for line in info.splitlines() if line.startswith("n")]
            if len(candidates) != 1:
                return None
            cwd = candidates[0]
        else:
            return None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return (cwd, idle.generation, last_used) if os.path.isabs(cwd) and os.path.isdir(cwd) else None


def _session_id_of(context: ToolContext | None) -> str:
    """The context's REAL session id, or ``""`` — never :func:`_session_key`'s
    ``ctx-``/``no-context`` fallback, which names a kernel, not a session."""
    raw = getattr(context, "session_id", "") if context is not None else ""
    return raw if isinstance(raw, str) else ""


def _session_credentials_snapshot(context: ToolContext | None) -> dict[str, str]:
    """Snapshot the session's in-memory credentials for one eval IPC request (S-6)."""
    # Passed ephemerally over stdin to the worker and never persisted to disk.
    store = getattr(context, "variables", None) if context is not None else None
    getter = getattr(store, "credential_env", None)
    if not callable(getter):
        return {}
    try:
        raw = getter()
    except Exception:  # noqa: BLE001 - unreadable store degrades to no overlay
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def _redact_for_context(text: str, context: ToolContext | None) -> str:
    """Defense-in-depth parent redaction via ``context.variables.redact`` (S-6)."""
    if not text:
        return text
    store = getattr(context, "variables", None) if context is not None else None
    redact = getattr(store, "redact", None)
    if not callable(redact):
        return text
    try:
        redacted = redact(text)
    except Exception:  # noqa: BLE001 - never drop output if custom store fails
        return text
    return redacted if isinstance(redacted, str) else text


def _scrub_eval_stream(raw: str, context: ToolContext | None) -> str:
    """Redact, clean terminal ANSI/CR/repeat noise, and re-redact if altered."""
    # Mirrors ``builtin.py``'s bash stream scrubber so ANSI escape sequences,
    # ``\\r`` progress spinners (tqdm, rich, pip), and 4+ consecutive identical
    # lines do not bloat eval tool results, while credentials split across ANSI
    # color codes or adjacent to escape bytes cannot reassemble in plaintext.
    from local_operator.tools.result_normalize import clean_terminal_output

    redacted = _redact_for_context(raw, context)
    cleaned = clean_terminal_output(redacted)
    if cleaned != redacted:
        cleaned = _redact_for_context(cleaned, context)
    return cleaned


def _session_dir_of(context: ToolContext | None) -> str | None:
    """The session directory a live tool context carries, or ``None``."""
    # ``""`` reads as absent rather than as a path — matching
    # ``scratchpad_dir_of``, and duck-typed for the same reason: test doubles
    # are not ToolContexts and a bare attribute access would make them raise.
    raw = getattr(context, "session_dir", None)
    if not isinstance(raw, str) or not raw:
        return None
    return raw


def _kernel_is_managed(context: ToolContext | None) -> bool:
    """Whether this call's kernel is owned by a session runtime."""
    # A declared fact on the context (see
    # ``ToolContext.kernel_managed_by_session``), not a liveness probe: at eval
    # time THIS call is turn work, so every "is the session active" probe
    # answers "yes" for an incident session and a dormant one alike. Duck-typed
    # like ``_session_dir_of``.
    return bool(getattr(context, "kernel_managed_by_session", False))


def _label_id(session_key: str) -> str:
    """8 hex characters identifying a session in the process listing."""
    # Hashed rather than passed through: a session key can be a caller-supplied
    # ``session_id`` string, and argv is world-readable on this host. A stable
    # hex digest identifies the kernel for an operator reading ``ps`` without
    # disclosing anything the key might carry.
    if not session_key:
        return "00000000"
    return hashlib.sha256(session_key.encode("utf-8", "replace")).hexdigest()[:8]


def _create_windows_kill_job(pid: int) -> int:
    """Own ``pid`` with a kill-on-close Windows Job Object."""
    # The worker initially blocks on stdin, so assignment happens before it can
    # execute user code or spawn descendants. Refusing eval startup when this
    # setup fails is safer than advertising a timeout that leaks child processes.
    import ctypes
    from ctypes import wintypes

    class BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimitInformation),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    last_error = getattr(ctypes, "get_last_error")
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(last_error(), "CreateJobObjectW failed")
    try:
        limits = ExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = 0x00002000  # KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise OSError(last_error(), "SetInformationJobObject failed")

        process_handle = kernel32.OpenProcess(
            0x0100 | 0x0001,  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
            False,
            pid,
        )
        if not process_handle:
            raise OSError(last_error(), "OpenProcess failed")
        try:
            if not kernel32.AssignProcessToJobObject(job, process_handle):
                raise OSError(last_error(), "AssignProcessToJobObject failed")
        finally:
            kernel32.CloseHandle(process_handle)
    except BaseException:
        kernel32.CloseHandle(job)
        raise
    return int(job)


def _close_windows_job(job: int) -> None:
    """Terminate the Job tree and close its kill-on-close native handle."""
    import ctypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    last_error = getattr(ctypes, "get_last_error")
    kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateJobObject.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    handle = ctypes.c_void_p(job)
    terminated = bool(kernel32.TerminateJobObject(handle, 1))
    terminate_error = last_error()
    closed = bool(kernel32.CloseHandle(handle))
    close_error = last_error()
    # Either operation is sufficient to terminate the owned tree:
    # TerminateJobObject does it directly; successful CloseHandle triggers the
    # KILL_ON_JOB_CLOSE limit. Both failing means containment was not honored.
    if not terminated and not closed:
        raise OSError(
            terminate_error or close_error,
            "TerminateJobObject and CloseHandle(job) both failed",
        )


async def _taskkill_windows_tree(pid: int) -> bool:
    """Last-resort Windows tree termination if a native Job handle fails."""
    taskkill = os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"),
        "System32",
        "taskkill.exe",
    )
    try:
        killer = await asyncio.create_subprocess_exec(
            taskkill,
            "/PID",
            str(pid),
            "/T",
            "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        return await asyncio.wait_for(killer.wait(), timeout=5.0) == 0
    except (OSError, TimeoutError):
        return False


async def _close_kernel(kernel: _Kernel) -> None:
    """Kill/reap the worker process GROUP, then release its transport."""
    # Evaluated code can spawn descendants. The worker is a process-group leader
    # by construction, so killing only the interpreter would leave those
    # descendants running after a timeout, abort, eviction, or session close.
    process = kernel.process
    killed_group = False
    if kernel.windows_job is not None:
        try:
            _close_windows_job(kernel.windows_job)
            killed_group = True
        except OSError:
            killed_group = await _taskkill_windows_tree(process.pid)
        finally:
            # Never close/reuse a native handle twice, including when close
            # itself reports an error.
            kernel.windows_job = None
    elif hasattr(os, "killpg"):
        try:
            # Attempt this even when the leader has already exited: its
            # descendants keep the original process group alive.
            os.killpg(process.pid, process_signal.SIGKILL)
            killed_group = True
        except (ProcessLookupError, PermissionError):
            pass
    if process.returncode is None and not killed_group:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    try:
        await asyncio.wait_for(process.wait(), timeout=2.0)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=1.0)
    transport = getattr(process, "_transport", None)
    if transport is not None:
        transport.close()
    # R1: release the scrub channel's read end with the kernel. The worker is
    # reaped above, so no more values can arrive; leaving the fd open would
    # leak one descriptor per retired kernel for the parent's lifetime.
    if kernel.scrub_read is not None:
        with contextlib.suppress(OSError):
            os.close(kernel.scrub_read)
        kernel.scrub_read = None
    if kernel.temp_runtime_dir is not None:
        shutil.rmtree(kernel.temp_runtime_dir, ignore_errors=True)
        kernel.temp_runtime_dir = None


def _retire(kernel: _Kernel) -> None:
    """Discard a kernel without blocking the call that outgrew it."""
    # Registry mutations are synchronous (single-threaded loop, no awaits
    # between read and write), so the kill itself must not become an await
    # here — a slow reap during a timeout path would stall the very call being
    # rescued. The await happens in a referenced background task instead.
    task = asyncio.ensure_future(_close_kernel(kernel))
    _CLOSING.add(task)
    task.add_done_callback(_CLOSING.discard)


def _reap_idle(now: float) -> None:
    """Close unused FALLBACK kernels (on access) — never a session-managed one."""
    # A managed kernel's life is its runtime's life, and the runtime's own idle
    # predicate closes it via the dispose hook; this kernel-only clock is blind
    # to everything the runtime is doing, so it must not second-guess it. That
    # distinction is the incident this split exists for: a session busy with
    # turns, subagents and tool calls for 18.7 minutes between cells is not
    # idle, but this clock would read it as such.
    stale = [
        key
        for key, kernel in _KERNELS.items()
        if not kernel.managed and now - kernel.last_used > KERNEL_IDLE_SECONDS
    ]
    for key in stale:
        _retire(_KERNELS.pop(key))
        _record_reset(key, "idle kernel expired")


def _remember(key: str, kernel: _Kernel) -> None:
    """Re-insert a healthy kernel as most-recently-used, evicting past the cap."""
    _KERNELS[key] = kernel
    _KERNELS.move_to_end(key)
    # Busy/background workers already consume the same interpreter budget.
    # Never kill work in flight, but don't retain four more idle interpreters
    # on top of it. Keep this just-used namespace so a concurrent completion
    # cannot immediately invalidate its own successful receipt.
    idle_budget = max(1, MAX_KERNELS - len(_ACTIVE_KERNELS) - len(_BACKGROUND_KERNELS))
    while len(_KERNELS) > idle_budget:
        # Prefer evicting idle read-only kernels (`ro:*`) before any
        # session-managed parent kernel, preserving LRU order within each tier.
        evict_key: str | None = None
        for candidate_key in _KERNELS:
            if candidate_key == key:
                continue
            if candidate_key.startswith("ro:"):
                evict_key = candidate_key
                break
        if evict_key is None:
            for candidate_key in _KERNELS:
                if candidate_key == key:
                    continue
                evict_key = candidate_key
                break
        if evict_key is None:
            break
        evicted = _KERNELS.pop(evict_key)
        _retire(evicted)
        _record_reset(evict_key, "kernel evicted to make room for other active sessions")


def _restore(key: str, kernel: _Kernel, position: int) -> None:
    """Put a READ's kernel back exactly where it was: no promotion, no eviction."""
    # ``_remember`` is the WRITE path's helper, and for a read it is wrong twice
    # over: it moves the entry to the MRU end (so reading chat A's panel decides
    # that chat B is shed next under ``MAX_KERNELS``) and it runs the capacity pass
    # with it. Measured before this existed, with four resident kernels and one of
    # them out on loan: reading the LRU entry evicted a THIRD session and recorded
    # its ``_LOST_KERNELS`` receipt, so the next cell in that chat started on a
    # fresh interpreter because somebody looked at another chat's panel.
    #
    # ``position`` is the index the entry held before the verb popped it. The
    # registry holds at most ``MAX_KERNELS`` idle kernels, so rebuilding the order
    # is a handful of entries — and it is the only way to restore an index, since
    # an ``OrderedDict`` assignment always appends.
    items = list(_KERNELS.items())
    items.insert(min(position, len(items)), (key, kernel))
    _KERNELS.clear()
    _KERNELS.update(items)


async def _spawn(
    cwd: str,
    session_key: str = "",
    scratchpad_dir: str | None = None,
    managed: bool = False,
    session_id: str = "",
    *,
    readonly_scratch_root: Path | str | None = None,
    env_extra: Mapping[str, str] | None = None,
) -> _Kernel:
    """Start a worker with platform-native process-tree ownership."""
    # POSIX uses a new session/process group. Windows assigns the worker to a
    # kill-on-close Job Object before the first request is sent.
    #
    # ``session_key`` only names the worker in the OS process listing (a machine
    # id, never user text — see the argv-is-public note in
    # :mod:`local_operator.procname`), so an operator looking at Activity Monitor
    # can tell WHICH session's eval kernel is burning CPU.
    #
    # ``scratchpad_dir`` is the SESSION's own scratchpad root, passed in rather
    # than read from this process's environment: this function is keyed per
    # ``session_key`` and one process holds several child sessions, so a single
    # process-environment read would hand every kernel whichever session happened
    # to be current. A cell is where a great deal of this fleet's scratch is
    # created (``open('/tmp/…')``, ``tempfile.mkdtemp()``), and a persistent
    # kernel can only read the path if it is exported when the worker STARTS —
    # there is no later injection point.
    #
    # ``managed`` stamps the kernel as owned by a session runtime
    # (``ToolContext.kernel_managed_by_session``): ``_reap_idle`` never closes
    # such a kernel — its life is the runtime's life, and the dispose hook ends
    # it — so the stamp is taken at spawn, where the spawning context's
    # declaration is the one in hand.
    spawn_options: dict[str, Any] = {
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "cwd": cwd,
        # readline's 64 KiB default is smaller than both a valid bridge write
        # request (up to 1 MiB) and the worker's bounded stdout/stderr payload.
        # JSON escaping can expand each character sixfold. This bounded ceiling
        # admits capped legitimate frames while retaining the crash/retirement
        # path for arbitrary fd-1 noise that exceeds the protocol budget.
        "limit": _PROTOCOL_FRAME_LIMIT,
    }
    # Detachment is platform-spelled and lives in ONE place. The branch that
    # used to sit here — `start_new_session=True` on POSIX, `CREATE_NO_WINDOW`
    # on Windows — was the tree's odd one out: `start_new_session` is SILENTLY
    # IGNORED by Windows' ``Popen`` (documented "(POSIX only)"; the parameter
    # there is named ``unused_start_new_session``), so the console detachment
    # this spawn asks for was the one thing the flag did not deliver.
    # ``procstate.detached_popen_kwargs()`` answers for the host: exactly
    # ``start_new_session=True`` on POSIX (so this spawn's setsid, and the
    # group kill in ``_close_kernel`` that depends on it, are unchanged), and
    # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP on Windows (windowless spawn,
    # #5780; DETACHED_PROCESS popped a visible console window on Windows 11).
    spawn_options.update(procstate.detached_popen_kwargs())
    # R1: a dedicated pipe the worker publishes its retrieved-secret values on,
    # so the parent can scrub the worker's REAL fd-2 tail on a crash. The
    # parent owns the read end for the kernel's life; the write end is handed
    # to the worker through the environment (``LOCAL_OPERATOR_EVAL_SCRUB_FD``)
    # and is inheritable only for this one spawn. Setup is best-effort: a
    # platform without ``os.pipe`` semantics leaves the channel absent and the
    # crash path scrubs nothing — the pre-fix behaviour, still safe.
    #
    # The rest of the worker's environment goes through the same
    # ``shell_environment`` policy as the bash tool, because a worker holding a
    # cell's ``os.environ`` is not a smaller exposure than a shell: the model
    # writes the Python, so it can read this environment and hand it to any
    # subprocess the cell spawns. The scrub fd is an injection, not an
    # inheritance — it is this process's own protocol channel, and the worker
    # pops it out of ``os.environ`` as soon as it has resolved it.
    scrub_read: int | None = None
    scrub_write: int | None = None
    ro_root: Path | None = None
    temp_runtime_dir: Path | None = None
    initial_sandbox_mode: str | None = None
    windows_job: int | None = None
    try:
        if readonly_scratch_root is not None:
            # Read-only kernels are never session-managed (no cross-process restart
            # marker writes into session_dir, and preferred for idle eviction).
            managed = False
            ro_root = Path(readonly_scratch_root).expanduser().resolve()
            ro_tmp = ro_root / "tmp"
            ro_mpl = ro_root / "mplconfig"
            ro_cache = ro_root / "cache"
            ro_config = ro_root / "config"
            ro_data = ro_root / "data"
            ro_state = ro_root / "state"
            ro_lo_profile = ro_root / "lo_profile"
            ro_lo_home = ro_root / "lo_home"
            ro_numba = ro_cache / "numba"
            ro_rt = ro_root / "rt"
            # Unix domain sockets (e.g. LibreOffice OSL_PIPE_*) have a strict
            # sun_path limit (104B macOS / 108B Linux). When ro_root/rt exceeds 40B
            # (common on macOS /private/var/folders/... or long TMPDIRs), allocate a
            # short 0o700 runtime dir under /tmp and remove it on kernel teardown.
            if os.name == "posix" and len(str(ro_rt)) > 40:
                short_base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
                try:
                    created_rt = Path(
                        tempfile.mkdtemp(prefix="lo-rt-", dir=str(short_base))
                    ).resolve()
                    with contextlib.suppress(OSError):
                        os.chmod(created_rt, 0o700)
                    ro_rt = created_rt
                    temp_runtime_dir = created_rt
                except OSError:
                    ro_rt = ro_root / "rt"
                    temp_runtime_dir = None
            for subdir in (
                ro_tmp,
                ro_mpl,
                ro_cache,
                ro_config,
                ro_data,
                ro_state,
                ro_lo_profile,
                ro_lo_home,
                ro_numba,
                ro_rt,
            ):
                subdir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(ro_rt, 0o700)
            injections: dict[str, str] = {
                **session_id_env_injection(session_id),
                AGENT_SHELL_ENV: "1",
            }
            if env_extra:
                for k, v in env_extra.items():
                    if (
                        isinstance(k, str)
                        and isinstance(v, str)
                        and k
                        not in {
                            "HOME",
                            "LOCAL_OPERATOR_EVAL_READONLY_ROOT",
                            "LOCAL_OPERATOR_EVAL_READONLY_RT_DIR",
                            "LOCAL_OPERATOR_EVAL_KERNEL_SANDBOX",
                            "DISPLAY",
                            "WAYLAND_DISPLAY",
                            "XAUTHORITY",
                            "DBUS_SESSION_BUS_ADDRESS",
                        }
                    ):
                        injections[k] = v
            # Confine temp/library cache/config/runtime writes inside ro_root without
            # ever overriding HOME (so ~/Desktop and Path.home() keep resolving to
            # the real user workspace). Redirecting XDG_RUNTIME_DIR into ro_rt
            # (short path <= 40B for Unix socket sun_path) and setting
            # GSETTINGS_BACKEND=memory prevent Linux Landlock crashes in dconf/soffice.
            injections["LOCAL_OPERATOR_EVAL_READONLY_ROOT"] = str(ro_root)
            if temp_runtime_dir is not None:
                injections["LOCAL_OPERATOR_EVAL_READONLY_RT_DIR"] = str(temp_runtime_dir)
            injections["LOCAL_OPERATOR_EVAL_KERNEL_SANDBOX"] = ""
            injections["RO_SCRATCH_DIR"] = str(ro_root)
            injections["TMPDIR"] = str(ro_tmp)
            injections["TMP"] = str(ro_tmp)
            injections["TEMP"] = str(ro_tmp)
            injections["MPLCONFIGDIR"] = str(ro_mpl)
            injections["XDG_CACHE_HOME"] = str(ro_cache)
            injections["XDG_CONFIG_HOME"] = str(ro_config)
            injections["XDG_DATA_HOME"] = str(ro_data)
            injections["XDG_STATE_HOME"] = str(ro_state)
            injections["XDG_RUNTIME_DIR"] = str(ro_rt)
            injections["NUMBA_CACHE_DIR"] = str(ro_numba)
            injections["MPLBACKEND"] = "Agg"
            injections["SAL_USE_VCLPLUGIN"] = "svp"
            injections["GSETTINGS_BACKEND"] = "memory"
            injections["OOO_DISABLE_RECOVERY"] = "1"
            injections["LIBREOFFICE_NO_SPLASH"] = "1"
            injections["LOCAL_OPERATOR_SCRATCHPAD"] = str(ro_root)
            injections["PYTHONDONTWRITEBYTECODE"] = "1"
        else:
            injections = {
                # The scratchpad path rides the same three arms as the bash
                # tool's (see ``scratchpad.SCRATCHPAD_PATH_ENV``): set for this
                # session, CLEARED when the name is inherited and this session
                # has none, omitted otherwise. The worker is long-lived and
                # inherits the environment for its whole life, so an inherited
                # path would outlive the session that set it.
                **scratchpad_env_injection(ensure_scratchpad_dir(scratchpad_dir)),
                # Audit attribution for a `lop` the cell runs, on the bash
                # tool's three arms. The worker is per session, so the id is
                # this kernel's own for its whole life.
                **session_id_env_injection(session_id),
                # The bash tool's agent-descent marker, which the worker lacked:
                # a cell's `subprocess.run(["lop", ...])` is as much an agent's
                # call as a bash command, so every `in_agent_shell()` consumer
                # (the exec/interactive refusals, the human-only owner-audit
                # gate of `lop team-bridge holds`) must see it here too
                # (#4251 security review S-1).
                AGENT_SHELL_ENV: "1",
            }
        try:
            scrub_read, scrub_write = os.pipe()
            os.set_inheritable(scrub_write, True)
            # Non-blocking once, at setup, rather than per drain: the drain now
            # runs after every exchange (R9) and a mode change per call is both
            # wasted syscalls and a window where a failure would leave the parent
            # reading a blocking fd inside the response path.
            os.set_blocking(scrub_read, False)
            injections["LOCAL_OPERATOR_EVAL_SCRUB_FD"] = str(scrub_write)
            # ``close_fds=False`` so the worker inherits the scrub-write fd; every
            # other fd the parent holds is already non-inheritable (PEP 446), so
            # this widens inheritance by exactly one fd and no more.
            spawn_options["close_fds"] = False
        except (AttributeError, OSError):
            if scrub_read is not None:
                with contextlib.suppress(OSError):
                    os.close(scrub_read)
                scrub_read = None
            if scrub_write is not None:
                with contextlib.suppress(OSError):
                    os.close(scrub_write)
                scrub_write = None

        # A cell's ``git`` reaches a lent bot's repositories the same way a shell command does.
        # Read once, like the rest of this environment: a worker lent later applies from the next
        # kernel on.
        from local_operator.network.credentials.forge import node_env as forge_node_env

        injections.update(
            await asyncio.to_thread(forge_node_env.session_env, {**os.environ, **injections})
        )
        env = shell_env.child_environment(injections=injections)
        if ro_root is not None:
            # Strip ambient GUI/D-Bus vars completely so GLib/GTK/dconf inside the
            # Landlock read-only worker never tries to reach /run/user or X11.
            for _strip_key in (
                "DISPLAY",
                "WAYLAND_DISPLAY",
                "XAUTHORITY",
                "DBUS_SESSION_BUS_ADDRESS",
            ):
                env.pop(_strip_key, None)
        resolved = await asyncio.to_thread(_resolve_eval_python, cwd, env)
        if ro_root is not None:
            await asyncio.to_thread(
                _apply_ro_pythonpath, env, resolved=resolved, cwd=cwd, ro_root=ro_root
            )
        if resolved.is_self:
            # Brand the worker on BOTH axes, together or not at all: the label is
            # `argv[0]` (what `ps`/`top` show) exactly when `executable=` names the
            # planted branded link, and where no link can be planted the pair is the
            # bare interpreter with the label withheld — a labelled `argv[0]` empties
            # the child's `sys.executable` on Linux, which is far worse than an unnamed
            # row. See `procname.spawn_identity`.
            from local_operator import procname

            argv0, executable = procname.spawn_identity(
                procname.LABEL_EVAL, id=_label_id(session_key)
            )
            # ``SAFE_PATH_FLAG`` even though this worker is the one child that WANTS
            # the cwd importable: this spawn passes ``cwd=`` explicitly, so without
            # the flag a session whose directory is a checkout of this project would
            # load the harness protocol module from that checkout and could speak a
            # different protocol version than the parent. The worker restores its
            # own cwd for USER code after its own imports have resolved — see
            # ``eval_worker._enable_cwd_imports``, which is what keeps
            # ``import my_module`` working in a cell.
            # ``argv0`` above is the process LABEL and replaces only argv[0]; the
            # flag must follow it, since interpreter options are recognised only
            # before ``-m``. Both properties are required on this one spawn.
            spawn_argv = [argv0, SAFE_PATH_FLAG, "-u", "-m", "local_operator.tools.eval_worker"]
            spawn_options["executable"] = executable
        else:
            from local_operator.tools import eval_worker as _eval_worker_mod

            worker_script = os.path.realpath(_eval_worker_mod.__file__)
            lop_pkg_dir = os.path.dirname(os.path.dirname(worker_script))
            # Pass ONLY the ``.../local_operator`` package directory (never
            # ``site-packages/``) so ``_LopOnlyFinder`` resolves ``local_operator.*``
            # without exposing lop's private C-extension ABI to the external Python.
            env["LOCAL_OPERATOR_EVAL_PKG_DIR"] = lop_pkg_dir
            # ``-P`` was introduced in Python 3.11; omit on Python 3.10 where
            # script-path invocation never inserts ``cwd`` at ``sys.path[0]`` and
            # ``_bootstrap_external_lop_finder`` strips ``.../local_operator/tools``.
            flags = [SAFE_PATH_FLAG, "-u"] if resolved.version >= (3, 11) else ["-u"]
            spawn_argv = [resolved.executable, *flags, worker_script]
            spawn_options["executable"] = resolved.executable

        # Layer 2 (macOS Seatbelt): wrap read-only eval workers with
        # ShellWriteConfinement.at(ro_root) so kernel syscalls enforce read-everywhere /
        # write-only-inside-ro_root across Python and any C extension or subprocess.
        # Falls back cleanly to Layer 3 (PEP 578 audit hook) when sandbox-exec is
        # unavailable (e.g. inside a nested sandbox).
        if ro_root is not None and sys.platform == "darwin":
            from local_operator.tools.confinement import (
                SANDBOX_EXEC,
                ShellWriteConfinement,
                shell_sandbox_unavailable_reason_async,
            )

            if await shell_sandbox_unavailable_reason_async() is None:
                ro_confinement = ShellWriteConfinement.at(
                    ro_root,
                    extra_write_roots=(temp_runtime_dir,) if temp_runtime_dir is not None else (),
                )
                if ro_confinement.unavailable_reason() is None:
                    # In the resolved.is_self branch, spawn_argv[0] is a branded
                    # argv0 label when spawn_options["executable"] holds the real
                    # binary path (or spawn_options["executable"] is None when no
                    # branded link was planted, in which case spawn_argv[0] IS the
                    # real binary). Under sandbox-exec, inner_argv[0] MUST be the
                    # real executable path and spawn_options["executable"] MUST be
                    # SANDBOX_EXEC.
                    real_exe = str(spawn_options.get("executable") or spawn_argv[0])
                    inner_argv = [real_exe, *spawn_argv[1:]]
                    wrapped = ro_confinement.wrap(inner_argv)
                    if wrapped is not None:
                        spawn_argv = wrapped
                        spawn_options["executable"] = str(SANDBOX_EXEC)
                        env["LOCAL_OPERATOR_EVAL_KERNEL_SANDBOX"] = "seatbelt"
                        initial_sandbox_mode = "seatbelt"
        if ro_root is not None and initial_sandbox_mode is None:
            initial_sandbox_mode = "audithook_only"
        spawn_options["env"] = env

        # In flight until recorded (QA Q3, PR #3987): see ``spawned.spawning``.
        with guard_spawned.spawning():
            process = await asyncio.create_subprocess_exec(
                *spawn_argv,
                **spawn_options,
            )
            # The kernel's spawning session, for the delete guard's holder attribution
            # (review m1, PR #3987): every session's kernel shares the harness pid.
            guard_spawned.record(process.pid, session_id, process)
        if procstate.is_windows():
            try:
                windows_job = _create_windows_kill_job(process.pid)
            except OSError:
                # No request has been sent, so the worker cannot have descendants.
                # Reap this leader and refuse unsafe eval startup.
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(process.wait(), timeout=2.0)
                transport = getattr(process, "_transport", None)
                if transport is not None:
                    transport.close()
                raise
    except BaseException:
        if scrub_read is not None:
            with contextlib.suppress(OSError):
                os.close(scrub_read)
        if scrub_write is not None:
            with contextlib.suppress(OSError):
                os.close(scrub_write)
        if temp_runtime_dir is not None:
            shutil.rmtree(temp_runtime_dir, ignore_errors=True)
        raise
    # The write end must not stay open in the parent once the child holds it:
    # the crash path drains the pipe to collect the values, and an open parent
    # write end would leave the buffer unbounded rather than drained-once.
    if scrub_write is not None:
        with contextlib.suppress(OSError):
            os.close(scrub_write)
    return _Kernel(
        process,
        windows_job=windows_job,
        scrub_read=scrub_read,
        managed=managed,
        readonly=(ro_root is not None),
        sandbox_mode=initial_sandbox_mode,
        temp_runtime_dir=temp_runtime_dir,
    )


async def _read_crash_stderr(kernel: _Kernel) -> str:
    """Best-effort stderr tail from a worker that stopped answering."""
    # R1: the tail is the worker's REAL fd 2, which the in-worker ``sys.stderr``
    # redirect never touches — user code (``os.write(2, ...)``, or an inherited
    # -stderr subprocess like the guide's own ``curl -v`` with a token in the
    # Authorization header) writes straight past the ledger, and a later crash
    # surfaces it raw. The values to scrub live in the worker's in-process
    # ledger, so the worker publishes each one to this process on the kernel's
    # scrub pipe at the moment of retrieval; the tail is redacted with exactly
    # that set — the SAME source as every other channel, not a second ledger.
    stream = kernel.process.stderr
    if stream is None:
        return ""
    try:
        raw = await asyncio.wait_for(stream.read(), timeout=1.0)
    except (TimeoutError, ConnectionResetError):
        return ""
    text = raw.decode("utf-8", errors="replace")
    values = _drain_scrub_channel(kernel)
    if not values:
        return text
    # Longest first so a value that is a prefix of another cannot leak the
    # longer one's remainder (the runtime ledger's own ordering contract).
    for value in sorted(values, key=len, reverse=True):
        if value:
            text = text.replace(value, "[redacted]")
    return text


def _drain_scrub_channel(kernel: _Kernel) -> list[str]:
    """Drain the scrub pipe into the kernel's set and return it."""
    # The pipe is framed as ``<len>\x00<bytes>\x00`` per value (see the worker's
    # ``_publish_secret_value``). A crashed worker has closed its write end, so
    # draining reads whatever it buffered; a kernel that never retrieved a secret
    # yields ``[]``. A worker spawned without the channel (``scrub_read is
    # None``) drains to ``[]``, which is the safe pre-R1 behaviour.
    #
    # R9: this is called after EVERY exchange, not only on the crash path, so it
    # is incremental — each call consumes what is in the pipe now, and values
    # accumulate on the kernel. Draining is what bounds the worker's publication
    # budget: the worker's write is non-blocking and DROPS a record onto a full
    # pipe, so a pipe left unread turns ordinary secret use into an unscrubbed
    # crash tail (and, before the worker's write was made non-blocking, into a
    # wedged retrieval). A partial trailing record is CARRIED to the next drain
    # rather than dropped, because with routine draining a split record is the
    # normal case rather than a sign of damage.
    fd = kernel.scrub_read
    if fd is None:
        return kernel.scrub_values
    buf = kernel.scrub_partial
    try:
        while True:
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                break
            if not chunk:
                break
            buf += chunk
    except OSError:
        pass
    i = 0
    while i < len(buf):
        sep = buf.find(b"\x00", i)
        if sep < 0:
            break
        try:
            length = int(buf[i:sep])
        except ValueError:
            # Framing damage: the rest of the buffer cannot be parsed against
            # a length that is not a number. Drop it rather than resynchronise
            # onto bytes that could split one value into scrub-resistant
            # fragments; values already recovered stay valid.
            i = len(buf)
            break
        end = sep + 1 + length
        if end + 1 > len(buf):
            break
        kernel.scrub_values.append(buf[sep + 1 : end].decode("utf-8", errors="replace"))
        i = end + 1  # skip the trailing NUL
    kernel.scrub_partial = buf[i:]
    return kernel.scrub_values


def _handle_secret_op_sync(secret_req: dict[str, Any]) -> dict[str, Any]:
    """Execute one encrypted-store lookup for an external Python worker lacking cryptography."""
    op = secret_req.get("op")
    name = secret_req.get("name")
    try:
        from local_operator.secrets.runtime import secrets as store_secrets

        if op == "keys":
            return {"ok": True, "keys": list(store_secrets.keys())}
        if op == "contains":
            if not isinstance(name, str):
                return {"ok": True, "found": False}
            return {"ok": True, "found": name in store_secrets}
        if op == "get":
            if not isinstance(name, str):
                return {"ok": True, "found": False}
            try:
                val = store_secrets[name]
            except KeyError:
                return {"ok": True, "found": False}
            return {"ok": True, "found": True, "value": str(val)}
        return {"ok": False, "error_type": "ValueError", "error": f"unsupported secret op: {op!r}"}
    except Exception as exc:  # noqa: BLE001 — surface store errors cleanly to worker
        return {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}


async def _exchange(
    kernel: _Kernel,
    request: dict[str, Any],
    request_id: str,
    on_stream: Callable[[str, str], None] | None = None,
    dispatch_tool: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Send one request line, await its response line by id."""
    # Lines that are not this request's response are skipped, not fatal: user
    # code can write to fd 1 directly (the worker only intercepts the
    # ``sys.stdout`` OBJECT), and a protocol that dies on stray bytes would
    # lose a healthy kernel over noise. EOF before a response is a crash.
    #
    # ``on_stream`` receives intermediate ``stream`` frames (channel, text) when
    # the request asked for them. They are progress only: the response still
    # carries the complete captured streams, so this callback never has to be
    # reconciled with the final result.
    stdin = kernel.process.stdin
    assert stdin is not None  # piped at spawn
    try:
        stdin.write((json.dumps(request) + "\n").encode())
        await stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        raise _WorkerCrash(await _read_crash_stderr(kernel)) from None

    stdout = kernel.process.stdout
    assert stdout is not None  # piped at spawn
    while True:
        try:
            line = await stdout.readline()
        except (ValueError, asyncio.LimitOverrunError, OSError) as exc:
            # ``readline`` raises ValueError when untrusted fd-1 output exceeds
            # StreamReader's line limit. Turn every protocol read failure into
            # the crash path so the popped kernel is killed rather than lost
            # outside the registry.
            raise _WorkerCrash(f"eval protocol stream failed: {type(exc).__name__}: {exc}") from exc
        if not line:
            raise _WorkerCrash(await _read_crash_stderr(kernel))
        try:
            response = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(response, dict) or response.get("id") != request_id:
            continue
        secret_req = response.get("secret_op")
        if isinstance(secret_req, dict):
            secret_result = await asyncio.to_thread(_handle_secret_op_sync, secret_req)
            if (
                secret_req.get("op") == "get"
                and secret_result.get("ok")
                and secret_result.get("found")
            ):
                raw_val = secret_result.get("value")
                if isinstance(raw_val, str) and raw_val and raw_val not in kernel.scrub_values:
                    kernel.scrub_values.append(raw_val)
            wire = json.dumps(
                {
                    "id": request_id,
                    "call_id": secret_req.get("call_id"),
                    "secret_result": secret_result,
                }
            )
            try:
                stdin.write((wire + "\n").encode())
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise _WorkerCrash(await _read_crash_stderr(kernel)) from exc
            continue
        call = response.get("tool_call")
        if isinstance(call, dict):
            # The worker is only a framing transport. Every actual tool call
            # must cross the owning loop's validation/approval/event path.
            # The callback is supplied per exchange, never saved in a kernel
            # where a later turn could inherit stale credentials or approval.
            name, arguments = call.get("name"), call.get("arguments")
            bridge_call_id = str(call.get("call_id") or "")
            bridge_name = str(name or "")

            def bridge_error(message: str) -> dict[str, Any]:
                return _error(bridge_call_id, bridge_name, message).model_dump(mode="json")

            if dispatch_tool is None:
                tool_result = bridge_error("tool() is unavailable in this eval context")
            elif not isinstance(name, str) or not isinstance(arguments, dict):
                tool_result = bridge_error("invalid tool() request")
            else:
                try:
                    tool_result = await dispatch_tool(name, arguments)
                except Exception as exc:
                    tool_result = bridge_error(f"tool call failed: {type(exc).__name__}: {exc}")
            wire = json.dumps(
                {"id": request_id, "call_id": call.get("call_id"), "tool_result": tool_result}
            )
            # ToolResult text is normally already bounded by the harness. A
            # custom host callback must not balloon the worker protocol either.
            if len(wire.encode("utf-8")) > 1024 * 1024:
                # Execution has already happened. Replacing a successful write
                # with an error invites a duplicate mutation on retry. Return a
                # bounded execution receipt with the ORIGINAL outcome instead.
                preview = "\n".join(
                    str(block.get("text", ""))[:4096]
                    for block in tool_result.get("content", [])[:4]
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                receipt = ToolResult(
                    tool_call_id=str(tool_result.get("tool_call_id", bridge_call_id))[:256],
                    tool_name=bridge_name[:256],
                    is_error=bool(tool_result.get("is_error", False)),
                    content=[
                        TextContent(
                            text=(
                                preview
                                + "\n[Response truncated at the eval bridge. The tool already "
                                "executed; is_error preserves its outcome. "
                                "Do not repeat a mutation "
                                "to recover output. Use a bounded read to inspect its result.]"
                            )
                        )
                    ],
                    details={"bridge_truncated": True, "executed": True},
                )
                wire = json.dumps(
                    {
                        "id": request_id,
                        "call_id": call.get("call_id"),
                        "tool_result": receipt.model_dump(mode="json"),
                    }
                )
            stdin.write((wire + "\n").encode())
            await stdin.drain()
            continue
        channel = response.get("stream")
        if channel:
            # A progress frame, not the answer: publish it and keep reading.
            # R9: drain here too. A long-running cell that retrieves inside a
            # loop while streaming would otherwise fill the pipe without ever
            # reaching the per-response drain below, which is exactly the
            # cumulative-budget shape this fix exists to remove.
            _drain_scrub_channel(kernel)
            if on_stream is not None:
                with contextlib.suppress(Exception):
                    on_stream(str(channel), str(response.get("text") or ""))
            continue
        # R9: the pipe is drained on the healthy path, before returning. The
        # worker publishes from inside `register`, which runs BEFORE the value
        # reaches the cell, so an undrained pipe costs the crash-tail scrub
        # (records are dropped) rather than merely delaying it.
        _drain_scrub_channel(kernel)
        return response


async def _run_in_background(
    tool_call_id: str,
    params: EvalParams,
    context: ToolContext | None,
) -> ToolResult:
    """Run ``code`` as a background job in a kernel of its own."""
    # A DEDICATED kernel rather than the session's, for the same reason the tool
    # is ``exclusive`` in the first place: the namespace is state, and a job that
    # keeps mutating it for the next half hour would interleave with every
    # foreground call the model makes meanwhile. Isolation is the honest trade —
    # the background run cannot see session variables, and the tool description
    # says so, which is far better than a shared namespace that silently
    # corrupts. The kernel is never registered in ``_KERNELS``: it belongs to the
    # job, and it is killed when the job settles, times out, or is cancelled.
    jobs = context.jobs if context is not None else None
    if jobs is None:
        return _error(
            tool_call_id,
            "eval",
            "background=true needs a job manager, which this session has not "
            "attached; re-run without background.",
        )
    try:
        kernel = await _spawn(
            _safe_cwd(context),
            _session_key(context),
            scratchpad_dir_of(context),
            session_id=_session_id_of(context),
        )
    except OSError as exc:
        return _error(tool_call_id, "eval", f"failed to start Python kernel: {exc}")

    code = params.code
    timeout = params.timeout
    from local_operator.guardrails.removals import CURRENT_SETTLEMENT

    removal = CURRENT_SETTLEMENT.get()

    async def _runner(job_id: str, job_signal: Any, report_progress: Any) -> str:
        appender = getattr(jobs, "append_output", None)

        def _publish(channel: str, text: str) -> None:
            safe_text = _redact_for_context(text, context)
            if appender is not None:
                appender(job_id, safe_text)
            line = safe_text.strip().splitlines()
            if line:
                report_progress(line[-1][:200])

        request_id = uuid.uuid4().hex
        # ``background`` only words the worker's refusal of ``tool()``: this
        # request carries no ``tool_bridge`` either way.
        bg_request: dict[str, Any] = {
            "id": request_id,
            "code": code,
            "stream": True,
            "background": True,
        }
        session_creds = _session_credentials_snapshot(context)
        if session_creds:
            bg_request["session_credentials"] = session_creds
        exchange = asyncio.create_task(
            _exchange(
                kernel,
                bg_request,
                request_id,
                _publish,
            )
        )
        abort_waiter = asyncio.create_task(job_signal.wait()) if job_signal is not None else None
        waiters: list[asyncio.Task[Any]] = [exchange]
        if abort_waiter is not None:
            waiters.append(abort_waiter)
        try:
            done, _pending = await asyncio.wait(
                waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if exchange in done:
                try:
                    response = exchange.result()
                except _WorkerCrash as exc:
                    # Scrub BEFORE slicing so a secret straddling the 2000-char
                    # boundary cannot leak its trailing half (S-1 / S-6).
                    redacted = _redact_for_context(exc.stderr, context)
                    tail = redacted[-_CRASH_STDERR_TAIL_CHARS:].strip() or "(no stderr)"
                    return f"Python kernel crashed.\n--- stderr (tail) ---\n{tail}"
                # Off the loop: _background_summary runs spill_truncate, whose
                # store-eviction sweep is O(entries) synchronous disk I/O (see
                # _render). This runner coroutine is scheduled on the render
                # loop, so an inline sweep would freeze the TUI exactly as the
                # foreground path did.
                return await asyncio.to_thread(_background_summary, response, context)
            if abort_waiter is not None and abort_waiter in done:
                return "CANCELLED: background kernel killed mid-run"
            return f"TIMEOUT after {timeout}s: background kernel killed mid-run"
        finally:
            # The kernel is this job's alone; it dies with the job on every
            # path, including cancellation, so a killed job cannot leave an
            # interpreter (and whatever it spawned) running untracked.
            for task in (exchange, abort_waiter):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
            _forget_kernel()
            if removal is None:
                _retire(kernel)
            else:
                try:
                    await _close_kernel(kernel)
                finally:
                    removal.finish()

    # Filled in once ``register`` returns the id; the runner and the teardown
    # hook both need it to drop their tracking entry.
    job_slot: dict[str, str | None] = {"id": None}

    def _forget_kernel() -> None:
        job_id = job_slot["id"]
        if job_id is not None:
            _BACKGROUND_KERNELS.pop(job_id, None)

    def _kill_unstarted_kernel() -> None:
        """Teardown for a cancel that lands before the runner is ever entered."""
        # The kernel is spawned above, BEFORE ``register``, so between those two
        # points it is owned by nothing the manager can see. ``register`` only
        # schedules the runner, so a cancel in that same event-loop turn would
        # settle the row without the runner's ``finally`` ever running and leave
        # this interpreter alive, reparented to init. The manager drops this the
        # moment the runner starts, so the kernel is never killed twice.
        _forget_kernel()
        _retire(kernel)

    try:
        job_id = cast(Any, jobs).register(
            # ``"bash"``, not a new ``"eval"`` literal, and that is
            # load-bearing: ``session`` only auto-delivers jobs whose type is
            # in ``("task", "bash")``, so a third literal would silently strip
            # background evals of the completion message that is the whole
            # point of running them detached. ``JobType`` would have to gain
            # the member and every reader branch on it before this can change;
            # the label carries the distinction meanwhile.
            "bash",
            f"eval: {code.strip().splitlines()[0][:60] if code.strip() else 'code'}",
            _runner,
            # Unowned ON PURPOSE — see the matching note in bash's
            # ``_detach_to_job``. A ``registrant_id`` without a registered
            # delivery sink (nothing calls ``register_delivery_sink``)
            # dead-letters the completion instead of scoping it, so a
            # subagent would never be told its own background job had
            # finished.
            registrant_id=None,
            on_cancel=_kill_unstarted_kernel,
        )
    except Exception:  # noqa: BLE001 — no slot for the job: kill, don't leak
        _retire(kernel)
        raise
    if removal is not None:
        removal.deferred = True
    job_slot["id"] = job_id
    _BACKGROUND_KERNELS[job_id] = kernel.process
    return _text(
        tool_call_id,
        "eval",
        f"started in the background as job {job_id} (use jobs op='peek' for new "
        f"output, op='cancel' to stop it); its result auto-delivers when it "
        f"finishes.\nNOTE: a background run uses its own kernel, so it does not "
        f"share the session namespace.",
        details={"job_id": job_id, "backgrounded": True},
    )


def _background_summary(response: dict[str, Any], context: ToolContext | None) -> str:
    """Render a finished background run the way the foreground result reads."""
    # Passed through ``spill_truncate`` like every other eval and bash result:
    # the worker caps each stream at 1 MB, and a job that produced that much
    # would otherwise store it whole in ``result_text`` and hand all of it to the
    # model when the completion auto-delivers. The full text stays reachable
    # through the spill handle, which is the same bargain the foreground path
    # already makes.
    stdout = _scrub_eval_stream(str(response.get("stdout") or ""), context)
    stderr = _scrub_eval_stream(str(response.get("stderr") or ""), context)
    raw_error = response.get("error")
    error = _redact_for_context(str(raw_error), context) if raw_error else None
    raw_result = response.get("result")
    result = _redact_for_context(str(raw_result), context) if raw_result is not None else None
    parts: list[str] = []
    if error:
        parts.append(str(error))
    elif result is not None:
        parts.append(f"result: {result}")
    parts.append(f"--- stdout ---\n{stdout if stdout else '(empty)'}")
    parts.append(f"--- stderr ---\n{stderr if stderr else '(empty)'}")
    text, _spill_details = spill_truncate(
        "\n".join(parts), "eval", context, EVAL_OUTPUT_LIMIT_CHARS
    )
    return text


def _lost_state_error(
    tool_call_id: str, reason: str, *, details: dict[str, Any] | None = None
) -> ToolResult:
    """The honest result for every path that had to kill the kernel."""
    # The model must not believe the namespace survived: the next call's
    # ``NameError`` would otherwise read as a tool bug rather than the
    # documented consequence, and the model would start avoiding the tool.
    #
    # ``details`` rides through to the result for the same reason every other
    # ``_error`` caller's does: the abort arms MARK the result ``aborted`` (see
    # ``FAULT_ABORTED``), while the crash and timeout arms leave it unmarked.
    return _error(
        tool_call_id,
        "eval",
        f"{reason}\nALL session state (variables, imports) was lost — "
        "the kernel restarts fresh on the next call.",
        details=details,
    )


@_guard("eval")
async def execute_eval(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Callable[[AgentToolUpdate], None] | None = None,
    context: ToolContext | None = None,
) -> ToolResult:
    """Run Python code in the session's persistent kernel."""
    try:
        params = EvalParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, "eval", exc)
    if not params.code.strip():
        return _error(tool_call_id, "eval", "code must be a non-empty string")

    # A confined session refuses the Python kernel: the worker is a general
    # execution environment on this host (arbitrary imports, arbitrary child
    # spawns), and this boundary does not cover it. Jailing the worker itself
    # -- extending the profile with the interpreter and the package root -- is
    # a named follow-up; until then, refusal is the honest answer (see
    # ``tools.confinement``).
    confinement = confinement_of(context)
    if confinement is not None:
        return _error(
            tool_call_id,
            "eval",
            "refused: this session is confined to "
            f"{confinement.root}; the Python kernel is a general execution "
            "environment this boundary does not cover",
        )

    # Pre-aborted signal: never spawn (or disturb a resident kernel) for a
    # call there is no intention to run. MARKED `aborted`, not merely
    # error-shaped: a marked abort settles as ``interrupted`` on the
    # frontends and stays out of the ledger's execution-fault rate, where the
    # user's own stop would otherwise count as a tool failure.
    if signal is not None and signal.aborted:
        return _error(
            tool_call_id,
            "eval",
            f"aborted ({signal.reason or 'aborted'}): code not run",
            details={FAULT_KEY: FAULT_ABORTED},
        )

    # Refuse a cell in which a retrieved secret would be PRINTED, before the
    # kernel is disturbed: the eval surface is a different language, so it gets
    # the Python rules of the same table (print/logging/write-then-read, and a
    # trailing expression whose repr IS the result). Scanning before the
    # background branch keeps the two modes in agreement — a background cell is
    # read from the job buffer, which is the same transcript.
    #
    # The same warn/refuse split as `bash` (see the comment there): a verbatim
    # print of a value runs where the redaction chain is live — the worker
    # scrubs every registered value from stdout, stderr, the result repr and
    # the peek frames — and gets one steering line (added where the body is
    # assembled, :func:`_eval_secret_steer`). A re-spelled value
    # (`token[::-1]`, `b64encode`) or a shell string stays refused.
    cell = _scan_secret_cell(params.code)
    if cell.refused and (cell.blocking or not secret_redaction_live(context)):
        return _error(
            tool_call_id,
            "eval",
            _secret_sink_refusal(cell, text=params.code, tool_name="eval"),
        )

    if not params.background:
        _reap_idle(time.monotonic())
    if (expected := REMOVAL_CWD.get()) is not None:
        witnessed = await asyncio.to_thread(removal_cwd, context, background=params.background)
        if witnessed != expected:
            from local_operator.guardrails.check import eval_cwd_refusal

            return _error(tool_call_id, "eval", eval_cwd_refusal().text)
        if not params.background:
            # No await before taking the live kernel below: another eval
            # cannot replace it between this generation check and acquisition.
            key = _session_key(context)
            idle = _KERNELS.get(key)
            current = (
                (idle.generation, idle.last_used)
                if (idle and idle.process.returncode is None)
                else ("fresh", 0.0)
            )
            if current != expected[1:] or key in _ACTIVE_KERNELS:
                from local_operator.guardrails.check import eval_cwd_refusal

                return _error(tool_call_id, "eval", eval_cwd_refusal().text)
    if params.background:
        return await _run_in_background(tool_call_id, params, context)

    key = _session_key(context)
    idle = _KERNELS.get(key)
    if idle is not None and idle.process.returncode is not None:
        # OS-killed interpreters lose the same namespace as LRU/TTL eviction;
        # the receipt recorded here becomes the notice on the running call.
        _KERNELS.pop(key)
        _retire(idle)
        _record_reset(key, "idle Python kernel exited")

    if key in _ACTIVE_KERNELS:
        return _error(
            tool_call_id,
            "eval",
            "Session kernel is busy; wait for the current eval call to finish.",
        )

    # Only a call that will actually RUN consumes the receipt: the busy check
    # above and a spawn failure below must not swallow the notice a later
    # running call owes the model (validation/secret-scan/pre-abort refusals
    # never reach here at all).
    receipt = _LOST_KERNELS.pop(key, None)
    reset = receipt
    _ACTIVE_KERNELS.add(key)

    session_dir = _session_dir_of(context)
    kernel = _KERNELS.pop(key, None)
    if kernel is None:
        if reset is None and session_dir is not None and key not in _SERVED_KERNEL_KEYS:
            # A fresh process has an empty receipt ledger, so the restart it
            # just went through cannot be announced from memory; the marker
            # file can. Read only for a key this process never served — see
            # the _SERVED_KERNEL_KEYS comment for why that guard is
            # load-bearing rather than an optimisation.
            if _read_marker(session_dir):
                reset = "the session runtime restarted"
        try:
            kernel = await _spawn(
                _safe_cwd(context),
                key,
                scratchpad_dir_of(context),
                managed=_kernel_is_managed(context),
                session_id=_session_id_of(context),
            )
        except OSError as exc:
            _ACTIVE_KERNELS.discard(key)
            _CLOSE_ON_RETURN.discard(key)
            if receipt is not None:
                # This call never ran, so the notice it would have carried is
                # still owed to the next one.
                _record_reset(key, receipt)
            return _error(tool_call_id, "eval", f"failed to start Python kernel: {exc}")
        except BaseException:
            _ACTIVE_KERNELS.discard(key)
            _CLOSE_ON_RETURN.discard(key)
            if receipt is not None:
                # Same contract as the OSError branch above: an abort or
                # cancellation landing during spawn also means this call never
                # ran, so the notice it consumed is still owed to the next one
                # (review round 1, R1-3).
                _record_reset(key, receipt)
            raise
        if session_dir is not None:
            _SERVED_KERNEL_KEYS.add(key)
    kernel.last_used = time.monotonic()

    request_id = uuid.uuid4().hex
    dispatch = context.dispatch_tool if context is not None else None
    fg_request: dict[str, Any] = {
        "id": request_id,
        "code": params.code,
        "tool_bridge": callable(dispatch),
    }
    session_creds = _session_credentials_snapshot(context)
    if session_creds:
        fg_request["session_credentials"] = session_creds
    exchange = asyncio.create_task(
        _exchange(
            kernel,
            fg_request,
            request_id,
            dispatch_tool=dispatch,
        )
    )
    abort_waiter = asyncio.create_task(signal.wait()) if signal is not None else None

    response: dict[str, Any] | None = None
    crash: _WorkerCrash | None = None
    timed_out = False
    aborted = False
    externally_cancelled = False
    try:
        waiters: list[asyncio.Task[Any]] = [exchange]
        if abort_waiter is not None:
            waiters.append(abort_waiter)
        # FIRST_COMPLETED is load-bearing, not a micro-optimisation. asyncio.wait
        # defaults to ALL_COMPLETED, and ``abort_waiter`` only completes if the
        # session is aborted — so with a signal attached (which is every real
        # call: the loop hands one to every tool) the default made this await
        # block for the WHOLE ``timeout`` even after the kernel had already
        # answered. The response was still correct, so the bug was invisible in
        # the output and visible only as wall clock: a call whose code raised a
        # NameError in microseconds sat for the full 300s the caller allowed.
        # That also inverted the parameter's contract — ``timeout`` is a MAX, and
        # raising it must never make a fast call slower.
        done, _pending = await asyncio.wait(
            waiters, timeout=params.timeout, return_when=asyncio.FIRST_COMPLETED
        )
        if exchange in done:
            try:
                response = exchange.result()
            except _WorkerCrash as exc:
                crash = exc
            except Exception as exc:  # noqa: BLE001 - protocol failures retire state
                crash = _WorkerCrash(f"eval protocol exchange failed: {type(exc).__name__}: {exc}")
        elif abort_waiter is not None and abort_waiter in done:
            aborted = True
        else:
            timed_out = True
    except asyncio.CancelledError:
        externally_cancelled = True
        raise
    finally:
        if response is None:
            exchange.cancel()
            with contextlib.suppress(BaseException):
                await exchange
        if abort_waiter is not None and not abort_waiter.done():
            abort_waiter.cancel()
            with contextlib.suppress(BaseException):
                await abort_waiter
        if externally_cancelled:
            _retire(kernel)
        # No await between releasing active ownership and either retirement or
        # _remember below; disposal cannot miss a kernel in a transition gap.
        dispose_requested = key in _CLOSE_ON_RETURN
        _CLOSE_ON_RETURN.discard(key)
        _ACTIVE_KERNELS.discard(key)

    if aborted or timed_out:
        # The code may be mid-run inside the kernel: reuse is not an option.
        _retire(kernel)
        if aborted:
            # Marked like the pre-aborted arm above; the receipt text stays the
            # harness's own (case not run / kernel killed mid-run), so nothing
            # about what the MODEL reads changes.
            return _lost_state_error(
                tool_call_id,
                f"aborted ({signal.reason if signal else 'aborted'}): kernel killed mid-run",
                details={FAULT_KEY: FAULT_ABORTED},
            )
        return _lost_state_error(
            tool_call_id,
            f"TIMEOUT after {params.timeout}s: kernel killed mid-run. "
            "For longer disk/data scripts, pass timeout=300 or background=true.",
        )
    if crash is not None:
        _retire(kernel)
        # Scrub BEFORE slicing so a secret straddling the tail boundary is
        # redacted whole rather than leaked half-sliced (S-1 / S-6).
        redacted = _redact_for_context(crash.stderr, context)
        detail = redacted[-_CRASH_STDERR_TAIL_CHARS:].strip() or "(no stderr)"
        return _error(
            tool_call_id,
            "eval",
            "Python kernel crashed while running the code (fatal signal or "
            "os._exit — it cannot be caught in-process).\n"
            f"Session state was lost — the kernel restarts fresh on the next "
            f"call.\n--- stderr (tail) ---\n{detail}",
        )

    # Success: the kernel stays resident for the next call.
    kernel.last_used = time.monotonic()
    if dispose_requested:
        _retire(kernel)
    else:
        _remember(key, kernel)
    if session_dir is not None and not kernel.marker_written:
        # Cross-process restart marker, written off the loop (a filesystem
        # write, however small, has no business in the render path). The latch
        # is set only on SUCCESS so a transient failure retries on the next
        # completed exchange; a permanently unwritable directory just means no
        # marker, which only ever costs a notice nothing can reconstruct.
        kernel.marker_written = await asyncio.to_thread(
            _write_marker, session_dir, kernel.generation
        )
    result = await _render(
        tool_call_id,
        response or {},
        context,
        on_update,
        code=params.code,
        reset=reset,
    )
    details: dict[str, Any] = {
        **(result.details or {}),
        "kernel_generation": kernel.generation,
    }
    if reset is not None:
        # Machine-visible half of the notice (its other half is the first line
        # of ``result.text``). ``code_executed`` is True here BECAUSE the call
        # ran on a fresh kernel — that flag is exactly what distinguishes this
        # shape from the old refusal, where it was False and no code ran.
        details["kernel_reset"] = True
        details["reset_reason"] = reset
        details["code_executed"] = True
    result.details = details
    return result


async def _render(
    tool_call_id: str,
    response: dict[str, Any],
    context: ToolContext | None,
    on_update: Callable[[AgentToolUpdate], None] | None,
    code: str,
    reset: str | None = None,
    *,
    default_image_max_edge: int | None = None,
    output_limit_chars: int | None = None,
    readonly: bool = False,
) -> ToolResult:
    """Build the ToolResult from one worker response."""
    # ``display()`` output goes to the update stream and ``details`` only —
    # updates render in the UI and never enter the message history, and
    # ``details`` is never serialized to providers, so the human sees it and
    # the model does not. Everything the model reads is routed through
    # ``spill_truncate`` for the shared 8 KiB budget with a spill handle.
    #
    # ``reset`` is a retirement reason from this call's kernel: when present it
    # leads the body as a first-line notice (head-biased truncation keeps it),
    # so the model learns that earlier state is gone before it reads anything
    # the fresh code printed as though the old namespace still existed.
    #
    # The ``spill_truncate`` tail is offloaded with ``asyncio.to_thread`` because
    # it runs on the same event loop Textual renders on, and it is not cheap: a
    # result over the 8 KiB spill threshold triggers the spill store's LRU
    # eviction sweep, which stats and reads one sidecar file per stored entry
    # (O(entries), synchronous disk I/O) before writing the new entry. Run inline
    # it froze the render loop — measured at ~84 ms for a 30 KB result and ~0.8-1.2 s
    # for a 900 KB result once the store held ~1.5 k entries — which is the eval
    # freeze the operator reported. Bash offloads the identical oversized-output
    # tail for the same reason; this brings eval in line. Only ``display`` stays on
    # the loop: it is a bounded join published immediately so the human sees it
    # without waiting for the spill/truncate work behind it.
    ok = bool(response.get("ok"))
    # ``stdout`` and ``stderr`` are redacted and terminal-cleaned off the event
    # loop inside ``_build_render_result`` (via ``asyncio.to_thread``) so large
    # ANSI/progress-bar streams and cold regex/module work never stall Textual.
    stdout = str(response.get("stdout") or "")
    stderr = str(response.get("stderr") or "")
    result_repr = response.get("result")
    result_repr = (
        _redact_for_context(str(result_repr), context) if result_repr is not None else None
    )
    # Kept raw and stringified lazily in the error branch of
    # _build_render_result: on the common success path the message is discarded,
    # so building it here would be wasted work on every call (review round 1, m1).
    raw_error = response.get("error")
    error = _redact_for_context(str(raw_error), context) if raw_error is not None else None
    display = [_redact_for_context(str(item), context) for item in response.get("display") or []]
    # The failed ``tool()`` calls this cell made (the worker records them; see
    # ``_tool_failures_notice`` for why their ABSENCE from this result was the
    # incident). Tolerant of the field's absence so an older-generation worker
    # response renders exactly as before.
    raw_failures = response.get("tool_failures")
    tool_failures = [
        {**item, "text": _redact_for_context(str(item.get("text") or ""), context)}
        for item in raw_failures or []
        if isinstance(item, dict)
    ]
    raw_count = response.get("tool_failure_count")
    failure_count = raw_count if isinstance(raw_count, int) else len(tool_failures)
    raw_printed = response.get("tool_failures_printed")
    printed_count = raw_printed if isinstance(raw_printed, int) else 0
    raw_images = response.get("images")
    images = raw_images if isinstance(raw_images, list) else None

    if display and on_update is not None:
        on_update(
            AgentToolUpdate(
                content=[TextContent(text="\n".join(display))],
                details={"tool_name": "eval", "display": True},
            )
        )

    rendered = await asyncio.to_thread(
        _build_render_result,
        tool_call_id,
        ok,
        stdout,
        stderr,
        result_repr,
        error,
        display,
        context,
        code,
        reset,
        tool_failures,
        failure_count,
        printed_count,
        images,
        default_image_max_edge,
        readonly,
        output_limit_chars,
    )
    # Syscall-observed cell writes belong in machine-readable ``details`` ONLY
    # (never in ``text``): the completion ledger uses this authoritative list
    # instead of regexing code strings, at zero prompt-token cost.
    raw_written = response.get("written_files")
    if isinstance(raw_written, list):
        written_files = [p for p in raw_written if isinstance(p, str)][:256]
        rendered.details = {**(rendered.details or {}), "written_files": written_files}
    return rendered


def _stopped_sequence_notice(failures: list[dict[str, Any]]) -> str:
    """The fallback note for ``tool.steps`` failures whose own lines may be cut."""
    # A stopped sequence says what failed in the cell's output, next to the steps
    # that ran, and is left out of ``_tool_failures_notice`` for that reason. That
    # holds only while the output is shown whole. Once it is elided the stop line
    # can be in the gap, and a failure nobody reads is the incident the notice
    # exists for -- so the failed calls are named here instead, with the remedy a
    # SEQUENCE needs (the generic "re-run" would replay the steps that ran).
    lines = [
        "A tool.steps sequence in this cell stopped at a failed call, and this output is "
        "cut, so its own `Stopped at step` line may be missing; the failed calls were:"
    ]
    for failure in failures:
        name = str(failure.get("name") or "tool")
        text = " ".join(str(failure.get("text") or "").split()) or "(no error text)"
        lines.append(f"    - {name}: {text}")
    lines.append(  # i18n: ignore model-facing tool result
        "    (Continue from the failed step; do not re-run the steps before it, they "
        "already ran.)"
    )
    return "\n".join(lines)


def _tool_failures_notice(failures: list[dict[str, Any]], total: int) -> str:
    """The loud note carried by every eval result whose cell failed tool calls."""
    # The incident: thirteen ``sessions`` calls made through ``tool()`` returned
    # ``is_error`` dicts the cell never read, and nothing else carried them — the
    # calling agent could not tell a failed call from a successful empty one.
    # The worker records each failed call per request and this note states the
    # count, the tool names and their error text in the eval result itself, so a
    # failure reaches the agent without the agent inspecting a dict. The dicts
    # are STILL returned to the cell unchanged: code that probes failures keeps
    # working, and an expected failure costs a line of explanation, never a
    # broken pipeline.
    plural = "s" if total != 1 else ""
    lines = [
        f"{total} tool() call{plural} in this cell returned is_error — do not read the "
        "cell's output as success; the failed calls were:"
    ]
    for failure in failures:
        name = str(failure.get("name") or "tool")
        text = " ".join(str(failure.get("text") or "").split()) or "(no error text)"
        lines.append(f"    - {name}: {text}")
    if total > len(failures):
        lines.append(f"    ... and {total - len(failures)} more failed call(s), not listed")
    lines.append(
        "    (tool() reports failures as data so cells may handle them; this note is the "
        "copy that reaches the agent. Fix the arguments and re-run, or catch an "
        "expected failure deliberately.)"
    )
    return "\n".join(lines)


def _compose_eval_contact_sheet(
    tiles: Sequence[tuple[bytes, str, int, int]],
    *,
    max_edge: int = EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE,
    max_pixels: int,
    png_compress_min_bytes: int,
    individual_max_edge: int | None = EVAL_IMAGE_BATCH_DEFAULT_EDGE,
) -> tuple[bytes, str, tuple[int, int]] | None:
    """Compose 3..6 decoded images into one tight labeled contact sheet."""
    # Backwards-compatible wrapper around :func:`local_operator.imaging.compose_contact_sheet`.
    from local_operator.imaging import compose_contact_sheet

    return compose_contact_sheet(
        tiles,
        max_edge=max_edge,
        max_pixels=max_pixels,
        png_compress_min_bytes=png_compress_min_bytes,
        individual_max_edge=individual_max_edge,
    )


def _process_eval_images(
    raw_images: list[Any] | None,
    context: ToolContext | None,
    *,
    tool_call_id: str = "",
    default_max_edge: int | None = None,
) -> tuple[list[ImageContent], list[str]]:
    """Decode, validate, bound, and label inline ``show_image()`` entries off-loop."""
    # Always called inside :func:`_build_render_result` (via ``asyncio.to_thread``)
    # so base64 decoding, Pillow decode/resize, and SHA-256 hashing never run on
    # the Textual render loop. Corrupt, unrecognized, or undecodable entries emit
    # a compact text error line and NEVER produce a broken :class:`ImageContent`
    # block (which would trigger an unrecoverable provider 400).
    #
    # When ``>= EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT`` (2) valid images are queued
    # in one call with no explicit caller ``max_edge`` and no tool-level zoom
    # override, up to ``EVAL_IMAGE_CONTACT_SHEET_MAX_TILES`` (6) images are
    # auto-tiled into ONE labeled 2-column contact sheet (``1568px``) to cut
    # vision-token overhead while preserving individual full-resolution zoom
    # whenever ``max_edge`` is supplied.
    #
    # Every emitted :class:`ImageContent` is stamped with a unified harness-owned
    # :class:`CapturedFrame` (``producer_scope="builtin:eval"``,
    # ``stream_id="show_image"``, ``revision_id=f"{rev_prefix}:{slot_index}"``)
    # so stale-frame pruning retains only the newest ``2`` renders across turns
    # instead of pinning up to 8 distinct slot streams permanently.
    if not raw_images:
        return [], []

    # Lazy imports: ordinary eval cells with zero images pay no media/Pillow load.
    from local_operator.imaging import (
        IMAGE_MAX_EDGE,
        IMAGE_MAX_PIXELS,
        PNG_WIRE_COMPRESS_MIN_BYTES,
        bound_image_for_model,
        maybe_compress_opaque_png_to_jpeg,
    )
    from local_operator.media import sniff_image

    max_allowed_edge = IMAGE_MAX_EDGE
    blocks: list[ImageContent] = []
    lines: list[str] = []

    # Keep CapturedFrame.revision_id strictly within its 256-char schema bound.
    rev_prefix = tool_call_id or "eval"
    if len(rev_prefix) > 250:
        rev_prefix = hashlib.sha256(rev_prefix.encode("utf-8")).hexdigest()

    has_tool_default_edge = (
        isinstance(default_max_edge, int)
        and not isinstance(default_max_edge, bool)
        and default_max_edge > 0
    )

    candidate_items = raw_images[:EVAL_IMAGE_CONTACT_SHEET_MAX_TILES]
    any_explicit_edge = any(
        isinstance(item, dict)
        and isinstance(item.get("max_edge"), int)
        and not isinstance(item.get("max_edge"), bool)
        and int(item["max_edge"]) > 0
        for item in candidate_items
    )
    any_ultra_high_res_edge = any(
        isinstance(item, dict)
        and isinstance(item.get("max_edge"), int)
        and not isinstance(item.get("max_edge"), bool)
        and int(item["max_edge"]) >= EVAL_IMAGE_ULTRA_HIGH_RES_EDGE
        for item in candidate_items
    )
    might_auto_tile = (
        not has_tool_default_edge
        and not any_ultra_high_res_edge
        and len(candidate_items) >= EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT
    )
    selected_items = candidate_items if might_auto_tile else raw_images[:EVAL_IMAGE_MAX_COUNT]

    decoded_entries: list[tuple[int, str, str, bytes, Any, int | None]] = []
    entry_errors: list[tuple[int, str]] = []
    for slot_index, entry in enumerate(selected_items):
        display_index = slot_index + 1
        if not isinstance(entry, dict):
            err_msg = (  # i18n: ignore model-facing tool result
                f"[image {display_index} error: malformed image payload]"
            )
            entry_errors.append((slot_index, err_msg))
            continue

        raw_caption = entry.get("caption")
        caption = (
            _redact_for_context(str(raw_caption), context)
            if isinstance(raw_caption, str) and raw_caption
            else ""
        )
        caption = " ".join(caption.splitlines()).strip()
        label = f"image {display_index}: {caption}" if caption else f"image {display_index}"

        data_b64 = entry.get("data_b64")
        img_path = entry.get("path")
        raw: bytes = b""
        if isinstance(data_b64, str) and data_b64:
            try:
                raw = base64.b64decode(data_b64.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError):
                err_msg = (  # i18n: ignore model-facing tool result
                    f"[{label} error: invalid base64 image data]"
                )
                entry_errors.append((slot_index, err_msg))
                continue
        elif isinstance(img_path, str) and img_path and os.path.isabs(img_path):
            from local_operator.tools.eval_worker import IMAGE_SOURCE_MAX_BYTES

            fd: int | None = None
            try:
                real_img_path = os.path.realpath(img_path)
                # Open non-blocking and inspect the opened fd so a TOCTOU swap
                # to a FIFO/named pipe cannot hang the asyncio event loop.
                open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
                fd = os.open(real_img_path, open_flags)
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    err_msg = (  # i18n: ignore model-facing tool result
                        f"[{label} error: image path is not a regular file]"
                    )
                    entry_errors.append((slot_index, err_msg))
                    continue
                if st.st_size <= 0 or st.st_size > IMAGE_SOURCE_MAX_BYTES:
                    err_msg = (  # i18n: ignore model-facing tool result
                        f"[{label} error: image file size out of bounds ({st.st_size} bytes)]"
                    )
                    entry_errors.append((slot_index, err_msg))
                    continue
                with os.fdopen(fd, "rb") as handle:
                    fd = None
                    raw = handle.read(IMAGE_SOURCE_MAX_BYTES + 1)
                if len(raw) > IMAGE_SOURCE_MAX_BYTES:
                    err_msg = (  # i18n: ignore model-facing tool result
                        f"[{label} error: image file exceeds "
                        f"{IMAGE_SOURCE_MAX_BYTES:,}-byte limit]"
                    )
                    entry_errors.append((slot_index, err_msg))
                    continue
            except OSError as exc:
                err_msg = (  # i18n: ignore model-facing tool result
                    f"[{label} error: cannot read image file ({exc.strerror or exc})]"
                )
                entry_errors.append((slot_index, err_msg))
                continue
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        else:
            err_msg = (  # i18n: ignore model-facing tool result
                f"[{label} error: missing image data]"
            )
            entry_errors.append((slot_index, err_msg))
            continue
        if not raw:
            err_msg = f"[{label} error: empty image data]"  # i18n: ignore model-facing tool result
            entry_errors.append((slot_index, err_msg))
            continue

        info = sniff_image(raw)
        if info is None:
            err_msg = (  # i18n: ignore model-facing tool result
                f"[{label} error: unrecognized or corrupt image bytes ({len(raw)} bytes)]"
            )
            entry_errors.append((slot_index, err_msg))
            continue

        raw_edge = entry.get("max_edge")
        explicit_edge = (
            int(raw_edge)
            if isinstance(raw_edge, int) and not isinstance(raw_edge, bool) and raw_edge > 0
            else None
        )
        decoded_entries.append((slot_index, caption, label, raw, info, explicit_edge))

    def _is_full_frame(info_obj: Any) -> bool:
        w = getattr(info_obj, "width", None) or 0
        h = getattr(info_obj, "height", None) or 0
        return (
            w > 0
            and h > 0
            and min(w, h) >= EVAL_IMAGE_FULL_FRAME_MIN_SHORT_EDGE
            and max(w, h) >= EVAL_IMAGE_FULL_FRAME_MIN_LONG_EDGE
        )

    # Auto-tile >=3 valid images only when no explicit max_edge was supplied,
    # respecting explicit zoom/resolution requests and keeping 2-image before/after
    # comparisons un-tiled to avoid zoom retries.
    can_auto_tile = (
        might_auto_tile
        and len(decoded_entries) >= EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT
        and not any_explicit_edge
    )

    contact_sheet_skipped = False
    if can_auto_tile:
        tiles_input = [
            (raw, caption, info.width or 0, info.height or 0)
            for _slot, caption, _label, raw, info, _edge in decoded_entries
        ]
        composed = _compose_eval_contact_sheet(
            tiles_input,
            max_edge=EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE,
            max_pixels=IMAGE_MAX_PIXELS,
            png_compress_min_bytes=PNG_WIRE_COMPRESS_MIN_BYTES,
            individual_max_edge=EVAL_IMAGE_BATCH_DEFAULT_EDGE,
        )
        if composed is not None:
            lines.extend(msg for _idx, msg in entry_errors)
            sheet_payload, sheet_mime, (sheet_w, sheet_h) = composed
            sheet_hasher = hashlib.sha256()
            for _slot, caption, _label, raw, _info, _edge in decoded_entries:
                sheet_hasher.update(hashlib.sha256(raw).digest())
                sheet_hasher.update(caption.encode("utf-8", "replace"))
            blocks.append(
                ImageContent(
                    data=base64.b64encode(sheet_payload).decode("ascii"),
                    mime_type=sheet_mime,
                    source_sha256=sheet_hasher.hexdigest(),
                    captured_frame=CapturedFrame(
                        producer_scope="builtin:eval",
                        stream_id="show_image",
                        revision_id=f"{rev_prefix}:sheet",
                    ),
                )
            )
            tile_summaries: list[str] = []
            for idx, (_slot, caption, _label, _raw, info, _edge) in enumerate(
                decoded_entries, start=1
            ):
                dims = f"{info.width}x{info.height}" if info.width and info.height else "?"
                cap_part = f" {caption}" if caption else ""
                tile_summaries.append(f"[{idx}]{cap_part} ({dims})")
            lines.append(  # i18n: ignore model-facing tool result
                f"[contact sheet: {len(decoded_entries)} images tiled ({sheet_w}x{sheet_h}, "
                f"{sheet_mime}, {len(sheet_payload)} bytes); call show_image(img, max_edge=1280) "
                f"to zoom any tile: {', '.join(tile_summaries)}]"
            )
            return blocks, lines
        contact_sheet_skipped = True

    # Non-tiled path (1..2 images, explicit max_edge zoom crops, tool-level
    # zoom override, or contact-sheet fallback): emit up to EVAL_IMAGE_MAX_COUNT blocks.
    # When auto-tiling fell back (e.g. pixel-area guard skipped tiling), emit every
    # error line once and attach an explicit omission notice for queued valid images
    # beyond EVAL_IMAGE_MAX_COUNT so visuals are never dropped silently.
    if contact_sheet_skipped:
        lines.extend(msg for _idx, msg in entry_errors)
        individual_entries = decoded_entries[:EVAL_IMAGE_MAX_COUNT]
        omitted_entries = decoded_entries[EVAL_IMAGE_MAX_COUNT:]
    else:
        lines.extend(msg for idx, msg in entry_errors if idx < EVAL_IMAGE_MAX_COUNT)
        individual_entries = [
            entry for entry in decoded_entries if entry[0] < EVAL_IMAGE_MAX_COUNT
        ][:EVAL_IMAGE_MAX_COUNT]
        omitted_entries = []
    is_batch = len(individual_entries) >= 2
    for slot_index, _caption, label, raw, info, explicit_edge in individual_entries:
        if has_tool_default_edge:
            assert default_max_edge is not None
            base_default_edge = max(EVAL_IMAGE_MIN_EDGE, min(default_max_edge, max_allowed_edge))
        else:
            base_default_edge = (
                EVAL_IMAGE_BATCH_DEFAULT_EDGE if is_batch else EVAL_IMAGE_DEFAULT_EDGE
            )
        if explicit_edge is not None:
            effective_explicit = explicit_edge
            if (
                not has_tool_default_edge
                and len(individual_entries) == 2
                and _is_full_frame(info)
                and effective_explicit > EVAL_IMAGE_PAIR_FULL_FRAME_MAX_EDGE
            ):
                effective_explicit = EVAL_IMAGE_PAIR_FULL_FRAME_MAX_EDGE
            clamped_edge = max(EVAL_IMAGE_MIN_EDGE, min(effective_explicit, max_allowed_edge))
        elif (
            info.width is not None
            and info.height is not None
            and info.height > info.width
            and info.height >= 1300
        ):
            # Preserve legibility on tall portrait document renders: 1280px
            # single-image (or tool override), 896px on multi-image batches.
            tall_doc_edge = (
                EVAL_IMAGE_TALL_DOC_EDGE
                if (has_tool_default_edge or not is_batch)
                else EVAL_IMAGE_TALL_DOC_BATCH_EDGE
            )
            clamped_edge = max(base_default_edge, tall_doc_edge)
        else:
            clamped_edge = base_default_edge

        try:
            payload, wire_mime, summary = bound_image_for_model(raw, info, max_edge=clamped_edge)
        except ValueError as exc:
            lines.append(  # i18n: ignore model-facing tool result
                f"[{label} error: cannot decode image ({exc})]"
            )
            continue

        # Apply the same >=64 KiB opaque PNG->JPEG wire compression used by MCP
        # and ``read`` (identical pixel dimensions, >=2x byte reduction, line-art
        # and transparency safe) while keeping source_sha256 on pre-compression raw.
        if wire_mime == "image/png" and len(payload) >= PNG_WIRE_COMPRESS_MIN_BYTES:
            jpeg_bytes = maybe_compress_opaque_png_to_jpeg(payload, max_pixels=IMAGE_MAX_PIXELS)
            if jpeg_bytes is not None:
                payload = jpeg_bytes
                wire_mime = "image/jpeg"
                head, sep, tail = summary.partition("; ")
                parts = head.split(", ")
                if len(parts) == 3 and parts[0] == "image/png":
                    dims = parts[1]
                    new_head = f"image/jpeg, {dims}, {len(jpeg_bytes)} bytes"
                    if tail.startswith("source "):
                        summary = f"{new_head}; {tail}"
                    else:
                        source_dims = (
                            f"{info.width}x{info.height}" if info.width and info.height else dims
                        )
                        source_clause = f"source {source_dims} {info.mime_type}"
                        summary = (
                            f"{new_head}; {source_clause}; {tail}"
                            if sep
                            else f"{new_head}; {source_clause}"
                        )
                else:
                    summary = f"image/jpeg, {len(jpeg_bytes)} bytes; source {info.mime_type}"

        source_sha256 = hashlib.sha256(raw).hexdigest()
        blocks.append(
            ImageContent(
                data=base64.b64encode(payload).decode("ascii"),
                mime_type=wire_mime,
                source_sha256=source_sha256,
                captured_frame=CapturedFrame(
                    producer_scope="builtin:eval",
                    stream_id="show_image",
                    revision_id=f"{rev_prefix}:{slot_index}",
                ),
            )
        )
        lines.append(f"[{label} ({summary})]")

    for _slot_index, _caption, label, _raw, _info, _explicit_edge in omitted_entries:
        lines.append(  # i18n: ignore model-facing tool result
            f"[{label} omitted: exceeded {EVAL_IMAGE_MAX_COUNT}-image individual limit "
            "after contact sheet skipped (no pixel-area reduction); "
            "pass max_edge or call show_image in smaller batches]"
        )

    return blocks, lines


_RO_FAIL_LINE_RE = re.compile(r"^\s*FAIL:\s*\S")
_RO_UNCHECKED_LINE_RE = re.compile(r"^\s*UNCHECKED:\s*\S")
_RO_PASS_LINE_RE = re.compile(r"^\s*PASS:\s*\S")


def _priority_truncate_structured_output(body: str, limit: int) -> str | None:
    """Truncate verbose eval output preserving ``FAIL:``/``UNCHECKED:``/``PASS:``."""
    # Allocates up to 60% of ``limit`` to ``FAIL:`` lines, 20% to ``UNCHECKED:``
    # lines, and the remaining ~20% to leading header, ``PASS:`` lines, and
    # head/tail diagnostic context. Returns ``None`` when ``body`` contains no
    # structured ``FAIL:``/``UNCHECKED:``/``PASS:`` assertions so callers fall
    # back cleanly to standard :func:`spill_truncate`.
    if limit <= 0 or len(body) <= limit:
        return None
    lines = body.splitlines()
    fail_indices: list[int] = []
    unchecked_indices: list[int] = []
    pass_indices: list[int] = []
    for idx, line in enumerate(lines):
        if _RO_FAIL_LINE_RE.match(line):
            fail_indices.append(idx)
        elif _RO_UNCHECKED_LINE_RE.match(line):
            unchecked_indices.append(idx)
        elif _RO_PASS_LINE_RE.match(line):
            pass_indices.append(idx)
    if not fail_indices and not unchecked_indices and not pass_indices:
        return None

    fail_set = set(fail_indices)
    unchecked_set = set(unchecked_indices)
    pass_set = set(pass_indices)
    tagged_set = fail_set | unchecked_set | pass_set

    # Preserve compact leading header lines (result:/image/error banner) up to ~10% of limit.
    header_cap = min(512, max(160, limit // 10))
    header_lines: list[str] = []
    header_indices: set[int] = set()
    header_used = 0
    for idx, line in enumerate(lines):
        if idx in tagged_set:
            break
        add_len = len(line) + (1 if header_lines else 0)
        if header_lines and header_used + add_len > header_cap:
            break
        if not header_lines and add_len > header_cap:
            header_lines.append(line[:header_cap])
            header_indices.add(idx)
            header_used = header_cap
            break
        header_lines.append(line)
        header_indices.add(idx)
        header_used += add_len

    # 60% budget to FAIL: lines (highest priority).
    fail_budget = max(512, int(limit * 0.60))
    kept_fails: list[str] = []
    fail_used = 0
    omitted_fails = 0
    for idx in fail_indices:
        line = lines[idx]
        add_len = len(line) + (1 if kept_fails else 0)
        if kept_fails and fail_used + add_len > fail_budget:
            omitted_fails += 1
            continue
        if not kept_fails and add_len > fail_budget:
            kept_fails.append(line[:fail_budget])
            fail_used = fail_budget
            continue
        kept_fails.append(line)
        fail_used += add_len

    # 20% budget to UNCHECKED: lines (plus any unused FAIL budget if needed).
    unchecked_budget = max(256, int(limit * 0.20))
    kept_unchecked: list[str] = []
    unchecked_used = 0
    omitted_unchecked = 0
    for idx in unchecked_indices:
        line = lines[idx]
        add_len = len(line) + (1 if kept_unchecked else 0)
        if kept_unchecked and unchecked_used + add_len > unchecked_budget:
            omitted_unchecked += 1
            continue
        if not kept_unchecked and add_len > unchecked_budget:
            kept_unchecked.append(line[:unchecked_budget])
            unchecked_used = unchecked_budget
            continue
        kept_unchecked.append(line)
        unchecked_used += add_len

    # Remaining budget (~20%+) split between PASS: lines and diagnostic tail/head.
    marker_reserve = 140
    remaining_for_pass_and_ctx = max(
        0, limit - header_used - fail_used - unchecked_used - marker_reserve
    )
    context_reserve = min(640, remaining_for_pass_and_ctx // 3)
    pass_budget = max(0, remaining_for_pass_and_ctx - context_reserve)
    kept_passes: list[str] = []
    pass_used = 0
    omitted_passes = 0
    for idx in pass_indices:
        line = lines[idx]
        add_len = len(line) + (1 if kept_passes else 0)
        if pass_used + add_len > pass_budget:
            omitted_passes += 1
            continue
        kept_passes.append(line)
        pass_used += add_len

    other_lines = [
        line
        for idx, line in enumerate(lines)
        if idx not in header_indices and idx not in tagged_set
    ]
    base_sections: list[str] = []
    if header_lines:
        base_sections.append("\n".join(header_lines))
    if kept_fails:
        base_sections.append("\n".join(kept_fails))
    if kept_unchecked:
        base_sections.append("\n".join(kept_unchecked))
    if kept_passes:
        base_sections.append("\n".join(kept_passes))
    base_text = "\n".join(base_sections)

    remaining_chars = max(0, limit - len(base_text) - marker_reserve)
    head_ctx: list[str] = []
    tail_ctx: list[str] = []
    if other_lines and remaining_chars > 80:
        half = remaining_chars // 2
        used_head = 0
        head_count = 0
        for line in other_lines:
            add_len = len(line) + (1 if head_ctx else 0)
            if used_head + add_len > half:
                break
            head_ctx.append(line)
            used_head += add_len
            head_count += 1
        used_tail = 0
        for line in reversed(other_lines[head_count:]):
            add_len = len(line) + (1 if tail_ctx else 0)
            if used_tail + add_len > (remaining_chars - used_head):
                break
            tail_ctx.append(line)
            used_tail += add_len
        tail_ctx.reverse()

    omitted_other = max(0, len(other_lines) - len(head_ctx) - len(tail_ctx))
    extra_note_parts: list[str] = []
    if omitted_other:
        extra_note_parts.append(f"{omitted_other} diagnostic lines omitted")
    if omitted_passes:
        extra_note_parts.append(f"{omitted_passes} PASS lines omitted")
    if omitted_unchecked:
        extra_note_parts.append(f"{omitted_unchecked} UNCHECKED lines omitted")
    if omitted_fails:
        extra_note_parts.append(f"{omitted_fails} FAIL lines omitted")
    else:
        extra_note_parts.append(
            "all FAIL/UNCHECKED/PASS lines preserved"
            if (not omitted_passes and not omitted_unchecked)
            else "all FAIL lines preserved"
        )
    marker = f"[... {'; '.join(extra_note_parts)} ...]"

    # Order: header -> FAIL -> UNCHECKED -> PASS -> marker -> diagnostic context,
    # so FAIL and UNCHECKED lines always lead and can never be sliced off.
    out_parts: list[str] = []
    if header_lines:
        out_parts.append("\n".join(header_lines))
    if kept_fails:
        out_parts.append("\n".join(kept_fails))
    if kept_unchecked:
        out_parts.append("\n".join(kept_unchecked))
    if kept_passes:
        out_parts.append("\n".join(kept_passes))
    out_parts.append(marker)
    if head_ctx:
        out_parts.append("\n".join(head_ctx))
    if tail_ctx:
        out_parts.append("\n".join(tail_ctx))
    result = "\n".join(out_parts)
    if len(result) > limit:
        result = result[:limit]
    return result


#: Backward-compatible alias used by read-only verifier paths and unit tests.
_priority_truncate_readonly_output = _priority_truncate_structured_output


def _build_render_result(
    tool_call_id: str,
    ok: bool,
    stdout: str,
    stderr: str,
    result_repr: str | None,
    error: Any,
    display: list[str],
    context: ToolContext | None,
    code: str,
    reset: str | None = None,
    tool_failures: list[dict[str, Any]] | None = None,
    failure_count: int = 0,
    printed_count: int = 0,
    images: list[Any] | None = None,
    default_image_max_edge: int | None = None,
    readonly: bool = False,
    output_limit_chars: int | None = None,
) -> ToolResult:
    """Assemble the ToolResult body off the event loop."""
    # Synchronous by design — ``asyncio.to_thread`` is the only caller (see
    # :func:`_render`). Everything here — stream redaction and terminal cleaning
    # (``_scrub_eval_stream``), inline image decode/bounding (``_process_eval_images``),
    # the ``_bash_output_summary`` join, and the ``spill_truncate`` that may sweep
    # and rewrite the spill store — is CPU/disk work that must not run on the
    # render loop.
    stdout = _scrub_eval_stream(stdout, context)
    stderr = _scrub_eval_stream(stderr, context)
    image_blocks, image_lines = _process_eval_images(
        images,
        context,
        tool_call_id=tool_call_id,
        default_max_edge=default_image_max_edge,
    )
    # FIRST line of the body in BOTH renderings: the model must read that
    # earlier state is gone before any output or error text it could otherwise
    # interpret against a namespace it built three calls ago. Leading the body
    # is also what makes it survive head-biased truncation.
    notice: list[str] = []
    if reset is not None:
        notice.append(
            f"Session state was reset ({reset}) — this call ran on a FRESH kernel. "
            "Variables, imports and functions from earlier calls are gone; "
            "re-create anything this code needed."
        )
    # A failure ``tool.steps`` already printed (its ``<n> <action> FAILED:`` and
    # stop lines are in ``stdout``) is not repeated here: the notice would say
    # it twice and close with "re-run", which for a sequence replays the steps
    # that ran (agent review round 1, F2). Everything else -- a bare ``tool()``
    # error, or a sequence whose lines went to a stream of the cell's own -- is
    # reported exactly as before.
    printed_failures = [item for item in tool_failures or [] if item.get("printed")]
    unprinted_failures = [item for item in tool_failures or [] if not item.get("printed")]
    unprinted_count = max(failure_count - printed_count, 0)
    if unprinted_failures or unprinted_count:
        # Right after the reset notice, still ahead of the cell's own output:
        # head-biased truncation keeps the one statement a failed call must not
        # lose (see ``_tool_failures_notice``).
        notice.append(_tool_failures_notice(unprinted_failures, unprinted_count))
    #: Where the stopped-sequence fallback goes if the body turns out too long
    #: to be shown whole -- the same rank as the notice it stands in for.
    fallback_at = len(notice)
    # The pad audit rides the same head window as the notices above, ranked
    # BELOW the cell's own failures: a failed tool() call is about this cell,
    # while the pad line is state of the pad the cell named (see
    # ``_eval_pad_write_check``). It costs nothing when it does not fire, which
    # is the ordinary cell — the gate is then pure string work.
    pad_line = None if readonly else _eval_pad_write_check(code, context)
    if pad_line:
        notice.append(pad_line)
    secret_line = _eval_secret_steer(code, context)
    if secret_line:
        notice.append(secret_line)

    has_custom_limit = (
        isinstance(output_limit_chars, int)
        and not isinstance(output_limit_chars, bool)
        and output_limit_chars > 0
    )
    ok_output_limit = (
        output_limit_chars
        if has_custom_limit and output_limit_chars is not None
        else EVAL_OUTPUT_LIMIT_CHARS
    )
    err_output_limit = (
        output_limit_chars
        if has_custom_limit and output_limit_chars is not None
        else EVAL_ERROR_OUTPUT_LIMIT_CHARS
    )

    def assemble(lead: list[str]) -> str:
        active_limit = ok_output_limit if ok else err_output_limit
        if printed_failures and len("\n".join(notice + lead)) > active_limit:
            # About to be elided: say the printed failures up front after all.
            notice.insert(fallback_at, _stopped_sequence_notice(printed_failures))
        return "\n".join(notice + lead)

    def _truncate_eval_body(body_text: str, limit: int) -> tuple[str, dict[str, Any] | None]:
        """Truncate ``body_text`` preserving FAIL:/UNCHECKED:/PASS: lines on both eval & ro-eval."""
        if len(body_text) <= limit:
            return body_text, None
        priority_text = _priority_truncate_structured_output(body_text, limit)
        if priority_text is not None:
            if readonly:
                return priority_text, {"truncated": True}
            # On regular eval, still persist the full body to the spill store so
            # priority truncation remains 100% lossless via ``spill://`` handles.
            _spilled, spill_details = spill_truncate(body_text, "eval", context, limit)
            details_out: dict[str, Any] = {**(spill_details or {}), "truncated": True}
            spill_url = details_out.get("spill_url") or details_out.get("spill")
            if isinstance(spill_url, str) and spill_url:
                footer = f"\n[full output: {spill_url}]"
                trimmed = (
                    priority_text[: max(0, limit - len(footer))] + footer
                    if len(priority_text) + len(footer) > limit
                    else priority_text + footer
                )
                return trimmed, details_out
            return priority_text, details_out
        return spill_truncate(body_text, "eval", context, limit)

    # The result leads so head-biased truncation keeps it: it is the one line
    # the call existed to produce. Compact image captions follow immediately so
    # they also survive head-biased truncation of verbose stdout.
    if ok:
        body = assemble(
            ([f"result: {result_repr}"] if result_repr is not None else [])
            + image_lines
            + [_bash_output_summary(stdout, stderr)]
        )
        text, spill_details = _truncate_eval_body(body, ok_output_limit)
        details = spill_details
        if display:
            details = {**(details or {}), "display": display}
        if failure_count:
            details = {**(details or {}), "tool_failures": failure_count}
        if image_blocks:
            details = {**(details or {}), "image_count": len(image_blocks)}
            content: list[Content] = [TextContent(text=text), *image_blocks]
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="eval",
                content=content,
                details=details,
            )
        return _text(tool_call_id, "eval", text, details=details)

    error_text = str(error or "(no error reported)")
    # When queued ``show_image()`` previews exist on a cell exception, preserve
    # the rendered previews instead of discarding them: emit ``is_error=False``
    # (Anthropic ``/v1/messages`` rejects non-text blocks under ``is_error=True``)
    # with an unmistakable banner and ``details["cell_raised"] = True`` so both
    # the model and loop/verifier telemetry know the cell raised after rendering.
    if image_blocks:
        count = len(image_blocks)
        noun = "preview" if count == 1 else "previews"
        banner = (
            f"[Cell raised an error after queuing {count} show_image() {noun} "
            "— preview(s) attached below]"
        )
        body = assemble([banner, error_text, *image_lines, _bash_output_summary(stdout, stderr)])
        text, spill_details = _truncate_eval_body(body, err_output_limit)
        details = {
            **(spill_details or {}),
            "cell_raised": True,
            "image_count": count,
        }
        if display:
            details["display"] = display
        if failure_count:
            details["tool_failures"] = failure_count
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="eval",
            content=[TextContent(text=text), *image_blocks],
            details=details,
            is_error=False,
        )

    body = assemble([error_text, *image_lines, _bash_output_summary(stdout, stderr)])
    text, spill_details = _truncate_eval_body(body, err_output_limit)
    if failure_count:
        spill_details = {**(spill_details or {}), "tool_failures": failure_count}
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name="eval",
        content=[TextContent(text=text)],
        details=spill_details,
        is_error=True,
    )


def _eval_secret_steer(code: str, context: ToolContext | None) -> str | None:
    """The secret-sink steer for a cell that RAN under the warn path, if any."""
    # Re-scanned here rather than threaded through the render call chain: the
    # scan is a pure, cheap function of the cell text, and recomputing it keeps
    # the renderer's signature (shared with the background path) unchanged. It
    # only fires for an advisory result on a live chain — exactly the cells the
    # gate in :func:`execute_eval` let through instead of refusing.
    cell = _scan_secret_cell(code)
    if not cell.advisory or not secret_redaction_live(context):
        return None
    return _secret_sink_steer(cell)


#: How long one code-memory verb waits for its worker. Short on purpose: the verb
#: runs no user code beyond a value's ``repr``, so a worker silent for this long
#: is wedged behind someone else's work — and "busy" is the honest answer, while
#: killing the interpreter to free it would destroy the namespace being read.
_SESSION_VARIABLES_TIMEOUT_S = 5.0


def _variables_refusal(code: str) -> dict[str, Any]:
    """The refusal envelope, from the ONE table that also words it."""
    # Imported here rather than at module scope so ``tools/eval.py`` gains no
    # import edge to ``session``: the verb table imports this module lazily
    # ("one table, two shapes"), and a module-level edge back would make the two
    # packages mutually dependent depending on which one is imported first.
    from local_operator.session.variable_ops import refusal_for

    return refusal_for(code)


async def complete_session_variables(
    session_id: str,
    action: str,
    key: str = "",
    value: str = "",
    value_type: str = "",
) -> dict[str, Any]:
    """Run one code-memory verb against ``session_id``'s LIVE eval kernel.

    The desktop canvas's "Code memory" panel renders this: there is no stored
    form of a session's variables, only whatever the interpreter in
    ``_KERNELS`` currently holds. The session key is the canonical 12-hex
    session id (``ToolContext.session_id`` ← ``Session._session_id`` ← the
    transcript directory name), which is what the desktop route addresses —
    the legacy ``/v1/agents/{id}/execution-variables`` route is keyed by
    agent-directory UUIDs and could never resolve one.

    Owns the kernel for the duration exactly as ``execute_eval`` does, and the
    rules are load-bearing rather than incidental:

    * a cell in flight means the interpreter is BUSY — never write a second
      request into a pipe another exchange is reading;
    * no kernel means ABSENT and this function NEVER SPAWNS: ``_spawn`` needs a
      turn's ``ToolContext``, and reviving a namespace ``_LOST_KERNELS`` has
      already reported lost would answer with a fresh empty interpreter that the
      panel would render as this chat's memory;
    * ``last_used`` moves only for a write, and so does the registry
      POSITION — a READ must not extend the interpreter's lease or promote it,
      or looking at the panel would keep an idle kernel alive indefinitely and
      would decide which OTHER session's interpreter is shed next;
    * a timeout answers BUSY and LEAVES THE KERNEL RESIDENT. Retiring it here
      would silently destroy user state to satisfy a five-second deadline, and
      ``_exchange`` skips responses whose id does not match, so a late answer is
      harmless. The corollary is worth knowing before trusting a refusal: a
      WRITE that timed out may still have been applied by the worker, so the
      refusal means "not confirmed", and the next read is the authority;
    * ``_LOST_KERNELS`` is deliberately not consumed: this verb reports what the
      interpreter holds, and the first *cell* after a reset is where that reset
      is reported — as the first line of a cell that RUNS, never a refusal (see
      ``execute_eval``).

    Returns the frozen envelope: ``{ok, state: observed|busy, kernel, variables,
    truncated}`` for a read, ``{ok, state: "ok", variable?}`` for a write, and
    ``{ok: False, code, message}`` for a refusal.
    """
    writing = action != "list"
    if session_id in _ACTIVE_KERNELS:
        return _variables_refusal("kernel_busy") if writing else {"ok": True, "state": "busy"}
    # Captured BEFORE the pop, because popping and re-inserting is what would
    # otherwise move the entry to the MRU end (see ``_restore``).
    order = list(_KERNELS)
    position = order.index(session_id) if session_id in order else len(order)
    kernel = _KERNELS.pop(session_id, None)
    if kernel is None:
        if writing:
            return _variables_refusal("no_kernel")
        return {
            "ok": True,
            "state": "observed",
            "kernel": "absent",
            "variables": [],
            "truncated": False,
        }
    # Taking ownership is what makes a concurrent dispose safe: it marks the key
    # in ``_CLOSE_ON_RETURN`` instead of killing a kernel mid-exchange.
    _ACTIVE_KERNELS.add(session_id)
    request_id = uuid.uuid4().hex
    exchange = asyncio.create_task(
        _exchange(
            kernel,
            {
                "id": request_id,
                "op": "variables",
                "action": action,
                "key": key,
                "value": value,
                "type": value_type,
            },
            request_id,
        )
    )
    response: dict[str, Any] | None = None
    crash: _WorkerCrash | None = None
    timed_out = False
    try:
        done, _pending = await asyncio.wait({exchange}, timeout=_SESSION_VARIABLES_TIMEOUT_S)
        if exchange in done:
            try:
                response = exchange.result()
            except _WorkerCrash as exc:
                crash = exc
            except Exception as exc:  # noqa: BLE001 - protocol failures retire state
                crash = _WorkerCrash(f"eval protocol exchange failed: {type(exc).__name__}: {exc}")
        else:
            timed_out = True
    finally:
        if response is None:
            exchange.cancel()
            with contextlib.suppress(BaseException):
                await exchange
        # No await between releasing ownership and settling the kernel, so a
        # concurrent disposal cannot miss it in the transition gap.
        dispose_requested = session_id in _CLOSE_ON_RETURN
        _CLOSE_ON_RETURN.discard(session_id)
        _ACTIVE_KERNELS.discard(session_id)
        if crash is not None or dispose_requested:
            _retire(kernel)
        elif writing:
            # A write extends the lease and is the only verb that may promote
            # the entry: it is work, and ``_remember`` also runs the capacity
            # pass that a genuinely used interpreter has earned.
            _remember(session_id, kernel)
        else:
            # A read is not work: it keeps its position and evicts nothing, and
            # a timeout keeps the kernel too (it is only a verb that was slow).
            _restore(session_id, kernel, position)
    if crash is not None:
        # The interpreter is gone with its namespace, which is what "absent"
        # means to the panel; a write has nothing to write into.
        if writing:
            return _variables_refusal("no_kernel")
        return {
            "ok": True,
            "state": "observed",
            "kernel": "absent",
            "variables": [],
            "truncated": False,
        }
    if timed_out:
        return _variables_refusal("kernel_busy") if writing else {"ok": True, "state": "busy"}
    if response is None or not response.get("ok"):
        answer = response or {}
        return {
            "ok": False,
            "code": str(answer.get("code") or "invalid_value"),
            "message": str(answer.get("message") or ""),
        }
    if writing:
        # Only a write extends the lease (see the docstring): no await sits
        # between this and ``_remember`` above, so no reap can interleave.
        kernel.last_used = time.monotonic()
    if action == "list":
        return {
            "ok": True,
            "state": "observed",
            "kernel": "resident",
            "variables": list(response.get("variables") or []),
            "truncated": bool(response.get("truncated")),
        }
    if action == "delete":
        return {"ok": True, "state": "ok"}
    return {"ok": True, "state": "ok", "variable": dict(response.get("variable") or {})}


def _describe_eval_approval(args: dict[str, Any], cwd: str) -> str:
    """The approval sentence: the code's first line, not a JSON dump."""
    # ``exec``-tier prompts must show the decision-relevant argument, and for a
    # REPL that is the code itself. Only the first line fits a prompt; the
    # rest is in the transcript the reviewer already has open.
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return ""
    first = code.strip().splitlines()[0]
    if len(first) > 80:
        first = first[:77] + "..."
    return f"eval: {_display_target(first)}"


def without_eval_background_schema(parameters: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``eval``'s JSON schema with ``background`` removed.

    Sessions without the ``jobs`` tool cannot observe or cancel detached
    background kernels, so advertising ``background`` invites models to spawn
    unreachable jobs and wastes schema prefix tokens.
    """
    props = parameters.get("properties")
    if not isinstance(props, dict) or "background" not in props:
        return parameters
    updated = dict(parameters)
    new_props = {key: value for key, value in props.items() if key != "background"}
    timeout_prop = new_props.get("timeout")
    if isinstance(timeout_prop, dict) and isinstance(timeout_prop.get("description"), str):
        desc = timeout_prop["description"]
        semi_clause = f"; background=true allows up to {EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS:.0f}s."
        plain_clause = f"background=true allows up to {EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS:.0f}s."
        if semi_clause in desc:
            trimmed = desc.replace(semi_clause, ".")
        else:
            trimmed = desc.replace(plain_clause, "").rstrip()
        if trimmed != desc:
            new_props["timeout"] = {**timeout_prop, "description": trimmed}
    updated["properties"] = new_props
    required = parameters.get("required")
    if isinstance(required, list) and "background" in required:
        updated["required"] = [name for name in required if name != "background"]
    return updated


def sync_eval_tool_background_schema(tool: AgentTool, *, allow_background: bool) -> AgentTool:
    """Return ``tool`` with ``eval``'s ``background`` parameter omitted when disallowed."""
    if tool.name != "eval" or allow_background:
        return tool
    stripped = without_eval_background_schema(tool.parameters)
    if stripped is tool.parameters:
        return tool
    return tool.model_copy(update={"parameters": stripped})


def _normalize_sandbox_mode(
    raw: Any, fallback: str | None = None
) -> Literal["landlock", "seatbelt", "audithook_only"]:
    for candidate in (raw, fallback):
        if candidate == "landlock":
            return "landlock"
        if candidate == "seatbelt":
            return "seatbelt"
        if candidate == "audithook_only":
            return "audithook_only"
    return "audithook_only"


async def _execute_readonly_eval(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None,
    on_update: Callable[[AgentToolUpdate], None] | None,
    context: ToolContext | None,
    *,
    readonly_scratch_root: Path,
    default_image_max_edge: int | None = None,
    output_limit_chars: int | None = None,
) -> ToolResult:
    """Execute one Python cell in an isolated, read-only confined kernel."""
    try:
        params = ReadonlyEvalParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, READONLY_EVAL_TOOL_NAME, exc)
    if not params.code.strip():
        return _error(tool_call_id, READONLY_EVAL_TOOL_NAME, "code must be a non-empty string")

    confinement = confinement_of(context)
    if confinement is not None:
        return _error(
            tool_call_id,
            READONLY_EVAL_TOOL_NAME,
            "refused: this session is confined to "
            f"{confinement.root}; the Python kernel is a general execution "
            "environment this boundary does not cover",
        )

    if signal is not None and signal.aborted:
        return _error(
            tool_call_id,
            READONLY_EVAL_TOOL_NAME,
            f"aborted ({signal.reason or 'aborted'}): code not run",
            details={FAULT_KEY: FAULT_ABORTED},
        )

    cell = _scan_secret_cell(params.code)
    if cell.refused and (cell.blocking or not secret_redaction_live(context)):
        return _error(
            tool_call_id,
            READONLY_EVAL_TOOL_NAME,
            _secret_sink_refusal(cell, text=params.code, tool_name=READONLY_EVAL_TOOL_NAME),
        )

    _reap_idle(time.monotonic())

    key = _readonly_session_key(readonly_scratch_root, context)
    idle = _KERNELS.get(key)
    if idle is not None and idle.process.returncode is not None:
        _KERNELS.pop(key)
        _retire(idle)
        _record_reset(key, "idle Python kernel exited")

    if key in _ACTIVE_KERNELS:
        return _error(
            tool_call_id,
            READONLY_EVAL_TOOL_NAME,
            "Session kernel is busy; wait for the current eval call to finish.",
        )

    receipt = _LOST_KERNELS.pop(key, None)
    reset = receipt
    _ACTIVE_KERNELS.add(key)

    kernel = _KERNELS.pop(key, None)
    if kernel is None:
        try:
            kernel = await _spawn(
                _safe_cwd(context),
                key,
                scratchpad_dir=None,
                managed=False,
                session_id=_session_id_of(context),
                readonly_scratch_root=readonly_scratch_root,
            )
        except OSError as exc:
            _ACTIVE_KERNELS.discard(key)
            _CLOSE_ON_RETURN.discard(key)
            if receipt is not None:
                _record_reset(key, receipt)
            return _error(
                tool_call_id, READONLY_EVAL_TOOL_NAME, f"failed to start Python kernel: {exc}"
            )
        except BaseException:
            _ACTIVE_KERNELS.discard(key)
            _CLOSE_ON_RETURN.discard(key)
            if receipt is not None:
                _record_reset(key, receipt)
            raise
    kernel.last_used = time.monotonic()

    request_id = uuid.uuid4().hex
    # Read-only kernels NEVER expose parent tool-bridge callbacks.
    fg_request: dict[str, Any] = {
        "id": request_id,
        "code": params.code,
        "tool_bridge": False,
    }
    if default_image_max_edge is not None:
        fg_request["default_image_max_edge"] = default_image_max_edge
    session_creds = _session_credentials_snapshot(context)
    if session_creds:
        fg_request["session_credentials"] = session_creds

    exchange = asyncio.create_task(
        _exchange(
            kernel,
            fg_request,
            request_id,
            dispatch_tool=None,
        )
    )
    abort_waiter = asyncio.create_task(signal.wait()) if signal is not None else None

    response: dict[str, Any] | None = None
    crash: _WorkerCrash | None = None
    timed_out = False
    aborted = False
    externally_cancelled = False
    try:
        waiters: list[asyncio.Task[Any]] = [exchange]
        if abort_waiter is not None:
            waiters.append(abort_waiter)
        done, _pending = await asyncio.wait(
            waiters, timeout=params.timeout, return_when=asyncio.FIRST_COMPLETED
        )
        if exchange in done:
            try:
                response = exchange.result()
            except _WorkerCrash as exc:
                crash = exc
            except Exception as exc:  # noqa: BLE001 - protocol failures retire state
                crash = _WorkerCrash(f"eval protocol exchange failed: {type(exc).__name__}: {exc}")
        elif abort_waiter is not None and abort_waiter in done:
            aborted = True
        else:
            timed_out = True
    except asyncio.CancelledError:
        externally_cancelled = True
        raise
    finally:
        if response is None:
            exchange.cancel()
            with contextlib.suppress(BaseException):
                await exchange
        if abort_waiter is not None and not abort_waiter.done():
            abort_waiter.cancel()
            with contextlib.suppress(BaseException):
                await abort_waiter
        if externally_cancelled:
            _retire(kernel)
        dispose_requested = key in _CLOSE_ON_RETURN
        _CLOSE_ON_RETURN.discard(key)
        _ACTIVE_KERNELS.discard(key)

    if aborted or timed_out:
        _retire(kernel)
        if aborted:
            return _lost_state_error(
                tool_call_id,
                f"aborted ({signal.reason if signal else 'aborted'}): kernel killed mid-run",
                details={FAULT_KEY: FAULT_ABORTED},
            )
        return _lost_state_error(
            tool_call_id,
            f"TIMEOUT after {params.timeout}s: kernel killed mid-run.",
        )
    if crash is not None:
        _retire(kernel)
        redacted = _redact_for_context(crash.stderr, context)
        detail = redacted[-_CRASH_STDERR_TAIL_CHARS:].strip() or "(no stderr)"
        return _error(
            tool_call_id,
            READONLY_EVAL_TOOL_NAME,
            "Python kernel crashed while running the code (fatal signal or "
            "os._exit — it cannot be caught in-process).\n"
            "Session state was lost — the kernel restarts fresh on the next "
            f"call.\n--- stderr (tail) ---\n{detail}",
        )

    sandbox_mode = _normalize_sandbox_mode(
        (response or {}).get("sandbox_mode"), kernel.sandbox_mode
    )
    kernel.sandbox_mode = sandbox_mode
    kernel.last_used = time.monotonic()
    if dispose_requested:
        _retire(kernel)
    else:
        _remember(key, kernel)
    # Never write session restart markers into session_dir for read-only kernels.
    result = await _render(
        tool_call_id,
        response or {},
        context,
        on_update,
        code=params.code,
        reset=reset,
        default_image_max_edge=default_image_max_edge,
        output_limit_chars=output_limit_chars,
        readonly=True,
    )
    details: dict[str, Any] = {
        **(result.details or {}),
        "kernel_generation": kernel.generation,
        "readonly": True,
        "sandbox_mode": sandbox_mode,
    }
    if reset is not None:
        details["kernel_reset"] = True
        details["reset_reason"] = reset
        details["code_executed"] = True
    result.details = details
    return result


async def run_readonly_eval_script(
    script_path: Path,
    *,
    cwd: str | Path,
    readonly_scratch_root: Path | str,
    timeout_s: float = 30.0,
    env_extra: Mapping[str, str] | None = None,
) -> ReadonlyScriptResult:
    """Run ``script_path`` once inside an ephemeral 3-layer read-only eval worker.

    Spawns a fresh worker via :func:`_spawn` with the exact same workspace
    Python resolution, writable ``TMPDIR``/``MPLCONFIGDIR``/XDG subdirs inside
    ``readonly_scratch_root``, and Landlock/Seatbelt/audit-hook enforcement as
    :func:`build_readonly_eval_tool`, then unconditionally closes and reaps the
    worker process group in ``finally:``.
    """
    resolved_script = Path(script_path).expanduser().resolve()
    ro_root = Path(readonly_scratch_root).expanduser().resolve()
    work_cwd = str(Path(cwd).expanduser().resolve())

    try:
        script_source = await asyncio.to_thread(resolved_script.read_text, "utf-8")
    except OSError as exc:
        return ReadonlyScriptResult(
            ok=False,
            returncode=2,
            stdout="",
            stderr=f"failed to read script {resolved_script}: {exc}",
            timed_out=False,
            sandbox_mode="audithook_only",
        )

    try:
        kernel = await _spawn(
            work_cwd,
            session_key=f"ro-script:{uuid.uuid4().hex[:8]}",
            scratchpad_dir=None,
            managed=False,
            session_id="",
            readonly_scratch_root=ro_root,
            env_extra=env_extra,
        )
    except OSError as exc:
        return ReadonlyScriptResult(
            ok=False,
            returncode=1,
            stdout="",
            stderr=f"failed to start read-only eval worker: {exc}",
            timed_out=False,
            sandbox_mode="audithook_only",
        )

    fallback_mode = _normalize_sandbox_mode(kernel.sandbox_mode)
    driver_code = (
        "import sys as _ro_sys, traceback as _ro_tb\n"
        f"_ro_script = {str(resolved_script)!r}\n"
        f"_ro_source = {script_source!r}\n"
        "_ro_sys.argv = [_ro_script]\n"
        "_ro_rc = 0\n"
        "_ro_ns = {\n"
        "    '__name__': '__main__',\n"
        "    '__file__': _ro_script,\n"
        "    'RO_SCRATCH_DIR': RO_SCRATCH_DIR,\n"
        "}\n"
        "try:\n"
        "    exec(compile(_ro_source, _ro_script, 'exec'), _ro_ns)\n"
        "except SystemExit as _ro_exc:\n"
        "    if _ro_exc.code is None:\n"
        "        _ro_rc = 0\n"
        "    elif isinstance(_ro_exc.code, int):\n"
        "        _ro_rc = int(_ro_exc.code)\n"
        "    else:\n"
        "        print(_ro_exc.code, file=_ro_sys.stderr)\n"
        "        _ro_rc = 1\n"
        "except Exception:\n"
        "    _ro_tb.print_exc(file=_ro_sys.stderr)\n"
        "    _ro_rc = 1\n"
        "_ro_rc\n"
    )
    request_id = uuid.uuid4().hex
    request: dict[str, Any] = {
        "id": request_id,
        "code": driver_code,
        "tool_bridge": False,
    }
    try:
        try:
            response = await asyncio.wait_for(
                _exchange(kernel, request, request_id, dispatch_tool=None),
                timeout=timeout_s,
            )
        except TimeoutError:
            return ReadonlyScriptResult(
                ok=False,
                returncode=-1,
                stdout="",
                stderr=f"TIMEOUT after {timeout_s}s",
                timed_out=True,
                sandbox_mode=fallback_mode,
            )
        except _WorkerCrash as exc:
            rc = kernel.process.returncode
            return ReadonlyScriptResult(
                ok=False,
                returncode=int(rc) if isinstance(rc, int) and rc != 0 else 1,
                stdout="",
                stderr=exc.stderr,
                timed_out=False,
                sandbox_mode=fallback_mode,
            )

        sandbox_mode = _normalize_sandbox_mode(response.get("sandbox_mode"), fallback_mode)
        stdout_text = str(response.get("stdout") or "")
        stderr_text = str(response.get("stderr") or "")
        if not response.get("ok"):
            err = str(response.get("error") or "")
            if err:
                stderr_text = f"{stderr_text}\n{err}".strip() if stderr_text else err
            return ReadonlyScriptResult(
                ok=False,
                returncode=1,
                stdout=stdout_text,
                stderr=stderr_text,
                timed_out=False,
                sandbox_mode=sandbox_mode,
            )
        raw_result = response.get("result")
        try:
            returncode = int(str(raw_result)) if raw_result is not None else 0
        except ValueError:
            returncode = 0
        return ReadonlyScriptResult(
            ok=(returncode == 0),
            returncode=returncode,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=False,
            sandbox_mode=sandbox_mode,
        )
    finally:
        await _close_kernel(kernel)


def build_readonly_eval_tool(
    readonly_scratch_root: Path | str,
    *,
    default_image_max_edge: int | None = None,
    output_limit_chars: int | None = None,
) -> AgentTool:
    """Build a read-only ``eval`` tool confined to ``readonly_scratch_root``.

    Exposes the familiar ``"eval"`` tool name and ``show_image()`` helper on a
    persistent workspace Python kernel whose writes are enforced strictly inside
    ``readonly_scratch_root`` (Linux Landlock LSM + macOS Seatbelt + PEP 578
    audit hook), with no parent ``tool()`` bridge and ``approval_tier="read"``.
    """
    resolved_root = Path(readonly_scratch_root).expanduser().resolve()

    @_guard(READONLY_EVAL_TOOL_NAME)
    async def _execute_ro(
        tool_call_id: str,
        args: dict[str, Any],
        signal: AbortSignal | None = None,
        on_update: Callable[[AgentToolUpdate], None] | None = None,
        context: ToolContext | None = None,
    ) -> ToolResult:
        return await _execute_readonly_eval(
            tool_call_id,
            args,
            signal,
            on_update,
            context,
            readonly_scratch_root=resolved_root,
            default_image_max_edge=default_image_max_edge,
            output_limit_chars=output_limit_chars,
        )

    return AgentTool(
        name=READONLY_EVAL_TOOL_NAME,
        label="Python (read-only)",
        describe_approval=_describe_eval_approval,
        description=(
            "Run Python in a persistent read-only kernel. Full workspace reads; "
            "writes confined to RO_SCRATCH_DIR (pathlib.Path; also "
            "os.environ['RO_SCRATCH_DIR']) or tempfile.gettempdir() (never "
            "'/tmp/...'). Subprocesses: argv list only (never shell=True). "
            "State survives across calls; show_image(source, caption='', "
            "max_edge=...) renders visuals (>=3 auto-tile)."
        ),
        parameters=ReadonlyEvalParams.model_json_schema(),
        approval_tier="read",
        concurrency="exclusive",
        interruptible=True,
        execute=_execute_ro,
    )


def build_eval_tool(
    *,
    readonly_scratch_root: Path | str | None = None,
    default_image_max_edge: int | None = None,
    output_limit_chars: int | None = None,
    allow_background: bool = True,
) -> AgentTool:
    if readonly_scratch_root is not None:
        return build_readonly_eval_tool(
            readonly_scratch_root=readonly_scratch_root,
            default_image_max_edge=default_image_max_edge,
            output_limit_chars=output_limit_chars,
        )
    tool = AgentTool(
        name="eval",
        label="Python",
        describe_approval=_describe_eval_approval,
        description=(
            "Run Python in a persistent per-session kernel (variables, imports, and "
            "helpers persist across calls; top-level await and trailing expression "
            "return supported). Use for Python computation, data/XML transforms, and "
            "library checks — define helpers once and call them in concise follow-ups "
            "instead of writing temp scripts. display(value) renders user-only output; "
            "show_image(source, caption='', max_edge=...) returns inline images (>=3 "
            "without max_edge auto-tile); foreground tool(name, **args) invokes another "
            "tool. Background kernels omit tool()/show_image()."
        ),
        parameters=EvalParams.model_json_schema(),
        approval_tier="exec",
        # The namespace is state: parallel calls would interleave variables
        # the model believes are sequential. Exclusive serialises them.
        concurrency="exclusive",
        # Abort kills the worker mid-run; the next call starts a fresh
        # kernel (state is honestly reported lost — see _lost_state_error).
        interruptible=True,
        execute=execute_eval,
    )
    return sync_eval_tool_background_schema(tool, allow_background=allow_background)
