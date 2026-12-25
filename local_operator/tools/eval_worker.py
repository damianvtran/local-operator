"""Persistent Python kernel worker behind the ``eval`` tool.

WHY a separate process
----------------------
The ``eval`` tool promises the model a session whose state SURVIVES across
calls — variables, imports and functions defined in one call are present in
the next. The only honest way to give arbitrary code a persistent namespace
without leaking that state into the harness process (where a stray ``import``
or a monkeypatch would silently corrupt every later tool call) is to keep the
namespace in a child process the tool owns and can kill.

Protocol
--------
One JSON object per line, both directions, request then response, forever:

    request:  {"id": "<hex>", "code": "<python source>", "stream": bool}
    response: {"id": "<hex>", "ok": true|false, "stdout": str, "stderr": str,
               "error": str|null, "result": str|null, "display": [str, ...]}

When the request sets ``stream``, the worker ALSO writes zero or more frames
before the response, one per write to stdout/stderr:

    stream:   {"id": "<hex>", "stream": "stdout"|"stderr", "text": str}

A stream frame carries the same ``id`` and is distinguished by the ``stream``
key. They are advisory progress only — the response still carries the complete
captured streams — so a reader may ignore them entirely without losing data.
That redundancy is deliberate: it keeps a dropped or malformed frame from
costing output the caller would otherwise never see.

The ``id`` is echoed verbatim so the tool can discard lines that are not its
own response — user code writing to file descriptor 1 directly (``os.write``)
cannot be intercepted from inside the process, and skipping such noise beats
dying on it. Exactly one response line is written per request and flushed
immediately; the process is also launched with ``python -u`` so no buffering
layer can reorder or delay it.

``result`` is the ``repr`` of the code's trailing expression when the last
statement is an expression (the notebook-repl convention: exec everything
before it, ``eval`` the last), else ``null``. ``display`` carries what user
code passed to the built-in ``display()`` — shown to the human, never merged
into the model-visible text, which is why it rides a SEPARATE key rather than
being printed into stdout.

Run only via ``python -u -m local_operator.tools.eval_worker`` (see
``local_operator.tools.eval``); the ``__main__`` guard keeps the module
importable without side effects.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import builtins
import contextlib
import ctypes
import errno
import importlib.abc
import importlib.util
import inspect
import io
import json
import os
import pathlib
import platform
import re
import reprlib
import shlex
import shutil
import site
import stat
import subprocess
import sys
import tempfile
import threading
import traceback
import types
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NoReturn

#: True when spawned under a workspace/ambient external Python interpreter via
#: ``LOCAL_OPERATOR_EVAL_PKG_DIR`` (set by :func:`_bootstrap_external_lop_finder`).
_EXTERNAL_PYTHON_SPAWN = False


class _LopOnlyFinder(importlib.abc.MetaPathFinder):
    """Resolve ONLY ``local_operator`` / ``local_operator.*`` from ``pkg_dir``.

    Why: when ``eval_worker.py`` is spawned under an external workspace or
    ambient system Python interpreter (potentially a different Python minor ABI
    such as 3.10 vs 3.12), we MUST NOT put ``lop``'s private ``site-packages``
    onto ``sys.path`` (doing so causes C-extension ABI crashes and shadows user
    packages). This meta-path finder binds only the parent's ``local_operator``
    package directory while leaving every third-party import to the target
    interpreter's own environment.
    """

    def __init__(self, pkg_dir: str) -> None:
        self._pkg_dir = pkg_dir

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: Any = None,
    ) -> Any:
        del path, target
        if fullname != "local_operator" and not fullname.startswith("local_operator."):
            return None
        rel_parts = fullname.split(".")[1:]
        base = os.path.join(self._pkg_dir, *rel_parts) if rel_parts else self._pkg_dir
        init_py = os.path.join(base, "__init__.py")
        if os.path.isfile(init_py):
            return importlib.util.spec_from_file_location(
                fullname,
                init_py,
                submodule_search_locations=[base],
            )
        mod_py = base + ".py"
        if os.path.isfile(mod_py):
            return importlib.util.spec_from_file_location(fullname, mod_py)
        return None


def _bootstrap_external_lop_finder() -> None:
    """Install :class:`_LopOnlyFinder` when spawned under an external Python."""
    global _EXTERNAL_PYTHON_SPAWN
    pkg_dir = os.environ.pop("LOCAL_OPERATOR_EVAL_PKG_DIR", None)
    if not pkg_dir:
        return
    _EXTERNAL_PYTHON_SPAWN = True
    # On Python 3.10 (spawned without ``-P``), running ``eval_worker.py`` by
    # script path inserts ``.../local_operator/tools`` at ``sys.path[0]``.
    # Strip it so sibling filenames inside ``tools/`` cannot shadow stdlib or
    # user workspace modules.
    script_dir = os.path.realpath(os.path.dirname(os.path.realpath(__file__)))
    while sys.path:
        try:
            if os.path.realpath(sys.path[0]) == script_dir:
                sys.path.pop(0)
                continue
        except OSError:
            pass
        break
    if not any(isinstance(finder, _LopOnlyFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LopOnlyFinder(pkg_dir))


_bootstrap_external_lop_finder()

# The one mask policy, for the streaming frames. ``redaction_values`` is
# stdlib-only and Python 3.10+ compatible (unlike ``redaction_shapes``, whose
# credential-shape regex table uses Python 3.11+ possessive quantifiers and
# atomic groups), so external Python 3.10 workers start cleanly while keeping
# streamed frames masked by the exact same spelling list as the settled
# response.
from local_operator.redaction_values import StreamMasker  # noqa: E402

# The ONE type/key/response vocabulary, shared with the parent and the desktop
# route. Imported at module level, before ``_enable_cwd_imports``, so it resolves
# to the installed distribution exactly like every other harness import here.
from local_operator.session.variable_ops import (  # noqa: E402
    MAX_VALUE_CHARS,
    TOTAL_BUDGET_CHARS,
    VARIABLE_TYPES,
    coerce_variable_value,
    is_reserved_name,
    name_is_addressable,
    name_refusal,
    refusal_for,
)

#: Worker-side protocol caps. Parent-side spill_truncate is intentionally
#: later; these caps prevent a giant print/display/repr from allocating and
#: JSON-encoding gigabytes BEFORE the parent gets a chance to spill it.
STREAM_CHAR_LIMIT = 1_000_000
DISPLAY_CHAR_LIMIT = 256_000
TRUNCATED_MARKER = "\n[…worker output truncated before protocol serialization]"

#: Per-cell ``show_image()`` caps. Up to 6 images may be queued per cell (3..6
#: images without explicit ``max_edge`` auto-tile into a single labeled contact
#: sheet in parent ``eval.py``). Keeping the serialized ``images`` JSON under
#: 16 MiB (with a 32 KiB margin for secret-scrubbing caption expansion)
#: guarantees the total response stays comfortably inside the parent's 32 MiB
#: ``_PROTOCOL_FRAME_LIMIT`` even alongside worst-case JSON-escaped output.
IMAGE_MAX_COUNT = 6
IMAGE_MAX_RAW_BYTES = 3 * 1024 * 1024
IMAGE_SOURCE_MAX_BYTES = 16 * 1024 * 1024
IMAGE_CAPTION_CHAR_LIMIT = 512
IMAGE_IPC_BUDGET_BYTES = 16 * 1024 * 1024 - 32 * 1024
#: Matches ``local_operator.imaging.IMAGE_MAX_PIXELS`` without eagerly
#: importing ``imaging`` / Pillow in the worker.
_IMAGE_SHRINK_MAX_PIXELS = 50_000_000
#: Matches ``local_operator.tools.eval.EVAL_IMAGE_DEFAULT_EDGE`` so worker-side
#: downscaling when ``max_edge`` is omitted lands directly at the parent's
#: 896px default cap without a second resize / JPEG generation in ``eval.py``.
_IMAGE_SHRINK_DEFAULT_EDGE = 896
#: Matches ``local_operator.tools.eval.EVAL_IMAGE_TALL_DOC_EDGE`` for tall
#: portrait document pages (height > width and height >= 1300) when ``max_edge``
#: is omitted.
_IMAGE_SHRINK_HIGH_DPI_EDGE = 1280
#: Matches ``local_operator.imaging.IMAGE_MAX_EDGE`` so explicit ``max_edge``
#: hints up to 1568px preserve full parent-side fidelity.
_IMAGE_SHRINK_MAX_EDGE = 1568
_IMAGE_SHRINK_MIN_EDGE = 256

#: The protocol's own stdout, captured at import BEFORE any request can
#: redirect ``sys.stdout``. Streaming frames are written through this handle so
#: they reach the parent even though user code's ``print`` is being captured at
#: the same moment — writing to ``sys.stdout`` there would land in the capture
#: buffer and never be seen.
_PROTOCOL_OUT = sys.stdout
_PROTOCOL_IN = sys.stdin

#: R1. The parent's crash path must scrub the worker's REAL fd-2 tail, but the
#: values live in this process's ledger, unreachable across the boundary. The
#: worker publishes each value to the parent on a dedicated fd at the moment of
#: registration, so the parent's scrub set is byte-identical to the ledger the
#: other channels use rather than a second, divergent record — the exact shape
#: of the original pipe bug. ``None`` until the parent spawns us with the fd
#: (``LOCAL_OPERATOR_EVAL_SCRUB_FD``); a worker started without it publishes
#: nothing, leaving the parent's crash path with an empty set, which is the
#: pre-R1 behaviour and still fails safe.
_SCRUB_FD_ENV = "LOCAL_OPERATOR_EVAL_SCRUB_FD"
_SCRUB_FD: "int | None" = None


def _publish_secret_value(value: str) -> None:
    """Write one newly retrieved value to the parent's scrub channel."""
    # Called from the runtime ledger's ``register`` hook, so it fires on the
    # retrieval itself — before the cell that just received the value can write
    # it anywhere. Length-prefixed and NUL-terminated so the parent frames one
    # value per record across pipe-read boundaries.
    #
    # R9: THE WRITE IS NON-BLOCKING, AND THAT IS THE LOAD-BEARING PROPERTY.
    # ``register`` publishes BEFORE the value reaches the caller, so anything
    # that parks here parks the retrieval itself — and a blocking ``os.write``
    # onto a full pipe does not raise, it parks forever, which no ``except``
    # can rescue. The pipe holds 64 KiB and the parent drains it between
    # exchanges, so a full pipe means one cell out-published a whole drain
    # cycle. The ranking that settles what to do then: a dropped record
    # degrades to an UNSCRUBBED CRASH TAIL for that one value, which is the
    # documented pre-R1 fallback and survivable; a blocked write degrades to a
    # dead kernel and total loss of session state, which is not. Availability
    # of the retrieval outranks completeness of the crash-tail scrub, so a
    # record that does not fit is dropped.
    #
    # A record smaller than ``PIPE_BUF`` is written atomically or not at all, so
    # an ordinary token-sized value can only ever be dropped WHOLE. A larger
    # value can be cut short, which would desynchronise the parent's framing and
    # cost every LATER value too — so a short write retires the channel instead,
    # leaving the partial record as the trailing one the parent already drops.
    global _SCRUB_FD
    fd = _SCRUB_FD
    if fd is None:
        return
    try:
        data = value.encode("utf-8", errors="replace")
        record = str(len(data)).encode("ascii") + b"\x00" + data + b"\x00"
        written = os.write(fd, record)
        if written != len(record):
            # Framing is now damaged; every later record would be misparsed.
            # Stop publishing rather than corrupt values already delivered.
            _SCRUB_FD = None
    except BlockingIOError:
        # The pipe is full. Drop this record — see the ranking above.
        pass
    except BaseException:  # noqa: BLE001 — publication must never fault a cell
        pass


def _install_scrub_channel() -> None:
    """Resolve the side-channel fd and register the publish hook."""
    # Reads ``LOCAL_OPERATOR_EVAL_SCRUB_FD`` once. The fd is inherited from the
    # parent; it is made non-inheritable so a grandchild process cannot hold it
    # open and stall the parent's read at the crash path, and NON-BLOCKING so a
    # full pipe can never park a retrieval (R9 — see ``_publish_secret_value``).
    # Both are required: if the non-blocking mode cannot be set, the channel is
    # left absent rather than run in a mode that can wedge the kernel.
    global _SCRUB_FD
    raw = os.environ.pop(_SCRUB_FD_ENV, None)
    if raw is None:
        return
    try:
        fd = int(raw)
    except ValueError:
        return
    try:
        os.set_inheritable(fd, False)
        os.set_blocking(fd, False)
    except (AttributeError, OSError):
        return
    _SCRUB_FD = fd
    # Lazy: the runtime module is only present once the worker has imported it
    # (on first secret use). Deferring the import to ``main()`` keeps the crypto
    # stack off the startup path of a worker that never touches a secret — the
    # same ``sys.modules`` deferral ``_scrub_secrets`` is built around. The hook
    # is inert until then because registration is the only thing that triggers
    # publication.
    try:
        import local_operator.secrets.runtime as runtime

        runtime.set_publish_hook(_publish_secret_value)
    except BaseException:  # noqa: BLE001
        pass


# A worker can ask the parent to execute a harness tool, but cannot grant
# itself one. The parent resolves only the current session's available or
# explicitly discovered tools and repeats normal validation/approval. Keeping
# the wire synchronous makes a Python fetch/filter/join pipeline one eval cell
# without another model turn or concurrent mutations of the worker namespace.
_BRIDGE_LOCK = threading.Lock()
_ACTIVE_BRIDGE: tuple[str, bool] = ("", False)
_BRIDGE_FRAME_LIMIT = 1_000_000
_EXECUTION_THREAD = threading.get_ident()

#: The is_error tool results the CURRENT cell's ``tool()`` calls produced, and
#: their total count. Reset per request (``_handle``), appended by
#: ``_call_tool``. The cell may consume them as data, and the parent still
#: reports them in the eval result's own text: the incident's thirteen refused
#: calls were invisible because only a dict the cell ignored carried them.
_TOOL_FAILURES: list[dict[str, Any]] = []
_TOOL_FAILURE_COUNT = 0
#: How many of those failures ``tool.steps`` has ALREADY printed into this
#: cell's captured stdout, as its own ``<n> <action> FAILED: ...`` line. The
#: parent leaves those out of the notice it prepends: the notice would repeat
#: the error text and, worse, end with "fix the arguments and re-run", which
#: for a sequence means replaying the steps that already ran. A printed failure
#: still counts in ``_TOOL_FAILURE_COUNT`` (the structured "not a success"
#: signal) and its entry is still sent, flagged, so the parent can fall back to
#: saying it when the cell's output is too long to be shown whole.
_TOOL_FAILURES_PRINTED = 0
#: The stream ``_handle`` is capturing THIS cell's stdout into, or ``None``
#: between cells. "Printed" above means written to this object: a cell that
#: redirected ``sys.stdout`` somewhere of its own printed nothing the agent
#: will read, and its failure must reach the agent the ordinary way.
_CELL_STDOUT: Any = None
#: Whether the current request is a ``background=true`` cell (see ``_call_tool``).
_BACKGROUND_CELL = False
#: Bound the retained failures and each retained text — the notice points at
#: what failed; it is not a second copy of every result.
_TOOL_FAILURE_LIMIT = 8
_TOOL_FAILURE_TEXT_LIMIT = 700


def _record_tool_failure(
    name: str, call_id: str, result: dict[str, Any], *, printed: bool = False
) -> None:
    """Keep one failed call's name and error text for the cell's report."""
    # ``printed`` marks a failure ``tool.steps`` has already written into the
    # cell's captured stdout (see ``_TOOL_FAILURES_PRINTED``).
    #
    # The text is the result's first text block, collapsed to one line (the
    # notice is a numbered list, and a multi-line error would forge entries),
    # bounded so a pathological result cannot balloon the protocol frame. Past
    # the retained limit only the count grows — the count is what the parent
    # needs to say "N failed" even when the tail was elided.
    global _TOOL_FAILURE_COUNT, _TOOL_FAILURES_PRINTED
    _TOOL_FAILURE_COUNT += 1
    if printed:
        _TOOL_FAILURES_PRINTED += 1
    if len(_TOOL_FAILURES) >= _TOOL_FAILURE_LIMIT:
        return
    text = ""
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text = " ".join(str(block.get("text") or "").split())
            break
    if len(text) > _TOOL_FAILURE_TEXT_LIMIT:
        text = text[: _TOOL_FAILURE_TEXT_LIMIT - 1].rstrip() + "…"
    entry: dict[str, Any] = {"name": str(name), "call_id": str(call_id), "text": text}
    if printed:
        entry["printed"] = True
    _TOOL_FAILURES.append(entry)


def _tool_call_frame(request_id: str, name: str, arguments: dict[str, Any], call_id: str) -> str:
    """The one-line protocol frame for a call, or raise what makes it unsendable."""
    # Separate from ``_bridge_tool_call`` so ``tool.steps`` can build every
    # step's frame BEFORE the first step runs: a value JSON cannot carry
    # (``TypeError``) or a step over the frame limit (``ValueError``) is then a
    # refusal of the whole sequence, not an exception between two actions.
    if not isinstance(name, str) or not name:
        raise ValueError("tool name must be a nonempty string")
    frame = json.dumps(
        {
            "id": request_id,
            "tool_call": {
                "name": name,
                "arguments": arguments,
                "call_id": call_id,
            },
        }
    )
    if len(frame.encode()) > _BRIDGE_FRAME_LIMIT:
        raise ValueError("tool call exceeds the 1 MB bridge request limit")
    return frame


def _active_bridge_request() -> str:
    """The current cell's request id, or raise why no tool call can be made."""
    # Only the foreground cell may consume protocol input. A Python thread can
    # outlive its cell and otherwise steal the next cell's request/response or
    # inherit its capability through the global bridge state. Check BEFORE the
    # lock so stale threads cannot block the valid foreground reader either.
    if threading.get_ident() != _EXECUTION_THREAD:
        raise RuntimeError("Harness tool calls require the foreground eval execution thread.")
    request_id, enabled = _ACTIVE_BRIDGE
    if enabled:
        return request_id
    # Says WHY and what to do, per cause, because the remedy differs: a
    # ``background=true`` cell has a kernel detached from the turn (no loop to
    # gate a call through) and the fix is to run the cell in the foreground; a
    # foreground call whose host supplied no dispatcher is ALREADY in the
    # foreground, and telling it to move there sent it in a circle.
    if _BACKGROUND_CELL:
        raise RuntimeError(
            "tool() is unavailable in this eval context: a background kernel has no "
            "turn to run a tool call through. Run this cell in the foreground."
        )
    raise RuntimeError(
        "tool() is unavailable in this eval context: its host gave this call no way "
        "to run a tool call. Make the tool call directly, outside eval."
    )


def _bridge_tool_call(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Send one tool call through the parent and return ``(call_id, result)``."""
    # Records nothing: ``_call_tool`` and ``tool.steps`` each decide how a failed
    # result is reported to the agent.
    _active_bridge_request()
    with _BRIDGE_LOCK:
        request_id = _active_bridge_request()
        call_id = uuid.uuid4().hex
        frame = _tool_call_frame(request_id, name, arguments, call_id)
        _PROTOCOL_OUT.write(frame + "\n")
        _PROTOCOL_OUT.flush()
        line = _PROTOCOL_IN.readline()
        if not line:
            raise RuntimeError("Harness tool bridge closed before returning a result.")
        response = json.loads(line)
        if response.get("id") != request_id or response.get("call_id") != call_id:
            raise RuntimeError("Harness tool bridge returned an unmatched result.")
        result = response.get("tool_result")
        if not isinstance(result, dict):
            raise RuntimeError("Harness tool bridge returned an invalid result.")
        return call_id, result


def _call_tool(name: str, /, **arguments: Any) -> dict[str, Any]:
    """Execute one approved harness tool and return its structured ToolResult."""
    # Read ``result['is_error']`` and ``result['content']`` before consuming it.
    # Results stay in Python unless the cell prints or returns them, allowing a
    # pipeline to project just the fields needed by the next reasoning step.
    # Errors remain data exactly as with direct calls. This helper is rebound
    # per cell, and reads the current cell identity even through an old alias.
    # The routing name is positional-only: project, agent and secret payloads
    # legitimately carry their own ``name`` argument and must reach dispatch
    # without colliding with this bridge parameter.
    call_id, result = _bridge_tool_call(name, arguments)
    if bool(result.get("is_error")):
        # Recorded BEFORE returning it to the cell: whether or not the cell
        # reads it, the parent's next response carries it into the eval
        # result text (see the module-level note on ``_TOOL_FAILURES``).
        _record_tool_failure(name, call_id, result)
    return result


class _StepResults(list[dict[str, Any]]):
    """What ``tool.steps`` returns: the per-step result dicts, with a one-line repr.

    A plain ``list`` would be correct and unusable: a cell whose last statement
    is the ``tool.steps(...)`` call has the list as its trailing expression, and
    eval echoes that value -- measured on the browser benchmark, 3,063 characters
    of nested dicts for a five-step sequence whose per-step lines total 550. The
    lines are the report, so ``_execute`` does not echo this type at all, and a
    cell that prints it anyway gets one line saying how far the sequence got.
    """

    def __init__(self, total: int) -> None:
        super().__init__()
        self.total = total

    @property
    def ok(self) -> bool:
        """Every step ran and none of them stopped the sequence."""
        return len(self) == self.total and not (self and _step_stops(self[-1]))

    def __repr__(self) -> str:
        if self.ok:
            return f"<{self.total} of {self.total} steps ok>"
        return f"<stopped at step {len(self)} of {self.total}>"


def _step_stops(result: dict[str, Any]) -> bool:
    """Whether this result ends a sequence: an error, or an action that was not run."""
    # ``is_error`` covers every refusal the gated seam can produce -- a guardrail
    # block, a denied approval, an invalid argument, a host error such as
    # ``origin_not_allowed`` or a busy tab -- because each of them comes back as an
    # error result with its typed ``details`` (``error_code``, ``reason``,
    # ``__guardrail``).
    #
    # ``details.not_run`` is the one NON-error that must stop too. The browser's
    # reopen floor answers a mutating action on a vanished handoff tab with a
    # successful "reopened, your click was NOT run on it" (``_reopen_handoff_if_gone``
    # in ``tools/builtin.py``), precisely so nothing acts on a page nobody has
    # looked at. Carrying on to the next step would be that replay, one step later.
    if bool(result.get("is_error")):
        return True
    details = result.get("details")
    return isinstance(details, dict) and bool(details.get("not_run"))


#: The indent of every line of a step's own text after its first. See
#: ``_step_report`` for what it buys.
_STEP_CONTINUATION = "  "


def _harness_shaped(line: str) -> bool:
    """Whether ``line`` at column 0 would read as one of ``tool.steps``'s own."""
    # Its own column-0 lines are a step head (``3 click: ...``, which begins with
    # the step number) and the stop line.
    return line[:1].isdigit() or line.startswith("Stopped at step ")


def _step_report(result: dict[str, Any], index: int, said: dict[str, int]) -> tuple[str, list[str]]:
    """``(text, notes)`` for one step: its own text, and the lines under it."""
    # COLUMN 0 BELONGS TO THE HARNESS. A step's own text is whatever the tool
    # returned, and for ``read`` / ``snapshot`` / ``query`` that is text the PAGE
    # wrote: unindented, a page could print ``3 click FAILED: ...``, ``Stopped at
    # step 3 of 9; 6 not run.`` or ``Note: the user took control`` and have it
    # read as this helper's report (agent review round 1, M2). So every line of
    # that text after the first is indented, and only this helper starts a line
    # with a step number or ``Stopped at step``. ``splitlines`` rather than a
    # split on the newline alone, because a lone carriage return or U+2028 is a
    # line break to a reader too.
    #
    # A text block AFTER the first is something the tool says about the call
    # rather than its answer -- the browser's are its host's notes ("the user
    # interacted with this tab since your last action"), attached as their own
    # final block so a page cannot forge one inside the text it controls. That
    # separation is kept here: those lines are printed at column 0, under the
    # step. (A line of one that would read as a step head or a stop line is
    # indented like any other, so the rule above holds for every tool.)
    #
    # A REPEATED NOTE IS NEVER DROPPED (agent review round 1, F1). The host
    # drains its activity counters when it reports them, so the same words under
    # steps 1 and 3 are two separate interactions, and the typing and scrolling
    # notes carry no count to tell them apart. Printing the block again on every
    # step would cost ~150 characters a step for the standing ones (the user has
    # control, a sign-in is waiting); saying nothing told the agent the page had
    # been quiet since step 1. A repeat is therefore a short back-reference.
    blocks = [
        str(block.get("text") or "")
        for block in result.get("content") or []
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    own = (blocks[0] if blocks else "").splitlines()
    text = "\n".join(
        [
            own[0] if own else "",
            *(f"{_STEP_CONTINUATION}{line}" if line else "" for line in own[1:]),
        ]
    )
    notes: list[str] = []
    for block in blocks[1:]:
        note = block.strip()
        if not note:
            continue
        first = said.setdefault(note, index)
        if first != index:
            notes.append(  # i18n: ignore model-facing tool output
                f"(same note as step {first}, again)"
            )
            continue
        notes.extend(
            f"{_STEP_CONTINUATION}{line}" if _harness_shaped(line) else line
            for line in note.splitlines()
            if line
        )
    return text, notes


def _stop_line(index: int, total: int, *, ran: bool | None) -> str:
    """The line that ends a stopped sequence, carrying what to do next."""
    # The remedy is HERE, on the one line every stopped sequence prints, because
    # the generic notice an ``is_error`` result otherwise earns says "fix the
    # arguments and re-run" -- and re-running the cell replays the steps that
    # already ran: a field typed twice, a form submitted twice (agent review
    # round 1, F2). ``ran`` is whether step ``index`` itself took effect:
    # ``False`` for an error result or a not-run action, ``None`` when the call
    # raised and nobody knows.
    line = f"Stopped at step {index} of {total}; {total - index} not run."
    if ran is None:
        line += f" Step {index} raised, so check whether it ran before continuing."
    else:
        line += f" Continue from step {index}"
        line += "." if index == 1 else " — do not re-run the steps before it; they already ran."
    return line


def _call_steps(name: str, steps: Any, /) -> _StepResults:
    """Run a known sequence of calls to ONE tool, in order, stopping at the first failure."""
    # ``steps`` is a list of argument dicts; each is exactly what a single
    # ``tool(name, **step)`` call would take, including its own ``i``. Prints one
    # line per step that ran -- its number, its ``action``/``op`` when it has one,
    # and that step's own result text, its later lines indented -- and, when a
    # step stops the sequence, how many were left unrun and where to continue, so
    # the caller resumes from the right one. A note the tool attached is printed
    # under its step (see ``_step_report``). Returns the result dicts (``.ok``
    # says whether all of them ran).
    #
    # WHAT STOPS IT is the tool reporting an ERROR RESULT (or an action it says
    # was not run; see ``_step_stops``). This helper is generic and does not know
    # what "failed" means inside a tool's successful result: a ``bash`` step whose
    # command exits non-zero is a successful call, and the sequence carries on.
    #
    # WHY THIS EXISTS AT ALL, when a ``for`` loop over ``tool()`` already works:
    # piloting a page costs one model round trip per click, type and key press,
    # and the alternative that was designed first -- an ``actions`` list on the
    # ``browser`` tool, run inside that tool -- would have skipped everything the
    # loop does ABOVE a tool for each step but the first: the guardrail
    # checkpoint and every user rule, the approval tier and its card, the bridge
    # egress check, argument validation and intent sanitisation
    # (``harness/loop.py::_plan_call`` / ``_runner_result``). This helper adds no
    # execution path. Each step IS a ``tool()`` call and crosses that whole seam
    # with its own arguments, so a sequence can never do what one of its steps
    # alone would be refused.
    #
    # Two things are deliberately the harness's job rather than the cell's:
    #
    # * **Stopping.** A hand-written loop that forgets its ``break`` keeps
    # clicking after a refusal. Here the first result that is not a plain
    # success ends the sequence (see ``_step_stops``).
    # * **The report.** Printing whole result dicts costs 440-700 characters a
    # step; the text block is 46-270.
    #
    # EVERY step is checked before the first one runs -- that it is a dict of
    # string keys, and that its frame can be sent at all (JSON-serialisable,
    # under the bridge's size limit): a malformed third step must not leave two
    # actions done and the rest abandoned. What cannot be known in advance is a
    # call that RAISES (the bridge closing mid-sequence); that still prints the
    # stop line before the exception leaves, so the count of unrun steps is never
    # lost with it.
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("tool.steps takes a non-empty list of argument dicts, one per step")
    request_id = _active_bridge_request()
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict) or not all(isinstance(key, str) for key in step):
            raise ValueError(
                f"tool.steps: step {index} must be a dict of that call's arguments, "
                f"not {type(step).__name__}"
            )
        try:
            # A placeholder call id of the real one's length: the size check is
            # then the one the call itself will pass.
            _tool_call_frame(request_id, name, step, "0" * 32)
        except (TypeError, ValueError) as exc:
            raise type(exc)(
                f"tool.steps: step {index} cannot be sent ({exc}); nothing ran"
            ) from exc
    total = len(steps)
    results = _StepResults(total)
    #: Each note block already printed, by the step that first carried it.
    said: dict[str, int] = {}
    for index, step in enumerate(steps, 1):
        label = step.get("action") or step.get("op")
        # ``split`` so a label cannot break the head line it sits on.
        label = " ".join(label.split()) if isinstance(label, str) else ""
        head = f"{index} {label}" if label else str(index)
        try:
            call_id, result = _bridge_tool_call(name, step)
        except Exception as exc:
            print(f"{head} RAISED: {type(exc).__name__}")  # i18n: ignore model-facing tool output
            print(_stop_line(index, total, ran=None))
            raise
        results.append(result)
        text, notes = _step_report(result, index, said)
        failed = bool(result.get("is_error"))
        printed = False
        try:
            if _step_stops(result):
                # ``STOPPED`` rather than ``FAILED`` for the one non-error stop:
                # the step's own text says what happened, and calling a
                # successful reopen a failure would send the reader looking for
                # an error.
                print(f"{head} {'FAILED' if failed else 'STOPPED'}: {text}")
            else:
                print(f"{head}: {text}")
            for note in notes:
                print(note)
            if _step_stops(result):
                print(_stop_line(index, total, ran=False))
            # Only what reached the cell's own captured stdout, whole, counts as
            # said: a cell that redirected ``sys.stdout`` printed nothing the
            # agent will read.
            printed = sys.stdout is _CELL_STDOUT and not getattr(_CELL_STDOUT, "truncated", False)
        finally:
            if failed:
                # After the attempt to print, so the record says whether the
                # agent has this failure in front of it already; in a
                # ``finally`` so a print that raised still leaves the record.
                _record_tool_failure(name, call_id, result, printed=printed)
        if _step_stops(result):
            break
    return results


# ``tool.steps`` rather than a second name in the cell's namespace: ``tool`` and
# ``display`` are rebound on every request, so each reserved name there is one a
# cell can no longer keep a variable under, and ``steps`` is exactly what a cell
# would call its own list. ``setattr`` because a function object has no declared
# attributes for a type checker to find.
setattr(_call_tool, "steps", _call_steps)  # noqa: B010


# ---------------------------------------------------------------------------
# Disclosure-gated redaction of subprocess argv in error rendering
# ---------------------------------------------------------------------------
# A cell that spawns a subprocess routinely puts a credential in argv
# (``curl -H "Authorization: Bearer …"``, ``psql <dsn>``, ``mongosh <uri>``).
# Python re-renders that argv when the spawn fails and nobody told it which
# argument is a secret: ``CalledProcessError.__str__`` and
# ``TimeoutExpired.__str__`` interpolate ``self.cmd``, and ``format_exception``
# writes the whole ``Command '[...]'`` into the traceback. That traceback is the
# model-visible tool result, so the credential lands in the transcript even
# though the model asked for none of it. A timing-out child is the worst case:
# there is no output, so the argv is the entire content of the error.
#
# The guard is PRIOR-DISCLOSURE gating, not secret detection — guessing which
# argv elements "look like" secrets fails in both directions. An argument is
# re-rendered only when its exact bytes already appear in code the model itself
# wrote in this kernel; those bytes are already in the transcript, so echoing
# them discloses nothing new. Anything else — a value read from the
# environment, a file, or a session credential — is replaced by its length
# alone, ``<redacted:71c>``, which keeps the argument count and the failure
# shape without carrying a single byte of the value (not even a digest, which
# would be a small partial oracle).
#
# Consequences, all deliberate:
#  - argv[0] is always rendered: an executable path is the most useful part of
#    a spawn failure and is not a credential.
#  - Nothing else about the failure changes — exception type, exit code,
#    timeout and captured stdout/stderr are untouched. Only the invocation is
#    filtered, and only in the UNCAUGHT rendering; a cell that catches the
#    error and prints ``e.cmd`` is making an explicit choice and still sees it.
#  - An all-disclosed command line comes back byte-identical, so the guard is
#    invisible for ordinary failures like ``['git', 'status']``.
#  - A value assembled at runtime reads as undisclosed even when its halves
#    are in the source. That over-redacts a computed path; safe direction.
#
# The ledger is fed cell source AS EXECUTED, so a literal written in cell 1 can
# reach argv in cell 5 and still count as disclosed. Retention is bounded; an
# evicted entry only costs fidelity (over-redaction), never safety. Mirrors the
# TypeScript policy in ``omp`` (utils/argv-disclosure.ts); the
# ``<redacted:<N>c>`` shape must stay in sync with it.

#: Cell sources retained for disclosure checks, newest last.
_LEDGER_MAX_ENTRIES = 64
#: Total bytes of retained cell source. Bounds a long-lived kernel's ledger.
_LEDGER_MAX_BYTES = 256 * 1024


class _ArgvDisclosureLedger:
    """Bounded record of the code a model has run in one kernel.

    Decides whether re-rendering a string discloses anything new. Retention is
    bounded because a long session's cell history is otherwise unbounded.
    """

    def __init__(self) -> None:
        self._entries: list[str] = []
        self._bytes = 0

    def record(self, source: str) -> None:
        """Record cell source as disclosed to the transcript."""
        if not source:
            return
        self._entries.append(source)
        self._bytes += len(source)
        while len(self._entries) > _LEDGER_MAX_ENTRIES or (
            self._bytes > _LEDGER_MAX_BYTES and len(self._entries) > 1
        ):
            self._bytes -= len(self._entries.pop(0))

    def discloses(self, text: str) -> bool:
        """True when ``text``'s exact bytes already appear in recorded source.

        Substring containment is the right test and not a weakening: a match
        means those bytes are literally present in code the model wrote.
        """
        if not text:
            return True
        return any(text in entry for entry in self._entries)


#: One ledger per kernel process; the worker is single-threaded over stdin.
_ARGV_LEDGER = _ArgvDisclosureLedger()


def _redacted_arg(value: str) -> str:
    """Length-only placeholder for an undisclosed argument."""
    # Space-free so it reads as one token inside a rendered command line, and
    # length-only so it carries no bytes of the value — not even a digest.
    return f"<redacted:{len(value)}c>"


def _redact_cmd_arg(arg: Any, seen_first: list[bool]) -> str:
    """Render one ``cmd`` element, redacting it when the ledger has not seen it."""
    # ``seen_first`` is a one-element cell so argv[0] is preserved verbatim (see
    # the module comment) without exposing the index here.
    text = arg if isinstance(arg, str) else str(arg)
    if not seen_first[0]:
        seen_first[0] = True
        return text
    return text if _ARGV_LEDGER.discloses(text) else _redacted_arg(text)


def _redact_cmd(cmd: Any) -> Any:
    """Return ``cmd`` (list or string) with undisclosed arguments redacted."""
    # A list is rebuilt element-wise; a string is split with ``shlex`` so a
    # quoted argument stays one piece (quote awareness is fidelity, not safety:
    # without it ``sh -c 'exit 3'`` half-redacts an innocent line). A string
    # ``shlex`` cannot parse (one unbalanced quote from the normal case) is
    # ledger-gated whole: if its exact bytes appear in the model's source they
    # are already disclosed; otherwise it collapses to a single ``<redacted:Nc>``
    # rather than being rendered verbatim with the secret inside.
    seen = [False]
    if isinstance(cmd, (list, tuple)):
        return [_redact_cmd_arg(a, seen) for a in cmd]
    if isinstance(cmd, str):
        try:
            parts = shlex.split(cmd)
        except ValueError:
            return cmd if _ARGV_LEDGER.discloses(cmd) else _redacted_arg(cmd)
        return " ".join(_redact_cmd_arg(a, seen) for a in parts)
    return cmd


def _redact_process_exception(exc: BaseException) -> None:
    """Redact a process-invocation exception's argv in place before formatting."""
    # Gating matters: this must never touch an ordinary error. It fires only for
    # the two stdlib types that embed argv — ``CalledProcessError`` and
    # ``TimeoutExpired`` — whose ``.cmd`` attribute carries the invocation.
    if not isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
        return
    cmd = getattr(exc, "cmd", None)
    if cmd is None:
        return
    redacted = _redact_cmd(cmd)
    if redacted is cmd or redacted == cmd:
        return
    with contextlib.suppress(Exception):
        exc.cmd = redacted  # type: ignore[attr-defined]


def _redact_process_exception_chain(exc: BaseException) -> None:
    """Redact argv in ``exc`` AND every process error in its context/cause chain."""
    # ``format_exception`` renders the WHOLE ``__context__``/``__cause__`` chain,
    # so redacting only the outermost exception leaks a secret embedded in an
    # inner one — ``except CalledProcessError as e: raise RuntimeError(str(e))``
    # puts the undisclosed argv in the traceback twice. The walk is iterative
    # with a visited set so a cyclic chain (``raise ... from`` pointing back)
    # terminates instead of hanging.
    visited: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        _redact_process_exception(current)
        stack.append(current.__cause__)
        # __context__ is the implicit chain (an exception raised while handling
        # another); it is what a bare ``raise`` inside ``except`` produces.
        stack.append(current.__context__)
        # format_exception renders ExceptionGroup LEAVES, so a CalledProcessError
        # raised inside an asyncio.TaskGroup task is rendered too — and leaks
        # argv if the walk stops at the group. Descend into .exceptions under
        # the same visited set. BaseExceptionGroup carries the attribute; a
        # plain exception simply does not, hence the getattr default.
        stack.extend(getattr(current, "exceptions", ()))


_REPR = reprlib.Repr()
_REPR.maxstring = 4096
_REPR.maxother = 4096
_REPR.maxlist = 100
_REPR.maxtuple = 100
_REPR.maxdict = 100


def _looser_repr(base: reprlib.Repr) -> reprlib.Repr:
    """``base`` with every numeric cap one notch looser, for detecting a cut."""
    # Derived by walking ``base``'s own attributes rather than from a list of
    # caps somebody has to remember: a cap that arrived with a newer ``reprlib``
    # (``maxdeque``, ``maxarray``, …) would otherwise leave the truncation flag
    # blind to exactly the value shape it was added for. Every cap stays A CAP,
    # so one detector render is bounded by cap+1 characters/items/levels and can
    # never expand a huge value.
    looser = reprlib.Repr()
    for attribute in dir(base):
        limit = getattr(base, attribute, None)
        if attribute.startswith("max") and isinstance(limit, int) and not isinstance(limit, bool):
            setattr(looser, attribute, limit + 1)
    return looser


#: The truncation detector for the code-memory walk (see ``_render_value``).
_REPR_DETECTOR = _looser_repr(_REPR)


class _CappedTextIO(io.TextIOBase):
    """Text sink retaining at most ``limit`` chars while reporting all writes
    successful, so user code cannot distinguish it from StringIO."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._parts: list[str] = []
        self._used = 0
        self.truncated = False

    def writable(self) -> bool:
        return True

    def write(self, value: str) -> int:
        text = str(value)
        remaining = self.limit - self._used
        if remaining > 0:
            kept = text[:remaining]
            self._parts.append(kept)
            self._used += len(kept)
        if len(text) > max(remaining, 0):
            self.truncated = True
        return len(text)

    def getvalue(self) -> str:
        body = "".join(self._parts)
        return body + (TRUNCATED_MARKER if self.truncated else "")


class _DisplaySink:
    """Bounded list-shaped display channel (the wire contract stays list[str])."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.items: list[str] = []
        self.used = 0
        self.truncated = False

    def add(self, value: str) -> None:
        remaining = self.limit - self.used
        if remaining <= 0:
            self.truncated = True
            return
        kept = value[:remaining]
        self.items.append(kept)
        self.used += len(kept)
        if len(value) > remaining:
            self.truncated = True

    def finish(self) -> list[str]:
        if self.truncated:
            self.items.append("[…display output truncated before protocol serialization]")
        return self.items


class _ImageSink:
    """Per-cell bounded image channel for ``show_image()``.

    Lifecycle matches :class:`_DisplaySink`: freshly instantiated per request in
    ``_handle`` and closed in ``finally:`` so stale references or detached
    threads from an earlier cell cannot leak images into a later response.
    """

    def __init__(
        self,
        max_count: int = IMAGE_MAX_COUNT,
        max_raw_bytes: int = IMAGE_MAX_RAW_BYTES,
        ipc_budget_bytes: int = IMAGE_IPC_BUDGET_BYTES,
    ) -> None:
        self.max_count = max_count
        self.max_raw_bytes = max_raw_bytes
        self.ipc_budget_bytes = ipc_budget_bytes
        self.items: list[dict[str, Any]] = []
        self._ipc_bytes = 2  # JSON array brackets "[]"
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def is_full(self) -> bool:
        return len(self.items) >= self.max_count

    def remaining_raw_budget(self, caption: str, max_edge: int | None) -> int:
        """Largest raw byte length whose encoded JSON entry fits the IPC budget."""
        # Exact overhead of the entry excluding base64 bytes (plus comma/space).
        shell = {"data_b64": "", "caption": caption, "max_edge": max_edge}
        overhead = len(json.dumps(shell).encode("utf-8")) + 2
        remaining_b64 = self.ipc_budget_bytes - self._ipc_bytes - overhead
        if remaining_b64 <= 0:
            return 0
        # Base64 encodes every 3 raw bytes into 4 ASCII bytes (rounded up).
        return (remaining_b64 // 4) * 3

    def add(self, raw: bytes, caption: str, max_edge: int | None) -> tuple[bool, int]:
        """Append one captured image if within count and IPC budget.

        Returns ``(accepted, slot_index_1_based)``.
        """
        if self._closed:
            raise RuntimeError(
                "show_image() reference expired; call show_image() directly in the current cell."
            )
        if len(self.items) >= self.max_count:
            return False, len(self.items)
        data_b64 = base64.b64encode(raw).decode("ascii")
        entry: dict[str, Any] = {
            "data_b64": data_b64,
            "caption": caption,
            "max_edge": max_edge,
        }
        entry_bytes = len(json.dumps(entry).encode("utf-8")) + (2 if self.items else 0)
        if self._ipc_bytes + entry_bytes > self.ipc_budget_bytes:
            return False, len(self.items)
        self.items.append(entry)
        self._ipc_bytes += entry_bytes
        return True, len(self.items)

    def add_path(self, path: str, caption: str, max_edge: int | None) -> tuple[bool, int]:
        """Append a validated local regular-file image path for parent-side decode."""
        if self._closed:
            raise RuntimeError(
                "show_image() reference expired; call show_image() directly in the current cell."
            )
        if len(self.items) >= self.max_count:
            return False, len(self.items)
        entry: dict[str, Any] = {
            "path": path,
            "caption": caption,
            "max_edge": max_edge,
        }
        entry_bytes = len(json.dumps(entry).encode("utf-8")) + (2 if self.items else 0)
        if self._ipc_bytes + entry_bytes > self.ipc_budget_bytes:
            return False, len(self.items)
        self.items.append(entry)
        self._ipc_bytes += entry_bytes
        return True, len(self.items)

    def close(self) -> None:
        self._closed = True

    def finish(self) -> list[dict[str, Any]]:
        return list(self.items)


def _try_shrink_image_for_ipc(
    raw: bytes,
    target_bytes: int,
    *,
    max_edge_hint: int | None = None,
    default_edge: int | None = None,
) -> tuple[bytes | None, bool]:
    """Lazily downscale/re-encode an oversized (>3 MiB) image using Pillow."""
    # Returns ``(shrunk_bytes_or_none, pil_available)`` so ``show_image()`` can
    # strictly gate its ``{"path": ...}`` parent-decode fallback on Pillow being
    # absent (``pil_available is False``), rather than swallowing corrupt-image
    # decode errors or IPC budget exhaustion in Pillow-equipped workers.
    #
    # Only called when a valid source exceeds ``target_bytes`` (never on the
    # normal ``<= 3 MiB`` path), so workers that never send oversized images pay
    # zero Pillow import cost and preserve original bytes verbatim for parent
    # ``source_sha256`` hashing.
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None, False

    if target_bytes <= 0:
        return None, True

    try:
        with Image.open(io.BytesIO(raw)) as opened:
            width, height = opened.size
            if width <= 0 or height <= 0 or width * height > _IMAGE_SHRINK_MAX_PIXELS:
                return None, True
            opened.load()
            image = ImageOps.exif_transpose(opened)
    except Exception:  # noqa: BLE001 — unreadable/corrupt bytes fall back to caller's error
        return None, True

    if max_edge_hint is None:
        base_default = (
            max(_IMAGE_SHRINK_MIN_EDGE, min(default_edge, _IMAGE_SHRINK_MAX_EDGE))
            if default_edge is not None
            else _IMAGE_SHRINK_DEFAULT_EDGE
        )
        if image.height > image.width and image.height >= 1300:
            base_edge = max(base_default, _IMAGE_SHRINK_HIGH_DPI_EDGE)
        else:
            base_edge = base_default
    else:
        base_edge = max(_IMAGE_SHRINK_MIN_EDGE, min(max_edge_hint, _IMAGE_SHRINK_MAX_EDGE))

    edges: list[int] = [base_edge]
    for fallback in (1280, 1024, 896, 768, 512, 384, _IMAGE_SHRINK_MIN_EDGE):
        if fallback < base_edge:
            edges.append(fallback)

    for edge in edges:
        cur = image
        long_edge = max(cur.size)
        if long_edge > edge:
            scale = edge / long_edge
            new_size = (max(1, round(cur.width * scale)), max(1, round(cur.height * scale)))
            cur = cur.resize(new_size, Image.Resampling.LANCZOS)

        has_alpha = cur.mode in ("RGBA", "LA", "PA", "RGBa") or (
            cur.mode == "P" and "transparency" in cur.info
        )

        # Try lossless PNG first at the top edge so charts/diagrams stay crisp.
        if edge == base_edge:
            if cur.mode in ("L", "LA", "RGB", "RGBA"):
                png_img = cur
            elif has_alpha:
                png_img = cur.convert("RGBA")
            else:
                png_img = cur.convert("RGB")
            buf = io.BytesIO()
            try:
                png_img.save(buf, format="PNG", optimize=True)
                encoded = buf.getvalue()
                if len(encoded) <= target_bytes:
                    return encoded, True
            except Exception:  # noqa: BLE001
                pass

        # Fall back to JPEG (compositing alpha onto white so transparent plots
        # never render onto black).
        if has_alpha:
            rgba = cur.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.getchannel("A"))
            jpeg_img = flat
        elif cur.mode not in ("L", "RGB"):
            jpeg_img = cur.convert("RGB")
        else:
            jpeg_img = cur

        for quality in (85, 75, 60):
            buf = io.BytesIO()
            try:
                jpeg_img.save(buf, format="JPEG", quality=quality, optimize=True)
                encoded = buf.getvalue()
                if len(encoded) <= target_bytes:
                    return encoded, True
            except Exception:  # noqa: BLE001
                continue
    return None, True


def _shrink_image_for_ipc(
    raw: bytes, target_bytes: int, *, max_edge_hint: int | None = None
) -> bytes | None:
    """Lazily downscale/re-encode an oversized (>3 MiB) image using Pillow."""
    shrunk, _pil_available = _try_shrink_image_for_ipc(
        raw, target_bytes, max_edge_hint=max_edge_hint
    )
    return shrunk


def _capture_image_bytes(source: Any, *, target_max_edge: int | None = None) -> bytes:
    """Capture raw image bytes from ``source`` immediately at call time."""
    # Reading files, snapshotting buffers, and encoding PIL/matplotlib objects
    # inside ``show_image()`` ensures temporary files deleted or objects mutated
    # before cell exit still deliver intact images to the parent. For duck-typed
    # ``PIL.Image.Image`` inputs, pre-shrinks oversized canvases before PNG
    # encoding so high-DPI renders never trip ``IMAGE_SOURCE_MAX_BYTES`` (16 MiB).
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        path_label = os.fsdecode(path)
        try:
            st = os.stat(path)
        except FileNotFoundError:
            raise FileNotFoundError(f"show_image: file not found: {path_label}") from None
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"show_image: path is not a regular file: {path_label}")
        if st.st_size > IMAGE_SOURCE_MAX_BYTES:
            raise ValueError(
                f"show_image: file too large ({st.st_size:,} bytes; "
                f"limit {IMAGE_SOURCE_MAX_BYTES:,} bytes): {path_label}"
            )
        with open(path, "rb") as handle:
            raw = handle.read(IMAGE_SOURCE_MAX_BYTES + 1)
        if not raw:
            raise ValueError(f"show_image: file is empty: {path_label}")
        if len(raw) > IMAGE_SOURCE_MAX_BYTES:
            raise ValueError(
                f"show_image: file too large (>{IMAGE_SOURCE_MAX_BYTES:,} bytes): {path_label}"
            )
        return raw

    if isinstance(source, (bytes, bytearray, memoryview)):
        nbytes = source.nbytes if isinstance(source, memoryview) else len(source)
        if nbytes == 0:
            raise ValueError("show_image: image bytes are empty")
        if nbytes > IMAGE_SOURCE_MAX_BYTES:
            raise ValueError(
                f"show_image: image bytes too large ({nbytes:,} bytes; "
                f"limit {IMAGE_SOURCE_MAX_BYTES:,} bytes)"
            )
        return bytes(source)

    # Duck-typed matplotlib.figure.Figure — checked without importing matplotlib.
    savefig = getattr(source, "savefig", None)
    if callable(savefig):
        buf = io.BytesIO()
        savefig(buf, format="png", bbox_inches="tight", dpi=150)
        raw = buf.getvalue()
        if not raw:
            raise ValueError("show_image: figure savefig() produced empty output")
        if len(raw) > IMAGE_SOURCE_MAX_BYTES:
            raise ValueError(
                f"show_image: rendered figure too large ({len(raw):,} bytes; "
                f"limit {IMAGE_SOURCE_MAX_BYTES:,} bytes)"
            )
        return raw

    # Duck-typed PIL.Image.Image — checked without eagerly importing PIL.
    save = getattr(source, "save", None)
    if callable(save) and hasattr(source, "size"):
        work = source
        size = getattr(source, "size", None)
        if (
            isinstance(size, tuple)
            and len(size) == 2
            and isinstance(size[0], int)
            and isinstance(size[1], int)
        ):
            w, h = size
            if w <= 0 or h <= 0:
                raise ValueError(f"show_image: invalid image dimensions {w}x{h}")
            if w * h > _IMAGE_SHRINK_MAX_PIXELS:
                raise ValueError(
                    f"show_image: image pixel count {w * h:,} exceeds limit "
                    f"{_IMAGE_SHRINK_MAX_PIXELS:,}"
                )
            # Keep pre-encode PIL cap at _IMAGE_SHRINK_MAX_EDGE (1568px) rather
            # than downscaling early to 1024px so tall portrait documents (e.g.
            # 1654x2339) keep height >= 1300 for parent eval.py's 1280px
            # tall-doc resize while >16 MiB raw rasters stay under budget.
            del target_max_edge
            pre_edge = _IMAGE_SHRINK_MAX_EDGE
            if max(w, h) > pre_edge:
                copy_fn = getattr(source, "copy", None)
                if callable(copy_fn):
                    copied = copy_fn()
                    thumb_fn = getattr(copied, "thumbnail", None)
                    if callable(thumb_fn):
                        thumb_fn((pre_edge, pre_edge))
                        work = copied
        work_save = getattr(work, "save", save)
        buf = io.BytesIO()
        try:
            work_save(buf, format="PNG")
        except (OSError, ValueError):
            convert = getattr(work, "convert", None)
            if not callable(convert):
                raise
            buf = io.BytesIO()
            converted: Any = convert("RGB")
            converted.save(buf, format="PNG")
            work = converted
        raw = buf.getvalue()
        if not raw:
            raise ValueError("show_image: image save() produced empty output")
        if len(raw) > IMAGE_SOURCE_MAX_BYTES:
            # Shrink further only if the encoded PNG still exceeds the source cap.
            for step_edge in (1280, 1024, 768):
                cur_size = getattr(work, "size", None)
                copy_fn = getattr(work, "copy", None)
                if (
                    isinstance(cur_size, tuple)
                    and len(cur_size) == 2
                    and isinstance(cur_size[0], int)
                    and isinstance(cur_size[1], int)
                    and max(cur_size[0], cur_size[1]) > step_edge
                    and callable(copy_fn)
                ):
                    shrunk_img: Any = copy_fn()
                    thumb_fn = getattr(shrunk_img, "thumbnail", None)
                    if callable(thumb_fn):
                        thumb_fn((step_edge, step_edge))
                        sbuf = io.BytesIO()
                        try:
                            shrunk_img.save(sbuf, format="PNG")
                            sraw = sbuf.getvalue()
                            if sraw:
                                raw = sraw
                                work = shrunk_img
                        except (OSError, ValueError):
                            pass
                if len(raw) <= IMAGE_SOURCE_MAX_BYTES:
                    break
        if len(raw) > IMAGE_SOURCE_MAX_BYTES:
            mode = str(getattr(work, "mode", "") or "")
            info = getattr(work, "info", None)
            has_alpha = mode in ("RGBA", "LA", "PA", "RGBa") or (
                mode == "P" and isinstance(info, dict) and "transparency" in info
            )
            if not has_alpha:
                jpeg_work: Any = work
                if mode not in ("L", "RGB"):
                    convert = getattr(work, "convert", None)
                    if callable(convert):
                        jpeg_work = convert("RGB")
                jbuf = io.BytesIO()
                try:
                    jpeg_work.save(jbuf, format="JPEG", quality=88, optimize=True)
                    jraw = jbuf.getvalue()
                    if jraw:
                        raw = jraw
                except (OSError, ValueError):
                    pass
        if len(raw) > IMAGE_SOURCE_MAX_BYTES:
            raise ValueError(
                f"show_image: encoded image too large ({len(raw):,} bytes; "
                f"limit {IMAGE_SOURCE_MAX_BYTES:,} bytes)"
            )
        return raw

    raise TypeError(
        f"show_image: unsupported source type {type(source).__name__}; "
        "expected a file path, bytes/bytearray/memoryview, PIL Image, or matplotlib Figure"
    )


def _make_show_image(
    sink: _ImageSink, *, default_max_edge: int | None = None
) -> Callable[..., str]:
    """Per-request ``show_image`` builtin queuing model-visible images in ``sink``."""
    # Rebound on every request alongside ``display`` and ``tool`` so images from
    # cell N never leak into cell N+1 and stale aliases fail loudly once the cell
    # finishes.
    clamped_default_edge = (
        max(_IMAGE_SHRINK_MIN_EDGE, min(default_max_edge, _IMAGE_SHRINK_MAX_EDGE))
        if isinstance(default_max_edge, int)
        and not isinstance(default_max_edge, bool)
        and default_max_edge > 0
        else None
    )

    def show_image(source: Any, caption: str = "", *, max_edge: int | None = None) -> str:
        """Attach an image to this eval call's result for the model to inspect."""
        if threading.get_ident() != _EXECUTION_THREAD:
            raise RuntimeError("show_image() requires the foreground eval execution thread.")
        if _BACKGROUND_CELL:
            raise RuntimeError(
                "show_image() is unavailable in this eval context: a background kernel "
                "cannot attach images to a turn. Run this cell in the foreground, or save "
                "the image to a file and inspect it with read."
            )
        if sink.closed:
            raise RuntimeError(
                "show_image() reference expired; call show_image() directly in the current cell."
            )
        if max_edge is not None:
            if isinstance(max_edge, bool) or not isinstance(max_edge, int):
                raise TypeError(
                    f"show_image: max_edge must be a positive int or None, "
                    f"not {type(max_edge).__name__}"
                )
            if max_edge <= 0:
                raise ValueError(f"show_image: max_edge must be a positive int, got {max_edge}")

        if caption is None:
            clean_caption = ""
        else:
            # Scrub BEFORE newline-collapsing and slicing so a multi-line secret
            # (whose '\n' would become ' ') or a secret straddling the 512-char
            # boundary is redacted whole rather than altered or half-sliced past
            # the scrubber (S-1 / S-6). `_handle()` re-scrubs as defense-in-depth.
            scrubbed_caption = _scrub_secrets(str(caption))
            clean_caption = " ".join(scrubbed_caption.splitlines()).strip()
            if len(clean_caption) > IMAGE_CAPTION_CHAR_LIMIT:
                clean_caption = clean_caption[: IMAGE_CAPTION_CHAR_LIMIT - 1].rstrip() + "…"

        if sink.is_full():
            return (
                f"Image limit reached ({sink.max_count} images per eval call); "
                "skipped extra image. Combine visuals or inspect remaining images "
                "in a follow-up call."
            )

        raw = _capture_image_bytes(source, target_max_edge=max_edge)
        # Keep effective_max_edge as the caller's explicit max_edge (None unless
        # specified) so parent eval.py applies its tall-portrait 1280px default
        # (EVAL_IMAGE_TALL_DOC_EDGE) when default_image_max_edge=1024; pass
        # clamped_default_edge only to _try_shrink_image_for_ipc for >3 MiB IPC
        # downscaling.
        effective_max_edge = max_edge
        ipc_raw_cap = sink.remaining_raw_budget(clean_caption, effective_max_edge)
        effective_cap = min(sink.max_raw_bytes, ipc_raw_cap)

        if len(raw) > effective_cap:
            shrunk, pil_available = _try_shrink_image_for_ipc(
                raw,
                effective_cap,
                max_edge_hint=max_edge,
                default_edge=clamped_default_edge,
            )
            if shrunk is not None and len(shrunk) <= effective_cap:
                raw = shrunk
                if effective_max_edge is None:
                    # Preserve a worker-selected 1280px tall-doc edge across IPC
                    # so parent ``eval.py`` does not re-downscale a pre-shrunk
                    # tall portrait page a second time down to the lower base
                    # default edge.
                    try:
                        from PIL import Image as _PilImage

                        with _PilImage.open(io.BytesIO(raw)) as _im:
                            _edge = max(_im.size)
                        base_edge_floor = clamped_default_edge or _IMAGE_SHRINK_DEFAULT_EDGE
                        upper_edge = max(_IMAGE_SHRINK_HIGH_DPI_EDGE, base_edge_floor)
                        if _edge > base_edge_floor:
                            effective_max_edge = min(_edge, upper_edge)
                    except Exception:  # noqa: BLE001
                        pass
            elif (
                not pil_available
                and isinstance(source, (str, os.PathLike))
                and len(raw) <= IMAGE_SOURCE_MAX_BYTES
            ):
                # External Python workers may lack Pillow; pass the validated
                # regular-file path to parent ``eval.py`` (which runs in lop's
                # Pillow-equipped interpreter) to decode and downscale safely.
                real_path = os.path.realpath(os.fsdecode(os.fspath(source)))
                accepted, slot = sink.add_path(real_path, clean_caption, effective_max_edge)
                if not accepted:
                    return (
                        f"Image limit reached ({sink.max_count} images per eval call); "
                        "skipped extra image."
                    )
                suffix = f": {clean_caption}" if clean_caption else ""
                return f"Queued image {slot}/{sink.max_count} ({len(raw)} bytes){suffix}"
            elif len(raw) > sink.max_raw_bytes:
                raise ValueError(
                    f"show_image: image is {len(raw):,} bytes, exceeding the "
                    f"{sink.max_raw_bytes:,}-byte per-image limit and could not be "
                    "downscaled to fit"
                )
            else:
                return (
                    "Image IPC payload limit reached for this eval call; "
                    "skipped image to stay within protocol frame bounds."
                )

        accepted, slot = sink.add(raw, clean_caption, effective_max_edge)
        if not accepted:
            return (
                f"Image limit reached ({sink.max_count} images per eval call); "
                "skipped extra image."
            )
        suffix = f": {clean_caption}" if clean_caption else ""
        return f"Queued image {slot}/{sink.max_count} ({len(raw)} bytes){suffix}"

    return show_image


#: Filename stamped into compiled code so tracebacks name the tool's cell
#: instead of a real path the model never wrote (or worse, one it did).
_FILENAME = "<eval>"

#: The namespace docstring. The session is the one thing user code cannot
#: discover by guessing, so it is spelled out where ``help()`` and curious
#: models will find it.
NAMESPACE_DOC = """\
Persistent Python session.

State SURVIVES across calls: variables, imports and functions defined in one
call are still present in the next. The kernel runs in the session's working
directory. Use display(value) to show a value to the USER only — it is never
added to the model's context.

Use show_image(source, caption='', *, max_edge=None) in foreground calls to
return up to 4 images per call directly to the model's context. Accepts a file
path, bytes/bytearray/memoryview, PIL Image, or matplotlib Figure; max_edge
clamps to 256..1568px (default 1024px; 1280px for tall portrait pages).

secrets["NAME"] retrieves a stored secret from the encrypted long-term store
(`lop secret list` names them). The value stays in this process: it is scrubbed
out of stdout, stderr, display, show_image captions and the cell's result, so
use it directly in the call that needs it and never print it. `import secrets`
still gets the stdlib module, as usual.
"""


def _scrub_secrets(text: str) -> str:
    """Strip values retrieved through ``local_operator.secrets`` out of ``text``."""
    # The §6 sink for the eval surface. A cell that fetches a secret through the
    # library (design §5.3) holds real bytes in the worker; this is what keeps
    # them from riding stdout, stderr, a trailing expression, a ``display`` item
    # or a streaming frame into the model's transcript.
    #
    # **Checked through ``sys.modules`` rather than imported.** This function is
    # on the path of EVERY cell in every kernel, and the secrets runtime pulls
    # SQLite and the AES binding behind it. A worker that never touched a secret
    # must not pay that import. The check is also exactly correct rather than
    # merely cheap: if the module was never imported, nothing obtained a value
    # through it, so there is provably nothing to scrub.
    #
    # Failure here is swallowed on purpose — but it FAILS CLOSED. A scrubber that
    # raised would surface as a broken cell, and a scrubber that silently
    # returned the input would publish the secret. So an unexpected failure drops
    # the text entirely and says why, because losing output is recoverable (re-run
    # the cell) and leaking a credential is not.
    if not text:
        return text
    runtime = sys.modules.get("local_operator.secrets.runtime")
    if runtime is None:
        return text
    try:
        scrubbed = runtime.scrub(text)
    except BaseException:  # noqa: BLE001 — see the fail-closed note above
        return (
            "[output withheld: the secret redaction filter failed, and this worker "
            "has retrieved at least one secret value. Re-run the cell.]"
        )
    # R6: the scrubber's contract is "return a scrubbed string". Anything else
    # (a broken store returning a non-str) is an unexpected failure, and the
    # fail-closed rule above applies to it exactly as it does to a raise —
    # publishing ``text`` unscrubbed here would be the leak the guard exists
    # to stop.
    return (
        scrubbed
        if isinstance(scrubbed, str)
        else (
            "[output withheld: the secret redaction filter returned an unexpected "
            "result, and this worker has retrieved at least one secret value. "
            "Re-run the cell.]"
        )
    )


def _safe_repr(value: Any, *, renderer: reprlib.Repr | None = None) -> str:
    """``repr(value)`` that cannot raise, with retrieved secrets scrubbed."""
    # A user-defined ``__repr__`` is arbitrary code; one that raises would turn
    # a successful computation into a lost result, so the failure is reported
    # in-band instead.
    #
    # The scrub covers the case :class:`~local_operator.secrets.runtime.SecretValue`'s own
    # ``__repr__`` cannot: a secret nested inside a container,
    # whose repr is built by the CONTAINER (``[token]`` renders through
    # ``list.__repr__``, which calls ``repr`` on the element — that one is
    # covered — but ``"".join`` or an f-string inside a user ``__repr__`` is
    # not). Scrubbing the finished string catches every route at one point.
    #
    # ``renderer`` exists for the code-memory walk's truncation detector, which
    # renders the SAME value a second time with looser caps and compares: it has
    # to go through this function (rather than calling ``repr`` itself) or the
    # scrub would make an unscrubbed detector render look like a shortening.
    try:
        rendered = (renderer or _REPR).repr(value)
    except BaseException as exc:  # noqa: BLE001 — user code, any failure is data
        rendered = f"<unrepresentable result: {type(exc).__name__}: {exc}>"
    return _scrub_secrets(rendered)


def _make_display(sink: _DisplaySink) -> Callable[..., None]:
    """The per-request ``display`` builtin, appending formatted values to"""
    # ``sink``.
    #
    # Rebound on every request so the sink is per-call: a value displayed in
    # call N must not reappear in call N+1's response, the same way stdout from
    # call N does not.

    def display(value: Any, *more: Any) -> None:
        sink.add(_safe_repr(value))
        for extra in more:
            sink.add(_safe_repr(extra))

    return display


def _split_trailing_expression(code: str) -> tuple[ast.Module, ast.Expression | None]:
    """``(module_of_all_but_last, expression_of_last | None)``."""
    # Compiling the whole source would make ``x = 1`` evaluate to ``None`` even
    # when the model clearly means the notebook-repl contract, and ``eval``-ing
    # the whole source would reject statements outright. Splitting the parsed
    # tree keeps both: statements run via ``exec``, and a trailing expression is
    # returned via ``eval``. A re-``compile`` of already-located AST nodes needs
    # no ``fix_missing_locations`` — parsing attached the locations.
    tree = ast.parse(code, filename=_FILENAME, mode="exec")
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return tree, None
    trailing = tree.body[-1]
    head = ast.Module(body=tree.body[:-1], type_ignores=[])
    return head, ast.Expression(body=trailing.value)


_WORKER_REALPATH = os.path.realpath(__file__)
_SYSTEM_PYTHON_PATH = "/usr/bin/python3"
_TOP_PKG_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SYSTEM_PY_MOD_CACHE: dict[str, bool] = {}
_WORKER_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None


def _run_worker_coro(coro: Any) -> Any:
    """Drive a top-level ``await`` cell coroutine on a lazy persistent loop."""
    # The loop is created ONLY when a cell compiles with ``CO_COROUTINE`` so pure
    # sync cells pay 0 ms overhead and can call ``asyncio.run(...)`` unimpeded.
    global _WORKER_ASYNC_LOOP
    try:
        if _WORKER_ASYNC_LOOP is None or _WORKER_ASYNC_LOOP.is_closed():
            _WORKER_ASYNC_LOOP = asyncio.new_event_loop()
        return _WORKER_ASYNC_LOOP.run_until_complete(coro)
    except BaseException:
        try:
            coro.close()
        except Exception:
            pass
        raise


def _system_python_has_module(top_pkg: str) -> bool:
    """Cached, bounded probe for whether ``top_pkg`` exists in ``/usr/bin/python3``."""
    if not _TOP_PKG_RE.fullmatch(top_pkg):
        return False
    cached = _SYSTEM_PY_MOD_CACHE.get(top_pkg)
    if cached is not None:
        return cached
    try:
        if not os.path.isfile(_SYSTEM_PYTHON_PATH) or os.path.realpath(
            _SYSTEM_PYTHON_PATH
        ) == os.path.realpath(sys.executable):
            _SYSTEM_PY_MOD_CACHE[top_pkg] = False
            return False
        proc = subprocess.run(
            [
                _SYSTEM_PYTHON_PATH,
                "-c",
                "import importlib.util, sys; "
                "sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)",
                top_pkg,
            ],
            capture_output=True,
            timeout=0.3,
            check=False,
        )
        found = proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        found = False
    _SYSTEM_PY_MOD_CACHE[top_pkg] = found
    return found


def _strip_internal_frames(tb: Any) -> Any:
    """Drop leading internal ``eval_worker.py`` frames from a traceback chain."""
    # Advances past leading ``eval_worker.py`` wrapper frames (and, when invoked
    # from an outer caller such as a test harness, advances straight to the
    # ``<eval>`` user frame if an ``eval_worker.py`` frame directly precedes it).
    # Always keeps at least the innermost frame so tracebacks are never empty.
    while tb is not None and tb.tb_next is not None:
        frame_file = tb.tb_frame.f_code.co_filename
        if frame_file and os.path.realpath(frame_file) == _WORKER_REALPATH:
            tb = tb.tb_next
        else:
            break
    # If an outer caller frame sits above internal eval_worker.py -> <eval>,
    # drop the wrapper chain down to the first <eval> frame.
    cur = tb
    saw_worker = False
    while cur is not None and cur.tb_next is not None:
        frame_file = cur.tb_frame.f_code.co_filename
        if frame_file and os.path.realpath(frame_file) == _WORKER_REALPATH:
            saw_worker = True
        elif saw_worker and frame_file == _FILENAME:
            return cur
        cur = cur.tb_next
    if saw_worker and cur is not None and cur.tb_frame.f_code.co_filename == _FILENAME:
        return cur
    return tb


def _format_error(exc: BaseException) -> str:
    """One error string per failure kind."""
    # Compile errors get exception-only formatting: a traceback whose only
    # frame is the worker's own ``exec`` adds noise, not information, and the
    # model can fix a syntax error from the message alone. Runtime failures
    # keep the traceback — stripping leading ``eval_worker.py`` wrapper frames so
    # the frames name the user's own lines directly.
    if isinstance(exc, SyntaxError):
        return "".join(traceback.format_exception_only(type(exc), exc)).strip()
    # Redact embedded subprocess argv BEFORE the traceback is rendered: the
    # exception's ``__str__`` interpolates ``cmd`` at format time, so this is
    # the single choke point. ``CalledProcessError.__str__`` reads ``self.cmd``
    # fresh, and ``TimeoutExpired.__str__`` likewise, so rewriting the
    # attribute is what the formatted output reflects. The whole context/cause
    # chain is walked because format_exception renders all of it.
    _redact_process_exception_chain(exc)
    tb = _strip_internal_frames(exc.__traceback__)
    formatted = "".join(traceback.format_exception(type(exc), exc, tb)).strip()
    if isinstance(exc, ModuleNotFoundError) and isinstance(exc.name, str) and exc.name:
        top_pkg = exc.name.split(".", 1)[0]
        if _system_python_has_module(top_pkg):
            formatted += (
                f"\n[Hint: '{top_pkg}' is not installed in eval's Python "
                f"({sys.version_info.major}.{sys.version_info.minor}), but IS available "
                "in /usr/bin/python3 — run via bash with /usr/bin/python3.]"
            )
    if _READONLY_SANDBOX_MODE is not None and isinstance(exc, PermissionError):
        raw_msg = str(exc)
        if "read-only eval:" not in raw_msg:
            raw_fname = getattr(exc, "filename", None)
            fname_str = os.fsdecode(raw_fname) if isinstance(raw_fname, (str, bytes)) else ""
            probe_targets = (fname_str, raw_msg)
            if any(
                (
                    "/tmp/systemd-private-" in target
                    or target.startswith(("/proc/", "/sys/", "/root/"))
                    or target in ("/proc", "/sys", "/root")
                    or "'/proc/" in target
                    or "'/sys/" in target
                    or "'/root/" in target
                    or '"/proc/' in target
                    or '"/sys/' in target
                    or '"/root/' in target
                )
                for target in probe_targets
                if target
            ):
                formatted += (
                    "\nNote: OS-level EACCES on root-owned directory; skip unreadable entries "
                    "via os.walk(root, onerror=lambda e: None) or try/except PermissionError."
                )
    return formatted


def _execute(namespace: dict[str, Any], code: str) -> str | None:
    """Run ``code`` in ``namespace``; return the trailing expression's repr."""
    # Supports top-level ``await`` via ``ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`` on a
    # lazily created worker-scoped event loop (zero overhead on pure sync cells).
    #
    # ``BaseException`` is deliberate: user code calling ``sys.exit()`` or
    # raising ``KeyboardInterrupt`` is a reportable error, not a reason to tear
    # down a session whose earlier state is still valuable. (Fatal signals and
    # ``os._exit`` cannot be caught here at all — that is the tool's crash
    # path, and it says so honestly.)
    head, trailing = _split_trailing_expression(code)
    head_code = compile(head, _FILENAME, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    if head_code.co_flags & inspect.CO_COROUTINE:
        _run_worker_coro(eval(head_code, namespace))
    else:
        exec(head_code, namespace)
    if trailing is None:
        return None
    trailing_code = compile(trailing, _FILENAME, "eval", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    value = eval(trailing_code, namespace)
    if (trailing_code.co_flags & inspect.CO_COROUTINE) and inspect.iscoroutine(value):
        value = _run_worker_coro(value)
    if isinstance(value, _StepResults):
        # ``tool.steps(...)`` as the cell's last statement is the common way to
        # call it, and it has already printed its whole report (one line per
        # step, and where it stopped). Echoing the return value as well is the
        # same fact a second time on every batched call.
        return None
    return _safe_repr(value)


def _ledger_values() -> tuple[str, ...]:
    """Values retrieved through ``local_operator.secrets``, for a stream masker."""
    # Empty when that module was never imported — the same ``sys.modules`` check
    # :func:`_scrub_secrets` makes, and exactly correct for the same reason: nothing
    # obtained a value through a module that was never loaded, so there is provably
    # nothing to hold back.
    #
    # Raises when the module IS loaded and its ledger cannot be read. That is
    # deliberate and the caller must treat it as a fault: an empty list here would
    # mean "no values to mask", which is the one reading that publishes a secret
    # the session is holding.
    runtime = sys.modules.get("local_operator.secrets.runtime")
    if runtime is None:
        return ()
    return tuple(runtime.registered_values())


#: What a streamed frame carries when the withheld flag is set, so the operator
#: reading the job tail can tell "this cell prints nothing" from "this cell's
#: output could not be vouched for". The notice speaks for the settled result
#: CONDITIONALLY, because this fault can take that result with it: the flag is
#: set by a ledger read that raised, and :func:`_scrub_secrets` walks the SAME
#: ledger at settle, so when that read fails there too the settled text is the
#: ``Re-run the cell`` notice and the cell's output never arrives. The reader is
#: a model polling ``jobs(op='peek')``: one that reads this as a lost result
#: cancels a job that would have delivered, so the common case — the read
#: recovers and the result arrives filtered — is stated rather than promised.
#:
#: The trailing newline is load-bearing. Frames are appended to a job's shared
#: tail as raw text (``JobManager.append_output``), so a stdout notice and a
#: stderr notice would otherwise run together into one unreadable line. The
#: notice is 159 characters before that newline, inside the 200-character
#: progress-line cut in :mod:`local_operator.tools.eval`.
_WITHHELD_FRAME_TEXT = (
    "[live output withheld: the secret redaction filter failed. The result is "
    "filtered by a second pass when the run finishes, and withheld if that "
    "pass fails too.]\n"
)


class _StreamingTextIO(_CappedTextIO):
    """A capped sink that also forwards each write to the parent immediately.

    Plain ``_CappedTextIO`` only surrenders its contents in the final response,
    which is correct for a short call and useless for a long one: a training
    loop printing an epoch a minute would show nothing for an hour and then
    everything at once. When a request asks to stream, each write is ALSO
    emitted as its own protocol frame so the parent can publish it to the
    job's peek buffer while the code is still running.

    It still caps and still accumulates: the final response stays byte-for-byte
    what a non-streaming run would produce, so streaming changes only WHEN the
    parent learns something, never WHAT it ends up with.

    **The frames are masked through a WINDOW, not per write.** Masking each write
    on its own publishes a value split across two writes in two unmasked halves —
    neither half matches, because neither half is the value — and the parent
    appends the frames to a background job's tail, which ``jobs(op='peek')``
    JOINS back into the single string the model reads. So the frames go through
    :class:`~local_operator.redaction_shapes.StreamMasker`, which publishes only
    what is decidable and holds a bounded tail back (see that class for the bound
    and for what it does not cover). ``release_held`` publishes the tail; the
    settled response carries the whole text either way.
    """

    def __init__(self, limit: int, emit: Callable[[str], None]) -> None:
        super().__init__(limit)
        self._emit = emit
        #: ``None`` until a ledger read fails; sticky, like the bash pipe
        #: filter's withheld flag and for the same reason — once the value set
        #: cannot be vouched for, no later frame may be published either.
        self._withheld = False
        try:
            self._masker: StreamMasker | None = StreamMasker(_ledger_values())
        except BaseException:  # noqa: BLE001 — see the fault contract below
            self._masker = None

    def write(self, value: str) -> int:
        written = super().write(value)
        if value:
            # SCRUBBED HERE TOO, not only in the final response. A streaming
            # frame reaches `jobs(op='peek')` and the live card while the cell
            # is still running, so a secret printed by a long-running cell
            # would paint in the live view for as long as the cell ran even
            # though the final response redacted it. Same hole as the bash
            # pipe filter, same fix.
            #
            # A failure to emit must never break the user's code, which is what
            # an exception raised inside ``print`` would do. The frame is
            # advisory; the authoritative copy rides the final response.
            with contextlib.suppress(Exception):
                published = self._mask(value)
                if published:
                    self._emit(published)
        return written

    def _mask(self, value: str) -> str:
        """The text this write may contribute to a frame, masker applied."""
        # Refresh-then-push, in that order and per write: a cell may retrieve a
        # value BETWEEN two writes (``t = secrets["T"]`` then ``print(t)``), so a
        # value set read once when the sink was built would be blind to the very
        # value the masker exists to catch. The read is behind the same
        # ``sys.modules`` deferral ``_scrub_secrets`` uses, so a worker that never
        # touched a secret pays nothing here.
        #
        # A ledger that cannot be read withholding the frame is the FAIL-CLOSED
        # direction: losing a progress frame costs the live view, publishing one
        # would cost a credential.
        if self._withheld:
            return ""
        try:
            current = _ledger_values()
        except BaseException:  # noqa: BLE001 — deliberate fail-closed path
            self._withheld = True
            return _WITHHELD_FRAME_TEXT
        if self._masker is None:
            return ""
        self._masker.refresh(current)
        return self._masker.push(value)

    def release_held(self) -> None:
        """Release the held tail as one last frame, if any is still held.

        Called once the cell has finished. Without it the tail the window held
        back is never published, and a streamed cell would silently lose its
        final bytes from the live view — the window delays publication, it must
        not drop it. The settled response is unaffected either way.
        """
        if self._withheld or self._masker is None:
            return
        with contextlib.suppress(Exception):
            tail = self._masker.push("", final=True)
            if tail:
                self._emit(tail)


#: Per-cell write candidate sink mapping resolved path -> pre-syscall
#: ``(mtime_ns, size)`` (``None`` when absent/non-regular before the syscall),
#: populated by ``_cell_write_observer`` (PEP 578). ``None`` outside ``_execute``
#: so an idle audit hook is a single global read and return.
_CELL_WRITE_SINK: dict[str, tuple[int, int] | None] | None = None
_CELL_RENAME_DESTS: set[str] = set()
_CELL_WRITE_OBSERVER_INSTALLED = False
_AUDIT_SINK_NULL_DEVICES = frozenset({"/dev/null", "/dev/zero"})


def _handle(namespace: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    """Execute one request and build its response mapping."""
    # S-6: immediately pop ephemeral session credentials out of the request dict
    # BEFORE any dispatch or user code runs so they cannot linger on ``request``
    # or leak into a variables-list call or traceback.
    raw_session_creds = request.pop("session_credentials", None)
    if request.get("op") == "variables":
        # Dispatched BEFORE the display/tool rebinding, the argv-ledger record and
        # the ``_ACTIVE_BRIDGE`` assignment below, and it must stay that way:
        # this verb runs no user code, so it must not leave a rebound namespace
        # (``display``/``tool`` are per-request and a namespace mutation here
        # would be visible to the NEXT cell) and must not leave a live bridge
        # behind that a background thread could call ``tool()`` through.
        return _variables_response(namespace, request)
    # One cell's failures never carry into the next — the same per-request rule
    # ``display``/``tool`` follow.
    _TOOL_FAILURES.clear()
    global _TOOL_FAILURE_COUNT, _TOOL_FAILURES_PRINTED, _BACKGROUND_CELL, _CELL_STDOUT
    global _CELL_WRITE_SINK
    _TOOL_FAILURE_COUNT = 0
    _TOOL_FAILURES_PRINTED = 0
    # The parent marks a ``background=true`` cell; it has no bridge either way,
    # and the mark only chooses which refusal ``tool()`` gives.
    _BACKGROUND_CELL = bool(request.get("background"))
    display_sink = _DisplaySink(DISPLAY_CHAR_LIMIT)
    image_sink = _ImageSink(IMAGE_MAX_COUNT, IMAGE_MAX_RAW_BYTES)
    raw_default_edge = request.get("default_image_max_edge")
    default_image_max_edge = (
        raw_default_edge
        if isinstance(raw_default_edge, int)
        and not isinstance(raw_default_edge, bool)
        and raw_default_edge > 0
        else None
    )
    # Rebound per request (see _make_display / _make_show_image).
    namespace["display"] = _make_display(display_sink)
    namespace["show_image"] = _make_show_image(image_sink, default_max_edge=default_image_max_edge)
    namespace["tool"] = _call_tool
    global _ACTIVE_BRIDGE
    # Read-only kernels never expose parent tool-bridge callbacks.
    bridge_allowed = bool(request.get("tool_bridge")) and _READONLY_SANDBOX_MODE is None
    _ACTIVE_BRIDGE = (str(request.get("id", "")), bridge_allowed)

    # Bind ephemeral session credentials to ``_LazySecrets`` for THIS cell only
    # (cleared unconditionally in ``finally:`` below). Eagerly register every
    # non-empty value in ``runtime._LEDGER`` BEFORE ``_execute`` runs so
    # ``StreamMasker``, ``_scrub_secrets``, ``_SCRUB_FD``, and Desktop Code
    # Memory cover every session secret even if code never reads ``secrets[k]``
    # directly. Immediately delete ``raw_session_creds`` from ``_handle``'s
    # stack frame so frame inspection cannot see a raw dict local (S-1 / S-6).
    lazy_secrets = namespace.get("secrets")
    bound_secrets = lazy_secrets if isinstance(lazy_secrets, _LazySecrets) else None
    if bound_secrets is not None:
        bound_secrets._bind_overlay(raw_session_creds)
    elif isinstance(raw_session_creds, dict) and raw_session_creds:
        _register_session_creds_in_ledger(raw_session_creds)
    del raw_session_creds

    request_id = request.get("id", "")
    # Record the source BEFORE running it: a failure in this very cell can
    # reference literals written here, and those are disclosed by definition.
    _ARGV_LEDGER.record(str(request.get("code", "")))
    if request.get("stream"):

        def _emit(channel: str, text: str) -> None:
            # Written straight to the real stdout while the redirect is active:
            # ``sys.stdout`` is the captured object during the run, so the
            # protocol keeps its own handle (``_PROTOCOL_OUT``) captured at
            # import, before any redirect could reach it.
            frame = {"id": request_id, "stream": channel, "text": text}
            _PROTOCOL_OUT.write(json.dumps(frame) + "\n")
            _PROTOCOL_OUT.flush()

        stdout: _CappedTextIO = _StreamingTextIO(
            STREAM_CHAR_LIMIT, lambda text: _emit("stdout", text)
        )
        stderr: _CappedTextIO = _StreamingTextIO(
            STREAM_CHAR_LIMIT, lambda text: _emit("stderr", text)
        )
    else:
        stdout = _CappedTextIO(STREAM_CHAR_LIMIT)
        stderr = _CappedTextIO(STREAM_CHAR_LIMIT)
    ok = True
    error: str | None = None
    result: str | None = None
    write_sink: dict[str, tuple[int, int] | None] = {}
    _CELL_RENAME_DESTS.clear()
    try:
        # stdout/stderr swap, not fd redirection: print/warnings/logging write
        # through sys.stdout/sys.stderr and are captured, while the protocol
        # keeps fd 1 for itself.
        _CELL_STDOUT = stdout
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            _CELL_WRITE_SINK = write_sink
            result = _execute(namespace, str(request.get("code", "")))
    except BaseException as exc:  # noqa: BLE001 — user code failing is data
        ok = False
        error = _format_error(exc)
        if len(error) > STREAM_CHAR_LIMIT:
            error = error[:STREAM_CHAR_LIMIT] + TRUNCATED_MARKER
    finally:
        _CELL_WRITE_SINK = None
        # Background threads left behind by arbitrary Python code cannot issue
        # tool calls between cells using an expired turn's authority.
        _ACTIVE_BRIDGE = ("", False)
        _CELL_STDOUT = None
        image_sink.close()
        if bound_secrets is not None:
            bound_secrets._clear_overlay()
    # ``written_files`` means files provably created or modified on disk during
    # this cell, not files merely opened in a writable-capable mode: require the
    # end-of-cell ``(mtime_ns, size)`` to differ from the pre-syscall stat (or the
    # file to be new, or a rename/replace destination still present). This drops
    # ``r+b``/``O_RDWR`` read-only touches, pure SELECT ``sqlite3.connect`` calls,
    # and ``<cwd>/<name>`` phantom paths from ``dir_fd``-relative ``os.open`` calls
    # whose real target lived in another directory. Transient staging files later
    # renamed away (``os.replace``) and ``O_TMPFILE`` unnamed inodes are excluded
    # because they are not regular files on disk at cell end. Presence in
    # ``written_files`` remains authoritative even when empty or on cell error.
    written_files: list[str] = []
    for path in sorted(write_sink):
        if len(written_files) >= 256:
            break
        if path in _AUDIT_SINK_NULL_DEVICES or _is_bytecode_cache_write(path):
            continue
        try:
            st = os.stat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        pre_entry = write_sink[path]
        if (
            pre_entry is not None
            and (st.st_mtime_ns, st.st_size) == pre_entry
            and path not in _CELL_RENAME_DESTS
        ):
            continue
        written_files.append(_scrub_secrets(path))
    # RELEASE WHAT THE WINDOW HELD BACK, before the response is assembled. A
    # streamed frame is masked through a bounded hold-back window (see
    # _StreamingTextIO), so the bytes inside the window are not yet published at
    # the moment the cell returns — flushing here is what keeps "delayed" from
    # becoming "dropped" for the last few hundred characters of a cell's output.
    # A no-op on the non-streaming sinks, which have no window at all.
    for sink in (stdout, stderr):
        release = getattr(sink, "release_held", None)
        if release is not None:
            release()
    # EVERY model-visible channel of the response passes the secret scrubber,
    # at the single point where the response is assembled rather than at each
    # producer. `result` is already scrubbed by `_safe_repr`; it is re-scrubbed
    # here anyway because this choke point is the invariant ("nothing leaves
    # the worker unscrubbed") and a second pass over a redacted string is a
    # no-op. `error` matters as much as `stdout`: a traceback renders the
    # arguments of the failing frame, so a request that fails WITH a secret in
    # scope puts it in the error text.
    payload: dict[str, Any] = {
        "id": request.get("id", ""),
        "ok": ok,
        "stdout": _scrub_secrets(stdout.getvalue()),
        "stderr": _scrub_secrets(stderr.getvalue()),
        "error": _scrub_secrets(error) if error is not None else None,
        "result": _scrub_secrets(result) if result is not None else None,
        "display": [_scrub_secrets(item) for item in display_sink.finish()],
        "images": [
            (
                {
                    "path": item["path"],
                    "caption": _scrub_secrets(item["caption"]),
                    "max_edge": item["max_edge"],
                }
                if "path" in item
                else {
                    "data_b64": item["data_b64"],
                    "caption": _scrub_secrets(item["caption"]),
                    "max_edge": item["max_edge"],
                }
            )
            for item in image_sink.finish()
        ],
        # The failed ``tool()`` calls this cell made, for the parent's result
        # text. Structured (not pre-rendered) so the parent owns the wording
        # and the tests can assert on the data, not on prose. Scrubbed at the
        # worker boundary alongside stdout/stderr/result/display (S-1).
        "tool_failures": [
            {k: _scrub_secrets(v) if isinstance(v, str) else v for k, v in entry.items()}
            for entry in _TOOL_FAILURES
        ],
        "tool_failure_count": _TOOL_FAILURE_COUNT,
        "tool_failures_printed": _TOOL_FAILURES_PRINTED,
        "written_files": written_files,
    }
    if _READONLY_SANDBOX_MODE is not None:
        payload["sandbox_mode"] = _READONLY_SANDBOX_MODE
    return payload


#: Sentinel for "this key is absent", so an identity comparison never mistakes a
#: stored ``None`` for a missing entry.
_MISSING = object()


def _refuse(request_id: Any, code: str, message: str = "") -> dict[str, Any]:
    """One refusal in the worker protocol's shape (``id`` plus code/message)."""
    answer = refusal_for(code)
    if message:
        answer["message"] = message
    return {"id": request_id, **answer}


def _variable_entry(name: str, item: Any, rendered: str, truncated: bool) -> dict[str, Any]:
    """One listed/echoed variable, in the shape the desktop route renders."""
    # ``editable`` comes from the SAME table the write path coerces with, so "the
    # panel offers an edit" and "the write path accepts it" cannot drift. Both
    # sides read ``VARIABLE_TYPES`` and neither re-derives it from the value's
    # type name.
    type_name = type(item).__name__
    return {
        "key": name,
        "type": type_name,
        "value": rendered,
        # Editable means the panel can offer Edit/Delete AND the write path will
        # accept the result, so it needs BOTH halves: a type the coercion table
        # knows, and a name a URL path segment can carry. A cell can create a
        # key containing ``/`` (``globals()['a/b'] = 1``); it is listed because
        # hiding the user's own binding would be a lie, but the row must not
        # offer a control that can only 404.
        "editable": type_name in VARIABLE_TYPES and name_is_addressable(name),
        "truncated": truncated,
    }


def _render_value(item: Any) -> tuple[str, bool]:
    """``(rendered, truncated)`` for one value, through the shared repr sink."""
    # ``_safe_repr`` is the SAME renderer a cell's trailing expression uses, which
    # is what makes the secret policy one policy rather than two: it applies
    # ``_REPR``'s caps and then ``_scrub_secrets``, so a value retrieved through
    # ``secrets["NAME"]`` is already scrubbed by the time it returns. The extra
    # 4096-char cap here is the wire contract the parent validates against — a
    # longer value is reported as truncated rather than silently shortened.
    #
    # ``truncated`` means THE RENDER LOST SOMETHING, which is not the same as
    # "longer than the hard cap": ``reprlib``'s own caps fire at or before it
    # (``maxstring`` is the same 4096, ``maxlist``/``maxdict`` are 100 items), so
    # a 4096-character string the write path ACCEPTED used to read back cut, with
    # an embedded ``...`` and the flag clear — the panel could not tell a whole
    # value from a shortened one, which is the one thing this flag is for. The
    # detector render runs only when the fill value is present at all (ints, most
    # strings and every uncut container never pay for it) and is capped one notch
    # looser, so the comparison is exact rather than a guess about which shapes
    # ``reprlib`` shortens.
    rendered = _safe_repr(item)
    if len(rendered) > MAX_VALUE_CHARS:
        return rendered[:MAX_VALUE_CHARS], True
    if _REPR.fillvalue in rendered and rendered != _safe_repr(item, renderer=_REPR_DETECTOR):
        return rendered, True
    return rendered, False


def _listable(name: Any, item: Any) -> bool:
    """Whether ``name``/``item`` is user memory rather than kernel furniture."""
    # Non-``str`` keys are unreachable through the protocol but ARE reachable
    # through a cell (``globals()[42] = x``), and they must not be listed: the
    # route addresses a variable by a path segment, so an entry it cannot address
    # would be an entry the user can never edit or delete.
    #
    # A module is excluded because an ``import`` is not memory the user made — a
    # session that imported twenty packages would otherwise open the panel onto
    # twenty rows of ``<module …>``. Everything else is INCLUDED, functions and
    # classes and DataFrames alike: a session full of helpers is exactly the code
    # memory the panel exists to show, and hiding it would read "Nothing stored
    # yet" over a namespace full of the user's own work.
    return (
        isinstance(name, str)
        and not is_reserved_name(name)
        and not isinstance(item, types.ModuleType)
    )


def _namespace_changed(namespace: dict[str, Any], snapshot: list[tuple[Any, Any]]) -> bool:
    """Whether ``namespace`` was mutated while it was being walked."""
    # A namespace mutated mid-walk is reported as retryable rather than answered: a
    # background thread the cell started (or a ``__repr__`` that writes to its own
    # globals) can change entries between two ``repr`` calls, and a half-old,
    # half-new listing is a snapshot that never existed. Identity comparison per
    # key catches a rebinding; the length check catches an insertion or removal.
    # In-place mutation of a container the same key still refers to is NOT caught by
    # either, which is the honest limit of a walk over a live dict.
    try:
        if len(namespace) != len(snapshot):
            return True
        return any(namespace.get(name, _MISSING) is not item for name, item in snapshot)
    except RuntimeError:
        return True


def _variables_response(namespace: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    """Answer one ``variables`` request: list, set, update or delete."""
    # The three write verbs are separate ACTIONS rather than one ``set`` with a
    # mode field because the worker is the only side that can see the namespace:
    # "create over an existing key" and "update a missing key" are refusals the
    # route must answer (409 ``already_exists`` / 404 ``not_found``), and deciding
    # them in the parent would mean a second round trip that also loses the race
    # against a cell still running.
    request_id = request.get("id", "")
    action = str(request.get("action", ""))
    key = request.get("key", "")
    if not isinstance(key, str):
        return _refuse(request_id, "invalid_value", "A variable name must be text.")
    if action == "list":
        return _variables_list(request_id, namespace)
    if action in ("set", "update"):
        return _variables_store(request_id, namespace, action, key, request)
    if action == "delete":
        return _variables_delete(request_id, namespace, key)
    return _refuse(request_id, "invalid_value", "Unknown code-memory action.")


def _variables_list(request_id: Any, namespace: dict[str, Any]) -> dict[str, Any]:
    """The namespace's user memory, sorted and bounded."""
    changed = "The namespace changed while it was being read; try again."
    try:
        snapshot = list(namespace.items())
        candidates = sorted(
            ((name, item) for name, item in snapshot if _listable(name, item)),
            key=lambda pair: pair[0],
        )
    except RuntimeError:
        return _refuse(request_id, "changed_under_read", changed)
    variables: list[dict[str, Any]] = []
    used = 0
    truncated = False
    try:
        for name, item in candidates:
            rendered, entry_truncated = _render_value(item)
            entry = _variable_entry(name, item, rendered, entry_truncated)
            # Charged in the SERIALIZED form, because that is what the binding
            # limit measures. The control socket refuses a line over 1 MiB
            # (``runtime/server.py::_MAX_LINE_BYTES``), and the VALUE's rendered
            # characters are only part of that line: JSON escaping expands a
            # value several-fold, and every entry also carries its key, its type
            # name and the envelope. Charging rendered characters alone left a
            # 20,000-entry namespace reporting 88,890 of 262,144 used while the
            # frame serialized to 1,808,952 bytes — the socket refused it, the
            # viewer saw a 503, and a panel that cannot READ a namespace cannot
            # delete out of one either, so it had no way back. This budget is a
            # quarter of the line cap, so the frame cannot approach it.
            cost = len(json.dumps(entry)) + 1
            if used + cost > TOTAL_BUDGET_CHARS:
                truncated = True
                break
            used += cost
            variables.append(entry)
    except RuntimeError:
        return _refuse(request_id, "changed_under_read", changed)
    if _namespace_changed(namespace, snapshot):
        return _refuse(request_id, "changed_under_read", changed)
    return {"id": request_id, "ok": True, "variables": variables, "truncated": truncated}


def _variables_store(
    request_id: Any,
    namespace: dict[str, Any],
    action: str,
    key: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Create or replace one variable, refusing what the route must report."""
    rejected = name_refusal(key)
    if rejected is not None:
        # The sentence comes from the shared table, which is where the parent's
        # pre-validation reads it too — the worker's own hand-written wording
        # here was unreachable through both session shapes, and a second copy
        # that cannot be reached is a second copy nobody corrects.
        return {"id": request_id, **rejected}
    value = request.get("value", "")
    if not isinstance(value, str):
        return _refuse(request_id, "invalid_value", "A variable value must be text.")
    if len(value) > MAX_VALUE_CHARS:
        return _refuse(request_id, "too_large")
    existing = key in namespace
    if action == "set" and existing:
        return _refuse(request_id, "already_exists")
    if action == "update" and not existing:
        return _refuse(request_id, "not_found")
    value_type = str(request.get("type", ""))
    if value_type not in VARIABLE_TYPES:
        return _refuse(request_id, "invalid_value", "Unknown variable type.")
    try:
        item = coerce_variable_value(value, value_type)
    except ValueError as exc:
        # The shared table's messages name the TARGET TYPE only and never quote
        # the submitted value, which may be a credential the user is storing for
        # a cell to read — so they are safe to return verbatim.
        return _refuse(request_id, "invalid_value", str(exc))
    # Assignment into the very dict ``exec`` uses as globals, so the next cell
    # sees the variable immediately with no rebinding step in between.
    namespace[key] = item
    rendered, entry_truncated = _render_value(item)
    return {
        "id": request_id,
        "ok": True,
        "variable": _variable_entry(key, item, rendered, entry_truncated),
    }


def _variables_delete(request_id: Any, namespace: dict[str, Any], key: str) -> dict[str, Any]:
    """Remove one variable; a missing key is ``not_found``, never a silent success."""
    rejected = name_refusal(key)
    if rejected is not None:
        return {"id": request_id, **rejected}
    if key not in namespace:
        return _refuse(request_id, "not_found")
    del namespace[key]
    return {"id": request_id, "ok": True}


#: Opt-out environment variable disabling tail discovery of workspace/host
#: ``site-packages`` directories in ``eval`` cells (for strict-isolation tests).
_DISABLE_EXTRA_SITE_PACKAGES_ENV = "LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES"


def _safe_realpath(path: str) -> str:
    """Resolve ``path`` canonically without raising on broken links or OS errors."""
    try:
        return os.path.realpath(path)
    except OSError:
        return path


_MAJOR_MINOR_RE = re.compile(r"^(\d+)\.(\d+)")


def _parse_major_minor(raw: str) -> tuple[int, int] | None:
    """Parse leading ``(major, minor)`` integers from a Python version string."""
    match = _MAJOR_MINOR_RE.match(raw.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _pyvenv_cfg_major_minor(venv_dir: str) -> tuple[int, int] | None:
    """Return ``(major, minor)`` from ``<venv_dir>/pyvenv.cfg`` when present."""
    # Checks ``version`` (stdlib ``venv``) and ``version_info`` (``uv`` /
    # ``virtualenv``). Returns ``None`` when ``pyvenv.cfg`` is absent or
    # unparseable so bare directory fixtures still resolve.
    cfg_path = os.path.join(venv_dir, "pyvenv.cfg")
    try:
        if not os.path.isfile(cfg_path):
            return None
        with open(cfg_path, encoding="utf-8", errors="replace") as fh:
            text = fh.read(8192)
    except OSError:
        return None
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        if key.strip().lower() in {"version", "version_info"}:
            parsed = _parse_major_minor(val)
            if parsed is not None:
                return parsed
    return None


def _venv_site_packages(venv_dir: str, py_xy: str, *, is_windows: bool) -> str:
    """Return the exact-ABI ``site-packages`` path inside ``venv_dir`` (or ``""`` on mismatch)."""
    if is_windows:
        expected_xy = (
            _parse_major_minor(py_xy[6:])
            if py_xy.startswith("python")
            else (sys.version_info[0], sys.version_info[1])
        )
        cfg_xy = _pyvenv_cfg_major_minor(venv_dir)
        if cfg_xy is not None and expected_xy is not None and cfg_xy != expected_xy:
            return ""
        return os.path.join(venv_dir, "Lib", "site-packages")
    return os.path.join(venv_dir, "lib", py_xy, "site-packages")


_SYSTEM_PYTHON3_PATH = "/usr/bin/python3"
_DEBIAN_PYTHON3_DIST_PACKAGES = "/usr/lib/python3/dist-packages"


def _debian_python3_abi_matches(
    py_xy: str,
    *,
    system_python3: str = _SYSTEM_PYTHON3_PATH,
) -> bool:
    """Return True iff Debian/Ubuntu's ``system_python3`` resolves to ``py_xy``."""
    # Debian/Ubuntu's unversioned ``/usr/lib/python3/dist-packages`` holds
    # packages built for the distro's default ``python3`` ABI (e.g.
    # ``python3.10`` on Ubuntu 22.04). Appending it to a newer interpreter
    # (e.g. Python 3.12) exposes mismatched C-extension packages
    # (``numpy/__init__.py`` without ``.cpython-312-*.so``), producing
    # ``ModuleNotFoundError: No module named 'numpy.core._multiarray_umath'``.
    if not system_python3:
        return False
    try:
        resolved = os.path.realpath(system_python3)
        if not os.path.isfile(resolved):
            return False
    except OSError:
        return False
    return os.path.basename(resolved) == py_xy


def _discover_extra_site_packages(
    *,
    cwd: str | None = None,
    environ: Mapping[str, str] | None = None,
    version_info: tuple[int, int] | None = None,
    prefix: str | None = None,
    base_prefix: str | None = None,
    is_windows: bool | None = None,
    user_site: str | None = None,
    existing_sys_path: Sequence[str] | None = None,
    system_python3: str = _SYSTEM_PYTHON3_PATH,
    debian_dist_packages: str = _DEBIAN_PYTHON3_DIST_PACKAGES,
) -> list[str]:
    """Discover existing workspace/host ``site-packages`` matching this Python X.Y ABI."""
    # Returns deduplicated existing directories not already present in
    # ``existing_sys_path``, strictly ordered for tail-appending to ``sys.path``
    # so ``lop``'s own stdlib, protocol, and venv packages always win precedence:
    #
    # 1. Active ``VIRTUAL_ENV`` (when different from ``sys.prefix``).
    # 2. Workspace venv (``<cwd>/.venv`` and ``<cwd>/venv``, when different from ``sys.prefix``).
    # 3. Host user & system ``pythonX.Y`` site/dist-packages (plus Debian/Ubuntu's
    # unversioned ``/usr/lib/python3/dist-packages`` ONLY when
    # ``/usr/bin/python3`` resolves to ``pythonX.Y``) when running inside a
    # virtualenv (``sys.prefix != sys.base_prefix``).
    env = os.environ if environ is None else environ
    if str(env.get(_DISABLE_EXTRA_SITE_PACKAGES_ENV, "")).strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return []

    major, minor = (
        (sys.version_info[0], sys.version_info[1]) if version_info is None else version_info
    )
    py_xy = f"python{major}.{minor}"
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    cur_prefix = sys.prefix if prefix is None else prefix
    cur_base_prefix = sys.base_prefix if base_prefix is None else base_prefix
    real_prefix = _safe_realpath(cur_prefix) if cur_prefix else ""
    real_base_prefix = _safe_realpath(cur_base_prefix) if cur_base_prefix else ""

    if cwd is None:
        try:
            work_cwd = os.getcwd()
        except OSError:
            work_cwd = ""
    else:
        work_cwd = cwd

    candidates: list[str] = []

    # 1. Active VIRTUAL_ENV (if set and distinct from this worker's sys.prefix).
    env_venv = str(env.get("VIRTUAL_ENV") or "").strip()
    if env_venv and _safe_realpath(env_venv) != real_prefix:
        candidates.append(_venv_site_packages(env_venv, py_xy, is_windows=win))

    # 2. Workspace venvs (<cwd>/.venv, <cwd>/venv) distinct from sys.prefix.
    if work_cwd:
        for venv_name in (".venv", "venv"):
            venv_dir = os.path.join(work_cwd, venv_name)
            if _safe_realpath(venv_dir) != real_prefix:
                candidates.append(_venv_site_packages(venv_dir, py_xy, is_windows=win))

    # 3. Host user & system X.Y site/dist-packages when running in a virtualenv.
    if real_prefix and real_base_prefix and real_prefix != real_base_prefix:
        resolved_user_site = user_site
        if resolved_user_site is None and (major, minor) == (
            sys.version_info[0],
            sys.version_info[1],
        ):
            try:
                resolved_user_site = site.getusersitepackages()
            except Exception:  # noqa: BLE001 — best-effort host discovery
                resolved_user_site = ""
        if resolved_user_site:
            candidates.append(resolved_user_site)
        if not win:
            try:
                home_dir = os.path.expanduser("~")
            except Exception:  # noqa: BLE001
                home_dir = ""
            if home_dir and home_dir != "~":
                candidates.append(os.path.join(home_dir, ".local", "lib", py_xy, "site-packages"))
            candidates.extend(
                [
                    f"/usr/local/lib/{py_xy}/dist-packages",
                    f"/usr/local/lib/{py_xy}/site-packages",
                    f"/usr/lib/{py_xy}/dist-packages",
                    f"/usr/lib/{py_xy}/site-packages",
                ]
            )
            abi_py_xy = f"{py_xy}{getattr(sys, 'abiflags', '')}" if version_info is None else py_xy
            if debian_dist_packages and _debian_python3_abi_matches(
                abi_py_xy, system_python3=system_python3
            ):
                candidates.append(debian_dist_packages)
            candidates.append(os.path.join(cur_base_prefix, "lib", py_xy, "site-packages"))
        else:
            candidates.append(os.path.join(cur_base_prefix, "Lib", "site-packages"))

    seen_real: set[str] = set()
    for existing in sys.path if existing_sys_path is None else existing_sys_path:
        if existing:
            seen_real.add(_safe_realpath(existing))

    discovered: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        try:
            if not os.path.isdir(candidate):
                continue
        except OSError:
            continue
        real_cand = _safe_realpath(candidate)
        if real_cand in seen_real:
            continue
        seen_real.add(real_cand)
        discovered.append(candidate)
    return discovered


def _enable_extra_site_packages() -> None:
    """Append discovered workspace/host ``site-packages`` to the tail of ``sys.path``."""
    # Called ONCE during kernel startup AFTER all ``local_operator`` protocol
    # imports have completed and ``_enable_cwd_imports()`` has run. Tail-appending
    # guarantees ``lop``'s own stdlib, protocol, and venv packages always win
    # precedence and can never be shadowed, while letting user ``eval`` cells
    # import packages installed in a workspace ``.venv`` or the host system Python.
    try:
        extras = _discover_extra_site_packages()
    except Exception:  # noqa: BLE001 — discovery must never break kernel startup
        return
    for entry in extras:
        if entry not in sys.path:
            sys.path.append(entry)


def _enable_cwd_imports() -> None:
    """Put the worker's cwd back on ``sys.path`` for USER code."""
    # The parent launches this worker with ``-P`` (see
    # :mod:`local_operator.interpreter`) so that the harness modules imported
    # during startup resolve to the INSTALLED distribution rather than to a
    # checkout of this project that merely happens to be the session's working
    # directory. That flag also suppresses the implicit cwd entry that ordinary
    # Python gives a script, which user code legitimately relies on: a cell doing
    # ``import my_module`` beside the session's cwd must keep working, and
    # without this it fails with ``ModuleNotFoundError``.
    #
    # Called AFTER this module's own imports have already bound — the ordering is
    # the whole point, and reversing it would reintroduce the defect ``-P`` is
    # here to fix. Appended, never inserted at position 0: user code gets its
    # workspace, but a stray module in the cwd still cannot shadow a stdlib or
    # harness import that the protocol itself depends on.
    cwd = os.getcwd()
    if cwd and cwd not in sys.path:
        sys.path.append(cwd)


def _register_session_creds_in_ledger(raw: dict[str, Any]) -> None:
    """Eagerly register every non-empty session credential in ``runtime._LEDGER``."""
    # ``local_operator.secrets.runtime`` is stdlib + ``redaction_shapes`` only
    # (no SQLite/AES import, and ``_install_scrub_channel`` already loads it on
    # spawn). Eager registration ensures ``StreamMasker``, ``_scrub_secrets``,
    # ``_SCRUB_FD``, and ``_variables_list`` protect all session secrets BEFORE
    # any user cell bytecode runs (S-1 / S-6).

    values = [v for v in raw.values() if isinstance(v, str) and v]
    if not values:
        return
    import local_operator.secrets.runtime as runtime

    for value in values:
        runtime._LEDGER.register(value)


def _is_missing_cryptography(exc: ModuleNotFoundError) -> bool:
    """True when ``exc`` specifically reports a missing ``cryptography`` package."""
    mod = getattr(exc, "name", "") or ""
    return mod == "cryptography" or mod.startswith("cryptography.")


def _bridge_secret_op(op: str, name: str | None = None) -> dict[str, Any]:
    """Execute one encrypted-store operation in parent ``eval.py`` over the JSON bridge."""
    # Used ONLY when the worker runs under an external Python interpreter that
    # lacks ``cryptography``. Gated on ``_EXECUTION_THREAD`` so detached worker
    # threads can never consume frames off ``_PROTOCOL_IN``.
    if threading.get_ident() != _EXECUTION_THREAD:
        raise RuntimeError("secrets bridge requires the eval execution thread.")
    with _BRIDGE_LOCK:
        request_id = _ACTIVE_BRIDGE[0]
        if not request_id:
            raise RuntimeError("secrets bridge is unavailable outside an active eval request.")
        call_id = uuid.uuid4().hex
        frame = json.dumps(
            {
                "id": request_id,
                "secret_op": {"op": op, "name": name, "call_id": call_id},
            }
        )
        _PROTOCOL_OUT.write(frame + "\n")
        _PROTOCOL_OUT.flush()
        line = _PROTOCOL_IN.readline()
        if not line:
            raise RuntimeError("secrets bridge closed before returning a result.")
        response = json.loads(line)
        if response.get("id") != request_id or response.get("call_id") != call_id:
            raise RuntimeError("secrets bridge returned an unmatched result.")
        result = response.get("secret_result")
        if not isinstance(result, dict):
            raise RuntimeError("secrets bridge returned an invalid result.")
        return result


class _LazySecrets:
    """``secrets`` in the cell namespace, importing the store on FIRST USE.

    Bound into every kernel's namespace so a cell can write ``secrets["NAME"]``
    with no import line, while a kernel that never asks for a secret never
    loads SQLite or the AES binding — the import this proxy exists to defer.
    That deferral is also what keeps :func:`_scrub_secrets`'s ``sys.modules``
    check honest: the runtime module appears there exactly when a lookup has
    been attempted.

    Only the mapping operations are forwarded, and each one re-resolves through
    the real object rather than caching it, so this stays a thin alias for
    ``local_operator.secrets.secrets`` instead of a second implementation that
    could drift from it.

    **It shadows the stdlib ``secrets`` module, and that is survivable rather
    than accidental.** The name comes from design §5.3. A cell that wants
    ``secrets.token_hex()`` writes ``import secrets`` first, which REBINDS the
    name in this namespace to the stdlib module for the rest of the kernel's
    life — the ordinary Python behaviour, unaffected by the pre-binding. The
    only case the pre-binding changes is a cell that used ``secrets.token_hex``
    with no import at all, which raised ``NameError`` before and now raises
    ``AttributeError``: a different message for code that was already broken.
    """

    __slots__ = ("_bind_fn", "_clear_fn", "_lookup_fn", "_keys_fn")

    def __init__(self) -> None:
        # Per-cell ephemeral overlay kept in closure-private state (no public
        # ``_overlay`` attribute on ``secrets``) and cleared unconditionally in
        # ``_handle``'s ``finally:`` block (S-1 / S-6).
        overlay: dict[str, str] = {}

        def _bind(raw: Any) -> None:
            overlay.clear()
            if isinstance(raw, dict):
                for key, value in raw.items():
                    if isinstance(key, str) and isinstance(value, str):
                        overlay[key] = value
                if overlay:
                    _register_session_creds_in_ledger(overlay)

        def _clear() -> None:
            overlay.clear()

        def _lookup(name: str) -> tuple[bool, str]:
            if name in overlay:
                return True, overlay[name]
            return False, ""

        def _keys() -> tuple[str, ...]:
            return tuple(overlay.keys())

        self._bind_fn = _bind
        self._clear_fn = _clear
        self._lookup_fn = _lookup
        self._keys_fn = _keys

    def _bind_overlay(self, raw: Any) -> None:
        self._bind_fn(raw)

    def _clear_overlay(self) -> None:
        self._clear_fn()

    def _wrap_overlay_value(self, name: str, value: str) -> Any:
        # S-6: value is already registered in kernel-lifetime runtime _LEDGER on
        # bind; re-register defensively and return SecretValue so repr(),
        # tracebacks, Desktop Code Memory (_variables_list), streaming frames,
        # and crash stderr ALL mask it.
        import local_operator.secrets.runtime as runtime

        runtime._LEDGER.register(value)
        return runtime.SecretValue(value, name=name)

    def _target(self) -> Any:
        from local_operator.secrets.runtime import secrets as target

        return target

    def _raise_bridge_error(self, result: dict[str, Any]) -> NoReturn:
        err_type = str(result.get("error_type") or "")
        err_msg = str(result.get("error") or "secret lookup failed")
        if err_type == "KeyError":
            raise KeyError(err_msg)
        from local_operator.secrets import errors as _secret_errors

        exc_cls = getattr(_secret_errors, err_type, None)
        if isinstance(exc_cls, type) and issubclass(exc_cls, Exception):
            raise exc_cls(err_msg)
        raise _secret_errors.SecretStoreError(err_msg)

    def _merged_keys(self) -> dict[str, None]:
        merged: dict[str, None] = {key: None for key in self._keys_fn()}
        try:
            store_keys = list(self._target())
        except ModuleNotFoundError as exc:
            if not _is_missing_cryptography(exc):
                raise
            res = _bridge_secret_op("keys")
            if not res.get("ok"):
                self._raise_bridge_error(res)
            store_keys = list(res.get("keys") or [])
        for key in store_keys:
            merged.setdefault(key, None)
        return merged

    def __getitem__(self, name: str) -> Any:
        key = str(name)
        found, value = self._lookup_fn(key)
        if found:
            return self._wrap_overlay_value(key, value)
        try:
            return self._target()[name]
        except ModuleNotFoundError as exc:
            if not _is_missing_cryptography(exc):
                raise
            res = _bridge_secret_op("get", key)
            if not res.get("ok"):
                self._raise_bridge_error(res)
            if not res.get("found"):
                raise KeyError(name) from None
            return self._wrap_overlay_value(key, str(res.get("value") or ""))

    def get(self, name: str, default: Any = None) -> Any:
        key = str(name)
        found, value = self._lookup_fn(key)
        if found:
            return self._wrap_overlay_value(key, value)
        try:
            return self._target().get(name, default)
        except ModuleNotFoundError as exc:
            if not _is_missing_cryptography(exc):
                raise
            res = _bridge_secret_op("get", key)
            if not res.get("ok"):
                self._raise_bridge_error(res)
            if not res.get("found"):
                return default
            return self._wrap_overlay_value(key, str(res.get("value") or ""))

    def __contains__(self, name: object) -> bool:
        if isinstance(name, str) and self._lookup_fn(name)[0]:
            return True
        try:
            return name in self._target()
        except ModuleNotFoundError as exc:
            if not _is_missing_cryptography(exc):
                raise
            if not isinstance(name, str):
                return False
            res = _bridge_secret_op("contains", name)
            if not res.get("ok"):
                self._raise_bridge_error(res)
            return bool(res.get("found"))

    def __iter__(self) -> Any:
        return iter(self._merged_keys())

    def __len__(self) -> int:
        return len(self._merged_keys())

    def keys(self) -> Any:
        return self._merged_keys().keys()

    def __repr__(self) -> str:
        # Does not resolve the target: a repr must not import the crypto stack
        # (nor touch the store) just because a traceback rendered the namespace.
        return "<local_operator secrets: secrets['NAME'] retrieves one value>"


# ---------------------------------------------------------------------------
# Read-only eval sandbox (Layer 1: Linux Landlock LSM + Layer 3: PEP 578 audit hook)
# ---------------------------------------------------------------------------
# Pure stdlib and Python 3.10–3.14 compatible (no 3.11+ syntax/regex/stdlib;
# zero unguarded POSIX module attributes).

_READONLY_ROOT_ENV = "LOCAL_OPERATOR_EVAL_READONLY_ROOT"
_READONLY_RT_DIR_ENV = "LOCAL_OPERATOR_EVAL_READONLY_RT_DIR"
_KERNEL_SANDBOX_ENV = "LOCAL_OPERATOR_EVAL_KERNEL_SANDBOX"
_READONLY_SANDBOX_MODE: str | None = None
_READONLY_RUNTIME_DIR: pathlib.Path | None = None

# Linux Landlock LSM syscall numbers verified against torvalds/linux
# (arch/x86/entry/syscalls/syscall_64.tbl & include/uapi/asm-generic/unistd.h):
# 444 = landlock_create_ruleset, 445 = landlock_add_rule, 446 = landlock_restrict_self.
_LANDLOCK_SYSCALLS: dict[str, tuple[int, int, int]] = {
    arch: (444, 445, 446)
    for arch in (
        "x86_64",
        "amd64",
        "aarch64",
        "arm64",
        "riscv64",
        "i386",
        "i686",
        "armv7l",
        "ppc64le",
        "s390x",
    )
}
_PR_SET_NO_NEW_PRIVS = 38
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1

# ABI v1 (Linux >= 5.13): bits 0..12
_LL_FS_EXECUTE = 1 << 0
_LL_FS_WRITE_FILE = 1 << 1
_LL_FS_READ_FILE = 1 << 2
_LL_FS_READ_DIR = 1 << 3
_LL_FS_REMOVE_DIR = 1 << 4
_LL_FS_REMOVE_FILE = 1 << 5
_LL_FS_MAKE_CHAR = 1 << 6
_LL_FS_MAKE_DIR = 1 << 7
_LL_FS_MAKE_REG = 1 << 8
_LL_FS_MAKE_SOCK = 1 << 9
_LL_FS_MAKE_FIFO = 1 << 10
_LL_FS_MAKE_BLOCK = 1 << 11
_LL_FS_MAKE_SYM = 1 << 12
# ABI v2 (Linux >= 5.19)
_LL_FS_REFER = 1 << 13
# ABI v3 (Linux >= 6.2)
_LL_FS_TRUNCATE = 1 << 14
# Deliberately omit ABI v5 IOCTL_DEV (1 << 15) so /dev/null & tty ioctls never break.

_LL_FS_ALL_V1 = 0x1FFF
_LL_FS_READ_EXEC = _LL_FS_EXECUTE | _LL_FS_READ_FILE | _LL_FS_READ_DIR
_LL_FS_DEV_FILE_RW = _LL_FS_READ_FILE | _LL_FS_WRITE_FILE


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1  # CRITICAL: kernel struct has __attribute__((packed)) = 12 bytes.
    if sys.version_info >= (3, 14):
        _layout_ = "ms"
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def _apply_linux_landlock(
    ro_root: pathlib.Path, extra_write_roots: Sequence[pathlib.Path] = ()
) -> bool:
    """Confine this Linux worker's writes strictly to ``ro_root`` via Landlock LSM."""
    # Returns ``True`` iff kernel Landlock enforcement succeeded; otherwise
    # returns ``False`` cleanly so the worker falls back to Layer 3 (PEP 578
    # ``sys.addaudithook``).
    if sys.platform != "linux":
        return False
    arch = platform.machine().lower()
    syscalls = _LANDLOCK_SYSCALLS.get(arch)
    if syscalls is None:
        return False
    sys_create, sys_add, sys_restrict = syscalls
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        libc.prctl.restype = ctypes.c_int
    except (OSError, AttributeError):
        return False

    abi = int(
        libc.syscall(
            ctypes.c_long(sys_create),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
        )
    )
    if abi < 1:
        return False

    handled_fs = _LL_FS_ALL_V1
    if abi >= 2:
        handled_fs |= _LL_FS_REFER
    if abi >= 3:
        handled_fs |= _LL_FS_TRUNCATE

    ruleset_attr = _LandlockRulesetAttr(handled_access_fs=handled_fs)
    ruleset_fd = int(
        libc.syscall(
            ctypes.c_long(sys_create),
            ctypes.byref(ruleset_attr),
            ctypes.c_size_t(ctypes.sizeof(ruleset_attr)),
            ctypes.c_uint32(0),
        )
    )
    if ruleset_fd < 0:
        return False

    o_flags = getattr(os, "O_PATH", os.O_RDONLY) | getattr(os, "O_CLOEXEC", 0)

    def _add_path_rule(path_str: str, allowed_access: int, *, required: bool) -> bool:
        try:
            path_fd = os.open(path_str, o_flags)
        except OSError:
            return not required
        try:
            rule = _LandlockPathBeneathAttr(
                allowed_access=allowed_access,
                parent_fd=path_fd,
            )
            rc = int(
                libc.syscall(
                    ctypes.c_long(sys_add),
                    ctypes.c_int(ruleset_fd),
                    ctypes.c_uint32(_LANDLOCK_RULE_PATH_BENEATH),
                    ctypes.byref(rule),
                    ctypes.c_uint32(0),
                )
            )
            return rc == 0 or not required
        finally:
            with contextlib.suppress(OSError):
                os.close(path_fd)

    try:
        # Rule A: read + execute everywhere under /.
        if not _add_path_rule("/", _LL_FS_READ_EXEC & handled_fs, required=True):
            return False
        # Rule B: full read/write/create/remove inside ro_root (and any short
        # runtime directory allocated for XDG_RUNTIME_DIR Unix sockets).
        if not _add_path_rule(str(ro_root), handled_fs, required=True):
            return False
        all_extra_roots: list[pathlib.Path] = list(extra_write_roots)
        if _READONLY_RUNTIME_DIR is not None and _READONLY_RUNTIME_DIR not in all_extra_roots:
            all_extra_roots.append(_READONLY_RUNTIME_DIR)
        for extra_root in all_extra_roots:
            if not _add_path_rule(str(extra_root), handled_fs, required=True):
                return False
        # Rule C: /dev/null is a character device, not a directory; passing
        # directory flags returns EINVAL. Grant file-only read/write/truncate.
        dev_flags = (_LL_FS_DEV_FILE_RW | (_LL_FS_TRUNCATE if abi >= 3 else 0)) & handled_fs
        if os.path.exists("/dev/null"):
            if not _add_path_rule("/dev/null", dev_flags, required=True):
                return False
        # Best-effort /dev/tty if openable in the container/session.
        _add_path_rule("/dev/tty", dev_flags, required=False)

        if (
            int(
                libc.prctl(
                    ctypes.c_int(_PR_SET_NO_NEW_PRIVS),
                    ctypes.c_ulong(1),
                    ctypes.c_ulong(0),
                    ctypes.c_ulong(0),
                    ctypes.c_ulong(0),
                )
            )
            != 0
        ):
            return False
        return (
            int(
                libc.syscall(
                    ctypes.c_long(sys_restrict),
                    ctypes.c_int(ruleset_fd),
                    ctypes.c_uint32(0),
                )
            )
            == 0
        )
    finally:
        with contextlib.suppress(OSError):
            os.close(ruleset_fd)


_WRITE_OPEN_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

_RO_SUBPROCESS_ALLOWLIST: frozenset[str] = frozenset(
    {
        "ffprobe",
        "ffmpeg",
        "soffice",
        "libreoffice",
        "soffice.bin",
        "pdftotext",
        "pdftoppm",
        "pdfinfo",
        "pdfimages",
        "mutool",
        "gs",
        "unzip",
        "zipinfo",
        "tar",
        "ls",
        "find",
        "grep",
        "rg",
        "stat",
        "file",
        "strings",
        "wc",
        "head",
        "tail",
        "cat",
        "diff",
        "cmp",
        "sha256sum",
        "md5sum",
        "shasum",
        "convert",
        "magick",
        "identify",
        "fc-list",
        "fc-match",
        "rsvg-convert",
        "sqlite3",
        "jq",
        "xmllint",
        "git",
        "tshark",
        "exiftool",
        "mediainfo",
        "ps",
        "pgrep",
        "xprop",
        "wmctrl",
        "ldd",
        "which",
    }
)

# Read-only query flags permitted for ``wmctrl`` (all window-mutating flags
# such as -a/-c/-r/-R/-e/-b/-k/-s/-o/-n/-N/-I/-T/-t are strictly denied).
_RO_WMCTRL_ALLOWED_SHORT_FLAGS: frozenset[str] = frozenset(
    {"l", "d", "m", "p", "G", "x", "u", "v", "h"}
)

# Tight read-only flag allowlist for ``ldd`` (rejects -r/-d/--function-relocs/
# --data-relocs as well as glibc's abbreviated long flags such as --f/--fu/
# --d/--da/--data which execute relocations).
_RO_LDD_ALLOWED_LONG_FLAGS: frozenset[str] = frozenset(
    {"--verbose", "--unused", "--version", "--help"}
)
_RO_LDD_ALLOWED_SHORT_FLAGS: frozenset[str] = frozenset({"v", "u", "V"})

# Tight read-only flag allowlist for ``which`` (searches $PATH and prints
# resolved paths only; never executes binaries). ``command`` is STRICTLY
# FORBIDDEN from ``_RO_SUBPROCESS_ALLOWLIST`` because POSIX ``command <bin>``
# without ``-v`` executes arbitrary non-allowlisted binaries.
_RO_WHICH_ALLOWED_LONG_FLAGS: frozenset[str] = frozenset({"--all", "--version", "--help"})
_RO_WHICH_ALLOWED_SHORT_FLAGS: frozenset[str] = frozenset({"a", "s"})

# Tight read-only flag allowlist for ``pdfinfo`` (zero write or password flags).
_RO_PDFINFO_ALLOWED_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "-box",
        "-meta",
        "-rawdates",
        "-isodates",
        "-custom",
        "-listenc",
        "-v",
        "-h",
        "-help",
        "--help",
    }
)
_RO_PDFINFO_ALLOWED_VAL_FLAGS: frozenset[str] = frozenset({"-f", "-l", "-enc"})

# Headless 3D/CAD renderers permitted ONLY when kernel filesystem confinement
# (Linux Landlock or macOS Seatbelt) enforces zero writes outside
# ``RO_SCRATCH_DIR``, and only with explicit headless flags so they cannot open
# interactive windows on the user's display.
_RO_KERNEL_ENFORCED_RENDER_ALLOWLIST: frozenset[str] = frozenset(
    {
        "blender",
        "freecadcmd",
        "freecad",
    }
)

_RO_GIT_PURE_READ_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "rev-list",
        "ls-files",
        "ls-tree",
        "cat-file",
        "describe",
        "shortlog",
        "blame",
        "grep",
        "name-rev",
        "merge-base",
        "for-each-ref",
        "check-ignore",
        "check-attr",
        "count-objects",
        "verify-commit",
        "verify-tag",
        "version",
    }
)

_RO_FIND_FORBIDDEN_FLAGS: frozenset[str] = frozenset(
    {
        "-delete",
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-fls",
        "-fprint",
        "-fprint0",
        "-fprintf",
    }
)

_RO_FORBIDDEN_SHELL_NAMES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "csh",
        "tcsh",
        "ksh",
        "ash",
        "mksh",
        "cmd",
        "powershell",
        "pwsh",
        "osascript",
        "wscript",
        "cscript",
    }
)

# Legitimate realpath targets for allowlisted inspection tools (multi-call
# binaries like busybox/coreutils and platform binary names like macOS bsdtar).
# Checked ONLY after confirming the invoked command name is allowlisted and
# never a shell.
_RO_REALPATH_ALIAS_EXTRAS: frozenset[str] = frozenset(
    {
        "busybox",
        "coreutils",
        "toybox",
        "bsdtar",
        "gtar",
        "gnutar",
        "oosplash",
        "soffice.bin",
        "gsc",
        "gswin64c",
        "gswin32c",
        "gs-nox11",
        "llvm-strings",
        "eu-strings",
        "unzip-plain",
        "zipinfo",
    }
)

_RO_DANGEROUS_SUBPROCESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "LD_PRELOAD",
        "LD_AUDIT",
        "DYLD_INSERT_LIBRARIES",
        "BASH_ENV",
        "ENV",
        "PYTHONSTARTUP",
        "IFS",
        "RIPGREP_CONFIG_PATH",
    }
)

# Shared-library search paths legitimately inherited on Linux/Conda/Nix/CI
# (e.g. setup-python's LD_LIBRARY_PATH). Permitted ONLY when matching the
# validated boot-time snapshot (every entry absolute and strictly outside
# RO_SCRATCH_DIR); any added, modified, relative, or RO_SCRATCH_DIR value
# is rejected.
_RO_BOOT_SNAPSHOTTED_LIB_PATH_ENV_KEYS: frozenset[str] = frozenset(
    {
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FRAMEWORK_PATH",
    }
)

# Tool-option and interpreter-preload env vars that bypass argv inspection
# when kernel confinement is inactive (e.g. UNZIP="-d /ws", TAR_OPTIONS,
# PERL5OPT for shasum/exiftool, GS_OPTIONS, MAGICK_*, FFREPORT).
_RO_TOOL_OPTION_ENV_KEYS: frozenset[str] = frozenset(
    {
        "UNZIP",
        "UNZIPOPT",
        "ZIPINFO",
        "ZIPINFOOPT",
        "TAR_OPTIONS",
        "GREP_OPTIONS",
        "RIPGREP_CONFIG_PATH",
        "FONTCONFIG_FILE",
        "FONTCONFIG_PATH",
        "FONTCONFIG_SYSROOT",
        "PERL5OPT",
        "PERL5LIB",
        "PERLLIB",
        "PERL5DB",
        "GS_OPTIONS",
        "GS_LIB",
        "MAGICK_CONFIGURE_PATH",
        "MAGICK_CODER_MODULE_PATH",
        "MAGICK_FILTER_MODULE_PATH",
        "MAGICK_HOME",
        "EXIFTOOL_HOME",
        "FFREPORT",
        "WIRESHARK_PLUGIN_DIR",
        "WIRESHARK_CONFIG_DIR",
    }
)

# Closed allowlist of benign GIT_* env vars (exact key -> allowed value) when
# kernel confinement is inactive. Every other GIT_* variable (GIT_CONFIG_*,
# GIT_TRACE*, GIT_EXTERNAL_DIFF, GIT_PAGER, GIT_EDITOR, GIT_EXEC_PATH,
# GIT_SSH*, GIT_ASKPASS, GIT_DIR, GIT_WORK_TREE, etc.) plus non-GIT_ helpers
# below is rejected in audithook_only mode.
_RO_GIT_ALLOWED_ENV_EXACT: dict[str, str] = {
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_NO_PAGER": "1",
}
_RO_GIT_NON_PREFIX_FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PAGER",
        "EDITOR",
        "VISUAL",
        "SSH_ASKPASS",
    }
)

# Non-interactive no-op values that harness shells (NON_INTERACTIVE_ENV) may
# already carry in ambient os.environ before hook setup; explicit subprocess
# env overrides or any non-noop / newly mutated os.environ value are always
# rejected when invoking git without a kernel sandbox.
_RO_GIT_BENIGN_AMBIENT_KEYS: frozenset[str] = frozenset(
    {"PAGER", "GIT_PAGER", "EDITOR", "VISUAL", "GIT_EDITOR"}
)
_RO_GIT_BENIGN_AMBIENT_VALUES: frozenset[str] = frozenset({"", "cat", "true", "false", ":"})

# Read-only SQLite PRAGMAs permitted on connections targeting databases outside
# RO_SCRATCH_DIR in audithook_only mode. Introspection PRAGMAs may accept a
# target table/index argument; dual get/set PRAGMAs are allowed only when
# queried without a value (arg2 is None).
_RO_SQLITE_INTROSPECTION_PRAGMAS: frozenset[str] = frozenset(
    {
        "table_info",
        "table_xinfo",
        "table_list",
        "index_list",
        "index_info",
        "index_xinfo",
        "foreign_key_list",
        "foreign_key_check",
        "database_list",
        "collation_list",
        "function_list",
        "module_list",
        "pragma_list",
        "compile_options",
        "integrity_check",
        "quick_check",
    }
)
_RO_SQLITE_QUERY_ONLY_PRAGMAS: frozenset[str] = frozenset(
    {
        "page_count",
        "page_size",
        "freelist_count",
        "schema_version",
        "user_version",
        "data_version",
        "application_id",
        "encoding",
        "journal_mode",
        "query_only",
        "cache_size",
        "synchronous",
        "foreign_keys",
        "busy_timeout",
        "max_page_count",
        "auto_vacuum",
        "temp_store",
        "locking_mode",
        "legacy_file_format",
        "recursive_triggers",
    }
)

# Platform AT_FDCWD values (macOS=-2, Linux=-100) for validating dir_fd args.
_POSIX_AT_FDCWD_VALUES: frozenset[int] = frozenset({-2, -100})

_RO_FFMPEG_VALUE_OPTS: frozenset[str] = frozenset(
    {
        "-i",
        "-f",
        "-c",
        "-codec",
        "-vcodec",
        "-acodec",
        "-scodec",
        "-vf",
        "-af",
        "-filter",
        "-filter_complex",
        "-filter_complex_script",
        "-map",
        "-map_metadata",
        "-map_chapters",
        "-ss",
        "-t",
        "-to",
        "-sseof",
        "-r",
        "-s",
        "-b",
        "-vb",
        "-ab",
        "-ar",
        "-ac",
        "-pix_fmt",
        "-preset",
        "-crf",
        "-qp",
        "-q",
        "-qscale",
        "-vframes",
        "-aframes",
        "-dframes",
        "-frames",
        "-loglevel",
        "-v",
        "-threads",
        "-metadata",
        "-disposition",
        "-aspect",
        "-profile",
        "-level",
        "-movflags",
        "-g",
        "-bf",
        "-keyint_min",
        "-sc_threshold",
        "-maxrate",
        "-bufsize",
        "-minrate",
        "-strict",
        "-hwaccel",
        "-hwaccel_output_format",
        "-stream_loop",
        "-itsoffset",
        "-itscale",
        "-bsf",
        "-color_primaries",
        "-color_trc",
        "-colorspace",
        "-color_range",
        "-sws_flags",
        "-channel_layout",
        "-sample_fmt",
        "-vol",
        "-vsync",
        "-fps_mode",
        "-start_number",
        "-framerate",
        "-pattern_type",
        "-probesize",
        "-analyzeduration",
        "-fflags",
        "-flags",
        "-err_detect",
        "-max_muxing_queue_size",
        "-muxdelay",
        "-muxpreload",
        "-x264-params",
        "-x265-params",
        "-svtav1-params",
        "-tune",
        "-rc",
        "-look_ahead",
        "-tag",
        "-timecode",
        "-timestamp",
        "-target",
        "-sub_charenc",
        "-canvas_size",
        "-loop",
        "-update",
        "-compression_level",
        "-quality",
        "-shortest_buf_duration",
        "-segment_time",
        "-segment_format",
        "-hls_time",
        "-hls_list_size",
    }
)
_RO_FFMPEG_STREAM_SPEC_PREFIXES: tuple[str, ...] = (
    "-c:",
    "-codec:",
    "-b:",
    "-q:",
    "-qscale:",
    "-frames:",
    "-filter:",
    "-bsf:",
    "-tag:",
    "-metadata:",
    "-disposition:",
    "-profile:",
)
_RO_FFMPEG_PATH_WRITING_OPTS: frozenset[str] = frozenset(
    {
        "-progress",
        "-vstats_file",
        "-passlogfile",
        "-sdp_file",
        "-hls_segment_filename",
        "-segment_list",
        "-master_pl_name",
        "-dump_attachment",
    }
)


def _normalize_exe_name(raw_exe: Any) -> str:
    try:
        text = os.fsdecode(os.fspath(raw_exe))
    except (TypeError, ValueError):
        return ""
    base = os.path.basename(text).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


def _is_python_exe_name(base: str) -> bool:
    return base in ("python", "python3") or (
        base.startswith("python3.") and base[8:].replace(".", "").isdigit()
    )


def _resolve_open_fd_path(fd: int) -> str | None:
    """Best-effort resolution of an open POSIX directory/file descriptor path."""
    if fd < 0:
        return None
    if sys.platform.startswith("linux"):
        try:
            return os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            return None
    if sys.platform == "darwin":
        try:
            import fcntl

            f_getpath = getattr(fcntl, "F_GETPATH", 50)
            raw = fcntl.fcntl(fd, f_getpath, bytes(1024))
            trimmed = raw.split(b"\x00", 1)[0]
            if not trimmed:
                return None
            return os.fsdecode(trimmed)
        except (ImportError, OSError, ValueError):
            return None
    return None


def _decode_sqlite_file_uri(db_str: str) -> tuple[str, list[str]] | None:
    """Parse a SQLite ``file:`` URI into ``(decoded_path, lowercase_modes)``."""
    parsed = urllib.parse.urlsplit(db_str)
    if parsed.netloc.lower() not in ("", "localhost"):
        return None
    decoded_path = urllib.parse.unquote(parsed.path)
    if (
        sys.platform == "win32"
        and len(decoded_path) >= 3
        and decoded_path[0] == "/"
        and decoded_path[2] == ":"
    ):
        decoded_path = decoded_path[1:]
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    modes = [m.lower() for m in qs.get("mode", [])]
    return decoded_path, modes


def _is_bytecode_cache_write(path: str) -> bool:
    """True for Python's own ``.pyc``/``.pyo`` cache writes during ``import``.

    A first-time ``import PIL`` writes dozens of bytecode files into site-packages;
    counting those as cell deliverables both pollutes provenance and can crowd real
    outputs out of the 256-file response cap.
    """
    return path.endswith((".pyc", ".pyo")) or "/__pycache__/" in path


def _audit_write_target_path(raw: Any, dir_fd: int | None = None) -> str | None:
    """Resolve an audit-event path operand with pure string ops (never stat/realpath)."""
    if raw is None or isinstance(raw, int):
        return None
    path_str = os.fsdecode(raw)
    if not path_str:
        return None
    if dir_fd is not None and not os.path.isabs(path_str):
        fd_dir = _resolve_open_fd_path(dir_fd)
        if not fd_dir:
            return None
        path_str = os.path.join(fd_dir, path_str)
    return os.path.normpath(os.path.abspath(path_str))


def _note_sink_candidate(sink: Any, resolved: str) -> None:
    """Record candidate ``resolved`` with its pre-syscall ``(mtime_ns, size)``.

    Audit hooks fire BEFORE the syscall, so ``os.stat`` here observes the exact
    pre-write state. Only the FIRST observation of a path is recorded so later
    opens in the same cell never overwrite pre-cell state with post-write stats.
    """
    if not resolved or resolved in _AUDIT_SINK_NULL_DEVICES or _is_bytecode_cache_write(resolved):
        return
    if isinstance(sink, dict):
        if resolved in sink:
            return
        pre: tuple[int, int] | None = None
        try:
            st = os.stat(resolved)
            if stat.S_ISREG(st.st_mode):
                pre = (st.st_mtime_ns, st.st_size)
        except OSError:
            pre = None
        sink[resolved] = pre
    elif isinstance(sink, set):
        # Back-compat for tests injecting a plain set sink directly.
        sink.add(resolved)


def _cell_write_observer(event: str, args: tuple[Any, ...]) -> None:
    """PEP 578 audit hook collecting write destinations into ``_CELL_WRITE_SINK``.

    Never raises into user code. Runs after ``_configure_readonly_sandbox``'s
    audit hook so a write denied by the read-only sandbox raises ``PermissionError``
    before this observer is called and is never recorded as a write.
    """
    sink = _CELL_WRITE_SINK
    if sink is None:
        return
    try:
        if event == "open":
            if len(args) < 3:
                return
            path_or_fd, mode, flags = args[0], args[1], args[2]
            if isinstance(path_or_fd, int):
                return
            write_mode = isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+"))
            write_flags = isinstance(flags, int) and bool(flags & _WRITE_OPEN_FLAGS)
            if not (write_mode or write_flags):
                return
            resolved = _audit_write_target_path(path_or_fd)
            if resolved is not None:
                _note_sink_candidate(sink, resolved)
        elif event in ("os.rename", "os.replace", "os.symlink", "os.link"):
            # Verified audit tuple shapes:
            #   os.rename / os.replace: (src, dst, src_dir_fd, dst_dir_fd)
            #   os.symlink:             (src, dst, dir_fd)
            #   os.link:                (src, dst, src_dir_fd, dst_dir_fd)
            if len(args) < 2:
                return
            fd_idx = 2 if event == "os.symlink" else 3
            dst_dir_fd = (
                args[fd_idx]
                if len(args) > fd_idx and isinstance(args[fd_idx], int) and args[fd_idx] >= 0
                else None
            )
            resolved = _audit_write_target_path(args[1], dst_dir_fd)
            if resolved is not None:
                _note_sink_candidate(sink, resolved)
                _CELL_RENAME_DESTS.add(resolved)
        elif event == "os.truncate":
            if not args:
                return
            resolved = _audit_write_target_path(args[0])
            if resolved is not None:
                _note_sink_candidate(sink, resolved)
        elif event == "sqlite3.connect":
            # SQLite's C-level file opens do not emit Python ``open`` audit
            # events, so ``.db``/``.sqlite`` writes must be observed here.
            if not args or not isinstance(args[0], str):
                return
            db_str = args[0]
            if not db_str or db_str == ":memory:":
                return
            if db_str.startswith("file:"):
                query = db_str.partition("?")[2]
                if "mode=ro" in query:
                    return
                parsed = urllib.parse.urlsplit(db_str)
                if parsed.netloc.lower() not in ("", "localhost"):
                    return
                decoded = urllib.parse.unquote(parsed.path)
                if not decoded:
                    return
                _note_sink_candidate(sink, os.path.normpath(os.path.abspath(decoded)))
            else:
                _note_sink_candidate(sink, os.path.normpath(os.path.abspath(db_str)))
    except Exception:
        return


def _install_write_observer() -> None:
    """Install ``_cell_write_observer`` once per worker process."""
    global _CELL_WRITE_OBSERVER_INSTALLED
    if _CELL_WRITE_OBSERVER_INSTALLED:
        return
    sys.addaudithook(_cell_write_observer)

    # CPython's ``open`` audit event omits ``dir_fd``, so ``os.open(rel, flags,
    # dir_fd=fd)`` would only pre-stat ``<cwd>/<rel>`` via the audit hook. Wrap
    # ``os.open`` AFTER any RO-sandbox wrapper (saving it as ``_real_os_open`` so
    # this wrapper is installed once and RO confinement still runs) to pre-stat
    # and register the true ``dir_fd``-resolved destination before the syscall.
    # The audit hook's ``<cwd>/<rel>`` candidate is harmless: ``<cwd>/<rel>``
    # itself is untouched by the syscall and filtered out by the pre/post stat
    # comparison at cell end.
    _real_os_open = os.open

    def _observed_os_open(
        path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        sink = _CELL_WRITE_SINK
        if (
            sink is not None
            and isinstance(dir_fd, int)
            and not isinstance(dir_fd, bool)
            and dir_fd >= 0
            and isinstance(flags, int)
            and bool(flags & _WRITE_OPEN_FLAGS)
        ):
            try:
                path_str = os.fsdecode(os.fspath(path))
            except (TypeError, ValueError):
                path_str = ""
            if path_str and not os.path.isabs(path_str):
                fd_dir = _resolve_open_fd_path(dir_fd)
                if fd_dir:
                    _note_sink_candidate(
                        sink, os.path.normpath(os.path.abspath(os.path.join(fd_dir, path_str)))
                    )
        if dir_fd is None:
            return _real_os_open(path, flags, mode)
        return _real_os_open(path, flags, mode, dir_fd=dir_fd)

    os.open = _observed_os_open  # type: ignore[assignment]
    posix_mod = sys.modules.get("posix")
    if posix_mod is not None and getattr(posix_mod, "open", None) is _real_os_open:
        setattr(posix_mod, "open", _observed_os_open)

    _CELL_WRITE_OBSERVER_INSTALLED = True


class _RoPathConfinement:
    """Shared path-resolution and RO_SCRATCH_DIR containment helpers."""

    def __init__(
        self,
        ro_root: pathlib.Path,
        extra_write_roots: Sequence[pathlib.Path] = (),
    ) -> None:
        self.ro_root_real = os.path.realpath(str(ro_root))
        self.ro_root_prefix = self.ro_root_real.rstrip(os.sep) + os.sep
        extra_pairs: list[tuple[str, str]] = []
        for extra in extra_write_roots:
            real_extra = os.path.realpath(str(extra))
            if real_extra != self.ro_root_real:
                extra_pairs.append((real_extra, real_extra.rstrip(os.sep) + os.sep))
        self._extra_write_roots: tuple[tuple[str, str], ...] = tuple(extra_pairs)
        self.devnull_real = os.path.realpath(os.devnull)

    @staticmethod
    def deny(message: str, path_hint: Any = None) -> NoReturn:
        if path_hint is not None:
            raise PermissionError(errno.EACCES, message, str(path_hint))
        raise PermissionError(errno.EACCES, message)

    def resolve_target(
        self,
        raw_path: Any,
        *,
        dir_fd: int | None = None,
        base_cwd: str | None = None,
        follow_final_symlink: bool = True,
    ) -> str | None:
        try:
            path_str = os.fsdecode(os.fspath(raw_path))
        except (TypeError, ValueError):
            return None
        if not path_str:
            return None
        if not os.path.isabs(path_str):
            if dir_fd is not None and dir_fd >= 0:
                base = _resolve_open_fd_path(dir_fd)
                if not base:
                    return None
            elif dir_fd is not None and dir_fd not in _POSIX_AT_FDCWD_VALUES:
                return None
            elif base_cwd:
                base = base_cwd
            else:
                try:
                    base = os.getcwd()
                except OSError:
                    return None
            path_str = os.path.join(base, path_str)
        if follow_final_symlink:
            try:
                return os.path.realpath(path_str)
            except OSError:
                return os.path.normpath(os.path.abspath(path_str))
        trimmed = path_str.rstrip(os.sep) if path_str != os.sep else path_str
        parent, leaf = os.path.split(trimmed)
        if leaf in ("", ".", ".."):
            try:
                return os.path.realpath(path_str)
            except OSError:
                return os.path.normpath(os.path.abspath(path_str))
        try:
            real_parent = os.path.realpath(parent or os.sep)
        except OSError:
            real_parent = os.path.normpath(os.path.abspath(parent or os.sep))
        return os.path.join(real_parent, leaf)

    def is_within_ro_root(
        self,
        raw_path: Any,
        *,
        dir_fd: int | None = None,
        base_cwd: str | None = None,
        allow_devnull: bool = True,
        follow_final_symlink: bool = True,
        allow_root_itself: bool = True,
    ) -> bool:
        resolved = self.resolve_target(
            raw_path,
            dir_fd=dir_fd,
            base_cwd=base_cwd,
            follow_final_symlink=follow_final_symlink,
        )
        if resolved is None:
            return False
        if allow_devnull and resolved == self.devnull_real:
            return True
        if allow_root_itself and resolved == self.ro_root_real:
            return True
        if resolved.startswith(self.ro_root_prefix):
            return True
        for extra_real, extra_prefix in self._extra_write_roots:
            if (allow_root_itself and resolved == extra_real) or resolved.startswith(extra_prefix):
                return True
        return False

    def check_sqlite_target(self, raw_db: Any, *, uri: bool | None) -> str:
        """Validate a SQLite database target; returns ``'confined_rw'`` or ``'outside_ro'``.

        When ``uri`` is ``None`` (PEP 578 ``sqlite3.connect`` audit event, which
        omits the ``uri`` bool), ``file:`` targets outside ``ro_root`` still
        require an absolute path and ``mode=ro``; the ``sqlite3.connect``
        wrapper passes the actual ``uri`` bool so ``uri=False`` cannot spoof a
        ``file:...?mode=ro`` URI to create a literal file outside ``ro_root``.
        """
        err_msg = (
            "read-only eval: sqlite3.connect outside RO_SCRATCH_DIR requires read-only mode; "
            "use sqlite3.connect('file:<path>?mode=ro', uri=True)"
        )
        try:
            db_str = os.fsdecode(os.fspath(raw_db))
        except (TypeError, ValueError):
            self.deny(err_msg, raw_db)
        if db_str in (":memory:", ""):
            return "confined_rw"
        if db_str.startswith("file:"):
            if uri is False:
                if self.is_within_ro_root(db_str, allow_devnull=False):
                    return "confined_rw"
                self.deny(err_msg, db_str)
            parsed = _decode_sqlite_file_uri(db_str)
            if parsed is None:
                self.deny(err_msg, db_str)
            decoded_path, modes = parsed
            if decoded_path == ":memory:" or (
                "memory" in modes and not any(m in ("rw", "rwc") for m in modes)
            ):
                return "confined_rw"
            if decoded_path and self.is_within_ro_root(decoded_path, allow_devnull=False):
                return "confined_rw"
            if (
                decoded_path
                and os.path.isabs(decoded_path)
                and self.resolve_target(decoded_path, follow_final_symlink=True) is not None
                and "ro" in modes
                and not any(m in ("rw", "rwc") for m in modes)
            ):
                return "outside_ro"
            self.deny(err_msg, db_str)
        if self.is_within_ro_root(db_str, allow_devnull=False):
            return "confined_rw"
        self.deny(err_msg, db_str)


def _extract_safe_boot_lib_path(confinement: _RoPathConfinement, raw_value: str) -> str | None:
    """Validate an ambient shared-library search path at ro-worker boot."""
    # Returns the normalized ``os.pathsep``-joined path if at least one entry is
    # present and every non-empty entry is an absolute path strictly outside
    # ``RO_SCRATCH_DIR``; otherwise returns ``None``.
    if not raw_value:
        return None
    non_empty = [entry for entry in raw_value.split(os.pathsep) if entry]
    if not non_empty:
        return None
    for entry in non_empty:
        if not os.path.isabs(entry):
            return None
        if confinement.is_within_ro_root(
            entry,
            allow_devnull=False,
            follow_final_symlink=True,
            allow_root_itself=True,
        ):
            return None
    return os.pathsep.join(non_empty)


def _make_readonly_audit_hook(
    ro_root: pathlib.Path,
    *,
    kernel_enforced: bool,
    extra_write_roots: Sequence[pathlib.Path] = (),
) -> Callable[[str, tuple[Any, ...]], None]:
    """Build the Layer 3 PEP 578 audit hook confining writes to ``ro_root``."""
    confinement = _RoPathConfinement(ro_root, extra_write_roots=extra_write_roots)
    ro_root_real = confinement.ro_root_real
    _deny = confinement.deny
    _resolve_target = confinement.resolve_target
    _is_within_ro_root = confinement.is_within_ro_root

    # Snapshot worker Python executable paths BEFORE hook installation so
    # ``subprocess.run([sys.executable, ...])`` works under branded
    # ``procname.spawn_identity`` executables (e.g. ``Local Operator``) when
    # kernel enforcement (Landlock/Seatbelt) is active.
    self_exe_raw = sys.executable or ""
    self_exe_abs = os.path.normpath(os.path.abspath(self_exe_raw)) if self_exe_raw else ""
    self_exe_real = os.path.realpath(self_exe_raw) if self_exe_raw else ""
    self_exe_paths: frozenset[str] = frozenset(
        p for p in (self_exe_raw, self_exe_abs, self_exe_real) if p
    )

    # Snapshot initial trusted PATH BEFORE hook installation, filtering out
    # relative entries and any directory inside RO_SCRATCH_DIR.
    initial_path_env = os.environ.get("PATH", "")
    trusted_path_dirs: list[str] = []
    for _dir_entry in initial_path_env.split(os.pathsep):
        if not _dir_entry or not os.path.isabs(_dir_entry):
            continue
        if _is_within_ro_root(
            _dir_entry, allow_devnull=False, follow_final_symlink=True, allow_root_itself=True
        ):
            continue
        trusted_path_dirs.append(_dir_entry)

    # Snapshot benign ambient pager/editor no-ops (e.g. NON_INTERACTIVE_ENV
    # ``PAGER=cat``, ``GIT_PAGER=cat``, ``GIT_EDITOR=false``) for direct
    # in-process hook tests; real workers strip all forbidden git env vars in
    # ``_configure_readonly_sandbox()`` before installing the hook.
    benign_ambient_git_env: dict[str, str] = {}
    for _k in _RO_GIT_BENIGN_AMBIENT_KEYS:
        _v = os.environ.get(_k)
        if _v is not None and _v in _RO_GIT_BENIGN_AMBIENT_VALUES:
            benign_ambient_git_env[_k] = _v

    # eval.py injects XDG_CONFIG_HOME=<ro_root>/config so audithook_only git
    # can allow that exact git-config-free directory while blocking
    # RO_SCRATCH_DIR/config/git/* or any redirected XDG_CONFIG_HOME in ro_root.
    default_ro_xdg_config_real = os.path.realpath(os.path.join(ro_root_real, "config"))

    # Snapshot validated boot-time shared-library search paths (e.g. Linux
    # setup-python/Conda/Nix LD_LIBRARY_PATH) BEFORE user code runs. Only exact
    # matches to these validated boot values (with no empty cwd-searching
    # segments) are permitted in subprocess checks.
    boot_lib_path_env: dict[str, str] = {}
    for _k, _v in list(os.environ.items()):
        _ku = _k.upper()
        if _ku in _RO_BOOT_SNAPSHOTTED_LIB_PATH_ENV_KEYS and _v:
            _safe = _extract_safe_boot_lib_path(confinement, _v)
            if _safe is not None and _safe == _v:
                boot_lib_path_env[_ku] = _v

    def _check_path_or_fd(
        raw_target: Any,
        event: str,
        *,
        dir_fd: int | None = None,
        allow_devnull: bool = False,
        follow_final_symlink: bool = True,
        allow_root_itself: bool = True,
    ) -> None:
        if isinstance(raw_target, int):
            fd_path = _resolve_open_fd_path(raw_target)
            if fd_path is None or not _is_within_ro_root(
                fd_path,
                allow_devnull=allow_devnull,
                follow_final_symlink=True,
                allow_root_itself=allow_root_itself,
            ):
                _deny(
                    f"read-only eval: {event} denied outside RO_SCRATCH_DIR ({ro_root_real})",
                    raw_target,
                )
            return
        if not _is_within_ro_root(
            raw_target,
            dir_fd=dir_fd,
            allow_devnull=allow_devnull,
            follow_final_symlink=follow_final_symlink,
            allow_root_itself=allow_root_itself,
        ):
            _deny(
                f"read-only eval: {event} denied outside RO_SCRATCH_DIR ({ro_root_real})",
                raw_target,
            )

    def _check_sqlite_uri_or_path(raw_db: Any) -> None:
        if kernel_enforced:
            return
        confinement.check_sqlite_target(raw_db, uri=None)

    def _iter_env_items(env_map: Any) -> list[tuple[str, str]]:
        if not isinstance(env_map, Mapping):
            _deny("read-only eval: subprocess env must be a mapping")
        items: list[tuple[str, str]] = []
        for raw_k, raw_v in env_map.items():
            try:
                k_str = os.fsdecode(raw_k)
                v_str = os.fsdecode(raw_v)
            except (TypeError, ValueError):
                _deny("read-only eval: subprocess env keys and values must be strings or bytes")
            items.append((k_str, v_str))
        return items

    def _check_subprocess_env(raw_env: Any, proc_cwd: str | None) -> tuple[str, list[str]]:
        """Validate subprocess env + os.environ for loader/PATH injection; return effective PATH."""
        env_maps: list[tuple[bool, list[tuple[str, str]]]] = []
        if raw_env is not None:
            env_maps.append((True, _iter_env_items(raw_env)))
        env_maps.append((False, _iter_env_items(os.environ)))

        for _is_explicit, items in env_maps:
            for k_str, v_str in items:
                ku = k_str.upper()
                if ku in _RO_DANGEROUS_SUBPROCESS_ENV_KEYS and (v_str != "" or ku == "IFS"):
                    _deny(f"read-only eval: forbidden subprocess environment variable {k_str!r}")
                if ku in _RO_BOOT_SNAPSHOTTED_LIB_PATH_ENV_KEYS and v_str != "":
                    if boot_lib_path_env.get(ku) != v_str:
                        _deny(
                            f"read-only eval: forbidden subprocess environment variable {k_str!r}"
                        )
                if not kernel_enforced and ku in _RO_TOOL_OPTION_ENV_KEYS and v_str != "":
                    _deny(
                        "read-only eval: forbidden subprocess option environment variable "
                        f"{k_str!r}"
                    )
                if not kernel_enforced and ku == "PYTHONPATH" and v_str:
                    for py_entry in v_str.split(os.pathsep):
                        target = py_entry if py_entry else "."
                        if _is_within_ro_root(
                            target,
                            base_cwd=proc_cwd,
                            allow_devnull=False,
                            follow_final_symlink=True,
                            allow_root_itself=True,
                        ):
                            _deny(
                                "read-only eval: PYTHONPATH must not point inside RO_SCRATCH_DIR",
                                py_entry or ".",
                            )

        effective_items = env_maps[0][1]
        effective_path_str: str | None = None
        for k_str, v_str in effective_items:
            if (sys.platform == "win32" and k_str.upper() == "PATH") or k_str == "PATH":
                effective_path_str = v_str
                break
        if effective_path_str is None:
            effective_path_str = os.defpath
        effective_path_dirs = effective_path_str.split(os.pathsep)
        if not kernel_enforced:
            for d_entry in effective_path_dirs:
                if d_entry:
                    if _is_within_ro_root(
                        d_entry,
                        base_cwd=proc_cwd,
                        allow_devnull=False,
                        follow_final_symlink=True,
                        allow_root_itself=True,
                    ):
                        _deny(
                            "read-only eval: subprocess PATH must not include RO_SCRATCH_DIR",
                            d_entry,
                        )
                elif (raw_env is not None or effective_path_str != initial_path_env) and (
                    _is_within_ro_root(
                        ".",
                        base_cwd=proc_cwd,
                        allow_devnull=False,
                        follow_final_symlink=True,
                        allow_root_itself=True,
                    )
                ):
                    _deny("read-only eval: subprocess PATH must not search RO_SCRATCH_DIR")
        return effective_path_str, effective_path_dirs

    def _resolve_exe_path(
        target_str: str,
        *,
        proc_cwd: str | None,
        search_dirs: Sequence[str],
    ) -> str | None:
        if not target_str:
            return None

        def _base_dir() -> str:
            if proc_cwd:
                return proc_cwd
            return os.getcwd()

        has_sep = os.sep in target_str or (os.altsep is not None and os.altsep in target_str)
        if has_sep:
            if os.path.isabs(target_str):
                return os.path.normpath(target_str)
            return os.path.normpath(os.path.join(_base_dir(), target_str))

        exts = [""]
        if sys.platform == "win32":
            pathext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(os.pathsep)
            lower_target = target_str.lower()
            if not any(lower_target.endswith(ext.lower()) for ext in pathext if ext):
                exts = [ext for ext in pathext if ext] + [""]

        for d_entry in search_dirs:
            if d_entry == "":
                try:
                    dir_path = _base_dir()
                except OSError:
                    continue
            elif os.path.isabs(d_entry):
                dir_path = d_entry
            else:
                try:
                    dir_path = os.path.join(_base_dir(), d_entry)
                except OSError:
                    continue
            for ext in exts:
                cand = os.path.join(dir_path, target_str + ext)
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    return os.path.normpath(cand)
        return None

    def _is_python_target(
        raw_str: str,
        resolved_path: str | None,
        real_path: str | None,
        base_name: str,
    ) -> bool:
        if _is_python_exe_name(base_name):
            return True
        if raw_str and raw_str in self_exe_paths:
            return True
        if resolved_path and (
            resolved_path in self_exe_paths
            or os.path.normpath(os.path.abspath(resolved_path)) in self_exe_paths
        ):
            return True
        if real_path and (
            real_path in self_exe_paths or _is_python_exe_name(_normalize_exe_name(real_path))
        ):
            return True
        return False

    def _is_allowed_realpath_target(invoked_base: str, real_base: str, real_path: str) -> bool:
        if real_base in _RO_FORBIDDEN_SHELL_NAMES:
            return False
        if _is_python_exe_name(real_base) or real_path in self_exe_paths:
            return False
        if real_base == invoked_base:
            return True
        if real_base in _RO_SUBPROCESS_ALLOWLIST:
            return True
        if kernel_enforced and real_base in _RO_KERNEL_ENFORCED_RENDER_ALLOWLIST:
            return True
        if real_base in _RO_REALPATH_ALIAS_EXTRAS:
            return True
        if real_base.startswith((invoked_base + "-", invoked_base + ".")):
            return True
        if real_base.endswith("-" + invoked_base):
            return True
        if real_base == "g" + invoked_base:
            return True
        if (
            real_base.startswith(invoked_base)
            and real_base[len(invoked_base) :].replace(".", "").isdigit()
        ):
            return True
        return False

    def _check_git_env(raw_env: Any, proc_cwd: str | None) -> None:
        if kernel_enforced:
            return

        def _check_git_config_dirs(items: list[tuple[str, str]]) -> None:
            for k_str, v_str in items:
                ku = k_str.upper()
                if ku in ("HOME", "USERPROFILE") and v_str:
                    if not os.path.isabs(v_str):
                        _deny(
                            f"read-only eval: git {k_str!r} must be an absolute path "
                            "without kernel sandbox",
                            v_str,
                        )
                    if _is_within_ro_root(
                        v_str,
                        base_cwd=proc_cwd,
                        allow_devnull=False,
                        follow_final_symlink=True,
                        allow_root_itself=True,
                    ):
                        _deny(
                            f"read-only eval: git {k_str!r} must not point inside RO_SCRATCH_DIR",
                            v_str,
                        )
                elif ku == "XDG_CONFIG_HOME" and v_str:
                    if not os.path.isabs(v_str):
                        _deny(
                            "read-only eval: git 'XDG_CONFIG_HOME' must be an absolute path "
                            "without kernel sandbox",
                            v_str,
                        )
                    if _is_within_ro_root(
                        v_str,
                        base_cwd=proc_cwd,
                        allow_devnull=False,
                        follow_final_symlink=True,
                        allow_root_itself=True,
                    ):
                        xdg_real = _resolve_target(
                            v_str, base_cwd=proc_cwd, follow_final_symlink=True
                        )
                        if (
                            xdg_real is None
                            or xdg_real != default_ro_xdg_config_real
                            or os.path.lexists(os.path.join(xdg_real, "git"))
                        ):
                            _deny(
                                "read-only eval: git XDG_CONFIG_HOME inside RO_SCRATCH_DIR "
                                "is not permitted without kernel sandbox",
                                v_str,
                            )

        def _is_forbidden_git_env(ku: str, v_str: str, *, ambient: bool) -> bool:
            if ku.startswith("GIT_"):
                if _RO_GIT_ALLOWED_ENV_EXACT.get(ku) == v_str:
                    return False
                if (
                    ambient
                    and ku in _RO_GIT_BENIGN_AMBIENT_KEYS
                    and benign_ambient_git_env.get(ku) == v_str
                    and v_str in _RO_GIT_BENIGN_AMBIENT_VALUES
                ):
                    return False
                return True
            if ku in _RO_GIT_NON_PREFIX_FORBIDDEN_ENV_KEYS:
                if (
                    ambient
                    and ku in _RO_GIT_BENIGN_AMBIENT_KEYS
                    and benign_ambient_git_env.get(ku) == v_str
                    and v_str in _RO_GIT_BENIGN_AMBIENT_VALUES
                ):
                    return False
                return v_str != ""
            return False

        if raw_env is not None:
            explicit_items = _iter_env_items(raw_env)
            for k_str, v_str in explicit_items:
                if _is_forbidden_git_env(k_str.upper(), v_str, ambient=False):
                    _deny(f"read-only eval: forbidden git environment variable {k_str!r}")
            _check_git_config_dirs(explicit_items)
        ambient_items = _iter_env_items(os.environ)
        for k_str, v_str in ambient_items:
            if _is_forbidden_git_env(k_str.upper(), v_str, ambient=True):
                _deny(f"read-only eval: forbidden git environment variable {k_str!r}")
        _check_git_config_dirs(ambient_items)

    def _validate_git_argv(argv: list[str], proc_cwd: str | None, raw_env: Any) -> None:
        _check_git_env(raw_env, proc_cwd)
        if len(argv) == 2 and argv[1] in ("--version", "-v", "--help", "-h"):
            return
        cur_dir: str | None = None
        if not kernel_enforced:
            if proc_cwd:
                cur_dir = _resolve_target(proc_cwd, follow_final_symlink=True)
            else:
                try:
                    cur_dir = _resolve_target(os.getcwd(), follow_final_symlink=True)
                except OSError:
                    cur_dir = None
        idx = 1
        while idx < len(argv):
            tok = argv[idx]
            if tok == "-C":
                if idx + 1 >= len(argv):
                    _deny("read-only eval: malformed git -C option")
                if not kernel_enforced:
                    next_dir = _resolve_target(
                        argv[idx + 1], base_cwd=cur_dir, follow_final_symlink=True
                    )
                    if next_dir is None or _is_within_ro_root(
                        next_dir,
                        allow_devnull=False,
                        follow_final_symlink=True,
                        allow_root_itself=True,
                    ):
                        _deny(
                            "read-only eval: git -C inside RO_SCRATCH_DIR is not permitted "
                            "without kernel sandbox",
                            argv[idx + 1],
                        )
                    cur_dir = next_dir
                idx += 2
                continue
            if tok in ("--git-dir", "--work-tree"):
                if not kernel_enforced:
                    _deny(f"read-only eval: git {tok!r} is not permitted without kernel sandbox")
                if idx + 1 >= len(argv):
                    _deny(f"read-only eval: malformed git {tok!r} option")
                idx += 2
                continue
            if tok == "--namespace":
                if idx + 1 >= len(argv):
                    _deny("read-only eval: malformed git --namespace option")
                idx += 2
                continue
            if (
                tok == "-c"
                or tok.startswith("-c")
                or tok == "--config-env"
                or tok.startswith("--config-env=")
            ):
                if not kernel_enforced:
                    _deny(f"read-only eval: git {tok!r} is not permitted without kernel sandbox")
                if tok in ("-c", "--config-env"):
                    if idx + 1 >= len(argv):
                        _deny(f"read-only eval: malformed git {tok!r} option")
                    idx += 2
                else:
                    idx += 1
                continue
            if tok.startswith(("--git-dir=", "--work-tree=")):
                if not kernel_enforced:
                    _deny(f"read-only eval: git {tok.split('=', 1)[0]!r} is not permitted")
                idx += 1
                continue
            if tok.startswith(
                (
                    "--namespace=",
                    "--no-pager",
                    "-P",
                    "--bare",
                    "--no-optional-locks",
                    "--literal-pathspecs",
                    "--glob-pathspecs",
                    "--noglob-pathspecs",
                    "--icase-pathspecs",
                )
            ):
                idx += 1
                continue
            if tok.startswith("-"):
                _deny(f"read-only eval: unsupported git global flag {tok!r}")
            break
        if idx >= len(argv):
            _deny("read-only eval: git subcommand required")
        if not kernel_enforced and (
            cur_dir is None
            or _is_within_ro_root(
                cur_dir, allow_devnull=False, follow_final_symlink=True, allow_root_itself=True
            )
        ):
            _deny(
                "read-only eval: running git inside RO_SCRATCH_DIR is not permitted "
                "without kernel sandbox",
                cur_dir,
            )
        sub = argv[idx]
        rest = argv[idx + 1 :]
        if not kernel_enforced:
            for i, arg in enumerate(rest):
                if arg in ("-o", "--output"):
                    if i + 1 >= len(rest) or not _is_within_ro_root(
                        rest[i + 1], base_cwd=cur_dir, allow_devnull=True
                    ):
                        _deny(
                            f"read-only eval: git {sub} output outside RO_SCRATCH_DIR",
                            rest[i + 1] if i + 1 < len(rest) else arg,
                        )
                elif arg.startswith("--output="):
                    out_path = arg.split("=", 1)[1]
                    if not _is_within_ro_root(out_path, base_cwd=cur_dir, allow_devnull=True):
                        _deny(f"read-only eval: git {sub} output outside RO_SCRATCH_DIR", out_path)
                elif arg == "--ext-diff":
                    _deny("read-only eval: git --ext-diff is not permitted without kernel sandbox")
        if sub in _RO_GIT_PURE_READ_SUBCOMMANDS:
            return
        if sub == "ls-remote":
            # Read-only remote ref listing is allowed ONLY when kernel write
            # confinement is active and every option before `--` is on a strict
            # allowlist of pure read-only flags (blocking `--upload-pack`,
            # `--exec`, `-u`, Git's abbreviated long options such as
            # `--upload-p=`, `--exe=`, `--u=`, and any unrecognized `-*` option).
            if not kernel_enforced:
                _deny("read-only eval: git ls-remote requires kernel sandbox enforcement")
            ls_remote_safe_flags = {
                "-h",
                "--heads",
                "-b",
                "--branches",
                "-t",
                "--tags",
                "--refs",
                "-q",
                "--quiet",
                "--exit-code",
                "--get-url",
                "--symref",
            }
            arg_idx = 0
            while arg_idx < len(rest):
                arg = rest[arg_idx]
                if arg == "--":
                    break
                if arg == "--sort":
                    if arg_idx + 1 >= len(rest):
                        _deny("read-only eval: git ls-remote --sort requires a sort key", arg)
                    sort_key = rest[arg_idx + 1]
                    if sort_key.startswith("--"):
                        _deny(
                            "read-only eval: disallowed git ls-remote --sort value",
                            sort_key,
                        )
                    arg_idx += 2
                    continue
                if arg.startswith("--sort="):
                    arg_idx += 1
                    continue
                if arg in ls_remote_safe_flags:
                    arg_idx += 1
                    continue
                if arg.startswith("-"):
                    _deny(
                        "read-only eval: disallowed git ls-remote option",
                        arg,
                    )
                arg_idx += 1
            return
        if sub == "branch":
            forbidden = {
                "-d",
                "-D",
                "-m",
                "-M",
                "-c",
                "-C",
                "-f",
                "-u",
                "--delete",
                "--move",
                "--copy",
                "--force",
                "--set-upstream-to",
                "--unset-upstream",
                "--edit-description",
            }
            if any(a in forbidden or a.startswith("--set-upstream-to=") for a in rest):
                _deny("read-only eval: mutating git branch flags are not permitted")
            has_list_flag = any(
                a in ("-l", "--list", "-a", "--all", "-r", "--remotes", "--show-current")
                for a in rest
            )
            non_opts = [a for a in rest if not a.startswith("-")]
            if non_opts and not has_list_flag:
                _deny("read-only eval: creating a git branch is not permitted")
            return
        if sub == "tag":
            if not rest or any(a in ("-l", "--list", "-v", "--verify") for a in rest):
                if not any(
                    a in ("-d", "--delete", "-a", "-s", "-u", "-f", "--force") for a in rest
                ):
                    return
            _deny("read-only eval: mutating git tag invocation is not permitted")
        if sub == "remote":
            if (
                not rest
                or rest == ["-v"]
                or rest == ["--verbose"]
                or rest[0] in ("show", "get-url")
            ):
                return
            _deny("read-only eval: mutating git remote invocation is not permitted")
        if sub == "config":
            if any(
                a
                in (
                    "--get",
                    "--get-all",
                    "--get-regexp",
                    "--list",
                    "-l",
                    "--show-origin",
                    "--show-scope",
                )
                for a in rest
            ) and not any(
                a
                in (
                    "--unset",
                    "--unset-all",
                    "--add",
                    "--replace-all",
                    "--remove-section",
                    "--rename-section",
                    "-e",
                    "--edit",
                )
                for a in rest
            ):
                return
            _deny("read-only eval: mutating git config invocation is not permitted")
        if sub == "stash":
            if rest and rest[0] in ("list", "show"):
                return
            _deny("read-only eval: mutating git stash invocation is not permitted")
        if sub == "reflog":
            if not rest or rest[0] == "show":
                return
            _deny("read-only eval: mutating git reflog invocation is not permitted")
        if sub == "symbolic-ref":
            if any(a in ("-d", "--delete") for a in rest):
                _deny("read-only eval: mutating git symbolic-ref is not permitted")
            non_opts = [a for a in rest if not a.startswith("-")]
            if len(non_opts) <= 1:
                return
            _deny("read-only eval: mutating git symbolic-ref is not permitted")
        _deny(f"read-only eval: git subcommand {sub!r} is not permitted in read-only mode")

    def _validate_tar_argv(argv: list[str], proc_cwd: str | None) -> None:
        rest = argv[1:]
        if not rest:
            _deny("read-only eval: tar requires explicit read-only or RO_SCRATCH_DIR flags")
        if len(rest) == 1 and rest[0] in ("--version", "-v", "-h", "--help"):
            return
        is_list = False
        is_extract = False
        to_stdout = False
        extract_dirs: list[str] = []
        i = 0
        # Handle old-style bundled mode letters (first arg without leading '-',
        # e.g. ``tar cf out.tar ...``, ``tar xf a.tar -C <ro>``, ``tar tf a.tar``).
        if not rest[0].startswith("-"):
            old_opts = rest[0]
            if any(ch in old_opts for ch in ("c", "r", "u", "A", "d", "I", "F")):
                _deny(f"read-only eval: mutating tar mode {old_opts!r} is not permitted")
            if "t" in old_opts:
                is_list = True
            if "x" in old_opts:
                is_extract = True
            if "O" in old_opts:
                to_stdout = True
            i = 1
            for ch in old_opts:
                if ch in ("f", "b", "T", "X", "s", "L"):
                    i += 1
                elif ch == "C":
                    if i >= len(rest):
                        _deny("read-only eval: malformed tar old-style C option")
                    extract_dirs.append(rest[i])
                    i += 1
        while i < len(rest):
            arg = rest[i]
            if arg in (
                "--create",
                "--append",
                "--update",
                "--delete",
                "--concatenate",
                "--catenate",
                "--diff",
                "--compare",
            ) or arg.startswith(
                (
                    "--to-command",
                    "--checkpoint-action",
                    "--use-compress-program",
                    "--rsh-command",
                    "--rmt-command",
                    "--info-script",
                    "--new-volume-script",
                )
            ):
                _deny(f"read-only eval: mutating tar flag {arg!r} is not permitted")
            if arg in ("--list", "-t"):
                is_list = True
            elif arg in ("--extract", "--get", "-x"):
                is_extract = True
            elif arg in ("--to-stdout", "-O"):
                to_stdout = True
            elif arg in ("-C", "--directory"):
                if i + 1 >= len(rest):
                    _deny(f"read-only eval: malformed tar {arg!r} option")
                extract_dirs.append(rest[i + 1])
                i += 2
                continue
            elif arg.startswith("--directory="):
                extract_dirs.append(arg.split("=", 1)[1])
            elif arg in ("-f", "--file"):
                i += 2
                continue
            elif arg.startswith("-") and not arg.startswith("--"):
                flags = arg[1:]
                consumed_next = False
                for pos, ch in enumerate(flags):
                    if ch in ("c", "r", "u", "A", "d", "I", "F"):
                        _deny(f"read-only eval: mutating tar flag {arg!r} is not permitted")
                    if ch == "t":
                        is_list = True
                    elif ch == "x":
                        is_extract = True
                    elif ch == "O":
                        to_stdout = True
                    elif ch == "C":
                        attached = flags[pos + 1 :]
                        if attached:
                            extract_dirs.append(attached)
                        else:
                            if i + 1 >= len(rest):
                                _deny(f"read-only eval: malformed tar {arg!r} option")
                            extract_dirs.append(rest[i + 1])
                            consumed_next = True
                        break
                    elif ch == "f":
                        attached = flags[pos + 1 :]
                        if not attached:
                            consumed_next = True
                        break
                if consumed_next:
                    i += 2
                    continue
            i += 1
        if is_list and is_extract:
            _deny("read-only eval: conflicting tar list/extract flags are not permitted")
        if is_list or to_stdout:
            return
        if extract_dirs:
            cur_cwd = proc_cwd
            for target_dir in extract_dirs:
                if not _is_within_ro_root(target_dir, base_cwd=cur_cwd, allow_devnull=False):
                    _deny(
                        "read-only eval: tar -C/--directory must stay inside RO_SCRATCH_DIR",
                        target_dir,
                    )
                cur_cwd = _resolve_target(target_dir, base_cwd=cur_cwd, follow_final_symlink=True)
            return
        if proc_cwd and _is_within_ro_root(proc_cwd, allow_devnull=False):
            return
        _deny("read-only eval: tar extraction requires -t, -O, or -C inside RO_SCRATCH_DIR")

    def _validate_unzip_argv(argv: list[str], proc_cwd: str | None) -> None:
        rest = argv[1:]
        if not rest:
            return
        if len(rest) == 1 and rest[0] in ("-v", "-h", "--help"):
            return
        is_readonly = False
        dest_dirs: list[str] = []
        i = 0
        # Phase 1: parse option flags strictly BEFORE the archive positional arg
        # so trailing ``-l`` after file/member args cannot spoof list mode.
        while i < len(rest):
            arg = rest[i]
            if arg == "--":
                i += 1
                break
            if arg == "-d":
                if i + 1 >= len(rest):
                    _deny("read-only eval: malformed unzip -d option")
                dest_dirs.append(rest[i + 1])
                i += 2
                continue
            if arg.startswith("-d") and len(arg) > 2:
                dest_dirs.append(arg[2:])
                i += 1
                continue
            if arg in ("-P", "-O", "-I"):
                i += 2
                continue
            if arg.startswith("-") and not arg.startswith("--") and len(arg) > 1:
                if any(ch in arg[1:] for ch in ("l", "p", "Z", "v", "t")):
                    is_readonly = True
                i += 1
                continue
            if arg.startswith("--"):
                i += 1
                continue
            # First positional argument is the archive path; advance past it.
            i += 1
            break
        # Phase 2: after archive positional arg, only collect explicit -d targets.
        while i < len(rest):
            arg = rest[i]
            if arg == "-d":
                if i + 1 >= len(rest):
                    _deny("read-only eval: malformed unzip -d option")
                dest_dirs.append(rest[i + 1])
                i += 2
                continue
            if arg.startswith("-d") and len(arg) > 2:
                dest_dirs.append(arg[2:])
            i += 1
        if dest_dirs:
            for d_target in dest_dirs:
                if not _is_within_ro_root(d_target, base_cwd=proc_cwd, allow_devnull=False):
                    _deny(
                        "read-only eval: unzip -d target must be inside RO_SCRATCH_DIR",
                        d_target,
                    )
        if is_readonly:
            return
        if dest_dirs:
            return
        if proc_cwd and _is_within_ro_root(proc_cwd, allow_devnull=False):
            return
        _deny(
            "read-only eval: unzip requires -l/-p/-Z/-t/-v before archive or -d in RO_SCRATCH_DIR"
        )

    def _validate_soffice_argv(argv: list[str], proc_cwd: str | None) -> None:
        from urllib.parse import urlparse
        from urllib.request import url2pathname

        rest = argv[1:]
        if len(rest) == 1 and rest[0] in ("--version", "-V", "-h", "--help"):
            return
        has_headless = "--headless" in rest
        outdirs: list[str] = []
        user_installs: list[str] = []
        i = 0
        while i < len(rest):
            arg = rest[i]
            if arg == "--outdir":
                if i + 1 >= len(rest):
                    _deny("read-only eval: malformed soffice --outdir option")
                outdirs.append(rest[i + 1])
                i += 2
                continue
            if arg.startswith("--outdir="):
                outdirs.append(arg.split("=", 1)[1])
            elif arg.startswith("-env:UserInstallation="):
                user_installs.append(arg.split("=", 1)[1])
            i += 1
        soffice_err = (
            "read-only eval: soffice requires "
            "-env:UserInstallation=file://<RO_SCRATCH_DIR>/lo_profile "
            "(plus --headless and --outdir inside RO_SCRATCH_DIR) to avoid profile lock hangs"
        )
        if (
            not has_headless
            or not outdirs
            or any(
                not _is_within_ro_root(d, base_cwd=proc_cwd, allow_devnull=False) for d in outdirs
            )
        ):
            _deny(soffice_err)
        if not user_installs:
            _deny(soffice_err)
        for raw_target in user_installs:
            if not raw_target:
                _deny(
                    "read-only eval: soffice -env:UserInstallation target "
                    "must be inside RO_SCRATCH_DIR"
                )
            if raw_target.startswith("file://") or raw_target.startswith("file:"):
                parsed = urlparse(raw_target)
                if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
                    _deny(
                        "read-only eval: soffice -env:UserInstallation must be a local file:// URI "
                        "or path inside RO_SCRATCH_DIR",
                        raw_target,
                    )
                profile_path = url2pathname(parsed.path)
            elif "://" in raw_target:
                _deny(
                    "read-only eval: soffice -env:UserInstallation must be a local file:// URI "
                    "or path inside RO_SCRATCH_DIR",
                    raw_target,
                )
            else:
                profile_path = raw_target
            if not profile_path or not _is_within_ro_root(
                profile_path,
                base_cwd=proc_cwd,
                allow_devnull=False,
                allow_root_itself=True,
            ):
                _deny(soffice_err, raw_target)

    def _validate_exiftool_argv(argv: list[str]) -> None:
        if kernel_enforced:
            return
        rest = argv[1:]
        if len(rest) == 1 and rest[0] in ("-ver", "-v", "--version", "-h", "--help"):
            return
        for arg in rest:
            low = arg.lower()
            if low in (
                "-@",
                "-o",
                "-out",
                "-w",
                "-config",
                "-tagsfromfile",
                "-execute",
            ) or low.startswith(
                (
                    "-@",
                    "-o=",
                    "-out=",
                    "-w=",
                    "-w!",
                    "-w+",
                    "-w%",
                    "-config=",
                    "-tagsfromfile=",
                    "-overwrite_original",
                    "-delete_original",
                    "-restore_original",
                    "-execute",
                )
            ):
                _deny(f"read-only eval: mutating exiftool flag {arg!r} is not permitted")
            if arg.startswith("-") and ("=" in arg or "<=" in arg):
                _deny(f"read-only eval: mutating exiftool flag {arg!r} is not permitted")
            if "=" in arg:
                lhs = arg.split("=", 1)[0]
                if os.sep not in lhs and (os.altsep is None or os.altsep not in lhs):
                    _deny(
                        f"read-only eval: mutating exiftool tag assignment {arg!r} is not permitted"
                    )

    def _validate_rg_argv(argv: list[str]) -> None:
        # Forbid ripgrep command-execution flags (--pre, --pre-glob, and
        # --hostname-bin) regardless of kernel confinement so ``rg`` stays
        # strictly a read-only search tool.
        for arg in argv[1:]:
            if arg == "--":
                break
            if arg in ("--pre", "--pre-glob") or arg.startswith(("--pre=", "--pre-glob=")):
                _deny(f"read-only eval: rg preprocessor flag {arg!r} is not permitted")
            if arg == "--hostname-bin" or arg.startswith("--hostname-bin="):
                _deny(f"read-only eval: rg --hostname-bin flag {arg!r} is not permitted")

    def _validate_wmctrl_argv(argv: list[str]) -> None:
        # Enforce read-only query flags even when Landlock/Seatbelt is active
        # because X11 client messages could otherwise close/move/activate windows.
        for arg in argv[1:]:
            if arg == "--help":
                continue
            if (
                arg.startswith("-")
                and len(arg) >= 2
                and not arg.startswith("--")
                and all(ch in _RO_WMCTRL_ALLOWED_SHORT_FLAGS for ch in arg[1:])
            ):
                continue
            _deny(
                f"read-only eval: wmctrl flag/argument {arg!r} is not permitted "
                "(read-only query flags only)"
            )

    def _validate_ldd_argv(argv: list[str]) -> None:
        if not kernel_enforced:
            _deny(
                "read-only eval: subprocess 'ldd' is only permitted when kernel "
                "sandbox (Landlock/Seatbelt) is active"
            )
        # Allowlist strictly read-only flags so glibc's abbreviated long flags
        # (e.g. --f, --fu, --d, --da, --data) cannot alias --function-relocs or
        # --data-relocs.
        for arg in argv[1:]:
            if arg == "--":
                break
            if not arg.startswith("-") or arg == "-":
                continue
            if arg.startswith("--"):
                if arg in _RO_LDD_ALLOWED_LONG_FLAGS:
                    continue
                _deny(
                    f"read-only eval: ldd relocation/non-readonly flag {arg!r} is not permitted "
                    "(read-only flags only)"
                )
            if not all(ch in _RO_LDD_ALLOWED_SHORT_FLAGS for ch in arg[1:]):
                _deny(
                    f"read-only eval: ldd relocation/non-readonly flag {arg!r} is not permitted "
                    "(read-only flags only)"
                )

    def _validate_which_argv(argv: list[str]) -> None:
        # Allow only read-only PATH-lookup flags so ``which`` cannot invoke any
        # unexpected option across platforms (BSD/GNU/debianutils).
        for arg in argv[1:]:
            if arg == "--":
                break
            if not arg.startswith("-") or arg == "-":
                continue
            if arg.startswith("--"):
                if arg in _RO_WHICH_ALLOWED_LONG_FLAGS:
                    continue
                _deny(
                    f"read-only eval: which flag {arg!r} is not permitted "
                    "(allowed: -a, -s, --all, --version, --help)"
                )
            if not all(ch in _RO_WHICH_ALLOWED_SHORT_FLAGS for ch in arg[1:]):
                _deny(
                    f"read-only eval: which flag {arg!r} is not permitted "
                    "(allowed: -a, -s, --all, --version, --help)"
                )

    def _validate_pdfinfo_argv(argv: list[str]) -> None:
        # Allowlist strictly read-only inspection flags so ``pdfinfo`` cannot
        # accept password/unknown/mutating flags across poppler versions.
        i = 1
        while i < len(argv):
            arg = argv[i]
            if arg == "--":
                break
            if not arg.startswith("-") or arg == "-":
                i += 1
                continue
            if arg in _RO_PDFINFO_ALLOWED_BOOL_FLAGS:
                i += 1
                continue
            if arg in _RO_PDFINFO_ALLOWED_VAL_FLAGS:
                if i + 1 >= len(argv):
                    _deny(f"read-only eval: malformed pdfinfo {arg!r} option (missing value)")
                i += 2
                continue
            _deny(
                f"read-only eval: pdfinfo flag {arg!r} is not permitted " "(read-only flags only)"
            )

    def _validate_output_tool_argv(base: str, argv: list[str], proc_cwd: str | None) -> None:
        if kernel_enforced:
            return
        rest = argv[1:]
        if base == "sqlite3":
            _deny(
                "read-only eval: sqlite3 CLI is not permitted without kernel sandbox; "
                "use in-process sqlite3.connect('file:<path>?mode=ro', uri=True)"
            )
        if len(rest) == 1 and rest[0] in ("-version", "--version", "-v", "-h", "--help", "-help"):
            return
        if base == "tshark":
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg in ("-w", "--write"):
                    if i + 1 >= len(rest):
                        _deny(f"read-only eval: malformed tshark {arg!r} option")
                    out = rest[i + 1]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny("read-only eval: tshark -w output must be inside RO_SCRATCH_DIR", out)
                    i += 2
                    continue
                if arg.startswith("--write="):
                    out = arg.split("=", 1)[1]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny("read-only eval: tshark --write must be inside RO_SCRATCH_DIR", out)
                    i += 1
                    continue
                if arg.startswith("-w") and len(arg) > 2:
                    out = arg[2:]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny("read-only eval: tshark -w output must be inside RO_SCRATCH_DIR", out)
                    i += 1
                    continue
                if arg in (
                    "-G",
                    "-X",
                    "--extension",
                    "--export-objects",
                    "--export-tls-session-keys",
                ) or arg.startswith(
                    ("-G", "-X", "--extension=", "--export-objects=", "--export-tls-session-keys=")
                ):
                    _deny(f"read-only eval: tshark flag {arg!r} is not permitted in read-only mode")
                i += 1
            return
        if base == "ffmpeg":
            if not rest:
                return
            outputs: list[str] = []
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg in ("-report", "-vstats", "-pass"):
                    _deny(f"read-only eval: ffmpeg flag {arg!r} is not permitted in read-only mode")
                if arg in _RO_FFMPEG_PATH_WRITING_OPTS:
                    if i + 1 >= len(rest):
                        _deny(f"read-only eval: malformed ffmpeg {arg!r} option")
                    target = rest[i + 1]
                    if target != "-" and not _is_within_ro_root(
                        target, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny(
                            f"read-only eval: ffmpeg {arg} output must be inside RO_SCRATCH_DIR",
                            target,
                        )
                    i += 2
                    continue
                if arg == "-f":
                    if i + 1 >= len(rest):
                        _deny("read-only eval: malformed ffmpeg -f option")
                    if rest[i + 1].lower() == "tee":
                        _deny("read-only eval: ffmpeg -f tee is not permitted in read-only mode")
                    i += 2
                    continue
                if arg in _RO_FFMPEG_VALUE_OPTS or arg.startswith(_RO_FFMPEG_STREAM_SPEC_PREFIXES):
                    i += 2
                    continue
                if arg == "-":
                    outputs.append(arg)
                    i += 1
                    continue
                if arg.startswith("-"):
                    i += 1
                    continue
                outputs.append(arg)
                i += 1
            for out in outputs:
                if out == "-" or out.startswith("pipe:"):
                    continue
                if "|" in out or "://" in out:
                    _deny(
                        "read-only eval: ffmpeg output must be a local path in RO_SCRATCH_DIR", out
                    )
                candidate = out[5:] if out.startswith("file:") else out
                if not _is_within_ro_root(candidate, base_cwd=proc_cwd, allow_devnull=True):
                    _deny("read-only eval: ffmpeg output path must be inside RO_SCRATCH_DIR", out)
            return
        if base in ("convert", "magick"):
            if not rest:
                return
            for arg in rest:
                low = arg.lower()
                if low in ("-write", "+write"):
                    _deny(f"read-only eval: {base} -write is not permitted in read-only mode")
                if low.startswith(("write:", "mpr:", "ephemeral:", "mvg:")):
                    _deny(
                        f"read-only eval: {base} protocol {arg.split(':', 1)[0]!r} is not permitted"
                    )
            if base == "magick":
                sub_low = rest[0].lower()
                if sub_low == "identify":
                    return
                if sub_low in ("mogrify", "import", "animate", "display", "stream"):
                    _deny(f"read-only eval: magick {rest[0]!r} is not permitted in read-only mode")
            out = rest[-1]
            out_low = out.lower()
            if (
                out == "-"
                or out_low in ("info:", "info:-", "histogram:-", "null:")
                or out_low.endswith(":-")
            ):
                return
            # Strip optional ImageMagick format prefix like "png:/tmp/out.png".
            candidate = out
            if ":" in out and not os.path.isabs(out):
                prefix, maybe_path = out.split(":", 1)
                if prefix.replace("-", "").isalnum() and maybe_path:
                    candidate = maybe_path
            if candidate == "-" or _is_within_ro_root(
                candidate, base_cwd=proc_cwd, allow_devnull=True
            ):
                return
            _deny(f"read-only eval: {base} output path must be inside RO_SCRATCH_DIR", out)
        if base == "pdftoppm":
            # Positional args: [PDF-file [PPM-file-prefix]]. Skip all options taking a value.
            opts_with_val = {
                "-f",
                "-l",
                "-r",
                "-rx",
                "-ry",
                "-scale-to",
                "-scale-to-x",
                "-scale-to-y",
                "-x",
                "-y",
                "-W",
                "-H",
                "-sz",
                "-displayprofile",
                "-defaultgrayprofile",
                "-defaultrgbprofile",
                "-defaultcmykprofile",
                "-tiffcompression",
                "-jpegopt",
                "-sep",
                "-freetype",
                "-thinlinemode",
                "-aa",
                "-aaVector",
                "-opw",
                "-upw",
            }
            pos: list[str] = []
            i = 0
            after_sep = False
            while i < len(rest):
                arg = rest[i]
                if not after_sep and arg == "--":
                    after_sep = True
                    i += 1
                    continue
                if not after_sep and arg in opts_with_val:
                    i += 2
                    continue
                if not after_sep and arg.startswith("-"):
                    i += 1
                    continue
                pos.append(arg)
                i += 1
            if len(pos) > 2:
                _deny("read-only eval: pdftoppm accepts at most 2 positional arguments")
            if len(pos) == 2 and not _is_within_ro_root(
                pos[1], base_cwd=proc_cwd, allow_devnull=False
            ):
                _deny(
                    "read-only eval: pdftoppm output prefix must be inside RO_SCRATCH_DIR", pos[1]
                )
            return
        if base == "pdfimages":
            if "-list" in rest:
                return
            opts_with_val = {"-f", "-l", "-opw", "-upw"}
            pos = []
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg in opts_with_val:
                    i += 2
                    continue
                if arg.startswith("-"):
                    i += 1
                    continue
                pos.append(arg)
                i += 1
            if len(pos) != 2 or not _is_within_ro_root(
                pos[1], base_cwd=proc_cwd, allow_devnull=False
            ):
                _deny(
                    "read-only eval: pdfimages output prefix must be inside RO_SCRATCH_DIR",
                    pos[1] if len(pos) >= 2 else None,
                )
            return
        if base == "pdftotext":
            opts_with_val = {
                "-f",
                "-l",
                "-r",
                "-x",
                "-y",
                "-W",
                "-H",
                "-fixed",
                "-enc",
                "-eol",
                "-colspacing",
                "-opw",
                "-upw",
            }
            pos = []
            i = 0
            after_sep = False
            while i < len(rest):
                arg = rest[i]
                if not after_sep and arg == "--":
                    after_sep = True
                    i += 1
                    continue
                if not after_sep and arg in opts_with_val:
                    i += 2
                    continue
                if not after_sep and arg == "-":
                    pos.append(arg)
                    i += 1
                    continue
                if not after_sep and arg.startswith("-"):
                    i += 1
                    continue
                pos.append(arg)
                i += 1
            if len(pos) < 2 or len(pos) > 2:
                _deny(
                    "read-only eval: pdftotext requires explicit output '-' (stdout) "
                    "or a path inside RO_SCRATCH_DIR"
                )
            if pos[1] != "-" and not _is_within_ro_root(
                pos[1], base_cwd=proc_cwd, allow_devnull=True
            ):
                _deny("read-only eval: pdftotext output path must be inside RO_SCRATCH_DIR", pos[1])
            return
        if base == "rsvg-convert":
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg in ("-o", "--output"):
                    if i + 1 >= len(rest):
                        _deny(f"read-only eval: malformed rsvg-convert {arg!r} option")
                    out = rest[i + 1]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny(
                            "read-only eval: rsvg-convert output must be inside RO_SCRATCH_DIR",
                            out,
                        )
                    i += 2
                    continue
                if arg.startswith("--output="):
                    out = arg.split("=", 1)[1]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny(
                            "read-only eval: rsvg-convert output must be inside RO_SCRATCH_DIR",
                            out,
                        )
                elif arg.startswith("-o") and len(arg) > 2:
                    out = arg[2:]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny(
                            "read-only eval: rsvg-convert output must be inside RO_SCRATCH_DIR",
                            out,
                        )
                i += 1
            return
        if base == "gs":
            if "-dNOSAFER" in rest:
                _deny("read-only eval: gs -dNOSAFER is not permitted")
            out_paths: list[str] = []
            has_null_device = False
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg.startswith("-sOutputFile="):
                    out_paths.append(arg.split("=", 1)[1])
                elif arg == "-o":
                    if i + 1 >= len(rest):
                        _deny("read-only eval: malformed gs -o option")
                    out_paths.append(rest[i + 1])
                    i += 2
                    continue
                elif arg.startswith("-o") and len(arg) > 2:
                    out_paths.append(arg[2:])
                elif arg in ("-sDEVICE=nullpage", "-dNODISPLAY"):
                    has_null_device = True
                i += 1
            if out_paths:
                for out_path in out_paths:
                    if out_path in ("-", "%stdout", "%stdout%"):
                        continue
                    if not _is_within_ro_root(out_path, base_cwd=proc_cwd, allow_devnull=True):
                        _deny(
                            "read-only eval: gs output path must be inside RO_SCRATCH_DIR",
                            out_path,
                        )
                return
            if not has_null_device:
                _deny(
                    "read-only eval: gs requires -sOutputFile=<RO_SCRATCH_DIR>/... "
                    "or -sDEVICE=nullpage"
                )
            return
        if base == "mutool":
            if not rest:
                _deny("read-only eval: mutool subcommand required")
            sub = rest[0]
            sub_rest = rest[1:]
            if sub not in ("info", "show", "draw", "convert"):
                _deny(
                    f"read-only eval: mutool subcommand {sub!r} is not permitted in read-only mode"
                )
            out_paths = []
            i = 0
            while i < len(sub_rest):
                arg = sub_rest[i]
                if arg == "-o":
                    if i + 1 >= len(sub_rest):
                        _deny("read-only eval: malformed mutool -o option")
                    out_paths.append(sub_rest[i + 1])
                    i += 2
                    continue
                if arg.startswith("-o") and len(arg) > 2:
                    out_paths.append(arg[2:])
                i += 1
            for out_path in out_paths:
                if out_path != "-" and not _is_within_ro_root(
                    out_path, base_cwd=proc_cwd, allow_devnull=True
                ):
                    _deny("read-only eval: mutool output must be inside RO_SCRATCH_DIR", out_path)
            if sub in ("draw", "convert") and not out_paths:
                _deny(
                    f"read-only eval: mutool {sub} requires -o '-' or output inside RO_SCRATCH_DIR"
                )
            return
        if base == "xmllint":
            i = 0
            while i < len(rest):
                arg = rest[i]
                if arg == "--shell":
                    _deny("read-only eval: xmllint --shell is not permitted in read-only mode")
                if arg in ("-o", "--output"):
                    if i + 1 >= len(rest):
                        _deny(f"read-only eval: malformed xmllint {arg!r} option")
                    out = rest[i + 1]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny("read-only eval: xmllint output must be inside RO_SCRATCH_DIR", out)
                    i += 2
                    continue
                if arg.startswith("--output="):
                    out = arg.split("=", 1)[1]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny("read-only eval: xmllint output must be inside RO_SCRATCH_DIR", out)
                elif arg.startswith("-o") and len(arg) > 2:
                    out = arg[2:]
                    if out != "-" and not _is_within_ro_root(
                        out, base_cwd=proc_cwd, allow_devnull=True
                    ):
                        _deny("read-only eval: xmllint output must be inside RO_SCRATCH_DIR", out)
                i += 1
            return

    def _validate_ro_subprocess(
        raw_exe: Any, raw_argv: Any, raw_cwd: Any, raw_env: Any = None
    ) -> None:
        # Reject shell strings (shell=True) or non-sequence argv outright.
        if isinstance(raw_argv, (str, bytes)):
            _deny("read-only eval: shell=True / string subprocess command is not permitted")
        if not isinstance(raw_argv, (list, tuple)) or not raw_argv:
            _deny("read-only eval: subprocess requires a non-empty argument list")
        try:
            argv = [os.fsdecode(os.fspath(item)) for item in raw_argv]
        except (TypeError, ValueError):
            _deny("read-only eval: subprocess arguments must be path-like strings")
        proc_cwd: str | None = None
        if raw_cwd is not None:
            try:
                proc_cwd = os.fsdecode(os.fspath(raw_cwd))
            except (TypeError, ValueError):
                _deny("read-only eval: invalid subprocess cwd")

        _effective_path_str, effective_path_dirs = _check_subprocess_env(raw_env, proc_cwd)

        if raw_exe is not None:
            try:
                exe_str = os.fsdecode(os.fspath(raw_exe))
            except (TypeError, ValueError):
                _deny("read-only eval: invalid subprocess executable")
        else:
            exe_str = argv[0]

        exe_base = _normalize_exe_name(raw_exe) if raw_exe is not None else ""
        argv0_base = _normalize_exe_name(argv[0])
        effective_base = exe_base or argv0_base
        if not effective_base:
            _deny("read-only eval: subprocess executable is empty")

        # Resolve executable path via effective PATH (if bare) or cwd/abs path,
        # and also cross-check against snapshotted trusted PATH.
        resolved_eff = _resolve_exe_path(
            exe_str, proc_cwd=proc_cwd, search_dirs=effective_path_dirs
        )
        resolved_trusted = _resolve_exe_path(
            exe_str, proc_cwd=proc_cwd, search_dirs=trusted_path_dirs
        )
        for cand in (resolved_eff, resolved_trusted):
            if cand is not None and (
                _is_within_ro_root(
                    cand, allow_devnull=False, follow_final_symlink=False, allow_root_itself=True
                )
                or _is_within_ro_root(
                    cand, allow_devnull=False, follow_final_symlink=True, allow_root_itself=True
                )
            ):
                _deny(
                    "read-only eval: executing binaries inside RO_SCRATCH_DIR is not permitted",
                    cand,
                )
        resolved_exe = resolved_eff or resolved_trusted

        if argv[0] != exe_str:
            resolved_argv0 = _resolve_exe_path(
                argv[0], proc_cwd=proc_cwd, search_dirs=effective_path_dirs
            ) or _resolve_exe_path(argv[0], proc_cwd=proc_cwd, search_dirs=trusted_path_dirs)
            if resolved_argv0 is not None and (
                _is_within_ro_root(
                    resolved_argv0,
                    allow_devnull=False,
                    follow_final_symlink=False,
                    allow_root_itself=True,
                )
                or _is_within_ro_root(
                    resolved_argv0,
                    allow_devnull=False,
                    follow_final_symlink=True,
                    allow_root_itself=True,
                )
            ):
                _deny(
                    "read-only eval: executing binaries inside RO_SCRATCH_DIR is not permitted",
                    resolved_argv0,
                )
        else:
            resolved_argv0 = resolved_exe

        real_exe = os.path.realpath(resolved_exe) if resolved_exe else None
        real_argv0 = os.path.realpath(resolved_argv0) if resolved_argv0 else None
        real_exe_base = _normalize_exe_name(real_exe) if real_exe else ""

        if real_exe_base in _RO_FORBIDDEN_SHELL_NAMES:
            _deny(
                f"read-only eval: subprocess {effective_base!r} resolves to forbidden shell "
                f"{real_exe_base!r}",
                real_exe,
            )

        exe_is_py = _is_python_target(exe_str, resolved_exe, real_exe, exe_base or argv0_base)
        argv0_is_py = _is_python_target(argv[0], resolved_argv0, real_argv0, argv0_base)

        if exe_base and argv0_base and exe_base != argv0_base:
            # Allow python3 -> python3.12 / branded self-executable symlink
            # mismatch when both are python, or soffice -> soffice.bin,
            # otherwise fail closed.
            both_py = exe_is_py and argv0_is_py
            both_lo = {exe_base, argv0_base} <= {"soffice", "libreoffice", "soffice.bin"}
            if not (both_py or both_lo):
                _deny(
                    "read-only eval: subprocess executable mismatch "
                    f"({exe_base!r} vs {argv0_base!r})"
                )

        if exe_is_py or argv0_is_py:
            if kernel_enforced:
                return
            _deny(
                "read-only eval: spawning child python is only permitted when kernel "
                "sandbox (Landlock/Seatbelt) is active"
            )
        is_kernel_renderer = effective_base in _RO_KERNEL_ENFORCED_RENDER_ALLOWLIST
        if is_kernel_renderer:
            if not kernel_enforced:
                _deny(
                    f"read-only eval: subprocess {effective_base!r} is only permitted when "
                    "kernel sandbox (Landlock/Seatbelt) is active"
                )
            raw_flags = argv[1:]
            pre_dd_flags = raw_flags[: raw_flags.index("--")] if "--" in raw_flags else raw_flags
            if effective_base == "blender" and not any(
                arg in ("-b", "--background") for arg in pre_dd_flags
            ):
                _deny(
                    "read-only eval: blender requires -b or --background in read-only mode "
                    "so it cannot spawn a GUI window"
                )
            if effective_base == "freecad" and not any(
                arg in ("-c", "--console") for arg in pre_dd_flags
            ):
                _deny(
                    "read-only eval: freecad requires -c or --console in read-only mode "
                    "(or invoke freecadcmd)"
                )
        elif effective_base not in _RO_SUBPROCESS_ALLOWLIST:
            _deny(
                f"read-only eval: subprocess {effective_base!r} is not on the read-only "
                "inspection allowlist"
            )
        if real_exe and real_exe_base:
            if not _is_allowed_realpath_target(effective_base, real_exe_base, real_exe):
                _deny(
                    f"read-only eval: subprocess {effective_base!r} resolves to unallowlisted "
                    f"binary {real_exe_base!r}",
                    real_exe,
                )

        if effective_base == "git":
            _validate_git_argv(argv, proc_cwd, raw_env)
        elif effective_base == "find":
            if any(arg in _RO_FIND_FORBIDDEN_FLAGS for arg in argv[1:]):
                _deny("read-only eval: mutating/exec find flags are not permitted")
        elif effective_base == "tar":
            _validate_tar_argv(argv, proc_cwd)
        elif effective_base == "unzip":
            _validate_unzip_argv(argv, proc_cwd)
        elif effective_base in ("soffice", "libreoffice", "soffice.bin"):
            _validate_soffice_argv(argv, proc_cwd)
        elif effective_base == "exiftool":
            _validate_exiftool_argv(argv)
        elif effective_base == "rg":
            _validate_rg_argv(argv)
        elif effective_base == "wmctrl":
            _validate_wmctrl_argv(argv)
        elif effective_base == "ldd":
            _validate_ldd_argv(argv)
        elif effective_base == "which":
            _validate_which_argv(argv)
        elif effective_base == "pdfinfo":
            _validate_pdfinfo_argv(argv)
        elif effective_base in (
            "tshark",
            "ffmpeg",
            "convert",
            "magick",
            "pdftoppm",
            "pdfimages",
            "pdftotext",
            "rsvg-convert",
            "gs",
            "mutool",
            "xmllint",
            "sqlite3",
        ):
            _validate_output_tool_argv(effective_base, argv, proc_cwd)

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            if len(args) < 3:
                return
            path_or_fd, mode, flags = args[0], args[1], args[2]
            if isinstance(path_or_fd, int):
                return
            is_mutating = False
            if isinstance(mode, str):
                is_mutating = any(ch in mode for ch in ("w", "a", "x", "+"))
            elif mode is None and isinstance(flags, int):
                is_mutating = bool(flags & _WRITE_OPEN_FLAGS)
            if is_mutating and not _is_within_ro_root(
                path_or_fd, allow_devnull=True, follow_final_symlink=True
            ):
                _deny(
                    f"read-only eval: write denied outside RO_SCRATCH_DIR ({ro_root_real}); "
                    "write temp files under RO_SCRATCH_DIR / '<name>' or tempfile.gettempdir() "
                    "(never hardcoded '/tmp/...').",
                    path_or_fd,
                )
            return

        if event in ("os.remove", "os.rmdir"):
            if len(args) < 1:
                _deny(f"read-only eval: malformed {event} invocation")
            dir_fd = args[1] if len(args) > 1 and isinstance(args[1], int) else None
            _check_path_or_fd(
                args[0],
                event,
                dir_fd=dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            return

        if event == "os.mkdir":
            if len(args) < 1:
                _deny("read-only eval: malformed os.mkdir invocation")
            dir_fd = args[2] if len(args) > 2 and isinstance(args[2], int) else None
            _check_path_or_fd(args[0], event, dir_fd=dir_fd, allow_devnull=False)
            return

        if event == "os.chmod":
            if len(args) < 1:
                _deny("read-only eval: malformed os.chmod invocation")
            dir_fd = args[2] if len(args) > 2 and isinstance(args[2], int) else None
            _check_path_or_fd(args[0], event, dir_fd=dir_fd, allow_devnull=False)
            return

        if event in ("os.chown", "os.utime"):
            if len(args) < 1:
                _deny(f"read-only eval: malformed {event} invocation")
            dir_fd = args[3] if len(args) > 3 and isinstance(args[3], int) else None
            _check_path_or_fd(args[0], event, dir_fd=dir_fd, allow_devnull=False)
            return

        if event == "os.truncate":
            if len(args) < 1:
                _deny("read-only eval: malformed os.truncate invocation")
            _check_path_or_fd(args[0], event, allow_devnull=True)
            return

        if event in (
            "os.chflags",
            "os.setxattr",
            "os.removexattr",
            "shutil.rmtree",
            "shutil.chown",
        ):
            if len(args) < 1:
                _deny(f"read-only eval: malformed {event} invocation")
            _check_path_or_fd(
                args[0],
                event,
                allow_devnull=False,
                allow_root_itself=(event != "shutil.rmtree"),
            )
            return

        if event in ("os.rename", "os.replace"):
            if len(args) < 2:
                _deny(f"read-only eval: malformed {event} invocation")
            src_dir_fd = args[2] if len(args) > 2 and isinstance(args[2], int) else None
            dst_dir_fd = args[3] if len(args) > 3 and isinstance(args[3], int) else None
            _check_path_or_fd(
                args[0],
                event,
                dir_fd=src_dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            _check_path_or_fd(
                args[1],
                event,
                dir_fd=dst_dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            return

        if event == "os.link":
            if len(args) < 2:
                _deny("read-only eval: malformed os.link invocation")
            src_dir_fd = args[2] if len(args) > 2 and isinstance(args[2], int) else None
            dst_dir_fd = args[3] if len(args) > 3 and isinstance(args[3], int) else None
            # Require BOTH src (including symlink target so follow_symlinks=True
            # cannot hardlink an outside inode into RO_SCRATCH_DIR) and dst to
            # remain strictly inside RO_SCRATCH_DIR.
            _check_path_or_fd(
                args[0],
                event,
                dir_fd=src_dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            _check_path_or_fd(
                args[0],
                event,
                dir_fd=src_dir_fd,
                allow_devnull=False,
                follow_final_symlink=True,
                allow_root_itself=False,
            )
            _check_path_or_fd(
                args[1],
                event,
                dir_fd=dst_dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            return

        if event == "os.symlink":
            if len(args) < 2:
                _deny("read-only eval: malformed os.symlink invocation")
            dir_fd = args[2] if len(args) > 2 and isinstance(args[2], int) else None
            _check_path_or_fd(
                args[1],
                event,
                dir_fd=dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            return

        if event in ("shutil.copyfile", "shutil.copymode", "shutil.copystat"):
            if len(args) < 2:
                _deny(f"read-only eval: malformed {event} invocation")
            _check_path_or_fd(args[1], event, allow_devnull=False)
            return

        if event == "sqlite3.connect":
            if args:
                _check_sqlite_uri_or_path(args[0])
            return

        if event in ("os.system", "os.exec"):
            _deny(f"read-only eval: {event} is not permitted in read-only mode")

        if event == "subprocess.Popen":
            if len(args) >= 2:
                _validate_ro_subprocess(
                    args[0],
                    args[1],
                    args[2] if len(args) > 2 else None,
                    args[3] if len(args) > 3 else None,
                )
            else:
                _deny("read-only eval: malformed subprocess.Popen invocation")
            return

        if event == "os.posix_spawn":
            if len(args) >= 2:
                _validate_ro_subprocess(
                    args[0],
                    args[1],
                    None,
                    args[2] if len(args) > 2 else None,
                )
            else:
                _deny("read-only eval: malformed os.posix_spawn invocation")
            return

        if event == "os.spawn":
            if len(args) >= 3:
                _validate_ro_subprocess(
                    args[1],
                    args[2],
                    None,
                    args[3] if len(args) > 3 else None,
                )
            else:
                _deny("read-only eval: malformed os.spawn invocation")
            return

    return _audit_hook


def _install_readonly_python_wrappers(
    ro_root: pathlib.Path,
    extra_write_roots: Sequence[pathlib.Path] = (),
) -> None:
    """Wrap Python stdlib surfaces whose PEP 578 audit events omit critical args."""
    # Installed ONLY when ``kernel_enforced=False`` (``audithook_only`` fallback):
    # - ``os.open``: CPython's ``"open"`` audit event omits ``dir_fd``.
    # - ``os.mkfifo`` / ``os.mknod``: emit no PEP 578 audit event in CPython.
    # - ``sqlite3.connect`` / ``sqlite3.Connection``: audit event omits ``uri``,
    # and ``ATTACH DATABASE`` runs inside libsqlite3 without re-firing
    # ``sqlite3.connect``.
    confinement = _RoPathConfinement(ro_root, extra_write_roots=extra_write_roots)
    ro_root_real = confinement.ro_root_real
    posix_mod = sys.modules.get("posix")
    nt_mod = sys.modules.get("nt")

    def _validate_dir_fd_target(
        event: str,
        path: Any,
        *,
        dir_fd: int | None,
        allow_devnull: bool,
        follow_final_symlink: bool,
        allow_root_itself: bool,
    ) -> None:
        if dir_fd is not None:
            if isinstance(dir_fd, bool) or not isinstance(dir_fd, int):
                confinement.deny(
                    f"read-only eval: {event} with invalid dir_fd is not permitted", path
                )
            if dir_fd < 0 and dir_fd not in _POSIX_AT_FDCWD_VALUES:
                confinement.deny(
                    f"read-only eval: {event} with invalid dir_fd is not permitted", path
                )
        if not confinement.is_within_ro_root(
            path,
            dir_fd=dir_fd,
            allow_devnull=allow_devnull,
            follow_final_symlink=follow_final_symlink,
            allow_root_itself=allow_root_itself,
        ):
            confinement.deny(
                f"read-only eval: {event} denied outside RO_SCRATCH_DIR ({ro_root_real})",
                path,
            )

    _real_os_open = os.open

    def _ro_os_open(path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if isinstance(flags, int) and bool(flags & _WRITE_OPEN_FLAGS) and dir_fd is not None:
            try:
                path_str = os.fsdecode(os.fspath(path))
            except (TypeError, ValueError):
                confinement.deny(
                    f"read-only eval: os.open denied outside RO_SCRATCH_DIR ({ro_root_real})",
                    path,
                )
            if os.path.isabs(path_str):
                if not confinement.is_within_ro_root(
                    path_str, allow_devnull=True, follow_final_symlink=True
                ):
                    confinement.deny(
                        f"read-only eval: os.open denied outside RO_SCRATCH_DIR ({ro_root_real})",
                        path_str,
                    )
            else:
                _validate_dir_fd_target(
                    "os.open",
                    path,
                    dir_fd=dir_fd,
                    allow_devnull=True,
                    follow_final_symlink=True,
                    allow_root_itself=True,
                )
        if dir_fd is None:
            return _real_os_open(path, flags, mode)
        return _real_os_open(path, flags, mode, dir_fd=dir_fd)

    os.open = _ro_os_open  # type: ignore[assignment]
    if posix_mod is not None and getattr(posix_mod, "open", None) is _real_os_open:
        setattr(posix_mod, "open", _ro_os_open)
    if nt_mod is not None and getattr(nt_mod, "open", None) is _real_os_open:
        setattr(nt_mod, "open", _ro_os_open)

    _real_mkfifo = getattr(os, "mkfifo", None)
    if callable(_real_mkfifo):

        def _ro_os_mkfifo(path: Any, mode: int = 0o666, *, dir_fd: int | None = None) -> None:
            _validate_dir_fd_target(
                "os.mkfifo",
                path,
                dir_fd=dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            if dir_fd is None:
                _real_mkfifo(path, mode)
            else:
                _real_mkfifo(path, mode, dir_fd=dir_fd)

        setattr(os, "mkfifo", _ro_os_mkfifo)
        if posix_mod is not None and getattr(posix_mod, "mkfifo", None) is _real_mkfifo:
            setattr(posix_mod, "mkfifo", _ro_os_mkfifo)

    _real_mknod = getattr(os, "mknod", None)
    if callable(_real_mknod):

        def _ro_os_mknod(
            path: Any, mode: int = 0o600, device: int = 0, *, dir_fd: int | None = None
        ) -> None:
            _validate_dir_fd_target(
                "os.mknod",
                path,
                dir_fd=dir_fd,
                allow_devnull=False,
                follow_final_symlink=False,
                allow_root_itself=False,
            )
            if dir_fd is None:
                _real_mknod(path, mode, device)
            else:
                _real_mknod(path, mode, device, dir_fd=dir_fd)

        setattr(os, "mknod", _ro_os_mknod)
        if posix_mod is not None and getattr(posix_mod, "mknod", None) is _real_mknod:
            setattr(posix_mod, "mknod", _ro_os_mknod)

    try:
        import sqlite3
    except ImportError:
        return

    _sqlite_c_mod = sys.modules.get("_sqlite3")
    _real_connect = sqlite3.connect
    _real_conn_cls = sqlite3.Connection
    _real_set_authorizer = _real_conn_cls.set_authorizer

    _sql_ok = getattr(sqlite3, "SQLITE_OK", 0)
    _sql_deny = getattr(sqlite3, "SQLITE_DENY", 1)
    _sql_select = getattr(sqlite3, "SQLITE_SELECT", 21)
    _sql_read = getattr(sqlite3, "SQLITE_READ", 20)
    _sql_function = getattr(sqlite3, "SQLITE_FUNCTION", 31)
    _sql_recursive = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
    _sql_pragma = getattr(sqlite3, "SQLITE_PRAGMA", 19)
    _sql_transaction = getattr(sqlite3, "SQLITE_TRANSACTION", 22)
    _sql_attach = getattr(sqlite3, "SQLITE_ATTACH", 24)
    _readonly_allowed_actions = frozenset(
        {_sql_select, _sql_read, _sql_function, _sql_recursive, _sql_transaction}
    )

    def _outside_ro_authorizer(
        action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None
    ) -> int:
        del dbname, source
        if action in _readonly_allowed_actions:
            return _sql_ok
        if action == _sql_pragma and isinstance(arg1, str):
            pname = arg1.lower()
            if pname in _RO_SQLITE_INTROSPECTION_PRAGMAS:
                return _sql_ok
            if pname in _RO_SQLITE_QUERY_ONLY_PRAGMAS and arg2 is None:
                return _sql_ok
        return _sql_deny

    def _confined_rw_authorizer(
        action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None
    ) -> int:
        del arg2, dbname, source
        if action != _sql_attach:
            return _sql_ok
        if not isinstance(arg1, str):
            return _sql_deny
        if arg1 in ("", ":memory:"):
            return _sql_ok
        if arg1.startswith("file:"):
            parsed = _decode_sqlite_file_uri(arg1)
            if parsed is None:
                return _sql_deny
            decoded_path, modes = parsed
            if decoded_path == ":memory:" or (
                "memory" in modes and not any(m in ("rw", "rwc") for m in modes)
            ):
                return _sql_ok
            if decoded_path and confinement.is_within_ro_root(decoded_path, allow_devnull=False):
                return _sql_ok
            return _sql_deny
        if confinement.is_within_ro_root(arg1, allow_devnull=False):
            return _sql_ok
        return _sql_deny

    def _extract_db_and_uri(
        args: tuple[Any, ...], kwargs: dict[str, Any], *, uri_pos: int
    ) -> tuple[Any, bool]:
        database = args[0] if args else kwargs.get("database")
        if "uri" in kwargs:
            uri = bool(kwargs["uri"])
        elif len(args) > uri_pos:
            uri = bool(args[uri_pos])
        else:
            uri = False
        return database, uri

    def _apply_authorizer(conn: Any, mode_kind: str) -> None:
        authorizer = (
            _outside_ro_authorizer if mode_kind == "outside_ro" else _confined_rw_authorizer
        )
        _real_set_authorizer(conn, authorizer)

    class _ReadOnlyGuardedConnection(_real_conn_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            uri_pos = (
                7 if ("factory" in kwargs or (len(args) > 5 and isinstance(args[5], type))) else 6
            )
            database, uri = _extract_db_and_uri(args, kwargs, uri_pos=uri_pos)
            mode_kind = confinement.check_sqlite_target(database, uri=uri)
            super().__init__(*args, **kwargs)
            _apply_authorizer(self, mode_kind)

        def set_authorizer(self, authorizer_callback: Any) -> None:
            del authorizer_callback
            confinement.deny(
                "read-only eval: overriding sqlite3 authorizer is not permitted "
                "without kernel sandbox"
            )

    def _ro_sqlite_connect(*args: Any, **kwargs: Any) -> Any:
        database, uri = _extract_db_and_uri(args, kwargs, uri_pos=7)
        mode_kind = confinement.check_sqlite_target(database, uri=uri)
        if "factory" not in kwargs and len(args) <= 5:
            kwargs = dict(kwargs)
            kwargs["factory"] = _ReadOnlyGuardedConnection
        conn = _real_connect(*args, **kwargs)
        _apply_authorizer(conn, mode_kind)
        return conn

    sqlite3.connect = _ro_sqlite_connect  # type: ignore[assignment]
    sqlite3.Connection = _ReadOnlyGuardedConnection  # type: ignore[misc]
    if _sqlite_c_mod is not None:
        setattr(_sqlite_c_mod, "connect", _ro_sqlite_connect)
        setattr(_sqlite_c_mod, "Connection", _ReadOnlyGuardedConnection)


def _install_readonly_audit_hook(
    ro_root: pathlib.Path,
    *,
    kernel_enforced: bool,
    extra_write_roots: Sequence[pathlib.Path] = (),
) -> None:
    """Install the Layer 3 PEP 578 audit hook unconditionally for read-only workers."""
    if not kernel_enforced:
        _install_readonly_python_wrappers(ro_root, extra_write_roots=extra_write_roots)
    sys.addaudithook(
        _make_readonly_audit_hook(
            ro_root,
            kernel_enforced=kernel_enforced,
            extra_write_roots=extra_write_roots,
        )
    )


def _configure_readonly_sandbox() -> pathlib.Path | None:
    """Configure Layers 1 & 3 when spawned in read-only eval mode."""
    # Pops the sandbox control env vars immediately so user code never observes
    # or tampers with them, applies Linux Landlock LSM when available, and always
    # installs the PEP 578 audit hook right before the main stdin request loop.
    global _READONLY_SANDBOX_MODE, _READONLY_RUNTIME_DIR
    ro_root_raw = os.environ.pop(_READONLY_ROOT_ENV, None)
    ro_rt_raw = os.environ.pop(_READONLY_RT_DIR_ENV, None)
    kernel_sandbox_env = os.environ.pop(_KERNEL_SANDBOX_ENV, "")
    if not ro_root_raw:
        _READONLY_SANDBOX_MODE = None
        _READONLY_RUNTIME_DIR = None
        return None
    ro_root = pathlib.Path(ro_root_raw).expanduser().resolve()
    extra_write_roots: tuple[pathlib.Path, ...] = ()
    if ro_rt_raw:
        rt_resolved = pathlib.Path(ro_rt_raw).expanduser().resolve()
        _READONLY_RUNTIME_DIR = rt_resolved
        extra_write_roots = (rt_resolved,)
    else:
        _READONLY_RUNTIME_DIR = None
    landlock_active = _apply_linux_landlock(ro_root)
    kernel_enforced = bool(landlock_active or kernel_sandbox_env == "seatbelt")
    if landlock_active:
        _READONLY_SANDBOX_MODE = "landlock"
    elif kernel_sandbox_env == "seatbelt":
        _READONLY_SANDBOX_MODE = "seatbelt"
    else:
        _READONLY_SANDBOX_MODE = "audithook_only"
    # Sanitize boot-time shared-library search paths unconditionally in ro mode:
    # keep validated absolute paths outside RO_SCRATCH_DIR (stripping empty
    # cwd-searching segments) and drop any relative or RO_SCRATCH_DIR value so
    # it is never snapshotted or inherited by child processes.
    boot_confinement = _RoPathConfinement(ro_root, extra_write_roots=extra_write_roots)
    ro_tmp = ro_root / "tmp"
    ro_tmp.mkdir(parents=True, exist_ok=True)
    ro_tmp_str = str(ro_tmp)
    for tmp_key in ("TMPDIR", "TMP", "TEMP"):
        existing_tmp = os.environ.get(tmp_key)
        # Always require an absolute existing directory inside RO_SCRATCH_DIR so
        # a relative TMPDIR (e.g. "sub") cannot escape confinement after os.chdir().
        if (
            not existing_tmp
            or not os.path.isabs(existing_tmp)
            or not os.path.isdir(existing_tmp)
            or not boot_confinement.is_within_ro_root(
                existing_tmp, allow_devnull=False, allow_root_itself=True
            )
        ):
            os.environ[tmp_key] = ro_tmp_str
        else:
            os.environ[tmp_key] = str(pathlib.Path(existing_tmp).resolve())
    tempfile.tempdir = os.environ["TMPDIR"]
    # Always scrub ambient RIPGREP_CONFIG_PATH at worker boot (regardless of
    # kernel confinement) so developer/shell ripgrep configs neither inject
    # --pre/--hostname-bin nor break legitimate ro-eval rg calls, while any
    # in-cell attempt to reintroduce it is denied by _RO_DANGEROUS_SUBPROCESS_ENV_KEYS.
    for key in list(os.environ):
        if key.upper() == "RIPGREP_CONFIG_PATH":
            os.environ.pop(key, None)
    for key, val in list(os.environ.items()):
        if key.upper() in _RO_BOOT_SNAPSHOTTED_LIB_PATH_ENV_KEYS and val:
            safe_val = _extract_safe_boot_lib_path(boot_confinement, val)
            if safe_val is None:
                os.environ.pop(key, None)
            elif safe_val != val:
                os.environ[key] = safe_val
    if not kernel_enforced:
        # Strip inherited interactive pager/editor, non-allowlisted GIT_*, and
        # tool-option env vars before user code runs so ambient laptop settings
        # (e.g. NON_INTERACTIVE_ENV PAGER=cat / GIT_EDITOR=false) do not break
        # read-only inspection while any in-cell override is blocked by Layer 3.
        for key, val in list(os.environ.items()):
            ku = key.upper()
            if (
                (ku.startswith("GIT_") and _RO_GIT_ALLOWED_ENV_EXACT.get(ku) != val)
                or ku in _RO_GIT_NON_PREFIX_FORBIDDEN_ENV_KEYS
                or ku in _RO_TOOL_OPTION_ENV_KEYS
            ):
                os.environ.pop(key, None)
    _install_readonly_audit_hook(
        ro_root,
        kernel_enforced=kernel_enforced,
        extra_write_roots=extra_write_roots,
    )
    return ro_root


_RO_RASTER_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_RO_OFFICE_EXTS: frozenset[str] = frozenset(
    {".pptx", ".ppt", ".odp", ".docx", ".doc", ".odt", ".xlsx", ".xls", ".ods"}
)
_RO_PREFLIGHT_EXTRA_EXTS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mkv",
        ".mov",
        ".webm",
        ".avi",
        ".m4v",
        ".step",
        ".stp",
        ".stl",
        ".obj",
        ".ply",
        ".blend",
    }
)


def _make_ro_render_pages(ro_root: pathlib.Path) -> Callable[..., list[pathlib.Path]]:
    """Build the pre-bound read-only document/slide/page renderer helper."""
    # All temporary copies, LibreOffice profile/home/XDG state, intermediate PDFs,
    # and rasterized PNG pages stay strictly inside ``ro_root`` so read-only
    # Landlock/Seatbelt/audit-hook verification never mutates the workspace or
    # fails silently on a read-only ``HOME``.

    def _page_sort_key(page_path: pathlib.Path) -> tuple[int, int, str]:
        nums = [int(n) for n in re.findall(r"\d+", page_path.stem)]
        if len(nums) >= 2:
            return (nums[0], nums[1], page_path.name)
        if len(nums) == 1:
            return (nums[0], 0, page_path.name)
        return (0, 0, page_path.name)

    def ro_render_pages(
        path: str | os.PathLike[str],
        dpi: int = 150,
        *,
        pages: Sequence[int] | None = None,
        max_pages: int = 24,
    ) -> list[pathlib.Path]:
        src = pathlib.Path(path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"ro_render_pages: file not found: {src}")
        if not src.is_file():
            raise ValueError(f"ro_render_pages: path is not a regular file: {src}")
        if src.stat().st_size <= 0:
            raise ValueError(f"ro_render_pages: file is empty: {src}")

        clamped_dpi = max(72, min(300, int(dpi)))
        clamped_max_pages = max(1, min(60, int(max_pages)))

        want_pages: list[int] | None = None
        if pages is not None:
            want_pages = sorted({int(p) for p in pages if int(p) >= 1})[:clamped_max_pages]
            if not want_pages:
                raise ValueError("ro_render_pages: pages must contain positive 1-based integers")

        suffix = src.suffix.lower()
        if suffix in _RO_RASTER_EXTS:
            return [src]

        # Instant $0 preflight cache lookup: when trusted host preflight already
        # rendered this exact file (matching realpath + mtime_ns + size) inside
        # RO_SCRATCH_DIR, return those PNGs directly without spawning soffice or
        # hitting Linux Landlock /tmp / /dev/shm restrictions.
        preflight_render_error: str | None = None
        src_real = os.path.realpath(str(src))
        src_st = src.stat()
        manifest_candidates = [
            ro_root / "preflight_manifest.json",
            ro_root.parent / "preflight_manifest.json",
        ]
        for manifest_path in manifest_candidates:
            if not manifest_path.is_file():
                continue
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            artifacts = manifest_data.get("artifacts") if isinstance(manifest_data, dict) else None
            if not isinstance(artifacts, list):
                continue
            matched_entry = None
            for item in artifacts:
                if not isinstance(item, dict):
                    continue
                if item.get("source_path") != src_real:
                    continue
                if (
                    item.get("src_mtime_ns") == src_st.st_mtime_ns
                    and item.get("src_size_bytes") == src_st.st_size
                ):
                    matched_entry = item
                    break
            if matched_entry is None:
                continue
            status = matched_entry.get("render_status")
            raw_err = matched_entry.get("render_error")
            if isinstance(raw_err, str) and raw_err.strip():
                preflight_render_error = raw_err.strip()[:300]
            if status == "ok":
                cached_dpi = int(matched_entry.get("rendered_dpi") or 150)
                raw_pages = matched_entry.get("page_png_paths") or []
                existing_pages = [
                    pathlib.Path(p)
                    for p in raw_pages
                    if isinstance(p, str) and pathlib.Path(p).is_file()
                ]
                if existing_pages and clamped_dpi <= cached_dpi:
                    if want_pages is not None:
                        selected = [
                            existing_pages[p - 1]
                            for p in want_pages
                            if 1 <= p <= len(existing_pages)
                        ]
                        if len(selected) == len(want_pages):
                            return selected
                    else:
                        return existing_pages[:clamped_max_pages]
                if suffix in _RO_PREFLIGHT_EXTRA_EXTS:
                    raw_sheets = matched_entry.get("contact_sheet_paths") or []
                    existing_sheets = [
                        pathlib.Path(p)
                        for p in raw_sheets
                        if isinstance(p, str) and pathlib.Path(p).is_file()
                    ]
                    if existing_sheets:
                        return existing_sheets[:clamped_max_pages]
                    if existing_pages:
                        return existing_pages[:clamped_max_pages]
            elif status == "error" and suffix in _RO_PREFLIGHT_EXTRA_EXTS:
                raise RuntimeError(
                    f"ro_render_pages: host preflight failed for {src.name}: "
                    f"{preflight_render_error or 'render error'}"
                )
            break

        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", src.stem).strip("._") or "doc"
        out_dir = ro_root / "renders" / f"{safe_stem}_{uuid.uuid4().hex[:8]}"
        out_dir.mkdir(parents=True, exist_ok=True)

        if suffix == ".svg":
            rsvg_bin = shutil.which("rsvg-convert")
            if rsvg_bin:
                out_png = out_dir / "page-1.png"
                proc = subprocess.run(
                    [rsvg_bin, "-f", "png", "-o", str(out_png), str(src)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 0:
                    return [out_png]
                err_txt = (proc.stderr or proc.stdout or "").strip()[:400]
                if not shutil.which("soffice"):
                    raise RuntimeError(f"rsvg-convert failed (rc={proc.returncode}): {err_txt}")

        pdf_path: pathlib.Path
        if suffix == ".pdf":
            pdf_path = src
        elif suffix in _RO_OFFICE_EXTS or suffix == ".svg":
            soffice_bin = shutil.which("soffice") or shutil.which("libreoffice")
            if not soffice_bin:
                raise RuntimeError(
                    f"ro_render_pages: soffice/libreoffice not installed to render {suffix}"
                )
            lo_home = ro_root / "lo_home"
            lo_profile = ro_root / "lo_profile"
            lo_config = ro_root / "config"
            lo_cache = ro_root / "cache"
            lo_data = ro_root / "data"
            lo_tmp = ro_root / "tmp"
            lo_rt = (
                _READONLY_RUNTIME_DIR
                if (_READONLY_RUNTIME_DIR is not None and _READONLY_RUNTIME_DIR.is_dir())
                else (ro_root / "rt")
            )
            for d in (lo_home, lo_profile, lo_config, lo_cache, lo_data, lo_tmp, lo_rt):
                d.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(lo_rt, 0o700)
            except OSError:
                pass
            copied_src = out_dir / src.name
            shutil.copy2(src, copied_src)
            lo_env = dict(os.environ)
            # Strip GUI/D-Bus vars so GLib/GTK/dconf inside LibreOffice never
            # attempts to reach /run/user/<uid>/dconf/user or X11 under Landlock.
            for _strip_key in (
                "DISPLAY",
                "WAYLAND_DISPLAY",
                "XAUTHORITY",
                "DBUS_SESSION_BUS_ADDRESS",
            ):
                lo_env.pop(_strip_key, None)
            lo_env.update(
                {
                    "HOME": str(lo_home),
                    "XDG_CONFIG_HOME": str(lo_config),
                    "XDG_CACHE_HOME": str(lo_cache),
                    "XDG_DATA_HOME": str(lo_data),
                    "XDG_RUNTIME_DIR": str(lo_rt),
                    "TMPDIR": str(lo_tmp),
                    "TMP": str(lo_tmp),
                    "TEMP": str(lo_tmp),
                    "GSETTINGS_BACKEND": "memory",
                    "OOO_DISABLE_RECOVERY": "1",
                    "LIBREOFFICE_NO_SPLASH": "1",
                    "SAL_USE_VCLPLUGIN": "svp",
                }
            )
            lo_args = [
                "--headless",
                "--nologo",
                "--nodefault",
                "--nofirststartwizard",
                "--norestore",
                "--nolockcheck",
                f"-env:UserInstallation={lo_profile.as_uri()}",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out_dir),
                str(copied_src),
            ]
            proc = subprocess.run(
                [soffice_bin, *lo_args],
                env=lo_env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            expected_pdf = out_dir / f"{copied_src.stem}.pdf"
            pdfs = (
                [expected_pdf]
                if expected_pdf.is_file() and expected_pdf.stat().st_size > 0
                else sorted(p for p in out_dir.glob("*.pdf") if p.stat().st_size > 0)
            )
            if proc.returncode != 0 or not pdfs:
                primary_rc = proc.returncode
                primary_detail = (proc.stderr or proc.stdout or "").strip()[:300]
                fallback_rc: int | None = None
                fallback_detail = ""
                # Direct soffice.bin fallback bypasses the oosplash wrapper if a
                # distro launcher touches hardcoded paths outside RO_SCRATCH_DIR.
                soffice_real = pathlib.Path(os.path.realpath(soffice_bin))
                fallback_candidates = [
                    soffice_real.parent / "soffice.bin",
                    pathlib.Path("/usr/lib/libreoffice/program/soffice.bin"),
                ]
                fallback_bin: pathlib.Path | None = None
                for cand in fallback_candidates:
                    if (
                        cand.is_file()
                        and os.access(cand, os.X_OK)
                        and pathlib.Path(os.path.realpath(str(cand))) != soffice_real
                    ):
                        fallback_bin = cand
                        break
                if fallback_bin is not None:
                    fallback_proc = subprocess.run(
                        [str(fallback_bin), *lo_args],
                        env=lo_env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    fallback_rc = fallback_proc.returncode
                    fallback_detail = (fallback_proc.stderr or fallback_proc.stdout or "").strip()[
                        :300
                    ]
                    pdfs = (
                        [expected_pdf]
                        if expected_pdf.is_file() and expected_pdf.stat().st_size > 0
                        else sorted(p for p in out_dir.glob("*.pdf") if p.stat().st_size > 0)
                    )
                    if fallback_proc.returncode == 0 and pdfs:
                        proc = fallback_proc
                if (fallback_rc is None and (primary_rc != 0 or not pdfs)) or (
                    fallback_rc is not None and (fallback_rc != 0 or not pdfs)
                ):
                    host_note = (
                        f"; host_preflight={preflight_render_error!r}"
                        if preflight_render_error
                        else ""
                    )
                    if fallback_rc is not None:
                        raise RuntimeError(
                            f"soffice failed (primary rc={primary_rc}: {primary_detail!r}; "
                            f"fallback rc={fallback_rc}: {fallback_detail!r}, "
                            f"pdfs={len(pdfs)}{host_note})"
                        )
                    raise RuntimeError(
                        f"soffice failed (primary rc={primary_rc}: {primary_detail!r}, "
                        f"pdfs={len(pdfs)}{host_note})"
                    )
            pdf_path = pdfs[0]
        else:
            if preflight_render_error:
                raise RuntimeError(
                    f"ro_render_pages: host preflight failed for {src.name}: "
                    f"{preflight_render_error}"
                )
            raise ValueError(f"ro_render_pages: unsupported extension {suffix!r} for {src.name}")

        if want_pages is not None:
            # Group requested pages into contiguous (start, end) ranges so sparse
            # selections like pages=[1, 500] rasterize only those exact pages
            # instead of all 500 intermediate pages.
            page_ranges: list[tuple[int, int]] = []
            for pg in want_pages:
                if page_ranges and pg == page_ranges[-1][1] + 1:
                    page_ranges[-1] = (page_ranges[-1][0], pg)
                else:
                    page_ranges.append((pg, pg))
        else:
            page_ranges = [(1, clamped_max_pages)]

        pdftoppm_bin = shutil.which("pdftoppm")
        if pdftoppm_bin:
            for r_start, r_end in page_ranges:
                proc = subprocess.run(
                    [
                        pdftoppm_bin,
                        "-png",
                        "-r",
                        str(clamped_dpi),
                        "-f",
                        str(r_start),
                        "-l",
                        str(r_end),
                        str(pdf_path),
                        str(out_dir / "page"),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()[:400]
                    raise RuntimeError(f"pdftoppm failed (rc={proc.returncode}): {detail}")
        else:
            gs_bin = shutil.which("gs")
            if not gs_bin:
                raise RuntimeError(
                    "ro_render_pages: neither pdftoppm nor gs is installed to rasterize PDF"
                )
            for r_start, r_end in page_ranges:
                prefix = f"page-{r_start}-" if len(page_ranges) > 1 else "page-"
                proc = subprocess.run(
                    [
                        gs_bin,
                        "-q",
                        "-dSAFER",
                        "-dNOPAUSE",
                        "-dBATCH",
                        "-sDEVICE=png16m",
                        f"-r{clamped_dpi}",
                        f"-dFirstPage={r_start}",
                        f"-dLastPage={r_end}",
                        f"-sOutputFile={out_dir / (prefix + '%d.png')}",
                        str(pdf_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()[:400]
                    raise RuntimeError(f"gs failed (rc={proc.returncode}): {detail}")

        rendered = sorted(
            (p for p in out_dir.glob("page-*.png") if p.is_file() and p.stat().st_size > 0),
            key=_page_sort_key,
        )
        if want_pages is None:
            rendered = rendered[:clamped_max_pages]

        if not rendered:
            raise RuntimeError(f"ro_render_pages: rasterizer produced 0 PNG pages for {src.name}")
        return rendered

    return ro_render_pages


def main() -> None:
    """Read requests, run them, answer — until stdin closes or the tool kills
    the process. Either ending is normal from this side: the tool owns the
    lifecycle (idle reaping, LRU eviction, timeout kill)."""
    _enable_cwd_imports()
    if not _EXTERNAL_PYTHON_SPAWN:
        _enable_extra_site_packages()
    _install_scrub_channel()
    ro_root = _configure_readonly_sandbox()
    # Installed strictly after the RO sandbox hook: PEP 578 stops invoking later
    # hooks once one raises, so sandbox-denied writes never enter our write sink.
    _install_write_observer()
    namespace: dict[str, Any] = {
        "__name__": "__eval__",
        "__doc__": NAMESPACE_DOC,
        # Pre-bound so the documented form works with no import line; see
        # _LazySecrets for why this is a proxy rather than the real mapping.
        "secrets": _LazySecrets(),
    }
    prev_builtins: dict[str, Any] = {}
    _sentinel = object()
    if ro_root is not None:
        render_helper = _make_ro_render_pages(ro_root)
        namespace["RO_SCRATCH_DIR"] = ro_root
        namespace["ro_render_pages"] = render_helper
        # Bind into ``builtins`` as well so ``exec(code, {"__name__": "__main__"})``,
        # ``runpy.run_path(...)``, and imported helpers resolve both names without
        # raising ``NameError``. Restored cleanly in ``finally`` for in-process tests.
        for bname, bval in (
            ("RO_SCRATCH_DIR", ro_root),
            ("ro_render_pages", render_helper),
        ):
            prev_builtins[bname] = getattr(builtins, bname, _sentinel)
            setattr(builtins, bname, bval)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("request is not a JSON object")
            except ValueError:
                # The tool only writes well-formed lines; anything else on stdin
                # means the pipe is not worth trusting further.
                continue
            response = _handle(namespace, request)
            _PROTOCOL_OUT.write(json.dumps(response) + "\n")
            _PROTOCOL_OUT.flush()
    finally:
        for bname, prev_val in prev_builtins.items():
            if prev_val is _sentinel:
                with contextlib.suppress(AttributeError):
                    delattr(builtins, bname)
            else:
                setattr(builtins, bname, prev_val)


if __name__ == "__main__":
    # The Linux comm axis (see :func:`procname.brand_this_process`): macOS names
    # this worker from the image its parent exec'd it through, Linux has no such
    # image, so the process has to name itself. Called in the ``__main__``
    # branch rather than inside ``main()`` because ``main()`` is callable
    # in-process (the suite calls it), and a comm set on the CALLER's thread
    # would outlive the call.
    with contextlib.suppress(Exception):
        from local_operator import procname

        procname.brand_this_process()
    main()
