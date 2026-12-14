"""Core unified read-only local verifier inspector tool (``inspect_target``).

Promoted into the core harness so every surface (TUI, Desktop, Mobile,
``lop exec``, SDK, and evaluation workers) shares one strictly read-only
inspection tool supporting three mutually exclusive modes:

1. ``command`` (+ optional ``timeout_s`` 1-30): read-only shell inspection with
   lexical write-pattern refusal (:func:`obvious_write`), allowlisted
   credential-free environment, process-group timeout cleanup, and secret
   scrubbing.
2. ``image_path``: direct read-only inspection of a local raster image file,
   bounded to crisp model-safe dimensions (``<= 1280`` px).
3. ``render_preview`` (+ optional ``pages`` 1-4): strictly read-only isolated
   visual rendering of ``.pdf``, ``.pptx``, ``.docx``, ``.xlsx``, ``.od*``,
   ``.svg``, or raster deliverables via :mod:`local_operator.harness.verifier_preview`
   without ever mutating the workspace or colliding with desktop Office profiles.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

from local_operator.harness.types import (
    AgentTool,
    ImageContent,
    TextContent,
    ToolResult,
)
from local_operator.harness.verifier import NOT_DISPATCHED_DETAIL
from local_operator.procstate import (
    detached_popen_kwargs,
    is_windows,
    terminate_process_tree,
)
from local_operator.redaction_shapes import scrub_secrets

#: How much of one command's stdout/stderr reaches the verifier's context.
INSPECT_OUTPUT_CHARS = 12_000

#: Bounds for the verifier's read-only local ``inspect_target`` host tool.
#: Kept as plain constants here so importing ``obvious_write`` /
#: ``INSPECT_OUTPUT_CHARS`` from the evaluation runner core never pulls in
#: application-layer imaging or shell-env modules (see ``test_isolation.py``).
VERIFIER_INSPECT_DEFAULT_TIMEOUT_S = 15
VERIFIER_INSPECT_MAX_TIMEOUT_S = 30
VERIFIER_INSPECT_MAX_COMMAND_CHARS = 8192
VERIFIER_INSPECT_MAX_IMAGE_BYTES = 50 * 1024 * 1024

#: Safe non-credential shell environment variables inherited by read-only
#: verifier inspection subprocesses (strictly excluding provider API keys).
VERIFIER_SHELL_SAFE_INHERIT_VARS: tuple[str, ...] = (
    "DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "WAYLAND_DISPLAY",
    "XDG_SESSION_TYPE",
    "LANG",
    "LC_ALL",
    "TZ",
    "TERM",
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
)
#: Additional Windows runtime variables inherited by read-only shell commands.
_WINDOWS_SHELL_SAFE_INHERIT_VARS: tuple[str, ...] = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
)
#: Standard Git for Windows install paths checked when ``bash`` is not on PATH.
_WINDOWS_GIT_BASH_RELPATHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ProgramFiles", ("Git", "bin", "bash.exe")),
    ("ProgramFiles(x86)", ("Git", "bin", "bash.exe")),
    ("LOCALAPPDATA", ("Programs", "Git", "bin", "bash.exe")),
)

#: Lexical write-deny, applied to verifier shell inspection commands.
#: Tuned against plain reads that earlier versions refused (review M4):
#: ``open('a.xlsx','rb')`` (only an ``open()`` write/append/create mode counts),
#: ``awk '$3 > 5'`` (redirection is matched outside quotes only), and
#: ``dpkg -l`` (package managers only on mutating subcommands).
_WRITE_PATTERNS = re.compile(
    r"""
    \b(?:rm|rmdir|mv|cp|tee|dd|truncate|touch|mkdir|ln|chmod|chown|chgrp|install
          |shred|unlink|rsync|patch|kill|pkill|killall|reboot|shutdown|xdotool)\b
    | \bsed\s+(?:-\w*\s+)*-i | \bperl\s+(?:-\w*\s+)*-i
    | \b(?:apt|apt-get|aptitude)\s+(?:-\S+\s+)*(?:install|remove|purge|upgrade
          |dist-upgrade|full-upgrade|autoremove|update|reinstall)\b
    | \bdpkg\s+(?:-\S+\s+)*(?:-i|--install|-r|--remove|-P|--purge|--configure
          |--unpack|--set-selections)\b
    | \b(?:pip|pip3)\s+(?:-\S+\s+)*(?:install|uninstall)\b
    | \bnpm\s+(?:install|i|uninstall|ci|update|link)\b
    | \bsnap\s+(?:install|remove|refresh|revert)\b
    | \b(?:soffice|libreoffice)\b.*--convert-to
    | \bgit\s+(?:commit|checkout|reset|apply|stash|push|rm|mv|clean)\b
    | \bgsettings\s+(?:set|reset)\b | \bdconf\s+(?:write|reset|load)\b
    | \.save\s*\( | \.(?:write_text|write_bytes|unlink|rmdir|touch|mkdir|rename)\s*\(
    | \bos\.(?:remove|unlink|rename|replace|rmdir|removedirs|makedirs|mkdir|kill|system)\b
    | \bshutil\.(?:rmtree|move|copy\w*)\b
    | \bopen\s*\(\s*[^,()]+,\s*(?:mode\s*=\s*)?[rbt]?['"][rbtU]*[wax+]
    | \bmode\s*=\s*['"][rbtU]*[wax+]
    """,
    re.X,
)
#: A redirection into a file: not ``2>&1``/``>&2`` and not ``/dev/null``-ish.
_REDIRECT = re.compile(r"(?<![0-9&])>(?!&|\s*/dev/(?:null|stderr|stdout)\b)")
_QUOTED = re.compile(r"'[^']*'" + r'|"(?:\\.|[^"\\])*"')
#: ``sh -c '...'`` (and bash/dash/zsh): its quoted argument is itself a shell
#: line, so a redirection INSIDE it is still a redirection.
_SHELL_C = re.compile(r"\b(?:ba|da|z)?sh\s+(?:-\w+\s+)*-\w*c\w*\s*$")


def _redirects(command: str, depth: int = 0) -> bool:
    """Whether ``command`` redirects into a file, ignoring quoted text.

    A ``>`` inside quotes is data (``awk '$3 > 5'``, ``python3 -c "a > b"``),
    except in the quoted argument of ``sh -c``, which is checked as a shell
    line of its own (bounded recursion).
    """
    if _REDIRECT.search(_QUOTED.sub("''", command)):
        return True
    if depth >= 3:
        return False
    for match in _QUOTED.finditer(command):
        if _SHELL_C.search(command[: match.start()]):
            inner = match.group(0)[1:-1]
            if _redirects(inner, depth + 1):
                return True
    return False


def obvious_write(command: str) -> bool:
    """Return True if ``command`` lexically looks like a state-changing write."""
    return _WRITE_PATTERNS.search(command) is not None or _redirects(command)


def _terminate_process_group(pid: int | None) -> None:
    """Best-effort cross-platform termination of an inspect child's process tree."""
    if pid is None or pid <= 0:
        return
    try:
        terminate_process_tree(pid, force=True)
    except Exception:  # noqa: BLE001 — best-effort cleanup
        pass


def _resolve_inspect_shell() -> str | None:
    """Resolve a POSIX-compatible bash/sh interpreter across POSIX and Windows."""
    if is_windows():
        found = shutil.which("bash")
        if found:
            return found
        for env_var, parts in _WINDOWS_GIT_BASH_RELPATHS:
            root = os.environ.get(env_var)
            if not root:
                continue
            candidate = os.path.join(root, *parts)
            if os.path.isfile(candidate):
                return candidate
        return None
    return shutil.which("bash") or ("/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh")


def _load_bounded_image(candidate: Path) -> ImageContent:
    """Synchronously validate, read, and bound a local raster image for offload via to_thread."""
    from local_operator.harness.verifier_preview import bound_preview_image

    stat = candidate.stat()
    if not candidate.is_file():
        raise FileNotFoundError(str(candidate))
    if stat.st_size > VERIFIER_INSPECT_MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image file exceeds {VERIFIER_INSPECT_MAX_IMAGE_BYTES} bytes limit: {candidate}"
        )
    raw_bytes = candidate.read_bytes()
    bounded_img, _w, _h = bound_preview_image(raw_bytes)
    return bounded_img


def build_local_verifier_inspector(
    *,
    cwd: Path,
    excluded_env_names: frozenset[str] = frozenset(),
    secrets: Sequence[str] = (),
    deadline: float | None = None,
    safe_inherit_vars: Sequence[str] = VERIFIER_SHELL_SAFE_INHERIT_VARS,
) -> AgentTool:
    """Build the read-only local ``inspect_target`` host tool for ``Session.verify_completion``.

    Passed via ``host_tools=[...]`` so ``counted_host_tools`` enforces
    ``max_commands`` and ``typed_evidence.record_result`` stamps
    ``Evidence ID: inspection-N`` receipts for text, direct image, and rendered
    visual preview inspections.
    """
    from local_operator.harness.verifier_preview import (
        DEFAULT_MAX_PREVIEW_PAGES,
        DEFAULT_PREVIEW_TIMEOUT_S,
        render_deliverable_preview,
    )
    from local_operator.tools.shell_env import (
        MODE_ALLOWLIST,
        ShellEnvironmentPolicy,
        child_environment,
    )

    inherit_vars = tuple(safe_inherit_vars)
    if is_windows():
        inherit_vars = (*inherit_vars, *_WINDOWS_SHELL_SAFE_INHERIT_VARS)
    shell_policy = ShellEnvironmentPolicy(
        mode=MODE_ALLOWLIST,
        inherit=inherit_vars,
        exclude=excluded_env_names,
    )

    def _not_dispatched(tool_call_id: str, message: str) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text=message)],
            is_error=True,
            details={NOT_DISPATCHED_DETAIL: True},
        )

    async def execute(  # type: ignore[no-untyped-def]
        tool_call_id, args, signal=None, on_update=None, context=None
    ):
        del signal, on_update, context
        arguments = dict(args or {})
        unknown = set(arguments) - {"command", "image_path", "render_preview", "timeout_s", "pages"}
        has_command = arguments.get("command") is not None
        has_image = arguments.get("image_path") is not None
        has_preview = arguments.get("render_preview") is not None
        has_timeout = arguments.get("timeout_s") is not None
        has_pages = arguments.get("pages") is not None
        selected_modes = int(has_command) + int(has_image) + int(has_preview)

        if unknown or selected_modes != 1:
            return _not_dispatched(
                tool_call_id,
                (
                    "Invalid arguments: supply exactly one of 'command' (with optional integer "
                    f"'timeout_s' 1-{VERIFIER_INSPECT_MAX_TIMEOUT_S}), 'image_path' alone, or "
                    "'render_preview' (with optional 'pages' array of 1-"
                    f"{DEFAULT_MAX_PREVIEW_PAGES} positive integers)."
                ),
            )

        if deadline is not None and time.monotonic() >= deadline:
            return _not_dispatched(
                tool_call_id,
                (
                    "No time left for another inspection: return your JSON assessment "
                    "object now from what you have already observed."
                ),
            )

        # Mode 1: Direct local image inspection.
        if has_image:
            if has_timeout or has_pages:
                return _not_dispatched(
                    tool_call_id,
                    "Invalid arguments: 'timeout_s' and 'pages' cannot be used with 'image_path'.",
                )
            raw_path = arguments["image_path"]
            if not isinstance(raw_path, str) or not raw_path.strip():
                return _not_dispatched(tool_call_id, "'image_path' must be a non-empty file path.")
            candidate = Path(raw_path.strip()).expanduser()
            if not candidate.is_absolute():
                candidate = cwd / candidate
            try:
                bounded_img = await asyncio.to_thread(_load_bounded_image, candidate)
            except Exception as error:  # noqa: BLE001 — non-dispatched file/image error
                return _not_dispatched(
                    tool_call_id,
                    scrub_secrets(
                        f"Unable to inspect image {raw_path!r}: {type(error).__name__}: {error}",
                        secrets,
                    ),
                )
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[bounded_img],
                is_error=False,
            )

        # Mode 2: Isolated read-only visual deliverable preview rendering.
        if has_preview:
            if has_timeout:
                return _not_dispatched(
                    tool_call_id,
                    "Invalid arguments: 'timeout_s' cannot be used with 'render_preview'.",
                )
            raw_path = arguments["render_preview"]
            if not isinstance(raw_path, str) or not raw_path.strip():
                return _not_dispatched(
                    tool_call_id, "'render_preview' must be a non-empty file path."
                )
            raw_pages = arguments.get("pages")
            pages_tuple: tuple[int, ...] = (1,)
            if raw_pages is not None:
                if (
                    not isinstance(raw_pages, list)
                    or not 1 <= len(raw_pages) <= DEFAULT_MAX_PREVIEW_PAGES
                    or any(type(item) is not int or item < 1 for item in raw_pages)
                ):
                    return _not_dispatched(
                        tool_call_id,
                        (
                            "Invalid arguments: 'pages' must be a non-empty array of 1-"
                            f"{DEFAULT_MAX_PREVIEW_PAGES} positive integers."
                        ),
                    )
                pages_tuple = tuple(raw_pages)

            candidate = Path(raw_path.strip()).expanduser()
            if not candidate.is_absolute():
                candidate = cwd / candidate

            effective_preview_timeout = DEFAULT_PREVIEW_TIMEOUT_S
            if deadline is not None:
                effective_preview_timeout = min(
                    effective_preview_timeout, max(1.0, deadline - time.monotonic())
                )

            preview = await asyncio.to_thread(
                render_deliverable_preview,
                candidate,
                pages=pages_tuple,
                max_pages=DEFAULT_MAX_PREVIEW_PAGES,
                timeout_s=effective_preview_timeout,
            )
            if not preview.ok:
                message = scrub_secrets(preview.error or preview.summary, secrets)
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="inspect_target",
                    content=[TextContent(text=message)],
                    is_error=True,
                    details={NOT_DISPATCHED_DETAIL: True} if preview.not_dispatched else None,
                )
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[
                    TextContent(text=scrub_secrets(preview.summary, secrets)),
                    *preview.images,
                ],
                is_error=False,
            )

        # Mode 3: Read-only shell inspection path.
        if has_pages:
            return _not_dispatched(
                tool_call_id,
                "Invalid arguments: 'pages' can only be used with 'render_preview'.",
            )
        command = arguments.get("command")
        raw_timeout = arguments.get("timeout_s")
        timeout = VERIFIER_INSPECT_DEFAULT_TIMEOUT_S if raw_timeout is None else raw_timeout
        if (
            not isinstance(command, str)
            or not command.strip()
            or type(timeout) is not int
            or not 1 <= timeout <= VERIFIER_INSPECT_MAX_TIMEOUT_S
        ):
            return _not_dispatched(
                tool_call_id,
                (
                    "Invalid arguments: supply a non-empty 'command' and an integer "
                    f"'timeout_s' between 1 and {VERIFIER_INSPECT_MAX_TIMEOUT_S}."
                ),
            )
        if len(command) > VERIFIER_INSPECT_MAX_COMMAND_CHARS:
            return _not_dispatched(tool_call_id, "Refused: command is too long.")
        if obvious_write(command):
            return _not_dispatched(
                tool_call_id,
                (
                    "Refused: that command looks like it writes or changes state. "
                    "Only read the deliverable (or use 'render_preview' to visually render "
                    "documents, slides, spreadsheets, PDFs, or SVGs without mutating files)."
                ),
            )

        shell_bin = _resolve_inspect_shell()
        if shell_bin is None:
            return _not_dispatched(
                tool_call_id,
                (
                    "Refused: no bash interpreter found on this Windows host "
                    "(install Git for Windows to enable read-only shell inspection)."
                ),
            )

        effective_timeout = float(timeout)
        if deadline is not None:
            effective_timeout = min(effective_timeout, max(0.5, deadline - time.monotonic()))

        clean_env = child_environment(shell_policy)
        proc = await asyncio.create_subprocess_exec(
            shell_bin,
            "-c",
            command,
            cwd=str(cwd),
            env=clean_env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **detached_popen_kwargs(),
        )
        timed_out = False
        try:
            stdout_raw, stderr_raw = await asyncio.wait_for(
                proc.communicate(), timeout=effective_timeout
            )
        except asyncio.TimeoutError:
            timed_out = True
            _terminate_process_group(proc.pid)
            try:
                stdout_raw, stderr_raw = await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except Exception:  # noqa: BLE001 — best-effort drain after kill
                stdout_raw, stderr_raw = b"", b""
        except BaseException:
            _terminate_process_group(proc.pid)
            try:
                await proc.wait()
            except Exception:  # noqa: BLE001
                pass
            raise

        stdout_text = scrub_secrets(stdout_raw.decode("utf-8", errors="replace"), secrets)
        stderr_text = scrub_secrets(stderr_raw.decode("utf-8", errors="replace"), secrets)
        if len(stdout_text) > INSPECT_OUTPUT_CHARS:
            stdout_text = (
                stdout_text[:INSPECT_OUTPUT_CHARS] + f"\n[TRUNCATED: {len(stdout_text)} chars]"
            )
        if len(stderr_text) > INSPECT_OUTPUT_CHARS:
            stderr_text = (
                stderr_text[:INSPECT_OUTPUT_CHARS] + f"\n[TRUNCATED: {len(stderr_text)} chars]"
            )
        exit_label = "none" if timed_out or proc.returncode is None else str(proc.returncode)
        text = (
            f"exit_code: {exit_label}\n"
            f"timed_out: {str(timed_out).lower()}\n"
            f"stdout:\n{stdout_text}\n"
            f"stderr:\n{stderr_text}\n"
        )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text=text)],
            is_error=False,
        )

    return AgentTool(
        name="inspect_target",
        label="Inspect target",
        description=(
            "Run a strictly READ-ONLY inspection on the target workspace. Supply exactly one of:\n"
            "- 'command' (optional 'timeout_s' 1-30): run a compound read-only shell command "
            "(cat, ls, python3 -c to inspect files/values/formulas, pdftotext, git log/status, "
            "sqlite3 SELECT, etc.).\n"
            "- 'image_path': inspect a local raster image file visually.\n"
            "- 'render_preview' (optional 'pages', default [1], max 4): render a read-only visual "
            "preview of a .pdf, .pptx, .docx, .xlsx, .od*, .svg, or raster deliverable in an "
            "isolated temporary directory without touching the workspace.\n"
            "Never modify files or state. Successful calls return Evidence IDs (inspection-N) you "
            "can cite in your JSON assessment."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Read-only shell command to run inside the target workspace.",
                },
                "image_path": {
                    "type": "string",
                    "description": (
                        "Local raster image file path to inspect visually (mutually exclusive "
                        "with 'command', 'render_preview', 'timeout_s', and 'pages')."
                    ),
                },
                "render_preview": {
                    "type": "string",
                    "description": (
                        "Path to a visual deliverable (.pdf, .pptx, .docx, .xlsx, .od*, .svg, "
                        "or raster image) to render read-only in an isolated temp dir (mutually "
                        "exclusive with 'command', 'image_path', and 'timeout_s')."
                    ),
                },
                "pages": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "minItems": 1,
                    "maxItems": DEFAULT_MAX_PREVIEW_PAGES,
                    "description": (
                        "Optional 1-based page/slide numbers for 'render_preview' "
                        f"(default [1], max {DEFAULT_MAX_PREVIEW_PAGES} pages)."
                    ),
                },
                "timeout_s": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": VERIFIER_INSPECT_MAX_TIMEOUT_S,
                    "description": (
                        "Command timeout in seconds (1-"
                        f"{VERIFIER_INSPECT_MAX_TIMEOUT_S}, default "
                        f"{VERIFIER_INSPECT_DEFAULT_TIMEOUT_S}; only with 'command')."
                    ),
                },
            },
            "additionalProperties": False,
        },
        approval_tier="read",
        execute=execute,
    )
