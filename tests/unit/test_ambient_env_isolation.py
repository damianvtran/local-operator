"""Every environment variable production code reads is either scrubbed by the
autouse isolation fixture or allow-listed here with a reason.

WHY. Two incidents in one week had the same shape — a test reaching the real
machine through a variable inherited from the developer's shell despite an
isolated ``HOME``: a QA driver inherited ``LOP_MOBILE_CHILD_RESUME`` from the
operator's own runtime and created that id in a store, and a headless fork
e2e test inherited ``CMUX_WORKSPACE_ID``/``CMUX_SURFACE_ID`` and renamed the
operator's LIVE cmux window (#648). ``tests/conftest.py`` scrubs a list,
``_AMBIENT_VARS``; this test is what keeps that list complete as the code
grows a new ``os.environ.get("...")``.

HOW. Walk ``local_operator/`` by AST for every read of an environment
variable: ``os.environ[...]``/``.get``/``.pop``/``in os.environ``,
``os.getenv``, and ``<mapping>.get(<NAME>)`` where ``<NAME>`` is a module
constant whose value looks like an environment variable — the shape the cmux
helpers use (``env.get(WORKSPACE_ENV)`` with ``env`` defaulting to
``os.environ``). Every name found must be in ``_AMBIENT_VARS`` or in
:data:`_HARMLESS` with a reason a reviewer can check. A name in BOTH is a
defect too (the reason is stale), and so is an allow-list entry nothing reads.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest

from tests.conftest import _AMBIENT_VARS

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "local_operator"

#: Variables production code reads that CANNOT name a real-machine resource a
#: test could damage or a credential that could change what a test does, with
#: the reason. Terminal identity and platform plumbing are here; anything that
#: names a session, a config dir, a window, a socket, a token or a provider is
#: NOT, and belongs in ``_AMBIENT_VARS``.
_HARMLESS: dict[str, str] = {
    # -- platform / process plumbing ---------------------------------------
    "PATH": "binary lookup; scrubbing it would break every subprocess",
    "PYTHONIOENCODING": "explicit stdio encoding override; tests set it deliberately",
    "SHELL": "which shell to spawn for bash; a name, not a resource",
    "COMSPEC": "Windows shell name",
    "SystemRoot": "Windows system dir",
    "SYSTEMROOT": "Windows system dir (read by _is_legacy_wsl_bash)",
    "WINDIR": "Windows system dir (read by _is_legacy_wsl_bash)",
    "LOCALAPPDATA": "Windows app-data root (HOME analogue; tests redirect HOME)",
    "TMPDIR": "scratch root; pytest's tmp_path already lives under it",
    "USER": "display only (banner / peer messaging labels)",
    "EDITOR": "which editor /edit spawns; tests never spawn one",
    "VISUAL": "which editor /edit spawns; tests never spawn one",
    "PIPX_HOME": "install-location detection for the update hint; read-only",
    "XDG_STATE_HOME": "log dir root; tests redirect HOME and the log dir under it",
    "LOG_LEVEL": "verbosity only",
    "ANONYMIZED_TELEMETRY": "set to 0 for chromadb; never read back",
    # -- the current user's identity and Windows path plumbing --------------
    # Read by `supervisors.real_home()` to answer "what is this machine's real
    # home?" on Windows. NOT deleted by the suite, and that is deliberate:
    # `isolate_environment` REDIRECTS it to a per-test scratch home beside HOME
    # (tests/conftest.py), which is stronger than scrubbing — the profile
    # `real_home()` compares against IS the sandbox one, which is what makes
    # `unit_is_addressable`/`config_lives_in_real_home` answer about the sandbox
    # rather than the operator. Listing it in `_AMBIENT_VARS` would instead
    # DELETE that redirected value and make `real_home()` answer None on
    # Windows, turning every installer guard into "not addressable" and refusing
    # the very paths a Windows test means to exercise.
    "USERPROFILE": "Windows profile root; redirected to a scratch home, never deleted",
    # The POSIX half of the pair above, read by `local_operator/sdk.py`'s
    # isolation checks for two COMPARISON-only answers: whether the process
    # home is the uid's real one (the cache tripwire — a read that can only
    # REFUSE), and what to restore after scoping a spawned child (which
    # REPLACES HOME with the declared agent home rather than forwarding it).
    # Redirected (never deleted) for the same reason as USERPROFILE: the
    # scratch value is what every cell is written against.
    "HOME": "redirected to a scratch home for every test; SDK reads compare, never forward",
    # `supervisors.current_user_id()` (the Task Scheduler logon trigger) and
    # `mobile.auth._account()` (the portal's account key) both name the PERSON,
    # not a resource a test can damage. The trigger is best-effort by design: an
    # unqualified id already falls back to the creating user, so an inherited
    # value changes which principal a task NAMES, and the task arm refuses a
    # store outside the real profile long before it can register one.
    "COMPUTERNAME": "this machine's own name, so Guard reads \\\\NAME\\C$ as drive C; compared as "
    "text on Windows only, never opened or contacted",
    "USERNAME": "current-user identity for the task logon trigger / portal account key",
    "USERDOMAIN": "current-user domain, same as USERNAME; best-effort, falls back to the creator",
    # `settings_io._looks_executable` on Windows: does a bare path resolve to a
    # program? Binary lookup, exactly like PATH above, with the standard list as
    # its fallback when unset.
    "PATHEXT": "Windows executable-extension list for a path probe; binary lookup, like PATH",
    # -- terminal capability probes (read-only, cosmetic) --------------------
    "TERM": "colour/capability probe; tests pin it themselves",
    "COLORTERM": "colour-capability probe; reported by /info, names no machine resource",
    "TERM_PROGRAM": "terminal identity for tab-title / notification routing",
    "NO_COLOR": "colour probe; tests pin it themselves",
    # Set by pytest for the duration of each test phase and read by the
    # live-store guard (``session/cleanup.py::_test_run_reason``) as ONE of its
    # three test-run signals. Not scrubbed, deliberately: scrubbing would delete
    # the runner's own variable mid-test, and an INHERITED value can only make
    # production code treat a process as a test run — the conservative
    # direction, since that path refuses store deletions. It names no machine
    # resource and no credential, so nothing can be damaged or re-pointed by it.
    "PYTEST_CURRENT_TEST": "runner's per-test marker; inherited, it only tightens refusals",
    # Textual reads this once as a ``Final`` at ``textual.constants`` import;
    # ``guard_pixel_mouse_latch`` sets it to 0 and DEFERS only to an inherited
    # value Textual itself honours (one that parses as an int), treating an
    # unparseable one as absent. Selects a parser gate, names nothing on the
    # machine, and the parser-side tests pin the constant by attribute rather
    # than reading the environment.
    "TEXTUAL_SMOOTH_SCROLL": "in-band resize negotiation gate; a switch, not a resource",
    "TMUX": "presence probe for terminal-title routing; never used to address a pane",
    "KITTY_WINDOW_ID": "presence probe for terminal-title routing",
    "ITERM_SESSION_ID": "presence probe for terminal detection; never used to address",
    "WEZTERM_PANE": "presence probe for terminal detection; never used to address",
    # /info reports WHICH multiplexer is in use for a bug report. Presence
    # only: `info.collect._multiplexer` reads the NAME of the marker and
    # never its value, because a value carries a socket path or a workspace
    # id -- identifying, and this screen is pasted into public issues.
    "STY": "presence probe for multiplexer detection; value never read",
    "ZELLIJ": "presence probe for multiplexer detection; value never read",
    "CMUX_SOCKET_PATH": "presence probe for multiplexer detection; value never read",
    "WEZTERM_EXECUTABLE": "binary path probe for terminal detection",
    "GHOSTTY_BIN": "binary path probe for terminal detection",
    "GHOSTTY_RESOURCES_DIR": "presence probe for terminal detection",
    "SSH_TTY": "presence probe (remote session -> no local terminal spawn)",
    "SSH_CONNECTION": "presence probe (remote session -> no local terminal spawn)",
    # -- lop's own cosmetic/limit switches (no resource named) --------------
    "LOCAL_OPERATOR_NO_NERD_ICONS": "glyph set switch",
    "LOCAL_OPERATOR_NO_SHIMMER": "animation switch; the visual harness sets it",
    "LOCAL_OPERATOR_NO_TERMINAL_TITLE": "title-escape switch",
    "LOCAL_OPERATOR_NO_MODE_RESET": "kill switch for the in-band resize reset escape",
    "LOCAL_OPERATOR_NO_MULTIPLEXER_RESUME": "kill switch for the pane resume marker; safer ON",
    "LOCAL_OPERATOR_NO_HERDR": "kill switch for the Herdr Agents-panel reporter; safer ON",
    "LOCAL_OPERATOR_NO_NOTIFICATIONS": "desktop-notification kill switch (safer ON)",
    "LOCAL_OPERATOR_AT_REFERENCES": "@ reference expansion kill switch; 0 disables it",
    "LOCAL_OPERATOR_IMAGES": "inline-image protocol switch",
    "LOCAL_OPERATOR_GREP_ENGINE": "rg vs python grep",
    "LOCAL_OPERATOR_MCP_TIMEOUT_MS": "a timeout",
    "LOCAL_OPERATOR_MCP_UVX_DIRECT": (
        "opt-out to keep raw uvx for stdio MCP servers; either value launches the "
        "configured server's same program, and the resolver's tests set it explicitly"
    ),
    "LOCAL_OPERATOR_SPILL_MAX_BYTES": "a size limit",
    "LOCAL_OPERATOR_INTERNAL_READ_LIMIT": "a size limit; 0 disables internal-URL shaping",
    "LOCAL_OPERATOR_SCHEDULED_TASK_TIMEOUT_SECONDS": "a timeout",
    "LOCAL_OPERATOR_CONTEXT_FILES": "extra context file names, read relative to cwd",
    "LOCAL_OPERATOR_SKILL_EXTRA_ROOTS": "extra skill roots; read-only directories",
    # The backend's resolved-language chain reads these beside the config file:
    # `LOP_LANG` is a documented step in that chain and `LOP_I18N` is the per-run
    # escape hatch. Neither names a resource a spawned runtime could damage; they
    # only pick which catalogue a server-generated label renders in, so a test may
    # inherit them deliberately.
    "LOP_LANG": "language override in the resolved-language chain; picks a catalogue",
    "LOP_I18N": "per-run i18n escape hatch; picks a catalogue",
    "LOP_SESSION_GRACE_S": "runtime residency grace; a duration",
    "LOP_SETTINGS_INTENT_BUDGET_S": (
        "QA override of the settings-intent retry budget; a duration, and the "
        "settings-intents tests delete it themselves"
    ),
    "LOP_ANSWER_INTENT_BUDGET_S": (
        "QA override of the durable answer-intent retry budget; a duration, the same "
        "class as LOP_SETTINGS_INTENT_BUDGET_S: it only moves the deadline an answer "
        "intent stops retrying at, never a secret or a path, and an inherited value "
        "cannot make a failing test pass"
    ),
    "LOP_BUILD_SETTLE_S": "runtime self-refresh settle; a duration",
    "LOP_BUILD_STAGGER_S": "runtime self-refresh stagger; a duration",
    "LOP_RUNTIME_DEBUG_STACKS": "debug dump switch; on by default, 0 disables it",
    "LOP_RUNTIME_STALL_SECONDS": (
        "the runtime's own stall bound; a duration, not a resource a test can damage, and "
        "the tests that spawn a real runtime strip every LOP_* variable before the spawn "
        "(test_runtime_detachment._isolate), so a value from the operator's shell cannot "
        "reach a child. An inherited SMALLER bound could only make a spawned runtime die "
        "earlier — loudly, never a silent pass"
    ),
    "LOP_RUNTIME_BOOT_STALL_SECONDS": (
        "the same bound's BOOT phase; a duration, and the same class as the steady knob "
        "above (a real-runtime cell reads the value it armed with out of the child's own "
        "dump header, and every LOP_* variable is stripped before a spawn). It can only "
        "move the deadline a runtime fires at, never what a test asserts"
    ),
    "LO_MOBILE_NO_DIAL": "disables the mobile dial-out; safer ON",
    "LOP_TUNNEL_NO_REARM": (
        "disables the re-arm on a credential write; it can only withhold starting a "
        "parked connector, never cause one"
    ),
    # -- evaluation adapter fds: only meaningful inside a spawned adapter ----
    "LO_ADAPTER_LAUNCH_IDENTITY": "adapter child handshake; unset outside the harness",
    "LO_ADAPTER_OWNER_FD": "adapter child fd; unset outside the harness",
    "LO_ADAPTER_REQUEST_FD": "adapter child fd; unset outside the harness",
    "LO_ADAPTER_RESPONSE_FD": "adapter child fd; unset outside the harness",
    # -- provider endpoints (not credentials) -------------------------------
    "KIMI_OAUTH_HOST": "OAuth host override; a URL, no token",
    "KIMI_CODE_OAUTH_HOST": "OAuth host override; a URL, no token",
    "RADIENT_API_BASE_URL": "base URL override; no token",
    "RADIENT_CLIENT_ID": "public OAuth client id; not a secret",
    "CMUX_BUNDLED_CLI_PATH": "where the cmux binary is; a path, not a window",
}

_ENV_SHAPE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$|^SystemRoot$")


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """``NAME = "SOME_ENV_VAR"`` at module scope → ``{NAME: SOME_ENV_VAR}``."""
    found: dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and _ENV_SHAPE.match(node.value.value)
        ):
            found[node.targets[0].id] = node.value.value
    return found


def _env_aliases(tree: ast.Module) -> tuple[set[str], set[str], set[str]]:
    """Local names bound to ``os``, ``os.environ`` and ``os.getenv`` in ``tree``.

    ``from os import environ``, ``from os import environ as env``,
    ``from os import getenv``, ``import os as o`` and ``env = os.environ`` at
    module scope all make a later ``env.get("X")`` / ``getenv("X")`` /
    ``o.getenv("X")`` an environment read that the ``os.``-prefixed matcher
    alone would miss (review rounds 2 and 3, R2-5 / R3-6). ``dict(os.environ)``
    copies are also followed: ``dict(os.environ).get("X")`` is an env read.
    """
    oses: set[str] = {"os"}
    environs: set[str] = set()
    getenvs: set[str] = set()
    environ_assigns: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    oses.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name == "environ":
                    environs.add(alias.asname or alias.name)
                elif alias.name == "getenv":
                    getenvs.add(alias.asname or alias.name)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "environ"
            and isinstance(node.value.value, ast.Name)
        ):
            environ_assigns.append((node.targets[0].id, node.value.value.id))
    for target_name, owner_name in environ_assigns:
        if owner_name in oses:
            environs.add(target_name)
    return oses, environs, getenvs


def _is_environ(node: ast.AST, aliases: set[str] = frozenset()) -> bool:  # type: ignore[assignment]
    if isinstance(node, ast.Attribute) and node.attr == "environ":
        return True
    if isinstance(node, ast.Name) and node.id in aliases:
        return True
    # ``dict(os.environ)`` / ``dict(environ)``: a copy is still the environment.
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and len(node.args) == 1
        and _is_environ(node.args[0], aliases)
    )


def _env_read_sites(
    tree: ast.Module, resolve: Callable[[ast.AST], str | None]
) -> list[tuple[str, int]]:
    """Every ``(variable, line)`` the module reads from the environment.

    ONE walker, used by the package audit AND the shape tests: a shape test
    over a private copy of the walker proves the copy, not the audit (R3-6
    found the two had already drifted on ``getenv``). ``resolve`` turns a key
    node into a variable name or ``None``; the caller decides how a name
    resolves (module-local constants only, or the package-wide set).
    """
    oses, environs, getenvs = _env_aliases(tree)
    found: list[tuple[str, int]] = []

    def note(name: str | None, node: ast.AST) -> None:
        if name is not None:
            found.append((name, getattr(node, "lineno", 0)))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if not node.args:
                continue
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id in oses
            ) or (isinstance(func, ast.Name) and func.id in getenvs):
                note(resolve(node.args[0]), node)
            elif isinstance(func, ast.Attribute) and func.attr in ("get", "pop", "setdefault"):
                if _is_environ(func.value, environs):
                    note(resolve(node.args[0]), node)
                else:
                    # ``env.get(WORKSPACE_ENV)``: a mapping parameter that
                    # defaults to os.environ. Only a CONSTANT key counts;
                    # a literal here would be a dict lookup, not the env.
                    if isinstance(node.args[0], (ast.Name, ast.Attribute)):
                        note(resolve(node.args[0]), node)
        elif isinstance(node, ast.Subscript) and _is_environ(node.value, environs):
            note(resolve(node.slice), node)
        elif isinstance(node, ast.Compare) and any(
            _is_environ(c, environs) for c in node.comparators
        ):
            note(resolve(node.left), node)
    return found


_ENV_CONST_LINE_RE = re.compile(
    r"(?:^|[;(])\s*[A-Za-z_][A-Za-z0-9_]*\s*\)?\s*=\s*(?:[rRuUbBfF]{0,2}[\"']|\(|\\)",
    re.MULTILINE,
)
_ENV_READ_RE = re.compile(r"\b(?:environ|getenv)\b|\.(?:\s|\\\r?\n)*(?:get|pop|setdefault)\b")


@functools.lru_cache(maxsize=1)
def env_reads() -> dict[str, set[str]]:
    """Variable name → the ``file:line`` sites that read it (cached once per module)."""
    # First pass: every env-shaped module constant across the package, so a
    # constant defined in ``terminals.py`` and read in ``spawn/cmux.py``
    # resolves. Sound prefilter skips `ast.parse` only on files that contain no
    # top-level string/parenthesized/continued constant assignment AND no
    # environ/getenv/.get/.pop/.setdefault read (allowing whitespace/backslashes).
    shared: dict[str, str] = {}
    trees: list[tuple[str, ast.Module, dict[str, str]]] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        has_read = bool(_ENV_READ_RE.search(source))
        has_const = bool(_ENV_CONST_LINE_RE.search(source))
        if not has_read and not has_const:
            continue
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(source, filename=rel)
        local = _module_constants(tree)
        if has_read:
            trees.append((rel, tree, local))
        if local:
            shared.update(local)

    reads: dict[str, set[str]] = {}

    for rel, tree, local in trees:

        def resolve(key: ast.AST, _local: dict[str, str] = local) -> str | None:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                return key.value if _ENV_SHAPE.match(key.value) else None
            if isinstance(key, ast.Name):
                return _local.get(key.id) or shared.get(key.id)
            if isinstance(key, ast.Attribute):
                return _local.get(key.attr) or shared.get(key.attr)
            return None

        for name, line in _env_read_sites(tree, resolve):
            reads.setdefault(name, set()).add(f"{rel}:{line}")
    return reads


def _reads_in(source: str) -> set[str]:
    """The walker's verdict on a synthetic module (for the shape tests)."""
    tree = ast.parse(source)
    local = _module_constants(tree)

    def resolve(key: ast.AST) -> str | None:
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value if _ENV_SHAPE.match(key.value) else None
        if isinstance(key, ast.Name):
            return local.get(key.id)
        return None

    return {name for name, _line in _env_read_sites(tree, resolve)}


@pytest.mark.parametrize(
    "source",
    [
        "import os\nx = os.environ.get('CMUX_SURFACE_ID')\n",
        "import os\nx = os.getenv('CMUX_SURFACE_ID')\n",
        "import os\nx = os.environ['CMUX_SURFACE_ID']\n",
        "import os\nx = 'CMUX_SURFACE_ID' in os.environ\n",
        "from os import environ\nx = environ.get('CMUX_SURFACE_ID')\n",
        "from os import environ as env\nx = env['CMUX_SURFACE_ID']\n",
        "from os import getenv\nx = getenv('CMUX_SURFACE_ID')\n",
        "from os import getenv as ge\nx = ge('CMUX_SURFACE_ID')\n",
        "import os\nenv = os.environ\nx = env.get('CMUX_SURFACE_ID')\n",
        "import os\nK = 'CMUX_SURFACE_ID'\nx = os.environ.get(K)\n",
        "K = 'CMUX_SURFACE_ID'\ndef f(env):\n    return env.get(K)\n",
        "import os as o\nx = o.getenv('CMUX_SURFACE_ID')\n",
        "import os as o\nx = o.environ.get('CMUX_SURFACE_ID')\n",
        "import os as o\nenv = o.environ\nx = env['CMUX_SURFACE_ID']\n",
        "import os\nx = dict(os.environ).get('CMUX_SURFACE_ID')\n",
        "from os import environ\nx = dict(environ)['CMUX_SURFACE_ID']\n",
    ],
)
def test_the_walker_sees_every_read_shape(source: str) -> None:
    assert "CMUX_SURFACE_ID" in _reads_in(source), source


def test_every_environment_variable_read_is_scrubbed_or_explained() -> None:
    reads = env_reads()
    scrubbed = set(_AMBIENT_VARS)
    unaccounted = sorted(name for name in reads if name not in scrubbed and name not in _HARMLESS)
    assert not unaccounted, "\n".join(
        [
            "Production code reads these environment variables and the test suite "
            "neither scrubs them (tests/conftest.py _AMBIENT_VARS) nor explains why "
            "an inherited value is harmless (_HARMLESS in this file). A variable that "
            "names a real-machine resource — a session, a window, a socket, a config "
            "dir, a credential — goes in _AMBIENT_VARS. So does an ESCAPE HATCH that "
            "waives a rule the suite asserts (ALLOW_NESTED_SESSION, "
            "NOTIFY_TEST_HOSTING): inheriting it makes every cell take the allow path "
            "while looking like it tested the refusal.",
            *(f"  {name}: {', '.join(sorted(reads[name]))}" for name in unaccounted),
        ]
    )


@pytest.mark.parametrize("collect_only", [True, False])
def test_inherited_trace_destination_is_untouched_by_real_collection(
    tmp_path: Path, collect_only: bool
) -> None:
    """A fresh pytest must scrub before relay captures open_trace's destination.

    Importing trace only inside a test body misses this defect: the ordinary
    network test imports relay during collection, before autouse fixtures run.
    Execute that actual trace-producing memo test in a fresh interpreter, not a
    stub writer or a reload of an already-scrubbed module. The sentinel is our
    own file, never an operator trace. Collection-only and execution both must
    leave its bytes identical; the latter failed with 23 appended rows before
    the precollection scrub, even though the memo test itself passed.
    """
    repo = ROOT
    sentinel = tmp_path / "inherited.jsonl"
    original = b"synthetic operator trace sentinel\n"
    sentinel.write_bytes(original)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator"),
        "PATH": os.environ.get("PATH", ""),
        "TERM": "xterm-256color",
        "LOP_OPEN_TRACE": str(sentinel),
    }
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/network/test_session_plane.py::"
        "test_the_owner_open_frame_memo_serves_a_settled_repeat_without_touching_the_journal",
        "-q",
        "-n0",
        "--basetemp",
        str(tmp_path / "child-pytest"),
    ]
    if collect_only:
        command.append("--collect-only")
    result = subprocess.run(
        # Status-only: the default contract refuses before spawn on Darwin.
        [
            sys.executable,
            str(repo / "scripts" / "run_bounded.py"),
            "--contract=command-status",
            "--timeout",
            "120",
            "--",
        ]
        + command,
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert ("1 test collected" if collect_only else "1 passed") in output, output
    assert sentinel.read_bytes() == original, "collection captured the inherited trace destination"

    # Positive control: the writer is live. An explicit isolated opt-in after
    # pytest's startup still works in a production subprocess, so the safety
    # assertion above cannot pass because tracing was disabled in production.
    owned = tmp_path / "explicit.jsonl"
    opted_in = subprocess.run(
        [
            sys.executable,
            "-c",
            "from local_operator.session import open_trace; "
            "assert open_trace.enabled(); open_trace.mark('explicit', session='synthetic')",
        ],
        cwd=repo,
        env={**env, "LOP_OPEN_TRACE": str(owned)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert opted_in.returncode == 0, opted_in.stdout + opted_in.stderr
    assert '"stage":"explicit"' in owned.read_text(), "explicit trace writer was not exercised"
    assert sentinel.read_bytes() == original


def test_cmux_identity_is_scrubbed() -> None:
    """The #648 incident, pinned by name: a test must never inherit the
    operator's live cmux window."""
    for name in ("CMUX_WORKSPACE_ID", "CMUX_SURFACE_ID", "CMUX_PANEL_ID", "CMUX_TAB_ID"):
        assert name in _AMBIENT_VARS, name


def test_no_variable_is_both_scrubbed_and_called_harmless() -> None:
    both = sorted(set(_AMBIENT_VARS) & set(_HARMLESS))
    assert not both, f"pick one: {both}"


def test_harmless_list_is_not_stale() -> None:
    reads = env_reads()
    stale = sorted(name for name in _HARMLESS if name not in reads)
    assert not stale, f"_HARMLESS names nothing reads any more: {stale}"


def test_every_harmless_entry_has_a_reason() -> None:
    """Every ``_HARMLESS`` entry carries a non-empty justification.

    Checked in one loop instead of ~90 parametrized items so pytest does not
    pay 90× function-scoped conftest setup/teardown for trivial string checks.
    """
    missing = [name for name in sorted(_HARMLESS) if not _HARMLESS[name].strip()]
    assert not missing, f"_HARMLESS entries missing a reason: {missing}"


@pytest.mark.parametrize(
    "snippet",
    [
        'MY_VAR = r"OPENAI_API_KEY"\n',
        'MY_VAR = """OPENAI_API_KEY"""\n',
        'MY_VAR = \\\n    "OPENAI_API_KEY"\n',
        'MY_VAR = "OP" "ENAI_API_KEY"\n',
        'X = 1; MY_VAR = "OPENAI_API_KEY"\n',
        '(MY_VAR) = "OPENAI_API_KEY"\n',
    ],
)
def test_env_const_prefilter_matches_every_valid_constant_form(snippet: str) -> None:
    """Regression guard: `_ENV_CONST_LINE_RE` never skips valid `_module_constants` forms."""
    assert _module_constants(ast.parse(snippet)) == {"MY_VAR": "OPENAI_API_KEY"}
    assert _ENV_CONST_LINE_RE.search(snippet), snippet


def test_env_read_prefilter_matches_multiline_and_escaped_dotted_reads() -> None:
    """Regression guard: `_ENV_READ_RE` catches whitespace/backslash dotted `.get`/`.pop`."""
    for snippet in (
        "def f(env):\n    return env.\\\n    get(WORKSPACE_ENV)\n",
        "def f(env):\n    return (env\n    .pop(WORKSPACE_ENV, None))\n",
    ):
        assert _ENV_READ_RE.search(snippet), snippet
