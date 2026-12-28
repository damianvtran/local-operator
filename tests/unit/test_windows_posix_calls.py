"""Keep names Windows Python does not have out of code Windows can reach.

``scripts/windows_posix_calls.py`` finds them; this is the ratchet, and the proof that
the finder works. It rides in ``GUARD_TESTS`` because any module can add one, and
nothing else on a pull request would notice: Linux and macOS run ``os.fchmod``
happily, and the native Windows job runs a chosen handful of files.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from scripts import windows_posix_calls as scanner

_LINUX = "Linux only (systemd, cgroups, /proc, inotify); its probe or caller refuses first"
_MACOS = "macOS only (launchd, disclaimed spawns, the signed key agent)"
#: Followed by the line in that same file that refuses. A test looks for it, because a row
#: once claimed a refusal that did not exist and hid a crash.
_REFUSED = "refused first by: "
_UNIX_SOCKET = "Unix-socket daemon; the platform check that starts it refuses on Windows"
_GENERATION = "records of a generation; install_into_generation refuses on Windows first"
_HANDLED = "the broad handler around it is the guard: no such module, use the default"
_CENSUS = "process-group census and signals; reports itself unsupported on Windows"
_GUARDRAILS = "OPEN: raises AttributeError on Windows; for the Guard path branch to fix"

#: Path -> (every use there, why it may stay). Exact, both ways: a new use fails, and
#: so does an entry whose use is gone, so the list can only shrink or be argued for.
#: Prefer a guard in the code (``procstate.is_windows()``, ``hasattr``) over a row:
#: a row is for a guard this scan cannot follow, usually one in the caller.
BASELINE: dict[str, tuple[str, str]] = {
    "analytics/recorder.py": (
        "import fcntl*2",
        "_MAINTENANCE_ELECTION_SUPPORTED is false there, so no lock is tried",
    ),
    "bounded_contract.py": (
        "os.P_PID os.WEXITED os.WNOHANG*2 os.WNOWAIT os.killpg os.waitid signal.SIGKILL*5",
        _CENSUS,
    ),
    "browser_bridge/node_host.py": ("os.fchmod signal.SIGHUP", _LINUX),
    "browser_bridge/preview_origin.py": (
        "os.O_DIRECTORY*3 os.O_NOFOLLOW*3 os.O_NONBLOCK os.getuid*2",
        _REFUSED + 'raise ValueError("durable preview pin capabilities unavailable")',
    ),
    "escaped_descendants.py": ("os.WNOHANG os.getsid", _CENSUS),
    "evaluation/evidence/store.py": (
        "import fcntl",
        _REFUSED + '"evidence bundles require POSIX flock and directory descriptors"',
    ),
    "guard/work_scope.py": (
        "os.O_NOFOLLOW os.fchmod",
        _REFUSED + 'raise OSError("cannot verify handoff root")',
    ),
    "guardrails/interrupted_worktree_add.py": ("os.killpg", _GUARDRAILS),
    "guardrails/provenance.py": ("os.killpg signal.SIGKILL", _GUARDRAILS),
    "harness_import/sources/chatgpt.py": (
        "os.O_NOFOLLOW os.O_NONBLOCK",
        _REFUSED + 'raise OSError("confined ChatGPT inbox reads are unavailable on this platform")',
    ),
    "harness_import/sources/claude_project_memory.py": (
        "os.O_DIRECTORY os.O_NOFOLLOW*2 os.O_NONBLOCK",
        _REFUSED + '"Claude project memory omitted: confined file reads are unavailable."',
    ),
    "harness_import/sources/grokbot.py": (
        "os.O_NOFOLLOW os.O_NONBLOCK",
        _REFUSED + "and os.open in os.supports_dir_fd",
    ),
    "harness_import/sources/opencode.py": (
        "os.O_NOFOLLOW os.O_NONBLOCK",
        _REFUSED + 'raise OSError("confined directory operations unavailable")',
    ),
    "harness_import/store.py": (
        "os.O_NOFOLLOW os.O_NONBLOCK",
        _REFUSED + 'raise OSError("confined agent-file reads are unavailable")',
    ),
    "heavy_lease.py": ("os.geteuid os.killpg os.sysconf", _LINUX),
    "heavy_scope.py": ("os.O_CLOEXEC*2 os.killpg os.pread*2 select.EPOLLIN signal.SIGKILL", _LINUX),
    "hub_sync/skill_storage.py": (
        "os.O_DIRECTORY os.O_NOFOLLOW*3 os.O_NONBLOCK os.fchmod",
        _REFUSED + 'raise LinkError("projection-unsupported"',
    ),
    "install_transaction.py": ("os.O_DIRECTORY*3 os.O_NOFOLLOW*4 os.getuid*2", _GENERATION),
    "library/session_watch.py": ("select.POLLIN*2 select.poll", _LINUX),
    "macos_disclaim.py": ("os.WNOHANG", _MACOS),
    "memory_guard.py": ("os.getpgrp", _CENSUS),
    "mobile/install.py": ("os.killpg signal.SIGKILL", _CENSUS),
    "network/credentials/client.py": (
        "time.clock_gettime",
        "the clock id is None on Windows, so the call is skipped",
    ),
    "network/file_release_coordinator.py": (
        "import pwd os.O_DIRECTORY*2 os.O_NOFOLLOW*4 os.O_NONBLOCK os.getuid*5",
        _REFUSED + 'raise CoordinatorRefusal("coordinator disabled or unavailable")',
    ),
    "network/linux_prepared_writer.py": ("socket.MSG_DONTWAIT*2", _LINUX),
    "network/mailqueue.py": (
        "import fcntl*2 os.fchmod",
        _REFUSED + 'raise MeshRefusal("queue_unsupported", QUEUE_UNSUPPORTED)',
    ),
    "network/mentioned_file_read.py": (
        "os.O_NOFOLLOW os.fchmod",
        _REFUSED + "store._ensure_private_directory_durable(directory.parent)",
    ),
    "network/store.py": (
        "os.O_DIRECTORY os.O_NOFOLLOW*2 os.O_NONBLOCK",
        _REFUSED + 'raise OSError("file_device_durability_unavailable")',
    ),
    "network/tool.py": (
        "os.WEXITSTATUS os.WIFEXITED os.WIFSIGNALED os.WTERMSIG",
        "reached only by the os.waitpid arm; Windows returned with the exit code",
    ),
    "operator/macos/keyagent.py": ("os.getpgid os.killpg signal.SIGKILL", _MACOS),
    "owned_process_group.py": ("os.getpgid*4 os.getpgrp*2 signal.SIGCHLD signal.SIGKILL", _CENSUS),
    "permissions_cli.py": ("signal.SIGKILL", _MACOS),
    "procname.py": ("import pwd*2 os.getuid*2", _HANDLED),
    "procstate.py": ("os.sysconf", _LINUX),
    "providers/auth_cli.py": (
        "import termios*5",
        "the Windows console path is chosen before any terminal descriptor is opened",
    ),
    "recovery_manifest.py": ("os.O_DIRECTORY os.O_NOFOLLOW*2 os.fchmod", _GENERATION),
    "secrets/broker.py": ("socket.AF_UNIX*2", _UNIX_SOCKET),
    "secrets/client.py": ("import fcntl", _UNIX_SOCKET),
    "secrets/roll.py": ("os.WNOHANG signal.SIGKILL", _UNIX_SOCKET),
    "server/peer_check.py": (
        "os.getuid*2 socket.MSG_DONTWAIT",
        "default_lookup_factory raises on Windows before a lookup exists to probe, "
        "and the peer-gone peek is only reached through an enforcing gate's transport",
    ),
    "service_handoff.py": ("socket.recv_fds socket.send_fds", _UNIX_SOCKET),
    "services.py": (
        "signal.SIGKILL",
        "found through /bin/ps, which Windows lacks, so it reports that instead",
    ),
    "session/file_provenance.py": (
        "os.pread",
        "_meta refuses first: Windows mode bits never look private",
    ),
    "session/runtime/boot_cost.py": ("import resource", _HANDLED),
    "session/runtime/host_service.py": (
        "os.O_NOFOLLOW signal.SIGHUP socket.AF_UNIX*2",
        _UNIX_SOCKET,
    ),
    "session/runtime/process.py": (
        "os.getloadavg",
        "boot_cost.sample() returned None on Windows, so this returned already",
    ),
    "session/runtime/restart_fence.py": (
        "import fcntl*2",
        "every caller in the file returns early unless os.name is posix",
    ),
    "session/runtime/session_host.py": ("socket.send_fds", _UNIX_SOCKET),
    "session/runtime/standby.py": ("socket.AF_UNIX*2 socket.recv_fds", _UNIX_SOCKET),
    "team_bridge/connector/reap.py": ("os.getuid os.major os.minor signal.SIGKILL", _CENSUS),
    "tools/builtin.py": ("os.killpg", _LINUX),
    "tools/evidence_tool.py": (
        "os.O_DIRECTORY os.O_NOFOLLOW",
        _REFUSED
        + '"this tool is not supported on this platform (it needs directory descriptors, "',
    ),
    "tools/group_reaper.py": ("import fcntl os.killpg*4 signal.SIGKILL", _CENSUS),
    "tools/scoped_bash.py": ("signal.SIGKILL", _LINUX),
    "tui/images.py": ("import fcntl import termios", _HANDLED),
    "tui/status_command.py": (
        "os.killpg signal.SIGKILL",
        "runs under /bin/sh, so the spawn fails first and nothing needs killing",
    ),
    "tunnels/install.py": ("os.getuid", _MACOS),
}


def _spelled(uses: list[scanner.Use]) -> str:
    counts = Counter(use.name for use in uses)
    return " ".join(
        name if count == 1 else f"{name}*{count}" for name, count in sorted(counts.items())
    )


@pytest.fixture(scope="module")
def surface() -> scanner.Surface:
    return scanner.windows_surface()


def test_no_new_use_of_a_name_windows_does_not_have(surface: scanner.Surface) -> None:
    found: dict[str, list[scanner.Use]] = {}
    for use in scanner.scan(surface):
        found.setdefault(use.path.removeprefix("local_operator/"), []).append(use)
    problems = []
    for path in sorted(found.keys() | BASELINE.keys()):
        allowed = BASELINE.get(path, ("", ""))[0]
        actual = _spelled(found.get(path, []))
        if actual != allowed:
            where = ", ".join(f"{use.name}:{use.line}" for use in found.get(path, []))
            problems.append(f"{path}\n    allowed: {allowed or 'nothing'}\n    found:   {where}")
    assert not problems, (
        "These names do not exist in Windows Python, and Windows can reach them. Use the "
        "cross-platform helper (atomic_files.set_descriptor_mode, wakes.lock, "
        "procstate.terminate_process_tree) or refuse with a clear message; update BASELINE "
        "only for a guard the scan cannot follow:\n" + "\n".join(problems)
    )


def test_every_refusal_a_row_relies_on_is_really_there() -> None:
    missing = {
        path: reason
        for path, (_uses, reason) in BASELINE.items()
        if reason.startswith(_REFUSED)
        and reason.removeprefix(_REFUSED) not in (scanner.PACKAGE / path).read_text("utf-8")
    }
    assert not missing


_ORIGINAL_WRITER = """
import os

def atomic_write_bytes(target, data, *, mode=None):
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        if mode is not None:
            os.fchmod(handle.fileno(), mode)
        handle.write(data)
"""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(_ORIGINAL_WRITER, ["os.fchmod"], id="the-writer-that-shipped"),
        pytest.param("import fcntl\n", ["import fcntl"], id="module-import"),
        pytest.param("from signal import SIGKILL\n", ["signal.SIGKILL"], id="from-import"),
        pytest.param("import os as _o\n_o.getuid()\n", ["os.getuid"], id="aliased-module"),
        pytest.param("from ours import os\nos.getuid()\n", ["os.getuid"], id="stand-in-module"),
        pytest.param("import os\ngetattr(os, 'getuid')()\n", ["os.getuid"], id="bare-getattr"),
        pytest.param("import os\nos.stat('x').st_blocks\n", [".st_blocks"], id="stat-field"),
        pytest.param("import socket\nsocket.AF_UNIX\n", ["socket.AF_UNIX"], id="socket"),
        pytest.param(
            "import os\ntry:\n    os.killpg(1, 9)\nexcept OSError:\n    pass\n",
            ["os.killpg"],
            id="oserror-is-not-a-guard",
        ),
        pytest.param(
            "try:\n    import fcntl\nexcept Exception:\n    pass\n",
            ["import fcntl"],
            id="swallowing-it-is-not-a-guard",
        ),
        pytest.param(
            "import os\nif os.name == 'nt':\n    os.getuid()\n", ["os.getuid"], id="wrong-branch"
        ),
        pytest.param(
            "import os\ndef _f():\n    os.getuid()\ndef g():\n    if os.name != 'nt':\n"
            "        _f()\n",
            ["os.getuid"],
            id="a-guard-in-the-caller-needs-a-row",
        ),
        # -- guards ---------------------------------------------------------------
        pytest.param("import os\nos.fsync(3)\nos.getpid()\n", [], id="names-windows-has"),
        pytest.param("import os\nif os.name != 'nt':\n    os.getuid()\n", [], id="platform-if"),
        pytest.param(
            "import os, sys\ndef f():\n    if sys.platform == 'win32':\n        return\n"
            "    os.getuid()\n",
            [],
            id="early-return",
        ),
        pytest.param(
            "import os\nx = os.getuid() if hasattr(os, 'getuid') else 0\n", [], id="hasattr"
        ),
        pytest.param("import os\nx = os.name != 'nt' and os.getuid()\n", [], id="short-circuit"),
        pytest.param(
            "try:\n    import fcntl\nexcept ImportError:\n    fcntl = None\n", [], id="import-error"
        ),
        pytest.param(
            "import os\nKILL = getattr(os, 'killpg', None)\nif KILL is not None:\n"
            "    os.killpg(1, 9)\n",
            [],
            id="optional-constant",
        ),
        pytest.param(
            "from local_operator import procstate\nimport os\ndef f():\n"
            "    if procstate.is_windows():\n        return\n    os.getuid()\n",
            [],
            id="shared-helper",
        ),
    ],
)
def test_the_scan_tells_a_guard_from_a_bare_use(
    source: str,
    expected: list[str],
    surface: scanner.Surface,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative controls: a scan that reports nothing would pass the ratchet too."""
    # A package of two files, so each case costs milliseconds and sees one helper.
    helper = ast.parse((scanner.PACKAGE / "procstate.py").read_text(encoding="utf-8"))
    kept = [
        node
        for node in helper.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "_PLATFORM"
        or isinstance(node, ast.FunctionDef)
        and node.name == "is_windows"
    ]
    assert len(kept) == 2, "procstate.is_windows moved; this copies the real one"
    text = "import sys\n" + "\n".join(map(ast.unparse, kept)) + "\n"
    (tmp_path / "procstate.py").write_text(text, encoding="utf-8")
    (tmp_path / "sample.py").write_text(source, encoding="utf-8")
    monkeypatch.setattr(scanner, "PACKAGE", tmp_path)
    assert [use.name for use in scanner.scan(surface)] == expected


def test_the_surface_follows_the_oldest_supported_python() -> None:
    """``os.fchmod`` reached Windows in 3.13; code must run on every version we admit."""
    assert scanner.windows_surface(version=(3, 12)).lacks("os", "fchmod")
    assert not scanner.windows_surface(version=(3, 13)).lacks("os", "fchmod")


@pytest.mark.skipif(sys.platform != "win32", reason="asks the real helpers on Windows")
def test_the_shared_helpers_answer_as_the_scan_assumes() -> None:
    from local_operator import procstate, reexec
    from local_operator.operator import trust
    from local_operator.secrets import peer
    from local_operator.team_bridge.connector import install

    assert {
        "is_windows()": procstate.is_windows(),
        "_is_windows()": install._is_windows(),
        "_on_windows()": trust._on_windows() and reexec._on_windows(),
        "PEER_AUTHENTICATION_SUPPORTED": peer.PEER_AUTHENTICATION_SUPPORTED,
    } == scanner.HELPERS


@pytest.mark.skipif(
    sys.platform != "win32" or sys.version_info[:2] != scanner.oldest_python(),
    reason="compares the derived names with the real modules of the oldest Windows Python",
)
def test_the_derived_surface_matches_this_windows_python(surface: scanner.Surface) -> None:
    """The stubs are somebody's transcription; the interpreter is the fact.

    Both directions matter. A name wrongly called missing is a false alarm, and a name
    wrongly called present is the bug this file exists to stop, so every stdlib attribute
    the package really spells is looked up here too.
    """
    wrong = []
    root, version = scanner.typeshed_stdlib(), scanner.oldest_python()
    known = {
        owner: [scanner._Stubs(root, name, version).names(owner) for name in ("linux", "darwin")]
        for owner in ("os", "signal", "socket", "select", "time", "stat", "errno")
    }
    for name in sorted(surface.modules):
        try:
            importlib.import_module(name)
        except (ImportError, AttributeError):  # some read the missing names on import
            continue
        wrong.append(f"import {name} works here")
    for name, missing in surface.attributes.items():
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        wrong += [f"{name}.{item} exists here" for item in sorted(missing) if hasattr(module, item)]
    owned = re.compile(r"\b(os|signal|socket|select|time|stat|errno)\.(\w+)")
    spelled: set[tuple[str, str]] = set()
    for path in scanner.PACKAGE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        imported = set(re.findall(r"^\s*import (\w+)$", text, re.MULTILINE))
        spelled |= {pair for pair in owned.findall(text) if pair[0] in imported}
    for owner, attr in sorted(spelled):
        module = importlib.import_module(owner)
        # A name neither platform has is prose or a typo, not something Windows lacks.
        if hasattr(module, attr) or surface.lacks(owner, attr):
            continue
        if any(attr in names for names in known[owner]):
            wrong.append(f"{owner}.{attr} is missing here and the scan does not know")
    assert not wrong, "\n".join(wrong)
