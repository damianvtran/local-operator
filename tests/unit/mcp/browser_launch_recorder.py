"""Record, rather than perform, every way the shared browser launcher can launch.

``open_browser_quietly`` reaches a browser by one of two arms: an in-process
``webbrowser.open`` while the terminal is ours, and a short-lived child
interpreter that runs ``webbrowser.open`` while a TUI owns the frame or a tool
passes ``force_quiet``. A test that fakes only ONE of the two can pass while the
other launches a real browser, and a test that replaces ``open_browser_quietly``
itself cannot see a refusal that lives INSIDE it (which is how a URL policy
added to the shared helper slipped past the TUI link tests, every one of which
stubbed the helper).

``record_launches`` leaves the helper real and fakes only the two operating
system side effects, so "a launch happened" has one definition for every caller
that wants to assert on it: the MCP authorization flow, the TUI link opener and
the native-plugin launcher.

Nothing here opens a browser, spawns the launcher child, binds a port, or reads
credentials.
"""

from __future__ import annotations

import asyncio
import webbrowser
from dataclasses import dataclass, field
from typing import Any

import pytest

from local_operator import logger as logger_mod
from local_operator.mcp import auth


@dataclass
class LaunchRecorder:
    """What the launcher was asked to open, split by the arm that was taken."""

    #: Whether the console reads as silenced (a TUI owns it). Mutable so one
    #: recorder can drive both arms without stacking a second set of patches.
    silenced: bool = False
    #: URLs handed to ``webbrowser.open`` in this process.
    in_process: list[str] = field(default_factory=list)
    #: URLs handed to the quiet launcher child as its final argv element.
    spawned: list[str] = field(default_factory=list)

    @property
    def launches(self) -> list[str]:
        """Every launch, whichever arm made it."""
        return [*self.in_process, *self.spawned]


class _NoOutput:
    async def read(self) -> bytes:
        return b""


class _ExitedLauncher:
    """The quiet launcher's child, already finished: exit status 0, no output."""

    returncode = 0

    def __init__(self) -> None:
        self.stdout = _NoOutput()

    async def wait(self) -> int:
        return 0


def record_launches(monkeypatch: pytest.MonkeyPatch, *, silenced: bool = False) -> LaunchRecorder:
    """Fake the launcher's two side effects and return what they were asked to do.

    The spawn fake answers ONLY the launcher's own argv (the one carrying
    ``_BROWSER_OPEN_SNIPPET``) and delegates every other subprocess to the real
    ``asyncio.create_subprocess_exec``: a booted TUI may legitimately spawn
    unrelated helpers while a test is running, and swallowing those would make
    the app misbehave for reasons that have nothing to do with the launcher.
    """
    recorder = LaunchRecorder(silenced=silenced)
    real_spawn = asyncio.create_subprocess_exec

    async def spawn(*argv: Any, **kwargs: Any) -> Any:
        if auth._BROWSER_OPEN_SNIPPET not in argv:
            return await real_spawn(*argv, **kwargs)
        recorder.spawned.append(argv[-1])
        return _ExitedLauncher()

    monkeypatch.setattr(logger_mod, "console_is_silenced", lambda: recorder.silenced)
    monkeypatch.setattr(
        webbrowser, "open", lambda url, *a, **k: recorder.in_process.append(url) or True
    )
    # The real call may plant a branded interpreter copy on disk; the fake child
    # never executes, so a label is all the launcher needs.
    monkeypatch.setattr(
        "local_operator.procname.spawn_identity", lambda label: ("synthetic", "synthetic")
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return recorder
