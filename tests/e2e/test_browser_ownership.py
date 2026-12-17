"""Real Session → authenticated HTTP → bundled extension; Chrome is disposable.

The extension CI installs the Node fixture dependencies and runs this module.
Python-only TUI jobs skip it rather than downloading any browser engine.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import subprocess
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.browser_bridge import state
from local_operator.browser_bridge.protocol import PROTO_VERSION, ErrorCode
from local_operator.harness.types import (
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.session_lease import acquire_session_lease
from local_operator.tools.builtin import execute_browser
from tests.e2e.harness import NO_NOTIFY_ENV
from tests.e2e.watchdog import bounded

EXTENSION = Path(__file__).resolve().parents[2] / "extension"

#: The version the disposable peer reports. Below the floor named by
#: `OWNERSHIP_MIN_EXTENSION_VERSION` on purpose (`0.1.9` as of review R1-1):
#: `oldExtension=true` makes every `owner_*` method throw a bare `internal`,
#: which for a PRE-OWNERSHIP build is literally true (it has no such methods),
#: so the two halves of the fixture agree about what peer it is. Kept as a
#: literal rather than imported so the fixture keeps pinning a version that is
#: genuinely below any floor the runtime may move to.
EXTENSION_VERSION = "0.1.8"


@pytest.fixture(autouse=True)
def bound_protocol_run() -> Iterator[None]:
    with bounded(60, "browser ownership protocol fixture"):
        yield


@pytest.fixture
def protocol_peer(
    headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[int, str]]:
    for key in tuple(os.environ):
        if key.startswith("CMUX_"):
            monkeypatch.delenv(key)
    node = shutil.which("node")
    if not node or not (EXTENSION / "node_modules" / "esbuild").exists():
        pytest.skip(
            "run pnpm install in extension/ for disposable protocol E2E (no browser needed)"
        )
    key = secrets.token_urlsafe(32)
    env = {**os.environ, "BROWSER_FIXTURE_KEY": key, **NO_NOTIFY_ENV}
    process = subprocess.Popen(
        [node, "tests/fixtures/ownership-server.mjs"],
        cwd=EXTENSION,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    try:
        greeting = process.stdout.readline()
        assert greeting, "disposable extension fixture failed to start"
        port = json.loads(greeting)["port"]
        state.publish(
            state.BridgeState(
                pid=process.pid,
                port=port,
                session_key=key,
                proto=PROTO_VERSION,
                extension_connected=True,
                paired=True,
                # The peer's OWN reported identity, exactly as a real `hello`
                # stamps it. Load-bearing since the version-skew change: the
                # runtime decides whether a bare `internal` from `owner_*` means
                # "this build predates ownership" (degrade and keep working) or
                # "this worker has stopped answering" (the OFF/ON remedy) from
                # these two fields, and it reads them from the DISCOVERY FILE
                # because a session-side consumer may not open a socket.
                extension_version=EXTENSION_VERSION,
                extension_proto=PROTO_VERSION,
            ),
            headless_tui_env,
        )
        yield port, key
    finally:
        process.terminate()
        process.wait(timeout=10)


def _control(peer: tuple[int, str], **changes: Any) -> dict[str, Any]:
    port, key = peer
    response = httpx.post(
        f"http://127.0.0.1:{port}/fixture",
        headers={"X-Bridge-Key": key},
        json=changes,
    )
    response.raise_for_status()
    return response.json()


async def _never_streams(_request: Any, _signal: Any = None) -> AsyncIterator[Any]:
    """Typed ``stream_fn`` for a child Session that never runs a turn here."""
    raise AssertionError("this child session must not stream")
    yield  # pragma: no cover - makes this an async generator


def _session(root: Path) -> Session:
    directory = root / "sessions" / "synthetic-browser"
    lease = acquire_session_lease(directory)

    def stream(_request: Any, _signal: Any) -> Any:
        async def events() -> Any:
            if False:
                yield None

        return events()

    session = Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=1000),
        stream_fn=stream,
        tools=[],
        transcript=Transcript(directory),
        system_blocks_provider=lambda: [],
        cwd=str(root),
    )
    session.add_dispose_hook(lease.release)
    return session


@pytest.mark.asyncio
async def test_failed_navigation_then_completion_uses_real_protocol(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _session(headless_tui_env)
    try:
        port, _key = protocol_peer
        denied = httpx.post(f"http://127.0.0.1:{port}/rpc", json={})
        assert denied.status_code == 401
        _control(protocol_peer, faults={"navigation": True})
        failed = await execute_browser(
            "synthetic-fail",
            {"action": "open", "url": "https://example.test/"},
            None,
            None,
            session._build_tool_context(),
        )
        assert failed.is_error
        assert _control(protocol_peer)["tabs"] == 0
        _control(protocol_peer, faults={"navigation": False})
        opened = await execute_browser(
            "synthetic-open",
            {"action": "open", "url": "https://example.test/"},
            None,
            None,
            session._build_tool_context(),
        )
        assert not opened.is_error, opened.text
        assert _control(protocol_peer)["tabs"] == 1
        finished = await session.finish_browser_scope(
            scope_id=session.session_id, generation=session.browser_generation, outcome="completed"
        )
        assert finished.state == "closed"
        assert _control(protocol_peer)["tabs"] == 0
        assert session._browser.resource.record["terminal"] == "completed"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_failed_close_retention_resume_and_release(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _session(headless_tui_env)
    try:
        opened = await execute_browser(
            "synthetic-open",
            {"action": "open", "url": "https://example.test/"},
            None,
            None,
            session._build_tool_context(),
        )
        assert not opened.is_error, opened.text
        _control(protocol_peer, faults={"remove": True})
        closed = await execute_browser(
            "synthetic-close",
            {"action": "close"},
            None,
            None,
            session._build_tool_context(),
        )
        assert closed.is_error and "retained" in closed.text
        assert session._browser.surface_id
        retained = await execute_browser(
            "synthetic-retain",
            {"action": "retain", "text": "pending login"},
            None,
            None,
            session._build_tool_context(),
        )
        assert not retained.is_error, retained.text
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 1
    _control(protocol_peer, faults={"remove": False}, restartWorker=True)
    resumed = _session(headless_tui_env)
    try:
        recovered = await execute_browser(
            "synthetic-recover",
            {"action": "recover"},
            None,
            None,
            resumed._build_tool_context(),
        )
        assert not recovered.is_error, recovered.text
        assert resumed._browser.surface_id
        assert _control(protocol_peer)["tabs"] == 1
        # A stale child must still publish its outcome: generation lookup is
        # pure and the finalizer returns unresolved without touching its successor.
        stale = await session.finish_browser_scope(
            scope_id=session.session_id,
            generation=session.browser_generation,
            outcome="failed",
        )
        assert stale.state == "unresolved"
        assert _control(protocol_peer)["tabs"] == 1
        assert not resumed._browser.resource.record.get("terminal")
        released = await execute_browser(
            "synthetic-release",
            {"action": "release"},
            None,
            None,
            resumed._build_tool_context(),
        )
        assert not released.is_error, released.text
        assert (
            await resumed.finish_browser_scope(
                scope_id=resumed.session_id,
                generation=resumed.browser_generation,
                outcome="completed",
            )
        ).state == "closed"
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await resumed.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
async def test_child_finalizes_before_terminal_handoff(
    protocol_peer: tuple[int, str],
    headless_tui_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    from local_operator.harness import subagent

    calls = 0
    opened = asyncio.Event()
    terminal_tab_counts: list[int] = []
    allocated_tab_counts: list[int] = []
    publish = subagent._publish_terminal_outcome

    async def observed_publish(*args: Any, **kwargs: Any) -> Any:
        terminal_tab_counts.append(_control(protocol_peer)["tabs"])
        return await publish(*args, **kwargs)

    monkeypatch.setattr(subagent, "_publish_terminal_outcome", observed_publish)

    async def stream(request: Any, signal: Any = None) -> AsyncIterator[Any]:
        nonlocal calls
        if not any("BROWSER_CHILD" in getattr(message, "text", "") for message in request.messages):
            yield StreamTextDelta(delta="Acknowledged")
            yield StreamEndEvent(stop_reason="stop")
            return
        calls += 1
        if calls == 1:
            yield StreamToolCallDelta(
                index=0,
                id="synthetic-child-open",
                name="browser",
                argument_delta=json.dumps(
                    {
                        "action": "open",
                        "url": "https://example.test/",
                        "i": "Opening isolated fixture",
                    }
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return
        allocated_tab_counts.append(_control(protocol_peer)["tabs"])
        opened.set()
        if outcome == "failed":
            raise RuntimeError("controlled child failure after browser allocation")
        if outcome == "cancelled":
            await asyncio.Event().wait()
        yield StreamTextDelta(delta="Completed child")
        yield StreamEndEvent(stop_reason="stop")

    async def approve(*_args: Any, **_kwargs: Any) -> bool:
        return True

    owner = Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=100000),
        stream_fn=stream,
        tools=[],
        transcript=Transcript(headless_tui_env / "sessions" / "synthetic-parent"),
        system_blocks_provider=lambda *_: [],
        yolo=True,
        cwd=str(headless_tui_env),
        request_approval=approve,
    )
    try:
        job_id = owner._launch_subagent("browser-child", "BROWSER_CHILD")
        if outcome == "cancelled":
            await asyncio.wait_for(opened.wait(), 20)
            assert _control(protocol_peer)["tabs"] == 1
            await owner.jobs.cancel(job_id)
        await asyncio.wait_for(owner.jobs.settled_event(job_id).wait(), 25)
        row = owner.jobs.get(job_id)
        assert row is not None and row.status == outcome
        assert calls >= 2, "child must actually execute the browser tool"
        assert allocated_tab_counts == [1]
        assert terminal_tab_counts == [0]
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await owner.dispose()


@pytest.mark.asyncio
async def test_old_extension_is_driven_in_legacy_mode(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """An extension without the ownership lifecycle is DRIVEN, not refused.

    This replaces `test_old_extension_is_actionable_before_any_allocation`,
    which asserted the opposite: an error whose text said "Update the
    extension" and no tab allocated. That WAS the defect — the live store build
    was 0.1.10 while the store refused uploads, so the instruction could not be
    acted on and the tool was simply dead. The session now degrades to the
    capability-only legacy path, allocates the tab, and records the redacted
    marker that says so.
    """
    session = _session(headless_tui_env)
    try:
        _control(protocol_peer, oldExtension=True)
        result = await execute_browser(
            "synthetic-old",
            {"action": "open", "url": "https://example.test/"},
            None,
            None,
            session._build_tool_context(),
        )
        assert not result.is_error, result.text
        assert "Update the extension" not in result.text
        assert _control(protocol_peer)["tabs"] == 1, "an older extension must still drive a tab"
        # The record's own statement of the mode, which `lop browser tabs`
        # renders as legacy mode. Named here because it is the difference a
        # support conversation turns on: "it worked" versus "ownership proven".
        assert session._browser.resource.record["ownership"] == "unavailable"
    finally:
        await session.dispose()


def _unleased_session(root: Path) -> Session:
    """A child as ``_build_child_session`` builds one: claimed, never leased.

    The distinction is the whole point of this guard. Round 2 established that
    an in-process child reuses ONE generation per session so a second live
    instance cannot fence the incumbent; the leased ``_session`` above rotates
    its generation on resume and therefore cannot observe anything that depends
    on the generation staying the same.
    """
    from local_operator.session.retention import claim_session

    directory = root / "sessions" / "synthetic-child"
    claim_session(directory)

    def stream(_request: Any, _signal: Any) -> Any:
        async def events() -> Any:
            if False:
                yield None

        return events()

    return Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=1000),
        stream_fn=stream,
        tools=[],
        transcript=Transcript(directory),
        system_blocks_provider=lambda: [],
        cwd=str(root),
    )


@pytest.mark.asyncio
async def test_resumed_unleased_child_can_open_again_across_the_bridge(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """A finalized subagent must be able to browse on a later run.

    This crosses the WIRE deliberately. The unit guard for the same invariant
    stops at ``allocate()``, which is a local sidecar write, so it could not
    observe that the extension keeps its own copy of the terminal intent and
    used to clear it only when the generation string changed — which the
    unleased path never does. Both halves of the fence have to be retired, and
    only a real ``open`` through the fixture proves it: the tab count is the
    assertion, because a refusal here still returns a well-formed error.
    """
    first = _unleased_session(headless_tui_env)
    try:
        opened = await execute_browser(
            "child-run1-open",
            {"action": "open", "url": "https://example.test/"},
            None,
            None,
            first._build_tool_context(),
        )
        assert not opened.is_error, opened.text
        assert _control(protocol_peer)["tabs"] == 1
        finished = await first.finish_browser_scope(
            scope_id=first.session_id,
            generation=first.browser_generation,
            outcome="completed",
        )
        assert finished.state == "closed"
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await first.dispose()

    # `hub op='resume'` relaunches the child over its own transcript directory.
    resumed = _unleased_session(headless_tui_env)
    try:
        assert resumed.browser_generation == first.browser_generation, "B1 reuses the generation"
        reopened = await execute_browser(
            "child-run2-open",
            {"action": "open", "url": "https://example.test/"},
            None,
            None,
            resumed._build_tool_context(),
        )
        assert not reopened.is_error, reopened.text
        # Run 2 allocated a REAL tab; the round-2 head reported 0 here.
        assert _control(protocol_peer)["tabs"] == 1
    finally:
        await resumed.dispose()


@pytest.mark.asyncio
async def test_serialized_extension_refusals_reach_python_recovery(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """Real TS producer -> fixture JSON HTTP -> BridgeClient -> recover mapping.

    A producer exception is not serialization proof. This existing protocol
    peer uses in-memory Chrome, not a native/installed-extension acceptance rig.
    """
    from local_operator.browser_bridge.backend import BridgeClient, BridgeError
    from local_operator.browser_bridge.protocol import ErrorCode
    from local_operator.browser_bridge.resources import (
        BrowserOwnershipError,
        BrowserResource,
    )

    resource = BrowserResource(headless_tui_env / "sessions" / "wire-sid", "wire-sid")
    resource.initialize()
    client = BridgeClient(headless_tui_env)
    owner = resource.params()
    opened = await client.call("open", {**owner, "url": "https://example.test/"})
    assert opened["tab"].startswith("bridge:")
    for changed, marker, copy in (
        ({"requester": "session:attacker", "resumed_scope": True}, "foreign", "different owner"),
        (
            {
                "owner_generation": "unknown-g",
                "previous_generation": "",
                "previous_generations": [],
                "resumed_scope": True,
            },
            "stale",
            "generation is stale",
        ),
    ):
        with pytest.raises(BridgeError) as wire:
            await client.call("owner_recover", {**owner, **changed})
        assert wire.value.code is ErrorCode.OWNER_REFUSED
        assert wire.value.data["refusal"] == marker

        class RefusalTransport:
            async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
                return await client.call(method, {**params, **changed})

        # Only transport selection is replaced; recovery gets an actual decoded
        # HTTP envelope from the TS producer, never a synthesized BridgeError.
        original_client = resource.client
        resource.client = lambda: RefusalTransport()  # type: ignore[method-assign]
        try:
            with pytest.raises(BrowserOwnershipError, match=copy):
                await resource.recover()
        finally:
            resource.client = original_client  # type: ignore[method-assign]
    with pytest.raises(BridgeError) as wrong_tab:
        await client.call(
            "open", {**owner, "tab": "bridge:999:foreign", "url": "https://example.test/"}
        )
    assert wrong_tab.value.data["refusal"] == "foreign"
    assert _control(protocol_peer)["tabs"] == 1
    await client.call("owner_finish", {**owner, "outcome": "completed"})
    assert _control(protocol_peer)["tabs"] == 0


# --- Child → parent browser handoff (2026-11-11, session 363d303f3e48) -------
#
# A subagent opened a tab for the operator to sign in, said "the tab is open",
# and its teardown closed it — twice. These run a REAL child through
# `_launch_subagent` against the real extension ownership code, so the handoff
# is proven over the same owner_* wire the hosts enforce, not a stub of it.


def _child_browser_stream(
    peer: tuple[int, str], *, retain: str, final: str
) -> tuple[Any, list[int]]:
    """A child that opens one tab, optionally retains it, then finishes."""
    calls = 0
    tab_counts: list[int] = []

    async def stream(request: Any, signal: Any = None) -> AsyncIterator[Any]:
        nonlocal calls
        if not any("BROWSER_CHILD" in getattr(message, "text", "") for message in request.messages):
            yield StreamTextDelta(delta="Acknowledged")
            yield StreamEndEvent(stop_reason="stop")
            return
        calls += 1
        steps: list[dict[str, Any]] = [
            {"action": "open", "url": "https://example.test/", "i": "Opening sign-in page"}
        ]
        if retain:
            steps.append({"action": "retain", "text": retain, "i": "Holding tab for human"})
        if calls <= len(steps):
            yield StreamToolCallDelta(
                index=0,
                id=f"synthetic-child-{calls}",
                name="browser",
                argument_delta=json.dumps(steps[calls - 1]),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return
        tab_counts.append(_control(peer)["tabs"])
        yield StreamTextDelta(delta=final)
        yield StreamEndEvent(stop_reason="stop")

    return stream, tab_counts


def _parent(root: Path, stream: Any) -> Session:
    async def approve(*_args: Any, **_kwargs: Any) -> bool:
        return True

    return Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=100000),
        stream_fn=stream,
        tools=[],
        transcript=Transcript(root / "sessions" / "synthetic-parent"),
        system_blocks_provider=lambda *_: [],
        yolo=True,
        cwd=str(root),
        request_approval=approve,
    )


async def _run_child(owner: Session) -> Any:
    job_id = owner._launch_subagent("browser-child", "BROWSER_CHILD")
    await asyncio.wait_for(owner.jobs.settled_event(job_id).wait(), 25)
    row = owner.jobs.get(job_id)
    assert row is not None and row.status == "completed", row
    return row


@pytest.mark.asyncio
async def test_retained_child_tab_is_handed_to_parent_which_closes_it(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    stream, during = _child_browser_stream(
        protocol_peer, retain="pending human sign-in", final="The tab is open for you."
    )
    owner = _parent(headless_tui_env, stream)
    try:
        row = await _run_child(owner)
        assert during == [1]
        # The child ended; the tab did NOT (the reported bug closed it here).
        assert _control(protocol_peer)["tabs"] == 1
        handed = owner._browser.handed
        assert len(handed) == 1
        label = ":".join(handed[0].surface_id.split(":")[:2])
        # Authoritative fate line, appended by the runner after the settle.
        assert f"Browser: handed {label} to parent {owner.session_id}" in row.result_text
        assert handed[0].surface_id not in row.result_text, "capability must not leak"
        # The parent's listing marks it as its own, with where it came from.
        listing = await execute_browser(
            "parent-tabs", {"action": "tabs"}, None, None, owner._build_tool_context()
        )
        assert not listing.is_error, listing.text
        assert "(yours — handed from child" in listing.text
        assert "pending human sign-in" in listing.text
        # And the parent can close it.
        closed = await execute_browser(
            "parent-close",
            {"action": "close", "tab": label},
            None,
            None,
            owner._build_tool_context(),
        )
        assert not closed.is_error, closed.text
        assert f"Browser: closed {label}" in closed.text
        assert _control(protocol_peer)["tabs"] == 0
        assert owner._browser.handed == []
    finally:
        await owner.dispose()


@pytest.mark.asyncio
async def test_handed_child_tab_is_closed_by_parent_dispose(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    stream, _during = _child_browser_stream(
        protocol_peer, retain="pending human sign-in", final="Handed."
    )
    owner = _parent(headless_tui_env, stream)
    try:
        await _run_child(owner)
        assert _control(protocol_peer)["tabs"] == 1
    finally:
        await owner.dispose()
    # The parent was the last owner: its teardown closes what it was handed.
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_unretained_child_tab_is_closed_and_fate_says_so(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    stream, during = _child_browser_stream(
        protocol_peer, retain="", final="The tab is open for the human to sign in."
    )
    owner = _parent(headless_tui_env, stream)
    try:
        row = await _run_child(owner)
        assert during == [1]
        assert _control(protocol_peer)["tabs"] == 0
        assert owner._browser.handed == []
        # The child's prose claims "open"; the harness line contradicts it.
        assert "\n\nBrowser: closed bridge:" in row.result_text
        assert "handed" not in row.result_text
    finally:
        await owner.dispose()


@pytest.mark.asyncio
async def test_pending_approval_child_tab_is_handed(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """A pending `request_access` writes retention "pending site approval".

    The fixture peer serves no approval flow, so the retention the tool writes
    on a `pending` access state is set directly on a real child's record after
    a real open; everything after that is the production settle.
    """
    from local_operator.harness import subagent

    parent = _parent(headless_tui_env, _child_browser_stream(protocol_peer, retain="", final="")[0])
    child = Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(headless_tui_env / "sessions" / "synthetic-child"),
        system_blocks_provider=lambda *_: [],
        cwd=str(headless_tui_env),
        parent_session=parent,
        parent_session_id=parent.session_id,
    )
    try:
        opened = await execute_browser(
            "child-open",
            {"action": "open", "url": "https://example.test/"},
            None,
            None,
            child._build_tool_context(),
        )
        assert not opened.is_error, opened.text
        # The subagent is told its tab's fate at the moment it opens one.
        assert f"retain' it, which hands it to your parent session {parent.session_id}" in (
            opened.text
        )
        child._browser.resource.record["retention"] = "pending site approval"
        fates = await subagent._finish_child_browser(
            child, None, "job", "completed", parent_session=parent
        )
        assert len(fates) == 1 and fates[0].startswith("Browser: handed bridge:")
        assert parent._browser.handed[0].reason == "pending site approval"
        await child.dispose()
        assert _control(protocol_peer)["tabs"] == 1, "child dispose must not close a handed tab"
    finally:
        await parent.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_retain_in_child_names_parent_handoff(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    parent = _parent(headless_tui_env, _child_browser_stream(protocol_peer, retain="", final="")[0])
    child = Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(headless_tui_env / "sessions" / "synthetic-child"),
        system_blocks_provider=lambda *_: [],
        cwd=str(headless_tui_env),
        parent_session=parent,
        parent_session_id=parent.session_id,
    )
    try:
        for args in (
            {"action": "open", "url": "https://example.test/"},
            {"action": "retain", "text": "pending login"},
        ):
            result = await execute_browser("c", args, None, None, child._build_tool_context())
            assert not result.is_error, result.text
        assert f"HANDED to your parent session {parent.session_id}" in result.text
        assert "never as 'left open'" in result.text
    finally:
        await child.dispose()
        await parent.dispose()


# --- Remediation round 1 (PR #3821): running children at teardown, nested
# chains, failed/cancelled paths, and the handed-close handle rules. ---------
#
# One scripted model for every session in a test, keyed by the SCRIPT_<name>
# marker in the session's prompt, so a parent, child and grandchild can each
# run their own steps over the real subagent runner. A ``"block"`` step parks
# the session mid-task (until it is cancelled) and sets ``blocked[name]``;
# ``("await", name)`` waits for another session to reach its block; a
# ``("wait_for_job",)`` step waits on the job id the previous ``task`` returned;
# ``"raise"`` fails the child's stream.


def _scripted_stream(scripts: dict[str, list[Any]], final: dict[str, str]) -> tuple[Any, Any]:
    import re

    steps_taken: dict[str, int] = {}
    blocked = {name: asyncio.Event() for name in scripts}

    def _marker(request: Any) -> str:
        for message in request.messages:
            text = getattr(message, "text", "") or ""
            for name in scripts:
                if f"SCRIPT_{name}" in text and f"SCRIPT_{name}_" not in text:
                    return name
        return ""

    def _last_job_id(request: Any) -> str:
        for message in reversed(request.messages):
            found = re.search(r"\b([0-9a-f]{12})\b", str(getattr(message, "content", "")))
            if found:
                return found.group(1)
        return ""

    async def stream(request: Any, signal: Any = None) -> AsyncIterator[Any]:
        name = _marker(request)
        if not name:
            yield StreamTextDelta(delta="Acknowledged")
            yield StreamEndEvent(stop_reason="stop")
            return
        index = steps_taken.get(name, 0)
        steps_taken[name] = index + 1
        steps = scripts[name]
        step = steps[index] if index < len(steps) else None
        while isinstance(step, tuple) and step[0] == "await":
            await asyncio.wait_for(blocked[step[1]].wait(), 20)
            index += 1
            steps_taken[name] = index + 1
            step = steps[index] if index < len(steps) else None
        if step == "block":
            blocked[name].set()
            await asyncio.Event().wait()
        if step == "raise":
            raise RuntimeError(f"synthetic failure in {name}")
        if isinstance(step, tuple) and step[0] == "wait_for_job":
            step = {"job_id": _last_job_id(request), "wait_ms": 20000}
            tool = "wait"
        elif isinstance(step, dict) and "prompt" in step:
            tool = "task"
        else:
            tool = "browser"
        if isinstance(step, dict):
            yield StreamToolCallDelta(
                index=0, id=f"synthetic-{name}-{index}", name=tool, argument_delta=json.dumps(step)
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return
        yield StreamTextDelta(delta=final.get(name, f"{name} done."))
        yield StreamEndEvent(stop_reason="stop")

    return stream, blocked


_OPEN = {"action": "open", "url": "https://example.test/", "i": "Opening sign-in page"}
#: For a direct ``execute_browser`` call: ``i`` is stripped by the agent loop,
#: never by the executor, whose params forbid extras.
_OPEN_ARGS = {"action": "open", "url": "https://example.test/"}


def _retain(reason: str) -> dict[str, Any]:
    return {"action": "retain", "text": reason, "i": "Holding tab for human"}


async def _settle(owner: Session, job_id: str) -> Any:
    await asyncio.wait_for(owner.jobs.settled_event(job_id).wait(), 25)
    return owner.jobs.get(job_id)


@pytest.mark.asyncio
async def test_running_child_tab_is_closed_when_parent_disposes(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """R1: dispose cancels a still-running child AFTER the first handed pass.

    The cancelled child hands its retained tab to the parent on its way out;
    before the fix nothing read the parent's ``handed`` list again, so the tab
    stayed open, owned by nobody `lop browser cleanup` would settle.
    """
    stream, blocked = _scripted_stream(
        {"C": [_OPEN, _retain("pending human sign-in"), "block"]}, {}
    )
    owner = _parent(headless_tui_env, stream)
    try:
        owner._launch_subagent("browser-child", "SCRIPT_C")
        await asyncio.wait_for(blocked["C"].wait(), 20)
        assert _control(protocol_peer)["tabs"] == 1
    finally:
        await owner.dispose()
    assert _control(protocol_peer)["tabs"] == 0, "running child's handed tab stranded"
    assert owner._browser.handed == []


@pytest.mark.asyncio
async def test_grandchild_running_when_child_finishes_climbs_to_parent(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """R1 nested: the mid child's dispose cancels the leaf, which hands up late.

    The late arrival must climb to the parent (still alive, so it owns the
    tab), not be closed by the mid child or stranded in its list.
    """
    stream, _blocked = _scripted_stream(
        {
            "MID": [{"label": "leaf", "prompt": "SCRIPT_LEAF"}, ("await", "LEAF")],
            "LEAF": [_OPEN, _retain("leaf sign-in"), "block"],
        },
        {"MID": "Mid finished while its leaf waits."},
    )
    owner = _parent(headless_tui_env, stream)
    try:
        job_id = owner._launch_subagent("mid", "SCRIPT_MID")
        row = await _settle(owner, job_id)
        assert row is not None and row.status == "completed", row
        handed = owner._browser.handed
        assert [item.reason for item in handed] == ["leaf sign-in"], handed
        assert handed[0].from_session != row.id
        assert _control(protocol_peer)["tabs"] == 1, "the human's tab must survive"
    finally:
        await owner.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_finished_grandchild_tab_chains_up_with_fate_lines(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """R2: grandchild → child → parent, each hop reporting a fate line."""
    stream, _blocked = _scripted_stream(
        {
            "MID": [{"label": "leaf", "prompt": "SCRIPT_LEAF"}, ("wait_for_job",)],
            "LEAF": [_OPEN, _retain("leaf sign-in")],
        },
        {"MID": "Mid done.", "LEAF": "Leaf: tab is open."},
    )
    owner = _parent(headless_tui_env, stream)
    try:
        job_id = owner._launch_subagent("mid", "SCRIPT_MID")
        row = await _settle(owner, job_id)
        assert row is not None and row.status == "completed", row
        assert f"to parent {owner.session_id}" in row.result_text
        assert row.result_text.count("Browser: handed bridge:") == 1
        assert [item.reason for item in owner._browser.handed] == ["leaf sign-in"]
        assert _control(protocol_peer)["tabs"] == 1
        label = ":".join(owner._browser.handed[0].surface_id.split(":")[:2])
        closed = await execute_browser(
            "c", {"action": "close", "tab": label}, None, None, owner._build_tool_context()
        )
        assert not closed.is_error and closed.text.startswith(f"Browser: closed {label}")
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await owner.dispose()


@pytest.mark.asyncio
async def test_parent_with_own_and_handed_tab_lists_and_matches_handles(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """R2 listing + R3 handle shape + Q3 no-match message."""
    stream, _blocked = _scripted_stream({"C": [_OPEN, _retain("child sign-in")]}, {})
    owner = _parent(headless_tui_env, stream)
    try:
        own = await execute_browser(
            "p-open", dict(_OPEN_ARGS), None, None, owner._build_tool_context()
        )
        assert not own.is_error, own.text
        job_id = owner._launch_subagent("browser-child", "SCRIPT_C")
        assert (await _settle(owner, job_id)).status == "completed"
        assert _control(protocol_peer)["tabs"] == 2
        listing = await execute_browser(
            "p-tabs", {"action": "tabs"}, None, None, owner._build_tool_context()
        )
        lines = [
            line
            for line in listing.text.splitlines()
            if line.startswith("bridge:") and "(yours" in line
        ]
        assert len(lines) == 2, listing.text
        assert sum("(yours)" in line for line in lines) == 1
        assert sum("handed from child" in line and "child sign-in" in line for line in lines) == 1
        # R3: a bare or one-char ellipsis is not a redacted listing token.
        for bogus in ("…", "b…", "bridge:…", "bridge:999"):
            missed = await execute_browser(
                "p-close",
                {"action": "close", "tab": bogus},
                None,
                None,
                owner._build_tool_context(),
            )
            assert missed.is_error
            # Q3: names the mismatch and the handles that do exist.
            assert f"No handed tab matches {bogus!r}" in missed.text, missed.text
        assert _control(protocol_peer)["tabs"] == 2, "a non-matching handle closed a tab"
        # The listing's own redacted token does match.
        handed_line = next(line for line in lines if "handed from child" in line)
        token = handed_line.split(" ", 1)[0]
        assert token.endswith("…")
        closed = await execute_browser(
            "p-close", {"action": "close", "tab": token}, None, None, owner._build_tool_context()
        )
        assert not closed.is_error, closed.text
        assert _control(protocol_peer)["tabs"] == 1
        assert owner._browser.surface_id, "the parent's own tab is untouched"
    finally:
        await owner.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "fate"),
    [
        ([_OPEN, _retain("pending human sign-in"), "raise"], "Browser: handed bridge:"),
        ([_OPEN, "raise"], "Browser: closed bridge:"),
    ],
    ids=["retained", "unretained"],
)
async def test_failed_child_fate_line_reaches_parent_wait(
    protocol_peer: tuple[int, str], headless_tui_env: Path, steps: list[Any], fate: str
) -> None:
    """Q1: the job ROW (what `wait`/`jobs` read) carries the fate line."""
    from local_operator.tools.builtin import execute_wait

    stream, _blocked = _scripted_stream({"C": steps}, {})
    owner = _parent(headless_tui_env, stream)
    try:
        job_id = owner._launch_subagent("browser-child", "SCRIPT_C")
        row = await _settle(owner, job_id)
        assert row is not None and row.status == "failed", row
        assert "synthetic failure in C" in row.error_text
        assert fate in row.error_text, row.error_text
        waited = await execute_wait(
            "w", {"job_id": job_id, "wait_ms": 1000}, None, None, owner._build_tool_context()
        )
        assert fate in waited.text, waited.text
    finally:
        await owner.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_cancelled_child_retained_tab_is_handed_then_closed(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """R2 cancelled: an explicit cancel still hands the human's tab up."""
    stream, blocked = _scripted_stream(
        {"C": [_OPEN, _retain("pending human sign-in"), "block"]}, {}
    )
    owner = _parent(headless_tui_env, stream)
    try:
        job_id = owner._launch_subagent("browser-child", "SCRIPT_C")
        await asyncio.wait_for(blocked["C"].wait(), 20)
        assert await owner.jobs.cancel(job_id)
        row = await _settle(owner, job_id)
        assert row is not None and row.status == "cancelled", row
        assert [item.reason for item in owner._browser.handed] == ["pending human sign-in"]
        assert _control(protocol_peer)["tabs"] == 1
    finally:
        await owner.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_child_open_result_drops_top_level_left_open_reminder(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """Q2: one result must not say both 'leave it open' and 'never left open'."""
    from local_operator.tools import builtin

    parent = _parent(headless_tui_env, _child_browser_stream(protocol_peer, retain="", final="")[0])
    child = Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(headless_tui_env / "sessions" / "synthetic-child"),
        system_blocks_provider=lambda *_: [],
        cwd=str(headless_tui_env),
        parent_session=parent,
        parent_session_id=parent.session_id,
    )
    try:
        opened = await execute_browser(
            "c", dict(_OPEN_ARGS), None, None, child._build_tool_context()
        )
        assert not opened.is_error, opened.text
        assert "never as 'left open'" in opened.text
        assert builtin._BROWSER_OPEN_CLEANUP_REMINDER not in opened.text
        top = await execute_browser("p", dict(_OPEN_ARGS), None, None, parent._build_tool_context())
        assert builtin._BROWSER_OPEN_CLEANUP_REMINDER in top.text, "top-level text unchanged"
    finally:
        await child.dispose()
        await parent.dispose()


# -- pending-ask handoff across a runtime retirement (session a64fec9430f3) --
#
# The incident's own shape through the real stack: Session -> the real `ask`
# and `browser` tools -> authenticated HTTP -> the bundled extension's
# ownership code. The agent opens a tab, asks the user to act in it
# (`browser_handoff=true`) and ends its turn WITHOUT closing; the runtime is
# then retired (an update, an idle exit), which runs the ordinary
# `Session.dispose`. Before the hold that disposal closed the tab.


async def _no_blocking_ask(_questions: Any) -> Any:
    raise AssertionError("the queued ask path must not block")


def _asking_session(root: Path) -> Session:
    session = _session(root)
    session.set_ask_handler(_no_blocking_ask)
    return session


async def _tool(session: Session, call_id: str, name: str, args: dict[str, Any]) -> Any:
    from local_operator.tools.builtin import execute_ask

    run = execute_ask if name == "ask" else execute_browser
    return await run(call_id, args, None, None, session._build_tool_context())


async def _open(session: Session, url: str = "https://example.test/") -> Any:
    opened = await _tool(session, "synthetic-open", "browser", {"action": "open", "url": url})
    assert not opened.is_error, opened.text
    return opened


async def _ask(
    session: Session, *, handoff: bool, qid: str = "signin", legacy: bool = False
) -> str:
    asked = await _tool(
        session,
        f"synthetic-ask-{qid}",
        "ask",
        {
            "questions": [
                {
                    "id": qid,
                    "question": f"Sign in to the page I opened? ({qid})",
                    "options": [{"label": "Signed in"}, {"label": "Skip"}],
                }
            ],
            "browser_handoff": handoff,
        },
    )
    assert not asked.is_error, asked.text
    assert bool((asked.details or {}).get("browser_handoff")) is (handoff and not legacy)
    if legacy:
        assert "NOT held" in asked.text and "cannot enforce retention" in asked.text
    elif handoff:
        assert "intent recorded locally for the paired extension" in asked.text
        assert "did not verify a live tab" in asked.text
    return str(asked.details["ask_id"])


def _settle_ask(directory: Path, ask_id: str, kind: str = "answered") -> None:
    from local_operator.asks import store

    event: dict[str, Any] = {
        "v": 1,
        "kind": kind,
        "ask_id": ask_id,
        "at": store.now_ms(),
        "tool_call_id": "call_synthetic",
    }
    if kind == "answered":
        event["answers"] = {"signin": ["Signed in"]}
        event["by"] = {"surface": "unverified"}
    store.append_event(directory, event)


@pytest.mark.asyncio
async def test_handoff_tab_survives_retirement_and_releases_after_answer_on_successor(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    directory = session._browser.resource.directory
    try:
        await _open(session)
        held_surface = session._browser.surface_id
        ask_id = await _ask(session, handoff=True)
    finally:
        await session.dispose()  # the retirement: no close, no retain
    assert _control(protocol_peer)["tabs"] == 1, "disposal closed the tab the ask points at"
    _control(protocol_peer, restartWorker=True)

    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        assert not snap.is_error, snap.text
        assert successor._browser.surface_id == held_surface
        assert successor._browser.resource.record["retention"] == f"pending ask {ask_id}"
        # The answer lands AFTER the new runtime took over, mid-run.
        _settle_ask(directory, ask_id)
    finally:
        await successor.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_handoff_answered_while_no_runtime_runs_rebinds_the_same_tab(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """Session a64fec9430f3, 2026-11-26: the answer arrived while NO runtime ran.

    The successor's first action must continue in the tab the human used
    (same handle, no reopen), and its ordinary disposal still closes it.
    """
    session = _asking_session(headless_tui_env)
    directory = session._browser.resource.directory
    try:
        await _open(session, SIGNIN_URL)
        held_surface = session._browser.surface_id
        ask_id = await _ask(session, handoff=True)
    finally:
        await session.dispose()  # idle exit: no close, no retain
    assert _control(protocol_peer)["tabs"] == 1
    _settle_ask(directory, ask_id)  # answered before any runtime is back

    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        assert not snap.is_error, snap.text
        assert "reopened_handoff" not in (snap.details or {}), snap.text
        assert successor._browser.surface_id == held_surface
        assert _control(protocol_peer)["tabs"] == 1, "a second tab was opened"
        # The hold is spent with its ask; the tab is an ordinary owned tab now.
        assert not successor._browser.resource.record.get("retention")
    finally:
        await successor.dispose()
    assert _control(protocol_peer)["tabs"] == 0, "ordinary cleanup must still close it"


@pytest.mark.asyncio
async def test_handoff_still_open_keeps_holding_across_a_second_retirement(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    try:
        await _open(session)
        await _ask(session, handoff=True)
    finally:
        await session.dispose()
    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        assert not snap.is_error, snap.text
    finally:
        await successor.dispose()
    assert _control(protocol_peer)["tabs"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("ask", ["none", "unrelated"])
async def test_disposal_without_a_handoff_still_closes_the_tab(
    protocol_peer: tuple[int, str], headless_tui_env: Path, ask: str
) -> None:
    """Over-retention control: an active tab plus an unrelated (unbound)
    open ask closes exactly as before."""
    session = _asking_session(headless_tui_env)
    try:
        await _open(session)
        if ask == "unrelated":
            await _ask(session, handoff=False, qid="preference")
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_unrelated_asks_settlement_does_not_release_the_handoff(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    directory = session._browser.resource.directory
    try:
        await _open(session)
        other = await _ask(session, handoff=False, qid="preference")
        await _ask(session, handoff=True)
        _settle_ask(directory, other)
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 1


@pytest.mark.asyncio
async def test_handoff_for_origin_a_does_not_hold_the_tab_on_origin_b(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    try:
        await _open(session, "https://signin.example.test/login")
        await _ask(session, handoff=True)
        moved = await _tool(
            session, "synthetic-goto", "browser", {"action": "goto", "url": "https://other.test/"}
        )
        assert not moved.is_error, moved.text
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
async def test_routine_close_refuses_pending_handoff_and_same_tab_survives_retirement(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    directory = session._browser.resource.directory
    try:
        await _open(session)
        held = session._browser.surface_id
        ask_id = await _ask(session, handoff=True)
        refused = await _tool(session, "synthetic-close", "browser", {"action": "close"})
        assert refused.is_error and "pending browser handoff" in refused.text, refused.text
        assert "release" in refused.text
        assert session._browser.surface_id == held
        assert _control(protocol_peer)["tabs"] == 1

        from local_operator.tools.eval import execute_eval

        async def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
            assert name == "browser"
            receipt = await _tool(session, "batched-close", name, args)
            return receipt.model_dump(mode="json")

        # Exercise the actual eval worker's tool.steps path and its stop rule.
        # A second step must not navigate the held tab after close is refused.
        context = session._build_tool_context().model_copy(update={"dispatch_tool": dispatch})
        _control(protocol_peer, captureCalls=True)
        batched = await execute_eval(
            "synthetic-steps",
            {
                "code": (
                    "r = tool.steps('browser', [{'action': 'close'}, "
                    "{'action': 'goto', 'url': 'https://elsewhere.test/'}])\n"
                    "print(r.ok, len(r))"
                )
            },
            None,
            None,
            context,
        )
        assert not batched.is_error and "False 1" in batched.text, batched.text
        assert _control(protocol_peer)["calls"] == [], "no tool should reach the host"
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 1
    _control(protocol_peer, restartWorker=True)

    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        assert not snap.is_error, snap.text
        assert successor._browser.surface_id == held
        _settle_ask(directory, ask_id)
        closed = await _tool(successor, "synthetic-close-settled", "browser", {"action": "close"})
        assert not closed.is_error, closed.text
        assert not successor._browser.surface_id
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await successor.dispose()


@pytest.mark.asyncio
async def test_retain_requires_a_tab_and_explicit_review_survives_retirement(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    retain = {"action": "retain", "text": "review the draft"}
    try:
        empty = await _tool(session, "synthetic-empty-retain", "browser", retain)
        assert empty.is_error and "open" in empty.text, empty.text
        await _open(session)
        held = session._browser.surface_id
        retained = await _tool(session, "synthetic-review-retain", "browser", retain)
        assert not retained.is_error and "retained" in retained.text, retained.text
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 1

    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "review-snapshot", "browser", {"action": "snapshot"})
        assert not snap.is_error and successor._browser.surface_id == held, snap.text
        # An explicit review retain (without a handoff ask) still permits the
        # owner to close directly, as it did before the ask admission gate.
        closed = await _tool(successor, "synthetic-review-close", "browser", {"action": "close"})
        assert not closed.is_error and _control(protocol_peer)["tabs"] == 0, closed.text
    finally:
        await successor.dispose()


@pytest.mark.asyncio
async def test_another_session_cannot_reach_a_tab_held_for_a_handoff(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    try:
        await _open(session)
        held = session._browser.surface_id
        await _ask(session, handoff=True)
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 1

    other_dir = headless_tui_env / "sessions" / "synthetic-other"
    lease = acquire_session_lease(other_dir)
    other = Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=1000),
        stream_fn=lambda _r, _s: _never_streams(_r, _s),
        tools=[],
        transcript=Transcript(other_dir),
        system_blocks_provider=lambda: [],
        cwd=str(headless_tui_env),
    )
    other.add_dispose_hook(lease.release)
    try:
        # Adoption and a handed-tab close are the two verbs that take a handle;
        # neither may reach a tab this session never owned.
        adopted = await _tool(
            other, "synthetic-foreign-adopt", "browser", {"action": "open", "tab": held}
        )
        assert adopted.is_error and "owner_refused" in adopted.text, adopted.text
        closed = await _tool(
            other, "synthetic-foreign-close", "browser", {"action": "close", "tab": held}
        )
        assert closed.is_error
        assert _control(protocol_peer)["tabs"] == 1
        await _tool(other, "synthetic-foreign-recover", "browser", {"action": "recover"})
        assert other._browser.surface_id == ""
    finally:
        await other.dispose()
    assert _control(protocol_peer)["tabs"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("close_after_release", [False, True])
async def test_explicit_release_stays_released_through_disposal(
    protocol_peer: tuple[int, str], headless_tui_env: Path, close_after_release: bool
) -> None:
    """QA Q2: after the owner's `release`, disposal must not re-add the hold."""
    session = _asking_session(headless_tui_env)
    try:
        await _open(session)
        await _ask(session, handoff=True)
        released = await _tool(session, "synthetic-release", "browser", {"action": "release"})
        assert not released.is_error, released.text
        if close_after_release:
            closed = await _tool(session, "synthetic-close", "browser", {"action": "close"})
            assert not closed.is_error and _control(protocol_peer)["tabs"] == 0, closed.text
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["none", "ordinary", "other-origin", "legacy"])
async def test_close_without_an_applicable_handoff_sends_only_close(
    protocol_peer: tuple[int, str], headless_tui_env: Path, binding: str
) -> None:
    session = _asking_session(headless_tui_env)
    try:
        if binding == "legacy":
            _control(protocol_peer, oldExtension=True)
        await _open(session)
        if binding != "none":
            await _ask(session, handoff=binding != "ordinary", legacy=binding == "legacy")
        if binding == "other-origin":
            moved = await _tool(
                session, "goto-other", "browser", {"action": "goto", "url": "https://other.test/"}
            )
            assert not moved.is_error, moved.text
        _control(protocol_peer, captureCalls=True)
        closed = await _tool(session, "synthetic-close", "browser", {"action": "close"})
        assert not closed.is_error, closed.text
        host = _control(protocol_peer)
        assert host["tabs"] == 0
        assert host["calls"] == [{"method": "close", "has_tab": True}]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_unreadable_ask_journal_only_holds_until_the_bound_deadline(
    protocol_peer: tuple[int, str], headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.asks import store
    from local_operator.browser_bridge import resources

    session = _asking_session(headless_tui_env)
    try:
        await _open(session)
        await _ask(session, handoff=True)
        resource = session._browser.resource
        deadline = resource.record[resources.ASK_HANDOFFS_FIELD][0]["expires_at"]
        log = store.asks_log_path(resource.directory)
        saved = log.with_suffix(".saved")
        log.rename(saved)
        log.mkdir()  # strict read fails with IsADirectoryError, not an empty journal
        try:
            refused = await _tool(session, "synthetic-early-close", "browser", {"action": "close"})
            assert refused.is_error and "pending browser handoff" in refused.text, refused.text
            assert _control(protocol_peer)["tabs"] == 1
            monkeypatch.setattr(resources, "_now_ms", lambda: deadline)
            closed = await _tool(session, "synthetic-expired-close", "browser", {"action": "close"})
            assert not closed.is_error and _control(protocol_peer)["tabs"] == 0, closed.text
        finally:
            log.rmdir()
            saved.rename(log)
    finally:
        await session.dispose()


# -- the reopen floor: no flag, the tab closes, the next run reopens it -------
#
# The incident's agent had `retain` and did not use it; a flag the model must
# remember cannot be the only thing standing between a user and a lost
# sign-in. These run WITHOUT `browser_handoff`.

SIGNIN_URL = "https://signin.example.test/login?next=%2Fapps"


@pytest.mark.asyncio
@pytest.mark.parametrize("ask_state", ["open", "answered"])
async def test_no_flag_tab_closes_then_next_run_reopens_the_same_url(
    protocol_peer: tuple[int, str], headless_tui_env: Path, ask_state: str
) -> None:
    session = _asking_session(headless_tui_env)
    try:
        await _open(session, SIGNIN_URL)
        first_surface = session._browser.surface_id
        ask_id = await _ask(session, handoff=False)
    finally:
        await session.dispose()
    # Ordinary cleanup, exactly as before: no flag, no hold, the tab is closed.
    assert _control(protocol_peer)["tabs"] == 0
    from local_operator.asks import store

    queued = [
        e
        for e in store.read_events(session._browser.resource.directory)
        if e.get("kind") == "queued" and e.get("ask_id") == ask_id
    ]
    # The ask's own row carries the origin and public tab label only: no path,
    # query or fragment (review R2-1); the full URL stays device-local.
    assert set(queued[0]["browser_ref"]) == {"origin", "surface"}
    assert queued[0]["browser_ref"]["origin"] == "https://signin.example.test"
    # The public tab label (`host:tab`), never the capability handle's nonce.
    assert first_surface not in json.dumps(queued[0]["browser_ref"])
    assert first_surface.startswith(queued[0]["browser_ref"]["surface"])

    if ask_state == "answered":
        # The answer arriving is the other trigger: the agent continues there.
        _settle_ask(session._browser.resource.directory, ask_id)
    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        assert not snap.is_error, snap.text
        assert snap.details["reopened_handoff"] == ask_id
        assert "Reopened handoff" in snap.text and "check what the page shows" in snap.text
        assert "earlier runtime" not in snap.text and "Continue there" not in snap.text
        assert snap.details.get("reopened_origin") == "https://signin.example.test"
        # The exact recorded URL is what was reopened (private record only).
        assert successor._browser.resource.record["surface_url"] == SIGNIN_URL
        assert successor._browser.surface_id and successor._browser.surface_id != first_surface
        assert _control(protocol_peer)["tabs"] == 1
        # Spent: a second action does not reopen again.
        again = await _tool(successor, "synthetic-snapshot-2", "browser", {"action": "snapshot"})
        assert "reopened_handoff" not in (again.details or {})
    finally:
        await successor.dispose()
    assert _control(protocol_peer)["tabs"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["read", "click"])
async def test_retired_pin_does_not_reopen_pending_handoff(
    protocol_peer: tuple[int, str], headless_tui_env: Path, action: str
) -> None:
    from local_operator.asks import store
    from local_operator.browser_bridge.resources import (
        HANDOFF_REFS_FIELD,
        BrowserResource,
    )

    session = _asking_session(headless_tui_env)
    try:
        await _open(session, "https://example.test/recorded")
        resource = session._browser.resource
        ask_id = await _ask(session, handoff=False)
        assert resource.record[HANDOFF_REFS_FIELD][-1]["ask_id"] == ask_id
        _control(protocol_peer, refuseAttach=True, captureCalls=True)
        args = {"action": action, **({"selector": "a"} if action == "click" else {})}

        refused = await _tool(session, "synthetic-refusal", "browser", args)
        trace = _control(protocol_peer)
        # Check the actual wire first: even a read-only replay is unrequested.
        assert trace["calls"] == [{"method": action, "has_tab": True}]
        assert trace["tabs"] == 1 and trace["removed"] == 0  # no physical closure
        assert refused.is_error, refused.text
        assert refused.details["error_code"] == "internal"
        assert refused.details["surface_retired"] is True
        assert "Chrome may still have the tab open" in refused.text
        assert not session._browser.surface_id

        reloaded = BrowserResource(resource.directory, resource.session_id)
        reloaded.record = reloaded._load()
        assert reloaded.record["surface_id"] == ""
        assert HANDOFF_REFS_FIELD not in reloaded.record
        assert reloaded.reopenable_handoff() is None
        assert ask_id in {
            row["ask_id"] for row in store.outstanding_asks(session.ask_queue().records())
        }

        followup = await _tool(session, "synthetic-followup", "browser", args)
        assert followup.is_error and "no browser surface open" in followup.text.lower()
        assert _control(protocol_peer)["calls"] == trace["calls"]

        opened = await _open(session, "https://example.test/explicit")
        assert opened.details["url"] == "https://example.test/explicit"
        assert _control(protocol_peer)["calls"] == [
            *trace["calls"],
            {"method": "open", "has_tab": False},
        ]
        assert ask_id in {
            row["ask_id"] for row in store.outstanding_asks(session.ask_queue().records())
        }
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("settle", ["withdrawn", "agent_moved_on"])
async def test_no_reopen_for_a_withdrawn_ask_or_after_the_agent_chose_a_page(
    protocol_peer: tuple[int, str], headless_tui_env: Path, settle: str
) -> None:
    session = _asking_session(headless_tui_env)
    directory = session._browser.resource.directory
    try:
        await _open(session, SIGNIN_URL)
        ask_id = await _ask(session, handoff=False)
        if settle == "withdrawn":
            _settle_ask(directory, ask_id, "withdrawn")
        else:
            await _tool(session, "synthetic-close", "browser", {"action": "close"})
    finally:
        await session.dispose()
    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        assert snap.is_error and "reopened_handoff" not in (snap.details or {})
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await successor.dispose()


@pytest.mark.asyncio
async def test_another_session_never_reopens_this_sessions_handoff(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    try:
        await _open(session, SIGNIN_URL)
        await _ask(session, handoff=False)
    finally:
        await session.dispose()
    other_dir = headless_tui_env / "sessions" / "synthetic-other"
    lease = acquire_session_lease(other_dir)
    other = Session(
        model=ModelSpec(provider="test", model_id="synthetic", context_window=1000),
        stream_fn=lambda _r, _s: _never_streams(_r, _s),
        tools=[],
        transcript=Transcript(other_dir),
        system_blocks_provider=lambda: [],
        cwd=str(headless_tui_env),
    )
    other.add_dispose_hook(lease.release)
    try:
        snap = await _tool(other, "synthetic-foreign-snapshot", "browser", {"action": "snapshot"})
        assert snap.is_error and "reopened_handoff" not in (snap.details or {})
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await other.dispose()


class _RpcSpy:
    """Records every bridge RPC method the session sends (no behaviour change)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from local_operator.browser_bridge import backend

        self.methods: list[str] = []
        original = backend.HostClient.call

        async def call(client: Any, method: str, params: dict[str, Any]) -> dict[str, Any]:
            self.methods.append(method)
            return await original(client, method, params)

        monkeypatch.setattr(backend.HostClient, "call", call)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first",
    [
        {"action": "click", "selector": "button[type=submit]"},
        {"action": "type", "selector": "input", "text": "x"},
        {"action": "press", "key": "Enter"},
    ],
)
async def test_a_mutating_first_action_is_not_replayed_on_a_reopened_page(
    protocol_peer: tuple[int, str],
    headless_tui_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, Any],
) -> None:
    """Review R2-2: on a consent prompt a replayed click would grant it."""
    session = _asking_session(headless_tui_env)
    try:
        await _open(session, SIGNIN_URL)
        ask_id = await _ask(session, handoff=False)
    finally:
        await session.dispose()
    spy = _RpcSpy(monkeypatch)
    successor = _asking_session(headless_tui_env)
    try:
        acted = await _tool(successor, "synthetic-act", "browser", first)
        assert not acted.is_error, acted.text
        assert acted.details["reopened_handoff"] == ask_id
        assert acted.details["not_run"] == first["action"]
        assert f"Your '{first['action']}' was NOT run" in acted.text
        assert "snapshot the page first" in acted.text
        assert "open" in spy.methods and first["action"] not in spy.methods, spy.methods
        assert _control(protocol_peer)["tabs"] == 1
    finally:
        await successor.dispose()


@pytest.mark.asyncio
async def test_userinfo_never_reaches_the_ask_row_or_the_note(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """Review R2-1: `user:password@` survived into the origin."""
    secret_url = (
        "https://alice:hunter2pw@signin.example.test:8443"
        "/magic/tok_ONE123;jsessionid=JS9?code=774411#access_token=frag99"
    )
    session = _asking_session(headless_tui_env)
    directory = session._browser.resource.directory
    try:
        await _open(session, secret_url)
        await _ask(session, handoff=False)
    finally:
        await session.dispose()
    row = (directory / "asks.jsonl").read_text()
    for token in ("alice", "hunter" "2pw", "tok_ONE123", "JS9", "774411", "frag99"):
        assert token not in row, token
    assert '"origin":"https://signin.example.test:8443"' in row
    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        for token in ("alice", "hunter" "2pw", "tok_ONE123", "JS9", "774411", "frag99"):
            assert token not in snap.text, token
    finally:
        await successor.dispose()


@pytest.mark.asyncio
async def test_release_spends_the_reopen_reference(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    session = _asking_session(headless_tui_env)
    try:
        await _open(session, SIGNIN_URL)
        await _ask(session, handoff=False)
        await _tool(session, "synthetic-release", "browser", {"action": "release"})
    finally:
        await session.dispose()
    successor = _asking_session(headless_tui_env)
    try:
        snap = await _tool(successor, "synthetic-snapshot", "browser", {"action": "snapshot"})
        assert snap.is_error and "reopened_handoff" not in (snap.details or {})
        assert _control(protocol_peer)["tabs"] == 0
    finally:
        await successor.dispose()


@pytest.mark.asyncio
async def test_blocked_action_after_reopen_carries_no_credential_bytes(
    protocol_peer: tuple[int, str], headless_tui_env: Path
) -> None:
    """QA Q7 / review M3-1: the blocked-action reply used to begin with the
    ordinary open message, which printed the full recorded URL."""
    tokens = ("alice", "hunter" "2pw", "tok_ONE123", "JS9", "774411", "frag99")
    secret_url = (
        "https://alice:" + tokens[1] + "@signin.example.test:8443"
        "/magic/tok_ONE123;jsessionid=JS9?code=774411#access_token=frag99"
    )
    session = _asking_session(headless_tui_env)
    try:
        await _open(session, secret_url)
        ask_id = await _ask(session, handoff=False)
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 0
    successor = _asking_session(headless_tui_env)
    try:
        acted = await _tool(
            successor,
            "synthetic-click",
            "browser",
            {"action": "click", "selector": "button[type=submit]"},
        )
        print("Q7-TEXT:", acted.text)
        print("Q7-DETAILS:", json.dumps(acted.details, sort_keys=True))
        blob = acted.text + json.dumps(acted.details)
        for token in tokens:
            assert token not in blob, token
        assert acted.details["not_run"] == "click"
        assert acted.details["reopened_handoff"] == ask_id
        assert "https://signin.example.test:8443" in acted.text
        assert _control(protocol_peer)["tabs"] == 1
    finally:
        await successor.dispose()


@pytest.mark.asyncio
async def test_release_clears_references_on_disk_even_when_the_rpc_fails(
    protocol_peer: tuple[int, str], headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review M3-2: the cleared references were only in memory until a later save."""
    from local_operator.browser_bridge import backend
    from local_operator.browser_bridge.resources import (
        HANDOFF_REFS_FIELD,
        RESOURCE_NAME,
    )

    session = _asking_session(headless_tui_env)
    directory = session._browser.resource.directory
    try:
        await _open(session, SIGNIN_URL)
        await _ask(session, handoff=False)
        assert HANDOFF_REFS_FIELD in json.loads((directory / RESOURCE_NAME).read_text())
        original = backend.HostClient.call

        async def failing(client: Any, method: str, params: dict[str, Any]) -> dict[str, Any]:
            if method == "owner_release":
                raise backend.BridgeError(
                    ErrorCode.EXTENSION_DISCONNECTED, "synthetic release failure"
                )
            return await original(client, method, params)

        monkeypatch.setattr(backend.HostClient, "call", failing)
        released = await _tool(session, "synthetic-release", "browser", {"action": "release"})
        assert released.is_error, released.text
        assert HANDOFF_REFS_FIELD not in json.loads((directory / RESOURCE_NAME).read_text())
        monkeypatch.setattr(backend.HostClient, "call", original)
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["snapshot", "read"])
async def test_replayed_read_after_reopen_carries_no_credential_bytes(
    protocol_peer: tuple[int, str],
    headless_tui_env: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Review M4-1: a REPLAYED read reported the page's live URL the ordinary
    way, and right after a reopen that is the recorded, token-bearing URL."""
    from local_operator.browser_bridge import backend

    tokens = ("alice", "hunter" "2pw", "tok_ONE123", "JS9", "774411", "frag99")
    secret_url = (
        "https://alice:" + tokens[1] + "@signin.example.test:8443"
        "/magic/tok_ONE123;jsessionid=JS9?code=774411#access_token=frag99"
    )
    session = _asking_session(headless_tui_env)
    try:
        await _open(session, secret_url)
        ask_id = await _ask(session, handoff=False)
    finally:
        await session.dispose()
    assert _control(protocol_peer)["tabs"] == 0
    # The in-memory fixture reports no page URL; a real browser reports the
    # live one, which right after the reopen IS the recorded secret URL. Add
    # exactly that to the replayed action's real wire reply.
    original = backend.HostClient.call

    async def live_url(client: Any, method: str, params: dict[str, Any]) -> dict[str, Any]:
        result = await original(client, method, params)
        if method == action and isinstance(result, dict):
            result = {**result, "url": secret_url, "title": "Sign in"}
        return result

    monkeypatch.setattr(backend.HostClient, "call", live_url)
    caplog.clear()
    caplog.set_level("DEBUG")
    successor = _asking_session(headless_tui_env)
    try:
        replayed = await _tool(successor, f"synthetic-{action}", "browser", {"action": action})
        print(f"M4-{action}-TEXT:", replayed.text.replace("\n", " | "))
        print(f"M4-{action}-DETAILS:", json.dumps(replayed.details, sort_keys=True))
        assert not replayed.is_error, replayed.text
        assert replayed.details["reopened_handoff"] == ask_id
        assert "not_run" not in replayed.details  # it WAS replayed
        assert replayed.details["reopened_origin"] == "https://signin.example.test:8443"
        blob = replayed.text + json.dumps(replayed.details) + caplog.text
        leaked = [token for token in tokens if token in blob]
        print(f"M4-{action}-LEAKED:", leaked)
        assert leaked == []
        assert _control(protocol_peer)["tabs"] == 1
    finally:
        await successor.dispose()
