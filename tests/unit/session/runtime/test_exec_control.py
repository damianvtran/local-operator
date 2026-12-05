"""The opt-in control surface for headless ``exec`` runs.

Covers the composition root (``exec_control``), the ``cancel`` op's two modes
on the real socket, and the lifecycle ordering ``run_print_mode`` now owns —
close-and-announce BEFORE dispose, so a short run that ends inside the first
heartbeat still leaves no record behind.

The socket tests run against a REAL RuntimeServer for the same reason
``test_server.py`` does: the failure modes here (a record that outlives the
run, a cancel routed to the wrong rung) only exist on a live connection.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.config import ConfigManager
from local_operator.session.approval_policy import write_override
from local_operator.session.protocol import RuntimeLocality
from local_operator.session.runtime import registry
from local_operator.session.runtime.exec_control import (
    EXEC_RECORD_KIND,
    maybe_start_exec_control,
    start_exec_control,
)
from local_operator.session.runtime.server import RuntimeServer


class FakeSession:
    """The slice of Session the owned handle and the runtime touch here."""

    # Runtime role (SessionProtocol). This fake stands in for an OWNER:
    # it carries no attached runtime, which is what the absent legacy
    # `is_remote` meant.
    owns_runtime = True
    outcome_is_synchronous = True
    runtime_locality: RuntimeLocality = "this-process"

    #: Some cases attach a transcript directory so the handle's sidecar read has
    #: a real path; declared so the facade tests can set it without pyright's
    #: attr-defined error (as ``test_serving.FakeSession`` does).
    transcript: Any

    def __init__(self, *, graceful: bool = True) -> None:
        self.session_id = "exec-sess"
        self.model_label = "test/model"
        self.effective_model_label = "test/model"
        self.model = None
        self.conversation_name = ""
        self.is_streaming = False
        self.disposed = False
        self.aborts: list[str] = []
        self.graceful_cancels: list[str] = []
        self._handlers: list[Any] = []
        # A session predating the boundary-cancel seam has no callable there.
        # Shadowing the class method with None on the instance is exactly what
        # the handle's ``callable(getattr(...))`` probe tests for, and unlike
        # ``del`` it works against a method defined on the class.
        if not graceful:
            self.request_graceful_cancel = None  # type: ignore[assignment]

        from local_operator.harness.jobs import AsyncJobManager

        self.jobs = AsyncJobManager()

    # -- the seams the handle reads at construction ---------------------------
    def set_approval_handler(self, handler) -> None:  # noqa: ANN001
        self._approval_handler = handler

    def set_ask_handler(self, handler) -> None:  # noqa: ANN001
        self._ask_handler = handler

    def subscribe(self, handler):  # noqa: ANN001, ANN201
        self._handlers.append(handler)
        return lambda: self._handlers.remove(handler)

    def history(self) -> list[Any]:
        return []

    # -- what the control ops drive -------------------------------------------
    def abort(self, reason: str = "") -> None:
        self.aborts.append(reason)

    def request_graceful_cancel(self, reason: str = "cancelled") -> None:
        self.graceful_cancels.append(reason)

    async def dispose(self) -> None:
        self.disposed = True

    @property
    def variables(self) -> Any:
        """Memory-only store for ``/credential``, created on first use. The
        handle's own ``credential_op`` probes this attribute BY NAME on the
        session it wraps, so the double carries the real store the probe
        expects instead of answering ``None`` (the table's refusal)."""
        store = getattr(self, "_variables", None)
        if store is None:
            from local_operator.variables import VariableStore

            store = self._variables = VariableStore(cwd="/tmp", env={})
        return store

    # -- operator -> subagent composer family (docs/SUBAGENT_COMPOSER.md §3) --
    # ``SessionProtocol`` declares these five on BOTH session kinds, so a double
    # without them no longer types as a session at all: every boot against it
    # becomes a pyright error, which is the drift the declaration exists to
    # catch. Mirror the owner (``Session._child_comms``) rather than invent an
    # ack: delegate to ``_subagent_comms`` when a test installed one, otherwise
    # refuse with ``unknown_job`` exactly as a session that never delegated does.

    def _child_comms(self) -> Any:
        from local_operator.session.errors import ChildInputRefused

        comms = getattr(self, "_subagent_comms", None)
        if comms is None or not callable(getattr(comms, "operator_input", None)):
            raise ChildInputRefused("unknown_job", job_id="")
        return comms

    async def child_input(
        self,
        job_id: str,
        message: Any,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_input(
            job_id, message, delivery=delivery, resume=resume, model=model
        )

    async def child_set_model(
        self,
        job_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        return bool(self._child_comms().recall_steer(job_id, command_id))

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return await self._child_comms().operator_pause(job_id, reason=reason)

    async def child_status(self, job_id: str) -> dict[str, Any]:
        return self._child_comms().child_status(job_id)

    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """The REAL verb table against this fake's (empty) kernel registry.

        ``SessionProtocol`` declares code memory for every session shape and the
        desktop route reaches it BY NAME through the bridge's facade, so a double
        without it does not type as a session at all — the drift the declaration
        exists to catch rather than a test-only nuisance.

        The fake owns no interpreter, so the table answers exactly what a real
        session whose runtime has never run a cell answers: observed/absent for a
        read, ``no_kernel`` for a write. Delegating rather than hand-writing that
        envelope keeps ONE copy of the frozen shape in the tree, so the double
        cannot certify a branch the real session does not have.
        """
        from local_operator.session.variable_ops import run_variable_verb

        return await run_variable_verb(
            f"fake-{id(self):x}",
            action,
            key,
            value,
            value_type,
            redact=getattr(getattr(self, "variables", None), "redact", None),
        )

    async def credential_op(self, action: str, key: str = "", value: str = "") -> dict[str, Any]:
        """The REAL verb table against this fake's store, not a stub of it.

        ``SessionProtocol`` declares this verb for every session shape, and
        the TUI's submit seam probes it BY NAME — a double lacking it
        silently degrades every credential gesture driven through it to
        "this session cannot hold credentials", and a fake that swallows the
        verb is how #891 passed four review streams on an unreachable path.
        The canonical delegation rationale lives on
        ``test_app_pilot.FakeSession.credential_op``.
        """
        from local_operator.session.credential_ops import run_credential_verb

        return await run_credential_verb(
            self.variables, getattr(self, "journal_credential_change", None), action, key, value
        )


@pytest.fixture()
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the record directory at a tmp dir.

    Never the operator's real config dir: these tests publish live records, and
    one escaping into ``~/.local-operator/run/mobile`` would show up in the
    developer's own ``lop sessions`` as a session that does not exist. The env
    var is enough because ``paths.config_dir`` re-reads it on every call.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    return tmp_path


async def _dial(record) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:  # noqa: ANN001
    reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
    writer.write(json.dumps({"key": record.control_key}).encode() + b"\n")
    await writer.drain()
    return reader, writer


async def _request(reader, writer, frame: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN001
    frame = {"req": "t1", **frame}
    writer.write(json.dumps(frame).encode() + b"\n")
    await writer.drain()
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=5.0)
        assert line, "socket closed before a reply"
        got = json.loads(line)
        if got.get("op") in ("ack", "error") and got.get("req") == "t1":
            return got


async def _refused(record, frame: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN001
    """Dial, send one op, and return the reply frame.

    One helper rather than four inline dials. Every op here is now a
    CROSS-THREAD call (the exec runtime serves from its own thread since
    ``RuntimeServer.start()``), so what each of these tests pins is both the
    op's effect and the fact that the handle's ``@_on_session_loop`` seam is
    what carried it to the session's loop instead of running it here.
    """
    reader, writer = await _dial(record)
    try:
        return await _request(reader, writer, frame)
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_start_publishes_an_exec_record(isolated_config: Path) -> None:
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp")
    try:
        # The record's kind is the whole point: `lop sessions` and the daemon
        # can now tell a supervised one-shot from a terminal a human owns.
        records = registry.scan(isolated_config)
        assert [(r.kind, r.session_id) for r, _ in records] == [(EXEC_RECORD_KIND, "exec-sess")]
        assert control.port > 0
        # The endpoint line names the record rather than carrying the key: the
        # 0600 file IS the authorization model, so the credential must not be
        # copied into a supervisor's log.
        assert control.session_id in control.endpoint_line
        assert str(control.port) in control.endpoint_line
        assert control.record_path in control.endpoint_line
        assert control.runtime.record.control_key not in control.endpoint_line
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_an_exec_run_follows_a_display_write_from_another_process(
    isolated_config: Path,
) -> None:
    """Every run publishes a record, so every run's fold follows display.*.

    Discovery is no longer a supervised-only surface (``ExecControl``), so an
    UNSUPERVISED run can be dialled by a phone too — and its fold must not
    keep flags frozen at this process's boot (design review round 1 on #1746,
    D1). Driven through ``start_exec_control`` itself so the wiring under test
    is the production one.
    """
    from local_operator import settings_io
    from local_operator.config_watch import process_watcher
    from local_operator.cross_session import cross_session_hidden
    from local_operator.tui.settings import settings_reload

    settings_reload()
    control = await start_exec_control(FakeSession(), cwd="/tmp", supervised=False)
    try:
        assert cross_session_hidden() is False

        setting = settings_io.resolve_key("display.hide_cross_session")
        assert setting is not None
        settings_io._store(ConfigManager(isolated_config), setting.path, True)
        change = process_watcher(isolated_config).poll_now()
        assert change is not None and "display.hide_cross_session" in change.changed_keys

        assert cross_session_hidden() is True
    finally:
        await control.aclose()
        settings_reload()


@pytest.mark.asyncio
async def test_the_gate_is_seeded_from_the_saved_mode(isolated_config: Path) -> None:
    """A saved ``tool_approval_mode: auto`` is in force at t0 — the seed case.

    ``lop exec --control --background`` under a config set to auto parked its
    first bash call anyway, because the handle was built with
    ``auto_approve=yolo`` and the config watcher only delivers changes that
    happen LATER (``ConfigWatcher._prime`` does not notify subscribers), so
    the park expired into a denial and the transcript read "User denied
    approval for 'bash'." for a call nobody had seen. On the unfixed tree
    this test fails at the first assertion; the gate call below fails too,
    because without the seed it parks instead of answering inline.
    """
    ConfigManager(isolated_config).set_config_value("tool_approval_mode", "auto")
    control = await start_exec_control(FakeSession(), cwd="/tmp")
    try:
        assert control.handle._auto_approve is True, "the boot value ignored the saved mode"
        gate = control.handle._approval_gate
        assert await gate("bash", "echo probe-ok") is True
        # No card was ever queued — the answer came inline, before any park.
        assert control.handle._fold.projection.pending is None
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_a_resumed_conversations_choice_seeds_the_gate(
    isolated_config: Path, tmp_path: Path
) -> None:
    """The CONVERSATION outranks the config at the exec seed (2026-10-23).

    ``start_exec_control`` builds the handle with the mode it read at t0, so a
    resumed conversation that recorded ``auto`` must be seeded from that record
    — not from ``config.yml``, which says ``ask`` here. Seeding from the file
    would park the run's first card on a session whose human had already chosen
    ``auto``, and the handle's own record read would then disagree with the
    value it was constructed from (the posture hazard the module docstring
    names).
    """
    ConfigManager(isolated_config).set_config_value("tool_approval_mode", "ask")
    session_dir = tmp_path / "session"
    write_override(session_dir, "auto")
    session = FakeSession()
    session.transcript = SimpleNamespace(directory=session_dir)

    control = await start_exec_control(session, cwd="/tmp")
    try:
        assert control.handle._auto_approve is True, "the seed ignored the conversation's record"
        assert control.handle._explicit_approvals_mode == "auto"
        assert await control.handle._approval_gate("bash", "echo probe-ok") is True
        assert control.handle._fold.projection.pending is None
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_yolo_outranks_a_resumed_conversations_recorded_ask(
    isolated_config: Path, tmp_path: Path
) -> None:
    """``--yolo`` is a flag on THIS run, so it outranks a stored conversation
    choice in both of its properties: it approves inline AND it pins."""
    ConfigManager(isolated_config).set_config_value("tool_approval_mode", "ask")
    session_dir = tmp_path / "session"
    write_override(session_dir, "ask")
    session = FakeSession()
    session.transcript = SimpleNamespace(directory=session_dir)

    control = await start_exec_control(session, cwd="/tmp", yolo=True)
    try:
        assert control.handle._auto_approve is True
        assert control.handle._approval_pinned is True
        assert control.handle._explicit_approvals_mode is None
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_ask_mode_still_parks_a_card(isolated_config: Path) -> None:
    """Default (ask): the seed changes the BOOT VALUE, not the asking.

    With no saved mode the gate must keep parking for a supervisor and settle
    on their answer — the behaviour ``--control`` exists for.
    """
    control = await start_exec_control(FakeSession(), cwd="/tmp")
    try:
        assert control.handle._auto_approve is False
        gate = control.handle._approval_gate
        parked = asyncio.ensure_future(gate("write", "touch /tmp/x"))
        await asyncio.sleep(0)
        front = control.handle._fold.projection.pending
        assert front is not None and front.title == "write"
        await control.handle.approval_answer(front.request_id, False, False)
        assert await parked is False
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_yolo_pins_the_gate_against_the_key(isolated_config: Path) -> None:
    """``--yolo`` keeps both of its properties: approve inline AND pin.

    The pin is what stops a later ``tool_approval_mode`` edit from re-arming
    the gate this run disabled. The follow/tighten semantics themselves are
    pinned at the handle level in ``test_serving_approvals_live``; this pins
    that ``start_exec_control`` still wires the flag into them — the value is
    passed as a PIN only for ``--yolo``, while a config-seeded value must
    keep following the file.
    """
    ConfigManager(isolated_config).set_config_value("tool_approval_mode", "ask")
    control = await start_exec_control(FakeSession(), cwd="/tmp", yolo=True)
    try:
        assert control.handle._auto_approve is True
        assert control.handle._approval_pinned is True
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_an_unsupervised_run_reports_the_gate_its_decisions_use(
    isolated_config: Path,
) -> None:
    """The original gate reads the saved mode now, so the report names it.

    Superseded premise (review round 1, M1 — kept in the record): the
    session's ORIGINAL headless gate was built from ``--yolo`` alone, so a
    config-``auto`` run with no ``--yolo`` had to report "non-TTY requests
    deny" — and did, while the deciding gate denied with it. The gate now
    honours the file (``session_factory._approval_mode_is_auto``; the
    2026-09-28 incident's addendum), so the report and the decisions agree on
    ONE value: the saved ``auto``. Reporting "--yolo is active" here would be
    the M1 false posture in a new costume — pinned by the negative assertion.
    """
    ConfigManager(isolated_config).set_config_value("tool_approval_mode", "auto")
    from local_operator.session.frontend_state import SlashResult

    control = await start_exec_control(FakeSession(), cwd="/tmp", supervised=False)
    try:
        assert control.handle._auto_approve is True
        notice = control.handle._approvals_slash(FakeSession(), "", SlashResult)
        assert "tool_approval_mode: auto is in effect" in notice.text
        assert "--yolo is active" not in notice.text
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_an_unsupervised_run_without_the_key_still_denies(isolated_config: Path) -> None:
    """The default — no saved mode — keeps the flag-only posture exactly.

    The positive control for the cell above: nothing seeds an unsupervised
    handle from an ABSENT key, and the report still says what the gate does.
    """
    from local_operator.session.frontend_state import SlashResult

    control = await start_exec_control(FakeSession(), cwd="/tmp", supervised=False)
    try:
        assert control.handle._auto_approve is False
        notice = control.handle._approvals_slash(FakeSession(), "", SlashResult)
        assert "non-TTY requests deny" in notice.text
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_a_resumed_unsupervised_run_installs_the_ask_surface(
    isolated_config: Path,
) -> None:
    """#2803: a resume worker owns its conversation's ask queue, and nothing else.

    ``sessions resume`` / ``exec --background --resume`` opens an EXISTING
    conversation. Its open asks, deadline wakes and owed response rows are that
    conversation's work, and without the ask hook ``Session.ask_queue`` answers
    ``None`` — so no queue is built, ``ask``/``ask_withdraw`` never reach the
    model, and an overdue deadline is delivered to whichever turn happens to
    come next (SA-D2).

    The approval half stays absent on purpose: a parked approval card has no
    one to answer it in a resume worker, which is why ``sessions`` withholds
    ``--control`` from one.
    """
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp", supervised=False, resumed=True)
    try:
        assert session._ask_handler is not None
        assert getattr(session, "_approval_handler", None) is None
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_a_fresh_unsupervised_run_installs_no_ask_surface(
    isolated_config: Path,
) -> None:
    """The control for the cell above: no ``--resume``, no ask surface (SA-D2).

    Narrowed, not flipped: this stays true for plain ``lop exec`` and ephemeral
    spawns (no ``--workstream``), whose queue nobody owns. A ``sessions spawn``
    WORKSTREAM is the exception pinned in the next cell — it is listed,
    operator-visible work whose questions must reach the inbox without waiting
    for a resume.
    """
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp", supervised=False)
    try:
        assert getattr(session, "_ask_handler", None) is None
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_a_fresh_unsupervised_workstream_installs_the_ask_surface(
    isolated_config: Path,
) -> None:
    """A fresh ``sessions spawn`` workstream owns a queued ask from turn one.

    Before this, ``sessions spawn`` (``lop exec --workstream``, no ``--resume``)
    had no ``ask`` until somebody resumed it, so a spawned review/QA workstream
    that needed the operator could only guess or stop. The approval half stays
    absent exactly as for a resume worker: nobody is there to answer a card.
    """
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp", supervised=False, workstream=True)
    try:
        assert session._ask_handler is not None
        assert getattr(session, "_approval_handler", None) is None
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_the_kill_switch_leaves_a_fresh_workstream_with_no_ask_surface(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``LOP_ASK_NONBLOCKING=0`` wins over ``workstream`` as it does over ``resumed``."""
    from local_operator.asks import policy

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp", supervised=False, workstream=True)
    try:
        assert getattr(session, "_ask_handler", None) is None
    finally:
        await control.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("workstream", [True, False])
async def test_run_session_hands_the_workstream_flag_to_exec_control(
    monkeypatch: pytest.MonkeyPatch, workstream: bool
) -> None:
    """``--workstream`` on the exec args reaches ``start_exec_control``.

    The flag is what ``sessions spawn`` sets and what the detached worker
    re-parses, so the runner is the one seam both paths share. Captured by
    stopping the run at the control start: the kwargs are the whole contract.
    """
    from local_operator import exec_session
    from local_operator.session.runtime import exec_control

    seen: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    async def _capture(_session: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Stop

    async def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(exec_control, "start_exec_control", _capture)
    monkeypatch.setattr(exec_session, "apply_startup", lambda *_a, **_k: None)
    monkeypatch.setattr(exec_session, "apply_saver_startup", _noop)
    session = FakeSession()
    args = SimpleNamespace(yolo=False, control=False, resume=None, workstream=workstream)
    with pytest.raises(_Stop):
        await exec_session.run_session(session, "hi", args, None)
    assert seen["workstream"] is workstream
    assert seen["resumed"] is False
    assert seen["supervised"] is False


@pytest.mark.asyncio
async def test_the_kill_switch_leaves_a_resumed_run_with_no_ask_surface(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-1 / QA Q1: with the queued engine off, match ``main`` — no ``ask``.

    ``LOP_ASK_NONBLOCKING=0`` means there is no queue, so a hook installed here
    could only advertise a tool whose single outcome is the refusal, beside a
    prompt describing the BLOCKING call. The predicate therefore requires
    ``asks.policy.enabled()``; this cell pins that it is consulted rather than
    assumed.
    """
    from local_operator.asks import policy

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp", supervised=False, resumed=True)
    try:
        assert getattr(session, "_ask_handler", None) is None
        # The consequence that matters is upstream of this handle: no hook makes
        # `Session.ask_queue()` answer None, which is what keeps `ask` and
        # `ask_withdraw` out of the inventory.
        assert policy.enabled() is False
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_a_resumed_supervised_run_keeps_the_real_ask_gate(
    isolated_config: Path,
) -> None:
    """``--control`` still owns the presentation half: the gate, not the stub.

    A supervised run has a supervisor able to answer, so the resumed flag must
    not take the queued-only arm from it.
    """
    from local_operator.session.runtime.serving import _unanswerable_ask

    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp", supervised=True, resumed=True)
    try:
        assert session._ask_handler is control.handle._ask_gate
        assert session._ask_handler is not _unanswerable_ask
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_an_unsupervised_yolo_run_reports_yolo(isolated_config: Path) -> None:
    """The positive control for the cell above: the flag still shows."""
    from local_operator.session.frontend_state import SlashResult

    control = await start_exec_control(FakeSession(), cwd="/tmp", supervised=False, yolo=True)
    try:
        assert control.handle._auto_approve is True
        notice = control.handle._approvals_slash(FakeSession(), "", SlashResult)
        assert "--yolo is active" in notice.text
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_a_seeded_auto_still_follows_a_later_tightening(isolated_config: Path) -> None:
    """Review round 1, N1: the docstring's "keeps following the file" claim.

    The seed adopts the file at t0; a later disk tightening (auto -> ask) must
    still move the gate — pinned stays exclusive to ``--yolo``. Driven through
    ``start_exec_control`` rather than a directly-built handle, so the PR's own
    promise is the thing under test.
    """
    ConfigManager(isolated_config).set_config_value("tool_approval_mode", "auto")
    control = await start_exec_control(FakeSession(), cwd="/tmp")
    try:
        assert control.handle._auto_approve is True
        from local_operator import settings_io
        from local_operator.config_watch import process_watcher

        watcher = process_watcher(isolated_config)
        setting = settings_io.resolve_key("tool_approval_mode")
        assert setting is not None
        # A write shaped like another process's, below the notify hook — a
        # tightening is honoured wherever it came from (issue #1282 covers the
        # loosening direction only).
        settings_io._store(ConfigManager(isolated_config), setting.path, "ask")
        watcher.poll_now()
        assert control.handle._auto_approve is False
        # The gate really moved, not just the flag: the next decision parks.
        parked = asyncio.ensure_future(control.handle._approval_gate("bash", "echo hi"))
        await asyncio.sleep(0)
        front = control.handle._fold.projection.pending
        assert front is not None
        await control.handle.approval_answer(front.request_id, False, False)
        assert await parked is False
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_the_printed_record_path_is_the_file_this_run_published(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """QA round 2, Q2: the correlation handle names a file that EXISTS.

    `start_exec_control` resolves the run's root once, but the file is written
    later — and the environment can move in either of two windows between the
    two:

    * the pin is taken inside `start`, so a move BEFORE it lands the record in a
      different directory than the one this function resolved; and
    * `_serve` reaches its first yield (`await asyncio.start_server`) BEFORE it
      builds the publisher, so a move during that await is resolved by the
      publisher itself.

    Both are forced here, so the printed path must be the file the publisher
    holds rather than anything recomputed from the environment. It fails under
    both earlier spellings — `registry.record_path(record.pid, config_dir())`
    (a second read) and the run's own pre-resolved `config_directory` — which
    is the point: only asking the runtime cannot disagree with it.

    ``start`` (sync since the serving plane moved to its own thread) is the
    window-1 patch, and it is a BETTER forcing point than the in-process call
    it replaces: the pin is taken on the caller's thread inside ``start`` while
    ``_serve`` — window 2 — now runs on the runtime's, so the two windows are
    on different threads as well as different moments.
    """
    moved_to = tmp_path / "moved-to"
    third = tmp_path / "third"
    original_start = RuntimeServer.start
    original_serve = RuntimeServer._serve

    def start_after_the_config_dir_moved(server: RuntimeServer) -> None:
        # Window 1: after `start_exec_control` resolved its root, before the
        # pin the runtime actually publishes under.
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(moved_to))
        original_start(server)

    async def serve_after_the_config_dir_moved(server: RuntimeServer) -> None:
        # Window 2: `_serve`'s first yield, after the pin was taken.
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(third))
        await original_serve(server)

    monkeypatch.setattr(RuntimeServer, "start", start_after_the_config_dir_moved)
    monkeypatch.setattr(RuntimeServer, "_serve", serve_after_the_config_dir_moved)
    control = await start_exec_control(FakeSession(), cwd="/tmp")
    try:
        printed = Path(control.record_path)
        # Compared against the PUBLISHER's own file rather than the runtime's
        # accessor, which the product itself now reads: going through the same
        # property on both sides could not catch a wrong path.
        publisher = control.runtime._publisher
        assert publisher is not None, "start_exec_control publishes before it returns"
        assert printed == publisher.path
        assert (
            printed.is_file()
        ), "the path a supervisor is handed must name the record this run published"
        # Specifically neither of the directories a recomputation would pick.
        assert not (tmp_path / "run" / "mobile" / printed.name).exists()
        assert not (third / "run" / "mobile" / printed.name).exists()
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_aclose_unpublishes_the_record(isolated_config: Path) -> None:
    """A run shorter than one heartbeat still cleans up after itself."""
    control = await start_exec_control(FakeSession(), cwd="/tmp")
    assert registry.scan(isolated_config)
    await control.aclose()
    assert registry.scan(isolated_config) == []


@pytest.mark.asyncio
async def test_cancel_defaults_to_the_tool_boundary(isolated_config: Path) -> None:
    """The default mode must never cut a running tool.

    This is the guarantee a supervisor cancelling mid-``git push`` depends on,
    so the assertion is on WHICH session method ran: ``request_graceful_cancel``
    sets a sticky flag the loop honours at the post-tool boundary, while
    ``abort`` fires the AbortSignal and cancels the tool task outright.

    Over the SOCKET, deliberately: the exec runtime serves from its own thread
    now, and the handle's ``@_on_session_loop`` seam is what carries this op
    across to the session's loop — which is the half that used to be missing.
    """
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp")
    try:
        reader, writer = await _dial(control.runtime.record)
        reply = await _request(reader, writer, {"op": "cancel"})
        assert reply["op"] == "ack"
        assert "boundary" in reply["detail"]
        assert session.graceful_cancels == ["cancelled by supervisor"]
        assert session.aborts == []
        writer.close()
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_cancel_immediate_routes_to_abort(isolated_config: Path) -> None:
    """``mode: immediate`` is the explicit opt-in to cutting a tool in half."""
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp")
    try:
        reader, writer = await _dial(control.runtime.record)
        reply = await _request(reader, writer, {"op": "cancel", "mode": "immediate"})
        assert reply["op"] == "ack"
        assert session.aborts and session.graceful_cancels == []
        writer.close()
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_cancel_rejects_an_unknown_mode(isolated_config: Path) -> None:
    """A typo must not silently resolve to either rung.

    The two modes differ in whether external side effects get cut, so guessing
    is worse than refusing on the one op whose reason to exist is that
    distinction.
    """
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp")
    try:
        reader, writer = await _dial(control.runtime.record)
        reply = await _request(reader, writer, {"op": "cancel", "mode": "soft"})
        assert reply["op"] == "error"
        assert "graceful" in reply["message"]
        assert session.aborts == [] and session.graceful_cancels == []
        writer.close()
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_cancel_on_a_session_without_the_seam_errors(isolated_config: Path) -> None:
    """An older session says so rather than silently ignoring the cancel."""
    session = FakeSession(graceful=False)
    control = await start_exec_control(session, cwd="/tmp")
    try:
        reader, writer = await _dial(control.runtime.record)
        reply = await _request(reader, writer, {"op": "cancel"})
        assert reply["op"] == "error"
        assert "boundary" in reply["message"]
        writer.close()
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_steer_reaches_the_session(isolated_config: Path, tmp_path: Path) -> None:
    """The existing control vocabulary works unchanged over an exec runtime."""
    session = FakeSession()
    # A steer is spooled for a successor before it is acknowledged, so the
    # session needs somewhere to write (the same shape the seed tests above use).
    session.transcript = SimpleNamespace(directory=tmp_path / "session")
    steered: list[str] = []

    def _steer(text: str, images: Any = None, **kwargs: Any) -> None:
        steered.append(text)

    session.steer = _steer  # type: ignore[attr-defined]
    session.has_admitted_command = lambda cid: False  # type: ignore[attr-defined]
    control = await start_exec_control(session, cwd="/tmp")
    try:
        reader, writer = await _dial(control.runtime.record)
        reply = await _request(reader, writer, {"op": "steer", "text": "change course"})
        assert reply["op"] == "ack"
        assert steered == ["change course"]
        writer.close()
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_stop_op_aborts_rather_than_disposing_under_the_run(
    isolated_config: Path,
) -> None:
    """`lop stop` on an exec run ends the turn; the run's own teardown does
    the disposing, in the ordering ``aclose`` owns."""
    session = FakeSession()
    control = await start_exec_control(session, cwd="/tmp")
    try:
        reader, writer = await _dial(control.runtime.record)
        reply = await _request(reader, writer, {"op": "stop"})
        assert reply["op"] == "ack"
        assert session.aborts == ["stopped by supervisor"]
        # The session must NOT have been torn down out from under the prompt
        # that is still running.
        assert session.disposed is False
        writer.close()
    finally:
        await control.aclose()


@pytest.mark.asyncio
async def test_maybe_start_is_a_no_op_when_disabled(isolated_config: Path) -> None:
    session = FakeSession()
    assert await maybe_start_exec_control(session, enabled=False, cwd="/tmp") is None
    # No record, and nothing torn down: an ordinary exec run is unaffected.
    assert registry.scan(isolated_config) == []
    assert session.disposed is False


@pytest.mark.asyncio
async def test_maybe_start_disposes_and_raises_when_it_cannot_start(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A supervisor that asked to be able to steer must not get an agent it
    cannot stop — the failure is fatal, and the built session is released."""
    session = FakeSession()

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no port")

    monkeypatch.setattr(
        "local_operator.session.runtime.server.RuntimeServer.start",
        boom,
    )
    with pytest.raises(OSError):
        await maybe_start_exec_control(session, enabled=True, cwd="/tmp")
    assert session.disposed is True


@pytest.mark.asyncio
async def test_the_unpublished_surface_is_closed_before_it_is_reported(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fatal path closes what it started, in that order (review round 2, MINOR-2).

    ``start()`` has already put a thread and a loop behind the caller who is about
    to fail this run, so raising alone abandons a runtime that may still be
    serving — the D-5 fix. This is the ONLY test that reaches the
    ``wait_until_published() == False`` branch: the sibling above fails inside
    ``start()`` itself and never gets here. It pins both halves — the teardown is
    awaited, and it runs before the raise.
    """
    session = FakeSession()
    order: list[str] = []
    real_aclose_remote = RuntimeServer.aclose_remote

    async def never_published(*args: Any, **kwargs: Any) -> bool:
        return False

    async def teardown(self: Any) -> None:
        # Records AND performs the real teardown, so nothing this test started is
        # left behind — a stub that only recorded would leak the thread and the
        # bound socket the fatal path exists to close.
        order.append("closed")
        await real_aclose_remote(self)

    monkeypatch.setattr(RuntimeServer, "wait_until_published", never_published)
    monkeypatch.setattr(RuntimeServer, "aclose_remote", teardown)
    with pytest.raises(RuntimeError, match="never published its record"):
        await start_exec_control(session, cwd="/tmp")
    assert order == ["closed"], "the runtime this run started was left behind"


def test_a_supervisor_stop_is_classified_deliberate_not_unattributed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(c) the supervisor's ``stop`` op cancels the run's lifetime (the socket half is pinned by
    ``test_stop_op_aborts_rather_than_disposing_under_the_run``); the worker's terminal row must
    then read ``cancelled`` / ``deliberate`` / ``via control-stop`` and never ``unattributed-*``.

    Drives the REAL ``exec_worker.run`` path that observes that cancellation (on the main
    thread, because it installs a real SIGTERM handler through its own loop) and hands the
    carried facts to the REAL ledger classifier.
    """
    from local_operator import exec_mode, exec_worker

    async def _cancelled(*_a: Any, **_k: Any) -> int:
        raise asyncio.CancelledError

    monkeypatch.setattr("local_operator.exec_session.run_session", _cancelled)
    parsed = exec_worker.build_parser().parse_args(["--prompt", "p"])
    facts: dict[str, Any] = {}
    factory: Any = lambda: FakeSession()  # noqa: E731 — a test double, not a SessionProtocol
    code = exec_worker.run(parsed, session_factory=factory, stop_facts=facts)
    assert code == exec_worker.EXIT_INTERRUPTED
    assert facts["via"] == "control-stop" and "signal" not in facts
    status, detail = exec_mode.classify_exit(code, facts)
    assert status == "cancelled"
    assert detail["stop_class"] == "deliberate" and detail["stop"]["via"] == "control-stop"
    assert "unattributed" not in json.dumps(detail)


@pytest.mark.asyncio
async def test_aclose_unsubscribes_the_access_listener(isolated_config: Path) -> None:
    """R1-3 (#3427): the exec run never disposes its handle, so its teardown owes
    the process-wide effective-access listener the handle installed. A process
    reused after the run must not keep republishing the finished run's band."""
    from local_operator.network.credentials import effective

    before = list(effective._listeners)
    control = await start_exec_control(FakeSession(), cwd="/tmp")
    assert len(effective._listeners) == len(before) + 1
    await control.aclose()
    assert effective._listeners == before
    # Idempotent: a second close (or a later dispose) is a no-op, never a raise.
    control.handle.close_access_listener()
    assert effective._listeners == before
