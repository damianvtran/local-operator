"""The operator→subagent control-op family on the wire (docs/SUBAGENT_COMPOSER.md §3.3-3.5).

Three seams, one module: the frame SHAPES (``validate_control_frame``), the
runtime's ``_dispatch`` arms (a real socket against a recording handle, as
``test_server`` drives ``job_cancel``), and the serving handle's
``job_cancel`` task-row attribution plus ``child_*`` refusals against a real
``AsyncJobManager``. The ``JobState`` additive fields and the 50-row frame
measurement the contract asks for (§8) live here too.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest

from local_operator.mobile.types import CHILD_OPS, SubagentRow, validate_control_frame
from local_operator.session.errors import ChildInputRefused
from local_operator.session.frontend_state import JobState
from local_operator.session.runtime.server import _MAX_LINE_BYTES, RuntimeServer
from tests.unit.session.runtime.test_server import (
    FakeHandle,
    _dial,
    _until,
    _wait_record,
)
from tests.unit.session.runtime.test_serving import make_handle

#: Command ids are UUIDs on every composer path (``ContinuationCommand``), the
#: ``prompt|steer`` rule ``child_input`` reuses verbatim (§3.3).
CMD = str(uuid.uuid4())

# -- shapes ----------------------------------------------------------------------


def test_every_child_op_requires_a_job_id() -> None:
    for op in CHILD_OPS:
        for frame in ({"op": op}, {"op": op, "job_id": ""}, {"op": op, "job_id": 7}):
            with pytest.raises(ValueError, match="job_id"):
                validate_control_frame(dict(frame, text="x", command_id=CMD))


def test_child_input_reuses_the_prompt_rules_and_adds_its_own() -> None:
    base = {"op": "child_input", "job_id": "j1", "command_id": CMD, "text": "hi"}
    validate_control_frame(dict(base))
    validate_control_frame(dict(base, delivery="queue", resume=True, model="inherit"))
    validate_control_frame(dict(base, model="anthropic/opus-5-5", inline_ui=True))
    # Image-only is a message; nothing at all is not.
    validate_control_frame(
        dict(base, text="", images=[{"data_b64": "QUJD", "mime_type": "image/png"}])
    )
    with pytest.raises(ValueError, match="text"):
        validate_control_frame(dict(base, text=""))
    with pytest.raises(ValueError, match="delivery"):
        validate_control_frame(dict(base, delivery="now"))
    with pytest.raises(ValueError, match="input_mode"):
        validate_control_frame(dict(base, input_mode="shouted"))
    with pytest.raises(ValueError, match="resume"):
        validate_control_frame(dict(base, resume="yes"))
    with pytest.raises(ValueError, match="model"):
        validate_control_frame(dict(base, model="opus"))
    with pytest.raises(ValueError, match="at most 8 images"):
        validate_control_frame(dict(base, images=[{"data_b64": "QUJD"}] * 9))
    with pytest.raises(ValueError, match="at most 8 files"):
        validate_control_frame(dict(base, files=[{"digest": "d"}] * 9))
    with pytest.raises(ValueError, match="recording"):
        validate_control_frame(dict(base, audio=[{"data_b64": "QUJD"}] * 2))


def test_child_set_model_needs_the_pair_together_or_effort_alone() -> None:
    validate_control_frame(
        {"op": "child_set_model", "job_id": "j1", "provider": "anthropic", "model_id": "opus"}
    )
    validate_control_frame({"op": "child_set_model", "job_id": "j1", "effort": "high"})
    with pytest.raises(ValueError, match="together"):
        validate_control_frame({"op": "child_set_model", "job_id": "j1", "provider": "anthropic"})
    with pytest.raises(ValueError, match="provider\\+model_id or effort"):
        validate_control_frame({"op": "child_set_model", "job_id": "j1"})
    with pytest.raises(ValueError, match="effort"):
        validate_control_frame({"op": "child_set_model", "job_id": "j1", "effort": ""})


def test_recall_pause_and_status_shapes() -> None:
    validate_control_frame({"op": "child_recall", "job_id": "j1", "command_id": CMD})
    with pytest.raises(ValueError, match="command_id"):
        validate_control_frame({"op": "child_recall", "job_id": "j1"})
    validate_control_frame({"op": "child_pause", "job_id": "j1"})
    validate_control_frame({"op": "child_pause", "job_id": "j1", "reason": "rethink"})
    with pytest.raises(ValueError, match="reason"):
        validate_control_frame({"op": "child_pause", "job_id": "j1", "reason": 3})
    validate_control_frame({"op": "child_status", "job_id": "j1"})


# -- snapshot state -----------------------------------------------------------------


def test_job_state_and_subagent_row_carry_the_composer_fields_additively() -> None:
    row = JobState(id="j1", type="task", label="worker", status="running")
    assert (row.streaming, row.queued_steers, row.input_ready, row.paused) == (
        False,
        0,
        False,
        False,
    )
    # An older runtime's row (no fields) still parses: additive by construction.
    assert JobState.model_validate({"id": "j2", "type": "task", "label": "x", "status": "done"})
    mobile = SubagentRow(job_id="j1", label="worker")
    assert (mobile.transcript_seq, mobile.streaming, mobile.queued_steers, mobile.input_ready) == (
        0,
        False,
        0,
        False,
    )


def test_fifty_composer_rows_stay_far_inside_the_socket_line() -> None:
    """The contract's §8 measurement: three booleans + one int per row.

    Named in the PR: the delta for 50 rows against the same rows without the
    fields, and the whole 50-row frame against ``_MAX_LINE_BYTES`` (1 MiB).
    """
    rows = [
        JobState(
            id=f"job-{i:03d}",
            type="task",
            label=f"worker-{i}",
            status="running",
            streaming=True,
            queued_steers=2,
            input_ready=True,
            paused=False,
        )
        for i in range(50)
    ]
    with_fields = len(json.dumps([r.model_dump(mode="json") for r in rows]).encode())
    without = len(
        json.dumps(
            [
                {
                    k: v
                    for k, v in r.model_dump(mode="json").items()
                    if k not in ("streaming", "queued_steers", "input_ready", "paused")
                }
                for r in rows
            ]
        ).encode()
    )
    delta = with_fields - without
    # 50 × (`"streaming": true, "queued_steers": 2, "input_ready": true, "paused": false`)
    # ≈ 50 × 70 B; pinned loosely so a renamed field is caught, not a byte.
    assert 3_000 <= delta <= 4_500, delta
    assert with_fields < _MAX_LINE_BYTES // 20, with_fields


# -- dispatch ----------------------------------------------------------------------


class ChildOpsHandle(FakeHandle):
    """A handle that records the child-op calls and answers contract-shaped dicts."""

    async def child_input(  # noqa: ANN202
        self,
        job_id,  # noqa: ANN001
        text,  # noqa: ANN001
        *,
        input_surface=None,  # noqa: ANN001
        owner_typed=True,  # noqa: ANN001
        mesh_origin=None,  # noqa: ANN001
        inline_ui=False,  # noqa: ANN001
        **fields,  # noqa: ANN003
    ):
        # The connection facts are NAMED parameters because ``_dispatch`` probes
        # the signature before passing them (as it does for ``prompt``).
        await self._record(
            "child_input",
            job_id,
            text,
            input_surface=input_surface,
            owner_typed=owner_typed,
            mesh_origin=mesh_origin,
            inline_ui=inline_ui,
            **fields,
        )
        if job_id == "settled":
            raise ChildInputRefused("child_not_live", job_id=job_id, resumable=True)
        if job_id == "nope":
            raise ChildInputRefused("unknown_job", job_id=job_id)
        return {"detail": "steer injected", "job_id": job_id, "outcome": "injected"}

    async def child_set_model(self, job_id, **fields):  # noqa: ANN001, ANN202
        await self._record("child_set_model", job_id, **fields)
        return {"detail": "switched", "model_label": "anthropic/opus-5-5", "effort": "high"}

    async def child_recall(self, job_id, command_id):  # noqa: ANN001, ANN202
        await self._record("child_recall", job_id, command_id)
        return "steering recalled"

    async def child_pause(self, job_id, reason="", by=""):  # noqa: ANN001, ANN202
        await self._record("child_pause", job_id, reason=reason, by=by)
        return {"detail": "paused", "job_id": job_id, "outcome": "paused"}

    async def child_status(self, job_id):  # noqa: ANN001, ANN202
        await self._record("child_status", job_id)
        return {"job_id": job_id, "live": True, "effort_choices": ["low", "high"]}


async def _send(writer: asyncio.StreamWriter, frame: dict[str, Any]) -> None:
    writer.write(json.dumps(frame).encode() + b"\n")
    await writer.drain()


@pytest.mark.asyncio
async def test_the_child_ops_dispatch_with_contract_shaped_acks_and_errors() -> None:
    handle = ChildOpsHandle()
    runtime = RuntimeServer(handle, kind="tui")
    runtime.start()
    writer = None
    try:
        record = await _wait_record()
        reader, writer = await _dial(record, client="attach")

        await _send(
            writer,
            {
                "op": "child_input",
                "req": 1,
                "job_id": "j1",
                "command_id": CMD,
                "text": "fix it",
                "delivery": "queue",
                "resume": False,
            },
        )
        ack = await _until(reader, "ack", 1)
        assert ack["detail"] == "steer injected"
        assert ack["job_id"] == "j1" and ack["outcome"] == "injected"
        name, args, kwargs = handle.calls[-1]
        assert (name, args[:2]) == ("child_input", ("j1", "fix it"))
        assert kwargs["delivery"] == "queue" and kwargs["command_id"] == CMD
        # The connection's surface rides as ``input_surface`` exactly as ``prompt``'s.
        assert kwargs["input_surface"] == "tui" and kwargs.get("owner_typed", True) is True

        await _send(
            writer,
            {"op": "child_input", "req": 2, "job_id": "settled", "command_id": CMD, "text": "x"},
        )
        error = await _until(reader, "error", 2)
        assert error["code"] == "child_not_live" and error["resumable"] is True
        assert error["error_code"] == "child_input_refused"

        await _send(
            writer,
            {"op": "child_input", "req": 3, "job_id": "nope", "command_id": CMD, "text": "x"},
        )
        error = await _until(reader, "error", 3)
        assert error["code"] == "unknown_job" and error["resumable"] is False

        await _send(
            writer,
            {
                "op": "child_set_model",
                "req": 4,
                "job_id": "j1",
                "provider": "anthropic",
                "model_id": "opus-5-5",
            },
        )
        ack = await _until(reader, "ack", 4)
        assert ack["model_label"] == "anthropic/opus-5-5" and ack["effort"] == "high"

        await _send(writer, {"op": "child_recall", "req": 5, "job_id": "j1", "command_id": CMD})
        assert (await _until(reader, "ack", 5))["detail"] == "steering recalled"

        await _send(writer, {"op": "child_pause", "req": 6, "job_id": "j1", "reason": "rethink"})
        ack = await _until(reader, "ack", 6)
        assert ack["detail"] == "paused" and ack["outcome"] == "paused"
        assert handle.calls[-1][2] == {"reason": "rethink", "by": "operator-tui"}

        await _send(writer, {"op": "child_status", "req": 7, "job_id": "j1"})
        result = await _until(reader, "result", 7)
        assert result["data"]["effort_choices"] == ["low", "high"]
    finally:
        if writer is not None:
            writer.close()
        runtime.close()


class NoChildOpsHandle(FakeHandle):
    """An owner from before the family: every op is probed, none is present."""

    child_input = None  # type: ignore[assignment]
    child_set_model = None  # type: ignore[assignment]
    child_recall = None  # type: ignore[assignment]
    child_pause = None  # type: ignore[assignment]
    child_status = None  # type: ignore[assignment]


@pytest.mark.asyncio
async def test_an_old_owner_refuses_the_family_in_words() -> None:
    handle = NoChildOpsHandle()
    runtime = RuntimeServer(handle, kind="tui")
    runtime.start()
    writer = None
    try:
        record = await _wait_record()
        reader, writer = await _dial(record)
        await _send(
            writer, {"op": "child_input", "req": 9, "job_id": "j1", "command_id": CMD, "text": "x"}
        )
        error = await _until(reader, "error", 9)
        assert "cannot message subagents" in error["message"]
        await _send(writer, {"op": "child_status", "req": 10, "job_id": "j1"})
        error = await _until(reader, "error", 10)
        assert "cannot message subagents" in error["message"]
    finally:
        if writer is not None:
            writer.close()
        runtime.close()


# -- serving handle ---------------------------------------------------------------


class _StopRecordingComms:
    """The slice of ``SubagentComms`` the serving ``job_cancel`` arm reaches."""

    def __init__(self) -> None:
        self.cancels: list[tuple[str, str, str]] = []

    def job(self, job_id: str) -> Any:
        return None

    async def cancel(self, job_id: str, *, by: str = "", reason: str = "") -> Any:
        from local_operator.harness.comms import Delivery

        self.cancels.append((job_id, by, reason))
        return Delivery(job_id, "worker", "cancelled")

    def operator_input(self, *a: Any, **k: Any) -> None:  # pragma: no cover - probe only
        raise AssertionError("not reached")


@pytest.mark.asyncio
async def test_job_cancel_routes_a_task_row_through_comms_with_the_actor() -> None:
    """The condition ``job_cancel``'s docstring set has arrived (§3.3)."""
    handle, session = make_handle()
    comms = _StopRecordingComms()
    session._subagent_comms = comms  # type: ignore[attr-defined]

    async def never(job_id, signal, report_progress):  # noqa: ANN001, ANN202
        await asyncio.sleep(30)

    task_id = session.jobs.register("task", "worker", never)
    bash_id = session.jobs.register("bash", "a build", never)
    await asyncio.sleep(0.05)
    try:
        receipt = await handle.job_cancel(task_id, by="operator-desktop")
        assert receipt == f"cancelled job {task_id} (worker)"
        assert comms.cancels == [(task_id, "operator-desktop", "stopped from a composer")]
        # A non-task row keeps the bare engine call: comms is not consulted.
        receipt = await handle.job_cancel(bash_id, by="operator-desktop")
        assert receipt == f"cancelled job {bash_id} (a build)"
        assert len(comms.cancels) == 1
    finally:
        await session.jobs.cancel(task_id)


@pytest.mark.asyncio
async def test_the_desktop_jobs_cancel_seam_attributes_a_task_row_too() -> None:
    """``POST …/jobs/{id}/cancel`` reaches ``_jobs_slash``, not ``job_cancel``.

    Both are the contract's one stop (§3.6 maps the route to the same
    attribution), so a subagent stopped from the desktop reads ``ended_by:
    operator-desktop`` rather than an unexplained cancellation; a bash row on
    the same seam keeps the bare manager call (nothing to stamp).
    """
    from types import SimpleNamespace

    handle, session = make_handle()
    comms = _StopRecordingComms()
    session._subagent_comms = comms  # type: ignore[attr-defined]

    async def never(job_id, signal, report_progress):  # noqa: ANN001, ANN202
        await asyncio.sleep(30)

    task_id = session.jobs.register("task", "worker", never)
    bash_id = session.jobs.register("bash", "a build", never)
    await asyncio.sleep(0.05)
    try:
        result = await handle._jobs_slash(
            session, json.dumps({"op": "cancel", "job_id": task_id}), SimpleNamespace
        )
        assert comms.cancels == [(task_id, "operator-desktop", "stopped from a composer")]
        assert result.kind == "notice" and result.data == {"job_id": task_id, "cancelled": True}
        await handle._jobs_slash(
            session, json.dumps({"op": "cancel", "job_id": bash_id}), SimpleNamespace
        )
        assert len(comms.cancels) == 1
    finally:
        await session.jobs.cancel(task_id)


@pytest.mark.asyncio
async def test_child_ops_on_a_session_that_never_delegated_are_unknown_job() -> None:
    handle, _session = make_handle()
    with pytest.raises(ChildInputRefused) as refused:
        await handle.child_status("j1")
    assert refused.value.code == "unknown_job"
    with pytest.raises(ChildInputRefused):
        await handle.child_input("j1", "hi", command_id=CMD)


class _ReplayComms(_StopRecordingComms):
    """``operator_input`` that records every admission and can be made slow."""

    def __init__(self) -> None:
        super().__init__()
        self.admitted: list[tuple[str, str]] = []
        self.gate: asyncio.Event | None = None
        self.refuse_first = False

    def child_status(self, job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "model": {"label": "test/m"}}

    async def operator_input(  # type: ignore[override]
        self, job_id, message, **kwargs  # noqa: ANN001
    ):
        if self.gate is not None:
            await self.gate.wait()
        if self.refuse_first:
            self.refuse_first = False
            raise ChildInputRefused("child_not_live", job_id=job_id, resumable=True)
        self.admitted.append((job_id, str(message.id)))
        return {"detail": "steer injected", "job_id": job_id, "outcome": "injected"}


@pytest.mark.asyncio
async def test_a_replayed_child_input_command_id_answers_the_original_ack_once() -> None:
    """Mobile review round 1, X1: the relay re-sends a ``child_input`` whose ack
    it lost; ``prompt`` dedupes by ``command_id`` while ``child_input`` steered
    the child twice. The second delivery answers the FIRST admission's ack and
    the child reads ONE row — also when the replay arrives mid-admission."""
    handle, session = make_handle()
    comms = _ReplayComms()
    session._subagent_comms = comms  # type: ignore[attr-defined]

    first = await handle.child_input("j1", "fix it", command_id=CMD)
    again = await handle.child_input("j1", "fix it", command_id=CMD)
    assert first == again == {"detail": "steer injected", "job_id": "j1", "outcome": "injected"}
    assert comms.admitted == [("j1", CMD)]

    # The same id against ANOTHER child is a different command.
    await handle.child_input("j2", "fix it", command_id=CMD)
    assert comms.admitted == [("j1", CMD), ("j2", CMD)]

    # Mid-flight replay: the second call awaits the first admission.
    comms.gate = asyncio.Event()
    inflight = asyncio.create_task(handle.child_input("j1", "slow", command_id="cmd-slow"))
    await asyncio.sleep(0.02)
    replay = asyncio.create_task(handle.child_input("j1", "slow", command_id="cmd-slow"))
    await asyncio.sleep(0.02)
    assert not inflight.done() and not replay.done()
    comms.gate.set()
    assert await inflight == await replay
    assert comms.admitted.count(("j1", "cmd-slow")) == 1
    comms.gate = None

    # A REFUSED send is not remembered: its retry is judged afresh.
    comms.refuse_first = True
    with pytest.raises(ChildInputRefused):
        await handle.child_input("j1", "retry me", command_id="cmd-refused")
    out = await handle.child_input("j1", "retry me", command_id="cmd-refused")
    assert out["outcome"] == "injected"
    assert comms.admitted.count(("j1", "cmd-refused")) == 1


@pytest.mark.asyncio
async def test_the_jobs_slash_stamps_the_routing_connections_actor() -> None:
    """Round 1, n1: ``_jobs_slash`` hardcoded ``operator-desktop``; the actor now
    rides from ``run_slash_authoritative(actor=)`` (the connection's
    ``operator-<surface>`` token), and a caller naming none keeps the desktop
    reading the seam had."""
    from types import SimpleNamespace

    handle, session = make_handle()
    comms = _StopRecordingComms()
    session._subagent_comms = comms  # type: ignore[attr-defined]

    async def never(job_id, signal, report_progress):  # noqa: ANN001, ANN202
        await asyncio.sleep(30)

    task_id = session.jobs.register("task", "worker", never)
    await asyncio.sleep(0.05)
    try:
        await handle._jobs_slash(
            session,
            json.dumps({"op": "cancel", "job_id": task_id}),
            SimpleNamespace,
            actor="operator-mobile",
        )
        assert comms.cancels[-1] == (task_id, "operator-mobile", "stopped from a composer")
    finally:
        await session.jobs.cancel(task_id)
