"""``SubagentComms.operator_input`` and the composer family (docs/SUBAGENT_COMPOSER.md §3).

The operator's composer message to a child is a REAL user row — never an
aside — with the ``<operator-message>`` envelope and the
``hub_receipt{actor: operator}`` marker. These tests drive the comms seam with
the ``test_comms`` fakes extended with the model/steering surface a real child
``Session`` exposes (``steer_message(delivery=)``, ``queued_steering``,
``recall_steering``, ``is_streaming``, ``model``, ``set_model``).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.harness.comms import (
    OPERATOR_MESSAGE_TAG,
    SubagentComms,
    extract_operator_message,
    format_operator_message,
)
from local_operator.harness.hub_receipts import hub_receipt_marker
from local_operator.harness.types import (
    AgentStartEvent,
    CustomMessage,
    ImageContent,
    Message,
    ModelSpec,
)
from local_operator.session.errors import ChildInputRefused
from local_operator.session.transcript import TRANSCRIPT_FILENAME
from tests.unit.harness.test_comms import FakeChild, FakeJobs, FakeParent

FABLE = ModelSpec(provider="anthropic", model_id="fable-5.2", context_window=200_000)
OPUS = ModelSpec(provider="anthropic", model_id="opus-5-5", context_window=200_000)


class ComposerChild(FakeChild):
    """A live child with the steering/model surface the composer family drives."""

    def __init__(self, model: ModelSpec = FABLE) -> None:
        super().__init__()
        self.model = model
        self.deliveries: list[str | None] = []
        self.queue: list[Message] = []
        # ``is_streaming`` is a PROPERTY on the base double, as it is on
        # ``Session``. It used to be a method here, which is why
        # ``composer_facts``'s ``callable()``-gated probe passed while every
        # real child read ``streaming: False`` (M1).
        self.streaming = True
        self.switches: list[tuple[ModelSpec, bool, Any]] = []

    def steer_message(self, message: Message, delivery: Any = None) -> None:
        super().steer_message(message)
        self.deliveries.append(delivery)
        self.queue.append(message)

    def queued_steering(self) -> list[Any]:
        return list(self.queue)

    def recall_steering(self, message: Any) -> bool:
        if message in self.queue:
            self.queue.remove(message)
            return True
        return False

    def set_model(
        self, model: ModelSpec, *, explicit: bool = False, effort_choice: Any = None
    ) -> None:
        self.switches.append((model, explicit, effort_choice))
        self.model = model

    def request_route_reprobe(self, **_kwargs: Any) -> None:
        return None


class SettlingJobs(FakeJobs):
    """``FakeJobs`` plus the ``settled_event`` the coalesced-notice path keys on."""

    def settled_event(self, job_id: str) -> asyncio.Event:
        return asyncio.Event()


class CoalescingParent(FakeParent):
    """A parent that records ``queue_aside_coalesced`` calls like a mid-turn Session."""

    def __init__(self, jobs: FakeJobs) -> None:
        super().__init__(jobs)
        self.coalesced: list[tuple[CustomMessage, float]] = []

    def queue_aside_coalesced(self, thunk, *, settled, grace_s) -> None:  # noqa: ANN001
        self.coalesced.append((thunk(), grace_s))


def wire(tmp_path: Path, *, parent_cls: type[FakeParent] = FakeParent):
    jobs = SettlingJobs() if parent_cls is CoalescingParent else FakeJobs()
    parent = parent_cls(jobs)
    comms = SubagentComms(parent)  # type: ignore[arg-type]
    jobs.add("j1")
    comms.record_launch("j1", "worker", prompt="go")
    child = ComposerChild()
    comms.attach("j1", child, tmp_path / "j1")  # type: ignore[arg-type]
    return comms, jobs, child, parent


# -- envelope ---------------------------------------------------------------------


def test_the_operator_envelope_round_trips_and_is_distinct_from_the_parents():
    text = format_operator_message("fix the tests")
    assert text.startswith(OPERATOR_MESSAGE_TAG)
    assert "not your parent agent" in text
    assert extract_operator_message(text) == "fix the tests"
    # A human quoting the tag with different instruction text is not re-read.
    assert extract_operator_message("<operator-message>\nhello\n\nx\n</operator-message>") is None
    assert extract_operator_message("<parent-message>\nx\n\ny\n</parent-message>") is None


# -- live child: steer / queue / both -------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", [None, "steer", "queue", "both"])
async def test_a_live_child_receives_one_stamped_user_row_with_the_delivery_mode(
    tmp_path, delivery
):
    comms, _jobs, child, parent = wire(tmp_path)
    message = Message.user("fix the tests", [ImageContent(data="AA==", mime_type="image/png")])
    message.id = "cmd-1"

    out = await comms.operator_input("j1", message, delivery=delivery, surface="desktop")

    assert out["outcome"] == "injected" and out["job_id"] == "j1"
    # ONE row, the caller's object, with the envelope and the picture intact.
    assert child.steer_messages == [message]
    assert extract_operator_message(message.text) == "fix the tests"
    assert any(isinstance(block, ImageContent) for block in message.content)
    assert message.id == "cmd-1"
    # The delivery mode reaches ``steer_message`` only when one was given.
    assert child.deliveries == [delivery]
    marker = hub_receipt_marker(message)
    assert marker is not None
    assert marker["actor"] == "operator" and marker["surface"] == "desktop"
    assert marker["steer"] is True and marker["body"] == "fix the tests"
    # Never an aside on the child; exactly one notice on the parent.
    assert child.asides == []
    assert len(parent.asides) == 1


@pytest.mark.asyncio
async def test_the_journal_names_the_actor_and_surface(tmp_path):
    """§8: operator and hub steers interleave on one child, so the journal must
    say who spoke."""
    comms, _jobs, _child, _parent = wire(tmp_path)
    seen: list[dict[str, Any]] = []

    def journal(record, **kwargs):  # noqa: ANN001
        seen.append(kwargs)

    comms._journal_communication = journal  # type: ignore[method-assign]
    message = Message.user("look here", id="cmd-2")
    await comms.operator_input("j1", message, surface="mobile")
    assert seen and seen[0]["actor"] == "operator" and seen[0]["surface"] == "mobile"
    assert seen[0]["kind"] == "steer" and seen[0]["communication_id"] == "cmd-2"


@pytest.mark.asyncio
async def test_bridge_taint_comes_from_the_caller_not_the_parent(tmp_path):
    """§8: the parent's latch must not stamp a desk composer's row."""
    comms, _jobs, child, _parent = wire(tmp_path)
    comms._sender_bridge_latched = lambda job_id: True  # type: ignore[method-assign]
    latched: list[str] = []
    comms._mark_child_bridge_latched = latched.append  # type: ignore[method-assign]

    await comms.operator_input("j1", Message.user("clean", id="c1"), bridge_tainted=False)
    assert latched == []
    assert "bridge_taint" not in (hub_receipt_marker(child.steer_messages[-1]) or {})

    await comms.operator_input("j1", Message.user("relayed", id="c2"), bridge_tainted=True)
    assert latched == ["j1"]


# -- pending child: buffered until attach --------------------------------------------


@pytest.mark.asyncio
async def test_a_pending_child_buffers_the_row_and_flushes_it_at_attach(tmp_path):
    jobs = FakeJobs()
    parent = FakeParent(jobs)
    comms = SubagentComms(parent)  # type: ignore[arg-type]
    jobs.add("j2")
    comms.record_launch("j2", "late", prompt="go")
    assert comms.classify_target("j2")[1] == "pending"

    out = await comms.operator_input(
        "j2", Message.user("start with the README", id="c9"), delivery="queue"
    )
    assert out["outcome"] == "queued"
    assert len(parent.asides) == 1

    child = ComposerChild()
    child.streaming = False  # idle at attach, as a freshly built child is
    comms.attach("j2", child, tmp_path / "j2")  # type: ignore[arg-type]
    # NOT at attach: the child is idle there (``attach`` runs before the
    # launcher's ``prompt``), and a steer on an idle session opens a rival
    # turn that races the launch prompt (M4). The row waits for the child's
    # FIRST event, when its launch turn is running.
    assert child.steer_messages == []
    assert len(comms._records["j2"].pending_operator) == 1
    child.streaming = True
    await child.emit(AgentStartEvent())
    assert [extract_operator_message(m.text) for m in child.steer_messages] == [
        "start with the README"
    ]
    assert child.deliveries == ["queue"]
    assert comms._records["j2"].pending_operator == []


@pytest.mark.asyncio
async def test_a_pending_childs_rows_land_as_queue_never_urgent(tmp_path):
    """Round 1, M4 (row 10): the ack said "queued until it starts", yet the
    flush kept the sender's mode and an urgent ``steer`` interrupted the
    child's FIRST tool (``steering interrupted; the command continues in the
    background``). Every buffered row is delivered as ``queue``."""
    jobs = FakeJobs()
    parent = FakeParent(jobs)
    comms = SubagentComms(parent)  # type: ignore[arg-type]
    jobs.add("j2")
    comms.record_launch("j2", "late", prompt="go")
    for delivery in (None, "steer", "both"):
        out = await comms.operator_input(
            "j2", Message.user(f"mode {delivery}", id=f"c-{delivery}"), delivery=delivery
        )
        assert out["outcome"] == "queued"

    child = ComposerChild()
    child.streaming = False
    comms.attach("j2", child, tmp_path / "j2")  # type: ignore[arg-type]
    assert child.steer_messages == []
    child.streaming = True
    await child.emit(AgentStartEvent())
    assert [extract_operator_message(m.text) for m in child.steer_messages] == [
        "mode None",
        "mode steer",
        "mode both",
    ]
    assert child.deliveries == ["queue", "queue", "queue"]
    # A second event does not deliver anything twice.
    await child.emit(AgentStartEvent())
    assert len(child.steer_messages) == 3


@pytest.mark.asyncio
async def test_a_child_already_streaming_at_attach_gets_its_rows_at_once(tmp_path):
    """A host that attaches a child mid-turn may never emit a first event the
    record sees, so the buffered rows are flushed at attach — still as queue."""
    jobs = FakeJobs()
    parent = FakeParent(jobs)
    comms = SubagentComms(parent)  # type: ignore[arg-type]
    jobs.add("j2")
    comms.record_launch("j2", "late", prompt="go")
    await comms.operator_input("j2", Message.user("hi", id="c-late"), delivery="steer")
    child = ComposerChild()  # streaming=True
    comms.attach("j2", child, tmp_path / "j2")  # type: ignore[arg-type]
    assert [extract_operator_message(m.text) for m in child.steer_messages] == ["hi"]
    assert child.deliveries == ["queue"]


# -- settled child: explicit resume ---------------------------------------------------


def _settle(comms: SubagentComms, jobs: FakeJobs, tmp_path: Path, job_id: str = "j1") -> None:
    (tmp_path / job_id).mkdir(parents=True, exist_ok=True)
    (tmp_path / job_id / TRANSCRIPT_FILENAME).write_text("{}\n", encoding="utf-8")
    comms.detach(job_id)
    jobs.jobs[job_id].status = "completed"


@pytest.mark.asyncio
async def test_a_settled_child_without_resume_is_refused_as_resumable(tmp_path):
    comms, jobs, _child, _parent = wire(tmp_path)
    _settle(comms, jobs, tmp_path)
    with pytest.raises(ChildInputRefused) as refused:
        await comms.operator_input("j1", Message.user("more", id="c3"))
    assert refused.value.code == "child_not_live" and refused.value.resumable is True
    assert comms.child_status("j1")["resumable"] is True


@pytest.mark.asyncio
async def test_resume_true_relaunches_with_the_envelope_and_rekeys_the_alias(tmp_path, monkeypatch):
    comms, jobs, _child, parent = wire(tmp_path)
    _settle(comms, jobs, tmp_path)
    seen: dict[str, Any] = {}

    def spy(**kwargs):
        # Mirror the two things the real ``run_subagent`` does for comms: the
        # record exists from the moment the id does, and the child's attach
        # with the SAME directory folds the old attempt into the new record.
        seen.update(kwargs)
        jobs.add("j1b")
        comms.record_launch("j1b", kwargs["label"])
        comms.attach("j1b", ComposerChild(), kwargs["resume_dir"])  # type: ignore[arg-type]
        return "j1b"

    monkeypatch.setattr("local_operator.harness.subagent.run_subagent", spy)
    monkeypatch.setattr(
        "local_operator.harness.subagent.model_may_choose_tier", lambda *a, **k: False
    )
    # The operator names a specific model on the resume: the MODEL's gate is
    # off, yet the operator's pick must go through (``by="operator"``).
    parent._resolve_subagent_model = (  # type: ignore[attr-defined]
        lambda agent, effort, strict=False, **roster: OPUS
    )
    parent._resolve_subagent_selection = (  # type: ignore[attr-defined]
        lambda role, tier, **kwargs: (OPUS, "model")
    )

    picture = ImageContent(data="AA==", mime_type="image/png")
    out = await comms.operator_input(
        "j1",
        Message.user("carry on, use the new API", [picture], id="c4"),
        resume=True,
        model="anthropic/opus-5-5",
        surface="tui",
    )

    assert out["outcome"] == "resumed"
    assert out["job_id"] == "j1b" and out["resumed_from"] == "j1"
    assert extract_operator_message(seen["prompt"]) == "carry on, use the new API"
    # ONE row (§7): the attachment rides the relaunch itself, on the child's
    # first request with the text — never a second operator row steered in
    # at attach (round 1, M4: it reached the model on the 2nd call and
    # interrupted the first tool).
    assert seen["launch_attachments"] == (picture,)
    assert comms._records["j1b"].pending_operator == []
    assert comms._records["j1b"].child.steer_messages == []  # type: ignore[union-attr]
    # The old id resolves to the new record from now on.
    assert comms._record("j1") is comms._records["j1b"]
    assert len(parent.asides) == 1


def test_the_envelope_is_found_behind_a_resume_prefix_and_a_preamble():
    """Round 1, M5: a resumed child's durable launch row is ``[resume context …]``
    + role preamble + envelope (``run_subagent`` prepends both), so a
    prefix-only match left the operator's words painted as the parent's brief."""
    envelope = format_operator_message("owner resume: carry on")
    row = (
        "[resume context — the previous attempt ended: paused by the operator. "
        "Continue from where it left off.]\n\nYou are a reviewer.\n\n" + envelope
    )
    assert extract_operator_message(row) == "owner resume: carry on"
    # Trailing text after the close tag is not an envelope this code built…
    assert extract_operator_message(envelope + "\nmore") is None
    # …nor is a prefix that merely mentions the tag without the instruction line.
    assert extract_operator_message("<operator-message>\nquoted\n\n</operator-message>") is None
    # A preamble that names the tag cannot shift the body.
    assert (
        extract_operator_message("an `<operator-message>` row is the operator.\n\n" + envelope)
        == "owner resume: carry on"
    )


@pytest.mark.asyncio
async def test_unknown_and_foreign_ids_are_told_apart(tmp_path):
    comms, jobs, _child, _parent = wire(tmp_path)
    jobs.add("bash-job")  # in the ledger, owned by no subagent record
    with pytest.raises(ChildInputRefused) as unknown:
        await comms.operator_input("nope", Message.user("x", id="c5"))
    assert unknown.value.code == "unknown_job"
    with pytest.raises(ChildInputRefused) as foreign:
        await comms.operator_input("bash-job", Message.user("x", id="c6"))
    assert foreign.value.code == "foreign_job"


# -- parent notice coalesces ----------------------------------------------------------


@pytest.mark.asyncio
async def test_three_rapid_sends_cost_the_parent_one_notice(tmp_path):
    comms, _jobs, _child, parent = wire(tmp_path)
    for n in range(3):
        await comms.operator_input("j1", Message.user(f"note {n}", id=f"n{n}"))
    assert len(parent.asides) == 1
    notice = parent.asides[0]()
    assert isinstance(notice, CustomMessage)
    assert "3 messages" in notice.details["body"] and "note 2" in notice.details["body"]
    assert notice.details["job_id"] == "j1" and notice.details["kind"] == "operator_notice"
    # Once the parent read it, the next send opens a fresh notice.
    assert notice.on_commit is not None
    notice.on_commit()
    await comms.operator_input("j1", Message.user("note 3", id="n3"))
    assert len(parent.asides) == 2


@pytest.mark.asyncio
async def test_a_mid_turn_parent_gets_the_notice_through_queue_aside_coalesced(tmp_path):
    comms, _jobs, _child, parent = wire(tmp_path, parent_cls=CoalescingParent)
    assert isinstance(parent, CoalescingParent)
    await comms.operator_input("j1", Message.user("hi", id="c7"))
    assert len(parent.coalesced) == 1 and parent.asides == []


# -- set_model bypass ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_operator_set_model_bypasses_the_models_choice_gate(tmp_path, monkeypatch):
    comms, _jobs, child, parent = wire(tmp_path)
    monkeypatch.setattr(
        "local_operator.harness.subagent.model_may_choose_tier", lambda *a, **k: False
    )
    parent._resolve_subagent_selection = (  # type: ignore[attr-defined]
        lambda role, tier, **kwargs: (OPUS, "model")
    )
    # The hub (the model) is still refused…
    hub = await comms.set_model(["j1"], model="anthropic/opus-5-5", effort=None)
    assert hub[0].outcome == "failed" and "model_choice=model" in (hub[0].error or "")
    # …and the operator is not.
    out = await comms.operator_set_model("j1", provider="anthropic", model_id="opus-5-5")
    assert child.model == OPUS
    assert out["model_label"] == "anthropic/opus-5-5"


@pytest.mark.asyncio
async def test_operator_set_model_switches_an_inherit_pinned_coder_to_the_pick(
    tmp_path, monkeypatch
):
    """BUG 2: the packaged ``coder`` seed pins the inherit sentinel
    (``effort: default``), so the resolver's ``role_pins_inherit`` short-circuit
    used to swallow the operator's pick and re-apply the session's own model —
    a no-op on the child that already inherited it. ``operator_set_model`` is
    the top session naming the model directly, which may move the sentinel.
    """
    import yaml

    from local_operator.agent_profiles import install_seed
    from local_operator.agents import AgentRegistry
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "config" / "config.yml").write_text(
        yaml.safe_dump({"values": {"subagents": {"model_choice": "model", "models": {}}}})
    )
    registry = AgentRegistry(tmp_path / "agents")
    assert install_seed("coder", registry=registry, scope="global") is not None
    picked = ModelSpec(provider="deepseek", model_id="deepseek-flash")
    monkeypatch.setattr(
        "local_operator.mobile.peer_model.validate_peer_selection", lambda p, m: picked
    )

    comms, _jobs, child, parent = wire(tmp_path)
    # The REAL resolver, bound to a real Session: the child inherited the
    # session's model, so a bug that re-applies the parent reads as no-op.
    session = Session(
        model=FABLE,
        stream_fn=cast(Any, lambda *a, **k: None),
        tools=[],
        transcript=Transcript(tmp_path / "parent-session"),
        system_blocks_provider=lambda: ["stable"],
    )
    session.agent_registry = registry
    parent._resolve_subagent_selection = (  # type: ignore[attr-defined]
        session._resolve_subagent_selection
    )
    record = comms._records["j1"]
    record.agent_role = "coder"
    record.model_selection_source = "role_inherit"
    try:
        out = await comms.operator_set_model("j1", provider="deepseek", model_id="deepseek-flash")
        assert child.model == picked
        assert out["model_label"] == "deepseek/deepseek-flash"
    finally:
        session._transcript.close()


@pytest.mark.asyncio
async def test_set_model_on_a_settled_child_is_child_not_live(tmp_path):
    comms, jobs, _child, _parent = wire(tmp_path)
    _settle(comms, jobs, tmp_path)
    with pytest.raises(ChildInputRefused) as refused:
        await comms.operator_set_model("j1", effort="high")
    assert refused.value.code == "child_not_live" and refused.value.resumable is True


# -- recall, status, facts ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_recall_removes_the_queued_row_by_command_id(tmp_path):
    comms, _jobs, child, _parent = wire(tmp_path)
    await comms.operator_input("j1", Message.user("a", id="ca"), delivery="queue")
    await comms.operator_input("j1", Message.user("b", id="cb"), delivery="queue")
    assert comms.composer_facts("j1")["queued_steers"] == 2
    assert comms.recall_steer("j1", "ca") is True
    assert [m.id for m in child.queue] == ["cb"]
    assert comms.recall_steer("j1", "ca") is False  # already gone
    assert comms.recall_steer("nope", "cb") is False


@pytest.mark.asyncio
async def test_recall_journals_a_retraction_under_the_same_communication_id(tmp_path):
    """The steer's `to_child` fact was journalled at injection; the journal is
    append-only, so a successful recall adds a `recalled` fact the readers pair
    it with. Measured before this on the owner TUI after a follower's Esc: the
    "Steered" row stood for words the child never received."""
    from local_operator.harness.comms import RECALLED_KIND

    comms, _jobs, _child, _parent = wire(tmp_path)
    seen: list[dict[str, Any]] = []

    def journal(record, **kwargs):  # noqa: ANN001
        seen.append(kwargs)

    comms._journal_communication = journal  # type: ignore[method-assign]
    await comms.operator_input(
        "j1", Message.user("take it back", id="cr"), delivery="queue", surface="tui"
    )
    assert comms.recall_steer("j1", "cr") is True
    kinds = [(row["kind"], row["communication_id"]) for row in seen]
    assert kinds == [("steer", "cr"), (RECALLED_KIND, "cr")]
    assert seen[1]["actor"] == "operator" and seen[1]["surface"] == "tui"
    assert seen[1]["body"] == "take it back"
    # A failed recall (already drained) journals nothing more.
    assert comms.recall_steer("j1", "cr") is False
    assert len(seen) == 2


def test_composer_facts_and_child_status_read_the_live_child(tmp_path):
    comms, _jobs, child, _parent = wire(tmp_path)
    facts = comms.composer_facts("j1")
    assert facts == {"streaming": True, "queued_steers": 0, "input_ready": True, "paused": False}
    status = comms.child_status("j1")
    assert status["live"] is True and status["model"]["label"] == "anthropic/fable-5.2"
    assert status["model"].get("display_name") is None  # this spec has no resolved name
    assert status["job_id"] == "j1" and status["label"] == "worker"
    child.streaming = False
    assert comms.composer_facts("j1")["streaming"] is False


def test_child_status_names_the_selected_model_without_changing_its_selector(tmp_path, monkeypatch):
    comms, jobs, child, parent = wire(tmp_path)
    selected = ModelSpec(
        provider="google-vertex",
        model_id="gemini-4-neon",
        display_name="Gemini 4 Neon",
        reasoning_effort="high",
        reasoning_efforts=("low", "high"),
    )
    child.model = selected
    # What is actually SERVING while a pinned fallback holds the route: the
    # strip paints this spec and its rungs, not the selected one's.
    serving = ModelSpec(
        provider="deepseek",
        model_id="deepseek-flash",
        display_name="DeepSeek Flash",
        reasoning_effort="low",
        reasoning_efforts=("low", "medium"),
    )
    monkeypatch.setattr(child, "effective_model", serving, raising=False)
    # A launch pin, a serving fallback and the parent's own model can all differ.
    monkeypatch.setattr(jobs.jobs["j1"], "requested_model_label", "pool/fast", raising=False)
    parent_model = FABLE.model_copy(update={"display_name": "Claude Fable 5.2"})
    monkeypatch.setattr(parent, "model", parent_model, raising=False)

    status = comms.child_status("j1")

    assert status["model"] == {
        "provider": "deepseek",
        "model_id": "deepseek-flash",
        "label": "deepseek/deepseek-flash",
        "requested_label": "pool/fast",
        "display_name": "DeepSeek Flash",
    }
    assert status["effort"] == "low" and status["effort_choices"] == ["low", "medium"]
    assert status["selected_model"] == {
        "provider": "google-vertex",
        "model_id": "gemini-4-neon",
        "label": "google-vertex/gemini-4-neon",
        "display_name": "Gemini 4 Neon",
    }
    # The strip moved; the SELECTOR did not — ``/model`` still reads ``model``.
    assert child.model == selected


def test_child_status_keeps_the_settled_selector_without_guessing_a_name(tmp_path, monkeypatch):
    comms, jobs, child, _parent = wire(tmp_path)
    child.model = FABLE.model_copy(update={"display_name": "Claude Fable 5.2"})
    # Only the last served selector is retained; it need not be the selection.
    job = jobs.jobs["j1"]
    monkeypatch.setattr(job, "model_label", "openrouter/community/unknown-model", raising=False)
    job.status = "completed"
    comms.detach("j1")

    status = comms.child_status("j1")

    assert status["live"] is False
    assert status["model"] == {
        "provider": "openrouter",
        "model_id": "community/unknown-model",
        "label": "openrouter/community/unknown-model",
        "requested_label": "",
    }
    # No live child to read a selection from: the last selector mirrors into
    # ``selected_model``, and no display name is guessed for it.
    assert status["selected_model"] == {
        "provider": "openrouter",
        "model_id": "community/unknown-model",
        "label": "openrouter/community/unknown-model",
    }


def test_child_status_reads_a_real_sessions_serving_fallback(tmp_path):
    """A real ``Session`` holds the serving spec where doubles cannot: while a
    pinned fallback serves (``_active_fallback``), the roster header names the
    fallback, so the composer strip must paint the SERVING spec and its rungs
    while ``selected_model`` keeps what ``/model`` changes."""
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    comms, _jobs, _child, _parent = wire(tmp_path)
    selected = ModelSpec(provider="anthropic", model_id="fable-5.2", context_window=200_000)
    serving = ModelSpec(
        provider="deepseek",
        model_id="deepseek-flash",
        reasoning_effort="low",
        reasoning_efforts=("low", "high"),
    )
    session = Session(
        model=selected,
        stream_fn=cast(Any, lambda *a, **k: None),
        tools=[],
        transcript=Transcript(tmp_path / "child-session"),
        system_blocks_provider=lambda: ["stable"],
    )
    session._active_fallback = serving
    comms._records["j1"].child = session  # type: ignore[assignment]
    try:
        status = comms.child_status("j1")
        assert status["model"] == {
            "provider": "deepseek",
            "model_id": "deepseek-flash",
            "label": "deepseek/deepseek-flash",
            "requested_label": "",
        }
        assert status["effort"] == "low" and status["effort_choices"] == ["low", "high"]
        assert status["selected_model"] == {
            "provider": "anthropic",
            "model_id": "fable-5.2",
            "label": "anthropic/fable-5.2",
        }
    finally:
        session._transcript.close()


def test_composer_facts_read_a_real_sessions_streaming_property(tmp_path):
    """Round 1, M1: ``Session.is_streaming`` is a ``@property``; the old
    ``callable()``-gated probe never called it and every live child read
    ``streaming: False``. A real ``Session`` with ``_is_streaming`` set is
    the regression the doubles could not provide."""
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    comms, _jobs, _child, _parent = wire(tmp_path)
    session = Session(
        model=FABLE,
        stream_fn=cast(Any, lambda *a, **k: None),  # never streams: the flag is set by hand
        tools=[],
        transcript=Transcript(tmp_path / "child-session"),
        system_blocks_provider=lambda: ["stable"],
    )
    comms._records["j1"].child = session  # type: ignore[assignment]
    try:
        session._is_streaming = True
        assert comms.composer_facts("j1")["streaming"] is True
        assert comms.child_status("j1")["streaming"] is True
        session._is_streaming = False
        assert comms.composer_facts("j1")["streaming"] is False
    finally:
        session._transcript.close()


@pytest.mark.asyncio
async def test_operator_pause_is_resumable_and_refuses_a_settled_child(tmp_path):
    comms, jobs, _child, _parent = wire(tmp_path)
    out = await comms.operator_pause("j1", reason="rethink", by="operator-desktop")
    assert out["detail"] == "paused" and out["job_id"] == "j1"
    assert comms._records["j1"].paused is True
    assert comms.classify_target("j1")[1] == "paused"
    with pytest.raises(ChildInputRefused) as refused:
        await comms.operator_pause("j1")
    assert refused.value.code == "child_not_live"
