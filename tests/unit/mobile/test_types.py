"""Wire-frame validation for the peer_message control op (`lop send`).

These guard the two traps the design calls out for the protocol layer: the
frame validator must accept a well-formed peer_message and reject each
malformed field, and PROTOCOL_VERSION must NOT be bumped (the op is purely
additive — an old registrant answers unknown-op gracefully, so bumping would
wrongly make old clients refuse new registrants).

The file also guards the pending-ask wire frame: every field a viewer's rebuilt
``AskQuestion`` reads has to survive the projection, the JSON hop and the
inbound rebuild, because the detached runtime is the path an ask crosses on the
default topology.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pytest

from local_operator.harness.types import AskOption, AskQuestion
from local_operator.mobile.types import (
    PROTOCOL_VERSION,
    AskOptionWire,
    EntryKind,
    PendingRequest,
    SessionProjection,
    _projection_from_json,
    ask_pending_request,
    validate_control_frame,
)
from local_operator.session.attached import _ask_question_from_pending, _pending_request
from local_operator.session.frontend_state import PendingGateState
from local_operator.session.runtime.types import SessionRecord


def _record() -> SessionRecord:
    return SessionRecord(
        pid=42,
        kind="tui",
        session_id="s1",
        conversation_name="ask-wire",
        cwd="/tmp",
        model_label="test/model",
        control_port=1,
        control_key="secret",
    )


def _round_trip(
    question: AskQuestion,
    *,
    question_index: int = 0,
    question_total: int = 1,
) -> tuple[dict[str, Any], PendingRequest, AskQuestion]:
    """Project, serialize, rebuild through the REAL inbound path.

    Goes through ``_projection_from_json`` rather than a hand-rolled filter so
    the test exercises the ``known_pending`` field filter and the
    ``AskOptionWire`` rebuild the wire actually uses, then rebuilds the
    question exactly as ``_run_ask`` does.
    """
    pending = ask_pending_request(
        request_id=question.id,
        question=question,
        question_index=question_index,
        question_total=question_total,
    )
    projection = SessionProjection(session_id="s1", pid=0, pending=pending)
    payload = projection.to_json()
    received = _projection_from_json(payload, _record())
    assert received.pending is not None
    return payload["pending"], received.pending, _ask_question_from_pending(received.pending)


def test_live_request_page_is_sparse_and_survives_the_projection_wire() -> None:
    from dataclasses import asdict

    original = SessionProjection(session_id="s1", pid=42)
    legacy = original.to_json()
    assert "requests_v1" not in legacy
    for payload in (legacy, dict(legacy, requests_v1=None), dict(legacy, requests_v1=[])):
        rebuilt = _projection_from_json(payload, _record())
        assert rebuilt.requests_v1 is None and rebuilt.to_json() == legacy

    # Even an empty authoritative set is different from an old owner that
    # never advertised request support. The legacy dataclass stays unchanged.
    page = {"schema": "requests_v1", "complete": True, "items": [], "pending_count": 0}
    original.requests_v1 = page
    wire = original.to_json()
    assert wire == dict(legacy, requests_v1=page)
    assert "requests_v1" not in asdict(original)
    assert _projection_from_json(wire, _record()).to_json() == wire


def test_valid_peer_message_frame_passes() -> None:
    validate_control_frame(
        {
            "op": "peer_message",
            "req": 1,
            "text": "hello there",
            "mode": "mailbox",
            "wake": True,
            "sender": {"pid": 123, "conversation_name": "peer"},
        }
    )
    # mode/wake/sender are all optional; the bare form validates too.
    validate_control_frame({"op": "peer_message", "text": "hi"})


def test_peer_message_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="text must be a non-empty string"):
        validate_control_frame({"op": "peer_message", "text": "   "})
    with pytest.raises(ValueError, match="text must be a non-empty string"):
        validate_control_frame({"op": "peer_message"})


def test_peer_message_rejects_bad_mode() -> None:
    with pytest.raises(ValueError, match="mode must be"):
        validate_control_frame({"op": "peer_message", "text": "hi", "mode": "shout"})


def test_peer_message_rejects_non_bool_wake() -> None:
    with pytest.raises(ValueError, match="wake must be a boolean"):
        validate_control_frame({"op": "peer_message", "text": "hi", "wake": "yes"})


def test_job_cancel_accepts_the_job_id_and_rejects_malformed_ones() -> None:
    """The job rail's control (video programme §2.2, contract §4.1): the job's
    own id is the whole body, typed at the wire so an empty or non-string id
    is refused before any lookup for "" happens on the far side."""
    validate_control_frame({"op": "job_cancel", "req": 3, "job_id": "job-abc123"})
    for bad in (
        {"op": "job_cancel"},
        {"op": "job_cancel", "job_id": ""},
        {"op": "job_cancel", "job_id": 7},
    ):
        with pytest.raises(ValueError, match="job_id must be a non-empty string"):
            validate_control_frame(bad)


def test_complete_aside_rejects_a_non_bool_instruction_flag() -> None:
    """The flag is TYPED, because a coerced value flips the wrap silently.

    The dispatch compares it against the boolean ``False``, so a string "false"
    or a 0 would read as "the caller wrapped its own turns" and drop the
    off-record instruction from a real question — the regression the field was
    added to close, arriving as a wrong answer rather than as a refusal.
    """
    validate_control_frame({"op": "complete_aside", "turns": [], "aside_instruction": False})
    validate_control_frame({"op": "complete_aside", "turns": []})
    with pytest.raises(ValueError, match="aside_instruction must be a boolean"):
        validate_control_frame({"op": "complete_aside", "turns": [], "aside_instruction": "false"})
    with pytest.raises(ValueError, match="aside_instruction must be a boolean"):
        validate_control_frame({"op": "complete_aside", "turns": [], "aside_instruction": 0})


def test_peer_message_rejects_non_dict_sender() -> None:
    with pytest.raises(ValueError, match="sender must be an object"):
        validate_control_frame({"op": "peer_message", "text": "hi", "sender": ["nope"]})


def test_protocol_version_not_bumped_for_peer_messaging() -> None:
    # The peer_message op is additive; bumping the version for IT would break
    # the opposite compatibility direction (an old client refusing a new
    # registrant). The pin sits at 5 because the canonical frontend-state
    # contract (unified session state) is a genuine wire break that owns that
    # bump — peer messaging still must not move it. If this fails, someone
    # "helpfully" bumped it for an additive op — don't.
    assert PROTOCOL_VERSION == 5


def test_peer_message_is_a_known_entry_kind() -> None:
    # The phone renders peer messages as their own card; the EntryKind literal
    # must include it or the fold produces an invalid entry kind.
    assert "peer_message" in EntryKind.__args__  # type: ignore[attr-defined]


def test_the_ask_wire_carries_every_field_the_picker_reads() -> None:
    """A field the picker reads must survive projection, JSON and rebuild.

    The regression this guards is the whole class, not one field: `recommended`
    and `persist` were declared on `AskQuestion` and simply never carried, so a
    detached session rebuilt a question that had silently lost them.
    """
    question = AskQuestion(
        id="wire-1",
        question="Which migration?",
        options=[
            AskOption(label="Gamma", description="third"),
            AskOption(label="Alpha", description="first"),
            AskOption(label="Beta", description="second"),
        ],
        recommended=2,
    )
    # The validator hoists Beta to index 0 and rewrites recommended to 0.
    assert [option.label for option in question.options] == ["Beta", "Gamma", "Alpha"]
    assert question.recommended == 0

    # A NON-DEFAULT position, so `question_index`/`question_total` are carried
    # values rather than the dataclass defaults `asdict` would emit anyway.
    wire, pending, rebuilt = _round_trip(question, question_index=2, question_total=5)

    assert pending.recommended == 0
    assert wire["recommended"] == 0
    assert rebuilt.recommended == 0
    assert [option.label for option in pending.options] == ["Beta", "Gamma", "Alpha"]
    assert [option["label"] for option in wire["options"]] == ["Beta", "Gamma", "Alpha"]
    assert [option.label for option in rebuilt.options] == ["Beta", "Gamma", "Alpha"]
    # Each description travelled WITH its label, not by position against a
    # re-sorted list.
    assert [(option.label, option.description) for option in rebuilt.options] == [
        ("Beta", "second"),
        ("Gamma", "third"),
        ("Alpha", "first"),
    ]
    assert pending.persist is False
    assert rebuilt.persist is False
    assert pending.secret is False
    assert rebuilt.secret is False

    # -- the anti-vacuity half -------------------------------------------
    #
    # A name-set comparison CANNOT FAIL on its own: `to_json` is `asdict`, so
    # every DECLARED field appears whether or not `ask_pending_request` ever
    # populated it — an unwired field arrives as its default and the names
    # still match. Verified by injecting a defaulted field nobody sets: the
    # name check stayed green through it. So each field is checked for a value
    # genuinely DERIVED from the question, and every field that CANNOT be
    # derived here is named with the reason. An unwired field then fails.
    defaults = {f.name: f.default for f in fields(PendingRequest)}
    derived = {
        "request_id": "wire-1",
        "kind": "ask",
        "title": "Which migration?",
        "options": [
            {"label": "Beta", "description": "second"},
            {"label": "Gamma", "description": "third"},
            {"label": "Alpha", "description": "first"},
        ],
        "recommended": 0,
        "question_index": 2,
        "question_total": 5,
    }
    for name, value in derived.items():
        assert wire[name] == value, f"PendingRequest.{name} did not carry its derived value"
    # `recommended` is the one whose derived value EQUALS its type's zero, so
    # assert it is present and not the field default (None) — the exact trap
    # `isinstance(..., int)` exists for in `ask_pending_request`.
    assert wire["recommended"] == 0 and wire["recommended"] is not defaults["recommended"]

    # The APPROVAL half of the same contract. `ask_pending_request` does not
    # populate the policy keys, Team Bridge flags, or canonical gate descriptors
    # (they are gate-only), so the ask census below cannot derive them; assert
    # them NON-DEFAULT through the same projection, JSON and inbound-rebuild
    # path here, which is where a field dropped by the `known_pending` filter
    # or `_pending_request` enumeration would disappear.
    approval = PendingRequest(
        request_id="wire-approval",
        kind="approval",
        title="Allow bash?",
        approval_mode="ask",
        approval_provenance="session",
        approval_global_mode="auto",
        taint_raised=True,
        bridge_latched=True,
        person_only=True,
        plain_text_detail=True,
        detail_review_required=True,
        bridge_notice="Untrusted Team Bridge content",
        profile_proposal_ids=["pp_0123456789abcdef"],
    )
    approval_payload = SessionProjection(session_id="s1", pid=0, pending=approval).to_json()
    approval_received = _projection_from_json(approval_payload, _record())
    assert approval_received.pending is not None
    assert approval_received.pending.approval_mode == "ask"
    assert approval_received.pending.approval_provenance == "session"
    assert approval_received.pending.approval_global_mode == "auto"
    assert approval_payload["pending"]["approval_global_mode"] == "auto"
    # Team Bridge flags and canonical gate descriptors: host-set on a gate card
    # only. A dropped ``bridge_latched`` or ``person_only`` would let a viewer
    # offer allow-all on a card that must reach a person, so both rebuilds must
    # carry them NON-DEFAULT.
    assert approval_received.pending.taint_raised is True
    assert approval_received.pending.bridge_latched is True
    assert approval_received.pending.person_only is True
    assert approval_received.pending.plain_text_detail is True
    assert approval_received.pending.detail_review_required is True
    assert approval_received.pending.bridge_notice == "Untrusted Team Bridge content"
    assert approval_payload["pending"]["person_only"] is True
    assert approval_payload["pending"]["plain_text_detail"] is True
    assert approval_payload["pending"]["detail_review_required"] is True
    assert approval_payload["pending"]["bridge_notice"] == "Untrusted Team Bridge content"
    approval_from_gate = _pending_request(PendingGateState(**approval_payload["pending"]))
    assert approval_from_gate is not None
    assert approval_from_gate.taint_raised is True
    assert approval_from_gate.bridge_latched is True
    assert approval_from_gate.person_only is True
    assert approval_from_gate.plain_text_detail is True
    assert approval_from_gate.detail_review_required is True
    assert approval_from_gate.bridge_notice == "Untrusted Team Bridge content"
    assert approval_received.pending.profile_proposal_ids == ["pp_0123456789abcdef"]
    assert approval_payload["pending"]["profile_proposal_ids"] == ["pp_0123456789abcdef"]
    assert approval_from_gate.profile_proposal_ids == ["pp_0123456789abcdef"]

    # The fields this question cannot exercise, each with why. `secret` and
    # `persist` are covered non-default by the secret test below, which is the
    # only shape the validator permits them on; `detail` is hardcoded empty by
    # `ask_pending_request` for an ask, so nothing derives it. The approval
    # policy keys, Team Bridge flags, and sparse approval-only descriptors are
    # gate-only and never set on an ask wire — asserted non-default through
    # both approval rebuilds immediately above.
    sparse_approval_only = {
        "person_only",
        "plain_text_detail",
        "detail_review_required",
        "bridge_notice",
        "profile_proposal_ids",
    }
    not_derivable_here = {
        "secret",
        "persist",
        "detail",
        "approval_mode",
        "approval_provenance",
        "approval_global_mode",
        # Team Bridge gate flags: never set on an ask; asserted non-default
        # through both approval rebuilds above.
        "taint_raised",
        "bridge_latched",
        # Canonical gate descriptors and structured Team Bridge notice:
        # approval-only, omitted sparsely on ask/default wires by
        # PendingRequest.to_json, and asserted non-default through both
        # approval rebuilds above.
        *sparse_approval_only,
    }
    assert set(derived) | not_derivable_here == set(defaults), (
        "a PendingRequest field is neither asserted with a derived value nor "
        "listed as underivable; an unwired field would slip through"
    )

    # The same payload through the OTHER rebuild — the frontend-state path the
    # terminal viewer actually uses, whose enumeration is where the real defect
    # lived. A test that only walked the projection would have stayed green
    # through the entire bug.
    from_gate = _pending_request(PendingGateState(**wire))
    assert from_gate is not None
    for name in defaults:
        gate_value = getattr(from_gate, name)
        if name == "options":
            # This rebuild passes the wire's dicts straight through, where the
            # projection rebuild reconstitutes AskOptionWire; compare by
            # content so the check is about FIDELITY, not representation.
            gate_value = [
                (
                    (opt["label"], opt["description"])
                    if isinstance(opt, dict)
                    else (opt.label, opt.description)
                )
                for opt in gate_value
            ]
            expected_value = [(opt.label, opt.description) for opt in pending.options]
        else:
            expected_value = getattr(pending, name)
        assert gate_value == expected_value, (
            f"PendingRequest.{name} survives the projection rebuild but not "
            "`_pending_request`; that enumeration drops anything not named in it"
        )
    assert _ask_question_from_pending(from_gate).recommended == 0

    # A future field added to PendingRequest without a wire value fails here
    # rather than in a user's terminal. Sparsely-emitted approval-only keys are
    # deliberately omitted on the ask wire when default-false/empty and are
    # verified present on the non-default approval wire instead.
    carried = set(wire)
    expected = set(defaults)
    assert carried == expected - sparse_approval_only, (
        "a PendingRequest field is not reaching the ask wire (or a sparsely "
        "omitted approval-only field leaked onto it); a new field needs a wire "
        "value AND a rebuild in _run_ask"
    )
    assert set(approval_payload["pending"]) == expected, (
        "a PendingRequest field is not reaching the approval wire even when "
        "populated non-default"
    )

    # And the harness side, which is where the defect actually lived: the
    # ledger of what the wire deliberately does NOT carry.
    ask_fields = set(AskQuestion.model_fields)
    # `id` is replaced by `request_id` (mapped back via _pending_question_ids);
    # `multi` is DEFERRED — the answer path is single-value end to end, so
    # carrying it would render a picker that discards every answer but the first.
    # `recommended_all` rides with `multi`: the set only exists on a multi-select,
    # which this wire cannot express, so the phone keeps the int contract
    # (`recommended=0`, the first pick) and the set is not carried.
    # `command` is FOLDED into `title` (`mobile.types._title_with_command`)
    # rather than carried as its own slot: the legacy card's readers are old
    # clients that know only `title`, and the field would be invisible to them.
    # `command_target` only steers the desktop's one-click Run, which no legacy
    # card offers, so it is not carried (see
    # test_the_legacy_ask_title_carries_the_suggested_command).
    deliberately_dropped = {"id", "multi", "recommended_all", "command", "command_target"}
    # `question` is the one deliberate RENAME: AskQuestion.question is carried
    # as PendingRequest.title.
    assert ask_fields - deliberately_dropped <= carried | {"question"}, (
        "AskQuestion grew a field the ask wire does not carry; carry it or add "
        "it to deliberately_dropped with the reason"
    )


def test_the_rebuild_does_not_re_hoist_an_already_hoisted_option_list() -> None:
    """`recommended` indexes the list AS CARRIED, so the rebuild must not rotate.

    A rebuild that re-ran the validator's hoist on an already-hoisted list would
    move the badge to the wrong row. Rotating by 0 is the identity today, so
    this passes on the current validator — the test pins it so a future change
    that made the hoist unconditional fails here instead of in a terminal.
    """
    question = AskQuestion(
        id="wire-2",
        question="Which migration?",
        options=[
            AskOption(label="Beta", description="second"),
            AskOption(label="Gamma", description="third"),
            AskOption(label="Alpha", description="first"),
        ],
        recommended=0,
    )

    _, _, rebuilt = _round_trip(question)

    # The ORDER LIST, not options[recommended].label, which would also pass
    # under a rotation that moved everything.
    assert [option.label for option in rebuilt.options] == ["Beta", "Gamma", "Alpha"]
    assert rebuilt.recommended == 0

    # Idempotence: project and rebuild the REBUILT question a second time.
    _, _, twice = _round_trip(rebuilt)
    assert [option.label for option in twice.options] == ["Beta", "Gamma", "Alpha"]
    assert twice.recommended == 0


def test_a_persisted_secret_ask_keeps_its_persist_intent_across_the_wire() -> None:
    """The rebuilt secret question is a faithful copy, flag included.

    This does NOT fix a live data-loss bug and must not claim to: the credential
    promotion reads `question.persist` off the ORIGINAL AskQuestion list held by
    the ask tool in the OWNER process (`builtin.py`'s
    `_report_secret_answers(params.questions, ...)`), not off the viewer's
    rebuilt object, and the picker reads `persist` nowhere. What this pins is
    fidelity of the rebuild: `persist` is a declared field of the question every
    viewer-side consumer sees, so a future viewer-side affordance ("this will be
    saved permanently" on the paste field) reads the truth instead of a default.

    The last two assertions are the load-bearing ones: they cover the version-
    skew guard in `_ask_question_from_pending`. `AskQuestion`'s validator raises
    on both contradictory combinations, `ValidationError` is a `ValueError`, and
    `_run_ask` does not catch `ValueError` — so an unguarded rebuild is not a
    missing badge but a question that never mounts.
    """
    question = AskQuestion(
        id="OPENAI_API_KEY",
        question="Paste your key",
        secret=True,
        persist=True,
    )

    wire, pending, rebuilt = _round_trip(question)

    assert pending.persist is True
    assert wire["persist"] is True
    assert rebuilt.persist is True
    assert rebuilt.secret is True
    assert rebuilt.options == []
    assert rebuilt.recommended is None
    # The secret VALUE has no field on this path and none may be added: only the
    # flag rides.
    assert "value" not in wire
    assert "answer" not in wire

    # A hostile or version-skewed payload: secret with a recommendation.
    hostile = PendingRequest(
        request_id="OPENAI_API_KEY",
        kind="ask",
        title="Paste your key",
        secret=True,
        recommended=0,
        persist=True,
    )
    guarded = _ask_question_from_pending(hostile)
    assert guarded.recommended is None
    assert guarded.secret is True
    assert guarded.persist is True

    # The mirror case: persist without a secret to persist.
    mirrored = PendingRequest(
        request_id="wire-3",
        kind="ask",
        title="Which migration?",
        options=[
            AskOptionWire(label="A", description="a"),
            AskOptionWire(label="B", description="b"),
        ],
        secret=False,
        persist=True,
    )
    assert _ask_question_from_pending(mirrored).persist is False


def test_an_old_ask_payload_without_the_new_keys_still_rebuilds() -> None:
    """NEW viewer / OLD payload is the dangerous skew direction.

    Inbound reconstruction filters to known field names and calls
    `PendingRequest(**pending_kwargs)`, so a payload written before these fields
    existed supplies neither key. The dataclass defaults are the entire
    mitigation — without them this raises TypeError and the ask card crashes.

    The payload is DERIVED from a real projection with the new keys deleted,
    not hand-written: a hand-rolled dict drifts from what an owner actually
    emits (an old owner still sent two options and a real question), and a
    fixture the code never produces proves nothing about the code. Both
    rebuilds are exercised through to the rebuilt `AskQuestion`, because
    stopping at the dataclass would miss a rebuild that cannot construct.
    """
    question = AskQuestion(
        id="old-1",
        question="Which migration?",
        options=[
            AskOption(label="Beta", description="second"),
            AskOption(label="Gamma", description="third"),
        ],
    )
    current = ask_pending_request(request_id=question.id, question=question).to_json()
    # Exactly what a pre-change owner put on the wire: today's frame minus the
    # keys that did not exist yet.
    old_pending = {k: v for k, v in current.items() if k not in {"recommended", "persist"}}
    assert "recommended" not in old_pending and "persist" not in old_pending

    received = _projection_from_json(
        {"session_id": "s1", "pid": 0, "pending": old_pending}, _record()
    )

    assert received.pending is not None
    assert received.pending.recommended is None
    assert received.pending.persist is False
    # Through to the object the picker is handed, on the projection path...
    from_projection = _ask_question_from_pending(received.pending)
    assert from_projection.recommended is None
    assert from_projection.persist is False
    assert [option.label for option in from_projection.options] == ["Beta", "Gamma"]

    # ...and on the frontend-state path, where `PendingGateState` simply has no
    # extras to carry and `_pending_request`'s getattr falls back to the
    # dataclass defaults.
    from_gate = _pending_request(PendingGateState(**old_pending))
    assert from_gate is not None
    assert from_gate.recommended is None
    assert from_gate.persist is False
    rebuilt = _ask_question_from_pending(from_gate)
    assert rebuilt.recommended is None
    assert [option.label for option in rebuilt.options] == ["Beta", "Gamma"]


# ---------------------------------------------------------------------------
# The input-mode annotation (mobile STT, input-mode-v1)
# ---------------------------------------------------------------------------


def test_a_prompt_frame_shape_checks_the_annotation_pair() -> None:
    """A mangled annotation is REFUSED, not dropped: the value is durable."""
    base = {
        "op": "prompt",
        "command_id": "12345678-1234-4678-9234-567812345678",
        "session_id": "s1",
        "text": "hello",
    }
    # Present and valid, present-and-empty (legacy reading), and absent (legacy):
    # all three pass, because absence is exactly what older producers send.
    validate_control_frame({**base, "input_mode": "dictated", "input_path": "provider_stt_radient"})
    validate_control_frame({**base, "input_mode": "mixed"})
    validate_control_frame({**base, "input_mode": ""})
    validate_control_frame(base)

    with pytest.raises(ValueError, match="input_mode"):
        validate_control_frame({**base, "input_mode": "shouted"})
    with pytest.raises(ValueError, match="input_mode"):
        validate_control_frame({**base, "input_mode": 7})
    with pytest.raises(ValueError, match="input_path"):
        validate_control_frame({**base, "input_path": "x" * 200})
    with pytest.raises(ValueError, match="input_path"):
        validate_control_frame({**base, "input_path": ["provider_stt_radient"]})


def test_a_steer_frame_shape_checks_the_annotation_pair_too() -> None:
    frame = {"op": "steer", "text": "more"}
    validate_control_frame({**frame, "input_mode": "typed"})

    with pytest.raises(ValueError, match="input_mode"):
        validate_control_frame({**frame, "input_mode": "yelled"})


def test_continuation_command_round_trips_the_annotation() -> None:
    from local_operator.mobile.types import ContinuationCommand

    payload = {
        "command_id": "12345678-1234-4678-9234-567812345678",
        "session_id": "s1",
        "text": "hello",
        "input_mode": "mixed",
        "input_path": "provider_stt_elevenlabs",
    }
    command = ContinuationCommand.from_json(payload)
    assert command.input_mode == "mixed"
    assert command.input_path == "provider_stt_elevenlabs"
    # The envelope is the immutable identity a retry replays: the annotation
    # must survive the round trip, not be re-derived.
    round_tripped = ContinuationCommand.from_json(command.to_json())
    assert round_tripped.input_mode == "mixed"
    assert round_tripped.input_path == "provider_stt_elevenlabs"


def test_a_legacy_command_payload_reads_as_no_annotation() -> None:
    from local_operator.mobile.types import ContinuationCommand

    command = ContinuationCommand.from_json(
        {
            "command_id": "12345678-1234-4678-9234-567812345678",
            "session_id": "s1",
            "text": "hello",
        }
    )
    assert command.input_mode == ""
    assert command.input_path == ""


def test_a_malformed_annotation_refuses_the_command_payload() -> None:
    from local_operator.mobile.types import ContinuationCommand

    base = {
        "command_id": "12345678-1234-4678-9234-567812345678",
        "session_id": "s1",
        "text": "hello",
    }
    with pytest.raises(ValueError, match="input_mode"):
        ContinuationCommand.from_json({**base, "input_mode": "bogus"})
    with pytest.raises(ValueError, match="input_path"):
        ContinuationCommand.from_json({**base, "input_path": "z" * 200})


#: The spend/context block's wire names, shared by both halves of the round-trip.
_SPEND_CONTEXT_FIELDS = (
    "cumulative_parent_cost",
    "child_costs",
    "subagent_cost",
    "subagent_cost_knowledge",
    "cost_knowledge",
    "context_tokens",
    "context_window",
    "context_is_estimate",
)


def test_the_spend_and_context_block_rides_the_wire_and_defaults_when_absent() -> None:
    """The spend/context fields round-trip, and an ABSENT block invents nothing.

    Additive by construction: a pre-upgrade runtime omits every field and a
    durable rebuild (``_projection_from_json`` filters to the dataclass's known
    fields) must land on the defaults — including ``cost_knowledge``'s
    ``"unknown"`` and an empty ``child_costs`` ("no children", never "children
    cost nothing"). ``None`` survives as ``None``: it is "money we cannot
    state", distinct from the ``0.0`` a synthesised zero would be.
    """
    projection = SessionProjection(session_id="s1", pid=1)
    projection.cumulative_parent_cost = 1.25
    projection.child_costs = {"job-a": 0.5}
    projection.subagent_cost = 2.0
    projection.subagent_cost_knowledge = "partial"
    projection.cost_knowledge = "exact"
    projection.context_tokens = 12_400
    projection.context_window = 200_000
    projection.context_is_estimate = True
    # The published per-channel object (PR-2): a plain dict on the wire, carried
    # as-is — the runtime store serialised it already, so the projection must
    # not re-shape it. Integer micro-USD and the backend's own knowledge rung.
    projection.spend_channels = {
        "version": 1,
        "tracked": True,
        "total_micro": 961_000,
        "knowledge": "partial",
        "by_basis": {"billed": 900_000, "estimated": 61_000},
        "rows": [
            {
                "channel": "inference",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "label": "anthropic/claude-sonnet-5-5",
                "units": 10.0,
                "unit": "calls",
                "amount_micro": 900_000,
                "knowledge": "exact",
                "basis": ["billed"],
            }
        ],
        "pending": {"voice": "pending_owner_append", "calls": 2},
    }

    wire = projection.to_json()
    for name in _SPEND_CONTEXT_FIELDS:
        assert name in wire, name
    assert wire["spend_channels"] == projection.spend_channels

    rebuilt = _projection_from_json(wire, _record())
    assert rebuilt.cumulative_parent_cost == 1.25
    assert rebuilt.child_costs == {"job-a": 0.5}
    assert rebuilt.subagent_cost == 2.0
    assert rebuilt.subagent_cost_knowledge == "partial"
    assert rebuilt.cost_knowledge == "exact"
    assert rebuilt.context_tokens == 12_400
    assert rebuilt.context_window == 200_000
    assert rebuilt.context_is_estimate is True
    assert rebuilt.spend_channels == projection.spend_channels

    absent = {
        key: value
        for key, value in wire.items()
        if key not in _SPEND_CONTEXT_FIELDS and key != "spend_channels"
    }
    default = _projection_from_json(absent, _record())
    assert default.cumulative_parent_cost is None
    assert default.child_costs == {}
    assert default.subagent_cost is None
    assert default.subagent_cost_knowledge is None
    assert default.cost_knowledge == "unknown"
    assert default.context_tokens is None
    assert default.context_window is None
    assert default.context_is_estimate is None
    assert default.spend_channels is None
    # And the None form is POPPED rather than sent as null: absence is the
    # capability proxy (an old daemon never emits the key), so a null would be
    # the false claim that the runtime has a channel ledger and it is empty.
    assert "spend_channels" not in SessionProjection(session_id="s1", pid=1).to_json()


# --- images on an ask answer (ask-attachments-v1) ---------------------------


def _ask_frame(op: str = "ask_respond", **extra: Any) -> dict[str, Any]:
    frame: dict[str, Any] = {"op": op, "ask_id": "a-1", "answers": {"q1": ["x"]}}
    frame.update(extra)
    return frame


def _img(question_id: Any = "q1") -> dict[str, Any]:
    return {"question_id": question_id, "data_b64": "QUJD", "mime_type": "image/png"}


def test_an_ask_answer_frame_without_images_validates_exactly_as_before() -> None:
    validate_control_frame(_ask_frame())
    validate_control_frame(_ask_frame("ask_revise"))
    validate_control_frame(_ask_frame(images=[]))


def test_an_ask_answer_frame_with_well_formed_images_validates() -> None:
    validate_control_frame(_ask_frame(images=[_img(), _img()]))


@pytest.mark.parametrize(
    "images",
    [
        "not a list",
        [None],
        ["str"],
        [{"data_b64": "QUJD", "mime_type": "image/png"}],  # no question_id
        [_img(question_id=3)],  # non-string question_id
        [_img(question_id="")],
        [_img(question_id="q-other")],  # not a question this answer answers
    ],
)
def test_a_malformed_images_list_is_refused_at_the_wire(images: Any) -> None:
    with pytest.raises(ValueError):
        validate_control_frame(_ask_frame(images=images))


@pytest.mark.parametrize("op", ["ask_revise", "ask_decline", "ask_dismiss"])
def test_only_a_first_answer_may_carry_images(op: str) -> None:
    """A revision is text-only (D5); a decline/dismissal has nothing to attach."""
    with pytest.raises(ValueError, match="does not carry images"):
        validate_control_frame(_ask_frame(op, images=[_img()]))
    validate_control_frame(_ask_frame(op, images=[]))


def test_a_valid_rehome_frame_passes_and_every_field_is_required() -> None:
    """``rehome_if_current`` requires a selector, provider and a model field.

    An explicitly empty model field requests the owner's automatic default.

    SHAPE only — whether the pair is servable, whether the old provider is still
    stranded and whether the session is idle are the receiving handle's questions
    (it is the only party that can see its own store and its own work). An empty
    ``expected`` is refused here specifically because it would read as "the
    selection is nothing", which the owner must never be asked to act on.
    """
    frame: dict[str, Any] = {
        "op": "rehome_if_current",
        "req": 1,
        "expected": "radient/auto",
        "provider": "deepseek",
        "model_id": "deepseek-flash",
    }
    validate_control_frame(frame)
    validate_control_frame({**frame, "provider": "google-vertex", "model_id": ""})
    for required in ("expected", "provider", "model_id"):
        missing = {key: value for key, value in frame.items() if key != required}
        with pytest.raises(ValueError, match=rf"^{required} must be"):
            validate_control_frame(missing)
        for invalid in ("   ", 3, None):
            with pytest.raises(ValueError, match=rf"^{required} must be"):
                validate_control_frame({**frame, required: invalid})


@pytest.mark.parametrize("reason", ["answered_in_chat", "moot"])
def test_ask_dismiss_accepts_the_two_reasons(reason: str) -> None:
    validate_control_frame({"op": "ask_dismiss", "ask_id": "a-1", "reason": reason})
    validate_control_frame({"op": "ask_dismiss", "ask_id": "a-1"})  # absent = moot


@pytest.mark.parametrize("reason", ["superseded", "", None, 3])
def test_ask_dismiss_refuses_an_unknown_reason_at_the_wire(reason: Any) -> None:
    with pytest.raises(ValueError, match="reason must be"):
        validate_control_frame({"op": "ask_dismiss", "ask_id": "a-1", "reason": reason})


def test_delivery_validation_accepts_absent_empty_and_each_mode() -> None:
    """``delivery`` mirrors the annotation pair: absent/empty is the legacy read."""
    base = {
        "op": "prompt",
        "command_id": "12345678-1234-4678-9234-567812345678",
        "session_id": "s1",
        "text": "hello",
    }
    validate_control_frame(base)
    validate_control_frame({**base, "delivery": ""})
    validate_control_frame({**base, "delivery": "steer"})
    validate_control_frame({**base, "delivery": "queue"})
    validate_control_frame({**base, "delivery": "both"})
    validate_control_frame({"op": "steer", "text": "more", "delivery": "queue"})

    with pytest.raises(ValueError, match="delivery"):
        validate_control_frame({**base, "delivery": "whenever"})
    with pytest.raises(ValueError, match="delivery"):
        validate_control_frame({**base, "delivery": 9})
    with pytest.raises(ValueError, match="delivery"):
        validate_control_frame({"op": "steer", "text": "more", "delivery": "urgently"})


def test_continuation_command_round_trips_delivery() -> None:
    from local_operator.mobile.types import ContinuationCommand

    payload = {
        "command_id": "12345678-1234-4678-9234-567812345678",
        "session_id": "s1",
        "text": "hello",
        "delivery": "queue",
    }
    command = ContinuationCommand.from_json(payload)
    assert command.delivery == "queue"
    # The envelope is the immutable identity a retry replays: the mode must
    # survive the round trip or a queued retry would arrive as a steer.
    assert ContinuationCommand.from_json(command.to_json()).delivery == "queue"
    for mode in ("", "steer", "both"):
        assert ContinuationCommand.from_json({**payload, "delivery": mode}).delivery == mode


def test_a_legacy_and_steer_command_reads_as_no_delivery() -> None:
    from local_operator.mobile.types import ContinuationCommand

    base = {
        "command_id": "12345678-1234-4678-9234-567812345678",
        "session_id": "s1",
        "text": "hello",
    }
    assert ContinuationCommand.from_json(base).delivery == ""
    assert ContinuationCommand.from_json({**base, "delivery": ""}).delivery == ""


def test_a_malformed_delivery_refuses_the_command_payload() -> None:
    from local_operator.mobile.types import ContinuationCommand

    base = {
        "command_id": "12345678-1234-4678-9234-567812345678",
        "session_id": "s1",
        "text": "hello",
    }
    with pytest.raises(ValueError, match="delivery"):
        ContinuationCommand.from_json({**base, "delivery": "someday"})
    with pytest.raises(ValueError, match="delivery"):
        ContinuationCommand.from_json({**base, "delivery": ["queue"]})


def test_a_recommendation_set_reaches_the_phone_as_the_first_pick_only() -> None:
    """The native phone's `PendingRequest` has no `multi` and no set, so it
    keeps the int contract: `recommended=0`, and no new key on the wire."""
    question = AskQuestion(
        id="wire-2",
        question="Which scopes?",
        options=[AskOption(label=label) for label in ("Gamma", "Alpha", "Beta")],
        multi=True,
        recommended=[2, 0],
    )
    assert question.recommended_all == [0, 1]

    wire, pending, rebuilt = _round_trip(question)

    assert pending.recommended == 0
    assert wire["recommended"] == 0
    assert "recommended_all" not in wire
    assert [option.label for option in rebuilt.options] == ["Beta", "Gamma", "Alpha"]
    assert rebuilt.recommended == 0


def test_the_legacy_ask_title_carries_the_suggested_command() -> None:
    """``ask_pending_request`` is the single-slot card old clients and the
    blocking arm read: ``AskQuestion.command`` would vanish there without the
    title fold."""
    question = AskQuestion(
        id="signin",
        question="Sign in to GitLab first?",
        options=[AskOption(label="Done"), AskOption(label="Skip")],
        command="glab auth login",
    )
    request = ask_pending_request("r1", question)
    assert request.title == "Sign in to GitLab first?\n\nglab auth login"
    # Without one, the title is exactly the question, as before.
    plain = AskQuestion(
        id="signin",
        question="Sign in to GitLab first?",
        options=[AskOption(label="Done"), AskOption(label="Skip")],
    )
    assert ask_pending_request("r1", plain).title == "Sign in to GitLab first?"
