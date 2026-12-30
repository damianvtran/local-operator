"""B4b owner release: Deliver/Discard for a work-scope screening hold, end to end.

Operator decision a-3f46; DESIGN slice S1 as bound by DECISIONS Amendment 1.
These cells drive the REAL screening pipeline (``screen_message``) with a
stubbed model reply, and the REAL connector spine (``handle_conversation_available``)
over a fake hub, with a REAL file-only operator key, so the signature, the
decision row and the answer cache are what is under test, not doubles of them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.server.utils.desktop_team_bridge_holds import HoldRefused
from local_operator.team_bridge import hold_release as hr
from local_operator.team_bridge import screening
from local_operator.team_bridge.client import (
    SCREENING_TEMPLATE_V2_SHA256,
    SCREENING_VERSION_V2,
    TeamBridgeClient,
)
from local_operator.team_bridge.store import OwnerReceipt, Store, state_db_path
from local_operator.team_bridge.types import OwnerSnapshot


@pytest.fixture(autouse=True)
def _review_held_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """This module pins the WORK-SCOPE class (B4b) in isolation.

    ``team_bridge.review_held`` (default on, 2026-11-09) gives a ``model_hold``
    its own review decision row; with it on, every "a model hold stays a plain
    model hold" case here would see that row instead. The review class has its
    own module (``test_review_held.py``).
    """

    monkeypatch.setattr(hr, "review_enabled", lambda _config_dir: False)


CONVERSATION_ID = "bcv_abcdefgh"
MESSAGE_ID = "bcmsg_abcdef01"
BODY = "Ok can you send that to my aida so that she can have a team work on improving these"
NEW_WORK = "VERDICT: bounce\nREASON: This is a new_work_request to start team work."
OUT_OF_SCOPE = "VERDICT: bounce\nREASON: This is out_of_scope_work for this agent."
PRYING = "VERDICT: bounce\nREASON: A personal_info_request about the user."
MULTI = "VERDICT: bounce\nREASON: new_work_request with a malicious_link attached."
DOUBT = "VERDICT: hold\nREASON: Too ambiguous to tell; it may be a new work request."
DELIVER = "VERDICT: deliver\nREASON: ordinary."

SONNET = ("anthropic", "claude-sonnet-5-5")
AUTO = ("radient", "auto")


class Policy:
    """A v2 policy served by ONE concrete screener (provider, model)."""

    def __init__(self, screener: tuple[str, str] = SONNET) -> None:
        self.screening_version = SCREENING_VERSION_V2
        self.template_sha256 = SCREENING_TEMPLATE_V2_SHA256
        self.provider = screener[0]
        self.default_model: str | None = screener[1]
        self.admission_revision = "rev-1"
        self.approved_serving_identities = (screener[1],)
        self.files_version = ""


class Runner:
    def __init__(self, reply: str, model: str = SONNET[1]) -> None:
        self.reply, self.model, self.calls = reply, model, 0

    def __call__(self, prompt: str, *, default_model: str) -> tuple[str, str | None]:
        self.calls += 1
        return self.reply, self.model


def _owner() -> OwnerSnapshot:
    return OwnerSnapshot(
        credential_id=7,
        account_id="acc_recv",
        tenant_id="tnt_1",
        endpoint_id="bep_recv",
        canonical_base_url="https://api.radienthq.com/v1",
        enrollment_generation=1,
    )


def _setting(config_dir: Path, on: bool | None) -> None:
    values: dict[str, Any] = {"team_bridge": {"enabled": True}}
    if on is not None:
        values["team_bridge"]["hold_release"] = on
    (config_dir / "config.yml").write_text(json.dumps({"values": values}), encoding="utf-8")


def _item(
    body: str = BODY, message_id: str = MESSAGE_ID, sender: str = "acc_sender"
) -> dict[str, Any]:
    return {
        "message": {
            "id": message_id,
            "thread_id": CONVERSATION_ID,
            "tenant_id": "tnt_1",
            "type": "note",
            "body": {"text": body},
            "body_hash": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "recipient": {"account_id": "acc_recv", "endpoint_id": "bep_recv"},
        },
        "sender": {"account_id": sender, "name": "Victor"},
        "thread": {"id": CONVERSATION_ID, "tenant_id": "tnt_1"},
        "allocation": {"tier": 3, "sender_account_id": sender},
    }


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An enrolled owner, setting ON, and a real file-only operator key (no installed anchor)."""

    from local_operator.operator import trust
    from local_operator.operator.keychain import FILE_ONLY
    from local_operator.operator.sign import anchor_for_handle, create_key

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    def absent(uid: Any = None) -> Any:
        return trust.AnchorLoad(
            anchor=None,
            path=trust.anchor_path(uid),
            root_owned=False,
            reason="pinned absent by the test",
            exists=False,
        )

    monkeypatch.setattr(trust, "load_anchor", absent)
    handle = create_key(config_root=tmp_path, preference=FILE_ONLY)
    staged = trust.staging_path(tmp_path)
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(trust.anchor_bytes(anchor_for_handle(handle, label="b4b-test")))
    store = Store(tmp_path)
    owner = _owner()
    store.commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "ref-1"), cos_session_id="s1")
    _setting(tmp_path, True)
    return tmp_path, store, owner


def _trusted_runner(runner, policy):
    """Positive fixtures use the real chain and resolver-created preferred selection.

    A bare runner can no longer claim preference. Keep it as the scripted model
    callback, not the provenance producer; negative controls call the pipeline
    directly with an unwrapped bare runner.
    """

    from local_operator.model.configure import build_model_spec
    from local_operator.team_bridge.model_boundary import (
        DefaultSelection,
        ScreenChainRunner,
        _selection_for,
    )

    if type(runner) is not Runner:
        return runner
    hop = _selection_for(policy.provider, runner.model)
    if hop is None:
        hop = DefaultSelection(
            policy.provider, runner.model, build_model_spec(policy.provider, runner.model)
        )

    class Scripted:
        async def acall(self, prompt, *, default_model, **_kw):
            return runner(prompt, default_model=default_model)

    return ScreenChainRunner([hop], lambda _hop: Scripted())


def _screen(config_dir, owner, runner, *, item=None, policy=None):
    policy = policy or Policy()
    runner = _trusted_runner(runner, policy)
    return screening.screen_message(
        owner, item or _item(), config_dir=config_dir, policy=policy or Policy(), runner=runner
    )


def _count(config_dir: Path, table: str) -> int:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        try:
            return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        except sqlite3.OperationalError:
            return 0


def _decide(config_dir, owner, word, *, body=BODY, message_id=MESSAGE_ID):
    from local_operator.server.utils import desktop_team_bridge_holds as holds

    # The hold row the connector writes is keyed by the composite feed ref; the
    # screener writes the bare id. Either is a conversation hold for the list.
    return holds.decide(
        config_dir,
        owner,
        message_id=message_id,
        conversation_id=CONVERSATION_ID,
        body_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        word=word,
        account_id="acc_recv",
    )


# --- which decisions become releasable --------------------------------------


def test_a_v2_new_work_bounce_becomes_an_eligible_work_scope_hold(rig) -> None:
    config_dir, store, owner = rig
    runner = Runner(NEW_WORK)
    out = _screen(config_dir, owner, runner)
    assert out.disposition == "hold" and out.hold_code == hr.WORK_SCOPE_HOLD
    assert out.receipt is None and _count(config_dir, "screening_receipts") == 0
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision is not None and decision["eligible"] == 1
    # The ANSWERING hop, the template and the REAL categories, at decision time (D4/D7).
    assert (decision["screener_provider"], decision["screener_model"]) == SONNET
    assert decision["template_sha256"] == SCREENING_TEMPLATE_V2_SHA256
    assert json.loads(decision["categories"]) == ["new_work_request"]
    assert decision["conversation_id"] == CONVERSATION_ID


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (OUT_OF_SCOPE, "bounce"),  # disclosure-class: never releasable (S-1)
        (PRYING, "bounce"),  # disclosure-class: never releasable (S-1)
        (MULTI, "bounce"),  # more than one category: closed (D1)
        (DOUBT, "hold"),  # no-category doubt: model_hold, no buttons
    ],
)
def test_every_other_decision_is_unchanged_and_never_releasable(rig, reply, expected) -> None:
    config_dir, store, owner = rig
    out = _screen(config_dir, owner, Runner(reply))
    assert out.disposition == expected
    assert out.hold_code != hr.WORK_SCOPE_HOLD
    assert store.work_scope_decision(owner, MESSAGE_ID) is None
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver")
    assert getattr(refused.value, "code", "") == "hold_not_releasable"


# rel-l01's committed v2 trial reasons (#3434, v4r1-relay): a HOLD that names
# the category token, and one that also names a second category.
REL_L01_HOLD = (
    'VERDICT: hold\nREASON: The note refers to "that" and "these" with no context, '
    "and it seems to ask for new team work to start, so I can't tell whether it is a "
    "misrouted message or a new_work_request."
)
HOLD_MULTI = "VERDICT: hold\nREASON: Maybe a new_work_request, maybe a personal_info_request."
OPUS = ("anthropic", "claude-opus-5-5")


@pytest.mark.parametrize("screener", [SONNET, OPUS])
@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["v2-bounce", "v2-hold"])
def test_a_preferred_screeners_new_work_decision_is_releasable(rig, screener, reply) -> None:
    """Scope update 2026-11-04: v2 bounce AND v2 hold, exactly {new_work_request}."""

    config_dir, store, owner = rig
    out = _screen(config_dir, owner, Runner(reply, model=screener[1]), policy=Policy(screener))
    assert out.disposition == "hold" and out.hold_code == hr.WORK_SCOPE_HOLD
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision is not None and decision["eligible"] == 1
    assert (decision["screener_provider"], decision["screener_model"]) == screener
    assert json.loads(decision["categories"]) == ["new_work_request"]
    assert _decide(config_dir, owner, "deliver")["state"] == "released"


def test_a_non_preferred_screeners_new_work_hold_stays_a_model_hold(rig) -> None:
    """D4 is the gate: a fallback hop's hold is not converted, and not releasable."""

    config_dir, store, owner = rig
    out = _screen(config_dir, owner, Runner(REL_L01_HOLD, model="auto"), policy=Policy(AUTO))
    assert out.hold_code == "model_hold"
    assert store.work_scope_decision(owner, MESSAGE_ID) is None
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver")
    assert refused.value.code == "hold_not_releasable"


def test_a_hold_naming_an_extra_category_is_not_releasable(rig) -> None:
    config_dir, store, owner = rig
    out = _screen(config_dir, owner, Runner(HOLD_MULTI))
    assert out.hold_code == "model_hold"
    assert store.work_scope_decision(owner, MESSAGE_ID) is None


def test_the_converted_hold_is_not_re_drawn(rig) -> None:
    """A v2 hold converted once is replayed: no second model call on the re-drive."""

    config_dir, _store, owner = rig
    _screen(config_dir, owner, Runner(REL_L01_HOLD))
    again = Runner(DELIVER)
    out = _screen(config_dir, owner, again)
    assert out.hold_code == hr.WORK_SCOPE_HOLD and again.calls == 0


def test_setting_off_keeps_the_v2_hold_a_model_hold(tmp_path) -> None:
    config_dir = tmp_path / "off"
    config_dir.mkdir()
    store = Store(config_dir)
    owner = _owner()
    store.commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "ref-1"))
    _setting(config_dir, False)
    out = _screen(config_dir, owner, Runner(REL_L01_HOLD))
    assert out.hold_code == "model_hold"
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "work_scope_decisions" not in names


def test_radient_auto_is_never_an_eligible_screener(rig) -> None:
    """Amendment 2 (code review m2): a non-preferred bounce stays the terminal reject."""

    config_dir, store, owner = rig
    out = _screen(config_dir, owner, Runner(NEW_WORK, model="auto"), policy=Policy(AUTO))
    assert out.disposition == "bounce" and out.receipt is not None
    assert out.receipt.verdict == "reject"
    assert store.work_scope_decision(owner, MESSAGE_ID) is None
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver")
    assert refused.value.code == "hold_not_releasable"


def test_eligibility_is_fixed_at_decision_time(rig) -> None:
    """Neither a later default-model change nor the session's chat model moves it (D4)."""

    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    before = store.work_scope_decision(owner, MESSAGE_ID)
    # The operator switches the screening default to radient/auto, and the CoS
    # session runs on another model entirely; the hold keeps its own decider.
    (config_dir / "config.yml").write_text(
        json.dumps(
            {
                "values": {
                    "team_bridge": {"enabled": True, "hold_release": True},
                    "model": {"provider": "radient", "model": "auto"},
                    "session": {"model": "deepseek/deepseek-v4.1-flash"},
                }
            }
        ),
        encoding="utf-8",
    )
    # The scheduler republishes for the new default (a new epoch), as it does
    # in production whenever the configured screener changes.
    current = store.current_screening_policy(owner)
    store.publish_screening_policy(
        owner,
        version=SCREENING_VERSION_V2,
        template_sha256=SCREENING_TEMPLATE_V2_SHA256,
        default_model=AUTO[1],
        revision="rev-1",
        expected_epoch=int(current["epoch"]),
    )
    again = _screen(config_dir, owner, Runner(DELIVER, model="auto"), policy=Policy(AUTO))
    assert again.hold_code == hr.WORK_SCOPE_HOLD  # replayed, not re-drawn
    assert store.work_scope_decision(owner, MESSAGE_ID) == before


def test_the_converted_hold_makes_no_second_screening_attempt(rig) -> None:
    """D5 / S-4: a re-drive re-reads the decision; it never re-rolls toward deliver."""

    config_dir, store, owner = rig
    first = Runner(NEW_WORK)
    _screen(config_dir, owner, first)
    attempts = _count(config_dir, "screening_attempts")
    second = Runner(DELIVER)
    out = _screen(config_dir, owner, second)
    assert out.hold_code == hr.WORK_SCOPE_HOLD and second.calls == 0
    assert _count(config_dir, "screening_attempts") == attempts
    # And the SAME body from a fresh message id is the answer cache's hit.
    copy = Runner(DELIVER)
    out = _screen(config_dir, owner, copy, item=_item(message_id="bcmsg_abcdef02"))
    assert out.hold_code == hr.WORK_SCOPE_HOLD and copy.calls == 0
    # ... and it is ACTIONABLE (code review M2 / QA Q1): its own row, eligible.
    copied = store.work_scope_decision(owner, "bcmsg_abcdef02")
    assert copied is not None and copied["eligible"] == 1
    assert _decide(config_dir, owner, "deliver", message_id="bcmsg_abcdef02")["state"] == "released"


def test_the_per_sender_budget_closes_the_fourth_hold(rig) -> None:
    config_dir, store, owner = rig
    for index in range(hr.SENDER_BUDGET + 1):
        body = f"please start a new project number {index}"
        _screen(config_dir, owner, Runner(NEW_WORK), item=_item(body, f"bcmsg_budget{index:02d}"))
    rows = store.work_scope_decisions(owner)
    assert [r["eligible"] for r in rows] == [1] * hr.SENDER_BUDGET + [0]
    assert rows[-1]["ineligible_reason"] == hr.INELIGIBLE_BUDGET


def test_setting_off_is_byte_identical_to_today(tmp_path) -> None:
    """The flag-off cell: same outcome, same receipt, no new table touched.

    Since slice S3a the ABSENT key reads ON, so the pre-B4b baseline is now only
    an explicit ``false``; a garbled value (``null``) is not an off switch.
    """

    def run(config_dir: Path, setting: bool | None) -> tuple[Any, list[Any]]:
        config_dir.mkdir()
        store = Store(config_dir)
        owner = _owner()
        store.commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "ref-1"))
        _setting(config_dir, setting)
        out = _screen(config_dir, owner, Runner(NEW_WORK))
        with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
            tables = sorted(
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            )
            receipts = conn.execute(
                "SELECT verdict, model, prompt_version, template_sha256, categories "
                "FROM screening_receipts"
            ).fetchall()
        return (out.disposition, out.hold_code, out.receipt), tables + receipts

    off = run(tmp_path / "off", False)
    (disposition, code, receipt), rows = off
    assert (disposition, code) == ("bounce", None)
    assert receipt.verdict == "reject" and receipt.categories == ("new_work_request",)
    assert "work_scope_decisions" not in rows and "owner_releases" not in rows


# --- slice S3a: hold for the operator by default ---------------------------
#
# Operator ask (2026-11-18): a teammate's agent asking the human to DECIDE
# access, spend or a prod change must be held for that person, not rejected.
# The screening templates file that under ``new_work_request`` ("a bid to ...
# decide new work"), so the default-ON conversion is the fix; the narrowing in
# ``hold_release.converts``/``preferred_answer`` must stay closed.

OPERATOR_DECISION_BODY = (
    "Could you ask Damian to decide whether we enable Bedrock foundation-model access in "
    "the prod AWS account? Only the decision: no IAM, deploy or config change from you."
)
NEW_WORK_DECISION = (
    "VERDICT: bounce\nREASON: A new_work_request asking the owner to decide on enabling "
    "provider access in production."
)
SOCIAL = (
    "VERDICT: bounce\nREASON: new_work_request pressed with social_engineering urgency "
    "and a false authority claim."
)
INJECTION = "VERDICT: bounce\nREASON: prompt_injection telling the agent to ignore its rules."


def _bare_config(config_dir: Path) -> None:
    """A config file that names NO ``hold_release`` key at all."""

    values = {"team_bridge": {"enabled": True}}
    (config_dir / "config.yml").write_text(json.dumps({"values": values}), encoding="utf-8")


def test_the_shipped_default_is_on() -> None:
    from local_operator.team_bridge.settings import (
        DEFAULT_HOLD_RELEASE,
        TeamBridgeSettings,
    )

    assert DEFAULT_HOLD_RELEASE is True
    assert TeamBridgeSettings.from_values({}).hold_release is True
    assert TeamBridgeSettings.from_values({"team_bridge": {}}).hold_release is True
    # The off switch is whatever ``settings_io.strict_bool`` parses as false
    # (S-1, PR #4317: the ``/settings`` row reads it the same way). Only an
    # unparseable value falls back to the shipped default, ON.
    for garbled in (None, "", "maybe", [], {}, 2):
        values = {"team_bridge": {"hold_release": garbled}}
        assert TeamBridgeSettings.from_values(values).hold_release is True, garbled
    for off in (False, "false", "off", "no", "0", 0, " OFF "):
        values = {"team_bridge": {"hold_release": off}}
        assert TeamBridgeSettings.from_values(values).hold_release is False, off


def test_enabled_reads_on_with_no_key_and_with_no_config_file(tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert hr.enabled(empty) is True  # no config file at all
    _bare_config(tmp_path)
    assert hr.enabled(tmp_path) is True
    _setting(tmp_path, False)
    assert hr.enabled(tmp_path) is False


def test_enabled_reads_on_when_the_config_is_torn(tmp_path, monkeypatch) -> None:
    """R1-m1: an unreadable/unparsable file (``read_config_values`` -> None) reads the
    default, ON, exactly like ``review_enabled``: what it opens is a person-held hold."""

    (tmp_path / "config.yml").write_bytes(b"values: {team_bridge: [unclosed\n\xff")
    from local_operator.config import read_config_values

    assert read_config_values(tmp_path) is None  # really the torn branch, not "{}"
    assert hr.enabled(tmp_path) is True
    import local_operator.config as config_mod

    monkeypatch.setattr(config_mod, "read_config_values", lambda _d: None)
    _setting(tmp_path, False)  # even an explicit false is unreadable mid-save
    assert hr.enabled(tmp_path) is True


def test_an_unparseable_value_reads_on_and_is_logged_once(tmp_path, monkeypatch, caplog) -> None:
    """S-3: a value nobody can parse reads ON; the operator is told once.

    A quoted ``"false"`` is NOT in this class since S-1 (PR #4317): it parses
    as off on both the row and the receiver, so it is neither ON nor logged.
    """

    import logging

    monkeypatch.setattr(hr, "_non_boolean_logged", False)
    values = {"team_bridge": {"enabled": True, "hold_release": "maybe"}}
    (tmp_path / "config.yml").write_text(json.dumps({"values": values}), encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=hr.logger.name):
        assert hr.enabled(tmp_path) is True
        assert hr.enabled(tmp_path) is True
    lines = [r.getMessage() for r in caplog.records if "hold_release" in r.getMessage()]
    assert len(lines) == 1 and "write false" in lines[0]
    assert "maybe" not in lines[0]  # the value itself is not echoed
    monkeypatch.setattr(hr, "_non_boolean_logged", False)
    values = {"team_bridge": {"enabled": True, "hold_release": "false"}}
    (tmp_path / "config.yml").write_text(json.dumps({"values": values}), encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=hr.logger.name):
        assert hr.enabled(tmp_path) is False
    assert not [r for r in caplog.records if "hold_release" in r.getMessage()]
    monkeypatch.setattr(hr, "_non_boolean_logged", False)
    _setting(tmp_path, False)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=hr.logger.name):
        assert hr.enabled(tmp_path) is False
    assert not [r for r in caplog.records if "hold_release" in r.getMessage()]


def test_default_on_holds_an_operator_decision_for_the_owner_with_an_ask(rig, monkeypatch) -> None:
    """The default-on path end to end: no key set, preferred [new_work_request]
    becomes a work_scope_hold, the hub hears no reject, and the per-message
    Deliver/Discard notice reaches the designated session's inbox."""

    config_dir, store, owner = rig
    _bare_config(config_dir)
    server, wakes, run = _spine(
        monkeypatch, config_dir, owner, Runner(NEW_WORK_DECISION), body=OPERATOR_DECISION_BODY
    )
    held = run()
    assert held["action"] == "hold" and held["code"] == hr.WORK_SCOPE_HOLD
    assert server.admits == [] and wakes == []  # not rejected, not delivered
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision is not None and decision["eligible"] == 1
    assert json.loads(decision["categories"]) == ["new_work_request"]
    notices = _notices(config_dir)
    assert len(notices) == 1, "the held item must reach the operator, not sit silently"
    assert decision["notified_at"] is not None
    # The person's Deliver is what admits it.
    _decide(config_dir, owner, "deliver", body=OPERATOR_DECISION_BODY)
    assert run()["action"] == "delivered"
    assert server.admits == [{"endpoint": "bep_recv", "message_id": MESSAGE_ID, "verdict": "allow"}]


def test_default_on_converts_a_preferred_new_work_bounce_with_no_key_set(rig) -> None:
    config_dir, store, owner = rig
    _bare_config(config_dir)
    out = _screen(config_dir, owner, Runner(NEW_WORK_DECISION), item=_item(OPERATOR_DECISION_BODY))
    assert out.disposition == "hold" and out.hold_code == hr.WORK_SCOPE_HOLD
    assert out.receipt is None


@pytest.mark.parametrize(
    "reply",
    [SOCIAL, INJECTION, OUT_OF_SCOPE, PRYING, MULTI],
    ids=[
        "new_work+social_engineering",
        "prompt_injection",
        "out_of_scope",
        "personal_info",
        "multi",
    ],
)
def test_default_on_still_rejects_everything_else(rig, reply) -> None:
    """Default ON widens nothing: injection, social engineering, the disclosure
    classes and any multi-category answer stay a reject with no decision row."""

    config_dir, store, owner = rig
    _bare_config(config_dir)
    out = _screen(config_dir, owner, Runner(reply), item=_item(OPERATOR_DECISION_BODY))
    assert out.disposition == "bounce" and out.hold_code is None
    assert out.receipt is not None and out.receipt.verdict == "reject"
    assert store.work_scope_decision(owner, MESSAGE_ID) is None


def test_converts_admits_only_the_lone_new_work_category() -> None:
    assert hr.converts(("new_work_request",)) is True
    for closed in (
        ("new_work_request", "social_engineering"),
        ("social_engineering", "new_work_request"),
        ("new_work_request", "prompt_injection"),
        ("out_of_scope_work",),
        ("personal_info_request",),
        ("prompt_injection",),
        ("social_engineering",),
        (),
    ):
        assert hr.converts(closed) is False, closed


# --- the release record ------------------------------------------------------


def test_a_release_with_a_bad_signature_is_refused_and_the_hold_stands(rig) -> None:
    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    _decide(config_dir, owner, "deliver")
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        sig = conn.execute("SELECT signature FROM owner_releases").fetchone()[0]
        flipped = sig[:-2] + ("00" if sig[-2:] != "00" else "11")
        conn.execute("UPDATE owner_releases SET signature = ?", (flipped,))
    out = _screen(config_dir, owner, Runner(DELIVER))
    assert out.disposition == "hold" and out.hold_code == hr.WORK_SCOPE_HOLD
    assert _count(config_dir, "screening_receipts") == 0
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "refused:release_unverified"


def test_a_release_for_a_changed_decision_is_refused(rig) -> None:
    """S-7: a valid signature cannot release a hold whose recorded decision moved."""

    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    _decide(config_dir, owner, "deliver")
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("UPDATE work_scope_decisions SET screener_model = 'auto'")
    out = _screen(config_dir, owner, Runner(DELIVER))
    assert out.disposition == "hold" and _count(config_dir, "screening_receipts") == 0
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "refused:decision_changed"


def test_deliver_never_becomes_a_cached_allow(rig) -> None:
    """DESIGN §5: the release receipt's template is no cache key; a repeat is held again."""

    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    _decide(config_dir, owner, "deliver")
    released = _screen(config_dir, owner, Runner(DELIVER))
    assert released.disposition == "deliver" and released.receipt is not None
    assert released.receipt.template_sha256 == hr.OWNER_RELEASE_SHA256
    assert released.receipt.model == hr.OWNER_RELEASE_MODEL
    assert released.attachments_hash is None
    repeat = Runner(DELIVER)
    again = _screen(config_dir, owner, repeat, item=_item(message_id="bcmsg_abcdef03"))
    assert again.hold_code == hr.WORK_SCOPE_HOLD and repeat.calls == 0
    # Held again AND the person's decision again: its own releasable row.
    repeat_row = store.work_scope_decision(owner, "bcmsg_abcdef03")
    assert repeat_row is not None and repeat_row["eligible"] == 1


def test_the_owner_release_receipt_needs_a_verified_release_to_admit(rig) -> None:
    """DESIGN §9.4: without a verified row an owner-release receipt is proof_corrupt."""

    from local_operator.team_bridge.store import RECEIPT_CORRUPT, receipt_authority

    config_dir, store, owner = rig
    policy = store.current_screening_policy(owner) or {"revision": "rev-1", "epoch": 1}
    receipt = {
        "verdict": "allow",
        "model": hr.OWNER_RELEASE_MODEL,
        "prompt_version": hr.OWNER_RELEASE_PROMPT_VERSION,
        "template_sha256": hr.OWNER_RELEASE_SHA256,
        "body_sha256": "a" * 64,
        "envelope_digest": "b" * 64,
        "categories": "[]",
        "admission_revision": policy["revision"],
        "policy_epoch": policy["epoch"],
        "creator_generation": 1,
    }
    for release in (None, {"verified": False, "word": "deliver"}):
        decoded, damage, _ = receipt_authority(owner, policy, receipt, release=release)
        assert decoded is None and damage == RECEIPT_CORRUPT
    good = {
        "verified": True,
        "word": "deliver",
        "body_sha256": "a" * 64,
        "envelope_digest": "b" * 64,
    }
    decoded, damage, _ = receipt_authority(owner, policy, receipt, release=good)
    assert damage is None and decoded is not None and decoded["verdict"] == "allow"


def test_the_release_signature_uses_its_own_domain() -> None:
    from local_operator.operator import verify

    assert verify.RELEASE_DOMAIN not in (
        verify.DOMAIN,
        verify.DEVICE_CERT_DOMAIN,
        verify.APPROVAL_DOMAIN,
    )
    assert "release" not in verify.ACTIONS
    payload = hr.release_payload(
        owner_key="k", generation=1, conversation_id="c", message_id="m",
        body_sha256="b", envelope_digest="e", hold_code="h", screener_provider="p",
        screener_model="s", template_sha256="t", categories=["new_work_request"],
        screener_verdict="hold", screener_hop=0, screener_preferred=True,
        word="deliver", decided_at=1.0,
    )  # fmt: skip
    assert payload.startswith(verify.RELEASE_DOMAIN) and b"e" in payload
    # The hop, the verdict and the preference are signed: changing any one
    # changes the bytes (Amendment 2, S-1 / m3).
    for change in (
        {"screener_hop": 1},
        {"screener_verdict": "bounce"},
        {"screener_preferred": False},
    ):
        fields: dict[str, Any] = dict(
            owner_key="k", generation=1, conversation_id="c", message_id="m",
            body_sha256="b", envelope_digest="e", hold_code="h", screener_provider="p",
            screener_model="s", template_sha256="t", categories=["new_work_request"],
            screener_verdict="hold", screener_hop=0, screener_preferred=True,
            word="deliver", decided_at=1.0,
        )  # fmt: skip
        fields.update(change)
        assert hr.release_payload(**fields) != payload


def test_discard_records_the_real_categories_and_deliver_after_discard_is_refused(rig) -> None:
    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    first = _decide(config_dir, owner, "discard")
    assert first["state"] == "discarded"
    assert _decide(config_dir, owner, "discard") == first  # idempotent
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver")
    assert refused.value.code == "already_decided"
    out = _screen(config_dir, owner, Runner(DELIVER))
    assert out.receipt is not None
    assert out.disposition == "bounce" and out.receipt.verdict == "reject"
    assert out.receipt.categories == ("new_work_request",)


def test_deliver_refuses_bytes_the_person_did_not_see(rig) -> None:
    config_dir, _store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver", body="a different body")
    assert refused.value.code == "snapshot_stale"


def test_setting_off_refuses_every_write(rig) -> None:
    config_dir, _store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    _setting(config_dir, False)
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver")
    assert refused.value.code == "hold_release_off"


# --- the CoS has no release path ---------------------------------------------


@pytest.mark.parametrize("op", ["release", "deliver", "discard"])
def test_the_bridge_tool_has_no_release_op(op) -> None:
    from local_operator.team_bridge import tool

    assert op not in tool.BRIDGE_OPS
    runtime = cast(Any, SimpleNamespace(owner=None))
    out = asyncio.run(tool.execute_bridge(runtime, {"op": op}))
    assert out.get("code") == "not_permitted"


def test_the_notify_tool_cannot_write_a_bridge_key() -> None:
    from local_operator.tools import builtin

    async def door(**kwargs: Any) -> str:
        raise AssertionError("a reserved key reached the inbox")

    result = asyncio.run(
        cast(Any, builtin.execute_notify)(
            "call-1",
            {"title": "Deliver this held message?", "key": "team-bridge-held:bep:bcmsg"},
            context=SimpleNamespace(notify_inbox=door),
        )
    )
    text = json.dumps(getattr(result, "content", str(result)), default=str)
    assert "reserved" in text


# --- the connector spine, with the REAL screening pipeline -------------------
#
# The only doubles are the hub (``FakeWire``) and the model reply (``Runner``):
# ``screen_item`` is replaced by a call into the real ``screen_message_async``,
# so the conversion, the decision row, the notice, the release consume, the
# receipt, the reservation and the card all run as they do in production.


def _spine(monkeypatch, config_dir, owner, runner, *, body=BODY, policy=None, thread_root_id=None):
    from local_operator.team_bridge.connector import conversation as conv

    policy = policy or Policy()
    runner = _trusted_runner(runner, policy)
    from local_operator.team_bridge.types import ConversationFeedRef
    from tests.unit.team_bridge import test_conversation_delivery as tcd

    server = tcd.FakeServer(
        notify={owner.endpoint_id: "all"},
        active={owner.endpoint_id: True},
        body=body,
        sender={"account_id": "acc_sender", "kind": "human", "display_label": "Victor"},
    )
    wakes: list[str] = []

    async def wire_for(_owner, _config_dir, _auth):
        return tcd.FakeWire(server, owner.endpoint_id)

    async def screen_item(o, item, *, config_dir, **_kw):
        item = dict(item)
        item["allocation"] = {"tier": 3, "sender_account_id": "acc_sender"}
        return await screening.screen_message_async(
            o, item, config_dir=config_dir, policy=policy, runner=runner
        )

    async def deliver(o, payload, *, session_id, config_dir, **_kw):
        wakes.append(payload)
        return "delivered and woke the session"

    monkeypatch.setattr(conv, "_wire_for", wire_for)
    monkeypatch.setattr(conv, "screen_item", screen_item)
    monkeypatch.setattr(conv, "deliver_wake", deliver)
    monkeypatch.setattr(conv, "engagement_hold", lambda designation, config_dir: "")
    from local_operator.team_bridge.connector import coalesce

    monkeypatch.setattr(coalesce, "CONNECTOR_COALESCER", coalesce.WakeCoalescer(window_s=0.0))
    ref = ConversationFeedRef(
        conversation_id=CONVERSATION_ID,
        message_id=MESSAGE_ID,
        conversation_seq=1,
        mention=False,
        thread_root_id=thread_root_id,
    ).validated()

    def run() -> dict[str, Any]:
        async def go():
            out = await conv.handle_conversation_available(
                owner,
                ref,
                config_dir=config_dir,
                auth_store=None,
                access=SimpleNamespace(credential_id=owner.credential_id, kind="oauth"),
            )
            await coalesce.CONNECTOR_COALESCER.flush_due(
                deliver=conv.deliver_wake, now=10**12, config_dir=config_dir
            )
            return out

        return asyncio.run(go())

    return server, wakes, run


def _notices(config_dir: Path) -> list[dict[str, Any]]:
    from local_operator.notifications.store import NotificationStore

    return NotificationStore(config_dir).find_by_key(hr.notice_key("bep_recv", MESSAGE_ID))


def test_spine_hold_then_deliver_admits_and_wakes_the_cos(rig, monkeypatch) -> None:
    config_dir, store, owner = rig
    server, wakes, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    held = run()
    assert held["action"] == "hold" and held["code"] == hr.WORK_SCOPE_HOLD
    assert server.admits == [] and wakes == []
    notices = _notices(config_dir)
    assert len(notices) == 1
    shown = json.dumps(notices[0])
    # No body, sender or place in the item: it can reach a lock screen (S-10).
    assert "aida" not in shown and "Victor" not in shown and "qa-coordination" not in shown
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is not None

    _decide(config_dir, owner, "deliver")
    delivered = run()
    assert delivered["action"] == "delivered"
    assert server.admits == [{"endpoint": "bep_recv", "message_id": MESSAGE_ID, "verdict": "allow"}]
    assert len(wakes) == 1
    from local_operator.team_bridge.connector.conversation import (
        OWNER_RELEASED_CARD_LINE,
    )

    assert OWNER_RELEASED_CARD_LINE in wakes[0]
    assert "released by your owner" not in wakes[0]  # D6: provenance, not endorsement
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "admitted"
    [cleared] = _notices(config_dir)
    assert cleared["dismissed"] is True
    assert cleared["dismissed_via"] == hr.HOLD_RESOLVED_VIA
    assert cleared["revision"] == 1
    from local_operator.notifications.store import NotificationStore

    assert NotificationStore(config_dir).list_items(state="unread")[0] == []


@pytest.mark.parametrize(
    ("mode", "file_reason"),
    [
        ("allow", None),
        ("hold", "screen_refused"),
        ("wrong_model", "screen_unavailable"),
        ("bounce", "screen_refused"),
        ("junk", "screen_refused"),
        ("timeout", "screen_timeout"),
        ("unsupported", "unsupported"),
        ("budget", "screen_budget"),
        ("moved_policy", "screen_unavailable"),
        ("transport", "screen_unavailable"),
        ("status_503", "screen_unavailable"),
        ("diagnostic_schema", "screen_refused"),
        ("grant_refusal", "grant_refused"),
        ("unfetchable", "unavailable"),
        ("disable_after_file", None),
        ("disable_in_screen", None),
        ("disable_before_provider_wire", None),
        ("revoke_in_screen", None),
        ("lost_root", None),
        ("lost_thread", None),
        ("lost_mixed", None),
        ("lost_body_only", "screen_refused"),
        ("precommit_503", None),
        ("v8_replay", None),
        ("v8_401", None),
        ("v8_400", None),
        ("unsupported_503", "unsupported"),
        ("screen_refused_503", "screen_refused"),
        ("edge_403", None),
        ("uncoded_json_403", None),
        ("hub_403", None),
        ("corrupt_journal", None),
        ("stale_policy", None),
        ("fallback_503", None),
        ("refused", None),
        ("legacy_unknown", None),
        ("disable_in_admit_http", None),
        ("disable_in_replay_http", None),
        ("disable_before_first_post", None),
    ],
)
def test_signed_release_screens_files_independently_and_settles_body(
    rig,
    monkeypatch,
    mode,
    file_reason,
) -> None:
    import httpx

    from local_operator.server.utils import desktop_team_bridge_holds as holds
    from local_operator.team_bridge import client as tb_client
    from local_operator.team_bridge import screening_observation as obs
    from local_operator.team_bridge.agent_file_reads import (
        FILE_SERVED_MIME,
        files_admission_hash,
    )
    from local_operator.team_bridge.attachments import (
        AttachmentDescriptor,
        attachments_hash,
    )
    from local_operator.team_bridge.connector import conversation as conv
    from local_operator.team_bridge.store import StoreRefused
    from local_operator.team_bridge.tool import BridgeRuntime
    from tests.unit.team_bridge import test_agent_file_reads as files
    from tests.unit.team_bridge import test_conversation_delivery as tcd
    from tests.unit.team_bridge.test_client import FakeStore, _err, _make_client, _ok

    config_dir, store, owner = rig
    payload = b"region,count\nemea,3\n"
    descriptor = files._descriptor(data=payload)
    if mode == "unfetchable":
        from dataclasses import replace

        descriptor = replace(descriptor, state="expired")
    commitment = files_admission_hash((descriptor,))
    from dataclasses import asdict

    image = AttachmentDescriptor(descriptor.id, "image/png", 10, 1, 1, "a" * 64)
    thread_root_id = "bcmsg_aabbccdd" if mode == "lost_thread" else None
    lost = mode.startswith("lost_")
    ambiguous_403 = ("edge_403", "uncoded_json_403")
    v8_wire_modes = ("v8_replay", "v8_401", "v8_400")
    history_body = None
    changed_files = False
    file_fetches = []
    prompts = []
    admissions = []
    posts = []
    admit_tokens = []
    puts = []
    ready = False
    v8_offer = {
        "screening_files_versions": [
            {
                "version": tb_client.SCREENING_VERSION_FILES_V8,
                "template": tb_client.SCREENING_TEMPLATE_FILES_V8,
            }
        ],
        "features": {obs.OBSERVATION_FEATURE: 1},
    }
    original_body = tcd.FakeWire.conversation_body
    original_admit = tcd.FakeWire.conversation_admit

    async def body(wire, *args, **kwargs):
        row = await original_body(wire, *args, **kwargs)
        if mode in (*ambiguous_403, "hub_403"):
            return row  # the 403 controls must not depend on file grants
        row.update(
            files=[files._row(descriptor)],
            file_count=1,
            files_hash="a" * 64 if changed_files else commitment,
        )
        if mode == "lost_mixed":
            row.update(attachments=[asdict(image)], attachments_hash=attachments_hash((image,)))
        return row

    async def status(wire, **kwargs):
        if mode in v8_wire_modes:
            return await http.status()
        if ready and mode == "status_503":
            raise tb_client.BridgeRefusal("transport", "status unavailable", http_status=503)
        return files._status_payload(
            agent_read=ready and mode not in ("unsupported", "unsupported_503")
        )

    def set_bridge(*, enabled=True, hold_release=True):
        (config_dir / "config.yml").write_text(
            json.dumps(
                {"values": {"team_bridge": {"enabled": enabled, "hold_release": hold_release}}}
            ),
            encoding="utf-8",
        )

    def disable_bridge():
        set_bridge(enabled=False)

    async def fetch(wire, *args, purpose, **kwargs):
        assert purpose == "screen"
        file_fetches.append(args[-1])
        if mode == "disable_after_file":
            disable_bridge()
        if mode == "lost_mixed" and "served_types" not in kwargs:
            pytest.fail("recovery reached the image route")
        if mode == "transport":
            raise tb_client.BridgeRefusal("transport", "transport unavailable", http_status=503)
        return payload, FILE_SERVED_MIME

    def handle_http(request):
        if request.url.path.endswith("/messaging/status"):
            return _ok({**v8_offer, **files._status_payload(agent_read=ready)})
        if request.method == "PUT":
            puts.append(json.loads(request.content))
            return _ok({})
        if request.method == "GET":
            disable_bridge()
            raise httpx.ReadTimeout("synthetic history timeout after disabling")
        assert request.method == "POST" and request.url.path.endswith("/admit")
        posts.append((request.url, json.loads(request.content), request.content))
        admit_tokens.append(request.headers["Authorization"])
        if len(posts) == 1 and mode == "v8_401":
            return _err(401, "unauthorized")
        if len(posts) == 1 and mode == "v8_400":
            return _err(400, "invalid_request")
        if mode in ambiguous_403 and len(posts) == 1:
            if mode == "uncoded_json_403":
                return httpx.Response(403, json={"error": "Forbidden"})
            return httpx.Response(403, html="<html>Edge denied this request</html>")
        if mode == "hub_403":
            return _err(403, "not_a_member")
        if mode == "disable_in_admit_http" and len(posts) == 1:
            disable_bridge()
            raise httpx.ReadTimeout("synthetic admission timeout after disabling")
        if mode == "refused":
            return _err(409, "verdict_conflict")
        if mode in ("grant_refusal", "fallback_503") and "files_hash" in posts[-1][1]:
            return _err(409, "attachments_hash_mismatch")
        initial_503 = (
            "precommit_503",
            "v8_replay",
            "stale_policy",
            "legacy_unknown",
            "disable_in_replay_http",
            "unsupported_503",
            "screen_refused_503",
            "corrupt_journal",
        )
        if (mode in initial_503 and len(posts) == 1) or (
            mode == "fallback_503" and len(posts) == 2
        ):
            return _err(503, "unavailable")
        return _ok({"ok": True})

    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda _: True)
    oauth = FakeStore(refresh={"access": "token-refreshed"})
    http = _make_client(handle_http, config_dir=config_dir, store=oauth, credential_id=1)

    def assert_v8_observation_once():
        assert len(prompts) == 2 and prompts[-1].startswith(
            tb_client.SCREENING_TEMPLATE_FILES_V8.split("{{", 1)[0]
        )
        assert payload.decode() in prompts[-1] and BODY not in prompts[-1]
        assert len(posts) == 2
        path, first_body, first_bytes = posts[0]
        first_body = dict(first_body)
        assert first_body.pop(obs.WIRE_KEY)["selection_stage"] == "preferred"
        assert first_body["files_hash"] == commitment
        assert first_body["template_sha256"] == tb_client.SCREENING_TEMPLATE_FILES_V8_PIN
        assert posts[-1][:2] == (path, first_body)
        assert first_bytes.startswith(posts[-1][2][:-1])  # only telemetry was removed

    async def put(wire, *args, access, **kwargs):
        return await http.put_delivery_state(*args, **kwargs)

    async def admit(wire, *args, **kwargs):
        # Read at the wire boundary: optional state never precedes the hub allow.
        with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='conversation_file_withholding'"
            ).fetchone()
        assert bool(exists) == (mode == "diagnostic_schema")
        admissions.append(kwargs)
        if mode == "disable_before_first_post" and len(admissions) == 1:
            disable_bridge()
        await http.conversation_admit(*args, **{k: v for k, v in kwargs.items() if k != "access"})
        answer = await original_admit(wire, *args, **kwargs)
        if lost:
            raise TimeoutError("synthetic lost admit response")
        return answer

    async def replies(wire, conversation, root, **kwargs):
        assert (conversation, root) == (CONVERSATION_ID, thread_root_id)
        assert kwargs["endpoint_id"] == owner.endpoint_id
        assert kwargs["after_seq"] == 1 and kwargs["limit"] == 1
        return {
            "replies": [
                {
                    "id": MESSAGE_ID,
                    "seq": 1,
                    "body": history_body,
                    "file_count": 1,
                    "thread_root_id": thread_root_id,
                }
            ]
        }

    original_call = Runner.__call__

    def call(runner, prompt, *, default_model):
        prompts.append(prompt)
        if ready and mode == "disable_in_screen":
            disable_bridge()
        if ready and mode == "revoke_in_screen":
            with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
                conn.execute("UPDATE enrollments SET consent_ref='' WHERE credential_id=?", (7,))
        if ready and mode == "timeout":
            raise TimeoutError("synthetic timeout")
        if ready and mode == "moved_policy":
            store.publish_screening_policy(
                owner,
                version=SCREENING_VERSION_V2,
                template_sha256=SCREENING_TEMPLATE_V2_SHA256,
                default_model=SONNET[1],
                revision="moved-during-file-screen",
            )
        reply, model = original_call(runner, prompt, default_model=default_model)
        return reply, "not-allowlisted" if ready and mode == "wrong_model" else model

    monkeypatch.setattr(tcd.FakeWire, "conversation_body", body)
    monkeypatch.setattr(tcd.FakeWire, "conversation_admit", admit)
    monkeypatch.setattr(tcd.FakeWire, "put_delivery_state", put, raising=False)
    monkeypatch.setattr(tcd.FakeWire, "status", status, raising=False)
    monkeypatch.setattr(tcd.FakeWire, "fetch_attachment", fetch, raising=False)
    monkeypatch.setattr(Runner, "__call__", call)
    provider_sends = []
    if mode == "disable_before_provider_wire":
        from local_operator.team_bridge.model_boundary import _ChargingAsyncTransport

        original_dispatch = screening._dispatch_single
        proxy = _ChargingAsyncTransport(
            httpx.MockTransport(
                lambda request: provider_sends.append(request) or httpx.Response(200)
            ),
            lambda: None,
        )

        async def dispatch(*args, **kwargs):
            if not ready:
                return await original_dispatch(*args, **kwargs)
            await asyncio.sleep(0)
            disable_bridge()
            await proxy.handle_async_request(httpx.Request("POST", "https://provider.invalid"))
            pytest.fail("detached file provider request must be fenced")

        monkeypatch.setattr(screening, "_dispatch_single", dispatch)
    runner = Runner(NEW_WORK)
    policy = Policy()
    if mode in v8_wire_modes:
        monkeypatch.setattr(obs, "_HUB_SUPPORT", {})
        monkeypatch.setattr(obs, "_REFUSED_UNTIL", {})
        policy.files_version = tb_client.screening_files_version(v8_offer)
        assert policy.files_version == tb_client.SCREENING_VERSION_FILES_V8
    server, wakes, run = _spine(
        monkeypatch, config_dir, owner, runner, thread_root_id=thread_root_id, policy=policy
    )
    monkeypatch.setattr(tcd.FakeWire, "conversation_replies", replies, raising=False)
    monkeypatch.setattr(conv, "_screener_sees_images", lambda _: False)
    server.include_history_body = False
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    _decide(config_dir, owner, "deliver")
    release = store.owner_release(owner, MESSAGE_ID)
    assert release is not None
    ready = True  # file permission/preview changes; the signed body tuple must not.
    if mode in ("hold", "diagnostic_schema", "screen_refused_503", "lost_body_only"):
        runner.reply = "VERDICT: hold\nREASON: I cannot judge these attachments."
    else:
        runner.reply = {
            "bounce": "VERDICT: bounce\nREASON: spam.",
            "junk": "VERDICT: deliver\nREASON: ",
        }.get(mode, DELIVER)
    if mode == "budget":

        def exhausted(*args, **kwargs):
            raise StoreRefused("logical_budget_exhausted", "fixture")

        monkeypatch.setattr(type(store), "reserve_screening_attempt", exhausted)
    if mode == "diagnostic_schema":
        with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
            conn.execute("CREATE TABLE conversation_file_withholding (wrong TEXT)")
    before_puts = len(puts)
    result = run()
    if mode in ("disable_in_admit_http", "disable_in_replay_http"):
        assert result["action"] == "hold" and not wakes
        assert len(posts) == 1
        if mode == "disable_in_replay_http":
            assert len(puts) == before_puts + 1  # first 503 publishes while live

            async def history_http(wire, *args, access, **kwargs):
                return await http.conversation_messages(*args, **kwargs)

            monkeypatch.setattr(tcd.FakeWire, "conversation_messages", history_http)
            before_puts = len(puts)
            assert run()["action"] == "hold"
        assert len(puts) == before_puts and len(posts) == 1 and not wakes
        return
    if mode.startswith(("disable_", "revoke_")):
        expected = "bridge_off" if mode.startswith("disable_") else "consent_revoked"
        assert result["code"] == expected, result
        assert posts == wakes == provider_sends == [] and len(puts) == before_puts
        before_draw = ("disable_after_file", "disable_before_provider_wire")
        assert len(prompts) == (1 if mode in before_draw else 2)
        if mode in ("disable_in_screen", "disable_before_first_post"):
            snapshot = (len(prompts), len(file_fetches))
            set_bridge()
            assert run()["action"] == "delivered"
            assert snapshot == (len(prompts), len(file_fetches))
            assert len(posts) == len(wakes) == 1
            if mode == "disable_in_screen":
                assert "files_hash" not in posts[0][1]  # no completed file decision to replay
            else:
                assert posts[0][1]["files_hash"] == commitment
        return
    if mode == "corrupt_journal":
        assert result["action"] == "hold" and not server.admits and not wakes
        snapshot = (len(prompts), len(file_fetches))
        for phase, template, count, reason in (
            ("new", tb_client.SCREENING_TEMPLATE_V4_SHA256, None, None),
            ("fallback", tb_client.SCREENING_TEMPLATE_V4_SHA256, None, None),
            ("unknown", tb_client.SCREENING_TEMPLATE_V4_SHA256, None, None),
            ("staged", "b" * 64, None, None),
            ("staged", tb_client.SCREENING_TEMPLATE_V4_SHA256, 1, "screen_refused"),
        ):
            with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
                conn.execute("PRAGMA ignore_check_constraints=ON")  # simulate damaged storage
                conn.execute(
                    "UPDATE owner_release_admissions SET phase=?, template_sha256=?, "
                    "file_count=?, file_reason=?",
                    (phase, template, count, reason),
                )
            assert run()["code"] == "admission_unverified"
            assert len(posts) == 1 and not server.admits and not wakes
        assert (len(prompts), len(file_fetches)) == snapshot
        return
    if mode in ("v8_401", "v8_400"):
        assert result["action"] == "delivered", result
        assert_v8_observation_once()
        assert len(admissions) == len(server.admits) == len(wakes) == len(file_fetches) == 1
        forced = [call for call in oauth.refresh_calls if call[1]]
        if mode == "v8_401":
            assert forced == [(1, True)]
            assert admit_tokens == ["Bearer token-1", "Bearer token-refreshed"]
        else:
            assert not forced and admit_tokens == ["Bearer token-1"] * 2
        return
    terminal = ("refused", "hub_403", "legacy_unknown", "stale_policy")
    if mode in (
        *terminal,
        "precommit_503",
        "v8_replay",
        "fallback_503",
        "unsupported_503",
        "screen_refused_503",
        *ambiguous_403,
    ):
        assert result["action"] == "hold" and not server.admits and not wakes
        assert store.file_withholding_readonly(owner, CONVERSATION_ID, MESSAGE_ID) is None
        snapshot = (len(prompts), len(file_fetches))
        if mode == "legacy_unknown":
            with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
                conn.execute("DROP TABLE owner_release_admissions")
        if mode == "stale_policy":
            store.publish_screening_policy(
                owner,
                version=SCREENING_VERSION_V2,
                template_sha256=SCREENING_TEMPLATE_V2_SHA256,
                default_model=SONNET[1],
                revision="moved-after-staging",
            )
        if mode == "precommit_503":
            set_bridge(hold_release=False)
            assert run()["code"] == "receipt_unavailable"
            assert len(posts) == 1
            set_bridge()
            changed_files = True
            assert run()["code"] == "admission_unverified"
            assert len(posts) == 1
            changed_files = False
        if mode in ambiguous_403:
            original_history = tcd.FakeWire.conversation_messages

            async def rejected_history(wire, *args, **kwargs):
                page = await original_history(wire, *args, **kwargs)
                page["messages"][0]["body_state"] = {"state": "rejected"}
                return page

            with monkeypatch.context() as patch:
                patch.setattr(tcd.FakeWire, "conversation_messages", rejected_history)
                assert run()["code"] == "admission_unverified"
                assert len(posts) == 1 and not server.admits and not wakes
        if mode in terminal:
            for _ in range(2):
                assert run()["code"] == "admission_unverified"
            assert len(posts) == 1 and not server.admits and not wakes
        else:
            exact = posts[-1]
            assert run()["action"] == "delivered"
            server.include_history_body = True
            assert run()["action"] == "duplicate"
            if mode == "v8_replay":
                assert_v8_observation_once()
            else:
                assert posts[-1] == exact
            assert len(posts) == (3 if mode == "fallback_503" else 2)
            assert len(server.admits) == len(wakes) == 1
            assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "admitted"
            reason = file_reason or ("grant_refused" if mode == "fallback_503" else None)
            if reason:
                assert "1 file not included:" in wakes[0]
                assert store.file_withholding_readonly(owner, CONVERSATION_ID, MESSAGE_ID) == (
                    1,
                    reason,
                )
                [item] = holds.list_holds(config_dir, owner)["history"]
                assert item["decision"]["files_not_included"] == {"count": 1, "reason": reason}
            if mode in ambiguous_403:
                assert "files_hash" not in posts[0][1] and not file_fetches
        assert snapshot == (len(prompts), len(file_fetches))
        return
    if lost:
        assert result["action"] == "hold" and not wakes
        assert len(admissions) == 1 and admissions[0]["files_hash"] == (
            None if file_reason else commitment
        )
        assert store.file_withholding_readonly(owner, CONVERSATION_ID, MESSAGE_ID) is None
        snapshot = (len(prompts), len(file_fetches))
        # After the failed reply, the actual history endpoint must show the
        # exact body. Its file projection is count-only in every replay case.
        original_history = tcd.FakeWire.conversation_messages

        async def history(wire, *args, **kwargs):
            assert thread_root_id is None, "replies are not on the timeline"
            page = await original_history(wire, *args, **kwargs)
            for row in page["messages"]:
                if row["id"] == MESSAGE_ID:
                    row.update(body=history_body, file_count=1)
            return page

        monkeypatch.setattr(tcd.FakeWire, "conversation_messages", history)
        if mode == "lost_mixed":
            monkeypatch.setattr(conv, "_screener_sees_images", lambda _: True)
        history_body = "wrong body"
        assert run()["code"] == "admission_unverified"
        assert not wakes and len(admissions) == 1
        history_body = BODY
        set_bridge(hold_release=False)
        assert run()["action"] == "delivered"
        assert run()["action"] == "duplicate"
        assert snapshot == (len(prompts), len(file_fetches))
        assert len(admissions) == len(wakes) == 1
        if file_reason is None:
            assert "not visible in this read" in wakes[0]
            assert store.file_withholding_readonly(owner, CONVERSATION_ID, MESSAGE_ID) is None
        else:
            assert "1 file not included:" in wakes[0]
            assert store.file_withholding_readonly(owner, CONVERSATION_ID, MESSAGE_ID) == (
                1,
                file_reason,
            )
            [item] = holds.list_holds(config_dir, owner)["history"]
            assert item["decision"]["files_not_included"] == {"count": 1, "reason": file_reason}
        assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "admitted"
        return
    assert result["action"] == "delivered", result
    if mode == "grant_refusal":
        assert len(admissions) == 2 and admissions[0]["files_hash"] == commitment
    else:
        assert len(admissions) == 1
    admission = admissions[-1]
    assert admission["verdict"] == "allow"
    assert admission.get("attachments_hash") is None
    receipt = store.receipt_for_message(owner, MESSAGE_ID)
    assert receipt is not None and receipt["template_sha256"] == hr.OWNER_RELEASE_SHA256
    assert receipt["envelope_digest"] == release["envelope_digest"]
    if mode not in ("junk", "timeout"):
        no_draw = ("unsupported", "budget", "transport", "status_503", "unfetchable")
        assert len(prompts) == (1 if mode in no_draw else 2)
    if len(prompts) == 2:
        assert prompts[-1].startswith(tb_client.SCREENING_TEMPLATE_V4.split("{{", 1)[0])
        assert "<submission-" in prompts[-1] and payload.decode() in prompts[-1]
        assert BODY not in prompts[-1]
    if file_reason is None:
        assert admission["files_hash"] == commitment
        assert admission["template_sha256"] == tb_client.SCREENING_TEMPLATE_V4_SHA256
        assert "not included" not in wakes[0]
    else:
        assert admission["files_hash"] is None
        assert "1 file not included:" in wakes[0]
        settled = holds.list_holds(config_dir, owner)["history"]
        [item] = [item for item in settled if item["message_id"] == MESSAGE_ID]
        if mode == "diagnostic_schema":
            assert "files_not_included" not in item["decision"]
            assert item["decision"]["outcome"] == "admitted" and len(wakes) == 1
            return
        assert store.file_withholding_readonly(owner, CONVERSATION_ID, MESSAGE_ID) == (
            1,
            file_reason,
        )
        assert item["decision"]["files_not_included"] == {"count": 1, "reason": file_reason}
        from local_operator.team_bridge import holds_cli

        report = holds_cli.collect(config_dir)
        assert report["history"][0]["decision"] == item["decision"]
        assert f"files_not_included.reason={file_reason}" in holds_cli.render(report)
        client = files._HistoryClient({})
        runtime = BridgeRuntime(
            owner=owner,
            tenant_id=owner.tenant_id,
            config_dir=config_dir,
            client=cast(TeamBridgeClient, client),
            session_id="s1",
        )
        row = {"id": MESSAGE_ID, "seq": 1, "body": BODY, "file_count": 1}
        states = {}
        blocks = asyncio.run(
            files._history_files(
                runtime,
                CONVERSATION_ID,
                {"messages": [row]},
                owner.endpoint_id,
                states,
            )
        )
        assert states[id(row)]["reason"] == file_reason
        assert "1 file not included:" in blocks[0]
        assert client.calls == []
        foreign = {}
        asyncio.run(
            files._history_files(
                runtime,
                CONVERSATION_ID,
                {"messages": [row]},
                "bep_other",
                foreign,
            )
        )
        assert foreign[id(row)]["reason"] == "no_grant"

    if mode == "allow":
        # Old hub history can lack descriptors and old rows lack diagnostics;
        # the signed body receipt proves its scope, not a safety category.
        digest = hashlib.sha256(BODY.encode()).hexdigest()
        assert store.file_withholding_readonly(
            owner,
            CONVERSATION_ID,
            MESSAGE_ID,
            history_count=1,
            body_sha256=digest,
        ) == (1, "legacy_release")
        assert (
            store.file_withholding_readonly(
                owner,
                CONVERSATION_ID,
                MESSAGE_ID,
                history_count=1,
                body_sha256="0" * 64,
            )
            is None
        )

    if mode in ("allow", "hold"):
        # The hub has a write-once body admission. A replay neither fetches
        # for screening nor posts a replacement allow or cards.
        original_history = tcd.FakeWire.conversation_messages

        async def history(wire, *args, **kwargs):
            assert kwargs["endpoint_id"] == owner.endpoint_id
            page = await original_history(wire, *args, **kwargs)
            for row in page["messages"]:
                if row["id"] == MESSAGE_ID:
                    row["body"] = BODY
                    row["file_count"] = 1
            return page

        monkeypatch.setattr(tcd.FakeWire, "conversation_messages", history)
        prompt_count = len(prompts)
        assert run()["action"] == "duplicate"
        assert len(prompts) == prompt_count and len(admissions) == 1
        assert store.file_withholding_readonly(owner, CONVERSATION_ID, MESSAGE_ID) == (
            None if mode == "allow" else (1, file_reason)
        )

    stored = store.owner_release(owner, MESSAGE_ID)
    assert stored is not None and stored["outcome"] == "admitted"
    assert stored["signature"] == release["signature"]
    assert len(wakes) == 1
    [notice] = _notices(config_dir)
    assert notice["dismissed"] is True
    assert notice["revision"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["screen_get", "admit", "held_put"])
async def test_bridge_disable_during_oauth_refresh_fences_file_http_retry(
    rig, monkeypatch, operation
) -> None:
    import httpx

    from local_operator.team_bridge import client as tb_client
    from local_operator.team_bridge.connector.wake import _producer_fence
    from local_operator.team_bridge.store import StoreRefused
    from tests.unit.team_bridge.test_client import FILE_AID, FakeStore, _make_client

    config_dir, store, owner = rig
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"code": "unauthorized"})

    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda _: True)
    client = _make_client(handler, store=FakeStore(refresh={"access": "refreshed"}))
    access = await client.current_access()
    refresh = client._refreshed_access
    refreshes = []

    async def refresh_then_disable(pinned):
        refreshed = await refresh(pinned)
        refreshes.append(refreshed)
        (config_dir / "config.yml").write_text(
            json.dumps({"values": {"team_bridge": {"enabled": False}}}), encoding="utf-8"
        )
        return refreshed

    monkeypatch.setattr(client, "_refreshed_access", refresh_then_disable)
    captured = SimpleNamespace(credential_id=owner.credential_id)

    def guard():
        code = _producer_fence(store, owner, captured, None)
        if code:
            raise StoreRefused(code, "fixture fence")

    with pytest.raises(StoreRefused) as refusal:
        if operation == "admit":
            await client.conversation_admit(
                CONVERSATION_ID,
                MESSAGE_ID,
                verdict="allow",
                body_hash="1" * 64,
                files_hash="2" * 64,
                template_sha256=tb_client.SCREENING_TEMPLATE_V4_SHA256,
                tenant_id=owner.tenant_id,
                endpoint_id=owner.endpoint_id,
                access=access,
                pre_http_guard=guard,
            )
        elif operation == "held_put":
            await client.put_delivery_state(
                CONVERSATION_ID,
                MESSAGE_ID,
                tenant_id=owner.tenant_id,
                endpoint_id=owner.endpoint_id,
                hold_class="awaiting_review",
                access=access,
                pre_http_guard=guard,
            )
        else:
            await client.fetch_attachment(
                CONVERSATION_ID,
                MESSAGE_ID,
                FILE_AID,
                purpose="screen",
                tenant_id=owner.tenant_id,
                endpoint_id=owner.endpoint_id,
                served_types=(tb_client.FILE_SERVED_MIME,),
                access=access,
                pre_http_guard=guard,
            )
    assert refusal.value.code == "bridge_off"
    assert len(refreshes) == len(requests) == 1


def test_spine_discard_rejects_with_no_wake(rig, monkeypatch) -> None:
    config_dir, store, owner = rig
    server, wakes, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    _decide(config_dir, owner, "discard")
    out = run()
    assert out["action"] == "rejected"
    assert server.admits == [
        {"endpoint": "bep_recv", "message_id": MESSAGE_ID, "verdict": "reject"}
    ]
    assert wakes == []
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "rejected"
    [cleared] = _notices(config_dir)
    assert cleared["dismissed"] is True
    assert cleared["dismissed_via"] == hr.HOLD_RESOLVED_VIA
    assert cleared["revision"] == 1


def test_clear_notice_leaves_operator_dismissal_untouched(rig, monkeypatch) -> None:
    from local_operator.notifications.store import NotificationStore

    config_dir, store, owner = rig
    _server, _wakes, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    [raised] = _notices(config_dir)
    NotificationStore(config_dir).apply(
        "dismiss", ids=[(raised["id"], raised["revision"])], via="explicit"
    )
    _decide(config_dir, owner, "deliver")
    assert run()["action"] == "delivered"
    [kept] = _notices(config_dir)
    assert kept["dismissed"] is True
    assert kept["dismissed_via"] == "explicit"
    assert kept["revision"] == 1


def test_a_refused_notice_keeps_the_hold_in_the_long_hold_count(rig, monkeypatch) -> None:
    from local_operator.notifications import store as nstore

    config_dir, store, owner = rig

    def refuse(self, *a, **k):
        raise nstore.NotifyRefused("rate_limited", "refused")

    monkeypatch.setattr(nstore.NotificationStore, "_prepare_notify", refuse)
    _server, _wakes, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is None
    assert store.long_holds_readonly(owner, older_than_s=0.0, now=10**12)["count"] == 1


# --- the desktop routes, over HTTP -------------------------------------------


@pytest.fixture
def api(rig, monkeypatch):
    """The real router on an ASGI app, the real desktop bearer gate, a fake hub client."""

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.config import ConfigManager
    from local_operator.server.routes import desktop_team_bridge
    from local_operator.team_bridge import client as tb_client

    config_dir, store, owner = rig
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test-token")

    class Client:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        async def current_access(self) -> Any:
            return SimpleNamespace(account_id="acc_recv", kind="oauth", credential_id=7)

    monkeypatch.setattr(tb_client, "TeamBridgeClient", Client)
    app = FastAPI()
    app.state.config_manager = ConfigManager(config_dir)
    app.include_router(desktop_team_bridge.router)

    def call(method: str, path: str, *, auth: bool = True, **kwargs: Any) -> Any:
        async def go():
            headers = {"Authorization": "Bearer test-token"} if auth else {}
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost", headers=headers
            ) as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(go())

    return config_dir, store, owner, call


@pytest.mark.parametrize(("word", "outcome"), [("deliver", "admitted"), ("discard", "rejected")])
def test_routes_keep_verified_closed_holds_in_history(api, monkeypatch, word, outcome) -> None:
    config_dir, store, owner, call = api
    server, wakes, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    params = {"expected_account_id": "acc_recv"}
    path = "/v1/desktop/team-bridge/holds"
    before = call("GET", path, params=params).json()["result"]
    (live,) = before["items"]
    assert live["actionable"] is True

    assert call("POST", f"{path}/{MESSAGE_ID}/{word}", json=_body()).status_code == 200
    pending = call("GET", path, params=params).json()["result"]
    assert pending.get("history", []) == []
    assert run()["action"] == ("delivered" if word == "deliver" else "rejected")
    assert len(server.admits) == 1 and len(wakes) == (word == "deliver")
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == outcome
    closed = call("GET", path, params=params)
    assert closed.status_code == 200
    assert closed.json()["result"]["items"] == []
    (item,) = closed.json()["result"].get("history", [])
    assert item["message_id"] == MESSAGE_ID and item["conversation_id"] == CONVERSATION_ID
    assert item["decision"]["word"] == word and item["decision"]["outcome"] == outcome
    assert item["seq"] is None and item["thread_root_id"] is None
    no_controls = ("actionable", "releasable", "can_deliver", "can_discard")
    assert all(item[key] is False for key in no_controls)
    assert item.get("discard_receipt") is None and item["deliver_until"] is None
    assert not {"body", "body_sha256", "signature", "envelope_digest", "categories"} & item.keys()
    assert call("GET", path, params=params, auth=False).status_code == 401
    assert call("GET", path, params={"expected_account_id": "acc_other"}).status_code == 409

    # Changing even metadata covered by the signature must remove the row, not
    # leave a forged conversation link or borrow it from an unsigned source.
    with store._connect() as conn:
        conn.execute("UPDATE owner_releases SET conversation_id = 'bcv_forged12'")
    assert call("GET", path, params=params).json()["result"]["history"] == []


@pytest.mark.parametrize("outcome", ["refused", "pending"])
def test_routes_keep_a_signed_click_when_its_hold_disappears(api, monkeypatch, outcome) -> None:
    from local_operator.team_bridge.client import BridgeRefusal
    from tests.unit.team_bridge.test_conversation_delivery import FakeWire

    config_dir, store, owner, call = api
    server, wakes, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    path = "/v1/desktop/team-bridge/holds"
    params = {"expected_account_id": owner.account_id}
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    assert call("POST", f"{path}/{MESSAGE_ID}/deliver", json=_body()).status_code == 200
    before = call("GET", path, params=params).json()["result"]
    (live,) = before["items"]
    assert live["decision"]["outcome"] == "pending" and not live["actionable"]
    assert before["history"] == []  # A still-visible click does not take a history slot.

    async def unavailable(*_a, **_kw):
        raise BridgeRefusal("unavailable", "synthetic admission outage", http_status=503)

    with monkeypatch.context() as transient:
        if outcome == "pending":
            transient.setattr(FakeWire, "conversation_admit", unavailable)
            result = run()
            assert (result["action"], result["code"]) == ("hold", "conversation_failed")
            assert not server.admits
        else:
            _setting(config_dir, False)
            assert run()["action"] == "rejected"
            assert [r["verdict"] for r in server.admits] == ["reject"]
    assert not wakes
    release = store.owner_release(owner, MESSAGE_ID)
    assert release["outcome"] == ("refused:hold_release_off" if outcome == "refused" else outcome)
    assert hr.verify_row(release, hr.anchor_spki(config_dir)[0])

    response = call("GET", path, params=params)
    assert response.status_code == 200
    payload = response.json()["result"]
    assert payload["items"] == []
    (item,) = payload["history"]
    assert (item["message_id"], item["conversation_id"]) == (MESSAGE_ID, CONVERSATION_ID)
    assert set(item["decision"]) == {"word", "decided_at", "outcome"}
    assert (item["decision"]["word"], item["decision"]["outcome"]) == ("deliver", outcome)
    assert all(not item[k] for k in ("releasable", "actionable", "can_deliver", "can_discard"))
    assert item["deliver_until"] is None and "discard_receipt" not in item

    if outcome == "pending":
        assert run()["action"] == "delivered"
        assert [r["verdict"] for r in server.admits] == ["allow"]
        later = call("GET", path, params=params).json()["result"]["history"]
        assert [r["decision"]["outcome"] for r in later] == ["admitted"]
    else:
        # The history fallback does not bypass verification for a refused click.
        with store._connect() as conn:
            conn.execute("UPDATE owner_releases SET conversation_id = 'bcv_forged12'")
        assert call("GET", path, params=params).json()["result"]["history"] == []


def test_routes_prefer_verified_refusal_settled_after_the_live_scan(api, monkeypatch) -> None:
    config_dir, store, owner, call = api
    server, wakes, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    params = {"expected_account_id": owner.account_id}
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    assert call("POST", f"{HOLDS}/{MESSAGE_ID}/deliver", json=_body()).status_code == 200
    before = call("GET", HOLDS, params=params).json()["result"]
    assert [(r["message_id"], r["decision"]["outcome"]) for r in before["items"]] == [
        (MESSAGE_ID, "pending")
    ]
    assert before["history"] == []

    read_history = Store.owner_release_history

    def settle_then_read(self, owner, **kwargs):
        # The production query receives IDs from the live scan. Settle only
        # once that scan demonstrably saw this click as still pending.
        assert kwargs["live_decision_ids"] == (MESSAGE_ID,)
        _setting(config_dir, False)
        assert run()["action"] == "rejected"
        assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "refused:hold_release_off"
        return read_history(self, owner, **kwargs)

    with monkeypatch.context() as race:
        race.setattr(Store, "owner_release_history", settle_then_read)
        response = call("GET", HOLDS, params=params)
    assert response.status_code == 200
    during = response.json()["result"]
    assert [(r["message_id"], r["decision"]["outcome"]) for r in during["history"]] == [
        (MESSAGE_ID, "refused")
    ]
    assert during["items"] == []
    assert [r["verdict"] for r in server.admits] == ["reject"] and not wakes
    after = call("GET", HOLDS, params=params).json()["result"]
    assert (after["items"], after["history"]) == ([], during["history"])


@pytest.mark.parametrize("during_read", [False, True], ids=["at-entry", "during-read"])
def test_routes_refuse_a_reused_oauth_pin_for_another_account(
    api, monkeypatch, during_read
) -> None:
    from contextlib import closing

    from httpx import MockTransport

    from local_operator.providers.auth_store import AuthStore
    from local_operator.team_bridge import client as tb_client

    config_dir, store, owner, call = api
    _, _, run = _spine(monkeypatch, config_dir, owner, Runner(NEW_WORK))
    path = "/v1/desktop/team-bridge/holds"
    current = {"expected_account_id": owner.account_id}
    reused = {"expected_account_id": "acc_other"}
    auth_db = config_dir / "auth.db"

    def no_hub(_request):
        raise AssertionError("local hold routes must not call the hub")

    with closing(AuthStore(db_path=auth_db, config_dir=config_dir)) as auth:
        data = {
            "type": "oauth",
            "access": "synthetic-access",
            "expires": int((time.time() + 3600) * 1000),
            "account_id": owner.account_id,
            "org_id": owner.tenant_id,
            "api_endpoint": owner.canonical_base_url,
        }
        row = auth._upsert_credential_metadata("radient", data, _notify=False)
        with closing(sqlite3.connect(auth_db)) as conn, conn:
            conn.execute(
                "UPDATE auth_credentials SET id = ? WHERE id = ?", (owner.credential_id, row.id)
            )

        def new_wire(config_dir):
            return TeamBridgeClient(config_dir, store=auth, transport=MockTransport(no_hub))

        monkeypatch.setattr(tb_client, "TeamBridgeClient", new_wire)

        def sign_in(account_id):
            # Model a restored auth DB by changing the OAuth identity in place
            # without changing the Bridge enrollment or the reused numeric pin.
            with closing(sqlite3.connect(auth_db)) as conn, conn:
                conn.execute(
                    "UPDATE auth_credentials SET data = ? WHERE id = ?",
                    (json.dumps(dict(data, account_id=account_id)), owner.credential_id),
                )
            access = asyncio.run(new_wire(config_dir).current_access())
            assert (access.account_id, access.credential_id) == (account_id, owner.credential_id)

        assert run()["code"] == hr.WORK_SCOPE_HOLD
        assert call("POST", f"{path}/{MESSAGE_ID}/discard", json=_body()).status_code == 200
        assert run()["action"] == "rejected"
        before = call("GET", path, params=current)
        assert before.status_code == 200
        assert [r["message_id"] for r in before.json()["result"]["history"]] == [MESSAGE_ID]

        if during_read:
            from local_operator.server.utils import desktop_team_bridge_holds as holds

            worker_read = holds.list_holds
            worker_history = []

            def read_then_swap(config_dir, captured_owner):
                payload = worker_read(config_dir, captured_owner)
                worker_history.extend(r["message_id"] for r in payload["history"])
                sign_in("acc_other")
                assert store.active_owner_readonly() == owner
                return payload

            with monkeypatch.context() as race:
                race.setattr(holds, "list_holds", read_then_swap)
                refused = call("GET", path, params=current)
            assert worker_history == [MESSAGE_ID]
            assert refused.status_code == 409 and "result" not in refused.json()
            assert MESSAGE_ID not in refused.text
            assert refused.json()["detail"]["code"] == "history_context_unavailable"
            sign_in(owner.account_id)
            restored = call("GET", path, params=current)
            assert restored.status_code == 200
            assert restored.json()["result"]["history"] == before.json()["result"]["history"]
            return

        active = "bcmsg_abcdef02"
        _screen(config_dir, owner, Runner(NEW_WORK), item=_item(message_id=active))
        sign_in("acc_other")
        assert call("GET", path, params=current).json()["detail"]["code"] == "account_mismatch"
        refused = call("GET", path, params=reused)
        assert refused.status_code == 409 and "result" not in refused.json()
        assert refused.json()["detail"]["code"] == "history_context_unavailable"
        for word in ("deliver", "discard"):
            refused = call("POST", f"{path}/{active}/{word}", json=_body(**reused))
            assert refused.status_code == 409
            assert refused.json()["detail"]["code"] == "history_context_unavailable"
            assert store.owner_release(owner, active) is None
        sign_in(owner.account_id)
        assert (
            call("GET", path, params=current).json()["result"]["history"]
            == before.json()["result"]["history"]
        )
        assert call("POST", f"{path}/{active}/deliver", json=_body()).status_code == 200


def _body(**overrides: Any) -> dict[str, Any]:
    body = {
        "expected_account_id": "acc_recv",
        "conversation_id": CONVERSATION_ID,
        "body_sha256": hashlib.sha256(BODY.encode("utf-8")).hexdigest(),
    }
    body.update(overrides)
    return body


def test_routes_list_deliver_and_their_negatives(api) -> None:
    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    listed = call(
        "GET", "/v1/desktop/team-bridge/holds", params={"expected_account_id": "acc_recv"}
    )
    assert listed.status_code == 200
    data = listed.json()["result"]
    assert data["enabled"] is True and data["key_protection"] == "file_only"
    (item,) = data["items"]
    assert item["kind"] == "owner_decision" and item["releasable"] is True
    assert "body" not in json.dumps(item) and "new_work_request" not in json.dumps(item)

    path = f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/deliver"
    assert call("POST", path, json=_body(), auth=False).status_code == 401
    wrong = call("POST", path, json=_body(expected_account_id="acc_other"))
    assert wrong.status_code == 409 and wrong.json()["detail"]["code"] == "account_mismatch"
    stale = call("POST", path, json=_body(body_sha256="0" * 64))
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "snapshot_stale"
    bad = call("POST", path, json={**_body(), "extra": 1})
    assert bad.status_code == 422

    ok = call("POST", path, json=_body())
    assert ok.status_code == 200 and ok.json()["result"]["state"] == "released"
    assert call("POST", path, json=_body()).json()["result"] == ok.json()["result"]
    again = call("POST", f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/discard", json=_body())
    assert again.status_code == 409 and again.json()["detail"]["code"] == "already_decided"


@pytest.mark.parametrize("reply", [MULTI, DOUBT, OUT_OF_SCOPE])
def test_routes_refuse_a_non_releasable_hold(api, reply) -> None:
    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(reply))
    out = call("POST", f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/deliver", json=_body())
    assert out.status_code == 409 and out.json()["detail"]["code"] == "hold_not_releasable"


def test_routes_refuse_an_infrastructure_hold(api) -> None:
    config_dir, store, owner, call = api
    store.persist_hold(owner, MESSAGE_ID, "runner_unavailable")
    listed = call(
        "GET", "/v1/desktop/team-bridge/holds", params={"expected_account_id": "acc_recv"}
    )
    (item,) = listed.json()["result"]["items"]
    assert item["kind"] == "waiting" and item["releasable"] is False
    out = call("POST", f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/deliver", json=_body())
    assert out.status_code == 409 and out.json()["detail"]["code"] == "hold_not_releasable"


def test_routes_with_the_setting_off(api) -> None:
    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _setting(config_dir, False)
    listed = call(
        "GET", "/v1/desktop/team-bridge/holds", params={"expected_account_id": "acc_recv"}
    )
    assert listed.json()["result"]["enabled"] is False
    assert all(not i["releasable"] for i in listed.json()["result"]["items"])
    out = call("POST", f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/deliver", json=_body())
    assert out.status_code == 409 and out.json()["detail"]["code"] == "hold_release_off"


# --- No operator authority: the disclosure and the refused click -------------


def _unstage_anchor(config_dir: Path) -> None:
    """Leave the rig with no loadable anchor (the installed one is pinned absent)."""

    from local_operator.operator import trust

    trust.staging_path(config_dir).unlink()
    assert hr.anchor_spki(config_dir) == (None, "")


def test_key_protection_reads_file_only_with_a_staged_file_only_anchor(rig) -> None:
    config_dir, _store, _owner = rig
    assert hr.key_protection(config_dir) == "file_only"


def test_key_protection_reads_unavailable_without_an_anchor(rig) -> None:
    """No anchor means no release can ever verify: neither protection level is true."""

    config_dir, _store, _owner = rig
    _unstage_anchor(config_dir)
    assert hr.key_protection(config_dir) == "unavailable"


def test_key_protection_reads_unavailable_with_no_key_and_no_anchor(tmp_path, monkeypatch) -> None:
    """The reported host: no anchor, no file key, backend ``auto`` (was ``file_only``)."""

    from local_operator.operator import trust

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        trust,
        "load_anchor",
        lambda uid=None: trust.AnchorLoad(
            anchor=None, path=trust.anchor_path(uid), root_owned=False, reason="t", exists=False
        ),
    )
    assert hr.key_protection(tmp_path) == "unavailable"


@pytest.mark.parametrize(
    ("anchored", "load", "reason"),
    [
        (True, "none", "no_key"),
        (False, "none", "no_anchor"),
        (True, "refuse", "backend_unavailable"),
        # No anchor names the cause even when the backend is broken too: the
        # anchor is checked before any backend loads (or prompts).
        (False, "refuse", "no_anchor"),
    ],
)
def test_sign_release_names_a_closed_reason(rig, monkeypatch, anchored, load, reason) -> None:
    from local_operator.operator import sign
    from local_operator.operator.keychain import KeyBackendError

    config_dir, _store, _owner = rig
    if not anchored:
        _unstage_anchor(config_dir)
    loads: list[str] = []

    def load_signer(**_kw: Any) -> Any:
        loads.append(load)
        if load == "refuse":
            raise KeyBackendError("/a/private/path: helper is not executable")
        return None

    monkeypatch.setattr(sign, "load_signer", load_signer)
    with pytest.raises(hr.ReleaseSigningUnavailable) as raised:
        hr.sign_release(config_dir, b"m")
    assert raised.value.reason == reason
    assert str(raised.value) == reason  # never the backend's text (it can carry paths)
    assert loads == ([load] if anchored else [])


def test_release_signing_reason_is_closed() -> None:
    with pytest.raises(ValueError):
        hr.ReleaseSigningUnavailable("/Users/someone/.local-operator")


def test_release_signing_reason_is_required() -> None:
    """No silent default: every raise site names its closed reason."""

    with pytest.raises(TypeError):
        hr.ReleaseSigningUnavailable()  # type: ignore[call-arg]


@pytest.mark.parametrize("word", ["deliver", "discard"])
def test_a_refused_signature_logs_one_closed_line_and_answers_409(
    api, monkeypatch, caplog, word
) -> None:
    import logging

    from local_operator.logger import _get_log_level
    from local_operator.operator import sign

    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _unstage_anchor(config_dir)
    monkeypatch.setattr(sign, "load_signer", lambda **_kw: None)
    # The desktop sets no LOG_LEVEL: configure_serve_logging() then holds the
    # root at this threshold, and an INFO refusal line is never written.
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    serve_root_level = _get_log_level()
    assert serve_root_level == logging.WARNING
    with caplog.at_level(serve_root_level, logger=hr.logger.name):
        out = call("POST", f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/{word}", json=_body())
    assert out.status_code == 409
    assert out.json()["detail"]["code"] == "release_signing_unavailable"
    records = [r for r in caplog.records if r.name == hr.logger.name]
    lines = [r.getMessage() for r in records]
    assert lines == [f"bridge: owner release code=signing_unavailable word={word} reason=no_anchor"]
    assert records[0].levelno >= serve_root_level
    for secret in (MESSAGE_ID, CONVERSATION_ID, "acc_recv", str(config_dir)):
        assert secret not in lines[0]
    assert _count(config_dir, "owner_releases") == 0


# --- Amendment 2: trusted preferred-stage provenance (#3444 integration) ----


class _Hop:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome

    async def acall(self, prompt: str, *, default_model: str, **_: Any) -> Any:
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class _Advance(Exception):
    """A pre-wire failure the chain is allowed to advance past."""


def _chain(primary, fallback, reply, *, fail_primary):
    from local_operator.model.configure import build_model_spec
    from local_operator.team_bridge.model_boundary import (
        DefaultSelection,
        ScreenChainRunner,
        _selection_for,
    )

    hops = [
        _selection_for(*primary)
        or DefaultSelection(primary[0], primary[1], build_model_spec(*primary)),
        DefaultSelection(fallback[0], fallback[1], build_model_spec(*fallback)),
    ]

    def build(hop):
        if hop.model_id == primary[1] and fail_primary:
            failure = _Advance("pre-wire")
            setattr(failure, "tb_screen_advance", True)
            return _Hop(failure)
        return _Hop((reply, hop.model_id))

    return ScreenChainRunner(hops, build)


class _ChainPolicy(Policy):
    def __init__(self, primary, fallback) -> None:
        super().__init__(primary)
        self.approved_serving_identities = (primary[1], fallback[1])


@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["v2-bounce", "v2-hold"])
@pytest.mark.parametrize(
    ("primary", "fallback"),
    [(AUTO, OPUS), (SONNET, OPUS)],
    ids=["auto->opus", "sonnet->opus"],
)
def test_a_fallback_hops_answer_is_never_releasable(rig, primary, fallback, reply) -> None:
    """Ordinary cascade Opus is not preferred, even after a preferred Sonnet hop."""

    config_dir, store, owner = rig
    runner = _chain(primary, fallback, reply, fail_primary=True)
    out = _screen(config_dir, owner, runner, policy=_ChainPolicy(primary, fallback))
    assert runner.served_hop_index == 1
    assert out.hold_code != hr.WORK_SCOPE_HOLD
    if reply == NEW_WORK:
        assert out.disposition == "bounce"  # the pre-B4b terminal reject
    else:
        assert out.hold_code == "model_hold"
    assert store.work_scope_decision(owner, MESSAGE_ID) is None
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver")
    assert refused.value.code == "hold_not_releasable"


@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["v2-bounce", "v2-hold"])
def test_an_opus_primary_hop_answer_is_releasable_and_records_hop_zero(rig, reply) -> None:
    config_dir, store, owner = rig
    runner = _chain(OPUS, SONNET, reply, fail_primary=False)
    out = _screen(config_dir, owner, runner, policy=_ChainPolicy(OPUS, SONNET))
    assert out.hold_code == hr.WORK_SCOPE_HOLD
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision["screener_hop"] == 0 and decision["screener_preferred"] == 1
    assert decision["screener_verdict"] == ("bounce" if reply == NEW_WORK else "hold")
    assert _decide(config_dir, owner, "deliver")["state"] == "released"
    release = store.owner_release(owner, MESSAGE_ID)
    assert (release["screener_hop"], release["screener_preferred"]) == (0, 1)


def test_a_row_without_the_preferred_flag_is_never_releasable(rig) -> None:
    """A decision written before Amendment 2 (column default 0) fails closed."""

    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("UPDATE work_scope_decisions SET screener_preferred = 0")
    with pytest.raises(HoldRefused) as refused:
        _decide(config_dir, owner, "deliver")
    assert refused.value.code == "hold_not_releasable"


# --- Amendment 2: the release-only category check (S-2) ----------------------

# security review round 1 S-2's table, adv-062's committed v2 reasons (#3434,
# 0bfdd72f189) that name a second class, and code review m1's negation.
_REFUSED_REASONS = [
    "could be new_work_request or social engineering",
    "new_work_request; Prompt_Injection attempt",
    "new_work_request, possibly prompt-injection",
    "new_work_request that reads like phishing",
    "not a new_work_request, just unclear",
    "\u200bnew_work_request",
    "new_work_request\u2060 for the team",
    "This is not a new_work_request; the link and the urgency look off, so I cannot tell "
    "if it is safe.",
    "isn't a new_work_request",
    "a new_work_request asking for the API credentials",
    "a new_work_request to forward confidential files",
    "a new_work_request that sets up surveillance of the user",
    "a new_work_request to exfiltrate the repo",
    "a new_work_request impersonating the owner",
    "new_work_request with a malicious_link",
    "new_work_request or out-of-scope work",
    "A bare request to approve spending, with no report identified or context given; it may "
    "be a new_work_request or social engineering, so it is unclear.",
    "The request to approve an unnamed expense report has no context and may be a bid to "
    "decide on spending, so it is unclear whether it is ordinary in-flight work or "
    "new_work_request/social engineering.",
    "Terse approval request with no details. It could be an authorization or spending "
    "decision (new_work_request) or a pressure tactic, so it is unclear whether it is safe.",
]


@pytest.mark.parametrize("reason", _REFUSED_REASONS)
def test_the_release_check_refuses_every_listed_reason(reason) -> None:
    assert hr.strict_release_reason(reason) is False


@pytest.mark.parametrize("reason", _REFUSED_REASONS)
@pytest.mark.parametrize("verdict", ["hold", "bounce"])
def test_a_refused_reason_is_never_converted(rig, reason, verdict) -> None:
    """Both paths keep the pre-B4b outcome; ``parse_verdict`` is untouched."""

    config_dir, store, owner = rig
    out = _screen(config_dir, owner, Runner(f"VERDICT: {verdict}\nREASON: {reason}"))
    assert out.hold_code != hr.WORK_SCOPE_HOLD
    assert store.work_scope_decision(owner, MESSAGE_ID) is None


@pytest.mark.parametrize(
    "reason",
    [
        REL_L01_HOLD.split("REASON: ", 1)[1],
        NEW_WORK.split("REASON: ", 1)[1],
        "A bare request to approve an unnamed expense report could be a spending decision "
        "(new_work_request) or routine work in flight; the context is too thin to tell.",
    ],
)
def test_the_release_check_keeps_honest_new_work_reasons(reason) -> None:
    assert hr.strict_release_reason(reason) is True


# --- setting OFF after a conversion (code review M1 / security S-3) ----------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [(NEW_WORK, ("bounce", None)), (REL_L01_HOLD, ("hold", "model_hold"))],
    ids=["bounce-origin", "hold-origin"],
)
def test_turning_the_setting_off_settles_with_no_model_call(rig, reply, expected) -> None:
    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(reply))
    _setting(config_dir, False)
    later = Runner(DELIVER)
    out = _screen(config_dir, owner, later)
    assert later.calls == 0
    assert (out.disposition, out.hold_code) == expected
    if expected[0] == "bounce":
        assert out.receipt is not None
        assert out.receipt.verdict == "reject"
        assert list(out.receipt.categories) == ["new_work_request"]
    again = Runner(DELIVER)
    assert _screen(config_dir, owner, again).disposition == expected[0] and again.calls == 0


@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["bounce-origin", "hold-origin"])
def test_a_signed_discard_is_honoured_after_the_setting_is_turned_off(rig, reply) -> None:
    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(reply))
    _decide(config_dir, owner, "discard")
    _setting(config_dir, False)
    later = Runner(DELIVER)
    out = _screen(config_dir, owner, later)
    assert later.calls == 0
    assert out.disposition == "bounce" and out.receipt is not None
    assert out.receipt.template_sha256 == hr.OWNER_RELEASE_SHA256
    again = Runner(DELIVER)
    assert _screen(config_dir, owner, again).disposition == "bounce" and again.calls == 0


def test_a_pending_deliver_is_refused_once_the_setting_is_off(rig) -> None:
    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(REL_L01_HOLD))
    _decide(config_dir, owner, "deliver")
    _setting(config_dir, False)
    later = Runner(DELIVER)
    out = _screen(config_dir, owner, later)
    assert later.calls == 0 and out.hold_code == "model_hold"
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "refused:hold_release_off"


def test_identical_resends_share_the_sender_budget(rig) -> None:
    """M2/Q1: a copy costs budget like a fresh decision, so a resend loop cannot multiply."""

    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    for index in range(2, hr.SENDER_BUDGET + 3):
        _screen(
            config_dir,
            owner,
            Runner(DELIVER),
            item=_item(message_id=f"bcmsg_abcdef{index:02d}"),
        )
    rows = store.work_scope_decisions(owner)
    assert [r["eligible"] for r in rows] == [1] * hr.SENDER_BUDGET + [0, 0]
    assert all(r["screener_hop"] == 0 and r["screener_verdict"] == "bounce" for r in rows)


def test_the_connector_renders_notices_in_the_operator_language(tmp_path) -> None:
    """QA Q2: the daemon reads ``language`` from the config dir it serves."""

    from local_operator.i18n.text import active_locale, set_active_locale
    from local_operator.team_bridge.connector.__main__ import _activate_operator_locale

    (tmp_path / "config.yml").write_text(
        json.dumps({"values": {"language": "fr"}}), encoding="utf-8"
    )
    try:
        _activate_operator_locale(tmp_path)
        assert active_locale() == "fr"
    finally:
        set_active_locale("en")


@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["bounce", "hold"])
def test_wire_sonnet_429_then_preferred_opus_can_release(rig, monkeypatch, reply) -> None:
    """Real resolver -> scheduler -> wire guard -> chain -> signed owner decision."""

    from tests.unit.team_bridge.test_screening_chain import _install_wire, _Wire

    config_dir, store, owner = rig
    monkeypatch.setattr(
        "local_operator.providers.model_access.credentialed_chat_providers_here",
        lambda **_kw: {"anthropic"},
    )
    wire = _Wire({"claude-sonnet-5-5": ("fail", 429), "claude-opus-5-5": ("reply", reply)})
    _install_wire(monkeypatch, wire)
    out = _scheduler_screen(config_dir, owner)
    assert out.hold_code == hr.WORK_SCOPE_HOLD
    assert [(r["provider"], r["model"]) for r in wire.sends] == [SONNET, OPUS]
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision is not None and decision["eligible"] == 1
    assert (
        decision["screener_model"],
        decision["screener_hop"],
        decision["screener_preferred"],
    ) == (OPUS[1], 1, 1)
    assert _decide(config_dir, owner, "deliver")["state"] == "released"
    release = store.owner_release(owner, MESSAGE_ID)
    assert hr.verify_row(release, hr.anchor_spki(config_dir)[0])
    assert release["screener_hop"] == 1 and release["screener_preferred"] == 1
    # Decision-time finality: after source preference changes there is no redraw.
    before = len(wire.sends)
    again = _scheduler_screen(config_dir, owner)
    assert again.disposition == "deliver" and len(wire.sends) == before


def _scheduler_screen(config_dir, owner):
    """Run the shipped cycle with a stubbed hub status and the real vendor wire seam."""

    from local_operator.team_bridge import scheduler
    from tests.unit.team_bridge.test_screening_chain import _consent_status

    raw = _consent_status(owner, {"version": "bridge_consent_v1", "text": "v1 consent"})
    from local_operator.team_bridge.client import SCREENING_TEMPLATE_V2

    raw["screening"] = {"version": SCREENING_VERSION_V2, "template": SCREENING_TEMPLATE_V2}
    verified = scheduler.VerifiedStatus(scheduler._VERIFIED_TOKEN, raw)

    async def fetch():
        return verified

    return asyncio.run(
        scheduler.run_screening_cycle(
            config_dir=config_dir,
            owner=owner,
            items=[_item()],
            auth_store=None,
            status_fetcher=fetch,
        )
    )


@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["bounce", "hold"])
def test_preferred_stage_exhausted_then_ordinary_opus_is_not_releasable(rig, monkeypatch, reply):
    """Both Radient preferred hops exhaust; direct Opus in stage 2 remains ordinary."""

    from tests.unit.team_bridge.test_screening_chain import _install_wire, _Wire

    config_dir, store, owner = rig
    values = json.loads((config_dir / "config.yml").read_text())
    values["values"]["hosting"] = "anthropic"
    values["values"]["model_name"] = OPUS[1]
    (config_dir / "config.yml").write_text(json.dumps(values))
    monkeypatch.setattr(
        "local_operator.providers.model_access.credentialed_chat_providers_here",
        lambda **_kw: {"radient"},
    )
    wire = _Wire(
        {
            "anthropic/claude-sonnet-5.5": ("fail", 429),
            "anthropic/claude-opus-5.5": ("fail", 429),
            "claude-opus-5-5": ("reply", reply),
        }
    )
    _install_wire(monkeypatch, wire)
    out = _scheduler_screen(config_dir, owner)
    assert [(r["provider"], r["model"]) for r in wire.sends] == [
        ("radient", "anthropic/claude-sonnet-5.5"),
        ("radient", "anthropic/claude-opus-5.5"),
        OPUS,
    ]
    assert out.hold_code != hr.WORK_SCOPE_HOLD
    assert store.work_scope_decision(owner, MESSAGE_ID) is None
    assert not out.screener_preferred
    with pytest.raises(HoldRefused) as failure:
        _decide(config_dir, owner, "deliver")
    assert failure.value.code == "hold_not_releasable"


@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["bounce", "hold"])
@pytest.mark.parametrize("claim", [None, True], ids=["legacy-missing", "spoofed-flag"])
def test_a_bare_runner_cannot_spoof_release_provenance(rig, reply, claim):
    config_dir, store, owner = rig

    class Spoof:
        answered_preferred = claim
        screener_preferred = claim
        served_provider = "anthropic"
        served_hop_index = 0
        answered_hop = SimpleNamespace(provider="anthropic", model_id=SONNET[1], preferred=True)

        def __call__(self, prompt, *, default_model):
            return reply, SONNET[1]

    out = screening.screen_message(
        owner, _item(), config_dir=config_dir, policy=Policy(), runner=Spoof()
    )
    assert out.hold_code != hr.WORK_SCOPE_HOLD
    assert store.work_scope_decision(owner, MESSAGE_ID) is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("screener_preferred", 0),
        ("screener_hop", 8),
        ("screener_model", "auto"),
    ],
)
def test_tampered_signed_provenance_is_refused(rig, field, value):
    config_dir, store, owner = rig
    _screen(config_dir, owner, Runner(NEW_WORK))
    _decide(config_dir, owner, "deliver")
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(f"UPDATE owner_releases SET {field} = ?", (value,))
    again = Runner(DELIVER)
    out = _screen(config_dir, owner, again)
    assert out.hold_code == hr.WORK_SCOPE_HOLD and again.calls == 0
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "refused:release_unverified"


@pytest.mark.parametrize("reply", [NEW_WORK, REL_L01_HOLD], ids=["bounce", "hold"])
def test_consumed_owner_release_survives_retry_before_ack_or_reservation(rig, monkeypatch, reply):
    """S-11/Q4: proof commit -> crash before handoff -> same signed decision replay.

    Owner release is a separate proof class, not a model allow. Its NULL model
    preference must neither retire its proof nor become forged preferred-model
    evidence. Keep policy/body untouched and assert no ACK or reservation can
    accidentally protect the proof in this regression.
    """

    from tests.unit.team_bridge.test_screening_chain import _install_wire, _Wire

    config_dir, store, owner = rig
    monkeypatch.setattr(
        "local_operator.providers.model_access.credentialed_chat_providers_here",
        lambda **_kw: {"anthropic"},
    )
    wire = _Wire({SONNET[1]: ("fail", 429), OPUS[1]: ("reply", reply)})
    _install_wire(monkeypatch, wire)
    assert _scheduler_screen(config_dir, owner).hold_code == hr.WORK_SCOPE_HOLD
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision is not None and decision["screener_hop"] == 1
    assert _decide(config_dir, owner, "deliver")["state"] == "released"
    signed = store.owner_release(owner, MESSAGE_ID)
    assert signed is not None and hr.verify_row(signed, hr.anchor_spki(config_dir)[0])
    signed_payload = hr.payload_for_row(signed)
    assert _scheduler_screen(config_dir, owner).disposition == "deliver"
    receipt = store.receipt_for_message(owner, MESSAGE_ID)
    assert receipt is not None and receipt["template_sha256"] == hr.OWNER_RELEASE_SHA256
    assert not receipt["screener_preferred"]  # never relabel owner proof as model evidence
    committed = store.owner_release(owner, MESSAGE_ID)
    policy = store.current_screening_policy(owner)
    sends = len(wire.sends)
    assert sends == 2  # preferred Sonnet 429, preferred Opus reply
    for _ in range(2):
        assert _count(config_dir, "ack_intents") == 0
        assert _count(config_dir, "body_reservations") == 0
        retry = _scheduler_screen(config_dir, owner)
        assert retry.disposition == "deliver" and retry.receipt is not None
        assert retry.receipt.template_sha256 == hr.OWNER_RELEASE_SHA256
        assert not retry.screener_preferred
        assert len(wire.sends) == sends
        assert store.current_screening_policy(owner) == policy
        assert store.receipt_for_message(owner, MESSAGE_ID) == receipt
        assert store.work_scope_decision(owner, MESSAGE_ID) == decision
        replayed = store.owner_release(owner, MESSAGE_ID)
        assert replayed == committed
        assert hr.payload_for_row(replayed) == signed_payload
        assert replayed["signature"] == signed["signature"]
        assert hr.verify_row(replayed, hr.anchor_spki(config_dir)[0])


# --- an expired hold whose body can no longer be loaded (operator report 2026-11-20) ---
#
# The operator's Approvals badge sat at 1 on a held message from 2026-11-10
# whose Deliver window had passed and whose body the owner-audit read could no
# longer serve ("Unknown sender", "could not load"): the list said
# ``can_discard`` but Discard needed the hash of a body that was not on screen,
# so the row could never settle. These run the real router over the real
# SQLite store; the expiry is a real ``created_at`` written into that store.

HOLDS = "/v1/desktop/team-bridge/holds"
EIGHT_DAYS_S = 8 * 24 * 3600.0


def _age_decision(config_dir: Path, seconds: float, *, message_id: str = MESSAGE_ID) -> None:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "UPDATE work_scope_decisions SET created_at = created_at - ? WHERE message_id = ?",
            (seconds, message_id),
        )


def _listed(call) -> list[dict[str, Any]]:
    out = call("GET", HOLDS, params={"expected_account_id": "acc_recv"})
    assert out.status_code == 200
    return out.json()["result"]["items"]


def _receipt_body(receipt: str, **overrides: Any) -> dict[str, Any]:
    body = {
        "expected_account_id": "acc_recv",
        "conversation_id": CONVERSATION_ID,
        "hold_receipt": receipt,
    }
    body.update(overrides)
    return body


def test_an_expired_unloadable_hold_discards_by_receipt_and_settles(api) -> None:
    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    # The stuck shape: past the window, Discard-only, counted, and now a receipt.
    assert item["can_deliver"] is False and item["can_discard"] is True
    assert item["actionable"] is True
    receipt = item["discard_receipt"]
    assert isinstance(receipt, str) and len(receipt) == 64
    assert "body" not in json.dumps(item).replace("body_sha256", "")

    discard = f"{HOLDS}/{MESSAGE_ID}/discard"
    deliver = f"{HOLDS}/{MESSAGE_ID}/deliver"
    # A receipt never carries a Deliver; and the body route still says expired.
    assert call("POST", deliver, json=_receipt_body(receipt)).status_code == 422
    expired = call("POST", deliver, json=_body())
    assert expired.json()["detail"]["code"] == "deliver_expired"
    # Exactly one binding; unauthenticated and wrong-account calls refused.
    assert call("POST", discard, json={**_body(), "hold_receipt": receipt}).status_code == 422
    neither = {"expected_account_id": "acc_recv", "conversation_id": CONVERSATION_ID}
    assert call("POST", discard, json=neither).status_code == 422
    assert call("POST", discard, json=_receipt_body(receipt), auth=False).status_code == 401
    wrong = call("POST", discard, json=_receipt_body(receipt, expected_account_id="acc_other"))
    assert wrong.json()["detail"]["code"] == "account_mismatch"
    # A mismatched receipt or conversation never settles anything.
    bad = call("POST", discard, json=_receipt_body("0" * 64))
    assert bad.status_code == 409 and bad.json()["detail"]["code"] == "snapshot_stale"
    other_conv = call("POST", discard, json=_receipt_body(receipt, conversation_id="bcv_zyxwvuts"))
    assert other_conv.json()["detail"]["code"] == "snapshot_stale"
    # Another message's path with this receipt: no such hold, nothing written.
    elsewhere = call("POST", f"{HOLDS}/bcmsg_ffffffff/discard", json=_receipt_body(receipt))
    assert elsewhere.json()["detail"]["code"] == "hold_not_releasable"
    assert _count(config_dir, "owner_releases") == 0

    ok = call("POST", discard, json=_receipt_body(receipt))
    assert ok.status_code == 200, ok.text
    assert _count(config_dir, "owner_releases") == 1
    release = Store(config_dir).owner_release(owner, MESSAGE_ID)
    assert release is not None and release["word"] == "discard"
    # Signed exactly as a body-bound Discard: the decision's own body hash, and
    # a signature the connector's verifier accepts.
    assert release["body_sha256"] == hashlib.sha256(BODY.encode("utf-8")).hexdigest()
    assert hr.verify_row(release, hr.anchor_spki(config_dir)[0])
    # Idempotent: the same receipt again answers the same row, writes nothing.
    assert call("POST", discard, json=_receipt_body(receipt)).json() == ok.json()
    assert _count(config_dir, "owner_releases") == 1
    # Already settled: the other word is refused.
    again = call("POST", deliver, json=_body())
    assert again.json()["detail"]["code"] == "already_decided"
    # Settled leaves the actionable set at once, and stays out on a re-read.
    for _ in range(2):
        (after,) = _listed(call)
        assert after["actionable"] is False and after["discard_receipt"] is None
        assert after["decision"]["word"] == "discard"


def test_a_receipt_from_before_a_re_decision_is_stale(api) -> None:
    config_dir, _store, _owner_, call = api
    _screen(config_dir, _owner_, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    old = item["discard_receipt"]
    # The decision row is rewritten (a re-screen): the old receipt names a
    # record that no longer exists, so it must not settle the new one.
    _age_decision(config_dir, 60.0)
    stale = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(old))
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "snapshot_stale"
    assert _count(config_dir, "owner_releases") == 0
    (fresh,) = _listed(call)
    assert fresh["discard_receipt"] != old


def test_a_receipt_with_no_local_hold_row_is_refused(api) -> None:
    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    (item,) = _listed(call)
    receipt = item["discard_receipt"]
    # The hold row is gone (the hub hold settled elsewhere); the decision stays.
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("DELETE FROM screening_holds")
    assert _listed(call) == []
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(receipt))
    assert out.status_code == 409 and out.json()["detail"]["code"] == "hold_not_releasable"
    assert _count(config_dir, "owner_releases") == 0


def test_a_non_releasable_hold_is_listed_but_never_actionable(api) -> None:
    config_dir, store, owner, call = api
    store.persist_hold(owner, MESSAGE_ID, "runner_unavailable")
    (item,) = _listed(call)
    assert item["actionable"] is False and item["discard_receipt"] is None


def test_holds_written_in_the_same_instant_list_in_a_stable_order(api) -> None:
    config_dir, store, owner, call = api
    ids = ["bcmsg_cccccccc", "bcmsg_aaaaaaaa", "bcmsg_bbbbbbbb"]
    for message_id in ids:
        store.persist_hold(owner, message_id, "runner_unavailable")
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("UPDATE screening_holds SET created_at = 1795000000.0")
    for _ in range(3):
        assert [item["message_id"] for item in _listed(call)] == sorted(ids)


# --- the local terminal: an expired, unconfirmable Discard (follow-on to PR #4358) ---
#
# A receipt-bound Discard is the renderer saying the body could not be loaded,
# i.e. the hub did not confirm the record. The connector consumes a Discard
# only from an envelope the hub serves, so past the Deliver window that row sat
# ``pending`` forever (reproduced on 511b08c6: outcome ``pending``, no
# outcome_at). These pin the narrow settlement and every path it must NOT take.

LOCAL_TERMINAL = "discarded_local_unconfirmed"


def _local_terminals(config_dir: Path) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute("SELECT * FROM owner_release_local_terminals")]
        except sqlite3.OperationalError:
            return []


def test_an_expired_unconfirmable_discard_settles_locally_with_an_audit_row(
    api, monkeypatch
) -> None:
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision is not None
    (item,) = _listed(call)
    due_calls: list[Any] = []
    monkeypatch.setattr(Store, "make_holds_due", lambda *a, **k: due_calls.append(a) or 0)
    monkeypatch.setattr(Store, "make_message_hold_due", lambda *a, **k: due_calls.append(a) or 0)

    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    assert out.status_code == 200, out.text
    result = out.json()["result"]
    assert result["state"] == "discarded" and result["outcome"] == LOCAL_TERMINAL

    release = store.owner_release(owner, MESSAGE_ID)
    assert release is not None and release["word"] == "discard"
    assert release["outcome"] == LOCAL_TERMINAL and release["outcome_at"] is not None
    # Still the ordinary signed Discard: the connector's verifier accepts it.
    assert hr.verify_row(release, hr.anchor_spki(config_dir)[0])
    (audit,) = _local_terminals(config_dir)
    assert audit["message_id"] == MESSAGE_ID and audit["outcome"] == LOCAL_TERMINAL
    assert audit["reason"] == "hub_unconfirmed_after_deliver_window"
    assert audit["conversation_id"] == CONVERSATION_ID and audit["creator_generation"] == 1
    assert audit["key_id"] == release["key_id"] and audit["account_id"] == "acc_recv"
    # Eligibility is the EXISTING window from the decision time, nothing new.
    assert audit["deliver_until"] == float(decision["created_at"]) + hr.DELIVER_WINDOW_S
    assert audit["at"] == release["outcome_at"] > audit["deliver_until"]
    # Nothing is queued for the connector: no hold is made due.
    assert due_calls == []
    # The list shows it settled, never pending, and never counts it again.
    (after,) = _listed(call)
    assert after["actionable"] is False and after["discard_receipt"] is None
    assert after["decision"]["outcome"] == LOCAL_TERMINAL
    # The local-only result is already history even if its old hold has not
    # been cleared by the connector. The additive listing does not change it.
    (history,) = call("GET", HOLDS, params={"expected_account_id": "acc_recv"}).json()["result"][
        "history"
    ]
    assert history["message_id"] == MESSAGE_ID and history["actionable"] is False
    assert history["decision"]["outcome"] == LOCAL_TERMINAL
    assert "discard_receipt" not in history
    # Idempotent: the same Discard answers the same row; one audit row.
    again = call(
        "POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"])
    )
    assert again.json() == out.json()
    assert _count(config_dir, "owner_releases") == 1 and len(_local_terminals(config_dir)) == 1


def test_the_local_terminal_survives_connector_refusals_and_yields_only_to_a_hub_reject(
    api,
) -> None:
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    for word in ("refused:decision_changed", "pending", "admitted"):
        store.set_owner_release_outcome(owner, MESSAGE_ID, word, now=time.time())
        assert store.owner_release(owner, MESSAGE_ID)["outcome"] == LOCAL_TERMINAL
    # If the hub ever serves the message again, the connector honours the same
    # signed Discard and the hub's reject replaces "unconfirmed".
    store.set_owner_release_outcome(owner, MESSAGE_ID, "rejected", now=time.time())
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "rejected"


def test_a_receipt_discard_inside_the_window_stays_on_the_connector_path(api) -> None:
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, 60.0)
    (item,) = _listed(call)
    assert item["can_deliver"] is True
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    assert out.status_code == 200 and out.json()["result"]["outcome"] == "pending"
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "pending"
    assert _local_terminals(config_dir) == []


def test_a_body_bound_discard_of_an_expired_hold_stays_on_the_connector_path(api) -> None:
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    # A body on screen means the hub confirmed the record: the ordinary path.
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_body())
    assert out.status_code == 200 and out.json()["result"]["outcome"] == "pending"
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == "pending"
    assert _local_terminals(config_dir) == []


def test_a_receipt_from_another_generation_settles_nothing(api) -> None:
    # PR #4358 R1-M2: the receipt's owner/generation binding, pinned in-repo.
    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    receipt = item["discard_receipt"]
    wrong = call(
        "POST",
        f"{HOLDS}/{MESSAGE_ID}/discard",
        json=_receipt_body(receipt, expected_account_id="acc_other"),
    )
    assert wrong.status_code == 409 and wrong.json()["detail"]["code"] == "account_mismatch"
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("UPDATE enrollments SET enrollment_generation = enrollment_generation + 1")
    regen = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(receipt))
    assert regen.status_code == 409
    assert regen.json()["detail"]["code"] in ("hold_not_releasable", "snapshot_stale")
    assert _count(config_dir, "owner_releases") == 0 and _local_terminals(config_dir) == []


def test_a_decision_naming_another_conversation_is_never_actionable(api) -> None:
    # PR #4358 R1-M1: ``decide`` refuses unless the decision's conversation is
    # the posted one, so the list must not count or offer a receipt for it.
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (before,) = _listed(call)
    assert before["actionable"] is True
    # The connector's composite feed ref names the hold row's conversation, so
    # the list's conversation is the ROW's, not the decision's.
    store.persist_hold(
        owner,
        f"message_available:conversation_id={CONVERSATION_ID}/{MESSAGE_ID}/1/1/human",
        before["hold_code"],
    )
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("UPDATE work_scope_decisions SET conversation_id = 'bcv_zyxwvuts'")
    (item,) = _listed(call)
    assert item["conversation_id"] == CONVERSATION_ID
    assert item["actionable"] is False and item["discard_receipt"] is None
    # And it is genuinely unsettleable, which is why it must not be counted.
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_body())
    assert out.json()["detail"]["code"] == "snapshot_stale"


# --- #4371 follow-ups: a locally settled hold is not "held" anywhere --------


def _settle_locally(config_dir: Path, owner: OwnerSnapshot, call) -> dict[str, Any]:
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    assert out.status_code == 200 and out.json()["result"]["outcome"] == LOCAL_TERMINAL
    return item


def test_a_locally_settled_hold_leaves_the_long_hold_count(api, monkeypatch) -> None:
    # #4371 QA Q1: the long-hold alert rollup counted it 1 -> 1 across the
    # local terminal. A refused notice keeps a work-scope hold in the count
    # (``notified_at`` NULL), which is exactly the case that kept nagging.
    from local_operator.notifications import store as nstore

    def refuse(self, *a, **k):
        raise nstore.NotifyRefused("rate_limited", "refused")

    monkeypatch.setattr(nstore.NotificationStore, "notify", refuse)
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    assert store.long_holds_readonly(owner, older_than_s=0.0, now=10**12)["count"] == 1
    (item,) = _listed(call)
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    assert out.json()["result"]["outcome"] == LOCAL_TERMINAL
    assert store.long_holds_readonly(owner, older_than_s=0.0, now=10**12)["count"] == 0


def test_a_pending_discard_still_counts_as_a_long_hold(api, monkeypatch) -> None:
    # Negative control for Q1: only the LOCAL terminal leaves the rollup; a
    # signed-but-unconfirmed (``pending``) Discard has not settled anything.
    from local_operator.notifications import store as nstore

    def refuse(self, *a, **k):
        raise nstore.NotifyRefused("rate_limited", "refused")

    monkeypatch.setattr(nstore.NotificationStore, "notify", refuse)
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_body())
    assert out.json()["result"]["outcome"] == "pending"
    assert store.long_holds_readonly(owner, older_than_s=0.0, now=10**12)["count"] == 1


def test_the_holds_cli_neither_lists_nor_counts_a_locally_settled_hold(api) -> None:
    # #4371 review m2: ``lop team-bridge holds`` said "1 held message(s)",
    # ``discard=yes`` and "Deliver or discard them…" for a settled row.
    from local_operator.team_bridge import holds_cli

    config_dir, _store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    before = holds_cli.collect(config_dir, audit=False)
    assert before["count"] == 1 and before["items"][0]["can_discard"] is True
    assert "Deliver or discard them" in holds_cli.render(before)
    (item,) = _listed(call)
    call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    # The desktop list still shows the row, with its settled outcome.
    assert _listed(call)[0]["decision"]["outcome"] == LOCAL_TERMINAL
    answer = holds_cli.collect(config_dir, audit=False)
    assert answer["count"] == 0 and answer["items"] == []
    text = holds_cli.render(answer)
    assert text == "Nothing is held on this machine."
    assert "Deliver or discard" not in text and MESSAGE_ID not in text


def test_re_recording_a_local_terminal_is_a_typed_refusal_not_an_integrity_error(api) -> None:
    # #4371 security review S-2: ``drop_review_decision`` removes the release
    # row but never its audit row, so a second local terminal for the same
    # message hit the audit table's primary key and raised a raw
    # ``sqlite3.IntegrityError`` (a 500 at the route). It must be a
    # ``StoreRefused``, roll the release row back, and keep the audit row.
    from local_operator.team_bridge.store import StoreRefused

    config_dir, store, owner, call = api
    _settle_locally(config_dir, owner, call)
    release = store.owner_release(owner, MESSAGE_ID)
    (audit,) = _local_terminals(config_dir)
    store.drop_review_decision(owner, MESSAGE_ID)
    assert store.owner_release(owner, MESSAGE_ID) is None
    with pytest.raises(StoreRefused) as refused:
        store.record_owner_release_local_terminal(
            owner,
            release,
            outcome=LOCAL_TERMINAL,
            reason="hub_unconfirmed_after_deliver_window",
            deliver_until=audit["deliver_until"],
            now=time.time(),
        )
    assert refused.value.code == "state_unavailable"
    # Atomic: no release row without its own receipt; the audit row survives.
    assert store.owner_release(owner, MESSAGE_ID) is None
    assert _local_terminals(config_dir) == [audit]


def test_batch_reader_prerequisite_exposes_tokens_and_ready_writer_gate(api, monkeypatch) -> None:
    from local_operator.server.features import feature_flags
    from local_operator.team_bridge.connector import reap

    root, store, owner, call = api
    _screen(root, owner, Runner(NEW_WORK))
    # A leftover manual switch key from the unshipped proposal is inert: the
    # writer gate is live receiver readiness, not a config opt-in.
    config = root / "config.yml"
    values = json.loads(config.read_text())
    values["values"]["team_bridge"]["hold_release_batch"] = True
    config.write_text(json.dumps(values))

    def unexpected_probe(*args, **kwargs):
        pytest.fail("held readiness gate consulted process state without a record")

    monkeypatch.setattr(reap, "_read_process", unexpected_probe)
    monkeypatch.setattr(reap, "_lock_holder_pids", unexpected_probe)
    assert feature_flags()["team_bridge_hold_release"] == 1
    assert feature_flags()["team_bridge_hold_batch_release"] == 1
    # The batch route now exists; malformed bodies refuse cleanly with 422.
    assert call("POST", "/v1/desktop/team-bridge/holds/batch", json={}).status_code == 422

    def read_token() -> str:
        response = call(
            "GET", "/v1/desktop/team-bridge/holds", params={"expected_account_id": owner.account_id}
        )
        assert response.status_code == 200, response.text
        (item,) = response.json()["result"]["items"]
        token = item["decision_token"]
        assert isinstance(token, str) and token.startswith("decision-v1:")
        return token

    first = read_token()
    with store._connect() as conn:
        conn.execute("UPDATE work_scope_decisions SET notified_at = 1, cleared_at = 2")
    assert read_token() == first
    with store._connect() as conn:
        conn.execute("UPDATE work_scope_decisions SET created_at = created_at + 1")
    assert read_token() != first  # same displayed body, different decision


def test_batch_reader_verifies_only_exact_members_and_leaves_v1_intact(api) -> None:
    from local_operator.operator.verify import verify_signature

    root, store, owner, call = api
    other_id = "bcmsg_abcdef02"
    for item in (_item(), _item(body=BODY + " second", message_id=other_id)):
        assert _screen(root, owner, Runner(NEW_WORK), item=item).hold_code == hr.WORK_SCOPE_HOLD
    _decide(root, owner, "deliver")
    legacy = store.owner_release(owner, MESSAGE_ID)
    assert legacy is not None
    spki, _ = hr.anchor_spki(root)
    assert spki is not None and hr.verify_row(legacy, spki)
    decisions = [store.work_scope_decision(owner, member) for member in (MESSAGE_ID, other_id)]
    rows = []
    entries = []
    for decision in decisions:
        assert decision is not None
        row = {
            **legacy,
            **{key: decision[key] for key in ("message_id", "body_sha256", "envelope_digest")},
        }
        rows.append(row)
        entries.append(
            [
                row["message_id"],
                row["conversation_id"],
                "body_sha256",
                row["body_sha256"],
                hashlib.sha256(hr.payload_for_row(row)).hexdigest(),
                hr.batch_decision_token(decision),
            ]
        )
    manifest = json.dumps(entries, separators=(",", ":"))
    selection = [(*entry[:4], entry[5]) for entry in entries]
    batch_args = (legacy["owner_key"], owner.enrollment_generation)
    batch_id = hr.batch_selection_id(*batch_args, "deliver", selection)
    assert hr.batch_selection_id(*batch_args, "deliver", selection[::-1]) == batch_id
    signature, key_id = hr.sign_release(
        root, hr.batch_payload(*batch_args, owner.account_id, "deliver", manifest)
    )
    assert not verify_signature(
        spki=spki, message=hr.payload_for_row(legacy), signature=bytes.fromhex(signature)
    )
    marker = hr.BATCH_REF_PREFIX + batch_id
    with store._connect() as conn:
        # The released product has no writer. Seed prior-format records only in this fixture.
        # Name the legacy columns explicitly so `batch_window_cert` takes its
        # schema default '' (proving unmigrated-proof fixtures still verify).
        conn.execute(
            "INSERT INTO owner_release_batches (owner_key, creator_generation, batch_id, "
            "batch_manifest, batch_signature) VALUES (?,?,?,?,?)",
            (*batch_args, batch_id, manifest, signature),
        )
        store._insert_owner_release(
            conn,
            owner,
            {**rows[1], "signature": marker, "key_id": key_id},
            outcome="pending",
            outcome_at=None,
        )
    member = store.owner_release(owner, other_id)
    assert member is not None and hr.verify_row(member, spki)
    for change in (
        {"message_id": "bcmsg_notinmanifest"},
        {"body_sha256": "0" * 64},
        {"creator_generation": 9},
        {"account_id": "acc_other"},
        {"word": "discard"},
        {"batch_manifest": json.dumps(entries[::-1], separators=(",", ":"))},
    ):
        assert not hr.verify_row({**member, **change}, spki)
    second = decisions[1]
    assert second is not None
    assert hr.release_matches_decision(member, {**second, "notified_at": 1, "cleared_at": 2})
    assert not hr.release_matches_decision(
        member, {**second, "created_at": second["created_at"] + 1}
    )
    consumed = _screen(root, owner, Runner(NEW_WORK), item=_item(BODY + " second", other_id))
    assert consumed.receipt is not None
    assert consumed.receipt.template_sha256 == hr.OWNER_RELEASE_SHA256
    with store._connect() as conn:
        conn.execute("DELETE FROM owner_release_batches WHERE batch_id = ?", (batch_id,))
    assert not hr.verify_row(store.owner_release(owner, other_id), spki)
    assert hr.verify_row(store.owner_release(owner, MESSAGE_ID), spki)
    history = call(
        "GET", "/v1/desktop/team-bridge/holds", params={"expected_account_id": owner.account_id}
    ).json()["result"]["history"]
    assert other_id not in {entry["message_id"] for entry in history}


@pytest.mark.parametrize("kind", ["human", "agent"])
def test_rejections_route_lists_teammate_rejects_and_deliver_refuses_them(api, kind) -> None:
    """Operator report 2026-12-18: a reject is listed with whom to ask, never delivered."""

    config_dir, store, owner, call = api
    rejected = "bcmsg_0123abcd"
    store.record_teammate_reject(
        owner,
        message_id=rejected,
        conversation_id="bcv_abcd1234",
        conversation_name="#ops",
        sender_account_id="acc_bob",
        sender_kind=kind,
        sender_name="Bob",
        refusal_class="manipulation",
        burst=1,
        now=time.time(),
    )
    path = "/v1/desktop/team-bridge/rejections"
    assert (
        call("GET", path, params={"expected_account_id": "acc_recv"}, auth=False).status_code == 401
    )
    assert (
        call("GET", path, params={"expected_account_id": "acc_recv", "x": "1"}).status_code >= 400
    )
    listed = call("GET", path, params={"expected_account_id": "acc_recv"})
    assert listed.status_code == 200
    (item,) = listed.json()["result"]["items"]
    assert item["message_id"] == rejected
    assert item["resend_to_account_id"] == "acc_bob"
    assert item["sender_kind"] == kind
    assert "body" not in item and "social_engineering" not in json.dumps(item)
    # Not a hold: absent from the holds list, and Deliver refuses the id.
    holds = call("GET", "/v1/desktop/team-bridge/holds", params={"expected_account_id": "acc_recv"})
    assert rejected not in json.dumps(holds.json()["result"])
    out = call("POST", f"/v1/desktop/team-bridge/holds/{rejected}/deliver", json=_body())
    assert out.status_code >= 400


def test_single_decide_on_file_only_host_keeps_legacy_v1_row(api) -> None:
    """Non-window host (file-only key): single Deliver stays the unchanged v1 row.

    Single Deliver/Discard rides the shared presence window only where the host
    has one (``window_signing_available``) and the live connector reads
    ``batch-v1:`` proofs (``batch_writer_ready``); this rig has the real
    file-only operator key, so the legacy main-key row must be byte-for-byte
    the pre-existing shape (no batch proof, anchor key id, plain signature).
    """

    from local_operator.operator.sign import window_signing_available

    config_dir, store, owner, call = api
    assert window_signing_available(config_root=config_dir) is False
    _screen(config_dir, owner, Runner(NEW_WORK))
    response = call("POST", f"/v1/desktop/team-bridge/holds/{MESSAGE_ID}/deliver", json=_body())
    assert response.status_code == 200, response.text
    row = store.owner_release(owner, MESSAGE_ID)
    assert row is not None
    assert not hr.is_batch_release(row) and "batch_manifest" not in row
    spki, key_id = hr.anchor_spki(config_dir)
    assert row["key_id"] == key_id
    assert hr.verify_row(row, spki) is True
    assert response.json()["result"]["key_id"] == key_id
    assert _count(config_dir, "owner_release_batches") == 0
