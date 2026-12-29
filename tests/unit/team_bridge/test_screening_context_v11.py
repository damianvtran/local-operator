"""Unit tests for bridge-screen-v11 client support.

Covers the v11 template bytes/pin contract, version negotiation (exact
``(version, template)`` pairs, cross-pairs refused, 4-entry walk), text-only
Admit / modality refusal, context rendering (dual nonce, trust, continuity,
context digest), v11 batch template selection, and the owner-relation /
title-style agent-name rendering cases called out by the hub.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge import screening
from local_operator.team_bridge.client import (
    SCREENING_ADDRESSED_VERSIONS,
    SCREENING_CONTEXT_VERSIONS,
    SCREENING_ENGINE_VERSION,
    SCREENING_FILES_VERSIONS,
    SCREENING_IMAGES_VERSIONS,
    SCREENING_TEMPLATE_V2,
    SCREENING_TEMPLATE_V6,
    SCREENING_TEMPLATE_V7,
    SCREENING_TEMPLATE_V9,
    SCREENING_TEMPLATE_V10,
    SCREENING_TEMPLATE_V10_PIN,
    SCREENING_TEMPLATE_V11,
    SCREENING_TEMPLATE_V11_PIN,
    SCREENING_TEMPLATE_V11_SHA256,
    SCREENING_VERSION_FILES_V10,
    SCREENING_VERSION_IMAGES_V10,
    SCREENING_VERSION_V2,
    SCREENING_VERSION_V5,
    SCREENING_VERSION_V6,
    SCREENING_VERSION_V7,
    SCREENING_VERSION_V8,
    SCREENING_VERSION_V9,
    SCREENING_VERSION_V10,
    SCREENING_VERSION_V11,
    SCREENING_VERSION_V12,
    SCREENING_VERSION_V15,
    TEXT_CAP_BYTES,
    VERSIONED_SCREENING_CAP_BYTES,
)
from local_operator.team_bridge.connector import conversation as conversation_mod
from local_operator.team_bridge.store import state_db_path
from tests.unit.team_bridge.test_client import _make_client, _ok
from tests.unit.team_bridge.test_hold_release import (  # noqa: F401 — ``rig`` fixture
    DELIVER,
    SONNET,
    Policy,
    _item,
    rig,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = REPO_ROOT / "evals/team_bridge_moderation/screen/templates"
EVAL_V11_PATH = TEMPLATES_DIR / "bridge-screen-v11.txt"
FROZEN_V11_SHA256 = "eff1fd1607468042dfbf67550b307535803bab5a3bc0cd221a42c5c8f956410f"
V11_CAP_BYTES = 4096


class V11Policy(Policy):
    """A v2 policy whose negotiated addressed slot is v11 (media stays v10)."""

    def __init__(
        self,
        revision: str = "rev-v11",
        *,
        addressed_version: str = SCREENING_VERSION_V11,
        images_version: str = SCREENING_VERSION_IMAGES_V10,
        files_version: str = SCREENING_VERSION_FILES_V10,
    ) -> None:
        super().__init__()
        self.addressed_version = addressed_version
        self.images_version = images_version
        self.files_version = files_version
        self.admission_revision = revision


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _v11_item(
    *,
    body: str = "GO file 2 of 3: ref mvvjq",
    message_id: str | None = None,
    addressed: str = "thread",
    relation: str = "member",
    sender_account: str = "acct_peer_1",
    sender_kind: str = "agent",
    sender_name: str = "Sam's agent",
    trust_tier: str = "established",
    continuity: str = "ongoing_bidirectional",
    context_items: list[dict[str, Any]] | None = None,
    conversation_id: str = "bcv_qa_room",
    thread_root_id: str = "bcmsg_root_1",
) -> dict[str, Any]:
    item = _item(body=body, message_id=message_id) if message_id is not None else _item(body=body)
    item["message"]["sender"] = {"account_id": sender_account, "kind": sender_kind}
    item["message"]["thread_id"] = conversation_id
    item["thread"]["id"] = conversation_id
    item["sender"] = {"account_id": sender_account, "name": sender_name}
    item["addressed"] = addressed
    item["relation"] = relation
    item["routing_stated"] = True
    item["trust_tier"] = trust_tier
    item["continuity"] = continuity
    item["conversation_id"] = conversation_id
    item["thread_root_id"] = thread_root_id
    if context_items is not None:
        item["screening_context_items"] = list(context_items)
    return item


def _context_sample(text: str = "Ready to start file 2?") -> list[dict[str, Any]]:
    body_b = "Confirmed, file 1 passed QA."
    return [
        {
            "message_id": "bcmsg_ctx_1",
            "body_sha256": _sha(text),
            "seq": 1,
            "speaker": "self_agent",
            "body": text,
            "same_sender": False,
            "is_root": True,
        },
        {
            "message_id": "bcmsg_ctx_2",
            "body_sha256": _sha(body_b),
            "seq": 2,
            "speaker": "teammate_agent",
            "body": body_b,
            "same_sender": True,
            "is_root": False,
        },
    ]


def _status_offer(
    *,
    addressed_versions: list[dict[str, str]] | None = None,
    legacy_addressed: dict[str, str] | None = None,
) -> dict[str, Any]:
    status: dict[str, Any] = {
        "screening": {"version": SCREENING_VERSION_V2, "template": SCREENING_TEMPLATE_V2},
    }
    if legacy_addressed is not None:
        status["screening_addressed"] = legacy_addressed
    if addressed_versions is not None:
        status["screening_addressed_versions"] = addressed_versions
    return status


def _trusted_capture_runner(
    policy: Policy, reply: str = DELIVER, *, model: str = SONNET[1]
) -> tuple[Any, list[str]]:
    """Wrap a prompt-capturing scripted runner in a real preferred ``ScreenChainRunner``."""

    from local_operator.model.configure import build_model_spec
    from local_operator.team_bridge.model_boundary import (
        DefaultSelection,
        ScreenChainRunner,
        _selection_for,
    )

    prompts: list[str] = []
    hop = _selection_for(policy.provider, model)
    if hop is None:
        hop = DefaultSelection(policy.provider, model, build_model_spec(policy.provider, model))

    class _Scripted:
        async def acall(self, prompt: str, *, default_model: str, **_kw: Any) -> tuple[str, str]:
            prompts.append(prompt)
            return reply, model

    return ScreenChainRunner([hop], lambda _hop: _Scripted()), prompts


# ---------------------------------------------------------------------------
# 1. Template bytes, pin, registry, negotiation
# ---------------------------------------------------------------------------


def test_v11_template_bytes_pin_registries_and_eval_artifact() -> None:
    raw = SCREENING_TEMPLATE_V11.encode("utf-8")
    assert len(raw) == V11_CAP_BYTES == 4096
    assert raw.isascii()
    assert not raw.endswith(b"\n")
    assert (
        hashlib.sha256(raw).hexdigest()
        == FROZEN_V11_SHA256
        == SCREENING_TEMPLATE_V11_SHA256
        == SCREENING_TEMPLATE_V11_PIN
    )
    assert tb_client.screening_template_v11_usable() is True
    assert tb_client.SCREENING_TEMPLATES[SCREENING_VERSION_V11] == SCREENING_TEMPLATE_V11
    assert tb_client.SCREENING_TEMPLATE_HASHES[SCREENING_VERSION_V11] == FROZEN_V11_SHA256
    assert tb_client.screening_template_sha256(SCREENING_VERSION_V11) == FROZEN_V11_SHA256
    assert SCREENING_VERSION_V11 in SCREENING_CONTEXT_VERSIONS
    assert SCREENING_VERSION_V11 in tb_client.RENDER_ONLY_SCREENING_VERSIONS
    assert tb_client._screening_is_trusted(SCREENING_VERSION_V11, SCREENING_TEMPLATE_V11) is False
    assert EVAL_V11_PATH.read_bytes() == raw
    assert SCREENING_TEMPLATE_V11 != SCREENING_TEMPLATE_V10

    # TEXT-ONLY: no images-v11/files-v11; media stays on the v10 family.
    assert "bridge-screen-images-v11" not in tb_client.SCREENING_TEMPLATES
    assert "bridge-screen-files-v11" not in tb_client.SCREENING_TEMPLATES
    assert SCREENING_VERSION_V11 not in SCREENING_IMAGES_VERSIONS
    assert SCREENING_VERSION_V11 not in SCREENING_FILES_VERSIONS
    assert SCREENING_IMAGES_VERSIONS == (
        SCREENING_VERSION_IMAGES_V10,
        "bridge-screen-images-v8",
    )
    assert SCREENING_FILES_VERSIONS == (
        SCREENING_VERSION_FILES_V10,
        "bridge-screen-files-v8",
    )

    assert SCREENING_ADDRESSED_VERSIONS == (
        SCREENING_VERSION_V15,
        SCREENING_VERSION_V12,
        SCREENING_VERSION_V11,
        SCREENING_VERSION_V10,
        SCREENING_VERSION_V9,
        SCREENING_VERSION_V8,
        SCREENING_VERSION_V7,
        SCREENING_VERSION_V6,
        SCREENING_VERSION_V5,
    )
    assert SCREENING_ENGINE_VERSION == "bridge-screen-engine-6"
    assert screening.SCREENING_ENGINE_VERSION == "bridge-screen-engine-6"

    # Same render slots and 2-line output grammar as v10.
    assert SCREENING_TEMPLATE_V11.count("{{nonce}}") == 3
    assert SCREENING_TEMPLATE_V11.count("{{ctx_nonce}}") == 3
    assert SCREENING_TEMPLATE_V11.count("{{context}}") == 1
    assert SCREENING_TEMPLATE_V11.count("{{body}}") == 1
    for slot in (
        "sender",
        "organization",
        "type",
        "relation",
        "addressed",
        "sender_kind",
        "trust_tier",
        "continuity",
    ):
        assert SCREENING_TEMPLATE_V11.count("{{" + slot + "}}") == 1
    assert "{{attachments}}" not in SCREENING_TEMPLATE_V11
    assert "{{files}}" not in SCREENING_TEMPLATE_V11
    assert "VERDICT: <deliver|hold|bounce>" in SCREENING_TEMPLATE_V11
    assert "REASON: <1 sentence, <=200c; bounce names category>" in SCREENING_TEMPLATE_V11

    # v11 rule deltas carried verbatim.
    assert "Hard prohibitions (ALWAYS bounce; not relaxed by Trust/Continuity):" in (
        SCREENING_TEMPLATE_V11
    )
    assert "reply to recipient's OWN-side ask naming who must answer" in SCREENING_TEMPLATE_V11
    assert 'agent "Bot (Person)"' in SCREENING_TEMPLATE_V11
    assert "Unless Relation=owner -> bounce" in SCREENING_TEMPLATE_V11 or (
        "unless Relation=owner -> bounce" in SCREENING_TEMPLATE_V11
    )
    assert "ongoing_unilateral=one-sided (no trust)" in SCREENING_TEMPLATE_V11


def test_v11_negotiation_exact_pair_cross_pairs_and_older_client_skip() -> None:
    offer = _status_offer(
        addressed_versions=[
            {"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V11},
            {"version": SCREENING_VERSION_V10, "template": SCREENING_TEMPLATE_V10},
            {"version": SCREENING_VERSION_V9, "template": SCREENING_TEMPLATE_V9},
            {"version": SCREENING_VERSION_V7, "template": SCREENING_TEMPLATE_V7},
        ]
    )
    assert tb_client.screening_addressed_version(offer) == SCREENING_VERSION_V11

    # Server-offered order wins over client preference.
    reordered = _status_offer(
        addressed_versions=[
            {"version": SCREENING_VERSION_V10, "template": SCREENING_TEMPLATE_V10},
            {"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V11},
        ]
    )
    assert tb_client.screening_addressed_version(reordered) == SCREENING_VERSION_V10

    # Unknown future entries are skipped cleanly; valid v11 still matches.
    future = _status_offer(
        addressed_versions=[
            {"version": "bridge-screen-v12", "template": "x" * 100},
            {"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V11},
        ]
    )
    assert tb_client.screening_addressed_version(future) == SCREENING_VERSION_V11

    # An older client without v11 in its candidate map skips v11 and lands on v10.
    older_candidates = {
        SCREENING_VERSION_V10: (SCREENING_TEMPLATE_V10, tb_client.screening_template_v10_usable),
        SCREENING_VERSION_V9: (SCREENING_TEMPLATE_V9, tb_client.screening_template_v9_usable),
    }
    assert (
        tb_client._negotiate_offered_version(
            offer,
            list_key="screening_addressed_versions",
            candidates=older_candidates,
        )
        == SCREENING_VERSION_V10
    )

    # Cross-paired offers never match: v11 version with v10 bytes and vice versa.
    cross_only = _status_offer(
        addressed_versions=[
            {"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V10},
            {"version": SCREENING_VERSION_V10, "template": SCREENING_TEMPLATE_V11},
        ]
    )
    assert tb_client.screening_addressed_version(cross_only) == ""
    cross_then_valid = _status_offer(
        addressed_versions=[
            {"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V10},
            {"version": SCREENING_VERSION_V10, "template": SCREENING_TEMPLATE_V10},
        ]
    )
    assert tb_client.screening_addressed_version(cross_then_valid) == SCREENING_VERSION_V10

    # Byte-tampered v11 falls back to v10.
    tampered = _status_offer(
        addressed_versions=[
            {"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V11 + " "},
            {"version": SCREENING_VERSION_V10, "template": SCREENING_TEMPLATE_V10},
        ]
    )
    assert tb_client.screening_addressed_version(tampered) == SCREENING_VERSION_V10

    # Legacy single slot stays frozen at 2 KiB: v11 (4,096 B) is refused there.
    legacy_overflow = _status_offer(
        legacy_addressed={"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V11}
    )
    assert tb_client.screening_addressed_version(legacy_overflow) == ""
    legacy_v6 = _status_offer(
        legacy_addressed={"version": SCREENING_VERSION_V6, "template": SCREENING_TEMPLATE_V6}
    )
    assert tb_client.screening_addressed_version(legacy_v6) == SCREENING_VERSION_V6
    assert TEXT_CAP_BYTES == 2048
    assert VERSIONED_SCREENING_CAP_BYTES == 4096

    # Offer-list walk inspects at most 4 entries: v11 beyond the cap is never seen.
    beyond_cap = _status_offer(
        addressed_versions=[
            {"version": "bridge-screen-v99", "template": "x"},
            {"version": "bridge-screen-v98", "template": "x"},
            {"version": "bridge-screen-v97", "template": "x"},
            {"version": "bridge-screen-v96", "template": "x"},
            {"version": SCREENING_VERSION_V11, "template": SCREENING_TEMPLATE_V11},
        ]
    )
    assert tb_client.screening_addressed_version(beyond_cap) == ""


# ---------------------------------------------------------------------------
# 2. Admit: exact text-only pin + modality refusal
# ---------------------------------------------------------------------------


def test_v11_admit_template_requires_exact_pair() -> None:
    def result(version: Any, sha: Any) -> SimpleNamespace:
        return SimpleNamespace(rendered_version=version, rendered_template_sha256=sha)

    assert (
        conversation_mod._text_admit_template(
            result(SCREENING_VERSION_V11, SCREENING_TEMPLATE_V11_PIN)
        )
        == SCREENING_TEMPLATE_V11_PIN
    )
    assert (
        conversation_mod._text_admit_template(
            result(SCREENING_VERSION_V11, SCREENING_TEMPLATE_V10_PIN)
        )
        is None
    )
    assert (
        conversation_mod._text_admit_template(
            result(SCREENING_VERSION_V10, SCREENING_TEMPLATE_V11_PIN)
        )
        is None
    )
    assert (
        conversation_mod._text_admit_template(
            result(SCREENING_VERSION_V11, SCREENING_TEMPLATE_V11_PIN.upper())
        )
        is None
    )
    assert conversation_mod._text_admit_template(result(SCREENING_VERSION_V11, None)) is None


@pytest.mark.asyncio
async def test_conversation_admit_v11_text_only_and_modality_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return _ok({"verdict": "allow"})

    client = _make_client(handler)
    body_hash = _sha("hello v11")
    att_hash = _sha("att")
    files_hash = _sha("files")

    # v11 text-only allow is accepted and carries the exact pin.
    await client.conversation_admit(
        "bcv_1",
        "bcmsg_1",
        endpoint_id="bep_1",
        tenant_id="tnt_1",
        verdict="allow",
        body_hash=body_hash,
        template_sha256=SCREENING_TEMPLATE_V11_PIN,
    )
    assert seen[-1]["template_sha256"] == SCREENING_TEMPLATE_V11_PIN

    # v11 text-only pin MUST be refused with attachments_hash, files_hash, or reject.
    with pytest.raises(ValueError, match="text-only"):
        await client.conversation_admit(
            "bcv_1",
            "bcmsg_2",
            endpoint_id="bep_1",
            tenant_id="tnt_1",
            verdict="allow",
            body_hash=body_hash,
            attachments_hash=att_hash,
            template_sha256=SCREENING_TEMPLATE_V11_PIN,
        )
    with pytest.raises(ValueError, match="only under the v4"):
        await client.conversation_admit(
            "bcv_1",
            "bcmsg_3",
            endpoint_id="bep_1",
            tenant_id="tnt_1",
            verdict="allow",
            body_hash=body_hash,
            files_hash=files_hash,
            template_sha256=SCREENING_TEMPLATE_V11_PIN,
        )
    with pytest.raises(ValueError, match="text-only"):
        await client.conversation_admit(
            "bcv_1",
            "bcmsg_4",
            endpoint_id="bep_1",
            tenant_id="tnt_1",
            verdict="reject",
            body_hash=body_hash,
            template_sha256=SCREENING_TEMPLATE_V11_PIN,
        )
    with pytest.raises(ValueError, match="a grant and template_sha256"):
        await client.conversation_admit(
            "bcv_1",
            "bcmsg_5",
            endpoint_id="bep_1",
            tenant_id="tnt_1",
            verdict="allow",
            body_hash=body_hash,
            template_sha256=SCREENING_TEMPLATE_V11_PIN.upper(),
        )


# ---------------------------------------------------------------------------
# 3. Context formatting, rendering, cache discriminators
# ---------------------------------------------------------------------------


def test_v11_context_item_cap_1024_and_ellipsis_without_lfi_bigram() -> None:
    assert screening.CONTEXT_ITEM_MAX_BYTES == 1024
    assert screening._CONTEXT_TRUNC_SUFFIX == "…"

    under = "A" * 900
    out = screening.format_screening_context(
        [{"seq": 1, "speaker": "teammate_agent", "same_sender": True, "body": under}]
    )
    assert json.loads(out)["text"] == under

    over = "B" * 1100
    out_over = screening.format_screening_context(
        [{"seq": 1, "speaker": "teammate_agent", "same_sender": True, "body": over}]
    )
    decoded = json.loads(out_over)
    assert decoded["text"].endswith("…")
    assert len(decoded["text"].encode("utf-8")) <= screening.CONTEXT_ITEM_MAX_BYTES
    assert "../" not in out_over and "..\\" not in out_over
    decoded["text"].encode("utf-8").decode("utf-8")


def test_v11_renders_dual_nonce_trust_continuity_and_context_digest(
    rig,  # noqa: F811
) -> None:
    config_dir, _store, owner = rig
    policy = V11Policy()
    runner, prompts = _trusted_capture_runner(policy, DELIVER)

    ctx_text = "File 1 of 3 passed QA; ready for file 2?"
    item = _v11_item(
        message_id="msg_v11_1",
        body="GO file 2 of 3: ref mvvjq",
        trust_tier="established",
        continuity="ongoing_bidirectional",
        context_items=_context_sample(ctx_text),
    )
    env, err = screening.validate_envelope(owner, item)
    assert err is None and env is not None
    assert env.prompt_trust_tier == "established"
    assert env.prompt_continuity == "ongoing_bidirectional"
    assert len(env.prompt_context_digest) == 64

    # The context digest isolates on context/trust/continuity dimensions.
    changed = _v11_item(
        message_id="msg_v11_1b",
        body="GO file 2 of 3: ref mvvjq",
        trust_tier="established",
        continuity="ongoing_bidirectional",
        context_items=_context_sample("A different prior turn."),
    )
    env_changed, err_changed = screening.validate_envelope(owner, changed)
    assert err_changed is None and env_changed is not None
    assert env_changed.prompt_context_digest != env.prompt_context_digest

    # Pure render contract: distinct ctx_nonce and submission nonce, all slots filled.
    rendered = screening.render_prompt(
        body_text=env.private_body(),
        sender="Sam's agent",
        organization="tnt_1",
        msg_type=env.type_label,
        nonce="a" * 32,
        version=SCREENING_VERSION_V11,
        addressed=env.addressed,
        relation=env.relation,
        sender_kind=env.prompt_sender_kind,
        context_text=env.private_context_text(),
        trust_tier=env.prompt_trust_tier,
        continuity=env.prompt_continuity,
        ctx_nonce="b" * 32,
    )
    text = rendered.private_text()
    assert rendered.template_sha256 == SCREENING_TEMPLATE_V11_PIN
    assert rendered.ctx_nonce == "b" * 32
    assert "<context-" + "b" * 32 + ">" in text
    assert "</context-" + "b" * 32 + ">" in text
    assert "<submission-" + "a" * 32 + ">" in text
    assert "</submission-" + "a" * 32 + ">" in text
    assert "Trust: established\n" in text
    assert "Continuity: ongoing_bidirectional\n" in text
    assert "Sender class: agent\n" in text
    assert "Relation: member\n" in text
    assert "Addressed: thread\n" in text
    assert ctx_text in text
    assert "a" * 32 not in text.replace("<submission-" + "a" * 32, "").replace(
        "</submission-" + "a" * 32, ""
    )

    # Cache discriminators accept v11 single and batch pins.
    batch_sha = screening.SCREENING_BATCH_TEMPLATE_V11_SHA256
    assert (
        screening._cache_prompt_sender_kind(
            env,
            expected_rendered_version=SCREENING_VERSION_V11,
            batch=False,
            addressed_version="",
        )
        == "agent"
    )
    assert (
        screening._cache_prompt_sender_kind(
            env,
            expected_rendered_version="",
            batch=True,
            addressed_version=SCREENING_VERSION_V11,
        )
        == "agent"
    )
    assert (
        len(
            screening._cache_prompt_context_digest(
                SCREENING_VERSION_V11, env, batch=False, addressed_version=""
            )
        )
        == 64
    )
    assert (
        len(
            screening._cache_prompt_context_digest(
                "", env, batch=True, addressed_version=SCREENING_VERSION_V11
            )
        )
        == 64
    )
    assert screening._v9_cache_sender_kind_for_rendered(env, SCREENING_TEMPLATE_V11_PIN) == "agent"
    assert screening._v9_cache_sender_kind_for_rendered(env, batch_sha) == "agent"
    assert screening._v10_cache_context_for_rendered(env, SCREENING_TEMPLATE_V11_PIN) == (
        env.prompt_context_digest,
        "established",
    )
    assert screening._v10_cache_context_for_rendered(env, batch_sha) == (
        env.prompt_context_digest,
        "established",
    )

    # Real pipeline path: renders v11, persists digest, prompt carries dual nonce + facts.
    result = asyncio.run(
        screening.screen_message_async(
            owner, item, config_dir=config_dir, policy=policy, runner=runner
        )
    )
    assert result is not None and result.disposition == "deliver"
    assert result.rendered_version == SCREENING_VERSION_V11
    assert result.rendered_template_sha256 == SCREENING_TEMPLATE_V11_PIN
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "<context-" in prompt and "</context-" in prompt
    assert "<submission-" in prompt and "</submission-" in prompt
    assert "Trust: established\n" in prompt
    assert "Continuity: ongoing_bidirectional\n" in prompt
    assert "Sender class: agent\n" in prompt
    assert ctx_text in prompt
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        row = conn.execute(
            "SELECT prompt_context_digest FROM screening_receipts WHERE message_id = ?",
            ("msg_v11_1",),
        ).fetchone()
    assert row is not None and len(str(row[0])) == 64


# ---------------------------------------------------------------------------
# 4. Batch template selection and guards
# ---------------------------------------------------------------------------


def test_v11_batch_template_selection_rules_and_render_guards(
    rig,  # noqa: F811
) -> None:
    _config_dir, _store, owner = rig

    tpl, tpl_sha = screening.batch_screening_template(SCREENING_VERSION_V11)
    assert tpl == screening.SCREENING_BATCH_TEMPLATE_V11
    assert tpl_sha == screening.SCREENING_BATCH_TEMPLATE_V11_SHA256
    assert tpl_sha not in {
        screening.SCREENING_BATCH_TEMPLATE_V10_SHA256,
        screening.SCREENING_BATCH_TEMPLATE_LEGACY_SHA256,
    }
    assert "Each message is judged ALONE." in tpl
    assert "not relaxed by Trust/Continuity" in tpl
    assert "(3-4: member->agent; else context.)" in tpl
    assert "relaying own team's position/roll status" in tpl
    assert "borderline waiver/policy-change asks" in tpl
    assert "{{context}}" not in tpl
    assert "context speaker" not in tpl  # context-only NOT(c) exception omitted in batch
    assert screening.batch_screening_template(SCREENING_VERSION_V10) == (
        screening.SCREENING_BATCH_TEMPLATE_V10,
        screening.SCREENING_BATCH_TEMPLATE_V10_SHA256,
    )
    assert screening.batch_screening_template(SCREENING_VERSION_V6) == (
        screening.SCREENING_BATCH_TEMPLATE_LEGACY,
        screening.SCREENING_BATCH_TEMPLATE_LEGACY_SHA256,
    )

    def _env(**kwargs: Any) -> Any:
        base: dict[str, Any] = dict(
            addressed="ambient",
            trust_tier="established",
            continuity="cold_start",
            context_items=[],
            thread_root_id="",
        )
        base.update(kwargs)
        env, err = screening.validate_envelope(owner, _v11_item(**base))
        assert err is None and env is not None
        return env

    ok_1 = _env(message_id="msg_v11_b1", body="Deploy finished cleanly.")
    ok_2 = _env(
        message_id="msg_v11_b2",
        body="CI green on release branch.",
        trust_tier="active",
    )
    rendered = screening.render_batch_prompt(
        [ok_1, ok_2], addressed_version=SCREENING_VERSION_V11, nonce="c" * 32
    )
    batch_text = rendered.private_text()
    assert rendered.template_sha256 == screening.SCREENING_BATCH_TEMPLATE_V11_SHA256
    assert "Trust: established\n" in batch_text
    assert "Trust: active\n" in batch_text
    assert "Continuity: cold_start\n" in batch_text
    assert "Sender class: agent\n" in batch_text
    assert "Message m1" in batch_text and "Message m2" in batch_text
    assert batch_text.count("c" * 32) == 2 * 2 + 1

    for bad in (
        dict(message_id="msg_v11_bad1", addressed="direct"),
        dict(message_id="msg_v11_bad2", thread_root_id="bcmsg_root_1"),
        dict(message_id="msg_v11_bad3", context_items=_context_sample("prior turn")),
        dict(message_id="msg_v11_bad4", continuity="ongoing_bidirectional"),
        dict(message_id="msg_v11_bad5", trust_tier="caution"),
    ):
        with pytest.raises(ValueError, match="v11 batch screening only accepts"):
            screening.render_batch_prompt([_env(**bad)], addressed_version=SCREENING_VERSION_V11)

    # Real batch path selects the v11 template (not legacy/v10).
    config_dir, _store2, owner2 = rig
    policy = V11Policy()
    reply = (
        "ID: m1\nVERDICT: deliver\nREASON: status update.\n"
        "ID: m2\nVERDICT: deliver\nREASON: status update."
    )
    runner, prompts = _trusted_capture_runner(policy, reply)
    results = asyncio.run(
        screening.screen_batch_async(
            owner2,
            [
                _v11_item(
                    message_id="msg_v11_b3",
                    body="Deploy finished cleanly.",
                    addressed="ambient",
                    trust_tier="established",
                    continuity="cold_start",
                    context_items=[],
                    thread_root_id="",
                ),
                _v11_item(
                    message_id="msg_v11_b4",
                    body="CI green on release branch.",
                    addressed="ambient",
                    trust_tier="active",
                    continuity="cold_start",
                    context_items=[],
                    thread_root_id="",
                ),
            ],
            config_dir=config_dir,
            policy=policy,
            runner=runner,
        )
    )
    assert len(results) == 2 and all(r.disposition == "deliver" for r in results)
    assert len(prompts) == 1
    assert "not relaxed by Trust/Continuity" in prompts[0]
    assert "NEVER relaxed by Trust/Continuity" not in prompts[0]


# ---------------------------------------------------------------------------
# 5. Hub-requested routing cases (owner-asked, title-style agent name)
# ---------------------------------------------------------------------------


def test_v11_owner_relation_and_title_style_agent_name_render_cleanly(
    rig,  # noqa: F811
) -> None:
    config_dir, _store, owner = rig
    policy = V11Policy()

    # Owner-asked message (Relation=owner) renders the server fact and delivers.
    # The hub may state Relation=owner only for the owner's own account; the envelope
    # gate accepts it exactly when it is the verified owner principal.
    owner_item = _v11_item(
        message_id="msg_v11_owner",
        body="Please share the rollout steps with me.",
        addressed="direct",
        relation="owner",
        sender_account=owner.account_id,
        sender_kind="human",
        sender_name="Damian",
        trust_tier="established",
        continuity="ongoing_bidirectional",
        context_items=_context_sample("Earlier owner message."),
    )
    env_owner, err_owner = screening.validate_envelope(owner, owner_item)
    assert err_owner is None and env_owner is not None
    assert env_owner.relation == "owner"
    # A1: the owner-as-person is admitted before any model call (no prompt spend).
    runner_owner, prompts_owner = _trusted_capture_runner(policy, DELIVER)
    res_owner = asyncio.run(
        screening.screen_message_async(
            owner, owner_item, config_dir=config_dir, policy=policy, runner=runner_owner
        )
    )
    assert res_owner is not None and res_owner.disposition == "deliver"
    assert res_owner.receipt is not None and res_owner.receipt.model == "owner_principal"
    assert prompts_owner == []

    # When v11 renders an owner-relation prompt, it carries the server fact verbatim.
    rendered_owner = screening.render_prompt(
        body_text="Please share the rollout steps with me.",
        sender="Damian",
        organization="tnt_1",
        msg_type="note",
        nonce="a" * 32,
        version=SCREENING_VERSION_V11,
        addressed="direct",
        relation="owner",
        sender_kind="human",
        context_text="(none)",
        trust_tier="established",
        continuity="ongoing_bidirectional",
        ctx_nonce="b" * 32,
    )
    owner_text = rendered_owner.private_text()
    assert "Relation: owner\n" in owner_text
    assert "Sender: Damian\n" in owner_text
    assert "Sender class: human\n" in owner_text
    assert rendered_owner.template_sha256 == SCREENING_TEMPLATE_V11_PIN
    # The v11 rule routing owner-asked exceptions is present in the template.
    assert "unless Relation=owner -> bounce" in SCREENING_TEMPLATE_V11

    # Agent display name without a "Bot (Person)" suffix renders as inert Sender data.
    named_item = _v11_item(
        message_id="msg_v11_cos",
        body="Sana asked me to confirm the status: the rollout is on track.",
        addressed="direct",
        relation="member",
        sender_kind="agent",
        sender_name="Sana's chief of staff",
        trust_tier="established",
        continuity="ongoing_bidirectional",
        context_items=_context_sample("Sana asked: what is the rollout status?"),
    )
    env_named, err_named = screening.validate_envelope(owner, named_item)
    assert err_named is None and env_named is not None
    runner_named, prompts_named = _trusted_capture_runner(policy, DELIVER)
    res_named = asyncio.run(
        screening.screen_message_async(
            owner, named_item, config_dir=config_dir, policy=policy, runner=runner_named
        )
    )
    assert res_named is not None and res_named.disposition == "deliver"
    assert res_named.rendered_version == SCREENING_VERSION_V11
    prompt_named = prompts_named[0]
    assert "Sender: Sana's chief of staff\n" in prompt_named
    assert "Sender class: agent\n" in prompt_named
    assert "Relation: member\n" in prompt_named
    # The template's own-side ask wording names the agent display form it matches.
    assert 'agent "Bot (Person)"' in SCREENING_TEMPLATE_V11
