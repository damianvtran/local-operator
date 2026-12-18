"""Team Bridge ``vault_items`` send, receive, sanitization, and schema gate (Slice 6, S-10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import ToolContext
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge import host as host_mod
from local_operator.team_bridge import read_context
from local_operator.team_bridge.connector.coalesce import merge_metadata
from local_operator.team_bridge.connector.conversation import (
    ConversationCardMetadata,
    _card_from_record,
    _card_record,
    build_conversation_card,
)
from local_operator.team_bridge.store import OwnerSnapshot
from local_operator.team_bridge.tool import (
    BridgeRuntime,
    body_digest,
    build_bridge_tool,
    execute_bridge,
)
from local_operator.team_bridge.types import (
    TeamBridgeTypeError,
    VaultItemPill,
    format_vault_item_hints,
    parse_vault_item_pills,
    validate_vault_items,
)
from local_operator.tools.tool_docs import render_tool_doc
from local_operator.vault_agent import eligibility

VLT_1 = "vlt_" + "a" * 24
VIT_1 = "vit_" + "1" * 24
VLT_2 = "vlt_" + "b" * 24
VIT_2 = "vit_" + "2" * 24
TENANT = "ten_1"


@pytest.fixture(autouse=True)
def _isolated_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)
    monkeypatch.setattr(host_mod, "owner_fence_refusal", lambda runtime: None)
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda runtime: None)
    monkeypatch.setattr(host_mod, "admission_refusal", lambda runtime, *, is_read=False: None)


def _owner() -> OwnerSnapshot:
    return OwnerSnapshot(
        credential_id=1,
        account_id="acc_1",
        tenant_id=TENANT,
        endpoint_id="bep_1",
        canonical_base_url="https://hub.example",
        enrollment_generation=1,
    )


class StubBridgeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.history_rows: list[dict[str, Any]] = []
        self.pair_message: dict[str, Any] = {}

    async def directory_cached_read(self, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], bool]:
        return (
            {
                "members": [
                    {
                        "account_id": "acc_2",
                        "display_label": "Bob",
                        "bridge_enabled": True,
                        "bridge_state": "active",
                        "agent": {"endpoint_id": "bep_peer", "name": "Bob CoS", "state": "active"},
                    }
                ]
            },
            False,
        )

    async def create_conversation(self, body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("create_conversation", {"body": body, **kwargs}))
        return {"id": "bcv_dm123456", "kind": "dm", "member_count": 2}

    async def conversation_send(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("conversation_send", {"conversation_id": conversation_id, **kwargs}))
        return {"id": "bcmsg_sent1", "seq": 1}

    async def send(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("send", kwargs))
        return {"message": {"id": "bmsg_pair1"}}

    async def conversation_messages(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"conversation_id": conversation_id, "messages": list(self.history_rows)}

    async def conversation_replies(
        self, conversation_id: str, thread_root_id: str, **kwargs: Any
    ) -> dict[str, Any]:
        return {
            "conversation_id": conversation_id,
            "root": self.history_rows[0],
            "replies": self.history_rows[1:],
        }

    async def cos_read_messages(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"conversation_id": conversation_id, "messages": list(self.history_rows)}

    async def message(self, message_id: str, **kwargs: Any) -> dict[str, Any]:
        return dict(self.pair_message)


def _runtime(tmp_path: Path, client: StubBridgeClient) -> BridgeRuntime:
    return BridgeRuntime(
        config_dir=tmp_path,
        owner=_owner(),
        tenant_id=TENANT,
        session_id="sess-1",
        client=client,  # type: ignore[arg-type]
    )


def test_validate_vault_items_enforces_regex_bounds_dedupe_and_normalization() -> None:
    # Accepts plain {vault_id, item_id} and {kind: "vault_item", ...}.
    normalized = validate_vault_items(
        [
            {"vault_id": VLT_1, "item_id": VIT_1},
            {"kind": "vault_item", "vault_id": VLT_2, "item_id": VIT_2},
        ]
    )
    assert normalized == [
        {"vault_id": VLT_1, "item_id": VIT_1},
        {"vault_id": VLT_2, "item_id": VIT_2},
    ]

    # Duplicate refused.
    with pytest.raises(TeamBridgeTypeError, match="duplicate"):
        validate_vault_items(
            [
                {"vault_id": VLT_1, "item_id": VIT_1},
                {"vault_id": VLT_1, "item_id": VIT_1},
            ]
        )

    # >10 refused.
    eleven = [{"vault_id": VLT_1, "item_id": f"vit_{i:024x}"} for i in range(11)]
    with pytest.raises(TeamBridgeTypeError, match="at most 10"):
        validate_vault_items(eleven)

    # Bad regex, uppercase hex, traversal, wrong kind, extra keys all refused.
    for bad in (
        [{"vault_id": "vlt_" + "A" * 24, "item_id": VIT_1}],
        [{"vault_id": "../vlt_" + "a" * 24, "item_id": VIT_1}],
        [{"vault_id": VLT_1, "item_id": "vit_short"}],
        [{"kind": "other", "vault_id": VLT_1, "item_id": VIT_1}],
        [{"vault_id": VLT_1, "item_id": VIT_1, "plaintext": "nope"}],
    ):
        with pytest.raises(TeamBridgeTypeError):
            validate_vault_items(bad)


def test_bridge_tool_schema_hides_vault_items_when_vault_gate_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, StubBridgeClient())
    ctx = ToolContext(bridge_runtime=runtime)

    monkeypatch.setattr(eligibility, "is_open", lambda _root: False)
    closed = build_bridge_tool(ctx)
    assert closed is not None
    assert "vault_items" not in closed.parameters["properties"]
    assert "vault_share" not in render_tool_doc(closed)

    monkeypatch.setattr(eligibility, "is_open", lambda _root: True)
    opened = build_bridge_tool(ctx)
    assert opened is not None
    assert "vault_items" in opened.parameters["properties"]
    assert "from vault_share, not grants" in render_tool_doc(opened)


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [False, True])
async def test_model_receipt_does_not_claim_access_or_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pending: bool
) -> None:
    class Client(StubBridgeClient):
        async def conversation_send(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
            result = await super().conversation_send(conversation_id, **kwargs)
            if pending:
                return {"status": "pending_approval", "approval_id": "boa_test"}
            return result

    monkeypatch.setattr(eligibility, "is_open", lambda _root: True)
    client = Client()
    ctx = ToolContext(bridge_runtime=_runtime(tmp_path, client))
    tool = build_bridge_tool(ctx)
    assert tool is not None
    refs = [{"vault_id": VLT_1, "item_id": VIT_1}]
    receipt = await tool.execute(
        "post",
        {"op": "channel_post", "channel_id": "bcv_room1234", "vault_items": refs},
        None,
        None,
        ctx,
    )
    assert not receipt.is_error and receipt.details is not None
    assert receipt.details["vault_items"] == refs
    assert ("Not delivered yet" in receipt.text) is pending
    assert ("no access grant or proof of receipt" in receipt.text) is not pending
    assert "Vault reference only" not in repr(client.calls)


@pytest.mark.asyncio
async def test_dm_and_channel_post_support_vault_items_and_send_reply_refuse(
    tmp_path: Path,
) -> None:
    client = StubBridgeClient()
    runtime = _runtime(tmp_path, client)
    pills = [{"vault_id": VLT_1, "item_id": VIT_1}]

    # 1. channel_post with empty body + vault_items succeeds and passes vault_items.
    cp = await execute_bridge(
        runtime,
        {"op": "channel_post", "channel_id": "bcv_room1234", "body": "", "vault_items": pills},
    )
    assert cp["ok"] is True, cp
    assert cp["vault_items"] == pills
    assert client.calls[-1][0] == "conversation_send"
    assert client.calls[-1][1]["vault_items"] == pills

    # 2. channel_post WITHOUT vault_items omits the vault_items kwarg completely.
    cp_plain = await execute_bridge(
        runtime,
        {"op": "channel_post", "channel_id": "bcv_room1234", "body": "plain text"},
    )
    assert cp_plain["ok"] is True, cp_plain
    assert "vault_items" not in client.calls[-1][1]

    # 3. dm with empty body + vault_items succeeds.
    dm = await execute_bridge(
        runtime,
        {"op": "dm", "endpoint_id": "bep_peer", "body": "", "vault_items": pills},
    )
    assert dm["ok"] is True, dm
    assert dm["vault_items"] == pills
    assert client.calls[-1][0] == "conversation_send"
    assert client.calls[-1][1]["vault_items"] == pills

    # 4. MAJOR-1: legacy send/reply do not support vault_items on agent-server
    # and must refuse cleanly without touching the wire or outbox.
    calls_before = len(client.calls)
    refused_send = await execute_bridge(
        runtime,
        {"op": "send", "to": {"account_id": "acc_2"}, "text": "hello", "vault_items": pills},
    )
    assert refused_send["ok"] is False and refused_send["code"] == "invalid_request"
    assert "dm and channel_post" in refused_send["error"]

    refused_reply = await execute_bridge(
        runtime,
        {
            "op": "reply",
            "to": {"account_id": "acc_2"},
            "thread_id": "bth_1",
            "text": "hello",
            "vault_items": pills,
        },
    )
    assert refused_reply["ok"] is False and refused_reply["code"] == "invalid_request"
    assert len(client.calls) == calls_before

    # 5. vault_items on non-message ops is refused.
    bad_op = await execute_bridge(
        runtime,
        {"op": "channel_history", "channel_id": "bcv_room1234", "vault_items": pills},
    )
    assert bad_op["ok"] is False and bad_op["code"] == "invalid_request"


@pytest.mark.asyncio
async def test_incoming_reads_and_wake_cards_surface_sanitized_vault_item_hints(
    tmp_path: Path,
) -> None:
    client = StubBridgeClient()
    client.history_rows = [
        {
            "id": "bcmsg_1",
            "seq": 1,
            "body": "Here is the deploy credential",
            "sender": {"kind": "human", "account_id": "acc_2", "label": "Alice"},
            "vault_items": [
                {
                    "kind": "vault_item",
                    "vault_id": VLT_1,
                    "item_id": VIT_1,
                    "leaked_extra": "NEVER_SHOW_THIS",
                },
                {"vault_id": "bad_id", "item_id": "bad_item"},
            ],
        },
        {
            "id": "bcmsg_2",
            "seq": 2,
            "body": "Follow-up",
            "sender": {"kind": "human", "account_id": "acc_2", "label": "Alice"},
            "vault_items": [
                {"kind": "vault_item", "vault_id": VLT_2, "item_id": VIT_2},
                {"kind": "wrong_kind", "vault_id": VLT_1, "item_id": VIT_2},
            ],
        },
    ]
    runtime = _runtime(tmp_path, client)
    tool = build_bridge_tool(ToolContext(bridge_runtime=runtime))
    assert tool is not None

    # channel_history
    hist = await tool.execute(
        "c-hist",
        {"op": "channel_history", "channel_id": "bcv_room1234"},
        None,
        None,
        ToolContext(bridge_runtime=runtime),
    )
    assert not hist.is_error, hist.text
    assert "references only, not authorization" in hist.text
    assert "If independently authorized and the tool offers it" in hist.text
    assert f'secret(op="vault_resolve", vault_id="{VLT_1}", item_id="{VIT_1}")' in hist.text
    assert f'secret(op="vault_resolve", vault_id="{VLT_2}", item_id="{VIT_2}")' in hist.text
    assert "NEVER_SHOW_THIS" not in hist.text
    # JSON page after the first blank line still parses cleanly and keeps only sanitized pills.
    _, page_json = hist.text.split("\n\n", 1)
    parsed_page = json.loads(page_json)
    assert parsed_page["messages"][0]["vault_items"] == [
        {"kind": "vault_item", "vault_id": VLT_1, "item_id": VIT_1}
    ]

    # channel_thread
    thread = await tool.execute(
        "c-thread",
        {"op": "channel_thread", "channel_id": "bcv_room1234", "thread_root_id": "bcmsg_1"},
        None,
        None,
        ToolContext(bridge_runtime=runtime),
    )
    assert not thread.is_error, thread.text
    assert f'secret(op="vault_resolve", vault_id="{VLT_1}", item_id="{VIT_1}")' in thread.text
    assert "NEVER_SHOW_THIS" not in thread.text

    # take_up
    body_text = "Use this secret"
    client.pair_message = {
        "message": {
            "id": "bmsg_1",
            "body": {"text": body_text},
            "vault_items": [{"kind": "vault_item", "vault_id": VLT_1, "item_id": VIT_1}],
        }
    }
    taken = await tool.execute(
        "c-take",
        {
            "op": "take_up",
            "message_id": "bmsg_1",
            "body_sha256": body_digest(body_text),
        },
        None,
        None,
        ToolContext(bridge_runtime=runtime),
    )
    assert not taken.is_error, taken.text
    assert f'secret(op="vault_resolve", vault_id="{VLT_1}", item_id="{VIT_1}")' in taken.text

    # read_context._row allowlists vault_items without leaking extra fields.
    from local_operator.team_bridge.types import MessageRef

    read_ctx = read_context.ReadContext(owner=_owner(), access=None)
    msg_ref = MessageRef(
        message_id="bmsg_1",
        thread_id="bth_1",
        tenant_id=TENANT,
        message_type="note",
        body_hash="0" * 64,
        seq=1,
        origin="peer",
        delivery_state="delivered",
        state_at="2026-12-01T00:00:00Z",
        sender_account_id="acc_2",
        sender_endpoint_id="bep_peer",
        recipient_account_id="acc_1",
        recipient_endpoint_id="bep_1",
        request_state=None,
        request_expires_at=None,
        request_ref=None,
    )
    row = read_context._row(
        read_ctx,
        msg_ref,
        {
            "id": "bmsg_1",
            "vault_items": [
                {
                    "kind": "vault_item",
                    "vault_id": VLT_1,
                    "item_id": VIT_1,
                    "secret": "NEVER_SHOW",
                }
            ],
        },
        None,
    )
    assert row["vault_items"] == [{"kind": "vault_item", "vault_id": VLT_1, "item_id": VIT_1}]
    assert "NEVER_SHOW" not in repr(row)

    # Conversation wake card includes the structured Vault item hint line.
    meta = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=True,
        message_id="bcmsg_1",
        conversation_seq=1,
        vault_items=parse_vault_item_pills(
            [{"kind": "vault_item", "vault_id": VLT_1, "item_id": VIT_1}]
        ),
    )
    card = build_conversation_card(meta)
    assert format_vault_item_hints((VaultItemPill(vault_id=VLT_1, item_id=VIT_1),)) in card


def test_card_record_replay_round_trip_and_rollback_safety() -> None:
    """BLOCKER-2 regression: empty vault_items omitted for rollback safety;
    non-empty pills round-trip through _card_record -> _card_from_record ->
    build_conversation_card without AttributeError."""

    empty_meta = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=False,
        message_id="bcmsg_1",
        conversation_seq=1,
    )
    empty_record = _card_record(empty_meta)
    assert "vault_items" not in json.loads(empty_record)
    rebuilt_empty = _card_from_record(empty_record, empty_meta, ["bcmsg_1"])
    assert rebuilt_empty.vault_items == ()
    assert build_conversation_card(rebuilt_empty)

    pill = VaultItemPill(vault_id=VLT_1, item_id=VIT_1)
    pill_meta = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=True,
        message_id="bcmsg_2",
        conversation_seq=2,
        vault_items=(pill,),
    )
    pill_record = _card_record(pill_meta)
    assert json.loads(pill_record)["vault_items"] == [pill.to_dict()]
    rebuilt = _card_from_record(pill_record, pill_meta, ["bcmsg_2"])
    assert rebuilt.vault_items == (pill,)
    rendered = build_conversation_card(rebuilt)
    assert format_vault_item_hints((pill,)) in rendered


def test_coalesce_merge_metadata_preserves_and_deduplicates_vault_items() -> None:
    """MAJOR-2 regression: a follow-up text message in a coalesced burst must
    never drop Vault item pills from earlier messages in the burst."""

    p1 = VaultItemPill(vault_id=VLT_1, item_id=VIT_1)
    p2 = VaultItemPill(vault_id=VLT_2, item_id=VIT_2)
    m1 = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=False,
        message_id="bcmsg_1",
        conversation_seq=1,
        vault_items=(p1,),
    )
    m2 = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=False,
        message_id="bcmsg_2",
        conversation_seq=2,
        vault_items=(),
    )
    m3 = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=False,
        message_id="bcmsg_3",
        conversation_seq=3,
        vault_items=(p1, p2),
    )

    # Pill followed by text-only follow-up preserves pill from message 1.
    merged_pair = merge_metadata([m1, m2])
    assert merged_pair.vault_items == (p1,)
    assert format_vault_item_hints((p1,)) in build_conversation_card(merged_pair)

    # Three-message burst deduplicates p1 and preserves chronological order.
    merged_three = merge_metadata([m1, m2, m3])
    assert merged_three.vault_items == (p1, p2)

    # Bound at VAULT_ITEMS_MAX_PER_MESSAGE (10).
    many_pills = tuple(VaultItemPill(vault_id=VLT_1, item_id=f"vit_{i:024x}") for i in range(6))
    more_pills = tuple(VaultItemPill(vault_id=VLT_2, item_id=f"vit_{i:024x}") for i in range(6))
    m_a = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=False,
        message_id="bcmsg_a",
        conversation_seq=10,
        vault_items=many_pills,
    )
    m_b = ConversationCardMetadata(
        conversation_id="bcv_room1234",
        tenant_id=TENANT,
        conversation_label="#deploy",
        sender_label="Alice",
        sender_kind="human",
        mention=False,
        message_id="bcmsg_b",
        conversation_seq=11,
        vault_items=more_pills,
    )
    assert len(merge_metadata([m_a, m_b]).vault_items) == 10
