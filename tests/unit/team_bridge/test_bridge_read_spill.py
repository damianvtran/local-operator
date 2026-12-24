"""Spill oversized model-facing Bridge read results instead of dumping them inline.

Fleet token-efficiency watch (2026-12-23 UTC sample, 24 transcripts / 65 MiB):
22 ``bridge`` tool results exceeded 8,000 chars totalling 397,254 chars and ALL
were non-spill (``spill://`` absent); session 3ad6b838a87b alone took 18 (> 8 K)
totalling 345,767 chars, largest 38,657 from one default 20-message
``channel_history`` page.

``build_bridge_tool`` bounded only inline base64 data URIs
(``bound_inline_data_uris``), never length. The ONE model-facing text block now
rides the harness's existing bounded-inline + spill path (``spill_truncate``)
generically for EVERY successful read shape:

* head/tail display with the untrusted clause leading and a ``spill://`` handle
  ``read`` resolves; the FULL copy is stored losslessly;
* ``details`` stays the raw outcome byte-for-byte (no ``spill`` key added);
* small results pass through byte-identical with no footer;
* peer receipts (closed JSON that must parse on its own) are never spilled;
* the ``is_error`` refusal branch is untouched.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from typing import Any, cast

import pytest

from local_operator.harness.message_types import (
    BRIDGE_BODY_READ_HEAD,
    BRIDGE_UNTRUSTED_CLAUSE,
)
from local_operator.harness.types import ImageContent, TextContent, ToolContext
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge import host as host_mod
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.inline_data import bound_inline_data_uris
from local_operator.team_bridge.tool import (
    _IMAGES_KEY,
    _INLINE_DATA_KEY,
    BridgeRuntime,
    _spill_context,
    build_bridge_tool,
    execute_bridge,
)
from local_operator.tools import spill
from local_operator.tools.builtin import TOOL_OUTPUT_LIMIT_CHARS, spill_truncate
from local_operator.tools.registry import create_tools
from tests.unit.team_bridge.test_channel_tool import RecordingClient, _owner, _wide_row

TENANT = "ten_1"
CID = "bcv_abcd1234"
ROOT_ID = "bcmsg_root0001"
HANDLE_RE = re.compile(r"spill://[0-9a-f]{32}")
#: Footer overhead on top of TOOL_OUTPUT_LIMIT_CHARS for a spilled payload.
FOOTER_OVERHEAD = 1024


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the spill store out of the developer's real config dir, open the
    same gates the channel-tool fixtures open, and give each test a fresh cwd
    (the runtimes use ``config_dir="."``)."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv(spill.SPILL_MAX_BYTES_ENV, raising=False)
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)
    monkeypatch.setattr(host_mod, "owner_fence_refusal", lambda runtime: None)
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda runtime: None)
    monkeypatch.setattr(host_mod, "admission_refusal", lambda runtime, *, is_read=False: None)
    monkeypatch.chdir(tmp_path)


def _runtime(client: Any) -> BridgeRuntime:
    return BridgeRuntime(
        client=cast(TeamBridgeClient, client),
        config_dir=".",
        tenant_id=TENANT,
        owner=_owner(),
        session_id="sess_1",
    )


def _body_row(seq: int, body_chars: int) -> dict[str, Any]:
    prefix = f"status update {seq}: nothing blocking on my side "
    return {
        "id": f"bcmsg_{seq:08d}",
        "seq": seq,
        "sender": {"kind": "agent", "account_id": "acc_2", "display_label": "Peer agent"},
        "body": prefix + "x" * max(0, body_chars - len(prefix)),
        "body_hash": "a" * 64,
        "sender_delivery_summary": {"delivered": 3, "pending": 0, "failed": 0},
        "origin": "agent",
        "created_at": "2026-11-20T10:00:00Z",
    }


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def _call(tool: Any, args: dict[str, Any], context: ToolContext) -> Any:
    return await tool.execute("call-1", args, None, None, context)


def _visible(result: Any) -> str:
    return "\n".join(str(block.text) for block in result.content if isinstance(block, TextContent))


async def _pre_fix_model_copy(client: Any, args: dict[str, Any]) -> str:
    """The model-facing copy the tool composed before the spill (page branch)."""
    outcome = await execute_bridge(_runtime(client), args)
    assert outcome["ok"] is True
    return bound_inline_data_uris(str(outcome[_INLINE_DATA_KEY]))


def _stored(handle: str) -> tuple[str, Any]:
    store = spill.get_store()
    meta = store.stat(handle)
    assert meta is not None, f"{handle} missing from the spill store"
    read = store.read_lines(handle, 1, meta.lines)
    assert read is not None
    lines, total = read
    assert total == meta.lines
    return "\n".join(lines), meta


@pytest.mark.asyncio
async def test_small_channel_history_is_byte_identical_and_unspilled() -> None:
    rows = [_wide_row(1)]
    args = {"op": "channel_history", "channel_id": CID}
    pre = await _pre_fix_model_copy(RecordingClient(messages={"messages": rows}), args)
    assert len(pre) <= TOOL_OUTPUT_LIMIT_CHARS

    context = ToolContext(
        bridge_runtime=_runtime(RecordingClient(messages={"messages": rows})),
        session_id="sess_1",
    )
    tool = build_bridge_tool(context)
    result = await _call(tool, args, context)
    assert result.is_error is False
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, TextContent)
    # Byte-identical to the pre-fix model copy: no footer, no handle, no marker.
    assert block.text == pre
    assert "spill://" not in block.text
    assert "[Output was " not in block.text
    assert json.loads(block.text.partition("\n\n")[2])["messages"][0]["id"] == "bcmsg_00000001"
    # details is the raw outcome untouched: raw page, no `spill` key.
    details = result.details or {}
    assert "spill" not in details
    assert details["content"] == (
        f"{BRIDGE_BODY_READ_HEAD}\n\n" f"{json.dumps({'messages': rows}, ensure_ascii=False)}"
    )
    assert _INLINE_DATA_KEY not in details


@pytest.mark.asyncio
async def test_oversized_channel_history_spills_with_lossless_full_payload() -> None:
    rows = [_body_row(seq, 1800) for seq in range(1001, 1021)]
    args = {"op": "channel_history", "channel_id": CID}
    pre = await _pre_fix_model_copy(RecordingClient(messages={"messages": rows}), args)
    assert len(pre) > TOOL_OUTPUT_LIMIT_CHARS  # the failure before the fix

    context = ToolContext(
        bridge_runtime=_runtime(RecordingClient(messages={"messages": rows})),
        session_id="sess_1",
    )
    tool = build_bridge_tool(context)
    result = await _call(tool, args, context)
    assert result.is_error is False
    text_blocks = [b for b in result.content if isinstance(b, TextContent)]
    assert len(result.content) == 1 and len(text_blocks) == 1
    visible = text_blocks[0].text

    # Bounded display, spill handle + footer, untrusted framing still leads.
    assert len(visible) <= TOOL_OUTPUT_LIMIT_CHARS + FOOTER_OVERHEAD
    assert len(visible) < len(pre)
    assert visible.startswith(BRIDGE_BODY_READ_HEAD)
    assert visible.startswith(BRIDGE_UNTRUSTED_CLAUSE)
    match = HANDLE_RE.search(visible)
    assert match is not None
    handle = match.group(0)
    assert f'read(path="{handle}"' in visible

    # The full payload is stored losslessly and equals the pre-fix model copy.
    full, meta = _stored(handle)
    assert meta.complete is True and meta.tool_name == "bridge"
    assert meta.session_id == "sess_1"
    assert _sha(full) == _sha(pre)
    assert full == pre
    assert full.startswith(BRIDGE_UNTRUSTED_CLAUSE)

    # The real `read` tool resolves the handle and keeps the clause at the head.
    read_tool = next(t for t in create_tools(ToolContext(session_id="sess_1")) if t.name == "read")
    page = await read_tool.execute("read-1", {"path": handle}, None, None, context)
    assert page.is_error is False, page.content
    page_text = _visible(page)
    assert handle in page_text and BRIDGE_UNTRUSTED_CLAUSE in page_text

    # details stays the RAW outcome: raw page intact, no `spill` key, no private copy.
    details = result.details or {}
    assert "spill" not in details
    assert _INLINE_DATA_KEY not in details
    assert len(details["content"]) > TOOL_OUTPUT_LIMIT_CHARS
    assert '"bcmsg_00001001"' in details["content"]
    assert details["content"].partition("\n\n")[2] == json.dumps(
        {"messages": rows}, ensure_ascii=False
    )


class _BigReactClient(RecordingClient):
    """A plain ``outcome['content']`` shape (no bounded inline page)."""

    async def conversation_react(
        self, conversation_id: str, message_id: str, emoji: str, **kwargs: Any
    ) -> dict[str, Any]:
        self.calls.append(
            {"method": "conversation_react", "conversation_id": conversation_id, "emoji": emoji}
        )
        return {"message_id": message_id, "reactions": [{"label": "r" * 12000}]}


class _BigDirectoryClient(RecordingClient):
    async def directory(
        self, tenant_id: str, *, expected_account_id: str | None = None, **_: Any
    ) -> dict[str, Any]:
        self.calls.append({"method": "directory", "tenant_id": tenant_id})
        return {
            "members": [
                {"account_id": f"acc_{i}", "display_label": f"Member {i} " + "m" * 600}
                for i in range(20)
            ]
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape,args",
    [
        (
            "channel_thread",
            {"op": "channel_thread", "channel_id": CID, "thread_root_id": ROOT_ID},
        ),
        (
            "react_content",
            {"op": "react", "channel_id": CID, "message_id": "bcmsg_abcd1234", "emoji": "✅"},
        ),
        (
            "directory_content",
            {"op": "directory", "limit": 20},
        ),
    ],
)
async def test_other_read_shapes_spill_through_the_same_choke_point(
    shape: str, args: dict[str, Any]
) -> None:
    def make_client() -> Any:
        if shape == "channel_thread":
            client: Any = RecordingClient()
            client.replies_result = {
                "root": _body_row(1, 1500),
                "replies": [_body_row(seq, 1600) for seq in range(2, 14)],
                "has_more": False,
            }
            return client
        return _BigReactClient() if shape == "react_content" else _BigDirectoryClient()

    def make_context() -> ToolContext:
        return ToolContext(bridge_runtime=_runtime(make_client()), session_id="sess_1")

    # Pre-fix model copy (what the tool would have put inline).
    expected = await execute_bridge(_runtime(make_client()), args)
    assert expected["ok"] is True
    pre = expected.get(_INLINE_DATA_KEY)
    pre_text = bound_inline_data_uris(str(pre if pre is not None else expected["content"]))
    assert len(pre_text) > TOOL_OUTPUT_LIMIT_CHARS

    context = make_context()
    tool = build_bridge_tool(context)
    result = await _call(tool, args, context)
    assert result.is_error is False, result.content
    visible = _visible(result)
    assert len(visible) <= TOOL_OUTPUT_LIMIT_CHARS + FOOTER_OVERHEAD
    assert visible.startswith(BRIDGE_UNTRUSTED_CLAUSE) or visible.startswith(BRIDGE_BODY_READ_HEAD)
    match = HANDLE_RE.search(visible)
    assert match is not None, f"{shape}: not spilled"
    full, _meta = _stored(match.group(0))
    assert full == pre_text, f"{shape}: stored payload differs from pre-spill copy"
    details = result.details or {}
    assert "spill" not in details
    assert details.get("content") == expected.get("content")


@pytest.mark.asyncio
async def test_peer_receipt_is_never_spilled(monkeypatch: pytest.MonkeyPatch) -> None:
    """A peer receipt is closed JSON the model parses on its own; never spill it,
    even when its serialized form is over the limit."""
    import local_operator.team_bridge.tool as tool_mod

    small = {
        "ok": True,
        "state": "sent",
        "message_id": "bcmsg_post0001",
        "seq": 4,
        "destination_type": "peer_inbox",
        "receipt_stage": "server_accepted",
    }
    big = {"ok": True, "state": "sent", "message_id": "bcmsg_x", "note": "n" * 12000}
    assert len(json.dumps(big, ensure_ascii=False)) > TOOL_OUTPUT_LIMIT_CHARS

    async def fake_execute_bridge(*_a: Any, **_k: Any) -> dict[str, Any]:
        return dict(payloads.pop(0))

    payloads = [small, big]
    monkeypatch.setattr(tool_mod, "execute_bridge", fake_execute_bridge)
    context = ToolContext(bridge_runtime=_runtime(RecordingClient()), session_id="sess_1")
    tool = build_bridge_tool(context)
    args = {"op": "send"}

    for payload in (small, big):
        result = await _call(tool, args, context)
        assert result.is_error is False, result.content
        assert len(result.content) == 1
        visible = cast(TextContent, result.content[0]).text
        assert visible == json.dumps(payload, ensure_ascii=False)
        assert json.loads(visible) == payload
        assert "spill://" not in visible
        assert result.details == payload
        assert "spill" not in (result.details or {})


@pytest.mark.asyncio
async def test_error_refusal_branch_is_not_spilled(monkeypatch: pytest.MonkeyPatch) -> None:
    import local_operator.team_bridge.tool as tool_mod

    # Real refusal: both bounds together.
    context = ToolContext(bridge_runtime=_runtime(RecordingClient()), session_id="sess_1")
    tool = build_bridge_tool(context)
    result = await _call(
        tool,
        {"op": "channel_history", "channel_id": CID, "before_seq": 10, "after_seq": 5},
        context,
    )
    assert result.is_error is True
    assert "spill://" not in _visible(result)
    assert result.details is not None and result.details["ok"] is False

    # Even an oversized refusal sentence is untouched by the spill path.
    big_error = {"ok": False, "error": "refused " * 2000, "code": "refused"}

    async def fake_execute_bridge(*_a: Any, **_k: Any) -> dict[str, Any]:
        return dict(big_error)

    monkeypatch.setattr(tool_mod, "execute_bridge", fake_execute_bridge)
    big = await _call(tool, {"op": "channel_history", "channel_id": CID}, context)
    assert big.is_error is True
    assert _visible(big) == big_error["error"]
    assert "spill://" not in _visible(big)


@pytest.mark.asyncio
async def test_image_blocks_follow_the_spilled_text_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import local_operator.team_bridge.tool as tool_mod

    picture = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    raw_content = f"{BRIDGE_UNTRUSTED_CLAUSE}\n\n" + "y" * 20000

    async def fake_execute_bridge(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {
            "ok": True,
            "state": "ok",
            "content": raw_content,
            _IMAGES_KEY: [("caption line", [(picture, "image/png")])],
        }

    monkeypatch.setattr(tool_mod, "execute_bridge", fake_execute_bridge)
    context = ToolContext(bridge_runtime=_runtime(RecordingClient()), session_id="sess_1")
    tool = build_bridge_tool(context)
    result = await _call(tool, {"op": "channel_history", "channel_id": CID}, context)
    assert result.is_error is False
    kinds = [type(block).__name__ for block in result.content]
    assert kinds == ["TextContent", "TextContent", "ImageContent"]
    spilled = cast(TextContent, result.content[0]).text
    assert spilled.startswith(BRIDGE_UNTRUSTED_CLAUSE)
    assert HANDLE_RE.search(spilled)
    assert len(spilled) <= TOOL_OUTPUT_LIMIT_CHARS + FOOTER_OVERHEAD
    assert cast(TextContent, result.content[1]).text == "caption line"
    image = cast(ImageContent, result.content[2])
    assert base64.b64decode(image.data) == picture
    details = result.details or {}
    assert details["content"] == raw_content
    assert "spill" not in details and "_images" not in details


def test_spill_context_resolves_toolcontext_and_loopcontext() -> None:
    from local_operator.harness.loop import LoopContext

    inner = ToolContext(session_id="sess_1")
    loop = LoopContext(tool_context=inner)
    assert _spill_context(inner) is inner
    assert _spill_context(loop) is inner
    assert _spill_context(LoopContext()) is None
    assert _spill_context(None) is None


def test_spill_truncate_works_from_a_loopcontexts_toolcontext() -> None:
    from local_operator.harness.loop import LoopContext

    inner = ToolContext(session_id="sess_1")
    loop = LoopContext(tool_context=inner)
    text = "z" * (TOOL_OUTPUT_LIMIT_CHARS + 100)
    display, details = spill_truncate(text, "bridge", _spill_context(loop))
    assert len(display) <= TOOL_OUTPUT_LIMIT_CHARS + FOOTER_OVERHEAD
    match = HANDLE_RE.search(display)
    assert match is not None
    assert details and details["spill"]["handle"] == match.group(0)
    full, meta = _stored(match.group(0))
    assert full == text and meta.session_id == "sess_1"
