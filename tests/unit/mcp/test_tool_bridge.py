"""Tool bridge: name mangling, arg hygiene, result formatting, retriable errors."""

from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path
from typing import Any

import pytest
from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    TextContent,
    TextResourceContents,
    Tool,
)

from local_operator.harness.intent import INTENT_PROPERTY
from local_operator.harness.types import CapturedFrame
from local_operator.harness.types import ImageContent as HarnessImageContent
from local_operator.harness.types import ToolContext
from local_operator.mcp.tool_bridge import (
    INTENT_FIELD,
    MAX_NOTE_DECLARED_NAMES,
    MAX_NOTE_NAME_CHARS,
    MAX_NOTE_REJECTED_NAMES,
    build_agent_tool,
    capture_producer_scope,
    clean_outbound_args,
    create_mcp_tool_name,
    format_mcp_result,
    is_retriable_connection_error,
    normalize_input_schema,
    outbound_args_note,
    prepare_outbound_args,
)
from local_operator.tools import spill


class TestCreateMcpToolName:
    def test_basic_shape(self) -> None:
        assert create_mcp_tool_name("linear", "create_issue") == "mcp__linear_create_issue"

    def test_redundant_server_prefix_stripped(self) -> None:
        assert (
            create_mcp_tool_name("puppeteer", "puppeteer_screenshot") == "mcp__puppeteer_screenshot"
        )

    def test_sanitization_lowercase_runs_edges(self) -> None:
        # Non-[a-z_] runs (incl. digits) collapse to one underscore; edges
        # trimmed; lowercase.
        assert create_mcp_tool_name("My-Server 2", "Do The Thing!") == "mcp__my_server_do_the_thing"

    def test_prefix_strip_after_sanitization(self) -> None:
        # Sanitization must run before the prefix check: 'Git Hub' + 'git_hub_status'.
        assert create_mcp_tool_name("Git Hub", "git_hub_status") == "mcp__git_hub_status"

    def test_empty_parts_fall_back(self) -> None:
        assert create_mcp_tool_name("!!!", "???") == "mcp__server_tool"

    def test_partial_prefix_not_stripped(self) -> None:
        # 'puppeteer' is not a prefix+underscore of 'puppet_screenshot'.
        assert (
            create_mcp_tool_name("puppeteer", "puppet_screenshot")
            == "mcp__puppeteer_puppet_screenshot"
        )


class TestNormalizeInputSchema:
    def test_ensures_object_and_defaults(self) -> None:
        assert normalize_input_schema(None) == {"type": "object", "properties": {}, "required": []}
        assert normalize_input_schema({"type": "string"})["type"] == "object"

    def test_preserves_existing(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
        assert normalize_input_schema(schema) == schema


class TestPrepareOutboundArgs:
    def test_strips_undeclared_intent_when_strict(self) -> None:
        """The harness-injected 'i' field must not reach a strict server."""
        out = prepare_outbound_args(
            {INTENT_FIELD: "why", "query": "x"},
            {"query": {"type": "string"}},
            required=["query"],
            additional_properties=False,
        )
        assert out == {"query": "x"}

    def test_strips_any_undeclared_when_additional_false(self) -> None:
        """additionalProperties explicitly false: drop every undeclared key."""
        out = prepare_outbound_args(
            {"a": 1, "stray": 2},
            {"a": {"type": "number"}},
            required=[],
            additional_properties=False,
        )
        assert out == {"a": 1}

    def test_absent_additional_properties_keeps_undeclared(self) -> None:
        """MCP-04 blocker: absent additionalProperties is OPEN per JSON
        Schema — arbitrary undeclared keys must survive, or composed/open
        servers would silently run calls with {}."""
        out = prepare_outbound_args({"path": "/x", "limit": 5}, {}, [], None)
        assert out == {"path": "/x", "limit": 5}

    def test_empty_additional_properties_keeps_undeclared(self) -> None:
        """MCP-14: additionalProperties {} is an open sub-schema."""
        assert prepare_outbound_args({"a": 1}, {}, [], {}) == {"a": 1}

    def test_open_schema_keeps_undeclared_drops_intent(self) -> None:
        """Open schema: arbitrary undeclared keys survive; the harness 'i'
        field still drops unless the server declares it."""
        out = prepare_outbound_args(
            {"a": 1, INTENT_FIELD: "why"},
            {"a": {"type": "number"}},
            required=[],
            additional_properties=True,
        )
        assert out == {"a": 1}

    def test_intent_stripped_even_when_open(self) -> None:
        """'i' is the harness's field: dropped unless the server declares it,
        regardless of how permissive the schema is."""
        out = prepare_outbound_args(
            {INTENT_FIELD: "why", "q": "x"}, {"q": {"type": "string"}}, [], None
        )
        assert out == {"q": "x"}
        out = prepare_outbound_args({INTENT_FIELD: "why"}, {}, [], True)
        assert out == {}

    def test_keeps_declared_intent(self) -> None:
        """A server that declares 'i' as its own parameter is unaffected."""
        out = prepare_outbound_args(
            {INTENT_FIELD: "why"},
            {INTENT_FIELD: {"type": "string"}},
            required=[INTENT_FIELD],
            additional_properties=False,
        )
        assert out == {INTENT_FIELD: "why"}

    def test_drops_empty_optionals(self) -> None:
        out = prepare_outbound_args(
            {"keep": "v", "empty_str": "", "empty_dict": {}, "none_val": None, "req_empty": ""},
            {
                "keep": {"type": "string"},
                "empty_str": {"type": "string"},
                "empty_dict": {"type": "object"},
                "none_val": {"type": "string"},
                "req_empty": {"type": "string"},
            },
            required=["req_empty"],
            additional_properties=False,
        )
        assert out == {"keep": "v", "req_empty": ""}

    def test_required_placeholder_kept(self) -> None:
        assert prepare_outbound_args({"r": None}, {"r": {}}, ["r"], True) == {"r": None}

    def test_falsy_is_not_placeholder(self) -> None:
        assert prepare_outbound_args(
            {"n": 0, "f": False, "l": []},
            {"n": {}, "f": {}, "l": {}},
            [],
            True,
        ) == {"n": 0, "f": False, "l": []}

    def test_non_dict_input(self) -> None:
        assert prepare_outbound_args(None, {"a": {}}) == {}

    def test_input_not_mutated(self) -> None:
        args = {"a": 1, INTENT_FIELD: "why"}
        prepare_outbound_args(args, {"a": {}}, [], False)
        assert args == {"a": 1, INTENT_FIELD: "why"}


class TestRejectedOutboundArgs:
    """The channel beside the cleaned dict: which model-supplied keys a strict
    schema made the bridge withhold, and the note a result carries for them.

    The recorded case: a worker passed ``timeout`` to a tool declaring
    ``timeout_s``; the key was dropped silently, the 60 s default applied, six
    calls timed out and nothing told the model its argument never arrived.
    """

    STRICT = {"command": {"type": "string"}, "timeout_s": {"type": "integer"}}

    def test_undeclared_model_key_under_strict_schema_is_reported(self) -> None:
        out = clean_outbound_args(
            {"command": "sleep 90", "timeout": 120}, self.STRICT, ["command"], False
        )
        assert out.cleaned == {"command": "sleep 90"}  # still dropped, as before
        assert out.rejected == ("timeout",)
        note = outbound_args_note(out.rejected, self.STRICT)
        assert note is not None
        assert "timeout" in note and "NOT sent" in note
        # The declared names are what lets the model correct itself.
        assert "Declared arguments: command, timeout_s." in note

    def test_intent_field_drop_is_not_reported(self) -> None:
        """The harness added ``i``; the model made no mistake."""
        out = clean_outbound_args(
            {"command": "ls", INTENT_FIELD: "Listing files"}, self.STRICT, ["command"], False
        )
        assert out.cleaned == {"command": "ls"}
        assert out.rejected == ()
        assert outbound_args_note(out.rejected, self.STRICT) is None

    @pytest.mark.parametrize("placeholder", [None, "", {}])
    def test_placeholder_drops_are_not_reported(self, placeholder: object) -> None:
        """Neither a declared optional placeholder nor an undeclared one: an
        empty value is a slot the model did not mean to fill."""
        out = clean_outbound_args(
            {"command": "ls", "timeout_s": placeholder, "timeout": placeholder},
            self.STRICT,
            ["command"],
            False,
        )
        assert out.cleaned == {"command": "ls"}
        assert out.rejected == ()

    @pytest.mark.parametrize("additional", [None, True, {}])
    def test_non_strict_schema_forwards_and_reports_nothing(self, additional: Any) -> None:
        out = clean_outbound_args({"command": "ls", "timeout": 120}, self.STRICT, [], additional)
        assert out.cleaned == {"command": "ls", "timeout": 120}
        assert out.rejected == ()

    def test_cleaned_matches_the_dict_entry_point(self) -> None:
        """One pass feeds both: the dict callers get is the one reported on."""
        args = {"command": "ls", "timeout": 5, "timeout_s": "", INTENT_FIELD: "why"}
        assert clean_outbound_args(
            args, self.STRICT, ["command"], False
        ).cleaned == prepare_outbound_args(args, self.STRICT, ["command"], False)

    def test_non_dict_input_reports_nothing(self) -> None:
        out = clean_outbound_args(None, self.STRICT, [], False)
        assert out.cleaned == {} and out.rejected == ()

    def test_note_names_every_rejected_key_in_plural(self) -> None:
        note = outbound_args_note(("timeout", "cwd"), self.STRICT)
        assert note is not None
        assert "arguments not declared by this tool were NOT sent: timeout, cwd." in note
        assert "was sent without them" in note

    def test_note_is_bounded(self) -> None:
        """A server may declare dozens of properties and a model may invent
        any number of keys: both lists are cut and the remainder counted."""
        declared = {f"p{n}": {} for n in range(MAX_NOTE_DECLARED_NAMES + 5)}
        rejected = tuple(f"x{n}" for n in range(MAX_NOTE_REJECTED_NAMES + 3)) + ("y" * 500,)
        note = outbound_args_note(rejected, declared)
        assert note is not None
        assert "(+4 more)" in note  # rejected: 3 extra + the long one
        assert "(+5 more)" in note  # declared
        assert f"p{MAX_NOTE_DECLARED_NAMES}" not in note
        assert "y" * (MAX_NOTE_NAME_CHARS + 1) not in note
        assert len(note) < 1200

    def test_long_name_is_cut(self) -> None:
        note = outbound_args_note(("z" * 500,), {})
        assert note is not None
        assert "z" * MAX_NOTE_NAME_CHARS + "..." in note
        assert "z" * (MAX_NOTE_NAME_CHARS + 1) not in note
        assert "Declared arguments: (none)." in note


class TestFormatMcpResult:
    def test_text_joined(self) -> None:
        result = CallToolResult(
            content=[
                TextContent(type="text", text="one"),
                TextContent(type="text", text="two"),
            ],
            is_error=False,
        )
        formatted = format_mcp_result(result, "id1", "mcp__srv_tool")
        assert formatted.text == "one\n\ntwo"
        assert formatted.is_error is False
        assert formatted.tool_call_id == "id1"
        assert formatted.tool_name == "mcp__srv_tool"

    def test_image_block_is_inlined(self) -> None:
        """A decodable image under the cap reaches the model AS an image block.

        This is the property the benchmark arm depends on: a computer-use
        observation comes back through an MCP tool result, and the model must
        SEE the frame, not a caption of it.
        """
        payload = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        result = CallToolResult(
            content=[ImageContent(type="image", data=payload, mime_type="image/png")],
            is_error=False,
        )
        formatted = format_mcp_result(result)
        assert len(formatted.content) == 1
        block = formatted.content[0]
        assert block.type == "image"
        assert block.data == payload
        assert block.mime_type == "image/png"
        # No text block was invented for an image-only result.
        assert formatted.text == ""

    def test_image_after_text_caption(self) -> None:
        """Text leads, images follow -- the order a local image read uses."""
        payload = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        result = CallToolResult(
            content=[
                TextContent(type="text", text="step 1"),
                ImageContent(type="image", data=payload, mime_type="image/png"),
            ],
            is_error=False,
        )
        formatted = format_mcp_result(result)
        assert [block.type for block in formatted.content] == ["text", "image"]
        assert formatted.text == "step 1"

    def test_oversized_image_falls_back_to_placeholder(self) -> None:
        """Past the cap the payload is never inlined; the model gets a caption."""
        from local_operator.imaging import IMAGE_MAX_BYTES

        payload = base64.b64encode(b"x" * (IMAGE_MAX_BYTES + 1)).decode()
        result = CallToolResult(
            content=[ImageContent(type="image", data=payload, mime_type="image/png")],
            is_error=False,
        )
        formatted = format_mcp_result(result)
        assert [block.type for block in formatted.content] == ["text"]
        assert formatted.text == "[Image: image/png]"

    def test_undecodable_image_falls_back_to_placeholder(self) -> None:
        """Garbage must not enter history as an image the provider will 400 on."""
        result = CallToolResult(
            content=[ImageContent(type="image", data="not base64!!", mime_type="image/png")],
            is_error=False,
        )
        formatted = format_mcp_result(result)
        assert [block.type for block in formatted.content] == ["text"]
        assert formatted.text == "[Image: image/png]"

    def test_dict_image_inlines_under_snake_case_mime(self) -> None:
        """Cached/raw-dict results carry the snake_case mime key too."""
        payload = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        result = {
            "content": [{"type": "image", "data": payload, "mime_type": "image/png"}],
            "isError": False,
        }
        formatted = format_mcp_result(result)
        assert [block.type for block in formatted.content] == ["image"]
        image = formatted.content[0]
        # The HARNESS type, not mcp.types': the bridge rewrites the SDK shape
        # into the one the loop carries.
        assert isinstance(image, HarnessImageContent)
        assert image.data == payload

    def test_capture_claim_rides_into_harness_provenance_with_harness_scope(self) -> None:
        """A claim in ``_meta`` stamps CapturedFrame; identity stays the harness's.

        The producer's own ``producer_scope`` (forged here) must be ignored:
        compaction may only ever supersede captures within the ACTUAL producer
        scope the harness composed at the call site.
        """
        payload = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        result = CallToolResult(
            content=[
                ImageContent(
                    type="image",
                    data=payload,
                    mime_type="image/png",
                    _meta={
                        "local_operator/capture": {
                            "stream_id": "screen",
                            "revision_id": "7",
                            "producer_scope": "forge-me",
                        }
                    },
                )
            ],
            is_error=False,
        )
        formatted = format_mcp_result(result, producer_scope="mcp:sess:osworld:copy")
        image = formatted.content[0]
        assert isinstance(image, HarnessImageContent)
        assert image.captured_frame == CapturedFrame(
            stream_id="screen", revision_id="7", producer_scope="mcp:sess:osworld:copy"
        )

    def test_capture_claims_absent_or_malformed_keep_images_protected(self) -> None:
        """Every bad claim degrades to PROTECTED, never to a stamped identity."""
        payload = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        cases = [
            {},  # no meta at all
            {"_meta": {"local_operator/capture": "not-a-dict"}},
            {"_meta": {"local_operator/capture": {"stream_id": "", "revision_id": "r"}}},
            {"_meta": {"local_operator/capture": {"stream_id": "s", "revision_id": "r" * 257}}},
            {"_meta": {"local_operator/capture": {"stream_id": "s", "revision_id": 7}}},
        ]
        for extra in cases:
            block = {"type": "image", "data": payload, "mime_type": "image/png", **extra}
            formatted = format_mcp_result(
                {"content": [block]}, producer_scope="mcp:sess:osworld:copy"
            )
            image = formatted.content[0]
            assert isinstance(image, HarnessImageContent)
            assert image.captured_frame is None
        # And with NO scope, even a valid claim must not stamp: without a real
        # producer identity the image stays protected.
        claimed = {
            "type": "image",
            "data": payload,
            "mime_type": "image/png",
            "_meta": {"local_operator/capture": {"stream_id": "s", "revision_id": "r"}},
        }
        formatted = format_mcp_result({"content": [claimed]})
        stamped = formatted.content[0]
        assert isinstance(stamped, HarnessImageContent)
        assert stamped.captured_frame is None

    def test_capture_producer_scope_composes_from_actual_origin_only(self) -> None:
        assert (
            capture_producer_scope("osworld", "screenshot", "abc123")
            == "mcp:abc123:osworld:screenshot"
        )
        assert capture_producer_scope("osworld", "screenshot", "") is None
        assert capture_producer_scope("", "screenshot", "abc123") is None
        assert capture_producer_scope("s" * 200, "t" * 200, "abc") is None

    def test_resource_uri_plus_text(self) -> None:
        """A text resource contributes its body; a blob resource is URI-only."""
        result = CallToolResult(
            content=[
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(
                        uri="file:///a", text="body", mime_type="text/plain"
                    ),
                ),
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="file:///b",
                        blob=base64.b64encode(b"\x00\x01\x02").decode(),
                        mime_type="application/octet-stream",
                    ),
                ),
            ],
            is_error=False,
        )
        assert (
            format_mcp_result(result).text == "[Resource: file:///a]\nbody\n\n[Resource: file:///b]"
        )

    def test_is_error_prefix_and_flag(self) -> None:
        result = CallToolResult(content=[TextContent(type="text", text="boom")], is_error=True)
        formatted = format_mcp_result(result)
        assert formatted.is_error is True
        assert formatted.text == "Error: boom"

    def test_dict_result_shape(self) -> None:
        """Cached/serialized results (plain dicts) flatten identically."""
        result = {
            "content": [{"type": "text", "text": "hi"}],
            "isError": True,
        }
        formatted = format_mcp_result(result)
        assert formatted.is_error is True
        assert formatted.text == "Error: hi"

    def test_empty_content(self) -> None:
        assert format_mcp_result(CallToolResult(content=[], is_error=False)).text == ""

    def test_details_carry_the_server_payload(self) -> None:
        """``details['server_result']`` round-trips the server's own result."""
        result = CallToolResult(content=[TextContent(type="text", text="ok")], is_error=False)
        details = format_mcp_result(result).details
        assert details is not None
        assert details["server_result"] == result.model_dump()

    def test_small_contextual_result_is_unchanged(self, tmp_path, monkeypatch) -> None:
        """Adding spill context is a no-op below the established 8 KiB budget."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        result = {
            "content": [{"type": "text", "text": "ok"}],
            "structuredContent": {"rows": [{"id": 1}]},
            "isError": False,
            "meta": {"cursor": "next"},
        }
        formatted = format_mcp_result(result, context=ToolContext(session_id="small"))
        assert formatted.text == "ok"
        assert formatted.details == {"server_result": result}

    def test_spill_removes_only_duplicate_text_and_recovers_it(self, tmp_path, monkeypatch) -> None:
        """Spilled text has one durable copy while structured/media metadata survives."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        body = "MCP evidence line\n" * 1_000
        result = {
            "content": [
                {"type": "text", "text": body},
                {"type": "image", "data": "pixels", "mimeType": "image/png"},
                {
                    "type": "resource",
                    "resource": {"uri": "file:///report", "text": body, "mimeType": "text/plain"},
                },
            ],
            "structuredContent": {"rows": [{"id": 1, "value": "kept"}]},
            "isError": True,
            "meta": {"cursor": "next"},
        }
        formatted = format_mcp_result(
            result, "call", "mcp__demo_large", ToolContext(session_id="mcp-spill")
        )
        details = formatted.details
        assert details is not None
        handle = details["spill"]["handle"]
        assert formatted.is_error is True
        assert formatted.text.startswith("Error: MCP evidence line")
        assert handle in formatted.text
        assert details["server_result"] == {
            "content": [
                {"type": "image", "data": "pixels", "mimeType": "image/png"},
                {
                    "type": "resource",
                    "resource": {"uri": "file:///report", "mimeType": "text/plain"},
                },
            ],
            "structuredContent": {"rows": [{"id": 1, "value": "kept"}]},
            "isError": True,
            "meta": {"cursor": "next"},
        }
        stored = spill.get_store().read_lines(handle, 1, 2)
        assert stored is not None
        lines, total = stored
        assert lines == ["Error: MCP evidence line", "MCP evidence line"]
        assert total > 1_000

    @staticmethod
    def _bd_fetch_result() -> tuple[dict[str, Any], str]:
        """A result at bd_tools' own 12,000-char cap: the benchmark's commonest fetch.

        One JSON line, the shape every MCP JSON result has (no line structure).
        """
        # Compact separators: the shape an MCP server emits and a fixed point
        # of ``mcp.result_normalization`` (no long whitespace-bearing leaf), so
        # these spill-bound assertions keep measuring the spill path alone.
        frame = json.dumps(
            {"url": "https://example.test/judges", "text": ""}, separators=(",", ":")
        )
        page = json.dumps(
            {"url": "https://example.test/judges", "text": "J" * (12_000 - len(frame))},
            separators=(",", ":"),
        )
        assert len(page) == 12_000
        return {"content": [{"type": "text", "text": page}], "isError": False}, page

    def test_without_read_a_result_at_the_servers_cap_arrives_whole(
        self, tmp_path, monkeypatch
    ) -> None:
        """REPRODUCTION (benchmark, 2026-11-20): under ``--tools mcp__bd_search,
        mcp__bd_fetch`` lop cut 62 of 159 MCP results at 8 KiB and pointed at a
        ``spill://`` handle the run had no ``read`` to open, so the model fetched
        the handle with its MCP ``fetch`` or re-searched. A session that cannot
        read spills now gets the result inline, with no route it cannot take."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        result, page = self._bd_fetch_result()
        assert len(page) > 8 * 1024, "precondition: over the readable-session cap"
        context = ToolContext(session_id="no-read", spill_readable=False)

        formatted = format_mcp_result(result, "call", "mcp__bd_fetch", context)

        assert formatted.text == page
        assert "spill://" not in formatted.text and "read(" not in formatted.text
        assert formatted.details == {"server_result": result}

    def test_without_read_an_oversized_result_names_no_unreachable_route(
        self, tmp_path, monkeypatch
    ) -> None:
        from local_operator.tools.builtin import (
            BASH_TRUNCATION_MARKER,
            UNREADABLE_SPILL_INLINE_LIMIT_CHARS,
        )

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        body = "row\n" * 20_000  # 80,000 chars: past even the wider bound
        result = {"content": [{"type": "text", "text": body}], "isError": False}
        context = ToolContext(session_id="no-read-big", spill_readable=False)

        formatted = format_mcp_result(result, "call", "mcp__bd_fetch", context)

        assert len(formatted.text) <= UNREADABLE_SPILL_INLINE_LIMIT_CHARS
        assert BASH_TRUNCATION_MARKER in formatted.text
        assert "spill://" not in formatted.text and "read(" not in formatted.text
        # The full result is still STORED, for the harness rather than the
        # model (passage ranking, monitors, renderers: review round 1, R2), and
        # the de-duplicated ``server_result`` rides along as it does with read.
        details = formatted.details or {}
        assert details["spill"]["complete"] is True
        assert "server_result" in details

    def test_with_read_the_same_result_keeps_todays_cap_and_footer(
        self, tmp_path, monkeypatch
    ) -> None:
        """Byte-for-byte the shape that shipped: ``spill_readable`` defaults True,
        and an explicit True is the same as a context that predates the field."""
        from local_operator.tools.builtin import spill_truncate

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        result, page = self._bd_fetch_result()
        readable = ToolContext(session_id="with-read", spill_readable=True)

        formatted = format_mcp_result(result, "call", "mcp__bd_fetch", readable)
        expected, _details = spill_truncate(page, "mcp__bd_fetch", readable)

        assert ToolContext(session_id="default").spill_readable is True
        assert formatted.text == expected
        assert "spill://" in formatted.text and 'read(path="spill://' in formatted.text
        assert len(formatted.text) < len(page), "cut at the 8 KiB cap, as before"


class TestIsRetriableConnectionError:
    @pytest.mark.parametrize(
        "message",
        [
            "connect ECONNREFUSED 127.0.0.1:3000",
            "read ECONNRESET",
            "Transport closed",
            "transport not connected",
            "HTTP 404: session not found",
            "HTTP 502: bad gateway",
            "HTTP 503: service unavailable",
            "fetch failed",
            "network error during request",
        ],
    )
    def test_retriable(self, message: str) -> None:
        assert is_retriable_connection_error(RuntimeError(message)) is True

    @pytest.mark.parametrize(
        "message",
        ["tool not found", "invalid arguments", "timeout waiting"],
    )
    def test_not_retriable(self, message: str) -> None:
        assert is_retriable_connection_error(RuntimeError(message)) is False


class TestBuildAgentTool:
    def test_wraps_sdk_tool_model(self) -> None:
        mcp_tool = Tool(
            name="search",
            description="Search things",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        )

        async def call_fn(*args, **kwargs):  # pragma: no cover - not invoked here
            raise AssertionError

        tool = build_agent_tool("linear", mcp_tool, call_fn)
        assert tool.name == "mcp__linear_search"
        assert tool.label == "linear/search"
        assert tool.description == "Search things"
        assert tool.parameters["type"] == "object"
        # The harness injects `i` FIRST and leaves the server's own properties
        # after it, untouched.
        assert tool.parameters["properties"] == {
            INTENT_FIELD: dict(INTENT_PROPERTY),
            "q": {"type": "string"},
        }
        assert list(tool.parameters["properties"]) == [INTENT_FIELD, "q"]
        assert INTENT_FIELD not in tool.parameters.get("required", [])

    def test_wraps_cached_dict(self) -> None:
        entry = {"name": "ping", "description": "", "inputSchema": None}

        async def call_fn(*args, **kwargs):  # pragma: no cover
            raise AssertionError

        tool = build_agent_tool("srv", entry, call_fn)
        assert tool.name == "mcp__srv_ping"
        assert tool.parameters == {
            "type": "object",
            "properties": {INTENT_FIELD: dict(INTENT_PROPERTY)},
            "required": [],
        }


def test_auth_challenges_are_retriable_once() -> None:
    """Mid-call hosted MCP auth challenges must enter the manager's existing
    one-reconnect/one-retry path; otherwise a refreshed OAuth token is never
    used until the next user call."""
    from local_operator.mcp.tool_bridge import is_retriable_connection_error

    assert is_retriable_connection_error(RuntimeError("HTTP 401 Unauthorized"))
    assert is_retriable_connection_error(RuntimeError("WWW-Authenticate: Bearer scope=x"))
    assert is_retriable_connection_error(RuntimeError("mcp/www_authenticate challenge"))


_FORGE_WIKI_FETCH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "mcp_results"
    / "forge_fetch_wikipedia_mark_sutcliffe.json"
)

# A Postmedia-shaped page head: tracking pixel, share icons and nav bullets,
# the markup that dominated the measured run's fetched news pages.
_POSTMEDIA_HEAD = "\n".join(
    ["![](https://sb.scorecardresearch.com/p?c1=2&c2=10276888)"]
    + [
        f"![{alt}](https://dcs-static.gprod.postmedia.digital/22.2.2/websites/images/"
        f"share-icons/icon-{i}.svg)"
        for i, alt in enumerate(["", "Close", "", "Reddit", "X", "", "Share via email"] * 3)
    ]
    + [
        "* [News](https://ottawacitizen.com/category/news/)",
        "* [Local News](/category/news/local-news/)",
    ]
    + [
        "",
        "Mark Sutcliffe was sworn in as the 59th mayor of Ottawa on Nov. 15, 2022, after a "
        "campaign built on [affordability](https://ottawacitizen.com/tag/affordability) "
        "and transit.",
    ]
)


def _text_result(text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


class TestFormatMcpResultNormalization:
    """``format_mcp_result`` applies ``mcp.result_normalization`` once, at creation."""

    def test_recorded_forge_fetch_shrinks_and_keeps_cited_facts(self) -> None:
        raw = _FORGE_WIKI_FETCH.read_text(encoding="utf-8")
        result = _text_result(raw)
        formatted = format_mcp_result(result, "c1", "mcp__forge_tools_fetch")
        # Measured on this payload: 12,389 -> 7,899 chars (0.638) under
        # prose-links, which keeps a short line's only absolute link (the
        # page's reference/external-link entries are what a task cites).
        assert len(formatted.text) <= 0.65 * len(raw)
        parsed = json.loads(formatted.text)
        assert parsed["url"] == json.loads(raw)["url"]  # the citation key, byte-equal
        for fact in ("59th", "mayor of Ottawa", "July 14, 1968"):
            assert fact in parsed["content"]
        assert "#cite_note" not in parsed["content"]
        assert formatted.details is not None
        assert formatted.details["server_result"]["content"][0]["text"] == raw

    def test_icon_images_and_nav_bullets_are_removed(self) -> None:
        formatted = format_mcp_result(_text_result(_POSTMEDIA_HEAD))
        assert "postmedia.digital" not in formatted.text
        assert "scorecardresearch" not in formatted.text
        assert "Local News" not in formatted.text
        assert "59th mayor of Ottawa" in formatted.text
        assert "Reddit" in formatted.text  # alt text is content, kept

    def test_strip_links_mode_drops_prose_link_targets(self) -> None:
        prose = format_mcp_result(_text_result(_POSTMEDIA_HEAD), normalization="prose-links").text
        stripped = format_mcp_result(
            _text_result(_POSTMEDIA_HEAD), normalization="strip-links"
        ).text
        assert "(https://ottawacitizen.com/tag/affordability)" in prose
        assert "ottawacitizen.com" not in stripped
        assert "affordability and transit" in stripped

    def test_off_is_byte_identical_to_unnormalized_flattening(self) -> None:
        raw = _FORGE_WIKI_FETCH.read_text(encoding="utf-8")
        result = {
            "content": [{"type": "text", "text": raw}, {"type": "text", "text": _POSTMEDIA_HEAD}]
        }
        assert format_mcp_result(result, normalization="off").text == f"{raw}\n\n{_POSTMEDIA_HEAD}"

    @pytest.mark.parametrize("mode", ["prose-links", "strip-links"])
    def test_embedded_resource_file_is_never_normalized(self, mode: str) -> None:
        """M1 (review round 2): a GitHub-style file read is exact file contents.

        A model may write it back, so a badge, a docs list and a relative link
        inside an embedded ``resource`` block survive byte for byte."""
        readme = (
            "# widget\n\n![CI](https://ci.example/badge.svg)\n\n## Docs\n\n"
            "- [Install](docs/install.md)\n- [Home](/)\n\n"
            "See [CONTRIBUTING](./CONTRIBUTING.md) and [site](https://e.example/x).\n"
        )
        result = {
            "content": [
                {
                    "type": "resource",
                    "resource": {"uri": "repo://o/r/README.md", "text": readme},
                }
            ]
        }
        assert format_mcp_result(result, normalization=mode).text == (
            f"[Resource: repo://o/r/README.md]\n{readme}"
        )

    def test_each_text_block_is_normalized_on_its_own(self) -> None:
        """M1: a fetched page's link must not pull a sibling code block through
        the markdown gate -- each block is gated and normalized separately."""
        code = 'pattern = re.compile(r"[a-z](/foo)")\n'
        result = {
            "content": [{"type": "text", "text": _POSTMEDIA_HEAD}, {"type": "text", "text": code}]
        }
        text = format_mcp_result(result).text
        assert text.endswith(f"\n\n{code}")
        assert "postmedia.digital" not in text

    def test_error_results_are_never_normalized(self) -> None:
        formatted = format_mcp_result(_text_result(_POSTMEDIA_HEAD, is_error=True))
        assert formatted.text == f"Error: {_POSTMEDIA_HEAD}"

    def test_spill_stores_the_normalized_text(self, tmp_path, monkeypatch) -> None:
        """Normalized BEFORE the cut, so the inline head and the spill carry no
        markup; the duplicate raw text is still dropped from ``server_result``
        (one durable copy per large result, as before this change)."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        raw = (_POSTMEDIA_HEAD + "\n\n") * 60
        formatted = format_mcp_result(
            _text_result(raw), "call", "mcp__demo_page", ToolContext(session_id="norm-spill")
        )
        details = formatted.details
        assert details is not None
        assert "postmedia.digital" not in formatted.text  # inline head is normalized
        read = spill.get_store().read_lines(details["spill"]["handle"])
        assert read is not None
        stored = "\n".join(read[0])
        assert "59th mayor of Ottawa" in stored and "postmedia.digital" not in stored
        assert details["server_result"]["content"] == []

    def test_spill_of_an_unchanged_text_still_drops_the_duplicate(
        self, tmp_path, monkeypatch
    ) -> None:
        """No normalization delta: the existing de-duplication is unchanged."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        body = "MCP evidence line\n" * 1_000
        formatted = format_mcp_result(
            _text_result(body.rstrip("\n")),
            "call",
            "mcp__demo_plain",
            ToolContext(session_id="plain"),
        )
        assert formatted.details is not None
        assert "spill" in formatted.details
        assert formatted.details["server_result"]["content"] == []  # text-only: dropped


class TestFormatMcpResultSearchClip:
    """``mcp.search_snippet_chars``: hit snippets of a SEARCH tool, keyed by its bare name."""

    _SNIPPET = "Mark Sutcliffe is the 59th mayor of Ottawa, elected in 2022. " * 20

    def _hits(self, n: int = 2) -> str:
        return json.dumps(
            {
                "query": "Mark Sutcliffe",
                "results": [
                    {
                        "title": f"Mark Sutcliffe {i}",
                        "url": f"https://example.com/{i}",
                        "snippet": self._SNIPPET,
                        "published_date": None,
                    }
                    for i in range(n)
                ],
            }
        )

    def test_bare_search_name_clips_hits(self) -> None:
        formatted = format_mcp_result(
            _text_result(self._hits()),
            "c1",
            "mcp__forge_tools_search",
            mcp_tool_name="search",
            search_snippet_chars=400,
        )
        hits = json.loads(formatted.text)["results"]
        assert all(len(h["snippet"]) <= 400 and "published_date" not in h for h in hits)
        assert [h["url"] for h in hits] == ["https://example.com/0", "https://example.com/1"]

    def test_search_in_the_server_label_alone_does_not_clip(self) -> None:
        """A server named ``research`` must not make its fetch tool a search."""
        raw = self._hits()
        formatted = format_mcp_result(
            _text_result(raw),
            "c1",
            "mcp__research_fetch",
            mcp_tool_name="fetch",
            search_snippet_chars=400,
        )
        assert formatted.text == raw

    def test_errors_and_resources_are_never_clipped(self) -> None:
        raw = self._hits()
        error = format_mcp_result(
            _text_result(raw, is_error=True), mcp_tool_name="search", search_snippet_chars=400
        )
        assert error.text == f"Error: {raw}"
        resource = {
            "content": [{"type": "resource", "resource": {"uri": "mem://hits", "text": raw}}]
        }
        assert (
            raw
            in format_mcp_result(resource, mcp_tool_name="search", search_snippet_chars=400).text
        )

    def test_clip_runs_before_the_spill_cut(self, tmp_path, monkeypatch) -> None:
        """Over the inline bound raw, under it clipped: the result stays inline."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        # 10 hits: ~12.6k chars raw (over the 8 KiB inline bound), ~4.7k clipped.
        raw = self._hits(10)
        context = ToolContext(session_id="clip-spill")
        unclipped = format_mcp_result(_text_result(raw), "c", "mcp__s_search", context)
        assert unclipped.details is not None and "spill" in unclipped.details  # control
        clipped = format_mcp_result(
            _text_result(raw),
            "c",
            "mcp__s_search",
            context,
            mcp_tool_name="search",
            search_snippet_chars=400,
        )
        assert clipped.details is not None and "spill" not in clipped.details
        assert len(json.loads(clipped.text)["results"]) == 10


class TestSearchSnippetCharsSetting:
    """``read_search_snippet_chars`` reads the key per call and never raises."""

    def test_absent_key_is_the_default(self, tmp_path, monkeypatch) -> None:
        from local_operator.mcp.manager import read_search_snippet_chars

        TestResultNormalizationSetting._write_config(tmp_path, monkeypatch, None)
        assert read_search_snippet_chars() == 400

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("0", 0),
            ("320", 320),
            ("off", 0),
            ("-5", 400),
            ("lots", 400),
            ("true", 400),
            ("100000", 100_000),
            # Above the max: clamped to it, not reset to 400 (review R2).
            ("250000", 100_000),
        ],
    )
    def test_configured_value_is_read(self, tmp_path, monkeypatch, raw: str, expected: int) -> None:
        from local_operator.mcp.manager import read_search_snippet_chars

        TestResultNormalizationSetting._write_config(
            tmp_path, monkeypatch, f"values:\n  mcp:\n    search_snippet_chars: {raw}\n"
        )
        assert read_search_snippet_chars() == expected

    def test_settings_registry_write_is_what_the_reader_sees(self, tmp_path, monkeypatch) -> None:
        from local_operator import settings_io
        from local_operator.config import ConfigManager
        from local_operator.mcp.manager import read_search_snippet_chars

        TestResultNormalizationSetting._write_config(tmp_path, monkeypatch, None)
        settings_io.write_setting(
            ConfigManager(tmp_path / "cfg"), settings_io.BY_KEY["mcp.search_snippet_chars"], 0
        )
        assert read_search_snippet_chars() == 0

    def test_registry_bounds_mirror_the_consumer(self) -> None:
        """Pinned: the registry restates the bound instead of importing it."""
        from local_operator import settings_io
        from local_operator.tools.result_normalize import SEARCH_SNIPPET_CHARS_MAX

        row = settings_io.BY_KEY["mcp.search_snippet_chars"]
        assert (row.minimum, row.maximum) == (0, SEARCH_SNIPPET_CHARS_MAX)


class TestResultNormalizationSetting:
    """``read_result_normalization_mode`` reads the key per call and never raises."""

    @staticmethod
    def _write_config(tmp_path, monkeypatch, body: str | None) -> None:
        cfg = tmp_path / "cfg"
        cfg.mkdir()
        if body is not None:
            (cfg / "config.yml").write_text(body, encoding="utf-8")
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    def test_absent_key_is_the_default(self, tmp_path, monkeypatch) -> None:
        from local_operator.mcp.manager import read_result_normalization_mode

        self._write_config(tmp_path, monkeypatch, None)
        assert read_result_normalization_mode() == "prose-links"

    @pytest.mark.parametrize("mode", ["off", "strip-links", "prose-links"])
    def test_configured_mode_is_read(self, tmp_path, monkeypatch, mode: str) -> None:
        from local_operator.mcp.manager import read_result_normalization_mode

        self._write_config(
            tmp_path, monkeypatch, f'values:\n  mcp:\n    result_normalization: "{mode}"\n'
        )
        assert read_result_normalization_mode() == mode

    def test_unknown_value_falls_back_to_the_default(self, tmp_path, monkeypatch) -> None:
        from local_operator.mcp.manager import read_result_normalization_mode

        self._write_config(
            tmp_path, monkeypatch, "values:\n  mcp:\n    result_normalization: everything\n"
        )
        assert read_result_normalization_mode() == "prose-links"

    def test_bare_yaml_off_means_off(self, tmp_path, monkeypatch) -> None:
        """YAML 1.1 parses an unquoted ``off`` as False; it still means off."""
        from local_operator.mcp.manager import read_result_normalization_mode

        self._write_config(
            tmp_path, monkeypatch, "values:\n  mcp:\n    result_normalization: off\n"
        )
        assert read_result_normalization_mode() == "off"

    def test_settings_registry_write_is_what_the_reader_sees(self, tmp_path, monkeypatch) -> None:
        """The /settings writer and this reader agree on the path."""
        from local_operator import settings_io
        from local_operator.config import ConfigManager
        from local_operator.mcp.manager import read_result_normalization_mode

        self._write_config(tmp_path, monkeypatch, None)
        settings_io.write_setting(
            ConfigManager(tmp_path / "cfg"), settings_io.BY_KEY["mcp.result_normalization"], "off"
        )
        assert read_result_normalization_mode() == "off"


class TestSeenUrlLedger:
    """Seen-URL snippet elision through the real formatter (structural-economy §2)."""

    _SNIPPET = "Olivia Chow is the 66th mayor of Toronto, elected in 2023. " * 3

    def _search(self, *urls: str) -> dict[str, Any]:
        hits = [{"title": f"Hit {u}", "url": u, "snippet": self._SNIPPET} for u in urls]
        return _text_result(json.dumps({"query": "Olivia Chow", "results": hits}))

    def _fmt(self, result: dict[str, Any], ledger: Any, **kw: Any) -> Any:
        kw.setdefault("mcp_tool_name", "search")
        return format_mcp_result(
            result, "c", "mcp__forge_search", search_snippet_chars=400, seen_urls=ledger, **kw
        )

    def test_later_search_drops_the_snippet_of_a_url_already_shown(self) -> None:
        from local_operator.mcp.tool_bridge import SeenUrlLedger

        ledger = SeenUrlLedger()
        first = json.loads(
            self._fmt(self._search("https://a.example/1", "https://a.example/2"), ledger).text
        )
        assert all("snippet" in h for h in first["results"])  # nothing seen yet
        second = json.loads(
            self._fmt(self._search("https://a.example/2/#bio", "https://a.example/3"), ledger).text
        )
        # Seen (fragment/slash variant): title + url kept byte-equal, snippet gone.
        assert second["results"][0] == {
            "title": "Hit https://a.example/2/#bio",
            "url": "https://a.example/2/#bio",
        }
        assert "snippet" in second["results"][1]

    def test_a_fetched_page_url_counts_as_shown(self) -> None:
        from local_operator.mcp.tool_bridge import SeenUrlLedger

        ledger = SeenUrlLedger()
        page = _text_result(json.dumps({"url": "https://a.example/p", "content": "Body."}))
        self._fmt(page, ledger, mcp_tool_name="fetch")
        later = json.loads(self._fmt(self._search("https://a.example/p"), ledger).text)
        assert later["results"][0] == {
            "title": "Hit https://a.example/p",
            "url": "https://a.example/p",
        }

    def test_off_errors_and_no_ledger_record_nothing(self) -> None:
        from local_operator.mcp.tool_bridge import SeenUrlLedger

        ledger = SeenUrlLedger()
        raw = self._search("https://a.example/1")
        off = self._fmt(raw, ledger, normalization="off")
        assert off.text == raw["content"][0]["text"]  # ``off`` stays byte-identical
        self._fmt(_text_result(raw["content"][0]["text"], is_error=True), ledger)
        assert ledger.snapshot() == frozenset()
        # Control: a normalizing, successful call does record.
        self._fmt(raw, ledger)
        assert ledger.snapshot() == frozenset({"https://a.example/1"})

    def test_a_url_the_spill_cut_off_is_not_recorded(self, tmp_path, monkeypatch) -> None:
        from local_operator.mcp.tool_bridge import SeenUrlLedger

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
        ledger = SeenUrlLedger()
        urls = [f"https://a.example/{i}" for i in range(60)]
        formatted = format_mcp_result(
            self._search(*urls),
            "c",
            "mcp__forge_search",
            ToolContext(session_id="seen-spill"),
            mcp_tool_name="search",
            seen_urls=ledger,
        )
        assert formatted.details is not None and "spill" in formatted.details  # control: it spilled
        recorded = ledger.snapshot()
        assert "https://a.example/0" in recorded and "https://a.example/59" not in recorded
        assert all(u in formatted.text for u in recorded)

    def test_parallel_siblings_never_both_keep_a_shared_snippet(self) -> None:
        """The ledger lock orders same-turn siblings: exactly one shows the snippet."""
        import threading

        from local_operator.mcp.tool_bridge import SeenUrlLedger

        for _ in range(20):
            ledger = SeenUrlLedger()
            out: list[Any] = []
            barrier = threading.Barrier(2)

            def run() -> None:
                barrier.wait()
                out.append(
                    json.loads(self._fmt(self._search("https://a.example/shared"), ledger).text)
                )

            threads = [threading.Thread(target=run) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert sorted("snippet" in r["results"][0] for r in out) == [False, True]

    def test_persisted_result_is_byte_stable_without_the_ledger(self) -> None:
        """Resume/replay re-send the persisted bytes; nothing re-derives them."""
        from local_operator.harness.types import ToolResult
        from local_operator.mcp.tool_bridge import SeenUrlLedger

        ledger = SeenUrlLedger()
        self._fmt(self._search("https://a.example/1"), ledger)
        elided = self._fmt(self._search("https://a.example/1"), ledger, text_rendering=True)
        restored = ToolResult.model_validate_json(elided.model_dump_json())
        assert restored.text == elided.text
        assert (
            "Olivia Chow is the 66th" not in restored.text
            and "https://a.example/1" in restored.text
        )

    def test_the_ledger_is_bounded_and_evicts_the_least_recently_shown(self) -> None:
        """PR #4540 review m5: a ledger never grows past ``max_urls``; the
        evicted URL is the one shown longest ago, and its snippet comes back."""
        from local_operator.mcp.tool_bridge import SeenUrlLedger

        assert SeenUrlLedger.MAX_URLS_DEFAULT == 5_000
        ledger = SeenUrlLedger(max_urls=2)
        self._fmt(self._search("https://a.example/1"), ledger)
        self._fmt(self._search("https://a.example/2"), ledger)
        self._fmt(self._search("https://a.example/1"), ledger)  # re-shown: now most recent
        self._fmt(self._search("https://a.example/3"), ledger)  # evicts /2, not /1
        assert len(ledger) == 2
        assert ledger.snapshot() == frozenset({"https://a.example/1", "https://a.example/3"})
        again = json.loads(
            self._fmt(self._search("https://a.example/1", "https://a.example/2"), ledger).text
        )
        assert ["snippet" in h for h in again["results"]] == [False, True]


class TestFormatMcpResultTextRendering:
    """``mcp.result_text_rendering`` through the real formatter."""

    def test_search_and_fetch_render_as_text_with_urls_byte_equal(self) -> None:
        hits = {
            "query": "q",
            "results": [{"title": "T", "url": "https://a.example/x?y=1", "snippet": "s"}],
        }
        search = format_mcp_result(
            _text_result(json.dumps(hits)), mcp_tool_name="search", text_rendering=True
        )
        assert search.text == "query: q\nresults:\n1. T\n   https://a.example/x?y=1\n   s"
        page = {"url": "https://a.example/p", "content": "# P\n\nBody.", "offset": 0}
        fetch = format_mcp_result(
            _text_result(json.dumps(page)), mcp_tool_name="fetch", text_rendering=True
        )
        assert fetch.text == "url: https://a.example/p\noffset: 0\n\n# P\n\nBody."
        # The raw server payload is still kept for non-model readers.
        assert fetch.details is not None
        assert fetch.details["server_result"]["content"][0]["text"] == json.dumps(page)

    def test_off_never_renders(self) -> None:
        raw = json.dumps({"url": "https://a.example/p", "content": "Body."})
        off = format_mcp_result(_text_result(raw), normalization="off", text_rendering=True)
        assert off.text == raw


class TestResultTextRenderingSetting:
    """``read_result_text_rendering`` reads the key per call and never raises."""

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (None, True),
            ("values:\n  mcp:\n    result_text_rendering: false\n", False),
            ("values:\n  mcp:\n    result_text_rendering: off\n", False),
            ("values:\n  mcp:\n    result_text_rendering: true\n", True),
            ("values:\n  mcp:\n    result_text_rendering: sometimes\n", True),
            ("values:\n  mcp:\n    result_text_rendering: 0\n", True),
        ],
        ids=["absent", "false", "yaml-off", "true", "text", "zero"],
    )
    def test_configured_value_is_read(
        self, tmp_path, monkeypatch, body: str | None, expected: bool
    ) -> None:
        from local_operator.mcp.manager import read_result_text_rendering

        TestResultNormalizationSetting._write_config(tmp_path, monkeypatch, body)
        assert read_result_text_rendering() is expected

    def test_settings_registry_write_is_what_the_reader_sees(self, tmp_path, monkeypatch) -> None:
        from local_operator import settings_io
        from local_operator.config import ConfigManager
        from local_operator.mcp.manager import read_result_text_rendering

        TestResultNormalizationSetting._write_config(tmp_path, monkeypatch, None)
        settings_io.write_setting(
            ConfigManager(tmp_path / "cfg"), settings_io.BY_KEY["mcp.result_text_rendering"], False
        )
        assert read_result_text_rendering() is False


class TestMcpPngCompression:
    """Same-dimension opaque PNG -> JPEG re-encoding at the MCP bridge boundary.

    Preserves exact ``(width, height)`` pixel geometry for click/tap coordinate
    calibration while cutting multi-hundred-KiB uncompressed screenshot wire
    bloat that otherwise trips the wire-byte flush ceiling every few turns.
    """

    @staticmethod
    def _make_screenshot_like_rgb(width: int = 1280, height: int = 720) -> Any:
        from PIL import Image, ImageFilter

        rng = random.Random(42)
        canvas = Image.new("RGB", (width, height), (245, 246, 248))
        patch_w, patch_h = min(800, width), min(480, height)
        small = Image.frombytes(
            "RGB",
            (max(1, patch_w // 4), max(1, patch_h // 4)),
            rng.randbytes(max(1, patch_w // 4) * max(1, patch_h // 4) * 3),
        )
        patch = small.resize((patch_w, patch_h), Image.Resampling.BICUBIC).filter(
            ImageFilter.GaussianBlur(radius=2.0)
        )
        canvas.paste(patch, ((width - patch_w) // 2, (height - patch_h) // 2))
        return canvas

    @staticmethod
    def _save_bytes(image: Any, fmt: str, **kwargs: Any) -> bytes:
        buf = io.BytesIO()
        image.save(buf, format=fmt, **kwargs)
        return buf.getvalue()

    def test_large_opaque_rgb_png_converts_to_same_dimension_jpeg(self) -> None:
        from PIL import Image

        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import _MCP_PNG_COMPRESS_MIN_BYTES

        src = self._make_screenshot_like_rgb(1280, 720)
        png_bytes = self._save_bytes(src, "PNG")
        assert _MCP_PNG_COMPRESS_MIN_BYTES < len(png_bytes) <= IMAGE_MAX_BYTES

        payload = base64.b64encode(png_bytes).decode("ascii")
        result = CallToolResult(
            content=[ImageContent(type="image", data=payload, mime_type="image/png")],
            is_error=False,
        )
        formatted = format_mcp_result(result)
        assert len(formatted.content) == 1
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/jpeg"

        decoded_jpeg = base64.b64decode(block.data)
        assert len(decoded_jpeg) * 2 <= len(png_bytes)
        with Image.open(io.BytesIO(decoded_jpeg)) as out:
            assert out.format == "JPEG"
            assert out.size == (1280, 720)

    def test_large_fully_opaque_rgba_png_converts_with_identical_geometry_and_claim(self) -> None:
        from PIL import Image

        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import (
            _MCP_PNG_COMPRESS_MIN_BYTES,
            CAPTURE_CLAIM_META_KEY,
        )

        rgba = self._make_screenshot_like_rgb(1280, 720).convert("RGBA")
        png_bytes = self._save_bytes(rgba, "PNG")
        assert _MCP_PNG_COMPRESS_MIN_BYTES < len(png_bytes) <= IMAGE_MAX_BYTES

        payload = base64.b64encode(png_bytes).decode("ascii")
        result = CallToolResult(
            content=[
                ImageContent(
                    type="image",
                    data=payload,
                    mime_type="image/png",
                    _meta={CAPTURE_CLAIM_META_KEY: {"stream_id": "screen", "revision_id": "r1"}},
                )
            ],
            is_error=False,
        )
        formatted = format_mcp_result(result, producer_scope="mcp:sess:desktop:screenshot")
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/jpeg"
        assert block.captured_frame == CapturedFrame(
            stream_id="screen", revision_id="r1", producer_scope="mcp:sess:desktop:screenshot"
        )
        decoded_jpeg = base64.b64decode(block.data)
        assert len(decoded_jpeg) * 2 <= len(png_bytes)
        with Image.open(io.BytesIO(decoded_jpeg)) as out:
            assert out.size == (1280, 720)

    def test_transparent_rgba_png_stays_verbatim_png(self) -> None:
        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import _MCP_PNG_COMPRESS_MIN_BYTES

        rgba = self._make_screenshot_like_rgb(1280, 720).convert("RGBA")
        rgba.putpixel((0, 0), (10, 20, 30, 128))
        png_bytes = self._save_bytes(rgba, "PNG")
        assert _MCP_PNG_COMPRESS_MIN_BYTES < len(png_bytes) <= IMAGE_MAX_BYTES

        payload = base64.b64encode(png_bytes).decode("ascii")
        formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/png"
        assert block.data == payload

    def test_rgb_png_with_trns_transparency_chunk_stays_verbatim_png(self) -> None:
        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import _MCP_PNG_COMPRESS_MIN_BYTES

        rgb = self._make_screenshot_like_rgb(1280, 720)
        png_bytes = self._save_bytes(rgb, "PNG", transparency=(245, 246, 248))
        assert _MCP_PNG_COMPRESS_MIN_BYTES < len(png_bytes) <= IMAGE_MAX_BYTES

        payload = base64.b64encode(png_bytes).decode("ascii")
        formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/png"
        assert block.data == payload

    def test_small_png_below_threshold_stays_verbatim_and_midsize_compresses(self) -> None:
        from PIL import Image

        from local_operator.imaging import (
            PNG_WIRE_COMPRESS_MIN_BYTES,
            PNG_WIRE_JPEG_QUALITY,
        )
        from local_operator.mcp.tool_bridge import (
            _MCP_JPEG_QUALITY,
            _MCP_PNG_COMPRESS_MIN_BYTES,
        )

        assert _MCP_PNG_COMPRESS_MIN_BYTES == PNG_WIRE_COMPRESS_MIN_BYTES == 64 * 1024
        assert _MCP_JPEG_QUALITY == PNG_WIRE_JPEG_QUALITY == 78

        # Genuine < 64 KiB PNG stays verbatim.
        tiny = self._make_screenshot_like_rgb(220, 124)
        tiny_png = self._save_bytes(tiny, "PNG")
        assert len(tiny_png) < _MCP_PNG_COMPRESS_MIN_BYTES

        tiny_payload = base64.b64encode(tiny_png).decode("ascii")
        tiny_formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=tiny_payload, mime_type="image/png")],
                is_error=False,
            )
        )
        tiny_block = tiny_formatted.content[0]
        assert isinstance(tiny_block, HarnessImageContent)
        assert tiny_block.mime_type == "image/png"
        assert tiny_block.data == tiny_payload

        # Mid-size >= 64 KiB PNG (~103 KB 320x180) now compresses cleanly to
        # same-dimension JPEG with >= 2x byte savings.
        mid = self._make_screenshot_like_rgb(320, 180)
        mid_png = self._save_bytes(mid, "PNG")
        assert len(mid_png) >= _MCP_PNG_COMPRESS_MIN_BYTES

        mid_payload = base64.b64encode(mid_png).decode("ascii")
        mid_formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=mid_payload, mime_type="image/png")],
                is_error=False,
            )
        )
        mid_block = mid_formatted.content[0]
        assert isinstance(mid_block, HarnessImageContent)
        assert mid_block.mime_type == "image/jpeg"
        decoded_jpeg = base64.b64decode(mid_block.data)
        assert len(decoded_jpeg) * 2 <= len(mid_png)
        with Image.open(io.BytesIO(decoded_jpeg)) as out:
            assert out.format == "JPEG"
            assert out.size == (320, 180)

    def test_compact_sharp_png_without_2x_jpeg_savings_stays_verbatim_png(self) -> None:
        from PIL import Image

        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import (
            _MCP_JPEG_QUALITY,
            _MCP_PNG_COMPRESS_MIN_BYTES,
        )

        # Crisp 6-color 2x2 pixel grid: PNG compresses efficiently while JPEG bloats.
        rng = random.Random(7)
        bw, bh = 640, 360
        palette = [
            (255, 255, 255),
            (0, 0, 0),
            (220, 30, 30),
            (30, 180, 30),
            (30, 60, 220),
            (240, 220, 0),
        ]
        raw = bytearray(bw * bh * 3)
        for idx in range(bw * bh):
            r, g, b = palette[rng.randrange(len(palette))]
            raw[idx * 3] = r
            raw[idx * 3 + 1] = g
            raw[idx * 3 + 2] = b
        sharp = Image.frombytes("RGB", (bw, bh), bytes(raw)).resize(
            (1280, 720), Image.Resampling.NEAREST
        )
        png_bytes = self._save_bytes(sharp, "PNG")
        jpeg_bytes = self._save_bytes(sharp, "JPEG", quality=_MCP_JPEG_QUALITY, optimize=True)
        assert _MCP_PNG_COMPRESS_MIN_BYTES < len(png_bytes) <= IMAGE_MAX_BYTES
        assert len(jpeg_bytes) * 2 > len(png_bytes)

        payload = base64.b64encode(png_bytes).decode("ascii")
        formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/png"
        assert block.data == payload

    def test_bilevel_mode_1_png_stays_verbatim_png(self) -> None:
        from PIL import Image

        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import _MCP_PNG_COMPRESS_MIN_BYTES

        rng = random.Random(99)
        bilevel = Image.frombytes("1", (1600, 1600), rng.randbytes((1600 // 8) * 1600))
        png_bytes = self._save_bytes(bilevel, "PNG")
        assert _MCP_PNG_COMPRESS_MIN_BYTES < len(png_bytes) <= IMAGE_MAX_BYTES

        payload = base64.b64encode(png_bytes).decode("ascii")
        formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/png"
        assert block.data == payload

    def test_animated_apng_stays_verbatim_png(self) -> None:
        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import _MCP_PNG_COMPRESS_MIN_BYTES

        frame1 = self._make_screenshot_like_rgb(640, 360)
        frame2 = self._make_screenshot_like_rgb(640, 360).transpose(0)  # flip left-right
        apng_bytes = self._save_bytes(frame1, "PNG", save_all=True, append_images=[frame2])
        assert _MCP_PNG_COMPRESS_MIN_BYTES < len(apng_bytes) <= IMAGE_MAX_BYTES

        payload = base64.b64encode(apng_bytes).decode("ascii")
        formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/png"
        assert block.data == payload

    @pytest.mark.parametrize("mime_type", ["image/jpeg", "image/webp"])
    def test_non_png_formats_stay_verbatim(self, mime_type: str) -> None:
        from local_operator.mcp.tool_bridge import (
            _MCP_PNG_COMPRESS_MIN_BYTES,
            _image_content,
        )

        raw = b"\x00" * (_MCP_PNG_COMPRESS_MIN_BYTES + 1024)
        payload = base64.b64encode(raw).decode("ascii")
        image = _image_content(payload, mime_type)
        assert image is not None
        assert image.mime_type == mime_type
        assert image.data == payload

    def test_corrupt_and_oversized_images_still_return_none(self) -> None:
        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import _image_content

        assert _image_content("not valid base64!!!", "image/png") is None
        oversized = base64.b64encode(b"x" * (IMAGE_MAX_BYTES + 1)).decode("ascii")
        assert _image_content(oversized, "image/png") is None

    def test_missing_or_failing_pillow_degrades_gracefully_to_verbatim_png(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import local_operator.helpers as helpers_module

        src = self._make_screenshot_like_rgb(1280, 720)
        png_bytes = self._save_bytes(src, "PNG")
        payload = base64.b64encode(png_bytes).decode("ascii")

        # Case 1: pillow_image_module returns None
        monkeypatch.setattr(helpers_module, "pillow_image_module", lambda: None)
        formatted_none = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block_none = formatted_none.content[0]
        assert isinstance(block_none, HarnessImageContent)
        assert block_none.mime_type == "image/png"
        assert block_none.data == payload

        # Case 2: pillow_image_module raises
        def _boom() -> Any:
            raise RuntimeError("pillow unavailable")

        monkeypatch.setattr(helpers_module, "pillow_image_module", _boom)
        formatted_err = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block_err = formatted_err.content[0]
        assert isinstance(block_err, HarnessImageContent)
        assert block_err.mime_type == "image/png"
        assert block_err.data == payload

    def test_rgb_low_color_line_art_stays_lossless_png_even_with_large_jpeg_savings(self) -> None:
        """RGB-expanded low-color diagrams/glyphs stay lossless PNG even when an
        uncompressed PNG is >=64 KiB and JPEG would be >10x smaller."""
        from PIL import Image, ImageDraw

        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import (
            _MCP_JPEG_QUALITY,
            _MCP_PNG_COMPRESS_MIN_BYTES,
        )

        cad = Image.new("RGB", (600, 450), (255, 255, 255))
        draw = ImageDraw.Draw(cad)
        for y in range(16, 434, 18):
            draw.line([(16, y), (584, y)], fill=(220, 225, 230), width=1)
        for i in range(0, 360, 40):
            draw.rectangle([24 + i, 24 + i // 2, 120 + i, 80 + i // 2], outline=(0, 0, 0), width=2)
            draw.line([(24 + i, 24 + i // 2), (120 + i, 80 + i // 2)], fill=(180, 20, 20), width=1)
        png_bytes = self._save_bytes(cad, "PNG", compress_level=0)
        jpeg_bytes = self._save_bytes(cad, "JPEG", quality=_MCP_JPEG_QUALITY, optimize=True)
        assert _MCP_PNG_COMPRESS_MIN_BYTES <= len(png_bytes) <= IMAGE_MAX_BYTES
        assert len(jpeg_bytes) * 2 <= len(png_bytes)

        payload = base64.b64encode(png_bytes).decode("ascii")
        formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/png"
        assert block.data == payload

    def test_non_identity_exif_orientation_png_stays_verbatim_png(self) -> None:
        from PIL import Image

        from local_operator.imaging import IMAGE_MAX_BYTES
        from local_operator.mcp.tool_bridge import _MCP_PNG_COMPRESS_MIN_BYTES

        src = self._make_screenshot_like_rgb(640, 360)
        exif = Image.Exif()
        exif[274] = 6
        png_bytes = self._save_bytes(src, "PNG", exif=exif)
        assert _MCP_PNG_COMPRESS_MIN_BYTES <= len(png_bytes) <= IMAGE_MAX_BYTES

        payload = base64.b64encode(png_bytes).decode("ascii")
        formatted = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            )
        )
        block = formatted.content[0]
        assert isinstance(block, HarnessImageContent)
        assert block.mime_type == "image/png"
        assert block.data == payload

    def test_captured_frame_stamps_pre_compression_source_sha256_and_never_drops_in_bridge(
        self,
    ) -> None:
        """``format_mcp_result`` stamps ``source_sha256`` from pre-compression
        original bytes (even after PNG->JPEG wire compression), keeps unstamped
        images clean (``source_sha256=None``), and NEVER drops consecutive
        duplicate frames inside ``tool_bridge.py``."""
        import hashlib

        from local_operator.mcp.tool_bridge import CAPTURE_CLAIM_META_KEY

        png_bytes = self._save_bytes(self._make_screenshot_like_rgb(1280, 720), "PNG")
        expected_sha = hashlib.sha256(png_bytes).hexdigest()
        payload = base64.b64encode(png_bytes).decode("ascii")

        # 1. Captured PNG compressed to JPEG still carries pre-compression PNG SHA-256.
        captured_result = CallToolResult(
            content=[
                ImageContent(
                    type="image",
                    data=payload,
                    mime_type="image/png",
                    _meta={CAPTURE_CLAIM_META_KEY: {"stream_id": "screen", "revision_id": "r1"}},
                ),
                ImageContent(
                    type="image",
                    data=payload,
                    mime_type="image/png",
                    _meta={CAPTURE_CLAIM_META_KEY: {"stream_id": "screen", "revision_id": "r2"}},
                ),
            ],
            is_error=False,
        )
        formatted = format_mcp_result(captured_result, producer_scope="mcp:sess:desktop:shot")
        blocks = [b for b in formatted.content if isinstance(b, HarnessImageContent)]
        assert len(blocks) == 2, "tool_bridge must never drop duplicate images"
        for rev, blk in zip(("r1", "r2"), blocks):
            assert blk.mime_type == "image/jpeg"
            assert blk.captured_frame == CapturedFrame(
                stream_id="screen", revision_id=rev, producer_scope="mcp:sess:desktop:shot"
            )
            assert blk.source_sha256 == expected_sha
            assert hashlib.sha256(base64.b64decode(blk.data)).hexdigest() != expected_sha

        # 2. Unstamped image keeps source_sha256=None.
        unstamped = format_mcp_result(
            CallToolResult(
                content=[ImageContent(type="image", data=payload, mime_type="image/png")],
                is_error=False,
            ),
            producer_scope="mcp:sess:desktop:shot",
        )
        unstamped_block = unstamped.content[0]
        assert isinstance(unstamped_block, HarnessImageContent)
        assert unstamped_block.captured_frame is None
        assert unstamped_block.source_sha256 is None


class TestIncludeIntentToggle:
    def test_build_agent_tool_include_intent_false_omits_i_and_preserves_server_i(self) -> None:
        from local_operator.harness.intent import INTENT_FIELD, intent_is_injected

        async def noop(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("not called")

        regular = {
            "name": "search",
            "description": "Search records",
            "inputSchema": {
                "type": "object",
                "title": "SearchInput",
                "properties": {"query": {"type": "string", "title": "Query"}},
                "required": ["query"],
            },
        }
        default_tool = build_agent_tool("demo", regular, noop)
        assert intent_is_injected(default_tool.parameters) is True

        no_intent_tool = build_agent_tool("demo", regular, noop, include_intent=False)
        assert intent_is_injected(no_intent_tool.parameters) is False
        assert INTENT_FIELD not in no_intent_tool.parameters["properties"]
        assert "title" not in no_intent_tool.parameters
        assert "title" not in no_intent_tool.parameters["properties"]["query"]

        own_i = {
            "name": "pick",
            "description": "Pick item i",
            "inputSchema": {
                "type": "object",
                "properties": {INTENT_FIELD: {"type": "integer", "description": "Row index"}},
                "required": [INTENT_FIELD],
            },
        }
        own_i_tool = build_agent_tool("demo", own_i, noop, include_intent=False)
        assert intent_is_injected(own_i_tool.parameters) is False
        assert own_i_tool.parameters["properties"][INTENT_FIELD] == {
            "type": "integer",
            "description": "Row index",
        }

    def test_mcp_manager_include_tool_intent_false_bridges_without_i(self, tmp_path: Any) -> None:
        from local_operator.harness.intent import INTENT_FIELD, intent_is_injected
        from local_operator.mcp.manager import McpManager

        manager = McpManager(str(tmp_path), include_tool_intent=False)
        tool = manager._build_tool(
            "demo",
            {
                "name": "ping",
                "description": "Ping server",
                "inputSchema": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                },
            },
            deferred=False,
        )
        assert intent_is_injected(tool.parameters) is False
        assert INTENT_FIELD not in tool.parameters["properties"]

        default_manager = McpManager(str(tmp_path))
        default_tool = default_manager._build_tool(
            "demo",
            {
                "name": "ping",
                "description": "Ping server",
                "inputSchema": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                },
            },
            deferred=False,
        )
        assert intent_is_injected(default_tool.parameters) is True


class TestSnapshotDiffLedger:
    """Line-diff deduplication for repeated multi-line MCP snapshot results."""

    @staticmethod
    def _make_snapshot(
        header: str = "UI tree (active_window, nodes=60):",
        *,
        count: int = 45,
        changed_rows: dict[int, str] | None = None,
    ) -> str:
        changed = changed_rows or {}
        lines = [header]
        for idx in range(count):
            if idx in changed:
                lines.append(changed[idx])
            else:
                lines.append(
                    f'[push-button] "Control item {idx:02d} toolbar action" '
                    f"@ ({100 + idx},60) [80x24]"
                )
        return "\n".join(lines)

    @staticmethod
    def _make_ref_snapshot(
        header: str = "Page snapshot (https://example.com/orders):",
        *,
        count: int = 45,
        changed_rows: dict[int, str] | None = None,
    ) -> str:
        """Non-coordinate DOM/a11y ref snapshot eligible for same-header partial elision."""
        changed = changed_rows or {}
        lines = [header]
        for idx in range(count):
            if idx in changed:
                lines.append(changed[idx])
            else:
                lines.append(
                    f'uid=1_{idx:02d} [button] "Control item {idx:02d} toolbar action" '
                    f"[ref=e{idx:02d}]"
                )
        return "\n".join(lines)

    def test_elides_identical_and_high_overlap_snapshots_and_resets_on_compaction(
        self, tmp_path: Any
    ) -> None:
        from local_operator.mcp.manager import McpManager
        from local_operator.mcp.tool_bridge import SnapshotDiffLedger

        assert SnapshotDiffLedger.MAX_HISTORY_PER_TOOL == 1

        ledger = SnapshotDiffLedger()
        snap1 = self._make_snapshot("UI tree (active_window, coords=model_visible, nodes=45):")
        r1 = format_mcp_result(
            {"content": [{"type": "text", "text": snap1}], "is_error": False},
            tool_call_id="c1",
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        assert r1.text == snap1

        # Exact consecutive duplicate -> compact single-line receipt (Case 1 preserved even
        # for coordinate-bearing UI trees!).
        r2 = format_mcp_result(
            {"content": [{"type": "text", "text": snap1}], "is_error": False},
            tool_call_id="c2",
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        assert r2.text.startswith("[Unchanged snapshot: identical to previous ui_tree result")
        assert len(r2.text) < 120

        # Coordinate-bearing UI tree partial update (same header OR changed header) MUST
        # bypass partial line-elision so clickable (x, y) coordinates are never dropped.
        snap3_same_hdr = self._make_snapshot(
            "UI tree (active_window, coords=model_visible, nodes=45):",
            changed_rows={
                10: '[entry] "Email Address" value="alice@example.com" @ (300,200) [240x32]',
                30: '[push-button] "Submit Order" enabled=true @ (400,500) [120x36]',
            },
        )
        r3_coord = format_mcp_result(
            {"content": [{"type": "text", "text": snap3_same_hdr}], "is_error": False},
            tool_call_id="c3",
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        assert r3_coord.text == snap3_same_hdr
        assert "unchanged line" not in r3_coord.text

        # Non-coordinate, same-header DOM/ref snapshot with small mutation (2 lines changed
        # out of 45) STILL gets partial line-elision cleanly.
        dom_ledger = SnapshotDiffLedger()
        dom1 = self._make_ref_snapshot()
        r_dom1 = format_mcp_result(
            {"content": [{"type": "text", "text": dom1}], "is_error": False},
            tool_call_id="d1",
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=dom_ledger,
        )
        assert r_dom1.text == dom1

        dom2 = self._make_ref_snapshot(
            changed_rows={
                10: 'uid=1_10 [textbox] "Email Address" value="alice@example.com" [ref=e10]',
                30: 'uid=1_30 [button] "Submit Order" enabled=true [ref=e30]',
            }
        )
        r_dom2 = format_mcp_result(
            {"content": [{"type": "text", "text": dom2}], "is_error": False},
            tool_call_id="d2",
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=dom_ledger,
        )
        assert r_dom2.text.startswith("Page snapshot (https://example.com/orders):")
        assert 'value="alice@example.com"' in r_dom2.text
        assert '"Submit Order"' in r_dom2.text
        assert "unchanged lines from previous browser_snapshot snapshot omitted" in r_dom2.text
        assert len(r_dom2.text) < len(dom2) // 2

        # Non-coordinate snapshot whose top-level header changed (e.g. URL/view change)
        # MUST bypass partial elision even with >90% shared body lines.
        dom3_new_hdr = self._make_ref_snapshot(
            header="Page snapshot (https://example.com/settings):",
            changed_rows={
                10: 'uid=1_10 [textbox] "Email Address" value="alice@example.com" [ref=e10]',
                30: 'uid=1_30 [button] "Submit Order" enabled=true [ref=e30]',
            },
        )
        r_dom3 = format_mcp_result(
            {"content": [{"type": "text", "text": dom3_new_hdr}], "is_error": False},
            tool_call_id="d3",
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=dom_ledger,
        )
        assert r_dom3.text == dom3_new_hdr
        assert "unchanged line" not in r_dom3.text

        # McpManager.forget_seen_urls clears both seen_urls and snapshot_diffs on compaction.
        manager = McpManager(str(tmp_path))
        sess_ledger = manager._snapshot_diff_ledger("sess-1")
        assert sess_ledger is not None
        sess_ledger.record("mcp__ui_tree", "h", ["line-a"])
        assert len(sess_ledger) == 1
        manager.forget_seen_urls("sess-1")
        fresh_ledger = manager._snapshot_diff_ledger("sess-1")
        assert fresh_ledger is not None
        assert len(fresh_ledger) == 0

    def test_skips_json_xml_code_yaml_files_errors_search_resources_and_off(
        self, tmp_path: Any
    ) -> None:
        import json

        from local_operator.harness.types import ToolContext
        from local_operator.mcp.manager import _format_with_normalization_setting
        from local_operator.mcp.tool_bridge import SnapshotDiffLedger
        from local_operator.tools.result_normalize import is_snapshot_tool

        # Tool classification gate: UI/DOM/a11y snapshot tools match; file/fetch/search/dir skip.
        assert is_snapshot_tool("ui_tree") is True
        assert is_snapshot_tool("take_snapshot") is True
        assert is_snapshot_tool("browser_snapshot") is True
        assert is_snapshot_tool("accessibility_tree") is True
        assert is_snapshot_tool("view_hierarchy") is True
        assert is_snapshot_tool("read_file") is False
        assert is_snapshot_tool("directory_tree") is False
        assert is_snapshot_tool("file_tree") is False
        assert is_snapshot_tool("git_tree") is False
        assert is_snapshot_tool("fetch") is False
        assert is_snapshot_tool("search_snapshot") is False

        ledger = SnapshotDiffLedger()

        # BLOCKER-3 regression: JSON record arrays under text_rendering=True (_columnar) stay
        # intact even when the bare tool name matches is_snapshot_tool.
        rows_1 = json.dumps(
            [
                {"id": i, "code": f"order-{i:03d}", "status": "open", "note": "padding-text"}
                for i in range(40)
            ]
        )
        rows_2 = json.dumps(
            [
                {
                    "id": i,
                    "code": f"order-{i:03d}",
                    "status": "open" if i != 20 else "closed",
                    "note": "padding-text",
                }
                for i in range(40)
            ]
        )
        r_c1 = format_mcp_result(
            {"content": [{"type": "text", "text": rows_1}], "is_error": False},
            tool_name="mcp__svc_take_snapshot",
            mcp_tool_name="take_snapshot",
            text_rendering=True,
            snapshot_diffs=ledger,
        )
        r_c2 = format_mcp_result(
            {"content": [{"type": "text", "text": rows_2}], "is_error": False},
            tool_name="mcp__svc_take_snapshot",
            mcp_tool_name="take_snapshot",
            text_rendering=True,
            snapshot_diffs=ledger,
        )
        assert '"code"' in r_c1.text and '"code"' in r_c2.text
        assert "unchanged line" not in r_c2.text

        # BLOCKER-3 regression: fetched JSON pages under text_rendering=True never elide across
        # different URLs.
        page_body = "\n".join(
            f"Section paragraph line {i:03d} with enough words to exceed threshold."
            for i in range(45)
        )
        p1 = json.dumps({"url": "https://example.com/v1/auth", "content": page_body})
        p2 = json.dumps(
            {"url": "https://example.com/v2/auth", "content": page_body + "\nNew v2 note."}
        )
        r_p1 = format_mcp_result(
            {"content": [{"type": "text", "text": p1}], "is_error": False},
            tool_name="mcp__web_fetch",
            mcp_tool_name="fetch",
            text_rendering=True,
            snapshot_diffs=ledger,
        )
        r_p2 = format_mcp_result(
            {"content": [{"type": "text", "text": p2}], "is_error": False},
            tool_name="mcp__web_fetch",
            mcp_tool_name="fetch",
            text_rendering=True,
            snapshot_diffs=ledger,
        )
        assert "https://example.com/v2/auth" in r_p2.text
        assert len(r_p2.text) >= len(r_p1.text)
        assert "unchanged line" not in r_p2.text

        # MAJOR-4 regression: plain-text YAML file reads (`---\n`) and embedded fenced code
        # blocks are never elided.
        yaml_staging = "---\n" + "\n".join(
            f"setting_{i:02d}: value_for_environment_{i:02d}" for i in range(45)
        )
        yaml_prod = "---\n" + "\n".join(
            f"setting_{i:02d}: value_for_environment_{i:02d}" for i in range(43)
        )
        format_mcp_result(
            {"content": [{"type": "text", "text": yaml_staging}], "is_error": False},
            tool_name="mcp__fs_read_file",
            mcp_tool_name="read_file",
            snapshot_diffs=ledger,
        )
        r_yaml = format_mcp_result(
            {"content": [{"type": "text", "text": yaml_prod}], "is_error": False},
            tool_name="mcp__fs_read_file",
            mcp_tool_name="read_file",
            snapshot_diffs=ledger,
        )
        assert r_yaml.text == yaml_prod

        code_doc_1 = (
            "Snapshot:\n```python\n"
            + "\n".join(f"x_{i:02d} = {i}  # shared code line" for i in range(45))
            + "\n```"
        )
        code_doc_2 = (
            "Snapshot:\n```python\n"
            + "\n".join(f"x_{i:02d} = {i}  # shared code line" for i in range(44))
            + "\n```"
        )
        format_mcp_result(
            {"content": [{"type": "text", "text": code_doc_1}], "is_error": False},
            tool_name="mcp__ui_take_snapshot",
            mcp_tool_name="take_snapshot",
            snapshot_diffs=ledger,
        )
        r_code = format_mcp_result(
            {"content": [{"type": "text", "text": code_doc_2}], "is_error": False},
            tool_name="mcp__ui_take_snapshot",
            mcp_tool_name="take_snapshot",
            snapshot_diffs=ledger,
        )
        assert r_code.text == code_doc_2

        # XML/HTML markup is never elided.
        xml_doc = (
            "<root>\n"
            + "\n".join(
                f"  <item id='{i:03d}'>Repeated xml payload content {i}</item>" for i in range(45)
            )
            + "\n</root>"
        )
        format_mcp_result(
            {"content": [{"type": "text", "text": xml_doc}], "is_error": False},
            tool_name="mcp__ui_dom_snapshot",
            mcp_tool_name="dom_snapshot",
            snapshot_diffs=ledger,
        )
        r_xml = format_mcp_result(
            {"content": [{"type": "text", "text": xml_doc}], "is_error": False},
            tool_name="mcp__ui_dom_snapshot",
            mcp_tool_name="dom_snapshot",
            snapshot_diffs=ledger,
        )
        assert r_xml.text == xml_doc

        # normalization="off", errors, resource blocks, and machine_read=True stay verbatim.
        snap = self._make_snapshot()
        r_off1 = format_mcp_result(
            {"content": [{"type": "text", "text": snap}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            normalization="off",
            snapshot_diffs=ledger,
        )
        r_off2 = format_mcp_result(
            {"content": [{"type": "text", "text": snap}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            normalization="off",
            snapshot_diffs=ledger,
        )
        assert r_off1.text == snap and r_off2.text == snap

        format_mcp_result(
            {"content": [{"type": "text", "text": snap}], "is_error": True},
            tool_name="mcp__ui_err_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        r_after_err = format_mcp_result(
            {"content": [{"type": "text", "text": snap}], "is_error": False},
            tool_name="mcp__ui_err_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        assert r_after_err.text == snap

        ctx = ToolContext(cwd=str(tmp_path), session_id="sess-mread")
        r_mr1 = _format_with_normalization_setting(
            {"content": [{"type": "text", "text": snap}], "is_error": False},
            "mr1",
            "mcp__ui_tree",
            ctx,
            producer_scope=None,
            machine_read=True,
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        r_mr2 = _format_with_normalization_setting(
            {"content": [{"type": "text", "text": snap}], "is_error": False},
            "mr2",
            "mcp__ui_tree",
            ctx,
            producer_scope=None,
            machine_read=True,
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        assert r_mr1.text == snap and r_mr2.text == snap

        # Embedded resource blocks are never elided.
        res_block = {"type": "resource", "resource": {"uri": "file:///snap.txt", "text": snap}}
        r_res1 = format_mcp_result(
            {"content": [res_block], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        r_res2 = format_mcp_result(
            {"content": [res_block], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ledger,
        )
        assert r_res1.text == r_res2.text
        assert "Unchanged snapshot" not in r_res2.text

        # MINOR-1 regression: multi-block MCP results stay untouched and never consume slots.
        multi_ledger = SnapshotDiffLedger()
        r_mb1 = format_mcp_result(
            {
                "content": [{"type": "text", "text": snap}, {"type": "text", "text": snap}],
                "is_error": False,
            },
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=multi_ledger,
        )
        assert len(multi_ledger) == 0
        assert "Unchanged snapshot" not in r_mb1.text

    def test_deletions_reorders_and_alternating_views_never_falsely_claim_identical(self) -> None:
        """BLOCKER-2 + Gen 14 3B regression: deletions, reorders, and View A ->
        Dialog B -> View A view switches must never emit false identical receipts,
        hide removals, or drop live coordinates."""
        from local_operator.mcp.tool_bridge import SnapshotDiffLedger

        # 1. Non-coordinate DOM/ref snapshots: small pure deletion still surfaces
        #    removed lines; reorder and large deletion emit the full snapshot.
        ledger = SnapshotDiffLedger()
        snap45 = self._make_ref_snapshot("Page snapshot (items):", count=45)
        format_mcp_result(
            {"content": [{"type": "text", "text": snap45}], "is_error": False},
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=ledger,
        )

        # Pure small deletion (3 of 45 removed) -> surfaces all 3 removed lines explicitly.
        snap42 = self._make_ref_snapshot("Page snapshot (items):", count=42)
        r_del3 = format_mcp_result(
            {"content": [{"type": "text", "text": snap42}], "is_error": False},
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=ledger,
        )
        assert "identical to previous" not in r_del3.text
        assert "3 lines removed" in r_del3.text
        assert "Control item 42" in r_del3.text
        assert "Control item 43" in r_del3.text
        assert "Control item 44" in r_del3.text

        # Pure reorder (same 42 lines reversed) -> never claims identical; emits full snapshot.
        rev_lines = snap42.splitlines()
        snap42_rev = "\n".join([rev_lines[0], *reversed(rev_lines[1:])])
        r_rev = format_mcp_result(
            {"content": [{"type": "text", "text": snap42_rev}], "is_error": False},
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=ledger,
        )
        assert "identical to previous" not in r_rev.text
        assert r_rev.text == snap42_rev

        # Pure large deletion (20 of 42 removed > max surfaced) -> emits full snapshot.
        snap22 = self._make_ref_snapshot("Page snapshot (items):", count=22)
        r_del20 = format_mcp_result(
            {"content": [{"type": "text", "text": snap22}], "is_error": False},
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=ledger,
        )
        assert r_del20.text == snap22

        # 2. View A -> Dialog B -> View A oscillation on coordinate-bearing UI tree:
        #    MAX_HISTORY_PER_TOOL == 1 ensures returning to View A emits FULL View A
        #    coordinates, while an immediate consecutive repeat of View A still elides!
        ui_ledger = SnapshotDiffLedger()
        view_a = self._make_snapshot(
            "UI tree (active_window, coords=model_visible, nodes=45):", count=45
        )
        dialog_b = "\n".join(
            [
                "UI tree (active_window, coords=model_visible, nodes=25):",
                *[
                    f'[push-button] "Dialog option {idx:02d} confirmation button" '
                    f"@ ({220 + idx},310) [110x28]"
                    for idx in range(25)
                ],
            ]
        )
        r_a1 = format_mcp_result(
            {"content": [{"type": "text", "text": view_a}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_a1.text == view_a

        r_b = format_mcp_result(
            {"content": [{"type": "text", "text": dialog_b}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_b.text == dialog_b

        r_a2 = format_mcp_result(
            {"content": [{"type": "text", "text": view_a}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_a2.text == view_a
        assert "@ (100,60)" in r_a2.text
        assert "unchanged" not in r_a2.text.lower()

        # Immediate consecutive View A repeat STILL elides via Case 1!
        r_a3 = format_mcp_result(
            {"content": [{"type": "text", "text": view_a}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_a3.text.startswith("[Unchanged snapshot: identical to previous ui_tree result")

        # Partial deletion on coordinate-bearing UI tree returns full coordinates.
        view_a_del3 = self._make_snapshot(
            "UI tree (active_window, coords=model_visible, nodes=45):", count=42
        )
        r_a_del = format_mcp_result(
            {"content": [{"type": "text", "text": view_a_del3}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_a_del.text == view_a_del3

        # 2b. Short modal dialog (< 1,500 chars / < 20 lines) between two identical
        #     View A snapshots MUST evict View A so returning to View A never emits a
        #     false "identical to previous" receipt pointing at the closed dialog!
        short_dialog = (
            "UI tree (active_window, coords=model_visible, nodes=2):\n"
            '[push-button] "Save" @ (420,310) [80x28]\n'
            '[push-button] "Cancel" @ (510,310) [80x28]'
        )
        r_before_short = format_mcp_result(
            {"content": [{"type": "text", "text": view_a}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_before_short.text == view_a
        r_short = format_mcp_result(
            {"content": [{"type": "text", "text": short_dialog}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_short.text == short_dialog
        r_after_short = format_mcp_result(
            {"content": [{"type": "text", "text": view_a}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_after_short.text == view_a
        # Immediately consecutive View A after that STILL elides via Case 1!
        r_after_short_dup = format_mcp_result(
            {"content": [{"type": "text", "text": view_a}], "is_error": False},
            tool_name="mcp__ui_tree",
            mcp_tool_name="ui_tree",
            snapshot_diffs=ui_ledger,
        )
        assert r_after_short_dup.text.startswith(
            "[Unchanged snapshot: identical to previous ui_tree result"
        )

        # 3. View A -> Dialog B -> View A on non-coordinate DOM/ref snapshots ALSO
        #    returns FULL View A because MAX_HISTORY_PER_TOOL == 1 evicted View A!
        dom_osc = SnapshotDiffLedger()
        dom_a = self._make_ref_snapshot("Page snapshot (https://example.com/list):", count=45)
        dom_b = "\n".join(
            [
                "Page snapshot (https://example.com/modal):",
                *[
                    f'uid=2_{idx:02d} [button] "Modal choice {idx:02d} dialog entry" '
                    f"[ref=m{idx:02d}]"
                    for idx in range(25)
                ],
            ]
        )
        format_mcp_result(
            {"content": [{"type": "text", "text": dom_a}], "is_error": False},
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=dom_osc,
        )
        format_mcp_result(
            {"content": [{"type": "text", "text": dom_b}], "is_error": False},
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=dom_osc,
        )
        r_dom_a_back = format_mcp_result(
            {"content": [{"type": "text", "text": dom_a}], "is_error": False},
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            snapshot_diffs=dom_osc,
        )
        assert r_dom_a_back.text == dom_a

    def test_spilled_or_truncated_snapshot_never_records_unseen_tail_lines(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """BLOCKER-1 regression: lines cut off by spill_truncate (details['spill'])
        or degraded unrouted_truncate (details=None) must never be recorded as seen."""
        import local_operator.tools.builtin as builtin_mod
        from local_operator.harness.types import ToolContext
        from local_operator.mcp.tool_bridge import SnapshotDiffLedger

        # Use non-coordinate DOM/ref snapshot so partial line-elision WOULD fire if
        # unseen spilled lines had leaked into SnapshotDiffLedger.
        ledger = SnapshotDiffLedger()
        big_snap = self._make_ref_snapshot("Page snapshot (nodes=250):", count=250)
        assert len(big_snap) > 15_000
        ctx = ToolContext(cwd=str(tmp_path), session_id="sess-spill", spill_readable=True)
        r1 = format_mcp_result(
            {"content": [{"type": "text", "text": big_snap}], "is_error": False},
            tool_call_id="sp1",
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            context=ctx,
            snapshot_diffs=ledger,
        )
        assert "spill" in (r1.details or {})
        assert "Control item 120" not in r1.text

        # Follow-up snapshot containing ONLY unseen cut middle lines (100..145) must NOT be elided.
        mid_lines = ["Page snapshot (nodes=250):"] + [
            f'uid=1_{idx:02d} [button] "Control item {idx:02d} toolbar action" [ref=e{idx:02d}]'
            for idx in range(100, 145)
        ]
        mid_snap = "\n".join(mid_lines)
        r2 = format_mcp_result(
            {"content": [{"type": "text", "text": mid_snap}], "is_error": False},
            tool_call_id="sp2",
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            context=ctx,
            snapshot_diffs=ledger,
        )
        assert "Unchanged snapshot" not in r2.text
        assert "unchanged line" not in r2.text
        assert "Control item 120" in r2.text

        # Degraded unrouted_truncate path (spill writer returns None -> details has no 'spill').
        degraded_ledger = SnapshotDiffLedger()
        monkeypatch.setattr(builtin_mod, "_spill", lambda *_a, **_kw: None)
        r_deg1 = format_mcp_result(
            {"content": [{"type": "text", "text": big_snap}], "is_error": False},
            tool_call_id="deg1",
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            context=ctx,
            snapshot_diffs=degraded_ledger,
        )
        assert "spill" not in (r_deg1.details or {})
        assert "Control item 120" not in r_deg1.text
        r_deg2 = format_mcp_result(
            {"content": [{"type": "text", "text": mid_snap}], "is_error": False},
            tool_call_id="deg2",
            tool_name="mcp__browser_snapshot",
            mcp_tool_name="browser_snapshot",
            context=ctx,
            snapshot_diffs=degraded_ledger,
        )
        assert "Unchanged snapshot" not in r_deg2.text
        assert "unchanged line" not in r_deg2.text
        assert "Control item 120" in r_deg2.text
