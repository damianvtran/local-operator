"""``net_session_peek`` / ``peer_session_peek`` at the handler level.

The parity proof (remote text == the owner's local peek) lives beside the
local peek tests in ``tests/unit/tools/test_sessions_tool.py``, and the real
two-relay run in ``test_sessions_pilot_cli.py``; this file pins the op's
contract edges: authority, wire typing, the old-peer answer and the regex caps.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
from local_operator.network import peek as net_peek
from local_operator.network import relay, types, wire
from local_operator.network.types import MeshRefusal

SESSION = "0123456789ab"


def _journal(root: Path, rows: int = 4) -> Path:
    directory = root / "sessions" / SESSION
    directory.mkdir(parents=True)
    lines = [
        json.dumps(
            {
                "id": f"{i:032x}",
                "ts": i,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "user",
                    "content": [{"text": f"row {i}"}],
                },
            }
        )
        for i in range(1, rows + 1)
    ]
    (directory / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def test_the_op_is_registered_with_view_authority_and_advertised() -> None:
    """``view`` like ``net_session_history``; a slice op with a local half; the
    capability string is in the handshake list a viewer's relay checks."""
    assert types.OP_CAPABILITY["net_session_peek"] == "view"
    assert "net_session_peek" in types.NET_OPS
    assert "peer_session_peek" in types.LOCAL_OPS
    assert "peer_session_peek" not in types.OP_CAPABILITY
    assert "net_session_peek" in relay.SLICE_PEER_OPS
    assert "peer_session_peek" in relay.SLICE_LOCAL_OPS
    assert "local_operator.network.peek" in relay.SLICE_MODULES
    assert wire.SESSION_PEEK_V1 in wire.LINK_CAPABILITIES


def test_the_owner_serves_a_stored_session_from_its_journal(tmp_path: Path) -> None:
    """No runtime anywhere: the owner reads its disk and answers the window."""
    _journal(tmp_path)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "head": 2}, own_label="b")
    assert answer["mode"] == "head" and answer["session_id"] == SESSION
    assert [step["body"] for step in answer["window"]["steps"]] == ["row 1", "row 2"]
    assert answer["request"] == {"head": 2}


@pytest.mark.parametrize(
    ("frame", "code", "words"),
    [
        ({}, "protocol_error", "must name a session_id"),
        ({"session_id": "ffffffffffff"}, "unknown_session", "does not hold a session"),
        ({"session_id": SESSION, "head": "2"}, "invalid_request", "whole number"),
        ({"session_id": SESSION, "head": True}, "invalid_request", "whole number"),
        ({"session_id": SESSION, "query": 7}, "invalid_request", "must be text"),
        ({"session_id": SESSION, "steps": 51}, "invalid_request", "too many for one peek"),
        ({"session_id": SESSION, "steps": 2, "head": 2}, "invalid_request", "one window"),
        ({"session_id": SESSION, "before_id": "nope"}, "invalid_request", "no transcript entry"),
    ],
)
def test_the_owner_refuses_bad_frames_by_name(
    tmp_path: Path, frame: dict[str, Any], code: str, words: str
) -> None:
    """A granted peer is still untrusted input: wrong types and over-budget
    windows are named refusals, never a TypeError on the link thread."""
    _journal(tmp_path)
    with pytest.raises(MeshRefusal) as caught:
        net_peek.serve(tmp_path, frame, own_label="b")
    assert caught.value.code == code and words in caught.value.sentence


def test_query_counts_matches_beyond_its_window_and_anchors_at_first(tmp_path: Path) -> None:
    _journal(tmp_path, rows=140)
    answer = net_peek.serve(
        tmp_path,
        {"session_id": SESSION, "query": r"\brow (3|70|140)\b", "regex": True, "steps": 5},
        own_label="b",
    )
    window = answer["window"]
    assert window["match_id"] == f"{3:032x}"
    assert [step["body"] for step in window["steps"]] == [f"row {i}" for i in range(1, 6)]
    assert "match count: 3 (whole transcript)" in window["note"]
    assert "up to 2 before and 2 after" in window["note"]
    print(window["note"])


def test_head_and_digest_stay_small_and_oversize_names_a_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOP_LANG", "en")
    path = _journal(tmp_path, rows=140) / "transcript.jsonl"
    rows = path.read_text().splitlines()
    # Use the real cap for the source journal; a smaller test cap lets us
    # exercise the reply refusal without weakening production's body clipping.
    pad = "你好é" * net_peek.SESSION_PEEK_REPLY_BUDGET_BYTES
    for i in range(len(rows) - 8, len(rows)):
        row = json.loads(rows[i])
        row["payload"]["content"][0]["text"] = pad if i == len(rows) - 1 else pad[:1_000]
        rows[i] = json.dumps(row)
    for role, extra in (
        ("assistant", {"tool_calls": [{"name": "edit", "arguments": {"path": "src/main.py"}}]}),
        ("tool", {"tool_name": "edit", "is_error": True}),
    ):
        row = json.loads(rows[-3 if role == "assistant" else -2])
        row["payload"].update(
            role=role, content=[{"text": "refused; commit deadbeef, PR #24"}], **extra
        )
        rows[-3 if role == "assistant" else -2] = json.dumps(row)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert path.stat().st_size > net_peek.SESSION_PEEK_REPLY_BUDGET_BYTES
    base = {"op": "net_session_peek", "req": 314159, "session_id": SESSION}
    head = net_peek.serve(tmp_path, {**base, "head": 2}, own_label="b")
    assert [step["body"] for step in head["window"]["steps"]] == ["row 1", "row 2"]
    print("head:", [step["body"] for step in head["window"]["steps"]])
    digest = net_peek.serve(tmp_path, {**base, "digest": True}, own_label="b")
    fold = digest["digest"]["text"]
    assert "digest fold (not the full transcript)" in fold
    assert "tools: edit; file paths: src/main.py; commits/PRs: commit deadbeef, PR #24" in fold
    assert "refusals/errors:" in fold
    assert len(fold.splitlines()) <= 10
    budget = 3_000
    assert len(json.dumps(head).encode()) < budget
    assert len(json.dumps(digest).encode()) < budget
    print(fold)
    server = _peek_server(tmp_path)
    monkeypatch.setattr(server, "_own_label", lambda: "b")
    link = _PeekLink("device-a")

    def ask(**shape: Any) -> dict[str, Any]:
        return server._run_handler(  # noqa: SLF001
            link,  # type: ignore[arg-type]
            {**base, **shape},
            net_peek.make_handler(server),
            types.Granted(action="net_session_peek"),
        )

    try:
        ack = ask()
        assert ack["op"] == "ack" and ack["req"] == base["req"]
        # Seal the relay's actual ACK and strip only record overhead: the four
        # byte length and 16-byte GCM tag, not any part of the JSON envelope.
        keys = wire.LinkKeys(b"l" * 16, b"k" * 32, b"j" * 32, b"i" * 4, b"h" * 4)
        codec = wire.LinkCrypto(keys, role="dialer", compression=False)
        ack_size = len(codec.seal(ack)) - 4 - 16
        detail_size = len(codec.seal(ack["detail"])) - 4 - 16
        assert ack_size > detail_size > budget
        assert len(json.dumps(ack, ensure_ascii=True).encode()) != ack_size

        # CHANGED 2026-12-07 (remote peek clip): an over-budget window is no
        # longer refused while a smaller one fits. The tail is re-read as the
        # newest steps that fit and says how many of the requested it shows.
        monkeypatch.setattr(net_peek, "SESSION_PEEK_REPLY_BUDGET_BYTES", budget)
        trimmed = ask()
        assert trimmed["op"] == "ack", trimmed
        full_steps = ack["detail"]["window"]["steps"]
        steps = trimmed["detail"]["window"]["steps"]
        assert 1 <= len(steps) < len(full_steps) == 12
        assert [s["body"] for s in steps] == [s["body"] for s in full_steps[-len(steps) :]]
        assert (
            f"Steps shown: {len(steps)} of 12 requested. The rest did not fit the peek "
            f"reply limit ({budget:,} bytes)."
        ) in trimmed["detail"]["window"]["note"]
        assert trimmed["detail"]["window"]["has_older"] is True
        assert len(wire.encode_peer_payload(trimmed)) <= budget
        print(trimmed["detail"]["window"]["note"])
        for shape in ({"head": 1}, {"digest": True}):
            assert ask(**shape)["detail"]["mode"] in shape

        # The detail alone fits at this limit, but the ACK does not: trimmed.
        monkeypatch.setattr(net_peek, "SESSION_PEEK_REPLY_BUDGET_BYTES", ack_size - 1)
        assert len(ask()["detail"]["window"]["steps"]) < 12
        monkeypatch.setattr(net_peek, "SESSION_PEEK_REPLY_BUDGET_BYTES", ack_size)
        assert ask() == ack

        # Only an envelope that cannot carry even one step is still refused,
        # in today's words.
        monkeypatch.setattr(net_peek, "SESSION_PEEK_REPLY_BUDGET_BYTES", 400)
        refusal = ask()
        assert refusal["code"] == "reply_too_large"
        assert refusal["message"] == (
            f"This uncompressed peek ACK is {ack_size:,} bytes; "
            "the peek ACK limit is 400 bytes. Try `head=1` (opening step), "
            "`digest` (compact fold), or fewer `steps` for this window."
        )
    finally:
        server.stop()


def test_a_bounded_query_reports_only_a_lower_bound_and_ignores_hidden_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness.message_types import SESSION_BINDING_NOTICE_MESSAGE_TYPE
    from local_operator.session import peek

    path = _journal(tmp_path) / "transcript.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    hidden = json.loads(lines[2])
    hidden["payload"].update(kind="custom", custom_type=SESSION_BINDING_NOTICE_MESSAGE_TYPE)
    lines[2] = json.dumps(hidden).encode() + b"\n"
    path.write_bytes(b"".join(lines))
    # The NEWEST window: row 4, the hidden row 3, and two bytes of row 2 — a
    # prefix-less fragment that must be neither matched nor counted.
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", sum(map(len, lines[2:])) + 2)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row"}, own_label="b")
    window = answer["window"]
    assert window["match_count"] == 1 and window["match_count_complete"] is False
    assert "count is a lower bound" in window["note"]
    assert "skipped" not in window["note"]
    assert [step["body"] for step in window["steps"]] == ["row 4"]
    assert window["has_older"] is True


def test_a_query_past_the_scan_budget_searches_the_newest_rows_and_names_the_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12-10 03:17Z: a needle written minutes earlier into a large journal
    answered "match count: 0 (first 16,777,216 bytes)" — the owner scanned the
    OLDEST 16 MiB. The newest rows are what a peer asks about, so the bounded
    window ends at EOF and the receipt names the span left unscanned."""
    from local_operator.network.cli import _peek_journal_receipt
    from local_operator.session import peek
    from local_operator.tools.builtin import _sessions_peek_mesh_journal

    directory = _journal(tmp_path, rows=40)
    _row(directory, "written minutes ago: needle-0317")
    path = directory / "transcript.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    size = path.stat().st_size
    budget = sum(map(len, lines[-3:])) + 5  # three newest rows + a torn prefix
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", budget)
    covered = sum(map(len, lines[-3:]))
    unscanned = size - covered

    answer = net_peek.serve(
        tmp_path, {"session_id": SESSION, "query": "needle-0317", "steps": 5}, own_label="b"
    )
    window = answer["window"]
    assert window["match_id"] == f"{99:032x}"
    assert window["match_count"] == 1 and window["match_count_complete"] is False
    assert window["has_older"] is True and window["has_newer"] is False
    assert (window["scan_start"], window["scan_end"]) == (unscanned, size)
    assert window["scanned_bytes"] == covered
    span = f"newest {covered:,} of {size:,} bytes; {unscanned:,} older bytes not scanned"
    assert span in window["note"]
    assert "count is a lower bound" in window["note"]
    assert [step["body"] for step in window["steps"]] == [
        "row 39",
        "row 40",
        "written minutes ago: needle-0317",
    ]
    # The coordinator renders the span and the way back to older steps.
    payload, rendered = _peek_journal_receipt(answer, SESSION, "b")
    text = "\n".join(rendered)
    assert span in text and f"before_id={39:032x} for earlier" in text
    tool = _sessions_peek_mesh_journal("peek", payload, SESSION, "b", None)
    assert tool.details is not None and span in tool.text
    assert (tool.details["scan_start"], tool.details["scan_end"]) == (unscanned, size)

    # A miss for an OLDER row says what was not searched and how to get there.
    miss = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row 2"}, own_label="b")
    sentence = miss["window"]["miss"]
    assert miss["window"]["match_count"] == 0
    assert span in sentence and "head=N" in sentence
    assert f"before_id={39:032x}" in sentence


def test_a_bounded_miss_reports_older_rows_and_the_unscanned_byte_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, F1: a miss inside the newest window said "N older bytes
    not scanned" in prose but sent ``has_older: false`` — the field a caller
    reads said "nothing older", the blindness the newest-end search removes.
    A bounded miss carries ``has_older`` and the span through the owner's
    wire, the CLI JSON and the sessions tool; a whole-transcript miss does not."""
    from local_operator.network.cli import _peek_journal_receipt
    from local_operator.session import peek
    from local_operator.tools.builtin import _sessions_peek_mesh_journal

    directory = _journal(tmp_path, rows=40)
    path = directory / "transcript.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    size = path.stat().st_size
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", sum(map(len, lines[-3:])) + 5)
    unscanned = size - sum(map(len, lines[-3:]))

    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "absent"}, own_label="b")
    window = answer["window"]
    assert window["miss"] and window["steps"] == [] and window["match_count"] == 0
    assert window["has_older"] is True
    assert 0 < window["scan_start"] == unscanned and window["scan_end"] == size
    assert f"{unscanned:,} older bytes not scanned" in window["miss"]
    # Each coordinator surface keeps the field, not only the sentence.
    payload, rendered = _peek_journal_receipt(answer, SESSION, "b")
    assert payload["window"]["has_older"] is True
    assert payload["window"]["scan_start"] == unscanned
    assert rendered == [window["miss"]]
    tool = _sessions_peek_mesh_journal("peek", payload, SESSION, "b", None)
    assert tool.details is not None
    assert tool.details["has_older"] is True and tool.details["steps_shown"] == 0
    assert (tool.details["scan_start"], tool.details["scan_end"]) == (unscanned, size)
    assert f"{unscanned:,} older bytes not scanned" in tool.text

    # The whole transcript searched: a miss there is a true "nothing older".
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", size)
    whole = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "absent"}, own_label="b")
    window = whole["window"]
    assert window["miss"] and "whole transcript" in window["miss"]
    assert window["has_older"] is False
    assert (window["scan_start"], window["scan_end"]) == (0, size)
    payload, _ = _peek_journal_receipt(whole, SESSION, "b")
    tool = _sessions_peek_mesh_journal("peek", payload, SESSION, "b", None)
    assert tool.details is not None and tool.details["has_older"] is False


@pytest.mark.parametrize(("into_row", "count"), [(0, 1), (1, 0), (40, 0)])
def test_the_row_straddling_the_scan_start_is_never_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, into_row: int, count: int
) -> None:
    """A window start on a row boundary keeps that row; one byte past it, the
    row is a fragment — its suffix still holds the needle, yet it is neither
    matched nor reported as an unrenderable skip."""
    from local_operator.session import peek

    directory = _journal(tmp_path, rows=6)
    path = directory / "transcript.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    assert lines[3].endswith(b'"row 4"}]}}\n')  # the needle sits in the last 40 bytes
    tail = sum(map(len, lines[4:]))
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", tail + len(lines[3]) - into_row)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row 4"}, own_label="b")
    window = answer["window"]
    assert window["match_count"] == count
    assert "skipped" not in (window["note"] or window["miss"])
    size = path.stat().st_size
    assert window["scan_start"] == size - tail - (len(lines[3]) if count else 0)
    if count:
        assert window["has_older"] is True
    else:
        assert window["match_id"] is None and window["miss"]


@pytest.mark.parametrize("visible", ["你好", 'quoted "text" with \\path\nand a new line'])
def test_peer_query_matches_visible_text(tmp_path: Path, visible: str) -> None:
    directory = _journal(tmp_path)
    _row(directory, visible)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "query": visible}, own_label="b")
    window = answer["window"]
    assert window["match_count"] == 1
    assert window["match_count_complete"] is True
    assert window["steps"][-1]["body"] == visible


def test_peer_query_counts_a_match_before_display_elision(tmp_path: Path) -> None:
    from local_operator.harness.comms import PEEK_STEP_CHARS

    directory = _journal(tmp_path)
    pad = "x" * PEEK_STEP_CHARS
    _row(directory, f"{pad}你好{pad}")
    reply = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "你好"}, own_label="b")
    assert reply["window"]["match_count"] == 1
    assert "chars elided" in reply["window"]["steps"][-1]["body"]
    assert "你好" not in reply["window"]["steps"][-1]["body"]


@pytest.mark.parametrize("bad_index", [0, 2], ids=["before-hit", "after-hit"])
@pytest.mark.parametrize(
    "shape",
    [
        "escaped-surrogate",
        "raw-utf8",
        "deep-json",
        "unencodable-cursor",
        "empty-id",
    ],
)
def test_peer_query_keeps_a_good_hit_with_an_unrenderable_neighbor(
    tmp_path: Path, bad_index: int, shape: str
) -> None:
    path = _journal(tmp_path, rows=3) / "transcript.jsonl"
    lines = path.read_bytes().splitlines()
    bad = json.loads(lines[bad_index])
    payload = bad["payload"]
    if shape == "escaped-surrogate":
        payload["content"] = [{"text": "\ud800"}]
    elif shape in {"raw-utf8", "deep-json"}:
        payload["content"] = [{"text": "BAD_VALUE"}]
    elif shape == "unencodable-cursor":
        bad["id"] = "\udfff"
    elif shape == "empty-id":
        bad["id"] = ""
        payload["content"] = [{"text": "row 2"}]
    raw = json.dumps(bad).encode("ascii")
    if shape == "raw-utf8":
        # Invalid journal bytes, not a valid JSON escape for a surrogate.
        raw = raw.replace(b"BAD_VALUE", b"\xff")
    elif shape == "deep-json":
        # Leave one array unclosed: 3.14 can decode deeper JSON than 3.12,
        # so depth alone does not guarantee a decoder failure.
        raw = raw.replace(b'"BAD_VALUE"', b"[" * 10_000 + b"0" + b"]" * 9_999)
    lines[bad_index] = raw
    path.write_bytes(b"\n".join(lines) + b"\n")

    # steps=3 would put the corrupt neighbor on the ACK, if admitted.
    answer = net_peek.serve(
        tmp_path, {"session_id": SESSION, "query": "row 2", "steps": 3}, own_label="b"
    )
    window = answer["window"]
    assert window["match_count"] == 1
    assert window["match_count_complete"] is False
    assert "1 unrenderable row skipped; count is a lower bound" in window["note"]
    bodies = [step["body"] for step in window["steps"]]
    assert bodies == (["row 2", "row 3"] if bad_index == 0 else ["row 1", "row 2"])
    assert bodies[window["match_step"] - 1] == "row 2"
    if bad_index == 0 and shape == "escaped-surrogate":
        assert answer["name"] == f"session {SESSION}"
    print(f"{shape}: {bodies}; {window['note']}")


def test_peer_query_counts_skips_outside_its_window_and_on_a_miss(tmp_path: Path) -> None:
    path = _journal(tmp_path, rows=3) / "transcript.jsonl"
    lines = path.read_bytes().splitlines()
    bad = json.loads(lines[0])
    bad["payload"]["content"] = [{"text": "\ud800"}]
    path.write_bytes(b"\n".join([json.dumps(bad).encode("ascii"), lines[1], b"{"]) + b"\n")

    for query, expected_count in [("row 2", 1), ("absent", 0)]:
        answer = net_peek.serve(
            tmp_path, {"session_id": SESSION, "query": query, "steps": 1}, own_label="b"
        )
        window = answer["window"]
        assert window["match_count"] == expected_count
        assert window["match_count_complete"] is False
        receipt = window["note"] if expected_count else window["miss"]
        assert "2 unrenderable rows skipped; count is a lower bound" in receipt


@pytest.mark.parametrize("shape", ["null-id", "object-id", "nested-text-array", "clean"])
def test_peer_query_counts_only_raw_identity_and_text(tmp_path: Path, shape: str) -> None:
    path = _journal(tmp_path, rows=3) / "transcript.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    if shape == "null-id":
        first["id"] = None
    elif shape == "object-id":
        first["id"] = {"not": "a cursor"}
    if shape != "clean":
        text = [["row 2"]] if shape == "nested-text-array" else "row 2"
        first["payload"]["content"] = [{"text": text}]
    lines[0] = json.dumps(first)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    answer = net_peek.serve(
        tmp_path, {"session_id": SESSION, "query": "row 2", "steps": 3}, own_label="b"
    )
    window = answer["window"]
    assert window["match_count"] == 1
    assert window["match_count_complete"] is (shape == "clean")
    assert window["match_id"] == f"{2:032x}"
    assert window["before_cursor"] == f"{1 if shape == 'clean' else 2:032x}"
    assert window["after_cursor"] == f"{3:032x}"
    bodies = [step["body"] for step in window["steps"]]
    assert bodies == (["row 1", "row 2", "row 3"] if shape == "clean" else ["row 2", "row 3"])
    scope = "whole transcript"
    if shape != "clean":
        scope += "; 1 unrenderable row skipped; count is a lower bound"
    assert window["note"] == f"match count: 1 ({scope}); first match, up to 1 before and 1 after"
    print(f"{shape}: {window['note']}")


def test_peer_query_raw_text_guard_negative_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bypass _peer_search_has_raw_text: stringifying an array restores a false hit."""
    from local_operator.session import peek

    path = _journal(tmp_path, rows=2) / "transcript.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    bad = json.loads(lines[0])
    bad["payload"]["content"] = [{"text": [["row 2"]]}]
    lines[0] = json.dumps(bad)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    frame = {"session_id": SESSION, "query": "row 2", "steps": 3}

    guarded = net_peek.serve(tmp_path, frame, own_label="b")["window"]
    assert guarded["match_count"] == 1
    assert guarded["match_id"] == f"{2:032x}"
    assert "1 unrenderable row skipped" in guarded["note"]

    monkeypatch.setattr(peek, "_peer_search_has_raw_text", lambda _: True)
    bypassed = net_peek.serve(tmp_path, frame, own_label="b")["window"]
    assert bypassed["match_count"] == 2
    assert bypassed["match_count_complete"] is True
    assert bypassed["match_id"] == f"{1:032x}"
    assert bypassed["before_cursor"] == f"{1:032x}"
    assert bypassed["steps"][0]["body"] == "[['row 2']]"
    print(f"guarded: {guarded['note']}; bypassed: {bypassed['note']}")


@pytest.mark.parametrize("shape", ["cycle", "deep-wide-json", "deep-decoder-bound"])
def test_peer_query_skips_nested_nontext_without_walking_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    from local_operator.session import peek

    path = _journal(tmp_path, rows=2) / "transcript.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    bad = json.loads(lines[0])
    bad["payload"]["content"] = [{"text": "NESTED_VALUE"}]
    lines[0] = json.dumps(bad)
    depth_bound_hit = False
    # Bound unconditionally so the assertion below is checkable by pyright even
    # though only the cycle shape populates it; the assertion itself stays
    # inside the cycle branch, so a non-cycle run never reads an empty list as
    # evidence that nothing was walked.
    traversals: list[str] = []
    if shape == "cycle":
        # JSON cannot express a cycle. Inject it only at the counted reader's
        # decoder boundary, leaving the owner, window and ACK paths real.

        class Cycle(list[Any]):
            def __iter__(self) -> Any:
                traversals.append("iteration")
                return super().__iter__()

            def __repr__(self) -> str:
                traversals.append("stringification")
                return super().__repr__()

        cycle = Cycle()
        cycle.append(cycle)
        bad["payload"]["content"][0]["text"] = cycle
        marker = lines[0]
        monkeypatch.setattr(
            peek,
            "json",
            SimpleNamespace(loads=lambda raw: bad if raw == marker else json.loads(raw)),
        )
    else:
        # Use valid JSON. Where the decoder is stack limited, separately check
        # that the owner names the decoder bound, not just a generic skip.
        depth = 256 if shape == "deep-wide-json" else 10_000
        nested = "[" * depth + '"row 2",' * 2_047 + '"row 2"' + "]" * depth
        lines[0] = lines[0].replace('"NESTED_VALUE"', nested)
        try:
            value = json.loads(lines[0])["payload"]["content"][0]["text"]
        except RecursionError:
            assert shape == "deep-decoder-bound"
            depth_bound_hit = True
        else:
            for _ in range(depth - 1):
                value = value[0]
            assert len(value) == 2048
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    answer = net_peek.serve(
        tmp_path, {"session_id": SESSION, "query": "row 2", "steps": 3}, own_label="b"
    )
    window = answer["window"]
    assert window["match_count"] == 1
    assert window["match_count_complete"] is False
    assert window["match_id"] == f"{2:032x}"
    assert window["before_cursor"] == f"{2:032x}"
    assert [step["body"] for step in window["steps"]] == ["row 2"]
    assert "1 unrenderable row skipped; count is a lower bound" in window["note"]
    assert ("JSON decoding depth bound reached" in window["note"]) is depth_bound_hit
    if shape == "cycle":
        assert not traversals
    print(f"{shape}: {window['note']}")


def test_peer_query_keeps_pid_metadata_and_skips_only_the_malformed_text(tmp_path: Path) -> None:
    """An integer sender decorates the hit; array-valued message text is unusable."""
    path = _journal(tmp_path, rows=2) / "transcript.jsonl"
    row, malformed = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    row["payload"] = {
        "kind": "custom",
        "custom_type": PEER_MESSAGE_MESSAGE_TYPE,
        "details": {"sender": {"pid": 27182}, "body": "a real peer message"},
    }
    malformed["payload"]["content"] = [{"text": ["a real peer message"]}]
    path.write_text(f"{json.dumps(row)}\n{json.dumps(malformed)}\n", encoding="utf-8")

    window = net_peek.serve(
        tmp_path,
        {"session_id": SESSION, "query": "real peer message", "steps": 3},
        own_label="b",
    )["window"]
    assert window["match_count"] == 1, window
    assert window["match_count_complete"] is False
    assert "1 unrenderable row skipped; count is a lower bound" in window["note"]
    assert len(window["steps"]) == 1
    assert window["after_cursor"] == f"{1:032x}"
    assert window["match_id"] == f"{1:032x}"
    assert window["steps"][0]["heading"] == "peer ← 27182"
    assert window["steps"][0]["body"] == "a real peer message"

    # Coerced metadata belongs on the preview, not in the match count.
    pid_only = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "27182"}, own_label="b")[
        "window"
    ]
    assert pid_only["match_count"] == 0
    assert "1 unrenderable row skipped" in pid_only["miss"]
    print(f"PID-only sender: {window['steps'][0]}; {window['note']}")


def test_peer_query_does_not_match_a_display_only_sender(tmp_path: Path) -> None:
    path = _journal(tmp_path, rows=2) / "transcript.jsonl"
    peer, genuine = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    peer["payload"] = {
        "kind": "custom",
        "custom_type": PEER_MESSAGE_MESSAGE_TYPE,
        "details": {"sender": {"pid": 27182}, "body": "a real peer message"},
    }
    genuine["payload"]["content"] = [{"text": "from another session"}]

    def search() -> dict[str, Any]:
        path.write_text(f"{json.dumps(peer)}\n{json.dumps(genuine)}\n", encoding="utf-8")
        return net_peek.serve(
            tmp_path,
            {"session_id": SESSION, "query": "another session", "steps": 3},
            own_label="b",
        )["window"]

    window = search()
    print(window["note"], window["match_id"], window["match_step"])
    assert (window["match_count"], window["match_count_complete"]) == (1, True)
    assert window["note"] == (
        "match count: 1 (whole transcript); first match, up to 1 before and 1 after"
    )
    assert (window["match_id"], window["match_step"]) == (genuine["id"], 2)
    assert window["steps"][0]["heading"] == "peer ← 27182"

    peer["payload"]["details"]["body"] = "from another session"
    window = search()
    assert (window["match_count"], window["match_id"], window["match_step"]) == (2, peer["id"], 1)
    assert window["match_count_complete"] is True
    assert window["note"] == (
        "match count: 2 (whole transcript); first match, up to 1 before and 1 after"
    )
    assert window["steps"][0]["heading"] == "peer ← 27182"


@pytest.mark.parametrize("shape", ["missing", "null", "valid"])
def test_peer_query_receipt_tracks_invalid_row_type(tmp_path: Path, shape: str) -> None:
    path = _journal(tmp_path, rows=2) / "transcript.jsonl"
    neighbor, genuine = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    if shape == "missing":
        del neighbor["type"]
    elif shape == "null":
        neighbor["type"] = None
    path.write_text(f"{json.dumps(neighbor)}\n{json.dumps(genuine)}\n", encoding="utf-8")
    window = net_peek.serve(
        tmp_path, {"session_id": SESSION, "query": "row 2", "steps": 3}, own_label="b"
    )["window"]
    print(shape, window["note"], window["match_count_complete"])
    scope = "whole transcript"
    if shape != "valid":
        scope += "; 1 unrenderable row skipped; count is a lower bound"
    assert window["note"] == f"match count: 1 ({scope}); first match, up to 1 before and 1 after"
    assert (window["match_count"], window["match_count_complete"]) == (1, shape == "valid")
    assert window["match_id"] == genuine["id"]
    assert window["before_cursor"] == (neighbor["id"] if shape == "valid" else genuine["id"])


@pytest.mark.parametrize("shape", ["timestamp", "tool-calls", "peer-sender", "unencodable-sender"])
def test_peer_query_renders_usable_text_despite_bad_metadata(tmp_path: Path, shape: str) -> None:
    path = _journal(tmp_path, rows=1) / "transcript.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    payload = row["payload"]
    if shape == "timestamp":
        row["ts"] = 10**310
        heading = "user"
    elif shape == "tool-calls":
        payload.update(role="assistant", tool_calls=["not-a-tool-call"])
        heading = "assistant"
    else:
        sender = ["not-a-sender"] if shape == "peer-sender" else {"conversation_name": "\ud800"}
        payload.update(
            kind="custom",
            custom_type=PEER_MESSAGE_MESSAGE_TYPE,
            details={"body": "row 1", "sender": sender},
        )
        heading = "peer ← another session"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    window = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row 1"}, own_label="b")[
        "window"
    ]
    assert window["match_count"] == 1, window
    assert window["match_count_complete"] is True
    assert "skipped" not in window["note"]
    assert window["steps"][0]["body"] == "row 1"
    assert window["steps"][0]["heading"] == heading


def test_peer_query_clean_journal_has_a_complete_count(tmp_path: Path) -> None:
    _journal(tmp_path, rows=3)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row"}, own_label="b")
    assert answer["window"]["match_count"] == 3
    assert answer["window"]["match_count_complete"] is True
    assert "skipped" not in answer["window"]["note"]


def test_peer_query_receipt_discloses_a_legacy_owner_without_count(tmp_path: Path) -> None:
    from local_operator.network.cli import _peek_journal_receipt
    from local_operator.session.peek import _peek_search, window_to_wire
    from local_operator.tools.builtin import _sessions_peek_mesh_journal

    directory = _journal(tmp_path)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row"}, own_label="b")
    _, lines = _peek_journal_receipt(answer, SESSION, "b")
    assert "match count: 4 (whole transcript); first match" in "\n".join(lines)
    assert answer["window"]["match_id"] == f"{1:032x}"

    # V1 used the same newest-first reader the local tool still uses today.
    legacy = _peek_search(directory, needle="row", pattern=None, need=5)
    assert not isinstance(legacy, str) and legacy.match_id == f"{4:032x}"
    legacy_window = window_to_wire(legacy)
    del legacy_window["match_count"], legacy_window["match_count_complete"]
    payload, lines = _peek_journal_receipt(dict(answer, window=legacy_window), SESSION, "b")
    text = "\n".join(lines)
    diagnostic = "match count unavailable: the owner may be running an older build"
    assert "row 4" in text
    assert diagnostic in text
    assert "whole transcript" not in text and "first match" not in text
    assert payload["window"]["match_count"] is None
    assert payload["window"]["match_count_complete"] is False

    tool = _sessions_peek_mesh_journal("peek", payload, SESSION, "b", None)
    assert not tool.is_error and tool.text.count(diagnostic) == 1
    assert tool.details is not None, "expected legacy match count details"
    assert tool.details["match_count"] is None and tool.details["match_count_complete"] is False


def test_peer_digest_receipt_discloses_a_legacy_owner(tmp_path: Path) -> None:
    from local_operator.network.cli import _peek_journal_receipt
    from local_operator.tools.builtin import _sessions_peek_mesh_journal

    _journal(tmp_path)
    current = net_peek.serve(tmp_path, {"session_id": SESSION, "digest": True}, own_label="b")
    diagnostic = "digest format unverified: the owner may be running an older build"
    legacy = dict(current, digest=dict(current["digest"]))
    legacy["digest"].pop("fold_version", None)

    for answer, version in ((legacy, None), (current, 1)):
        payload, lines = _peek_journal_receipt(answer, SESSION, "b")
        text = "\n".join(lines)
        assert "digest fold (not the full transcript)" in text
        assert payload["digest"]["fold_version"] == version
        assert text.count(diagnostic) == (1 if version is None else 0)

        tool = _sessions_peek_mesh_journal("peek", payload, SESSION, "b", None)
        assert not tool.is_error
        assert tool.details is not None, "expected digest fold version details"
        assert tool.details["fold_version"] == version
        assert tool.text.count(diagnostic) == (1 if version is None else 0)


def test_peer_digest_uses_only_structural_failures(tmp_path: Path) -> None:
    path = _journal(tmp_path, rows=2) / "transcript.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row, name, body, is_error in (
        (rows[0], "read", "We cannot use the words error and failed here.", False),
        (rows[1], "edit", "Could not write the file.", True),
    ):
        row["payload"].update(
            role="tool", tool_name=name, content=[{"text": body}], is_error=is_error
        )
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    reply = net_peek.serve(tmp_path, {"session_id": SESSION, "digest": True}, own_label="b")
    text = reply["digest"]["text"]
    assert "tools: read, edit" in text
    assert "refusals/errors: edit: Could not write the file." in text
    assert "We cannot" not in text


def test_peer_digest_distinguishes_source_rows_from_folding(tmp_path: Path) -> None:
    _journal(tmp_path, rows=12)
    reply = net_peek.serve(tmp_path, {"session_id": SESSION, "digest": True}, own_label="b")
    digest = reply["digest"]
    assert digest["has_older"] is False
    assert "no older rows" in digest["text"]
    assert "3 earlier turns folded out" in digest["text"]


def test_a_session_with_no_transcript_is_a_named_refusal(tmp_path: Path) -> None:
    (tmp_path / "sessions" / SESSION).mkdir(parents=True)
    with pytest.raises(MeshRefusal) as caught:
        net_peek.serve(tmp_path, {"session_id": SESSION}, own_label="b")
    assert caught.value.code == "no_transcript"


def _fake_server(capabilities: frozenset[str], calls: list[Any]) -> Any:
    def _call(op: str, peer: str, *, timeout: float, **fields: Any) -> dict[str, Any]:
        calls.append((op, peer, timeout, fields))
        return {"mode": "tail", "window": {"steps": []}}

    return SimpleNamespace(
        _resolve_peer=lambda peer: peer,
        _ensure_link=lambda peer: SimpleNamespace(capabilities=capabilities),
        _peer_label=lambda peer: f"device {peer}",
        _local_peer_call=_call,
    )


def test_an_old_peer_is_answered_unsupported_with_the_reason_and_never_asked() -> None:
    """Acceptance: a peer without the capability is NOT sent the op; the
    answer names why so the caller degrades to the tail and says so."""
    calls: list[Any] = []
    handler = net_peek.local_handler(_fake_server(frozenset({"mesh-net-v1"}), calls))
    answer = handler({"peer": "b", "session_id": SESSION, "head": 2})
    assert answer["unsupported"] is True
    assert "device b" in answer["reason"] and wire.SESSION_PEEK_V1 in answer["reason"]
    assert calls == []


def test_a_current_peer_is_asked_with_only_the_named_fields() -> None:
    calls: list[Any] = []
    handler = net_peek.local_handler(_fake_server(frozenset({wire.SESSION_PEEK_V1}), calls))
    handler({"peer": "b", "session_id": SESSION, "query": "x", "regex": True})
    ((op, peer, timeout, fields),) = calls
    assert op == "net_session_peek" and peer == "b"
    assert fields == {"session_id": SESSION, "query": "x", "regex": True}
    # The requester outwaits the owner's deadline by the slow-reply margin.
    assert timeout == net_peek.SESSION_PEEK_DEADLINE_S + relay.SLOW_REPLY_MARGIN_S


@pytest.mark.parametrize(
    ("query", "words"),
    [
        ("a" * 257, "capped at 256"),
        ("(a+)+$", "nest quantifiers"),
        ("(\\w*)*x", "nest quantifiers"),
        ("(ab){2,3}", ""),  # bounded repetition of a plain group: allowed
        ("row \\d+", ""),
    ],
)
def test_the_owner_bounds_a_peer_regex(tmp_path: Path, query: str, words: str) -> None:
    """A peer-supplied regex runs on the owner's CPU, so the length cap and the
    classic catastrophic shape are refused up front (the cheap pre-check; the
    match timeout below is the real bound)."""
    _journal(tmp_path)
    frame = {"session_id": SESSION, "query": query, "regex": True}
    if words:
        with pytest.raises(MeshRefusal, match=words):
            net_peek.serve(tmp_path, frame, own_label="b")
    else:
        net_peek.serve(tmp_path, frame, own_label="b")


def _row(directory: Path, text: str) -> None:
    row = {
        "id": f"{99:032x}",
        "ts": 99,
        "type": "message",
        "payload": {"kind": "message", "role": "user", "content": [{"text": text}]},
    }
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


#: PR #3831 review M1 / QA Q1: every pattern that slipped past the shape
#: heuristic, plus the reviewer's polynomial one. Under ``re`` each of these
#: ran for seconds-to-forever on a row like the one below.
_HEURISTIC_BYPASSES = [
    "((a+))+$",
    "(?:(a+))+$",
    "(a|a)+$",
    "(-|--)+$",
    "(a+){,30}$",
    "\\w*\\w*\\w*\\w*\\w*\\w*!",
    "((-+))+$",
]


def test_a_catastrophic_peer_regex_is_cut_by_the_deadline_and_frees_its_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The MATCH is bounded, not the shape: each bypass returns (a result or the
    named ``regex_timeout`` refusal) inside the slow-lane deadline, and ONE
    worker serves all of them and then an ordinary peek — the slot a pattern
    held is back in the pool, which is what four such peeks used to take from
    every peer."""
    directory = _journal(tmp_path)
    _row(directory, "a" * 40 + "-" * 40 + "!" + "a" * 60)
    monkeypatch.setattr(net_peek, "PEER_REGEX_REPLY_RESERVE_S", 0.4)
    monkeypatch.setattr(net_peek, "_owner_record", lambda session_id: None)
    deadline_s = 1.0

    budget_s = deadline_s - net_peek.PEER_REGEX_REPLY_RESERVE_S

    def _serve(frame: dict[str, Any]) -> tuple[float, str]:
        # ``regex`` bounds PROCESS CPU time (see PEER_REGEX_REPLY_RESERVE_S);
        # this thread's CPU can only be at or under that, so it is a safe upper
        # clock to assert on, and wall time on a loaded CI box stretches.
        cpu = time.thread_time()
        try:
            with relay._slow_deadline(time.monotonic() + deadline_s):
                answer = net_peek.serve(tmp_path, frame, own_label="device-b")
        except MeshRefusal as refusal:
            assert refusal.code == "regex_timeout", refusal.sentence
            assert "ran out of time on device-b" in refusal.sentence
            return time.thread_time() - cpu, refusal.code
        return time.thread_time() - cpu, str(answer["mode"])

    outcomes = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for query in _HEURISTIC_BYPASSES:
            frame = {"session_id": SESSION, "query": query, "regex": True}
            # A worker that never returned fails here (generous for a loaded
            # box), instead of hanging the suite as the ``re`` version would.
            cpu_s, outcome = pool.submit(_serve, frame).result(timeout=30)
            # The budget plus the walk's own row parsing/imports.
            assert cpu_s < budget_s + 0.5, (query, cpu_s)
            outcomes.append(outcome)
        _elapsed, mode = pool.submit(_serve, {"session_id": SESSION, "head": 1}).result(timeout=5)
    assert mode == "head"
    # The discriminating rows really did hit the bound (not just happen to be fast).
    assert outcomes.count("regex_timeout") >= 3, outcomes


class _PeekLink:
    """The parts of a ``PeerLink`` ``_dispatch_slow``/``_run_handler`` read."""

    def __init__(self, device_id: str) -> None:
        self.device_id = device_id
        self.link_id = f"l_{device_id}"
        self.network_id = "n_test"
        self.epoch = 1
        self.sent: list[dict[str, Any]] = []
        self.got = threading.Event()

    def send(self, frame: dict[str, Any]) -> bool:
        self.sent.append(frame)
        self.got.set()
        return True


def _peek_server(root: Path) -> relay.RelayServer:
    return relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )


def test_the_regex_budget_is_capped_well_inside_the_deadline() -> None:
    """QA Q5/Q6: a full slow-lane deadline no longer becomes an ~18 s regex
    budget. The cap holds a 3.5x load stretch (QA r2 measured 62.8 s wall for
    18 s CPU) inside the deadline, so the owner's named refusal comes first."""
    with relay._slow_deadline(time.monotonic() + net_peek.SESSION_PEEK_DEADLINE_S):
        assert net_peek._regex_budget_s() == net_peek.PEER_REGEX_BUDGET_S
    # A frame that queued for a worker gets only what is left, minus the reserve.
    with relay._slow_deadline(time.monotonic() + 3.0):
        assert net_peek._regex_budget_s() <= 3.0 - net_peek.PEER_REGEX_REPLY_RESERVE_S
    assert net_peek.PEER_REGEX_BUDGET_S * 3.5 < (
        net_peek.SESSION_PEEK_DEADLINE_S - net_peek.PEER_REGEX_REPLY_RESERVE_S
    )


def test_a_regex_burst_from_one_device_leaves_the_slow_lane_to_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA Q5: five concurrent bad peeks from ONE device used to take all four
    slow workers, and a borrow/move/sync arriving next queued past its
    deadline. Now the first runs, the other four are refused AT ONCE with the
    named sentence (no slot, no worker), a different slow op from another
    device starts immediately, and once the first finishes the device may
    search again."""
    directory = _journal(tmp_path)
    _row(directory, "a" * 80 + "-" * 80 + "!")
    monkeypatch.setattr(net_peek, "PEER_REGEX_BUDGET_S", 1.5)
    monkeypatch.setattr(net_peek, "_owner_record", lambda session_id: None)
    server = _peek_server(tmp_path)
    monkeypatch.setattr(server, "_own_label", lambda: "device-b")
    peek_handler = net_peek.make_handler(server)
    deadline_s = net_peek.SESSION_PEEK_DEADLINE_S
    member = _PeekLink("device-a")
    bad = {"op": "net_session_peek", "session_id": SESSION, "query": "(a|a)+$", "regex": True}
    release = threading.Event()
    sync_started = threading.Event()

    def held_sync(link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        sync_started.set()
        release.wait(10)
        return {}

    try:
        replies = [
            server._dispatch_slow(  # noqa: SLF001
                member,  # type: ignore[arg-type]
                {**bad, "req": n},
                peek_handler,
                types.Granted(action="net_session_peek"),
                deadline_s,
            )
            for n in range(5)
        ]
        assert replies[0] is None, "the first search is admitted"
        for reply in replies[1:]:
            assert reply is not None and reply["op"] == "error", reply
            assert "search from this device is already running on device-b" in reply["message"]
        # A literal peek from the same device is not limited (scan-bounded only).
        literal = {"op": "net_session_peek", "session_id": SESSION, "query": "row"}
        assert (
            server._dispatch_slow(  # noqa: SLF001
                member,  # type: ignore[arg-type]
                {**literal, "req": 9},
                peek_handler,
                types.Granted(action="net_session_peek"),
                deadline_s,
            )
            is None
        )
        other = _PeekLink("device-c")
        assert (
            server._dispatch_slow(  # noqa: SLF001
                other,  # type: ignore[arg-type]
                {"op": "net_sync", "req": 50},
                held_sync,
                types.Granted(action="net_sync"),
                10.0,
            )
            is None
        )
        # Started while the bad search still holds its worker (budget 1.5 s).
        assert sync_started.wait(1.0), "the other slow op waited behind the regex burst"
        # The first search ends with the OWNER's named refusal, and the slot is
        # given back: the same device may search again.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not any(f.get("req") == 0 for f in member.sent):
            time.sleep(0.05)
        first = next(f for f in member.sent if f.get("req") == 0)
        assert first.get("code") == "regex_timeout", first
        time.sleep(0.1)  # the worker's ``finally`` releases just after it sends
        again = server._dispatch_slow(  # noqa: SLF001
            member,  # type: ignore[arg-type]
            {**bad, "query": "row \\d+", "req": 7},
            peek_handler,
            types.Granted(action="net_session_peek"),
            deadline_s,
        )
        assert again is None
        # Let that search answer so no worker outlives the test.
        while time.monotonic() < deadline and not any(f.get("req") == 7 for f in member.sent):
            time.sleep(0.05)
        assert any(f.get("req") == 7 and f.get("op") != "error" for f in member.sent)
    finally:
        release.set()
        server.stop()


def test_a_timed_out_regex_reaches_the_viewer_as_the_owners_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA Q6: over the real slow lane, at the shipped 20 s deadline, a bad
    pattern is answered with the owner's ``regex_timeout`` sentence — not the
    relay's generic "did not finish within 20 s ... ask for its status". (Before
    the cap the budget was ~18 s, so this waited out the deadline instead.)
    The cap is shrunk only to keep the test quick."""
    directory = _journal(tmp_path)
    _row(directory, "a" * 80 + "-" * 80 + "!")
    monkeypatch.setattr(net_peek, "PEER_REGEX_BUDGET_S", 0.5)
    monkeypatch.setattr(net_peek, "_owner_record", lambda session_id: None)
    server = _peek_server(tmp_path)
    monkeypatch.setattr(server, "_own_label", lambda: "device-b")
    member = _PeekLink("device-a")
    registered = server.slow_op_deadline("net_session_peek")
    assert registered is not None and registered == net_peek.SESSION_PEEK_DEADLINE_S
    deadline_s = registered
    try:
        started = time.monotonic()
        assert (
            server._dispatch_slow(  # noqa: SLF001
                member,  # type: ignore[arg-type]
                {
                    "op": "net_session_peek",
                    "req": 1,
                    "session_id": SESSION,
                    "query": "(a|a)+$",
                    "regex": True,
                },
                net_peek.make_handler(server),
                types.Granted(action="net_session_peek"),
                deadline_s,
            )
            is None
        )
        assert member.got.wait(deadline_s + 5)
        reply = member.sent[0]
        assert reply.get("code") == "regex_timeout", reply
        assert "ran out of time on device-b" in reply["message"]
        assert "did not finish within" not in reply["message"]
        assert time.monotonic() - started < deadline_s
    finally:
        server.stop()


@pytest.mark.parametrize("session_id", ["../outside", "a/b", "a\\b", ".", "..", "/etc"])
def test_the_owner_refuses_a_session_id_with_path_syntax(tmp_path: Path, session_id: str) -> None:
    """PR #3831 review m1: the path is built from a peer's string, so it must be
    one safe component whatever the chokepoint decided — even when it names a
    directory that exists."""
    _journal(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "transcript.jsonl").write_text("SECRET\n", encoding="utf-8")
    with pytest.raises(MeshRefusal) as caught:
        net_peek.serve(tmp_path, {"session_id": session_id}, own_label="b")
    assert caught.value.code == "invalid_request"
    assert "without path syntax" in caught.value.sentence


def test_the_header_prefers_the_live_conversation_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #3831 review m2: parity with the local peek's ``_peek_name`` — a live
    record's ``conversation_name`` first, then the stored title."""
    _journal(tmp_path)
    live = SimpleNamespace(conversation_name="renamed-live")
    monkeypatch.setattr(net_peek, "_owner_record", lambda session_id: live)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "head": 1}, own_label="b")
    assert answer["name"] == "renamed-live"
    monkeypatch.setattr(net_peek, "_owner_record", lambda session_id: None)
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "head": 1}, own_label="b")
    # Not live: the stored title, exactly what the local peek falls back to.
    assert answer["name"] == "row 1"


def _silent_server(calls: list[Any]) -> Any:
    def _call(op: str, peer: str, *, timeout: float, **fields: Any) -> dict[str, Any]:
        calls.append(op)
        raise MeshRefusal("peer_unreachable", f"{peer} stopped answering before it replied")

    return SimpleNamespace(
        _resolve_peer=lambda peer: peer,
        _ensure_link=lambda peer: SimpleNamespace(capabilities=frozenset({wire.SESSION_PEEK_V1})),
        _peer_label=lambda peer: "device-b",
        _local_peer_call=_call,
    )


def test_a_peek_that_outlasts_its_deadline_says_the_owner_ran_out_of_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #3831 QA Q3: silence for the whole budget is the owner's read
    overrunning, worded by the member's NAME — not a raw device id "stopped
    answering", which read as a liveness failure."""
    monkeypatch.setattr(net_peek, "SESSION_PEEK_DEADLINE_S", 0.0)
    handler = net_peek.local_handler(_silent_server([]))
    with pytest.raises(MeshRefusal) as caught:
        handler({"peer": "d_raw", "session_id": SESSION, "head": 1})
    assert caught.value.code == "peer_timeout"
    assert caught.value.sentence.startswith("device-b did not finish this peek within")
    assert "ran out of time" in caught.value.sentence


@pytest.mark.parametrize("shape", [{"head": 1}, {"query": "row", "regex": True}, {"digest": True}])
def test_a_quick_transport_failure_stays_unreachable(shape: dict[str, Any]) -> None:
    """Failing before the deadline is a reachability fact, kept verbatim."""
    handler = net_peek.local_handler(_silent_server([]))
    with pytest.raises(MeshRefusal) as caught:
        handler({"peer": "d_raw", "session_id": SESSION, **shape})
    assert caught.value.code == "peer_unreachable"
    assert caught.value.sentence == "d_raw stopped answering before it replied"


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        # The relay's own sentence reaches the operator unchanged.
        (
            "device-b runs a build without the remote peek (session_peek/1); "
            "update it there to read its journal",
            "device-b runs a build without the remote peek (session_peek/1); "
            "update it there to read its journal",
        ),
        # A machine token from another build is said in words, never printed raw.
        ("connect_failed:ConnectionRefusedError", "it did not answer"),
        # A missing reason still gets this project's fallback sentence.
        ("", "that device cannot serve a journal peek"),
    ],
)
def test_an_unsupported_answers_reason_is_glossed_before_the_cli_prints_it(
    monkeypatch: pytest.MonkeyPatch, reason: str, expected: str
) -> None:
    """PR #3831 CI fix: the peer-supplied ``reason`` goes through
    ``resume.peer_reason_words`` (test_reason_surfaces.py's guard)."""
    from local_operator.network import cli as net_cli

    monkeypatch.setattr(
        net_cli, "_relay_answer", lambda *a, **k: {"unsupported": True, "reason": reason}
    )
    assert net_cli._peek_journal_call("device-b", "s-1", {}) == (None, expected)


# ---------------------------------------------------------------------------
# Large rows never refuse a window (operator, 2026-12-07): clip per row, fit
# the reply by showing fewer steps, and say so.
# ---------------------------------------------------------------------------


def _set_text(path: Path, index: int, text: str, **payload: Any) -> None:
    """Rewrite row ``index`` (1-based) of a ``_journal`` transcript."""
    rows = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[index - 1])
    row["payload"]["content"] = [{"text": text}]
    row["payload"].update(payload)
    rows[index - 1] = json.dumps(row)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_a_newest_row_over_a_mebibyte_is_clipped_and_the_window_still_returns(
    tmp_path: Path,
) -> None:
    """steps=2 with a >1 MiB newest row: two steps, the large one clipped with a
    visible marker, and an ACK far under the reply budget."""
    path = _journal(tmp_path, rows=6) / "transcript.jsonl"
    huge = "HEAD-OF-ROW " + "x" * (1_572_864) + " TAIL-OF-ROW"
    _set_text(path, 6, huge, role="tool", tool_name="bash")
    assert path.stat().st_size > 1 << 20
    frame = {"op": "net_session_peek", "req": 7, "session_id": SESSION, "steps": 2}
    answer = net_peek.serve(tmp_path, frame, own_label="b")
    steps = answer["window"]["steps"]
    assert [s["heading"] for s in steps] == ["user", "bash result"]
    assert steps[0]["body"] == "row 5"
    body = steps[1]["body"]
    assert body.startswith("HEAD-OF-ROW") and body.endswith("TAIL-OF-ROW"), body[:80]
    assert f"[… {len(huge) - 600} chars elided …]" in body
    assert len(body) < 700
    assert "Steps shown" not in answer["window"]["note"]
    assert len(wire.encode_peer_payload(wire.peer_ack(7, answer))) < 8_000
    print(body.replace("x" * 300, "x…x"))


def test_a_capped_window_shows_the_newest_steps_that_fit_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """200 rows, steps=50 (the ceiling) under a reply budget that cannot carry
    50: the newest K that fit, an honest "K of 50" line, and a cursor that
    continues exactly where the shown window stops (no skipped rows)."""
    monkeypatch.setenv("LOP_LANG", "en")
    path = _journal(tmp_path, rows=200) / "transcript.jsonl"
    for i in [*range(1, 61), *range(150, 201)]:
        _set_text(path, i, f"row {i} " + "y" * 500)
    frame = {"op": "net_session_peek", "req": 9, "session_id": SESSION, "steps": 50}
    full = net_peek.serve(tmp_path, frame, own_label="b")
    assert len(full["window"]["steps"]) == 50
    budget = 12_000
    monkeypatch.setattr(net_peek, "SESSION_PEEK_REPLY_BUDGET_BYTES", budget)
    answer = net_peek.serve(tmp_path, frame, own_label="b")
    window = answer["window"]
    shown = len(window["steps"])
    assert 10 <= shown < 50, shown
    assert len(wire.encode_peer_payload(wire.peer_ack(9, answer))) <= budget
    assert window["steps"][-1]["body"].startswith("row 200 ")
    assert window["steps"][0]["body"].startswith(f"row {201 - shown} ")
    assert [s["index"] for s in window["steps"]] == list(range(1, shown + 1))
    assert window["note"] == (
        f"Steps shown: {shown} of 50 requested. The rest did not fit the peek reply "
        "limit (12,000 bytes)."
    )
    # The caller's request is echoed as sent, not as the owner re-read it.
    assert answer["request"] == {"steps": 50}
    # The cursor names the oldest SHOWN row, so the next page starts right there.
    assert window["before_cursor"] == f"{201 - shown:032x}" and window["has_older"] is True
    page = net_peek.serve(
        tmp_path,
        {"session_id": SESSION, "before_id": window["before_cursor"]},
        own_label="b",
    )
    assert page["window"]["steps"][-1]["body"].startswith(f"row {200 - shown}")
    print(window["note"])

    # A HEAD window spends its budget from the start instead: the opening
    # steps, the cursor for what follows, and the same honest line.
    head_frame = {"op": "net_session_peek", "req": 9, "session_id": SESSION, "head": 50}
    head = net_peek.serve(tmp_path, head_frame, own_label="b")["window"]
    first = len(head["steps"])
    assert 10 <= first < 50
    assert head["steps"][0]["body"].startswith("row 1 ")
    assert head["steps"][-1]["body"].startswith(f"row {first} ")
    assert head["after_cursor"] == f"{first:032x}" and head["has_newer"] is True
    assert head["note"].startswith(f"Steps shown: {first} of 50 requested.")


def test_a_count_over_the_ceiling_is_still_a_validation_refusal(tmp_path: Path) -> None:
    """``PEEK_MAX_STEPS`` (50) is the request rule, unchanged: steps=150 is a
    named refusal before any read, never a silently capped window."""
    _journal(tmp_path, rows=200)
    with pytest.raises(MeshRefusal) as caught:
        net_peek.serve(tmp_path, {"session_id": SESSION, "steps": 150}, own_label="b")
    assert caught.value.code == "invalid_request"
    assert "`steps=150` is too many for one peek (max 50)" in caught.value.sentence


def test_the_reply_budget_sits_well_under_both_frame_limits() -> None:
    """The ACK budget must stay below the link record ceiling AND the relay's
    loopback line bound that carries the answer to the CLI, with margin for
    the envelope around it."""
    from local_operator.network import dial

    limit = min(wire.MAX_RECORD_BYTES, dial.MAX_SESSION_FRAME_BYTES)
    assert net_peek.SESSION_PEEK_REPLY_BUDGET_BYTES * 4 <= limit


def test_the_peer_digest_carries_each_turns_closing_text_and_last_result(
    tmp_path: Path,
) -> None:
    """Not tool names only: per turn, the last assistant TEXT line and the first
    line of the last tool result, each folded to one clipped line — and never
    the assistant's call arguments."""
    path = _journal(tmp_path, rows=6) / "transcript.jsonl"
    _set_text(
        path,
        2,
        "Looking at the failing test first.",
        role="assistant",
        tool_calls=[{"name": "bash", "arguments": {"command": "SECRET-ARG pytest"}}],
    )
    _set_text(path, 3, "\n  3 passed in 0.4s\nmore output", role="tool", tool_name="bash")
    # The CLOSING line, not the opening heading (review round 1, F3).
    _set_text(path, 4, "## Summary\n- changed a.py\nVerdict: shipped\n\n", role="assistant")
    _set_text(path, 6, "r" * 400 + "\nsecond", role="tool", tool_name="read")
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "digest": True}, own_label="b")
    lines = answer["digest"]["text"].splitlines()
    turn1 = next(line for line in lines if line.startswith("turn 1:"))
    assert "assistant: Verdict: shipped;" in turn1, turn1
    assert "Summary" not in turn1 and "changed a.py" not in turn1
    assert "last result: bash · 3 passed in 0.4s" in turn1, turn1
    assert "tools: bash, bash" not in turn1 and "tools: bash" in turn1
    assert "SECRET-ARG" not in answer["digest"]["text"]
    turn2 = next(line for line in lines if line.startswith("turn 2:"))
    # A long first line is clipped to one gist line with an ellipsis.
    assert "last result: read · " + "r" * 119 + "…" in turn2, turn2
    assert "second" not in turn2
    assert all(len(line) <= 900 for line in lines) and len(lines) <= 10
    print("\n".join(lines))


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("## Summary\n- changed a.py\nVerdict: shipped", "Verdict: shipped"),
        ("Verdict: shipped\n\n### Next steps\n", "Verdict: shipped"),
        ("# Only a heading\n\n", "# Only a heading"),
        ("#hashtag is prose, not a heading", "#hashtag is prose, not a heading"),
    ],
)
def test_the_digest_assistant_gist_is_the_messages_last_prose_line(
    tmp_path: Path, text: str, said: str
) -> None:
    """Review round 1, F3: a report opens with a heading and closes with its
    verdict, so the gist is the last non-empty line that is not a markdown
    heading — and a message of headings only still says something."""
    path = _journal(tmp_path, rows=2) / "transcript.jsonl"
    _set_text(path, 2, text, role="assistant")
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "digest": True}, own_label="b")
    turn = next(
        line for line in answer["digest"]["text"].splitlines() if line.startswith("turn 1:")
    )
    assert f"assistant: {said}" in turn, turn


def test_a_window_the_estimate_says_cannot_fit_still_measures_one_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review round 1, F4: the estimate charges whole steps against a
    conservative envelope and can say 0 while one real step still fits. One
    re-read is measured before refusing."""
    monkeypatch.setenv("LOP_LANG", "en")
    frame = {"op": "net_session_peek", "req": 3, "session_id": SESSION}
    step = {"index": 1, "kind": "user", "heading": "user", "body": "small"}
    first = {"mode": "tail", "window": {"steps": [step, dict(step, index=2)], "note": ""}}
    asked: list[int] = []

    def reread(cap: int) -> dict[str, Any]:
        asked.append(cap)
        return {"mode": "tail", "window": {"steps": [step][:cap], "note": ""}}

    # An envelope the estimate believes is over budget on its own.
    inflated = net_peek.SESSION_PEEK_REPLY_BUDGET_BYTES * 2
    fitted = net_peek._fit_window(  # noqa: SLF001
        frame, first, inflated, requested=2, reread=reread
    )
    assert asked == [1], asked
    assert fitted is not None and len(fitted["window"]["steps"]) == 1, fitted
    assert "Steps shown: 1 of 2 requested." in fitted["window"]["note"]


def test_a_trimmed_window_counts_only_rows_that_exist_as_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, I2: ``steps=50`` of a 12-row session that had to trim
    withheld at most 12 rows, so the line says "of 12", not "of 50"."""
    monkeypatch.setenv("LOP_LANG", "en")
    path = _journal(tmp_path, rows=12) / "transcript.jsonl"
    for i in range(1, 13):
        _set_text(path, i, f"row {i} " + "y" * 500)
    monkeypatch.setattr(net_peek, "SESSION_PEEK_REPLY_BUDGET_BYTES", 4_000)
    frame = {"op": "net_session_peek", "req": 4, "session_id": SESSION, "steps": 50}
    window = net_peek.serve(tmp_path, frame, own_label="b")["window"]
    shown = len(window["steps"])
    assert 1 <= shown < 12, shown
    assert window["note"].startswith(f"Steps shown: {shown} of 12 requested."), window["note"]


# ---------------------------------------------------------------------------
# Continuing a bounded remote search older (#5064 review F3/F2): each call
# scans one budget ending at the cursor the previous call returned.
# ---------------------------------------------------------------------------


def _walk(root: Path, query: str, *, limit: int = 100, **extra: Any) -> list[dict[str, Any]]:
    """Follow ``next_scan_before`` until a hit or the start; every window."""
    windows: list[dict[str, Any]] = []
    frame: dict[str, Any] = {"session_id": SESSION, "query": query, **extra}
    for _ in range(limit):
        window = net_peek.serve(root, frame, own_label="b")["window"]
        windows.append(window)
        if window["match_id"] or not window.get("next_scan_before"):
            return windows
        frame = {**frame, "scan_before": window["next_scan_before"]}
    raise AssertionError("the walk never reached the start")


def test_a_needle_in_the_oldest_rows_is_reached_by_following_the_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On #5064's head a needle only in the OLDEST rows was an honest miss with
    no route but ``head``/``before_id``. The miss now carries a cursor; the
    same query with it scans the next budget back, until the start."""
    from local_operator.session import peek

    directory = _journal(tmp_path, rows=60)
    path = directory / "transcript.jsonl"
    _set_text(path, 2, "needle-old 2")  # +5 bytes: rows 1-10 still fit one budget
    lines = path.read_bytes().splitlines(keepends=True)
    size = path.stat().st_size
    budget = sum(map(len, lines[-10:])) + 7  # ~10 rows per call, edges cut a row
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", budget)

    windows = _walk(tmp_path, "needle-old")
    first, last = windows[0], windows[-1]
    assert first["miss"] and first["has_older"] is True
    cursor = first["next_scan_before"]
    assert f"scan_before={cursor}" in first["miss"]
    # Six calls for 60 rows at ~10 rows each: one budget per call, no rescans.
    assert len(windows) == 6
    assert last["match_id"] == f"{2:032x}" and last["match_count"] == 1
    assert [step["body"] for step in last["steps"]][:2] == ["row 1", "needle-old 2"]
    assert last["scan_start"] == 0 and last["next_scan_before"] is None
    assert last["has_older"] is False
    # The spans tile the file from EOF down to 0, each ending where the last began.
    assert windows[0]["scan_end"] == size
    for newer, older in zip(windows, windows[1:]):
        assert older["scan_end"] == newer["scan_start"] > 0
        assert older["scan_end"] - older["scan_start"] <= budget


@pytest.mark.parametrize("cut", [0, 1, 40, -1])
def test_continued_windows_neither_skip_nor_double_count_a_boundary_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: int
) -> None:
    """Every row matches ``row``: summed over the walk the count must be the
    row count exactly, wherever the budget's edge falls inside a row."""
    from local_operator.session import peek

    directory = _journal(tmp_path, rows=37)
    lines = (directory / "transcript.jsonl").read_bytes().splitlines(keepends=True)
    row = len(lines[-1])
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", 4 * row + (cut if cut >= 0 else row - 1))
    # A count-only walk: drive every window with a query that matches each row.
    total = 0
    frame: dict[str, Any] = {"session_id": SESSION, "query": "row "}
    seen: list[tuple[int, int]] = []
    while True:
        window = net_peek.serve(tmp_path, frame, own_label="b")["window"]
        total += window["match_count"]
        seen.append((window["scan_start"], window["scan_end"]))
        if not window["next_scan_before"]:
            break
        frame = {**frame, "scan_before": window["next_scan_before"]}
    assert total == 37
    assert seen[-1][0] == 0 and len(seen) >= 37 // 5
    assert all(a[0] == b[1] for a, b in zip(seen, seen[1:]))


@pytest.mark.parametrize(
    ("scan_before", "words"),
    [
        (5, "must be text"),
        ("", "cursor"),
        ("abc", "cursor"),
        ("-5:000000000000", "cursor"),
        ("12:XYZ", "cursor"),
        ("99999999:000000000000", "past the end"),
    ],
)
def test_a_malformed_or_out_of_range_cursor_is_refused(
    tmp_path: Path, scan_before: Any, words: str
) -> None:
    _journal(tmp_path)
    frame = {"session_id": SESSION, "query": "row", "scan_before": scan_before}
    with pytest.raises(MeshRefusal, match=words) as caught:
        net_peek.serve(tmp_path, frame, own_label="b")
    assert caught.value.code == "invalid_request"


@pytest.mark.parametrize("shape", [{"head": 2}, {"digest": True}, {}])
def test_a_cursor_without_a_query_is_refused(tmp_path: Path, shape: dict[str, Any]) -> None:
    _journal(tmp_path)
    frame = {"session_id": SESSION, "scan_before": "10:000000000000", **shape}
    with pytest.raises(MeshRefusal, match="needs `query`"):
        net_peek.serve(tmp_path, frame, own_label="b")


@pytest.mark.parametrize("change", ["shrunk", "rewritten", "appended"])
def test_a_cursor_from_before_a_rewrite_or_shrink_is_refused_not_misread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """Compaction can replace the journal (``compact_file``): a byte offset
    taken before that names other rows after it. The cursor anchors the row it
    points at, so a changed file is refused; plain appends keep it valid."""
    from local_operator.session import peek

    directory = _journal(tmp_path, rows=20)
    path = directory / "transcript.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", sum(map(len, lines[-5:])))
    first = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "absent"}, own_label="b")
    cursor = first["window"]["next_scan_before"]
    assert cursor
    if change == "shrunk":
        path.write_bytes(b"".join(lines[:3]))
    elif change == "rewritten":
        # Same rows shifted by exactly one row's length: the offset still
        # lands on a row start, so only the anchor tag can tell.
        path.write_bytes(lines[-1] + b"".join(lines))
    else:
        _row(directory, "appended after the first call")
    frame = {"session_id": SESSION, "query": "absent", "scan_before": cursor}
    if change == "appended":
        again = net_peek.serve(tmp_path, frame, own_label="b")["window"]
        assert again["scan_end"] == first["window"]["scan_start"]
        return
    with pytest.raises(MeshRefusal, match="changed since") as caught:
        net_peek.serve(tmp_path, frame, own_label="b")
    assert "without `scan_before`" in caught.value.sentence


def test_an_owner_without_the_cursor_capability_is_never_asked_to_continue() -> None:
    """An OLD owner ignores unknown fields and would silently answer the
    newest window again; the viewer's relay refuses instead of asking."""
    calls: list[Any] = []
    handler = net_peek.local_handler(_fake_server(frozenset({wire.SESSION_PEEK_V1}), calls))
    frame = {"peer": "b", "session_id": SESSION, "query": "x", "scan_before": "10:0123456789ab"}
    with pytest.raises(MeshRefusal, match="too old to continue") as caught:
        handler(frame)
    assert caught.value.code == "peer_too_old" and calls == []
    # Without a cursor the same owner is asked exactly as before.
    handler({"peer": "b", "session_id": SESSION, "query": "x"})
    assert len(calls) == 1
    # A current owner receives the cursor.
    calls.clear()
    caps = frozenset({wire.SESSION_PEEK_V1, wire.SESSION_PEEK_SCAN_BEFORE_V1})
    net_peek.local_handler(_fake_server(caps, calls))(frame)
    assert calls[0][3]["scan_before"] == "10:0123456789ab"


def test_a_reply_that_ignored_the_cursor_is_refused_by_the_coordinator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relay too old to forward the field drops it, and the owner answers the
    newest window: the CLI spots a span that does not end at the cursor."""
    from local_operator.network import cli as net_cli

    stale = {"mode": "search", "window": {"steps": [], "miss": "no match", "scan_end": 900}}
    monkeypatch.setattr(net_cli, "_relay_answer", lambda *a, **k: stale)
    with pytest.raises(MeshRefusal, match="too old to continue") as caught:
        net_cli._peek_journal_call(
            "device-b", "s-1", {"query": "x", "scan_before": "10:0123456789ab"}
        )
    assert caught.value.code == "peer_too_old"
    # Not continuing: the same reply is an ordinary answer.
    answer, reason = net_cli._peek_journal_call("device-b", "s-1", {"query": "x"})
    assert answer == stale and reason == ""


def test_an_over_budget_newest_row_is_searched_and_the_walk_moves_past_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#5064 review F2: one newest row larger than the budget read "newest 0 of
    N bytes" — nothing searched, and nothing to continue from. That row is now
    read whole (said so) and the cursor steps to the rows before it."""
    from local_operator.session import peek

    path = _journal(tmp_path, rows=3) / "transcript.jsonl"
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", 4096)
    _set_text(path, 3, "big " + "y" * 20_000 + " needle-in-big")
    lines = path.read_bytes().splitlines(keepends=True)
    size = path.stat().st_size

    hit = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "needle-in-big"}, own_label="b")
    window = hit["window"]
    assert window["match_id"] == f"{3:032x}" and window["match_count"] == 1
    assert window["scanned_bytes"] == len(lines[-1]) and "newest 0 of" not in window["note"]
    assert f"{len(lines[-1]):,}-byte row" in window["note"] and "read whole" in window["note"]
    assert (window["scan_start"], window["scan_end"]) == (size - len(lines[-1]), size)

    miss = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row 1"}, own_label="b")
    window = miss["window"]
    assert window["match_count"] == 0 and "newest 0 of" not in window["miss"]
    assert window["next_scan_before"]
    older = net_peek.serve(
        tmp_path,
        {"session_id": SESSION, "query": "row 1", "scan_before": window["next_scan_before"]},
        own_label="b",
    )["window"]
    assert older["match_id"] == f"{1:032x}" and older["scan_start"] == 0
    assert older["has_newer"] is True  # the big row follows the scanned span


def test_the_cursor_reaches_the_coordinator_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI JSON keeps ``next_scan_before``; the tool's details echo it and its
    text names the route."""
    from local_operator.network.cli import _peek_journal_receipt
    from local_operator.session import peek
    from local_operator.tools.builtin import _sessions_peek_mesh_journal

    directory = _journal(tmp_path, rows=30)
    lines = (directory / "transcript.jsonl").read_bytes().splitlines(keepends=True)
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", sum(map(len, lines[-4:])))
    answer = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "absent"}, own_label="b")
    cursor = answer["window"]["next_scan_before"]
    payload, rendered = _peek_journal_receipt(answer, SESSION, "b")
    assert payload["window"]["next_scan_before"] == cursor
    assert f"scan_before={cursor}" in "\n".join(rendered)
    tool = _sessions_peek_mesh_journal("peek", payload, SESSION, "b", None)
    assert tool.details is not None and tool.details["next_scan_before"] == cursor
    assert f"scan_before={cursor}" in tool.text
    # A hit inside a bounded window names the route too (older matches may exist).
    hit = net_peek.serve(tmp_path, {"session_id": SESSION, "query": "row 29"}, own_label="b")
    assert f"scan_before={hit['window']['next_scan_before']}" in hit["window"]["note"]


def test_a_cursor_survives_archiving_between_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Archiving keeps the plain bytes (``transcript_for_read`` materialises
    them), so a cursor taken before compression continues after it."""
    from local_operator.session import compression, peek

    directory = _journal(tmp_path, rows=30)
    _set_text(directory / "transcript.jsonl", 3, "needle-archived 3")
    lines = (directory / "transcript.jsonl").read_bytes().splitlines(keepends=True)
    monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", sum(map(len, lines[-20:])))
    frame = {"session_id": SESSION, "query": "needle-archived"}
    first = net_peek.serve(tmp_path, frame, own_label="b")["window"]
    assert first["miss"] and first["next_scan_before"]
    assert compression.compress_session(directory, codec="gzip").status == "compressed"
    assert not (directory / "transcript.jsonl").exists()
    frame["scan_before"] = first["next_scan_before"]
    older = net_peek.serve(tmp_path, frame, own_label="b")["window"]
    assert older["match_id"] == f"{3:032x}" and older["scan_end"] == first["scan_start"]
