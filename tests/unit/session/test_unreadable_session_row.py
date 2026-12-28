"""One unreadable session costs its own row, never the whole listing.

Code+QA review of #5072 (comment 7584080599), reproduced on the base: a single
crafted, deeply nested JSON file (200,000 nested ``[``) in ONE session's
``title.json`` or ``origin.json`` made ``json`` raise ``RecursionError`` —
not the ``ValueError`` every sidecar reader caught. With 50 healthy sessions
beside it:

* ``sessions`` ``list`` said "no sessions to list" (``info.collect`` wrapped
  the whole candidate build in ``except Exception: return []``);
* ``RelayServer.local_session_rows()`` served zero rows;
* ``list query=`` and ``info`` on the bad id raised ``RecursionError``; ``info``
  on a HEALTHY id claimed it was "past the newest-first window".

A nested transcript LINE crashed ``list query=`` the same way, through the
search digest.

Two layers are pinned here, on every surface (the ``sessions`` tool, the real
``lop sessions --all`` entry and the relay): the shared tolerant parse
(``resume.load_json_tolerant``) makes the crafted file unreadable-like-any-
other, so the bad row LISTS under its fallback name; and a row whose own reads
still raise (simulated by a ``session_name`` that raises) is SKIPPED and, where
the surface has a note, NAMED, while every healthy row stays.

ISOLATION: ``HOME`` and ``LOCAL_OPERATOR_CONFIG_DIR`` point into ``tmp_path``;
every id is synthetic and no registry record exists, so every row is stored.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator import resume
from local_operator.harness.types import ToolContext
from local_operator.network import relay
from local_operator.resume import (
    ATTACHMENT_SIDECAR_NAME,
    GOAL_SIDECAR_NAME,
    ORIGIN_NAME,
    TITLE_SIDECAR_NAME,
    SessionAttachmentUnreadable,
    load_json_tolerant,
    read_goal_record,
    read_session_attachment_evidence,
    write_session_title,
)
from local_operator.tools.builtin import execute_sessions

NESTED = "[" * 200_000
#: Every per-session sidecar a listing reads, nested. ``temporary.json`` is read
#: INSIDE the store-wide scan and ``mesh.json`` per row by ``session_rows`` and
#: the relay (round-1 review MAJOR-1); the run records are the exit/run pair
#: ``_stored_line`` reads (MINOR-1: the row lists with an unknown stop).
#: ``created_at.json`` is read for every candidate by the catalogue's ranking.
SIDECARS = [
    TITLE_SIDECAR_NAME,
    ORIGIN_NAME,
    "temporary.json",
    "mesh.json",
    "created_at.json",
    "runtime-exit.json",
    "runtime-run.json",
]
HEALTHY = [f"5e55{i:08x}" for i in range(50)]
BAD = "bad0bad0bad0"
CALLER = "ca11e4000001"


@pytest.fixture(autouse=True)
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    home.mkdir()
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(store))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name, raising=False)
    # Every relay listing below must be built, not served from the 2 s cache.
    monkeypatch.setattr(relay, "CATALOG_CACHE_S", 0)
    # The warn-once memo is process-wide; each case starts from an empty one.
    from local_operator.session import deep_search, unreadable_rows

    monkeypatch.setattr(unreadable_rows, "_WARNED", set())
    resume._SEARCH_NAMES.clear()
    try:
        yield store
    finally:
        # ``search_store`` schedules ``deep_search``'s background SQLite indexer;
        # drain it before pytest tears down ``tmp_path`` so no thread/fd lingers.
        deep_search.drain()
        resume._SEARCH_NAMES.clear()


def _session(root: Path, session_id: str, name: str) -> Path:
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True)
    (directory / "created_at.json").write_text("1700000000.0", encoding="utf-8")
    (directory / "transcript.jsonl").write_text(
        '{"id":"e1","ts":1,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[{"text":"find the needle"}]}}\n',
        encoding="utf-8",
    )
    write_session_title(directory, name, user_set=False, past_names=[])
    return directory


def _store(root: Path, bad: str | None) -> Path:
    """50 healthy sessions plus ``BAD``, whose ``bad`` file is the nested document."""
    for index, session_id in enumerate(HEALTHY):
        _session(root, session_id, f"healthy {index}")
    directory = _session(root, BAD, "bad one")
    if bad == "transcript":
        with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(NESTED + "\n")
    elif bad is not None:
        (directory / bad).write_text(NESTED, encoding="utf-8")
    return directory


def _raise_for_bad(monkeypatch: pytest.MonkeyPatch) -> None:
    """A per-row reader that still raises for ``BAD`` — the backstop's case."""
    # ``search_store_index`` binds ``_ORIG_SESSION_NAME = resume.session_name`` at
    # import time and only calls ``resume.session_name`` in ``_build_record`` when
    # it differs from that sentinel. ``list query=`` imports it lazily inside the
    # FTS search: if that import happens AFTER the patch below (standalone run or
    # a CI shard where this is the first query test), the sentinel captures our
    # own wrapper, the ``is not`` check is False, and the reader never calls the
    # patch. Importing first pins the sentinel to the real function.
    from local_operator.session import search_store_index  # noqa: F401

    real = resume.session_name

    def session_name(session_dir: Path, *args: Any, **kwargs: Any) -> str:
        if Path(session_dir).name == BAD:
            raise RecursionError("maximum recursion depth exceeded while decoding")
        return real(session_dir, *args, **kwargs)

    monkeypatch.setattr(resume, "session_name", session_name)


def _context(root: Path) -> ToolContext:
    return ToolContext(
        cwd=str(root),
        session_id=CALLER,
        subagent_launcher=lambda *args, **kwargs: "job-x",
        may_delegate=True,
    )


async def _tool(root: Path, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    result = await execute_sessions("t", params, None, None, _context(root))
    assert not result.is_error, result.text
    return result.text, result.details or {}


async def _list(root: Path, **extra: Any) -> tuple[str, dict[str, Any]]:
    params = {"op": "list", "include_stored": True, "scope": "local", "limit": 100, **extra}
    return await _tool(root, params)


def _listed_ids(text: str) -> set[str]:
    return {
        line.split("session ", 1)[1].split(",", 1)[0]
        for line in text.splitlines()
        if line.startswith("- [") and "session " in line
    }


def _cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    """The REAL ``lop`` entry point, in process, on the isolated store."""
    from local_operator import cli

    saved = sys.argv
    sys.argv = ["lop", *argv]
    try:
        code = cli.main()
    finally:
        sys.argv = saved
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _cli_skip_note(ids: list[str]) -> str:
    """The CLI's keyed stderr note, rendered in English (the isolated config's language)."""
    from local_operator.i18n.keys import cli_sessions_list
    from local_operator.i18n.messages import render

    message = cli_sessions_list.skipped_unreadable(count=len(ids), ids=", ".join(ids))
    return render(message.code, dict(message.params), locale="en")


def _relay_ids(root: Path) -> set[str]:
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    return {str(row["session_id"]) for row in server.local_session_rows()}


# -- the tolerant reader: the crafted row LISTS -------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", SIDECARS)
async def test_tool_list_keeps_every_row_beside_a_nested_sidecar(root: Path, bad: str) -> None:
    _store(root, bad)
    text, details = await _list(root)
    assert _listed_ids(text) == {*HEALTHY, BAD}, text
    assert details["count"] == 51
    assert "skipped" not in details and "unreadable" not in text


@pytest.mark.asyncio
async def test_tool_list_query_survives_a_nested_transcript_line(root: Path) -> None:
    _store(root, "transcript")
    text, details = await _tool(
        root, {"op": "list", "query": "needle", "scope": "local", "limit": 100}
    )
    assert set(HEALTHY) <= _listed_ids(text), text
    assert BAD in _listed_ids(text), "the readable first line still matches"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", SIDECARS)
async def test_tool_list_query_survives_a_nested_sidecar(root: Path, bad: str) -> None:
    _store(root, bad)
    text, _ = await _tool(root, {"op": "list", "query": "needle", "scope": "local", "limit": 100})
    assert _listed_ids(text) == {*HEALTHY, BAD}, text


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", SIDECARS)
async def test_tool_info_answers_for_healthy_and_bad_ids(root: Path, bad: str) -> None:
    _store(root, bad)
    healthy, _ = await _tool(root, {"op": "info", "session": HEALTHY[1]})
    # Listed, so the row-backed body: never the false "past the window".
    assert healthy.startswith('"healthy 1" — stored, session ' + HEALTHY[1]), healthy
    crafted, details = await _tool(root, {"op": "info", "session": BAD})
    assert BAD in crafted and details.get("session_id") == BAD
    # Tolerant readers, so the crafted row is LISTED, not skipped.
    assert "could not be read" not in crafted, crafted


@pytest.mark.parametrize("bad", SIDECARS)
@pytest.mark.parametrize("as_json", [True, False])
def test_cli_sessions_all_keeps_every_row_beside_a_nested_sidecar(
    root: Path, capsys: pytest.CaptureFixture[str], bad: str, as_json: bool
) -> None:
    _store(root, bad)
    argv = ["sessions", "--all", "--limit", "100"] + (["--json"] if as_json else [])
    code, out, err = _cli(argv, capsys)
    assert code == 0, err
    if as_json:
        assert {row["session_id"] for row in json.loads(out)} == {*HEALTHY, BAD}
    else:
        assert sum(1 for line in out.splitlines() if line.startswith("stored")) == 51, out
    assert "skipped" not in err


@pytest.mark.parametrize("bad", SIDECARS)
def test_relay_keeps_every_row_beside_a_nested_sidecar(root: Path, bad: str) -> None:
    _store(root, bad)
    assert _relay_ids(root) == {*HEALTHY, BAD}


# -- the backstop: a row whose own read still raises is SKIPPED and NAMED -----


@pytest.mark.asyncio
async def test_tool_list_skips_and_names_a_row_that_still_raises(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(root, None)
    _raise_for_bad(monkeypatch)
    text, details = await _list(root)
    assert _listed_ids(text) == set(HEALTHY), text
    assert f"skipped 1 unreadable session: {BAD}" in text.splitlines(), text
    assert details["skipped"] == [BAD]
    assert f"skipped 1 unreadable session: {BAD}" in details["notes"]
    assert details["count"] == 50


@pytest.mark.asyncio
async def test_a_live_session_is_not_reported_as_a_skipped_stored_row(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live row comes from the registry record, so the stored half's skip is moot."""
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    _store(root, None)
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=BAD,
            conversation_name="bad one",
            cwd=str(root),
            model_label="test/mock",
            control_port=1,
            control_key="k" * 32,
            started=True,
        ),
        root,
    )
    _raise_for_bad(monkeypatch)
    text, details = await _list(root)
    assert _listed_ids(text) == {*HEALTHY, BAD}, text
    assert "skipped" not in details and "unreadable" not in text


@pytest.mark.asyncio
async def test_tool_info_names_a_skipped_row_as_unreadable(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(root, None)
    # ``session_name`` itself raises (review round 1, MINOR-3): the listing
    # skips the row AND the disk-only info body reads the same name, so both
    # must survive it and info must not call the row "past the window".
    _raise_for_bad(monkeypatch)
    text, details = await _tool(root, {"op": "info", "session": BAD})
    assert details["listed"] is False
    assert "skipped by the listing because one of its files could not be read" in text, text
    assert "past the newest-first window" not in text


def test_cli_sessions_all_skips_and_names_a_row_that_still_raises(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(root, None)
    _raise_for_bad(monkeypatch)
    code, out, err = _cli(["sessions", "--all", "--json", "--limit", "100"], capsys)
    assert code == 0
    # stdout is still exactly the ``--json`` document; the note is on stderr.
    assert {row["session_id"] for row in json.loads(out)} == set(HEALTHY)
    assert _cli_skip_note([BAD]) in err.splitlines(), err


def test_cli_table_skips_and_names_a_row_that_still_raises(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(root, None)
    _raise_for_bad(monkeypatch)
    code, out, err = _cli(["sessions", "--all", "--limit", "100"], capsys)
    assert code == 0
    assert "no lop sessions" not in out
    assert sum(1 for line in out.splitlines() if line.startswith("stored")) == 50, out
    assert _cli_skip_note([BAD]) in err.splitlines(), err


def test_relay_keeps_every_healthy_row_when_one_name_read_still_raises(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The catalogue declines to hydrate the bad row instead of failing the store.

    ``catalog._hydrate``'s standing contract is that a row it cannot hydrate
    keeps the scan's own name rather than disappearing, so the relay lists the
    bad row UNNAMED beside every healthy one (base: zero rows).
    """
    _store(root, None)
    _raise_for_bad(monkeypatch)
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    rows = {str(row["session_id"]): row for row in server.local_session_rows()}
    assert set(rows) == {*HEALTHY, BAD}
    assert rows[HEALTHY[7]]["conversation_name"] == "healthy 7"
    assert rows[BAD]["conversation_name"] != "bad one"


def test_relay_skips_a_row_whose_own_decoration_raises(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The relay's per-row reads (binding, avatar, stamp) are guarded per row too."""
    _store(root, None)
    real = relay.RelayServer._row_binding

    def binding(self: relay.RelayServer, session_id: str) -> Any:
        if session_id == BAD:
            raise RecursionError("maximum recursion depth exceeded while decoding")
        return real(self, session_id)

    monkeypatch.setattr(relay.RelayServer, "_row_binding", binding)
    assert _relay_ids(root) == set(HEALTHY)


# -- the shared reader itself, and the readers converted to it ----------------


def test_load_json_tolerant_treats_nesting_like_any_invalid_document() -> None:
    assert load_json_tolerant(NESTED) is None
    assert load_json_tolerant('{"a": [1') is None
    assert load_json_tolerant('{"a": 1}') == {"a": 1}


def test_strict_attachment_reader_still_refuses_with_the_cause_chained(root: Path) -> None:
    directory = _session(root, BAD, "bad one")
    (directory / ATTACHMENT_SIDECAR_NAME).write_text(NESTED, encoding="utf-8")
    with pytest.raises(SessionAttachmentUnreadable) as caught:
        read_session_attachment_evidence(directory)
    assert isinstance(caught.value.__cause__, RecursionError)


def test_nested_goal_and_origin_markers_are_no_record(root: Path) -> None:
    directory = _session(root, BAD, "bad one")
    (directory / GOAL_SIDECAR_NAME).write_text(NESTED, encoding="utf-8")
    assert read_goal_record(directory) is None
    (directory / ORIGIN_NAME).write_text(NESTED, encoding="utf-8")
    assert resume.session_origin(directory) == ""
    assert resume.workstream_opened_by(directory) is None
    assert resume.wears_inherited_title(directory) is False


def test_nested_title_row_in_a_transcript_is_skipped() -> None:
    # The title-row scan's substring gate passes a crafted line that names the
    # title type, so the parse itself must be tolerant.
    line = NESTED + resume._TITLE_CUSTOM_TYPE
    assert resume._titles_in_lines([line]) == []


def test_nested_caches_cost_a_rebuild_not_the_listing(root: Path) -> None:
    from local_operator.session import search_index

    cache = root / "cache.json"
    cache.write_text(NESTED, encoding="utf-8")
    assert search_index._load(cache) == {}
    assert resume._load_origin_cache_file(cache) is None
    assert resume._read_search_names(cache) is None


# -- store-wide files: the archive index and the live registry ----------------


def _nested_archive_index(root: Path) -> Path:
    from local_operator.session.archived import ARCHIVED_FILE

    path = root / ARCHIVED_FILE
    path.write_text(NESTED, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_tool_list_survives_a_nested_archive_index(root: Path) -> None:
    """The index is read INSIDE the store-wide walk, so it once emptied the listing."""
    _store(root, None)
    _nested_archive_index(root)
    text, details = await _list(root)
    assert _listed_ids(text) == {*HEALTHY, BAD}, text
    assert details["count"] == 51


def test_cli_sessions_all_survives_a_nested_archive_index(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(root, None)
    _nested_archive_index(root)
    code, out, _err = _cli(["sessions", "--all", "--json", "--limit", "100"], capsys)
    assert code == 0
    assert {row["session_id"] for row in json.loads(out)} == {*HEALTHY, BAD}


def test_relay_survives_a_nested_archive_index(root: Path) -> None:
    _store(root, None)
    _nested_archive_index(root)
    assert _relay_ids(root) == {*HEALTHY, BAD}


def test_a_nested_archive_index_is_warned_about_once_per_file_state(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from local_operator.session.archived import read_archived

    _session(root, BAD, "bad one")
    path = _nested_archive_index(root)
    with caplog.at_level("WARNING", logger="local_operator.session.archived"):
        assert read_archived(root) == []
        assert read_archived(root) == []
    warned = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warned) == 1, warned
    assert str(path) in warned[0].getMessage()


def _publish(root: Path, session_id: str) -> None:
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=session_id,
            conversation_name="live one",
            cwd=str(root),
            model_label="test/mock",
            control_port=1,
            control_key="k" * 32,
            started=True,
        ),
        root,
    )


def _nested_registry_record(root: Path) -> Path:
    """A crafted record file beside the real ones in the live registry namespace."""
    from local_operator.session.runtime import registry

    path = registry.run_dir(root) / "99999999.json"
    path.write_text(NESTED, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_a_nested_registry_record_costs_only_itself_in_the_tool(root: Path) -> None:
    """``registry._scan_dir`` parses each record under its own ``except Exception``."""
    _store(root, None)
    _publish(root, BAD)
    _nested_registry_record(root)
    text, details = await _list(root)
    assert _listed_ids(text) == {*HEALTHY, BAD}, text
    assert _line_state(text, BAD) == "live"


def test_a_nested_registry_record_costs_only_itself_in_the_cli(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(root, None)
    _publish(root, BAD)
    _nested_registry_record(root)
    code, out, _err = _cli(["sessions", "--all", "--json", "--limit", "100"], capsys)
    assert code == 0
    rows = {row["session_id"]: row for row in json.loads(out)}
    assert set(rows) == {*HEALTHY, BAD}
    assert rows[BAD]["state"] == "live"


def test_a_nested_registry_record_costs_only_itself_in_the_relay(root: Path) -> None:
    _store(root, None)
    _publish(root, BAD)
    _nested_registry_record(root)
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    rows = {str(row["session_id"]): row for row in server.local_session_rows()}
    assert set(rows) == {*HEALTHY, BAD}
    assert rows[BAD]["state"] == "live"


def _line_state(text: str, session_id: str) -> str:
    line = next(line for line in text.splitlines() if f"session {session_id}" in line)
    return line.split("[", 1)[1].split("]", 1)[0]


def test_the_cli_note_is_keyed_with_english_plural_forms() -> None:
    """One and many render through the catalogue's ICU plural arms, ids literal."""
    assert _cli_skip_note([BAD]) == f"skipped 1 unreadable session: {BAD}"
    assert (
        _cli_skip_note([BAD, HEALTHY[0]]) == f"skipped 2 unreadable sessions: {BAD}, {HEALTHY[0]}"
    )


# -- round-1 remediation: query, the catalogue's warn-once, the archive level --


@pytest.mark.asyncio
async def test_tool_list_query_skips_and_names_a_row_that_still_raises(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, MINOR-3: ``list query=`` used to raise for the whole store."""
    _store(root, None)
    _raise_for_bad(monkeypatch)
    text, details = await _tool(
        root, {"op": "list", "query": "needle", "scope": "local", "limit": 100}
    )
    assert _listed_ids(text) == set(HEALTHY), text
    assert f"skipped 1 unreadable session: {BAD}" in text.splitlines(), text
    assert details["skipped"] == [BAD]


def test_the_catalogue_warns_once_per_row_and_exception_type(
    root: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Review round 1, MINOR-2: a row that keeps raising re-logged on every poll."""
    from local_operator.session.catalog import load_catalog

    _store(root, None)
    _raise_for_bad(monkeypatch)
    with caplog.at_level("DEBUG", logger="local_operator.session.catalog"):
        for _ in range(3):
            ids = {entry.row.id for entry in load_catalog(root)}
            assert ids == {*HEALTHY, BAD}
    about_bad = [record for record in caplog.records if BAD in record.getMessage()]
    warnings = [record for record in about_bad if record.levelname == "WARNING"]
    assert len(warnings) == 1, [record.getMessage() for record in about_bad]
    assert warnings[0].exc_info is not None, "the first occurrence keeps its traceback"
    assert len(about_bad) == 3, "repeats are still recorded, at DEBUG"


def test_ordinary_invalid_archive_json_stays_at_debug(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Review round 1, NIT-2: only the nested case WARNS; invalid JSON is DEBUG as before."""
    from local_operator.session.archived import ARCHIVED_FILE, read_archived

    _session(root, BAD, "bad one")
    (root / ARCHIVED_FILE).write_text('["bad0bad0bad0"', encoding="utf-8")
    with caplog.at_level("DEBUG", logger="local_operator.session.archived"):
        assert read_archived(root) == []
    levels = [record.levelname for record in caplog.records]
    assert "WARNING" not in levels and "DEBUG" in levels, levels


@pytest.mark.parametrize("record", ["runtime-exit.json", "runtime-run.json"])
def test_a_nested_run_record_lists_the_row_with_an_unknown_stop(root: Path, record: str) -> None:
    """Review round 1, MINOR-1: the row LISTS (stop unknown) instead of being skipped."""
    from local_operator.info.collect import session_rows

    _store(root, record)
    skipped: list[str] = []
    rows = {
        row["session_id"]: row
        for row in session_rows(root, include_stored=True, stored_limit=100, skipped=skipped)
    }
    assert set(rows) == {*HEALTHY, BAD} and skipped == []
    assert rows[BAD]["stop_reason"] in ("", None)


@pytest.mark.asyncio
async def test_tool_list_query_survives_a_nested_search_names_cache(root: Path) -> None:
    """A deeply nested ``session_search_names.v1.json`` costs a rebuild, never the search."""
    _store(root, None)
    names_cache = root / "cache" / "session_search_names.v1.json"
    names_cache.parent.mkdir(parents=True, exist_ok=True)
    names_cache.write_text(NESTED, encoding="utf-8")
    resume._SEARCH_NAMES.clear()

    text, details = await _tool(
        root, {"op": "list", "query": "needle", "scope": "local", "limit": 100}
    )
    assert _listed_ids(text) == {*HEALTHY, BAD}, text
    assert "skipped" not in details
    rebuilt = json.loads(names_cache.read_text(encoding="utf-8"))
    assert isinstance(rebuilt, dict) and BAD in rebuilt and HEALTHY[0] in rebuilt


@pytest.mark.asyncio
async def test_tool_list_query_skips_bad_row_even_with_warm_search_names_cache(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row raising AFTER the warm ``_search_display_name`` hit is still skipped and uncached."""
    _store(root, None)
    bad_dir = root / "sessions" / BAD
    resume.mark_session_origin(bad_dir, resume.ORIGIN_FORK, forked_at=1.0)
    # Warm ``session_search_names.v1.json`` while every row is readable.
    warm_text, _ = await _tool(
        root, {"op": "list", "query": "needle", "scope": "local", "limit": 100}
    )
    assert _listed_ids(warm_text) == {*HEALTHY, BAD}

    real = resume.wears_inherited_title

    def raising_fork_check(session_dir: Path) -> bool:
        if Path(session_dir).name == BAD:
            raise RecursionError("maximum recursion depth exceeded while decoding")
        return real(session_dir)

    monkeypatch.setattr(resume, "wears_inherited_title", raising_fork_check)
    text, details = await _tool(
        root, {"op": "list", "query": "needle", "scope": "local", "limit": 100}
    )
    assert _listed_ids(text) == set(HEALTHY), text
    assert f"skipped 1 unreadable session: {BAD}" in text.splitlines(), text
    assert details["skipped"] == [BAD]
    names_cache = json.loads(
        (root / "cache" / "session_search_names.v1.json").read_text(encoding="utf-8")
    )
    assert BAD not in names_cache and HEALTHY[0] in names_cache
