"""The ``/import`` full-page mode: gating, real service flow and i18n."""

from __future__ import annotations

import base64
import json
import re
import shutil
from pathlib import Path

import pytest
from rich.cells import cell_len
from rich.text import Text

from local_operator.harness_import import store
from local_operator.harness_import.jobs import JOBS
from local_operator.i18n import catalogues, resolve
from local_operator.i18n.keys import wire_harness_import_detail
from local_operator.i18n.messages import render
from local_operator.i18n.text import active_locale, set_active_locale
from local_operator.paths import config_dir
from local_operator.slash_commands import SLASH_COMMANDS, slash_command_for
from local_operator.tui.app import OperatorApp
from local_operator.tui.i18n_status import strip_display_controls
from local_operator.tui.widgets.harness_import_view import HarnessImportView
from tests.unit.tui.test_app_pilot import FakeSession, _factory
from tests.unit.tui.waiting import settle

FIXTURES = Path(__file__).resolve().parents[1] / "harness_import" / "fixtures"


def _plain(static) -> str:
    content = static.content
    assert isinstance(content, Text)
    return content.plain


def _seed_omp() -> Path:
    root = Path.home() / ".omp" / "agent"
    root.mkdir(parents=True)
    shutil.copytree(FIXTURES / "omp" / "sessions", root / "sessions")
    return root


async def _open_import(pilot) -> HarnessImportView:
    app = pilot.app
    app._run_slash_command("/import")
    await pilot.pause()
    view = app.query_one(HarnessImportView)
    await settle(
        pilot,
        lambda: view._state == "sources",
        what="harness-import view reached _state == 'sources'",
        workers=("harness-import",),
    )
    await pilot.pause()
    return view


async def _open_omp(pilot) -> HarnessImportView:
    view = await _open_import(pilot)
    for _ in range(len(view._sources)):
        if view._sources[view._source_index].source == "omp":
            break
        await pilot.press("down")
    await pilot.press("enter")
    # ``_state`` flips to "sessions" before the list's layout lands, so a test
    # acting on the page (End, scroll offsets) must also wait for the loading
    # worker to finish and the refresh after it.
    await settle(
        pilot,
        lambda: view._state == "sessions",
        what="the omp session list opened",
        workers=("harness-import",),
    )
    return view


@pytest.mark.asyncio
async def test_import_command_opens_the_page_and_esc_restores_the_conversation() -> None:
    _seed_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        editor = app._editor()
        editor.load_text("half-typed prompt")
        await pilot.pause()
        view = await _open_import(pilot)
        assert app.screen.has_class("settings")
        assert not app._transcript_view().display
        assert "omp" in _plain(view._body_text)
        assert "1 session" in _plain(view._body_text)
        await pilot.press("escape")
        await pilot.pause()
        assert not app.screen.has_class("settings")
        assert app._transcript_view().display
        assert app._editor().text == "half-typed prompt"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locale", "grouped"),
    [("fr", "1\u202f234\u202f567"), ("ru", "1\u00a0234\u00a0567"), ("ur", "1,234,567")],
)
async def test_chatgpt_preview_fits_localized_details_without_splitting_digits(
    monkeypatch, locale, grouped
) -> None:
    root = config_dir() / "imports" / "inbox" / "chatgpt"
    root.mkdir(parents=True)
    shutil.copyfile(
        FIXTURES / "chatgpt" / "conversations-000.json", root / "conversations-000.json"
    )
    wide_name = "conversations-" + "1234567890" * 8 + ".json"
    (root / wide_name).write_text("[", encoding="utf-8")
    limit = 1_234_567
    limited_name = "conversations-001.json"
    with (root / limited_name).open("wb") as handle:
        handle.truncate(limit + 1)
    monkeypatch.setattr(store, "MAX_SOURCE_BYTES", limit)
    monkeypatch.setattr(resolve, "shipped_locales", lambda: ("en", locale))
    monkeypatch.setenv("LOP_LANG", locale)
    before = active_locale()
    try:
        set_active_locale(locale)
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=(60, 28)) as pilot:
            await pilot.pause()
            app._run_slash_command("/import preview chatgpt all")
            await pilot.pause()
            view = app.query_one(HarnessImportView)
            await settle(
                pilot,
                lambda: view._state == "preview",
                what="ChatGPT preview with details",
                workers=("harness-import",),
            )
            await pilot.pause()
            plain = _plain(view._body_text)
            assert view._line_width() <= 54
            assert grouped in plain
            assert wide_name in "".join(strip_display_controls(plain).split())
            rendered = [row.text for row in app.screen._compositor.render_strips()]
            if locale == "ur":
                assert "· \u2067" in plain and f"\u2066{limited_name}\u2069" in plain
                assert any("\u2067" in row for row in rendered)
                for line in [*plain.splitlines(), *rendered]:
                    depth = 0
                    for char in line:
                        depth += int(char in "\u2066\u2067") - int(char == "\u2069")
                        assert depth >= 0, repr(line)
                    assert depth == 0, repr(line)
            else:
                assert grouped in "\n".join(rendered)
            assert not list((config_dir() / "sessions").glob("*/transcript.jsonl"))
    finally:
        set_active_locale(before)


@pytest.mark.asyncio
@pytest.mark.parametrize(("locale", "size"), [("en", (100, 30)), ("es", (60, 24))])
async def test_chatgpt_empty_inventory_shows_localized_cause_without_import(
    monkeypatch, locale, size
) -> None:
    root = config_dir() / "imports" / "inbox" / "chatgpt"
    root.mkdir(parents=True)
    name = "conversations-001.json"
    (root / name).write_text('[{"title":"PRIVATE PARSER CONTEXT"', encoding="utf-8")
    locale_before = active_locale()
    jobs_before = set(JOBS.jobs)
    monkeypatch.setenv("LOP_LANG", locale)
    message = wire_harness_import_detail.chatgpt_archive_unreadable(file=name)
    expected = render(message.code, message.params, locale=locale)
    if locale != "en":
        assert expected != render(message.code, message.params, locale="en")
    try:
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            set_active_locale(locale)
            app._run_slash_command("/import run chatgpt all")
            await pilot.pause()
            view = app.query_one(HarnessImportView)
            await settle(
                pilot,
                lambda: view._state == "empty",
                what="ChatGPT empty inventory with the cause",
                workers=("harness-import",),
            )
            await pilot.pause()
            plain = _plain(view._body_text)
            rendered = "\n".join(row.text for row in app.screen._compositor.render_strips())
            assert expected in plain and expected in rendered
            assert "PRIVATE PARSER CONTEXT" not in rendered and str(root) not in rendered
            assert not view._hint_enter.display and view._hint_esc.display
            assert view._request is None and view._preview is None and not view._selected
            await pilot.press("space", "a", "enter", "enter")
            assert view._state == "empty" and set(JOBS.jobs) == jobs_before
            assert not list((config_dir() / "sessions").glob("*/transcript.jsonl"))
    finally:
        set_active_locale(locale_before)


@pytest.mark.asyncio
async def test_grokbot_report_keeps_every_selected_window_reachable() -> None:
    root = config_dir() / "imports" / "inbox" / "grokbot"
    root.mkdir(parents=True)
    # Three replayable snapshots (one gap), a future version, an invalid role
    # and a history-only window. Duplicate titles make identity essential.
    for index in range(6):
        key = (
            "sand.client.slice.account.grok%7Cuser_synthetic.transcript.replicas."
            f"aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee{index}"
        )
        name = base64.b32encode(key.encode()).decode().rstrip("=").lower() + ".blob"
        row = {
            "id": "m",
            "kind": "notice" if index == 5 else "message",
            "timestampMs": 1_700_000_000_000 + index,
            "seq": 41 if index == 2 else 1,
            "content": "Same title",
            "role": "bad" if index == 4 else "user",
        }
        doc = {"schemaVersion": 2 if index == 3 else 1, "value": {"entries": [row]}}
        (root / name).write_text(json.dumps(doc), encoding="utf-8")
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._run_slash_command("/import preview grokbot all")
        await pilot.pause()
        view = app.query_one(HarnessImportView)
        await settle(
            pilot,
            lambda: view._state == "preview",
            what="Grok Bot preview",
            workers=("harness-import",),
        )
        picker = view._sessions_rich().plain
        assert len(view._sessions) == 6
        assert "unsupported format" in picker and "could not be read" in picker
        assert "No chat messages" in picker and "index only" not in picker
        await pilot.press("escape", "a", "space", "enter")
        await settle(pilot, lambda: view._state == "preview", what="History-only window")
        inert = " ".join(_plain(view._body_text).split())
        assert "No conversation will be created" in inert and "Nothing will be imported" in inert
        assert "source index" not in inert and "Enter imports" not in inert
        await pilot.press("escape", "a", "enter")
        await settle(pilot, lambda: view._state == "preview", what="All Grok Bot windows")
        for state in ("preview", "result"):
            if state == "result":
                await pilot.press("enter")
                await settle(pilot, lambda: view._state == "result", what="Grok Bot result")
            await pilot.pause()
            body = " ".join(_plain(view._body_text).split())
            assert body.count("may not include older messages") == 1
            assert "source index" not in body and "index only" not in body
            assert body.count("Messages for replay: 1") == 3
            for session in view._sessions:
                handle = session.source_id[:8]
                assert handle in picker and session.source_id not in picker + body
                if session.availability == "full":
                    assert f"{handle}: Messages for replay: 1" in body
                else:
                    assert body.count(f"{handle}: {session.warnings[0]}") == 1
            gap = next(s for s in view._sessions if s.updated_ts == 1_700_000_000.002)
            assert f"{gap.source_id[:8]}: This snapshot has gaps" in body
            assert view._body.max_scroll_y > 0
            await pilot.press("end")
            assert view._body.scroll_offset.y == view._body.max_scroll_y
            await pilot.press("home")
            assert view._body.scroll_offset.y == 0
        assert view._job.result.messages == 3
        assert sum(bool(row.target_session_id) for row in view._job.result.sessions) == 3


@pytest.mark.asyncio
async def test_sessions_require_selection_preview_and_confirmation() -> None:
    _seed_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = await _open_omp(pilot)
        # No selection: Enter is refused, not a silent import.
        await pilot.press("enter")
        await settle(
            pilot,
            lambda: view._state == "empty",
            what="harness-import view reached _state == 'empty'",
            workers=("harness-import",),
        )
        assert "Select at least one session" in _plain(view._body_text)
        await pilot.press("escape")
        await settle(
            pilot,
            lambda: view._state == "sessions",
            what="harness-import view reached _state == 'sessions'",
        )
        await pilot.press("space")
        await pilot.press("enter")
        await settle(
            pilot,
            lambda: view._state == "preview",
            what="harness-import view reached _state == 'preview'",
            workers=("harness-import",),
        )
        assert "Nothing has been imported" in _plain(view._body_text)
        await pilot.press("enter")
        await settle(
            pilot,
            lambda: view._state in ("progress", "result"),
            what="harness-import view reached _state in ('progress', 'result')",
        )
        await settle(
            pilot,
            lambda: view._state == "result",
            what="harness-import view reached _state == 'result'",
        )
        result_text = _plain(view._body_text)
        assert "Result" in result_text
        assert "imported" in result_text
        assert "→" in result_text
        assert (Path.home() / ".local-operator" / "sessions").is_dir()


@pytest.mark.asyncio
async def test_import_status_and_cancel_use_the_shared_job_registry() -> None:
    _seed_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = await _open_omp(pilot)
        await pilot.press("space")
        await pilot.press("enter")
        await settle(
            pilot,
            lambda: view._state == "preview",
            what="harness-import view reached _state == 'preview'",
            workers=("harness-import",),
        )
        await pilot.press("enter")
        # The fixture is tiny, so the import can finish before the next pause.
        # Cancel only if the page is still in flight; either way it must settle
        # through the shared registry rather than crash.
        await settle(
            pilot,
            lambda: view._state in ("progress", "result"),
            what="harness-import view reached _state in ('progress', 'result')",
        )
        if view._state == "progress":
            await pilot.press("c")
        await settle(
            pilot,
            lambda: view._state == "result",
            what="harness-import view reached _state == 'result'",
        )
        assert view._job is not None


def test_import_has_a_slash_alias_and_i18n_copy() -> None:
    import_command = slash_command_for("/import")
    migrate_command = slash_command_for("/migrate")
    assert import_command is not None and import_command.name == "import"
    assert migrate_command is not None and migrate_command.name == "import"
    entry = next(command for command in SLASH_COMMANDS if command.name == "import")
    assert entry.aliases == ("migrate",)
    assert entry.description
    messages = catalogues.load_catalogue("en", "tui.import")
    assert "tui.import.title" in messages
    assert "tui.import.hint_preview" in messages
    assert "tui.import.review_instructions" in messages


@pytest.mark.asyncio
async def test_import_subcommands_parse_into_a_launch() -> None:
    _seed_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._run_slash_command("/import preview omp")
        await pilot.pause()
        view = app.query_one(HarnessImportView)
        assert view.launch.action == "preview"
        assert view.launch.source == "omp"
        app._close_import_view()
        await pilot.pause()
        app._run_slash_command("/import run omp all")
        await pilot.pause()
        view = app.query_one(HarnessImportView)
        assert view.launch.action == "run"
        assert view.launch.all is True
        assert view.launch.session_id == ""
        app._close_import_view()
        await pilot.pause()
        app._run_slash_command("/import nonsense")
        await pilot.pause()
        assert not app.query(HarnessImportView)


@pytest.mark.asyncio
async def test_cancel_in_the_queued_window_ends_cancelled_with_no_rows() -> None:
    _seed_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = await _open_omp(pilot)
        await pilot.press("space")
        await pilot.press("enter")
        await settle(
            pilot,
            lambda: view._state == "preview",
            what="harness-import view reached _state == 'preview'",
            workers=("harness-import",),
        )
        # ``_start`` schedules the service task; cancel before the event loop
        # gives it a turn, which is the queued window a route/tool cancel must
        # preserve.
        view._start()
        view._cancel()
        await settle(
            pilot,
            lambda: view._state == "result",
            what="harness-import view reached _state == 'result'",
        )
        assert view._job is not None
        assert view._job.progress.state == "cancelled"
        assert view._job.result is not None
        assert view._job.result.state == "cancelled"
        assert view._job.result.messages == 0


@pytest.mark.asyncio
async def test_status_without_a_job_is_an_explicit_error(monkeypatch) -> None:
    monkeypatch.setattr(JOBS, "latest", lambda **kwargs: None)
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._run_slash_command("/import status")
        await pilot.pause()
        view = app.query_one(HarnessImportView)
        await settle(
            pilot,
            lambda: view._state == "error",
            what="harness-import view reached _state == 'error'",
        )
        assert "No import job found" in _plain(view._body_text)


def test_import_is_frontend_local() -> None:
    """The page reads source stores and writes config on THIS machine."""
    from local_operator.session.frontend_state import _FRONTEND_LOCAL_SLASHES

    assert "import" in _FRONTEND_LOCAL_SLASHES


def test_result_paints_instruction_and_memory_review_paths() -> None:
    """Both review artifacts are user-visible when the core reports them."""
    from types import SimpleNamespace

    from local_operator.harness_import.types import ImportProgress, ImportResult

    view = HarnessImportView()
    result = ImportResult(
        job_id="job",
        state="done",
        instruction_review_path="/tmp/config/imports/instructions/omp.md",
        memory_review_path="/tmp/config/imports/memory-omp.json",
    )
    view._job = SimpleNamespace(
        result=result,
        progress=ImportProgress(job_id="job", state="done"),
        job_id="job",
    )
    view._state = "result"
    body = view._body_rich().plain
    assert "Instructions saved for review at" in body
    assert "/tmp/config/imports/instructions/omp.md" in body
    assert "Untethered memory saved for review at" in body
    assert "/tmp/config/imports/memory-omp.json" in body


def _seed_many_omp(count: int = 12) -> None:
    source = FIXTURES / "omp" / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    root = Path.home() / ".omp" / "agent" / "sessions" / "--many--"
    root.mkdir(parents=True)
    for index in range(count):
        copy = [dict(record) for record in records]
        copy[0]["title"] = f"Synthetic omp session {index:02d}"
        copy[1]["id"] = f"omp-synthetic-{index:02d}"
        with (root / f"omp-synthetic-{index:02d}.jsonl").open("w", encoding="utf-8") as handle:
            for record in copy:
                handle.write(json.dumps(record) + "\n")


def _seed_long_title() -> None:
    path = Path.home() / ".omp" / "agent" / "sessions" / "--long--" / "omp-long.jsonl"
    path.parent.mkdir(parents=True)
    records = [
        json.loads(line)
        for line in (FIXTURES / "omp" / "sessions" / "--tmp--" / "omp-synthetic.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    records[0]["title"] = "A very long synthetic title " * 8
    records[1]["id"] = "omp-long"
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


@pytest.mark.asyncio
async def test_cancel_command_reattaches_and_arms_the_poll(monkeypatch) -> None:
    """Q-1: a fresh `/import cancel` page must leave Importing and show cancelled."""
    from local_operator.harness_import.service import HarnessImportService

    original = HarnessImportService._import_one

    def slow_import(self, *args, **kwargs):
        # Hold the job until the REAL cancel signal, not a 0.6s head start:
        # under load the close/reopen can take longer and truthfully show done.
        assert self._cancel.wait(5), "the reattached page never requested cancellation"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(HarnessImportService, "_import_one", slow_import)
    _seed_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = await _open_omp(pilot)
        await pilot.press("space")
        await pilot.press("enter")
        await settle(
            pilot,
            lambda: view._state == "preview",
            what="harness-import view reached _state == 'preview'",
            workers=("harness-import",),
        )
        await pilot.press("enter")
        await settle(
            pilot,
            lambda: view._state == "progress",
            what="harness-import view reached _state == 'progress'",
        )
        app._close_import_view()
        await pilot.pause()
        app._run_slash_command("/import cancel")
        await pilot.pause()
        view = app.query_one(HarnessImportView)
        await settle(
            pilot,
            lambda: view._state == "result",
            what="harness-import view reached _state == 'result'",
        )
        assert view._job is not None
        assert view._job.progress.state == "cancelled"
        assert "cancelled" in _plain(view._body_text)
        assert "Nothing running" not in _plain(view._body_text)


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [41, 1203])
async def test_end_and_arrow_show_the_full_last_row(count) -> None:
    _seed_many_omp(count)
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = await _open_omp(pilot)
        view.action_jump(1)
        await pilot.pause()
        index = count - 1
        assert view._session_index == index
        offsets = [2 + (1 if row.cwd else 0) for row in view._sessions]
        top = view._body_leading_lines() + sum(offsets[:index])
        y = view._body.scroll_offset.y
        height = view._body.size.height
        assert top + offsets[index] <= y + height
        view.action_move(1)  # clamped at the last row
        await pilot.pause()
        assert view._session_index == index


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(100, 30), (80, 24), (60, 20)])
async def test_long_titles_are_one_clipped_line_at_every_width(size) -> None:
    _seed_long_title()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        view = await _open_omp(pilot)
        await pilot.pause()
        body = _plain(view._body_text)
        lines = body.splitlines()
        title_lines = [line for line in lines if "long synthetic title" in line or "…" in line]
        assert len(title_lines) >= 1
        assert all(cell_len(line) <= view._line_width() for line in lines)
        # The fixture's timestamp crosses a UTC date boundary; assert the
        # rendered date SHAPE rather than one timezone's calendar date (Q-8).
        assert any(
            "…" in line and re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", line)
            for line in title_lines
        )
        assert view._pane.display is (size[0] >= 100)


@pytest.mark.asyncio
async def test_source_and_session_rows_are_clickable() -> None:
    from types import SimpleNamespace

    _seed_many_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = await _open_import(pilot)
        body = view._body
        leading = view._body_leading_lines()

        def click_line(line: int) -> None:
            view.on_click(
                SimpleNamespace(
                    button=1,
                    screen_x=body.region.x + 2,
                    screen_y=body.region.y + line - body.scroll_offset.y,
                    stop=lambda: None,
                )
            )

        # Every source card, including the last one, opens its own source.
        for index, source in enumerate(("claude", "codex", "omp")):
            click_line(leading + index * 2)
            await pilot.pause()
            await settle(
                pilot,
                lambda: view._state in ("sessions", "empty"),
                what=f"harness-import view opened the {source} source",
                workers=("harness-import",),
            )
            assert view._source == source
            if source != "omp":
                await pilot.press("escape")
                await settle(
                    pilot,
                    lambda: view._state == "sources",
                    what="harness-import view reached _state == 'sources'",
                )

        # Session title, meta and cwd lines all resolve to their own row.
        for line, expected in ((leading, 0), (leading + 4, 1), (leading + 5, 1)):
            click_line(line)
            await pilot.pause()
            assert view._session_index == expected


def test_selection_count_is_outside_the_body_and_a_toggles_both_ways() -> None:
    from types import SimpleNamespace

    view = HarnessImportView()
    view._state = "sessions"
    view._sessions = [
        SimpleNamespace(source_id="a", cwd=""),
        SimpleNamespace(source_id="b", cwd=""),
    ]
    view._selected = {"a"}
    assert "1 selected" in view._detail_text()
    view._paint = lambda: None  # type: ignore[method-assign]
    view.action_all()
    assert view._selected == {"a", "b"}
    view.action_all()
    assert view._selected == set()


def test_enum_values_are_mapped_to_user_copy() -> None:
    from types import SimpleNamespace

    from local_operator.tui.widgets.harness_import_view import (
        _availability_label,
        _outcome_label,
        _state_label,
    )

    assert _availability_label(SimpleNamespace(availability="metadata_only")) == "index only"
    assert _outcome_label("skipped_already_imported") == "already imported"
    assert "skipped_already_imported" not in _outcome_label("skipped_already_imported")
    assert _state_label("cancelled") == "cancelled"


def test_status_paints_request_rows_and_result_warning_messages() -> None:
    from types import SimpleNamespace

    from local_operator.harness_import.types import (
        ImportProgress,
        ImportRequest,
        ImportResult,
        ImportWarning,
    )

    view = HarnessImportView()
    request = ImportRequest(sources=["omp"], session_ids={"omp": ["s1", "s2"]})
    view._job = SimpleNamespace(
        job_id="job",
        request=request,
        progress=ImportProgress(
            job_id="job",
            state="running",
            phase="session",
            completed=1,
            total=2,
            session_id="s2",
            results=[{"source_id": "s1", "outcome": "imported", "messages": 3}],
        ),
        result=None,
    )
    view._state = "progress"
    body = view._body_rich().plain
    assert "s1" in body and "s2" in body
    assert "imported" in body
    assert "pending" not in body.lower() or "s2" in body

    result = ImportResult(
        job_id="job",
        state="done",
        warnings=[ImportWarning(source="omp", session_id="s", code="test", message="a warning")],
        sessions=[],
    )
    view._job.result = result
    view._state = "result"
    assert "a warning" in view._body_rich().plain


def test_cancel_while_loading_is_a_noop() -> None:
    view = HarnessImportView()
    view._state = "loading"
    view.action_cancel()
    assert view._state == "loading"


def test_preview_paints_memory_counts() -> None:
    from types import SimpleNamespace

    from local_operator.harness_import.types import ImportRequest

    view = HarnessImportView()
    view._request = ImportRequest(sources=["omp"], session_ids={"omp": ["s"]})
    view._preview = SimpleNamespace(
        total_sessions=1,
        total_messages=8,
        total_compactions=1,
        total_memory_records=2,
        projected_memory_tokens=1234,
        projected_global_tokens=12,
        warnings=[],
    )
    view._selected = {"s"}
    view._state = "preview"
    body = view._body_rich().plain
    assert "2 memory records" in body
    assert "1,234 tokens" in body


def test_preview_warning_total_and_wrapped_tail() -> None:
    from types import SimpleNamespace

    from local_operator.harness_import.types import ImportRequest

    view = HarnessImportView()
    view._request = ImportRequest(sources=["omp"], session_ids={"omp": ["s"]})
    view._selected = {"s"}
    view._preview = SimpleNamespace(
        total_sessions=1,
        total_messages=8,
        total_compactions=1,
        total_memory_records=0,
        projected_memory_tokens=0,
        projected_global_tokens=0,
        warnings=[
            SimpleNamespace(message=f"warning {index} with an actionable tail")
            for index in range(10)
        ],
    )
    view._state = "preview"
    body = view._body_rich().plain
    assert "10 warnings" in body
    assert "warning 0 with an actionable tail" in body
    assert "warning 3" in body
    assert "warning 4" not in body


def test_one_failure_is_rendered_and_counted_once() -> None:
    from types import SimpleNamespace

    from local_operator.harness_import.types import (
        ImportProgress,
        ImportRequest,
        ImportResult,
        ImportWarning,
        SessionResult,
    )

    view = HarnessImportView()
    request = ImportRequest(sources=["omp"], session_ids={"omp": ["s1"]})
    result = ImportResult(
        job_id="job",
        state="failed",
        warnings=[
            ImportWarning(
                source="omp",
                session_id="s1",
                code="import_failed",
                message="OSError: source disappeared",
            )
        ],
        sessions=[
            SessionResult(
                source="omp",
                source_id="s1",
                outcome="failed",
                warnings=["OSError: source disappeared"],
            )
        ],
    )
    view._job = SimpleNamespace(
        result=result,
        progress=ImportProgress(job_id="job", state="failed"),
        job_id="job",
        request=request,
    )
    view._state = "result"
    body = view._body_rich().plain
    assert body.count("OSError: source disappeared") == 1
    assert "1 warning" in body
    assert "2 warnings" not in body


def test_result_row_is_two_lines_and_keeps_outcome_and_count() -> None:
    view = HarnessImportView()
    row = {
        "source_id": "omp-synthetic-with-a-long-identifier",
        "target_session_id": "e0bb9751a4e6",
        "outcome": "skipped_already_imported",
        "messages": 7,
    }
    lines = view._result_row(row).splitlines()
    assert len(lines) == 2
    assert "already imported" in lines[1]
    assert "7 messages" in lines[1]
    assert "…" not in lines[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("size,visible", [((80, 24), True), ((60, 20), False)])
async def test_move_hint_uses_the_width_budget(size, visible) -> None:
    _seed_omp()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        view = await _open_omp(pilot)
        await pilot.pause()
        assert view._hint_move.display is visible
