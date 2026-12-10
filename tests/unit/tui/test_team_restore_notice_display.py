"""The two owner notices opt in to bidi paint; their semantic text does not."""

from __future__ import annotations

import pytest
from rich.cells import cell_len
from textual.app import App
from textual.geometry import Offset
from textual.selection import Selection

from local_operator.i18n import messages, text
from local_operator.i18n.keys import session_attachment as copy
from local_operator.i18n.messages import Msg, render_record
from local_operator.notification_claims import TEAM_NOT_ATTACHED_STORAGE_PREFIX
from local_operator.notifications.store import TITLE_MAX, excerpt
from local_operator.tui import notifications_render
from local_operator.tui.i18n_status import strip_display_controls
from local_operator.tui.team_restore_notice import resume_display_rows
from local_operator.tui.widgets.notifications_view import _InboxText

_LRI, _RLI, _PDI = "\u2066", "\u2067", "\u2069"
_STAMP = "2026-12-09 17:43:32 UTC"
_TEAM = "42-ops"  # A leading digit and hyphen can reorder in the Urdu prose.
_COMMAND = f"/team {_TEAM}"
_NOTICES = (
    copy.team_definition_changed_here(team=_TEAM, updated_at=_STAMP),
    copy.team_authority_missing(team=_TEAM),
)
_OWNER_KEY = TEAM_NOT_ATTACHED_STORAGE_PREFIX + "n_" + "a" * 16


def _render(message: Msg, locale: str = "ur") -> str:
    return render_record(message.code, message.params, locale=locale).text


def _owner_row(raw: str) -> dict[str, str]:
    return {
        "id": "n_" + "b" * 16,
        "source": "notify",
        "key": _OWNER_KEY,
        "title": excerpt(raw, TITLE_MAX),
        "excerpt": excerpt(raw) if len(raw) > TITLE_MAX else "",
    }


def _fit_isolates(lines: list[str], cells: int) -> None:
    for line in lines:
        assert cell_len(line) <= cells
        depth = 0
        for char in line:
            if char in (_LRI, _RLI):
                depth += 1
            elif char == _PDI:
                depth -= 1
                assert depth >= 0
        assert depth == 0


@pytest.mark.parametrize("notice", _NOTICES, ids=["dated", "authority"])
@pytest.mark.parametrize("width", [8, 23, 49, 142])
def test_resume_wraps_raw_then_isolates_whole_tokens_that_fit(notice: Msg, width: int) -> None:
    raw = _render(notice)
    lines = resume_display_rows(raw, width)
    assert lines is not None
    _fit_isolates(lines, width)
    paint = "\n".join(lines)
    assert "".join(strip_display_controls(paint).split()) == "".join(raw.split())
    for atom in (_TEAM, _COMMAND, notice.params.get("updated_at")):
        if atom and cell_len(atom) <= width:
            assert paint.count(f"{_LRI}{atom}{_PDI}") == 1
    if width == 8:
        # Too narrow to keep even the command whole, but its fragment is still
        # LTR and the end of one row cannot leak direction into the next one.
        assert any(f"{_LRI}/team" in line for line in lines)


@pytest.mark.parametrize("notice", _NOTICES, ids=["dated", "authority"])
def test_resume_paints_the_cause_line_and_keeps_the_widening_detail(notice: Msg) -> None:
    """PR #5032 M1: a widening refusal appends its English detail on a new line.

    The authored Urdu sentence keeps its LTR islands; the detail wraps on its
    own rows with no isolate controls, and a detail alone never opts in.
    """
    raw = _render(notice)
    detail = (
        f"{_TEAM}: team 'sub' changed its roster or slot settings; "
        f"run /team {_TEAM} in this session to accept the current definition"
    )
    width = 49
    lines = resume_display_rows(f"{raw}\n{detail}", width)
    assert lines is not None
    _fit_isolates(lines, width)
    head = resume_display_rows(raw, width)
    assert head is not None and lines[: len(head)] == head
    tail = lines[len(head) :]
    assert tail and " ".join(tail).split() == detail.split()
    assert all(strip_display_controls(row) == row for row in tail)
    assert resume_display_rows(detail, width) is None


def test_inbox_uses_the_exact_owned_copy_and_does_not_paint_partial_atoms() -> None:
    raw = _render(_NOTICES[0])
    row = _owner_row(raw)
    # List layout reserves 8 lead + 28 right cells when there are no chips.
    # Fit the single-line preview once inside the stamp and once just after it.
    from local_operator.tui.notifications_render import (
        LEAD_CELLS,
        SOURCE_CELLS,
        TIME_CELLS,
    )

    chrome = LEAD_CELLS + 2 + SOURCE_CELLS + TIME_CELLS
    start = cell_len(raw.partition(_STAMP)[0])
    short = notifications_render.row_line(row, chrome + start + 6, selected=False, cursor=True)
    wide = notifications_render.row_line(
        row, chrome + start + len(_STAMP) + 1, selected=False, cursor=True
    )
    before_stamp = raw[:start].rstrip().replace(_TEAM, f"{_LRI}{_TEAM}{_PDI}", 1)
    assert f"{_RLI}{before_stamp}{_PDI}…" in short.plain
    assert f"{_LRI}{_STAMP}{_PDI}{_PDI}…" in wide.plain
    _fit_isolates([short.plain], chrome + start + 6)
    _fit_isolates([wide.plain], chrome + start + len(_STAMP) + 1)

    # The current stored authority title already cuts through the command.
    raw = _render(_NOTICES[1])
    row = _owner_row(raw)
    assert row["title"].endswith("/…")
    detail = notifications_render.detail_text(
        {"item": {**row, "body_md": raw}}, row, 48, position=(1, 1)
    ).plain
    assert "/…" not in detail and f"{_LRI}{_COMMAND}{_PDI}" in detail
    assert row["title"].endswith("/…")  # storage remains unchanged


@pytest.mark.parametrize("notice", _NOTICES, ids=["dated", "authority"])
def test_owned_urdu_with_long_team_survives_the_bounded_inbox_preview(notice: Msg) -> None:
    team = "q" * 61 + ".x_"
    raw = _render(Msg(notice.code, {**notice.params, "team": team}))
    row = _owner_row(raw)
    assert row["excerpt"].endswith("…")
    width = 180
    line = notifications_render.row_line(row, width, selected=False, cursor=True).plain
    assert _RLI in line
    _fit_isolates([line], width)
    detail = notifications_render.detail_text(
        {"item": {**row, "body_md": raw}}, row, 80, position=(1, 1)
    ).plain
    assert f"{_LRI}/team {team}{_PDI}" in detail


@pytest.mark.parametrize("body_change", ["ordinary", "peer", "extra", "wrong_title"])
def test_inbox_does_not_project_unowned_or_nonmatching_text(body_change: str) -> None:
    raw = _render(_NOTICES[0])
    row = _owner_row(raw)
    if body_change == "ordinary":
        row["key"] = "agent-authored"
    elif body_change == "peer":
        row["key"] = f"remote-notice:d_{'a' * 32}:12aa34bb56cc:team-not-attached:{'b' * 32}"
    elif body_change == "extra":
        raw += "\u202e"
    else:
        row["title"] = "not the matching title"
    detail = notifications_render.detail_text(
        {"item": {**row, "body_md": raw}}, row, 80, position=(1, 1)
    ).plain
    assert f"{_LRI}{_STAMP}{_PDI}" not in detail
    assert f"{_LRI}{_COMMAND}{_PDI}" not in detail
    assert resume_display_rows(_render(_NOTICES[0]) + "\u202e", 80) is None


def test_english_fallback_from_an_urdu_preference_stays_unprojected(monkeypatch) -> None:
    notice = _NOTICES[0]
    lookup = messages._lookup
    monkeypatch.setattr(text, "_active_locale", "ur")
    monkeypatch.setattr(
        messages,
        "_lookup",
        lambda locale, ns, code: (
            None if locale == "ur" and code == notice.code else lookup(locale, ns, code)
        ),
    )
    record = render_record(notice.code, notice.params, locale="ur")
    assert record.source_locale == "en"
    assert resume_display_rows(record.text, 80) is None
    row = _owner_row(record.text)
    plain = notifications_render.row_line(row, 160, selected=False, cursor=False).plain
    assert row["title"] in plain
    assert strip_display_controls(plain) == plain


@pytest.mark.parametrize("notice", _NOTICES, ids=["dated", "authority"])
@pytest.mark.asyncio
async def test_inbox_selection_uses_offsets_in_the_unprojected_text(notice: Msg) -> None:
    class Inbox(App[None]):
        def compose(self):
            yield _InboxText()

    raw = _render(notice)
    row = _owner_row(raw)
    title = notifications_render.row_line(row, 80, selected=False, cursor=True).plain
    assert title.count(f"{_LRI}{_TEAM}{_PDI}") == 1
    detail = notifications_render.detail_text(
        {"item": {**row, "body_md": raw}}, row, 80, position=(1, 1)
    )
    async with Inbox().run_test(size=(80, 24)) as pilot:
        label = pilot.app.query_one(_InboxText)
        label.update(detail)
        await pilot.pause()
        for atom in (_TEAM, _COMMAND, notice.params.get("updated_at")):
            if not atom:
                continue
            island = f"{_LRI}{atom}{_PDI}"
            assert island in detail.plain, atom
            for y, painted in enumerate(detail.plain.splitlines()):
                prefix, found, _ = painted.partition(island)
                if found:
                    x = len(strip_display_controls(prefix))
                    selection = Selection.from_offsets(Offset(x, y), Offset(x + len(atom), y))
                    assert label.get_selection(selection) == (atom, "\n")
