"""Paint the two localized owner restore notices without changing their raw copy."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from local_operator.i18n.display import TechnicalSpan
from local_operator.i18n.keys import session_attachment as copy
from local_operator.i18n.messages import RenderedMessage, render_record
from local_operator.i18n.resolve import RTL_LOCALES, SUPPORTED_LOCALES
from local_operator.notification_claims import TEAM_NOT_ATTACHED_STORAGE_PREFIX
from local_operator.notifications.store import (
    EXCERPT_MAX,
    TITLE_MAX,
    excerpt,
    is_item_id,
)
from local_operator.tui.i18n_status import localized_display, technical_literal_spans
from local_operator.tui.widgets.tool_card import truncate_cells

# Template slot values, never paths: the copy is rendered with them only to
# locate where the team name and the date sit in each translation. (A ``_MARKER``
# suffix reads as a path-shaped sidecar constant to the sync copy-set guard.)
_TEAM_PLACEHOLDER = "LOP-RESTORE-TEAM"
_STAMP_PLACEHOLDER = "2099-01-01 00:00:00 UTC"
_STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} UTC")
_TEMPLATES = (
    copy.team_definition_changed_here(team=_TEAM_PLACEHOLDER, updated_at=_STAMP_PLACEHOLDER),
    copy.team_authority_missing(team=_TEAM_PLACEHOLDER),
)


@dataclass(frozen=True)
class RestoreNoticeDisplay:
    record: RenderedMessage
    spans: tuple[TechnicalSpan, ...]

    def _line(self, raw: str, offset: int) -> str:
        # A span wider than the whole lane may have to split. Each visible
        # fragment opens and closes its own LTR island on that physical line.
        spans = []
        for span in self.spans:
            start, end = max(0, span.start - offset), min(len(raw), span.end - offset)
            if start < end and (fragment := raw[start:end].strip()):
                start = raw.index(fragment, start, end)
                spans.append(TechnicalSpan(start, start + len(fragment), fragment))
        return localized_display(
            raw, source_locale=self.record.source_locale, technical=spans
        ).plain

    def _title_head(self, cells: int | None = None) -> tuple[str, str]:
        title = excerpt(self.record.text, TITLE_MAX)
        if cells is not None:
            title = truncate_cells(title, cells)
        if not title or title == self.record.text:
            return title, ""
        head = title.removesuffix("…")
        for span in self.spans:
            if span.start < len(head) < span.end:
                # Neither the stored title cap nor the available column should
                # advertise only part of a command/date. The body still has it.
                head = head[: span.start].rstrip()
                break
        return head, "…"

    def title_line(self, cells: int) -> str:
        head, ellipsis = self._title_head(cells)
        return self._line(head, 0) + ellipsis if head else ellipsis

    def rows(self, cells: int, *, title: bool = False) -> list[str]:
        from local_operator.tui.widgets.transcript import _wrap_notice_atoms

        # Fit raw copy first. Word wrapping or cropping the projected result
        # could split a date at a space or carry an isolate onto the next row.
        raw, ellipsis = self._title_head() if title else (self.record.text, "")
        atoms = tuple(span.expected for span in self.spans if span.end <= len(raw))
        fitted = raw + ellipsis
        offset = 0
        painted = []
        for row in _wrap_notice_atoms(fitted, cells, atoms):
            start = fitted.index(row, offset)
            offset = start + len(row)
            suffix = ellipsis if offset == len(fitted) else ""
            body = row.removesuffix(suffix) if suffix else row
            painted.append((self._line(body, start) if body else "") + suffix)
        return painted


def _match_rtl(text: str, *, abbreviated: bool = False) -> RestoreNoticeDisplay | None:
    # These two paint sites receive already rendered strings, which may predate
    # the active preference (an Urdu inbox row read after switching to Arabic or
    # English still carries Urdu copy). Recover source only by round-tripping
    # the exact authored notice (or its standard inbox excerpt) in an RTL
    # locale, not by guessing from script, the current locale, or the presence
    # of a slash command. Only RTL locales are candidates, so LTR locales never
    # trigger this work and English fallbacks (`source_locale != candidate`)
    # never match.
    # Lazy: ``tui.app`` imports this module at startup through the inbox
    # renderer, and the org chart (``local_operator.teams``) must stay optional
    # there (tests/unit/test_import_graph.py). Only a candidate RTL notice
    # needs the team-name check.
    from local_operator.teams import validate_team_name

    rtl_locales = tuple(loc for loc in SUPPORTED_LOCALES if loc in RTL_LOCALES)
    for candidate in rtl_locales:
        for template in _TEMPLATES:
            shape = render_record(template.code, template.params, locale=candidate)
            prefix, marker, _ = shape.text.partition(_TEAM_PLACEHOLDER)
            if shape.source_locale != candidate or not marker or not text.startswith(prefix):
                continue
            team = text[len(prefix) :].partition(" ")[0]
            try:
                if team.casefold() in {"clear", "none"} or validate_team_name(team) != team:
                    continue
            except ValueError:
                continue
            params = {"team": team}
            atoms = [f"/team {team}"]
            if "updated_at" in template.params:
                stamp = _STAMP.search(text, len(prefix) + len(team))
                if stamp is None:
                    continue
                params["updated_at"] = stamp[0]
                atoms.append(stamp[0])
            record = render_record(template.code, params, locale=candidate)
            expected = excerpt(record.text, EXCERPT_MAX) if abbreviated else record.text
            if record.source_locale == candidate and text == expected:
                spans = technical_literal_spans(record, atoms)
                if len(spans) == len(atoms):
                    # Names like 42-ops reorder in RTL prose. Only isolate the
                    # first slot here: the other team name stays inside /team.
                    team_span = TechnicalSpan(len(prefix), len(prefix) + len(team), team)
                    return RestoreNoticeDisplay(record, (team_span, *spans))
    return None


def resume_display_rows(text: str, cells: int) -> list[str] | None:
    """Only the harness's authored resume notice opts in, not other notices.

    A widening refusal follows the authored sentence with its technical detail
    on later lines (``session._owner_team_restore_notice``). Paint only that
    first line; the detail keeps the notice's ordinary per-line wrap.
    """
    head, newline, tail = text.partition("\n")
    display = _match_rtl(head)
    if display is None:
        return None
    rows = display.rows(cells)
    if newline:
        from local_operator.tui.widgets.transcript import wrap_cells

        for line in tail.split("\n"):
            rows.extend(wrap_cells(line, max(cells, 1)))
    return rows


def inbox_notice_display(item: Mapping[str, Any]) -> RestoreNoticeDisplay | None:
    # The prefix is reserved to the local owner writer. Peer and ordinary
    # notifications must keep their existing paint even if their prose matches.
    key = str(item.get("key") or "")
    if (
        item.get("source") != "notify"
        or not key.startswith(TEAM_NOT_ATTACHED_STORAGE_PREFIX)
        or not is_item_id(key.removeprefix(TEAM_NOT_ATTACHED_STORAGE_PREFIX))
    ):
        return None
    title = str(item.get("title") or "")
    body = str(item.get("body_md") or "")
    preview = str(item.get("excerpt") or "") if "body_md" not in item else ""
    display = _match_rtl(body or preview or title, abbreviated=bool(preview))
    if display is not None and title == excerpt(display.record.text, TITLE_MAX):
        return display
    return None
