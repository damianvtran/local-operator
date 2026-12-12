"""The full-page ``/settings`` view — every configurable value, in sections.

A MODE of the main screen, cloned from :class:`OrgChartView` and, through it,
:class:`SubagentView`: the page takes the transcript's region and leaves the
dock (band, status, composer) where it is, greyed, so it reads as the same app
looking somewhere else.

WHY A MODE AND NOT A MODAL
==========================

``analytics_panel`` is a ``ModalScreen`` and says why that is acceptable there:
that surface "never mutates anything". This one mutates on every Enter, and a
modal blacks out the dock — which is exactly where the status band shows a
change landing (a theme switch, a model default, an approval mode). A user who
cannot see the effect of the write they just made has to take the page's word
for it. A docked card was the other candidate and is too small: ``ask_picker``
caps its card at ``PROMPT_HEIGHT_SHARE = 0.7`` of the screen, and this content
is a fifty-row list with a second pane beside it.

WHAT THIS PAGE OWES THE USER THAT A LIST DOES NOT
=================================================

- **Scope.** Writes are immediate (see ``settings_io``), so "when does this
  take effect?" is a live question. The answer is a dim tag on the SECTION
  header — per row it would be fifty tags of noise, and scope is uniform within
  a section by construction.
- **Undo.** Immediate-write's one real cost. ``r`` resets the highlighted row
  to its shipped default, and a changed row is styled so the thing to reset is
  findable without remembering what shipped.
- **A way back.** The footer names ``esc``, and sheds clauses widest-first the
  way the org chart's does, so a 50-column terminal still says how to leave.

Identified by CLASS and not id, all the way down — the ``DuplicateIds``-on-
fast-reopen lesson ``org_chart_view`` records: ``remove()`` only POSTS a prune,
so a reopen inside that window would mount a second same-id widget and raise
out of a click handler.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.geometry import Region
from textual.message import Message
from textual.strip import Strip
from textual.visual import Visual, visualize
from textual.widgets import Static

from local_operator import keymap as keymap_mod
from local_operator import settings_io
from local_operator.agent_profiles import AgentFact, AgentFacts, agent_fact_record
from local_operator.config import ConfigStructureWriteRefused
from local_operator.i18n import catalogues
from local_operator.i18n.keys import tui_settings_view as _sv
from local_operator.i18n.keys import tui_settings_view_chrome as _svc
from local_operator.i18n.keys import tui_small as _x
from local_operator.i18n.keys import web_search as _ws
from local_operator.i18n.keys import tui_sound as _sound_keys
from local_operator.i18n.messages import Msg, _namespace_for
from local_operator.i18n.text import active_locale, register_refresh, tr, tr_record
from local_operator.settings_io import Kind, Scope, Section, Setting
from local_operator.team_bridge import availability as bridge_availability
from local_operator.tui import hotkey_hints
from local_operator.tui import theme as theme_mod
from local_operator.tui.autocomplete import score_command_text_match
from local_operator.tui.error_text import error_text
from local_operator.tui.i18n_status import (
    balance_display_line,
    display_tr,
    localized_display,
    technical_display,
)
from local_operator.tui.provider_state import ProviderStateRow, provider_state_label
from local_operator.tui.widgets.command_picker import ghost_for
from local_operator.tui.widgets.keenable_confirm import KeenableConfirmScreen
from local_operator.tui.widgets.model_picker import ModelRow, rank_rows
from local_operator.tui.widgets.subagent_view import HintButton
from local_operator.tui.widgets.tool_card import truncate_cells
from local_operator.tui.widgets.transcript import wrap_cells

_t = display_tr("tui.small")
_t_sound = display_tr("tui.sound")
_raw_t = tr("tui.small")
_record_t = tr_record("tui.small")
# This view's residual chrome (too-short notice, section scope tag, cascade add
# rows, editor key hints, the side pane's tabs and empty states) lives in its
# OWN namespace rather than in `tui.small`: adding keys to `tui.small` would
# stale every locale's carried audit of it, whereas a new namespace falls back
# to English until its own translation/audit wave lands. Key names and
# commands are placeholders classified technical, so they stay verbatim (and
# bidi-isolated as one island in RTL locales) while the prose around them is
# translated. Every lookup resolves at PAINT time, so a live language change
# repaints without a refresher.
#
# `browse_keys` (`↑↓`) is deliberately NOT technical. The display boundary
# (`i18n.display.isolated_status_text`) admits only printable ASCII inside a
# technical span — a shared validation contract that also guards against
# smuggled controls, so it is not widened for one glyph pair. Nor does it need
# to be: the arrows are bidi-neutral and not Bidi_Mirrored, so in RTL prose
# they at worst lay out as `↓↑`, which names the same two keys. Declaring them
# technical made every suggestion hint raise in `ur` (PR #4361 review R2).
_t_sv = display_tr(
    "tui.settings_view",
    technical_params=("save_key", "cancel_key", "complete_key", "command"),
)
#: The same namespace resolved to PLAIN text, for a word that is substituted
#: into another catalogued sentence. Display projection must happen exactly
#: once, on the outermost string: a projected word carries bidi isolates in
#: `ur`, and the enclosing sentence's projection rejects control characters
#: (PR #4361 review R1 — `/settings` crashed on open in Urdu).
_raw_sv = tr("tui.settings_view")
#: The rest of the page's chrome — footer hint labels, the value vocabulary,
#: cascade empty states, the delete/capture asks, the detail-line clauses and
#: the page's own notices and refusals. A CHILD namespace rather than more keys
#: in `tui.settings_view`: that namespace is translated and audited in every
#: shipped locale (#4361), and a new key there would stale all seven audits at
#: once, whereas a new namespace simply falls back to English until its own
#: translation wave lands. Same contract as `_t_sv`: resolved at PAINT (or, for
#: a transient notice, at the event that raises it — the notice clears on the
#: next move), key names and commands are technical placeholders kept verbatim.
#: Only ASCII constants are declared technical (the display boundary refuses a
#: non-ASCII technical span); user-derived values — chain names, paths, a
#: displayed key that may be a glyph — stay ordinary params.
#: The one-letter keys (`r`, `d`) are technical LITERALS, not params: a param
#: span is every raw substring occurrence, so `r` would also match inside any
#: Latin word a translation keeps and the display boundary refuses an island
#: that starts mid-word; a literal is only isolated where it stands alone.
#: `file` is deliberately NOT technical. A technical param's span is every raw
#: occurrence of its value in the rendered text, and `config.yml` also occurs
#: inside the `{error}` param — `ConfigUnreadableError` names the full
#: `…/config/config.yml` path — where the occurrence follows `/`, so the
#: boundary refused it ("technical status span must include its whole
#: prefix") and a save against an unreadable config crashed the page in `ur`
#: (PR #4405 QA round 1, Q1). The file name is a strong-LTR ASCII run, so it
#: lays out correctly in RTL prose without an isolate.
_t_chrome = display_tr(
    "tui.settings_view.chrome",
    technical_params=("save_key", "cancel_key", "command", "syntax"),
    technical_literals=("r", "d"),
)

#: Exactly the characters `i18n.display.isolated_status_text` refuses besides
#: `Cc`: the bidi embedding/override/isolate/mark controls and the two
#: Unicode line/paragraph separators. Kept in step with that boundary's own
#: set rather than a broad category so text it ADMITS survives intact.
_FORBIDDEN_DETAIL_CHARS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u2028\u2029"
)


def _detail_param(value: object) -> str:
    """Free text (an exception, a path, a chain name) made safe to substitute.

    The RTL display boundary refuses a string carrying control characters or
    bidi controls rather than sanitising it
    (`i18n.display.isolated_status_text`), so an exception text with a tab or
    a stray bidi override would raise inside the very handler reporting the
    failure. Those characters carry nothing a one-line detail can show, so
    they become spaces here, at the caller that owns the value; newlines are
    admitted by the boundary and kept.

    Only what the boundary forbids is replaced. Other format characters are
    meaningful text: ZWNJ (U+200C) shapes Urdu/Persian words and ZWJ
    (U+200D) joins emoji sequences, and blanking every `Cf` broke both
    (PR #4405 review round 1, R2).
    """
    return "".join(
        (
            " "
            if c in _FORBIDDEN_DETAIL_CHARS or (c != "\n" and unicodedata.category(c) == "Cc")
            else c
        )
        for c in str(value)
    )


#: Plain resolution of the same namespace, for a word substituted into ANOTHER
#: catalogued sentence (project once, on the outermost string — PR #4361 R1).
_raw_chrome = tr("tui.settings_view.chrome")


_ISOLATE_OPENERS = frozenset("\u2066\u2067\u2068")
_ISOLATE_CLOSE = "\u2069"


def _open_isolates(text: str) -> int:
    """How many bidi isolates ``text`` opens without closing."""
    depth = 0
    for char in text:
        if char in _ISOLATE_OPENERS:
            depth += 1
        elif char == _ISOLATE_CLOSE and depth:
            depth -= 1
    return depth


def _fit_detail_line(text: str, width: int) -> str:
    """``text`` cut to ``width`` cells with a visible ``…``, safe for RTL paint.

    The detail band is ONE painted row (`_apply_detail_padding` opens a second
    only for the help ladder's planned wrap), so a longer line wrapped and its
    second half was simply not on screen — no mark that anything was lost.
    Translations made it common: at 60 columns the fr/ru discard notice lost
    its verb and the reset refusal ended on a dangling article (PR #4405 design
    round 1, D1 / QA Q2). Cutting here makes the loss visible instead.

    Two things a plain `truncate_cells` gets wrong on this row:

    * a cut landing just after a list separator would paint `… ·…`; the
      separator and its spaces go with the cut, so the line never ends on `·`;
    * `ur` display text carries bidi isolates (`i18n.display`), and a cut can
      drop a closing PDI, leaving an isolate open into whatever paints next.
      Inner isolates are closed before the `…` (so the mark sits in the
      sentence's own direction run, at its logical end) and the outermost
      after it.
    """
    if cell_len(text) <= width:
        return text
    if width <= 1:
        return "…"[:width]
    kept: list[str] = []
    used = 0
    for char in text:
        w = cell_len(char)
        if used + w > width - 1:
            break
        kept.append(char)
        used += w
    while kept and (kept[-1].isspace() or kept[-1] == "·" or kept[-1] in _ISOLATE_OPENERS):
        kept.pop()
    depth = _open_isolates("".join(kept))
    inner = _ISOLATE_CLOSE * max(depth - 1, 0)
    outer = _ISOLATE_CLOSE * min(depth, 1)
    return "".join(kept) + inner + "…" + outer


def _live_text(source: str | Msg) -> str:
    """A stored detail message in the language active NOW (see `SettingsView._error`).

    Looks `_t_chrome` up at call time so a resolver patched by a test (or
    re-bound) applies to stored messages too.
    """
    return _t_chrome(source) if isinstance(source, Msg) else source


#: Key names the editor hints mention. Literal key labels, not prose: the
#: same words the footer legend and every keymap print.
_KEY_SAVE = "enter"  # i18n: ignore key name
_KEY_CANCEL = "esc"  # i18n: ignore key name
_KEY_BROWSE = "↑↓"  # i18n: ignore key glyphs
_KEY_COMPLETE = "tab"  # i18n: ignore key name
_VPN_DISCOVER = "lop vpn discover"  # i18n: ignore CLI command


def _paint(text: str, *, source_locale: str | None = None) -> str:
    """Project registry copy only at its terminal paint boundary."""
    return localized_display(text, source_locale=source_locale).plain


#: The read-only pane's width in cells, MIRRORED from `.settings-view-pane` in
#: local_operator.tcss. Duplicated deliberately: the widths have to be known
#: before layout runs (see `_list_width`), and Textual offers no way to read a
#: rule's value. `test_settings_view_pane_width_matches_tcss` asserts the two
#: agree, which is the guard the analytics panel wanted between its
#: `max-width` and `_card_width`.
_PANE_WIDTH = 34

#: Kinds the inline text editor may open on. Written as an ALLOW-list, not a
#: deny-list, so a kind added to `settings_io.Kind` without an
#: `action_activate` branch is refused by default rather than silently handed
#: to a free-text editor. That silence is what made #440 destructive:
#: `Kind.CASCADE` fell through, the editor seeded itself with the mapping's
#: Python repr, and committing it overwrote the user's whole failover cascade
#: with a string. A missing branch should cost a key that says it cannot act,
#: never a config the user cannot get back.
#:
#: `Kind.LIST` is in here on purpose — `web_search.providers` is stored as a
#: list and genuinely edited as comma-separated text (see `settings_io.coerce`),
#: which is why this is keyed on the interaction rather than on the stored type.
_TEXT_EDITABLE_KINDS = frozenset({Kind.INT, Kind.FLOAT, Kind.TEXT, Kind.LIST})

#: Row kinds that are ATTACHED to the row above them: painted underneath it,
#: unreachable by the cursor, and meaningless on their own. The scroll model
#: treats a row and its attached rows as ONE visual unit, so revealing the row
#: reveals the line that explains it (see `_attached_bottom`).
#:
#: An ALLOW-list for the reason `_TEXT_EDITABLE_KINDS` is one: a kind added to
#: `_build_rows` without a deliberate decision here keeps the plain
#: one-row-one-line behaviour instead of silently joining a neighbour's unit and
#: dragging the viewport with it. `suggest` is deliberately EXCLUDED even though
#: it is unselectable and sits directly under its setting: the dropdown is up to
#: `_SUGGEST_ROWS` tall, is browsed by its own `_suggest_index` highlight rather
#: than by `_selected`, and is already scrolled by `_scroll_to_expansion` —
#: anchoring the viewport to its last row would let an opened dropdown push the
#: edited row itself off the top, which is the collision this page's scroll
#: model exists to prevent.
_ATTACHED_KINDS = frozenset({"empty"})

#: Setting keys whose free-text editor is augmented with a filtered suggestion
#: dropdown and inline ghost text. Both remain ordinary `Kind.TEXT` settings —
#: the suggestions ASSIST, they do not constrain, so a custom endpoint id the
#: catalogue has never heard of still coerces and saves exactly as before
#: (see `_commit_edit`, unchanged). Keyed here rather than on a new `Kind`
#: because the interaction is "type freely, with help", which is what TEXT
#: already is; a new kind would force `coerce`/`validate`/the CLI to grow a
#: branch for a value space that is deliberately open.
#:
#: `hosting` draws from the provider login catalogue (a bounded, known set, so
#: its suggestions read as an enum you can also free-type past); `model_name`
#: draws from the SAME model catalogue `/model` shows, ranked by the SAME
#: `rank_rows` fuzzy matcher, so a user who has learned how `/model` filters
#: does not learn a second behaviour here.
_HOSTING_KEY = "hosting"
_MODEL_KEY = "model_name"
_SUGGEST_KEYS = frozenset({_HOSTING_KEY, _MODEL_KEY})

#: Rows of the inline suggestion dropdown painted under the editor at most. A
#: cap rather than the whole catalogue: the settings body is a scrolled region
#: shared with fifty other rows, and a dropdown that pushed every following
#: section off the screen would bury the page it is a part of. Eight is the
#: `/model` picker's own visible-window feel at this height and leaves the
#: section under the edited row reachable without scrolling.
_SUGGEST_ROWS = 8


#: The static detail line on a DESKTOP-scope hotkey row (§H.1). It REPLACES the
#: registry help on this page: what a terminal user needs there is the one
#: constraint the registry help cannot know — capture can only hear keys the
#: terminal sends, and the full-power editor is the desktop app. The sentence is
#: one line at the 100x30 detail budget; the rung ladder below keeps it first
#: for these rows, with the state clause and key path as riders.
#: (These four are functions, not constants, so they resolve in the language
#: active at paint rather than the one active at import.)
def _desktop_hotkey_detail() -> str:
    return _t_chrome(_svc.hotkey_desktop_detail())


#: The detail sentence for a desktop row whose grammar has NO terminal capture
#: path (the hold family, `keymap.push_to_talk`): the same family as
#: `_desktop_hotkey_detail` with the false clause dropped — "press keys the
#: terminal can send" cannot be said about a value no terminal can express, so
#: the row states only where it IS set. What remains is the instruction the
#: enter refusal elaborates.
def _hold_hotkey_detail() -> str:
    return _t_chrome(_svc.hotkey_hold_detail())


#: Recording is delivered only to the focused desktop main window, not globally.
#: Keep this distinct from Quick Send's genuinely global registration.
#: 60 cells, down from 81: the old sentence clipped at 80x24 and at 100x30 it
#: crowded both the key path and the off-default riders out of the row. The
#: constraint it must still carry is twofold — it records speech-to-text, and
#: it is a shortcut for the focused desktop window, not a global registration.
def _recording_hotkey_detail() -> str:
    return _t_chrome(_svc.hotkey_recording_detail())


#: The `enter` refusal on such a row. The affordance must not ARM — a
#: listening frame whose every completion the validator refuses reads as a
#: broken capture — so the press states the constraint instead. Same family as
#: the sentences above: the editor for this row is the desktop app.
def _hold_hotkey_refusal() -> str:
    return _t_chrome(_svc.hotkey_hold_refusal())


class _Capture(NamedTuple):
    """A hotkey row that is listening, or holding a key awaiting confirmation.

    Two states in one value rather than an enum plus a nullable key, because
    the states differ ONLY by whether a key has been detected: ``key == ""``
    is CAPTURING ("press a key…") and a non-empty ``key`` is PENDING ("enter
    confirms"). Anything that could disagree — a mode enum beside a key —
    would be a second source of truth for one question.

    ``refused`` carries the reason the LAST press was rejected, so a reserved
    key says why instead of appearing to do nothing: a key that silently does
    nothing in capture mode is indistinguishable from a broken terminal.
    """

    #: The setting key being remapped, so a rebuild can find its row again.
    setting_key: str
    #: The detected key, or ``""`` while still listening.
    key: str = ""
    #: Why the last press was refused, or ``""``.
    refused: str = ""


class _RowStyles(NamedTuple):
    """The five inks every row is painted from, resolved ONCE per paint.

    WHY THIS EXISTS
    ===============

    ``_row_text`` used to build these five ``Style`` objects at the top of its
    body, before it examined the row's kind — so a header row paid for the
    ``accent`` and ``faint`` styles it never uses, and the page paid 5×N of them
    on every keypress. Profiled at 96 rows that was 480 of the 553
    ``semantic_color`` calls a single arrow press made, and 13.2% of the
    widget's own time.

    The measured subtlety is that MEMOISING ``semantic_color`` does not fix it:
    that variant saved 1.3%, because the lookup is already a dict hit. The cost
    is CONSTRUCTING the ``Style`` objects, so the fix has to build fewer of
    them rather than resolve colours faster.

    A per-paint lifetime is what makes invalidation free: a theme switch
    repaints the page, and the next paint resolves the new ramp because these
    are rebuilt from scratch every time. Nothing caches them across paints, so
    there is no epoch to track.
    """

    dim: Style
    muted: Style
    fg: Style
    accent: Style
    faint: Style

    @classmethod
    def resolve(cls) -> "_RowStyles":
        """Build the bundle from the ACTIVE theme."""
        return cls(
            dim=Style(color=theme_mod.semantic_color("dim")),
            muted=Style(color=theme_mod.semantic_color("muted")),
            fg=Style(color=theme_mod.semantic_color("fg")),
            accent=Style(color=theme_mod.semantic_color("accent")),
            faint=Style(color=theme_mod.semantic_color("faint")),
        )


class _Suggestion(NamedTuple):
    """One row of the inline suggestion dropdown.

    Unifies the two sources behind one painter and one accept path. ``value``
    is what an Enter/Tab writes into the buffer, and it matches what each key
    STORES: a bare provider id for ``hosting`` and a bare MODEL ID for
    ``model_name`` — NOT the ``provider/id`` selector. This is load-bearing:
    ``/model default`` in app.py's ``_cmd_model`` splits its selector on the
    FIRST ``/`` and writes ``model_name`` from the right-hand side (bare) beside
    ``hosting`` from the left, and `bootstrap` reads the two keys
    independently — so storing a selector here would leave ``model_name``
    holding ``anthropic/claude-opus-5`` under an ``anthropic`` hosting and boot
    a model id no provider owns. This page is the OTHER route to the same pair,
    so the two writers have to agree on the shape.

    ``label`` is display-only and carries the ``provider/id`` SELECTOR for a
    model row, so the dropdown disambiguates the two catalogue entries that can
    share one model id (a direct provider and an aggregator). ``detail`` is the
    dim right-hand note (a provider's proper name, a model's provider+price),
    never parsed back. The ghost text completes toward ``value`` (the bare id),
    so a fuzzy match on the selector shows a dropdown row without a dishonest
    inline ghost — the append-only rule in `_suggest_ghost`.
    """

    value: str
    label: str
    detail: str = ""


#: One line of the read-only pane, as its styled segments. A LIST of segments
#: rather than one string plus one style, because a provider row carries two
#: inks on one line (the id in `muted`, its state in `faint`) and the pane's
#: fitting pass (`_fit_pane`) has to count lines before they are painted.
_PaneLine = list[tuple[str, "Style"]]


def _paint_facts(
    facts: AgentFacts | str, room: int, *, muted: "Style", faint: "Style"
) -> _PaneLine:
    """Fit raw fact segments once, then project provenance at the paint boundary.

    A legacy agent string is deliberately opaque. Only the explicitly selected
    team adapter below retains the pre-existing team's display-token grammar.
    Neither a model ID nor an unknown fact can acquire badge ink by coincidence.
    """
    if isinstance(facts, str):
        return [(f"    {truncate_cells(facts, room)}", faint)]
    line: _PaneLine = []
    remaining = room
    for index, fact in enumerate(facts):
        record = agent_fact_record(fact)
        separator = " · " if index else ""
        raw = separator + record.text
        fitted = truncate_cells(raw, remaining)
        indent = "    " if index == 0 else ""
        style = (
            muted
            if (fact.code, fact.value) in {("action_class", "proactive"), ("scope", "session")}
            else faint
        )
        if separator and fitted.startswith(separator):
            line.append((separator, faint))
            fitted = fitted[len(separator) :]
        if record.source_locale is None:
            painted = technical_display(fitted).plain
        else:
            # Effort tiers are operator data, not the restricted ASCII command
            # grammar of technical_literal_spans. Project complete occurrences
            # as standalone technical text so Unicode/custom punctuation cannot
            # crash paint. A clipped occurrence stays inside the prose isolate.
            if fact.code == "effort" and record.source_locale == "ur" and fact.value:
                painted = technical_display(fact.value).plain.join(
                    _paint(part, source_locale="ur") for part in fitted.split(fact.value)
                )
            else:
                painted = _paint(fitted, source_locale=record.source_locale)
        line.append((indent + painted, style))
        remaining -= cell_len(raw)
        if remaining <= 0 or fitted.endswith("…"):
            break
    return line or [("    ", faint)]


def _paint_facts_lines(
    facts: AgentFacts | str, room: int, *, muted: "Style", faint: "Style"
) -> list[_PaneLine]:
    """Keep safety/scope facts whole; spend width on meaning before optional IDs.

    Scope spills just as before. If a translated kind/provenance prefix would
    clip the proactive marker, the marker gets its own line rather than being
    silently weakened to a truncated word. The final _fit_pane guard counts
    actual painted lines before reserving the read-only caption; the historical
    conservative initial roster estimate remains unchanged.
    """
    if isinstance(facts, str):
        return [_paint_facts(facts, room, muted=muted, faint=faint)]
    head = list(facts)
    spill: list[AgentFact] = []

    def width(items: Sequence[AgentFact]) -> int:
        return cell_len(" · ".join(agent_fact_record(f).text for f in items))

    scope = AgentFact("scope", "session")
    if scope in head and width(head) > room:
        # Project out only the first occurrence, matching list.remove while
        # keeping this local display transformation free of destructive calls.
        scope_index = head.index(scope)
        head = head[:scope_index] + head[scope_index + 1 :]
        spill.append(scope)
    marker = AgentFact("action_class", "proactive")
    if marker in head and width(head[: head.index(marker) + 1]) > room:
        marker_index = head.index(marker)
        head = head[:marker_index] + head[marker_index + 1 :]
        spill.insert(0, marker)
    return [_paint_facts(tuple(head), room, muted=muted, faint=faint)] + [
        _paint_facts((fact,), max(room, width([fact])), muted=muted, faint=faint) for fact in spill
    ]


def _paint_team_facts(facts: str, room: int, *, muted: "Style", faint: "Style") -> _PaneLine:
    """Legacy TEAM-only display grammar, retained without changing its geometry.

    Agents never take this parser: team detail strings still carry the scope
    token and aliases, and migrating that producer is deliberately separate.
    The historical class marker is painted one rung brighter.

    The class is the one fact on this line that tells a user whether the agent
    may message them unprompted, so it survives truncation (the app orders it
    before model/effort) and it is painted `muted` — measured at 8.6:1 against
    the pane, where `faint` measures 1.97:1 and effectively erased it (design
    round 1, D1: "the important words must survive a narrow container", and
    the ink has to carry them once they do). Whole-token matching only: a
    ``proactive`` inside another word would be a coincidence, not a class.
    """
    from local_operator.i18n.keys import tui_authoring as author_keys
    from local_operator.i18n.text import tr

    scope_token = tr("tui.authoring")(author_keys.scope_conversation())
    text = truncate_cells(facts, room)
    parts = text.split(" · ")
    # The scope token shares the class marker's ink: both answer "what is this and
    # where does it live" and both must survive a narrow container. No new style,
    # no colour of its own (S2 constraint).
    bright = {"proactive", scope_token}
    if not (bright & set(parts)):
        return [(f"    {text}", faint)]
    line: _PaneLine = []
    pending_indent = "    "
    for index, part in enumerate(parts):
        if index:
            line.append((" · ", faint))
        line.append((f"{pending_indent}{part}", muted if part in bright else faint))
        # ONE indent, FIRST part only (review round 2, R10): without this reset
        # every part carries the 4 spaces, the line overruns its caller's
        # ``room - 4`` budget by 4*(parts-1) cells and the tail drops — measured
        # 28→36 cells with `high` clipped on a populated 4-part facts line.
        pending_indent = ""
    return line


def _paint_team_facts_lines(
    facts: str, room: int, *, muted: "Style", faint: "Style"
) -> list[_PaneLine]:
    """The facts line, plus a SECOND line for the scope token when it cannot fit.

    Design round 1 (D1) requires the class marker to survive; round 2 (D1/U2)
    measured that DROPPING the scope token to achieve that made the one fact
    saying "this exists only here" vanish on exactly the rows that also carry
    ``proactive`` — and left ``role · proactive · this co…`` on others. The
    designer's bounded suggestion is taken: when the whole facts line exceeds
    ``room``, line one keeps the class marker (and whatever else fits) and line
    two carries the FULL token at the same indent, in the same ``muted`` ink.
    A row with no scope token still costs exactly one line, so the layout is
    unchanged for every account row.

    ``room`` is the caller's ``room - 4``; the 4-cell indent rides inside each
    line, as it does for the single-line painter.
    """
    from local_operator.i18n.keys import tui_authoring as author_keys
    from local_operator.i18n.text import tr

    scope_token = tr("tui.authoring")(author_keys.scope_conversation())
    # Team detail strings can put aliases after scope, so retain the legacy
    # lift from ANYWHERE rather than only a suffix. Removing the token's part
    # leaves the rest byte-identical. This compatibility parser is TEAM-only;
    # structured agents never enter its display-text grammar.
    parts = facts.split(" · ")
    if scope_token not in parts or cell_len(facts) <= room:
        return [_paint_team_facts(facts, room, muted=muted, faint=faint)]
    head = " · ".join(part for part in parts if part != scope_token)
    return [
        _paint_team_facts(head, room, muted=muted, faint=faint),
        [(f"    {truncate_cells(scope_token, room)}", muted)],
    ]


#: Non-bridge rows whose help may take the detail band's WRAP rung. Each one
#: is a help sentence whose GUARANTEE sits at its end, so the one-row cut
#: (`…`) removes exactly the clause the row exists to state. First member:
#: ``update.keep_generations`` — "… are always kept" is what makes keep=0 a
#: safe value to type, and QA's render at 80/100/120 cols (PR #4135) showed the
#: one-row ladder cutting it in en and fr. Keep this list SHORT: every member
#: trades the band's blank top row for a second line of help and may GROW the
#: band to :data:`_DETAIL_WRAP_MAX_ROWS` rows (taken from the list), so a
#: sentence needing more than that still falls to the marked cut.
#: ``session.runtime_memory.*`` (UX round 1 on #4519, U4): the limit's
#: guarantee is its LAST clause ("a value below 1024, or 0, is ignored and the
#: default applies" — what keeps a units typo from becoming a fleet kill), and
#: the switch's is too ("the TUI window you are working in is never ended");
#: the one-row band cut both at 100 and 150 columns.
_WRAPPED_HELP_KEYS: frozenset[str] = frozenset(
    {
        "update.keep_generations",
        "session.runtime_memory.enabled",
        "session.runtime_memory.limit_mb",
    }
)

#: Most rows the detail band may grow to for a :data:`_WRAPPED_HELP_KEYS` row.
#: QA round 2, Q1 (PR #4135): two rows were not enough — the fr keep help (196
#: cells) was cut at 80 and 100 cols, losing its "Toujours conservées : …"
#: guarantee. Four holds that sentence down to ~50-cell rows. Capped rather
#: than unbounded because every extra row comes out of the settings LIST while
#: the cursor sits on that one row; past the cap the marked cut is the honest
#: floor. Bridge rows keep the fixed two-row band (design round 1, D4).
_DETAIL_WRAP_MAX_ROWS = 4


def _help_wraps(setting: settings_io.Setting, *, bridge_row: bool) -> bool:
    """Whether ``setting``'s detail ladder carries the two-row WRAP rung.

    Bridge rows always do (design round 1, D1/D4: their consent explanation);
    other rows only when listed in :data:`_WRAPPED_HELP_KEYS`.
    """
    return bridge_row or setting.key in _WRAPPED_HELP_KEYS


def _wrap_cells(text: str, width: int, *, max_lines: int = 2) -> list[str] | None:
    """Greedy CELL-aware word wrap, bounded to ``max_lines`` — else ``None``.

    For the agent-messages explanation only (design round 1, D1/D4): that
    sentence is contract copy that must survive a narrow terminal whole, and
    the detail band can render two rows. ``cell_len`` is the metric, not
    ``len``, for the reason the rest of this page uses it — a wide glyph
    counted as one cell overflows a terminal row. ``None`` rather than a
    clipped list keeps the caller's fallback (a MARKED truncation on one row)
    in charge when even two rows cannot hold the sentence.
    """

    if width <= 0 or not text:
        return None
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if cell_len(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
            current = word
        else:
            return None  # a single word wider than the row cannot wrap
        if len(lines) >= max_lines or cell_len(current) > width:
            return None
    if current:
        lines.append(current)
    if not lines or len(lines) > max_lines:
        return None
    return lines


#: One footer hint: the button, its trailing label, and whether a separator
#: precedes it. A module-scope alias because a function-local assignment is not
#: a valid type expression, and the literal labels otherwise infer as distinct
#: `Literal` types that do not unify into the list `_paint_hints` builds.
_Hint = tuple["HintButton", str, bool]

#: Left indent of a setting row's label, so rows read as children of the
#: section header above them rather than as siblings of it.
_ROW_INDENT = 2
#: Column the value starts at. Fixed rather than measured from the longest
#: label: a value column that moved as the user paged between sections would
#: read as the page reflowing under them.
_VALUE_COLUMN = 34
#: Extra indent for an expanded enum's choices — one level in from the row that
#: owns them, which is what makes the expansion read as belonging to that row.
_CHOICE_INDENT = _ROW_INDENT + 4
#: A capability note's indent: the old inline two-space prefix, kept so the
#: wrapped note sits under its choice rather than at the page's left edge.
_NOTE_INDENT = 2

#: Fallback rows per wheel notch, used only when `App.scroll_sensitivity_y` is
#: unreachable (before the widget is mounted). The live value is read from the
#: app at every notch instead of copied here: the body's container handles the
#: wheel directly over the list at `scroll_sensitivity_y`, and this method
#: handles it everywhere else on the page, so a step that disagrees makes one
#: gesture travel at two speeds depending on where the pointer sat. It is a
#: per-instance attribute set in `App.__init__`, not a class constant, so a
#: hardcoded 2 here silently desynchronises the moment anything changes it —
#: measured at 4.0: `{list: 12, pane: 6}`, the exact position-dependence this
#: page's scroll model exists to remove (review round 1, S1).
_WHEEL_ROWS = 2

#: Marker on the row the cursor is on. A glyph rather than a background sweep
#: so the row's own changed/default ink survives the highlight.
_CURSOR = "›"
#: Cells the cursor marker occupies on every row, cursor or not — the column is
#: reserved on unselected rows too, or the labels would shift sideways as the
#: cursor moved down the page.
_MARKER_WIDTH = 2

#: Cells a row label may occupy. Derived from the value column rather than
#: guessed, so the widest label still leaves exactly one space before its value
#: and the value column stays fixed: `Connectivity backoff cap (ms)` is 29 cells
#: and fits whole, where a hand-picked budget one cell shorter clipped it to
#: `(m…` — an opened parenthetical that never closes reads as a rendering fault
#: rather than as an abbreviation (design round 1, D4).
_LABEL_BUDGET = _VALUE_COLUMN - _ROW_INDENT - _MARKER_WIDTH - 1

#: Cells of a rejected value the rejection line keeps beside its advice — the
#: marked tail of rung 2 in :meth:`SettingsView._rejection_render`. 18 is what
#: the widest slot this page has leaves once the mark, the separator and the
#: pinned advice are paid for: 1 + 18 + 3 + 71 = 93 of the 94 cells at 100x30,
#: so the token a failed click is about stays on screen at that width instead of
#: being dropped without a trace (design round 2, D16).
_VALUE_TAIL_CELLS = 18

#: Rows of the page's own chrome that sit outside the two columns: the title,
#: the rule, the columns' top padding, the two-row detail line, and the two-row
#: hint footer. The pane's height is derived from the VIEW's height through this
#: rather than read off `_pane_view.size`, for the reason `_pane_width` records
#: — `_repaint` runs from `on_mount`, before layout, where every child size is
#: still 0, and a pane budgeted against 0 rows paints a different first frame
#: from its settled one.
#:
#: This is the FULL-chrome count. On a short terminal
#: :meth:`SettingsView._apply_height_ladder` sheds 1-row units (padding,
#: then the rule) so the body keeps at least :data:`_BODY_MIN_ROWS`, and
#: :meth:`SettingsView._pane_height` subtracts the live count rather than
#: this constant — otherwise the pane would keep claiming rows the body
#: just reclaimed (#431).
_PANE_CHROME_ROWS = 7

#: Fewest setting rows the body may paint. Below this the page is honest
#: about being a settings page and silent about every setting — header,
#: rule, detail, hints, and a blank band (#431). Chrome pays for this
#: floor, one row at a time: a 2-row shed (the detail line) at 16 rows
#: would give the body 2 rows, and restoring that chrome at 17 would
#: drop the body to 1, so the page would get worse as the terminal grew.
_BODY_MIN_ROWS = 1

#: What the detail line says when even the 1-row sheds cannot free a
#: body row (terminal ≲ 14). A blank band here would repeat #431 at a
#: smaller size; naming the constraint is the other option the issue
#: offered, and it is the one that stays monotonic. The sentence is the
#: ``tui.settings_view.too_short`` message, resolved in ``_paint_detail`` at
#: paint time so a language change reaches it.

#: The right-hand pane's two read-only tabs. Read-only on purpose: teams and
#: agents are configured in files, and a page that showed an editable-looking
#: roster it could not write would be worse than one that admits the boundary.
_PANE_TEAMS = "teams"
_PANE_AGENTS = "agents"


def _more(count: int) -> str:
    """The pane's `… N more` spill count, in the active language.

    ``shown`` is raw digits so every locale prints the same number the pane's
    shedding arithmetic counted; ``count`` only selects the plural form.
    """
    return _t_sv(_sv.pane_more(count=count, shown=str(count)))


#: The pane ids above are STATE (compared, cycled); these are what the tab row
#: paints, translated at paint time.
_PANE_LABELS = {_PANE_TEAMS: _sv.pane_tab_teams, _PANE_AGENTS: _sv.pane_tab_agents}
#: Scope words for the section header's `takes effect:` tag. `Scope.value` is
#: the registry's English identifier (also read by `lop config`), so the paint
#: maps it to a message instead of printing the value.
_SCOPE_WORDS = {
    Scope.LIVE: _sv.scope_live,
    Scope.NEW_SESSIONS: _sv.scope_new_sessions,
    Scope.NEW_LAUNCH: _sv.scope_new_launch,
}


class _ChromeStatic(Static):
    """A ``Static`` the drag-to-select walk skips (``ALLOW_SELECT = False``).

    WHY THIS EXISTS
    ===============

    The settings page is chrome, not content. Its rows are painted into a
    handful of ``Static`` surfaces (the list, the title, the rule, the detail
    line, the side pane), and Textual 8.x arms a SCREEN text-selection on the
    ``MouseDown`` of any widget whose ``allow_select`` is true — see
    ``Screen._forward_event``. A user clicking a row to SELECT it (move the
    ``›`` cursor there) therefore also began a drag-selection, and dragging
    across the list painted the grey selection band the bug report shows
    bleeding across labels and values. A settings row is a control, so a click
    on it should name it, never highlight it for copy.

    ``ALLOW_SELECT = False`` keeps these surfaces out of the selection walk
    entirely, exactly as ``app.Chrome`` does for the status band and composer
    chevron (chrome is not content, stated there in full). It is the class
    attribute Textual reads through ``Widget.allow_select``; it gates ONLY the
    selection state and touches neither the widget's own ``on_click`` nor the
    page's ``SettingsView.on_click`` — the row-select-on-click path is
    untouched, because click delivery and selection arming are independent in
    ``Screen._forward_event`` (the ``allow_select`` branch builds
    ``_select_state`` and nothing else). The cursor's own reverse/selected-row
    ink lives in ``_row_text`` and is likewise unaffected: it is painted into
    the row's ``Text``, not produced by the screen's selection highlight.

    Defined LOCALLY rather than reusing ``app.Chrome``: ``app`` imports this
    module (``SettingsView``), so importing ``Chrome`` back would close an
    import cycle. The behaviour is one class attribute, so the small duplication
    is cheaper than the coupling.
    """

    ALLOW_SELECT = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        #: The (content, theme epoch) last handed to `update_if_changed`, or
        #: None before the first one. See that method for why the epoch is
        #: half of the key.
        self._painted: tuple[Text, int] | None = None

    def update_if_changed(self, content: Text, *, layout: bool = True) -> bool:
        """``update`` unless this surface already holds ``content``. True if painted.

        WHY THIS EXISTS
        ===============

        ``Static.update`` invalidates the widget's whole render cache, and
        ``Widget._render_content`` then rasterises ``self.size`` — every line of
        it — on the next paint. On ``/settings`` that is the dominant cost of an
        arrow press. Measured over 59 consecutive real cursor transitions, the
        title, the rule and the side pane produced BYTE-IDENTICAL ``Text`` on
        59/59 of them, so all of that work was thrown away and repainted
        identically (``docs/settings-keypress-profile.md`` §5.2). Eliding those
        no-op updates measured 12-16% of a press at 96 rows.

        THE COMPARISON KEY IS THE WHOLE CORRECTNESS ARGUMENT, and it is why the
        theme epoch is in it. Rich ``Text`` equality covers the plain string and
        the spans, which is what rasterises — but a THEME SWITCH can change what
        this widget paints without changing the ``Text`` at all, because the
        surface's own ``$lo-*`` styling comes from the stylesheet rather than
        from the content. Comparing content alone would leave a stale frame on
        screen across a theme change. ``theme_mod.get_theme_epoch()`` exists for
        exactly this and is bumped by every ``set_theme``.

        Structural equality, never identity: the painters build a fresh ``Text``
        every time, so an ``id()`` key would never match and this would elide
        nothing. Kept here rather than in each painter so all five surfaces
        answer the question the same way.
        """
        epoch = theme_mod.get_theme_epoch()
        if self._painted is not None:
            last_content, last_epoch = self._painted
            if last_epoch == epoch and last_content == content:
                return False
        # The Text is stored as handed over. The painters treat a composed row
        # as immutable once painted (none of them mutates a `Text` it has
        # already given to a widget), so holding the reference is safe and
        # copying it on every paint would pay back part of what this saves.
        self._painted = (content, epoch)
        self.update(content, layout=layout)
        return True

    def forget_painted(self) -> None:
        """Drop the elision key, so the next update always paints.

        For the cases where the CONTENT is unchanged but the rasterisation is
        not — a resize, or anything that invalidates Textual's own caches
        underneath this widget.
        """
        self._painted = None


class _ListStatic(_ChromeStatic):
    """The settings list, rasterised ONE ROW AT A TIME and cached per line.

    WHY THIS EXISTS — the dominant cost of an arrow press
    ====================================================

    This widget is pinned to ``height = len(rows)`` so the scroll container has
    something to scroll (see ``SettingsView._paint_list``). Textual's default
    content path rasterises ``self.size`` — i.e. ALL N lines — inside
    ``Widget._render_content``, caches them wholesale, and ``Static.update``
    invalidates that cache in full. So repainting a 14-line viewport in which
    TWO lines changed re-rasterised all 96 of them, every keypress. Measured by
    intercepting ``Visual.to_strips``: exactly 96.0 lines/press at 96 rows and
    218.0 at 218 (``docs/settings-keypress-profile.md`` \u00a75.1). The same 14-line
    draw cost 179x more after an ``update()`` (0.020 -> 3.535 ms), 337x at 218
    rows, and the whole operation was 48-51% of a press.

    The cost was therefore LINEAR IN ROW COUNT, ~30 µs per row per keypress,
    which is what made it block the Hotkeys section: another ~60 rows would
    have added ~1.8 ms of widget time to every arrow press on a page the
    operator already called laggy.

    HOW
    ---

    ``render_line`` is overridden outright, so ``_render_content`` — the
    full-height path — is never reached. Each row is rasterised on demand and
    kept in a per-line cache, and :meth:`set_rows` invalidates only the lines
    whose composed ``Text`` actually changed. A cursor move dirties two lines
    (the row the cursor left and the one it arrived on) and Textual asks for
    the viewport's worth of lines, so a press rasterises 2 rather than N. The
    profile measured 97.9% of line strips reusable at 96 rows and 99.1% at 218,
    which is the reuse this banks.

    Rasterising a row alone is byte-identical to rasterising it as part of the
    block: the rows are composed with ``no_wrap`` and each is truncated to the
    list width before it gets here, so no row's rendering depends on its
    neighbours. That is asserted in ``test_settings_repaint_cost`` against the
    whole-render output rather than assumed.

    WHAT INVALIDATES THE CACHE
    --------------------------

    * a row's composed ``Text`` differing from the one cached for that line
      (covers selection, hover, an edit, a config write, an expansion —
      everything that changes ink or text, because all of it arrives here as a
      different ``Text``);
    * a change of WIDTH, which changes what a strip is;
    * a THEME switch (``theme_mod.get_theme_epoch()``), because the widget's own
      base style feeds ``to_strips`` without passing through the row ``Text``;
    * a change in the number of rows, which reshapes the widget.

    The one-row-per-line contract is preserved exactly — ``_index_at`` maps a
    click's y to ``_rows[y]`` and the cursor indexes the same list, so this
    changes only WHEN a line is rasterised, never which line is where.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        #: Composes line ``y``. Set by the page; see :meth:`set_source`.
        #: NOT named `_compose`: `Widget._compose` is Textual's own child-
        #: mounting coroutine, and shadowing it breaks mounting with a
        #: TypeError raised from inside the framework (AGENTS.md, "Do not
        #: shadow Textual's API").
        self._row_source: Callable[[int], Text] | None = None
        self._row_count = 0
        self._row_cache: dict[int, Text] = {}
        self._line_cache: dict[int, Strip] = {}
        #: ``(width, theme epoch, base style)`` the cached strips were
        #: rasterised at. The base style is in here rather than only the epoch
        #: because this widget discards Textual's own invalidation signal —
        #: see :meth:`render_line`. ``None`` is the "nothing cached yet" style,
        #: which no resolved style equals.
        self._line_key: tuple[int, int, Style | None] = (-1, -1, None)

    def set_source(
        self, compose: Callable[[int], Text], count: int, dirty: Sequence[int | None]
    ) -> None:
        """Point the widget at the page's row composer for this paint.

        ``compose(y)`` returns the ``Text`` for line ``y`` and is called ONLY
        for the lines Textual actually asks to paint, which is what keeps
        ``_row_text`` off the 82 rows that are not on screen. ``dirty`` names
        the lines whose CONTENT may have changed since the last paint (the row
        the cursor left, the one it arrived on, a hover); every other line keeps
        its cached ``Text`` and its cached strip.

        Deliberately NOT ``Static.update``: that invalidates every line, which
        is the cost this class exists to avoid.
        """
        self._row_source = compose
        width = self.size.width

        if count != self._row_count:
            # The widget's shape changed (an expansion opened, a chain was
            # deleted). Every line below the change has moved, so nothing is
            # reusable by line number and the height itself has to be relaid.
            self._row_count = count
            self._row_cache.clear()
            self._line_cache.clear()
            self.refresh(layout=True)
            return

        # `None` is a real member of `dirty`: `_hovered` is None when the
        # pointer is off the list, and -1 is "nothing painted yet".
        changed = [index for index in dirty if index is not None and 0 <= index < count]
        if not changed:
            return
        for index in changed:
            self._row_cache.pop(index, None)
            self._line_cache.pop(index, None)
        # `layout=False`: the row count and therefore the widget's height are
        # unchanged here by construction, so a layout pass would re-measure the
        # whole page to paint two lines.
        self.refresh(*(Region(0, index, width, 1) for index in changed), layout=False)

    def invalidate_lines(self) -> None:
        """Drop every cached row and strip: for a resize or a theme change."""
        self._row_cache.clear()
        self._line_cache.clear()

    def _row(self, y: int) -> Text:
        """The composed ``Text`` for line ``y``, composing it if need be."""
        cached = self._row_cache.get(y)
        if cached is not None:
            return cached
        row = Text() if self._row_source is None else self._row_source(y)
        self._row_cache[y] = row
        return row

    def render_line(self, y: int) -> Strip:
        """One rasterised row, from the cache when it is still valid.

        Overriding this is what keeps ``Widget._render_content`` — which
        rasterises the widget's FULL height — off the keypress path entirely.
        """
        width = self.size.width
        # THE RESOLVED BASE STYLE IS PART OF THE KEY, not just the theme epoch.
        #
        # This override throws away `_dirty_regions` below, which is Textual's
        # own "your styles changed, re-render" signal (`Widget._set_dirty`
        # populates it on ANY style invalidation: a class add/remove, a
        # pseudo-class like `:focus` or `:hover`, an inline `styles.*`
        # assignment, a stylesheet reparse). A key of (width, epoch) covers only
        # two of those causes, so every other one was silently swallowed and the
        # stale strip returned.
        #
        # Keying on `visual_style.rich_style` — the style the strips are
        # actually measured against — closes that gap at the point it matters:
        # whatever the CAUSE of the invalidation, if it changed what a strip
        # would look like, the key moves. That keeps this widget honest about
        # the framework's invalidation protocol rather than opting out of it,
        # which is what makes it safe for the next person to add a `:focus`
        # rule to `.settings-view-list` and simply have it work.
        #
        # `rich_style` is hashable and Textual memoises it against
        # `styles._cache_key`, so this is a cache-key comparison and not a
        # restyle per line; measured at zero cost (61.0/2.0/2.0/0.0 per press,
        # byte-identical to the narrower key).
        key = (width, theme_mod.get_theme_epoch(), self.visual_style.rich_style)
        if key != self._line_key:
            # Width, theme or base style moved under the cache, so BOTH caches
            # are dropped — a strip is only meaningful at the width it was
            # measured for, and a composed row carries the theme's inks, so
            # re-rasterising a kept `Text` would put the old colours in a new
            # frame. Clearing only `_line_cache` (as this did) left that half
            # inert: it re-rasterised from exactly the `Text` it already had.
            #
            # WHAT THIS BRANCH DOES AND DOES NOT DO, since the distinction is
            # easy to misread: dropping the row cache lets the rows be RE-COMPOSED,
            # but the recomposition runs the `compose` closure `_paint_list`
            # last installed, which captured its `_RowStyles` bundle. So an
            # epoch bump on its own does not re-ink — measured. The re-inking
            # comes from the repaint the theme change triggers, which builds a
            # fresh bundle. This branch's job is narrower and still necessary:
            # to guarantee no strip measured under the OLD style survives into
            # the new frame. `invalidate_lines` clears the same pair for the
            # same reason.
            self._row_cache.clear()
            self._line_cache.clear()
            self._line_key = key
        # Textual's base implementation renders content when this is set; the
        # per-line cache above has already answered that question, so clearing
        # it keeps the set from growing one region per refresh forever. Safe
        # only because the key above now tracks the style those regions signal.
        self._dirty_regions.clear()

        cached = self._line_cache.get(y)
        if cached is not None:
            return cached

        if y >= self._row_count or width <= 0:
            # Past the last row: the pinned height can exceed the rows during
            # the frame between a shrink and its layout.
            return Strip.blank(width, self.visual_style.rich_style)

        strips = Visual.to_strips(
            self,
            visualize(self, self._row(y), markup=self._render_markup),
            width,
            1,
            self.visual_style,
        )
        strip = strips[0] if strips else Strip.blank(width, self.visual_style.rich_style)
        # `apply_offsets(0, y)` is what makes a row rasterised ALONE identical to
        # the same row rasterised as line `y` of the whole block. Textual stamps
        # every segment with a `meta={"offset": (x, y)}` giving its position in
        # the content, and the compositor reads it back in `get_widget_at` to
        # answer "what is under the pointer" — a per-row render would otherwise
        # stamp every row with y=0 and report the wrong content offset. Verified
        # segment-for-segment against the full-height render over all 96 rows,
        # not assumed; the equality is asserted in `test_settings_repaint_cost`.
        strip = strip.apply_offsets(0, y)
        self._line_cache[y] = strip
        return strip

    def rendered_text(self) -> Text:
        """The whole list as one ``Text`` — for tests and `render_lines_for_test`.

        The widget holds its content as one ``Text`` PER ROW, which is what
        makes per-line caching possible; the page's assertable view of itself
        is still the joined block, so it is reassembled here rather than kept
        as a second copy that could drift.
        """
        joined = Text(no_wrap=True, overflow="ellipsis")
        for index in range(self._row_count):
            if index:
                joined.append("\n")
            joined.append_text(self._row(index))
        return joined


class SettingsCapture(Message):
    """The page is entering or leaving hotkey CAPTURE mode.

    A message rather than a direct ``self.app`` poke for the reason every other
    page→app signal here is one: the page must not reach across into the app's
    internals, and the app is the only thing that can disarm its own bindings
    (``check_action``). ``capturing`` False is sent on every exit route,
    including the ones the page did not choose.
    """

    def __init__(self, capturing: bool) -> None:
        super().__init__()
        self.capturing = capturing


class SettingsViewDismissed(Message):
    """The page's ``esc`` hint was clicked. The app owns leaving the mode.

    A DEDICATED message (not the org chart's or the subagent view's) so the
    app's Esc-chain routes the click to ``_close_settings_view`` — reusing
    another mode's message would hit a handler that does not own this widget.
    """


class SettingsGateRoute(Message):
    """The owner's answer to a routed approval-default change.

    Posted back to the settings page rather than painted by the app because the
    page HIDES the transcript the owner's receipt lands in (`_open_settings_view`)
    — a success or refusal the user cannot see is the two-truths split this
    message exists to close (UX round 1, U1). ``ok`` is the owner's own verdict
    (`tool approvals: auto` at the head of its receipt), never the local write's
    success, so a refusal can never be painted as a save.
    """

    def __init__(self, ok: bool, text: str) -> None:
        super().__init__()
        self.ok = ok
        self.text = text


class SettingsChanged(Message):
    """A setting was written. Carries the key so the app can react live.

    The app applies the handful of settings that have an immediate effect on a
    RUNNING session (the theme, in particular) rather than the page doing it:
    the page knows how to store a value, the app knows what a value means to
    the surfaces already on screen, and putting both here would make this
    widget import half the app.
    """

    def __init__(self, key: str, value: Any) -> None:
        super().__init__()
        self.key = key
        self.value = value


class SettingsPreview(Message):
    """A setting is being TRIED ON. Nothing has been stored (#440 §3).

    A separate message from :class:`SettingsChanged` on purpose, and the
    separation is the safety property rather than a tidiness one.
    ``SettingsChanged`` means "this value is now in config.yml, bring the live
    surfaces into line with the file"; this one means "paint as if, and expect
    to be told to put it back". Collapsing the two would give the app one
    handler that cannot tell a durable value from a transient one, and the
    first edit that made the handler persist something — cache a value, write a
    marker, tell another subsystem — would silently make previews permanent.

    Carries the same ``(key, value)`` shape so the app's live-apply code is
    reachable by both, without either being able to reach the other's job.
    """

    def __init__(self, key: str, value: Any) -> None:
        super().__init__()
        self.key = key
        self.value = value


#: What the page says when ITS OWN write could not loosen a gate this process
#: does not hold (UX round 1, U1), as a SHED LADDER walked longest-first.
#:
#: The alert is a sole-content line on a widget that CLIPS rather than wraps
#: (`.settings-view-detail` is one row tall at every size, measured), so a string
#: handed over whole is REMOVED rather than shortened. The first cut appended the
#: sentence raw: at 60 columns the frame ended on a bare `/approvals auto`, and at
#: 44 it ended on a dangling em dash with the route gone entirely and no `…` to
#: say anything had been dropped (design round 2, D4; UX round 2, U8; agent
#: review round 2, nit). The rungs therefore drop the FACT before the REMEDY —
#: the page's own rule for this line, the same reason `_rejection_render` sheds a
#: value and never its advice — and the floor MARKS a cut instead of hiding it.
#:
#: Cell counts are against `_detail_width()`: 74 at 80x24, 54 at 60x24, 38 at
#: 44x20. Rung 2 (54) is what a 60-column footer shows, rung 3 (26) is what
#: survives 44 — the widths where the row help has already shed to its clause.
#: A function rather than a tuple so the rungs resolve at paint, in the live
#: language. The English widths are 61 / 41 / 26 cells; the catalogue context
#: caps (`maxCells`) are 61 / 54 / 26, each rung's real slot.
def _gate_kept_alert_rungs() -> tuple[str, ...]:
    command = "/approvals auto"  # i18n: ignore slash command
    return (
        _t_chrome(_svc.gate_kept_long(command=command)),
        _t_chrome(_svc.gate_kept_medium(command=command)),
        _t_chrome(_svc.gate_kept_short(command=command)),
    )


class SettingsView(Vertical):
    """The page: title, a rule, the settings body, a side pane, and the footer.

    Class-identified (see the module docstring). ``can_focus`` so the movement
    and edit keys land here rather than on the composer the mode made inert.
    """

    can_focus = True

    # -- live detail messages ----------------------------------------------
    # The page's own errors and notices are stored as the catalogue MESSAGE
    # (key + params), not the string it rendered to, and resolved on every
    # read — i.e. at paint. A rendered string froze the language in force when
    # the event fired: switch en→fr with a refusal on screen and the row kept
    # saying `could not save: E123` (PR #4405 review round 1, R1). Text that
    # arrives already rendered from ANOTHER owner (`settings_io` validation
    # copy, the gate owner's receipt) is stored as-is: this page does not own
    # its key. Every existing `self._error = "..."` / truthiness check keeps
    # working because the read side is always a `str`.
    @property
    def _error(self) -> str:
        return _live_text(self._error_src)

    @_error.setter
    def _error(self, value: str | Msg) -> None:
        self._error_src = value

    @property
    def _notice(self) -> str:
        return _live_text(self._notice_src)

    @_notice.setter
    def _notice(self, value: str | Msg) -> None:
        self._notice_src = value

    # Movement WRAPS on the arrows (a discrete, deliberate press) and CLAMPS on
    # page and wheel — the convention `session_picker` and `model_picker` both
    # follow, and the reason is the same: a scroll gesture that teleports to the
    # other end of the list reads as the list resetting itself.
    #
    # ctrl+p/ctrl+n as well as the arrows because every printable key belongs to
    # the filter (cf. session_picker.py), so the readline pair is the only other
    # way to move a hand that is already typing.
    #
    # Bindings are show=False: the footer hints are the visible affordance, the
    # same split every other mode in this app uses.
    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("ctrl+p", "move(-1)", "Up", show=False),
        Binding("ctrl+n", "move(1)", "Down", show=False),
        Binding("pageup", "section(-1)", "Previous section", show=False),
        Binding("pagedown", "section(1)", "Next section", show=False),
        Binding("home", "jump(0)", "First", show=False),
        Binding("end", "jump(1)", "Last", show=False),
        Binding("enter", "activate", "Change", show=False),
        # `space` is NOT an alias for `enter` any more (#440 §2.5). `enter` is
        # the exploratory key — the one a user presses to find out what a row
        # does — so it opens and never writes; `space` is the deliberate
        # in-place flip for a bool the user already knows. Everywhere else it
        # does exactly what `enter` does, so the accelerator adds one shortcut
        # rather than a second contract. The footer never advertises it, which
        # is what keeps discovery on the safe path.
        Binding("space", "toggle_bool", "Toggle", show=False),
        # left/right switch the side pane's tab. They do NOT move within a row:
        # every editable row here is either a list to expand or a field to type
        # into, so a horizontal cursor would have nothing to travel along.
        Binding("left", "pane(-1)", "Previous pane", show=False),
        Binding("right", "pane(1)", "Next pane", show=False),
        Binding("r", "reset", "Reset to default", show=False),
        Binding("escape", "leave", "Back", show=False),
    ]

    def __init__(self, manager: Any, *, section: str | None = None) -> None:
        super().__init__(classes="settings-view")
        #: The ConfigManager every read and write goes through. Held rather
        #: than re-derived per row: a fresh manager per read would re-parse
        #: config.yml on every repaint.
        #:
        #: Holding it is only safe because ``settings_io`` reloads the manager
        #: before every write (``_reload_before_write``). This instance is
        #: long-lived and ``set_config_value`` dumps the manager's whole
        #: in-memory snapshot, so without that reload a single row toggle here
        #: would write back a stale copy of the ENTIRE file and revert whatever
        #: ``/theme`` or another session changed while the page sat open
        #: (review round 1, B1). Do not add a write path that bypasses
        #: ``settings_io``.
        self._manager = manager
        #: The ``settings_io.SECTIONS`` name the palette asked the page to open
        #: on, applied in ``on_mount`` once the rows exist. Consumed once: a
        #: later repaint (a write, a resize) must not drag the cursor back to a
        #: section the user has since left.
        self._initial_section = section
        #: ``(policy, would-remove count)`` for the cleanup master row's detail
        #: clause; see ``_cleanup_preview_count``.
        self._cleanup_preview_cache: tuple[Any, int] | None = None
        #: Rows are rebuilt from the registry on every repaint (cheap: it is a
        #: tuple walk) so a write is reflected without a second bookkeeping
        #: path that could disagree with the config.
        self._rows: list[_Row] = []
        self._selected = 0
        #: Where the LATEST programmatic body scroll is headed while it waits
        #: for the refresh it was deferred to, and the generation that owns
        #: it. See :meth:`_scroll_body_to` for why the movers must decide
        #: against this rather than the applied offset.
        self._scroll_pending_y: int | None = None
        self._scroll_generation = 0
        #: Whether the detail band is currently rendering a WRAPPED two-line
        #: explanation (agent-messages rows on narrow terminals, D4). Tracked
        #: so the band's padding is touched only when the MODE flips — the
        #: detail repaints on every cursor move, and an unconditional style
        #: write would dirty the chrome each time.
        self._detail_two_line = False
        #: Rows the detail band is laid out with: the stylesheet's 2, or up to
        #: `_DETAIL_WRAP_MAX_ROWS` while a listed help wraps past two rows.
        #: Counted by `_chrome_rows` so the list and pane budgets give those
        #: rows up rather than overrunning the view (QA round 2, Q1).
        self._detail_rows = 2
        self._hovered: int | None = None
        #: Key of the row whose enum choices are expanded, or None. One at a
        #: time: two open dropdowns in a vertical list make the second one's
        #: choices read as the first one's.
        self._expanded: str | None = None
        #: A config change from another process arrived while a gesture held
        #: snapshot-seeded state (`reload_from_disk`); the next repaint after
        #: the gesture ends adopts it.
        self._reload_pending = False
        #: The row being text-edited, its buffer, and the last rejection. The
        #: error is held on the WIDGET rather than flashed as a notice because
        #: it has to survive the repaint that follows the rejected Enter — an
        #: error that scrolled away with the notice would leave the editor open
        #: with no statement of what was wrong with what is still in it.
        self._editing: str | None = None
        self._buffer = ""
        self._error = ""
        #: An INFORMATIONAL message for the detail row, kept apart from
        #: `_error` so the two can be inked differently. Same clear-on-move
        #: lifetime, because it answers a keypress and stops being true as soon
        #: as the cursor is somewhere else — but painting it in the danger ink
        #: said "you did something wrong" about a press the footer advertises
        #: (UX round 2, U16).
        self._notice = ""
        #: Whether the page's detail line owes the ALERT — the answer to an action
        #: that did NOT take effect for the thing the user aimed it at. Today
        #: exactly one case: a loosening written from this page while an attached
        #: runtime holds the gate, so the file changed and the running session did
        #: not (UX round 1, U1). Its own state rather than a rung on `_notice`
        #: because the ink differs (`_notice` is `faint`, 1.97:1 — the page's
        #: watermark rung, wrong for the only sentence that says the user's action
        #: did not land) and because the lifetime differs: it is consumed by the
        #: write that produced it and dies on the next cursor move. The TEXT is
        #: the ladder in `_gate_kept_alert_rungs`; a bool here means an empty
        #: alert cannot be confused with no alert.
        self._notice_alert = False
        #: Caret position INSIDE the buffer. The editor owns left/right/home/end
        #: while it is open (UX round 1, U2): unhandled they fell through to the
        #: page bindings and switched the read-only side pane mid-typing, and
        #: `home` discarded the edit and teleported the cursor to row 0. Fixing
        #: one character of a long endpoint otherwise costs retyping the tail.
        self._caret = 0
        #: What the editor was seeded with, so leaving a buffer the user never
        #: altered can skip the write entirely rather than rewriting the same
        #: value (see :meth:`_settle_edit`).
        self._edit_seed = ""
        #: Cascade editor state: which chain is open for hop editing, if any.
        self._chain: str | None = None
        #: The APPLIED value captured when a previewing expansion opened, or
        #: None when no preview is in flight. Restored on every exit route
        #: (:meth:`_revert_preview`) — the half of preview that makes it safe
        #: to offer at all, since a leaked preview leaves the app wearing a
        #: value its config file disagrees with (#440 §3).
        self._preview_before: str | None = None
        #: Whether this session has already explained a discarded edit. The
        #: model reverses a behaviour that shipped recently (moving off a row
        #: used to SAVE), so the first discard says so — and only the first, or
        #: the message crowds the detail row's real job of carrying errors
        #: (spec §7.4).
        self._discard_announced = False
        #: Chain key whose deletion has been asked for and not yet confirmed.
        #: `d` on a CHAIN row destroys every hop in it and immediate-write has
        #: no undo, so it asks first — a magnitude above `d` on a single hop,
        #: which is one line and cheap to retype (UX round 1, U5).
        self._confirm_delete: str | None = None
        self._pane = _PANE_TEAMS
        #: Read-only pane content, injected by the app (it owns the registries).
        self._teams: list[tuple[str, str, str]] = []
        self._agents: list[tuple[str, AgentFacts | str, str]] = []
        #: Provider login state, injected the same way and for the same reason.
        self._providers: list[tuple[str, str] | ProviderStateRow] = []
        #: The provider and model catalogues that feed the `hosting`/`model_name`
        #: suggestion dropdowns, injected by the app for the same reason the
        #: pane content is: the page never reaches into a registry or the
        #: credential store itself, so a repaint stays free of I/O (see `load`).
        #: `_provider_catalogue` is `(id, display_name)` in the app's registry
        #: order; `_model_catalogue` is the SAME `ModelRow` list `/model` is
        #: fed, so the two surfaces rank identically.
        self._provider_catalogue: list[tuple[str, str]] = []
        self._model_catalogue: list[ModelRow] = []
        #: Index of the highlighted row within the CURRENT suggestion list.
        #: Held on the widget beside the editor buffer/caret because the
        #: suggestions are derived from that buffer on every keystroke — a
        #: separate list would be a second source of truth that could disagree
        #: with "is an editor for a suggest key open and does it have matches".
        #: Clamped on every rebuild in `_suggest_rows`, since typing can shrink
        #: the list under the cursor.
        self._suggest_index = 0
        #: The hotkey row that is listening for a key, or ``None``. Mirrors
        #: ``_editing``: one row at a time, and the same "open, accept,
        #: cancel" contract — except that what the row is open FOR is a
        #: keypress rather than a buffer.
        #:
        #: While this is set the app has every binding disarmed (see
        #: ``OperatorApp.check_action``), so clearing it is not optional
        #: bookkeeping: a leaked capture leaves the app with no hotkeys at all,
        #: ctrl+c included. Every exit route goes through
        #: :meth:`_end_capture`, and the page's unmount is one of them because
        #: the mode is also torn down by paths the page never hears about (a
        #: session swap, a `/clear`) — the same reasoning
        #: `revert_preview_for_teardown` records for the theme preview.
        self._capture: _Capture | None = None
        #: Whether the dropdown has been explicitly DISMISSED for the open
        #: editor (a first Esc). This is the extra rung the Esc ladder needed:
        #: Esc closes the suggestions before it cancels the editor, so a user
        #: who opened the list to look at it can back out of it without losing
        #: the field. Reset to False the moment the buffer changes — typing
        #: is a request to filter, which means "show me the list again" — so the
        #: dismissal only suppresses the frame it was pressed on.
        self._suggest_dismissed = False

        # Every rendered surface is a `_ChromeStatic`, not a bare `Static`, so a
        # click or drag on the page names a row instead of arming a text
        # selection whose band bleeds across the rows (see `_ChromeStatic`). The
        # list is the one the bug report shows, but the title/rule/detail/pane
        # are chrome too — a drag that overshot the list onto any of them would
        # otherwise resume the same highlight there.
        self._detail = _ChromeStatic(classes="settings-view-detail")
        self._title = _ChromeStatic(classes="settings-view-title")
        self._rule = _ChromeStatic(classes="settings-view-rule")
        self._list = _ListStatic(classes="settings-view-list")
        self._body = ScrollableContainer(self._list, classes="settings-view-body")
        # NOT focusable. With it in the focus chain, one `tab` moved focus from
        # the page to this container, which owns the scroll keys — so the arrows
        # then scrolled the VIEWPORT while the cursor stayed where it was, with
        # no focus ring or any other cue that focus had moved. `enter` still
        # bubbled to the page, so a user looking at rows 24-37 with the cursor
        # stranded on row 1 pressed `enter` on the row they could see and opened
        # an editor on a row off screen, then wrote a setting they never chose
        # (UX round 3, U19). Same remedy and same reasoning as `todo_panel.py`
        # and `subagent_panel.py`: "the app looked correctly focused while every
        # keystroke went to a widget that does nothing with them". Mouse-wheel
        # scrolling does not require focus, so the list still scrolls with the
        # wheel, and `_scroll_to_selection` drives this container programmatically
        # rather than through focus.
        self._body.can_focus = False
        self._pane_view = _ChromeStatic(classes="settings-view-pane")
        self._columns = Horizontal(self._body, self._pane_view, classes="settings-view-columns")
        # Footer hints, same vocabulary and same shedding ladder as the org
        # chart's, so the two modes read consistently.
        self._move_hint = HintButton("↑↓", self._focus_self)
        self._enter_hint = HintButton("enter", lambda: self.action_activate())
        self._reset_hint = HintButton("r", lambda: self.action_reset())
        self._pane_hint = HintButton("←→", lambda: self.action_pane(1))
        # Shown ONLY while a suggestion dropdown is live, in place of `r`/`←→`
        # (which do nothing useful there). It advertises tab-completion — the
        # accelerator that was otherwise undiscoverable below ~140 cols, since
        # the inline row contract sheds it first (review round 1, D1/U1).
        # Clicking it completes the highlighted suggestion, the same action Tab
        # takes, so the footer stays a real affordance for a mouse user.
        self._tab_hint = HintButton("tab", self._complete_highlighted_suggestion)
        self._exit_hint = HintButton("esc", self._leave)
        self._hints = Horizontal(classes="settings-view-hints")
        self._title_text = Text()
        self._rule_text = Text()
        self._detail_text = Text()
        self._pane_text = Text()
        #: Live height-ladder flags, so `_pane_height` and `_paint_detail`
        #: read the same decision `_apply_height_ladder` just made rather
        #: than re-deriving it against a size that may not have settled.
        self._chrome_rule = True
        self._chrome_pad = True
        self._chrome_columns = True
        self._too_short = False
        #: ``(key, rows)`` from the last `_build_rows`, or None. Keyed on the
        #: inputs rather than invalidated by callers — see `_rows_key`.
        self._rows_cache: tuple[tuple[Any, ...], list["_Row"]] | None = None
        #: Cursor and hover as of the last `_paint_list`, so it can name the
        #: lines whose ink may have changed. -1 is "nothing painted yet", which
        #: is out of range and therefore ignored by `set_source`.
        self._painted_selected = -1
        self._painted_hovered = -1
        #: `_paint_token` as of the last `_paint_list`. None forces the first
        #: paint to compose every row.
        self._painted_token: tuple[Any, ...] | None = None

    # -- composition --------------------------------------------------------
    def compose(self):  # type: ignore[override]
        yield self._title
        yield self._rule
        with self._columns:
            yield self._body
            yield self._pane_view
        yield self._detail
        with self._hints:
            yield self._move_hint
            # Composed right after `↑↓` so the dropdown footer reads
            # `↑↓ suggestions · tab complete · enter save · esc` in that order —
            # footer hints paint in DOM order, so `leads` ordering alone can't
            # place it. Hidden (`display = False`) in every non-dropdown state,
            # so its compose position is invisible there.
            yield self._tab_hint
            yield self._enter_hint
            yield self._reset_hint
            yield self._pane_hint
            yield self._exit_hint

    def on_mount(self) -> None:
        # Focus lands here rather than at the app's open call: focus() on a
        # widget not yet in the focus chain is a silent no-op, which is the bug
        # the subagent view records — the advertised keys would go to the inert
        # composer. Repaint after focus so the first frame is the settled one.
        self._repaint()
        try:
            self.focus()
        except Exception:
            pass
        if self._initial_section is not None:
            # LAST, so the landing is what the first painted frame shows: a jump
            # before the repaint would be undone by the repaint's own scroll.
            self.focus_section(self._initial_section)
            self._initial_section = None

    def focus_section(self, name: str) -> bool:
        """Put the cursor on the first row of the section called ``name``.

        The palette's landing seam, and the same landing ``pagedown`` uses: the
        section's HEADER index, then the first selectable row at or after it.
        Returning ``False`` for an unknown (or currently hidden) section lets
        the caller open the page at its own position instead of pretending the
        jump happened.
        """
        for index, row in enumerate(self._rows):
            if row.kind == "header" and row.section is not None and row.section.name == name:
                self._select_after_index(index)
                return True
        return False

    def on_resize(self) -> None:
        # Drop every elision key BEFORE the repaint. `update_if_changed` and
        # the row cache both key on CONTENT, and a resize can leave content
        # identical while the rasterisation is not: the pane and the detail
        # line are budgeted against a width, and a Static that skipped its
        # update would keep strips measured for the old one. Cheap and total,
        # rather than reasoning per surface about which widths matter.
        self._invalidate_paint_caches()
        # The rule spans the page and the hints shed against a width only the
        # layout knows, so both are repainted on resize. Parking a 1-row
        # body on the selected setting has to wait until AFTER this
        # refresh: `_body.size.height` is still the previous layout's
        # during `on_resize`, so scrolling now at 17 rows (body about to
        # become 2) used the stale height of 1 and hid the section header
        # the extra row had just made room for.
        self._repaint()
        # Immediate, and `_scroll_to_selection` uses the DERIVED body
        # height rather than `_body.size` — during resize the child
        # size is still the previous layout, so a 16→17 grow would
        # scroll as if the body were still 1 row and hide the header
        # the extra row had just made room for.
        self._scroll_to_selection(immediate=True)

    # -- data ---------------------------------------------------------------
    def load(
        self,
        *,
        teams: Sequence[tuple[str, str, str]] = (),
        agents: Sequence[tuple[str, AgentFacts | str, str]] = (),
        providers: Sequence[tuple[str, str]] = (),
        provider_states: Sequence[ProviderStateRow] | None = None,
        provider_catalogue: Sequence[tuple[str, str]] = (),
        model_catalogue: Sequence[ModelRow] = (),
    ) -> None:
        """Point the page at the read-only content the app resolved for it.

        Teams, agents and provider state are RESOLVED BY THE APP (they read the
        session's registries and the credential store) and handed here already
        resolved as row snapshots, with agent facts deliberately unrendered.
        The page never reaches into a registry itself, which
        is what keeps a repaint free of I/O — the same split ``OrgChartView``
        makes when the app resolves the org tree and the widget only paints it.

        ``provider_catalogue`` and ``model_catalogue`` feed the Default
        provider / Default model suggestion dropdowns. They are resolved by the
        app from the SAME sources the `/provider` and `/model` surfaces use — the
        provider login registry and the model catalogue — so this page cannot
        drift into offering a second, parallel set of choices. Both default to
        empty: a host that supplies neither simply gets the old bare free-text
        editor on those two rows, which still saves any value.
        """
        # Legacy tuples are opaque display strings, even when their bytes look
        # like state codes. Explicit coded input (including an empty sequence)
        # owns the snapshot; mixing it with nonempty legacy input is ambiguous.
        if provider_states is not None and providers:
            raise ValueError("providers and provider_states cannot be combined")
        self._teams = list(teams)
        self._agents = list(agents)
        self._providers = list(provider_states) if provider_states is not None else list(providers)
        self._provider_catalogue = list(provider_catalogue)
        self._model_catalogue = list(model_catalogue)
        self._repaint()

    def set_teams(self, teams: Sequence[tuple[str, str, str]]) -> None:
        """Replace ONLY the team rows and repaint.

        Why a narrow setter rather than calling :meth:`load` again: team rows
        are handed over already resolved to display strings (member count,
        alias label, "no description" fallback), so a live language switch
        must re-hand them or the Teams pane keeps the old language (PR #4508
        R1/Q1). ``load`` would also replace agents, provider state and both
        catalogues, which means re-resolving the credential store and model
        catalogue on every language change for rows that do not need it —
        agent facts are rendered at paint time, so they already follow the
        locale. Cursor, pane and expansion state are untouched; ``_repaint``
        clamps the selection exactly as it does for any other rebuild.
        """
        self._teams = list(teams)
        self._repaint()

    # -- rows ---------------------------------------------------------------
    def _rows_key(self) -> tuple[Any, ...] | None:
        """Everything :meth:`_build_rows` reads, as one comparable value.

        WHY A KEY RATHER THAN CACHE-INVALIDATION CALLS
        ==============================================

        The row list was structurally IDENTICAL on 59/59 consecutive cursor
        moves (``docs/settings-keypress-profile.md`` §5.2) — a cursor move
        cannot change the structure of the list, only which row is inked as
        selected — so rebuilding it on every press is pure waste. But the
        obvious cache, dropped by hand from each of the ~60 ``_repaint`` call
        sites, is exactly where a stale-row-list bug would live: one mutator
        that forgets to invalidate paints a list that no longer matches the
        config, and the cursor then writes to the wrong setting.

        So this derives a key from the INPUTS instead. If every input is equal,
        the output is equal, and no caller has to remember anything — a new
        mutator (or the queued Hotkeys section) is covered without touching this
        file. The rule for maintaining it is simply: anything ``_build_rows``
        reads must appear here.

        Returns ``None`` to mean "do not cache", which is how the suggestion
        dropdown is handled: its rows depend on the edit buffer, the highlight
        and a fuzzy ranking, and ``_suggest_rows`` also CLAMPS ``_suggest_index``
        as a side effect that the page depends on. Typing is not the path the
        operator reported as laggy, so that state simply rebuilds every paint
        rather than being modelled here and risked.
        """
        if self._suggest_key() is not None:
            return None
        chains = settings_io.read_chains(self._manager)
        # The cascade's structure is its chains, plus which one is open, plus
        # whether the stored value is malformed (that decides the empty-state
        # row's text).
        cascade = tuple(
            (setting.key, self._cascade_is_malformed(setting))
            for setting in settings_io.SETTINGS
            if setting.kind is Kind.CASCADE
        )
        # The EXPANDED setting's choices, because a registry-sourced enum
        # (`tui.theme`) resolves its members dynamically through
        # `choices_source` — the count is what decides how many rows it adds.
        expanded_choices = 0
        if self._expanded is not None:
            setting = settings_io.resolve_key(self._expanded)
            if setting is not None:
                expanded_choices = len(_choices_for(setting))
        return (
            # The registry itself: the queued Hotkeys section adds rows to it,
            # the profiling harnesses inflate it, and the agent-messages section
            # is DYNAMICALLY absent until this process has observed an eligible
            # state (§5.6; see ``team_bridge.availability``) — anything
            # ``_build_rows`` reads must appear here, and that visibility is
            # read there.
            len(settings_io.SETTINGS),
            len(settings_io.SECTIONS),
            # The registry's copy is re-materialised in place on a locale move,
            # so the row list built under one locale must not survive into the
            # next: the row COUNT is often identical and every other key here
            # can be too, which would paint the old language until a mutator
            # happened to change something (QA round 1, Q2).
            active_locale(),
            bridge_availability.section_visible(
                bridge_availability.BRIDGE_SECTION, self._manager.config_dir
            ),
            self._editing,
            self._expanded,
            expanded_choices,
            # A language choice's capability note is WRAPPED to the list
            # width, so the row COUNT depends on it. Without this key a
            # resize would paint a stale wrap from the old width.
            self._list_width(),
            self._chain,
            tuple(sorted((name, tuple(hops)) for name, hops in chains.items())),
            cascade,
        )

    def _rows_for_paint(self) -> list["_Row"]:
        """The row list for this paint, rebuilt only when an input changed.

        Wraps :meth:`_build_rows` rather than memoising inside it, so the
        builder keeps its single responsibility and "was the list rebuilt?"
        stays a question about calls to it — which is exactly what the G4
        regression guard counts.

        The rows are treated as IMMUTABLE once built (nothing in this module
        mutates a ``_Row`` in place; ``_Row`` carries ``__slots__`` and is only
        ever constructed), which is what makes handing the same list back on a
        hit safe rather than a shared-mutable-state bug.
        """
        key = self._rows_key()
        if key is None:
            # Un-cacheable state (an open suggestion dropdown); see `_rows_key`.
            self._rows_cache = None
            return self._build_rows()
        if self._rows_cache is not None and self._rows_cache[0] == key:
            return self._rows_cache[1]
        rows = self._build_rows()
        self._rows_cache = (key, rows)
        return rows

    def _build_rows(self) -> list["_Row"]:
        """The flat row list the cursor travels, rebuilt from the registry.

        Flat rather than a tree, because a cursor that had to know whether it
        was on a header, a setting, or a choice would need three movement rules;
        one list with a ``selectable`` flag needs one. Headers are rows so
        PgUp/PgDn has something to land on and so a section's scope tag has a
        row to live on.

        Call :meth:`_rows_for_paint` from a paint: this is the REBUILD, and on a
        pure cursor move there is nothing to rebuild.
        """
        rows: list[_Row] = []
        for section in settings_io.SECTIONS:
            if not bridge_availability.section_visible(section.name, self._manager.config_dir):
                # §5.6: a dynamically-gated section (agent messages) is ABSENT —
                # no header, no rows, nothing to land on — until this process
                # has observed an eligible state. The availability record is
                # written by the status discipline's boundary reads
                # (``team_bridge.availability``); a process that never read
                # shows nothing, which is the fail-closed direction.
                continue
            rows.append(_Row(kind="header", section=section))
            for setting in settings_io.settings_for(section.name):
                rows.append(_Row(kind="setting", setting=setting))
                if self._editing == setting.key and setting.key in _SUGGEST_KEYS:
                    # The suggestion dropdown renders as its own unselectable
                    # rows directly UNDER the edited setting, the same place the
                    # enum expansion and the cascade's hops sit. `_suggest_rows`
                    # returns `[]` unless a dropdown should actually show (an
                    # open suggest editor, not dismissed, with matches), so this
                    # is a no-op on every other row and on a custom value the
                    # catalogue does not match.
                    rows.extend(self._suggest_rows())
                if setting.kind is Kind.CASCADE:
                    rows.extend(self._cascade_rows(setting))
                elif self._expanded == setting.key:
                    # `_choices_for`: a registry-sourced enum (tui.theme)
                    # declares no static choices, so `choices` would expand to
                    # an empty group and read as the expansion having failed —
                    # and a BOOL declares none at all, since its value space is
                    # synthesised rather than registered (see `_choices_for`).
                    for choice in _choices_for(setting):
                        rows.append(_Row(kind="choice", setting=setting, choice=choice))
                        if _description_needs_its_own_rows(setting, choice):
                            # The language row's Urdu capability note and the
                            # auto mode's exemption are longer than their slot,
                            # and single-line fitting turned the first into
                            # "Terminal: best ef…" — dropping the caveat.
                            # Unselectable rows keep one line per index while
                            # showing the whole sentence.
                            rows.extend(_note_rows(choice.description, self._list_width()))
        return rows

    def _cascade_rows(self, setting: Setting) -> list["_Row"]:
        """The failover cascade's two levels: a row per chain, then its hops.

        Hops are only listed for the OPEN chain. A cascade with four chains of
        five hops would otherwise put twenty rows in the middle of the settings
        list, burying every section below it — the same reason the enum choices
        are an expansion rather than always-on.
        """
        rows: list[_Row] = []
        chains = settings_io.read_chains(self._manager)
        if not chains:
            # A cascade the page cannot read says WHY it shows nothing, and
            # names the key that fixes it. Without this the only signal a #440
            # victim got was `no cascade configured` under a value column
            # showing their repr, and nothing on the page ever admitted the
            # stored value was broken (UX round 1, U2). Same predicate as the
            # value column and as `action_reset`, so the three cannot drift.
            # Resolved at build: the row cache keys on `active_locale()`, so a
            # language change rebuilds this row rather than reusing its text.
            text = (
                _t_chrome(_svc.cascade_malformed(key="r"))
                if self._cascade_is_malformed(setting)
                else _t_chrome(_svc.cascade_empty())
            )
            rows.append(_Row(kind="empty", text=text))
        for key, hops in sorted(chains.items()):
            rows.append(_Row(kind="chain", chain=key, setting=setting))
            if self._chain == key:
                for index, hop in enumerate(hops):
                    rows.append(_Row(kind="hop", chain=key, hop=hop, hop_index=index))
                rows.append(_Row(kind="hop_add", chain=key))
        rows.append(_Row(kind="chain_add", setting=setting))
        return rows

    def _cascade_is_malformed(self, setting: Setting) -> bool:
        """Whether the cascade's STORED value is not a mapping at all.

        `read_chains` answers ``{}`` for both "unset" and "unreadable", so it
        cannot tell those apart — and they are different things to say to a
        user. The raw read can: an unset key falls back to the setting's ``{}``
        default, while the #440 wreckage reads back as the ``str`` that was
        written over it. THE one predicate for that state, shared by the row
        painter, the empty-state line and ``action_reset``, because three
        copies of it would be three chances for the frame to contradict itself
        again (UX round 1, U1/U2).
        """
        return not isinstance(settings_io.read_setting(self._manager, setting), Mapping)

    def _selectable(self) -> list[int]:
        return [index for index, row in enumerate(self._rows) if row.selectable]

    def _current(self) -> "_Row | None":
        if 0 <= self._selected < len(self._rows):
            return self._rows[self._selected]
        return None

    # -- movement -----------------------------------------------------------
    def action_move(self, delta: int) -> None:
        """Move the cursor by ``delta`` selectable rows, CLAMPED.

        This page is the documented EXCEPTION to the repo's wrap-vs-clamp rule
        (AGENTS.md, "Wrapping vs clamping"), which has arrow keys wrap because a
        press is deliberate. That reasoning holds for a short picker, where the
        whole list is on screen and coming round is a shortcut to a row the user
        can already see. It does not hold here: the settings are a long,
        sectioned, SCROLLED list (60-odd rows against a viewport of 14 at
        100x30), so the bottom is a destination travelled to rather than a place
        stumbled onto, and wrapping teleported the reader from the section they
        were working in to the top of the page with the viewport jumping with
        them. Reported against v0.43.0: the bottom is expected to hold.

        Clamping also makes the page agree with ITSELF. The wheel
        (:meth:`_scroll_rows`) and paging (:meth:`action_section`) already
        clamp, so `down` and a wheel notch on the same last row disagreed about
        what the end of the list means — worse than either rule applied
        uniformly.
        """
        if not self._selectable():
            return
        # The row is remembered by IDENTITY and the list is re-derived AFTER
        # the settle, never before it. Under #440 movement no longer writes, so
        # this no longer guards a commit that inserts rows — but `_settle_row`
        # still rebuilds the list (an expansion closing drops its choice rows),
        # and an index snapshotted beforehand then names a row the user did not
        # ask for. Kept as the belt-and-braces the spec calls for: it costs
        # nothing and it guards a future structural change (review round 2,
        # U13). `_close_chain` resolves its target the same way.
        anchor = self._current()
        identity = anchor.identity if anchor is not None else None
        if not self._settle_row():
            return
        indices = self._selectable()
        if not indices:
            return
        position = self._position_of(identity, indices)
        self._selected = indices[min(max(position + delta, 0), len(indices) - 1)]
        # AFTER the cursor has landed: whether it left an open choice group is
        # a question only the destination answers, and the same arrow browses
        # within the group before it eventually leaves (invariant 8).
        self._land()

    def _position_of(self, identity: "tuple[str, str, int] | None", indices: list[int]) -> int:
        """Where the row with ``identity`` sits in the REBUILT selectable list.

        Falls back to the current index, then to the top, because a commit can
        make the anchor row stop existing entirely (an empty chain is dropped on
        write) and the movement still has to land somewhere real.

        The common fallback is the useful one: when the identity is gone but
        ``_selected`` is still selectable, the current index is returned and the
        move proceeds normally from where the user was. The top is the last
        resort, and under the clamp it is a genuine dead end \u2014 ``action_move(-1)``
        from position 0 does not move (review round 1, F4). That is accepted
        rather than papered over: both outcomes have already teleported the
        cursor away from the row the user was on, which is the real fault, and a
        wrap here would hide it by jumping to the bottom of a 60-row page.
        """
        if identity is not None:
            for position, index in enumerate(indices):
                if self._rows[index].identity == identity:
                    return position
        if self._selected in indices:
            return indices.index(self._selected)
        return 0

    def action_section(self, delta: int) -> None:
        """PgUp/PgDn jump to the next section header's first row, CLAMPED."""
        # The section the cursor is in is resolved by the header ABOVE it, so
        # it has to be captured before `_select_after` commits and rebuilds —
        # a commit that inserts chain rows moves every header index below it,
        # and paging then landed inside the chain just created rather than on
        # the next section (review round 2, U13). The header's own section is
        # the identity that survives the rebuild.
        headers = [index for index, row in enumerate(self._rows) if row.kind == "header"]
        if not headers:
            return
        current = max([index for index in headers if index <= self._selected] or [headers[0]])
        position = headers.index(current)
        # Clamped: paging past the last section should sit on the last section,
        # not wrap to the first. A page gesture is travel, and travel that
        # teleports across the whole document is how a reader loses their place.
        target = min(max(position + delta, 0), len(headers) - 1)
        # ...but the LAST section is not the last row, and paging has to be able
        # to reach the end the other gestures reach. Held `down` and `end` both
        # finish on the final row; `pagedown` settled on the last section's
        # first row and stopped with five rows still below it, so the page had
        # two different answers for where it ends (UX round 1, U3). Once paging
        # can advance no further by section it finishes the journey to the last
        # row. `pageup` needs no counterpart: the first section's first row IS
        # the first selectable row, so travelling up already terminates there.
        if delta > 0 and target == position:
            indices = self._selectable()
            if indices and self._selected != indices[-1]:
                if not self._settle_row():
                    return
                indices = self._selectable()
                if indices:
                    self._selected = indices[-1]
                    self._land()
            return
        wanted = self._rows[headers[target]].section
        if not self._settle_row():
            return
        rebuilt = [index for index, row in enumerate(self._rows) if row.kind == "header"]
        landing = next(
            (index for index in rebuilt if self._rows[index].section is wanted),
            rebuilt[min(target, len(rebuilt) - 1)] if rebuilt else None,
        )
        if landing is None:
            return
        self._select_after_index(landing)

    def action_jump(self, to_end: int) -> None:
        if not self._selectable():
            return
        if not self._settle_row():
            return
        # Re-derived after the cursor has landed, for the reason `action_move`
        # records: closing an expansion DROPS its choice rows, so the ends of
        # the list move even though movement itself no longer writes.
        indices = self._selectable()
        if not indices:
            return
        self._selected = indices[-1] if to_end else indices[0]
        self._land()

    def _land(self, *, scroll: bool = True) -> None:
        """Settle an expansion AFTER the cursor has landed, then paint.

        The counterpart every mover that can leave a choice group has to call.
        `_settle_row` runs BEFORE the cursor moves so an arrow can still browse
        inside an open group; whether the destination is still inside that group
        is a question only the landing answers. `action_move` and `on_click`
        already did this; `action_jump` / `action_section` did not, so `end`
        from a previewed theme left `_expanded` set, the live theme unrestored,
        and `esc` teleporting back into the group instead of leaving (review
        round 1, C1 / U1).

        ``scroll`` is False for a click: a click names a row the user is already
        looking at, and recentring under the pointer is the jump `on_click`
        documents as not belonging here.
        """
        self._settle_expansion()
        self._preview_choice()
        self._repaint()
        if scroll:
            self._scroll_to_selection()

    def _select_after(self, header_index: int) -> None:
        """Put the cursor on the first selectable row at or after a header."""
        if not self._settle_row():
            return
        self._select_after_index(header_index)

    def _select_after_index(self, header_index: int) -> None:
        """Land on the first selectable row at or after an ALREADY-VALID index.

        Split from :meth:`_select_after` so a caller that has re-resolved the
        header itself after a commit does not commit a second time.
        """
        for index in range(header_index, len(self._rows)):
            if self._rows[index].selectable:
                self._selected = index
                break
        self._land()

    def action_pane(self, delta: int) -> None:
        """←/→ switch the read-only side pane between teams and agents.

        Inert when the pane is hidden (a narrow terminal): switching a tab
        nobody can see would be a keypress with no visible effect, which reads
        as the key being broken rather than as the pane being absent.
        """
        if not self._pane_fits():
            return
        # Disarms a pending delete for the reason `action_activate` records: a
        # key the footer advertises that is not `d` or `esc` cancels the ask.
        self._confirm_delete = None
        panes = [_PANE_TEAMS, _PANE_AGENTS]
        # CYCLES, and stays cycling while the list movement above clamps. This
        # is not the same gesture: two tabs, both labelled and both on screen,
        # are a closed cycle rather than a list with ends — there is no "bottom"
        # to travel to and nothing scrolls, so `→` on the last tab has no
        # meaning other than the first one. Clamping it would make the second
        # press of a two-tab toggle silently dead, which is the stuck key the
        # wrap convention exists to avoid. The clamp on `action_move` is about
        # losing your place in a long scrolled list; neither term applies here.
        position = (panes.index(self._pane) + delta) % len(panes)
        self._pane = panes[position]
        self._repaint()

    def _scroll_to_selection(self, *, immediate: bool = False) -> None:
        """Keep the cursor row inside the scrolled viewport.

        The body is a ScrollableContainer around ONE painted Static, so there
        is no child widget to call ``scroll_visible`` on — the offset is
        computed from the row index directly. Guarded because the container has
        no size until it is laid out, and a first movement before layout would
        divide by a zero height.

        This is the CURSOR's claim on the viewport, and it runs from a key that
        moved the cursor, or from :meth:`_reveal_cursor` before a key acts on
        one. The wheel has its own claim and the two are kept apart on purpose —
        see :meth:`_scroll_rows`.

        ``immediate`` applies the move now rather than on the next refresh.
        Callers that only MOVE the cursor can leave it deferred, because the
        next frame carries both the new cursor and the new offset. A caller that
        is about to WRITE needs it now, so the reveal is ordered before the
        write rather than merely painted in the same frame — see
        :meth:`_reveal_cursor`.
        """
        height = self._body_rows()
        if height <= 0:
            return
        offset = self._body_offset_y()
        # The cursor's claim is on its whole VISUAL UNIT, not on its one line.
        # Some settings carry an ATTACHED trailing row that only makes sense
        # beside the row it belongs to — today the cascade's `empty` line, which
        # is the page's only statement of WHY a value looks wrong and how to fix
        # it (`malformed cascade — press r to clear it`). Scrolling that line off
        # the bottom leaves a user staring at the broken row with the
        # explanation one keypress away and no sign it exists, which is the same
        # "the frame contradicts itself" defect the malformed-cascade work was
        # for (UX round 1, U1/U2) reopened through the scroll model.
        #
        # It is computed rather than declared per row because the trigger is
        # positional: this reappeared only when PR #533's `Usage-aware account
        # pick` and PR #532's `Anthropic 1h cache above` rows both landed above
        # the cascade and pushed its warning from body index 15 to 16 — one line
        # past a 16-row fold. Neither PR touched this page. Any future row added
        # anywhere above an attached pair would re-break it the same way, so the
        # unit is derived from the row list every time instead of from
        # coordinates that were only ever true at one list length.
        bottom = self._attached_bottom(self._selected)
        # Scroll far enough to show the row's own SECTION HEADER, not just the
        # row. Headers are unselectable, so travelling to the first row of the
        # page settled at `scroll_y=1` with the `Model` header one line off the
        # top edge: a highlighted row whose section title is missing and a
        # scrollbar thumb not quite at the start of its track. The bottom end
        # reads as arrival and the top did not, and the clamp is what made
        # users dwell there long enough to notice (UX round 1, U1). Only the
        # contiguous run of headers directly above the row is included, so this
        # reveals the row's own title and never scrolls past unrelated content.
        #
        # SKIPPED when the body is a single row. Including the header then
        # parks the viewport on the header and clips the selected setting —
        # at 16 rows that is the whole body, so the page would still show
        # chrome and no setting, which is #431 with a header in the blank
        # band. The selected row wins; the header returns the moment there
        # is a second body row to hold it.
        top = self._selected
        if height > 1:
            while top > 0 and self._rows[top - 1].kind == "header":
                top -= 1
        if top < offset:
            self._scroll_body_to(top, immediate=immediate)
        elif bottom >= offset + height:
            # The SELECTED row still wins when the unit is taller than the
            # viewport: an explanation painted without the row it explains is
            # the same orphan in the other direction. `max` with the selected
            # row's own bottom-anchor is what keeps this a no-op whenever the
            # attached row already fits, so a page that was fine does not move.
            target = max(bottom - height + 1, 0)
            target = min(target, self._selected)
            self._scroll_body_to(target, immediate=immediate)

    def _body_offset_y(self) -> int:
        """The body offset the NEXT frame will show: a pending move, else the applied one."""
        if self._scroll_pending_y is not None:
            return self._scroll_pending_y
        return self._body.scroll_offset.y

    def _scroll_body_to(self, y: int, *, immediate: bool = False) -> None:
        """Move the body to ``y``, now or after the next refresh, newest move wins.

        WHY NOT ``scroll_to(immediate=False)`` DIRECTLY. Textual defers that to
        ``call_after_refresh`` and only then updates ``scroll_offset`` (and
        ``scroll_target_y``), so a second mover arriving before the refresh
        decided against the OLD offset. `end` then `home` in one batch was the
        visible case: `home` read 0, judged the top row already in view and
        scheduled nothing, then the queued `end` landed and left the cursor on
        the first row with the viewport on the last page (`305 == 0`, main
        run 44674031880). One `pilot.pause()` does not promise a refresh on a
        loaded runner, and a fast typist or a remote terminal batches keys the
        same way, so this was a product race the test merely exposed.

        The fix keeps the deferral (the next frame still carries cursor and
        offset together, and the body's virtual size after a repaint is only
        settled by that refresh) but records the destination so
        :meth:`_body_offset_y` answers from it, and tags each move with a
        generation so a superseded deferred move is dropped rather than applied
        over a newer one. An immediate move bumps the generation too, so a
        stale deferred move can never land after it either.
        """
        self._scroll_generation += 1
        generation = self._scroll_generation
        if immediate:
            self._scroll_pending_y = None
            self._body.scroll_to(y=y, animate=False, immediate=True)
            return
        self._scroll_pending_y = y

        def apply() -> None:
            if generation != self._scroll_generation:
                return
            self._scroll_pending_y = None
            self._body.scroll_to(y=y, animate=False, immediate=True)

        # On the BODY, as Textual's own deferred path does, so the move lands
        # after the same refresh it always did.
        self._body.call_after_refresh(apply)

    def _attached_bottom(self, index: int) -> int:
        """Last row index of the visual unit that starts at ``index``.

        An ATTACHED row is a non-selectable row painted directly under the row
        it describes, and it is part of that row's meaning rather than a
        neighbour — the cascade's ``empty`` line states why the value column
        looks the way it does and which key repairs it. The cursor cannot land
        on one (see :attr:`_Row.selectable`), so nothing else in the movement
        model would ever bring it on screen, and reading the broken row without
        it is how a #440 victim ends up with no explanation at all.

        Bounded by ``_ATTACHED_KINDS`` rather than by "not selectable", which is
        what keeps this from annexing unrelated content: a ``header`` belongs to
        the section BELOW it, and a ``suggest`` dropdown is its own browsable
        list. ``choice``/``hop`` groups are selectable and so are untouched here
        — an OPENED group is :meth:`_scroll_to_expansion`'s business, and two
        rules driving the same offset is the collision this page's scroll model
        already documents.
        """
        bottom = index
        for probe in range(index + 1, len(self._rows)):
            if self._rows[probe].kind not in _ATTACHED_KINDS:
                break
            bottom = probe
        return bottom

    def _reveal_cursor(self) -> None:
        """Bring the cursor into view BEFORE a key acts on it.

        The wheel moves the viewport and leaves the cursor behind
        (:meth:`_scroll_rows`), so the cursor can sit off screen while the user
        reads somewhere else. Under #440 a first ``enter`` on a resting row
        opens rather than writes, but the SECOND ``enter`` (or ``space`` on a
        bool, or ``r``) still mutates config, and without this those keys act
        on a row that is nowhere on screen: measured at 100x30, ``enter`` on an
        off-screen ``retry.enabled`` used to write config.yml and leave all 14
        painted rows byte-identical (UX round 1, U1). That is the same "acted
        on a setting they never chose" hazard the class docstring records for
        the focus slip (UX round 3, U19), reopened from a new direction by the
        scroll model.

        REVEAL, NOT INTERLOCK. The press still does what it says on the first
        try; it just scrolls the target into view first, so the action is one
        the user watches happen. An earlier revision made the first press
        re-centre and only the second act — that is a second, competing rule on
        the activate/commit paths the edit-mode redesign (#440) rewrites, and it
        broke 19 tests. This adds no rule to those paths at all: it moves the
        VIEWPORT, which is this page's own scroll concern.

        Applied ``immediate``, so the scroll is ordered BEFORE the action rather
        than landing in the same frame by luck — the assertion a regression test
        can actually make is "config bytes unchanged until the row is visible".
        A no-op when the cursor is already on screen, which is every press that
        does not follow a wheel gesture, so a click-then-enter never jumps.
        """
        self._scroll_to_selection(immediate=True)

    # -- activation ---------------------------------------------------------
    def action_activate(self) -> None:
        """``enter`` on the highlighted row: OPEN it, or accept what is open.

        The page's whole contract, in one method: *`enter` opens, `enter`
        accepts, `esc` cancels* (#440 §2.2). Every row kind is one of two
        shapes and the only difference is what "open" looks like — a value
        space you browse (bool, enum) opens a choice list, a value you type
        opens the inline editor, the cascade opens its own group. None of those
        writes. The write happens on the SECOND `enter`, on the thing the user
        chose, which is the only gesture on this page that changes config.yml.

        Bools reach here through the same door as enums since #440: `enter`
        used to toggle and store on one keystroke, which is the gesture pressed
        exploratorily, and `retry.enabled` or `web_fetch.allow_private` flipping
        because someone wanted to see what the row did is the complaint this
        redesign answers. :meth:`action_toggle_bool` keeps the fast path for a user
        who already knows the row.
        """
        row = self._current()
        if row is None:
            return
        # Show the user the row this is about to act on. The wheel can leave the
        # cursor off screen — see `_reveal_cursor`. Still required under the new
        # contract even though `enter` on a resting row no longer writes: the
        # SECOND `enter` accepts, and an accept the user cannot see is the same
        # hazard by one more keystroke. A no-op when the cursor is visible.
        self._reveal_cursor()
        # Any action that is not `d` or `esc` DISARMS a pending delete. The ask
        # was cleared by a cursor move and by `esc`, but not by a key acting on
        # the same row: `enter` toggled the chain open underneath a question
        # about deleting that chain, and a later `d` — pressed to look inside
        # before deciding — still deleted it (UX round 2, U18). The rule the
        # ask's own wording implies is "answered by `d` or `esc`, cancelled by
        # anything else".
        self._confirm_delete = None
        if self._editing is not None:
            self._commit_edit()
            return
        if row.kind == "choice" and row.setting is not None and row.choice is not None:
            # The cursor goes back to the SETTING row, not to the index the
            # choice occupied. A choice row stops existing when the expansion
            # collapses — the same hazard `_close_chain` documents for hops —
            # so the index left behind names whatever the rebuild put there:
            # picking the 34th theme left the cursor 34 rows away on an
            # unrelated setting two sections down, with `r default` lit on it
            # (UX round 2, U17). Harmless-looking on a 2-choice enum, which is
            # why it went unnoticed until `tui.theme` grew 35 members.
            owner = row.setting.key
            self._write(row.setting, row.choice.value)
            if self._error:
                # A REFUSED write must not keep the paint its preview applied,
                # or the app is left wearing a value config.yml does not have
                # and nothing on screen says so. The editor's own rejection
                # rule applies here too: the expansion stays open with the
                # reason, so the user can pick again.
                self._revert_preview()
                self._repaint()
                return
            # The write LANDED, so the previewed paint is now simply the stored
            # value: drop the capture without restoring it. Clearing rather than
            # reverting is the whole difference between accept and cancel.
            self._preview_before = None
            self._expanded = None
            self._repaint()
            self._select_setting_row(owner)
            self._repaint()
            self._scroll_to_selection()
            return
        if row.kind == "chain" and row.chain is not None:
            self._chain = None if self._chain == row.chain else row.chain
            self._repaint()
            # Reveal the hops, for the reason the enum expansion does: a chain
            # whose `▾` says open with nothing visible under it reads as the
            # press having failed.
            self._scroll_to_expansion()
            return
        if row.kind in ("hop", "hop_add", "chain_add"):
            self._begin_edit(row)
            return
        setting = row.setting
        if setting is None:
            return
        if self._refuse_locked_bridge(setting):
            # §5.6 F: the flow cannot resume, so the controls are view-only —
            # the refusal carries the state sentence. FIRST, because every
            # kind branch below (bool expansion included) would otherwise act.
            return
        if setting.kind in (Kind.BOOL, Kind.ENUM):
            # BOOL joins ENUM here (#440 §2.5). The old branch toggled and
            # stored on this keystroke, defending the saved click: "an expansion
            # that always shows the same two rows is a click the user pays for
            # every time". That reasoning holds only where the click is the
            # cost; the cost turned out to be that the exploratory press on a
            # bool changed the user's setup, and the expansion is not empty
            # ceremony — it names which value SHIPPED, which the collapsed row
            # never carried. `space` buys the saved keystroke back for anyone
            # who wants it.
            self._expanded = None if self._expanded == setting.key else setting.key
            if self._expanded is None:
                # Closing by re-pressing `enter` is a cancel like any other.
                self._revert_preview()
                self._repaint()
            else:
                # THE CURSOR OPENS ON THE STORED CHOICE, not on the owning row.
                # This is what keeps the expansion from feeling like a tax on
                # bools (#440 §2.5's concession): landing on the current value
                # makes flipping one `enter, down, enter` — three keys in the
                # same finger position — and on a 35-member enum like
                # `tui.theme` it answers "which one am I on?" without the user
                # hunting for the `●`. Opening on the owner would also mean the
                # first `down` merely entered the list, so every pick cost one
                # more keystroke than it needed to.
                self._repaint()
                self._select_stored_choice(setting)
                # Only now, with the cursor on a real choice, can a preview
                # apply — and on the stored value it is a no-op by construction.
                self._preview_choice(opening=True)
            # Reveal the CHOICES, not just the row that owns them. Scrolling
            # the selected row into view is not enough: expanding a row sitting
            # on the viewport's bottom edge put every choice below the fold, so
            # the frame showed a `▾` marker and nothing under it and the
            # expansion read as having failed to open.
            self._scroll_to_expansion()
            return
        if setting.kind is Kind.HOTKEY:
            capture = self._capture
            if capture is None or capture.setting_key != setting.key:
                # IDLE -> CAPTURING. `enter` opens, exactly as it does for
                # every other kind; what "open" means here is "start
                # listening" rather than "show a list" or "open a buffer".
                if not keymap_mod.capturable_in_terminal(setting.key):
                    # A hold key has no capture path AT ALL: arming would
                    # paint a listening frame whose every completion the
                    # validator refuses. Refuse the gesture up front, with the
                    # reason, on the surface a refused write uses.
                    self._error = _svc.hotkey_hold_refusal()
                    self._repaint()
                    return
                self._begin_capture(setting)
            elif capture.key:
                # PENDING -> committed. This is the SECOND `enter`, on a key
                # the user has seen echoed back, and it is the only gesture on
                # this row that writes config.yml — the page's #440 contract,
                # unchanged for the new kind.
                self._commit_capture()
            else:
                # `enter` pressed while still listening. Enter is not
                # capturable (it is reserved — it submits the composer), so
                # this is the user asking to back out of a row they opened by
                # mistake. Cancelling is the conservative reading.
                self._end_capture()
            self._repaint()
            return
        if setting.kind is Kind.READONLY:
            self._error = _svc.error_retired()
            self._repaint()
            return
        if setting.kind is Kind.CASCADE:
            # A cascade has NO scalar to edit — it is a mapping of chains to
            # ordered hops, and its editor is the two levels of rows already
            # painted underneath this one. Without this branch the row fell
            # through to `_begin_edit`, which seeded a free-text editor with
            # `str(dict)`, and accepting that repr stored it as a STRING:
            # `read_chains` then returned `{}`, the whole cascade was gone, and
            # `r` could not bring it back because the stored value was no
            # longer a mapping. A silent, unrecoverable loss of the user's own
            # configuration from one press of the key the footer advertises
            # (#440).
            #
            # `enter` therefore travels INTO the group rather than doing
            # nothing: the footer offers `enter change` on this row, and a lit
            # hint whose key is inert is the same "nothing happens when I
            # click" complaint U5 records. The first selectable row below is
            # the first chain, or `+ add a chain` when no chain exists yet —
            # either way it is where an edit of this setting begins.
            self._enter_cascade()
            return
        self._begin_edit(row)

    def action_toggle_bool(self) -> None:
        """``space`` — flip a BOOL in place; anything else, act like ``enter``.

        Named ``action_toggle_bool`` rather than ``action_toggle`` because
        ``DOMNode`` already defines ``action_toggle(attribute_name)`` — a
        framework action for flipping a bool ATTRIBUTE on a node. Taking that
        name would override it with an incompatible signature, which pyright
        rejects and which would break any future caller expecting Textual's.

        The accelerator #440 §2.5 keeps, and the concession that makes the
        bool-as-expansion decision cheap rather than pedantic. `enter` opens the
        safe two-choice list because it is the key a user presses when they do
        NOT know what a row does; `space` is the deliberate flip for a user who
        does. The footer never advertises it, so discovery goes through the safe
        path and only someone who already knows the row finds the fast one.

        It writes on one keystroke, which makes it the page's only remaining
        single-gesture write — so it carries the same interlock the other
        writing keys do: :meth:`_reveal_cursor` first, because the wheel can
        park the cursor off screen and `space` would otherwise reintroduce the
        exact off-screen-write hazard the contract removes from `enter`
        (issue #440, second comment; the gap #447 documents).

        On every other row kind it defers to `enter` rather than doing nothing:
        a key that works on some rows and is dead on others is the "nothing
        happens when I click" complaint the footer ladder exists to avoid.
        """
        row = self._current()
        if row is None:
            return
        self._reveal_cursor()
        setting = row.setting
        if row.kind != "setting" or setting is None or setting.kind is not Kind.BOOL:
            self.action_activate()
            return
        if self._refuse_locked_bridge(setting):
            # A view-only agent-messages BOOL must not flip either (§5.6 F);
            # a TEXT row was deferred to `enter` just above and refuses there.
            return
        # An open editor or an armed delete owns the key first: `space` inside
        # a buffer is a space character, and `action_activate` already routes
        # both. Only a resting BOOL row reaches the toggle.
        if self._editing is not None:
            self.action_activate()
            return
        # While THIS bool's group is open the owner is neither resting nor a
        # choice. Spec §2.5 keeps `space` as the resting-row accelerator;
        # firing it here wrote the flipped value AND left `_expanded` set, so
        # the `●` stayed on the value that was no longer stored (review round
        # 1, C3). Collapse instead — same cancel as re-pressing `enter` on the
        # owner — so the accelerator never fights the expansion it sits in.
        if self._expanded == setting.key:
            self._revert_preview()
            self._expanded = None
            self._repaint()
            return
        self._confirm_delete = None
        current = settings_io.read_setting(self._manager, setting)
        self._write(setting, not bool(current))

    def _enter_cascade(self) -> None:
        """Put the cursor on the first row of the cascade's own editor.

        Resolved by SCANNING FORWARD from the cascade setting row rather than
        by a fixed offset: `_cascade_rows` emits an unselectable
        ``no cascade configured`` line when the mapping is empty, and the hops
        of an already-open chain sit inside the group too. The first selectable
        row after the setting is the right target in every one of those shapes.
        """
        # This is a cursor MOVE, so it settles the row it leaves exactly as
        # `action_move` does. Setting `_selected` directly skipped `_leave_row`
        # and therefore skipped the line that clears `_notice`, so `r` then
        # `enter` — the natural sequence on this row, since `r`'s own answer
        # points at `d` on a chain row — carried `r resets one setting…` onto
        # the chain row the user had just travelled to, hiding that row's own
        # `d deletes it` contract. The notice answers a keypress on ONE row and
        # stops being true when the cursor leaves it (review round 1, B2; the
        # same "model changed, paint did not" class as the armed-delete bug
        # `action_reset` documents).
        if not self._settle_row():
            return
        for index in range(self._selected + 1, len(self._rows)):
            row = self._rows[index]
            # The group ends at the next row that belongs to something else —
            # a header, or another setting. Everything the cascade owns is one
            # of its own kinds.
            if row.kind not in ("empty", "chain", "hop", "hop_add", "chain_add"):
                break
            if row.selectable:
                self._selected = index
                self._repaint()
                self._scroll_to_selection()
                return

    def _scroll_to_expansion(self) -> None:
        """Bring the highlighted row AND the group it just opened into view.

        Scrolls only as far as it must: if the whole group already fits, the
        offset is left alone, because a list that jumped on every expansion
        would lose the reader's place for no gain.
        """
        try:
            height = self._body.size.height
        except Exception:
            return
        if height <= 0:
            return
        # The cursor itself may be ABOVE the viewport — the wheel leaves it
        # behind, so an expansion opened from off screen had `_expanded` set and
        # `max_scroll_y` grown while the frame never changed, which reads as the
        # press having failed (UX round 1, U3). The `last >= offset + height`
        # test below only catches a group hanging off the BOTTOM edge, so the
        # owning row is revealed first and the group-fitting logic then works
        # from a viewport that already contains it.
        self._reveal_cursor()
        last = self._selected
        for index in range(self._selected + 1, len(self._rows)):
            # Choices belong to an enum row, its capability NOTE rows too; hops
            # (and the trailing "+ add a hop") belong to a chain row. They are
            # all the group the press just opened, and leaving the notes out of
            # this walk kept the D1 caveat below the fold.
            if self._rows[index].kind not in ("choice", "hop", "hop_add", "note"):
                break
            last = index
        offset = self._body_offset_y()
        if last >= offset + height:
            # Prefer keeping the OWNING row on screen when the group is taller
            # than the viewport: the choices are meaningless without the label
            # that says what is being chosen.
            target = min(self._selected, last - height + 1)
            self._scroll_body_to(max(target, 0))

    def action_reset(self) -> None:
        """``r`` — put the highlighted row back to its shipped default.

        The mitigation for immediate-write having no undo. Deletes the stored
        key rather than writing the default over it, so a config file carries
        only what its owner actually chose (see ``settings_io.reset_setting``).

        A row already at its default is reported, not written — see the
        ``is_default`` guard below, which is what keeps the page's own undo key
        from being the only gesture in a session that touched config.yml.
        """
        # Disarms a pending delete for the reason `action_activate` records.
        # Captured BEFORE the early returns below, because a disarm is a change
        # to what the screen is saying and every exit from here has to paint it.
        # It did not: `r` on an armed chain row cleared the flag and returned on
        # the `kind != "setting"` line, leaving the detail row still asking
        # `press d again to confirm` and the footer still offering `esc cancel`
        # for an ask that no longer existed — after which `esc` left the page
        # instead of cancelling and `d` re-armed instead of confirming. Safe in
        # the destructive direction, but the same "model changed, paint did not"
        # class as the hint clipping in D16 (UX round 4, follow-up).
        disarmed = self._confirm_delete is not None
        self._confirm_delete = None
        # `r` writes too (it deletes the stored key), so it reveals its target
        # for the same reason `action_activate` does.
        self._reveal_cursor()
        row = self._current()
        if row is not None and self._refuse_locked_bridge(row.setting):
            # §5.6 F: `r` deletes a stored key, so it is an editing key like
            # `enter`/`space` and refuses on a view-only agent-messages row.
            return
        # A CHOICE row resets the setting that OWNS it. `r` is advertised there
        # whenever it would act (see `_reset_applies`), and the footer and the
        # key have to agree: refusing here would light a hint that does nothing,
        # while acting on the owner is what the user is looking at — the
        # expansion names the default it would restore two rows up. The
        # expansion is closed afterwards for the reason a commit closes it, so
        # the frame does not leave a choice list open over a value it no longer
        # describes.
        if row is not None and row.kind == "choice" and row.setting is not None:
            owner = row.setting
            if settings_io.is_default(self._manager, owner):
                if disarmed:
                    self._repaint()
                return

            def _choice_reset_landed() -> None:
                self.post_message(
                    SettingsChanged(owner.key, settings_io.read_setting(self._manager, owner))
                )
                self._revert_preview()
                self._expanded = None
                self._repaint()
                self._select_setting_row(owner.key)
                self._repaint()
                self._scroll_to_selection()

            self._gated(
                owner,
                resetting=True,
                commit=lambda confirmation: settings_io.reset_setting(
                    self._manager, owner, keenable_confirmation=confirmation
                ),
                landed=_choice_reset_landed,
            )
            return
        if row is None or row.setting is None or row.kind != "setting":
            if disarmed:
                self._repaint()
            return
        cleared_notice: str | Msg = ""
        if row.setting.kind is Kind.CASCADE:
            stored = settings_io.read_setting(self._manager, row.setting)
            if isinstance(stored, Mapping):
                # A HEALTHY cascade has no shipped default to restore — the
                # chains are entirely the user's own — so `r` cannot mean here
                # what it means everywhere else. It SAYS so rather than
                # swallowing the press, because the footer advertises
                # `r default` on this row and a lit hint whose key does nothing
                # is the "nothing happens when I click" bug one step earlier
                # (UX round 1, U5).
                self._notice = _svc.cascade_reset_refused(reset_key="r", delete_key="d")
                self._repaint()
                return
            # A cascade that is NOT a mapping is the wreckage of #440: every
            # user who pressed `enter` on this row before that fix has the
            # mapping's Python repr stored here as a STRING. For that value
            # "reset this setting" is both meaningful and exactly what is
            # wanted, so it falls through to `reset_setting` below, which
            # deletes the key and puts the row back to a clean empty cascade.
            # The early return above is right for the healthy case and wrong
            # for this one: it left the corrupt string in place while telling
            # the user to delete a chain with `d` on a row that does not exist
            # (`read_chains` returns `{}`, so no chain row is painted), which
            # is advice they cannot act on from the one key they would reach
            # for (UX round 1, U1). Their original hops are gone either way —
            # destroyed by the shipped bug — but the page stops lying about it.
            cleared_notice = _svc.cascade_cleared()
        if row.setting.kind is Kind.READONLY:
            # Same rule as the exit above: `_leave_row` makes an armed ask on a
            # read-only row unreachable today, but the guard is on the EXIT
            # rather than on the state, so a future arming path cannot
            # reintroduce a stale ask through this door.
            if disarmed:
                self._repaint()
            return
        setting = row.setting
        # OFFERED ONLY WHERE IT ACTS (#440 §1.3, §4.4). `action_reset` had no
        # default-state guard, so `r` on a row already at its shipped value
        # called `reset_setting` anyway — which rewrites the file to delete a
        # key. On a machine with no config.yml at all, opening the page,
        # landing on any row and pressing the key the footer advertises CREATED
        # a 1005-byte config file, with nothing on screen saying so because the
        # row showed its default before and after.
        #
        # `is_default` is the same predicate `_paint_hints` sheds the hint on
        # and `_paint_detail` names the default from, deliberately: one question
        # asked in three places cannot give three answers. Silent rather than
        # explained, because the hint is not painted here at all — the same rule
        # read-only rows already follow.
        if settings_io.is_default(self._manager, setting):
            if disarmed:
                self._repaint()
            return

        def _reset_landed() -> None:
            self.post_message(
                SettingsChanged(setting.key, settings_io.read_setting(self._manager, setting))
            )
            # Set AFTER `_save`, which clears `_notice` on success. Empty for every
            # ordinary reset, so this adds no message where the value column
            # already shows the change landing.
            self._notice = cleared_notice
            self._repaint()

        self._gated(
            setting,
            resetting=True,
            commit=lambda confirmation: settings_io.reset_setting(
                self._manager, setting, keenable_confirmation=confirmation
            ),
            landed=_reset_landed,
        )

    def _keenable_activation_request(
        self,
        setting: settings_io.Setting,
        *,
        value: Any = None,
        resetting: bool = False,
    ) -> settings_io.KeenableActivationRequest | None:
        """The disclosure and its bound token when this write or reset would first activate Keenable."""
        return settings_io.keenable_activation_request(
            self._manager.get_config().values,
            setting,
            value=value,
            resetting=resetting,
        )

    def _gated(
        self,
        setting: settings_io.Setting,
        *,
        commit: Callable[[str | None], None],
        landed: Callable[[], None],
        value: Any = None,
        resetting: bool = False,
        after_confirm: Callable[[], None] | None = None,
    ) -> bool:
        """Run one write or reset, asking FIRST when it would turn Keenable on.

        Returns True only when the change landed right now. A change that first
        turns Keenable on is NOT saved here: the full disclosure card is shown
        and nothing is written until the operator confirms it (cancel leaves
        Settings exactly as it was). ``commit(confirmation)`` is the one write;
        ``landed()`` runs the page's own follow-ups once it is stored, and
        ``after_confirm()`` the caller's tail when that happened after a card.

        A yes is bound, not a flag: it is the token issued for this operation,
        this normalized value and the provider/exclusion state the card was
        shown for, and the library checks it again under the config lock. If
        anything moved after the card was shown (a sibling setting, another
        process, the proposed value), the library raises
        :class:`~local_operator.settings_io.KeenableActivationUnconfirmed` with
        a fresh token and the card is shown again for that state instead of
        saving.
        """

        def attempt(confirmation: str | None) -> bool:
            try:
                stored = self._save(lambda: commit(confirmation))
            except settings_io.KeenableActivationUnconfirmed as refusal:
                # Bound NOW: `refusal` is unbound when this block ends, and the
                # card's answer arrives later.
                fresh = refusal.token
                self._ask_keenable(refusal.notice, lambda confirmed: resume(confirmed, fresh))
                return False
            if stored:
                landed()
            return stored

        def resume(confirmed: bool, confirmation: str) -> None:
            if not confirmed:
                self._keenable_cancelled()
                return
            if attempt(confirmation) and after_confirm is not None:
                after_confirm()

        request = self._keenable_activation_request(setting, value=value, resetting=resetting)
        if request is not None:
            self._ask_keenable(request.notice, lambda confirmed: resume(confirmed, request.token))
            return False
        return attempt(None)

    def _ask_keenable(self, notice: str, resume: Callable[[bool], None]) -> None:
        """Show the full disclosure; ``resume(True)`` only after an explicit confirm."""
        self._error = ""

        def answered(confirmed: bool | None) -> None:
            resume(bool(confirmed))

        self.app.push_screen(KeenableConfirmScreen(notice), answered)

    def _keenable_cancelled(self) -> None:
        """Nothing was saved; say so and leave every value as it was."""
        self._error = ""
        self._notice = tr("web_search")(_ws.keenable_change_cancelled())
        self._notice_alert = False
        self._repaint()

    def _save(self, action: Callable[[], None]) -> bool:
        """Run one write, holding any failure on the page. True when it landed.

        Every mutation funnels through here so the "reported, never raised"
        rule holds at all of them rather than at the ones someone remembered:
        a page that crashed on an unwritable config would take the whole TUI
        down at the exact moment the user is trying to fix their configuration.
        The cascade commits had no guard at all, which is how a broken
        config.yml under an open page could reach the app as a traceback
        (review round 2, B3).

        The unreadable-config case is separated from a schema rejection because
        the two ask the user for different things. A ``ValueError`` is "the
        value you typed is wrong", fixable in the editor; ``ConfigUnreadable``
        is "the file underneath is broken", fixable only outside the app — so
        it names the file and says nothing was written, rather than sitting in
        the editor's error slot implying the text is at fault.
        """
        try:
            action()
        except settings_io.KeenableActivationUnconfirmed:
            # Not a failure: the caller shows the disclosure card and decides.
            raise
        except settings_io.ConfigUnreadableError as error:
            self._error = _svc.error_config_unreadable(
                file="config.yml", error=_detail_param(error)
            )
            self._repaint()
            return False
        except ValueError as error:
            self._error = error_text(error)
            self._repaint()
            return False
        except (ConfigStructureWriteRefused, TypeError) as error:
            # A typed structure refusal already names the full path in its
            # detail. Name just the file before the remedy so a long path does
            # not push the repair guidance out of the page's one-line alert.
            path = (
                "config.yml"
                if isinstance(error, ConfigStructureWriteRefused)
                else self._config_path()
            )
            self._error = _svc.error_unexpected_structure(
                path=_detail_param(path), error=_detail_param(error)
            )
            self._repaint()
            return False
        except Exception as error:  # noqa: BLE001 — a read-only config dir, a full disk
            self._error = _svc.error_save_failed(error=_detail_param(error))
            self._repaint()
            return False
        self._error = ""
        self._notice = ""
        return True

    def _write(
        self,
        setting: Setting,
        value: Any,
        *,
        after_confirm: Callable[[], None] | None = None,
    ) -> bool:
        """Store ``value`` and report it, or hold the reason it was refused.

        True when it landed now. A write that would first turn Keenable on is
        held for the operator's confirmation instead (see :meth:`_gated`):
        False here, and ``after_confirm`` runs only if it is confirmed and saved.
        """
        # Cleared BEFORE the write: a write this page makes can be refused by the
        # gate of a process it is not (`_take_gate_kept_notice`), and the record
        # is read after the save because `_save` clears this slot on success.
        self._notice_alert = False

        def landed() -> None:
            self.post_message(SettingsChanged(setting.key, value))
            self._notice_alert = self._take_gate_kept_notice(setting.key)
            # A `tool_approval_mode: auto` write is a DEFAULT for new sessions. When
            # an attached runtime owns the live gate, the file write alone would
            # leave the session the user is looking at prompting while this page
            # reported success — the same two-truths split the `/approvals` handler
            # documents. The platform's existing authority-bearing route is
            # `default auto`; asking the app to send it is what turns the write into
            # the operator's own instruction to the process that holds the gate.
            # The answer arrives as :class:`SettingsGateRoute`, because the route is
            # a socket round-trip and this page must report the ACTUAL outcome.
            route = getattr(self.app, "route_approvals_default_from_page", None)
            if (
                setting.key == "tool_approval_mode"
                and str(value).strip().lower() == "auto"
                and callable(route)
            ):
                route(self)
            self._repaint()

        return self._gated(
            setting,
            value=value,
            commit=lambda confirmation: settings_io.write_setting(
                self._manager, setting, value, keenable_confirmation=confirmation
            ),
            landed=landed,
            after_confirm=after_confirm,
        )

    def on_settings_gate_route(self, message: SettingsGateRoute) -> None:
        """Paint the gate owner's verdict where the page can be read.

        Refusals keep the page's existing refusal alert (`_notice_alert`), so
        the row looks like every other failed write on this page rather than
        inventing a second error vocabulary; a success replaces the provisional
        "saved" line with the owner's own receipt.
        """
        if message.ok:
            self._notice = message.text
            self._error = ""
            self._notice_alert = False
        else:
            self._error = message.text
            self._notice = ""
            self._notice_alert = True
        self._repaint()

    def _take_gate_kept_notice(self, key: str) -> bool:
        """Ask the app whether THIS write was refused by a gate it does not own.

        A LIVE key can be refused by the process holding the gate — `/approvals`
        on an attached pane is the runtime's, a process away — and the sentence
        the runtime prints lands in the transcript this page has HIDDEN while it
        is open (`OperatorApp._open_settings_view`), so the page that took the
        action would otherwise report a bare success (UX round 1, U1). The fact
        is known synchronously (the write goes through ``settings_io``, whose
        in-process fast path runs the app's own config listener on this call
        stack), but it is ASKED FOR here rather than pushed, because `_save`
        clears this slot on the way out — anything set during the write would be
        wiped by the line that reports the save.

        ``getattr`` rather than a typed call: this widget is mounted by test
        hosts that are not an ``OperatorApp``, and in those nothing is refused.
        """
        take = getattr(self.app, "_take_page_kept_loosening", None)
        if not callable(take):
            return False
        # `getattr` hands back an untyped callable, so the answer is narrowed
        # rather than assumed: this decides whether a line is painted.
        return take(key) is True

    # -- hotkey capture -----------------------------------------------------
    def _begin_capture(self, setting: Setting) -> None:
        """Start listening for the key to bind to ``setting``.

        Arming the app's capture gate is what makes the listening possible:
        without it an app-level PRIORITY binding (`shift+tab`,
        `ctrl+shift+up`) fires its action before this widget's ``on_key`` ever
        runs, and the user cannot bind the very chords most worth rebinding.
        """
        # Leaving whatever the previous row had open is the same settle every
        # other activation performs, so a half-typed editor two rows up is not
        # left behind by a gesture that looks unrelated.
        self._settle_row()
        self._capture = _Capture(setting_key=setting.key)
        self._error = ""
        self._notice = ""
        self.post_message(SettingsCapture(True))

    def _end_capture(self) -> None:
        """Leave capture mode without writing. Safe to call when not capturing.

        THE disarm path, and every exit route calls it — esc, a commit, a
        click elsewhere, moving the cursor, leaving the page, unmounting. It is
        unconditional rather than guarded on ``_capture`` being set because the
        cost of a missed disarm is the whole app losing its hotkeys (including
        ctrl+c) with nothing on screen explaining why, while the cost of a
        redundant one is a no-op message.
        """
        self._capture = None
        self.post_message(SettingsCapture(False))

    def _capture_key(self, key: str) -> None:
        """Interpret one keypress made while a hotkey row is listening.

        Reserved keys are refused WITH THEIR REASON rather than ignored, and
        the refusal is rendered on the detail row: a press that appears to do
        nothing is indistinguishable from a terminal that failed to send it.

        `escape` is handled by the caller before this runs, because in capture
        mode the app's own `escape` binding is disarmed — so this widget has
        to supply the cancel meaning locally, exactly as ``KeyPromptBlock``
        binds escape locally for the analogous reason.

        A second key while PENDING REPLACES the first. A user who fumbles a
        chord should be able to press the right one, not have to cancel and
        re-enter — and correcting is by far the common case, which is also why
        capture takes exactly ONE key rather than accumulating alternates
        (Textual has no chord support; a comma means alternates, and a UI that
        kept listening could not tell a correction from an addition).
        """
        capture = self._capture
        if capture is None:
            return
        # The ROW's scope picks the value grammar: a desktop-scope row is
        # remapping a global shortcut, so a bare `n` is refused with the
        # modifier sentence rather than the composer one. The action id rides
        # along because the grammar is registered per ACTION (`keymap.
        # _DESKTOP_GRAMMARS`), not per scope — the hold family
        # (`keymap.push_to_talk`) must not be judged by the accelerator rules.
        # (Capture never reaches a hold row at all: `capturable_in_terminal`
        # refuses the arming, so this path only sees capturable grammars.)
        scope = keymap_mod.scope_of(capture.setting_key)
        reason = keymap_mod.validate_key(key, scope=scope, action_id=capture.setting_key)
        if reason is None:
            # A key another hotkey already holds is refused HERE rather than at
            # commit, even though `write_setting` would also refuse it. The
            # footer offers `enter confirm` the moment a key is pending, so
            # accepting one that cannot be stored would advertise a gesture
            # that then errors — the same "lit hint that does nothing" defect
            # this page rules against elsewhere (design round 1, D2). Refusing
            # on the press keeps the state machine honest: pending always
            # means storable.
            reason = keymap_mod.group_conflict(capture.setting_key, key, self._config_values())
        if reason is not None:
            self._capture = capture._replace(refused=reason)
            self._repaint()
            return
        normalized = (
            keymap_mod.normalize_desktop_key(key, action_id=capture.setting_key)
            if scope == "desktop"
            else (
                keymap_mod.normalize_composer_key(key)
                if scope == "composer"
                else keymap_mod.normalize_key(key)
            )
        )
        self._capture = capture._replace(key=normalized, refused="")
        self._repaint()

    def _commit_capture(self) -> None:
        """Store the pending key. The only capture transition that writes.

        Routed through :meth:`_write` like every other write on this page, so
        validation, the error surface and the ``SettingsChanged`` receipt are
        the same ones the rest of the rows use. A REFUSED write keeps capture
        open with the reason showing, matching the editor's own rejection rule
        — the user can press another key rather than losing the row.
        """
        capture = self._capture
        if capture is None or not capture.key:
            return
        setting = settings_io.BY_KEY.get(capture.setting_key)
        if setting is None:
            self._end_capture()
            return
        self._write(setting, capture.key)
        if self._error:
            return
        self._end_capture()
        # The written key is now simply the stored value, so the row's own
        # rendering carries it; the notice states the one thing the row cannot,
        # which is that other panes will follow within a second or two.
        display = keymap_mod.display_key(
            capture.key, scope=keymap_mod.scope_of(capture.setting_key)
        )
        self._notice = _svc.capture_saved(shortcut=display)

    def _capture_conflict(self) -> str:
        """What the pending key would cost, or ``""``.

        Two sources, because neither covers the other. Textual's own clash
        report covers APP-level bindings and is authoritative for them; it
        reports NOTHING for a composer key (measured), which is the class that
        matters most under a non-priority binding — so
        ``keymap.conflict_note`` supplies a static table for those.
        """
        capture = self._capture
        if capture is None or not capture.key:
            return ""
        note = keymap_mod.conflict_note(capture.setting_key, capture.key)
        if note:
            return note
        victim = self._app_binding_victim(capture.key)
        if victim:
            return _t_chrome(
                _svc.capture_takes_from(shortcut=capture.key, victim=_detail_param(victim))
            )
        return ""

    def _app_binding_victim(self, key: str) -> str:
        """The description of the app binding ``key`` already answers to.

        TWO SOURCES, because the app has two kinds of binding and only one of
        them can move:

        * **Remappable** bindings are resolved from the PERSISTED values via
          ``keymap.action_holding``. They must not be read from the declared
          map, because ``set_keymap`` never rewrites it — the declared map
          reports a remapped action at its shipped key forever, which produced
          both a false positive (warning that a freed key was taken) and a
          false negative (missing the action that actually held the captured
          key) once anything had been remapped (review round 1, M1).
        * **Everything else** is read from the app's DECLARED map, which is
          correct for them precisely because their keys never move, and is
          read live so it stays true as the app's own bindings change.

        Not ``screen.active_bindings`` for either: while a row is capturing,
        ``check_action`` returns False for every app action, so the active map
        is empty of exactly the bindings this is trying to find and the warning
        silently never fired (observed driving the real app: capturing `ctrl+t`
        reported no conflict at all).

        Never raises: the page must still render on the unit hosts, which have
        no app to ask.
        """
        capture = self._capture
        editing = capture.setting_key if capture is not None else None
        holder = keymap_mod.action_holding(key, self._config_values(), excluding=editing)
        if holder is not None:
            return holder.label
        try:
            declared = self.app._bindings.key_to_bindings
        except Exception:  # noqa: BLE001 — no app, or Textual moved the map
            return ""
        for binding in declared.get(key, ()):  # type: ignore[union-attr]
            # Remappable ids are answered above, from the values. Skipping them
            # here keeps this loop to the bindings whose declared key IS their
            # live key, so the stale-map hazard cannot re-enter through it.
            binding_id = getattr(binding, "id", None)
            if binding_id is not None and binding_id.startswith(keymap_mod.KEYMAP_PREFIX):
                continue
            return str(getattr(binding, "description", "") or "")
        return ""

    def _config_values(self) -> Mapping[str, Any]:
        """The current config mapping, or an empty one off-app.

        The hotkey group checks read siblings rather than one key, so they need
        the whole snapshot. Kept behind a helper because the page renders on
        unit hosts with no manager at all, and a raising accessor in a paint
        path would take the page down rather than the row.
        """
        try:
            return self._manager.get_config().values
        except Exception:  # noqa: BLE001 — no manager on the bare test hosts
            return {}

    def reload_from_disk(self) -> bool:
        """Re-read ``config.yml`` and repaint, unless the user is mid-gesture.

        WHY (TUI audit U4). The page holds its own ``ConfigManager``, read once
        at open. A change from anywhere else (``lop config edit``, the desktop
        Settings page, a phone, another TUI) reached the app's config listener
        and the transcript notice, but the OPEN page kept painting the old
        value — so a user looking at the Sound row read a selection that was no
        longer true, and an Enter there would write over the newer value.

        WHEN IT DOES NOT. A row in edit (the buffer is the user's typing), an
        expanded choice list (the cursor is on a choice and a rebuild could
        move it), a hotkey capture, a chain editor and a pending delete
        confirmation all hold state seeded from the old snapshot. Reloading
        under them would either clobber what the user is doing or re-anchor the
        cursor beneath their finger. The reload is then HELD (``False``) and
        taken by the first repaint after the gesture ends (``_repaint``), so a
        cancelled edit lands on the newer value rather than the stale one.

        ``True`` when the page reloaded now.
        """
        if self._mid_gesture() or not self._reload_safely():
            self._reload_pending = True
            return False
        self._repaint()
        return True

    def _reload_safely(self) -> bool:
        """Re-read the file ONLY if it parses right now; ``False`` keeps the paint.

        ``ConfigManager.reload`` never raises on a broken file: ``_load_config``
        prints to stderr, RENAMES config.yml to ``config.yml.bad.<stamp>`` and
        returns defaults (review round 1, M1, reproduced: a held reload landing
        on a half-saved file left no config.yml at all). That rename is right at
        startup and wrong here, so the same guard ``settings_io`` runs before
        its own reloads (``_require_readable_config``) runs first. An unreadable
        file leaves the reload pending; the watcher delivers again when the
        file next changes, and the next repaint retries.
        """
        try:
            settings_io._require_readable_config(self._manager)
        except Exception:  # noqa: BLE001 — unreadable or unstattable: keep the paint
            return False
        try:
            self._manager.reload()
        except Exception:  # noqa: BLE001 — keep the last good snapshot
            return False
        self._reload_pending = False
        return True

    def _mid_gesture(self) -> bool:
        """Whether page state seeded from the current snapshot is in use."""
        return (
            self._editing is not None
            or self._expanded is not None
            or self._capture is not None
            or self._chain is not None
            or self._confirm_delete is not None
        )

    # -- text editing -------------------------------------------------------
    def _begin_edit(self, row: "_Row") -> None:
        """Open the inline editor on ``row``, seeded with its STORED value.

        Seeded from what is stored, never from what is DISPLAYED. ``_render_value``
        speaks display vocabulary — an unset value reads ``—`` and a ``None``
        reads ``auto`` — and neither was ever meant to be parsed back. Seeding
        the buffer from it made the placeholder a committable value: enter twice
        on the page's first unset row wrote ``hosting: '—'``, the provider the
        next launch boots on, and the row still read ``—`` afterwards so nothing
        on screen said a write had happened (UX round 1, U1 — the same silent-
        destructive shape as #369 itself). An unset row therefore opens EMPTY,
        which is also what ``empty_unsets`` means by "clear to unset".
        """
        if row.kind == "hop" and row.hop is not None:
            self._editing = f"hop:{row.chain}:{row.hop_index}"
            self._buffer = row.hop
        elif row.kind == "hop_add":
            self._editing = f"hopadd:{row.chain}"
            self._buffer = ""
        elif row.kind == "chain_add":
            self._editing = "chainadd"
            self._buffer = ""
        elif row.setting is not None:
            if row.setting.kind not in _TEXT_EDITABLE_KINDS:
                # Belt and braces for the #440 class of defect. Every kind that
                # is NOT edited as text has its own branch in
                # `action_activate`, so reaching here means a kind was added
                # without one — and the failure mode of that omission is not a
                # dead key but a DESTRUCTIVE one: the editor seeds itself with
                # `str(stored_value)` and commits whatever that renders as, in
                # `Kind.CASCADE`'s case a Python repr written over the user's
                # own mapping. Refusing to open is the safe half of that pair,
                # and it says so rather than swallowing the press.
                #
                # Guarded on the KIND and not on the value's shape because
                # `Kind.LIST` legitimately stores a list and legitimately edits
                # as comma-separated text; "is this a scalar" would have to
                # carve that out and would still miss a scalar-valued kind that
                # needs its own widget.
                self._error = _svc.error_not_text()
                self._repaint()
                return
            self._editing = row.setting.key
            self._buffer = _edit_seed(settings_io.read_setting(self._manager, row.setting))
        else:
            return
        self._edit_seed = self._buffer
        self._caret = len(self._buffer)
        self._error = ""
        # Open the dropdown on the best match for whatever the editor was seeded
        # with, and un-dismiss any prior close. On an unset row the seed is
        # empty, so the list opens on the whole catalogue — "I opened the field"
        # is a request to see the choices, matching `/model` opening its list.
        self._suggest_index = 0
        self._suggest_dismissed = False
        self._repaint()

    def _cancel_edit(self) -> None:
        self._editing = None
        self._buffer = ""
        self._edit_seed = ""
        self._caret = 0
        self._error = ""
        # The dropdown belongs to the open editor, so closing the editor closes
        # it. Reset here rather than only where the editor opens, so a cancel by
        # any route (Esc, a click away, a move) leaves no dropdown state that a
        # later edit would inherit.
        self._suggest_index = 0
        self._suggest_dismissed = False

    def _settle_row(self) -> bool:
        """Put the current row back to rest. NOTHING here writes.

        THE central change of #440, and the one that makes the page's contract
        statable in one sentence: *nothing changes your configuration until you
        press `enter` on the thing you want.* Leaving a row is the gesture that
        used to break it.

        WHAT THIS REPLACES, AND WHY IT IS A REVERSAL RATHER THAN A REGRESSION.
        This was ``_leave_row``, and it COMMITTED a valid buffer on the way out.
        That came from UX round 1's U3, which found that movement discarded a
        typed value silently and chose commit-on-move because, under a page
        where writes were immediate anyway, silently SAVING is the less-bad
        silent outcome — a save is undoable with ``r``, a discard is not. Round
        2's U14 then taught the rule in the footer.

        The operator changed the premise (#440,
        ``~/local-operator-worktrees/settings-edit-model.md`` §2.4). Under an
        explicit-accept contract, discarding is no longer a lost save; it is the
        absence of an action the user never took, and the editor is visibly open
        until they take it. Commit-on-move is also the single rule that makes
        "explore a setting without changing my setup" impossible, because
        opening an editor to SEE the stored value is itself something you then
        have to leave. Textual's own widgets already answer it this way: `Input`
        emits `Submitted` only on Enter, and `SelectOverlay._on_blur` dismisses
        rather than committing.

        It also resolves the page's internal contradiction by construction. The
        arrows committed and the wheel discarded, both for "the user moved off
        the row", with nothing on screen distinguishing them. Every mover now
        routes through here, so there is one answer.

        ALWAYS RETURNS TRUE, and the signature is kept so the callers read the
        same as before. Cancelling cannot fail, so there is no state a movement
        key cannot leave — which deliberately deletes the old "an invalid buffer
        holds the cursor" behaviour. That existed only because leaving was a
        WRITE and a write can be refused; keeping it under a cancel would be
        friction with nothing behind it, and a page that traps the cursor on a
        row is the dead end the model exists to remove.
        """
        # A pending chain-delete confirmation is answered by `d` or by `esc`,
        # never by drifting off the row: an ask that survived the cursor moving
        # away would fire on a row the user is no longer looking at.
        self._confirm_delete = None
        # Leaving the row CANCELS a capture, for the same reason and with more
        # urgency: a capture that survived the cursor moving away would leave
        # the app with every binding disarmed while the user is looking at an
        # unrelated row, with nothing on screen saying so. Nothing is written
        # — a captured-but-unconfirmed key is an action the user has not taken.
        if self._capture is not None:
            self._end_capture()
        # The notice answered a keypress on THIS row, so it stops being true
        # the moment the cursor leaves it — the same lifetime `_error` has.
        # Set again below when the discard itself is what needs announcing.
        # The ALERT message goes with it: it answers the same keypress, and a
        # "your write did not land" line left standing over an unrelated row
        # invites the reader to apply it to that row.
        self._notice = ""
        self._notice_alert = False
        # NOT the expansion. A choice group is left by the cursor travelling
        # OUT of it, which only the mover knows about — collapsing here would
        # close the group on the arrow that browses within it, which is the one
        # gesture the expansion exists to serve. `_settle_expansion` is the
        # counterpart, called once the cursor has landed.
        if self._editing is None:
            self._error = ""
            return True
        # The migration notice (spec §7.4). The behaviour being removed shipped
        # recently, and a user with the habit is about to lose a value they
        # would previously have kept — so the FIRST time a session does it, the
        # row says what happened and states the new rule. Once per session and
        # not per occurrence: a message that fires on every move becomes noise
        # on the row that also carries validation errors, and the user stops
        # reading it. Informational ink, not danger ink (UX round 2, U16) — the
        # user did nothing wrong.
        if self._buffer != self._edit_seed and not self._discard_announced:
            self._discard_announced = True
            self._notice = _svc.notice_discarded(save_key=_KEY_SAVE, cancel_key=_KEY_CANCEL)
        self._cancel_edit()
        return True

    def _select_stored_choice(self, setting: Setting) -> None:
        """Put the cursor on the choice that is currently stored.

        Falls back to the first choice when the stored value is not a member of
        the offered space — which is reachable: a theme removed from the
        registry, or a value hand-edited into config.yml. Landing somewhere
        real beats landing nowhere, and the `●` is absent in that case so the
        frame still tells the truth about nothing being selected.
        """
        current = settings_io.read_setting(self._manager, setting)
        first: int | None = None
        for index, row in enumerate(self._rows):
            if row.kind != "choice" or row.setting is None or row.setting.key != setting.key:
                continue
            if first is None:
                first = index
            if row.choice is not None and row.choice.value == current:
                self._selected = index
                self._repaint()
                return
        if first is not None:
            self._selected = first
            self._repaint()

    def _settle_expansion(self) -> None:
        """Close an open choice group the cursor has travelled OUT of.

        Called AFTER a move has landed, because "did the cursor leave the
        group" is a question only the destination can answer — the same arrow
        that browses within an expansion is the one that eventually leaves it,
        and :meth:`_settle_row` runs before the cursor has moved at all.

        Invariant 8 (spec §6, and #425's arrows-wrap rule). An arrow at the end
        of a choice group must neither wrap inside the group nor stop dead: a
        group that traps the cursor is a dead end, and list-wide movement has to
        keep working. So the cursor leaves, the group closes behind it, and the
        preview goes back — leaving is a cancel like every other exit.
        """
        if self._expanded is None:
            return
        row = self._current()
        if row is not None and row.setting is not None and row.setting.key == self._expanded:
            return  # still on the owning row or one of its choices
        self._revert_preview()
        self._expanded = None
        # Closing DROPS the choice rows, and they sat between the top of the
        # list and wherever the cursor just landed — so the index that was
        # correct a line ago now names a row that many places further down.
        # Re-anchored on the row's identity, the same survives-a-rebuild
        # mechanism `action_move` and `on_click` use (review round 2, U13);
        # without it, arrowing out of the 35-member `tui.theme` group landed
        # the cursor 35 rows past where the arrow pointed.
        if row is None:
            return
        self._rows = self._rows_for_paint()
        settled = next(
            (
                index
                for index, candidate in enumerate(self._rows)
                if candidate.identity == row.identity
            ),
            None,
        )
        if settled is not None:
            self._selected = settled

    # -- preview ------------------------------------------------------------
    def _preview_choice(self, *, opening: bool = False) -> None:
        """Apply the highlighted choice to the RUNNING APP, storing nothing.

        Only for a setting that opts in with ``Setting.preview``: ``tui.theme``
        (a live repaint, captured and reverted) and ``notifications.sound.id``
        (an audition, nothing captured; see the comment below). The value is
        posted as :class:`SettingsPreview`, which is deliberately a DIFFERENT
        message from :class:`SettingsChanged`: the latter is the write
        notification, and routing a preview through it is how a preview would
        eventually be made to persist by a well-meaning edit to the app's
        handler. Two messages means the live-apply path is
        reachable without the write path being involved at all.

        The value the user started on is captured on the way IN, and it is the
        APPLIED value (``theme_mod.current_theme()``) rather than the stored
        one: the two differ when ``/theme`` was used this session without
        persisting, and restoring the stored value would then "revert" the user
        onto a theme they had already moved off.
        """
        row = self._current()
        if row is None or row.kind != "choice" or row.setting is None or row.choice is None:
            return
        if not row.setting.preview:
            return
        if opening and row.setting.key != "tui.theme":
            # Opening a list lands on the STORED choice. For the theme that
            # preview is a no-op; for a sound it would play the current sound
            # on every open, which the user did not ask to hear. Auditions
            # start when the cursor MOVES.
            return
        # Only the THEME has a state to capture and put back. The other
        # previewing row, `notifications.sound.id`, auditions a sound: an event
        # with nothing to restore, so it must not arm `_preview_before` — a
        # capture taken there would make `_revert_preview` re-apply the theme
        # (a full transcript re-ink) on every close of the sound list.
        if row.setting.key == "tui.theme" and self._preview_before is None:
            self._preview_before = theme_mod.current_theme()
        self.post_message(SettingsPreview(row.setting.key, row.choice.value))

    def revert_preview_for_teardown(self) -> None:
        """Undo an in-flight preview when the APP is closing this page.

        The one caller is :meth:`OperatorApp._close_settings_view`, which is
        reached by routes the page itself never sees (a session swap, a
        ``/clear``). It is a distinct entry point from :meth:`_revert_preview`
        only in that it must not rely on message delivery: the widget is
        removed on the next line, and a message posted from a removed widget is
        never handled — so the restore is applied to the app directly here.
        """
        restore = self._preview_before
        if restore is None:
            return
        self._preview_before = None
        app = getattr(self, "app", None)
        apply_theme = getattr(app, "_apply_theme", None)
        if apply_theme is not None:
            apply_theme(restore)

    def _revert_preview(self) -> None:
        """Put the captured pre-preview value back, on ANY exit route.

        The load-bearing half of the feature, and the one the risk table rates
        High: a preview that leaks leaves the app wearing a theme its config
        file disagrees with, and nothing on screen would ever say so. Every way
        out of the expansion funnels here — `esc`, an arrow off the group, the
        wheel, a click elsewhere, leaving the page — and so does a REFUSED
        write, since a commit that did not land must not keep the paint it
        previewed.

        Idempotent, because several of those routes legitimately overlap (`esc`
        settles the row and then closes the expansion): with nothing captured
        there is nothing to put back.
        """
        if self._expanded == "notifications.sound.id":
            # A sound list closing by any cancel route (esc, an arrow off the
            # group, a click elsewhere) ends its audition too (UX round 1, U1).
            # Called directly like `_apply_theme` below: the list's own repaint
            # follows, and a posted message would arrive after the sound has
            # already played on.
            stop = getattr(getattr(self, "app", None), "_stop_sound_preview", None)
            if stop is not None:
                stop()
        restore = self._preview_before
        if restore is None:
            return
        self._preview_before = None
        # Apply NOW, not via a posted message that lands after `_repaint`.
        # `_paint_list` / `_paint_chrome` bake `semantic_color()` into rich
        # `Style` objects at build time, so a `_repaint` that runs while
        # `current_theme()` is still the previewed ramp produces a frame whose
        # headings and cursor wear Monokai while the model already says `dark`
        # (design round 1, D1). The committed `after/preview-*.reverted.svg`
        # stills WERE that frame.
        #
        # Calling `_apply_theme` directly (the same path
        # `revert_preview_for_teardown` already uses) also settles the
        # transcript: a cancel is a settle, so `preview=False` re-inks
        # off-screen blocks rather than leaving them on the previewed ramp
        # (review round 1, C4). A posted `SettingsPreview` cannot do this in
        # time for the page's own paint.
        app = getattr(self, "app", None)
        apply_theme = getattr(app, "_apply_theme", None)
        if apply_theme is not None:
            apply_theme(restore)
        else:
            theme_mod.set_theme(restore)

    def _caret_left(self) -> None:
        self._caret = max(0, self._caret - 1)
        self._repaint()

    def _caret_right(self) -> None:
        self._caret = min(len(self._buffer), self._caret + 1)
        self._repaint()

    def _commit_edit(self) -> None:
        """Enter inside the editor: validate, then save or keep it open.

        A REJECTED value keeps the editor open with the text still in it. The
        alternative — close and report — throws away what the user typed at the
        exact moment they need to correct one character of it, and is the
        behaviour that makes a validating form feel hostile.
        """
        target = self._editing
        if target is None:
            return
        if target.startswith("hop:") or target.startswith("hopadd:"):
            self._anchored_commit(lambda: self._commit_hop(target))
            return
        if target == "chainadd":
            self._anchored_commit(self._commit_chain_add)
            return
        setting = settings_io.resolve_key(target)
        if setting is None:
            self._cancel_edit()
            return
        if self._buffer == self._edit_seed:
            # Nothing was typed, so nothing is saved — not even a rewrite of the
            # value already there. Enter on an untouched editor must leave the
            # file BYTE-identical: routing it through the normal save path had
            # an unset row's empty buffer call `reset_setting`, which rewrote
            # config.yml (and its `last_modified`) to delete a key that was
            # never present. The user pressed enter twice on a row and their
            # config file changed (UX round 1, U1).
            self._cancel_edit()
            self._repaint()
            return
        text = self._buffer.strip()
        if not text and setting.empty_unsets:
            # An empty field UNSETS rather than storing "": for `hosting` and
            # the subagent tiers, "" and absent mean the same thing to their
            # consumers, and storing the empty string leaves a key in the file
            # that reads as a deliberate choice of nothing.
            def _unset_landed() -> None:
                self._cancel_edit()
                self.post_message(SettingsChanged(setting.key, setting.default))
                self._repaint()

            self._gated(
                setting,
                resetting=True,
                commit=lambda confirmation: settings_io.reset_setting(
                    self._manager, setting, keenable_confirmation=confirmation
                ),
                landed=_unset_landed,
            )
            return
        try:
            value = settings_io.coerce(setting, text)
        except ValueError as error:
            self._error = error_text(error)
            self._repaint()
            return
        problem = settings_io.validate(setting, value, self._config_values())
        if problem is not None:
            self._error = problem
            self._repaint()
            return

        def _close_editor() -> None:
            self._cancel_edit()
            self._repaint()

        # A write held for the Keenable disclosure card leaves the editor open
        # (nothing is saved yet); it closes only once the change lands.
        if self._write(setting, value, after_confirm=_close_editor) and not self._error:
            _close_editor()

    def _chain_edit(self) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """A working copy of the cascade and the BASE snapshot it was read from.

        Two copies rather than one because ``write_chains`` needs to know which
        chains this edit actually touched: it merges the caller's own change
        over what is on disk NOW, and without the base it can only replace the
        cascade wholesale — deleting a chain another session added and dropping
        the effort from a hop another session edited (review round 2, M2).
        The base is a separate deep copy so mutating the working copy cannot
        change what it is compared against.
        """
        read = settings_io.read_chains(self._manager)
        working = {key: list(hops) for key, hops in read.items()}
        base = {key: list(hops) for key, hops in read.items()}
        return working, base

    def _anchored_commit(self, commit: Callable[[], None]) -> None:
        """Run a STRUCTURAL commit and keep the cursor on the row it was on.

        U13's mechanism, moved to where the commit moved. Accepting on ``+ add
        a chain`` inserts the chain row, its hops and an ``+ add a hop`` row
        ABOVE the cursor, so the raw index that was correct before the write
        names a different row after it — the user pressed ``enter`` on the add
        row and the cursor silently jumped into the group that appeared.

        ``action_move`` and ``on_click`` already re-anchor this way because
        under the OLD contract they were the gestures that committed. Under
        #440 only ``enter`` commits, so this is the same guard applied to the
        gesture that now carries the hazard — and it is the last of it, since no
        movement key can restructure the list any more (spec §5).
        """
        anchor = self._current()
        identity = anchor.identity if anchor is not None else None
        commit()
        if identity is None:
            return
        settled = next(
            (index for index, row in enumerate(self._rows) if row.identity == identity),
            None,
        )
        if settled is not None and self._rows[settled].selectable:
            self._selected = settled
            self._repaint()

    def _commit_hop(self, target: str) -> None:
        """Save an edited or newly-added cascade hop."""
        problem = settings_io.validate_hop(self._buffer)
        if problem is not None:
            self._error = problem
            self._repaint()
            return
        chains, base = self._chain_edit()
        _, chain_key, *rest = target.split(":")
        hops = chains.setdefault(chain_key, [])
        if target.startswith("hopadd:"):
            hops.append(self._buffer.strip())
        else:
            index = int(rest[0])
            if 0 <= index < len(hops):
                hops[index] = self._buffer.strip()
        if not self._save(lambda: settings_io.write_chains(self._manager, chains, base=base)):
            return
        self._cancel_edit()
        self.post_message(SettingsChanged("retry.fallbackChains", chains))
        self._repaint()

    def _commit_chain_add(self) -> None:
        """Create a new, empty cascade chain under the typed key.

        The chain is created with ONE hop rather than empty, because
        ``write_chains`` drops empty chains (the failover layer does too), so an
        empty new chain would vanish the moment it was saved and read as the
        add having failed. The first hop is what the user typed after the key.
        """
        text = self._buffer.strip()
        key, _, first_hop = text.partition(" ")
        if not key:
            self._error = _svc.cascade_expected(syntax="<chain-key> <provider>/<model>")
            self._repaint()
            return
        problem = settings_io.validate_hop(first_hop)
        if problem is not None:
            self._error = _svc.cascade_first_hop(problem=_detail_param(problem))
            self._repaint()
            return
        chains, base = self._chain_edit()
        chains[key] = [first_hop.strip()]
        if not self._save(lambda: settings_io.write_chains(self._manager, chains, base=base)):
            return
        self._chain = key
        self._cancel_edit()
        self.post_message(SettingsChanged("retry.fallbackChains", chains))
        self._repaint()

    def _config_path(self) -> str:
        """The config file's path, home-relative, for messages that name it.

        Shared by the title and the error slots so a user reading "this file has
        an unexpected structure" sees the same string the page already shows
        them at the top, rather than two spellings of one path.
        """
        return _home_relative(str(getattr(self._manager, "config_file", ""))) or "config.yml"

    def _select_setting_row(self, key: str) -> None:
        """Put the cursor on the SETTING row owning ``key``, if it is present.

        The counterpart of :meth:`_close_chain` for an enum expansion: choice
        rows stop existing when the expansion collapses, so the index they
        occupied names whatever the rebuild put there. Both exits from an
        expansion — picking a choice and abandoning with ``esc`` — route through
        here, because two copies of this search is how the abandon kept the
        drift after the pick was fixed (UX round 2 U17, round 3 U20).

        Call it AFTER the repaint that rebuilds ``_rows``: it resolves against
        the current row list, not the one the expansion was open in.
        """
        for index, row in enumerate(self._rows):
            if row.kind == "setting" and row.setting is not None and row.setting.key == key:
                self._selected = index
                return

    def _close_chain(self) -> None:
        """Close the open chain and put the cursor back on its own row.

        The cursor has to be MOVED, not merely left where it was: the hop rows
        it may be sitting on stop existing when the chain closes, so an index
        left alone would land on whatever the rebuild put in their place.
        """
        chain = self._chain
        self._chain = None
        self._repaint()
        if chain is None:
            return
        for index, row in enumerate(self._rows):
            if row.kind == "chain" and row.chain == chain:
                self._selected = index
                break
        self._repaint()
        self._scroll_to_selection()

    def _delete_hop(self) -> None:
        """Remove the highlighted hop, or the whole chain from its key row.

        A HOP deletes outright: it is one line, and retyping it is cheap. A
        CHAIN asks first. Deleting a chain destroys every hop in it, `r` cannot
        bring it back (there is no shipped default to restore a user's own
        failover configuration from), and `d` sits one row from `enter`, which
        on the same row means "open" — so a user exploring the two keys the
        detail line names could destroy a multi-hop failover config by pressing
        the second one, with nothing on screen saying it happened (UX round 1,
        U5). The confirmation lives in the detail line rather than in a modal
        because the page is a mode for the reason the module docstring gives.
        """
        row = self._current()
        if row is None:
            return
        if row.kind == "chain" and row.chain is not None and self._confirm_delete != row.chain:
            self._confirm_delete = row.chain
            self._repaint()
            return
        chains, base = self._chain_edit()
        if row.kind == "hop" and row.chain in chains:
            hops = chains[row.chain]
            if 0 <= row.hop_index < len(hops):
                del hops[row.hop_index]
        elif row.kind == "chain" and row.chain in chains:
            del chains[row.chain]
            self._chain = None
        else:
            self._confirm_delete = None
            return
        self._confirm_delete = None
        if not self._save(lambda: settings_io.write_chains(self._manager, chains, base=base)):
            return
        self.post_message(SettingsChanged("retry.fallbackChains", chains))
        self._repaint()

    def _move_hop(self, delta: int) -> None:
        """Reorder the highlighted hop within its chain.

        Order IS the setting here — a cascade is tried top to bottom — so
        reordering has to be a first-class action rather than "delete and
        retype in the right place".
        """
        row = self._current()
        if row is None or row.kind != "hop" or row.chain is None:
            return
        chains, base = self._chain_edit()
        hops = chains.get(row.chain, [])
        index = row.hop_index
        target = index + delta
        if not (0 <= index < len(hops)) or not (0 <= target < len(hops)):
            return
        hops[index], hops[target] = hops[target], hops[index]
        if not self._save(lambda: settings_io.write_chains(self._manager, chains, base=base)):
            return
        # Follow the moved hop with the cursor: a reorder that left the
        # highlight on the row number rather than on the row's content makes a
        # second press move a different hop than the user is looking at.
        self._selected += delta
        self.post_message(SettingsChanged("retry.fallbackChains", chains))
        self._repaint()

    # -- keys ---------------------------------------------------------------
    def on_key(self, event) -> None:  # type: ignore[no-untyped-def]
        """Route keys the bindings do not own: the editor's, and the filter's.

        Handled here rather than as bindings because an OPEN EDITOR must own
        every printable key — a ``d`` typed into a model id cannot also be the
        delete-hop shortcut. The editor is checked first for exactly that
        reason, and the Esc LADDER (editor → chain → expansion → page, one press
        each) falls out of the same ordering.

        The editor owns its NAVIGATION keys for the same reason it owns the
        printable ones. Left/right/home/end were the keys a user reaches for
        mid-edit and the ones that leaked: unhandled they fell through to the
        page bindings, switched the read-only side pane while the user was
        typing, and — for ``home`` — discarded the edit and jumped to row 0
        (UX round 1, U2/U3).
        """
        key = event.key
        if self._capture is not None:
            # CAPTURE OWNS EVERY KEY, and it is checked before the editor and
            # before the Esc ladder because that is the whole point: a user
            # pressing a key to bind it must not have it interpreted, whatever
            # it is. The app's bindings are already disarmed
            # (`OperatorApp.check_action`), so this handler is the only thing
            # standing between the press and nothing at all — which is also
            # why `escape` has to be given its cancel meaning HERE rather than
            # being left to the app's `stop` binding or the page's own ladder,
            # neither of which can fire while capture is live.
            event.stop()
            event.prevent_default()
            if key == "escape":
                self._end_capture()
                self._repaint()
                return
            if key == "enter" and self._capture.key:
                # The confirm. Reserved as a bindable key precisely so it stays
                # available as the accept gesture, which is the page's contract
                # everywhere else: enter opens, enter accepts, esc cancels.
                self._commit_capture()
                self._repaint()
                return
            self._capture_key(key)
            return
        if self._editing is not None:
            # Is a suggestion dropdown live for this editor? Computed once so the
            # branches below read the same state, and only ever true on the two
            # suggest keys with a fed catalogue and matches showing.
            has_suggestions = bool(self._suggest_rows())
            if key == "escape":
                event.stop()
                event.prevent_default()
                if has_suggestions:
                    # The extra Esc rung the dropdown adds (mirrors the enum
                    # expansion's own rung in the page-level Esc ladder below):
                    # the first Esc closes the SUGGESTIONS, a second cancels the
                    # editor. A user who opened the list to look at it backs out
                    # of it without losing what they typed.
                    self._suggest_dismissed = True
                    self._repaint()
                    return
                self._cancel_edit()
                self._repaint()
                return
            if key in ("up", "down", "ctrl+p", "ctrl+n") and has_suggestions:
                # The dropdown owns the arrows AND the readline pair while it is
                # showing — there is no cursor to move on the page (the editor
                # holds it), so browsing the list is what a user reaches for.
                # `ctrl+p`/`ctrl+n` move the highlight exactly as `/model`'s
                # picker binds them (review round 1, U2): a user who learned that
                # surface must not press ctrl+n mid-edit and be thrown to another
                # section with their typing gone. Wraps, like the model picker's
                # own `move`.
                event.stop()
                event.prevent_default()
                count = len(self._suggestions())
                delta = -1 if key in ("up", "ctrl+p") else 1
                self._suggest_index = (self._suggest_index + delta) % max(count, 1)
                self._repaint()
                return
            if key in ("pageup", "pagedown") and has_suggestions:
                # Page the highlight by a windowful, CLAMPED (not wrapping),
                # mirroring `ModelPicker.page` — a PgDn that silently returned to
                # the top of the list would read as the list resetting itself.
                # The step is the visible window so one press moves a screenful
                # of suggestions, matching `/model`.
                event.stop()
                event.prevent_default()
                count = len(self._suggestions())
                step = _SUGGEST_ROWS * (1 if key == "pagedown" else -1)
                self._suggest_index = max(0, min(count - 1, self._suggest_index + step))
                self._repaint()
                return
            if key == "tab" and has_suggestions:
                # Tab COMPLETES the highlighted suggestion into the buffer and
                # keeps the editor open, exactly as the model picker's Tab does
                # (`_complete_model`). It never saves — only Enter on the chosen
                # value writes (the page's #440 contract).
                suggestion = self._highlighted_suggestion()
                if suggestion is not None:
                    event.stop()
                    event.prevent_default()
                    self._accept_suggestion(suggestion)
                    return
            if key == "enter":
                event.stop()
                event.prevent_default()
                # Enter on a live dropdown ACCEPTS the highlighted suggestion
                # into the buffer first, THEN saves it — so arrowing to a row
                # and pressing Enter stores that row without a separate Tab. When
                # the buffer already equals the highlighted value (the common
                # case: the user typed it in full, or Tab-completed it), the
                # accept is a no-op and the save runs on what is there. A custom
                # value the catalogue does not match has no highlight, so Enter
                # saves the typed text directly — the "suggestions assist, never
                # constrain" contract.
                #
                # GATED ON A NON-EMPTY BUFFER (review round 1, BLOCKER). An empty
                # buffer still yields a highlight — `_suggestions()` returns the
                # WHOLE catalogue when nothing is typed, so row 0 (`anthropic`)
                # is "highlighted" over content the user never chose. Accepting
                # it would write that provider instead of honouring the
                # `empty_unsets` clear-to-unset gesture: clearing `hosting` and
                # pressing Enter must UNSET it, not silently store the top row
                # (the U1 blocker `_commit_edit` fixes and this guard must not
                # re-open). So an empty buffer falls straight through to
                # `_commit_edit`, whose `empty_unsets` branch does the unset.
                suggestion = self._highlighted_suggestion()
                if (
                    suggestion is not None
                    and self._buffer.strip()
                    and self._buffer.strip() != suggestion.value
                ):
                    self._accept_suggestion(suggestion)
                self._commit_edit()
                return
            if key == "right" and has_suggestions and self._caret == len(self._buffer):
                # Right-at-the-end accepts the ghost, the composer's own gesture:
                # the ghost previews what completing appends, and pushing the
                # caret past the tail is the natural "take it". Only when a ghost
                # is actually shown (caret at end AND an append-honest match),
                # else `right` falls through to ordinary caret movement below.
                if self._suggest_ghost():
                    suggestion = self._highlighted_suggestion()
                    if suggestion is not None:
                        event.stop()
                        event.prevent_default()
                        self._accept_suggestion(suggestion)
                        return
            if key == "backspace":
                event.stop()
                event.prevent_default()
                # Deletes at the CARET, not off the tail: the caret exists so a
                # typo in the middle of a long endpoint is fixable in place.
                if self._caret > 0:
                    self._buffer = self._buffer[: self._caret - 1] + self._buffer[self._caret :]
                    self._caret -= 1
                # Editing the buffer is a request to re-filter, so a dismissed
                # dropdown comes back and the highlight resets to the best match.
                self._reopen_suggestions()
                self._repaint()
                return
            if key == "delete":
                event.stop()
                event.prevent_default()
                self._buffer = self._buffer[: self._caret] + self._buffer[self._caret + 1 :]
                self._reopen_suggestions()
                self._repaint()
                return
            if key in ("left", "right", "home", "end"):
                event.stop()
                event.prevent_default()
                if key == "left":
                    self._caret_left()
                elif key == "right":
                    self._caret_right()
                else:
                    # HOME/END move within the BUFFER, not the page. `home`
                    # previously ran `action_jump(0)`, which cancelled the edit
                    # and left the user 25 rows from where they were.
                    self._caret = 0 if key == "home" else len(self._buffer)
                    self._repaint()
                return
            if key in ("pageup", "pagedown", "ctrl+p", "ctrl+n"):
                # SWALLOWED as a no-op whenever no dropdown is live to page —
                # the dropdown branches above already consumed these when it was
                # (review round 1, U2). An OPEN EDITOR must own every navigation
                # key the same way it owns the printable ones (this method's own
                # docstring), and these leaked to the page bindings: mid-edit
                # they cancelled the editor, DISCARDED the typed value and
                # teleported the cursor to another section — the exact leak
                # `left/right/home/end` were intercepted to stop, simply omitted
                # from that fix. Inert here rather than paging is correct: with
                # no dropdown there is nothing to page, and losing the edit is
                # never the right answer to a scroll gesture. Covers both the
                # suggest editor with the list dismissed/empty and every other
                # text editor on the page (`retry.maxRetries`, an endpoint).
                event.stop()
                event.prevent_default()
                return
            char = getattr(event, "character", None)
            if char and char.isprintable():
                event.stop()
                event.prevent_default()
                self._buffer = self._buffer[: self._caret] + char + self._buffer[self._caret :]
                self._caret += 1
                # Typing filters the list, so an earlier Esc-dismissal is undone
                # and the highlight resets to the new best match.
                self._reopen_suggestions()
                self._repaint()
            return
        if key == "escape" and self._confirm_delete is not None:
            # An unanswered "delete this chain?" is backed out of before any
            # other Esc meaning applies, so the key that cancels the ask is the
            # key the ask itself advertises.
            event.stop()
            event.prevent_default()
            self._confirm_delete = None
            self._repaint()
            return
        if key == "escape" and self._chain is not None:
            # The rung the ladder was missing (UX round 1, U4). The enum
            # expansion below DOES consume Esc, so a cascade — the only
            # multi-level editor on the page, and the one place a user is two
            # levels down — dumping them out of the whole page taught a rule and
            # then broke it. Closing leaves the cursor on the chain's own row.
            event.stop()
            event.prevent_default()
            self._close_chain()
            return
        if key == "escape" and self._expanded is not None:
            # Rung three of the ladder: Esc closes the EXPANSION before it
            # closes the page, so a user who opened a dropdown to look at it can
            # back out of it without losing the whole surface.
            #
            # The cursor returns to the SETTING row, exactly as `action_activate`
            # does when a choice is picked. U17 fixed the pick and left the
            # abandon, so backing out of `tui.theme` from its 34th member landed
            # the cursor 34 rows away with `r default` lit on an unrelated
            # setting two sections down (UX round 3, U20) — and backing out is
            # the MORE conservative gesture of the two, so it must not be the
            # one that moves you. `_close_chain` is the model this follows.
            event.stop()
            event.prevent_default()
            owner = self._expanded
            # `esc` is the named cancel, so it is the route the preview revert
            # has to be most obviously correct on: the app snaps back to the
            # theme the user opened on, in the same frame the expansion
            # collapses. That snap-back is the feature and not a glitch — it is
            # the visual statement that nothing was kept (#440 §3).
            self._revert_preview()
            self._expanded = None
            self._repaint()
            self._select_setting_row(owner)
            self._repaint()
            self._scroll_to_selection()
            return
        row = self._current()
        if row is not None and row.kind in ("hop", "chain"):
            if key in ("d", "delete"):
                event.stop()
                event.prevent_default()
                self._delete_hop()
                return
            if key in ("shift+up", "shift+down") and row.kind == "hop":
                event.stop()
                event.prevent_default()
                self._move_hop(-1 if key == "shift+up" else 1)
                return

    # -- mouse --------------------------------------------------------------
    # Every handler stops its event so one gesture does not also move the page
    # beneath, the discipline every mouse handler in this app follows.
    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """Primary click SELECTS the row, and activates it if already selected.

        Select-then-activate rather than activate-on-first-click, cf.
        ``session_picker``: these rows write config, and a single stray click
        landing on "tool approval mode" should move the cursor there so the
        user can see what they are about to change, not change it.

        Button 1 only: a right-click asking for a context menu and a
        middle-click paste must not be able to write a setting.

        Deliberately does NOT scroll. A click names a row the user is already
        looking at, so moving the cursor there can never put it off screen —
        and a view that re-centred on every click would jump under the pointer
        for no gain.
        """
        if getattr(event, "button", 1) != 1:
            return
        index = self._index_at(event)
        if index is None:
            return
        event.stop()
        row = self._rows[index]
        if row.kind == "suggest" and row.suggestion is not None:
            # A click on a dropdown row completes the buffer to its value, then
            # a SECOND click on that same already-completed row SAVES — the
            # click-once-select / click-again-activate rhythm the setting rows
            # themselves use just below, extended so a mouse user has a path to
            # the write (review round 1, U4). Without it, clicking a suggestion
            # filled the buffer and then dead-ended: a second click re-completed
            # to no effect and only the keyboard's Enter could save. The commit
            # still goes through the one Enter path, so `empty_unsets` and
            # validation behave identically to pressing Enter.
            already = self._suggest_index == row.hop_index and self._buffer == row.suggestion.value
            self._suggest_index = row.hop_index
            self._accept_suggestion(row.suggestion)
            if already:
                self._commit_edit()
            return
        if not row.selectable:
            # A click on a header or a group line is still a click AWAY from a
            # listening row, and the cost of treating it as nothing is the app
            # left with every binding disarmed. The cursor deliberately does
            # not move — an unselectable row is not a destination — so this
            # cancels the capture and changes nothing else.
            if self._capture is not None:
                self._end_capture()
                self._repaint()
            return
        if index == self._selected:
            # Click-to-start and click-to-confirm both land here, through the
            # same select-then-activate rhythm every other row uses: the first
            # click selects, the second opens capture, and the third — on a row
            # now holding a detected key — confirms it. A mouse user therefore
            # has a complete route through the gesture without touching the
            # keyboard except to press the key being bound.
            self.action_activate()
            return
        # WHICH row was clicked is resolved before the commit and WHERE it
        # ended up after it. A click carries an explicit target — the label the
        # user could see under the pointer — so it is the one gesture that must
        # not be re-derived from the y afterwards: `_leave_row` commits, a
        # commit on an add row inserts rows above the click, and both the stale
        # index and a re-read of the same y then name a row the user never
        # aimed at. Clicking `Theme` landed on a hop three rows away (review
        # round 2, U13). The identity travels with the row across the rebuild.
        wanted = row.identity
        if not self._settle_row():
            return
        settled = next(
            (index for index, candidate in enumerate(self._rows) if candidate.identity == wanted),
            None,
        )
        if settled is None or not self._rows[settled].selectable:
            return
        self._selected = settled
        # A click can land outside an open choice group, which is a way of
        # leaving it exactly as an arrow past its end is — same rule, same
        # cancel, same preview revert (invariant 8). Deliberately does NOT
        # scroll: a click names a row the user is already looking at.
        self._land(scroll=False)

    def on_mouse_move(self, event) -> None:  # type: ignore[no-untyped-def]
        index = self._index_at(event)
        if index != self._hovered:
            self._hovered = index
            self._repaint()
        # The hand pointer over an actionable row only; the headers and the
        # page's padding keep the default shape, so the pointer itself says
        # which rows do something.
        actionable = index is not None and self._rows[index].selectable
        self.styles.pointer = "pointer" if actionable else "default"

    def on_leave(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._hovered is not None:
            self._hovered = None
            self._repaint()
        self.styles.pointer = "default"

    def on_mouse_scroll_down(self, event) -> None:  # type: ignore[no-untyped-def]
        event.stop()
        self._scroll_rows(1)

    def on_mouse_scroll_up(self, event) -> None:  # type: ignore[no-untyped-def]
        event.stop()
        self._scroll_rows(-1)

    def _scroll_rows(self, delta: int) -> None:
        """Wheel movement — the VIEWPORT moves and the cursor stays put.

        ONE SOURCE OF TRUTH FOR THE VIEWPORT
        ------------------------------------
        This method used to move the CURSOR by a row and then call
        ``_scroll_to_selection``, which re-derived the viewport from the cursor.
        The body is a ``ScrollableContainer``, so the container ALSO owns a
        scroll offset that the wheel and the scrollbar drive directly — two
        positions for one view, each able to overwrite the other. The user-
        visible result was a bounce, reported against v0.43.10 and reproduced at
        100x30 (viewport 14, virtual 60, ``max_scroll_y=46``):

            notch 23: scroll_y=46/46  selected=1   <- wheeled to the bottom
            notch 24: scroll_y= 2/46  selected=2   <- BOUNCE, back to the top

        The path is worth stating because it is NOT the obvious one. Textual
        handles the wheel on the container first (``_scroll_down_for_pointer``)
        and stops the event while it still has somewhere to go, so over the list
        this method never ran at all. It ran only once the container hit its
        limit and let the event bubble — at which point the cursor, still parked
        on row 1 from before the gesture, moved one row and dragged the viewport
        46 rows back with it. Wheeling to the bottom of a list is precisely how
        a user arrives at that state, which is why the bug reads as the page
        snapping back the moment you reach the end.

        It also made the gesture POSITION-DEPENDENT: the same notch scrolled the
        viewport over the list, and moved the cursor over the title, the detail
        row or the side pane, because only the body region consumed the event.
        One page, two scroll models, chosen by where the pointer happened to be.

        So the wheel is now the container's gesture everywhere: it moves the
        viewport, the cursor stays on the row the user put it on, and the cursor
        is allowed to go off screen. That is the model list UIs and editors use,
        it is the only model under which the scrollbar thumb tells the truth,
        and it is what makes "scroll to the bottom" stay at the bottom. The
        cursor keeps its own claim on the viewport for the KEYS that move it
        (:meth:`_scroll_to_selection`), and the two claims can no longer fight
        because only one of them is driven by any given gesture.

        THE RETURN TRIP is the cost of that, and it is worth stating plainly:
        once the cursor is off screen, the next key that touches it snaps the
        view back to wherever it was parked — measured at 100x30, 12 notches
        down and then `down` moves the viewport 22 rows in one frame, and the
        content the user was reading is gone. The destination is correct (the
        cursor did move by exactly the one row asked for) and the user can wheel
        straight back, but it is a jump with no cue (UX round 1, U2). Every key
        that acts on the cursor now behaves the same way, including `enter` and
        `r` (:meth:`_reveal_cursor`), so the page is at least consistent about
        it; softening the jump itself would need a cue on the frame and belongs
        with the edit-mode redesign that owns this page's chrome (#440).

        Clamping is unchanged and now comes from the container, which cannot
        scroll past either end — so the wheel still never teleports to the other
        end of the list (AGENTS.md, "Wrapping vs clamping").

        No commit semantics are involved: this moves the view, never the cursor,
        so it neither writes a value nor settles an open editor.

        A THEME PREVIEW deliberately SURVIVES a wheel gesture, and this is a
        conscious departure from #440's §2.3 table, which lists the wheel among
        the routes that revert. That table was written against the pre-#447
        page, where the wheel moved the CURSOR and therefore genuinely left the
        choice group. It no longer does: the wheel moves the viewport and the
        cursor stays on the choice the user put it on, so nothing has left the
        group and there is nothing to cancel. Reverting here would mean the
        theme snapped back because the user glanced down the page — the same
        surprise this method's own docstring rejects for the inline editor one
        paragraph below. The spec anticipated exactly this (§7.5: "rebase onto
        [the scroll fix] rather than the other way round").

        The preview is still reverted by every gesture that actually leaves:
        `esc`, an arrow out of the group, a click elsewhere, and leaving the
        page. There is also a mechanical reason not to put it here — Textual
        stops the wheel on the body container while it can still scroll, so
        this method only runs at the very end of the list, and a revert hung on
        it would fire for some wheel gestures and not others.

        BEHAVIOUR CHANGE, stated here because this is where the next reader
        looks: the previous implementation called ``_cancel_edit()`` on every
        notch, so wheeling away from a row with the inline editor open
        discarded the edit. It does not any more, and that is deliberate under
        this model — the wheel is a LOOK, and cancelling someone's half-typed
        value because they glanced elsewhere would be the worse surprise. The
        consequence to know about is that the editor stays live and
        keyboard-reachable while scrolled off screen: keystrokes go on entering
        it, and ``enter`` commits it, with nothing about it on the frame. That
        is bounded by :meth:`_reveal_cursor`, which brings the editing row back
        into view before ``enter`` acts on it (review round 1, S2).
        """
        try:
            # Accumulated from `scroll_target_y`, NOT from `scroll_relative`.
            # `scroll_relative` adds to the CURRENT offset, so several notches
            # arriving before the next refresh each compute from the same stale
            # position and collapse into one — 40 notches moved the viewport two
            # rows. `scroll_target_y` is where the container is already headed,
            # which is what Textual's own `_scroll_down_for_pointer` adds to, so
            # a fast flick travels the same distance here as it does over the
            # list. Textual clamps the target to `[0, max_scroll_y]`.
            #
            # `immediate=True` for the same reason: the default defers the move
            # to `call_after_refresh`, so `scroll_target_y` still reads the old
            # position for every notch that arrives before that refresh and the
            # accumulation above collapses anyway. Textual's own wheel handler
            # reaches `_scroll_to` synchronously; this is that path, spelled
            # through the public API.
            # The LIVE sensitivity, not a copy of it: `scroll_sensitivity_y` is
            # a per-instance attribute, so a constant here desynchronises this
            # handler from the container's own (see `_WHEEL_ROWS`).
            step = getattr(self.app, "scroll_sensitivity_y", _WHEEL_ROWS)
            self._body.scroll_to(
                y=self._body.scroll_target_y + delta * step,
                animate=False,
                immediate=True,
            )
        except Exception:
            # The container has no size before layout; a wheel notch that
            # arrives that early has no viewport to move and is dropped rather
            # than falling back to moving the cursor, which is the behaviour
            # this method exists to stop.
            return

    def _index_at(self, event) -> int | None:  # type: ignore[no-untyped-def]
        """Row index under a mouse event, or ``None`` outside the list.

        Measured against the BODY's region and offset by its scroll, because
        the list is one painted Static: a click anywhere in it reports a y
        relative to the whole block, and the container may be scrolled. Guarded
        the way ``session_picker._index_at`` is — a false positive here writes
        a setting.
        """
        try:
            region = self._body.region
        except Exception:
            return None
        x, y = event.screen_x, event.screen_y
        if not region.contains(x, y):
            return None
        index = (y - region.y) + self._body.scroll_offset.y
        if 0 <= index < len(self._rows):
            return index
        return None

    # -- painting -----------------------------------------------------------
    def _repaint(self) -> None:
        if self._reload_pending and not self._mid_gesture():
            # A config change arrived mid-gesture (`reload_from_disk`); the
            # gesture has ended, so adopt the newer file before painting —
            # through the same parse guard, so a file broken in the meantime
            # stays in place and the reload stays pending.
            self._reload_safely()
        # Height ladder BEFORE the paints: it toggles `display` / padding
        # on the chrome widgets, which is what the layout reads, and the
        # paints (detail text, pane budget) have to see the same decision.
        self._apply_height_ladder()
        self._rows = self._rows_for_paint()
        indices = self._selectable()
        if indices and self._selected not in indices:
            # A rebuild can drop the row the cursor was on (an expansion
            # closing, a chain deleted). Land on the nearest surviving row
            # rather than resetting to the top, which would lose the user's
            # place for a change they made three sections down.
            self._selected = min(indices, key=lambda index: abs(index - self._selected))
        self._paint_list()
        self._paint_pane()
        band_rows = self._detail_rows
        self._paint_detail()
        if self._detail_rows != band_rows:
            # The detail band just grew or shrank (a listed help wrapping past
            # two rows, QA round 2 Q1), so the list and pane were budgeted
            # against the old chrome height: repaint them against the new one
            # and re-park the cursor, which the grown band may now cover. Only
            # on that flip — the detail decides its height from the cursor row,
            # so it cannot be known before `_paint_detail` runs.
            self._paint_list()
            self._paint_pane()
            self._scroll_to_selection()
        self._paint_chrome()

    def _paint_list(self) -> None:
        width = self._list_width()
        # ONE ink bundle for the whole list. Resolved here rather than inside
        # `_row_text` because the five `Style` constructions were 5xN per paint
        # and N is the row count — see `_RowStyles`.
        styles = _RowStyles.resolve()

        def compose(index: int) -> Text:
            line = self._row_text(self._rows[index], index, width, styles)
            # Clipped rather than allowed to wrap. A wrapped row breaks the
            # one-row-per-setting contract the cursor and the click handler
            # both depend on: `_index_at` maps a click's y to a row index, so a
            # row occupying two lines would make every click below it land on
            # the wrong setting.
            line.truncate(width, overflow="ellipsis")
            # Fitting can move the ellipsis ahead of a closing PDI; rebuild only
            # the delimiters still open on this FINAL painted row.
            balance_display_line(line)
            return line

        # WHICH LINES MAY HAVE CHANGED.
        #
        # The cursor and the hover are the two positions the page inks
        # differently, so a pure cursor move dirties at most four lines: the
        # old and new selection, the old and new hover. Hotkey capture also
        # changes only the selected row: listening, replacement, refusal and
        # cancellation are covered by this same dirty set. Do not put the
        # capture key in the whole-list token; that would flush every cached
        # strip on each captured press. The rendered capture-transition test
        # checks this with the integrated per-line renderer.
        #
        # But a row's TEXT can change with the row list and the cursor both
        # unmoved. `r` on a malformed cascade rewrites the config, and the
        # empty-state row goes from `malformed cascade — press r to clear it`
        # to `no cascade configured` at the same index, in a list of the same
        # length. Deriving the dirty set from the cursor alone left that line
        # stale on the frame while the model held the new text — caught by
        # `test_r_clears_a_malformed_cascade_and_the_frame_does_not_contradict
        # _itself`, which asserts on the COMPOSITOR output rather than on a
        # model string, which is precisely why it caught it.
        #
        # So anything a row reads BESIDES its own identity and the cursor is
        # folded into one token, and a token change dirties every line. That is
        # a whole-list recompose on a config write (rare, and already the
        # expensive path) and nothing at all on a keypress. The alternative —
        # enumerating which rows a given write can affect — is the stale-frame
        # bug waiting to be reintroduced by the next setting that renders
        # something derived.
        token = self._paint_token()
        if token != self._painted_token:
            self._painted_token = token
            dirty: Sequence[int | None] = range(len(self._rows))
        else:
            dirty = (self._painted_selected, self._selected, self._painted_hovered, self._hovered)
        self._painted_selected = self._selected
        self._painted_hovered = self._hovered
        # Pin the Static to the row count so the container's virtual size
        # equals the list and Textual scrolls the difference. `auto` collapses
        # it to the handed content with no room to scroll — and it does so
        # HARDER now that the widget renders per line: with `height: auto` the
        # widget measured its content as ONE row and painted a single line of a
        # 96-row list. Set BEFORE `set_source`, whose row-count branch relays
        # out and must measure against the new height.
        self._list.styles.height = max(len(self._rows), 1)
        # The rows are COMPOSED ON DEMAND rather than up front, which is what
        # keeps a keypress off the 82 rows that are not on screen; the widget
        # asks for the lines it is about to paint (see `_ListStatic`).
        self._list.set_source(compose, len(self._rows), dirty)

    def _paint_token(self) -> tuple[Any, ...]:
        """Everything a row's TEXT depends on except its identity and the cursor.

        Compared as a whole rather than per row: a mismatch repaints the list,
        which is what a config write should cost. See `_paint_list` for why the
        cursor-only dirty set was not enough.

        HOW TO KEEP THIS TRUE, because the docstring above is a promise the next
        author will build on rather than re-derive. Anything ``_row_text`` reads
        TRANSITIVELY must appear here, and "transitively" is the whole trap: the
        catalogues below are not touched by ``_row_text`` itself, they are four
        calls down (``_row_text`` -> ``_editor_text`` -> ``_suggest_ghost`` ->
        ``_highlighted_suggestion`` -> ``_suggestions``). They were missing, and
        a same-length catalogue swap through ``load()`` painted a stale
        suggestion dropdown while the model held the new one — the failure is
        silent by construction, because a paint cache that returns the wrong
        answer looks exactly like one that returns the right answer.

        Derive this list by walking that call graph, not from memory. An AST
        walk from ``_row_text`` over this class's own methods, differenced
        against the attributes named here, takes a minute and is what found the
        omission; the only reads it turns up that are deliberately absent are
        ``_selected`` and ``_hovered`` (the cursor and hover, which the dirty
        set in `_paint_list` handles per line precisely so a cursor move does
        NOT invalidate the list) and ``_TWO_COLUMN_MIN_WIDTH`` (a class
        constant, and the width it feeds is already covered by
        ``_list_width()``).

        The config VALUES are in here because most rows render a stored value
        and its changed-vs-default ink; ``repr`` of the values mapping measures
        4.3 µs, against a press this saves milliseconds on. The editor state is
        here because an open editor paints a buffer and a caret into its row.
        """
        return (
            repr(self._manager.get_config().values),
            self._editing,
            self._buffer,
            self._caret,
            self._expanded,
            self._chain,
            self._confirm_delete,
            self._suggest_index,
            self._suggest_dismissed,
            theme_mod.get_theme_epoch(),
            # The same reason as the theme epoch: the registry's strings were
            # re-materialised in place by the locale move, and nothing else in
            # this token necessarily changed, so without the locale the cached
            # strips would keep painting the previous language.
            active_locale(),
            self._list_width(),
            # The two suggestion catalogues, by CONTENT rather than by length.
            # `load()` replaces both lists wholesale, and a same-length swap
            # (two providers exchanged for two others) leaves every other
            # member of this token unchanged — which is precisely the case that
            # painted a stale dropdown, because `_suggest_index` normally moves
            # and masks the omission.
            #
            # The whole `ModelRow` rather than its selector: a suggestion row
            # renders the model id, the selector AND `_suggestion_detail`'s
            # provider/price note, so keying on the selector alone would miss a
            # re-priced catalogue. `ModelRow` is a frozen dataclass and hashable,
            # so it is a valid tuple member and compares by value.
            tuple(self._provider_catalogue),
            tuple(self._model_catalogue),
        )

    @property
    def _list_text(self) -> Text:
        """The composed list as one ``Text``.

        Kept as a PROPERTY over the widget's per-row content rather than as a
        second stored copy: the rows moved into `_ListStatic` for the per-line
        cache, and a duplicate joined block would be a second source of truth
        that could disagree with the frame. Read by `render_lines_for_test` and
        by the page's own tests.
        """
        return self._list.rendered_text()

    def _invalidate_paint_caches(self) -> None:
        """Force the next paint to rasterise from scratch.

        For the changes that leave the CONTENT identical while invalidating the
        strips measured from it — a resize (a strip is only meaningful at the
        width it was measured for) being the reachable one. Theme changes are
        keyed on the epoch inside the caches themselves and need no call here.
        """
        self._list.invalidate_lines()
        for surface in (self._title, self._rule, self._detail, self._pane_view):
            surface.forget_painted()

    def _row_text(
        self, row: "_Row", index: int, width: int, styles: "_RowStyles | None" = None
    ) -> Text:
        """Compose one painted line.

        ``styles`` is the per-paint ink bundle (:class:`_RowStyles`). It is
        OPTIONAL so the many call sites that paint a single row — and any
        caller outside this module — keep working unchanged; passing it is what
        lets ``_paint_list`` resolve the five theme colours once for the whole
        list instead of once per row (see :class:`_RowStyles`).
        """
        selected = index == self._selected
        hovered = index == self._hovered
        line = Text(no_wrap=True, overflow="ellipsis")
        if styles is None:
            styles = _RowStyles.resolve()
        dim = styles.dim
        muted = styles.muted
        fg = styles.fg
        accent = styles.accent
        faint = styles.faint

        if row.kind == "header" and row.section is not None:
            # The scope tag rides the SECTION header, right-aligned and dim: it
            # answers "when does this take effect" once per group rather than
            # fifty times down the page. See the module docstring.
            head = Text(no_wrap=True)
            head.append(_paint(row.section.title, source_locale="en"), style=fg + Style(bold=True))
            # The tag sheds its PREFIX before it sheds the scope itself: on a
            # narrow body "takes effect: new sessions" does not fit beside the
            # title, and the half that carries the meaning is the scope. Dropped
            # entirely only when even the bare scope will not fit, which is the
            # one case where a clipped tag would be worse than none.
            # `retired` is the one section whose SCOPE is not the honest
            # answer (design review round 2, D8). Its keys are read and do
            # nothing, so `takes effect: new launch` promises a relaunch will
            # make them work — while the description one line below says the
            # opposite, and the config-change notice now says "is retired and
            # does nothing" about the very same key. Two surfaces describing
            # one key two different ways is the defect class D1 fixed in the
            # notice; this is the same thing pointing the other way.
            #
            # Special-cased HERE rather than by adding a fourth `Scope` member:
            # scope answers "when does a change take effect", and "never,
            # because this key is inert" is a property of the section, not a
            # new point on that timeline. A fourth member would have to be
            # handled by every consumer of `Scope` to say one thing about one
            # section.
            scope_msg = (
                _sv.scope_never()
                if row.section.name == "retired"
                else _SCOPE_WORDS[row.section.scope]()
            )
            # The PLAIN word goes into the sentence; each painted string is
            # projected once (see `_raw_sv`).
            full = _t_sv(_sv.section_takes_effect(scope=_raw_sv(scope_msg)))
            short = _t_sv(scope_msg)
            # LEFT-aligned on one shared column, not right-aligned against each
            # title. Right-aligning made the tag's position depend on the
            # title's length, so `Model` and `Failover and retry` — two headers
            # of the same rank — put their tags two cells apart and the eye read
            # the difference as an accident rather than as a grid (design round
            # 1, D3). The column is the value column the settings rows already
            # align on, so the tag lands on structure the page already has.
            room = width - _VALUE_COLUMN
            tag = full if cell_len(full) <= room else (short if cell_len(short) <= room else "")
            if tag and cell_len(head.plain) < _VALUE_COLUMN:
                head.append(" " * (_VALUE_COLUMN - cell_len(head.plain)))
                head.append(tag, style=dim)
            return head

        if row.kind == "empty":
            line.append(" " * _CHOICE_INDENT)
            line.append(row.text, style=dim)
            return line

        if row.kind == "suggest" and row.suggestion is not None:
            # A dropdown row under the edited setting. Indented one level in from
            # the setting (like an enum choice) so it reads as belonging to that
            # row, and highlighted by `_suggest_index` — NOT by `_selected`,
            # which stays on the setting row while the list is browsed. The
            # highlight is a reverse marker plus the accent-inked value, matching
            # the `●`/cursor vocabulary the choice rows already use, so the
            # highlighted row is legible on a monochrome terminal too.
            highlighted = row.hop_index == self._suggest_index
            line.append(" " * (_CHOICE_INDENT - 2))
            marker_style = accent if highlighted else dim
            line.append(f"{_CURSOR} " if highlighted else "  ", style=marker_style)
            line.append(row.suggestion.label, style=fg if highlighted else muted)
            if row.suggestion.detail:
                line.append(f"  {row.suggestion.detail}", style=faint)
            # A `pos/total` cue on the HIGHLIGHTED row, only when the list is
            # windowed (more matches than fit), so a user arrowing a long
            # catalogue can tell where they are and how many remain — the
            # position/count the `/model` picker carries in its footer (review
            # round 1, U3). Only on the highlight and only when it means
            # something (windowed), so it never clutters a short list that shows
            # in full. `hop_index` is 0-based; +1 reads as a human position.
            total = len(self._suggestions())
            if highlighted and total > _SUGGEST_ROWS:
                line.append(f"  {row.hop_index + 1}/{total}", style=dim)
            return line

        marker = f"{_CURSOR} " if selected else "  "
        base = fg if selected else (muted if hovered else muted)

        if row.kind == "note":
            # ``muted``, not ``faint``: the design round 1 gate measured
            # ``faint`` at 1.97:1 on the dark ground and 2.08:1 on the
            # light one, and this sentence is the only user-facing
            # statement of the Urdu limitation. ``muted`` measures
            # 8.62:1 dark and 7.18:1 light.
            line = Text(no_wrap=True, overflow="ellipsis")
            line.append(" " * _NOTE_INDENT, style=styles.dim)
            line.append(_paint(row.text, source_locale="en"), style=styles.muted)
            return line

        if row.kind == "choice" and row.choice is not None and row.setting is not None:
            current = settings_io.read_setting(self._manager, row.setting)
            chosen = current == row.choice.value
            line.append(" " * (_CHOICE_INDENT - 2))
            line.append(marker, style=accent if selected else dim)
            # The chosen member is marked rather than merely coloured: a colour
            # difference alone does not survive a monochrome terminal, and
            # "which one am I on" is the question the expansion exists to answer.
            line.append("● " if chosen else "○ ", style=accent if chosen else dim)
            choice_label = _choice_label(row.setting, row.choice)
            line.append(choice_label, style=base)
            if row.choice.value == settings_io.setting_default(self._manager, row.setting):
                # Which member reset restores, named in the list rather than inferred
                # from the ink (#440 §2.2). This is the information the
                # collapsed row never carried and the reason a two-member bool
                # expansion is not empty ceremony: `●` says what is stored and
                # `(default)` says what `r` would give back, so the user can
                # see the difference between "I chose this" and "this is what
                # it came with" before touching anything.
                line.append(_t(_x.settings_view_default_marker()), style=dim)
            if row.choice.description and not _description_needs_its_own_rows(
                row.setting, row.choice
            ):
                line.append(f"  {_paint(row.choice.description, source_locale='en')}", style=faint)
            # A description painted by `_note_rows` above it is shown whole,
            # wrapped; repeating it here is the truncated copy the expansion
            # exists to stop showing (the language row's rule, now shared with
            # the auto mode's exemption).
            return line

        if row.kind == "chain" and row.chain is not None:
            hops = settings_io.read_chains(self._manager).get(row.chain, [])
            line.append(" " * (_ROW_INDENT))
            line.append(marker, style=accent if selected else dim)
            line.append("▾ " if self._chain == row.chain else "▸ ", style=dim)
            line.append(row.chain, style=base)
            line.append(
                _t(_x.settings_view_hop_count(count=len(hops), shown=str(len(hops)))),
                style=faint,
            )
            return line

        if row.kind == "hop":
            editing = self._editing == f"hop:{row.chain}:{row.hop_index}"
            line.append(" " * _CHOICE_INDENT)
            line.append(marker, style=accent if selected else dim)
            line.append(f"{row.hop_index + 1}. ", style=dim)
            if editing:
                line.append_text(self._editor_text())
            else:
                line.append(row.hop, style=base)
                if selected:
                    line.append(_t(_x.settings_view_reorder_hint()), style=faint)
            return line

        if row.kind in ("hop_add", "chain_add"):
            target = f"hopadd:{row.chain}" if row.kind == "hop_add" else "chainadd"
            editing = self._editing == target
            indent = _CHOICE_INDENT if row.kind == "hop_add" else _ROW_INDENT
            line.append(" " * indent)
            line.append(marker, style=accent if selected else dim)
            if editing:
                line.append_text(self._editor_text())
            else:
                label = _t_sv(_sv.row_add_hop() if row.kind == "hop_add" else _sv.row_add_chain())
                line.append(label, style=base if selected else dim)
            return line

        setting = row.setting
        if setting is None:
            return line
        line.append(" " * _ROW_INDENT)
        line.append(marker, style=accent if selected else dim)
        # Fit registry source first; projection controls must never be sliced.
        label = _paint(
            truncate_cells(setting.label, _LABEL_BUDGET),
            source_locale="en",
        )
        line.append(label, style=base)
        pad = max(1, _VALUE_COLUMN - cell_len(line.plain))
        line.append(" " * pad)
        if self._editing == setting.key:
            line.append_text(self._editor_text())
            return line
        value = settings_io.read_setting(self._manager, setting)
        # Routed through `is_default` rather than through `value !=
        # setting.default` (#440 §4.3). The two agree on all fifty rows of a
        # fresh config — measured — but they are not the same question, and the
        # one that matters is the one `r` acts on. Using the same predicate for
        # the INK, the footer's hint and the reset action is what stops those
        # three from ever disagreeing about whether a row is the user's own.
        changed = not settings_io.is_default(self._manager, setting)
        # A CHANGED value is painted in the foreground ink and a defaulted one
        # dim, so the config's actual shape is visible at a glance — which is
        # the state a user needs before they can decide what to reset.
        value_style = fg if changed else dim
        if setting.section == bridge_availability.BRIDGE_SECTION:
            # DESIGN ROUND 1, D1: the agent-messages rows carry the consent /
            # default-off explanation, and `dim` measures 3.77:1 on the light
            # theme's paper — under the 4.5:1 floor for normal text — where
            # `muted` is 7.18:1 light / 8.62:1 dark. Scoped to these rows;
            # `faint`/`dim` stay the rungs everywhere else.
            value_style = fg if changed else muted
        if setting.kind is Kind.READONLY or self._gated_off(setting):
            # A value under a switched-off master is INERT and reads as such:
            # the READONLY ink, whatever the value (design round 1, D1). The
            # master row itself keeps the ordinary changed/default ink (N3).
            value_style = dim
        if setting.kind is Kind.CASCADE and self._cascade_is_malformed(setting):
            # NOT `_render_value`, which would fall through to `str(value)` and
            # paint the corrupt Python repr as if it were the setting's value —
            # directly above a group line saying there is no cascade. The frame
            # then stated two contradictory things at once and a user could not
            # tell from it whether their chains existed (UX round 1, U1). `—`
            # is the page's existing glyph for "nothing to show here", and the
            # line below carries the explanation.
            line.append("—", style=dim)
            return line
        if setting.kind is Kind.HOTKEY:
            capture = self._capture
            if capture is not None and capture.setting_key == setting.key:
                # The row shows WHAT WAS DETECTED, not what the user meant.
                # That is the honest rendering: on a terminal that mangles a
                # chord the detected key is the only thing that will ever
                # fire, so echoing the intent would be a lie the user only
                # discovers later.
                if capture.key:
                    # The trailing `?` is a NON-COLOUR cue that the value is
                    # uncommitted. Pending and saved otherwise differed only by
                    # hue, and the only other distinction was the ABSENCE of
                    # the `▸` affordance — an absence reads as "less", not as
                    # "pending", and neither survives a monochrome or
                    # low-colour terminal (design round 1, D5). `?` rather than
                    # a second glyph because it asks the question the state
                    # actually poses, and the detail line answers it with
                    # `enter confirms`.
                    shown = keymap_mod.display_key(
                        capture.key, scope=keymap_mod.scope_of(capture.setting_key)
                    )
                    line.append(shown, style=accent)
                    line.append(" ?", style=accent)
                else:
                    line.append(_t(_x.settings_view_press_key()), style=accent)
                return line
            # An unbound hotkey (the composer-scope send rows ship unbound)
            # has an empty value: paint the page's "nothing to show" glyph
            # in dim ink rather than a blank cell, which reads as an unset
            # row the user has broken or never opened (D4). The empty string
            # is the omission encoding of unbound, so it is the only case
            # that paints this.
            if not str(value):
                line.append("—", style=dim)
            else:
                line.append(
                    keymap_mod.display_key(str(value), scope=setting.hotkey_scope or "app"),
                    style=value_style,
                )
            if selected:
                # The same cursor-row-only affordance glyph the bool/enum rows
                # carry, answering "what does `enter` do here?" before the
                # press rather than after it.
                line.append(" \u25b8", style=dim)
            return line
        line.append(_render_value(value, setting=setting), style=value_style)
        if setting.kind in (Kind.BOOL, Kind.ENUM):
            if self._expanded == setting.key:
                line.append(" ▾", style=dim)
            elif selected:
                # The affordance glyph (#440 §4.1), on the CURSOR ROW ONLY. It
                # answers "does `enter` give me a list or a text field?" before
                # the press — the same `▸` the chain row already uses for
                # "there is more under this", so it is a glyph the page has
                # rather than a new one. Cursor-row-only for the reason the
                # scope tag rides the section header: fifty of these down the
                # page would be noise, and the question is only ever asked
                # about the row the user is on.
                line.append(" ▸", style=dim)
        return line

    def _editor_text(self) -> Text:
        """The inline editor: the buffer, a caret, its contract, and any error.

        The error is rendered ON the editor row and the editor STAYS OPEN, so
        the rejected text and the reason it was rejected are on screen at the
        same time — the state a user needs to fix one character.
        """
        editor = Text(no_wrap=True)
        accent = Style(color=theme_mod.semantic_color("accent"))
        faint = Style(color=theme_mod.semantic_color("faint"))
        fg = Style(color=theme_mod.semantic_color("fg"))
        # The caret is painted IN the buffer at its index rather than always at
        # the tail, so the frame shows where the next character will land —
        # without that, left/right moved a position nothing on screen reported
        # and the keys read as dead.
        caret = max(0, min(self._caret, len(self._buffer)))
        before, after, elided = self._editor_window(caret)
        if elided:
            # A leading ellipsis says the buffer continues to the LEFT, so a
            # window that has scrolled does not read as the value having been
            # truncated at the front.
            editor.append("…", style=faint)
        editor.append(before, style=fg)
        editor.append("▏", style=accent)
        editor.append(after, style=fg)
        # The GHOST rides just after the caret's tail, dimmed, previewing what
        # Tab/enter would append. Only painted when the caret is at the end
        # (`_suggest_ghost` enforces this) so `after` is empty and the ghost
        # follows the caret with nothing between — the same inline-completion
        # affordance the slash-command composer shows, using its own append-only
        # honesty rule (`command_picker.ghost_for`). A fuzzy match that would
        # rewrite typed characters shows no ghost; the dropdown row carries it.
        ghost = self._suggest_ghost()
        # Resolved once for the whole editor: the placeholder below and the
        # contract further down ask the same question.
        setting = settings_io.resolve_key(self._editing or "")
        if not ghost:
            # No dropdown to ghost from — but a setting that DECLARES a
            # `placeholder` still gets one, on the EMPTY buffer only: a
            # placeholder is the answer to "what would I even type?", which
            # is asked before the first keystroke, not after. This is the
            # empty-state fix for the open LIST rows (the common OpenRouter
            # host slugs exist only as a reject list otherwise) and for the
            # `max_price` JSON shape. Paint only — it never enters the
            # buffer, so it cannot be committed (the placeholder-as-value
            # bug `—`/`auto` once had, see `_edit_seed`).
            if setting is not None and setting.placeholder and not self._buffer:
                ghost = setting.placeholder
        if ghost:
            editor.append(ghost, style=faint)
        # The CONTRACT rides the row; the ERROR does not. The detail line below
        # already carries the rejection in full width, and printing it twice
        # read as two separate problems — the row's copy also had to compete
        # with the value column for space it does not have.
        #
        # ONE accept and one cancel, which is the whole model in five words
        # (#440 §4.5). The old copy named `↑↓` alongside `enter` because moving
        # off the row saved — U14's teaching of a rule that no longer exists.
        # Now every exit but `enter` cancels, so the contract does not have to
        # enumerate them: naming the two keys IS the complete statement, and it
        # is the same sentence Textual's `Input`, omp's `TextInputSubmenu` and
        # lazygit's popups all make.
        #
        # `clear to unset` is offered only where clearing MEANS something
        # (#387's deferred U6): on a setting whose empty string is a real value
        # the clause advertised a behaviour the row does not have.
        keys = {"save_key": _KEY_SAVE, "cancel_key": _KEY_CANCEL}
        contract = "  " + _t_sv(_sv.editor_contract(**keys))
        # `setting` was resolved above the ghost, once, for the whole editor.
        # When a suggestion dropdown is live the contract names the browse and
        # complete keys, SHORTENED so it survives the value column at 100 cols
        # (review round 1, D1/U1). The old long form (`↑↓ suggestions · tab
        # completes · enter saves · esc`, ~52 cells) only fit at ~140 cols and
        # was shed to `enter saves ·…` at every common width, so the two new
        # accelerators were advertised nowhere. `↑↓ · tab · enter saves` is
        # ~22 cells and fits the ~23-cell room at 100 cols; the footer now
        # carries the fuller `↑↓ suggestions · tab complete · enter save`
        # legend, so the row hint can be terse without losing discoverability.
        # A widest-first ladder keeps the fuller inline form where it fits.
        if self._suggest_rows():
            room = self._list_width() - _VALUE_COLUMN - cell_len(editor.plain)
            browse = {"browse_keys": _KEY_BROWSE, "complete_key": _KEY_COMPLETE}
            for candidate in (
                "  " + _t_sv(_sv.editor_suggest_long(**browse, **keys)),
                "  " + _t_sv(_sv.editor_suggest_medium(**browse, save_key=_KEY_SAVE)),
                "  " + _t_sv(_sv.editor_suggest_short(**browse, save_key=_KEY_SAVE)),
            ):
                if cell_len(candidate) <= room:
                    contract = candidate
                    break
        elif setting is not None and setting.empty_unsets:
            full = "  " + _t_sv(_sv.editor_contract_unset(**keys))
            room = self._list_width() - _VALUE_COLUMN - cell_len(editor.plain)
            if cell_len(full) <= room:
                contract = full
        editor.append(contract, style=faint)
        return editor

    def _editor_window(self, caret: int) -> tuple[str, str, bool]:
        """The slice of the buffer to paint around ``caret``.

        Returns ``(before_caret, after_caret, scrolled)``.

        The buffer is painted as a WINDOW rather than from index 0 because the
        caret is the entire feedback for four keys — left, right, home, end —
        and past roughly 26 cells at 100 columns it fell off the right edge
        with the last characters typed. Between there and dragging it back the
        keys moved a position nothing on screen reported, which is exactly the
        failure the caret was added to prevent (UX round 2, U15).

        Anchored on the caret rather than on the tail so the same window serves
        typing at the end and editing in the middle. The window is only as wide
        as the value column's remaining room, which is why it is derived from
        `_list_width` here rather than assumed.
        """
        # Room for the value, minus three cells that are not the buffer's to
        # spend: the caret glyph, the leading ellipsis a scrolled window shows,
        # and one for the row's OWN overflow ellipsis. That last one is the
        # subtle one — the contract text after the caret always overruns the
        # row, so Rich truncates, and a window sized to exactly the remaining
        # room had its final cell (the caret) replaced by that ellipsis. The
        # caret was invisible for the same reason it was before, one cell later.
        room = max(self._list_width() - _VALUE_COLUMN - 3, 8)
        if len(self._buffer) <= room:
            return (self._buffer[:caret], self._buffer[caret:], False)
        # Keep the caret inside the window with a little context behind it, so
        # a backspace at the window's left edge does not jump the whole view.
        start = max(0, caret - room + 4)
        start = min(start, max(0, len(self._buffer) - room))
        return (self._buffer[start:caret], self._buffer[caret:], start > 0)

    # -- suggestions (Default provider / Default model) ---------------------
    #
    # The `hosting` and `model_name` rows keep the ordinary free-text editor —
    # every key, the caret, the Esc/enter contract — and gain a filtered
    # dropdown with inline ghost text ON TOP of it. The design deliberately
    # REUSES the /model and /provider machinery rather than inventing a parallel
    # one: models are ranked by `model_picker.rank_rows` (the exact matcher the
    # /model list uses) and providers by `autocomplete.score_command_text_match`
    # (the matcher /login and the command picker use), and the ghost is
    # `command_picker.ghost_for`'s own append-only rule. A second source that
    # could drift from those is the defect the slice was written to avoid.
    def _suggest_key(self) -> str | None:
        """The suggest key whose editor is open, or None.

        A single predicate for "is a suggestion dropdown live", so the paint,
        the key router and the ghost all ask the same question the same way.
        Open means: an editor is open, it is one of the two suggest keys, and
        the app injected the catalogue that key draws from — a host that fed no
        catalogue falls back to the plain editor rather than an empty dropdown.
        """
        if self._editing not in _SUGGEST_KEYS:
            return None
        if self._editing == _HOSTING_KEY and not self._provider_catalogue:
            return None
        if self._editing == _MODEL_KEY and not self._model_catalogue:
            return None
        return self._editing

    def _suggestions(self) -> list[_Suggestion]:
        """The current suggestion list for the open editor, best first.

        Filtered by the WHOLE buffer (not the slice before the caret): a setting
        editor is a single short token, so there is no second word for a caret
        to sit before, and matching the whole value is what lets a mid-string
        edit still narrow the list. Empty buffer returns the whole catalogue in
        its source order, exactly as `/model` and `/login` show everything when
        nothing is typed — "I opened the field and have not typed" is a request
        to see the set, not a failed match.

        Returns `[]` when the typed value matches nothing, which is the case
        that carries the "custom value still saves" contract: a bespoke endpoint
        id the catalogue has never seen simply offers no rows, the dropdown
        disappears, and the buffer commits as typed through the unchanged
        `_commit_edit`. Suggestions assist; they never gate the write.
        """
        key = self._suggest_key()
        if key is None:
            return []
        query = self._buffer.strip()
        if key == _HOSTING_KEY:
            # Providers are a bounded known set, so this reads as an enum you can
            # also free-type past. Scored by the shared command matcher so
            # `anthrpc` finds `anthropic` the same way `/login anthrpc` does.
            scored: list[tuple[int, int, _Suggestion]] = []
            for order, (provider_id, name) in enumerate(self._provider_catalogue):
                if not query:
                    scored.append((0, order, _Suggestion(provider_id, provider_id, name)))
                    continue
                # Best score across the id AND the display name, so typing the
                # brand ("OpenAI") finds the id ("openai") the value stores.
                best = max(
                    score_command_text_match(query, provider_id),
                    score_command_text_match(query, name),
                )
                if best > 0:
                    scored.append((-best, order, _Suggestion(provider_id, provider_id, name)))
            scored.sort(key=lambda item: (item[0], item[1]))
            return [item[2] for item in scored]
        # model_name: rank the SAME catalogue /model shows, by the SAME matcher.
        # `value` is the BARE model id (what the key stores), `label` is the
        # `provider/id` selector (what disambiguates two rows sharing an id).
        # `rank_rows` matches on the selector, so a user typing `openrouter/`
        # narrows by provider even though the accepted value is the bare id.
        ranked = rank_rows(self._model_catalogue, query)
        # The room a suggestion's detail has on the painted row, measured
        # against the SAME width the list painter clips to: the indent the
        # suggest row spends, the label it prints, and the two-cell gap before
        # the note. Deciding the fit here is what keeps the note from being cut
        # mid-word by the painter's ellipsis (design round 1, D2).
        room = max(0, self._list_width() - _CHOICE_INDENT - 2)
        return [
            _Suggestion(
                row.model_id,
                row.selector,
                _suggestion_detail(row, label=row.selector, room=room - cell_len(row.selector)),
            )
            for row in ranked
        ]

    def _suggest_rows(self) -> list["_Row"]:
        """The dropdown as painter rows, clamping `_suggest_index` to the list.

        Returns `[]` when no dropdown should show — no open suggest editor, the
        list dismissed by Esc, or nothing matches. The clamp lives here because
        this runs on every repaint and every repaint follows a possible buffer
        change: typing can drop the highlighted row out of the list, and an
        index left dangling past the end would paint no highlight and accept the
        wrong value on Enter.
        """
        if self._suggest_key() is None or self._suggest_dismissed:
            return []
        suggestions = self._suggestions()
        if not suggestions:
            return []
        if self._suggest_index >= len(suggestions):
            self._suggest_index = len(suggestions) - 1
        if self._suggest_index < 0:
            self._suggest_index = 0
        # Window the list around the highlight so a catalogue of dozens does not
        # push the rest of the page off screen — the same visible-window idea
        # `model_picker` uses, kept simple here because the settings body scrolls
        # as a whole and the dropdown is only ever a handful of rows.
        start = 0
        if len(suggestions) > _SUGGEST_ROWS:
            start = min(
                max(0, self._suggest_index - _SUGGEST_ROWS // 2),
                len(suggestions) - _SUGGEST_ROWS,
            )
        window = suggestions[start : start + _SUGGEST_ROWS]
        return [
            _Row(kind="suggest", suggestion=item, hop_index=start + offset)
            for offset, item in enumerate(window)
        ]

    def _highlighted_suggestion(self) -> _Suggestion | None:
        """The suggestion Enter/Tab would accept, or None when none is shown."""
        if self._suggest_key() is None or self._suggest_dismissed:
            return None
        suggestions = self._suggestions()
        if not suggestions:
            return None
        index = max(0, min(self._suggest_index, len(suggestions) - 1))
        return suggestions[index]

    def _suggest_ghost(self) -> str:
        """The dimmed completion of the top suggestion, appended after the caret.

        Honest ghost only, borrowing `command_picker.ghost_for`'s rule verbatim:
        the ghost is shown IF AND ONLY IF the highlighted value is a pure APPEND
        to what the user typed. A fuzzy match that rewrites characters already on
        screen (`ops` → `anthropic/claude-opus-5`) has no append that describes
        it, so no ghost is shown there and the dropdown row carries the meaning
        instead — a ghost that painted characters Tab would not insert is a lie
        about the next keystroke.

        Suppressed unless the caret is at the END of the buffer: a ghost is a
        preview of what completing appends, and appending only makes sense at the
        tail. Mid-string editing shows the dropdown but no inline ghost.
        """
        suggestion = self._highlighted_suggestion()
        if suggestion is None or self._caret != len(self._buffer):
            return ""
        return ghost_for((suggestion.value, len(suggestion.value)), self._buffer)

    def _accept_suggestion(self, suggestion: _Suggestion) -> None:
        """Complete the buffer to ``suggestion`` and keep the editor open.

        Tab-style completion: the value replaces the buffer and the caret goes
        to the end, so the user sees the full selector and can still edit it or
        press Enter to save. NOT an immediate write — the page's whole contract
        is that only Enter on the chosen thing changes config (#440), and the
        model-picker's own Tab behaves the same (`_complete_model` completes,
        Enter acts). Filling the buffer re-filters the list to the exact value,
        which leaves that one row highlighted for the confirming Enter.
        """
        self._buffer = suggestion.value
        self._caret = len(self._buffer)
        self._suggest_index = 0
        self._suggest_dismissed = False
        self._repaint()

    def _complete_highlighted_suggestion(self) -> None:
        """Footer `tab` hint's click action: complete the highlighted row.

        The mouse counterpart to pressing Tab — a `None`-returning wrapper
        because ``HintButton`` takes a ``Callable[[], None]`` and
        ``_accept_suggestion`` already returns None, but routing the click here
        (rather than binding the method directly) keeps the guard in one place:
        a stray click on the hint when no suggestion is highlighted must do
        nothing rather than raise.
        """
        suggestion = self._highlighted_suggestion()
        if suggestion is not None:
            self._accept_suggestion(suggestion)

    def _reopen_suggestions(self) -> None:
        """Un-dismiss the dropdown and reset the highlight — for buffer edits.

        Typing, backspace and delete all mean "the value changed, re-filter",
        which brings a dropdown a prior Esc closed back and puts the highlight on
        the new best match. A no-op on non-suggest editors. The highlight resets
        to 0 rather than trying to track the old row: after a filter the list is
        a different set, so the top (best) match is the only stable anchor —
        the same choice `model_picker._refilter` makes.
        """
        if self._editing in _SUGGEST_KEYS:
            self._suggest_dismissed = False
            self._suggest_index = 0

    #: Leads the delete confirmation so an ASK is distinguishable from a
    #: REPORT. Both occupy the detail row in the same danger ink, and a
    #: question holding a destructive action that looks exactly like a
    #: validation error gets read as "something was already rejected" and
    #: dismissed — leaving the chain undeleted and the user believing it went
    #: through (design round 2, D7). A marker plus a bold question clause is
    #: the cheapest separation that stays inside the page's existing ink.
    _CONFIRM_MARKER = "▸ "

    def _confirm_parts(self) -> tuple[str, str]:
        """The pending deletion as ``(question, key contract)``, or two "".

        Split in two because the halves shed differently. The question names
        the chain AND what it costs — "Are you sure?" would make the user
        answer about a row they have to look away to identify — while the
        contract states how to answer and how to back out. At 80 columns the
        whole line ran past the frame with the ellipsis landing OUTSIDE it, so
        `to confirm · esc cancels` disappeared with no visible mark that
        anything had been cut, on the page's only destructive prompt (design
        round 2, D8). The CHAIN NAME is what gives way instead: clipping the
        least load-bearing segment is the rule ``_paint_pane`` already follows,
        and inverted here it says keep the keys and clip the name.
        """
        chain = self._confirm_delete
        if chain is None:
            return ("", "")
        hops = settings_io.read_chains(self._manager).get(chain, [])
        hop_count = len(hops)

        def ask(name: str) -> str:
            # One catalogued sentence (the hop count is a plural INSIDE it),
            # so a translation can reorder the name and the count.
            return _t_chrome(
                _svc.confirm_ask(chain=_detail_param(name), count=hop_count, shown=str(hop_count))
            )

        # The row this text is PAINTED into, not the settings list beside it.
        # `_list_width()` subtracts the pane, which the full-width detail row
        # does not lose — budgeting against it clipped the chain name with a
        # third of the row empty (design round 3, D12).
        width = self._detail_width()

        #: The key contract, longest first. It sheds to a terser form BEFORE
        #: the chain name is clipped below readability, because a name cut to
        #: three cells names nothing while `d confirms · esc cancels` still
        #: carries the whole answer. Both rungs name the confirming key AND the
        #: cancelling key: that pair is what must never be lost, since losing
        #: it is the defect (design round 2, D8).
        long = _t_chrome(_svc.confirm_contract_long(key="d", cancel_key=_KEY_CANCEL))
        short = _t_chrome(_svc.confirm_contract_short(key="d", cancel_key=_KEY_CANCEL))
        #: Below the short contract, its hints drop from the RIGHT at the ` · `
        #: separator \u2014 the cancel hint goes, the confirming key stays \u2014 so a
        #: shed rung never ends on a dangling `\u00b7`. Translated questions are
        #: much longer than the English one (ru adds ~25 cells), and at 60
        #: columns even the short contract plus an 8-cell name overran the row:
        #: it wrapped, the band showed only its first line, and the ask lost
        #: `esc` and kept a stray `\u00b7` (PR #4405 design round 1, D1).
        segments = short.split(" \u00b7 ")
        # A `ur` contract is one RTL isolate around both hints, so a prefix
        # cut at the separator would leave it open; close what it opened.
        shed = [
            prefix + _ISOLATE_CLOSE * _open_isolates(prefix)
            for prefix in (" \u00b7 ".join(segments[:n]) for n in range(len(segments) - 1, 0, -1))
        ]
        #: The shortest a clipped name may get before a hint is dropped
        #: instead: below this it names nothing. Same 8 the English ladder has
        #: always clipped to, so every frame that fitted before is unchanged.
        name_floor = 8
        # The two-space gap is the one `_paint_detail` paints between the
        # question and the contract, so the budget matches the frame.
        for contract in (long, short, *shed):
            # The question with an EMPTY name measures everything but the name.
            fixed = cell_len(f"{self._CONFIRM_MARKER}{ask('')}  {contract}")
            room = width - fixed
            if room >= cell_len(chain):
                return (ask(chain), contract)
            # The LONG contract never clips the name: shedding to the short
            # contract costs nothing the user needs, a clipped name does.
            if contract is not long and room >= name_floor:
                return (ask(truncate_cells(chain, room)), contract)
        # Nothing fits whole: the confirming key alone, the name at its floor,
        # and the question cut with a visible `\u2026` (never a hidden wrap).
        contract = shed[-1] if shed else short
        room = width - cell_len(f"{self._CONFIRM_MARKER}  {contract}")
        return (_fit_detail_line(ask(truncate_cells(chain, name_floor)), max(room, 1)), contract)

    def _confirm_text(self) -> str:
        """The pending ask as one plain string. Kept for the assertions."""
        question, contract = self._confirm_parts()
        return f"{question} · {contract}" if question else ""

    def _paint_detail(self) -> None:
        """The one-line explanation of the HIGHLIGHTED row.

        A dedicated row rather than a gloss appended to the row itself. Inline
        it had to either wrap — which breaks the one-row-per-setting contract
        `_index_at` maps clicks through — or be clipped mid-sentence, and half
        a help string is not help. Here it has the full width, and it changes
        as the cursor moves, so the page explains itself continuously instead
        of making the user go looking for documentation.

        The row is ALWAYS present, even when empty. A detail line that appeared
        and disappeared would move the footer and the whole body with it on
        every cursor move — the "rows are load-bearing" rule in AGENTS.md.
        """
        faint = Style(color=theme_mod.semantic_color("faint"))
        # `dim` is 4.55:1 against the page background where `faint` is 1.97:1.
        # Used by the capture branch, whose line is the sole content of the row
        # and the only statement of the way out (design round 1, D3).
        dim = Style(color=theme_mod.semantic_color("dim"))
        error = Style(color=theme_mod.semantic_color("danger"))
        # The rung for a message answering an action that did NOT take effect for
        # what it was aimed at (`_notice_alert`): the transcript gives the same
        # fact its `warning` ink, and the page's copy of it cannot be quieter
        # than the receipt it stands in for. `faint` (1.97:1) is the watermark
        # rung and `dim` (4.55:1) is the one design round 1's D2 moved this class
        # of sentence off.
        alert = Style(color=theme_mod.semantic_color("warning"))
        # The accessible rung the agent-messages explanations take (design
        # round 1, D1): 8.62:1 dark / 7.18:1 light, where `faint` is 1.97:1
        # dark and `dim` 3.77:1 light. Every other row keeps the established
        # faint/dim ladder; this is the H1 surface's own ink, not a token
        # change. Resolved LAZILY: the bridge rows and the recording row are its
        # only consumers, and an unconditional resolve here would add one
        # semantic_color lookup to EVERY detail paint — exactly the per-paint
        # cost the repaint guards bound.
        bridge_ink: Style | None = None

        def _bridge_ink() -> Style:
            nonlocal bridge_ink
            if bridge_ink is None:
                bridge_ink = Style(color=theme_mod.semantic_color("muted"))
            return bridge_ink

        text = Text(no_wrap=True, overflow="ellipsis")
        wrap_rows = 0
        row = self._current()
        question, contract = self._confirm_parts()
        if self._too_short:
            # The body is hidden: there is no row to explain, and a help
            # string about an invisible setting would repeat #431's lie
            # in words. The constraint is the only useful thing to say.
            # No capture clause here, deliberately. Round 1's D6 appended
            # `· esc cancels` for a capture still live behind the hidden body;
            # round 2's D9 showed that clause being clipped away unmarked at
            # exactly the widths where it was the only thing on screen. The
            # state it described is now impossible instead of merely
            # advertised: `_apply_chrome_ladder` ends the capture on the way
            # into too-short, so there is never a disarmed app behind this
            # line. A string that must stay legible at every future width is a
            # weaker guarantee than a state that cannot occur.
            text.append(_t_sv(_sv.too_short()), style=faint)
        elif self._capture is not None:
            # Above everything but the too-short constraint: while a row is
            # listening, the app has no hotkeys at all, so what this row says
            # is the ONLY thing on screen explaining the state and the way out
            # of it. A help string here would be actively misleading.
            capture = self._capture
            # THE CAPTURE LADDER. Same discipline as the setting-row ladder
            # below, and it must be a ladder for the same reason: this line is
            # handed to `.settings-view-detail` (`height: 2`, no wrap), which
            # CLIPS WITHOUT A MARK. Appending directly meant an ordinary 80x24
            # terminal cut `esc cancels` down to `esc`, and 60x20 lost the
            # contract entirely and ended on a dangling `·` (design round 1,
            # D1).
            #
            # The shed ORDER is the finding's substance: the REASON goes
            # before the CONTRACT. A user can re-press a key to re-read why it
            # was refused, but cannot guess the way out — and while capture is
            # live `check_action` has disarmed every app binding, so this line
            # is the only correct statement of the exit anywhere on screen.
            #
            # `dim`, not `faint`. A clause that is the only text on the line
            # takes dim (4.55:1) and never faint (1.97:1) — this page's own
            # standing rule, and capture is its strongest instance since the
            # body behind it is inert (design round 1, D3, restating rounds
            # 1/2 D3/D9).
            lead: str
            lead_style: Style
            reason: str
            # Bound on every path so the style line below reads a definite
            # value; only the pending arm ever sets it True.
            enhanced_hint = False
            if capture.refused:
                # A refusal is a report that the press did not land, so it
                # takes the danger ink: the one thing here that must not read
                # as ordinary guidance. The row stays in capture, so the next
                # press is still heard.
                lead, lead_style, reason = (
                    capture.refused,
                    error,
                    _t_chrome(_svc.capture_press_another()),
                )
                contract_text = _t_chrome(_svc.capture_contract_cancel(cancel_key=_KEY_CANCEL))
            elif capture.key:
                lead = keymap_mod.display_key(
                    capture.key, scope=keymap_mod.scope_of(capture.setting_key)
                )
                lead_style = dim + Style(bold=True)
                # The cost of the choice, at the moment of the choice.
                # Warn-and-ALLOW: the reserved set is enormous and mostly
                # context-scoped, so refusing every overlap would make the
                # feature feel arbitrary — but stealing silently leaves the
                # victim invisible until the user notices weeks later that
                # something stopped working. So it is named, and the user
                # presses enter having read it.
                reason = self._capture_conflict()
                # A kitty-only chord needs its terminal limit stated where
                # it is bound, not only in row help the user may never open
                # (UX round 1, U1): without it a legacy terminal silently
                # receives plain Enter for the very press that was bound.
                # Painted as a hint (dim), not a refusal: it warns and
                # stores, so the error ink would read as a rejection the
                # capture never made.
                if keymap_mod.scope_of(capture.setting_key) == "composer" and (
                    keymap_mod.composer_chord_needs_enhanced_keys(capture.key)
                ):
                    need = _t_chrome(_svc.capture_needs_enhanced_keys())
                    reason = f"{need} — {reason}" if reason else need
                    enhanced_hint = not self._capture_conflict()
                contract_text = _t_chrome(
                    _svc.capture_contract_confirm(save_key=_KEY_SAVE, cancel_key=_KEY_CANCEL)
                )
            else:
                # Leads with the CONTRACT rather than restating the value
                # column's `press a key…`; carrying both phrasings made a user
                # check whether the difference was meaningful (design round 1,
                # D7). The value column keeps the prompt, this line explains
                # the way out. On a composer-scope row the lead teaches the
                # chord grammar instead: a send chord that only works in
                # kitty terminals must say so where the user binds it, and a
                # legacy terminal would otherwise receive plain Enter for
                # the very press the user believed was bound (UX round 1, U1).
                if keymap_mod.scope_of(capture.setting_key) == "composer":
                    lead = _t_chrome(_svc.capture_chord_grammar())
                else:
                    lead = _t_chrome(_svc.capture_listening())
                lead_style, reason = dim + Style(bold=True), ""
                contract_text = _t_chrome(_svc.capture_contract_cancel(cancel_key=_KEY_CANCEL))

            width = self._detail_width()
            contract_part = (contract_text, dim, False)
            lead_part = (lead, lead_style, False)
            reason_style = error if reason and not enhanced_hint else dim
            capture_rungs: list[list[tuple[str, Style, bool]]] = []
            if reason:
                capture_rungs.append([lead_part, (reason, reason_style, False), contract_part])
                # A SHRUNK reason before a dropped one. The reason is the
                # widest part and the least survival-critical, but it is also
                # the only statement of what the key would cost — dropping it
                # whole at 100x30 (where it used to be legible) to protect a
                # contract that already fits trades too much. So it degrades
                # to a visible `…` for as long as a useful stub fits, and is
                # shed only when it no longer does.
                spent = cell_len(self._join_detail([lead_part, contract_part]).plain) + 3
                stub = width - spent
                if stub >= 16:
                    capture_rungs.append(
                        [
                            lead_part,
                            (truncate_cells(reason, stub), reason_style, False),
                            contract_part,
                        ]
                    )
            capture_rungs.append([lead_part, contract_part])
            for rung in capture_rungs:
                rendered = self._join_detail(rung)
                if cell_len(rendered.plain) <= width:
                    text.append_text(rendered)
                    break
            else:
                # THE FLOOR, and it truncates the LEAD rather than the line.
                # Cutting the assembled string would eat the contract from the
                # right — the opposite of the shed order — so the exit is
                # reserved first and whatever room is left goes to the lead,
                # which degrades to a visible `…`. A refusal at 60x20 then
                # still reads as a refusal instead of disappearing into a bare
                # `esc cancels` that does not say the press was rejected.
                contract_render = self._join_detail([contract_part])
                room = width - cell_len(contract_render.plain) - 3  # ` · `
                if room >= 8:
                    text.append(truncate_cells(lead, room), style=lead_style)
                    text.append(" · ", style=dim)
                    text.append_text(contract_render)
                else:
                    # Not even a stub of the lead fits. The exit alone is what
                    # survives: a user who cannot read why is still a user who
                    # must be able to leave.
                    text.append(truncate_cells(contract_render.plain, width), style=dim)
        elif question:
            # Above the error and above the help: an unanswered destructive
            # question is the only thing the user needs the row to say.
            #
            # Shaped so an ASK does not read as a REPORT (design round 2, D7).
            # The marker and the BOLD question clause are what a validation
            # error never has, and the key contract stays unbolded so the row
            # separates "what I am about to destroy" from "how to answer".
            text.append(self._CONFIRM_MARKER, style=error + Style(bold=True))
            text.append(question, style=error + Style(bold=True))
            text.append(f"  {contract}", style=error)
        elif self._notice_alert:
            # The answer to an action that did not land (UX round 1, U1), above
            # the ordinary notice because it is the row's more important
            # statement, and below the confirm/delete ask because that one is
            # about to DESTROY something and nothing outranks it. The TEXT comes
            # from the shed ladder: this is a sole-content line on a widget that
            # clips, so a raw string loses its tail with no mark (D4/U8).
            text.append(self._alert_text(), style=alert)
        elif self._notice:
            # An informational message is NOT an error. It used to route
            # through `self._error` and inherit the danger ink, so telling a
            # user what a key they pressed does here looked like a report that
            # they had done something wrong (UX round 2, U16).
            # Cut with a visible mark, never left to wrap out of the one-row
            # band (see `_fit_detail_line`).
            text.append(_fit_detail_line(self._notice, self._detail_width()), style=faint)
        elif self._error:
            # THE REJECTION LADDER (design round 1, D11). This was the ONE
            # branch of this line with no floor: `.settings-view-detail`
            # (`height: 2`, no wrap) CLIPS WITHOUT A MARK, every other branch
            # here was given a shed or a `truncate_cells` floor for exactly that
            # reason, and the content this PR put in it is the first on the page
            # whose LENGTH IS THE USER'S OWN INPUT. Measured both ways on the
            # author's own typo and on the designer's longer path: the typo fits
            # at 100x30 (77 cells of a 94-cell budget) but the 126-cell path lost
            # 32 cells there — stopping mid-word at "…does-not-exist does not
            # exist, so clicks" — and 50 at 80x24, where the fault itself is cut
            # and the consequence is gone, with no `…` to say anything had gone.
            # (The 32 is the PAINTED line against the row's own budget, 94 cells
            # at 100x30 — agent review round 2, N3.)
            #
            # A sentence that stops mid-clause reads as a rendering fault, and
            # the half that is lost is the half that explains why the typo
            # matters — so the VALUE goes before the ADVICE, and the advice is
            # what is pinned. The value is the part the user can re-read: it is
            # their own input, still in the row's value column above while the
            # editor is open, and it is the only part of the message that grows
            # with what they typed. See ``settings_io.REJECTION_VALUE_SEP`` for
            # the shape and what opts into it.
            text.append_text(self._rejection_render(error))
        elif row is None:
            pass
        elif row.kind == "hop":
            text.append(_t(_x.settings_view_hop_row_hint()), style=faint)
        elif row.kind == "chain":
            text.append(_t(_x.settings_view_chain_row_hint()), style=faint)
        elif row.kind == "chain_add":
            text.append(_t(_x.settings_view_chain_add_hint()), style=faint)
        elif row.kind == "hop_add":
            text.append(_t(_x.settings_view_hop_add_hint()), style=faint)
        elif row.setting is not None and self._bridge_lock_note(row.setting) is not None:
            # §5.6 F on the section's OWN rows (review round 1, Q3 / design
            # round 1, D3): the flow cannot resume, so the row's explanation
            # is the STATE — the contract's own sentence, in the accessible
            # ink — not the generic prerequisites help, which would describe
            # an edit that cannot happen. The refusal path paints the same
            # sentence when a locked row turns a key press away, so the
            # sentence is what the user reads either way.
            lock_note = self._bridge_lock_note(row.setting)
            # 8.62:1 dark / 7.18:1 light — the readable rung for the F note.
            text.append(truncate_cells(lock_note or "", self._detail_width()), style=_bridge_ink())
        elif row.setting is not None:
            # The clause SHEDS rather than being clipped (#440 §4.4). Half of
            # a sentence cut mid-clause reads as a rendering fault (D4, D8).
            # When BOTH help and the clause will not fit, the clause wins:
            # CHOOSING's "not saved until enter" is the sentence the redesign
            # exists to make true, and `default: N` is the payload of an
            # unconfirmed `r` — help is already on the collapsed row, and at
            # 80×24 / 100×30 the long form never survived next to it (review
            # round 1, U2 / U3).
            vpn_row = row.setting.key in ("vpn.enabled", "vpn.profiles")
            vpn_gate = (
                self._gate_clause(row.setting)
                if vpn_row and self._expanded != row.setting.key
                else ""
            )
            clause = vpn_gate or self._detail_clause(row)
            key_suffix = f"   {row.setting.key}"
            key_style = Style(color=theme_mod.semantic_color("dim"))
            # A STATE clause (`default: N`, `would remove N…`, `inert: …`,
            # `on, but no limits…`) is a fact about the config, not help
            # noise: it takes the `dim` rung (4.55:1, the key-path ink),
            # never faint (1.97:1) — often it is the only text on the line
            # (design round 1 D3, round 2 D9). CHOOSING's "not saved until
            # enter" keeps faint: it is an instruction, and the expansion
            # above it is already the loud thing.
            clause_style = (
                faint
                if clause == _t_chrome(_svc.clause_not_saved(save_key=_KEY_SAVE))
                else Style(color=theme_mod.semantic_color("dim"))
            )
            bridge_row = row.setting.section == bridge_availability.BRIDGE_SECTION
            # THE RECORDING ROW SHARES THE BRIDGE ROWS' INK, for their measured
            # reason: painted `faint` (#4a4539 on #14110c) its required sentence
            # measures 1.97:1 dark / 2.08:1 light, under the 4.5:1 normal-text
            # floor, and at >=120 cols it is the rung that survives beside the
            # clause and key — so the low-contrast ink landed on exactly the
            # copy no other text on the row can imply. Only the help part's ink
            # moves; the shed ladder's rung ORDER is untouched.
            recording_row = (
                row.setting.hotkey_scope == "desktop"
                and row.setting.key == "keymap.start_recording"
            )
            if bridge_row:
                # The `default: —` clause shares the line with the H1
                # explanation when both fit, so it rides the same accessible
                # rung (D1) instead of reintroducing the low-contrast ink the
                # finding names.
                clause_style = _bridge_ink()
            width = self._detail_width()
            help_text = hotkey_hints.live_copy(self, _paint(row.setting.help, source_locale="en"))
            if row.setting.key == "notifications.sound.id":
                # The registry help is SHARED with the desktop and `lop config`,
                # so it names `lop sound add` / `lop sound doctor`. Inside the
                # TUI the same controls are `/sound` (addendum 2, §1 U3), and
                # pointing a TUI user at a shell command they would have to leave
                # the app for is the gap the audit named. Only this page's line
                # is repointed; the CLI and desktop keep their own wording.
                help_text = _t_sound(_sound_keys.id_help())
            if row.setting.hotkey_scope == "desktop":
                # The desktop sentence REPLACES the registry help on this page,
                # for the reason `_desktop_hotkey_detail` states. The registry
                # help still reaches both surfaces; it is this line's budget it
                # cannot share with a constraint a terminal user must read.
                # A NON-capturable desktop row (the hold family) drops the
                # press clause instead: no terminal key can set it at all.
                help_text = (
                    _desktop_hotkey_detail()
                    if keymap_mod.capturable_in_terminal(row.setting.key)
                    else _hold_hotkey_detail()
                )
                if recording_row:
                    help_text = _recording_hotkey_detail()
            # THE SHED LADDER, one rule for every row (design round 3, D12):
            # the key path sheds first; the state clause is never shed while
            # anything else remains; help sheds after the key. Walked top to
            # bottom, first rung that fits wins:
            #
            #   help · clause · key → help · clause → clause · key → clause
            #   → help · key → help
            #
            # The clause is the safety-relevant fact ("would remove 9 at
            # next launch", "default: 0") and was once the FIRST thing
            # dropped at 80 cols because the key path was kept ahead of it
            # (design round 2, D7); dropping the key BEFORE the help is what
            # lets a child row keep "Keep N newest…" beside "default: 0"
            # at 110 cols (UX round 2, U12). `default: N` is present at
            # every clause rung, so an unconfirmed `r` still names what it
            # restores (review round 1, U2/U3) — the ladder reverses nothing.
            #
            # THE ONE EXCEPTION that outranks the ladder (QA round 1, Q1 /
            # design round 1, D2): a setting with a `warning` carries a HARD
            # consequence, painted in the danger ink AHEAD of the help and
            # pinned into EVERY rung — it is shed NEVER, not even for the
            # clause. The finding's substance: on `providers.openrouter.order`
            # the warning existed only while the row was at default, and the
            # off-default clause (`default: —`) crowded it out exactly when
            # the dangerous value was stored. Pinning also keeps the two
            # ranks legible: the warning is danger ink, the how-to help
            # stays faint, so a HARD routing cost can never be mistaken for
            # a SOFT note.
            # DESIGN ROUND 1, D1: the H1 explanation (the wake/empty=badge-only
            # sentence, the default-off prerequisite) takes `muted` — 8.62:1
            # dark / 7.18:1 light — where `faint` measures 1.97:1 dark and
            # 2.08:1 light, both under the 4.5:1 normal-text floor. Scoped to
            # these rows only.
            help_style = _bridge_ink() if (bridge_row or recording_row) else faint
            help_part = (help_text, help_style, False)
            # THE HELP ALONE TAKES `dim`, NOT `faint` (design round 2, D5). The
            # rule is stated eight lines up for the state clause — a clause that
            # is the ONLY text on the line takes the `dim` rung (4.55:1), never
            # `faint` (1.97:1) — and the help-alone rung is exactly that state:
            # at 80x24 on-default, and off-default too once the key path sheds.
            # On the approvals row that sentence IS the caveat this change
            # bought, so leaving it at the watermark rung would have hidden the
            # fix in the ink. The help keeps `faint` at every rung where it is
            # read BESIDE the clause or the key, which is the distinction the
            # rule draws: faint is for the softer half of a line, dim for a line
            # that has no other half.
            help_alone_part = (help_text, Style(color=theme_mod.semantic_color("dim")), False)
            clause_part = (clause, clause_style, False)
            key_part = (key_suffix.strip(), key_style, True)
            #: A ``None`` rung is the WRAP slot (bridge rows and
            #: ``_WRAPPED_HELP_KEYS``, see ``_help_wraps``): render the
            #: explanation across the band's two rows when one cannot hold it.
            wraps_help = _help_wraps(row.setting, bridge_row=bridge_row)
            vpn_hint = row.setting.key == "vpn.profiles" or bool(vpn_gate)
            base_rungs: list[list[tuple[str, Style, bool]] | None] = []
            if row.setting.hotkey_scope == "desktop":
                # SENTENCE FIRST on desktop rows. Same shed mechanics, same
                # floor and same warning pinning below — only the rung ORDER
                # differs, because the sentence `_desktop_hotkey_detail` carries
                # is this row's required statement (§H.1) and cannot be inferred
                # from anything else on screen, while for an app row the state
                # clause and the key path are the payload and the registry help
                # is generic copy that already lives in the registry.
                if clause:
                    base_rungs = [
                        [help_part, clause_part, key_part],
                        [help_part, clause_part],
                        [help_part, key_part],
                        [help_alone_part],
                    ]
                else:
                    base_rungs = [[help_part, key_part], [help_alone_part]]
            elif clause and bridge_row:
                # AGENT-MESSAGES PRIORITY (design round 1, D1): the sentence is
                # the consent explanation, so it outranks the `default:`
                # recital and the key path — an off-default CoS used to shed the
                # entire wake/empty=badge-only explanation in favour of
                # `default: —   team_bridge.session`.
                base_rungs = [
                    [help_part, clause_part, key_part],
                    [help_part, clause_part],
                    [help_part, key_part],
                    None,
                    [clause_part, key_part],
                    [clause_part],
                ]
            elif clause and wraps_help:
                # A LISTED HELP ROW off its default (``_WRAPPED_HELP_KEYS``): the
                # sentence is the payload, so it outranks the clause like the
                # bridge ladder above, and its floor is the help itself — the
                # wrap first, then the MARKED cut — never a clause-only line
                # that drops the guarantee entirely.
                base_rungs = [
                    [help_part, clause_part, key_part],
                    [help_part, clause_part],
                    [help_part, key_part],
                    None,
                    [help_alone_part],
                ]
            elif vpn_hint:
                # Keep discovery ahead of the existing help, even when an edited
                # profile row also needs to show what reset would restore. The
                # command and the inactive-state facts outrank the generic help.
                hint = technical_display(_VPN_DISCOVER).plain
                priority = [(hint, key_style, False)]
                if clause:
                    priority.append(clause_part)
                base_rungs = [[*priority, help_part, key_part], [*priority, help_part]]
                room = width - cell_len(self._join_detail(priority).plain + " · ")
                if not vpn_gate and room > 0:
                    base_rungs.append(
                        [*priority, (_fit_detail_line(help_text, room), help_style, False)]
                    )
                base_rungs.append(priority)
            elif clause:
                base_rungs = [
                    [help_part, clause_part, key_part],
                    [help_part, clause_part],
                    [clause_part, key_part],
                    [clause_part],
                    [help_part, key_part],
                    [help_alone_part],
                ]
            elif wraps_help:
                # WRAP, THEN CUT (design round 1, D1). The wrap rung must not be
                # the LAST rung: `_wrap_cells` returns None for copy it cannot
                # split into two rows (a greedy wrap that needs three, or any
                # space-free script), and a rung ladder that ends there paints
                # an EMPTY band — at 80x24 that was 21 of 32 locale x row
                # combinations, i.e. the help vanished with no mark at all.
                # `help_alone_part` behind it is the truncating floor every
                # other row already falls through to, so a sentence that cannot
                # wrap is CUT with a visible `…` instead of disappearing.
                #
                # KNOWN LIMIT, not a bug to fix here (design round 1, D2):
                # `_wrap_cells` splits on the ASCII space only, so space-free
                # copy (zh-CN among the shipped locales) can never wrap and
                # always takes the cutting rung. Teaching the wrapper CJK line
                # breaking is a product-wide typography change, out of this
                # page's blast radius; the guide says the band truncates rather
                # than wraps for space-free scripts.
                base_rungs = [[help_part, key_part], None, [help_alone_part]]
            else:
                base_rungs = [[help_part, key_part], [help_alone_part]]
            warning = row.setting.warning
            if warning:
                # (Bridge rows carry no warning; the comprehension skips the
                # wrap slot defensively so this pinning stays total.)
                # Pinned first at every rung, with `[warning]` alone as the
                # floor: the consequence outlives the help, the clause and
                # the key path, so it is on screen in every state the row
                # can be in — including the stored-value state that made it
                # true. The floor still degrades to a visible `…` below.
                warn_part = (warning, error, False)
                rungs = [[warn_part, *rung] for rung in base_rungs if rung is not None] + [
                    [warn_part]
                ]
            else:
                rungs = base_rungs
            for rung in rungs:
                if rung is None:
                    # THE WRAP RUNG (design round 1, D1/D4): the explanation
                    # must survive the narrow widths — 60x20 used to truncate
                    # the default-off helper mid-clause and lose "eligible
                    # organization" — so it renders across the detail band's
                    # two rows while it needs both. The band keeps its total
                    # height; only the blank top row yields (see
                    # `_apply_detail_padding`) — except a `_WRAPPED_HELP_KEYS`
                    # row, which may grow the band (QA round 2, Q1). A sentence that cannot fit
                    # even wrapped falls through to the rungs below, whose
                    # truncation carries its own visible mark.
                    # Listed help rows may take up to `_DETAIL_WRAP_MAX_ROWS`
                    # (QA round 2, Q1) as far as the list can spare them;
                    # bridge rows keep the fixed two-row band (D4).
                    max_lines = 2 if bridge_row else self._detail_wrap_budget()
                    lines = _wrap_cells(help_text, width, max_lines=max_lines)
                    # The wrapped help is the ONLY text in the band, which is
                    # D5's `dim` case (`help_alone_part`), not `faint` (1.97:1)
                    # — review round 2, R2-2, for `_WRAPPED_HELP_KEYS` rows.
                    # Bridge and recording rows keep their accessible ink.
                    wrap_style = help_style if (bridge_row or recording_row) else help_alone_part[1]
                    if lines:
                        text.append(lines[0], style=wrap_style)
                        for line in lines[1:]:
                            text.append("\n")
                            text.append(line, style=wrap_style)
                        # DESIGN ROUND 1, D1 (PR #4135): an off-default listed
                        # row kept the guarantee but lost `default: N`, which
                        # every other clause rung names. The wrapped help still
                        # outranks the clause, so it rides only on room the
                        # last line leaves; bridge rows keep their fixed band.
                        tail = f" · {clause}"
                        if clause and not bridge_row and cell_len(lines[-1] + tail) <= width:
                            text.append(tail, style=clause_style)
                        wrap_rows = len(lines) if len(lines) > 1 else 0
                        break
                    continue
                rendered = self._join_detail(rung)
                if cell_len(rendered.plain) <= width:
                    text.append_text(rendered)
                    break
                if rung is rungs[-1] and vpn_hint and clause:
                    # The longer translations cannot fit command + state in
                    # one row at 80 cols. Use the existing two-row band, not
                    # an ellipsis that would hide the effective state.
                    text.append(_fit_detail_line(rung[0][0], width), style=rung[0][1])
                    text.append("\n")
                    text.append(_fit_detail_line(clause, width), style=clause_style)
                    wrap_rows = 2
                    break
                if rung is rungs[-1]:
                    # THE LAST RUNG IS CUT, NOT EMITTED WHOLE (design round 1,
                    # D2). The ladder sheds until only the help remains, and
                    # there is nothing below that to shed — so a help string
                    # longer than the footer used to be handed over intact for
                    # `.settings-view-detail` (`height: 2`, no wrap) to clip.
                    # That clip leaves NO mark: the Web fetch footer painted 73
                    # cells of a 79-cell sentence and stopped dead on the word
                    # "every", which is exactly the "half of a sentence cut
                    # mid-clause reads as a rendering fault" this ladder exists
                    # to prevent. Truncating here degrades the next overlong
                    # string to a visible `…` instead. The copy fix is still
                    # the real fix — this is the floor under it, so a future
                    # long string is ugly rather than silently broken.
                    text.append(truncate_cells(rendered.plain, width), style=rung[0][1])
                    break
        self._apply_detail_padding(wrap_rows)
        self._detail_text = text
        # The one surface that legitimately changes on every move (it describes
        # the cursor row), so this elides nothing in the common case — it is
        # routed through the same helper so all five surfaces behave alike and
        # a future state that DOES repeat a detail line is covered for free.
        self._detail.update_if_changed(text)

    def _alert_text(self) -> str:
        """The alert, shed so the REMEDY is the last thing to go (D4/U8).

        The page's rule for a line that clips: shed until what is left is the
        part that cannot be missing, and MARK the cut if even that does not fit.
        Here the remedy is the part that cannot be missing and the fact ("saved",
        "keeps asking") sheds first, because the whole reason the line exists is
        to name the way out of a refused loosening.
        """
        width = self._detail_width()
        rungs = _gate_kept_alert_rungs()
        for rung in rungs:
            if cell_len(rung) <= width:
                return rung
        return truncate_cells(rungs[-1], width)

    def _rejection_render(self, style: Style) -> Text:
        """One rejection, shed so WHAT WENT WRONG always survives (D11/D16).

        Three rungs and a floor, walked in order — the full message where it
        fits, then the value's TAIL beside the pinned advice, then the advice
        alone behind a mark, then the advice cut with a visible `…`:

            <value> — <advice>  →  …<tail of value> — <advice>
                                →  … <advice>  →  truncate_cells(<advice>)

        The mark is the point of the second and third rungs and of the floor.
        This line does not wrap, so a string handed over intact is REMOVED by
        the widget rather than shortened, and the shapes that lost content that
        way are the ones this file spends three comments warning about
        (D1/D2/D9/D12).

        THE FLOOR TRUNCATES THE ADVICE, not the last rung, because
        `truncate_cells` marks its own cut and a leading `…` in front of a
        trailing one reads as a rendering fault rather than as "there is more
        sentence" — the line `ask_picker` draws for the same reason. At those
        widths (54 cells at 60x20, 34 at 40x16) the trailing mark is still the
        one thing that cannot be missing, so nothing goes wordlessly.

        RUNG 3 IS NOT A RARE FALLBACK (design round 2, D16). Rung 1 needs
        ``cell_len(value) + 3 + 71 <= width``, so at 80x24 it needs a value of
        ZERO cells — rung 3 is what every realistic launcher command gets there
        — and at 100x30 it is reached by any value longer than 20 cells
        (``/usr/local/bin/launch`` is 21). An earlier shape painted the advice
        alone in that state, which neither says a word was dropped nor names the
        subject the sentence is about, on the one line whose job is to explain a
        failed click. Hence the leading `…`, and rung 2 in front of it for the
        widths where the room exists to keep the token itself.

        The mark cannot lie: rung 2 is one cell longer than rung 1 (the mark
        replaces the head of the value), so it is only reached once rung 1 was
        already over budget — i.e. when the value really was longer than the
        tail it keeps.

        What OPTS IN is the PRODUCER, not a shape read back off the string:
        only a message :func:`settings_io.split_value_rejection` recognises as
        interpolated-value copy is split. Prose notices (``config.yml is
        unreadable, nothing was written — …``, ``could not save — <path> has an
        unexpected structure…``) keep their head, which is the part that says
        what happened; a TOKEN COUNT was the old test and it got the quoted
        path wrong, so a launcher whose path contains a space lost the fault,
        the consequence and the remedy at once (QA round 1, Q1).
        ``tests/unit/tui/test_settings_view`` asserts both directions.
        """
        width = self._detail_width()
        split = settings_io.split_value_rejection(self._error)
        floor = self._error
        rungs = [self._error]
        if split is not None:
            value, advice = split
            tail = _value_tail(value, _VALUE_TAIL_CELLS)
            rungs.append(f"\u2026{tail}{settings_io.REJECTION_VALUE_SEP}{advice}")
            rungs.append(f"\u2026 {advice}")
            floor = advice
        for rung in rungs:
            if cell_len(rung) <= width:
                return Text(rung, style=style)
        return Text(truncate_cells(floor, width), style=style)

    def _apply_detail_padding(self, wrap_rows: int) -> None:
        """Release the detail band's blank top row while a wrap needs both rows.

        The band is `height: 2` with a deliberate blank first row (its own
        chrome budget). A two-line agent-messages explanation needs BOTH rows,
        so the padding is dropped exactly while one is rendered and restored
        the moment it is not — the band's total height never changes, so
        nothing below it moves and no cursor move re-lays the page (design
        round 1, D4). Touched only when the MODE flips: this runs on every
        paint, and an unconditional style write would dirty the chrome each
        time.

        Generalised for QA round 2, Q1 (PR #4135): ``wrap_rows`` is how many
        rows the wrapped help occupies (0 when nothing wrapped). Past two, the
        band GROWS to that many rows — only ever for a `_WRAPPED_HELP_KEYS`
        row, bounded by `_detail_wrap_budget` — and `_chrome_rows` counts the
        growth so the list and pane shrink by the same rows instead of the page
        overflowing. Bridge rows never exceed two, so D4's fixed band holds for
        them. Clearing the inline height (None) hands the band back to the
        stylesheet's `height: 2`.
        """

        two_line = wrap_rows >= 2
        band_rows = max(wrap_rows, 2)
        if two_line != self._detail_two_line:
            self._detail_two_line = two_line
            self._detail.styles.padding = (0, 0, 0, 0) if two_line else (1, 0, 0, 0)
        if band_rows != self._detail_rows:
            self._detail_rows = band_rows
            self._detail.styles.height = band_rows if band_rows > 2 else None

    def _detail_wrap_budget(self) -> int:
        """Rows a listed help may wrap across: 2 up to `_DETAIL_WRAP_MAX_ROWS`.

        Rows above the stylesheet's two come out of the settings list, so the
        band grows only while the list keeps its `_BODY_MIN_ROWS` floor — the
        same floor the height ladder defends (#431). Measured against the body
        the page would have with a TWO-row band, so the budget does not depend
        on whatever the band grew to on the previous paint. Before layout
        (height 0) it is 2: the mount frame keeps the stylesheet band.
        """

        try:
            height = self.size.height
        except Exception:
            height = 0
        if height <= 0:
            return 2
        body_with_two_row_band = self._body_rows() + (self._detail_rows - 2)
        spare = max(body_with_two_row_band - _BODY_MIN_ROWS, 0)
        return min(_DETAIL_WRAP_MAX_ROWS, 2 + spare)

    @staticmethod
    def _join_detail(parts: list[tuple[str, Style, bool]]) -> Text:
        """Assemble one rung of the shed ladder with its separators.

        ``parts`` are ``(text, style, is_key)``. Help and clause are joined
        by `` · ``; the key path is set off by three spaces, the same gutter
        the collapsed row uses. The separators live here, once, so a rung
        that drops a part cannot leave a dangling dot behind.
        """
        out = Text()
        for index, (body, style, is_key) in enumerate(parts):
            if index:
                out.append("   " if is_key else " · ", style=style)
            out.append(body, style=style)
        return out

    def _detail_clause(self, row: "_Row") -> str:
        """The state-dependent clause appended to a setting row's help.

        At most ONE, never two, because they are mutually exclusive states and
        because the row's whole shedding discipline rests on the help being the
        last thing to give way. Both are new with #440's model and both answer
        a question the page could not answer before:

        - While CHOOSING, that browsing this list is free. It is the sentence
          the redesign exists to make true, and the expansion is exactly where
          a user decides whether to trust it.
        - On an off-default row, WHAT ``r`` would restore. `r` has no confirm —
          it is definitionally a return to a known state — so naming the value
          is what lets a user predict it before pressing. Gated on the same
          predicate that decides whether the key is offered at all, so the
          detail line and the footer cannot disagree about it.
        """
        setting = row.setting
        if setting is None:
            return ""
        if self._expanded == setting.key:
            # Short enough to survive 80×24 and 100×30 next to the key path.
            # The long form ("nothing is saved until you press enter") only
            # fitted at 160 columns, which is not a size this page measures
            # (review round 1, U2).
            return _t_chrome(_svc.clause_not_saved(save_key=_KEY_SAVE))
        gated = self._gate_clause(setting)
        if gated:
            return gated
        if not settings_io.is_default(self._manager, setting):
            # `raw=True`: the value is a word INSIDE this sentence, so only the
            # sentence is projected (PR #4361 R1).
            default = settings_io.setting_default(self._manager, setting)
            return _t_chrome(
                _svc.clause_default(value=_render_value(default, setting=setting, raw=True))
            )
        return ""

    def _gated_off(self, setting: Setting) -> bool:
        """Is ``setting`` a child of a master switch that is currently OFF?"""
        if setting.gated_by is None:
            return False
        master = settings_io.BY_KEY.get(setting.gated_by)
        return master is not None and not bool(settings_io.read_setting(self._manager, master))

    def _gate_clause(self, setting: Setting) -> str:
        """The state clause for a master switch and for its children.

        VPN uses the supervisor's in-memory profile parsing so an armed switch
        with only separators/whitespace is still visibly inactive. The cleanup
        policy's state-dependent sentence comes
        from the SAME dry-run path the CLI uses, so the number here and the
        number ``lop sessions cleanup --dry-run`` prints cannot disagree
        (UX round 1, U1; design D6):

        * child with master OFF → ``inert: <master label> is off``;
        * master ON with no limits → ``on, but no limits set below``;
        * master ON with limits → ``would remove N at next launch · preview:
          lop sessions cleanup --dry-run``.

        The count is computed lazily and cached against the cleanup values,
        never on every repaint: a store walk per keystroke would make the
        page feel slow on a large store, and the values are what change it.
        """
        if setting.gated_by is not None:
            if self._gated_off(setting):
                master = settings_io.BY_KEY.get(setting.gated_by)
                label = master.label if master else str(setting.gated_by)
                return _t_chrome(_svc.clause_inert(master=label))
            return ""
        if setting.key in ("vpn.enabled", "vpn.profiles"):
            from local_operator.vpn.settings import VpnSettings

            vpn = VpnSettings.from_values(self._manager.get_config().values)
            if vpn.enabled and not vpn.profile_list():
                # Paint the registry's live copy, keeping its two localized
                # facts without replacing the persisted switch or owning its keys.
                profiles = _paint(settings_io.BY_KEY["vpn.profiles"].label)
                enabled = settings_io.BY_KEY["vpn.enabled"]
                off = next(choice for choice in enabled.choices if choice.value is False)
                inactive = _paint(off.description)
                return f"{profiles}: 0 · {inactive}"
            return ""
        if setting.key != "session.cleanup.enabled":
            return ""
        if not bool(settings_io.read_setting(self._manager, setting)):
            return ""
        count = self._cleanup_preview_count()
        if count is None:
            return _t_chrome(_svc.clause_no_limits())
        return _t_chrome(
            _svc.clause_would_remove(
                count=count,
                shown=str(count),
                command="lop sessions cleanup --dry-run",  # i18n: ignore CLI command
            )
        )

    def _cleanup_preview_count(self) -> int | None:
        """How many sessions the configured policy would remove at next
        launch, or ``None`` when no limit is set. Cached per policy value."""
        from local_operator.session.cleanup import policy_from_config, run_cleanup

        policy = policy_from_config(self._manager)
        if not policy.has_any_limit:
            return None
        cached = self._cleanup_preview_cache
        if cached is not None and cached[0] == policy:
            return cached[1]
        try:
            root = Path(self._manager.config_dir)
            result = run_cleanup(root, policy, dry_run=True)
            count = len(result.removed)
        except Exception:  # noqa: BLE001 — a preview must never take the page down
            count = 0
        self._cleanup_preview_cache = (policy, count)
        return count

    #: Narrowest page that still shows BOTH columns. Below it the pane is
    #: hidden and the settings list takes the whole body: the pane is context,
    #: the list is the subject, and two columns in 70 cells leaves neither one
    #: readable. Measured from the pane's own 34 cells plus a settings list
    #: wide enough for a label and its value (`_VALUE_COLUMN` + room).
    _TWO_COLUMN_MIN_WIDTH = 92

    def _pane_width(self) -> int:
        """Usable cells in the read-only pane, minus its left padding.

        Derived from :data:`_PANE_WIDTH` and NOT from ``self._pane_view.size``.
        That is the fix for a real defect: ``_repaint`` runs from ``on_mount``,
        which is BEFORE Textual has laid the children out, so every child size
        is still ``0`` at that moment. Truncating against a zero width clipped
        the pane to "si…"/"manager…" and wrapped the section headers, and
        because nothing repainted after layout the first frame stayed wrong.
        The view's OWN width is known in ``on_resize``, so every width here is
        computed from it.
        """
        return max(_PANE_WIDTH - 3, 12)

    def _pane_fits(self) -> bool:
        """Whether this terminal is wide enough to carry the second column."""
        try:
            return self.size.width >= self._TWO_COLUMN_MIN_WIDTH
        except Exception:
            return True

    def _detail_width(self) -> int:
        """Cells the detail ROW may occupy, which is not the list's width.

        The detail line is a full-width ``Static`` spanning the whole view
        (``compose`` yields it OUTSIDE ``_columns``), so it keeps its cells
        whether or not the read-only pane is displayed. Budgeting it with
        :meth:`_list_width` — which subtracts ``_PANE_WIDTH`` — clipped the
        delete confirmation to 60 cells inside a 96-cell row at 100 columns,
        truncating `openrouter-budget-fallback` to `openrou…` while the chain
        row directly above it showed the same name in full, with 29 cells of the
        row empty (design round 3, D12). The 80-column case hid it because the
        pane is hidden there and the two figures come within two cells.

        Two cells go to the view's own horizontal padding (`.settings-view`
        declares `padding: 1 1 1 1`), the same reservation `_list_width` makes
        for the scrollbar gutter — derived from the view's width for the reason
        :meth:`_pane_width` records: children are still ``0`` wide at
        ``on_mount``.
        """
        try:
            total = self.size.width
        except Exception:
            total = 80
        if total <= 0:
            total = 80
        return max(total - 2, 24)

    def _list_width(self) -> int:
        """Cells a settings row may occupy, computed from the VIEW's width.

        The view's width is the one dimension known before the children are
        laid out (see :meth:`_pane_width`), so the list's share is derived
        rather than read back off the body. Two cells go to the scrollbar
        unconditionally: with ``scrollbar-gutter: stable`` the column is
        reserved whether or not the thumb is painted, and a fifty-row registry
        is taller than any viewport here anyway — assuming them away is what let
        rows wrap by exactly two cells. The reservation and the painted bar now
        agree rather than merely happening to match (design round 1, D1).
        """
        try:
            total = self.size.width
        except Exception:
            total = 80
        if total <= 0:
            total = 80
        if self._pane_fits():
            total -= _PANE_WIDTH
        return max(total - 2, 24)

    def _paint_pane(self) -> None:
        """The read-only side pane: providers plus teams or agents.

        Read-only, and it says so. Teams and agents are configured in files
        this page has no business rewriting, but a user who has never run
        ``/team`` does not know the feature exists — so the page makes them
        DISCOVERABLE without pretending to own them.
        """
        # Hidden, not squeezed, below the two-column threshold. `display` is
        # what the layout reads, so the settings body reclaims the cells
        # instead of the pane sitting there at an unreadable width.
        self._pane_view.display = self._pane_fits()
        if not self._pane_fits():
            self._pane_text = Text()
            return
        dim = Style(color=theme_mod.semantic_color("dim"))
        muted = Style(color=theme_mod.semantic_color("muted"))
        faint = Style(color=theme_mod.semantic_color("faint"))
        head = Style(color=theme_mod.semantic_color("fg"), bold=True)
        accent = Style(color=theme_mod.semantic_color("accent"))

        room = self._pane_width()
        # Assembled as a LIST of lines rather than appended straight into a
        # Text, so the whole block can be measured against the pane's height
        # before it is painted. Appending directly is what let the pane paint
        # eight lines into seven rows: nothing downstream could see the total
        # (review round 2, D6).
        # Each line is a LIST of styled segments, because a provider row is two
        # inks on one line (the id in `muted`, its state in `faint`) and folding
        # them into a single style loses the distinction the row is built on.
        header: _PaneLine = [(_t_sv(_sv.pane_providers_header()), head)]
        provider_lines: list[_PaneLine] = []
        if self._providers:
            for provider in self._providers:
                # The row type is the tag, never the contents of either string.
                # Resolve each paint so language changes need no credential I/O.
                if isinstance(provider, ProviderStateRow):
                    name = provider.provider_id
                    state = provider_state_label(provider.state_code)
                else:
                    name, state = provider
                # Truncated per SEGMENT so the id survives and the state gives
                # way: "anthropic" is what the row is about, and a clipped id
                # is unreadable where a clipped state is merely terse.
                width = max(room - cell_len(name) - 4, 3)
                provider_lines.append(
                    [
                        (f"  {truncate_cells(name, room - 2)}  ", muted),
                        (truncate_cells(state, width), faint),
                    ]
                )
        else:
            # `room - 2` because the two-space indent is part of the painted
            # line: budgeting the text against the full width and THEN adding
            # the prefix overran the pane by exactly those two cells, which is
            # the one line in the pane that got this wrong (design round 2, D10).
            provider_lines.append(
                [
                    (
                        "  "
                        + truncate_cells(
                            _t_sv(_sv.pane_providers_empty(command="/login <provider>")),
                            room - 2,
                        ),
                        dim,
                    )
                ]
            )
        # The header and the provider rows stay SEPARATE all the way into
        # `_fit_pane`, which sheds them as a section. Flattening them into one
        # list is what let the shedding loop delete `rendered[1]` believing it
        # was the separator when it was the first provider (design round 3,
        # D11). `used` below is the flat count the roster budget needs: the
        # header, the provider rows and the blank that follows them.

        # The tab row names BOTH panes and marks the live one, so ←/→ has a
        # visible target rather than being a key you have to already know about.
        tabs = Text(no_wrap=True, overflow="ellipsis")
        for pane in (_PANE_TEAMS, _PANE_AGENTS):
            tab = _t_sv(_PANE_LABELS[pane]())
            tabs.append(f"{tab}  ", style=accent if pane == self._pane else dim)
        tabs.append("(←→)", style=faint)

        rows = self._teams if self._pane == _PANE_TEAMS else self._agents
        # Grouped per ROSTER ENTRY rather than flattened into lines, for the
        # reason the header/provider split records one section up: `_fit_pane`
        # has to shed a roster entry as a unit and turn it into a count, and it
        # cannot do that to a flat list of lines it can no longer attribute to
        # an entry. Flattening here is what made the roster's spill line — the
        # LAST element of the flat list — the FIRST thing the shedding loop
        # popped, so the roster lost the line saying it existed before it lost
        # the rows that line was summarising (design round 4, D15).
        entries: list[list[_PaneLine]] = []
        hidden = 0
        # The empty state is a STATEMENT about absence, not a roster that can be
        # folded into a count: `… 1 more` over an empty registry would invent an
        # agent. So it sheds by dropping its lines, exactly as the provider
        # section's own empty state does, and never grows a count.
        foldable = bool(rows)
        if not rows:
            # An HONEST empty state: name the thing that is missing and the
            # command that creates it. "No teams" alone leaves a user unable to
            # tell an empty registry from a broken page.
            verb = "/team" if self._pane == _PANE_TEAMS else "/agent"
            empty = _sv.pane_teams_empty() if self._pane == _PANE_TEAMS else _sv.pane_agents_empty()
            hint = _t_sv(_sv.pane_empty_hint(command=verb))
            entries.append([[(f"  {truncate_cells(_t_sv(empty), room - 2)}", dim)]])
            entries.append([[(f"  {truncate_cells(hint, room - 2)}", faint)]])
        else:
            # The ROSTER is what gives way, not the caption. `read-only` used to
            # be appended unconditionally and simply fell off the bottom once
            # three agents at three rows each overran the pane's height — and
            # that caption is the one word carrying the editable/not boundary,
            # beside rows that ARE editable in the identical row grammar, in
            # exactly the pane a user is most likely to want to edit ("can I
            # change this agent's effort here?"). It degraded silently with
            # roster size (design round 1, D2). A clipped roster with an intact
            # boundary statement is the right trade, and the `+N more` line
            # makes the clipping visible rather than silent.
            #
            # `used` counts the head block and the tab row, both of which are
            # already decided above.
            used = 1 + len(provider_lines) + 1
            shown, hidden = self._budget_pane_rows(rows, used=used + 1)
            for name, facts, summary in shown:
                entry: list[_PaneLine] = [[(f"  {truncate_cells(name, room - 2)}", muted)]]
                if self._pane == _PANE_TEAMS and isinstance(facts, str):
                    entry.extend(_paint_team_facts_lines(facts, room - 4, muted=muted, faint=faint))
                else:
                    entry.extend(_paint_facts_lines(facts, room - 4, muted=muted, faint=faint))
                if summary:
                    entry.append([(f"    {truncate_cells(summary, room - 4)}", faint)])
                entries.append(entry)

        self._pane_text = self._fit_pane(
            header,
            provider_lines,
            tabs,
            entries,
            hidden,
            dim,
            roster_foldable=foldable,
        )
        # The pane is resolved once at open (providers, teams, agents) and was
        # byte-identical on 59/59 consecutive cursor moves, so this repaints on
        # a pane SWITCH and on nothing else.
        self._pane_view.update_if_changed(self._pane_text)

    def _fit_pane(
        self,
        header: "_PaneLine",
        provider_lines: list["_PaneLine"],
        tabs: Text,
        entries: list[list["_PaneLine"]],
        roster_hidden: int,
        dim: Style,
        *,
        roster_foldable: bool,
    ) -> Text:
        """Assemble the pane so the ``read-only`` caption is always the last row.

        The caption is reserved OUTSIDE the competition rather than appended
        after it, because it is the one line carrying the editable/not boundary
        and it was the line that fell off. ``_budget_pane_rows`` gets the roster
        right whenever its height derivation holds, but its ``room <= 0`` early
        return handed back "show nothing, hide everything" while the caller went
        on to paint a spill line AND the caption anyway — eight lines into a
        seven-row pane, with `read-only` the row that vanished, which is D2's
        symptom one size band below where D2 was tested (review round 2, D6).

        So the fit is enforced HERE, on the assembled block, where the total is
        knowable. Shedding runs least-load-bearing first: the roster and its
        spill line, then the blank separator, then the provider detail rows.
        The tab row and the caption survive to the last two rows, because a pane
        that cannot say what it is or whether it is editable is worse than no
        pane at all.

        BOTH sections shed into a COUNT rather than vanishing, and that symmetry
        is the invariant rather than a per-section rule. The first version of
        this ladder gave the guarantee to providers and took it from the roster
        in the same commit: step 1 popped from the end of a FLAT list of roster
        lines, whose last element is the ``… N more`` spill line, so the roster
        lost its count before it lost the rows the count summarised — the exact
        inversion of step 3's provider logic, painting `teams  agents  (←→)` over
        nothing while three agents were configured (design round 4, D15). The
        roster now arrives as ENTRIES with a separate ``roster_hidden``, so the
        same "pop a unit, increment the count" move is available to it, and both
        sections collapse to a one-line count before either disappears.

        Provider rows shed into a COUNT rather than vanishing. The previous
        version deleted from index 1 — which is the first provider row, not the
        separator its comment named — so between 20 and 26 terminal rows it ate
        signed-in providers from the top, and at 20-24 rows it painted a bold
        `providers` header with nothing under it. That frame is indistinguishable
        from the honest empty state the page deliberately paints (`none logged
        in — /login <provider>`), so the pane stated the OPPOSITE of the truth
        about the user's own logins while satisfying the height invariant D6
        added (design round 3, D11). A `… N more` line is the vocabulary the
        roster already uses for the same trade, and the last provider row is
        given up to make space for it rather than the count displacing content
        silently. Below that the header and the count collapse onto ONE line
        (`providers  … 3 more`), and only when even that will not fit does the
        section go entirely. Saying nothing about providers is honest; a header
        standing over nothing is the one shape this pane must never paint,
        because it is indistinguishable from the empty state.
        """
        height = self._pane_height()
        if height <= 1:
            # One row to spend: it goes to the boundary statement, not to the
            # `providers` header. A pane that shows a roster-ish line without
            # saying it is read-only is the failure D2 and D6 are both about;
            # a pane showing only `read-only` is merely small.
            return Text(
                _t(_x.settings_view_read_only_pane()), style=dim, no_wrap=True, overflow="ellipsis"
            )
        # Two rows for the caption block (its blank separator and the word),
        # collapsing to one when the pane cannot afford the separator. The
        # separator is a SPACING row, so it sheds later than the roster but
        # earlier than any row carrying a fact — see step 5.
        separator = height >= 3

        def available() -> int:
            return height - (2 if separator else 1)

        roster = list(entries)
        spilled = roster_hidden
        roster_collapsed = False
        shown = list(provider_lines)
        hidden = 0
        gap = True
        # The empty state (`none logged in — /login <provider>`) is a STATEMENT,
        # not a row that can be folded into a count — "… 1 more" over an empty
        # registry would invent a provider. So it sheds with its header instead.
        foldable = bool(self._providers)

        collapsed = False

        def provider_block() -> list[_PaneLine]:
            """The provider section exactly as it would paint right now."""
            if collapsed:
                # Header and count on ONE line, so a section with configured
                # providers still states that it has them when it cannot afford
                # a row each. `providers  … 3 more` is two cells longer than the
                # header alone and says something true, where the header alone
                # says the opposite of the truth.
                return [[header[0], ("  " + _more(hidden), dim)]]
            if not shown and not hidden:
                return []
            block = [header, *shown]
            if hidden:
                block.append([("  " + _more(hidden), dim)])
            return block

        def roster_block() -> list[_PaneLine]:
            """The roster's own lines, BELOW the tab row, as they would paint.

            Excludes the tab row itself, which is painted from ``tabs`` and
            costs its line unconditionally. When the roster collapses, the count
            rides on that tab row instead of appearing here, so this returns
            nothing and the caller adds the count to the tab line.
            """
            if roster_collapsed:
                return []
            block: list[_PaneLine] = []
            for entry in roster:
                block.extend(entry)
            if spilled:
                # `+` dropped from the count. `+ add a hop` and `+ add a chain`
                # are BUTTONS in the same frame and the same ink, so leading a
                # statement of fact with the page's own "this row adds one"
                # glyph made a count read as an affordance (design round 2, D9).
                block.append([("  " + _more(spilled), dim)])
            return block

        def painted() -> int:
            # The tab row always costs its one line: a pane that cannot say
            # which of the two rosters it is showing is worse than a short one.
            # The collapse rung does not save that line, it MOVES the count onto
            # it — `teams  agents  (←→)  … 3 more` is one line where the count
            # was a second one.
            return len(provider_block()) + (1 if gap else 0) + 1 + len(roster_block())

        # 1. Roster ENTRIES fold into a count, LAST first — the same priority
        #    step 3 applies to providers. The count is what survives, because a
        #    roster that says "… 3 more" is telling the truth about a registry
        #    the pane cannot afford to list, while a tab row over nothing is
        #    indistinguishable from the honest empty state this pane paints for
        #    a genuinely empty registry (design round 4, D15).
        while painted() > available() and roster and roster_foldable:
            roster.pop()
            spilled += 1
        # 2. An unfoldable roster is the empty STATEMENT, which has no count to
        #    fold into, so its lines simply go — the same trade step 6 makes for
        #    the provider empty state. The tab row still says which pane is live.
        while painted() > available() and roster and not roster_foldable:
            roster.pop()
        # 3. Down to one line for the whole roster: the tab row carries the count
        #    itself. `teams  agents  (←→)  … 3 more` is the roster's exact
        #    analogue of `providers  … 3 more`, and it is what keeps the pane
        #    from claiming an empty roster in order to fit its box.
        if painted() > available() and roster_foldable and spilled:
            roster_collapsed = True
        # 4. The blank separating the provider block from the tab row.
        if painted() > available():
            gap = False
        # 5. Provider rows fold into a count, LAST first, so the pane keeps
        #    saying how many it is withholding instead of silently dropping
        #    them (design round 3, D11).
        while painted() > available() and shown and foldable:
            shown.pop()
            hidden += 1
        # 6. Down to one line for the whole section: the header carries the
        #    count itself rather than standing over nothing. A `providers`
        #    header with no rows beneath it reads as "none configured", which is
        #    the opposite of the truth when providers ARE signed in — the one
        #    statement this pane must never make (design round 3, D11).
        if painted() > available() and foldable:
            collapsed = True
        # 7. The caption's own blank line. It is spacing, and spacing is worth
        #    less than the fact that providers exist: at a 3-row pane (a 20-row
        #    terminal) keeping it is what forced the section out entirely, so
        #    the pane spent a row on whitespace to say nothing about three
        #    signed-in providers. `read-only` still sits last, just without the
        #    gap above it.
        if painted() > available() and separator:
            separator = False
        # 8. No room even for one line: the provider section goes entirely.
        #    Saying NOTHING about providers is honest; announcing an empty one
        #    is not. The roster has no equivalent rung, because its tab row is
        #    reserved outside the competition with the caption — so the roster's
        #    last surviving form is always the collapsed count, never silence.
        if painted() > available():
            collapsed = False
            shown = []
            hidden = 0

        text = Text(no_wrap=True, overflow="ellipsis")
        for segments in provider_block():
            for chunk, style in segments:
                text.append(chunk, style=style)
            text.append("\n")
        if gap:
            text.append("\n")
        if roster_collapsed:
            # The count rides on the tab row itself. The tab row keeps its own
            # accent because it still names the live pane; the count follows in
            # `dim` so it reads as a fact rather than as a third tab.
            #
            # Budgeted by cells, because the height arithmetic above counts
            # this as ONE row: a row wider than the pane wraps onto a second
            # one nothing paid for and pushes the `read-only` caption out of
            # the box (es `equipos  agentes  (←→)  … 12 más` is 32 cells
            # against 31 — PR #4361 QA Q3 / design D3). Widest first: the full
            # row; then without the `(←→)` key hint, because the count is a
            # FACT (entries are withheld) and the hint only an accelerator the
            # footer legend also carries; then the bare tabs, never a wrap.
            count = _t(_x.settings_view_overflow_more(spilled=str(spilled)))
            room = self._pane_width()
            bare = tabs[: len(tabs.plain) - len("(←→)")]
            bare.rstrip()
            if cell_len(tabs.plain) + cell_len(count) <= room:
                text.append_text(tabs)
                text.append(count, style=dim)
            elif cell_len(bare.plain) + cell_len(count) <= room:
                text.append_text(bare)
                text.append(count, style=dim)
            else:
                text.append_text(tabs)
        else:
            text.append_text(tabs)
        text.append("\n")
        for segments in roster_block():
            for chunk, style in segments:
                text.append(chunk, style=style)
            text.append("\n")
        if separator:
            text.append("\n")
        text.append(_t(_x.settings_view_read_only_label()), style=dim)
        return text

    def _budget_pane_rows(
        self, rows: Sequence[tuple[str, AgentFacts | str, str]], *, used: int
    ) -> tuple[list[tuple[str, AgentFacts | str, str]], int]:
        """Split the roster into what fits above the caption, and the rest.

        Each entry costs up to three rows (name, facts, an optional summary),
        and the caption plus its leading blank line costs two that are reserved
        here rather than competed for. A `+N more` line is only worth its own
        row when something is actually hidden, so the budget is recomputed once
        the spill line is known to be needed — otherwise an exactly-fitting
        roster would shed an entry to make room for a line saying it had.
        """
        height = self._pane_height()
        # Two for the caption block; one held back for a possible `+N more`.
        room = height - used - 2
        if room <= 0:
            return ([], len(rows))

        def cost(entry: tuple[str, AgentFacts | str, str]) -> int:
            return 3 if entry[2] else 2

        def take(limit: int) -> int:
            spent = 0
            count = 0
            for entry in rows:
                spent += cost(entry)
                if spent > limit:
                    break
                count += 1
            return count

        count = take(room)
        if count < len(rows):
            count = take(room - 1)
        return (list(rows[:count]), len(rows) - count)

    def _pane_height(self) -> int:
        """Rows the pane has to work with, derived from the VIEW's height.

        Derived rather than read off ``self._pane_view.size`` for the reason
        :meth:`_pane_width` records in full: ``_repaint`` runs from
        ``on_mount``, before Textual has laid the children out, so every child
        size is still ``0`` at that moment and a budget computed against zero
        paints a first frame that differs from the settled one.
        """
        try:
            height = self.size.height
        except Exception:
            height = 0
        if height <= 0:
            return 14
        # Floored at 1, not at 4. A floor of 4 claimed rows the pane does not
        # have on a very short terminal — at 16 rows the view is 7 tall and the
        # pane is laid out 1 row high, so a budget of 4 overpainted it by three
        # lines however carefully the caller then measured (review round 2, D6).
        # Subtracts the LIVE chrome count rather than `_PANE_CHROME_ROWS`:
        # the height ladder sheds 1-row units (padding, then the rule) so
        # the body keeps a setting row, and a pane still budgeted against
        # the full 7 would claim rows the body just reclaimed (#431).
        return max(height - self._chrome_rows(), 1)

    def _body_rows(self) -> int:
        """Rows the settings list occupies, derived from the VIEW's height.

        Derived rather than read off ``self._body.size`` for the same
        reason :meth:`_pane_height` records: during ``on_resize`` the
        child's size is still the previous layout, and a scroll computed
        against that stale height parks a 2-row body as if it were 1
        (hiding the section header the extra row had just made room for).
        """
        try:
            height = self.size.height
        except Exception:
            return 0
        if height <= 0:
            return 0
        return max(height - self._chrome_rows(), 0)

    def _chrome_rows(self) -> int:
        """Rows of page chrome currently shown, for the pane's height budget.

        Title + detail + hints are never shed (5). The rule and the
        columns' top padding are the 1-row units the height ladder
        spends; counting them live is what keeps the pane's budget
        honest after a shed.
        """
        rows = _PANE_CHROME_ROWS
        if not self._chrome_rule:
            rows -= 1
        if not self._chrome_pad:
            rows -= 1
        # A listed help wrapped past the band's two rows (QA round 2, Q1):
        # those rows are chrome while the cursor sits on that row.
        rows += self._detail_rows - 2
        return rows

    def _apply_height_ladder(self) -> None:
        """Shed 1-row chrome units until the body can paint a setting row.

        The width ladder in :meth:`_paint_hints` already sheds whole
        hints so a narrow terminal keeps ``esc``. The vertical analogue
        was missing: at 16 rows the view is 7 tall, the 1fr columns
        resolved to 0 content rows, and the page kept its full chrome
        around a blank band (#431).

        Units, first to last, each 1 row so restoring one never drops
        the body — a 2-row shed (the detail line) at 16 would give the
        body 2 rows, and putting it back at 17 would drop the body to
        1, so the page would get worse as the terminal grew:

        1. the columns' top padding (the quiet row above the list),
        2. the rule.

        Title, ``esc``, and the detail line stay: the detail is where
        a validation error and a delete ask live, and shedding 2 rows
        is the non-monotonic move above. Below even that (view ≲ 5)
        the columns hide and the detail names the constraint rather
        than describing a row the user cannot see.

        ``self.size.height`` is 0 on the mount paint, before layout.
        Leaving chrome at stylesheet defaults there is what keeps the
        first frame at a normal size identical to the settled one
        (the opening-frame test); ``on_resize`` applies the ladder
        against the real height.
        """
        try:
            height = self.size.height
        except Exception:
            height = 0
        if height <= 0:
            return
        # Fixed chrome: title (1) + detail (2) + hints (2) = 5.
        # Full chrome is 7 (those plus rule and pad). Restore a unit
        # only when the body would still meet its floor WITH that unit
        # on — otherwise a growing terminal spends the new row on
        # padding instead of a second setting, which is chrome winning
        # the trade the issue forbids.
        #
        #   height 6: no rule, no pad, body 1
        #   height 7: rule,    no pad, body 1
        #   height 8: rule,    no pad, body 2
        #   height 9: rule,    pad,    body 2   ← pad returns, body holds
        show_rule = height - 5 - 1 >= _BODY_MIN_ROWS
        show_pad = height - 5 - 1 - 1 >= 2
        body = height - 5 - (1 if show_rule else 0) - (1 if show_pad else 0)
        too_short = body < _BODY_MIN_ROWS
        self._chrome_pad = show_pad and not too_short
        self._chrome_rule = show_rule and not too_short
        self._chrome_columns = not too_short
        if too_short and not self._too_short and self._capture is not None:
            # GOING too-short ENDS a live capture, rather than trying to keep
            # its escape clause legible.
            #
            # Capture disarms every app binding through `check_action`,
            # ctrl+c included, so it is only safe while the page can SAY so.
            # Below the body floor it cannot: the row that would name the key
            # is hidden, the detail line is down to ~42 cells, and at height 10
            # the detail widget is not painted at all (design round 2, D10) —
            # so there is no width at which shortening a string is a general
            # answer. Round 2's D9 was exactly that: `esc cancels` clipped away
            # with no mark, leaving every binding dead and no stated exit.
            #
            # Ending it is also the honest reading of the gesture. A user who
            # shrinks the terminal mid-capture has abandoned the row — nothing
            # of theirs is lost, because a capture holds at most one unconfirmed
            # key that was never written, and the row keeps the value it had.
            # The alternative trades a guaranteed-safe state for a string that
            # must stay short enough at every future width.
            self._end_capture()
        self._too_short = too_short
        self._rule.display = self._chrome_rule
        self._columns.display = self._chrome_columns
        # Stylesheet default is `padding: 1 0 0 0`. Clearing it is the
        # first 1-row shed; restoring it is a 1-row cost, so a terminal
        # growing from 16 to 17 never loses the body row it just gained.
        self._columns.styles.padding = (1, 0, 0, 0) if self._chrome_pad else (0, 0, 0, 0)

    def _paint_chrome(self) -> None:
        muted = Style(color=theme_mod.semantic_color("muted"))
        dim = Style(color=theme_mod.semantic_color("dim"))
        head = Style(color=theme_mod.semantic_color("fg"), bold=True)
        title = Text(no_wrap=True, overflow="ellipsis")
        title.append(_t(_x.settings_view_title()), style=head)
        title.append("  ·  ", style=muted)
        # The FILE is named on the title, because "where did that go?" is the
        # question an immediate write raises and the answer is not guessable.
        #
        # Truncated HERE rather than left to the Text's own ellipsis: a segment
        # that overflowed the line was dropped whole by the renderer rather
        # than cut, so a long config path (a scratch dir under /var/folders,
        # which is exactly what a capture and a test use) rendered the title as
        # "settings  ·" with no path at all.
        path = self._config_path()
        title.append(truncate_cells(path, max(self._title_room(), 12)), style=dim)
        self._title_text = title
        # The title is the config path: identical on every cursor move, and
        # changed only by a resize (the truncation budget) or a config-path
        # change.
        self._title.update_if_changed(title)

        width = max(self.size.width - 2, 1)
        self._rule_text = Text("─" * width, style=dim)
        # `"─" * width` — changed only by a resize.
        self._rule.update_if_changed(self._rule_text)
        self._paint_hints()

    def _current_is_readonly(self) -> bool:
        """Is the highlighted row one no editing key can act on?

        Retired settings, and the agent-messages rows while this process holds
        a §5.6 F reading: the flow cannot resume, so those controls are
        presented view-only and the footer must not advertise `enter`/`r`
        (design round 1, D3). Only while nothing is in progress: an open
        editor or an armed delete owns the footer's wording (it teaches
        `enter save` / `esc cancel`), and neither state can be entered from
        such a row anyway.
        """
        if self._editing is not None or self._confirm_delete is not None:
            return False
        row = self._current()
        if row is None or row.setting is None:
            return False
        if row.setting.kind is Kind.READONLY:
            return True
        return self._bridge_lock_note(row.setting) is not None

    def _bridge_lock_note(self, setting: Setting | None) -> str | None:
        """The §5.6 F sentence while the bridge's flow cannot resume, else None.

        Read from the process-local availability record — the ONE place a
        status boundary writes — so the page renders what THIS process last
        observed and never fetches around the read discipline (§5.1). ``None``
        covers both "not a bridge row" and "no F reading": the two cases a
        caller treats identically (nothing to explain).
        """
        if setting is None or setting.section != bridge_availability.BRIDGE_SECTION:
            return None
        observed = bridge_availability.observed(self._manager.config_dir)
        if observed is None or not observed.get("read_only"):
            return None
        note = observed.get("note")
        return note if isinstance(note, str) and note else None

    def _refuse_locked_bridge(self, setting: Setting | None) -> bool:
        """Refuse an editing key on a view-only agent-messages row (§5.6 F).

        Mirrors the retired-row refusal's shape — the page's established
        answer to "why did my key do nothing" — with the contract's own F
        sentence as the reason (review round 1, Q3 / design round 1, D3).
        """
        note = self._bridge_lock_note(setting)
        if note is None:
            return False
        self._error = note
        self._repaint()
        return True

    def _reset_applies(self) -> bool:
        """Would ``r`` actually do something on the highlighted row?

        THE predicate behind the footer hint, the detail line's ``default: …``
        clause and :meth:`action_reset`'s guard — one question in one place, so
        the three cannot answer it differently. That is not hypothetical: the
        page already shipped a state where the hint was lit, the detail line
        said nothing, and the key rewrote config.yml (#440 §1.3).

        ``is_default`` rather than ``value != setting.default`` for the reason
        §4.3 gives: `r` acts on whether the key is STORED, which is a different
        question from whether the value matches, and they diverge for a value
        stored explicitly at the shipped default.
        """
        if self._editing is not None:
            # Printables belong to the buffer. Advertising `r default` here is
            # the #425 anti-pattern: the hint is not inert, it types `r` into
            # the value (review round 1, U5).
            return False
        if self._capture is not None:
            # The same anti-pattern with a longer reach: while a row is
            # listening, `r` is a key to BIND, so a lit `r default` would not
            # merely be inert — pressing it would capture `r` and put the user
            # one `enter` away from binding the page's own reset key.
            return False
        if self._confirm_delete is not None:
            # An armed delete owns the footer's wording, exactly as
            # `_current_is_readonly` documents. `r` still disarms the ask.
            return True
        row = self._current()
        if row is None:
            return True
        if row.kind == "choice" and row.setting is not None:
            # A CHOICE row: `action_reset` refuses outright here (it requires a
            # `setting` row), so the honest answer is the owning setting's. A
            # user browsing `retry.enabled`'s two members must not be offered
            # `r default` when the flag is already at its default and the key
            # would do nothing on either row — a lit hint whose key is inert is
            # the "nothing happens when I click" bug one step earlier, the rule
            # this whole predicate exists to extend.
            return not settings_io.is_default(self._manager, row.setting)
        if row.setting is None or row.kind != "setting":
            # A chain, hop or add row: `r` says why it does not apply there,
            # which is a real answer and worth advertising.
            return True
        if row.setting.kind is Kind.CASCADE:
            # The cascade explains itself on `r` (a healthy one has no shipped
            # default to restore; a malformed one is cleared by it), so the key
            # acts on this row in both states.
            return True
        return not settings_io.is_default(self._manager, row.setting)

    def _title_room(self) -> int:
        """Cells left for the config path after the ``settings ·`` lead."""
        try:
            return self.size.width - 16
        except Exception:
            return 48

    def _paint_hints(self) -> None:
        """Lay out the footer, shedding WHOLE hints until the row fits.

        The same ladder ``OrgChartView`` uses and for the same reason: a footer
        rendered as one over-wide string is clipped mid-word by the terminal
        ("…back to conversatio"). ``esc`` is never shed — it is the only way
        out — and each rung is measured before it is committed.
        """
        # Annotated: without it each label infers as a distinct `Literal`, and
        # the resulting union is not assignable to `rung`'s `str`/`bool` tuple.
        move: _Hint = (self._move_hint, " " + _t_chrome(_svc.footer_move()), False)
        enter: _Hint = (self._enter_hint, " " + _t_chrome(_svc.footer_change()), True)
        reset: _Hint = (self._reset_hint, " " + _t_chrome(_svc.footer_default()), True)
        pane: _Hint = (self._pane_hint, " " + _t_chrome(_svc.footer_panes()), True)
        tab: _Hint = (self._tab_hint, " " + _t_chrome(_svc.footer_complete()), True)
        # Is a suggestion dropdown live right now? The footer's editing state
        # splits on this: a plain text editor keeps `↑↓ move cancel`, but with a
        # dropdown open ↑↓ browses the list and `tab` completes, so the footer
        # must say THOSE (review round 1, D1/D2/U1). The always-visible hint is
        # what a user scans; leaving it reading `move cancel`/`panes` while the
        # keys browse suggestions and move the caret is the footer-vs-behaviour
        # disagreement D7 exists to forbid.
        dropdown_open = bool(self._suggest_rows())

        # The footer states what the keys do RIGHT NOW, per state, because it
        # is the row users scan for exactly that. Two states rewrite it:
        #
        # While a delete confirmation is pending, `esc` cancels the ask rather
        # than leaving the page — the code was already correct (the ask consumes
        # the key before the page-exit rung) but the footer advertised the other
        # meaning while the detail row said `esc cancels`, so both were on
        # screen at once disagreeing about one key (design round 2, D7).
        #
        # While an editor is open, MOVING CANCELS. U14 taught the old
        # commit-on-move rule on this hint; #440 inverted the rule and the
        # clause has to stay grammatical. `" move · cancels"` painted as
        # `↑↓  move · cancels`, which does not parse, and `esc` was still
        # labelled `back to conversation` even though the first press closes
        # the editor and stays on the page (design round 1, D2 / UX round 1,
        # U4). `" move cancel"` reads as the key's verb; `esc cancel` matches
        # the row contract.
        # A third state joins them with #440: while CHOOSING, `esc` closes the
        # expansion rather than leaving the page (the Esc ladder already worked
        # this way; the footer was the half that did not say so), and `enter`
        # picks rather than opens. Advertising `back to conversation` on a key
        # that cancels is the same footer-vs-detail disagreement D7 found.
        # CAPTURE joins them for exactly the same reason, and more sharply:
        # while a row is listening the app's own bindings are disarmed, so a
        # footer reading `esc back to conversation` would advertise a meaning
        # the key does not have at the one moment the user most needs the way
        # out to be stated correctly.
        if (
            self._confirm_delete is not None
            or self._expanded is not None
            or self._editing is not None
            or self._capture is not None
        ):
            exit_label = _t_chrome(_svc.footer_cancel())
        else:
            exit_label = _t_chrome(_svc.footer_back_to_conversation())
        if self._expanded is not None:
            enter = (self._enter_hint, " " + _t_chrome(_svc.footer_choose()), True)
        if self._capture is not None:
            # `↑↓` does NOT move while capturing — an arrow is a key to bind
            # like any other — so advertising `move` would name a key that
            # does something else entirely. What is true is that any key is
            # being read, and that `enter` commits once one has been.
            move = (self._move_hint, " " + _t_chrome(_svc.footer_any_key()), False)
            # ONLY once a key is held. `enter` is in the reserved set, so
            # pressing it while capture is empty is REFUSED and repaints the
            # detail line in danger ink: the footer would name a key, the user
            # would obey, and get an error (design round 1, D2). This is the
            # page's own "a lit hint whose key does nothing" rule, which the
            # detail line already honoured in both phases — the footer was the
            # half that disagreed.
            enter = (self._enter_hint, " " + _t_chrome(_svc.footer_confirm()), True)
        if self._editing is not None:
            if dropdown_open:
                # ↑↓ browses the suggestions and `tab` completes — the real keys
                # for this state, named where they are always legible instead of
                # only in the row contract the value column sheds first. `enter`
                # saves the highlighted/typed value.
                move = (self._move_hint, " " + _t_chrome(_svc.footer_suggestions()), False)
                enter = (self._enter_hint, " " + _t_chrome(_svc.footer_save()), True)
            else:
                move = (self._move_hint, " " + _t_chrome(_svc.footer_move_cancel()), False)
                enter = (self._enter_hint, " " + _t_chrome(_svc.footer_save()), True)

        def rung(
            leads: list[tuple[HintButton, str, bool]], esc_label: str
        ) -> tuple[list[tuple[HintButton, str, bool]], str]:
            row = list(leads)
            row.append((self._exit_hint, esc_label, bool(row)))
            return (row, esc_label)

        # The pane hint is only offered when there IS a pane. A lit hint whose
        # key does nothing is the "nothing happens when I click" bug one step
        # earlier — the same rule `HintButton.set_actionable` states.
        leads: list[_Hint] = [move, enter, reset]
        # The same rule applied to the ROW: on a retired setting neither key
        # does anything — `enter` only reports that it cannot be changed and `r`
        # returns without resetting — so neither is offered. The last six rows
        # of the page are read-only, and the clamp turned the bottom from a
        # waypoint into a place users park, under a footer promising `enter
        # change · r default` on a row that honours neither (UX round 1, U2).
        # The detail line already says WHY the row is retired; the footer's job
        # is only to stop advertising keys that will not act.
        if self._capture is not None:
            # `←→` is NOT offered: while capturing, an arrow is a key to bind
            # rather than the pane switch, so offering it would name a key that
            # now does something else — the same reason the dropdown branch
            # below drops it.
            #
            # ORDER IS THE SHED ORDER, and here it is inverted from every other
            # state: `enter` leads so that it is the LAST lead dropped as the
            # footer narrows. At 46x18 the ladder shed `enter confirm` while a
            # key was pending, leaving the only committing gesture advertised
            # nowhere (design round 1, D4). `↑↓ any key` is informational —
            # "keys are being read", which the detail line also says — whereas
            # `enter` is the only irreversible action available, so it outranks
            # it. Empty capture offers `enter` nowhere at all (D2), which is
            # what frees the width that makes this fit.
            leads = [enter, move] if self._capture.key else [move]
        elif dropdown_open:
            # The dropdown state offers its own three keys and NOT `r`/`←→`:
            # `r default` types `r` into the buffer (the #425 anti-pattern
            # `_reset_applies` already guards) and `←→` moves the caret, not the
            # pane. Ordered `↑↓ suggestions · tab complete · enter save` so the
            # browse key leads, the accelerator sits beside it, and the commit
            # closes the row — the same reading order as the inline contract.
            leads = [move, tab, enter]
        elif self._current_is_readonly():
            leads = [move]
        elif not self._reset_applies():
            # The SAME rule, one step finer (#440 §4.4). `r` deletes the stored
            # key, so on a row that has no stored key it does nothing at all —
            # and it used to do worse than nothing, rewriting the file to delete
            # a key that was never there (§1.3). Dropping it from `leads` rather
            # than from a hardcoded rung is what keeps the derived narrow rungs
            # below honest; a literal `[move, enter]` here would put `r` back on
            # a default row as soon as the terminal was narrow enough to shed
            # the pane hint, which is the regression invariant 3 warns about.
            leads = [move, enter]
        if self._pane_fits() and not dropdown_open and self._capture is None:
            # `←→` moves the caret while an editor is open, so the pane hint is
            # withheld in the dropdown state where the footer names the caret's
            # real keys instead (it was already meaningless there). While
            # CAPTURING it is withheld for the stronger reason: the arrows are
            # keys to bind there, so the hint would name a key that no longer
            # switches the pane.
            leads.append(pane)
        # The narrow rungs shed to a one-word `esc` label, except in the
        # confirm and choosing states where `cancel` IS the one word and
        # shedding it back to `back` would restore the very ambiguity D7 is
        # about.
        narrow = (
            _t_chrome(_svc.footer_cancel())
            if self._confirm_delete is not None
            or self._expanded is not None
            or self._editing is not None
            or self._capture is not None
            else _t_chrome(_svc.footer_back())
        )
        # The narrower rungs are DERIVED from what this row actually offers,
        # dropping one hint at a time from the right, rather than restating the
        # full ladder: a hardcoded `[move, enter, reset]` rung would put the
        # keys back on a read-only row as soon as the terminal got narrow
        # enough to shed the pane hint.
        shed = [rung(leads[:count], narrow) for count in range(len(leads) - 1, -1, -1)]
        rungs = [
            rung(leads, exit_label),
            rung(leads, narrow),
            *shed,
        ]
        width = max(self.size.width - 2, 1)
        chosen = rungs[-1]
        for plan, esc_label in rungs:
            if self._measure_hints(plan, esc_label) <= width:
                chosen = (plan, esc_label)
                break
        plan, esc_label = chosen
        visible = {hint for hint, _label, _lead in plan}
        leading = self._leading_hint(visible)
        for hint, label, lead in plan:
            # The seam is suppressed on the hint that is FIRST ON SCREEN, which
            # is a fact about DOM order and NOT about position in `plan`.
            # `plan` is the SHED order — capture inverts it so `enter` is the
            # last lead dropped (design round 1, D4) — while hints always paint
            # in the order `compose` yielded them. Keying the suppression to
            # plan position therefore silenced the seam on `enter`, which sits
            # at plan index 0 but paints second, and the footer rendered
            # `any keyenter` as one word (design round 2, D8).
            hint.paint(
                esc_label if hint is self._exit_hint else label,
                lead=lead and hint is not leading,
            )
        for hint in self._HINT_DOM_ORDER_ATTRS:
            getattr(self, hint).display = getattr(self, hint) in visible

    #: The footer hints in the order ``compose`` yields them, which is the
    #: order they PAINT in. Named once because two separate things need it —
    #: the seam suppression and the display sweep — and a second hand-written
    #: copy is how the two would drift apart.
    _HINT_DOM_ORDER_ATTRS = (
        "_move_hint",
        "_tab_hint",
        "_enter_hint",
        "_reset_hint",
        "_pane_hint",
        "_exit_hint",
    )

    def _leading_hint(self, visible: set["HintButton"]) -> "HintButton | None":
        """The visible hint that paints first, in DOM order."""
        for attr in self._HINT_DOM_ORDER_ATTRS:
            hint = getattr(self, attr)
            if hint in visible:
                return hint
        return None

    def _measure_hints(self, plan: list[tuple[HintButton, str, bool]], esc_label: str) -> int:
        # Measured with the SAME seam rule paint uses, or the ladder budgets a
        # row it does not render: the leading hint's ` · ` is 3 cells that will
        # never be drawn, so an undecremented measure over-reserves and sheds a
        # rung earlier than it needs to (design round 2, D8's second note).
        visible = {hint for hint, _label, _lead in plan}
        leading = self._leading_hint(visible)
        row = Text()
        for hint, label, lead in plan:
            row.append(
                hint.preview(
                    esc_label if hint is self._exit_hint else label,
                    lead=lead and hint is not leading,
                )
            )
        return cell_len(row.plain)

    # -- test hooks ---------------------------------------------------------
    def render_lines_for_test(self) -> list[str]:
        """The page as plain strings — title, rule, rows. Assertable.

        The same hook ``UsagePanel`` and ``SessionPickerScreen`` expose, and for
        the same reason: a test that asserts on the strings a user reads cannot
        drift from the frame the way one asserting on widget internals can.
        """
        rows = [self._title_text.plain, self._rule_text.plain]
        rows.extend(self._list_text.plain.split("\n"))
        rows.append(self._detail_text.plain)
        return rows

    def detail_spans(self) -> list[tuple[str, Style]]:
        """The detail row as ``(text, style)`` pairs.

        The styled form is exposed because the row's three meanings — a help
        string, a validation ERROR and a destructive ASK — are distinguished by
        ink and weight, not by text. A test asserting only on the plain string
        cannot tell an ask from a report, which is the confusion design round 2
        (D7) found in the frame itself.
        """
        from rich.console import Console

        return [
            (segment.text, segment.style or Style())
            for segment in self._detail_text.render(Console())
        ]

    def rendered_pane(self) -> str:
        """The read-only pane as plain text. Assertable, and "" when hidden."""
        return self._pane_text.plain

    def rendered_hints(self) -> str:
        """The footer as one string, for the width-shedding assertions."""
        # DOM order — the order the footer actually paints (`compose` yields
        # `move, tab, enter, reset, pane, esc`), so the assembled string matches
        # the frame a user reads rather than a bookkeeping order that would put
        # `tab` after `enter` on screen.
        return "".join(
            hint.rendered()
            for hint in (
                self._move_hint,
                self._tab_hint,
                self._enter_hint,
                self._reset_hint,
                self._pane_hint,
                self._exit_hint,
            )
            if hint.display
        )

    @property
    def selected_key(self) -> str | None:
        """The highlighted row's setting key, or None on a non-setting row."""
        row = self._current()
        if row is None or row.setting is None:
            return None
        return row.setting.key

    @property
    def editing_key(self) -> str | None:
        """Which editor is open, or None."""
        return self._editing

    @property
    def expanded_key(self) -> str | None:
        """Which choice group is open, or None.

        Exposed alongside :attr:`editing_key` because #440 gives the page two
        open states rather than one, and several of its assertions are about
        which one a gesture produced — `enter` on a bool must open THIS one and
        not the editor, which is not a distinction the painted rows make
        obvious on a two-member group.
        """
        return self._expanded

    @property
    def error_text(self) -> str:
        """The inline validation error currently on screen ("" when none)."""
        return self._error

    @property
    def notice_text(self) -> str:
        """The informational detail-row message ("" when none).

        Separate from :attr:`error_text` because the two are inked differently
        and a test that could not tell them apart is how an informational
        message ended up in the danger colour (UX round 2, U16). The ALERT
        message is reported here too — it is what the row is painting — because
        a caller asserting "the page said something" must not have to know which
        of the two slots carried it.
        """
        if self._notice_alert:
            return self._alert_text()
        return self._notice

    # -- suggestion accessors (assertable state) ----------------------------
    def suggestion_labels_for_test(self) -> list[str]:
        """The suggestion dropdown's DISPLAYED labels, best first ("" when none).

        The labels are what the user reads (a `provider/id` selector for a
        model, a bare id for a provider), so a test asserts filtering and
        ordering against them exactly as they appear on the frame.
        """
        return [item.label for item in self._suggestions()]

    def suggestion_values_for_test(self) -> list[str]:
        """The values the dropdown would WRITE, best first ("" when none).

        Distinct from the labels because a model suggestion shows the selector
        but stores the bare id — the split a test has to be able to see, or a
        regression that stored the selector would pass against the label alone.
        """
        return [item.value for item in self._suggestions()]

    def ghost_text_for_test(self) -> str:
        """The inline ghost completion currently shown ("" when none)."""
        return self._suggest_ghost()

    @property
    def suggest_index_for_test(self) -> int:
        """Which suggestion is highlighted, for the arrow-navigation assertions."""
        return self._suggest_index

    # -- leaving ------------------------------------------------------------
    def _focus_self(self) -> None:
        """Focus the page (the move hint's click action).

        Routed through a None-returning helper because ``focus()`` returns
        ``self``, which the ``Callable[[], None]`` action type rejects — the
        same wrapper ``OrgChartView`` needs for its scroll hint.
        """
        try:
            self.focus()
        except Exception:
            pass

    def action_leave(self) -> None:
        self._leave()

    def on_unmount(self) -> None:
        """The last-resort disarm, of the APP's flag as well as this page's.

        The page is torn down by paths it never hears about — a session swap, a
        `/clear`, an app shutdown — and a capture leaked through one of those
        would leave the app with no hotkeys and no surface left to clear the
        flag from.

        Clearing ``self._capture`` alone is NOT a backstop, which is what this
        docstring used to claim: the app's ``_keymap_capture`` is the flag
        ``check_action`` reads, and a message posted from an unmounting widget
        is never delivered, so ``_end_capture()`` cannot carry it. Left set, it
        disarms every app binding INCLUDING ``ctrl+c`` — the R1 failure the
        design is organised around, reached through the one path written to
        prevent it (review round 1, M3). So poke the app directly, exactly as
        ``_close_settings_view`` does.

        Every teardown caller today does go through ``_close_settings_view``,
        so this is unreachable on this head. It is here anyway because that is
        a property of today's call sites rather than a guarantee, and the cost
        of being wrong is the user's interrupt key.
        """
        self._capture = None
        try:
            self.app._set_keymap_capture(False)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 — no app, or already torn down
            pass

    def _leave(self) -> None:
        # Leaving the page cancels a live capture. Ordered before the preview
        # revert because it is the one piece of teardown whose omission costs
        # the user something outside this page: every app hotkey, until the
        # next relaunch.
        if self._capture is not None:
            self._end_capture()
        # Leaving the PAGE is an exit route like any other, and it is the one
        # where a leaked preview would be least recoverable: the expansion is
        # gone, so nothing on screen would ever offer to put the theme back and
        # the app would sit in a state config.yml disagrees with until the next
        # restart (#440 §3, the risk table's High row).
        self._revert_preview()
        self.post_message(SettingsViewDismissed())


class _Row:
    """One painted line: a header, a setting, a choice, or a cascade entry.

    A plain class rather than a dataclass because the union is loose by design
    — a header has a section and no setting, a hop has neither — and declaring
    every field Optional on a frozen dataclass buys nothing over this.
    """

    __slots__ = (
        "kind",
        "section",
        "setting",
        "choice",
        "chain",
        "hop",
        "hop_index",
        "text",
        "suggestion",
    )

    def __init__(
        self,
        *,
        kind: str,
        section: Section | None = None,
        setting: Setting | None = None,
        choice: Any = None,
        chain: str | None = None,
        hop: str | None = None,
        hop_index: int = -1,
        text: str = "",
        suggestion: "_Suggestion | None" = None,
    ) -> None:
        self.kind = kind
        self.section = section
        self.setting = setting
        self.choice = choice
        self.chain = chain
        self.hop = hop or ""
        # For a ``suggest`` row this is the suggestion's ORDINAL within the open
        # dropdown, which is what a click maps back to `_suggest_index`; for a
        # ``hop`` row it is the hop's position in its chain. Same "position of
        # this row within its group" meaning in both, so the slot is shared.
        self.hop_index = hop_index
        self.text = text
        #: The offered value+label for a ``suggest`` row, else None. See
        #: `_Suggestion`.
        self.suggestion = suggestion

    @property
    def selectable(self) -> bool:
        """Whether the cursor may land here.

        Headers and the empty-state line are not selectable: there is nothing
        to do on them, and a cursor that stopped on them would make every
        section boundary cost an extra keypress to cross.

        Suggestion rows are not selectable either: the cursor stays on the
        edited setting row while the dropdown is open, and the highlighted
        suggestion is tracked by `_suggest_index` rather than by `_selected`.
        The two are kept apart for the reason the enum expansion keeps the
        stored-choice cursor apart from the setting row — a dropdown is browsed
        by a highlight that must survive the buffer being re-filtered under it,
        which a `_selected` index into a rebuilt row list does not.
        """
        return self.kind not in ("header", "empty", "suggest", "note")

    @property
    def identity(self) -> tuple[str, str, int]:
        """What this row IS, independent of where it currently sits.

        Movement needs this because a commit can rebuild the row list under the
        mover: committing a new chain inserts its chain row, its hops and an
        ``+ add a hop`` row ABOVE the cursor, so an index resolved before the
        commit points somewhere else after it, and the user who pressed ``down``
        lands back where they started (review round 2, U13). An identity
        survives the rebuild where an index does not.

        Deliberately NOT the ``hop`` text: a hop row's identity is its position
        in its chain, and the text is what an edit changes.
        """
        key = self.setting.key if self.setting is not None else ""
        choice = str(getattr(self.choice, "value", "")) if self.choice is not None else ""
        return (self.kind, f"{key}|{self.chain or ''}|{choice}", self.hop_index)


#: The two members a BOOL row expands into, in the order they are offered.
#: `on` first so the list reads the way the value column does, and so the
#: cursor's resting position on a defaulted flag is the top row.
def _bool_sources() -> dict[bool, str]:
    """Provenance of the two BOOL labels, so an English fallback stays raw.

    ``tui.small`` may have no ``ur`` catalogue in a given wave; its labels are
    then English source and must not acquire RLI under an Urdu preference
    (review M-2). Resolved beside the labels, from the same messages.
    """
    return {
        True: _record_t(_x.settings_view_bool_on()).source_locale or "en",
        False: _record_t(_x.settings_view_bool_off()).source_locale or "en",
    }


def _bool_choices() -> tuple[settings_io.Choice, ...]:
    """The two members a BOOL row expands into, built from the live locale.

    A builder rather than a bare tuple so :func:`_reload_copy` can re-run the
    SAME expression the import-time binding uses: two spellings of one list
    could drift, and this module is now an activated file where drift is a
    finding rather than a nuisance.
    """
    return (
        # Keep registry-shaped values RAW. The expanded row projects them once,
        # at its final paint boundary, exactly like every other choice label.
        settings_io.Choice(value=True, label=_raw_t(_x.settings_view_bool_on())),
        settings_io.Choice(value=False, label=_raw_t(_x.settings_view_bool_off())),
    )


def _note_rows(text: str, width: int) -> list["_Row"]:
    """One capability note as unselectable rows, wrapped to ``width``.

    A list row is one painted line (``_index_at`` maps a click's y to
    ``_rows[y]``), so a sentence that does not fit cannot become a taller
    row. It becomes SEVERAL rows instead, which keeps the contract one-to-one
    without ellipsising the caveat away.
    """
    return [_Row(kind="note", text=line) for line in wrap_cells(text, max(1, width - _NOTE_INDENT))]


def _description_needs_its_own_rows(
    setting: settings_io.Setting, choice: settings_io.Choice
) -> bool:
    """Whether a choice's description is painted as note rows rather than inline.

    A description that does not fit its row is ellipsised, which is exactly how
    the language row dropped "Terminal: best ef…" — the caveat, painted as the
    cut. Both callers here need the whole sentence: the tool-approval mode's
    auto gloss is 73 cells against a 55-cell slot at 80 columns, and the part
    that would be cut is the EXEMPTION (which gates still ask a person).
    """
    if not getattr(choice, "description", ""):
        return False
    if setting.key == "language":
        return True
    return setting.key == "tool_approval_mode" and choice.value == "auto"


_BOOL_CHOICES: tuple[settings_io.Choice, ...] = _bool_choices()
_BOOL_SOURCES: dict[bool, str] = _bool_sources()


def _reload_copy() -> None:
    """Re-materialise this module's import-time copy after a locale move.

    ``local_operator.i18n.text`` runs registered re-materialisers when the
    process's ACTIVE language changes (``/language``, the config watcher,
    boot). Only CONSTANTS need an entry: everything this module resolves per
    paint reads the active locale at each call and follows on its own.

    Without this the two BOOL labels would keep the language in force at
    import — the exact failure ``register_refresh`` exists to prevent
    (docs/I18N.md, "Resolve at render time"), and the one QA round 1 (Q1)
    reproduced with a fixture catalogue before this was added.
    """
    global _BOOL_CHOICES, _BOOL_SOURCES
    _BOOL_CHOICES = _bool_choices()
    _BOOL_SOURCES = _bool_sources()


register_refresh(_reload_copy)


def _choices_for(setting: Setting) -> tuple[settings_io.Choice, ...]:
    """The value space ``setting`` expands into — for ENUM *and* BOOL.

    A bool's two members are SYNTHESISED rather than declared on each of the
    fifteen bool settings in the registry: the value space of a boolean is a
    property of the type, and fifteen hand-written copies of ``on``/``off``
    would be fifteen chances to drift. Keeping it here rather than in
    ``settings_io`` also keeps the presentational vocabulary (``on``/``off``,
    matching :func:`_render_value`) out of the module the CLI imports.

    Bools expand at all because of #440: ``enter`` used to toggle and store on
    one keystroke, which is the gesture a user presses to find out WHAT a row
    does — on an enum they got a list, on a bool their approval mode changed.
    The expansion also carries information the collapsed row does not: which
    value ships as the default. `space` remains the in-place accelerator for a
    user who already knows the row (spec §2.5).

    ``resolved_choices`` for everything else, never ``choices``: a
    registry-sourced enum (``tui.theme``) declares no static members and would
    expand into an empty group.
    """
    if setting.kind is Kind.BOOL:
        # A bool that DECLARES its two members carries a description per
        # side ("apply the limits below…" / "never remove…") that the bare
        # on/off cannot; those strings were dead text on this page until
        # design round 1 (D2) noticed the cleanup master leaned on them.
        # Undeclared bools keep the synthesised pair.
        declared = setting.choices
        if len(declared) == 2 and {c.value for c in declared} == {True, False}:
            ordered = sorted(declared, key=lambda c: not bool(c.value))
            # Live localized labels, not `_render_value`'s English "on"/"off"
            # and not the declared choice's own label either: `settings_io`'s
            # `_bool_choices()` resolved its labels ONCE at import, so reusing
            # them would still read English after a locale switch (QA round 2,
            # Q-4). `_BOOL_CHOICES` is rebuilt per locale; only the declared
            # descriptions are kept.
            labels = {bool(choice.value): choice.label for choice in _BOOL_CHOICES}
            return tuple(
                settings_io.Choice(
                    value=c.value,
                    label=labels[bool(c.value)],
                    description=c.description,
                )
                for c in ordered
            )
        return _BOOL_CHOICES
    return setting.resolved_choices


def _suggestion_detail(row: ModelRow, *, label: str, room: int) -> str:
    """The dim right-hand note for a model suggestion — the price, and its window.

    Kept terse and display-only (never parsed back): it answers "roughly what does
    it cost", which is the price `/model`'s own row carries. Reuses
    `model_picker.format_price_pair` so a price reads identically on both surfaces
    — INCLUDING the time-of-use window: a tariffed row's numbers here are the
    rates in force, and its tag names the window, for the same reason the
    picker's are (one renderer, so the two cannot disagree about what a model
    costs right now).

    ``label`` and ``room`` are what keep the note HONEST AT ITS WIDTH (design
    round 1, D2/D3), because the row is composed whole and then clipped with an
    ellipsis by the list painter:

    * the provider is dropped when ``label`` already leads with it. Here the
      label IS the `provider/id` selector, so `deepseek/deepseek-v4-flash  deepseek
      · $0.15/0.6 off-peak` printed the provider twice and spent 11 cells on the
      very line that had started to overrun. The docstring's old justification —
      two rows can share a model id across a direct provider and an aggregator —
      is satisfied by the label itself, which is the selector.
    * the window word is chosen to FIT rather than left to be cut. Clipping
      painted `$0.15/0.6 off-…` and `$0.66/1.98 off-p…` — and only in the
      off-peak state, i.e. exactly where the price differs from the listing, so
      the one number the user must not misread lost the word that qualifies it.
      The ladder is full word, then the schedule's short form, then no word at
      all; a partially painted word is never an option, and neither is inventing
      room the caller does not have.
    """
    from local_operator.tui.widgets.model_picker import format_price_pair

    def _note(price: str) -> str:
        parts = [] if label.startswith(f"{row.provider}/") else [row.provider]
        if price:
            parts.append(price)
        return " · ".join(parts)

    # The price WITHOUT the window word is the floor below which this note has
    # nothing left to choose: if it does not fit either, the painter's own
    # ellipsis is the pre-existing answer for a row this wide.
    ladder = [
        format_price_pair(
            row.input_price, row.output_price, routed=row.routed, tariff=row.time_of_use
        ),
        format_price_pair(
            row.input_price,
            row.output_price,
            routed=row.routed,
            tariff=row.time_of_use,
            short_window=True,
        ),
    ]
    for price in ladder:
        note = _note(price)
        if cell_len(note) <= room:
            return note
    # The floor: the price WITHOUT the word, still the rate in force — the word is
    # what this note gives up when it cannot afford it, never the discount.
    return _note(
        format_price_pair(
            row.input_price,
            row.output_price,
            routed=row.routed,
            tariff=row.time_of_use,
            window=False,
        )
    )


def _value_tail(text: str, cells: int) -> str:
    """The END of ``text`` in ``cells`` cells: the mirror of `truncate_cells`.

    The value column above the rejection line paints the TAIL of the command —
    a real edit leaves the caret at the end — so the tail is the part a user can
    match against the value they can still see while the editor is open, and
    keeping the head instead would name a directory they cannot check.

    Slices through ``rich.cells.cell_len`` rather than ``len``, the same one
    width model `truncate_cells` uses, so a wide glyph in a path cannot overflow
    the budget it was measured against. The caller owns the mark: rung 2 needs
    the `…` OUTSIDE this width so it can be counted separately from the value's
    own 18 cells.
    """
    if cell_len(text) <= cells:
        return text
    kept: list[str] = []
    spent = 0
    for char in reversed(text):
        size = cell_len(char)
        if spent + size > cells:
            break
        kept.append(char)
        spent += size
    return "".join(reversed(kept))


def _choice_label(setting: Setting, choice: settings_io.Choice, *, raw: bool = False) -> str:
    """Share the picker's human label without changing the value edited or saved.

    Registry labels retain their message: resolve that message at paint time so
    a live locale change and an English fallback carry their actual provenance.
    Nested default sentences need unprojected text; projecting both the label
    and its enclosing sentence would introduce nested bidi isolates in Urdu.
    Native language names and unkeyed technical choices keep their own spelling.
    """
    if setting.key == "language":
        label = str(choice.label)
        return label if raw else technical_display(label).plain
    message = getattr(choice.label, "message", None)
    if isinstance(message, Msg):
        # Reuse the wire renderer's root-aware cached namespace discovery, but
        # the TUI's cached resolver for repaint: render_record/message_display
        # would reread the catalogue for every visible choice on every frame.
        namespace = _namespace_for(str(catalogues.catalogue_root()), message.code)
        if namespace is not None:
            record = tr_record(namespace)(message)
            return record.text if raw else _paint(record.text, source_locale=record.source_locale)
    label = str(choice.label)
    if raw:
        return label
    return _paint(
        label,
        source_locale=_BOOL_SOURCES[bool(choice.value)] if setting.kind is Kind.BOOL else "en",
    )


def _render_value(value: Any, *, setting: Setting | None = None, raw: bool = False) -> str:
    """One vocabulary for every displayed value.

    Booleans read as ``on``/``off`` rather than ``True``/``False`` because that
    is the word the choices use and the word ``config edit`` accepts; ``None``
    reads as ``auto`` because that is what absence MEANS for the one tri-state
    here (``display.nerd_icons``), not as an empty cell that would look broken.
    """
    # The words come from the catalogue at call time (this runs per paint, so a
    # live language change repaints them). `on`/`off` reuse the SAME keys the
    # bool expansion's choices use, so the collapsed value and the expanded
    # choice can never disagree. `raw=True` returns plain text for a caller
    # that substitutes the word into another catalogued sentence; the default
    # is display-projected, for a value painted on its own.
    # Only ENUM has a setting-specific human vocabulary. Resolve just the
    # matching member (including tri-state None/bools), never translate wire
    # tokens globally or feed human labels back into the editor/persistence.
    if setting is not None and setting.kind is Kind.ENUM:
        for choice in setting.resolved_choices:
            if type(choice.value) is type(value) and choice.value == value:
                return _choice_label(setting, choice, raw=raw)
    small = _raw_t if raw else _t
    chrome = _raw_chrome if raw else _t_chrome
    if value is None:
        return chrome(_svc.value_auto())
    if isinstance(value, bool):
        return small(_x.settings_view_bool_on() if value else _x.settings_view_bool_off())
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value) or "—"
    if isinstance(value, Mapping):
        return chrome(_svc.value_chains(count=len(value), shown=str(len(value))))
    text = str(value)
    return text if text else "—"


def _edit_seed(value: Any) -> str:
    """What an editor opens with for a STORED value — the other vocabulary.

    Deliberately NOT :func:`_render_value`. That function answers "what does
    this row read as", and its answers include ``—`` for absent and ``auto``
    for ``None``; both are glyphs for the ABSENCE of a value, and neither is
    something a user could have typed or that the coercers would accept back.
    Feeding them into an editable buffer is what let the placeholder be
    committed as a real value (UX round 1, U1), so the two vocabularies are
    kept apart here rather than sharing one function with a flag: a display
    string and an editable string are different questions about the same value.

    Booleans are absent on purpose — a BOOL row toggles and never opens an
    editor, so there is no ``on``/``off`` case to round-trip.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value)


def _home_relative(path: str) -> str:
    """``~/...`` for a path under the user's home; unchanged otherwise."""
    from pathlib import Path

    try:
        return "~/" + str(Path(path).relative_to(Path.home()))
    except Exception:
        return path


#: Exported so the app can type its handler without importing the module twice.
SettingsCallback = Callable[[str, Any], None]
