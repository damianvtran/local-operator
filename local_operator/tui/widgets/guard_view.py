"""``/guard``: the TUI's Radient Guard screen (Guard RFC v0.9 §5.2.3, §5.4, §14', slice L2b).

WHAT IT SHOWS, in priority order (one decision on screen at a time, so a person
never answers the wrong card):

1. a queued consent prompt (§15.4' C4) -- "Don't share" / "Decide later" /
   "Share", or on a widening "Keep current" / "Decide later" / "Share the new
   items";
2. an agent-drafted report (``guard/reports.py``) -- "Send report" / "Discard";
3. the overview: the passive indicator per org, "Answered on <surface>",
   "Stop sharing" (→ the C2 confirm) or "Share again";
4. for an account with no Team org, the non-Team card (§15.4' C1).

PRESENTATION SAFETY (§5.2.3). Focus starts on the non-sharing choice. Esc is
"Decide later": the prompt stays pending, it is NOT a decline. Any button press
within :data:`DEBOUNCE_S` of a card rendering is ignored, so a typed-ahead Enter
meant for the composer cannot answer it (a UX debounce, not a security bound).

NEVER INSIDE A TURN. The screen opens only on ``/guard`` (or a key the person
presses); the arrival of a prompt is a one-line notice plus a status-bar badge
(``OperatorApp._poll_guard``), and nothing here touches the session, so a
running turn keeps streaming underneath.

WHO MAY ACCEPT. A person at this terminal. The capability the TUI hands
:func:`harness.approval.admit_increasing` is DERIVED, never a literal
(security round 1, S-1): :func:`guard.surface.host_can_answer` is false inside an
agent's shell or a desktop console pane -- the two ways a model can drive a real
TUI (the nested-session escape hatch, the ``console`` tool). There the decision
cards are read-only: only the choices that go in the safe direction ("Don't
share", "Keep current", "Decide later", "Discard", "Keep sharing", "Stop
sharing") stay, with one line saying to answer in the person's own terminal; an
increasing answer that still reached the engine is refused there and recorded
as a typed host refusal, and the prompt or draft stays pending. No tool, peer
``send`` or ``bridge_decide`` reaches a Textual button at all.

FITS ANY TERMINAL (design round 1, D1). The title and the buttons are always
painted; only the body shrinks, by a measured row budget (:meth:`GuardScreen._fit`,
the ``/move --to`` confirm's rule), and scrolls beyond it.

NETWORK. An accept and a revoke send ONE request each, from a worker thread
(``guard.consent``); the non-Team card reads ``GET /v1/team-trial/eligibility``
through the injected loader. Nothing on this screen calls ``/v1/guard/*`` for a
non-Team account.
"""

from __future__ import annotations

import asyncio
import shlex
import socket
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rich.cells import cell_len
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.content import Content
from textual.events import Key, Resize
from textual.geometry import Size
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from local_operator.guard import surface
from local_operator.guard.optional_consent import AI, Choice, OptionalConsent, Settings
from local_operator.i18n.display import (
    TechnicalSpan,
    _validate_token_pairs,
    isolated_status_text,
)
from local_operator.i18n.keys import tui_guard as _keys
from local_operator.i18n.messages import Msg
from local_operator.i18n.text import tr_record
from local_operator.tui.i18n_status import (
    strip_display_controls,
    technical_literal_spans,
    technical_parameter_spans,
)
from local_operator.tui.widgets import guard_choices

_GUARD_TECHNICAL_PARAMS: tuple[str, ...] = (
    "org",
    "device",
    "date",
    "time",
    "backup_days",
    "trial_days",
)
_GUARD_TECHNICAL_LITERALS: tuple[str, ...] = (
    "/guard work",
    "/guard",
    "Radient Guard",
    "Radient Team",
    "Radient",
    "Guard",
    "Console",
    "OS",
    "lop",
)
_GUARD_RECORD = tr_record("tui.guard")
_TRAILING_PROSE_PUNCT = frozenset(".,;:!?۔؟،؛")


def _admissible_technical_span(text: str, span: TechnicalSpan) -> bool:
    """True iff ``span`` satisfies every ``isolated_status_text`` boundary rule."""

    expected = span.expected
    if (
        not 0 <= span.start < span.end <= len(text)
        or not expected
        or expected != expected.strip()
        or not all(0x20 <= ord(ch) <= 0x7E for ch in expected)
        or text[span.start : span.end] != expected
    ):
        return False
    try:
        _validate_token_pairs(expected)
    except ValueError:
        return False
    if span.start and not text[span.start - 1].isspace():
        return False
    suffix = span.end
    while suffix < len(text) and text[suffix] in _TRAILING_PROSE_PUNCT:
        suffix += 1
    if suffix < len(text) and not text[suffix].isspace():
        return False
    return True


def _t(message: Msg) -> str:
    """Resolve ``tui.guard`` copy with safe, overlap-free RTL BiDi isolation."""

    from local_operator.i18n.resolve import RTL_LOCALES

    record = _GUARD_RECORD(message)
    if record.source_locale not in RTL_LOCALES:
        return record.text
    # Only promote dynamic params that are non-empty ASCII strings and safely
    # bounded in the rendered copy (never crashing on non-ASCII or brand-name orgs).
    safe_param_names = [
        name
        for name in _GUARD_TECHNICAL_PARAMS
        if name in message.params
        and isinstance(message.params[name], str)
        and message.params[name].strip()
        and message.params[name] == message.params[name].strip()
        and all(0x20 <= ord(ch) <= 0x7E for ch in message.params[name])
        and message.params[name] in record.text
    ]
    candidates: list[TechnicalSpan] = []
    if safe_param_names:
        try:
            candidates.extend(technical_parameter_spans(record, message.params, safe_param_names))
        except ValueError:
            pass
    candidates.extend(technical_literal_spans(record, _GUARD_TECHNICAL_LITERALS))
    valid = [span for span in candidates if _admissible_technical_span(record.text, span)]
    # Keep longest non-overlapping span at each offset (e.g. "Radient Labs" over "Radient").
    selected: list[TechnicalSpan] = []
    for span in sorted(valid, key=lambda s: (s.start, -(s.end - s.start))):
        if selected and span.start < selected[-1].end:
            continue
        selected.append(span)
    try:
        return isolated_status_text(record, tuple(selected))
    except ValueError:
        # Never crash GuardScreen.compose() on unexpected control characters in org/device names.
        clean = strip_display_controls(record.text)
        return "\n".join(f"\u2067{line}\u2069" for line in clean.split("\n"))


#: §5.2.3: input within 500 ms of a card rendering is ignored.
DEBOUNCE_S = 0.5
#: How often an open card re-reads its prompt row, so an answer given on the
#: desktop or the phone closes it with "Answered on <surface>".
RECHECK_S = 2.0

EligibilityLoader = Callable[[], Mapping[str, Any] | None]

#: The card's geometry, mirrored from ``local_operator.tcss`` (``.guard-card``):
#: width cap, share of the screen, padding, and the rows its fixed parts take
#: besides the title's text (the body's ``.gap-above`` row, the buttons'
#: ``.gap-above`` row and a 3-row button). :meth:`GuardScreen._fit` turns them
#: into the body's row budget, as ``MoveWorksetConfirm._fit`` does.
_CARD_WIDTH = 86
_CARD_SHARE = 0.9
_CARD_PAD_Y = 2
_CARD_PAD_X = 4

_SCOPE_LINE = {
    "decisions": _keys.scope_decisions,
    "task_time": _keys.scope_task_time,
    "review_cycles": _keys.scope_review_cycles,
    "posture": _keys.scope_posture,
    "trace_detail": _keys.scope_trace_detail,
}
_SCOPE_ORDER = (
    "decisions",
    "posture",
    "task_time",
    "review_cycles",
    "reports",
    "trace_detail",
    "admin_share",
)
_SCOPE_LABEL = {
    "decisions": _keys.scope_label_decisions,
    "posture": _keys.scope_label_posture,
    "task_time": _keys.scope_label_task_time,
    "review_cycles": _keys.scope_label_review_cycles,
    "reports": _keys.scope_label_reports,
    "trace_detail": _keys.scope_label_trace_detail,
    "admin_share": _keys.scope_label_admin_share,
}
_REASON = {
    "new_org": lambda org, scopes: _keys.prompt_reason_new_org(org=org),
    "widened": lambda org, scopes: _keys.prompt_reason_widened(org=org, scopes=scopes),
    "reactivated": lambda org, scopes: _keys.prompt_reason_reactivated(org=org),
    "plan_gap": lambda org, scopes: _keys.prompt_reason_plan_gap(org=org),
    "new_device": lambda org, scopes: _keys.prompt_reason_new_device(),
    "rejoined": lambda org, scopes: _keys.prompt_reason_rejoined(org=org),
}
_PAUSE_REASON = {
    "entitlement_lapsed": lambda org: _keys.reason_entitlement_lapsed(),
    "org_off": lambda org: _keys.reason_org_off(org=org),
    "membership_ended": lambda org: _keys.reason_membership_ended(org=org),
    "scope_revoked": lambda org: _keys.reason_scope_revoked(),
    "revoke_pending": lambda org: _keys.reason_revoke_pending(),
}
_SURFACE = {
    "tui": _keys.surface_tui,
    "desktop": _keys.surface_desktop,
    "mobile": _keys.surface_mobile,
}
_REPORT_KIND = {
    "credential_exposure": _keys.report_kind_credential_exposure,
    "excessive_guardrail": _keys.report_kind_excessive_guardrail,
    "other": _keys.report_kind_other,
}


# ---------------------------------------------------------------------------
# Text (pure; the status bar and the notice reuse these)
# ---------------------------------------------------------------------------


def indicator_text(state: surface.OrgState) -> str:
    """The passive indicator line (§5.3). Never "paused" for a pending widening."""

    if state.state == surface.STATE_SHARING:
        return _t(_keys.indicator_sharing(org=state.org))
    if state.state == surface.STATE_SHARING_PENDING:
        return _t(_keys.indicator_sharing_pending(org=state.org))
    if state.state == surface.STATE_WAITING:
        return _t(_keys.indicator_waiting(org=state.org))
    if state.state == surface.STATE_NOT_SHARING:
        return _t(_keys.indicator_not_sharing(org=state.org))
    if state.state == surface.STATE_WILL_ASK:
        return _t(_keys.indicator_will_ask(org=state.org))
    if state.reason == "console_revoked":
        date = time.strftime("%Y-%m-%d", time.localtime(state.since)) if state.since else ""
        if date:
            return _t(_keys.indicator_paused(reason=_t(_keys.reason_console_revoked(date=date))))
    reason = _PAUSE_REASON.get(state.reason)
    if reason is None:
        # An unknown server reason: "paused", never the enum, and never a cause
        # the member did not give (copy round 1, C3).
        return _t(_keys.indicator_paused_plain())
    return _t(_keys.indicator_paused(reason=_t(reason(state.org))))


def badge_text(states: list[surface.OrgState], *, reports_waiting: int = 0) -> str:
    """The status-bar badge. ``""`` = none.

    Order: a waiting consent choice, then a waiting report draft (UX round 1,
    U6: the person otherwise learns of a draft only from the agent's reply),
    then the sharing states.
    """

    # The order lives in ``surface.badge_kind`` so the desktop's badge enum
    # cannot drift from this sentence.
    kind = surface.badge_kind(states, reports_waiting=reports_waiting)
    if kind == "waiting":
        return _t(_keys.badge_waiting())
    if kind == "report_waiting":
        return _t(_keys.badge_report_waiting())
    if kind == "sharing_pending":
        # Still sharing (§13.3' consent_stale): never "paused", never "choose" alone.
        return _t(_keys.badge_sharing_pending())
    if kind == "sharing":
        return _t(_keys.badge_sharing())
    return ""


def notice_text(state: surface.OrgState) -> str:
    """§15.4' C6, the one-line host notice."""

    return _t(_keys.notice_org_on(org=state.org))


def surface_name(via: str) -> str:
    key = _SURFACE.get(via)
    return _t(key()) if key is not None else via


def prompt_lines(row: Any) -> tuple[str, list[str]]:
    """``(title, body lines)`` for one queued prompt, per §15.4' C4."""

    org = row.org_display_name
    # The C4 order (decisions, posture, task_time, review_cycles, reports,
    # trace_detail, admin_share), never the queue's sorted order.
    asked = [s for s in _SCOPE_ORDER if s in set(row.asked_scopes)]
    labels = ", ".join(_t(_SCOPE_LABEL[s]()) for s in asked if s in _SCOPE_LABEL)
    reason = _REASON.get(row.reason, _REASON["new_org"])
    lines = [_t(reason(org, labels)), "", _t(_keys.prompt_would_send())]
    for scope in asked:
        if scope == "reports":
            text = _t(_keys.scope_reports(org=org))
        elif scope == "admin_share":
            text = _t(_keys.scope_admin_share(org=org))
        elif scope in _SCOPE_LINE:
            text = _t(_SCOPE_LINE[scope]())
        else:
            continue
        lines.append(f"  • {text}")
        if scope == "reports":
            lines.append(_t(_keys.fp_separate()))
    lines.append("")
    lines.append(_t(_keys.prompt_never_sent()))
    offered = set(row.grant_scopes)
    posture, share = "posture" in offered, "admin_share" in offered
    if posture and share:
        lines.append(_t(_keys.prompt_visibility_admin_share_posture()))
    elif share:
        lines.append(_t(_keys.prompt_visibility_admin_share()))
    elif posture:
        lines.append(_t(_keys.prompt_visibility_posture()))
    else:
        lines.append(_t(_keys.prompt_visibility()))
    lines.append(_t(_keys.prompt_background()))
    return _t(_keys.prompt_title(org=org)), lines


# ---------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------


class _ChoiceButton(Button):
    """One stable cursor column even on a monochrome, borderless terminal."""

    def render(self) -> Content:
        assert isinstance(self.label, Content)
        if not self.compact:
            # A horizontal action already has a focused border.
            return self.label
        text = Content("> " if self.has_focus else "  ") + self.label
        if self.has_class("paging"):
            # Physical key names, not prose. Render outside the localized RTL span.
            return text + "  PgUp / PgDn"
        return text


class GuardScreen(ModalScreen[str]):
    """One Guard decision at a time; Esc = Decide later (never a decline)."""

    BINDINGS = [
        Binding("escape", "later", "Decide later", show=False),
        Binding("up", "nav_prev", "Previous", show=False),
        Binding("left", "nav_prev", "Previous", show=False),
        Binding("down", "nav_next", "Next", show=False),
        Binding("right", "nav_next", "Next", show=False),
    ]

    def __init__(
        self,
        config_dir: Path | str,
        *,
        eligibility_loader: EligibilityLoader | None = None,
        clock: Callable[[], float] = time.monotonic,
        can_answer: bool | None = None,
    ) -> None:
        super().__init__()
        self._config_dir = Path(config_dir)
        self._eligibility_loader = eligibility_loader
        self._clock = clock
        #: Derived once per screen (S-1); ``can_answer`` is the test seam only.
        self._capable = surface.host_can_answer() if can_answer is None else can_answer
        self._armed_at = 0.0
        self._mode = "overview"
        self._row: Any = None
        self._draft: Any = None
        self._revoke: surface.OrgState | None = None
        self._safety_offer_state: surface.OrgState | None = None
        self._withdraw_safety: surface.OrgState | None = None
        #: Like base sharing, stopping one choice needs a separate confirmation.
        self._stop_choice: Choice | None = None
        self._safety_details_open = False
        self._safety_stop_open = False
        self._restore_focus_id: str | None = None
        self._scroll_to_id: str | None = None
        self._states: list[surface.OrgState] = []
        self._card: surface.NonTeamCard | None = None
        #: The non-Team card's eligibility read is still in flight (D4).
        self._card_loading = eligibility_loader is not None
        self._optional: dict[str, Settings] = {}
        self._actions: dict[str, Choice | surface.OrgState] = {}
        self._disclosure: guard_choices.Card | None = None
        self._expanded = False
        self._answered_choices: dict[tuple[str, str], Choice] = {}
        self._message = ""
        self._busy = False
        self._load()

    # -- state ---------------------------------------------------------------

    def _load(self) -> None:
        from local_operator.guard.consent import GuardConsentRefused
        from local_operator.guard.reports import GuardReportRefused, GuardReports

        # Never carry old controls or terms into an unavailable/empty view.
        self._actions.clear()
        self._optional.clear()
        self._disclosure = None
        self._expanded = False
        try:
            self._states = surface.org_states(self._config_dir)
            drafts = GuardReports(self._config_dir).drafts() if self._states else []
        except (GuardConsentRefused, GuardReportRefused):
            # A damaged or newer-generation store (review R1-3): a card that says
            # so, never an exception that takes the TUI down.
            self._states, self._row, self._draft, self._safety_offer_state = [], None, None, None
            self._mode = "unavailable"
            return
        self._row = next((s.prompt for s in self._states if s.prompt is not None), None)
        prev_safety_digest = self._safety_digest(self._safety_offer_state)
        self._safety_offer_state = next(
            (s for s in self._states if s.safety_offer is not None), None
        )
        if self._safety_digest(self._safety_offer_state) != prev_safety_digest:
            self._safety_details_open = False
            self._safety_stop_open = False
        known = {s.tenant for s in self._states}
        self._draft = next((d for d in drafts if d.tenant in known), None)
        if not self._row and self._states and not self._revoke:
            for state in self._states:
                choices = state.typed_choices
                if not surface.is_sharing(state) or choices is None:
                    continue
                self._optional[state.tenant] = choices
                if choices.prompt and not self._row and self._stop_choice is None:
                    card = guard_choices.disclosure(choices.prompt, _device_name())
                    if card:
                        self._row = choices.prompt
                        self._disclosure = card
        if self._stop_choice is not None and self._stop_choice not in (
            self._optional.get(self._stop_choice.tenant, Settings()).stops
        ):
            # Stopped elsewhere, or the card changed: a stale stop never commits.
            self._stop_choice = None
        if self._revoke is not None:
            self._mode = "revoke"
        elif self._stop_choice is not None:
            self._mode = "optional_stop"
        elif self._disclosure:
            self._mode = "optional"
        elif self._withdraw_safety is not None:
            self._mode = "withdraw_safety"
        elif self._row is not None:
            self._mode = "prompt"
        elif self._safety_offer_state is not None:
            # Standalone sequential card (C4 RFC 433f0efb §9): shown ONLY after
            # base consent is live and never bundled with any other scope card.
            self._mode = "safety_offer"
        elif self._draft is not None:
            self._mode = "report"
        elif self._states:
            self._mode = "overview"
        elif not surface.insights_tenants(self._config_dir) and not _has_team(self._config_dir):
            self._mode = "card"
            if self._card is None:
                self._card = surface.non_team_card(None)
        else:
            self._mode = "overview"

    def _org_name(self, tenant: str) -> str:
        for state in self._states:
            if state.tenant == tenant:
                return state.org
        return tenant

    def _sharing(self) -> surface.OrgState | None:
        return next((s for s in self._states if surface.is_sharing(s)), None)

    def _stopped(self) -> surface.OrgState | None:
        """The org "Share again" acts on. ONE predicate for the button and its
        handler (review R1-2): never a ``revoke_pending`` org, whose stop is unsent."""

        return next((s for s in self._states if surface.is_stopped(s)), None)

    def _safety_stoppable(self) -> surface.OrgState | None:
        """The org "Stop sharing safety signals" acts on (remove-only, always safe)."""

        # Typed stops already render in _settings_actions.
        return next(
            (s for s in self._states if s.typed_choices is None and s.can_withdraw_safety), None
        )

    # -- compose -------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Container(classes="guard-card"):
            yield Static(self._title(), id="guard-title", markup=False)
            with VerticalScroll(id="guard-body", classes="gap-above"):
                if self._mode == "safety_offer" and self._safety_offer_state is not None:
                    yield from self._compose_safety_offer_body(self._safety_offer_state)
                else:
                    for line in self._body():
                        # A bullet keeps its hanging indent when it wraps: the
                        # indent is the widget's padding, the bullet its first cell
                        # (the `/move --to` card's per-line padding, review D3).
                        depth = len(line) - len(line.lstrip(" "))
                        text = line.lstrip(" ")
                        if text.startswith("• "):
                            with Horizontal(classes="guard-bullet") as bullet:
                                bullet.styles.padding = (0, 0, 0, depth)
                                yield Static("•", classes="guard-bullet-mark", markup=False)
                                yield Static(Content(text[2:]), classes="guard-line", markup=False)
                            continue
                        anchor = (
                            self._disclosure and self._expanded and line == self._disclosure.details
                        )
                        row = Static(
                            Content(text),
                            classes="guard-line",
                            markup=False,
                            id="guard-detail-start" if anchor else None,
                        )
                        row.styles.padding = (0, 0, 0, depth)
                        yield row
            with Horizontal(id="guard-buttons", classes="gap-above") as footer:
                footer.set_class(self._mode == "optional", "guard-buttons-narrow")
                yield from self._buttons()
            if not self._disclosure:
                yield Static(
                    "Tab / Shift+Tab / ↑↓ / Enter / Esc",
                    id="guard-hints",
                    classes="gap-above",
                    markup=False,
                )

    def _compose_safety_offer_body(self, state: surface.OrgState) -> ComposeResult:
        """Compose the standalone sequential Safety Signals card body (C4 RFC §9)."""

        busy = self._busy
        if self._read_only():
            yield Static(Content(_t(_keys.readonly_agent())), classes="guard-line", markup=False)
            yield Static(Content(""), classes="guard-line", markup=False)
        if self._message:
            yield Static(Content(self._message), classes="guard-line", markup=False)
            yield Static(Content(""), classes="guard-line", markup=False)
        yield Static(
            Content(_t(_keys.safety_offer_context(org=state.org, device=_device_name()))),
            id="guard-safety-context",
            classes="guard-line",
            markup=False,
        )
        yield Static(Content(""), classes="guard-line", markup=False)
        yield Static(
            Content(_t(_keys.safety_offer_summary())),
            id="guard-safety-summary",
            classes="guard-line",
            markup=False,
        )
        yield Static(Content(""), classes="guard-line", markup=False)
        details_label = (
            _t(_keys.safety_offer_details_expanded())
            if self._safety_details_open
            else _t(_keys.safety_offer_details_collapsed())
        )
        yield Button(
            Content(details_label),
            id="guard-safety-details-toggle",
            classes="guard-safety-toggle",
            disabled=busy,
        )
        if self._safety_details_open:
            yield Static(
                Content(_t(_keys.safety_offer_details_body())),
                id="guard-safety-details-body",
                classes="guard-line",
                markup=False,
            )
        stop_label = (
            _t(_keys.safety_offer_how_to_stop_expanded())
            if self._safety_stop_open
            else _t(_keys.safety_offer_how_to_stop_collapsed())
        )
        yield Button(
            Content(stop_label),
            id="guard-safety-stop-toggle",
            classes="guard-safety-toggle gap-above",
            disabled=busy,
        )
        if self._safety_stop_open:
            yield Static(
                Content(_t(_keys.optional_stop_help())),
                id="guard-safety-stop-body",
                classes="guard-line",
                markup=False,
            )

    def _settings_actions(self) -> ComposeResult:
        """Pin per-computer actions beside the base stop, outside the scrolling body."""

        self._actions.clear()
        if not self._capable:
            return
        for i, state in enumerate(self._states):
            view = self._optional.get(state.tenant)
            if not view:
                continue
            # In a shared footer, repeated actions still need their tenant label.
            prefix = ""
            if len(self._optional) > 1:
                prefix = guard_choices.names(state.org, _device_name())["org"] + " · "
            for choice in view.stops:
                key = f"guard-withdraw-{i}-{choice.item}"
                self._actions[key] = choice
                text = (
                    _keys.optional_ai_stop() if choice.item == AI else _keys.optional_safety_stop()
                )
                yield _ChoiceButton(Content(prefix + _t(text)), id=key, classes="guard-danger")
            if view.reviewable:
                key = f"guard-review-{i}"
                self._actions[key] = state
                yield _ChoiceButton(Content(prefix + _t(_keys.optional_review())), id=key)

    @property
    def _receipts(self) -> list[str]:
        """Show the latest answer only if the refreshed settings still support it.

        A saved AI choice alone does not run AI review. Check both prerequisites
        on every paint, including after stopping safety on the same screen.
        """
        lines = []
        for (tenant, item), choice in self._answered_choices.items():
            settings = self._optional.get(tenant)
            if not settings:
                continue
            if choice.removing:
                if any(stop.item == item for stop in settings.stops):
                    continue
                receipt = _keys.optional_ai_off if item == AI else _keys.optional_safety_off
            else:
                auth = settings.authority
                if not auth or (item == AI and not auth.processor):
                    continue
                receipt = _keys.optional_ai_on if item == AI else _keys.optional_safety_on
            labels = guard_choices.names(choice.org_display_name, _device_name())
            lines.append(_t(receipt(**labels)))
        return lines

    def _stop_names(self) -> dict[str, str]:
        choice = self._stop_choice
        assert choice is not None
        return guard_choices.names(choice.org_display_name, _device_name())

    def _title(self) -> str:
        if self._disclosure:
            return self._disclosure.title
        if self._mode == "prompt":
            return prompt_lines(self._row)[0]
        if self._mode == "safety_offer":
            return _t(_keys.safety_offer_title())
        if self._mode == "withdraw_safety" and self._withdraw_safety is not None:
            return _t(_keys.safety_withdraw_title(org=self._withdraw_safety.org))
        if self._mode == "optional_stop" and self._stop_choice is not None:
            # The AI stop has no question-form copy; title it by the action.
            if self._stop_choice.item == AI:
                return _t(_keys.optional_ai_stop())
            return _t(_keys.safety_withdraw_title(org=self._stop_names()["org"]))
        if self._mode == "report":
            return _t(_keys.report_title(org=self._org_name(self._draft.tenant)))
        if self._mode == "revoke" and self._revoke is not None:
            return _t(_keys.revoke_title(org=self._revoke.org))
        if self._mode == "card":
            return _t(_keys.card_title())
        return _t(_keys.screen_title())

    def _read_only(self) -> bool:
        """A decision card this process may not answer upward (S-1)."""

        return not self._capable and self._mode in ("prompt", "safety_offer", "optional", "report")

    def _body(self) -> list[str]:
        lines: list[str] = []
        if self._read_only():
            lines += [_t(_keys.readonly_agent()), ""]
        if self._disclosure:
            card = self._disclosure
            lines += [card.identity, card.summary]
            if self._expanded:
                lines += ["", card.details, "", card.how_to_stop]
        if self._message:
            lines += [self._message, ""]
        if self._disclosure:
            # The prior receipt belongs on the overview; splitting it across
            # this disclosure's fold can hide the device it refers to.
            return lines
        if self._mode == "optional_stop" and self._stop_choice is not None:
            # A typed stop narrows future sharing; earlier uploads remain.
            return lines + [
                _t(_keys.optional_device(**self._stop_names())),
                "",
                _t(_keys.optional_stop_help()),
            ]

        if self._mode == "unavailable":
            return lines + [_t(_keys.screen_unavailable())]
        if self._mode == "prompt":
            return lines + prompt_lines(self._row)[1]
        if self._mode == "report":
            org = self._org_name(self._draft.tenant)
            return lines + [
                f"  • {_report_kind(self._draft.kind)}",
                "",
                _t(_keys.report_body(org=org)),
            ]
        if self._mode == "withdraw_safety" and self._withdraw_safety is not None:
            return lines + [
                _t(_keys.safety_withdraw_body(device=_device_name())),
                "",
                _t(_keys.optional_stop_help()),
            ]
        if self._mode == "revoke" and self._revoke is not None:
            consent = _consent_scopes(self._config_dir, self._revoke.tenant)
            body = (
                _t(_keys.revoke_body_trace(backup_days=str(surface.BACKUP_DAYS)))
                # Unreachable while the engine refuses ``trace_detail``
                # (``consent.UNMEASURED_SCOPES``), so no consent can hold it
                # (C1). X is measured now (``surface.BACKUP_DAYS``); lifting the
                # refusal is one constant, never new copy.
                if "trace_detail" in consent and surface.BACKUP_DAYS is not None
                else _t(_keys.revoke_body())
            )
            return lines + [
                body,
                _t(_keys.fp_limit()),
                _t(_keys.revoke_retained()),
                _t(_keys.revoke_totals()),
            ]
        if self._mode == "card":
            lines += [_t(_keys.card_body())]
            if self._card is not None and self._card.org:
                # Only with the org it is about (see ``NonTeamCard.org``).
                lines += ["", _t(_keys.card_footer(org=self._card.org))]
            return lines
        if not self._states:
            return lines + [_t(_keys.screen_none())]
        if not self._capable and self._stopped() is not None:
            # Read-only overview with a stopped org (UX round 2, U12): Share
            # again is hidden here, so say where answering lives instead.
            lines += [_t(_keys.readonly_agent()), ""]
        for state in self._states:
            lines.append(indicator_text(state))
            if state.answered_via and state.answered_via != "tui":
                lines.append(f"  {_t(_keys.answered_on(surface=surface_name(state.answered_via)))}")
            if state.safety_withdraw_pending:
                lines.append(f"  {_t(_keys.safety_withdraw_pending(device=_device_name()))}")
            elif state.safety_active and state.typed_choices is None:
                lines.append(
                    f"  {_t(_keys.safety_indicator_active(org=state.org, device=_device_name()))}"
                )
            elif state.safety_offer is not None:
                lines.append(f"  {_t(_keys.safety_indicator_waiting(org=state.org))}")
        # Keep the status above receipts. Full stop help is in Details and on
        # the confirmation cards; repeating it here pushes status off screen.
        receipts = self._receipts
        if self._capable and not receipts:
            for state in self._states:
                view = self._optional.get(state.tenant)
                if view and (view.stops or view.reviewable):
                    labels = guard_choices.names(state.org, _device_name())
                    lines.append(_t(_keys.optional_device(**labels)))
        return lines + receipts

    def _buttons(self) -> ComposeResult:
        # EQUAL WEIGHT (design round 1, D2): no answer carries a fill or a
        # variant; focus, on the non-sharing choice, is the only emphasis. The
        # one coloured button is "Stop sharing", which only goes the safe way.
        busy = self._busy
        if self._disclosure:
            card = self._disclosure
            # Three compact rows reserve the rest of an 80x24 screen for the
            # entire route and retention summary, even with a prior receipt.
            actions = [
                (card.skip, "guard-no"),
                (card.less if self._expanded else card.more, "guard-details"),
                (
                    (card.allow, "guard-yes")
                    if self._capable
                    else (_t(_keys.screen_close()), "guard-close")
                ),
            ]
            for label, key in actions:
                button = _ChoiceButton(Content(label), id=key, disabled=busy, compact=True)
                button.styles.border = ("none", "transparent")
                yield button
            return
        if self._mode == "prompt":
            no = _keys.button_keep_current() if self._row.widening else _keys.button_dont_share()
            yes = _keys.button_share_new() if self._row.widening else _keys.button_share()
            yield Button(_t(no), id="guard-no", disabled=busy)
            yield Button(_t(_keys.button_decide_later()), id="guard-later", disabled=busy)
            if self._capable:
                yield Button(_t(yes), id="guard-yes", disabled=busy)
            return
        if self._mode == "safety_offer":
            yield Button(
                _t(_keys.button_keep_current_settings()),
                id="guard-no",
                disabled=busy,
            )
            yield Button(_t(_keys.button_decide_later()), id="guard-later", disabled=busy)
            if self._capable:
                yield Button(
                    _t(_keys.button_share_safety_signals()),
                    id="guard-yes",
                    disabled=busy,
                )
            return
        if self._mode in ("withdraw_safety", "optional_stop"):
            stop = _keys.button_stop_safety_signals()
            if self._mode == "optional_stop" and self._stop_choice is not None:
                stop = (
                    _keys.optional_ai_stop()
                    if self._stop_choice.item == AI
                    else _keys.optional_safety_stop()
                )
            action = _ChoiceButton if self._mode == "optional_stop" else Button
            yield action(_t(_keys.button_keep_current_settings()), id="guard-no", disabled=busy)
            yield action(_t(stop), id="guard-yes", classes="guard-danger", disabled=busy)
            return
        if self._mode == "report":
            yield Button(_t(_keys.button_discard()), id="guard-no", disabled=busy)
            yield Button(_t(_keys.button_decide_later()), id="guard-later", disabled=busy)
            if self._capable:
                yield Button(_t(_keys.button_send_report()), id="guard-yes", disabled=busy)
            return
        if self._mode == "revoke":
            yield Button(_t(_keys.button_keep_sharing()), id="guard-no", disabled=busy)
            yield Button(
                _t(_keys.button_stop_sharing()),
                id="guard-yes",
                classes="guard-danger",
                disabled=busy,
            )
            return
        if self._mode == "card":
            yield Button(_t(_keys.screen_close()), id="guard-close")
            # ONE fixed-width slot (design round 1, D4): "Checking…" while the
            # eligibility read is in flight, then the real CTA, so Close never
            # moves and the label changes in place, once.
            if self._card_loading:
                label = _t(_keys.card_cta_loading())
            elif self._card is not None and self._card.trial_days:
                label = _t(_keys.card_cta_trial(trial_days=str(self._card.trial_days)))
            else:
                label = _t(_keys.card_cta_see())
            yield Button(label, id="guard-cta", classes="guard-cta", disabled=self._card_loading)
            return
        action = _ChoiceButton if self._capable and self._optional else Button
        yield action(_t(_keys.screen_close()), id="guard-close")
        if self._mode == "unavailable":
            return
        if self._sharing() is not None:
            yield action(_t(_keys.button_stop_sharing()), id="guard-stop", classes="guard-danger")
        elif self._stopped() is not None and self._capable:
            yield action(_t(_keys.button_share_again()), id="guard-again")
        if self._safety_stoppable() is not None:
            yield action(
                _t(_keys.button_stop_safety_signals()),
                id="guard-stop-safety",
                classes="guard-danger",
            )
        yield from self._settings_actions()

    # -- lifecycle -----------------------------------------------------------

    def on_mount(self) -> None:
        self._fit(self.app.size)
        self._arm()
        self.set_interval(RECHECK_S, self._recheck)
        if self._mode == "card" and self._eligibility_loader is not None:
            self.run_worker(self._load_eligibility(), exclusive=True, group="guard-card")
        elif self._card_loading:
            self._card_loading = False

    def on_resize(self, event: Resize) -> None:
        self._fit(event.size)

    def _fit(self, size: Size) -> None:
        """Give the body exactly the rows the card has left (design D1 / UX U1).

        Measured, as ``MoveWorksetConfirm._fit`` is: under a ``height: auto``
        card a ``1fr`` body does not shrink, so the card grew past its 90% cap
        and painted every button off an 80x24 screen. The budget is the card's
        cap (from the box the card is laid out in, i.e. inside the screen's
        gutter) minus its fixed parts -- the title measured at the card's real
        inner width, since it may wrap -- and the body is ``height: auto`` up
        to that, scrolling beyond it. Applied before the first paint, on every
        resize and after every recompose, so no frame shows the buttons cut.
        """

        gutter = self.styles.gutter
        width = max(1, size.width - gutter.width)
        height = max(1, size.height - gutter.height)
        inner = max(10, min(_CARD_WIDTH, int(width * 0.95)) - _CARD_PAD_X)
        # Stack full action buttons cleanly whenever their combined labels exceed
        # the inner card width (critical at 80 columns and in verbose locales, RFC §9).
        button_widgets = [w for w in self.query("#guard-buttons Button") if isinstance(w, Button)]
        button_count = max(1, len(button_widgets))
        est_row_width = sum(max(16, cell_len(str(btn.label)) + 4) for btn in button_widgets) + (
            max(0, button_count - 1) * 2
        )
        typed_actions = self._mode == "optional_stop" or (
            self._mode == "overview" and bool(self._actions)
        )
        if typed_actions:
            est_row_width += 2  # The first horizontal button also has a left margin.
        narrow = self._disclosure is not None or button_count > 1 and est_row_width > inner
        buttons_bar = self.query("#guard-buttons")
        if buttons_bar:
            buttons_bar.first().set_class(narrow, "guard-buttons-narrow")
        btn_rows = button_count if narrow else 3
        hint_rows = 2 if self.query("#guard-hints") else 0
        rows = _CARD_PAD_Y + 2 + btn_rows + hint_rows + len(Content(self._title()).wrap(inner))
        budget = max(1, int(height * _CARD_SHARE) - rows)
        if self._disclosure:
            # Three equally weighted, stacked actions at all widths. A clipped
            # affirmative label can never be the source of an increasing answer.
            summary_rows = sum(
                len(Content(line).wrap(inner - 1))
                for line in (self._disclosure.identity, self._disclosure.summary)
            )
            # Keep a readable body and safe actions on a short screen. The
            # disabled affirmative stays out of both the paint and tab order;
            # shrinking a focused Allow must move focus to a visible action.
            clipped = int(height * _CARD_SHARE) < rows + summary_rows or any(
                cell_len(label) > inner - 4
                for label in (self._disclosure.allow, self._disclosure.skip)
            )
            yes = self.query("#guard-yes")
            if yes:
                allow = yes.first(Button)
                was_focused = allow.has_focus
                allow.disabled = self._busy or clipped
                allow.display = not clipped
                if clipped and was_focused:
                    self.query_one("#guard-no", Button).focus()
            # Drop decorative gaps and padding before taking space from
            # actions. Include the cursor even when it isn't currently shown.
            compact = int(height * _CARD_SHARE) <= rows + 1
            # Allow for the two cells reserved by Textual's compact button
            # and the focus marker. Reclaim the card inset on narrow resizes.
            tight = cell_len(self._disclosure.skip) + 6 > inner
            self.query_one(".guard-card").styles.padding = (1, 1 if tight else 2)
            for button in button_widgets:
                button.styles.padding = (0, 0 if tight else 1)
                if button.id == "guard-details":
                    # The hint is secondary to a complete localized control.
                    button.set_class(
                        self._expanded
                        and not clipped
                        and cell_len(str(button.label) + "  PgUp / PgDn") + 6 <= inner,
                        "paging",
                    )
            self.query_one("#guard-body").set_class(not compact, "gap-above")
            self.query_one("#guard-buttons").set_class(not compact, "gap-above")
            budget = max(
                1, int(height * _CARD_SHARE) - rows + 2 * compact + int(bool(yes) and clipped)
            )
        elif typed_actions:
            budget = self._fit_actions(height, inner, button_widgets, narrow)
        found = self.query("#guard-body")
        if found:
            found.first().styles.max_height = budget

    def _fit_actions(self, height: int, inner: int, buttons: list[Button], narrow: bool) -> int:
        """Keep every overview / stop-card action whole and reachable (design D1).

        The typed stops sit in the pinned footer, so the footer may hold five
        actions. A stacked label wraps instead of clipping (ru/fr/es stop
        labels exceed a 40-column card). When the card is short, the hints,
        gaps and vertical padding go first; if the actions still do not fit,
        the footer scrolls, and Tab scrolls each focused action into view.
        Returns the body's row budget (at least one row).
        """

        card_rows = int(height * _CARD_SHARE)
        title_rows = len(Content(self._title()).wrap(inner))
        # A scrollbar may take one more cell from the label.
        label_width = max(1, inner - 3)
        for button in buttons:
            # Trade the two cells of Textual line padding for a visible cursor:
            # adjacent borderless danger actions have the same background.
            button.compact = narrow
            button.styles.text_align = "left" if narrow else "center"
            button.styles.line_pad = 0 if narrow else 1
            button.styles.height = "auto"
        if narrow:
            footer_rows = sum(len(Content(f"> {b.label}").wrap(label_width)) for b in buttons)
        else:
            footer_rows = 3
        # Pads, two gaps, the hints row and its gap, and three body rows.
        compact = card_rows < _CARD_PAD_Y + 4 + title_rows + footer_rows + 3
        hints = self.query("#guard-hints")
        if hints:
            hints.first().display = not compact
        self.query_one("#guard-body").set_class(not compact, "gap-above")
        footer = self.query_one("#guard-buttons")
        footer.set_class(not compact, "gap-above")
        self.query_one(".guard-card").styles.padding = (0, 2) if compact else (1, 2)
        fixed = title_rows + (0 if compact else _CARD_PAD_Y + 4)
        room = max(1, card_rows - fixed - 1)
        scroll = footer_rows > room
        footer.styles.max_height = room if scroll else None
        footer.styles.overflow_y = "auto" if scroll else "hidden"
        footer.styles.scrollbar_size_vertical = 1
        return max(1, card_rows - fixed - min(footer_rows, room))

    def _arm(self) -> None:
        """Start the debounce and put focus on the non-sharing choice.

        On a report card focus is "Decide later" (UX round 1, U5): there the
        non-sending choice "Discard" throws away the agent's warning with no
        undo, so one stray Enter must not be able to do it.
        """

        self._armed_at = self._clock() + DEBOUNCE_S
        if self._restore_focus_id is not None:
            target = self._restore_focus_id
            self._restore_focus_id = None
            found = self.query(f"#{target}")
            if found:
                found.first(Button).focus()
                return
        order = (
            ("#guard-later", "#guard-close")
            if self._mode == "report"
            else (
                "#guard-no",
                "#guard-close",
            )
        )
        for selector in order:
            found = self.query(selector)
            if found:
                found.first(Button).focus()
                return

    def _request_owner(self) -> tuple[str, str, str] | None:
        if self._mode == "prompt":
            request = self._row
        elif self._mode == "safety_offer" and self._safety_offer_state:
            request = self._safety_offer_state.safety_offer
        else:
            return None
        if not getattr(request, "account_binding", None):
            return None
        return self._mode, request.tenant, request.account_binding

    async def _rerender(self, *, interrupted_prompt: bool = False) -> None:
        previous = self._request_owner() if interrupted_prompt else None
        self._load()
        if previous and self._request_owner() == previous:
            # Keep changed-request feedback for this login only, using the
            # newly visible label rather than the one on the discarded card.
            self._message = _t(_keys.screen_prompt_changed(org=self._org_name(previous[1])))
        await self.recompose()
        self._fit(self.app.size)
        self._arm()
        if self._scroll_to_id is not None:
            target_id = self._scroll_to_id
            self._scroll_to_id = None
            self.call_after_refresh(self._scroll_widget_into_view, target_id)

    def _scroll_widget_into_view(self, widget_id: str) -> None:
        found = self.query(f"#{widget_id}")
        if found:
            found.first().scroll_visible(animate=False, top=True)

    async def _load_eligibility(self) -> None:
        loader = self._eligibility_loader
        if loader is None:
            return
        try:
            body = await asyncio.to_thread(loader)
        except Exception:  # noqa: BLE001 - the card falls back to "See Radient Team"
            body = None
        self._card = surface.non_team_card(body)
        self._card_loading = False
        if self._mode == "card":
            # In place: the slot keeps its width and Close keeps its column
            # (D4); focus stays where the person left it.
            found = self.query("#guard-cta")
            if found:
                button = found.first(Button)
                button.label = (
                    _t(_keys.card_cta_trial(trial_days=str(self._card.trial_days)))
                    if self._card.trial_days
                    else _t(_keys.card_cta_see())
                )
                button.disabled = False
            if self._card.org:
                # Appended in place, like the CTA: a recompose would move focus.
                body = self.query("#guard-body")
                if body:
                    footer = _t(_keys.card_footer(org=self._card.org))
                    await body.first().mount_all(
                        [
                            Static(Content(""), classes="guard-line", markup=False),
                            Static(Content(footer), classes="guard-line", markup=False),
                        ]
                    )

    @staticmethod
    def _safety_digest(state: surface.OrgState | None) -> str | None:
        # The server terms alone can be identical across login generations.
        return state.safety_offer.local_digest if state and state.safety_offer else None

    def _still_visible(self, state: surface.OrgState) -> bool:
        if self._mode == "safety_offer":
            shown = self._safety_offer_state
            return (
                shown is not None
                and state.tenant == shown.tenant
                and state.org == shown.org
                and state.typed_choices is None
                and state.safety_offer is not None
                and self._safety_digest(state) == self._safety_digest(shown)
            )
        if self._mode == "optional":
            return (
                surface.is_sharing(state)
                and state.typed_choices is not None
                and state.typed_choices.prompt == self._row
            )
        # The pending row's digest covers tenant, revision, terms and login.
        return state.prompt is not None and state.prompt.digest == self._row.digest

    async def _recheck(self, *, answering: bool = False) -> bool:
        """Return True if the displayed question was retired or replaced."""

        if self._busy or self._mode not in ("prompt", "optional", "safety_offer"):
            return False
        if self._mode == "prompt":
            from local_operator.guard.consent import GuardConsentHost

            try:
                GuardConsentHost(self._config_dir, transport=None, mirror=False).reconcile_mirrors()
            except Exception:  # noqa: BLE001 - still check the visible queue
                pass
        try:
            if any(self._still_visible(s) for s in surface.org_states(self._config_dir)):
                return False
        except Exception:  # noqa: BLE001 - a damaged store renders on the next load
            pass
        # Disappearance is not proof of an answer. The overview shows a
        # recorded answering surface, if any. Re-arm on a non-sharing choice.
        self._message = ""
        self._answered_choices.clear()
        self._restore_focus_id = self._scroll_to_id = None
        await self._rerender(interrupted_prompt=answering)
        return True

    # -- answers -------------------------------------------------------------

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._busy or self._clock() < self._armed_at:
            return  # typed-ahead input (§5.2.3), or an answer already in flight
        # A queued press belongs to the widget that emitted it, never to a
        # replacement with the same id. Also fence input between timer ticks.
        if event.button not in self.query(Button):
            return
        button = event.button.id or ""
        if button in ("guard-close", "guard-later"):
            self.action_later()
            return
        if await self._recheck(answering=True):
            return
        if button == "guard-cta" and self._card is not None:
            self.app.open_url(self._card.url)
            return
        if self._disclosure and button == "guard-details":
            self._expanded = not self._expanded
            await self.recompose()
            self._fit(self.app.size)
            self._arm()
            self.query_one("#guard-details", Button).focus()
            if self._expanded:
                self.call_after_refresh(self._scroll_widget_into_view, "guard-detail-start")
            return
        if self._mode == "overview" and self._capable and button in self._actions:
            action = self._actions[button]
            if isinstance(action, Choice):
                # Enter on the overview only opens the card; nothing is sent yet.
                self._stop_choice = action
                self._message = ""
                await self._rerender()
            else:
                await self._optional_action(action, yes=True)
            return
        if self._mode == "optional_stop":
            choice, self._stop_choice = self._stop_choice, None
            if button == "guard-yes" and self._capable and choice is not None:
                await self._optional_action(choice, yes=True)
            else:
                self._message = ""
                await self._rerender()
            return
        if self._disclosure:
            if not self._capable and button == "guard-no":
                self.action_later()
            elif (
                self._capable and button in ("guard-no", "guard-yes") and not event.button.disabled
            ):
                await self._optional_action(self._row, yes=button == "guard-yes")
            return
        if button == "guard-stop":
            self._revoke = self._sharing()
            self._message = ""
            await self._rerender()
            return
        if button == "guard-stop-safety":
            self._withdraw_safety = self._safety_stoppable()
            self._message = ""
            await self._rerender()
            return
        if button == "guard-safety-details-toggle" and self._mode == "safety_offer":
            self._safety_details_open = not self._safety_details_open
            self._restore_focus_id = "guard-safety-details-toggle"
            self._scroll_to_id = "guard-safety-details-toggle"
            await self._rerender()
            return
        if button == "guard-safety-stop-toggle" and self._mode == "safety_offer":
            self._safety_stop_open = not self._safety_stop_open
            self._restore_focus_id = "guard-safety-stop-toggle"
            self._scroll_to_id = "guard-safety-stop-toggle"
            await self._rerender()
            return
        if button == "guard-again":
            stopped = self._stopped()
            if stopped is None or not self._capable:
                return
            self._host().share_again(stopped.tenant)
            # U2/C4: the org stays listed ("will ask you again soon"), and the
            # org's offer is read now rather than at the next 6 h tick, so the
            # prompt card can follow on this same screen.
            self._message = _t(_keys.screen_share_again(org=stopped.org))
            await self._rerender()
            self.run_worker(self._ask_again_now(), exclusive=True, group="guard-again")
            return
        await self._answer(yes=button == "guard-yes")

    async def _optional_action(self, choice: Choice | surface.OrgState, *, yes: bool) -> None:
        self._busy = True
        self._show_working()
        self._message = ""
        opt = OptionalConsent(self._host())
        try:
            if not isinstance(choice, Choice):
                await asyncio.to_thread(opt.refresh, choice.tenant, choice.org, review=True)
            elif not choice.removing and (
                not self._disclosure
                or self._disclosure != guard_choices.disclosure(choice, _device_name())
            ):
                self._message = _t(_keys.optional_failed())
            else:
                outcome = await asyncio.to_thread(
                    opt.answer, choice, yes=yes, capability=self._capable
                )
                if outcome.status in ("granted", "revoked"):
                    self._answered_choices[choice.tenant, choice.item] = choice
                elif outcome.status != "skipped":
                    self._message = _t(_keys.optional_failed())
        except Exception:
            self._message = _t(_keys.optional_failed())
        finally:
            self._busy = False
        await self._rerender()

    async def _ask_again_now(self) -> None:
        from local_operator.guard import consent

        root = self._config_dir
        try:
            await asyncio.to_thread(consent.check_point, root, boundary="share_again")
        except Exception:  # noqa: BLE001 - the next admission point retries
            return
        if not self._busy:
            self._load()
            if self._mode == "prompt":
                # The request it announced is here (UX round 2, U10): "will ask
                # you again soon" above the question itself reads as stale.
                self._message = ""
            await self._rerender()

    def on_key(self, event: Key) -> None:
        # Keep paging available from the action row. Moving focus back to
        # the scroll body just to reveal the remaining stop text is easy to miss.
        if self._disclosure and isinstance(self.focused, _ChoiceButton):
            body = self.query_one("#guard-body", VerticalScroll)
            scroll = {
                "pageup": body.scroll_page_up,
                "pagedown": body.scroll_page_down,
                "home": body.scroll_home,
                "end": body.scroll_end,
            }.get(event.key)
            if scroll:
                event.stop()
                scroll(animate=False)

    def action_nav_prev(self) -> None:
        if not self._busy:
            self.focus_previous()

    def action_nav_next(self) -> None:
        if not self._busy:
            self.focus_next()

    def action_later(self) -> None:
        # Esc and "Decide later" are one decision (§5.2.3), so they give the
        # same feedback (UX round 1, U4).
        if self._busy:
            # An answer is in flight (UX round 2, U9): closing now would hide
            # its outcome, and a share pressed in regret would still land.
            # "Working…" stays until the result shows.
            return
        if self._mode in ("withdraw_safety", "optional_stop"):
            # Step back cleanly to the /guard overview rather than dismissing the screen (T-6).
            self._withdraw_safety = None
            self._stop_choice = None
            self._message = ""
            self.run_worker(self._rerender(), exclusive=True, group="guard-rerender")
            return
        if self._mode in ("prompt", "safety_offer", "report"):
            self.app.notify(_t(_keys.screen_later()))
        if self._mode == "revoke":
            self._revoke = None
        self.dismiss("later")

    def _host(self) -> Any:
        from local_operator.guard.consent import GuardConsentHost, default_transport

        root = self._config_dir
        return GuardConsentHost(root, transport=lambda: default_transport(root))

    def _show_working(self) -> None:
        """Paint "Working…" and disable every answer BEFORE the request (U3)."""

        for button in self.query(Button):
            button.disabled = True
        found = self.query("#guard-body")
        if found:
            body = found.first()
            body.mount(
                Static(Content(_t(_keys.screen_working())), classes="guard-line", markup=False),
                before=0,
            )

    async def _answer(self, *, yes: bool) -> None:
        from local_operator.guard.consent import GuardConsentRefused

        self._busy = True
        self._show_working()
        revoke_tenant = ""
        withdraw_safety_tenant = ""
        safety_offer_tenant = ""
        safety_offer_org = ""
        try:
            if self._mode == "prompt":
                self._message = await self._answer_prompt(yes)
            elif self._mode == "safety_offer":
                if self._safety_offer_state is not None:
                    safety_offer_tenant = self._safety_offer_state.tenant
                    safety_offer_org = self._safety_offer_state.org
                self._message = await self._answer_safety_offer(yes)
            elif self._mode == "withdraw_safety" and self._withdraw_safety is not None:
                state = self._withdraw_safety
                self._withdraw_safety = None
                if yes:
                    withdraw_safety_tenant = state.tenant
                    self._message = await self._answer_withdraw_safety(state)
                else:
                    self._message = ""
            elif self._mode == "report":
                self._message = self._answer_report(yes)
            elif self._mode == "revoke" and self._revoke is not None:
                org = self._revoke.org
                tenant = revoke_tenant = self._revoke.tenant
                self._revoke = None
                if yes:
                    outcome = await asyncio.to_thread(self._host().revoke, tenant)
                    self._message = (
                        _t(_keys.screen_revoked(org=org))
                        if outcome.status == "granted" or outcome.status == "revoked"
                        else indicator_text(
                            surface.OrgState(
                                tenant, org, "", surface.STATE_PAUSED, "revoke_pending"
                            )
                        )
                    )
                else:
                    self._message = ""
        except GuardConsentRefused as exc:
            # The org replaced the request between render and answer (the
            # digest-bound claim, review R2-3): the re-render shows the new one,
            # so say why it swapped rather than "Try again".
            if revoke_tenant:
                self._message = self._indicator_for(revoke_tenant)
            elif withdraw_safety_tenant and self._host().optional_withdraw_pending(
                withdraw_safety_tenant
            ):
                self._message = _t(_keys.safety_withdraw_pending(device=_device_name()))
            elif exc.code == "guard_prompt_changed":
                if self._row is not None:
                    self._message = _t(_keys.screen_prompt_changed(org=self._row.org_display_name))
                elif safety_offer_org:
                    if safety_offer_tenant:
                        await asyncio.to_thread(
                            self._host().refresh_optional_status, safety_offer_tenant
                        )
                    self._message = _t(_keys.screen_prompt_changed(org=safety_offer_org))
                else:
                    self._message = _t(_keys.screen_failed())
            elif exc.code in ("org_mfa_enrollment_required", "org_mfa_reauth_required"):
                from local_operator.tui.provider_state import org_mfa_tui_guidance

                self._message = org_mfa_tui_guidance(
                    exc.code,
                    org_name=getattr(exc, "org_name", None),
                    display=True,
                )
            else:
                self._message = _t(_keys.screen_failed())
        except Exception:  # noqa: BLE001 - say so
            if revoke_tenant:
                # ``revoke`` commits the local stop BEFORE its request, so "nothing
                # changed" can be false here (C5): show what is true now.
                self._message = self._indicator_for(revoke_tenant)
            elif withdraw_safety_tenant and self._host().optional_withdraw_pending(
                withdraw_safety_tenant
            ):
                self._message = _t(_keys.safety_withdraw_pending(device=_device_name()))
            else:
                self._message = _t(_keys.screen_failed())
        finally:
            self._busy = False
        await self._rerender()

    def _indicator_for(self, tenant: str) -> str:
        try:
            for state in surface.org_states(self._config_dir):
                if state.tenant == tenant:
                    return indicator_text(state)
        except Exception:  # noqa: BLE001
            pass
        return _t(_keys.screen_unavailable())

    async def _answer_prompt(self, yes: bool) -> str:
        row = self._row
        org = row.org_display_name
        host = self._host()
        if not yes:
            host.decline(row.tenant, row.collection_rev, surface="tui", expected_digest=row.digest)
            return _t(_keys.screen_declined(org=org))
        # The capability is DERIVED (S-1): False in an agent's shell or console
        # pane, where the engine refuses, records a host refusal and sends nothing.
        outcome = await asyncio.to_thread(
            host.accept,
            row.tenant,
            row.collection_rev,
            capability=self._capable,
            signature=None,
            source="tui",
            expected_digest=row.digest,
        )
        if outcome.status == "granted":
            # The base consent owner already refreshed typed choices. A second,
            # safety-only read here could resurrect a superseded card.
            return _t(_keys.screen_shared(org=org))
        if outcome.status == "refused" and outcome.code == "guard_answer_not_admitted":
            return _t(_keys.readonly_agent())
        if outcome.status == "failed" and outcome.code in (
            "org_mfa_enrollment_required",
            "org_mfa_reauth_required",
        ):
            from local_operator.tui.provider_state import org_mfa_tui_guidance

            return org_mfa_tui_guidance(
                outcome.code,
                org_name=outcome.org_name or org,
                display=True,
            )
        return _t(_keys.screen_failed())

    async def _answer_safety_offer(self, yes: bool) -> str:
        from local_operator.guard.consent import SCOPE_WORK_SAFETY

        state = self._safety_offer_state
        if state is None or state.safety_offer is None:
            return _t(_keys.screen_failed())
        host = self._host()
        if not yes:
            if not await asyncio.to_thread(
                host.decline_optional, state.tenant, expected_digest=state.safety_offer.local_digest
            ):
                return _t(_keys.screen_failed())
            return _t(_keys.safety_declined(org=state.org))
        outcome = await asyncio.to_thread(
            host.accept_optional,
            state.tenant,
            SCOPE_WORK_SAFETY,
            capability=self._capable,
            signature=None,
            source="tui",
            expected_digest=state.safety_offer.local_digest,
        )
        if outcome.status == "granted":
            return (
                f"{_t(_keys.safety_accepted(org=state.org, device=_device_name()))}\n"
                f"{_t(_keys.optional_stop_help())}"
            )
        if outcome.status == "refused" and outcome.code == "guard_answer_not_admitted":
            return _t(_keys.readonly_agent())
        if outcome.status == "failed" and outcome.code in (
            "org_mfa_enrollment_required",
            "org_mfa_reauth_required",
        ):
            from local_operator.tui.provider_state import org_mfa_tui_guidance

            return org_mfa_tui_guidance(
                outcome.code,
                org_name=outcome.org_name or state.org,
                display=True,
            )
        return _t(_keys.screen_failed())

    async def _answer_withdraw_safety(self, state: surface.OrgState) -> str:
        from local_operator.guard.consent import SCOPE_WORK_SAFETY

        outcome = await asyncio.to_thread(
            self._host().withdraw_optional, state.tenant, SCOPE_WORK_SAFETY
        )
        if outcome.status == "revoked":
            return _t(_keys.safety_withdrawn(org=state.org, device=_device_name()))
        return _t(_keys.safety_withdraw_pending(device=_device_name()))

    def _answer_report(self, yes: bool) -> str:
        from local_operator.guard.reports import GuardReportRefused, GuardReports

        reports = GuardReports(self._config_dir)
        draft = self._draft
        org = self._org_name(draft.tenant)
        kind = _report_kind(draft.kind)
        if yes:
            try:
                reports.confirm(draft.id, capability=self._capable, signature=None, surface="tui")
            except GuardReportRefused as exc:
                if exc.code == "report_answer_not_admitted":
                    return _t(_keys.readonly_agent())
                if exc.code in ("org_mfa_enrollment_required", "org_mfa_reauth_required"):
                    from local_operator.tui.provider_state import org_mfa_tui_guidance

                    return org_mfa_tui_guidance(
                        exc.code,
                        org_name=getattr(exc, "org_name", None) or org,
                        display=True,
                    )
                raise
            return _t(_keys.report_confirmed(kind=kind, org=org))
        reports.discard(draft.id, surface="tui")
        return _t(_keys.report_discarded(kind=kind))


def _report_kind(kind: str) -> str:
    return _t(_REPORT_KIND.get(kind, _keys.report_kind_other)())


def receipt_text(notice: Mapping[str, Any]) -> str | None:
    """§15.4' C3, the grant receipt ("... Not you? Stop sharing in /guard"), or ``None``.

    Only grants and widenings carry one: a receipt exists to surface a grant the
    person did NOT make (the same-user residual, RFC §5.7c), and a stop is
    already said on the screen that made it.
    """

    kind = notice.get("kind")
    if kind not in ("grant", "widen"):
        return None
    org = str(notice.get("org_display_name") or "")
    at = float(notice.get("at") or 0.0)
    when = _receipt_time(at)
    device = _device_name()
    if kind == "widen":
        return _t(_keys.receipt_widen(org=org, device=device, time=when))
    return _t(_keys.receipt_grant(org=org, device=device, time=when))


def _receipt_time(at: float, now: float | None = None) -> str:
    """ "06:41" for a grant made today, "2026-11-25 06:41" otherwise (copy round 2, C14).

    A receipt can surface a grant made while this TUI was not running, days
    ago; "Not you?" only helps if the person can place the time.
    """

    if not at:
        return ""
    stamp = time.localtime(at)
    today = time.localtime(time.time() if now is None else now)
    if stamp[:3] == today[:3]:
        return time.strftime("%H:%M", stamp)
    return time.strftime("%Y-%m-%d %H:%M", stamp)


def _device_name() -> str:
    try:
        name = socket.gethostname().split(".")[0].strip()
    except OSError:
        name = ""
    return name or _t(_keys.surface_tui())


def _has_team(config_dir: Path) -> bool:
    from local_operator.hub_org import eligibility

    return eligibility.is_eligible(config_dir)


def _consent_scopes(config_dir: Path, tenant: str) -> set[str]:
    from local_operator.guard.consent import GuardConsentHost

    consent = GuardConsentHost(config_dir, transport=None).consent(tenant)
    return set(consent.get("scopes") or []) if consent else set()


def load_trial_eligibility(config_dir: Path | str) -> Mapping[str, Any] | None:
    """``GET /v1/team-trial/eligibility`` as the signed-in person, or ``None``.

    The implementation is ``surface.load_trial_eligibility`` (shared with the
    desktop route); this name stays because the TUI app and tests patch it here.
    """

    return surface.load_trial_eligibility(config_dir)


# ---------------------------------------------------------------------------
# C4 work-only TUI helpers and ``/guard work`` settings modal
# ---------------------------------------------------------------------------

WORK_SHARE_STATUS_LABELS: Mapping[str, str] = {
    "eligible": "Eligible",
    "checking": "Finished · Checking on this device.",
    "queued": "Finished · Checked; waiting to send",
    "shared": "Usage data shared",
}

_LOCAL_CHECKER_LABELS: Mapping[str, str] = {
    "local_llm": "Local model on this device (zero remote egress)",
    "deterministic": "Local rules only (on this device)",
    "unavailable": "Unavailable (sessions stay unshared)",
}

_WORK_REPORT_KINDS: tuple[tuple[str, str], ...] = (
    ("credential_exposure", "Suspected exposed credential"),
    ("excessive_guardrail", "Over-blocking guardrail"),
    ("other", "Other"),
)


def format_work_status(status: Mapping[str, Any]) -> str:
    """Render an honest one-line status for ``/guard work finish`` and status indicators."""

    state = str(status.get("share_state") or "unshared")
    org_name = str(status.get("org_name") or "").strip()
    sealed = bool(status.get("sealed"))
    if state == "eligible":
        return f"Eligible · {org_name}" if org_name else "Eligible"
    if state == "checking":
        return "Finished · Checking on this device."
    if state == "shared":
        base = f"Usage data shared with {org_name}" if org_name else "Usage data shared"
        return f"Finished · {base} (read-only)" if sealed else base
    if state == "unshared":
        return _t(_keys.fp_usage_unshared())
    if state == "not_shared":
        return _t(_keys.fp_usage_finished() if sealed else _keys.fp_usage_not_shared())
    if state == "queued":
        return (
            "Finished · Checked; waiting to send (read-only)"
            if sealed
            else "Finished · Checked; waiting to send"
        )
    if state == "private":
        return _t(_keys.fp_private())
    return WORK_SHARE_STATUS_LABELS.get(state, state)


def parse_guard_work_command(arg: str) -> tuple[str, list[str]]:
    """Parse ``/guard ...`` arguments into ``(verb, rest)``.

    Uses ``shlex.split`` (falling back to whitespace splitting on unclosed
    quotes) so multi-word org and team names such as ``"Acme Corp"`` work
    cleanly.

    Supported forms:
    - ``""`` -> ``("screen", [])``
    - ``"work"`` -> ``("work_settings", [])``
    - ``"work finish"`` -> ``("work_finish", [])``
    - ``"work private"`` -> ``("work_private", [])``
    - ``"work start [org] [team]"`` -> ``("work_start", [...])``
    - ``"work pause [org]"`` -> ``("work_pause", [...])``
    - ``"work resume [org]"`` -> ``("work_resume", [...])``
    - ``"work report <kind> [org]"`` -> ``("work_report", [...])``
    - ``"work toggle <org> <team>"`` -> ``("work_toggle", [...])``
    """

    raw = (arg or "").strip()
    if not raw:
        return "screen", []
    try:
        tokens = [tok for tok in shlex.split(raw) if tok]
    except ValueError:
        tokens = [tok for tok in raw.split() if tok]
    if not tokens:
        return "screen", []
    if tokens[0].lower() != "work":
        return "unknown", tokens
    if len(tokens) == 1:
        return "work_settings", []
    sub = tokens[1].lower()
    if sub in ("finish", "private", "start", "pause", "resume", "report", "toggle"):
        return f"work_{sub}", tokens[2:]
    return "unknown", tokens


def work_report_limit() -> str:
    return _t(_keys.fp_limit())


_DELIVERY = {
    "submitted": _keys.fp_submitted,
    "already_submitted": _keys.fp_already_submitted,
    "delivery_unknown": _keys.fp_delivery_unknown,
    "pending": _keys.fp_sending,
    "expired": _keys.fp_expired,
    "quota": _keys.fp_quota,
    "refused": _keys.fp_refused,
    "failed": _keys.fp_failed,
}


class GuardWorkScreen(ModalScreen[str]):
    """``/guard work``: view & manage C4 work-session settings (teams, pause/resume, reports)."""

    BINDINGS = [Binding("escape", "close", "Close", show=False)]

    def __init__(
        self,
        config_dir: Path | str,
        *,
        can_answer: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
        session_id: str | None = None,
    ) -> None:
        super().__init__()
        self._config_dir = Path(config_dir)
        self._capable = surface.host_can_answer() if can_answer is None else can_answer
        self._clock = clock
        self._session_id = session_id
        self._armed_at = 0.0
        self._message = ""
        self._busy = False
        self._focus_id = "guard-work-close"
        self._report_step = False
        self._fp: dict[str, Any] = {}
        self._viewer: object | None = None
        self._announcement = ""
        self._offer: dict[str, Any] | None = None
        self._report_kind = "credential_exposure"
        self._tenant: str | None = None
        self._scope: dict[str, Any] | None = None
        self._orgs: list[surface.OrgState] = []
        self._load_work()

    def _current_viewer(self) -> object | None:
        from local_operator.guard import work_friction_consent as purpose

        if self._tenant:
            try:
                return purpose.base(self._config_dir, self._tenant)
            except Exception:  # noqa: BLE001 — no identity, no retained feedback
                return None
        return None

    def _clear_feedback(self) -> None:
        self._announcement = ""
        self._message = ""
        self._offer = None
        self._report_step = False
        self._focus_id = "guard-work-close"

    def _load_work(self) -> None:
        from local_operator.server.utils import desktop_guard as _dg

        try:
            self._orgs = surface.org_states(self._config_dir)
        except Exception:  # noqa: BLE001
            self._orgs = []
        if not self._orgs:
            self._tenant = None
            self._scope = None
            self._viewer = None
            self._fp = {}
            self._clear_feedback()
            return
        if self._tenant is None or not any(o.tenant == self._tenant for o in self._orgs):
            sharing = next((o for o in self._orgs if surface.is_sharing(o)), self._orgs[0])
            self._tenant = sharing.tenant
        viewer = self._current_viewer()
        if viewer != self._viewer:
            self._clear_feedback()
        self._viewer = viewer
        self._scope = _dg.work_scope(self._config_dir, self._tenant)
        self._fp = _dg.false_positive_settings(
            self._config_dir, self._tenant, can_answer=self._capable
        )
        if viewer != self._current_viewer():
            self._fp = {"state": "unavailable"}
            self._clear_feedback()
        elif self._offer and (
            self._offer["tenant_id"] != self._tenant or self._fp.get("state") != "off"
        ):
            self._clear_feedback()

    def _delivery_text(self) -> str:
        delivery = self._fp.get("delivery")
        if not delivery or delivery.get("status") not in _DELIVERY:
            return ""
        status = _t(_DELIVERY[delivery["status"]]())
        text = _t(_keys.fp_delivery(day=delivery["day"], status=status))
        if receipt := delivery.get("receipt_id"):
            text += "\n" + _t(_keys.fp_report_receipt(receipt=receipt))
        return text

    async def _refresh_delivery(self) -> None:
        """Observe local state only. A report may finish while this screen is open."""
        from local_operator.server.utils import desktop_guard as _dg

        if self._busy or not self._tenant or self.app.screen is not self:
            return
        if self._current_viewer() != self._viewer:
            await self._rerender()
            return
        if self._offer or self._report_step or self._fp.get("state") == "unavailable":
            return
        current = _dg.false_positive_settings(
            self._config_dir, self._tenant, can_answer=self._capable
        )
        if self._current_viewer() != self._viewer or any(
            current.get(k) != self._fp.get(k) for k in ("state", "receipt_id", "paused")
        ):
            self._clear_feedback()
            await self._rerender()
            return
        if current.get("delivery") == self._fp.get("delivery"):
            return
        # Update the existing live line. Remounting the whole modal would
        # reset keyboard focus, debounce and the member's scroll position.
        found = self.query("#guard-fp-delivery")
        if found:
            self._fp = current
            line = found.first(Static)
            text = self._delivery_text()
            line.update(Content(text))
            line.display = bool(text)
            # A global toast could outlive this account or modal. Announce
            # in the always-visible heading, including when the member has
            # scrolled away from the receipt. Never move keyboard focus.
            self._announcement = text.splitlines()[0] if text else ""
            self.query_one("#guard-title", Static).update(Content(self._screen_title()))
            self._fit(self.app.size)

    def _purpose_controls(self) -> ComposeResult:
        state = self._fp.get("state")
        if state == "unavailable":
            return
        if state == "active":
            label = _keys.fp_active(org=self._org_label())
            action, button = "withdraw", _keys.fp_withdraw()
        elif state == "granting":
            label = _keys.fp_granting()
            action, button = "withdraw", _keys.fp_withdraw()
        elif state == "withdrawal_pending":
            label = _keys.fp_pending()
            action, button = "withdraw", _keys.fp_retry()
        else:
            label = _keys.fp_off()
            action, button = "offer", _keys.fp_review()
        yield Static(Content(_t(label)), classes="guard-line gap-above", markup=False)
        if state == "granting":
            yield Button(
                Content(_t(_keys.fp_check())),
                id="guard-fp-offer",
                classes="guard-work-team gap-above",
                disabled=self._busy,
            )
        if state in ("active", "off") and (receipt := self._fp.get("receipt_id")):
            yield Static(
                Content(_t(_keys.fp_receipt(receipt=receipt))), classes="guard-line", markup=False
            )
        text = self._delivery_text()
        line = Static(Content(text), id="guard-fp-delivery", classes="guard-line", markup=False)
        line.display = bool(text)
        yield line
        yield Button(
            Content(_t(button)),
            id=f"guard-fp-{action}",
            classes="guard-work-team gap-above",
            disabled=self._busy or (action == "offer" and bool(self._fp.get("paused"))),
        )

    def _org_label(self) -> str:
        if self._tenant is None:
            return ""
        return next((o.org for o in self._orgs if o.tenant == self._tenant), self._tenant)

    def _screen_title(self) -> str:
        if self._offer:
            return _t(_keys.fp_label())
        if self._report_step and self._tenant is not None:
            return f"Send a report to {self._org_label()}"
        return self._announcement or "Radient Guard · Work sessions"

    def _footer_button_count(self) -> int:
        if self._report_step:
            return 2 if self._capable else 1
        count = 1  # Close
        if self._scope is not None and self._scope.get("available"):
            if self._scope.get("paused"):
                if self._capable:
                    count += 1
            else:
                count += 1
        return count

    def compose(self) -> ComposeResult:
        busy = self._busy
        with Container(classes="guard-card"):
            yield Static(self._screen_title(), id="guard-title", markup=False)
            with VerticalScroll(id="guard-body", classes="gap-above"):
                if self._message:
                    yield Static(Content(self._message), classes="guard-line", markup=False)
                    yield Static(Content(""), classes="guard-line", markup=False)
                if not self._capable:
                    yield Static(
                        Content(_t(_keys.readonly_agent())),
                        classes="guard-line",
                        markup=False,
                    )
                    yield Static(Content(""), classes="guard-line", markup=False)
                if self._scope is None or self._tenant is None:
                    yield Static(
                        Content("No Radient Guard organization is active on this computer."),
                        classes="guard-line",
                        markup=False,
                    )
                elif self._offer:
                    # The signed protocol text is authoritative and shown in
                    # full as well as the translation, never a truncated label.
                    localized = _t(_keys.fp_terms(org=self._org_label()))
                    canonical = self._offer["disclosure"]
                    yield Static(Content(localized), classes="guard-line", markup=False)
                    if localized != canonical.partition("\n")[2]:
                        yield Static(
                            Content(canonical), classes="guard-line gap-above", markup=False
                        )
                    yield Button(
                        Content(_t(_keys.fp_accept())),
                        id="guard-fp-accept",
                        classes="guard-work-team gap-above",
                        disabled=busy,
                    )
                elif self._report_step:
                    org_label = self._org_label()
                    yield Static(
                        Content(f"Send a deliberate one-shot report directly to {org_label}."),
                        classes="guard-line",
                        markup=False,
                    )
                    yield Static(
                        Content(
                            "No session text, prompts, files, or details are sent — "
                            "only the selected category."
                        ),
                        classes="guard-line",
                        markup=False,
                    )
                    yield Static(Content(""), classes="guard-line", markup=False)
                    for kind_key, kind_label in _WORK_REPORT_KINDS:
                        mark = "(•)" if self._report_kind == kind_key else "( )"
                        yield Button(
                            Content(f"{mark} {kind_label}"),
                            id=f"guard-work-kind-{kind_key}",
                            classes="guard-work-team gap-above",
                            disabled=busy,
                        )
                else:
                    org_label = self._org_label()
                    available = bool(self._scope.get("available"))
                    status_label = (
                        "Paused"
                        if self._scope.get("paused")
                        else ("Active" if available else "Unavailable")
                    )
                    checker_raw = str(self._scope.get("local_checker_status") or "deterministic")
                    checker_label = _LOCAL_CHECKER_LABELS.get(checker_raw, checker_raw)
                    yield Static(
                        Content(f"Organization: {org_label} ({status_label})"),
                        classes="guard-line",
                        markup=False,
                    )
                    if len(self._orgs) > 1 and self._tenant is not None:
                        org_idx = next(
                            (i for i, o in enumerate(self._orgs) if o.tenant == self._tenant),
                            0,
                        )
                        yield Button(
                            Content(f"Switch org ({org_idx + 1}/{len(self._orgs)})"),
                            id="guard-work-next-org",
                            classes="guard-work-team gap-above",
                            disabled=busy,
                        )
                    if not available:
                        reason = str(self._scope.get("unavailable_reason") or "not_sharing")
                        reason_copy = {
                            "namespace_reset_pending": (
                                "Radient Guard is resetting for this org; sharing is unavailable."
                            ),
                            "store_damaged": (
                                "Local Guard state could not be read safely; sharing is disabled."
                            ),
                        }.get(
                            reason,
                            "Sharing is not currently active for this organization.",
                        )
                        yield Static(Content(reason_copy), classes="guard-line", markup=False)
                    yield Static(
                        Content(f"Local checker: {checker_label}"),
                        classes="guard-line",
                        markup=False,
                    )
                    yield Static(Content(""), classes="guard-line", markup=False)
                    yield Static(
                        Content(
                            _t(_keys.fp_intro())
                            + (
                                ""
                                if work_report_limit() in self._message
                                else " " + work_report_limit()
                            )
                        ),
                        classes="guard-line",
                        markup=False,
                    )
                    yield Static(Content(""), classes="guard-line", markup=False)
                    selected = set(self._scope.get("selected_team_ids") or [])
                    teams = list(self._scope.get("teams") or [])
                    if not teams:
                        yield Static(
                            Content("No teams available. Selected teams: 0 (Unshared by default)."),
                            classes="guard-line",
                            markup=False,
                        )
                    else:
                        yield Static(
                            Content(f"Work teams ({len(selected)} selected; unshared by default):"),
                            classes="guard-line",
                            markup=False,
                        )
                        for idx, team in enumerate(teams):
                            mark = "[x]" if team["id"] in selected else "[ ]"
                            suffix = " · needs re-select" if team.get("needs_reselect") else ""
                            src = "org team" if team.get("source") == "org" else "local team"
                            label = f"{mark} {team['name']} ({src}){suffix}"
                            if self._capable and not team.get("needs_reselect"):
                                yield Button(
                                    Content(label),
                                    id=f"guard-work-team-{idx}",
                                    classes="guard-work-team gap-above",
                                    disabled=busy or not available,
                                )
                            else:
                                yield Static(
                                    Content(f"  {label}"), classes="guard-line", markup=False
                                )
                    if available and self._capable:
                        yield from self._purpose_controls()
                        yield Static(Content(""), classes="guard-line", markup=False)
                        yield Static(
                            Content("One-shot report (sends category only; no session content):"),
                            classes="guard-line",
                            markup=False,
                        )
                        yield Button(
                            Content("Send a report…"),
                            id="guard-work-report-open",
                            classes="guard-work-team gap-above",
                            disabled=busy,
                        )
            with Horizontal(id="guard-buttons", classes="gap-above"):
                if self._offer:
                    yield Button(
                        Content(_t(_keys.fp_cancel())), id="guard-fp-cancel", disabled=busy
                    )
                elif self._report_step:
                    yield Button(
                        Content("Cancel"),
                        id="guard-work-report-cancel",
                        disabled=busy,
                    )
                    if self._capable:
                        yield Button(
                            Content("Send report"),
                            id="guard-work-report-confirm",
                            disabled=busy,
                        )
                else:
                    yield Button(
                        Content(_t(_keys.screen_close())),
                        id="guard-work-close",
                        disabled=busy,
                    )
                    if self._scope is not None and self._scope.get("available"):
                        if self._scope.get("paused"):
                            if self._capable:
                                yield Button(
                                    Content("Resume sharing"),
                                    id="guard-work-resume",
                                    disabled=busy,
                                )
                        else:
                            yield Button(
                                Content("Pause sharing"),
                                id="guard-work-pause",
                                classes="guard-danger",
                                disabled=busy,
                            )

    def _fit(self, size: Size) -> None:
        """Fit ``#guard-body`` so footer buttons stay completely unclipped at 60x20 and 80x24."""

        gutter = self.styles.gutter
        width = max(1, size.width - gutter.width)
        height = max(1, size.height - gutter.height)
        inner = max(10, min(_CARD_WIDTH, int(width * 0.95)) - _CARD_PAD_X)
        # Footer carries at most 2 buttons (<= 38 cells), fitting horizontally at 60x20 & 80x24.
        narrow = inner < 40
        buttons = self.query("#guard-buttons")
        if buttons:
            buttons.first().set_class(narrow, "guard-buttons-narrow")
        btn_rows = (self._footer_button_count() * 4) if narrow else 3
        rows = _CARD_PAD_Y + 2 + btn_rows + len(Content(self._screen_title()).wrap(inner))
        budget = max(3, int(height * _CARD_SHARE) - rows)
        found = self.query("#guard-body")
        if found:
            found.first().styles.max_height = budget

    def _restore_focus(self) -> None:
        fallback = "guard-work-report-cancel" if self._report_step else "guard-work-close"
        for target_id in (self._focus_id, fallback, "guard-work-close"):
            found = self.query(f"#{target_id}")
            if found:
                btn = found.first(Button)
                if not btn.disabled:
                    btn.focus()
                    return

    def on_mount(self) -> None:
        self._fit(self.app.size)
        self._armed_at = self._clock() + DEBOUNCE_S
        self._restore_focus()
        self.set_interval(DEBOUNCE_S, self._refresh_delivery)

    def on_resize(self, event: Resize) -> None:
        self._fit(event.size)

    def action_close(self) -> None:
        if self._busy:
            return
        if self._offer:
            self._offer = None
            self._focus_id = "guard-fp-offer"
            self.run_worker(self._rerender(), exclusive=True, group="guard-work-ui")
            return
        if self._report_step:
            self._report_step = False
            self._focus_id = "guard-work-report-open"
            self.run_worker(self._rerender(), exclusive=True, group="guard-work-ui")
            return
        self.dismiss("close")

    def _show_working(self, status_text: str) -> None:
        for button in self.query(Button):
            button.disabled = True
        found = self.query("#guard-body")
        if found:
            found.first().mount(
                Static(Content(status_text), classes="guard-line", markup=False),
                before=0,
            )

    async def _rerender(self) -> None:
        self._announcement = ""
        self._load_work()
        await self.recompose()
        self._fit(self.app.size)
        self._armed_at = self._clock() + DEBOUNCE_S
        self._restore_focus()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._busy or self._clock() < self._armed_at:
            return
        bid = event.button.id or ""
        if bid in {"guard-work-close", "guard-fp-cancel"}:
            self.action_close()
            return
        if (
            bid in {"guard-fp-offer", "guard-fp-accept", "guard-fp-withdraw"}
            and self._tenant
            and self._capable
        ):
            from local_operator.server.utils import desktop_guard as _dg

            if self._viewer != self._current_viewer():
                self._clear_feedback()
                await self._rerender()
                return
            action = bid.removeprefix("guard-fp-")
            offer, self._offer = self._offer or {}, None
            self._busy = True
            self._show_working(_t(_keys.fp_busy()))
            try:
                result = await asyncio.to_thread(
                    _dg.false_positive_settings,
                    self._config_dir,
                    self._tenant,
                    action=action,
                    can_answer=self._capable,
                    offer_id=offer.get("offer_id", ""),
                    disclosure_digest=offer.get("disclosure_digest", ""),
                    expected_viewer=self._viewer,
                )
                self._offer = result if result.get("offer_id") else None
                self._focus_id = "guard-fp-cancel" if self._offer else "guard-work-close"
                self._message = (
                    _t(_keys.fp_unavailable()) if result["state"] == "unavailable" else ""
                )
                if not self._offer and result["state"] != "unavailable":
                    self._message = _t(
                        {
                            "active": _keys.fp_active(org=self._org_label()),
                            "off": _keys.fp_off(),
                            "withdrawal_pending": _keys.fp_pending(),
                            "granting": _keys.fp_granting(),
                        }[result["state"]]
                    )
                    if result["state"] in ("active", "off") and (
                        receipt := result.get("receipt_id")
                    ):
                        self._message += "\n" + _t(_keys.fp_receipt(receipt=receipt))
                    self._message += "\n" + work_report_limit()
            finally:
                self._busy = False
            await self._rerender()
            return
        if bid == "guard-work-next-org" and len(self._orgs) > 1:
            idx = next((i for i, o in enumerate(self._orgs) if o.tenant == self._tenant), 0)
            self._tenant = self._orgs[(idx + 1) % len(self._orgs)].tenant
            self._message = ""
            self._focus_id = "guard-work-next-org"
            await self._rerender()
            return
        if bid == "guard-work-report-open":
            self._report_step = True
            self._message = ""
            self._focus_id = "guard-work-report-cancel"
            await self._rerender()
            return
        if bid == "guard-work-report-cancel":
            self._report_step = False
            self._message = ""
            self._focus_id = "guard-work-report-open"
            await self._rerender()
            return
        if bid.startswith("guard-work-kind-"):
            kind_key = bid.removeprefix("guard-work-kind-")
            if any(k == kind_key for k, _ in _WORK_REPORT_KINDS):
                self._report_kind = kind_key
                self._focus_id = bid
                await self._rerender()
            return
        if self._tenant is None or self._scope is None:
            return
        from local_operator.server.utils import desktop_guard as _dg

        self._focus_id = bid
        self._busy = True
        working_msg = {
            "guard-work-pause": "Pausing… · Confirming that the host has stopped new sends",
            "guard-work-resume": "Resuming sharing for future work sessions…",
            "guard-work-report-confirm": "Sending report…",
        }.get(bid, "Saving work-team selection…")
        self._show_working(working_msg)
        try:
            if bid == "guard-work-pause":
                await asyncio.to_thread(_dg.pause_work_scope, self._config_dir, self._tenant)
                self._message = "Work-session sharing paused; pending queue discarded."
                self._focus_id = "guard-work-resume" if self._capable else "guard-work-close"
            elif bid == "guard-work-resume":
                await asyncio.to_thread(
                    _dg.resume_work_scope,
                    self._config_dir,
                    self._tenant,
                    can_answer=self._capable,
                )
                self._message = "Work-session sharing resumed for new work sessions."
                self._focus_id = "guard-work-pause"
            elif bid.startswith("guard-work-team-"):
                idx = int(bid.rsplit("-", 1)[1])
                teams = list(self._scope.get("teams") or [])
                if 0 <= idx < len(teams):
                    tid = str(teams[idx]["id"])
                    selected = list(self._scope.get("selected_team_ids") or [])
                    if tid in selected:
                        selected = [item for item in selected if item != tid]
                    else:
                        selected.append(tid)
                    await asyncio.to_thread(
                        _dg.update_work_scope,
                        self._config_dir,
                        self._tenant,
                        selected,
                        can_answer=self._capable,
                    )
                    self._message = f"Updated work team selection ({len(selected)} selected)."
            elif bid == "guard-work-report-confirm":
                receipt = await asyncio.to_thread(
                    _dg.send_report,
                    self._config_dir,
                    self._tenant,
                    self._report_kind,
                    can_answer=self._capable,
                    surface_name="tui",
                    session_id=self._session_id,
                )
                kind_label = next(
                    (lbl for k, lbl in _WORK_REPORT_KINDS if k == self._report_kind),
                    self._report_kind,
                )
                self._report_step = False
                self._focus_id = "guard-work-close"
                self._message = f"Report sent ({kind_label}, receipt {receipt['receipt_id']})."
        except _dg.GuardRefusal as exc:
            self._message = exc.message
        except Exception:  # noqa: BLE001
            self._message = _t(_keys.screen_failed())
        finally:
            self._busy = False
        await self._rerender()


__all__ = [
    "DEBOUNCE_S",
    "GuardScreen",
    "GuardWorkScreen",
    "WORK_SHARE_STATUS_LABELS",
    "badge_text",
    "format_work_status",
    "indicator_text",
    "load_trial_eligibility",
    "notice_text",
    "parse_guard_work_command",
    "prompt_lines",
    "receipt_text",
    "surface_name",
]
