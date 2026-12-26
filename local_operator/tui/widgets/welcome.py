"""New-session welcome view — the transcript's EMPTY STATE, not a banner.

A fresh session (and every ``/clear``) shows one horizontally centered,
BORDERLESS block resting on the input card:

    ██      ▄████▄
    ██      ██  ██
    ██      ██  ██
    ██████  ▀████▀

    l o c a l   o p e r a t o r

           v0.15.10
    openrouter/deepseek/deepseek-chat
           ~/local-operator
      ! not logged in — /login openrouter
      ! anthropic quota low — falling back to zai/glm-5.3
      ! No balance on DeepSeek — top up at the DeepSeek platform.

    /         command picker
    /help     all commands
    ctrl/cmd+d quit

    · /resume picks up a recent session where you left off

Five things make this a design decision rather than a splash screen:

- **No box.** The mandate forbids bordered chrome; the omp reference draws a
  two-column bordered box appended to the transcript, and this deliberately
  deviates because the product owner asked for a *centered* view and a border
  would violate the density contract. Structure comes from the logo lockup,
  the tint ramp, and one blank row between sections.
- **No accent.** The one green is reserved for the sites ``local_operator.tcss``
  enumerates, and a boot frame is none of them. Named by REFERENCE rather than
  restated here: this used to list "the running indicator, links, the focused
  chevron, and the command picker's selected row", and by the time the chevron
  had given its site back and links had settled on ``signal``, two of those
  four were wrong. A budget restated in five files is a budget enforced in
  none. The wordmark is the brightest thing here (``fg``) precisely because it
  is a single row; the four-row mark sits a step back at ``muted`` so a boot
  frame is not a wall of bright blocks.
- **It degrades in a fixed order.** Terminals are not a fixed canvas, so the
  view sheds decoration before information: the logo goes first, the hints
  second, the status rows last, and the credential warning never — a
  harness notice (quota fallback) sheds just before it. See
  :func:`build_welcome_lines`.
- **One thing glows, and it is the identity.** A slow swell lifts the mark's
  rows a third of a ramp step above their resting ``dim`` and lets them back
  down, once every 4.8 s, with the two seconds between swells held at exactly
  rest; everything else — wordmark, status, hints — is fixed. Light is only
  ever ADDED, so the mark never appears to gutter, and a still frame at any
  phase reads as the same colour scheme. A boot screen with no motion at all
  reads as a hung app, and the motion this replaces was an accident: the
  input's blinking caret inverting the first letter of its placeholder twice a
  second (now off, see
  :class:`~local_operator.tui.widgets.editor.Editor`). See
  :data:`MARK_PULSE_PERIOD_S`.
- **The last row teaches something new.** One rotating tip sits under the hint
  table, a ramp step quieter: the hints are the three affordances a first-time
  user cannot infer, while the tip is the twelfth thing they would otherwise
  only meet by reading ``/help`` top to bottom. It turns over on a 12 s clock —
  a text change on a slow timer, not an animation — and it is the FIRST section
  the height ladder sheds, because a tip a short terminal has no room for comes
  round again on the next launch. See :data:`TIPS`.
"""

from __future__ import annotations

import math
import os
import random
import re
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Callable

from rich.cells import cell_len
from rich.console import Group, RenderableType
from rich.style import Style
from rich.text import Text
from textual.color import Color
from textual.geometry import Size
from textual.message import Message
from textual.widgets import Static

from local_operator import keymap as keymap_mod
from local_operator import terminals
from local_operator.i18n.keys import tui_status, tui_welcome
from local_operator.i18n.messages import Msg
from local_operator.i18n.text import register_refresh, tr_record
from local_operator.providers.login_catalog import RECOMMENDED_LOGIN
from local_operator.tui import theme as theme_mod
from local_operator.tui.animation import animation_focused, motion_enabled
from local_operator.tui.i18n_status import (
    display_tr,
    localized_display,
    technical_display,
)
from local_operator.tui.link_targets import _URL_START_RE, _body_end, _trim
from local_operator.tui.quota_notice import QuotaNoticeLine, quota_notice_line
from local_operator.tui.widgets.status_line import format_model_label
from local_operator.tui.widgets.transcript import NOTICE_GLYPHS, wrap_cells

# ---------------------------------------------------------------------------
# Catalogued copy: resolved through the i18n runtime (RFC §2.2/§3.1)
# ---------------------------------------------------------------------------
#
# Every user-facing string this module composes lives in the `tui.welcome`
# catalogue (T1), and `_t` materialises one message from it. The resolver
# loads the namespace's en catalogue ONCE (local_operator.i18n.text), so the
# import-time constants below and the per-frame status/step lines pay no file
# read per message. Resolution is pinned to `en` — the only shipped locale
# while the program ships dark (RFC §9 P1); the translation waves re-point
# here (and the clients, which render the served catalogue by key, §2.6). A
# broken wheel degrades each string to its message code rather than failing
# the import, the same contract `messages.render` documents.
#
# MACHINE FIELDS STAY LITERALS, deliberately (RFC §2.7): the hint table's
# command keys ("/", "/help", "ctrl/cmd+d"), the glyphs, and the model row's
# state words — the last ones because they are half of a two-surface pair
# (`app.py`'s band shows the same word, D1) and the pair moves together with
# the status-line slice.
#
# The tips are also the pool's WIDTH BUDGET: TIP_MIN_WIDTH below is DERIVED
# from the resolved strings, so every cell-length claim in this file is
# measured on exactly the text a user reads; the en-only context sidecar
# (`tui.welcome.context.json`) carries the per-entry maxCells contract.
#: Commands authored INSIDE translated welcome prose. Each is an LTR island in
#: its sentence; the real `ur` catalogue embeds them (`/network new <name>`,
#: `/login {provider}`, `/model <provider>/<id>`), and without the declaration an
#: RTL paragraph re-orders the command into gibberish (QA round 2, Q-6).
_WELCOME_COMMANDS = (
    "/update",
    "/approvals <ask|auto>",
    "/network new <name>",
    "/model <provider>/<id>",
    "/team <name> <message>",
    "/fork <message>",
    "/fork",
    "/resume",
    "/settings",
    "lop login <radient|typesafe|openrouter>",
    "lop config edit classification.auto false",
)

_t = display_tr(
    "tui.welcome",
    # `version` is the update release. The login remedy is a COMMAND TEMPLATE:
    # `/login {provider}` must be one island, never two neighbours (RTL prose
    # orders neighbouring LTR runs right-to-left, rendering `radient /login`).
    technical_params=("version",),
    technical_literals=_WELCOME_COMMANDS,
    technical_commands=("/login {provider}",),
)
#: Raw counterpart for rows that WRAP: an isolate must not straddle a fold,
#: so the sentence is wrapped first and each final line is projected once.
_record = tr_record("tui.welcome")


#: The status namespace (T2): the model row's state words are catalogued with the
#: band's, because the two surfaces MUST agree on them (D1) — a single key
#: resolved here and by ``status_line`` is how they cannot drift.
_s = display_tr("tui.status")


#: The real local-operator mark, downsampled from the shipped raster asset
#: (``static/local-operator-icon-2-light-clear.png``, also the app icon in
#: local-operator-ui) rather than hand-drawn. It depicts a FIGURE WITH A RAISED
#: HAND that doubles as a node graph: three open rings — a large head and two
#: smaller nodes — an arm sweeping from the shoulder up to the top-right node,
#: and two stems of deliberately unequal length, the left one ending in a node
#: and the right running unbroken to the baseline. That asymmetry is what makes
#: it read as a person rather than an abstract cluster, so it must survive any
#: future resizing.
#:
#: Only the three universal block-element glyphs are used (█ ▀ ▄, all in
#: U+258x): half blocks give each cell two square subcells, which is what lets
#: a 2:1 character cell carry round shapes at all, and they need neither
#: box-drawing nor braille coverage — so the mark survives a bare xterm font.
#:
#: TEN rows. Eight was the smallest size at which the shapes were technically
#: distinguishable, and it looked it: the head quantised to a blobby rectangle
#: with a one-subcell counter and both small rings closed into squares. Twelve
#: is marginally crisper still but does not fit the splash region of a 28-row
#: terminal, and a mark that is usually absent is worse than one that is
#: slightly softer. At ten every ring reads as a ring, the arm is a single
#: sweeping stroke rather than a staircase, and the strokes hold an even weight.
LOGO_MARK: tuple[str, ...] = (
    "     ▄█████▄    ▄▄██▄▄",
    "    ██     ██   ██  ██",
    "    ██    ▄█▀    ▀██▀ ",
    "    ▄██████▄     ██   ",
    "  ▄█▀▀     ▀█████▀    ",
    "  ██        ██        ",
    "  ██        ██        ",
    "▄▄██▄       ██        ",
    "██ ▄█       ██        ",
    " ▀▀▀        ██        ",
)

#: The wordmark, in the product's own lowercase voice.
WORDMARK = "local operator"

#: Letterspaced wordmark for the wide lockup. ``" ".join`` over the characters
#: turns the word gap into three cells, which is exactly the spacing a
#: letterspaced wordmark wants — no separate word-gap constant to keep in sync.
WORDMARK_SPACED = " ".join(WORDMARK)

#: Cell width of the mark. Deliberately NOT equal to the plain wordmark's width
#: any more: the old hand-drawn monogram happened to be 14 cells like
#: ``WORDMARK``, and a test asserted that coincidence as though it were the
#: lockup's contract. The real mark's aspect ratio fixes its width at 15 for
#: eight rows, and distorting it to match a string length would turn every ring
#: into an ellipse.
MARK_WIDTH = max(cell_len(row) for row in LOGO_MARK)

#: Width at or above which the full lockup (mark over the letterspaced
#: wordmark) is drawn.
LOGO_FULL_MIN_WIDTH = cell_len(WORDMARK_SPACED)

#: Seconds between one glow over the mark and the next.
#:
#: The mark is at rest for :data:`MARK_PULSE_PERIOD_S` minus
#: :data:`MARK_PULSE_SWELL_S` of every cycle — two thirds of the time — which is
#: the difference between a strobe and a breath. A continuous sinusoid is ALWAYS
#: moving, and idle motion that never stops is what makes a boot screen nag: the
#: eye keeps returning to it because it never finishes. A glow that arrives,
#: passes and then leaves the frame alone for twice as long as it lasted finishes
#: every 4.8 s, and the still frame it returns to is the mark's own resting
#: ``dim`` — so most frames a user ever looks at are the static frame.
MARK_PULSE_PERIOD_S = 4.8

#: Seconds the glow itself takes, rise and fall together.
#:
#: 0.8 s up and 0.8 s back. Fast enough to read as one gesture rather than as the
#: theme drifting, slow enough that no edge is visible: at 12.5 fps the swell is
#: twenty frames, so nothing ever jumps a step. Below roughly a second the mark
#: starts reading as a pulse-rate monitor, which is the same complaint the
#: blinking caret earned.
MARK_PULSE_SWELL_S = 1.6

#: Timer cadence for the glow: 12.5 fps.
#:
#: This is idle background motion behind whatever the user is typing, so it is
#: budgeted like it. 30 fps would more than double the wakeups for no visible
#: gain: the whole excursion spans only ten distinct hex values (a third of a
#: ramp step, quantised to 8 bits per channel), so most of the extra frames
#: would repaint byte-identical output. At 12.5 fps each colour step is held for
#: a frame or two, which is exactly smooth — and through the two thirds of the
#: cycle that are rest, every tick returns without repainting at all.
MARK_PULSE_INTERVAL_S = 0.08

#: How far along the ramp the glow's peak travels, as a fraction of the step from
#: ``dim`` to ``muted``.
#:
#: MEASURED, not guessed. Contrast on the dark ramp: rest is ``#837C6D`` at
#: 4.55:1 against the ground, and a third of a step lands the peak at ``#928B7C``
#: and 5.57:1 — 1.22:1 peak to rest. That is a mark someone notices only if they
#: are looking at it, and a still frame captured at any phase reads as the same
#: colour scheme. The full ``dim``→``muted`` step is 1.90:1 and buries the
#: wordmark, which :func:`_logo_lines` already rejected as a resting tint.
#:
#: One direction only, and that is the point of a glow: the old breath spent half
#: its cycle BELOW rest, towards ``faint``, which reads as the logo guttering
#: rather than as light passing over it. Light is added here and never taken
#: away, so the mark's floor is the value the lockup's hierarchy was set at.
MARK_PULSE_DEPTH = 0.3


def mark_pulse_phase(elapsed_s: float) -> float:
    """Glow level at ``elapsed_s`` seconds: ``0`` at rest, ``1`` at the peak.

    A raised cosine over the swell and a flat zero through the rest of the cycle.
    Raised cosine rather than a sine or a triangle because it leaves and returns
    to rest with zero slope: the glow has no onset edge and no cut-off, so it
    fades up out of the still frame and back into it. Never negative — see
    :data:`MARK_PULSE_DEPTH`.

    Phase zero IS rest, so the first frame of a boot is identical whether the
    animation is on or off and the motion grows out of the still frame instead of
    the splash appearing pre-brightened and settling.
    """
    into_cycle = elapsed_s % MARK_PULSE_PERIOD_S
    if into_cycle >= MARK_PULSE_SWELL_S:
        return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * (into_cycle / MARK_PULSE_SWELL_S)))


def mark_pulse_color(phase: float) -> str:
    """The mark's hex at ``phase``: ``dim``, lifted towards ``muted``.

    Both ends are ramp tokens read through :mod:`local_operator.tui.theme`, so the
    glow follows a theme switch like everything else and no hex is minted here.
    ``muted`` is the ramp's next step UP from the mark's resting ``dim``, so the
    excursion stays inside one step of the value the lockup's hierarchy was set at
    (see :func:`_logo_lines`) and rest is exactly rest.
    """
    dim = Color.parse(theme_mod.semantic_color("dim"))
    muted = Color.parse(theme_mod.semantic_color("muted"))
    return dim.blend(muted, max(0.0, min(1.0, phase)) * MARK_PULSE_DEPTH).hex


#: Placeholder while the session factory is still being awaited. The band uses
#: the same word for the same state, so the two never disagree on screen — both
#: resolve ``tui.status.model.connecting`` through the i18n runtime (T2).
MODEL_PENDING = _s(tui_status.model_connecting())

#: The model row's word in the first-run SETUP state — no session, no model,
#: the app parked waiting on the user's `/login`. This is the same word the
#: status band shows in setup state (app._enter_setup_state sets
#: `model_label="setup"`), and that agreement is the whole point: leaving the
#: `MODEL_PENDING` sentinel up here made the splash read `connecting…` while
#: the band read `setup`, so the first screen a new user sees told them "it's
#: busy, wait" (the opposite of "you need to act") and looked hung (D1). The
#: two MUST answer "what state is this" with the same word. Resolved from
#: ``tui.status.model.setup`` (T2) — the same key the status band resolves.
MODEL_SETUP = _s(tui_status.model_setup())


#: The few affordances a first-time user actually needs. ``/`` and ``/help``
#: are kept separate on purpose: one is the inline picker, the other prints the
#: full two-column list — a user who has met neither cannot infer the other.
#:
#: ``ctrl+v`` is deliberately NOT here, though it was tried. A fourth row costs
#: the splash a whole terminal row (the full block goes 23 -> 24), and the
#: height ladder pins that budget: at 28 rows the mark is the section that
#: loses. Trading the logo for a key reference is the wrong trade for a key
#: most users never need to learn: the native ``Cmd+V`` now works wherever the
#: terminal forwards it, and ``/help`` names ``ctrl+v`` as the fallback for the
#: terminals that do not (Terminal.app). ``Cmd+D`` uses Textual's ``super+d``
#: kitty-protocol spelling; terminal apps may still intercept it before the TUI.
#: The composer placeholder carried this hint for one release and no longer does.
def _hints() -> tuple[tuple[str, str], ...]:
    """The single expression behind the import-time binding: the locale
    refresh (:func:`_reload_copy`, via ``text.register_refresh``) re-runs it
    rather than carrying a second copy that could drift.
    """
    return (
        ("/", _t(tui_welcome.hint_command_picker())),
        ("/help", _t(tui_welcome.hint_all_commands())),
        ("ctrl/cmd+d", _t(tui_welcome.hint_quit())),
    )


HINTS: tuple[tuple[str, str], ...] = _hints()


#: The affordance table in the first-run SETUP state. `/login` leads because it
#: is the one command this state exists to teach, and the fixed key/description
#: table is where the eye scans for "what can I type" — the orange notice line
#: that also names `/login` is exactly the line that truncates first (D2/D3), so
#: relying on it alone left a scanning user pointed at the picker and quit but
#: never at the action that unblocks them.
#:
#: The first two rows are now the first-run PATH rather than a list of keys
#: (audit D2/U3/U4): the recommended sign-in, then "any other provider", so the
#: screen answers "what do I run". WHAT THE SCREEN ALSO OWES is the sequence
#: itself — "connect · sign in · she says hello" — which a table of typeable
#: keys cannot say (design round 1, D1); that reading is
#: :func:`setup_step_line`, painted above this table. The ``ctrl/cmd+d`` quit row
#: is gone in the setup state (D11): it does not advance the task, the keys-only
#: tier of the table still names every affordance that does, and quitting is a
#: binding the user already has. Its row is what pays for the step line, so the
#: first screen's height budget is unchanged.
def _hints_setup() -> tuple[tuple[str, str], ...]:
    """The single expression behind the import-time binding: the locale
    refresh (:func:`_reload_copy`, via ``text.register_refresh``) re-runs it
    rather than carrying a second copy that could drift.
    """
    return (
        (f"/login {RECOMMENDED_LOGIN}", _t(tui_welcome.hint_sign_in())),
        ("/login", _t(tui_welcome.hint_other_provider())),
        ("/help", _t(tui_welcome.hint_all_commands())),
    )


HINTS_SETUP: tuple[tuple[str, str], ...] = _hints_setup()


#: The checklist above the setup table, longest form first: the generated
#: messages `tui.welcome.step.full/medium/short`, tried IN THIS ORDER — the
#: first that fits the width wins, so the step reading degrades to the two
#: steps that matter rather than being truncated mid-word (the same rule the
#: table's own width tiers follow). The numeral and the step are joined by a
#: middle dot separator the whole line shares; `{aida}` is the render-time
#: parameter (her live name, or the line is withdrawn by the caller).
_SETUP_STEP_MESSAGES: tuple[Callable[..., Msg], ...] = (
    tui_welcome.step_full,
    tui_welcome.step_medium,
    tui_welcome.step_short,
)


def setup_step_line(width: int, aida_name: str | None) -> Text | None:
    """The 3-step checklist for the first-run screen, or ``None`` when it cannot fit.

    Rendered as its own line above the key table (design round 1, D1): the table
    answers "what do I run", and the step reading answers "what happens", which
    is the question a non-technical first-run user actually has. It names HER
    live configured name, so it promises the person the screen is about — and
    with her disabled (``aida_name`` is ``None``) there is no third step to
    promise, so the whole line is withdrawn rather than promising a greeting
    that never comes.
    """
    if not aida_name:
        return None
    for build in _SETUP_STEP_MESSAGES:
        body = _t(build(aida=aida_name))
        if cell_len(body) <= width:
            return Text(body, style=Style(color=theme_mod.semantic_color("fg")), no_wrap=True)
    return None


def setup_hint_rows(aida_name: str | None = None) -> tuple[tuple[str, str], ...]:
    """The setup table; her name no longer appears in it (:func:`setup_step_line`).

    Kept as a function because the disabled case (``aida_name`` is ``None``) is
    read by callers that pass the name through: when she is off the table is the
    plain command list, which is exactly this table without the step line.
    """
    return HINTS_SETUP


#: Key column width for the hint rows: the roomy default, and the squeezed
#: fallback of "longest key plus one space". A narrow terminal drops to the
#: tight column, and then to keys only, rather than letting the DESCRIPTIONS
#: truncate — `command pi…` teaches nothing, while a bare `/` at least still
#: names the affordance. See :func:`_hint_lines`.
HINT_KEY_WIDTH = 10
HINT_KEY_WIDTH_TIGHT = max(cell_len(key) for key, _ in HINTS) + 1

#: The rotating tip pool, one line each.
#:
#: Every entry names something THIS BUILD ANSWERS — a command in
#: ``local_operator.tui.app.SLASH_COMMANDS``, a key in
#: ``OperatorApp.BINDINGS``, a composer gesture (bang-mode), or a tool the
#: agent is actually handed — because a splash advertising a command the app
#: rejects is worse than a blank row, and this is the one screen a first-run
#: user reads word for word.
#:
#: Each one leads with the command or the verb so that the width tiers can
#: truncate the tail and still leave something actionable behind; each is a
#: SINGLE clause, because the pool's separator vocabulary is already spent on
#: the prefix glyph and a second join inside the sentence reads as two tips
#: crammed into one row.
#:
#: SEVENTEEN. The bound has moved twice, both times for the same class of
#: entry, and this is where each move is recorded rather than only in a test:
#:
#: Fifteen from twelve, and the reason the first move was worth stating: the
#: three keyed entries at the end teach the ONLY affordances in this app that a
#: user cannot otherwise discover by experiment. Every other entry names a
#: slash command, which `/` and `/help` both list — a tip there is a shortcut
#: to something already reachable. A remappable hotkey has no picker, and the
#: remapping route itself (`/settings → Hotkeys`) is three keystrokes deep in a
#: page of sixty rows. The dilution argument below is real and still governs
#: everything else: it is an argument about the ODDS of meeting a given entry,
#: and it is worth paying 3/15 of those odds precisely for the entries that
#: have no second route. Do not read this as the bound being soft — a
#: slash-command tip should still take a slot rather than add one.
#:
#: Seventeen from fifteen — the classification layer's OFF switch and one of
#: its logins; the pair's own comment on the pool carries the argument and the
#: width budget. The same class of entry, second instance: the layer ships ON
#: and spends per NEW message while staying silent when it has nothing to say, so
#: the one-line way to stop it and the credential a leg needs are commands a
#: user has to be told, not behaviour they can meet by experiment.
#:
#: The original argument, which continues to hold: the pool is what a user
#: meets a couple of
#: entries at a time across many launches, so every addition dilutes the odds of
#: seeing the ones that change how the app is used. The copy entry took the slot
#: held by "Type as the agent works" rather than growing the ring past that
#: bound: nothing user-facing named the composer's copy KEY, and Mac users reach
#: for cmd+C, which Terminal.app eats before the app can see it, so the gesture
#: failed in total silence there and the Ctrl+C pressed next cleared the draft
#: (design round 1, D4). cmd+C now works wherever the terminal forwards it (a
#: kitty-protocol terminal sends `super+c`, which the composer binds), but the
#: tip still names ctrl+c because that is the chord true of EVERY terminal and
#: the row has one clause to spend. The tip it replaced
#: describes behaviour a user discovers by doing it — typing mid-turn works
#: whether or not anyone said so — whereas an unadvertised key is unreachable
#: by experiment.
#:
#: It LEADS WITH THE KEY for that same reason. The first wording opened on the
#: gesture ("Double-click a word, then ctrl+c…"), which only told a user
#: something once they had already double-clicked — and the thing nobody can
#: discover is that ctrl+c is the copy key AT ALL, for any highlight, however
#: it was made (agent review round 2 R2-5, design round 2 D4). Naming the
#: highlight rather than the gesture also makes the row true of a drag and of
#: shift+arrow, which are the same key and were equally unadvertised.
#:
#: The known limit, recorded rather than fixed here: `WelcomeView.display` goes
#: False after the first message, so this reaches a user on the SPLASH and not
#: the mid-draft user in the field report. Closing that gap means putting
#: ctrl+c in `HINTS` or `/help`, which is a change to a different surface with
#: its own width tiers and its own review, and this row is worth having either
#: way.
#:
#: The ctrl+v entry took the `/analytics` slot on exactly the argument the copy
#: entry made, and it is the strongest case in the pool for that trade. A slash
#: command is reachable a second way: type `/` and the picker lists it, or open
#: `/help` and read the table. A KEY is not — and ctrl+v is worse off than
#: ctrl+c was, because on the terminal where the gesture fails it is not merely
#: unadvertised but UNOBSERVABLE: `Cmd+V` on an image pasteboard makes
#: Terminal.app deliver ZERO bytes and beep, so the app never runs a line of
#: code and cannot teach the key at the moment it fails, however the notice is
#: worded (measured; see :mod:`local_operator.clipboard`, and design/ux round
#: 1, D1/U1, where a notice-based hint was found to fire only in cmux, where
#: `Cmd+V` already works). A kitty-protocol terminal instead forwards the chord
#: and the composer now handles it, so this argument is specifically about the
#: terminals that swallow it. An ambient surface is not the
#: cheapest option here, it is the only one. `/analytics` gives up the least:
#: `/usage` is one row above it and answers the same "what am I spending"
#: question, so the capability keeps a row in the ring.
#: The first entry is the one
#: EVERY LAUNCH OPENS ON — the rotation is pinned to it and only then resumes at
#: a random point in the ring (see :meth:`WelcomeView._sync_tip_timer`) — which
#: is why it is resumption, the single question a returning user arrives with.

#: Widest key rendering a KEYED tip is allowed to reserve when the threshold
#: below is computed.
#:
#: A longer key is still bound and still works — this is a budget for the
#: WIDTH DECISION, not a limit on what may be configured. It exists because
#: :data:`TIP_MIN_WIDTH` is a constant that no configuration may move: measure
#: the pool with the user's ACTUAL key in it and a user who remapped to
#: `ctrl+shift+pagedown` would push the threshold up, and at some widths the
#: tip row would appear and disappear as the reel rotated — shoving the whole
#: splash up and down the screen, which is precisely what the row-count
#: contract in :func:`_tip_lines` forbids.
#:
#: 25 = ``cell_len("ctrl+right_square_bracket")``, the longest member of
#: ``textual.keys.Keys`` (measured, textual 8.2.8). Deliberately the TRUE
#: maximum rather than a plausible one: the point of the constant is that no
#: configuration can move it.
KEY_BUDGET_CELLS = 25


#: Tips that name a REMAPPABLE key, as ``(template, binding id)``.
#:
#: Templated rather than literal because the key is the user's to change: a
#: hardcoded "ctrl+n starts a new conversation" becomes a lie the moment they
#: remap it, on the one screen a first-run user reads word for word. Resolved
#: at render from the PERSISTED config value, never from ``Binding.key`` —
#: measured, the class binding map still reports the OLD key after a remap.
#:
#: The last entry names the ROUTE rather than a key, which is what teaches
#: remapping without being able to go stale.
#:
#: Keep each template at or under 32 cells excluding ``{key}``: the threshold
#: below budgets a worst-case key against them, and a longer sentence would
#: raise it and drop the tip row on narrow terminals.
def _keyed_tips() -> tuple[tuple[str, str | None], ...]:
    """The single expression behind the import-time binding: the locale
    refresh (:func:`_reload_copy`, via ``text.register_refresh``) re-runs it
    rather than carrying a second copy that could drift.
    """
    return tuple(
        # `tip == ""` means "no splash tip" and is SKIPPED rather than rendered:
        # the first such row is a desktop-scope action ("Quick send"), whose key
        # is not a terminal key at all — promoting it on the splash would advertise
        # a chord this screen cannot press. It must not ride the rotation either:
        # an empty template would still be budgeted here and could move the tip
        # row's count on narrow terminals, which `_tip_lines` forbids.
        (action.tip, action.id)
        for action in keymap_mod.KEY_ACTIONS
        if action.tip
    ) + ((_t(tui_welcome.tip_hotkeys()), None),)


KEYED_TIPS: tuple[tuple[str, str | None], ...] = _keyed_tips()

#: The ``ctrl+v`` paste sentence. Defined before :data:`TIPS` so the pool can
#: reuse it rather than carrying a second copy that would drift. See the pin
#: comment on :data:`TIP_SETUP` for why a Terminal.app launch opens on this.
TIP_PASTE = _t(tui_welcome.tip_paste())

#: The mesh's own sentence — the FIRST step of the pairing path.
#:
#: Defined above the pool for the reason :data:`TIP_PASTE` is: the pin and the
#: ring entry are then the same string, so the row a never-paired device opens on
#: cannot drift from the row the rotation reaches later, and pinning it cannot
#: change the tip row's width budget (:data:`TIP_MIN_WIDTH` measures the pool, and
#: this entry is the pool's).
TIP_MESH = _t(tui_welcome.tip_mesh())


def _tips() -> tuple[str, ...]:
    """The single expression behind the import-time binding: the locale
    refresh (:func:`_reload_copy`, via ``text.register_refresh``) re-runs it
    rather than carrying a second copy that could drift.
    """
    return (
        _t(tui_welcome.tip_resume()),
        _t(tui_welcome.tip_team()),
        _t(tui_welcome.tip_model()),
        TIP_PASTE,
        _t(tui_welcome.tip_approvals()),
        _t(tui_welcome.tip_esc()),
        _t(tui_welcome.tip_subagents()),
        _t(tui_welcome.tip_shell()),
        _t(tui_welcome.tip_fork()),
        _t(tui_welcome.tip_fork_placement()),
        _t(tui_welcome.tip_cmux()),
        # The transcript-scroll pair. It gets the pool's eighteenth slot, and
        # the ceiling moved 17 -> 18 for the same reason the keyed tips moved
        # it 12 -> 15: a chord has no picker and no other discovery route on
        # the frame a first-run user reads, while every slash command here has
        # one. It is NOT a third classification-style exception — the dilution
        # rule still governs slash tips.
        #
        # A STATIC sentence rather than a keyed template: it names two chords,
        # and two 25-cell worst-case substitutions would triple the template
        # budget behind ``TIP_MIN_WIDTH`` and drop every tip on terminals under
        # ~90 cells. The remap-staleness cost is accepted and documented on the
        # tip's catalogue row; `/help` and the `?` legend carry the live name.
        _t(tui_welcome.tip_transcript_scroll()),
        # The classification layer's two facts: how to stop it and how to give one
        # of its legs a credential. Appended at the END of the literal group rather
        # than interleaved, so the pinned opening tip stays `TIPS[0]` and the
        # placement cluster above keeps its ring positions.
        #
        # WHY THESE EARN A SLOT, by the test this pool is bounded for ("a further
        # slash-command tip takes a slot rather than adding one"): the layer ships
        # ON (`values.classification.auto`, true since 2026-09-18), it spends money
        # and reads the roster on every NEW user message (an identical repeat is a
        # cache hit and costs nothing), and it stays SILENT in every
        # state where it has nothing to say — no credential, nothing picked, a
        # skipped call are all the ordinary quiet cases. So using the app never
        # teaches a user either fact: the one-line way to stop it, and the login a
        # leg needs before it can serve at all. The splash is the one surface every
        # launch crosses.
        #
        # Both are COMMANDS rather than descriptions, because the row is one line
        # and the cascade does not fit on it: the reasoning (three legs, which
        # login each needs, what it costs) lives in `guide://classification`.
        #
        # WIDTH IS THE CONSTRAINT HERE, not taste. The tip row's presence is a
        # function of the pool's LONGEST entry (`TIP_MIN_WIDTH`, pinned at 59 cells
        # in tests/unit/tui/test_keymap_pilot.py), and that threshold must not rise:
        # a longer entry would take the row away from the terminals that have it
        # today. These two are 57 and 53 cells of content — 59 and 55 painted, so
        # the threshold moves not at all (measured, and pinned by that test).
        #
        # The 59-cell floor means the row is painted from a 63-COLUMN terminal
        # (the view is the grid minus 4 columns: 59 at 63, 56 at 60, and at 60 no
        # tip row is drawn at all). The width budget is SPENT — a longer entry
        # takes the row away from terminals that have it today — while the pool
        # ceiling moved 17 -> 18 once for the transcript-scroll pair above.
        # Everything else still takes a slot from the pool rather than adding
        # one.
        _t(tui_welcome.tip_classification_off()),
        _t(tui_welcome.tip_classification_login()),
        # THE MESH'S OWN ENTRY, and it TOOK A SLOT rather than adding one: both
        # budgets were spent before it (see the note above). Which slot, and why.
        #
        # The retired entry is `lop detects terminal or multiplexer, then picks
        # placement` — the placement cluster's third member, and the only entry in
        # the pool whose subject is the MECHANISM rather than something a person
        # does, names or changes. What that costs is recorded here rather than
        # glossed: the clause also carried the cluster's capability-shaped
        # reassurance ("not cmux-only"), which is why
        # `test_fork_tips_cover_commands_and_settings` used to assert it — that test
        # now asserts the two survivors, its docstring says where the third clause
        # went, and the loss itself was judged ACCEPTABLE at review round 1 rather
        # than defended here. Everything the cluster ACTS on survives: the setting's
        # route (`TIPS[9]`) and the multiplexer case that needs the other spelling
        # (`TIPS[10]`) are the two facts a reader can use, and the clause that went
        # was the one the rotation could do nothing with.
        #
        # The classification entry could NOT have been the one retired, and the
        # reason is worth stating precisely because the first draft of this note got
        # it wrong (review round 1, MINOR 1): the pinned 59-cell floor is TIED, not
        # owned. `lop config edit classification.auto false turns hints off` measures
        # 57 cells of content, but so does `TIP_SETUP`, and both paint 59 — so
        # retiring either leaves the other holding the floor at 59 and the number
        # would not have moved. The floor cannot justify this retirement at all; the
        # CONTENT argument below carries it on its own, which is what the pool's own
        # test ("no second discovery route") is for.
        #
        # The remaining alternatives were each worse for a reason already written
        # down in this file: the keyed entries earn their slots because a remappable
        # key has no picker, unlike every slash command in the pool; and retiring
        # another SLASH tip would take away a headline command's only passive
        # advertisement, which is the class this entry is joining rather than
        # leaving — the mesh is the one slash family whose existence nothing else in
        # the app states.
        #
        # The cluster keeps its ring positions: `TIPS[9]` and `TIPS[10]` are
        # untouched, and this entry is appended at the END of the literal group,
        # which is the placement rule the classification pair above already records
        # — nothing before it moves.
        #
        # WHY THE MESH EARNS ONE, by the pool's own test: it is a capability with no
        # second discovery route. Nothing else in the app says it exists until you
        # are already in a network — the sidebar paints its first `↗` row only once a
        # peer does, and `/network` is a word you must know in order to type — so a
        # device that has never paired has no surface that mentions pairing, while
        # this row is the one thing every launch crosses.
        #
        # IT IS A COMMAND, like the rest of the slash group, and it names the FIRST
        # step rather than describing the feature: the panel `/network new <name>`
        # opens carries the rest of the path (create → invite → join, and which
        # device runs which) in its own empty state, so this row's whole job is to
        # get a person there. The command is real: `_cmd_network`'s `new` arm takes
        # the whole tail as the network's name.
        #
        # WIDTH: 55 cells of content, 57 painted — under the 57-cell content budget
        # the two 59-painted entries set, so the threshold does not move (measured,
        # not estimated).
        #
        # AND IT IS THE PINNED OPENING TIP ON A DEVICE THAT HAS NEVER PAIRED (UX
        # round 1, U1). As the pool's entry alone it was not discoverable: the ring
        # opens on `TIPS[0]`, this sentence sits at index 13 of 17, and the first tick
        # jumps to a DRAWN resume point — measured on the real splash, the mesh's only
        # passive advertisement arrived at 72.1 s of a focused idle frame, worst case
        # 204 s, and a user who submits their first prompt sees exactly one tip and
        # never reaches it at all. The remedy is the mechanism that already exists
        # twice: :data:`TIP_SETUP` for first-run and :data:`TIP_PASTE` for the
        # Terminal.app population (`ctrl+v` there, which is the same "reaches ~100% of
        # a stranded population on their first frame, 0% of everyone else" rule).
        # A device in NO mesh is the third stranded population, and the only one whose
        # feature nothing else in the app states.
        TIP_MESH,
        # The KEYED entries. Held as templates in the pool and substituted at
        # render (`_resolve_tip`), which is what keeps them true after a remap —
        # a literal chord here would become a lie the moment the user changed it,
        # on the one screen a first-run user reads word for word. The `{key}`
        # spelling is deliberate: an entry with no field is an ordinary tip and
        # passes through untouched, so the pool stays one list rather than two.
        *(template for template, _ in KEYED_TIPS),
    )


TIPS: tuple[str, ...] = _tips()

#: The tip the SETUP state opens on, in place of the pinned ``TIPS[0]``. The
#: rotation normally pins its first entry to ``/resume`` on the argument that
#: resumption is the question a RETURNING user arrives with (see the pool doc
#: above) — but the setup state is the definitional non-returning user, with no
#: prior sessions to resume, so the most-read row would advertise a command that
#: does nothing for them (D4). Once a session exists the rotation resumes into
#: the normal ring, so this only replaces the opening frame.
TIP_SETUP = _t(tui_welcome.tip_setup(login=RECOMMENDED_LOGIN.title()))

#: The tip a Terminal.app launch opens on, in place of the pinned ``TIPS[0]``.
#:
#: ``ctrl+v`` is the ONLY way to attach an image in a terminal that does not
#: implement the kitty keyboard protocol: ``Cmd+V`` delivers zero bytes, so
#: the app never runs a line of code and cannot teach the key at the moment
#: it fails. After the composer placeholder was retired (#427) that population
#: had no ambient discovery path at all — ``/help`` documents the chord, but
#: a user whose ``Cmd+V`` silently did nothing has no reason to look it up
#: (#430). Pinning the existing ``ctrl+v`` pool entry as the OPENING tip
#: (the same mechanism :data:`TIP_SETUP` already uses for first-run) reaches
#: ~100% of stranded users on their first frame and 0% of everyone else.
#:
#: Detection is from ``TERM_PROGRAM``, never from a capability query: stdin
#: belongs to Textual's input loop while the app is running, and the markers
#: are injected by the emulator at spawn. See :func:`terminals.is_apple_terminal`.
#: Setup still wins when both apply: a first-run Terminal.app user needs
#: ``/login`` more than they need paste. The sentence itself lives above as
#: :data:`TIP_PASTE` so the pool and the pin cannot drift.

#: The tip's prefix: the app's own `info` glyph, the mark every quiet one-line
#: receipt in the transcript already carries (D14). A word — `tip:` — would cost
#: five cells of the sentence to label a line whose tone already says what it is,
#: and the mandate takes structure from symbols rather than prefixes.
TIP_GLYPH = NOTICE_GLYPHS["info"]

#: Seconds one tip is held before the next takes its place.
#:
#: The splash is glanced at, not read: the row has to hold long enough that it
#: is never mid-sentence when the eye lands on it, and turn over often enough
#: that a user composing a first prompt meets more than one. Under about 8 s the
#: line changes while it is still being read, and — worse — a text change inside
#: the peripheral field pulls focus off the input the user is typing into. Over
#: about 15 s a short session only ever sees the first entry, which makes the
#: pool pointless. 12 s splits that band, and is not a whole multiple of the
#: mark's 4.8 s glow cycle (12 / 4.8 = 2.5), so the two motions never fall into
#: step and start reading as one animation.
TIP_ROTATE_INTERVAL_S = 12.0


#: Narrowest width that gets a tip at all.
#:
#: Below this the row holds a command and a word or two of its reason, which is
#: a fragment rather than a tip — the same judgement :func:`_hint_lines` makes
#: when it drops to keys only. The threshold is a WIDTH and never the current
#: tip's own length: presence has to be the same answer for every entry in the
#: pool, or the block would gain and lose a row as it rotated. See
#: :func:`_tip_lines`.
#:
#: DERIVED from the pool, not chosen. A hand-picked 32 admitted the row and then
#: handed it to the shared ellipsis pass, so every terminal from 32 to 55 cells
#: read `· /resume picks up a recent ses…` — exactly the fragment this constant
#: exists to refuse, and a number that silently went stale the first time a tip
#: was reworded. Measured against the LONGEST entry, so the widest tip in the
#: pool is the one that decides, and the invariant holds by construction.
#: Narrowest width that gets a tip at all — see the block comment above the
#: original definition; the keyed entries are measured at their WORST-CASE key
#: so the answer stays a function of terminal width alone.
def _tip_min_width() -> int:
    """The pool's width budget — the single expression behind the binding.

    Narrowest width that gets a tip at all; the keyed entries are measured at
    their WORST-CASE key so the answer stays a function of terminal width
    alone. The locale refresh (:func:`_reload_copy`) re-runs THIS builder
    (round-1 F2: it was the one value mirrored rather than built).
    """
    return max(
        *(cell_len(f"{TIP_GLYPH} {tip}") for tip in (*TIPS, TIP_SETUP, TIP_PASTE)),
        *(
            cell_len(f"{TIP_GLYPH} {template.format(key='x' * KEY_BUDGET_CELLS)}")
            for template, _ in KEYED_TIPS
        ),
    )


TIP_MIN_WIDTH = _tip_min_width()

#: Warning body without its remedy, for widths that cannot hold the full
#: `— /login <provider>` tail. A half-printed command is worse than none: the
#: FACT is what must survive, the remedy is what may be dropped.
WARNING_SHORT = _t(tui_welcome.status_login_required_short())


def _reload_copy() -> None:
    """Re-materialise every catalogued module constant after a locale move.

    ``local_operator.i18n.text`` runs registered re-materialisers when the
    process's ACTIVE locale changes — the ``/language`` command, the config
    watcher, and boot all move it through ``set_active_locale``. Only
    CONSTANTS need an entry here: everything the splash and the band resolve
    per frame (``_status_rows``, :func:`setup_step_line`, the band's
    per-render strings) reads the active locale at each call and follows on
    its own.

    The composites go through their builders — each value's single
    expression, so this function and the import-time bindings cannot drift:
    the pools via ``_tips``/``_keyed_tips``/``_hints``/``_hints_setup``, the
    keyed-tip lookup via :func:`_keyed_by_template`, and the width budget via
    :func:`_tip_min_width` (round-1 F2: the budget used to be the only mirror
    without one; the keyed-tip map was this wave's addition — the live-switch
    literal ``{key}`` it fixes). The scalar assignments below mirror the
    one-line definitions above; the live-locale tests pin each one against
    the fixture catalogue, so a mirror that went stale fails loudly rather
    than half-translating the splash.
    """
    global MODEL_PENDING, MODEL_SETUP, HINTS, HINTS_SETUP, HINT_KEY_WIDTH_TIGHT
    global KEYED_TIPS, TIP_PASTE, TIP_MESH, TIPS, TIP_SETUP, TIP_MIN_WIDTH, WARNING_SHORT
    global _KEYED_BY_TEMPLATE
    MODEL_PENDING = _s(tui_status.model_connecting())
    MODEL_SETUP = _s(tui_status.model_setup())
    TIP_PASTE = _t(tui_welcome.tip_paste())
    TIP_MESH = _t(tui_welcome.tip_mesh())
    HINTS = _hints()
    HINTS_SETUP = _hints_setup()
    HINT_KEY_WIDTH_TIGHT = max(cell_len(key) for key, _ in HINTS) + 1
    KEYED_TIPS = _keyed_tips()
    _KEYED_BY_TEMPLATE = _keyed_by_template()
    TIPS = _tips()
    TIP_SETUP = _t(tui_welcome.tip_setup(login=RECOMMENDED_LOGIN.title()))
    TIP_MIN_WIDTH = _tip_min_width()
    WARNING_SHORT = _t(tui_welcome.status_login_required_short())


register_refresh(_reload_copy)

#: Drop priorities for the status rows. Rows are shed lowest-first when the
#: terminal is too short for all of them, so the credential warning — the
#: only row that changes what the user must DO next — is the last one
#: standing. The pre-emptive quota advisory is one step less foundational
#: than the login warning (a send MAY be refused, versus not being able to
#: send at all) and one step more actionable than news, so it sheds after
#: the notice and before the login warning. A harness notice (quota
#: fallback) is a fact rather than an action: you can still type, just on a
#: different model, so it sheds one step earlier. An optional update row is
#: news, not an action that unblocks typing, so it sheds before both.
_PRIORITY_VERSION = 0
_PRIORITY_CWD = 1
_PRIORITY_MODEL = 2
_PRIORITY_UPDATE = 3
_PRIORITY_NOTICE = 4
_PRIORITY_QUOTA = 5
_PRIORITY_WARNING = 6


@dataclass(frozen=True)
class WelcomeInfo:
    """The session facts the view reports. Frozen so the widget can compare
    two snapshots with ``==`` and repaint only on a real change."""

    version: str = ""
    model_label: str = ""
    #: The resolved ``ModelInfo.name`` for the label above, "" when unknown.
    #: Carried so this frame names the model the way the band six rows below it
    #: does. The two are REQUIRED to agree: D10 records the defect where the
    #: splash printed `openrouter/deepseek/deepseek-…` while the band printed
    #: `deepseek-chat-v3.1`, so one app answered "which model" with opposite
    #: halves of one string. Showing a display name in one place and a selector
    #: in the other is the same defect in a new costume.
    model_name: str = ""
    cwd: str = ""
    #: Provider id with no stored credential, or ``None``. Populated only when
    #: the answer is *known* to be "no credential" — see
    #: :func:`session_welcome_info`.
    missing_credential: str | None = None
    #: A harness notice that arrived while the splash is still the empty
    #: state — a quota fallback, a provider that is missing. The conversation
    #: has not started, so this lives ON the splash rather than retiring it
    #: for an empty message view. Latest one only: the splash is one row, and
    #: stacking would shove the lockup the way a transcript notice already
    #: does. ``None`` when nothing has been announced.
    notice: str | None = None
    #: The KIND of ``notice``, so the row can wear its own ink (design round 2,
    #: M2). The splash painted every notice in the warning treatment — amber
    #: body, ``!`` glyph — which made the login receipt (``✓ Connected to
    #: Radient — opening Aida…``) announce success in the colour of a problem,
    #: with an ``!`` in front of its own ``✓``. Defaults to ``"warning"``
    #: because that is what every non-receipt notice is at the source
    #: (``ModelConfigurer._notice`` defaults to it) and what a hand-built
    #: dataclass — an embedding host, the welcome tests — has always painted.
    notice_kind: str = "warning"
    #: PyPI version strictly newer than the installed distribution, or
    #: ``None``. A new field rather than overwriting ``notice``: that slot
    #: is the quota fallback, and an update probe must not hide a failover.
    #: Absent when current — the row is not reserved.
    update_available: str | None = None
    #: The pre-emptive no-quota advisory for the session's own provider, or
    #: ``None``. Computed cached-only (see
    #: :func:`local_operator.tui.quota_notice.quota_notice_line`) from the row
    #: the usage warmer maintains; rendered one row above the credential
    #: warning, because both are amber actionable facts and the warning keeps
    #: its place as the last row standing.
    quota_notice: QuotaNoticeLine | None = None
    #: First-run SETUP state: the app opened with nothing configured so the user
    #: can `/login` from here (see ``app._enter_setup_state``). It changes what
    #: the empty splash SAYS — the model row's idle word, the affordance the
    #: hint table leads with, and which tip opens the rotation — so the screen
    #: reads as "you need to act" rather than "a session is still booting".
    setup: bool = False
    #: Her configured display name for the setup table's "then … says hello"
    #: row, or ``None`` when she is disabled (the row is dropped).
    aida_name: str | None = None


def _cwd_or_empty() -> str:
    """The working directory, or "" once it has been deleted.

    ``os.getcwd()`` raises after the directory the TUI started in is removed (a
    deleted git worktree is the common case), and this runs on the welcome
    poll, so an unguarded call ended the whole app. An empty cwd renders as no
    cwd row, which is the truth.
    """
    try:
        return os.getcwd()
    except OSError:
        return ""


def app_version() -> str:
    """Installed distribution version, or ``""`` when it cannot be read.

    Running from a source tree without an installed distribution is normal
    during development, and a missing version is not worth a traceback on the
    first frame — the row is simply omitted.
    """
    try:
        return package_version("local-operator")
    except PackageNotFoundError:
        return ""


def session_welcome_info(
    session: Any | None,
    providers: Any | None,
    *,
    notice: str | None = None,
    notice_kind: str = "warning",
    setup: bool = False,
    update_available: str | None = None,
) -> WelcomeInfo:
    """Snapshot the facts the welcome view shows.

    Takes the session and provider facade rather than the app so the whole
    gathering step lives here instead of leaking into ``app.py``. ``notice``
    is the one fact that is NOT a session property — it is a harness
    announcement the app is holding while the splash is still up — so it is
    handed in rather than re-derived.

    The credential question is ``is_usable``, not ``has_any_credential``. A key in
    the ENVIRONMENT is what the stream-time cascade resolves, so a session started
    that way runs perfectly — and the narrower check told those users "not logged in
    — /login openrouter" on the first screen, pointing them at a login they do not
    need and cannot usefully perform.

    Every read here is defended. ``model_label`` touches a session that may be
    mid-teardown, the credential check touches the store on disk, and the quota
    notice fans out over the usage cache, the auth store and the catalogue; any
    raising here would take down the app's very first render. A failed read
    degrades to *no warning* rather than to a false alarm: telling a correctly
    configured user they are logged out — or out of credit — is worse than
    staying quiet.
    """
    label = ""
    name = ""
    if session is not None:
        try:
            label = session.model_label or ""
            # Same defended read and the same `getattr`-tolerated spec shape the
            # band uses: an embedding host's session may expose neither.
            name = str(getattr(getattr(session, "model", None), "display_name", "") or "")
        except Exception:
            label = ""
            name = ""
    # The provider is the first segment of the model label, the same convention
    # /model uses to detect a provider switch.
    provider = label.partition("/")[0]
    missing: str | None = None
    if provider and providers is not None:
        try:
            if not providers.is_usable(provider):
                missing = provider
        except Exception:
            missing = None
    # The quota advisory answers "is there definite, fresh evidence this
    # provider is empty" — cached-only, never a fetch on a paint path (see
    # ``tui/quota_notice``). Its own read is attempted on every snapshot; it
    # returns None for every state that must show nothing.
    quota: QuotaNoticeLine | None = None
    if providers is not None:
        try:
            quota = quota_notice_line(session, providers)
        except Exception:  # noqa: BLE001 — same degradation as the reads above
            quota = None
    return WelcomeInfo(
        version=app_version(),
        model_label=label,
        model_name=name,
        cwd=_cwd_or_empty(),
        missing_credential=missing,
        quota_notice=quota,
        notice=notice or None,
        notice_kind=notice_kind,
        # No update row in the setup state (audit D8): the first screen a new
        # install shows has one job, and "latest is vX — /update" competes with
        # the sign-in line for a user who just installed the latest.
        update_available=(update_available or None) if not setup else None,
        setup=setup,
        aida_name=_aida_name() if setup else None,
    )


def _aida_name() -> str | None:
    """Her live display name, or ``None`` when she is disabled. Never raises."""
    try:
        from local_operator import aida
        from local_operator.aida import naming

        if not aida.enabled():
            return None
        return naming.display_name()
    except Exception:  # noqa: BLE001 — decoration on the first frame
        return None


def _shorten_home(path: str) -> str:
    """Collapse ``$HOME`` to ``~`` (the shell's own shorthand for the same)."""
    home = str(Path.home())
    if path == home:
        return "~"
    prefix = home + os.sep
    if path.startswith(prefix):
        return "~" + os.sep + path[len(prefix) :]
    return path


def _fit_tail(text: str, width: int) -> str:
    """Truncate from the LEFT, keeping the tail.

    Only used for the working directory: the leaf directory is the part that
    identifies "where am I", so a path too long for the terminal must lose its
    root, not its name.
    """
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    kept = text
    while kept and cell_len(kept) > width - 1:
        kept = kept[1:]
    return "…" + kept


#: A URL's introducer, left dangling when the URL under it is dropped
#: (``…, or open``, ``…, visit``, ``…:``). Bounded to the verbs a link is
#: actually introduced with — this finishes a clipped sentence, it does not
#: parse grammar.
_INTRO_TAIL_RE = re.compile(r"(?:,|;)?\s*(?:or|and)?\s*(?:open|visit|see)\s*$", re.IGNORECASE)


def _drop_dangling_intro(head: str) -> str:
    """Strip a URL introducer the URL's removal left dangling.

    ``…verification email, or open`` → ``…verification email``. Also drops the
    punctuation an introducer can end on, so a clipped row never stops on a
    comma that introduces nothing.
    """
    head = head.rstrip()
    while True:
        trimmed = _INTRO_TAIL_RE.sub("", head).rstrip(",;:—- ")
        if trimmed == head:
            return head
        head = trimmed


def _clip_whole_url(row: str, width: int) -> str:
    """Clip ``row`` to ``width`` without ever printing a partial URL.

    The final truncation pass keeps a row's head and marks the loss with an
    ellipsis — right for prose, wrong for a row whose tail CARRIES a URL:
    ``…, or open https://cons…`` is half an address nobody can open and a word
    nobody can read (design round 1, D2; QA Q2 measured it across content
    widths 181–227). When the cut would land inside a URL, the row is cut at
    the URL's start instead and the dangling introducer goes with it — the
    same WHOLE-drop the appended URL gets in ``_status_rows``. Rows without a
    URL, and rows that fit, come back untouched. The cut is a cell position,
    not a character index: an em dash is one cell.
    """
    if width <= 1 or cell_len(row) <= width:
        return row
    cut = width - 1  # the cells a trailing ellipsis leaves for the text
    for match in _URL_START_RE.finditer(row):
        start = match.start()
        end = start + len(_trim(row[start : _body_end(row, start)]))
        if cell_len(row[:start]) < cut < cell_len(row[:end]):
            return f"{_drop_dangling_intro(row[:start])}…"
    return row


def _center(line: Text, width: int) -> Text:
    """Left-pad ``line`` so it sits centered in ``width``."""
    pad = (width - cell_len(line.plain)) // 2
    if pad <= 0:
        return line
    out = Text(" " * pad, no_wrap=True)
    out.append_text(line)
    return out


def _center_blocks(groups: list[list[Text]], width: int) -> list[list[Text]]:
    """Center SEVERAL groups on one shared left edge, block by block.

    Each group keeps its own internal alignment; what is shared is the pad, taken
    from the widest line across all of them. Centring each line on its own width
    produced a diamond of four ragged edges — un-designed, on the first frame
    every user sees — and centring each BLOCK on its own width merely moved the
    problem up a level: the status stack and the hint stack landed on different
    columns, and the offset even changed sign with the length of the model label.

    It also removes a visible twitch: ``model_label`` starts as ``connecting…``
    (12 cells) and resolves to as many as 38, so the row used to re-centre and
    re-widen a second into every boot. The pad is set by the widest line, so the
    stack holds still.
    """
    lines = [line for group in groups for line in group]
    if not lines:
        return groups
    block = max(cell_len(line.plain) for line in lines)
    pad = max(0, (width - block) // 2)
    if pad == 0:
        return groups
    out: list[list[Text]] = []
    for group in groups:
        padded_group: list[Text] = []
        for line in group:
            padded = Text(" " * pad, no_wrap=True)
            padded.append_text(line)
            padded_group.append(padded)
        out.append(padded_group)
    return out


def _logo_lines(width: int, *, flush: bool = False, mark_color: str | None = None) -> list[Text]:
    """The logo lockup at whichever width tier ``width`` allows.

    - ``>= LOGO_FULL_MIN_WIDTH`` (27): the mark, a blank row, then the
      letterspaced wordmark — a small dense mark over a wide open name.
    - ``>= MARK_WIDTH``: the mark directly over the plain wordmark, flush,
      because a lockup without the width to be loose should not pretend.
    - narrower: the plain wordmark alone, which the caller then truncates.

    ``flush`` drops the row of air in the wide tier. It is a HEIGHT
    concession, not a width one: on a short terminal the choice is between a
    tighter lockup and no mark at all, and one row of air is not worth the
    product's own identity. The caller escalates to it before shedding sections.

    ``mark_color`` overrides the mark's resting tint with one frame of the glow
    (:func:`mark_pulse_color`). It is a colour and not a phase
    so this stays a pure function of what it is handed — the clock lives in
    :class:`WelcomeView`, and geometry never depends on it either way.
    """
    # `dim`, not `muted`. The intended hierarchy is a compact mark UNDER a wide
    # open name, but the mark is ten rows of solid block glyphs against a
    # wordmark of one row, so one ramp step could not overcome the area
    # difference and the eye landed on the blocks first. Two steps down makes
    # them read as a watermark behind the name. The glow lifts a third of a step
    # UP from this value and always returns to it, so the hierarchy holds at
    # every phase — the mark is never brighter than the wordmark it sits behind.
    mark_style = Style(color=mark_color or theme_mod.semantic_color("dim"))
    word_style = Style(color=theme_mod.semantic_color("fg"))
    mark = [_center(Text(row, style=mark_style, no_wrap=True), width) for row in LOGO_MARK]
    if width >= LOGO_FULL_MIN_WIDTH:
        spaced = _center(Text(WORDMARK_SPACED, style=word_style, no_wrap=True), width)
        return [*mark, spaced] if flush else [*mark, Text(""), spaced]
    plain = _center(Text(WORDMARK, style=word_style, no_wrap=True), width)
    if width >= MARK_WIDTH:
        return [*mark, plain]
    return [plain]


def _status_rows(info: WelcomeInfo, width: int) -> list[tuple[int, Text]]:
    """Status rows as ``(drop priority, line)``, in render order.

    Values carry no labels: a leading ``v``, a ``/``-separated spec and a
    leading ``~/`` each say what they are, and a label column here would
    duplicate the hints' two-column shape one blank row below.
    """
    dim = Style(color=theme_mod.semantic_color("dim"))
    muted = Style(color=theme_mod.semantic_color("muted"))
    warn = Style(color=theme_mod.semantic_color("warning"))
    #: The informational notice ink (M2): the same green the transcript's
    #: notice block tints a success/info/note row with, so one statement has
    #: one colour wherever it lands.
    ok = Style(color=theme_mod.semantic_color("success"))

    rows: list[tuple[int, Text]] = []
    if info.version:
        rows.append((_PRIORITY_VERSION, Text(f"v{info.version}", style=dim, no_wrap=True)))
    # Always drawn, placeholder and all: a row that appears the instant the
    # session boots would shift the whole block a line while the user reads it.
    #
    # Reduced the way the STATUS BAND reduces it, at BOTH steps — the display
    # name first, its compact form when that does not fit — rather than letting
    # the final truncation pass keep the head. The two disagreeing is a shipped
    # defect this app has already had once: the splash printed
    # `openrouter/deepseek/deepseek-…` while the band six rows below printed
    # `deepseek-chat-v3.1`, so one app answered "which model" with opposite
    # halves of the same string (D10). A display name in the band beside a raw
    # selector here would be that defect again.
    # With no model resolved yet the word depends on WHY there is no model. In
    # the first-run setup state the app is deliberately parked waiting on the
    # user, so the row says `setup` (the same word the band shows) rather than
    # `connecting…`, which would claim a session is being awaited when none is
    # (D1). Only outside setup is `connecting…` the truth.
    if info.model_label:
        label = format_model_label(info.model_label, short=False, name=info.model_name)
    elif info.setup:
        label = MODEL_SETUP
    else:
        label = MODEL_PENDING
    # Guarded on `info.model_label`, not on the width alone: with no session yet
    # `label` is the `MODEL_PENDING` sentinel while `info.model_label` is "", and
    # shortening "" returns "" — so below 11 columns (`cell_len("connecting…")`)
    # the row was REPLACED by an empty string instead of reduced. A very narrow
    # terminal is exactly where the splash's one-word model row earns its place.
    if info.model_label and cell_len(label) > width:
        label = format_model_label(info.model_label, short=True, name=info.model_name)
    rows.append((_PRIORITY_MODEL, Text(label, style=muted, no_wrap=True)))
    if info.cwd:
        shown = _fit_tail(_shorten_home(info.cwd), width)
        rows.append((_PRIORITY_CWD, Text(technical_display(shown).plain, style=dim, no_wrap=True)))
    if info.update_available:
        # Same glyph/tint as the other ``!`` rows. The command is never
        # HALF-printed — a ``/upd…`` is an instruction nobody can follow — but
        # it is also never silently dropped for one locale when the other keeps
        # it at the same width (design round 1, D2). The sentence WRAPS instead:
        # every row is whole, and ``/update`` survives in both languages.
        glyph = NOTICE_GLYPHS["warning"]
        record = _record(tui_welcome.status_update(version=info.update_available))
        # The glyph stays OUTSIDE the projection, exactly as the notice row
        # prefixes its own: inside an RLI it resolves to the RIGHT edge (the
        # M-2 class of defect), where a status marker belongs at the left.
        wrapped = wrap_cells(record.text, max(1, width))
        if cell_len(wrapped[0]) + cell_len(glyph) + 1 > width:
            # Only the FIRST line pays for the glyph; the tail keeps the row.
            head = wrap_cells(record.text, max(1, width - (cell_len(glyph) + 1)))
            wrapped = (
                [head[0], *wrap_cells(" ".join(head[1:]), max(1, width))] if len(head) > 1 else head
            )
        islands = tuple(literal for literal in (info.update_available, "/update") if literal)
        for index, line in enumerate(wrapped):
            # Project AFTER the fold: a line that ends mid-isolate paints an
            # unmatched delimiter and lets the terminal re-order the rest of
            # the screen (design round 1, D2 + review R1-2).
            painted = localized_display(
                line,
                source_locale=record.source_locale,
                technical_literals=islands,
            ).plain
            if index == 0:
                painted = f"{glyph} {painted}"
            rows.append((_PRIORITY_UPDATE, Text(painted, style=warn, no_wrap=True)))
    if info.notice:
        # KIND-AWARE GLYPH AND INK (design round 2, M2). This row used to paint
        # EVERY notice in the warning treatment — amber, `!` — so the login
        # receipt (`✓ Connected to Radient — opening Aida…`) announced the
        # transition into Aida in the colour of a problem, with an `!` in front
        # of its own `✓`. The kind now picks both: the ambiguous kinds keep the
        # warning ink and its `!`, and the informational kinds (info/note/
        # success) paint in the success green the transcript's notice block
        # already uses for them (NOTICE_GLYPHS / `NoticeKind`, D14).
        # The glyph is added only when the text does not already LEAD with it,
        # because the receipt carries its own `✓` — prefixing here would print
        # `✓ ✓ Connected…`.
        #
        # Clipped from the RIGHT (`no_wrap`): the head names the condition
        # (`anthropic quota low`) and a notice is a FACT rather than a command,
        # so a partly-printed tail is still readable — unlike the login
        # warning below, which drops its `/login …` remedy WHOLE rather than
        # print an instruction nobody can follow.
        glyph = NOTICE_GLYPHS.get(info.notice_kind, NOTICE_GLYPHS["info"])
        style = warn if info.notice_kind in ("warning", "error") else ok
        from local_operator.i18n.text import active_locale
        from local_operator.tui.i18n_status import strip_display_controls

        raw_notice = strip_display_controls(info.notice)
        has_glyph = raw_notice.startswith(glyph)
        plain_body = raw_notice[len(glyph) :].lstrip() if has_glyph else raw_notice
        login_cmd: str | None = None
        if "/login " in plain_body:
            _, _, after_login = plain_body.rpartition("/login ")
            token_match = re.match(r"[A-Za-z0-9._-]+", after_login)
            if token_match is not None:
                login_cmd = f"/login {token_match.group(0)}"
        has_rtl = any("\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f" for ch in plain_body)
        from local_operator.i18n.resolve import RTL_LOCALES

        source_locale = active_locale()
        is_rtl = has_rtl and source_locale in RTL_LOCALES
        if login_cmd is not None or is_rtl:
            # Wrap actionable `/login <id>` and RTL notices with `/login <id>`
            # as an unbreakable atom and apply RTL bidi isolation PER LINE
            # after wrapping so narrow terminals neither clip the command nor
            # split RLI/LRI/PDI pairs across rows (D-2).
            from local_operator.i18n.display import isolated_status_text
            from local_operator.i18n.messages import RenderedMessage
            from local_operator.tui.provider_state import trailing_command_spans
            from local_operator.tui.widgets.transcript import _wrap_notice_atoms

            prefix_cells = cell_len(f"{glyph} ")
            wrap_budget = max(1, width - prefix_cells)
            atoms = (login_cmd,) if login_cmd else ()
            wrapped_notice = _wrap_notice_atoms(plain_body, wrap_budget, atoms) or [plain_body]
            for index, line in enumerate(wrapped_notice):
                painted = line
                if is_rtl and cell_len(line) <= wrap_budget:
                    if any("\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f" for ch in line):
                        spans = trailing_command_spans(line, login_cmd) if login_cmd else ()
                        rec = RenderedMessage(text=line, source_locale=source_locale)
                        try:
                            painted = isolated_status_text(rec, spans)
                        except ValueError:
                            painted = f"\u2067{line}\u2069"
                if index == 0:
                    painted = f"{glyph} {painted}"
                rows.append((_PRIORITY_NOTICE, Text(painted, style=style, no_wrap=True)))
        else:
            body = raw_notice if has_glyph else f"{glyph} {raw_notice}"
            rows.append((_PRIORITY_NOTICE, Text(body, style=style, no_wrap=True)))
    if info.quota_notice is not None:
        # The pre-emptive no-quota advisory, in the same amber family as the
        # login warning below it. The sentence is the verdict's own (never
        # authored here); the URL is the remedy the TUI cannot click, so it
        # trails the sentence and is dropped WHOLE when the row cannot hold
        # it — a half-printed address is a link nobody can open, the same
        # rule `/login <provider>` follows. A URL INSIDE the sentence (the
        # Radient copy) gets the same WHOLE-drop via `_clip_whole_url`: its
        # tail goes rather than being cut mid-address (design round 1, D2).
        # When the sentence alone overflows, the final truncation keeps its
        # head: that names the condition.
        glyph = NOTICE_GLYPHS["warning"]
        quota = info.quota_notice
        body = f"{glyph} {quota.text}"
        if quota.url is not None and cell_len(f"{body} {quota.url}") <= width:
            body = f"{body} {quota.url}"
        body = _clip_whole_url(body, width)
        rows.append((_PRIORITY_QUOTA, Text(body, style=warn, no_wrap=True)))
    if info.missing_credential:
        # The single most common first-run failure, so it is spelled as the
        # command that fixes it. `!` is the app's warning glyph (D14). When the
        # remedy does not fit, the fact is kept and the command dropped whole —
        # a half-printed `/logi…` is an instruction the user cannot follow.
        glyph = NOTICE_GLYPHS["warning"]
        body = f"{glyph} {_t(tui_welcome.status_login_required(provider=info.missing_credential))}"
        if cell_len(body) > width:
            body = f"{glyph} {WARNING_SHORT}"
        rows.append((_PRIORITY_WARNING, Text(body, style=warn, no_wrap=True)))
    return rows


def _hint_lines(width: int, *, setup: bool = False, aida_name: str | None = None) -> list[Text]:
    """Hint rows, left-aligned to a shared key column, block-centered.

    Centering each row independently would ragged the key column; the rows are
    a table, so the TABLE is what gets centered.

    ``setup`` swaps in the first-run table (:data:`HINTS_SETUP`), whose leading
    row teaches ``/login`` — the one command the setup state exists to teach and
    the affordance the notice line drops first at narrow widths (D3) — and, when
    she is enabled, PREPENDS the three-step checklist (:func:`setup_step_line`,
    design round 1's D1). The checklist is a plain line rather than a table row
    because it has no key to type: it says what happens, which is the half a
    list of typeable keys cannot answer.

    Three width tiers, because the alternative — letting the final truncation
    pass eat the descriptions — turns "command picker" into "command pi…",
    which costs a row and teaches nothing:

    1. the roomy key column,
    2. the tight key column (longest key plus one space),
    3. keys only, which still names every affordance the user can try.
    """
    hints = setup_hint_rows(aida_name) if setup else HINTS
    # The checklist is composed HERE rather than by the caller so the line
    # above the table and the table's own width tiers are measured against the
    # same column arithmetic the block is painted into.
    step_line = setup_step_line(width, aida_name) if setup else None
    steps = [step_line] if step_line is not None else []
    # The same tint pair the PICKER uses for name/description (fg over muted),
    # not a step quieter. These rows are a preview of the picker — one of them
    # literally says "/  command picker" — and rendering the identical
    # key-then-description shape a full ramp step apart three rows away read as
    # two products' help text pasted together (D13).
    key_style = Style(color=theme_mod.semantic_color("fg"))
    desc_style = Style(color=theme_mod.semantic_color("muted"))

    longest_key = max(cell_len(key) for key, _ in hints)
    tight_column = max(HINT_KEY_WIDTH_TIGHT, longest_key + 1)
    key_column = 0
    for candidate in (HINT_KEY_WIDTH, tight_column):
        # ``ljust`` adds no separator when a key already fills the column. Skip
        # that tier rather than painting its description directly after the key.
        if candidate <= longest_key:
            continue
        block = max(candidate + cell_len(desc) for _, desc in hints)
        if block <= width:
            key_column = candidate
            break
    # UNPADDED, on purpose. The caller pads this block and the status block from
    # one shared width, so the splash has a single left edge below the wordmark.
    # Each block centring on its own widest member put the two on different
    # columns, and the offset changed sign with the length of the model label —
    # the same ragged-edge effect that was removed from inside the status stack,
    # surviving one level up.
    if not key_column:
        return steps + [
            Text(technical_display(key).plain, style=key_style, no_wrap=True) for key, _ in hints
        ]

    lines: list[Text] = list(steps)
    for key, desc in hints:
        line = Text(no_wrap=True)
        line.append(technical_display(key.ljust(key_column)).plain, style=key_style)
        line.append(desc, style=desc_style)
        lines.append(line)
    return lines


def _keyed_by_template() -> dict[str, str]:
    """``template -> binding id`` for the keyed pool entries, so the renderer
    can recognise one without re-scanning :data:`KEYED_TIPS` per frame.

    A builder like every other composite in this module: :func:`_reload_copy`
    re-runs it when the active locale moves. Without that re-run the map kept
    the previous locale's templates and :func:`_resolve_tip` fell through to
    the raw body — the splash painted a literal ``{key}`` after a live
    ``/language`` switch until restart (wave-1 regression).
    """
    return {template: binding_id for template, binding_id in KEYED_TIPS if binding_id is not None}


_KEYED_BY_TEMPLATE: dict[str, str] = _keyed_by_template()


def _resolve_tip(body: str) -> str:
    """Substitute the CURRENT key into a keyed tip; pass anything else through.

    Read from the PERSISTED config rather than from the app's binding map,
    which is not merely a convenience: measured against textual 8.2.8, the
    class ``Binding.key`` still reports the OLD key after a remap, so a tip
    built on it would confidently advertise a chord that no longer works.

    Never raises and never renders a placeholder. A config that cannot be read
    falls back to the shipped default, which is the same rule
    ``tui/settings.py`` states for every display flag — the splash is the first
    thing a user sees and must not be the thing that breaks on a bad config.
    """
    binding_id = _KEYED_BY_TEMPLATE.get(body)
    if binding_id is None:
        return body
    action = keymap_mod.BY_ID.get(binding_id)
    if action is None:
        return body
    try:
        from local_operator.config_watch import process_watcher

        values = process_watcher().values
    except Exception:  # noqa: BLE001 — no watcher: the shipped key is the truth
        values = {}
    key = keymap_mod.effective_key(action, values)
    return body.format(key=keymap_mod.format_key_display(key))


def _mesh_unpaired() -> bool:
    """Whether this device is in NO mesh at all — the membership gate on the tip.

    Read through ``capture_local()``, the panel's own disk-only reader, and on
    :attr:`NetworkLocal.unpaired`, the one place that state is defined, so the
    splash and the ``/network`` screen cannot come to different answers about what
    "unpaired" means. Both halves are deliberate: ``network_panel`` documents that
    call as safe to make synchronously on the loop (an identity file, a relay
    record, the member lists), which is what lets this row's opening frame be
    decided here rather than pushed in through the app.

    A FAILED READ IS NOT "UNPAIRED". Taking down the very first render is one
    reason — the same one the reads in :func:`session_welcome_info` are defended
    for — and the other is that the two errors are not equal: staying quiet costs
    a rotation slot, while telling a PAIRED user the mesh does not exist is
    exactly what the membership gate is for.
    """
    try:
        from local_operator.tui.widgets.network_panel import capture_local

        return capture_local().unpaired
    except Exception:  # noqa: BLE001 — an unreadable store is not "never paired"
        return False


def _tip_lines(
    width: int, index: int, *, setup: bool = False, pin_paste: bool = False, pin_mesh: bool = False
) -> list[Text]:
    """The tip at ``index``, as ONE row — or no row at all when ``width`` is tight.

    The row count is a function of ``width`` alone. That is the contract the
    whole rotation rests on: this view is content-sized and the boot layout rests
    it ON the input card, so a tip that could be one row for one entry and two
    (or none) for the next would shove the entire splash up and down the screen
    every :data:`TIP_ROTATE_INTERVAL_S`. Hence ``no_wrap`` plus the shared
    truncation pass in :func:`build_welcome_lines` rather than a wrap, and hence a
    width threshold rather than a per-tip length test.

    ``index`` is taken modulo the pool so callers can keep a monotonic counter.
    ``setup`` swaps the OPENING tip (the pinned ``index == 0`` frame every launch
    lands on) for :data:`TIP_SETUP`, so a first-run user is not pitched
    ``/resume`` with nothing to resume (D4). ``pin_paste`` does the same for
    :data:`TIP_PASTE` on a Terminal.app launch (#430): that population has no
    other ambient discovery path for ``ctrl+v``. ``pin_mesh`` does the same for
    :data:`TIP_MESH` on a device that is in NO mesh (UX round 1, U1) — the third
    stranded population, and the only one whose feature has no second route to
    discovery at all.

    THE PRECEDENCE IS SETUP, THEN MESH, THEN PASTE, and the order is a claim about
    which reader has nowhere else to go rather than about which sentence is more
    interesting. Setup wins outright: a first-run user cannot create a network
    before ``/login``. Mesh beats paste because the two pins fire on disjoint
    populations and only one of them is stranded on the frame: the paste pin's
    reader is a WORKING user — someone who pasted a screenshot into a session
    (#430) — and a device that has never paired has no session to paste into,
    while a paired Terminal.app user keeps the paste pin exactly as it was. The
    paste sentence is also the one of the three that is already IN the ring at a
    front position, so the rotation reaches it soon either way. Setup, mesh and
    paste are all one row at every width, so no pin can move the layout. Later
    rotation frames keep the normal ring.
    """
    if width < TIP_MIN_WIDTH:
        return []
    # `faint` for the glyph, `dim` for the sentence. `dim` is the quietest ink the
    # app will set a whole sentence in (it is what the version and cwd rows use,
    # at 4.55:1 on the ground); `faint` is a step below that and reserved for
    # marks and separators — legible as a bullet, not as prose. The pair puts the
    # tip under the hints' fg/muted without making it a thing the eye has to work
    # at, which is the one failure mode that would make a rotating row annoying.
    glyph_style = Style(color=theme_mod.semantic_color("faint"))
    body_style = Style(color=theme_mod.semantic_color("dim"))
    opening = index % len(TIPS) == 0
    if opening and setup:
        body = TIP_SETUP
    elif opening and pin_mesh:
        body = TIP_MESH
    elif opening and pin_paste:
        body = TIP_PASTE
    else:
        body = _resolve_tip(TIPS[index % len(TIPS)])
    line = Text(no_wrap=True)
    line.append(f"{TIP_GLYPH} ", style=glyph_style)
    line.append(body, style=body_style)
    return [line]


def build_welcome_lines(
    info: WelcomeInfo,
    width: int,
    height: int,
    *,
    mark_color: str | None = None,
    tip_index: int = 0,
    pin_paste: bool = False,
    pin_mesh: bool = False,
) -> list[Text]:
    """Render the welcome block as exactly the lines it occupies.

    Pure, so the geometry is testable without a running app. Returns at most
    ``height`` lines, none wider than ``width``, and NO padding rows: the block
    starts on its first line and ends on its last.

    ``height`` is a row BUDGET, not a canvas to fill. VERTICAL PLACEMENT IS NOT
    THIS FUNCTION'S — the boot layout rests this block on the input card
    (``Screen.boot TranscriptView { align-vertical: bottom }`` in the tcss), and
    an alignment can only place a block that reports its true size. The top pad
    this used to compute was a second opinion about the same rows: it centred the
    block in the region while the alignment put it against the card, and the two
    disagreed by half the region's spare rows.

    Height degradation sheds whole sections in a fixed order, cheapest
    concession first — see the ladder in the body, which spells out what each
    step costs the user. The rule it never breaks is that the block degrades
    gracefully: every step is one section, the credential warning is the last
    row standing, and nothing is ever half-drawn.

    ``mark_color`` tints the mark for one frame of the glow and is
    the ONLY argument that cannot change the result's shape: it reaches
    :func:`_logo_lines` and stops at a ``Style``. That is what lets
    :class:`WelcomeView` repaint a glow frame without re-measuring — see
    :meth:`WelcomeView._pulse_tick`.

    ``tip_index`` selects the rotating tip. It cannot change the shape either:
    the tip is one row at every width that draws it at all, so a rotation is a
    repaint and never a re-measure — see :func:`_tip_lines` and
    :meth:`WelcomeView._tip_tick`.

    ``pin_paste`` swaps the opening tip for :data:`TIP_PASTE` on a Terminal.app
    launch (#430). Same shape contract as ``tip_index``: the paste sentence is
    already in the pool, so pinning it cannot change the row count.

    ``pin_mesh`` swaps it for :data:`TIP_MESH` on a device that is in no mesh
    (UX round 1, U1), and rests on the same contract for the same reason.
    """
    if width <= 0 or height <= 0:
        return []

    # Split the lockup into independently affordable sections. The wordmark is
    # one row; the mark is ten. Treating both as one boolean let one extra
    # terminal row suddenly buy the whole lockup by throwing away the version
    # and tip: 80x24 showed both facts, 80x25 showed neither, and 80x27 bought
    # the tip back. More room must never remove content.
    #
    # Start with the FLUSH lockup. Its optional row of air is admitted only
    # after the mark itself; otherwise the decorative gap could keep the mark
    # out at the exact-height 28-row launch.
    flush_logo = _logo_lines(width, flush=True, mark_color=mark_color)
    if width >= MARK_WIDTH:
        wordmark = flush_logo[-1:]
        mark = flush_logo[:-1]
    else:
        wordmark = flush_logo
        mark = []

    status_full = _status_rows(info, width)
    # Version is the only status row in the visible ladder. Model, cwd, a
    # harness notice and the credential warning are the facts the app needs
    # to answer "can I start?"; if even those do not fit, their existing
    # priorities shed cwd then model then the notice, leaving the
    # actionable login warning last.
    status_without_version = [row for row in status_full if row[0] != _PRIORITY_VERSION]
    status = list(status_without_version)
    hints = _hint_lines(width, setup=info.setup, aida_name=info.aida_name)
    tip = _tip_lines(width, tip_index, setup=info.setup, pin_paste=pin_paste, pin_mesh=pin_mesh)
    show_hints = False
    show_tip = False
    show_wordmark = False
    show_mark = False
    show_mark_air = False

    def total(rows: int | None = None) -> int:
        """Rows occupied by the currently admitted sections."""
        status_rows = len(status) if rows is None else rows
        logo_rows = (
            (len(mark) if show_mark else 0)
            + (1 if show_mark_air else 0)
            + (len(wordmark) if show_wordmark else 0)
        )
        return (
            status_rows
            + logo_rows
            + (1 if logo_rows else 0)
            + (len(hints) + 1 if show_hints else 0)
            + (len(tip) + 1 if show_tip else 0)
        )

    # A STRICT addition ladder:
    #
    #   essential status → keys → tip → version → wordmark → mark
    #
    # Each step is admitted only if it fits while keeping every earlier one.
    # Therefore a taller terminal can only add a section; it can never trade two
    # useful rows for a larger decoration. This is intentionally boring — no
    # "refund" special case whose truth changes when the mark crosses its tier.
    while status and total() > height:
        victim = min(range(len(status)), key=lambda index: status[index][0])
        if status[victim][0] in (_PRIORITY_UPDATE, _PRIORITY_NOTICE):
            # Wrapped update or notice sentences are one fact; shed the whole
            # group atomically rather than leaving a contextless wrapped tail.
            target_priority = status[victim][0]
            remaining = [row for row in status if row[0] != target_priority]
            if len(remaining) == len(status):
                break
            status = remaining
            continue
        if len(status) <= 1:
            break
        status.pop(victim)

    show_hints = bool(hints)
    if total() > height:
        show_hints = False
    show_tip = bool(tip) and show_hints
    if total() > height:
        show_tip = False

    # A later rung is considered only after every available earlier rung was
    # admitted. Otherwise a seven-row box could skip the tip, then spend its one
    # remaining row on the version; an eight-row box would add the tip by
    # dropping that version — still a content loss, merely lower in the ladder.
    earlier_complete = show_hints and (not tip or show_tip)
    version_available = len(status_full) > len(status_without_version)
    version_admitted = not version_available
    if earlier_complete and version_available and status == status_without_version:
        old_status = status
        status = list(status_full)
        if total() > height:
            status = old_status
        else:
            version_admitted = True

    show_wordmark = bool(wordmark) and earlier_complete and version_admitted
    if total() > height:
        show_wordmark = False
    # The mark is meaningful only as the upper half of the wordmark lockup.
    show_mark = bool(mark) and show_wordmark
    if total() > height:
        show_mark = False
    show_mark_air = show_mark and width >= LOGO_FULL_MIN_WIDTH
    if total() > height:
        show_mark_air = False

    # One shared pad across the status stack and the hint stack, so the splash has
    # a single left edge below the wordmark whatever the model label turns out to
    # be. The logo is centred separately because it is centred as a LOCKUP —
    # sharing the pad would left-align the mark against the text blocks.
    #
    # The quota row is excluded from that pad and centred on its own width,
    # exactly like the tip below: it is a sentence, it is usually the widest
    # line on screen, and the warmer paints it into a LIVE splash — folding it
    # in would collapse the pad to zero the moment it lands, re-anchoring the
    # whole stack left by half the row (design round 1, D1: measured as a
    # 280 px jump at 96 cells, on the cold-boot path this feature exists for).
    status_texts = [line for _, line in status]
    base_max = max(
        (
            cell_len(line.plain)
            for priority, line in status
            if priority not in (_PRIORITY_QUOTA, _PRIORITY_NOTICE)
        ),
        default=0,
    )
    hints_max = max((cell_len(line.plain) for line in hints), default=0)
    hosted_cap = max(base_max, hints_max)
    # Center _PRIORITY_QUOTA and any wide _PRIORITY_NOTICE rows independently
    # on `width` (just like `tip`) so a long notice sentence never slams the
    # status+hints stack flush-left (D-2).
    independent_indices = [
        index
        for index, (priority, line) in enumerate(status)
        if priority == _PRIORITY_QUOTA
        or (priority == _PRIORITY_NOTICE and cell_len(line.plain) > hosted_cap)
    ]
    if not independent_indices:
        status_lines, hints = _center_blocks([status_texts, hints], width)
    else:
        indep_set = set(independent_indices)
        hosted = [line for index, line in enumerate(status_texts) if index not in indep_set]
        status_lines, hints = _center_blocks([hosted, hints], width)
        for index in independent_indices:
            status_lines.insert(index, _center(status_texts[index], width))
    lines: list[Text] = []
    if show_mark:
        lines.extend(mark)
        if show_mark_air:
            lines.append(Text(""))
    if show_wordmark:
        lines.extend(wordmark)
    if show_mark or show_wordmark:
        lines.append(Text(""))
    lines.extend(status_lines)
    if show_hints:
        lines.append(Text(""))
        lines.extend(hints)
    if show_tip:
        # Centred on its own, not on the shared pad: it is a sentence, not a row
        # of a table, and it is usually the widest line on the screen — folding it
        # into `_center_blocks` would drag the status and hint stacks left by half
        # its length, and drag them a different distance for every tip.
        lines.append(Text(""))
        lines.extend(_center(line, width) for line in tip)

    for line in lines:
        line.truncate(width, overflow="ellipsis")
    return lines[:height]


class WelcomeView(Static):
    """The transcript's empty state: visible while it holds no blocks.

    Mounted INSIDE ``TranscriptView`` and CONTENT-SIZED (``height: auto`` in the
    tcss): the widget reports exactly the rows its block occupies, which is what
    lets the boot layout rest the splash on the input card. It owns its block's
    horizontal centring and its own height; where that block SITS is the
    stylesheet's, and only the stylesheet's.

    The region it is measured against already excludes the input panel, because
    the panel is docked and the layout engine reserves a docked child's rows
    before offering the rest to the flow — so the height budget here is simply
    the region, with no arithmetic to keep in step with the panel.

    It reads its facts through a callable rather than being pushed updates,
    because the one fact that changes under a visible welcome — the model
    label, which lands when the session factory resolves — is set from four
    places in the app. Polling once every :data:`POLL_INTERVAL_S` from here
    covers all four with no wiring, and the timer RETIRES as soon as a label
    arrives, so an idle splash is not re-reading the credential store forever.

    It also owns the mark's glow and the tip's rotation. Three timers rather than
    one shared tick, because they answer to different things and at cadences
    three orders of magnitude apart: the poll retires when the model label lands,
    the glow runs at 12.5 fps for as long as the splash is on screen, and the tip
    turns over once every twelve seconds. Folding them together would either
    re-read the credential store twelve times a second or glow at 4 fps.
    """

    class BlockResized(Message):
        """The block's row count changed, so anything composed around it has moved.

        Posted only by :meth:`_poll`, which is the only thing that can change the
        height of a splash that is already on screen — the model label lands and a
        credential warning appears with it. The boot composition is centred on that
        height, and the app has no other way to learn it moved: a widget's own
        ``Resize`` never reaches the app, and the composition is deliberately no
        longer a measurement that re-runs itself until it settles.
        """

    #: Poll cadence while the model label is still unknown.
    POLL_INTERVAL_S = 0.25

    def __init__(self, info_source: Callable[[], WelcomeInfo]) -> None:
        super().__init__(id="welcome")
        self._info_source = info_source
        self._info = WelcomeInfo()
        self._timer: Any | None = None
        self._deferred_poll = False
        self._pulse_timer: Any | None = None
        self._pulse_origin = 0.0
        # The mark's tint for the CURRENT frame, or None for its resting `dim`.
        # None is not "unknown": it is the value the splash has always drawn and
        # the value it holds whenever the pulse is not running, so a still frame
        # is the old still frame rather than an arbitrary sample of a new
        # animation. Caching the colour (not the phase) is also what lets a tick
        # decide whether it has anything to repaint.
        self._mark_color: str | None = None
        self._tip_timer: Any | None = None
        # Which tip is on screen. Zero is not a placeholder: it is the pinned
        # opening entry every launch lands on (and every still frame in the
        # suite, because the first tick has not fired yet). The rotation is
        # independent of the animation switch — see `_sync_tip_timer`.
        self._tip_index = 0
        # Where the ring picks up after the pinned first tip, consumed by the
        # first tick. See `_sync_tip_timer` for why the resume point is drawn and
        # the start is not.
        self._tip_resume: int | None = None
        # Pin :data:`TIP_PASTE` as the opening tip on Terminal.app. Captured
        # once at construction: the markers cannot change under a running
        # process, and reading them per frame would make a still frame depend
        # on the host's TERM_PROGRAM. The suite's autouse fixture deletes
        # TERM_PROGRAM (F1) so a developer running tests inside Terminal.app
        # still gets TIPS[0]; the Apple_Terminal test sets it itself.
        self._pin_paste_tip = terminals.is_apple_terminal()
        # Pin :data:`TIP_MESH` as the opening tip on a device that is in no mesh
        # at all (UX round 1, U1). SAME SHAPE AS THE PASTE PIN with the one
        # difference membership forces: TERM_PROGRAM cannot change under a
        # running process, this can — `/clear` brings the splash back and the
        # device may have paired by then — so it is re-read wherever the opening
        # frame is re-PINNED rather than once here. That first read is what makes
        # the field exist before any paint; see `_sync_tip_timer` for the rest.
        self._pin_mesh_tip = _mesh_unpaired()

    def on_mount(self) -> None:
        self._poll()
        self._sync_pulse_timer()
        self._sync_tip_timer()

    def on_unmount(self) -> None:
        """All three timers die with the widget.

        A Textual interval outlives the widget that made it: it keeps firing at
        a callback whose screen is gone, which this suite has already paid for
        once as a shutdown warning and an intermittent teardown failure.
        :meth:`set_visible` covers the ordinary retirement (the first transcript
        block), but it is not the only exit — every ``run_test`` that never
        sends a prompt tears the app down with the splash still up, and so does
        ``ctrl+d`` or ``super+d`` on the boot screen.
        """
        self._stop_timer()
        self._stop_pulse_timer()
        self._stop_tip_timer()

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """Rows this block needs, out of the rows the region has LEFT.

        Textual asks this before the widget is laid out, so the region comes from
        ``container`` rather than from ``self.size``, which is still the previous
        frame's at this point.

        The region is SHARED. A system notice — one row per MCP server that failed
        to start — and the ``/clear`` receipt are siblings in this same scrollable
        column, and they are placed whatever this returns. Budgeting the whole
        region therefore overdraws it by exactly their rows: the transcript's
        virtual height passes its viewport, and because the boot layout
        bottom-aligns the column, what scrolls out of sight is the TOP OF THE
        LOGO — with a scrollbar thumb appearing beside it. Measured at 96x28 one
        failing server cost the mark's first row, two cost two.

        Subtracting a fixed row would only cover the one-notice case; the count is
        unbounded (a server per notice), so the siblings' own heights are what the
        budget has to come from. Margins count too: the ``.gap-above`` row under a
        visible splash is a row of this region like any other.
        """
        return self._block_rows(container.height, width)[0]

    def spare_rows(self, region_height: int, width: int) -> int:
        """Rows a region of ``region_height`` would have LEFT over this block.

        The boot composition is centred on this number, and it has to be answerable
        BEFORE the frame exists: the app resolves the composition inside the resize
        that precedes the first arrange, so the splash lands centred in the first
        frame the terminal is shown instead of walking into place over the next two
        dozen. Sharing :meth:`_block_rows` with ``get_content_height`` is what keeps
        the two from disagreeing — the app is asking exactly the question the layout
        engine is about to ask, one step ahead of it.
        """
        rows, taken = self._block_rows(region_height, width)
        return max(0, region_height - taken - rows)

    def _block_rows(self, region_height: int, width: int) -> tuple[int, int]:
        """``(rows this block occupies, rows its siblings already spend)``."""
        taken = self._rows_taken(region_height, width)
        lines = build_welcome_lines(
            self._info,
            width,
            max(0, region_height - taken),
            tip_index=self._tip_index,
            pin_paste=self._pin_paste_tip,
            pin_mesh=self._pin_mesh_tip,
        )
        return len(lines), taken

    def _rows_taken(self, region_height: int, width: int) -> int:
        """Rows the sibling blocks already spend out of the shared region.

        Each sibling is asked what it NEEDS at this width rather than read off its
        placed size. A block mounted a line ago has no placed size yet — an MCP
        failure notice is appended and this runs in the same call — and counting
        it as zero rows budgets the splash for a region it no longer has to
        itself. That is what put the composition one notice behind: three failing
        servers centred the block as though one had failed.

        Margins count too, and they are added back explicitly because
        ``get_content_height`` answers for the content box alone: a block with a
        blank row above it occupies two rows of the region, not one. The gap class
        is already on the block by the time it is mounted (``TranscriptView``
        applies it before the mount and only RE-decides it once the width is
        real), so the margin read here is the one the layout will honour.
        """
        viewport = self.app.size
        total = 0
        for sibling in self.siblings:
            if not sibling.display:
                continue
            margin, gutter = sibling.styles.margin, sibling.styles.gutter
            inner = max(0, width - gutter.width)
            total += (
                sibling.get_content_height(Size(inner, region_height), viewport, inner)
                + gutter.height
                + margin.height
            )
        return total

    def render(self) -> RenderableType:
        # `self.size.height` is what `get_content_height` returned, so the block
        # rebuilt here is the one that was measured: degradation is idempotent
        # once the budget equals the block's own height.
        lines = build_welcome_lines(
            self._info,
            self.size.width,
            self.size.height,
            mark_color=self._mark_color,
            tip_index=self._tip_index,
            pin_paste=self._pin_paste_tip,
            pin_mesh=self._pin_mesh_tip,
        )
        # A Group of one Text per row: the lines are already padded and
        # truncated to the widget, so nothing here may re-wrap them.
        return Group(*lines) if lines else Text("")

    def on_resize(self, event: Any) -> None:
        # Content is a function of the widget's size, so a resize is a repaint.
        self.refresh()

    def set_visible(self, visible: bool) -> None:
        """Show or hide the view. Hidden means ``display: none`` — zero rows,
        not an empty block still holding a share of the region."""
        if visible == bool(self.display):
            return
        self.display = visible
        self._sync_pulse_timer()
        self._sync_tip_timer()
        if visible:
            self.refresh_info()
        else:
            self._sync_timer()

    def refresh_info(self) -> None:
        """Re-read the info source and repaint if anything changed.

        Public because the poll timer retires once the model label lands, and
        a harness notice can arrive after that — a quota fallback on a
        session that already resolved its model. Without a push the notice
        would sit in the source unseen until the next ``set_visible``.
        """
        self._poll()

    def _is_active_screen(self) -> bool:
        """True only when mounted on the top-of-stack active screen.

        Uses ``Screen.is_active`` inside a guard so calling ticks on a detached
        or empty-screen-stack widget returns ``False`` instead of raising
        ``ScreenStackError`` / ``NoActiveAppError``.
        """
        if not self.is_mounted:
            return False
        try:
            return bool(self.screen.is_active)
        except Exception:
            return False

    def flush_deferred_info(self) -> None:
        """Apply any splash info update deferred while covered by a modal."""
        if self._deferred_poll and self._is_active_screen():
            self._poll()

    def _poll(self) -> None:
        # Defer splash info/layout updates while covered by a modal screen:
        # ``refresh(layout=True)`` and ``BlockResized`` on a background screen
        # forward full-screen repaints onto the active modal.
        if self.is_mounted and not self._is_active_screen():
            self._deferred_poll = True
            return
        self._deferred_poll = False
        info = self._info_source()
        if info != self._info:
            self._info = info
            # `layout=True`: new facts can change the block's HEIGHT (the
            # credential warning appears, the model label resolves), and a
            # measured height is cached per container size — a repaint alone
            # would draw the new block into the old row count.
            self.refresh(layout=True)
            # And tell whatever is composed AROUND the block that it moved. The
            # boot composition reserves rows either side of this splash and is
            # resolved in one pass, so nothing else would ever notice.
            self.post_message(self.BlockResized())
        self._sync_timer()

    def _sync_timer(self) -> None:
        """Run the poll timer only while it can still learn something."""
        wanted = bool(self.display) and not self._info.model_label
        if wanted and self._timer is None:
            self._timer = self.set_interval(self.POLL_INTERVAL_S, self._poll)
        elif not wanted and self._timer is not None:
            self._stop_timer()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def sync_animation_rate(self) -> None:
        """Re-rate the splash's two timers after a focus change.

        The same seam the other four animated surfaces expose, so the app can
        fan a focus change out uniformly instead of reaching through this
        widget's privates. The splash owns two timers rather than one (the mark
        pulse and the tip rotation) and both derive their rate from
        ``motion_enabled()``, so re-running the two syncs is the whole job:
        each stops, starts or leaves its timer alone to match what focus now
        allows.
        """
        self._sync_pulse_timer()
        self._sync_tip_timer()

    _navigation_visible = True

    def set_navigation_visible(self, visible: bool) -> None:
        self._navigation_visible = visible
        self.sync_animation_rate()

    def _sync_pulse_timer(self) -> None:
        """Glow only while the splash is on screen and animation is allowed.

        Gated on the SAME switch as the shimmer (``LOCAL_OPERATOR_NO_SHIMMER``,
        the ``display.shimmer`` setting) because "hold still" is one decision,
        not one per surface: CI and the SVG snapshot harness turn animation off
        once and expect every frame to be reproducible. With the gate closed no
        timer is created at all — the glow is not merely paused — and the mark
        keeps its resting ``dim``.

        Terminal FOCUS is now part of that same gate, for the same reason one
        rung down: an unlooked-at splash is the single most expensive idle
        thing this app does. Measured on one idle session, the pulse and the
        shimmer together are 20.3 of 22 KB/s of terminal output and 5.6 of 7.9
        points of CPU; with animation off the same session costs 2.27% and
        1.0 KB/s. A splash nobody is looking at should cost the second number.
        The FOCUSED appearance and cadence are deliberately untouched — this
        gates on focus only, it does not slow the glow down for anyone who can
        see it.

        The clock restarts from the moment the splash appears rather than from
        app start, so a ``/clear`` an arbitrary number of seconds in gets the
        same first frame as a boot: at rest, then swelling. A blur-then-focus
        therefore also restarts it at rest, which is the right frame to come
        back to and the one `_stop_pulse_timer` already guarantees.
        """
        wanted = self._navigation_visible and bool(self.display) and motion_enabled()
        if wanted and self._pulse_timer is None:
            self._pulse_origin = time.monotonic()
            self._pulse_timer = self.set_interval(MARK_PULSE_INTERVAL_S, self._pulse_tick)
        elif not wanted and self._pulse_timer is not None:
            self._stop_pulse_timer()

    def _stop_pulse_timer(self) -> None:
        """Stop glowing and return the mark to rest.

        The colour is cleared with the timer so the next frame drawn after a
        stop is the resting one — a hidden view that comes back on ``/clear``
        must not flash the phase it happened to be paused at.

        The repaint is what makes that true rather than merely intended. With
        the timer stopped nothing else redraws the mark, so clearing the state
        alone left the SCREEN holding whatever tint the pulse was mid-swell on
        while the model believed it was at rest — measured at 48% up the
        pulse's luminance range, and a different brightness per window
        depending on where each one was when it lost focus (design review D1).
        Cheap by construction: this runs on a focus change, not on a tick.
        """
        if self._pulse_timer is not None:
            self._pulse_timer.stop()
            self._pulse_timer = None
        if self._mark_color is not None:
            self._mark_color = None
            self.refresh()

    def _pulse_tick(self) -> None:
        """One glow frame: a colour, and a repaint only when it MOVED.

        ``refresh()``, never ``refresh(layout=True)``. The glow changes one
        ``Style`` and no geometry, and a re-measure here would re-run the height
        degradation ladder twelve times a second — on a boot frame sitting one
        row from the threshold that drops the mark, that is a block that
        twitches while the user reads it.

        The colour is compared before repainting because most ticks have nothing
        to say: two thirds of the cycle is held at rest, and the swell itself
        quantises to ten hexes across twenty ticks, so a tick that repainted
        unconditionally would send the terminal byte-identical output four times
        out of five.
        """
        # Never repaint an obscured splash while a modal/overlay screen is on
        # top: dirtying a background screen makes Textual forward a full-screen
        # refresh onto the active modal (`Screen._compositor_refresh`), burning
        # CPU and repainting the modal at 12.5 FPS for an invisible glow.
        if not self._is_active_screen():
            return
        color = mark_pulse_color(mark_pulse_phase(time.monotonic() - self._pulse_origin))
        if color == self._mark_color:
            return
        self._mark_color = color
        self.refresh()

    def _sync_tip_timer(self) -> None:
        """Rotate while the splash is on screen, independent of the glow.

        The pulse is gated on ``motion_enabled`` (shimmer setting AND focus)
        because a colour that changes on a clock makes every still frame a
        sample of an animation. The tip is not a colour: it is a
        discoverability surface, and gating it on shimmer too meant a user
        who turned animation off never saw past ``TIPS[0]`` — every other
        tip in the ring, including the ``ctrl+v`` paste chord, was
        unreachable on every launch (#424 D9). Snapshots stay deterministic
        because they capture the OPENING frame, before the first 12 s tick;
        they do not need the timer to be absent, they need it not to have
        fired yet.

        Focus still pauses it. A tip nobody is reading is not a tip, and at
        12 s per rotation a blurred splash rotating for an hour is 300
        repaints of a row that was never seen; the row a returning user
        finds is ``TIPS[0]``, which is the defined still frame rather than
        an arbitrary sample of the ring. The env kill switch still
        suppresses the *pulse*. It does not freeze the tip.
        """
        wanted = self._navigation_visible and bool(self.display) and animation_focused()
        if wanted and self._tip_timer is None:
            # The row OPENS on `TIPS[0]` (or TIP_SETUP / TIP_PASTE) and never
            # on a lottery. The pool is ordered, and the first thing a
            # first-run user reads was whichever entry `randrange` landed on —
            # "compaction runs itself when the context window fills" is
            # meaningless to someone who does not yet have a context, while
            # resumption is the question they arrive with.
            #
            # The ring still has to be REACHABLE, though, and that is what the
            # draw is for: a user who types their first prompt straight away sees
            # exactly one tip, so walking 0, 1, 2… every launch would make
            # everything past the second entry unreachable for them. So the start
            # is pinned and the RESUME point is drawn — from 1 upward, so the
            # first tick always turns the row over rather than repainting the
            # same sentence, which reads as a broken rotation.
            self._tip_index = 0
            self._tip_resume = random.randrange(1, len(TIPS))
            # RE-READ the mesh pin here rather than only at construction, because
            # this is the branch that pins the opening frame and it runs again
            # every time the splash comes back. A `/clear` after pairing would
            # otherwise re-pin the mesh tip on a device that is IN a mesh, which
            # is the membership gate this pin has to keep — and the repaint is
            # scheduled from this same branch, so the new answer is what the next
            # frame is built from.
            self._pin_mesh_tip = _mesh_unpaired()
            self._tip_timer = self.set_interval(TIP_ROTATE_INTERVAL_S, self._tip_tick)
        elif not wanted and self._tip_timer is not None:
            self._stop_tip_timer()

    def _stop_tip_timer(self) -> None:
        """Stop rotating and return the row to the first tip.

        The index is cleared with the timer for the reason the pulse clears its
        colour: a still frame must be the DEFINED still frame, not the entry the
        rotation happened to be paused on.

        And, as with the pulse, the repaint is what delivers that. Without it
        the row kept rendering whichever tip was showing when the timer stopped
        and then swapped to ``TIPS[0]`` 0.12 s after refocus — stale while
        nobody is looking, correcting itself exactly when someone is, which is
        a first-frame-differs-from-settled reflow in prose (design review D2).
        Doubly wrong in a change whose whole purpose is removing motion the
        user did not ask for.
        """
        if self._tip_timer is not None:
            self._tip_timer.stop()
            self._tip_timer = None
        changed = self._tip_index != 0
        self._tip_index = 0
        self._tip_resume = None
        if changed:
            self.refresh()

    def _tip_tick(self) -> None:
        """The next tip in the ring, and a repaint that cannot move a row.

        ``refresh()`` and never ``refresh(layout=True)``, and here that is
        load-bearing rather than a saving: the tip occupies exactly one row at
        every width that draws it at all (:func:`_tip_lines`), so the measured
        height cannot have changed. A re-measure would re-run the degradation
        ladder against a block the layout rests on the input card, and this view
        is the one place in the app where a row appearing or vanishing moves the
        whole splash.
        """
        # Never rotate or repaint while covered by a modal/overlay screen.
        if not self._is_active_screen():
            return
        # The pinned first tip hands off to the drawn resume point once; every
        # tick after that is a plain step round the ring.
        resume, self._tip_resume = self._tip_resume, None
        self._tip_index = resume if resume is not None else (self._tip_index + 1) % len(TIPS)
        self.refresh()
