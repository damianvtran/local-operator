"""Welcome view — geometry, degradation, and lifecycle through a real pilot.

Two layers, because the widget has two independent failure modes:

- the PURE geometry (``build_welcome_lines``): what the view draws for a given
  box and a given set of facts. Tested without an app, so every width and
  height tier is exhaustive and instant.
- the WIRING: the view exists on boot, retires on the first transcript block,
  returns on ``/clear``, and contributes zero rows while hidden. Tested
  through ``App.run_test`` against the real stylesheet, because ``display``,
  the measured content height, and the clear hook only exist once the layout
  engine runs. The LAYOUT that height feeds — the centred boot card and the
  class that selects it — is pinned in ``test_boot_layout.py``.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.color import Color
from textual.css.constants import VALID_BORDER

from local_operator.harness.types import AgentMessage, ImageContent
from local_operator.session.naming import ConversationName
from local_operator.session.protocol import CompactionOutcome, RuntimeLocality
from local_operator.tui import theme as theme_mod
from local_operator.tui.app import SLASH_COMMANDS, OperatorApp
from local_operator.tui.widgets.transcript import TranscriptView, UserBlock
from local_operator.tui.widgets.welcome import (
    HINT_KEY_WIDTH_TIGHT,
    HINTS,
    KEY_BUDGET_CELLS,
    KEYED_TIPS,
    LOGO_FULL_MIN_WIDTH,
    LOGO_MARK,
    MARK_PULSE_DEPTH,
    MARK_PULSE_INTERVAL_S,
    MARK_PULSE_PERIOD_S,
    MARK_PULSE_SWELL_S,
    MARK_WIDTH,
    MODEL_PENDING,
    TIP_GLYPH,
    TIP_MESH,
    TIP_MIN_WIDTH,
    TIP_PASTE,
    TIP_ROTATE_INTERVAL_S,
    TIP_SETUP,
    TIPS,
    WORDMARK,
    WORDMARK_SPACED,
    WelcomeInfo,
    WelcomeView,
    _hint_lines,
    _resolve_tip,
    build_welcome_lines,
    mark_pulse_color,
    mark_pulse_phase,
)

TCSS = Path(__file__).parent.parent.parent.parent / "local_operator" / "tui" / "local_operator.tcss"
_HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def _lines(info: WelcomeInfo, width: int, height: int) -> list[str]:
    """Plain strings from the builder: geometry is what these tests read."""
    return [line.plain.rstrip("\n") for line in build_welcome_lines(info, width, height)]


def _has_mark(lines: list[str]) -> bool:
    """The mark is present when any row carries its signature top-left glyph."""
    return any(LOGO_MARK[0] in row for row in lines)


def _has_spaced_wordmark(lines: list[str]) -> bool:
    return any(WORDMARK_SPACED in row for row in lines)


def _has_plain_wordmark(lines: list[str]) -> bool:
    return any(WORDMARK in row for row in lines)


def _has_hints(lines: list[str]) -> bool:
    return any("command picker" in row for row in lines) or any(
        row.strip() in {"/", "/help", "ctrl/cmd+d"} for row in lines
    )


def _has_tip(lines: list[str]) -> bool:
    """A tip is present when a row opens with the tip glyph.

    Matched on the PREFIX and not on a tip's text, so the same helper answers for
    a truncated tip as for a whole one. Nothing else on the splash opens with
    that glyph — the credential warning uses ``!``.
    """
    return any(row.lstrip().startswith(f"{TIP_GLYPH} ") for row in lines)


def _has_any_status(lines: list[str], info: WelcomeInfo) -> bool:
    candidates = [f"v{info.version}", info.model_label or MODEL_PENDING]
    return any(any(c in row for c in candidates) for row in lines)


def _info(missing: str | None = "openrouter") -> WelcomeInfo:
    return WelcomeInfo(
        version="0.15.10",
        model_label="openrouter/deepseek/deepseek-chat",
        cwd="/Users/damian/local-operator",
        missing_credential=missing,
    )


#: A box every section fits in; the degradation tests measure the SAME facts
#: at smaller boxes, so a section disappearing can only mean the box shrank.
ROOMY_W, ROOMY_H = 77, 27


# --- pure geometry: the lockup is exact -------------------------------------


def test_logo_lockup_widths_are_exact() -> None:
    """The mark and both wordmarks are the fixed widths the lockup is drawn
    against. A single off-by-one cell would silently break every centering
    offset, so the widths are pinned here rather than implied.

    The mark is NOT the same width as the plain wordmark. The old hand-drawn
    monogram happened to be 14 cells like ``WORDMARK`` and a previous version of
    this test asserted that coincidence as though it were the lockup's contract.
    The real mark's aspect ratio fixes it at 15 for eight rows, and squeezing it
    to 14 would turn every ring into an ellipse.
    """
    assert all(cell_len(row) == MARK_WIDTH for row in LOGO_MARK)
    assert MARK_WIDTH == 22
    assert cell_len(WORDMARK) == 14
    assert cell_len(WORDMARK_SPACED) == LOGO_FULL_MIN_WIDTH
    assert LOGO_FULL_MIN_WIDTH == 27
    # Ten rows is what keeps all three of the mark's rings reading as
    # rings rather than quantising into squares.
    assert len(LOGO_MARK) == 10


# --- pure geometry: width tiers ----------------------------------------------


def test_width_tier_full_lockup() -> None:
    """At 27 cells and up: the mark, a blank row, the letterspaced wordmark."""
    lines = _lines(_info(), ROOMY_W, ROOMY_H)
    assert _has_mark(lines)
    assert _has_spaced_wordmark(lines)


def test_width_tier_tight_lockup() -> None:
    """MARK_WIDTH..26 cells: the mark sits DIRECTLY over the plain wordmark, no
    separating blank row — at this width the lockup no longer has the room to be
    loose."""
    lines = _lines(_info(), 24, ROOMY_H)
    assert _has_mark(lines)
    assert _has_plain_wordmark(lines)
    assert not _has_spaced_wordmark(lines)


def test_width_tier_wordmark_only() -> None:
    """Below the mark's own width the plain wordmark alone remains.
    Every box in this tier is narrower than the wordmark itself, so it always
    truncates — what is pinned is that the mark is gone while no OTHER section
    is."""
    lines = _lines(_info(), 13, ROOMY_H)
    assert not _has_mark(lines)
    assert not _has_spaced_wordmark(lines)
    assert any(row.startswith(WORDMARK[:6]) for row in lines)  # truncated wordmark
    assert _has_hints(lines) and _has_any_status(lines, _info())

    narrow = _lines(_info(), 9, ROOMY_H)
    assert not _has_mark(narrow)
    assert _has_hints(narrow) and _has_any_status(narrow, _info())


def test_no_line_exceeds_the_box_width() -> None:
    """Every tier at a range of widths: nothing drawn is wider than the box.
    A row over the width would wrap or clip under the stylesheet's `no-wrap`
    assumption, so the builder must have already absorbed the fit."""
    info = _info()
    for width in (9, 13, 14, 21, 26, 27, 37, 77):
        lines = build_welcome_lines(info, width, ROOMY_H)
        for line in lines:
            assert cell_len(line.plain) <= width, f"{width}: {line.plain!r}"


@pytest.mark.parametrize("width", [24, 25, 26])
def test_hint_key_and_description_keep_a_separator(width: int) -> None:
    """A full-width key must not run into its description at the column edge."""
    lines = [line.plain for line in _hint_lines(width)]
    quit_row = next(row for row in lines if "ctrl/cmd+d" in row)
    # At 24 cells the description tier does not fit and keys-only is correct;
    # when a description does fit, a full-width key must retain its separator.
    assert quit_row == "ctrl/cmd+d" or quit_row.startswith("ctrl/cmd+d ")
    assert "ctrl/cmd+dquit" not in quit_row


def test_hint_descriptions_never_truncate_into_nonsense() -> None:
    """The narrow tiers keep the description intact or drop to keys only —
    `command pi…` is worse than `command picker` and worse than `/` alone."""
    tight_block = HINT_KEY_WIDTH_TIGHT + max(cell_len(desc) for _, desc in HINTS)
    for width in (tight_block, tight_block - 1, tight_block - 2):
        lines = _lines(_info(), width, ROOMY_H)
        for row in lines:
            assert "picker" not in row or "command picker" in row
        if width >= tight_block:
            assert _has_hints(lines)
        else:
            # Keys only: every affordance still named, no description at all.
            keys = {key for key, _ in HINTS}
            assert keys <= {row.strip() for row in lines}
            assert not any("command picker" in row or "all commands" in row for row in lines)


# --- pure geometry: height tiers ---------------------------------------------


def test_height_tiers_only_add_sections_as_the_budget_grows() -> None:
    """The height ladder is monotonic, not a set of reversible concessions.

    The old "refund when the mark is dropped" special case made 80x24 show the
    version and tip, 80x25 lose both in exchange for the mark, and 80x27 regain
    only the tip. A ladder promises that more room means at least the content
    already visible. Pin that contract across EVERY height, then pin the order
    in which the optional sections first become affordable:

    keys → tip → version → wordmark → mark.
    """
    info = _info()
    roomy = _lines(info, ROOMY_W, 99)
    drawn = [index for index, row in enumerate(roomy) if row.strip()]
    full_height = drawn[-1] - drawn[0] + 1
    assert full_height == 23
    assert len(roomy) == full_height, "the block returns content, never canvas padding"

    def sections(height: int) -> frozenset[str]:
        lines = _lines(info, ROOMY_W, height)
        text = "\n".join(lines)
        visible: set[str] = set()
        if _has_hints(lines):
            visible.add("keys")
        if _has_tip(lines):
            visible.add("tip")
        if f"v{info.version}" in text:
            visible.add("version")
        if _has_spaced_wordmark(lines):
            visible.add("wordmark")
        if _has_mark(lines):
            visible.add("mark")
        return frozenset(visible)

    previous: frozenset[str] = frozenset()
    first_seen: dict[str, int] = {}
    for height in range(1, full_height + 1):
        current = sections(height)
        assert previous <= current, (height, previous - current, previous, current)
        for section in current - previous:
            first_seen[section] = height
        previous = current

    order = ("keys", "tip", "version", "wordmark", "mark")
    thresholds = [first_seen[name] for name in order]
    assert all(left < right for left, right in zip(thresholds, thresholds[1:]))
    assert previous == frozenset(order)

    # The last decorative concession is still one row of air inside the lockup:
    # exact height draws it; one row short keeps every CONTENT section and merely
    # flushes the mark against the wordmark.
    exact = _lines(info, ROOMY_W, full_height)
    flush = _lines(info, ROOMY_W, full_height - 1)
    assert sections(full_height) == sections(full_height - 1)
    assert len(exact) == len(flush) + 1


def test_status_rows_shed_lowest_priority_first_and_the_warning_never() -> None:
    """When even the status block alone is too tall, rows shed from the bottom
    of the priority stack — version, then cwd, then model — so the credential
    warning, the only row that changes what the user must DO, is the last one
    standing."""
    info = _info()

    three = build_welcome_lines(info, ROOMY_W, 3)
    assert len(three) == 3
    assert _warning_body(three) and info.model_label in plain(three)
    assert f"v{info.version}" not in plain(three)

    two = build_welcome_lines(info, ROOMY_W, 2)
    assert len(two) == 2
    assert _warning_body(two) and info.model_label in plain(two)

    one = build_welcome_lines(info, ROOMY_W, 1)
    assert len(one) == 1
    assert _warning_body(one)


def test_a_harness_notice_sheds_before_the_credential_warning() -> None:
    """A quota fallback is news; a missing login is an action. When the
    box can hold only one of them, the action stays."""
    info = WelcomeInfo(
        version="0.15.10",
        model_label="anthropic/claude-opus-5",
        cwd="/tmp",
        missing_credential="anthropic",
        notice="anthropic quota low — falling back to zai/glm-5.3",
    )
    one = build_welcome_lines(info, ROOMY_W, 1)
    assert len(one) == 1
    assert _warning_body(one)
    assert "quota low" not in plain(one)

    two = build_welcome_lines(info, ROOMY_W, 2)
    assert "quota low" in plain(two)
    assert _warning_body(two)


def test_update_row_is_absent_when_none() -> None:
    """Do not reserve the row. A current install must match today's splash."""
    info = WelcomeInfo(version="0.27.0", model_label="test/model", cwd="/tmp")
    rows = plain(build_welcome_lines(info, ROOMY_W, ROOMY_H))
    assert "latest is" not in rows
    assert "/update" not in rows


def test_update_row_copy_and_narrow_wrap() -> None:
    """Narrow terminals WRAP the instruction rather than dropping it (D2).

    The old rule printed the short sentence and no command below the full
    sentence's width. That made the same width behave differently per locale —
    Urdu's full sentence is longer, so it lost ``/update`` while English kept
    it. Wrapping keeps every row whole (no ``/upd…``) and the command present.
    """
    info = WelcomeInfo(
        version="0.27.0",
        model_label="test/model",
        cwd="/tmp",
        update_available="0.28.0",
    )
    wide = plain(build_welcome_lines(info, ROOMY_W, ROOMY_H))
    assert "! latest is v0.28.0 — /update" in wide
    narrow_lines = build_welcome_lines(info, 22, ROOMY_H)
    narrow = plain(narrow_lines)
    assert "latest is v0.28.0" in narrow
    assert "/update" in narrow
    update_rows = [line.plain for line in narrow_lines if "/update" in getattr(line, "plain", "")]
    assert update_rows, "the wrapped update row disappeared"
    for line in update_rows:
        assert "…" not in line, line
        assert cell_len(line) <= 22, line


@pytest.mark.parametrize("height", [1, 2, 3])
def test_wrapped_update_group_is_whole_or_absent(height: int) -> None:
    """R2-1: the wrapped sentence is atomic in the height ladder.

    At tiny heights the ladder used to shed one wrapped line at a time and keep
    the contextless tail (`/update` with no sentence). The group now leaves or
    stays whole.
    """
    info = WelcomeInfo(
        version="0.27.0",
        model_label="test/model",
        cwd="/tmp/project",
        update_available="0.28.0",
    )
    rendered = plain(build_welcome_lines(info, 24, height))
    lines = rendered.splitlines()
    has_command = any("/update" in line for line in lines)
    has_sentence = any("latest is" in line for line in lines)
    # A wrapped tail that survives without its sentence is the defect; a whole
    # group whose last line happens to BE "/update" is the correct render.
    assert has_command == has_sentence, lines
    if has_command:
        assert any("v0.28.0" in line for line in lines), lines
    if height == 1:
        assert not has_command, lines


def test_update_sheds_before_harness_notice_and_login() -> None:
    """Update is optional news. A quota fallback outranks it; login outranks both."""
    info = WelcomeInfo(
        version="0.27.0",
        model_label="anthropic/claude-opus-5",
        cwd="/tmp",
        missing_credential="anthropic",
        notice="anthropic quota low — falling back to zai/glm-5.3",
        update_available="0.28.0",
    )
    one = build_welcome_lines(info, ROOMY_W, 1)
    assert _warning_body(one)
    assert "latest is" not in plain(one)
    assert "quota low" not in plain(one)

    two = build_welcome_lines(info, ROOMY_W, 2)
    assert "quota low" in plain(two)
    assert _warning_body(two)
    assert "latest is" not in plain(two)

    three = build_welcome_lines(info, ROOMY_W, 3)
    assert "latest is v0.28.0" in plain(three)
    assert "quota low" in plain(three)
    assert _warning_body(three)


def _warning_body(lines: list[Text]) -> bool:
    return any("not logged in" in line.plain for line in lines)


def plain(lines: list[Text]) -> str:
    return "\n".join(line.plain for line in lines)


def test_empty_box_renders_nothing() -> None:
    assert build_welcome_lines(_info(), 0, 10) == []
    assert build_welcome_lines(_info(), 10, 0) == []


# --- pure glow: the mark strobes and nothing else moves ------------------------


def _mark_styles(lines: list[Text]) -> list[Style]:
    """The style each mark row is drawn in, one per glyph row."""
    out: list[Style] = []
    for line in lines:
        if not any(glyph in line.plain for glyph in ("█", "▄", "▀")):
            continue
        # The centring pad is a span of its own; the glyphs carry the tint.
        out.append(next(span.style for span in line.spans if isinstance(span.style, Style)))
    return out


def _row_styles(lines: list[Text]) -> list[list[Any]]:
    """Every row's spans, so a style-only difference is visible to a compare."""
    return [[(span.start, span.end, str(span.style)) for span in line.spans] for line in lines]


def _relative_luminance(color: Color) -> float:
    """WCAG relative luminance — what the eye reads, not what the hex says."""

    def channel(value: int) -> float:
        srgb = value / 255.0
        return srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(color.r) + 0.7152 * channel(color.g) + 0.0722 * channel(color.b)


def _contrast(a: Color, b: Color) -> float:
    high, low = sorted((_relative_luminance(a), _relative_luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_the_glow_rests_at_the_marks_own_dim() -> None:
    """Phase zero is the mark's historical tint, not a sample of the animation.

    This is what makes the still frame the OLD frame: with the animation gated
    off the view never overrides the colour at all, and the first tick of a
    running glow starts from exactly the same place.
    """
    assert mark_pulse_phase(0.0) == 0.0
    assert mark_pulse_phase(MARK_PULSE_PERIOD_S) == pytest.approx(0.0, abs=1e-9)
    dim = theme_mod.semantic_color("dim")
    assert mark_pulse_color(0.0).lower() == dim.lower()


def test_the_glow_only_ever_adds_light_and_spends_most_of_its_cycle_at_rest() -> None:
    """A strobe, not a breath: never below rest, and mostly not running at all.

    Two separate claims, and both are what "subtle" means here. A cycle that
    dipped towards ``faint`` would read as the logo guttering rather than as
    light passing over it, and a cycle that was always moving would nag — the
    eye keeps returning to motion that never finishes.
    """
    # The swell is a raised cosine: rest at both ends, peak in the middle.
    assert mark_pulse_phase(MARK_PULSE_SWELL_S / 2) == pytest.approx(1.0)
    assert mark_pulse_phase(MARK_PULSE_SWELL_S) == pytest.approx(0.0, abs=1e-9)

    # Sampled across a whole cycle at the timer's own cadence: nothing negative,
    # and the majority of ticks are exactly rest.
    ticks = [
        mark_pulse_phase(i * MARK_PULSE_INTERVAL_S)
        for i in range(int(MARK_PULSE_PERIOD_S / MARK_PULSE_INTERVAL_S))
    ]
    assert min(ticks) == 0.0, "the glow went below the mark's resting dim"
    assert max(ticks) == pytest.approx(1.0)
    at_rest = sum(1 for level in ticks if level == 0.0)
    assert at_rest > len(ticks) / 2, "the mark is moving more often than it is still"
    assert MARK_PULSE_SWELL_S < MARK_PULSE_PERIOD_S / 2


def test_the_glow_peaks_inside_one_step_of_the_marks_resting_ramp_value() -> None:
    """Up towards ``muted`` and never as far as it.

    The bound is the point: an excursion that reached the neighbour outright
    would be the flat ``muted`` mark the lockup rejected for burying the
    wordmark it is supposed to sit behind.
    """
    dim = Color.parse(theme_mod.semantic_color("dim"))
    muted = Color.parse(theme_mod.semantic_color("muted"))
    assert mark_pulse_color(1.0) == dim.blend(muted, MARK_PULSE_DEPTH).hex
    assert Color.parse(mark_pulse_color(1.0)).brightness > dim.brightness
    assert mark_pulse_color(1.0).lower() != muted.hex.lower()

    # Subtlety as a CONTRAST RATIO, because the assertions above only restate
    # the constant. Rest sits at 4.55:1 on the ground and the peak at 5.57:1 —
    # 1.22:1 peak to rest, against 1.90:1 for the full step to `muted`. Anything
    # past 1.35:1 stops reading as a glow and starts reading as a second theme.
    peak = Color.parse(mark_pulse_color(1.0))
    ground = Color.parse(theme_mod.semantic_color("bg"))
    assert _contrast(peak, dim) < 1.35
    assert _contrast(peak, ground) > _contrast(dim, ground)
    assert _contrast(peak, ground) < _contrast(muted, ground)


def test_a_glow_frame_moves_the_marks_style_and_nothing_else() -> None:
    """Two frames of the glow: identical text, identical row count, and the
    ONLY styles that differ are the mark's.

    Geometry is what the boot composition is measured from, so a glow that
    could change a row count or a pad would move the splash on the card twelve
    times a second. Asserting the text is not enough — a style-only change is
    invisible to a plain-text dump, which is exactly why this compares spans.
    """
    peak = build_welcome_lines(_info(), ROOMY_W, ROOMY_H, mark_color=mark_pulse_color(1.0))
    mid = build_welcome_lines(_info(), ROOMY_W, ROOMY_H, mark_color=mark_pulse_color(0.5))
    rest = build_welcome_lines(_info(), ROOMY_W, ROOMY_H)

    assert len(peak) == len(mid) == len(rest)
    assert plain(peak) == plain(mid) == plain(rest)
    assert len(_mark_styles(rest)) == len(LOGO_MARK)

    peak_rows, mid_rows = _row_styles(peak), _row_styles(mid)
    differing = [i for i in range(len(peak)) if peak_rows[i] != mid_rows[i]]
    glyph_rows = [i for i, line in enumerate(peak) if any(g in line.plain for g in ("█", "▄", "▀"))]
    # EVERY mark row moves and ONLY the mark rows move: one leaked span would
    # mean a row of the wordmark or the status stack glowing along with it.
    assert differing == glyph_rows == list(range(len(LOGO_MARK)))
    assert _mark_styles(peak) != _mark_styles(mid)


def test_the_glow_cannot_change_the_blocks_height_at_any_size() -> None:
    """The degradation ladder is blind to the tint.

    Checked across the sizes where the ladder actually fires, because a glow
    that shifted a height would do it at the threshold — the one row of budget
    that decides whether the mark is drawn at all. Every phase the timer can
    actually produce is sampled, not just the extremes.
    """
    levels = [
        mark_pulse_phase(i * MARK_PULSE_INTERVAL_S)
        for i in range(int(MARK_PULSE_PERIOD_S / MARK_PULSE_INTERVAL_S))
    ]
    for width in (20, MARK_WIDTH, LOGO_FULL_MIN_WIDTH, ROOMY_W):
        for height in range(1, ROOMY_H + 1):
            rest = build_welcome_lines(_info(), width, height)
            for phase in levels:
                frame = build_welcome_lines(
                    _info(), width, height, mark_color=mark_pulse_color(phase)
                )
                assert len(frame) == len(rest), f"{width}x{height} moved at phase {phase}"
                assert plain(frame) == plain(rest)


# --- pilot wiring --------------------------------------------------------------


class FakeSession:
    """Satisfies SessionProtocol including the naming members StatusSlice
    added to the protocol; the welcome tests never drive naming itself."""

    # Runtime role (SessionProtocol). This fake stands in for an OWNER:
    # it carries no attached runtime, which is what the absent legacy
    # `is_remote` meant.
    owns_runtime = True
    outcome_is_synchronous = True
    runtime_locality: RuntimeLocality = "this-process"

    def __init__(self, model_label: str = "openrouter/deepseek/deepseek-chat") -> None:
        self.prompts: list[str] = []
        self.aborts: list[str] = []
        self.disposed = False
        self.model_label = model_label
        self._handlers: list[Any] = []
        self.asides: list[list[Any]] = []
        self.adopted: list[list[Any]] = []

    @property
    def session_id(self) -> str:
        return "sess"

    @property
    def agent_id(self) -> str:
        return "agent"

    @property
    def is_streaming(self) -> bool:
        return False

    @property
    def model(self) -> Any:
        return None

    @property
    def effective_model(self) -> Any:
        return self.model

    @property
    def effective_model_label(self) -> str:
        return self.model_label

    def set_model(
        self, model: Any, *, explicit: bool = False, effort_choice: object = None
    ) -> None:
        pass

    @property
    def goal(self) -> str:
        return ""

    def set_goal(self, text: str) -> str:
        return text

    @property
    def variables(self) -> Any:
        """Memory-only store for ``/credential``. Created on first use so
        tests that never touch credentials pay nothing for the property."""
        store = getattr(self, "_variables", None)
        if store is None:
            from local_operator.variables import VariableStore

            store = self._variables = VariableStore(cwd="/tmp", env={})
        return store

    # -- operator -> subagent composer family (docs/SUBAGENT_COMPOSER.md §3) --
    # ``SessionProtocol`` declares these five on BOTH session kinds, so a double
    # without them no longer types as a session at all: every boot against it
    # becomes a pyright error, which is the drift the declaration exists to
    # catch. Mirror the owner (``Session._child_comms``) rather than invent an
    # ack: delegate to ``_subagent_comms`` when a test installed one, otherwise
    # refuse with ``unknown_job`` exactly as a session that never delegated does.

    def _child_comms(self) -> Any:
        from local_operator.session.errors import ChildInputRefused

        comms = getattr(self, "_subagent_comms", None)
        if comms is None or not callable(getattr(comms, "operator_input", None)):
            raise ChildInputRefused("unknown_job", job_id="")
        return comms

    async def child_input(
        self,
        job_id: str,
        message: Any,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_input(
            job_id, message, delivery=delivery, resume=resume, model=model
        )

    async def child_set_model(
        self,
        job_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        return bool(self._child_comms().recall_steer(job_id, command_id))

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return await self._child_comms().operator_pause(job_id, reason=reason)

    async def child_status(self, job_id: str) -> dict[str, Any]:
        return self._child_comms().child_status(job_id)

    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """The REAL verb table against this fake's (empty) kernel registry.

        ``SessionProtocol`` declares code memory for every session shape and the
        desktop route reaches it BY NAME through the bridge's facade, so a double
        without it does not type as a session at all — the drift the declaration
        exists to catch rather than a test-only nuisance.

        The fake owns no interpreter, so the table answers exactly what a real
        session whose runtime has never run a cell answers: observed/absent for a
        read, ``no_kernel`` for a write. Delegating rather than hand-writing that
        envelope keeps ONE copy of the frozen shape in the tree, so the double
        cannot certify a branch the real session does not have.
        """
        from local_operator.session.variable_ops import run_variable_verb

        return await run_variable_verb(
            f"fake-{id(self):x}",
            action,
            key,
            value,
            value_type,
            redact=getattr(getattr(self, "variables", None), "redact", None),
        )

    async def credential_op(self, action: str, key: str = "", value: str = "") -> dict[str, Any]:
        """The REAL verb table against this fake's store, not a stub of it.

        ``SessionProtocol`` declares this verb for every session shape, and
        the TUI's submit seam probes it BY NAME — a double lacking it
        silently degrades every credential gesture driven through it to
        "this session cannot hold credentials", and a fake that swallows the
        verb is how #891 passed four review streams on an unreachable path.
        The canonical delegation rationale lives on
        ``test_app_pilot.FakeSession.credential_op``.
        """
        from local_operator.session.credential_ops import run_credential_verb

        return await run_credential_verb(
            self.variables, getattr(self, "journal_credential_change", None), action, key, value
        )

    async def seed_history(self, messages: list[Any]) -> None:
        pass

    @property
    def conversation_name(self) -> str:
        return self.conversation_name_state.text

    @property
    def conversation_name_state(self) -> ConversationName:
        # The real holder, created on first read: `user_set` precedence (a
        # human rename outranks every generated title, forever) is behaviour
        # the TUI reads before it spends a re-title call, so a fake that
        # reimplemented it as a bare string would hide a regression in it.
        state = getattr(self, "_name_state", None)
        if state is None:
            state = self._name_state = ConversationName()
        return state

    def set_conversation_name(self, text: str, *, user_set: bool = True) -> str:
        return self.conversation_name_state.set(text, user_set=user_set)

    async def complete_once(self, system: str, prompt: str) -> str:
        # Parameter names AND order must match SessionProtocol.complete_once:
        # this fake had them reversed, so the first test to drive naming through
        # it positionally would have swapped the system and user prompts and
        # still passed.
        return ""

    def history(self) -> list[AgentMessage]:
        return []

    async def prompt(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        self.prompts.append(text)

    def steer(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        pass

    def queued_steering(self) -> list[Any]:
        return []

    def steer_message(self, message: Any) -> None:
        pass

    def recall_steering(self, message: Any) -> bool:
        return False

    def set_approval_handler(self, handler: object | None) -> None:
        # The TUI installs its own approval gate on boot (the stdin gate
        # deadlocks under a full-screen app); fakes only need to accept it.
        self.approval_handler = handler

    def set_ask_handler(self, handler: object | None) -> None:
        # The TUI installs the `ask` tool's picker surface on boot, and that
        # install is what makes the tool exist; fakes only need to accept it.
        self.ask_handler = handler

    def abort(self, reason: str = "interrupted") -> None:
        self.aborts.append(reason)

    def cancel_subagents(self, reason: str = "interrupted") -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    def running_subagents(self) -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    def subscribe(self, handler: Any) -> Any:
        self._handlers.append(handler)
        return lambda: None

    async def dispose(self) -> None:
        self.disposed = True

    async def complete_aside(
        self,
        turns: list[Any],
        *,
        aside_instruction: bool = True,
        on_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[Any], None] | None = None,
    ) -> str:
        # Recorded, not answered: the aside's no-trace contract is proven
        # against the real Session in tests/unit/session/test_aside.py. Here
        # the only thing that must hold is that the app can call it.
        self.asides.append(list(turns))
        return ""

    async def adopt_aside(self, messages: list[Any]) -> None:
        self.adopted.append(list(messages))

    async def compact_now(self) -> CompactionOutcome:
        # No history to compact: this fake never carries a conversation, which
        # is the state a real session answers with the same refusal.
        return CompactionOutcome(
            ran=False, reason="nothing_to_compact", detail="nothing to compact"
        )


class FakeProviders:
    """A credential facade with a programmable answer per provider.

    Answers `is_usable`, which is what the splash asks: an ENVIRONMENT key is a
    working credential, and the narrower stored-credential question told those
    users "not logged in" on the first screen.
    """

    def __init__(self, missing: dict[str, bool]) -> None:
        self.missing = missing

    def is_usable(self, provider_id: str) -> bool:
        return not self.missing.get(provider_id, False)


class ExplodingProviders:
    """A credential store that blows up on every read: the welcome view must
    degrade to NO warning rather than take the app's first frame down."""

    def is_usable(self, provider_id: str) -> bool:
        raise RuntimeError("credential store unavailable")


def _make_app(
    session: FakeSession,
    providers: Any | None = None,
) -> OperatorApp:
    async def factory() -> FakeSession:
        return session

    return OperatorApp(lambda: factory(), provider_controller=providers)


def _welcome(app: OperatorApp) -> WelcomeView:
    return app.query_one(WelcomeView)


def _frame(app: OperatorApp) -> list[tuple[str, list[tuple[str, str]]]]:
    """The composed frame as (row text, [(segment style, segment text)]).

    Styles and not just text, because the glow is a STYLE-ONLY change: a dump
    of ``strip.text`` is byte-identical across every frame of it, so a
    text comparison would pass an animation that had stopped working.
    """
    return [
        (strip.text, [(str(segment.style), segment.text) for segment in strip._segments])
        for strip in app.screen._compositor.render_strips()
    ]


@pytest.mark.asyncio
async def test_visible_on_boot() -> None:
    """Fresh session: the welcome view is mounted, visible, content-sized, and
    resting on the input card while the transcript holds no blocks."""
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 28)) as pilot:
        await pilot.pause()
        welcome = _welcome(app)
        assert app.query_one(TranscriptView).blocks() == []
        assert welcome.display is True

        lines = [
            line.plain.rstrip()
            for line in build_welcome_lines(welcome._info, welcome.size.width, welcome.size.height)
        ]
        assert _has_mark(lines)
        assert _has_spaced_wordmark(lines)
        assert _has_hints(lines)

        # CONTENT-SIZED, and that is the whole of the boot composition: the widget
        # is exactly as tall as the block it draws, so the rows the block does not
        # need stay above it and its last row is the row above the input card. A
        # widget taller than its block would put an arbitrary gap there and the
        # splash would read as floating over a bar instead of resting on a card.
        assert len(lines) == welcome.size.height
        assert welcome.region.bottom == app.query_one("#input-dock").region.y

        # Centered horizontally: the mark's first row sits at the block's
        # centring offset.
        #
        # Measured as leading SPACES, not as `cell_len(row) - len(lstrip)` — that
        # earlier form subtracted a stripped length from the row's full width and
        # only agreed with the offset while the mark had no indent of its own. The
        # real mark's first row begins with several spaces, so the expected leading
        # run is the centring pad PLUS the mark's own indent.
        mark_row = next(row for row in lines if LOGO_MARK[0] in row)
        own_indent = len(LOGO_MARK[0]) - len(LOGO_MARK[0].lstrip(" "))
        leading = len(mark_row) - len(mark_row.lstrip(" "))
        assert leading == (welcome.size.width - MARK_WIDTH) // 2 + own_indent


@pytest.mark.asyncio
async def test_hidden_after_the_first_transcript_block() -> None:
    """The first block lands and the welcome view retires — display goes none
    and its geometry stops occupying any row of the region."""
    session = FakeSession()
    app = _make_app(session)
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        assert _welcome(app).display is True

        app._append_block(UserBlock("hello"))
        await pilot.pause()

        welcome = _welcome(app)
        assert welcome.display is False
        # Zero footprint is proven by the layout, not by a size field that the
        # engine may hold stale: the first real block sits at the top of the
        # region, exactly where it would sit with NO welcome widget present.
        transcript = app.query_one(TranscriptView)
        block = transcript.blocks()[0]
        assert block.region.y == transcript.content_region.y
        # One row of PROSE. The height is the block's outer box, so under
        # `display.comfortable_rows` it also carries the padding row that
        # buys the click target — asserting a bare 1 would pin the density
        # setting rather than the thing this test is about, which is that the
        # retired welcome leaves no row behind (the `y` assertion above).
        padding = block.styles.padding
        assert block.region.height == 1 + padding.top + padding.bottom


@pytest.mark.asyncio
async def test_returns_after_clear() -> None:
    """``/clear`` empties the transcript, so the welcome view comes back —
    through the transcript's ``set_on_clear`` hook, not a second mechanism.
    The "history is untouched" receipt lands under it without overflowing."""
    app = _make_app(FakeSession())
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        app._append_block(UserBlock("hello"))
        await pilot.pause()
        assert _welcome(app).display is False

        await pilot.press("slash", "c", "l", "e", "a", "r", "enter")
        await pilot.pause()

        welcome = _welcome(app)
        assert welcome.display is True
        assert app.query_one(TranscriptView).blocks()  # the receipt sits under it


@pytest.mark.asyncio
async def test_no_credential_warning_appears() -> None:
    """No stored credential for the active provider: the warning names the
    provider and the command that fixes it."""
    app = _make_app(FakeSession(), FakeProviders(missing={"openrouter": True}))
    async with app.run_test(size=(80, 26)) as pilot:
        for _ in range(40):
            await pilot.pause()
            if app._session is not None:
                break
        welcome = _welcome(app)
        welcome._poll()  # the factory has resolved by now; force one read
        body = plain(build_welcome_lines(welcome._info, welcome.size.width, welcome.size.height))
        assert "! not logged in — /login openrouter" in body


def test_a_harness_notice_is_drawn_on_the_splash() -> None:
    """A quota fallback is a status row, same glyph as the login warning."""
    info = WelcomeInfo(
        version="0.15.10",
        model_label="anthropic/claude-opus-5",
        cwd="/tmp",
        notice="anthropic quota low — falling back to zai/glm-5.3",
    )
    body = plain(build_welcome_lines(info, ROOMY_W, ROOMY_H))
    assert "! anthropic quota low — falling back to zai/glm-5.3" in body


@pytest.mark.asyncio
async def test_no_warning_when_credentials_are_configured() -> None:
    app = _make_app(FakeSession(), FakeProviders(missing={}))
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        welcome = _welcome(app)
        welcome._poll()
        body = plain(build_welcome_lines(welcome._info, welcome.size.width, welcome.size.height))
        assert "not logged in" not in body
        assert "/login" not in body


@pytest.mark.asyncio
async def test_no_warning_when_there_is_no_provider_facade() -> None:
    """No controller (embedded TUI): the warning stays off — silence is the
    correct read when the answer is UNKNOWN, never a guess at logged-out."""
    app = _make_app(FakeSession(), None)
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        welcome = _welcome(app)
        welcome._poll()
        assert welcome._info.missing_credential is None


@pytest.mark.asyncio
async def test_no_warning_when_credential_store_explodes() -> None:
    app = _make_app(FakeSession(), ExplodingProviders())
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        welcome = _welcome(app)
        welcome._poll()
        assert welcome._info.missing_credential is None


@pytest.mark.asyncio
async def test_model_label_polls_in_after_boot() -> None:
    """The label lands via the session worker AFTER mount; the view must pick
    it up on its own timer rather than be pushed it."""
    app = _make_app(FakeSession())
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        welcome = _welcome(app)
        # The timer's first tick (250 ms) is the thing under test: wait it out
        # rather than force the poll, so a broken timer still fails this test.
        # Polling the poll interval until the label lands returns as soon as the
        # timer has actually ticked instead of betting a flat 0.6 s covers it;
        # a timer that never fires leaves the label unset and fails below.
        for _ in range(24):
            await asyncio.sleep(WelcomeView.POLL_INTERVAL_S)
            await pilot.pause()
            if welcome._timer is None:
                break
        assert welcome._info.model_label == "openrouter/deepseek/deepseek-chat"
        assert welcome._timer is None  # retired once the label arrived


# --- glow lifecycle: a timer that only exists while it can be seen -------------


async def _settled_welcome(pilot: Any) -> WelcomeView:
    """Pause until the splash has stopped changing for reasons of its OWN.

    The model label lands on the poll timer a fraction of a second into every
    boot and re-centres the whole block, so a frame captured before that is not
    a still frame and comparing two of them measures the poll, not the glow.
    The poll timer retiring IS the settled edge.
    """
    welcome = pilot.app.query_one(WelcomeView)
    for _ in range(200):
        await pilot.pause()
        if welcome._timer is None:
            break
        # The label lands on the session worker (an event, not the wall clock),
        # so once the loop has run the source already holds it; forcing the poll
        # retires the timer as soon as the fact exists instead of sleeping out a
        # real 0.25 s tick per boot. The timer's own liveness is pinned by
        # `test_model_label_polls_in_after_boot`, so this helper need not.
        welcome._poll()
    await pilot.pause()
    return welcome


@pytest.fixture
def animation_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo the suite-wide shimmer pin for the tests that need real motion.

    The autouse fixture sets ``LOCAL_OPERATOR_NO_SHIMMER`` so every other test
    reads a deterministic still frame; the glow's own lifecycle can only be
    observed with the gate open.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_NO_SHIMMER", raising=False)


@pytest.mark.asyncio
async def test_the_glow_is_a_no_op_when_animation_is_disabled() -> None:
    """``LOCAL_OPERATOR_NO_SHIMMER`` (set by this suite's autouse fixture) buys
    a STILL frame, not a slow one: no timer is created, no colour is overridden,
    and the composed frame is byte-identical across a second of wall clock.

    Deterministic stills are a hard requirement here — the SVG goldens are
    captured from exactly this path — so "the glow is paused" would not be
    good enough. Nothing may be scheduled at all.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome._pulse_timer is None
        assert welcome._mark_color is None

        before = _frame(app)
        await asyncio.sleep(1.0)
        await pilot.pause()
        assert _frame(app) == before
        assert welcome._pulse_timer is None


@pytest.mark.asyncio
async def test_the_glow_runs_only_while_the_splash_is_on_screen(animation_on: None) -> None:
    """Visible: glowing. Hidden by the first transcript block: stopped, and
    back to rest. Returned by ``/clear``: glowing again, from rest.

    The stopped timer is checked through the Timer OBJECT rather than through
    the view's attribute: dropping the reference is not stopping it, and a
    Textual interval whose widget is gone keeps waking the event loop.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        running = welcome._pulse_timer
        assert running is not None

        app._append_block(UserBlock("hello"))
        await pilot.pause()
        assert welcome.display is False
        assert welcome._pulse_timer is None
        assert running._task is None, "the timer was dereferenced but never stopped"
        assert welcome._mark_color is None, "a hidden splash kept the phase it paused at"

        app.query_one(TranscriptView).clear_blocks()
        await pilot.pause()
        assert welcome.display is True
        assert welcome._pulse_timer is not None
        assert welcome._pulse_timer is not running


@pytest.mark.asyncio
async def test_both_timers_stop_when_the_view_is_unmounted(animation_on: None) -> None:
    """Teardown with the splash still up — the commonest exit there is, since
    every boot that quits without a prompt takes it — leaves nothing running."""
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        pulse, poll = welcome._pulse_timer, welcome._timer
        assert pulse is not None

        await welcome.remove()
        await pilot.pause()

        assert welcome._pulse_timer is None
        assert welcome._timer is None
        assert pulse._task is None
        assert poll is None or poll._task is None


@pytest.mark.asyncio
async def test_pulse_and_tip_ticks_skip_repaint_while_covered_by_a_modal(
    animation_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An obscured splash must not repaint a modal sitting on top of it.

    In Textual, calling ``refresh()`` or ``refresh(layout=True)`` on a widget
    belonging to a background screen forwards a full-screen dirty region onto
    the active modal (``Screen._compositor_refresh``), repainting the modal at
    12.5 FPS (``_pulse_tick``) or on background poll/prewarm updates
    (``_poll`` / ``refresh_info``) and flaking modal frame-count tests.
    """
    from textual.screen import ModalScreen

    class _CoverModal(ModalScreen[None]):
        pass

    # Unmounted widget safety: `_is_active_screen()` must return False without
    # raising `ScreenStackError` / `NoActiveAppError`.
    detached = WelcomeView(lambda: WelcomeInfo())
    assert detached._is_active_screen() is False
    detached._pulse_tick()
    detached._tip_tick()

    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome.screen is app.screen

        refreshes: list[tuple[tuple[object, ...], dict[str, object]]] = []
        block_resizes: list[object] = []
        orig_refresh = welcome.refresh
        orig_post = welcome.post_message

        def counted_refresh(*args: object, **kwargs: object) -> object:
            refreshes.append((args, kwargs))
            return orig_refresh(*args, **kwargs)  # type: ignore[arg-type]

        def counted_post(message: object) -> bool:
            if isinstance(message, WelcomeView.BlockResized):
                block_resizes.append(message)
            return orig_post(message)  # type: ignore[arg-type]

        monkeypatch.setattr(welcome, "refresh", counted_refresh)
        monkeypatch.setattr(welcome, "post_message", counted_post)

        await app.push_screen(_CoverModal())
        await pilot.pause()
        assert welcome.screen is not app.screen

        refreshes.clear()
        block_resizes.clear()
        tip_before = welcome._tip_index
        color_before = welcome._mark_color
        info_before = welcome._info
        # Force the pulse clock into the active swell phase AND change the info
        # source (simulating `_prewarm_quota_notice()` -> `refresh_info()` or
        # `_poll()` landing while the modal is open).
        updated_info = WelcomeInfo(
            version=info_before.version,
            model_label=info_before.model_label or "test/model",
            cwd=info_before.cwd,
            notice="quota updated behind modal",
            notice_kind="info",
        )
        monkeypatch.setattr(welcome, "_info_source", lambda: updated_info)
        welcome._pulse_origin = time.monotonic() - 3.6
        welcome._pulse_tick()
        welcome._tip_tick()
        welcome.refresh_info()
        welcome._poll()
        assert refreshes == [], "obscured splash must not refresh behind a modal"
        assert block_resizes == [], "obscured splash must not post BlockResized behind a modal"
        assert welcome._mark_color == color_before
        assert welcome._tip_index == tip_before
        assert welcome._info == info_before
        assert welcome._deferred_poll is True

        # Dismissing the modal resumes `TranscriptScreen`, flushing the
        # deferred info update immediately and restoring normal tick repaints.
        app.pop_screen()
        await pilot.pause()
        assert welcome.screen is app.screen
        assert welcome._deferred_poll is False
        assert welcome._info == updated_info
        assert len(block_resizes) == 1
        refreshes.clear()
        welcome._pulse_origin = time.monotonic() - 3.6
        welcome._pulse_tick()
        welcome._tip_tick()
        assert len(refreshes) >= 1, "dismissed modal should allow splash ticks again"
        assert welcome._tip_index != tip_before


@pytest.mark.asyncio
async def test_a_glow_frame_repaints_the_mark_and_moves_no_row(animation_on: None) -> None:
    """The composed frame, not the builder: two phases of the glow restyle the
    mark's rows and leave every row's TEXT and the frame's height untouched.

    Sampled at the swell's peak and at its rest, both of which are flat, so the
    assertion does not depend on how long the pilot's pause actually took. A
    text-only dump cannot see this change at all, which is the trap this test
    exists to avoid: the comparison is over rendered SEGMENT STYLES.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        # The interval timer is a CONCURRENT writer to `_mark_color` and reads
        # the very `_pulse_origin` this test back-dates: it fires every
        # `MARK_PULSE_INTERVAL_S` and re-derives the colour from the phase the
        # test just set. Left running, the sampled phase is therefore the phase
        # at the LAST live tick before the frame is read, not the one set here
        # — and a pause that outlives the swell (0.8 s of a `pause()` whose own
        # ceiling is 1.0 s, easily reached under `-n auto` contention) walks the
        # peak down to the resting `dim` before the read. Both samples then
        # agree, the second resolves to the colour already drawn and repaints
        # nothing, and `differing` comes back empty: CI run 35336307899 failed
        # exactly there, `assert [] == [2, 3, 4, ...]`. Reproduced on this box
        # by lengthening the window to 0.9 s: 12 live ticks, colour at read
        # `#837C6D` (rest) against the peak's `#928B7C`.
        #
        # The two properties under test are about what ONE tick paints, so stop
        # the timer and let the manual ticks be the only driver — the same fix,
        # for the same reason, as the sibling pin below. Stopping also resets
        # `_mark_color` to `None`, so the first tick has a deterministic start.
        welcome._stop_pulse_timer()

        welcome._pulse_origin = time.monotonic() - MARK_PULSE_SWELL_S / 2
        welcome._pulse_tick()
        await pilot.pause()
        peak = _frame(app)

        # Deep inside the hold, where the mark is at its resting `dim`.
        welcome._pulse_origin = time.monotonic() - (MARK_PULSE_PERIOD_S + MARK_PULSE_SWELL_S) / 2
        welcome._pulse_tick()
        await pilot.pause()
        resting = _frame(app)

        assert len(peak) == len(resting)
        assert [text for text, _ in peak] == [text for text, _ in resting]
        differing = [i for i in range(len(peak)) if peak[i][1] != resting[i][1]]
        glyphs = [i for i, (text, _) in enumerate(peak) if any(g in text for g in ("█", "▄", "▀"))]
        assert differing == glyphs
        assert len(glyphs) == len(LOGO_MARK), "a mark row went missing between frames"


@pytest.mark.asyncio
async def test_a_tick_never_re_measures_and_skips_the_colours_it_already_drew(
    animation_on: None,
) -> None:
    """Two properties of one tick, both about cost.

    A tick may NOT ask for layout: ``refresh(layout=True)`` re-runs the height
    degradation ladder, and doing that twelve times a second on a boot frame
    sitting one row from the threshold that drops the mark is a splash that
    twitches while the user reads it.

    And a tick that resolves to the colour already on screen must do nothing:
    two thirds of the cycle is held at rest and the swell quantises to ten
    hexes across twenty ticks, so repainting the widget to draw identical bytes
    is the waste this cadence exists to avoid.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        # The glow's own interval timer is a CONCURRENT writer to `_mark_color`
        # (it fires every 80 ms while animation is on). Left running, a tick
        # landing between the origin-set and the manual tick below either
        # consumes the colour change (the manual tick then sees an unchanged
        # colour and repaints nothing) or adds a repaint of its own — under a
        # slow CI runner that turned this pin into a flake. The two properties
        # under test are about what ONE tick does, so stop the timer and let the
        # manual ticks be the only driver. Stopping also resets `_mark_color` to
        # None, which is the deterministic starting state the first tick needs.
        welcome._stop_pulse_timer()
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        original = welcome.refresh

        def recording_refresh(*args: Any, **kwargs: Any) -> Any:
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        welcome.refresh = recording_refresh  # type: ignore[method-assign]

        # Land on the peak: a colour a long way from rest, so the tick repaints.
        welcome._pulse_origin = time.monotonic() - MARK_PULSE_SWELL_S / 2
        welcome._pulse_tick()
        assert len(calls) == 1, "a moved colour did not repaint"
        assert not any(kwargs.get("layout") for _, kwargs in calls)

        # Immediately again: at 12.5 fps the raised cosine cannot have left the
        # flat top, so the second tick must cost nothing.
        welcome._pulse_tick()
        assert len(calls) == 1, "an unchanged colour still repainted the widget"
        assert MARK_PULSE_INTERVAL_S <= 0.1, "the glow is budgeted at 10-15 fps"
        assert 1.0 <= MARK_PULSE_SWELL_S <= 2.0, "the swell left its slow band"
        assert MARK_PULSE_PERIOD_S >= 3 * MARK_PULSE_SWELL_S / 2, "the mark barely rests"


# --- the stylesheet carries no literal hex in the welcome region ---------------


def test_stylesheet_region_has_no_literal_hex() -> None:
    """The whole sheet is hex-free (test_minimalism pins that); this pins the
    welcome region specifically so a regression is blamed on the rule it lives
    in, and so the region's COLOURS are ``$lo-*`` tokens.

    The region runs to EOF, so every section added after the welcome block is
    checked here whether or not it belongs to this view — which is why a border
    STYLE keyword (`none`, `tall`, `solid`) has to be a legal part of a border
    value and not a violation: it is not a colour. `background` additionally
    learns Textual's `transparent` keyword — it means "paint no ground", the
    deliberate choice where the themed screen already supplies one (the
    Library's full-page form), rather than a colour spelling. `color` stays
    strict: a keyword there would be a mistake.
    """
    text = TCSS.read_text()
    marker = "/* ---- welcome view"
    region = text[text.index(marker) :]
    assert not _HEX_RE.search(region), f"literal hex in welcome region: {_HEX_RE.findall(region)}"
    colors = re.findall(r"(color|background|border\w*)\s*:\s*([^;]+);", region)
    assert colors, "the region declares no colors at all?"
    for prop, value in colors:
        parts = value.split()
        if prop.startswith("border"):
            # A border value is a STYLE keyword plus, optionally, a colour
            # (`border: solid $lo-edge`), and the keyword cannot be a token: the
            # sheet clears a border with `border: none` — the composer's own
            # spelling at the top of the file, and load-bearing rather than
            # cosmetic (measured on textual 8.2.8: `border: none` and
            # `border: hidden lime` both give `Edges()`, while a colour-only
            # `border: lime` draws a SOLID one). So the scanner learns the style
            # keywords instead of the sheet bending to it.
            #
            # The table is Textual's OWN (`VALID_BORDER`), not a transcription:
            # a hand-copied list would be a second source that drifts silently
            # when a version adds a style.
            parts = [part for part in parts if part not in VALID_BORDER]
        if prop == "background":
            # Textual's `transparent` is a KEYWORD for "no ground", not a
            # colour: the Library view relies on it so a themed or transparent
            # terminal is never painted over with an opaque rectangle. `color`
            # stays strict — transparent ink is a mistake, not a spelling.
            parts = [part for part in parts if part != "transparent"]
        for part in parts:
            assert part.startswith("$lo-"), f"non-token color in welcome region: {prop}: {value!r}"


# --- the rotating tip ----------------------------------------------------------
#
# The load-bearing property is the ROW COUNT. This view is content-sized and the
# boot layout rests it on the input card, so a tip that could be one row for one
# entry and two (or none) for the next would shove the whole splash up and down
# the screen every TIP_ROTATE_INTERVAL_S. Every test here is ultimately about
# that, from either the pure or the composed side.


def _tip_rows(rows: list[str]) -> list[str]:
    """Every rendered row that opens with the tip glyph — expected to be one."""
    return [row for row in rows if row.lstrip().startswith(f"{TIP_GLYPH} ")]


def _tip_styles(lines: list[Text]) -> list[Style]:
    """The tip row's spans, glyph first then body."""
    line = next(line for line in lines if line.plain.lstrip().startswith(f"{TIP_GLYPH} "))
    return [span.style for span in line.spans if isinstance(span.style, Style)]


def test_a_tip_is_drawn_as_the_blocks_last_row() -> None:
    """One tip, glyph-prefixed, one blank row below the hints it sits under.

    Last on purpose: it is the only row here that teaches something the user did
    not ask about, so it reads after the facts and after the way in.
    """
    lines = _lines(_info(), ROOMY_W, ROOMY_H)
    rows = _tip_rows(lines)
    assert len(rows) == 1
    assert rows[0].strip() == f"{TIP_GLYPH} {TIPS[0]}"
    # One blank row joins it to the hints, the way every section of this block is
    # joined — and the hint table's last row is what sits above that blank.
    assert lines[-1] == rows[0]
    assert not lines[-2].strip()
    assert "ctrl/cmd+d" in lines[-3]


def test_the_tip_is_quieter_than_the_hints_it_sits_under() -> None:
    """Subordinate is measured as CONTRAST against the ground, not as a token
    name, so the assertion holds on either theme: the sentence sits below the
    hints' description ink, and the glyph below the sentence — a bullet the eye
    can skip over prose it can still read.
    """
    ground = Color.parse(theme_mod.semantic_color("bg"))
    hint_desc = Color.parse(theme_mod.semantic_color("muted"))
    glyph_style, body_style = _tip_styles(build_welcome_lines(_info(), ROOMY_W, ROOMY_H))
    assert glyph_style.color is not None and body_style.color is not None
    glyph = Color.parse(glyph_style.color.get_truecolor().hex)
    body = Color.parse(body_style.color.get_truecolor().hex)
    assert _contrast(body, ground) < _contrast(hint_desc, ground)
    assert _contrast(glyph, ground) < _contrast(body, ground)


def test_fork_tips_cover_commands_and_settings() -> None:
    """Discovery names the real entry points without promising one backend's UI.

    The cmux-only placement is qualified explicitly — that qualifier is what
    keeps the row from reading as "this app is cmux-only", and since the mesh
    tip took the mechanism clause's slot it is the ONLY place the pool says so:
    `lop detects terminal or multiplexer, then picks placement` retired for it
    (see the pool's own note), because it was the pool's one entry whose subject
    was the mechanism rather than something a person can act on. What a reader
    can act on is what is still asserted here: where the setting lives, and the
    multiplexer case that needs the other spelling.
    """
    fork_tips = [
        tip
        for tip in TIPS
        if any(token in tip.lower() for token in ("fork", "cmux", "multiplexer"))
    ]
    joined = "\n".join(fork_tips)

    assert "/fork branches" in joined
    assert "/fork <message> starts divergent work" in joined
    assert "/settings → Fork → Where a fork opens" in joined
    assert "Under cmux, Where it opens" in joined
    assert "workspace or surface" in joined
    assert all(word not in joined.lower() for word in ("always", "unsupported"))


def test_the_mesh_tip_names_a_subcommand_the_handler_accepts() -> None:
    """One word deeper than the generic check can see.

    ``test_every_tip_names_something_this_build_answers`` proves the leading
    ``/token`` is a real command, which for a tip that spells a SUBCOMMAND is
    only half the claim: ``/network new`` is accepted or refused by
    ``NETWORK_SUBCOMMANDS``, a table the registry does not consult. The pool's
    stated rule — a splash advertising a command the app rejects is worse than a
    blank row — is therefore asserted against the family's own vocabulary here.

    The word matters in both directions: ``new`` is the CLI's spelling of
    ``init`` (the verb a user reads is not the verb a shell types), so the token
    in the pool and the word the handler matches are deliberately different
    tables, and this is the test that keeps the row pointing at the first one.
    """
    from local_operator.slash_commands import NETWORK_SUBCOMMANDS

    mesh_tips = [tip for tip in TIPS if tip.startswith("/network")]
    assert mesh_tips, "the mesh has no entry in the pool"
    for tip in mesh_tips:
        word = tip.split()[1]
        assert word in NETWORK_SUBCOMMANDS, f"{tip!r} names a refused subcommand: {word}"


def test_advancing_the_rotation_changes_the_tip_and_never_the_row_count() -> None:
    """THE constraint. Every tip, at every size, draws the same number of rows.

    Swept over the whole pool rather than sampled, because the failure this
    guards against is one long entry among twelve: the block is measured once and
    then repainted per rotation, so a single tip that needed a second row would
    make the splash jump every time the ring came round to it.
    """
    for width in (TIP_MIN_WIDTH, TIP_MIN_WIDTH + 8, 60, ROOMY_W):
        for height in range(1, ROOMY_H + 1):
            base = build_welcome_lines(_info(), width, height)
            for index in range(1, len(TIPS)):
                frame = build_welcome_lines(_info(), width, height, tip_index=index)
                assert len(frame) == len(base), f"{width}x{height} moved on tip {index}"

    # And the text really does turn over where there is room to read it: one row
    # per tip, a different sentence in each, and the pool walked exactly once.
    seen: list[str] = []
    for index in range(len(TIPS)):
        block = build_welcome_lines(_info(), ROOMY_W, 99, tip_index=index)
        rows = [line.plain.rstrip() for line in block]
        tip = _tip_rows(rows)
        assert len(tip) == 1
        seen.append(tip[0].strip())
    assert len(set(seen)) == len(TIPS)


def test_the_index_wraps_so_a_caller_can_keep_a_monotonic_counter() -> None:
    """The view advances an int forever; the pool is what makes it a ring."""
    base = build_welcome_lines(_info(), ROOMY_W, ROOMY_H)
    wrapped = build_welcome_lines(_info(), ROOMY_W, ROOMY_H, tip_index=len(TIPS))
    assert plain(wrapped) == plain(base)


def test_a_narrow_terminal_omits_the_tip_rather_than_wrapping_it() -> None:
    """Below the threshold there is no tip row at all; at it there is exactly
    one, truncated into the box.

    Omitted on WIDTH and never on the current tip's own length — that is what
    keeps the row count the same answer for every entry, which the rotation
    depends on.
    """
    for width in range(1, TIP_MIN_WIDTH):
        assert not _tip_rows(_lines(_info(), width, 99)), f"a tip survived at {width} cells"
    for index in range(len(TIPS)):
        rows = [
            line.plain.rstrip()
            for line in build_welcome_lines(_info(), TIP_MIN_WIDTH, 99, tip_index=index)
        ]
        tip = _tip_rows(rows)
        assert len(tip) == 1, f"tip {index} did not fit in one row at the threshold"
        assert cell_len(tip[0]) <= TIP_MIN_WIDTH


def test_every_tip_names_something_this_build_answers() -> None:
    """A splash advertising a command the app rejects is worse than a blank row,
    and this is the one screen a first-run user reads word for word — so every
    leading ``/token`` is checked against the real command table.

    The lookbehind is load-bearing: a slash keyboard-pair separator
    (`option+k/j`) is not a command, and the bare ``/[a-z]+`` pattern read the
    `j` as one. A command token starts a word, so a slash preceded by another
    word character is part of a chord, not a command.
    """
    known = {command.name for command in SLASH_COMMANDS}
    known |= {alias for command in SLASH_COMMANDS for alias in command.aliases}
    for tip in TIPS:
        for token in re.findall(r"(?<!\w)/[a-z]+", tip):
            assert token[1:] in known, f"{tip!r} names a command that does not exist: {token}"


def test_the_pool_stays_a_readable_size_and_fits_a_60_column_terminal() -> None:
    """Bounds on the three numbers that make this feature pleasant or annoying.

    A pool much past a dozen dilutes the odds of ever meeting the entries that
    change how the app is used; duplicates waste a slot outright. 60 cells is the
    narrowest terminal a tip should survive whole in, and the interval has a band
    of its own (see ``TIP_ROTATE_INTERVAL_S``): under 8 s the row turns over
    while it is being read, over 15 s a short session only ever sees one.
    """
    # The ceiling moved 12 -> 15 when the three KEYED tips were added, and
    # 15 -> 17 when the classification layer's off switch and login commands
    # were, and the reason for each is recorded in full on the pool itself: those
    # entries teach facts with no second discovery route (a remappable key has no
    # picker, unlike every slash command in the pool, and a layer that ships ON,
    # spends per new message and is silent whenever it has nothing to say stays
    # invisible to a user who never goes looking for a setting they have not
    # heard of). The dilution argument
    # still governs everything else — a further slash-command tip takes a slot
    # rather than adding one.
    # 17 -> 18 for the transcript-scroll pair: a chord, like the keyed tips,
    # has no picker or other discovery route on the first frame a user reads.
    assert 8 <= len(TIPS) <= 18
    assert len(set(TIPS)) == len(TIPS)
    # Measured on the RENDERED sentence, not the template: a keyed entry stores
    # `{key}` and is what the user reads only after substitution, so measuring
    # the raw string would check a string nothing ever paints.
    assert max(cell_len(f"{TIP_GLYPH} {_resolve_tip(tip)}") for tip in TIPS) <= 60
    assert 8.0 <= TIP_ROTATE_INTERVAL_S <= 15.0


@pytest.mark.asyncio
async def test_the_rotation_runs_when_animation_is_disabled() -> None:
    """``LOCAL_OPERATOR_NO_SHIMMER`` (this suite's autouse fixture) still
    schedules the tip timer. The pulse stays still; the tip does not.

    #424 D9: gating the tip on the same switch as the glow froze the row at
    ``TIPS[0]`` for every shimmer-off user, so every other tip in the ring —
    including the ``ctrl+v`` paste chord — was unreachable on every launch.
    Snapshots stay deterministic because they capture the OPENING frame,
    before the first 12 s tick; they do not need the timer to be absent.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome._tip_timer is not None, "D9: shimmer-off froze the tip ring"
        assert welcome._tip_index == 0
        assert welcome._pulse_timer is None, "the glow still stays still"

        before = _frame(app)
        shown = [row.strip() for row in _tip_rows([text for text, _ in before])]
        assert shown == [f"{TIP_GLYPH} {TIPS[0]}"]
        welcome._tip_tick()
        await pilot.pause()
        after = [row.strip() for row in _tip_rows([text for text, _ in _frame(app)])]
        assert after != shown, "a tick with shimmer off did not turn the tip over"
        assert welcome._tip_index != 0


@pytest.mark.asyncio
async def test_a_rotation_tick_turns_the_tip_over_and_moves_no_other_row(
    animation_on: None,
) -> None:
    """The composed frame, not the builder: one tick replaces the sentence and
    leaves the widget's height and every other row of the screen alone.

    Driven by calling the tick rather than by waiting out the interval — twelve
    seconds of wall clock in a unit test buys nothing the tick does not prove.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome._tip_timer is not None
        before = [text for text, _ in _frame(app)]
        before_tip = _tip_rows(before)
        assert len(before_tip) == 1
        height = welcome.size.height

        welcome._tip_tick()
        await pilot.pause()
        after = [text for text, _ in _frame(app)]
        after_tip = _tip_rows(after)

        assert len(after_tip) == 1
        assert after_tip != before_tip, "the tick did not turn the tip over"
        assert len(after) == len(before)
        assert welcome.size.height == height, "the splash was re-measured by a rotation"
        # Every row that is not the tip is byte-identical, which is the whole
        # claim: the block did not shift on the card.
        assert [row for row in before if row not in before_tip] == [
            row for row in after if row not in after_tip
        ]


@pytest.mark.asyncio
async def test_the_rotation_walks_the_whole_ring_and_never_repeats_itself(
    animation_on: None,
) -> None:
    """A tip that came up twice running reads as a broken app, and one the ring
    never reaches might as well not be written.

    The walk starts one tick in, because the FIRST entry of an appearance is
    pinned to ``TIPS[0]`` and the ring resumes at a drawn point after it — so the
    lap being checked here is the one the rotation actually runs, not the handoff
    into it.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome._tip_index == 0, "a launch opened on an arbitrary tip"
        welcome._tip_tick()
        assert welcome._tip_index != 0, "the handoff repainted the same sentence"

        seen = [welcome._tip_index]
        for _ in range(len(TIPS)):
            welcome._tip_tick()
            seen.append(welcome._tip_index)
        assert all(a != b for a, b in zip(seen, seen[1:])), "a tip repeated back to back"
        assert set(seen) == set(range(len(TIPS))), "the ring cannot reach every tip"
        assert seen[-1] == seen[0], "a full lap did not come back round"


@pytest.mark.asyncio
async def test_the_rotation_runs_only_while_the_splash_is_on_screen(animation_on: None) -> None:
    """Visible: rotating. Hidden by the first transcript block: stopped, and back
    to the first tip. Returned by ``/clear``: a new timer.

    Checked through the Timer OBJECT as well as the attribute, because dropping
    the reference is not stopping it — an interval whose widget is gone keeps
    waking the event loop.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        running = welcome._tip_timer
        assert running is not None

        app._append_block(UserBlock("hello"))
        await pilot.pause()
        assert welcome.display is False
        assert welcome._tip_timer is None
        assert running._task is None, "the timer was dereferenced but never stopped"
        assert welcome._tip_index == 0, "a hidden splash kept the tip it paused on"

        app.query_one(TranscriptView).clear_blocks()
        await pilot.pause()
        assert welcome.display is True
        assert welcome._tip_timer is not None
        assert welcome._tip_timer is not running


@pytest.mark.asyncio
async def test_the_tip_timer_stops_when_the_view_is_unmounted(animation_on: None) -> None:
    """Teardown with the splash still up — every boot that quits without a prompt
    takes that exit — leaves no rotation running behind a screen that is gone."""
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        rotation = welcome._tip_timer
        assert rotation is not None

        await welcome.remove()
        await pilot.pause()

        assert welcome._tip_timer is None
        assert rotation._task is None


@pytest.mark.asyncio
async def test_the_tip_timer_is_created_even_when_shimmer_is_off() -> None:
    """Mutation guard for #424 D9.

    The production gate is ``wanted = bool(self.display)``. Restoring the old
    ``and shimmer_enabled()`` conjunct (the defect) must make this test die:
    with the suite's autouse ``LOCAL_OPERATOR_NO_SHIMMER=1``, that conjunct is
    False, no timer is created, and the ring never turns. Driven through the
    real widget rather than the builder so a future gate change cannot hide
    behind a pure-function test that never reached ``_sync_tip_timer``.
    """
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome.display is True
        assert welcome._tip_timer is not None
        # The pulse still honours the shimmer gate — D9 is specifically about
        # the TIP, not about turning animation back on.
        assert welcome._pulse_timer is None


@pytest.mark.asyncio
async def test_toggling_shimmer_does_not_leak_or_double_the_tip_timer(
    animation_on: None,
) -> None:
    """The tip timer is independent of the glow, so flipping shimmer at
    runtime must neither stop the rotation nor stack a second interval on
    top of the first. Driven by calling the two sync methods the settings
    path would, because there is no live settings→welcome hook to press.
    """
    from local_operator.tui.widgets import welcome as welcome_mod

    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        first = welcome._tip_timer
        assert first is not None
        # Glow off → on → off, the way a user toggling display.shimmer would.
        welcome._sync_pulse_timer()
        welcome._sync_tip_timer()
        assert welcome._tip_timer is first, "a second sync stacked a new tip timer"
        # Force the glow on, then off again; the tip timer must be untouched.
        # Patch where welcome.py bound the name: the pulse reads
        # ``motion_enabled``, the tip reads ``animation_focused``.
        original_motion = welcome_mod.motion_enabled
        try:
            welcome_mod.motion_enabled = lambda: True
            welcome._sync_pulse_timer()
            welcome._sync_tip_timer()
            assert welcome._pulse_timer is not None
            assert welcome._tip_timer is first
            welcome_mod.motion_enabled = lambda: False
            welcome._sync_pulse_timer()
            welcome._sync_tip_timer()
            assert welcome._pulse_timer is None
            assert welcome._tip_timer is first
            assert first._task is not None, "the original tip timer was stopped"
        finally:
            welcome_mod.motion_enabled = original_motion


def test_a_terminal_app_launch_opens_on_the_paste_tip() -> None:
    """#430: Terminal.app has no other ambient discovery path for ``ctrl+v``.

    Pinning the existing pool entry as the OPENING tip (the same mechanism
    ``TIP_SETUP`` already uses) reaches that population on their first frame
    and nobody else. Setup still wins when both apply: a first-run user needs
    ``/login`` more than they need paste. Later rotation frames keep the
    normal ring — the paste sentence is already in the pool.
    """
    from local_operator.tui.widgets.welcome import _tip_lines

    opening = _tip_lines(ROOMY_W, 0, pin_paste=True)
    assert len(opening) == 1
    assert opening[0].plain.strip() == f"{TIP_GLYPH} {TIP_PASTE}"
    # A later frame is the ordinary ring, not a stuck paste tip.
    later = _tip_lines(ROOMY_W, 1, pin_paste=True)
    assert later[0].plain.strip() == f"{TIP_GLYPH} {TIPS[1]}"
    # Setup outranks paste: a first-run Terminal.app user needs /login.
    setup = _tip_lines(ROOMY_W, 0, setup=True, pin_paste=True)
    assert setup[0].plain.strip() == f"{TIP_GLYPH} {TIP_SETUP}"
    # And a non-Terminal.app launch is unchanged.
    ordinary = _tip_lines(ROOMY_W, 0)
    assert ordinary[0].plain.strip() == f"{TIP_GLYPH} {TIPS[0]}"


@pytest.mark.asyncio
async def test_the_composed_splash_pins_paste_on_apple_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pin is not just the builder: the REAL splash, with Apple_Terminal
    in the environment, opens on the paste tip. The suite's autouse fixture
    deletes TERM_PROGRAM so a host running inside Terminal.app still opens
    on TIPS[0]; this test is the one that sets it."""
    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
    # Drop the suite's ghostty marker so is_apple_terminal is the only hit.
    monkeypatch.delenv("GHOSTTY_BIN", raising=False)
    monkeypatch.delenv("GHOSTTY_RESOURCES_DIR", raising=False)
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome._pin_paste_tip is True
        shown = [row.strip() for row in _tip_rows([text for text, _ in _frame(app)])]
        assert shown == [f"{TIP_GLYPH} {TIP_PASTE}"]
        # A tick still walks the ordinary ring, so the pin is the OPENING
        # frame only — the same contract TIP_SETUP already has.
        # Force the first tick onto a known non-paste entry so the assertion
        # cannot lose to the random resume landing on TIPS[5] (TIP_PASTE).
        welcome._tip_resume = 1
        welcome._tip_tick()
        await pilot.pause()
        after = [row.strip() for row in _tip_rows([text for text, _ in _frame(app)])]
        assert after == [f"{TIP_GLYPH} {TIPS[1]}"]


def test_the_mesh_tip_takes_the_opening_frame_on_a_device_in_no_mesh() -> None:
    """U1, at the builder every splash frame comes from.

    Measured on the real splash before this: the mesh sentence is ``TIPS[13]`` of
    17, the row opens on ``TIPS[0]`` (or a setup/paste pin) and the first tick jumps
    to a DRAWN resume point — so the mesh's only passive advertisement arrived at
    72.1 s of a focused idle frame, worst case 204 s, and a user who submits a first
    prompt sees exactly ONE tip and never reaches it, because the row retires with
    the splash. For a feature whose discoverability plan IS the rotation, that is
    not discoverability.

    The remedy is the mechanism that already exists twice, and the precedence is
    part of it: setup first (a first-run user cannot create a network before
    ``/login``), then mesh, then paste. Mesh outranks paste because the two pins
    fire on disjoint populations and only one of them is stranded on the frame:
    the paste pin's reader is a WORKING user — someone who pasted a screenshot
    into a session (#430) — while a device that has never paired has no session to
    paste into, and a paired Terminal.app launch keeps the paste pin exactly as it
    was. Setup, mesh and paste are each one row at every width.
    """
    from local_operator.tui.widgets.welcome import TIP_MESH, _tip_lines

    # The pin and the ring entry are ONE string, which is what keeps the pool's
    # width budget and the row count true of the pin as well.
    assert TIP_MESH in TIPS
    opening = _tip_lines(ROOMY_W, 0, pin_mesh=True)
    assert len(opening) == 1
    assert opening[0].plain.strip() == f"{TIP_GLYPH} {TIP_MESH}"
    # The ring still turns: the pin is the OPENING frame only.
    later = _tip_lines(ROOMY_W, 1, pin_mesh=True)
    assert later[0].plain.strip() == f"{TIP_GLYPH} {TIPS[1]}"
    # Setup outranks both of the state pins.
    setup = _tip_lines(ROOMY_W, 0, setup=True, pin_mesh=True, pin_paste=True)
    assert setup[0].plain.strip() == f"{TIP_GLYPH} {TIP_SETUP}"
    # Mesh outranks paste; a device already IN a mesh is unchanged.
    both = _tip_lines(ROOMY_W, 0, pin_mesh=True, pin_paste=True)
    assert both[0].plain.strip() == f"{TIP_GLYPH} {TIP_MESH}"
    assert _tip_lines(ROOMY_W, 0)[0].plain.strip() == f"{TIP_GLYPH} {TIPS[0]}"


@pytest.mark.asyncio
async def test_the_splash_pins_the_mesh_tip_only_while_the_device_is_unpaired(
    monkeypatch: pytest.MonkeyPatch, animation_on: None
) -> None:
    """The pin through the REAL splash, and the membership gate with it.

    The suite's autouse fixture closes the gate (an isolated HOME is "unpaired"
    by construction, which is a fact about the test run rather than about the
    code); this is the test that opens it. The second half is the half the round
    asked to keep: a device that is already in a mesh must not see this tip, and
    the gate is re-read where the opening frame is RE-PINNED — `/clear` brings the
    splash back, and by then the device may have paired.
    """
    monkeypatch.setattr("local_operator.tui.widgets.welcome._mesh_unpaired", lambda: True)
    app = _make_app(FakeSession())
    async with app.run_test(size=(100, 30)) as pilot:
        welcome = await _settled_welcome(pilot)
        assert welcome._pin_mesh_tip is True
        shown = [row.strip() for row in _tip_rows([text for text, _ in _frame(app)])]
        assert shown == [f"{TIP_GLYPH} {TIP_MESH}"]
        # A tick still walks the ordinary ring and never the mesh tip again.
        welcome._tip_resume = 1
        welcome._tip_tick()
        await pilot.pause()
        assert [row.strip() for row in _tip_rows([text for text, _ in _frame(app)])] == [
            f"{TIP_GLYPH} {TIPS[1]}"
        ]
        # THE MEMBERSHIP GATE: the device pairs, the splash comes back, the
        # opening frame is re-pinned — and re-read, so the reader who is in a mesh
        # opens on `/resume`.
        monkeypatch.setattr("local_operator.tui.widgets.welcome._mesh_unpaired", lambda: False)
        welcome._stop_tip_timer()
        welcome._sync_tip_timer()
        await pilot.pause()
        assert welcome._pin_mesh_tip is False
        assert [row.strip() for row in _tip_rows([text for text, _ in _frame(app)])] == [
            f"{TIP_GLYPH} {TIPS[0]}"
        ]


def test_the_mesh_tips_gate_reads_the_panels_own_state_and_defends_the_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate's two halves, and what a FAILED read is allowed to mean.

    Both halves are the panel's own disk-only facts (an identity file, the network
    records) read through the panel's own reader, so the splash and the `/network`
    screen cannot come to different answers about what "unpaired" means. The
    defended read is asymmetric on purpose: staying quiet costs a rotation slot,
    while telling a PAIRED user the mesh does not exist is exactly what the
    membership gate is for — and taking down the first render is not on the table
    either (the reads in `session_welcome_info` are defended for that same reason).
    """
    from local_operator.tui.widgets import network_panel
    from local_operator.tui.widgets.welcome import _mesh_unpaired

    unpaired = network_panel.NetworkLocal(
        device_id="", device_name="", identity_present=False, relay_state=""
    )
    monkeypatch.setattr(network_panel, "capture_local", lambda root=None: unpaired)
    assert _mesh_unpaired() is True

    # An identity and no network is NOT this population: `init` writes an identity
    # file too, so a device that has ever paired — or created a network — is not
    # pitched a first step it has already taken.
    monkeypatch.setattr(
        network_panel,
        "capture_local",
        lambda root=None: network_panel.NetworkLocal(
            device_id="d_self", device_name="this-mbp", identity_present=True, relay_state=""
        ),
    )
    assert _mesh_unpaired() is False

    def _boom(root: object = None) -> None:
        raise OSError("no store")

    monkeypatch.setattr(network_panel, "capture_local", _boom)
    assert _mesh_unpaired() is False


# --- the defects the design round found in the tip ------------------------------


def test_no_width_the_row_is_drawn_at_ever_truncates_a_tip() -> None:
    """D11. The threshold admitted the row at 32 cells and then handed it to the
    shared ellipsis pass, so every terminal from 32 to 55 columns read half a
    sentence: `· /resume picks up a recent ses…`.

    Swept over the whole pool at every width from the threshold to 120, because
    the failure mode is one long entry among twelve — a pool that fits on average
    is a pool that truncates on rotation.
    """
    for width in range(TIP_MIN_WIDTH, 121):
        for index, tip in enumerate(TIPS):
            rows = [
                line.plain.rstrip()
                for line in build_welcome_lines(_info(), width, 99, tip_index=index)
            ]
            drawn = _tip_rows(rows)
            assert len(drawn) == 1, f"tip {index} is not one row at {width} cells"
            # Compared against the RESOLVED sentence. A keyed entry is stored
            # as a `{key}` template and substituted at render, so the raw pool
            # string is not what any width ever draws — asserting on it would
            # fail on a row that is in fact perfectly intact.
            expected = f"{TIP_GLYPH} {_resolve_tip(tip)}"
            assert drawn[0].strip() == expected, f"truncated at {width} cells"


def test_the_threshold_is_the_width_the_pool_actually_needs() -> None:
    """The constant is DERIVED, so rewording a tip cannot leave it stale — which
    is how it came to admit a row 24 cells narrower than its longest entry."""
    # The setup-state opening tip (TIP_SETUP) is drawn at the same row, so the
    # threshold must clear the WIDEST of the pool AND that tip, or the setup
    # notice would truncate at a width the constant swore was safe.
    #
    # A KEYED entry is budgeted at its WORST-CASE key rather than at the key
    # currently configured — that is what keeps the constant a constant. Were
    # it measured at the live value, a user who remapped to a long key would
    # raise the threshold under themselves and the tip row would appear and
    # disappear as the reel rotated, moving the whole splash.
    assert TIP_MIN_WIDTH == max(
        *(cell_len(f"{TIP_GLYPH} {tip}") for tip in (*TIPS, TIP_SETUP, TIP_PASTE)),
        *(
            cell_len(f"{TIP_GLYPH} {template.format(key='x' * KEY_BUDGET_CELLS)}")
            for template, _ in KEYED_TIPS
        ),
    )
    # One cell under it there is no row at all, rather than a fragment of one.
    assert not _tip_rows(_lines(_info(), TIP_MIN_WIDTH - 1, 99))


def test_a_tip_less_action_stays_out_of_the_keyed_pool() -> None:
    """``tip == ""`` means "no splash tip", and the pool must SKIP the entry.

    The first tip-less action is the desktop-scope "Quick send": its key is an
    Electron accelerator, not something this screen can press, so a splash row
    promoting it would be a lie. Skipping — rather than rendering an empty
    template — also keeps the pool's row contract: every entry must draw
    exactly one row at every size, and an empty `{key}` template would still
    occupy a rotation slot and a width budget.
    """
    from local_operator import keymap as keymap_mod

    tip_less = {action.id for action in keymap_mod.KEY_ACTIONS if not action.tip}
    assert tip_less, "no tip-less action exists to guard"
    keyed_ids = {binding_id for _, binding_id in KEYED_TIPS if binding_id is not None}
    assert not (keyed_ids & tip_less), "a tip-less action entered the keyed pool"
    assert all(template for template, _ in KEYED_TIPS), "an empty template rode the pool"


@pytest.mark.asyncio
async def test_a_24_row_terminal_still_gets_a_tip() -> None:
    """D16. 80x24 is the classic default and a common split pane, and it saw no
    tip at any width: the ladder spent the row on a budget that then went on to
    give up the mark's twelve rows anyway.

    Asserted through the REAL app rather than the builder, because the thing that
    was broken is the budget the view is handed, not the block it builds. Two
    settled frames, so what is asserted is the frame that stays.
    """
    for width in (80, 100, 120, 190):
        app = _make_app(FakeSession())
        async with app.run_test(size=(width, 24)) as pilot:
            await _settled_welcome(pilot)
            first = [text for text, _ in _frame(app)]
            await pilot.pause()
            second = [text for text, _ in _frame(app)]
        assert _tip_rows(first), f"no tip at {width}x24"
        assert first == second, f"the splash was still moving at {width}x24"


@pytest.mark.asyncio
async def test_a_fresh_view_opens_on_the_first_tip_and_only_then_varies(
    animation_on: None,
) -> None:
    """D12. Measured over twelve launches the old start was random ten of those
    times, so the first thing a first-run user read was an arbitrary entry —
    "compaction runs itself when the context window fills", before they have a
    context. The pool is ordered; the row now opens on the entry it is ordered
    for, and the draw moves to where the ring RESUMES."""
    starts = set()
    resumes = set()
    for _ in range(12):
        app = _make_app(FakeSession())
        async with app.run_test(size=(100, 30)) as pilot:
            welcome = await _settled_welcome(pilot)
            starts.add(welcome._tip_index)
            resumes.add(welcome._tip_resume)
            shown = [row.strip() for row in _tip_rows([text for text, _ in _frame(app)])]
            assert shown == [f"{TIP_GLYPH} {TIPS[0]}"]
    assert starts == {0}, "a launch opened on an arbitrary tip"
    # …and the variation did not simply go away with it: the resume point is
    # still drawn, and never zero, so the first tick always turns the row over.
    assert len(resumes) > 1, "the ring resumes at a fixed point, so the pool is unreachable"
    assert 0 not in resumes


def test_the_splash_names_the_model_the_way_the_band_does() -> None:
    """D10, restated for display names.

    The splash and the status band six rows below it must answer "which model" with
    the same string. They have already disagreed once — the splash printed
    `openrouter/deepseek/deepseek-…` while the band printed `deepseek-chat-v3.1` —
    and giving the band a display name while leaving the splash on the raw selector
    would be that defect again with a nicer-looking half.
    """
    from local_operator.tui.widgets.status_line import format_model_label

    info = WelcomeInfo(
        version="0.15.10",
        model_label="anthropic/claude-opus-5",
        model_name="Claude Opus 5",
        cwd="/Users/damian/local-operator",
    )
    rows = plain(build_welcome_lines(info, ROOMY_W, ROOMY_H))
    band_text = format_model_label(info.model_label, short=False, name=info.model_name)
    assert band_text == "Claude Opus 5"
    assert band_text in rows, rows
    assert info.model_label not in rows, rows


def test_the_splash_falls_back_to_the_selector_when_nothing_names_the_model() -> None:
    """A local Ollama tag has no name anywhere, and the string the operator typed
    beats an invented abbreviation of it — the same fallback the band takes."""
    info = WelcomeInfo(version="0.15.10", model_label="ollama/qwen3:32b", cwd="/tmp")
    rows = plain(build_welcome_lines(info, ROOMY_W, ROOMY_H))
    assert "ollama/qwen3:32b" in rows, rows


# --- the first-run screen's step reading (design round 1, D1/D11) -------------


def _setup_info(aida_name: str | None = "Aida") -> WelcomeInfo:
    return WelcomeInfo(
        version="0.15.10",
        model_label="setup",
        cwd="/Users/damian/local-operator",
        missing_credential=None,
        setup=True,
        aida_name=aida_name,
    )


def test_the_setup_screen_states_the_steps_it_is_asking_for() -> None:
    """D1: the table answered "what do I run" and never "what happens".

    The fix the design round supplied: keep the action table, and put the step
    reading on one line above it. It names HER configured name, so the promise
    is about the person the screen is for.
    """
    lines = _lines(_setup_info("Sovereign"), ROOMY_W, ROOMY_H)
    step_rows = [row for row in lines if row.strip().startswith("1 connect")]
    assert len(step_rows) == 1, lines
    assert "2 sign in or paste a key" in step_rows[0]
    assert "3 Sovereign says hello" in step_rows[0]
    # Above the table, which is where the reading belongs.
    assert lines.index(step_rows[0]) < next(
        index for index, row in enumerate(lines) if "/login" in row
    )


def test_the_setup_table_has_no_row_whose_first_column_is_not_a_key() -> None:
    """D1's second half: the old third row put `then` in the KEY column.

    On the one screen built for someone non-technical, every other entry in that
    column is typeable, so a word that is not a command reads as one. The quit
    row is dropped while setup is on (D11), which is the row the step line
    costs — the height budget for the first screen is unchanged.
    """
    lines = _lines(_setup_info(), ROOMY_W, ROOMY_H)
    keys = [
        row.strip().split(" ")[0]
        for row in lines
        if row.strip().startswith("/") or row.strip().startswith("ctrl/cmd+d")
    ]
    assert "/login" in keys
    assert "then" not in [key for key in keys]
    assert "ctrl/cmd+d" not in lines
    assert not any("says hello" in row and row.strip().startswith("then") for row in lines)


def test_the_step_line_degrades_whole_rather_than_truncated() -> None:
    """Narrow: the reading sheds a clause, never a word (the table's own rule)."""
    for width in (77, 60, 44):
        lines = _lines(_setup_info("Sovereign"), width, ROOMY_H)
        steps = [row.strip() for row in lines if row.strip().startswith("1 connect")]
        assert len(steps) <= 1, (width, lines)
        for row in steps:
            assert not row.endswith("…"), (width, row)
            assert "3 Sovereign says hello" in row, (width, row)


def test_a_disabled_aida_leaves_the_step_reading_out() -> None:
    """No third step to promise when she is off: the line is withdrawn whole."""
    lines = _lines(_setup_info(None), ROOMY_W, ROOMY_H)
    assert not [row for row in lines if row.strip().startswith("1 connect")], lines
    # The table itself is still there — that is the screen's whole job.
    assert any("/login" in row for row in lines)


def _notice_row(lines: list[Text], needle: str) -> Text:
    matches = [line for line in lines if needle in line.plain]
    assert matches, [line.plain for line in lines]
    return matches[0]


def test_a_success_notice_paints_in_success_ink_with_no_bang() -> None:
    """The receipt must not read as a warning (design round 2, M2).

    The splash notice row used one treatment for every kind — amber body, ``!``
    glyph — so the login receipt (``✓ Connected to Radient — opening Aida…``)
    announced the transition into her conversation in the colour of a problem,
    with an exclamation mark in front of its own tick. The kind now picks the
    ink: a success/info/note notice paints in the success green and drops the
    ``!`` (the receipt carries its own glyph, so a second one is not added).
    """
    from local_operator.tui import theme as theme_mod

    success = theme_mod.semantic_color("success")
    warning = theme_mod.semantic_color("warning")
    receipt = "✓ Connected to Radient — opening Aida…"
    info = WelcomeInfo(
        version="0.68.7",
        model_label="test/model",
        cwd="/tmp",
        notice=receipt,
        notice_kind="success",
    )
    row = _notice_row(build_welcome_lines(info, ROOMY_W, ROOMY_H), "Connected")
    styles = [str(span.style) for span in row.spans] or [str(row.style)]
    assert success in " ".join(styles), styles
    assert warning not in " ".join(styles), styles
    assert "!" not in row.plain, row.plain
    assert row.plain.count("✓") == 1, row.plain

    # The WARNING kinds keep exactly what they had: amber, and the `!`.
    warned = WelcomeInfo(
        version="0.68.7",
        model_label="test/model",
        cwd="/tmp",
        notice="anthropic quota low — falling back to zai/glm-5.3",
        notice_kind="warning",
    )
    wrow = _notice_row(build_welcome_lines(warned, ROOMY_W, ROOMY_H), "anthropic quota low")
    wstyles = [str(span.style) for span in wrow.spans] or [str(wrow.style)]
    assert warning in " ".join(wstyles), wstyles
    # Centred, so the glyph is not at index 0 — it must simply be there.
    assert "!" in wrow.plain, wrow.plain
