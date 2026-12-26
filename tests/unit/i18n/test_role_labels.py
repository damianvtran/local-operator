"""Built-in role display labels (`tui.roles`) and TUI paint integration.

Non-English copy here is a TEST FIXTURE installed through ``synthetic_locale``
(never committed catalogue copy), so these tests pass both in Phase A (English
catalogues only) and in Phase B (after real audited translations land, which the
patched loader overrides in-memory without touching files on disk).
"""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from rich.cells import cell_len

from local_operator.i18n import catalogues, text
from local_operator.i18n.catalogues import context_entry_problem
from local_operator.i18n.keys import tui_roles
from local_operator.i18n.role_labels import (
    BUILTIN_ROLE_IDS,
    LocalizedRoleText,
    capped_role_text,
    is_unretitled_role_label,
    localized_role_form,
    localized_role_listing_form,
    relocalized_agent_display,
    role_display_label,
    role_paint_text,
    role_rendered,
)
from local_operator.info.collect import LiveState
from local_operator.info.model import SubagentLine
from local_operator.tui.app import OperatorApp
from local_operator.tui.i18n_status import strip_display_controls
from local_operator.tui.widgets.info_panel import build_info_report
from local_operator.tui.widgets.subagent_panel import (
    ROLE_CEILING,
    JobStats,
    compose_row,
    panel_layout,
    row_facts,
)
from local_operator.tui.widgets.subagent_view import SubagentView
from local_operator.tui.widgets.tool_card import truncate_cells
from tests.unit.i18n import synthetic_locale

RLI, LRI, PDI = "\u2067", "\u2066", "\u2069"

EXPECTED_EN = {
    "task": "Task",
    "aida": "Aida",
    "architect": "Architect",
    "coder": "Coder",
    "copy-reviewer": "Copy Reviewer",
    "designer": "Designer",
    "librarian": "Librarian",
    "manager": "Manager",
    "qa-tester": "QA tester",
    "reviewer": "Reviewer",
    "scout": "Scout",
    "tui-designer": "TUI Designer",
    "ux-reviewer": "UX Reviewer",
}

#: Compact synthetic sentinels (all <= 8 cells) so they fit ROLE_CEILING (14)
#: and AGENT_PROFILE_CELLS (20) while never colliding with real copy in Phase B.
FR_FIXTURE = {
    "tui.roles.task": "ZZ-TASK",
    "tui.roles.aida": "ZZ-AIDA",
    "tui.roles.architect": "ZZ-ARCH",
    "tui.roles.coder": "ZZ-DEV",
    "tui.roles.copy_reviewer": "ZZ-COPY",
    "tui.roles.designer": "ZZ-DES",
    "tui.roles.librarian": "ZZ-LIB",
    "tui.roles.manager": "ZZ-MGR",
    "tui.roles.qa_tester": "ZZ-QA",
    "tui.roles.reviewer": "ZZ-REV",
    "tui.roles.scout": "ZZ-SCOUT",
    "tui.roles.tui_designer": "ZZ-TUID",
    "tui.roles.ux_reviewer": "ZZ-UX",
}
AR_CODER = "مطوّر البرمجيات"
AR_SHORT_REVIEWER = "مراجع"


@pytest.fixture(autouse=True)
def _fresh_role_runtime() -> Iterator[None]:
    text._sources.cache_clear()
    saved = list(text._refreshers)
    text._refreshers.clear()
    text.set_active_locale("en")
    try:
        yield
    finally:
        text._sources.cache_clear()
        text.set_active_locale("en")
        text._sources.cache_clear()
        text._refreshers[:] = saved


def _app_double(labels: dict[str, str] | None = None) -> Any:
    mapping = labels or {}
    double = SimpleNamespace(_session=None)
    double._agent_label_for = lambda name: mapping.get(name, "")
    return double


def _assert_balanced_isolates(value: str) -> None:
    depth = 0
    for char in value:
        if char in (RLI, LRI):
            depth += 1
        elif char == PDI:
            depth -= 1
            assert depth >= 0, f"unmatched closing isolate in {value!r}"
    assert depth == 0, f"unclosed isolate in {value!r}"


def test_canonical_id_map_and_english_labels() -> None:
    text.set_active_locale("en")
    assert set(BUILTIN_ROLE_IDS) == set(EXPECTED_EN)
    assert len(BUILTIN_ROLE_IDS) == 13
    for role_id, english in EXPECTED_EN.items():
        assert role_display_label(role_id) == english
        assert role_paint_text(role_id) == english
        factory = BUILTIN_ROLE_IDS[role_id]
        msg = factory()
        assert msg.code.startswith("tui.roles.")
        assert text.tr("tui.roles")(msg) == english
    # Generated module functions and map point at the same codes (no hand-typed keys).
    assert BUILTIN_ROLE_IDS["coder"]().code == tui_roles.coder().code
    assert BUILTIN_ROLE_IDS["qa-tester"]().code == tui_roles.qa_tester().code
    assert BUILTIN_ROLE_IDS["copy-reviewer"]().code == tui_roles.copy_reviewer().code


@pytest.mark.parametrize(
    "value",
    [
        "changelog-writer",
        "team:pod",
        "",
        "Coder",
        "QA-Tester",
        "qa_tester",
        " reviewer",
        "reviewer ",
        "constructor",
        "__proto__",
        "boundary",
        "manager-2",
    ],
)
def test_non_builtin_values_pass_through_byte_identical(value: str) -> None:
    assert role_display_label(value) == value
    assert role_paint_text(value) == value
    assert role_rendered(value) is None
    assert capped_role_text(value, 1) == value


def test_context_sidecars_and_catalogue_files_are_valid() -> None:
    en_dir = Path(catalogues.catalogue_root()) / "en"
    for namespace in ("tui.roles", "relay.roles"):
        catalogue = json.loads((en_dir / f"{namespace}.json").read_text(encoding="utf-8"))
        sidecar = json.loads((en_dir / f"{namespace}.context.json").read_text(encoding="utf-8"))
        assert set(sidecar) == set(catalogue)
        assert len(catalogue) == 13
        for key, entry in sidecar.items():
            assert key.startswith(f"{namespace}.")
            assert context_entry_problem(entry) is None, (namespace, key, entry)


def test_live_locale_switch_and_english_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    partial_fr = dict(FR_FIXTURE)
    del partial_fr["tui.roles.reviewer"]  # missing key falls back to English source
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", partial_fr)
    text._sources.cache_clear()

    text.set_active_locale("en")
    assert role_display_label("coder") == "Coder"
    text.set_active_locale("fr")
    assert text.active_locale() == "fr"
    assert role_display_label("coder") == FR_FIXTURE["tui.roles.coder"]
    assert role_display_label("reviewer") == "Reviewer"  # English source fallback
    # Pure mapping helper never embeds bidi isolates or caches a prior locale.
    assert RLI not in role_display_label("coder")
    text.set_active_locale("en")
    assert role_display_label("coder") == "Coder"


def test_kill_switch_lop_i18n_forces_english_dynamically(monkeypatch: pytest.MonkeyPatch) -> None:
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    monkeypatch.delenv("LOP_I18N", raising=False)
    text.set_active_locale("fr")
    assert role_display_label("coder") == FR_FIXTURE["tui.roles.coder"]

    # Kill switch flips cached resolvers without needing another locale move.
    monkeypatch.setenv("LOP_I18N", "0")
    assert role_display_label("coder") == "Coder"
    assert role_paint_text("coder") == "Coder"
    # And explicit activation of a non-English locale is refused while set.
    text.set_active_locale("fr")
    assert text.active_locale() == "en"

    monkeypatch.delenv("LOP_I18N")
    text.set_active_locale("fr")
    assert role_display_label("coder") == FR_FIXTURE["tui.roles.coder"]


def test_arabic_paint_isolation_and_english_fallback_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ar_rows = {
        "tui.roles.coder": AR_CODER,
        "tui.roles.reviewyer_unused": "x",  # non-matching key ignored by resolver
    }
    synthetic_locale.install(monkeypatch, "ar", "tui.roles", ar_rows)
    text._sources.cache_clear()
    monkeypatch.delenv("LOP_I18N", raising=False)
    text.set_active_locale("ar")

    # Raw mapping text carries zero bidi controls.
    raw = role_display_label("coder")
    assert raw == AR_CODER
    assert all(c not in raw for c in (RLI, LRI, PDI))

    painted = role_paint_text("coder")
    assert painted == RLI + AR_CODER + PDI
    _assert_balanced_isolates(painted)
    assert strip_display_controls(painted) == AR_CODER
    assert role_rendered("coder") is not None
    assert role_rendered("coder").source_locale == "ar"  # type: ignore[union-attr]

    # Missing ar key -> English fallback source is `en`, so NO RLI even under ar.
    fallback = role_paint_text("designer")
    assert fallback == "Designer"
    assert RLI not in fallback and PDI not in fallback
    rec = role_rendered("designer")
    assert rec is not None and rec.source_locale == "en"

    # Custom strings never acquire isolates from the ambient RTL locale.
    assert role_paint_text("changelog-writer") == "changelog-writer"
    assert role_rendered("changelog-writer") is None

    # Non-RTL provenance (LTR locale `fr`) stays un-isolated under an RTL move too.
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    text.set_active_locale("fr")
    assert role_paint_text("coder") == FR_FIXTURE["tui.roles.coder"]


def test_role_paint_rejects_catalogue_control_bytes_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = dict(FR_FIXTURE)
    bad["tui.roles.coder"] = f"{RLI}unbalanced\x1b[31m"
    synthetic_locale.install(monkeypatch, "ar", "tui.roles", bad)
    text._sources.cache_clear()
    monkeypatch.delenv("LOP_I18N", raising=False)
    text.set_active_locale("ar")
    assert role_paint_text("coder") == "coder"


def test_unretitled_label_detection_and_listing_forms() -> None:
    assert is_unretitled_role_label("coder", "") is True
    assert is_unretitled_role_label("coder", "Coder") is True
    assert is_unretitled_role_label("qa-tester", "QA tester") is True  # seed spelling
    assert is_unretitled_role_label("qa-tester", "QA Tester") is True  # derived initialism
    assert is_unretitled_role_label("task", "Task") is True
    assert is_unretitled_role_label("coder", "Staff Engineer") is False
    assert is_unretitled_role_label("changelog-writer", "Changelog Writer") is False

    text.set_active_locale("en")
    # Unretitled built-ins pair localized label with the addressable raw key (N1).
    assert localized_role_form("ux-reviewer", "UX Reviewer") == "UX Reviewer (ux-reviewer)"
    assert localized_role_listing_form("ux-reviewer", "UX Reviewer") == "UX Reviewer (ux-reviewer)"
    assert (
        OperatorApp._agent_display_form("ux-reviewer", "UX Reviewer") == "UX Reviewer (ux-reviewer)"
    )
    assert (
        OperatorApp._agent_listing_form("ux-reviewer", "UX Reviewer") == "UX Reviewer (ux-reviewer)"
    )
    # Custom retitle and non-builtin labels keep the shared display_form verbatim.
    assert OperatorApp._agent_display_form("coder", "Staff Eng") == "Staff Eng (coder)"
    # ``Changelog Writer`` IS changelog-writer's derived default -> label alone.
    assert OperatorApp._agent_listing_form("changelog-writer", "Changelog Writer") == (
        "Changelog Writer"
    )
    assert OperatorApp._agent_listing_form("changelog-writer", "Release Scribe") == (
        "Release Scribe (changelog-writer)"
    )
    assert OperatorApp._agent_listing_form("reviewer", "reviewer") == "Reviewer (reviewer)"


def test_localized_role_text_relocalizes_at_paint_without_mutating_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.i18n.role_labels import LocalizedRoleText

    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    snapshot = [
        (OperatorApp._agent_display_form("coder", "Coder"), (), "summary"),
        ("raw-custom", (), "summary"),
    ]
    first = snapshot[0][0]
    assert isinstance(first, str) and first == "Coder (coder)"
    text.set_active_locale("fr")
    assert relocalized_agent_display(snapshot[0][0]) == f"{FR_FIXTURE['tui.roles.coder']} (coder)"
    # Snapshot identity and original string bytes never mutate.
    assert snapshot[0][0] is first and str(snapshot[0][0]) == "Coder (coder)"
    assert isinstance(first, LocalizedRoleText)
    assert relocalized_agent_display("raw-custom") == "raw-custom"


def test_listing_form_under_synthetic_french_keeps_raw_key(monkeypatch: pytest.MonkeyPatch) -> None:
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    text.set_active_locale("fr")
    form = OperatorApp._agent_listing_form("ux-reviewer", "UX Reviewer")
    assert form == f"{FR_FIXTURE['tui.roles.ux_reviewer']} (ux-reviewer)"
    # Long localized label ellipsizes the label side while keeping `(name)`.
    long_fr = {**FR_FIXTURE, "tui.roles.architect": "A" * 90}
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", long_fr)
    text._sources.cache_clear()
    bounded = OperatorApp._agent_listing_form("architect", "Architect")
    assert bounded.endswith("… (architect)")
    assert len(bounded) <= 48
    # Restore the compact fixture before asserting band-sized labels.
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    # Band and role display localize unretitled built-ins under fr too.
    assert OperatorApp._agent_band_text(_app_double(), "architect") == (
        FR_FIXTURE["tui.roles.architect"]
        if cell_len(FR_FIXTURE["tui.roles.architect"]) <= 20
        else "architect"
    )


def test_agent_role_display_and_band_caps_and_custom_retitles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app_double({"coder": "Cap", "architect": "A" * 60})
    text.set_active_locale("en")
    assert OperatorApp._agent_role_display(app, "coder") == "Coder"
    assert OperatorApp._agent_role_display(app, "") == ""
    assert OperatorApp._agent_role_display(app, "task") == "task"
    assert OperatorApp._agent_role_display(app, "team:foo") == "team:foo"
    assert OperatorApp._agent_role_display(app, "custom-role") == "custom-role"

    # Custom retitles on band/dock keep capped_display_form's `label (name)` behaviour.
    assert OperatorApp._agent_band_text(app, "coder") == "Cap (coder)"
    # Long retitle over AGENT_PROFILE_CELLS (20) falls back to raw key.
    assert OperatorApp._agent_band_text(app, "architect") == "architect"

    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    text.set_active_locale("fr")
    assert OperatorApp._agent_role_display(app, "coder") == FR_FIXTURE["tui.roles.coder"]
    assert OperatorApp._agent_role_display(app, "task") == "task"
    # Custom retitle never replaced by role label even in non-English locale.
    assert OperatorApp._agent_band_text(app, "coder") == "Cap (coder)"

    # Over-cap localized role label falls back to raw canonical key (never mid-word cut).
    long_ar = {**FR_FIXTURE, "tui.roles.architect": "م" * 30}
    synthetic_locale.install(monkeypatch, "ar", "tui.roles", long_ar)
    text._sources.cache_clear()
    text.set_active_locale("ar")
    assert cell_len("م" * 30) > ROLE_CEILING
    assert OperatorApp._agent_role_display(app, "architect") == "architect"
    assert OperatorApp._agent_role_display(app, "task") == "task"
    # Over-cap custom dock form also keeps its previous capped_display_form fallback.
    app_long = _app_double({"my-specialist": "S" * 30})
    assert OperatorApp._agent_role_display(app_long, "my-specialist") == "my-specialist"


def _job(agent_role: str, label: str = "task-label", progress: str = "working") -> Any:
    return SimpleNamespace(
        id="job-1",
        status="running",
        label=label,
        agent_role=agent_role,
        progress=progress,
        usage=None,
        result_text="",
    )


def test_subagent_panel_row_facts_and_compose_row_localization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    text.set_active_locale("fr")

    # No role_display callback (standalone host): built-in localizes, task suppressed.
    assert row_facts(_job("reviewer"), fallback_id="j1", current=False).agent_role == (
        FR_FIXTURE["tui.roles.reviewer"]
    )
    assert row_facts(_job("task"), fallback_id="j1", current=False).agent_role == ""
    assert row_facts(_job("team:pod"), fallback_id="j1", current=False).agent_role == "team:pod"
    assert (
        row_facts(_job("custom-spec"), fallback_id="j1", current=False).agent_role == "custom-spec"
    )

    # App-supplied role_display callback still wins when provided.
    resolved_cb = row_facts(
        _job("coder"), fallback_id="j1", current=False, role_display=lambda r: f"CB:{r}"
    )
    assert resolved_cb.agent_role == "CB:coder"

    # RTL role labels in compose_row stay balanced and within cell budget.
    synthetic_locale.install(monkeypatch, "ar", "tui.roles", {"tui.roles.coder": AR_CODER})
    text._sources.cache_clear()
    text.set_active_locale("ar")
    facts = row_facts(_job("coder"), fallback_id="j1", current=False)
    assert facts.agent_role == RLI + AR_CODER + PDI
    stats = JobStats()
    rung, col, clock, rc = panel_layout([(facts, stats)], 120)
    line = compose_row(
        facts=facts,
        stats=stats,
        spinner_glyph="⣾",
        width=120,
        rung=rung,
        column=col,
        clock=clock,
        role_column=rc,
    )
    _assert_balanced_isolates(line.plain)
    assert cell_len(line.plain) <= 120

    # Even an over-cap RTL string arriving from a custom role_display callback is
    # closed cleanly by truncate_cells inside _lay_out (never leaves RLI unclosed).
    long_role = "ن" * 40
    cb_facts = row_facts(
        _job("custom-long"),
        fallback_id="j1",
        current=False,
        role_display=lambda _r: RLI + long_role + PDI,
    )
    rung, col, clock, rc = panel_layout([(cb_facts, stats)], 200)
    wide_line = compose_row(
        facts=cb_facts,
        stats=stats,
        spinner_glyph="⣾",
        width=200,
        rung=rung,
        column=col,
        clock=clock,
        role_column=rc,
    )
    _assert_balanced_isolates(wide_line.plain)
    assert cell_len(cb_facts.agent_role) <= 60  # sanity of input, layout does fitting


def test_subagent_view_title_role_localization_and_literal_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    view = SubagentView("job-1")
    view._label = "Task label literal"
    view._status = "running"
    view._elapsed = "2s"

    text.set_active_locale("en")
    view._agent_role = "ux-reviewer"
    title_en = view._title_row(120, "⣾", tools=0).plain
    assert "UX Reviewer" in title_en and "Task label literal" in title_en

    text.set_active_locale("fr")
    title_fr = view._title_row(120, "⣾", tools=0).plain
    assert FR_FIXTURE["tui.roles.ux_reviewer"] in title_fr
    assert "ux-reviewer" not in title_fr
    assert "Task label literal" in title_fr

    # task suppressed, custom raw label untouched under fr.
    view._agent_role = "task"
    assert "task" not in view._title_row(120, "⣾", tools=0).plain
    view._agent_role = "dashboard-specialist"
    assert "dashboard-specialist" in view._title_row(120, "⣾", tools=0).plain

    # App-resolved display string handed through show() is not re-translated or mangled.
    view._agent_role = FR_FIXTURE["tui.roles.coder"]
    assert FR_FIXTURE["tui.roles.coder"] in view._title_row(120, "⣾", tools=0).plain


def _info_text_for_tree(tree: tuple[SubagentLine, ...], width: int = 120) -> str:
    live = LiveState(
        session_id="s1",
        conversation_name="conv",
        model_label="fixture/model",
        kind="tui",
        theme="dusk",
        terminal_size=(width, 30),
        approval_mode="ask",
        tree=tree,
        running=len(tree),
    )
    return build_info_report(None, live, width).plain


def test_info_panel_role_localization_and_bidi_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    synthetic_locale.install(monkeypatch, "fr", "tui.roles", FR_FIXTURE)
    text._sources.cache_clear()
    text.set_active_locale("fr")

    node = SubagentLine(job_id="j1", label="audit-mr-301", status="running", agent_role="reviewer")
    custom = SubagentLine(
        job_id="j2", label="job-two", status="running", agent_role="dashboard-specialist"
    )
    same_label = SubagentLine(
        job_id="j3", label="reviewer", status="running", agent_role="reviewer"
    )
    out_fr = _info_text_for_tree((node, custom, same_label))
    fr_lines = out_fr.splitlines()
    line_audit = next(line for line in fr_lines if "audit-mr-301" in line)
    line_custom = next(line for line in fr_lines if "dashboard-specialist" in line)
    line_same = next(
        line
        for line in fr_lines
        if "reviewer" in line
        and "audit-mr-301" not in line
        and FR_FIXTURE["tui.roles.reviewer"] not in line
    )
    assert FR_FIXTURE["tui.roles.reviewer"] in line_audit  # role localized
    assert "audit-mr-301" in line_audit  # task label literal
    assert (
        "dashboard-specialist" in line_custom
        and FR_FIXTURE["tui.roles.reviewer"] not in line_custom
    )
    assert line_same.count("reviewer") == 1  # agent_role == label stays label literal, once

    text.set_active_locale("en")
    out_en = _info_text_for_tree((node,))
    assert "Reviewer" in out_en and "reviewer" not in out_en

    # Arabic provenance isolates only the role span at paint; custom role stays bare.
    synthetic_locale.install(
        monkeypatch,
        "ar",
        "tui.roles",
        {"tui.roles.reviewer": AR_SHORT_REVIEWER},
    )
    text._sources.cache_clear()
    text.set_active_locale("ar")
    out_ar = _info_text_for_tree((node, custom))
    assert f"{RLI}{AR_SHORT_REVIEWER}{PDI}" in out_ar
    _assert_balanced_isolates(out_ar)
    # Custom role segment (before the meta separator) stays un-isolated literal.
    custom_line = next(line for line in out_ar.splitlines() if "dashboard-specialist" in line)
    custom_role_part = custom_line.split(" · ", 1)[0]
    assert "dashboard-specialist" in custom_role_part
    assert RLI not in custom_role_part and PDI not in custom_role_part

    # Missing ar translation -> English fallback 'Coder' role part painted WITHOUT RLI
    # (even though the genuine Arabic status word beside it is isolated).
    ar_partial = SubagentLine(job_id="j4", label="job-four", status="running", agent_role="coder")
    out_fb = _info_text_for_tree((ar_partial,))
    fb_line = next(line for line in out_fb.splitlines() if "job-four" in line)
    fb_role_part = fb_line.split(" · ", 1)[0]
    assert "Coder" in fb_role_part
    assert RLI not in fb_role_part and PDI not in fb_role_part


def test_localized_role_text_deepcopy_and_pickle_round_trip() -> None:
    original = LocalizedRoleText("Coder (coder)", "coder", "Coder")
    for clone in (copy.deepcopy(original), pickle.loads(pickle.dumps(original))):
        assert type(clone) is LocalizedRoleText
        assert clone == original
        assert (clone.role_name, clone.role_label) == ("coder", "Coder")
        assert relocalized_agent_display(clone) == "Coder (coder)"


def test_listing_forms_isolate_balance_and_no_controls_for_ltr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real shipped ar/ur catalogues: every built-in label is isolated while the
    # addressable `(name)` stays outside RLI…PDI, and every truncation width
    # (settings pane truncate_cells / listing bounded_form) keeps pairs closed.
    for loc in ("ar", "ur"):
        text.set_active_locale(loc)
        for role_id in BUILTIN_ROLE_IDS:
            raw = role_display_label(role_id)
            form = OperatorApp._agent_listing_form(role_id, "")
            assert form == f"{RLI}{raw}{PDI} ({role_id})"
            _assert_balanced_isolates(form)
            relocalized = relocalized_agent_display(OperatorApp._agent_display_form(role_id, ""))
            assert relocalized == form
            _assert_balanced_isolates(relocalized)
            for width in (1, 2, 3, 5, 8, 12, 24, 48):
                _assert_balanced_isolates(truncate_cells(relocalized, width))
            _assert_balanced_isolates(localized_role_listing_form(role_id, "", cap=20))

    # Over-cap RTL label cuts inside bounded_form's room: the cut isolate is
    # closed before the ellipsis rather than leaking onto `(name)`.
    synthetic_locale.install(monkeypatch, "ar", "tui.roles", {"tui.roles.copy_reviewer": "م" * 90})
    text._sources.cache_clear()
    text.set_active_locale("ar")
    bounded = OperatorApp._agent_listing_form("copy-reviewer", "Copy Reviewer")
    _assert_balanced_isolates(bounded)
    assert bounded.endswith("… (copy-reviewer)")

    # LTR locales carry zero bidi isolate controls on every built-in listing form.
    for loc in ("en", "fr", "zh-CN"):
        text.set_active_locale(loc)
        for role_id in BUILTIN_ROLE_IDS:
            for value in (
                OperatorApp._agent_listing_form(role_id, ""),
                relocalized_agent_display(OperatorApp._agent_display_form(role_id, "")),
            ):
                assert not any(c in value for c in ("\u2066", "\u2067", "\u2068", PDI)), (
                    loc,
                    role_id,
                    repr(value),
                )
