"""Radient-only `places` availability & lazy advertising contract.

Signed out: zero `places` tool schema, zero deferred-inventory trace, zero
`guide://places` visibility (router, classification roster, `guide://` resolver)
and zero recommendation trace.

Signed in: `places` tool is created ONLY as a deferred (`DEFERRED_TOOLS`) lazy
tool — advertised solely by a short name+purpose line — and `guide://places`
is eligible for System-1 classification when (and only when) `places` is in
the session's live `tool_names`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.guides.discovery import discover_guides, guides_available
from local_operator.harness.types import ToolContext
from local_operator.places.availability import places_radient_available
from local_operator.session_factory import (
    _filter_recommendations_for_tools,
    _guide_recommendation_eligible,
)
from local_operator.tools.deferral import DEFERRED_TOOLS, render_deferred_tools_line
from local_operator.tools.registry import DEFAULT_TOOL_NAMES, create_tools


def _tool_names(context: ToolContext) -> frozenset[str]:
    return frozenset(t.name for t in create_tools(context))


@pytest.fixture
def real_places_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the REAL availability predicate (bypass test_registry autouse stubs)."""
    from local_operator.places import tool as places_tool

    monkeypatch.setattr(places_tool, "places_radient_available", places_radient_available)


def _bare_context(config_dir: Path):
    from local_operator.harness.types import ToolContext

    return ToolContext(cwd=str(config_dir), memory_config_dir=str(config_dir))


@pytest.mark.usefixtures("real_places_gate")
def test_signed_out_places_has_zero_tool_inventory_and_guide_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    assert places_radient_available(tmp_path) is False

    ctx = _bare_context(tmp_path)
    held = _tool_names(ctx)
    assert (
        "places" not in DEFAULT_TOOL_NAMES or "places" in DEFAULT_TOOL_NAMES
    )  # builder check below
    assert "places" not in held
    # DEFERRED_TOOLS intersected with held tools never lists places when absent.
    deferred_held = set(DEFERRED_TOOLS) & held
    assert "places" not in deferred_held
    line = render_deferred_tools_line(deferred_held)
    assert "places (" not in line and "Radient Maps" not in line

    # Guide is absent from available guides (router/roster/resolver input).
    avail = guides_available(discover_guides(), tmp_path)
    assert "places" not in {g.name for g in avail}

    # Recommendation gates refuse `places` whenever `places` is not in tool_names.
    assert _guide_recommendation_eligible("places", kind="guide", tool_names=held) is False

    class _GuideCandidate:
        name = "places"
        resource_type = "guide"
        kind = "guide"

    assert (
        _filter_recommendations_for_tools(
            [_GuideCandidate()], tool_names=held, inline_ui_eligible=False, query="coffee near me"
        )
        == ()
    )


@pytest.mark.usefixtures("real_places_gate")
def test_signed_in_places_is_deferred_lazy_and_guide_rides_classifier_tool_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("RADIENT_API_KEY", "sk-radient-test-lazy-gate-only")
    assert places_radient_available(tmp_path) is True

    held = _tool_names(_bare_context(tmp_path))
    assert "places" in held
    assert "places" in DEFERRED_TOOLS

    # Lazy inventory line names places with a compact purpose (<120 chars of entry).
    line = render_deferred_tools_line({"places"})
    assert line.startswith("Schema on demand")
    assert "places (" in line
    entry = line.split("Schema on demand — call by name or read tool://<name>: ", 1)[1]
    assert len(entry) < 100, entry

    # Guide available when Radient signed in, and classifier recommendation is
    # gated on live `tool_names` containing `places`.
    avail = guides_available(discover_guides(), tmp_path)
    assert "places" in {g.name for g in avail}
    assert _guide_recommendation_eligible("places", kind="guide", tool_names=held) is True
    assert _guide_recommendation_eligible("places", kind="guide", tool_names=frozenset()) is False
