"""Unit tests for Critic v2 decoding & aggregation in ``verifier_evidence.py``."""

from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image

from local_operator.harness.types import ImageContent, TextContent, ToolResult
from local_operator.harness.verifier_evidence import (
    VerifierEvidence,
    VerifierEvidenceItem,
    assess_completion,
)


def _png_image() -> ImageContent:
    buf = io.BytesIO()
    Image.new("RGB", (16, 12), (20, 120, 210)).save(buf, format="PNG")
    return ImageContent(data=base64.b64encode(buf.getvalue()).decode("ascii"))


def _evidence(
    *, require_image: bool = False, allow_minor_unverified: bool = False
) -> VerifierEvidence:
    ev = VerifierEvidence(
        items=(VerifierEvidenceItem("frame:screen", _png_image()),),
        required_modalities=frozenset({"image"}) if require_image else frozenset(),
        allow_minor_unverified=allow_minor_unverified,
    )
    ev.record_result(
        ToolResult(
            tool_call_id="c1",
            tool_name="inspect_target",
            content=[TextContent(text="B2 = 42")],
        )
    )
    return ev


def _row(
    name: str,
    status: str = "MET",
    modality: str = "text",
    refs: tuple[str, ...] = ("inspection-1",),
) -> dict[str, object]:
    return {
        "requirement": name,
        "status": status,
        "modality": modality,
        "evidence_ids": list(refs),
        "findings": f"observed {name}",
    }


def _json(*rows: dict[str, object]) -> str:
    return json.dumps({"requirements": list(rows)})


@pytest.mark.parametrize(
    "wrapped",
    [
        "```json\n" + _json(_row("cell B2")) + "\n```",
        "```\n" + _json(_row("cell B2")) + "\n```",
        "Here is my JSON assessment:\n```json\n" + _json(_row("cell B2")) + "\n```\n",
        "Assessment complete:\n" + _json(_row("cell B2")) + "\nEnd of check.",
    ],
)
def test_fence_and_brief_prose_tolerant_json_decoding(wrapped: str) -> None:
    status, findings = assess_completion(wrapped, _evidence())
    assert status == "PASS", findings
    assert "MET: cell B2" in findings


def test_fenced_and_prose_json_with_embedded_triple_backticks_in_strings() -> None:
    ev = _evidence()
    row_with_code_fence = {
        "requirement": "script outputs expected markdown",
        "status": "MET",
        "modality": "text",
        "evidence_ids": ["inspection-1"],
        "findings": "Observed snippet:\n```python\nx = 42\n```\nMatches spec.",
    }
    raw_obj = json.dumps({"requirements": [row_with_code_fence]})

    for candidate in (
        f"```json\n{raw_obj}\n```",
        f"Here is my assessment:\n```json\n{raw_obj}\n```\nDone.",
        f"Assessment:\n{raw_obj}\nComplete.",
    ):
        status, findings = assess_completion(candidate, ev)
        assert status == "PASS", (candidate, findings)
        assert "MET: script outputs expected markdown" in findings

    # Unmatched extra fence outside valid JSON still fails closed.
    unmatched = f"```json\n{raw_obj}\n"
    status_unmatched, findings_unmatched = assess_completion(unmatched, ev)
    assert status_unmatched == "INCONCLUSIVE"
    assert "not one JSON object" in findings_unmatched


def test_fenced_decoder_still_rejects_duplicate_keys_multiple_objects_and_prose_only() -> None:
    ev = _evidence()

    # Duplicate key inside fenced block still fails closed.
    dup = (
        '```json\n{"requirements":[{"requirement":"r","status":"UNMET","status":"MET",'
        '"modality":"text","evidence_ids":["inspection-1"],"findings":"f"}]}\n```'
    )
    status, findings = assess_completion(dup, ev)
    assert status == "INCONCLUSIVE"
    assert 'duplicate key "status"' in findings

    # Two top-level JSON objects fail closed.
    two_objs = _json(_row("a")) + "\n" + _json(_row("b"))
    status, findings = assess_completion(two_objs, ev)
    assert status == "INCONCLUSIVE"
    assert "not one JSON object" in findings

    # Two fenced blocks fail closed.
    two_fences = f"```json\n{_json(_row('a'))}\n```\n```json\n{_json(_row('b'))}\n```"
    status, findings = assess_completion(two_fences, ev)
    assert status == "INCONCLUSIVE"
    assert "not one JSON object" in findings

    # Overly long prose wall before JSON fails closed.
    long_prose = ("prose " * 80) + "\n" + _json(_row("a"))
    status, findings = assess_completion(long_prose, ev)
    assert status == "INCONCLUSIVE"
    assert "not one JSON object" in findings

    # Pure prose VERDICT: PASS without JSON still fails closed.
    status, findings = assess_completion("Everything looks great.\nVERDICT: PASS", ev)
    assert status == "INCONCLUSIVE"
    assert "not one JSON object" in findings

    # Trailing VERDICT: PASS beside an UNMET JSON row NEVER overrides FAIL.
    status, findings = assess_completion(
        _json(_row("missing total", status="UNMET")) + "\nVERDICT: PASS", ev
    )
    assert status == "FAIL"
    assert "UNMET: missing total" in findings


def test_critic_v2_minor_unverified_precision_vs_strict_default() -> None:
    mixed = _json(
        _row("primary calculation", status="MET", modality="text", refs=("inspection-1",)),
        _row("visual layout", status="MET", modality="image", refs=("frame:screen",)),
        _row("peripheral hint", status="UNVERIFIED", modality="text", refs=()),
    )

    # Strict default preserves historical INCONCLUSIVE on any UNVERIFIED row.
    strict_status, strict_findings = assess_completion(mixed, _evidence(require_image=True))
    assert strict_status == "INCONCLUSIVE"
    assert "requirement 3 is UNVERIFIED" in strict_findings

    # Critic v2 mode: 0 UNMET + >=1 evidenced MET + required modalities covered -> PASS.
    v2_ev = _evidence(require_image=True, allow_minor_unverified=True)
    v2_status, v2_findings = assess_completion(mixed, v2_ev)
    assert v2_status == "PASS", v2_findings
    assert "MET: primary calculation" in v2_findings
    assert "UNVERIFIED: peripheral hint" in v2_findings

    # Still FAIL when any UNMET row exists.
    with_unmet = _json(
        _row("primary calculation", status="MET"),
        _row("exact output path", status="UNMET"),
        _row("peripheral hint", status="UNVERIFIED", refs=()),
    )
    assert assess_completion(with_unmet, v2_ev)[0] == "FAIL"

    # Still INCONCLUSIVE when ZERO evidenced MET rows exist (e.g. all UNVERIFIED / echoed example).
    all_unverified = _json(_row("only item", status="UNVERIFIED", refs=("frame:screen",)))
    status_none, findings_none = assess_completion(all_unverified, v2_ev)
    assert status_none == "INCONCLUSIVE"
    assert "requirement 1 is UNVERIFIED" in findings_none

    # Echoing VerifierEvidence.prompt()'s own Example row stays INCONCLUSIVE even in Critic v2 mode.
    [example_line] = [line for line in v2_ev.prompt().splitlines() if line.startswith("Example: ")]
    example_status, _ = assess_completion(example_line.removeprefix("Example: "), v2_ev)
    assert example_status == "INCONCLUSIVE"

    # Still INCONCLUSIVE if a MET row has bad/unknown/wrong-modality citation.
    bad_citation = _json(
        _row("claimed text from image", status="MET", modality="text", refs=("frame:screen",)),
        _row("visual layout", status="MET", modality="image", refs=("frame:screen",)),
    )
    bad_status, bad_findings = assess_completion(bad_citation, v2_ev)
    assert bad_status == "INCONCLUSIVE"
    assert "cites no text evidence" in bad_findings

    # Still INCONCLUSIVE if a required modality has no evidenced MET row.
    missing_img = _json(
        _row("primary calculation", status="MET", modality="text", refs=("inspection-1",)),
        _row("visual layout", status="UNVERIFIED", modality="image", refs=()),
    )
    miss_status, miss_findings = assess_completion(missing_img, v2_ev)
    assert miss_status == "INCONCLUSIVE"
    assert "Required media was not assessed" in miss_findings
