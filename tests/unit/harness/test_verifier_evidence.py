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
    cited_unmet_images,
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
    three_of_four = _json(
        _row("primary calculation", status="MET", modality="text", refs=("inspection-1",)),
        _row("exact output path", status="MET", modality="text", refs=("inspection-1",)),
        _row("visual layout", status="MET", modality="image", refs=("frame:screen",)),
        _row("peripheral hint", status="UNVERIFIED", modality="text", refs=()),
    )

    # Strict default preserves historical INCONCLUSIVE on any UNVERIFIED row.
    strict_status, strict_findings = assess_completion(three_of_four, _evidence(require_image=True))
    assert strict_status == "INCONCLUSIVE"
    assert "requirement 4 is UNVERIFIED" in strict_findings

    # Critic v2.1 mode: 0 UNMET + 3/4 (75%) evidenced MET + <=1 UNVERIFIED -> PASS.
    v2_ev = _evidence(require_image=True, allow_minor_unverified=True)
    v2_status, v2_findings = assess_completion(three_of_four, v2_ev)
    assert v2_status == "PASS", v2_findings
    assert "MET: primary calculation" in v2_findings
    assert "UNVERIFIED: peripheral hint" in v2_findings

    # 4/5 (80%) and 7/8 (87.5%) with 1 UNVERIFIED also PASS.
    four_of_five = _json(
        _row("r1", status="MET", modality="text", refs=("inspection-1",)),
        _row("r2", status="MET", modality="text", refs=("inspection-1",)),
        _row("r3", status="MET", modality="text", refs=("inspection-1",)),
        _row("r4", status="MET", modality="image", refs=("frame:screen",)),
        _row("r5", status="UNVERIFIED", modality="text", refs=()),
    )
    assert assess_completion(four_of_five, v2_ev)[0] == "PASS"

    seven_of_eight = _json(
        *[
            _row(f"r{i}", status="MET", modality="text", refs=("inspection-1",))
            for i in range(1, 7)
        ],
        _row("r7", status="MET", modality="image", refs=("frame:screen",)),
        _row("r8", status="UNVERIFIED", modality="text", refs=()),
    )
    assert assess_completion(seven_of_eight, v2_ev)[0] == "PASS"

    # Low coverage (1 MET + 3 UNVERIFIED = 25%, or 2/3 = 67%, or 1/2 = 50%) MUST be INCONCLUSIVE!
    low_cov_1_of_4 = _json(
        _row("visual layout", status="MET", modality="image", refs=("frame:screen",)),
        _row("row count matches", status="UNVERIFIED", modality="text", refs=()),
        _row("totals verified", status="UNVERIFIED", modality="text", refs=()),
        _row("git commit clean", status="UNVERIFIED", modality="text", refs=()),
    )
    low_status, low_findings = assess_completion(low_cov_1_of_4, v2_ev)
    assert low_status == "INCONCLUSIVE"
    assert "1/4 MET = 25%" in low_findings
    assert "row count matches" in low_findings
    assert "totals verified" in low_findings
    assert "git commit clean" in low_findings

    two_of_three = _json(
        _row("primary calculation", status="MET", modality="text", refs=("inspection-1",)),
        _row("visual layout", status="MET", modality="image", refs=("frame:screen",)),
        _row("peripheral hint", status="UNVERIFIED", modality="text", refs=()),
    )
    status_2_3, findings_2_3 = assess_completion(two_of_three, v2_ev)
    assert status_2_3 == "INCONCLUSIVE"
    assert "2/3 MET = 67%" in findings_2_3
    assert "peripheral hint" in findings_2_3

    # Even >=75% coverage (6/8 = 75%) fails into INCONCLUSIVE when unverified_count == 2 > 1.
    six_of_eight_two_unv = _json(
        *[
            _row(f"r{i}", status="MET", modality="text", refs=("inspection-1",))
            for i in range(1, 6)
        ],
        _row("r6", status="MET", modality="image", refs=("frame:screen",)),
        _row("unchecked A", status="UNVERIFIED", modality="text", refs=()),
        _row("unchecked B", status="UNVERIFIED", modality="text", refs=()),
    )
    status_6_8, findings_6_8 = assess_completion(six_of_eight_two_unv, v2_ev)
    assert status_6_8 == "INCONCLUSIVE"
    assert "6/8 MET = 75%" in findings_6_8
    assert "2 UNVERIFIED" in findings_6_8
    assert "unchecked A" in findings_6_8 and "unchecked B" in findings_6_8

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


def test_verifier_evidence_item_label_renders_cleanly_in_prompt() -> None:
    ev = VerifierEvidence(
        items=(
            VerifierEvidenceItem(
                evidence_id="frame:final_screen",
                content=_png_image(),
                label="Final desktop screenshot",
            ),
        ),
        allow_minor_unverified=True,
    )
    prompt = ev.prompt()
    assert '- "frame:final_screen" (image): Final desktop screenshot' in prompt
    assert "Image blocks follow in the image-ID order listed above." in prompt
    assert "Required modalities:" not in prompt


def test_gen11_modality_labels_sibling_resolution_preview_fallback_and_cited_unmet_images() -> None:
    img_a = _png_image()
    buf_b = io.BytesIO()
    Image.new("RGB", (20, 14), (210, 40, 60)).save(buf_b, format="PNG")
    img_b = ImageContent(data=base64.b64encode(buf_b.getvalue()).decode("ascii"))
    buf_c = io.BytesIO()
    Image.new("RGB", (24, 16), (40, 200, 80)).save(buf_c, format="PNG")
    img_c = ImageContent(data=base64.b64encode(buf_c.getvalue()).decode("ascii"))

    ev = VerifierEvidence(required_modalities=frozenset({"image"}))

    # Call 1: render_preview returns text summary + image (inspection-1 text, inspection-2 image).
    r1 = ev.record_result(
        ToolResult(
            tool_call_id="c1",
            tool_name="inspect_target",
            content=[TextContent(text="Rendered slide.pptx page 1"), img_a],
        )
    )
    r1_texts = [b.text for b in r1.content if isinstance(b, TextContent)]
    assert "Evidence ID: inspection-1 (text)" in r1_texts
    assert "Evidence ID: inspection-2 (image)" in r1_texts
    assert ev.sibling_ids("inspection-1") == ("inspection-1", "inspection-2")
    assert ev.sibling_ids("inspection-2") == ("inspection-1", "inspection-2")

    # Call 2: text-only shell command (inspection-3 text; NO sibling image).
    r2 = ev.record_result(
        ToolResult(
            tool_call_id="c2",
            tool_name="inspect_target",
            content=[TextContent(text="exit_code: 0\nstdout: ok")],
        )
    )
    assert any(
        isinstance(b, TextContent) and b.text == "Evidence ID: inspection-3 (text)"
        for b in r2.content
    )

    # Call 3: preview with two images (inspection-4 text, inspection-5/6 images).
    ev.record_result(
        ToolResult(
            tool_call_id="c3",
            tool_name="inspect_target",
            content=[TextContent(text="Rendered pages 2-3"), img_b, img_c],
        )
    )

    # 1) Sibling-modality resolution: MET image row citing sibling text ID inspection-1 -> PASS!
    sibling_pass = _json(
        _row("Visual layout clean", status="MET", modality="image", refs=("inspection-1",)),
        _row("Data matches source", status="MET", modality="text", refs=("inspection-3",)),
    )
    status, findings = assess_completion(sibling_pass, ev)
    assert status == "PASS", findings

    # 2) Negative control: MET image row citing text-only command ID inspection-3 -> INCONCLUSIVE!
    no_sibling_img = _json(
        _row("Visual layout clean", status="MET", modality="image", refs=("inspection-3",)),
    )
    bad_status, bad_findings = assess_completion(no_sibling_img, ev)
    assert bad_status == "INCONCLUSIVE"
    assert "cites no image evidence" in bad_findings

    # 3) PreviewUnavailableError relaxation: required_modalities={"image"} relaxes gracefully
    #    when mark_preview_unavailable() is set, letting honest text-assessed rows PASS.
    ev_unavail = VerifierEvidence(required_modalities=frozenset({"image"}))
    ev_unavail.record_result(
        ToolResult(
            tool_call_id="u1",
            tool_name="inspect_target",
            content=[TextContent(text="verified via python3")],
        )
    )
    text_only_verdict = _json(
        _row("Content verified", status="MET", modality="text", refs=("inspection-1",))
    )
    assert assess_completion(text_only_verdict, ev_unavail)[0] == "INCONCLUSIVE"
    ev_unavail.mark_preview_unavailable()
    assert ev_unavail.preview_unavailable is True
    assert assess_completion(text_only_verdict, ev_unavail)[0] == "PASS"
    # Still rejects a dishonest image-modality claim citing text-only evidence!
    dishonest = _json(_row("Looks clean", status="MET", modality="image", refs=("inspection-1",)))
    assert assess_completion(dishonest, ev_unavail)[0] == "INCONCLUSIVE"

    # 4) cited_unmet_images: resolves direct + sibling images for UNMET rows only, capped & deduped.
    unmet_verdict = _json(
        _row("Header matches", status="MET", modality="image", refs=("inspection-5",)),
        _row(
            "Slide 1 chart overlaps title",
            status="UNMET",
            modality="image",
            refs=("inspection-1",),  # sibling resolves to inspection-2 (img_a)
        ),
        _row(
            "Page 2 footer clipped",
            status="UNMET",
            modality="image",
            refs=("inspection-2", "inspection-5", "inspection-6"),  # inspection-2 deduped
        ),
    )
    extracted = cited_unmet_images(unmet_verdict, ev, max_images=2)
    assert len(extracted) == 2
    assert extracted[0].data == img_a.data
    assert extracted[1].data == img_b.data

    # Never leaks images cited only by MET rows.
    met_only_img = _json(
        _row("Visual fine", status="MET", modality="image", refs=("inspection-2",)),
        _row("Wrong total", status="UNMET", modality="text", refs=("inspection-3",)),
    )
    assert cited_unmet_images(met_only_img, ev, max_images=2) == ()
    assert cited_unmet_images("not json", ev) == ()
    assert cited_unmet_images(unmet_verdict, ev, max_images=0) == ()
