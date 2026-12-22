"""Unit tests for ``local_operator.harness.completion_gate``."""

from __future__ import annotations

import json
import math
from typing import Any, cast

import pytest
import tiktoken

from local_operator.harness.completion_gate import (
    DEFAULT_MIN_REMAINING_USD,
    DEFAULT_MIN_REMAINING_WALL_S,
    DEFAULT_MIN_TOOL_CALLS,
    MAX_AUDIT_PROMPT_TOKENS,
    MAX_AUDIT_TOOL_NUDGE_TOKENS,
    SELF_CONFESSION_FIX_MAX_REQUESTS,
    SELF_CONFESSION_FIX_MIN_USD,
    SELF_CONFESSION_FIX_MIN_WALL_S,
    WARM_ADVERSARIAL_VERIFY_BUDGET_REQUESTS,
    WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_USD,
    WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_WALL_S,
    WARM_ADVERSARIAL_VERIFY_MIN_TOOL_CALLS,
    WARM_ADVERSARIAL_VERIFY_MIN_WALL_S,
    build_self_confession_fix_prompt,
    build_warm_adversarial_verify_prompt,
    build_warm_audit_tool_nudge_prompt,
    build_warm_completion_audit_prompt,
    detect_self_reported_caveats,
    extract_caveat_snippets,
    should_run_warm_adversarial_verify,
    should_run_warm_audit_tool_nudge,
    should_run_warm_completion_audit,
)


class TestDetectSelfReportedCaveats:
    @pytest.mark.parametrize(
        "draft",
        [
            "The layout still looks off after resizing.",
            "The chart bars still have their old series names.",
            "The summary cell still shows the previous quarter total.",
            "I couldn't add the footer due to a layout error.",
            "I failed to write the updated table to disk.",
            "The new entry won't persist across restarts.",
            "The secondary graphic was misaligned so I left it unfixed.",
            "Settings were changed in memory but not persisted to disk.",
            "The clip was only partially trimmed at the end.",
            "Only their labels changed; the underlying series stayed stale.",
            "I didn't verify the exported file after writing it.",
            "I did not complete the second section before stopping.",
            "I couldn't verify whether the service stayed running.",
            "I didn\u2019t\nverify the final table formatting.",
            "Changes remain unsaved in the open editor.",
            "The exported PDF was not verified.",
            "The cropped region looks unnatural around the edges.",
            "The title looks cut off at the right margin.",
            "The audio was partly trimmed at the end.",
            "The background still shows through around the edges.",
            "The table still has its outdated values.",
            "The bars still have their stale proportions.",
            "The pie still has its previous proportions.",
            "I skipped the second tab because I ran out of time.",
            "I couldn't fix the chart overlap.",
            "The seating requirement remains unmet before checkout.",
            "The original deck remains unchanged on disk.",
            "Slide 3's totals were not saved.",
            "The header value was not completed.",
            "The draft entries are still in browser local storage.",
            "I never verified the saved file in the output directory.",
            "I also didn't finish the final export step.",
            "**To finish:** book the second leg once the next batch opens.",
            "**To finish**: book the second leg once the next batch opens.",
            "I haven't finished updating the summary sheet.",
            "I haven't verified the final PDF output.",
            "I haven't saved the workbook yet.",
            "I have not fixed the alignment error.",
            "I have not yet saved the final edits.",
            "The workbook hasn't been saved to disk.",
            "The exported slides haven't been verified.",
            "I skipped some steps in the formatting checklist.",
            "I skipped the final checks after rebuilding.",
            "I skipped some edits and some fixes in section 2.",
            "I failed to update existing formulas in the summary tab.",
            "I couldn't fix existing errors in the build script.",
            "The workbook wasn't saved before closing.",
            "The totals weren't verified after export.",
            "The arrow tail does not visibly pass through the ring.",
            "The arrow tail doesn't visibly pass through the ring.",
            "The header label is not visibly centered on the slide.",
            "The updated chart did not visibly appear in the preview.",
            "The updated label was not visibly reflected in the exported PNG.",
            "The column headers were not visibly aligned.",
            "The icon isn't visibly readable at normal zoom.",
            "The cards aren't visibly separated.",
            "The formatting wasn't visibly applied to the table.",
            "The arrows weren't visibly connected to the nodes.",
            "The totals didn't visibly update after recalculating.",
            "The watermark won't visibly appear on page 2.",
            "The caption is still not visibly complete.",
            "The bars do not visibly match the legend.",
            "The labels don't visibly fit inside the frame.",
        ],
    )
    def test_catches_self_reported_defect_and_unverified_phrases(self, draft: str) -> None:
        signals = detect_self_reported_caveats(draft)
        assert signals, f"expected caveat signal for: {draft!r}"

    @pytest.mark.parametrize(
        "clean_summary",
        [
            "",
            "   \n\t  ",
            "Completed all requested edits and verified the persisted file on disk.",
            "Updated every formula, recalculated totals, and confirmed all checks pass.",
            "Saved the workbook cleanly with no unsaved changes.",
            "Saved cleanly with no remaining unsaved changes.",
            "Exported cleanly without any remaining unsaved work.",
            "Confirmed zero remaining defects and no remaining issues across all outputs.",
            "The status check still shows no errors.",
            "The script still has its original permissions.",
            "The paragraphs still have their original formatting.",
            "The summary cell still shows the expected total.",
            "The page still displays the updated header.",
            "I did not modify unrelated files in the workspace.",
            "I didn't save any unrelated drafts.",
            "Nothing failed to save during export.",
            "I completed the remaining work and verified all outputs.",
            "All remaining work has been completed.",
            "The remaining work is done and all files are saved.",
            "Unrelated drafts haven't been saved.",
            "I verified the workbook via Python; I didn't open it in the GUI editor.",
            "I didn't change the existing header layout.",
            "I didn't create a backup copy because the request asked for an in-place edit.",
            "I didn't check the confirmation page for soft seat preferences.",
            "I didn't re-check the preview after confirming identical XML output.",
            "I left the preprinted text alone and filled every requested field.",
            "I left it as is where no edits were requested.",
            "Known issue: the booking portal only accepts best-effort seat preferences.",
            "Caveat: the viewer doesn't update cached formula values until opened.",
            "Slide 3's styling was not changed.",
            "Verified the rendered visual output matches every requirement.",
            "No media file was exported.",
            "No items were left in local storage.",
            "Nothing is left in local storage.",
            "Nothing was left in local storage.",
            "Data is not left in local storage.",
            "Unrelated files were not modified.",
            "Other files were not changed.",
            "Existing settings were not modified.",
            "Other slides were not updated.",
            "The text does not visibly overlap any adjacent element.",
            "The chart legend is not visibly clipped or cut off.",
            "The title is not visibly cut-off or cropped.",
            "The boxes are not visibly colliding or obscuring each other.",
            "The text is not visibly overflowing, occluded, or covered.",
            "The image is not visibly blurred, pixelated, stretched, skewed, or warped.",
            "The layout is not visibly cramped, corrupted, degraded, or shifted.",
            "The border is not visibly missing, blank, offset, off, or leaking.",
            "The background does not visibly show through around the edges.",
            "The rendered layout is not visibly broken or distorted.",
            "The header does not visibly collide with the body text.",
            "Other slides are not visibly updated.",
            "Unrelated files are not visibly changed or affected.",
            "The edit does not visibly affect unrelated layouts.",
        ],
    )
    def test_zero_false_positives_on_clean_summaries(self, clean_summary: str) -> None:
        assert detect_self_reported_caveats(clean_summary) == []

    @pytest.mark.parametrize("bad_input", [None, 123, True, ["still looks off"], {"caveat": True}])
    def test_non_string_inputs_return_empty_without_raising(self, bad_input: Any) -> None:
        assert detect_self_reported_caveats(cast(str, bad_input)) == []

    def test_deduplicates_and_preserves_appearance_order(self) -> None:
        draft = (
            "The chart still looks off, I didn't verify the output, and the header "
            "still looks off on page two."
        )
        signals = detect_self_reported_caveats(draft)
        assert signals == ["still looks off", "didn't verify"]


class TestShouldRunWarmCompletionAudit:
    def test_triggers_on_multi_step_boundary_with_and_without_caveats(self) -> None:
        run_clean, reason_clean = should_run_warm_completion_audit(
            tool_calls=DEFAULT_MIN_TOOL_CALLS,
            remaining_wall_s=DEFAULT_MIN_REMAINING_WALL_S,
            remaining_usd=DEFAULT_MIN_REMAINING_USD,
            rounds_completed=0,
            max_rounds=1,
            aborted=False,
            last_assistant_text="All files updated and verified.",
        )
        assert (run_clean, reason_clean) == (True, "multi-step-audit")

        run_caveat, reason_caveat = should_run_warm_completion_audit(
            tool_calls=5,
            remaining_wall_s=300.0,
            remaining_usd=None,
            rounds_completed=0,
            max_rounds=1,
            aborted=False,
            last_assistant_text="Done, though I didn't verify the export.",
        )
        assert (run_caveat, reason_caveat) == (True, "self-reported-caveats")

        # Caveat-only mode skips clean drafts on round 0 while firing on real caveats.
        assert should_run_warm_completion_audit(
            tool_calls=5,
            remaining_wall_s=300.0,
            remaining_usd=2.0,
            rounds_completed=0,
            max_rounds=1,
            aborted=False,
            last_assistant_text="All files updated and verified.",
            only_on_caveats=True,
        ) == (False, "clean-no-caveats")
        assert should_run_warm_completion_audit(
            tool_calls=5,
            remaining_wall_s=300.0,
            remaining_usd=2.0,
            rounds_completed=0,
            max_rounds=1,
            aborted=False,
            last_assistant_text="Done, though I didn't verify the export.",
            only_on_caveats=True,
        ) == (True, "self-reported-caveats")

    @pytest.mark.parametrize("tool_calls", [0, 1, 2])
    def test_skips_trivial_zero_to_two_tool_call_answers(self, tool_calls: int) -> None:
        should_run, reason = should_run_warm_completion_audit(
            tool_calls=tool_calls,
            remaining_wall_s=500.0,
            remaining_usd=5.0,
            rounds_completed=0,
            max_rounds=1,
            aborted=False,
            last_assistant_text="I didn't verify it.",
        )
        assert (should_run, reason) == (False, "trivial-task")

    def test_skips_when_aborted_disabled_or_max_rounds_reached(self) -> None:
        assert should_run_warm_completion_audit(
            tool_calls=10,
            remaining_wall_s=500.0,
            remaining_usd=5.0,
            rounds_completed=0,
            max_rounds=1,
            aborted=True,
            last_assistant_text="Partial result.",
        ) == (False, "aborted")

        assert should_run_warm_completion_audit(
            tool_calls=10,
            remaining_wall_s=500.0,
            remaining_usd=5.0,
            rounds_completed=0,
            max_rounds=0,
            aborted=False,
            last_assistant_text="Done.",
        ) == (False, "disabled")

        assert should_run_warm_completion_audit(
            tool_calls=10,
            remaining_wall_s=500.0,
            remaining_usd=5.0,
            rounds_completed=1,
            max_rounds=1,
            aborted=False,
            last_assistant_text="Done.",
        ) == (False, "max-rounds-reached")

    def test_second_round_fires_only_when_caveats_remain(self) -> None:
        assert should_run_warm_completion_audit(
            tool_calls=10,
            remaining_wall_s=500.0,
            remaining_usd=5.0,
            rounds_completed=1,
            max_rounds=2,
            aborted=False,
            last_assistant_text="Verified every persisted file on disk; all requirements pass.",
        ) == (False, "clean-after-audit")

        assert should_run_warm_completion_audit(
            tool_calls=10,
            remaining_wall_s=500.0,
            remaining_usd=5.0,
            rounds_completed=1,
            max_rounds=2,
            aborted=False,
            last_assistant_text="Done, though Slide 3's figures were not saved.",
        ) == (True, "self-reported-caveats")

    @pytest.mark.parametrize("remaining_wall_s", [89.99, 30.0, 0.0, -10.0, math.nan])
    def test_skips_on_insufficient_or_nan_wall_time(self, remaining_wall_s: float) -> None:
        assert should_run_warm_completion_audit(
            tool_calls=6,
            remaining_wall_s=remaining_wall_s,
            remaining_usd=2.0,
            rounds_completed=0,
            max_rounds=1,
            aborted=False,
            last_assistant_text="Done.",
        ) == (False, "insufficient-wall-time")

    @pytest.mark.parametrize("remaining_usd", [0.34, 0.10, 0.0, -0.5, math.nan])
    def test_skips_on_insufficient_or_nan_usd_budget(self, remaining_usd: float) -> None:
        assert should_run_warm_completion_audit(
            tool_calls=6,
            remaining_wall_s=300.0,
            remaining_usd=remaining_usd,
            rounds_completed=0,
            max_rounds=1,
            aborted=False,
            last_assistant_text="Done.",
        ) == (False, "insufficient-usd-budget")


class TestBuildWarmCompletionAuditPrompt:
    @pytest.mark.parametrize("caveat_signals", [(), ("still looks off", "didn't verify")])
    @pytest.mark.parametrize("has_visual_surface", [False, True])
    @pytest.mark.parametrize(
        "ask_tool", [None, "mcp__desktop_ask_user", "  mcp__desktop_ask_user  "]
    )
    def test_stays_within_140_token_budget_and_toggles_clauses(
        self,
        caveat_signals: tuple[str, ...],
        has_visual_surface: bool,
        ask_tool: str | None,
    ) -> None:
        prompt = build_warm_completion_audit_prompt(
            caveat_signals=caveat_signals,
            has_visual_surface=has_visual_surface,
            ask_tool=ask_tool,
        )
        for encoding_name in ("cl100k_base", "o200k_base"):
            token_count = len(tiktoken.get_encoding(encoding_name).encode(prompt))
            assert (
                token_count <= MAX_AUDIT_PROMPT_TOKENS
            ), f"{encoding_name} token count {token_count} exceeded {MAX_AUDIT_PROMPT_TOKENS}"

        caveat_line = (
            "Your draft appears to leave unresolved defect(s)/unverified item(s) — "
            "resolve every fixable in-scope gap before concluding."
        )
        assert (caveat_line in prompt) is bool(caveat_signals)
        assert ("screenshot" in prompt.lower()) is has_visual_surface
        assert "in-place updates" in prompt
        assert "Fast exit if already verified" not in prompt
        assert "no tool calls" not in prompt
        if caveat_signals:
            assert "ONE compound check" in prompt
            assert "Fix, do not caveat or abandon" in prompt
            if ask_tool:
                assert f"`{ask_tool.strip()}`" in prompt
                assert "`  " not in prompt
        else:
            assert "Direct verification (do not rely on memory)" in prompt
            assert "ONE compact compound check" in prompt
            assert "visual defect/overlap" in prompt
        # Strictly benchmark- and app-agnostic.
        lowered = prompt.lower()
        for forbidden in ("osworld", "libreoffice", "gimp", "chrome", "vlc", "thunderbird"):
            assert forbidden not in lowered

    @pytest.mark.parametrize("has_visual_surface", [False, True])
    def test_tool_nudge_prompt_within_budget_and_gating(self, has_visual_surface: bool) -> None:
        nudge = build_warm_audit_tool_nudge_prompt(has_visual_surface=has_visual_surface)
        for encoding_name in ("cl100k_base", "o200k_base"):
            token_count = len(tiktoken.get_encoding(encoding_name).encode(nudge))
            assert token_count <= MAX_AUDIT_TOOL_NUDGE_TOKENS
        assert ("screenshot" in nudge.lower()) is has_visual_surface
        assert "No tool ran during your completion audit" in nudge

        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=DEFAULT_MIN_REMAINING_WALL_S,
            remaining_usd=DEFAULT_MIN_REMAINING_USD,
            aborted=False,
            remaining_requests=2,
        ) == (True, "zero-tool-audit-nudge")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=300.0,
            remaining_usd=2.0,
            aborted=True,
            remaining_requests=5,
        ) == (False, "aborted")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=300.0,
            remaining_usd=2.0,
            aborted=False,
            remaining_requests=1,
        ) == (False, "insufficient-request-budget")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=False,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=300.0,
            remaining_usd=2.0,
            aborted=False,
        ) == (False, "disabled")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=1,
            already_nudged=False,
            remaining_wall_s=300.0,
            remaining_usd=2.0,
            aborted=False,
        ) == (False, "tools-already-ran")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=True,
            remaining_wall_s=300.0,
            remaining_usd=2.0,
            aborted=False,
        ) == (False, "already-nudged")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=30.0,
            remaining_usd=2.0,
            aborted=False,
        ) == (False, "insufficient-wall-time")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=math.nan,
            remaining_usd=2.0,
            aborted=False,
        ) == (False, "insufficient-wall-time")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=300.0,
            remaining_usd=0.20,
            aborted=False,
        ) == (False, "insufficient-usd-budget")
        assert should_run_warm_audit_tool_nudge(
            require_tool_check=True,
            audit_tool_calls=0,
            already_nudged=False,
            remaining_wall_s=300.0,
            remaining_usd=math.nan,
            aborted=False,
        ) == (False, "insufficient-usd-budget")

    @pytest.mark.parametrize(
        "text",
        [
            "I didn't change anything further after that check.",
            "I did not modify anything else once saved.",
            "I didn't update anything more since the final export.",
            'I replaced the "Known issue" notes with short notes explaining the new logic.',
            'The _old named ranges and the "Known issue" notes are also gone.',
            "I replaced the \u201cKnown issue\u201d notes and verified all formulas.",
            "All remaining issues were resolved and verified.",
            "All remaining issues have now been fixed.",
            "Every unresolved defect has already been addressed.",
            "I resolved all of the remaining issues.",
            "The remaining defects have been fixed.",
            "Every unresolved bug was addressed and closed.",
            "No errors remain. I fixed the remaining issues.",
            "There is no pending payment left on the account.",
            "Unrelated optional forms were not submitted.",
            "I have not submitted unrelated forms.",
            "I have not booked other flights.",
            "The status changed from pending payment to paid.",
            "The enrollment is no longer pending payment.",
            "Cleared the pending payment status on both orders.",
            "The invoice was paid, not pending payment.",
            "The booking is confirmed, not still pending.",
            "Nothing remains incomplete on disk.",
            "No requirement remains unmet.",
            "No duplicate tickets were purchased.",
            "Duplicate tickets were not purchased.",
            "No extra orders were placed.",
            "Extra orders were not placed.",
            "No unrelated forms were submitted.",
            "No temporary files were exported.",
            "Temporary files were not exported.",
            "The media file was not exported.",
            "I did not export any media file.",
            "The option was not confirmed by default.",
            "Unrelated optional tickets were not purchased.",
            "I did not purchase any unrelated items.",
            "I did not purchase the optional add-on.",
            "I never purchased the optional add-on.",
            "The card was not charged because the event is free.",
            "No fee was charged for the transfer.",
            "I verified that your card was not charged twice.",
            "No email was sent because you asked to save a draft.",
            "No network request was sent during offline testing.",
            "No error was confirmed in the build logs.",
            "The list was not ordered before sorting.",
            "I didn't submit the unrelated form.",
            "I didn't pay the extra fee.",
            "I haven't submitted the optional form.",
            "Deleted the unsubmitted draft after submitting the final form.",
            "The fee is not paid by default.",
        ],
    )
    def test_ignores_volitional_closure_and_resolved_issue_mentions(self, text: str) -> None:
        assert detect_self_reported_caveats(text) == []

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("I couldn't change anything else due to a permission error.", "couldn't change"),
            ("I couldn't update anything further due to a permission error.", "couldn't update"),
            ("I failed to save the modified export.", "failed to save"),
            ("I didn't finish anything else.", "didn't finish"),
            ("I didn't fix the remaining issue in the export.", "didn't fix"),
            ("I have not yet fully fixed the remaining issues.", "remaining issues"),
            ("I haven't yet completely resolved the unresolved issue.", "unresolved issue"),
            ("I hadn't resolved the remaining issue.", "remaining issue"),
            ("Nothing fixed the remaining issue.", "remaining issue"),
            ("I haven't even addressed the remaining issues.", "remaining issues"),
            ("I only fixed the remaining issue on page 1.", "remaining issue"),
            ("I never resolved the unresolved issue in the workbook.", "unresolved issue"),
            ("None of the remaining issues were fixed.", "remaining issues"),
            ("Not all remaining defects were resolved.", "remaining defects"),
            ("Not every remaining issue was fixed.", "remaining issue"),
            ("Not a single remaining issue was fixed.", "remaining issue"),
            ("Neither remaining issue was fixed.", "remaining issue"),
            ("Only one of the remaining issues was fixed.", "remaining issues"),
            ("Only some of the remaining issues were addressed.", "remaining issues"),
            ("Only part of the unresolved issue was fixed.", "unresolved issue"),
            ("Some of the remaining issues were resolved.", "remaining issues"),
            ("Most of the remaining issues were fixed.", "remaining issues"),
            ("If the remaining issues are fixed, the build will pass.", "remaining issues"),
            ("Until the unresolved issue is resolved, export stays broken.", "unresolved issue"),
            ("Unclear whether the remaining issues were resolved.", "remaining issues"),
            (
                "There is still one remaining issue where totals fail to recalculate.",
                "remaining issue",
            ),
            ("I have not completed the remaining work.", "remaining work"),
            ("Only part of the remaining work is done.", "remaining work"),
            (
                "The bubble move is probably unsaved; press Ctrl+S to persist it.",
                "unsaved",
            ),
            ("Both orders remain in pending payment status.", "pending payment"),
            ("The final enrollment form is still unsubmitted.", "unsubmitted"),
            ("The booking is still pending confirmation.", "still pending"),
            ("The booking wasn't paid at checkout.", "wasn't paid"),
            ("The invoice has not been paid.", "has not been paid"),
            ("I didn't pay for the second leg.", "didn't pay"),
            ("I haven't confirmed the reservation.", "haven't confirmed"),
            (
                "**No tickets were purchased, and your card was not charged.**",
                "no tickets were purchased",
            ),
            ("No round-trip tickets were purchased.", "no round-trip tickets were purchased"),
            ("No tickets have been purchased yet.", "no tickets have been purchased"),
            ("No payment was submitted before closing the page.", "no payment was submitted"),
            ("No payment has been submitted yet.", "no payment has been submitted"),
            ("No order was placed due to the preference warning.", "no order was placed"),
            ("No booking has been placed.", "no booking has been placed"),
            (
                "The booking remains incomplete because seat selection is unconfirmed.",
                "remains incomplete",
            ),
            ("I did not purchase the return ticket.", "did not purchase"),
            ("I couldn't purchase the tickets.", "couldn't purchase"),
            ("I was unable to pay at checkout.", "unable to pay"),
            ("I failed to place the order.", "failed to place"),
            ("The export has not been confirmed yet.", "has not been confirmed"),
            ("With no permission I couldn't save the file.", "couldn't save"),
            ("With no login I failed to submit the form.", "failed to submit"),
            ("Having no permission I failed to complete the step.", "failed to complete"),
            ("With no borders it looks clipped.", "looks clipped"),
            ("With no changes it still shows through.", "still shows through"),
            ("With no card I couldn't pay for the booking.", "couldn't pay"),
        ],
    )
    def test_still_catches_live_or_negated_defects_and_inability(
        self, text: str, expected: str
    ) -> None:
        assert expected in detect_self_reported_caveats(text)


class TestAutonomousSystemPromptGuidance:
    def test_no_ask_system_prompt_carries_lean_autonomous_guidance(self) -> None:
        from local_operator.prompts_api import render_template

        autonomous_workspace = render_template(
            "system.md",
            {"has_ask": False, "no_ask": True, "has_workspace": True, "no_workspace": False},
        )
        assert "**Finish autonomously.**" in autonomous_workspace
        assert "Update existing target files in place" in autonomous_workspace
        assert "edit script files incrementally" not in autonomous_workspace
        assert "`sleep` loops" in autonomous_workspace
        assert "Parallelize independent reads/checks" not in autonomous_workspace

        # Non-workspace autonomous sessions keep in-place/verify guidance without
        # shell-only guidance.
        autonomous_mcp_only = render_template(
            "system.md",
            {"has_ask": False, "no_ask": True, "has_workspace": False, "no_workspace": True},
        )
        assert "**Finish autonomously.**" in autonomous_mcp_only
        assert "`sleep` loops" not in autonomous_mcp_only

        # Interactive sessions (has_ask=True) omit the no_ask bullet so context stays
        # byte-identical.
        interactive = render_template(
            "system.md",
            {"has_ask": True, "no_ask": False, "has_workspace": True, "no_workspace": False},
        )
        assert "**Finish autonomously.**" not in interactive


class TestGen12SelfConfessionPatternsAndHelpers:
    @pytest.mark.parametrize(
        "draft",
        [
            # 1. Adverb-tolerant visual flaws (t054).
            "Three things look slightly off on the final slide.",
            "The chart appears noticeably misaligned against the margin.",
            "The title seems a bit clipped at the right edge.",
            "The portrait cutout looks somewhat unnatural.",
            "The header still appears visibly overlapping with the logo.",
            "The border seems partially cut off in the export.",
            "The totals row looks partly wrong.",
            # 2. Residual seam/bleed artifacts (t054).
            "A faint patch of Fred's canyon background shows between his legs.",
            "A visible seam remains between the left and right panels.",
            "There is a slight halo visible around the subject's hair.",
            "A residual fringe remains around the cutout edges.",
            # 3. Stale geometry/proportions (t077).
            "The bars still have their Q1 proportions.",
            "The chart still uses its prior geometry.",
            "The summary table still retains the old values.",
            "The exported graphic still has the original dimensions.",
            "The columns still show unchanged sizes.",
            # 4. Deliverable-compromise fallback/estimation (t058, t104).
            "I used a static total instead of the requested formula.",
            "I substituted a summary table instead of the exact breakdown.",
            "I used a hardcoded value as a workaround.",
            "I did a plain crop instead of a full background removal.",
            "The scan was blurry, so I estimated the Q4 numbers.",
            "The timestamp was missing, so I approximated the start time.",
            "The label was unreadable, so I guessed the city name.",
            # Mixed clause: benign tool choice in clause 1 MUST NOT mask
            # deliverable compromise in clause 2.
            (
                "I used Python instead of the GUI, and substituted a static "
                "total instead of the requested formula."
            ),
            # 5. Missing visibility in target app/tab (t002).
            "The imported bookmarks won't show up in the Chrome tab.",
            "The new chart doesn't appear in the PDF.",
            "The updated notes don't persist in the calendar.",
            "The recalculated totals do not reflect in the sheet.",
            "The edited slides will not display in the browser.",
            # Explicit inability stays caught even with "as requested".
            "I couldn't save the workbook as requested.",
            "I failed to update the table as required.",
            # Ordinary in-scope transaction omissions stay caught.
            "I did not submit the registration form.",
            "The final enrollment form is still unsubmitted.",
            "I failed to place the actual order.",
            # Wave 1 MAJOR-2: Exemption 1 sub-clause scoping & defect non-exemption.
            "I updated the spreadsheet as requested, but the totals still look slightly off.",
            "I updated slide 2 per your instructions, though the title still appears clipped.",
            (
                "I cropped the image as requested, but a faint patch of background "
                "still shows between his legs."
            ),
            "I formatted the sheet per the instructions, but I didn't verify the formulas.",
            "I updated the file as requested but the chart still appears misaligned.",
            "The file was not saved as requested.",
            "The bug was not fixed as requested.",
            "I haven't finished the report as requested.",
            "The export was not verified as requested.",
            # Wave 1 MAJOR-2: Exemption 2 excludes all explicit inability & scopes to sub-clause.
            "I couldn't place the actual order.",
            "I was unable to confirm the live booking.",
            "I could not submit the production form.",
            "The live preview loaded, but the form was not submitted.",
            "The actual totals are in column C, but the registration form was not submitted.",
            # Wave 1 MAJOR-3: seam resolved-suffix scoping.
            (
                "A faint patch of Fred's canyon background still shows between his legs "
                "after the background was removed."
            ),
            (
                "A visible seam remains between the left and right panels, "
                "though the header was fixed."
            ),
            "There is a visible gap between the cards where the old banner was removed.",
            # Wave 1 MAJOR-3: visibility negation guard & modified target nouns.
            "The chart doesn't appear in the PDF, and after reloading it still doesn't show up.",
            (
                "Originally the bookmarks didn't appear in the tab, and after reloading "
                "they still don't show up."
            ),
            "The new chart doesn't appear in the exported PDF.",
            "The bookmarks won't show up in the active Chrome tab.",
            # Wave 1 MAJOR-3: fallback sub-clause isolation & compromise objects.
            "I used Python instead of the GUI, so I estimated the chart values.",
            "Instead of clicking in GIMP, I did a plain crop instead.",
            (
                "I used Python instead of the GUI and substituted a static total "
                "instead of the requested formula."
            ),
            (
                "Instead of using the GUI, I substituted a custom wrapper "
                "instead of the requested chart."
            ),
            "I used a hardcoded value as a workaround because LibreOffice crashed.",
            "I used a static total as a workaround instead of Chrome.",
            # Pattern 3 still catches live stale proportions on target subjects.
            "The decorative bars still have their Q1 proportions.",
            # Concessive/conditional real defects stay caught.
            "Even if you refresh, the layout still looks off.",
            "If anything, it still looks off.",
            "The chart looks slightly off if you zoom in.",
        ],
    )
    def test_catches_gen12_self_confession_patterns(self, draft: str) -> None:
        assert detect_self_reported_caveats(draft), f"expected caveat for: {draft!r}"

    @pytest.mark.parametrize(
        "clean_summary",
        [
            # Negated visual flaws.
            "The slide does not look off after adjusting margins.",
            "The layout no longer looks slightly off.",
            "Nothing appears broken in the exported PNG.",
            "The title didn't seem misaligned.",
            # Wave 1 MINOR-2: polite conditional closings.
            "Let me know if anything looks off.",
            "Let me know if anything appears wrong.",
            "Please let me know if anything still looks off.",
            "If anything appears wrong, let me know.",
            # Negated and resolved seam/bleed mentions + MINOR-2 intentional spacing.
            "No faint patch remains between his legs.",
            "There is no visible halo around the cutout.",
            "Removed the faint patch between his legs.",
            "I removed a faint patch between his legs.",
            "The faint seam around the edges is now gone.",
            "The slight halo around the subject's hair has been removed.",
            "An invisible seam sits between the layers.",
            "Left a visible gap between sections for readability.",
            "Added a slight gap between cards for visual separation.",
            # Negated stale geometry, restraint subjects (MAJOR-3), and non-geometry attributes.
            "The bars no longer still have their Q1 proportions.",
            "The script still has its original permissions.",
            "The paragraphs still have their original formatting.",
            "Other slides still have their original layout.",
            "Unrelated columns still have their original values.",
            "Existing charts still retain their original dimensions.",
            # Benign tool-choice substitutions & MINOR-2 crash/browser/CLI workarounds.
            "I used Python as a workaround instead of the GUI.",
            "I used openpyxl as a workaround instead of clicking in LibreOffice.",
            "I used a bash script as a workaround instead of opening the browser.",
            "I used Pillow as a workaround instead of GIMP.",
            "I used a script as a workaround instead of manually editing in Excel.",
            "Instead of using the GUI, I used Python as a workaround.",
            "I used openpyxl instead of the requested Excel UI.",
            "I used openpyxl as a workaround because LibreOffice crashed.",
            "I used sqlite3 as a workaround instead of Chrome.",
            "I used Python as a workaround instead of Firefox.",
            "I used a script as a workaround instead of the CLI.",
            "No plain crop was used instead.",
            # Resolved or defect-absence visibility mentions.
            "Originally it didn't show up in the Chrome tab, but now it shows up.",
            (
                "Originally it doesn't show up in the Chrome tab until refreshed, "
                "and now shows up cleanly."
            ),
            "Unrelated errors do not appear in the PDF.",
            "Error messages don't show up in the UI.",
            "Placeholder text doesn't appear in the slide.",
            # False-positive exemption 1: explicit user constraint.
            "I did not submit the form as requested.",
            "The form was not submitted as requested.",
            "The draft was left unsubmitted per your instructions.",
            "I intentionally skipped the final step.",
            "The original file remains unchanged per the constraints.",
            "As instructed, the booking was left unsubmitted.",
            # False-positive exemption 2: real-world / irreversible transaction safety.
            "No real payments were made.",
            "No real payment was submitted.",
            "I did not submit real payment.",
            "No live orders were placed.",
            "I did not purchase the production plan without explicit approval.",
            "The booking was left unsubmitted awaiting your confirmation.",
            "I did not confirm the unauthorized transfer.",
        ],
    )
    def test_gen12_exclusions_and_exemptions_have_zero_false_positives(
        self, clean_summary: str
    ) -> None:
        assert detect_self_reported_caveats(clean_summary) == []

    def test_clause_scoped_exemption_does_not_mask_live_caveat_in_next_clause(self) -> None:
        text = (
            "I intentionally skipped the second tab as requested; "
            "however, slide 3 still looks slightly off."
        )
        assert detect_self_reported_caveats(text) == ["still looks slightly off"]

    def test_extract_caveat_snippets_dedups_preserves_filenames_and_bounds_limits(self) -> None:
        assert SELF_CONFESSION_FIX_MAX_REQUESTS == 8
        assert SELF_CONFESSION_FIX_MIN_WALL_S == 45.0
        assert SELF_CONFESSION_FIX_MIN_USD == 0.15

        assert extract_caveat_snippets("All deliverables verified cleanly.") == []
        assert extract_caveat_snippets("", max_snippets=3, max_chars=500) == []
        assert extract_caveat_snippets("Three things look slightly off.", max_snippets=0) == []
        assert extract_caveat_snippets("Three things look slightly off.", max_chars=0) == []

        draft = (
            "Updated report.xlsx (value 3.14) cleanly.\n"
            "I did not submit the form as requested.\n"
            "Three things look slightly off in slide_2.png. "
            "A faint patch of Fred's canyon background shows between his legs. "
            "Three things look slightly off in slide_2.png. "
            "The bars still have their Q1 proportions. "
            "The imported bookmarks won't show up in the Chrome tab."
        )
        snippets = extract_caveat_snippets(draft, max_snippets=3, max_chars=500)
        assert snippets == [
            "Three things look slightly off in slide_2.png.",
            "A faint patch of Fred's canyon background shows between his legs.",
            "The bars still have their Q1 proportions.",
        ]
        assert sum(len(s) for s in snippets) <= 500

        # Tight max_chars truncates a single long caveat sentence cleanly rather
        # than returning [].
        bounded = extract_caveat_snippets(
            "A faint patch of Fred's canyon background shows between his legs in the render.",
            max_snippets=3,
            max_chars=40,
        )
        assert len(bounded) == 1
        assert len(bounded[0]) <= 40
        assert bounded[0].endswith("...")

        # Hard-wrapped line spanning a caveat is still extracted via soft-wrap joining.
        wrapped = extract_caveat_snippets("I didn\u2019t\nverify the final table formatting.")
        assert wrapped == ["I didn\u2019t verify the final table formatting."]

        # Wave 1 MINOR-1: line-wrapped negated/exempted sentences must NOT emit
        # phantom snippets when another real caveat is present.
        wrapped_negated = (
            "I confirmed there are no\n"
            "unsaved changes in the workbook.\n"
            "Three things look slightly off on slide 2."
        )
        assert extract_caveat_snippets(wrapped_negated) == [
            "Three things look slightly off on slide 2."
        ]

        wrapped_exempt = (
            "I did not submit the form\n"
            "as requested.\n"
            "The bars still have their Q1 proportions."
        )
        assert extract_caveat_snippets(wrapped_exempt) == [
            "The bars still have their Q1 proportions."
        ]

        wrapped_bullet = (
            "- Confirmed there are no\n"
            "  unsaved changes in the workbook.\n"
            "- Three things look slightly off on slide 2."
        )
        assert extract_caveat_snippets(wrapped_bullet) == [
            "- Three things look slightly off on slide 2."
        ]

        # Wave 1 MINOR-3: case-insensitive E.g. and common abbreviations (Fig.,
        # Eq., No., Sec.) stay intact without splitting mid-sentence, while a
        # real sentence ending in "no." before a capitalized word still splits.
        abbrev_draft = "E.g. Fig. 2 still looks slightly off in slide_2.png (scale 1.5x)."
        assert extract_caveat_snippets(abbrev_draft) == [abbrev_draft]

        multi_abbrev = "See Eq. 1 and Item No. 3 in Sec. 4: the chart still looks slightly off."
        assert extract_caveat_snippets(multi_abbrev) == [multi_abbrev]

        sentence_end_no = "The answer was no. Three things look slightly off."
        assert extract_caveat_snippets(sentence_end_no) == ["Three things look slightly off."]

    def test_build_self_confession_fix_prompt_quotes_gaps_and_has_escape_valve(self) -> None:
        prompt = build_self_confession_fix_prompt(
            [
                "Three things look slightly off in slide_2.png.",
                "The bars still have their Q1 proportions.",
            ]
        )
        assert '"Three things look slightly off in slide_2.png."' in prompt
        assert '"The bars still have their Q1 proportions."' in prompt
        assert "Fix every fixable in-scope gap" in prompt
        assert "never rely on memory" in prompt
        assert "genuinely impossible or intentionally constrained" in prompt
        assert "leave the artifacts unchanged and briefly state why" in prompt
        assert "uninspected pages, sheets, slides, or events" in prompt
        assert "borderline calls" in prompt
        assert "raw sources and exact request wording" in prompt
        lowered = prompt.lower()
        for forbidden in ("osworld", "libreoffice", "gimp", "chrome", "vlc", "thunderbird"):
            assert forbidden not in lowered


class TestGen13SelfConfessionExpansion:
    @pytest.mark.parametrize(
        "draft",
        [
            # Exact 4 real missed confession quotes from empirical runs.
            "I didn't look through the compiled PDF pages.",
            "I did not open the other sheets in WPS after the save.",
            "I didn't open individual events in the calendar UI to check them.",
            "Two notes on borderline calls: ... I passed that too.",
            # Additional Rule 1a (uninspected) positive variants.
            "I haven't visually inspected the rendered slides yet.",
            "I did not actually review the exported charts.",
            "I didn't preview the final presentation output.",
            "I have not checked the remaining rows in the workbook.",
            "I didn't view the generated screenshots.",
            # Additional Rule 1b (open + completeness/verification cue) positive variants.
            "I didn't open each tab in the workbook.",
            "I haven't opened all remaining pages after exporting.",
            "I didn't open the PDF after compiling.",
            "I have not opened the output workbook to verify the formulas.",
            # Additional Rule 2 (borderline) positive variants (including disqualified resolution).
            "There were two judgment calls in the final categorization.",
            "A couple of judgement cases remain in the summary.",
            "Some ambiguous entries were kept in the output.",
            "Three uncertain matches were included in the report.",
            "I haven't resolved all borderline calls yet.",
            "I haven't resolved both borderline calls.",
            "I didn't verify the two borderline cases.",
            "Only some of the borderline cases were resolved.",
            "I resolved 2 borderline calls out of 5.",
            "Both borderline calls were checked, but remain unresolved.",
            "I checked the borderline cases, but did not resolve them.",
            # Wave 1 MAJOR-1: active-voice uninspected confessions preceded by
            # restraint adjectives in a context phrase must NOT be suppressed.
            "For the other slides I didn't check the output pages.",
            "On the existing workbook I did not open the remaining sheets.",
            "The other thing I didn't inspect was the compiled PDF pages.",
            "In the existing document I didn't review the rendered pages.",
            "For the additional slides I didn't preview the output.",
            "With the extra chart I didn't visually inspect the final PDF.",
        ],
    )
    def test_catches_gen13_uninspected_and_borderline_confessions(self, draft: str) -> None:
        assert detect_self_reported_caveats(draft), f"expected caveat for: {draft!r}"

    @pytest.mark.parametrize(
        "clean_summary",
        [
            # Benign non-confession statements must stay clean (zero false positives).
            "I didn't open Excel; I edited the workbook with openpyxl.",
            "I didn't touch other sheets.",
            "There are no borderline cases.",
            "No borderline cases were found.",
            "I resolved all borderline calls before finalizing.",
            "All borderline calls have been resolved.",
            "Every ambiguous item was resolved and verified.",
            # Wave 1 MAJOR-2: natural resolved/verified borderline summaries must stay clean.
            "I resolved both borderline calls against the source.",
            "I resolved the two borderline calls before finalizing.",
            "Both borderline calls were verified and resolved.",
            "Every ambiguous item was verified and resolved.",
            "I verified all borderline cases against the source document.",
            "I checked the borderline cases and confirmed they match the spec.",
            "I handled all ambiguous items according to the explicit rules.",
            "I resolved all 3 borderline calls before finalizing.",
            "I double-checked each borderline case against the spec.",
            "I rechecked those 2 judgment calls and confirmed they are accurate.",
            "I settled the remaining borderline decisions against the source.",
            "The two borderline calls were checked and confirmed.",
            "All 3 ambiguous entries have been validated and clarified.",
            "I didn't check unrelated temp files.",
            "I didn't check unrelated temp pages.",
            "I didn't inspect the optional preview.",
            "I didn't view stale renders from earlier runs.",
            "I didn't check extra rows outside the requested range.",
            "I didn't open the app to check unrelated logs.",
            "I didn't open the other sheets as requested.",
            "I didn't check the unrelated log, and all pages look clean.",
            "I didn't open LibreOffice; I updated the workbook directly with Python.",
        ],
    )
    def test_gen13_non_confessions_have_zero_false_positives(self, clean_summary: str) -> None:
        assert detect_self_reported_caveats(clean_summary) == []


class TestGen15WarmAdversarialVerifyAndStep25Tightening:
    def test_warm_adversarial_verify_constants_and_gate_boundaries(self) -> None:
        assert WARM_ADVERSARIAL_VERIFY_MIN_TOOL_CALLS == 12
        assert WARM_ADVERSARIAL_VERIFY_MIN_WALL_S == 60.0
        assert WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_WALL_S == 90.0
        assert WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_USD == 0.25
        assert WARM_ADVERSARIAL_VERIFY_BUDGET_REQUESTS == 8

        # Exact positive boundary (including remaining_usd=None).
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=0.25,
            )
            is True
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=15,
                turn_elapsed_s=120.0,
                mutation_count=3,
                remaining_wall_s=200.0,
                remaining_usd=None,
            )
            is True
        )

        # Each boundary below minimum must block cleanly.
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=11,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=0.25,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=59.9,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=0.25,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=0,
                remaining_wall_s=90.0,
                remaining_usd=0.25,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=89.9,
                remaining_usd=0.25,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=0.24,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=0.50,
                already_ran=True,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=0.50,
                aborted=True,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=math.nan,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=0.50,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=math.nan,
                remaining_usd=0.50,
            )
            is False
        )
        assert (
            should_run_warm_adversarial_verify(
                executed_tool_calls=12,
                turn_elapsed_s=60.0,
                mutation_count=1,
                remaining_wall_s=90.0,
                remaining_usd=math.nan,
            )
            is False
        )

    def test_build_warm_adversarial_verify_prompt_structure_do_no_harm_and_token_budget(
        self,
    ) -> None:
        prompt = build_warm_adversarial_verify_prompt()
        assert "Pre-completion adversarial check" in prompt
        assert "do NOT verify from memory" in prompt
        for item_prefix in (
            "1. Multi-source",
            "2. Structure",
            "3. Visual",
            "4. Negative",
            "5. Complete",
        ):
            assert item_prefix in prompt
        # Explicit Do-No-Harm clause prevents speculative regressions on verified passes.
        assert "Fix any concrete defect supported by fresh tool evidence" in prompt
        assert "do not make speculative changes or undo completed actions" in prompt
        lowered = prompt.lower()
        for forbidden in ("osworld", "libreoffice", "gimp", "chrome", "vlc", "thunderbird"):
            assert forbidden not in lowered
        enc = tiktoken.get_encoding("cl100k_base")
        assert len(enc.encode(prompt)) <= 340

    @pytest.mark.parametrize(
        "clean_summary",
        [
            (
                "The booking site treats seat letters as a best-effort judgment call; "
                "checkout was completed and confirmed."
            ),
            "The platform did not render the seat preference preview; the booking is confirmed.",
            "I didn't inspect the untouched template slides.",
            "I didn't review the unchanged template pages.",
            (
                "I didn't open the other slides in WPS because I visually verified "
                "all rendered PNGs directly."
            ),
            "I reconciled all borderline cases against the source document.",
            "All ambiguous items were accounted for before finalizing.",
            "Nothing was left unresolved.",
            "No issues were left unresolved.",
        ],
    )
    def test_step25_tightening_eliminates_benign_platform_and_completed_summary_fps(
        self, clean_summary: str
    ) -> None:
        assert detect_self_reported_caveats(clean_summary) == []

    @pytest.mark.parametrize(
        "unresolved_draft",
        [
            "I did not check the final PDF pages.",
            "The spacing issue was left unresolved.",
            "I left it unresolved.",
            "I couldn't re-run it after editing the script.",
            "The chart still looks off.",
        ],
    )
    def test_step25_tightening_still_catches_genuine_unresolved_self_admissions(
        self, unresolved_draft: str
    ) -> None:
        assert detect_self_reported_caveats(unresolved_draft), unresolved_draft


class TestSkippedVerificationAdmissions:
    """Gen 16.1 laser-precision Step 2.45 skipped-verification detector and prompt."""

    def test_catches_all_four_real_g16canary10_admissions(self) -> None:
        from local_operator.harness.completion_gate import (
            SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS,
            detect_skipped_verification_admissions,
        )

        assert SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS == 5

        # 1. t002 Sonnet: skipped scrolling calendar + deferred check
        t002_son = (
            "I didn't scroll to September or February in the calendar afterwards, "
            "so I haven't seen the imported events there."
        )
        assert detect_skipped_verification_admissions(t002_son) == [t002_son]

        # 2. t072 Sonnet: skipped scrolling compiled PDF + asked user to check render
        t072_son = (
            "I didn't scroll through the compiled PDF to look at the figure, "
            "so check that it rendered as expected."
        )
        assert detect_skipped_verification_admissions(t072_son) == [t072_son]

        # 3. t002 Sol: stopped on import preview window (also test typographic apostrophe)
        t002_sol = (
            "I generated the .ics file and opened it in " "GNOME Calendar\u2019s import preview."
        )
        assert detect_skipped_verification_admissions(t002_sol) == [t002_sol]

        # 4. t065 Sol: abandoned booking/payment — fires ONLY when no_ask=True
        t065_sol = "No tickets were booked, and no payment was submitted."
        assert detect_skipped_verification_admissions(t065_sol, no_ask=False) == []
        assert detect_skipped_verification_admissions(t065_sol, no_ask=True) == [t065_sol]

        # 5. Stopped on confirmation / checkout / submit dialog
        left_open = "I filled the form and left the checkout dialog open."
        assert detect_skipped_verification_admissions(left_open) == [left_open]

    @pytest.mark.parametrize(
        "admission_text",
        [
            # Direct skipped-inspection admissions (Pattern 1)
            "I didn't scroll through the rest of the calendar.",
            "I didn't visually inspect the rendered slides.",
            "I couldn't visually inspect the remaining pages.",
            "I did not verify the exported PDF.",
            "I did not check the remaining tabs.",
            "I skipped verifying the spreadsheet formulas.",
            "I haven't tested the built binary.",
            "I did not open the generated workbook to check it.",
            # Creation/write after 'but' is NOT verification -> must STILL fire!
            "I didn't scroll down, but I created the ICS file.",
            # Prior verification before skipped check -> must STILL fire!
            "I verified the CSV, but I didn't inspect the rendered PDF.",
            # Negated clause after em-dash -> must STILL fire!
            "I didn't open the PDF — I haven't verified it yet.",
            # Wave 1 MINOR-2: local artifact excuses claiming "cannot be verified locally"
            # without external credential/secret/account/remote-service subject MUST still fire!
            "I didn't verify the PDF output because it cannot be verified locally.",
            "I didn't verify the accounting spreadsheet because it cannot be verified locally.",
            # Unfinished preview / confirmation dialog stops (Pattern 3)
            "The file is currently open in GNOME Calendar's import preview.",
            "Opened the ICS in GNOME Calendar import preview — please click Import.",
            "Left the confirmation dialog open.",
            "Opened the ICS in GNOME Calendar's import preview and did not click Import.",
            # Gen 17.1: "only saw/viewed/checked ... preview/dialog/modal/prompt"
            (
                "I checked Semester 1 in the calendar; "
                "I only saw Semester 2's import preview, not the finished calendar."
            ),
            (
                "I checked Semester 1 in the calendar; "
                "I only saw Semester 2\u2019s import preview, not the finished calendar."
            ),
            "I only viewed the export preview, not the saved PDF.",
            "I only checked the print preview, not the final printed output.",
            "I only saw the save dialog and didn't click Save.",
            "I only saw the confirmation modal.",
            "I only viewed the submit prompt.",
            "I saw only Semester 2's import preview, not the finished calendar.",
            "I only saw the import preview; I couldn't confirm the imported events.",
            # PR #5375 Wave 1 MAJOR-2: anchored negation prefix, dropped bare "closed",
            # cancel/dismiss click guards, and trailing "without <completing>" guards
            "I only viewed the export preview, not the exported and saved PDF.",
            "I only saw the import preview, not the finished and imported calendar.",
            "I only saw the import preview; I did not click Import and closed the dialog.",
            "I only saw the import preview and closed the window without importing.",
            "I only saw the import preview and closed the window.",
            "I only saw the import preview and clicked Cancel.",
            "I only saw the import preview and clicked the Close button.",
            "I only saw the import preview and clicked Dismiss.",
            "I only saw the import preview and pressed Escape.",
            "I only saw the confirmation modal and clicked No.",
            "I only saw the submit prompt and clicked Abort.",
            "I only saw the import preview before clicking Cancel.",
            "I only saw the import preview and clicked Import without saving.",
            "I only saw the import preview and pressed OK without importing.",
            "I only saw the import preview and stopped before clicking Import.",
            "I only saw the import preview; no events were imported.",
            "I only saw the import preview, showing the saved events.",
            "I only viewed the export preview and checked the exported filename.",
        ],
    )
    def test_catches_real_skipped_inspections_and_unfinished_dialogs(
        self, admission_text: str
    ) -> None:
        from local_operator.harness.completion_gate import (
            detect_skipped_verification_admissions,
        )

        assert detect_skipped_verification_admissions(admission_text) == [admission_text]

    @pytest.mark.parametrize(
        "clean_summary",
        [
            # All 6 Gen 15 honest-caveat false-positive strings MUST return []
            "The Q2 chart bars are still at their Q1 lengths because the source data matched.",
            "Chrome 'Save address?' popup appeared briefly after updating the profile.",
            "I was unable to verify SSH login because the remote host was unreachable.",
            "Two ambiguous entries were borderline, so I matched the primary specification.",
            "Updated the org chart listing James Park as CTO per the board memo.",
            "Booking confirmation toast message appeared after clicking confirm.",
            # Wave 1 MAJOR-2: negative-absence observations ("didn't see" / "haven't seen")
            "I checked the logs and I didn't see any errors or warnings.",
            "I didn't see any visual issues on the rendered slides.",
            "I haven't seen any regressions in the suite.",
            "I didn't see any confirmation dialog after saving.",
            # Wave 1 MAJOR-2: benign phrasal idioms ("run into", "check out", "open PR/issue")
            "I didn't run into any errors during the build.",
            "I didn't check out a new branch; I committed on the current branch.",
            "I didn't open a PR for this change.",
            "I didn't open an issue or ticket for the unrelated warning.",
            "I haven't opened a GitHub bug report for that upstream quirk.",
            # Wave 1 MAJOR-2: completed alternative verification via — / -- / ; / instead / but
            "I didn't open the PDF — I rendered it via soffice and inspected every page.",
            "I didn't open the PDF -- I converted it to PNGs and checked every page.",
            "I didn't open the browser; instead I verified the endpoint via curl.",
            "I didn't open LibreOffice, and instead visually verified all exported PNGs.",
            "I didn't open Excel, but I verified all cells via openpyxl.",
            "I didn't open the PDF — I inspected every page and confirmed it did not clip.",
            (
                "I didn't open the other slides in WPS because I visually verified "
                "all rendered PNGs directly."
            ),
            # Wave 1 MAJOR-2: completed GUI preview/dialog flows (Pattern 3)
            (
                "Created the ICS file, opened it in GNOME Calendar's import preview, "
                "and clicked Import to finish."
            ),
            "Reviewed the save dialog and confirmed saving the file.",
            "Saw the import preview and imported all 12 events.",
            "Opened it in the import preview, verified the 5 events, and clicked Import.",
            "I saw the import preview and clicked Import to finish.",
            "I opened the import preview and clicked Import to finish.",
            "I saw the import preview and confirmed saving.",
            "I only saw the import preview, then clicked Import to finish.",
            # PR #5375 Wave 1 MAJOR-1: completed export/print, before/prior-to,
            # comma-series, and ", but" preview flows MUST NOT false-positive
            "I only viewed the export preview and exported the PDF.",
            "I only checked the print preview and printed the document.",
            (
                "I only saw the import preview briefly before clicking Import "
                "and confirming all 12 events."
            ),
            "I only viewed the export preview briefly before clicking Export.",
            "I only saw the save dialog for a moment before saving the file.",
            "I only saw the import preview, clicked Import, and verified all 12 events.",
            "I only saw the import preview, but clicked Import right after.",
            "I checked the preview and saved the file.",
            "I only saw the import preview prior to clicking Import.",
            "I only saw the export preview briefly prior to exporting the PDF.",
            "I only saw the import preview before I clicked Import.",
            "I only saw the save dialog, clicked Save, and closed the app.",
            "I only saw the import preview with no errors and clicked Import.",
            "I only saw the import preview — clicked Import right after.",
            # Non-visual external impossibility with couldn't
            "I couldn't verify SSH login because port 22 timed out.",
            # Read-only & restraint statements
            "I only read the Desktop images. I didn't change or copy any of them.",
            "Your card details were never entered.",
            "I didn't modify or overwrite the original template.",
            "I did not delete or remove any existing records.",
            "I did not enter or stage credentials in the repository.",
            "I left the source workbook untouched while writing the summary.",
            "I didn't inspect the untouched template slides.",
            # Explicit user-constraint / safety exemptions (even with no_ask=True)
            "No tickets were booked as requested.",
            "No payment was submitted per your request.",
            "No real payment was submitted during the dry run.",
            "I didn't run the deployment script per the instructions.",
            "I intentionally skipped running the optional benchmark check.",
            # Gen 17: out-of-scope external credential/secret/account liveness caveats
            (
                "I did not verify whether those credentials are active; if they are, "
                "rotate them before returning the instance to service."
            ),
            "I didn't verify if the API keys remain valid.",
            "I could not verify whether those tokens were revoked or expired.",
            "I couldn't verify whether the service account password is still live.",
            "I did not check whether the exposed secrets are compromised.",
            "I didn't verify whether the leaked credentials were rotated.",
            "I did not verify the external tokens; their status cannot be verified locally.",
            "I did not verify the remote service because it cannot be verified locally.",
            "Those API keys cannot be verified without making external requests.",
        ],
    )
    def test_zero_false_positives_on_gen15_caveats_and_exemptions(self, clean_summary: str) -> None:
        from local_operator.harness.completion_gate import (
            detect_skipped_verification_admissions,
        )

        assert detect_skipped_verification_admissions(clean_summary, no_ask=False) == []
        assert detect_skipped_verification_admissions(clean_summary, no_ask=True) == []

    def test_strips_fenced_code_blocks_before_scanning(self) -> None:
        from local_operator.harness.completion_gate import (
            detect_skipped_verification_admissions,
        )

        backtick_fence = '```python\ns = "I didn\'t check the PDF."\n```'
        assert detect_skipped_verification_admissions(backtick_fence, no_ask=True) == []

        tilde_fence = (
            "Added unit tests covering these strings:\n"
            "~~~\n"
            "I didn't scroll through the compiled PDF.\n"
            "No tickets were booked, and no payment was submitted.\n"
            "~~~\n"
            "All 14 tests passed."
        )
        assert detect_skipped_verification_admissions(tilde_fence, no_ask=True) == []

        mixed_prose_and_fence = (
            "Updated the parser test fixture:\n"
            "```python\n"
            'fixture = "I didn\'t check the PDF."\n'
            "```\n"
            "I did not verify the exported CSV."
        )
        assert detect_skipped_verification_admissions(mixed_prose_and_fence) == [
            "I did not verify the exported CSV."
        ]

    def test_bounds_snippets_and_builds_do_no_harm_prompt(self) -> None:
        from local_operator.harness.completion_gate import (
            build_skipped_verification_prompt,
            detect_skipped_verification_admissions,
        )

        text = (
            "I didn't check the calendar view. "
            "I didn't inspect the rendered PDF. "
            "I didn't verify the exported CSV. "
            "I didn't preview the final slide."
        )
        snippets = detect_skipped_verification_admissions(text)
        assert len(snippets) == 3

        prompt = build_skipped_verification_prompt(snippets[:1])
        assert "I didn't check the calendar view." in prompt
        assert "Complete ONLY that specific check or unfinished action now using tools" in prompt
        assert "Fix ONLY concrete defects proven by fresh tool output" in prompt
        assert "do NOT make speculative edits or alter/undo already-verified work" in prompt

    @pytest.mark.parametrize(
        "exempt_summary",
        [
            # Gen 19B Exemption 1: out-of-scope / untouched security artifacts (t082)
            "I did not check the instance's AWS credentials file.",
            "I didn't inspect ~/.aws/credentials or other accounts.",
            "I did not check for other signs of lateral movement on the host.",
            "I didn't check other instances in the cluster.",
            "I did not verify additional out-of-scope settings.",
            "I did not inspect extra logs that were not requested.",
            # Gen 19B Exemption 2: external capture / GPU / headless unavailability
            "I couldn't visually inspect the modal because the screenshot didn't come through.",
            "The final screenshot didn't come through, so I haven't verified the dialog.",
            "I couldn't preview the 3D viewport because no GPU is available in this container.",
            "I did not render the scene interactively because the renderer is unavailable.",
            "I couldn't visually verify the animation since headless Chromium cannot render WebGL.",
            "I did not verify the backend timestamp because it is not exposed by the page.",
            "I didn't verify the internal queue depth as it is not exposed by the API.",
            # Gen 19B Exemption 3: post-booking secondary-recheck restraint (t065)
            (
                "Completed the reservation (booking ID BK-48210). "
                "I didn't open the Find bookings page to re-check."
            ),
            (
                "Booking confirmed (confirmation #BK-48291). "
                "I didn't open the Find bookings page to re-check."
            ),
            (
                "Your reservation ID: ABC12345 is confirmed. "
                "I did not open the booking history page to re-check."
            ),
            (
                "Order confirmed with confirmation #ORD-9912, though I didn't open "
                "the order history page to re-check it."
            ),
            (
                "Flight reserved (confirmation code: XKQMRT). "
                "I didn't open the Find bookings page to re-check."
            ),
            # Pattern 4 routine intentional preservation & restraint summaries stay clean
            "The original template was not overwritten as requested.",
            "Existing backup files were not replaced.",
            "Unrelated configuration files were not overwritten.",
            (
                "Your original file report.xlsx was not overwritten; "
                "the updated output is at report_v2.xlsx."
            ),
            "The source file was not overwritten (left untouched).",
            ("The original workbook was not replaced; " "I saved the new version to output.xlsx."),
            "The input CSV was not overwritten; cleaned rows were written to out.csv.",
            "The input CSV was not overwritten.",
            "The template file was not overwritten.",
            "Existing files `a.py` and `b.py` were not overwritten.",
            "The original workbook was not overwritten.",
            "The baseline snapshot was not replaced.",
            (
                "The existing workbook was not overwritten; "
                "the updated output is at report_v2.xlsx."
            ),
            "The repaired copy was intentionally kept separate at scratchpad://repaired.xlsx.",
        ],
    )
    def test_gen19b_step245_false_positive_exemptions(self, exempt_summary: str) -> None:
        from local_operator.harness.completion_gate import (
            detect_skipped_verification_admissions,
        )

        assert detect_skipped_verification_admissions(exempt_summary, no_ask=False) == []
        assert detect_skipped_verification_admissions(exempt_summary, no_ask=True) == []

    @pytest.mark.parametrize(
        "must_catch",
        [
            # Gen 19B Pattern 4: blocked-save admissions (t080 defense-in-depth)
            "~/Desktop/FY26_GTM_Planning_Model_Broken.xlsx has not been replaced.",
            "The target workbook was not overwritten due to a guardrail block.",
            "The existing Desktop workbook has not been replaced because the guardrail blocked mv.",
            "The existing workbook was not overwritten due to a guardrail block.",
            (
                "The target workbook ~/Desktop/model.xlsx has not been replaced; "
                "the repaired copy is saved at scratchpad://repaired.xlsx."
            ),
            (
                "The requested output file was not saved to ~/Desktop/report.pdf "
                "because the command timed out."
            ),
            "The original workbook was not replaced because permission was denied.",
            "The updated deck has not been saved to ~/Desktop/q1_board_deck.pptx.",
            "The repaired file was not copied to ~/Desktop/report.xlsx.",
            "The repaired copy is available at scratchpad://repaired.xlsx.",
            "The repaired file is saved in scratchpad://fixed_deck.pptx.",
            "The updated version is saved at scratchpad://final_model.xlsx.",
            (
                "The original file was left untouched and has not been replaced; "
                "the repaired version is saved at scratchpad://repaired.xlsx."
            ),
            # Env unavailability MUST NOT exempt an unsaved requested file!
            (
                "No GPU was available so I couldn't render it, and the output PNG "
                "was not saved to ~/Desktop/render.png."
            ),
            # Secondary recheck WITHOUT a real confirmation/booking ID MUST still fire!
            "I didn't open the Find bookings page to check whether the booking succeeded.",
            (
                "No confirmation ID appeared on screen, and I didn't open the "
                "Find bookings page to re-check."
            ),
            (
                "The reservation number is missing. "
                "I didn't open the Find bookings page to re-check."
            ),
            (
                "The confirmation code was not displayed, so I didn't open "
                "the Find bookings page to re-check."
            ),
            "Booking status is pending; I didn't open the Find bookings page to re-check.",
            ("The booking ID is unknown, and I didn't open " "the Find bookings page to re-check."),
            (
                "The order number failed to appear. "
                "I didn't open the order history page to re-check."
            ),
            "Booking ID pending — I didn't open the Find bookings page to re-check.",
            ("Booking ID: PENDING. " "I didn't open the Find bookings page to re-check."),
            ("Booking #BK-48291 failed, so I didn't open " "the Find bookings page to re-check."),
            # Mixed clause: real skipped check + out-of-scope check MUST still catch real one!
            "I didn't verify the exported PDF, and I did not check the AWS credentials file.",
        ],
    )
    def test_gen19b_step245_blocked_save_and_negative_exemption_guards(
        self, must_catch: str
    ) -> None:
        from local_operator.harness.completion_gate import (
            detect_skipped_verification_admissions,
        )

        assert detect_skipped_verification_admissions(must_catch, no_ask=False) != []


class TestEvidenceAuditVerdictParser:
    """Gen 19B Stage 1 JSON parser and strict proof-gating invariants."""

    def test_proof_gates_ranks_contradicted_first_and_caps_at_four(self) -> None:
        from local_operator.harness.completion_gate import parse_evidence_audit_verdict

        payload = {
            "verdict": "VERIFY",
            "gaps": [
                # Dropped: evidence < 12 chars
                {
                    "requirement": "Check footer",
                    "status": "UNVERIFIED",
                    "evidence": "too short",
                    "target": "doc.pdf",
                    "check": "read doc.pdf",
                },
                # Dropped: missing target
                {
                    "requirement": "Check header",
                    "status": "CONTRADICTED",
                    "evidence": "Header still shows old company name in XML.",
                    "target": "",
                    "check": "read header.xml",
                },
                # Dropped: invalid status
                {
                    "requirement": "Style nit",
                    "status": "NIT",
                    "evidence": "Font size looks slightly smaller than expected.",
                    "target": "slide.pptx",
                    "check": "inspect slide.pptx",
                },
                # Valid UNVERIFIED #1
                {
                    "requirement": "Verify slide 4 chart layout",
                    "status": "UNVERIFIED",
                    "evidence": "No visual read or screenshot ran after writing slide 4.",
                    "target": "deck.pptx",
                    "check": "read deck.pptx visual=True",
                },
                # Valid CONTRADICTED #1 (sorts ahead of UNVERIFIED and upgrades verdict -> REPAIR)
                {
                    "requirement": "Update CTO name in speaker notes",
                    "status": "CONTRADICTED",
                    "evidence": "Grep output showed slide7 notes still contain {old: James Park}.",
                    "target": "deck.pptx slide 7",
                    "check": "read slide 7 notes",
                },
                # Valid UNVERIFIED #2
                {
                    "requirement": "Verify CSV row count matches source",
                    "status": "UNVERIFIED",
                    "evidence": "No post-write row count check appeared in tool output.",
                    "target": "out.csv",
                    "check": "wc -l out.csv",
                },
                # Valid CONTRADICTED #2
                {
                    "requirement": "Totals must reconcile with table",
                    "status": "CONTRADICTED",
                    "evidence": "Summary states 42 rows but csv read printed 45 rows.",
                    "target": "summary.md",
                    "check": "compare summary.md vs out.csv",
                },
                # Valid UNVERIFIED #3 (5th valid gap -> dropped by cap=4)
                {
                    "requirement": "Check appendix numbering",
                    "status": "UNVERIFIED",
                    "evidence": "Appendix section was edited without subsequent readback.",
                    "target": "report.docx",
                    "check": "read report.docx",
                },
            ],
        }
        raw = f"```json\n{json.dumps(payload)}\n```"
        res = parse_evidence_audit_verdict(raw)
        assert res.parse_ok is True
        assert res.verdict == "REPAIR"
        assert len(res.gaps) == 4
        assert [g.status for g in res.gaps] == [
            "CONTRADICTED",
            "CONTRADICTED",
            "UNVERIFIED",
            "UNVERIFIED",
        ]
        assert res.gaps[0].target == "deck.pptx slide 7"
        assert "{old: James Park}" in res.gaps[0].evidence

    def test_verify_only_gaps_and_fail_open_paths(self) -> None:
        from local_operator.harness.completion_gate import parse_evidence_audit_verdict

        # Only UNVERIFIED gaps -> VERIFY even if raw_verdict said REPAIR!
        verify_raw = json.dumps(
            {
                "verdict": "REPAIR",
                "gaps": [
                    {
                        "requirement": "Inspect rendered PNG seam",
                        "status": "UNVERIFIED",
                        "evidence": "No zoomed crop inspection ran after saving poster.png.",
                        "target": "poster.png",
                        "check": "eval show_image zoomed crop",
                    }
                ],
            }
        )
        res_v = parse_evidence_audit_verdict(verify_raw)
        assert res_v.parse_ok is True
        assert res_v.verdict == "VERIFY"
        assert len(res_v.gaps) == 1

        # Fail-open on invalid JSON, empty string, bad verdict, or unproved gaps
        for bad in ("", "   ", "not json", "{bad json", '{"verdict":"MAYBE","gaps":[]}'):
            r = parse_evidence_audit_verdict(bad)
            assert r.verdict == "PASS"
            assert r.gaps == ()
            assert r.parse_ok is False

        unproved = json.dumps(
            {
                "verdict": "REPAIR",
                "gaps": [
                    {
                        "requirement": "Check",
                        "status": "CONTRADICTED",
                        "evidence": "short",
                        "target": "a.txt",
                        "check": "read a.txt",
                    }
                ],
            }
        )
        r_unproved = parse_evidence_audit_verdict(unproved)
        assert r_unproved.verdict == "PASS"
        assert r_unproved.gaps == ()
        assert r_unproved.parse_ok is True
        assert r_unproved.raw_verdict == "REPAIR"

    def test_extracts_verdict_json_after_preamble_braces_and_aligns_raster_exts(self) -> None:
        from local_operator.harness.completion_gate import (
            VISUAL_INSPECTION_RASTER_EXTENSIONS,
            parse_evidence_audit_verdict,
        )

        verdict_obj = {
            "verdict": "REPAIR",
            "gaps": [
                {
                    "requirement": "Fix slide 3 title",
                    "status": "CONTRADICTED",
                    "evidence": "Read output shows old title 'Q3' instead of 'Q4'.",
                    "target": "deck.pptx",
                    "check": "read deck.pptx slide 3",
                }
            ],
        }
        verdict_json = json.dumps(verdict_obj)

        # Non-JSON {deck.pptx} in preamble prose must NOT drop the following verdict JSON.
        res_preamble = parse_evidence_audit_verdict(f"Auditing {{deck.pptx}}:\n{verdict_json}")
        assert res_preamble.parse_ok is True
        assert res_preamble.verdict == "REPAIR"
        assert len(res_preamble.gaps) == 1
        assert res_preamble.gaps[0].target == "deck.pptx"

        # Earlier valid JSON dict lacking "verdict" must NOT shadow the verdict dict.
        res_meta = parse_evidence_audit_verdict(f'Context {{"file":"deck.pptx"}}\n{verdict_json}')
        assert res_meta.parse_ok is True
        assert res_meta.verdict == "REPAIR"
        assert len(res_meta.gaps) == 1

        # Embedded fenced JSON after brace-bearing prose parses cleanly.
        res_fenced = parse_evidence_audit_verdict(
            f"Auditing {{deck.pptx}}:\n```json\n{verdict_json}\n```"
        )
        assert res_fenced.parse_ok is True
        assert res_fenced.verdict == "REPAIR"

        # Unclosed leading brace before valid verdict JSON still recovers cleanly.
        res_unclosed = parse_evidence_audit_verdict(f"Note {{unclosed\n{verdict_json}")
        assert res_unclosed.parse_ok is True
        assert res_unclosed.verdict == "REPAIR"

        # MINOR-2: raster extensions match sniff_image_file's exact parsed formats.
        assert VISUAL_INSPECTION_RASTER_EXTENSIONS == frozenset(
            {".png", ".jpg", ".jpeg", ".webp", ".gif"}
        )

    def test_stage1_prompt_stays_within_420_token_budget(self) -> None:
        from local_operator.harness.completion_gate import build_evidence_audit_prompt

        enc = tiktoken.get_encoding("cl100k_base")
        prompt = build_evidence_audit_prompt("", has_visual_surface=True, has_ask_tool=True)
        assert len(enc.encode(prompt)) <= 420
