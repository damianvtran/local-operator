"""The review-round parser against the REAL comment conventions (public fixtures).

The fixtures in ``tests/fixtures/code_requests/`` are trimmed bodies of real comments on
``damianvtran/local-operator`` and ``damianvtran/local-operator-ui`` (both public) plus
SYNTHESIZED GitLab notes: the real GitLab grammar was measured on a company repository
whose note bodies must not be vendored here, so only its SHAPES are reproduced.

The two rules these tests exist to protect:

* the verdict is classified by its LEADING TOKEN — the real ``PASS — … 0 FAIL, 0
  BLOCKED`` verdict must not read as failing;
* the same round number can appear twice (a re-review of round 1), and the newest pass
  decides the lane.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_operator.code_requests.rounds import (
    FRESHNESS_FRESH,
    FRESHNESS_STALE,
    FRESHNESS_UNKNOWN,
    STATE_CLEAN,
    STATE_FINDINGS_OPEN,
    STATE_REMEDIATION_POSTED,
    STATE_TERMINAL,
    STATE_UNSTATED,
    Comment,
    classify_verdict,
    freshness,
    parse,
    parse_comment,
    parse_remediation,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "code_requests"


def _comments(name: str) -> list[Comment]:
    document = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    comments = [
        Comment(
            id=str(key),
            body=str(value["body"]),
            created_at=str(value["created_at"]),
            url=str(value.get("url") or ""),
        )
        for key, value in document.items()
        if not key.startswith("_")
    ]
    comments.sort(key=lambda item: item.created_at)
    return comments


def test_every_real_right_here_convention_header_parses():
    report = parse(_comments("github_comments.json"))
    assert len(report.passes) == 17
    pairs = {(item.lane, item.kind, item.round) for item in report.passes}
    assert ("agent", "review", 1) in pairs and ("agent", "remediation", 1) in pairs
    assert ("design", "review", 2) in pairs and ("qa", "review", 1) in pairs
    # The negatives: a release note, a merge disclosure and an addendum are NOT reviews.
    assert len(report.ignored) == 3


def test_the_negation_trap_is_a_pass():
    """``**Verdict: PASS — 21/21 … 0 FAIL, 0 BLOCKED`` is the real QA verdict that a
    substring classifier marked as failing."""
    report = parse(_comments("github_comments.json"))
    qa = [item for item in report.passes if item.lane == "qa" and "21/21" in item.verdict]
    assert len(qa) == 1 and qa[0].verdict_class == STATE_CLEAN


def test_a_findings_open_verdict_is_not_clean():
    report = parse(_comments("github_comments.json"))
    opening = [item for item in report.passes if "one MAJOR must be fixed" in item.verdict]
    assert len(opening) == 1 and opening[0].verdict_class == STATE_FINDINGS_OPEN


def test_a_verdict_heading_far_down_the_body_is_still_read():
    """A real review carries ``#### Verdict`` on line 61; a 40-line scan reported it as
    unstated."""
    report = parse(_comments("github_comments.json"))
    not_safe = [item for item in report.passes if "Not safe to merge" in item.verdict]
    assert len(not_safe) == 1
    assert not_safe[0].verdict_class == STATE_FINDINGS_OPEN
    assert not_safe[0].reviewed_head == "8dc2b9797f"


def test_a_review_with_no_verdict_line_says_so():
    report = parse(_comments("github_comments.json"))
    silent = [item for item in report.passes if item.qualifier == "fix verification"]
    assert len(silent) == 1 and silent[0].verdict == ""
    assert silent[0].verdict_class == STATE_UNSTATED


def test_the_qualifier_keeps_its_own_words():
    report = parse(_comments("github_comments.json"))
    qualifiers = {item.qualifier for item in report.passes}
    assert "delta verification" in qualifiers
    assert "release bump" in qualifiers
    assert "fold convergence (scope, fold #8)" in qualifiers


def test_two_passes_of_one_round_are_numbered_apart():
    comments = [
        Comment(
            id="a",
            body=(
                "### Agent review — round 1\n\n**Reviewer:** r\n"
                "**Verdict: NOT clean — one MAJOR.**\n"
            ),
            created_at="2026-01-01T00:00:00Z",
        ),
        Comment(
            id="b",
            body="### Agent review — round 1 (fix verification)\n\n**Verdict: clean.**\n",
            created_at="2026-01-02T00:00:00Z",
        ),
    ]
    report = parse(comments, head_sha="a" * 40)
    assert [item.sequence for item in report.passes] == [1, 2]
    state = report.states(head_sha="a" * 40)[0]
    assert state.lane == "agent" and state.state == STATE_CLEAN and state.round == 1


def test_lane_states_and_freshness_over_one_pr():
    """States are per PR, because comments are: the fixture holds several PRs' threads."""
    document = json.loads((FIXTURES / "github_comments.json").read_text(encoding="utf-8"))
    comments = [
        Comment(id=str(key), body=str(value["body"]), created_at=str(value["created_at"]))
        for key, value in document.items()
        if not key.startswith("_") and value["number"] == 2090
    ]
    comments.sort(key=lambda item: item.created_at)
    report = parse(comments)
    states = {item.lane: item for item in report.states(head_sha="72d4fb1ead")}
    assert states["agent"].state == STATE_TERMINAL and states["agent"].freshness == FRESHNESS_FRESH
    assert states["design"].state == STATE_TERMINAL
    assert states["qa"].state == STATE_CLEAN
    # A head that has moved makes every lane's freshness stale rather than silently green.
    moved = {item.lane: item for item in report.states(head_sha="9999999999")}
    assert moved["agent"].freshness == FRESHNESS_STALE
    # No head at all is UNKNOWN, never fresh.
    unknown = {item.lane: item for item in report.states(head_sha=None)}
    assert unknown["agent"].freshness == FRESHNESS_UNKNOWN


def test_a_remediation_after_a_findings_verdict_reads_as_posted():
    comments = [
        Comment(
            id="r",
            body="### Agent review — round 1\n\n**Verdict: NOT clean — one MAJOR.**\n",
            created_at="2026-01-01T00:00:00Z",
        ),
        Comment(
            id="m",
            body="### Agent review remediation — round 1\n\n**F1 — fixed (`abc1234`).**\n",
            created_at="2026-01-01T00:01:00Z",
        ),
    ]
    states = {item.lane: item for item in parse(comments).states(head_sha="abc1234")}
    assert states["agent"].state == STATE_REMEDIATION_POSTED
    # And a clean re-review of the same round replaces the remediation as newest.
    comments.append(
        Comment(
            id="r2",
            body="### Agent review — round 1 (fix verification)\n\n**Verdict: clean.**\n",
            created_at="2026-01-01T00:02:00Z",
        )
    )
    states = {item.lane: item for item in parse(comments).states(head_sha="abc1234")}
    assert states["agent"].state == STATE_CLEAN
    assert states["agent"].round == 1


def test_remediation_dispositions_from_a_real_table():
    body = next(
        item.body for item in _comments("github_comments.json") if "fixed (`d3d2f900`)" in item.body
    )
    found = {item.finding: item for item in parse_remediation(body)}
    assert found["R1"].disposition == "fixed" and found["R1"].sha == "d3d2f900"
    # The reject/defer arm needs a synthetic body: ``rejected`` never appeared on the real
    # sample, so it is asserted against a body written to the convention.
    synthetic = (
        "### Agent review remediation — round 2\n\n"
        "| Finding | Disposition |\n|---|---|\n"
        "| **F1** (MAJOR) | **fixed (`abc1234`).** |\n"
        "| **F2** (MINOR) | **rejected** — the guard is what the gate asks for. |\n"
        "| **F3** (NIT) | **deferred — a follow-up ticket.** |\n"
    )
    dispositions = {item.finding: item.disposition for item in parse_remediation(synthetic)}
    assert dispositions == {"F1": "fixed", "F2": "rejected", "F3": "deferred"}


def test_no_findings_to_remediate_yields_nothing():
    assert (
        parse_remediation("### Agent review remediation — round 1\n\nNo findings to remediate.")
        == ()
    )


def test_non_convention_comments_are_ignored_not_guessed():
    for body in (
        "### Sir Knight Lop the Second — verdict\n\n**Head:** deadbeef\n",
        "### Merge disclosure — `--admin`\n\nMerged as admin.\n",
        "**Addendum to the round above — read the two together.**\n\n**Verdict: clean.**\n",
        "Shipped in **v0.68.15** — [Release](https://example.com)\n",
    ):
        assert parse_comment(Comment(id="x", body=body, created_at="2026-01-01T00:00:00Z")) is None


def test_gitlab_shapes_parse():
    report = parse(_comments("gitlab_notes.json"))
    lanes = {(item.lane, item.kind, item.round): item for item in report.passes}
    assert lanes[("agent", "review", 1)].verdict_class == STATE_FINDINGS_OPEN
    assert lanes[("agent", "review", 2)].verdict_class == STATE_TERMINAL
    assert lanes[("design", "review", 1)].verdict_class == STATE_FINDINGS_OPEN
    assert lanes[("qa", "review", 1)].verdict_class == STATE_CLEAN
    # The list-item field spelling (``- Reviewer:``) and the symbolic scope both land.
    assert lanes[("qa", "review", 1)].reviewer.startswith("qa-tester")
    assert lanes[("agent", "review", 1)].reviewed_head == "72bea95"
    assert {item.lane for item in report.states()} == {"agent", "design", "qa"}


@pytest.mark.parametrize(
    "verdict,expected",
    [
        ("**Verdict: clean** — no BLOCKER, no MAJOR (one NIT).", STATE_CLEAN),
        ("**Verdict: PASS — no FAIL.**", STATE_CLEAN),
        ("**Verdict: clean at `d3d2f900d8` — TERMINAL.**", STATE_TERMINAL),
        ("**Verdict: NOT clean — one MAJOR must be fixed before merge.**", STATE_FINDINGS_OPEN),
        ("**Not terminal — one required change (D1).**", STATE_FINDINGS_OPEN),
        ("**Not safe to merge at this head.**", STATE_FINDINGS_OPEN),
        ("**changes-required (1 major)** — the refusal path answers 200.", STATE_FINDINGS_OPEN),
        ("**Clean — merge-ready.**", STATE_CLEAN),
        ("APPROVE — TERMINAL.", STATE_TERMINAL),
        ("verdict under discussion", STATE_UNSTATED),
        ("", STATE_UNSTATED),
    ],
)
def test_verdict_classification_by_leading_token(verdict, expected):
    assert classify_verdict(verdict) == expected


@pytest.mark.parametrize(
    "reviewed,head,expected",
    [
        ("a6c0d3e8e9", "a6c0d3e8e9f00d", FRESHNESS_FRESH),
        ("a6c0d3e8e9", "ffffffffffff", FRESHNESS_STALE),
        (None, "a6c0d3e8e9", FRESHNESS_UNKNOWN),
        ("a6c0d3e8e9", None, FRESHNESS_UNKNOWN),
        ("a6c0d", "a6c0d3e8e9", FRESHNESS_UNKNOWN),
    ],
)
def test_freshness_needs_a_real_prefix(reviewed, head, expected):
    assert freshness(reviewed, head) == expected


def test_a_labelled_verdict_past_the_field_window_is_still_read():
    """#2112's round-4 review: ``Reviewer:``/``Scope:`` on top, the verdict on line 44.

    The 40-line field window protects ``Reviewer``/``Scope``/``Head`` (a review quotes
    its own prompt further down), but a ``Verdict:`` label with no other spelling in
    the window is the closing summary, and bounding it turned a clean TERMINAL round
    into ``unstated``.
    """
    body = (
        "### Agent review — round 4\n\nReviewer: reviewer on a-model\n"
        "Scope: `46b12d2ff9..039476dff3`\n\n"
        + "".join(f"- note {index}\n" for index in range(50))
        + "\n**Verdict: `clean` — no BLOCKER, no MAJOR — round 4 is TERMINAL on `039476dff3`.**\n"
    )
    assert len(body.splitlines()) > 40
    report = parse([Comment(id="1", created_at="2026-10-08T00:00:00Z", body=body)])
    (item,) = report.passes
    assert item.verdict_class == STATE_TERMINAL
    assert item.reviewed_head == "039476dff3"


def test_a_scope_line_past_the_field_window_is_still_ignored():
    """The window still guards the quoted-prompt case for every field but the verdict."""
    body = (
        "### Agent review — round 1\n\nReviewer: r\nScope: `aaaaaaa..bbbbbbb`\n"
        + "".join(f"- note {index}\n" for index in range(50))
        + "Scope: `ccccccc..ddddddd`\nHead: eeeeeee\n"
    )
    (item,) = parse([Comment(id="1", created_at="2026-10-08T00:00:00Z", body=body)]).passes
    assert item.reviewed_head == "bbbbbbb"


# -- review round 1 (F1/F2, Q1): the past-window verdict rescue must fail CLOSED ----------
# The classifier reads the leading token of whatever line it is handed, so a quoted or
# fenced ``Verdict: clean`` is as good as a real one to it. These are the shapes the
# rescue must not be fooled by, each asserting the EXACT class.

_ROUND4_TOP = "### Agent review — round 4\n\nReviewer: r on a-model\nScope: `aaaaaaa..bbbbbbb`\n\n"


def _long_review(*, early: tuple[str, ...] = (), late: dict[int, str] | None = None) -> str:
    """A review whose own lines sit near the top (``early``) and whose ``late`` lines
    sit at ABSOLUTE line numbers past ``FIELD_SCAN_LINES`` (the filler is neutral)."""
    lines = _ROUND4_TOP.splitlines() + list(early) + [f"- note {index}" for index in range(80)]
    for number, text in (late or {}).items():
        assert number > 40, "a late line must sit past the field window"
        lines[number] = text
    return "\n".join(lines) + "\n"


def _only_pass(body: str):
    (item,) = parse([Comment(id="1", created_at="2026-10-08T00:00:00Z", body=body)]).passes
    return item


@pytest.mark.parametrize(
    ("label", "early", "late", "expected"),
    [
        (
            "quoted earlier-round clean, then the review's own changes-required",
            (),
            {45: "> **Verdict: clean**", 70: "**Verdict: changes required**"},
            STATE_FINDINGS_OPEN,
        ),
        (
            "only a quoted clean: the review states none",
            (),
            {45: "> **Verdict: clean**"},
            STATE_UNSTATED,
        ),
        (
            "own bare-bold changes-required in the window, quoted clean past it",
            ("**Changes required — 1 MAJOR**",),
            {50: "> **Verdict: clean**"},
            STATE_FINDINGS_OPEN,
        ),
        (
            "own bare-bold clean in the window, quoted changes-required past it",
            ("**Clean — merge-ready.**",),
            {50: "> Verdict: changes required"},
            STATE_CLEAN,
        ),
        (
            "own late clean, quoted changes-required after it",
            (),
            {45: "**Verdict: clean**", 60: "> Verdict: changes required"},
            STATE_CLEAN,
        ),
        (
            "two own late verdicts: the closing one wins",
            (),
            {45: "Verdict: changes required", 70: "**Verdict: clean — TERMINAL**"},
            STATE_TERMINAL,
        ),
        (
            "a verdict inside a code fence is a sample, not a verdict",
            (),
            {45: "```", 46: "Verdict: clean TERMINAL", 47: "```"},
            STATE_UNSTATED,
        ),
    ],
)
def test_the_past_window_verdict_rescue_fails_closed(label, early, late, expected):
    assert _only_pass(_long_review(early=early, late=late)).verdict_class == expected, label


@pytest.mark.parametrize(
    ("following", "expected"),
    [
        ("**NOT clean.** 1 BLOCKER (F1), 4 MAJOR (F2–F5).", STATE_FINDINGS_OPEN),
        (
            "**`clean` — no BLOCKER, no MAJOR — round 4 is TERMINAL** on `46b12d2ff`.",
            STATE_TERMINAL,
        ),
        (
            "**`clean` — no BLOCKER, no MAJOR — round 3 is TERMINAL** on `46b12d2ff`.",
            STATE_CLEAN,
        ),
    ],
)
def test_a_two_hash_verdict_heading_is_read(following, expected):
    """#2112's agent reviews r1-r3 head the verdict ``## Verdict`` (two hashes)."""
    lines = _ROUND4_TOP.splitlines() + [f"- note {index}" for index in range(34)]
    body = "\n".join(lines + ["", "## Verdict", "", following, ""])
    assert _only_pass(body).verdict_class == expected


@pytest.mark.parametrize(
    "summary",
    [
        "**Verdict: no BLOCKER/MAJOR. The spurious warning is gone.**",
        "**No blocking or major findings.** The base repro explains why Retry worked.",
    ],
)
def test_no_findings_is_clean_and_the_reviewers_own_signoff_makes_it_terminal(summary):
    """Both #2358 reviews open clean and close terminal, not fresh on a newer head."""
    body = (
        "### Agent review — round 1\nReviewer: r\nScope: f9bc4c8..2883ace\n\n"
        + summary
        + "\n\n"
        + "| Three pages → terminal first response | PASS |\n" * 50
    )
    clean = _only_pass(body)
    assert clean.verdict_class == STATE_CLEAN
    assert "The " not in clean.verdict
    report = parse([Comment(id="1", body=body + "\nAPPROVED — TERMINAL\n")])
    (lane,) = report.states("05cfd7c")
    assert lane.state == STATE_TERMINAL
    assert lane.verdict == "APPROVED — TERMINAL"
    assert (lane.reviewer, lane.reviewed_head, lane.freshness) == ("r", "2883ace", FRESHNESS_STALE)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("No BLOCKER or MAJOR. The change is scoped.", STATE_CLEAN),
        ("**No blocking findings.** Checked the terminal cursor.", STATE_CLEAN),
        ("Approved. Example: APPROVED — TERMINAL.", STATE_CLEAN),
        ("No blocking findings.\n\n- **MAJOR-1** — verified fixed.", STATE_CLEAN),
        ("Verdict: No blockers, no majors.", STATE_CLEAN),
        ("#### Findings\n\nNo blocker / major findings.", STATE_CLEAN),
        ("**Approved.** " + "Evidence. " * 2000, STATE_CLEAN),
        ("Approved, no blockers or majors. Verified independently.", STATE_CLEAN),
        ("**Approved, terminal.** No blocker or major.", STATE_TERMINAL),
        ("**Clean, terminal.** No blocker or major.", STATE_TERMINAL),
        ("**APPROVED** – **terminal**!", STATE_TERMINAL),
        ("No blocking findings.\n\nTERMINAL.", STATE_TERMINAL),
        ("Verdict: no BLOCKER/MAJOR. Round 4 is terminal.", STATE_TERMINAL),
        ("Verdict: no BLOCKER/MAJOR. Round 1 is terminal.", STATE_CLEAN),
        ("No blocking findings. Round 1 is terminal.", STATE_CLEAN),
        ("No blocking findings. Example: Round 4 is terminal.", STATE_CLEAN),
        ("Verdict: clean with follow-ups.", STATE_CLEAN),
        ("Verdict: APPROVED with nits.\n\nAPPROVED — TERMINAL", STATE_TERMINAL),
        ("No blocking findings. Changes requested last time are resolved.", STATE_CLEAN),
        ("#### Previous round 1\nVerdict: FAIL\n#### Current round\nVerdict: clean", STATE_CLEAN),
        (
            "Evidence.\n" * 45
            + "## Verdict\nNo BLOCKER, no MAJOR and no QA FAIL.\n\nVerdict: APPROVED — TERMINAL",
            STATE_TERMINAL,
        ),
        ("Evidence here.\n\n__Approved - TERMINAL.__", STATE_TERMINAL),
        ("## Verdict\nNo BLOCKER/MAJOR.\n\nApproved: terminal.", STATE_TERMINAL),
        ("**Changes requested.** " + "Evidence. " * 2000, STATE_FINDINGS_OPEN),
        ("**CHANGES REQUESTED — R1, R2**", STATE_FINDINGS_OPEN),
        ("Verdict: CHANGES REQUESTED — R1", STATE_FINDINGS_OPEN),
        ("- **Verdict:** `REQUEST_CHANGES`", STATE_FINDINGS_OPEN),
        ("`REQUEST_CHANGES`", STATE_FINDINGS_OPEN),
    ],
    ids=lambda text: text[:50],
)
def test_structured_review_signals(text, expected):
    item = _only_pass(_ROUND4_TOP + text)
    assert item.verdict_class == expected
    assert "Evidence" not in item.verdict


@pytest.mark.parametrize(
    "text",
    [
        "> **Verdict: clean**\n> APPROVED — TERMINAL",
        "## Verdict\n\n> APPROVED — TERMINAL",
        "```md\n## Verdict\nApproved, terminal.\n```",
        "~~~~\n```\nVerdict: Approved, terminal.\n```\n~~~~",
        "    APPROVED — TERMINAL",
        "`APPROVED — TERMINAL`",
        "Example:\n\nAPPROVED — TERMINAL",
        "Here is sample output:\nAPPROVED — TERMINAL",
        "#### Previous round\n**APPROVED — TERMINAL**",
        "#### Previous round 1\n\nAPPROVED — TERMINAL",
        "### Example output\n\nSummary:\nAPPROVED — TERMINAL",
        "### Sample verdict\nReviewer: other\nScope: ccccccc..ddddddd\nVerdict: clean",
        "Prior review:\n\n#### Verdict\n\nAPPROVED — TERMINAL",
        "#### Previous round 1\nNotes about the last pass.\n\nAPPROVED — TERMINAL",
        "#### Previous round 1:\n### Agent review — round 1\nReviewer: prior\nVerdict: clean",
        "The previous review said:\n\n**Approved, terminal.**",
        "If all checks pass\nAPPROVED — TERMINAL",
        "The previous review said APPROVED — TERMINAL.",
        "| Sign-off | APPROVED — TERMINAL |",
        "## Verdict\n| APPROVED — TERMINAL |",
        "Failed to reproduce the issue locally.",
        "Changes requested last time are resolved.",
        "The text below is not a review.\nAPPROVED — TERMINAL\nMore text.",
        "**Terminal cursor handling is correct.**",
        "**Clean up the documentation.**",
        "Verdict: passable",
        "Verdict: APPROVED — TERMINAL?",
        "**Approved — terminal if CI passes.**",
        "**Approved — terminal, pending changes.**",
        "No blocking findings.\n\nAPPROVED — TERMINAL if CI passes.",
        "No blocking findings.\n\n**MAJOR R1 — not fixed.**\n\nAPPROVED — TERMINAL",
        "Verdict: clean — NOT terminal",
        "Verdict: clean with changes required.",
        "Verdict: APPROVED with nits if CI passes.\n\nAPPROVED — TERMINAL",
        "APPROVED — TERMINAL\nonly if R1 is fixed.",
        "Verdict: clean.\nPending verification.",
        "## Verdict\nAPPROVED — TERMINAL\nunless the check fails.",
        "No blocking findings.\nApproved if CI passes.",
        "No blocking findings.\nApproved if CI passes.\n\nAPPROVED — TERMINAL",
        "No blocking findings.\nThere is one open MAJOR.",
        "Verdict: approved.\nThere is one open MAJOR affecting login.",
        "No blockers.\nOne MAJOR must be fixed.",
        "Verdict: APPROVED — TERMINAL\nOne MAJOR is still open.",
        "Verdict: APPROVED — TERMINAL\nOne MAJOR finding remains.",
        "No blockers.\nThere are two MAJOR findings outstanding.",
        "No blocking findings if R1 is fixed.\n\nAPPROVED — TERMINAL",
        "No blockers. A MAJOR remains.",
        "No blocking findings.\n\nBlocking issue: still broken.",
        "No blocking findings if R1 is fixed.",
        "No blockers, but one MAJOR remains.",
        "No blockers, but one MAJOR remains.\n\nAPPROVED — TERMINAL",
        "**No blocking findings.** One MAJOR remains.",
        "No blocking findings.\n\n- **R1 (MAJOR)** still open.\n\nAPPROVED — TERMINAL",
        "Verdict: no BLOCKER/MAJOR.\n\nFindings:\nMAJOR: broken.\n\nAPPROVED — TERMINAL",
        "Verdict: inconclusive\n\nAPPROVED — TERMINAL",
        "**No blocking findings.**\n\nVerdict: under discussion",
    ],
)
def test_no_approval_from_examples_prose_conditions_or_conflicts(text):
    assert _only_pass(_ROUND4_TOP + text).verdict_class == STATE_UNSTATED


@pytest.mark.parametrize(
    "text",
    [
        "No blockers. There is still one open MAJOR affecting login.",
        "No blockers. I found one MAJOR.",
        "No blockers. I resolved one MAJOR but found one MAJOR affecting login.",
        "No blockers. Still 1 MAJOR open.",
        "No blockers. There are still two open blockers.",
        "No blockers. One MAJOR still remains.",
        "No blockers. One MAJOR is unresolved.",
        "No blockers. One open MAJOR in the last review still needs fixing.",
        "No blockers. One open MAJOR on the previous head is still unresolved.",
        "No blockers. One MAJOR in the prior round remains open.",
        "No blockers. I found one MAJOR (now resolved) and one MAJOR (still open).",
        "No blockers. One open MAJOR (fixed-width layout still clips).",
        "No blockers.\nThere is still one MAJOR to fix.",
        "Verdict: APPROVED — TERMINAL (one MAJOR remains open)",
    ],
)
@pytest.mark.parametrize("closing", ["", "\n\nAPPROVED — TERMINAL"])
def test_current_count_vetoes_both_short_summary_and_signoff(text, closing):
    assert _only_pass(_ROUND4_TOP + text + closing).verdict_class == STATE_UNSTATED


@pytest.mark.parametrize(
    "evidence",
    [
        "There was one open MAJOR on the previous head.",
        "One open MAJOR in the last review.",
        "One open MAJOR on the previous head is now resolved.",
        "One open MAJOR on the previous head, now resolved.",
        "One MAJOR was resolved.",
        "One open MAJOR has been resolved.",
        "I found one MAJOR (now resolved).",
        "I found one MAJOR (fixed in this revision).",
        "I didn't find a blocker.",
        "I didn’t find a blocker.",
        "We fixed one MAJOR.",
        "This is no longer a blocker.",
        "I did not find a blocker.",
        "A major update was released.",
    ],
)
@pytest.mark.parametrize("closing", ["", "\n\nAPPROVED — TERMINAL"])
def test_count_in_past_or_unrelated_prose_does_not_veto_summary(evidence, closing):
    item = _only_pass(_ROUND4_TOP + "No blockers. " + evidence + closing)
    assert item.verdict_class == (STATE_TERMINAL if closing else STATE_CLEAN)


@pytest.mark.parametrize(
    "text",
    [
        "Verdict: NOT clean\n\nAPPROVED — TERMINAL",
        "No blockers.\n\n**FAIL**\n\nAPPROVED — TERMINAL",
        "**Not terminal yet.**\n\nAPPROVED — TERMINAL",
        "**No blocking findings.**\nChanges requested to fix R1.",
        "## Verdict\n\nChanges requested.\n\nAPPROVED — TERMINAL",
        "**No blocking findings.**\n\nChanges requested.\n\nAPPROVED — TERMINAL",
        "**Approved.**\n" + "Evidence.\n" * 50 + "Verdict: REQUEST_CHANGES",
        "No blocking findings.\nChanges required before merging.",
        "No blocking findings.\nFAIL — R1",
        "**Changes required before merge.**\n\nAPPROVED — TERMINAL",
        "Verdict: No blocking findings.\nVerdict: REQUEST_CHANGES",
        "Verdict: No blocking findings.\n" + "Evidence.\n" * 45 + "Verdict: REQUEST_CHANGES",
        "Verdict: clean.\n## Verdict\nChanges requested.",
        "## Verdict\nChanges required.\n\nVerdict: clean.",
    ],
)
def test_an_open_verdict_overrides_inferred_approval(text):
    assert _only_pass(_ROUND4_TOP + text).verdict_class == STATE_FINDINGS_OPEN


@pytest.mark.parametrize(
    "text",
    [
        "No blocking findings. However, changes requested.",
        "No blocking findings.\n\nI still request changes.",
        "APPROVED — TERMINAL.\n\nActually, do not merge.",
    ],
)
def test_a_current_objection_vetoes_signoff(text):
    assert _only_pass(_ROUND4_TOP + text).verdict_class in (STATE_FINDINGS_OPEN, STATE_UNSTATED)


@pytest.mark.parametrize(
    "evidence",
    [
        "- PASS: 24\n- FAIL: 0\n- BLOCKED: 0",
        "FAIL — base\nPASS — head",
        "- **MAJOR-1** fixed in 1234567",
        "- **R1 (MAJOR)** resolved on this head.",
        "Changes requested last time are resolved.",
        "There was one open MAJOR on the previous head.",
        "One MAJOR was resolved.",
        "Blocking issue: none",
        "Blocking issue: fixed",
        "A major update was released.",
        "#### Previous round 1\nVerdict: Changes required before merge.",
    ],
)
def test_evidence_does_not_reverse_a_verdict(evidence):
    item = _only_pass(_ROUND4_TOP + "Verdict: APPROVED — TERMINAL\n\n" + evidence)
    assert item.verdict_class == STATE_TERMINAL


@pytest.mark.parametrize("label", ["`{}`", "• {}", "**{}**"])
def test_the_first_formatted_metadata_decides_freshness(label):
    body = (
        "### Agent review — round 2\n> Scope: bbbbbbb..ccccccc\n"
        "```\nReviewer: sample\nScope: bbbbbbb..ccccccc\n```\n"
        f"{label.format('Reviewer')}: reviewer\n{label.format('Scope')}: aaaaaaa..bbbbbbb\n"
        "Verdict: clean\nFor comparison:\nScope: bbbbbbb..ccccccc"
    )
    (lane,) = parse([Comment(id="1", body=body)]).states("ccccccc")
    assert (lane.reviewer, lane.reviewed_head, lane.freshness) == (
        "reviewer",
        "bbbbbbb",
        FRESHNESS_STALE,
    )


def test_a_signoff_cannot_close_a_remediation():
    item = _only_pass("### Agent review remediation — round 1\nF1 fixed.\n\nAPPROVED — TERMINAL")
    assert item.kind == "remediation"
    assert item.verdict_class == STATE_UNSTATED
    assert item.verdict == ""


def test_a_two_hash_verdict_heading_without_a_verdict_stays_unstated():
    """Tolerant, not strict: a ``## Verdict`` followed by prose is not a verdict."""
    body = _ROUND4_TOP + "## Verdict\n\nSee the findings above for the full picture.\n"
    assert _only_pass(body).verdict_class == STATE_UNSTATED


# ---------------------------------------------------------------------------
# Wave-budget counts: the round number is the WAVE count, so a lane also needs
# how many distinct rounds it used and how many review passes it took.
# ---------------------------------------------------------------------------


def _budget_comments() -> list[Comment]:
    rows = [
        ("r1", "### Agent review — round 1\n\n**Verdict: NOT clean — one MAJOR.**\n"),
        ("m1", "### Agent review remediation — round 1\n\n**F1 — fixed (`abc1234`).**\n"),
        ("r1d", "### Agent review — round 1 (delta check)\n\n**Verdict: clean.**\n"),
        ("r2", "### Agent review — round 2\n\n**Verdict: NOT clean — one MAJOR.**\n"),
        ("m2", "### Agent review remediation — round 2\n\n**F2 — fixed (`def5678`).**\n"),
        ("r3", "### Agent review — round 3\n\n**Verdict: APPROVED — TERMINAL.**\n"),
    ]
    return [
        Comment(id=key, body=body, created_at=f"2026-01-01T00:0{i}:00Z")
        for i, (key, body) in enumerate(rows)
    ]


def test_lane_payload_counts_distinct_rounds_and_review_passes():
    (lane,) = parse(_budget_comments(), head_sha="abc1234").states(head_sha="abc1234")
    # Three distinct round numbers over four review comments: the delta check at
    # round 1 is a later PASS of round 1, not a round of its own, and the two
    # remediation comments are not review passes.
    assert (lane.round, lane.rounds_used, lane.passes) == (3, 3, 4)
    payload = lane.to_payload()
    assert payload["rounds_used"] == 3 and payload["passes"] == 4


def test_an_awaiting_lane_carries_no_counts():
    (lane,) = parse([]).states(head_sha=None, is_open=True)
    assert lane.lane == "agent" and lane.rounds_used == 0 and lane.passes == 0
    assert "rounds_used" not in lane.to_payload() and "passes" not in lane.to_payload()
