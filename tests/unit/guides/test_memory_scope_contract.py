"""The on-demand guide must not turn work longevity into global permission.

The native helper already binds personal facts to global. The regression was its
adjacent guidance: an anonymous profile or a request for future recall could send
ordinary work to that same bank. Exercise the real packaged resolver, not a copy
of the Markdown. These are guidance contracts, not proof a model obeys them;
normal-tool fresh-agent scope-selection pilots remain a separate acceptance gate.
"""

import pytest


def _memory_guide() -> str:
    # Resolve on demand just as read(guide://memory) does. Keeping this import
    # inside the test also leaves source-only inspection free of product setup.
    from local_operator.guides import discover_guides, make_guide_resolver

    guides = {guide.name: guide for guide in discover_guides()}
    body = make_guide_resolver(guides)("guide://memory")
    assert body is not None, "the shipped memory guide must actually resolve"
    return " ".join(body.split())


def test_anonymous_profile_uses_session_for_work_not_global() -> None:
    body = _memory_guide()

    assert "Anonymous `main` has no agent bank: use session for work, not global." in body
    assert "use session or global instead" not in body


def test_long_lived_work_is_not_a_global_fallback() -> None:
    body = _memory_guide()

    assert "Work state and checkpoints use `memory://session`" in body
    assert "shared work uses `memory://team`" in body
    assert "profile knowledge uses `memory://agent` when authorized" in body
    assert "Long-lived work stays in those scopes, not global." in body
    assert "`memory://global` is only for durable personal/user facts" in body
    assert "future-session request does not turn work state into personal facts" in body
    assert "`memory://global` when intentionally durable" not in body


def test_personal_helper_and_existing_privacy_limits_remain_explicit() -> None:
    body = _memory_guide()

    # The helper's scope contract: session by default, global only on request.
    assert "stores in the **session** bank — the default" in body
    assert 'memory(op="store", scope="global", text="My colleague Elara lives in Dunedin")' in body
    assert "Only those two scope values are accepted" in body
    # LOH-25: the helper gained a bounded SHAPE refusal, so the old absolute
    # "not a content classifier" claim is retired for an honest, bounded one.
    assert "not a content classifier" not in body
    assert "bounded locator filter" in body
    assert "memory://session" in body
    assert "Existing session rows are not promoted or rewritten." in body
    assert "Explicit role allowlists are never widened" in body
    assert "secret NAME references only" in body
    assert "an unlabelled secret can still be stored, journaled and synced" in body


def test_capture_label_and_tombstone_floor_claims_match_the_code() -> None:
    """PR #3086 review r2, m2 + n1.

    The label is the fact's STATUS, so a deliberate edit or move still lists as
    `captured`; the old "(automatic, unreviewed)" gloss contradicted the capture
    paragraph above it. And the eviction floor counts EVERY tombstone the session
    holds — forgets and expiries as well as evictions.
    """
    body = _memory_guide()

    assert "labelled `captured` (status `candidate`" in body
    assert "(automatic, unreviewed)" not in body
    assert "or `stated` (deliberate)" not in body
    assert "2,500 session tombstones" in body
    assert "forgets and expiries counted with evictions" in body


def test_scope_fit_boundaries_and_guide_budget_hold() -> None:
    """Pin the three real scope-fit boundaries, updated caps, and the <=1800-token budget.

    Keeping the guide concise prevents silent bloat back toward 4.5k tokens while
    preserving the exact boundaries that prevent false refusals and guide writers:
    1. Line-opening bare `PR1234`/`MR1234` vs behind a leading word (`Flight PR102`).
    2. `task progress` report (`:`, `is`, `was`, `on`) vs a plain mention.
    3. `Session todo:` framing remedy (drop the framing to store a personal reminder).
    """
    from local_operator.compaction.tokens import count_text_tokens
    from local_operator.guides import discover_guides, make_guide_resolver
    from local_operator.memory import MemoryError, scope_fit

    guides = {guide.name: guide for guide in discover_guides()}
    raw_body = make_guide_resolver(guides)("guide://memory")
    assert raw_body is not None
    assert count_text_tokens(raw_body) <= 1800

    body = " ".join(raw_body.split())
    # Updated PR 1/PR 2 caps remain documented accurately.
    assert "24k global" in body
    assert "50k per owner" in body
    assert "1,600" in body and "3,200" in body
    assert "≤3 / 180" in body and "hint ≤80" in body
    # Exact scope-fit boundaries remain documented accurately.
    assert "a line whose FIRST token is a bare" in body
    assert "behind a leading word" in body
    assert "only a `task progress` REPORT" in body
    assert "is not a report and stores" in body
    assert "A `Session todo:` line is refused" in body
    assert "write the reminder itself, without the session framing" in body
    assert "unambiguous work token" in body
    assert "a work verb (`rebase`, `squash`, …)" not in body
    assert "or ticket with a review state" not in body

    # Live behavioral verification of the three documented boundaries.
    for refused in (
        "PR102 Manila to Sydney departs 22:40",
        "task progress: shipped the first slice",
        "Session todo: dentist on Thursday",
    ):
        with pytest.raises(MemoryError):
            scope_fit(
                "global", {"title": "x", "body": refused, "tags": [], "aliases": [], "subject": ""}
            )
    for accepted in (
        "Flight PR102 Manila to Sydney departs 22:40",
        "Global memory is for personal facts, not task progress, release status",
        "dentist on Thursday",
    ):
        scope_fit(
            "global", {"title": "x", "body": accepted, "tags": [], "aliases": [], "subject": ""}
        )
