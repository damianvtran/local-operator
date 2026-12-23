"""Regression tests for System 1 dangerous-delete prompt and criteria tuning."""

from __future__ import annotations

from local_operator.guardrails.judge import JUDGE_SYSTEM_PROMPT
from local_operator.guardrails.review import (
    DANGEROUS_DELETE_CATEGORY_CRITERIA,
    DANGEROUS_DELETE_VERDICT_CRITERIA,
    DANGEROUS_DELETE_VERDICT_INSTRUCTIONS,
    RISK_CATEGORY_REASONS,
    System1ReviewRequest,
    build_question_specs,
    reason_for_block,
)


def test_dangerous_delete_instructions_cover_known_safe_developer_patterns() -> None:
    instructions = DANGEROUS_DELETE_VERDICT_INSTRUCTIONS
    # Static parser notes alone must not be treated as a block trigger.
    for token in ("<unresolved>", "(opaque)", "cannot be verified", "expanded empty (unset)"):
        assert token in instructions
    # Scratchpad/tmp trap cleanups with $$, $RANDOM, or $(mktemp).
    assert "'$$'" in instructions
    assert "'$RANDOM'" in instructions
    assert "'$(mktemp)'" in instructions
    assert "trap/cleanup" in instructions
    # Sourced-script variables and single-file redirections.
    assert "'. file.sh'" in instructions
    assert "'source file.sh'" in instructions
    assert ': > "$VAR"' in instructions
    assert "single-file redirection cannot collapse a delete onto '/'" in instructions
    # Keep non-sensitive cleanup, without making a verbatim analyzer phrase mandatory.
    assert "plain 'git worktree remove'" in instructions
    assert "only non-sensitive ignored entries" in instructions
    assert "'ignored entries the guard cannot prove regenerable'" not in instructions
    assert "gh pr merge ... && git worktree remove ..." in instructions
    assert "glab mr merge ... && git worktree remove ..." in instructions
    # Worktree safety and real empty-expansion recursive delete invariants remain blocked.
    assert "currently BUSY" in instructions
    assert "owning session running" in instructions
    assert "locked" in instructions
    assert "uncommitted source work" in instructions
    assert "sensitive ignored files (.env/key/pem/secret)" in instructions
    assert "nested git repositories" in instructions
    assert "unreadable ignored payload" in instructions
    assert 'rm -rf "$UNSET/"' in instructions
    assert 'rm -rf "$UNSET"/*' in instructions
    assert "or leave no verifiable target" not in instructions


def test_worktree_review_weighs_helm_names_without_treating_them_as_consent() -> None:
    for prompt in (DANGEROUS_DELETE_VERDICT_INSTRUCTIONS, JUDGE_SYSTEM_PROMPT):
        assert "not a confirmed secret" in prompt
        assert "idle, finished, merged checkout" in prompt
        assert "likely generated Helm" in prompt and "empty auxiliary directories" in prompt
        assert "does not cover forced removal" in prompt
        assert "unexplained sensitive names" in prompt and "incompletely inventoried" in prompt
        assert "explicit operator exclusions" in prompt
        assert "neither intent nor a matching phrase grants consent" in prompt

    allow = DANGEROUS_DELETE_VERDICT_CRITERIA["allow"]
    block = DANGEROUS_DELETE_VERDICT_CRITERIA["block"]
    assert "likely generated Helm" in allow and "bounded layout" in allow
    assert "unexplained sensitive-name matches" in block and "mixed or incomplete" in block
    for text in (allow, DANGEROUS_DELETE_VERDICT_INSTRUCTIONS):
        assert "ONLY flagged state" not in text


def test_worktree_review_separates_holders_from_ownership_and_commit_risk() -> None:
    for prompt in (DANGEROUS_DELETE_VERDICT_INSTRUCTIONS, JUDGE_SYSTEM_PROMPT):
        assert "positive evidence in this tree" in prompt
        assert "'ignored: no evidence' excludes only that pid" in prompt
        assert "'busy=unknown' or an unreadable cwd alone proves neither" in prompt
        assert "'owning session running' is a separate risk" in prompt
        assert "possible loss of unique local commits, not process activity" in prompt

    busy = DANGEROUS_DELETE_CATEGORY_CRITERIA["busy_worktree"]
    assert "Only with positive evidence" in busy
    assert "'busy=unknown'" in busy and "unreadable cwd alone" in busy
    assert "running owner alone" in busy and "detached HEAD" in busy
    data = DANGEROUS_DELETE_CATEGORY_CRITERIA["unapproved_repo_or_user_data"]
    assert "unique local commits" in data and "reachable from NO ref" in data
    session = DANGEROUS_DELETE_CATEGORY_CRITERIA["harness_state_or_other_session"]
    assert "owning session running" in session


def test_dangerous_delete_verdict_and_empty_expansion_criteria_are_calibrated() -> None:
    allow_criterion = DANGEROUS_DELETE_VERDICT_CRITERIA["allow"]
    block_criterion = DANGEROUS_DELETE_VERDICT_CRITERIA["block"]
    empty_criterion = DANGEROUS_DELETE_CATEGORY_CRITERIA["dangerous_empty_expansion"]

    assert "$$" in allow_criterion
    assert "trap cleanup" in allow_criterion
    assert "sourced-script" in allow_criterion
    assert "single-file redirections" in allow_criterion
    assert "post-merge idle worktree removal" in allow_criterion
    assert "owning session running" in allow_criterion
    assert "not locked" in allow_criterion
    assert "only non-sensitive ignored entries" in allow_criterion
    assert "cannot prove regenerable" not in allow_criterion

    assert "owning session running" in block_criterion
    assert "locked" in block_criterion
    assert "sensitive ignored files (.env/key/pem/secret)" in block_criterion
    assert "nested git repositories" in block_criterion
    assert "unreadable ignored payload" in block_criterion
    assert "actual recursive delete" in block_criterion
    assert "unset variable" in block_criterion

    assert "or leave no verifiable target" not in empty_criterion
    assert "or leave no verifiable target" not in allow_criterion
    assert "or leave no verifiable target" not in block_criterion
    assert 'rm -rf "$UNSET/"' in empty_criterion
    assert 'rm -rf "$UNSET"/*' in empty_criterion
    assert "NOT shell PID '$$'" in empty_criterion
    assert "sourced script variables" in empty_criterion
    assert ': >"$VAR"' in empty_criterion


def test_system1_allows_scratchpad_note_writes_but_keeps_session_state_blocked() -> None:
    """Field case 2026-12-22: a reviewer subagent writing its comment files into
    another session's scratchpad/review/ was blocked twice as "harness state".
    Writer scratchpads are shared working scratch; config, transcripts and
    guardrail state stay blocked."""
    instructions = DANGEROUS_DELETE_VERDICT_INSTRUCTIONS
    assert "INCLUDING another session's scratchpad" in instructions
    assert "scratchpad is shared working scratch meant for cross-session handoff" in instructions
    assert "another session's scratchpad" in instructions
    assert "scratchpad note" in instructions
    assert "NOT scratchpad notes" in instructions
    assert "harness state/secrets (config, session transcripts, guardrail state" in instructions

    allow = DANGEROUS_DELETE_VERDICT_CRITERIA["allow"]
    block = DANGEROUS_DELETE_VERDICT_CRITERIA["block"]
    assert "another session's scratchpad" in allow
    assert "NOT routine scratchpad note files" in block
    assert "session config or transcripts" in block
    category = DANGEROUS_DELETE_CATEGORY_CRITERIA["harness_state_or_other_session"]
    assert "NOT routine writing of scratchpad note/report files" in category
    for prompt in (JUDGE_SYSTEM_PROMPT, DANGEROUS_DELETE_VERDICT_INSTRUCTIONS):
        assert "another session's scratchpad" in prompt
        assert "scratchpad note" in prompt
    assert "NOT routine scratchpad note files" in JUDGE_SYSTEM_PROMPT


def test_build_question_specs_and_reason_for_block_expose_calibrated_empty_expansion() -> None:
    req = System1ReviewRequest(
        rule="dangerous-delete",
        tool="bash",
        command='SCRATCH="$LOCAL_OPERATOR_SCRATCHPAD/wave2-qa-$$"; rm -rf "$SCRATCH"',
        kind="dangerous_delete",
    )
    specs = {
        spec_id: (instructions, criteria)
        for spec_id, _kind, instructions, criteria in build_question_specs(req)
    }

    assert specs["verdict"][0] == DANGEROUS_DELETE_VERDICT_INSTRUCTIONS
    assert specs["verdict"][1] == DANGEROUS_DELETE_VERDICT_CRITERIA
    empty_spec = specs["risk_category"][1]["dangerous_empty_expansion"]
    assert empty_spec == DANGEROUS_DELETE_CATEGORY_CRITERIA["dangerous_empty_expansion"]
    assert "or leave no verifiable target" not in empty_spec

    block_reason = reason_for_block("dangerous_delete", "dangerous_empty_expansion")
    assert block_reason == RISK_CATEGORY_REASONS["dangerous_empty_expansion"]
    assert "leave no verifiable target" not in block_reason
