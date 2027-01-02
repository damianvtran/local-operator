"""The ``ask`` tool: what it advertises, what it validates, what it reports.

The tool replaced PROSE. Without it a model that needs a decision writes its
options into the reply — observed verbatim as "(A) Drop email … (B) Escalate it
properly … (C) You have context I don't" — which nobody can click, nobody can
key-select, and the agent then has to re-parse from free text.

So the contracts pinned here are the ones that keep it from regressing into that
surface or into something worse than it: the tool must not EXIST where no human
can answer it, a refusal to answer must not read as a failure, and the free-text
answer must survive the round trip, because "an answer that was not on the list"
is what the prose version was reaching for with its third option.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import AgentTool, AskQuestion, ToolContext, ToolResult
from local_operator.tools import builtin
from local_operator.tools.registry import create_tools


def _questions(
    *, multi: bool = False, recommended: int | list[int] | None = None
) -> list[dict[str, Any]]:
    return [
        {
            "id": "stale",
            "question": "What should happen to the stale rows?",
            "options": [
                {"label": "Drop them", "description": "nothing reads the column"},
                {"label": "Backfill from the audit log", "description": "slower, keeps history"},
            ],
            "multi": multi,
            "recommended": recommended,
        }
    ]


def _context(hook: Any | None, *, has_ui: bool = True) -> ToolContext:
    return ToolContext(cwd=".", session_id="s", has_ui=has_ui, ask_user=hook)


def _tools(context: ToolContext) -> dict[str, AgentTool]:
    return {tool.name: tool for tool in create_tools(context)}


async def _call(context: ToolContext, args: dict[str, Any]) -> ToolResult:
    tool = _tools(context)["ask"]
    return await tool.execute("call-1", args, None, None, context)  # type: ignore[operator]


async def _answer_with(result: dict[str, list[str]] | None):
    """A host hook that records the questions it was given and answers ``result``."""
    seen: list[list[AskQuestion]] = []

    async def hook(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
        seen.append(questions)
        return result

    return hook, seen


# --- availability -----------------------------------------------------------


def test_ask_exists_when_a_host_can_actually_answer_it() -> None:
    async def hook(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
        return None

    assert "ask" in _tools(_context(hook))


def test_ask_exists_for_a_host_that_can_answer_without_driving_a_frontend() -> None:
    """#868: ``has_ui`` is not the "a human is present" signal it looks like.

    It means "this host drives a rich frontend state store", and the detached
    runtime behind every interactive ``lop`` session since 0.45.0 constructs
    with it OFF and then installs a working ask gate. Gating on the flag as
    well as the hook therefore withheld the tool from the default path — a
    person at the terminal, ready to answer, and ``ask`` advertised to nobody.
    The hook is the whole gate.
    """

    async def hook(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
        return None

    assert "ask" in _tools(_context(hook, has_ui=False))


def test_ask_is_absent_without_an_ask_hook_even_when_a_ui_is_claimed() -> None:
    """This is the case that keeps SUBAGENTS out. A child inherits ``has_ui``
    from its parent and is built with no ask handler, so the hook's absence — not
    the flag — is what stops a delegated agent from mounting a question on the
    parent's screen and blocking on a human who was never shown it."""
    assert "ask" not in _tools(_context(None))


# --- restraint --------------------------------------------------------------
#
# The brake and its triggers ship in ``system.md``'s "Deciding and asking",
# rendered exactly when ``ask`` is held (``has_ask``, derived from the session's
# live tools; compaction rewrites history, never the system blocks). The tool
# description carries a POINTER to those rules rather than a second copy (wave
# 2, 2026-11-19: ~1.8k chars on every call of every ask-holding session). These
# pin the contract on the surface that now carries it, not the wording.


def _ask_holding_head() -> str:
    """Block 0 for a session that holds ``ask``, the shape the factory renders."""
    from local_operator.prompts_api import build_system_blocks

    async def hook(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
        return None

    tools = list(_tools(_context(hook)).values())
    assert any(tool.name == "ask" for tool in tools)
    head = build_system_blocks(tools, skills_block="", env_details="env", date_str="2026-01-01")[0]
    return " ".join(head.split())


def test_ask_description_points_at_the_rules_it_no_longer_repeats() -> None:
    async def hook(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
        return None

    text = " ".join(_tools(_context(hook))["ask"].description.split())
    assert "never for FYI" in text
    assert 'last resort under the system prompt\'s "Deciding and asking" rules' in text
    # The heading it names must exist in the prompt the same session renders.
    assert "### Deciding and asking" in _ask_holding_head()


def test_ask_advertises_itself_as_a_last_resort_not_a_checkpoint() -> None:
    """A tool described only by what it is FOR gets used whenever it fits.

    Measured over 600 local sessions: 156 calls, and 35 in one session on work
    that had already been authorized end to end. The dominant shape was not a
    genuine fork but a research result reported as a question ("here is what I
    found, how do you want it handled?"), which hands back the judgement the
    delegation existed to buy. So the prompt must state the alternative —
    decide it yourself — wherever ``ask`` is held.
    """
    head = _ask_holding_head()
    assert "Deciding is your job; `ask` is the exception" in head
    assert "resolve the question yourself" in head
    # ``create_tools`` here builds no ``task``, so the subagent route is gated
    # out (PR #4375) and the alternatives are tools and documents; the full
    # render's subagent clause is pinned in test_prompts_api.py.
    assert "tools or documents, then act" in head


def test_ask_names_the_cases_that_do_warrant_a_question() -> None:
    """Restraint must not become silence on an irreversible fork.

    "Ask less" with no stated trigger overshoots into a model that deletes the
    production index rather than spend a picker. The legitimate triggers are
    therefore enumerated with the brake: irreversible without explicit
    approval, genuinely ambiguous, something only the user has, or an answer
    that is theirs to state and cannot be researched.
    """
    head = _ask_holding_head()
    assert "Reach for `ask` only when: the action is destructive or irreversible" in head
    assert "the user has not explicitly approved that action" in head
    assert "something only the user has" in head
    assert "genuinely theirs to state" in head
    # Ambiguity is pinned to the REQUEST, not to the work.
    assert "the words of the request have two plausible readings" in head
    assert "Two technical approaches is your choice; take the reversible one" in head
    assert "Authorization never extends to a destructive or irreversible step by implication" in (
        head
    )


def test_ask_states_that_requested_work_is_already_authorized() -> None:
    """The single most common wasted call was re-confirming the live request."""
    head = _ask_holding_head()
    assert "An instruction already given is standing authorization" in head
    assert "Do not stop to confirm what was already asked for" in head


def test_ask_schema_fields_carry_point_of_call_autonomy_brakes() -> None:
    """Point-of-call brakes live directly on the schema fields read at the
    moment an ``ask`` call is constructed, without changing the wire property
    set."""

    async def hook(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
        return None

    tool = _tools(_context(hook))["ask"]
    assert "passive clicks" in tool.description
    assert set(tool.parameters.get("properties", {}).keys()) == {
        "i",
        "questions",
        "timeout",
        "relay",
        "browser_handoff",
        "console_handoff",
    }

    ask_props = builtin.AskParams.model_json_schema()["properties"]
    assert "already-open tab" in ask_props["browser_handoff"]["description"]

    q_props = AskQuestion.model_json_schema()["properties"]
    assert "plain-language" in q_props["question"]["description"]
    assert "no jargon" in q_props["question"]["description"]
    assert "reversible, act — don't ask" in q_props["recommended"]["description"]
    assert "ONLY when you cannot run/launch it yourself" in q_props["command"]["description"]
    assert "Include cd" in q_props["command"]["description"]
    assert "check `secret` store first" in q_props["secret"]["description"]


# --- schema validation ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_question_with_one_option_is_refused() -> None:
    """A single-option question is an announcement. Rendering it as a picker
    asks the user to ratify a decision that has already been made."""
    hook, seen = await _answer_with({"stale": ["Drop them"]})
    context = _context(hook)
    args = _questions()
    args[0]["options"] = [{"label": "Drop them"}]

    result = await _call(context, {"questions": args})

    assert result.is_error is True
    assert "invalid arguments" in result.text
    assert seen == []  # nothing was put on screen


@pytest.mark.asyncio
async def test_a_recommendation_outside_the_options_is_refused() -> None:
    """Not clamped: a clamp would preselect and visibly endorse a DIFFERENT
    option than the model meant to, which is worse than an error the model can
    correct."""
    hook, seen = await _answer_with({"stale": ["Drop them"]})
    result = await _call(_context(hook), {"questions": _questions(recommended=5)})

    assert result.is_error is True
    assert "recommended" in result.text
    assert seen == []


@pytest.mark.asyncio
async def test_an_empty_question_list_is_refused() -> None:
    hook, seen = await _answer_with(None)
    result = await _call(_context(hook), {"questions": []})

    assert result.is_error is True
    assert "invalid arguments" in result.text
    assert seen == []


@pytest.mark.asyncio
async def test_a_valid_recommendation_reaches_the_host_at_the_top() -> None:
    """The recommendation has to survive parsing, and it arrives HOISTED: the
    model authored it at index 1 and the host is handed it at index 0, because
    position is the only channel some surfaces have for it."""
    hook, seen = await _answer_with({"stale": ["Drop them"]})
    result = await _call(_context(hook), {"questions": _questions(recommended=1)})

    assert result.is_error is False
    assert seen[0][0].recommended == 0
    assert [option.label for option in seen[0][0].options] == [
        "Backfill from the audit log",
        "Drop them",
    ]


# --- results ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_single_choice_comes_back_as_the_label_under_its_question() -> None:
    """The report echoes the QUESTION as well as its id: the ask may be several
    turns back by the time the model reads it, and ``stale: Drop them`` alone
    does not say what was agreed to."""
    hook, _seen = await _answer_with({"stale": ["Drop them"]})
    result = await _call(_context(hook), {"questions": _questions()})

    assert result.is_error is False
    assert "stale — What should happen to the stale rows?" in result.text
    assert "answer: Drop them" in result.text
    assert result.details == {"answers": {"stale": ["Drop them"]}}


@pytest.mark.asyncio
async def test_a_multi_select_answer_keeps_every_label() -> None:
    hook, _seen = await _answer_with(
        {"stale": ["Drop them", "Backfill from the audit log"]},
    )
    result = await _call(_context(hook), {"questions": _questions(multi=True)})

    assert result.is_error is False
    assert "answer: Drop them; Backfill from the audit log" in result.text


@pytest.mark.asyncio
async def test_free_text_comes_back_verbatim_although_no_option_carried_it() -> None:
    """The whole reason the picker offers an "Other" row. The prose surface this
    replaces needed one constantly — its third option was literally "You have
    context I don't" — and an answer reported as an option INDEX could not carry
    it at all."""
    typed = "neither — archive them to S3 first"
    hook, _seen = await _answer_with({"stale": [typed]})
    result = await _call(_context(hook), {"questions": _questions()})

    assert result.is_error is False
    assert f"answer: {typed}" in result.text
    assert result.details == {"answers": {"stale": [typed]}}


@pytest.mark.asyncio
async def test_answering_nothing_is_a_result_and_not_an_error() -> None:
    """Refusing to answer is a decision. Reported as an error the model either
    retries the same question or stops; reported as this text it takes its own
    recommendation and says what it assumed."""
    hook, _seen = await _answer_with(None)
    result = await _call(_context(hook), {"questions": _questions()})

    assert result.is_error is False
    assert result.text == builtin.ASK_UNANSWERED_TEXT
    assert "closed the question without answering" in result.text


@pytest.mark.asyncio
async def test_a_mapping_with_nothing_in_it_reads_as_answering_nothing() -> None:
    """A confirmed-but-empty multi-select and an escape are the same outcome to
    a model: nothing was chosen. Two different results would offer a
    distinction it cannot act on differently."""
    hook, _seen = await _answer_with({"stale": [], "other": ["   "]})
    result = await _call(_context(hook), {"questions": _questions()})

    assert result.is_error is False
    assert result.text == builtin.ASK_UNANSWERED_TEXT


@pytest.mark.asyncio
async def test_a_question_the_user_skipped_is_reported_as_not_answered() -> None:
    """Escaping out of question three does not discard the answer to question
    one, so a partial mapping has to render honestly."""
    questions = _questions() + [
        {
            "id": "timing",
            "question": "When should this ship?",
            "options": [{"label": "Now"}, {"label": "After the backfill"}],
        }
    ]
    hook, _seen = await _answer_with({"stale": ["Drop them"]})
    result = await _call(_context(hook), {"questions": questions})

    assert result.is_error is False
    assert "answer: Drop them" in result.text
    assert "timing — When should this ship?" in result.text
    assert "answer: (not answered)" in result.text


@pytest.mark.asyncio
async def test_a_missing_host_hook_is_an_error_not_a_user_refusal() -> None:
    """Unreachable through the advertised tool, and it must not be reported as
    "the user declined": that would have the model act as though a person had
    seen the question on a session where nothing was ever drawn.

    It must also claim NOTHING about who is at a screen. The retired wording
    reported that no interactive surface was attached, so the user could not be
    asked — and parents repeated that claim into ``hub`` messages while a surface
    was attached to their own session. An absent HOOK is a fact about this
    process, not about the operator. The exact text is asserted, so putting the
    claim back has to be deliberate.

    It must NOT carry a ROSTER either (round 1, D3). It used to say "a subagent,
    an `exec` run and a scheduler run have none", and that is wrong about one of
    the three: a supervised ``exec --control`` run DOES have a hook
    (``exec_control`` builds it with ``install_gates=supervised`` and ``serving``
    installs it), which ``build_ask_tool``'s own docstring says three lines
    above that string. A roster is a second copy of a wiring fact; the condition
    is named instead.
    """
    hook, _seen = await _answer_with(None)
    # Built WITH a hook (the builder refuses to create it without one) and then
    # executed against a context that has none — the only way this session's
    # tool list and its executor can disagree.
    tool = builtin.build_ask_tool(_context(hook))
    assert tool is not None
    result = await tool.execute("call-1", {"questions": _questions()}, None, None, _context(None))

    assert result.is_error is True
    assert result.text == (
        "this host has no way to present a question to a person — no ask hook is "
        "wired into this session, so this process cannot put one in front of the "
        "operator. A delegated child's route to them is `hub` to its parent; "
        "otherwise decide without them."
    )
    assert "surface" not in result.text
    assert "screen" not in result.text
    # The roster is gone, and with it the claim the wrong entry made.
    assert "scheduler run" not in result.text
    assert "exec" not in result.text


@pytest.mark.asyncio
async def test_a_host_that_cannot_present_a_question_refuses_in_words() -> None:
    """MINOR-1 / QA Q1 on #2834: a refusal must not arrive as a traceback.

    The queued-only ask surface a resumed worker can install raises
    ``AskUnavailableError`` if anything ever awaits it. Left to ``_guard`` that
    reached the model as ``Tool 'ask' failed unexpectedly:`` plus a stack trace
    of our own paths — the register reserved for defects, not for a host stating
    that nobody can be asked. ``execute_ask`` catches it and returns the
    sentence, the way the ``ApprovalUnavailableError`` sites do.
    """
    from local_operator.session.runtime.serving import AskUnavailableError

    async def hook(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
        raise AskUnavailableError("the queued-ask engine is off for this process")

    result = await _call(_context(hook), {"questions": _questions()})

    assert result.is_error is True
    assert result.text.startswith("No one can be asked on this run")
    assert "the queued-ask engine is off for this process" in result.text
    assert "failed unexpectedly" not in result.text
    assert "Traceback" not in result.text


def test_no_test_still_pins_the_retired_refusal_sentence() -> None:
    """A guard, not documentation: the retired claim must not survive in here.

    Scoped to ``tests/`` on purpose. Product code may quote the old sentence in
    an explanatory comment (``builtin.execute_ask`` does, to say why it went
    away), but a TEST that asserts it would go green on a harness that started
    saying the false thing again — which is exactly how this one was missed the
    first time.
    """
    tests_root = Path(__file__).resolve().parents[2]
    # Assembled from parts, deliberately: written whole, this guard's own source
    # would be the first offender it reported.
    needle = "No interactive" + " surface"
    offenders = sorted(
        str(path.relative_to(tests_root))
        for path in tests_root.rglob("*.py")
        if needle in path.read_text(encoding="utf-8", errors="replace")
    )

    assert offenders == []


# --- secret questions -------------------------------------------------------


def _secret_question(qid: str = "GITHUB_TOKEN") -> dict[str, Any]:
    return {
        "id": qid,
        "question": "Paste the deploy token.",
        "options": [],
        "secret": True,
    }


@pytest.mark.asyncio
async def test_a_secret_question_with_options_is_refused() -> None:
    """A secret question is a masked paste, not a picker. Options would put a
    choice list on a surface that must never echo the value."""
    hook, seen = await _answer_with({"GITHUB_TOKEN": ["sk-secret"]})
    args = _secret_question()
    args["options"] = [{"label": "Use the env one"}, {"label": "Skip"}]
    result = await _call(_context(hook), {"questions": [args]})
    assert result.is_error is True
    assert seen == []


@pytest.mark.asyncio
async def test_a_secret_question_stores_the_value_and_reports_only_the_key() -> None:
    """The pasted bytes must not ride the tool result: that text is persisted
    to the transcript and replayed to the provider."""
    from local_operator.variables import VariableStore

    secret = "ghp_this_is_a_real_looking_token"
    hook, seen = await _answer_with({"GITHUB_TOKEN": [secret]})
    store = VariableStore(cwd="/tmp", env={})
    context = ToolContext(cwd=".", session_id="s", has_ui=True, ask_user=hook, variables=store)
    result = await _call(context, {"questions": [_secret_question()]})

    assert result.is_error is False
    assert secret not in result.text
    assert "answer: GITHUB_TOKEN" in result.text
    assert result.details == {"answers": {"GITHUB_TOKEN": ["GITHUB_TOKEN"]}}
    assert store.credential_names() == ["GITHUB_TOKEN"]
    assert store.credential_env()["GITHUB_TOKEN"] == secret
    assert seen[0][0].secret is True


@pytest.mark.asyncio
async def test_a_stored_secret_question_announces_the_key_to_the_session() -> None:
    """The ask result names the key once; the session journal is what makes
    it findable on every LATER turn. Without the announce hook call, the
    operator's pasted credential was stored and then forgotten by the model
    two turns later (the failure behind session 835fbcafdc27)."""
    from local_operator.variables import VariableStore

    secret = "ghp_announce_me_never_show"
    hook, _seen = await _answer_with({"GITHUB_TOKEN": [secret]})
    store = VariableStore(cwd="/tmp", env={})
    announced: list[tuple[str, dict[str, Any]]] = []

    def journal(key: str, **kwargs: Any) -> None:
        announced.append((key, kwargs))

    context = ToolContext(
        cwd=".",
        session_id="s",
        has_ui=True,
        ask_user=hook,
        variables=store,
        journal_credential=journal,
    )
    result = await _call(context, {"questions": [_secret_question()]})

    assert result.is_error is False
    assert announced == [("GITHUB_TOKEN", {"replaced": False})]
    # The announce payload must carry the key, never the value.
    assert secret not in str(announced)


@pytest.mark.asyncio
async def test_an_announce_hook_failure_does_not_fail_the_ask() -> None:
    """The credential is stored before the announcement runs; a host whose
    journal hook raises must not lose the answer it already holds."""
    from local_operator.variables import VariableStore

    secret = "ghp_hook_blows_up"
    hook, _seen = await _answer_with({"GITHUB_TOKEN": [secret]})
    store = VariableStore(cwd="/tmp", env={})

    def broken_journal(key: str, **kwargs: Any) -> None:
        raise RuntimeError("journal unavailable")

    context = ToolContext(
        cwd=".",
        session_id="s",
        has_ui=True,
        ask_user=hook,
        variables=store,
        journal_credential=broken_journal,
    )
    result = await _call(context, {"questions": [_secret_question()]})
    assert result.is_error is False
    assert "answer: GITHUB_TOKEN" in result.text
    assert store.credential_names() == ["GITHUB_TOKEN"]


@pytest.mark.asyncio
async def test_a_declined_secret_question_reports_the_decline_not_the_generic_text() -> None:
    """Escaping a secret question is a refusal, not a stored blank — and it is
    not the generic "decide yourself … carry on" either: a secret question has
    no recommended option to fall back on, and carrying on is exactly what must
    not happen when the credential a privileged command was waiting for never
    arrived (UX round 1, U3)."""
    hook, _seen = await _answer_with(None)
    from local_operator.variables import VariableStore

    store = VariableStore(cwd="/tmp", env={})
    context = ToolContext(cwd=".", session_id="s", has_ui=True, ask_user=hook, variables=store)
    result = await _call(context, {"questions": [_secret_question()]})

    assert result.is_error is False
    assert result.text == builtin.ASK_SECRET_UNANSWERED_TEXT
    assert "did not hand over the credential" in result.text
    assert "decide yourself" not in result.text
    assert store.credential_names() == []


@pytest.mark.asyncio
async def test_a_closed_mixed_batch_still_reports_the_secret_decline() -> None:
    """One secret question in a closed batch makes the whole report the
    secret-aware decline: the generic text would send the model to its own
    recommendation for work the missing credential was needed for (U3)."""
    hook, _seen = await _answer_with(None)
    result = await _call(_context(hook), {"questions": [*_questions(), _secret_question()]})

    assert result.is_error is False
    assert result.text == builtin.ASK_SECRET_UNANSWERED_TEXT


@pytest.mark.asyncio
async def test_a_partially_answered_batch_reports_the_secret_as_not_provided() -> None:
    """A batch whose option question was answered and whose secret one was not
    keeps the normal path — the model gets the answer it has and sees the
    credential marked ``<not provided>``, which is the honest partial report
    (U3's "mixed batches sensible")."""
    from local_operator.variables import VariableStore

    hook, _seen = await _answer_with({"stale": ["Drop them"]})
    store = VariableStore(cwd="/tmp", env={})
    context = ToolContext(cwd=".", session_id="s", has_ui=True, ask_user=hook, variables=store)
    result = await _call(context, {"questions": [*_questions(), _secret_question()]})

    assert result.is_error is False
    assert result.text != builtin.ASK_SECRET_UNANSWERED_TEXT
    assert "Drop them" in result.text
    assert builtin.ASK_SECRET_NOT_PROVIDED in result.text


@pytest.mark.asyncio
async def test_a_list_recommendation_is_accepted_on_a_multi_select() -> None:
    hook, seen = await _answer_with({"stale": ["Drop them"]})
    result = await _call(_context(hook), {"questions": _questions(multi=True, recommended=[1, 0])})

    assert result.is_error is False
    question = seen[0][0]
    assert (question.recommended, question.recommended_all) == (0, [0, 1])
    assert [option.label for option in question.options] == [
        "Backfill from the audit log",
        "Drop them",
    ]


@pytest.mark.asyncio
async def test_a_list_recommendation_on_a_single_select_is_a_correctable_error() -> None:
    hook, seen = await _answer_with(None)
    result = await _call(_context(hook), {"questions": _questions(recommended=[0, 1])})

    assert result.is_error is True
    assert "several recommendations need multi=true" in result.text
    assert seen == []


def test_the_ask_tool_text_no_longer_claims_a_preselection() -> None:
    from local_operator.tools.tool_docs import TOOL_NOTES

    notes = repr(TOOL_NOTES["ask"])
    assert "preselected" not in notes
    assert "recommend several" in notes
