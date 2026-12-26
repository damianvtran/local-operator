"""The credential-SHAPE pass, on every surface a model can read.

**What this file is for.** ``test_agent_surfaces.py`` guards the redaction of
values the session KNOWS; this one guards the other half — a credential
recognised by how it is SPELLED, which is the only thing that can catch a secret
this session was never told. That distinction is the whole defect it closes: a
subagent ran ``kubectl exec … env`` against a production pod, the masking in the
pipeline was the agent's own ``sed`` (whose pattern had no ``DSN``), and the
harness had no fallback, so ``MONGO_DSN=mongodb+srv://user:<pw>@host`` landed in
a transcript on disk in full.

**Why the corpus is parametrised over surfaces.** The failure this file exists
to prevent is a case that passes on one path and leaks on another, so every
corpus case is run through ALL of the model-visible paths the tree has:
the pattern pass, the composed pass, the variable store's ``redact`` (the loop's
hook and the live-text path), the pipe filter (live stream and background-job
peek), the session's ``redact_tool_result`` hook, and the journaled/replayed
tool-call arguments. A new surface that forgets one of them fails here rather
than in production.

The NEGATIVE half is not a courtesy: this pass runs over every tool result, so a
rule that masks ordinary output blinds the agent to the text it is reading. Both
halves carry their reasons in ``credential_shape_corpus``.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import re
import shlex
import signal
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, SupportsIndex, cast

import pytest

from local_operator import redaction_shapes
from local_operator.harness import secret_sinks
from local_operator.harness.redaction import (
    current_tool_source,
    summarize_arguments,
    tool_source,
)
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    CustomMessage,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
)
from local_operator.redaction_shapes import (
    REDACTION_MARKER,
    credential_dump_notice,
    match_shape_names,
    scrub_secrets,
    scrub_shapes,
    scrub_shapes_with_hits,
)
from local_operator.session.session import Session, _default_convert_to_llm
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.variables import VariableStore, redact_secret_values
from tests.unit.secrets.credential_shape_corpus import (
    COMPACT_TOKEN_PAIR,
    COUNT_QUALIFIER_NAMES,
    COUNT_TAIL_RELEASED_NAMES,
    COUNTER_USAGE_LINE,
    DUMP_COMMAND_CASES,
    FIXTURE_VALUE,
    GITHUB_STATELESS_TOKEN,
    KEBAB_IDENTIFIER,
    KEBAB_IDENTIFIER_FOUR_SEGMENT,
    KEBAB_IDENTIFIER_WITH_DIGIT,
    NEGATIVE_CASES,
    OPAQUE_UUID_VALUE,
    POSITIVE_CASES,
    PRE_ESCAPED_LINE,
    SECRET_NAME_REFUSAL_FOOTER,
    SECRET_REFERENCE_PLACEHOLDER,
    STORE_ENTRY_NAME,
    TYPE_ANNOTATION_NEGATIVES,
    TYPE_ANNOTATION_POSITIVES,
    VENDOR_IDENTIFIER_MATRIX,
    VENDOR_REAL_KEY_POSITIVES,
    Case,
    _compact,
)

#: The angle brackets, assembled rather than spelled: this file is read by agents
#: THROUGH the pass it describes, so the spellings below are built from ordinals and
#: never appear as literals in the source.
_LT, _GT = chr(60), chr(62)

#: A synthetic credential. Never a real one, and never asserted into anything a
#: human reads: the corpus carries the shapes, this carries the containment.
SENTINEL = "mongodb+srv://svc_user:sh4pedSentinelPw@db.internal/app"


#: The credential INSIDE ``SENTINEL`` — the part a mask has to remove. Derived
#: from the sentinel rather than written again, so no test in this file has to
#: spell a credential-shaped literal of its own.
SENTINEL_FRAGMENT = SENTINEL.split(":", 1)[1].rsplit("@", 1)[0]


def _exposed_text() -> str:
    """The corpus's own ESCALATING case: a DSN with the username as its password.

    The pair of fixtures this file needs is "masked whole" (``SENTINEL``) and
    "readable material left behind", and only the corpus knows which spellings
    grade as the second: the DSN rule deliberately keeps the userinfo username, so
    ``amqp://guest:guest@…`` reads its own password back and the classification
    escalates. Derived rather than written out, so this file still spells no
    credential-shaped literal of its own, and so the day the corpus changes its
    mind the tests follow it instead of disagreeing with it.
    """
    return next(case.text for case in POSITIVE_CASES if case.reason == "amqp DSN")


def _store(text: str) -> str:
    return VariableStore(cwd=".").redact(text)


def _live_text(text: str) -> str:
    """The UI-facing live text path (bash stream, job peek, abort receipt)."""
    return builtin._redact_tool_text(text, ToolContext(cwd=".", variables=VariableStore(cwd=".")))


def _pipe_whole(text: str) -> str:
    """The pipe filter, one feed plus the end-of-stream flush."""
    redactor = builtin._PipeRedactor([])
    return (redactor.feed(text.encode()) + redactor.feed(b"", final=True)).decode()


def _session_hook(text: str) -> str:
    """The loop's ``redact_tool_result`` hook, over a real Session.

    A FRESH store per call, because the store CONTAINS: a value the shape pass
    matched is registered for the rest of the session, so a shared store would
    let one corpus case mask another's text — correct behaviour, wrong
    measurement (the negative half has to survive in a session that never saw
    that value). The Session itself is reused; only the store is replaced.
    """
    session = _session()
    session._variables = VariableStore(cwd=".")
    return session._redact_tool_result_text(text)


def _journaled(text: str) -> str:
    """The copy of an assistant turn that history STORES and REPLAYS."""
    from local_operator.harness.loop import _scrub_history_arguments

    message = Message(
        role="assistant",
        content=[TextContent(text="")],
        tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": text})],
    )
    scrubbed = _scrub_history_arguments(message, scrub_secrets)
    assert isinstance(scrubbed, Message)
    return str(scrubbed.tool_calls[0].arguments["command"])


#: Every model-visible path, by name. The invariant the corpus pins: a case that
#: is masked on one of these is masked on all of them.
SURFACES: dict[str, Callable[[str], str]] = {
    "shapes": scrub_shapes,
    "composed": scrub_secrets,
    "store.redact": _store,
    "live-text": _live_text,
    "pipe-filter": _pipe_whole,
    "session-hook": _session_hook,
    "journaled-arguments": _journaled,
}


async def _never_streams(_request: Any, _signal: Any = None) -> AsyncIterator[Any]:
    """A provider stream these tests never reach: they call the hook directly.

    An async GENERATOR rather than a plain coroutine because that is what the
    loop's contract requires; a stub with the wrong shape would be a typing
    error here and a ``TypeError`` the day one of these tests grew a turn.
    """
    if False:  # pragma: no cover - makes this an async generator
        yield None
    raise AssertionError("the redaction tests never reach the provider stream")


def _session(tmp: Path | None = None) -> Session:
    """A real Session, built the way ``session_factory`` builds one.

    FRESH per call rather than cached, and that is not merely tidy: the store
    CONTAINS — a value the shape pass matched is registered for the rest of the
    session and masked in every later result — so one cached session let a corpus
    case mask another case's text, and the incident dedupe keyed on
    ``(tool, labels)`` was reachable from a neighbouring test. Isolated cases are
    what makes a per-surface parametrisation meaningful.
    """
    cwd = tmp or Path(tempfile.mkdtemp(prefix="shape-test-"))
    return Session(
        model=ModelSpec(provider="test", model_id="unit-model", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(cwd / "session"),
        system_blocks_provider=lambda *_a: [],
        yolo=True,
        cwd=str(cwd),
        variables=VariableStore(cwd=str(cwd)),
    )


# --- the corpus, over every surface -----------------------------------------


@contextmanager
def _surface_runner(surface: str, tmp_path: Path) -> Iterator[Callable[[str], str]]:
    """Yield a per-surface callable reusing one ``Session`` for ``session-hook``.

    For ``session-hook``, ``Session``/``Transcript`` is built once under
    ``tmp_path`` and given a FRESH ``VariableStore`` (and cleared incident
    dedupe state) on every case so cases remain strictly isolated while
    avoiding hundreds of redundant temp dirs and ``Transcript`` creations.
    Closing ``session.transcript`` on exit avoids leaving open transcript FDs
    across parametrized runs.
    """
    if surface != "session-hook":
        yield SURFACES[surface]
        return
    session = _session(tmp_path / "hook-session")

    def run_hook(text: str) -> str:
        session._variables = VariableStore(cwd=str(tmp_path))
        session._reported_shape_incidents.clear()
        session._pending_shape_incidents.clear()
        return session._redact_tool_result_text(text)

    try:
        yield run_hook
    finally:
        session.transcript.close()


@pytest.mark.parametrize("surface", sorted(SURFACES))
def test_a_credential_shape_is_masked_on_every_surface(
    surface: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every positive corpus case is masked on every surface.

    Parametrized by ``surface`` (7 items) looping over ``POSITIVE_CASES`` and
    collecting ALL failures rather than expanding into ~2,200 separate pytest
    items whose runtime was 72% autouse conftest setup/teardown.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    failures: list[str] = []
    with _surface_runner(surface, tmp_path) as runner:
        for case in POSITIVE_CASES:
            scrubbed = runner(case.text)
            if REDACTION_MARKER not in scrubbed:
                failures.append(f"{surface} left {case.reason} readable")
            elif scrubbed == case.text:
                failures.append(f"{surface} did not rewrite {case.reason}")
    assert not failures, f"{len(failures)} positive shape failure(s) on {surface}:\n" + "\n".join(
        failures
    )


@pytest.mark.parametrize("surface", sorted(SURFACES))
def test_ordinary_text_is_left_byte_identical_on_every_surface(
    surface: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over-masking is a defect: every negative corpus case survives untouched everywhere."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    failures: list[str] = []
    with _surface_runner(surface, tmp_path) as runner:
        for case in NEGATIVE_CASES:
            if runner(case.text) != case.text:
                failures.append(f"{surface} rewrote {case.reason}")
    assert not failures, f"{len(failures)} negative shape failure(s) on {surface}:\n" + "\n".join(
        failures
    )


#: The corpus rows that make the MASK MARKER their own subject, named by REASON so
#: that a rename or a removal fails loudly instead of quietly checking nothing.
MASK_MARKER_NEGATIVE_REASONS: tuple[str, ...] = (
    "the mask marker alone: the pass's own output is not its own input",
    "the marker inside prose, in a credential position: a peer's evidence",
    "the marker inside a JSON tool argument: the shape a bash call journals",
)


def test_the_mask_marker_neither_masks_nor_labels_nor_escalates() -> None:
    """A message carrying the marker files no incident — the peer's report, pinned.

    The third of three "credential reached X" reports was this claim: a message that
    CONTAINS the mask marker re-fires a fresh incident, so "a detector whose output
    is its own input cannot settle". It is measured false, and the corpus could not
    settle it because the marker appeared in no row on either half; a claim that
    travels as prose is a claim the next session re-litigates, so it takes rows.

    What this test adds over the rows is the rest of the claim. The parametrised
    negative test asserts the BYTE half — the marker survives every surface — and
    the corpus digest pins the label and severity of what the table MATCHES, which
    for these rows is nothing. The three assertions below are stated together
    because they are one finding: no mask, no label, no escalation. ``reached_model``
    is derived from the hit list (:func:`shape_report`), so the empty hit list is
    what keeps the escalation half from being vacuously true — a rule that matched
    would file a hit, and the ``.npmrc`` ``_authToken=`` spelling is one of this
    table's own measured examples of a hit that files, labels, and still does not
    escalate — eight labels over the 23 corpus rows that re-fire, enumerated where
    the marker rows argue their own boundary in ``credential_shape_corpus``.
    """
    cases = [case for case in NEGATIVE_CASES if case.reason in MASK_MARKER_NEGATIVE_REASONS]
    missing = set(MASK_MARKER_NEGATIVE_REASONS) - {case.reason for case in cases}
    assert not missing, f"the marker rows were renamed or removed: {sorted(missing)}"

    for case in cases:
        # Anti-vacuity first: a row that no longer carries the marker would satisfy
        # every assertion below while pinning nothing at all.
        assert REDACTION_MARKER in case.text, f"{case.reason} no longer carries the marker"
        changed = [name for name, surface in SURFACES.items() if surface(case.text) != case.text]
        assert not changed, f"{case.reason} was rewritten on {changed}"
        assert match_shape_names(case.text) == [], f"{case.reason} was labelled"
        _, hits = scrub_shapes_with_hits(case.text)
        assert not hits, f"{case.reason} filed a hit"
        report = redaction_shapes.shape_report(hits)
        assert report.reached_model is False, f"{case.reason} escalated"


def test_the_corpus_is_big_enough_to_be_evidence() -> None:
    """A guard on the corpus itself, so it cannot be quietly trimmed.

    The counts are the contract the PR body states; asserting them here means a
    later edit that removes cases fails rather than passing with less coverage.
    """
    assert len(POSITIVE_CASES) >= 150
    assert len(NEGATIVE_CASES) >= 50
    assert len(DUMP_COMMAND_CASES) >= 60
    # Both halves must carry a reason: a case without one cannot be argued with.
    assert all(case.reason.strip() for case in (*POSITIVE_CASES, *NEGATIVE_CASES))


def test_the_incidents_own_line_is_a_regression_case() -> None:
    """The measured incident, verbatim apart from the credential itself.

    Kept as its own test rather than only a corpus row because it is the reason
    the module exists, and a future narrowing that leaves the generic cases
    passing while dropping this one would be a false green.
    """
    line = (
        "MONGO_DSN=mongodb+srv://agent_runtime_model_worker:"
        "<pw>@mongodb-prod.example.net/agent_runtime"
    ).replace("<pw>", "Sup3rSecretPw")
    scrubbed = scrub_secrets(line)
    assert "Sup3rSecretPw" not in scrubbed
    assert "agent_runtime_model_worker" in scrubbed, "the user must stay readable"
    assert "mongodb-prod.example.net" in scrubbed, "the host must stay readable"
    assert scrubbed.startswith("MONGO_DSN=mongodb+srv://agent_runtime_model_worker:")


#: What the type clause is worth, as COUNTS rather than as a claim, and measured
#: the way the rest of this file measures a guard: neutralise the arm, count the rows
#: whose reading moves.
#:
#: Measured 2026-09-23 (``_corpus_grading()`` for the corpus under both modules). The
#: first is how many of ``TYPE_ANNOTATION_NEGATIVES`` come back MASKED when the arm
#: is removed — the rows that make the arm load-bearing at all; the second is how
#: many of ``TYPE_ANNOTATION_POSITIVES`` come back READABLE when the arm is widened
#: to everything — the rows that catch the clause over-reaching. Both are floors, not
#: equalities: adding rows may raise them, and a change that lowers one has taken the
#: arm's reach off a case that used to need it.
#:
#: The five negatives the first count does not include are the rows another rule
#: already releases (a bare primitive below the value floor, an annotation carrying
#: ``[``, a keyword argument in a function signature); they are in the corpus as
#: regression rows, and the count says so rather than leaving a reader to wonder.
#:
#: The SECOND count is an EQUALITY since agent review R1-1, and deliberately: its
#: number is the whole size of ``TYPE_ANNOTATION_POSITIVES``, because a wide arm must
#: release every one of them. It was ``8`` while the table held eight rows only
#: because a wide arm happened to release the eight the table happened to hold — the
#: assertion proved nothing about the rows it did not name. Pinning it to
#: ``len(TYPE_ANNOTATION_POSITIVES)`` means a row added to the table without a
#: discriminating reading FAILS here rather than sitting inert in the corpus.
_TYPE_CLAUSE_ROWS_THE_ARM_HOLDS = 15
#: Asserted below as ``len(TYPE_ANNOTATION_POSITIVES)``: every positive must be
#: released by a wide arm, so the row count IS the floor and no stale constant can
#: drift away from the table it measures.
_TYPE_CLAUSE_ROWS_THAT_CATCH_A_WIDE_ARM = len(TYPE_ANNOTATION_POSITIVES)

#: The spellings the CONFINEMENT must mask — the digit, word-break and bare-path
#: conditions — and the condition each one violates. They are the digit-carrying half
#: of the residual class that had no row before agent review R1-1. They are asserted as
#: VALUES rather than left to the corpus because the corpus only proves the whole-line
#: reading: this table SAYS which condition of the documented release each spelling
#: violates. The credential-stem half is in :data:`_STEM_BASE_MUST_MASK`, which is a
#: different arm and has its own test.
_CONFINEMENT_MUST_MASK: tuple[tuple[str, str], ...] = (
    ("Pass" + _LT + "Word" + "7", "a digit in the ARGUMENT"),
    ("Pass7" + _LT + "Word", "a digit in the BASE"),
    ("Abc" + _LT + "Xyz" + "1", "both capitals, a digit in the argument"),
    ("Correct" + "horse" + _LT + "Battery" + "7", "a digit, underscore removed"),
    ("foo" + _LT + "Bar" + _GT, "a LOWERCASE base under a generic"),
    ("abc" + "::" + "def" + _LT + "Bar" + _GT, "a lowercase-qualified leaf under a generic"),
    ("Option" + _LT + "Sha256" + _GT, "a digit inside a NON-primitive type name"),
    ("Sv" + "::" + "Secret", "a CamelCase MODULE segment in a bare path"),
    ("Camel" + "::" + "Word9", "the same convention violation with a digit"),
)

#: The spellings a credential-STEM or credential-WORD base must mask, whatever the
#: ARGUMENT is. The base is the discriminating fact: a type's own base is never a
#: credential word, which is what keeps a real annotation released
#: (:data:`_STEM_BASE_STAYS_RELEASED`).
#:
#: **This table is the R2-1 regression.** Each stem row below was released WHOLE, with
#: no hit, at the head that round reviewed, and masks at ``origin/main``. The gate that
#: let them through was the same inversion R1-2 made one spelling over — a refusal
#: keyed on the ARGUMENT where the fact is the BASE — so a CamelCase argument or a
#: nested application, neither of them a bare primitive, fell past it. A later widening
#: of the ARGUMENT grammar must not be able to re-open that class, which is what
#: asserting every argument shape over a fixed stem is for.
_STEM_BASE_MUST_MASK: tuple[tuple[str, str], ...] = (
    ("Pass" + _LT + "int" + _GT, "a credential-stem base over a bare primitive"),
    ("Pass" + _LT + "any" + _GT, "the same: ``any`` is English, not a type"),
    ("Secret" + _LT + "str" + _GT, "a credential WORD base over a primitive"),
    ("Token" + _LT + "void" + _GT, "the same with ``void``"),
    ("Pass" + _LT + "Phrase" + _GT, "a credential-stem base over a CamelCase argument"),
    ("Passphrase" + _LT + "Word" + _GT, "a stem the whole-word test does not reach either"),
    ("Passkey" + _LT + "Word" + _GT, "the same class one spelling over"),
    ("Auth" + _LT + "Token" + _GT, "a credential-stem base over another credential stem"),
    ("Auth" + _LT + "String" + _GT, "the same over a type name"),
    ("Login" + _LT + "Secret" + _GT, "the same inversion on ``Login``"),
    ("Login" + _LT + "String" + _GT, "the same over a type name"),
    ("Pass" + _LT + "String" + _GT, "a stem base over a type name, digit-free"),
    ("Pass" + _LT + "Vec" + _LT + "u8" + _GT + _GT, "a stem base over a NESTED application"),
    ("Pass" + _LT + "Vec" + _LT + "Phrase" + _GT + _GT, "a nested application of names"),
    ("Pass" + _LT + "Word" + _GT, "the residual BEFORE this round: a stem base masks"),
    # --- the R3-1 class: the same refusal with a QUALIFICATION in front of the stem ---
    # ``_base_is_a_credential_stem`` read the WHOLE base, so a qualified spelling hid the
    # stem behind a module path and every row below was released whole, with NO hit, at
    # the head that round reviewed — while masking at ``origin/main``. The last row is the
    # same mistake with a REFERENCE MARKER in front of the name instead of a ``::`` path:
    # the marker is spelling, the fact is the name after it. These rows are what reds if
    # the leaf read is reverted; the corpus could not, because it had no qualified row
    # (agent review R3-2).
    ("foo" + "::" + "Pass", "a QUALIFIED stem base, no argument list"),
    ("foo" + "::" + "Pass" + _LT + "Word" + _GT, "the same over a CamelCase argument"),
    ("core" + "::" + "Secret", "a qualified credential WORD base, no argument list"),
    (
        "foo" + "::" + "Pass" + _LT + "Vec" + _LT + "u8" + _GT + _GT,
        "the same over a nested application",
    ),
    ("foo" + "::" + "bar" + "::" + "Pass", "a stem leaf TWO segments deep"),
    ("&" + "Pass" + _LT + "Word" + _GT, "a REFERENCE-marked stem base: the marker is not the name"),
    # --- the R4-1 class: the stem in a MIDDLE segment, read by neither end of the path ---
    # The R3-1 fix read the base's FIRST segment (whole-base ``startswith``) and its LAST
    # (the leaf helper). Every segment BETWEEN them was invisible to BOTH, so each row
    # below was released whole, with no hit, on this branch — 504 of 504 in the round-4
    # grid — while masking at ``origin/main``. These rows are what REDS if the segment
    # read is narrowed back to first-and-last; the corpus could not, because it carried
    # no interior-stem row at all, which is the same blindness that let R3-1 survive two
    # rounds (agent reviews R3-2 and R4-3). Both positions are covered, with and without a
    # reference marker and with and without an argument list, because the miss was a
    # POSITION inside a site and not a site.
    ("foo" + "::" + "Pass" + "::" + "Word", "an INTERIOR stem, no argument list"),
    (
        "foo" + "::" + "Pass" + "::" + "Word" + _LT + "X" + _GT,
        "the same interior stem over an argument list",
    ),
    (
        "std" + "::" + "Secret" + "::" + "String",
        "an interior credential WORD, a type name after it",
    ),
    (
        "a" + "::" + "Pass" + "::" + "B",
        "the shortest spelling of the class, terminated by a one-letter leaf",
    ),
    (
        "a" + "::" + "B" + "::" + "Pass" + "::" + "C",
        "two interior positions in a four-segment path",
    ),
    (
        "&" + "Pass" + "::" + "Word" + _LT + "X" + _GT,
        "an interior stem BEHIND a reference marker: both markers at once",
    ),
)

#: The other side of :data:`_STEM_BASE_MUST_MASK`, in the same shape: a type's OWN base
#: over the SAME argument shapes, which must stay released. Read as a pair, the two
#: tables say the release is decided by the base and not by the argument.
_STEM_BASE_STAYS_RELEASED: tuple[tuple[str, str], ...] = (
    ("Vec" + _LT + "int" + _GT, "a type base over a bare primitive"),
    ("Vec" + _LT + "Phrase" + _GT, "a type base over a CamelCase argument"),
    ("Vec" + _LT + "String" + _GT, "a type base over a type name"),
    ("Vec" + _LT + "Vec" + _LT + "u8" + _GT + _GT, "a type base over a nested application"),
    ("Option" + _LT + "Vec" + _LT + "u8" + _GT + _GT, "the same one type down"),
    ("Arc" + _LT + "Mutex" + _LT + "String" + _GT + _GT, "a two-level type application"),
    # The same qualification over a type's OWN base, so the pair still reads as "the base
    # decides": the leaf read must not mask a qualified path whose LEAF is a type name,
    # and a reference marker is not a name either.
    ("foo" + "::" + "Vec" + _LT + "String" + _GT, "a qualified type base over a type name"),
    ("std" + "::" + "Option" + _LT + "String" + _GT, "the same one type over"),
    ("foo" + "::" + "String", "a qualified path whose leaf is a type name, no argument list"),
    ("foo" + "::" + "HashMap", "the same with a two-word type name"),
    ("&" + "str", "a REFERENCE-marked primitive: the marker is not a name either"),
    ("&&" + "str", "the same twice over"),
    # The other side of the R4-1 rows: the same SEGMENTED shape over a type's own
    # names, so the pair still reads as "the segment is the fact". The interior segments
    # here are type-NEUTRAL lowercase names — a CamelCase module segment is refused by
    # the PRE-EXISTING path convention (``segments[:-1]`` must be lowercase, which the
    # ``Sv::Secret`` row of ``_CONFINEMENT_MUST_MASK`` pins), so a CamelCase control
    # would measure that branch rather than this one. What these rows prove is that the
    # segment read does not mask a qualified path whose every segment is a type name.
    (
        "foo" + "::" + "bar" + "::" + "String",
        "an interior TYPE-NEUTRAL segment: nothing credential-shaped anywhere",
    ),
    (
        "foo" + "::" + "bar" + "::" + "Vec" + _LT + "u8" + _GT,
        "the same interior position over a nested application, no argument list",
    ),
)


def test_the_type_annotation_clause_is_load_bearing_in_both_directions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither half of this corpus can pass without the arm, and each half proves it.

    This is the "prove the test can still fail" test for the type clause, and it
    exists because the clause is the kind of guard that is easy to believe without
    evidence: it sits inside a value predicate, it releases rather than masks, and a
    release is invisible unless something asserts the text survived.

    Three readings of the same rows:

    * IN PLACE: every negative comes back byte-identical, which is the fix;
    * REMOVED: the arm returns ``False`` and the rows that depend on it come back
      MASKED — so those rows are evidence for the arm and not for some other rule;
    * WIDENED: the arm returns ``True`` and the positives come back READABLE — the
      direction where the clause stops protecting a credential, which is the failure
      a reader of the corpus alone cannot see.
    """
    import local_operator.redaction_shapes as rs

    in_place = [
        case for case in TYPE_ANNOTATION_NEGATIVES if rs.scrub_shapes(case.text) == case.text
    ]
    assert len(in_place) == len(TYPE_ANNOTATION_NEGATIVES), [
        case.reason for case in TYPE_ANNOTATION_NEGATIVES if case not in in_place
    ]

    monkeypatch.setattr(rs, "_is_type_expression", lambda value: False)
    held = [case for case in TYPE_ANNOTATION_NEGATIVES if rs.scrub_shapes(case.text) != case.text]
    assert len(held) >= _TYPE_CLAUSE_ROWS_THE_ARM_HOLDS, [case.reason for case in held]

    monkeypatch.setattr(rs, "_is_type_expression", lambda value: True)
    released = [
        case for case in TYPE_ANNOTATION_POSITIVES if rs.scrub_shapes(case.text) == case.text
    ]
    assert len(released) == _TYPE_CLAUSE_ROWS_THAT_CATCH_A_WIDE_ARM, [
        case.reason for case in TYPE_ANNOTATION_POSITIVES if case not in released
    ]


def test_the_type_clause_masks_a_digit_carrying_spelling() -> None:
    """The confinement the module documents is the confinement it ENFORCES (R1-1).

    The documented release is the digit-free, symbol-free, single-token spelling
    (``Ident<Ident>``). The first implementation documented that and enforced only
    the symbol half: a digit on EITHER side released the value whole, with NO hit at
    all — a real credential released with nothing in the report to notice, which is
    the dangerous direction the corpus could not see because it pinned only the
    digit-free spelling.

    Each row below is a spelling the arm RELEASED before this round, measured on
    that revision, and each names the condition of the documented release it
    violates. They are asserted as VALUES rather than as corpus lines because this
    block is what says WHICH condition failed — a corpus row proves only that the
    whole line comes back unchanged.

    The last row is the price of the digit rule and is asserted the other way: a
    digit-carrying NON-primitive type name is now MASKED, so ``Option<Sha256>`` is
    the false positive this re-admits. That is the safe direction — masking a type
    is strictly better than releasing a credential — and pinning it here keeps the
    trade visible instead of letting a later change discover it.
    """
    import local_operator.redaction_shapes as rs

    for value, condition in _CONFINEMENT_MUST_MASK:
        assert rs._is_type_expression(value) is False, condition
        # ``API_KEY`` rather than ``DB_PASSWORD``: the name must not COLLIDE with the
        # value, because ``_repeats_its_own_name`` releases a value that repeats its
        # own variable name (``DB_PASSWORD=…password…``) — a pre-existing arm, not this
        # clause, and one this block is not testing. ``API_KEY`` shares no substring
        # with any row here, so the reading below is the type clause's alone.
        text = "API" + "_KEY=" + value
        assert rs.scrub_shapes(text) != text, f"released with no hit: {condition}"

    # The primitives are UNCHANGED by the digit rule: they are type names by fiat.
    for value in (
        "Option" + _LT + "Vec" + _LT + "u8" + _GT + _GT,
        "Vec" + _LT + "u8" + _GT,
        "Cow" + _LT + "'a" + _GT,
        "Arc" + _LT + "Mutex" + _LT + "T" + _GT + _GT,
        "Option" + _LT + "str" + _GT,
    ):
        assert rs._is_type_expression(value) is True, value
        assert rs._carries_a_non_primitive_digit(value) is False, value

    # A bare primitive is proven by a NON-credential base and refused by a
    # credential-stem one — the boundary R1-2 was about, in both directions.
    assert rs._is_type_expression("Vec" + _LT + "u8" + _GT) is True
    assert rs._is_type_expression("HashMap" + _LT + "u8,u8" + _GT) is True
    assert rs._is_type_expression("Pass" + _LT + "int" + _GT) is False
    assert rs._base_is_a_credential_stem("Pass") is True
    assert rs._base_is_a_credential_stem("Vec") is False


def test_the_type_clause_refuses_a_credential_stem_base_whatever_the_argument() -> None:
    """The stem refusal is on the BASE, and this is the R2-1 regression (MAJOR).

    ``_base_is_a_credential_stem`` used to be qualified by
    ``_has_a_bare_primitive_argument``, so a credential-stem base whose argument was a
    CamelCase NAME (``Pass<Phrase>``, ``Auth<Token>``, ``Login<Secret>``) or a nested
    application (``Pass<Vec<u8>>``) fell past both gates and was released WHOLE, with
    no hit at all, while masking at ``origin/main``. ``is_credential_name`` is a
    whole-word test and is ``False`` for every stem but ``passwd``/``pwd``, so it never
    covered them either.

    The two tables are the assertion, and they must be read as a PAIR: every one of
    :data:`_STEM_BASE_MUST_MASK` masks, and every one of
    :data:`_STEM_BASE_STAYS_RELEASED` — the same argument shapes over a type's own base
    — is released. Taken together that is the evidence the release is decided by the
    BASE and not by the argument, which is the inversion both R1-2 and R2-1 shipped.

    **R3-1 is the third spelling of the same inversion, and the qualified rows at the
    end of each table are its regression (R3-2).** The gate read the WHOLE base, so a
    module-qualified stem hid behind the path and the entire class — 5 module prefixes
    x 12 stem leaves x 6 argument shapes — was released whole with no hit, on a spelling
    that masks at ``origin/main``; a reference marker in front of the name defeated it
    the same way, which is why the reference rows are in the same tables rather than in a
    second one. Those rows are what REDS if the leaf read is reverted: the corpus cannot
    red on it, because it has no qualified row at all, and that is exactly how the hole
    survived two rounds (agent review R3-2).

    **R4-1 is the same family one POSITION over, and it is why this enumeration is by
    window rather than by call site (agent review R4-3).** R3-1's fix left the read as
    the FIRST segment (``startswith`` on the whole base) and the LAST (the leaf), so a
    stem in a MIDDLE segment was released whole — ``foo::Pass::Word<X>``,
    ``std``+``::``+``Secret``+``::``+``String``, ``&Pass::Word<X>`` — 504 of 504 measured,
    and 0 of 504 at ``origin/main``. That is a POSITION inside site 1 of the family hunt,
    a site the enumeration marked FIXED: "no other SITE" was true and "no other HOLE"
    was false. The interior rows above are its regression, and they are the third time a
    hole survived because no row covered it (R3-2 was the last). Every release-side test
    in this clause now reads an extraction that returns ALL of a base's ``::`` segments,
    so a narrower window is not available to be chosen at any site.

    Each mask must carry a real hit rather than being silent: a hit is what registers
    the value for the exact-value pass, so a silent mask contains it only on this line.
    """
    import local_operator.redaction_shapes as rs

    # The refusal reads EVERY ``::`` SEGMENT of the base, extracted by the one helper
    # both release-side tests share — a marker or a path in front of the name is
    # SPELLING, and neither is part of what the token is called. The tuple's FIRST entry
    # is the whole token so the first-segment read is kept as well; the rest are the
    # segments, which is what closes the interior position (agent review R4-1).
    assert rs._type_token_segments("foo" + "::" + "bar" + "::" + "Pass") == (
        "foo::bar::Pass",
        "foo",
        "bar",
        "Pass",
    )
    assert rs._type_token_segments("&&" + "Pass") == ("Pass",)
    assert rs._type_token_segments("&" + "str") == ("str",)
    assert rs._type_token_segments("foo" + "::" + "Pass" + "::" + "Word") == (
        "foo::Pass::Word",
        "foo",
        "Pass",
        "Word",
    )
    assert rs._base_is_a_credential_stem("foo" + "::" + "Pass") is True
    assert rs._base_is_a_credential_stem("&" + "Pass") is True
    assert rs._base_is_a_credential_stem("foo" + "::" + "Pass" + "::" + "Word") is True
    assert rs._base_is_a_credential_stem("foo" + "::" + "bar" + "::" + "Pass") is True
    assert rs._base_is_a_credential_stem("foo" + "::" + "Vec") is False
    assert rs._base_is_a_credential_stem("&" + "str") is False

    for value, condition in _STEM_BASE_MUST_MASK:
        assert rs._is_type_expression(value) is False, condition
        # ``API_KEY`` and not ``DB_PASSWORD``: the name must not COLLIDE with the
        # value, because ``_repeats_its_own_name`` releases a value that contains its
        # own variable name (``DB_PASSWORD=…password…``). That arm is pre-existing and
        # unchanged by this clause, and reading through it would measure the wrong one.
        text = "API" + "_KEY=" + value
        masked = rs.scrub_shapes(text)
        assert masked != text, f"released with no hit: {condition}"
        _, hits = rs.scrub_shapes_with_hits(text)
        assert hits, f"a SILENT mask does not register the value: {condition}"
        # The HIT is the assertion, not the mask. A hit is what registers the value for
        # the rest of the session's exact-value pass, so a silent mask contains the
        # credential on this line and nowhere else — and the LABEL says which arm filed
        # it, which is how a row held by a different clause is caught. Measured for
        # every row of all three tables: exactly one, always ``credential-assignment``.
        assert [hit.label for hit in hits] == ["credential-assignment"], condition

    for value, condition in _STEM_BASE_STAYS_RELEASED:
        assert rs._is_type_expression(value) is True, condition
        text = "API" + "_KEY=" + value
        assert rs.scrub_shapes(text) == text, f"containment traded back: {condition}"


def test_the_digit_rule_ignores_a_bare_integer_argument() -> None:
    """A const generic's integer is not a NAME, so the digit rule must not read it.

    ``ArrayVec<u8, 32>`` is a real annotation and its second argument is a bare
    integer, which belongs to no :data:`_TYPE_NAME_TOKEN`. A digit rule that flagged
    any digit in the value would mask every const-generic annotation — and one of
    those is a corpus row that ESCALATED before the fix, so the regression would be
    the exact incident this clause exists to remove.

    The const-generic spelling is NOT released by the arm (the parser reads ``32`` as
    a const argument and the corpus row is contained by another rule), so this test
    asserts the digit rule's own reading and the primitives' rather than claiming the
    row is arm-released. ``Sha256`` is the counter-example: a digit inside a NAME is
    flagged, which is what the enforcement is for.
    """
    import local_operator.redaction_shapes as rs

    assert rs._carries_a_non_primitive_digit("ArrayVec" + _LT + "u8, 32" + _GT) is False
    assert rs._carries_a_non_primitive_digit("u8") is False
    assert rs._carries_a_non_primitive_digit("f64") is False
    assert rs._carries_a_non_primitive_digit("Sha256") is True
    assert rs._carries_a_non_primitive_digit("Ident7") is True
    assert rs._carries_a_non_primitive_digit("Option" + _LT + "Sha256" + _GT) is True


def test_the_type_clause_needs_a_type_only_marker() -> None:
    """The three markers, and the spelling the clause must NOT reach.

    A type-only character — an angle bracket, a path separator, a reference — is what
    makes a value decidable as a type WITHOUT any allowlist of type names, which is
    what lets a custom annotation (``Option<SomeVeryLongTypeName>``) be released. The
    other half of this test is the load-bearing one: a bare word or a bare path is not
    decidable as a type, so ``API_KEY=averylonglowercasename`` keeps masking. A clause
    that released any long lowercase value would be a leak dressed as a fix, and this
    is the assertion that says so.
    """
    import local_operator.redaction_shapes as rs

    assert rs._is_type_expression("Option<String>") is True
    assert rs._is_type_expression("std::collections::HashMap") is True
    assert rs._is_type_expression("&SomeVeryLongEnumName") is True
    # ...and no marker at all is not a type, whatever it is spelled like.
    assert rs._is_type_expression("averylonglowercasename") is False
    assert rs._is_type_expression("public-catalogue-read") is False


def test_the_type_clauses_arguments_must_be_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The argument half of the clause, and the list it rests on.

    A generic application is only a type if what is INSIDE the angles is types. That
    rule is what keeps ``API_KEY=MyPass<secret>`` masked — the spelling a person
    reaches for when they write a passphrase with angle brackets in it — and it is
    carried by two things that can each silently stop working: the argument test, and
    ``_TYPE_PRIMITIVES``, which is what lets a lowercase argument (``u8``, ``str``,
    ``string``) prove itself a type without admitting every lowercase word.

    The primitive list being load-bearing is asserted rather than assumed: emptied,
    the same spelling stops being a type, so a future edit that trims the list loses
    ``Vec<u8>`` and fails here.
    """
    import local_operator.redaction_shapes as rs

    assert rs._is_type_expression("Vec<u8>") is True
    # A lifetime argument, in the spelling the value group actually delivers: the
    # annotation ``Cow<'a, str>`` is cut at the comma-space by the assigned-value
    # class, so the clause reads ``Cow<'a`` — the whole spelling never reaches it,
    # and a test that fed it the whole one would be asserting about dead input.
    assert rs._is_type_expression("Cow<'a") is True
    # A generic whose only argument is a const integer is not a type application, and
    # neither is one whose argument is a word.
    assert rs._is_type_expression("PassWord<1>") is False
    assert rs._is_type_expression("MyPass<secret>") is False

    monkeypatch.setattr(rs, "_TYPE_PRIMITIVES", frozenset())
    assert rs._is_type_expression("Vec<u8>") is False


def test_the_type_clauses_accepted_residual_is_a_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one release this clause makes that is not a type annotation.

    ``DB_PASSWORD=Correcthorse<Battery>`` is a credential spelled exactly as
    ``Ident<Ident>``, and no spelling test separates that from a type application — a
    type name and a chosen password use the same alphabet. It is pinned as a corpus row
    rather than described in prose so a later change has to meet it, and the two
    assertions here are what make it a boundary of THIS clause: the row survives today,
    and it is released by this arm (removed, the same value masks).

    **The residual NARROWED in agent review R2-1, and that is the assertion below.**
    ``Pass<Word>`` used to sit here beside it, released as this residual was; its base
    is a credential STEM (``Pass``), so the stem gate now refuses it whatever the
    argument is, and it is a POSITIVE row. What stays released is a base no one chooses
    a password with — which is the point: the refusal is on the BASE, not the argument.

    The boundary is on BOTH sides, and this test asserts the widening that used to sit
    beside it: the residual is the digit-free, symbol-free, single-token spelling, so
    the digit-carrying sibling of the same row MASKS. Before the confinement was
    enforced that sibling was released whole, which is why a test that only asserted the
    residual would have passed while releasing credentials.
    """
    import local_operator.redaction_shapes as rs

    residual = [case for case in NEGATIVE_CASES if "Ident<Ident>" in case.reason]
    assert len(residual) == 1, [case.reason for case in residual]
    case = residual[0]
    assert rs.scrub_shapes(case.text) == case.text

    monkeypatch.setattr(rs, "_is_type_expression", lambda value: False)
    assert rs.scrub_shapes(case.text) != case.text, "the residual must be this arm's"

    # ...and the credential-STEM spelling that used to be released beside it (agent
    # review R2-1): the same ``Ident<Ident>`` shape, but over a base a person reaches
    # for when they choose a password, so it MASKS rather than sitting in the residual.
    monkeypatch.undo()
    stem_spelling = "API" + "_KEY=" + "Pass" + _LT + "Word"
    assert rs.scrub_shapes(stem_spelling) != stem_spelling, "a stem base must MASK"

    # ...and the sibling that a wide arm used to take with it.
    sibling = "DB" + "_PASSWORD=" + "Pass" + _LT + "Word" + "7"
    assert rs.scrub_shapes(sibling) != sibling, "the digit-carrying sibling must MASK"


def test_an_escape_is_neither_a_name_character_nor_a_line_the_value_may_cross() -> None:
    """The rendering a tool call is JOURNALLED in is a surface, and it has escapes.

    Four claims, each measured, all of them about the same incident — a ``write`` of
    ordinary Python source whose file on disk holds no shape at all, whose arguments
    are scrubbed in their JSON spelling where every newline is the two characters
    ``\\`` and ``n``:

    * the escape's own letter is not part of the NAME, so the count trap still
      counts (the first block);
    * the escape's letters are detached only when they ARE an escape's — in either
      spelling of a literal backslash — so a literal backslash before a name does
      not eat the name (the second);
    * the escape is a line break for the JUDGEMENT, so an ordinary constant is not a
      13-character value (the first block again) — and the MASK may only ever cover
      more than the line the real spelling masks, never less (the third);
    * and the MASK, unlike the judgement, keeps every byte the rendering gave it: a
      value whose own bytes carry an escaped break is masked WHOLE, tail included
      (the fourth) — the direction agent review R1-2 measured the other way round.

    Kept as its own test rather than only corpus rows because the corpus pins the
    SPELLINGS while this pins the INVARIANTS they rest on — a future edit can satisfy
    every row by widening a rule somewhere else and still move this. Every assertion
    here discriminates against at least ONE of the two revisions under review (agent
    review R1-6, R2-F3), and which one it fails on is stated beside it: the count-trap
    block fails on ``origin/main``, while the literal-backslash block, the tail and
    the short-run assertions PASS there and fail only on ``5f757d9c``. Summing them
    into "each one fails on ``origin/main``" was a claim the measurements do not
    support.
    """
    # 1. The escape's letter is the newline's, not the name's: the count trap applies.
    # The prefix matters and is not decoration: a name the count trap covers is spared
    # by ``is_count_shaped``, which keys on the name's FIRST segment, so only a name
    # with something glued to its front can be a false positive here — and the only
    # thing that glues itself there is the escape letter of the line break before it.
    escaped_constructions = (
        PRE_ESCAPED_LINE
        + "MAX"
        + "_TOKENS = 4096"
        + "\\n" * 3
        + "def load_vendor_keys() -> dict[str, str]:",
        PRE_ESCAPED_LINE + "context_tokens=12345678" + "\\n" * 3 + "def run() -> None:",
        PRE_ESCAPED_LINE + "API" + "_KEY = PLACEHOLDER" + "\\n" * 3 + "def run() -> None:",
        # The same trap in the spellings ``json.dumps`` writes for a break it cannot
        # spell in two characters, which is what a payload carrying a raw U+2028
        # arrives as (agent review R1-4).
        PRE_ESCAPED_LINE.replace("\\n", "\\u2028")
        + "MAX"
        + "_TOKENS = 4096"
        + "\\u2028" * 3
        + "def load_vendor_keys() -> dict[str, str]:",
    )
    for text in escaped_constructions:
        assert scrub_shapes(text) == text, f"an escaped break invented a credential in {text!r}"
        assert match_shape_names(text) == []

    # 2. Only an ESCAPE's letters may be detached from a name. A literal backslash is
    # not one, and eating a letter made a credential name unreadable as a credential:
    # the mask was lost where ``origin/main`` kept it (agent review R1-3).
    literal_backslash = "\\" + "PASSWORD=" + "corr" + "ect_horse_bat" + "tery"
    assert "corr" + "ect_horse_bat" + "tery" not in scrub_secrets(literal_backslash)
    assert scrub_shapes(literal_backslash) != literal_backslash

    # 2b. ...and the DOUBLED spelling of the same literal backslash, which is how a
    # rendering writes one. The backslash before the name is itself escaped, so
    # nothing may be detached: R1-3's answer checked only that SOMETHING backslashish
    # preceded the name, and a name that IS a credential word lost its mask here with
    # no hit and nothing registered (agent review R2-F2). This is the half that fails
    # at the revision under review, where the block above passes there and fails on
    # ``5f757d9c``.
    escaped_literal_backslash = "\\\\" + "token=" + FIXTURE_VALUE
    assert FIXTURE_VALUE not in scrub_secrets(escaped_literal_backslash)
    assert scrub_shapes(escaped_literal_backslash) != escaped_literal_backslash

    # 3. A rendered break is a break for the JUDGEMENT, and the MASK may only ever
    # cover MORE than the line the real spelling masks — never less. The two
    # directions on one value: on a REAL break the line after it is a line like any
    # other and stays readable; in the rendering the same assignment is masked whole.
    carried = (
        "CLIENT" + "_SECRET=" + "alpha" + "_run" + "_body" + "\\n" + "more" + "_body" + "_material"
    )
    on_a_real_break = carried.replace("\\n", "\n")
    real_line = "alpha" + "_run" + "_body"
    tail = "more" + "_body" + "_material"
    assert real_line not in scrub_shapes(on_a_real_break), "both surfaces mask the value"
    assert tail in scrub_shapes(on_a_real_break), "the real spelling keeps the next line"

    # 4. ...and it is NOT a break for the MASK: the rendering masks the WHOLE run,
    # where the revision under review left the tail readable under a hit still graded
    # ``complete=True``.
    scrubbed = scrub_secrets(carried)
    assert real_line not in scrubbed, "the key must still be masked"
    assert tail not in scrubbed, "the tail stayed readable"
    assert scrubbed == "CLIENT" + "_SECRET=[redacted]"

    short_run = "CLIENT" + "_SECRET=" + "run" + ">" + "\\n" + "zip" + "tail" + "material"
    scrubbed = scrub_secrets(short_run)
    assert "zip" + "tail" + "material" not in scrubbed, "a short run still crosses the break"

    # The escape is not the name's, so an assignment that begins right after one is
    # still an assignment — judged on the name the escape actually belongs to.
    after_an_escape = PRE_ESCAPED_LINE + "OPENROUTER_API_KEY=" + "QA-fixture-9c1f4a"
    scrubbed = scrub_secrets(after_an_escape)
    assert "QA-fixture-9c1f4a" not in scrubbed
    assert scrubbed.startswith(PRE_ESCAPED_LINE), "the escaped rendering must round-trip"


# --- the pattern pass alone --------------------------------------------------


def test_match_shape_names_reports_labels_and_never_values() -> None:
    labels = match_shape_names(SENTINEL)
    assert labels == ["dsn-password"]

    combined = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG\nPASSWORD=hunter2hunter2"
    assert set(match_shape_names(combined)) == {"credential-assignment"}


def test_match_shape_names_is_empty_for_ordinary_text() -> None:
    assert match_shape_names("max_tokens=4096 and SERVICE_URL=https://api.example.com") == []


def test_scrub_shapes_and_scrub_secrets_agree_on_the_shape_half() -> None:
    """The composed pass is the shape pass over the value pass — not a parallel
    table. Two tables is how one surface ends up masking a DSN and another not."""
    text = f"plain kh17 value: {SENTINEL}"
    assert scrub_secrets(text, ["kh17"]) == scrub_shapes(text.replace("kh17", REDACTION_MARKER))


def test_every_positive_case_trips_the_gate() -> None:
    """The prefilter must not be able to hide a rule.

    ``redaction_shapes`` skips the whole table when a text carries none of its
    anchor substrings, because each rule is a full scan and a tool result can be
    megabytes. A subset of the anchors would therefore fail SILENTLY — a shape
    that no longer fires because nothing in the gate noticed it. This is the test
    that makes adding such a rule fail loudly instead, in CI, against the corpus.
    """
    from local_operator.redaction_shapes import has_shape_anchor

    misses = [case.text for case in POSITIVE_CASES if not has_shape_anchor(case.text)]
    assert not misses, f"these shapes would be skipped by the gate: {misses[:5]}"


def test_the_gate_does_not_trip_on_ordinary_text() -> None:
    """The other half of the gate: it exists to skip work, so it has to skip.

    Asserted on the corpus negatives as a whole (they are ordinary text by
    construction) and on a realistic tool result, because a gate that trips on
    everything costs the table's full price on every result.
    """
    from local_operator.redaction_shapes import has_shape_anchor

    body = ("GET /v1/items 200 12ms\n" * 200) + '{"port": 8080, "status": "ok"}\n' * 100
    assert not has_shape_anchor(body), "an ordinary tool result must skip the table"
    assert not has_shape_anchor("total 12\ndrwxr-xr-x  4 user staff 128 Sep 18 09:12 src")
    assert not has_shape_anchor("SELECT id, name FROM users WHERE active = true;")
    # Many corpus NEGATIVES DO trip it (`max_tokens`, `cache_key`, prose with
    # "password"), and that is by design rather than a leak in the gate: the
    # anchors are deliberately broad because a MISSING one would silently stop a
    # rule from firing, while a FALSE POSITIVE only costs the table's price on
    # that one line — and the corpus asserts the outcome there is unchanged. The
    # count is recorded so a widening that makes the gate useless is visible.
    tripped = [case.text for case in NEGATIVE_CASES if has_shape_anchor(case.text)]
    assert len(tripped) < len(NEGATIVE_CASES) * 0.8, len(tripped)


def test_the_gated_pass_is_fast_on_ordinary_text() -> None:
    """A per-byte budget for the common case, with the margin stated.

    Why a budget at all: this pass runs on every tool result AND on every live
    pipe chunk, so its cost is loop-thread CPU — the resource a TUI freeze is
    made of. The gate exists because the ungated table measured 1.3 µs/byte
    (5 s of blocked loop for a 4 MB result), and a future rule that is
    accidentally quadratic would otherwise be invisible until a user saw a
    frozen screen. Measured here: 0.09 µs/byte for ordinary text after the gate
    and the cheap guards, against 0.4 µs/byte for the same text before them.

    The ceiling is 10x the measured value and is a CATASTROPHE bound, not a
    precision one — the same convention AGENTS.md requires for timing guards on
    a shared machine: it catches an order-of-magnitude regression (a re-added
    per-position loop, a lost gate) without flaking when a loaded runner makes
    this slower by a constant factor. The ratios in
    ``test_the_shape_pass_is_linear_in_the_size_of_the_text`` are the half that
    survives load.
    """
    body = ("GET /v1/items 200 12ms\n" * 2000) + '{"port": 8080, "status": "ok"}\n' * 1000
    elapsed = _scrub_time(body)
    per_byte = elapsed / len(body)
    assert per_byte < 0.9e-6, f"ordinary text costs {per_byte * 1e6:.2f} µs/byte"


def test_a_shape_that_cannot_render_a_mask_is_rejected_at_import() -> None:
    """The table's one unacceptable state, refused where it would be written.

    A shape with neither a replacement nor a guard matches text and leaves it
    alone — it would DETECT a credential and publish it, which is exactly the
    failure this module exists to prevent and the one a reviewer cannot see by
    reading a diff. It is therefore an import-time error, not a runtime
    surprise on whichever result happens to match first.
    """
    from local_operator.redaction_shapes import Shape

    with pytest.raises(ValueError, match="neither a replacement nor a guard"):
        Shape("publishes-everything", re.compile(r"x"), None, None, None)
    with pytest.raises(ValueError, match="both a replacement and a guard"):
        Shape("dead-replacement", re.compile(r"x"), "y", None, lambda m: True)
    with pytest.raises(ValueError, match="names no secret_group"):
        Shape("guarded-without-group", re.compile(r"x"), None, None, lambda m: True)


def test_every_guard_rendered_shape_masks_its_credential_and_keeps_the_rest() -> None:
    """A guarded rule's mask comes from the group, so the readable parts survive.

    Asserted per guarded rule rather than once: the two rules keep different
    things (an assignment keeps its name and separator, a URL-valued name keeps
    the name and the password's user/host), and a future guarded rule that
    replaced the whole match would take back text the operator needs to read.
    """
    from local_operator.redaction_shapes import CREDENTIAL_SHAPES

    guarded = [shape for shape in CREDENTIAL_SHAPES if shape.guard is not None]
    assert {shape.label for shape in guarded} == {
        "credential-assignment",
        "credential-url-value",
        "dsn-password",
        "dsn-password-plain",
        "dsn-password-truncated",
        "cli-credential-flag",
        "vendor-prefixed-token",
        "gcp-service-account-value",
        "gcp-service-account-value-open",
        "authorization-basic-bare",
        "credential-query-param",
        # Guarded since PR #3789 (R4): kubectl, not the client, owns ``-p`` there.
        "client-inline-password",
        # Guarded so benign program auth lookups stay readable across all scanners.
        "npmrc-auth-token",
    }
    npm_value = "SyntheticNpm" + "Token7X9q2"
    npm_masked, npm_hits = scrub_shapes_with_hits(f"//registry.example.org/:_authToken={npm_value}")
    assert npm_masked == f"//registry.example.org/:_authToken={REDACTION_MARKER}"
    assert npm_value not in npm_masked
    assert "npmrc-auth-token" in {hit.label for hit in npm_hits}
    bare_npm = scrub_shapes(f"_auth={npm_value}")
    assert bare_npm == f"_auth={REDACTION_MARKER}"
    client_value = "Guarded" + "Inline" + "Pw7X9q"
    assert scrub_shapes(f"mysql -h db -u app -p{client_value} appdb") == (
        f"mysql -h db -u app -p{REDACTION_MARKER} appdb"
    )

    assignment = scrub_shapes("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG")
    assert assignment == f"AWS_SECRET_ACCESS_KEY={REDACTION_MARKER}"

    dsn = scrub_shapes(SENTINEL)
    assert "svc_user" in dsn, "the user must stay readable"
    assert "db.internal" in dsn, "the host must stay readable"
    assert "sh4pedSentinelPw" not in dsn
    assert dsn.startswith("mongodb+srv://svc_user:")

    # Both DSN spellings now use the guarded renderer. A single-label census
    # must not silently miss the plain-host variant or lose its readable parts.
    plain_value = "GuardedPlain" + "Synthetic7X9"
    plain = "mongodb" + "://fixture_user:" + plain_value + "@db/test"
    plain_masked, plain_hits = scrub_shapes_with_hits(plain)
    assert plain_masked == "mongodb" + "://fixture_user:" + REDACTION_MARKER + "@db/test"
    assert "dsn-password-plain" in {hit.label for hit in plain_hits}

    # The query rule's mask must also come from its group: the ambiguous-name
    # release lives in the guard, and the mask keeps the name and everything —
    # the next parameter here — around the value.
    hex32 = "abcdef0123456789" + "abcdef0123456789"
    query = scrub_shapes("https://h/v1?key=" + hex32 + "&page=2")
    assert query == f"https://h/v1?key={REDACTION_MARKER}&page=2"


def test_no_entropy_heuristic_is_applied() -> None:
    """A bare high-entropy fragment with no spelling around it is NOT masked.

    Stated as a test because it is a deliberate boundary rather than an
    oversight: an entropy rule on this surface rewrites build ids, content
    hashes and base64 thumbnails the agent must read, and still misses a secret
    whose spelling the table does not know. The documented residual.
    """
    for bare in ("a3f5c1d9e7b24680a3f5c1d9e7b24680a3f5c1d9", "01ARZ3NDEKTSV4RRFFQ69G5FAV"):
        assert scrub_shapes(bare) == bare


# --- the pipe filter: splits, bounds, and no stall ---------------------------


def test_a_shape_split_at_every_offset_is_still_masked() -> None:
    """Every split point, not a sampled one.

    The filter's contract is about what it publishes when a child's writes land
    mid-credential; a test that tried three offsets would pass with a lookbehind
    that happens to be long enough for those three. The change from a
    fixed-window holdback to whole lines makes this the property that could
    regress silently, so it is asserted exhaustively.
    """
    raw = f"MONGO_DSN={SENTINEL}\n".encode()
    for offset in range(len(raw) + 1):
        redactor = builtin._PipeRedactor([])
        published = redactor.feed(raw[:offset]) + redactor.feed(raw[offset:])
        published += redactor.feed(b"", final=True)
        text = published.decode()
        assert "sh4pedSentinelPw" not in text, f"shape leaked when split at {offset}"
        assert REDACTION_MARKER in text, f"shape not masked when split at {offset}"


def test_a_known_value_split_at_every_offset_is_still_masked() -> None:
    """The value half of the same property, kept from the behaviour that was here."""
    secret = "value-sentinel-9f3e1a"
    raw = f"before {secret} after\n".encode()
    for offset in range(len(raw) + 1):
        redactor = builtin._PipeRedactor([secret])
        published = redactor.feed(raw[:offset]) + redactor.feed(raw[offset:])
        published += redactor.feed(b"", final=True)
        assert secret not in published.decode(), f"value leaked when split at {offset}"


def test_a_shape_straddling_the_deferral_boundary_is_masked_and_registered() -> None:
    """A cap-forced cut must not publish the two halves of a credential.

    The release point has always refused to cut through a KNOWN value; the same
    rule was missing for a SHAPE, and the cap is the one release chosen without
    regard to the text around it. A DSN sitting on that boundary came out as an
    unmasked head in one released slice and an unmasked tail in the next —
    neither half carries the spelling the pattern needs — and nothing later can
    repair it, because the live stream is the one surface no pass re-reads.

    Swept rather than sampled: with 4 KiB reads the cap puts a slice boundary
    every 4096 bytes, so the offsets below walk the credential across it. The
    real store is the sink, because the second half of the property is that a
    value the pipe masks is CONTAINED — masked later in a form no rule knows.
    """
    store = VariableStore(cwd=".")
    # The mask removes the whole userinfo, but the value the shape REGISTERS is the
    # password group — so the reuse below spells only that, which is the form no
    # rule in the table has a spelling for.
    password = SENTINEL_FRAGMENT.rsplit(":", 1)[-1]
    for offset in range(4080, 4112):
        body = "." * offset + SENTINEL + "." * 20000
        redactor = builtin._PipeRedactor([], contain=store.register_shape_hits_for_containment)
        raw = body.encode()
        published = [redactor.feed(raw[i : i + 4096]) for i in range(0, len(raw), 4096)]
        published.append(redactor.feed(b"", final=True))
        text = b"".join(published).decode()
        assert SENTINEL_FRAGMENT not in text, f"the password was published, cut at {offset}"
        assert REDACTION_MARKER in text, f"the shape was not masked, cut at {offset}"
    assert store.redact(f"prefix {password} suffix") == (
        f"prefix {REDACTION_MARKER} suffix"
    ), "the value the pipe masked was not registered for containment"


def test_no_chunk_boundary_publishes_what_one_pass_would_mask() -> None:
    """The invariant the boundary fix exists for, stated as the property itself.

    Whatever the filter publishes, concatenated, must be what a single pass over
    the same bytes produces. That is stronger than "the password is absent": it
    also fails if a fix buys the mask by dropping, duplicating or reordering
    output, which is the way this class of change usually goes wrong.

    The filler is a character a DSN spelling follows: a WORD character runs into
    the scheme and defeats the pattern's leading ``\\b``, so the table matches
    neither release and the property is vacuous there. That spelling's own
    behaviour — a slice boundary CREATING the boundary word the one-piece text
    lacks, so the streamed pass masks MORE than the single pass — is pre-existing,
    identical before and after this change, and in the safe direction; it is not
    this fix's to move.
    """
    for offset in (4090, 4094, 4095, 4096, 4097, 8190, 8191, 8192):
        body = "." * offset + SENTINEL + "." * 20000
        expected = scrub_secrets(body)
        raw = body.encode()
        for chunk in (4096, 8192, 8193):
            redactor = builtin._PipeRedactor([])
            published = [redactor.feed(raw[i : i + chunk]) for i in range(0, len(raw), chunk)]
            published.append(redactor.feed(b"", final=True))
            assert b"".join(published).decode() == expected, (
                f"streamed output diverged from the one-piece pass at offset {offset}, "
                f"chunk {chunk}"
            )

    # Tiny prime-sized chunks (7 bytes): exercise every mod-7 slice alignment
    # across BOTH sentinel ingestion AND the ``_PIPE_DEFERRAL_LIMIT`` (8 KiB)
    # cap-forced flush window where ``_PipeRedactor._cut_outside`` chooses cut
    # positions across the sentinel (55/55 interior cuts), plus one pure-7-byte
    # pass through ``_PIPE_DEFERRAL_LIMIT`` without paying 8 x 20 KiB of
    # redundant steady-state 7-byte flushes over trailing dots.
    sentinel_len = len(SENTINEL.encode())
    defer = builtin._PIPE_DEFERRAL_LIMIT
    for offset in (4090, 4091, 4092, 4093, 4094, 4095, 4096, 8190, 8191, 8192):
        body = "." * offset + SENTINEL + "." * 9000
        expected = scrub_secrets(body)
        raw = body.encode()
        ingest_start = max(0, ((offset - 21) // 7) * 7)
        ingest_end = min(len(raw), offset + sentinel_len + 21)
        flush_start = max(ingest_end, ((offset + defer - 21) // 7) * 7)
        flush_end = min(len(raw), offset + defer + sentinel_len + 21)
        redactor = builtin._PipeRedactor([])
        published: list[bytes] = []
        for seg_start, seg_end, step in (
            (0, ingest_start, 4096),
            (ingest_start, ingest_end, 7),
            (ingest_end, flush_start, 4096),
            (flush_start, flush_end, 7),
            (flush_end, len(raw), 4096),
        ):
            for i in range(seg_start, seg_end, step):
                published.append(redactor.feed(raw[i : min(i + step, seg_end)]))
        published.append(redactor.feed(b"", final=True))
        assert b"".join(published).decode() == expected, (
            f"streamed output diverged from the one-piece pass at offset {offset}, "
            "chunk 7 (sentinel + deferral-flush windows)"
        )

    pure_body = "." * 4095 + SENTINEL + "." * 9000
    pure_raw = pure_body.encode()
    pure_redactor = builtin._PipeRedactor([])
    pure_published = [pure_redactor.feed(pure_raw[i : i + 7]) for i in range(0, len(pure_raw), 7)]
    pure_published.append(pure_redactor.feed(b"", final=True))
    assert b"".join(pure_published).decode() == scrub_secrets(
        pure_body
    ), "streamed output diverged from the one-piece pass at offset 4095, chunk 7"


def test_the_boundary_hold_is_bounded_and_still_streams() -> None:
    """The fix holds bytes back, so the hold is asserted rather than implied.

    Moving a cut out of a shape means publishing less per read, and the whole
    reason the cap exists is that the held buffer must not be a function of what
    the child prints. Both halves are asserted on the STRUCTURE (a peak and a
    bound), never on a wall clock — see AGENTS.md, "Calibrate ceilings from CI".
    The peak assertion is what keeps this test honest: it fails if the hold stops
    being exercised, which is how the bound would go stale without anyone
    noticing.

    The credential assertion comes FIRST, and deliberately: on the pre-fix source
    this row has to fail for the reason it exists — the value being published —
    and not because ``_PIPE_HOLD_LIMIT`` does not exist there. A test whose only
    pre-fix failure is a missing symbol pins the seam rather than the property.
    """
    line = "." * 4095 + SENTINEL + "." * (4 * 1024 * 1024)
    redactor = builtin._PipeRedactor([])
    peak = 0
    published = 0
    chunks: list[bytes] = []
    for start in range(0, len(line), 4096):
        chunk = redactor.feed(line[start : start + 4096].encode())
        chunks.append(chunk)
        published += len(chunk)
        peak = max(peak, len(redactor.pending))
    tail = redactor.feed(b"", final=True)
    chunks.append(tail)
    published += len(tail)
    assert (
        SENTINEL_FRAGMENT not in b"".join(chunks).decode()
    ), "the credential straddling the boundary was published"
    assert peak <= builtin._PIPE_HOLD_LIMIT, "the hold must not grow with the child's output"
    assert peak > builtin._PIPE_DEFERRAL_LIMIT, "the boundary hold was never exercised"
    assert redactor.pending == ""
    assert published >= len(line) - builtin._PIPE_HOLD_LIMIT, "the line must still stream"


def test_the_hold_is_the_max_of_two_rules_and_stays_bounded() -> None:
    """``_PIPE_HOLD_LIMIT`` bounds the SHAPE rule, not the filter's whole hold.

    The older KNOWN-value rule holds whatever a registered value needs, because a
    registered value is a credential the session was told about and publishing it
    in two halves is the leak that rule exists to prevent. So the filter's total
    hold is ``max(_PIPE_HOLD_LIMIT, hold + widest spelling)`` — a bound over what
    the SESSION knows, never over what the child prints, which is the property the
    cap is for. Asserted with a NON-EMPTY secret on purpose: an empty one
    exercises only the first term, which is how this limit came to be documented
    as the whole bound in the first place.

    **The second term is the SPELLING window, and it is 4x the value at the top
    of its range** (round-1 review, F1/F4): the value rule no longer holds the
    value's own bytes, it holds :func:`~local_operator.redaction_shapes.\
    stream_hold_window` — the widest spelling, capped at ``_STREAM_HOLD_LIMIT`` —
    plus the spelling the cut is being moved off. So the bound asserted here is
    ``max(limit, window + widest spelling)``, which is a bound on what the SESSION
    knows and is what makes the line-terminator leak unrepresentable rather than
    merely unobserved. The old ``size + _PIPE_DEFERRAL_LIMIT`` shape is kept for
    the sizes where the window is the value (a value whose widest spelling is the
    escaped form is 4x, so the two agree only while the widest spelling IS the
    value — below the floor that is no longer automatic either: see
    ``_below_floor_forms``).

    ``getattr`` because this row is a guard on the filter as a whole rather than a
    discriminator for this change: the SHAPE rule it measures predates it, so it
    must not fail on a source where the value-window symbols do not exist.
    """
    limit = getattr(builtin, "_PIPE_HOLD_LIMIT", builtin._PIPE_DEFERRAL_LIMIT)
    window = getattr(redaction_shapes, "stream_hold_window", None)
    worst = 0
    for size, read in ((1_000, 4096), (5_000, 4096), (24_576, 65536), (30_000, 65536)):
        secret = ("q7Xk2m" * (size // 6 + 1))[:size]
        line = "." * 100_000 + secret + "." * 100_000
        raw = line.encode()
        redactor = builtin._PipeRedactor([secret])
        published: list[bytes] = []
        peak = 0
        for start in range(0, len(raw), read):
            published.append(redactor.feed(raw[start : start + read]))
            peak = max(peak, len(redactor.pending))
        published.append(redactor.feed(b"", final=True))
        assert (
            secret not in b"".join(published).decode()
        ), f"a registered value of {size} B was published at {read} B reads"
        if window is None:  # a pre-window source: the old, smaller bound
            ceiling = max(limit, size + builtin._PIPE_DEFERRAL_LIMIT)
        else:
            ceiling = max(
                limit, window([secret]) + redaction_shapes.longest_redaction_form([secret])
            )
        assert peak <= ceiling, f"holding a {size} B value at {read} B reads took {peak} B"
        worst = max(worst, peak)
    assert (
        worst > limit
    ), "the second term must actually bind at some size, or this test measures the first one twice"


def test_a_line_with_no_terminator_is_released_and_stays_bounded() -> None:
    """A 10 MB single line neither stalls nor grows the held buffer.

    Asserted on the BOUND rather than the wall clock: the filter's memory must
    not be a function of what the child prints, and a timing assertion here
    would be a laptop-calibrated ceiling on a shared runner (see AGENTS.md,
    "Calibrate ceilings from CI"). The structural assertion is the one that
    holds anywhere: nothing is retained past the cap, and the bytes still come
    out.
    """
    line = ("x" * 1024) + f"MONGO_DSN={SENTINEL} " + ("y" * (10 * 1024 * 1024))
    redactor = builtin._PipeRedactor([])
    published = 0
    limit = builtin._PIPE_DEFERRAL_LIMIT
    for start in range(0, len(line), 64 * 1024):
        chunk = line[start : start + 64 * 1024]
        published += len(redactor.feed(chunk.encode()))
        assert (
            len(redactor.pending) <= limit + 4096
        ), "the undecided buffer must not grow with the child's output"
    published += len(redactor.feed(b"", final=True))
    assert redactor.pending == ""
    assert published >= len(line) - 4 * limit, "the line must actually be published"


def test_the_pipe_holds_a_partial_line_and_releases_it_at_the_terminator() -> None:
    """The documented trade, asserted rather than implied: a partial line waits."""
    redactor = builtin._PipeRedactor([])
    assert redactor.feed(b"partial line") == b""
    assert redactor.feed(b" continues\n") == b"partial line continues\n"


def test_the_pipe_releases_at_a_carriage_return_too() -> None:
    """A progress bar rewrites its line with ``\\r`` and may not emit ``\\n``.

    Without this the live view of a long build's progress would be withheld
    until the command finished, which is the regression the filter's whole-line
    rule could otherwise introduce.
    """
    redactor = builtin._PipeRedactor([])
    assert redactor.feed(b"step 1/3\r") == b"step 1/3\r"


# --- the pipe filter's PEM classifiers: gated, linear, and pinned -------------
#
# `_mask_open_key_block` runs the header, body and END classifiers over EVERY
# 64 KiB read a child produces, and `_pump` calls them ON THE EVENT LOOP. Their
# prefix grammar is the shared `LINE_PREFIX`, which is ambiguous by construction:
# a unit's `\d+` may end in the middle of a digit run, so a line of numeric
# columns has 2**k live partitions and `re`, which does not memoise, walks every
# one of them before concluding that the line is not PEM. Every figure below
# NAMES ITS POPULATION, because they differ by two orders of magnitude between
# populations and an unqualified number is how the first version of this comment
# came to understate the residual by ~300x (round 1's R1-2):
#
# * base (`origin/main`), ONE 65-character `%8d` row of FOUR-digit values: the
#   header search does not return in 300 s (timed out). The same row of ONE-digit
#   values: 1.357 s in that search, 1.828 s in the body match.
# * head, the four-digit row: 3.9 s / 6.7 s. The whitespace rewrite of the prefix
#   fragment (`redaction_shapes.LINE_PREFIX`) is what buys that difference, and
#   reverting it puts both paths back over 150 s.
# * head, the body classifier INSIDE AN OPEN BLOCK: 12.5 s for ONE rejected
#   digit-dense line, 26.1 s for two — charged PER LINE OF THE RELEASED BUFFER
#   and not per line of the block, because closing the state is what releases the
#   rest of the read and the loop goes on classifying after it closes.
#
# Say precisely what the evidence is, because the frame and the frequency are
# different claims. The frame is real: `~/.local-operator/logs/runtime-stall-
# 85845.log` carries `_mask_open_key_block` -> `_feed_scrubbed` -> `feed` ->
# `_pump` for a session that wedged with its transcript unchanged, burning 97%
# of a core for 45 s. The instance is ONE: of the 31 bound dumps written on this
# fleet that night, this routine appears in one, three more carry other
# `local_operator` frames, 22 are the runtime's ordinary loops parked in stdlib
# and five carry no `local_operator` frame at all. So this is a located spin,
# NOT the freeze class of that night; the volume belongs to the liveness axis
# (#1408/#1419).
#
# Nor is size what makes it burn: the `wait` it froze in was blocked over a
# launch payload of 8-10 KB, and one numeric row inside a 10 KB payload costs
# 56 s of CPU on its own, while an unclosed block and a block past the cap cost
# nothing at the same size (measured, all three). The cost is a property of the
# SHAPE of the bytes, which is why these tests are sized in tens of bytes.
#
# THE FIX HAS TWO HALVES. The gates close the ORDINARY read: a read carrying
# neither literal never reaches a classifier, which is what makes ordinary output
# free. They cannot close the rest, and the BODY classifier cannot be gated at all
# — `10000000 10000001` is a line it MATCHES, so no necessary condition rejects it
# cheaply. That half is the LINEAR DECIDERS: `pem_body_line`, `pem_end_line` and
# `pem_header_line_end` in `redaction_shapes` decide the same three languages in
# one pass each, with no backtracking to walk. The arms below hold them to the
# patterns they replace — a sweep over character-kind sequences in BOTH
# directions (a dropped line is a published key, an extra one masks prose), the
# digit predicate against `\d` over the whole code space, and the cost of the
# ungated path itself, which no gate-based arm could see (round 1's R1-1).
#
# THE THIRD HALF, and it was reachable through the PIPE rather than beside it: the
# shape TABLE's `-open` rule embeds the same ambiguous fragment, and
# `_PipeRedactor._release_point` runs that rule through `_shape_safe_spans` on any
# read past the deferral cap — the fatal class by another door (QA round 2, Q3 on
# #1427). It is also the road the scrub takes on the bytes that release hands it,
# so the walk was measured on both: past a 60 s cap for a 9,152-byte read and past
# a 60 s cap for a THREE-row one, because nothing on that path is gated by a
# classifier — an anchored `private_key` spelling puts the header where the
# line-anchored block loop cannot see it, and the rule's own walk is 2**(digits-1)
# partitions per digit run of a dense line. What closes it is the SPELLING the rule
# uses: `_PEM_DIGIT_MAX_PREFIX` requires each digit run to be maximal, which is the
# same language (a split inside a contiguous run always has an equivalent one-unit
# parse) and takes the walk from past 60 s to tens of milliseconds. The arms below
# hold it: the fragment sweep and the rule-level differential in BOTH directions,
# the rule's own answer and cost on the dense population, and masking parity
# through the real pipe filter at four chunk policies. The rewrite arm below is
# there because that path is where the whitespace rewrite is still the thing
# keeping the cost at tens of milliseconds.

#: The character KINDS these three languages are functions of. A sequence of kinds
#: stands for every string built from the same kinds, which is what lets a bounded
#: sweep below stand for an unbounded one. `\u0661` is an Arabic-Indic digit: `\d`
#: takes it and `[0-9]` does not, so its presence here is what catches a machine
#: that read the fragment's digit class as ASCII. `\r` is here for the same reason in
#: the other direction, and it is the kind this sweep was MISSING: the armour tail is
#: `[ \t]*(?=\r|\n|$)` and a `\r` is what tells a decider modelling the tail as `$`
#: apart from the pattern (the merged-tree disagreement with #1445) — without this kind
#: and the CR fixtures below, this arm passed under exactly the disagreement it exists
#: to catch.
_DECIDER_KINDS = ("1", "\u0661", " ", "[", "]", "\u2502", ".", "-", "a", ",", "\r")
#: The terminators an armour line is actually written with, for the fixture loop below:
#: LF, CRLF and a bare CR used as the line end, plus the whitespace an editor or a wiki
#: leaves between the last dash and the terminator.
_DECIDER_TERMINATORS = ("\n", "\r\n", "\r")
_DECIDER_TAIL_WHITESPACE = ("", "  ", "\t")
#: Tokens for the must-not-reject direction: eight characters is the body floor,
#: and the shorter ones are what the short-line arm is for.
_DECIDER_TOKENS = ("MIIEowIB", "MIIEowIB,", "MIIEowIB  ", "M")


class _CountingDecider:
    """A decider stand-in that records the CALL rather than the time.

    `_PipeRedactor` reads the decider off the module at call time, so this is how
    far "the classifier was not reached" can be asserted as a FACT: the call count
    is zero or it is not, whatever the runner's load.
    """

    def __init__(self, decider: Callable[[str], object]) -> None:
        self._decider = decider
        self.calls = 0

    def __call__(self, text: str) -> Any:
        self.calls += 1
        return self._decider(text)


#: The dash run of a PEM banner, and a builder for the banner itself. The banner is
#: ASSEMBLED rather than written down because the literal is the shape this file's own
#: subject matter treats as a credential: tooling on the way in that redacts it would
#: leave a broken line and a test that still passes while asserting nothing.
#: `_PEM_SPELLINGS` and `_PEM_BODY` are the file's existing spellings and body, reused
#: so a spelling a future round adds is covered here too.
_DASHES = "-" * 5


def _banner(spelling: str, kind: str = "BEGIN") -> str:
    """A PEM banner line, without the literal appearing in this file."""
    return f"{_DASHES}{kind} {spelling}{_DASHES}\n"


def _numeric_rows(rows: int, columns: int = 3, start: int = 0) -> str:
    """A numeric table row of `%8d`-padded columns: the shape that burns.

    `start=0` so the fields are one or two digits wide unless a caller asks for
    more, and that is not cosmetic: the partitions of a digit run are what the
    engine walks, so a wider field multiplies a row's cost and turns a regression
    from a slow test into a hang — which is a worse test than a fast one. The
    deciders are linear, so a size that a released path could not finish is now
    the cheapest way to show that nothing walks the partitions.
    """
    return "".join(
        "".join(f"{start + row * columns + column:8d}" for column in range(columns)) + "\n"
        for row in range(rows)
    )


def _decider_forms(sequence: str) -> tuple[str, ...]:
    """The shapes one kind sequence is asked about, in BOTH directions.

    A bare sequence is the must-not-accept direction (the pattern rejects it, so
    the decider has to as well, or prose gets masked). Each token form is the
    must-not-reject direction: the pattern takes it, and a decider that drops it
    publishes a key. The newline forms put the short-line arm's lookahead in play.
    """
    forms = [sequence]
    for token in _DECIDER_TOKENS:
        forms.append(sequence + token)
        forms.append(f"{sequence}{token}\n")
        forms.append(f"{sequence}{token}\n{_PEM_BODY}\n")
    return tuple(forms)


def _decider_fixtures() -> list[str]:
    """The shapes a caller actually sees, both directions, every spelling.

    Assembled from the file's own constants so a spelling a future round adds is
    covered here too, and including the two shapes that a per-line reading of the
    body pattern gets wrong: a banner line is NOT a body line, and a numeric table
    row after one is not the line the match is anchored to.
    """
    fixtures = []
    prefixes = ("", "12|", "12:", "[12]", "\u2502 12 \u2502", "\t", "12| 34|")
    for spelling in _PEM_SPELLINGS:
        header = _banner(spelling)
        for prefix in prefixes:
            fixtures.append(prefix + _PEM_BODY)
            fixtures.append(f"{prefix}{_PEM_BODY}\n{prefix}{_PEM_BODY}\n")
            fixtures.append(prefix + "10000000 10000001")
            fixtures.append(prefix + "[112345678")
            fixtures.append(f"{_numeric_rows(1)}")
            fixtures.append(f"{prefix}{_PEM_BODY}\n{prefix}")
        fixtures.append(header.rstrip())
        fixtures.append("the key at ./id_rsa:" + header.rstrip())
        fixtures.append(header + _PEM_BODY + "\n")
        fixtures.append(header + _PEM_BODY + "\n" + _banner(spelling, "END"))
        fixtures.append(header + _numeric_rows(2))
        fixtures.append("the key at ./id_rsa:" + header.rstrip() + "\n" + _numeric_rows(2))
        # THE ARMOUR SPELLINGS, in every terminator x tail-whitespace combination: a
        # CRLF file, a bare-CR one and a wiki/editor's trailing spaces all carry a line
        # end the `$`-only model of the tail cannot see (the disagreement with #1445),
        # and `_banner()` emits LF, so nothing above reaches them.
        armour = header.rstrip("\n")
        for terminator in _DECIDER_TERMINATORS:
            for whitespace in _DECIDER_TAIL_WHITESPACE:
                line = f"{armour}{whitespace}{terminator}"
                fixtures.append(line)
                fixtures.append(f"{line}{_PEM_BODY}{terminator}")
                fixtures.append(f"{line}{_PEM_BODY}{terminator}{_PEM_BODY}{terminator}")
                fixtures.append(f"12|{line}{_PEM_BODY}{terminator}")
    return fixtures


def _assert_deciders_agree(text: str) -> None:
    """One input, all three deciders against all three patterns."""
    body = redaction_shapes.PEM_BODY_LINE_RE.match(text) is not None
    assert redaction_shapes.pem_body_line(text) == body, f"body decider differs on {text!r}"
    end = redaction_shapes.PEM_END_LINE_RE.match(text) is not None
    assert redaction_shapes.pem_end_line(text) == end, f"END decider differs on {text!r}"
    match = redaction_shapes.PEM_HEADER_LINE_RE.search(text)
    want = None if match is None else match.end()
    assert redaction_shapes.pem_header_line_end(text) == want, f"header decider differs on {text!r}"


def test_the_linear_deciders_agree_with_the_patterns_they_replace() -> None:
    """The equivalence obligation: the patterns stay the DEFINITION, and the
    deciders are only a cheaper way to decide them.

    This is the arm that carries the risk of that trade, so it sweeps rather than
    spot-checks: every character-KIND sequence up to length three, in both
    directions, plus the shapes a caller actually sees. A sequence of kinds stands
    for every string built from those kinds, which is why a bounded sweep is the
    right shape here — and why the failure it guards against (a dropped line is a
    published key) is worth the few thousand comparisons it costs.
    """
    for length in range(4):
        for combo in itertools.product(_DECIDER_KINDS, repeat=length):
            for text in _decider_forms("".join(combo)):
                _assert_deciders_agree(text)
    for text in _decider_fixtures():
        _assert_deciders_agree(text)


# --- the armour tail: one definition, two readers (the pattern and the decider) ----
#
# `pem_header_line_end` decides the same question `PEM_HEADER_LINE_RE` asks, and the two
# drifted apart exactly once: #1445 widened the pattern's tail to `_PEM_ARMOUR_TAIL`
# (`[ \t]*(?=\r|\n|$)`, so CRLF, bare-CR and trailing-whitespace armour lines match),
# while this branch's decider still modelled the tail as `$` alone — and the pipe then
# published the whole body of such a block (measured through the real filter with the
# `$`-only decider: 3 of 3 body lines out, no marker). The arms below hold the two
# together structurally (the decider reads the tail's own halves) and behaviourally (a
# spelling differential, plus the pipe's own consequence).
_ARMOUR_TERMINATORS = ("\n", "\r\n", "\r", "")
_ARMOUR_TAIL_WHITESPACE = ("", " ", "\t", "  ", " \t")


def _armour_texts() -> list[str]:
    """Every armour spelling a real file, wiki or Windows editor produces."""
    out: list[str] = []
    prefixes = ("", "1\t", "12: ", "[12] ", "\u2502 12 \u2502 ", "1.", "  7) ")
    spellings = ("PRIVATE KEY", "RSA PRIVATE KEY", "OPENSSH PRIVATE KEY", "EC PRIVATE KEY")
    bodies = ("", _PEM_BODY, "MIIEow", "  1000    1008")
    for terminator, whitespace, prefix, spelling, body in itertools.product(
        _ARMOUR_TERMINATORS, _ARMOUR_TAIL_WHITESPACE, prefixes, spellings, bodies
    ):
        out.append(f"{prefix}{_DASHES}BEGIN {spelling}{_DASHES}{whitespace}{terminator}{body}")
    return out


def test_the_header_deciders_tail_is_the_patterns_tail() -> None:
    """The STRUCTURAL half: the decider derives its tail from the pattern's own text.

    A documentary obligation ("keep the decider's tail in step with the pattern's") is
    what failed on the merge with #1445, so the link is made of constants instead: the
    pattern embeds `_PEM_ARMOUR_TAIL`, and the decider's two halves are checked HERE to
    compose exactly that string. Editing either half without the other reddens this arm;
    editing both leaves the pattern and the decider still agreeing by construction, which
    is the property that matters.
    """
    terminated = "|".join(list(redaction_shapes._PEM_ARMOUR_TAIL_TERMINATOR_TEXT) + ["$"])
    assert redaction_shapes._PEM_ARMOUR_TAIL == (
        "[" + redaction_shapes._PEM_ARMOUR_TAIL_RUN_TEXT + "]*(?=" + terminated + ")"
    ), "the armour tail and the two halves the decider reads have drifted apart"
    assert (
        redaction_shapes._PEM_ARMOUR_TAIL in redaction_shapes.PEM_HEADER_LINE_RE.pattern
    ), "the header pattern no longer embeds the shared armour tail"
    # And the halves the DECIDER scans are the characters that text denotes, so the
    # decider's model of the tail cannot describe a different line end than the pattern's.
    assert redaction_shapes._PEM_ARMOUR_TAIL_RUN == " \t"
    assert redaction_shapes._PEM_ARMOUR_TAIL_TERMINATORS == "\r\n"


def test_the_header_decider_agrees_with_the_pattern_on_every_armour_spelling() -> None:
    """The BEHAVIOURAL half, over the spellings the tail exists for, plus its sensitivity.

    The decider is the pattern's answer in linear time, so the two must agree on `end()`
    (not merely on yes/no) for every spelling: LF, CRLF, a bare CR used as the terminator,
    trailing space or TAB, and every numbered/bracketed/boxed prefix in front of them.
    The controls are the other direction — ordinary prose, a bare banner, a CERTIFICATE
    line, a header with no terminator and one followed by extra text — which must stay
    UNMATCHED by both, since the pipe opens its block state on this answer.

    The last block is the sensitivity: a `$`-only tail — what the pattern carried before
    #1445 and what a decider modelling it by hand would still carry — does NOT match a
    CRLF armour line, so the sweep is shown to be able to see the widening it pins rather
    than agreeing with itself.
    """
    pattern = redaction_shapes.PEM_HEADER_LINE_RE
    texts = _armour_texts()
    assert len(texts) > 500
    for text in texts:
        match = pattern.search(text)
        want = None if match is None else match.end()
        assert redaction_shapes.pem_header_line_end(text) == want, repr(text)

    for control in (
        "[redacted] CERTIFICATE-----",
        "prose BEGIN PRIVATE KEY here",
        "12| done",
        "",
        "[redacted] PRIVATE KEY---",
        "[redacted] PRIVATE KEY-----.\n",
        "[redacted] PRIVATE KEY----- extra\n",
    ):
        assert redaction_shapes.pem_header_line_end(control) is None, repr(control)
        assert pattern.search(control) is None, repr(control)

    crlf = f"{_DASHES}BEGIN PRIVATE KEY{_DASHES}\r\n{_PEM_BODY}\r\n"
    dollar_only = re.compile(pattern.pattern.replace(redaction_shapes._PEM_ARMOUR_TAIL, r"$"))
    assert dollar_only.search(crlf) is None, "the `$`-only tail already matches a CRLF armour line"
    assert pattern.search(crlf) is not None, "the shipped pattern lost the CRLF spelling"


def test_the_pipe_masks_a_crlf_armour_blocks_body() -> None:
    """The arm that catches the disagreement where it HURTS: the CONSEQUENCE, through the pipe.

    `pem_header_line_end` is what opens the pipe's block state, so a decider that answers
    `None` for a CRLF or trailing-whitespace armour line is not a cosmetic disagreement —
    for an unterminated (or cap-forced) block the pipe's own line loop is the ONLY layer
    that can hide the body, and it never engages. Measured through the real filter with the
    `$`-only decider (the previous head of this branch, and what a merger resolving the
    tail in one place leaves behind): 3 of 3 body lines published and no marker, for both
    spellings; measured with the shared tail: 0 of 3, one marker, for every terminator.
    """
    cases = {
        "lf": f"{_DASHES}BEGIN PRIVATE KEY{_DASHES}\n{_PEM_BODY}\n{_PEM_BODY}\n{_PEM_BODY}\n",
        "crlf": f"{_DASHES}BEGIN PRIVATE KEY{_DASHES}\r\n{_PEM_BODY}\r\n"
        f"{_PEM_BODY}\r\n{_PEM_BODY}\r\n",
        "bare_cr": f"{_DASHES}BEGIN PRIVATE KEY{_DASHES}\r{_PEM_BODY}\r{_PEM_BODY}\r",
        "trailing_ws": f"{_DASHES}BEGIN PRIVATE KEY{_DASHES}  \n{_PEM_BODY}\n"
        f"{_PEM_BODY}\n{_PEM_BODY}\n",
    }
    for name, text in cases.items():
        settled = _pipe_settled(('"private_key": "' + text).encode(), 4096)
        assert _PEM_BODY not in settled, f"the {name} armour block published its body"
        assert REDACTION_MARKER in settled, f"the {name} armour block was not masked"
        # AND THE FILTER DID NOT FAULT. `feed` fails closed by DRAINING, so an
        # exception inside the mask is invisible in this output except as one marker
        # line — which is exactly how a merge that swapped the header search for the
        # decider and left `begin.end()` behind (an `int` has no `.end()`) passed the
        # first two assertions while every one of these payloads was withheld. The
        # withheld text is the only signal, so it is asserted here.
        assert builtin._WITHHELD_LIVE_OUTPUT not in settled, f"the pipe faulted on the {name} block"


# --- the `-open` rule's digit-maximal spelling -------------------------------
#
# `gcp-service-account-value-open` is the table's ONE rule that runs the prefix
# fragment over text nobody shaped, and the fragment's digit-run ambiguity is what
# made it exponential (Q3 on #1427). Its body therefore uses
# `_PEM_DIGIT_MAX_PREFIX` / `_PEM_DIGIT_MAX_LINE_CONTENT` — the same fragments with
# every digit run required to be maximal — which is a SECOND SPELLING of a language
# that was already written once, so it carries the same obligation the deciders do:
# a divergence in either direction is a released mask (over-accepting) or a
# published body line (rejecting). The arms below enumerate both directions, and
# they are pinned against the RELEASED spelling rather than against hand-written
# expectations.

#: Kinds for the fragment sweep: the fragment's own alphabet, BOTH digit predicates
#: (`\d` takes `\u0661` and `[0-9]` does not — the fault the whole-code-space arm
#: above guards), the separators with a longer spelling (`->`, `.]`), and the box
#: glyph. A sequence of kinds stands for every string built from those kinds, which
#: is what lets a bounded sweep stand for the digit runs a wider one would cover.
_OPEN_RULE_KINDS = ("1", "\u0661", " ", "[", "]", "\u2502", ".", "-", "M", ",", "|", ":")

#: The rule under test, by label — never by position, since the table's order is
#: load-bearing for the guards and a reorder must not repoint these arms.
_OPEN_RULE_LABEL = "gcp-service-account-value-open"


def _open_rule_shape() -> Any:
    return next(
        shape for shape in redaction_shapes.CREDENTIAL_SHAPES if shape.label == _OPEN_RULE_LABEL
    )


#: `origin/main`'s LINE_PREFIX, as a LITERAL — the released fragment's own text, not this
#: module's.
#:
#: WHY NOT THE MODULE'S FRAGMENT (agent review R3-4). This branch re-spells the
#: whitespace around a unit's separator — the trailing `[ \t]*` moved inside the optional
#: group, which is the same language and one whitespace consumer per unit instead of two
#: — so `redaction_shapes.LINE_PREFIX` is "the fragment as it stands ON THIS BRANCH". A
#: reference built from it is the branch's earlier spelling: a language change that the
#: whitespace rewrite itself introduced would be invisible to every differential that
#: used it, which is exactly the gap R3-4 measured. With the released text written out
#: here, `_released_open_rule_pattern` means what it says, and
#: `test_the_branchs_fragment_speaks_the_released_language` holds the branch's own
#: spelling to it so the two references cannot drift apart silently either.
_RELEASED_LINE_PREFIX = (
    "[ \\t]*(?:(?:\\[?\\d+\\]?[ \\t]*(?:[.)\\]]|\\.\\]|->|[|:>-])?[ \\t]*"
    "|\\u2502[ \\t]*\\d+[ \\t]*\\u2502[ \\t]*)+)?"
)
#: The released body-line fragment: the released floor spelled as the literals the released
#: module holds (`{8,}` and `{1,7}`), NOT through `redaction_shapes.PEM_BODY_FLOOR` — this
#: text is a recording of the other revision, so it reads the other revision's numbers.
_RELEASED_PEM_LINE_CONTENT = (
    r"[A-Za-z0-9+/=]{8,},?[ \t]*"
    r"|[A-Za-z0-9+/=]{1,7},?[ \t]*(?="
    + redaction_shapes.LINE_SEP
    + _RELEASED_LINE_PREFIX
    + r"[A-Za-z0-9+/=]{8,})"
)


def _released_open_rule_pattern() -> re.Pattern[str]:
    """`origin/main`'s `-open` rule, built from the RELEASED fragments as LITERALS.

    The reference the differential arms compare against, and the point of it is that it
    is INDEPENDENT of what the shipped rule says: it is written out from the released
    text (see `_RELEASED_LINE_PREFIX` for why a literal, R3-4), and
    `_open_rule_source_is_the_shared_spelling` is the drift pin that holds the shipped
    source to the BRANCH's fragments plus exactly the digit-maximal substitution — so an
    unrelated edit to the rule (its header tail, its anchor, its lookahead) reddens there
    instead of quietly redefining what this differential compares.
    """
    return re.compile(
        r'(?i)("?private[_-]?key"?\s*:\s*")'
        r"(-{1,4}[\x27\x22]?-{1,4}BE" + "GIN [A-Z0-9 ]*PRIV" + r"ATE KEY-{1,4}[\x27\x22]?-{1,4}"
        r"(?:"
        r"(?:\\r\\n|\\n|\r\n|\n|\r)"
        r"(?:" + _RELEASED_LINE_PREFIX + r"(?:" + _RELEASED_PEM_LINE_CONTENT + r")[ \t]*)+"
        r"(?=" + redaction_shapes.LINE_SEP + r"|[\x27\x22]|$)"
        r")*)"
    )


def _shared_fragment_open_rule_pattern() -> re.Pattern[str]:
    """The same rule built from the SHARED pieces — the branch's fragments, not released.

    This is what the drift pin compares the shipped source against, because the pin's
    question is "is the shipped source the branch's spelling plus the digit-maximal
    substitution", and answering it with the released literal would fold two questions
    ("did the substitution happen" and "did the fragment change") into one red.
    """
    return re.compile(
        r'(?i)("?private[_-]?key"?\s*:\s*")'
        r"(-{1,4}[\x27\x22]?-{1,4}BE" + "GIN [A-Z0-9 ]*PRIV" + r"ATE KEY-{1,4}[\x27\x22]?-{1,4}"
        r"(?:"
        r"(?:\\r\\n|\\n|\r\n|\n|\r)"
        r"(?:"
        + redaction_shapes.LINE_PREFIX
        + r"(?:"
        + redaction_shapes._PEM_LINE_CONTENT
        + r")[ \t]*)+"
        r"(?=" + redaction_shapes.LINE_SEP + r"|[\x27\x22]|$)"
        r")*)"
    )


def _open_rule_source_is_the_shared_spelling() -> bool:
    """The shipped rule, with the substitutions inverted, IS the branch's spelling."""
    source = _open_rule_shape().pattern.pattern
    inverted = source.replace(
        redaction_shapes._PEM_DIGIT_MAX_LINE_CONTENT, redaction_shapes._PEM_LINE_CONTENT
    ).replace(redaction_shapes._PEM_DIGIT_MAX_PREFIX, redaction_shapes.LINE_PREFIX)
    return inverted == _shared_fragment_open_rule_pattern().pattern


#: Bound for the arms that hand a DENSE payload to a rule or through the pipe.
#:
#: They assert costs in MILLISECONDS, and the regression they exist for — the ambiguous
#: fragment back under the shipped rule — does not return at all: measured past a 420 s
#: selection bound with the fix reverted, and each dense arm past 90 s on its own (agent
#: review R3-2). WITHOUT a bound that regression does not redden anything; the suite has
#: no `pytest-timeout`, so it wedges a CI shard until the job cap and the cause is
#: unreadable.
#:
#: It is a CPU bound and not a wall bound, which is the same instrument choice this file's
#: cost arms make (`time.process_time`): this fleet shares ~14 cores with ~25 agent
#: sessions, so a probe gets 4-20% of a core and wall inflates 5-25x — measured here, the
#: differential arm's own 1.1 s of CPU took 18 s of wall during this round. A wall bound
#: tight enough to fire "in seconds" would therefore red an HONEST run on a loaded host,
#: which is the worse failure; the CPU bound cannot. `signal.setitimer(ITIMER_PROF)`
#: decrements only while the process runs (and it does interrupt CPython's regex engine —
#: verified), so the bound means exactly what the arms measure.
#:
#: 15 s is 28x the heaviest honest reading in any bounded arm here (the released rule on
#: the `dense_4col` fixture, 0.54 s of CPU; the shipped rule on every dense payload is
#: under 1 ms) and the regressed walk is unbounded, so no reading sits near it.
_DENSE_WALK_BOUND_SECONDS = 15.0


@contextmanager
def _bounded(seconds: float, what: str) -> Iterator[None]:
    """Fail fast, and NAME the walk, when something that must be linear is not."""
    if not hasattr(signal, "setitimer") or not hasattr(signal, "SIGPROF"):
        yield
        return

    def _fired(signum: int, frame: Any) -> None:
        raise AssertionError(
            f"{what} did not return within {seconds:g}s of CPU: a walk this arm asserts is "
            "linear is not (the BOUND is the arm's — see _DENSE_WALK_BOUND_SECONDS — so "
            "this is a regression in the rule or the pipe, not a slow machine)"
        )

    previous = signal.signal(signal.SIGPROF, _fired)
    signal.setitimer(signal.ITIMER_PROF, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)


def _open_rule_matches(pattern: re.Pattern[str], text: str) -> list[tuple[Any, ...]]:
    """Every match as the MASK and the GUARD read it: span, anchor, and group 2.

    Group 2 is the masked region and the group the guard tests, so a comparison
    over `(start, end, group 1, group 2)` is a comparison over the bytes that reach
    a surface, not over match counts.
    """
    return [
        (match.start(), match.end(), match.group(1), match.group(2))
        for match in pattern.finditer(text)
    ]


def _fragment_witnesses(left: re.Pattern[str], right: re.Pattern[str]) -> list[str]:
    """Strings where the two PREFIX spellings' languages differ, over a bounded sweep.

    Shared by the fragment arms so the sweep a new reference is held to is the same sweep
    the existing one was: a whole-string kind sweep up to length three (a sequence of
    KINDS stands for every string built from those kinds), the digit-run locus at widths
    the kind sweep cannot reach, and the boundary spellings the unit's optional tail
    exists for.
    """
    found: list[str] = []
    strings = ["".join(combo) for combo in itertools.product(_OPEN_RULE_KINDS, repeat=3)]
    for left_run, right_run in itertools.product(range(1, 5), repeat=2):
        for separator in ("", " ", "|", ".", "-", "]", " [", "\t"):
            strings.append("1" * left_run + separator + "1" * right_run)
    strings += [
        "12 34 MIIEowIBAAKCA",
        "12 34",
        "1234",
        "[12]34",
        "12]34",
        "1]2",
        "1.]2",
        "1->2",
        "\u2502 1 \u2502",
        "10000000 10000001",
        "   1000    1008    1016",
    ]
    for text in strings:
        if bool(left.fullmatch(text)) != bool(right.fullmatch(text)):
            found.append(text)
    return found


def test_the_digit_maximal_prefix_spells_the_released_fragment_language() -> None:
    r"""The FREQUENT obligation, swept in both directions and not sampled.

    The rewrite is `\d+` to `\d+(?!\d)` — a unit's digit run may no longer end in
    the middle of a run — and the merging argument for that being the same language
    is that a split inside a contiguous run always has an equivalent one-unit
    parse, because the characters between the two chunks are the unit's own `]`,
    whitespace and separator, all epsilon exactly when the next character is still
    a digit. A restriction on the unit END is the change that DOES drop strings
    (`12 34 MIIEowIBAAKCA` needs the first unit to end immediately before `34`), and
    telling those two apart is what this arm is for.

    BOTH SIDES ARE THIS BRANCH'S SPELLING — that is the right level for this arm, which
    is about the maximalisation rather than about the release, and
    `test_the_branchs_fragment_speaks_the_released_language` is the arm that holds the
    branch's own spelling to `origin/main`'s (R3-4).

    The last block is the arm's own SENSITIVITY check: the same sweep is run against
    a spelling whose digit class is `[0-9]`, which differs from `\d` on the
    Arabic-Indic digit in the alphabet, and a witness must be found. Without it a
    sweep that had silently stopped seeing anything would pass.
    """
    released = re.compile("(?:" + redaction_shapes.LINE_PREFIX + ")")
    maximal = re.compile("(?:" + redaction_shapes._PEM_DIGIT_MAX_PREFIX + ")")

    assert not _fragment_witnesses(
        released, maximal
    ), "the digit-maximal prefix changed the language"
    # SENSITIVITY: an ASCII digit class is a DIFFERENT language on this alphabet,
    # so the sweep above is shown to be able to see a divergence at all.
    ascii_class = re.compile(
        "(?:" + redaction_shapes._PEM_DIGIT_MAX_PREFIX.replace("\\d", "[0-9]") + ")"
    )
    assert _fragment_witnesses(maximal, ascii_class), "the sweep cannot see a language difference"


def test_the_branchs_fragment_speaks_the_released_language() -> None:
    """R3-4's gap, closed IN the file rather than from outside it.

    This branch re-spells the whitespace around a unit's separator: the trailing
    `[ \t]*` moved inside the optional group, one whitespace consumer per unit instead
    of two. Same language — but every reference built from
    `redaction_shapes.LINE_PREFIX` is then the BRANCH's spelling, and before this arm
    nothing in the suite compared the branch's fragment with `origin/main`'s at all:
    the round-4 reviewer had to close that gap with an external 24,309-input run. The
    rule-level differential now compares against the released text as a literal
    (`_released_open_rule_pattern`), and this arm is the other half — the fragment the
    OTHER rules in the table still embed (`PEM_BODY_LINE_RE`, `PEM_HEADER_LINE_RE`,
    `_PEM_RUN`), held to the released fragment directly.

    The sweep is `_fragment_witnesses`, the same one the maximalisation arm uses, and
    the sensitivity check is that dropping the separator allowance from the released
    spelling — a real language change, and the one the whitespace rewrite could have
    made by accident — is found by it.
    """
    branch = re.compile("(?:" + redaction_shapes.LINE_PREFIX + ")")
    released = re.compile("(?:" + _RELEASED_LINE_PREFIX + ")")

    assert not _fragment_witnesses(
        branch, released
    ), "the branch's fragment spelling changed the released language"
    # SENSITIVITY: a released spelling with its separator allowance removed is a
    # DIFFERENT language (`1]2`, `1->2`, `1.]2`), so the sweep is shown to be able to
    # see a whitespace/separator change rather than merely agreeing with itself.
    no_separator = re.compile(
        "(?:" + _RELEASED_LINE_PREFIX.replace(r"[.)\]]|\.\]|->|[|:>-]", "") + ")"
    )
    assert _fragment_witnesses(
        released, no_separator
    ), "the sweep cannot see a separator-allowance change"


def test_the_open_rule_is_its_released_spelling_with_the_digits_maximal() -> None:
    """The drift pin, and the structural half of Q3.

    Two assertions, and the first is the one QA's Q3 asked for: the SHARED
    fragment must not appear in this rule's source at all. A rule that keeps the
    ambiguous fragment anywhere — the body unit, or the short arm's lookahead, which
    carries the same ambiguity and is reached by the same walk — reaches
    `_shape_safe_spans` and the scrubber with a walk that is exponential in the
    digits of a dense line, which is the fatal class by another door.

    The second is that the shipped source IS the BRANCH's spelling with exactly
    those substitutions. That is the pin on the SUBSTITUTION, deliberately and not on
    the release: the differential arms compare against `origin/main`'s own text
    (`_released_open_rule_pattern`, R3-4), so holding this pin to the branch's
    fragments keeps "did the substitution happen" and "did the fragment change" as
    two questions with two reds instead of one.
    """
    source = _open_rule_shape().pattern.pattern

    assert (
        redaction_shapes.LINE_PREFIX not in source
    ), "this rule still walks the ambiguous fragment"
    assert (
        source.count(redaction_shapes._PEM_DIGIT_MAX_PREFIX) == 2
    ), "both the body unit and the short arm's lookahead must use the maximal fragment"
    assert source.count(redaction_shapes._PEM_DIGIT_MAX_LINE_CONTENT) == 1
    assert (
        _shared_fragment_open_rule_pattern().pattern != source
    ), "the shipped rule IS the branch's shared spelling; nothing to compare"
    assert _open_rule_source_is_the_shared_spelling(), (
        "the shipped rule is not the branch's spelling plus the digit-maximal substitution "
        "(an edit to the rule that is not that substitution redefines what the drift pin "
        "and the differential arms compare, so it has to redden here)"
    )


def _open_rule_fixtures() -> dict[str, str]:
    """The shapes this rule exists for, plus the two families that burn.

    The numbered/boxed/indented bodies are the LINE_PREFIX cases the rule is
    written for (and the only ones where it is the deciding rule at all — measured,
    removing it from `_MULTILINE_SHAPES` moves the settled output of these and no
    others), and the `%8d` rows are the digit-dense population Q3 measured.
    """
    banner = _banner(_PEM_SPELLINGS[0]).rstrip("\n")
    anchor = '"private_key": "'
    cases = {
        "body": f"{anchor}{banner}\n{_PEM_BODY}\n{_PEM_BODY}\n",
        "indented": f"{anchor}{banner}\n   {_PEM_BODY}\n   {_PEM_BODY}\n",
        "cat_n": f"{anchor}{banner}\n1\t{_PEM_BODY}\n2\t{_PEM_BODY}\n",
        "boxed": f"{anchor}{banner}\n\u2502 1 \u2502 {_PEM_BODY}\n\u2502 2 \u2502 {_PEM_BODY}\n",
        "short_mid": f"{anchor}{banner}\n3| Qw9z\n4| {_PEM_BODY}\n",
        "short_final": f"{anchor}{banner}\n{_PEM_BODY}\n12| done\n",
        "prose_after": f"{anchor}{banner}\n{_PEM_BODY}\n{_PEM_BODY}\nNOT A KEY, prose\n",
        "header_only": f"{anchor}{banner}\n",
        "escaped": anchor + banner + "\\n" + _PEM_BODY + "\\n" + _PEM_BODY,
        "no_anchor": f"{banner}\n{_PEM_BODY}\n",
        "unquoted": "private" + f"_key: {banner}\n{_PEM_BODY}\n",
        "dense_4col": f"{anchor}{banner}\n{_numeric_rows(1, columns=4, start=1000)}",
        # A read past the deferral CAP, which is the one state where this rule is the
        # only masker in the pipe: the release point normally cuts AT the banner, so
        # the pending piece starts with a header line and the pipe's own block loop
        # masks the body itself (measured: removing this rule from the table moves no
        # other fixture here). The cap cuts at `len - 8192` instead, which lands the
        # anchored spelling MID-piece — where the line-anchored loop cannot see it and
        # this rule is what stands between a numbered body and the model.
        "numbered_capped": f"{anchor}{banner}\n" + f"1\t{_PEM_BODY}\n" * 400,
    }
    return cases


def _open_rule_generated() -> list[str]:
    """A generated sweep of the rule, in the shape a caller actually produces.

    Every string is an anchored spelling and a header followed by ONE generated
    line, which is where the per-line decision lives: the released rule does not
    terminate on the dense members of this family, so a differential over them is
    impossible (recorded, not glossed) and the sweep stays in the region BOTH rules
    decide.
    """
    banner = _banner(_PEM_SPELLINGS[0]).rstrip("\n")
    anchor = '"private_key": "'
    out: list[str] = []
    for length in range(4):
        for combo in itertools.product(_OPEN_RULE_KINDS, repeat=length):
            out.append(f"{anchor}{banner}\n{''.join(combo)}\n")
    for left_run, right_run in itertools.product(range(1, 5), repeat=2):
        for separator in (" ", "|", ".", "-", "]", " ["):
            out.append(f"{anchor}{banner}\n{'1' * left_run}{separator}{'1' * right_run}\n")
    return out


def test_the_open_rule_matches_its_released_spelling_on_every_fixture() -> None:
    """The rule-level differential, in both directions, over fixtures and a sweep.

    The fragment arm above compares the two PREFIX languages; this one compares the
    two RULES, which is the obligation that matters — the body unit, the short arm's
    lookahead and the header tail interact, and a divergence in either direction is
    a released mask or a published body line. The dense members are asserted by SPAN
    instead of differentially, with the reason stated rather than papered over: the
    released rule has no answer to compare against on them (that is the defect), so
    the span it DOES give on the smallest member of the family is the reference, and
    every denser member must give the same one — the empty-body match, anchored
    spelling and header, which is what a `%8d` row leaves by construction.
    """
    shipped = _open_rule_shape().pattern
    released = _released_open_rule_pattern()
    assert (
        released.pattern != shipped.pattern
    ), "the reference IS the shipped rule; the differential compares nothing"
    cases = _open_rule_fixtures()
    for name, text in cases.items():
        with _bounded(_DENSE_WALK_BOUND_SECONDS, f"the rule differential on the {name} fixture"):
            assert _open_rule_matches(released, text) == _open_rule_matches(shipped, text), name
    for text in _open_rule_generated():
        with _bounded(_DENSE_WALK_BOUND_SECONDS, "the rule differential on the generated sweep"):
            assert _open_rule_matches(released, text) == _open_rule_matches(shipped, text), repr(
                text
            )

    banner = _banner(_PEM_SPELLINGS[0]).rstrip("\n")
    anchor = '"private_key": "'
    reference = _open_rule_matches(shipped, cases["dense_4col"])
    assert _open_rule_matches(released, cases["dense_4col"]) == reference, (
        "the released rule disagrees on the member of the family it CAN decide, so the "
        "reference span for the dense payloads is wrong"
    )
    assert reference == [(0, len(anchor) + len(banner), anchor, banner)]
    for text in (
        f"{anchor}{banner}\n{_numeric_rows(1, columns=8, start=1000)}",
        f"{anchor}{banner}\n{_numeric_rows(140, columns=8, start=1000)}",
    ):
        with _bounded(_DENSE_WALK_BOUND_SECONDS, "the shipped rule on a dense payload"):
            assert (
                _open_rule_matches(shipped, text) == reference
            ), "the dense payload moved the rule's span"


def _maximal_only_open_rule_pattern() -> re.Pattern[str]:
    """The PREVIOUS head's spelling: every unit maximal, and no partial final unit.

    It exists so the bracket arm below can show that it is able to see R3-1's class at
    all: a family that the previous spelling no longer diverges on has gone vacuous, and
    an arm over it would pass whatever the shipped rule said.
    """
    maximal_only = (
        r"[ \t]*(?:(?:"
        + redaction_shapes._PEM_PREFIX_UNIT_MAX
        + r"|"
        + redaction_shapes._PEM_PREFIX_BOX_UNIT_MAX
        + r")+)?"
    )
    return re.compile(
        _released_open_rule_pattern().pattern.replace(_RELEASED_LINE_PREFIX, maximal_only)
    )


#: The bracket family agent review R3-1 reproduced, re-derived here independently of the
#: review's own matrix: prefix x run length x tail x template, where the class tail of the
#: body line is reachable ONLY by stopping a digit run at a `[`-introduced unit. The
#: released grammar allows that stop because the unit's `]`, whitespace and separator are
#: all optional exactly when the next character is still a digit; a fully maximal
#: spelling cannot, so it publishes a line the released rule masks.
_OPEN_RULE_BRACKET_PREFIXES = ("", "[", "[1", "1 [", "[12] ", "12] ", "\u2502 12 \u2502 ")
_OPEN_RULE_BRACKET_RUNS = (7, 8, 9, 10, 11, 12)
_OPEN_RULE_BRACKET_TAILS = ("", "M", "MIIEowIBAAKCA", "=", "12", "MIIEowIBAAKCAQEA")


def _open_rule_bracket_family() -> list[str]:
    """The witness class and its neighbours, in the two spellings a caller produces.

    Both templates are ANCHORED (the rule itself needs the `private_key` anchor) and the
    second puts a full body line after the witness, which is the spelling under which the
    short arm's lookahead is what has to see it.
    """
    banner = _banner(_PEM_SPELLINGS[0]).rstrip("\n")
    anchor = '"private_key": "'
    out: list[str] = []
    for prefix, run, tail in itertools.product(
        _OPEN_RULE_BRACKET_PREFIXES, _OPEN_RULE_BRACKET_RUNS, _OPEN_RULE_BRACKET_TAILS
    ):
        line = f"{prefix}{'1' * run}{tail}"
        out.append(f"{anchor}{banner}\n{line}\n")
        out.append(f"{anchor}{banner}\n{line}\n{_PEM_BODY}\n")
    return out


def test_the_open_rule_restores_the_released_rules_bracket_family() -> None:
    """R3-1: the maximal spelling must not mask LESS than the released rule.

    The fragment arms above are both green on the class this arm is about, and that is
    the finding rather than an accident: they compare FRAGMENTS, and a fragment cannot
    see a divergence whose cause is what the fragment's tail is serving. Here the
    question is the RULE's, and the witness is a body line of `[` followed by nine `1`s
    under an anchored header: the released parse is the unit `[1` plus the content
    `11111111` and masks the line; a spelling that requires every digit run to be
    maximal eats all nine digits as the unit's run, has no eight-character content left,
    and PUBLISHES the line (`origin/main` `(0, 54)` against `(0, 43)`, measured).

    Three assertions, and the middle one is what keeps it honest: the family must
    DIVERGE under the previous spelling (else the arm is vacuous), every divergent input
    must be one where the released rule masks MORE (never the other direction, which
    would be a published line rather than a widened mask), and the shipped rule must
    agree with the released one on all of them.
    """
    shipped = _open_rule_shape().pattern
    released = _released_open_rule_pattern()
    previous = _maximal_only_open_rule_pattern()
    family = _open_rule_bracket_family()

    with _bounded(_DENSE_WALK_BOUND_SECONDS, "the bracket family under the released rule"):
        divergences = [
            text
            for text in family
            if _open_rule_matches(previous, text) != _open_rule_matches(released, text)
        ]
    assert divergences, (
        "the family went vacuous: the previous (fully maximal) spelling no longer diverges "
        "from the released rule on it, so this arm could not see R3-1's class at all"
    )
    assert all("[" in text for text in divergences), "the class is bracket-introduced"
    for text in divergences:
        previous_spans = _open_rule_matches(previous, text)
        released_spans = _open_rule_matches(released, text)
        assert (
            not previous_spans or previous_spans[0][1] < released_spans[0][1]
        ), f"a divergent input where the previous spelling masks at least as much: {text!r}"
    assert all(
        _open_rule_matches(shipped, text) == _open_rule_matches(released, text) for text in family
    ), "the shipped rule does not speak the released rule's language on the bracket family"

    # The user-visible half of the same witness: what `scrub_shapes` PUBLISHES. The
    # reviewer's finding was measured through the shape table (the path a tool result
    # takes), where the previous head returned the body line verbatim.
    published_line = "[" + "1" * 9
    witness = '"private_key": "' + _banner(_PEM_SPELLINGS[0]) + published_line + "\n"
    assert _open_rule_matches(released, witness) == _open_rule_matches(shipped, witness)
    assert published_line not in redaction_shapes.scrub_shapes(
        witness
    ), "the bracket witness's body line is published by the shape table"


def _pipe_settled(raw: bytes, chunk: int) -> str:
    """One input through the real pipe filter, at one chunk policy."""
    redactor = builtin._PipeRedactor([])
    pieces = [redactor.feed(raw[offset : offset + chunk]) for offset in range(0, len(raw), chunk)]
    pieces.append(redactor.feed(b"", final=True))
    return b"".join(pieces).decode("utf-8", "replace")


def test_the_open_rules_spelling_does_not_move_a_pipe_byte_at_any_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Masking parity through the real filter, and the arm is shown to discriminate.

    The rule-level differential fixes what the rule MATCHES; this arm fixes what the
    real pipe PAINTS with it — live and settled, at four chunk policies, since the
    release point's partition is what a shape can be split by. And it carries its own
    sensitivity check, because the first version of this corpus did not: measured,
    the round's earlier corpus is masked by the OTHER rules (the assignment rule
    masks the same values), so removing this rule from `_MULTILINE_SHAPES` moved no
    cell and a parity arm over it would have compared the shipped rule with itself.
    The fixtures above are the ones where this rule is the deciding rule, and the
    last block asserts that dropping it moves at least one cell — so the arm cannot
    silently go vacuous again.
    """
    original = redaction_shapes._MULTILINE_SHAPES
    released = _released_open_rule_pattern()
    cases = _open_rule_fixtures()
    policies = (7, 64, 4096, 65536)

    shipped_cells: dict[str, list[str]] = {}
    for name, text in cases.items():
        with _bounded(
            _DENSE_WALK_BOUND_SECONDS, f"the shipped spelling through the pipe on {name}"
        ):
            shipped_cells[name] = [_pipe_settled(text.encode(), c) for c in policies]

    monkeypatch.setattr(
        redaction_shapes,
        "_MULTILINE_SHAPES",
        tuple(
            (
                redaction_shapes.Shape(
                    shape.label, released, shape.replacement, shape.secret_group, shape.guard
                )
                if shape.label == _OPEN_RULE_LABEL
                else shape
            )
            for shape in original
        ),
    )
    for name, text in cases.items():
        with _bounded(
            _DENSE_WALK_BOUND_SECONDS, f"the released spelling through the pipe on {name}"
        ):
            assert [_pipe_settled(text.encode(), c) for c in policies] == shipped_cells[
                name
            ], f"the two spellings paint different bytes for {name}"

    monkeypatch.setattr(
        redaction_shapes,
        "_MULTILINE_SHAPES",
        tuple(shape for shape in original if shape.label != _OPEN_RULE_LABEL),
    )
    with _bounded(_DENSE_WALK_BOUND_SECONDS, "the pipe with the rule dropped, per fixture"):
        moved = [
            name
            for name, text in cases.items()
            if [_pipe_settled(text.encode(), c) for c in policies] != shipped_cells[name]
        ]
    assert moved, "dropping the rule moved nothing, so this arm compares nothing"


def test_the_prefix_machine_reads_digits_the_way_the_pattern_does() -> None:
    """`\\d` is Unicode-decimal and not `[0-9]`, and a machine that read it as
    ASCII would reject a body line the pattern accepts.

    Whole-code-space rather than sampled: `re.findall` gives the pattern's own set
    in one pass and the comprehension gives the predicate's, so this compares two
    sets of every character rather than a list of favourites — the same shape as
    the sweep above, and cheap enough to be one pass of each.
    """
    code_space = "".join(chr(code) for code in range(0x110000))
    assert set(re.findall(r"\d", code_space)) == {char for char in code_space if char.isdecimal()}


def test_the_gates_are_necessary_conditions_of_the_patterns_they_guard() -> None:
    """Nothing else ties a hint list to the pattern it guards (round 1's R1-4).

    A `PEM_HEADER_LINE_RE` that stopped spelling one of `_PEM_HEADER_HINTS` — the
    literals it needs, which the gate tests for with `in` — would silently turn
    the gate into a filter that skips real matches, and no arm would redden. So
    the implication is asserted directly, over candidates that are MUTATIONS of a
    real banner (one deletion or one substitution), which is what a hand check
    does and what a future change would break.
    """
    hints = builtin._PEM_HEADER_HINTS
    candidates = []
    for spelling in _PEM_SPELLINGS:
        for kind in ("BEGIN", "END"):
            line = _banner(spelling, kind).rstrip("\n")
            candidates.append(line)
            for index in range(len(line)):
                candidates.append(line[:index] + line[index + 1 :])
                for letter in ("A", " ", "x"):
                    candidates.append(line[:index] + letter + line[index + 1 :])
            for prefix in ("12|", "the key: ", "  ", "["):
                candidates.append(prefix + line)
    for text in candidates:
        if redaction_shapes.PEM_HEADER_LINE_RE.search(text) is not None:
            missing = [hint for hint in hints if hint not in text]
            assert not missing, f"a header match without {missing}: {text!r}"
        if redaction_shapes.PEM_END_LINE_RE.match(text) is not None:
            assert builtin._PEM_END_HINT in text, f"an END match without the literal: {text!r}"


def test_ordinary_output_reaches_no_pem_classifier_and_is_published_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shape, not the size: numeric table output must reach no scan at all.

    A gate that skipped a scan it should have run would surface here as a masked
    or dropped line, so the bytes are asserted too — a gate may avoid work, never
    change an answer. Nothing is timed: the assertion is the call count.
    """
    spies = {
        name: _CountingDecider(getattr(builtin, name))
        for name in ("_pem_header_line_end", "_pem_body_line", "_pem_end_line")
    }
    for name, spy in spies.items():
        monkeypatch.setattr(builtin, name, spy)
    prose = "".join(
        f"reading {index}: ordinary output, nothing credential shaped\n" for index in range(400)
    )
    raw = (prose + "\n" + _numeric_rows(20)).encode()
    redactor = builtin._PipeRedactor([])
    published = b"".join(
        redactor.feed(raw[start : start + 64 * 1024]) for start in range(0, len(raw), 64 * 1024)
    )
    published += redactor.feed(b"", final=True)
    reached = {name: spy.calls for name, spy in spies.items() if spy.calls}
    assert not reached, f"ordinary output reached a PEM classifier: {reached}"
    assert published == raw, "ordinary output must come out byte for byte"


def test_a_numeric_row_does_not_cost_more_than_the_line_it_replaces() -> None:
    """The GATED path's linearity, and what this arm does NOT cover.

    A ratio rather than a laptop-calibrated ceiling, and no growing payload: the
    40x allowance for a doubled line is the one the shape pass's own linearity
    test uses, because exponential blowup is orders of magnitude rather than a
    constant factor. This arm reads the ordinary-approval path, so it is blind to
    the two paths the gates do not cover — round 1 measured the whole section
    passing with the prefix fragment reverted. The arm named for the open block
    below is the one that reaches them.
    """

    def feed_cpu(text: str) -> float:
        raw = text.encode()
        redactor = builtin._PipeRedactor([])
        start = time.process_time()
        for offset in range(0, len(raw), 64 * 1024):
            redactor.feed(raw[offset : offset + 64 * 1024])
        return time.process_time() - start

    prose = "reading 1: ordinary output, nothing credential shaped\n\n"
    # Sixteen and thirty-two columns: a ratio test has to be sized where the curve
    # actually turns, and the fronts moved when the prefix grammar's whitespace
    # handling did.
    small = feed_cpu(prose + _numeric_rows(1, columns=16))
    large = feed_cpu(prose + _numeric_rows(1, columns=32))
    assert large <= max(small, 1e-4) * 40, f"a numeric row looks super-linear: {small} -> {large}"


def test_a_numeric_row_inside_an_open_block_is_not_charged_per_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The path NO GATE can reach — round 1's R1-1, and the arm that was missing.

    The gates close the ordinary read, so a cost regression on the paths they leave
    open was invisible to every other arm here: with the prefix fragment reverted
    this whole section still passed while these paths went from seconds to minutes.
    So this drives the BODY classifier on a `%8d` row of four-digit values with the
    state open, and asserts two things. First, that the row was CLASSIFIED — a call
    count, so "it was fast" cannot mean "it was skipped". Second, that it is cheap:
    the SAME row costs 6.7 s in the pattern's own hands and 12.5 s per rejected
    line inside an open block at head, so the ceiling below sits three orders of
    magnitude above the linear path and an order of magnitude under the pattern's
    cost — a regression fails here in seconds rather than hanging the suite.
    """
    spy = _CountingDecider(builtin._pem_body_line)
    monkeypatch.setattr(builtin, "_pem_body_line", spy)
    row = _numeric_rows(1, columns=8, start=1000)
    redactor = builtin._PipeRedactor([])
    redactor._in_key_block = True
    # `thread_time`, not `process_time`: the arm's question is THIS call's CPU,
    # and process CPU also bills every other thread in the worker -- measured
    # 18.4 ms -> 112 ms for the 140-row payload with four busy threads beside it,
    # thread CPU unchanged (docs/TEST_TIME_ASSERTIONS.md, "Reviewed and kept").
    start = time.thread_time()
    redactor.feed(row.encode())
    redactor.feed(b"", final=True)
    cpu = time.thread_time() - start
    assert spy.calls >= 1, "the body classifier was skipped, so this proves nothing"
    assert cpu < 0.5, f"one 65-character table row inside an open block cost {cpu:.3f} s of CPU"


class _HeaderScanWork:
    """Logical scanner visits, NOT CPU or C-engine character comparisons.

    The header decider uses Python character walks and literal str.find, not
    C regex internals. Count those actual visits and consumed find prefixes;
    charging each whole requested find window would falsely call a single
    forward search per candidate quadratic. Membership windows and splitting
    are charged conservatively once. Native SIMD/skip-table costs are not
    inferred, and answers still come from the real str operations.
    """

    def __init__(self) -> None:
        self.characters = 0
        self.search_span = 0
        self.split_span = 0
        self.begin_searches = 0

    @property
    def total(self) -> int:
        return self.characters + self.search_span + self.split_span


class _ObservedHeaderText(str):
    _work: _HeaderScanWork

    def __new__(cls, text: str, work: _HeaderScanWork) -> _ObservedHeaderText:
        value = super().__new__(cls, text)
        value._work = work
        return value

    def __getitem__(self, key: SupportsIndex | slice, /) -> str:
        result = super().__getitem__(key)
        self._work.characters += len(result)
        return _ObservedHeaderText(result, self._work) if isinstance(key, slice) else result

    def __iter__(self) -> Iterator[str]:
        for char in super().__iter__():
            self._work.characters += 1
            yield char

    def __contains__(self, key: str, /) -> bool:
        self._work.search_span += len(self)
        return super().__contains__(key)

    def find(
        self, sub: str, start: SupportsIndex | None = 0, end: SupportsIndex | None = None, /
    ) -> int:
        found = super().find(sub, start, end)
        floor, ceiling, _step = slice(start, end).indices(len(self))
        self._work.search_span += max(
            0, found - floor + len(sub) if found >= 0 else ceiling - floor
        )
        if sub == redaction_shapes._PEM_BEGIN:
            self._work.begin_searches += 1
        return found

    def split(self, sep: str | None = None, maxsplit: SupportsIndex = -1) -> list[str]:
        self._work.split_span += len(self)
        return [_ObservedHeaderText(piece, self._work) for piece in super().split(sep, maxsplit)]


def test_the_header_work_observer_preserves_actual_string_operations() -> None:
    # Fidelity comes before the complexity oracle. In particular split must
    # retain observed pieces, or the public entry point silently loses counts.
    for raw in ("", "abc\r\nxyz", "BEGIN BEGIN PRIVATE KEY---\rZ", "\u2502 3. abc"):
        observed = _ObservedHeaderText(raw, _HeaderScanWork())
        assert list(observed) == list(raw)
        assert ("BEGIN" in observed) == ("BEGIN" in raw)
        assert observed.split("\n") == raw.split("\n")
        assert all(isinstance(piece, _ObservedHeaderText) for piece in observed.split("\n"))
        for start in (-20, -1, 0, 2, 99):
            assert observed[start:] == raw[start:]
            for end in (None, -1, 0, 4, 99):
                assert observed.find("BEGIN", start, end) == raw.find("BEGIN", start, end)


def test_a_header_candidate_line_is_not_charged_per_stop_or_per_begin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the exact full-size corpus/offsets, but measure scan work, not CPU.

    Main CI charged0.330/0.522 process CPU seconds against0.2, including a
    same-SHA fail/pass rerun. Prefix-calls==1 passes on the old quadratic
    algorithm too: it is a not-skipped guard, NOT a complexity oracle.

    The transparent observer above instead exposes repeated candidate searches
    and run walks. Exact old ed8f924f1 body on N64/128: BEGIN work63160/240888,
    CR stops302155/1194123; current3704/7288 and9165/18317. Both retain every
    answer and prefix call. That discriminates the old multiplicative loops
    without inferring opaque regex work or changing a security algorithm.
    """
    spy = _CountingDecider(redaction_shapes._pem_prefix_end_flags)
    monkeypatch.setattr(redaction_shapes, "_pem_prefix_end_flags", spy)

    def per_begin(count: int) -> str:
        return (
            "Z"
            + redaction_shapes._PEM_BEGIN * count
            + redaction_shapes._PEM_KEY
            + "Y" * (4 * count)
            + _DASHES
            + "\rZ"
        )

    def per_stop(count: int) -> str:
        return (
            "Z"
            + (redaction_shapes._PEM_BEGIN + redaction_shapes._PEM_KEY + _DASHES + "\r") * count
            + "Z"
        )

    def measure(what: str, text: str, want: int | None, minimum_candidates: int) -> int:
        work = _HeaderScanWork()
        before = spy.calls
        # Retain the existing hang backstop; it is not the cost oracle.
        with _bounded(_DENSE_WALK_BOUND_SECONDS, f"the header decider on {what}"):
            got = redaction_shapes.pem_header_line_end(_ObservedHeaderText(text, work))
        assert got == want, f"the header decider answered {got} on {what}, not {want}"
        assert spy.calls - before == 1, "prefix machine was skipped or rerun per candidate"
        assert work.begin_searches >= minimum_candidates, "literal scan escaped observation"
        return work.total

    # The original40019/46002-byte families and29-byte CRLF armour line remain
    # unchanged. Half-size companions pin growth, not an absolute CPU budget.
    begin_small = measure("per BEGIN half", per_begin(2000), None, 2000)
    begin_large = measure("per BEGIN full", per_begin(4000), None, 4000)
    stop_small = measure("per stop half", per_stop(1000), None, 1000)
    stop_large = measure("per stop full", per_stop(2000), None, 2000)
    armour = _banner(redaction_shapes._PEM_KEY).rstrip("\n") + "\r\n"
    measure("armour line", armour, 27, 1)
    assert begin_large <= 2 * begin_small, (begin_small, begin_large)
    assert stop_large <= 2 * stop_small, (stop_small, stop_large)


def test_the_prefix_fragment_keeps_the_shape_tables_block_rule_cheap() -> None:
    """The rewrite's OWN coverage, on the one path where it is still load-bearing.

    Round 1's R1-1 is that the whitespace rewrite — the only thing between the
    fragment's users and a multi-second burn before the deciders landed — had no
    test that failed without it. The pipe's classifiers no longer run the fragment
    (the deciders do), so the arm belongs where the fragment is still the thing
    being measured: the shape TABLE's PEM block rules, which embed it verbatim.

    Round 2's Q3 is that this arm measured the wrong POPULATION and said so in its
    own docstring: five columns sat under the ceiling while the shape it is named
    for was unbounded two columns away (a six-column row was 221 ms, eight past
    45 s), so a green run here proved nothing about the shape. The fixtures are
    therefore the ones the defect lives in — up to eight columns and the 140-row
    payload that a real read past the deferral cap hands `_release_point` — and the
    ceiling is set from the measured linear cost of that population (26 ms of CPU
    for the 140-row payload) rather than from the smallest thing that passes.

    The single-row ceiling is 50 ms and NOT the 0.5 s this file's other cost arms
    use, and that is the whole finding: measured on the released spelling, a
    six-column row is 222 ms of CPU — under a 0.5 s ceiling, which is how the arm
    stayed green while the walk was exponential. The shipped cost of the same row is
    0.7 ms, so 50 ms is a ~70x margin on CPU time (which load does not inflate the
    way it inflates wall time) and still two orders under the released spelling.

    The rule's ANSWER is asserted too, not only its time: a `%8d` row cannot
    complete a body line, so what must come back is the empty-body match — the
    anchored spelling and the header, masked — and a change that made the walk
    cheap by dropping that match would publish a credential rather than burn.
    """
    header = '"private_key": "' + _banner(_PEM_SPELLINGS[0]).rstrip("\n")
    # `thread_time`, not `process_time`: the arm's question is THIS call's CPU,
    # and process CPU also bills every other thread in the worker -- measured
    # 18.4 ms -> 112 ms for the 140-row payload with four busy threads beside it,
    # thread CPU unchanged (docs/TEST_TIME_ASSERTIONS.md, "Reviewed and kept").
    for columns in (5, 6, 8):
        rows = _numeric_rows(1, columns=columns, start=1000)
        with _bounded(
            _DENSE_WALK_BOUND_SECONDS, f"the table's block rule on a {columns}-column row"
        ):
            start = time.thread_time()
            scrubbed = redaction_shapes.scrub_shapes(f"{header}\n{rows}")
            cpu = time.thread_time() - start
        assert cpu < 0.05, f"an anchored {columns}-column row cost {cpu:.3f} s of CPU in the table"
        assert (
            REDACTION_MARKER in scrubbed
        ), f"the anchored spelling stopped being masked at {columns}"
        assert rows in scrubbed, "only the header is a credential here; the row must survive"
    payload = f"{header}\n{_numeric_rows(140, columns=8, start=1000)}"
    with _bounded(_DENSE_WALK_BOUND_SECONDS, "the table's block rule on the 140-row payload"):
        start = time.thread_time()
        scrubbed = redaction_shapes.scrub_shapes(payload)
        cpu = time.thread_time() - start
    assert cpu < 0.5, f"the 140-row dense payload cost {cpu:.3f} s of CPU in the table"
    assert (
        REDACTION_MARKER in scrubbed
    ), "the dense payload's anchored spelling stopped being masked"
    assert "1056" in scrubbed, "the row content must survive; only the header is a credential here"


def test_the_short_arms_lookahead_is_load_bearing_on_its_own_population() -> None:
    """R3-5: the SECOND substitution has a population of its own, and it is measured.

    Both fragments carry the ambiguity, and the arms above exercise the BODY unit's half
    (a dense row, where the rule's own line walk is what costs). The short arm's LOOKAHEAD
    is reached by a different input — a sub-floor line before a dense row, where the
    lookahead is what has to parse the next line's prefix — and none of this file's
    fixtures builds one: the `short_mid` case follows `3| Qw9z` with a 13-character body,
    which the released lookahead answers immediately. So the comment beside the
    substitution ("both are substituted because they carry the same ambiguity") had no
    measurement behind it here, and the next reader simplifying the lookahead away would
    have kept every arm green — the argument R3-1 already showed is insufficient on its
    own, because what a split SERVES is what decides.

    MEASURED (this round, on this spelling; `Qw9z` then a `%8d` row): the released
    lookahead costs 0.005 / 0.302 / 2.216 / 18.578 s of CPU at 4 / 6 / 7 / 8 columns, and
    the eight-column form is what agent review R3-5 measured as "past 100 s" through the
    live pipe; the shipped spelling is 1 ms or under on every one of them, and 0.001 s on
    the 106-byte seven-column payload the review used.

    WHY THE ARM ASSERTS THE COST AND THE STRUCTURE RATHER THAN REPRODUCING THAT WALK:
    demonstrating the released lookahead's non-return at eight columns costs 18.6 s of CPU
    (341 s of wall on this loaded fleet) on EVERY run, and a smaller column count is core
    speed-dependent — 0.302 s at six columns is not a bound that cannot fire on a faster
    machine. So the load-bearing property is pinned two ways that are cheap and stable:
    the shipped spelling's cost on exactly that population (with a CPU ceiling, under the
    bound), and the substitution's SHAPE — the lookahead must carry the maximal fragment
    and must not carry the shared one, which is what a "simplification" would change.
    """
    header = '"private_key": "' + _banner(_PEM_SPELLINGS[0]).rstrip("\n")
    # One sub-floor line, then the dense row: `{1,7}` then a full line behind a prefix.
    payload = f"{header}\nQw9z\n{_numeric_rows(1, columns=8, start=1000)}\n"

    # `thread_time`, not `process_time`: the arm's question is THIS call's CPU,
    # and process CPU also bills every other thread in the worker -- measured
    # 18.4 ms -> 112 ms for the 140-row payload with four busy threads beside it,
    # thread CPU unchanged (docs/TEST_TIME_ASSERTIONS.md, "Reviewed and kept").
    with _bounded(_DENSE_WALK_BOUND_SECONDS, "the shipped spelling on the short-mid payload"):
        start = time.thread_time()
        scrubbed = redaction_shapes.scrub_shapes(payload)
        cpu = time.thread_time() - start
    assert cpu < 0.05, f"the short-mid payload cost {cpu:.3f} s of CPU shipped"
    assert REDACTION_MARKER in scrubbed, "the short-mid payload's header stopped being masked"

    # The SHAPE half: the short arm's lookahead is the maximal spelling, and the shared
    # (ambiguous) prefix is not inside it. `_PEM_DIGIT_MAX_LINE_CONTENT` is the fragment
    # both the pipe's classifier and this rule read, so this is also the pin that keeps
    # the two from drifting apart.
    assert (
        redaction_shapes._PEM_DIGIT_MAX_PREFIX in redaction_shapes._PEM_DIGIT_MAX_LINE_CONTENT
    ), "the short arm's lookahead no longer carries the maximal prefix"
    assert (
        redaction_shapes.LINE_PREFIX not in redaction_shapes._PEM_DIGIT_MAX_LINE_CONTENT
    ), "the short arm's lookahead still walks the ambiguous fragment"
    assert (
        redaction_shapes._PEM_DIGIT_MAX_LINE_CONTENT.count(redaction_shapes._PEM_DIGIT_MAX_PREFIX)
        == 1
    ), "the lookahead must carry the substitution exactly once"


def test_an_unclosed_block_is_masked_and_the_text_before_it_is_released() -> None:
    """The gate moved WHERE the search is called, so the offsets it keeps matter.

    `end` is what releases everything ahead of the header. A version that lost that
    offset would either swallow the leading output or publish the first body line,
    and the second is the leak this whole layer exists to prevent.
    """
    header = _banner(_PEM_SPELLINGS[0])
    raw = (f"before the key: nothing secret here\n{header}{_PEM_BODY}\n{_PEM_BODY}\n").encode()
    redactor = builtin._PipeRedactor([])
    text = (redactor.feed(raw) + redactor.feed(b"", final=True)).decode()
    assert "before the key: nothing secret here" in text, "output ahead of the header was lost"
    assert _PEM_BODY not in text, "an unclosed block's body was published"
    assert REDACTION_MARKER in text, "an unclosed block must still be masked"


def test_a_closed_block_is_masked_and_its_terminator_is_released() -> None:
    """The other arm of the same contract, on the path that releases a PREFIX.

    A closed block arrives in one read as prose + header + body + END, so the
    release point hands the mask loop the header rather than holding it — which is
    what makes `ready[:end]` the line that releases the prose. Losing that offset
    would drop the leading line, and dropping output is the failure this arm is
    here for.
    """
    header = _banner(_PEM_SPELLINGS[0])
    terminator = _banner(_PEM_SPELLINGS[0], kind="END")
    lead = "before the key: nothing secret here\n"
    raw = (f"{lead}{header}{_PEM_BODY}\n{terminator}after the key: ordinary output\n").encode()
    redactor = builtin._PipeRedactor([])
    text = (redactor.feed(raw) + redactor.feed(b"", final=True)).decode()
    assert _PEM_BODY not in text, "a closed block's body was published"
    assert REDACTION_MARKER in text, "a closed block must still be masked"
    assert lead.strip() in text, "the line ahead of the header was dropped"
    assert "after the key: ordinary output" in text, "output after the block was lost"


@pytest.mark.parametrize("hint_index", [0, 1])
def test_a_read_missing_one_literal_reaches_no_classifier(
    monkeypatch: pytest.MonkeyPatch, hint_index: int
) -> None:
    """The gate is a NECESSARY condition, so it needs EVERY literal, not one.

    The header pattern cannot match without both of them, and the spellings are taken
    from the constant itself rather than written here so this stays true if the
    pattern's literals change. The failure this pins is a gate loosened to `any` —
    the plausible simplification, since one literal looks like enough — which sends
    ordinary reads back into the search for nothing.
    """
    hints = builtin._PEM_HEADER_HINTS
    assert len(hints) >= 2, "the gate is only a gate while it needs more than one literal"
    spy = _CountingDecider(builtin._pem_header_line_end)
    monkeypatch.setattr(builtin, "_pem_header_line_end", spy)
    others = [hint for index, hint in enumerate(hints) if index != hint_index]
    # The absent literal is NOT written into the fixture text, or the fixture would
    # carry both and assert nothing.
    text = f"a read carrying the {hints[hint_index]!r} literal and none of the rest\n"
    assert all(other not in text for other in others), "the fixture carries the other literal"
    redactor = builtin._PipeRedactor([])
    out = redactor.feed(text.encode()) + redactor.feed(b"", final=True)
    assert spy.calls == 0, f"the gate admitted a read missing {others[0]!r}"
    assert out.decode() == text, "a read that opens no block must be published unchanged"


def test_an_open_block_consults_the_end_classifier_only_where_the_literal_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The END gate, on the line loop, which the arms above never enter.

    The state is set DIRECTLY, and the reason is worth recording: the release point
    holds a whole unterminated block in `pending` until its terminator arrives, so a
    streamed block reaches this loop only when the deferral cap forces it — which is
    a leak of its own (reported, not fixed here) and not a state to build a fixture
    on. With the state set, the two classifiers are watched together: the body test
    must RUN, or "the END test did not run" would be true of a loop that never ran at
    all, and the END test must not, because no line here carries the literal the END
    pattern requires.
    """
    end_spy = _CountingDecider(builtin._pem_end_line)
    body_spy = _CountingDecider(builtin._pem_body_line)
    monkeypatch.setattr(builtin, "_pem_end_line", end_spy)
    monkeypatch.setattr(builtin, "_pem_body_line", body_spy)
    redactor = builtin._PipeRedactor([])
    redactor._in_key_block = True
    lines = "reading an ordinary line, nothing credential shaped\n" * 20
    redactor.feed(lines.encode())
    assert body_spy.calls >= 20, "the line loop did not run, so this proves nothing"
    assert end_spy.calls == 0, f"the END classifier was asked about {end_spy.calls} prose lines"


# --- the exact-VALUE pass: which SPELLINGS of a known value are masked -------
#
# The incident these pin: an agent could not read a hostname the mask kept
# replacing, so it printed the value REVERSED and walked straight past the
# filter. A value's reversal, base64, hex, escape, percent and separator forms
# are all the same credential, so all of them are masked; the negative half — an
# ordinary string that merely LOOKS transformed must stay byte-identical — is as
# much of the contract as the positive half, because this pass runs over every
# tool result and a mask that eats ordinary output blinds the agent.

#: Synthetic and opaque on purpose: no scheme, no issuer prefix, no spelling the
#: SHAPE table recognises. What these tests measure is the exact-value policy,
#: so a value the shape pass could mask by itself would prove nothing.
SPELLED_VALUE = "q7fh2zp4mx9wk3ta6bn1dv8rs5"


def _spellings(value: str) -> dict[str, str]:
    """The cheap transforms of ``value``, in the spellings a command emits.

    One place, so the family list cannot drift between the mask tests and the two
    SWEEP tests (every offset, both chunked surfaces): the round-1 blocker was a
    family that the sweep never saw because the corpus omitted it — the value's
    own line terminator — so a missed family is the failure mode this dict exists
    to prevent.
    """
    import base64
    import json
    import urllib.parse

    raw = value.encode()
    standard = base64.b64encode(raw).decode()
    urlsafe = base64.urlsafe_b64encode(raw).decode()
    pairs = [f"{byte:02x}" for byte in raw]
    grouped = " ".join("".join(pairs[i : i + 2]) for i in range(0, len(pairs), 2))
    quoted = urllib.parse.quote(value, safe="")
    escaped_json = json.dumps(value)[1:-1]
    return {
        "verbatim": value,
        "reversed (the incident's evasion)": value[::-1],
        "base64": standard,
        "base64 unpadded": standard.rstrip("="),
        "base64 urlsafe": urlsafe,
        "base64 urlsafe unpadded": urlsafe.rstrip("="),
        "hex lower": raw.hex(),
        "hex upper": raw.hex().upper(),
        "hex, space-separated pairs": " ".join(pairs),
        "hex, two-space-separated pairs": "  ".join(pairs),
        "hex, xxd's 2-byte groups": grouped,
        "backslash-x escaped": "".join(f"\\x{b:02x}" for b in raw),
        "backslash-x escaped, upper digits": "".join(f"\\x{b:02X}" for b in raw),
        "percent-encoded": quoted,
        "percent-encoded, form": urllib.parse.quote_plus(value, safe=""),
        "percent-encoded, lower-case digits": re.sub(
            r"%[0-9A-Fa-f]{2}", lambda match: match.group(0).lower(), quoted
        ),
        "json escaped": escaped_json,
        "json escaped, upper-case digits": re.sub(
            r"\\u[0-9A-Fa-f]{4}", lambda match: match.group(0).upper(), escaped_json
        ),
        "space-spread": " ".join(value),
        "dash-spread": "-".join(value),
        "newline-spread": "\n".join(value),
    }


#: Values the sweeps run every family over. Three shapes on purpose: an opaque
#: secret (the common case), one carrying the characters the encoders actually
#: escape (so the percent and JSON families are not silently the verbatim string
#: in a dedupe), and a MULTI-LINE value — the round-1 blocker was a registered
#: value whose own line terminator made each line look like a decidable prefix
#: to a line-oriented release point.
SPELLED_SWEEP_VALUES = (
    ("opaque", SPELLED_VALUE),
    ("reserved characters", "p4/w+x=y?z&k n9"),
    ("multi-line", '{"a": "' + SPELLED_VALUE + '",\n"b": "second line",\n"c": "third"}'),
)


@pytest.mark.parametrize("label", sorted(_spellings(SPELLED_VALUE)))
def test_every_cheap_spelling_of_a_registered_value_is_masked(label: str) -> None:
    """Every enumerated spelling, one case each, so a family cannot rot silently.

    Parametrised rather than looped on purpose: a loop that stops early on the
    first failure hides which families were never reached, and the whole point
    of a closed spelling list is that each entry is inspectable on its own.
    """
    spelling = _spellings(SPELLED_VALUE)[label]
    text = f"printed={spelling} done"
    masked = redact_secret_values(text, [SPELLED_VALUE])
    assert spelling not in masked, f"{label} survived the mask"
    assert masked == "printed=[redacted] done"


def test_the_incidents_own_evasion_is_a_regression_case() -> None:
    """The reverse-printed hostname that started this, spelled as it was printed.

    Not a generic reversal test: the incident's value is a HOSTNAME, printed
    reversed because the mask kept replacing it, which is the deliberate
    control bypass the policy has to contain rather than the accident it also
    catches.
    """
    host = "qa-app.qa.gominerva.com"
    assert host[::-1] == "moc.avrenimog.aq.ppa-aq"
    masked = redact_secret_values(f"host is {host[::-1]}", [host])
    assert "moc.avrenimog" not in masked
    assert masked == "host is [redacted]"


def test_a_short_ascii_value_keeps_its_verbatim_coverage_only() -> None:
    """The over-masking floor, stated as a contract rather than left implied.

    A short value's permutations are strings ordinary output already contains
    (``atled`` is ``delta`` backwards), so they are not enumerated — and for a
    value that needs no escaping that is the whole story: ``json.dumps`` escapes
    none of its characters, so its JSON escaping IS the value and the family below
    adds nothing to it. What must not change either way is the pre-existing
    guarantee: the value ITSELF is still masked.
    """
    short = "k3y-8812"
    assert len(short) < redaction_shapes._TRANSFORM_MIN_VALUE_LEN
    assert redaction_shapes.credential_forms(short) == (short,)
    assert redact_secret_values(f"id={short}", [short]) == "id=[redacted]"


# --- SHORT known values: the JSON-escaping family, under its own bound ----------
#
# The floor's rule stands — a short value's PERMUTATIONS are not enumerated — and
# one family is not a permutation: the value's own bytes written the way every JSON
# producer writes them, which is how a multi-byte, quoted or newline-carrying value
# arrives in a READ RESULT while the session holds only the verbatim bytes. It is
# enumerated under a second, separate bound on the SPELLING's length
# (``redaction_shapes._SHORT_ESCAPE_MIN_SPELLING_LEN``). These tests are both
# halves: what the family must now mask, and the residual it must not claim.
#
# Values are assembled from CODE POINTS because this file is read by agents through
# the pass it describes: a multi-byte sequence written as a literal here is masked
# in their transcript, which is the reason ``_LT``/``_GT`` are built above.


def _codepoints(*codes: int) -> str:
    """A synthetic value from its code points, so none appears literally here."""
    return "".join(chr(code) for code in codes)


#: 8 to 10 characters — all under the floor — in the scripts a real credential
#: travels in, plus the two characters that make an encoder escape (a newline, a
#: quote) and one value carrying a LITERAL backslash-u sequence.
SHORT_CJK_EIGHT = _codepoints(0x79D8, 0x5BC6, 0x6587, 0x66F8, 0x756A, 0x53F7, 0x516B, 0x56DB)
SHORT_CJK_TWO = _codepoints(0x79D8, 0x5BC6)
SHORT_CJK_ONE = chr(0x79D8)
SHORT_CYRILLIC_NINE = _codepoints(
    0x0441, 0x0435, 0x043A, 0x0440, 0x0435, 0x0442, 0x043D, 0x044B, 0x0439
)
SHORT_MIXED_SCRIPTS = "p" + _codepoints(0x0430) + "ssword" + SHORT_CJK_TWO
SHORT_WITH_NEWLINE = "ab" + chr(10) + "cd" + SHORT_CJK_TWO
SHORT_WITH_QUOTE = "ab" + chr(34) + "cd" + SHORT_CJK_TWO
SHORT_LITERAL_BACKSLASH_U = "tok" + chr(92) + "u00e9" + "xy"

#: The values the short-value sweeps run over. The last row is a CONTROL: a value
#: that gains no spelling at all, so a sweep that had quietly stopped covering the
#: family still has a row that passes for the ordinary reason.
SHORT_SWEEP_VALUES = (
    ("short cjk eight", SHORT_CJK_EIGHT),
    ("short cyrillic nine", SHORT_CYRILLIC_NINE),
    ("short mixed scripts", SHORT_MIXED_SCRIPTS),
    ("short with a newline", SHORT_WITH_NEWLINE),
    ("short with a quote", SHORT_WITH_QUOTE),
    ("short ascii, escape-free", "k3y-8812"),
)


#: One value per row for the exact-form test, so a failure names the shape that
#: broke rather than an index.
SHORT_EXACT_FORM_VALUES = (
    ("two cjk, escaping exactly at the bound", SHORT_CJK_TWO),
    ("eight cjk", SHORT_CJK_EIGHT),
    ("nine cyrillic", SHORT_CYRILLIC_NINE),
    ("mixed scripts", SHORT_MIXED_SCRIPTS),
    ("carrying a newline", SHORT_WITH_NEWLINE),
    ("carrying a quote", SHORT_WITH_QUOTE),
)


def _short_json_spellings(value: str) -> dict[str, str]:
    """The two spellings the below-floor family adds, in the encoding it emits them.

    Built HERE rather than read back out of ``credential_forms``, so a sweep over
    it can FAIL: a parametrisation that took its spellings from the policy would
    shrink with the policy and stay green the day the family disappeared. The
    upper-case spelling is the one a hand-rolled encoder or an upper-casing tool
    leaves behind — the digits only, because the ``\\u`` introducer is
    case-sensitive (see ``redaction_shapes._uppercased_json_escape_digits``).
    """
    escaped = json.dumps(value)[1:-1]
    return {
        "json escaped": escaped,
        "json escaped, upper-case digits": re.sub(
            r"(\\u)([0-9A-Fa-f]{4})",
            lambda match: match.group(1) + match.group(2).upper(),
            escaped,
        ),
    }


@pytest.mark.parametrize("value_label,value", SHORT_EXACT_FORM_VALUES)
def test_a_short_value_gets_its_two_escapings_and_nothing_else(
    value_label: str, value: str
) -> None:
    """The family, exactly: two spellings added, and the boundary around them.

    The added strings are enumerated rather than described, so this measures the
    WIDTH of what the pass now claims. Both escapings must be present AND at least
    the spelling bound long, the value's own two boundaries (its reversal and its
    spread characters) must stay released, and a neighbouring scalar's escaping
    must survive — the last is the negative control that separates this family from
    a "mask any escape run" rule.
    """
    assert len(value) < redaction_shapes._TRANSFORM_MIN_VALUE_LEN, value_label
    spellings = _short_json_spellings(value)
    forms = redaction_shapes.credential_forms(value)
    assert forms == tuple(sorted(forms, key=len, reverse=True)), value_label
    for label, spelling in spellings.items():
        assert (
            len(spelling) >= redaction_shapes._SHORT_ESCAPE_MIN_SPELLING_LEN
        ), f"{value_label}/{label}: under the spelling bound, so this test proves nothing"
        assert spelling in forms, f"{value_label}/{label} is missing from the spelling list"
        text = f"printed {spelling} done"
        assert redact_secret_values(text, [value]) == "printed [redacted] done", label
    neighbour_escape = json.dumps(SHORT_CJK_ONE + chr(0x5BC7))[1:-1]
    for released in (
        f"near {neighbour_escape} in a log",
        f"reversed {value[::-1]} here",
        f"spread {' '.join(value)} here",
    ):
        assert redact_secret_values(released, [value]) == released, released


def test_a_short_values_escaping_under_the_bound_stays_a_stated_residual() -> None:
    """The residual, pinned so the note on the constant cannot drift from behaviour.

    A ONE-character CJK value escapes to six characters — a single escape, which is
    a plausible run inside any JSON body — so the spelling bound refuses it and the
    escaped spelling reaches the model while the verbatim one is masked. That is
    the stated limit of this family (a one-character value, a spelling under the
    bound, an encoding it does not enumerate), not a hole found later, and it is
    asserted rather than described so that widening the bound has to come with
    this test.
    """
    escaped = json.dumps(SHORT_CJK_ONE)[1:-1]
    assert len(escaped) < redaction_shapes._SHORT_ESCAPE_MIN_SPELLING_LEN
    assert redaction_shapes.credential_forms(SHORT_CJK_ONE) == (SHORT_CJK_ONE,)
    text = f"printed {escaped} and {SHORT_CJK_ONE} done"
    masked = redact_secret_values(text, [SHORT_CJK_ONE])
    assert escaped in masked, "the residual is gone; the constant's note needs updating"
    assert SHORT_CJK_ONE not in masked, "the verbatim spelling must still be masked"


def test_a_value_carrying_a_literal_backslash_u_gains_only_the_decoding_spelling() -> None:
    """The round-trip guard, on the case that makes a textual upper-casing wrong.

    A value carrying a LITERAL backslash-u sequence is escaped by ``json.dumps``
    with its own backslash escaped first, so the ``\\u`` an upper-casing rule finds
    there belongs to the CONTENT — rewriting it yields the escape of a DIFFERENT
    scalar. Without the round trip that string would join the needle list and the
    pass would mask text no session registered, which is the over-masking defect
    this module's negative corpus exists to prevent. Asserted in both directions:
    the spelling that decodes to the value IS offered, the one that does not is
    NOT, and ordinary text carrying the latter is byte-identical.
    """
    value = SHORT_LITERAL_BACKSLASH_U
    assert len(value) < redaction_shapes._TRANSFORM_MIN_VALUE_LEN
    escaped = json.dumps(value)[1:-1]
    assert escaped != value
    assert len(escaped) >= redaction_shapes._SHORT_ESCAPE_MIN_SPELLING_LEN
    wrong = _short_json_spellings(value)["json escaped, upper-case digits"]
    assert wrong != escaped, "the upper-casing rule no longer rewrites this string"
    assert json.loads(f'"{wrong}"') != value, "the rewritten spelling decodes to the value"
    forms = redaction_shapes.credential_forms(value)
    assert escaped in forms
    assert wrong not in forms
    ordinary = f"the other scalar's escape {wrong} in a log line"
    assert redact_secret_values(ordinary, [value]) == ordinary


@pytest.mark.parametrize("value_label,value", SHORT_SWEEP_VALUES)
def test_the_spelling_list_stays_bounded_and_longest_first_below_the_floor(
    value_label: str, value: str
) -> None:
    """The structural bound again, on the short path — which now has two terms.

    The pass runs over every settled result, so its cost is a contract on both
    paths: at most 24 spellings, none duplicated, longest first, and the longest is
    what :func:`~local_operator.redaction_shapes.longest_redaction_form` derives
    the chunked surfaces' hold from. A short MULTI-BYTE value is what changed: its
    widest spelling is its escaping, four characters per byte for an ASCII-escaped
    one, so the window it needs is no longer its own length.
    """
    forms = redaction_shapes.credential_forms(value)
    assert len(forms) <= 24, f"{value_label} grew to {len(forms)} spellings"
    assert len(set(forms)) == len(forms), f"{value_label} has a duplicated spelling"
    assert forms == tuple(sorted(forms, key=len, reverse=True)), value_label
    assert redaction_shapes.longest_redaction_form([value]) == max(len(f) for f in forms)
    if any(len(form) > len(value) for form in forms):
        assert redaction_shapes.stream_hold_window([value]) > len(value), value_label


@pytest.mark.parametrize("value_label,value", SHORT_SWEEP_VALUES)
def test_a_short_values_escaping_survives_no_split_of_either_chunked_surface(
    value_label: str, value: str
) -> None:
    """Every offset, both chunked surfaces, for the family the floor used to skip.

    The hold is sized from the WIDEST spelling while the leak happens at the
    narrowest cut, and for a short value that is a new relationship: the escaping is
    several times the length of the value the window was previously derived from.
    Swept at every split rather than sampled, on both surfaces the session has (the
    eval worker's frames and the bash pipe, live view and peek tail), because a
    window that happens to be wide enough for three offsets is the shape a sampled
    test cannot tell from a correct one.
    """
    spellings = {"the value itself": value, **_short_json_spellings(value)}
    for spelling_label, spelling in spellings.items():
        payload = f"prefix {spelling} suffix\n"
        for offset in range(len(payload) + 1):
            masker = redaction_shapes.StreamMasker([value])
            published = masker.push(payload[:offset]) + masker.push(payload[offset:])
            published += masker.push("", final=True)
            where = f"{value_label}/{spelling_label} at {offset} chars"
            assert spelling not in published, f"{where}: leaked from the stream masker"
            assert REDACTION_MARKER in published, f"{where}: nothing was masked"
        raw = payload.encode()
        for split in range(len(raw) + 1):
            redactor = builtin._PipeRedactor([value])
            bundled = redactor.feed(raw[:split]) + redactor.feed(raw[split:])
            bundled += redactor.feed(b"", final=True)
            where = f"{value_label}/{spelling_label} at {split} bytes"
            assert spelling.encode() not in bundled, f"{where}: leaked from the pipe"


@pytest.mark.asyncio
async def test_a_short_known_value_is_masked_in_a_real_read_result(tmp_path: Path) -> None:
    """The sink this family exists for, exercised end to end rather than by proxy.

    A real ``read`` of a real file, through the store's own composed pass and the
    session's result hook — the two callables a tool result actually travels
    (``Session._redact_tool_result_text`` reads ``redact_with_report``). Helper
    parity proves nothing here: the finding this family came from was measured on
    this path, where a synthetic ``scrub_values`` call masked the value while the
    settled result left the escaped spelling in place.

    Three controls, because a green pass can mean three different things: the read
    must have RETURNED the spelling (or the absence below is vacuous), the SHAPE
    pass must not be the masker (``{"payload": …}`` gets no shape hit while
    ``{"token": …}`` does, so a wrapper that the table recognises would measure the
    table instead), and a neighbouring scalar's escaping must survive untouched.
    """
    from local_operator.tools.builtin import execute_read

    value = SHORT_CJK_EIGHT
    escaped = json.dumps(value)[1:-1]
    upper = _short_json_spellings(value)["json escaped, upper-case digits"]
    neighbour = json.dumps(SHORT_CJK_ONE + chr(0x5BC7))[1:-1]
    target = tmp_path / "result.json"
    target.write_text(
        '{"payload": "' + escaped + '", "near": "' + neighbour + '", "n": 1}\n'
        "log line: payload=" + escaped + " upper=" + upper + "\n",
        encoding="utf-8",
    )
    source = target.read_bytes()

    session = _session(tmp_path)
    session.variables.store_credential("LO_SYNTH_SHORT", value, "command")
    context = ToolContext(cwd=str(tmp_path), variables=session.variables)
    result = await execute_read("call-short", {"path": str(target)}, None, None, context)
    assert not result.is_error, result.text
    # The controls: the result really carries the spelling, and the shape table is
    # not what masks it. Both are asserted, not assumed.
    assert escaped in result.text
    assert escaped in scrub_shapes(result.text), "the shape pass is the masker here"

    masked = session._redact_tool_result_text(result.text)
    assert escaped not in masked, "the settled result published the escaped spelling"
    assert upper not in masked, "the settled result published the upper-case spelling"
    assert REDACTION_MARKER in masked
    assert neighbour in masked, "an ordinary neighbouring escape was rewritten"
    assert target.read_bytes() == source, "the read rewrote the executor's file"


def test_ordinary_text_that_looks_transformed_is_left_byte_identical() -> None:
    """The negative half: over-masking is a defect in this codebase.

    Deliberately includes text that a naive "looks encoded" rule would eat — a
    base64 blob, a hex dump, an escaped JSON body, a percent-encoded URL — and
    the reversal of a real word, which is what a short value's family would
    have masked.
    """
    ordinary = (
        "payload=aGVsbG8gd29ybGQgdGhpcyBhIGJhc2U2NCBibG9i",
        "0000  51 37 66 68 32 7a 70 34  6d 78 39 77 6b 33 74 61",
        '{"note": "caf\\u00e9 \\"quoted\\" \\\\ path"}',
        "https://example.test/a%20b/c%2Fd?x=1",
        "the delta between atled and delta is nil",
    )
    for text in ordinary:
        assert redact_secret_values(text, [SPELLED_VALUE]) == text


# --- a PLAIN-WORD value is masked as a word, not as a substring ----------------
#
# The display half of the edit-corruption loop (2026-10-09): scrubbing
# ``PASSWORD=<word>`` registers the word, and a substring match then rewrote
# ordinary prose (``un<mask>ally``) in output the model copies back into source
# files. The rule under test: a value of ASCII letters only is matched on
# letter-run boundaries; every other shape keeps the substring match. Built from
# parts so this file never holds the word contiguously (the display layer masks it
# in agent-visible transcripts).

PLAIN_WORD = "synth" + "etic"
#: 14 letters, i.e. at or over ``_TRANSFORM_MIN_VALUE_LEN``, so every ENCODED spelling
#: is generated for it (the 9-letter word above only has its verbatim form).
LONG_PLAIN_WORD = "indisting" + "uishable"


class TestPlainWordValueIsMatchedOnWordBoundaries:
    """DISPLAY of the exact-value pass for a letters-only value."""

    def test_the_word_inside_a_longer_run_of_letters_is_left_alone(self) -> None:
        for text in (
            f"un{PLAIN_WORD}ally",
            f"{PLAIN_WORD}ally",
            f"pre{PLAIN_WORD}",
            f"{PLAIN_WORD}s and {PLAIN_WORD}ism",
        ):
            assert redact_secret_values(text, [PLAIN_WORD]) == text, text

    def test_the_standalone_word_is_still_masked_in_every_position(self) -> None:
        for text, expected in (
            (f"a {PLAIN_WORD} store", "a [redacted] store"),
            (PLAIN_WORD, "[redacted]"),
            (f"x={PLAIN_WORD}.", "x=[redacted]."),
            (f"'{PLAIN_WORD}'", "'[redacted]'"),
            (f"({PLAIN_WORD}, {PLAIN_WORD})", "([redacted], [redacted])"),
            # A word glued to a digit, underscore or symbol is NOT a longer run of
            # letters: a credential is routinely glued into exactly these.
            (f"{PLAIN_WORD}1", "[redacted]1"),
            (f"my_{PLAIN_WORD}", "my_[redacted]"),
            (f"{PLAIN_WORD}_x", "[redacted]_x"),
            (f"{PLAIN_WORD}-x", "[redacted]-x"),
            (f"{PLAIN_WORD}\n", "[redacted]\n"),
        ):
            assert redact_secret_values(text, [PLAIN_WORD]) == expected, text

    def test_other_case_variants_are_not_values_and_are_left_alone(self) -> None:
        """Unchanged behaviour, pinned: the pass has never been case-insensitive."""
        for text in (PLAIN_WORD.capitalize(), PLAIN_WORD.upper()):
            assert redact_secret_values(text, [PLAIN_WORD]) == text

    def test_the_reversed_spelling_is_matched_on_the_same_boundaries(self) -> None:
        # LONG: a value under the transform floor has no reversal spelling at all.
        reversed_word = LONG_PLAIN_WORD[::-1]
        masked = redact_secret_values(f"is {reversed_word} ok", [LONG_PLAIN_WORD])
        assert masked == "is [redacted] ok"
        glued = f"un{reversed_word}ally"
        assert redact_secret_values(glued, [LONG_PLAIN_WORD]) == glued

    @pytest.mark.parametrize("label", sorted(_spellings(LONG_PLAIN_WORD)))
    def test_every_spelling_of_a_long_plain_word_still_masks(self, label: str) -> None:
        """The #1428 family list, run over a letters-only value: nothing is dropped."""
        spelling = _spellings(LONG_PLAIN_WORD)[label]
        masked = redact_secret_values(f"printed={spelling} done", [LONG_PLAIN_WORD])
        assert spelling not in masked, f"{label} survived the mask"
        assert masked == "printed=[redacted] done"

    def test_an_encoded_spelling_keeps_the_substring_match_even_glued_in(self) -> None:
        """Only the two letter-run spellings take the boundary; an encoded one is a leak
        wherever it sits, so it fails toward masking."""
        encoded = _spellings(LONG_PLAIN_WORD)["hex lower"]
        masked = redact_secret_values(f"blob{encoded}tail", [LONG_PLAIN_WORD])
        assert encoded not in masked

    @pytest.mark.parametrize(
        "value",
        (
            "synth" + "etic9",  # digit
            "synth" + "etic-pass",  # symbol
            "Synth" + "eticPass7",  # mixed shape
            "p\u00e4ssw\u00f6rd",  # non-ASCII letters: no word edge to rely on
            "\u5bc6\u7801\u5bc6\u7801\u5bc6\u7801",  # CJK has no spaces to bound on
        ),
    )
    def test_a_value_that_is_not_a_plain_ascii_word_keeps_the_substring_match(
        self, value: str
    ) -> None:
        """Pins the unchanged half: only letters-only values moved to boundaries."""
        for text in (f"x{value}y", f"un{value}ally", f"{value}"):
            masked = redact_secret_values(text, [value])
            assert value not in masked, text
            assert REDACTION_MARKER in masked

    def test_the_boundary_cannot_hide_a_longer_value_that_contains_the_word(self) -> None:
        """Longest-first still holds: a long value runs first, then the bare word."""
        longer = PLAIN_WORD + "9"
        masked = redact_secret_values(
            f"{longer} then {PLAIN_WORD} then {PLAIN_WORD}ally", [PLAIN_WORD, longer]
        )
        assert masked == f"[redacted] then [redacted] then {PLAIN_WORD}ally"

    @pytest.mark.parametrize("label", sorted(_spellings(LONG_PLAIN_WORD)))
    def test_the_stream_masker_never_leaks_the_word_at_any_cut(self, label: str) -> None:
        """Chunked surfaces: a boundary is read at a cut, so the risk is a LEAK, swept.

        The cut rules are unchanged; what must hold is that no chunking publishes the
        word (a cut may over-mask a fragment of a longer word, never under-mask).
        """
        spelling = _spellings(LONG_PLAIN_WORD)[label]
        payload = f"prefix {spelling} suffix\n"
        for offset in range(len(payload) + 1):
            masker = redaction_shapes.StreamMasker([LONG_PLAIN_WORD])
            published = masker.push(payload[:offset]) + masker.push(payload[offset:])
            published += masker.push("", final=True)
            assert spelling not in published, f"{label} leaked at {offset}"
            assert REDACTION_MARKER in published

    def test_the_stream_masker_settles_to_the_whole_text_answer_on_one_push(self) -> None:
        text = f"a {PLAIN_WORD} store, un{PLAIN_WORD}ally\n"
        masker = redaction_shapes.StreamMasker([PLAIN_WORD])
        assert masker.push(text, final=True) == f"a [redacted] store, un{PLAIN_WORD}ally\n"

    def test_the_shape_pass_masks_the_word_in_place_but_never_promotes_it(
        self, tmp_path: Path
    ) -> None:
        """2026-11-13: an ordinary word a rule matched is masked THERE, never session-wide.

        The promotion is what corrupted a header name in minervaai core-svc d20e5acb
        (see ``redaction_shapes.is_ordinary_word_value``).
        """
        store = VariableStore(cwd=str(tmp_path))
        first, _ = store.redact_with_report(f"PASSWORD={PLAIN_WORD}")
        assert PLAIN_WORD not in first, "the in-place mask was lost"
        assert store.redaction_values() == [], "an ordinary word was promoted session-wide"
        assert store.redact(f"a {PLAIN_WORD} store") == f"a {PLAIN_WORD} store"

    def test_a_known_word_secret_still_masks_as_a_word(self, tmp_path: Path) -> None:
        """The other direction: a value the session KNOWS is a secret (the broker sink a
        ``lop secret get`` retrieval registers through) keeps its word-boundary mask."""
        store = VariableStore(cwd=str(tmp_path))
        store.register_redaction(PLAIN_WORD)
        assert store.redact(f"a {PLAIN_WORD} store") == "a [redacted] store"
        prose = f"un{PLAIN_WORD}ally {PLAIN_WORD.capitalize()} {PLAIN_WORD.upper()}"
        assert store.redact(prose) == prose

    @pytest.mark.parametrize(
        "escape",
        ("\\n", "\\t", "\\r", "\\b", "\\f", "\\u000a", "\\u000b", "\\u00ab"),
    )
    def test_a_json_escape_is_a_boundary_not_its_last_letter(self, escape: str) -> None:
        """The raw-JSON shape: an escape's last character can itself be a letter.

        ``raw_arguments`` is scrubbed as the RAW string, so a value at the start of a line
        sits after ``\\n`` — whose last character is a letter — or after a ``\\uXXXX`` whose
        last hex digit is one (``a``/``b``). Reading that character as a word character
        released the token there while the parsed arguments stayed masked (QA round 1, Q-1).
        """
        for prefix in ("line1", "pre"):
            raw = '{"content": "' + prefix + escape + PLAIN_WORD + ' here"}'
            masked = redact_secret_values(raw, [PLAIN_WORD])
            assert PLAIN_WORD not in masked, (escape, prefix)
            assert REDACTION_MARKER in masked, (escape, prefix)

    def test_a_letter_run_that_is_not_an_escape_still_suppresses_the_mask(self) -> None:
        """The other direction: "escape before the token" did not become "backslash letter".

        A plain letter before the token is still a longer run of letters (the accepted
        residual), and the glued forms keep masking — the escape reading only widens what
        counts as a SEPARATOR; it does not narrow the letter run.
        """
        for text in (f"un{PLAIN_WORD}ally", f"{PLAIN_WORD}ally"):
            assert redact_secret_values(text, [PLAIN_WORD]) == text, text
        for before in ("_", "1", "\\", '"'):
            masked = redact_secret_values(f"x{before}{PLAIN_WORD} tail", [PLAIN_WORD])
            assert PLAIN_WORD not in masked, before


def test_every_spelling_of_a_longer_value_is_masked_before_a_prefix_value() -> None:
    """Longest-first ordering, preserved one level down under normalisation.

    A value that is a prefix of another must not run first and leave the longer
    one's remainder on screen — and the same rule has to hold for the SPELLINGS,
    which is the part normalisation could silently get wrong.
    """
    shorter = SPELLED_VALUE
    longer = SPELLED_VALUE + "EXTRA9TAIL"
    for transform in (lambda text: text, lambda text: text[::-1]):
        masked = redact_secret_values(
            f"{transform(shorter)} {transform(longer)}", [shorter, longer]
        )
        assert transform(longer) not in masked
        assert transform(shorter) not in masked
        assert masked.count(REDACTION_MARKER) == 2


def test_hex_spellings_preserve_byte_grouping_and_tie_order() -> None:
    # An odd UTF-8 byte count distinguishes grouping from the left vs the right.
    value = "0123456789zé"
    expected = [
        form for label, form in _spellings(value).items() if label.startswith(("hex", "backslash"))
    ]
    forms = redaction_shapes.credential_forms(value)
    assert [form for form in forms if form in expected] == sorted(expected, key=len, reverse=True)


def test_impossible_ascii_values_skip_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator import redaction_values

    expanded: list[str] = []
    original = redaction_values.credential_forms

    def record(value: str) -> tuple[str, ...]:
        expanded.append(value)
        return original(value)

    monkeypatch.setattr(redaction_values, "credential_forms", record)
    assert redaction_values.scrub_values("abc", [SPELLED_VALUE, "abcd", "abc"]) == REDACTION_MARKER
    assert expanded == ["abc"]


def test_length_check_respects_marker_growth_and_custom_spellings() -> None:
    # A same-length peer can match inside a marker introduced by the first pass.
    scrub = redaction_shapes.scrub_values
    assert scrub("12345678", ["12345678", "redacted"]) == f"[{REDACTION_MARKER}]"

    class CustomValue(str):
        def __repr__(self) -> str:
            return "'short'"

    assert scrub("short", [CustomValue(SPELLED_VALUE)]) == REDACTION_MARKER


def test_the_spelling_list_is_closed_and_bounded() -> None:
    """A structural bound: the pass runs on every result, so its cost is a contract.

    Asserted on the LIST rather than on a wall clock (see AGENTS.md, "Prefer a
    structural invariant to a numeric one"): the number of spellings per value
    is what makes the pass bounded, and a family added later without a bound
    fails here rather than in a review conversation about CPU.
    """
    forms = redaction_shapes.credential_forms(SPELLED_VALUE)
    assert len(forms) <= 24, f"the policy grew to {len(forms)} spellings per value"
    assert len(set(forms)) == len(forms), "a duplicated spelling costs a whole-text search"
    assert forms == tuple(sorted(forms, key=len, reverse=True)), "longest first"
    # A longer value's escaped form is the widest term in the hold window, and a
    # caller sizes its window from this — so it must be derived, not guessed.
    assert redaction_shapes.longest_redaction_form([SPELLED_VALUE]) == max(len(f) for f in forms)


@pytest.mark.parametrize("value_label,value", SPELLED_SWEEP_VALUES)
@pytest.mark.parametrize("label", sorted(_spellings(SPELLED_VALUE)))
def test_the_stream_masker_masks_a_spelling_split_at_every_offset(
    value_label: str, value: str, label: str
) -> None:
    """The chunk-boundary hole, swept at every split point rather than sampled.

    A window-sized hold is a claim about what can straddle a cut, so a test that
    tried three offsets would pass with a window that happens to be long enough
    for those three. Swept exhaustively, for every family, because the hold is
    sized from the WIDEST spelling while the leak happens at the narrowest cut —
    and over THREE VALUES, because a family that is the verbatim string for an
    alphanumeric value (every percent and JSON spelling, by dedupe) is not
    actually exercised by it, and because a multi-line value carries a line
    terminator INSIDE the spelling, which is the case that got past the
    line-oriented release point.
    """
    spelling = _spellings(value)[label]
    payload = f"prefix {spelling} suffix\n"
    for offset in range(len(payload) + 1):
        masker = redaction_shapes.StreamMasker([value])
        published = masker.push(payload[:offset]) + masker.push(payload[offset:])
        published += masker.push("", final=True)
        assert spelling not in published, f"{value_label}/{label} leaked at {offset}"
        assert REDACTION_MARKER in published, f"{value_label}/{label} unmasked at {offset}"


def test_the_stream_masker_delays_nothing_when_no_value_is_registered() -> None:
    """The window is sized from the value set, so an empty set costs no latency."""
    masker = redaction_shapes.StreamMasker([])
    assert masker.push("a line with no terminator") == "a line with no terminator"
    assert masker.withheld == 0


def test_the_pipe_does_not_rebuild_its_spellings_when_the_values_are_unchanged() -> None:
    """F5: the per-read cost of the policy, pinned structurally.

    ``refresh`` runs once per 64 KiB read, and rebuilding every value's spelling
    list there is real work — measured at ~21 µs for one ordinary secret before
    this, and tens of ms for an oversized value, per read, for as long as the
    value stays registered. The list is a pure function of the value set, so an
    unchanged set must not recompute it: asserted on the object identity of the
    list rather than on a wall clock (AGENTS.md, "Prefer a structural invariant
    to a numeric one"), which also survives a slower or faster host.
    """
    redactor = builtin._PipeRedactor([SPELLED_VALUE])
    first = redactor.forms
    redactor.refresh([SPELLED_VALUE])
    redactor.refresh([SPELLED_VALUE, SPELLED_VALUE])
    assert redactor.forms is first, "an unchanged value set rebuilt the spelling list"
    redactor.refresh([SPELLED_VALUE, "additional-credential-9931"])
    assert redactor.forms is not first, "a widened value set must re-derive the list"
    assert any("additional-credential-9931" in form for form in redactor.forms)


def test_a_non_string_entry_is_skipped_rather_than_raised_on() -> None:
    """F6: the docstring's promise, which the code did not keep.

    ``sorted(..., key=len)`` applies ``len`` while it builds the list, so a
    truthy non-``str`` entry raised ``TypeError`` from inside the mask — the one
    failure a redaction pass must never have, because it turns a tool result
    into a tool crash. The filter now lives in the generator.

    The calls below are deliberately OFF-CONTRACT (the signature is
    ``Iterable[Optional[str]]``), which is the point: the list is built by a
    caller this module cannot see, and a bug in that builder is what the runtime
    guard is for. ``cast`` rather than a widened signature, so the contract stays
    meaningful for the callers the type checker actually protects.
    """
    assert redaction_shapes.scrub_values("ordinary text", cast("list[Any]", [123])) == (
        "ordinary text"
    )
    assert redaction_shapes.scrub_values("ordinary text", cast("list[Any]", [None, b"bytes"])) == (
        "ordinary text"
    )
    assert redaction_shapes.scrub_values("text", [""]) == "text"
    assert redaction_shapes.credential_forms("") == ()


def test_the_straddle_search_finds_only_a_form_that_spans_the_cut() -> None:
    """The cut rule's search, on its own — it is shared by both chunked surfaces.

    A one-character or empty form cannot straddle a position, and a form that
    ends exactly AT the cut is fully released (nothing is split by it), so only a
    form that begins strictly before the cut and ends strictly after it may move
    the cut back.
    """
    find = redaction_shapes.straddling_form_start
    assert find("xxABCxx", 4, ["ABC"]) == 2
    assert find("xxABCxx", 2, ["ABC"]) == -1  # ends exactly at the cut: not split
    assert find("xxABCxx", 6, ["ABC"]) == -1  # starts after the cut
    assert find("ABC", 1, ["A"]) == -1  # a one-character form cannot straddle
    assert find("", 0, ["ABC"]) == -1
    assert find("abcabc", 4, ["abc"]) == 3  # the LATER occurrence straddles


def test_a_transformed_spelling_split_across_feeds_is_still_masked_in_the_pipe() -> None:
    """The bash pipe filter's cut rule, over every family, every value, every offset.

    The pipe already held back for a verbatim value; a spelling is LONGER than
    the value it comes from (the escaped form is four characters per byte), so
    the cut could land inside one and publish it in two unmasked halves — in the
    live view, which is the one surface no later pass re-reads. Swept per family
    rather than once per value, so a family added to the policy is swept here the
    day it is added.
    """
    for value_label, value in SPELLED_SWEEP_VALUES:
        for label, spelling in _spellings(value).items():
            payload = f"before {spelling} after\n".encode()
            for offset in range(len(payload) + 1):
                redactor = builtin._PipeRedactor([value])
                published = redactor.feed(payload[:offset]) + redactor.feed(payload[offset:])
                published += redactor.feed(b"", final=True)
                assert (
                    spelling.encode() not in published
                ), f"{value_label}/{label} leaked in the stream when split at {offset}"


@pytest.mark.parametrize("value_label,value", SPELLED_SWEEP_VALUES)
def test_a_value_whose_spelling_carries_a_line_terminator_is_not_released_a_line_at_a_time(
    value_label: str, value: str
) -> None:
    """F1/Q1: the line rule alone is not a guarantee, and this is the proof.

    The release point publishes every complete LINE, which is decidable only for
    a spelling that cannot CONTAIN a line terminator. A registered multi-line
    value (a pretty-printed service-account JSON, a multi-line ``.env``) and the
    ``\\n``-joined spelling both carry one, so a line-aligned writer made each of
    the value's own lines look like a decidable prefix and the value was published
    line by line into the live card and the job's peek tail — the one surface
    nothing re-reads, so no later pass can repair it: a LINE is not one of the
    enumerated spellings.

    Fed every split point rather than line-aligned or byte-aligned samples, and
    read BEFORE the stream ends: that is the surface the defect was measured on
    (the live card and the peekable job tail while the command runs), and the
    window's whole job is to hold a partial spelling back until it is complete.
    The completed stream is checked in the same loop as the no-regression half.
    """
    spellings = (("the value itself", value), ("the newline-spread spelling", "\n".join(value)))
    for spelling_label, spelling in spellings:
        raw = spelling.encode()
        for split in range(1, len(raw)):
            redactor = builtin._PipeRedactor([value])
            live = redactor.feed(raw[:split]).decode()
            where = f"{value_label}/{spelling_label} split at {split}"
            assert spelling not in live, f"{where}: the spelling painted live"
            assert value not in live, f"{where}: the value painted live"
            for line in value.splitlines():
                assert line not in live, f"{where}: a value line painted live"
            completed = live + redactor.feed(raw[split:]).decode()
            completed += redactor.feed(b"", final=True).decode()
            assert spelling not in completed, f"{where}: the completed stream published it"
            assert value not in completed, f"{where}: the completed stream published the value"


@pytest.mark.parametrize("chunk", [7, 64, 333, 4096])
def test_the_spelling_window_floor_does_not_close_an_open_key_block(chunk: int) -> None:
    """The floor above composed with the PEM line loop: a registered value must not
    make an unrelated key block publish its body.

    ``len(text) - hold`` is an arbitrary offset, so a floor applied as-is cut
    mid-line in the ordinary case, where every release used to end on a line. The
    short fragment it left at the START of the next release (``+Q\\n``) is a line
    ``_mask_open_key_block`` reads as prose, so the block CLOSED on it and the rest
    of the body went out raw — measured when this change was folded onto the
    linear-PEM and unterminated-block work: 8 of 34 streams leaked, up to 1,873 of
    2,000 body lines, with one 26-character value registered, against 0 without
    one. The floor now retreats to a line boundary. Uses the PEM section's
    armour helpers below (built from parts; see ``_pem_grammar_is_live``).
    """
    _pem_grammar_is_live()
    stream = ("preamble line\n" + _PEM_HEADER + _body_lines(400) + _PEM_END + "after\n").encode()
    redactor = builtin._PipeRedactor(["SYNTH-" + "q" * 20])
    assert redactor.hold > 0, "no window is held, so this proves nothing"
    published = b"".join(
        redactor.feed(stream[i : i + chunk]) for i in range(0, len(stream), chunk)
    ) + redactor.feed(b"", final=True)
    leaked = _published_body_lines(published.decode())
    assert leaked == [], f"{len(leaked)} body lines published at {chunk}-byte reads"


@pytest.mark.parametrize("terminated", [True, False], ids=["with-end", "unterminated"])
def test_a_body_line_wider_than_the_cap_does_not_close_an_open_key_block(
    terminated: bool,
) -> None:
    """Round-2 review R2-1: the floor's line retreat is bounded by the cap (memory
    must not depend on what the child prints), so on an UNWRAPPED body line — one
    wider than ``_PIPE_DEFERRAL_LIMIT``, which ``pem_body_line`` accepts — the floor
    still cut mid-line, and the few characters it left at the start of the next
    release were a "line" the block loop read as prose. The block closed and every
    following body line went out raw: 20 of 20 at most widths in this sweep with a
    value registered, 0 with none, on the head before the start-side fragment rule.

    The widths sweep the floor's offset across the line's last characters (16
    consecutive widths put the cut at every fragment length below the body floor)
    and the 7-byte read is a paced writer; the line is built from the base64
    alphabet so it is body-shaped at any width.
    """
    _pem_grammar_is_live()
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    tail = _PEM_END + "after\n" if terminated else ""
    for width in range(builtin._PIPE_DEFERRAL_LIMIT + 1, builtin._PIPE_DEFERRAL_LIMIT + 17):
        wide = (alphabet * (width // len(alphabet) + 1))[:width]
        stream = ("pre\n" + _PEM_HEADER + wide + "\n" + _body_lines(20) + tail).encode()
        redactor = builtin._PipeRedactor(["SYNTH-" + "q" * 20])
        assert redactor.hold > 0, "no window is held, so this proves nothing"
        published = b"".join(
            redactor.feed(stream[i : i + 7]) for i in range(0, len(stream), 7)
        ) + redactor.feed(b"", final=True)
        text = published.decode()
        leaked = _published_body_lines(text)
        assert leaked == [], f"width {width}: {len(leaked)} body lines published"
        assert wide not in text, f"width {width}: the wide body line published"


@pytest.mark.parametrize("value_length", [12, 20, 27, 49])
def test_a_cut_inside_a_crlf_pair_does_not_close_an_open_key_block(value_length: int) -> None:
    """Round-2 review R2-1's CRLF cell: a cut between ``\\r`` and ``\\n`` hands the
    next release a lone ``\\n``, an empty line the block loop reads as prose. On
    the head before the start-side fragment rule a CRLF block at 333-byte reads
    published 7, 42, 31 and 44 body lines for these value lengths (the hold moves
    the floor, so the length picks the alignment), and 0 with no value.
    """
    _pem_grammar_is_live()
    stream = (
        "pre\r\n"
        + _PEM_HEADER.replace("\n", "\r\n")
        + _body_lines(200).replace("\n", "\r\n")
        + _PEM_END.replace("\n", "\r\n")
        + "after\r\n"
    ).encode()
    redactor = builtin._PipeRedactor(["SYNTH-" + "q" * (value_length - 6)])
    assert redactor.hold > 0, "no window is held, so this proves nothing"
    published = b"".join(
        redactor.feed(stream[i : i + 333]) for i in range(0, len(stream), 333)
    ) + redactor.feed(b"", final=True)
    leaked = _published_body_lines(published.decode())
    assert leaked == [], f"{len(leaked)} body lines published"
    assert published.decode().endswith("after\r\n"), "the stream's tail was not released"


#: The RFC 1421 header lines a legacy-encrypted PEM carries between its armour and
#: its body (``ssh-keygen -m PEM -N …``, ``openssl rsa -traditional -des3``). Each is
#: PROSE to the body grammar, and that is the point: they close the open-block state.
_LEGACY_PEM_HEADERS = "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0A1B2C3D4E5F6071\n\n"


@pytest.mark.parametrize(
    "block_headers", [_LEGACY_PEM_HEADERS, "\n"], ids=["legacy-encrypted", "blank-separator"]
)
def test_the_window_floor_does_not_split_a_whole_block_under_the_cap(block_headers: str) -> None:
    """Round-3 review R3-1 / QA round-2 Q2-1: the floor must not cut INTO a complete
    block that fits the cap, because main holds that block whole.

    Once END is in the buffer the floor (``len(text) - hold``) lands inside the
    block, the first release carries the header and a non-body line that closes the
    open-block state, and the held tail (body lines + END, with no header in front
    of it for the table to match) goes out raw. Read BEFORE end of stream, because
    that is the live card and the ``jobs(op='peek')`` tail — the surface the loop's
    output hook never repairs; the settled result was clean on every tree. On the
    head before the fix: 2 body lines at 7- and 4,096-byte reads and at every
    two-chunk split offset that leaves the block whole in the second read, for this
    26-character UNRELATED value; 0 with no value and 0 on main.
    """
    _pem_grammar_is_live()
    # Output AFTER the block, longer than the hold, so the held tail is pushed out by
    # an ordinary release while the command still runs — with only a short trailing
    # line it would ride the final release instead, and a live-only assertion would
    # pass on the unfixed head.
    trailer = "".join(f"post line {index:02d} of ordinary output\n" for index in range(8))
    stream = ("pre\n" + _PEM_HEADER + block_headers + _body_lines(26) + _PEM_END + trailer).encode()
    assert len(stream) < builtin._PIPE_DEFERRAL_LIMIT, "the block must fit the cap"

    def published_after(parts: list[bytes]) -> tuple[str, str]:
        redactor = builtin._PipeRedactor(["SYNTH-" + "q" * 20])
        assert redactor.hold > 0, "no window is held, so this proves nothing"
        assert redactor.hold < len(trailer), "the trailer must push the held tail out live"
        live = b"".join(redactor.feed(part) for part in parts)
        settled = live + redactor.feed(b"", final=True)
        assert settled.decode().endswith(trailer), "the stream's tail was not released"
        return live.decode(), settled.decode()

    for chunk in (7, 4096):
        parts = [stream[i : i + chunk] for i in range(0, len(stream), chunk)]
        live, settled = published_after(parts)
        leaked = _published_body_lines(live)
        assert leaked == [], f"{len(leaked)} body lines published live at {chunk}-byte reads"
        assert _published_body_lines(settled) == [], f"body lines in the tail at {chunk}"
    leaking = [
        split
        for split in range(1, len(stream))
        if _published_body_lines(published_after([stream[:split], stream[split:]])[0])
    ]
    assert leaking == [], f"{len(leaking)} of {len(stream) - 1} split offsets published body lines"


# --- the store: containment, and the incident path ---------------------------


def test_a_matched_shape_value_is_registered_for_the_rest_of_the_session() -> None:
    """Containment: the credential is masked even in a form the table has no rule for.

    The DSN's password is matched once by a shape; registering it means the
    exact-value pass (which runs first) catches the same secret quoted alone or
    concatenated into something else later in the session.
    """
    store = VariableStore(cwd=".")
    assert store.redact(SENTINEL) != SENTINEL
    assert "sh4pedSentinelPw" in store.redaction_values()
    assert store.redact("the password is sh4pedSentinelPw, plainly") == (
        f"the password is {REDACTION_MARKER}, plainly"
    )


def test_a_registered_shape_value_is_never_readable() -> None:
    """Registering for SCRUBBING must not make a value readable or injectable."""
    store = VariableStore(cwd=".")
    store.redact(SENTINEL)
    assert "sh4pedSentinelPw" not in store.credential_names()
    assert "sh4pedSentinelPw" not in store.credential_env().values()
    with pytest.raises(KeyError):
        store.read("sh4pedSentinelPw")


def test_a_contained_hit_is_not_an_incident_and_is_still_contained() -> None:
    """The operator's rule, both halves, in one test because they are one pair.

    "As long as something wasn't actually leaked to the transcript we shouldn't get
    a session incident indicated anywhere": a value masked WHOLE files nothing at
    all. The second claim is the one that must NOT move with it — the hit is still
    registered for containment, so the same secret in a spelling the table has no
    rule for is masked later in the session. The incident is the INDICATOR; the
    registration is the PROTECTION, and only the indicator was asked to go.
    """
    session = _session()
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    text = session._redact_tool_result_text(SENTINEL)
    assert SENTINEL_FRAGMENT not in text, "the value stopped being masked"
    assert session._pending_shape_incidents == [], "a contained hit filed an incident"
    # The protection, exercised through the shipped hook rather than the store: the
    # value comes back in a form the shape table has no rule for.
    later = session._redact_tool_result_text(f"prefix {SENTINEL_FRAGMENT} suffix")
    assert SENTINEL_FRAGMENT not in later, "the masked value was not registered"


def test_the_incident_names_the_tool_and_carries_no_value() -> None:
    """The notice must be actionable and must not be the next place the value lands."""
    from local_operator.incidents import format_shape_incident_message

    text = format_shape_incident_message("bash", ["dsn-password"], "kubectl exec api -- env")
    assert "bash" in text
    assert "dsn-password" in text
    assert "rotate" in text
    assert "sh4pedSentinelPw" not in text


def test_an_exposed_hit_is_one_queued_report_per_tool_and_shape_set() -> None:
    """A command that echoes the same credential ten times is still one fact.

    Driven with the EXPOSED case, which is the only one that reaches the queue: the
    dedupe still has to work for the report the queue carries, even though nothing
    downstream of the queue is written any more (2026-09-27). The queue is the
    instrument, so this is the control that proves the pass still detects — the
    absence assertions elsewhere would pass on a session that never ran it.
    """
    session = _session()
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    for _ in range(5):
        session._redact_tool_result_text(_exposed_text())
    assert [flag for _t, _l, _s, flag in session._pending_shape_incidents] == [True]


@pytest.mark.asyncio
async def test_the_queued_incident_reaches_no_transcript_row(tmp_path: Path) -> None:
    """A queued EXPOSURE reaches no operator surface either — the row is GONE.

    INVERTED from the pin that used to assert the opposite (2026-09-27): the row
    once reached the transcript on the operator's surface only, and the operator
    ruled that surface noise — "Remove the operator-facing information too, it's
    false positive so it would confuse users." Driven with the EXPOSED case, which
    is the one that used to file, so this fails if only the contained path was
    silenced: an exposure still reaches the QUEUE (asserted, so the run is live
    rather than a no-op) and still writes nothing.

    The MODEL half of the split is ``test_the_queued_incident_never_reaches_the_model``
    below, and it still passes because the record keeps its own excluded type
    even though it is no longer produced.
    """
    session = Session(
        model=ModelSpec(provider="test", model_id="unit-model", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(tmp_path / "incident"),
        system_blocks_provider=lambda *_a: [],
        yolo=True,
        cwd=str(tmp_path),
        variables=VariableStore(cwd=str(tmp_path)),
    )
    session._redact_tool_result_text(_exposed_text())
    # The instrument is not dead: the exposure really did reach the queue, so the
    # absence below cannot mean the pass never ran.
    assert [flag for _t, _l, _s, flag in session._pending_shape_incidents] == [True]
    await session._flush_shape_incidents()

    transcript = tmp_path / "incident" / "transcript.jsonl"
    body = transcript.read_text() if transcript.exists() else ""
    assert "session_credential_redaction" not in body, "an exposure was journaled"
    assert "rotate" not in body, "an exposure still demanded a rotation on disk"


@pytest.mark.asyncio
async def test_the_queued_incident_never_reaches_the_model(tmp_path: Path) -> None:
    """The model-side half of the split, asserted on the RENDER — not the journal.

    Measured live before this change: 1,493 unnamed credential notices across
    1,080 sessions were injected as user turns, plus the named ones, so agents
    and their subagents were being told about a value the guard had already
    masked out of the text they received. The record now carries
    ``session_credential_redaction``, a type the renderer's allow-list excludes.

    **Asserted on the render output rather than on a journal row**, because that is
    the surface the defect was on: a journal assertion would pass while the
    renderer still injected, which is exactly the state the old tests pinned in the
    wrong direction. The exclusion is exercised on BOTH call sites, because they
    are different code paths:

    * the LIVE context render (``_render_history`` over a context that CARRIES a
      record of this type), which is every subsequent request, and
    * the RESUME replay (``Transcript.build_llm_history`` rehydrates a persisted
      row, then the same renderer runs over it), which is the half a live-only
      test would miss.

    THE RECORD IS BUILT DIRECTLY RATHER THAN PRODUCED (2026-09-27). It used to be
    written by ``journal_shape_incident``; that emitter is now silent by the
    operator's ruling, so a test that produced it through the session would assert
    nothing about an already-stored row. What the renderer's EXCLUSION protects is
    exactly the STORED row — a transcript written before the retirement, replayed
    on resume — so the record is placed in the live context and on disk the way
    such a transcript has it, which is the input the guard actually has to survive.
    """
    session = Session(
        model=ModelSpec(provider="test", model_id="unit-model", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(tmp_path / "incident"),
        system_blocks_provider=lambda *_a: [],
        yolo=True,
        cwd=str(tmp_path),
        variables=VariableStore(cwd=str(tmp_path)),
    )
    # The STORED record, exactly as an older build left it: text from the same
    # formatter, on the record's own type, written to the transcript the resume
    # path reads and parked in the live context the render path walks.
    from local_operator.incidents import format_shape_incident_message

    stored = CustomMessage(
        custom_type="session_credential_redaction",
        attribution="system",
        details={
            "text": format_shape_incident_message("bash", ["dsn-password"], "cmd"),
            "tool": "bash",
            "shapes": ["dsn-password"],
            "summary": "cmd",
            "reached_model": True,
        },
    )
    session._context.messages.append(stored)
    await session._transcript.append_message(stored, preserve_mtime=True)

    # The instrument is not dead: the record really is in the context and on disk
    # the renderer is about to be handed, so an empty render cannot mean "nothing
    # was ever stored". ``isinstance`` rather than a ``getattr`` comparison: the
    # context holds ``Message``s too, and only a ``CustomMessage`` carries
    # ``details``.
    parked = [
        message
        for message in session._context.messages
        if isinstance(message, CustomMessage)
        and message.custom_type == "session_credential_redaction"
    ]
    assert parked, "the stored notice is not in the live context, so the render proves nothing"
    assert "rotate" in str(parked[-1].details.get("text", ""))

    # 1. The LIVE render: the notice is dropped as bookkeeping, like every other
    #    allow-list miss, and nothing of its wording is anywhere in the request.
    live = _default_convert_to_llm(list(session._context.messages))
    live_text = "\n".join(str(getattr(message, "text", "")) for message in live)
    assert "[credential redaction]" not in live_text, live_text
    assert "rotate it" not in live_text
    assert not any(
        getattr(message, "custom_type", None) == "session_credential_redaction" for message in live
    ), "the credential-redaction record was rendered into the model's context"

    # 2. The RESUME replay: the same exclusion, through the persisted row.
    resumed = _default_convert_to_llm(Transcript(tmp_path / "incident").build_llm_history())
    resumed_text = "\n".join(str(getattr(message, "text", "")) for message in resumed)
    assert "[credential redaction]" not in resumed_text, resumed_text
    assert "rotate it" not in resumed_text
    assert not any(
        getattr(message, "custom_type", None) == "session_credential_redaction"
        for message in resumed
    ), "the stored record was rendered into the model's context on resume"


def test_the_tool_identity_travels_with_the_redaction() -> None:
    """The hook is called with text alone; the identity rides the contextvar."""
    assert current_tool_source() == ("", "")
    with tool_source("bash", {"command": "kubectl exec api -- env"}):
        assert current_tool_source() == ("bash", "kubectl exec api -- env")
    assert current_tool_source() == ("", "")


def test_the_argument_summary_is_bounded_and_scrubbed() -> None:
    """The summary is stored in a transcript, so it cannot carry a credential."""
    summary = summarize_arguments({"command": f"mysql -phunter2hunter2 {SENTINEL}"})
    assert "sh4pedSentinelPw" not in summary
    assert len(summarize_arguments({"command": "x" * 5000})) <= 200
    assert summarize_arguments(None) == ""
    assert summarize_arguments({"unknown": 1}) == '{"unknown": 1}'


# --- journaled / replayed tool-call arguments --------------------------------


def test_the_executed_command_is_unchanged_while_the_journaled_copy_is_scrubbed() -> None:
    """Both halves of the seam, and this is the pair that has to hold together.

    Scrubbing the arguments the executor reads would change the command; leaving
    them alone in the copy history persists and replays is what put a credential
    in the transcript even though the RESULT of the call was masked.
    """
    from local_operator.harness.loop import _scrub_history_arguments

    command = "mysql -u root -pSuperSecret1 -e 'select 1'"
    original = Message(
        role="assistant",
        content=[TextContent(text="")],
        tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": command})],
    )
    stored = _scrub_history_arguments(original, scrub_secrets)

    assert isinstance(stored, Message)
    assert original.tool_calls[0].arguments["command"] == command
    assert stored.tool_calls[0].arguments["command"] != command
    assert "SuperSecret1" not in stored.tool_calls[0].arguments["command"]
    assert stored is not original


def test_the_history_copy_is_the_same_object_when_nothing_changed() -> None:
    """Identity is load-bearing: the loop retracts a refused turn by identity."""
    from local_operator.harness.loop import _scrub_history_arguments

    message = Message(
        role="assistant",
        content=[TextContent(text="")],
        tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": "git status"})],
    )
    assert _scrub_history_arguments(message, scrub_secrets) is message
    assert _scrub_history_arguments(message, None) is message


def test_nested_argument_values_are_scrubbed_too() -> None:
    from local_operator.harness.loop import _scrub_history_arguments

    message = Message(
        role="assistant",
        content=[TextContent(text="")],
        tool_calls=[
            ToolCall(
                id="c1",
                name="bash",
                arguments={"command": "ok", "env": {"DSN": SENTINEL}, "list": [SENTINEL]},
                raw_arguments=json.dumps({"command": SENTINEL}),
            )
        ],
    )
    stored = _scrub_history_arguments(message, scrub_secrets)
    assert isinstance(stored, Message)
    assert "sh4pedSentinelPw" not in json.dumps(stored.model_dump(mode="json"))


def test_both_assistant_append_sites_route_through_the_history_copy() -> None:
    """A pin on the plumbing, because behaviour tests cannot see an append site
    the loop happens not to reach in a given scenario.

    Both sites that put an assistant turn into ``context.messages`` must build
    the stored copy first; a third one added without it is the regression this
    names.
    """
    source = (Path(__file__).resolve().parents[3] / "local_operator/harness/loop.py").read_text()
    appends = re.findall(
        r"context\.messages\.append\((\w+)\)\n\s*new_messages\.append\(\1\)", source
    )
    # The other pairs in that file are the loop's own notices; what must not
    # exist is an assistant turn appended RAW.
    assert "assistant" not in appends, appends
    assert appends.count("stored") == 2, appends


# --- the credential-printing CLI detector ------------------------------------


@pytest.mark.parametrize("case", DUMP_COMMAND_CASES, ids=lambda c: c.command[:44])
def test_the_dump_detector_matches_the_decision_table(case: Any) -> None:
    notice = credential_dump_notice(case.command)
    if case.fires:
        assert notice is not None, f"should have fired: {case.reason}"
        assert case.command.split()[0] not in ("",)
        assert "credential guard" in notice
    else:
        assert notice is None, f"should not have fired ({case.reason}): {notice}"


def test_the_notice_suggests_a_safer_form_without_repeating_the_command() -> None:
    notice = credential_dump_notice("kubectl exec -n backend-services api-0 -- env")
    assert notice is not None
    assert notice.count("\n") == 0, "the notice is ONE line in the result"
    assert "cut -d= -f1" in notice or "lop secret get" in notice


def test_the_notice_carries_no_value_from_the_command() -> None:
    notice = credential_dump_notice("env | grep MONGO_DSN")
    assert notice is not None
    assert "MONGO_DSN" not in notice.replace("NAME", "")


@pytest.mark.asyncio
async def test_a_credential_dumping_bash_result_carries_the_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notice on the real tool result, which is what the model reads."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    context = ToolContext(
        cwd=str(tmp_path), variables=VariableStore(cwd=str(tmp_path)), session_id="s"
    )
    result = await builtin.execute_bash(
        "bash-notice", {"command": "env"}, AbortSignal(), None, context
    )
    assert not result.is_error, result.text
    assert "credential guard" in result.text

    quiet = await builtin.execute_bash(
        "bash-quiet", {"command": "printenv PATH"}, AbortSignal(), None, context
    )
    assert "credential guard" not in quiet.text, "an ordinary command must not be nagged about"


# --- performance: no catastrophic backtracking -------------------------------


def _scrub_time(text: str) -> float:
    start = time.perf_counter()
    scrub_shapes(text)
    return time.perf_counter() - start


def test_the_shape_pass_is_linear_in_the_size_of_the_text() -> None:
    """A structural bound instead of a laptop-calibrated ceiling.

    The rules are context-anchored regexes, so the risk is a nested quantifier
    that backtracks exponentially on a near-miss (a long run of digits with no
    ``Bearer`` after it, say). An absolute millisecond budget measured here would
    be a number from a dev box and would flake on a loaded CI runner — AGENTS.md
    records three PRs lost to exactly that mistake. What holds anywhere is the
    RATIO: eight times the text must not cost far more than eight times the
    time. The 40x allowance is enormous on purpose: it catches exponential
    blowup, which is orders of magnitude, not a constant factor.
    """
    body = (
        "GET /v1/items?id=42 HTTP/1.1\n"
        "Bearer \n"
        "password: \n"
        "mongodb://host/db?\n"
        + "".join(
            f"line {index}: max_tokens=4096 api_key= value {index}\n" for index in range(2000)
        )
    )
    small = _scrub_time(body)
    large = _scrub_time(body * 8)
    # A floor keeps a sub-millisecond measurement from making the ratio noise.
    assert large <= max(small, 1e-4) * 40, f"shape pass looks super-linear: {small} -> {large}"


# --- the credential-printing detector: one bounded window, no unbounded run ------
#
# The dump table is a SECOND pattern table, on the same hot path, and the file rule
# in it was quadratic in the length of the line: an unbounded lazy gap followed by an
# unbounded ``[^\s]*`` makes the engine walk the rest of the line at every gap length.
# Measured on ``"head " + "x" * 140000``: 114.4 s of CPU for ONE ``search``, against
# 0.0009 s once both runs are bounded. Real commands reach 30,849 characters (p99
# 4.9 KB over 39,111 harvested commands), so the blowup was latent rather than live —
# and latent is not safe: the same class of unbounded run had frozen six sessions on
# this fleet hours earlier. The three tests below pin the cost three ways, none of
# them a stopwatch reading taken on this machine.


def _dump_cpu(command: str) -> float:
    """CPU seconds for one detection, best of three samples.

    ``process_time`` and not wall time, and the minimum of three and not one
    sample, for the reasons AGENTS.md records under "If you must measure, measure
    CPU, not wall time": a wall reading on this host conflates "the engine worked"
    with "the OS did not schedule this process" (measured there: 525-668 ms of
    apparent stall with the loop idle), and the minimum is the sample that saw the
    least of it. A single wall sample of a sub-millisecond call is noise — this test
    WAS written that way first and failed once in a full-tier run while passing
    alone, which is the flake the docstring above warns about.
    """
    best = float("inf")
    for _ in range(3):
        start = time.process_time()
        credential_dump_notice(command)
        best = min(best, time.process_time() - start)
    return best


#: Written to be the worst case for the OLD shape: a reading verb, then a long
#: separator-free run, and NO match in it, so every gap length and every path length
#: has to be tried before the search gives up. 8,000 characters is the size that
#: makes the arithmetic work in both directions: the pre-fix rule needs 0.58 s here
#: and 37 s at eight times the text (quadratic), while the fixed rule needs 14 ms and
#: 110 ms (linear) — so the 40x allowance sits between two numbers it cannot confuse,
#: and both are far above the clock's noise floor.
_PATHOLOGICAL_LINE = "head " * 1_600


def test_no_dump_rule_may_walk_a_long_line_super_linearly() -> None:
    """The RATIO, for the reason the shape pass's twin test carries.

    An absolute millisecond budget here would be a number off this host, and this
    host runs ~25 sibling sessions (AGENTS.md records three PRs lost to exactly that
    mistake). What holds anywhere is the ratio: eight times the text must not cost
    eight times the time per character. The 40x allowance is enormous on purpose —
    the regression it catches is quadratic, which is 64x at this size, and a constant
    factor is not it.
    """
    small = _dump_cpu(_PATHOLOGICAL_LINE)
    large = _dump_cpu(_PATHOLOGICAL_LINE * 8)
    assert large <= max(small, 1e-4) * 40, f"the dump rule looks super-linear: {small} -> {large}"


def test_the_file_rule_may_not_look_beyond_a_bounded_window() -> None:
    """The gap bound, pinned from both sides as behaviour rather than as constants.

    A credential filename has to be an argument OF the reading verb, which is what
    bounds the rule: ~90 characters out still fires (a path built through a loop
    variable, which is how one real harness command spelled it), while 5,000 does
    not. The far probe is the one the OLD rule failed — with an unbounded gap it
    matched a bare ``.pem`` five thousand characters away from the verb.
    """
    near = "head -c 200 " + "x" * 80 + "/key.pem"
    far = "head -c 200 " + "x" * 5_000 + "/key.pem"
    assert credential_dump_notice(near) is not None, "the window is too tight to be usable"
    assert credential_dump_notice(far) is None, "the rule walked past its own window"


def test_the_file_rule_is_written_without_an_unbounded_run() -> None:
    r"""A STRUCTURAL pin on the cost, independent of any measurement.

    The rule's own source is asserted to contain no unbounded quantifier, so the
    property cannot come back by an edit that looks innocent and measures fine on a
    short line: ``[^\n]*?`` and ``[^\s]*`` are exactly what made the search
    quadratic, and both are fixed-width now. Every other rule in the table is checked
    for the same reason it is cheap — its unbounded gap is followed by alternations
    that are literal-anchored, so a failing position costs a constant — which is why
    this pin is per-rule rather than over the table.
    """
    from local_operator.redaction_shapes import DUMP_SHAPES

    rule = next(shape for shape in DUMP_SHAPES if shape.label == "credential-file-read")
    source = rule.pattern.pattern
    assert "*" not in source, f"an unbounded ``*`` run is back: {source}"
    assert "+" not in source, f"an unbounded ``+`` run is back: {source}"
    assert "{" in source, "the bounds were removed rather than expressed"


# --- subagents ---------------------------------------------------------------
#
# The defect this module closes was found in a SUBAGENT's tool result, so the
# child path is not an afterthought: it is where a remote host's environment
# reaches a transcript. A subagent is a real ``Session`` built in-process
# (``harness/subagent.run_subagent``) that inherits the parent's ``VariableStore``
# and therefore the parent's ``redact_tool_result`` hook. This drives the real
# launch path and asserts on what the child actually WROTE.


async def _wait_for(predicate: Any, timeout: float = 20.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("timed out waiting for the child run")
        await asyncio.sleep(0.01)


class _ChildStream:
    """Serves the child's one tool call, then its final answer."""

    def __init__(self, command: str) -> None:
        self.command = command
        self.requests: list[Any] = []

    def __call__(self, request: Any, signal: Any = None) -> Any:
        self.requests.append(request)
        turn = len(self.requests)

        async def gen() -> Any:
            if turn == 1:
                yield StreamToolCallDelta(
                    index=0,
                    id="call-1",
                    name="bash",
                    argument_delta=json.dumps({"command": self.command}),
                )
                yield StreamEndEvent(stop_reason="toolUse")
            else:
                yield StreamTextDelta(delta="child done")
                yield StreamEndEvent(stop_reason="stop")

        return gen()


@pytest.mark.asyncio
async def test_a_subagents_transcript_never_carries_the_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child path, exercised end to end through the real launch machinery.

    ``run_subagent`` builds a child ``Session`` in-process with
    ``variables=parent_session._variables``, so the child's loop config is built
    from the same store — which is the claim this test checks by searching every
    transcript the child wrote rather than by reading that line of code.
    """
    from local_operator.tools.builtin import build_bash_tool

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    secret = SENTINEL
    child_stream = _ChildStream(f"echo {shlex.quote(f'MONGO_DSN={secret}')}")
    parent = Session(
        model=ModelSpec(provider="test", model_id="unit-model", context_window=10_000),
        stream_fn=child_stream,
        tools=[build_bash_tool()],
        transcript=Transcript(tmp_path / "parent"),
        system_blocks_provider=lambda: ["stable"],
        yolo=True,
        cwd=str(tmp_path),
        variables=VariableStore(cwd=str(tmp_path)),
    )

    job_id = parent._launch_subagent(label="sub", prompt="print the environment")
    assert isinstance(job_id, str) and job_id
    await _wait_for(lambda: (parent.jobs.get(job_id) or None) is not None)
    job = parent.jobs.get(job_id)
    await _wait_for(lambda: job is not None and job.status == "completed")

    transcripts = sorted(tmp_path.rglob("transcript.jsonl"))
    assert transcripts, "the child wrote no transcript — the harness is not exercising it"
    bodies = {path: path.read_text() for path in transcripts}
    for path, body in bodies.items():
        assert "sh4pedSentinelPw" not in body, f"the credential reached {path}"
    # And the command really ran: the masked value is what the child wrote. This is
    # the liveness evidence now that a contained hit files nothing at all — an
    # absence assertion alone could not tell "quiet" from "never exercised".
    assert any(REDACTION_MARKER in body for body in bodies.values())
    assert not any(
        "session_incident" in body for body in bodies.values()
    ), "a contained hit was reported"
    await parent.dispose()


# --- the review round that this file's guarantees are now pinned to ----------


def test_every_rule_that_fires_trips_the_gate() -> None:
    """Derive the gate requirement from the table, so a rule cannot lose its anchor.

    ``_SHAPE_ANCHORS`` gates the whole pass: text carrying none of the anchors
    skips the table entirely. A rule whose spelling has no anchor is therefore a
    rule that fires in ``_run_shapes`` and is skipped in the shipped path — which
    is exactly what happened to the `pk-`, `rk-`, `hf-` and `npm-` spellings of
    ``vendor-prefixed-token``, and the corpus could not see it because it had no
    ``-`` variant of those four prefixes.

    This test asks the question directly, per rule, using the corpus as the
    source of spellings: for every case a rule actually rewrites, the gate must
    be open for that case. A new prefix, a new alternation arm or a new rule
    without an anchor fails HERE.
    """
    from local_operator.redaction_shapes import CREDENTIAL_SHAPES, has_shape_anchor

    missing: dict[str, str] = {}
    for shape in CREDENTIAL_SHAPES:
        for case in POSITIVE_CASES:
            if _run_one_shape(shape, case.text) != case.text and not has_shape_anchor(case.text):
                missing.setdefault(shape.label, case.text)
    assert not missing, f"rules that fire on a case the gate skips: {missing}"


def _run_one_shape(shape: Any, text: str) -> str:
    from local_operator.redaction_shapes import _run_shapes

    return _run_shapes((shape,), text, [])


# --- the GitHub token family, one row per documented format ------------------


def test_the_github_token_family_covers_every_documented_format() -> None:
    """Every prefix GitHub documents masks WHOLE, and the dotted lookalikes do not.

    Why a table rather than one fixture: the ``ghs_`` stateless rollout
    (2026-04-27) is exactly how this control fails quietly — the legacy grammar
    stopped covering tokens that were still credentials, and nothing reddened
    because no case spelled the new format. A row per format is what makes the
    next one fail HERE; keep it in step with the corpus rows in
    ``credential_shape_corpus``.
    """
    tail36 = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    formats = {
        "ghp_ classic PAT": "ghp_" + tail36,
        "gho_ OAuth token": "gho_" + tail36,
        "ghu_ user-to-server token": "ghu_" + tail36,
        "ghs_ legacy installation token": "ghs_" + tail36,
        "ghs_ stateless installation token": GITHUB_STATELESS_TOKEN,
        "ghr_ refresh token": "ghr_" + tail36,
    }
    for label, value in formats.items():
        assert scrub_shapes(value) == REDACTION_MARKER, label
        # ...and inside the composed pass, with neighbours, nothing survives.
        assert value not in scrub_secrets("issued: " + value + " today"), label
    for label, text in {
        "a dotted artifact name": "ghs_2024_q3.release-notes",
        "segments below the JWT floor": (
            "ghs_1234567_release-candidate-notes.build-artifacts-2.production-logs"
        ),
    }.items():
        assert REDACTION_MARKER not in scrub_shapes(text), label


def test_every_notice_fits_one_narrow_card_row() -> None:
    """The advisory has to be READABLE, not merely correct.

    The notice lands in a result the operator reads through the tool card, which
    renders one row per line and ellipsises at the row width — 92 cells at a
    100-column frame. Measured before this budget existed: every one of the
    sixteen rules produced 120-282 cells, so the actionable half (the safer
    form, which is the point of the line) was behind an ellipsis at every width
    a terminal is used at. 88 leaves the card's own padding room.
    """
    from local_operator.redaction_shapes import DUMP_SHAPES

    probes = {
        "environment-dump": "env | sort",
        "named-variable-dump": "printenv MONGO_DSN",
        "kubectl-exec-env": "kubectl exec x -- env",
        "kubectl-secret-read": "kubectl get secret n -o yaml",
        "kubectl-secret-decode": "kubectl get secret n -o jsonpath='{.data.K}' | base64 -d",
        "docker-inspect": "docker inspect api",
        "docker-exec-env": "docker exec x env",
        "docker-compose-config": "docker compose config",
        "aws-secret-value": "aws secretsmanager get-secret-value --secret-id x",
        "aws-credentials-read": "aws sts get-session-token",
        "gcloud-token": "gcloud auth print-access-token",
        "github-auth-token": "gh auth token",
        "gitlab-auth-token": "glab auth status -t",
        "vault-read": "vault kv get secret/x",
        "heroku-config": "heroku config",
        "terraform-plan-json": "curl https://app.terraform.io/api/v2/plans/plan-x/json-output",
        "terraform-show-json": "terraform show -json plan.tfplan",
        "terraform-output": "terraform output",
        "npm-token-list": "npm token list",
        "credential-file-read": "cat ~/.netrc",
        "secret-cli-read": "op read op://vault/item/password",
        "git-add-credential-file": "git add .env",
    }
    assert set(probes) == {shape.label for shape in DUMP_SHAPES}, "a rule has no probe"
    for label, command in probes.items():
        notice = credential_dump_notice(command)
        assert notice, f"{label} did not fire on its own probe"
        assert len(notice) <= 88, f"{label} notice is {len(notice)} cells: {notice}"
        assert "`" in notice, f"{label} offers no copy-pasteable form"


@pytest.mark.asyncio
async def test_the_advisory_survives_a_long_result_and_is_not_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notice must not be the first thing the 40-line head crop drops.

    This used to pin the INSERT SPELLING — ``"parts.insert(1, notice)" in the
    module source`` — and round 2's Q5 fix broke it by computing the index from
    the exit-code line instead (the TIMEOUT head is inserted at 0 before the
    advisories, so a literal index put them ABOVE ``exit code:`` on that path).
    A source-text pin cannot tell a repositioned notice from an equivalent one,
    so it is a behavioural row now: a command that dumps a credential-shaped
    line and then hundreds of lines of output must still carry the notice inside
    the head window a card keeps, UNDER the exit code. That is the property the
    old assertion stood in for, and it fails for the reason that matters — the
    notice being at the tail — rather than on a rename.
    """
    from local_operator.harness.types import AbortSignal, ToolContext
    from local_operator.tools import builtin
    from local_operator.variables import VariableStore

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    context = ToolContext(
        cwd=str(tmp_path),
        variables=VariableStore(cwd=str(tmp_path)),
        session_id="advisory-head",
    )
    # ``env`` is credential-shaped, and the loop puts the notice's position under
    # the same crop a real 200-line result would.
    command = 'env; for i in $(seq 1 200); do echo "line $i of the report"; done'
    result = await builtin.execute_bash(
        "cred-long", {"command": command}, AbortSignal(), None, context
    )

    lines = result.text.splitlines()
    advisory = next((index for index, line in enumerate(lines) if "credential guard" in line), None)
    assert advisory is not None, result.text[:400]
    # Inside the head window, which is what "not the first thing dropped" means,
    # and below the exit code, so the shape is the same on every path.
    assert advisory < 5, lines[:8]
    assert lines[0].startswith("exit code: "), lines[:3]


def test_the_live_pending_text_matches_the_card() -> None:
    """The tool says "no output yet"; the card must say the same words.

    The live card asserted the SETTLED ``(empty)`` while bytes were arriving and
    the pipe was withholding them. The card owns the open-state wording, and the
    tool layer cannot import the TUI layer, so the two constants are kept in step
    here rather than by comment.
    """
    from local_operator.tools import builtin
    from local_operator.tui.widgets.tool_card import LIVE_HEADER_PENDING

    assert builtin._LIVE_PENDING_TEXT == LIVE_HEADER_PENDING


def test_a_hit_is_graded_before_it_is_announced() -> None:
    """Never announce a masking that did not happen.

    The containment row tells the operator a credential "was masked before you saw
    it", and the operator acts on that by NOT cleaning the copy up. A false
    all-clear is therefore worse than silence. This was live: a DSN password
    containing ``@`` was masked to the first ``@`` while the row promised the whole
    thing was gone.

    Under the current policy the surviving hit is not silent either: it is the one
    case that escalates (readable material in the model's context), while the
    withheld-claim-but-contained case — a truncated PEM — announces nothing at all.
    """
    from local_operator.redaction_shapes import ShapeHit, _only_fully_masked

    surviving = ShapeHit(
        label="credential-assignment", value="hunter2hunter2", window="hunter2hunter2"
    )
    kept = _only_fully_masked([surviving], "PASSWORD=hunter2hunter2")
    # KEPT for containment, flagged out of the notice: suppressing the claim is
    # the point, and refusing to register the value would give up the protection
    # the hit is worth (round 2, N2-4).
    assert len(kept) == 1 and kept[0].complete is False
    masked = ShapeHit(
        label="credential-assignment", value="hunter2hunter2", window="hunter2hunter2"
    )
    assert _only_fully_masked([masked], "PASSWORD=[redacted]") == [masked]

    # ...and the Q1 shape, end to end: a hit is reported ONLY because the whole
    # password is gone. No fragment of the value may survive the mask.
    scrubbed, hits = scrub_shapes_with_hits("MONGO_DSN=mongodb+srv://svc:p@ssw0rd@db.invalid/x")
    assert [hit.value for hit in hits] == ["p@ssw0rd"]
    for fragment in ("p@ssw0rd", "ssw0rd"):
        assert fragment not in scrubbed, scrubbed


@pytest.mark.parametrize(
    ("reached_model", "marker"),
    [(True, "rotate"), (False, "no exposure")],
    ids=["reached-the-model", "contained"],
)
@pytest.mark.asyncio
async def test_the_notice_emits_no_receipt_but_a_stored_row_still_replays(
    tmp_path: Path, reached_model: bool, marker: str
) -> None:
    """The LIVE half is inverted; the REPLAY half is unchanged, and that is the point.

    LIVE (inverted 2026-09-27): ``journal_shape_incident`` no longer emits an
    operator receipt — the operator's ruling — so an attached TUI gets nothing.
    Asserting only the absence would pass on a no-op, so the record's own presence
    is proven in the same run: the transcript row is written by the SAME call, so
    a row landing while no receipt fires is why the emitter is a proven no-op
    rather than a method that never ran.

    REPLAY (kept): a transcript written BEFORE that date still folds through the
    TUI's branch for this type, so the stored row still paints. That is what makes
    the retirement safe for old sessions, and it is the half a lazy deletion of
    the branch would break — hence it stays pinned, parametrised over both
    wordings the old records can carry.
    """
    from local_operator.harness.message_types import (
        SESSION_CREDENTIAL_REDACTION_MESSAGE_TYPE,
    )
    from local_operator.harness.types import NoticeEvent
    from local_operator.incidents import format_shape_incident_message

    session = Session(
        model=ModelSpec(provider="test", model_id="unit-model", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(tmp_path / "incident"),
        system_blocks_provider=lambda *_a: [],
        yolo=True,
        cwd=str(tmp_path),
        variables=VariableStore(cwd=str(tmp_path)),
    )
    events: list[Any] = []
    session.subscribe(events.append)
    await session.journal_shape_incident(
        "bash", ["dsn-password"], "kubectl exec api -- env", reached_model=reached_model
    )

    # LIVE: nothing is emitted, from either classification.
    assert not [
        event for event in events if isinstance(event, NoticeEvent)
    ], "the retired notice still emitted a live receipt"

    # REPLAY: a row written by an older build still folds to a painted row. Built
    # here from the same formatter the old emitter used, because that is exactly
    # the text an existing transcript carries.
    text = format_shape_incident_message(
        "bash", ["dsn-password"], "kubectl exec api -- env", reached_model=reached_model
    )
    assert marker in text, text
    rows = _fold_incident_row(SESSION_CREDENTIAL_REDACTION_MESSAGE_TYPE, text)
    assert rows, "the stored incident row folded to nothing"
    assert any(marker in row for row in rows)


def _fold_incident_row(custom_type: str, text: str) -> list[str]:
    """Fold one incident row through ``project_settled_rows`` and read the rows.

    The fold reads a lot of bookkeeping off its target; this stand-in answers
    every attribute it has not been given explicitly and records the BLOCKS,
    which is the only thing the incident branch is responsible for. Anything
    that must be a real dict or set is set here, because ``dict(...)`` and ``in``
    over a ``MagicMock`` would raise or lie.
    """
    from unittest.mock import MagicMock

    from local_operator.tui import session_presentation as presentation

    class _Target:
        def __init__(self) -> None:
            self.blocks: list[str] = []
            self._resume_results: dict[str, Any] = {}
            self._resume_mounted_ids: set[str] = set()
            self._live_wake_receipts: set[str] = set()
            self._live_peer_receipts: set[str] = set()
            self._replay_bang_pending: dict[str, Any] = {}
            self._block_sink: list[Any] = []

        def __getattr__(self, name: str) -> Any:
            value = MagicMock()
            setattr(self, name, value)
            return value

        def _append_block(self, block: Any, **_kwargs: Any) -> None:
            # ``NoticeBlock`` keeps its text on ``_text``; ``.text`` is a method.
            self.blocks.append(str(getattr(block, "_text", "") or type(block).__name__))

    target = _Target()
    message = CustomMessage(
        custom_type=custom_type,
        attribution="system",
        details={"text": text},
    )
    # The double answers the protocol dynamically (see ``__getattr__`` above), so
    # the cast is what tells the type checker what the runtime already knows.
    presentation.project_settled_rows(cast(Any, target), [message], fold_width=80)
    return target.blocks


#: The rules whose value class can still stop at a quote INJECTED INSIDE the token,
#: with the measured number of corpus cases that expose it. The invariant below is
#: the property this PR exists to hold — **a mask is all of the credential or none of
#: it, never a prefix with the remainder readable** — and it holds for the whole
#: table except these. They are FROZEN, not excused: a new rule that joins this set,
#: or a change that makes any of them worse, fails the test (`..._ratchet_...` below).
#:
#: Why each remaining rule is allowed to stand:
#:
#: * ``pem-private-key`` / ``gcp-service-account-key`` — a quote can only land inside a
#:   PEM dash-run or a base64 body in this measurement, and NEITHER ALPHABET CONTAINS
#:   ONE: a PEM header is dashes, spaces and capitals (`-----BEGIN RSA PRIVATE KEY-----`)
#:   and a PEM body is base64 (`A-Za-z0-9+/=`). A quote inside either cannot occur in
#:   real output, so these two counts are the synthetic case only — the proof, not a
#:   claim that the rule is right.
#: * ``credential-url-value`` — the matched value is a whole URL: the password inside it
#:   IS masked, and what survives is the host and path, which stay readable BY DESIGN
#:   (the operator needs to see which endpoint was called). Not secret material.
_PARTIAL_MASK_RESIDUAL = {
    # The two PEM/body classes are the SYNTHETIC case only, and the proof is the
    # same one: the quote is injected INSIDE the fixed marker phrase (`-----B'EGIN
    # RSA PRIVATE KEY-----`) or inside a PEM body, and NEITHER ALPHABET CONTAINS A
    # QUOTE — a PEM header is dashes, spaces and capitals, and a body is base64
    # (`A-Za-z0-9+/=`). A quote cannot occur there in real output, which is why
    # these counts are allowed to stand rather than fixed.
    # `credential-url-value` is NOT this case — its value class is a whole URL and
    # DOES contain a quote — and it has its own reason in the bullet above (the
    # password inside it IS masked; the host and path stay readable BY DESIGN).
    # Splitting the two was a correction: this comment used to claim all three
    # classes rested on the alphabet argument we could not make for the third
    # (agent review R2, finding 4).
    #
    # The numbers fall as real fixes land and must be updated in the SAME commit as
    # the fix that moves them (the ratchet asserts exact equality): `pem-private-key`
    # 152 → 89 and `gcp-service-account-key` 44 → 0 came from masking an anchored
    # value to its closing quote (M6-1), and `gcp-service-account-value` entered at 22
    # with that mask.
    # Re-measured after requiring the closing quote on the anchored rule: the counts
    # moved (pem 89 → 119, value 22 → 42) because a truncated value now falls through to
    # the line rules, which mask the marker and expose the same synthetic quote-in-marker
    # case. They still all fall in the "a quote cannot occur here in real output" class.
    "pem-private-key": 119,
    "gcp-service-account-value": 42,
    "credential-url-value": 10,
}


def _readable_fragments(value: str) -> set[str]:
    """Every six-character window of a credential — what must not survive a mask."""
    return {value[i : i + 6] for i in range(0, len(value) - 5)}


def _partial_masks(text: str) -> list[tuple[str, str, str]]:
    """Quote insertions inside a credential that leave a readable fragment.

    Two exclusions keep the measurement SOUND rather than merely loud: a fragment of
    the redaction marker itself is not a credential, and a fragment that is readable
    in the unmodified text was never the mask's to remove (the same credential can
    appear twice and only one occurrence may be in scope). Without them the sweep
    reported the marker's own letters and a URL's host as leaks.
    """
    import local_operator.redaction_shapes as rs

    baseline = rs.scrub_shapes(text)
    _, hits = rs.scrub_shapes_with_hits(text)
    found: list[tuple[str, str, str]] = []
    for hit in hits:
        value = hit.value
        if len(value) < 6 or rs.REDACTION_MARKER in value:
            continue
        already = {f for f in _readable_fragments(value) if f in baseline}
        for quote in ("'", '"'):
            for pos in range(1, len(value)):
                variant_value = value[:pos] + quote + value[pos:]
                variant = text.replace(value, variant_value, 1)
                masked = rs.scrub_shapes(variant)
                fragments = _readable_fragments(variant_value)
                surviving = {
                    f
                    for f in fragments
                    if f in masked and f not in already and rs.REDACTION_MARKER not in f
                }
                # A PROPER SUBSET surviving is the failure. All of it surviving means
                # the rule never saw the credential (legal); none of it is the
                # invariant holding.
                if surviving and len(surviving) < len(fragments):
                    found.append((hit.label, variant, masked))
    return found


def test_a_quote_inside_a_credential_never_leaves_a_readable_fragment() -> None:
    """THE INVARIANT: a mask covers the whole credential or none of it.

    Measured by inserting ``'`` and ``"`` at every position inside every credential
    the corpus masks, then checking that no 6-character fragment of the credential is
    readable afterwards. A masked prefix beside a readable tail is worse than no mask
    at all, because the notice tells the operator the credential was contained.

    The residual set above is the part of the table the closure does not reach yet;
    the assertion on it is what stops the class recurring silently — a rule that
    regresses, or a new one that joins the set, reds this test.
    """
    residual = set(_PARTIAL_MASK_RESIDUAL)
    failures: list[str] = []
    for case in POSITIVE_CASES:
        offenders = _partial_masks(case.text)
        labels = {label for label, _, _ in offenders}
        unexpected = labels - residual
        if unexpected:
            failures.append(
                f"[{case.reason}] {sorted(unexpected)} published a readable fragment of a "
                f"credential whose mask stopped at a quote; first: {offenders[0][1][:80]!r} -> "
                f"{offenders[0][2][:80]!r}"
            )
    assert not failures, "\n".join(failures)


def test_the_partial_mask_ratchet_only_ever_tightens() -> None:
    """The frozen counts are an EXACT ceiling, in both directions.

    A number that RISES fails — a regression, or a rule that joined the class
    undeclared. A number that FALLS also fails, because a fall that nobody records
    is a fix nobody can see: it must come with the code change that caused it and an
    update to the frozen table in the same commit (red before, green after). That is
    what makes this a ratchet rather than a floor.

    SCOPE, stated because the measurement is corpus-scoped and not universal: this
    covers the cases in `POSITIVE_CASES` only. A rule the corpus does not exercise
    with a credential is not measured here, and the corpus is the specification for
    what must be masked — a case added to the corpus can only tighten this test.
    """
    measured: dict[str, int] = {}
    for case in POSITIVE_CASES:
        for label, _, _ in _partial_masks(case.text):
            measured[label] = measured.get(label, 0) + 1
    for label, count in measured.items():
        assert (
            label in _PARTIAL_MASK_RESIDUAL
        ), f"{label} joined the partial-mask class without being declared: {count} cases"
        assert count == _PARTIAL_MASK_RESIDUAL[label], (
            f"{label}: measured {count}, frozen {_PARTIAL_MASK_RESIDUAL[label]} — a rise "
            "is a regression, and a fall has to update the frozen number in the same "
            "commit as the fix that caused it"
        )
    for label, frozen in _PARTIAL_MASK_RESIDUAL.items():
        assert (
            measured.get(label, 0) == frozen
        ), f"{label} is frozen at {frozen} but now measures {measured.get(label, 0)}"


#: Every PEM spelling the corpus and real tooling use. Completeness (R5-2) and the
#: anchored-value mask (M6-1) both alternated silently all night because nothing in the
#: suite asserted `complete` at all — one direction for the claim, one for the hold.
_PEM_SPELLINGS = (
    "RSA PRIVATE KEY",
    "PRIVATE KEY",
    "OPENSSH PRIVATE KEY",
    "EC PRIVATE KEY",
    "DSA PRIVATE KEY",
    "ENCRYPTED PRIVATE KEY",
)
_PEM_BODY = "MIIEowIBAAKCAQEA1234abcd5678efgh"


@pytest.mark.parametrize("spelling", _PEM_SPELLINGS)
def test_a_complete_block_of_every_spelling_claims_its_mask(spelling: str) -> None:
    """The claim direction: a finished block must file `complete=True`.

    The literal `END PRIVATE KEY` matched PKCS#8 only, so RSA and OPENSSH — the
    commonest spellings in real tool output — withheld the rotation notice entirely
    (R5-2). Parametrised over the spellings so a future one cannot join them silently.
    """
    import local_operator.redaction_shapes as rs

    text = f"-----BEGIN {spelling}-----\n{_PEM_BODY}\n-----END {spelling}-----"
    scrubbed, hits = rs.scrub_shapes_with_hits(text)
    assert _PEM_BODY not in scrubbed, "the body was published"
    assert hits, "a complete block filed no hit"
    assert any(hit.complete for hit in hits), f"{spelling} withheld its completion claim"


@pytest.mark.parametrize("spelling", _PEM_SPELLINGS)
def test_a_truncated_block_of_every_spelling_claims_nothing(spelling: str) -> None:
    """The hold direction: a block with no END must never file a completion claim."""
    import local_operator.redaction_shapes as rs

    text = f'{{"private_key": "-----BEGIN {spelling}-----\\n{_PEM_BODY}\\n"}}'
    scrubbed, hits = rs.scrub_shapes_with_hits(text)
    assert _PEM_BODY not in scrubbed, "the body was published"
    assert hits, "a truncated block filed no hit"
    assert not any(hit.complete for hit in hits), f"{spelling} claimed a completed mask"


def test_an_anchored_block_with_a_same_line_continuation_masks_whole() -> None:
    """M6-1: a body line whose pad is followed by more text still masks the whole value.

    The line-bounded iteration failed its first step on `…efgh, note` (and on an ANSI
    reset), collapsed the alternation to the header, and published the entire body with
    nothing flagged complete. Anchored values are masked to the VALUE's closing quote,
    which is a real delimiter — the reason `[^\\r\\n]*` was the wrong remedy (it reopens
    B4-1's eaten anchor).
    """
    import local_operator.redaction_shapes as rs

    for continuation in (", note", "\x1b[0m", " and more"):
        text = (
            '{"private_key": "-----BEGIN RSA PRIVATE KEY-----\\n'
            + _PEM_BODY
            + continuation
            + '\\n"}'
        )
        scrubbed, hits = rs.scrub_shapes_with_hits(text)
        assert _PEM_BODY not in scrubbed, f"body published for continuation {continuation!r}"
        assert scrubbed == '{"private_key": "[redacted]"}', scrubbed
        assert not any(hit.complete for hit in hits)


@pytest.mark.parametrize("tail", ["NORMAL, more text", "INFO, starting", "done. next"])
def test_a_following_word_line_keeps_its_word(tail: str) -> None:
    """M6-2: a line that is a word plus punctuation must not lose its leading word."""
    import local_operator.redaction_shapes as rs

    text = f"-----BEGIN RSA PRIVATE KEY-----\n{_PEM_BODY}\n-----END RSA PRIVATE KEY-----\n{tail}"
    scrubbed = rs.scrub_shapes(text)
    assert scrubbed.splitlines()[-1] == tail, scrubbed


@pytest.mark.parametrize(
    "tail",
    [
        "NORMAL, more text\n",
        '", "other": "value"}',
        "prose that is not credential-shaped\n",
    ],
)
def test_an_unterminated_anchored_value_stops_before_a_non_credential_line(tail: str) -> None:
    """Rule 2 of the round-7 direction: mask the credential-SHAPED run, then stop.

    An anchored value with no closing quote used to mask "the remainder", which is not
    all credential: `…<BODY>\nNORMAL, more text\n` lost that whole line, and
    `…<BODY>\n", "other": "value"}` lost the following JSON. A line counts as
    credential-shaped only when, stripped, it is empty, a PEM header/footer, or solely
    `[A-Za-z0-9+/=]` plus at most one trailing comma — and the mask must stop before the
    first line that is not, byte-identical. Not "stop at the first newline": a bare
    newline body would then publish the rest of a real key.
    """
    import local_operator.redaction_shapes as rs

    header = "-----BEGIN RSA PRIVATE KEY-----"
    text = '{"private_key": "' + header + "\n" + _PEM_BODY + "\n" + tail
    scrubbed, hits = rs.scrub_shapes_with_hits(text)
    assert _PEM_BODY not in scrubbed, "the credential run was not masked"
    assert scrubbed.endswith(tail), f"the following line was eaten: {scrubbed!r}"
    assert not any(hit.complete for hit in hits), "an unterminated value claimed completion"


def test_a_credential_shaped_run_is_masked_to_its_end() -> None:
    """The other half of rule 2: a multi-line base64 body IS masked, all of it.

    The naive alternative — stop at the first newline — would publish every line after
    the header, which is the whole body of a real key.
    """
    import local_operator.redaction_shapes as rs

    header = "-----BEGIN RSA PRIVATE KEY-----"
    text = '{"private_key": "' + header + "\n" + _PEM_BODY + "\n" + _PEM_BODY + "\n"
    scrubbed, hits = rs.scrub_shapes_with_hits(text)
    assert _PEM_BODY not in scrubbed
    # The body is gone and only the value's prefix and the separators remain; the exact
    # tail is a separator rather than a fixed string, which is why this asserts the
    # CONTENT instead of an equality.
    assert scrubbed.startswith('{"private_key": "[redacted]')
    assert not any(hit.complete for hit in hits)


@pytest.mark.parametrize(
    "prefix",
    ["", "    ", "\t", "1| ", "2|     ", "\t3| "],
)
@pytest.mark.parametrize("suffix", ["", " ", ","])
def test_a_body_line_is_masked_as_tools_print_it(prefix: str, suffix: str) -> None:
    """R8-1: indentation, tabs, `N| ` line numbers and trailing padding are body lines.

    The run used to be spelled at line start with no whitespace, so an indented or
    line-numbered body ended it and every remaining line was published, silently — and a
    `N| ` prefix is exactly how this product's own `read` tool renders a file, so an agent
    reading a `.pem` hits it. Each variant must mask the whole body and leave the line
    after the block byte-identical.
    """
    import local_operator.redaction_shapes as rs

    header = "-----BEGIN RSA PRIVATE KEY-----"
    text = (
        '{"private_key": "' + header + "\n" + prefix + _PEM_BODY + suffix + "\nNORMAL, more text\n"
    )
    scrubbed, hits = rs.scrub_shapes_with_hits(text)
    assert _PEM_BODY not in scrubbed, f"body published for prefix={prefix!r} suffix={suffix!r}"
    assert scrubbed.endswith("NORMAL, more text\n"), scrubbed
    assert not any(hit.complete for hit in hits)


@pytest.mark.parametrize(
    "prefix",
    [
        "1| ",  # this product's own `read`
        "1\t",  # `cat -n`
        "1:",  # `grep -n`
        "1>",
        "1->",
        "1 -> ",
        "3| 4| ",  # a doubled prefix
        "12:\t",
    ],
)
def test_a_line_number_prefix_never_ends_the_run(prefix: str) -> None:
    """Q9-F1: every way a tool numbers a line, not just `N| `.

    The prefix was one numeric spelling plus one space, so `cat -n`'s `number<TAB>`,
    `grep -n`'s `number:`, an arrow prefix and a doubled prefix each ended the run and
    published the WHOLE body on six of seven surfaces. Enumerating spellings is what cost
    four rounds; the pattern now takes an optional, REPEATED prefix with any of the
    separators these tools emit, spaces or a TAB around them.
    """
    import local_operator.redaction_shapes as rs

    header = "-----BEGIN RSA PRIVATE KEY-----"
    text = '{"private_key": "' + header + "\n" + prefix + _PEM_BODY + "\nNORMAL, more text\n"
    scrubbed, hits = rs.scrub_shapes_with_hits(text)
    assert _PEM_BODY not in scrubbed, f"body published for prefix {prefix!r}"
    assert scrubbed.endswith("NORMAL, more text\n"), scrubbed
    assert not any(hit.complete for hit in hits)


@pytest.mark.parametrize(
    "prose",
    ["12| done", "12| 42", "5| NORMAL, more text", "1|", "|"],
)
def test_a_numbered_prose_line_survives(prose: str) -> None:
    """The other half of the generalisation: a numbered line of ORDINARY text stays.

    A prefix must not turn prose into a credential-shaped line — `12| done` is a log
    line, not key material.
    """
    import local_operator.redaction_shapes as rs

    header = "-----BEGIN RSA PRIVATE KEY-----"
    text = '{"private_key": "' + header + "\n" + _PEM_BODY + "\n" + prose + "\n"
    scrubbed = rs.scrub_shapes(text)
    assert prose in scrubbed, scrubbed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "cat key.pem",
        "head -n 6 key.pem",
        "sed -n '1,12p' key.pem",
        "cat -n key.pem",
        "grep -n -e '' key.pem",
    ],
)
async def test_a_real_bash_command_never_publishes_an_open_key_body(
    tmp_path: Path, command: str
) -> None:
    """The PIPE path, through the real tool call — the shape nothing covered before.

    `_in_key_block` had no test at all, which is how this layer's body masking went
    unreachable while `tests/unit/secrets` stayed green: the header test was aliased from
    the shape table (whose anchors are per-line) and searched against a WHOLE multi-line
    chunk, so the block opened only when the chunk was exactly one header line — which the
    release point's hold makes impossible. Measured then: `head -n 6 key.pem` published 5
    of 25 body lines through the real tool call. This drives the real command and asserts
    the body is gone from the tool result.
    """
    from local_operator.harness.types import ToolContext
    from local_operator.tools.builtin import execute_bash
    from local_operator.variables import VariableStore

    body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQ"
    key = "-----BEGIN RSA PRIVATE KEY-----\n" + "\n".join([body] * 6) + "\n"
    (tmp_path / "key.pem").write_text(key)
    context = ToolContext(cwd=str(tmp_path), variables=VariableStore(cwd=str(tmp_path)))

    result = await execute_bash("call-pipe-key", {"command": command}, None, None, context)

    text = "".join(getattr(part, "text", "") for part in result.content)
    assert body not in text, f"the key body reached the tool result for {command!r}"
    assert "[redacted]" in text


# --- the pipe's OPEN BLOCK: nothing inside it is published -------------------
#
# The three mechanisms that defeated this state, each measured at the revision
# before this section existed, and each one a REGRESSION ARM below:
#
# 1. the header's own terminator was offered to the line loop, whose prose test
#    read a bare separator as prose and CLOSED the block one line into itself —
#    every later release then had no header to reopen it. Measured: 143 body
#    lines (the whole 8 KiB ``pending``) from PR #1427's case, one call.
# 2. a 512-line bound released the body verbatim past it — measured 1,488 body
#    lines of a 2,000-line block.
# 3. a cap-forced cut could land INSIDE a line, and the fragment is what the loop
#    classified: a four-character fragment is below the body grammar's floor, so
#    it read as prose and closed the block — measured 1,092 body lines published
#    on the next release.
#
# The outcome all three reach is the same publish, and it is also reachable when
# RETENTION drops one marker line from a >cap stream: the settled shape pass
# cannot repair it because ``pem-private-key`` spans BEGIN to END. That route
# measured 1,420 raw body lines in the call-site spill of a >4 MiB stream through
# the real tool, served over ``read spill://``.
#
# The armour below is built from PARTS on purpose: these tests are about a
# literal's LENGTH as much as its spelling, and a display filter that rewrote the
# dashes would leave every arm here passing vacuously. ``_PEM_GRAMMAR_IS_LIVE``
# is asserted first by every arm that depends on it.

_PEM_DASHES = "-" * 5
_PEM_HEADER = f"{_PEM_DASHES}BEGIN RSA PRIVATE KEY{_PEM_DASHES}\n"
_PEM_END = f"{_PEM_DASHES}END RSA PRIVATE KEY{_PEM_DASHES}\n"
#: A body line at a real PEM's width, and UNIQUE per line so a publish is
#: countable and locatable rather than merely detectable.
_PEM_BODY_STEM = "MIIEowIBAAKCAQEA" + "bKdFgHjLmNpQrStUvWxYzAbCdEfGhJkLmNoP"


def _body_lines(count: int) -> str:
    return "".join(f"{_PEM_BODY_STEM}{index:04d}\n" for index in range(count))


def _published_body_lines(text: str) -> list[str]:
    """Every body line still readable in ``text`` — the property under test."""
    return [line for line in text.splitlines() if line.startswith(_PEM_BODY_STEM)]


def _pem_grammar_is_live() -> None:
    """Fail LOUDLY if an armour literal stopped matching the classifiers.

    A rewritten header is not a masked one: it publishes the whole body, so an arm
    whose header no longer matches would assert the wrong thing about the wrong text.
    """
    assert builtin._PEM_HEADER_LINE.match(_PEM_HEADER.rstrip("\n")), "header literal is not PEM"
    assert builtin._PEM_END_LINE.match(_PEM_END.rstrip("\n")), "END literal is not PEM"
    assert builtin._PEM_BODY_LINE.match(_PEM_BODY_STEM), "body line is not PEM-shaped"


def test_an_unterminated_block_past_the_deferral_limit_publishes_no_body() -> None:
    """PR #1427's case, through the pipe: header + 200 body lines and no END.

    One call, and the whole 8 KiB ``pending`` used to go out verbatim — 143 body
    lines of a 57-byte body, or 31-32 of a 256-byte one: the byte budget is what
    is fixed, and the body width only chooses how many lines it buys.
    """
    _pem_grammar_is_live()
    payload = _PEM_HEADER + _body_lines(200)
    published = _pipe_whole(payload)

    published_lines = _published_body_lines(published)
    assert not published_lines, f"{len(published_lines)} body lines of an open block went out"
    assert REDACTION_MARKER in published, "the block was not masked at all"


def test_a_chunk_boundary_just_after_the_header_keeps_the_block_open() -> None:
    """The header in one release and its body in the next: the block must stay open.

    This is the separator bug at its narrowest. The header's own terminator used to
    be the line loop's first element, where the prose test closed the block — so a
    read boundary that lands after the header (any slow child that prints the
    header first) published everything after it.
    """
    _pem_grammar_is_live()
    redactor = builtin._PipeRedactor([])
    published = redactor.feed(_PEM_HEADER.encode())
    published += redactor.feed(_body_lines(200).encode())
    published += redactor.feed(b"", final=True)
    text = published.decode()

    assert not _published_body_lines(
        text
    ), f"{len(_published_body_lines(text))} body lines were published across the boundary"
    assert REDACTION_MARKER in text, "the block was not masked at all"


def test_a_block_longer_than_the_old_line_bound_is_masked_to_its_end() -> None:
    """The bound that released the body: 1,488 of these 2,000 lines used to go out raw.

    An unterminated block cannot hold memory — a masked line is DROPPED, and
    ``pending`` is capped separately — so the state is not bounded by lines any more.
    """
    _pem_grammar_is_live()
    published = _pipe_whole(_PEM_HEADER + _body_lines(2000))

    assert not _published_body_lines(
        published
    ), f"{len(_published_body_lines(published))} body lines past the old line bound"


def test_a_forced_cut_inside_a_line_is_held_to_the_line_boundary() -> None:
    """A fragment of a line cannot be classified, so it must not be classified.

    The cap can cut mid-line, and a fragment shorter than the body grammar's floor
    (``PEM_BODY_FLOOR``) is read as PROSE by the loop — which CLOSES an open block.
    Measured: the four-character fragment ``MIIE`` closed one, and the next release
    (all body, no header left) published 1,092 lines of a 2,000-line block.
    """
    _pem_grammar_is_live()
    redactor = builtin._PipeRedactor([])
    # 400 lines is past the deferral limit, so the cap decides the cut. The tail
    # length is SEARCHED, not guessed: which byte the cap lands on depends on the
    # line width, and the case only exists when the remainder is shorter than the
    # grammar's floor. A guessed length that happens to land at a line boundary
    # would assert nothing while looking like it did.
    # The floor is the code's own name for it, with the historical value as the
    # fallback: an arm run against a tree that predates the shared constant still
    # tests the MECHANISM (where the cut lands) instead of failing on the lookup.
    floor = getattr(builtin, "PEM_BODY_FLOOR", 8)
    for tail in range(1, 60):
        text = _PEM_HEADER + _body_lines(400) + "M" * tail
        cap_cut = len(text) - builtin._PIPE_DEFERRAL_LIMIT
        line_start = max(text.rfind("\n", 0, cap_cut), text.rfind("\r", 0, cap_cut)) + 1
        fragment = cap_cut - line_start
        if 0 < fragment < floor:
            break
    else:  # pragma: no cover - the fixture could not reach the case
        pytest.fail("no tail length puts a sub-floor fragment at the cap's cut")

    cut = redactor._release_point(text, final=False)

    assert cut == line_start, (
        f"the release ends {cut - line_start} bytes into a line, where the classifier "
        "reads the fragment as prose (and closes the block)"
    )


def test_a_terminated_block_is_masked_whole_and_its_end_line_closes_the_state() -> None:
    """The preservation arm: the fix must not start eating real key blocks.

    Asserted at the MASK rather than on the pipe's whole output, and that is
    deliberate: for a complete block the shape table ALSO masks the span from the
    header to the terminator, so a product-level assertion here would be satisfied by
    either layer and could not be reddened by breaking one of them. The mask's own
    contract is the narrower, provable one — body gone, END line out, state closed —
    and `pem-private-key` is already pinned elsewhere as the second layer.
    """
    _pem_grammar_is_live()
    redactor = builtin._PipeRedactor([])
    masked = redactor._mask_open_key_block(_PEM_HEADER + _body_lines(3) + _PEM_END)

    assert not _published_body_lines(masked), "a complete block published its body"
    assert _PEM_END.rstrip("\n") in masked, "the END line was eaten"
    assert redactor._in_key_block is False, "the END line did not close the block"
    # And the product-level outcome for the same text, which is the marker.
    assert REDACTION_MARKER in _pipe_whole(_PEM_HEADER + _body_lines(400) + _PEM_END)


def test_prose_after_a_stray_header_is_released_and_closes_the_block() -> None:
    """The over-mask guard, unchanged by this fix: prose is not key material.

    A header quoted in a doc or matched by ``grep`` opens the state, and the FIRST
    ordinary line closes it — so the fixture text after it stays readable.
    """
    _pem_grammar_is_live()
    published = _pipe_whole(_PEM_HEADER + "ordinary prose line\n" + _PEM_BODY_STEM + "0000\n")

    assert "ordinary prose line" in published, "prose was eaten by a stray header"
    # The one body-shaped line after the prose is masked: a close is not a licence
    # to publish, and this arm pins the direction the layer must fail in.
    assert not _published_body_lines(published)


def test_a_numeric_table_without_a_header_is_left_alone() -> None:
    """The negative half: a table of numbers is output a human has to read.

    ``10000000 10000001`` IS body-shaped — the line grammar reads the first run as a
    line-number prefix, which is how the old ambiguous ``LINE_PREFIX`` cost seconds
    on exactly this row (PR #1427). What keeps such a table readable is that NO
    HEADER is open: the state is the only thing that makes a body-shaped line a body
    line. The plausible bug this pins is the one that masks body-shaped lines with no
    header at all, which is a single mutation away in the loop below. (Inside an open
    block these rows ARE masked: an over-mask is the direction this layer must fail
    in, and it is recorded in the module comment.)
    """
    _pem_grammar_is_live()
    table = "10000000 10000001\n" * 20
    published = _pipe_whole(table)

    assert published == table, "a table with no header was rewritten by the pipe filter"


def _pipe_chunks(raw: bytes, chunk: int = 16384) -> str:
    """The pipe filter over a WHOLE stream, in chunks, as ``_pump`` drives it."""
    redactor = builtin._PipeRedactor([])
    published = [
        redactor.feed(raw[index : index + chunk]).decode() for index in range(0, len(raw), chunk)
    ]
    published.append(redactor.feed(b"", final=True).decode())
    return "".join(published)


def _retention_stream(cap: int, variant: str, block_lines: int) -> tuple[bytes, int]:
    """A >cap stream whose retention window drops exactly ONE marker line.

    Two things here are deliberate. The feed is CHUNKED, like the product's: a
    single call would hand the shape pass a complete BEGIN … END and it would mask
    the whole block, so there would be no fragment to measure and no case to test.
    And the layout is SEARCHED against the pipe's own output rather than computed
    from the raw bytes, because the masked length of the block is exactly what
    differs between the revision that leaks and the revision that does not — a
    layout derived from the raw stream would place the marker differently on each
    and the arm would prove nothing. Returns the raw stream and the window size.
    """
    marker = "BEGIN" if variant == "begin" else "END"
    marker_line = _PEM_HEADER if variant == "begin" else _PEM_END
    pad_line = "filler " + "x" * 40 + "\n"
    target = cap // 2
    window = 512

    def prose(total: int) -> str:
        """At least ``total`` bytes, always ending on a line break (a glued header is
        not the line-anchored spelling the mask looks for)."""
        return pad_line * (-(-total // len(pad_line)))

    def build(pre: int, post: int) -> bytes:
        block = _PEM_HEADER + _body_lines(block_lines) + _PEM_END
        return (prose(max(pre, 0)) + block + prose(max(post, 0))).encode()

    pre = target + 64 if variant == "begin" else target - 64
    for _ in range(30):
        measured = _pipe_chunks(build(pre, window * 4))
        at = measured.find(marker)
        if at < 0:  # the layout put the block inside a masked run: shift and retry
            pre += 4096
            continue
        line_start = measured.rfind("\n", 0, at) + 1
        if target <= line_start < target + window - len(marker_line):
            break
        pre += max(min(target - line_start, 4096), -4096)
    else:  # pragma: no cover - the search could not place the marker
        pytest.fail("could not place the marker line inside the retention window")

    # Size the tail so the omitted window is the width this arm needs. The tail
    # moves in whole pad lines, so the window lands in [window, window + a line):
    # the assertion is that band, and the ACTUAL width is what the arm compares
    # against, rather than a number the fixture would have to hit exactly.
    post = window * 4 + window - len(measured)
    raw = build(pre, post)
    omitted = len(measured) - cap
    for _ in range(4):
        raw = build(pre, post)
        measured = _pipe_chunks(raw)
        omitted = len(measured) - cap
        if window <= omitted < window + len(pad_line):
            break
        post += window - omitted
    assert window <= omitted < window + len(pad_line), f"the retention window is {omitted} bytes"
    line_start = measured.rfind("\n", 0, measured.find(marker)) + 1
    assert (
        0 <= line_start - target < omitted - len(marker_line)
    ), "the marker line is not inside the omitted window"
    return raw, omitted


@pytest.mark.parametrize("variant", ["begin", "end"])
def test_a_retention_split_marker_still_publishes_no_body(variant: str) -> None:
    """Retention drops ONE marker line; nothing in the body may reach any surface.

    This is the route a reviewer found independently, from the retention side, and it
    is the one the settled pass cannot repair: the operator's copy is built from the
    retained text, and ``pem-private-key`` needs a complete BEGIN … END, so a fragment
    matches no rule at all. Measured at the base: 1,420 raw body lines in the call-site
    spill of a >4 MiB stream through the real tool, served over ``read spill://``.
    """
    _pem_grammar_is_live()
    cap = 65536
    raw, window = _retention_stream(cap, variant, 700)

    sink = builtin._BashOutput(limit=cap)
    redactor = builtin._PipeRedactor([])
    live = []
    for index in range(0, len(raw), 16384):
        piece = redactor.feed(raw[index : index + 16384])
        sink.append(piece)
        live.append(piece.decode())
    piece = redactor.feed(b"", final=True)
    sink.append(piece)
    live.append(piece.decode())

    assert sink.omitted_bytes == window, "retention did not drop the marker line"
    for surface, text in (
        ("the live pipe", "".join(live)),
        ("the retained copy", sink.decode()),
        ("the settled pass", _live_text(sink.decode())),
    ):
        published = _published_body_lines(text)
        assert not published, f"{surface} published {len(published)} body lines of a split block"


def test_a_block_truncated_by_the_cap_still_publishes_no_body() -> None:
    """A block whose body is cut off mid-line by the cap, with no END at all.

    The cap is the mechanism that releases a block's middle, and the fragment it
    leaves is the one the loop used to read as prose; this is that shape end to
    end, through the pipe, at a small forced deferral.
    """
    _pem_grammar_is_live()
    original = builtin._PIPE_DEFERRAL_LIMIT
    try:
        builtin._PIPE_DEFERRAL_LIMIT = 256
        redactor = builtin._PipeRedactor([])
        # Chunks of 100 bytes: the cut lands inside lines repeatedly, and the
        # third line's remainder is a sub-floor fragment.
        payload = (_PEM_HEADER + _body_lines(60)).encode()
        published = b""
        for index in range(0, len(payload), 100):
            published += redactor.feed(payload[index : index + 100])
        published += redactor.feed(b"", final=True)
    finally:
        builtin._PIPE_DEFERRAL_LIMIT = original

    text = published.decode()
    assert not _published_body_lines(
        text
    ), f"{len(_published_body_lines(text))} body lines escaped a cap-truncated block"


def test_an_unterminated_block_with_a_second_block_present_publishes_no_body() -> None:
    """An END dropped while ANOTHER block follows: the first must not leak either.

    ``_release_point``'s hold looks for the NEXT terminator, so a second block's END
    can satisfy the first block's search. Whatever that does to the deferral, the
    body of the unterminated one must not reach the pipe's output.
    """
    _pem_grammar_is_live()
    # 700 lines in the unterminated block, not 300: below the old 512-line bound
    # this arm would have passed at the revision that published, which is how a
    # boundary arm becomes a vacuous one.
    payload = _PEM_HEADER + _body_lines(700) + _PEM_HEADER + _body_lines(200) + _PEM_END
    # CHUNK-fed: in one call the shape pass would match BEGIN(1) … END(2) as a single
    # span and mask the lot, so the arm would pass at the revision that published.
    published = _pipe_chunks(payload.encode())

    published_lines = _published_body_lines(published)
    # The second block is terminated, so ITS body is masked by the settled pass as
    # well; what this arm pins is that no body line survives the pipe.
    assert not published_lines, f"{len(published_lines)} body lines were published"
    assert REDACTION_MARKER in published


# --- the round-2 remediation: the cap's OWN split, and the armour's spellings -----
#
# Three holes round 1 found in the section above, all measured on the revision before
# these arms existed, and all three in the SAME publish direction:
#
# 1. the cap can land inside the ARMOUR LINE. The hold above finds a block by its
#    opening marker, but the cap is applied after that hold and recomputes the cut
#    from the buffer length, so the marker itself is what gets split: a bare marker
#    fragment goes out, the rest of the marker stays in ``pending`` where its line no
#    longer STARTS with it, and the classifier can never match it again. The state
#    never opens, so the whole flush is body nothing masks — measured 138 raw body
#    lines, and the alignment is fixed per stream (a repeated read leaks every time).
# 2. an armour line ending in ``\r`` / ``\r\n`` / trailing whitespace never opened the
#    block at all: ``$`` cannot match in front of a ``\r``, so an ORDINARY key file
#    written on Windows (or quoted by a wiki, or left with a trailing space by an
#    editor) published its body — measured 5 of 25 lines for ``head -n 6`` on a
#    complete CRLF key, and 200 lines of an unterminated one on every surface.
# 3. a second block's header arriving in the SAME read as the first block's END was
#    released without re-opening the state, so the second block's body went out raw —
#    measured 138 lines on the shape below.
#
# The armour literals in this section come from the shared ones above (``_PEM_HEADER``,
# ``_PEM_END``, ``_PEM_DASHES``), which are assembled from parts for the same reason.

#: The line-break spellings an armour line arrives with in the wild: LF, CRLF, a bare CR
#: (a key that came off an old Mac, or through a filter that normalised to CR), and the
#: two trailing-whitespace forms a copy-paste or an editor leaves behind.
_ARMOUR_BREAKS = (
    ("lf", "\n", "\n"),
    ("crlf", "\r\n", "\r\n"),
    ("cr", "\r", "\r"),
    ("trailing-spaces-lf", "   \n", "\n"),
    ("trailing-tab-crlf", "\t\r\n", "\r\n"),
    ("trailing-space-cr", " \r", "\r"),
)


def test_a_cap_that_splits_the_armour_line_publishes_no_body() -> None:
    """The cap's cut landing INSIDE the armour line is the one split the mask cannot survive.

    The hold in ``_release_point`` defers a block by its opening marker, and the cap is
    applied AFTER that hold and recomputes the cut from the buffer length — so an
    alignment that puts the cap a few bytes into the armour line publishes a marker
    FRAGMENT and leaves the rest of the marker in ``pending``, where the line no longer
    starts with it. From then on the classifier cannot match it, the state never opens,
    and every later release is body that nothing masks: 138 raw body lines measured at
    this exact alignment, identical at the base tree.

    WHAT DECIDES IT IS THE ALIGNMENT, NOT THE READ SIZE — which is why the sweep is over
    both: the same payload fed whole, in 4 KiB reads, in 1 KiB reads and in 100 B reads
    all published the body before the fix, and a session that runs the same truncated
    read twice leaks twice, because the alignment is fixed per stream.
    """
    _pem_grammar_is_live()
    # The sweep is DERIVED from the cap, not hard-coded: the cut lands ``limit`` bytes
    # before the end, so a total that puts it 8-27 bytes into a 32-byte armour line is
    # ``limit + 8`` to ``limit + 27``. Width-checked, because a wider armour literal
    # would move the window and quietly turn this arm into one that sweeps nothing.
    assert len(_PEM_HEADER) == 32, "the armour literal changed width; re-derive the sweep"
    limit = builtin._PIPE_DEFERRAL_LIMIT
    for size in (0, 100, 1024, 4096):  # 0 is one feed + the flush
        for total in range(limit + 8, limit + 28):
            raw = (_PEM_HEADER + _body_lines(300))[:total].encode()
            published = _pipe_whole(raw.decode()) if size == 0 else _pipe_chunks(raw, size)
            leaked = _published_body_lines(published)
            assert not leaked, (
                f"a {'whole-stream' if size == 0 else f'{size} B'} feed of {total} B "
                f"published {len(leaked)} body lines of a block whose marker the cap split"
            )


def test_a_second_block_after_a_terminated_one_publishes_no_body() -> None:
    """A terminated block AND a second header in ONE read: the state has to be RE-opened.

    The second-header arm treats a header inside an open block as armour rather than
    prose, but this loop reaches that arm with the state already CLOSED whenever the same
    release carried the earlier block's END. Releasing the header without re-opening it
    left the second block's body to go out raw on the next release — measured 138 raw
    body lines at this shape (12,071 B, one read), the whole flush.
    """
    _pem_grammar_is_live()
    payload = _PEM_HEADER + _body_lines(3) + _PEM_END + _PEM_HEADER + _body_lines(200)

    redactor = builtin._PipeRedactor([])
    redactor.feed(payload.encode())
    assert redactor._in_key_block is True, "the second block's header did not re-open the state"

    published = _pipe_whole(payload)
    leaked = _published_body_lines(published)
    assert not leaked, f"{len(leaked)} body lines of the second block were published"


@pytest.mark.parametrize(
    ("name", "armour_break", "body_break"),
    _ARMOUR_BREAKS,
    ids=[case[0] for case in _ARMOUR_BREAKS],
)
def test_an_armour_line_with_a_cr_or_a_trailing_space_is_still_armour(
    name: str, armour_break: str, body_break: str
) -> None:
    """The armour line's own terminator spelling must not decide whether a key is masked.

    ``$`` cannot match in front of a ``\\r``, so the classifier did not see
    ``...KEY-----\\r\\n`` (or ``...\\r``, or the trailing-whitespace forms) as armour at
    all, and an unterminated block then went out in the clear: 200 of 200 body lines on
    the transcript, the raw spill file and ``read spill://``. Base and head were
    identical there, so this is pre-existing — but it is the branch's own title claim
    unmet for an ORDINARY spelling, and the pipe is the only layer that can hide an
    unterminated view (``pem-private-key`` needs a complete BEGIN … END). Every surface
    below is built from the pipe's bytes, so the pipe's output is the first thing to pin
    and the store's copy and the settled pass follow it.
    """
    _pem_grammar_is_live()
    armour = _PEM_HEADER.rstrip("\n") + armour_break
    # (1) an UNTERMINATED block, 200 lines, which is the shape the retention route leaks.
    unterminated = armour + _body_lines(200).replace("\n", body_break)
    published = _pipe_whole(unterminated)
    leaked = _published_body_lines(published)
    assert not leaked, f"{name}: {len(leaked)} body lines of an unterminated block went out"

    # (2) the same bytes through the retention route: the store's retained copy and the
    # settled pass over it, neither of which can repair a headerless fragment.
    sink = builtin._BashOutput(limit=65536)
    redactor = builtin._PipeRedactor([])
    raw = unterminated.encode()
    for index in range(0, len(raw), 4096):
        sink.append(redactor.feed(raw[index : index + 4096]))
    sink.append(redactor.feed(b"", final=True))
    for surface, text in (
        ("the retained copy", sink.decode()),
        ("the settled pass", _live_text(sink.decode())),
    ):
        leaked = _published_body_lines(text)
        assert not leaked, f"{name}: {surface} published {len(leaked)} body lines"

    # (3) ``head -n 6`` on a COMPLETE key of this spelling: five body lines, no END in the
    # text at all, so nothing downstream can repair it. Measured 5 of 25 published before.
    truncated = armour + _body_lines(5).replace("\n", body_break)
    leaked = _published_body_lines(_pipe_whole(truncated))
    assert not leaked, f"{name}: {len(leaked)} body lines of a truncated complete key went out"


def test_a_complete_key_with_crlf_endings_is_masked_to_its_end() -> None:
    """The whole block path for the CRLF spelling: body masked, END out, state closed.

    Asserted at the MASK rather than on the pipe's whole output, because for a COMPLETE
    block the shape table masks the span as well and a product-level assertion would be
    satisfied by either layer (the same reason the LF arm above is written this way).
    """
    _pem_grammar_is_live()
    block = _PEM_HEADER.rstrip("\n") + "\r\n" + _body_lines(3).replace("\n", "\r\n")
    block += _PEM_END.rstrip("\n") + "\r\n"
    redactor = builtin._PipeRedactor([])
    masked = redactor._mask_open_key_block(block)

    assert not _published_body_lines(masked), "a complete CRLF block published its body"
    assert _PEM_END.rstrip("\n") in masked, "the END line was eaten"
    assert redactor._in_key_block is False, "the END line did not close the state"


def test_the_body_floor_is_one_definition_for_the_grammar_and_the_hold() -> None:
    """The floor the grammar accepts and the floor the hold holds at are ONE number.

    ``PEM_BODY_FLOOR`` is read twice: by the body grammar (through its two quantifier
    spellings) and by the release hold, which keeps a cap-forced cut off a fragment
    shorter than it — because the line loop reads such a fragment as PROSE, which CLOSES
    an open block. The relationship is a BOUNDARY, so it is pinned from both sides here:
    a merger who moves either side — including the linear deciders #1427 substitutes at
    the pipe's call sites, which spell an ``8``/``7`` pair by hand — makes this arm
    disagree with itself rather than let the hold under-hold, which is the leak
    direction.
    """
    floor = redaction_shapes.PEM_BODY_FLOOR
    # The grammar's side of the boundary.
    assert builtin._PEM_BODY_LINE.match("M" * floor), "the grammar rejects a run at its own floor"
    assert not builtin._PEM_BODY_LINE.match("M" * (floor - 1)), "a lone sub-floor line is prose"

    # The hold's side, at the SAME boundary: build a text whose cap-forced cut leaves a
    # fragment of exactly ``fragment`` bytes in an open block's last line, and read the
    # cut back. Held iff the fragment is shorter than the floor.
    original = builtin._PIPE_DEFERRAL_LIMIT
    try:
        builtin._PIPE_DEFERRAL_LIMIT = 256
        for fragment in (floor - 1, floor):
            text = _PEM_HEADER + _body_lines(20) + "M" * (256 + fragment)
            line_start = len(text) - (256 + fragment)
            cut = builtin._PipeRedactor([])._release_point(text, final=False)
            held = cut == line_start
            assert held is (fragment < floor), (
                f"a {fragment}-byte fragment at the cut was "
                f"{'held' if held else 'released'} against a floor of {floor}"
            )
    finally:
        builtin._PIPE_DEFERRAL_LIMIT = original


def test_a_certificate_banner_does_not_open_a_private_key_block() -> None:
    """The widened armour tail must not open a block on a PUBLIC key's banner.

    Tolerating ``\\r`` and trailing whitespace removed the whitespace as a discriminator,
    so the phrase is now the only thing separating a private-key banner from any other
    PEM banner — and this is the arm that pins it, including for the spellings the
    widening was for: a certificate banner followed by base64-shaped lines stays readable
    byte for byte, because ``PRIVATE KEY`` is missing.
    """
    _pem_grammar_is_live()
    banner = _PEM_DASHES + "BEGIN CERTIFICATE" + _PEM_DASHES
    for ending in ("\n", "\r\n", "  \r\n", " \r"):
        body_break = "\n" if ending.endswith("\n") else "\r"
        text = banner + ending + _body_lines(20).replace("\n", body_break)
        published = _pipe_whole(text)
        assert _published_body_lines(
            published
        ), f"a public banner ending {ending!r} opened a private-key block"
        assert published == text, f"a public banner ending {ending!r} was rewritten by the pipe"


def test_two_stores_in_one_process_are_independent() -> None:
    """The registration set and its cap are PER STORE, not per process.

    They were declared in the class body, and `.add()` on a class-level set cannot
    create an instance attribute — so every `VariableStore` in the process shared one
    set. One session's masked credentials were then scanned in another session's
    results, and after 64 values process-wide containment stopped for everybody. It
    surfaced as a red CI shard (an earlier test in the shard had filled the shared set)
    and as the cross-session coupling the design note forbids.
    """
    a = VariableStore(cwd=".")
    b = VariableStore(cwd=".")
    a.redact("MONGO_DSN=mongodb+srv://u:sh4pedSentinelPw@host/db")

    assert "sh4pedSentinelPw" in a.redaction_values()
    assert b.redaction_values() == [], "a fresh store already holds another store's values"
    assert a._shape_registrations is not b._shape_registrations


def test_the_registration_cap_is_per_store() -> None:
    """Filling one store past the cap must not stop containment in another."""
    a = VariableStore(cwd=".")
    b = VariableStore(cwd=".")
    for index in range(VariableStore.MAX_DETECTED_REGISTRATIONS + 5):
        a.redact(f"PASSWORD=secretValue{index:03d}xx")

    assert len(a.redaction_values()) == VariableStore.MAX_DETECTED_REGISTRATIONS
    b.redact("PASSWORD=otherStoreSecret9x")
    assert "otherStoreSecret9x" in b.redaction_values(), "the cap leaked across stores"


def test_a_fresh_store_does_not_inherit_another_stores_containment() -> None:
    """What the per-store fix GUARANTEES, and what it deliberately does not.

    Guaranteed: store A's registrations and A's cap are A's alone. A fresh store B
    registers its own values normally, is not masked by A's set, and is not silenced by
    A's cap — which is what the class-level set broke, deterministically, because the
    sink it guards (`self._redactions`) was per-instance while the guard was not: the
    first store in a process registered a value and every later store skipped it, so a
    value a later store should have contained came back IN THE CLEAR.

    NOT guaranteed, and by design: B does not inherit A's containment. Two stores in one
    process are two security domains — the product creates ONE store per session, so
    per-session containment is the intended scope, and a process-wide set is exactly the
    coupling that made one session's reads affect another's text.
    """
    a = VariableStore(cwd=".")
    b = VariableStore(cwd=".")
    a.redact("MONGO_DSN=mongodb+srv://svc:storeASecret1234@host/db")

    assert "storeASecret1234" in a.redaction_values()
    # B is fresh: it holds nothing of A's, and it still masks what it registers itself.
    assert b.redaction_values() == []
    assert "storeBSecret5678" in (b.redact("PASSWORD=storeBSecret5678") and b.redaction_values())
    # The boundary, stated as an assertion so it cannot drift into a claim: A's value is
    # not contained in B, because containment is per store by design.
    assert "storeASecret1234" not in b.redaction_values()


# --- the classification: contained, or in the model's context -----------------


def test_the_grading_separates_contained_from_exposed() -> None:
    """``exposed`` is the severity, ``complete`` is the claim, and they differ.

    Three outcomes are possible for one hit and the design needs all three: a value
    masked whole (contained — the ordinary case), a value whose mask was withheld
    because its extent cannot be proven (a truncated PEM: contained, unclaimable),
    and a value with readable material still in the text (exposed — the one case
    that is a compromise). Collapsing the first two into the third is what made
    every masking event look like a compromise, and having no third at all is what
    kept the real one silent.
    """
    import local_operator.redaction_shapes as rs

    value = "regional-opensearch-admin-9"
    hit = rs.ShapeHit(label="credential-assignment", value=value, window=value)

    contained = rs._only_fully_masked([hit], "OPENSEARCH_PASSWORD=[redacted]")[0]
    assert (contained.complete, contained.exposed) == (True, False)

    exposed = rs._only_fully_masked([hit], f"OPENSEARCH_PASSWORD=x  # kept: {value}")[0]
    assert (exposed.complete, exposed.exposed) == (False, True)

    # The third outcome: a key whose extent is unknown. Everything visible is
    # masked, so nothing reached the model, and the claim is still withheld.
    truncated = f'{{"private_key": "-----BEGIN RSA PRIVATE KEY-----\n{_PEM_BODY}\n"}}'
    _, pem_hits = rs.scrub_shapes_with_hits(truncated)
    assert pem_hits, "the truncated block filed no hit"
    assert not any(h.complete for h in pem_hits), "a truncated key claimed a whole mask"
    assert not any(h.exposed for h in pem_hits), "a masked truncated key is not an exposure"


def test_the_exposure_claim_has_a_floor_and_a_substance_test() -> None:
    """The unnamed-escalation defect, at the site that produced it.

    ``exposed`` is the whole severity classification — it is what raises the rotation
    notice — and it used to fire for a match of ANY length. A two-to-four character
    ordinary word's characters reappear in the same text for innocent reasons, so the
    fragment test answered YES and the session escalated with ``labels=()``, filing
    "a credential the shape table could not name" for a Python keyword: a census of
    this machine's transcripts found 2,133 ``rotate it`` incidents across 1,080
    sessions, of which 1,493 (70%) were that unnamed state, firing on ordinary
    results — a ``read`` of a file path, a ``grep`` of a directory, a ``web_search``
    for a village mayor.

    Both halves are pinned here because either one alone lets the defect back:
    the WIDTH floor (:data:`rs._EXPOSURE_MIN_VALUE_LEN`) and the SUBSTANCE consult
    (:func:`rs._value_is_not_a_credential`), which the masking floor already made
    and this site did not. The registration floor is not a second caller of the
    whole predicate — it consults only its placeholder half plus its own length
    floor — so this site is that predicate's SECOND caller.
    """
    import local_operator.redaction_shapes as rs

    # WIDTH. A four-character value is refused whatever the text says — including the
    # case that motivated it, a value whose characters are all over the text it was
    # read out of.
    assert not rs._value_may_be_claimed_exposed("pass")
    assert not rs._value_may_be_claimed_exposed("abcd")
    assert rs._value_may_be_claimed_exposed("grace")  # five: the floor's edge

    # SUBSTANCE. A value that is code, a reference, a type or a path is not credential
    # material at any length above the floor — the clause the exposed path lacked.
    for not_a_credential in (
        "_node_order",
        'started["token"]',
        "_tokens(query)",
        "providers.anthropic.cache_ttl_1h_min_context_tokens",
        "/Users/example/project",
        "${CI_JOB_TOKEN}",
    ):
        assert not rs._value_may_be_claimed_exposed(not_a_credential), not_a_credential

    # ...and a value that IS credential material keeps the claim, which is the
    # direction the whole control exists for.
    for credential in ("correct-horse-battery", "hunter2hunter2", "S3cr3t/val+ue"):
        assert rs._value_may_be_claimed_exposed(credential), credential


def test_a_marker_carrying_value_is_judged_by_survival_not_by_substance() -> None:
    """The one carve-out the substance consult needs, pinned so it is not mistaken
    for a loophole.

    The failure it exists for came from a PLAIN WORD, not a placeholder: a second rule
    matched the marker the first rule had just inserted, so the exposed hit's own value
    WAS ``[redacted]`` — and the old region-search read its own marker back as readable
    material and filed a rotation demand for the two ``.npmrc`` ``_authToken`` cases
    and a cookie header (pinned in ``test_a_marker_valued_hit_no_longer_escalates``
    just below). Adding the substance consult for that defect would re-break it here,
    one layer up: a value carrying the marker has ``[`` and ``]``, which are
    :data:`rs._EXPRESSION_CHARS`, so the predicate would refuse a claim for a value
    that is text a MASK wrote rather than code the agent reads. The carve-out hands
    such a value back to the survival question instead — the documented limit on
    :func:`rs._credential_fragments_survive` — so the WHOLLY surviving copy still
    escalates and only the partial survivor is given up.
    """
    import local_operator.redaction_shapes as rs

    value = f"tok{rs.REDACTION_MARKER}tail"
    assert rs._value_may_be_claimed_exposed(value), "the marker carve-out stopped applying"


#: The positives that ESCALATE, named by the case's own reason string.
#:
#: An EXACT set, in both directions, like the partial-mask ratchet further down: a
#: case that joins it is a new false rotation demand, and one that leaves it without
#: the code change being recorded in the same commit is a fix nobody can see.
#:
#: ``amqp DSN`` (``amqp://guest:guest@rabbit.internal:5672/``) is the one that must
#: STAY. Its username and its password are the same five characters, and the DSN rule
#: deliberately keeps ``amqp://user:`` readable — so the password's own characters
#: genuinely sit in the text the model reads, ``value in text`` finds them, and the
#: hit escalates. That is the CONSERVATIVE direction and it is the point of this
#: change: base ``4a16dd62`` filed NOTHING here (the silent hole this PR closes), and
#: a rotation demand on a conceivably-readable secret is recoverable where a missed
#: leak is not.
#:
#: Do NOT silence it by excluding the marker or the mask-kept neighbours before
#: testing. QA round 1 proposed exactly that, and it suppresses this genuine
#: survivor along with the three false ones — the two ``.npmrc`` cases and the
#: cookie-header case, which are the marker-identity false positives pinned below.
_ESCALATING_POSITIVE_CASES = frozenset({"amqp DSN"})


def test_only_the_documented_positive_case_escalates() -> None:
    """The corpus is the referee: one escalation, NAMED, with 179/179 still masked.

    QA round 1 (Q1) measured four positives escalating at head ``91d70791``, three of
    them on nothing readable at all. Anchoring the check on the hit's own VALUE —
    and stripping the redaction marker before taking the text's runs — takes those
    three out and leaves the one survivor the frozen set above argues for.

    A structural pin rather than three point tests, so a corpus case that starts
    escalating cannot arrive silently: a rise fails HERE, and a fall fails too until
    the frozen set is updated in the commit that caused it.
    """
    import local_operator.redaction_shapes as rs

    escalating: set[str] = set()
    unmasked: list[str] = []
    for case in POSITIVE_CASES:
        masked, hits = scrub_shapes_with_hits(case.text)
        if REDACTION_MARKER not in masked:
            unmasked.append(case.reason)
        if rs.shape_report(hits).reached_model:
            escalating.add(case.reason)

    assert not unmasked, f"the mask stopped holding for: {unmasked[:5]}"
    assert escalating == set(_ESCALATING_POSITIVE_CASES), (
        f"the escalating positives changed: {sorted(escalating)} — a case that JOINED "
        "is a new false rotation demand, and one that LEFT has to update this set in "
        "the same commit as the fix that caused it"
    )


def test_a_marker_valued_hit_no_longer_escalates() -> None:
    """The half of Q1 QA got right, driven through the shipped path.

    Both ``.npmrc`` ``_authToken`` spellings and the cookie-header case are runs where
    a SECOND rule matched the marker the first rule had just inserted, so the exposed
    hit's own value IS (or contains) ``[redacted]``. The old check searched windows of
    the matched REGION against the masked text, found the literal marker it had just
    written, and filed a rotation demand for a value that was never readable.
    """
    import local_operator.redaction_shapes as rs

    for reason in (
        "the .npmrc auth token, bare name",
        "the .npmrc auth token with a registry path",
        "a cookie header inside a curl invocation",
    ):
        case = next(c for c in POSITIVE_CASES if c.reason == reason)
        masked, hits = scrub_shapes_with_hits(case.text)
        assert REDACTION_MARKER in masked, f"{reason} is no longer masked"
        assert (
            rs.shape_report(hits).reached_model is False
        ), f"{reason} files a rotation demand again: {masked!r}"
        # The mechanism the case exists for, pinned rather than inferred: without a
        # hit whose own value carries the marker this case stops exercising anything.
        assert any(
            REDACTION_MARKER in hit.value for hit in hits
        ), f"{reason} no longer produces a marker-valued hit"


def test_a_password_equal_to_its_own_username_still_escalates() -> None:
    """The ``amqp``/``postgres`` username==password class, which must NOT be silenced.

    Escalating is the conservative direction and this is a real survivor, not a
    misfire: the DSN mask keeps ``amqp://user:`` readable by design, so the
    credential's own characters are in the model-visible text. The assertion below is
    the measurement — the password's value read straight out of the masked output.
    """
    import local_operator.redaction_shapes as rs

    case = next(c for c in POSITIVE_CASES if c.reason == "amqp DSN")
    masked, hits = scrub_shapes_with_hits(case.text)
    assert REDACTION_MARKER in masked, "the DSN password is no longer masked"
    (hit,) = [h for h in hits if h.label == "dsn-password"]
    assert hit.value and hit.value in masked, (
        "the credential's own characters are no longer readable in the masked text, "
        "so escalating would be a misfire and this case belongs in the frozen set "
        "above as a documented false positive instead"
    )
    assert hit.exposed is True
    assert rs.shape_report(hits).reached_model is True


def test_a_marker_inside_the_credentials_own_value_is_a_recorded_limit() -> None:
    """The limit recorded on ``_credential_fragments_survive``, pinned so it is seen.

    A credential that itself contains ``[redacted]`` and survives only PARTIALLY is
    ungradeable: the surviving fragment is spelled exactly like the marker a mask
    writes, and no reading of the text can separate the two. That identity is why the
    marker-identity cases above escalate wrongly under a region search AND why this
    one cannot be graded by inspection. The wholly-surviving copy is still caught, so
    only the partial case is given up — recorded here rather than paid for, because
    reaching it needs an operator secret containing the harness's marker string.
    """
    import local_operator.redaction_shapes as rs

    value = f"tok{REDACTION_MARKER}tail"  # an operator secret that contains the marker
    whole = rs.ShapeHit(label="credential-assignment", value=value, window=value)
    assert rs._only_fully_masked([whole], f"PASSWORD={value}")[0].exposed is True

    partial = rs.ShapeHit(label="credential-assignment", value=value, window=value)
    assert rs._only_fully_masked([partial], f"PASSWORD=tok{REDACTION_MARKER}")[0].exposed is False


def test_a_duplicated_placeholder_reference_does_not_escalate() -> None:
    """A whole structural reference stays readable in both of its mentions.

    The old DSN mask hid a reference that the assignment policy already read as
    syntax, then interpreted the duplicate as a partial secret exposure. The DSN
    guard now shares the whole-reference proof, so this synthetic document must
    stay byte-identical and must not learn a credential or escalate. This updates
    the expected placeholder policy, not the genuine-secret neighbor below.

    Every literal is built by concatenation on purpose — a credential-shaped
    literal written into a source file is exactly what the scrubber is for.
    """
    import local_operator.redaction_shapes as rs

    scheme = "post" + "gres"
    reference = "$" + "GITLAB_" + "TOKEN"
    head = f"{scheme}://u:{reference}@gitlab.com/db"

    # The second mention is the trigger; the first line alone is the control.
    duplicated = f"{head}\n# token is {reference}"
    masked, hits = scrub_shapes_with_hits(duplicated)
    assert masked == duplicated, "a complete reference must not become a masked credential"
    store = VariableStore(cwd=".")
    assert store.redact(duplicated) == duplicated
    assert store.redaction_values() == []
    opaque_value = "DuplicateNeighbor" + "Synthetic9X7"
    opaque_head = head.replace(reference, opaque_value)
    assert opaque_value not in scrub_shapes(opaque_head), "a genuine opaque DSN must still mask"
    assert (
        rs.shape_report(hits).reached_model is False
    ), f"a duplicated placeholder files a rotation demand: {masked!r}"

    _, single_hits = scrub_shapes_with_hits(head)
    assert rs.shape_report(single_hits).reached_model is False


def test_a_duplicated_real_secret_still_escalates() -> None:
    """The conservative direction the fix must NOT trade away.

    A genuinely half-masked real secret — the marker over the head of the value
    and its own characters readable in a second, unmasked mention — is a real
    survivor and must keep asking for a rotation. A JSON manifest would carry any
    earlier victim of a placeholder check; the ticket expected this arm before merge.
    """
    import local_operator.redaction_shapes as rs

    scheme = "post" + "gres"
    secret = "qA2S3n7x9" + "Zk4Wm1B4dR6"  # noqa: S105 - fabricated, assembled here
    text = f"{scheme}://u:{secret}@gitlab.com/db\n# pw is {secret}"

    _, hits = scrub_shapes_with_hits(text)
    (hit,) = [h for h in hits if h.label == "dsn-password"]
    assert hit.exposed is True
    assert rs.shape_report(hits).reached_model is True


def test_a_degenerate_single_repeated_character_run_is_contained() -> None:
    """A 64-character run of ONE repeated character is a placeholder, not a secret.

    Zero entropy and a distinct-character count of 1; no real token is spelled
    that way. The existing predicate already classes it a placeholder (the single
    repeated character clause), so the fix covers it with no new discriminator —
    recorded here because the ticket asked for its disposition to be read rather
    than assumed.
    """
    import local_operator.redaction_shapes as rs

    scheme = "post" + "gres"
    degenerate = "b" * 64
    assert rs.is_placeholder_component(degenerate) is True
    text = f"{scheme}://u:{degenerate}@gitlab.com/db\n# token is {degenerate}"
    _, hits = scrub_shapes_with_hits(text)
    assert rs.shape_report(hits).reached_model is False


def test_a_mask_that_stopped_inside_a_credential_is_an_exposure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial mask is an EXPOSURE, and only the window half can see it.

    The shape this grading exists for is a mask that stopped INSIDE a credential:
    the pattern captured less than the credential, so the marker was written over
    the captured part and the rest stayed readable. The whole-value question cannot
    see that — it reads the text as delivered, and the marker sits where the head of
    the value would be — so the window half is the only thing between that mask and
    a silent compromise, and a case that pins the whole-value half alone leaves it
    deletable (agent review R1, F1: of the corpus's 183 graded hits, not one needs
    this half).

    The mirror is asserted with it, so the case cannot be satisfied by a guard that
    escalates on any mask at all.
    """
    import local_operator.redaction_shapes as rs

    # Both window arms must answer this case, so pin the OTHER one here: at this
    # value's 15 windows the crossover picks the per-window search arm, which left
    # `_present_windows` (the gated pass, and the arm the incident itself took)
    # pinned by no test at all (agent review R2, C2).
    monkeypatch.setattr(rs, "_searches_are_cheaper", lambda keys: False)

    value = "p@ssw0rd-at-the-tail"
    hit = rs.ShapeHit(label="dsn-password", value=value, window=value)
    tail = value[6:]  # what a mask that stopped after six characters left readable

    # Only a run of the value is readable, and the whole value is not in the text
    # because the marker is where its head was: the seam is the whole test.
    partial = rs._only_fully_masked([hit], f"PASSWORD={REDACTION_MARKER}{tail}")[0]
    assert (partial.complete, partial.exposed) == (False, True)
    # And the exposure is a compromise the session reports as one: this is the
    # predicate behind the escalated notice, so the case cannot pass by grading a
    # hurt hit that nothing acts on.
    assert rs.shape_report([partial]).reached_model is True

    # The mirror: the marker and nothing else of this value — contained, claimable.
    contained = rs._only_fully_masked([hit], "PASSWORD=" + REDACTION_MARKER)[0]
    assert (contained.complete, contained.exposed) == (True, False)


def test_the_exposure_grader_inherits_the_name_release_and_nothing_wider() -> None:
    """A partly-masked NAME-spelled value files no rotation demand; a real token still does.

    ``_exposure_claimable`` reuses ``_value_is_not_a_credential`` (strong arm), so the
    store-grammar clause there (R1-2) reaches the grader as well as the mask: a value
    spelled like a store name that a rule masked only in part is UNCLAIMABLE, which
    means it neither claims containment nor escalates. That is the intended reading
    (an entry name must not file a rotation ticket), and the mirror is asserted with
    it so the case cannot pass by a grader that never escalates.

    FAIL-ON-REVERT: the store-grammar clause in ``_value_is_not_a_credential``. Without
    it the NAME-spelled value is claimable, its surviving tail grades ``exposed`` and
    ``reached_model`` flips to True.
    """
    import local_operator.redaction_shapes as rs

    def graded(value: str) -> tuple[bool, bool]:
        hit = rs.ShapeHit(label="dsn-password", value=value, window=value)
        # The mask stopped six characters into the value: the tail is still readable.
        text = f"PASSWORD={REDACTION_MARKER}{value[6:]}"
        graded_hit = rs._only_fully_masked([hit], text)[0]
        return graded_hit.exposed, rs.shape_report([graded_hit]).reached_model

    assert graded(STORE_ENTRY_NAME) == (False, False)
    # ...and a value that is NOT spelled like a name keeps the escalation.
    assert graded("Zk4Wm1B4" + "dR6-tail9") == (True, True)


def test_the_fragment_floor_is_pinned_from_both_sides() -> None:
    """``_FRAGMENT_WINDOW`` is the floor this check is built on, and it is pinned.

    It is the shortest run of a credential the pass will call readable material, so
    the constant is load-bearing in both directions and nothing else in the suite
    can see either end: the corpus contains no case whose grading depends on it
    (agent review R1, F3 — the whole test file stays green at 7, and the predicate
    restatement cannot disagree about a case the corpus does not hold). The pin is
    therefore behavioural rather than an equality against the constant: a run of
    exactly the floor survives a mask seam, and a run one character shorter does
    not, so the pair fails if the floor moves either way.
    """
    import local_operator.redaction_shapes as rs

    six = "abcdef"
    # The value straddles the mask: the whole-value half cannot see it (the marker
    # is between its halves) and the window half can (its characters are back
    # together once the marker is stripped). At a floor of 7 the value has no window
    # and this becomes contained.
    hit = rs.ShapeHit(label="password", value=six, window=six)
    assert rs._only_fully_masked([hit], f"k=abc{REDACTION_MARKER}def\n")[0].exposed is True

    # One character below the floor: the same shape has no window at all, so nothing
    # of it is readable material. At a floor of 5 this becomes an exposure.
    five = "abcde"
    shorter = rs.ShapeHit(label="password", value=five, window=five)
    assert rs._only_fully_masked([shorter], f"k=ab{REDACTION_MARKER}cde\n")[0].exposed is False


# --- what the classification COSTS --------------------------------------------
#
# The half of this pass that grades a hit used to ask the text one question per
# hit — ``value in text`` — and the text is megabytes, so the price was
# ``hits x bytes``: five session runtimes on this machine were found frozen for 1.5
# to 7.2 hours with 100% of their event-loop thread sampled inside its C-level
# search, heartbeats stale for hours, and every control call (``lop stop``,
# ``steer``, ``cancel``) refusing, because they all marshal onto the busy loop. The
# tests below are the structural half of the fix: they count the WORK, in bytes
# walked, and assert that the hit count does not appear in it — never a stopwatch,
# for the reason AGENTS.md records under "Prefer a structural invariant to a
# numeric one".

#: One credential row, repeated. A large tool result or transcript body carries the
#: same command and the same result over and over, so this is the shape the pass is
#: expensive on — and the one the old per-hit scan made quadratic, because the hits
#: multiply while the text stays a single string. Built from ``SENTINEL`` so this
#: file still spells no credential-shaped literal of its own.
_HIT_ROW = "MONGO_DSN=" + SENTINEL + "\n"


def _distinct_row(index: int) -> str:
    """One row carrying a credential no other row carries.

    The USERNAME is deliberately the same in every row and the VALUE's tail is what
    varies: the credential the pass grades is the value, so distinct usernames would
    still be one credential to grade and would never reach the key count this fixture
    exists for.
    """
    tailed = SENTINEL.replace(SENTINEL_FRAGMENT, f"{SENTINEL_FRAGMENT}-{index:04d}")
    return "MONGO_DSN=" + tailed + "\n"


#: Filler with no anchor in it at all, so the credential rows are the only thing
#: the pass has to grade.
_PAD_ROW = "a line of ordinary text with nothing shaped in it whatsoever\n"


def _rows_text(rows: int, size: int, *, distinct: bool = False) -> str:
    """``rows`` credential rows inside about ``size`` bytes of text."""
    body = "".join(_distinct_row(index) for index in range(rows)) if distinct else _HIT_ROW * rows
    return body + _PAD_ROW * max(0, (size - len(body)) // len(_PAD_ROW))


#: A credential long enough to carry many WINDOWS, which is the half of the check the
#: cost tests could not see: the sentinel's own value asks 11 distinct windows of the
#: text, the credential below asks 51, and the per-window search arm walks the text
#: once for each. The tail is a counting sequence rather than a repeated character
#: because the windows are what that arm searches for, and a run of one character
#: collapses into a single key. Derived from ``SENTINEL`` again, so the file still
#: spells no credential-shaped literal of its own.
_LONG_VALUE = SENTINEL_FRAGMENT + "".join(f"{index:02d}" for index in range(20))
_LONG_ROW = "MONGO_DSN=" + SENTINEL.replace(SENTINEL_FRAGMENT, _LONG_VALUE) + "\n"


def _long_rows_text(rows: int, size: int) -> str:
    """``rows`` copies of the LONG credential inside about ``size`` bytes of text."""
    body = _LONG_ROW * rows
    return body + _PAD_ROW * max(0, (size - len(body)) // len(_PAD_ROW))


#: The real ``_SurvivalIndex._readable_text``, captured here so the wrapper
#: :func:`_grading_work` installs can call it without chaining onto a wrapper an
#: earlier call left on the class.
_ORIGINAL_READABLE_TEXT = redaction_shapes._SurvivalIndex._readable_text


class _CountingText(str):
    """A str that counts the BYTES searched on it by the whole-text arms.

    ``value in text`` is a C-level walk of the whole string, and that walk is the
    cost this file measures — the same measure for the old code (one walk per hit)
    and for the new one (one walk per key), which is what lets the before/after
    claim be one number rather than two mechanisms.

    A search can land on a DERIVED string rather than on the object the caller
    holds: the window half reads the text with the marker stripped, which is a
    different string whenever the text carries a marker — and every graded fixture
    here does, because a mask is what put the marker there. Such a copy is built
    with the caller's ``sink`` so its walks are counted with the caller's; a private
    counter on the copy would be read by nobody, which is exactly how the window
    half's searches went unmeasured (agent review R1, F2).
    """

    #: Declared on the CLASS, not set only per instance: the derived copies built in
    #: ``__new__`` are typed from this annotation, and without it pyright reports
    #: three errors on the sink reads below (agent review R2, C1).
    _sink: list[int]

    def __new__(cls, value: str, sink: list[int] | None = None) -> "_CountingText":
        text = super().__new__(cls, value)
        text._sink = sink if sink is not None else [0]
        return text

    @property
    def scanned(self) -> int:
        """The bytes searched on this object and on every copy sharing its sink."""
        return self._sink[0]

    def __contains__(self, key: str) -> bool:
        self._sink[0] += len(self)
        return super().__contains__(key)


def _grading_work(text: str, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int, int]:
    """The work grading ``text`` costs: ``(searched, passed over, credentials)``.

    Both arms are counted, so neither can hide from the assertion: the whole-text
    searches through :class:`_CountingText` — including the ones the window half
    makes on the marker-stripped copy of the text, which is where most of its cost
    went unmeasured — and the one-pass arms by wrapping the two helpers that read the
    text at once. The hits come from the real pass over the real fixture, so what is
    measured is the shipped composition rather than a hand-built approximation of it.
    The third number is how many DISTINCT credentials were graded, which is what
    decides which arm runs.
    """
    from local_operator import redaction_shapes as rs

    scrubbed, hits = scrub_shapes_with_hits(text)
    assert hits, "the fixture graded no hits, so measuring it would prove nothing"
    # The fixture has to reach BOTH halves: an EXPOSED hit is answered by the
    # whole-value half alone, and the window half — where the quadratic term lived
    # — would never be measured. Every hit this shape produces is contained, so the
    # fixture is the shape the pass is expensive on rather than a special case.
    assert not any(hit.exposed for hit in hits), "the fixture short-circuits the window half"
    counted = _CountingText(scrubbed)

    # The window half asks its questions of ``_readable_text()``, which is the text
    # with the marker stripped — a COPY, when there is a marker to strip, and one the
    # caller never holds. That lookup is the window half's whole cost, so the copy is
    # given the sink of the text THIS call handed in: without it the long-credential
    # fixture below reported 1.86 walks while its window half was asking 51 questions
    # of the text (agent review R1, F2).
    #
    # The original is taken from the module rather than from the class: this helper is
    # called several times per test with one monkeypatch, and a wrapper that captured
    # the class attribute would chain onto the previous call's wrapper and hand its
    # answer back — measuring the second fixture with the first fixture's meter, which
    # is the same blindness one layer down.
    def counted_readable(index: Any) -> str:
        readable = _ORIGINAL_READABLE_TEXT(index)
        if isinstance(readable, _CountingText):
            # No marker to strip: the readable text IS the counted text the caller
            # handed in, and counting it counts these searches with it.
            return readable
        sink = getattr(getattr(index, "_text", None), "_sink", None)
        if sink is None:
            # A text this meter did not hand in: the wrapper stays on the class for
            # the rest of the test, and ``scrub_shapes_with_hits`` reads its own text
            # before every measured call. Those searches are not the measurement, so
            # the text is handed back untouched.
            return readable
        return _CountingText(readable, sink)

    monkeypatch.setattr(rs._SurvivalIndex, "_readable_text", counted_readable)
    passed = 0

    def account(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal passed
            passed += len(args[0])
            return original(*args, **kwargs)

        return wrapper

    for name in ("_present_windows", "_present_heads"):
        original = getattr(rs, name, None)
        if original is None:
            # A tree with no one-pass arm at all: its per-hit searches are then the
            # whole measurement, which is exactly what this test exists to catch,
            # and the assertion below still reports the bytes it walked.
            continue
        monkeypatch.setattr(rs, name, account(original), raising=False)
    rs._only_fully_masked(hits, counted)
    return counted.scanned, passed, len({hit.value for hit in hits})


def test_grading_never_costs_a_walk_of_the_text_per_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four times the hits over the same text must not cost four times the work.

    This is the defect itself, measured the way the freeze measured it. The grading
    half used to be one whole-text search per hit, so the same bytes walked four
    times as far when the hits quadrupled — which is what turned a 50 s replay into
    a runtime that had to be SIGKILLed by hand. The bound is on WORK (bytes walked
    by a search or a pass), which is a fact about the code rather than about this
    machine, so it cannot flake on a loaded runner.
    """
    size = 256_000
    few_text = _rows_text(rows=200, size=size)
    many_text = _rows_text(rows=800, size=size)
    few = _grading_work(few_text, monkeypatch)
    many = _grading_work(many_text, monkeypatch)
    assert sum(many[:2]) <= sum(few[:2]) * 1.5, (
        f"grading got more expensive with the hit count: {few} -> {many} bytes walked "
        f"over {size} bytes of text"
    )

    # And at a FIXED hit density, four times the text costs about four times the
    # work, not sixteen: cost per byte is what rose with size in the measurements
    # this change came from (1.19 -> 2.63 us per byte from 64 KB to 512 KB), and it
    # rose because the hits rose with the size.
    quarter_text = _rows_text(rows=200, size=64_000)
    whole_text = _rows_text(rows=800, size=256_000)
    quarter = _grading_work(quarter_text, monkeypatch)
    whole = _grading_work(whole_text, monkeypatch)
    quarter_rate = sum(quarter[:2]) / len(quarter_text)
    whole_rate = sum(whole[:2]) / len(whole_text)
    assert whole_rate <= quarter_rate * 2, (
        f"the cost per byte of grading rises with the size of the text: "
        f"{quarter_rate} -> {whole_rate}"
    )


def test_grading_walks_a_text_at_most_its_keys_worth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The absolute bound, at both ends of the key count.

    One credential repeated: the whole-value half is one search and the window half
    is one search per window of that credential — the arm chosen for a small key
    count, and at most ``(1 + windows)`` walks of the text for the fixture below.
    Four hundred DISTINCT credentials: both halves are past the crossover, so each
    reads the text once whatever the key count — the arm that keeps a text full of
    credentials from costing a walk per credential.
    """
    repeated = _rows_text(rows=400, size=256_000)
    searched, passed, distinct = _grading_work(repeated, monkeypatch)
    assert distinct == 1, f"the repeated fixture graded {distinct} credentials"
    assert passed == 0, "the one-credential fixture took the one-pass arm"
    limit = 40 * len(repeated)
    assert searched <= limit, f"{searched} bytes walked over {len(repeated)}, one credential"

    many = _rows_text(rows=400, size=256_000, distinct=True)
    searched, passed, distinct = _grading_work(many, monkeypatch)
    assert distinct == 400, f"the distinct fixture graded {distinct} credentials"
    # One walk of the text is the marker probe that decides whether the window half
    # has anything to strip at all; the arms themselves are the one-pass ones.
    assert searched <= len(many), f"{searched} bytes searched for {len(many)}"
    assert passed <= 4 * len(many), (
        f"the many-credential fixture walked {searched + passed} bytes over "
        f"{len(many)}: the one-pass arms must not scale with the key count"
    )


def test_a_long_credential_is_measured_where_its_cost_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window half's walks are counted, not just the whole-value half's.

    The arm the window half takes while its key count is small is one C-level search
    per WINDOW of the credential, and those searches run on the marker-stripped copy
    of the text — so a meter that reads only the object the caller holds sees none of
    them. The sentinel's own value carries 11 distinct windows; the long credential
    below carries 51, and it is the one whose cost the meter has to show.

    The floor asserted here is the window count itself, which is what makes this a
    test of the instrument rather than of the code: the fixture below reported 1.86
    walks on the old meter, and no such report can reach 51 windows' worth of walks
    without counting those searches (agent review R1, F2).
    """
    import local_operator.redaction_shapes as rs

    text = _long_rows_text(rows=400, size=256_000)
    searched, passed, distinct = _grading_work(text, monkeypatch)
    # The credential as the pass grades it — the value ON the hit, which is what the
    # window half keys its windows on — rather than the literal the row was built
    # from: the DSN rule hands over part of what the row carries.
    (value,) = {hit.value for hit in scrub_shapes_with_hits(text)[1]}
    windows = len(value) - rs._FRAGMENT_WINDOW + 1

    assert distinct == 1, f"the long-credential fixture graded {distinct} credentials"
    assert passed == 0, "the long-credential fixture took the one-pass arm"
    # The floor is the window count, at half the fixture's length: not a byte-exact
    # claim about which strings get walked, but one only a meter that counts the
    # window half's searches can reach.
    assert searched >= windows * len(text) // 2, (
        f"{searched} bytes searched over {len(text)} for {windows} windows: the meter "
        "is not counting the window half's walks"
    )
    # And it is still bounded by the windows, the whole-value search and the marker
    # probe: the 400 hit rows do not appear in it.
    assert searched <= (windows + 4) * len(
        text
    ), f"{searched} bytes walked for {windows} windows over {len(text)} bytes of text"


def test_the_single_pass_arm_verifies_the_whole_value_it_claims() -> None:
    """The one-pass arm's key is only a CANDIDATE: the value is checked in full.

    ``_present_heads`` is the arm taken once the key count passes the crossover, and
    it is keyed on each value's own first ``_FRAGMENT_WINDOW`` characters. A text can
    carry that head without carrying the credential — a name that starts like a
    token, a shorter value that prefixes a longer one — so every candidate is sliced
    against the whole value before it enters the answer. Deleting that slice leaves
    the whole suite green (agent review R1, F5), which is why it is pinned here
    directly: through the composed pass the window half usually reaches the same
    verdict by its own route, so the difference only shows on the narrow
    marker-bearing shape that ``_credential_fragments_survive`` records as a limit.
    """
    import local_operator.redaction_shapes as rs

    head = "verification-head-9"
    # The head's six characters, and nothing after them: a candidate, not a hit.
    assert rs._present_heads("text with verification-XXXX nothing else", [head]) == set()
    # The same value in full IS a hit, and a value shorter than the window is looked
    # up at its own length rather than by a window it does not have.
    assert rs._present_heads(f"text with {head} in it", [head]) == {head}
    assert rs._present_heads("PASSWORD=abcde tail", ["abcde"]) == {"abcde"}


def test_the_single_pass_arm_is_total_over_an_empty_value() -> None:
    """The empty value is skipped rather than raising ``IndexError``.

    An empty value has no character to key on, so its key would be ``""`` and the
    head lookup inside ``_present_heads`` would index it at 0. Both callers filter
    it out today (``_SurvivalIndex`` drops it, and ``_credential_fragments_survive``
    returns before the index), which is why this was latent instead of live — but a
    helper whose declared input is a sequence of strings should not depend on two
    callers to stay total (agent review R1, F4).
    """
    import local_operator.redaction_shapes as rs

    assert rs._present_heads("aaa", [""]) == set()
    assert rs._present_heads("aaa", ["", "aaa"]) == {"aaa"}


def test_the_two_arms_of_the_index_are_interchangeable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The arm is a COST decision, so it may never move a mask or a grading.

    Both arms are the same two predicates — one C-level search per key, or one
    gated pass over the text — and which one runs is decided from two measured
    per-byte costs. Forcing each arm over the whole corpus and over the incident's
    own shape is what keeps that a fact about the code rather than an argument.
    """
    from local_operator import redaction_shapes as rs

    texts = [
        *(case.text for case in (*POSITIVE_CASES, *NEGATIVE_CASES)),
        (_HIT_ROW + _PAD_ROW) * 40,
        _HIT_ROW * 40 + _PAD_ROW * 400,
        "".join(_distinct_row(index) for index in range(200)),
    ]

    def grading() -> list[Any]:
        return [
            (
                scrub_shapes_with_hits(text)[0],
                [
                    (hit.label, hit.value, hit.window, hit.complete, hit.exposed)
                    for hit in scrub_shapes_with_hits(text)[1]
                ],
            )
            for text in texts
        ]

    monkeypatch.setattr(rs, "_searches_are_cheaper", lambda keys: True)
    searches = grading()
    monkeypatch.setattr(rs, "_searches_are_cheaper", lambda keys: False)
    passes = grading()
    assert searches == passes, "the arm chosen for cost changed a mask or a grading"


def _corpus_grading() -> str:
    """The corpus's masked text and full hit set, serialised as one digest."""
    canonical = []
    for case in (*POSITIVE_CASES, *NEGATIVE_CASES):
        masked, hits = scrub_shapes_with_hits(case.text)
        canonical.append(
            [
                case.reason,
                masked,
                [[hit.label, hit.value, hit.window, hit.complete, hit.exposed] for hit in hits],
            ]
        )
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


#: What the whole corpus produces TODAY, values included: every masked text, every
#: hit and every grading. Regenerate by printing ``_corpus_grading()`` — and only in
#: the commit that argues why the behaviour moved.
#:
#: Moved on 2026-09-21 by the false-positive fix, and the argument is short because
#: the measurement is: **no pre-existing case moved at all.** The corpus as it stood
#: at ``origin/main`` (308 cases) produces byte-identical masked text, labels, values,
#: windows, ``complete`` and ``exposed`` under this module — measured case by case
#: against ``git show origin/main:local_operator/redaction_shapes.py`` loaded beside
#: it. The digest moves for one reason only: the corpus GREW, to 335 cases, and the
#: added cases are the specification for the fix — 5 compact-JSON positives, 4 counter
#: negatives, one positive per name in ``COUNT_QUALIFIER_NAMES`` (the credential names
#: an any-segment count sweep released in the first version of this change: agent
#: review R1-1, QA round 1 Q-1), and one negative per name in
#: ``COUNT_TAIL_RELEASED_NAMES`` (the boundary the tail arm draws, pinned in the half
#: it releases: QA round 2, Q2-1).
#:
#: MOVED ONCE MORE on 2026-09-21, in the commit that answers agent review R1-1, and
#: the argument is again a measurement rather than a claim: no production code
#: changed in that commit — the diff to ``redaction_shapes.py`` is comments only, so
#: nothing could move — and the digest delta is exactly the one added row. Measured
#: by recomputing this function over the corpus WITHOUT that row under the same
#: module: 341 cases produce ``d76461eb…``, the constant this commit replaces, and
#: 342 produce the value below. The row is ``glpat-lowercase-token-value``, the
#: boundary agent review R1-1 named: an all-lowercase, separator-carrying tail is
#: read as a NAME, and ``origin/main`` masked this one as ``vendor-prefixed-token``.
#: It sits in the NEGATIVE half on purpose, so the accepted residual is a test that
#: fails if a later rule narrows it, rather than a paragraph someone has to trust.
#:
#: Moved AGAIN on 2026-09-21, by the fix for a vendor-prefixed FALSE POSITIVE, and
#: the argument is the same measurement rather than a claim: the 335-case corpus
#: described just above produces a BYTE-IDENTICAL grading under the fixed module
#: (``git show origin/main:local_operator/redaction_shapes.py`` loaded beside it, and
#: ``_corpus_grading()`` computed for that corpus under both modules and compared),
#: so nothing already in the table moved — not a masked text, not a label, not a
#: value, not a window, not a severity. The digest moves because the corpus grew to
#: 341: five negatives for the spellings an ordinary env-var NAME takes in prose
#: (``<prefix>_<name>=<value>``, the dash-joined form, and a fixed-prefix name), and
#: one positive for the npm token's own hex-and-dash spelling, which pins the
#: boundary the new tail predicate must leave alone.
#:
#: Moved on 2026-09-21 a fourth time, by the commit that pinned the MASK MARKER as
#: corpus negatives, and the argument is once again a measurement: this commit's diff
#: to ``redaction_shapes.py`` is EMPTY (tests only), so nothing could move — and the
#: digest delta is exactly the three added rows, measured the same way as the round
#: before it: recomputing ``_corpus_grading()`` over the 342 rows the constant above
#: covered, i.e. this corpus minus the three marker rows, produces that constant
#: byte for byte, and 345 produce the value below. What the three rows change is
#: coverage rather than behaviour: the marker appeared in no row on either half, and
#: its claim — that a message CONTAINING the detector's own output re-fires an
#: incident — now fails against a table instead of against a paragraph.
#:
#: Moved on 2026-09-21 a FIFTH time, by the commit answering agent review R1-1/R1-3 on the
#: marker pin, and the argument is the same measurement rather than a claim:
#: ``redaction_shapes.py`` is untouched in this commit as well (its diff against
#: the merge base ``2a9a737a`` is empty — this is a tests-and-comments change), so
#: nothing could move,
#: and the digest delta is exactly the ONE added row. Measured the same way: recomputing the
#: grading over the 345 rows the constant above covered, i.e. this corpus minus
#: ``npm-config-manage-package-manager-versions=false``, reproduces that constant byte for
#: byte, and 346 produce the value below. The row closes the combination agent review R1-3
#: named — the reported family's dash join CARRYING a value, the one spelling #1399 moved,
#: which the four rows beside it covered only by intersection.
#:
#: Moved on 2026-09-21 a SIXTH time, by the second-wave false-positive fix, and the
#: argument is the same measurement rather than a claim. The 346 rows the constant
#: above covered produce that digest BYTE FOR BYTE under the fixed module —
#: recomputed through this very function with the eleven added rows filtered out, so
#: not a masked text, not a label, not a value, not a window, not a severity moved;
#: and a second, independent check agrees: origin/main's module and this branch's
#: grade all 346 pre-existing rows identically, field for field. The digest moves
#: because the corpus grew to 357, and the added rows are the specification of the
#: fix. Eight negatives: the count trap one ESCAPED newline away (three spellings,
#: the JSON rendering's own), an identifier assigned to another identifier (two
#: rows verbatim from the file whose ``read`` reported them), the guide's
#: two-part secret-renaming form, and a vendor-looking prefix in front of an
#: org/repo PATH — the slash spelling of a string the ``_`` and ``-`` spellings
#: already spared. Three positives, because a narrowing that also stopped masking
#: the credentials arriving IN an escaped rendering would be a leak: a real key one
#: escaped newline after its name, a real key whose line ends where the rendering
#: says it does, and a slash-joined tail that is a token (case plus a digit).
#: MOVED ONCE MORE on 2026-09-21, in the commit that answers agent review R1-1,
#: R1-2, R1-3 and R1-4 — and this one moves for TWO reasons, not one.
#:
#: The corpus grew from 357 rows to 422: 59 positives and 6 negatives, every one of
#: them on a class R1-1 named. ``IDENTIFIER_ARM_NAMES`` crossed with
#: ``IDENTIFIER_ARM_SPELLINGS`` and the digit-free underscore alphabet IS the
#: released class: each of those rows was MASKED at ``origin/main`` and came back
#: with NO HIT AT ALL — nothing registered, so nothing the later exact-value pass
#: could contain — at the revision under review. The hyphenated and digit-carrying
#: neighbours are pinned beside them, on the surface that carries them most often.
#: The six negatives pin what the narrowed arm releases on purpose (three names
#: whose tail is a quantity noun), what the six-character escape spellings do (two),
#: and the one value class the pre-escape judgement releases on the escaped surface
#: BECAUSE it releases it on the real one (one: a type-name-looking first line).
#:
#: AND ONE PRE-EXISTING ROW MOVES, which is the part a digest argument has to name.
#: It is the positive the previous commit added for "a real key whose line ends where
#: the rendering says it does": it masked up to the escape then, and it masks the
#: WHOLE run now, because R1-2 measured that stopping there left a credential's tail
#: readable under a hit still graded ``complete=True`` — and left it readable with no
#: hit and no registration at all when the run before the escape was shorter than the
#: floor. Exactly ONE of the 357 rows the previous constant covered moves, measured
#: by grading all 357 through that revision's module and this one, field for field;
#: it moves in the direction that keeps a credential out of the context window.
#:
#: MOVED AGAIN on 2026-09-21, in the commit that answers agent review R2-F2, and this
#: one has the shape of a measurement too: the corpus grew from 422 rows to 423 — ONE
#: added positive, the doubled-backslash spelling of a literal backslash before a
#: credential word — and the 422 rows the constant above covered produce THAT digest
#: byte for byte under the fixed module, recomputed through this very function with
#: the added row filtered out. So not a masked text, not a label, not a value, not a
#: window, not a ``complete``, not an ``exposed`` moved for any pre-existing row. The
#: added row is the specification of the fix and it is the only row whose grading
#: moves: at the revision above it came back with NO hit and nothing registered (the
#: value readable), and it now carries ``credential-assignment`` as complete and
#: contained. The class is a credential that LOST its mask, which is why the row is
#: pinned in the POSITIVE half rather than argued about in prose.
#: MOVED ON 2026-09-22, in the commit that stops the pass masking a store NAME in a
#: credential-flag position, and the argument is once again a measurement rather than a
#: claim — with a particular shape this time, because the module change is INVISIBLE to
#: the corpus that existed. Grading the 423 rows the constant above covered under the
#: ``origin/main`` module and under this one, field for field, produces byte-identical
#: digests (``2a29fe4c…`` both times, measured beside `git show
#: origin/main:local_operator/redaction_shapes.py` loaded as a second module), and the
#: digest moves for one reason only: the corpus GREW, 423 -> 438, and the 15 added rows
#: are the specification for the fix. Five positives are the VALUE side the release must
#: not reach — an issuer token, the two underscore-joined phrases of the identifier arm
#: (the class R1-1 measured), a single unseparated token, and a padded base64 value — and
#: ten negatives are a store NAME in that position: the guide's own publish command and
#: its ``cat``/``grep`` renderings, the same name under four other flag spellings, the
#: ``=`` spelling, and the two-part form whose right half is not a credential word
#: either.
#:
#: **The behaviour change the digest is too coarse to see, stated here instead.** Twelve
#: argument spellings stop being masked — the store NAME under each flag in the rule's
#: vocabulary, both separators, the two-part form, and the ``--token ABC_123_XYZ``-shaped
#: residual the corpus pins as a negative — and NO row anywhere gains a mask. The corpus
#: could not see any of them because every flag-carrying row it already had was either a
#: VALUE (which still masks) or a NAME whose tail was a credential word (which was
#: already released), which is exactly why the rows were added rather than argued about.
#:
#: **The constant the recovered commit carried was STALE, and it is re-derived here
#: rather than trusted.** That commit's module and corpus were recovered from a subagent
#: killed mid-task, and no test had been run against them before it was committed. Graded
#: as they stand, the corpus produces ``946670a4…``, not the ``4cc31872…`` the commit
#: recorded — written before its last corpus edit, and invisible to the suite for exactly
#: the reason this constant exists: the one arm that would have caught it is the arm the
#: constant belongs to, and a wrong constant fails only when someone runs it.
#: The ARGUMENT above is what makes the correction safe, and it survives re-derivation
#: unchanged: replaying it through this same function with the base module loaded beside
#: the head one reproduces ``2a29fe4c…`` for the 423 rows that existed at ``bf48ca47``
#: under BOTH modules, field for field, so the move is the corpus's growth (423 -> 438)
#: and not a behaviour change on any pre-existing row.
#:
#: MOVED ONCE MORE ON 2026-09-22, in the commit that refuses the EXPOSURE CLAIM for the
#: flag rule's word-shaped over-mask, and the argument is the same shape: no pre-existing
#: row moved — the 438 rows above produce ``946670a4…`` byte for byte under this module
#: too, measured by grading every one of them field for field with
#: ``git show 1e8d33e6:local_operator/redaction_shapes.py`` loaded as a second module —
#: and the digest moves for the corpus's growth alone, 438 -> 439: one positive that puts
#: the word TWICE in the line, so the whole-value half of the exposure question answers
#: yes for reasons that have nothing to do with the mask. That row is the second specimen
#: the operator reported — a 33 KB documentation read escalated to a "rotate it" demand
#: for the word ``when`` — and ``test_only_the_documented_positive_case_escalates`` now
#: referees it like every other positive.
#:
#: MOVED ONCE MORE ON 2026-09-23, in the round-1 remediation, and here the argument has
#: TWO halves because two different things happened in one commit.
#:
#: 1. **The module change is INVISIBLE to the corpus, measured.** Narrowing the flag
#:    rule's prose refusal from ``len < _ASSIGNED_VALUE_MIN_CHARS`` (eight) to
#:    ``len <= _FLAG_PROSE_MAX_CHARS`` (four) restores the escalation for every
#:    five-, six- and seven-character value, and the corpus's only flag-position
#:    word is the FOUR-character ``when`` row — refused by both bounds. So: the 442
#:    rows below graded with ``git show f6f58eb7:local_operator/redaction_shapes.py``
#:    loaded as a second module produce this same ``a755ab0e…`` byte for byte, and the
#:    bound is separately shown to be insensitive across the whole range — grading the
#:    439-row corpus with the refusal refusing bare words up to 4, 5, 6, 7, 8, 11 and 15
#:    characters all give ``ff40e831…``, while refusing only up to 3 gives ``96341322…``
#:    (it stops refusing the ``when`` row). Four is the narrowest bound that keeps that
#:    row contained, which is why the boundary is pinned by a test rather than by a row:
#:    the rows that would separate five from nine have to ESCALATE, and the corpus holds
#:    exactly one escalating case by construction.
#:
#: 2. **The corpus grew by three rows, which is what moves the constant.** Measured by
#:    recomputing over the corpus WITHOUT them under this same module: the 439 rows it
#:    had produce ``ff40e831…`` field for field, so nothing pre-existing moved. The new
#:    rows are two negatives and one positive from agent review R1-3 and R1-4 — the
#:    TWO-PART spelling of the accepted residual (once with a separator in each half and
#:    once with none, because the two halves are read by shape alone and so need no
#:    separator at all: wider than the one-part release, and it had no row), and the
#:    ONE-WORD store name the release does NOT reach (``normalize_credential_key("prod")``
#:    is ``PROD``, so the arm's separator requirement leaves it masked). Both were found
#:    by a differential rather than stated by the table, which is the thing this constant
#:    exists to stop.
_CORPUS_GRADING_DIGEST = "a755ab0e8960419f719323ae343ef725e9f8662f278b1bfc66ba0eef58406f57"
#: MOVED on 2026-09-23 by the fix for the TYPE-ANNOTATION false positive, and the
#: argument is the measurement this constant's history always asks for, taken the
#: same way: the 423 rows the constant above covered produce
#: ``2a29fe4c…`` BYTE FOR BYTE under the fixed module (``git show
#: origin/main:tests/unit/secrets/credential_shape_corpus.py`` loaded beside
#: ``origin/main``'s module and this one, ``_corpus_grading()`` computed for that
#: corpus under both and compared) — so not a masked text, not a label, not a
#: value, not a window, not a ``complete``, not an ``exposed`` moved for any
#: pre-existing row. The digest moves because the corpus grew to 452: 20 negatives
#: for the type annotations the assignment rule was masking, 8 positives for the
#: credentials spelled like them, and one negative for the residual this release
#: accepts.
#:
#: FIFTEEN of the 20 added negatives move, and they all move the SAME way — from
#: masked to readable — which is the whole claim of the fix; the other five were
#: already released by another rule (a bare primitive below the value floor, an
#: annotation carrying ``[``, a keyword argument in a function signature), so they
#: are regression rows rather than behaviour rows. TWO of the fifteen ESCALATED
#: before the fix, and that is the cost this change removes: a two-argument Rust
#: generic and a two-primitive TypeScript generic both graded ``exposed``, because
#: the mask covered the truncation of the type and left its tail readable — which
#: is a rotation demand for a type annotation, and one of them stopped a release
#: pending a verdict. NONE of the 8 added positives moves: they were masked before
#: and they are masked now, which is what makes them evidence that the clause is
#: scoped rather than broad.
#: MOVED AGAIN on 2026-09-23, in the R1-1 remediation, and the argument has the same
#: two halves as the move above it.
#:
#: 1. **The MODULE change moved no pre-existing row, measured.** The confinement is
#:    now enforced (a digit outside a primitive name, and a lowercase base, each stop
#:    the release — see :func:`_carries_a_non_primitive_digit`), and the 471 rows of
#:    the recovered corpus graded with ``git show 7a0d3cbc:local_operator/redaction_shapes.py``
#:    loaded as a second module produce ``bd30424e…`` BYTE FOR BYTE under BOTH modules.
#:    That is the whole safety claim of this round: the enforcement narrowed the
#:    release class the branch introduced and touched nothing the branch had not.
#:
#: 2. **The corpus grew by ELEVEN positives and ONE negative, which is what moves the
#:    constant.** The eleven are the DIGIT-CARRYING and LOWERCASE-BASE half of the
#:    residual class plus the primitive-argument spellings — all of them released WHOLE
#:    with no hit at all before this round, and all of them things the corpus had no row
#:    for because it pinned only the digit-free spelling (agent review R1-1). They sit
#:    in ``TYPE_ANNOTATION_POSITIVES`` because they MUST mask, and the table's count
#:    moved 8 -> 19 with them (``NEGATIVE_CASES`` moved 194 -> 195 for the one negative:
#:    the same digit-free passphrase with its underscore removed, which the arm still
#:    releases and is therefore a boundary of the confined arm rather than a miss). Both
#:    figures are read off the assembled tuples rather than counted by hand, and the
#:    whole-line totals agree: 471 graded rows became 483, which is 11 positives and 1
#:    negative. The
#:    wide-arm assertion is pinned to the table's length rather than to a stale ``8``, so
#:    a positive row with no discriminating reading fails instead of sitting inert.
#:
#: MOVED ONCE MORE on 2026-09-23, in the R2-1 remediation, and the argument is again a
#: measurement rather than a claim:
#:
#: 3. **The MODULE change moved exactly ONE pre-existing row, and it moved in the safe
#:    direction.** The credential-stem base gate is applied to the BASE unconditionally
#:    (``if _base_is_a_credential_stem(base): return False``, agent review R2-1), so
#:    ``Pass<Word>`` — a credential stem over a CamelCase argument, previously the
#:    ACCEPTED RESIDUAL and released whole with no hit — is now masked. Measured by
#:    grading all 483 pre-existing rows under both modules: one row moves, and it is
#:    that one. The other direction is measured too, because a base gate is only safe if
#:    it is silent about a type's own base: ``Vec<String>``, ``Option<Vec<u8>>``,
#:    ``Arc<Mutex<String>>``, ``Map<string, string>``, ``HashMap<String,String>``,
#:    ``Result<String,Error>``, ``&str`` and ``std::collections::HashMap`` are released
#:    identically before and after. The residual the arm still accepts is
#:    ``Correcthorse<Battery>`` — ``Ident<Ident>`` with a base no one chooses a password
#:    with — and it is a corpus row rather than a paragraph.
#:
#: 4. **The round's corpus change is ONE promotion and SIX additions.** ``Pass<Word>``
#:    is promoted out of the released half, so ``NEGATIVE_CASES`` moved 195 -> 194: the
#:    residual lost a member to the refusal rather than gaining one. Six credential-stem
#:    positives are added beside it — ``Pass<Phrase>``, ``Passphrase<Word>``,
#:    ``Passkey<Word>``, ``Auth<Token>``, ``Login<Secret>`` and ``Pass<Vec<u8>>`` — which
#:    is what takes ``TYPE_ANNOTATION_POSITIVES`` 19 -> 26. Both counts are measured from
#:    the assembled tuples, not counted by hand. The two digit rows whose reason line
#:    named a condition the row does not exercise are corrected in the same change
#:    (agent review R2-3).
#:
#: MOVED ONCE MORE on 2026-09-23, in the R3-1 remediation, and the argument has the two
#: halves this constant's history asks for:
#:
#: 5. **The MODULE change moved NOTHING, and that was measured before the corpus grew.**
#:    ``_base_is_a_credential_stem`` now reads the base's LEAF as well as the whole base,
#:    and ``is_credential_name`` is handed that same leaf (agent review R3-1, through one
#:    ``_type_token_leaf`` helper shared by both call sites), so the qualified class — 360
#:    of 360 combinations of 5 module prefixes, 12 stem leaves and 6 argument shapes — went
#:    from RELEASED with no hit to MASKED with a real hit, and the reference-marked spelling
#:    went with it (the same read, the same fact one marker over). Graded against the corpus
#:    as it stood, the digest was BYTE FOR BYTE the constant it replaced, computed under the
#:    fixed module: no pre-existing row moves in either direction, because the corpus had NO
#:    qualified or reference-marked stem row at all — which is precisely why nothing could
#:    red on R3-1, and that is the gap R3-2 is about.
#:
#: 6. **The corpus change is THREE additions, and they are the whole of the move.** They are
#:    a qualified credential-stem base with no argument list, the same qualification with an
#:    argument list, and the reference-marked spelling. All three are masks, so
#:    ``POSITIVE_CASES`` moves 295 -> 298 while ``NEGATIVE_CASES`` is unchanged at 194, and
#:    ``TYPE_ANNOTATION_POSITIVES`` moves 26 -> 29. Both counts are measured from the
#:    assembled tuples. Every added row is 8 characters or longer ON PURPOSE: below the
#:    assignment rule's own value floor nothing matches at ANY revision (``a::Pass`` is
#:    released at this head and at ``origin/main`` alike, while the type clause refuses it),
#:    so a shorter row would pin a reading neither revision can reach.
#:
#: MOVED ONCE MORE on 2026-09-24, in the R4-1 remediation, and the argument again has the
#: two halves this constant's history asks for:
#:
#: 7. **The MODULE change moved NOTHING, measured before the corpus grew.** The two
#:    release-side gates now read EVERY ``::`` segment of the base through one
#:    ``_type_token_segments`` extraction (agent reviews R3-1 and R4-1) instead of the
#:    whole base plus its leaf, so the interior-stem class went from RELEASED with no hit
#:    to MASKED with a real hit. Graded against the corpus as it stood, the digest is BYTE
#:    FOR BYTE the constant it replaced, computed under the fixed module: no pre-existing
#:    row moves in either direction, because no corpus row contained a ``a::b::c`` path
#:    whose MIDDLE segment is credential-shaped — which is precisely why nothing could red
#:    on R4-1, and that is the gap R4-3 is about. The widening can only ever refuse a
#:    release, so the ``_STEM_BASE_STAYS_RELEASED`` half is unmoved by it.
#:
#: 8. **The corpus change is FIVE additions, and they are the whole of the move.** They are
#:    an interior stem with no argument list, the same over an argument list, an interior
#:    credential WORD with a type name after it, two interior positions in one path, and an
#:    interior stem behind a reference marker. All five are masks, so ``POSITIVE_CASES``
#:    moves 298 -> 303 while ``NEGATIVE_CASES`` is unchanged at 194, and
#:    ``TYPE_ANNOTATION_POSITIVES`` moves 29 -> 34. Both counts are measured from the
#:    assembled tuples. Every added row is 8 characters or longer ON PURPOSE, for the
#:    floor reason recorded above.
#:
#: 9. **The corpus change is EIGHT additions, and they are the whole of the move.**
#:    Five negatives pin the operator's kebab-case harm (a readable hyphen phrase
#:    under a bare ``key``, the compact flag read, a ``?key=`` query, and the
#:    ``flagKey`` argument that is never its own match); three positives are the
#:    keep-masking controls for the release's boundary (a strong assignment name,
#:    ``?token=``, and an opaque UUID under ``?key=``). ``POSITIVE_CASES`` moves
#:    303 -> 306 and ``NEGATIVE_CASES`` 194 -> 199; ``TYPE_ANNOTATION_POSITIVES``
#:    is unchanged at 34. Measured the way the history above asks: recomputing over
#:    the 497 rows the constant above covered, under THIS module, reproduces that
#:    constant byte for byte — so no pre-existing row moved in either direction,
#:    and the module change this corpus grew for (the weak-name release's hyphen
#:    join, plus the query rule's value judgement) is invisible to every row that
#:    already existed.
#: 10. **The MODULE change moved NOTHING, measured before the corpus grew, and the corpus
#:    change is EIGHT additions that are the whole of the move.** The module half (agent
#:    review R1-1/R1-2): the assignment rule's deference to a query spelling now judges the
#:    phrase over the QUERY entry's OWN value boundary (the first ``&``, ``#``, quote or
#:    whitespace — one ``_QUERY_VALUE_STOP`` shared with the query rule's value class)
#:    instead of this rule's own ``[^\s]{4,200}`` run, and ``_is_readable_hyphen_phrase``
#:    refuses values the vendor rule's own ``_VENDOR_PATTERN`` covers. Recomputing over the
#:    505 rows the constant above covered, under THIS module, reproduces that constant byte
#:    for byte — so no pre-existing row moved in either direction, which is what makes the
#:    boundary and the exclusion invisible to every row that already existed. The corpus
#:    change: FOUR negatives are the R1-1 boundary rows (the readable phrase with a trailing
#:    ``&env=prod`` / ``&page=2`` / ``#section``, and an ``api_key`` spelling), and FOUR
#:    positives are the keep-masking controls (the opaque value with a trailing ``&page=2``,
#:    ``key=glpat-<name>``, ``?key=sk-<name>``, and an unbroken issuer tail whose label the
#:    R1 head had moved to the vendor rule). ``POSITIVE_CASES`` moves 306 -> 310 and
#:    ``NEGATIVE_CASES`` 199 -> 203; ``TYPE_ANNOTATION_POSITIVES`` is unchanged at 34.
#:    Counts measured from the assembled tuples.
_CORPUS_GRADING_DIGEST = "f1707c1f7bc4b8448998f19e32988b55fdbbb313f76f9ff7ae46de984c708211"
#: MOVED on 2026-10-01 by the secret-NAME fix, and the argument is the measurement
#: this constant's history always asks for: the 513 rows the constant above covered
#: were loaded from ``git show origin/main:tests/unit/secrets/credential_shape_corpus.py``
#: beside ``origin/main``'s module and this one, and every row graded FIELD FOR FIELD (masked
#: text, label, value, window, ``complete``, ``exposed``) under both — **zero moved**,
#: and that corpus under THIS module reproduces ``f1707c1f…`` byte for byte. The
#: digest moves for the corpus's growth alone, 513 -> 522: nine NEGATIVES. Five are the
#: NAME rows (the refusal footer, a bare reference-placeholder flag, a ``secret:`` line
#: carrying the placeholder, the refusal's own ``secret:`` line naming a store entry,
#: and its quoted spelling). Measured against ``origin/main``'s module, the footer, the bare
#: flag, the entry line and the quoted line were MASKED before, and the entry line also
#: REGISTERED the name session-wide; the ``secret:`` line carrying the placeholder was
#: not masked before and is a regression row. The other four are the R1-1 rows that PIN
#: the accepted residual of the name release on the assignment surfaces (a plain ``=``
#: assignment, a docker-compose ``:`` line, an ``export`` line and a JSON field, each
#: carrying a caps+underscore value): all four were MASKED before and none is now.
#: ``POSITIVE_CASES`` is unchanged at 310 and ``NEGATIVE_CASES`` moves 203 -> 212. No
#: value-side coverage moved: the positives that must keep masking (the lower-case
#: ``--secret`` phrase, ``PASSWORD=`` and ``token=`` assignments, the hex ``AES_KEY``,
#: the issuer and padded-base64 ``--token`` values, the five capitals flag values) are
#: all among the 513 rows that did not move (graded field for field against ``origin/main``'s
#: module and corpus: 0 moved; the old corpus under this module is ``f1707c1f…``).
#: MOVED ONCE MORE on 2026-10-03 by the GitHub stateless-token fix, and the
#: argument is the measurement this constant's history always asks for:
#:
#: 11. **The MODULE change moved NOTHING, measured before the corpus grew.** The
#:     ``github-token`` rule gains the stateless ``ghs_`` arm and the ``ghr_``
#:     prefix (see its comment in ``redaction_shapes``), and the 522 rows the
#:     constant above covered were graded field for field (masked text, label,
#:     value, window, ``complete``, ``exposed``) under ``origin/main``'s module
#:     and this one: **zero moved** — that corpus under THIS module reproduces
#:     ``46a1a6fa…`` byte for byte — so the widening is invisible to every row
#:     that already existed, which is the whole safety claim of the fix.
#:
#: 12. **The corpus change is FIVE additions, and they are the whole of the
#:     move.** THREE positives: the stateless installation token itself, the same
#:     value under a credential name (the env-dump spelling — the assignment
#:     grammar refuses a dotted value by design, so this rule is what has to
#:     catch it), and a ``ghr_`` refresh token, a prefix the family had never
#:     covered. TWO negatives: dotted artifact names that open with the ``ghs_``
#:     prefix and stay readable because of the new arm's 20-character segment
#:     floor — the over-match boundary as rows rather than a paragraph.
#:     ``POSITIVE_CASES`` moves 310 -> 313 and ``NEGATIVE_CASES`` 212 -> 214;
#:     ``TYPE_ANNOTATION_POSITIVES`` and ``TYPE_ANNOTATION_NEGATIVES`` are
#:     unchanged at 34 and 20. Counts measured from the assembled tuples.
#:
#:     Under ``origin/main``'s module the three added positives come back
#:     RELEASED whole with no hit — the stateless token was readable in every one
#:     of the added spellings, which is the live gap this change closes; under
#:     this module they are masked whole and contained (``complete`` true,
#:     ``exposed`` false).
#:
#: MOVED ONCE MORE on 2026-10-09 by the vendor-identifier fix (session ``565245718d90``):
#:
#: 13. **The MODULE change moved NOTHING in the corpus as it stood.** The 527 rows the
#:     constant above covered (313 positives, 214 negatives) were graded under
#:     ``origin/main``'s module and this one, masked text per row: **zero moved**. The
#:     change releases only a tail of 8-15 lowercase letters with no separator, and the
#:     corpus's smallest letters-only POSITIVE is the 16-letter ``pk-`` round-1 repro.
#:
#: 14. **The corpus change is the specification:** TEN positives (``VENDOR_REAL_KEY_POSITIVES``:
#:     realistic mixed-case/digit keys, the 16-letter ceiling, a long unbroken lowercase
#:     tail, camelCase and digit-carrying identifiers that the rule's bet keeps masking, and
#:     one ``<prefix>_<word>=<value>`` pair that agent review R1 requires to keep masking)
#:     and SIX negatives (``VENDOR_IDENTIFIER_NEGATIVES``: the reported identifier in a bare,
#:     ``def``, dotted-call, JSON-key, TypeScript-export and spaced-assignment position).
#:     ``POSITIVE_CASES`` moves 313 -> 323 and ``NEGATIVE_CASES`` 214 -> 220. The six
#:     negatives are MASKED under ``origin/main``'s module and released under this one; the
#:     ``=value`` positive is masked under BOTH.
#:
#: MOVED ONCE MORE on 2026-12-16 by the trailing-slash vendor-path and shared
#: ``npmrc-auth-token`` program auth-lookup guard fixes:
#:
#: 15. **The MODULE change moved NOTHING in the pre-existing corpus, measured before the
#:     corpus grew.** All 543 pre-existing rows (323 positives, 220 negatives) were graded
#:     field for field (masked text, label, value, window, ``complete``, ``exposed``) under
#:     ``origin/main``'s ``redaction_shapes.py`` and this module: **zero moved** — the
#:     543-row corpus reproduces ``c878ef5c…``
#:     (``c878ef5cc134d864afeda25990359d0af5e0d4ebb78a75d990a361f34146dcb3``)
#:     byte for byte under both modules.
#:
#: 16. **The corpus change is FIFTEEN specification rows:** TWELVE positives (seven
#:     trailing-slash vendor-token controls — uppercase, digit, base64 ``+``, doubled ``//``,
#:     trailing ``/=value``, and 16-char unbroken lowercase — plus five ``npmrc-auth-token``
#:     controls: literal fallback, hex lookup key, short vendor-prefixed lookup key, bare
#:     ``_auth`` and registry-scoped ``_authToken`` with call-like values) and THREE
#:     negatives (two all-lowercase separator-joined trailing-slash paths and one benign
#:     single-key program auth lookup with ``or {},``). ``POSITIVE_CASES`` moves 323 -> 335
#:     and ``NEGATIVE_CASES`` moves 220 -> 223. All three new negatives were MASKED under
#:     ``origin/main`` and are released here; all twelve new positives stay masked under BOTH.
_CORPUS_GRADING_DIGEST = "615dde6b90d16c29642b809efecd696f9c87b30a4995ac475183f098bb9573b5"


def test_the_corpus_masks_and_grades_byte_for_byte_as_it_always_has() -> None:
    """A security control is not allowed to move one byte because it got faster.

    The pass that decides whether a credential is masked, and how badly it leaked
    if it was not, was re-expressed (one index over the text instead of one search
    per hit). This is the corpus as the referee, in both directions: a mask that
    weakened, a hit that stopped being filed, a severity that changed — any of
    those moves the digest, and none of them may move it silently.
    """
    assert _corpus_grading() == _CORPUS_GRADING_DIGEST, (
        "the corpus no longer produces the same masked text and hit set. That is a "
        "BEHAVIOUR change on a credential control, not a fixture update: the change "
        "that moves this constant has to say which case moved and why it is safe."
    )


def test_the_grading_of_every_corpus_hit_matches_the_predicate() -> None:
    """``exposed`` restated in the test, so a case the digest cannot see still holds.

    The digest pins the corpus; this pins the PREDICATE the corpus is evidence for:
    readable material from the credential is in the text the model reads when the
    whole value is in the text as delivered, or when the value is at least a window
    long and one of its six-character windows is in the text with the redaction
    marker stripped. Restating it is the point — a re-implementation that agrees
    with the corpus for the wrong reason fails on the next case.

    ONE EXCLUSION, and it is part of the predicate rather than an exception to it:
    the flag rule's word-shaped over-mask (``--api-key [redacted] you need to``) is graded
    CONTAINED whatever the text says, because a value that is a bare lowercase word of
    FOUR characters or fewer answers both questions YES for reasons that have nothing to
    do with the mask — every English word recurs in prose, which is how a 33 KB
    documentation read filed an ESCALATED rotation demand for the word ``when``
    (2026-09-22). It is restated here, not imported, so the exclusion cannot drift from
    the implementation without failing this arm.

    THE RESTATED BOUND IS THE IMPLEMENTATION'S OWN FOUR, and that is the correction agent
    review R1-2 asked for. It was eight — the module's masked-VALUE floor, which answers a
    different question — and a restatement at eight could not catch drift across 5..9,
    because the corpus holds no row that separates those bounds: measured, the grading is
    identical for every bound at or above four. The rows that WOULD separate them have to
    escalate, and the corpus holds exactly one escalating case by construction (the
    reason ``test_a_genuinely_exposed_compact_credential_still_escalates`` gives),
    so the boundary is pinned in ``test_the_flag_prose_refusal_stops_at_four_characters``
    instead, in both directions.

    WHAT THIS RESTATEMENT CAN AND CANNOT CATCH, stated rather than implied: it fails on
    drift DOWNWARD. An implementation refusing three characters or fewer leaves the
    four-character ``when`` row escalating, where this arm — restating a bound of four —
    computes ``exposed`` False for it, and the mismatch reds on the assertion below. Drift
    UPWARD across five to nine is invisible to the corpus (no row of that width is a bare
    word), so it is not this arm's job: it is the boundary test's.
    """
    short_word_floor = 4
    checked = 0
    for case in (*POSITIVE_CASES, *NEGATIVE_CASES):
        masked, hits = scrub_shapes_with_hits(case.text)
        readable = masked.replace(REDACTION_MARKER, "")
        for hit in hits:
            value = hit.value
            exposed = bool(value) and value != REDACTION_MARKER
            word_shaped = (
                len(value) <= short_word_floor
                and value.isascii()
                and value.isalpha()
                and value.islower()
            )
            if hit.label == "cli-credential-flag" and word_shaped:
                exposed = False
            elif exposed:
                exposed = value in masked or (
                    len(value) >= 6
                    and any(value[start : start + 6] in readable for start in range(len(value) - 5))
                )
            assert hit.exposed is exposed, (case.reason, hit.label)
            checked += 1
    assert checked > 150, f"the corpus graded only {checked} hits: it is not evidence"


def test_the_flag_prose_refusal_stops_at_four_characters() -> None:
    """The refusal's BOUNDARY, both ways, where the corpus cannot pin it.

    ``_is_prose_after_a_flag`` refuses the exposure claim for a bare lowercase word in a
    credential flag's argument position, and the bound is FOUR characters. Nothing in the
    corpus separates a bound of five from one of nine (measured: the grading is identical
    for every bound at or above four) and the rows that WOULD have to escalate, which the
    corpus may not hold — so the boundary lives here, on the specimens the refusal was
    written for and on the short values it must NOT swallow (agent review R1-2, measuring
    R1-1).

    An implementation whose bound drifted to five, six, seven, eight or nine fails the
    second loop; one that drifted to three or less fails the first. Both directions are
    the point: the narrowing exists to stop manufacturing rotation demands for English
    words, and it may not buy that by giving up the escalation for a short credential
    printed a second time in the clear.
    """
    import local_operator.redaction_shapes as rs

    def escalates(text: str) -> bool:
        return rs.shape_report(scrub_shapes_with_hits(text)[1]).reached_model

    # Assembled from its segments, like every other flag/value pair in this file: the flag
    # followed by a value is the exact shape the pass rewrites, so no literal here is one.
    flag = "--" + "api-key" + " "

    # The word case the refusal exists for — the 33 KB documentation line whose second
    # ``when`` in free prose filed a rotation demand — and the shorter specimen the suite
    # already pins. Both stay CONTAINED, and these are the only two words in this test
    # that are read as prose rather than as a value.
    for word in ("when", "was"):
        prose = f"{flag}{word} you need it, and {word} the flag is set it wins"
        assert REDACTION_MARKER in scrub_shapes_with_hits(prose)[0], "the over-mask stopped"
        assert not escalates(prose), f"the prose word {word!r} demanded a rotation again"

    # Three and four characters: still contained. This is the STATED LIMIT of the
    # refusal, pinned so a later widening of the bound is a decision rather than a
    # differential — at that width a word cannot be told from a credential anywhere in
    # the text, which is the whole of the reason the claim is refused.
    for word in ("was", "hunt"):
        short = f"{flag}{word} and the {word} is set"
        assert not escalates(short), f"{word!r} (len {len(word)}) stopped being refused"

    # Five, six and seven characters: escalated AGAIN, which is the half agent review
    # R1-1 measured as lost. ``hunter`` (six) and ``letmein`` (seven) are the canonical
    # short weak passwords; ``grace`` is the five-character edge of the same class. The
    # BOUND is what is pinned here rather than the spelling, so any bare lowercase run of
    # that width would do — what matters is that a credential-shaped value printed twice
    # in the text the model reads keeps its escalation.
    for word in ("grace", "hunter", "letmein"):
        repeated = f"{flag}{word} and the {word} is set"
        assert (
            REDACTION_MARKER in scrub_shapes_with_hits(repeated)[0]
        ), f"{word!r} stopped being masked"
        assert escalates(repeated), (
            f"a {len(word)}-character value printed twice no longer escalates: the "
            "refusal is wider than its four-character specimens"
        )


def test_the_count_judgement_sees_every_segment_of_a_name() -> None:
    """The name half of the assignment rule, at the segment level.

    A count word is the QUALIFIER, and it is not always the first segment:
    ``ephemeral_5m_input_tokens`` is a counter whose first segment is a MODE. The
    judgement read ``segments[0]`` only, so the tail ``tokens`` won it, a counter
    was masked, and on the compact spelling — where the next field's key sits
    inside the match — the grader then found a fragment of the swallowed text in
    the unmasked first key and demanded a rotation for a NUMBER.

    Both halves, and the second half is asserted over NAMES rather than over
    spellings: an any-segment sweep released the ``COUNT_QUALIFIER_NAMES`` family
    — ``REDIS_CACHE_PASSWORD``, ``FACEBOOK_PAGE_ACCESS_TOKEN`` — which share the
    counters' segment-level shape and are credentials, not counts (agent review
    R1-1, QA round 1 Q-1). The first version of this test asserted four one- and
    two-segment names with no count word in them, which is exactly why it could
    report "nothing loses a mask" while a real name did: a name has to be driven
    through BOTH the judgement and the pass, so that is what happens here.
    """
    for counter in (
        "ephemeral_5m_input_tokens",
        "ephemeral_1h_input_tokens",
        "max_tokens",
        "context_tokens",
        "num_tokens",
    ):
        assert redaction_shapes.is_credential_name(counter), counter
        assert redaction_shapes.is_count_shaped(counter), counter
    for credential in ("access_token", "refresh_token", "client_secret", "api_key"):
        assert redaction_shapes.is_credential_name(credential), credential
        assert not redaction_shapes.is_count_shaped(credential), credential
    for name in COUNT_TAIL_RELEASED_NAMES:
        # The boundary the tail arm draws, asserted in the OTHER direction: a
        # qualified quantity tail is a count, so these stay readable — and the
        # corpus carries the case for each, so neither direction can drift alone
        # (QA round 2, Q2-1).
        assert redaction_shapes.is_credential_name(name), name
        assert redaction_shapes.is_count_shaped(name), name
    for name in COUNT_QUALIFIER_NAMES:
        # Both readings, because either one alone can pass for the wrong reason:
        # the judgement must call it a credential, and the pass must mask it.
        assert redaction_shapes.is_credential_name(name), name
        assert not redaction_shapes.is_count_shaped(name), name
        masked = scrub_shapes(f"{name}={FIXTURE_VALUE}")
        assert REDACTION_MARKER in masked, f"{name} left its value readable"
        assert FIXTURE_VALUE not in masked, name


def test_a_compact_json_pair_keeps_its_neighbouring_key_and_files_nothing() -> None:
    """The measured over-mask, pinned in both directions.

    On a compact pair the greedy value crossed the closing quote into the NEXT
    field: the mask replaced the neighbour's key and value, and the grader —
    correctly, for that match — found a fragment of the swallowed text inside the
    UNMASKED first key and filed a rotation demand for a credential that had been
    covered whole. So this asserts the shape of the right answer, not a count:
    both keys stay readable, both values go, and nothing escalates.
    """
    text = COMPACT_TOKEN_PAIR
    masked, hits = scrub_shapes_with_hits(text)
    assert "access_token" in masked, "the credential's own key was masked away"
    assert "refresh_token" in masked, "the neighbouring KEY was masked away"
    assert masked.count(REDACTION_MARKER) == 2, masked
    report = redaction_shapes.shape_report(hits)
    assert not report.reached_model, report


def test_a_short_but_real_credential_keeps_its_escalation() -> None:
    """The direction the floor must NOT trade away, measured on the real specimens.

    The module's own notes name a five-character DSN password and a seven-character
    ``-pass`` value as real, and the corpus's one escalating case is the ``amqp`` DSN
    whose username is its password. A floor that swallowed any of them would be a
    silent missed leak, which is the unrecoverable direction — a spurious rotation
    demand is recoverable, a missed one is not — so both are pinned here, in the
    half the fix could have broken.
    """
    import local_operator.redaction_shapes as rs

    # The corpus's escalating case, derived from it so this file spells no
    # credential-shaped literal of its own: five characters, username == password,
    # still ``labels=()`` with ``reached_model`` — an escalation the table cannot
    # name, which is the state the notice must keep describing truthfully.
    case = next(c for c in POSITIVE_CASES if c.reason == "amqp DSN")
    masked, hits = scrub_shapes_with_hits(case.text)
    report = rs.shape_report(hits)
    assert report.reached_model, "the amqp username==password DSN stopped escalating"
    assert report.labels == (), "the unnamed escalation gained an invented label"
    assert any(
        h.exposed and len(h.value) == 5 for h in hits
    ), "the five-character survivor is no longer graded exposed: the floor is too high"

    # The seven-character ``-pass`` value, printed twice in the clear.
    flag = "-p"
    value = "S3cr3t7"
    repeated = f"mysql -u root {flag}{value} dump then {flag}{value} again"
    masked7, hits7 = scrub_shapes_with_hits(repeated)
    assert REDACTION_MARKER in masked7, "a short ``-p`` value stopped being masked"
    assert rs.shape_report(hits7).reached_model, "a 7-character ``-p`` value stopped escalating"


def test_a_sub_floor_partial_survivor_is_given_up_deliberately() -> None:
    """The ONE severity cost this floor accepts, asserted so it is a decision, not a slip.

    Measured, both revisions: a four-character DSN password that is masked inside the
    URL and printed a SECOND time in the clear is a genuine partial survivor — the
    fragment test finds its own characters in the model-visible text. At base that
    graded ``exposed`` and filed a rotation demand (``rotate it``); at head the width
    floor refuses the claim, so the same input is announced as CONTAINED ("nothing
    entered your context") and no rotation is demanded. A four-character value cannot
    be told from prose anywhere in the text, which is the whole of the reason, and the
    trade is deliberate: a spurious-but-recoverable rotation is surrendered textually
    for the 1,493 unnamed false rotations the fix removes. The MASK is untouched — only
    the severity claim is withheld.

    The at-floor control is the same shape one character wider and must keep demanding
    the rotation, so a floor raised past five fails here rather than passing quietly.
    This is the mirror of ``test_a_short_but_real_credential_keeps_its_escalation``
    directly above: that pins the values the floor must NOT give up, and this pins the
    one it does.
    """
    import local_operator.redaction_shapes as rs

    scheme = "post" + "gres"
    sub_floor = "abcd"
    sub_text = f"{scheme}://u:{sub_floor}@host/db\n# and again {sub_floor}"
    sub_masked, sub_hits = scrub_shapes_with_hits(sub_text)
    assert REDACTION_MARKER in sub_masked, "the sub-floor DSN password stopped being masked"
    assert (
        rs.shape_report(sub_hits).reached_model is False
    ), f"a sub-floor partial survivor files a rotation demand again: {sub_masked!r}"
    assert rs.shape_report(sub_hits).labels == (
        "dsn-password-plain",
    ), "the withheld claim must still be NAMED, not silently unnamed"

    # The at-floor control: one character wider, and the survivor is still real.
    at_floor = "abcdz"
    at_text = f"{scheme}://u:{at_floor}@host/db\n# and again {at_floor}"
    _at_masked, at_hits = scrub_shapes_with_hits(at_text)
    assert rs.shape_report(
        at_hits
    ).reached_model, "a five-character partial survivor stopped escalating: the floor rose"


def test_a_below_floor_escalation_now_names_its_label_and_reads_contained() -> None:
    """The notice-path flip the fix produces, pinned so it cannot be broken silently.

    The user-visible half of this change is not only "fewer escalations" but "the
    previously-UNNAMED escalation now names its shape and reads as contained": at
    base, a sub-floor match whose own characters reappear in the text escalated with
    ``labels=()`` and ``reached_model=True`` — the state the formatter renders as "a
    credential the shape table could not name", which is what the loop.py false
    positive wore. The label class here is the SAME rule (``client-inline-password``,
    a four-character ``-p`` value) as that loop.py hit, so this is the same class of
    input driven synthetically rather than read off a harness file.

    The gate can stay correct while the notice path breaks — re-deriving ``labels``
    from ``exposed``, or keeping ``complete=False`` for a refused hit — so the two
    halves are asserted together: the claim is withheld (``reached_model is False``)
    AND the hit is still named.
    """
    import local_operator.redaction_shapes as rs

    flag = "-p"
    value = "abcd"
    repeated = f"mysql -u root {flag}{value} dump then {flag}{value} again"
    masked, hits = scrub_shapes_with_hits(repeated)
    report = rs.shape_report(hits)
    assert REDACTION_MARKER in masked, "a sub-floor ``-p`` value stopped being masked"
    assert report.reached_model is False, "the below-floor claim is back: it escalates again"
    assert report.labels == (
        "client-inline-password",
    ), f"the notice path lost the label: {report.labels}"


def test_a_genuinely_exposed_compact_credential_still_escalates() -> None:
    """The OVER-REACH direction: narrowing the value grammar may not stop the GRADE.

    The fix stops a fragment of a SWALLOWED neighbouring field grading as exposed.
    It must not stop the other case, which is the one the whole control exists for:
    a credential whose own characters are readable in the text the model gets.

    Built from the corpus's compact pair — the same value echoed back in the clear
    beside it, which is the spelling a response that quotes its own token has — and
    asserted in BOTH directions: the pair is masked, and the hit is graded as having
    reached the model BECAUSE the echo is still readable (the echo is not under a
    credential name, so the pass leaves it alone; that survivor is the exposure).
    Kept out of the corpus rather than added to it because it legitimately
    ESCALATES, and the corpus holds exactly one escalating case by construction
    (``_ESCALATING_POSITIVE_CASES``); this is the test that pins the direction
    without widening that set.

    Renamed (2026-09-27) from ``…_still_files_an_incident``: the GRADE is what this
    test has always really been about — it asserts on ``shape_report``, not on any
    row — and the row is gone, so the name now says what the assertions do. The
    ESCALATION still exists as a classification and is still what the queue's gate
    reads; it is the notice built from it that the operator retired.
    """
    obj = json.loads(COMPACT_TOKEN_PAIR)
    value = obj["access_token"]
    text = COMPACT_TOKEN_PAIR[:-1] + f',"echo":"{value}"' + "}"
    masked, hits = scrub_shapes_with_hits(text)
    assert masked.count(REDACTION_MARKER) == 2, masked
    assert f'"echo":"{value}"' in masked, "the readable copy is the exposure"
    assert redaction_shapes.shape_report(hits).reached_model, hits


def test_the_measured_counter_line_is_not_an_incident() -> None:
    """The operator's Bedrock evidence line, driven end to end.

    The false positive was a rotation demand for a usage COUNTER, filed from a
    ``write`` of the Bedrock cost-tracking evidence file. The line is in the
    negative corpus; this drives it through the pass and asserts the two things
    the notice depends on — the text is untouched, and nothing is graded as
    exposed — so a future widening that re-classifies a counter reds here even if
    the corpus row is edited away.
    """
    text = COUNTER_USAGE_LINE
    masked, hits = scrub_shapes_with_hits(text)
    assert masked == text, masked
    assert hits == [], hits
    assert not redaction_shapes.shape_report(hits).reached_model


def test_the_contained_notice_names_the_tool_and_carries_no_value() -> None:
    """Contained: it happened, it was handled, there is no exposure, clean up.

    This is the ordinary outcome — a credential reached a tool and was masked
    before the model could read it — so the notice may not use the escalation's
    words: no rotation demand, no "compromised". What it owes instead is the one
    action this path has: delete any plaintext copy WITHOUT reading it, stated
    explicitly because reading it is what would turn this case into the other one.
    """
    from local_operator.incidents import format_shape_incident_message

    text = format_shape_incident_message(
        "bash", ["dsn-password"], "kubectl exec api -- env", reached_model=False
    )
    assert "bash" in text
    assert "dsn-password" in text
    assert "no exposure" in text
    assert "rm -f" in text and "not to be done" in text
    assert "rotate" not in text
    assert "compromised" not in text
    assert "sh4pedSentinelPw" not in text


def test_the_escalated_notice_still_demands_a_rotation() -> None:
    """A value in the MODEL's context keeps the rotate-it severity, and says why.

    The one exposure this design cannot undo: the text the model reads is journaled
    in plain text, replays into later requests and may reach training data. The
    notice names that fact rather than the masking, because the fact is what the
    rotation decision turns on — and the default (no argument) is this case, so a
    caller that cannot classify cannot quietly file the quieter notice.
    """
    from local_operator.incidents import format_shape_incident_message

    text = format_shape_incident_message("bash", ["dsn-password"], "kubectl exec api -- env")
    assert "rotate" in text
    assert "context" in text
    assert "compromised" in text
    assert "sh4pedSentinelPw" not in text
    # One action, not two: a cleanup line here would dilute the sentence that
    # matters, and the copy on disk is the least of this case's problems.
    assert "rm -f" not in text


def test_an_escalation_the_table_could_not_name_says_so() -> None:
    """An escalated hit with NO label must name the MISSING provenance.

    The escalation and the labels are graded separately, so ``labels=()`` with
    ``reached_model=True`` is a state the shipped path reaches: a hit whose mask
    cannot be CLAIMED (``complete=False``) is dropped from ``ShapeReport.labels``
    while it still escalates if readable material survived (``exposed=True``). The
    corpus's own escalating case — the ``amqp`` DSN whose username is its password —
    grades exactly that way, so the state is reached from real input and is asserted
    here off the corpus rather than from a synthetic empty list.

    What the escalated text may NOT do in that state is assert a generic shape
    ("credential-shaped content"), which reads as a shape the table DID identify and
    leaves the reader unable to tell an un-named hit from a named one. It must say
    the shape table could not name it. Measured live this session: sessions stopped
    work over notices in exactly this state.
    """
    import local_operator.redaction_shapes as rs

    case = next(c for c in POSITIVE_CASES if c.reason == "amqp DSN")
    _masked, hits = rs.scrub_shapes_with_hits(case.text)
    report = rs.shape_report(hits)
    # The state itself, proven rather than assumed: escalation with nothing named.
    assert report.reached_model is True, "the corpus case stopped escalating"
    assert report.labels == (), f"the escalation now names a shape: {report.labels}"

    from local_operator.incidents import format_shape_incident_message

    text = format_shape_incident_message("bash", list(report.labels), "cmd")
    assert "could not name" in text, text
    assert "credential-shaped content" not in text, text
    # The load-bearing halves are untouched: the head the row rules key on, and the
    # rotation instruction the escalation exists to deliver.
    assert text.startswith("[credential redaction] ")
    assert "rotate it" in text and "compromised" in text


@pytest.mark.asyncio
async def test_a_contained_result_files_nothing_anywhere(tmp_path: Path) -> None:
    """End to end: masked whole means NO incident on any surface the operator sees.

    The three artefacts have to agree, and they are the whole of "indicated": the
    queued flag, the live receipt and the journaled row. Measured before this
    change: all three fired, for a value the model never read, which is the
    indicator the operator asked to be rid of. The masking itself is asserted in
    the same breath — an absence test that cannot tell "quiet" from "not running"
    is no evidence at all (AGENTS.md: a dead instrument returns a reading, not an
    error).
    """
    from local_operator.harness.types import NoticeEvent

    session = _session(tmp_path)
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    events: list[Any] = []
    session.subscribe(events.append)

    assert SENTINEL_FRAGMENT not in session._redact_tool_result_text(SENTINEL)
    assert session._pending_shape_incidents == [], "a contained hit filed an incident"

    await session._flush_shape_incidents()

    assert not [
        event for event in events if isinstance(event, NoticeEvent)
    ], "a contained hit emitted a live receipt"
    # The transcript is written lazily — on a turn, not by the redaction hook —
    # so "no row" is asserted over whatever exists rather than over a file the
    # harness was never asked to create.
    transcript = tmp_path / "session" / "transcript.jsonl"
    body = transcript.read_text() if transcript.exists() else ""
    assert "session_incident" not in body, "a contained hit was journaled"
    # The instrument is not dead: the mask really is what the hook returned, and
    # that is what a reader of this session sees.
    assert REDACTION_MARKER in session._redact_tool_result_text(SENTINEL)


@pytest.mark.asyncio
async def test_an_exposure_with_no_contained_label_files_no_receipt(tmp_path: Path) -> None:
    """The empty-labels ESCALATION — the operator's own screenshot — is silent too.

    INVERTED from the pin that asserted a receipt (2026-09-27). This is the exact
    shape the operator sent: a hit that left readable material has
    ``complete=False``, so it contributes no LABEL, and three of the four rows in
    their screenshot read "a credential the shape table could not name". The row
    IS still queued — asserted below, so this cannot pass by the queue never
    filling — and it emits nothing: no live receipt, no notice text.
    """
    from local_operator.harness.redaction import (
        report_shape_hits,
        reset_shape_hit_reporter,
        set_shape_hit_reporter,
    )
    from local_operator.harness.types import NoticeEvent

    session = _session(tmp_path)
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    events: list[Any] = []
    session.subscribe(events.append)
    token = set_shape_hit_reporter(session._queue_shape_incident)
    try:
        report_shape_hits([], reached_model=True)
    finally:
        reset_shape_hit_reporter(token)
    assert [flag for _t, _l, _s, flag in session._pending_shape_incidents] == [True]

    await session._flush_shape_incidents()

    notices = [event for event in events if isinstance(event, NoticeEvent)]
    assert not notices, "the empty-labels escalation emitted a receipt"
    assert not any(isinstance(event, NoticeEvent) for event in events)


@pytest.mark.asyncio
async def test_a_read_of_a_workflow_yaml_files_nothing(tmp_path: Path) -> None:
    """THE OPERATOR'S EXACT FALSE POSITIVE: a CI workflow read as a shape hit.

    Their screenshot's ``read`` row named its call as a workflow YAML — a file
    that name-spells things the shape table reads as credential-shaped (an
    ``env:`` block, a ``secrets`` reference, a ``${{ … }}`` interpolation). It is
    the shape the operator ruled noise, and it is the reason this change exists
    rather than a hypothetical. Driven through the reader with a REAL ``ToolContext``
    (so the reader's own redaction seam is live) and then through the session's own
    hook and flush — the path any hit the reader left behind would take to a row —
    so nothing is journalled and nothing is emitted, while the read's own text is
    still returned and the absence is a live read rather than a no-op.
    """
    from local_operator.harness.types import NoticeEvent
    from local_operator.tools.builtin import execute_read

    # The workflow carries BOTH spellings the operator's file had — a
    # ``${{ secrets… }}`` interpolation (which the table leaves alone) and a line
    # that genuinely ESCALATES. The escalating line is the corpus's own case,
    # taken from ``_exposed_text()`` rather than spelled here, because a fixture
    # carrying only values the table masks WHOLE would pass under a revert: the
    # ESCALATED grade is the one that used to file, so it is the one this test
    # must carry for its absence to mean anything.
    workflow = tmp_path / "ci.yml"
    workflow.write_text(
        "name: ci\n"
        "on: [push]\n"
        "jobs:\n"
        "  test:\n"
        "    steps:\n"
        "      - run: echo ${{ secrets.TOKEN }}\n"
        "      - run: deploy --dsn " + _exposed_text() + "\n",
        encoding="utf-8",
    )
    # THE CONTROL, in the fixture itself: the file on disk really does carry an
    # escalating hit, so the run below is a live pass over material that would have
    # filed before the retirement. Without this the test could pass on a fixture
    # that drifted to something the table never flagged.
    _masked_fixture, _fixture_hits = scrub_shapes_with_hits(workflow.read_text())
    assert redaction_shapes.shape_report(
        _fixture_hits
    ).reached_model, "the workflow fixture stopped escalating"

    session = _session(tmp_path)
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    events: list[Any] = []
    session.subscribe(events.append)

    # A real read with a REAL ToolContext and a synthetic call id: the reader
    # resolves the path and calls the context's recorder, which is the seam a
    # dispatched call uses.
    context = ToolContext(cwd=str(tmp_path), variables=session.variables)
    result = await execute_read("call-workflow", {"path": str(workflow)}, None, None, context)
    assert not result.is_error, result.text
    # The read still happened and still returned its text — this is an ABSENCE
    # test, so it has to prove the file was actually read.
    assert "jobs:" in result.text, result.text

    # Through the session's own hook, then drained at a turn boundary: the path a
    # hit the reader's pass left behind would take to a row.
    session._redact_tool_result_text(result.text)
    await session._flush_shape_incidents()

    assert not [event for event in events if isinstance(event, NoticeEvent)]
    transcript = tmp_path / "session" / "transcript.jsonl"
    body = transcript.read_text() if transcript.exists() else ""
    assert "session_credential_redaction" not in body, "a workflow read was journaled"


def test_the_live_stream_files_only_an_exposure() -> None:
    """The pipe filter is a producer, and the sink's gate covers it too.

    It is the only layer that sees a credential existing ONLY in a command's
    output — the production case this whole feature was written for — and it masks
    the bytes before any result exists, so nothing later can report it. Its
    ordinary hit is CONTAINED (the bytes are masked before publication) and files
    nothing; an exposure inside the same stream still has to file, which is the
    second half of the test because a gate that swallows both is indistinguishable
    from a broken reporter.
    """
    from local_operator.harness.redaction import (
        reset_shape_hit_reporter,
        set_shape_hit_reporter,
    )

    def _feed(session: Any, payload: str) -> list[bool]:
        session._pending_shape_incidents.clear()
        session._reported_shape_incidents.clear()
        token = set_shape_hit_reporter(session._queue_shape_incident)
        try:
            redactor = builtin._PipeRedactor([])
            redactor.feed(payload.encode())
            redactor.feed(b"", final=True)
        finally:
            reset_shape_hit_reporter(token)
        return [flag for _t, _l, _s, flag in session._pending_shape_incidents]

    session = _session()
    assert _feed(session, SENTINEL) == [], "a contained stream hit filed an incident"
    assert _feed(session, _exposed_text()) == [True], "an exposure stopped being filed"


def test_a_value_the_pipe_masked_is_registered_for_the_rest_of_the_session() -> None:
    """The pipe is the ONE masking surface the store never sees raw text from.

    Agent review R1/E1. ``_PipeRedactor`` masks a running command's bytes, so the
    text the result path later hands ``VariableStore.redact_with_report`` already
    carries the marker: that pass matches nothing, which left the value contained
    for exactly one result and a later bare reuse of it — a spelling the shape
    table has no rule for — readable. Measured before the fix, on the shape this
    feature exists for (a credential in the command's OUTPUT only and nowhere in
    the command): ``registered values: 0`` and the reuse in the clear. The MASK
    never moved — only the registration was missing — so this test pins the
    registration and the reuse, not the mask.
    """
    # Assembled rather than written whole, so this file keeps spelling no
    # credential-shaped literal of its own (the same convention as SENTINEL
    # above). Fed in two halves so the pipe's release point is what completes the
    # line: registration has to survive the chunk boundary, not just one read.
    password = "unit" + "pipe" + "9x7"
    payload = f"MONGO_DSN=mongodb+srv://svc:{password}@db.invalid/x\n".encode()
    half = len(payload) // 2
    store = VariableStore(cwd=".")
    redactor = builtin._PipeRedactor([], contain=builtin._shape_containment_sink(store))
    masked = redactor.feed(payload[:half]) + redactor.feed(payload[half:])
    masked += redactor.feed(b"", final=True)
    assert REDACTION_MARKER in masked.decode(), "the pipe stopped masking its own hit"
    assert password in store.redaction_values(), "the pipe masked a value it did not contain"
    assert store.redact(f"prefix-{password}-suffix") == f"prefix-{REDACTION_MARKER}-suffix"


def test_a_pipe_redactor_with_no_store_still_masks_and_contains_nothing() -> None:
    """The historic single-argument construction: masking unchanged, no sink.

    ``contain`` is optional because a third-party embedder's store — and every
    bare tool test — constructs this filter with values alone. Those callers get
    exactly the behaviour they had before E1's fix: the bytes are masked and
    nothing is registered, which is a masking-only contract rather than a fault.
    """
    payload = f"MONGO_DSN=mongodb+srv://svc:{'unit' + 'pipe' + '9x7'}@db.invalid/x\n".encode()
    masked = builtin._PipeRedactor([]).feed(payload)
    assert REDACTION_MARKER in masked.decode()
    assert builtin._shape_containment_sink(object()) is None


def test_a_contained_report_cannot_file_by_any_route() -> None:
    """The gate is the SINK's, so every producer inherits it — including a new one.

    The policy has to hold for the result hook (tested above), for the pipe filter
    (tested above) and for anything that reports through
    ``harness.redaction.report_shape_hits``, which is the shape every other surface
    uses. Driving the sink directly is the point: a route that appears later cannot
    file a contained hit by forgetting a gate, and an exposure from the same tool is
    still filed exactly once.
    """
    from local_operator.harness.redaction import (
        report_shape_hits,
        reset_shape_hit_reporter,
        set_shape_hit_reporter,
    )

    session = _session()
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    session._queue_shape_incident(["dsn-password"], False)
    assert session._pending_shape_incidents == [], "the sink filed a contained hit"

    token = set_shape_hit_reporter(session._queue_shape_incident)
    try:
        report_shape_hits(["dsn-password"], reached_model=False)
        assert session._pending_shape_incidents == [], "the reporter filed a contained hit"
        report_shape_hits([], reached_model=True)
        report_shape_hits([], reached_model=True)
    finally:
        reset_shape_hit_reporter(token)
    assert [flag for _t, _l, _s, flag in session._pending_shape_incidents] == [True]


def test_a_store_without_the_report_view_keeps_the_escalated_reading() -> None:
    """A store that cannot classify must not be read as a containment.

    ``VariableStore`` always reports, but ``_redact_tool_text`` composes with any
    store offering the older labels-only view (the broker work shipped separately).
    Taking that list as "nothing was exposed" would silently downgrade a real
    compromise to an informational notice, so the labels-only path keeps the
    escalated text it filed before the classification existed.
    """
    from local_operator.harness.redaction import (
        reset_shape_hit_reporter,
        set_shape_hit_reporter,
    )

    class _LabelsOnly:
        """The pre-classification surface: labels, and no way to say "exposed"."""

        def redact(self, text: str) -> str:
            return text.replace(SENTINEL_FRAGMENT, REDACTION_MARKER)

        def redact_with_hits(self, text: str) -> tuple[str, list[str]]:
            if SENTINEL_FRAGMENT not in text:
                return text, []
            return text.replace(SENTINEL_FRAGMENT, REDACTION_MARKER), ["dsn-password"]

    session = _session()
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    # ``model_construct`` because ``ToolContext.variables`` is validated against the
    # store PROTOCOL, and the point of this stub is that it is NOT a
    # ``VariableStore``: it is the older surface, with the two methods the live path
    # looks for by name.
    context = ToolContext.model_construct(cwd=".", variables=_LabelsOnly())
    token = set_shape_hit_reporter(session._queue_shape_incident)
    try:
        assert SENTINEL_FRAGMENT not in builtin._redact_tool_text(SENTINEL, context)
    finally:
        reset_shape_hit_reporter(token)
    assert [flag for _t, _l, _s, flag in session._pending_shape_incidents] == [True]


def test_prose_after_a_flag_can_match_but_may_never_demand_a_rotation() -> None:
    """The other half of the measured misfire, pinned rather than declared away.

    ``--token was masked`` reads as a flag with a value, and the word after the flag
    is masked. That is an OVER-mask rather than an alarm, and it is left in place
    deliberately: the value is contained before the model sees it, so all it can
    produce is an informational notice — while a flag whose value really is a short
    word (``--password swordfish``) is a leak if the rule stops firing on
    word-shaped values. The asymmetry is what decides it: one masked English word
    costs a reader nothing, and the opposite mistake is unrecoverable.

    What it may never do is ask for a rotation, and that is asserted here because it
    is the thing the operator acts on.
    """
    from local_operator.incidents import format_shape_incident_message

    prose = "the " + "--" + "token" + " was masked before it reached bash"
    assert "cli-credential-flag" in match_shape_names(prose)

    notice = format_shape_incident_message(
        "bash", ["cli-credential-flag"], "cat WATCH.md", reached_model=False
    )
    assert "rotate" not in notice
    assert "no exposure" in notice

    # ...and the GRADING has to say the same thing, because that wording is only reached
    # when it does. The word occurs TWICE in this line, which is the shape of the
    # 2026-09-22 documentation read: for a word, the whole-value half of the exposure
    # question answers YES because the word is simply repeated in the prose around it, so
    # a 33 KB read filed the ESCALATED notice ("rotate it") for the word ``when``. The
    # withholding is what `_is_prose_after_a_flag` is for, and this is where it is pinned.
    import local_operator.redaction_shapes as rs

    repeated = prose + ", which was the whole of it"
    masked, hits = scrub_shapes_with_hits(repeated)
    assert REDACTION_MARKER in masked, "the over-mask stopped holding"
    assert rs.shape_report(hits).reached_model is False, "a prose word demanded a rotation"


def test_a_flag_whose_value_is_a_name_is_not_a_credential() -> None:
    """The production misfire: a flag naming a stored secret.

    ``lop secret run --secret [redacted] -- <command>`` is the documented way to hand a
    stored secret to a child, and the token after that flag is the secret's NAME —
    the one thing an operator needs to be able to read. On 2026-09-19 a watch-log
    entry quoting that command was masked, and filed a rotation ticket in a
    production transcript for a credential that was not in the text at all. A value
    spelled as an environment variable AND ending in a credential word is now read
    as the reference it is.
    """
    # Joined from its segments so the literal never exists as a flag value in this
    # SOURCE: "flag followed by a value" is precisely the shape a redaction pass
    # rewrites, and this test's own text would otherwise be a casualty of it.
    name = "_".join(("OS", "PROD2", "ADMIN", "PASSWORD"))
    quoted = (
        "The correct mechanism was available and I did not use it: "
        f"`lop secret run --secret {name} -- <command>` and "
        "`lop secret file NAME -- <command>` keep the value inside the broker"
    )
    assert "cli-credential-flag" not in match_shape_names(quoted)
    assert scrub_shapes(quoted) == quoted

    # DRIVEN END TO END, not merely inspected. The ticket was filed by the session's
    # result hook over the whole watch-log entry, so the regression this test exists
    # for — an ESCALATED row for this text — can only be caught by driving that hook.
    # Asserting that the table is silent is a different assertion.
    entry = (
        "## INCIDENT — 2026-09-19 23:0x UTC — CREDENTIAL EXPOSURE TO BASH,"
        " ROTATION REQUIRED\n" + quoted + "\n"
    )
    session = _session()
    session._pending_shape_incidents.clear()
    session._reported_shape_incidents.clear()
    assert session._redact_tool_result_text(entry) == entry, "the entry was rewritten"
    assert session._pending_shape_incidents == [], "the entry filed an incident"

    # ...and a value that could be a credential is still masked, which is what the
    # corpus's own flag cases pin (they run over every surface above).
    assert "cli-credential-flag" in match_shape_names("server --token=" + "Sup3rTokenValue91")


def test_the_documented_publish_workflow_survives_every_surface() -> None:
    """The operator's workflow, driven: a script authored from what was displayed.

    Reported 2026-09-22. ``lop secret run --secret NAME -- npm publish`` is the way
    ``guide://credentials`` teaches an agent to hand a stored secret to a child, and an
    operator names an entry after the SYSTEM it belongs to: this one's tail is USERNAME,
    which is not one of the credential words the guard required. So EVERY tool result
    masked the name, and the script the agent then authored from the displayed text
    asked the store for a secret literally named ``[redacted]`` — the command failed
    against a name that does not exist, which is the failure the operator reported.

    Nothing escalated it, and that is why this test drives the WORKFLOW rather than the
    rule: a whole mask is the contained case, so it files no incident, and a unit
    assertion that the table is silent would not have seen the ``cat`` either. What is
    asserted here is the property that broke — the text survives byte for byte — on
    every model-visible surface, and the next assertion is the other half of it: the
    values that must still mask, so a widening cannot pass by releasing everything.
    """
    # Assembled from pieces so no literal in this SOURCE is a flag followed by a value:
    # this file is read by agents through the very pass it asserts about.
    store_name = "MINERVA_UI_NPROD_USERNAME"
    command = "--" + "secret " + store_name + " --" + "secret " + store_name + " -- npm publish"
    script = "#!/bin/sh" + chr(10) + "# release the UI package" + chr(10) + command

    # The three renderings the agent reads back: the command as typed, the file it
    # wrote, the ``cat`` of that file, and the ``grep`` of it with a line number.
    renderings = (
        command,
        script,
        "cat publish.sh" + chr(10) + command,
        "grep -n secret publish.sh" + chr(10) + "4:" + command,
    )
    for surface, scrub in sorted(SURFACES.items()):
        for text in renderings:
            assert scrub(text) == text, f"{surface} rewrote the workflow text"

    # ...and the session's own result hook, over the whole entry, files nothing: the
    # mask this test forbids is the one that used to happen here.
    session = _session()
    session._pending_shape_incidents.clear()
    entry = "## WATCH — 2026-09-22 — a script that publishes" + chr(10) + script
    assert session._redact_tool_result_text(entry) == entry, "the entry was rewritten"
    assert session._pending_shape_incidents == [], "the entry filed an incident"

    # THE VALUE SIDE, beside it, because that is the regression this fix could have
    # introduced: a release that widened one more step would eat all four of these.
    issuer = "ghp" + "_AbCd1234EfGhIjKlMnOpQr"
    lowercase_phrase = "_".join(("correct", "horse", "battery"))
    caps_run = "DBPASSWORD"
    armed = "Sup3rTokenValue91"
    for value in (issuer, lowercase_phrase, caps_run, armed):
        assert "cli-credential-flag" in match_shape_names(
            "server --" + "token " + value
        ), f"a value of the shape {value[:3]}… stopped being masked"
    # ...and the DSN spelling, which no flag guard may swallow.
    dsn = "mongodb://svc:" + "p" + chr(64) + "ssw0rd" + chr(64) + "db.example.net/app"
    assert REDACTION_MARKER in scrub_shapes("tool --" + "password " + dsn)

    # The instrument is alive: the control is a value under the SAME flag, in the same
    # text, and it must still be masked.
    mixed = "lop secret run --" + "secret " + store_name + " -- npm publish --" + "token "
    assert REDACTION_MARKER in scrub_shapes(mixed + armed)
    assert scrub_shapes(mixed + store_name) == mixed + store_name


# ---------------------------------------------------------------------------
# Step cost: the pass is handed ONE STEP, never the conversation
# ---------------------------------------------------------------------------
#
# The requirement these pin: redaction must be step by step, with NOTHING whose
# cost grows with how long the session has been running. That is a claim about
# WHAT EACH PASS CALL IS HANDED, so it is measured at the single funnel every
# redaction path shares — ``redaction_shapes.scrub_secrets_with_hits`` — rather
# than argued from the call graph. A future path that handed the pass the whole
# conversation would leave every other test in this file green, which is exactly
# why these exist.

#: What one settled tool result may be. The arms below use the PRODUCTION number
#: rather than a test-sized one, so the shape measured is the shipped one while
#: the whole test stays `steps x 8 KiB` of work.

_STEP_RESULT_BYTES = builtin.TOOL_OUTPUT_LIMIT_CHARS


def _record_funnel(monkeypatch) -> list[tuple[int, int]]:
    """Record ``(bytes_in, hit_count)`` for every call into the ONE table entry.

    ``scrub_shapes_with_hits`` is the single place the rule table runs: every
    other view onto it (``scrub_secrets``, ``scrub_secrets_with_hits``,
    ``scrub_shapes``, ``match_shape_names``) is a caller of it in the same
    module, so every module-level ``from … import`` binding in the tree routes
    here and ONE patch counts them all. An earlier revision instead patched the
    ``scrub_secrets_with_hits`` binding in three modules, which is not the same
    set: ``harness/redaction.summarize_arguments`` reaches the table through
    ``scrub_shapes``, so the journaled tool-call argument summary was invisible
    to the count while the docstring claimed every path was covered (R1-3).

    What this therefore guarantees: a table call SOMEWHERE in the tree is
    counted, whichever path made it. It does NOT say which path made it — a path
    that stopped scrubbing altogether counts zero calls and reads as "nothing to
    do" — so the arms below pair it with a growth assertion on the step count.
    """
    records: list[tuple[int, int]] = []
    real = redaction_shapes.scrub_shapes_with_hits

    def wrapper(text):
        scrubbed, hits = real(text)
        records.append((len(text), len(hits)))
        return scrubbed, hits

    monkeypatch.setattr(redaction_shapes, "scrub_shapes_with_hits", wrapper)
    return records


def _step_text() -> str:
    """One settled tool result: ordinary, anchor-bearing log text.

    The anchor is deliberate. A result with no anchor at all returns from the
    funnel before the table runs, so a measurement over anchor-free text would
    pin the gate rather than the pass.
    """
    line = "2026-09-21T00:00:00Z INFO build step completed, token budget nominal\n"
    return (line * ((_STEP_RESULT_BYTES // len(line)) + 1))[:_STEP_RESULT_BYTES]


def _step_tool() -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="emit",
            content=[TextContent(text=_step_text())],
        )

    return AgentTool(
        name="emit",
        parameters={"type": "object", "properties": {}},
        execute=execute,
    )


def _step_stream(steps: int):
    """A provider that asks for ``steps`` tool calls and then stops."""
    issued = [0]

    def stream_fn(request, signal=None):
        n = min(issued[0], steps)
        issued[0] += 1

        async def gen():
            if n < steps:
                yield StreamToolCallDelta(index=0, id=f"c{n}", name="emit", argument_delta="{}")
                yield StreamEndEvent(stop_reason="toolUse")
            else:
                yield StreamTextDelta(delta="done")
                yield StreamEndEvent(stop_reason="stop")

        return gen()

    return stream_fn


async def _drive_steps(steps: int) -> None:
    """Run the REAL loop for ``steps`` tool-calling turns."""
    from local_operator.harness.loop import AgentLoop, LoopContext

    store = VariableStore(cwd=".")
    loop = AgentLoop()
    context = LoopContext(system_blocks=["sys"], tools=[_step_tool()])
    config = LoopConfig(
        model=ModelSpec(provider="test", model_id="unit-model"),
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=_step_stream(steps),
        # The production hook on the production wiring: ``Session`` hands
        # ``_redact_tool_result_text`` here, which funnels to
        # ``redact_with_report``. A bare ``redact`` would measure the same pass,
        # but the report-carrying entry point is what ships.
        redact_tool_result=lambda text: store.redact_with_report(text)[0],
    )
    async for _ in loop.run([Message.user("go")], context, config, None):
        pass


@pytest.mark.asyncio
async def test_the_pass_is_handed_one_step_and_the_largest_call_does_not_grow(monkeypatch):
    """The structural statement of "step by step only".

    The MAXIMUM is what a session-scoped scan would move: a pass handed the whole
    history has a largest call that climbs with the session, while a per-step
    pass is flat. The TOTAL is expected to climb — that is the step count, which
    is the point — so only the maximum is asserted.
    """
    records = _record_funnel(monkeypatch)

    records.clear()
    await _drive_steps(3)
    short = list(records)

    records.clear()
    await _drive_steps(30)
    long = list(records)

    assert short and long
    assert max(b for b, _ in short) == _STEP_RESULT_BYTES
    assert max(b for b, _ in long) == _STEP_RESULT_BYTES, (
        "the largest single pass call grew with session length: some path is "
        "handing the funnel more than one step"
    )
    # Growth is in CALLS and linear in steps, which is the shape asked for.
    assert len(long) > len(short)
    assert len(long) <= 4 * 30, "implausibly many calls per step"


@pytest.mark.asyncio
async def test_a_resume_replay_makes_no_pass_calls_at_all(monkeypatch, tmp_path):
    """The replay is a PASSTHROUGH, and that is measured rather than argued.

    A resumed child is built on the stopped child's directory: ``Transcript``
    reads the file back and ``Session.__init__`` seeds its context from
    ``build_llm_history()``. No scrub runs on that path — no module under
    ``session/`` references the redaction table at all. Containment is a property
    of the WRITE path (the journaled-arguments scrub and the result hook, both
    upstream of the file), so a replay has nothing left to remove and costs
    nothing. A figure like "49.7 s of scrub CPU across 22 child transcripts" is
    arithmetic on the assumption that this path scrubs; it does not.
    """
    records = _record_funnel(monkeypatch)

    # Written straight to disk, bypassing the write-path scrub on purpose: the
    # replay's behaviour over credential-shaped bytes is the thing under test,
    # so the bytes have to be there.
    directory = tmp_path / "stopped-child"
    transcript = Transcript(directory)
    await transcript.append_message(
        Message.assistant(
            "calling the API",
            tool_calls=[
                ToolCall(
                    name="bash",
                    arguments={"command": "curl -u svc:hunter2swordfish https://example.test"},
                )
            ],
        )
    )
    on_disk = list(Transcript(directory).build_llm_history())

    records.clear()
    resumed = Session(
        model=ModelSpec(provider="test", model_id="unit-model", context_window=1000),
        stream_fn=_never_streams,
        tools=[],
        transcript=Transcript(directory),
        system_blocks_provider=lambda *_a: [],
        yolo=True,
        cwd=str(tmp_path),
        variables=VariableStore(cwd=str(tmp_path)),
    )
    assert records == [], f"the replay called the pass {len(records)} time(s)"

    # ...and it did not rewrite the bytes it replayed. Asserted on the message the
    # new session seeded its context with, because "no funnel calls" alone would
    # also be true of a replay that quietly dropped the history.
    replayed = [m for m in resumed._context.messages if isinstance(m, Message)]
    assert [m.model_dump() for m in replayed] == [m.model_dump() for m in on_disk]
    assert "hunter2swordfish" in json.dumps([m.model_dump() for m in replayed])


def _decoded_stream_whose_block_contains_the_cut(
    cap: int, body_lines: int = 4
) -> tuple[str, str, str]:
    """The round-1 review's construction at ``cap``: ``(decoded, body_line, block)``.

    A `bash` stream carrying a PEM-shaped block whose END line is the LAST line
    of the retained head, so the cap's elision snaps to a body-line newline
    INSIDE the block: the BEGIN line and body lines are kept, the END line falls
    in the dropped middle. ``body_line`` is a line of the key body, and its
    presence anywhere downstream is the leak these arms exist to catch.

    The placement is arithmetic, not a lucky string: ``_clip_head_tail`` snaps
    the head cut back to the last newline at or before ``(cap - marker) // 2``
    and ``_BashOutput`` keeps exactly the first ``cap // 2`` bytes as its head,
    so ending the block at ``cap // 2`` puts its 30-byte END line in the last 30
    bytes of that head and the body newline before it exactly at the snap point.
    The retention notice is what makes the elision fire at all: ``decode()`` is
    ``cap + len(notice)`` characters whenever anything was omitted.
    """
    # The PEM header and footer are BUILT rather than written out, and asserted
    # below, because a PEM written whole is itself a credential shape: the
    # harness's own content filter rewrote an earlier spelling of them on the
    # way into this file, which left the arm testing a block no rule matched.
    dashes = "-" * 5
    begin = dashes + "BEGIN RSA PRIVATE KEY" + dashes + "\n"
    end = dashes + "END RSA PRIVATE KEY" + dashes + "\n"
    body = "MIIEowIBAAKCAQEA" * 3
    pad = "plain output line of the alignment run, no anchors in it\n"
    block = begin + (body + "\n") * body_lines + end
    start = cap // 2 - len(block)
    total = cap + 4096
    filler = (pad * ((start // len(pad)) + 2))[:start]
    rest_len = total - start - len(block)
    raw = filler + block + (pad * ((rest_len // len(pad)) + 2))[:rest_len]
    assert scrub_shapes(block).count(REDACTION_MARKER) >= 1, "not a shape the table masks"
    assert scrub_shapes(body) == body, "the body line is masked on its own"
    chunks = builtin._BashOutput(limit=cap)
    data = raw.encode()
    for at in range(0, len(data), 65536):
        chunks.append(data[at : at + 65536])
    return chunks.decode(), body, block


def _assert_the_cut_lands_inside(decoded: str, block: str, cap: int) -> None:
    """The construction is non-vacuous: the snapped cut is strictly INSIDE it.

    Without this the arms below could pass while testing nothing — a block the
    elision keeps whole is masked under either order, and the leak only exists
    when the cut falls between the block's first and last line.
    """
    snap = decoded[: (cap - len(builtin.BASH_TRUNCATION_MARKER)) // 2].rfind("\n") + 1
    start = decoded.index(block)
    assert start < snap < start + len(block), (
        f"the cut at {snap} is not inside the block [{start}, {start + len(block)}): "
        "this arm would test nothing"
    )


def test_a_cut_inside_a_multi_line_match_masks_the_kept_side(monkeypatch):
    """R1-1: the pass sees the WHOLE stream, and the cut cannot hide a fragment.

    Two assertions, one per half of the defect. First the ORDER: the text handed
    to the pass is byte-for-byte the decoded stream, so an elision can never
    remove bytes the mask has not seen. The round-1 revision elided first and
    failed here — it handed the pass ``cap`` characters of a larger stream —
    while every other arm in this file stayed green. Second the OUTCOME: the
    block's kept side comes back masked, not raw, because the mask runs while
    the block is still whole.

    Capped at 4 KiB so the arm costs kilobytes; ``cap`` is the only input the
    construction varies with, and the shipped number is exercised below.
    """
    cap = 4096
    monkeypatch.setattr(builtin, "_REDACT_STREAM_LIMIT_CHARS", cap)
    decoded, body, block = _decoded_stream_whose_block_contains_the_cut(cap)
    assert len(decoded) > cap, "the elision must bite for this arm to mean anything"
    _assert_the_cut_lands_inside(decoded, block, cap)

    seen: list[int] = []
    real = builtin._redact_tool_text

    def spy(text, context):
        seen.append(len(text))
        return real(text, context)

    monkeypatch.setattr(builtin, "_redact_tool_text", spy)
    # A store, not ``ToolContext(cwd=".")``: with no ``variables`` the pass is a
    # no-op (``_redact_tool_text`` returns its input untouched), so the OUTCOME
    # assertion below would read a raw body line on a pass that never ran.
    context = ToolContext(cwd=".", variables=VariableStore(cwd="."))
    out = builtin._redact_settled_stream(decoded, context)

    assert seen == [len(decoded)], (
        f"the pass was handed {seen} of {len(decoded)} characters: an elision ran "
        "before the mask, so a cut inside a multi-line match can publish the kept "
        "side raw"
    )
    assert body not in out, "a raw key body line survived the settled pass"
    assert "PRIVATE KEY" not in out, "the block's header survived the settled pass"
    assert out.count(REDACTION_MARKER) >= 1, "the block was dropped, not masked"


def test_the_shipped_cap_never_publishes_a_split_match(tmp_path):
    """R1-1 at the SHIPPED cap, through the spill the model can `read` later.

    The reviewer's exact case at ``_REDACT_STREAM_LIMIT_CHARS`` (4 MiB): a
    multi-line block wholly retained, ending in the last bytes of the retained
    head, with the snapped cut inside it. Checked on both surfaces a settled
    `bash` call publishes — the text the call site spills, and the bytes
    ``read spill://`` serves back out of that file. The elide-before-mask order
    failed both: 2,000 raw body lines in the spill, ``BEGIN`` line present, and
    the same fragment served to the model on `read`.
    """
    from local_operator.tools.spill import get_store

    cap = builtin._REDACT_STREAM_LIMIT_CHARS
    decoded, body, block = _decoded_stream_whose_block_contains_the_cut(cap)
    _assert_the_cut_lands_inside(decoded, block, cap)
    context = ToolContext(cwd=str(tmp_path), variables=VariableStore(cwd=str(tmp_path)))
    masked = builtin._redact_settled_stream(decoded, context)
    assert body not in masked, "the pass published a raw key body line"

    budget = builtin.TOOL_OUTPUT_LIMIT_CHARS - 2 * len(builtin.BASH_TRUNCATION_MARKER)
    out, _err, _footer, details = builtin._bash_oversized_streams(
        masked, "", budget, False, context
    )
    assert body not in out
    # ``details`` is optional on that return type and the spill payload is
    # ``Any``; both are narrowed here rather than unwrapped with a default that
    # pyright reads as an attribute access on ``None``.
    assert details is not None, "a spilled tail must report its details"
    spilled = details.get("spill")
    handle = spilled["handle"] if isinstance(spilled, dict) else None
    assert handle, "an over-budget settled stream must spill; without it this arm checks nothing"
    stored = get_store().read_lines(handle, 1, 10**7)
    assert stored is not None, "the handle must resolve in the store that wrote it"
    served, total = stored
    assert total > 1, "the spill is empty; the handle proves nothing"
    assert body not in "\n".join(served), "the spill the model can `read` carries a raw key line"


def test_the_settled_cap_bounds_what_is_published_not_the_pass():
    """The cap is an OUTPUT bound; the mask is what it is applied to.

    Pins the halves that need no fixture: the cap is the retention limit, so the
    only text it can drop is the retention notice, and it is larger than the
    display budget, so it cannot skip bytes the spill still publishes. What it is
    NOT — a bound on the pass input — is measured by the arms above; the round-1
    claim that an elision-first order "bounds the pass" is not in this file
    anywhere.
    """
    from local_operator.tools.spill import SPILL_ENTRY_LIMIT_BYTES

    assert builtin._REDACT_STREAM_LIMIT_CHARS == SPILL_ENTRY_LIMIT_BYTES
    assert builtin._REDACT_STREAM_LIMIT_CHARS > builtin.TOOL_OUTPUT_LIMIT_CHARS


# ---------------------------------------------------------------------------
# A weak credential name must not PROMOTE a bare identifier
# ---------------------------------------------------------------------------
#
# Registration is a session-wide PROMOTION, so a false positive here outlives
# the line that caused it. That is how a cosmetic redaction became committed
# corruption: a read carrying ``BUCKET_KEY=bucket_v4`` registered ``bucket_v4``,
# every later occurrence was masked — including inside a Go struct tag — and an
# agent reading its own file back took the marker for a display quirk and wrote
# it into source. Two DISTINCT field names came out byte-identical, index
# creation failed at boot with no error, and only a byte hash showed it.


def _promotes(line: str, value: str) -> bool:
    """Whether ``line`` leaves ``value`` registered for the rest of the session.

    The store is asked directly rather than through a rendered transcript: a
    mask that happens to hide the value in place and a REGISTRATION that masks
    it in every later result are different claims, and it is the second one that
    damages a file the agent then writes.
    """
    store = VariableStore(cwd=".")
    store.redact_with_report(line)
    return store.redact(value) != value


@pytest.mark.parametrize(
    "line",
    [
        "BUCKET_KEY=bucket_v4",
        '{"bucket_key": "bucket_v4"}',
        "NETWORK_BUCKET_KEY=bucket_v4",
    ],
)
def test_a_weak_credential_name_does_not_promote_a_bare_identifier(line: str) -> None:
    """The reported false positive: an identifier under a weak name is not a secret.

    ``key`` is a credential word, so the assignment rule reads
    ``BUCKET_KEY=<value>`` as a credential — but the VALUE says none did. The
    name only says one COULD sit there.
    """
    assert not _promotes(line, "bucket_v4"), (
        f"{line!r} promoted 'bucket_v4' to a session-wide redaction; every later "
        "occurrence of an ordinary identifier would be masked, which is the "
        "damage mode this test exists to keep closed"
    )


def test_a_weak_name_leaves_the_bare_identifier_readable_in_place() -> None:
    """Not promoted means not masked: the line a coding agent reads stays intact.

    A mask in place would still corrupt the agent's next edit — the value it
    copies back would be the marker — so the refusal has to cover the mask too,
    not only the registration.
    """
    line = "BUCKET_KEY=bucket_v4"
    scrubbed, _ = scrub_shapes_with_hits(line)
    assert scrubbed == line


@pytest.mark.parametrize(
    "line, value",
    [
        ("SERVICE_TOKEN=" + "FAKE" + "TOKENVALUE1234567890", "FAKE" + "TOKENVALUE1234567890"),
        ("GH_TOKEN=" + "ghp_" + "A" * 36, "ghp_" + "A" * 36),
        (
            "AWS_SECRET_ACCESS_KEY=" + "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY",
            "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY",
        ),
        (
            "mongodb://app:" + "FAKEPASSWORD" + "word@db.example.com/app",
            "FAKEPASSWORD" + "word",
        ),
    ],
)
def test_a_strong_name_or_a_real_shape_still_promotes(line: str, value: str) -> None:
    """The control: narrowing must not open a hole.

    A STRONG name (``…_token``, ``secret``) must keep masking any opaque value,
    and a DSN's password must keep being contained whatever its shape. Those are
    the corpus positives the value proof was relaxed for; this test is what
    stops the new refusal from being widened into them.
    """
    assert _promotes(line, value), f"{line!r} no longer contains {value!r}"


@pytest.mark.parametrize(
    "line, value",
    [
        # The clause keys off a snake_case WORD. Every value below is the same
        # alphabet, so a rule that widened back to "identifier-shaped" would
        # release them — which is exactly what agent review round 1 (R1-1)
        # measured: a 32-character hex key under the WEAK name `AES_KEY` came
        # back masked=False registered=False, i.e. a real credential in the
        # clear, and whether it escaped depended on its first character.
        (
            "AES_KEY=" + "abcdef0123456789" + "abcdef0123456789",
            "abcdef0123456789" + "abcdef0123456789",
        ),
        (
            "HASH_KEY=" + "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        ("SORT_KEY=" + "aB3kL9mN2pQ7Zr4", "aB3kL9mN2pQ7Zr4"),
        # ...and the same under the BARE ambiguous name the hyphen release is scoped
        # to: the release is the readable class's, so an opaque value under `key`
        # keeps its mask and its registration (verified in the fix's probe run).
        (_compact(("key", OPAQUE_UUID_VALUE)), OPAQUE_UUID_VALUE),
        (
            _compact(("key", "abcdef0123456789" + "abcdef0123456789")),
            "abcdef0123456789" + "abcdef0123456789",
        ),
    ],
)
def test_a_weak_name_still_masks_an_opaque_value(line: str, value: str) -> None:
    """The control that the first cut of this fix FAILED.

    A weak name plus a value that is opaque — a hex digest, a mixed-case token —
    must keep being masked and contained. The refusal is for snake_case WORDS,
    not for everything that happens to match an identifier's alphabet, and this
    test is what holds that line: it reds if the clause is widened.
    """
    assert _promotes(line, value), f"{line!r} no longer contains {value!r}"
    scrubbed, hits = scrub_shapes_with_hits(line)
    assert value not in scrubbed, f"{line!r} left {value!r} readable"
    assert hits, f"{line!r} produced no hit at all"


# ---------------------------------------------------------------------------
# The kebab-case identifier: a readable hyphen phrase under an ambiguous name
# ---------------------------------------------------------------------------
#
# The reported harm (2026-09-28) is the promotion failure the section above
# pins, on the class the underscore clause does not reach: a flag read arrives
# as a compact JSON result whose ``key`` field carries a readable kebab-case
# identifier, the assignment rule masked it, and the MASK REGISTERED the phrase
# — so every later occurrence in the session, including the ``flagKey``
# argument of the agent's own next call, came back as the marker. The
# underscore spelling's value proof is the ruling (R2-2); these tests hold the
# hyphen join to it and the release to its bounds.


def test_a_readable_hyphen_phrase_under_a_weak_name_is_released_whole() -> None:
    """No mask, no label, and NOTHING registered: the promotion stays closed.

    The containment pin: ``scrub_shapes_with_hits`` must return NO hit for the
    flag read, because a hit is what registers the phrase and makes it the
    session's problem in every later result. A mask alone would corrupt the
    read; the registration is what made the damage outlive the line.
    """
    line = _compact(("key", KEBAB_IDENTIFIER), ("name", "Example flag"))
    scrubbed, hits = scrub_shapes_with_hits(line)
    assert scrubbed == line
    assert not hits
    assert match_shape_names(line) == []
    assert not _promotes(line, KEBAB_IDENTIFIER)
    assert not _promotes("https://h/v1?key=" + KEBAB_IDENTIFIER, KEBAB_IDENTIFIER)


def test_the_flag_read_survives_and_the_later_argument_is_not_rewritten() -> None:
    """End to end through one store: the read, the later argument, and the control.

    (a) the read arrives unmasked; (b) the phrase the agent copies back into a
    later ``flagKey`` argument is not rewritten by containment; (c) the same
    store still masks a real credential — a narrowing that leaked while
    "fixing" (a)/(b) would fail (c).
    """
    store = VariableStore(cwd=".")
    read = _compact(("key", KEBAB_IDENTIFIER), ("name", "Example flag"))
    masked_read, report = store.redact_with_report(read)
    assert masked_read == read, "the flag read was rewritten"
    assert not report.labels and report.reached_model is False
    later = _compact(("flagKey", KEBAB_IDENTIFIER))
    assert store.redact(later) == later, "the later argument was rewritten"
    opaque = "abcdef0123456789" + "abcdef0123456789"
    payload = _compact(("api_key", opaque))
    assert opaque not in store.redact(payload), "a real credential stopped masking"


@pytest.mark.parametrize("spelling", ["key", "apikey", "api_key", "api-key"])
def test_every_ambiguous_query_spelling_releases_the_readable_phrase(spelling: str) -> None:
    """The query surface's half: the same class, on every ambiguous spelling.

    ``?key=`` had no value judgement at all; it now makes the assignment
    rule's weak-name one. The ``api[-_]?key`` spellings are strong names, so
    the assignment rule must DEFER to the query surface for them (see
    ``_is_an_ambiguous_query_param``) — which is why every spelling is
    exercised rather than one.
    """
    text = "https://h/v1?" + spelling + "=" + KEBAB_IDENTIFIER
    scrubbed, hits = scrub_shapes_with_hits(text)
    assert scrubbed == text, f"the {spelling} query value was rewritten"
    assert not hits, f"the {spelling} query value filed a hit"


@pytest.mark.parametrize(
    "value, masked",
    [
        (KEBAB_IDENTIFIER_WITH_DIGIT, False),
        (KEBAB_IDENTIFIER_FOUR_SEGMENT, False),
        (OPAQUE_UUID_VALUE, True),
        ("abcdef0123456789" + "abcdef0123456789", True),
    ],
)
def test_the_query_key_keeps_masking_every_opaque_value(value: str, masked: bool) -> None:
    """The query release is the class's, and only the class's.

    An opaque value under ``?key=`` keeps its mask: the caps are the whole
    boundary (the UUID fails the start anchor and the digit cap; the hex
    digest fails the separator requirement), and a cap that moved would fail
    here.
    """
    text = "https://h/v1?key=" + value
    scrubbed, _ = scrub_shapes_with_hits(text)
    assert (scrubbed != text) == masked


@pytest.mark.parametrize(
    "line",
    [
        _compact(("api_key", KEBAB_IDENTIFIER)),
        _compact(("password", KEBAB_IDENTIFIER)),
        "SECRET_KEY=" + KEBAB_IDENTIFIER,
        "https://h/v1?token=" + KEBAB_IDENTIFIER,
        "https://h/v1?password=" + KEBAB_IDENTIFIER,
        "https://h/v1?secret=" + KEBAB_IDENTIFIER,
    ],
)
def test_the_hyphen_release_is_confined_to_weak_and_ambiguous_names(line: str) -> None:
    """The bounds: strong names and non-ambiguous query names keep masking.

    The release's whole argument is that it is the SAME class the underscore
    spelling releases, under the SAME kind of name. A widening past that —
    a strong assignment name, ``?token=``/``?password=``/``?secret=`` — is
    a leak, and these rows are what would catch it.
    """
    scrubbed, _ = scrub_shapes_with_hits(line)
    assert KEBAB_IDENTIFIER not in scrubbed
    # PROMOTION moved in agent review round 1 (R1-1): a readable hyphen phrase is
    # a NAME — the judgement the snake_case clause already makes — so no name-driven
    # rule may make one session-wide, even under a strong name. The incident's
    # ``secret: <name>`` is this same spelling in this same context; pinning the
    # promotion here while closing it there would leave the amplifier open for every
    # strong-named spelling. The mask in place is what stays, and the cost is stated
    # in :func:`_is_dns_name`: a real password spelled as a kebab phrase under a
    # strong name is no longer contained session-wide, though every spelling-evidence
    # rule still masks it.
    assert not _promotes(line, KEBAB_IDENTIFIER), (
        f"{line!r} promoted a readable hyphen phrase; a name-driven rule must never "
        "become the session's word for a NAME (R1-1)"
    )


@pytest.mark.parametrize("spelling", ["key", "apikey", "api_key", "api-key"])
@pytest.mark.parametrize("trailer", ["&env=prod", "&page=2", "#section", "&"])
def test_a_readable_query_value_releases_past_its_own_boundary(spelling: str, trailer: str) -> None:
    """R1-1: the trailing segment is not part of the value, and nothing eats it.

    The assignment rule's run is ``[^\\s]{4,200}`` and crossed the query entry's
    boundary, so ``?key=<phrase>&env=prod`` was judged as one compound: the
    release missed and the fallback mask swallowed the trailing parameter. The
    fixed reading judges the phrase over the query entry's OWN boundary (first
    ``&``, ``#``, quote or whitespace), and ``nothing past the boundary may sit
    inside a mask``.
    """
    text = "https://h/v1/flags?" + spelling + "=" + KEBAB_IDENTIFIER + trailer
    scrubbed, hits = scrub_shapes_with_hits(text)
    assert scrubbed == text, f"{text!r} was rewritten"
    assert not hits, f"{text!r} filed a hit"
    assert match_shape_names(text) == []
    assert not _promotes(text, KEBAB_IDENTIFIER)


def test_a_trailing_query_segment_is_not_swallowed_or_registered() -> None:
    """The store half of R1-1: no compound registration, boundary intact.

    A mask would register what it matched; the regression's mask registered the
    COMPOUND (phrase + trailing parameter), so every later occurrence of that
    compound — and of the phrase — would have been rewritten. Asserted through
    the store: the line keeps its boundary, and neither the phrase nor the
    compound is contained afterwards.
    """
    store = VariableStore(cwd=".")
    text = "https://h/v1/flags?key=" + KEBAB_IDENTIFIER + "&env=prod"
    assert store.redact(text) == text
    compound = KEBAB_IDENTIFIER + "&env=prod"
    assert store.redact(compound) == compound, "the compound was registered"
    assert store.redact(KEBAB_IDENTIFIER) == KEBAB_IDENTIFIER


@pytest.mark.parametrize(
    "line, value, labels",
    [
        (
            "key=glpat-" + KEBAB_IDENTIFIER,
            "glpat-" + KEBAB_IDENTIFIER,
            {"credential-assignment"},
        ),
        (
            "key=sk-" + KEBAB_IDENTIFIER,
            "sk-" + KEBAB_IDENTIFIER,
            {"credential-assignment"},
        ),
        (
            "key=sk-" + "abcdefghijklmnopqrstuvwxyz",
            "sk-" + "abcdefghijklmnopqrstuvwxyz",
            {"credential-assignment"},
        ),
        (
            "key=glpat-" + "abcdefghijklmnopqrstuvwxyz",
            "glpat-" + "abcdefghijklmnopqrstuvwxyz",
            {"credential-assignment"},
        ),
    ],
)
def test_an_issuer_prefixed_value_keeps_its_mask_and_its_label(
    line: str, value: str, labels: set[str]
) -> None:
    """R1-2: the release must not steal the issuer prefixes' values.

    Judging the class on spelling alone moved ``key=glpat-<name>`` and
    ``key=sk-<name>`` from masked to released, and moved an unbroken tail's
    LABEL from the assignment rule to the vendor rule. The exclusion reuses the
    vendor rule's own pattern, so the values stay masked and the labels match
    the base spelling.
    """
    assert _promotes(line, value), f"{line!r} stopped masking"
    scrubbed, _ = scrub_shapes_with_hits(line)
    assert value not in scrubbed
    assert set(match_shape_names(line)) == labels, f"{line!r} label moved"


@pytest.mark.parametrize(
    "line, value",
    [
        (
            "https://h/v1/flags?key=glpat-" + KEBAB_IDENTIFIER,
            "glpat-" + KEBAB_IDENTIFIER,
        ),
        (
            "https://h/v1/flags?key=sk-" + KEBAB_IDENTIFIER,
            "sk-" + KEBAB_IDENTIFIER,
        ),
    ],
)
def test_a_query_carrier_masks_a_vendor_shaped_value_without_containing_it(
    line: str, value: str
) -> None:
    """R3-2: a query parameter's ``=`` is not an assignment operator.

    These two rows used to sit in the parametrization above and assert promotion,
    because the containment gate answered ``assigned`` by scanning the match text
    for an ``=`` — and a query parameter always carries one inside its NAME group.
    A query parameter is a REFERENCE: the value is still masked in place and still
    carries the query rule's label, but it is not promoted to a session redaction,
    which is R2-1's "a name is never contained" for this carrier.
    """
    assert not _promotes(line, value), f"{line!r} promoted a query-carried NAME"
    scrubbed, _ = scrub_shapes_with_hits(line)
    assert value not in scrubbed
    assert set(match_shape_names(line)) == {"credential-query-param"}


#: The corpus the released class is MEASURED over — values already exercised through
#: the assignment rule, so the probe is the same call the pipeline makes (`KEY=<value>`
#: through a real store) rather than a table of strings someone maintains by hand.
_RELEASE_PROBE_VALUES = (
    # BOUNDARY PROBES — one inside each rule's own band, and each is MASKED on this
    # head, so loosening its rule releases it and moves the measurement. They are the
    # only corpus entries that can discriminate, and the lesson is recorded because it
    # cost five review rounds: a probe that does not sit INSIDE the band guards
    # nothing. Round 3 (R3-1) widened the digit cap with the module green; round 4
    # (R4-1) did the same to the length cap, because every probe was shorter than the
    # cap it was supposed to be testing; round 5 (R5-1) did the same to the alphabet,
    # because the one uppercase-carrying probe also carried enough digits for the
    # digit cap to refuse it first; round 6 (R6-1) did the same to the start anchor,
    # with no corpus value leading with a digit or a capital. A probe has to fail the
    # rule it guards and nothing else.
    #
    # Every arm of the refusal and the corpus value that DECIDES it. Keep this list
    # and the probes together: an arm added without a probe here is the same failure
    # again, and five rounds were spent rediscovering one arm at a time.
    #   digit cap            -> "quick_brown_fox_123"
    #   length cap           -> "mongo_primary_admin_passphrase_01" (33 chars)
    #   alphabet             -> "us_East_1"
    #   start anchor         -> "2fa_backup_codes"
    #   underscore required  -> "bucketv4" (refused only by the missing "_")
    #   end anchor           -> "us_East_1" (`fullmatch` -> `match` reds on it)
    #   the `not strong` gate -> NO single-value probe can straddle it: the whole
    #     corpus is measured under the weak name "KEY", so removing the gate
    #     (`redaction_shapes.py`, the `and not strong` condition) leaves THIS test
    #     green and reds 354 rows of
    #     `test_a_credential_shape_is_masked_on_every_surface` instead. That sibling
    #     test owns the condition — a green reading here is NOT coverage of it
    #     (agent review R7-1).
    #
    # The HYPHEN join carries its own probes since 2026-09-28, when the weak-name
    # release gained that half of the class: the caps are shared, so every arm is
    # measured on BOTH joins rather than one (the absence that used to be recorded
    # here is now the reverse gap):
    #   hyphen digit cap     -> "quick-brown-fox-123" (3 digits)
    #   hyphen length cap    -> "mongo-primary-admin-passphrase-01" (33 chars)
    #   hyphen alphabet      -> "us-East-1"
    #   hyphen start anchor  -> "2fa-backup-codes"
    #   hyphen separator     -> "bucketv4" too (refused by the missing "-")
    "quick_brown_fox_123",  # 3 digits -> the digit cap
    "bucketv4",  # no underscore -> the underscore rule
    "mongo_primary_admin_passphrase_01",  # 33 chars -> the length cap
    "primary_replica_connection_string_01",  # 36 chars -> the length cap
    "us_East_1",  # uppercase -> the alphabet
    "2fa_backup_codes",  # digit-leading -> the start anchor
    "quick-brown-fox-123",  # 3 digits -> the hyphen digit cap
    "mongo-primary-admin-passphrase-01",  # 33 chars -> the hyphen length cap
    "2fa-backup-codes",  # digit-leading -> the hyphen start anchor
    "us-East-1",  # uppercase -> the hyphen alphabet
    "bucket_v4",
    "bucket_v6",
    "schema_registry",
    "service_account_name",
    "prod_db_pass_01",
    "user_1_pass",
    "sec1_ret",
    "db_password_1",
    "vault_token_1",
    "rabbit_pass_01",
    "grafana_admin_pass",
    "my_password",
    "db_pass",
    "hunter2",
    "correct_horse_battery_staple",
    "server_password_2",
    "redis_auth_1",
    "mq_secret_01",
    "api_key_prod",
    "admin_pw_01",
    "network_bucket_v4",
    "ca_central_1",
    "us_east_1",
    "internal_token_2",
    "app_secret_key",
    "staging_db_pass_02",
    "smtp_pass_1",
    "ldap_bind_pw",
    "kafka_sasl_secret",
    "db_user_name",
    "cache_key_name",
    "swordfish",
    "correct-horse-battery",
    "feature-flag-check-enabled",
    "is-clm-2-enabled",
    "rollout-check-2-v3",
    "this-is-a-plain-kebab-slug",
    "hunter2x",
    "aB3kL9mN2pQ7Zr4",
    "abcdef0123456789abcdef0123456789",
)


def _released_values() -> set[str]:
    """The corpus values this head neither masks nor contains.

    Asked of the STORE rather than a rendered transcript: a mask that hides the
    value in place and a REGISTRATION that hides it in every later result are
    different claims, and the released class is about both being gone.
    """
    released: set[str] = set()
    for value in _RELEASE_PROBE_VALUES:
        # A fresh store per value on purpose: registration is sticky WITHIN a store,
        # so reusing one would let an earlier value's registration decide a later
        # value's reading and the corpus would stop measuring single values.
        store = VariableStore(cwd=".")
        scrubbed, _ = store.redact_with_report("KEY=" + value)
        if value in scrubbed and store.redact(value) == value:
            released.add(value)
    return released


#: FROZEN, in both directions, and this is a RATCHET rather than a list: every corpus
#: value outside this set is masked and contained on this head, so a WIDENING of the
#: refusal (a bigger digit cap, a longer length cap, a looser shape) releases one and
#: reds, and a NARROWING masks one and reds. Both have to come through an edit to this
#: set with a reason in the commit.
#:
#: It reds only for the rules a probe actually straddles, which is why the boundary
#: probes exist and why each one names its rule. A rule with no probe inside its band
#: is unguarded however wide the rest of the corpus looks.
#:
#: The first cut of this froze a hand-picked three values and agent review round 3
#: (R3-1) showed exactly what that was worth: it caught a SHRINK and nothing else, so
#: the clause could be widened to three digits and release `db_password_1`-style
#: values with the whole module still green. Measuring the class is the fix.
#:
#: The hyphen join's members were added on 2026-09-28 with the kebab-case
#: release — the same declared class on its other join, under the same weak
#: name ("KEY") this set is measured with. ``correct-horse-battery`` moved from
#: masked to released by that change; the other four are the class's own
#: boundary values. The commit carries the trade argument; this note is what
#: records that ONE decision moved both directions' membership.
_RELEASED_WORD_SHAPED = frozenset(
    (
        "admin_pw_01",
        "api_key_prod",
        "app_secret_key",
        "bucket_v4",
        "bucket_v6",
        "ca_central_1",
        "cache_key_name",
        "correct-horse-battery",
        "correct_horse_battery_staple",
        "db_pass",
        "db_password_1",
        "db_user_name",
        "feature-flag-check-enabled",
        "grafana_admin_pass",
        "hunter2",
        "internal_token_2",
        "is-clm-2-enabled",
        "kafka_sasl_secret",
        "ldap_bind_pw",
        "mq_secret_01",
        "my_password",
        "network_bucket_v4",
        "prod_db_pass_01",
        "rabbit_pass_01",
        "redis_auth_1",
        "rollout-check-2-v3",
        "schema_registry",
        "sec1_ret",
        "server_password_2",
        "service_account_name",
        "smtp_pass_1",
        "staging_db_pass_02",
        "swordfish",
        "this-is-a-plain-kebab-slug",
        "us_east_1",
        "user_1_pass",
        "vault_token_1",
    )
)


def test_the_released_word_shaped_class_is_measured_and_frozen() -> None:
    """The cost of the fix, measured rather than listed.

    These values are not oversights — the operator ruled that the narrowing stands
    and the released class is recorded, on the principle that a value stored in
    something credential-shaped is not thereby a secret and only keys and passwords
    need masking. This test does not ask for them to be masked; it asks that the set
    never move without someone deciding to, and it measures the set rather than
    trusting this comment.
    """
    measured = _released_values()
    newly_released = sorted(measured - _RELEASED_WORD_SHAPED)
    newly_masked = sorted(_RELEASED_WORD_SHAPED - measured)
    assert not newly_released and not newly_masked, (
        "the released class moved — the refusal was widened or narrowed without "
        f"declaring it. newly released: {newly_released}; newly masked: {newly_masked}. "
        "If deliberate, update _RELEASED_WORD_SHAPED in the same commit and say why."
    )


def test_the_shape_table_never_matches_its_own_source() -> None:
    """The defining file must not trip the scanner it defines.

    WHY THIS EXISTS. ``redaction_shapes.py`` names the credential shapes it knows in
    its own prose: the examples that explain a rule are written in the shape the rule
    matches. Before this guard, reading the file therefore MASKED it — its docstrings
    came back to an agent with the examples replaced by the marker and, worse, a
    handful of the matched spans were graded ``exposed``. ``reached_model`` is
    ``any(hit.exposed …)``, so an agent that merely READ this file filed a rotation
    demand for a credential that does not exist; a reviewer subagent was stopped
    mid-round by exactly that. A file that documents the shapes has to stay legible to
    the reader it documents them for, and reading documentation may never be an
    incident.

    WHAT IT PINS, and why zero rather than only "zero exposed". The primary
    requirement is that no hit be ``exposed`` — nothing may reach the model as
    readable credential material, and no notice may fire. This holds the whole table
    to ZERO hits: an ordinary reader has no reason to see this file masked at all, and
    a residual hit — even a contained one — is a spot where the prose is written as a
    live example rather than a description. If a genuinely unmovable hit is ever
    reintroduced (a rule that cannot be described without instantiating itself),
    narrow this to the ``exposed`` half and record the residual here, which is a
    decision rather than a silent widening.

    The source is read from the installed module rather than a repository-relative
    path, so the assertion follows the file this test's own interpreter loads.
    """
    source = Path(redaction_shapes.__file__).read_text()
    _masked, hits = scrub_shapes_with_hits(source)
    exposed = [hit.label for hit in hits if hit.exposed]
    assert not exposed, (
        "the shape table matches its own source as EXPOSED credential material, so an "
        f"agent reading this file would file a rotation demand. labels: {exposed}"
    )
    assert not hits, (
        "the shape table masks its own prose, leaving the file that documents the "
        f"shapes illegible: {[(hit.label, hit.window) for hit in hits]}"
    )


# --- a secret NAME is never masked, and never becomes a redaction ------------
#
# The operator-visible incident (2026-10-01): an agent ran a command the secret-sink
# refused, the refusal's footer taught ``--secret`` followed by a word the shape layer
# had masked, the refusal's own ``secret:`` line naming the store entry was masked AND
# registered (so the name was deleted from every later result), and the agent copied
# the mask marker as if it were a store name: ``No secret named '<marker>'``. Three
# parts, one test each, plus the driving test that proves the real chain.

#: A name the query rule DOES mask in place (its value rule is name-blind). Used only
#: to prove that masking-in-place no longer registers a name-grammar token.
_QUERY_NAMED_TOKEN = "_".join(["ZZ", "DSN", "PROD"])


def _refusal_for_a_name_bearing_command() -> tuple[str, str]:
    """The REAL refusal text for ``lop secret run`` whose child echoes the exported variable.

    Built from the scanner and ``refusal_text`` rather than pasted, so a change to the
    footer's wording is exercised here instead of left behind in a fixture.
    """
    # The PRINTING form: the value is echoed back, which is what the sink refuses. (A
    # length probe such as ``echo ${#VAR}`` is deliberately allowed, so it would never
    # produce a refusal to drive.)
    command = (
        "lop secret run --"
        + "secret "
        + STORE_ENTRY_NAME
        + " -- bash -c 'echo $"
        + STORE_ENTRY_NAME
        + "'"
    )
    result = secret_sinks.scan_command(command)
    assert result.refused, "the driving command must be one the sink refuses"
    return command, secret_sinks.refusal_text(result, text=command, tool_name="bash")


def test_the_refusal_reaches_the_model_with_its_names_intact_and_registers_nothing() -> None:
    """Drive the real chain: scan -> refusal -> store redaction AND the session hook.

    FAIL-ON-REVERT, per clause (each measured by reverting it alone):

    * the reference-placeholder verdict in ``_value_is_a_reference_to_a_credential``
      (change A) -> the footer's ``--secret`` placeholder is masked and the
      ``a refusal's names were rewritten`` assertion reds;
    * the store-grammar clause in ``_value_is_not_a_credential`` (change B) -> the
      refusal's ``secret:`` line is masked and registered, and the same assertion reds;
    * the store-grammar refusal in ``is_registerable_component`` (change C) alone is
      pinned by :func:`test_a_name_the_shape_layer_still_masks_in_place_is_not_registered`
      (B shadows it on this input, so it cannot red here).
    """
    _command, refusal = _refusal_for_a_name_bearing_command()
    assert SECRET_REFERENCE_PLACEHOLDER in refusal, "the footer no longer carries the placeholder"
    assert f"secret: {STORE_ENTRY_NAME}" in refusal, "the refusal no longer names the entry"

    store = VariableStore(cwd=".")
    masked, report = store.redact_with_report(refusal)
    assert masked == refusal, "a refusal's names were rewritten"
    assert report.labels == ()
    assert store.redaction_values() == [], "a name entered the session's redaction set"

    session = _session()
    session._variables = VariableStore(cwd=".")
    assert session._redact_tool_result_text(refusal) == refusal
    assert session._variables.redaction_values() == []
    # ...and the deletion cascade that made the incident: a LATER result naming the
    # entry, including inside a shell interpolation, still reads in the clear.
    later = f'lop secret run --secret {STORE_ENTRY_NAME} -- sh -c "echo ${{{STORE_ENTRY_NAME}}}"'
    assert session._redact_tool_result_text(later) == later


@pytest.mark.parametrize(
    "text",
    [
        SECRET_NAME_REFUSAL_FOOTER,
        "--" + "secret " + SECRET_REFERENCE_PLACEHOLDER,
        "secret" + ": " + SECRET_REFERENCE_PLACEHOLDER,
        "  secret" + ": " + STORE_ENTRY_NAME,
        "secret" + ': "' + STORE_ENTRY_NAME + '"',
        '{"secret": "' + STORE_ENTRY_NAME + '"}',
    ],
    ids=["footer", "flag-placeholder", "line-placeholder", "line-entry", "quoted", "json"],
)
def test_a_name_is_left_byte_identical_and_nothing_is_registered(text: str) -> None:
    """The shape layer neither masks nor registers a NAME, on the bare scrub and the store.

    FAIL-ON-REVERT: the ``footer`` and ``flag-placeholder`` rows red without change A;
    ``line-entry``, ``quoted`` and ``json`` red without change B (the quoted and JSON
    spellings reach the same predicate through ``_assignment_value_guard``, which the
    rows prove rather than assume).
    """
    masked, hits = scrub_shapes_with_hits(text)
    assert masked == text and hits == []
    store = VariableStore(cwd=".")
    assert store.redact_with_report(text)[0] == text
    assert store.redaction_values() == []


def test_a_name_the_shape_layer_still_masks_in_place_is_not_registered() -> None:
    """The amplifier's gate: a masked name-grammar token is never promoted.

    ``?secret=`` is a query rule whose value test is name-blind, so it still masks the
    token IN PLACE (the value side is unchanged) — but a name-grammar token must not
    become a session-wide redaction, because a promoted name is deleted from every
    later result.

    FAIL-ON-REVERT: the store-grammar refusal in ``is_registerable_component``
    (change C). Without it the token is registered and both assertions red.
    """
    text = "https://h/cb?" + "secret=" + _QUERY_NAMED_TOKEN
    store = VariableStore(cwd=".")
    masked, report = store.redact_with_report(text)
    assert masked != text and _QUERY_NAMED_TOKEN not in masked, "in-place masking was lost"
    assert report.labels, "the detection was lost"
    assert store.redaction_values() == [], "a name-grammar token was registered session-wide"
    assert not redaction_shapes.is_registerable_component(_QUERY_NAMED_TOKEN)


@pytest.mark.parametrize(
    "text",
    [
        "--" + "secret " + "correct_horse_battery",
        "PASSWORD" + "=swordfish",
        "token" + "=abcdefghijklmnop",
        "--" + "password " + "PASSWORD",
    ],
    ids=["lowercase-name-flag", "password-assign", "token-assign", "caps-word-flag"],
)
def test_the_value_side_still_masks_beside_the_name_release(text: str) -> None:
    """The release is scoped to NAMES: the pinned value-side positives keep masking."""
    masked, hits = scrub_shapes_with_hits(text)
    assert masked != text and hits


# --- 2026-10-09: a vendor-prefixed single-word identifier is a NAME ----------------------


@pytest.mark.parametrize("case", VENDOR_IDENTIFIER_MATRIX, ids=lambda c: c.reason[:48])
def test_a_vendor_prefixed_identifier_is_not_masked(case: Case) -> None:
    """Every prefix in both vendor tables, in every source position, stays readable.

    The defect this pins is a FEEDBACK LOOP, not a cosmetic mask: the model copies what
    it saw into ``edit``/``write`` and the marker lands in source (see
    ``tests/unit/harness/test_loop_redaction_feedback.py``). Name-agnostic is the claim
    under test, so it is asserted against EVERY prefix in the tables rather than the one
    that was reported. FAIL-ON-REVERT: ``_VENDOR_TAIL_IS_ONE_WORD`` in
    ``_vendor_tail_guard``.
    """
    masked, hits = scrub_shapes_with_hits(case.text)
    assert masked == case.text and not hits, case.reason


@pytest.mark.parametrize("case", VENDOR_REAL_KEY_POSITIVES, ids=lambda c: c.reason[:48])
def test_a_real_vendor_key_still_masks_beside_the_identifier_release(case: Case) -> None:
    """The release is bounded: case, a digit, or 16+ letters keeps the mask."""
    masked, hits = scrub_shapes_with_hits(case.text)
    assert masked != case.text and hits, case.reason


def test_a_one_word_name_glued_to_a_value_is_not_released() -> None:
    """Agent review R1: the identifier release is for the BARE word, never ``word=value``.

    The first cut mirrored the two-word form's ``=value`` arm and so let the VALUE of a
    ``<prefix>_<word>=<secret>`` pair through where the base masked it whole. Asserted on
    the value itself (not just "something masked") and against the bare word beside it.
    FAIL-ON-REVERT: re-adding the ``=`` arm to ``_VENDOR_TAIL_IS_ONE_WORD``.
    """
    value = "Hunter2" + "Secret99"
    word = "availab" + "le"
    pair = "gsk" + "_" + word + "=" + value
    assert value not in scrub_shapes(pair)
    assert value not in scrub_shapes("export X=" + pair)
    bare = "gsk" + "_" + word
    assert scrub_shapes(bare) == bare


def test_the_identifier_release_ceiling_is_exactly_fifteen_letters() -> None:
    """15 letters release, 16 mask: the boundary as a pair, so a drift reds one side."""
    at_ceiling = "xai" + "_" + "a" * 15
    over_ceiling = "xai" + "_" + "a" * 16
    assert scrub_shapes(at_ceiling) == at_ceiling
    assert scrub_shapes(over_ceiling) != over_ceiling
    short = "xai" + "_" + "a" * 7
    assert scrub_shapes(short) == short, "below the 8 floor: no match"


# ---------------------------------------------------------------------------
# The client-inline anchor: a command word, never a filename stem
# ---------------------------------------------------------------------------
#
# Operator-reported 2026-10-16. ``\b`` treats the dot in a module path as a
# boundary, so the old anchor fired on a SOURCE-FILE NAME and then masked any
# package-style ``-p`` argument within 200 characters of it. Measured on session
# ``19b15d6e369d``: one reasoning line masked a real crate NAME and REGISTERED
# it, after which crate paths, ``cargo test -p <crate>``, ``git add`` pathspecs
# and a later ``project`` tool ``name:`` argument all came back as the marker.
# The reported symptom was a cargo command whose package argument had become the
# marker, failing with "package pattern(s) … not found in workspace".
#
# FAIL-ON-REVERT: restoring the bare ``\b`` anchor reds the rows whose input
# carries a `-p`/`-a` flag after the stem (measured: 5 of the 6 non-invocation
# rows red; the slug row passes on the reverted source because it carries no
# flag for the old rule to reach, and it is kept as a boundary row).

#: The client name that anchored the false positive, built so this test file
#: itself stays legible to the scanner it exercises.
_MONGO = "mon" + "go"

#: A real crate name, the value that was destroyed in the incident.
_INCIDENT_CRATE = "minerva" + "-" + "core" + "-" + "platform"


@pytest.mark.parametrize(
    "line",
    [
        # the operator's exact damage: a package flag after a filename stem
        _MONGO + ".rs; cargo test -p " + _INCIDENT_CRATE + " --lib legal_mda_payload",
        # the verbatim reasoning text from the incident session
        "The "
        + _MONGO
        + ".rs edits succeeded compilation earlier (`cargo check -p "
        + _INCIDENT_CRATE
        + " --all-targets` PASSED after e",
        # a crate path and a package flag on one line
        "g crates/"
        + _INCIDENT_CRATE
        + "/src/"
        + _MONGO
        + ".rs; cargo test -p "
        + _INCIDENT_CRATE
        + " --lib x",
        _MONGO + ".rs; cargo clippy -p " + _INCIDENT_CRATE + " --all-targets",
        # a hyphenated slug and a path segment are not invocations either
        "see " + _MONGO + "-driver notes",
        "src/" + _MONGO + "/main.rs; go test -p pkg",
    ],
)
def test_a_client_name_that_is_not_an_invocation_never_anchors_the_rule(line: str) -> None:
    """A filename stem, a slug or a path segment must not anchor the client rule.

    The rule's stated subject is "the client binary" — a word being INVOKED. A
    stem reaches a package flag and masks it; these rows are the pinned harm.
    """
    masked, hits = scrub_shapes_with_hits(line)
    assert masked == line, f"{line!r} was rewritten"
    assert not hits, f"{line!r} filed a hit"
    assert not _promotes(line, _INCIDENT_CRATE), f"{line!r} registered the crate name"


@pytest.mark.parametrize(
    "line",
    [
        "mysql -u root -p" + "s3cr3tPw" + " -e 'show databases'",
        "mongosh -p" + "s3cr3tPw" + " --eval 'db.stats()'",
        "redis-cli -a " + "s3cr3tPw" + " ping",
        "psql -h h -p " + "s3cr3tPw" + " -U admin",
        _MONGO + " -p " + "s3cr3tPw" + " --eval x",
        "/usr/bin/" + _MONGO + " -p " + "s3cr3tPw" + " --eval x",
        # a LINE BREAK is a command boundary: a multi-line result's next line
        # starts a command, and review round 1 caught this leaking when the
        # leading class carried no newline.
        "line one\n" + "mysql -p " + "s3cr3tPw",
        "line one\r\n" + "psql -p " + "s3cr3tPw",
        "line one\n" + "redis-cli -a " + "s3cr3tPw",
        # ...and a BACKTICK substitution is a command too: review round 1's second
        # leak. The enumerated leading class missed it; the negative lookbehind
        # that replaced the class admits every separator by construction.
        "`" + "mysql -p " + "s3cr3tPw" + "`",
        "$(" + "psql -p " + "s3cr3tPw" + ")",
        "x || " + "redis-cli -a " + "s3cr3tPw",
        "-- " + "mysqldump -p " + "s3cr3tPw",
    ],
)
def test_a_real_client_invocation_still_masks_its_inline_password(line: str) -> None:
    """The controls: every true positive keeps its mask, path-qualified included.

    A narrowing that leaked here would be the worse failure — these are the
    inline-password spellings the rule exists for.
    """
    masked, hits = scrub_shapes_with_hits(line)
    assert masked != line, f"{line!r} stopped masking"
    assert [h.label for h in hits] == ["client-inline-password"], f"{line!r}: {hits}"


@pytest.mark.parametrize(
    "line",
    ["docker run -p 8080:80 nginx", "ssh -p 2222 host", "go test -p pkg"],
)
def test_the_published_port_negatives_are_untouched_by_the_anchor(line: str) -> None:
    """``-p`` as a PORT (or a Go package flag) is not this rule's, and never was."""
    assert scrub_shapes(line) == line, f"{line!r} was rewritten"


@pytest.mark.parametrize(
    ("command", "label"),
    [
        ("op read op://vault/item/password", "secret cli"),
        ("cd x && op read op://a/b/c", "secret cli"),
        ("security find-generic-password -s svc -w", "secret cli"),
        ("git add .env", "git"),
        ("git add f.env", "git"),
        ("git add .env.local", "git"),
        ("git add src/app.py config/sa-service-account.json", "git"),
        ("git add id_ed25519", "git"),
        ("git add certs/tls.pem && git commit -m x", "git"),
        ("git commit -m wip prod.env", "git"),
    ],
)
def test_the_new_secret_task_advisories_steer(command: str, label: str) -> None:
    """Warn-only steers for two egregious habits (never a block; see DUMP_SHAPES)."""
    notice = credential_dump_notice(command)
    assert notice is not None and notice.startswith(f"[credential guard] {label}:"), notice


@pytest.mark.parametrize(
    "command",
    [
        # Piped or captured: the sanctioned consumer forms.
        "op read op://v/i/p | docker login --password-stdin",
        'docker login -p "$(op read op://v/i/p)" registry',
        "x=$(op read op://v/i/p)",
        "op read --out-file /tmp/k op://v/i/p",
        "security find-generic-password -s svc -w | pbcopy",
        "security find-generic-password -s svc",
        # Not a credential file, or not a path argument.
        "git add .env.example",
        "git add prod.env.sample",
        "git add ~/.ssh/id_ed25519.pub",
        'git commit -m "drop .env"',
        "git add -A",
        "git add environment.py docs/env.md",
    ],
)
def test_the_new_advisories_stay_quiet_on_the_safe_forms(command: str) -> None:
    assert credential_dump_notice(command) is None, command


def test_program_auth_lookup_guard_handles_multiline_lf_and_crlf() -> None:
    """Shared ``npmrc-auth-token`` guard stops at line ends (LF/CRLF) without crossing lines."""
    auth_call = "vault_" + "auth=" + "cfg." + 'get_object("vaultAuth")'
    auth_lookup = auth_call + " or {},"
    fake_hex = "a1b2c3d4e5f6" * 2

    for text in (
        f'configure(\n    {auth_lookup}\n    mode="strict",\n)\n',
        f'configure(\r\n    {auth_lookup}\r\n    mode="strict",\r\n)\r\n',
    ):
        masked, hits = scrub_shapes_with_hits(text)
        assert masked == text and not hits

    # Multiline literal fallback and same-line trailing secret still mask.
    for risky in (
        f'configure(\n    {auth_call} or "{fake_hex}",\n)\n',
        f'configure(\r\n    {auth_call} or "{fake_hex}",\r\n)\r\n',
        f'{auth_lookup} other_{"auth"}="{fake_hex}"',
        f'{auth_lookup}\n_{"auth"}={fake_hex}\n',
    ):
        masked, hits = scrub_shapes_with_hits(risky)
        assert masked != risky and any(h.label == "npmrc-auth-token" for h in hits), risky


def test_npmrc_guard_releases_quoted_multiword_auth_values() -> None:
    """Field case 2026-12-17: a quoted, multi-word ``*_AUTH`` filter is prose, not npm auth."""
    dq, sq = '"', "'"
    field_filter = (
        "resource.type="
        + dq
        + "service_account"
        + dq
        + " AND protoPayload.methodName="
        + dq
        + "GenerateAccessToken"
        + dq
        + " AND protoPayload.authenticationInfo.principalEmail="
        + dq
        + "sa@proj.iam.gserviceaccount.com"
        + dq
    )
    field = "GAT" + "_AUTH=" + sq + field_filter + sq
    for text in (field, f"Run:\n\n    {field}\n", f"{field}\r\nnext line\r\n"):
        masked, hits = scrub_shapes_with_hits(text)
        assert masked == text and not hits, text

    b64 = "dG9rZW4xMjM0" + "NTY3ODkw"
    npm_token = "npm" + "_" + "A1b2C3d4E5f6G7h8I9j0" + "K1l2M3n4O5p6Q7r8"
    for risky in (
        "FOO" + "_AUTH=" + sq + b64 + sq,
        "FOO" + "_AUTH=" + dq + "dG9rZW4xMjM0 NTY3ODkw",
        "FOO" + "_AUTH=" + sq + "dG9rZW4xMjM0\nNTY3ODkw" + sq,
        "_auth" + "=" + sq + "dG9rZW4xMjM0 NTY3ODkw" + sq,
        "//registry.npmjs.org/:" + "_authToken=" + sq + "dG9rZW4xMjM0 NTY3ODkw" + sq,
        "FOO" + "_AUTH=" + sq + npm_token + " x" + sq,
        "PROXY" + "_AUTH=" + dq + "Bearer " + "abcDEF123456ghiJKL789" + dq,
    ):
        masked, hits = scrub_shapes_with_hits(risky)
        assert masked != risky and any(h.label == "npmrc-auth-token" for h in hits), risky


# Round-1 review on PR #5399 (R1-1): credential-shaped `*_AUTH` values whose
# secret sits in the 2nd/3rd word or an inner pair must stay blocked. Every
# token is built by concatenation so this file never carries a credential shape.
_R11_TOK = "Zq7" + "Lm2Xp9Rt4Vb8Nc1Kd6Hs3Jw5Fy0Ga" + "Ue4TiOo9Pq"
_R11_UUID = "3f2b9c1e" + "-4d5a-4b6c-9e8f-" + "1a2b3c4d5e6f"
_R11_B64 = "dG9rZW4xMjM0" + "NTY3ODkw"
_R11_SHORT_B64 = "dXNlcjpwYXNz" + "=="
_R11_HEX = "9f86d081884c7d65" + "9a2feaa0c55ad015"
_R11_SID = "AC" + _R11_HEX[::-1]
_R11_PW = "hunter2" + "Pass9"
_R11_CREDENTIAL_LINES = (
    "API" + "_AUTH" + '="Bearer ' + _R11_TOK + '"',
    "SPLUNK" + "_AUTH" + '="Splunk ' + _R11_UUID + '"',
    "SF" + "_AUTH" + '="OAuth ' + _R11_TOK + '"',
    "export SERVICE" + "_AUTH" + '="Basic ' + _R11_B64 + '"',
    "NPM" + "_AUTH" + '="' + _R11_SHORT_B64 + ' x"',
    "NPM_CONFIG_" + "_AUTH" + '="' + _R11_SHORT_B64 + ' x"',
    "export NPM" + "_AUTH" + "='" + _R11_B64 + " # rotated'",
    "HDR" + "_AUTH" + '="Authorization: Bearer ' + _R11_TOK + '"',
    "PROXY" + "_AUTH" + '="Proxy-Authorization: Basic ' + _R11_B64 + '"',
    "AZ" + "_AUTH" + '="SharedKey acct:' + _R11_TOK + '"',
    "REDIS" + "_AUTH" + '="default ' + _R11_PW + '"',
    "TWILIO" + "_AUTH" + '="' + _R11_SID + " " + _R11_HEX + '"',
    "GIT" + "_AUTH" + '="x-access-token ' + _R11_TOK + '"',
    "FOO" + "_AUTH" + '="' + _R11_TOK + " " + _R11_TOK + '"',
    "DB" + "_AUTH" + '="--password ' + _R11_PW + '"',
    "FOO" + "_AUTH" + '="' + _R11_HEX + ' prod"',
    "PG" + "_AUTH" + '="host=db user=app password=' + _R11_PW + '"',
    "KAFKA" + "_AUTH" + '=\'PlainLoginModule required username="app" password="' + _R11_PW + "\";'",
    "DOCKER"
    + "_AUTH"
    + '=\'{"auths": {"registry.example.com": {"auth": "'
    + _R11_SHORT_B64
    + "\"}}}'",
    "FOO" + "_AUTHTOKEN" + '="' + _R11_B64 + ' x"',
    "BASIC" + "_AUTH" + '="admin ' + _R11_PW + '"',
)


def test_r1_1_credential_shaped_auth_values_stay_masked() -> None:
    # Every line is masked again (by `npmrc-auth-token`, or by a header shape that
    # wins the overlap), as before PR #5399. The npm shape's value group stops at
    # whitespace, so a FIRST-word secret is what it hides: the review found the
    # base64 of an `NPM_AUTH` / `NPM_CONFIG__AUTH` value left unmasked in output
    # by the word-shape-only release.
    for line in _R11_CREDENTIAL_LINES:
        masked, hits = scrub_shapes_with_hits(line)
        assert masked != line and hits, line
    for line in _R11_CREDENTIAL_LINES[4:7]:
        masked, _hits = scrub_shapes_with_hits(line)
        assert _R11_SHORT_B64 not in masked and _R11_B64 not in masked, line


def test_vendor_prefixed_python_keyword_identifier_is_not_masked() -> None:
    """A vendor-prefixed keyword bound to a bare local variable is code, not a token.

    Field case (2026-12-22, session 7cbba8fd9620): multiline calls in
    ``vault_agent/resolve.py`` and its tests use a seven-character keyword name
    starting with a vendor prefix and pass a bare identifier. The whole pair must
    stay byte-identical, on one line and inside multiline source; a real env-style
    value with case or digits must still mask.
    """
    keyword = "rk_" + "sec1"
    text = (
        "def f():\n"
        "    return call(\n"
        "        " + keyword + "=" + "local_" + "x,\n"
        "    )\n"
        "    return g(" + keyword + "=" + keyword + ")\n"
    )
    masked, hits = scrub_shapes_with_hits(text)
    assert masked == text and not hits

    real_value = "AbC123" + "DEF456ghi789"
    env_line = keyword + "=" + real_value
    masked_env, hits_env = scrub_shapes_with_hits(env_line)
    assert masked_env != env_line and hits_env
    indented_env = "    " + env_line
    masked_indented, hits_indented = scrub_shapes_with_hits(indented_env)
    assert masked_indented != indented_env and hits_indented

    non_call = "if enabled:\n    " + keyword + "=" + "local_" + "x,\n"
    masked_non_call, hits_non_call = scrub_shapes_with_hits(non_call)
    assert masked_non_call != non_call and hits_non_call
