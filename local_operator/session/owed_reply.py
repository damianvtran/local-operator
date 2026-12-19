"""The reply a thread owes the operator, and the deterministic test for paying it.

THE FAILURE THIS EXISTS FOR (Dec 15-18, both Opus and Fable): the operator
writes to a thread mid-work, the model runs tools (``wait``, ``hub``, ``jobs``,
monitors), writes progress notes or housekeeping lines ("idle until the job
settles", "records current"), and ends the turn without ever answering her --
sometimes with "Sorry, my last reply to you was buried in tool work". Roughly
one message in 16-18 went unanswered. A prompt asking the model to reply is
the instruction it already ignored, so the harness enforces it instead: the
session records the debt when a person's message enters the run
(``Session._note_run_input``), refuses blocking tools until a reply is written,
and forces one more model step at the yield boundary if the turn would end
without one.

WHY A REGEX AND NOT A JUDGE. The check runs at every yield boundary and before
every blocking tool, so it has to be free and it has to be deterministic: the
same transcript must always reach the same verdict, or a test cannot pin it and
an operator cannot reason about why a step was forced. The bookkeeping patterns
below are the shapes measured in the unanswered threads; anything else the
model writes counts as an answer. Erring that way is deliberate -- a false
"answered" costs one unanswered message (today's behaviour), a false "not
answered" costs a forced step on every turn.

Stdlib only: imported by ``session.session`` at turn time and by tests.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

#: The transcript custom entry that carries an open debt across a runtime that
#: died before the model answered (§6): a respawned runtime rebuilds the record
#: from it so the next successful turn still quotes her message. Host
#: bookkeeping -- ``Transcript.append_custom`` entries never enter LLM context.
OWED_REPLY_MARKER_TYPE = "owed_reply"

#: Forced steps per pending message before the session gives up on it. Two
#: re-asks after the model's own ending: the measured failures were a single
#: bookkeeping ending, so a model that ignores two explicit notices will not be
#: moved by a third, and each forced step is a full-context request.
MAX_OWED_REPLY_RECOVERIES = 2

#: Forced steps per run, across every pending message: a steady stream of
#: steers must not turn one run into an unbounded sequence of re-asks.
MAX_OWED_REPLY_FORCED_STEPS_PER_RUN = 3

#: Narration attached to tool calls pays the debt only when this much
#: non-bookkeeping text remains. A one-line "checking the job" before a tool
#: call is progress narration, not an answer; a real status carried in the
#: same message as its tools is a paragraph.
OWED_REPLY_NARRATION_MIN_CHARS = 240

#: Foreground ``bash`` sleeps longer than this block while a reply is owed.
#: Lower than ``sleep_guard.LONG_SLEEP_THRESHOLD_SECONDS`` because the question
#: here is not "is this wasteful" but "is she waiting while this runs".
OWED_REPLY_SLEEP_SECONDS = 10.0

#: Foreground ``bash``/``eval`` calls whose timeout exceeds this block while a
#: reply is owed. 120 s is both tools' default timeout, so an ordinary call
#: (which names no timeout) is never refused.
OWED_REPLY_FOREGROUND_TIMEOUT_S = 120.0

#: Longest operator text carried in the record (and quoted back).
OWED_TEXT_MAX_CHARS = 600

#: Pending messages quoted in one recovery prompt, newest last.
OWED_PROMPT_MAX_MESSAGES = 3

#: Status and bookkeeping lines that do NOT answer her. Applied per sentence,
#: case-insensitive. Every arm is narrowed to the shape measured in the
#: unanswered threads, because a short real answer caught here costs two
#: forced steps and a false "did not answer" incident:
#:
#: * waiting/idle needs ``until`` -- "Idle until the job settles" is
#:   housekeeping, "Still waiting for CI on PR 5474" is a status she asked
#:   for -- and never carries her decision ("standing by until your go" asks
#:   for the go her prod-change rule requires).
#: * records/report arms are anchored to the whole short sentence (or its
#:   first clause), like "No changes.": "Records current." is bookkeeping,
#:   "The records are now updated for all 12 PEPs." reports work.
#:
#: Left as an ANSWER on purpose: "The watch is still running (ends ~3 PM);
#: I'll bring the DONE and numbers here when it lands." It states what runs and
#: when it ends, which answers a status question; only "will report when" with
#: nothing else in the sentence is a promise without content.
OWED_REPLY_BOOKKEEPING = re.compile(
    r"\b(idle|standing by|waiting)\b(?!.{0,30}\byour (go|call|approval|decision|ok)\b)"
    r".{0,20}\buntil\b"
    r"|^records? (are |is )?(now )?(current|up to date|updated)(\.|;|:|,|$)"
    r"|\bwill (report|reply|update|follow up|ping)\b.{0,20}\b(when|once|after|back)\b"
    r"|^(the )?report(ed)? (was |is )?(delivered|sent|posted)\.?$"
    r"|\b(buried|lost) in (the )?tool\b"
    r"|\bnothing (further|more) is needed\b"
    r"|\b(all|every) .{0,30}\b(hold|remain)s? as verified\b"
    r"|^(no (new )?(change|update)s?|nothing new)\.?$",
    re.IGNORECASE,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\u2026])\s+|\n+")
_WORD = re.compile(r"\w")


@dataclass(slots=True)
class OwedMessage:
    """One operator message this thread has not answered yet."""

    message_id: str
    text: str
    received_at: float
    recoveries: int = 0

    def to_details(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "text": self.text,
            "received_at": self.received_at,
            "recoveries": self.recoveries,
        }

    @classmethod
    def from_details(cls, raw: object) -> "OwedMessage | None":
        if not isinstance(raw, Mapping):
            return None
        message_id = raw.get("message_id")
        text = raw.get("text")
        received_at = raw.get("received_at")
        if not isinstance(message_id, str) or not isinstance(text, str):
            return None
        if isinstance(received_at, bool) or not isinstance(received_at, (int, float)):
            return None
        recoveries = raw.get("recoveries", 0)
        if isinstance(recoveries, bool) or not isinstance(recoveries, int):
            recoveries = 0
        return cls(message_id, text[:OWED_TEXT_MAX_CHARS], float(received_at), recoveries)


def owed_message(message_id: str, text: str, *, now: float | None = None) -> OwedMessage:
    return OwedMessage(
        message_id=message_id,
        text=text[:OWED_TEXT_MAX_CHARS],
        received_at=time.time() if now is None else now,
    )


def substantive_sentences(text: str) -> list[str]:
    """The sentences of ``text`` that are not bookkeeping and carry a word."""
    kept: list[str] = []
    for raw in _SENTENCE_SPLIT.split(text or ""):
        sentence = raw.strip()
        if not sentence or not _WORD.search(sentence):
            continue
        if OWED_REPLY_BOOKKEEPING.search(sentence):
            continue
        kept.append(sentence)
    return kept


def answers_operator(text: str, *, has_tool_calls: bool) -> bool:
    """Whether one assistant message pays the debt.

    A FINAL message (no tool calls) pays it with any non-bookkeeping sentence:
    "Yes." answers a yes/no question, and a word-count floor would force a step
    on every short, correct answer. Narration riding tool calls pays it only at
    :data:`OWED_REPLY_NARRATION_MIN_CHARS` of non-bookkeeping text.
    """
    kept = substantive_sentences(text)
    if not kept:
        return False
    if not has_tool_calls:
        return True
    return len(" ".join(kept)) >= OWED_REPLY_NARRATION_MIN_CHARS


def _number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def blocking_call(name: str, arguments: Mapping[str, Any] | None) -> bool:
    """Whether a tool call would hold the turn while she waits.

    ``wait`` and ``hub op=ask`` block by definition. ``bash`` blocks on a
    top-level foreground sleep over :data:`OWED_REPLY_SLEEP_SECONDS` (judged by
    ``sleep_guard``, the one shell-sleep parser) and ``bash``/``eval`` on a
    foreground timeout over :data:`OWED_REPLY_FOREGROUND_TIMEOUT_S`. Everything
    else -- ``jobs``, ``hub`` peek/list/send/steer, reads, short shell -- is how
    the model gathers what it needs to answer, so it stays allowed.
    """
    args: Mapping[str, Any] = arguments if isinstance(arguments, Mapping) else {}
    if name == "wait":
        return True
    if name == "hub":
        return str(args.get("op") or "").strip().lower() == "ask"
    if name not in ("bash", "eval"):
        return False
    if _truthy(args.get("background")):
        return False
    timeout = _number(args.get("timeout"))
    if timeout is not None and timeout > OWED_REPLY_FOREGROUND_TIMEOUT_S:
        return True
    if name == "bash":
        command = args.get("command")
        if isinstance(command, str) and command:
            from local_operator.tools import sleep_guard

            return sleep_guard.foreground_sleep_seconds(command) > OWED_REPLY_SLEEP_SECONDS
    return False


def _clock(received_at: float) -> str:
    return time.strftime("%H:%M", time.gmtime(received_at)) + "Z"


def refusal_text(owed: OwedMessage) -> str:
    """The tool refusal: names her message so the model cannot lose it."""
    quoted = owed.text[:200]
    return (
        f'Refused: the operator is waiting for a reply to "{quoted}" '
        f"({_clock(owed.received_at)}). Write that reply as text first; "
        "non-blocking tools (jobs, hub peek, short bash) are allowed to gather "
        "what you need."
    )


def recovery_prompt(pending: Iterable[OwedMessage]) -> str:
    """``chrome_prompts.OWED_REPLY_RECOVERY_PROMPT`` filled with her messages."""
    from local_operator.harness.chrome_prompts import OWED_REPLY_RECOVERY_PROMPT

    rows = sorted(pending, key=lambda item: item.received_at)[-OWED_PROMPT_MAX_MESSAGES:]
    quoted = "\n".join(
        f'<owed-operator-message received="{_clock(item.received_at)}">'
        f"{item.text[:OWED_TEXT_MAX_CHARS]}</owed-operator-message>"
        for item in rows
    )
    return OWED_REPLY_RECOVERY_PROMPT.format(messages=quoted)


def unanswered_notice(pending: Iterable[OwedMessage]) -> str:
    """The incident text when the forced steps are spent."""
    rows = sorted(pending, key=lambda item: item.received_at)
    head = rows[-1].text[:200] if rows else ""
    return (
        "[session incident] turn ended without answering the operator's message"
        + (f': "{head}"' if head else "")
        + ". The model was asked to reply and did not; read the thread and ask again."
    )


__all__ = [
    "MAX_OWED_REPLY_FORCED_STEPS_PER_RUN",
    "MAX_OWED_REPLY_RECOVERIES",
    "OWED_REPLY_BOOKKEEPING",
    "OWED_REPLY_MARKER_TYPE",
    "OWED_REPLY_NARRATION_MIN_CHARS",
    "OwedMessage",
    "answers_operator",
    "blocking_call",
    "owed_message",
    "recovery_prompt",
    "refusal_text",
    "substantive_sentences",
    "unanswered_notice",
]
