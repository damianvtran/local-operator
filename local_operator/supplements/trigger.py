"""The "real user turn" predicate and the frozen per-run provenance (memo §2.1, §2.2).

WHY THIS EXISTS. A supplement is a callout under the answer to a PERSON'S request. There is
no single origin enum for "a person asked": the session's trigger set (``_run_triggers``)
records ``user | injected | wake_prompt | monitor_prompt | internal`` (with goal-loop / judge
continuations and spooled owner chrome stamped ``harness_injected=True`` classifying as
``injected`` rather than ``user``), and is still INSUFFICIENT alone because answered asks
stay ``internal`` in ``_run_triggers`` (for quiet completion notifications) yet count as a
person speaking here, and the set carries no arrival order. The session therefore keeps two
more facts per run (``_run_typed_user`` / ``_run_last_trigger``, written by
``Session._note_run_input``) and freezes them, with the LOGICAL turn's messages, onto a
:class:`RunProvenance` when the end event is emitted. The runtime subscriber reads that
record -- the trigger set itself is reset at the next pipeline head, so by the time anything
could ask, the facts are gone.

WHY THE MESSAGES ARE SNAPSHOTS, NOT REFERENCES (memo round-1 R2). A turn that compacted and
auto-continued emits ONE end per loop run and the held end is replaced each run, so the
emitted end carries only the LAST run's messages: the file writes and tool results of the
pre-compaction half would silently vanish from the pre-filter. The session accumulates every
run's messages for the pipeline (reset at the pipeline head, NOT in ``_flush_held_end``,
which clears the generation before the ``_emit`` that freezes this record -- mirroring that
neighbouring clear freezes an empty accumulator and reproduces R2 silently). They are copied
into the small :class:`TurnItem` form HERE, at accumulation time, because compaction pruning
mutates tool-result messages IN PLACE (``compaction/pruning.py``): a held reference would see
the "[pruned]" notice instead of the result the evidence extractor needs.

LEAF ON PURPOSE: standard library only, duck-typed over the harness message classes, so the
session can import it at module scope for free.
"""

from dataclasses import dataclass, field
from typing import Any, Final, Iterable, Mapping

from local_operator.supplements.contract import SupplementSound

#: ``Session._run_last_trigger`` values. Wake / monitor deliveries use their own custom-type
#: strings (``wake_prompt`` / ``monitor_prompt``); these two name the user-role classes.
TRIGGER_TYPED: Final = "typed"
TRIGGER_INJECTED: Final = "injected"

#: Per-item text bound. The pre-filter only ever reads the head of a result (its own scan cap
#: is smaller), and the final answer is cut at the decision's own bound later, so a 50 MB tool
#: output costs the provenance 64 KiB, not 50 MB.
ITEM_TEXT_MAX_CHARS: Final = 65_536
#: The typed user text kept for the decision state (which truncates again to 1.5k).
USER_TEXT_MAX_CHARS: Final = 4_000
#: Share of :data:`USER_TEXT_MAX_CHARS` an ask answer may take when it is folded into the
#: decision's request text; the remainder goes to the session's last typed request.
ASK_ANSWER_MAX_CHARS: Final = 1_000
#: ``ask_response`` rows come in three statuses (``asks/store.py``): only ``answered`` is a
#: person choosing something. ``declined`` is a dismissal and ``late`` an answer to a question
#: the model already moved past, so neither opens an eligible turn.
_ASK_ANSWERED: Final = "answered"
_ASK_RESPONSE_TYPE: Final = "ask_response"
#: Tool-call argument keys worth keeping, with a bound each. Everything else (above all a
#: ``write`` call's ``content``, which can be the whole file) is dropped: candidates need the
#: PATH, the shell/code string and the intent, nothing else.
_KEPT_ARGS: Final = ("path", "command", "code", "i")
_ARG_MAX_CHARS: Final = 8_192
#: Pins kept per call, and characters per pin. A pin is a path, so 1 KiB is generous; the
#: count bounds a looping agent that pins a whole tree (the row bounds what is SHOWN).
_DELIVER_MAX: Final = 32
_DELIVER_MAX_CHARS: Final = 1_024


@dataclass(frozen=True)
class ToolCallItem:
    id: str
    name: str
    args: Mapping[str, str]
    #: Exact current-turn HTML, never classifier evidence or a path reread.
    prepared_html: str = ""
    #: The ``deliver`` pins of a ``bash``/``eval`` call: paths the agent asked to show under
    #: its answer (``candidates.TIER_PIN``). A separate field rather than an ``args`` entry
    #: because ``args`` is ``str -> str`` and a pin list is a list; bounded at snapshot.
    deliver: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnItem:
    """One message of the logical turn, reduced to what the pre-filter reads."""

    id: str
    role: str
    text: str = ""
    tool_calls: tuple[ToolCallItem, ...] = ()
    tool_call_id: str = ""
    tool_name: str = ""
    is_error: bool = False
    #: Bounded durable audio facts survive text reduction/compaction; no second inventory.
    artifacts: tuple[Mapping[str, Any], ...] = ()
    #: The background job a ``generate_music``/``modify_music`` result queued. Music is the
    #: one sound source whose bytes do NOT exist at turn end (the tool result is only
    #: ``{"stage": "queued", "job_id": ...}``), so the turn's highlights row records this id
    #: (``music_jobs``) and the runner merges the tracks into it when the job settles.
    job_id: str = ""


#: Tools whose result is a queued music job rather than playable audio.
MUSIC_TOOLS: Final = frozenset({"generate_music", "modify_music"})


@dataclass(frozen=True)
class RunProvenance:
    """Facts about the run that just ended, frozen when its end event was emitted."""

    typed_user: bool
    last_trigger: str | None
    user_text: str
    items: tuple[TurnItem, ...]
    job_id: str | None
    one_shot: bool
    #: True for EVERY ``run_print_mode`` host -- the plain one-shot exec run AND its
    #: ``--loop``/``--loop-goal`` runs, whose one-shot declaration is deliberately skipped
    #: (their turns are the run's work; see ``Session.declare_headless_host``). Rule 6
    #: refuses on this OR ``one_shot``, so no headless host is eligible whatever shape its
    #: continuation takes. Deliberately has NO default: the field decides a refusal, so a
    #: fail-open default would let a future freeze site omit it -- or a second producer
    #: appear -- and silently re-open this hole. ``Session._emit`` is its only producer
    #: today, and it must state the fact.
    headless: bool
    #: ``Session.turns_settled`` at freeze time. The runner waits until the counter EXCEEDS
    #: this, i.e. until THIS turn's pipeline ``finally`` has finished -- a counter and not a
    #: bare ``Event`` so a next turn that clears the event first cannot strand the waiter.
    settled_mark: int = 0
    triggers: frozenset[str] = field(default_factory=frozenset)
    #: Epoch seconds the logical turn's pipeline began (``0.0`` = unknown). Arms the
    #: pre-filter's touched-directory sweep: a file only counts as "written this turn" when its
    #: mtime is at or after this, so an unknown start must DISABLE the sweep, not widen it.
    started_at: float = 0.0


def ask_answer_is_person(message: Any) -> bool:
    """Whether this input is a PERSON's answer to an ask, i.e. a real user turn (rule 1).

    WHY. The turn that resumes after an ask is the one that does the approved work and
    writes the deliverables (a 296-comment production fix, in the incident that motivated
    this), but its only input is an ``ask_response`` ``CustomMessage``, and the session
    classes every non-wake/monitor custom type as ``internal`` -- so no typed row existed
    and the whole turn was refused as ``no-typed-user-row``. The answer IS the operator's
    input, so the turn is theirs.

    Narrow on purpose (duck-typed, never raises): the custom type is exactly
    ``ask_response``, the row is user-attributed (a harness-minted row is ``system``/
    ``agent``), and ``details.status`` is exactly ``answered``. ``ask_timeout`` is a
    harness notice nobody typed; ``declined`` and ``late`` are listed on
    :data:`_ASK_ANSWERED`.
    """
    if getattr(message, "custom_type", None) != _ASK_RESPONSE_TYPE:
        return False
    if getattr(message, "attribution", None) != "user":
        return False
    details = getattr(message, "details", None)
    return isinstance(details, Mapping) and details.get("status") == _ASK_ANSWERED


def ask_answer_text(last_typed: str, details: Mapping[str, Any] | None) -> str:
    """The decision's request text for a turn opened by an answered ask.

    The session's last real typed request (what the operator actually asked for) plus the
    answer itself, so the classifier can judge "is this the deliverable?" against a request
    rather than against a bare "Yes, with ...". Only NON-SECRET questions' answers are folded
    in: a ``secret`` question's value never reaches this text (the row's own ``text`` is
    key-substituted by the queue, but this reads the structured answers and so skips the
    secret cells outright instead of trusting that). Total bound: ``USER_TEXT_MAX_CHARS``.
    """
    pairs: list[str] = []
    if isinstance(details, Mapping):
        answers = details.get("answers")
        questions = details.get("questions")
        secret_ids = {
            str(q.get("id"))
            for q in (questions if isinstance(questions, list) else [])
            if isinstance(q, Mapping) and q.get("secret")
        }
        if isinstance(answers, Mapping):
            for key, values in answers.items():
                if str(key) in secret_ids or not isinstance(values, (list, tuple)):
                    continue
                pairs.append(f"{key}: " + ", ".join(str(v) for v in values))
    answer = _clip("; ".join(pairs), ASK_ANSWER_MAX_CHARS)
    if not answer:
        return last_typed[:USER_TEXT_MAX_CHARS]
    # ANSWER FIRST: the decision clips this text from the TAIL (``decision._bound``, 1.5k),
    # so a long original request must lose its end, never the answer that opened the turn.
    head = f"[answer to the assistant's question] {answer}"
    if not last_typed:
        return head
    head += "\n\n[original request] "
    return head + last_typed[: max(0, USER_TEXT_MAX_CHARS - len(head))]


def _clip(value: Any, limit: int) -> str:
    return value[:limit] if isinstance(value, str) else ""


def _text_head(message: Any, limit: int) -> str:
    """The first ``limit`` characters of a message's text blocks, without joining them all.

    ``Message.text`` concatenates every block, which for a 50 MB tool result allocates 50 MB
    on the event loop just to keep 64 KiB of it; walking the blocks stops at the bound.
    """
    parts: list[str] = []
    remaining = limit
    for block in getattr(message, "content", None) or ():
        text = getattr(block, "text", None)
        if not isinstance(text, str) or getattr(block, "type", "text") != "text":
            continue
        parts.append(text[:remaining])
        remaining -= len(parts[-1])
        if remaining <= 0:
            break
    return "".join(parts)


def snapshot_message(
    message: Any,
    *,
    text_budget: int = ITEM_TEXT_MAX_CHARS,
    prepared_budget: int = 0,
    successful_calls: frozenset[str] = frozenset(),
    prepared_writes: Mapping[str, str] | None = None,
    cwd: str = "",
) -> TurnItem:
    """Reduce one harness message to a :class:`TurnItem` (duck-typed, never raises)."""
    calls: list[ToolCallItem] = []
    for call in getattr(message, "tool_calls", None) or ():
        arguments = getattr(call, "arguments", None)
        kept = (
            {
                key: _clip(arguments.get(key), _ARG_MAX_CHARS)
                for key in _KEPT_ARGS
                if isinstance(arguments.get(key), str)
            }
            if isinstance(arguments, Mapping)
            else {}
        )
        pins = arguments.get("deliver") if isinstance(arguments, Mapping) else None
        deliver = (
            tuple(
                item[:_DELIVER_MAX_CHARS]
                for item in list(pins)[:_DELIVER_MAX]
                if isinstance(item, str) and item.strip()
            )
            if isinstance(pins, (list, tuple))
            else ()
        )
        prepared = ""
        if prepared_budget > 0 and str(getattr(call, "id", "")) in successful_calls:
            path = kept.get("path", "")
            if getattr(call, "name", "") == "write" and prepared_writes is not None:
                import os

                absolute = os.path.realpath(
                    os.path.abspath(os.path.join(cwd, os.path.expanduser(path)))
                )
                prepared = prepared_writes.get(absolute, "")
                if len(prepared) > text_budget:
                    prepared = ""
                if prepared:
                    prepared_budget -= 1
                    text_budget -= len(prepared)
        calls.append(
            ToolCallItem(
                id=str(getattr(call, "id", "") or ""),
                name=str(getattr(call, "name", "") or ""),
                args=kept,
                prepared_html=prepared,
                deliver=deliver,
            )
        )
    artifacts: list[Mapping[str, Any]] = []
    music_job = ""
    if getattr(message, "tool_name", "") in MUSIC_TOOLS and not getattr(message, "is_error", False):
        payload = getattr(message, "provider_payload", None)
        details = payload.get("details") if isinstance(payload, Mapping) else None
        raw_job = details.get("job_id") if isinstance(details, Mapping) else None
        music_job = _clip(raw_job, 64) if isinstance(raw_job, str) else ""
    if getattr(message, "tool_name", "") in {"generate_voiceover", "generate_sound_effect"}:
        import math

        from local_operator.supplements.contract import is_digest

        payload = getattr(message, "provider_payload", None)
        details = payload.get("details") if isinstance(payload, Mapping) else None
        raw = details.get("artifacts") if isinstance(details, Mapping) else None
        for item in raw if isinstance(raw, (list, tuple)) else ():
            if not isinstance(item, Mapping) or item.get("kind") != "audio":
                continue
            if not is_digest(item.get("digest")):
                continue
            duration = item.get("duration_s")
            duration = (
                float(duration)
                if isinstance(duration, (int, float))
                and not isinstance(duration, bool)
                and math.isfinite(duration)
                and duration >= 0
                else 0.0
            )
            artifacts.append(
                {
                    "kind": "audio",
                    "digest": item["digest"],
                    "content_type": _clip(item.get("content_type"), 128),
                    "name": _clip(item.get("name"), 2048),
                    "duration_s": duration,
                }
            )
    text = _text_head(message, min(ITEM_TEXT_MAX_CHARS, max(0, text_budget)))
    if (
        getattr(message, "role", "") == "assistant"
        and getattr(message, "_inline_ui_source_version", None) == 1
    ):
        # File selection can consult answer prose, not model-only UI source.
        # Strip before retaining the bounded supplement snapshot so a widget's
        # data or incidental file-like labels cannot enter its ranking prompt.
        from local_operator.session.inline_ui_text import project_inline_ui

        text = project_inline_ui(text, streaming=False, source_version=1, capabilities=frozenset())[
            "text"
        ]
    return TurnItem(
        id=str(getattr(message, "id", "") or ""),
        role=str(getattr(message, "role", "") or ""),
        text=text,
        tool_calls=tuple(calls),
        tool_call_id=str(getattr(message, "tool_call_id", "") or ""),
        tool_name=str(getattr(message, "tool_name", "") or ""),
        is_error=bool(getattr(message, "is_error", False)),
        artifacts=tuple(artifacts),
        job_id=music_job,
    )


def turn_music_jobs(items: Iterable[TurnItem]) -> list[str]:
    """The music job ids this turn queued, in call order, deduplicated (continuations)."""
    jobs: list[str] = []
    for item in items:
        if item.role == "tool" and item.tool_name in MUSIC_TOOLS and item.job_id:
            if item.job_id not in jobs:
                jobs.append(item.job_id)
    return jobs


def music_sounds(receipt: Mapping[str, Any]) -> list[SupplementSound]:
    """The playable tracks of a SETTLED music job's receipt, as highlight ``sounds[]``.

    ``receipt`` is the runner's ``music_receipt`` (``music/jobs.py``): ``artifacts[]``
    holds one ``artifact_details`` entry per track whose bytes reached the
    AttachmentStore. That list is the whole filter: a failed or zero-artifact track never
    gets an entry, while a track that finished before a cancellation does (it was charged
    and it plays), so neither needs a status check here. Same shape as a generated
    voiceover entry plus ``origin: "music"``, which surfaces ignore (they special-case only
    ``"file"``) and the runner uses to carry merged tracks across later rewrites of the row.
    """
    import math

    from local_operator.supplements.contract import is_digest

    sounds: list[SupplementSound] = []
    seen: set[str] = set()
    raw = receipt.get("artifacts")
    for item in raw if isinstance(raw, (list, tuple)) else ():
        if not isinstance(item, Mapping) or item.get("kind") != "audio":
            continue
        digest = item.get("digest")
        if not is_digest(digest) or digest in seen:
            continue
        seen.add(str(digest))
        duration = item.get("duration_s")
        duration = (
            float(duration)
            if isinstance(duration, (int, float))
            and not isinstance(duration, bool)
            and math.isfinite(duration)
            and duration >= 0
            else 0.0
        )
        sounds.append(
            SupplementSound(
                attachment=str(digest),
                mime=_clip(item.get("content_type"), 128) or "audio/mpeg",
                title=_clip(item.get("name"), 2048) or "Generated music",
                duration_s=duration,
                origin="music",
            )
        )
    return sounds


def turn_sounds(items: Iterable[TurnItem]) -> list["SupplementSound"]:
    """Reuse current-turn result artifacts: generated audio has no filesystem candidate.

    EVERY audio artifact of the turn, in generation order. Deduplicate continuation
    snapshots by digest: a continuation re-reports the same tool result, and identical
    bytes are one sound, so coalescing by digest is dedupe -- not a cap. There is no
    count bound here; the row writer owns the single pathological bound (``SOUNDS_MAX``)
    and discloses it. Never inspect answer text or walk an unrelated attachment inventory.
    """
    sounds: list[SupplementSound] = []
    seen: set[str] = set()
    for item in items:
        if item.role != "tool" or item.tool_name not in {
            "generate_voiceover",
            "generate_sound_effect",
        }:
            continue
        for artifact in item.artifacts:
            digest = str(artifact["digest"])
            if digest in seen:
                continue
            seen.add(digest)
            sounds.append(
                SupplementSound(
                    attachment=digest,
                    mime=str(artifact["content_type"]),
                    title=str(artifact["name"] or "Generated audio"),
                    duration_s=float(artifact["duration_s"]),
                )
            )
    return sounds


#: Total text kept across one logical turn's snapshots (all items, all loop runs). Past it,
#: further items keep their ids and tool calls but no text -- a runaway loop cannot make the
#: accumulator unbounded, and the file evidence (tool-call args) survives regardless.
TURN_TEXT_BUDGET: Final = 2_000_000


def snapshot_messages(
    messages: Iterable[Any],
    *,
    text_budget: int = TURN_TEXT_BUDGET,
    max_prepared: int = 3,
    prepared_writes: Mapping[str, str] | None = None,
    cwd: str = "",
) -> list[TurnItem]:
    """Snapshot a run's messages, spending at most ``text_budget`` characters of text.

    Returns the items; the caller subtracts :func:`items_text_size` to carry the remainder
    into the next run of the same logical turn.
    """
    messages = list(messages)
    successful = frozenset(
        str(getattr(message, "tool_call_id", ""))
        for message in messages
        if getattr(message, "role", "") == "tool" and not getattr(message, "is_error", False)
    )
    items: list[TurnItem] = []
    for message in messages:
        item = snapshot_message(
            message,
            text_budget=text_budget,
            prepared_budget=max_prepared,
            successful_calls=successful,
            prepared_writes=prepared_writes,
            cwd=cwd,
        )
        max_prepared -= sum(bool(call.prepared_html) for call in item.tool_calls)
        text_budget -= items_text_size([item])
        items.append(item)
    return items


def items_text_size(items: Iterable[TurnItem]) -> int:
    return sum(
        len(item.text) + sum(len(call.prepared_html) for call in item.tool_calls) for item in items
    )


def refusal(
    provenance: RunProvenance | None,
    *,
    error: bool,
    aborted: bool,
    cut_off_cause: str,
    goal_loop_running: bool,
) -> str:
    """Why this run is NOT a real user turn, or ``""`` when it is (memo §2.2 rules 1-6).

    A reason string and not a bool so the refusal is observable: tests pin each rule by name
    (a guard proven only by the all-clear path could be deleted unnoticed), and the DEBUG
    counter line says which rule absorbed a turn. First failing rule wins.
    """
    if provenance is None:
        return "no-provenance"
    # 6. A headless print host (``run_print_mode``): its --json arm dumps EVERY event, so
    # this rule is load-bearing there, not belt-and-braces. ``headless`` covers the runs
    # ``one_shot`` cannot: ``--loop``/``--loop-goal``, whose one-shot declaration is
    # skipped so the departure latches never arm between a run's own turns.
    if provenance.one_shot or provenance.headless:
        return "one-shot-host"
    # 3. A subagent session.
    if provenance.job_id is not None:
        return "subagent"
    # 4. The run completed cleanly.
    if error or aborted or cut_off_cause:
        return "unclean-end"
    # 1. A typed user row exists in this run.
    if not provenance.typed_user:
        return "no-typed-user-row"
    # 2. ...and it is the LAST non-internal trigger: a courtesy wake folded in after the
    # user's message makes the final response mostly an answer to the wake.
    if provenance.last_trigger != TRIGGER_TYPED:
        return "user-not-last-trigger"
    # 5. No goal loop is running (covers ``/loop`` turns typed as the loop seed).
    if goal_loop_running:
        return "goal-loop"
    return ""


def final_answer(items: Iterable[TurnItem], *, persisted: Any) -> TurnItem | None:
    """The logical turn's final assistant message: last assistant item with text whose id is
    durable (``persisted(id)``), which is also the attention anchor rule (memo §2.4).

    Walks backwards because the final answer is last; an assistant message the transcript
    does not hold (aborted tail, never persisted) cannot be an anchor a surface can find.
    """
    for item in reversed(tuple(items)):
        if item.role == "assistant" and item.text.strip() and persisted(item.id):
            return item
    return None
