"""Async background job manager.

Async job manager (jobs + the registrant-scoped delivery sink; the adaptive poll
ladder and delivery-retry backoff live host-side in this rewrite).

Semantics worth preserving exactly:

- **Queued jobs hold no execution slot.** ``at_capacity`` and ``register``
  both count only ``status == running and not queued`` jobs, so a large
  parked batch cannot starve registration.
- **Owned completions route exclusively through the registrant's registered
  sink.** If the registrant has no live sink the delivery is DEAD-LETTERED
  (dropped with a warning; the row keeps ``result_text`` until retention
  eviction) — it is never routed to the generic fallback, because that would
  leak one agent's result into another agent's session. Only genuinely
  unowned jobs use the fallback.
- ``cancel(job_id, registrant_id)`` treats a registrant mismatch as
  not-found, so a subagent teardown cannot cancel its parent's jobs.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from local_operator.harness.types import AbortSignal, Usage

logger = logging.getLogger(__name__)

DEFAULT_MAX_RUNNING_JOBS = 15
DEFAULT_RETENTION_MS = 5 * 60_000

#: How long a failed child keeps PRIORITY placement in roster previews after it
#: settles. Separate from :data:`DEFAULT_RETENTION_MS` (the ledger's sweep timer)
#: and :func:`roster_expired` (roster membership): a failure stays in the roster
#: with its child page and resume identity intact, but once 15 minutes have
#: elapsed since it settled it stops holding a preview slot ahead of live or
#: resumable work. Mirrored on desktop as ``SUBAGENT_FAILURE_ATTENTION_S`` in
#: ``local-operator-ui`` ``run-detail-model.ts``.
SUBAGENT_FAILURE_ATTENTION_S = 15 * 60


#: Terminal statuses that leave the USER with something still to do. They are
#: the reason :func:`roster_expired` exists as a separate question from
#: :func:`retention_expired`: retention's clock measures how long ago a job
#: stopped, which cannot express whether anyone still needs the row.
#:
#: * ``failed`` — a failure asks for action, and its child page (the
#:   trajectory that says WHY) is reachable only from a roster row. A recent
#:   failure ranks above paused/quiet rows in priority views (see
#:   :func:`failure_in_attention_window`), an aged failure stays reachable in
#:   the roster and expanded/finished views, and ``note_child_failed`` re-opens
#:   a panel the user deliberately hid for a single failure. Expiring a failure
#:   on the quiet-success timer inverted this (design round 1, D1).
#: * ``interrupted`` — a run cut off mid-flight, which is resumable and
#:   therefore unfinished. In practice these rows also carry ``restored`` (the
#:   only producer is :meth:`AsyncJobManager.restore`) and are exempt twice
#:   over; naming it here keeps the RULE complete rather than relying on that
#:   coincidence holding.
#:
#: ``cancelled`` is deliberately NOT here, and the omission is load-bearing:
#: cancelling is the user saying "I am not coming back for this". Comms leans
#: on exactly that reading — ``SubagentComms.cancel`` on a PAUSED child clears
#: ``record.paused`` to record abandonment — so a cancelled row that never
#: expired would make that clearing meaningless. ``completed`` is the base
#: case the window was designed around.
UNRESOLVED_TERMINAL_STATUSES = frozenset({"failed", "interrupted"})


def retention_expired(
    job: Any,
    retention_ms: float,
    *,
    now: float | None = None,
    settled_at: float | None = None,
) -> bool:
    """Has this row outlived its retention window? — the LEDGER's question.

    Strictly "has the clock run out", which is what bounds a long session's
    memory: :meth:`AsyncJobManager._sweep_due` evicts on exactly this answer.
    It deliberately does NOT ask whether anyone still wants to see the row —
    that is :func:`roster_expired`, and keeping the two apart is what lets the
    ledger release execution evidence on schedule while the dock goes on
    showing a failure the user has not looked at yet.

    Three exemptions, and each is load-bearing:

    * a row with no ``settled_at`` has not settled, so retention has not
      started;
    * a ``running`` row is never expired, whatever its stamps say — retention
      reclaims finished work and must never remove live work;
    * a ``restored`` row is exempt permanently. Rehydrated rows carry the
      PREVIOUS session's settle stamp, which is almost always already past the
      window, so treating them normally would evict every resumed child on the
      first pass — the exact rows resume exists to keep visible.

    Accepts any row-shaped object via ``getattr`` rather than requiring an
    ``AsyncJob``, because the dock resolves rows through the comms graph and a
    reduced host may hand it something else entirely.

    ``settled_at`` overrides the row's own stamp. The exemptions above still
    decide first, so an override can never expire a row the rules protect; it
    exists so a READER may age a row against an adjusted instant (the dock
    buckets stamps so a batch leaves together) without reimplementing any of
    this. The ledger never passes it, and sweeps on the true stamp.
    """
    if bool(getattr(job, "restored", False)):
        return False
    if str(getattr(job, "status", "") or "") == "running":
        return False
    stamp = getattr(job, "settled_at", None) if settled_at is None else settled_at
    if stamp is None:
        return False
    reference = time.time() if now is None else now
    return float(stamp) < reference - retention_ms / 1000.0


def roster_expired(
    job: Any,
    retention_ms: float,
    *,
    paused: bool = False,
    now: float | None = None,
    settled_at: float | None = None,
) -> bool:
    """May a ROSTER READER stop showing this row? — the dock's question.

    THE RULE, stated once so the next reader knows what the window means:
    **retention is a timer on quiet resolutions, not on unfinished business.**
    A row the user must still act on or come back to — a failure to review, a
    child they paused precisely to return to — does not age out on the same
    clock as a success nobody needs to look at again. Everything else expires
    when :func:`retention_expired` says the clock has run out.

    Two exemptions on top of the ledger's, and they are one mistake, not two:
    before this, visibility was decided from ``status`` + ``settled_at`` alone,
    and neither field can express intent.

    * :data:`UNRESOLVED_TERMINAL_STATUSES` (see it for why ``cancelled`` is
      excluded) — the row is the only entry to the child's page, so dropping
      it drops the trajectory that explains the failure.
    * ``paused`` — passed in rather than read off the row, because
      ``AsyncJob`` has no such field and cannot get one honestly.
      ``SubagentComms.pause`` is MECHANICALLY A CANCEL (its own docstring says
      so): it stamps ``status == "cancelled"`` and records the intent on
      ``_ChildRecord.paused``, which the comms record owns and mutates in
      three places (pause sets it, cancel and resume clear it). Copying that
      onto the job row would create a second, independently-mutable source of
      truth for one fact — the drift this PR exists to remove — so the reader
      consults the owning record instead. The caller already holds the comms node, so
      this costs nothing to supply.

    The asymmetry with the ledger is deliberate and cheap: the manager may
    still sweep an exempt row out of ``_jobs`` (bounded memory is its job),
    and the dock keeps rendering it through ``_ChildRecord.job_ref``, the same
    surviving reference the whole two-layer fix rests on. So an unbounded pile
    of failures cannot grow the ledger, and what the panel DRAWS is bounded by
    its own density controls (``_priority_slice``, ``+N more``, ``ctrl+g``),
    which rank recent failures ahead of quiet rows and let aged failures yield
    priority slots (see :func:`failure_in_attention_window`) without dropping
    them from the roster.
    """
    if paused:
        return False
    if str(getattr(job, "status", "") or "") in UNRESOLVED_TERMINAL_STATUSES:
        return False
    return retention_expired(job, retention_ms, now=now, settled_at=settled_at)


def failure_in_attention_window(
    settled_at: float | None,
    *,
    now: float | None = None,
) -> bool:
    """Is a failed child's settle still inside its priority attention window?

    Shared by the TUI collapsed preview slice and the mobile daemon's subagent
    wire sort (and mirrored by ``SUBAGENT_FAILURE_ATTENTION_S`` and its window
    predicate in ``local-operator-ui`` ``run-detail-model.ts``). This answers a
    PROMINENCE question only — callers keep aged-out failures reachable in the
    roster / expanded views rather than removing them.

    * Missing, ``None``, non-numeric or ``<= 0`` ``settled_at`` -> ``True``.
      Hosts and test doubles that omit the settle clock treat a failure as fresh
      rather than silently burying the row asking for attention.
    * Otherwise recent iff
      ``(time.time() if now is None else now) - settled_at <= SUBAGENT_FAILURE_ATTENTION_S``
      — INCLUSIVE at exactly 900s, aged out above 900s. ``now`` is a parameter so
      a sort or slice can evaluate the clock ONCE per pass and never straddle
      the boundary between two rows.
    * Clock skew: a stamp in the future relative to ``now`` yields a negative
      age and is therefore recent (``age <= 900``), never aged out early by a
      clock running slightly fast on the settling host.
    """
    if settled_at is None:
        return True
    try:
        stamp = float(settled_at)
    except (TypeError, ValueError):
        return True
    if stamp <= 0:
        return True
    reference = time.time() if now is None else now
    return reference - stamp <= SUBAGENT_FAILURE_ATTENTION_S


#: Cap on a job's retained live-output tail (``AsyncJob.output_tail``). Sized
#: to hold a meaningful working window of a chatty job (a terraform plan, a
#: training loop's recent epochs) while staying far below the per-call result
#: budget, so even a full drain of the tail cannot dominate a peek's cost.
#: Bytes past this drop from the FRONT; ``output_seq`` still counts them, which
#: is what lets a peek report the loss instead of hiding it.
OUTPUT_TAIL_CHARS = 64_000

#: Key of the monotonic per-job sequence number stamped onto every retained
#: trajectory dict as the writer appends it (``subagent._make_relay``).
#:
#: WHY a stamp rather than a reader using the list index: the trajectory evicts
#: from the FRONT past ``subagent.TRAJECTORY_CAP``, so a surviving event's
#: offset decreases by one on every later append. A reader that identifies an
#: event by its position therefore sees the SAME event under a new identity
#: after each eviction. The subagent page accumulates rows by key and never
#: removes (``tui/widgets/subagent_view``), so one error notice re-keyed that
#: way mounted an ADDITIONAL identical row on every refresh — the defect this
#: stamp exists to make unrepresentable.
#:
#: Same discipline as ``output_seq`` above, for the same reason: it counts
#: events RELAYED, not events retained, so it keeps rising past the cap and is
#: never reused within a job. It is NOT an index into the retained list and
#: must not be treated as one.
#:
#: ``AgentEvent`` is ``extra='allow'``, so the stamp survives the round trip
#: through ``model_dump``/``model_validate`` and through the frontend-state
#: wire projection (``JobState.trajectory``, also ``extra='allow'``) without
#: any model declaring the field. Readers must still tolerate its ABSENCE: a
#: trajectory from an older release, a restored roster row, or a hand-built
#: test fixture carries no stamp, so every consumer needs a stable fallback.
TRAJECTORY_SEQ_KEY = "_lo_seq"

#: ``result_text`` stamped by :meth:`AsyncJobManager.cancel` on a job whose
#: runner was never entered, so the one fact the cancellation destroys — that
#: the job never ran — survives on the row every settled surface already reads.
#: Named rather than inlined because two renderers match on it: the panel row
#: prints it as the outcome, and the full-page view's title spends it instead of
#: the bare word ``cancelled`` beside a duration that was spent waiting.
CANCELLED_BEFORE_START = "cancelled before it started"

#: ``interrupted`` is a RESTORE-only status: it names a ``task`` row that was
#: ``running`` when the process exited, rehydrated from the persisted roster on
#: the next resume. It never arises from a live transition — a job the manager
#: itself settles becomes completed/failed/cancelled — so every LIVE reader
#: (capacity math, retention sweep, delivery) treats it as terminal. It exists
#: only so a resumed session can SHOW the child that was cut off mid-run and,
#: when its transcript survived on disk, offer to resume it (see
#: ``SubagentComms.roster``/``resume``), instead of the row vanishing with the
#: process.
JobStatus = Literal["running", "completed", "failed", "cancelled", "interrupted"]
#: ``video`` is the detached artifact-generation job (media wave-2, the video
#: phase): a long provider-side generation registered by ``generate_video``.
#: It rides the same manager — residency (a running row pins the runtime),
#: ``peek``, ``cancel``, settle and delivery — but keeps NO roster sidecar:
#: its durable state is the ``video_job_v1`` transcript record (see
#: ``local_operator.video.records``), so the ``persist_roster=type=="task"``
#: sites deliberately do not cover it and ``restore`` never rehydrates it.
JobType = Literal["bash", "task", "video", "music"]

# run(job_id, signal, report_progress) -> awaitable text result
JobRunFn = Callable[
    [str, AbortSignal, "Callable[[str | Mapping[str, Any]], None]"], Awaitable[str | None]
]
DeliverySink = Callable[[str, str, "AsyncJob | None"], Awaitable[None] | None]

#: Custom-message type used by a session to deliver a settled job's result
#: back into the conversation as a re-entering message (rendered as a user
#: message). Lives here because the job manager owns the lifecycle.
JOB_RESULT_MESSAGE_TYPE = "job_result"
#: Wire outcomes for a settled result, not the full roster lifecycle. A paused
#: child used cancellation as transport; an interrupted child is restore-only.
JOB_RESULT_STATUSES = ("completed", "failed", "cancelled", "paused")
#: A runner's progress report. A plain string is the common case and lands in
#: ``latest_details["progress"]``; a MAPPING merges structured fields into
#: ``latest_details`` alongside it, which is how a runner records something a
#: renderer or compaction wants by key (e.g. bash's memory-kill peak and ceiling)
#: without smuggling it into the human-readable text.
ProgressFn = Callable[["str | Mapping[str, Any]"], None]


def _usage_components(
    usage: Usage | None, model_label: str | None, *, detach: bool = True
) -> list[Usage]:
    """Detach priceable calls from one direct usage aggregate.

    ``detach=False`` is for readers that only PRICE the result (a row's figure on
    the 1 Hz repaint): it stamps identity with a shallow copy instead of a deep
    one, because a long-running child's ``cost_components`` holds one entry per
    model call and a deep copy of all of them per row per tick is cost the
    pricing never needed. The ledger keeps the deep default.
    """
    if usage is None:
        return []
    provider, _, model_id = (model_label or "").partition("/")
    source = usage.cost_components or [usage]
    components: list[Usage] = []
    for item in source:
        # ``update=`` rather than assigning after the copy: a FOLLOWER's row
        # carries a frozen usage (``frontend_state._FrozenUsage``) and the row
        # pricing below reads those too, where a post-copy assignment raises.
        components.append(
            item.model_copy(
                update={
                    "cost_components": [],
                    "provider": item.provider or provider or None,
                    "model_id": item.model_id or model_id or None,
                },
                deep=detach,
            )
        )
    return components


def job_subtree_components(
    job: Any,
    *,
    seen: set[int] | None = None,
    detach: bool = True,
    live: bool = True,
    problems: list[str] | None = None,
) -> list[Usage]:
    """Every priceable component one task row is responsible for, unmerged.

    THE ONE PLACE a row's subtree is defined. The manager's own ledger
    (:meth:`AsyncJobManager._collect_accounting_components`) and every surface
    that prices a ROW (the TUI panel and harvest, the frontend-state job rows,
    via ``model.costs.subtree_components``) read it, so a row and the footer total
    cannot disagree about what a subtree contains. Before this the rows priced
    ``usage`` plus ``descendant_usage`` only, and ``descendant_usage`` is filled
    when a child manager is DETACHED at completion: a running parent whose scouts
    were still spending showed its own few cents while the footer, which reads the
    live manager, showed the scouts' dollars.

    Three sources, each counted once:

    * the row's own calls, stamped with the row's serving identity so a Sonnet
      child under a Radient parent is priced at Sonnet rates;
    * ``descendant_usage`` — settled descendants, copied in at detach;
    * the LIVE child manager while one is attached (``detach_child_manager``
      clears it in the same step that fills ``descendant_usage``, so a finished
      child is never in both).

    Duck-typed because the TUI also runs against embedder hosts and replayed
    ledgers whose rows are not ``AsyncJob``, and a follower's rows are frozen
    ``JobState`` objects with no live manager: an unreadable row contributes
    nothing rather than raising. No I/O and nothing that waits, so it is safe on
    the Textual loop. It is NOT safe on another thread when ``live`` is true: the
    attached manager's accounting cache is written without a lock and is the same
    cache the footer total reads, so a worker thread racing the loop could
    publish a stale snapshot as fresh. Gather on the loop, price anywhere.

    ``seen`` is the cycle guard the manager recursion threads through; ``None``
    (a surface asking about one row) reads a nested manager through its cached
    :meth:`~AsyncJobManager.accounting_components`, so an unchanged child tree is
    not rewalked every second. ``detach=False`` skips the deep copies for a reader
    that only prices the result. A failure inside the LIVE read propagates by
    design: swallowing it here would turn an unreadable branch into a silently
    low figure, so the caller decides how to mark it (``live=False`` retries
    without the branch).

    ``problems`` collects what could NOT be read from the row itself (a malformed
    descendant, an unreadable ``usage``). Each readable part still contributes —
    one bad descendant must not erase the row's own spend — and a caller that
    passes the list marks the figure a lower bound when it comes back non-empty.
    """
    components: list[Usage] = []
    try:
        usage = getattr(job, "usage", None)
        if isinstance(usage, dict):
            usage = Usage.model_validate(usage)
        components = _usage_components(
            usage if isinstance(usage, Usage) else None,
            getattr(job, "model_label", None),
            detach=detach,
        )
    except Exception:  # noqa: BLE001 — an unreadable row is not a render error
        if problems is not None:
            problems.append("usage")
    try:
        descendants = getattr(job, "descendant_usage", None)
        if isinstance(descendants, Sequence) and not isinstance(descendants, (str, bytes)):
            for item in descendants:
                try:
                    if isinstance(item, Usage):
                        components.append(item)
                    elif isinstance(item, dict):
                        components.append(Usage.model_validate(item))
                    else:
                        raise TypeError(type(item).__name__)
                except Exception:  # noqa: BLE001 — skip the one bad component, keep the rest
                    if problems is not None:
                        problems.append("descendant_usage")
    except Exception:  # noqa: BLE001
        if problems is not None:
            problems.append("descendant_usage")
    try:
        nested = getattr(job, "child_jobs", None) if live else None
    except Exception:  # noqa: BLE001
        nested = None
        if problems is not None:
            problems.append("child_jobs")
    if nested is not None:
        components.extend(_nested_components(nested, seen, detach, problems))
    return components


def _nested_components(
    nested: Any, seen: set[int] | None, detach: bool, problems: list[str] | None = None
) -> list[Usage]:
    """The components of one attached child manager, whatever shape the host gave."""
    if isinstance(nested, AsyncJobManager):
        if seen is not None:
            return nested._collect_accounting_components(seen)
        return nested.accounting_components()
    accounting = getattr(nested, "accounting_components", None)
    if callable(accounting):
        snapshot = accounting()
        if not isinstance(snapshot, (list, tuple)):
            return []
        return [item for item in snapshot if isinstance(item, Usage)]
    # Reduced / embedder hosts expose only ``list()``. Walk it and roll the rows
    # up within THIS row: manager-local ids are never promoted into a shared
    # namespace, because independent child managers reuse the same local id.
    visited = seen if seen is not None else set()
    if id(nested) in visited:
        return []
    visited.add(id(nested))
    lister = getattr(nested, "list", None)
    if not callable(lister):
        return []
    components: list[Usage] = []
    for row in list(lister()):  # type: ignore[operator]
        components.extend(
            job_subtree_components(row, seen=visited, detach=detach, problems=problems)
        )
    return components


# Payment source is independent of both model and billing basis; an API
# key and a credit-funded call can share all the other grouping dimensions.
_AccountingKey = tuple[str | None, str | None, str, str | None, str | None, bool, str | None]


def job_subtree_summary(
    job: Any, *, live: bool = True, problems: list[str] | None = None
) -> list[Usage]:
    """:func:`job_subtree_components`, collapsed exactly as the ledger collapses it.

    Grouped by serving identity and receipt-vs-estimate through the SAME
    :func:`_merge_accounting_component` the manager applies, so a row priced from
    this is the ledger's own share for that subtree, not a second way of adding it
    up. It also bounds the pricing work to the distinct billing routes rather than
    to the model calls a long-running child has made. Inputs are never mutated
    (the merge copies before it accumulates), so no defensive deep copy is paid.

    The one place this can differ from pricing each call alone is a time-of-use
    model whose calls straddled a price window: a merged component whose members
    disagree on ``at_ms`` is priced at the wall clock (see the merge). The footer
    total has always been priced that way, and the row now agrees with it.
    """
    grouped: dict[_AccountingKey, Usage] = {}
    for component in job_subtree_components(job, detach=False, live=live, problems=problems):
        if type(component) is not Usage:
            # A follower's rows carry frozen ``Usage`` subclasses; the merge
            # accumulates in place, so it needs the plain mutable model.
            component = Usage.model_validate(component.model_dump())
        _merge_accounting_component(grouped, component)
    return list(grouped.values())


def _merge_accounting_component(
    grouped: dict[_AccountingKey, Usage],
    component: Usage,
) -> None:
    """Bound a subtree summary without erasing receipt-vs-estimate provenance."""
    from local_operator.model.configure import _usage_cost

    receipt = _usage_cost(component)
    estimate = _usage_cost({"usd_cost": component.estimated_usd_cost})
    mode = "reported" if receipt is not None else "estimated" if estimate is not None else "unknown"
    component = component.model_copy(
        update={
            "usd_cost": receipt,
            "estimated_usd_cost": estimate,
            "cache_write_1h_tokens": min(
                max(0, component.cache_write_tokens), max(0, component.cache_write_1h_tokens)
            ),
        }
    )
    # Each distinct per-call long-context tier must survive aggregation.
    key = (
        component.provider,
        component.model_id,
        mode,
        component.billing_basis,
        component.funding,
        component.openai_long_context,
        component.openai_service_tier,
    )
    total = grouped.get(key)
    if total is None:
        total = component.model_copy(deep=True)
        total.cost_components = []
        grouped[key] = total
        return
    total.input_tokens += component.input_tokens
    total.output_tokens += component.output_tokens
    total.cache_read_tokens += component.cache_read_tokens
    total.cache_write_tokens += component.cache_write_tokens
    total.cache_write_5m_tokens += component.cache_write_5m_tokens
    total.cache_write_1h_tokens += component.cache_write_1h_tokens
    total.reasoning_tokens += component.reasoning_tokens
    total.reasoning_tokens_reported = bool(
        total.reasoning_tokens_reported and component.reasoning_tokens_reported
    )
    if component.context_tokens is not None:
        total.context_tokens = component.context_tokens
    # The moment survives a merge only while EVERY call folded into this row
    # agrees on it (review round 1, MINOR 3). A row carrying a member's stamp is
    # a claim that the whole subtree ran in that window, and it is false as soon
    # as one member ran in another: a peak call plus an off-peak call summed onto
    # the peak one's stamp was priced 0.60 where the truth is 0.45, and nothing
    # on the row said so. Agreement keeps the exactness a single-window subtree
    # genuinely has; disagreement drops to the aggregate's documented fallback
    # (the wall clock), which is what a turn's own folded total already does and
    # what the design table calls near-exact for a live child. Driving the price
    # from ``cost_components`` — the other way to keep each call in its own
    # window — is not available here by construction: this fold strips them, and
    # that is what bounds a deep roster's summary.
    if component.at_ms != total.at_ms:
        total.at_ms = None
    # Same rule for the serving account: a row names one only while every call
    # folded into it came from it (the key does not split on account).
    if component.account_ref != total.account_ref:
        total.account_ref = None
    if mode == "reported":
        total.usd_cost = (total.usd_cost or 0.0) + (receipt or 0.0)
    elif mode == "estimated":
        total.estimated_usd_cost = (total.estimated_usd_cost or 0.0) + (estimate or 0.0)


@dataclass
class _ProjectionRevision:
    """Owner-issued invalidation token; never serialized with a durable row."""

    value: int = 0


@dataclass
class BashScopeReceipt:
    """Live evidence only. Never retain an FD, signal target or runner on a job row."""

    session_id: str
    shell_exit: int | None = None
    stop: Literal["not started", "unverified", "group signalled"] = "not started"


class AsyncJob(BaseModel):
    """One registered background job. ``agent_id`` names the subagent the job
    RUNS (when applicable); ``registrant_id`` names who registered it."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    # Only a manager-owned row can promise notification-complete invalidation.
    # Plain/extension rows keep None and readers must rebuild them. Sharing a
    # tiny token avoids retaining the manager (and its tasks) from a UI memo.
    _projection_source: _ProjectionRevision | None = PrivateAttr(default=None)
    # Native original execution context, never serialized/restored from roster.
    _file_source: Any = PrivateAttr(default=None)
    _bash_scope: BashScopeReceipt | None = PrivateAttr(default=None)

    @property
    def projection_revision(self) -> int | None:
        source = self._projection_source
        return source.value if source is not None else None

    id: str
    type: JobType
    status: JobStatus = "running"
    start_time: float
    # Epoch seconds when the job's runner actually BEGAN, or ``None`` if it
    # never did. Distinct from ``start_time``, which is stamped at
    # REGISTRATION: ``register`` calls ``ensure_future``, which schedules the
    # runner without entering it, so between the two a job is admitted, counted
    # against capacity, and has not run a line. ``queued`` does not answer this
    # — it means "parked behind the gate", and the admitted-but-not-yet-entered
    # state is not parked — so anything that needs to know whether work
    # happened must read this and not that.
    started_at: float | None = None
    # Epoch seconds when the job SETTLED (completed/failed/cancelled).
    # Retention sweeps against this, not start_time, so a long-running job
    # stays observable for the full window after it finishes.
    settled_at: float | None = None
    # Epoch seconds of the job's LAST reported progress, or ``None`` when it has
    # never reported any. Distinct from both ``start_time`` (registration) and
    # ``started_at`` (runner entry): a job can be admitted, started, and then go
    # silent for hours, and this is the only field that says so. A reader must
    # treat ``None`` as "no progress recorded" — a different fact from "reported
    # long ago" — which is why this is never co-erced to 0. The stamp is set by
    # the progress relay every ``bash``/``eval``/``task`` runner already goes
    # through (see ``_progress_fn``); the annotation is descriptive and is not
    # restricted to ``task`` jobs.
    last_progress_at: float | None = None
    label: str
    result_text: str | None = None
    error_text: str | None = None
    latest_details: dict[str, Any] | None = None
    # -- live output tail (``peek``) -----------------------------------------
    # Rolling tail of what a RUNNING job has emitted so far, so a caller can
    # observe progress without waiting for the job to settle. ``result_text``
    # cannot serve this: it is written once, at settle, which is exactly the
    # moment observation stops being useful for a job that runs for an hour.
    #
    # Two fields, because a peek must be able to report incrementally. The
    # buffer is a BOUNDED tail (oldest bytes drop past ``OUTPUT_TAIL_CHARS``),
    # while ``output_seq`` counts every char ever appended and never rewinds.
    # A reader that remembers the ``output_seq`` it last saw can therefore ask
    # "what is new since N?" and be told truthfully — including the case where
    # output scrolled past the tail between two peeks, which a length-only
    # cursor silently misreports as "nothing new".
    output_tail: str = ""
    output_seq: int = 0
    # Who registered this job — the parent subagent's id — scoping
    # get/list/cancel and routing delivery to that registrant's sink.
    # Formerly ``owner_id``: roster sidecars written before the rename carry
    # the old key, so the validator below dual-reads it for one release.
    registrant_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_owner_id(cls, data: Any) -> Any:
        """Dual-read the pre-rename roster key for one release.

        Persisted roster rows (the session sidecar and the legacy transcript
        custom) were written with ``owner_id``, and ``model_config`` forbids
        extras — without this mapping every row an older release wrote would
        fail validation and be dropped at resume. Delete this together with
        the legacy read once no pre-rename sidecar can still be resumed.
        """
        if isinstance(data, dict) and "owner_id" in data:
            data.setdefault("registrant_id", data.pop("owner_id"))
        return data

    # Set when a caller (the `wait` tool) has already returned this job's
    # result to the model: auto-delivery must then stay quiet, or the same
    # result would reach the conversation twice.
    consumed: bool = False
    agent_id: str | None = None
    queued: bool = False
    # Serialized child events of a ``task`` job (``model_dump(mode="json")``
    # of each relayed AgentEvent), kept in memory for click-through trajectory
    # rendering. Bounded by the writer (``subagent.TRAJECTORY_CAP``) — the
    # runner appends one dict per child event and drops the oldest past the
    # cap, so this field can never grow a live session out of memory.
    # ``None`` (not []) on jobs without a trajectory: a host probing
    # ``getattr(job, "trajectory", None)`` must be able to tell "no child
    # events recorded" apart from "this job type has none".
    #
    # Each dict additionally carries :data:`TRAJECTORY_SEQ_KEY`, stamped by the
    # writer — see that constant for why a reader may not use list position as
    # an event's identity.
    trajectory: list[dict[str, Any]] | None = None

    # The instruction a ``task`` job was launched with, verbatim. ``label`` is
    # a short summary the launcher wrote for a status line, so it cannot stand
    # in for this: a reader looking at a child's transcript otherwise sees an
    # agent working with no statement of what it was asked to do. Recorded
    # HERE because the prompt is not recoverable anywhere else a host can
    # reach — ``Session.prompt`` feeds it straight into the turn pipeline
    # without emitting an event, so it never reaches ``trajectory``.
    #
    # Unbounded on purpose, unlike ``trajectory``: this is one string the
    # launcher already holds for the life of the job, and it does not grow.
    # ``None`` (not "") on job types that have no prompt, same convention as
    # ``trajectory`` — a probing host must be able to tell "not recorded"
    # apart from "launched with an empty instruction".
    prompt: str | None = None
    # Exact user message submitted to the child after role, specialist and team
    # assembly. Kept separately from ``prompt`` because the latter is the plain
    # instruction the parent authored and the transcript viewer displays; this
    # identity lets durable replay find the launch row without suffix guesses.
    effective_prompt: str | None = None
    # Message/TranscriptEntry identity reserved before the child runner starts.
    # Unlike prompt text it remains unambiguous when a later user turn repeats
    # the same words, and queued jobs carry it before a transcript exists.
    launch_message_id: str | None = None
    # -- child accounting (``task`` jobs) ------------------------------------
    # Both default ``None``, never 0/"": a reader must be able to tell "not
    # recorded" from "recorded as nothing". Written by the subagent runner and
    # its relay (``harness/subagent.py``), read by the TUI's subagent panel and
    # by parent-side cost aggregation.
    #
    # The CHILD session's ``provider/model_id``. Written in TWO phases, and the
    # split is what lets a row that has not started yet still be truthful:
    # ``run_subagent`` stamps it at REGISTRATION from the spec the launch
    # resolved (a tier or a role pin), or from the PARENT's label when the
    # child owns no model and inherits — an absent label there would be
    # ambiguous between "inherits" and "nobody knows", and the ``task`` result
    # line the parent model reads has to say which. The runner then OVERWRITES
    # it from the built child (``effective_model_label``), and that write wins:
    # a restored provider fallback is the model actually being called, and
    # ``_accumulate_usage`` prices usage off this field.
    model_label: str | None = None
    # Whether a TIER or ROLE PIN chose that model, as opposed to the child
    # inheriting the session's own. Written once, at REGISTRATION, from the spec
    # the launch resolved (``model_spec is not None``), and never overwritten:
    # it is an ATTRIBUTION, not a model, so the runner's later label write (a
    # restored provider fallback, above) does not change whose choice it was.
    #
    # It cannot be inferred downstream, and the ``task`` result line is why it
    # exists: that line used to decide between "on <model>" and "on this
    # session's model (<model>)" by comparing labels, which reads a tier that
    # happens to resolve to the session's OWN model as an inherit. That is not
    # hypothetical — every tier in the operator's config resolved to their
    # session's model for a while, and the line then told the delegating model
    # the child had inherited when a pin had in fact been accepted. ``None`` is
    # "not recorded" and the reader falls back to comparing labels.
    owns_model: bool | None = None
    # The per-run selector is distinct from the resolved label: inherit is a
    # relationship, whereas a direct pick stays pinned across parent switches.
    model_selector: str | None = None
    model_selection_source: str = ""
    # Why a live tier/effort edit was NOT applied to this child on a bound
    # session (provider ceiling, mesh replica), shown inside the receipt's
    # ``[selection: ...]``. "Refused, with the reason surfaced" is the
    # requirement: a reason only in the log reads, on the receipt, as though
    # the edit took effect.
    model_selection_note: str = ""
    # The label the launch's PIN resolved to (a tier or role pin), stamped at
    # REGISTRATION beside ``owns_model`` and NEVER overwritten — the mirror of
    # the attribution stamp for the MODEL. ``model_label`` above is deliberately
    # overwritten by the runner (the built child's effective model) and again by
    # every route edge the relay sees, so after those writes the pin's own label
    # survives NOWHERE, and "pinned to X, running on Y" — the one comparison a
    # reader needs to spot a silently substituted child — becomes unrenderable.
    # ``None`` is "no pin chose this child" (the inherit case), the same
    # convention as ``owns_model``.
    #
    # In ``_ROSTER_ROW_FIELDS``, and the version-skew consequence is worth
    # stating where the key is declared: the roster sidecar's read models are
    # STRICT (``extra="forbid"``, see the note on ``cut_off_cause``), so a
    # build that predates this key meets it as an unknown field and drops the
    # whole row at resume — logged, boot continues, the child's row is simply
    # not shown (the same exposure ``agent_role``/``effort`` took;
    # ``session/attached.py`` documents it). Accepted because without the
    # stamp a restored row cannot render the badge at all, and the badge is
    # the point. The WIRE is the tolerant side: ``JobState`` is
    # ``extra="allow"``, so an older attached reader ignores the key.
    requested_model_label: str | None = None
    #: The reasoning LEVEL the launch asked for, when it asked for one — the
    #: effort half of the same pin, stamped at REGISTRATION beside
    #: ``requested_model_label`` and never overwritten, for the same reason: a
    #: fallback hop is free to clamp the level away
    #: (``failover.spec_for_target`` keeps it only where the target's ladder
    #: accepts it), and without this stamp the level the launch chose survives in
    #: NO field of the row — so the completion receipt cannot name the drop the
    #: design note requires it to name ("A team's ``effort: xhigh`` can quietly
    #: become DeepSeek's default on a fallback. That is acceptable, but the run
    #: receipt should name it"). It is derived at registration by
    #: ``harness.subagent._requested_effort``, which is also where the SOURCE of
    #: the level can be widened without touching any reader below.
    #:
    #: RUNTIME-ONLY, deliberately ABSENT from ``_ROSTER_ROW_FIELDS`` (the
    #: allowlist in ``session/session.py``): both facts a restored row would read
    #: out of it — this level and ``model_fallback_effort`` — are gone after a
    #: restart anyway, and the durable row it feeds (``_job_result_message``) is
    #: built from the LIVE job while the row is alive. Persisting a key an older
    #: owner's strict sidecar model does not know would cost it the whole row for
    #: a clause nothing can render from the snapshot.
    requested_effort: str | None = None
    #: True while a route edge has taken this PINNED child off its requested
    #: model: the child is serving on a fallback while its pin stays visible on
    #: ``requested_model_label``. ``model_fallback_reason`` carries the edge's
    #: own cause phrase (today the failover driver's short token, enriched to
    #: name the refusing provider once the mechanism does).
    #:
    #: RUNTIME-ONLY, deliberately ABSENT from ``_ROSTER_ROW_FIELDS``. The
    #: exclusion rests on what a restored row READS, not on keeping the strict
    #: sidecar from meeting new keys: the drop exposure an unknown key carries
    #: already rides on the persisted ``requested_model_label`` itself (see
    #: its note), exactly as it did for ``agent_role``/``effort`` — so a
    #: second copy buys nothing, and a persisted boolean whose question a
    #: label comparison already answers (``is_model_fallback``) would be a
    #: second source of truth free to disagree with it. A restored row renders
    #: the badge by comparing, still and only. ``model_fallback_reason``
    #: serves the LIVE readers — the relay's de-duplication reads the flag,
    #: and the durable completion delivery reads the reason
    #: (``Session._job_result_message``) — and after a restart both are
    #: honestly gone while the comparison still holds.
    model_fallback: bool = False
    model_fallback_reason: str = ""
    #: The effort the fallback is ACTUALLY running at — the route edge's own
    #: ``ModelChangeEvent.effort`` — recorded with the flag above and cleared
    #: with it. ``None`` does NOT mean "no fallback": it means the model now
    #: serving runs at its own default (a target with no effort ladder sends
    #: nothing, so there is no rung to name). A reader that needs "is a fallback
    #: in force" asks ``model_fallback``; a reader that needs "what level is it
    #: on" asks this, and renders the empty answer as ``model default``.
    #: RUNTIME-ONLY like the flag above: a restored row can render neither fact,
    #: so persisting them would buy its readers nothing and cost a strict sidecar
    #: model the whole row.
    model_fallback_effort: str | None = None
    # Cumulative provider-reported usage for the child, summed over each
    # assistant ``message_end`` — not just the final one, because a tool-using
    # child spends most of its tokens in the earlier model calls of the same
    # run. ``context_tokens`` is point-in-time (the LAST reported value) and
    # is therefore replaced rather than summed.
    usage: Usage | None = None
    # Settled descendants, collapsed by serving identity and accounting mode.
    # ``usage`` remains SELF-only so row surfaces never mistake subtree tokens
    # for this child's context. Components are copied here at the ownership
    # boundary because the child manager is disposable and its local job ids are
    # not globally unique. Grouping receipt-backed calls separately from table-
    # priced calls preserves exact provider bills without letting one receipt
    # suppress estimates for its siblings.
    descendant_usage: list[Usage] = Field(default_factory=list)
    # Settled predecessor attempts folded out of the visible roster. This is
    # separate from descendant_usage because the current process's manager
    # already owns these components in its settled accumulator; treating them as
    # current live subtree spend would count them twice. The persisted copy is
    # what lets a replacement process rebuild the accumulator from the sole
    # surviving row.
    prior_attempt_usage: list[Usage] = Field(default_factory=list)
    # Runtime ownership marker for prior_attempt_usage. bind_logical_identity()
    # folds a predecessor whose accounting is already in this manager, whereas
    # restore() starts with an empty accumulator and must ingest the durable
    # components. Excluding the marker keeps that process-local distinction out
    # of the authoritative sidecar.
    prior_attempt_usage_owned: bool = Field(default=False, exclude=True)
    # A live edge exists only while the child can still mutate its own ledger.
    # It is runtime-only and deliberately cleared after the final settlement
    # snapshot, otherwise one retained observability row pins the disposed child
    # Session through its manager's bound completion callback.
    child_jobs: Any | None = Field(default=None, exclude=True)
    # The CHILD model's context window, so a reader can render usage as a
    # PERCENTAGE of what the child actually has. Captured at launch beside
    # ``model_label``, off the spec the child was already built with — never
    # resolved on a render path. The panel used to call ``resolve_model_info``
    # while painting at 12.5 fps; once registry rows gained
    # ``limits_from_listing`` a memo miss became a provider discovery fetch,
    # measured at 45 ms warm-disk, 222 ms cold and up to the 10 s discovery
    # timeout against a slow host — ten seconds of a TUI not reading the
    # keyboard, which no try/except can catch. It cannot change under a
    # running child, so once is right. ``0`` = not recorded.
    context_window: int = 0
    # Set on a row rehydrated from the persisted roster at resume (see
    # ``AsyncJobManager.restore``). A restored row is a HISTORICAL record, not a
    # live job: it has no asyncio task, no abort signal, and no runner, so it
    # can never be cancelled, delivered, or promoted. The retention sweep skips
    # it (it has no ``settled_at`` clock to age against and the resumed session
    # must keep showing it), and capacity math already ignores it because its
    # status is terminal. Kept as an explicit flag rather than inferred from a
    # missing task because a reader must be able to tell "this session started
    # it" from "a previous session did" without consulting the task table.
    restored: bool = False
    #: Why a RESTORED row reads the way it does — ``"owner-lost"`` for a child
    #: whose parent's process ended under it. Derived on every restore from the
    #: roster records and the child's own journal (see
    #: ``session/restored_rows.py``), never read from disk.
    #:
    #: DELIBERATELY ABSENT from ``_ROSTER_ROW_FIELDS``: the sidecar's rows are
    #: validated by STRICT ``extra="forbid"`` models, so persisting a field an
    #: older owner does not know would make it drop the whole row at resume — a
    #: worse degradation than losing the cause. It costs nothing to re-derive.
    last_step: str = ""
    wip_ref: str = ""
    death_cause: str = ""
    cut_off_cause: str = ""
    # The subagent ROLE this job runs ("task", "scout", ...) and the effort
    # TIER it was launched with ("lo"/"med"/"hi"), stamped at REGISTRATION
    # beside ``prompt`` — a queued job that never starts must still be able to
    # say what kind of child it is and at what effort, so neither can wait for
    # the runner. Both default ``None`` on the same convention as the fields
    # above: a reader must be able to tell "not recorded" (a job type with no
    # role/tier) from a recorded value. ``effort`` is recorded independently of
    # ``model_label`` on purpose: the model is resolved from the tier upstream
    # (``Session._resolve_subagent_model``) and a child on a DIFFERENT model
    # than the parent still ran at a known tier — which is exactly the case the
    # status band needs so it can name the level beside a model whose own
    # ladder it cannot see.
    agent_role: str | None = None
    effort: str | None = None
    # A task's transcript directory is the durable identity of the work across
    # resume attempts. ``id`` remains the attempt handle returned by tools;
    # these fields let the ledger replace an older attempt in place while old
    # handles continue resolving to the newest attempt.
    logical_id: str | None = None
    attempt_aliases: list[str] = Field(default_factory=list)


#: The pin-integrity marker, one cell: "this child is not on the model its pin
#: asked for". Defined beside the badge because the glyph is the half of the
#: signal that survives a colourless terminal (the word `fallback` is the
#: other), and a second spelling of it would drift.
FALLBACK_MARKER = "⚠"


def is_model_fallback(requested: str | None, effective: str | None) -> bool:
    """Whether a recorded pin is not the model running — THE shared comparison.

    Every pin-integrity surface keys on this one rule (the band's badge, the
    dock roster's marker, the projection's wire boolean, the completion row's
    clause), so none of them can disagree with another about whether a
    substitution happened. DIVERGENCE rather than the runtime
    ``AsyncJob.model_fallback`` flag, for the reason
    :func:`model_fallback_badge` records: a row restored from the roster
    snapshot has the two labels and no flag.
    """
    requested_s = str(requested or "").strip()
    running = str(effective or "").strip()
    return bool(requested_s and running and requested_s != running)


#: What a fallback's reasoning level reads as when the target model exposes
#: none: the level is the model's own and nothing is sent, so naming a rung
#: would be a claim about a model this codebase's table does not characterise.
#: ONE spelling because the parent notice and the completion row are read side
#: by side.
EFFORT_DEFAULT_LABEL = "model default"


def effort_fallback_clause(requested: str | None, actual: str | None) -> str:
    """``, effort <requested> → <actual or "model default">``, else ``""``.

    The EFFORT half of the pin-integrity disclosure, sitting beside
    :func:`is_model_fallback`'s model half and keyed on the same rule — say
    nothing unless the two DIFFER. A level that survived the hop is not news,
    and a child that asked for no level has nothing to lose, so both arms stay
    silent and the receipt only grows where a real drop happened.

    Because it is the shared spelling of a phrase that appears in the parent's
    live notice (``_pinned_fallback_notice``) and in the durable completion row
    (``Session._job_result_message``), it lives here rather than in either
    renderer: a second spelling is how two surfaces come to disagree about the
    same hop. Empty is the honest answer for an unrecorded value, not
    ``model default`` — "nobody asked" and "the model is on its own level" are
    different facts, and only the caller knows which one it holds.
    """
    wanted = str(requested or "").strip()
    running = str(actual or "").strip()
    if not wanted or wanted == running:
        return ""
    return f", effort {wanted} → {running or EFFORT_DEFAULT_LABEL}"


def model_fallback_badge(
    requested: str | None, effective: str | None, *, effective_name: str = ""
) -> str:
    """``requested → effective ⚠ fallback`` when a pin is not the model running.

    The ONE renderer for the pin-integrity badge, shared by the TUI band and
    the mobile projection so the two cannot drift in what a substituted child
    looks like. Returns ``""`` when there is nothing to say: no pin (an
    inheriting child), a missing label, or the pin serving — the recovered
    case.

    DIVERGENCE is the trigger rather than ``AsyncJob.model_fallback`` because
    the flag is runtime-only: a row restored from the roster snapshot has
    labels but no flag, and "was this the model the launch asked for" must
    stay answerable after a restart. For a pinned child the only mechanism
    that moves the effective label off the pin is a fallback, so the marker's
    word is not an inference about a cause — the cause phrase is what the
    flag's ``model_fallback_reason`` carries, and it is honestly absent here.

    The EFFECTIVE half renders in its display-name form — the vocabulary
    every sibling surface names a model in, resolved through
    ``model/naming.py``'s honesty rule (a name only where it names this model
    and no other, else the selector) — so the reader does not have to map a
    raw selector to the name the dock band paints one row below. It is
    resolved HERE so the TUI and the phone cannot drift; ``effective_name``
    is the caller's own already-resolved registry name for the model, when it
    has one (the band does; the projection does not). The REQUESTED half
    stays the selector the pin recorded: it is the pin's identity, and it is
    the spelling the wait receipt beside this badge carries
    (``model=X (pinned Y)``).
    """
    if not is_model_fallback(requested, effective):
        return ""
    # DEFERRED deliberately: ``harness.jobs`` sits on the lean closure an
    # episode renders through (``harness/render.py`` — the benchmark's
    # transcript pass), and a top-level import of the resolver here leaked
    # ``model.naming``, the registry and the provider table into an episode's
    # process — caught by ``tests/unit/evaluation/runner/test_isolation.py``.
    # The resolver is needed only where a badge actually renders.
    from local_operator.model.naming import model_label as model_label_forms

    running = str(effective).strip()
    provider, _, model_id = running.partition("/")
    display = model_label_forms(provider, model_id, effective_name).full
    return f"{str(requested).strip()} → {display} {FALLBACK_MARKER} fallback"


def _guard_note_job_settled(job: AsyncJob) -> None:
    # Imported lazily and guarded: Guard is optional telemetry, and a broken
    # Guard package must never be able to stop a job from settling.
    try:
        from local_operator.guard.activity import note_job_settled
    except Exception:  # noqa: BLE001
        return
    note_job_settled(job)


def take_unrun_commands(session: Any) -> list[str]:
    """``session.take_unrun_commands()`` for a host about to dispose it.

    Hosts are typed on ``SessionProtocol`` and driven by partial test doubles, so
    a session without the method, or a mock of it, has nothing to report.
    """
    take = getattr(session, "take_unrun_commands", None)
    lines = take() if callable(take) else []
    return lines if isinstance(lines, list) else []


class AsyncJobManager:
    """Registers and tracks background jobs with registrant-scoped delivery.

    A completion delivers exactly once: through the registrant's sink when one is
    registered, otherwise through the ``on_job_complete`` fallback for jobs
    without a registrant. Owned jobs with no live sink are dead-lettered.
    """

    def __init__(
        self,
        *,
        max_running: int = DEFAULT_MAX_RUNNING_JOBS,
        retention_ms: int = DEFAULT_RETENTION_MS,
        on_job_complete: (
            Callable[[str, str, "AsyncJob | None"], Awaitable[None] | None] | None
        ) = None,
        on_roster_change: Callable[[], None] | None = None,
        on_job_change: Callable[[], None] | None = None,
        on_file_completed: Callable[[Any, Any], Awaitable[None]] | None = None,
        on_wait_consumed: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._max_running = max_running
        self._retention_ms = retention_ms
        self._on_job_complete = on_job_complete
        self._on_file_completed = on_file_completed
        self._on_wait_consumed = on_wait_consumed
        # Fired (best-effort, synchronously) whenever the SET of ``task`` rows
        # or one of their statuses changes, so the session can re-snapshot the
        # roster to disk without the manager knowing what a transcript is. Kept
        # as a bare callback rather than a persist coroutine because the manager
        # runs it on the hot path of every registration and settle: it signals
        # "something changed", and the session decides how (and how cheaply) to
        # persist. A raising callback must never break job bookkeeping, so the
        # single call site guards it.
        self._on_roster_change = on_roster_change
        self._on_job_change = on_job_change
        self._job_listeners: set[Callable[[], None]] = set()
        self._jobs: dict[str, AsyncJob] = {}
        # A job id can be saved long past row retention. Reserve every issued
        # id for this manager's lifetime (ordinary ids must not become scopes
        # either). Keep only the id and whether it requires exact resolution,
        # never a row, a receipt, or a handle to a retired runner.
        self._issued_ids: dict[str, bool] = {}
        self._unresolved_scopes: set[str] = set()
        self._projection_revision = _ProjectionRevision()
        # Historical attempt ids remain valid after a resume replaces the
        # visible row. Values point directly at the current attempt; flattening
        # on every bind avoids alias chains whose meaning depends on order.
        self._aliases: dict[str, str] = {}
        # Terminal rows hand their subtree into this bounded accumulator before
        # retention can remove them. The owning parent runner later copies this
        # snapshot onto its AsyncJob; polling never participates in durability.
        self._settled_accounting: dict[_AccountingKey, Usage] = {}
        # The status band reads this ledger every second. Cache the bounded
        # aggregate and propagate invalidations through live manager edges so
        # unchanged reads never recurse through the subagent tree.
        self._accounting_revision = 0
        self._accounting_cache_revision = -1
        self._accounting_cache: tuple[Usage, ...] = ()
        self._accounting_listeners: set[Callable[[set[int]], None]] = set()
        self._child_accounting_unsubscribes: dict[str, Callable[[], None]] = {}
        self._signals: dict[str, AbortSignal] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        # A settled job leaves _tasks before delivery can open its follow-up
        # turn. Cloud checkpoint admission must also see that interval.
        self._deliveries_in_flight = 0
        self._sinks: dict[str, DeliverySink] = {}
        self._queued_runners: dict[str, JobRunFn] = {}
        # Teardown for a job whose runner has NOT been entered yet. See
        # ``register(on_cancel=...)``: a runner's own ``finally`` cannot clean
        # up a coroutine that never ran, so ownership of an already-spawned
        # resource lives here until the runner takes it over.
        self._pending_cleanups: dict[str, Callable[[], Awaitable[None] | None]] = {}
        # One event per job, set exactly once when the job settles. This is
        # what lets ``wait`` sleep until there is news instead of re-checking
        # a status field on a timer: a 50 ms poll loop wakes 6000 times over a
        # five-minute wait, and every one of those wakeups runs on the SAME
        # event loop that serves the parent turn, every sibling subagent, and
        # the TUI repaint. Created lazily (most jobs are never waited on) and
        # dropped by the retention sweep with the job row.
        self._settled_events: dict[str, asyncio.Event] = {}
        #: Jobs a host that ends with its turn must not leave behind, and whether
        #: each has started its command (:meth:`hold_turn_for`).
        self._turn_holds: dict[str, bool] = {}

    # -- queries ------------------------------------------------------------

    def is_scoped_id(self, job_id: str) -> bool:
        """Even a swept scope id must never resolve as a task alias or label."""
        return self._issued_ids.get(job_id, False)

    def unresolved_scope_ids(self) -> tuple[str, ...]:
        """Entered scopes still awaiting proof, including permanently lost proof."""
        return tuple(sorted(self._unresolved_scopes))

    def get(self, job_id: str, *, registrant_id: str | None = None) -> AsyncJob | None:
        job = self._jobs.get(self._aliases.get(job_id, job_id))
        if job is None:
            return None
        if registrant_id is not None and job.registrant_id != registrant_id:
            return None  # scoping: mismatch is not-found
        return job

    def cancellation_reason(self, job_id: str) -> str | None:
        """Let pre-start cleanup distinguish explicit stop from local disposal.

        Once entered, a runner already gets this signal directly. Do not expose
        the mutable signal itself to registration callbacks.
        """
        signal = self._signals.get(job_id)
        return signal.reason if signal is not None else None

    def lookup_snapshot(self) -> Mapping[str, AsyncJob]:
        """Copy the non-sweeping lookup table, including attempt aliases.

        ``list()`` is intentionally not used here: it applies retention and may
        mutate the ledger as a read. The mobile roster instead needs the same
        point lookups as ``get()`` while walking many nodes, so this snapshot
        preserves alias precedence without triggering an observable sweep.
        """
        rows = dict(self._jobs)
        for alias, target in self._aliases.items():
            job = self._jobs.get(target)
            if job is None:
                # ``get(alias)`` resolves aliases before direct row ids, so a
                # swept target must not expose a colliding stale direct row.
                rows.pop(alias, None)
            else:
                rows[alias] = job
        return rows

    def list(self, *, registrant_id: str | None = None) -> list[AsyncJob]:
        """Every job row, oldest first, with retention applied AT READ TIME.

        The sweep runs here — not only on a settle — because retention's
        contract (see :meth:`_sweep_due`) is "observable for the full retention
        period after it settles", not "until some other job happens to settle".
        Every other ``_sweep_due`` call site is inside a job's own settle/cancel
        path, so the LAST batch of a session had nothing left to drive its
        eviction: settled subagent rows sat in the dock's ``Subagents`` panel
        for the rest of the session and were reclaimed only by starting a new
        one (issue #524, observed as a live roster showing "+45 more").

        Swept on READ rather than on a timer, deliberately:

        * **The roster is a pull surface.** Every consumer already re-reads it
          (the TUI's 1 Hz poll, the panel repaint, the ``jobs`` tool, the
          resume-sidecar writer), and a row that is never read cannot be
          observed stale. Sweeping where the observation happens makes "a
          caller never sees an out-of-retention row" a property of the type
          rather than of a timer's cadence, and it holds identically for
          server/exec hosts that run no TUI poll at all.
        * **A timer would need a lifecycle this object does not have.** The
          manager is constructed outside a running loop in plenty of call sites
          (tests, restore paths), so a ``create_task`` in ``__init__`` is not
          available; starting one lazily then means a start hook, a cancel in
          ``dispose``, and a task that must not outlive the manager — new
          failure modes (a leaked task, a sweep firing into a disposed
          manager) bought for no additional guarantee, since a row can only
          matter once something reads it.
        * **Cost is nil.** ``_sweep_due`` is one O(n) pass over a roster this
          method already sorts in O(n log n), on a dict whose size is bounded
          by the fan-out.

        What this deliberately does NOT change: the sweep evicts only rows that
        are already past ``settled_at + retention`` and are not ``running``, so
        a caller sees exactly what it saw before INSIDE the window, and no live
        job is ever removed. It also does not notify — an eviction is retention
        arriving, not a job mutation, and firing ``_on_roster_change`` from a
        read would re-enter this method through the session's own roster writer
        (``Session._persist_subagent_roster`` reads ``jobs.list()``). The next
        real mutation persists the shrunken roster, which is the same ordering
        the existing post-delivery sweep already had.
        """
        self._sweep_due()
        jobs = list(self._jobs.values())
        if registrant_id is not None:
            jobs = [job for job in jobs if job.registrant_id == registrant_id]
        return sorted(jobs, key=lambda job: job.start_time)

    def at_capacity(self) -> bool:
        running = sum(
            1 for job in self._jobs.values() if job.status == "running" and not job.queued
        )
        return running >= self._max_running

    @property
    def max_running(self) -> int:
        return self._max_running

    @property
    def retention_ms(self) -> int:
        """The retention window this manager applies, in milliseconds.

        Exposed because a READER outside the manager has to be able to apply
        the SAME window without guessing at it: the TUI dock resolves its rows
        through the comms graph (which deliberately holds a reference the sweep
        cannot free — see ``_ChildRecord.job_ref``), so it filters with
        :func:`retention_expired` against this value rather than re-deriving a
        constant that a test or a host may have overridden.
        """
        return self._retention_ms

    def set_max_running(self, value: int) -> None:
        """Change the concurrency ceiling on a LIVE manager.

        The config watcher's entry point for ``subagents.max_running``. Both
        directions are safe by construction because every gate reads
        ``_max_running`` at decision time rather than caching a verdict:

        * RAISING the cap lets the next launch through, and parked jobs are
          promoted immediately (same FIFO path a settled job uses) so a queue
          that built up under the old cap does not wait for a completion that
          may be minutes away.
        * LOWERING it below the running count evicts nothing — a subagent
          mid-task is not cancelled because the operator typed a smaller
          number — ``at_capacity`` simply stays true until enough jobs settle.

        A value below 1 is refused with the same reasoning ``Session`` applies
        at build: ``0`` would park every future launch behind a gate that can
        never open.
        """
        cap = int(value)
        if cap < 1:
            raise ValueError("max_running must be >= 1")
        self._max_running = cap
        self._promote_oldest_queued()

    def accounting_components(self) -> list[Usage]:
        """A detached, provenance-preserving snapshot of this whole ledger.

        Job ids are manager-local, so accounting never flattens rows by id.
        Components instead collapse by the facts that control pricing: serving
        provider/model and whether an authoritative receipt exists. This keeps
        the summary proportional to distinct billing routes rather than child
        fan-out or model-call count, while retaining every token and dollar.
        """
        if self._accounting_cache_revision != self._accounting_revision:
            rebuilt = self._collect_accounting_components(set())
            self._accounting_cache = tuple(component.model_copy(deep=True) for component in rebuilt)
            self._accounting_cache_revision = self._accounting_revision
        return [component.model_copy(deep=True) for component in self._accounting_cache]

    def restore_accounting(self, components: list[Usage]) -> None:
        """Replace reconstructed row accounting with the authoritative checkpoint.

        The checkpoint includes running work (interrupted on restore), retained
        rows and swept rows. Adding it to restored rows would bill them twice.
        Only a fresh manager may adopt it, before any new work is registered.
        """
        if self._tasks:
            raise RuntimeError("accounting restore requires a fresh job manager")
        grouped: dict[_AccountingKey, Usage] = {}
        for component in components:
            _merge_accounting_component(grouped, component)
        self._settled_accounting = grouped
        self._invalidate_accounting()

    def _collect_accounting_components(self, seen: set[int]) -> list[Usage]:
        identity = id(self)
        if identity in seen:
            return []
        seen.add(identity)
        grouped = {
            key: component.model_copy(deep=True)
            for key, component in self._settled_accounting.items()
        }
        for job in self._jobs.values():
            # Terminal rows are already in ``_settled_accounting``. Counting
            # retained rows again would make totals depend on retention length.
            if job.type != "task" or job.status != "running":
                continue
            for component in job_subtree_components(job, seen=seen):
                _merge_accounting_component(grouped, component)
        return [component.model_copy(deep=True) for component in grouped.values()]

    def _invalidate_accounting(self, seen: set[int] | None = None) -> None:
        """Invalidate this aggregate and notify parents once, tolerating cycles."""
        visited = seen if seen is not None else set()
        identity = id(self)
        if identity in visited:
            return
        visited.add(identity)
        self._accounting_revision += 1
        # Descendant accounting can change without a local lifecycle event.
        # Invalidate before parent listeners can synchronously project the row.
        self._projection_revision.value += 1
        for listener in tuple(self._accounting_listeners):
            listener(visited)

    def subscribe_accounting(self, listener: Callable[[set[int]], None]) -> Callable[[], None]:
        self._accounting_listeners.add(listener)

        def unsubscribe() -> None:
            self._accounting_listeners.discard(listener)

        return unsubscribe

    def attach_child_manager(self, job_id: str, child: "AsyncJobManager") -> None:
        """Attach the live accounting lease and propagate child mutations."""
        job = self._jobs.get(job_id)
        if job is None:
            return
        unsubscribe = self._child_accounting_unsubscribes.pop(job_id, None)
        if unsubscribe is not None:
            unsubscribe()
        job.child_jobs = child
        self._child_accounting_unsubscribes[job_id] = child.subscribe_accounting(
            self._invalidate_accounting
        )
        self._invalidate_accounting()

    def detach_child_manager(self, job_id: str, descendant_usage: list[Usage]) -> None:
        """Replace a live child edge with its final detached durable ledger.

        ``descendant_usage`` is a DURABLE roster field, so this has the same
        shape as :meth:`note_usage_changed`: without the announcement the
        watermark-guarded writer treats the next persist as a no-op, measured
        on a drained writer as ``gen 8 -> 8`` with ``descendant_usage`` landing
        as ``[]`` on disk.

        As there, no shipped path loses data — the subagent runner's
        ``finally`` calls this just before ``_run_job`` settles the row and
        fires ``_notify_job_change(persist_roster=True)``, and dispose bumps
        the generation unconditionally. The bump is here for the same reason:
        the seam owns its own durability rather than depending on each caller
        remembering a second call.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return
        unsubscribe = self._child_accounting_unsubscribes.pop(job_id, None)
        if unsubscribe is not None:
            unsubscribe()
        job.descendant_usage = [item.model_copy(deep=True) for item in descendant_usage]
        job.child_jobs = None
        self._invalidate_accounting()
        self._notify_roster_change()

    def note_usage_changed(self) -> None:
        """Invalidate after an in-place Usage mutation owned by a child relay.

        ``usage`` is a DURABLE roster field (see ``_ROSTER_ROW_FIELDS`` in
        ``session.py``), so mutating it changes the projection the resume
        sidecar stores, not merely the live cost aggregate. The session's
        writer is WATERMARK-GUARDED — it flushes only while
        ``written_generation < generation`` — so a durable mutation that
        announces nothing leaves the next ``_persist_subagent_roster()`` a
        no-op. Called directly on a drained writer that is measurable:
        ``gen 7 -> 7``, and the new tokens do not reach disk.

        NO SHIPPED PATH IS KNOWN TO LOSE DATA, and this is deliberately not
        claimed as a user-facing billing bug. Two independent things cover it
        today, both incidental rather than by design:

        * the only production caller (``subagent.py``'s relay, on
          ``message_end``) calls ``_notify_roster_change()`` on the very next
          statement, against this same manager;
        * ``Session._final_persist_snapshots`` bumps the generation
          unconditionally, so a graceful dispose repairs an unannounced
          mutation even if a caller forgot.

        Reverting this call and driving a real child with real provider usage
        therefore still persists and re-bills correctly. The bump is here so
        the seam is SELF-SUFFICIENT: a future caller that mutates usage without
        knowing to follow it with a second call, or a crash before dispose,
        must not silently drop a durable field. It is cheap — the writer loops
        on the watermark so both bumps coalesce into one pass, and the
        fingerprint guard drops a byte-identical payload.
        """
        self._invalidate_accounting()
        self._notify_roster_change()

    def _notify_roster_change(self) -> None:
        """Publish and persist a mutation of the durable task-row projection."""
        self._notify_job_change(persist_roster=True)

    def _notify_transient_job_change(self) -> None:
        """Publish a live-only job mutation without scheduling durable I/O.

        Progress is deliberately absent from the resume projection: after a
        restart there is no live child behind that activity string, and the
        restored row is stamped ``interrupted`` instead. Sending it through the
        persistence callback made every tool/message boundary fingerprint the
        entire historical child roster for bytes the sidecar never retained.
        """
        self._notify_job_change(persist_roster=False)

    def subscribe_changes(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Observe descendant lifecycle/progress without taking over its ledger."""
        self._job_listeners.add(listener)
        return lambda: self._job_listeners.discard(listener)

    def _notify_job_change(self, *, persist_roster: bool) -> None:
        """Publish every job mutation and persist only durable task fields."""
        self._projection_revision.value += 1
        callbacks = (
            ([self._on_roster_change] if persist_roster else [])
            + [self._on_job_change]
            + list(self._job_listeners)
        )
        for callback in callbacks:
            if callback is None:
                continue
            try:
                callback()
            except Exception:  # noqa: BLE001 - observation must not break jobs
                logger.warning("job-change listener raised", exc_info=True)

    def bind_logical_identity(self, job_id: str, logical_id: str) -> None:
        """Make ``job_id`` the current attempt for one durable task run.

        Called when the child transcript directory becomes known. The method is
        synchronous because attach and resume run on one event loop: no caller
        can observe a half-moved row or race two attempts into the visible list.
        """
        current = self._jobs.get(job_id)
        if current is None or current.type != "task":
            return
        current.logical_id = logical_id
        prior = next(
            (
                row
                for row in self._jobs.values()
                if row.id != job_id and row.type == "task" and row.logical_id == logical_id
            ),
            None,
        )
        inherited = list(current.attempt_aliases)
        if prior is not None:
            if prior.status == "running" and not prior.restored:
                raise RuntimeError(
                    f"logical task {logical_id!r} is already running as job {prior.id}"
                )
            inherited = [*prior.attempt_aliases, prior.id, *inherited]
            grouped: dict[_AccountingKey, Usage] = {}
            for component in [
                *current.prior_attempt_usage,
                *prior.prior_attempt_usage,
                *_usage_components(prior.usage, prior.model_label),
                *prior.descendant_usage,
            ]:
                _merge_accounting_component(grouped, component)
            current.prior_attempt_usage = [
                component.model_copy(deep=True) for component in grouped.values()
            ]
            # Every foldable predecessor is terminal and was therefore already
            # transferred to this manager, either by settle() or restore(). Keep
            # the durable copy off this process's live and settlement totals.
            current.prior_attempt_usage_owned = True
            self._jobs.pop(prior.id, None)
        aliases = list(
            dict.fromkeys(
                alias for alias in inherited if alias != job_id and not self.is_scoped_id(alias)
            )
        )
        current.attempt_aliases = aliases
        for alias in aliases:
            self._aliases[alias] = job_id
        for alias, target in list(self._aliases.items()):
            if target in aliases:
                self._aliases[alias] = job_id
        # Registration persists before the runner can attach under the default
        # task factory. The identity fold is therefore a second durability
        # boundary: without this notification, that provisional two-row roster
        # remains the newest snapshot if the parent exits while the continuation
        # is still running.
        self._notify_roster_change()

    def restore(self, rows: list["AsyncJob"]) -> None:
        """Rehydrate task rows from a persisted roster at resume.

        The manager's ``_jobs`` table lives only in memory, so a resumed
        session opens with an empty subagent panel even though the children ran
        and their transcripts survive on disk. This re-seeds the table from the
        snapshot the session persisted (see ``Session._persist_subagent_roster``)
        so the panel, the ``jobs`` tool, and ``hub op='list'`` show the children
        the previous process launched.

        A row that was actually RUNNING when the process died is downgraded to
        ``interrupted`` here: its asyncio task is gone, so it is not live, and
        presenting it as ``running`` would spin a status the manager can never
        settle. A row that was still ``queued`` (parked behind the capacity
        gate, ``status == "running"`` with ``queued == True``) never ran and has
        no transcript, so it is NOT interrupted — it is simply gone; it is
        dropped rather than restored. The comms side agrees, but for a narrower
        reason than "no ``session_dir``": ``snapshot()`` now keeps a
        no-transcript record that has a recorded terminal ``outcome`` (a child
        that died DURING launch), and drops only a record with neither a
        transcript nor an outcome — which is exactly this parked case.
        Every restored row is flagged ``restored`` and carries no runtime
        handles (an ``AsyncJob`` serializes none — the abort signal and asyncio
        task live in the manager's own ``_signals``/``_tasks`` maps, which the
        snapshot never touched — so there is nothing to clear). Rows are NOT
        re-run; resuming one is an explicit ``hub op='resume'`` that starts a
        fresh job against the old transcript.

        Idempotent-ish: a row whose id is already present (a live job of this
        session) is left untouched, so a mis-timed double restore cannot
        clobber a running child.

        Deliberately does NOT fire ``on_roster_change``: rehydrating the table
        is not a roster *change* the session needs to persist — the snapshot being
        read is already on disk — and notifying here would re-append a
        byte-identical snapshot on every resume (and, if a host ever constructs
        a Session off-loop, raise a spurious warning from the persist spawn).
        """
        # Snapshots are launch-ordered, so newest-first makes the current
        # attempt win when migrating legacy snapshots that persisted every
        # resume as another row. Reversing before insertion preserves ordinary
        # row order after the winning set has been selected.
        restored: list[AsyncJob] = []
        seen_logical: set[str] = set()
        for row in reversed(rows):
            logical_id = row.logical_id
            if logical_id and logical_id in seen_logical:
                current = next(item for item in restored if item.logical_id == logical_id)
                current.attempt_aliases = list(
                    dict.fromkeys([*row.attempt_aliases, row.id, *current.attempt_aliases])
                )
                # Legacy snapshots represented each continuation as a separate
                # row. The visible roster now keeps only the newest attempt, but
                # every discarded attempt remains billable. Carry its direct
                # and descendant components onto the winner exactly once so a
                # later restore cannot make accounting depend on which row won.
                current.descendant_usage.extend(
                    [
                        *_usage_components(row.usage, row.model_label),
                        *(item.model_copy(deep=True) for item in row.descendant_usage),
                    ]
                )
                continue
            if logical_id:
                seen_logical.add(logical_id)
            restored.append(row)
        for row in reversed(restored):
            if row.id in self._jobs or self.is_scoped_id(row.id):
                continue
            if row.status == "running":
                if row.queued:
                    # Parked and never started (settled is False, no outcome
                    # recorded), so it has no transcript to show or resume; a
                    # ``⇥ interrupted`` row for it would invite a resume that
                    # finds nothing. Drop it entirely. A queued child that DID
                    # settle before attaching is ``status == "failed"`` rather
                    # than "running", so it is not this branch and keeps its row
                    # (and its comms record) for diagnosis.
                    continue
                # No task backs it any more; a live-looking row would spin a
                # spinner forever and invite a cancel that finds nothing.
                row.status = "interrupted"
            row.restored = True
            row.attempt_aliases = [a for a in row.attempt_aliases if not self.is_scoped_id(a)]
            row._projection_source = self._projection_revision
            self._jobs[row.id] = row
            for alias in row.attempt_aliases:
                if alias != row.id:
                    self._aliases[alias] = row.id
            if row.status != "running":
                self._record_settled_accounting(row)
        self._invalidate_accounting()

    # -- registration -------------------------------------------------------

    def register(
        self,
        type: JobType,
        label: str,
        run: JobRunFn,
        *,
        registrant_id: str | None = None,
        agent_id: str | None = None,
        queued: bool = False,
        on_cancel: Callable[[], Awaitable[None] | None] | None = None,
        bash_scope: BashScopeReceipt | None = None,
    ) -> str:
        """Register and start a background job. Returns the job id.

        ``queued`` jobs are parked behind a caller-managed gate: they hold no
        execution slot and are not started here — the run coroutine must call
        the job (the manager merely tracks it) via ``start_queued`` once its
        gate opens.

        ``on_cancel`` is teardown for a resource the CALLER already created
        before registering — a spawned process, an open kernel. It exists
        because ``register`` only ``ensure_future``s the runner: the coroutine
        is scheduled, not entered, so a ``cancel``/``dispose`` landing in the
        same event-loop turn never executes the runner body and never reaches
        its ``finally``. The resource would then outlive the job row that was
        supposed to own it, reparented to init with nothing holding a
        reference. It fires ONLY while the runner has not started; the first
        statement of ``_run_job`` hands ownership over, after which the
        runner's own cleanup is authoritative and this is dropped.
        """
        # Capacity is checked BEFORE any row is inserted: a rejected register
        # must never leave a phantom job occupying or shadowing a slot.
        if not queued and self.at_capacity():
            raise RuntimeError(f"at most {self._max_running} background jobs may run concurrently")
        job_id = uuid.uuid4().hex[:12]
        if job_id in self._issued_ids or job_id in self._jobs or job_id in self._aliases:
            raise RuntimeError("background job id collision")
        job = AsyncJob(
            id=job_id,
            type=type,
            label=label,
            start_time=time.time(),
            registrant_id=registrant_id,
            agent_id=agent_id,
            queued=queued,
        )
        from local_operator.session.file_provenance import EXECUTION_SOURCE

        source = EXECUTION_SOURCE.get()
        # ``executing`` gates on the call still running (R2, PR #4108): a task
        # spawned inside the tool inherits this ContextVar's dict and may start
        # a job long after the call returned; that job is not this call's.
        if source is not None and source.get("executing") and type != "task":
            import copy

            job._file_source = copy.deepcopy(source)
            call_event = job._file_source.get("call_event")
            if call_event is not None:
                # Reserve this job's own original-call row now, not from a
                # delayed delivery/roster replay or a later argument mutation.
                job._file_source["call_event"] = call_event.model_copy(
                    update={"id": uuid.uuid4().hex}
                )
        signal = AbortSignal()
        job._bash_scope = bash_scope
        self._issued_ids[job_id] = bash_scope is not None
        job._projection_source = self._projection_revision
        self._jobs[job_id] = job
        self._signals[job_id] = signal
        if on_cancel is not None:
            self._pending_cleanups[job_id] = on_cancel

        if type == "task":
            try:
                from local_operator.guard import _trace_recorder as _guard_tr
                from local_operator.guard import work_runtime as _guard_rt

                _builder = _guard_rt.current_active_trace()
                if _builder is not None:
                    if not hasattr(self, "_guard_queue_spans"):
                        self._guard_queue_spans: dict[str, tuple[Any, Any]] = {}
                    self._guard_queue_spans[job_id] = (
                        _builder,
                        _builder.start_span(_guard_tr._SpanKind.SUBAGENT_QUEUE),
                    )
            except Exception:  # noqa: BLE001 -- Guard telemetry never affects job registration
                pass

        if not queued:
            progress = self._progress_fn(job_id)
            # Construct the coroutine on first entry, not before scheduling:
            # a cancelled-before-start task cannot await a pre-built coroutine.
            task = asyncio.ensure_future(self._run_job(job, run, signal, progress))
            self._tasks[job_id] = task
        else:
            # Parked behind a caller-managed gate; holds no execution slot and
            # keeps its runner for start_queued().
            self._queued_runners[job_id] = run
        # A new row is a roster change the session may want to persist (task rows
        # only carry a resumable transcript, but the listener filters that).
        if type == "task":
            self._invalidate_accounting()
        self._notify_job_change(persist_roster=type == "task")
        return job_id

    def start_queued(self, job_id: str) -> bool:
        """Promote a parked ``queued`` job to running (gate opened)."""
        runner = self._queued_runners.get(job_id)
        job = self._jobs.get(job_id)
        if runner is None or job is None or job.status != "running" or not job.queued:
            return False
        # register() checks capacity on admission; this second entry path must
        # too, or promoting a parked job at a full manager yields 16 running.
        if self.at_capacity():
            return False
        job.queued = False
        del self._queued_runners[job_id]
        signal = self._signals[job_id]
        progress = self._progress_fn(job_id)
        task = asyncio.ensure_future(self._run_job(job, runner, signal, progress))
        self._tasks[job_id] = task
        # The queued -> running transition is a status-affecting task-row change
        # like register/settle/cancel, so it notifies too: without this the flag
        # move only reaches disk at the next roster event, and a snapshot taken
        # in between would restore the row as if it were still parked.
        if job.type == "task":
            self._invalidate_accounting()
        self._notify_job_change(persist_roster=job.type == "task")
        return True

    # -- delivery -----------------------------------------------------------

    def mark_consumed(self, job_id: str) -> None:
        """Flag a job's result as already handed to the model (see the
        ``consumed`` field): auto-delivery checks it and stays quiet."""
        job = self.get(job_id)
        if job is not None:
            job.consumed = True

    async def consume_for_wait(self, job_id: str) -> None:
        """Join any session-owned handoff disposition before wait returns the result."""
        # Close the in-process delivery gate before the hook can yield. A
        # completion that already passed it has registered its card ID, so
        # the session can settle that reference even during its spool write.
        self.mark_consumed(job_id)
        if self._on_wait_consumed is not None:
            await self._on_wait_consumed(job_id)

    def register_delivery_sink(self, registrant_id: str, sink: DeliverySink) -> Callable[[], None]:
        """Route completions registered by ``registrant_id`` to ``sink``.
        Returns an unregister callable."""
        self._sinks[registrant_id] = sink

        def _unregister() -> None:
            if self._sinks.get(registrant_id) is sink:
                del self._sinks[registrant_id]

        return _unregister

    # -- turn holds ---------------------------------------------------------

    def hold_turn_for(self, job_id: str) -> None:
        """Ask a session that is disposed with its turn to wait for ``job_id``.

        For a command that was only told to wait (``bash``'s heavy-job queue): the
        caller meant to run it now, and a subagent or ``lop exec`` that ended its
        turn cancelled it unseen (PR #5654 round 1, M1). An ordinary background
        job is not held: it has started, and leaving it is the caller's choice.
        """
        if job_id in self._jobs:
            self._turn_holds[job_id] = False

    def note_held_start(self, job_id: str) -> None:
        """The held command itself is running now, no longer waiting."""
        if job_id in self._turn_holds:
            self._turn_holds[job_id] = True

    def release_turn_hold(self, job_id: str) -> None:
        """The model has this job's outcome, or asked for it."""
        self._turn_holds.pop(job_id, None)

    def turn_holds(self) -> dict[str, bool]:
        """Held jobs still owed to the model, with "has its command started"."""
        return dict(self._turn_holds)

    # -- cancellation -------------------------------------------------------

    async def _cleanup_unstarted(self, job_id: str) -> None:
        cleanup = self._pending_cleanups.pop(job_id, None)
        if cleanup is not None:
            try:
                pending = cleanup()
                if pending is not None:
                    await pending
            except Exception:  # noqa: BLE001 — teardown must not fail a cancel
                logger.warning("job %s pre-start cleanup raised", job_id, exc_info=True)

    async def cancel(self, job_id: str, *, registrant_id: str | None = None) -> bool:
        """Cancel a job. A registrant mismatch is treated as not-found so a
        subagent teardown cannot cancel its parent's jobs."""
        job = self.get(job_id)
        if job is None:
            return False
        # A task alias or a row copied from another manager is not a live
        # scoped launch. Only this manager's original runner owns the channel.
        if job._bash_scope is not None and (
            job_id != job.id
            or self._jobs.get(job_id) is not job
            or job._projection_source is not self._projection_revision
            or job_id not in self._tasks
        ):
            return False
        job_id = job.id
        if registrant_id is not None and job.registrant_id != registrant_id:
            return False
        if job.status != "running":
            return False
        job.status = "cancelled"
        # A job cancelled while still parked stops being queued: ``queued`` is
        # "waiting for a slot", and a cancelled job is waiting for nothing. Left
        # set, every reader that branches on it reported the job as still
        # pending — the panel painted ``⏳ queued`` on a row whose status was
        # ``cancelled``, which reads as work that is about to start. Its runner
        # is dropped for the same reason: ``start_queued`` refuses a non-running
        # job, so the entry could never run again and only kept the closure
        # (prompt, parent session, model spec) alive for the life of the manager.
        #
        # Cancelling also erases the record that the job never ran, and every
        # surface then presents its WAITING time as work time: the panel row and
        # the page title both measure ``settled_at - start_time``, which for a
        # job that never began is how long it sat, printed in the column where
        # every other row's number is time a child spent working. So the fact
        # moves to the carrier the settled-row paths already read.
        #
        # Keyed on ``started_at``, NOT on ``queued``. ``queued`` means "parked
        # at the capacity gate", which is only one of three ways a job reaches
        # here without its runner ever being entered: a job admitted with
        # ``queued=False`` is merely SCHEDULED (``register`` calls
        # ``ensure_future``, which does not enter the coroutine), and a job
        # promoted by ``start_queued`` has ``queued`` cleared before its runner
        # runs. Both did no work, and the first is the state this fix was
        # written for — the ledger that motivated it recorded
        # ``at_capacity: False`` with nothing parked, so keying on ``queued``
        # would have stamped none of the rows in that incident.
        #
        # A genuinely running job is left alone for a different reason: it may
        # be mid-``_run_job`` and owns ``result_text``. ``started_at is None``
        # excludes it by construction.
        if job.started_at is None and job.result_text is None:
            job.result_text = CANCELLED_BEFORE_START
        job.queued = False
        self._queued_runners.pop(job_id, None)
        signal = self._signals.get(job_id)
        if signal is not None:
            signal.abort("cancelled")
        task = self._tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            if job._bash_scope is not None and job.started_at is None:
                # Close the idle keeper's channel before the first suspension:
                # cancellation of cancel() itself must not strand it. No payload
                # is sent until runner entry, which drops this hook synchronously.
                await self._cleanup_unstarted(job_id)
            try:
                await task
            except asyncio.CancelledError:
                # Two sources of CancelledError here. Awaiting a task we
                # cancelled that never got to run (cancelled before it
                # started) raises it as the NORMAL outcome — the job row is
                # already marked cancelled, so swallow that. But if the
                # CALLER of cancel() was itself cancelled mid-await, this
                # task's own cancelling count is nonzero and the error MUST
                # propagate, never be swallowed into a clean return (HC-16).
                current = asyncio.current_task()
                if current is not None and current.cancelling() > 0:
                    raise
            except Exception:
                logger.warning("job %s task raised on cancel", job_id, exc_info=True)
        # Teardown for a runner that was never entered. Awaiting the cancelled
        # task above does NOT run the coroutine body, so a resource the caller
        # spawned before registering (a process group, a kernel) is still
        # unowned at this point; without this it survives the job row that was
        # meant to own it. Popped first so it can only ever fire once, and
        # AFTER the task await so a runner that did start has already claimed
        # ownership and removed it — the two paths cannot both kill.
        await self._cleanup_unstarted(job_id)
        self._settle(job)
        self._sweep_due()
        if job.type == "task":
            self._invalidate_accounting()
        self._notify_job_change(persist_roster=job.type == "task")
        return True

    # -- lifecycle ----------------------------------------------------------

    async def dispose(self) -> None:
        """Cancel every running job and drop runtime state.

        Job ROWS are kept: they are observability records whose eviction is
        owned by the retention sweep (settled_at based), not by teardown.
        Callers may still ``get``/``list`` after dispose; nothing runs.
        """
        job_ids = [job_id for job_id, job in self._jobs.items() if job.status == "running"]
        for job_id in job_ids:
            # Teardown cancels only local observation. Distinguish it on the
            # signal before cancel() so detached paid work is never stopped by
            # shutdown, even in a host without a Session lifecycle predicate.
            signal = self._signals.get(job_id)
            if signal is not None and self._jobs[job_id].type in ("music", "video"):
                signal.abort("disposed")
            await self.cancel(job_id)
        self._signals.clear()
        self._tasks.clear()
        self._sinks.clear()
        self._queued_runners.clear()
        # Any cleanup still pending belongs to a job that was not ``running``
        # (so ``cancel`` above skipped it) yet never entered its runner. Firing
        # them here is what makes dispose a complete teardown rather than one
        # that leaks whatever those jobs had already spawned.
        for job_id, cleanup in list(self._pending_cleanups.items()):
            del self._pending_cleanups[job_id]
            try:
                pending = cleanup()
                if pending is not None:
                    await pending
            except Exception:  # noqa: BLE001 — teardown must not fail a dispose
                logger.warning("job %s pre-start cleanup raised", job_id, exc_info=True)
        # Wake anything still parked on a job before dropping the events: a
        # waiter that outlives dispose must observe "settled" (cancel() set
        # each event on its way through) rather than sleeping to its deadline
        # against a manager that will never run again.
        for event in self._settled_events.values():
            event.set()

    # -- live output ---------------------------------------------------------

    def append_output(self, job_id: str, text: str) -> None:
        """Append live output to a job's rolling tail.

        Called from a job's own runner as bytes arrive. Unknown ids are
        ignored rather than raising: a runner draining a pipe must not be able
        to kill the job it is reporting for because the row was already swept
        by retention.
        """
        job = self.get(job_id)
        if job is None or not text:
            return
        job.output_seq += len(text)
        combined = job.output_tail + text
        # Drop from the FRONT past the cap: for a job that is still running the
        # recent end is the informative one (the current step, the error that
        # just landed), while the opening lines have usually already been read.
        job.output_tail = combined[-OUTPUT_TAIL_CHARS:]
        # The durable result arrives at settlement; this rolling observation
        # window is intentionally excluded from the resume projection.
        self._notify_transient_job_change()

    def read_output(self, job_id: str, since: int = 0) -> tuple[str, int, bool] | None:
        """``(text, seq, gap)`` for a peek, or ``None`` when the job is unknown.

        ``since`` is an ``output_seq`` value from a previous peek. The return
        is only what was appended after it, so polling a quiet job costs
        almost nothing and a caller's context grows by what is genuinely new
        rather than re-receiving the whole tail every time.

        ``gap`` reports that output between ``since`` and the returned text
        was evicted from the bounded tail before this peek read it — the
        caller has an incomplete record and is told so rather than being
        handed a contiguous-looking excerpt that silently skips a step.
        """
        job = self.get(job_id)
        if job is None:
            return None
        seq = job.output_seq
        if since >= seq:
            return "", seq, False
        available = len(job.output_tail)
        # How many chars back from the head the caller asked to resume.
        wanted = seq - max(since, 0)
        if wanted <= available:
            return job.output_tail[-wanted:], seq, False
        return job.output_tail, seq, True

    # -- internals ----------------------------------------------------------

    def _progress_fn(self, job_id: str) -> ProgressFn:
        def report(details: "str | Mapping[str, Any]") -> None:
            job = self._jobs.get(job_id)
            if job is not None:
                if isinstance(details, Mapping):
                    # Structured field(s): merge onto whatever is there, keeping
                    # any ``progress`` line already recorded. This is the channel
                    # a runner uses to hand a renderer/compaction a keyed value
                    # (bash's memory-kill peak/ceiling) rather than only text.
                    merged = dict(job.latest_details or {})
                    merged.update(details)
                    job.latest_details = merged
                else:
                    job.latest_details = {"progress": details}
                # THE stamp: a live timestamp beside the (transient) progress
                # string, so a surface can say how long a running job has been
                # silent. Set on EVERY report, before the notify below, so a
                # reader that observes the change also observes the stamp.
                #
                # DELIBERATELY LIVE-ONLY, NOT PERSISTED. The design's contested
                # option was to route one report per ``PROGRESS_PERSIST_S``
                # through the roster persist; that is a bounded reintroduction
                # of exactly what ``_notify_transient_job_change`` below warns
                # against, and it is refused by an existing pinned contract
                # (``test_task_notification_callers_classify_transient_and
                # _durable_mutations``: "only fields retained by the resume
                # projection schedule persistence"). So progress keeps its
                # transient path, and the DURABLE copy of this stamp is written
                # by the roster moves that already persist (register/start/
                # settle/cancel). Consequence, stated plainly: the live
                # surfaces (``jobs op='list'``, ``hub op='list'``) are exact,
                # while the sidecar's copy is "last progress at the last roster
                # move" — i.e. roughly lane start for a pure hang. That is the
                # documented fallback, not an oversight.
                job.last_progress_at = time.time()
                self._notify_transient_job_change()

        return report

    async def _run_job(
        self, job: AsyncJob, run: JobRunFn, signal: AbortSignal, progress: ProgressFn
    ) -> None:
        # S-23: detached background jobs must never inherit the parent turn's
        # Guard work-session ContextVars from copied asyncio task context.
        if "local_operator.guard.work_runtime" in sys.modules:
            _guard_rt = sys.modules.get("local_operator.guard.work_runtime")
            if _guard_rt is not None:
                _guard_rt.clear_detached_work_context()
        # FIRST statement, before any await: this is the fact "the runner
        # actually began", and everything that asks whether a job did work
        # reads it. Stamping it later would leave a window where the coroutine
        # is running and the row still says it never started.
        job.started_at = time.time()
        if job._bash_scope is not None:
            # cancel() marks the row cancelled and removes the task BEFORE
            # joining the runner. A concurrent dispose must not mistake that
            # window (or an interrupted join) for proof of a stop. A runner
            # cancelled before entry never sent a payload and owes no proof.
            self._unresolved_scopes.add(job.id)
        _qspans = getattr(self, "_guard_queue_spans", None)
        if _qspans is not None:
            _qentry = _qspans.pop(job.id, None)
            if _qentry is not None:
                try:
                    _qentry[0].end_span(_qentry[1])
                except Exception:  # noqa: BLE001
                    pass
        # Registration may already have been projected before this task gets
        # its first loop slice. The runner then awaits user work, so waiting
        # for its next progress/settle notification would freeze started_at.
        self._projection_revision.value += 1
        # The runner is now entered, so its own teardown (its ``finally``, its
        # CancelledError handler) is authoritative for the resources it owns.
        # Dropping the pre-start cleanup here is what keeps a cancel from
        # killing the same process twice through two different claimants.
        self._pending_cleanups.pop(job.id, None)
        try:
            result = await run(job.id, signal, progress)
            if self._on_file_completed is not None and job._file_source is not None:
                # FIRST native completion, before roster projection/delivery.
                # Frozen evidence is never recreated on wait/peek or restart.
                try:
                    await self._on_file_completed(job, job._file_source)
                except Exception:
                    logger.debug("native job file provenance unavailable", exc_info=True)
                finally:
                    job._file_source = None
            if job.status == "cancelled":
                return
            job.status = "completed"
            job.result_text = result if result is not None else ""
        except asyncio.CancelledError:
            job.status = "cancelled"
            self._settle(job)
            self._tasks.pop(job.id, None)
            self._sweep_due()
            self._notify_job_change(persist_roster=job.type == "task")
            return
        except Exception as exc:
            job.status = "failed"
            job.error_text = str(exc)
            logger.warning("background job %s failed", job.id, exc_info=True)
        self._settle(job)
        self._tasks.pop(job.id, None)
        # After the settle stamp, before delivery: a listener re-reading the
        # roster now sees the terminal status, and persisting here (rather than
        # only after delivery) means a crash between settle and delivery still
        # leaves the outcome on disk for the next resume.
        if job.type == "task":
            self._invalidate_accounting()
        self._notify_job_change(persist_roster=job.type == "task")
        self._deliveries_in_flight += 1
        try:
            await self._deliver(job)
        except Exception:
            # A raising sink must not become an unobserved task exception nor
            # skip the retention sweep (the task handle was already popped).
            logger.warning("delivery sink raised for job %s", job.id, exc_info=True)
        finally:
            self._deliveries_in_flight -= 1
            self._sweep_due()
            # The slot this job just freed belongs to the longest-waiting
            # parked job. Without this, a ``queued`` job sat forever as
            # ``running + queued`` (occupying neither a slot nor a clear
            # status): the task tool answered "waiting", the wait tool timed
            # out on "still running", and the band painted it as done. Order
            # is FIFO so the oldest request runs first.
            self._promote_oldest_queued()

    def _promote_oldest_queued(self) -> None:
        """Start the longest-waiting ``queued`` job now that a slot is free.

        Called after a running job settles (its slot is free). Idempotent and
        safe to call from anywhere: promotes at most one job, and only when
        the manager is under capacity — so a burst of completions promotes a
        matching burst of parked jobs without ever exceeding
        ``self._max_running``.
        """
        for job_id in self.queued_ids():
            if self.at_capacity():
                return
            self.start_queued(job_id)

    async def _deliver(self, job: AsyncJob) -> None:
        # ``_run_job`` always stores a string on completion, so the ``or ""``
        # is belt-and-braces: it keeps the sink's ``str`` contract total even
        # if a row is ever built or replayed without one.
        text = (job.result_text or "") if job.status == "completed" else (job.error_text or "")
        if job.registrant_id is not None:
            sink = self._sinks.get(job.registrant_id)
            if sink is None:
                # Dead-letter: never route an owned job to the fallback sink,
                # that would leak one agent's result into another's session.
                logger.warning(
                    "dead-lettering job %s: no live sink for registrant %s",
                    job.id,
                    job.registrant_id,
                )
                return
            await self._maybe_await(sink(job.id, text, job))
            return
        if self._on_job_complete is not None:
            await self._maybe_await(self._on_job_complete(job.id, text, job))

    def settled_event(self, job_id: str) -> asyncio.Event:
        """The event set when ``job_id`` settles, created on first request.

        Pre-set for a job that has ALREADY settled (including one this manager
        has never heard of, which cannot ever settle): a waiter that arrives
        after the transition must not block forever on news that already
        happened. This is the race the poll loop hid by re-reading status.
        """

        job = self.get(job_id)
        if job is None:
            # No row: nothing will ever settle this id, so hand back a pre-set
            # event WITHOUT storing it. Storing one would strand an entry that
            # no cleanup path can reach — ``_sweep_due`` only pops ids it finds
            # in ``self._jobs``, and this id is by definition not one of them.
            settled = asyncio.Event()
            settled.set()
            return settled
        job_id = job.id
        event = self._settled_events.get(job_id)
        if event is None:
            event = asyncio.Event()
            self._settled_events[job_id] = event
        if job.status != "running":
            event.set()
        return event

    def _settle(self, job: AsyncJob) -> None:
        """Record the settle timestamp on the status transition (idempotent).

        Also wakes every waiter. This is the ONE place a job becomes settled,
        which is why the notification belongs here rather than beside each of
        the three call sites: a future fourth transition would otherwise leave
        its waiters asleep until their deadline.
        """
        if job.settled_at is None:
            job.settled_at = time.time()
            # Settle before retention can erase the row. A lost acknowledgement
            # stays unresolved across dispose and sweeps, even on a failed job.
            if job._bash_scope is not None and job._bash_scope.stop in (
                "not started",
                "group signalled",
            ):
                self._unresolved_scopes.discard(job.id)
            # Same transition as the settle stamp: after this line retention may
            # erase the row immediately without erasing its financial history.
            self._record_settled_accounting(job)
            # Radient Guard task timing (slice L3): a no-op attribute read
            # unless a live ``task_time`` consent installed the sink; never raises.
            _guard_note_job_settled(job)
        event = self._settled_events.get(job.id)
        if event is not None:
            event.set()

    def _record_settled_accounting(self, job: AsyncJob) -> None:
        """Transfer one terminal subtree exactly once into manager ownership."""
        components = [*_usage_components(job.usage, job.model_label), *job.descendant_usage]
        if not job.prior_attempt_usage_owned:
            components.extend(job.prior_attempt_usage)
        child_manager = job.child_jobs
        if isinstance(child_manager, AsyncJobManager):
            components.extend(child_manager.accounting_components())
        for component in components:
            _merge_accounting_component(self._settled_accounting, component)
        unsubscribe = self._child_accounting_unsubscribes.pop(job.id, None)
        if unsubscribe is not None:
            unsubscribe()
        self._invalidate_accounting()

    def _sweep_due(self) -> None:
        """Drop settled jobs older than the retention window.

        Retention runs from ``settled_at`` (settle time), never
        ``start_time``: a job that ran longer than the window must still be
        observable for the full retention period after it settles.

        Driven from two kinds of call site, and it needs both. The settle/cancel
        paths sweep so a long-lived session's ledger stays bounded as work flows
        through it; :meth:`list` sweeps so the contract above holds for the LAST
        batch too, which has no later settle behind it (issue #524). Idempotent
        and total: a second call with nothing due does nothing.
        """
        now = time.time()
        for job_id in [
            job_id
            for job_id, job in self._jobs.items()
            # The predicate (including the ``restored``/``running`` exemptions
            # and why they exist) lives in :func:`retention_expired`, shared
            # with the readers that present a row without owning it.
            if retention_expired(job, self._retention_ms, now=now)
        ]:
            del self._jobs[job_id]
            self._signals.pop(job_id, None)
            self._tasks.pop(job_id, None)
            self._settled_events.pop(job_id, None)

    @staticmethod
    async def _maybe_await(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    # -- capacity bookkeeping ------------------------------------------------

    def queued_ids(self) -> list[str]:
        """Ids of jobs parked by ``register(..., queued=True)`` that have not
        been promoted yet, oldest first.

        A queued row holds no execution slot; promotion is automatic — the
        manager starts the longest-waiting parked job via
        ``_promote_oldest_queued`` whenever a running job settles and frees a
        slot (see ``_run_job``'s finalizer). This accessor is the bookkeeping
        half of that contract: the caller asks "who is waiting" exactly at a
        settle, and an empty list means nothing is owed.
        """
        waiting = [
            job
            for job in self._jobs.values()
            if job.status == "running" and job.queued and job.id in self._queued_runners
        ]
        return [job.id for job in sorted(waiting, key=lambda job: job.start_time)]
