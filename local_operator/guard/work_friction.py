"""Execution-scoped mistaken-block evidence. No transcript or draft can mint it.

A root is admitted once, before its first input is staged. Every delegation must
stay attached to that exact Python object through a live task edge. The issuing
loop, not a thread-local session id, owns all revision checks. Only settings
receipts survive process exit. Nothing here authorizes the blocked operation.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import stat
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from local_operator.guard import session_scope
from local_operator.guard import work_friction_consent as purpose
from local_operator.guard import work_friction_evidence as evidence
from local_operator.guard import work_friction_wire as wire
from local_operator.guard.local_checker import MAX_MESSAGES, _contains_credit_card
from local_operator.guard.work_friction_wire import require
from local_operator.guard.work_runtime import resolve_auto_work_destination
from local_operator.guard.work_scope import WorkScopeStore

_NO = "Not submitted."
_RESULT = {
    "submitted": "Submitted.",
    "already_submitted": "Already submitted.",
    "delivery_unknown": "Delivery unknown.",
    "pending": "Pending.",
    "failed": "Failed.",
}


@dataclass(frozen=True)
class Pin:
    base: purpose.Base
    team: str
    created: str
    generation: int
    grant: dict[str, Any]


def _stamp(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _objective_record(path: Path, coverage: evidence.Coverage) -> dict[str, Any] | None:
    # The normal resume readers intentionally salvage partial history. Here a
    # damaged, ambiguous or racing sidecar cannot be treated as an empty slot.
    try:
        before = _stamp(path)
    except FileNotFoundError:
        coverage.stamp(None)
        return None
    require(before[2] <= session_scope._MAX_TRANSCRIPT_BYTES)
    with path.open("rb") as stream:
        raw = stream.read(before[2] + 1)
    require(len(raw) == before[2] and _stamp(path) == before)
    record = json.loads(raw.decode("utf-8"), object_pairs_hook=wire._unique)
    require(isinstance(record, dict))
    coverage.stamp(before)
    return record


def _objectives(session: Any, coverage: evidence.Coverage) -> None:
    """Cover the live holder and its history, never a parsed system prompt."""
    from local_operator.resume import ATTACHMENT_SIDECAR_NAME, GOAL_SIDECAR_NAME
    from local_operator.session.goal import GOAL_HISTORY_MAX, GOAL_HISTORY_TEXT_CHARS

    holder = session._goal_state
    provider = session._system_blocks_provider
    source = getattr(provider, "objective_holder", None)
    require(source is None or source is holder)
    require(not holder.unrecorded_input and not holder.run_brief)
    history = session.goal_history
    # At either display limit a clipped suffix or evicted entry is unknowable.
    require(len(history) < GOAL_HISTORY_MAX)
    for entry in history:
        require(len(entry["text"]) < GOAL_HISTORY_TEXT_CHARS)
        require(evidence.work_request(entry["text"]))
        coverage.include((entry["text"], entry["reason"]))
    for text in (holder.text, getattr(provider, "standing_instructions", "")):
        require(isinstance(text, str))
        if text:
            coverage.include(text)
            require(evidence.work_request(text))
    # An identical re-arm and a clear/re-arm are still new revisions. Check
    # both the in-process state and independent writers before each handoff.
    coverage.stamp((holder.token, holder.vacant_revision, holder.status, history))
    directory = session._transcript.directory
    attachment = _objective_record(directory / ATTACHMENT_SIDECAR_NAME, coverage)
    if attachment is not None:
        require(attachment.get("goal", "") == holder.text)
    record = _objective_record(directory / GOAL_SIDECAR_NAME, coverage)
    if record is None:
        require(not history and not holder.status)
        require(not holder.text or attachment is not None)
    else:
        require(
            record["goal"] == holder.text
            and record["status"] == holder.status
            and record["token"] == holder.token
            and record["history"] == history
        )


def _authority(session: Any, parent: Any = None) -> tuple[Pin, Any]:
    from local_operator.guardrails.provenance import session_lineage
    from local_operator.network.move_team import recorded_team_restore_id
    from local_operator.resume import read_session_attachment_evidence
    from local_operator.teams import TeamRegistry

    root, sid = Path(session._config_dir), session._session_id
    transcript = session._transcript
    directory = root / "sessions" / sid
    require(
        transcript.directory == directory
        and transcript._writer_lock_held
        and transcript._sole_writer()
    )
    require(
        not session._disposed
        and not session._abort_requested
        and not session._detached_team
        and not session._unresolved_team
    )
    require(re.fullmatch(r"[A-Za-z0-9_-]+", sid))
    lineage, owner = session_lineage(sid, state_root=root, strict=True)
    team = session.active_team
    binding = session_scope.read_work_binding(root, sid)
    if os.path.lexists(directory / session_scope.WORK_SCOPE_FILENAME):
        require(binding and binding.share_state == "eligible")
    if parent is None:
        require(
            owner and lineage == [sid] and not session._job_id and not session._parent_session_id
        )
        if team:
            attachment = read_session_attachment_evidence(directory)
            require(attachment and recorded_team_restore_id(directory, attachment.team) == team.id)
        else:
            require(binding)
    else:
        # Subagent Sessions intentionally have no attachment.json. The host
        # holds the target and the parent owns the live child-manager lease.
        require(not owner and lineage[1:] == parent.lineage)
        require(
            session._parent_session_id == parent.sid
            and session._origin_parent_session_id == parent.sid
        )
        require(session._parent_session_ref() is parent.session() and team and session._job_id)
        require(session._team_lineage and set(session._team_lineage) == {team.id})
        job = parent.session().jobs.get(session._job_id)
        require(
            job
            and job.status == "running"
            and job.type == "task"
            and job.child_jobs is session.jobs
        )
    if not team and binding is None:
        raise wire.Refused
    team_id = team.id if binding is None else binding.team_id
    require(not team or team.id == team_id)
    destination = resolve_auto_work_destination(root, sid, team_id)
    if destination is None:
        raise wire.Refused
    live = TeamRegistry(root).get_team(team_id)
    require(live.id == team_id and (not team or live.created_date == team.created_date))
    bound = purpose.base(root, destination.tenant_id)
    require(destination.account_id == bound.account and destination.install_id == bound.install)
    if binding:
        require(
            binding.session_id == sid
            and binding.team_id == team_id
            and binding.account_id == bound.account
            and binding.install_id == bound.install
            and binding.tenant_id == bound.tenant
            and binding.policy_gen == destination.policy_gen
        )
    config = WorkScopeStore(root).local_checker_config()
    # An explicitly required second stage cannot be silently replaced with a
    # weaker decision, and this path must never contact even a loopback model.
    require(not config.strict_mode and not config.ollama_url and not config.model)
    pin = Pin(
        bound,
        team_id,
        str(live.created_date),
        destination.policy_gen,
        purpose.granted(bound),
    )
    return pin, binding


@dataclass(eq=False)
class Incident:
    producer: Node
    invocation: str
    proof: evidence.Basis
    event: str = field(default_factory=lambda: secrets.token_hex(16))
    day: str = field(default_factory=wire.day)
    corrected: bool = False
    status: str = ""
    retryable: bool = True


@dataclass(eq=False)
class Node:
    owner: weakref.ReferenceType[Any]
    sid: str
    family: Family
    parent: Node | None
    binding: Any
    job_id: str | None
    lineage: list[str]
    writer: Any
    turn: object | None = None
    streaming: bool = False
    # All blocks count toward ambiguity, including ones we could not bind.
    recent: str = ""
    ambiguous: bool = False
    source: tuple[int, int, float] | None = None
    unsubscribe: Callable[[], None] | None = None

    def committed(self, rows: tuple[Any, ...], source: tuple[int, int, float]) -> None:
        # The writer publishes the identity of its fsynced descriptor. A
        # replacement file or another writer isn't this transcript's history.
        self.source = source
        self.family.generation += 1

    def session(self) -> Any:
        session = self.owner()
        if session is None:
            raise wire.Refused
        return session

    def ancestors(self) -> list[Node]:
        return [self, *self.parent.ancestors()] if self.parent else [self]

    def verify(self) -> Any:
        session = self.session()
        require(session._session_id == self.sid and session._job_id == self.job_id)
        require(session._work_friction is self and session._transcript is self.writer)
        try:
            require(_authority(session, self.parent) == (self.family.pin, self.binding))
        except Exception:
            self.family.invalidate()
            raise
        return session


@dataclass(eq=False)
class Family:
    pin: Pin
    loop: asyncio.AbstractEventLoop
    nodes: dict[str, Node] = field(default_factory=dict)
    incidents: dict[str, Incident] = field(default_factory=dict)
    generation: int = 0
    excluded: bool = False

    def invalidate(self) -> None:
        self.excluded = True
        self.incidents.clear()
        for node in self.nodes.values():
            if node.unsubscribe is not None:
                node.unsubscribe()
                node.unsubscribe = None

    def check(self) -> tuple[int, bytes]:
        require(not self.excluded and asyncio.get_running_loop() is self.loop)
        coverage = evidence.Coverage(team=self.pin.team)
        revision = self.generation
        for node in self.nodes.values():
            session = node.verify()
            try:
                _objectives(session, coverage)
            except Exception:
                # Missing history cannot be repaired by replacing or clearing
                # the goal after a refusal, in this node or any descendant.
                self.invalidate()
                raise
            writer = node.writer
            require(not node.streaming and not writer._lock.locked())
            require(session._steering_queue.empty() and not session._continuation_queue)
            require(not session._context.one_turn_secret_leases and not writer._history_generation)
            before = _stamp(writer.path)
            require(before[2] <= session_scope._MAX_TRANSCRIPT_BYTES)
            source = writer.path.stat()
            require(node.source == (source.st_ino, source.st_size, source.st_mtime))
            rows, binary = session_scope.load_bounded_session_messages(self.pin.base.root, node.sid)
            require(rows is not None and not binary)
            coverage.stamp(before)
            coverage.include(session._context.system_blocks)
            # Check all resident and not-yet-staged rows as well as the bounded
            # archive-aware view, including tool arguments and nested metadata.
            # Never use a truncated or compacted suffix as a complete root.
            job = node.parent.session().jobs.get(node.job_id) if node.parent else None

            def admission(message_id: str) -> Any:
                return job if job and message_id == job.launch_message_id else None

            coverage.begin_history()
            for entry in writer.iter_entries():
                if entry.type == "message":
                    coverage.message(entry.payload, launch=admission(entry.id), entry_id=entry.id)
                else:
                    require(entry.type == "custom" and not entry.payload.get("attachments"))
                    coverage.journal_metadata(entry.payload)
            for row in rows or ():
                coverage.include(row)
            coverage.begin_history()
            for message in session._context.messages:
                # Same id does not imply same content: the loop may replace a
                # provider row before the journal catches up.
                coverage.message(
                    message.model_dump(mode="json", exclude_defaults=True),
                    launch=admission(message.id),
                )
            require(before == _stamp(writer.path))
            live_jobs = set()
            for job in session.jobs.list():
                if job.type == "task":
                    child = next(
                        (n for n in self.nodes.values() if n.parent is node and n.job_id == job.id),
                        None,
                    )
                    require(
                        child and job.child_jobs is child.session().jobs and job.status == "running"
                    )
                    # Check even a newly registered delegation whose first
                    # journal row has not yet reached the content view.
                    require(evidence.work_request(job.prompt))
                    coverage.include((job.prompt, job.effective_prompt))
                    live_jobs.add(job.id)
                else:
                    require(job.status != "running")
            require(live_jobs == {n.job_id for n in self.nodes.values() if n.parent is node})
        require(self.generation == revision and not self.excluded)
        return revision, coverage.revision()


def begin(session: Any) -> None:
    """Called before initial admission; a missed start is permanent for this root."""
    if hasattr(session, "_work_friction"):
        changed(session)
        return
    session._work_friction = None
    parent = None
    try:
        if session._parent_session_ref is not None:
            parent = session._parent_session_ref()._work_friction
            require(parent and not parent.family.excluded)
        elif not (Path(session._config_dir) / "guard" / "work_false_positive.sqlite3").is_file():
            return
        # Even an otherwise empty fork can carry an older objective in an
        # inherited prefix. Such content predates this live chain's proof.
        require(not session._context.messages and not session._context.system_blocks)
        require(parent is not None or not session._origin_parent_session_id)
        require(
            all(
                row.type == "custom"
                and row.payload.get("custom_type") not in {"system_prefix", "session_state"}
                for row in session._transcript.iter_entries()
            )
        )
        pin, binding = _authority(session, parent)
        loop = asyncio.get_running_loop()
        family = parent.family if parent else Family(pin, loop)
        require(
            family.loop is loop and family.pin == pin and session._session_id not in family.nodes
        )
        lineage = [session._session_id, *(parent.lineage if parent else ())]
        node = Node(
            weakref.ref(session),
            session._session_id,
            family,
            parent,
            binding,
            session._job_id,
            lineage,
            session._transcript,
        )
        require(len(family.nodes) < MAX_MESSAGES)
        node.unsubscribe = session._transcript.subscribe_commits(node.committed)
        family.nodes[node.sid] = node
        family.generation += 1
        session._work_friction = node
    except Exception:
        if parent:
            parent.family.invalidate()


def bind_turn(session: Any) -> None:
    node = getattr(session, "_work_friction", None)
    if node and not node.family.excluded:
        node.turn = object()
        node.streaming = False
        node.family.generation += 1
        session._context.tool_context._work_friction = (node, node.turn)


def end_turn(session: Any) -> None:
    node = getattr(session, "_work_friction", None)
    if node:
        node.turn = None
        node.family.generation += 1
        if session._abort_requested:
            node.family.invalidate()


def changed(session: Any, *, streaming: bool | None = None, exclude: bool = False) -> None:
    node = getattr(session, "_work_friction", None)
    if node:
        node.family.generation += 1
        if streaming is not None:
            node.streaming = streaming
        if exclude:
            node.family.invalidate()


def member_correction(session: Any, text: str) -> None:
    """Only called at direct local composer admission, never reconstruction."""
    node = getattr(session, "_work_friction", None)
    if not node or node.parent or node.family.excluded:
        return
    from local_operator.guard.surface import served_host_can_answer

    selector = evidence.correction(text)
    if selector == "recent":
        selector = node.recent if not node.ambiguous else ""
    # An intervening message consumes the deictic reference, even if it is
    # not a correction. Only a direct owner admission calls this function.
    node.recent = ""
    node.ambiguous = False
    if selector and served_host_can_answer():
        incident = node.family.incidents.get(selector)
        if incident and node in incident.producer.ancestors():
            # A named selector may identify a still-live delegate. A bare
            # “that” only refers to the owner's own unambiguous block.
            try:
                for ancestor in incident.producer.ancestors():
                    ancestor.verify()
            except Exception:
                return
            incident.corrected = True


def _owner(context: Any) -> Node:
    node, token = context._work_friction
    require(node.turn is token and token is not None and context.session_id == node.sid)
    session = node.verify()
    require(session._context.tool_context is context and session._is_streaming)
    require(tuple(context.ancestor_session_ids) == tuple(node.lineage[1:]))
    gate = context.request_approval
    if gate is not None:
        accepts = getattr(gate, "guard_friction_allowed", None)
        require(callable(accepts) and accepts() is True)
    return node


def capture(context: Any, item: Any, outcome: Any) -> str:
    """The selector is unconditional; no organization or eligibility oracle."""
    # The selector becomes ordinary text in both the block and the next tool
    # call. Sample uniformly from scan-safe hex *before* publishing it; never
    # exempt even an exact selector from inspection of messages or arguments.
    selector = secrets.token_hex(16)
    while _contains_credit_card(selector):
        selector = secrets.token_hex(16)
    try:
        if context is None or context._work_friction is None:
            return selector
        node = _owner(context)
        node.ambiguous |= bool(node.recent)
        node.recent = selector
        for ancestor in node.ancestors()[1:]:
            ancestor.ambiguous = True
        proof = evidence.basis(item.tool, item.args, outcome)
        if proof and item.call.id and len(node.family.incidents) < MAX_MESSAGES:
            node.family.check()
            node.family.incidents[selector] = Incident(node, item.call.id, proof)
    except Exception:
        # Guard enforcement and its original refusal always win.
        pass
    return selector


def _check(context: Any, selector: str, incident: Incident) -> tuple[int, bytes]:
    node = _owner(context)
    require(node.family.incidents.get(selector) is incident)
    require(node in incident.producer.ancestors() or incident.producer in node.ancestors())
    require(incident.proof == "independent" or incident.corrected)
    return node.family.check()


async def submit(context: Any, selector: str) -> str:
    """One explicit tool invocation = at most one attempt, never a background retry."""
    try:
        node = _owner(context)
        family = node.family
        incident = family.incidents[selector]
        revision = _check(context, selector, incident)
        if incident.status in ("submitted", "already_submitted"):
            return _RESULT["already_submitted"]
        if not incident.retryable or incident.status == "pending":
            return _RESULT.get(incident.status, _NO)
        if incident.day != wire.day():
            incident.retryable = False
            if incident.status == "delivery_unknown":
                return _RESULT[incident.status]
            incident.status = "expired"
            await asyncio.to_thread(
                purpose.remember,
                family.pin.base,
                family.pin.grant,
                wire.Delivery("expired", incident.day),
            )
            return _NO
        uncertain = incident.status == "delivery_unknown"
        incident.status = "pending"
    except Exception:
        return _NO
    pin = family.pin
    bound = pin.base
    cancelled = handed_off = False

    def attempt() -> wire.Delivery:
        def handoff(send: Callable[[], None], *, incident_write: bool = False) -> None:
            # The event loop is the single in-memory writer. Do the final check
            # and socket handoff in one non-yielding callback after signing and
            # connecting, *not* on a worker racing the next message or child.
            async def on_owner() -> None:
                nonlocal handed_off
                with purpose.fence(bound):
                    require(not cancelled and incident.day == wire.day())
                    require(revision == _check(context, selector, incident))
                    if incident_write:
                        handed_off = True
                    send()

            asyncio.run_coroutine_threadsafe(on_owner(), family.loop).result()

        try:
            info = bound.status(handoff)
            require(info["active"] and info.get("receipt") == pin.grant)
            # Recheck after remote I/O even before preparing a fresh signature.
            handoff(lambda: None)
        except (wire.Unknown, OSError):
            # A transient status failure tells us nothing about an earlier
            # write. A later invocation must start with a fresh preflight.
            return wire.Delivery("failed", incident.day)
        except Exception:
            return wire.Delivery("refused", incident.day)
        try:
            return wire.report(
                bound.root,
                bound.account,
                pin.grant,
                incident.event,
                incident.day,
                lambda send: handoff(send, incident_write=True),
            )
        except wire.Quota:
            return wire.Delivery("quota", incident.day)
        except wire.Unknown:
            return wire.Delivery("delivery_unknown", incident.day)
        except wire.Refused:
            return wire.Delivery("refused", incident.day)
        except Exception:
            return wire.Delivery("delivery_unknown" if handed_off else "failed", incident.day)

    async def remember(result: wire.Delivery) -> None:
        try:
            await asyncio.to_thread(purpose.remember, bound, pin.grant, result)
        except Exception:
            pass  # A local receipt failure cannot undo a verified server commit.

    with purpose.sending(bound, pin.grant):
        try:
            result = await asyncio.to_thread(attempt)
            # Terminal refusals stop further attempts but cannot establish
            # whether an earlier POST committed. Only a bound receipt can.
            incident.retryable = result.status in ("failed", "delivery_unknown")
            if uncertain and not result.receipt_id:
                result = wire.Delivery("delivery_unknown", incident.day)
            incident.status = result.status
            await remember(result)
            if result.status == "failed" and not handed_off:
                return _NO
            return _RESULT.get(result.status, _NO)
        finally:
            cancelled = True
            if incident.status == "pending":
                incident.status = "delivery_unknown" if uncertain or handed_off else "refused"
                incident.retryable = incident.status == "delivery_unknown"
                await remember(wire.Delivery(incident.status, incident.day))
