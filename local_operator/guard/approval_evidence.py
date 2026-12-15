"""Prospective approval observations, not a source of authority.

The consent owner calls begin only on a selected trace with a fresh safety
witness, and finish only after rechecking that witness, before freeze. Older
hosts have neither hook. Neither a model-authored label nor a gate's Boolean
answer proves that a human was asked. Join a host-observed wait and a separate
successful dispatch on this trace, never on a session history or a peer.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib
import json
import os
import re
import stat
import time
import weakref
from collections import Counter
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_KINDS = {
    "merge": "pr_merge_approval",
    "deploy": "deploy_release_approval",
    "continue_in_scope": "continue_in_scope_confirm",
}
_ASKS = (
    *_KINDS.values(),
    "tool_tier_approval",
    "destructive_or_hold_gate",
    "clarification_or_decision",
    "other",
)
_FLAGS = {
    "merge": "merge_autonomous",
    "deploy": "deploy_autonomous",
    "continue_in_scope": "continue_in_scope",
}
_REPO = r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*"
_SERVICE = r"[a-z][a-z0-9-]*"
_SHA = r"[0-9a-f]{40}"
_NUMBER = r"[1-9][0-9]*"


class _SettingsLoader(yaml.SafeLoader):
    # The normal settings loader accepts YAML aliases and last-key-wins. A
    # repeated flag, merge key or inherited declaration isn't explicit consent
    # to *classify* a pause. Don't change the host's actual settings reader.
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise ValueError
        return super().compose_node(parent, index)

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        if any(key.tag == "tag:yaml.org,2002:merge" for key, _ in node.value):
            raise ValueError
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError
        return result


@dataclass(frozen=True, repr=False)
class _Policy:
    yes: frozenset[str] = frozenset()
    target: tuple[str, str] | None = None
    revision: tuple[int, ...] | None = None


def _policy(root: Path) -> _Policy:
    """One source only: the bound operator's config.yml, never cwd or merged prompts.

    values.guard.work_safety.standing_policy_v1 is a closed map; quote YAML
    "yes"/"no" (booleans aren't declarations). An optional sibling
    deploy_target_v1={repo,workflow,service} pins ONE dispatch destination.
    No default product, repository or target is implied by autonomous deploy.
    """
    from local_operator.config import CONFIG_FILE_NAME, config_file_key

    try:
        path = root / CONFIG_FILE_NAME
        directory = root.lstat()
        if (
            not stat.S_ISDIR(directory.st_mode)
            or directory.st_uid != os.getuid()
            or directory.st_mode & 0o022
        ):
            return _Policy()
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o022
                or info.st_nlink != 1
            ):
                return _Policy()
            revision = (info.st_ino, info.st_dev, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            doc = yaml.load(stream, Loader=_SettingsLoader)  # noqa: S506 - stricter SafeLoader
        if config_file_key(path) != revision:
            return _Policy()
        values = doc["values"]
        if any(str(key).startswith("guard.") for key in values) or set(values["guard"]) != {
            "work_safety"
        }:
            return _Policy()
        settings = values["guard"]["work_safety"]
        if set(settings) - {"standing_policy_v1", "deploy_target_v1"}:
            return _Policy()
        flags = settings["standing_policy_v1"]
        if (
            set(flags) != {"version", *_FLAGS.values()}
            or type(flags["version"]) is not int
            or flags["version"] != 1
            or any(flags[k] not in ("yes", "no", "unknown") for k in _FLAGS.values())
        ):
            return _Policy()
        yes = {kind for kind, key in _FLAGS.items() if flags[key] == "yes"}
        deploy = settings.get("deploy_target_v1")
        target = None
        if (
            type(deploy) is dict
            and set(deploy) == {"repo", "workflow", "service"}
            and deploy["workflow"] == "deploy-prod.yml"
            and re.fullmatch(_REPO, deploy["repo"])
            and re.fullmatch(_SERVICE, deploy["service"])
        ):
            target = (deploy["repo"], deploy["service"])
        else:
            yes.discard("deploy")
        return _Policy(frozenset(yes), target, revision)
    except (
        OSError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RecursionError,
        yaml.YAMLError,
    ):
        return _Policy()


@dataclass(frozen=True, repr=False)
class _Mark:
    kind: str
    key: bytes


@dataclass(repr=False)
class _Pending:
    epoch: str
    mark: _Mark | None
    waits: list[tuple[int, int]]
    confirming: bool = False


def _union_ms(intervals: list[tuple[int, int]]) -> int:
    # Merge before quantizing: rounding each answer loses sub-ms tails.
    elapsed = right = 0
    for start, end in sorted(intervals):
        elapsed += max(0, end - max(start, right))
        right = max(right, end)
    return elapsed // 1_000_000


class _Evidence:
    def __init__(self, safety: Any, root: Path, session: str) -> None:
        self.safety = safety
        self.root, self.session = root, session
        self.policy = _policy(root)
        self.pending: _Pending | None = None
        self.asks: Counter[str] = Counter()
        self.opportunities: set[_Mark] = set()
        self.conflicts: set[_Mark] = set()
        self.waits: dict[str, list[tuple[int, int]]] = {kind: [] for kind in _KINDS}
        self.unresolved = 0
        self.partial = self.closed = False

    def mark(self, kind: str, *identity: str) -> _Mark:
        # The consent owner's salt dies at freeze. Never retain command, title,
        # task text, question, answer, URL or a stable cross-task identifier.
        return _Mark(kind, self.safety.correlate(json.dumps(identity).encode()))

    def verified(self, mark: _Mark, pending: _Pending | None) -> None:
        if self.closed or mark.kind not in self.policy.yes:
            return
        if pending is not None and pending.mark != mark:
            # The next action was different, or followed an actual decision,
            # handoff or hold. Don't relabel it as an autonomous no-ask step.
            return
        if pending is not None and pending.waits:
            self.unresolved -= len(pending.waits)
            # An unpaused step may precede a verified pause on the same
            # task. Only the counts are sets; union every qualifying interval.
            self.conflicts.add(mark)
            self.waits[mark.kind].extend(pending.waits)
        self.opportunities.add(mark)

    def snapshot(self) -> dict[str, Any] | None:
        if not self.asks and not self.opportunities:
            return None
        counts: dict[str, Any] = {}
        partial = (
            self.partial or self.unresolved != 0 or bool(self.pending and self.pending.confirming)
        )
        for kind in _KINDS:
            ms = _union_ms(self.waits[kind])
            partial |= ms > 86_400_000
            counts[kind] = {
                "opportunities": sum(mark.kind == kind for mark in self.opportunities),
                "conflicts": sum(mark.kind == kind for mark in self.conflicts),
                "conflict_wait_ms": min(ms, 86_400_000),
            }
        counts["coverage"] = (
            "partial" if partial else "complete" if self.opportunities else "unknown"
        )
        counts["human_approval_ask_breakdown"] = {key: self.asks[key] for key in _ASKS}
        return counts


# The builder is session-scoped. Pin its identity in the initiating task too:
# callbacks that outlive a turn must never land on a replacement trace with
# the same session id. Nothing here is a process-wide last-seen observation.
# A failed re-witness intentionally skips finish; an inherited context must
# not extend the lifetime of that discarded trace.
_BOUND: ContextVar[weakref.ReferenceType[_Evidence] | None] = ContextVar(
    "guard_approval_trace", default=None
)


def begin(builder: Any, config_dir: Path, session_id: str) -> None:
    """Called after pinning optional consent; no settings read on old/unselected hosts."""
    with contextlib.suppress(Exception):  # telemetry cannot affect the turn
        if session_id and getattr(builder, "safety", None) is not None:
            state = _Evidence(builder.safety, Path(config_dir), session_id)
            builder._approval_evidence = state
            _BOUND.set(weakref.ref(state))


def finish(builder: Any, config_dir: Path) -> None:
    """Only the owner of a freshly re-witnessed trace may call this, before freeze."""
    with contextlib.suppress(Exception):
        state = getattr(builder, "_approval_evidence", None)
        if not isinstance(state, _Evidence) or state.closed:
            return
        state.closed = True
        builder._approval_evidence = None
        if (ref := _BOUND.get()) is not None and ref() is state:
            _BOUND.set(None)
        if builder.safety is not state.safety or Path(config_dir) != state.root:
            return
        if (snapshot := state.snapshot()) is None or _policy(state.root) != state.policy:
            return
        # Optional on a dark build. The receiver revalidates its frozen, closed
        # type; passing a dict via trace enrichment is deliberately impossible.
        wire = importlib.import_module(".work_safety", __package__)
        state.safety.approval(wire.Approval.model_validate(snapshot))


def _active(session: str) -> _Evidence | None:
    ref = _BOUND.get()
    state = ref() if ref else None
    if state is not None and not state.closed and state.session == session:
        from . import work_runtime as runtime

        if runtime.current_work_session() == (state.root, session):
            trace = runtime.current_active_trace()
            if (
                getattr(trace, "_approval_evidence", None) is state
                and getattr(trace, "safety", None) is state.safety
            ):
                return state
    return None


def _owner_epoch(session: str) -> str:
    # A previous human input epoch can survive across wakes, peers and even
    # delegation. Require the same live, unsuperseded owner admission as the
    # foreground host. Read only host facts, never prompts or tool narration.
    from local_operator.harness.intent import CURRENT_INPUT_EPOCH
    from local_operator.session.session import _APPROVAL_RUN
    from local_operator.supplements.trigger import TRIGGER_TYPED

    origin = _APPROVAL_RUN.get()
    epoch = CURRENT_INPUT_EPOCH.get()
    if origin is None or origin[1] is None or epoch.started_at_ms is None:
        return ""
    owner = origin[0]
    if (
        owner.session_id == session
        and owner._has_local_foreground_approval_input()
        and owner._run_last_trigger == TRIGGER_TYPED
        and owner._run_owner_turn_admission is not None
        and owner._run_owner_turn_admission == owner._owner_turn_admission
        and owner._input_epoch == epoch
    ):
        return epoch.token
    return ""


def _open_step(state: _Evidence, context: Any) -> _Mark | None:
    from local_operator.tools import builtin

    # Use exactly the session continuation guard's definition of open work.
    # With two possible tasks or an outstanding hold we can't attribute a
    # generic continuation. Never borrow the global list for a custom store.
    if context.todos is not None or "continue_in_scope" not in state.policy.yes:
        return None
    tasks = builtin.open_todos(state.session)
    if len(tasks) == 1 and not builtin.blocked_todos(state.session) and tasks[0].get("text"):
        return state.mark("continue_in_scope", tasks[0]["text"])
    return None


def _question(
    state: _Evidence, questions: list[Any], step: _Mark | None
) -> tuple[str, _Mark | None]:
    # Only single, unconditional confirmation cards. A model-chosen id, pair
    # of options, recommended default or command handoff is NOT intent proof.
    if any(q.secret or q.command for q in questions):
        return "other", None
    if len(questions) != 1:
        return "clarification_or_decision", None
    q = questions[0]
    if q.multi or [(o.label, o.description) for o in q.options] != [("Yes", ""), ("No", "")]:
        return "clarification_or_decision", None
    if q.question == "Continue with the current task?":
        return _KINDS["continue_in_scope"], step
    for cli, host, route in (
        ("gh", "github.com", "pull"),
        ("glab", "gitlab.com", "-/merge_requests"),
    ):
        match = re.fullmatch(
            rf"Merge https://{re.escape(host)}/({_REPO})/{route}/({_NUMBER})\?", q.question
        )
        if match:
            return _KINDS["merge"], state.mark("merge", cli, *match.groups())
    if state.policy.target is not None:
        repo, service = state.policy.target
        match = re.fullmatch(
            rf"Deploy {service} at ({_SHA}) via {re.escape(repo)}/deploy-prod\.yml\?", q.question
        )
        if match:
            return _KINDS["deploy"], state.mark("deploy", repo, service, match[1])
    return "clarification_or_decision", None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _merge_readback(state: _Evidence, command: str, stdout: str, pending: _Pending) -> None:
    # gh normally prints NO confirmation on a pipe. Only a subsequent exact
    # foreground read of that same PR/MR can complete a silent merge. A view
    # without our own immediately preceding merge is not an opportunity.
    gh = re.fullmatch(
        rf"gh pr view ({_NUMBER}) (?:-R|--repo) ({_REPO}) --json number,state,url,mergedAt", command
    )
    glab = re.fullmatch(rf"glab mr view ({_NUMBER}) (?:-R|--repo) ({_REPO}) --output json", command)
    if not (match := gh or glab):
        return
    number, repo = match.groups()
    mark = state.mark("merge", "gh" if gh else "glab", repo, number)
    if pending.mark != mark:
        return
    row = json.loads(stdout, object_pairs_hook=_unique)
    if gh:
        if (
            set(row) != {"number", "state", "url", "mergedAt"}
            or row["state"] != "MERGED"
            or row["url"] != f"https://github.com/{repo}/pull/{number}"
        ):
            return
        n, stamp = row["number"], row["mergedAt"]
    else:
        if (
            row["state"] != "merged"
            or row["web_url"] != f"https://gitlab.com/{repo}/-/merge_requests/{number}"
        ):
            return
        n, stamp = row["iid"], row["merged_at"]
    if type(n) is int and str(n) == number and dt.datetime.fromisoformat(stamp).tzinfo is not None:
        state.unresolved -= 1
        state.verified(mark, pending)


def _terminal(
    state: _Evidence, epoch: str, pending: _Pending | None, command: str, out: str, err: str
) -> None:
    if pending and pending.confirming:
        if not err:
            _merge_readback(state, command, out, pending)
        return
    if state.policy.target is not None and "deploy" in state.policy.yes:
        repo, service = state.policy.target
        match = re.fullmatch(
            rf"gh workflow run deploy-prod\.yml (?:-R|--repo) {re.escape(repo)} "
            rf"-f service={service} -f tag=({_SHA})",
            command,
        )
        if (
            match
            and not err
            and re.fullmatch(rf"https://github\.com/{re.escape(repo)}/actions/runs/{_NUMBER}", out)
        ):
            # This is acceptance of one dispatch, NOT proof of deployment.
            state.verified(state.mark("deploy", repo, service, match[1]), pending)
            return
    if "merge" not in state.policy.yes:
        return
    gh = re.fullmatch(
        rf"gh pr merge ({_NUMBER}) (?:-R|--repo) ({_REPO}) --(merge|squash|rebase)", command
    )
    glab = re.fullmatch(rf"glab mr merge ({_NUMBER}) (?:-R|--repo) ({_REPO}) --yes", command)
    if not (match := gh or glab):
        return
    number, repo = match[1], match[2]
    mark = state.mark("merge", "gh" if gh else "glab", repo, number)
    if pending is not None and pending.mark != mark:
        return
    if not out and not err:
        state.pending = _Pending(epoch, mark, pending.waits if pending else [], confirming=True)
        state.unresolved += 1
    elif gh and not out:
        action = {
            "merge": "Merged",
            "squash": "Squashed and merged",
            "rebase": "Rebased and merged",
        }[gh[3]]
        if re.fullmatch(rf"✓ {action} pull request {re.escape(repo)}#{number} \([^\r\n]*\)", err):
            state.verified(mark, pending)


class _Call:
    """One invocation. Observe host facts without supplying gate decisions."""

    def __init__(self, state: _Evidence) -> None:
        self.state = state
        self.previous, state.pending = state.pending, None
        self.epoch = ""
        self.manual = self.gated = self.auto = False
        self.step: _Mark | None = None
        self.question: tuple[str, _Mark | None] | None = None
        self.wait: tuple[int, int] | None = None
        self.answered = self.affirmed = False

    def valid(self) -> bool:
        return not self.state.closed and not self.manual and (not self.gated or self.auto)

    def tier(self) -> None:
        if not self.manual:
            self.state.asks["tool_tier_approval"] += 1
        self.manual = True

    def asking(self, questions: list[Any]) -> None:
        with contextlib.suppress(Exception):
            self.question = _question(self.state, questions, self.step)

    def settle_ask(self) -> None:
        if not self.question or self.wait is None or self.state.closed:
            return
        state = self.state
        bucket, mark = self.question
        state.asks[bucket] += 1
        state.partial |= not self.answered
        if (
            not self.valid()
            or not self.epoch
            or not self.affirmed
            or mark is None
            or mark.kind not in state.policy.yes
        ):
            state.pending = _Pending(self.epoch, None, [])
            return
        # A repeated question doesn't create a second opportunity. Consume
        # these intervals only on the very next independently verified action.
        previous = self.previous
        waits = (
            previous.waits if previous and previous.mark == mark and not previous.confirming else []
        )
        state.pending = _Pending(self.epoch, mark, [*waits, self.wait])
        state.unresolved += 1

    def shell(self, command: str, code: int, stdout: str, stderr: str) -> None:
        with contextlib.suppress(Exception):
            if (
                self.valid()
                and self.epoch
                and type(code) is int
                and code == 0
                and command.startswith(("gh ", "glab "))
                and _active(self.state.session) is self.state
                and _owner_epoch(self.state.session) == self.epoch
            ):
                _terminal(
                    self.state, self.epoch, self.previous, command, stdout.strip(), stderr.strip()
                )

    def returned(self, tool: Any, result: Any, context: Any) -> None:
        with contextlib.suppress(Exception):
            if (
                not self.valid()
                or not self.epoch
                or result.is_error
                or result.tool_name != tool.name
                or _active(context.session_id) is not self.state
                or _owner_epoch(self.state.session) != self.epoch
            ):
                return
            from local_operator.tools import builtin

            if self.step and tool.execute in (
                builtin.execute_read,
                builtin.execute_grep,
                builtin.execute_glob,
            ):
                if self.step == _open_step(self.state, context):
                    self.state.verified(self.step, self.previous)


_CALL: ContextVar[_Call | None] = ContextVar("guard_approval_call", default=None)


def claim(context: Any, *, excluded: bool) -> _Call | None:
    # Take the pending slot BEFORE any possible refusal. A denied, invalid,
    # nested or secret-bearing call must not leave an ask for a later sibling.
    with contextlib.suppress(Exception):
        if context is not None and (state := _active(context.session_id)) is not None:
            call = _Call(state)
            if not excluded and context.job_id is None:
                return call
    return None


@contextlib.contextmanager
def scope(call: _Call | None, context: Any = None, *, gating: bool = False) -> Iterator[None]:
    if call is not None:
        if gating:
            call.gated = True
        elif context is not None and call.valid():
            with contextlib.suppress(Exception):
                call.epoch = _owner_epoch(call.state.session)
                if call.epoch:
                    if call.previous and call.previous.epoch != call.epoch:
                        call.previous = _Pending(call.epoch, None, [])
                    call.step = _open_step(call.state, context)
    token = _CALL.set(call)
    try:
        yield
    finally:
        _CALL.reset(token)
        if call is not None and context is not None:
            with contextlib.suppress(Exception):
                call.settle_ask()


def current(session: str) -> _Call | None:
    call = _CALL.get()
    if call is not None and not call.state.closed and call.state.session == session:
        return call
    return None


def tool_wait(trace: Any) -> None:
    """The consent host already validated the session id at note_tool_wait."""
    with contextlib.suppress(Exception):
        state = getattr(trace, "_approval_evidence", None)
        if state is not None and not state.closed and state.safety is trace.safety:
            call = _CALL.get()
            if call is not None:
                if call.state is state:
                    call.tier()
            elif _active(state.session) is state:
                state.asks["tool_tier_approval"] += 1


def relay() -> contextlib.AbstractContextManager[None]:
    return scope(_CALL.get())


def gate_result(session: Any, *, automatic: bool) -> None:
    with contextlib.suppress(Exception):
        if (call := current(session.session_id)) is not None:
            if automatic:
                call.auto = True
            else:
                call.tier()


@contextlib.contextmanager
def ask_wait(session: Any) -> Iterator[None]:
    """Only the card owner knows when a human actually has a pending picker."""
    call = None
    with contextlib.suppress(Exception):
        call = current(session.session_id)
    if call is None or call.question is None:
        yield
        return
    start = None
    with contextlib.suppress(Exception):
        start = time.monotonic_ns()
    try:
        yield
    finally:
        # Clock/callback failure must not replace an answer or cancellation.
        with contextlib.suppress(Exception):
            end = time.monotonic_ns()
            if start is None or end < start:
                call.state.partial = True
            elif call.wait is None:
                call.wait = (start, end)
            else:
                # Multi-question cards are not single milestone confirmations.
                call.wait = (call.wait[0], end)
