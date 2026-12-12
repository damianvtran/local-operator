"""Run one evaluation episode and leave behind exactly one verifiable bundle.

This module composes the four released foundations and adds no new invariants
of its own:

* ``protocol``/``adapters.api`` -- the observation and action wire shapes.
* ``adapters.supervisor`` -- ``VerifiedAdapterSession``, which is parent-owned
  truth about what the adapter did, plus durable rescue.
* ``receipts``/``lifecycle`` -- preflight, budget, cleanup and the episode
  state machine, all of them single-use process-local authorities.
* ``evidence`` -- the append-only journal whose verifier is the acceptance
  test for everything written here.

**Import isolation.** Nothing here may import providers, config, tools, the
TUI, mobile, or session code; ``tests/unit/evaluation/runner/test_isolation.py``
asserts it. An episode must be reproducible from its pinned inputs, and a
transitive import of session configuration is how a benchmark result silently
starts depending on the operator's own settings. The provider-backed model
client lives in ``provider_client.py`` for exactly this reason.

**Concurrency.** One runner drives one episode, one worker, and one writer, and
shares no mutable state. ``lifecycle._EpisodeLineage`` is process-global keyed
by ``episode_id``, so episodes running in parallel in one process MUST use
distinct ``episode_id`` values or they will contend for the same lineage lease.
Run-level budget aggregation across episodes is deliberately out of scope.
"""

from __future__ import annotations

import asyncio
import errno
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Literal, Mapping

from pydantic import ValidationError

from local_operator.evaluation.adapters.api import (
    ADAPTER_SCHEMA_VERSION,
    AskUserExchangeParams,
    CleanupParams,
    CloseParams,
    ExecuteParams,
    ExecuteResult,
    Handshake,
    InspectRequirementsParams,
    PrepareParams,
    RequirementsResult,
    RescueDescriptor,
    ResetStartParams,
    ResolvedSecret,
    ScopedInfraValue,
    ScoreParams,
    SecretRef,
)
from local_operator.evaluation.adapters.rpc import WITHHELD, RpcRemoteError
from local_operator.evaluation.adapters.supervisor import (
    AdapterSupervisor,
    HostVerifier,
    SupervisionError,
    VerifiedAdapterSession,
    discard_rescue,
    persist_rescue,
    run_rescue,
    verify_artifact,
)
from local_operator.evaluation.completion_verifier import CompletionVerifierConfig
from local_operator.evaluation.evidence.models import (
    ActionBatchPayload,
    AgentStopPayload,
    AuxiliaryUsageCostPayload,
    BudgetCommitmentPayload,
    CancelPayload,
    CleanupPayload,
    ContextCompactionPayload,
    CostCoveragePayload,
    EnvironmentStepPayload,
    ErrorPayload,
    EvidenceManifest,
    FinalizationIntent,
    LifecycleTransitionPayload,
    ModelRequestPayload,
    ModelResponsePayload,
    ObservationPayload,
    OutcomeDraft,
    PreflightPayload,
    ReconciliationPayload,
    ReplyTolerancePayload,
    RouteIdentity,
    ScoreArtifact,
    ScoringResultPayload,
    UsageCostPayload,
    UserSimulatorExchangePayload,
    canonical_bytes,
    canonical_digest,
)
from local_operator.evaluation.evidence.store import EvidenceError, EvidenceWriter
from local_operator.evaluation.lifecycle import (
    CleanupAction,
    CleanupPlan,
    CleanupReceipt,
    EpisodeLifecycle,
    aggregate_cleanup,
    plan_episode,
)
from local_operator.evaluation.protocol import (
    ActionBatch,
    ArtifactRef,
    AskUserAction,
    FinishAction,
    Observation,
)
from local_operator.evaluation.receipts import (
    AvailableUsage,
    BudgetAuthorization,
    BudgetReservation,
    DependencyPlan,
    RedactionSet,
    SealedPreflight,
    UnavailableUsage,
    Usage,
    commit_budget,
    reconcile_budget,
)
from local_operator.evaluation.runner.completion import (
    CHALLENGE_DIAGNOSTIC_CODES,
    ChallengeKind,
    CompletionGate,
    finish_claim,
)
from local_operator.evaluation.runner.guards import (
    RECENT_TURNS_WINDOW,
    EpisodeGuard,
    GuardInput,
    GuardVerdict,
    default_guards,
)
from local_operator.evaluation.runner.model import EpisodeModelClient, EpisodeTurn
from local_operator.evaluation.runner.responder import NullUserResponder, UserResponder
from local_operator.evaluation.runner.secrets import (
    SecretResolver,
    StaticSecretResolver,
)
from local_operator.evaluation.runner.step_budget import enforced_position


def _provisional_cleanup_plan(episode_id: str, cleanup_timeout: float) -> CleanupPlan:
    # Only this worker session exists before prepare. Give it its own ref so
    # a swept provisional plan and a retry's claim cannot have identical IDs:
    # a late prepare reply must not promote the retry's descriptor.
    return CleanupPlan(
        episode_id=episode_id,
        actions=(
            CleanupAction(
                action_id="close-session",
                kind="close_session",
                resource_ref=f"session-{uuid.uuid4().hex}",
                timeout_ms=int(cleanup_timeout * 1000),
                max_attempts=2,
            ),
        ),
    )


#: How many rescue workers ONE episode may launch in total (the first
#: attempt plus one retry). Refusing a third launch is deliberate: every
#: launch is a fresh worker process with its own handshake, and three call
#: sites (close-out, _abandon_after_scoring_failure and _abandon_for_evidence)
#: can ask for a rescue, so an unbounded retry loop would turn a stuck
#: teardown into a runaway.
_RESCUE_LAUNCH_BUDGET = 2

# Infra values whose EFFECT a caller discloses in the sealed manifest, and which
# an adapter that does not understand them would silently ignore.
#
# The pairing is what makes these special. An ordinary infra value an adapter
# ignores is a no-op: the run is what it is, and the bundle says nothing about
# it. But when a caller records "this run used X" in the manifest, an adapter
# that drops X turns that record into a FALSE statement sealed inside a
# verify_bundle-valid bundle -- a score that reads as comparable to a
# corrected run when it is nothing of the sort. A reader can see a missing
# disclosure; they cannot see a lying one.
#
# This is reachable today, not hypothetical: the deployed OSWorld pilot wheel
# predates AWS_INSTANCE_TYPE support, and the committed selectors still pin it
# by digest. The digest pin catches a MISMATCHED wheel; it cannot catch a
# correctly-pinned OLD one. Skipping any step of an adapter rebuild would
# otherwise yield rc 0, green CI, and a bundle claiming hardware the episode
# never ran on.
#
# Deliberately a NARROW allowlist rather than "reject every undeclared infra
# value". ``inspect_requirements`` runs before the task is named, so it returns
# only the adapter's UNCONDITIONAL baseline -- a task-conditional requirement
# (GOOGLE_ACCOUNT_CREDENTIALS for a login task) is legitimately absent
# from it, and a blanket rule would refuse correct proxy runs. Only a value
# whose silent drop corrupts the evidence record belongs here.
#
# ONE TABLE, TWO CONSUMERS. The infra name is mapped to the manifest metadata
# key that discloses it, because the gate below and the stamp in
# ``scripts/run_episode.py`` are the two halves of a single guarantee and used
# to be two independent hardcoded lists. A value present in the stamp but
# absent here is disclosed with NO gate protecting it -- precisely the false
# disclosure the gate exists to prevent -- and one present here but absent
# there is gated but never disclosed. Neither mistake is detectable by reading
# either file alone, so the pairing is expressed once and both sides derive
# from it: adding a third value is one entry, and cannot be half-added.
DISCLOSED_INFRA_METADATA_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "AWS_INSTANCE_TYPE": "aws_instance_type_override",
        # The root volume the guest's own snapd fills from boot (measured
        # 2026-09-21: ~10 GB of `*.partial` delta downloads in
        # /var/lib/snapd/snaps, NOT the 4096-byte /var/lib/snapd/cache an
        # earlier revision named, and NOT the x11grab recorder the revision
        # before that named -- no ffmpeg process was ever found on a failing
        # guest). The override is LIVE since PR #3867: the adapter grows the
        # guest's root filesystem to the requested size, following upstream's
        # precedence -- a task's own `volume_size` wins, and the override only
        # sizes tasks that declare none. Upstream's documented run sets no
        # override, so for those non-declaring tasks it grants disk upstream
        # does not, and a run that sets it must disclose that as a deviation.
        # (Before #3867 it was inert: the filesystem measured 30,993,747,968
        # bytes in both a 40 GiB and a 120 GiB volume.) The disclosure is what
        # makes a run whose operator asked for different guest hardware
        # identifiable from its bundle alone.
        "AWS_ROOT_VOLUME_SIZE": "aws_root_volume_size_override",
        # Refuse old adapter builds that would silently ignore admission or
        # trial hardware. The controller-local ledger path is not public copy.
        "OSWORLD_RUN_ID": "osworld_run_id",
        "OSWORLD_INSTANCE_HOURS": "osworld_instance_hours",
        "OSWORLD_GP3_TRIAL_MIBPS": "osworld_gp3_trial_mibps",
        # Network policy changes comparability too: older adapters must refuse
        # this request rather than seal a disabled-policy claim while enabling it.
        "OSWORLD_ENABLE_PROXY": "osworld_enable_proxy_override",
        # The settle frequency changes the benchmark's action pacing. The
        # companion metadata is derived from this value by the run script.
        "OSWORLD_ACTION_SETTLE_POLICY": "osworld_action_settle_policy",
        # Directories whose host tools a task evaluator may shell out to.
        # The worker environment is constructed, never copied
        # (``supervisor.minimal_environment``), and carries no PATH at all,
        # so an evaluator sees only the interpreter's default search path:
        # a tool installed anywhere else either raises or -- where the
        # evaluator swallows the failure -- silently scores lower. Upstream
        # harnesses run evaluators under the operator's ordinary environment,
        # so that is a fidelity gap, and closing it changes what a score
        # means: a run that sets this is comparable only to runs that
        # disclose the same directories. Hence a disclosed value rather than
        # a PATH passthrough. It rides this channel, not the launch
        # environment, because the worker is launched BEFORE
        # ``inspect_requirements`` can say whether this adapter build
        # understands it: the adapter applies it in its own process at
        # ``prepare``, after the gate, and a build that predates it is
        # refused instead of sealing a tool path its evaluators never had.
        # The adapter accepts only absolute, normalised, existing
        # directories, so the requested string IS the applied list.
        "EVALUATOR_TOOL_PATH": "evaluator_tool_path",
    }
)
_DISCLOSED_INFRA_VALUES = frozenset(DISCLOSED_INFRA_METADATA_KEYS)


class UndeclaredDisclosedInfra(RuntimeError):
    """A disclosed infra value was supplied to an adapter that does not declare it.

    Raised from ``_launch_and_prepare`` -- before ``prepare``, and therefore
    before any resource can exist -- so it surfaces as ``failed_pre_bundle``
    with no bundle to mislead anyone. Failing closed is the same rule the
    adapter already applies to a malformed value: an override the adapter will
    silently drop is the same class of defect as one it cannot parse.
    """


EpisodeStatus = Literal[
    "completed",
    "failed",
    "cancelled",
    "abandoned",
    # The writer failed AND its abandonment could not be recorded, so the bundle
    # on disk is still "open" with no terminal. This is deliberately distinct
    # from "abandoned": claiming a terminal that is not on disk is the exact
    # false report this slice exists to prevent. See _abandon_for_evidence.
    "abandonment_failed",
    "failed_pre_bundle",
]


@dataclass(frozen=True)
class EpisodeSpec:
    """Everything pinned about one episode before anything is launched.

    These values identify the run in the evidence manifest, so they are inputs
    rather than anything the adapter may assert: an adapter that could choose
    its own ``task_digest`` could make two different tasks look like one result.
    """

    episode_id: str
    task_id: str
    task_digest: str
    input_digest: str
    benchmark_id: str
    benchmark_release: str
    environment_digest: str
    environment_release: str
    config_digest: str
    harness_version: str
    harness_git_revision: str
    requested_route: RouteIdentity
    dependency_plan: DependencyPlan
    budget: BudgetAuthorization
    preflight: SealedPreflight
    reservations: tuple[BudgetReservation, ...]
    fallback_policy: Literal["forbid", "allow_compatible", "allow_any"] = "forbid"
    secret_refs: tuple[SecretRef, ...] = ()
    infra_values: tuple[ScopedInfraValue, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeConfig:
    """Operational limits that shape execution without changing its meaning.

    Timeouts are per adapter call. ``max_steps`` bounds the step loop; reaching
    it is a truncation, which is a normal scored outcome rather than a failure,
    so it must not be conflated with the budget's own limits.

    ``guards`` are the episode guards (``runner.guards``) evaluated after every
    executed step; a firing guard truncates exactly as ``max_steps`` does, so
    the episode is still scored on the state it reached. ``None`` means
    :func:`default_guards`; an empty tuple disables them.
    ``max_cycle_cost_micros`` feeds the default cost-rate guard's absolute cap.
    ``max_steps`` is snapshotted for the guards (``GuardInput.max_steps``):
    a guard that would truncate on PRICE is told the episode's length is an
    authority the operator set, so it judges no cost ratio at all and only the
    operator's own ``max_cycle_cost_micros`` can stop a bounded episode on
    cost (see :class:`CostRateGuard` for the measured reason a prorated
    per-step pace is not an acceptable substitute).
    ``max_decision_retries`` and ``max_rejection_streak`` size ONE flat
    corrective ceiling: consecutive refusals for one observation end the
    episode as a model failure at
    ``max(max_decision_retries + 2, max_rejection_streak)`` -- four refusals
    under the shipped defaults -- and the ceiling deliberately does not
    depend on the SHAPE of the streak. A shape-sensitive split (a repeating
    class ending at ``max_decision_retries + 2``, a class-changing streak
    getting the roomier ``max_rejection_streak``) was built and rejected: a
    class-change trigger pays a model for VARYING its bad output rather than
    correcting it, and it was measured reachable -- an alternating two-class
    streak never repeats one class back-to-back and rode the roomier arm to
    its full bound. Convergence is the refusals stopping, not how they
    differ.

    The base is 2: one re-prompt is the minimum for a single defect, and a
    second covers a reply that fixes one and introduces another; the +2 puts
    the kill one refusal past the old flat bound of three, which both
    measured deaths ran into -- task_005 at step 64 (2026-09-27), three
    consecutive ``duplicate-key`` refusals whose correction never named the
    actual defect, and task_016 at step 10 (2026-09-26), three DIFFERENT
    classes whose last reply was one missing field away from valid. Both
    streaks died one call short of their repair, so the flat four gives each
    that call while staying a hard bound: every attempt under it is still a
    billed, evidence-recorded call.

    ``max_rejection_streak`` is the same ceiling spelled explicitly, and the
    larger of the two binds: it can raise the number above
    ``max_decision_retries + 2`` but never below it, and ``0`` on EITHER knob
    restores the old one-strike behaviour -- the first refused reply ends the
    episode.

    ``observation_retry_attempts``/``observation_retry_delay`` bound recovery
    from a transient failure to READ the environment after a step's actions
    already committed (``_execute_with_observation_recovery``). The defaults --
    3 attempts, 5s apart -- come from the observed failure: a burstable VM
    starved its screenshot server for ~25s while the adapter's own upstream
    already spent ~25s retrying, so ~15s of additional patience covers the
    credit-recovery window without holding a paid episode open indefinitely.
    ``0`` attempts restores the previous behaviour, where any such failure
    destroyed the episode.

    ``completion_gate``/``completion_challenges`` bound the ONE challenge the
    runner makes to a ``finish`` whose ``status`` is ``done``: the model is
    asked to check that claim against the observation it is bound to before the
    episode is allowed to end (see ``runner.completion`` for the measurement
    that motivated it, and for the two mechanisms measurement ruled out). The
    gate is ON by default because what it corrects is the episode's own
    terminal action; ``completion_challenges`` defaults to 1 so the SECOND
    declaration is always accepted and the gate can never drive an episode to a
    model failure. Turning the gate off is a campaign's control arm rather than
    an operator preference -- it changes what the model is asked, so a run has
    to record which arm produced it -- and a non-``done`` finish is not
    challenged by it, because there is no completion in it to confirm.

    ``premature_terminal_gate`` is the second, separate rule: a ``failed`` or
    ``infeasible`` finish declared before ANY batch has executed is challenged
    once (fixed budget of one, independent of ``completion_challenges``) with a
    neutral re-ask, and the re-declared finish is accepted unchanged. ON by
    default for the same reason -- the second declaration always ends the
    episode, so the worst case is one extra cycle -- and off is a control arm.

    They are ON by default rather than opt-in because the path is unreachable
    unless an adapter explicitly raises ``ObservationPhaseError``: an adapter
    that says nothing is bit-for-bit unaffected. The conservatism therefore
    lives in the adapter's declaration, and a second config gate would only add
    a way for the feature to be silently off during the paid run it exists to
    save.
    The frame policy (``keep_recent_frames``) is deliberately NOT here: the
    model client owns its context and is built before the runner
    (``create_provider_model_client(keep_recent_frames=...)``), so a copy on
    this config would be a second declaration the runner could not enforce.

    ``step_timeout`` and ``cleanup_timeout`` are FLOORS, not ceilings, for the
    two calls whose own request declares a duration. ``execute`` is funded for
    every ``wait`` its batch asked for and ``cleanup`` for the selected
    actions' declared timeouts and attempts, both plus a fixed headroom. An
    evaluation-only ``execution_overhead_seconds_per_action`` can additionally
    fund paper-settle time for mutating actions; its default of zero leaves every
    ordinary caller's deadline unchanged.
    effective deadline is the greater of that and the value set here
    (``evaluation.deadlines``). Every other timeout is the whole deadline,
    because nothing in those requests declares how long their work takes. Read
    that as the harness keeping its own admission contract -- a batch it
    accepted is funded to finish -- rather than as a licence: the bound is the
    protocol's (64 actions x 60 s of waiting is the largest legal ``execute``,
    so 64.5 minutes is the largest a step can be funded for), and a wedged call
    declares nothing and is cut off exactly as before.

    ``score_timeout`` is the one timeout whose work grows with the episode
    rather than with a single request: one call grades everything the episode
    did. Measured on ``osworld-task_005`` (2026-10-19): the score over a
    453-step, 2.4 h episode consumed the whole 300 s the operator script used
    to set, and the episode was discarded with ``TimeoutError: score exceeded
    its 300s budget after 300.0s (request 478; operation_id score-ep-...)``
    and ``steps: 0``. ``request 478`` there is the parent-wire RPC id
    (``RpcClient._next_id``), NOT a count of judge requests: the adapter
    scores in its own process, so its internal round-trips never reach this
    side. What is measured is the 300 s the single score call took at 453
    steps; a 500-step episode is 1.10x that work, so the dataclass default is
    900 s (~2.7x the projected 330 s) and ``scripts/run_episode.py`` sets
    1800 s for paid campaigns. Judge latency under fleet load is not bounded
    anywhere in this repo, so the margin is headroom, not a guarantee.

    THIS CONSTANT IS THE ONLY BOUND ON THE SCORE CALL. ``--max-wall-s``
    (default 18000 s) is a guest-side ``BudgetAuthorization`` resource and the
    owner lease, not a parent-side deadline on ``score``: a scorer that hangs
    is cut off here or not at all.

    THE COST SIDE IS UNMEASURED FROM HERE. Both facts the parent can see --
    one score call, and its duration growing with episode length -- point the
    next optimisation pass inside the adapter: instrument the judge's own
    round-trip count there before deciding whether to batch, cache or replay
    judgements. Raising this budget was the minimal fix for a budget that was
    losing paid work; it deliberately changes no scoring behaviour.
    """

    evidence_root: Path
    artifact_root: Path
    rescue_root: Path
    max_steps: int = 50
    prepare_timeout: float = 120.0
    reset_timeout: float = 120.0
    step_timeout: float = 120.0
    score_timeout: float = 900.0
    cleanup_timeout: float = 60.0
    ask_deadline_ms: int = 60_000
    handshake_timeout: float = 30.0
    max_cycle_cost_micros: int | None = None
    guards: tuple[EpisodeGuard, ...] | None = None
    max_decision_retries: int = 2
    max_rejection_streak: int = 4
    observation_retry_attempts: int = 3
    observation_retry_delay: float = 5.0
    execution_overhead_seconds_per_action: float = 0.0
    completion_gate: bool = True
    completion_challenges: int = 1
    premature_terminal_gate: bool = True
    #: The session arm's completion verifier (``evaluation/completion_verifier
    #: .py``). Default ``rounds=0``: no verifier, and every record the arm
    #: writes is byte-identical to an arm that predates the field. The reply
    #: channel (this module's runner) does not read it.
    completion_verifier: CompletionVerifierConfig = field(
        default_factory=lambda: CompletionVerifierConfig()
    )

    def __post_init__(self) -> None:
        rate = self.execution_overhead_seconds_per_action
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not math.isfinite(rate)
            or rate < 0.0
        ):
            raise ValueError("execution_overhead_seconds_per_action must be finite and nonnegative")
        # A float or a ``bool`` here would silently mean something else: the
        # bound is compared with ``>=`` against a count of challenges made, so
        # ``True`` would read as a budget of 1 and a negative value as a gate
        # that is off for a reason nobody can see in the config.
        challenges = self.completion_challenges
        if isinstance(challenges, bool) or not isinstance(challenges, int) or challenges < 0:
            raise ValueError("completion_challenges must be a non-negative integer")
        # Both rejection knobs are counts compared with ``>=`` against refused
        # replies, so the same traps as above apply: a ``bool`` would read as a
        # bound of 0/1, and a negative value would silently mean the one-strike
        # sentinel instead of the nonsense it is.
        retries = self.max_decision_retries
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("max_decision_retries must be a non-negative integer")
        streak = self.max_rejection_streak
        if isinstance(streak, bool) or not isinstance(streak, int) or streak < 0:
            raise ValueError("max_rejection_streak must be a non-negative integer")


@dataclass(frozen=True)
class EpisodeOutcome:
    """What happened, and where the evidence for it lives.

    ``bundle_root`` is ``None`` only for ``failed_pre_bundle``: the manifest
    needs identifiers that do not exist until ``prepare`` has returned, so a
    failure before that point has nowhere to write evidence.
    """

    status: EpisodeStatus
    episode_id: str
    bundle_root: Path | None
    score: ScoreArtifact | None = None
    reportability_label: str | None = None
    comparability_label: str | None = None
    rescue_required: bool = False
    rescue_complete: bool | None = None
    diagnostic: str | None = None
    # The scored run's truncation, mirrored out of the sealed step payload so a
    # caller's own result record carries it without re-reading ``events.jsonl``
    # by hand (the campaign harness writes this outcome as its outcome.json).
    # ``truncation_reason`` is the same stable identifier the bundle records
    # (``max-steps``, a guard code); ``truncation_detail`` is the guard
    # verdict's human-readable why, which has no other home: ``GuardVerdict``
    # keeps the two apart because consumers compare runs on the code and a
    # diagnosis is not an identifier. Both are ``None`` unless the run reached
    # its last step truncated and the bundle was sealed -- an abandoned run
    # reports its abandonment in ``diagnostic`` instead, because it has no
    # sealed step to mirror.
    truncation_reason: str | None = None
    truncation_detail: str | None = None


#: How many times ONE decision retries a reply that spent its whole output
#: budget thinking -- an EMPTY ``length`` truncation, no text and no tool calls
#: -- one effort rung lower before the ordinary rejection path sees it.
#:
#: The same mechanism, and the same number, as ``harness/loop.py``'s
#: ``MAX_EMPTY_TRUNCATION_RETRIES``, which the ordinary session path has had all
#: along while this arm had none: two covers the observed failure shape (a high
#: rung, then the rung below it also silent) without burning a budget on a model
#: that cannot answer today. Its absence here is what scored three of five
#: episodes ZERO on the 2026-09-15 canary: ``task_002``, ``task_010`` and
#: ``task_012`` each ended on three consecutive replies of
#: ``output_tokens=16384 reasoning_tokens=16384 stop_reason=length
#: tool_call_count=0`` -- every token went to thinking, nothing was emitted, and
#: the SAME effort was re-prompted until the decision-retry bound sealed
#: the episode ``model_failure`` after 94/82/55 steps.
#:
#: Deliberately SEPARATE from ``EpisodeConfig.max_decision_retries``, and not a
#: widening of it. That bound counts corrective re-prompts -- billed calls whose
#: reply was wrong and could be corrected by naming the defect. This one counts
#: retreats, where there is no reply to correct and the fix is a different
#: question, so spending it must not eat the allowance for a model that is
#: genuinely not converging: an episode that hits both still gets its full
#: corrective budget after the retreat allowance is gone.
MAX_EMPTY_TRUNCATION_RETRIES = 2


def _rejection_streak_ceiling(config: EpisodeConfig) -> int:
    """The single, flat ceiling on consecutive refusals for ONE observation.

    The kill fires when this many consecutive refused replies for one
    observation have accumulated, whichever classes they landed on: the bound
    is deliberately FLAT. An earlier revision split it by the SHAPE of the
    streak, on the theory that a changing streak is a model applying its
    corrections -- and review measured the hole in that theory, an
    alternating two-class streak never repeats one class back-to-back and so
    spent the roomier arm's full bound. Varying a defect is not converging,
    so both shapes end at the same refusal.

    Returns ``max(config.max_decision_retries + 2,
    config.max_rejection_streak)`` -- 4 under the shipped defaults: the
    same-class arm's re-derived count (one refusal past the old flat three,
    which both measured deaths ran into), now uniform. The ceiling can never
    bind below the base allowance: a positive ``max_rejection_streak`` under
    ``max_decision_retries + 2`` is raised to it. ``0`` on either knob means
    one-strike -- the first refused reply ends the episode
    (``max_decision_retries = 0`` keeps the documented meaning it has always
    had; ``max_rejection_streak = 0`` joins it).
    """

    if config.max_decision_retries <= 0 or config.max_rejection_streak <= 0:
        return 1
    return max(config.max_decision_retries + 2, config.max_rejection_streak)


class _DispatchBudgetStop(Exception):
    """Stop between paid calls without claiming a provider or model failure."""

    def __init__(self, observation_id: str, reason: str) -> None:
        super().__init__(reason)
        self.observation_id = observation_id
        self.reason = reason
        self.attempts = 0


class _Cancelled(Exception):
    """Raised inside the step loop to unwind to the cancellation terminal."""


class _EvidenceFailure(Exception):
    """Raised when the writer itself failed and the bundle can only be abandoned.

    Its message is rendered with ``_diagnostic(error, None)`` at every raise
    site, and that ``None`` is a claim worth checking rather than a default that
    happened to be there: this text reaches ``_abandon_for_evidence``, which
    passes a fixed ``"evidence-write-failed"`` literal (or ``_diagnostic_code``,
    derived from the exception CLASS name) to ``writer.abandon``. The
    ``AbandonmentRecord`` field is a ``StrictIdentifier``, so it is
    structurally incapable of carrying a rendered message. The string itself
    terminates in ``EpisodeOutcome.diagnostic``, an in-process return value
    that is never sealed.

    ``operation`` names WHICH durable write failed (``append:observation``,
    ``publish``, ``receipt:scoring_result``, ``seal`` and so on). It is carried
    on the exception rather than baked into the message so the failure
    diagnostic can attribute the failure without parsing rendered prose -- the
    measured gap was an abandonment reading only ``evidence-write-failed``,
    which cannot say whether the journal, an artifact or the seal was the one
    that broke.

    If the message ever becomes something the bundle records -- the failure
    diagnostic does publish a bounded rendering, via
    ``_publish_failure_diagnostic`` -- it needs the episode's redaction set,
    for the reason spelled out on ``_diagnostic``.
    """

    def __init__(self, message: str, *, operation: str | None = None) -> None:
        super().__init__(message)
        self.operation = operation


def _canary_values_outside_own_roots(
    values: Iterable[str], roots: Iterable[Path | str]
) -> tuple[str, ...]:
    """Resolved values a leak check can still use, in resolution order.

    WHY THIS EXISTS (the measured failure, 2026-10-17). ``run_episode``
    resolves the episode's sealed refs through the credential store and every
    resolved value widens the evidence redaction set. In the OSWorld rig the
    sealed INFRA refs join that same channel (``run_episode.py``:
    ``secret_refs = ref_names + infra_ref store names``), so
    ``OSWORLD_INFRA_OSWORLD_INPUTS_ROOT`` -- the benchmark's own inputs
    directory, measured value ``/Users/damian/worktrees/osworld/osworld-21``
    -- became a canary. The scoring-details capture carries the evaluator's
    log lines, and those name the run's cache path UNDER that directory; the
    scoring record's artifact publication then refused the capture wholesale
    -- the measured incident logged the ARTIFACT-level refusal ("evidence
    redaction rejected content", the store's ``Scanner.feed`` raised through
    ``record_scoring_result``); its receipt-level sibling ("secret canary
    survived evidence redaction", receipts.py) is the same refusal one layer
    up -- and every episode that reached scoring died with ``evidencefailure``
    -- five paid episodes and probes on 2026-10-17.

    THE RULE, SCOPED. A value is dropped ONLY when it is absolute-path-shaped
    AND a location of the episode itself: equal to one of the episode's own
    roots, an ancestor of one, or itself inside one. Every path the harness
    writes into its own evidence contains such a value by construction, so it
    cannot distinguish leakage from ordinary operation -- while an
    identifier- or key-shaped value that merely collides with a path
    component (say ``osworld-21``, or any bare substring of a root) STAYS a
    canary, because dropping one on a containment test alone is exactly the
    class of miss a redaction scan must never make. Every other resolved
    value still widens the set exactly as before.
    """

    own = tuple(str(root).rstrip(os.sep) or os.sep for root in roots)
    if not own:
        return tuple(values)

    def _is_own_location(value: str) -> bool:
        candidate = value.rstrip(os.sep) or os.sep
        if not os.path.isabs(candidate):
            return False
        return any(
            candidate == root
            or root.startswith(candidate + os.sep)
            or candidate.startswith(root + os.sep)
            for root in own
        )

    return tuple(value for value in values if not _is_own_location(value))


def _canary_values_outside_own_identity(
    values: Iterable[str], identity: Iterable[str]
) -> tuple[str, ...]:
    """Resolved values minus those the episode's own route identity contains.

    WHY THIS EXISTS (the measured failure, 2026-10-27). The OSWorld rig's
    sealed INFRA refs join the secret channel (see
    ``_canary_values_outside_own_roots``), and one of them is the scoring
    judge's PROVIDER NAME -- a non-secret configuration word. When the episode
    itself was routed through that same provider, the value equalled
    ``requested_route.provider_id`` and was a substring of ``route_id``; every
    ``model_request`` event carries ``requested_route``, so the writer refused
    the FIRST request event (operation ``append:model_request``) before any
    model response was recorded, and the episode was abandoned as
    ``evidence-evidencefailure`` (run ``canary4-main20-task_002``). A route
    with a different provider passed the same observation untouched, which is
    why the refusal looked route-dependent.

    WHAT THIS GIVES UP, AND WHY THAT IS SOUND. A dropped value is no longer a
    canary ANYWHERE in the bundle, not only in the route fields: whatever ref it
    came from -- a configuration word or a credential that happens to equal or
    sit inside the route identity -- an artifact or event carrying it is no
    longer refused. That is no new exposure. The manifest seals
    ``requested_route`` unscanned (the writer canaries events and artifacts,
    never the manifest) when the bundle is created, BEFORE the first event, so
    such a value was already in the bundle in plaintext before this rule
    existed; a canary for it could only refuse the run's own bookkeeping, never
    keep the value out. The match is the same plaintext substring test
    ``RedactionSet.assert_clear`` applies, so the drop is limited to exactly the
    values the identity itself carries.

    THE RULE, SCOPED. Only a value CONTAINED IN an identity string is dropped.
    A value that merely contains one (an API key prefixed with the provider
    name, say) stays a canary, as does every value unrelated to the route; those
    are the credentials this rule leaves fully protected.
    """

    # ASSUMES served == requested route (fallback_policy=forbid); enabling fallback must revisit.
    own = tuple(item for item in identity if item)
    if not own:
        return tuple(values)
    return tuple(value for value in values if not any(value in item for item in own))


class EpisodeRunner:
    """Drives one episode from launch to a sealed or abandoned bundle."""

    def __init__(
        self,
        spec: EpisodeSpec,
        config: EpisodeConfig,
        *,
        selector: Any,
        model: EpisodeModelClient,
        responder: UserResponder | None = None,
        redactions: RedactionSet | None = None,
        secrets: SecretResolver | None = None,
        synthetic_model: bool = False,
        launch: Any = AdapterSupervisor.launch,
        rescue: Any = run_rescue,
    ) -> None:
        self._spec = spec
        self._config = config
        self._selector = selector
        self._model = model
        # The completion gate is the RUNNER's, built here rather than handed in
        # so a second model client (the scripted one, CI's fake, a future API
        # stack) cannot decline to enforce it: see ``runner.completion``.
        self._completion_gate = CompletionGate(
            client=model,
            enabled=config.completion_gate,
            challenges=config.completion_challenges,
            premature=config.premature_terminal_gate,
        )
        self._responder = responder if responder is not None else NullUserResponder()
        self._responder_override = responder is not None
        self._answer_owner = "host"
        self._redactions = redactions or RedactionSet.from_resolved_values(())
        # ``None`` means "this episode has no secrets to resolve", which is only
        # true when the spec declares no refs. An empty static resolver makes a
        # spec that DOES declare refs fail as ``MissingSecret`` before any
        # allocation, rather than silently sending the worker nothing and
        # letting the adapter fail closed after it has already been launched.
        self._secrets = secrets or StaticSecretResolver({})
        self._resolved_secrets: tuple[ResolvedSecret, ...] = ()
        # Declared by the CALLER, who knows what it built: a scripted or
        # replayed model client produces a bundle that verifies exactly like
        # a real one, and nothing inside the bundle could tell them apart.
        # The label is the runner's own claim about the run, so it is set on
        # the runner rather than left to metadata a reader might not check.
        self._synthetic_model = synthetic_model
        self._launch = launch
        self._rescue = rescue
        # Episode-level rescue launch budget (see ``_attempt_rescue``);
        # a per-call bound could quadruple it across the two call sites.
        self._rescue_launches = 0

        self._writer: EvidenceWriter | None = None
        self._cancel_evidence_failure: _EvidenceFailure | None = None
        # Whether ``begin_finalization`` has RETURNED. It decides which
        # abandonment reason is legal for a failure outside the handled paths:
        # a scored intent that already committed ``finalization_start`` can
        # only abandon as ``ambiguous_finalization``, and the model refuses
        # finalization authority on any other reason.
        self._finalization_begun = False
        self._session: VerifiedAdapterSession | None = None
        self._supervisor: Any = None
        self._descriptor: RescueDescriptor | None = None
        self._cleanup_plan: CleanupPlan | None = None
        self._lifecycle: EpisodeLifecycle | None = None
        self._rescue_required = False
        # Every turn taken, protocol-typed: the observation the model saw and,
        # once known, the batch it chose. The model client renders these into
        # whatever conversation it sends; the runner never does.
        self._turns: list[EpisodeTurn] = []
        self._guards: tuple[EpisodeGuard, ...] = (
            default_guards(config) if config.guards is None else tuple(config.guards)
        )
        self._recent_costs: list[int] = []
        self._truncation_reason: str | None = None
        self._truncation_detail: str | None = None
        self._last_request_id: str | None = None
        self._usage_totals: dict[str, int] = {}
        self._provider_cost_micros = 0
        self._provider_cost_known = True
        from local_operator.evaluation.receipts import CappedAllowance
        from local_operator.evaluation.runner.dispatch_account import DispatchAccount

        cap = next(
            (
                a.value
                for a in spec.budget.allowances
                if isinstance(a, CappedAllowance) and a.resource == "provider_usd_micros"
            ),
            None,
        )
        self._dispatch_account = DispatchAccount(
            max_cost_micros=cap, max_cycle_cost_micros=config.max_cycle_cost_micros
        )
        self._model_cycles = 0
        self._guest_actions = 0
        self._simulator_turns = 0
        self._last_exchange_id: str | None = None
        # Every route a provider actually served. A run whose route drifted from
        # the pinned one is not comparable against runs that kept it.
        self._served_routes: set[tuple[str, str, str]] = set()
        self._steps_taken = 0
        # The terminal claim a gate refused as-a-claim and asked the model to
        # re-check (last one wins: at most one challenge per rule can fire, and
        # the model may answer a premature challenge with a ``done`` claim that
        # the other rule then challenges). Consulted by the stop handlers when
        # the re-decide never produces an accepted batch -- see
        # ``_settle_on_challenged_claim``.
        self._challenged_finish: ActionBatch | None = None
        self._truncated = False
        self._last_step_terminated = False
        self._finalization_id = f"final-{spec.episode_id}"
        self._scoring_operation_id = f"score-{spec.episode_id}"
        self._started_ms = _now_ms()

    async def run(self) -> EpisodeOutcome:
        """Execute the episode; every exit path leaves a verifiable bundle."""

        try:
            handshake = await self._launch_and_prepare()
        except _EvidenceFailure as error:
            return await self._abandon_for_evidence(str(error), error)
        except BaseException as error:
            # No manifest is possible yet: it must carry the cleanup plan ID
            # that ``prepare`` returns. There is nothing to write evidence to,
            # so the only obligations are rescue and reaping.
            await self._emergency_teardown()
            return EpisodeOutcome(
                status="failed_pre_bundle",
                episode_id=self._spec.episode_id,
                bundle_root=None,
                rescue_required=self._rescue_required,
                diagnostic=_diagnostic(error, None),
            )
        # _run_with_bundle records its own abandonment terminal while the
        # writer is still open, so no _EvidenceFailure escapes it here.
        return await self._run_with_bundle(handshake)

    # ------------------------------------------------------------------
    # Launch, prepare, and the two-stage rescue persistence
    # ------------------------------------------------------------------

    async def _launch_and_prepare(self) -> Handshake:
        """Bring up the worker and prepare the environment.

        ADAPTER CONTRACT: ``prepare`` must not create environment resources;
        ``reset_start`` does. The whole two-stage persistence below depends on
        it, and an adapter that allocates during ``prepare`` can leak a
        resource that no persisted descriptor names.
        """

        supervisor = self._launch(self._selector)
        self._supervisor = supervisor
        handshake = await supervisor.handshake(timeout=self._config.handshake_timeout)
        self._action_surface = handshake.metadata.capabilities.action_surface()
        self._answer_owner = handshake.metadata.capabilities.ask_user_answer_owner
        if self._answer_owner == "adapter" and self._responder_override:
            raise ValueError("adapter-owned answers cannot override the user responder")
        verifier = HostVerifier(
            self._spec.task_id,
            self._spec.episode_id,
            self._config.artifact_root,
        )
        session = VerifiedAdapterSession(
            supervisor,
            verifier,
            rescue_required=self._mark_rescue_required,
            answer_owner=self._answer_owner,
            execution_overhead_seconds_per_action=(
                self._config.execution_overhead_seconds_per_action
            ),
        )
        self._session = session

        requirements = await session.inspect_requirements(
            InspectRequirementsParams(),
            timeout=self._config.prepare_timeout,
        )
        self._refuse_undeclared_disclosed_infra(requirements)

        # Secrets are resolved HERE -- after the handshake, before the
        # provisional descriptor and before ``prepare`` -- for two reasons.
        # First, a missing credential must fail before anything is allocated:
        # ``reset_start`` is the side-effect boundary, and a worker that has
        # to fail closed itself has already been launched and had its rescue
        # inbox entry written. Failing here surfaces as ``failed_pre_bundle``
        # with a diagnostic naming the REF, never a value. Second, every
        # resolved value must be in the redaction set before
        # ``EvidenceWriter.create`` (``_run_with_bundle``) so the writer
        # canaries every artifact and event against them from its first byte;
        # a value that is resolved after the writer opens is one the bundle
        # could carry.
        self._resolved_secrets = self._secrets.resolve([ref.name for ref in self._spec.secret_refs])
        if self._resolved_secrets:
            # Two scoped exclusions, each a value the bundle carries by
            # construction and so cannot prove a leak: the episode's own
            # locations, and its own sealed route identity. Every other
            # resolved value still widens the set (see both helpers).
            route = self._spec.requested_route
            self._redactions = self._redactions.with_values(
                _canary_values_outside_own_identity(
                    _canary_values_outside_own_roots(
                        (secret.value for secret in self._resolved_secrets),
                        (
                            self._config.evidence_root,
                            self._config.artifact_root,
                            self._config.rescue_root,
                            self._selector.workspace,
                        ),
                    ),
                    (route.provider_id, route.route_id, route.model_id),
                )
            )

        # STAGE 1 of two-stage rescue persistence.
        #
        # ``VerifiedAdapterSession.prepare`` refuses to run without a persisted
        # rescue descriptor, but a descriptor embeds the cleanup plan that only
        # ``prepare`` can return. The circularity is resolved by persisting a
        # PROVISIONAL descriptor first, carrying the one action the parent can
        # author unaided: close this worker's session. That is sound precisely
        # because ``prepare`` is declarative -- if it creates nothing, the
        # provisional plan covers everything that could exist at this instant.
        provisional = _provisional_cleanup_plan(self._spec.episode_id, self._config.cleanup_timeout)
        self._persist_descriptor(handshake, provisional)

        result = await session.prepare(
            PrepareParams(
                operation_id=f"prepare-{self._spec.episode_id}",
                episode_id=self._spec.episode_id,
                secret_refs=self._spec.secret_refs,
                infra_values=self._spec.infra_values,
            ),
            timeout=self._config.prepare_timeout,
        )

        # STAGE 2, before any side effect exists.
        #
        # ``reset_start`` is the side-effect boundary, so the real plan must be
        # durable before it is called and not merely before cleanup. Re-persist
        # now: from here on a crashed parent can rescue every resource the
        # adapter is about to create.
        self._cleanup_plan = result.cleanup_plan
        self._persist_descriptor(handshake, result.cleanup_plan, previous=self._descriptor)
        return handshake

    def _persist_descriptor(
        self, handshake: Handshake, plan: CleanupPlan, *, previous: RescueDescriptor | None = None
    ) -> None:
        descriptor = RescueDescriptor(
            # Tracked from the constant rather than restated: a literal here
            # silently disagrees with the models on the next protocol bump, and
            # the failure surfaces as an unrelated pre-bundle validation error.
            schema_version=ADAPTER_SCHEMA_VERSION,
            selector=self._selector,
            handshake=handshake,
            episode_id=self._spec.episode_id,
            cleanup_plan=plan,
            secret_refs=self._spec.secret_refs,
            infra_values=self._spec.infra_values,
            artifact_root=str(self._config.artifact_root),
        )
        persist_rescue(self._config.rescue_root, descriptor, previous=previous)
        self._descriptor = descriptor
        session = self._session
        if session is not None:
            session.mark_rescue_persisted(descriptor.descriptor_id)

    def _mark_rescue_required(self) -> None:
        self._rescue_required = True

    # ------------------------------------------------------------------
    # Bundle-backed execution
    # ------------------------------------------------------------------

    async def _run_with_bundle(self, handshake: Handshake) -> EpisodeOutcome:
        plan = self._cleanup_plan
        assert plan is not None
        manifest = self._build_manifest(handshake, plan)
        root = self._config.evidence_root / self._spec.episode_id
        try:
            writer = EvidenceWriter.create(root, manifest, self._redactions)
        except EvidenceError as error:
            # The bundle never opened, so there is nothing to abandon.
            await self._emergency_teardown()
            return EpisodeOutcome(
                status="failed_pre_bundle",
                episode_id=self._spec.episode_id,
                bundle_root=None,
                rescue_required=self._rescue_required,
                diagnostic=_diagnostic(error, None),
            )
        self._writer = writer
        try:
            # The abandonment terminal MUST be recorded here, while the writer
            # is still open. Letting _EvidenceFailure propagate to run() meant
            # the finally below closed the writer first, so abandon() then hit
            # "evidence writer is closed" and the bundle was left with no
            # terminal at all -- the runner reported "abandoned" while the
            # bundle on disk stayed open forever.
            return await self._execute(handshake)
        except _EvidenceFailure as error:
            return await self._abandon_for_evidence(str(error), error)
        except asyncio.CancelledError as cancel:
            # Preserve cancellation as the outward result even when evidence
            # failed. The writer is still open here; abandonment is synchronous
            # so a canceled task cannot lose it at another suspension point.
            if self._cancel_evidence_failure is not None:
                self._discard_orphaned_artifacts(writer)
                reason = (
                    "ambiguous_finalization"
                    if self._finalization_begun
                    else "infrastructure_failure"
                )
                try:
                    writer.abandon(reason, "evidence-write-failed")
                except (EvidenceError, OSError):
                    cancel.add_note("Evidence abandonment failed; the bundle remains unsealed.")
                raise cancel from self._cancel_evidence_failure
            if not self._finalization_begun:
                # Cancellation can escape from a replaced _execute or another
                # pre-finalization boundary. Preserve the existing synchronous
                # abandonment terminal rather than leaving the journal open.
                await self._abandon_after_unexpected_failure(cancel)
            raise
        except BaseException as error:
            # EVERY remaining escape. The handled paths above are inside
            # ``_execute``, so an exception that reaches here was raised BY one
            # of them -- measured (2026-10-17) on two OSWorld episodes that
            # exited rc=1 after a successful preflight with three events, no
            # error record and ``state: open``: a raw ``OSError`` escaping
            # ``_finalize_failure``'s own ``_append`` did exactly this, because
            # this method caught only ``_EvidenceFailure``. The writer is
            # still open at this point, which makes this the last place a
            # durable record of the failure can be written.
            return await self._abandon_after_unexpected_failure(error)
        finally:
            # Still correct for FD hygiene; only its ordering against abandon()
            # was wrong. close() after a recorded terminal is a no-op for the
            # bundle's contents.
            writer.close()

    async def _execute(self, handshake: Handshake) -> EpisodeOutcome:
        spec = self._spec

        lifecycle = plan_episode(
            episode_id=spec.episode_id,
            plan_id=spec.dependency_plan.plan_id,
            budget_id=spec.budget.budget_id,
            cleanup_plan_id=self._require_plan().cleanup_plan_id,
        )

        # Preflight is event #0 and the commitment must precede every piece of
        # execution evidence; both the writer's phase check and the verifier
        # enforce this ordering independently.
        self._append(
            "preflight",
            PreflightPayload(
                sealed_preflight_id=spec.preflight.seal_id,
                plan_id=spec.dependency_plan.plan_id,
                receipt_ids=tuple(spec.preflight.receipt_digests),
                passed=spec.preflight.successful,
            ),
        )
        lifecycle = lifecycle.preflight(spec.preflight)
        lifecycle, permit = lifecycle.authorize(spec.preflight, spec.budget)
        commitment = commit_budget(spec.budget, spec.reservations)
        self._append(
            "budget_commitment",
            BudgetCommitmentPayload(
                commitment_id=commitment.commitment_id,
                budget_id=spec.budget.budget_id,
                reservation_ids=tuple(commitment.reservation_ids),
                reserved_summary_digest=canonical_digest(
                    "runner-reserved-summary-v1",
                    [amount.model_dump(mode="json") for amount in commitment.reserved],
                ),
            ),
        )
        lifecycle = lifecycle.start(permit, spec.budget, commitment)
        self._lifecycle = lifecycle
        self._append_lifecycle(lifecycle, state="running")

        try:
            await self._reset_and_observe()
            await self._step_loop()
        except _DispatchBudgetStop as stop:
            self._truncated = True
            self._truncation_reason = stop.reason
            return await self._finalize_agent_stop(
                handshake,
                reason="budget_exhausted",
                observation_id=stop.observation_id,
                attempts=stop.attempts,
                detail=stop.reason,
                failure_kind=None,
            )
        except _AskUnanswered as stop:
            # An unanswered ask after environment work is an agent stop, not a
            # cancellation: the steps already bought are gradable state, and
            # voiding them because no human answered would throw away paid
            # work exactly like the decision-exhaustion case below. Before any
            # step there is nothing to grade, so the pre-existing cancellation
            # path stands (nothing was paid for except model calls) -- UNLESS a
            # terminal claim is already waiting on its re-check (below).
            if self._steps_taken > 0:
                return await self._finalize_agent_stop(
                    handshake,
                    reason="ask_unanswered",
                    observation_id=stop.observation_id,
                    attempts=1,
                    detail=f"ask-user was not answered (ask {stop.ask_id})",
                    failure_kind=None,
                )
            if self._settle_on_challenged_claim():
                return await self._finalize_scored(handshake)
            return await self._finalize_cancelled(str(stop) or "cancelled")
        except _Cancelled as cancel:
            return await self._finalize_cancelled(str(cancel) or "cancelled")
        except _ModelFailure as failure:
            # Between-steps model exhaustion after environment work: the
            # session is still alive and the state reached is gradable, so the
            # episode scores like a truncation instead of sealing unscored and
            # voiding every step it already paid for. At zero steps there is
            # no environment work to grade, so the unscored model-failure
            # path is the honest outcome -- UNLESS a gate is waiting on the
            # model's re-check of a terminal claim it already made
            # (``_settle_on_challenged_claim``): that claim is the episode's
            # declaration, and sealing unscored here would drop an episode out
            # of the scored set for the treatment arm only, biasing an A/B
            # denominator.
            if self._steps_taken > 0:
                return await self._finalize_agent_stop(
                    handshake,
                    reason="model_failure",
                    observation_id=failure.observation_id,
                    attempts=failure.attempts,
                    detail=_diagnostic(failure, self._redactions),
                    failure_kind="model",
                )
            if self._settle_on_challenged_claim():
                return await self._finalize_scored(handshake)
            return await self._finalize_failure(failure)
        except _EvidenceFailure:
            raise
        except asyncio.CancelledError:
            if self._cancel_evidence_failure is None:
                try:
                    await self._finalize_cancelled("cancelled")
                except _EvidenceFailure as error:
                    self._cancel_evidence_failure = error
            raise
        except EvidenceError as error:
            # A writer error is never an episode failure: the journal itself is
            # unusable, so finalizing would write into a poisoned bundle. Route
            # it to the abandonment path like any other evidence failure.
            raise _EvidenceFailure(_diagnostic(error, None), operation="execute") from error
        except BaseException as error:
            return await self._finalize_failure(error)
        return await self._finalize_scored(handshake)

    async def _reset_and_observe(self) -> None:
        session = self._require_session()
        # The parent owns this directory, so the parent creates it. An adapter
        # told to publish into a missing root would otherwise have to create it
        # itself, which hands the worker a say in the mode and ownership of the
        # one directory the parent later opens and reads.
        self._config.artifact_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        result = await session.reset_start(
            ResetStartParams(
                operation_id=f"reset-{self._spec.episode_id}",
                task_id=self._spec.task_id,
                episode_id=self._spec.episode_id,
                # The worker is spawned with a stripped environment, so this RPC
                # field is its ONLY way to learn where published frame bytes are
                # read from. It is the same directory ``_record_observation``
                # verifies against, which is what keeps "where the adapter wrote"
                # and "where the parent reads" a single parent-chosen value.
                artifact_root=str(self._config.artifact_root),
                # The same values ``_launch_and_prepare`` resolved and canaried.
                # They cross only this private pipe; the descriptor on disk
                # carries the refs, and rescue re-resolves at rescue time.
                secrets=self._resolved_secrets,
            ),
            timeout=self._config.reset_timeout,
        )
        self._record_observation(result.observation)

    def _record_observation(self, observation: Observation) -> None:
        """Publish an observation's frames, then its event.

        Artifacts are published FIRST because the verifier resolves every
        reference an event makes; an observation event naming bytes that are
        not yet in the bundle is an invalid bundle, not a race to be tolerated.
        """

        artifacts = []
        for frame in observation.frames:
            data = verify_artifact(self._config.artifact_root, frame.artifact)
            artifacts.append(
                self._publish(
                    data,
                    media_type=frame.artifact.media_type,
                    expected_sha256=frame.artifact.sha256,
                )
            )
        text_artifact = None
        if observation.text:
            text_artifact = self._publish(observation.text.encode("utf-8"), media_type="text/plain")
        self._append(
            "observation",
            ObservationPayload(
                observation_id=observation.observation_id,
                sequence=observation.sequence,
                artifacts=tuple(artifacts),
                text_artifact=text_artifact,
            ),
        )
        self._turns.append(EpisodeTurn(observation=observation))

    async def _step_loop(self) -> None:
        session = self._require_session()
        while True:
            current = session.verifier.current_observation
            assert current is not None
            if self._steps_taken >= self._config.max_steps:
                # Truncation is not a failure: the episode is scored on the
                # state it reached. It is recorded on the LAST step rather than
                # as a new event, which is why it must be applied before the
                # step is written -- see ``_execute_batch``.
                self._truncated = True
                self._truncation_reason = self._truncation_reason or "max-steps"
                return
            # The model is shown its position on the SAME counter the check
            # above enforces, read here -- immediately before the decision --
            # so a cap changed mid-run is stated as the value now in force.
            # The builder renders each turn once, so a re-decide of this turn
            # (a rejection, a challenge) cannot restate a different number.
            self._turns[-1] = self._turns[-1].model_copy(
                update={"step_budget": enforced_position(self._steps_taken, self._config.max_steps)}
            )
            decision = await self._decide(current)
            batch = decision.action_batch
            # The tolerated sibling fields ride the turn, and the update always
            # states the roster of the LAST accepted reply -- empty included.
            # A re-decide for this same turn (a challenged completion) then
            # cannot leave an earlier attempt's correction standing: the
            # client renders whatever the current turn carries, so last-wins is
            # the rule that keeps the note true of the reply it describes. Read
            # with a default for the scripted clients, which have no reply
            # assembly and state no roster at all.
            turn_update: dict[str, Any] = {
                "tolerated_field_names": tuple(getattr(decision, "tolerated_field_names", ()) or ())
            }
            if decision.public_reply is not None:
                # _decide_once has already redacted and published this reply.
                # Keep it on the current observation through _close_turn so
                # accepted replay cannot silently collapse back to actions.
                turn_update["public_reply"] = decision.public_reply
            self._turns[-1] = self._turns[-1].model_copy(update=turn_update)
            terminal = _terminal_kind(batch)
            if terminal == "finish":
                # A ``done`` declaration -- or a ``failed``/``infeasible`` one
                # made before ANY batch executed -- is refused-as-a-claim ONCE
                # (see ``runner.completion``). The second one is always
                # accepted, so the branch below is reached for the answer that
                # ends the episode -- the identical first claim, or an action
                # the model chose when asked again.
                kind = self._completion_gate.should_challenge(
                    finish_claim(batch), executed_steps=self._steps_taken
                )
                if kind is not None:
                    await self._challenge_completion(batch, kind)
                    continue
                self._append_batch(batch, terminal="finish")
                return
            if terminal == "ask_user":
                await self._run_ask(batch)
                continue
            await self._execute_batch(batch)
            if self._last_step_terminated:
                return

    async def _challenge_completion(self, batch: ActionBatch, kind: ChallengeKind) -> None:
        """Refuse this turn's end, and ask the model to check its own claim.

        NOTHING MOVES. The observation is unchanged and the turn does not close,
        so the re-prompt that follows is a decision about the same screen, the
        same way a rejected reply's is: the pending-observation token stays
        armed, no ``action_batch`` is written (an ``action_batch`` with
        ``terminal="finish"`` is the marker of the batch the episode ENDED on,
        and a bundle carrying two of them did not end once), and
        ``_turns[-1].batch`` stays ``None``.

        Evidence first, re-prompt second: the challenge is a conversation turn
        the model was shown, so a bundle sealed by a failure during the next
        call still says what was asked of it.

        The claim is armed for settlement HERE, after the client has accepted
        the turn and the challenge is durable: from this point the episode has a
        declaration outstanding, and if the re-decide never yields an accepted
        batch the claim is what the episode ends on (see
        ``_settle_on_challenged_claim``). Arming before the client answered
        would settle on a claim the model was never asked about.
        """

        text = await self._completion_gate.challenge(batch, self._turns, kind)
        self._append_model_error(CHALLENGE_DIAGNOSTIC_CODES[kind], text)
        self._challenged_finish = batch

    def _settle_on_challenged_claim(self) -> bool:
        """Seal the challenged claim as this episode's terminal, if one is open.

        WHY THIS EXISTS. A gate refuses a terminal claim as-a-claim, so the
        episode does not end on it. Every path back to a decision can also END
        instead -- the corrective-retry ceiling, the empty-truncation retreats,
        an ask nobody answers -- and at zero executed steps those handlers had
        nothing to grade, so they sealed the episode UNSCORED (``model_failure``
        or a cancellation). With the gate off the same model ends scored on the
        very declaration the gate refused, so the gate alone could move an
        episode out of the scored set: the treatment arm would carry a smaller
        denominator in an A/B campaign, which is a bias, not a cosmetic
        difference.

        So the claim stands as the declaration: it is appended as the terminal
        ``action_batch`` -- nothing has moved since it was made, which is
        exactly why the observation it names is still the current one, and why
        a bundle sealed here still ends once -- and the episode is scored on it
        like the accepted second declaration would have been. Both rules are
        covered, because both refuse a claim without ending the episode.

        Zero executed steps is the only case this may decide: once a step has
        landed the existing handlers already grade the state reached, and a
        claim made before that step is not what the environment ended on.
        """

        claim = self._challenged_finish
        if claim is None or self._steps_taken > 0:
            return False
        self._append_batch(claim, terminal="finish")
        return True

    async def _decide(self, observation: Observation) -> Any:
        """Ask the model until it returns a usable batch, within the retry bounds.

        A :class:`DecisionRejected` is a BILLED call whose reply failed strict
        parsing (the first paid episode's ``frame_id "1"`` against a published
        ``"screen"``). It is the model's error, not the provider's, and it is
        recoverable: the client has already folded the rejection into its
        context, so calling ``decide`` again for the same observation is a
        corrective re-prompt. Each attempt -- rejected or not -- writes its own
        request/response/usage triple and counts as a model cycle, because
        each was a real provider call; a rejected one additionally writes a
        retryable ``error`` event naming the defect, so a reader can see the
        correction happen rather than infer it from an extra triple.

        THREE bounds, and they count deliberately different things. A reply
        that arrived as an EMPTY ``length`` truncation -- ``length`` with no
        text and no tool calls, the reasoning model that spent its ENTIRE
        output budget thinking -- is not corrected but RETREATED: the same
        call is re-issued one effort rung lower
        (``MAX_EMPTY_TRUNCATION_RETRIES``), because there is no reply to
        correct and the rung that produced silence will produce silence
        again. Spending the retreat allowance must not eat the corrective
        one, so the two counters are separate; only when the retreats are
        gone does an empty truncation count as an ordinary refusal.

        The corrective bound is ONE flat ceiling, the same for every streak
        shape (see :func:`_rejection_streak_ceiling`): consecutive refusals
        for the observation end it at ``max(max_decision_retries + 2,
        max_rejection_streak)`` refusals -- four by default -- as a
        ``model_failure``. A split that let a CHANGING streak run longer was
        built and rejected: it paid a model for varying its defect rather
        than correcting it, and a two-class oscillation spent its full bound
        (measured). The flat four leaves each measured three-refusal death a
        corrective call while keeping the worst case a hard, billed bound.

        Both bounds existing is the difference between this arm and the
        ordinary harness (``harness/loop.py``), and its absence here is what
        scored three of five canary episodes ZERO on 2026-09-15: the same
        effort was re-prompted until the episode was sealed, while an ordinary
        session on the same route recovered at the rung below.

        The verdict's ``attempts`` is the TOTAL billed calls behind it, retreats
        included, even though only the corrective ones are what exhaust it.
        """

        rejections = 0
        empty_truncations = 0
        # Every billed call that produced no usable batch, counted separately
        # from ``rejections`` because they are no longer the same number: a
        # retreat is a billed call too, and the ``agent_stop`` event's
        # ``attempts`` field means exactly this total (see
        # ``AgentStopPayload``). Reporting the corrective count instead would
        # make a run that spent two extra calls on a retreat look identical to
        # the run it replaced -- the one thing this fix must not do.
        attempts = 0
        while True:
            try:
                return await self._decide_once(observation)
            except _DispatchBudgetStop as stop:
                # A blocked dispatch is not itself a decision attempt.
                stop.attempts = attempts
                raise
            except _DecisionRejection as rejection:
                attempts += 1
                if empty_truncations < MAX_EMPTY_TRUNCATION_RETRIES and self._retreat(rejection):
                    empty_truncations += 1
                    continue
                rejections += 1
                # One flat ceiling, whatever classes the streak landed on: the
                # refusal's class no longer selects the bound, because a
                # shape-sensitive arm paid a model for varying its defect
                # rather than correcting it (see
                # ``_rejection_streak_ceiling``).
                if rejections >= _rejection_streak_ceiling(self._config):
                    raise _ModelFailure(
                        f"model produced no usable decision after {attempts} attempt(s): "
                        f"{rejection.diagnostic}",
                        observation_id=observation.observation_id,
                        attempts=attempts,
                    ) from rejection

    def _retreat(self, rejection: Any) -> bool:
        """Retreat this episode's decision effort one rung, or say why not.

        ``True`` means ``decide`` must be called again for the SAME observation
        and the attempt is a retreat rather than a corrective re-prompt. Every
        reason for ``False`` ends in the ordinary rejection path, which the
        caller owns: the reply was not an empty output-limit truncation (a
        truncation that DID emit text or a call is truncated, not silent -- the
        line ``harness/loop.py`` draws on the same two fields); or the client
        has no retreat to offer (``None`` -- no effort ladder, or already at the
        bottom rung, which is the loop's own ``_lower_effort`` refusal), which
        is also the honest answer for the scripted and historic clients that do
        not model effort at all.

        The effort is the CLIENT's to lower, not the runner's: it is the client
        that holds the model spec and the ladder, and reading the rung off the
        model's own ladder is what keeps this free of provider vocabulary the
        runner may not import. The capability is optional in the same way
        ``model_reply_metadata`` is, so a client that cannot retreat degrades to
        today's behaviour rather than breaking.

        The retreat is recorded where the campaign reads it -- the NEXT
        attempt's ``model_request.reasoning_effort``, beside the reply that
        forced it -- rather than as a new event kind: the attempt already has
        its full triple and its retryable ``error``, and the evidence model's
        kinds are a closed, versioned vocabulary that readers bucket by.

        One step down is not always one smaller ASK, and a reader must not take
        it for one: where a route maps its middle rungs to a single budget
        (DeepSeek's ``low`` and ``high`` both ask 65,536), the second retreat is
        budget-neutral and only the effort parameter changes. On this route
        ``max -> high`` is the step that halves the ask; ``high -> low`` is a
        different rung, not a different budget.
        """

        if not getattr(
            getattr(rejection, "rejection", rejection), "empty_length_truncation", False
        ):
            return False
        lower = getattr(self._model, "retreat_effort", None)
        if lower is None:
            return False
        return lower() is not None

    def _record_blocked_auxiliary(self, account: Any) -> None:
        """Seal real summary work without inventing a decision request or reply."""
        while account.completed_auxiliary:
            charge = account.completed_auxiliary[0]
            usage = charge.usage
            self._append(
                "auxiliary_usage_cost",
                AuxiliaryUsageCostPayload(
                    auxiliary_id=f"aux-{uuid.uuid4().hex[:12]}",
                    purpose=charge.purpose,
                    previous_request_id=self._last_request_id,
                    route=self._spec.requested_route,
                    provider_request_id=charge.provider_request_id,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                    cache_write_tokens=usage.cache_write_tokens,
                    cost_microusd=charge.cost_micros,
                    cost_known=charge.cost_known,
                ),
            )
            self._provider_cost_micros += charge.cost_micros
            self._provider_cost_known = self._provider_cost_known and charge.cost_known
            for name in (
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
            ):
                self._usage_totals[name] = self._usage_totals.get(name, 0) + getattr(usage, name)
            # Only acknowledge after the evidence append succeeded.
            account.completed_auxiliary.pop(0)
        record = account.compaction
        if record is not None:
            artifact = (
                self._publish(record.summary_text.encode("utf-8"), media_type="text/plain")
                if record.summary_text
                else None
            )
            self._append(
                "context_compaction",
                ContextCompactionPayload(
                    compaction_id=f"compaction-{self._model_cycles}-{uuid.uuid4().hex[:12]}",
                    previous_request_id=self._last_request_id,
                    strategy=record.strategy,
                    tokens_before=record.tokens_before,
                    tokens_after=record.tokens_after,
                    frames_dropped=record.frames_dropped,
                    messages_before=record.messages_before,
                    messages_after=record.messages_after,
                    summary_artifact=artifact,
                ),
            )

    async def _decide_once(self, observation: Observation) -> Any:
        """One model call, writing request/response/usage in that exact order.

        The verifier binds a response to its request and a usage record to that
        response, so all three must be written even when the provider reports
        nothing -- a missing usage record leaves an unclosed operation and the
        bundle cannot reach a terminal.
        """
        from local_operator.evaluation.runner.model import (
            DecisionRejected,
            ModelDecision,
        )

        request_id = f"req-{self._model_cycles}-{uuid.uuid4().hex[:12]}"
        message_count = len(self._turns)
        # The provider is called BEFORE the request event is written, even
        # though the three events keep their required request/response/usage
        # order in the journal. A request written first would be left unclosed
        # by a provider failure, and the verifier requires every request to
        # carry its response and usage before any terminal (verify.py:760) --
        # so recording it eagerly would make the failure path unsealable.
        from contextlib import nullcontext

        from local_operator.evaluation.runner.dispatch_account import DispatchBlocked

        account = self._dispatch_account
        account.start_cycle()
        binder = getattr(self._model, "bind_dispatch_account", None)
        binding = binder(account) if binder is not None else nullcontext()
        rejected: DecisionRejected | None = None
        aborted: BaseException | None = None
        try:
            with binding:
                decision = await self._model.decide(
                    observation, tuple(self._turns), action_surface=self._action_surface
                )
        except DispatchBlocked as error:
            self._record_blocked_auxiliary(account)
            raise _DispatchBudgetStop(observation.observation_id, str(error)) from error
        except asyncio.CancelledError:
            try:
                self._record_blocked_auxiliary(account)
            except _EvidenceFailure as error:
                # Keep the snapshot unacknowledged and cancellation primary;
                # the outer writer boundary records truthful abandonment.
                self._cancel_evidence_failure = error
            raise
        except _EvidenceFailure:
            raise
        except DecisionRejected as error:
            # A billed call with an unusable reply. Its evidence is written
            # below exactly like an accepted decision's -- the bundle's
            # counters must stay a pure sum of what was actually spent -- and
            # the rejection is then raised for ``_decide`` to bound.
            rejected = error
            decision = error
        except BaseException as error:
            from local_operator.evaluation.runner.provider_client import (
                ContextUnrecoverableError,
                ProviderStreamAbortedError,
            )

            # When a later compaction or context operation fails, the already
            # paid summary has no decision receipt to carry it. The aborted
            # stream path below DOES carry its folded summary, so recording it
            # separately there would double count the same call.
            if account.completed_auxiliary and not isinstance(error, ProviderStreamAbortedError):
                self._record_blocked_auxiliary(account)

            # The client could not fit the context into the window even after
            # pruning, summarising, and shedding stale observations. That is
            # the harness's limit, not a provider outage, so it must NOT be
            # re-classified as a provider failure: let it propagate so
            # ``_finalize_failure`` records it as a harness (adapter) error
            # and seals unscored — the honest outcome the evidence model
            # supports. A scored truncation is not representable here (the
            # last step's event was already written), and the verifier's
            # one-step-per-batch rule forbids amending it.
            if isinstance(error, ContextUnrecoverableError):
                raise
            if isinstance(error, ProviderStreamAbortedError):
                # A refusal (or an abnormal end) is a BILLED call that produced
                # no reply: the provider read the whole prompt -- 48,000 input
                # tokens in the observed case -- and then declined to answer.
                # So it takes the same path a rejection does and falls THROUGH
                # to the triple below, carrying its own usage. Skipping that
                # wrote no ``usage_cost`` event at all, and ``_reconcile`` then
                # published the resulting zero as an AVAILABLE (measured)
                # figure: a bundle whose only job is honest accounting claiming
                # a spend of nothing for a turn that was paid for. The episode
                # still seals as a provider failure -- that is re-raised after
                # the evidence is written, below.
                aborted = error
                decision = error
            else:
                # Scanned HERE, not only where the message is published: this
                # rendering is truncated on the way into ``_ProviderFailure``,
                # and ``_finalize_failure`` later seals it. A cut applied
                # before any scan severs the canary, so forwarding the
                # redaction set only at the publish site arrives too late to
                # matter.
                raise _ProviderFailure(_diagnostic(error, self._redactions)) from error
        if decision.compaction is not None:
            # Declared BEFORE the request triple: the client rebuilt its
            # context on the way to this request, so the compaction belongs
            # between the previous request's usage receipt and this request
            # (which is where the verifier requires it). The summary the model
            # was handed is an artifact so a reader can see exactly what
            # scaffolding the harness gave it.
            record = decision.compaction
            summary_artifact = None
            if record.summary_text:
                summary_artifact = self._publish(
                    record.summary_text.encode("utf-8"), media_type="text/plain"
                )
            self._append(
                "context_compaction",
                ContextCompactionPayload(
                    compaction_id=f"compaction-{self._model_cycles}-{uuid.uuid4().hex[:12]}",
                    previous_request_id=self._last_request_id,
                    strategy=record.strategy,
                    tokens_before=record.tokens_before,
                    tokens_after=record.tokens_after,
                    frames_dropped=record.frames_dropped,
                    messages_before=record.messages_before,
                    messages_after=record.messages_after,
                    summary_artifact=summary_artifact,
                ),
            )
        # A rejected reply may carry no served route (a scripted client need
        # not know one); the requested route is the honest stand-in because
        # nothing served was accepted.
        served_route = decision.route or self._spec.requested_route
        response_artifact = None
        if isinstance(decision, ModelDecision) and decision.public_reply is not None:
            from local_operator.evaluation.runner.public_reply import (
                redact_public_reply,
            )

            public_reply = redact_public_reply(
                decision.public_reply,
                self._redactions,
                # Re-decoding must read these bytes exactly as the decoder that
                # accepted them did. ``decision.channel_arguments`` is that
                # fact, kept beside the bytes for precisely this boundary:
                # without it a wrapped reply ACCEPTED on the channel refuses
                # here, outside every rejection handler, and seals the episode
                # failed/unscored as an adapter error.
                channel_arguments=decision.channel_arguments,
            )
            decision = decision.model_copy(update={"public_reply": public_reply})
            response_artifact = self._publish(
                public_reply.encode("utf-8"), media_type="application/json"
            )
        self._append(
            "model_request",
            ModelRequestPayload(
                request_id=request_id,
                requested_route=self._spec.requested_route,
                tool_schema_digest=canonical_digest(
                    "runner-tool-schema-v1", self._action_surface.schema()
                ),
                input_tokens=decision.usage.input_tokens,
                message_count=message_count,
                # ``decision`` here is not always a ``ModelDecision``. A
                # rejected reply carries the count honestly, because the
                # request was built and sent before the reply was judged. An
                # ABORTED stream is the case this default exists for: it fails
                # before there is a request object to read, so it cannot know
                # what was offered and records 0 rather than guessing.
                tool_count=getattr(decision, "offered_tool_count", 0),
                prompt_cache_key=decision.prompt_cache_key,
                context_tokens=decision.context_tokens,
                # Read with a default for the same reason as ``tool_count``
                # above: ``decision`` is not always a ``ModelDecision``. It is
                # the rung this request was BUILT with (the client reports what
                # it sent, not what the run was configured with), which is what
                # makes an emptied-budget retry legible -- a retreat shows as a
                # later request whose effort is one rung lower, beside the
                # ``length``/zero-tool-call response that forced it. ``None``
                # for a client that has no effort at all.
                reasoning_effort=getattr(decision, "reasoning_effort", None),
            ),
        )
        self._append(
            "model_response",
            ModelResponsePayload(
                request_id=request_id,
                provider_request_id=decision.provider_request_id,
                requested_route=self._spec.requested_route,
                served_route=served_route,
                stop_reason=decision.stop_reason,
                output_tokens=decision.usage.output_tokens,
                reasoning_tokens=decision.usage.reasoning_tokens,
                cache_read_tokens=decision.usage.cache_read_tokens,
                cache_write_tokens=decision.usage.cache_write_tokens,
                tool_call_count=decision.tool_call_count,
                # Read with a default because ``decision`` is a
                # ``ModelDecision`` only on the accepted path: a rejected or
                # aborted attempt carries its own count (or none), and a
                # scripted client -- which has no reply assembly to speak of --
                # must record 0 rather than claim a strip that never ran.
                stripped_reply_markers=getattr(decision, "stripped_reply_markers", 0),
                redacted_response=response_artifact,
            ),
        )
        # The two reply tolerances are recorded on their OWN kind rather than as
        # fields of the response above, and that is a compatibility constraint:
        # ``event_id`` is a digest over the payload as the current model
        # canonicalizes it, so a field added to ``ModelResponsePayload``
        # re-baselines every ``model_response`` event ever sealed -- making every
        # pre-change bundle fail ``verify_bundle`` and un-recoverable. See
        # ``ReplyTolerancePayload`` for the measurement. Written only when a
        # tolerance FIRED, so its absence reads as zero and an ordinary reply
        # costs no journal line; the recovered rate is this kind's count over
        # ``model_response``.
        tolerated_action_fields = getattr(decision, "tolerated_action_fields", 0)
        leading_framing_bytes = getattr(decision, "leading_framing_bytes", 0)
        if tolerated_action_fields or leading_framing_bytes:
            self._append(
                "reply_tolerance",
                ReplyTolerancePayload(
                    request_id=request_id,
                    tolerated_action_fields=tolerated_action_fields,
                    leading_framing_bytes=leading_framing_bytes,
                ),
            )
        self._append(
            "usage_cost",
            UsageCostPayload(
                request_id=request_id,
                input_tokens=decision.usage.input_tokens,
                output_tokens=decision.usage.output_tokens,
                reasoning_tokens=decision.usage.reasoning_tokens,
                cache_read_tokens=decision.usage.cache_read_tokens,
                cache_write_tokens=decision.usage.cache_write_tokens,
                cost_microusd=decision.cost_micros,
            ),
        )
        # A companion record preserves old usage event hashes and distinguishes
        # a known subtotal from a provider call that could not be priced.
        self._append(
            "cost_coverage",
            CostCoveragePayload(request_id=request_id, cost_known=decision.cost_known),
        )
        # Normal decision usage already includes any summary: acknowledge its
        # pending snapshots only after the usage and coverage events are durable.
        account.completed_auxiliary.clear()
        self._model_cycles += 1
        self._last_request_id = request_id
        self._recent_costs.append(decision.cost_micros)
        self._served_routes.add(
            (
                served_route.provider_id,
                served_route.route_id,
                served_route.model_id,
            )
        )
        self._provider_cost_micros += decision.cost_micros
        self._provider_cost_known = self._provider_cost_known and decision.cost_known
        for name in (
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
        ):
            self._usage_totals[name] = self._usage_totals.get(name, 0) + getattr(
                decision.usage, name
            )
        if aborted is not None:
            # Evidence first, failure second. Everything above ran exactly as it
            # does for a billed decision, so the attempt's request/response/usage
            # triple is now in the journal and the counters include its spend;
            # only now is the episode allowed to die. No ``error`` event is
            # written here because this raise reaches ``_finalize_failure``,
            # which writes the terminal ``category="provider"`` one -- a second
            # would double-count the same failure.
            #
            # The redaction set is forwarded for the reason ``_diagnostic``
            # documents: this message quotes the provider's own prose verbatim,
            # unbounded and unscanned by the client that raised it, so the scan
            # has to happen before the 500-char bound is applied here.
            raise _ProviderFailure(_diagnostic(aborted, self._redactions)) from aborted
        if rejected is not None:
            # The diagnostic is what the model will be shown; it is published
            # as an artifact rather than squeezed into the identifier-shaped
            # ``diagnostic_code`` so the exact correction is auditable.
            #
            # The REPLY is published alongside it, because the diagnostic
            # alone does not say what the model was attempting. A Pydantic
            # error names the fields it refused; it cannot tell a later reader
            # whether the turn was a mistyped keyboard action or a stray
            # sentence after the JSON. Without the reply, diagnosing a
            # rejection class costs a whole re-run of a paid episode.
            #
            # The episode's redaction set is forwarded because this is the one
            # artifact that publishes raw model output: the scan has to happen
            # before the bound, and only this side of the boundary holds the
            # resolved canaries. The class key and stream shape ride along for
            # a reader counting rejection classes and telling an empty reply
            # apart from a discarded one.
            detail = self._publish(
                _rejection_detail(rejected, self._redactions).encode("utf-8"),
                media_type="text/plain",
            )
            self._append(
                "error",
                ErrorPayload(
                    error_id=f"err-{uuid.uuid4().hex[:12]}",
                    category="model",
                    diagnostic_code="decision-rejected",
                    detail_artifact=detail,
                    retryable=True,
                ),
            )
            raise _DecisionRejection(rejected.diagnostic, rejection=rejected) from rejected
        return decision

    def _append_model_error(self, diagnostic_code: str, detail_text: str) -> None:
        """Journal one corrective turn the runner bought, with its own words.

        ``detail_text`` is what the MODEL was shown -- a rejection's diagnostic,
        or a completion challenge -- published as an artifact rather than
        squeezed into the identifier-shaped ``diagnostic_code``, so the exact
        correction stays auditable.

        The code is a PARAMETER because a second correction now rides this same
        kind: the completion gate needed an ``error`` event distinguishable from
        a rejection, and an added payload field would re-baseline every sealed
        ``model_response`` digest while a new event kind would be a schema
        conversation with the verifier. The kind, the category, the
        retryability and the payload SHAPE are deliberately unchanged; only the
        code, which was always a free-form ``StrictIdentifier``, carries the
        difference.
        """

        detail = self._publish(detail_text.encode("utf-8"), media_type="text/plain")
        self._append(
            "error",
            ErrorPayload(
                error_id=f"err-{uuid.uuid4().hex[:12]}",
                category="model",
                diagnostic_code=diagnostic_code,
                detail_artifact=detail,
                retryable=True,
            ),
        )

    def _append_batch(
        self, batch: ActionBatch, *, terminal: Literal["finish", "ask_user"] | None
    ) -> None:
        canonical = batch.to_canonical_json()
        artifact = self._publish(canonical, media_type="application/json")
        self._append(
            "action_batch",
            ActionBatchPayload(
                action_batch_id=_batch_id(batch),
                observation_id=batch.observation_id,
                action_count=len(batch.actions),
                action_artifact=artifact,
                terminal=terminal,
            ),
        )

    async def _execute_batch(self, batch: ActionBatch) -> None:
        """Execute a batch, then write its batch and step evidence.

        The adapter is called BEFORE the ``action_batch`` event is written. The
        journal still carries batch-then-step in the required order, but a
        non-terminal batch that never produced a step is a permanently invalid
        bundle (verify.py:762-766 requires every non-finish batch to have its
        step), so a crash inside ``execute`` must not leave one behind.
        """

        session = self._require_session()
        params = ExecuteParams(
            operation_id=f"exec-{self._steps_taken}-{uuid.uuid4().hex[:12]}",
            action_batch=batch,
            action_batch_id=_adapter_batch_id(batch),
        )
        result = await self._execute_with_observation_recovery(session, params)
        self._append_batch(batch, terminal=None)
        self._steps_taken += 1
        self._guest_actions += len(batch.actions)
        self._close_turn(batch)
        truncated = self._truncated or self._steps_taken >= self._config.max_steps
        reason = self._truncation_reason
        if truncated and reason is None:
            reason = "max-steps"
        detail = self._truncation_detail
        if not truncated:
            # Guards are evaluated HERE, on the post-step snapshot and before
            # the step event is written, for the same reason ``max_steps`` is
            # folded in on this line: truncation is recorded on the last step,
            # and the verifier accepts a truncated last step as the terminal
            # (verify.py's final-step rule). A guard checked at the loop head
            # would fire one step too late, after a non-truncated step had
            # already been written, leaving the bundle without a terminal.
            verdict = self._evaluate_guards(result.observation)
            if verdict is not None:
                truncated = True
                reason = verdict.code
                # Keep the why as well as the code. ``reason`` is a
                # ``StrictIdentifier`` that consumers compare runs on, so it
                # cannot carry the diagnosis; dropping the detail here is what
                # forced every truncation analysis to be re-derived from
                # ``events.jsonl`` by hand. A step-cap truncation has no guard
                # verdict and so no detail -- ``max-steps`` is its own why.
                detail = verdict.detail
        # The step event MUST precede its output observation: the verifier
        # expects the observation it just declared, and reversing the two makes
        # the observation unbound.
        self._append(
            "environment_step",
            EnvironmentStepPayload(
                step_id=result.receipt.operation_id,
                action_batch_id=_batch_id(batch),
                receipt_id=result.receipt.receipt_id,
                input_observation_id=result.receipt.input_observation_id,
                output_observation_id=result.receipt.output_observation_id,
                # PROTOCOL GAP: ``ExecutionReceipt`` carries no termination
                # flag, so an adapter cannot currently say "the environment
                # ended this episode" -- only the model's own FinishAction or
                # our step cap can end the step path. If a future adapter API
                # adds that signal, it must be plumbed through here, or an
                # environment-initiated termination will be silently ignored.
                terminated=False,
                truncated=truncated,
                truncation_reason=reason if truncated else None,
            ),
        )
        self._truncated = truncated
        self._truncation_reason = reason if truncated else None
        self._truncation_detail = detail if truncated else None
        self._last_step_terminated = truncated
        self._record_observation(result.observation)

    async def _execute_with_observation_recovery(
        self, session: VerifiedAdapterSession, params: ExecuteParams
    ) -> ExecuteResult:
        """Execute a batch, re-reading state if the environment briefly went blind.

        WHAT THIS EXISTS FOR. Five paid episodes died between steps 9 and 32,
        each costing $0.12-$0.32, on the same failure: a burstable benchmark VM
        exhausted its CPU credits, its guest screenshot server stopped
        answering for ~25s, and the adapter -- correctly -- refused to build a
        frameless observation for a computer-use model. The actions had already
        landed. Only the read-back was lost, and the episode was destroyed
        along with every valid step before it.

        WHY THIS IS SAFE WHEN RETRYING ``execute`` IS NOT. It does not retry
        the mutation. The adapter declares, by raising
        ``ObservationPhaseError``, that the batch committed and only the
        observation phase failed; the supervisor honours that declaration
        alone, and ``resume_observation`` carries an explicit obligation not to
        re-apply the batch. Every other failure -- a timeout, a dead worker, a
        plain adapter error, anything from an adapter that never adopted the
        contract -- is ambiguous, poisons the session, and ends the episode
        exactly as it did before.

        HONESTY. Each failed attempt is journalled as an ``error`` event with
        the adapter's rendered cause, so a bundle shows the environment
        degrading rather than a suspiciously clean run. Smoothing this over
        silently would make the benchmark's scores dishonest, since a harness
        that hides flaky infrastructure reports it as capability.
        """

        attempts = max(0, self._config.observation_retry_attempts)
        for attempt in range(attempts + 1):
            try:
                if attempt == 0:
                    if self._config.execution_overhead_seconds_per_action:
                        return await session.execute(
                            params,
                            timeout=self._config.step_timeout,
                            execution_overhead_seconds_per_action=(
                                self._config.execution_overhead_seconds_per_action
                            ),
                        )
                    return await session.execute(params, timeout=self._config.step_timeout)
                # Each attempt is its own operation: the worker's replay cache
                # is keyed by operation_id and would hand back the cached
                # FAILURE for a reused key.
                return await session.resume_observation(
                    params.model_copy(
                        update={"operation_id": f"{params.operation_id}-obs{attempt}"}
                    ),
                    timeout=self._config.step_timeout,
                )
            except Exception as error:
                # Exhausted, or a failure whose mutation is ambiguous: let it
                # end the episode. The ORIGINAL error propagates on the last
                # attempt, so the recorded diagnostic names the real fault
                # rather than the recovery that could not fix it.
                #
                # COMMITTED-ONLY, deliberately. This loop's recovery call is
                # ``resume_observation``, whose contract is "the batch committed,
                # skip the re-apply" (see the docstring above). A pre-dispatch
                # refusal (``invalid_state``) did NOT commit, so resuming would
                # be the wrong recovery -- and, if the worker returned to a live
                # state, could return a never-applied batch's observation as the
                # committed sequence. The refusal is handled one level up, at
                # the BRIDGE (``ActionBridge._after_failed_execute``), which
                # re-reads via the read-only ``observe`` seam instead.
                if attempt == attempts or not _observation_phase_failure(error):
                    raise
                self._record_observation_retry(error, attempt + 1, attempts)
                if self._config.observation_retry_delay > 0:
                    await asyncio.sleep(self._config.observation_retry_delay)
        raise AssertionError("unreachable: the loop returns or raises on every path")

    def _record_observation_retry(self, error: Exception, attempt: int, attempts: int) -> None:
        """Journal one degraded read, before the delay rather than after it.

        Written first so a bundle sealed by a crash DURING the backoff still
        carries the evidence of why the harness was waiting. ``retryable`` is
        true because it describes this event, not the episode's fate: an
        exhausted final attempt propagates and is recorded separately by the
        fatal-error path.

        The worker's stderr tail rides here as well as on the fatal path, and
        deliberately: this artifact is written BEFORE the backoff, so it is the
        first thing a reader sees and the only one that survives if the session
        dies while waiting. On the two canary episodes it would have carried
        upstream's own "Failed to get screenshot. Status code: %d" lines at
        the moment the outage started instead of after it had already cost the
        run.
        """

        text = (
            f"observation-phase failure, attempt {attempt} of {attempts}: "
            f"{_diagnostic(error, self._redactions)}"
            + _adapter_stderr_section(self._adapter_stderr(), self._redactions)
        )
        detail = self._publish(text.encode("utf-8"), media_type="text/plain")
        self._append(
            "error",
            ErrorPayload(
                error_id=f"err-{uuid.uuid4().hex[:12]}",
                # The environment failed to answer, not the adapter's logic and
                # not the model. Miscategorising this would let an infrastructure
                # outage be read as an adapter defect.
                category="environment",
                diagnostic_code="observation-phase-retry",
                detail_artifact=detail,
                retryable=True,
            ),
        )

    def _close_turn(self, batch: ActionBatch, *, ask_answer: str | None = None) -> None:
        """Attach the batch just executed to the turn it was decided on.

        The batch is unknown when the turn's observation is recorded, so the
        turn is completed here, before the next observation is appended; the
        model client relies on seeing the batch on turn ``i`` when it renders
        turn ``i+1``.
        """
        if not self._turns:
            return
        last = self._turns[-1]
        update: dict[str, Any] = {"batch": batch}
        if ask_answer is not None:
            update["ask_answer"] = ask_answer
        self._turns[-1] = last.model_copy(update=update)

    def _evaluate_guards(self, latest: Observation) -> GuardVerdict | None:
        """The first ``truncate`` verdict over the post-step snapshot, if any.

        ``latest`` is the observation the step just produced; it is included
        as an undecided turn so a frame-comparison guard sees the screen the
        last action left behind, not only the screens that were acted on.
        """
        if not self._guards:
            return None
        recent = (*self._turns[-RECENT_TURNS_WINDOW:], EpisodeTurn(observation=latest))
        snapshot = GuardInput(
            steps_taken=self._steps_taken,
            max_steps=self._config.max_steps,
            model_cycles=self._model_cycles,
            provider_cost_micros=self._provider_cost_micros,
            provider_cost_known=self._provider_cost_known,
            elapsed_ms=max(0, _now_ms() - self._started_ms),
            usage_totals=dict(self._usage_totals),
            recent_turns=recent,
            recent_costs_micros=tuple(self._recent_costs[-32:]),
            budget=self._spec.budget,
        )
        for guard in self._guards:
            verdict = guard.evaluate(snapshot)
            if verdict.kind == "truncate":
                return verdict
        return None

    async def _run_ask(self, batch: ActionBatch) -> None:
        """Answer an ask, then execute the ask batch like any other.

        The choreography is forced by the verifier's one-batch-per-observation
        rule (verify.py:575-580): the ask cannot be a batch that is written and
        then abandoned, so the answer is obtained FIRST and the ask batch is
        then executed normally, producing the observation the model sees next.
        """

        session = self._require_session()
        # The adapter exchange is keyed by the model's own request ID so the
        # answer is traceable back to the exact action that asked for it.
        ask_id, prompt = _ask_prompt(batch)
        begin = AskUserExchangeParams(
            operation_id=f"ask-begin-{ask_id}",
            episode_id=self._spec.episode_id,
            ask_id=ask_id,
            prompt=prompt,
        )
        session.begin_ask(begin)
        if self._answer_owner == "adapter":
            # The simulator lives behind the adapter boundary. A null-answer
            # exchange generates once; sending a host finish would generate twice.
            result = await session.finish_ask(begin, timeout=self._config.step_timeout)
            answer = result.answer
        else:
            answer = await self._responder.ask(prompt, self._config.ask_deadline_ms)
            if answer is None:
                raise _AskUnanswered(batch.observation_id, ask_id)
            finish = AskUserExchangeParams(
                operation_id=f"ask-finish-{ask_id}",
                episode_id=begin.episode_id,
                ask_id=ask_id,
                prompt=prompt,
                answer=answer,
            )
            result = await session.finish_ask(finish, timeout=self._config.step_timeout)
        # Refusal is a clean, unscored cancellation, never permission to publish
        # a host substitute or a synthetic empty answer into the model history.
        # Only a genuinely UNanswered ask (no answer at all, from either side of
        # the adapter boundary) is an agent stop: a refusal is the harness
        # declining on policy, which scores nothing.
        if answer is None:
            raise _AskUnanswered(batch.observation_id, ask_id)
        if not result.accepted:
            raise _Cancelled("ask-user answer was refused")
        request_artifact = self._publish(prompt.encode("utf-8"), media_type="text/plain")
        response_artifact = self._publish(answer.encode("utf-8"), media_type="text/plain")
        exchange_id = ask_id
        self._append(
            "user_simulator_exchange",
            UserSimulatorExchangePayload(
                exchange_id=exchange_id,
                previous_exchange_id=self._last_exchange_id,
                request_artifact=request_artifact,
                response_artifact=response_artifact,
                receipt_id=canonical_digest(
                    "runner-ask-receipt-v1",
                    {"ask_id": ask_id, "accepted": result.accepted},
                ),
            ),
        )
        self._last_exchange_id = exchange_id
        self._simulator_turns += 1
        # The answer rides on the asking turn so the model client can deliver
        # it with the observation that follows; ``_execute_batch`` then closes
        # the turn with the batch itself.
        self._close_turn(batch, ask_answer=answer)
        # The ask batch is then executed like any other batch: a lone
        # AskUserAction is a legal batch, and executing it is what produces the
        # observation carrying the answer's effect, which the model sees next.
        await self._execute_batch(batch)

    # ------------------------------------------------------------------
    # Terminal paths
    # ------------------------------------------------------------------

    async def _finalize_agent_stop(
        self,
        handshake: Handshake,
        *,
        reason: Literal["model_failure", "ask_unanswered", "budget_exhausted"],
        observation_id: str,
        attempts: int,
        detail: str,
        failure_kind: str | None,
    ) -> EpisodeOutcome:
        """Record the between-steps stop, then score the state reached.

        The session is still alive on both call paths (the provider answered
        every call; only the agent stopped acting), so unlike
        ``_finalize_failure`` this scores rather than sealing unscored -- the
        exact treatment a truncation gets. No ``action_batch`` is written for
        the stopped observation: the verifier's one-batch-per-observation rule
        means that observation never receives one, and the ``agent_stop`` event
        is what records why the rollout ended. ``failure_kind`` is kept
        ("model") on the decision-exhaustion path so the terminal snapshot
        still tells an auditor the score grades a floundering run, not a
        finished one; the verifier requires it to agree with the stop reason.
        """

        detail_artifact = None
        try:
            detail_artifact = self._publish(detail.encode("utf-8"), media_type="text/plain")
        except (_EvidenceFailure, OSError):
            # Best-effort like the fatal-error detail: this runs on a stop
            # path whose whole point is preserving a score, and an
            # unpublishable diagnostic must not cost the bundle its terminal.
            # (A publish that poisoned the writer fails the append below and
            # abandons honestly.)
            detail_artifact = None
        self._append(
            "agent_stop",
            AgentStopPayload(
                stop_id=f"stop-{uuid.uuid4().hex[:12]}",
                reason=reason,
                observation_id=observation_id,
                attempts=attempts,
                detail_artifact=detail_artifact,
            ),
        )
        return await self._finalize_scored(handshake, failure_kind=failure_kind)

    async def _finalize_scored(
        self, handshake: Handshake, *, failure_kind: str | None = None
    ) -> EpisodeOutcome:
        session = self._require_session()
        intent = FinalizationIntent(
            kind="score",
            scorer_id=handshake.metadata.adapter_id,
            # The scorer identity pins the adapter build that graded this run.
            # ``StrictIdentifier`` forbids "+", so the digest is joined with a
            # "-": the value only has to be exact and stable, not semver.
            scorer_version=(
                f"{handshake.metadata.version}-{handshake.metadata.package_digest[:16]}"
            ),
        )
        self._begin_finalization(intent, self._scoring_operation_id)
        try:
            result = await session.score(
                ScoreParams(
                    operation_id=self._scoring_operation_id,
                    episode_id=self._spec.episode_id,
                ),
                timeout=self._config.score_timeout,
                # The timeout sentence carries the step count so a reader of
                # the fatal can tell a legitimate long episode from a wedged
                # scorer without opening the run root (see EpisodeConfig's
                # ``score_timeout`` note for the measured numbers).
                timeout_context=(
                    f"episode ran {self._steps_taken} of {self._config.max_steps} steps"
                ),
            )
            score = result.score
            details_source = None
            if score.details is not None:
                reference = ArtifactRef.model_validate(score.details.model_dump(mode="json"))
                # Staged worker bytes are not durable evidence. Reopen with the
                # bounded verifier; the receipt writer scans and publishes before
                # committing the score. None of these bytes enter model context.
                details_source = verify_artifact(self._config.artifact_root, reference)
            self._append_receipt(
                "scoring_result",
                ScoringResultPayload(
                    finalization_id=self._finalization_id,
                    scoring_operation_id=self._scoring_operation_id,
                    score=score,
                ),
                details_source=details_source,
            )
        except BaseException as error:
            # ADAPTER CONTRACT: ``score()`` returns a SCORED artifact or raises.
            # "Unscored" is a harness decision expressed through the
            # finalization intent, never an adapter return value.
            #
            # ``scoring_start`` is already durable and a scored-intent
            # finalization cannot seal unscored, including when its detail bytes
            # fail verification/publication. Rescue first, then abandon with the
            # existing finalization authority; ordinary failure intent is too late.
            return await self._abandon_after_scoring_failure(error)
        # ``failure_kind`` is None on every deliberate ending and "model" on
        # the agent-stop exhaustion path, where the verifier's laundering
        # guard requires the terminal kind to agree with the stop reason.
        return await self._close_out(score, failure_kind=failure_kind, cancelled=False)

    def _adapter_stderr(self) -> bytes:
        """The adapter worker's retained stderr tail, for a failure artifact.

        The supervisor already drains the worker's stderr into a bounded tail on
        every launch (``MAX_DIAGNOSTIC_TAIL``) and nothing read it, so upstream's
        own explanation for a failed capture reached the parent and was thrown
        away. Reading it needs no adapter change and no new protocol field: the
        bytes are already here.

        Empty for a session that never launched, and for a launcher whose handle
        has no tail (the in-process test seams), so an artifact written without
        one is byte-identical to what it was before this existed.

        ``settled()`` rather than ``bytes()``: the drainer that fills the tail
        runs in another thread, and a failure path can be reached milliseconds
        after the worker wrote -- a scripted episode entirely so -- where a bare
        snapshot misses the lines that explain the failure. The wait is bounded
        (``STDERR_SETTLE_QUIET_S``/``STDERR_SETTLE_TIMEOUT_S``) because it runs
        while sealing a failed episode. A launch seam whose own tail object
        offers only ``bytes()`` still works: a failure path must never raise,
        so the narrower surface degrades to the snapshot.
        """

        tail = getattr(self._supervisor, "stderr_tail", None)
        if tail is None:
            return b""
        settled = getattr(tail, "settled", None)
        return settled() if settled is not None else tail.bytes()

    async def _finalize_failure(self, error: BaseException) -> EpisodeOutcome:
        """Finalize unscored after a mid-episode failure.

        Both branches begin finalization first: ``record_final_lifecycle``
        refuses to write without the finalizing marker, so a crash path that
        skips it has no terminal at all and the bundle can only be abandoned.
        """

        # Three failure classes, each with its own category, unscored reason
        # and lifecycle failure kind, because they answer different questions
        # for whoever reads the bundle: ``provider`` is an outage on the way to
        # the model, ``model`` is the agent under test failing to act, and
        # ``adapter`` (crash) is the harness or environment breaking.
        category: Literal["adapter", "provider", "model"]
        reason: Literal["crash", "infrastructure_failure", "model_failure"]
        failure_kind: Literal["crash", "infrastructure", "model"]
        if isinstance(error, _ProviderFailure):
            category, reason, failure_kind = "provider", "infrastructure_failure", "infrastructure"
        elif isinstance(error, _ModelFailure):
            category, reason, failure_kind = "model", "model_failure", "model"
        else:
            category, reason, failure_kind = "adapter", "crash", "crash"
        # The bounded, redaction-scanned reason for the failure, not just its
        # type. ``diagnostic_code`` is a StrictIdentifier derived from the
        # exception CLASS ("rpcremoteerror"), which is enough to bucket a
        # failure and never enough to diagnose one: the real episode
        # ep-ffda3fc88f81 burned a paid 16-step run and left a reader nothing
        # but that word and a null ``detail_artifact``. The rejected-decision
        # path above already publishes its diagnostic as an artifact for
        # exactly this reason; a fatal error deserves it at least as much,
        # because there is no retry that will produce a second chance to look.
        #
        # ``_failure_detail`` leads with that same ``_diagnostic`` line and
        # then appends the adapter's structured cause when the failure crossed
        # the RPC boundary carrying one -- without it, ep-e46c789ca818 recorded
        # the whole of "adapter_error: adapter operation failed" after 19 billed
        # steps. ``_diagnostic`` itself strips pydantic's ``input_value=`` echo
        # (the one place a resolved secret could surface) and truncates to 500
        # chars, and ``publish_artifact`` independently scans every byte
        # against the episode's RedactionSet.
        #
        # The worker's stderr tail is appended too (``_adapter_stderr``): it is
        # the adapter's own account, upstream's words included, and it is the
        # one source that could explain the two canary crashes whose only
        # recorded fact was a fixed string.
        #
        # That parent scan is NOT a backstop for a secret the harness itself
        # truncated, and must not be read as one. ``assert_clear`` is a
        # SUBSTRING check, so a value already cut by ``_diagnostic``'s 500-char
        # bound (or by the worker's field bounds) no longer matches its canary
        # and the scan returns clean on the surviving prefix. The defence that
        # actually closes that case is ordering: the worker scans the UNBOUNDED
        # string before truncating (``worker._redacted``), so a straddled
        # secret is withheld whole before it ever reaches this side -- and the
        # tail section applies the same order for the same reason.
        detail: Any = None
        try:
            detail = self._publish(
                _failure_detail(
                    error,
                    self._redactions,
                    adapter_stderr=self._adapter_stderr(),
                ).encode("utf-8"),
                media_type="text/plain",
            )
        except (_EvidenceFailure, OSError):
            # Best-effort by design. This runs on the path that is already
            # handling a failure, and an unpublishable detail must never be the
            # reason a bundle loses its terminal -- the code, category and
            # outcome diagnostic still reach the reader without it. ``OSError``
            # is named alongside ``_EvidenceFailure`` because ``publish_artifact``
            # poisons the writer and re-raises a RAW ``OSError`` on ambiguous I/O
            # (ENOSPC/EIO), and ``_publish`` converts only ``EvidenceError`` -- so
            # a disk failure here would otherwise escape ``_finalize_failure`` and
            # cost the bundle its terminal: the exact shape this change removes.
            detail = None
        self._append(
            "error",
            ErrorPayload(
                error_id=f"err-{uuid.uuid4().hex[:12]}",
                category=category,
                diagnostic_code=_diagnostic_code(error),
                detail_artifact=detail,
                retryable=False,
            ),
        )
        self._begin_finalization(FinalizationIntent(kind="unscored"), None)
        score = ScoreArtifact(status="unscored", reason=reason)
        return await self._close_out(
            score,
            failure_kind=failure_kind,
            cancelled=False,
            diagnostic=_diagnostic(error, None),
        )

    async def _finalize_cancelled(self, reason: str) -> EpisodeOutcome:
        self._append(
            "cancel",
            CancelPayload(
                cancellation_id=f"cancel-{uuid.uuid4().hex[:12]}",
                source="harness",
                diagnostic_code="cancelled",
            ),
        )
        self._begin_finalization(FinalizationIntent(kind="unscored"), None)
        score = ScoreArtifact(status="unscored", reason="cancelled")
        return await self._close_out(
            score, failure_kind="cancelled", cancelled=True, diagnostic=reason
        )

    async def _close_out(
        self,
        score: ScoreArtifact,
        *,
        failure_kind: str | None,
        cancelled: bool,
        diagnostic: str | None = None,
    ) -> EpisodeOutcome:
        """Reconcile, clean up, record the terminal snapshot, and seal."""

        writer = self._require_writer()
        reconciliation = self._reconcile()
        self._append_receipt(
            "reconciliation",
            ReconciliationPayload(
                reconciliation_id=reconciliation.reconciliation_id,
                budget_id=reconciliation.budget_id,
                commitment_id=reconciliation.commitment_id,
                reportable=reconciliation.reportable,
                provider_cost_microusd=self._provider_cost_micros,
                environment_cost_microusd=0,
                total_cost_microusd=self._provider_cost_micros,
            ),
        )
        receipts, cleanup_result = await self._run_cleanup()
        rescue_complete: bool | None = None
        if cleanup_result.rescue_required or self._rescue_required:
            rescue_complete = await self._attempt_rescue()
        else:
            # Every declared action confirmed on the live session: this episode
            # owns nothing any more, so its descriptor leaves the rescue inbox.
            # Only this branch holds that confirmation; a rescued episode's
            # descriptor is retired by the rescue path (or the sweep) on a
            # complete aggregate, never here on hope.
            self._retire_descriptor()
        self._append_receipt(
            "cleanup",
            CleanupPayload(
                cleanup_result_id=cleanup_result.cleanup_result_id,
                cleanup_plan_id=self._require_plan().cleanup_plan_id,
                receipt_ids=tuple(receipt.receipt_id for receipt in receipts),
                rescue_required=cleanup_result.rescue_required,
            ),
        )
        reportability = _reportability_label(
            score=score,
            rescue_required=cleanup_result.rescue_required,
            reportable=reconciliation.reportable,
            cancelled=cancelled,
            synthetic_model=self._synthetic_model,
        )
        comparability = _comparability_label(
            requested=self._spec.requested_route,
            served=self._served_routes,
        )
        # ``seal`` accepts only a ``completed`` snapshot (store.py:1359); a
        # failure is carried by ``failure_kind`` plus an unscored artifact, not
        # by a ``failed`` state, which would leave the bundle unsealable.
        self._append_final_lifecycle(
            score=score,
            reconciliation_id=reconciliation.reconciliation_id,
            reportable=reconciliation.reportable,
            cleanup_result_id=cleanup_result.cleanup_result_id,
            rescue_required=cleanup_result.rescue_required,
            failure_kind=failure_kind,
        )
        outcome = self._seal(
            score=score,
            reconciliation_id=reconciliation.reconciliation_id,
            cleanup_result_id=cleanup_result.cleanup_result_id,
            reportability_label=reportability,
            comparability_label=comparability,
        )
        await self._close_session()
        # A leaked resource is a failed episode even when the task itself was
        # scored: ``lifecycle.finish_cleanup`` reaches "failed" on
        # rescue_required for the same reason, and reporting "completed" here
        # would contradict the bundle's own cleanup_incomplete label.
        failed = failure_kind is not None or cleanup_result.rescue_required
        status: EpisodeStatus = "cancelled" if cancelled else ("failed" if failed else "completed")
        return EpisodeOutcome(
            status=status,
            episode_id=self._spec.episode_id,
            bundle_root=Path(writer.root),
            score=outcome.result,
            reportability_label=reportability,
            comparability_label=comparability,
            rescue_required=cleanup_result.rescue_required or self._rescue_required,
            rescue_complete=rescue_complete,
            diagnostic=diagnostic,
            truncation_reason=self._truncation_reason,
            truncation_detail=self._truncation_detail,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _reconcile(self) -> Any:
        """Close the budget with real usage, marking what could not be measured.

        A poisoned session cannot report environment usage, so those resources
        are declared unavailable. That is what makes the episode
        ``budget_unreconciled`` rather than silently reportable.
        """

        measured: dict[str, int] = {
            "provider_input_tokens": self._usage_totals.get("input_tokens", 0),
            "provider_output_tokens": self._usage_totals.get("output_tokens", 0),
            "provider_cache_tokens": (
                self._usage_totals.get("cache_read_tokens", 0)
                + self._usage_totals.get("cache_write_tokens", 0)
            ),
            "provider_usd_micros": self._provider_cost_micros,
            "cloud_usd_micros": 0,
            "instance_milliseconds": max(0, _now_ms() - self._started_ms),
            "wall_milliseconds": max(0, _now_ms() - self._started_ms),
            "model_cycles": self._model_cycles,
            "guest_actions": self._guest_actions,
            "user_simulator_turns": self._simulator_turns,
        }
        unavailable: set[str] = (
            {"cloud_usd_micros", "instance_milliseconds"} if self._rescue_required else set()
        )
        if not self._provider_cost_known:
            unavailable.add("provider_usd_micros")
        usage: list[Usage] = []
        for resource, value in measured.items():
            if resource in unavailable:
                usage.append(
                    UnavailableUsage(
                        resource=resource,  # pyright: ignore[reportArgumentType]
                        reason=(
                            "provider cost could not be determined"
                            if resource == "provider_usd_micros"
                            else "worker terminated before usage could be measured"
                        ),
                    )
                )
            else:
                usage.append(
                    AvailableUsage(
                        resource=resource,  # pyright: ignore[reportArgumentType]
                        value=value,
                    )
                )
        return reconcile_budget(self._spec.budget, self._spec.reservations, usage)

    async def _run_cleanup(self) -> tuple[tuple[CleanupReceipt, ...], Any]:
        """Run cleanup on the live session, or mint incomplete receipts if dead."""

        plan = self._require_plan()
        session = self._session
        receipts: tuple[CleanupReceipt, ...] = ()
        if session is not None and not self._rescue_required:
            try:
                receipts = await session.cleanup(
                    CleanupParams(
                        operation_id=f"cleanup-{self._spec.episode_id}",
                        cleanup_plan=plan,
                        action_ids=tuple(action.action_id for action in plan.actions),
                    ),
                    timeout=self._config.cleanup_timeout,
                )
            except BaseException:
                self._rescue_required = True
                receipts = ()
        if not receipts:
            # A dead worker cannot produce evidence, and "attempted" alone is
            # never evidence of cleanup, so these receipts aggregate as
            # incomplete and force rescue.
            receipts = tuple(_incomplete_receipt(plan, action.action_id) for action in plan.actions)
        return receipts, aggregate_cleanup(plan, receipts)

    async def _attempt_rescue(self) -> bool:
        descriptor = self._descriptor
        if descriptor is None:
            return False
        complete = False
        # BOUNDED, EPISODE-LEVEL retry. The measured leak (2026-10-17,
        # ep-4386740c6af0) failed once, fast and silently, and left its
        # instance running for hours while the descriptor sat in the rescue
        # inbox; a replay of the same descriptor on the same build completed
        # on the first attempt (launch, handshake, all three cleanup actions,
        # close), so one immediate retry covers the transient class. The
        # budget is per EPISODE, not per call: this method is reachable from
        # THREE sites (close-out, _abandon_after_scoring_failure and
        # _abandon_for_evidence), and a per-call bound let one episode launch
        # up to six workers and grow its teardown tail to ~15 minutes. The
        # sweep stays the unbounded net for anything this bound refuses, and
        # the descriptor is retired only on a complete aggregate.
        while self._rescue_launches < _RESCUE_LAUNCH_BUDGET:
            self._rescue_launches += 1
            try:
                # The rescue worker is a fresh process with nothing but the
                # descriptor; it needs the credentials again to tear down.
                # These are the values resolved at launch, so an in-process
                # rescue never re-reads the store mid-failure.
                aggregate = await self._rescue(descriptor, secrets=self._resolved_secrets)
            except (asyncio.CancelledError, KeyboardInterrupt):
                # Cancellation and an operator interrupt outrank the retry: a
                # swallowed CancelledError would launch a second worker after
                # the run was told to stop, and the episode's own shutdown
                # composition owns what happens next.
                raise
            except BaseException:
                continue
            complete = bool(aggregate.complete)
            if complete:
                break
        if complete:
            self._retire_descriptor()
        return complete

    def _retire_descriptor(self) -> None:
        """Unlink this episode's ``rescue.json``; only confirmed-clean callers."""

        if self._descriptor is None:
            return
        try:
            discard_rescue(self._config.rescue_root, self._descriptor)
        except OSError:
            # A descriptor that could not be unlinked is re-rescued by the next
            # sweep (``instance-absent``) -- harmless, and strictly better than
            # failing an already-clean episode over inbox hygiene.
            pass

    def _refuse_undeclared_disclosed_infra(self, requirements: RequirementsResult) -> None:
        """Refuse a disclosed infra value the adapter build does not understand.

        ``inspect_requirements`` is the only signal that distinguishes two
        adapter builds carrying the SAME version string, which is exactly the
        situation here: the OSWorld adapter source gained AWS_INSTANCE_TYPE
        without a distribution bump (the bump was withheld on purpose, because
        it feeds ``_release_digest`` and would have falsified the pinned
        attestation of what the paid pilot ran on). Version therefore cannot
        tell the builds apart -- the declared requirement set can, and the
        runner already makes this call, so nothing new crosses the wire and no
        schema version changes.

        Matched by NAME rather than by the ``required`` flag: these values are
        optional by construction (an operator knob defaults to absent), so the
        flag says nothing about whether the adapter understands the name.
        """

        declared = {requirement.name for requirement in requirements.requirements}
        supplied = {value.name for value in self._spec.infra_values}
        undeclared = sorted((supplied & _DISCLOSED_INFRA_VALUES) - declared)
        if undeclared:
            raise UndeclaredDisclosedInfra(
                f"adapter {self._selector.adapter_id!r} version "
                f"{self._selector.version!r} does not declare {undeclared}, so the "
                "value would be silently ignored while the evidence bundle "
                "recorded it as applied; rebuild the adapter workspace and "
                "selector, or drop the value"
            )

    def _build_manifest(self, handshake: Handshake, plan: CleanupPlan) -> EvidenceManifest:
        spec = self._spec
        return EvidenceManifest(
            episode_id=spec.episode_id,
            harness_version=spec.harness_version,
            harness_git_revision=spec.harness_git_revision,
            adapter_id=handshake.metadata.adapter_id,
            adapter_version=handshake.metadata.version,
            benchmark_id=spec.benchmark_id,
            benchmark_release=spec.benchmark_release,
            task_id=spec.task_id,
            task_digest=spec.task_digest,
            input_digest=spec.input_digest,
            requested_route=spec.requested_route,
            fallback_policy=spec.fallback_policy,
            environment_digest=spec.environment_digest,
            environment_release=spec.environment_release,
            dependency_plan_id=spec.dependency_plan.plan_id,
            budget_id=spec.budget.budget_id,
            cleanup_plan_id=plan.cleanup_plan_id,
            config_digest=spec.config_digest,
            created_wall_time_ms=self._started_ms,
            # The same negotiated schema builds the prompt and gates admission.
            # Publish it, not merely a digest with no reproducible preimage; old
            # sealed bundles retain their original metadata and canonical bytes.
            metadata={
                **dict(spec.metadata),
                "action_surface": canonical_bytes(self._action_surface.schema()).decode("utf-8"),
                # Reply fields are NOT tools. Keep their advertised schema and
                # identity separate, and absent for clients that never used it.
                **getattr(self._model, "model_reply_metadata", {}),
            },
        )

    def _append(self, kind: Any, payload: Any) -> None:
        writer = self._require_writer()
        try:
            writer.append(kind, payload)
        except (EvidenceError, OSError) as error:
            raise _EvidenceFailure(_diagnostic(error, None), operation=f"append:{kind}") from error

    def _append_receipt(
        self, kind: str, payload: Any, *, details_source: bytes | None = None
    ) -> None:
        writer = self._require_writer()
        try:
            if kind == "reconciliation":
                writer.record_reconciliation(payload)
            elif kind == "cleanup":
                writer.record_cleanup(payload)
            else:
                writer.record_scoring_result(payload, details_source=details_source)
        except (EvidenceError, OSError) as error:
            raise _EvidenceFailure(_diagnostic(error, None), operation=f"receipt:{kind}") from error

    def _publish(self, data: bytes, *, media_type: str, expected_sha256: str | None = None) -> Any:
        writer = self._require_writer()
        try:
            return writer.publish_artifact(
                data, media_type=media_type, expected_sha256=expected_sha256
            )
        except (EvidenceError, OSError) as error:
            raise _EvidenceFailure(_diagnostic(error, None), operation="publish") from error

    def _begin_finalization(self, intent: FinalizationIntent, operation: str | None) -> None:
        writer = self._require_writer()
        try:
            writer.begin_finalization(self._finalization_id, operation, intent)
        except (EvidenceError, OSError) as error:
            raise _EvidenceFailure(
                _diagnostic(error, None), operation="begin_finalization"
            ) from error
        self._finalization_begun = True

    def _append_lifecycle(self, lifecycle: EpisodeLifecycle, *, state: str) -> None:
        # This is the journal's FIRST lifecycle link, so it must declare no
        # predecessor: the verifier chains lifecycle events against the events
        # it has actually seen, not against the in-process state machine, which
        # already advanced through planned/preflighted/authorized to get here.
        self._append(
            "lifecycle_transition",
            LifecycleTransitionPayload(
                previous_state_id=None,
                state_id=lifecycle.state_id,
                state=state,  # pyright: ignore[reportArgumentType]
                preflight_seal_id=lifecycle.preflight_seal_id,
                commitment_id=lifecycle.commitment_id,
            ),
        )

    def _append_final_lifecycle(
        self,
        *,
        score: ScoreArtifact,
        reconciliation_id: str,
        reportable: bool,
        cleanup_result_id: str,
        rescue_required: bool,
        failure_kind: str | None,
    ) -> None:
        writer = self._require_writer()
        lifecycle = self._lifecycle
        assert lifecycle is not None
        payload = LifecycleTransitionPayload(
            previous_state_id=lifecycle.state_id,
            state_id=canonical_digest(
                "runner-terminal-state-v1",
                {
                    "episode_id": self._spec.episode_id,
                    "finalization_id": self._finalization_id,
                    "score_id": score.score_id,
                },
            ),
            state="completed",
            finalization_id=self._finalization_id,
            preflight_seal_id=self._spec.preflight.seal_id,
            commitment_id=lifecycle.commitment_id,
            reconciliation_id=reconciliation_id,
            reconciliation_reportable=reportable,
            score_id=score.score_id,
            cleanup_result_id=cleanup_result_id,
            rescue_required=rescue_required,
            failure_kind=failure_kind,  # pyright: ignore[reportArgumentType]
        )
        try:
            writer.record_final_lifecycle(payload)
        except (EvidenceError, OSError) as error:
            raise _EvidenceFailure(_diagnostic(error, None), operation="lifecycle") from error

    def _seal(
        self,
        *,
        score: ScoreArtifact,
        reconciliation_id: str,
        cleanup_result_id: str,
        reportability_label: str,
        comparability_label: str,
    ) -> Any:
        writer = self._require_writer()
        lifecycle = self._lifecycle
        assert lifecycle is not None
        draft = OutcomeDraft(
            finalization_id=self._finalization_id,
            preflight_seal_id=self._spec.preflight.seal_id,
            commitment_id=lifecycle.commitment_id,
            reconciliation_id=reconciliation_id,
            cleanup_result_id=cleanup_result_id,
            result=score,
            reportability_label=reportability_label,  # pyright: ignore[reportArgumentType]
            comparability_label=comparability_label,  # pyright: ignore[reportArgumentType]
            ended_wall_time_ms=_now_ms(),
        )
        try:
            return writer.seal(draft)
        except (EvidenceError, OSError) as error:
            raise _EvidenceFailure(_diagnostic(error, None), operation="seal") from error

    def _publish_failure_diagnostic(
        self,
        error: BaseException,
        *,
        layer: Literal["evidence", "adapter", "internal"],
        phase: str,
        operation: str | None,
        category: Literal["scorer", "infrastructure"],
    ) -> None:
        """Best-effort: leave a bounded, redacted diagnosis in the bundle.

        WHY IT EXISTS. Measured on the OSWorld campaign (2026-10-17), two of
        five scoring attempts abandoned with the single string
        ``evidencefailure`` and nothing else: ``_abandon_after_scoring_failure``
        recorded only ``_diagnostic_code(error)``, so the exception TYPE and
        TEXT were discarded and a canary refusal, a judge outage and a
        serialization bug were indistinguishable after the fact. A third
        episode died as ``evidence-write-failed`` with the raising OSError
        nowhere on disk. This publishes what those paths throw away: layer,
        phase, the failing operation, the exception class, a bounded message,
        and -- for a failed write -- the errno symbol, its strerror and the
        bundle path element, never any content.

        FAIL-OPEN BOUNDARY -- this is the whole contract, stated once here and
        relied on by both callers: NOTHING this method does may change the
        outcome of the abandonment that follows. Every step swallows its own
        failure, so whichever of the ways below breaks, the abandonment that
        follows records the SAME status and the SAME diagnostic string it
        records with no diagnostic at all. That is the acceptance criterion, and
        it is pinned by same-code control tests (diagnostic monkeypatched to a
        no-op, compared on status and string) for each way.

        Three measured corrections to an earlier, falsified claim here:

        * A failed diagnostic publish used to POISON the writer, because
          ``_publish_artifact`` poisons on any ``OSError``. Review measured an
          ENOSPC on this ~3 KB artifact turning a control ``abandoned`` into
          ``abandonment_failed``: the diagnostic was losing the bundle it was
          meant to explain. ``publish_failure_diagnostic`` therefore runs with
          ``best_effort``, which cleans its temp and never poisons -- the bytes
          are disposable, unlike durable evidence.
        * The artifact is published BEFORE the event that references it, so a
          refused event would orphan it and ``abandon()`` rejects that. Every
          abandonment path now runs ``_discard_orphaned_artifacts`` before its
          terminal, which removes bytes no journal record names. That is what
          keeps the orphan case from arising where today's abandonment
          succeeds.
        * The event append itself can fail at the JOURNAL (an ENOSPC on its
          bytes), and the writer's ordinary policy for that is to poison -- a
          permanent state in which even ``abandon()`` is refused. Review
          measured exactly that: control ``abandoned``, subject
          ``abandonment_failed``. ``record_failure_diagnostic`` therefore
          appends with a rollback: on failure the journal is truncated back to
          its pre-append length and fsynced, and the writer stays open. If the
          rollback cannot be proven, the writer still poisons -- an unknown
          journal tail is not something to keep writing into.

        Both writes go through the writer's existing scanned, bounded,
        fsynced artifact machinery (``publish_failure_diagnostic`` /
        ``record_failure_diagnostic``); there is deliberately no second
        evidence path.
        """

        writer = self._writer
        if writer is None:
            return
        try:
            text = _failure_diagnostic_text(
                error,
                redactions=self._redactions,
                layer=layer,
                phase=phase,
                operation=operation,
            )
        except BaseException:
            # Rendering is pure, but this path must not be able to raise for
            # any reason at all -- including a future edit here.
            return
        detail = None
        try:
            detail = writer.publish_failure_diagnostic(text.encode("utf-8"))
        except BaseException:
            # Includes the redaction scanner refusing the bytes: a diagnostic
            # that cannot be cleared is DROPPED rather than published in part.
            # The class and layer still reach the event below.
            detail = None
        code = f"{layer}-{_diagnostic_code(error)}"[:64].rstrip("-")
        try:
            writer.record_failure_diagnostic(
                ErrorPayload(
                    error_id=f"err-{uuid.uuid4().hex[:12]}",
                    category=category,
                    diagnostic_code=code,
                    detail_artifact=detail,
                    retryable=False,
                )
            )
        except BaseException:
            # See the fail-open paragraph above: on any writer where this
            # raises, the abandonment that follows reports the disk truth
            # exactly as it did before this diagnostic existed.
            return

    async def _abandon_after_scoring_failure(self, error: BaseException) -> EpisodeOutcome:
        writer = self._require_writer()
        rescue_complete = await self._attempt_rescue()
        await self._emergency_teardown()
        # Diagnosis BEFORE the terminal: the abandonment is the last durable
        # write a scored intent can make, so anything recorded after it is lost.
        # An ``_EvidenceFailure`` raised by a receipt already names the write
        # that broke; only a genuine scoring failure falls back to the scoring
        # operation id.
        self._publish_failure_diagnostic(
            error,
            layer=_failure_layer(error),
            phase="scoring",
            operation=getattr(error, "operation", None) or self._scoring_operation_id,
            category="scorer",
        )
        # The diagnostic's own event can be refused (a redaction canary can
        # match its identifier payload) without poisoning the writer, which
        # leaves the artifact unreferenced and makes ``abandon()`` refuse the
        # whole bundle. Every other abandonment path sweeps; this one has to as
        # well, or a diagnostic that was meant to preserve a terminal loses it.
        self._discard_orphaned_artifacts(writer)
        status: EpisodeStatus = "abandoned"
        detail = _diagnostic_code(error)
        try:
            record = writer.abandon("ambiguous_finalization", detail)
            detail = record.diagnostic_code
        except (EvidenceError, OSError) as abandonment_error:
            # A detail or receipt fsync can poison the writer after evaluation.
            # Like _abandon_for_evidence, report the actual unsealed disk state;
            # recovery requires a fresh writer, never a second evaluator call.
            status = "abandonment_failed"
            detail = (
                f"{detail}; abandonment refused: {_diagnostic(abandonment_error, self._redactions)}"
            )
        return EpisodeOutcome(
            status=status,
            episode_id=self._spec.episode_id,
            bundle_root=Path(writer.root),
            rescue_required=True,
            rescue_complete=rescue_complete,
            diagnostic=detail,
        )

    async def _abandon_for_evidence(
        self, detail: str, error: BaseException | None = None
    ) -> EpisodeOutcome:
        """The writer is unusable; rescue first because cloud safety needs no writer."""

        rescue_complete = await self._attempt_rescue()
        await self._emergency_teardown()
        # Same ordering rule as the scoring path: diagnose before the terminal.
        # ``error`` is optional because this method's contract is a rendered
        # string; the two call sites pass the object so the class, the failing
        # write, its errno and its path element are recorded rather than only
        # the prose in ``detail``.
        if error is not None:
            self._publish_failure_diagnostic(
                error,
                layer="evidence",
                phase="evidence",
                operation=getattr(error, "operation", None),
                category="infrastructure",
            )
        writer = self._writer
        root = Path(writer.root) if writer is not None else None
        status: EpisodeStatus = "abandoned"
        if writer is not None:
            self._discard_orphaned_artifacts(writer)
            # The reason is phase-dependent for the same reason as the
            # last-resort path: once ``finalization_start`` is durable the
            # record refuses finalization authority on anything but
            # ``ambiguous_finalization``, and a ValueError from that model
            # would escape this method and strand the bundle with no terminal
            # at all.
            reason = (
                "ambiguous_finalization" if self._finalization_begun else "infrastructure_failure"
            )
            try:
                writer.abandon(reason, "evidence-write-failed")
            except EvidenceError as error:
                # NEVER swallow this. `abandon()` independently re-verifies the
                # bundle and refuses on any error-severity issue, so a terminal
                # is not always recordable -- most commonly when an `append`
                # failed AFTER its artifact was already published, leaving an
                # `artifact_unreferenced` orphan that the gate rejects.
                #
                # Reporting "abandoned" over a bundle whose terminal_state is
                # still "open" is precisely the false claim this slice exists to
                # prevent, so the returned status now matches the disk and names
                # the reason. The bundle stays unsealed and recoverable, which
                # is a real state an operator can act on.
                status = "abandonment_failed"
                detail = f"{detail}; abandonment refused: {_diagnostic(error, None)}"
        return EpisodeOutcome(
            status=status,
            episode_id=self._spec.episode_id,
            bundle_root=root,
            rescue_required=True,
            rescue_complete=rescue_complete,
            diagnostic=detail,
        )

    async def _abandon_after_unexpected_failure(self, error: BaseException) -> EpisodeOutcome:
        """Record a failure that escaped the handled paths, then abandon.

        WHY THIS EXISTS. The two measured episodes (2026-10-17, task_015 and
        task_021) exited rc=1 after a PASSED preflight, each bundle holding
        only preflight, the budget commitment and the running lifecycle: no
        error event, no outcome, no abandonment, ``state: open``. Nothing in
        the bundle said whether the run died on an allocation failure, a setup
        exception or a kill, and every tally had to infer the deaths from a
        MISSING record. The shape is possible because the handlers inside
        ``_execute`` can themselves raise (a raw ``OSError`` from a write on
        the failure path is the measured one), and ``_run_with_bundle`` only
        caught ``_EvidenceFailure`` -- so the writer closed and the bundle was
        stranded open.

        FAIL-OPEN, same boundary as the diagnostic itself: this handler writes
        what it can and returns an outcome; it never re-raises the original
        failure and never lets its own writes change the terminal. If the
        writer cannot take either write, the outcome reports what is actually
        on disk (``abandonment_failed``), exactly as the other abandon paths
        do.

        CANCELLATION is recorded synchronously and without the rescue/teardown
        awaits: a cancelled task re-raises at the next ``await``, so awaiting
        here would lose the record and defeat the point. The writer's methods
        are synchronous, which is what makes a terminal possible on this path
        at all.
        """

        cancelled = isinstance(error, asyncio.CancelledError)
        writer = self._writer
        self._publish_failure_diagnostic(
            error,
            layer=_failure_layer(error),
            phase="run",
            operation="execute",
            category="infrastructure",
        )
        if writer is None:
            return EpisodeOutcome(
                status="failed",
                episode_id=self._spec.episode_id,
                bundle_root=None,
                rescue_required=self._rescue_required,
                diagnostic=_diagnostic(error, self._redactions),
            )
        rescue_complete: bool | None = None
        if cancelled:
            # No awaits on a cancelled task: each one re-raises immediately.
            # The writer's diagnostic and abandon calls are synchronous, which
            # is what makes a terminal possible here at all; teardown is left to
            # the rescue sweep, whose descriptor is already durable.
            pass
        else:
            rescue_complete = await self._attempt_rescue()
            await self._emergency_teardown()
        status: EpisodeStatus = "abandoned"
        detail = _diagnostic_code(error)
        # ``ambiguous_finalization`` is the only reason the record accepts once
        # ``finalization_start`` is durable; before that, an ordinary
        # infrastructure abandonment is the truthful one.
        reason = "ambiguous_finalization" if self._finalization_begun else "infrastructure_failure"
        self._discard_orphaned_artifacts(writer)
        try:
            record = writer.abandon(reason, detail)
            detail = record.diagnostic_code
        except (EvidenceError, OSError) as abandonment_error:
            status = "abandonment_failed"
            detail = (
                f"{detail}; abandonment refused: {_diagnostic(abandonment_error, self._redactions)}"
            )
        if cancelled:
            # Record, then re-raise: the terminal is durable and the caller
            # still sees the cancellation it caused. Swallowing it here would
            # report a completed outcome for stopped work.
            raise error
        return EpisodeOutcome(
            status=status,
            episode_id=self._spec.episode_id,
            bundle_root=Path(writer.root),
            rescue_required=True,
            rescue_complete=rescue_complete,
            diagnostic=detail,
        )

    def _discard_orphaned_artifacts(self, writer: EvidenceWriter) -> None:
        """Best-effort: drop artifact bytes no record names, so a terminal is recordable.

        Every abandonment path re-verifies the bundle first, and a single
        ``artifact_unreferenced`` orphan -- an artifact published by a failure
        path whose own event never landed -- makes it refuse. The sweep itself
        is explained on ``EvidenceWriter.discard_unreferenced_artifacts``; here
        it is deliberately swallowed, because it must never change what the
        abandonment reports: if the sweep cannot run, the caller proceeds to
        ``abandon()`` and reports exactly what the disk says, as before.
        """

        try:
            writer.discard_unreferenced_artifacts()
        except BaseException:
            return

    async def _close_session(self) -> None:
        session = self._session
        supervisor = self._supervisor
        if session is not None and not self._rescue_required:
            try:
                await session.close(
                    CloseParams(
                        operation_id=f"close-{self._spec.episode_id}",
                        episode_id=self._spec.episode_id,
                    ),
                    timeout=self._config.cleanup_timeout,
                )
            except BaseException:
                pass
        if supervisor is not None:
            try:
                await supervisor.terminate()
            except BaseException:
                pass

    async def _emergency_teardown(self) -> None:
        supervisor = self._supervisor
        if supervisor is not None:
            try:
                await supervisor.terminate()
            except BaseException:
                pass

    def _require_writer(self) -> EvidenceWriter:
        writer = self._writer
        assert writer is not None
        return writer

    def _require_session(self) -> VerifiedAdapterSession:
        session = self._session
        assert session is not None
        return session

    def _require_plan(self) -> CleanupPlan:
        plan = self._cleanup_plan
        assert plan is not None
        return plan


class _ProviderFailure(Exception):
    """A terminal model-provider error after the client exhausted its retries."""


class _DecisionRejection(Exception):
    """One billed reply failed parsing; its evidence is already written.

    Raised by ``_decide_once`` AFTER the attempt's triple and its retryable
    ``error`` event are in the journal, so ``_decide`` can count it against
    the retry bound without touching evidence itself.

    ``rejection`` is the client exception this wraps, carried WHOLE rather than
    reduced to its prose. The bound ``_decide`` applies now depends on one fact
    about the reply the client measured -- whether it was an EMPTY output-limit
    truncation, the one shape answered with a lower effort instead of a
    corrective re-prompt -- and re-deriving that from the diagnostic text here
    is precisely the string-matching fragility the client-side classification
    exists to remove. Everything the bundle records still comes from the
    original attempt; this object is only what the retry loop holds.
    """

    def __init__(self, diagnostic: str, *, rejection: Any | None = None) -> None:
        super().__init__(diagnostic)
        self.diagnostic = diagnostic
        self.rejection = rejection


class _ModelFailure(Exception):
    """The model spent its corrective re-prompts without a usable decision.

    Distinct from ``_ProviderFailure`` because every call was answered and
    billed: the provider worked, the agent under test did not. The bundle
    seals ``category="model"`` / ``reason="model_failure"`` so a run that
    ended this way is never counted as an infrastructure outage.

    Carries the observation the model was deciding on and the billed attempt
    count so the between-steps ``agent_stop`` event can name exactly where
    and after how many attempts the episode stopped.
    """

    def __init__(self, message: str, *, observation_id: str, attempts: int) -> None:
        super().__init__(message)
        self.observation_id = observation_id
        self.attempts = attempts


class _AskUnanswered(_Cancelled):
    """An ask went unanswered: no answer exists and none may be invented.

    Subclasses ``_Cancelled`` because the invariant is the same -- a host
    substitute or synthetic empty answer must never reach the model history
    -- but carries the observation the asking batch was decided on so the
    runner can record a scored ``agent_stop`` when the episode already has
    gradable state. A REFUSED answer stays a plain ``_Cancelled``: refusal is
    the harness declining on policy, not a human who does not exist.
    """

    def __init__(self, observation_id: str, ask_id: str) -> None:
        super().__init__("ask-user was not answered")
        self.observation_id = observation_id
        self.ask_id = ask_id


def _reportability_label(
    *,
    score: ScoreArtifact,
    rescue_required: bool,
    reportable: bool,
    cancelled: bool,
    synthetic_model: bool = False,
) -> str:
    """Pick the single most severe label.

    Precedence is cleanup_incomplete > budget_unreconciled > unscored, because
    a leaked resource is a worse claim about the run than an unclosed budget,
    which in turn matters more than a missing score. ``synthetic_model`` sits
    last: it only decides whether a run that would otherwise be reportable
    is, because a scripted model's bundle is otherwise indistinguishable from
    a real result, and every more severe label already says "not a result".
    """

    if rescue_required:
        return "cleanup_incomplete"
    if not reportable:
        return "budget_unreconciled"
    if cancelled:
        return "cancelled"
    if score.status != "scored":
        return "unscored"
    if synthetic_model:
        return "synthetic_model"
    return "reportable"


def _comparability_label(
    *,
    requested: RouteIdentity,
    served: set[tuple[str, str, str]],
) -> str:
    """Report a route change, which is the whole reason the served route is carried.

    A silent provider fallback is exactly what invalidates a comparison against
    runs that held the pinned route, so a run that drifted must not seal as
    ``comparable`` however well it scored. A run that made no model call has
    nothing to contradict its pin and stays comparable.
    """

    pinned = (requested.provider_id, requested.route_id, requested.model_id)
    if served - {pinned}:
        return "route_changed"
    return "comparable"


def _terminal_kind(batch: ActionBatch) -> Literal["finish", "ask_user"] | None:
    for action in batch.actions:
        if isinstance(action, FinishAction):
            return "finish"
        if isinstance(action, AskUserAction):
            return "ask_user"
    return None


def _ask_prompt(batch: ActionBatch) -> tuple[str, str]:
    """Return the ask's protocol request ID and its question text."""

    for action in batch.actions:
        if isinstance(action, AskUserAction):
            return action.request_id, action.question
    raise ValueError("batch carries no ask-user action")


def _batch_id(batch: ActionBatch) -> str:
    return f"batch-{_adapter_batch_id(batch)[:24]}"


def _adapter_batch_id(batch: ActionBatch) -> str:
    return canonical_digest("adapter-action-batch-v1", batch)


def _incomplete_receipt(plan: CleanupPlan, action_id: str) -> CleanupReceipt:
    from local_operator.evaluation.lifecycle import record_cleanup

    return record_cleanup(
        plan,
        action_id,
        status="failed",
        evidence_code="worker-unavailable",
        duration_ms=0,
    )


def _failure_detail(
    error: BaseException,
    redactions: RedactionSet | None = None,
    *,
    adapter_stderr: bytes = b"",
) -> str:
    """The fatal-error artifact: the diagnostic, plus the adapter's own cause.

    ``_diagnostic`` is also the ``outcome.diagnostic`` field and is bounded at
    500 characters for that reason. An adapter's structured cause -- type,
    message, method, operation ID, cause chain and worker-side frames -- is
    legitimately longer than that, and truncating it here would reintroduce
    exactly the loss this artifact exists to prevent, one layer further out.
    So the artifact carries both: the same first line a reader sees in the
    outcome, then the full structured detail when the failure crossed the
    adapter boundary carrying one.

    ``adapter_stderr`` is the worker's own stderr tail (see
    ``EpisodeRunner._adapter_stderr``). It is appended as a THIRD section and
    only when it has content, so a launcher that has no tail -- every
    in-process test seam, and any adapter process whose stderr stayed empty --
    produces byte-identical text to what this function produced before.

    The adapter-supplied fields below were bounded and canary-checked on the
    WORKER side before they crossed (``worker._error_detail``). The SUMMARY
    line is not: it renders a local exception -- including a provider error the
    worker never saw -- so ``redactions`` is forwarded to ``_diagnostic``,
    which scans before truncating. ``publish_artifact`` scans these bytes too,
    but cannot be relied on for a value the harness itself already cut: its
    substring check no longer matches a severed canary, which is precisely how
    a truncate-then-scan ordering seals a partial credential.
    """

    summary = _diagnostic(error, redactions)
    section = _adapter_stderr_section(adapter_stderr, redactions)
    detail = getattr(error, "detail", None)
    if detail is None or not hasattr(detail, "render"):
        # No structured boundary detail: the summary is the whole artifact, and
        # it stays byte-identical to what it was before a tail existed.
        return summary + section
    lines = [
        summary,
        "",
        "--- adapter detail ---",
        f"exception_type: {detail.exception_type}",
        f"message: {detail.message}",
        f"method: {detail.method}",
    ]
    if detail.operation_id is not None:
        lines.append(
            f"operation_id: {detail.operation_id}"
        )  # i18n: ignore failure-artifact diagnostic
    for index, cause in enumerate(detail.causes, start=1):
        lines.append(
            f"cause[{index}]: {cause.exception_type}: {cause.message}"
        )  # i18n: ignore failure-artifact diagnostic
    for frame in detail.frames:
        lines.append(
            f"  at {frame.file}:{frame.line} in {frame.function}"
        )  # i18n: ignore failure-artifact diagnostic
    # ``section`` carries its own leading blank line, so the artifact ends on
    # the tail when there is one and is unchanged when there is not.
    return "\n".join(lines) + section


#: How much of the adapter worker's retained stderr a failure artifact carries.
#:
#: The supervisor already keeps a bounded 64 KiB tail (``MAX_DIAGNOSTIC_TAIL``),
#: so this is a second, tighter bound on what a bundle should embed: the LAST
#: lines are the ones that name the failure, and an artifact that is mostly
#: library chatter costs a reader more than it tells them.
MAX_STDERR_TAIL_CHARS = 4096

#: How much of an exception's rendered message a failure diagnostic carries.
#:
#: The artifact exists to be READ by whoever triages a failed benchmark run, and
#: the operator's budget for it is a few KB: the useful part of a judge or
#: syscall message is its head, and an unbounded Pydantic rendering can be
#: megabytes. Applied AFTER the redaction scan, never before -- see
#: ``_diagnostic_value`` for why the order is the security property.
MAX_FAILURE_DIAGNOSTIC_CHARS = 2000


def _adapter_stderr_section(adapter_stderr: bytes, redactions: RedactionSet | None) -> str:
    """Render the worker's stderr tail for a failure artifact, or nothing.

    WHY THE HARNESS AND NOT THE ADAPTER. The supervisor drains the worker's
    stderr into a bounded tail on every launch and NOTHING read it. Upstream's
    own explanation for a failed capture -- "Failed to get screenshot. Status
    code: %d", the exception that was raised, a library traceback -- therefore
    arrived in the parent and was discarded, and a bundle could name only a
    fixed string for a failure that cost two canary episodes $1.08 and $2.24.
    Recovering it needs no adapter contract change, and putting it here rather
    than on the adapter wire keeps it out of a size-bounded protocol field.

    ORDER IS THE SECURITY PROPERTY, exactly as in ``_diagnostic`` and
    ``worker._redacted``: the FULL decoded tail is scanned BEFORE the bound is
    applied. ``assert_clear`` is a substring check, so bounding first would
    sever a canary straddling the cut and the surviving prefix would be
    published clean -- and ``publish_artifact``, applying the same substring
    semantics to the bytes it receives, would agree. A tail that trips the scan
    is withheld WHOLE rather than masked, because a partial still narrows the
    secret for whoever holds the bundle.

    The tail is third-party text and cannot be structured, so unlike the
    adapter's bounded cause it is exactly the case that scan exists for.
    """

    if not adapter_stderr:
        return ""
    text = adapter_stderr.decode("utf-8", errors="replace")
    if not text.strip():
        return ""
    if redactions is not None:
        try:
            redactions.assert_clear(text)
        except ValueError:
            return "\n\n--- adapter stderr tail ---\n" + WITHHELD
    return "\n\n--- adapter stderr tail ---\n" + text[-MAX_STDERR_TAIL_CHARS:]


def _rejection_detail(rejected: Any, redactions: RedactionSet | None) -> str:
    """The rejection artifact: why the reply was refused AND what it said.

    ``redactions`` is REQUIRED rather than defaulted, exactly as in
    ``_diagnostic``: this is the one artifact that publishes raw model output,
    so the UNSAFE call -- publishing unscanned -- must not be the shorter one to
    write. Every call site therefore has to state which of the two cases it is:
    the episode's set, or an explicit ``None`` meaning "this rendering is
    in-process only and never reaches evidence".

    Three parts in a fixed order a script can rely on: the harness's model-facing
    diagnostic, then the CLASS KEY and per-attempt STREAM SHAPE when the client
    recorded them, and finally the model's own words. The first line is unchanged
    from before this artifact learned to carry classes, so anything reading a
    rejection artifact's first line keeps working.

    The class key is what makes a batch of bundles countable: deriving a
    rejection class from Pydantic prose after the fact is guesswork, and the
    prose used to be the only thing recorded. The stream shape answers the one
    question the reply cannot: a refusal whose reply is empty may have been
    EMPTY or DISCARDED, and the delta counts tell those apart. The same line
    carries ``stripped_reply_markers``, which answers the other question the
    reply cannot: whether the reply it shows was the reply that arrived, or one
    with a provider's boundary token already removed from its head.

    The reply is redaction-scanned and bounded by
    :func:`rejected_reply_evidence`, which fails closed and WHOLE -- so a reply
    that cannot be cleared is replaced by a marker rather than being published
    in part, and the diagnostic above it still makes the rejection readable.
    A client that did not capture the reply -- every implementation of the
    protocol is free not to -- degrades to the diagnostic (and class) alone
    rather than emitting an empty section that reads as "the model said nothing".
    """

    from local_operator.evaluation.runner.public_reply import rejected_reply_evidence

    sections = [rejected.diagnostic]
    class_key = getattr(rejected, "class_key", None)
    if isinstance(class_key, str) and class_key:
        sections.append(
            f"class: {_header_value(class_key)}"
        )  # i18n: ignore failure-artifact diagnostic
    shape = getattr(rejected, "stream_shape", None)
    if shape is not None:
        channel = "read" if getattr(rejected, "channel_read", False) else "prose"
        if channel == "read":
            # Rendered only when the client RECORDED the count. ``prose=0`` is a
            # reading -- a genuinely silent turn, the class the widening exists
            # for -- so a ``DecisionRejected`` built without the field (a test
            # double, or a future second model client) omits the clause rather
            # than claiming that reading.
            prose_chars = getattr(rejected, "channel_prose_chars", None)
            if prose_chars is not None:
                channel += f"(prose={prose_chars})"
        # ``stripped_reply_markers`` is not a provider event count, and it rides
        # on this line anyway: the line is the artifact's one per-ATTEMPT record,
        # and the reader needs it beside the counts because it explains them.
        # Without it, a refusal whose reply lost a provider boundary token reads
        # exactly like one that arrived broken -- the reply section shows the
        # version already judged (marker gone), so the artifact would have no
        # evidence that anything was removed, which is the "quietly mangling a
        # reply" failure the tally exists to prevent.
        sections.append(
            # i18n: ignore failure-artifact diagnostic
            "stream: "
            f"content_deltas={shape.content_deltas} "
            f"reasoning_deltas={shape.reasoning_deltas} "
            f"tool_call_deltas={shape.tool_call_deltas} "
            f"stop={_header_value(shape.stop)} "
            # WHICH channel was judged and what arrived on it, beside the counts
            # that say how much arrived. The counts alone cannot separate the two
            # refusals that look identical in a bundle and are not: the model's
            # PROSE not beginning with '{', and a complete decision arriving as a
            # tool call under a name the harness did not read. The second was 178
            # of this arm's 204 ``leading-delimiter`` refusals (recounted
            # 2026-09-25 over ``~/worktrees/osworld/runs``), and nothing in the
            # artifact named the channel or the call, so the class was
            # undiagnosable without paying for the run again. ``channel=read``
            # states the harness read the tool-call channel; ``tool_calls=[...]``
            # is what the stream called its calls, empty when it carried none.
            # Both are model-authored text and go through ``_header_value`` for
            # the reason ``stop`` does: a name is not a line of its own.
            #
            # ``prose=<n>`` rides on the ``read`` branch and is the count of
            # CHARACTERS of prose that branch set aside (see
            # ``channel_prose_chars``). It is what makes the widening's collateral
            # countable: ``read(prose=0)`` is the silent reply the widening exists
            # for, while a later arm can ask how often a turn answered on BOTH
            # channels and had its prose dropped -- a fact a sealed bundle could
            # not show at all while ``content_deltas`` was the only count beside
            # it, because that counts stream events, not the text judged. The
            # clause is OMITTED when the client recorded no count, so an
            # unrecorded refusal cannot read as ``prose=0``.
            f"channel={channel} "
            f"tool_calls=[{_header_value(shape.tool_call_names)}] "
            f"stripped_reply_markers={getattr(rejected, 'stripped_reply_markers', 0)}"
        )
    # ``evidence_reply`` is the boundary that may carry the reply into evidence;
    # ``reply`` is the history rendering and is the fallback for a client that
    # never recorded the two separately.
    reply = getattr(rejected, "evidence_reply", None)
    if reply is None:
        reply = getattr(rejected, "reply", None)
    if not reply:
        return "\n".join(sections)
    rendered = rejected_reply_evidence(reply, redactions)
    sections.extend(["", "--- rejected reply ---", rendered])
    return "\n".join(sections)


def _header_value(value: str) -> str:
    """A value safe to place inside a one-line artifact header.

    The stop marker and the class key are TEXT, and the artifact's reader relies
    on a fixed section order: a marker carrying a newline would otherwise open a
    line that reads like another header, and a control character could hide the
    rest of the section behind a terminal's interpretation of it. Escaped rather
    than truncated -- the builder's 64-character bound does not neutralise a
    short injection -- and ``unicode_escape`` leaves an ordinary ASCII marker
    byte-identical to what the provider sent, so ``stop=stop`` still reads as
    the marker itself.
    """

    return value.encode("unicode_escape").decode("ascii")


def _render_error(error: BaseException) -> str:
    """Render an exception without pydantic's embedded input values.

    A ``ValidationError``'s ``str()`` embeds ``input_value=<head>...<tail>`` for
    every failing field, and the one model on this boundary that carries secret
    bytes is ``ResolvedSecret`` -- so quoting it into evidence is a leak the
    resolvers cannot prevent, because the value arrived as an INPUT. Only the
    model title, the field location and the error type are kept.

    Shared by ``_diagnostic`` and the failure diagnostic, deliberately: the
    failure diagnostic publishes to a durable artifact, and a second rendering
    written beside this one is the way the ``include_input=False`` guarantee
    gets lost. Every string that reaches either path goes through here.
    """

    if isinstance(error, ValidationError):
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['type']}"
            for item in error.errors(include_input=False, include_url=False)
        )
        return f"ValidationError: {error.title} ({details})"
    return f"{type(error).__name__}: {error}"


def _diagnostic(error: BaseException, redactions: RedactionSet | None) -> str:
    """Render an error for ``EpisodeOutcome.diagnostic`` without its inputs.

    ORDER IS THE SECURITY PROPERTY, exactly as in ``worker._redacted``: when
    ``redactions`` is supplied the rendered string is scanned BEFORE the 500
    character bound is applied. ``RedactionSet.assert_clear`` is a SUBSTRING
    check, so truncating first severs the canary and the surviving prefix is
    returned verbatim -- and ``publish_artifact``'s own scan then returns clean
    on those bytes for the same reason, sealing them into the bundle. Measured
    on a provider-style error echoing a request URL: 63 characters of an API
    key survived, scan blind.

    ``redactions`` is REQUIRED rather than defaulted, and that is deliberate
    after three separate instances of this same inversion (R1 in the worker,
    R2 here, R2-1 on the provider path) each slipped through because the
    UNSAFE call was the shorter one to write. With no default, every call site
    has to state which of the two cases it is: a set, or an explicit ``None``
    meaning "this rendering is in-process only and never reaches evidence".
    A fourth site cannot now be added by omission -- only by asserting
    something a reviewer can see and challenge.

    A pydantic ``ValidationError``'s ``str()`` embeds ``input_value=<head>…<tail>``
    for every failing field. The one model on this boundary that carries
    secret bytes is ``ResolvedSecret``, and a value the wire bound refuses
    (a PEM-shaped credential past ``max_length``) would otherwise be quoted
    straight into the outcome JSON that a paid run redirects into its durable
    root. The resolvers already translate that case to a name-only error;
    this is the second line, for ANY validation error on any path: only the
    model title, the field location and the error type are kept, never the
    input. The location itself is safe -- it is a field NAME (``secrets``,
    ``1``, ``value``), not the secret's name or bytes.
    """

    rendered = _render_error(error)
    if redactions is not None:
        try:
            # The FULL rendering, before the bound is applied.
            redactions.assert_clear(rendered)
        except ValueError:
            # Fails CLOSED and whole, never masked: a partial still narrows the
            # secret. The exception TYPE is kept because it cannot carry
            # adapter or provider data and is what makes the failure bucketable
            # at all -- losing it would undo this PR's own purpose.
            return f"{type(error).__name__}: {WITHHELD}"
    return rendered[:500]


def _observation_phase_failure(error: BaseException) -> bool:
    """Is this the one failure a re-read can recover -- as the ADAPTER declared it?

    Mirrors ``supervisor._mutation_committed`` and must keep mirroring it: the
    supervisor decides whether the session SURVIVES the failure, and this
    decides whether the runner tries again. If the runner ever retried a case
    the supervisor poisoned, every attempt would fail on the poison gate and
    the episode would pay the full backoff before dying anyway.

    Kept as a separate predicate rather than imported so each module states the
    condition it depends on, and both are pinned by tests that break if one
    drifts.
    """

    return (
        isinstance(error, RpcRemoteError)
        and error.code == "adapter_error"
        and error.detail is not None
        and error.detail.phase == "observation"
    )


def _refused_before_dispatch(error: BaseException) -> bool:
    """Did the WORKER refuse the call before any adapter code ran?

    WHY THIS EXISTS (the accuracy loss it closes). A paid episode ran 257
    action batches and then died unscoreable: the guest screenshot transport
    exhausted its retries (the recognised, committed ``phase=observation``
    class) and then the NEXT read-back answered ``invalid_state`` instead. That
    code is emitted by ``Worker._handle`` BEFORE ``_dispatch``
    (``adapters/worker.py``), so the adapter saw nothing of this call and the
    guest state is exactly what it was after the committed failure: a REFUSAL,
    not an ambiguous mutation. Because the whole re-bind apparatus is gated on
    error CLASS, the one changed costume mid-retry defeated it and 257 applied
    steps were discarded with ``score=null``.

    A refusal is *safer* to re-bind than the committed class, not less: there
    is no partially-applied batch to wonder about, only a read the environment
    refused to answer. So the single read-only re-bind is admitted for it too.

    THE ONE EXCLUSION. ``begin_rescue``-unsupported also answers
    ``invalid_state`` (``worker.py`` ``AdapterRescueUnsupported``), but it is
    not reachable here: rescue runs on a fresh worker through ``run_rescue``'s
    ``_call_raw``, never through the mutating/observation paths this predicate
    gates, so no text match is needed to keep it out.
    """

    return isinstance(error, RpcRemoteError) and error.code == "invalid_state"


def _not_applied_failure(error: BaseException) -> bool:
    """Did the ADAPTER declare that no part of the batch reached the environment?

    Mirrors ``supervisor._declared_not_applied`` and must keep mirroring it:
    the supervisor keeps the session usable on exactly this shape, and the
    bridge's re-bind ``observe`` would hit the poison gate on any case the
    supervisor did not. Both are pinned by lockstep tests.

    WHY IT EXISTS. ``ActionNotAppliedError`` (``adapters/api.py``) crossed the
    worker as ``phase == "unknown"`` before schema 1.7, so a failure the
    adapter KNEW applied nothing ("guest action 1 was not attempted; no input
    was sent") ended the episode as an ambiguous mutation: 10 of 20 OSWorld
    2.1 offline episodes on arm main16, discarding up to 478 applied steps.

    Like ``_refused_before_dispatch`` it admits the read-only re-bind ONLY;
    the read-back retry loops keep the committed-only predicate.
    """

    return (
        isinstance(error, RpcRemoteError)
        and error.code == "adapter_error"
        and error.detail is not None
        and error.detail.phase == "not_applied"
    )


def _rebindable_failure(error: BaseException) -> bool:
    """The failures for which the ONE read-only re-bind may run.

    Either the adapter declared the batch committed and only the read-back was
    lost (``_observation_phase_failure``), or the worker refused before any
    adapter code ran (``_refused_before_dispatch``), or the adapter declared
    that no part of the batch was applied (``_not_applied_failure``).
    Everything else stays ambiguous, poisons the session and ends the episode
    exactly as before.

    THE ONLY CONSUMER is ``ActionBridge._after_failed_execute``, whose recovery
    is a fresh read-only ``observe``. It must NOT gate ``resume_observation``
    (``_execute_with_observation_recovery``): a refusal did not commit, so
    "skip the re-apply and resume" is the wrong recovery and could accept a
    never-applied batch's observation as committed. The retry loop therefore
    keeps the committed-only predicate.
    """

    return (
        _observation_phase_failure(error)
        or _refused_before_dispatch(error)
        or _not_applied_failure(error)
    )


def _failure_layer(error: BaseException) -> Literal["evidence", "adapter", "internal"]:
    """Which layer a scoring failure came from, for the failure diagnostic.

    The three buckets are the ones a reader has to tell apart before knowing
    what to fix, and they were indistinguishable when only
    ``_diagnostic_code(error)`` reached the abandonment:

    * ``evidence`` -- the bundle could not take the score (the redaction canary
      refusing the details capture, an unpublishable receipt, a write).
    * ``adapter`` -- the scorer itself failed to answer: a worker death, an
      RPC refusal, a deadline. The provider/judge side broke, not the harness.
    * ``internal`` -- anything else. Deliberately its own bucket rather than
      being filed either way: an unexpected exception is a harness bug, and
      calling it an adapter failure would point the reader at the wrong code.
    """

    # Evidence first: an ``_EvidenceFailure`` is the harness's own write
    # failing, and ``EvidenceError``/OSError are its causes. The adapter branch
    # must still come BEFORE the bare ``OSError`` test, because
    # ``TimeoutError`` and ``ConnectionError`` are OSError subclasses -- a
    # judge deadline judged in that order was filed as ``evidence``.
    if isinstance(error, (_EvidenceFailure, EvidenceError)):
        return "evidence"
    if isinstance(
        error,
        (
            RpcRemoteError,
            SupervisionError,
            TimeoutError,
            asyncio.TimeoutError,
            ConnectionError,
        ),
    ):
        return "adapter"
    if isinstance(error, OSError):
        return "evidence"
    return "internal"


def _first_os_error(error: BaseException) -> OSError | None:
    """The nearest ``OSError`` in an exception's cause chain, if any.

    The evidence layer wraps and re-wraps: ``_EvidenceFailure`` carries the
    rendered text, its ``__cause__`` is usually an ``EvidenceError``, and the
    actual failing syscall's ``OSError`` can sit one or two links below that.
    The chain is walked rather than assumed to be one link deep, and both
    ``__cause__`` and ``__context__`` are followed because a re-raise inside a
    handler leaves the latter set. Bounded so a cycle (a cause chain is not
    required to be acyclic) cannot turn a failure path into a hang.
    """

    seen: set[int] = set()
    current: BaseException | None = error
    for _ in range(8):
        if current is None or id(current) in seen:
            return None
        seen.add(id(current))
        if isinstance(current, OSError):
            return current
        current = current.__cause__ or current.__context__
    return None


def _diagnostic_value(value: str, redactions: RedactionSet | None, *, limit: int) -> str:
    """Scan BEFORE bounding, then truncate -- the order is the security property.

    The same inversion ``_diagnostic`` documents applies here: a canary that is
    cut by the bound no longer matches, and the surviving prefix would be
    published. So the FULL value is scanned whole and replaced by ``WITHHELD``
    when it cannot be cleared, exactly as the adapter's own renderings are.

    A single value is withheld rather than the whole artifact: the class name
    and the failing operation are identifiers, not content, and losing them
    would undo the point of this artifact. The caller still publishes the rest.
    """

    if redactions is not None:
        try:
            redactions.assert_clear(value)
        except ValueError:
            return WITHHELD
    return value[:limit]


def _failure_message(error: BaseException) -> str:
    """The artifact's ``message:`` line, with an OSError's filename removed.

    ``str(OSError(EIO, "Input/output error", "/abs/path/events.jsonl"))``
    embeds the FULL path, which would re-leak on the message line what the
    dedicated ``path:`` field reduces to a basename one line below it. The
    errno and strerror are not lost -- they are the two fields above. Every
    other exception keeps ``_render_error``'s validation-safe rendering.
    """

    if isinstance(error, OSError):
        return f"{type(error).__name__}: [Errno {error.errno}] {error.strerror or ''}".strip()
    return _render_error(error)


def _failure_diagnostic_text(
    error: BaseException,
    *,
    redactions: RedactionSet | None,
    layer: str,
    phase: str,
    operation: str | None,
) -> str:
    """The failure diagnostic's one-line-per-fact text body, a few KB at most.

    Fields, in this order, all bounded and individually redaction-scanned:

    * ``layer`` -- evidence / adapter / internal (see
      ``_failure_layer``) and ``phase`` -- ``scoring`` or ``evidence``.
    * ``operation`` -- the scoring operation ID on the scoring path, or the
      failing durable write on the evidence path (``append:observation``,
      ``publish``, ``receipt:scoring_result``, ``seal``...).
    * ``exception`` -- the class name, which is what makes failures countable
      without a message parser.
    * ``message`` -- ``str(error)`` bounded to ``MAX_FAILURE_DIAGNOSTIC_CHARS``.
    * ``errno`` / ``strerror`` / ``path`` -- only when an ``OSError`` is in the
      chain: the symbol (``ENOSPC``), the libc text, and the BASENAME of the
      path being written. A basename can name the file (``events.jsonl``, a
      temp artifact) and never carries evidence content; directories are
      dropped because the bundle root is already known from the record.

    The exception TYPE and TEXT are the two things the abandonment threw away;
    everything else here is what turns a bare code into a diagnosis.
    """

    # ``_render_error``, never ``str(error)``: a pydantic ValidationError's
    # default rendering embeds ``input_value=``, which can quote the secret
    # that failed validation. This artifact is durable evidence.
    message = _diagnostic_value(
        _failure_message(error), redactions, limit=MAX_FAILURE_DIAGNOSTIC_CHARS
    )
    lines = [
        f"layer: {_diagnostic_value(layer, redactions, limit=32)}",
        f"phase: {_diagnostic_value(phase, redactions, limit=64)}",
        f"operation: {_diagnostic_value(operation or 'unknown', redactions, limit=128)}",
        f"exception: {_diagnostic_value(type(error).__name__, redactions, limit=128)}",
        f"message: {message}",
    ]
    cause = _first_os_error(error)
    if cause is not None:
        symbol = errno.errorcode.get(cause.errno) if cause.errno is not None else None
        lines.append(
            f"errno: {_diagnostic_value(symbol or 'unknown', redactions, limit=32)}"
        )  # i18n: ignore failure-artifact diagnostic
        lines.append(
            # i18n: ignore failure-artifact diagnostic
            # ``or ""``, never ``str(cause)``: ``OSError(EIO, None, "<path>")``
            # renders the full path, re-leaking what ``path:`` reduced to a
            # basename one line above.
            f"strerror: {_diagnostic_value(cause.strerror or '', redactions, limit=256)}"
        )
        if cause.filename is not None:
            element = os.path.basename(str(cause.filename)) or "?"
            lines.append(
                f"path: {_diagnostic_value(element, redactions, limit=256)}"
            )  # i18n: ignore failure-artifact diagnostic
    return "\n".join(lines) + "\n"


def _diagnostic_code(error: BaseException) -> str:
    """Derive a ``StrictIdentifier`` diagnostic code from an exception type.

    The identifier pattern forbids a leading separator, and private exception
    names here begin with an underscore, so the result is stripped and given a
    stable fallback rather than being allowed to fail validation on a path that
    is already handling a failure.
    """

    raw = "".join(char if char.isalnum() else "-" for char in type(error).__name__.lower()).strip(
        "-"
    )
    return raw[:64] or "unknown-error"


def _now_ms() -> int:
    return int(time.time_ns() // 1_000_000)
