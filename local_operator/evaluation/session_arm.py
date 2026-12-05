"""The benchmark's session engagement: an episode that runs AS a session.

WHAT THIS IS. Design ``docs/design/sdk-engagement.md`` §6: the benchmark stops
hand-building a reply channel and drives the SAME session object the TUI,
``lop exec`` and the mobile runtime drive, with the episode's computer-use
actions exported as a per-session MCP server (``action_server.py``). This
module is the engagement glue: it declares that server in the episode's own
scratch root, hosts the bridge the server forwards calls to, opens the session
through ``local_operator.sdk``, records the one event stream, and (in
``run_session_episode``) drives one whole episode -- launch, reset, session
turn, score, cleanup, close.

WHY THIS MODULE IS NOT IN ``runner/``. The runner core (``evaluation/runner``)
must never import the application: an episode has to be reproducible from its
pinned inputs, and the isolation test asserts that boundary. This module is
deliberately on the OTHER side of that boundary -- it exists precisely to hand
the episode the real session -- so nothing under ``runner/`` may import it,
and it lives beside the evaluation package's other consumer-facing modules.
The old arm imports nothing from here; the two modes are chosen by the run
script and the reply channel's semantics are untouched.

THE TWO HALVES OF THE BRIDGE. ``ActionBridge`` (episode side) owns the token
discipline, the step budget, and the execution seam; the MCP server (child
side) owns nothing but the wire. Calls arrive one per connection, are
serialized here, and carry exactly the shape ``runner/action_tool.py``
projects -- the batch models, the refusals and their hints are imported from
there rather than re-stated, so the MCP channel and the loop-driven channel
cannot drift apart.

STATUS VOCABULARY (the pilot arm's record, not the sealed-bundle format).
``run_session_episode`` returns a :class:`SessionArmOutcome` with one of:
``completed`` (the model declared finish), ``agent_stop`` (the turn ended
without a terminal batch), ``truncated`` (the step budget ended the run; the
state reached is still scored), ``failed_pre_bundle`` (the environment never
came up, including a REFUSAL TO START: the record sink refuses before
``launch`` when the volume cannot hold the expected record plus its seal
reserve), ``failed`` (the run died mid-episode -- a bridge that could not
re-establish its observation binding after a transport failure ends here too,
with ``terminal_reason: "bridge-wedged"``, and never as ``agent_stop``, which
reads as the model giving up).

``terminal_reason`` NAMES the ending and is never left ``None``: the
terminalled paths carry ``finish`` / ``max-steps`` / ``bridge-wedged``; an
``agent_stop`` carries the end-of-turn fact that ended the turn
(``no-tool-call``, ``completion-claim``, ``empty-message``, ``provider-error``
-- with the classified category in ``diagnostic`` -- ``no-progress``,
``gate-stop``, ``wall-bound``, ``aborted``, ``stopped``, or a cut-off cause
token such as ``continuation-limit``); a ``failed`` / ``failed_pre_bundle``
carries the phase it died in (``environment-setup``, ``environment-allocation``,
``record-sink``, ``session-arm``, else its exception class kebabed). The
tokens are read from the shared end-of-turn vocabulary -- the final
``agent_end`` frame, the terminal assistant message, the driver's own wall
bound -- so no adapter-specific state is consulted (see
``_agent_stop_terminal_reason`` and ``_failure_terminal_reason``).

The record is a directory with ``events.jsonl`` (the session's own event
stream, via ``headless_print.printable_event`` -- the same projection ``exec
--json`` prints), ``outcome.json``, ``score.json``, and -- while the run is
live -- ``seal.reserve``, the pre-allocated margin the seal spends when the
volume is full. It is deliberately NOT the sealed evidence-bundle format:
converging the pilot's record onto the campaign format is the next arm's
decision, and claiming comparability early would be the one thing a benchmark
must not do.

DURABILITY IS PART OF THE RECORD, not a wrapper around it (``record_sink``
carries the full account and the measurements): a shared volume that fills
mid-run may cost the record's tail, but it must never again cost the run. A
torn record still returns the run's real status, steps and score, and says so
in ``record_incomplete``/``record_diagnostic`` -- measured 2026-09-28, two
episodes whose interactions completed were sealed ``failed / steps: 0`` by a
single sink write meeting ENOSPC, destroying $2.8 of committed spend and
reading as "the arm failed to act".
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from local_operator.owned_process import OwnerStatusChannel

from local_operator import sdk
from local_operator.evaluation.action_server import (
    SERVER_NAME,
    WIRE_READ_LIMIT_BYTES,
    decode_call,
    encode_response,
    surface_to_json,
)
from local_operator.evaluation.action_surface import ActionSurface
from local_operator.evaluation.adapters.api import (
    ADAPTER_SCHEMA_VERSION,
    AskUserExchangeParams,
    AskUserExchangeResult,
    CleanupParams,
    CloseParams,
    ExecuteParams,
    Handshake,
    InspectRequirementsParams,
    ObserveParams,
    PrepareParams,
    RequirementsResult,
    RescueDescriptor,
    ResetStartParams,
    ResolvedSecret,
    ScoreParams,
)
from local_operator.evaluation.adapters.supervisor import (
    AdapterSupervisor,
    AmbiguousRebindCleared,
    HostVerifier,
    VerifiedAdapterSession,
    discard_rescue,
    persist_rescue,
    run_rescue,
)
from local_operator.evaluation.completion_verifier import (
    RUN_COMMAND_SLACK_S,
    verdict_disposition,
)
from local_operator.evaluation.lifecycle import (
    CleanupAction,
    CleanupPlan,
    aggregate_cleanup,
)
from local_operator.evaluation.protocol import (
    ActionBatch,
    AskUserAction,
    FinishAction,
    Observation,
)
from local_operator.evaluation.receipts import BudgetAuthorization, CappedAllowance
from local_operator.evaluation.record_sink import RecordSink, RecordSinkError
from local_operator.evaluation.runner.action_tool import (
    ACTION_TOOL_NAME,
    PendingObservationToken,
    _build_batch,
    _no_pending_refusal,
    _refusal,
)
from local_operator.evaluation.runner.completion import (
    PREMATURE_TERMINAL_CHALLENGES,
    challenge_kind,
    finish_claim,
)
from local_operator.evaluation.runner.episode import (
    _PROVISIONAL_CLEANUP_ACTION,
    EpisodeConfig,
    EpisodeSpec,
    UndeclaredDisclosedInfra,
    _not_applied_failure,
    _observation_phase_failure,
    _rebindable_failure,
    _terminal_kind,
)
from local_operator.evaluation.runner.guards import (
    RECENT_TURNS_WINDOW,
    TURN_WINDOW_GUARD_TYPES,
    EpisodeGuard,
    GuardInput,
    GuardVerdict,
    describe_progress_policy,
)
from local_operator.evaluation.runner.model import EpisodeTurn
from local_operator.evaluation.runner.provider_client import (
    DEFAULT_KEEP_RECENT_FRAMES,
    DEFAULT_REBUILD_EVERY_FRAMES,
    OBSERVATION_MARKER_GUIDE,
    _ContextBuilder,
    build_completion_challenge,
)
from local_operator.evaluation.runner.public_reply import tolerated_fields_note
from local_operator.evaluation.runner.step_budget import (
    StepPosition,
    enforced_position,
    restate_step_budget,
)
from local_operator.harness.request_admission import RequestAdmissionRefused
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    ImageContent,
    Message,
    MessageEndEvent,
    TextContent,
    ToolExecutionEndEvent,
    TurnEndEvent,
)
from local_operator.headless_print import printable_event
from local_operator.incidents import classify_incident, render_cut_off_reason
from local_operator.mcp.config import load_all_mcp_configs
from local_operator.mcp.tool_bridge import create_mcp_tool_name
from local_operator.session.request_observation import RequestFinalObservation
from local_operator.session.spec import ApprovalPolicy, SessionRoots, SessionSpec

#: The engagement mode's identifier in the run script, and in every record this
#: module writes. Spelled once so a comparison can never read two spellings of
#: the same arm as two arms.
SESSION_ARM_ID = "session"

#: How the episode's session is asked to behave. ``auto()`` is exec ``--yolo``
#: semantics -- the same posture the repo's own benchmark drives the product
#: with (``docs/BENCHMARKS.md``: "one ``local_operator.cli exec --json --yolo``
#: run per task"), and the honest posture for an unattended episode: a gate
#: that refuses a call "because nobody can be asked" would be measuring the
#: harness's refusal, not the model. The reply-channel arm has no gates at
#: all, so auto() is also its closest parity.
SESSION_APPROVALS = ApprovalPolicy.auto()

#: The first prompt's protocol paragraph. The action tool's own description
#: (shared with the loop-driven tool) carries the per-call contract; this adds
#: only what the episode knows: which tool name the actions reached the session
#: as, and how the episode ends. Everything else the model needs is on the
#: schema.
PROMPT_HEADER = (
    "Act on the remote computer by calling `{tool_name}`: each call carries ONE "
    "batch of actions for the screen you were just shown and returns the state "
    "that results. Send exactly one call per turn. When the task is complete, "
    "call `{tool_name}` with a single finish action.\n"
)

#: The local tools whose reach is a FILESYSTEM/shell (the ones a model could
#: mistake for acting on the remote computer), in the order the topology note
#: names them. Filtered by the session's LIVE inventory at render time, so the
#: note never names a tool the session does not have.
_LOCAL_REACH_TOOLS: tuple[str, ...] = ("bash", "read", "write", "edit", "glob", "grep")

#: The machine topology of a session that drives a remote computer through
#: one action tool while ALSO holding local tools. Stated as environment
#: facts, never as task advice.
#:
#: WHY. The header used to say only "Act on this computer", and nothing said
#: that the session's local tools run somewhere else. Measured on the session
#: engagement (task_001, run 2026-10-25, deepseek-v4.1-flash): the model wrote
#: a parser with the local ``write`` tool, then typed ``python3 /tmp/g3.py
#: --create`` into the REMOTE terminal ("No such file or directory"). It then
#: spent 54 calls probing for a shared channel (mounts, ``netstat``, ``nc -z``,
#: ``/etc/hosts``, ``pbpaste``, writing host paths from inside the remote
#: shell), left the remote state unchanged and still declared success. Across
#: 180 recorded episodes those host-probing calls came to 48 / 72 / 61 on
#: 2026-10-22 / 10-23 / 10-25.
#:
#: WHY HERE, AND ONLY HERE (the single source of truth). Not in
#: ``ACTION_TOOL_DESCRIPTION``: that text is shared with the loop-driven runner,
#: which has no local tools, so the contrast would be false there. It is also
#: built in the action-server process, which cannot see the session's
#: inventory or its confinement. The arm knows all three facts at the moment
#: it writes the first prompt (``render_prompt_header``). Delegated children
#: are covered by the same note, not by a second copy in ``harness/subagent``:
#: a child never inherits the action tool (``ownTurnOnly``) and runs under the
#: parent's confinement, so the fact a child's task depends on is whether its
#: parent knows the child cannot reach the remote computer. The delegation
#: sentence below tells the parent exactly that.
#:
#: WHAT IT DELIBERATELY DOES NOT DO. No task hints, no benchmark or
#: environment names, and no change to tool availability: the local tools
#: stay, because native tool use (computing, drafting and checking text
#: locally) is the engagement being measured. It describes the topology and
#: leaves strategy to the model.
REMOTE_TOPOLOGY_NOTE = (
    "Your other tools ({local_tools}) run in {workspace} on a different machine, "
    "not on the remote computer. The two share no filesystem, clipboard or "
    "network path: a file or program you create locally does not exist on the "
    "remote computer. The only way to put data into the remote computer is a "
    "`{tool_name}` action ({entry}); the only way to read from it is the state "
    "`{tool_name}` returns. Local tools remain useful for computing, drafting "
    "and checking text before you enter it.{delegation}\n"
)


#: The observation-metadata key an adapter publishes the remote computer's
#: operating system under (a short identifier such as ``"linux"``). Any adapter
#: may set it; the arm reads it from observation zero, which it already holds.
REMOTE_PLATFORM_METADATA_KEY = "vm_platform"

#: Display names for the identifiers adapters actually publish. Any OTHER
#: well-formed identifier is stated verbatim -- it is still the adapter's fact.
_PLATFORM_NAMES = {"linux": "Linux", "windows": "Windows", "macos": "macOS", "darwin": "macOS"}

#: The guest-identity sentence. WHY: the session's own system context names the
#: platform it runs on -- the LOCAL host (``Platform: Darwin`` on this machine)
#: -- and nothing named the remote computer's, so a model on a Linux guest was
#: told only about the Mac. One environment fact, never task advice (no
#: shortcut lists): it says which machine each platform fact describes.
REMOTE_PLATFORM_NOTE = (
    "The remote computer runs {platform}; any platform named elsewhere in your "
    "context describes the local machine, not the remote computer.\n"
)


def remote_platform_of(observation: Observation) -> str | None:
    """The remote OS the adapter declared on ``observation``, or ``None``.

    Strict on purpose: metadata is adapter-supplied text that would land in the
    model's prompt, so only a short identifier is accepted. Anything else --
    absent, empty, prose, a non-string -- is UNKNOWN, and an unknown platform is
    omitted rather than guessed.
    """

    value = observation.metadata.get(REMOTE_PLATFORM_METADATA_KEY)
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,31}", value):
        return None
    return _PLATFORM_NAMES.get(value.lower(), value)


def render_prompt_header(
    *,
    tool_name: str,
    surface: ActionSurface,
    tool_names: Sequence[str],
    confined: bool,
    remote_platform: str | None = None,
    command_tool: str | None = None,
) -> str:
    """The first prompt's protocol paragraph, plus the topology when it applies.

    Every variable part is DERIVED from what the arm already holds, so the text
    cannot claim a capability the episode does not have: ``paste_text`` is named
    only when the negotiated ``surface`` offers it, the local tools are the
    live inventory's own names, "isolated scratch workspace" appears only when
    a confinement root is installed, and the delegation sentence appears only
    when ``task`` is in the inventory. A session with no local tools gets the
    bare header: with nothing to confuse the remote computer with, there is
    no topology to state (see ``REMOTE_TOPOLOGY_NOTE`` for the why).

    ``remote_platform`` (from :func:`remote_platform_of`) adds the guest's OS,
    and is omitted when unknown. Every header ends with the shared
    ``OBSERVATION_MARKER_GUIDE``: the arm renders observations through the reply
    arm's builder, so the markers it DOES render are the same ones -- and the
    guide names a few an episode never renders, which is why it is shared text
    rather than a per-arm list (see the constant's own note).
    The header is rendered ONCE per episode (the first prompt), so it never
    changes inside an episode's cached prefix.
    """

    header = PROMPT_HEADER.format(tool_name=tool_name)
    # Only negotiated targets get this sentence; legacy prompts remain exact.
    if command_tool is not None:
        header += (
            f"Use `{command_tool}` for shell commands on the remote computer and "
            "read their output as text. Commands run on the remote computer, "
            "not in your local workspace; "
            "do not type shell commands into its GUI terminal.\n"
        )
    if remote_platform is not None:
        header += REMOTE_PLATFORM_NOTE.format(platform=remote_platform)
    guide = OBSERVATION_MARKER_GUIDE + "\n"
    present = set(tool_names)
    local = [name for name in _LOCAL_REACH_TOOLS if name in present]
    if not local:
        return header + guide
    entry = "typing text, or `paste_text`" if surface.paste_text else "typing text"
    if command_tool is not None:
        entry += f", or running a command with `{command_tool}`"
    delegation = (
        " Agents you delegate to run in that same workspace and cannot reach the "
        "remote computer."
        if "task" in present
        else ""
    )
    return (
        header
        + (
            REMOTE_TOPOLOGY_NOTE
            if command_tool is None
            else REMOTE_TOPOLOGY_NOTE.replace(
                "The only way to put data into the remote computer is a "
                "`{tool_name}` action ({entry}); the only way to read from it is the state "
                "`{tool_name}` returns.",
                "Use `{tool_name}` for screen actions ({entry}), or the remote command tool "
                "for text input and output.",
            )
        ).format(
            local_tools=", ".join(f"`{name}`" for name in local),
            workspace="an isolated scratch workspace" if confined else "a local workspace",
            tool_name=tool_name,
            entry=entry,
            delegation=delegation,
        )
        + guide
    )


#: The sentence a terminal batch's tool result carries. Stated as the reason
#: the episode is ending rather than as a refusal, because a ``finish`` batch
#: is a deliberate ending -- the runner's step loop returns on it without ever
#: executing it (``_step_loop``), and the pilot keeps that semantic.
FINISH_ACK = (
    "Episode finished: the finish action was recorded and the run will be "
    "scored on the state reached. Do not call this tool again."
)

#: The step budget's terminal sentence. The runner treats reaching ``max_steps``
#: as a TRUNCATION of a normal, still-scored episode (``_step_loop``); this is
#: the model-facing half of that same decision, and the driver records the
#: truncation itself.
BUDGET_ACK = (
    "Episode step budget reached: the environment will not accept further "
    "actions and the run will be scored on the state reached. Do not call this "
    "tool again."
)

#: The ``details["terminal"]`` of the call a progress guard stopped on. The
#: ``terminal_reason`` is the guard's own stable code (``repeated-batch``,
#: ``no-change``, ``ask-loop``), the same token the runner writes as
#: ``truncation_reason``, so a campaign compares the two arms on one field.
PROGRESS_GUARD_TERMINAL = "progress-guard"

#: The model-facing half of a progress-guard truncation, appended after the
#: screen the stopping batch produced, so the model is not left to invent a
#: transport failure (task030's final claim).
#:
#: THE CAUSE COMES FROM THE GUARD, NEVER FROM THIS SENTENCE. It carries the
#: fired guard's own ``detail`` and NOTHING about what changed, because the
#: policy admits three guards and only two of them are about a static screen:
#: ``repeated-batch`` and ``no-change`` are, but ``ask-loop`` stops a run of
#: ``ask_user`` batches whose screens may all have moved. A sentence asserting
#: "the screen and text stayed identical" would therefore tell an ask-loop run
#: something false about its own stop, and the next reader would have to
#: distrust the one place the arm explains itself.
PROGRESS_STOP_ACK = (
    "Episode stopped for lack of progress: {}. Your actions were delivered and "
    "executed. The run will be scored on the state reached. Do not call this "
    "tool again."
)

#: The ``terminal_reason`` a bridge records when its observation binding could
#: not be re-established after a failed execute (the wedge). The driver maps it
#: to ``status: "failed"`` -- NOT ``agent_stop``, which reads as a capability
#: reading and forced every F1 triage to be re-derived from ``events.jsonl`` by
#: hand. Named once; the record, the outcome and the tests all read it here.
BRIDGE_WEDGED_TERMINAL = "bridge-wedged"

#: The sentence a re-established binding delivers. The model's own batch ran
#: (the adapter declared it committed) but the screen it produced is the one
#: read-back that was lost, so the recovery must NOT imply the batch failed --
#: and it must tell the model how to get current: a ``wait`` batch changes
#: nothing and its own read-back returns the live screen.
RECOVERY_AFTER_READBACK_LOSS = (
    "Recovered: your last batch ran, but the environment could not return the "
    "screen it produced (the observation read failed after its retries). The "
    "episode continues. Do not assume that batch failed and do not repeat it "
    "blindly; re-read the current state before acting again -- a `wait` batch "
    "changes nothing and returns the current screen."
)

#: The sentence a CLEARED ambiguous delivery delivers (the session probed the
#: guest's control server and it answered; see ``AmbiguousRebindCleared``).
#: Deliberately a sibling of ``RECOVERY_AFTER_READBACK_LOSS`` rather than a
#: reuse: that sentence's claim is "your last batch ran", which is true only
#: when the adapter DECLARED the commit, while this one's batch dropped
#: mid-delivery -- so its effect is UNKNOWN and the sentence must say exactly
#: that, never the stronger claim. It keeps the sibling's how-to-get-current
#: advice for the sibling's reason: a ``wait`` batch changes nothing and its
#: own read-back returns the live screen, which is what "verify the screen"
#: needs to be actionable.
RECOVERY_AFTER_AMBIGUOUS_DELIVERY = (
    "Recovered: the connection to the environment failed while your last batch "
    "was in flight, so its effect is UNKNOWN -- it may or may not have applied. "
    "The episode continues. Do not assume it failed and do not repeat it "
    "blindly; verify the screen before re-issuing anything -- a `wait` batch "
    "changes nothing and returns the current screen."
)

#: The ambiguous-delivery re-bind budget: how many times ONE episode may turn
#: a ``delivery=ambiguous`` execute failure into a re-bind after the guest's
#: control server answered a bounded probe (see ``AmbiguousRebindCleared`` and
#: ``_deliver_ambiguous_recovery``). A harness RESILIENCE budget, not a
#: benchmark step budget: nothing here adds a model step, a task or a cost --
#: a re-bind happens INSTEAD of the episode's death, on the same batch the
#: model already sent. Two, because the measured failure is a control-server
#: restart under an in-flight request: a single re-bind would charge the whole
#: recovery to one unlucky reconnect, and an unbounded one would let a
#: flapping guest spend an entire run; the third ambiguous delivery in one
#: episode poisons and ends exactly as it did before the probe existed.
AMBIGUOUS_REBIND_BUDGET = 2

#: The sentence a DECLARED not-applied failure delivers after its re-bind
#: (``ActionNotAppliedError`` -> ``phase == "not_applied"``). The adapter
#: proved no input of the batch reached the environment, so -- unlike both
#: siblings above -- this one may say the batch did NOT apply and that
#: re-issuing it is safe. It still points at the current screen: the batch
#: was decided against a screen that may since have moved on its own.
RECOVERY_AFTER_NOT_APPLIED = (
    "Not applied: the environment could not accept your last batch, and none of "
    "its actions were applied. The episode continues. A fresh read-only capture "
    "of the current screen follows. You may re-issue the batch; check that screen "
    "first, since the environment may have changed on its own."
)

#: How many CONSECUTIVE declared not-applied failures one episode re-binds
#: before ending, with no successful batch in between (a success resets the
#: count). A harness RESILIENCE bound, like ``AMBIGUOUS_REBIND_BUDGET``: each
#: re-bind happens instead of the episode's death on a batch the model already
#: sent, adds no task and changes no step accounting (the batch's epoch was
#: charged at admission either way). Three because the measured cause is a
#: guest control server too slow to answer a pre-action health probe for
#: ~15 s at a time (OSWorld main16: per-action wall 18-22 s once a terminal
#: opened), which recovers between batches; a guest that refuses three
#: batches running is not recovering, and without a bound it would spend the
#: rest of the step budget on refusals plus one ``observe`` each. The fourth
#: consecutive not-applied failure ends the episode with a sentence that names
#: the bound.
NOT_APPLIED_REBIND_LIMIT = 3

#: The completion challenge's channel sentence -- the ONE part of the shared
#: challenge text (``provider_client.build_completion_challenge``) that states
#: HOW to answer. The reply channel's answer is a JSON batch bound to an
#: observation id; a session's answer is another call to the action tool, so
#: this is the sentence that changes. Everything above it -- the claim named
#: as a CLAIM, the task restated, the end state named as the only evidence --
#: is byte-identical across the two channels, which is what keeps their
#: challenges comparable.
CHALLENGE_REPLY_GUIDANCE = (
    "Reply with a single `{tool_name}` call carrying either the same finish "
    "action, unchanged, or your corrective batch -- and nothing else."
)

#: VETO shapes consulted before the assertion shapes below: a message that
#: announces work still to come, limits the finished scope to a sub-step, or
#: narrates a SUB-TASK's completion is mid-work narration even when it
#: contains a completion word -- "I have finished the first two files and
#: will continue with the rest", "The work is done for this step", "The first
#: chart is complete". Found by the round-1 review of this PR (the first
#: predicate fired on all eight of its adversarial probes); all eight shapes
#: are pinned in ``tests/unit/evaluation/test_session_arm.py``.
_PROSE_MORE_WORK_PENDING_RE = re.compile(
    r"\b(?:"
    r"will\s+continue|continuing|continues?\s+(?:with|to)|continued\s+(?:with|to)|"
    r"still\s+(?:need|needs|needed|requires?|required|working\s+on)|"
    r"not\s+yet|in\s+progress|moving\s+(?:to|on)|next\s+up|"
    r"starting\s+(?:the|it|now|on|with|next)"
    r")\b",
    re.IGNORECASE,
)
#: "... for this step", "for now", "so far" scope the completion to a
#: sub-step the message itself names.
_PROSE_PARTIAL_SCOPE_RE = re.compile(
    r"\b(?:for\s+(?:this|the)\s+(?:step|stage|phase|moment)|for\s+now|so\s+far)\b",
    re.IGNORECASE,
)
#: "the first chart is complete", "the first file has been completed": the
#: completion phrase binds an ordinal SUB-TASK, not the episode's task.
_PROSE_SUB_STEP_CLAIM_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|initial)\s+(?:\w+\s+){0,3}"
    r"(?:is|are|has|have|was|were)\s+(?:(?:now|fully|finally|just)\s+)?"
    r"(?:been\s+)?(?:complete|completed|done|finished)\b",
    re.IGNORECASE,
)

#: The completion-claim label's assertion shapes (see
#: :func:`prose_claims_completion`, which now only NAMES an ``agent_stop`` ending
#: -- the text-only continuation no longer depends on it). A
#: POSITIVE list on purpose: a terminal message that matches nothing is left
#: alone, and the shapes below are the ones the sealed session-arm corpus
#: actually exhibits. Each pattern is pinned by a unit test against the real
#: sample it was calibrated from where the corpus has one, and every shape in
#: the veto set above is pinned against its measured probe. The residual
#: over-fire class is named in the detector's docstring, not hidden.
_PROSE_COMPLETION_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Done. ...", "**Done.**", "All done." -- the corpus's dominant shape.
    # "Done WITH/FOR ..." qualifies a sub-object ("Done with the first
    # document"), so it is not a whole-task claim.
    re.compile(r"^[^\w\r\n]{0,8}(?:all\s+)?done\b(?!\s+(?:with|for)\b)", re.IGNORECASE),
    # "the task is complete", "the work is done", "task completed".
    re.compile(
        r"\b(?:the\s+)?(?:task|job|work|assignment)\s+"
        r"(?:is\s+|is\s+now\s+|now\s+)?(?:complete|completed|done|finished)\b",
        re.IGNORECASE,
    ),
    # "the route is complete and displayed", "the document content is complete".
    # Subject-agnostic by design (which nouns are deliverables is not decidable
    # from one message); the vetoes above keep ordinal sub-tasks and next-work
    # tails out, and a ", <verb>ing ..." tail ("is done, unpacking it now") is
    # a continuation clause, not a sentence end.
    re.compile(
        r"\b(?:is|are)\s+(?:now\s+|fully\s+|finally\s+)?(?:complete|completed|done|finished)\b"
        r"(?!\s*[,;]\s*(?!including\b)(?:\w+ly\s+)?\w+ing\b)",
        re.IGNORECASE,
    ),
    # "I have completed", "I've finished", "I completed / finished ..." -- the
    # 've contraction takes no whitespace after "I". The phrase must bind a
    # whole-task object (or end the sentence): "I have finished the first two
    # files" / "I have completed the initial setup" are progress reports.
    re.compile(
        r"\b(?:i\s+have|i've|i)\s+(?:now\s+)?(?:completed|finished)\b"
        r"(?:\s+(?:the\s+|all\s+)?(?:task|job|work|assignment|deliverable)s?\b"
        r"|\s+everything\b|\s+it\s+all\b|(?=\s*(?:[.!?;:]|$)))",
        re.IGNORECASE,
    ),
    # "completed the task", "finished all deliverables", "finished everything".
    re.compile(
        r"\b(?:completed|finished)\s+"
        r"(?:(?:the\s+|all\s+)?(?:task|job|work|assignment|deliverable)s?"
        r"|everything|it\s+all)\b",
        re.IGNORECASE,
    ),
    # "the task has been completed", "everything has been completed" -- the
    # subject must be the whole task ("the first file has been completed" is
    # a progress report).
    re.compile(
        r"\b(?:(?:the\s+|all\s+)?(?:task|job|work|assignment|deliverable)s?"
        r"|everything|it\s+all)\s+(?:has|have)\s+(?:now\s+)?been\s+"
        r"(?:completed|finished)\b",
        re.IGNORECASE,
    ),
)

#: Upstream OSWorld's reply to a response that carries NO actions when the
#: task has no user simulator, VERBATIM: ``DEFAULT_USER_RESPONSE`` in upstream
#: ``lib_run_single.py`` (L17-19 of the OSWorld 2.0 tree the main29 arm ran
#: against), sent by its ``ASK_USER`` branch (L745-771). Kept byte-identical on
#: purpose: :meth:`ActionBridge.text_only_continuation` exists to give this
#: arm the continuation upstream baselines get, and a paraphrase would make
#: the two protocols differ in the one sentence the comparison rests on.
OSWORLD_DEFAULT_USER_RESPONSE = (
    "I have no further information to provide. "
    "I trust you can figure it out based on the current observation and the instruction. "
    "Please proceed with the next action. DO NOT ask me any more questions for this task."
)

#: The question bound for a text-only continuation: ``AskUserAction.question``
#: and ``FinishAction.reason`` share this field bound (``protocol.py``), so the
#: terminal prose is cut to it rather than to a second invented one.
_PROSE_CLAIM_MAX_CHARS = 10_000

#: The question put to the user simulator for a text-only turn with NO text
#: (an empty or image-only reply). Upstream calls ``respond("")`` there
#: (``lib_run_single.py`` L747-749: ``response if response else ""``), but
#: the wire cannot carry an empty question: ``AskUserAction.question``
#: (``protocol.py``, ``min_length=1`` and a non-blank pattern) and
#: ``AskUserExchangeParams.prompt`` (``adapters/api.py``, ``min_length=1``)
#: both refuse it, and relaxing a digest-bound protocol field for one edge
#: would ripple into every adapter build. So the simulator IS consulted, as
#: upstream's is, with this stand-in for the empty string -- the one
#: deliberate deviation, and the record keeps the real (empty) question.
EMPTY_REPLY_QUESTION = "(no text)"

#: Said between the continuation's answer and the re-shown screen. The screen
#: is the one the model last saw, so its ``Step:`` line still carries THAT
#: observation's sequence number, while the restated budget line already
#: counts the step this reply took (QA round 1, Q-2: ``Step: 1`` beside
#: ``Step budget: 2 of 8 steps used`` reads as a contradiction). The render is
#: shared with every other turn, so it is explained here rather than changed
#: there, where it would move the bytes of every observation on both arms.
CONTINUATION_SCREEN_NOTE = (
    'The screen below is unchanged since your last action. Its "Step:" line '
    "numbers that screen; the step budget line counts steps used, including "
    "this reply."
)


def prose_claims_completion(text: str) -> bool:
    """Whether a TERMINAL prose message asserts the episode's task is finished.

    WHY THIS EXISTS. The completion gate refuses an unverified ``done`` claim
    once and re-asks the model to compare its claim against the screen -- but
    the gate shipped in #1696 fires inside ``ActionBridge.call``, so it only
    sees TOOL-mediated claims. The first field run of arm 1748 (task_003)
    ended its final answer as prose -- "Done. Summary of what I determined
    and did: ..." with NO tool call -- and the turn simply ended
    (``agent_stop``): the gate never fired, and the run reads as an unverified
    finish, which is exactly what the gate exists to prevent. This predicate
    USED to be the trigger of a one-shot prose challenge.

    TODAY IT ONLY LABELS. Arm main29's ``t29a-t003`` measured the trigger's
    false negative ending an episode upstream OSWorld would have continued,
    so the trigger is gone: EVERY text-only ending now gets the protocol's
    ``ASK_USER`` continuation (``ActionBridge.text_only_continuation``),
    whatever its phrasing. This predicate is consulted only by
    ``_agent_stop_terminal_reason`` to NAME an ending that still lands in
    ``agent_stop`` (``completion-claim`` vs ``no-tool-call``); it decides
    nothing about whether the episode goes on. The trade notes below are the
    label's precision history.

    WHAT IT IS AND IS NOT. A narrow positive list of assertion shapes the
    corpus actually exhibits -- not a general "did the model succeed"
    classifier, and it cannot be one: a terminal prose message carries no
    other signal that separates a completion claim from mid-work narration or
    a plain answer. Precision is carried by the veto set above (next-work
    announcements, partial scopes, ordinal sub-tasks) and by the whole-task
    objects the assertion shapes bind; the measured boundary is pinned by the
    discrimination tables in ``tests/unit/evaluation/test_session_arm.py``.
    The trade, in both directions:

    * a FALSE POSITIVE costs the one bounded challenge cycle the gate was
      entitled to anyway, and the challenge itself names continuing as a
      legitimate reply ("a batch of actions that closes the gap");
    * a FALSE NEGATIVE leaves exactly today's behaviour -- the ungated end --
      so this list may lag a phrasing the corpus grows into, and the unit test
      table is where a new real sample lands before it is added here.

    One residual over-fire class is KNOWN and deliberate, named here rather
    than left implicit: a subject-agnostic "X is done/complete/finished" whose
    X is a non-ordinal sub-object and whose message carries no next-work
    clause ("The download is done.") still reads as a claim. Which nouns are
    deliverables is not decidable from one message, and every narrowing tried
    against the corpus's real samples cost a genuine claim shape ("the route
    is complete and displayed") -- the cost of the residual is the one
    bounded cycle, not a wrong score. The detector is English-language and
    structural (word shapes, not semantics) and is consulted ONLY for an
    episode's terminal message, so mid-run narration normally never reaches
    it at all.
    """

    if (
        _PROSE_MORE_WORK_PENDING_RE.search(text)
        or _PROSE_PARTIAL_SCOPE_RE.search(text)
        or _PROSE_SUB_STEP_CLAIM_RE.search(text)
    ):
        return False
    return any(pattern.search(text) for pattern in _PROSE_COMPLETION_CLAIM_PATTERNS)


class SessionArmError(RuntimeError):
    """A precondition of the session engagement the caller must fix."""


# ---------------------------------------------------------------------------
# The MCP declaration: one server, in the episode's own scratch root
# ---------------------------------------------------------------------------

#: The harness's ``run_command`` RPC deadline past the command's own
#: ``timeout_s`` (``_make_run_command``). It must outlast the adapter's
#: wall-clock bound on the guest reply (the OSWorld adapter's ``timeout_s + 10``)
#: plus its lost-reply liveness probe (~4 s worst case), or the RPC deadline
#: fires first and tears the channel down -- losing the episode the probe exists
#: to keep. Named, not inline, because the action server's MCP request timeout
#: is derived from it (:func:`action_server_mcp_timeout_s`).
# Keep the action server's nested deadlines and the verifier's guest-read
# envelope on one margin: both use the same adapter RPC path.
COMMAND_RPC_MARGIN_S = RUN_COMMAND_SLACK_S

#: Slack between the ``run_command`` RPC deadline and the MCP client's request
#: timeout for the episode action server. It covers what can still happen
#: AFTER that deadline before the bridge's reply reaches the client: the RPC
#: layer's 1 s cancel grace (``rpc.RpcClient.call``) and, on that poisoning
#: path, the worker teardown (``_terminate_process_group``: up to
#: ``TERM_GRACE_SECONDS`` for SIGTERM plus the same again after SIGKILL, then a
#: 1 s drainer join -- 11 s at today's 5 s grace). The bridge -> stdio child ->
#: MCP client hops are local and millisecond-scale. 30 s is ~2.5x that 12 s
#: worst case; ``test_action_server_mcp_timeout_nests_*`` pins the inequality.
ACTION_SERVER_REPLY_SLACK_S = 30.0


def action_server_mcp_timeout_s() -> float:
    """The MCP client request timeout the episode action server is declared with.

    WHY THIS EXISTS. The MCP client bounds every request at
    ``DEFAULT_MCP_TIMEOUT_MS`` (300 s) unless the server declares its own
    ``timeout``, and ``run_command`` advertises a 300 s maximum
    (``action_server.COMMAND_MAX_TIMEOUT_S``) whose downstream deadlines then
    ADD margins (guest wrapper +5, adapter bound +10, harness RPC +20). So a
    command near its advertised maximum was guaranteed to be cut by the MCP
    client first: sealed episode ``t29a-t030-20261111-192648`` called
    ``timeout_s: 300``, the client gave up at 305.06 s, the cancellation
    poisoned the adapter session, and the episode was lost unscored.

    The deadlines must NEST: each outer bound exceeds the inner one plus every
    margin between them. Derived from the constants -- and read at call time,
    not frozen at import -- so raising the command maximum (or the RPC margin)
    moves this bound with it; the invariant test fails if anyone breaks that.

    The GUI ``apply_actions`` tool shares this server and therefore this
    timeout, which is >= the 300 s it had before, so nothing there tightens. A
    GUI batch may legally declare up to 64 x 60 s of waits
    (``deadlines.DECLARED_WORK_HEADROOM_S``), which no fixed MCP bound short of
    an hour covers; that is tolerable because a GUI call cut by the client is
    NOT forwarded as a cancellation (``action_server.forward_call`` half-closes
    only for ``run_command``): the bridge finishes the batch, the reply is
    lost, and the next call re-binds -- a lost reply, never a poisoned session.

    WHAT THIS DOES NOT COVER: QUEUE TIME. The client's timer starts when the
    request is SENT, but a ``run_command`` dispatches only once it holds the
    bridge's single mutation lane -- behind an earlier command, a GUI batch, or
    a command whose caller already left (``ActionBridge._handle`` detaches
    those). This bound nests only the command's own deadlines; the bridge
    closes the remainder itself by bounding the lane wait to the headroom this
    bound leaves (:meth:`ActionBridge.call_command`), refusing an unsent
    command instead of letting the client cut it, and by never dispatching a
    command whose caller left while it was queued.
    """

    from local_operator.evaluation import action_server

    return (
        float(action_server.COMMAND_MAX_TIMEOUT_S)
        + COMMAND_RPC_MARGIN_S
        + ACTION_SERVER_REPLY_SLACK_S
    )


def action_server_client_timeout_s() -> float | None:
    """The request bound the MCP client will ACTUALLY apply to the action server.

    The declared per-server ``timeout`` run through the manager's own precedence
    (``resolve_mcp_timeout_s``: ``LOCAL_OPERATOR_MCP_TIMEOUT_MS`` outranks it;
    ``0`` disables it, ``None``). The episode's MCP client lives in THIS process
    (``sdk.open_session``), so this process's environment is the client's.
    Resolved here rather than restated so the precheck, the declaration and the
    bridge's lane-wait bound can never disagree with the client.
    """

    from local_operator.mcp.config import MCPStdioServerConfig
    from local_operator.mcp.manager import resolve_mcp_timeout_s

    declared = MCPStdioServerConfig(timeout=int(action_server_mcp_timeout_s() * 1000))
    return resolve_mcp_timeout_s(declared)


def assert_action_server_timeout_nests(resolved_timeout: float | None = None) -> None:
    """Refuse an episode whose MCP client would cut the longest legal command.

    ``LOCAL_OPERATOR_MCP_TIMEOUT_MS`` outranks a per-server ``timeout``
    (``resolve_mcp_timeout_s``), so an inherited env override could silently
    undo the nesting the declaration sets and bring back the measured loss (a
    300 s command cut by the MCP client, the session poisoned). It depends only
    on the environment and constants, so ``run_session_episode`` calls it
    BEFORE ``launch``/``prepare``: a refused run never provisions or resets a
    target. ``assert_declaration_resolved`` repeats it on the DISCOVERED
    config (``resolved_timeout``), proving the declaration that was actually
    read resolves the same way.
    """

    if resolved_timeout is None:
        resolved_timeout = action_server_client_timeout_s()
    required_timeout = action_server_mcp_timeout_s()
    if resolved_timeout is not None and resolved_timeout < required_timeout:
        raise SessionArmError(
            f"the action server's MCP request timeout resolves to {resolved_timeout:g} s, "
            f"below the {required_timeout:g} s its longest command needs; "
            "unset LOCAL_OPERATOR_MCP_TIMEOUT_MS (or raise it) for episode runs"
        )


@dataclass(frozen=True)
class ActionServerDeclaration:
    """What was declared: the identity and the exact argv the session dials."""

    server_name: str
    tool_name: str
    config_path: Path
    endpoint: Path
    command: str
    args: tuple[str, ...]
    command_tool_name: str | None = None


def declare_action_server(
    *,
    config_dir: Path,
    endpoint: Path,
    surface: ActionSurface,
    python_executable: str | None = None,
    cwd: Path | None = None,
    command: bool = False,
) -> ActionServerDeclaration:
    """Write the episode's ``mcp.json`` declaration; return its resolved facts.

    The declaration goes in the SESSION ROOT's own user config file
    (``<config_dir>/mcp.json``), which is the file
    ``mcp/config.load_all_mcp_configs`` reads as the user-scope source. Writing
    it anywhere else -- a shared file, the operator's tree, or the cwd's
    project slot -- would make the episode's tool surface depend on something
    outside ``SessionRoots``; the caller asserts that consequence with
    :func:`assert_declaration_resolved`.

    An EXISTING file is merged, not replaced: a resumed episode or a future
    multi-server episode keeps its other declarations, and only the one name
    this module owns is replaced. The write is atomic (same-directory temp +
    ``os.replace``), the discipline ``mcp/config.py`` itself uses, so a crash
    can never leave a half-written file that the session would read as "no
    servers".
    """

    executable = python_executable or sys.executable
    tool_name = create_mcp_tool_name(SERVER_NAME, ACTION_TOOL_NAME)
    args = [
        "-m",
        "local_operator.evaluation.action_server",
        "--endpoint",
        str(endpoint),
        "--surface",
        surface_to_json(surface),
    ]
    entry: dict[str, Any] = {
        "type": "stdio",
        "command": executable,
        "args": args,
        # The action server must be visible WITHOUT a discovery read: the
        # episode's whole point is that the model acts, and a tool the model
        # cannot see is a tool it does not use (``mcp/config.py``'s own reason
        # for ``preloadTools``). The allowlist pins the surface to the one
        # tool, so a future server-side addition cannot silently widen an
        # episode's tools.
        "preloadTools": True,
        "enabledTools": [ACTION_TOOL_NAME],
        # The surface IS the measurement: a delegated child driving it (or
        # ending it) would make the record unattributable, so the declaration
        # reserves it for the episode's own turn -- children do not inherit it
        # and the harness refuses an execution carrying a child's job id.
        "ownTurnOnly": True,
        # Per-server MCP request timeout (milliseconds), so the client's bound
        # nests OUTSIDE every downstream command deadline instead of cutting a
        # legitimate 300 s command at the 300 s client default. Scoped to this
        # one server: ordinary sessions keep ``DEFAULT_MCP_TIMEOUT_MS``. See
        # ``action_server_mcp_timeout_s`` for the derivation.
        "timeout": int(action_server_mcp_timeout_s() * 1000),
    }
    if command:
        args.append("--command")
        entry["enabledTools"].append("run_command")
    if cwd is not None:
        entry["cwd"] = str(cwd)

    config_path = Path(config_dir) / "mcp.json"
    document: dict[str, Any] = {}
    if config_path.exists():
        try:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SessionArmError(
                f"the episode's mcp.json at {config_path} is not readable JSON, so the "
                f"action server cannot be declared without discarding it: {error}"
            ) from error
        if not isinstance(existing, dict):
            raise SessionArmError(f"the episode's mcp.json at {config_path} is not an object")
        document = existing

    servers = document.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers[SERVER_NAME] = entry
    document["mcpServers"] = servers

    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    temporary = config_path.with_name(f".{config_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    temporary.write_bytes(payload)
    temporary.replace(config_path)

    return ActionServerDeclaration(
        server_name=SERVER_NAME,
        tool_name=tool_name,
        config_path=config_path,
        endpoint=Path(endpoint),
        command=executable,
        args=tuple(args),
        command_tool_name=(create_mcp_tool_name(SERVER_NAME, "run_command") if command else None),
    )


def assert_declaration_resolved(
    *,
    cwd: Path,
    config_dir: Path,
    scratch_root: Path,
    server_name: str = SERVER_NAME,
) -> Mapping[str, str]:
    """Prove, by resolved path, that the episode's MCP graph is inside scratch.

    THE RECORDED MUST (PR 1's QA round-1 checklist, design §5): MCP discovery
    is cwd-scoped, so an episode held at the operator's home would enumerate
    and dial the operator's real servers. This is the assertion that makes the
    consequence checkable at run time and in tests:

    * the ``<cwd>/.local-operator/mcp.json`` project slot resolves inside the
      scratch root (the comment above states why cwd may never be elsewhere);
    * the user slot resolves to the episode's own config file;
    * every SOURCE the discovery actually read is under the scratch root -- the
      check that catches an import (``~/.claude.json``, ``~/.cursor/mcp.json``,
      ``~/.codex/config.toml``) resolving somewhere real through a redirected
      or unredirected home.

    Returns ``(name -> source path)`` for the record; raises otherwise.
    """

    scratch = Path(scratch_root).resolve()
    resolved_cwd = Path(cwd).resolve()
    resolved_config = Path(config_dir).resolve()
    if not (resolved_cwd == scratch or resolved_cwd.is_relative_to(scratch)):
        raise SessionArmError(
            f"the episode's cwd {resolved_cwd} is not inside the scratch root {scratch}; "
            "MCP discovery is cwd-scoped and would read the operator's own tree"
        )
    if not (resolved_config == scratch or resolved_config.is_relative_to(scratch)):
        raise SessionArmError(
            f"the episode's config dir {resolved_config} is not inside the scratch root "
            f"{scratch}; the action server would be declared outside the episode"
        )

    configs, sources = load_all_mcp_configs(resolved_cwd)
    outside = {
        name: source
        for name, source in sources.items()
        if not Path(source).resolve().is_relative_to(scratch)
    }
    if outside:
        raise SessionArmError(
            f"this episode's MCP configuration resolves outside its scratch root: {outside}"
        )
    if server_name not in configs:
        raise SessionArmError(
            f"the action server {server_name!r} was not discovered from {resolved_cwd}; "
            "the declaration and the session's cwd disagree"
        )
    # The env-override refusal, re-checked on the config discovery actually
    # read. ``run_session_episode`` already ran it before provisioning
    # anything (``assert_action_server_timeout_nests``); this proves the
    # discovered declaration resolves the same way.
    if server_name == SERVER_NAME:
        from local_operator.mcp.manager import resolve_mcp_timeout_s

        resolved_timeout = resolve_mcp_timeout_s(configs[server_name])
        if resolved_timeout is not None:
            assert_action_server_timeout_nests(resolved_timeout)
    return sources


# ---------------------------------------------------------------------------
# Rendering: one definition of what the model is shown
# ---------------------------------------------------------------------------


class ObservationRenderer:
    """An observation as model content, rendered by the reply arm's builder.

    The reply-channel arm renders observations through
    ``provider_client._ContextBuilder`` (text lines + frame image blocks read
    through ``verify_artifact``). The session arm must not grow a SECOND
    definition of "what the model is shown" -- the two arms would drift on
    exactly the facts a comparison depends on -- so the builder itself is
    reused here: one turn appended per observation, and the newest message IS
    the content for the prompt (observation zero) or the tool result (every
    later observation).
    """

    def __init__(self, artifact_root: Path) -> None:
        self._builder = _ContextBuilder(
            artifact_root=artifact_root,
            keep_recent_frames=DEFAULT_KEEP_RECENT_FRAMES,
            rebuild_every_frames=DEFAULT_REBUILD_EVERY_FRAMES,
        )
        self._turns: list[EpisodeTurn] = []
        #: Where the step-budget position comes from, or ``None`` for no line.
        #: Wired to :meth:`ActionBridge.step_position` by the driver AFTER the
        #: bridge exists (the bridge is built around this renderer), so the
        #: position is always the bridge's ENFORCED clocks, read at render
        #: time -- never a count this renderer keeps.
        self.step_position: Callable[[], StepPosition | None] | None = None

    def render_read_only(self, observation: Observation) -> list[Any]:
        """Render a capture without attributing unchanged pixels to an action."""
        return self.render(observation, read_only=True)

    def render(self, observation: Observation, *, read_only: bool = False) -> list[Any]:
        """The observation's content blocks, in the builder's own rendering."""

        position = self.step_position() if self.step_position is not None else None
        self._turns.append(EpisodeTurn(observation=observation, step_budget=position))
        self._builder.append_new_turns(self._turns, read_only=read_only)
        message = self._builder.messages[-1]
        return list(message.content)


def split_prompt_content(blocks: Sequence[Any]) -> tuple[str, list[ImageContent]]:
    """Split rendered content into (text, images) for ``Session.prompt``.

    ``TextContent`` and ``ImageContent`` are the only two shapes this seam has
    ever forwarded. NOTHING ELSE IS TOUCHED, deliberately: this splitter's
    target is ``Session.prompt(text, images)`` and the evaluation arm captures
    screenshots, never recordings, so an ``AudioContent`` (or any block a
    future union adds) is dropped rather than reaching ``block.text`` — before
    this guard the first audio block raised ``AttributeError``, invisible to
    pyright behind the ``Sequence[Any]`` parameter (agent review round 1,
    queued latent crash).
    """

    texts: list[str] = []
    images: list[ImageContent] = []
    for block in blocks:
        if isinstance(block, ImageContent):
            images.append(block)
        elif isinstance(block, TextContent):
            texts.append(block.text)
    return "\n".join(texts), images


#: Maximum length matching ``CapturedFrame.revision_id`` in ``harness/types.py``.
_MAX_CAPTURE_REVISION_ID_LENGTH = 256


def _with_screen_capture_claims(blocks: Sequence[Any], observation_id: str) -> list[Any]:
    """Attach bounded capture claims to screen-capture image blocks for the wire.

    WHY HERE (AND NOT ON ``ObservationRenderer.render``). The renderer serves
    both ``Session.prompt`` (observation zero and continuations, which expect
    harness ``ImageContent`` instances via :func:`split_prompt_content` and do
    not pass through the MCP bridge) and ``ActionBridge`` replies (which cross
    the UNIX socket into ``action_server._to_mcp_result`` and receive harness-
    scoped ``CapturedFrame`` provenance at ``mcp.tool_bridge``). Attaching the
    producer claim on the bridge's reply path stamps every MCP screen-capture
    observation with ``stream_id="screen"`` (``"screen:<idx>"`` for additional
    displays in multi-frame observations so sibling frames never supersede each
    other) and ``revision_id=observation_id`` (bounded to ``CapturedFrame``'s
    1..256 char limit) while keeping prompt blocks untouched.
    """
    cleaned = observation_id.strip() if isinstance(observation_id, str) else ""
    revision_id = cleaned[:_MAX_CAPTURE_REVISION_ID_LENGTH] if cleaned else "unknown"
    out: list[Any] = []
    image_index = 0
    for block in blocks:
        if isinstance(block, ImageContent):
            stream_id = "screen" if image_index == 0 else f"screen:{image_index}"
            image_index += 1
            out.append(
                {
                    "type": "image",
                    "data": block.data,
                    "mime_type": block.mime_type,
                    "capture_claim": {
                        "stream_id": stream_id,
                        "revision_id": revision_id,
                    },
                }
            )
        elif isinstance(block, Mapping) and block.get("type") == "image":
            stream_id = "screen" if image_index == 0 else f"screen:{image_index}"
            image_index += 1
            if block.get("capture_claim") is None:
                out.append(
                    {
                        **block,
                        "capture_claim": {
                            "stream_id": stream_id,
                            "revision_id": revision_id,
                        },
                    }
                )
            else:
                out.append(block)
        else:
            out.append(block)
    return out


def _bounded_cause(error: BaseException, *, limit: int = 300) -> str:
    """``Class: message``, bounded -- the one rendering the wedge sentences,
    the record payloads and the outcome diagnostic share.

    Never a repr and never a traceback: the adapter's own discipline is that
    its error text is canary-checked and safe to show, and a raw exception's
    repr is the thing that is not (it can embed a literal credential).
    """

    return f"{type(error).__name__}: {error}"[:limit]


def _bridge_wedge_sentence(
    error: BaseException,
    *,
    committed: bool,
    recovery_attempted: bool,
    recover_error: BaseException | None,
    not_applied: bool = False,
    not_applied_limit: int | None = None,
) -> str:
    """The one sentence a wedge ends with -- model-facing, record and outcome.

    It must say WHICH failure wedged the bridge and WHAT was tried, because
    the ``end_requested``-only shape this replaces (an ``agent_stop``) left
    every reader to reconstruct the cause from ``events.jsonl`` by hand. The
    three branches mirror the three states the recovery can end in; the
    sentence is deliberately singular so the transcript, the record and the
    outcome cannot drift into three different stories.
    """

    if not_applied_limit is not None:
        # Checked FIRST: the cap ends the episode without a re-read, and the
        # sentence must say the environment kept refusing rather than imply
        # the batch's state was ambiguous (it was declared not applied).
        attempted = (
            f"the environment refused {not_applied_limit + 1} consecutive batches "
            "without applying any of them, so it is not recovering and the "
            f"re-bind bound ({not_applied_limit} consecutive) is spent"
        )
    elif recover_error is not None:
        attempted = (
            "a re-read of the environment's current observation failed too "
            f"({_bounded_cause(recover_error)})"
        )
    elif recovery_attempted:
        attempted = "the re-read returned no observation"
    elif not_applied:
        attempted = (
            "the batch was declared not applied, but no re-read path is wired "
            "into this build, so the binding cannot be re-established"
        )
    elif committed:
        attempted = (
            "no re-read path is wired into this build, so the binding cannot " "be re-established"
        )
    else:
        attempted = (
            "the failure did not declare the batch committed, so the batch's "
            "state is ambiguous and re-reading is not safe"
        )
    return (
        f"action bridge wedged by a transport error ({_bounded_cause(error)}); "
        f"{attempted}. The observation binding could not be re-established, so "
        "no further batch -- including a finish -- can run and the episode is "
        "ending."
    )


# ---------------------------------------------------------------------------
# The bridge: the episode half of the action wire
# ---------------------------------------------------------------------------

#: Called for every executed batch; the driver records it. Receives the batch
#: and the adapter's result.
RecordBatch = Callable[[str, Mapping[str, Any]], None]

#: The execution seam. The driver fills it with the adapter call plus its
#: read-back recovery; tests fill it with anything that looks like
#: ``ExecuteResult``.
ExecuteBatch = Callable[[ActionBatch], Awaitable[Any]]


#: The re-bind seam: one bounded attempt to fetch the observation the episode
#: may continue from, called by the bridge after an execute failure that is
#: RE-BINDABLE (``_rebindable_failure``: the committed read-back class, or a
#: pre-dispatch refusal). The driver fills it with the read-only ``observe``
#: call; tests fill it with a fake.
#: ``None`` means the bridge has no re-read path and a failed execute is
#: terminal -- legibly (see ``ActionBridge._after_failed_execute``).
class RecoverObservation(Protocol):
    """The re-bind seam explicitly distinguishes cached and live reads.

    Only a declared not-applied batch requests ``fresh=True``. Other recovery
    classes retain their cached binding and exact-equality validation.
    """

    def __call__(self, *, fresh: bool = False) -> Awaitable[Observation]: ...


def _split_ask_delivery(delivery: Any) -> tuple[dict[str, Any] | None, str | None]:
    """The ask seam's return, split into (canonical receipt, answer text).

    The real seam returns the adapter's ``AskUserExchangeResult`` -- the
    canonical public receipt (ask_id, request digest, accepted/declined,
    public answer). Scripted doubles may return a bare answer string (no
    receipt exists at that seam, and none is invented); ``None`` is a
    declined/empty exchange either way.
    """

    if isinstance(delivery, AskUserExchangeResult):
        return delivery.model_dump(mode="json"), delivery.answer
    if delivery is None:
        return None, None
    return None, str(delivery)


def _ask_delivery_sentence(answer: str | None, receipt: dict[str, Any] | None) -> str:
    """The ask exchange's report, as the model reads it on the tool result.

    Written to be honest in BOTH directions: an empty/declined exchange says so
    explicitly (never an invented answer, never silence), and a real answer is
    quoted verbatim -- the answer text is the exchange's product and the whole
    point of carrying it into the next root request.

    THE RECEIPT RIDES THE TEXT (R4, review round 1). The MCP forwarding layer
    delivers only the reply's CONTENT blocks to the next root request -- the
    bridge-local ``details`` never reach the model -- so the canonical
    exchange receipt is rendered INTO the text when one exists (a bare
    scripted answer has no receipt to render).
    """

    if answer is None:
        sentence = (
            "The simulated user did not provide an answer for this ask (declined "
            "or empty); continue with what you know and do not repeat the same "
            "question."
        )
    else:
        sentence = f"The simulated user answered: {answer}"
    if receipt is not None:
        sentence += "\nask_user exchange receipt: " + json.dumps(
            receipt, sort_keys=True, ensure_ascii=False
        )
    return sentence


@dataclass
class ActionBridge:
    """One episode's action bridge: token, budget, execution, refusals.

    The state machine is ``runner/action_tool.py``'s, per the design's rule
    that the session arm keeps the SAME action contract: one batch per turn,
    validate-before-consume, frames rendered by the one renderer, refusals
    carrying the shared vocabulary's class and hint. What is different is only
    WHERE it lives -- behind an MCP tool call instead of a loop-injected tool
    -- because a session cannot have tools injected into its LoopContext by a
    consumer (that would be exactly the harness coupling the design forbids).

    One deliberate ADDITION to that state machine: the completion gate
    (:attr:`completion_gate`, the runner's own contract), because the first
    real-task run measured what its absence costs -- a session that filled a
    form correctly, claimed ``finish`` without submitting, and scored binary 0
    where the reply channel's identical answers scored 1.0 through its
    challenge.
    """

    endpoint: Path
    surface: ActionSurface
    render: Callable[[Observation], list[Any]]
    execute: ExecuteBatch
    max_steps: int
    record: RecordBatch | None = None
    # Separate from screen-bound batches: commands return text, not observations.
    run_command: Callable[[str, float], Awaitable[Any]] | None = None
    #: The ask seam. The real driver returns the adapter's canonical
    #: ``AskUserExchangeResult`` (receipt + answer); scripted doubles may
    #: return a bare answer string, which the bridge renders without inventing
    #: a receipt (see ``_split_ask_delivery``).
    ask: Callable[[ActionBatch], Awaitable[Any]] | None = None
    #: The re-bind seam (see :data:`RecoverObservation`): exactly ONE read of
    #: the environment's current observation, attempted after an execute
    #: failure that is re-bindable (``_rebindable_failure``: the committed
    #: read-back class, or a pre-dispatch refusal), or after the SESSION cleared
    #: an ambiguous delivery for it (``AmbiguousRebindCleared`` -- raised only
    #: once a bounded probe of the guest's control server answered). The bridge
    #: owns WHEN; the driver owns the RPC. ``None`` degrades a failed execute
    #: to a legible end rather than a silent one.
    recover: RecoverObservation | None = None
    #: The shared renderer's read-only variant, used only for a fresh recovery:
    #: unchanged pixels describe a capture, not an action that never happened.
    render_read_only: Callable[[Observation], list[Any]] | None = None
    #: The task as it was stated -- the reset observation's text -- restated by
    #: the completion challenge (the same source the runner's gate uses).
    instruction: str = ""
    #: The runner's completion-gate controls, carried here so the session path
    #: has the IDENTICAL contract (see ``runner/completion.py``): at the default
    #: ON, the first ``done`` claim is challenged once and the second is always
    #: accepted, so the gate can never trap an episode in a challenge loop. A
    #: control arm flips the gate rather than the code path: the driver's
    #: ``--no-completion-gate`` disables the gate for BOTH channels, and the
    #: ``completion_challenges`` config bound applies to both (it has no CLI
    #: flag).
    completion_gate: bool = True
    completion_challenges: int = 1
    #: The runner's premature-terminal gate (``runner/completion.py``, second
    #: rule): a ``failed``/``infeasible`` finish before any batch executed is
    #: challenged once, from its own fixed budget. Same config field, same
    #: driver flag (``--no-premature-terminal-gate``) as the reply channel.
    premature_terminal_gate: bool = True
    #: The channel sentence appended to the challenge -- see
    #: :data:`CHALLENGE_REPLY_GUIDANCE`.
    reply_guidance: str | None = None
    #: The no-progress policy: the runner's OWN turn-window guards
    #: (``runner.guards.progress_guards``), evaluated after every executed batch
    #: exactly where ``EpisodeRunner._step`` evaluates them. ``None`` (the
    #: default) keeps no turn window and runs no guard code, so a bridge built
    #: without it is byte-for-byte the old one.
    #:
    #: WHY THE SESSION ARM NEEDS IT (OSWorld task030, 2026-10-28): the model
    #: repeated one no-op chord on a frozen screen and the bridge accepted 53
    #: calls; the recorded batches trip ``RepeatedBatchGuard`` at step 14 and
    #: ``NoChangeGuard`` at step 16, so the reply arm would have stopped it.
    #: WHY ONLY TURN-WINDOW GUARDS: the bridge cannot see the runner's cost,
    #: cycle or wall counters, and a budget guard fed zeros would never fire
    #: while reading as enforced -- so anything else is refused at build.
    progress_guards: tuple[EpisodeGuard, ...] | None = None
    #: The episode's own budget, required beside ``progress_guards`` because
    #: ``GuardInput`` carries one. The turn-window guards never read it.
    progress_budget: BudgetAuthorization | None = None

    #: Set when the bridge has decided the episode should end (``finish``, the
    #: step budget). The driver reads it after the turn: a reason here is the
    #: episode's own terminal, and the driver will not re-prompt.
    end_requested: str | None = None
    #: Set beside ``end_requested`` when the terminal is the bridge's OWN (a
    #: wedge, :data:`BRIDGE_WEDGED_TERMINAL`): the one sentence naming the
    #: transport failure and what was attempted. The driver folds it into the
    #: outcome's ``diagnostic`` so the record and the driver's summary agree on
    #: WHY the run ended, instead of both saying only that it ended.
    end_diagnostic: str | None = None
    #: The guard code when a progress guard ended the episode, else ``None``.
    #: Kept apart from ``end_requested`` so the driver maps a guard stop to
    #: ``truncated`` without hard-coding the guard vocabulary.
    progress_stop_code: str | None = None
    #: THE COMPLETION VERIFIER (``evaluation/completion_verifier.py``): called
    #: with ``(claim, observation, round)`` on a ``done`` claim while rounds
    #: remain, and returns a ``VerifierVerdict``. ``None`` -- the default, and
    #: what ``rounds=0`` leaves -- is today's finish branch exactly. Injected by
    #: the driver after the session opens (the verifier is a child of that
    #: session), so the bridge never holds a session reference itself.
    verifier: Callable[[FinishAction, Observation, int], Awaitable[Any]] | None = None
    verifier_rounds: int = 0
    #: The verifier's worst-case envelope (``completion_verifier
    #: .verifier_envelope_s``: probe + wall cap + cancel join, review M2): the
    #: claim is only verified when the episode's remaining wall
    #: (``wall_remaining``) can hold ALL of it, because a check that outlives
    #: the episode would cost the finish it is checking.
    verifier_envelope_s: float = 0.0
    wall_remaining: Callable[[], float | None] | None = None
    #: Unprefixed record writer for the ``verifier_*`` rows (the ``record``
    #: seam above prefixes ``action_``); ``None`` records nothing.
    record_event: Callable[[str, dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        # The token is armed with observation zero, which only exists once the
        # environment has reset -- so the bridge is constructed ARMED LATER
        # (``arm``) rather than with a placeholder. Serving before arming is a
        # driver bug and is answered as a plain refusal, not an exception into
        # the socket handler.
        self._token: PendingObservationToken | None = None
        self._steps = 0
        # THE ATTEMPTED OUTPUT-GROUP CLOCK (audit §45-49). Every COMPLETED
        # root output group -- a world batch, a refused frame/schema attempt,
        # a local-tool-only turn, an ask/finish proposal, a committed
        # read-back loss or terminal prose -- reserves one slot here, keyed
        # by the generated assistant message that produced it. Kept SEPARATE
        # from ``_steps`` (the admitted/bound-world epoch the public
        # ``steps`` still reports, unchanged): this is the clock the horizon
        # is ENFORCED on, so a run cannot spend a whole budget on groups the
        # world never admitted. No second ledger: its rows go to the same
        # RecordSink below.
        self._attempted_groups = 0
        # Attempts include invalid/refused commands, not just target executions.
        # This is telemetry only: a command is not a decision-budget unit.
        self.command_attempts = 0
        self._attempted_keys: set[str] = set()
        #: The group currently being served -- its key, the outcome kind its
        #: row will carry, and whether that row was already written.
        self._attempted_current: str | None = None
        self._attempted_kind: str | None = None
        self._attempted_recorded = False
        self._lock = asyncio.Lock()
        self._server: asyncio.AbstractServer | None = None
        self._closed = False
        #: How many completion challenges this episode has made; bounded by
        #: ``completion_challenges``. The counter lives HERE, not on the record,
        #: for the runner's reason: the bound is a property of the episode's
        #: protocol, not of any writer.
        self._completion_fired = 0
        #: Premature-terminal challenges made; bounded by
        #: ``PREMATURE_TERMINAL_CHALLENGES`` and kept apart from
        #: ``_completion_fired`` so it never spends the ``done`` budget.
        self._premature_fired = 0
        #: Verifications started (bounded by ``verifier_rounds``), and the round
        #: currently running -- the window ``inspect_command`` is gated on. Set
        #: only while ``call`` holds ``_lock`` awaiting the verdict, so the
        #: worker's turn is parked and nothing else drives the guest.
        self._verifier_fired = 0
        self._verifying: int | None = None
        #: Requirements a verifier challenge named UNMET that no later check
        #: has passed. The accepting ``finish`` row carries them as
        #: ``unverified_unmet`` -- 'a check named these and nothing re-verified
        #: them', NOT 'not done': the worker may well have fixed them in a
        #: round the verifier never got to see. REPLACED only by a later
        #: verdict that names its own ``UNMET:`` lines (a FAIL that narrows the
        #: list narrows it); a capped or line-less INCONCLUSIVE keeps it (QA
        #: Q1: main33 had 18 of 19 verdicts hit a cap, and wiping the list there
        #: made an unchecked re-finish look clean). CLEARED only by a PASS.
        self._verifier_unmet: list[str] = []
        #: Why the most recent ``done`` claim got no verdict, written next to
        #: ``unverified_unmet`` so a reader can tell 'rounds spent' from a
        #: check skipped for budget, wall, error or refusal.
        self._verifier_not_run: str | None = None
        #: Non-terminal batches dispatched to the adapter -- the runner's
        #: ``_steps_taken`` analogue (see the increment for why at dispatch).
        #: ``_steps`` cannot serve: it counts admitted output epochs, which a
        #: challenged finish and an ask exchange also consume.
        self._executed = 0
        #: ``(observation_id, rendered blocks)`` for every screen this bridge
        #: has shown: observation zero in ``arm``, each executed result in
        #: ``call``. The completion challenge re-attaches the state the model is
        #: looking at from HERE instead of calling the renderer again -- the
        #: renderer is stateful and a second render would append a duplicate
        #: turn to the transcript the model is shown.
        #: ``(observation_id, rendered blocks, step position rendered with)``.
        #: The position is kept so a re-attach (the completion challenge) can
        #: restate the budget line at the position CURRENT then -- the
        #: challenge itself charges a step after the screen was rendered.
        self._initial_shown: tuple[str, list[Any], StepPosition | None] | None = None
        self._last_shown: tuple[str, list[Any], StepPosition | None] | None = None
        #: The terminal assistant message the text-only continuation and the
        #: ``agent_stop`` label read. Updated by
        #: ``fold`` on every ``MessageEndEvent``, so once the turn ends this is
        #: the message the run ended on -- a prose "Done" never reaches
        #: ``call``, so the event stream is the only place the bridge can see
        #: it (see ``text_only_continuation``).
        self._last_assistant_message: Message | None = None
        #: The ask answer's delivery, staged by ``call`` for THIS call only and
        #: consumed by whichever result path answers it (the normal return, a
        #: recovered read-back, or the wedge end): the adapter's answer text
        #: and exchange receipt must ride the NATIVE tool result -- the content
        #: the next root request re-reads -- instead of being discarded at the
        #: ask call (the QA bridge matrix's ask-sentinel defect).
        self._pending_ask_delivery: list[Any] = []
        self._pending_ask_receipt: dict[str, Any] | None = None
        #: The most recent observation, for the prose challenge's frame
        #: re-attachment. `arm` holds observation zero; every executed batch
        #: replaces it, so it is the observation ``_last_shown`` was rendered
        #: from and the one a corrective reply binds to.
        self._last_observation: Observation | None = None
        #: Declared not-applied failures re-bound since the last successful
        #: batch; bounded by :data:`NOT_APPLIED_REBIND_LIMIT`. Reset by a
        #: successful ``execute`` only -- a re-bind of any other class is not
        #: evidence the environment accepts input again.
        self._consecutive_not_applied = 0
        if self.progress_guards is not None:
            foreign = [
                type(guard).__name__
                for guard in self.progress_guards
                if not isinstance(guard, TURN_WINDOW_GUARD_TYPES)
            ]
            if foreign:
                raise SessionArmError(
                    "the session arm runs only turn-window progress guards "
                    f"(it cannot feed cost or budget counters): {', '.join(foreign)}"
                )
            if self.progress_budget is None:
                raise SessionArmError("progress_guards require the episode's progress_budget")
        #: The executed turns the progress guards read, in the runner's shape:
        #: ``EpisodeTurn(observation, batch)`` where the batch is the one the
        #: model chose ON that observation. Only EXECUTED batches enter (a
        #: refusal ran nothing, a recovery re-read is not a decision), and the
        #: list is trimmed to ``RECENT_TURNS_WINDOW`` -- the runner's bound.
        #: Stays empty when the policy is off.
        self._progress_turns: list[EpisodeTurn] = []
        #: Assistant message ids already answered by
        #: :meth:`text_only_continuation`: one continuation per message, so a
        #: delivery that yields no new assistant message cannot loop on it.
        self._continued_message_ids: set[str] = set()

    def arm(self, observation: Observation) -> None:
        """Arm the token with the episode's first observation.

        The first screen is rendered here, ONCE, and kept: the prompt is built
        from :attr:`initial_blocks`, and the completion challenge re-attaches
        the same blocks when the episode's first call is a finish.
        """

        if self._token is not None:
            raise SessionArmError("the action bridge was already armed with an observation")
        self._token = PendingObservationToken(observation)
        self._initial_shown = (
            observation.observation_id,
            list(self.render(observation)),
            self.step_position(),
        )
        self._last_observation = observation

    @property
    def initial_blocks(self) -> list[Any]:
        """The first screen's rendered content, as the prompt shows it."""

        if self._initial_shown is None:
            raise SessionArmError("the action bridge has no first screen; arm it first")
        return self._initial_shown[1]

    @property
    def steps(self) -> int:
        return self._steps

    def step_position(self) -> StepPosition | None:
        """The budget position the model is shown, on the ENFORCED clocks.

        ``max_steps`` is enforced on BOTH clocks (``call`` refuses at
        ``_attempted_groups >= max_steps`` and at ``_steps >= max_steps``), so
        the binding one -- the larger -- is what has been used: stating the
        smaller would promise steps the bridge will refuse. Read live, so a
        ``max_steps`` changed mid-run is stated as the value now enforced --
        the driver's stop gate reads this same ``bridge.max_steps``. ``None``
        for a cap below 1: that episode is refused at its first call and has
        no position to state. See ``runner.step_budget`` for why the model is
        told at all.
        """

        return enforced_position(max(self._steps, self._attempted_groups), self.max_steps)

    @property
    def attempted_groups(self) -> int:
        """Completed root output groups reserved on the ATTEMPTED clock.

        The horizon the episode is ENFORCED on (see ``call``); the public
        ``steps`` stays the admitted/bound-world epoch, unchanged, so every
        existing reader of the outcome and records keeps its old meaning.
        """

        return self._attempted_groups

    def _challenge_epoch_pair_fits(self) -> bool:
        """Whether this channel's clocks can hold a challenge AND its reply.

        The runner charges a challenge to the model's retry allowance; this
        channel charges every admitted output group, the re-ask included, and
        ``max_steps`` bounds those epochs (blueprint §3). A challenge spends one
        epoch, so the model's answer needs a second one: where the budget cannot
        hold both, challenging CONSUMES the episode's last epoch and the
        declaration it asked about never arrives. Measured by QA at
        ``max_steps == 1``: a step-0 ``finish(infeasible)`` -- the declaration a
        genuinely infeasible task is scored on -- ended ``truncated / max-steps``
        with no ``finish`` row at all, where the control arm recorded it.

        So the gate DECLINES when the exchange does not fit, instead of spending
        a budget that cannot complete what it starts. Both clocks are checked
        because ``max_steps`` is enforced on both: ``_steps`` (admitted epochs)
        and ``_attempted_groups`` (reserved at admission, so a refused group is
        still spent).
        """

        return self._steps + 2 <= self.max_steps and self._attempted_groups + 1 <= self.max_steps

    @property
    def verification_round(self) -> int | None:
        """The verifier round running now, else ``None`` -- ``inspect_command``'s gate."""

        return None if self._closed or self.end_requested is not None else self._verifying

    def _record_verifier(self, kind: str, payload: dict[str, Any]) -> None:
        if self.record_event is not None:
            self.record_event(kind, payload)

    async def _maybe_verify(self, claim: FinishAction, pending: Observation) -> Any:
        """Run the completion verifier on this claim, or return ``None``.

        ``None`` means "today's finish path": no verifier, a non-``done`` claim
        (premature/failed/infeasible keep their own rules), rounds spent, a
        budget that cannot hold the exchange, or a verifier that never ran.
        Every case but the first two is RECORDED (``verifier_skipped``): a
        silently skipped check reads exactly like one that was never armed.

        The fit test is the premature gate's (``_challenge_epoch_pair_fits``:
        a FAIL must be able to pay for its challenge AND the worker's next
        finish) plus the episode wall, which must hold the verifier's whole
        envelope (probe + wall cap + cancel join) -- no extra margin is
        invented here; what remains after the check is the worker's.

        Runs with ``_lock`` HELD (from ``call``): that is what parks the worker
        and keeps the guest quiescent, and why the verifier's guest reads go
        through the lock-free ``inspect_command`` instead of ``call_command``.
        """

        if self.verifier is None:
            return None
        if claim.status != "done":
            self._verifier_not_run = f"claim-{claim.status}"
            return None
        if self._verifier_fired >= self.verifier_rounds:
            self._verifier_not_run = "rounds-spent"
            return None
        round_ = self._verifier_fired + 1
        reason: str | None = None
        if not self._challenge_epoch_pair_fits():
            reason = "step-budget"
        elif self.wall_remaining is not None:
            remaining = self.wall_remaining()
            if remaining is not None and remaining <= self.verifier_envelope_s:
                reason = "wall"
        if reason is not None:
            self._verifier_not_run = reason
            self._record_verifier(
                "verifier_skipped",
                {
                    "round": round_,
                    "reason": reason,
                    "steps": self._steps,
                    "max_steps": self.max_steps,
                },
            )
            return None
        self._verifier_fired = round_
        self._verifying = round_
        try:
            verdict = await self.verifier(claim, pending, round_)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 -- a broken check must not cost the finish
            self._verifier_not_run = "error"
            self._record_verifier(
                "verifier_skipped",
                {"round": round_, "reason": "error", "detail": f"{type(error).__name__}: {error}"},
            )
            return None
        finally:
            self._verifying = None
        if verdict.ended_by == "refused":
            self._verifier_not_run = "refused"
            self._record_verifier(
                "verifier_skipped",
                {"round": round_, "reason": "refused", "detail": verdict.findings},
            )
            return None
        self._record_verifier(
            "verifier_verdict",
            {
                "round": round_,
                **verdict.as_record(),
                "disposition": verdict_disposition(verdict.status),
            },
        )
        self._verifier_not_run = None
        if verdict.status == "PASS":
            # The only thing that clears the list: an independent read agreed.
            self._verifier_unmet = []
        return verdict

    def _verifier_challenge(
        self, claim: FinishAction, pending: Observation, verdict: Any
    ) -> dict[str, Any]:
        """A FAIL/INCONCLUSIVE verdict, delivered as this claim's challenge.

        Accounted EXACTLY as the self-check challenge (one admitted epoch, one
        ``completion_challenges`` unit, the same group kind and terminal
        detail), so the clocks and the outcome's challenge count cannot tell
        the two apart except by the row's ``trigger``. The findings ride AHEAD
        of the standard challenge text, so the challenge's own wording (and
        its closing reply sentence) stays the shared builder's.
        """

        self._consume_output_epoch("finish-challenged")
        self._mark_group_kind("finish-challenged")
        self._completion_fired += 1
        challenge = build_completion_challenge(
            claim=claim,
            instruction=self.instruction,
            observation=pending,
            reply_guidance=self.reply_guidance,
        )
        from local_operator.harness.verifier import (
            build_verdict_challenge,
            unmet_requirements,
        )

        # The verdict's own section is the generic builder's (it lists each
        # UNMET requirement and says an unchanged re-finish is recorded with
        # them as unverified-unmet unless a later check passes); remembering
        # the list is what makes that sentence true. Replace, never wipe: a
        # verdict naming no lines (a cap, a bare INCONCLUSIVE) says nothing
        # about the earlier ones (QA Q1).
        named = unmet_requirements(verdict.findings)
        if named:
            self._verifier_unmet = named
        challenge = f"{build_verdict_challenge(verdict.status, verdict.findings)}\n\n{challenge}"
        if self.record is not None:
            self.record(
                "completion_challenged",
                {
                    "status": claim.status,
                    "reason": claim.reason,
                    "challenge": challenge,
                    "observation_id": pending.observation_id,
                    "trigger": "verifier",
                    "verdict": verdict.status,
                },
            )
        return {
            "content": [
                TextContent(text=challenge),
                *_with_screen_capture_claims(self._shown_blocks(pending), pending.observation_id),
            ],
            "is_error": False,
            "details": {"terminal": "completion-challenged"},
        }

    def _group_key(self) -> str:
        """The canonical key of the output group being served.

        The assistant message that carried the calls IS the group: the fold
        stores it on ``MessageEndEvent`` before any of its tool calls execute,
        so every call of one model output reads the SAME id -- multi-call
        groups charge once and duplicate deliveries dedupe. No tool-name,
        model-name or task-id heuristic feeds this key (the audit's rule);
        the per-call fallback exists only for a driver bug (a call before any
        assistant message), where over-counting one group beats a silently
        free one.
        """

        message = self._last_assistant_message
        if message is None:
            return f"pre-message:{uuid.uuid4().hex[:12]}"
        return f"message:{message.id}"

    def _reserve_output_group(self) -> str | None:
        """Reserve the current output group on the attempted clock.

        Called at ``call`` ENTRY, BEFORE validation: the Nth group is
        reserved even when its batch is refused -- a schema/frame refusal
        after explicit action output consumed a model output group, and the
        runner charges those to the horizon even though they never bound a
        screen token (the token is untouched here).

        Returns the group key when the call may proceed, ``None`` when this
        is group N+1 (the budget is spent). A call whose group is ALREADY
        reserved -- a second tool call or action in the SAME output group --
        is never refused by this gate: the group was charged once and its
        remaining calls pair exactly as before.
        """

        key = self._group_key()
        if key in self._attempted_keys:
            return key
        if self._attempted_groups >= self.max_steps:
            return None
        self._attempted_keys.add(key)
        self._attempted_groups += 1
        self._attempted_current = key
        self._attempted_kind = None
        self._attempted_recorded = False
        return key

    def _mark_group_kind(self, kind: str) -> None:
        """Record the group's outcome kind -- FIRST writer wins.

        A same-group follow-up call (a second action of one model output, a
        duplicate delivery) must not rename the group: its late refusal would
        otherwise overwrite an admitted batch's ``batch`` kind with the
        refusal class. The first call's outcome describes how the group
        actually completed.
        """

        if self._attempted_kind is None:
            self._attempted_kind = kind

    def _reserve_message_group(self, message: Message) -> None:
        """Charge the completed root message's group at its own boundary.

        WHY THIS EXISTS BESIDE THE TURN-END CHARGE (R1 C1, measured on the
        real stack: ``wire_calls=2`` for a local-tool-only Nth group, with
        the extra turn's tool executing). The loop asks its graceful-cancel
        question at the end-of-tools boundary BEFORE it yields
        ``TurnEndEvent`` (``loop.py``: the check precedes the event). A stop
        requested when the sink sees that TurnEnd is therefore first READ at
        the next boundary -- one more root request went out. The completed
        message is the earliest boundary that precedes the loop's check:
        charging here -- before its calls are validated or dispatched --
        both keeps the attempted-group accounting identical for every
        call-set outcome and lets the sink's MessageEnd stop be read before
        the next root prediction. The Nth message's own calls still dispatch
        and pair; the graceful cancel is honoured only after the batch
        completes.

        TYPED, never guessed: a message whose ``stop_reason`` is ``"error"``
        did not complete (wordless provider fault) and is never charged;
        call-set kinds (batch/finish/ask/refusal) are written by the calls
        themselves exactly as before; the message id keeps multi-call and
        duplicate folds once.
        """

        if message.stop_reason == "error":
            return
        key = f"message:{message.id}"
        if key in self._attempted_keys:
            return
        if self._attempted_groups >= self.max_steps:
            return
        self._attempted_keys.add(key)
        self._attempted_groups += 1
        self._attempted_current = key
        self._attempted_kind = None
        self._attempted_recorded = False

    def _finalize_output_group(self) -> None:
        """Charge/record the turn's group at its end boundary.

        Two duties, one boundary (``TurnEndEvent``/``AgentEndEvent``):

        * a group the STREAM completed without any bridge call -- a
          local-tool-only turn or terminal prose -- was already charged at
          its message's own boundary (``_reserve_message_group``); its
          call-less kind (``local-tool``/``prose-terminal``) is stamped
          HERE, because the charge deliberately precedes any call-set
          classification, and this method is the next boundary that knows
          the message never reached ``call``;
        * the row of an already-reserved group is written here with the
          outcome kind its calls recorded (admitted batch, ask, finish,
          refusal class, read-back loss...).

        NOT a completed group: a turn whose assistant message's own typed
        ``stop_reason`` is ``"error"`` -- a wordless provider fault the loop
        may continue internally or end on. (The wire-level
        ``retryable_interruption`` marker it keys on lives upstream of this
        bridge; the message's stop_reason is the typed fact this layer sees.)
        Counting fault frames as output groups would charge the horizon for
        compute the model never got to complete; that is a TYPED fact, never
        a tool/model-name guess. An explicit next root request after a fault
        is a new group and charges normally; a read-back recovery inside one
        call is the same group, not another.
        """

        message = self._last_assistant_message
        # A turn whose assistant message carries the typed ``stop_reason``
        # "error" did not COMPLETE -- the loop may even continue it internally
        # (the wire-level ``retryable_interruption`` marker lives upstream of
        # this bridge; the message's own stop_reason is the typed fact this
        # layer sees). Non-completed faults are never output groups.
        faulted = message is not None and message.stop_reason == "error"
        if message is None:
            return
        key = f"message:{message.id}"
        if key in self._attempted_keys:
            # Charged at the message's own boundary (``_reserve_message_
            # group``): a call-less turn gets its typed kind NOW -- the
            # message carries the only facts the old turn-end charge read.
            # First-writer-wins keeps every call-set kind (batch, finish,
            # refusal class) exactly as the calls recorded it.
            if key == self._attempted_current:
                self._mark_group_kind("local-tool" if message.tool_calls else "prose-terminal")
            self._record_output_group()
            return
        if faulted:
            return
        if self._attempted_groups >= self.max_steps:
            return
        self._attempted_keys.add(key)
        self._attempted_groups += 1
        self._attempted_current = key
        self._attempted_kind = None
        self._mark_group_kind("local-tool" if message.tool_calls else "prose-terminal")
        self._attempted_recorded = False
        self._record_output_group()

    def _record_output_group(self) -> None:
        """Write the reserved group's row once, with its outcome kind.

        Same RecordSink ledger as every other row -- the admitted epoch's
        row and this one coexist; ``group_kind`` (never ``kind``: the row
        merge collision ``_consume_output_epoch`` documents) carries the
        per-kind reason.
        """

        if self._attempted_current is None or self._attempted_recorded:
            return
        self._attempted_recorded = True
        if self.record is not None:
            self.record(
                "attempted_group",
                {
                    "group_kind": self._attempted_kind or "unknown",
                    "attempted_groups": self._attempted_groups,
                    "message_id": self._attempted_current,
                },
            )

    @property
    def terminal(self) -> bool:
        return self._token is not None and self._token.terminal

    @property
    def last_assistant_message(self) -> Message | None:
        """The last assistant message the stream ended on.

        ``fold`` keeps it for the text-only continuation; the driver reads it back here so
        an ``agent_stop``'s ``terminal_reason`` can name the message the turn
        ended on without re-reading the record's ``events.jsonl``.
        """

        return self._last_assistant_message

    @property
    def completion_challenges_fired(self) -> int:
        """How many completion-gate challenges this episode delivered.

        The finish-call challenge is the gate's only trigger now (a text-only
        turn is continued, never challenged), so a reader of an ``agent_stop``
        can tell an ending that survived the gate from one the gate never saw.
        """

        return self._completion_fired

    def _shown_blocks(self, observation: Observation) -> list[Any]:
        """The rendered state a finish can bind to, for the challenge.

        Every observation a finish can bind to was rendered once -- observation
        zero by ``arm``, each executed result by ``call`` -- so the match is
        total by construction. The empty fallback exists only so a future
        arming path cannot make the bridge raise inside a socket handler; it is
        not a state either shipped path can produce.

        The blocks are the ones already shown -- never a re-render, which would
        charge the builder's per-turn state twice -- except that their budget
        line is restated at the position NOW: a challenge consumes a step after
        the screen was rendered, and the stale count would understate ``used``
        by one at the very moment the model weighs whether to stop.
        """

        for shown in (self._last_shown, self._initial_shown):
            if shown is not None and shown[0] == observation.observation_id:
                return restate_step_budget(shown[1], shown[2], self.step_position())
        return []

    def fold(self, event: AgentEvent) -> None:
        """Fold session events; the turn boundary re-arms the token.

        Folding is the DRIVER's job (as in the loop-driven design): the
        engine does not know the token exists, so the arming happens on
        ``TurnEndEvent`` and the next call reads the result. The text-only
        continuation reads the stream from the same seam: the terminal
        assistant message is the only copy of a text-only reply the bridge can
        see, because a message without a tool call never reaches ``call``.
        """

        if self._token is not None:
            self._token.fold(event)
        if isinstance(event, MessageEndEvent):
            message = event.message
            # ``AgentMessage`` is a union (``Message | CustomMessage``); the
            # continuation only ever reads a real assistant ``Message``, and the
            # isinstance check is what tells the type checker so.
            if isinstance(message, Message) and message.role == "assistant":
                self._last_assistant_message = message
                # EARLIEST boundary, BEFORE this message's calls are
                # validated or dispatched: the charge lands here so the
                # sink's MessageEnd stop (in ``run_session_episode``) is
                # read by the loop's own boundary check before it spends
                # the NEXT root request. A turn-end charge was first read
                # one boundary late and let a local-tool-only Nth group's
                # request through (R1 C1: wire_calls=2, the extra tool
                # executed).
                self._reserve_message_group(message)
        if isinstance(event, (TurnEndEvent, AgentEndEvent)):
            self._finalize_output_group()

    async def text_only_continuation(
        self, *, halted: Callable[[], str | None] | None = None
    ) -> list[Any] | None:
        """See :meth:`_text_only_continuation`; serialised with :meth:`call`.

        The bridge's ONE mutation lane: the step clocks, the progress window
        and the ask seam are the state ``call`` mutates under ``_lock``, so the
        continuation takes the same lock rather than relying on the turn
        having ended.

        ``halted`` is the driver's kill-switch probe (the episode wall), read
        AFTER the answer is obtained: see the method below for why the check
        at the driver's loop head is not enough.
        """

        async with self._lock:
            return await self._text_only_continuation(halted=halted)

    async def _text_only_continuation(
        self, *, halted: Callable[[], str | None] | None = None
    ) -> list[Any] | None:
        """The protocol's continuation for a turn that ended with NO tool call.

        WHY (arm main29, local-operator ``ad1aa4162a6e``, ``t29a-t003``). A
        session turn ends the moment the model replies with prose and no tool
        call. The arm used to give such an ending ONE follow-up, and only when
        a regex list (:func:`prose_claims_completion`) recognised the prose as a
        completion claim; anything else ended the episode as ``agent_stop`` /
        ``no-tool-call``. t003's last message claimed completion in prose
        ("Both slides verified in LibreOffice... Summary of what was done...")
        that matched none of the patterns, so the episode simply ended -- and
        the benchmark's own loop would NOT have ended there. Upstream OSWorld's
        ``lib_run_single.py`` (the ``if not actions:`` branch at L745-771, and
        the same branch at L1094/L1536/L1731/L1818) treats ANY response
        without actions as ``ASK_USER``: it answers with the task's user
        simulator when the environment has one, else with
        ``DEFAULT_USER_RESPONSE`` (L17-19), counts ONE step, and loops. Upstream
        baselines get that continuation; this arm now gives the same one, so
        the decision no longer depends on how the prose happens to be phrased.

        WHAT IT DOES, in the runner's order for an ask step:

        1. eligibility (all required): the episode has not ended (no accepted
           finish -- the summary prose that follows every accepted finish must
           not earn an exchange -- no truncation, no wedge); the terminal
           assistant message carries no tool call and was not already
           continued (one continuation per message, so a delivery that yields
           no new message cannot spin); both step clocks have room;
        2. ONE step is charged on the official output-epoch clock (upstream's
           ``step_idx += 1``), as an admitted ``ask_user`` batch is;
        3. the turn enters the progress window as a single-``ask_user`` batch
           -- exactly what it is in the protocol -- so the EXISTING
           ``ask-loop`` guard (``runner.guards.AskLoopGuard``) bounds a run of
           text-only turns, together with any real ``ask_user`` batches, with
           no new counter. A guard verdict truncates here, BEFORE the simulator
           is consulted (an answer the model would never read is not spent);
           a step that exhausts the budget ends ``max-steps`` the same way;
        4. the answer: the task's user simulator through the adapter's ask
           seam when the episode has one (the prose is the question, as
           upstream passes ``response``), else -- or when the simulator
           declines -- ``DEFAULT_USER_RESPONSE`` verbatim.

        CONSTRAINTS. With the progress policy OFF (``progress_guards`` is
        ``None``, the arm's historical opt-out) the window is not kept, and a
        text-only chain is bounded only by the step budget and the wall --
        upstream's own bound; the operator opted out of no-progress
        truncation, and this method does not quietly opt them back in. A
        failed simulator exchange is recorded and ENDS the continuation
        (``None``): substituting the default for a task that has a simulator
        would invent an answer the protocol would not give. An empty-text
        message is still put to the simulator, as upstream's ``respond("")``
        is, with :data:`EMPTY_REPLY_QUESTION` standing in for the empty string
        the wire refuses. A simulator answering ``None`` gets the default: the
        model must be handed text, and upstream would pass ``None`` on into its
        message list -- a value no model input here can carry. Both are
        deliberate deviations from ``lib_run_single.py`` L747-749.

        THE WALL CAN FIRE DURING THE ANSWER (review round 1, R1-1). Obtaining
        it is an adapter RPC -- with a simulator, a model call bounded only by
        ``step_timeout``. The driver's wall timer aborts the session, but
        between turns there is no turn to abort, and the next ``prompt``
        clears the sticky flag ("a fresh user prompt supersedes any earlier
        interrupt request", ``Session.prompt``), so a continuation delivered
        then would run a whole turn past the kill switch. ``halted`` is
        therefore re-read once the answer is in hand, and a reason it returns
        ends the continuation undelivered under that reason. Nothing awaits
        between this check and the driver's ``prompt``.

        Every outcome writes one ``text_only_continuation`` row, delivered or
        not, so the record says why the episode went on or stopped -- the
        budget sink's cancel included (the driver calls in for that ending
        too; see ``run_session_episode``).

        RETURNS the content to deliver as one harness-injected user turn (the
        answer text, then the screen the model was last shown with its budget
        line restated -- the blocks it must bind its next call to), or
        ``None`` when the episode ends here.
        """

        if self.end_requested is not None:
            return None
        token = self._token
        if token is None or token.terminal:
            return None
        message = self._last_assistant_message
        if message is None or message.tool_calls:
            return None
        if message.stop_reason in ("error", "aborted"):
            # A faulted or aborted message is not the model's reply (the
            # output-group clock treats it the same way); its ending keeps the
            # driver's label.
            return None
        if message.id in self._continued_message_ids:
            return None
        observation = token.pending
        if observation is None:  # pragma: no cover - an armed, non-terminal token holds one
            return None
        if self._steps >= self.max_steps or self._attempted_groups >= self.max_steps:
            # No step left to spend on an answer (the prose message itself may
            # have taken the last attempted group): nothing is charged, the
            # budget stop the driver's sink already raised ends the episode,
            # and the row says why it did not go on. The ending is NAMED as
            # the budget here, as the post-charge branch below names it: the
            # attempted clock can be spent while the official one is not
            # (refused groups charge only the attempted clock), and without
            # this the driver read the ending as the model's own
            # ``agent_stop`` while this row said ``max-steps`` (R1-2).
            token.mark_terminal()
            self.end_requested = "max-steps"
            self._continued_message_ids.add(message.id)
            if self.record is not None:
                self.record(
                    "text_only_continuation",
                    {
                        "message_id": message.id,
                        "steps": self._steps,
                        "delivered": False,
                        "stopped": "max-steps",
                    },
                )
            return None
        self._continued_message_ids.add(message.id)
        text = (message.text or "").strip()
        question = text[:_PROSE_CLAIM_MAX_CHARS]
        self._consume_output_epoch("text-only-continuation")
        row: dict[str, Any] = {
            "message_id": message.id,
            "question": question,
            "steps": self._steps,
        }
        if self._steps >= self.max_steps:
            # Upstream's ``step_idx += 1`` reached ``max_steps``: its loop
            # exits on that count, so the answer is never read. End here,
            # named, rather than hand the model a turn whose next action the
            # bridge can only refuse with the budget ACK.
            token.mark_terminal()
            self.end_requested = "max-steps"
            self._record_continuation(row, delivered=False, stopped="max-steps")
            return None
        # The turn as the protocol sees it: ONE ask_user batch on the screen
        # the model was shown. Bound to the pending observation, never
        # executed -- nothing on the screen changed, so the token stays armed
        # on it and the model's next call binds to the same observation.
        batch = ActionBatch(
            protocol_version="1.0",
            task_id=observation.task_id,
            episode_id=observation.episode_id,
            observation_id=observation.observation_id,
            actions=(
                AskUserAction(
                    observation_id=observation.observation_id,
                    request_id=f"text-only-{self._steps}-{uuid.uuid4().hex[:8]}",
                    question=question or EMPTY_REPLY_QUESTION,
                ),
            ),
        )
        verdict = self._evaluate_progress(observation, batch, observation)
        if verdict is not None:
            self._apply_progress_stop(token, verdict)
            self._record_continuation(row, delivered=False, stopped=verdict.code)
            return None
        answer: str | None = None
        # ``ask_exchange`` says what the seam did, so a reader can tell "the
        # task has no simulator / it declined" (the adapter answers both as a
        # clean decline) from "no exchange was attempted" (no adapter-owned
        # seam). An empty message is asked too (see EMPTY_REPLY_QUESTION).
        row["ask_exchange"] = "none"
        if self.ask is not None:
            try:
                delivery = await self.ask(batch)
            except Exception as error:  # noqa: BLE001 - recorded, and the episode ends legibly
                row["ask_exchange"] = "failed"
                row["error"] = f"{type(error).__name__}: {error}"[:400]
                self._record_continuation(row, delivered=False, stopped="ask-exchange-failed")
                return None
            receipt, answer = _split_ask_delivery(delivery)
            if self.record is not None and receipt is not None:
                self.record("ask_exchange", {"receipt": receipt})
            row["ask_exchange"] = "answered" if answer is not None else "declined"
        if answer is not None:
            row["answer_source"] = "user-simulator"
        else:
            answer = OSWORLD_DEFAULT_USER_RESPONSE
            row["answer_source"] = "default-user-response"
        row["answer"] = answer
        halt_reason = halted() if halted is not None else None
        if halt_reason is not None:
            # The kill switch fired while the answer was being obtained: the
            # step stays charged (it was spent, as upstream's ``step_idx``
            # is), the answer is recorded, and nothing is delivered.
            self._record_continuation(row, delivered=False, stopped=halt_reason)
            return None
        self._record_continuation(row, delivered=True, stopped=None)
        shown = self._shown_blocks(observation)
        note = [TextContent(text=CONTINUATION_SCREEN_NOTE)] if shown else []
        return [TextContent(text=answer), *note, *shown]

    def _record_continuation(
        self, row: dict[str, Any], *, delivered: bool, stopped: str | None
    ) -> None:
        """Write the one ``text_only_continuation`` row for a continuation."""

        if self.record is None:
            return
        payload = {**row, "delivered": delivered}
        if stopped is not None:
            payload["stopped"] = stopped
        self.record("text_only_continuation", payload)

    def _apply_progress_stop(self, token: Any, verdict: GuardVerdict) -> None:
        """End the episode on a progress-guard verdict (the runner's truncation).

        One definition for the executed-batch path in :meth:`call` and the
        text-only continuation: the token goes terminal so any later call is
        refused before execute, ``end_requested`` carries the guard's stable
        code, and the driver maps ``progress_stop_code`` to ``truncated`` and
        asks the session for its graceful stop.
        """

        token.mark_terminal()
        self.end_requested = verdict.code
        self.end_diagnostic = verdict.detail
        self.progress_stop_code = verdict.code
        if self.record is not None:
            self.record(
                "progress_stop",
                {"code": verdict.code, "detail": verdict.detail, "steps": self._steps},
            )

    async def start(self) -> None:
        self.endpoint.parent.mkdir(parents=True, exist_ok=True)
        # The wire is a UNIX socket inside the episode scratch: nothing off the
        # machine can reach it, and nothing outside the scratch can guess it.
        # Path length is the one platform trap (sockaddr_un is ~104 bytes on
        # macOS), so an over-long path fails loudly here rather than as a
        # confusing connect error inside the child.
        if len(str(self.endpoint).encode("utf-8")) >= 100:
            raise SessionArmError(
                f"action bridge endpoint {self.endpoint} is too long for a UNIX socket; "
                "put the episode scratch on a shorter path"
            )
        self._server = await asyncio.start_unix_server(
            self._handle, path=str(self.endpoint), limit=WIRE_READ_LIMIT_BYTES
        )

    async def stop(self) -> None:
        self._closed = True
        server = self._server
        self._server = None
        if server is not None:
            server.close()
            await server.wait_closed()
        try:
            self.endpoint.unlink()
        except OSError:
            pass

    async def call_command(
        self,
        arguments: Mapping[str, Any],
        *,
        caller_gone: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Run a negotiated text operation without consuming a screen token.

        Transport failures remain errors, not synthetic exit statuses. Recording
        metadata excludes output: sealed artifacts still identify exactly what ran.

        ``caller_gone`` is set by :meth:`_handle` when the MCP caller left (a
        client request timeout, an interrupted turn). Before dispatch the
        command is then never sent (``cancelled_before_dispatch``); after
        dispatch it is left to settle (see :meth:`_handle`) and its row is
        sealed as the unknown outcome the caller was left with.

        THE LANE WAIT IS BOUNDED. The MCP client's request timer runs from send,
        so time spent queued here comes out of the budget
        :func:`action_server_mcp_timeout_s` nested around the command's own
        deadlines. A command may wait for the lane only as long as that bound
        still leaves its full ``timeout_s + COMMAND_RPC_MARGIN_S +
        ACTION_SERVER_REPLY_SLACK_S`` after dispatch -- i.e. the headroom below
        the advertised maximum (``COMMAND_MAX_TIMEOUT_S - timeout_s`` at the
        declared bound; none at the maximum itself). Past it the command is
        refused UNSENT with a reply the caller still receives, instead of being
        cut by the client as a generic timeout whose outcome the model cannot
        know. No new number: the bound is derived from the deadlines already
        nested, and an unbounded client (``LOCAL_OPERATOR_MCP_TIMEOUT_MS=0``)
        leaves the wait unbounded.
        """
        from local_operator.evaluation.action_server import (
            COMMAND_DEFAULT_TIMEOUT_S,
            COMMAND_MAX_TIMEOUT_S,
        )

        self.command_attempts += 1
        requested = arguments.get("timeout_s", COMMAND_DEFAULT_TIMEOUT_S)
        client_timeout = action_server_client_timeout_s()
        lane_budget: float | None = None
        if (
            client_timeout is not None
            and type(requested) is int
            and 1 <= requested <= COMMAND_MAX_TIMEOUT_S
        ):
            # Invalid arguments get no budget: the locked path refuses them at
            # once, and a bound computed from a malformed value means nothing.
            lane_budget = client_timeout - (
                requested + COMMAND_RPC_MARGIN_S + ACTION_SERVER_REPLY_SLACK_S
            )
        # Screen actions, terminal admission and commands share ONE mutation
        # lane. Keep the ended-state check inside it so queued calls cannot run
        # after a finish accepted while they were waiting.
        if lane_budget is None:
            await self._lock.acquire()
        else:
            acquired = False
            if lane_budget > 0:
                try:
                    await asyncio.wait_for(self._lock.acquire(), lane_budget)
                    acquired = True
                except TimeoutError:
                    pass
            elif not self._lock.locked():
                # No headroom (a command at the advertised maximum): it may
                # take a FREE lane, but cannot afford to wait for a busy one.
                # ``wait_for(..., 0)`` would refuse even the free lane.
                await self._lock.acquire()
                acquired = True
            if not acquired:
                return self._refuse_unsent_command(
                    arguments,
                    outcome="refused_lane_busy",
                    text=(
                        "Not run: the remote computer is still busy with an earlier "
                        f"call, and waiting for it would leave this command's "
                        f"timeout_s of {requested} s too little time before the call "
                        "itself times out. Nothing was sent. Earlier calls -- "
                        "including one that was cut short and may still be running "
                        "-- finish first; retry after they have, or with a smaller "
                        "timeout_s."
                    ),
                )
        try:
            return await self._call_command_locked(arguments, caller_gone)
        finally:
            self._lock.release()

    def _refuse_unsent_command(
        self, arguments: Mapping[str, Any], *, outcome: str, text: str
    ) -> dict[str, Any]:
        """Refuse a command that was NEVER sent, and say so in the record.

        ``target_may_have_run: False`` is the point: unlike
        ``cancelled_after_dispatch`` this command provably did not reach the
        target, so a later reader (and a re-issue) need not treat it as an
        unknown mutation. No ``command_started`` row precedes it -- that row
        marks a dispatch.
        """
        if self.record is not None:
            self.record(
                "command",
                {
                    "call_id": f"command-{uuid.uuid4().hex[:12]}",
                    "command": arguments.get("command"),
                    "timeout_s": arguments.get("timeout_s"),
                    "cancelled": outcome == "cancelled_before_dispatch",
                    "dispatched": False,
                    "outcome": outcome,
                    "target_may_have_run": False,
                },
            )
        return {"content": [TextContent(text=text)], "is_error": True}

    async def _call_command_locked(
        self, arguments: Mapping[str, Any], caller_gone: asyncio.Event | None = None
    ) -> dict[str, Any]:
        from local_operator.evaluation.action_server import (
            COMMAND_DEFAULT_TIMEOUT_S,
            COMMAND_MAX_TIMEOUT_S,
        )
        from local_operator.evaluation.adapters.api import MAX_COMMAND_LENGTH

        def refusal(text: str) -> dict[str, Any]:
            return {"content": [TextContent(text=text)], "is_error": True}

        if self.run_command is None:
            return refusal("Remote commands are not available on this target.")
        if self.end_requested is not None:
            return refusal("The run has ended; no further commands may execute.")
        command = arguments.get("command")
        timeout = arguments.get("timeout_s", COMMAND_DEFAULT_TIMEOUT_S)
        if (
            set(arguments) - {"command", "timeout_s"}
            or not isinstance(command, str)
            or not command.strip()
            or len(command) > MAX_COMMAND_LENGTH
            or type(timeout) is not int
            or not 1 <= timeout <= COMMAND_MAX_TIMEOUT_S
        ):
            return refusal(
                "Invalid command arguments: supply a command and a bounded integer timeout_s."
            )
        if caller_gone is not None and caller_gone.is_set():
            # The caller left while this command was QUEUED on the lane (an
            # interrupted turn, or a client timeout the lane bound could not
            # prevent). It was told the call failed, so dispatching it now
            # would mutate the target unseen -- and twice if it re-issues.
            # Nothing is awaited between this check and dispatch below, so a
            # caller leaving after it is the after-dispatch case.
            return self._refuse_unsent_command(
                arguments,
                outcome="cancelled_before_dispatch",
                text="Not run: the caller cancelled this command before it was sent.",
            )
        row: dict[str, Any] = {
            "call_id": f"command-{uuid.uuid4().hex[:12]}",
            "command": command,
            "timeout_s": float(timeout),
        }
        # Seal the attempt before yielding: cancellation or a dead worker must
        # not erase the fact that a potentially mutating command was offered.
        if self.record is not None:
            self.record("command_started", dict(row))

        def record_cancellation(settled: dict[str, Any] | None = None) -> None:
            row.update(
                cancelled=True,
                outcome="cancelled_after_dispatch",
                target_may_have_run=True,
                exit_code=None,
                timed_out=None,
                stdout_truncated=None,
                stderr_truncated=None,
                error="CancelledError: command outcome unknown",
            )
            # The harness-side settlement of a command whose caller left, kept
            # BESIDE the model-facing fields rather than in them: the model was
            # never shown this result, so the row's outcome stays the unknown
            # it was left with (a late success must never read as green), while
            # the record still says what the target actually answered.
            if settled is not None:
                row["settled_after_cancel"] = settled
            if self.record is not None:
                self.record("command", row)

        def caller_left() -> bool:
            return caller_gone is not None and caller_gone.is_set()

        try:
            result = await self.run_command(command, float(timeout))
            # Some transports cannot stop an already dispatched HTTP request
            # and may swallow cancellation while collecting its late reply.
            # That reply must NEVER turn the caller's cancelled attempt green.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
        except asyncio.CancelledError:
            record_cancellation()
            raise
        except Exception as error:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                record_cancellation()
                raise asyncio.CancelledError from error
            if caller_left():
                record_cancellation({"error": f"{type(error).__name__}: {error}"})
                return refusal("The caller cancelled this command.")
            row.update(
                exit_code=None,
                timed_out=None,
                stdout_truncated=None,
                stderr_truncated=None,
                error=f"{type(error).__name__}: {error}",
            )
            if self.record is not None:
                self.record("command", row)
            return refusal(
                f"The target could not run the command ({type(error).__name__}: {error})."
            )
        details = result.model_dump(mode="json", exclude={"stdout", "stderr"})
        if caller_left():
            record_cancellation(details)
            return refusal("The caller cancelled this command.")
        row.update(details)
        if self.record is not None:
            self.record("command", row)
        text = (
            f"exit_code: {result.exit_code if result.exit_code is not None else 'none'}\n"
            f"timed_out: {str(result.timed_out).lower()}\n"
        )
        # A timeout names the limit that applied. "timed_out: true" alone does
        # not say whether the 60 s default or the caller's own value cut the
        # command, and a caller whose timeout never arrived (a misnamed
        # argument, an omitted one) kept re-issuing the same command against
        # the same default. Only on a timeout: every other result keeps the
        # text it had.
        if result.timed_out:
            text += (
                f"timeout_s: {timeout} (the limit that applied; the default is "
                f"{COMMAND_DEFAULT_TIMEOUT_S}, the maximum {COMMAND_MAX_TIMEOUT_S})\n"
            )
        # The target's own explanation of a command it could not run. Without
        # this line the result would read "exit_code: none / timed_out: false"
        # and say nothing about WHY -- the model would be told a command failed
        # and be unable to react to it, which is the state this field exists to
        # end (see ``RunCommandResult.error``).
        if result.error is not None:
            text += f"error: {result.error}\n"
        for stream in ("stdout", "stderr"):
            text += f"{stream}:\n{getattr(result, stream)}\n"
            if getattr(result, f"{stream}_truncated"):
                text += (
                    f"[TRUNCATED {stream}: produced {getattr(result, f'{stream}_bytes')} bytes]\n"
                )
        return {"content": [TextContent(text=text)], "is_error": False, "details": details}

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            request = decode_call(line)
            if request["tool"] == "run_command":
                caller_gone = asyncio.Event()
                operation = asyncio.create_task(
                    self.call_command(request.get("arguments") or {}, caller_gone=caller_gone)
                )
                disconnect = asyncio.create_task(reader.read(1))
                try:
                    done, _ = await asyncio.wait(
                        (operation, disconnect), return_when=asyncio.FIRST_COMPLETED
                    )
                    if disconnect in done:
                        # The command client half-closes on cancellation (an
                        # MCP request timeout, an interrupted turn). The command
                        # is DETACHED, not cancelled: cancelling it could not
                        # recall what the guest already runs, and cancelling
                        # the in-flight adapter RPC poisons its channel
                        # (``RpcClient.call``) and kills the worker -- the
                        # measured loss, where one cut ``timeout_s: 300``
                        # command failed every later call and ``score``.
                        #
                        # WHY HERE, and with no probe of its own. This is the
                        # one layer that turns "the caller went away" into a
                        # cancellation; below it the RPC cannot be cancelled
                        # without poisoning, so no probe there could save the
                        # session. Letting the bounded RPC settle (its own
                        # deadline, ``timeout_s + COMMAND_RPC_MARGIN_S``) makes
                        # the outcome KNOWN to the harness, and the existing
                        # liveness rule already runs inside it: a lost guest
                        # reply takes the adapter's one ``/platform`` probe --
                        # live guest, an unknown-outcome answer carrying
                        # ``UNKNOWN_OUTCOME_CAUTION`` and the session lives;
                        # dead guest, the error escapes and ``_mutating_call``
                        # poisons as before. Holding the mutation lane until it
                        # settles keeps later calls (and ``finish``) ordered
                        # behind it. This matches ``apply_actions``, whose
                        # cut caller was never forwarded as a cancellation.
                        # Only a cancellation of THIS handler (bridge teardown)
                        # still cancels the operation, via ``finally``.
                        caller_gone.set()
                        try:
                            writer.write(encode_response([], is_error=True))
                            await writer.drain()
                        except OSError:
                            # The caller's bounded ACK wait already gave up;
                            # the command must still settle, not be cancelled.
                            pass
                        await operation
                        return
                    reply = await operation
                finally:
                    disconnect.cancel()
                    if not operation.done():
                        operation.cancel()
                    await asyncio.gather(operation, disconnect, return_exceptions=True)
            else:
                reply = await self.call(request.get("arguments") or {})
            writer.write(encode_response(**reply))
            await writer.drain()
        except Exception as error:  # noqa: BLE001 - every frame gets an answer
            # The server validates the reply before the model sees it; a broken
            # frame is answered with an error result rather than killing the
            # bridge -- the next call must still find a live endpoint. Broad on
            # purpose: the caller is a child process waiting on a line, and a
            # driver-side bug must surface as a tool result it can act on, not
            # as a hung socket.
            try:
                writer.write(
                    encode_response(
                        [
                            TextContent(
                                text=(
                                    "action bridge error: the episode driver could not "
                                    f"answer this call ({type(error).__name__})"
                                )
                            )
                        ],
                        is_error=True,
                    )
                )
                await writer.drain()
            except (OSError, ValueError):
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    def _consume_output_epoch(self, kind: str) -> None:
        """Consume ONE external output epoch at ADMISSION (blueprint §3).

        WHY AT ADMISSION, NOT ON SUCCESS. The official clock charges one
        ``agent.predict`` OUTPUT GROUP per epoch: the epoch is spent the moment
        a decision is admitted, whether the group ends in executed actions, a
        finish proposal, an ask exchange or a committed read-back loss.
        Advancing ``_steps`` only on the post-success path left finish
        proposals, challenge re-asks, ask exchanges and lost read-backs
        uncharged -- the QA bridge matrix measured finish=0 and readback=0 --
        so ``max_steps`` bounded the wrong quantity. Refusals BEFORE admission
        (schema, stale binding, second batch) charge compute/wall only: they
        never reached a decision. The record row keeps the epoch and its
        reason durable in the SAME RecordSink ledger -- not a second counter.
        """

        self._steps += 1
        if self.record is not None:
            # ``epoch_kind``, deliberately NOT ``kind``: a RecordSink row
            # merges payload keys into its own JSON object, and a payload
            # ``kind`` would overwrite the row's kind (measured on the offline
            # rig: epoch rows arrived in events.jsonl renamed to the epoch
            # kind, invisible to every counter -- the merge collision class).
            self.record("output_epoch", {"epoch_kind": kind, "steps": self._steps})

    async def call(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """One model call, decided exactly as the loop-driven tool decides it."""

        async with self._lock:
            call_id = f"step-{self._steps}-{uuid.uuid4().hex[:6]}"
            # THE ATTEMPTED CLOCK'S GATE (audit §48): reserve the group BEFORE
            # validation -- so a refused Nth group is still spent -- and
            # refuse group N+1 HERE, before any of its work happens. The
            # admitted check further down stays as the fail-closed fallback;
            # ``steps`` and the public outcome fields are unchanged.
            if self._reserve_output_group() is None:
                blocked_token = self._token
                if blocked_token is not None:
                    blocked_token.mark_terminal()
                self.end_requested = self.end_requested or "max-steps"
                if self.record is not None:
                    self.record(
                        "budget",
                        {
                            "steps": self._steps,
                            "attempted_groups": self._attempted_groups,
                        },
                    )
                return {
                    "content": [TextContent(text=BUDGET_ACK)],
                    "is_error": False,
                    "details": {"terminal": "max-steps"},
                }
            self._pending_ask_delivery = []
            self._pending_ask_receipt = None
            token = self._token
            pending = token.pending if token is not None else None
            if token is None or pending is None or token.terminal:
                self._mark_group_kind("refused:no-pending")
                refusal = _no_pending_refusal(call_id)
                return {
                    "content": refusal.content,
                    "is_error": True,
                    "details": refusal.details,
                }
            from pydantic import ValidationError

            from local_operator.evaluation.runner.provider_client import (
                classify_admission_error,
                classify_validation_error,
                validation_diagnostic,
            )

            try:
                batch, tolerated_fields = _build_batch(arguments, pending)
            except ValidationError as error:
                self._mark_group_kind(f"refused:{classify_validation_error(error)}")
                refusal = _refusal(
                    call_id,
                    validation_diagnostic(error),
                    class_key=classify_validation_error(error),
                    observation=pending,
                    surface=self.surface,
                )
                return {
                    "content": refusal.content,
                    "is_error": True,
                    "details": refusal.details,
                }
            try:
                batch.validate_for(pending)
                self.surface.validate_batch(batch)
            except ValueError as error:
                self._mark_group_kind(f"refused:{classify_admission_error(error)}")
                refusal = _refusal(
                    call_id,
                    f"action batch does not match this observation: {error}",
                    class_key=classify_admission_error(error),
                    observation=pending,
                    surface=self.surface,
                )
                return {
                    "content": refusal.content,
                    "is_error": True,
                    "details": refusal.details,
                }

            if self._steps >= self.max_steps:
                # The runner's own ordering: the budget is checked BEFORE the
                # model's next decision, so batch N+1 never runs. The episode
                # is still scored on the state it reached.
                token.mark_terminal()
                self.end_requested = self.end_requested or "max-steps"
                if self.record is not None:
                    self.record("budget", {"steps": self._steps})
                return {
                    "content": [TextContent(text=BUDGET_ACK)],
                    "is_error": False,
                    "details": {"terminal": "max-steps"},
                }

            terminal = _terminal_kind(batch)
            if terminal == "finish":
                claim = finish_claim(batch)
                # The completion verifier runs FIRST, on a ``done`` claim only
                # (``_maybe_verify``): a FAIL/INCONCLUSIVE becomes this call's
                # challenge, a PASS falls through to the accept path below with
                # the self-check challenge suppressed -- an independent read of
                # the deliverable already agreed, so re-asking the worker adds
                # nothing. ``None`` (off, rounds spent, skipped) is today's path.
                check = await self._maybe_verify(claim, pending)
                if check is not None and verdict_disposition(check.status) == "challenged":
                    return self._verifier_challenge(claim, pending, check)
                # The rule is the runner's (``runner.completion.challenge_kind``);
                # only the counters are this bridge's.
                kind = challenge_kind(
                    claim,
                    executed_steps=self._executed,
                    completion_open=(
                        self.completion_gate and self._completion_fired < self.completion_challenges
                    ),
                    premature_open=(
                        self.premature_terminal_gate
                        and self._premature_fired < PREMATURE_TERMINAL_CHALLENGES
                    ),
                )
                if check is not None:
                    kind = None
                if kind == "premature-terminal" and not self._challenge_epoch_pair_fits():
                    # A challenge the budget cannot see through is worse than no
                    # challenge: it would spend the last epoch and lose the very
                    # declaration the gate exists to protect (see
                    # ``_challenge_epoch_pair_fits``). Accept the claim and say
                    # so in the ledger -- a silently skipped gate reads exactly
                    # like one that never fired.
                    if self.record is not None:
                        self.record(
                            "premature_gate_skipped",
                            {
                                "reason": "step-budget",
                                "steps": self._steps,
                                "max_steps": self.max_steps,
                            },
                        )
                    kind = None
                if kind is not None:
                    # The runner's completion gate (``runner/completion.py``),
                    # enforced on this channel: the FIRST ``done`` claim is
                    # refused once and re-asked, and every later finish -- the
                    # same declaration or a corrected one -- is accepted, so the
                    # gate can never drive an episode into a challenge loop.
                    # NOTHING MOVES: the token stays armed and unspent and no
                    # ``action_batch`` is written -- but the claim ITSELF is an
                    # admitted output decision and consumes one external output
                    # epoch (blueprint §3), exactly as the runner's challenge
                    # does at the official clock. A ``failed``/``infeasible``
                    # claim IS challenged once when NO action has executed yet
                    # (the premature rule); one made after an action is not,
                    # because there is no reasoning turn to re-open -- the
                    # model already reported what the environment showed it.
                    # A claim is only ever challenged if the shared text can
                    # name the task back, which is why the instruction rides
                    # on the bridge.
                    # The proposal is ADMITTED here: one epoch, consumed
                    # before the challenge is built and recorded (blueprint §3).
                    self._consume_output_epoch("finish-challenged")
                    self._mark_group_kind("finish-challenged")
                    if kind == "premature-terminal":
                        self._premature_fired += 1
                    else:
                        self._completion_fired += 1
                    challenge = build_completion_challenge(
                        claim=claim,
                        instruction=self.instruction,
                        observation=pending,
                        reply_guidance=self.reply_guidance,
                    )
                    if self.record is not None:
                        row: dict[str, Any] = {
                            "status": claim.status,
                            "reason": claim.reason,
                            "challenge": challenge,
                            "observation_id": pending.observation_id,
                        }
                        # The ``done`` row keeps its historical shape (no
                        # trigger key); the premature rule is discriminated by
                        # ``trigger``, as the retired prose challenge's
                        # ``terminal-message`` rows in older records are.
                        if kind == "premature-terminal":
                            row["trigger"] = "premature-terminal"
                        self.record("completion_challenged", row)
                    # Evidence first, re-prompt second (the runner's ordering):
                    # on this channel the challenge IS the re-prompt, and the
                    # state it names rides WITH it -- the same rendered blocks
                    # the model already has for this observation, never a
                    # re-render.
                    return {
                        "content": [
                            TextContent(text=challenge),
                            *_with_screen_capture_claims(
                                self._shown_blocks(pending), pending.observation_id
                            ),
                        ],
                        "is_error": False,
                        "details": {"terminal": "completion-challenged"},
                    }
                # Mirrors the runner: a finish batch is recorded and ends the
                # episode; it is never sent to the adapter (no action in it
                # mutates the environment). A valid finish PROPOSAL is an
                # admitted output decision and consumes ONE external output
                # epoch (blueprint §3) -- the challenged first claim consumed
                # its own above, so the official clock charges each proposal
                # exactly once. The record carries the CLAIM -- its
                # status and reason -- because that is what the challenge (and
                # any reader grading a finish) reasons about; an action count
                # alone cannot answer "what did it claim".
                self._consume_output_epoch("finish")
                self._mark_group_kind("finish")
                token.mark_terminal()
                self.end_requested = "finish"
                if self.record is not None:
                    self.record(
                        "finish",
                        {
                            "status": claim.status,
                            "reason": claim.reason,
                            "actions": len(batch.actions),
                            "completion_challenged": self._completion_fired > 0,
                            # Present only when a verifier passed this claim,
                            # so an arm without one writes today's row.
                            **({"verified": check.status} if check is not None else {}),
                            # The verdict binds: requirements a challenge named
                            # UNMET and no later check passed, whatever the
                            # worker's status says, plus why this claim got no
                            # verdict. A PASS clears the list in ``_maybe_verify``.
                            **(
                                {
                                    "unverified_unmet": list(self._verifier_unmet),
                                    "unverified_reason": self._verifier_not_run,
                                }
                                if self._verifier_unmet
                                and (check is None or check.status != "PASS")
                                else {}
                            ),
                        },
                    )
                return {
                    "content": [TextContent(text=FINISH_ACK)],
                    "is_error": False,
                    "details": {"terminal": "finish"},
                }
            if terminal == "ask_user":
                if self.ask is None:
                    return {
                        "content": [
                            TextContent(
                                text=(
                                    "This episode cannot answer host-owned ask_user "
                                    "actions; continue without asking."
                                )
                            )
                        ],
                        "is_error": True,
                        "details": {"rejection_class": "ask_user-unsupported"},
                    }
                self._consume_output_epoch("ask_user")
                self._mark_group_kind("ask_user")
                delivery = await self.ask(batch)
                # The exchange's THIRD consumer: the answer text AND the
                # canonical receipt ride the native result's CONTENT (staged
                # here; attached to whichever path answers this call). The
                # ask-sentinel defect was this value being dropped on the
                # floor while the refresh execute below still ran -- and the
                # MCP forwarding layer only carries CONTENT to the next root
                # request, so a receipt kept solely in ``details`` would be
                # dropped again at that boundary (R4, review round 1).
                receipt, answer_text = _split_ask_delivery(delivery)
                self._pending_ask_delivery = [
                    TextContent(text=_ask_delivery_sentence(answer_text, receipt))
                ]
                self._pending_ask_receipt = {
                    "answered": answer_text is not None,
                    "answer": answer_text,
                    "receipt": receipt,
                }
                if self.record is not None and receipt is not None:
                    self.record("ask_exchange", {"receipt": receipt})
            else:
                # The batch is ADMITTED here: ONE external output epoch,
                # consumed BEFORE the guest-execution await. The old increment
                # on the post-success path made finish proposals, ask
                # exchanges and committed read-back losses invisible to the
                # official clock (all measured zero-epoch by the QA bridge
                # matrix); refusals ABOVE this point still charge compute
                # only, and resum/re-bind below never charges a second one.
                self._consume_output_epoch("batch")
                self._mark_group_kind("batch")

            observation = token.consume_pending()
            if observation is None:  # pragma: no cover - the lock makes this unreachable
                refusal = _no_pending_refusal(call_id)
                return {
                    "content": refusal.content,
                    "is_error": True,
                    "details": refusal.details,
                }
            # Counted at DISPATCH, not on success: a batch whose read-back was
            # lost (committed, or an ambiguous delivery) still acted on the
            # environment, and the premature-terminal gate must err toward NOT
            # challenging. A declared not-applied batch is counted too -- the
            # model has acted and been answered, which is all the gate asks.
            self._executed += 1
            try:
                result = await self.execute(batch)
            except Exception as error:  # noqa: BLE001 - _after_failed_execute owns it
                self._mark_group_kind("read-back")
                # The token was consumed above, so a raise from here used to
                # leave the bridge permanently unable to bind any later batch
                # -- including a finish -- and the episode spun to an
                # ``agent_stop``. The re-bind (or the legible end) is below.
                return await self._after_failed_execute(error=error)
            # NOTE: the epoch was consumed at ADMISSION (above); the old
            # post-success increment that lived here is what made the
            # non-execute output forms uncharged. Do not reintroduce it.
            self._consecutive_not_applied = 0
            token.record_in_flight(result.observation)
            if self.record is not None:
                self.record("batch", {"batch": batch, "result": result})
            verdict = self._evaluate_progress(observation, batch, result.observation)
            rendered = self.render(result.observation)
            # ``_last_shown`` holds the render WITHOUT the correction below:
            # ``_shown_blocks`` re-attaches exactly this list to a later
            # completion challenge, and a challenge must carry the screen
            # state alone -- the note is a correction of an EARLIER reply, and
            # re-attached to an unrelated claim it reads as guidance for the
            # claim instead. It is delivered once, on the call's own result.
            self._last_shown = (result.observation.observation_id, rendered, self.step_position())
            note = tolerated_fields_note(tolerated_fields)
            if note is not None:
                # The correction for a sibling field this call carried and the
                # tolerance dropped rides the call's OWN result, ahead of the
                # observation: the definition of a silent drop is that the
                # model is never told, and this result is the next thing it
                # reads (the same note the loop-driven channel renders into
                # the next observation's message).
                rendered = [TextContent(text=note), *rendered]
            self._last_observation = result.observation
            details: dict[str, Any] = {"receipt": result.receipt.model_dump(mode="json")}
            if self._pending_ask_receipt is not None:
                details["ask"] = self._pending_ask_receipt
            if verdict is not None:
                # The runner's truncation, on this channel: the step that just
                # ran is the last one, its result (the screen it produced) is
                # still delivered, and the episode is scored on the state it
                # reached. The token goes terminal so any later call is refused
                # before execute, and ``end_requested`` carries the guard's
                # stable code -- the driver maps it to ``truncated`` and asks
                # the session for the same graceful stop it uses at the budget.
                self._apply_progress_stop(token, verdict)
                rendered = [
                    *rendered,
                    TextContent(text=PROGRESS_STOP_ACK.format(verdict.detail)),
                ]
                details["terminal"] = PROGRESS_GUARD_TERMINAL
            return {
                "content": [
                    *self._pending_ask_delivery,
                    *_with_screen_capture_claims(rendered, result.observation.observation_id),
                ],
                "is_error": False,
                "details": details,
            }

    def _evaluate_progress(
        self, decided_on: Observation, batch: ActionBatch, produced: Observation
    ) -> GuardVerdict | None:
        """The first ``truncate`` verdict over the post-step window, if any.

        The snapshot is the runner's (``EpisodeRunner._evaluate_guards``): the
        executed turns, newest last, then the observation this step produced as
        an undecided turn, so a frame-comparison guard sees the screen the last
        action left behind. ``steps_taken`` is the bridge's admitted count; the
        cost/cycle fields are zero because no guard this bridge admits reads
        them (enforced in ``__post_init__``).
        """

        if self.progress_guards is None or self.progress_budget is None:
            return None
        if self._steps >= self.max_steps:
            # THE BUDGET WINS THE BOUNDARY, as it does on the runner. The
            # runner folds ``steps_taken >= max_steps`` into ``truncated``
            # BEFORE it evaluates any guard, so a window that completes on the
            # episode's final allowed step is a ``max-steps`` truncation there.
            # The bridge charges the epoch at admission and evaluates the
            # window after it, so without this check the same step would report
            # the guard's code -- two readers deriving two terminal reasons for
            # one stop, and the design asks readers to tell the two apart by
            # ``terminal_reason`` alone. The parity is PER-COUNTER, not numeric
            # identity: the bridge counts admitted output epochs while the runner
            # counts executed batches, so neither counter should be "aligned" to
            # the other. No verdict here: the next call hits the
            # budget admission below, and the driver names ``max-steps``.
            return None
        self._progress_turns.append(EpisodeTurn(observation=decided_on, batch=batch))
        del self._progress_turns[:-RECENT_TURNS_WINDOW]
        snapshot = GuardInput(
            steps_taken=self._steps,
            max_steps=self.max_steps,
            model_cycles=0,
            provider_cost_micros=0,
            elapsed_ms=0,
            recent_turns=(*self._progress_turns, EpisodeTurn(observation=produced)),
            budget=self.progress_budget,
        )
        for guard in self.progress_guards:
            verdict = guard.evaluate(snapshot)
            if verdict.kind == "truncate":
                return verdict
        return None

    async def _after_failed_execute(self, *, error: Exception) -> dict[str, Any]:
        """One bounded re-bind after an execute failure, or a legible end.

        THE WEDGE THIS CLOSES (F1, arm 1796). ``call`` consumes the token
        BEFORE the batch runs, so a batch can never bind to a screen nobody was
        shown; until this method existed, a raise from ``execute`` left the
        token consumed with nothing in flight. From then on every call -- the
        next batch AND a ``finish`` -- was refused with "no action batch was
        run: this call found no observation to bind to", and the episode could
        only spin until the model gave up (``agent_stop``, reading as
        capability). Measured cost: one action-phase RPC error destroyed 2 of
        10 episodes (tasks 001 and 013), both sealed zero.

        WHY RECOVERY, NOT MORE RETRIES. Raising the read-back retry count is a
        comparability-affecting policy change (INFRA.md; it changes what the
        arm measures). The defect here is STATE: the binding is destroyed by a
        failure the ADAPTER declared committed, and the episode stays dead even
        when the environment is healthy again. So this method attempts exactly
        ONE re-bind through the driver's ``recover`` seam (a read-only fetch of
        the environment's current observation).

        WHICH FAILURES QUALIFY. Four, and the last arrives as the SESSION's
        verdict rather than as an error class:

        * the adapter declared the batch committed and only the read-back was
          lost (``_observation_phase_failure``);
        * the worker refused before any adapter code ran
          (``_refused_before_dispatch`` -- ``invalid_state``, the task_077
          wedge): a refusal applied NOTHING, so a read-only re-read is safe;
        * the adapter declared that NO part of the batch was applied
          (``_not_applied_failure`` -- ``ActionNotAppliedError``, the OSWorld
          main16 wedges): the model is told the batch did not run and may be
          re-issued, bounded by ``NOT_APPLIED_REBIND_LIMIT`` consecutive
          re-binds with no successful batch between them;
        * ``AmbiguousRebindCleared``: a ``delivery=ambiguous`` execute failure
          that the session's bounded probe of the environment's control server
          CLEARED -- the batch dropped mid-delivery, its effect is UNKNOWN, and
          the model is told so rather than being told it ran. The bridge reads
          the session's verdict, never the error class, on purpose: a probe
          that failed, or a budget that ran out, arrives as the untouched
          original error below and ends the episode exactly as it did before
          the probe existed.

        For any OTHER failure the batch's state is ambiguous, the supervisor has
        poisoned the session, and re-reading is not safe; the episode ends
        legibly instead.

        This is the ONLY consumer of ``_rebindable_failure``; the read-back
        retry loops keep the committed-only predicate because their recovery is
        ``resume_observation`` ("the batch committed, skip the re-apply"), which
        a refusal must not trigger.

        THE BOUND AND ITS COST. One ``recover`` call per failed batch, and none
        at all on the healthy path; the call itself is bounded by the caller's
        own step timeout plus the RPC layer's 1 s cancel grace (one RPC,
        181 s worst case in the campaign config: the 180 s budget + the 1 s
        grace). A cleared ambiguous delivery adds the session's probe FIRST
        (``AMBIGUOUS_PROBE_TIMEOUT_S`` + the same 1 s grace) and is bounded at
        the episode level by ``AMBIGUOUS_REBIND_BUDGET``.
        When it cannot yield an observation the episode ends HERE, terminally
        (:meth:`_end_wedged`). ``finish`` stays refused for a wedged bridge on
        purpose: no screen exists to bind it to, and the driver stops the turn
        instead of leaving the model to discover that by refusing it.
        """

        # The session's ambiguous-delivery clearance: a wrapper carrying the
        # original wire error, raised only after the probe answered. Unwrapped
        # FIRST so every sentence, record and test below still names the real
        # failure; the clearance is the bridge's licence to attempt the
        # read-only re-bind, and its absence is what keeps a failed probe's
        # ending byte-identical to the pre-probe build.
        cleared_error: AmbiguousRebindCleared | None = (
            error if isinstance(error, AmbiguousRebindCleared) else None
        )
        original: Exception = cleared_error.original if cleared_error is not None else error
        recover = self.recover
        # ``committed`` keeps its STRICT meaning for the wedge sentence ("the
        # adapter declared the batch committed"); the RE-BIND gate is wider --
        # it also admits a pre-dispatch refusal (``invalid_state``), which is
        # provably non-committed but still safe to re-read, and the session's
        # ambiguous-delivery clearance. See ``_refused_before_dispatch`` for
        # the accuracy loss the refusal closes.
        committed = _observation_phase_failure(original)
        not_applied = cleared_error is None and _not_applied_failure(original)
        if not_applied:
            # The consecutive bound (``NOT_APPLIED_REBIND_LIMIT``): a guest that
            # keeps refusing input must not spend the step budget on refusals.
            # Counted BEFORE the re-read so the cap costs no ``observe``; the
            # session itself is still usable (the supervisor did not poison),
            # so scoring the state reached still works after this ending.
            self._consecutive_not_applied += 1
            if self._consecutive_not_applied > NOT_APPLIED_REBIND_LIMIT:
                return self._end_wedged(
                    error=original,
                    committed=False,
                    recovery_attempted=False,
                    recover_error=None,
                    not_applied=True,
                    not_applied_limit=NOT_APPLIED_REBIND_LIMIT,
                )
        recovery_attempted = recover is not None and (
            cleared_error is not None or _rebindable_failure(original)
        )
        recovered: Observation | None = None
        recover_error: Exception | None = None
        if recovery_attempted and recover is not None:
            try:
                recovered = await recover(fresh=True) if not_applied else await recover()
            except Exception as failure:  # noqa: BLE001 - the wedge sentence names it
                recover_error = failure
        if recovered is not None:
            if cleared_error is not None:
                return self._deliver_ambiguous_recovery(
                    error=original,
                    recovered=recovered,
                    attempt=cleared_error.attempt,
                    attempts=cleared_error.attempts,
                )
            if not_applied:
                return self._deliver_not_applied_recovery(error=original, recovered=recovered)
            return self._deliver_recovery(error=original, recovered=recovered)
        return self._end_wedged(
            error=original,
            committed=committed,
            recovery_attempted=recovery_attempted,
            recover_error=recover_error,
            not_applied=not_applied,
        )

    def _deliver_not_applied_recovery(
        self, *, error: Exception, recovered: Observation
    ) -> dict[str, Any]:
        """Re-arm the token after a DECLARED not-applied batch, and answer.

        The re-arm discipline is ``_deliver_recovery``'s (held in flight,
        armed by ``fold`` at the turn end, so one-batch-per-turn holds). Only
        the claim differs, and it is the STRONGEST of the three recovery
        sentences: the adapter proved nothing was applied, so the model is told
        the batch did not run and may be re-issued (``RECOVERY_AFTER_NOT_APPLIED``).

        The live capture has a new content-derived observation ID and next
        sequence, even if the pixels did not move. The shared renderer's
        read-only variant states identical pixels neutrally rather than
        attributing them to an action that never ran.

        Its own record kind, ``not_applied_rebind``, keeps these apart from the
        committed-class ``recovered`` rows in a bundle, with the running
        consecutive count and its bound.
        """

        token = self._token
        if token is not None:
            token.record_in_flight(recovered)
        # A re-bind breaks the chain the progress guards read (each turn's
        # batch produced the NEXT turn's observation): the failed batch's own
        # screen was lost. Start the window over rather than compare across
        # the gap -- the conservative direction, never a stop on a guess.
        self._progress_turns.clear()
        shown_before = self._last_observation
        content: list[Any] = [
            *self._pending_ask_delivery,
            TextContent(text=RECOVERY_AFTER_NOT_APPLIED),
        ]
        if shown_before is None or shown_before.observation_id != recovered.observation_id:
            rendered = (self.render_read_only or self.render)(recovered)
            self._last_shown = (recovered.observation_id, rendered, self.step_position())
            self._last_observation = recovered
            content = [
                *content,
                *_with_screen_capture_claims(rendered, recovered.observation_id),
            ]
        if self.record is not None:
            self.record(
                "not_applied_rebind",
                {
                    "steps": self._steps,
                    # Charged at admission like every attempted batch; the
                    # environment refused it, the model still produced it.
                    "attempted_epoch": True,
                    "consecutive": self._consecutive_not_applied,
                    "limit": NOT_APPLIED_REBIND_LIMIT,
                    "transport_error": _bounded_cause(error, limit=500),
                    "observation_id": recovered.observation_id,
                    # This is a new observation binding with no execution
                    # receipt; retain the full transition for offline audit.
                    "observation": recovered,
                },
            )
        details: dict[str, Any] = {
            "recovered": True,
            "not_applied": True,
            "observation_id": recovered.observation_id,
        }
        if self._pending_ask_receipt is not None:
            details["ask"] = self._pending_ask_receipt
        return {
            "content": content,
            "is_error": True,
            "details": details,
        }

    def _deliver_recovery(self, *, error: Exception, recovered: Observation) -> dict[str, Any]:
        """Re-arm the token with the re-bound observation and answer the call.

        Held IN FLIGHT, never armed directly: ``fold`` at the turn end arms
        it, so the one-batch-per-turn invariant survives the recovery -- a
        second call in the same turn still finds nothing pending and is
        refused, exactly as after a normal batch.

        THE SCREEN IS ALREADY IN THE TRANSCRIPT when the adapter's current
        observation IS the one the model last saw (the wedge case: the batch
        committed but its read-back was the thing that was lost). It is NOT
        re-rendered then, because the renderer dedups a byte-identical repeat
        into its "your last action changed nothing visible" note -- a claim
        this path cannot make, since the lost read is exactly the one that
        would have shown whether anything changed. The recovery sentence says
        what happened instead and tells the model to re-read before acting.
        """

        token = self._token
        if token is not None:
            token.record_in_flight(recovered)
        # A re-bind breaks the chain the progress guards read (each turn's
        # batch produced the NEXT turn's observation): the failed batch's own
        # screen was lost. Start the window over rather than compare across
        # the gap -- the conservative direction, never a stop on a guess.
        self._progress_turns.clear()
        shown_before = self._last_observation
        content: list[Any] = [
            *self._pending_ask_delivery,
            TextContent(text=RECOVERY_AFTER_READBACK_LOSS),
        ]
        if shown_before is None or shown_before.observation_id != recovered.observation_id:
            rendered = self.render(recovered)
            self._last_shown = (recovered.observation_id, rendered, self.step_position())
            self._last_observation = recovered
            content = [
                *content,
                *_with_screen_capture_claims(rendered, recovered.observation_id),
            ]
        if self.record is not None:
            self.record(
                "recovered",
                {
                    "steps": self._steps,
                    "attempted_epoch": True,
                    "transport_error": _bounded_cause(error, limit=500),
                    "observation_id": recovered.observation_id,
                },
            )
        details: dict[str, Any] = {
            "recovered": True,
            "observation_id": recovered.observation_id,
        }
        if self._pending_ask_receipt is not None:
            details["ask"] = self._pending_ask_receipt
        return {
            "content": content,
            "is_error": True,
            "details": details,
        }

    def _deliver_ambiguous_recovery(
        self,
        *,
        error: Exception,
        recovered: Observation,
        attempt: int,
        attempts: int,
    ) -> dict[str, Any]:
        """Re-arm the token after a PROBED ambiguous delivery, and answer.

        The claim is the WEAKER one (see ``RECOVERY_AFTER_AMBIGUOUS_DELIVERY``):
        the batch may or may not have applied, and the sentence says so -- it is
        the one part of this path that must not be a copy of the committed
        sibling's, because "your last batch ran" would be an overstatement the
        probe cannot support (it proved the control server answers; it cannot
        prove what the dropped request did).

        The screen-follows-the-sentence rule is ``_deliver_recovery``'s, for
        its reason: when the recovered observation IS the one the model last
        saw it is NOT re-rendered, because the renderer's byte-identical dedup
        speaks a claim ("your last action changed nothing visible") this path
        cannot make -- whether the batch applied-and-changed-nothing or never
        applied is exactly what is unknown.

        The journal event carries the retry count and the cause
        (``attempt``/``attempts``, the shape ``observation_retry`` records), so
        a bundle shows the ambiguity and its recovery rather than a
        suspiciously clean run.
        """

        token = self._token
        if token is not None:
            token.record_in_flight(recovered)
        # A re-bind breaks the chain the progress guards read (each turn's
        # batch produced the NEXT turn's observation): the failed batch's own
        # screen was lost. Start the window over rather than compare across
        # the gap -- the conservative direction, never a stop on a guess.
        self._progress_turns.clear()
        shown_before = self._last_observation
        content: list[Any] = [
            *self._pending_ask_delivery,
            TextContent(text=RECOVERY_AFTER_AMBIGUOUS_DELIVERY),
        ]
        if shown_before is None or shown_before.observation_id != recovered.observation_id:
            rendered = self.render(recovered)
            self._last_shown = (recovered.observation_id, rendered, self.step_position())
            self._last_observation = recovered
            content = [
                *content,
                *_with_screen_capture_claims(rendered, recovered.observation_id),
            ]
        if self.record is not None:
            self.record(
                "ambiguous_rebind",
                {
                    "steps": self._steps,
                    # The failed delivery's epoch was consumed at admission;
                    # the batch was ATTEMPTED, whatever the guest did with it.
                    "attempted_epoch": True,
                    "attempt": attempt,
                    "attempts": attempts,
                    "transport_error": _bounded_cause(error, limit=500),
                    "observation_id": recovered.observation_id,
                },
            )
        details: dict[str, Any] = {
            "recovered": True,
            "ambiguous_rebind": True,
            "observation_id": recovered.observation_id,
        }
        if self._pending_ask_receipt is not None:
            details["ask"] = self._pending_ask_receipt
        return {
            "content": content,
            "is_error": True,
            "details": details,
        }

    def _end_wedged(
        self,
        *,
        error: Exception,
        committed: bool,
        recovery_attempted: bool,
        recover_error: Exception | None,
        not_applied: bool = False,
        not_applied_limit: int | None = None,
    ) -> dict[str, Any]:
        """End the episode: the observation binding cannot be re-established.

        Terminal AND legible. The token is closed so no later call can bind,
        and the terminal reason plus its diagnostic name the transport failure
        -- the driver maps both into an outcome of ``failed`` /
        ``bridge-wedged`` instead of the ``agent_stop`` that used to read as
        the model giving up. The turn itself is stopped by the driver, which
        watches this state from its event sink (``request_graceful_cancel``
        keeps the failed call's result paired in the transcript).
        """

        token = self._token
        if token is not None:
            token.mark_terminal()
        sentence = _bridge_wedge_sentence(
            error,
            committed=committed,
            recovery_attempted=recovery_attempted,
            recover_error=recover_error,
            not_applied=not_applied,
            not_applied_limit=not_applied_limit,
        )
        self.end_requested = BRIDGE_WEDGED_TERMINAL
        self.end_diagnostic = sentence
        if self.record is not None:
            self.record(
                "bridge_wedged",
                {
                    "steps": self._steps,
                    # ``attempted_epoch``: the failed execute's epoch was
                    # consumed at admission and stays counted under the
                    # declared attempted-output convention -- this receipt is
                    # what keeps it apart from the upstream-crash comparison,
                    # where no completed episode exists at all (blueprint §3).
                    # No score below pretends the reach happened.
                    "attempted_epoch": True,
                    "transport_error": _bounded_cause(error, limit=500),
                    "recovery_attempted": recovery_attempted,
                    "recover_error": (
                        _bounded_cause(recover_error, limit=500)
                        if recover_error is not None
                        else None
                    ),
                },
            )
        details: dict[str, Any] = {"terminal": BRIDGE_WEDGED_TERMINAL}
        if self._pending_ask_receipt is not None:
            details["ask"] = self._pending_ask_receipt
        return {
            "content": [*self._pending_ask_delivery, TextContent(text=sentence)],
            "is_error": True,
            "details": details,
        }


# ---------------------------------------------------------------------------
# Opening the episode's session
# ---------------------------------------------------------------------------


#: The tool surface an episode session runs. THE BENCHMARK CALLER'S POLICY,
#: stated once here so nothing reconstructs it by memory: the ordinary local
#: working set a task needs (``read``/``write``/``edit``/``glob``/``grep``/
#: ``bash``), delegation and tracking (``task``/``hub``/``todo`` — plus
#: ``jobs``/``wait``, because child work is a BACKGROUND job: a parent that
#: cannot wait cannot collect its children), the packaged-agent and
#: isolated-team surfaces (``agent``/``team``; guides and skills ride the
#: knowledge block, not tools), plus the ONE session-scoped action tool the
#: episode exports. Everything else in the shipped inventory is a CONTROLLER
#: capability reachable in-process — ``secret``, ``list_variables``/
#: ``read_variable``, ``setting``, ``network``, ``send``/``sessions``,
#: ``monitor``/``wake``, ``code_requests``, ``eval``, ``web_*``/``browser``,
#: ``project``/``team_delete`` — and a filesystem boundary does not sandbox
#: an in-process API, so they are named out here rather than hoped about.
#: The enforcement is the EXISTING inventory mechanism (``SessionSpec.tools``
#: + ``ApprovalPolicy.declared`` -> ``Session.set_tool_inventory``); this
#: tuple is only WHICH names, and ``validate_episode_session_spec`` pins
#: membership.
EPISODE_TOOL_SURFACE: tuple[str, ...] = (
    "read",
    "write",
    "edit",
    "glob",
    "grep",
    "bash",
    "task",
    "hub",
    "todo",
    "jobs",
    "wait",
    "agent",
    "team",
    create_mcp_tool_name(SERVER_NAME, ACTION_TOOL_NAME),
)


def validate_episode_session_spec(
    *,
    spec: SessionSpec,
    command: bool = False,
) -> SessionSpec:
    """The session spec an episode runs under, from the run's own spec.

    THE CONTRACT (world-boundary slice): an episode session is refused unless
    it carries (a) an explicit ``world_root`` — the model's tools and
    discovery clipped to the world, with the store roots controller-side (see
    ``sdk._resolve_world_root``) — and (b) the pinned tool surface it
    declares, approved by that same declaration. The previous posture ("full
    tool surface, ``ApprovalPolicy.auto()``") handed an unattended model
    every controller-backed capability in the shipped inventory; it is
    refused here, at the arm's single seam, so no future caller can quietly
    run a different reach than the one that was measured.
    """

    if spec.world_root is None:
        raise SessionArmError(
            "an episode session requires an explicit world_root: without one the "
            "model's tools and discovery reach the controller's own tree"
        )
    if spec.tools is None:
        raise SessionArmError(
            "an episode session must DECLARE its tool surface (SessionSpec.tools); "
            "the undeclared shipped surface is a controller capability set, not a "
            "task surface"
        )
    declared = set(spec.tools)
    if declared != set(EPISODE_TOOL_SURFACE):
        missing = sorted(set(EPISODE_TOOL_SURFACE) - declared)
        extra = sorted(declared - set(EPISODE_TOOL_SURFACE))
        raise SessionArmError(
            "the episode tool surface is pinned; a different set is a different arm "
            f"(missing={missing}, extra={extra})"
        )
    if spec.approvals.mode != "declared" or set(spec.approvals.tools) != declared:
        raise SessionArmError(
            "the episode's approvals must be ApprovalPolicy.declared(EPISODE_TOOL_SURFACE): "
            "the declaration is the run's approval for exactly the tools it names"
        )
    # Validate the caller's controller-safe baseline FIRST. Only the completed
    # target handshake may widen it, and approval must name the same new tool;
    # listing an MCP tool alone does not put it into a pinned session inventory.
    if command:
        tools = (*EPISODE_TOOL_SURFACE, create_mcp_tool_name(SERVER_NAME, "run_command"))
        return replace(spec, tools=tools, approvals=ApprovalPolicy.declared(tools))
    return spec


@dataclass(frozen=True)
class _RecordedSpendStop:
    reason: str
    recorded_micros: int
    in_flight: int


class _RecordedSpendAdmission:
    """Admission on recorded USD micros, not an invoice or an in-flight reservation.

    A pending request does not count against the cap until a final arrives.
    Requests already admitted (including their internal retries/fallbacks)
    can take actual spend over the cap. Calls outside SessionStreamFn are not
    covered. A settled request with no usable receipt or stamped estimate
    is unknown, not free; later requests then fail closed.
    """

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self._recorded_micros = Fraction(0)
        self._cost_known = True
        self.pending: set[str] = set()
        self.stop: _RecordedSpendStop | None = None

    def admit(self, request_id: str) -> Callable[[], None]:
        if self.stop is not None:
            raise RequestAdmissionRefused(self.stop.reason)
        reason = None
        if not self._cost_known:
            reason = "cost-unreported"
        elif self._recorded_micros >= self.cap:
            reason = "budget-cap"
        if reason is not None:
            self.stop = _RecordedSpendStop(
                reason=reason,
                recorded_micros=round(self._recorded_micros),
                in_flight=len(self.pending),
            )
            raise RequestAdmissionRefused(reason)
        self.pending.add(request_id)

        def finish() -> None:
            # The recorder normally settles first. Do not leave a preparation
            # failure or a missing final pending (and therefore free) forever.
            if request_id in self.pending:
                self._cost_known = False
                self.pending.discard(request_id)

        return finish

    def settle(self, observation: RequestFinalObservation) -> None:
        from local_operator.model.costs import _recorded_cost

        request_id = observation.request_id
        if request_id not in self.pending:
            # Duplicate or a request begun before this policy was installed.
            return
        cost = _recorded_cost(observation.usage)
        if cost is None or not math.isfinite(cost):
            self._cost_known = False
        else:
            # Compare the recorded total, not per-request rounded micros. Use
            # the recorded USD value's decimal spelling so a sum at the cap
            # cannot drift below it through binary floating-point addition.
            self._recorded_micros += Fraction(str(cost)) * 1_000_000
        self.pending.discard(request_id)


@dataclass
class EpisodeSession:
    """An open episode session: its live tool inventory and exit handle."""

    session: Any
    roots: SessionRoots
    _context: Any = field(repr=False)
    _admission: _RecordedSpendAdmission | None = field(default=None, repr=False)
    _admission_uninstall: Callable[[], None] | None = field(default=None, repr=False)
    _unsubscribe: Callable[[], None] | None = field(default=None, repr=False)
    #: The request observer's unsubscribe. Detached in ``aclose`` AFTER the
    #: SDK context exits -- deliberately NOT with the event sink above:
    #: request-final records keep arriving through cancellation/shutdown (the
    #: whole point of subscribing for accounting), and an early detach would
    #: lose exactly the rows the caller's totals need.
    _request_unsubscribe: Callable[[], None] | None = field(default=None, repr=False)
    #: Deduplicated request-final rows (scalars and the detached usage dump
    #: only; no prompts, arguments or credentials) plus the usage OBJECTS
    #: behind them for the one canonical pricing projection. The observer
    #: callback only appends here; serialization and pricing happen once at
    #: close-out (the callback contract forbids doing that work on the model
    #: loop).
    request_rows: list[dict[str, Any]] = field(default_factory=list, repr=False)
    request_usages: list[Any] = field(default_factory=list, repr=False)
    #: Job ids of the harness completion verifier's children, added at
    #: ``verifier_started`` (``_arm_completion_verifier``): the ONLY selector
    #: for the cost row's ``verifier`` share. Empty when the verifier is off.
    verifier_job_ids: set[str] = field(default_factory=set, repr=False)
    #: Whether the harness completion verifier was ARMED for this episode
    #: (``_arm_completion_verifier`` ran). It is what lets the accounting
    #: snapshot tell "a verifier existed and made N requests (possibly 0)"
    #: from "this arm had no verifier": ``verifier_job_ids`` alone cannot,
    #: because it is empty in both until a round starts.
    verifier_armed: bool = False

    @property
    def tool_names(self) -> tuple[str, ...]:
        """The inventory LIVE, never a snapshot taken at open.

        The action server is an MCP server, and MCP discovery is asynchronous:
        its tools merge on settle, after ``open`` returns. A frozen field here
        read 28 names while the session's live inventory already held 29 with
        the action tool in it (measured), and the first request publishes its
        array from the LIVE inventory -- so anything that wants to know what
        the turn can actually call must read it at the moment it asks.
        """

        return session_tool_names(self.session)

    @property
    def confined(self) -> bool:
        """Whether the session's local tools actually run under a confinement.

        Read off the SESSION's installed root, never off an argument the arm
        was handed: confinement has two independent sources -- the session
        factory installs ``SessionSpec.world_root`` at construction
        (``session_factory``: ``session_kwargs["confinement_root"]``), and
        ``open_episode_session`` may install an explicit root afterwards. A
        valid episode always carries ``world_root``, so deriving this from the
        optional ``confinement_root`` argument alone understated a world-root-
        only session as unconfined (PR #2958 review, R1-1). ``getattr`` for the
        same reason ``open_episode_session`` types the session ``Any``: the
        root is a concrete ``Session`` member the protocol does not carry.
        TRUTHINESS, not ``is not None``, to match the enforcement:
        ``ToolConfinement.from_context`` treats a falsy root (``""``) as
        unconfined, and the note must never claim an isolation the tools do
        not enforce.
        """

        return bool(getattr(self.session, "_confinement_root", None))

    @property
    def admission_refusal(self) -> str | None:
        stop = self._admission.stop if self._admission is not None else None
        return stop.reason if stop is not None else None

    async def aclose(self) -> None:
        """Detach the sink, exit the SDK's open context, then the observer/policy.

        The ORDER is the point: the event sink detaches first (its delivery
        is the running turn's), the SDK context exit runs the canonical
        disposal, and only THEN is the request observer detached -- finals
        for cancellation/shutdown land during that close, and a subscription
        dropped earlier would miss them.
        """

        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        await self._context.__aexit__(None, None, None)
        if self._request_unsubscribe is not None:
            self._request_unsubscribe()
            self._request_unsubscribe = None
        if self._admission_uninstall is not None:
            self._admission_uninstall()
            self._admission_uninstall = None


async def open_episode_session(
    *,
    spec: SessionSpec,
    roots: SessionRoots,
    on_event: Callable[[AgentEvent], Any] | None = None,
    session_opener: Callable[..., Any] | None = None,
    confinement_root: Path | None = None,
    max_recorded_spend_micros: int | None = None,
) -> EpisodeSession:
    """Open the session an episode runs, subscribing the event sink first.

    The subscription is registered BEFORE the first prompt, because events are
    not replayed: a sink attached after the turn began would miss its open.
    The sink is the RECORD and the token's fold input. Design §6 sketches the
    same job as iteration over ``sdk.events``; subscribing instead keeps the
    fold on the engine's own dispatch order rather than one queue behind it,
    which is what the token's turn-boundary arming requires.

    ``confinement_root`` confines the session's local tools to the episode
    scratch (see ``Session.set_tool_confinement`` and
    ``local_operator.tools.confinement``). Installed BEFORE the sink and the
    first prompt, because the session rebuilds its tool context per turn: a
    tool call served in the first turn must already run against the confined
    context, and there is no later point that is as early.

    ``max_recorded_spend_micros=None`` leaves admission unmodified. A cap is
    installed only for this owning tree and stays active through SDK disposal.
    """

    admission = (
        None
        if max_recorded_spend_micros is None
        else _RecordedSpendAdmission(max_recorded_spend_micros)
    )
    opener = session_opener or sdk.open_session
    context = opener(spec, roots=roots, mode="own")
    # ``Any`` on purpose, the same idiom ``sdk._build_session`` uses for its
    # post-open attachment calls: the declared session type is
    # ``SessionProtocol``, and confinement is installed through a concrete
    # ``Session`` member the protocol deliberately does not carry (the one
    # caller that needs it is this arm, not a host surface).
    session: Any = await context.__aenter__()
    if confinement_root is not None:
        session.set_tool_confinement(confinement_root)
    unsubscribe = session.subscribe(on_event) if on_event is not None else None
    handle = EpisodeSession(
        session=session,
        roots=roots,
        _context=context,
        _unsubscribe=unsubscribe,
        _admission=admission,
    )
    # REQUEST OBSERVATION, attached immediately after open and BEFORE the
    # first prompt (records are not replayed): the episode's cost/actor
    # accounting must see every provider request of the ORIGINAL owning root
    # tree -- parent turns, compaction/naming helpers, delegated children and
    # grandchildren -- and must keep seeing them through cancellation and
    # shutdown, which is why the subscription outlives the event sink in
    # ``EpisodeSession.aclose``. The callback itself only deduplicates and
    # queues (contract: synchronous, no I/O, no pricing); serialization and
    # pricing happen once at close-out in ``_flush_request_observation``.
    try:
        _subscribe_request_observation(handle)
        if admission is not None:
            handle._admission_uninstall = session.install_request_admission(admission.admit)
    except BaseException:
        await handle.aclose()
        raise
    return handle


def _subscribe_request_observation(handle: EpisodeSession) -> None:
    """Attach the episode's request observer to the owning session tree.

    ``request_id`` is the ONE deduplication key (provider/model/cache keys are
    not unique per request; the protocol says so where it defines them). A
    record without an id is refused rather than queued -- an unkeyed row could
    never be proven distinct. The handler appends and returns: no awaiting, no
    serialization, no pricing on the model loop.
    """

    seen: set[str] = set()

    def _observe(observation: RequestFinalObservation) -> None:
        request_id = observation.request_id
        if not request_id or request_id in seen:
            return
        seen.add(request_id)
        if handle._admission is not None:
            handle._admission.settle(observation)
        handle.request_rows.append(
            {
                "request_id": request_id,
                "tree_id": observation.tree_id,
                "session_id": observation.session_id,
                "parent_session_id": observation.parent_session_id,
                "job_id": observation.job_id,
                "actor_role": observation.actor_role,
                "purpose": observation.purpose,
                "requested_provider": observation.requested_provider,
                "requested_model_id": observation.requested_model_id,
                "served_provider": observation.served_provider,
                "served_model_id": observation.served_model_id,
                "served_identity_source": observation.served_identity_source,
                "upstream_host": observation.upstream_host,
                "usage_coverage": observation.usage_coverage,
                "outcome": observation.outcome,
                "usage": (
                    observation.usage.model_dump(mode="json")
                    if observation.usage is not None
                    else None
                ),
            }
        )
        if observation.usage is not None:
            handle.request_usages.append(observation.usage)

    handle._request_unsubscribe = handle.session.subscribe_requests(_observe)


def session_tool_names(session: Any) -> tuple[str, ...]:
    """The session's live tool inventory, by name.

    ``_tools`` first (the live inventory every built session carries),
    ``tools`` second (a host that exposes one), empty last -- the same
    getattr-probe ``session_factory`` itself uses, kept identical so the two
    can never disagree about which list is "the" surface.
    """

    live = getattr(session, "_tools", None) or getattr(session, "tools", None) or ()
    return tuple(tool.name for tool in live)


# ---------------------------------------------------------------------------
# One whole episode, driven as a session
# ---------------------------------------------------------------------------


def _record_diagnostic(error: BaseException) -> str:
    """The sentence a record-level failure leaves behind, classified not repr'd.

    A sink failure already carries its own legible sentence (naming the volume
    and the bytes that did land); anything else on the record path is reported
    by its class and message. The distinction this preserves is the one the
    ``steps=0`` artifact destroyed: an environment that ran out of room is not
    the run misbehaving.
    """

    if isinstance(error, RecordSinkError):
        return error.sentence
    return f"{type(error).__name__}: {error}"


def _first_record_failure(
    record: RecordSink, errors: Sequence[BaseException]
) -> BaseException | None:
    """The first failure that makes this record incomplete, sink-first.

    The sink's own failure is preferred because it is the classified one (it
    names the volume and the bytes that landed); ``errors`` carries the rest of
    the record path's failures in the order they were captured.
    """

    if record.failure is not None:
        return record.failure
    return errors[0] if errors else None


#: The phases a dying run names, in the order that keeps the ACTIONABLE class
#: when several ride one sentence. ``RpcRemoteError`` folds its structured
#: cause into ``str()`` (see ``adapters/rpc.py``: anything invisible to ``str``
#: never reaches the record), so the inner class -- the phase that died -- is
#: what the record already SHOWS, and this scan reads that same sentence
#: rather than a second representation of it.
_FAILURE_REASON_MARKERS: tuple[tuple[str, str], ...] = (
    ("EnvironmentSetupError", "environment-setup"),
    ("UpstreamAllocationRefused", "environment-allocation"),
    ("the record sink failed", "record-sink"),
    ("SessionArmError", "session-arm"),
)


def _failure_terminal_reason(error: BaseException) -> str:
    """The stable token naming why a run died before its record could close.

    ``terminal_reason`` used to be ``None`` on every ``failed`` /
    ``failed_pre_bundle`` outcome, so the record said a run died but never
    where -- the same defect the ``agent_stop`` reasons fix, on the other
    status that carried a ``None``. The token reads the SAME sentence the
    diagnostic carries (the close-out's ``Class: message``), so a reader
    bucketing on ``terminal_reason`` sees the phase and a reader reading the
    diagnostic sees the phase's own words; an error that matches no known
    phase falls back to its exception class, kebabed -- stable across runs,
    and honest about being a class rather than an environment fact.
    """

    if isinstance(error, RecordSinkError):
        return "record-sink"
    rendered = f"{type(error).__name__}: {error}"
    for marker, token in _FAILURE_REASON_MARKERS:
        if marker in rendered:
            return token
    return re.sub(r"(?<!^)(?=[A-Z])", "-", type(error).__name__).lower()


def _bounded_text(text: str, limit: int) -> str:
    """One bounded, single-line excerpt for a diagnostic field.

    Outcome fields stay summaries: the full text is in the record's
    ``events.jsonl`` a line away, so the diagnostic carries enough to triage
    from the outcome alone and no more.
    """

    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def _bounded_text_keeping_tail(text: str, limit: int, *, tail: int) -> str:
    """One bounded excerpt that keeps both ends of ``text``.

    ``_bounded_text`` truncates from the END, which is right when the signal
    leads. The repeated-error sentence inverts that: it OPENS with the
    (roster-sized) tool-name list and ends with the reason the turn stopped
    ("returned the same errors for N unchanged tool batches"), so a head-only
    excerpt would drop the reason exactly when the roster grows. Same budget,
    both ends kept; the full text stays in ``events.jsonl``.
    """

    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    head = collapsed[: limit - tail - 3].rstrip()
    # Start the kept tail at a word boundary so the excerpt never opens
    # mid-token; advancing only ever shortens it, so the budget holds.
    start = len(collapsed) - tail
    boundary = collapsed.find(" ", start)
    kept = collapsed[boundary + 1 :] if boundary != -1 else collapsed[start:]
    return f"{head} … {kept}"


def _turn_ended_cleanly(end: AgentEndEvent | None) -> bool:
    """Whether a turn ended because the MODEL stopped, not because it was cut.

    The text-only continuation answers the model's own reply; a turn that
    ended on a provider error, an abort or a stamped cut-off cause ended for a
    reason the model did not choose, and its ending keeps the label
    :func:`_agent_stop_terminal_reason` gives it. ``None`` (no end frame seen)
    is not clean: nothing proves the model stopped.
    """

    if end is None:
        return False
    return not (end.error or end.aborted or end.cut_off_cause)


def _budget_cancelled_the_turn(end: AgentEndEvent | None, budget_stop_sent: bool) -> bool:
    """Whether the turn's abort is the driver's own step-budget cancel.

    The budget sink asks for a graceful cancel at the message that spends the
    last attempted group, and the session then ends that turn ``aborted``
    even when the message was a completed text-only reply. Read as unclean,
    the bridge never saw it: no ``text_only_continuation`` row, and the label
    fell through to a causeless ``aborted`` although a ``budget_stop`` row was
    written (QA round 1, Q-1, measured on the real session with progress
    guards off). Letting this one abort through lets the bridge record the
    undelivered continuation and end the episode ``max-steps``; it cannot
    deliver one, since the budget it checks first is the one already spent.
    A provider error or a stamped cut-off cause is never this.
    """

    if end is None or not budget_stop_sent:
        return False
    return bool(end.aborted) and not (end.error or end.cut_off_cause)


def _agent_stop_terminal_reason(
    *,
    wall_fired: bool,
    end: AgentEndEvent | None,
    message: Message | None,
    challenges: int,
) -> tuple[str, str | None]:
    """Name why a turn ended with no terminal batch, plus the detail a reader needs.

    THE RECORD USED TO SAY NOTHING. Every ending that is not a finish, a
    truncation or a wedge fell through to ``status: "agent_stop"`` with
    ``terminal_reason: None`` -- indistinguishable between the model stopping
    on prose, the model claiming completion on prose, a message with nothing
    in it, the wall bound, a cut-off, and a provider error. Arm 1796 re-derived
    exactly that by hand, per record, from ``events.jsonl``, because a quarter
    of its sample read as capability where it was infrastructure.

    THE INPUTS ARE THE SHARED FACTS, never adapter state: the final
    ``AgentEndEvent`` (``aborted`` / ``error`` / ``cut_off_cause`` -- the frame
    the TUI, the phone and ``exec --json`` all read), the terminal assistant
    message the bridge folds for the text-only continuation, and the driver's own wall
    bound, whose abort reason never rides the event. Nothing here changes when
    a turn ends, what it scored, or which status it lands in: the same episode
    ends the same way, and the label only names which way that was.

    Order is precedence: the wall bound is the driver's own act and outranks
    whatever the provider was doing when it fired; a stamped cut-off cause
    outranks the error text, because the session REWRITES an involuntary
    cut-off into ``aborted=False, error=<cut-off notice>`` before any sink
    sees it while the cause rides the same frame -- reading the error branch
    first filed every cut-off as the provider's error (review round 1, R1-1);
    else an error names the provider (classified through the shared incident
    rules) or a host gate; an abort with no cause is named an abort; a clean
    stop is read from the terminal message, the only account of it.
    """

    if wall_fired:
        return "wall-bound", "the episode wall budget aborted the turn"
    if end is None:
        return "stopped", "the turn ended with no end-of-turn event recorded"
    if end.cut_off_cause:
        # BEFORE the error branch: the frame a sink sees for an involuntary
        # cut-off is the session's rewrite (``aborted=False``, an error whose
        # text reads like a provider failure) with the cause preserved beside
        # it, so reading ``error`` first filed every cut-off as the
        # provider's (review round 1, R1-1). The rewrite runs in
        # ``Session._classify_cut_off`` before any handler is called, and
        # "consumption on the end event is the established rule for this
        # field" (session.py).
        return end.cut_off_cause, _bounded_text(render_cut_off_reason(end.cut_off_cause), 400)
    if end.error:
        if end.error == "stopped by gate":
            return "gate-stop", end.error
        if end.error.startswith("No progress: "):
            # The sentence names EVERY tool in the failing batch, so it grows
            # with the model's roster (QA measured 4376 chars at 120 names);
            # bound it like the siblings -- keeping the sentence's reason,
            # which sits at its tail.
            return "no-progress", _bounded_text_keeping_tail(end.error, 400, tail=140)
        incident = classify_incident(end.error)
        return "provider-error", _bounded_text(f"{incident.category}: {end.error}", 400)
    if end.aborted:
        return "aborted", "the turn was aborted and no cut-off cause was named"
    if message is None:
        return "empty-message", "the turn ended with no terminal assistant message"
    text = (message.text or "").strip()
    if not text:
        # "no text content", not "no content" (QA round 1, Q-2): an image-only
        # terminal message carried content; it just carried no text for this
        # reader.
        return "empty-message", "the terminal assistant message carried no text content"
    note = f" (the completion gate challenged it {challenges} time(s))" if challenges else ""
    if prose_claims_completion(text):
        return "completion-claim", (
            "the terminal message claims completion without acting: "
            f"{_bounded_text(text, 200)!r}{note}"
        )
    return "no-tool-call", (
        f"the terminal message carries no tool call: {_bounded_text(text, 200)!r}{note}"
    )


@dataclass(frozen=True)
class SessionAccounting:
    """Separate harness clocks; none is a claim of official benchmark steps.

    Missing observations stay unknown (None), especially on setup failures or
    arms without a verifier. Logical requests are deduplicated request finals,
    not wire retries, and may be partial until the owning tree has joined.
    """

    decision_groups_used: int | None = None
    decision_groups_limit: int | None = None
    legacy_screen_epochs: int | None = None
    command_attempts: int | None = None
    logical_requests: int | None = None
    verifier_requests: int | None = None
    requests_complete: bool | None = None

    def to_json(self) -> dict[str, int | bool | None]:
        return {
            "decision_groups_used": self.decision_groups_used,
            "decision_groups_limit": self.decision_groups_limit,
            "legacy_screen_epochs": self.legacy_screen_epochs,
            "command_attempts": self.command_attempts,
            "logical_requests": self.logical_requests,
            "verifier_requests": self.verifier_requests,
            "requests_complete": self.requests_complete,
        }


def _session_accounting(
    bridge: ActionBridge | None,
    handle: EpisodeSession | None,
    *,
    close_joined: bool | None,
) -> SessionAccounting:
    """Snapshot available sources, including partial runs, without a new ledger."""

    return SessionAccounting(
        decision_groups_used=bridge.attempted_groups if bridge is not None else None,
        decision_groups_limit=bridge.max_steps if bridge is not None else None,
        legacy_screen_epochs=bridge.steps if bridge is not None else None,
        command_attempts=bridge.command_attempts if bridge is not None else None,
        logical_requests=len(handle.request_rows) if handle is not None else None,
        verifier_requests=_verifier_request_count(handle),
        requests_complete=close_joined,
    )


def _verifier_request_rows(handle: EpisodeSession) -> list[dict[str, Any]]:
    """The harness completion verifier's request-final rows: ONE selector.

    Shared by the ``requests`` cost row and the ``accounting`` snapshot so the
    two can never disagree again (measured on a v0.107.2 episode: the cost row
    counted 7 verifier requests while ``accounting.verifier_requests`` was
    ``null``, because the snapshot never read the subset at all).

    Selected by the job ids the arm recorded at ``verifier_started``
    (``handle.verifier_job_ids``), NOT by ``actor_role == "verifier"`` (review
    round 2, m3): the worker has ``task`` and may launch its own
    ``task(agent="verifier")``, whose rows carry the same role name. Those are
    the worker's spend, in both readers.
    """

    verifier_ids = frozenset(getattr(handle, "verifier_job_ids", ()) or ())
    return [row for row in handle.request_rows if row.get("job_id") in verifier_ids]


def _verifier_request_count(handle: EpisodeSession | None) -> int | None:
    """``accounting.verifier_requests``: a count when ARMED, else unknown.

    WHY ``None`` AND NOT ``0`` FOR AN ARM WITHOUT A VERIFIER. Every reader of
    this field already treats ``null`` as "no separately identified verifier
    subset exists" -- the class docstring above, the published contract in
    ``docs/benchmarks/osworld_2/BUDGETS_AND_LATENCY.md`` ("do not ... invent
    zero"), and the ``requests`` row, which omits its ``verifier`` key so a
    verifier-off record stays byte-identical. A ``0`` there would make a
    verifier-off run indistinguishable from a verifier-on run whose verifier
    never issued a request, which is exactly the pooling an ablation must not
    be able to make by accident. Once the verifier IS armed the subset is
    identified, so the count is a measurement -- including a measured ``0``
    (armed but never fired, or a target without the command capability).

    Like ``logical_requests`` this is a snapshot of observed request finals
    and is provisional until ``requests_complete`` is true. It is a SUBSET of
    ``logical_requests``, never an addition to it, and it does not touch the
    worker's decision-group clocks (#3887), which are read from the bridge.
    """

    if handle is None or not getattr(handle, "verifier_armed", False):
        return None
    return len(_verifier_request_rows(handle))


@dataclass(frozen=True)
class SessionArmOutcome:
    """What happened in the pilot arm, and where its record lives."""

    status: str
    episode_id: str
    record_root: Path | None
    score: Any | None = None
    steps: int = 0
    #: The ATTEMPTED output-group clock beside ``steps`` (audit §45-49):
    #: completed root output groups, including refused and local-tool-only
    #: groups the admitted epoch never charged. ADDITIVE field -- historical
    #: rows and the ``steps`` semantics stay exactly as shipped.
    attempted_groups: int = 0
    accounting: SessionAccounting = field(default_factory=SessionAccounting)
    #: The no-progress policy that was IN FORCE for this run, as
    #: :func:`~local_operator.evaluation.runner.guards.describe_progress_policy`
    #: states it (``{"on": bool, "guards": [{"code", "threshold"}, ...]}``).
    #: WHY IT IS HERE: this arm builds no ``EvidenceManifest``, so the launcher's
    #: ``EpisodeSpec.metadata`` stamp reaches the reply arm only. Without this
    #: field an on-policy and an off-policy session run of one task are
    #: evidence-identical -- the pooling the opt-in must never cause. A stated
    #: ``{"on": False}`` is data; a ``None`` here would mean the stamp itself
    #: failed, which is never a normal ending.
    progress_guards: Mapping[str, Any] = field(default_factory=dict)
    #: The stable token naming why the run ended: ``finish`` / ``max-steps`` /
    #: ``bridge-wedged`` on the terminalled paths; for an ``agent_stop`` or a
    #: ``failed`` the reason read from the end-of-turn facts (see
    #: ``_agent_stop_terminal_reason`` / ``_failure_terminal_reason``). Never
    #: ``None`` on a returned outcome; a reader buckets on this rather than
    #: re-deriving the ending from ``events.jsonl``.
    terminal_reason: str | None = None
    diagnostic: str | None = None
    rescue_required: bool = False
    rescue_complete: bool | None = None
    tool_names: tuple[str, ...] = ()
    resolved_sources: Mapping[str, str] = field(default_factory=dict)
    #: Whether the record is a complete archive of the run. ``True`` means the
    #: sink met a storage failure -- almost always a full volume on this shared
    #: host -- and the record stops at its last complete line; ``record_diagnostic``
    #: carries the classified sentence (out-of-room vs anything else) and how
    #: many bytes did land. The status/steps/score beside these fields are the
    #: RUN's own facts and stay true: measured 2026-09-28, a torn record must
    #: never again read as "the arm failed to act".
    record_incomplete: bool = False
    record_diagnostic: str | None = None
    duration_ms: int = 0
    #: The completion verifier's summary (``_verifier_summary``), or ``None``
    #: for an arm that ran without one -- the outcome then carries no key.
    completion_verifier: Mapping[str, Any] | None = None


async def run_session_episode(
    *,
    spec: EpisodeSpec,
    config: EpisodeConfig,
    selector: Any,
    roots: SessionRoots,
    scratch_root: Path,
    session_spec: SessionSpec,
    secrets: Sequence[ResolvedSecret] = (),
    display_name: str | None = None,
    max_wall_s: float | None = None,
    launch: Any = AdapterSupervisor.launch,
    rescue: Any = run_rescue,
    confinement_root: Path | None = None,
    session_opener: Any = None,
    owner_status: OwnerStatusChannel | None = None,
    progress_guards: tuple[EpisodeGuard, ...] | None = None,
    enforce_recorded_spend: bool = False,
) -> SessionArmOutcome:
    """Run ONE episode as a session: launch, reset, prompt, score, clean up.

    ``enforce_recorded_spend`` opts into logical-request admission against the
    spec's ``provider_usd_micros`` cap. With no cap (or by default) no policy is
    installed. This does not reserve in-flight cost or reconcile wire retries.

    ``progress_guards`` opts the episode into the runner's no-progress policy
    (pass ``runner.guards.progress_guards()``); see
    :attr:`ActionBridge.progress_guards`. ``None`` keeps the arm's historical
    behaviour. WHICHEVER ONE RAN IS STAMPED IN THE ARM'S OWN RECORD -- a
    ``progress_guards`` row in ``events.jsonl`` and ``progress_guards`` in
    ``outcome.json`` (see
    :func:`~local_operator.evaluation.runner.guards.describe_progress_policy`).
    This arm builds no manifest, so the launcher's ``EpisodeSpec.metadata``
    stamp reaches only the reply arm: without the row here, an on-policy and an
    off-policy session run of the same task are evidence-identical and get
    pooled, which is the one thing the opt-in is not allowed to cause.
    The disclosed infra overrides get the same treatment for the same reason:
    the ``reset`` row carries ``disclosed_infra`` (:func:`_disclosed_infra_stamp`).

    The order of calls mirrors ``EpisodeRunner`` deliberately, comment for
    comment where the two could drift: prepare is allocation-free, the rescue
    descriptor is re-persisted before ``reset_start`` (the side-effect
    boundary), the artifact root is created by the PARENT, and the score is
    taken after the turn but before cleanup. What differs is the middle: the
    decision loop and the reply channel are replaced by one
    ``sdk.open_session`` turn whose actions arrive as MCP tool calls, and the
    record is the pilot's JSONL rather than the sealed bundle format.
    """

    started_ms = int(time.time() * 1000)
    #: The policy stamp for the arm's own record, computed ONCE here so every
    #: ending -- including the two failure paths -- carries the same value, and
    #: so a pre-flight refusal states the policy it refused under rather than
    #: going silently blank. See ``SessionArmOutcome.progress_guards``.
    try:
        policy_stamp = describe_progress_policy(progress_guards)
    except TypeError:
        # An undescribable guard is not a runnable policy, so there is no truthful
        # stamp to write. Defer to ActionBridge's admission check: its SessionArmError
        # travels the arm's established recorded-failure path instead of escaping here.
        policy_stamp = {}
    # Record-level failures that are not the sink's own storage failures (an
    # event-fold error, a write into a closed sink). Declared before the try so
    # the failure path can report them too.
    record_errors: list[BaseException] = []
    record_root = config.evidence_root / f"{spec.episode_id}-{SESSION_ARM_ID}"
    # PRE-FLIGHT, BEFORE LAUNCH. The sink refuses to open when the volume cannot
    # hold the expected record plus its seal reserve (see ``record_sink``), so a
    # volume that cannot finish the job is refused while the refusal is still
    # free -- measured 2026-09-28: two episodes whose interaction completed were
    # voided at the seal when a shared host filled mid-run, $2.8 of committed
    # spend with nothing reportable. The refusal is a normal outcome carrying the
    # sink's own sentence, never a traceback: nothing was allocated, so there is
    # nothing to rescue.
    try:
        record = RecordSink(record_root / "events.jsonl", artifact_root=config.artifact_root)
    except RecordSinkError as error:
        return SessionArmOutcome(
            status="failed_pre_bundle",
            episode_id=spec.episode_id,
            record_root=record_root,
            progress_guards=policy_stamp,
            terminal_reason="record-sink",
            diagnostic=error.sentence,
            duration_ms=int(time.time() * 1000) - started_ms,
        )

    supervisor: Any = None
    adapter_session: VerifiedAdapterSession | None = None
    bridge: ActionBridge | None = None
    descriptor: RescueDescriptor | None = None
    rescue_required = False
    cleanup_done = False
    plan: CleanupPlan | None = None
    rescue_complete: bool | None = None
    #: Bound by ``open_episode_session``; declared BEFORE the try so the
    #: exception path can always read them (an early failure -- launch,
    #: handshake, prepare -- must not NameError its own close-out).
    handle: EpisodeSession | None = None
    #: The owned-work shutdown's receipt (``OwnedShutdownResult``), bound by
    #: the close-out and read by the score/release gates: ``complete=False``
    #: refuses the score and retains the worker. ``None`` means no receipt was
    #: produced at all -- unverified, never read as success.
    shutdown_result: Any = None
    #: The release gate's disposition (R2): True when owned work is unverified
    #: and the worker must NOT be released. Read by the cleanup paths and the
    #: closing ``_close_adapter_session``.
    retain_resources = False
    close_joined: bool | None = None
    #: One re-join failure is recorded ONCE (R2 round 3): a sustained raise in
    #: the join surface must not flood the record, and must not end the join
    #: either -- the canonical task is still the thing being waited on, and a
    #: record failure never releases ownership (see the module's failure rule).
    outcome: SessionArmOutcome

    def _mark_rescue_required() -> None:
        nonlocal rescue_required
        rescue_required = True

    try:
        # Before ``launch``: a run whose MCP client would cut its longest
        # command is refused while nothing is provisioned (QA round 1, Q2 --
        # the check had run after prepare + reset, i.e. after an AWS VM was up).
        assert_action_server_timeout_nests()
        # The Session arm has no manifest carrying EpisodeSpec metadata. Keep
        # the launcher's disclosure beside the observed accounting in the record.
        if (session_budget := spec.metadata.get("session_budget")) is not None:
            record.write("session_budget", session_budget)
        # --- launch + prepare (mirrors EpisodeRunner._launch_and_prepare) ----
        supervisor = launch(selector)
        handshake: Handshake = await supervisor.handshake(timeout=config.handshake_timeout)
        surface: ActionSurface = handshake.metadata.capabilities.action_surface()
        answer_owner = handshake.metadata.capabilities.ask_user_answer_owner
        if answer_owner != "adapter":
            # Preflight rather than a mid-episode refusal: the session arm has
            # no user responder yet, so a host-owned ask cannot be answered at
            # all, and an episode that discovers that at step 7 has already
            # paid for the steps before it.
            raise SessionArmError(
                "the session arm answers asks only through the adapter; this "
                f"adapter's ask_user_answer_owner is {answer_owner!r}"
            )
        verifier = HostVerifier(spec.task_id, spec.episode_id, config.artifact_root)
        adapter_session = VerifiedAdapterSession(
            supervisor,
            verifier,
            rescue_required=_mark_rescue_required,
            answer_owner=answer_owner,
            execution_overhead_seconds_per_action=(config.execution_overhead_seconds_per_action),
            # The arm's ambiguous-delivery re-bind budget: this IS the caller
            # that wires the consumer (the action bridge's
            # ``_deliver_ambiguous_recovery``), so this is the caller that
            # supplies the bound. Every other VerifiedAdapterSession -- the
            # runner's reply-channel arm today -- keeps the 0 default and its
            # ambiguous endings exactly as they were.
            ambiguous_rebind_budget=AMBIGUOUS_REBIND_BUDGET,
        )
        requirements = await adapter_session.inspect_requirements(
            InspectRequirementsParams(), timeout=config.prepare_timeout
        )
        _refuse_undeclared_disclosed_infra(spec, selector, requirements)

        provisional = CleanupPlan(
            episode_id=spec.episode_id,
            actions=(
                CleanupAction(
                    action_id=_PROVISIONAL_CLEANUP_ACTION,
                    kind="close_session",
                    resource_ref=spec.episode_id,
                    timeout_ms=int(config.cleanup_timeout * 1000),
                    max_attempts=2,
                ),
            ),
        )
        descriptor = _persist_descriptor(
            config=config, spec=spec, selector=selector, handshake=handshake, plan=provisional
        )
        adapter_session.mark_rescue_persisted(descriptor.descriptor_id)
        prepared = await adapter_session.prepare(
            PrepareParams(
                operation_id=f"prepare-{spec.episode_id}",
                episode_id=spec.episode_id,
                secret_refs=spec.secret_refs,
                infra_values=spec.infra_values,
            ),
            timeout=config.prepare_timeout,
        )
        plan = prepared.cleanup_plan
        descriptor = _persist_descriptor(
            config=config, spec=spec, selector=selector, handshake=handshake, plan=plan
        )
        adapter_session.mark_rescue_persisted(descriptor.descriptor_id)

        # The parent owns this root (same reason as the runner's: the worker
        # must not get a say in the one directory the parent later opens).
        config.artifact_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        observation = (
            await adapter_session.reset_start(
                ResetStartParams(
                    operation_id=f"reset-{spec.episode_id}",
                    task_id=spec.task_id,
                    episode_id=spec.episode_id,
                    artifact_root=str(config.artifact_root),
                    secrets=tuple(secrets),
                ),
                timeout=config.reset_timeout,
            )
        ).observation
        # THE INFRA DISCLOSURE rides the reset row because ``reset_start`` is
        # the call that built the environment from these values: a row exists
        # exactly when an environment was provisioned under them. See
        # ``_disclosed_infra_stamp`` for why this arm has to say it itself.
        record.write(
            "reset",
            {
                "observation_id": observation.observation_id,
                "disclosed_infra": _disclosed_infra_stamp(spec),
            },
        )

        # --- the action server, declared inside the episode scratch ---------
        # A SHORT, session-unique name, deliberately: ``sun_path`` is bounded
        # (~104 bytes on macOS) and the real arm's scratch is already deep
        # (``<worktree>/scratch-homes/<run-name>``), so a descriptive
        # ``action-bridge-<episode>.sock`` landed at the limit and the guard in
        # ``ActionBridge.start`` refused it (measured: 100+ bytes).
        endpoint = Path(scratch_root) / f"b-{uuid.uuid4().hex[:8]}.sock"
        declaration = declare_action_server(
            config_dir=roots.config_path,
            endpoint=endpoint,
            surface=surface,
            cwd=roots.cwd_path,
            command=getattr(handshake.metadata.capabilities, "command", False),
        )
        resolved_sources = assert_declaration_resolved(
            cwd=roots.cwd_path,
            config_dir=roots.config_path,
            scratch_root=Path(scratch_root),
        )
        record.write(
            "declaration",
            {
                "server": declaration.server_name,
                "tool": declaration.tool_name,
                "config": str(declaration.config_path),
                "endpoint": str(declaration.endpoint),
                "sources": {name: str(path) for name, path in resolved_sources.items()},
                **(
                    {"command_tool": declaration.command_tool_name}
                    if declaration.command_tool_name
                    else {}
                ),
            },
        )
        # THE COMPARABILITY STAMP, in the record beside the declaration it
        # belongs with: whether the no-progress policy was in force, and its
        # thresholds. Written from ``policy_stamp`` -- the same value the
        # outcome carries -- so the row and the outcome cannot disagree, and
        # early enough that it survives an episode that dies mid-turn (a run
        # that failed still has to be classifiable as on- or off-policy).
        record.write("progress_guards", dict(policy_stamp))

        renderer = ObservationRenderer(config.artifact_root)
        bridge = ActionBridge(
            endpoint=endpoint,
            surface=surface,
            render=renderer.render,
            render_read_only=renderer.render_read_only,
            execute=_make_execute(adapter_session, config, record),
            run_command=(
                _make_run_command(adapter_session, spec.episode_id)
                if getattr(handshake.metadata.capabilities, "command", False)
                else None
            ),
            # The re-bind seam: one read-only ``observe`` after a re-bindable
            # failed execute (see ``_make_recover``).
            recover=_make_recover(adapter_session, config, spec.episode_id),
            max_steps=config.max_steps,
            record=lambda kind, payload: record.write(
                "action_" + kind,
                {
                    key: (value.model_dump(mode="json") if hasattr(value, "model_dump") else value)
                    for key, value in payload.items()
                },
            ),
            ask=_make_ask(adapter_session, config, answer_owner),
            # The completion challenge's inputs: the task as the reset published
            # it (the same text the runner's gate restates), the runner's own
            # gate controls (one channel-agnostic switch), and this channel's
            # reply sentence.
            instruction=observation.text or "",
            completion_gate=config.completion_gate,
            completion_challenges=config.completion_challenges,
            premature_terminal_gate=config.premature_terminal_gate,
            reply_guidance=CHALLENGE_REPLY_GUIDANCE.format(tool_name=declaration.tool_name),
            progress_guards=progress_guards,
            progress_budget=spec.budget if progress_guards is not None else None,
        )
        # Every observation the bridge renders from here on (observation zero
        # in ``arm``, each executed result, each re-bind) states the step
        # budget on the bridge's own enforced clocks.
        renderer.step_position = bridge.step_position
        bridge.arm(observation)
        await bridge.start()

        # --- the session turn (the engagement this module exists for) -------
        episode_session = validate_episode_session_spec(
            spec=session_spec, command=declaration.command_tool_name is not None
        )
        if episode_session.name is None and display_name:
            episode_session = replace(episode_session, name=display_name)

        #: The wedge stop: sent once, when the bridge ends the episode because
        #: its observation binding could not be re-established (see ``_sink``).
        wedge_stop_sent = False
        #: The budget stop: sent once, when the tool result that consumed the
        #: Nth admitted output epoch has been PAIRED into the transcript (see
        #: ``_sink``). Closes guest admission AT the budget instead of one
        #: decision later, via the loop's own graceful boundary.
        budget_stop_sent = False
        progress_stop_sent = False
        #: Whether the wall bound fired (``_on_wall`` below). The driver's own
        #: fact -- the abort reason never rides the end event -- and the
        #: terminal-reason classifier reads it after the turn.
        wall_fired = False
        #: The completion verifier's per-episode state (``None`` when the arm
        #: runs without one, which keeps every record byte-identical), and the
        #: loop time the wall bound started at, which the verifier's fit check
        #: reads (``ActionBridge.wall_remaining``).
        verifier_state: dict[str, Any] | None = None
        wall_started: list[float] = []
        #: The LAST ``agent_end`` the sink saw: the shared statement of why the
        #: episode's final turn ended, captured outside the record path so a
        #: torn record cannot cost the outcome its reason.
        last_turn_end: AgentEndEvent | None = None
        # ``handle``/``shutdown_result`` are declared BEFORE the try so the
        # exception path can always read them; this is where ``handle`` -- the
        # session the sink reads late (a wedge can only be set by a call, which
        # only happens once the session is prompting) -- comes into scope.

        def _sink(event: AgentEvent) -> None:
            # The sink sits on the engine's own dispatch path, where handler
            # errors are isolated and swallowed. A storage failure is already
            # classified by ``RecordSink.write`` itself and never raises; this
            # catch is for everything ELSE the record path can raise (an
            # event-fold error, a write after close) -- captured here, reported
            # in the outcome, and the run continues: a torn record stays
            # visible, and a paid episode is not lost to a logging fault.
            nonlocal wedge_stop_sent, budget_stop_sent, progress_stop_sent, last_turn_end
            try:
                _on_event(record, bridge, event)
            except BaseException as error:  # noqa: BLE001 - see above
                if not record_errors:
                    record_errors.append(error)
            # The end frame is captured OUTSIDE the record path for the same
            # reason the wedge stop is separated below: a torn record must not
            # cost the outcome its terminal reason, and the reason is the run's
            # own fact just like its status and steps.
            if isinstance(event, AgentEndEvent):
                last_turn_end = event
            # Separated from the record path deliberately: the stop below is
            # the driver's reaction to the WEDGE, not record bookkeeping, so a
            # raise in it must not read as a torn record (and a record error
            # must not skip the stop). The engine catches a handler raise and
            # logs it; the outcome already carries the wedge reason either way.
            if not wedge_stop_sent and bridge.end_requested == BRIDGE_WEDGED_TERMINAL:
                # THE WEDGE STOP. The bridge could not re-establish its
                # observation binding and has ended the episode itself;
                # without this stop the model would spend whole turns on
                # refusals (the shape that cost arm 1796 tasks 001/013) and
                # the run would only end when the model gave up. The graceful
                # cancel is the boundary-respecting stop: honoured after the
                # failed call's result is paired into the transcript, before
                # the next model request is spent -- and it is requested from
                # the sink because this is the only driver-side seam that
                # observes the session while the prompt is awaited.
                wedge_stop_sent = True
                if handle is not None:
                    handle.session.request_graceful_cancel(
                        bridge.end_diagnostic or "action bridge wedged"
                    )
            if not progress_stop_sent and bridge.progress_stop_code is not None:
                # THE PROGRESS STOP: the wedge stop's boundary, for the same
                # reason. The bridge already refuses every later call, so
                # without this the model would spend turns on refusals until it
                # gave up -- the 53-call shape this policy exists to end. The
                # stopping call's result still pairs before the cancel is read.
                progress_stop_sent = True
                if handle is not None:
                    handle.session.request_graceful_cancel(bridge.end_diagnostic or "no progress")
            # CLOSE GUEST ADMISSION AT THE BUDGET, not one decision later
            # (blueprint §3): the moment the tool result that consumed the Nth
            # admitted output epoch is PAIRED into the transcript, request the
            # loop's own graceful boundary -- the current group's remaining
            # calls finish and pair, and the next root request is never
            # spent. ``end_requested`` is deliberately NOT read here: a
            # terminal finish ends guest admission but NOT the SDK turn, and
            # without this stop the model spends one more root request on a
            # decision the terminal bridge can only refuse (measured by
            # review round 1: finish at epoch N recorded N+1 root requests
            # with no stop marker). The bridge's own budget refusal stays the
            # fail-closed fallback for any call that still arrives; the check
            # is a state test, never a tool-call-name heuristic (the
            # declaration names the ONE action tool the arm installed itself).
            # The stop seam (audit §48), three branches:
            # * the action tool's own result -- the boundary the R3 rounds
            #   pinned: fires on the Nth ADMITTED epoch's paired result
            #   regardless of the terminal ``end_requested``, so a terminal
            #   finish at epoch N never spends request N+1, and refused
            #   groups are covered too (their error result still ends
            #   through the action tool); the attempted clock raises the
            #   same boundary for groups the admitted count has not reached;
            # * the completed message itself, when it carries NO action-tool
            #   call -- a TurnEnd-fired request was read one boundary LATE
            #   (the loop asks its graceful question BEFORE yielding the
            #   event, ``loop.py``), so a local-tool-only Nth group let one
            #   more root request go out and its tool run (R1 C1, measured
            #   wire_calls=2). Requested AT MessageEnd, the loop's
            #   end-of-tools check reads it before the next prediction,
            #   while the message's own calls still dispatch and pair (the
            #   cancel is honoured only after the batch completes). Typed
            #   non-completion (``stop_reason == "error"``) is never a
            #   group;
            # * a TurnEnd -- kept as the backstop for any driver path that
            #   produced no MessageEnd fold -- fires while the episode is
            #   still LIVE (``end_requested is None``): a completed
            #   terminal turn has nothing left to stop.
            # The cap is read from the BRIDGE (seeded from
            # ``config.max_steps``), the same value its refusals and the
            # model's budget line read: one source, so the stated budget is
            # literally the one this stop enforces.
            if (
                not budget_stop_sent
                and handle is not None
                and (
                    (
                        isinstance(event, MessageEndEvent)
                        and isinstance(event.message, Message)
                        and event.message.role == "assistant"
                        and event.message.stop_reason != "error"
                        and not any(
                            call.name in (declaration.tool_name, declaration.command_tool_name)
                            for call in event.message.tool_calls
                        )
                        and bridge.end_requested is None
                        and bridge.attempted_groups >= bridge.max_steps
                    )
                    or (
                        isinstance(event, ToolExecutionEndEvent)
                        and event.tool_name == declaration.tool_name
                        and (
                            bridge.steps >= bridge.max_steps
                            or bridge.attempted_groups >= bridge.max_steps
                        )
                    )
                    or (
                        isinstance(event, TurnEndEvent)
                        and bridge.end_requested is None
                        and bridge.attempted_groups >= bridge.max_steps
                    )
                )
            ):
                budget_stop_sent = True
                record.write(
                    "budget_stop",
                    {
                        "steps": bridge.steps,
                        "attempted_groups": bridge.attempted_groups,
                        "surface": declaration.tool_name,
                    },
                )
                handle.session.request_graceful_cancel("episode step budget reached")

        spend_cap = (
            next(
                (
                    a.value
                    for a in spec.budget.allowances
                    if isinstance(a, CappedAllowance) and a.resource == "provider_usd_micros"
                ),
                None,
            )
            if enforce_recorded_spend
            else None
        )
        handle = await open_episode_session(
            spec=episode_session,
            roots=roots,
            on_event=_sink,
            session_opener=session_opener,
            confinement_root=confinement_root,
            max_recorded_spend_micros=spend_cap,
        )
        if owner_status is not None:
            owner_status.phase("running", detail="episode session open; arm starting")
        try:
            if not await _await_action_tool(handle, declaration, record):
                raise SessionArmError(
                    "the episode's action tool "
                    f"{declaration.tool_name} is not in the session after MCP settle; "
                    "refusing to prompt into a session that cannot act"
                )
            tool_names = handle.tool_names
            record.write("tools", {"names": list(tool_names)})
            if config.completion_verifier.enabled:
                verifier_state = _arm_completion_verifier(
                    bridge=bridge,
                    handle=handle,
                    record=record,
                    config=config.completion_verifier,
                    artifact_root=config.artifact_root,
                    wall_remaining=(
                        None
                        if max_wall_s is None
                        else lambda: (
                            max_wall_s - (asyncio.get_running_loop().time() - wall_started[0])
                            if wall_started
                            else float(max_wall_s)
                        )
                    ),
                )
            # The first screen's blocks come from the bridge: ``arm`` rendered
            # it once and the completion challenge re-attaches the same blocks,
            # so rendering again here would append a duplicate turn to the
            # transcript the model is shown.
            text, images = split_prompt_content(bridge.initial_blocks)
            prompt = (
                render_prompt_header(
                    tool_name=declaration.tool_name,
                    surface=surface,
                    tool_names=tool_names,
                    # The INSTALLED confinement (see ``EpisodeSession.confined``),
                    # not this function's optional argument.
                    confined=handle.confined,
                    remote_platform=remote_platform_of(observation),
                    command_tool=declaration.command_tool_name,
                )
                + "\n"
                + text
            )
            wall_timer: asyncio.TimerHandle | None = None

            def _on_wall() -> None:
                nonlocal wall_fired
                wall_fired = True
                handle.session.abort("episode wall budget")

            if max_wall_s is not None:
                # The wall bound is a KILL switch, not a cancellation of the
                # await: abort() ends the turn through the normal stop path,
                # so the record keeps the shape every other end has. The timer
                # is cancelled the moment the turn ends on its own.
                wall_timer = asyncio.get_running_loop().call_later(max_wall_s, _on_wall)
                wall_started.append(asyncio.get_running_loop().time())
            try:
                await handle.session.prompt(prompt, images=images or None)
                # THE PROTOCOL'S ASK_USER CONTINUATION. Upstream OSWorld
                # answers EVERY response without actions (user simulator, or
                # DEFAULT_USER_RESPONSE), counts a step and loops; a session
                # turn instead ENDS on prose. Each text-only ending therefore
                # gets the bridge's continuation, delivered as one
                # harness-injected user turn. It replaces the regex-gated
                # prose challenge, whose trigger missed t003's completion
                # prose (see ``ActionBridge.text_only_continuation``); a
                # model that then calls finish meets the completion gate on
                # the finish-call arm, as every finish does. Bounded inside
                # the bridge by the step budget and the ask-loop guard, one
                # continuation per message; skipped when the wall bound fired
                # (a kill switch -- a re-prompt after it would spend past it)
                # and when the turn did not end cleanly: an error, abort or
                # cut-off is the harness's or provider's ending, not the
                # model's text-only reply, and keeps its own label. The ONE
                # abort let through is this driver's own budget cancel
                # (``_budget_cancelled_the_turn``): the bridge then writes the
                # row and names the ending ``max-steps`` instead of the
                # nameless ``aborted`` (QA round 1, Q-1). The wall is read
                # again AFTER the answer (``halted``), because obtaining it
                # can outlast the wall (review round 1, R1-1).
                while (
                    not wall_fired
                    and handle.admission_refusal is None
                    and (
                        _turn_ended_cleanly(last_turn_end)
                        or _budget_cancelled_the_turn(last_turn_end, budget_stop_sent)
                    )
                ):
                    continuation = await bridge.text_only_continuation(
                        halted=lambda: "wall-bound" if wall_fired else handle.admission_refusal
                    )
                    if continuation is None:
                        break
                    continuation_text, continuation_images = split_prompt_content(continuation)
                    await handle.session.prompt(
                        continuation_text,
                        images=continuation_images or None,
                        harness_injected=True,
                    )
            except RequestAdmissionRefused as refusal:
                # Direct helper streams can surface the typed stop without a
                # loop terminal frame. Only classify refusals owned by us.
                if handle.admission_refusal != refusal.reason:
                    raise
            finally:
                if wall_timer is not None:
                    wall_timer.cancel()
        finally:
            # An auxiliary refusal during teardown cannot rewrite the turn's
            # ending. Keep the policy active until owned work actually joins.
            spend_stop = handle._admission.stop if handle._admission is not None else None
            # EXPLICIT OWNED-WORK SHUTDOWN, bounded, BEFORE any score
            # (blueprint §3). The caller owns its tree, so it says so here:
            # delegation admission closes, the turn aborts, and the canonical
            # disposal joins every child/grandchild job -- the same retained
            # task ordinary dispose joins, so a race with an already-running
            # disposal waits for THAT cleanup rather than starting a second
            # one. The request observer deliberately outlives this call (see
            # ``EpisodeSession.aclose``), because cancellation-finals for the
            # joining work arrive DURING it. A truthful receipt is recorded:
            # ``complete=False`` keeps pending ids and errors attached, and
            # the score below is refused rather than certifying unjoined
            # work. Sessions WITHOUT the owning surface (scripted doubles on
            # the older contract) get no receipt, and the same refusal
            # applies: unproven is not complete.
            try:
                shutdown_result = await handle.session.shutdown_owned_work(
                    "episode-turn-complete", timeout_s=config.cleanup_timeout
                )
            except (
                BaseException
            ) as error:  # noqa: BLE001 - the close-out must still reach the close
                # A RAISED first join is UNVERIFIED like an incomplete one: the
                # shutdown_result stays None and the retained hold below applies
                # (no release).
                record.write(
                    "error",
                    {"scope": "shutdown", "diagnostic": f"{type(error).__name__}: {error}"},
                )
            # THE RETAINED HOLD (R2 / review round 3, rewritten in round 4).
            # An incomplete receipt used to fall through to a bounded context
            # exit and a failed outcome whose durable story was a descriptor --
            # but the caller's own event loop then exited, and ``asyncio.run``
            # cancelled the canonical cleanup with it (measured in round 2).
            # Now EVERY state that is not a VERIFIED join -- None/raised,
            # cancelled, hook-failed, settled, complete=False -- is held inside
            # ``_hold_retained_join``, which returns only a complete receipt.
            # NOTHING is torn down while unverified: no context exit, no bridge
            # stop, no adapter close, no rescue, no descriptor discard, and no
            # elapsed-time state classifier (round 3 rejected timing as a state
            # proof). The episode keeps every scope, subscriber, RecordSink,
            # socket and owner-FD it holds; a frontend that gives up waiting may
            # detach, and the host goes on joining.
            owned_complete = bool(shutdown_result is not None and shutdown_result.complete)
            if not owned_complete:
                shutdown_result = await _hold_retained_join(
                    handle,
                    record,
                    owner_status,
                    first_result=shutdown_result,
                    record_errors=record_errors,
                    bridge=bridge,
                )
                owned_complete = True
            if owner_status is not None:
                owner_status.phase("closing", detail="canonical join completed")
            close_joined = False
            if owned_complete:
                try:
                    close_joined = await _bounded_close(handle, config.cleanup_timeout)
                except BaseException as error:  # noqa: BLE001 - a close-out must reach the flush
                    record.write(
                        "error",
                        {"scope": "close", "diagnostic": f"{type(error).__name__}: {error}"},
                    )
                if not close_joined:
                    record.write(
                        "close_retained",
                        {"timeout_s": config.cleanup_timeout, "steps": bridge.steps},
                    )
            try:
                _flush_request_observation(record, handle, close_joined=close_joined)
            except BaseException as error:  # noqa: BLE001 - a close-out must complete
                if not record_errors:
                    record_errors.append(error)
            if verifier_state is not None:
                # After the close: the verifier children are disposed by now,
                # so their transcripts are complete on disk.
                _copy_verifier_transcripts(record_root, verifier_state, record)

        if spend_stop is not None:
            record.write(
                "budget_stop",
                {"cap_semantics": "admission_on_recorded_spend", **asdict(spend_stop)},
            )

        steps = bridge.steps
        terminal_reason = bridge.end_requested
        stop_diagnostic: str | None = None
        if terminal_reason == "finish":
            status = "completed"
        elif terminal_reason == BRIDGE_WEDGED_TERMINAL:
            # The bridge could not re-establish its observation binding after a
            # transport failure and ended the episode itself. That is an
            # ENVIRONMENT death, not the model giving up: mapping it to the
            # default ``agent_stop`` read as capability and sent every F1
            # triage back into ``events.jsonl`` by hand.
            status = "failed"
        elif bridge.progress_stop_code is not None:
            # The runner's guard truncation: a scored partial whose reason is
            # the guard's stable code (``truncation_reason`` on the reply arm).
            status = "truncated"
        elif (
            spend_stop is not None
            and not wall_fired
            and not (
                last_turn_end is not None and (last_turn_end.error or last_turn_end.cut_off_cause)
            )
        ):
            status = "truncated"
            terminal_reason = spend_stop.reason
        elif (
            terminal_reason == "max-steps"
            or steps >= bridge.max_steps
            or (
                # The driver's OWN budget stop. ``steps`` counts admitted
                # epochs only, so a run whose groups all called the command
                # tool (never ``apply_actions``) exhausts the attempted-group
                # budget with ``steps == 0`` and slipped past the check above.
                # The cancel reason it sent ("episode step budget reached")
                # cannot be read back: the Session drops graceful-cancel
                # reasons by design (rewriting them as cut-off causes would
                # file deliberate stops as errors on every surface), so the
                # driver must classify from its own fact, ``budget_stop_sent``.
                # Same precedence as the spend stop: the wall bound, a turn-end
                # error or a named cut-off cause keeps its own label.
                budget_stop_sent
                and not wall_fired
                and not (
                    last_turn_end is not None
                    and (last_turn_end.error or last_turn_end.cut_off_cause)
                )
            )
        ):
            status = "truncated"
            terminal_reason = terminal_reason or "max-steps"
        else:
            # The turn ended with no terminal batch. The runner calls the
            # close-equivalents of this an agent stop; the state reached is
            # still scored, exactly as a truncation is -- and the reason now
            # NAMES what ended it, where it used to be left unlabelled (see
            # ``_agent_stop_terminal_reason``). Status, steps and score are
            # untouched: only the record's account of the ending changes.
            status = "agent_stop"
            terminal_reason, stop_diagnostic = _agent_stop_terminal_reason(
                wall_fired=wall_fired,
                end=last_turn_end,
                message=bridge.last_assistant_message,
                challenges=bridge.completion_challenges_fired,
            )

        # THE OWNED-WORK GATE (blueprint §3): the score certifies the state
        # the episode reached, and it may only be taken once every piece of
        # owned work is joined. An incomplete or absent receipt is UNVERIFIED
        # -- a score over it would read as a finished episode while children
        # it owns might still touch the world. No score, no readiness claim.
        owned_complete = bool(shutdown_result is not None and shutdown_result.complete)
        #: R2's release gate: owned work STARTED (a session was opened) and is
        #: not verified joined -- so the worker must not be released.
        retain_resources = handle is not None and not owned_complete
        if shutdown_result is not None:
            record.write(
                "shutdown",
                {
                    "complete": shutdown_result.complete,
                    "reason": shutdown_result.reason,
                    "elapsed_ms": shutdown_result.elapsed_ms,
                    "pending_job_ids": list(shutdown_result.pending_job_ids),
                    "errors": list(shutdown_result.errors),
                    "observer_callback_errors": shutdown_result.observer_callback_errors,
                    "descendant_requests_in_flight": (
                        shutdown_result.descendant_requests_in_flight
                    ),
                },
            )
        if not owned_complete:
            # UNREACHABLE BY CONSTRUCTION (R3-A1): the retained hold above
            # returns only a VERIFIED join. Fail CLOSED if a future edit finds
            # a way here -- raising routes into the outer handler, which
            # RETAINS unverified owned work rather than sealing a failed
            # outcome over it.
            raise AssertionError("unverified owned work reached the close-out gate")
        # --- score, then cleanup, then close (mirrors _close_out) -----------
        score: Any = None
        score_error: BaseException | None = None
        if not owned_complete:
            # UNREACHABLE BY CONSTRUCTION (R3-A1), the same invariant as the
            # close-out gate above: a score over unverified owned work would
            # read as a finished episode while its children may still touch
            # the world. Fail closed into the retaining outer handler.
            raise AssertionError("unverified owned work reached the score gate")
        else:
            try:
                score = (
                    await adapter_session.score(
                        ScoreParams(
                            operation_id=f"score-{spec.episode_id}",
                            episode_id=spec.episode_id,
                        ),
                        timeout=config.score_timeout,
                        # Same reason as the runner's call: the fatal has to
                        # carry the step count, because a budget and request
                        # id alone cannot separate a long episode from a
                        # wedged scorer (see EpisodeConfig.score_timeout).
                        timeout_context=(f"episode ran {bridge.steps} of {bridge.max_steps} steps"),
                    )
                ).score
                try:
                    # Through the sink's seal path, which spends the reserve when
                    # the volume is full. Its failure is a RECORD failure, not a
                    # score failure: the object above still reaches the outcome, so
                    # the paid score is never orphaned by the disk (measured: the
                    # voided runs' ``score.json`` survived while the outcome that
                    # would have linked it said ``score: null``).
                    record.seal_write(
                        record_root / "score.json",
                        json.dumps(score.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
                    )
                except RecordSinkError as error:
                    record_errors.append(error)
            except BaseException as error:
                # ADAPTER CONTRACT: score() returns a SCORED artifact or raises,
                # and a raise is not a reason to skip cleanup -- the worker is
                # still holding the resource. The failure is recorded here and
                # turned into the outcome by the handler below.
                score_error = error
                record.write(
                    "error",
                    {"scope": "score", "diagnostic": f"{type(error).__name__}: {error}"},
                )
        receipts: tuple[Any, ...] = ()
        # NOT-COMPLETE NEVER REACHES THIS LINE (R3-A1): the retained hold above
        # returns only a VERIFIED join, so the release path always runs here.
        # A future editor who finds a way past the hold must come back to this
        # boundary instead of re-adding a silent retained-release branch.
        try:
            receipts = await adapter_session.cleanup(
                CleanupParams(
                    operation_id=f"cleanup-{spec.episode_id}",
                    cleanup_plan=plan,
                    action_ids=tuple(action.action_id for action in plan.actions),
                ),
                timeout=config.cleanup_timeout,
            )
        except BaseException as error:
            record.write(
                "error",
                {"scope": "cleanup", "diagnostic": f"{type(error).__name__}: {error}"},
            )
        # DECIDED ON THE RECEIPTS, OUTSIDE THE ``except`` (the reply arm's
        # ``EpisodeRunner._close_out`` shape). This decision used to live inside
        # the handler above, so it ran ONLY when cleanup raised: a CLEAN
        # cleanup -- the ordinary ending -- never discarded ``rescue.json``
        # (every finished episode left a descriptor telling the sweep it might
        # still own a worker), and a cleanup that RETURNED a failed or missing
        # receipt was never routed to rescue at all. A raise leaves
        # ``receipts`` empty, which the aggregate reads as "unconfirmed", so
        # the raising path is unchanged: a dead worker cannot produce evidence,
        # and "attempted" alone is never evidence of cleanup --
        # ``aggregate_cleanup`` is the one statement of that rule (exactly one
        # receipt per declared action; only ``succeeded`` and ``not_needed``
        # aggregate clean).
        rescue_required = rescue_required or _cleanup_forces_rescue(plan, receipts)
        rescue_complete = await _settle_descriptor_after_cleanup(
            rescue_required=rescue_required,
            descriptor=descriptor,
            config=config,
            secrets=secrets,
            rescue=rescue,
        )
        cleanup_done = True
        # A score failure on a run that already ended wedged is a CONSEQUENCE
        # of the wedge (a failed re-read poisons the session, and a poisoned
        # session cannot score), so the wedge stays the reported diagnostic --
        # the root cause, not its sequel. Everywhere else a score failure is
        # the outcome's reason, exactly as before.
        #
        # WHY THERE IS NO "RESCUE, THEN SCORE" ATTEMPT. The poison message says
        # "rescue is required", but rescue (``_attempt_rescue``) is the
        # descriptor-driven RELEASE of the episode's resources, not a way back
        # into the episode: poisoning already terminated the adapter worker
        # (``VerifiedAdapterSession._poison_after_ambiguous_mutation`` ->
        # ``supervisor.terminate()``), and the environment handle the scorer
        # needs -- the task's evaluator and its setup state -- lived only in
        # that worker's memory. The adapter protocol has no "attach to a live
        # target without resetting it" method, so a fresh worker could only
        # ``reset_start``, which destroys the very state that would be scored.
        # The way to keep a reached state scorable is therefore to not poison a
        # live target in the first place (the run_command lost-reply probe
        # window, sealed run ``t32v-t054-20261112-050615``); a target that is
        # genuinely gone has nothing left to score.
        diagnostic = bridge.end_diagnostic or stop_diagnostic
        if score_error is not None:
            if terminal_reason != BRIDGE_WEDGED_TERMINAL:
                raise score_error
            diagnostic = (
                f"{diagnostic or 'action bridge wedged'} "
                f"Scoring the state reached also failed: {_record_diagnostic(score_error)}."
            )
        # The record's own failure is a property of the RECORD, not of the run:
        # the run is reported with its real status, steps and score, and the
        # record says what it lost. The old shape raised ``SessionArmError``
        # here, which replaced the whole outcome with ``failed / steps: 0`` and
        # burned the product of the spend.
        record_failure = _first_record_failure(record, record_errors)
        outcome = SessionArmOutcome(
            status=status,
            episode_id=spec.episode_id,
            record_root=record_root,
            score=score,
            steps=steps,
            attempted_groups=bridge.attempted_groups,
            accounting=_session_accounting(bridge, handle, close_joined=close_joined),
            progress_guards=policy_stamp,
            terminal_reason=terminal_reason,
            diagnostic=diagnostic,
            record_incomplete=record_failure is not None,
            record_diagnostic=(
                _record_diagnostic(record_failure) if record_failure is not None else None
            ),
            rescue_required=rescue_required,
            rescue_complete=rescue_complete,
            tool_names=tool_names,
            resolved_sources=resolved_sources,
            duration_ms=int(time.time() * 1000) - started_ms,
            completion_verifier=_verifier_summary(verifier_state),
        )
    except BaseException as error:
        # Every failure still tears the worker down; a leaked cloud resource is
        # a failed episode regardless of what the model did. Cleanup is
        # attempted even when the failure landed mid-turn -- the runner's
        # failure path runs the same close-out for the same reason -- and a
        # cleanup that cannot complete forces the rescue path. THE SAME
        # RELEASE GATE AS THE NORMAL PATH (R2): when owned work STARTED and is
        # unverified, nothing is released here either; the descriptor stays
        # for a later verified teardown.
        exc_retain = handle is not None and not (
            shutdown_result is not None and bool(shutdown_result.complete)
        )
        if exc_retain and handle is not None:
            # RETAIN FIRST (R3-A1): an exception that landed before the join
            # completed does not make owned work verified -- a mid-turn
            # BaseException, a failure inside the retained hold, or a path
            # that never got a receipt. The host HOLDS in the same shared
            # retained join until the join is VERIFIED (it returns only
            # complete), and only then does this failure path proceed to
            # report and release. Nothing here exits in front of live owned
            # scopes.
            shutdown_result = await _hold_retained_join(
                handle,
                record,
                owner_status,
                first_result=shutdown_result,
                record_errors=record_errors,
                bridge=bridge,
            )
            exc_retain = False  # the retained join returned VERIFIED
        retain_resources = exc_retain
        if adapter_session is not None and plan is not None and not cleanup_done:
            if exc_retain:
                rescue_required = True
                record.write(
                    "cleanup_retained",
                    {
                        "reason": "owned work unverified; release deferred",
                        "pending_job_ids": (
                            list(shutdown_result.pending_job_ids)
                            if shutdown_result is not None
                            else []
                        ),
                        "descriptor_retained": descriptor is not None,
                        "descriptor_id": (
                            descriptor.descriptor_id if descriptor is not None else None
                        ),
                    },
                )
            else:
                try:
                    receipts = await adapter_session.cleanup(
                        CleanupParams(
                            operation_id=f"cleanup-{spec.episode_id}",
                            cleanup_plan=plan,
                            action_ids=tuple(action.action_id for action in plan.actions),
                        ),
                        timeout=config.cleanup_timeout,
                    )
                    rescue_required = rescue_required or _cleanup_forces_rescue(plan, receipts)
                except BaseException:
                    rescue_required = True
                # The exception path ran the SAME cleanup, so it owes the same
                # decision on its receipts: a turn that raised says nothing
                # about whether the worker was released. Clean receipts retire
                # the descriptor here exactly as they do on the normal path;
                # anything else goes to rescue.
                rescue_complete = await _settle_descriptor_after_cleanup(
                    rescue_required=rescue_required,
                    descriptor=descriptor,
                    config=config,
                    secrets=secrets,
                    rescue=rescue,
                )
        elif rescue_required and descriptor is not None and not cleanup_done and not exc_retain:
            # NO CLEANUP COULD RUN, and the descriptor is still owed a
            # decision. The provisional descriptor is persisted BEFORE
            # ``prepare`` and ``plan`` is bound only after it returns, so an
            # ambiguous ``prepare`` (the worker may have allocated before the
            # reply was lost) arrives here with ``rescue_required`` set by the
            # supervisor's poison callback and ``plan is None``. There are no
            # receipts to settle on, so rescue is the only release available:
            # exactly one attempt, and ``_attempt_rescue`` retires the
            # descriptor only when that rescue reports complete. Without this
            # branch the descriptor sat in the inbox with nothing ever tried
            # (PR #4236 review M1). ``not exc_retain`` is the guard the
            # pre-#4236 unconditional rescue carried: unverified owned work
            # retains the worker, so nothing here may release it. (Today it is
            # always false on this path -- retention needs a session handle,
            # which is opened after ``prepare`` -- but the rule is stated
            # rather than left to that ordering.)
            rescue_complete = await _attempt_rescue(
                descriptor=descriptor, config=config, secrets=secrets, rescue=rescue
            )
        # NO SECOND RESCUE BELOW. When the normal path already ran cleanup
        # (``cleanup_done``) and an exception arrived afterwards -- a re-raised
        # score failure is the common one -- that cleanup's receipts were
        # settled where it ran, and ``rescue_complete`` already carries the
        # answer. Rescuing again from here would re-release a worker a complete
        # rescue had just retired the descriptor for.
        # The terminal error line comes FIRST: it is itself a sink write the
        # full volume may refuse, and a record failure it raises belongs in the
        # outcome below rather than after it was computed.
        record.write("error", {"diagnostic": f"{type(error).__name__}: {error}"})
        record_failure = _first_record_failure(record, record_errors)
        outcome = SessionArmOutcome(
            status="failed_pre_bundle" if adapter_session is None else "failed",
            episode_id=spec.episode_id,
            record_root=record_root,
            accounting=_session_accounting(bridge, handle, close_joined=close_joined),
            progress_guards=policy_stamp,
            terminal_reason=_failure_terminal_reason(error),
            diagnostic=f"{type(error).__name__}: {error}",
            rescue_required=rescue_required,
            rescue_complete=rescue_complete,
            record_incomplete=record_failure is not None,
            record_diagnostic=(
                _record_diagnostic(record_failure) if record_failure is not None else None
            ),
            duration_ms=int(time.time() * 1000) - started_ms,
        )
    finally:
        # THE BRIDGE GATE (R2, review rounds 2-3): the action server stops only
        # when this close-out retains NO owned work. The old comment here
        # asserted that no retained child could call the bridge because
        # children are denied the action tool and the root turn is over --
        # round 2 rejected that assertion as unproven, and the conservative
        # direction is to leave the socket up whenever ownership is retained:
        # it is caller-local plumbing, so a host that goes on joining may
        # still need it, and a host that exits takes it down with the process.
        # Nothing here releases a worker resource either way; the worker-side
        # gate lives in ``_close_adapter_session``.
        if bridge is not None and not retain_resources:
            await bridge.stop()
        await _close_adapter_session(
            adapter_session,
            supervisor,
            spec,
            config,
            rescue_required,
            retain_resources=retain_resources,
        )

    # The same typed snapshot reaches both the stream and sealed summary. Do
    # not label the legacy screen epoch as the total decision budget consumed.
    record.write("accounting", outcome.accounting.to_json())
    accounting_failure = _first_record_failure(record, record_errors)
    if accounting_failure is not None:
        outcome = replace(
            outcome,
            record_incomplete=True,
            record_diagnostic=outcome.record_diagnostic or _record_diagnostic(accounting_failure),
        )

    # --- the seal -----------------------------------------------------------
    # Every other writer has stopped above, so nothing is competing with these
    # writes and the record's own failure state is final. The terminal marker is
    # tolerant (it names what the record lost, in the record itself); the outcome
    # goes through the seal path (reserve-backed), and the reserve is released
    # no matter how either went. The outcome OBJECT returns in every case -- the
    # runner prints it to the log -- so a dead volume costs the disk copy of the
    # summary, never the summary.
    if record.failure is not None:
        record.write(
            "record_incomplete",
            {
                "diagnostic": record.failure.sentence,
                "out_of_room": record.failure.out_of_room,
                "bytes_written": record.bytes_written,
                "lines_written": record.lines_written,
                "failures": record.failures,
            },
        )
    record.close()
    seal_error: RecordSinkError | None = None
    try:
        record.seal_write(
            record_root / "outcome.json",
            json.dumps(_outcome_json(outcome), indent=2, sort_keys=True) + "\n",
        )
    except RecordSinkError as error:
        # A failed outcome seal is not a stderr-only note: the disk copy of the
        # summary is part of the archive ``record_incomplete`` describes, so the
        # fact re-enters the outcome below -- the object the runner prints and
        # returns -- rather than stopping at the console (review round 1,
        # R1-F3). ``SessionArmOutcome`` is frozen, so this is a ``replace``.
        seal_error = error
        print(
            f"the episode outcome could not be written to {record_root}: {error.sentence}",
            file=sys.stderr,
        )
    finally:
        record.release_reserve()
    if seal_error is not None:
        # An EARLIER record failure stays the diagnostic when there is one (it
        # is the classified root cause; this is its consequence); the seal
        # failure's own sentence is used only when the record path was clean up
        # to the seal.
        outcome = replace(
            outcome,
            record_incomplete=True,
            record_diagnostic=outcome.record_diagnostic or _record_diagnostic(seal_error),
        )
    return outcome


async def _await_action_tool(
    handle: Any,
    declaration: ActionServerDeclaration,
    record: RecordSink,
    *,
    timeout_s: float = 30.0,
) -> bool:
    """Hold the prompt until the action tool provably exists in the session.

    MCP discovery is asynchronous BY DESIGN: a server deferred past the 250 ms
    startup gate connects on a background continuation and its tools merge on
    settle (``session_factory`` -> ``apply_preload``). The episode's FIRST
    request is the one request that must not race that settle -- it is the
    request whose tool array carries the action tool -- and a session that
    prompts without it answers every model call with "Tool not found: <action
    tool>" (measured: the whole pilot turn failed exactly that way when the
    prompt went out ~10 ms after open). So the arm waits, bounded, and REFUSES
    to prompt when the tool never arrives: absence is a loud, recorded failure,
    never a silent episode that cannot act. The wait is the SDK's typed
    ``Session.wait_for_tools``: the arm no longer hand-rolls the manager +
    live-inventory composition, so this gate and every external caller share
    ONE readiness definition.
    """

    session = handle.session
    command_tool = getattr(declaration, "command_tool_name", None)
    expected = (declaration.tool_name,) + ((command_tool,) if command_tool is not None else ())
    readiness = await session.wait_for_tools(expected, timeout_s=timeout_s)
    present = readiness.status == "ready"
    startup = getattr(session, "mcp_startup", None)
    record.write(
        "mcp_settle",
        {
            "settled": readiness.discovery_settled,
            "readiness_status": readiness.status,
            "action_tool_present": present,
            "configured": list(getattr(startup, "configured", ()) or ()),
            "connected": list(getattr(startup, "connected", ()) or ()),
            "failures": {
                name: str(message)
                for name, message in (getattr(startup, "failures", None) or {}).items()
            },
        },
    )
    return present


def _cleanup_forces_rescue(plan: CleanupPlan, receipts: Sequence[Any]) -> bool:
    """Whether cleanup leaves the worker unconfirmed: the runner's own rule.

    ``aggregate_cleanup`` requires exactly one receipt per declared action and
    only aggregates ``succeeded``/``not_needed`` as clean; an empty or
    incomplete receipt set therefore forces the rescue path, exactly as the
    runner's ``_run_cleanup`` does (which mints incomplete receipts for a dead
    worker so this same aggregation turns red rather than reading as success).
    """

    if not receipts:
        return True
    try:
        return bool(aggregate_cleanup(plan, tuple(receipts)).rescue_required)
    except ValueError:
        return True


#: The bound for each bounded RE-QUERY of the owning receipt while the host is
#: RETAINED on unverified owned work. The canonical task is either live (the
#: call waits on it, so the loop cannot spin) or settled (the call returns
#: quickly and the pause below paces the loop).
_OWNED_REJOIN_TIMEOUT_S = 5.0

#: Pause between retained-join attempts once an attempt returned WITHOUT
#: waiting a real interval. A settled canonical (cancelled, hook-failed) is
#: never recreated, so re-asking cannot change its answer -- the hold is a
#: lifetime guarantee for the scopes it keeps alive, not a retry loop, and
#: the pause is what keeps it from spinning (review round 4 rejected the
#: elapsed-time classifier that used to END the hold instead).
_OWNED_REJOIN_PACE_S = 5.0


async def _hold_retained_join(
    handle: Any,
    record: Any,
    owner_status: Any,
    *,
    first_result: Any,
    record_errors: list[BaseException],
    bridge: Any,
) -> Any:
    """Hold the host until owned work is a VERIFIED join; return only complete.

    THE ONE PLACE THE RETENTION CONTRACT LIVES (R2, review rounds 3-4; used by
    the normal close-out AND the failure path so the two cannot drift). Every
    state that is not ``complete`` -- a None/raised first join, cancelled or
    hook-failed settled canonicals, ``complete=False`` with pending jobs -- is
    RETAINED here: the caller's context, bridge, RecordSink, subscriber,
    socket and owner-FD stay alive, no final seal or terminal status is
    written, and the loop re-asks the PUBLIC bounded join (paced when an
    attempt returns without waiting) until it completes. A settled canonical
    is terminal and is NEVER recreated or re-admitted: the loop's only job is
    to keep the scopes alive and keep asking, and the caller proceeds only
    when a receipt proves the join happened. Cancellation does not outrank
    retention: ``CancelledError`` is a BaseException and is caught here like
    any other join failure -- a cancelling host is not a verdict about owned
    work.
    """
    if first_result is not None and first_result.complete:
        return first_result
    provisional_receipt = (
        {
            "pending_job_ids": list(first_result.pending_job_ids),
            "errors": list(first_result.errors)[:4],
            "elapsed_ms": first_result.elapsed_ms,
        }
        if first_result is not None
        else {
            "pending_job_ids": [],
            "errors": ["the first bounded join returned no receipt"],
            "elapsed_ms": None,
        }
    )
    try:
        record.write(
            "provisional",
            {
                "reason": "owned work unverified; holding the host until "
                "the canonical disposal joins",
                **provisional_receipt,
                "steps": bridge.steps,
            },
        )
    except BaseException as error:  # noqa: BLE001 - the join outranks the record
        if not record_errors:
            record_errors.append(error)
    if owner_status is not None:
        try:
            owner_status.phase(
                "provisional",
                detail="owned work unverified; host retained until the join",
                receipt=provisional_receipt,
            )
        except BaseException as error:  # noqa: BLE001 - observation is not disposition
            # A status writer is advisory, like RecordSink. Losing either must
            # never unwind the owner before the public join proves cleanup.
            if not record_errors:
                record_errors.append(error)
    rejoin_error_recorded = False
    while True:
        pause = _OWNED_REJOIN_PACE_S
        try:
            refreshed = await handle.session.shutdown_owned_work(
                "episode-turn-complete", timeout_s=_OWNED_REJOIN_TIMEOUT_S
            )
            if refreshed is not None and refreshed.complete:
                return refreshed
        except BaseException as error:  # noqa: BLE001 - keep joining
            if not rejoin_error_recorded:
                rejoin_error_recorded = True
                try:
                    record.write(
                        "error",
                        {
                            "scope": "shutdown-rejoin",
                            "diagnostic": f"{type(error).__name__}: {error}",
                        },
                    )
                except BaseException:  # noqa: BLE001 - the join outranks the record
                    pass
            pause = _OWNED_REJOIN_TIMEOUT_S
        try:
            await asyncio.sleep(pause)
        except BaseException:  # noqa: BLE001 - cancellation is not a verified disposition
            pass


async def _bounded_close(handle: EpisodeSession, timeout_s: float) -> bool:
    """Exit the session's context under a BOUND; True when it joined and returned.

    WHY THIS EXISTS (R2, review round 1). ``handle.aclose()`` runs the SDK
    context exit, which JOINS the canonical disposal -- the same cleanup
    ``shutdown_owned_work`` joins. After an incomplete shutdown that join used
    to be awaited with no bound, so a stuck cleanup hung the whole close-out
    (measured: still pending at .03 s against a held hook). Here the exit is
    awaited inside ``asyncio.wait``: when it completes, the join is verified;
    when the bound fires the exit is CANCELLED and abandoned -- safely,
    because ``dispose`` joins the canonical task under its own shield, so
    cancelling THIS waiter never cancels the shared cleanup.

    WHAT RETENTION MEANS, EXACTLY (architect note, 2026-10-12). Within a LIVE
    process the canonical cleanup keeps running and stays joinable by a later
    in-process entrant; the waiter cancellation only drops THIS join attempt.
    The CLI, however, returns through ``asyncio.run`` in ``run_episode``,
    which CANCELS pending tasks at teardown -- so nothing here may claim the
    owned task survives process exit, and no receipt may read as completed
    cleanup. The DURABLE retention across the caller's exit is the rescue
    DESCRIPTOR plus the TTL/outer-supervisor story, never the in-process
    task; see ``_close_adapter_session`` for the no-release gate that pairs
    with it. Deliberately NOT ``asyncio.wait_for``: ``wait_for`` waits
    indefinitely for the cancelled coroutine to actually finish, which is
    exactly the unbounded re-entry this bound exists to prevent.
    """

    exit_task = asyncio.ensure_future(handle.aclose())
    done, _pending = await asyncio.wait({exit_task}, timeout=timeout_s)
    if exit_task in done:
        failure = exit_task.exception()
        if failure is not None:
            raise failure
        return True
    exit_task.cancel()
    return False


def _flush_request_observation(
    record: RecordSink, handle: EpisodeSession, *, close_joined: bool | None = None
) -> None:
    """Serialize the queued request-final rows and price them ONCE.

    THE TWO MONEY FIGURES, kept separate (blueprint §2; ``cost_summary`` is
    the ONE canonical pricer -- no second ledger): ``recorded_usd`` is known
    charged money, which since the wire seam stamps ``estimated_usd_cost``
    (``model.costs.stamp_record_estimate``) means a provider receipt OR a
    record-time table estimate -- the two are both durable money and
    ``cost_summary`` counts them in its ``recorded_only`` mode on purpose, so
    on a direct route this field is the stamp's number, not the provider's
    invoice. ``usd_cost is None`` on the usage, and the ``usage_coverage``
    label on the row, are what still say "estimate, not a bill";
    ``estimated_usd`` is the same canonical table projection across ALL rows,
    including ones no stamp reached, so it can exceed ``recorded_usd`` and is
    the figure that never hides an unpriced row.
    ``missing_usage_request_ids`` names rows where NO usage
    frame arrived: unknown, NEVER a priced zero. Cache read/write and
    reasoning ride inside the usage buckets the canonical pricer already
    separates; nothing here re-adds them to input/output.

    INVOICE COVERAGE IS CONSERVATIVE BY CONSTRUCTION (R1, review round 1).
    The observer reports LOGICAL-REQUEST finals, and a final's
    ``usage_coverage == "reported_final"`` covers only the LAST attempt's
    receipt: a retry that billed an earlier attempt is not reconciled here
    (measured: a two-attempt request billed .03 + .12 while the deduplicated
    final recorded .12 with coverage "reported_final"). So
    ``recorded_is_lower_bound`` is TRUE whenever any rows were observed --
    the recorded total may understate the bill -- and it flips False only
    under a future invoice-wide reconciliation, never from the per-request
    coverage label alone. ``invoice_coverage`` names the coverage actually
    held (``logical_final_only``).
    """

    from local_operator.model.costs import cost_summary

    rows = handle.request_rows
    usages = handle.request_usages
    recorded_usd, recorded_unknown = cost_summary(usages, recorded_only=True)
    estimated_usd, estimated_unknown = cost_summary(usages, recorded_only=False)
    purposes: dict[str, int] = {}
    coverage_counts: dict[str, int] = {}
    missing_usage_request_ids: list[str] = []
    for row in rows:
        purpose = str(row.get("purpose") or "unknown")
        purposes[purpose] = purposes.get(purpose, 0) + 1
        coverage = str(row.get("usage_coverage") or "missing")
        coverage_counts[coverage] = coverage_counts.get(coverage, 0) + 1
        if row.get("usage") is None:
            missing_usage_request_ids.append(str(row.get("request_id") or ""))
    # The completion verifier's share, beside the whole-tree totals it is
    # already part of (its rows are this tree's; nothing is excluded above).
    # Present only when a verifier made requests, so an arm without one
    # writes today's row byte for byte.
    #
    # The subset comes from ``_verifier_request_rows`` -- the same selector the
    # ``accounting`` snapshot counts, so the two figures are one reading. With
    # the verifier off it selects nothing and no ``verifier`` key is added to a
    # record that is otherwise byte-identical.
    verifier_share: dict[str, Any] = {}
    verifier_rows = _verifier_request_rows(handle)
    if verifier_rows:
        from local_operator.harness.types import Usage

        verifier_usages = [
            Usage.model_validate(row["usage"]) for row in verifier_rows if row.get("usage")
        ]
        v_recorded, v_recorded_unknown = cost_summary(verifier_usages, recorded_only=True)
        v_estimated, v_estimated_unknown = cost_summary(verifier_usages, recorded_only=False)
        verifier_share["verifier"] = {
            "count": len(verifier_rows),
            "job_ids": sorted({str(row.get("job_id")) for row in verifier_rows}),
            "recorded_usd": v_recorded,
            "recorded_unknown": v_recorded_unknown,
            "estimated_usd": v_estimated,
            "estimated_unknown": v_estimated_unknown,
        }
    record.write(
        "requests",
        {
            **verifier_share,
            "count": len(rows),
            "purpose_counts": purposes,
            "usage_coverage_counts": coverage_counts,
            "rows": rows,
            "missing_usage_request_ids": missing_usage_request_ids,
            "recorded_usd": recorded_usd,
            "recorded_unknown": recorded_unknown,
            "recorded_is_lower_bound": bool(rows) or bool(recorded_unknown),
            "invoice_coverage": "logical_final_only",
            "estimated_usd": estimated_usd,
            "estimated_unknown": estimated_unknown,
            # PROVISIONAL ACCOUNTING (R2 acceptance): when the session's close
            # did not join, final rows can still arrive and this snapshot is
            # explicitly NOT a sealed complete account -- the flag says which
            # it is. ``None`` keeps the legacy callers' shape.
            "close_joined": close_joined,
        },
    )


def _on_event(record: RecordSink, bridge: ActionBridge, event: AgentEvent) -> None:
    """One sink for the whole session stream: record it, fold it, count it."""

    bridge.fold(event)
    record.write("agent_event", {"event": printable_event(event)})


def _arm_completion_verifier(
    *,
    bridge: ActionBridge,
    handle: EpisodeSession,
    record: RecordSink,
    config: Any,
    wall_remaining: Callable[[], float | None] | None,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    """Wire the completion verifier into this episode; return its state.

    Called once, after the session opened (the verifier is that session's
    child, launched through ``Session.verify_completion`` -- the generic
    primitive, not an OSWorld hook) and before the first prompt. The ONLY
    episode-specific piece is the host tool: a lock-free ``inspect_command``
    (``evaluation/completion_verifier.py``) gated on the bridge's verification
    window. The verifier is told the reset instruction the worker saw
    (``bridge.instruction``), the worker's claim and the last observation's
    text -- never adapter or evaluator fields, which the bridge does not hold.

    A target without the command capability gets NO verifier: the check could
    not see a remote deliverable, so it would be a cost with no reach. That is
    recorded once as ``verifier_skipped`` rather than left implicit.
    """

    from local_operator.evaluation.completion_verifier import (
        VerifierInspector,
        verifier_envelope_s,
    )
    from local_operator.harness.verifier import CANCEL_JOIN_S

    state: dict[str, Any] = {
        "config": config.stamp(),
        "verdicts": [],
        "transcripts": {},
        "readonly_enforcement": None,
        "skipped": [],
    }
    record.write("completion_verifier", config.stamp())
    # Armed from here on, including the no-capability early return below: the
    # verifier subset is now IDENTIFIED (possibly empty), which is what turns
    # ``accounting.verifier_requests`` from unknown into a count.
    handle.verifier_armed = True
    run_command = bridge.run_command
    if run_command is None:
        record.write("verifier_skipped", {"round": None, "reason": "no-command-capability"})
        state["skipped"].append({"round": None, "reason": "no-command-capability"})
        return state

    current_job: dict[str, str | None] = {"id": None}
    inspector = VerifierInspector(
        run_command=run_command,
        window=lambda: bridge.verification_round,
        record_event=record.write,
        job_id=lambda: current_job["id"],
    )

    def record_event(kind: str, payload: dict[str, Any]) -> None:
        if kind == "verifier_skipped":
            state["skipped"].append(
                {"round": payload.get("round"), "reason": payload.get("reason")}
            )
        record.write(kind, payload)

    async def verify(claim: FinishAction, pending: Observation, round_: int) -> Any:
        mode = await inspector.ensure_mode()
        state["readonly_enforcement"] = mode
        current_job["id"] = None

        def started(info: dict[str, Any]) -> None:
            current_job["id"] = info.get("job_id")
            if info.get("job_id"):
                # The cost share's selector (``_flush_request_observation``).
                handle.verifier_job_ids.add(str(info["job_id"]))
            record.write(
                "verifier_started", {"round": round_, **info, "readonly_enforcement": mode}
            )

        observation_text = (
            pending.text if pending.text and pending.text != bridge.instruction else None
        )
        # The verification's hard deadline: ``verify_completion`` returns by
        # its own start + wall + cancel join, and every guest read is clipped
        # to settle by this one (taken earlier, so no later than that).
        inspector.begin(time.monotonic() + float(config.wall_s) + CANCEL_JOIN_S)
        cancelled = False
        try:
            from local_operator.evaluation.evidence.projection import frame_images
            from local_operator.harness.verifier_evidence import (
                VerifierEvidence,
                VerifierEvidenceItem,
            )

            # Use the published observation only: no task/evaluator metadata and
            # no remote file reader. A missing root cannot silently lose frames.
            typed = None
            if artifact_root is not None:
                try:
                    images = frame_images(artifact_root, pending.frames)
                    typed = VerifierEvidence(
                        items=tuple(
                            VerifierEvidenceItem(f"frame:{frame.frame_id}", image)
                            for frame, image in zip(pending.frames, images, strict=True)
                        )
                        + (
                            (
                                VerifierEvidenceItem(
                                    "observation:text", TextContent(text=observation_text)
                                ),
                            )
                            if observation_text
                            else ()
                        ),
                        required_modalities=frozenset({"image"}) if pending.frames else frozenset(),
                    )
                except Exception as error:  # unreadable evidence is not task success
                    record.write(
                        "verifier_evidence_unavailable",
                        {"round": round_, "error": type(error).__name__},
                    )
                    # The generic missing-required-media refusal still flows
                    # through the normal verdict/state recording below.
                    typed = VerifierEvidence(required_modalities=frozenset({"image"}))
            inspector.evidence = typed
            verdict = await handle.session.verify_completion(
                request=bridge.instruction,
                claim=f"status: {claim.status}\nreason: {claim.reason}",
                observation=observation_text,
                **({"typed_evidence": typed} if typed is not None else {}),
                host_tools=[inspector.tool()],
                limits=config.limits(),
                on_started=started,
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            # Before the worker resumes (the bridge still holds its lock): a
            # read the cap abandoned is still running on the guest, and is
            # awaited, never cancelled -- a cancelled adapter RPC poisons the
            # session (live ``t31v-t003``: the worker's next command failed).
            await inspector.drain()
            # In audit mode, sweep once for unexpected file modifications across
            # the whole verification round rather than after every inspect call.
            # Skip when unwinding from cancellation so teardown never launches a
            # fresh guest RPC; if cancelled mid-sweep, drain the shielded RPC
            # before propagating so ``_inflight`` stays quiescent.
            if not cancelled:
                try:
                    await inspector.finalize_round(round_)
                except BaseException:
                    await inspector.drain()
                    raise
        state["verdicts"].append(
            {
                "round": round_,
                "status": verdict.status,
                "ended_by": verdict.ended_by,
                "job_id": verdict.job_id,
                "requests": verdict.requests,
                "commands": verdict.commands,
                "disposition": verdict_disposition(verdict.status),
            }
        )
        if verdict.job_id and verdict.transcript_dir:
            state["transcripts"][verdict.job_id] = verdict.transcript_dir
        return verdict

    bridge.verifier = verify
    bridge.verifier_rounds = config.rounds
    bridge.verifier_envelope_s = verifier_envelope_s(config.wall_s)
    bridge.wall_remaining = wall_remaining
    bridge.record_event = record_event
    return state


def _copy_verifier_transcripts(
    record_root: Path, state: dict[str, Any], record: RecordSink
) -> None:
    """Copy each verifier child's transcript into the bundle as ``verifier/<job>.jsonl``.

    The child's session directory lives in the episode's config store, which
    is scratch; the bundle is what a reader keeps, and a verdict without the
    reasoning behind it cannot be audited. A failed copy is recorded, never
    raised: the episode's own outcome must not depend on it.
    """

    import shutil

    copied: dict[str, str] = {}
    for job_id, directory in sorted(state.get("transcripts", {}).items()):
        source = Path(directory) / "transcript.jsonl"
        target = record_root / "verifier" / f"{job_id}.jsonl"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied[job_id] = str(target.relative_to(record_root))
        except OSError as error:
            record.write(
                "error",
                {
                    "scope": "verifier_transcript",
                    "job_id": job_id,
                    "diagnostic": f"{type(error).__name__}: {error}",
                },
            )
    state["bundle_transcripts"] = copied


def _verifier_summary(state: dict[str, Any] | None) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        "config": state.get("config"),
        "readonly_enforcement": state.get("readonly_enforcement"),
        "verdicts": list(state.get("verdicts", ())),
        "skipped": list(state.get("skipped", ())),
        "transcripts": dict(state.get("bundle_transcripts", {})),
    }


def _make_run_command(
    adapter_session: Any, episode_id: str
) -> Callable[[str, float], Awaitable[Any]]:
    """Keep target execution inside the supervised, keyed RPC boundary."""
    from local_operator.evaluation.adapters.api import RunCommandParams

    async def run(command: str, timeout_s: float) -> Any:
        return await adapter_session.run_command(
            RunCommandParams(
                operation_id=f"command-{uuid.uuid4().hex}",
                episode_id=episode_id,
                command=command,
                timeout_s=timeout_s,
                max_output_bytes=64 * 1024,
            ),
            # Leave the target time to stop the child and serialize its result,
            # AND to answer a lost reply. The OSWorld adapter bounds its own
            # wait at ``timeout_s + 10`` wall-clock and then probes liveness
            # before deciding between an unknown-outcome answer and the
            # poisoning error. A reply lost EARLY (a dropped connection) may
            # probe until that same ``+ 10`` instant, and one lost AT it gets a
            # single probe window, so either way the call ends within
            # ``+ 10`` plus one probe (worst case ~4 s); at ``+ 15`` that answer would
            # land within ~1 s of this deadline, and a deadline that fires first
            # tears the RPC channel down -- losing the episode the probe exists
            # to keep. ``+ 20`` leaves ~6 s of scheduling margin. Named
            # (``COMMAND_RPC_MARGIN_S``) because the action server's MCP request
            # timeout is derived from it and must stay outside it.
            timeout=timeout_s + COMMAND_RPC_MARGIN_S,
        )

    return run


def _make_execute(
    adapter_session: VerifiedAdapterSession, config: EpisodeConfig, record: RecordSink
) -> ExecuteBatch:
    """The execution seam: one batch, with the runner's read-back recovery.

    Copied in ORDER from ``EpisodeRunner._execute_with_observation_recovery``,
    which is the one place the contract "retry only what the adapter declared
    committed" is implemented; the two must not drift, so this mirrors its
    attempt loop, its fresh operation ids, and its decision that any other
    failure propagates.
    """

    async def execute(batch: ActionBatch) -> Any:
        from local_operator.evaluation.runner.episode import _adapter_batch_id

        operation_id = f"exec-{uuid.uuid4().hex[:12]}"
        params = ExecuteParams(
            operation_id=operation_id,
            action_batch=batch,
            action_batch_id=_adapter_batch_id(batch),
        )
        attempts = max(0, config.observation_retry_attempts)
        for attempt in range(attempts + 1):
            try:
                if attempt == 0:
                    if config.execution_overhead_seconds_per_action:
                        return await adapter_session.execute(
                            params,
                            timeout=config.step_timeout,
                            execution_overhead_seconds_per_action=(
                                config.execution_overhead_seconds_per_action
                            ),
                        )
                    return await adapter_session.execute(params, timeout=config.step_timeout)
                return await adapter_session.resume_observation(
                    params.model_copy(update={"operation_id": f"{operation_id}-obs{attempt}"}),
                    timeout=config.step_timeout,
                )
            except Exception as error:
                # COMMITTED-ONLY, mirroring ``episode._execute_with_observation_recovery``:
                # the recovery here is ``resume_observation``, which resumes a
                # batch the adapter declared COMMITTED. A pre-dispatch refusal is
                # handled at the bridge's read-only re-bind instead.
                if attempt == attempts or not _observation_phase_failure(error):
                    raise
                record.write(
                    "observation_retry",
                    {
                        "attempt": attempt + 1,
                        "attempts": attempts,
                        "detail": str(error)[:500],
                    },
                )
                await asyncio.sleep(config.observation_retry_delay)

    return execute


def _make_recover(
    adapter_session: VerifiedAdapterSession, config: EpisodeConfig, episode_id: str
) -> RecoverObservation:
    """The re-bind seam: ONE bounded read of the environment's current state.

    WHY ONE, AND WHY THIS CALL. The bridge calls this only after an execute
    failure that is RE-BINDABLE -- the committed read-back class
    (``phase == "observation"``: the batch applied, only the read-back lost) or
    a pre-dispatch refusal (``invalid_state``: nothing applied) -- and whose
    configured read-back retries have already run out, so this is NOT a retry
    of that read-back (raising those is a comparability-affecting change, see
    INFRA.md) but a read through the read-only ``observe`` method every adapter
    already answers (``reset_start`` reads observation zero through it). Its
    default returns the last accepted snapshot, preserving existing committed
    and refusal recovery. ONLY a declared not-applied recovery opts into
    ``fresh=True``: a live capture whose exact-next sequence and content are
    validated/adopted by the supervisor, without an action or receipt. It
    re-establishes what the bridge lost: a current observation the token can
    be re-armed with. When it cannot -- the environment is still unable to
    answer, or the read is refused -- the bridge ends the episode with the
    wedge reason instead of leaving the model to spin (see
    ``ActionBridge._end_wedged``).

    THE BOUND AND ITS COST. Exactly one call per failed batch, none at all on
    the healthy path; the call carries the same ``step_timeout`` every other
    environment call in this arm carries, plus the RPC layer's 1 s cancel
    grace (181 s of wall in the campaign's config: the 180 s budget + the 1 s
    grace), so the added worst case is one step-timeout plus its cancel grace
    on a run that would otherwise have died anyway.
    """

    async def recover(*, fresh: bool = False) -> Observation:
        result = await adapter_session.observe(
            ObserveParams(episode_id=episode_id, fresh=fresh), timeout=config.step_timeout
        )
        return result.observation

    return recover


def _make_ask(
    adapter_session: VerifiedAdapterSession, config: EpisodeConfig, answer_owner: str
) -> Callable[[ActionBatch], Awaitable[AskUserExchangeResult | None]] | None:
    """The ask seam, adapter-owned answers only (the pilot arm's posture).

    Returns the CANONICAL ``AskUserExchangeResult`` (R4, review round 1): the
    public receipt -- ask_id, request digest, accepted/declined, public answer
    -- crosses to the bridge so it can ride the native tool result's content.
    Returning only ``result.answer`` (the old shape) threw the receipt away at
    this very boundary, and the MCP forwarding layer drops ``details``, so the
    next root request could never see it. One exchange RPC, unchanged.
    """

    if answer_owner != "adapter":
        # Host-owned answers need a responder surface the pilot arm does not
        # carry; refusing here turns a silent "the model asked and nobody could
        # answer" into a named precondition. The reply-channel arm is the one
        # that answers these today.
        return None

    async def ask(batch: ActionBatch) -> AskUserExchangeResult:
        from local_operator.evaluation.runner.episode import _ask_prompt

        ask_id, prompt = _ask_prompt(batch)
        begin = AskUserExchangeParams(
            operation_id=f"ask-begin-{ask_id}",
            episode_id=batch.episode_id,
            ask_id=ask_id,
            prompt=prompt,
        )
        adapter_session.begin_ask(begin)
        result = await adapter_session.finish_ask(begin, timeout=config.step_timeout)
        return result

    return ask


def _refuse_undeclared_disclosed_infra(
    spec: EpisodeSpec, selector: Any, requirements: RequirementsResult
) -> None:
    """Refuse a disclosed infra value the adapter build does not understand.

    Same rule as the runner's (``EpisodeRunner._refuse_undeclared_disclosed_infra``):
    an override the adapter would silently drop is worse than a failed episode,
    because the record would then disagree with the run.
    """

    from local_operator.evaluation.runner.episode import _DISCLOSED_INFRA_VALUES

    declared = {requirement.name for requirement in requirements.requirements}
    supplied = {value.name for value in spec.infra_values}
    undeclared = sorted((supplied & _DISCLOSED_INFRA_VALUES) - declared)
    if undeclared:
        raise UndeclaredDisclosedInfra(
            f"adapter {selector.adapter_id!r} version {selector.version!r} does not "
            f"declare {undeclared}, so the value would be silently ignored while the "
            "recorded run showed it applied; rebuild the adapter workspace and selector, "
            "or drop the value"
        )


def _disclosed_infra_stamp(spec: EpisodeSpec) -> dict[str, str]:
    """The disclosed infra overrides this episode ran under, for its own record.

    WHY THIS ARM STAMPS THEM ITSELF. The launcher discloses these overrides in
    ``EpisodeSpec.metadata``, and the only thing that ever sealed that mapping
    is the reply arm's ``EvidenceManifest``. This arm builds no manifest, so a
    session record could not show that, say, a declared ``EVALUATOR_TOOL_PATH``
    was in effect: two session runs of one task, one scored with the
    evaluator's host tools reachable and one without, were evidence-identical
    (found reading a real session-arm record on PR #4236). That is the same
    pooling hazard the ``progress_guards`` row closes for the guard policy.

    Derived from ``spec.infra_values`` -- the tuple ``prepare`` was actually
    handed and ``_refuse_undeclared_disclosed_infra`` actually gated -- rather
    than from ``spec.metadata``, so a direct caller that never stamped metadata
    is still recorded truthfully. Keyed through
    ``DISCLOSED_INFRA_METADATA_KEYS``, the ONE table the gate and the reply
    arm's manifest stamp both derive from, so a session record and a reply
    bundle name the same override identically and a value added to that table
    is disclosed here without a second list to forget.

    Only supplied overrides appear, as in the manifest: an absent key means the
    hash-pinned task file plus the documented default decided the value. The
    mapping is written even when empty, so "no override" is a stated fact and
    not a missing field a reader has to interpret. As with the manifest, this
    is what was REQUESTED; it is honest because the gate refuses any of these
    values an adapter build does not declare, before ``prepare``.
    """

    from local_operator.evaluation.runner.episode import DISCLOSED_INFRA_METADATA_KEYS

    return {
        DISCLOSED_INFRA_METADATA_KEYS[value.name]: value.value
        for value in spec.infra_values
        if value.name in DISCLOSED_INFRA_METADATA_KEYS
    }


def _persist_descriptor(
    *,
    config: EpisodeConfig,
    spec: EpisodeSpec,
    selector: Any,
    handshake: Handshake,
    plan: CleanupPlan,
) -> RescueDescriptor:
    """Persist the rescue descriptor exactly as the runner does, twice."""

    descriptor = RescueDescriptor(
        schema_version=ADAPTER_SCHEMA_VERSION,
        selector=selector,
        handshake=handshake,
        episode_id=spec.episode_id,
        cleanup_plan=plan,
        secret_refs=spec.secret_refs,
        infra_values=spec.infra_values,
        artifact_root=str(config.artifact_root),
    )
    persist_rescue(config.rescue_root, descriptor)
    return descriptor


async def _settle_descriptor_after_cleanup(
    *,
    rescue_required: bool,
    descriptor: RescueDescriptor | None,
    config: EpisodeConfig,
    secrets: Sequence[ResolvedSecret],
    rescue: Any,
) -> bool | None:
    """Rescue or retire the descriptor once cleanup's receipts are known.

    The ONE statement of the session arm's post-cleanup rule, mirroring the
    reply arm's ``EpisodeRunner._close_out``:

    - cleanup left anything unconfirmed -> the descriptor is KEPT and handed to
      rescue, which retires it only on a complete aggregate (an incomplete
      rescue leaves it in the inbox for ``rescue_sweep``);
    - every declared action confirmed on the live session -> this episode owns
      nothing any more, so the descriptor leaves the inbox. Only this branch
      holds that confirmation; nothing is discarded on hope.

    Returns ``rescue_complete`` (``None`` when no rescue ran). Callers must
    reach this ONLY after cleanup actually ran: a retained (unverified) join
    releases nothing and keeps its descriptor without consulting this.
    """

    if descriptor is None:
        return None
    if rescue_required:
        return await _attempt_rescue(
            descriptor=descriptor, config=config, secrets=secrets, rescue=rescue
        )
    _discard_descriptor(config)
    return None


def _discard_descriptor(config: EpisodeConfig) -> None:
    try:
        discard_rescue(config.rescue_root)
    except OSError:
        pass


async def _attempt_rescue(
    *,
    descriptor: RescueDescriptor,
    config: EpisodeConfig,
    secrets: Sequence[ResolvedSecret],
    rescue: Any,
) -> bool:
    try:
        aggregate = await rescue(descriptor, secrets=tuple(secrets))
    except BaseException:
        return False
    complete = bool(aggregate.complete)
    if complete:
        _discard_descriptor(config)
    return complete


async def _close_adapter_session(
    adapter_session: VerifiedAdapterSession | None,
    supervisor: Any,
    spec: EpisodeSpec,
    config: EpisodeConfig,
    rescue_required: bool,
    *,
    retain_resources: bool = False,
) -> None:
    """Mirror ``EpisodeRunner._close_session``: close, then terminate.

    THE RETENTION GATE (R2): with ``retain_resources`` set (owned work
    unverified), NOTHING is released -- no ``close_session`` RPC and no
    supervisor terminate. The adapter close would tear the session down
    under possibly-live owned calls, and the terminate kills the local
    worker process out from under a cleanup that may still be using it. The
    worker process is self-reaping in the long run (when this caller exits,
    its owner-fd EOF ends it -- the same rescue invariant used when a parent
    dies unexpectedly), and the DURABLE retention is the rescue descriptor
    plus the TTL schedule: a fresh verified join, or a separately authorized
    supervisor teardown, precedes any release. This is a caller-side
    disposition only -- it neither claims the in-process cleanup completed
    nor that it survived the caller's exit.
    """

    if retain_resources:
        return
    if adapter_session is not None and not rescue_required:
        try:
            await adapter_session.close(
                CloseParams(
                    operation_id=f"close-{spec.episode_id}",
                    episode_id=spec.episode_id,
                ),
                timeout=config.cleanup_timeout,
            )
        except BaseException:
            pass
    if supervisor is not None:
        try:
            await supervisor.terminate()
        except BaseException:
            pass


def _outcome_json(outcome: SessionArmOutcome) -> dict[str, Any]:
    score = outcome.score
    score_payload: Any = None
    if score is not None:
        score_payload = score.model_dump(mode="json") if hasattr(score, "model_dump") else score
    return {
        "arm": SESSION_ARM_ID,
        "status": outcome.status,
        "episode_id": outcome.episode_id,
        "record_root": str(outcome.record_root) if outcome.record_root else None,
        "score": score_payload,
        "steps": outcome.steps,
        "attempted_groups": outcome.attempted_groups,
        "accounting": outcome.accounting.to_json(),
        "progress_guards": dict(outcome.progress_guards),
        "terminal_reason": outcome.terminal_reason,
        "diagnostic": outcome.diagnostic,
        "rescue_required": outcome.rescue_required,
        "rescue_complete": outcome.rescue_complete,
        "record_incomplete": outcome.record_incomplete,
        "record_diagnostic": outcome.record_diagnostic,
        "tool_names": list(outcome.tool_names),
        "resolved_sources": {name: str(path) for name, path in outcome.resolved_sources.items()},
        "duration_ms": outcome.duration_ms,
        # Only an arm that ran with a verifier carries the key (rounds=0 is
        # today's outcome, byte for byte).
        **(
            {"completion_verifier": dict(outcome.completion_verifier)}
            if outcome.completion_verifier is not None
            else {}
        ),
    }
