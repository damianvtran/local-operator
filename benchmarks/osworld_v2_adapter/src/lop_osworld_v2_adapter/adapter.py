"""OSWorldV2Adapter: the ten-method EvaluationAdapter surface.

State the adapter holds per episode: the ``TaskDescriptor`` (from a Tier-1
static parse), the ``ProvisioningPlan`` and ``CleanupRefs`` (minted in
``prepare``), the infra values the host supplied, and — after ``reset_start``
— the live ``EnvironmentProvider`` and the cached current observation.

Method contract notes (each is the load-bearing decision a future reader would
otherwise "simplify" away):

- ``prepare`` creates NOTHING. The runner's two-stage rescue persistence
  (episode.py:289-292) depends on it: a resource allocated in ``prepare``
  exists before the descriptor naming it is durable, and leaks. So
  ``prepare`` resolves a pure plan and returns the cleanup plan; the provider
  is not even constructed here.
- ``reset_start`` is the side-effect boundary. It injects infra env values,
  constructs the provider, allocates, and captures observation 0. The
  descriptor naming the instance tag is already durable by now.
- ``score`` returns a SCORED artifact or raises. Never ``unscored``, never 0.0
  for "could not evaluate".
- ``cleanup`` reports ``succeeded`` ONLY after the provider confirms the
  terminal state; an unconfirmed terminate is ``attempted``, which
  ``aggregate_cleanup`` correctly treats as rescue-required.
- ``begin_rescue`` rebuilds refs from the descriptor's resource_refs alone —
  the worker has never run prepare.

INFEASIBLE-TASK EXCLUSION: the runner returns on a ``finish`` batch WITHOUT
calling ``execute`` (episode.py:531-534), so the adapter never sees the
terminal action and cannot push ``DONE``/``FAIL`` into OSWorld's
``action_history``, which ``evaluate()`` reads to score ``infeasible`` tasks.
An agent that correctly declares such a task infeasible would score 0. The
adapter therefore EXCLUDES infeasible tasks rather than fabricate a FAIL the
agent never sent — that would be score fraud. See README.md "Known scope
limitations".
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import os
import re
import time
from importlib.metadata import distribution
from pathlib import Path
from typing import Any, Callable, cast

from lop_osworld_v2_adapter import actions
from lop_osworld_v2_adapter import cleanup as cleanup_mod
from lop_osworld_v2_adapter import diagnostics, provisioning
from lop_osworld_v2_adapter import requirements as requirements_mod
from lop_osworld_v2_adapter import scorer_preflight, scoring, taskfile, vendor_bridge
from lop_osworld_v2_adapter.observation import ObservationBuilder
from lop_osworld_v2_adapter.providers.base import (
    EnvironmentProvider,
    GuestServerRecovered,
    InstructionUnavailable,
)

from local_operator.evaluation.adapters.api import (
    ADAPTER_SCHEMA_VERSION,
    AckResult,
    ActionNotAppliedError,
    AdapterCapabilities,
    AdapterMetadata,
    AskUserExchangeParams,
    AskUserExchangeResult,
    BeginRescueParams,
    CleanupOutcome,
    CleanupParams,
    CleanupResult,
    CloseParams,
    ExecuteParams,
    ExecuteResult,
    ExecutionReceipt,
    InspectRequirementsParams,
    ObservationPhaseError,
    ObservationResult,
    ObserveParams,
    PrepareParams,
    PrepareResult,
    ProbeParams,
    ProbeResult,
    RequirementsResult,
    ResetStartParams,
    ResolvedSecret,
    RunCommandParams,
    RunCommandResult,
    ScopedInfraValue,
    ScoreParams,
    ScoreResult,
)
from local_operator.evaluation.adapters.discovery import (
    AdapterDiscoveryError,
    distribution_digest,
)

_DISTRIBUTION = "lop-osworld-v2-adapter"
_ADAPTER_ID = "osworld-v2"
# This literal is HALF of the adapter's version and must move with
# ``pyproject.toml``'s ``version`` in the same change. It is what
# ``AdapterMetadata.version`` reports, and ``Handshake._repeat_exact_pins``
# compares that against the selector's ``version``, which the selector script
# reads from the installed wheel's metadata -- so a wheel built from a bumped
# pyproject with this literal left behind reports the OLD version and every
# launch dies at hello with "handshake does not repeat the exact adapter
# selection", naming no field. (schema_version below is tracked from the
# harness constant for the same reason; this one cannot be, because the adapter
# declares its own distribution version.)
_VERSION = "0.1.3"
_ENTRY_POINT = "lop_osworld_v2_adapter:create"
_ACTION_SETTLE_POLICY = "OSWORLD_ACTION_SETTLE_POLICY"
_SETTLE_POLICIES = frozenset({"throughput", "paper"})
#: The guest-side deadline one ``probe`` gives the control server's liveness
#: endpoint (``providers.aws._LIVENESS_PATH``: ``/platform``, no desktop work).
#: ``requests`` applies a SCALAR timeout to the connect phase and the read
#: phase SEPARATELY, so the adapter's own worst case is roughly twice this
#: value; 4.0 is chosen so that worst case (~8 s) stays inside the harness's
#: probe deadline (``AMBIGUOUS_PROBE_TIMEOUT_S`` = 10 s, plus the RPC layer's
#: 1 s cancel grace) with margin -- a dead guest should be ANSWERED
#: ``reachable: false``, not cancelled mid-probe. Allocation instead checks
#: ``/terminal`` (``providers.aws._ALLOCATION_READY_PATH``), upstream's
#: readiness admission on a fresh desktop; it is not this liveness endpoint.
_PROBE_TIMEOUT_S = 4.0


class AdapterStateError(RuntimeError):
    """A method was called out of order or without the state it needs."""


class InfeasibleTaskExcluded(RuntimeError):
    """The task grades a refusal this adapter cannot report honestly.

    Raised from ``reset_start`` so the episode fails BEFORE any resource is
    allocated. See ``TaskDescriptor.is_infeasible``: the runner never hands the
    adapter the terminal action, so OSWorld's ``action_history`` never receives
    ``FAIL``, and a correct refusal would grade 0. Refusing the run is honest;
    fabricating the ``FAIL`` would not be.
    """


class JudgeUnavailable(RuntimeError):
    """A judged task was started without a usable judge credential and settings.

    Raised from ``reset_start`` BEFORE allocation, for either half of
    "configured": a missing key/provider/model (``inspect_requirements``
    already names them as required, so a host that runs preflight never
    reaches this) or a provider VALUE the vendored evaluator client cannot
    construct (see ``_resolve_judge_provider``; the requirements table can
    only check presence, and the judge fails closed on anything else). It
    exists so a host that skipped preflight cannot spend money on an episode
    OSWorld would score as a silent zero (``llm_metrics`` returns 0.0 on any
    exception).
    """


class InputsMismatch(RuntimeError):
    """The inputs root does not carry the manifests the workspace pinned.

    The gated assets (4.2 GB) live OUTSIDE the digest-pinned workspace, so
    the workspace records their manifest sha in ``inputs.json`` and the
    adapter re-verifies the live root against it before constructing the
    provider. Moving or editing the root therefore cannot change what runs.
    """


# The name the runner uses for the judge key in ``ResetStartParams.secrets``.
# The simulator twin needs no constant here: the install filter derives every
# env-channel name from ``vendor_bridge.SECRET_ENV_NAMES``.
_JUDGE_KEY = "OSWORLD_EVAL_MODEL_API_KEY"
_DEFAULT_INPUTS_ROOT = "~/worktrees/osworld"

# Judge provider names the vendored evaluator client does not know, mapped to
# the shape it does: (registered provider, the service's default endpoint).
# OpenRouter is an OpenAI-compatible aggregator, and the registry's own
# documented configuration for any such endpoint is ``openai_compatible`` plus
# a base URL (``OpenAIBackend.__init__`` forwards ``base_url`` to the OpenAI
# client; the registry docstring lists the same shape for DeepSeek, Ollama and
# Azure). The campaign driver pins ``OSWORLD_EVAL_MODEL_PROVIDER=openrouter``,
# so without this mapping every judged task scores a silent zero -- the judge's
# bare ``except Exception`` swallows ``create_backend``'s ValueError. Anything
# not in this table and not registered is refused BY NAME; see
# ``_resolve_judge_provider``.
_JUDGE_PROVIDER_ALIASES: dict[str, tuple[str, str]] = {
    "openrouter": ("openai_compatible", "https://openrouter.ai/api/v1"),
}


def _provider_sent_nothing(error: BaseException) -> bool:
    """Did a provider ``execute`` call PROVE it sent no input?

    Only the AWS provider's ``GuestExecutionError`` carries that proof
    (``nothing_sent``, set solely for a first statement that was never
    attempted or was only ever classified ``not_sent``). Any other exception
    -- an ambiguous delivery, a non-zero guest exit, a bug -- is NOT proof and
    must keep the ``unknown`` phase. Imported lazily for the fake provider's
    reason: this module must stay importable without the AWS provider's
    module in the picture.
    """

    from lop_osworld_v2_adapter.providers.aws import GuestExecutionError

    return isinstance(error, GuestExecutionError) and error.nothing_sent


def _episode_cache_root(artifact_root: Path, episode_id: str) -> Path:
    """Where an episode's upstream writes live: an ABSOLUTE dir OUTSIDE the
    digest-pinned workspace.

    Upstream OSWorld defaults ``cache_dir="cache"``, which ``DesktopEnv``
    resolves against the process cwd — and the worker's cwd IS the pinned
    workspace (supervisor spawns with ``cwd=selector.workspace``). The first
    paid episode's ``_download_setup`` therefore wrote
    ``workspace/cache/001/…`` — real content that the workspace digest
    correctly refused to ignore, so the rescue worker's digest re-check
    failed and ``rescue_required`` wedged True for an instance that was in
    fact terminated.

    The cache cannot be shared across episodes: ``DesktopEnv`` derives
    ``cache_dir/<task_id>`` from this base, so two episodes running the same
    task would otherwise read each other's cached uploads. (Upstream's
    ``reset_cache_dir`` only REASSIGNS the attribute
    (``controllers/setup.py:55-56``) — it deletes nothing — so isolation has
    to come from the path being per-episode, not from upstream clearing it.)
    So the root is per-episode, and it sits BESIDE the artifact root, not
    inside it: the bundle verifier walks the artifact directory and refuses
    any entry that is not a digest-named artifact. The parent owns the
    artifact root's parent (the run root, which ``run_episode`` refuses to
    place under /tmp), so a sibling is durable and episode-owned.

    This root is also the episode's WORKING DIRECTORY (see
    ``_enter_episode_scratch``), which is what makes the guarantee hold for
    upstream write paths nobody has enumerated.
    """

    # ``..`` is one segment of a directory that never becomes a filesystem
    # PATH: the artifact root itself is absolute (the ArtifactRoot validator
    # rejects relative and non-normalized roots), so parent.joinpath lands
    # inside it directly. The worker never stores or re-parses this string —
    # it is handed straight to DesktopEnv and mkdir'd here.
    root = artifact_root.parent / "osworld-cache" / episode_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def _enter_episode_scratch(scratch: Path) -> None:
    """Move the worker's cwd OFF the pinned workspace for the episode.

    Routing ``cache_dir`` fixes the one upstream write path we observed. It
    does not fix the class. Several upstream helpers open a HARD-CODED
    RELATIVE name with the builtin ``open`` at module scope — ``temp.pdf``
    (``evaluators/metrics/vscode.py:210``), ``temp_extracted_<n>.jpeg``
    (``slides.py:2051``), an epub's ``<name>.dir`` (``others.py:64-72``) —
    and they never consult the env object, so no attribute we install on it
    can intercept them. A relative write resolves against the CWD, and the
    supervisor spawns the worker with ``cwd=selector.workspace``
    (``supervisor.py:279``), so every one of them lands in the digest-pinned
    workspace and re-wedges rescue exactly as the cache download did.

    Changing the cwd removes the exposure at its root rather than guessing
    at call sites: any relative write by any upstream path, known or not,
    now lands in the episode's own scratch directory. That is a guarantee by
    CONSTRUCTION, which is why it is preferred over intercepting ``open``.

    Three things make this safe, each verified rather than assumed:

    * The workspace stays importable. ``instantiate_task`` loads task
      modules by absolute LOCATION (``vendor_bridge.instantiate_task`` uses
      ``spec_from_file_location`` against ``self._workspace_root``), never
      by ``sys.path``, and the worker runs with ``-I`` so the cwd is not on
      ``sys.path`` in the first place.
    * The digest pin is still verified from the SELECTOR path. Both the
      worker's re-check and the rescue sweep call
      ``workspace_digest(selector.workspace)`` — an absolute path
      (``worker.py:68-72``) — so it is unaffected by the cwd.
    * The adapter's own two cwd reads (``_workspace_root`` default and
      ``_release_digest``) both happen in ``__init__``, at ``create()`` /
      handshake time, strictly before ``reset_start`` runs. Moving the cwd
      afterwards cannot change what they already resolved.
    """

    os.chdir(scratch)


def _terminate_status(code: str) -> str:
    """Map a teardown evidence code to a cleanup status that cannot over-claim.

    This is the orphaned-instance safety net, and the mapping is asymmetric on
    purpose. ``aggregate_cleanup`` sets ``rescue_required`` only for
    ``attempted``/``failed``; it treats ``not_needed`` as CLEAN. So the two
    statuses that retire the rescue obligation must be reachable ONLY by
    positive evidence:

    * ``succeeded`` -- ``terminate_instances`` returned AND a follow-up
      ``describe_instances`` confirmed ``shutting-down``/``terminated``. A 200
      from the terminate call alone is not proof.
    * ``not_needed`` -- the tag matched no instance, i.e. we looked and there
      was nothing there.

    Everything else, including any code this build does not recognise, is
    ``attempted``: cleanup was reached but not confirmed, which correctly
    leaves ``rescue_required`` set. Defaulting the unknown case to ``attempted``
    rather than ``not_needed`` means a future provider that invents a new code
    fails safe -- toward a redundant rescue, never toward a silent leak.
    """

    if code == cleanup_mod.EVIDENCE_INSTANCE_TERMINATED:
        return "succeeded"
    if code == cleanup_mod.EVIDENCE_INSTANCE_ABSENT:
        return "not_needed"
    return "attempted"


# A provider factory takes no argument and returns a backend. Injectable so
# the tests (and the whole cloud-free slice) drive the real adapter against
# FakeProvider; production builds the AWS provider from the workspace.
ProviderFactory = Callable[[], EnvironmentProvider]


class OSWorldV2Adapter:
    """Satisfies EvaluationAdapter. ``metadata`` is built at construction."""

    def __init__(
        self,
        *,
        provider_factory: ProviderFactory | None = None,
        workspace_root: Path | None = None,
    ) -> None:
        # ``provider_factory`` is injectable so tests drive the real adapter
        # against FakeProvider in-process. When None — the production path —
        # the workspace's adapter-provider.json selects the backend (AWS by
        # default).
        self._provider_factory = provider_factory
        self._scorer_runtime: scorer_preflight.FreeCADRuntime | None = None
        # The workspace root is where task modules live (``tasks/<id>.py``).
        # Defaulted to the worker's cwd, which the supervisor sets to the
        # workspace (supervisor.py:270).
        self._workspace_root = workspace_root or Path(os.getcwd())
        # The cwd as it was at construction (the pinned workspace, in
        # production). ``reset_start`` moves the process into the episode
        # scratch dir; ``close`` puts it back, so a worker reused across
        # episodes — and any later relative path — starts from the same
        # place the supervisor spawned it in.
        self._entry_cwd = Path(os.getcwd())
        self.metadata = AdapterMetadata(
            adapter_id=_ADAPTER_ID,
            distribution=_DISTRIBUTION,
            version=_VERSION,
            entry_point=_ENTRY_POINT,
            package_digest=self._package_digest(),
            release_digest=self._release_digest(),
            # Tracked from the harness constant, never restated as a literal: a
            # literal here would keep validating against an older wire shape
            # after a protocol bump, and the handshake's exact-pin check would
            # then fail as an opaque selector mismatch rather than naming the
            # version drift.
            schema_version=ADAPTER_SCHEMA_VERSION,
            capabilities=AdapterCapabilities(
                routes=("computer",),
                ask_user=actions.ACTION_SURFACE.ask_user,  # V2 has user_simulator
                ask_user_answer_owner="adapter",
                scoring=True,
                paste_text=actions.ACTION_SURFACE.paste_text,
                type_text_mode=actions.ACTION_SURFACE.type_text_mode,
                max_type_chars=actions.ACTION_SURFACE.max_type_chars,
                drag=actions.ACTION_SURFACE.drag,
                modifiers=actions.ACTION_SURFACE.modifiers,
                # Fake/injected providers must not promise access to a real shell.
                command=(
                    provider_factory is None
                    and self._read_provider_config().get("provider") in (None, "aws")
                ),
            ),
        )
        # Per-episode state. None until the corresponding method runs.
        self._task: taskfile.TaskDescriptor | None = None
        self._plan: provisioning.ProvisioningPlan | None = None
        self._refs: cleanup_mod.CleanupRefs | None = None
        self._infra_values: tuple[ScopedInfraValue, ...] = ()
        self._action_settle_policy = "throughput"
        # Resolved secrets from ResetStartParams / BeginRescueParams. Held
        # in memory only for the provider's construction; never written to
        # the environment (bar the documented judge-key exception), never
        # logged, dropped on close.
        self._secrets: dict[str, str] = {}
        self._provider: EnvironmentProvider | None = None
        self._observation_builder: ObservationBuilder | None = None
        self._artifact_root: Path | None = None
        self._evaluator_cache_dir: Path | None = None
        self._current_observation: Any = None
        self._sequence = 0

    def _read_provider_config(self) -> dict[str, Any]:
        """Read the adapter-owned provider selection from the workspace.

        The workspace is adapter-owned, digest-pinned input, and the worker's
        cwd (supervisor.py:270). An OPTIONAL ``adapter-provider.json`` there
        names which provider ``reset_start`` builds, so a cloud-free build
        (every CI/test run) selects the fake WITHOUT touching the stripped
        environment. Absent the file, the production default is the AWS
        provider. The worker env is
        deliberately NOT used for this: it is locale/temp only
        (supervisor._ENV_ALLOW), and a selection that rode in as an env var
        would be invisible to the workspace digest that attests the run.
        """

        path = self._workspace_root / "adapter-provider.json"
        try:
            payload = json.loads(path.read_bytes())
        except OSError:
            return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _package_digest() -> str:
        """The digest of the installed wheel's RECORD, when installed.

        ``create()`` (the production entry point) always runs against the
        installed wheel, so the digest is real there; ``distribution()``
        succeeds and ``_record_rows`` verifies it. In-process unit tests load
        the source tree, where the distribution either is absent
        (``PackageNotFoundError``) or resolves to a dist-info whose RECORD is
        unreachable from the source path — both ``AdapterDiscoveryError``
        subclasses of RuntimeError. Those tests compute the real digest from
        the separately-built wheel (see the test conftest for the
        source-vs-wheel split). Only those two "not installed" signals fall
        back to the zero digest; any other error is a real integrity failure
        and propagates.
        """

        try:
            return distribution_digest(distribution(_DISTRIBUTION))
        except importlib.metadata.PackageNotFoundError:
            return "0" * 64
        except AdapterDiscoveryError:
            return "0" * 64

    @staticmethod
    def _release_digest() -> str:
        """Read the release digest the workspace's adapter-release.json pins.

        The workspace manifest carries exactly ``{"release_digest": ...}``;
        the adapter repeats it in its metadata so the handshake's exact-pin
        check binds the running code to the same attestation the workspace
        carries. The worker's cwd IS the workspace (supervisor spawns with
        ``cwd=selector.workspace``). Absent the file (in-process tests) a zero
        digest is used; the handshake pin is then the test's own fixture.
        """

        manifest = Path(os.getcwd()) / "adapter-release.json"
        try:
            payload = json.loads(manifest.read_bytes())
        except OSError:
            return "0" * 64
        digest = payload.get("release_digest", "")
        if isinstance(digest, str) and len(digest) == 64:
            return digest
        return "0" * 64

    # ------------------------------------------------------------------
    # inspect_requirements: Tier-1 static parse, no import, no network
    # ------------------------------------------------------------------

    async def inspect_requirements(self, params: InspectRequirementsParams) -> RequirementsResult:
        # Requirements must be knowable before prepare, but the task is named
        # by the runner only at reset_start. When no task is loaded yet we
        # emit the unconditional baseline so preflight can proceed; prepare
        # re-derives the full set from the parsed task. This is honest: the
        # always-on requirements are unconditional, and every conditional one
        # is re-derived from the descriptor the moment it exists.
        if self._task is None:
            baseline = taskfile.TaskDescriptor(
                task_id="unknown",
                # None, not "": the pre-task baseline states no instruction,
                # the same way a deferred descriptor does. An empty string
                # would be a fabricated value wearing a real one's shape.
                instruction=None,
                source_sha256="0" * 64,
            )
            return RequirementsResult(
                requirements=requirements_mod.derive_requirements(
                    baseline, infra_values=self._infra_values
                )
            )
        return RequirementsResult(
            requirements=requirements_mod.derive_requirements(
                self._task, infra_values=self._infra_values
            )
        )

    # ------------------------------------------------------------------
    # prepare: declarative, allocates nothing
    # ------------------------------------------------------------------

    async def prepare(self, params: PrepareParams) -> PrepareResult:
        # ADAPTER CONTRACT (episode.py:289-292): prepare must not create
        # environment resources. This method performs no cloud API call and
        # does not construct the provider. It stores the infra values, resolves
        # a pure plan (when the task is already known), mints the symbolic
        # cleanup refs, and returns the plan the parent persists BEFORE any
        # side effect exists.
        # Cheapest possible refusal for an environment that cannot produce a
        # frame at all: no env var can fix a missing decoder, so asking here
        # (before any allocation) is the difference between a free failure and
        # one that lands on the first observation of a paid VM.
        # Validate operator-selected pacing before mutating adapter state or
        # constructing any provider; an unknown policy must never reach paid
        # allocation under a manifest that claims it was understood.
        action_settle_policy = self._resolve_action_settle_policy(params.infra_values)
        requirements_mod.require_imaging_decoder()
        provisioning.resolve_proxy_policy(params.infra_values)
        # A SUPPLIED proxy config is validated here, at the earliest point that
        # exists. This deliberately does NOT cover the absent-but-needed case:
        # PrepareParams carries no task_id, so ``self._task`` is still None and
        # the task's own proxy hint is unknowable at this boundary. Passing
        # enable_proxy=False states that plainly instead of reading a hint that
        # is always False and calling it a check. Requiredness is enforced in
        # reset_start, after the task loads and still before allocation.
        provisioning.validate_proxy_config_file(params.infra_values, enable_proxy=False)
        # The artifact root is not known until ``reset_start``; the workspace
        # is, so the tool path is judged against it here and against the
        # episode's root there (still before allocation).
        tool_path = provisioning.resolve_evaluator_tool_path(
            params.infra_values, forbidden_roots=(str(self._workspace_root),)
        )
        provisioning.resolve_fleet(params.infra_values)
        paid = self._provider_factory is None and self._read_provider_config().get("provider") in (
            None,
            "aws",
        )
        self._refs = cleanup_mod.CleanupRefs.mint(params.episode_id, paid=paid)
        self._infra_values = params.infra_values
        vendor_bridge.inject_infra_environment(params.infra_values)
        vendor_bridge.inject_evaluator_tool_path(tool_path)
        self._action_settle_policy = action_settle_policy
        if self._task is not None:
            self._plan = provisioning.resolve(
                self._task,
                episode_id=params.episode_id,
                infra_values=params.infra_values,
            )
        return PrepareResult(
            cleanup_plan=cleanup_mod.build_cleanup_plan(params.episode_id, self._refs)
        )

    # ------------------------------------------------------------------
    # reset_start: the side-effect boundary
    # ------------------------------------------------------------------

    async def reset_start(self, params: ResetStartParams) -> AckResult:
        if self._refs is None:
            raise AdapterStateError("reset_start before prepare")
        # Tier 1 static parse populates the descriptor; Tier 2 (the live
        # import) is deferred to scoring and only if OSWorld's machinery needs
        # it. Either way it happens AFTER the cleanup plan is durable.
        if self._task is None:
            source = self._load_task_source(params.task_id)
            self._task = taskfile.load_static(source, module_name=self._task_path(params.task_id))
        if self._task.is_infeasible():
            # Refused BEFORE anything is allocated, so the exclusion costs
            # nothing and cannot half-run. Documentation alone would not stop
            # an operator-built workspace from including such a task and
            # scoring an agent's correct refusal as a failure; see
            # TaskDescriptor.is_infeasible for why we will not fake the FAIL.
            raise InfeasibleTaskExcluded(
                f"task {params.task_id!r} grades a refusal via evaluator "
                "func='infeasible', which this adapter cannot score honestly: "
                "the runner never delivers the terminal action, so OSWorld's "
                "action_history never receives FAIL"
            )
        if requirements_mod.is_judged(self._task):
            # Same shape as the infeasible refusal: fail BEFORE allocation.
            names = {secret.name for secret in params.secrets}
            settings = {value.name for value in self._infra_values}
            missing = [
                name
                for name in (
                    _JUDGE_KEY,
                    "OSWORLD_EVAL_MODEL_PROVIDER",
                    "OSWORLD_EVAL_MODEL_NAME",
                )
                if name not in names and name not in settings
            ]
            if missing:
                raise JudgeUnavailable(
                    f"task {params.task_id!r} scores through the LLM judge but "
                    f"{missing} were not supplied; OSWorld would return a silent "
                    "0.0, which this adapter refuses to seal"
                )
            # Present is not the same as usable: a provider VALUE the vendored
            # client cannot serve fails closed into a silent 0, so it gets the
            # same refusal -- before any allocation -- or a written
            # normalisation the judge will actually read. The refs come from the
            # same two channels the gate above reads. Inside this branch on
            # purpose: an episode whose task never reaches the judge has no
            # silent zero to prevent, and refusing it for a judge setting it will
            # never read would be a false refusal of a payable episode.
            self._resolve_judge_provider(params.task_id, params.secrets)
        # The proxy pool, checked HERE rather than in prepare because prepare
        # has no task: PrepareParams carries no task_id and self._task is first
        # populated a few lines above, so a prepare-time check reads
        # task_proxy=False for every task and cannot fire for the very tasks
        # that need it. This is the same shape as the judge refusal directly
        # above -- fail AFTER the task is known and BEFORE anything is
        # allocated, so the refusal is free. Upstream would instead load an
        # empty pool at import and crash mid-episode with the VM already
        # billed.
        # The CONJUNCTION, not the policy alone. ``resolve_proxy_policy``
        # returns the override verbatim when one is supplied, so gating on it
        # by itself would refuse every ORDINARY task whenever an operator set
        # the run-wide OSWORLD_ENABLE_PROXY=true -- for want of a pool that
        # task never touches. Upstream combines the two the same way
        # (``desktop_env.py:321``: ``task_use_proxy = task_proxy and
        # self.enable_proxy``) and so does this package's own requirements
        # table (``requirements.py``: ``descriptor.proxy and enable_proxy``).
        # Enforcement that disagrees with the declared requirements is worse
        # than either rule alone: inspect_requirements would call the input
        # optional and reset_start would then refuse the episode for missing
        # it.
        needs_proxy = bool(self._task.proxy) and provisioning.resolve_proxy_policy(
            self._infra_values, task_proxy=bool(self._task.proxy)
        )
        provisioning.validate_proxy_config_file(self._infra_values, enable_proxy=needs_proxy)
        # THE DECLARATION CONTRACT, enforced at the last free moment. Every
        # requirement THIS TASK declares as required must have been supplied --
        # as a secret ref or as an infra value -- or be a name this build cannot
        # hand over at all, which is refused here just the same: after the
        # descriptor exists, before the provider is built and therefore before
        # any guest is allocated.
        #
        # It sits AFTER the two refusals above, not instead of them. Those name
        # a benchmark-specific consequence ("OSWorld would return a silent
        # 0.0") for the two families they cover; this is the net for every
        # OTHER requirement the task's own fields introduce, which until now had
        # no check at all -- OSWORLD_USER_SIM_API_KEY and WEBSITE_HOST_SUFFIX
        # (declared by 40 of the release's 108 tasks, each of which allocated a
        # guest and then died in vendor code), plus GITLAB_PRIVATE_TOKEN,
        # which this build now DELIVERS through the env channel
        # (``vendor_bridge.SECRET_ENV_NAMES``) and therefore only refuses when
        # genuinely unsupplied. It cannot
        # live in the runner: ``inspect_requirements`` runs before the task is
        # named, so the runner's gate sees only the always-on baseline. See
        # ``requirements.require_supplied`` for the full argument, including
        # why the always-on baseline is deliberately NOT covered here.
        requirements_mod.require_supplied(
            self._task,
            task_id=params.task_id,
            secret_refs=params.secrets,
            infra_values=self._infra_values,
        )
        # The artifact root is first known here. Revalidate the declared search
        # path before any host-tool probe can use a directory inside that root.
        artifact_root = Path(params.artifact_root)
        tool_directories = provisioning.resolve_evaluator_tool_path(
            self._infra_values,
            forbidden_roots=(str(self._workspace_root), str(artifact_root)),
        )
        self._scorer_runtime = None
        if self._provider_factory is None and self._read_provider_config().get("provider") in (
            None,
            "aws",
        ):
            # Tasks are first named here. Check packaging and host scorer
            # readiness without importing the task or building a provider.
            from lop_osworld_v2_adapter.dependencies import validate_task_dependencies
            from lop_osworld_v2_adapter.evaluator_dependencies import (
                validate_evaluator_dependencies,
            )

            source = self._load_task_source(params.task_id)
            validate_task_dependencies(source)
            inputs_root = Path(
                os.path.expanduser(self._infra("OSWORLD_INPUTS_ROOT") or _DEFAULT_INPUTS_ROOT)
            )
            validate_evaluator_dependencies(
                task_id=params.task_id,
                source=source,
                workspace_root=self._workspace_root,
                tool_directories=tool_directories,
                forbidden_roots=(self._workspace_root, artifact_root, inputs_root),
            )
            self._scorer_runtime = await scorer_preflight.require_runtime(
                self._workspace_root,
                task_id=params.task_id,
                source=source,
                forbidden_roots=(self._workspace_root, artifact_root),
            )
        self._plan = provisioning.resolve(
            self._task,
            episode_id=params.episode_id,
            infra_values=self._infra_values,
        )
        self._secrets = {secret.name: secret.value for secret in params.secrets}
        self._install_secret_environment()

        provider = self._build_provider()
        # The cache root exists BEFORE allocate so a provider that downloads
        # during setup (upstream's reset already runs inside allocate) writes
        # into it, not into the workspace. The cwd moves there too, in the
        # same breath and for the same reason: allocate is where upstream
        # first runs, so a relative write is possible from that call onward.
        cache_root = _episode_cache_root(artifact_root, params.episode_id)
        _enter_episode_scratch(cache_root)
        await provider.allocate(self._plan, self._task, cache_root=cache_root)
        self._provider = provider
        # Where upstream keeps per-task state: ``DesktopEnv`` derives
        # ``cache_dir_base/<task_id>`` (desktop_env.py:471) and creates it
        # during setup, so this is the directory the evaluator's own getters and
        # writers touch. Scoring reads it back as the fetched-state half of the
        # retained diagnostics; the adapter's own ``guest-preparation.json``
        # sits one level up and is deliberately NOT part of that snapshot.
        #
        # The direct-child test is a read guard, not path cosmetics: the id
        # arrives as a wire field, and a value like ``../..`` would otherwise
        # point the snapshot at a directory outside the episode's own cache.
        # Upstream's layout is always one level deep, so refusing anything else
        # loses no evidence.
        candidate = Path(cache_root) / params.task_id
        self._evaluator_cache_dir = candidate if candidate.parent == Path(cache_root) else None

        # Capture observation 0 eagerly so the runner's immediately-following
        # observe is free and the sequence counter starts from a known state.
        #
        # The root arrives as a validated RPC field (schema 1.1), which is the
        # worker's ONLY way to learn it: the supervisor builds the child
        # environment from a closed allowlist (locale and temp), so nothing
        # ambient carries it. The parent creates the directory and refuses a
        # reset whose root differs from the one its verifier reads, so writing
        # exactly here is what makes a frame verifiable rather than a guess.
        self._artifact_root = Path(params.artifact_root)
        self._observation_builder = ObservationBuilder(self._artifact_root)
        raw = await provider.observe()
        self._sequence = 0
        self._current_observation = self._observation_builder.build(
            raw,
            task_id=params.task_id,
            episode_id=params.episode_id,
            sequence=0,
        )
        # THE INITIAL-TEXT GATE (why it is a refusal and not a fallback): the
        # first observation's text is the ENTIRE task the model will ever be
        # given -- later frames carry text=None by design -- so a reset whose
        # observation holds no text cannot be run honestly, and must not
        # start a model request trying. The AWS provider refuses earlier at
        # the accessor seam (its own read, once, post-setup); this gate is the
        # provider-agnostic net over the BUILT observation, so no backend can
        # start a session whose task text is absent or blank. It must never
        # fall back to the static descriptor: for a deferred instruction that
        # text does not exist, and for a static one it is not necessarily
        # what the environment reset into. Removing this gate (or turning it
        # into a default) silently re-opens both paths.
        if not (self._current_observation.text or "").strip():
            raise InstructionUnavailable(
                f"task {params.task_id!r} produced a reset observation with no "
                "instruction text; refusing before any model request (an "
                "episode without its task text cannot be scored honestly)"
            )
        return AckResult()

    def _load_task_source(self, task_id: str) -> bytes:
        path = Path(self._task_path(task_id))
        try:
            return path.read_bytes()
        except OSError as error:
            raise AdapterStateError(f"task module {task_id!r} is not in the workspace") from error

    def _task_path(self, task_id: str) -> str:
        return str(self._workspace_root / "tasks" / f"{task_id}.py")

    def _install_secret_environment(self) -> None:
        # The documented exception to "secrets never touch os.environ": see
        # vendor_bridge. Every name on the env-delivery allowlist that the
        # episode actually delivered is written -- derived from the channel
        # itself, so a name that gains a channel (the GitLab fixture token,
        # R-2.026) is installed here without a second list to keep in sync.
        # Unknown names still cannot pass (``install_secret_environment``
        # refuses them), only the worker process sees the values, and close
        # scrubs them.
        present = {
            name: self._secrets[name]
            for name in vendor_bridge.SECRET_ENV_NAMES
            if name in self._secrets
        }
        if present:
            vendor_bridge.install_secret_environment(present)

    def _infra(self, name: str) -> str | None:
        for value in self._infra_values:
            if value.name == name:
                return value.value
        return None

    def _judge_setting(self, name: str, secrets: tuple[ResolvedSecret, ...]) -> str | None:
        """Read a judge setting from BOTH channels the refs gate above accepts.

        The requirements table and the refuse-missing gate treat an ``--infra``
        value and a ``--secret`` ref as interchangeable for the judge provider
        and model, so this preflight has to read the same two channels. Reading
        only ``self._infra`` left the secret channel unguarded: a provider
        supplied that way passed the gate and then graded the silent zero the
        gate exists to stop, because nothing writes a secret into the process
        environment the judge reads. ``self._secrets`` is filled further down
        ``reset_start``, so the refs come from the caller.
        """

        value = self._infra(name)
        if value is not None:
            return value
        for secret in secrets:
            if secret.name == name:
                return secret.value
        return None

    def _apply_judge_setting(self, name: str, value: str | None) -> None:
        """Make the environment carry exactly what this episode resolved.

        The vendored judge reads its provider, model and endpoint from the
        process environment and nowhere else, and the worker's environment is
        built from a closed allowlist (locale and temp only), so a value present
        for either of these names was written by this adapter -- by
        ``inject_infra_environment`` at ``prepare`` for an operator's ``--infra``
        value, or by this preflight. That is what makes "set the environment from
        the resolution" correct rather than presumptuous, and it has to happen
        because BOTH directions of drift are silent: a value that never reaches
        the environment leaves the judge on its own default provider, and a base
        URL left over from an episode that wanted one retargets this episode's
        judge at the previous endpoint. Each measures a silent 0.
        """

        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _clear_judge_env(self) -> None:
        """Drop the judge addressing this preflight owns; the episode is over.

        Only these two names. ``OSWORLD_EVAL_MODEL_NAME`` is injected by
        ``prepare`` from the operator's own infra and re-injected for the next
        episode, but a provider or endpoint the preflight *wrote* can be one the
        operator never supplied at all (an alias default, a value that arrived as
        a secret ref), so it would otherwise survive into a worker that runs
        another episode without a fresh ``prepare`` -- and a surviving base URL is
        not inert, it retargets the judge.
        """

        self._apply_judge_setting("OSWORLD_EVAL_MODEL_PROVIDER", None)
        self._apply_judge_setting("OSWORLD_EVAL_MODEL_BASE_URL", None)

    def _resolve_judge_provider(self, task_id: str, secrets: tuple[ResolvedSecret, ...]) -> None:
        """Make the configured judge provider one the vendored client can use.

        The judge fails closed -- the corpus task's own ``_llm_judge`` wraps
        ``model_client.generate_text`` in a bare ``except Exception: return
        False``, and ``llm_metrics`` does the same per metric -- so a provider
        VALUE the registry cannot serve is a silent per-metric False: a
        guaranteed 0 that reads like a capability miss. The missing-refs gate
        above cannot see it (the value is present, just unusable), and it reads
        two channels where this preflight used to read one, so it reads both.

        What is checked here, exactly: the value is a registered provider (or a
        known alias, normalised to one, case and surrounding space aside), and an
        ``openai_compatible`` value
        carries an endpoint. What is deliberately NOT checked is the half only a
        call can answer -- a stale key, a model the provider will not serve, an
        unreachable endpoint, an outage. Those construct a backend perfectly
        well and then fail at call time; see the adapter README for what a
        judged episode therefore cannot be promised.
        """

        raw_provider = self._judge_setting("OSWORLD_EVAL_MODEL_PROVIDER", secrets)
        if raw_provider is None:
            # Unreachable for a judged task -- the missing-refs gate above
            # fires first -- so do not fabricate a refusal from absence.
            return
        # Case and surrounding space do not make a different provider: refusing
        # `OpenRouter ` while the refusal message names `openrouter` as a known
        # alias would be a refusal the operator cannot act on, and every
        # registry name is lowercase anyway. The registered lookup stays
        # exact-first so a mixed-case registration is still honoured verbatim.
        provider = raw_provider.strip()
        base_url = self._judge_setting("OSWORLD_EVAL_MODEL_BASE_URL", secrets)
        alias = _JUDGE_PROVIDER_ALIASES.get(provider.lower())
        if alias is None:
            available = vendor_bridge.model_client_providers()
            registered = (
                provider
                if provider in available
                else next((name for name in available if name.lower() == provider.lower()), None)
            )
            if registered is None:
                raise JudgeUnavailable(
                    f"task {task_id!r} scores through the LLM judge but its "
                    f"provider {raw_provider!r} is not one the vendored evaluator "
                    f"client can construct (registered: {', '.join(available)}; "
                    f"known aliases: {', '.join(sorted(_JUDGE_PROVIDER_ALIASES))}); "
                    "OSWorld's judge fails closed (bare `except Exception: return "
                    "False`), so the episode would grade a silent 0.0, which this "
                    "adapter refuses to seal"
                )
            provider = registered
        else:
            service_provider, default_base_url = alias
            provider = service_provider
            # An explicitly supplied base URL always wins: the operator's
            # endpoint is a deliberate override, and the alias only supplies
            # the default the bare service name cannot carry.
            if base_url is None:
                base_url = default_base_url
        if provider == "openai_compatible" and base_url is None:
            # Membership is not usability, and this is the shape where the gap
            # is statically visible: ``OpenAIBackend`` forwards no base URL to
            # the OpenAI client, which then targets https://api.openai.com/v1/
            # with the judge key (measured: 401 -> swallowed -> False). The
            # refusal message above lists `openai_compatible` as registered, so
            # an operator following its own advice lands here without an
            # endpoint -- which is why this is refused rather than passed.
            raise JudgeUnavailable(
                f"task {task_id!r} scores through the LLM judge with provider "
                "'openai_compatible' but no OSWORLD_EVAL_MODEL_BASE_URL was "
                "supplied (as an infra value or a secret ref); the vendored "
                "OpenAIBackend forwards no endpoint to the OpenAI client, which "
                "then targets https://api.openai.com/v1/ and 401s, so the "
                "episode would grade a silent 0.0, which this adapter refuses "
                "to seal"
            )
        self._apply_judge_setting("OSWORLD_EVAL_MODEL_PROVIDER", provider)
        # Passed even when None: a value resolved for a PREVIOUS episode in this
        # worker is not this one's, and leaving it would retarget the judge.
        self._apply_judge_setting("OSWORLD_EVAL_MODEL_BASE_URL", base_url)

    def _aws_credentials(self) -> Any:
        from lop_osworld_v2_adapter.providers.aws import AwsCredentials

        try:
            return AwsCredentials(
                access_key_id=self._secrets["AWS_ACCESS_KEY_ID"],
                secret_access_key=self._secrets["AWS_SECRET_ACCESS_KEY"],
                session_token=self._secrets.get("AWS_SESSION_TOKEN"),
            )
        except KeyError as error:
            # Name the MISSING ref, never a value.
            raise AdapterStateError(f"AWS secret {error.args[0]!r} was not delivered") from None

    def _ttl_seconds(self) -> int:
        from lop_osworld_v2_adapter.providers.aws import ttl_seconds_for

        override = self._infra("OSWORLD_TTL_SECONDS")
        try:
            parsed = int(override) if override is not None else None
        except ValueError as error:
            raise AdapterStateError("OSWORLD_TTL_SECONDS is not an integer") from error
        # The wall budget is not on the adapter wire. run_episode supplies
        # its derived lease here unless the operator already supplied one.
        return ttl_seconds_for(None, override=parsed)

    def _verify_inputs_root(self) -> None:
        """Re-verify the live inputs root against the workspace's pins."""

        pins_path = self._workspace_root / "inputs.json"
        try:
            pins = json.loads(pins_path.read_bytes())
        except OSError:
            # A workspace built without inputs.json (fixture workspaces, the
            # fake provider) has nothing to verify. The real build script
            # always writes it.
            return
        root = Path(os.path.expanduser(self._infra("OSWORLD_INPUTS_ROOT") or _DEFAULT_INPUTS_ROOT))
        checks = {
            "assets_manifest_sha256": root / "gated" / "manifests" / "assets.json",
            "tasks_manifest_sha256": root / "gated" / "tasks" / "manifests" / "task_hashes.json",
        }
        for key, path in checks.items():
            expected = pins.get(key)
            if not isinstance(expected, str):
                raise InputsMismatch(f"workspace inputs.json carries no {key}")
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise InputsMismatch(f"inputs root is missing {path}") from error
            if actual != expected:
                raise InputsMismatch(f"{path} sha256 {actual[:12]}… != pinned {expected[:12]}…")

    def _build_provider(self) -> EnvironmentProvider:
        # Precedence: an injected factory (in-process tests) wins; then the
        # workspace's adapter-provider.json selects the backend; then the
        # production default (AWS). The fake branch is reachable ONLY when
        # the workspace declares it, so a production run can never silently
        # fall back to a fake.
        if self._provider_factory is not None:
            return self._provider_factory()
        config = self._read_provider_config()
        kind = config.get("provider")
        if kind == "fake":
            from lop_osworld_v2_adapter.providers.fake import FakeProvider

            return FakeProvider(
                scripted_score=float(config.get("scripted_score", 1.0)),
                has_user_simulator=bool(config.get("has_user_simulator", False)),
                # Diagnostics seams: a workspace that declares them gets an
                # evaluator which emits on the scoring path, which is how the
                # real-spawn tests and the operator's demonstration drive the
                # capture through the real supervisor and worker.
                evaluator_prints=tuple(config.get("evaluator_prints", ())),
                evaluator_logs=tuple(config.get("evaluator_logs", ())),
                evaluator_cache_files=dict(config.get("evaluator_cache_files", {})),
            )
        if kind in (None, "aws"):
            return self._build_aws_provider()
        raise AdapterStateError(f"unknown provider selection {kind!r}")

    def _build_aws_provider(self) -> EnvironmentProvider:
        from lop_osworld_v2_adapter.providers.aws import AwsProvider

        assert self._plan is not None and self._refs is not None
        self._verify_inputs_root()
        return AwsProvider(
            self._aws_credentials(),
            region=self._plan.region,
            lease_ref=self._refs.lease_ref,
            ttl_seconds=self._ttl_seconds(),
            scorer_runtime=self._scorer_runtime,
        )

    # ------------------------------------------------------------------
    # observe / execute
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_action_settle_policy(infra_values: tuple[ScopedInfraValue, ...]) -> str:
        supplied = next(
            (value.value for value in infra_values if value.name == _ACTION_SETTLE_POLICY),
            "throughput",
        )
        if supplied not in _SETTLE_POLICIES:
            raise AdapterStateError(
                f"unsupported {_ACTION_SETTLE_POLICY} value; expected 'paper' or 'throughput'"
            )
        return supplied

    async def observe(self, params: ObserveParams) -> ObservationResult:
        current = self._current_observation
        if current is None:
            raise AdapterStateError("observe before reset_start")
        if params.episode_id != current.episode_id:
            raise AdapterStateError("observe belongs to another episode")
        if params.fresh:
            if self._provider is None or self._observation_builder is None:
                raise AdapterStateError("fresh observe before reset_start")
            # A not-applied recovery must show the ACTUAL screen, not the last
            # accepted cache: the desktop can move autonomously while input is
            # refused. Capture only -- no execute/settle/receipt. Build before
            # publishing either state field so cancellation or a failed capture
            # leaves the old binding intact; no await separates the publish.
            raw = await self._provider.observe()
            output = self._observation_builder.build(
                raw,
                task_id=current.task_id,
                episode_id=current.episode_id,
                sequence=self._sequence + 1,
            )
            self._current_observation = output
            self._sequence = output.sequence
        return ObservationResult(observation=self._current_observation)

    async def probe(self, params: ProbeParams) -> ProbeResult:
        """One bounded liveness question to the guest's control server.

        The harness asks this exactly once after an execute it refuses to
        replay (the ambiguous-delivery gate in ``VerifiedAdapterSession``), to
        decide whether the session may stay usable for the bridge's read-only
        re-bind. Read-only and state-free: the provider does one GET to the
        endpoint the allocation readiness check already trusts, and nothing
        here advances, mutates, or records.

        Unlike default ``observe`` -- which answers the LAST ACCEPTED observation
        from memory (``fresh=True`` explicitly opts into capture) -- this method's whole
        value is that it does touch the guest, so its answer can differ from
        the cached one when the control server is gone. State-gated like every
        other RUNNING call: before ``reset_start`` there is no guest to ask,
        and the worker's state table refuses it first.
        """

        if self._current_observation is None or self._provider is None:
            raise AdapterStateError("probe before reset_start")
        reachable = await self._provider.probe_control_server(_PROBE_TIMEOUT_S)
        return ProbeResult(reachable=reachable)

    async def run_command(self, params: RunCommandParams) -> RunCommandResult:
        """Return text without advancing the screen-bound action sequence."""
        if self._current_observation is None or self._provider is None:
            raise AdapterStateError("run_command before reset_start")
        if not self.metadata.capabilities.command:
            raise AdapterStateError("target did not advertise commands")
        if params.episode_id != self._current_observation.episode_id:
            raise AdapterStateError("run_command belongs to another episode")
        run = getattr(self._provider, "run_command", None)
        if run is None:
            raise AdapterStateError("provider does not support commands")
        return await run(params)

    async def execute(self, params: ExecuteParams) -> ExecuteResult:
        if self._provider is None or self._observation_builder is None:
            raise AdapterStateError("execute before reset_start")
        current = self._current_observation
        assert current is not None

        # Compile against the CURRENT observation's frame geometry, so the
        # coordinate space is the one the model actually saw. The builder only
        # ever produces an observation with the screen frame, so a frameless
        # current observation is unreachable and asserted, not defaulted.
        assert current.frames, "current observation carries no screen frame"
        geometry = current.frames[0].geometry
        statements = actions.compile_batch(params.action_batch, geometry)
        # Split into ORDERED runs rather than two unordered buckets. A batch
        # like [click, wait 2000, paste_text] means "click, let the UI settle,
        # then paste": partitioning it into all-guest-lines-then-all-waits
        # executed the paste against a UI that had not finished responding and
        # slept afterwards, when the sleep could no longer do anything. That
        # silently disobeyed the model in 425 of 1746 wait-bearing batches
        # (24%) on a benchmark whose tasks are largely about pacing slow UIs.
        #
        # Throughput mode groups consecutive guest statements; paper mode
        # retains one compiled guest statement per semantic action so each can
        # receive its own post-action settle. A ScrollAction compiles to one
        # compound statement and therefore remains one semantic action.
        runs: list[tuple[str, list[str] | int]] = []
        for statement in statements:
            if statement.startswith("WAIT "):
                runs.append(("wait", int(statement.split(" ", 1)[1])))
            elif runs and runs[-1][0] == "exec":
                cast(list[str], runs[-1][1]).append(statement)
            else:
                runs.append(("exec", [statement]))
        guest_lines = [s for s in statements if not s.startswith("WAIT ")]
        paper_runs = [
            (
                ("wait", int(statement.split(" ", 1)[1]))
                if statement.startswith("WAIT ")
                else ("exec", [statement])
            )
            for statement in statements
        ]
        # RESUME: the parent is re-reading the state THIS batch already
        # produced, after a previous attempt committed the actions and then
        # failed to read the screen back. Re-running the guest statements here
        # would apply the click or the keystroke a second time, so the mutation
        # is skipped and only the read-back below runs. The parent sets this
        # flag solely after we declared the commit via ObservationPhaseError.
        #
        # ``sent_input`` is what lets a provider failure be declared NOT
        # APPLIED. The provider can prove only that ITS call sent nothing
        # (``GuestExecutionError.nothing_sent``); a batch is delivered as
        # several calls, so the batch is untouched only if no earlier call
        # with statements returned. Waits and empty settle calls send no input
        # and do not count.
        sent_input = False
        provider = self._provider

        async def run_guest(payload: list[str], *, settle: bool) -> None:
            nonlocal sent_input
            await provider.execute(payload, settle=settle)
            if payload:
                sent_input = True

        try:
            if not params.resume_observation and runs:
                if self._action_settle_policy == "paper":
                    # Each semantic action settles independently. A WAIT's asked
                    # duration comes first; an empty provider execute then supplies
                    # only its own ``DEFAULT_ACTION_DELAY_S`` settle before the next
                    # action. The
                    # pure-wait path already settles for every wait here, so it must
                    # not receive the throughput empty-batch fallback below.
                    for kind, payload in paper_runs:
                        if kind == "exec":
                            await run_guest(cast(list[str], payload), settle=True)
                        else:
                            await asyncio.sleep(cast(int, payload) / 1000.0)
                            await self._provider.execute([], settle=True)
                else:
                    # Keep the original throughput call sequence unchanged: only
                    # the last guest run settles, and pure waits advance the clock
                    # through one default-settling empty execute.
                    last_exec = max(
                        (index for index, (kind, _) in enumerate(runs) if kind == "exec"),
                        default=-1,
                    )
                    for index, (kind, payload) in enumerate(runs):
                        if kind == "exec":
                            await run_guest(cast(list[str], payload), settle=index == last_exec)
                        else:
                            await asyncio.sleep(cast(int, payload) / 1000.0)
                    if not guest_lines:
                        await self._provider.execute([])

        except GuestServerRecovered:
            # The server, not the desktop, restarted. Do not replay the refused
            # input or send the remaining batch against the pre-restart frame.
            # A normal fresh observation below re-establishes the binding; if
            # it fails, the existing observation-phase retry remains in charge.
            pass
        except Exception as error:
            if not sent_input and _provider_sent_nothing(error):
                # The harness contract's NOT-APPLIED declaration: the batch
                # left the environment exactly as it was, so the parent may
                # keep the session and let the model re-issue it instead of
                # ending the episode (ActionNotAppliedError's docstring). The
                # provider's own message rides along unchanged.
                raise ActionNotAppliedError(str(error)) from error
            raise

        # PAST THE POINT OF NO RETURN. The guest has moved; from here every
        # failure is a failure to READ, and saying so is what lets the parent
        # re-read instead of destroying an episode that has already cost money
        # and completed many valid steps. The sequence is deliberately NOT
        # advanced before the build: a build that raises must leave the adapter
        # exactly where it was, or the resumed attempt would skip a sequence
        # number and the parent's "exact next sequence" check would reject the
        # very observation it asked for.
        try:
            raw = await self._provider.observe()
            output = self._observation_builder.build(
                raw,
                task_id=params.action_batch.task_id,
                episode_id=params.action_batch.episode_id,
                sequence=self._sequence + 1,
            )
        except Exception as error:
            raise ObservationPhaseError(str(error)) from error
        self._sequence += 1
        receipt = ExecutionReceipt(
            operation_id=params.operation_id,
            action_batch_id=params.action_batch_id,
            input_observation_id=current.observation_id,
            output_observation_id=output.observation_id,
            sequence=output.sequence,
        )
        self._current_observation = output
        return ExecuteResult(observation=output, receipt=receipt)

    # ------------------------------------------------------------------
    # ask_user_exchange: refuse when the task has no simulator
    # ------------------------------------------------------------------

    async def ask_user_exchange(self, params: AskUserExchangeParams) -> AskUserExchangeResult:
        # The task's simulator owns generation. A host-supplied finish would
        # substitute an answer and/or invoke the simulator twice, so reject it.
        if params.answer is not None:
            raise ValueError("OSWorld requires adapter-owned answers")
        has_simulator = isinstance(self._task.user_simulator, dict) if self._task else False
        answer = None
        if has_simulator and self._provider is not None:
            answer = await self._provider.respond(params.prompt)
        # None is the provider's clean refusal. Invalid non-None replies fail
        # protocol validation rather than being silently replaced or regenerated.
        return AskUserExchangeResult(
            ask_id=params.ask_id,
            request_digest=params.request_digest,
            accepted=answer is not None,
            answer=answer,
        )

    # ------------------------------------------------------------------
    # score: scored or raise
    # ------------------------------------------------------------------

    async def score(self, params: ScoreParams) -> ScoreResult:
        if self._provider is None or self._task is None or self._artifact_root is None:
            raise scoring.ScoringUnavailable("score before reset_start")
        if not self._task.has_evaluator():
            # NOT 0.0: a task with no evaluator scored as failed would record
            # a failure the agent did not commit.
            raise scoring.ScoringUnavailable("task declares no evaluator")
        # The evaluator computes per-checkpoint values and discards them on the
        # way out (see diagnostics.py). Capture what it emits around the ONE call
        # that runs it, so the detail artifact can answer "which checkpoint
        # failed / did the evaluator bail early". Nothing here inspects or
        # alters the return value: the score is mapped from ``raw`` exactly as
        # before, and a capture that retained nothing leaves the staged detail
        # bytes unchanged.
        with diagnostics.capture_evaluator_diagnostics(
            cache_dir=self._evaluator_cache_dir
        ) as capture:
            raw = await self._provider.evaluate()
        return ScoreResult(
            score=scoring.score_to_artifact(
                raw,
                artifact_root=self._artifact_root,
                diagnostics=capture.payload(),
                environment=self._guest_environment(),
            )
        )

    def _guest_environment(self) -> dict[str, Any] | None:
        """The guest deviations to disclose beside the score, or None.

        Read from the provider by attribute rather than through the provider
        protocol: only the AWS provider touches a real guest, and the fake
        provider's scored bytes must stay exactly what they were.
        """

        report = getattr(self._provider, "guest_xcursor_patch", None)
        if report is None:
            return None
        return {"xcursor_patch": report.to_json()}

    # ------------------------------------------------------------------
    # cleanup / close / begin_rescue
    # ------------------------------------------------------------------

    async def cleanup(self, params: CleanupParams) -> CleanupResult:
        outcomes: list[CleanupOutcome] = []
        for action_id in params.action_ids:
            action = next(
                (a for a in params.cleanup_plan.actions if a.action_id == action_id), None
            )
            assert action is not None
            status, code, duration = await self._run_cleanup_action(
                action.kind, action.resource_ref
            )
            outcomes.append(
                CleanupOutcome(
                    action_id=action_id,
                    status=status,  # type: ignore[arg-type]
                    evidence_code=code,
                    duration_ms=duration,
                )
            )
        return CleanupResult(outcomes=tuple(outcomes))

    async def _run_cleanup_action(self, kind: str, resource_ref: str) -> tuple[str, str, int]:
        start = time.monotonic()

        def elapsed() -> int:
            return int((time.monotonic() - start) * 1000)

        provider = self._provider
        if kind == "release_instance":
            if provider is None:
                # NOT not_needed. "not_needed" asserts the instance is gone;
                # having no provider means we could not LOOK. aggregate_cleanup
                # treats not_needed as clean and clears rescue_required, so
                # claiming it here would retire the rescue obligation for a
                # resource nobody checked -- an orphaned instance billing
                # forever. "attempted" is the honest report: cleanup was
                # reached, cleanup was not confirmed, so a human or a rescue
                # worker must still look.
                return "attempted", cleanup_mod.EVIDENCE_TERMINATE_UNCONFIRMED, elapsed()
            code = await provider.terminate(resource_ref)
            return _terminate_status(code), code, elapsed()
        if kind == "revoke_lease":
            if provider is None:
                return "attempted", cleanup_mod.EVIDENCE_SCHEDULE_ABSENT, elapsed()
            code = await provider.delete_schedule(resource_ref)
            # A TTL schedule that is genuinely absent needs no deletion, and
            # unlike an instance its absence is directly observed rather than
            # assumed, so not_needed is the accurate status here.
            if code == cleanup_mod.EVIDENCE_SCHEDULE_DELETED:
                return "succeeded", code, elapsed()
            if code == cleanup_mod.EVIDENCE_SCHEDULE_ABSENT:
                return "not_needed", code, elapsed()
            return "attempted", code, elapsed()
        if kind == "close_session":
            # The provider reference must SURVIVE cleanup: the canonical plan
            # orders close-session before release-instance, and terminating the
            # instance needs the provider. Dropping it here would make
            # release-instance report not_needed and leak the resource the
            # cleanup plan exists to destroy. ``close`` (the protocol method)
            # is what actually releases the session afterwards. Never raises:
            # a dead env is still a closed session.
            self._current_observation = None
            return "succeeded", cleanup_mod.EVIDENCE_SESSION_CLOSED, elapsed()
        # An action KIND this build does not handle. Unreachable while
        # build_cleanup_plan emits only the three canonical kinds, but
        # CleanupActionKind is a six-member Literal, so a later PR adding
        # delete_volume or restore_snapshot makes it reachable -- and the plan
        # arrives from a PERSISTED descriptor during rescue, which may have
        # been authored by a different adapter build than the one executing it.
        #
        # Same rule as the unknown-code case: only positive evidence of
        # teardown may retire the rescue obligation. Returning not_needed here
        # would assert "there was nothing to do" about a resource this build
        # cannot even name, clearing rescue_required for something nobody
        # released. "attempted" fails safe toward a redundant rescue.
        return "attempted", cleanup_mod.EVIDENCE_KIND_UNSUPPORTED, elapsed()

    async def begin_rescue(self, params: BeginRescueParams) -> AckResult:
        actions = params.descriptor.cleanup_plan.actions
        # Before prepare returns, only the parent-authored worker session can
        # exist. Its ref is a UUID4 (formerly the episode ID). Let cleanup emit
        # the normal close receipt without constructing a cloud provider.
        first = actions[0]  # CleanupPlan is nonempty; the parent sets its own timeout.
        if (
            len(actions) == 1
            and first.action_id == "close-session"
            and first.kind == "close_session"
            and first.max_attempts == 2
            and (
                first.resource_ref == params.episode_id
                or re.fullmatch(
                    r"session-[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}", first.resource_ref
                )
            )
        ):
            return AckResult()

        # Every other plan must carry all three refs, even during rescue.
        self._refs = cleanup_mod.CleanupRefs.from_descriptor_actions(actions)
        self._infra_values = params.descriptor.infra_values
        self._secrets = {secret.name: secret.value for secret in params.secrets}
        # A rescue worker still needs a provider to terminate the instance.
        # An injected factory (in-process tests) wins; otherwise the
        # workspace selection applies exactly as in reset_start, with the
        # AWS branch built in TEARDOWN form: region and refs from the
        # descriptor, credentials from the freshly delivered secrets, no
        # plan/task/DesktopEnv because rescue only ever terminates by tag.
        if self._provider is None:
            if self._provider_factory is not None:
                self._provider = self._provider_factory()
            else:
                kind = self._read_provider_config().get("provider")
                if kind in (None, "aws"):
                    from lop_osworld_v2_adapter.providers.aws import AwsProvider

                    self._provider = AwsProvider.for_teardown(
                        self._aws_credentials(),
                        region=self._infra("AWS_REGION") or provisioning.DEFAULT_REGION,
                        lease_ref=self._refs.lease_ref,
                    )
                # The fake branch has no persistent registry to rescue, so a
                # fake rescue worker keeps provider None and reports
                # ``attempted`` -- the honest answer for a backend that
                # cannot look. Tests that need a confirmed fake rescue
                # inject a factory.
        return AckResult()

    async def close(self, params: CloseParams) -> AckResult:
        # Must not raise even if the env is already dead. The judge key is
        # scrubbed from the worker env here, the only place it was written.
        vendor_bridge.scrub_secret_environment()
        self._clear_judge_env()
        # Restore the cwd reset_start moved off the workspace. Best-effort:
        # close must not raise, and a scratch dir that vanished under us is
        # not a reason to fail teardown — the episode is over either way.
        try:
            os.chdir(self._entry_cwd)
        except OSError:
            pass
        self._secrets = {}
        self._provider = None
        self._current_observation = None
        return AckResult()
