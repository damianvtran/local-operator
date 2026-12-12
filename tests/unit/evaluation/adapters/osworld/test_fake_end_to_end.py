"""In-process episodes: the REAL adapter over FakeProvider through a runner.

The headline evidence for this adapter is ``test_spawn.py``, which runs the
same chain in a genuinely spawned worker. These tests keep their place for a
different reason: they are FAST and they can inject failures the spawned path
cannot reach cheaply.

The adapter is called through a thin ``_call_raw`` shim, so everything the
PARENT is responsible for is still real — ``VerifiedAdapterSession``, the
``HostVerifier``, the lifecycle authorities, ``verify_artifact``, the evidence
writer, and the independent ``verify_bundle``. What the shim removes is the
process boundary and the RPC serialization, which is exactly what the spawned
tests exist to cover.

That division is deliberate. An episode per failure mode (evaluator raising,
an unanswered ask, a partial score) costs a venv build and two interpreter
spawns out-of-process; in-process it costs milliseconds. The failure modes
here are adapter-internal and provider-driven, so nothing about them depends
on the boundary — they would prove the same thing more slowly. The claims that
DO depend on the boundary (frames reaching the parent's artifact root, the
schema-1.1 field arriving over RPC, the shipped wheel loading at all) are
asserted only in ``test_spawn.py``, and none of them are asserted here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from lop_osworld_v2_adapter import fleet, scorer_preflight, vendor_bridge
from lop_osworld_v2_adapter.adapter import OSWorldV2Adapter
from lop_osworld_v2_adapter.providers import aws
from lop_osworld_v2_adapter.providers.fake import FakeProvider

from local_operator.evaluation.adapters.api import (
    ADAPTER_SCHEMA_VERSION,
    AdapterMethod,
    AdapterSelector,
    ExecuteParams,
    Handshake,
    ObserveParams,
    PrepareParams,
    PythonRuntime,
    ResetStartParams,
    ResolvedSecret,
    ScopedInfraValue,
    ScoreParams,
)
from local_operator.evaluation.adapters.rpc import MAX_DETAIL_MESSAGE, RpcRemoteError
from local_operator.evaluation.adapters.supervisor import (
    HostVerifier,
    VerifiedAdapterSession,
)
from local_operator.evaluation.adapters.worker import _error_detail
from local_operator.evaluation.evidence.models import ErrorPayload, canonical_digest
from local_operator.evaluation.evidence.verify import verify_bundle
from local_operator.evaluation.lifecycle import CleanupAction, CleanupPlan
from local_operator.evaluation.protocol import PROTOCOL_VERSION, ActionBatch, TypeAction
from local_operator.evaluation.runner.episode import EpisodeRunner
from local_operator.evaluation.runner.rescue_sweep import sweep_rescue_root
from local_operator.evaluation.runner.secrets import StaticSecretResolver
from tests.unit.evaluation.adapters.osworld import fixtures, spawn_helpers
from tests.unit.evaluation.runner.conftest import (
    RecordingResponder,
    ScriptedModel,
    build_config,
    build_spec,
    payloads,
)

RELEASE_DIGEST = "d" * 64

# The non-secret account facts the adapter's own inspect_requirements names.
# A real host resolves these from those names; the tests supply them directly.
_INFRA_VALUES = tuple(
    ScopedInfraValue(name=name, purpose="benchmark_compute", value=f"test-{name}")
    for name in (
        "AWS_REGION",
        "AWS_SUBNET_ID",
        "AWS_SECURITY_GROUP_ID",
        "AWS_SCHEDULER_ROLE_ARN",
        "OSWORLD_CLIENT_PASSWORD",
        "OSWORLD_FILE_BASE_URL",
    )
)


class _AdapterSupervisorShim:
    """A ``_call_raw`` seam that drives the real in-process adapter.

    The real ``AdapterSupervisor`` spawns a worker and does RPC; this shim
    answers the same method/params/result_type signature by calling the real
    ``OSWorldV2Adapter`` directly, so every parent-side check (the verifier,
    the state machine, the receipts) runs against the adapter's real returns.
    """

    def __init__(self, adapter: OSWorldV2Adapter, selector: AdapterSelector) -> None:
        self._adapter = adapter
        self.selector = selector
        self.terminated = False

    async def handshake(self, *, timeout: float = 10.0) -> Handshake:
        del timeout
        return Handshake(
            selector=self.selector,
            metadata=self._adapter.metadata,
            python=PythonRuntime.current(),
            workspace_digest=self.selector.workspace_digest,
            selected_route="computer",
        )

    async def terminate(self) -> None:
        self.terminated = True

    async def _call_raw(
        self,
        method: str,
        params: Any,
        result_type: Any,
        *,
        timeout: float,
        # Accepted for signature parity with ``AdapterSupervisor._call_raw`` and
        # deliberately unused: this double calls the adapter IN PROCESS, so there
        # is no RPC deadline for the per-action overhead to fund and no timeout
        # sentence to contextualise. Dropping a keyword would be a TypeError the
        # moment a caller sets one.
        execution_overhead_seconds_per_action: float = 0.0,
        timeout_context: str | None = None,
    ) -> Any:
        del timeout, execution_overhead_seconds_per_action, timeout_context
        handler = getattr(self._adapter, method)
        try:
            return await handler(params)
        except Exception as error:
            # Translate exactly as the worker does. Letting the adapter's own
            # exception escape raw would be a LIE about this boundary: out of
            # process the parent never sees an adapter exception type, only an
            # answered ``adapter_error`` carrying the worker-built detail. The
            # phase the parent acts on lives in that detail, so a shim that
            # skipped this step would test a path production does not have.
            raise RpcRemoteError(
                "adapter_error",
                "adapter operation failed",
                _error_detail(
                    error,
                    cast(AdapterMethod, method),
                    getattr(params, "operation_id", None),
                    None,
                ),
            ) from error


def _selector(tmp_path: Path, workspace: Path, adapter: OSWorldV2Adapter) -> AdapterSelector:
    # The handshake re-validates that the adapter's metadata repeats the
    # selector's exact pins, so the selector must carry the digests the real
    # adapter computed for itself (the installed wheel's package digest and
    # the workspace's release digest), not fixture placeholders.
    metadata = adapter.metadata
    return AdapterSelector(
        schema_version=ADAPTER_SCHEMA_VERSION,
        adapter_id="osworld-v2",
        distribution="lop-osworld-v2-adapter",
        version=spawn_helpers.ADAPTER_VERSION,
        entry_point="lop_osworld_v2_adapter:create",
        package_digest=metadata.package_digest,
        release_digest=metadata.release_digest,
        python_executable=str(Path(__import__("sys").executable).resolve()),
        workspace=str(workspace),
        workspace_digest="c" * 64,
        route_capability="computer",
    )


def _adapter(tmp_path: Path, provider: FakeProvider) -> OSWorldV2Adapter:
    workspace = tmp_path / "workspace"
    tasks = workspace / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / "task_plain.py").write_text(fixtures.PLAIN)
    # No artifact root is handed to the constructor: the adapter learns it from
    # ``ResetStartParams.artifact_root`` like any worker, so even in-process the
    # root travels the same path it does out-of-process.
    return OSWorldV2Adapter(
        provider_factory=lambda: provider,
        workspace_root=workspace,
    )


def _spec_with_task(episode_id: str) -> Any:
    spec = build_spec(episode_id)
    # The runner passes task_id to reset_start; the adapter loads
    # tasks/<task_id>.py from the workspace. Point the spec at the fixture.
    object.__setattr__(spec, "task_id", "task_plain")
    object.__setattr__(spec, "infra_values", _INFRA_VALUES)
    return spec


@pytest.mark.asyncio
async def test_fake_provider_episode_seals_a_valid_bundle(tmp_path: Path, episode_id: str) -> None:
    provider = FakeProvider(scripted_score=1.0)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)

    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=ScriptedModel(["step", "step", "finish"]),
        launch=lambda _selector: shim,
    )

    outcome = await runner.run()

    assert outcome.status == "completed", outcome.diagnostic
    assert outcome.score is not None and outcome.score.status == "scored"
    assert outcome.score.binary == 1
    assert outcome.reportability_label == "reportable"
    root = outcome.bundle_root
    assert root is not None
    report = verify_bundle(root)
    assert report.valid, [issue.code for issue in report.issues]
    assert report.counters is not None
    assert report.counters.environment_step_count == 2
    # The fake exercised the real allocate/execute/evaluate/terminate path.
    assert provider.allocated is True
    assert provider.evaluate_calls == 1
    assert provider.terminated_refs == [f"lop-ep-{episode_id}"]


@pytest.mark.asyncio
async def test_sweep_after_refused_trial_allows_same_episode_retry(
    tmp_path: Path, episode_id: str
) -> None:
    provider = FakeProvider(scripted_score=1.0)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    factory = Mock(return_value=provider)
    inbox = tmp_path / "rescue"
    config = build_config(tmp_path, rescue_root=inbox / episode_id)
    slot = config.rescue_root / "rescue.json"

    def launch(selection: AdapterSelector) -> _AdapterSupervisorShim:
        worker = OSWorldV2Adapter(provider_factory=factory, workspace_root=adapter._workspace_root)
        return _AdapterSupervisorShim(worker, selection)

    def runner(trial: str) -> EpisodeRunner:
        policy = {
            fleet.RUN: "matched-trial",
            fleet.HOURS: "6",
            fleet.LEDGER: str(tmp_path / "fleet.db"),
            fleet.TRIAL: trial,
        }
        infra = _INFRA_VALUES + tuple(
            ScopedInfraValue(name=name, purpose="benchmark_compute", value=value)
            for name, value in policy.items()
        )
        return EpisodeRunner(
            replace(_spec_with_task(episode_id), infra_values=infra),
            config,
            selector=selector,
            model=ScriptedModel(["finish"]),
            launch=launch,
        )

    refused = await runner("124").run()
    assert refused.status == "failed_pre_bundle" and slot.exists(), refused.diagnostic
    assert fleet.TRIAL in (refused.diagnostic or "")
    factory.assert_not_called()
    [entry] = await sweep_rescue_root(inbox, StaticSecretResolver({}), launch=launch)
    assert entry.complete and entry.codes == ("session-closed",), entry
    assert not slot.exists()
    factory.assert_not_called()

    retry = await runner("250").run()
    assert retry.status == "completed", retry.diagnostic
    factory.assert_called_once_with()
    assert provider.terminated_refs == [f"lop-ep-{episode_id}"] and not slot.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        pytest.param({}, id="legacy-session"),
        {"action_id": "other"},
        {"kind": "release_instance"},
        {"resource_ref": "session-" + "0" * 32},
        {"max_attempts": 1},
    ],
)
async def test_only_exact_legacy_session_can_retire_without_aws(
    tmp_path: Path, episode_id: str, change: dict[str, Any]
) -> None:
    # An AWS workspace with no credentials: rescue must not even build a provider.
    adapter = OSWorldV2Adapter(workspace_root=tmp_path)
    selector = _selector(tmp_path, tmp_path, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    inbox = tmp_path / "rescue"
    config = build_config(tmp_path, rescue_root=inbox / episode_id)
    runner = EpisodeRunner(build_spec(episode_id), config, selector=selector, model=ScriptedModel())
    action = CleanupAction.model_validate(
        {
            "action_id": "close-session",
            "kind": "close_session",
            "resource_ref": episode_id,
            "timeout_ms": 5000,
            "max_attempts": 2,
            **change,
        }
    )
    runner._persist_descriptor(
        await shim.handshake(), CleanupPlan(episode_id=episode_id, actions=(action,))
    )
    [entry] = await sweep_rescue_root(inbox, StaticSecretResolver({}), launch=lambda _: shim)
    if change:
        assert not entry.complete and "three OSWorld refs" in (entry.error or ""), entry
    else:
        assert entry.complete and entry.codes == ("session-closed",), entry
    assert (config.rescue_root / "rescue.json").exists() == bool(change)


@pytest.mark.asyncio
async def test_a_required_absent_value_fails_the_episode_by_name_without_allocating(
    tmp_path: Path, episode_id: str
) -> None:
    """The operator-visible shape of the refusal, through the real runner.

    The adapter's own tests watch the provider factory; this one watches the
    EPISODE, because that is what an operator reads. The measured defect was
    the same task in the opposite order: a guest allocated, then vendor code
    raising ``ValueError: WEBSITE_HOST_SUFFIX must be set in environment
    variables`` with a traceback that named no adapter. Here the diagnostic
    must name the absent REF and the provider must never have been allocated.
    """

    provider = FakeProvider(scripted_score=1.0)
    adapter = _adapter(tmp_path, provider)
    (adapter._workspace_root / "tasks" / "task_website.py").write_text(fixtures.WEBSITE)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    spec = _spec_with_task(episode_id)
    object.__setattr__(spec, "task_id", "task_website")

    runner = EpisodeRunner(
        spec,
        build_config(tmp_path),
        selector=selector,
        model=ScriptedModel(["finish"]),
        launch=lambda _selector: shim,
    )

    outcome = await runner.run()

    assert outcome.status == "failed", outcome.diagnostic
    assert "WEBSITE_HOST_SUFFIX" in (outcome.diagnostic or "")
    assert provider.allocated is False


@pytest.mark.asyncio
async def test_partial_score_maps_to_ppm_in_a_real_bundle(tmp_path: Path, episode_id: str) -> None:
    provider = FakeProvider(scripted_score=0.5)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=ScriptedModel(["finish"]),
        launch=lambda _selector: shim,
    )
    outcome = await runner.run()
    assert outcome.score is not None and outcome.score.partial_ppm == 500_000


@pytest.mark.asyncio
async def test_an_evaluator_failure_abandons_rather_than_scores_zero(
    tmp_path: Path, episode_id: str
) -> None:
    # The evaluator raising must abandon the episode (rescue + teardown), NOT
    # seal a 0.0 the agent did not commit.
    provider = FakeProvider(fail_evaluate=True)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)

    rescued: list[Any] = []

    async def recording_rescue(descriptor: Any, **kwargs: Any) -> Any:
        del kwargs
        rescued.append(descriptor)

        class _Aggregate:
            complete = True
            descriptor_id = descriptor.descriptor_id

        return _Aggregate()

    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=ScriptedModel(["finish"]),
        launch=lambda _selector: shim,
        rescue=recording_rescue,
    )
    outcome = await runner.run()
    assert outcome.status == "abandoned", outcome.diagnostic
    assert outcome.rescue_required is True
    # The abandoned bundle is still a coherent terminal the verifier reads.
    assert outcome.bundle_root is not None
    report = verify_bundle(outcome.bundle_root)
    assert report.abandonment is not None


@pytest.mark.asyncio
async def test_an_unanswered_ask_cancels_the_episode(tmp_path: Path, episode_id: str) -> None:
    provider = FakeProvider()
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=ScriptedModel(["ask"]),
        launch=lambda _selector: shim,
    )
    outcome = await runner.run()
    assert outcome.status == "cancelled", outcome.diagnostic
    assert outcome.bundle_root is not None
    report = verify_bundle(outcome.bundle_root)
    assert report.valid, [issue.code for issue in report.issues]


@pytest.mark.asyncio
async def test_an_answered_ask_runs_the_exchange(tmp_path: Path, episode_id: str) -> None:
    provider = FakeProvider(has_user_simulator=True, simulator_answer="simulator public reply")
    adapter = _adapter(tmp_path, provider)
    (adapter._workspace_root / "tasks" / "task_plain.py").write_text(fixtures.SCRIPTED_SIMULATOR)
    model = ScriptedModel(["ask", "finish"])
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=model,
        launch=lambda _selector: shim,
    )
    outcome = await runner.run()
    assert outcome.status == "completed", outcome.diagnostic
    assert outcome.bundle_root is not None
    assert verify_bundle(outcome.bundle_root).valid
    assert model.histories[1][0].ask_answer == "simulator public reply"


@pytest.mark.asyncio
async def test_an_infeasible_task_is_refused_before_anything_is_allocated(
    tmp_path: Path, episode_id: str
) -> None:
    """Round-1 review F4: the infeasible exclusion is enforced, not just prose.

    The runner never delivers the terminal action, so OSWorld's action_history
    never receives FAIL and a correct refusal would grade 0. Refusing the run
    is honest; fabricating the FAIL would be score fraud. The refusal must land
    BEFORE allocation, so nothing has to be cleaned up after it.
    """

    from lop_osworld_v2_adapter.adapter import InfeasibleTaskExcluded

    workspace = tmp_path / "workspace"
    (workspace / "tasks").mkdir(parents=True, exist_ok=True)
    (workspace / "tasks" / "task_infeasible.py").write_text(fixtures.INFEASIBLE)
    provider = FakeProvider()
    adapter = OSWorldV2Adapter(provider_factory=lambda: provider, workspace_root=workspace)

    await adapter.prepare(
        PrepareParams(
            operation_id=f"prepare-{episode_id}",
            episode_id=episode_id,
            secret_refs=(),
            infra_values=_INFRA_VALUES,
        )
    )
    with pytest.raises(InfeasibleTaskExcluded):
        await adapter.reset_start(
            ResetStartParams(
                operation_id=f"reset-{episode_id}",
                task_id="task_infeasible",
                episode_id=episode_id,
                artifact_root=str(tmp_path / "artifacts"),
            )
        )
    # Nothing was allocated, so there is nothing to leak.
    assert provider.allocated is False


@pytest.mark.asyncio
async def test_a_blind_guest_costs_a_re_read_not_the_episode(
    tmp_path: Path, episode_id: str
) -> None:
    """The REAL adapter, blinded mid-episode, must recover without re-acting.

    This is the failure that killed five paid episodes: the guest's screenshot
    server stops answering, ``_get_obs`` yields no frame, and the adapter
    refuses to build a frameless observation for a computer-use model. The
    actions had already landed, so the correct outcome is a re-read, not a
    destroyed episode.
    """

    # Blind AFTER reset_start's good frame, so the outage starts mid-episode
    # as the real one did. Two blind reads: the first step's read-back fails,
    # its first resume fails, the second resume succeeds -- inside the default
    # 3-attempt bound.
    provider = FakeProvider(scripted_score=1.0, blind_observations=2, blind_after_observe_calls=1)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)

    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path, observation_retry_delay=0.0),
        selector=selector,
        # "type" rather than "step": a wait compiles to no guest statements,
        # so it could not show whether a resume re-applied the batch. A typed
        # keystroke is a real mutation, and re-applying it would be visible.
        model=ScriptedModel(["type", "type", "finish"]),
        launch=lambda _selector: shim,
    )

    outcome = await runner.run()

    assert outcome.status == "completed", outcome.diagnostic
    assert outcome.score is not None and outcome.score.binary == 1
    assert outcome.rescue_required is False
    root = outcome.bundle_root
    assert root is not None
    report = verify_bundle(root)
    assert report.valid, [issue.code for issue in report.issues]
    assert report.counters is not None
    assert report.counters.environment_step_count == 2

    # THE SAFETY PROPERTY, at the adapter's own boundary: a resumed call must
    # re-read WITHOUT re-issuing the guest statements. Each step types once, so
    # a re-applied batch would type the same keystrokes again.
    assert len(provider.executed_statements) == 2

    # The re-reads really happened: 1 reset + 2 failed + 2 successful.
    assert provider.observe_calls == 5


# ---------------------------------------------------------------------------
# The re-bind seam's cross-module precondition, pinned against the REAL adapter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_recovery_seam_answers_the_last_accepted_snapshot(
    tmp_path: Path, episode_id: str
) -> None:
    """``session_arm._make_recover``'s precondition, with the real adapter.

    The session arm's re-bind calls ``VerifiedAdapterSession.observe`` after an
    execute failure the adapter declared committed (``phase ==
    "observation"``). That recovery works only because two invariants hold
    ACROSS modules, neither of which the arm's own recovery tests can see --
    they all drive a fake adapter:

    * the REAL worker's ``observe`` answers the LAST ACCEPTED observation, and
      a failed read-back does not advance it (``OSWorldV2Adapter.execute``
      moves its sequence only after a successful build); and
    * ``HostVerifier.verify_current_snapshot`` accepts it -- the re-read must
      EQUAL the parent's current observation, not merely resemble it.

    An adapter that advanced its observation on a failed read-back, or that
    answered ``observe`` with a live re-read, would silently turn every
    recovery into ``bridge-wedged`` + rescue. This pins both halves against
    the real adapter, blinded exactly on the execute read-back.
    """

    provider = FakeProvider(
        scripted_score=1.0,
        blind_observations=1,
        blind_after_observe_calls=1,
    )
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    verifier = HostVerifier("task_plain", episode_id, artifacts)
    session = VerifiedAdapterSession(shim, verifier)  # type: ignore[arg-type]
    session.mark_rescue_persisted("a" * 64)

    # The production order: prepare is declarative; reset_start allocates and
    # yields observation zero, read through the same ``observe`` the recovery
    # re-uses.
    await session.prepare(
        PrepareParams(
            operation_id="op-prepare",
            episode_id=episode_id,
            secret_refs=(),
            infra_values=_INFRA_VALUES,
        ),
        timeout=10.0,
    )
    reset = await session.reset_start(
        ResetStartParams(
            operation_id="op-reset",
            task_id="task_plain",
            episode_id=episode_id,
            artifact_root=str(artifacts),
        ),
        timeout=10.0,
    )
    initial = reset.observation
    assert initial.sequence == 0

    batch = ActionBatch(
        protocol_version=PROTOCOL_VERSION,
        task_id="task_plain",
        episode_id=episode_id,
        observation_id=initial.observation_id,
        actions=(TypeAction(observation_id=initial.observation_id, text="x"),),
    )
    params = ExecuteParams(
        operation_id="op-exec-1",
        action_batch_id=canonical_digest("adapter-action-batch-v1", batch),
        action_batch=batch,
    )

    # The committed failure the recovery answers: the guest really moved (one
    # statement ran) and only the read-back died -- blindness starts at the
    # execute read-back, after reset_start's honest frame.
    with pytest.raises(RpcRemoteError) as failure:
        await session.execute(params, timeout=10.0)
    assert failure.value.detail is not None
    assert failure.value.detail.phase == "observation"
    assert len(provider.executed_statements) == 1
    assert provider.observe_calls == 2  # reset + the failed read-back

    # Half one: the recovery's own call answers the last accepted observation
    # -- equal to what the verifier already holds -- and the parent's equality
    # check ACCEPTS it (the call would raise otherwise). It is served from the
    # worker's stored state: a live re-read could not equal the current
    # observation, and would wedge every recovery.
    recovered = await session.observe(ObserveParams(episode_id=episode_id), timeout=10.0)
    assert recovered.observation == initial
    assert recovered.observation.sequence == initial.sequence
    assert provider.observe_calls == 2

    # Half two: the failed read-back consumed NOTHING, so the next successful
    # read comes back as the exact next sequence -- the no-skip property the
    # resume path is built on.
    resumed = await session.resume_observation(
        params.model_copy(update={"operation_id": "op-exec-1-resume"}),
        timeout=10.0,
    )
    assert resumed.observation.sequence == 1
    assert verifier.current_observation == resumed.observation
    assert provider.observe_calls == 3


@pytest.mark.asyncio
async def test_a_probed_ambiguous_delivery_continues_instead_of_wedging(
    tmp_path: Path, episode_id: str
) -> None:
    """The guest restarted, the probe answered, the episode lives.

    The REAL adapter mid-episode, with its control server dropping one
    in-flight execute (``delivery=ambiguous``) and then serving again -- the
    incident's own shape (ep-fec998d9dec5, after 330 applied batches). The
    session is wired with a re-bind budget, so the failure is CLEARED by one
    bounded probe of the guest control server instead of poisoning; the
    read-only ``observe`` re-bind then re-establishes the binding the
    committed class already gets, and the next execute runs exactly once.
    """

    from local_operator.evaluation.adapters.supervisor import AmbiguousRebindCleared

    provider = FakeProvider(scripted_score=1.0, transport_failures=1)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    verifier = HostVerifier("task_plain", episode_id, artifacts)
    rescue_required: list[bool] = []
    session = VerifiedAdapterSession(
        shim,  # pyright: ignore[reportArgumentType]
        verifier,
        rescue_required=lambda: rescue_required.append(True),
        ambiguous_rebind_budget=2,
    )
    session.mark_rescue_persisted("a" * 64)

    await session.prepare(
        PrepareParams(
            operation_id="op-prepare",
            episode_id=episode_id,
            secret_refs=(),
            infra_values=_INFRA_VALUES,
        ),
        timeout=10.0,
    )
    reset = await session.reset_start(
        ResetStartParams(
            operation_id="op-reset",
            task_id="task_plain",
            episode_id=episode_id,
            artifact_root=str(artifacts),
        ),
        timeout=10.0,
    )
    initial = reset.observation
    assert initial.sequence == 0

    batch = ActionBatch(
        protocol_version=PROTOCOL_VERSION,
        task_id="task_plain",
        episode_id=episode_id,
        observation_id=initial.observation_id,
        actions=(TypeAction(observation_id=initial.observation_id, text="x"),),
    )
    params = ExecuteParams(
        operation_id="op-exec-1",
        action_batch_id=canonical_digest("adapter-action-batch-v1", batch),
        action_batch=batch,
    )

    with pytest.raises(AmbiguousRebindCleared) as cleared:
        await session.execute(params, timeout=10.0)
    assert cleared.value.attempt == 1
    assert cleared.value.attempts == 2
    # The original wire error rides the clearance, token and all.
    original = cleared.value.original
    assert isinstance(original, RpcRemoteError)
    assert original.detail is not None
    assert "delivery=ambiguous" in original.detail.message
    assert original.detail.phase == "unknown"

    # The probe really asked the guest's control server, and the failed
    # delivery applied NOTHING (the fake fails before any statement runs).
    assert provider.probe_calls == 1
    assert provider.executed_statements == []

    # The recovery's read-only call answers the last accepted observation, as
    # it does for the committed class -- the binding is re-established.
    recovered = await session.observe(ObserveParams(episode_id=episode_id), timeout=10.0)
    assert recovered.observation == initial

    # The next execute runs the batch ONCE -- the failed delivery is not
    # replayed, and the episode continues on a live guest.
    resumed = await session.execute(
        params.model_copy(update={"operation_id": "op-exec-2"}), timeout=10.0
    )
    assert resumed.observation.sequence == 1
    assert len(provider.executed_statements) == 1
    assert not shim.terminated and rescue_required == []


@pytest.mark.asyncio
async def test_an_ambiguous_delivery_with_a_dead_guest_fails_fast_as_before(
    tmp_path: Path, episode_id: str
) -> None:
    """The conservative rule: probe fails -> today's ending, unchanged.

    The SAME ambiguous delivery, but the guest is genuinely gone (the probe's
    bounded GET does not answer): the ORIGINAL error is raised untouched, the
    session is poisoned, rescue is demanded, and no ``observe`` re-bind runs.
    A genuinely dead guest must fail exactly as it does today -- the probe
    only ever ADDS a way to continue.
    """

    from local_operator.evaluation.adapters.supervisor import SupervisionError

    provider = FakeProvider(scripted_score=1.0, transport_failures=1, probe_reachable=False)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    verifier = HostVerifier("task_plain", episode_id, artifacts)
    rescue_required: list[bool] = []
    session = VerifiedAdapterSession(
        shim,  # pyright: ignore[reportArgumentType]
        verifier,
        rescue_required=lambda: rescue_required.append(True),
        ambiguous_rebind_budget=2,
    )
    session.mark_rescue_persisted("a" * 64)

    await session.prepare(
        PrepareParams(
            operation_id="op-prepare",
            episode_id=episode_id,
            secret_refs=(),
            infra_values=_INFRA_VALUES,
        ),
        timeout=10.0,
    )
    reset = await session.reset_start(
        ResetStartParams(
            operation_id="op-reset",
            task_id="task_plain",
            episode_id=episode_id,
            artifact_root=str(artifacts),
        ),
        timeout=10.0,
    )
    initial = reset.observation

    batch = ActionBatch(
        protocol_version=PROTOCOL_VERSION,
        task_id="task_plain",
        episode_id=episode_id,
        observation_id=initial.observation_id,
        actions=(TypeAction(observation_id=initial.observation_id, text="x"),),
    )
    params = ExecuteParams(
        operation_id="op-exec-1",
        action_batch_id=canonical_digest("adapter-action-batch-v1", batch),
        action_batch=batch,
    )

    with pytest.raises(RpcRemoteError) as failure:
        await session.execute(params, timeout=10.0)
    # The untouched original: still the adapter's ambiguous verdict.
    assert failure.value.detail is not None
    assert failure.value.detail.phase == "unknown"
    assert "delivery=ambiguous" in failure.value.detail.message

    assert provider.probe_calls == 1
    assert shim.terminated and rescue_required == [True]
    with pytest.raises(SupervisionError, match="poisoned"):
        await session.observe(ObserveParams(episode_id=episode_id), timeout=10.0)


@pytest.mark.asyncio
async def test_adapter_owned_responder_override_fails_before_prepare(
    tmp_path: Path, episode_id: str
) -> None:
    provider = FakeProvider(has_user_simulator=True)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    shim = _AdapterSupervisorShim(adapter, selector)
    outcome = await EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=ScriptedModel(["ask"]),
        responder=RecordingResponder("host substitute"),
        launch=lambda _: shim,
    ).run()
    assert outcome.status == "failed_pre_bundle", outcome.diagnostic
    assert outcome.diagnostic is not None and "cannot override" in outcome.diagnostic
    assert not provider.allocated and adapter._plan is None
    assert shim.terminated


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, "public answer"])
async def test_simulator_is_called_once_and_host_finish_is_refused(
    tmp_path: Path, answer: str | None
) -> None:
    from unittest.mock import AsyncMock

    from lop_osworld_v2_adapter import taskfile

    from local_operator.evaluation.adapters.api import AskUserExchangeParams

    provider = FakeProvider(has_user_simulator=True)
    provider.respond = AsyncMock(return_value=answer)
    adapter = _adapter(tmp_path, provider)
    adapter._provider = provider
    adapter._task = taskfile.load_static(
        fixtures.SCRIPTED_SIMULATOR.encode(), module_name="synthetic.py"
    )
    begin = AskUserExchangeParams(
        operation_id="begin", episode_id="episode", ask_id="ask", prompt="Public question?"
    )
    result = await adapter.ask_user_exchange(begin)
    assert result.accepted == (answer is not None) and result.answer == answer
    assert result.request_digest == begin.request_digest
    provider.respond.assert_awaited_once_with("Public question?")
    with pytest.raises(ValueError, match="adapter-owned"):
        await adapter.ask_user_exchange(begin.model_copy(update={"answer": "host substitute"}))
    provider.respond.assert_awaited_once()
    adapter._task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="synthetic.py")
    refused = await adapter.ask_user_exchange(begin.model_copy(update={"ask_id": "no-simulator"}))
    assert not refused.accepted and refused.answer is None
    provider.respond.assert_awaited_once()


# ---------------------------------------------------------------------------
# A blind read's account reaches the SEALED bundle's error detail
# ---------------------------------------------------------------------------

# What the AWS provider derives from upstream's failed-attempt logging: a
# closed set of facts, never upstream's own words (``providers.aws``).
_BLIND_CAUSE = (
    "screenshot unavailable: upstream_failures=3 kinds=status,status,status "
    "codes=502,502,502 first_ms=14 gaps_ms=5004,5002 elapsed_ms=15009"
)


async def _run_blind_episode(
    tmp_path: Path, episode_id: str, *, blind_cause: str | None
) -> tuple[Any, Path, str]:
    """Drive one episode into an exhausted-observation failure and read its detail.

    ``blind_after_observe_calls=1`` keeps reset_start's frame honest, so the run
    fails where the paid canary runs did: mid-episode, on the read-back after a
    committed batch, with every earlier step already paid for.
    """

    provider = FakeProvider(
        scripted_score=1.0,
        # More blind reads than the runner has attempts, so recovery is
        # exhausted and the ORIGINAL failure is the one recorded.
        blind_observations=5,
        blind_after_observe_calls=1,
        blind_cause=blind_cause,
    )
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path, observation_retry_delay=0.0),
        selector=selector,
        model=ScriptedModel(["step", "step", "finish"]),
        launch=lambda _selector: _AdapterSupervisorShim(adapter, selector),
    )
    outcome = await runner.run()
    assert outcome.status == "failed", outcome.diagnostic
    assert outcome.diagnostic is not None and "no screenshot frame" in outcome.diagnostic
    root = outcome.bundle_root
    assert root is not None
    report = verify_bundle(root)
    assert report.valid, [issue.code for issue in report.issues]
    fatal = [error for error in payloads(root, ErrorPayload) if not error.retryable]
    assert len(fatal) == 1
    detail = fatal[0].detail_artifact
    assert detail is not None
    return outcome, root, (root / "artifacts" / detail.sha256).read_bytes().decode()


@pytest.mark.asyncio
async def test_a_blind_reads_cause_reaches_the_sealed_error_detail(
    tmp_path: Path, episode_id: str
) -> None:
    """The whole point of the change: a crash bundle can now say WHY.

    The two canary episodes recorded only the fixed string, so nothing in the
    bundle could prove or refute the mechanism. With a cause, the sealed detail
    carries the provider's bounded facts -- attempt count, status codes, and the
    gaps that separate a refused request from one that burned its timeout.
    """

    _, root, text = await _run_blind_episode(tmp_path, episode_id, blind_cause=_BLIND_CAUSE)

    # The message the harness journals is unchanged...
    assert "environment returned no screenshot frame" in text
    # ...and the provider's own account rides beside it, attributed.
    assert "ObservationCauseError" in text
    assert _BLIND_CAUSE in text
    # The degraded reads are still journalled, so the bundle shows the faltering
    # environment rather than a suspiciously quiet failure.
    retries = [
        json.loads(line) for line in (root / "events.jsonl").read_text().splitlines() if line
    ]
    assert any(
        event["kind"] == "error"
        and event["payload"]["diagnostic_code"] == "observation-phase-retry"
        for event in retries
    )


@pytest.mark.asyncio
async def test_a_blind_read_without_a_cause_keeps_the_pre_cause_detail(
    tmp_path: Path, episode_id: str
) -> None:
    """No cause means NO cause: the text must not be embellished or invented."""

    _, _, text = await _run_blind_episode(tmp_path, episode_id, blind_cause=None)

    assert "environment returned no screenshot frame" in text
    assert "ObservationCauseError" not in text
    # Exactly the one cause the crossing always produced -- the ObservationError
    # itself -- with nothing appended to it.
    assert text.count("cause[") == 1
    assert text.count("caused by ") == 1


@pytest.mark.asyncio
async def test_the_surfaced_cause_is_bounded_by_the_wire(tmp_path: Path, episode_id: str) -> None:
    """A pathological cause cannot inflate a bundle past the field bound."""

    _, _, text = await _run_blind_episode(tmp_path, episode_id, blind_cause="x" * 4000)

    cause_line = next(line for line in text.splitlines() if line.startswith("cause[2]: "))
    assert len(cause_line) <= len("cause[2]: ObservationCauseError: ") + MAX_DETAIL_MESSAGE


# ---------------------------------------------------------------------------
# The initial instruction: observe RPC text is the task the model first sees
# ---------------------------------------------------------------------------


class _InstructedProvider(FakeProvider):
    """A FakeProvider whose reset observation carries a CHOSEN instruction.

    Stands in for the environment's post-setup accessor read: the provider
    layer decides the text, and this class lets a runner-level test assert
    WHICH text the first model request actually receives.
    """

    def __init__(self, instruction: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._instruction_override = instruction

    async def observe(self) -> dict[str, Any]:
        raw = await super().observe()
        if self._instruction_override is None:
            raw.pop("instruction", None)
        else:
            raw["instruction"] = self._instruction_override
        return raw


class _RecordingModel(ScriptedModel):
    """A ScriptedModel that keeps every observation handed to ``decide``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.observed: list[Any] = []

    async def decide(self, observation: Any, history: Any, **kwargs: Any) -> Any:
        self.observed.append(observation)
        return await super().decide(observation, history, **kwargs)


FULL_INSTRUCTION = "Neutral task: open the neutral editor, then finish the profile-governed flow."


@pytest.mark.asyncio
async def test_the_full_runtime_instruction_reaches_the_first_model_request(
    tmp_path: Path, episode_id: str
) -> None:
    """The observe RPC's text IS the task the first model request receives.

    The reset observation is the only frame that carries text, so this is the
    whole task delivery path: provider observe -> adapter observation -> the
    runner's first request. Equality against the FULL string (which differs
    from the fake's default) is the discriminating evidence -- a prefix, the
    stale cache or None would all fail it.
    """

    provider = _InstructedProvider(FULL_INSTRUCTION, scripted_score=1.0)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    model = _RecordingModel(["finish"])

    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=model,
        launch=lambda _selector: _AdapterSupervisorShim(adapter, selector),
    )

    outcome = await runner.run()

    assert outcome.status == "completed", outcome.diagnostic
    assert len(model.observed) == 1
    assert model.observed[0].text == FULL_INSTRUCTION


@pytest.mark.asyncio
@pytest.mark.parametrize("instruction", [None, "   "])
async def test_a_reset_without_instruction_text_fails_before_the_model_runs(
    instruction: str | None, tmp_path: Path, episode_id: str
) -> None:
    """Absent (or blank) task text: apparatus refusal, no model call, no score.

    The adapter's initial-text gate must stop the episode BEFORE the first
    model request -- the model is never asked to act on nothing -- and the
    sealed bundle must name the refusal rather than record a scored 0. The
    blank spelling exercises the gate's own normalization (the builder turns
    whitespace into None); the absent spelling is the provider that ships no
    instruction key at all.
    """

    provider = _InstructedProvider(instruction, scripted_score=1.0)
    adapter = _adapter(tmp_path, provider)
    selector = _selector(tmp_path, adapter._workspace_root, adapter)
    model = _RecordingModel(["finish"])

    runner = EpisodeRunner(
        _spec_with_task(episode_id),
        build_config(tmp_path),
        selector=selector,
        model=model,
        launch=lambda _selector: _AdapterSupervisorShim(adapter, selector),
    )

    outcome = await runner.run()

    assert outcome.status == "failed", outcome.diagnostic
    assert model.observed == []
    assert model.calls == 0
    # NOT a score: the sealed artifact must be an unscored crash with
    # ``binary=None`` -- the distinction this gate exists to preserve (a 0
    # would claim the task was run and failed; it never ran).
    assert outcome.score is not None
    assert outcome.score.status == "unscored"
    assert outcome.score.binary is None
    assert outcome.score.reason == "crash"
    root = outcome.bundle_root
    assert root is not None
    report = verify_bundle(root)
    assert report.valid, [issue.code for issue in report.issues]
    fatal = [error for error in payloads(root, ErrorPayload) if not error.retryable]
    assert len(fatal) == 1
    detail = fatal[0].detail_artifact
    assert detail is not None
    text = (root / "artifacts" / detail.sha256).read_bytes().decode()
    assert "InstructionUnavailable" in text


def test_the_adapter_probe_deadline_stays_inside_the_harness_deadline() -> None:
    """The inner guest deadline must remain strictly inside the outer one.

    ``requests`` applies a scalar timeout to the connect and read phases
    separately, so the adapter's own worst case is ~2x its
    ``_PROBE_TIMEOUT_S``; the harness cancels the probe RPC at
    ``AMBIGUOUS_PROBE_TIMEOUT_S`` + the 1 s cancel grace. The constants
    live in different packages and nothing imports one from the other --
    this assertion is the only tie, so a later tune of either cannot
    silently turn "answered reachable: false" into a cancelled probe.
    (agent review round 1, cross-package nit.)
    """

    from lop_osworld_v2_adapter.adapter import _PROBE_TIMEOUT_S

    from local_operator.evaluation.adapters.supervisor import AMBIGUOUS_PROBE_TIMEOUT_S

    assert _PROBE_TIMEOUT_S * 2 < AMBIGUOUS_PROBE_TIMEOUT_S


def _tool_path_infra(value: str) -> tuple[ScopedInfraValue, ...]:
    return _INFRA_VALUES + (
        ScopedInfraValue(name="EVALUATOR_TOOL_PATH", purpose="benchmark_compute", value=value),
    )


@pytest.mark.asyncio
async def test_prepare_applies_a_declared_tool_path_and_refuses_one_in_the_workspace(
    tmp_path: Path, episode_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``prepare`` is where the worker gains its PATH, and where a directory
    the episode can write to is refused before any state is minted."""

    from lop_osworld_v2_adapter.provisioning import ProvisioningError

    monkeypatch.delenv("PATH", raising=False)
    tools = tmp_path / "tools"
    tools.mkdir()

    def params(value: str) -> PrepareParams:
        return PrepareParams(
            operation_id=f"prepare-{episode_id}",
            episode_id=episode_id,
            secret_refs=(),
            infra_values=_tool_path_infra(value),
        )

    refused = _adapter(tmp_path, FakeProvider())
    inside = tmp_path / "workspace" / "tasks"
    with pytest.raises(ProvisioningError, match="EVALUATOR_TOOL_PATH"):
        await refused.prepare(params(str(inside)))
    assert "PATH" not in os.environ and refused._refs is None

    adapter = _adapter(tmp_path, FakeProvider())
    await adapter.prepare(params(str(tools)))
    assert os.environ["PATH"].split(os.pathsep) == [*os.defpath.split(os.pathsep), str(tools)]


@pytest.mark.asyncio
async def test_reset_start_refuses_a_tool_path_inside_the_episode_root(
    tmp_path: Path, episode_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The artifact root is first named at ``reset_start``; a tool directory
    under it is refused there, still before anything is allocated."""

    from lop_osworld_v2_adapter.provisioning import ProvisioningError

    monkeypatch.delenv("PATH", raising=False)
    artifacts = tmp_path / "artifacts"
    (artifacts / "bin").mkdir(parents=True)
    provider = FakeProvider()
    adapter = _adapter(tmp_path, provider)
    await adapter.prepare(
        PrepareParams(
            operation_id=f"prepare-{episode_id}",
            episode_id=episode_id,
            secret_refs=(),
            infra_values=_tool_path_infra(str(artifacts / "bin")),
        )
    )
    with pytest.raises(ProvisioningError, match="is inside"):
        await adapter.reset_start(
            ResetStartParams(
                operation_id=f"reset-{episode_id}",
                task_id="task_plain",
                episode_id=episode_id,
                artifact_root=str(artifacts),
            )
        )
    assert provider.allocated is False


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "incompatible",
        "timeout",
        "timeout-fallback",
        "unsafe",
        "ready",
        "cancelled",
        "unrelated",
        "other-release",
        "drifted",
    ],
)
@pytest.mark.asyncio
async def test_host_scorer_preflight_at_reset(
    tmp_path: Path, episode_id: str, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Drive the production reset branch; neither native imports nor AWS run."""
    from lop_osworld_v2_adapter.provisioning import ProvisioningError

    task_id = "task_plain" if case == "unrelated" else "task_103"
    known_release = b'{"release":"synthetic-v2.1"}'
    monkeypatch.setattr(
        scorer_preflight, "_FREECAD_RELEASE", hashlib.sha256(known_release).hexdigest()
    )
    workspace = tmp_path / "workspace"
    (workspace / "tasks").mkdir(parents=True)
    source = ('raise RuntimeError("preflight imported a task")\n' + fixtures.PLAIN).encode()
    (workspace / "tasks" / f"{task_id}.py").write_bytes(source)
    if case != "drifted":
        monkeypatch.setitem(
            scorer_preflight._FREECAD_TASKS, "task_103", ("103", hashlib.sha256(source).hexdigest())
        )
    (workspace / "benchmark_release.json").write_bytes(
        b'{"release":"other"}' if case == "other-release" else known_release
    )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    tools = tmp_path / "operator-tools"
    tools.mkdir()
    python = tools / "python"
    python.touch()
    library = tools / "lib"
    library.mkdir()
    if case == "unsafe":
        (artifacts / "caller-lib").mkdir()
        library = tools / "masquerading-lib"
        library.symlink_to(artifacts / "caller-lib", target_is_directory=True)
    runtime = scorer_preflight.FreeCADRuntime("103", python, (library,))
    launcher = tools / "launcher"
    launcher.touch()

    def candidates(scorer_id: str) -> tuple[scorer_preflight.FreeCADRuntime, ...]:
        assert scorer_id == "103"
        assert case not in {"unrelated", "other-release", "drifted"}
        assert vendor_bridge.GITLAB_TOKEN_ENV not in os.environ
        if case == "timeout-fallback":
            return scorer_preflight.FreeCADRuntime("103", launcher, (library,)), runtime
        return () if case == "missing" else (runtime,)

    monkeypatch.setattr(scorer_preflight, "_standard_candidates", candidates)
    now = 0.0
    # Spend the full granted timeout in virtual time; do not patch asyncio's clock.
    monkeypatch.setattr(scorer_preflight, "time", SimpleNamespace(monotonic=lambda: now))
    python_key, lib_key = "TASK_103_FREECAD_PYTHON", "TASK_103_FREECAD_LIB"
    for name in (python_key, lib_key, vendor_bridge.GITLAB_TOKEN_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AMBIENT_PROBE_CANARY", "must-not-be-inherited")
    probe_calls: list[tuple[str, Path, float]] = []

    def run_probe(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        nonlocal now
        assert case in {"ready", "cancelled", "incompatible", "timeout", "timeout-fallback"}
        assert argv[0] in {str(python), str(launcher)} and argv[1] == "-c"
        assert argv[2].startswith("import FreeCAD, Part,")
        assert vendor_bridge.GITLAB_TOKEN_ENV not in os.environ
        env = kwargs["env"]
        assert set(env) <= {
            "HOME",
            "PYTHONPATH",
            "PATH",
            "LC_ALL",
            "TMPDIR",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        }
        assert env["PYTHONPATH"] == str(library)
        assert kwargs["cwd"] == Path(env["HOME"])
        assert not list(kwargs["cwd"].iterdir())
        assert 0 < kwargs["timeout"] <= scorer_preflight._IMPORT_BUDGET_S
        probe_calls.append((argv[0], kwargs["cwd"], kwargs["timeout"]))
        if case == "timeout" or argv[0] == str(launcher):
            now += kwargs["timeout"]
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 1 if case == "incompatible" else 0)

    monkeypatch.setattr(scorer_preflight.subprocess, "run", run_probe)

    class GuestStub(FakeProvider):
        async def observe(self) -> Any:
            assert python_key not in os.environ and lib_key not in os.environ
            return await super().observe()

    guest = GuestStub()
    builds: list[aws.AwsProvider] = []

    def build_provider(adapter: OSWorldV2Adapter) -> aws.AwsProvider:
        assert python_key not in os.environ and lib_key not in os.environ
        provider = cast(aws.AwsProvider, adapter._build_aws_provider())
        monkeypatch.setattr(provider, "allocate", guest.allocate)
        monkeypatch.setattr(provider, "observe", guest.observe)
        builds.append(provider)
        return provider

    # Keep production runtime handoff and evaluate(); stub only guest setup/I/O.
    monkeypatch.setattr(OSWorldV2Adapter, "_build_provider", build_provider)
    monkeypatch.setattr(OSWorldV2Adapter, "_verify_inputs_root", lambda _adapter: None)
    monkeypatch.setattr(aws, "build_clients", lambda *_: object())
    adapter = OSWorldV2Adapter(workspace_root=workspace)
    await adapter.prepare(
        PrepareParams(
            operation_id=f"prepare-{episode_id}",
            episode_id=episode_id,
            secret_refs=(),
            infra_values=_INFRA_VALUES,
        )
    )
    reset = ResetStartParams(
        operation_id=f"reset-{episode_id}",
        episode_id=episode_id,
        task_id=task_id,
        artifact_root=str(artifacts),
        secrets=tuple(
            ResolvedSecret(name=name, value="synthetic")
            for name in (
                vendor_bridge.GITLAB_TOKEN_ENV,
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
            )
        ),
    )
    if case in {"missing", "incompatible", "timeout", "unsafe", "drifted"}:
        with pytest.raises(ProvisioningError, match="Host FreeCAD Python"):
            await adapter.reset_start(reset)
        assert not builds and not guest.allocated
        assert vendor_bridge.GITLAB_TOKEN_ENV not in os.environ
    else:
        await adapter.reset_start(reset)
        assert len(builds) == 1 and guest.allocated
        assert python_key not in os.environ and lib_key not in os.environ
    attempted = [executable for executable, _, _ in probe_calls]
    if case == "timeout-fallback":
        assert attempted == [str(launcher), str(python)]
        assert sum(timeout for _, _, timeout in probe_calls) <= scorer_preflight._IMPORT_BUDGET_S
    elif case in {"ready", "cancelled", "incompatible", "timeout"}:
        assert attempted == [str(python)]
    else:
        assert not attempted
    assert all(not path.exists() for _, path, _ in probe_calls)
    if case not in {"ready", "cancelled", "timeout-fallback"}:
        return

    score = ScoreParams(operation_id=f"score-{episode_id}", episode_id=episode_id)
    monkeypatch.setenv(python_key, "previous-value")
    if case == "cancelled":
        await _cancel_score_while_evaluator_is_running(
            adapter,
            builds[0],
            score,
            monkeypatch,
            (python_key, lib_key),
            (str(python), str(library)),
        )
    else:

        def evaluate() -> Any:
            assert os.environ[python_key] == str(python)
            assert os.environ[lib_key] == str(library)
            raise RuntimeError("synthetic score failure")

        builds[0]._env = SimpleNamespace(evaluate=evaluate)
        with pytest.raises(RuntimeError, match="synthetic score failure"):
            await adapter.score(score)
    assert os.environ[python_key] == "previous-value"
    assert lib_key not in os.environ


async def _cancel_score_while_evaluator_is_running(
    adapter: OSWorldV2Adapter,
    provider: aws.AwsProvider,
    score: ScoreParams,
    monkeypatch: pytest.MonkeyPatch,
    keys: tuple[str, str],
    expected: tuple[str, str],
) -> None:
    loop = asyncio.get_running_loop()
    entered, read_selectors = asyncio.Event(), Event()
    worker: asyncio.Task[Any] | None = None
    observed: tuple[str | None, str | None] | None = None
    deadlock_guard_s = 30

    async def retain_worker(callback: Callable[[], Any]) -> Any:
        nonlocal worker
        # Retain the real thread result so the test can join it after cancelling
        # score(). Shield only this handle, not the provider or score await.
        worker = asyncio.create_task(asyncio.to_thread(callback))
        return await asyncio.shield(worker)

    def evaluate() -> tuple[str | None, str | None]:
        loop.call_soon_threadsafe(entered.set)
        assert read_selectors.wait(deadlock_guard_s), "test never released evaluator"
        return os.environ.get(keys[0]), os.environ.get(keys[1])

    monkeypatch.setattr(aws, "asyncio", SimpleNamespace(to_thread=retain_worker))
    provider._env = SimpleNamespace(evaluate=evaluate)
    score_task = asyncio.create_task(adapter.score(score))
    try:
        await asyncio.wait_for(entered.wait(), timeout=deadlock_guard_s)
        score_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await score_task
    finally:
        read_selectors.set()
        if not score_task.done():
            score_task.cancel()
        await asyncio.gather(score_task, return_exceptions=True)
        if worker is not None:
            observed = await asyncio.wait_for(worker, timeout=deadlock_guard_s)
    assert worker is not None
    assert observed == expected
