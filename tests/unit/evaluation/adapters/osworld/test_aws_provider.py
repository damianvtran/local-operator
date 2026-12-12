"""AwsProvider against botocore's Stubber: the boto3 call shapes, in order.

No cloud calls are made; one control-boundary test uses loopback HTTP.
Every EC2 / Scheduler call is answered by a
``Stubber`` that ALSO asserts the request parameters, so these tests pin the
exact ``run_instances`` shape (ClientToken, both TagSpecifications, the
adapter tag the TTL role's condition requires), the schedule shape, and the
teardown confirmation loop. The failure paths are the point: a lease that
cannot be created must terminate the instance and raise; an instance that
lingers in ``shutting-down`` must report ``terminate-unconfirmed`` rather than
``instance-terminated``; a missing schedule must read as ``schedule-absent``.

The clock is virtual: ``sleep`` is injected and ``time.monotonic`` is patched
so the polling loops run in microseconds, and no assertion depends on wall
time (AGENTS.md "Timing, flakes").
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import pwd
import re
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.stub import ANY, Stubber
from lop_osworld_v2_adapter import (
    cleanup,
    fleet,
    guest_disk,
    guest_xcursor,
    provisioning,
    scoring,
    taskfile,
)
from lop_osworld_v2_adapter.observation import SCREENSHOT_CAUSE_KEY
from lop_osworld_v2_adapter.providers import aws as aws_mod
from lop_osworld_v2_adapter.providers.aws import (
    AllocationError,
    AwsCredentials,
    AwsProvider,
    GuestExecutionError,
    ReadinessTimeout,
    _Clients,
    ttl_seconds_for,
)
from lop_osworld_v2_adapter.providers.base import (
    DEFAULT_ACTION_DELAY_S,
    GUEST_COMMAND_TIMEOUT_S,
    MAX_OBSERVATION_CAUSE,
    InstructionUnavailable,
    guest_deadline_for,
)

from local_operator import computer_input
from local_operator.evaluation.adapters import rpc as adapter_rpc
from local_operator.evaluation.adapters.api import ScopedInfraValue
from tests.unit.evaluation.adapters.osworld import fixtures

REGION = "us-east-1"
EPISODE = "ep-aws-test"
LEASE = cleanup.ATTEMPT_PREFIX + "1" * 32
_FLEET: dict[str, str] = {}
# The episode-owned, absolute, workspace-external cache root the adapter mints
# in reset_start. Tests pass a fresh tmp path; allocate refuses without one.
_CACHE_ROOT_ARG = "cache_root"


@pytest.fixture(autouse=True)
def _hermetic_aws(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """No ambient AWS configuration may reach these tests.

    The developer's shell may export ``AWS_PROFILE`` (a profile the CI runner
    does not have) or a default region; botocore reads both at client
    construction. Pointing the config and credentials files at empty paths
    and dropping the profile makes the tests hermetic AND pins the property
    the provider relies on: it is built from explicit values, not the
    environment.

    ``AWS_DEFAULT_PROFILE`` is in the list because botocore reads it as well
    as ``AWS_PROFILE``, and a docstring promising "no ambient AWS
    configuration" is simply wrong until it covers every variable the client
    reads: a developer with only that one exported got 24 ``ProfileNotFound``
    failures on a tree that is green on CI.
    """

    for name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_DEFAULT_REGION", "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setitem(_FLEET, fleet.RUN, "test-run")
    monkeypatch.setitem(_FLEET, fleet.LEDGER, str(tmp_path / "fleet.db"))
    monkeypatch.setitem(_FLEET, fleet.HOURS, "2")
    fleet.Fleet.parse(_FLEET).initialize()


INSTANCE = "i-0123456789abcdef0"
CREDS = AwsCredentials(access_key_id="AKIATEST", secret_access_key="marker-secret")


def _infra() -> tuple[ScopedInfraValue, ...]:
    return tuple(
        ScopedInfraValue(name=name, purpose="benchmark_compute", value=value)
        for name, value in (
            *_FLEET.items(),
            ("AWS_REGION", REGION),
            ("AWS_SUBNET_ID", "subnet-1"),
            ("AWS_SECURITY_GROUP_ID", "sg-1"),
            ("AWS_SCHEDULER_ROLE_ARN", "arn:aws:iam::1:role/ttl"),
            ("OSWORLD_CLIENT_PASSWORD", "pw"),
            ("OSWORLD_FILE_BASE_URL", "https://assets"),
        )
    )


def _plan() -> provisioning.ProvisioningPlan:
    task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")
    return provisioning.resolve(task, episode_id=EPISODE, infra_values=_infra())


def _task() -> taskfile.TaskDescriptor:
    return taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")


def _cache_root(tmp_path: Path) -> Path:
    """The episode-owned, absolute, workspace-external cache root the adapter
    mints in reset_start. Tests supply a fresh tmp path; allocate refuses
    without one because a missing root re-opens the digest-break defect."""

    root = tmp_path / "osworld-cache" / EPISODE
    root.mkdir(parents=True, exist_ok=True)
    return root


class _Stubs:
    """Two stubbed clients plus scripted HTTP probers and a virtual clock.

    ``guest_posts`` records every ``/execute`` body the provider sent, which is
    how the disk-preparation tests assert on what ran in the guest without a
    network. ``guest_responses`` scripts the replies: a mapping from a substring
    of the posted command to the body to return, so a test names only the step
    it cares about and every other step gets the benign default.
    """

    def __init__(self, *, http_codes: list[int] | None = None) -> None:
        self.ec2 = boto3.client(
            "ec2", region_name=REGION, aws_access_key_id="x", aws_secret_access_key="y"
        )
        self.scheduler = boto3.client(
            "scheduler", region_name=REGION, aws_access_key_id="x", aws_secret_access_key="y"
        )
        self.ec2_stub = Stubber(self.ec2)
        self.sched_stub = Stubber(self.scheduler)
        self.http_calls: list[str] = []
        self.http_timeouts: list[float] = []
        self._http_codes = list(http_codes or [200])
        self.slept: list[float] = []
        self.now = 0.0

        def http_get(url: str, timeout: float) -> int:
            self.http_calls.append(url)
            self.http_timeouts.append(timeout)
            return self._http_codes.pop(0) if len(self._http_codes) > 1 else self._http_codes[0]

        self.guest_posts: list[dict[str, Any]] = []
        self.guest_responses: list[tuple[str, dict[str, Any] | Exception]] = []
        # Enough free space that preparation is a no-op unless a test says
        # otherwise: every pre-existing allocate test wants the old behaviour.
        self.guest_default: dict[str, Any] | Exception = {
            "returncode": 0,
            "output": str(64 * 1024**3),
            "error": "",
        }

        def http_post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
            self.guest_posts.append(payload)
            script = " ".join(payload.get("command", []))
            for needle, response in self.guest_responses:
                if needle in script:
                    if isinstance(response, Exception):
                        raise response
                    return response
            if isinstance(self.guest_default, Exception):
                raise self.guest_default
            return self.guest_default

        self.clients = _Clients(
            ec2=self.ec2,
            scheduler=self.scheduler,
            http_get=http_get,
            http_post_json=http_post_json,
        )

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def monotonic(self) -> float:
        return self.now

    def __enter__(self) -> "_Stubs":
        self.ec2_stub.activate()
        self.sched_stub.activate()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.ec2_stub.deactivate()
        self.sched_stub.deactivate()


def _provider(stubs: _Stubs, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> AwsProvider:
    monkeypatch.setattr(aws_mod.time, "monotonic", stubs.monotonic)
    # The instance_running waiter sleeps on its own; make that instant too.
    monkeypatch.setattr("botocore.waiter.time.sleep", lambda _s: None)
    return AwsProvider(
        CREDS,
        region=REGION,
        lease_ref=LEASE,
        ttl_seconds=3600,
        clients=stubs.clients,
        sleep=stubs.sleep,
        **kwargs,
    )


def _tags(plan: provisioning.ProvisioningPlan) -> list[dict[str, str]]:
    assert plan.tag_dict()["osworld:run"] == "test-run"
    return [{"Key": k, "Value": v} for k, v in (*plan.tags, ("lop:lease", LEASE))]


def _expect_describe_images(stubs: _Stubs) -> None:
    stubs.ec2_stub.add_response(
        "describe_images",
        {
            "Images": [
                {
                    "ImageId": _plan().ami_id,
                    "RootDeviceName": "/dev/sda1",
                    "BlockDeviceMappings": [
                        {"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 30}},
                    ],
                }
            ]
        },
        {"ImageIds": [_plan().ami_id]},
    )


def _expect_run_instances(
    stubs: _Stubs,
    plan: provisioning.ProvisioningPlan | None = None,
    *,
    volume_gb: int | None = None,
    throughput: int = 1000,
) -> None:
    # ``plan`` defaults to the standard one so every existing caller is
    # unchanged; a caller testing a resolved override passes its own.
    plan = plan if plan is not None else _plan()
    # ``volume_gb`` is separate from ``plan`` because the size AWS receives is
    # not always the plan's: with ``plan.volume_gb`` None the provider resolves
    # it from the AMI (40 = OSWorld's floor, which the AMI's 30 does not
    # lower). Defaulting to that keeps every existing caller unchanged while
    # letting an override test assert the size actually sent.
    expected_volume = volume_gb if volume_gb is not None else (plan.volume_gb or 40)
    stubs.ec2_stub.add_response(
        "run_instances",
        {"Instances": [{"InstanceId": INSTANCE}]},
        {
            "MaxCount": 1,
            "MinCount": 1,
            "ImageId": plan.ami_id,
            "InstanceType": plan.instance_type,
            "EbsOptimized": True,
            "InstanceInitiatedShutdownBehavior": "terminate",
            "ClientToken": plan.client_token,
            "NetworkInterfaces": [
                {
                    "DeviceIndex": 0,
                    "SubnetId": "subnet-1",
                    "AssociatePublicIpAddress": True,
                    "Groups": ["sg-1"],
                }
            ],
            "BlockDeviceMappings": [
                {
                    "DeviceName": "/dev/sda1",
                    "Ebs": {
                        "VolumeSize": expected_volume,
                        "VolumeType": "gp3",
                        "Throughput": throughput,
                        "Iops": 4000,
                        "DeleteOnTermination": True,
                    },
                }
            ],
            "TagSpecifications": [
                {"ResourceType": "instance", "Tags": _tags(plan)},
                {"ResourceType": "volume", "Tags": _tags(plan)},
            ],
        },
    )


def _expect_create_schedule(stubs: _Stubs) -> None:
    stubs.sched_stub.add_response(
        "create_schedule",
        {"ScheduleArn": "arn:aws:scheduler:us-east-1:1:schedule/default/x"},
        {
            "Name": LEASE,
            "ScheduleExpression": ANY,
            "FlexibleTimeWindow": {"Mode": "OFF"},
            "ActionAfterCompletion": "DELETE",
            "State": "ENABLED",
            "Description": ANY,
            "Target": {
                "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                "RoleArn": "arn:aws:iam::1:role/ttl",
                "Input": json.dumps({"InstanceIds": [INSTANCE]}),
            },
        },
    )


def _instance(state: str, **extra: Any) -> dict[str, Any]:
    return {
        "Reservations": [
            {"Instances": [{"InstanceId": INSTANCE, "State": {"Name": state}, **extra}]}
        ]
    }


def _expect_running(stubs: _Stubs, public_ip: str = "203.0.113.5") -> None:
    # The waiter's describe, then the provider's own describe for the IP.
    stubs.ec2_stub.add_response(
        "describe_instances", _instance("running"), {"InstanceIds": [INSTANCE]}
    )
    stubs.ec2_stub.add_response(
        "describe_instances",
        _instance("running", PublicIpAddress=public_ip),
        {"InstanceIds": [INSTANCE]},
    )


class _UpstreamProviderShape:
    """Mirrors the upstream AWSProvider/AWSVMManager surface the seal covers.

    Each method records that upstream was reached and then calls
    ``boto3.client`` -- which the tests assert never happens, because the
    seal must raise BEFORE any boto3 call.
    """

    def __init__(self) -> None:
        self.reached: list[str] = []

    def _touch_boto3(self, name: str) -> None:
        self.reached.append(name)
        boto3.client("ec2", region_name=REGION)  # pragma: no cover - must be unreachable

    def revert_to_snapshot(self, path_to_vm: str, snapshot_name: str) -> str:
        self._touch_boto3("revert_to_snapshot")
        return "i-untagged"

    def stop_emulator(self, path_to_vm: str) -> None:
        self._touch_boto3("stop_emulator")

    def save_state(self, path_to_vm: str, snapshot_name: str) -> None:
        self._touch_boto3("save_state")

    def get_vm_path(self, **kwargs: Any) -> str:
        self._touch_boto3("get_vm_path")
        return "i-untagged"


def _official_task_get(task_config: Any, key: str, default: Any = None) -> Any:
    # Upstream desktop_env.py:222-231, VERBATIM shape: mapping ``get`` (both
    # arities -- upstream wraps the one-argument fallback), else attribute
    # lookup. The provider reads the instruction through this exact contract
    # against the real pinned class, so the fakes must answer identically or
    # they test a contract no real environment has.
    if task_config is None:
        return default
    if hasattr(task_config, "get") and callable(getattr(task_config, "get")):
        try:
            return task_config.get(key, default)
        except TypeError:
            return task_config.get(key)
    return getattr(task_config, key, default)


class _FakeEnv:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.reset_calls: list[Any] = []
        self.user_simulator = None
        self.controller = self
        self.pkgs_prefix = "import pyautogui; {command}"
        self.provider = _UpstreamProviderShape()
        self.manager = self.provider
        self.is_environment_used = False
        # Upstream keeps the task_config and caches its instruction in
        # ``_set_task_info`` (desktop_env.py:471-477, called at :370) -- BEFORE
        # task setup. Modelling that cache is what lets the provider tests
        # distinguish the post-reset accessor read from the STALE value
        # ``_get_obs`` serves (:455-460).
        self.task_config: Any = None
        self.instruction: str | None = None
        self.path_to_vm: str = str(kwargs.get("path_to_vm", ""))
        self.snapshot_name: str = str(kwargs.get("snapshot_name", ""))

    def _task_get(self, task_config: Any, key: str, default: Any = None) -> Any:
        # The official accessor's behaviour, shape for shape (see
        # ``_official_task_get``). An INSTANCE method rather than upstream's
        # staticmethod only so tests can subclass the read (counting it,
        # scripting failures); every call site passes the same arguments.
        return _official_task_get(task_config, key, default)

    def _set_task_info(self, task_config: Any) -> None:
        # Upstream desktop_env.py:471-477, condensed to the member these tests
        # can observe: the instruction cache. The rest of ``_set_task_info``
        # (cache_dir, config, user_simulator, evaluator) is defused into the
        # attributes ``_FakeEnv`` already carries.
        self.task_config = task_config
        self.instruction = self._task_get(task_config, "instruction")

    def _revert_to_snapshot(self) -> None:
        # Upstream desktop_env.py:202-212, condensed.
        self.path_to_vm = self.provider.revert_to_snapshot(self.path_to_vm, self.snapshot_name)

    def _save_state(self, snapshot_name: str = "") -> None:
        self.provider.save_state(self.path_to_vm, snapshot_name)

    def reset(self, task_config: Any) -> None:
        # Upstream desktop_env.py:329-336: a used env reverts before setup.
        if self.is_environment_used:
            self._revert_to_snapshot()
        self.is_environment_used = True
        self.reset_calls.append(task_config)
        self._set_task_info(task_config)

    def _get_obs(self) -> dict[str, Any]:
        # The CACHED instruction, exactly as upstream's ``_get_obs`` returns
        # it (:455-460). For a task whose mapping value changes during setup
        # this is the stale pre-setup text, which is the whole reason the
        # provider re-reads through the accessor after reset.
        return {"screenshot": b"png", "instruction": self.instruction}

    def execute_python_command(self, command: str) -> None:
        self.kwargs.setdefault("executed", []).append(command)

    def evaluate(self) -> Any:
        return 0.5

    def close(self) -> None:
        # Upstream desktop_env.py:282-284.
        self.provider.stop_emulator(self.path_to_vm)


# ---------------------------------------------------------------------------
# allocate
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_allocate_launches_with_client_token_and_both_tag_specs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        envs: list[_FakeEnv] = []

        def factory(**kwargs: Any) -> _FakeEnv:
            env = _FakeEnv(**kwargs)
            envs.append(env)
            return env

        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()
        stubs.sched_stub.assert_no_pending_responses()

    # DesktopEnv adopted OUR instance and never allocated its own.
    assert len(envs) == 1
    assert envs[0].kwargs["path_to_vm"] == INSTANCE
    assert envs[0].kwargs["provider_name"] == "aws"
    assert envs[0].kwargs["region"] == REGION
    assert envs[0].kwargs["use_public_ip"] is True
    assert envs[0].reset_calls == [{"id": "task_plain", "instruction": "do it"}]
    # Readiness probed the guest's control port on the public IP.
    assert stubs.http_calls == ["http://203.0.113.5:5000/terminal"]


def test_paid_launch_requires_fleet_even_if_ambient_values_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in _FLEET.items():
        monkeypatch.setenv(key, value)
    infra = tuple(item for item in _infra() if item.name not in _FLEET)
    plan = provisioning.resolve(_task(), episode_id=EPISODE, infra_values=infra)
    with _Stubs() as stubs, pytest.raises(AllocationError, match="fleet budget"):
        _provider(stubs, monkeypatch)._run_instance(plan)


def test_matched_trial_is_labelled_on_both_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_FLEET, fleet.LEDGER, str(tmp_path / "trial.db"))
    monkeypatch.setitem(_FLEET, fleet.TRIAL, "250")
    fleet.Fleet.parse(_FLEET).initialize()
    plan = _plan()
    assert plan.tag_dict()["osworld:gp3-trial-mibps"] == "250"
    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs, plan, throughput=250)
        assert _provider(stubs, monkeypatch)._run_instance(plan) == INSTANCE
        stubs.ec2_stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_crash_before_ttl_then_same_root_retry_preserves_the_sweep_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from local_operator.evaluation.runner.episode import EpisodeRunner
    from local_operator.evaluation.runner.rescue_sweep import sweep_rescue_root
    from local_operator.evaluation.runner.secrets import StaticSecretResolver
    from tests.unit.evaluation.runner import conftest as rig

    inbox = tmp_path / "rescue"
    config = rig.build_config(tmp_path, rescue_root=inbox / EPISODE)
    path = config.rescue_root / "rescue.json"

    def runner(adapter: rig.FakeAdapter) -> EpisodeRunner:
        return EpisodeRunner(
            rig.build_spec(EPISODE),
            config,
            selector=rig.selector(tmp_path),
            model=rig.ScriptedModel(),
            launch=lambda _: adapter,
        )

    # Stop at the exact crash boundary: both descriptor stages and the SDK
    # send have succeeded, but no watchdog or parent cleanup will run.
    refs = replace(cleanup.CleanupRefs.mint(EPISODE, paid=True), lease_ref=LEASE)
    with monkeypatch.context() as prepare:
        prepare.setattr(rig, "cleanup_plan", lambda ep: cleanup.build_cleanup_plan(ep, refs))
        await runner(rig.FakeAdapter(tmp_path, EPISODE))._launch_and_prepare()
    winner = path.read_bytes()
    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        assert _provider(stubs, monkeypatch)._run_instance(_plan()) == INSTANCE
        retry = rig.FakeAdapter(tmp_path, EPISODE)
        outcome = await runner(retry).run()
        assert path.read_bytes() == winner
        assert outcome.status == "failed_pre_bundle"
        assert "prepare" not in retry.calls and retry.terminated

        filters = _tag_filters() + [{"Name": "tag:lop:lease", "Values": [LEASE]}]
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("running", Tags=_tags(_plan())), {"Filters": filters}
        )
        stubs.ec2_stub.add_response(
            "terminate_instances",
            {"TerminatingInstances": [{"InstanceId": INSTANCE}]},
            {"InstanceIds": [INSTANCE]},
        )
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("terminated"), {"InstanceIds": [INSTANCE]}
        )
        stubs.sched_stub.add_client_error(
            "delete_schedule", "ResourceNotFoundException", expected_params={"Name": LEASE}
        )

        async def rescue(descriptor: Any, **kwargs: Any) -> Any:
            recovered = cleanup.CleanupRefs.from_descriptor_actions(descriptor.cleanup_plan.actions)
            provider = AwsProvider.for_teardown(
                CREDS, region=REGION, lease_ref=recovered.lease_ref, clients=stubs.clients
            )
            codes = (
                await provider.terminate(recovered.instance_ref),
                await provider.delete_schedule(recovered.lease_ref),
            )
            return SimpleNamespace(
                complete=codes == ("instance-terminated", "schedule-absent"),
                receipts=[SimpleNamespace(evidence_code=c) for c in codes],
            )

        [entry] = await sweep_rescue_root(inbox, StaticSecretResolver({}), rescue=rescue)
        assert entry.complete and entry.codes == ("instance-terminated", "schedule-absent")
        assert not path.exists()
        stubs.ec2_stub.assert_no_pending_responses()
        stubs.sched_stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_uncertain_launch_stays_charged_and_duplicate_rescue_cannot_claim_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        stubs.ec2_stub.add_response("run_instances", {"Instances": []})
        with pytest.raises(AllocationError, match="no instance"):
            _provider(stubs, monkeypatch)._run_instance(_plan())
        refs = cleanup.CleanupRefs.mint(EPISODE, paid=True)
        assert refs.lease_ref != LEASE
        _expect_describe_images(stubs)
        duplicate = AwsProvider(
            CREDS, region=REGION, lease_ref=refs.lease_ref, clients=stubs.clients
        )
        with pytest.raises(fleet.FleetError, match="already reserved"):
            duplicate._run_instance(_plan())
        # Exactly the first lease was charged, not a second on refusal.
        budget = fleet.Fleet.parse(_FLEET)
        budget.reserve("last", 3600)
        with pytest.raises(fleet.FleetError, match="exhausted"):
            budget.reserve("another", 1)
        plan = cleanup.build_cleanup_plan(EPISODE, refs)
        rescue = cleanup.CleanupRefs.from_descriptor_actions(plan.actions)
        assert rescue == refs
        filters = _tag_filters() + [{"Name": "tag:lop:lease", "Values": [refs.lease_ref]}]
        stubs.ec2_stub.add_response(
            "describe_instances", {"Reservations": []}, {"Filters": filters}
        )
        stubs.sched_stub.add_client_error(
            "delete_schedule", "ResourceNotFoundException", expected_params={"Name": refs.lease_ref}
        )
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref=rescue.lease_ref, clients=stubs.clients
        )
        assert await provider.terminate(rescue.instance_ref) == cleanup.EVIDENCE_INSTANCE_ABSENT
        assert await provider.delete_schedule(rescue.lease_ref) == cleanup.EVIDENCE_SCHEDULE_ABSENT
        # An old descriptor's broader lookup must not hit the winner either.
        stubs.ec2_stub.add_response(
            "describe_instances",
            _instance("running", Tags=[{"Key": "lop:lease", "Value": LEASE}]),
            {"Filters": _tag_filters()},
        )
        legacy = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref=f"lop-ttl-{EPISODE}", clients=stubs.clients
        )
        assert await legacy.terminate(rescue.instance_ref) == cleanup.EVIDENCE_INSTANCE_ABSENT
        stubs.ec2_stub.assert_no_pending_responses()
        stubs.sched_stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_an_instance_type_override_reaches_the_real_run_instances_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The override must survive resolve -> plan -> EC2, not just resolve.

    A unit test of the pure function would still pass if the plan field were
    dropped on the way to ``run_instances``, which is precisely the failure
    that would leave the operator on the starved burstable box while every
    test stayed green. The stubbed client asserts the exact launch parameters,
    so ``InstanceType`` here is the value AWS would actually receive.
    """

    task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")
    infra = _infra() + (
        ScopedInfraValue(name="AWS_INSTANCE_TYPE", purpose="benchmark_compute", value="m5.xlarge"),
    )
    plan = provisioning.resolve(task, episode_id=EPISODE, infra_values=infra)
    assert plan.instance_type == "m5.xlarge"

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        # Built from the OVERRIDDEN plan: the stub rejects the call if any
        # launch parameter differs, so a dropped override fails right here.
        _expect_run_instances(stubs, plan=plan)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_FakeEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        await provider.allocate(plan, task, cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()


@pytest.mark.asyncio
@pytest.mark.parametrize("hint", [False, True])
@pytest.mark.parametrize("policy", [None, "false", "true"])
async def test_proxy_policy_reaches_desktop_env_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hint: bool, policy: str | None
) -> None:
    task = taskfile.TaskDescriptor(
        task_id="synthetic", instruction="", source_sha256="0" * 64, proxy=hint
    )
    infra = _infra() + (
        ()
        if policy is None
        else (
            ScopedInfraValue(
                name="OSWORLD_ENABLE_PROXY", purpose="benchmark_compute", value=policy
            ),
        )
    )
    plan = provisioning.resolve(task, episode_id=EPISODE, infra_values=infra)
    captured: list[_FakeEnv] = []

    def factory(**kwargs: Any) -> _FakeEnv:
        env = _FakeEnv(**kwargs)
        captured.append(env)
        return env

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs, plan=plan)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it", "proxy": t.proxy},
        )
        await provider.allocate(plan, task, cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()
    assert len(captured) == 1
    assert captured[0].kwargs["enable_proxy"] is (hint if policy is None else policy == "true")


@pytest.mark.asyncio
async def test_desktop_env_cache_dir_is_absolute_and_outside_the_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """THE regression: upstream's default cache_dir="cache" is cwd-relative and
    the worker's cwd is the pinned workspace, so the paid episode's
    _download_setup broke the rescue digest. The adapter must hand DesktopEnv
    the episode's absolute cache root instead."""

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        envs: list[_FakeEnv] = []

        def factory(**kwargs: Any) -> _FakeEnv:
            env = _FakeEnv(**kwargs)
            envs.append(env)
            return env

        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        cache_root = _cache_root(tmp_path)
        await provider.allocate(_plan(), _task(), cache_root=cache_root)

    cache_dir = Path(envs[0].kwargs["cache_dir"])
    assert cache_dir.is_absolute(), "cache_dir must never be cwd-relative"
    assert cache_dir == cache_root
    # It must not be the workspace the worker runs in (the cwd here).
    cwd = Path.cwd().resolve()
    assert cwd not in cache_dir.parents and cache_dir != cwd
    # And never under a volatile /tmp that macOS purges mid-run.
    assert not str(cache_dir).startswith(("/tmp", "/private/tmp")) or str(cache_dir).startswith(
        str(tmp_path)
    )


@pytest.mark.asyncio
async def test_allocate_refuses_without_a_cache_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing cache root must fail loudly before any boto3 call: defaulting
    to cwd would silently re-open the digest-break defect.

    ``cache_root`` is typed as a required ``Path``, so a caller that forgets it
    is caught at type-check time; the ``type: ignore`` below is deliberate —
    it exercises the RUNTIME guard that still has to hold for a caller passing
    ``None`` dynamically."""

    with _Stubs() as stubs:
        provider = _provider(stubs, monkeypatch, desktop_env_factory=_FakeEnv)
        with pytest.raises(AllocationError, match="cache root"):
            await provider.allocate(_plan(), _task(), cache_root=None)  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# Guest disk preparation (see ``guest_disk`` for the measurements)
# ----------------------------------------------------------------------


async def _allocate_with_guest(
    stubs: _Stubs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    """Drive a full allocate and return the episode cache root it wrote into."""

    _expect_describe_images(stubs)
    _expect_run_instances(stubs)
    _expect_create_schedule(stubs)
    _expect_running(stubs)
    provider = _provider(
        stubs,
        monkeypatch,
        desktop_env_factory=_FakeEnv,
        task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
    )
    root = _cache_root(tmp_path)
    await provider.allocate(_plan(), _task(), cache_root=root)
    return root


class _ResetRecordingEnv(_FakeEnv):
    """A ``_FakeEnv`` that records how many guest posts preceded its reset.

    Ordering is only assertable against a shared timeline, so the env samples
    the guest's post log at the moment upstream's ``reset`` runs. Comparing that
    count with the final one is what distinguishes "prepared the disk, then
    reset" from "reset, then prepared" -- two orderings that otherwise produce
    identical reports and identical call sets.
    """

    posts_at_reset: int | None = None
    stubs: _Stubs | None = None

    def reset(self, task_config: Any) -> None:
        assert _ResetRecordingEnv.stubs is not None
        _ResetRecordingEnv.posts_at_reset = len(_ResetRecordingEnv.stubs.guest_posts)
        super().reset(task_config)


@pytest.mark.asyncio
async def test_allocate_reclaims_a_tight_guest_before_upstream_resets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The disk is reclaimed BEFORE the first observation, and it is recorded.

    Ordering is the whole point: the released AMI ships ~93% full and its own
    snapd fills the rest on a clock (100% used / 0 bytes free at t+383s, first
    ``ObservationPhaseError`` at t+424s), so hygiene that ran after upstream's
    reset would already be too late for the frame that reset captures.
    """

    _ResetRecordingEnv.posts_at_reset = None
    with _Stubs() as stubs:
        _ResetRecordingEnv.stubs = stubs
        stubs.guest_default = {"returncode": 0, "output": str(2_200_000_000), "error": ""}
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_ResetRecordingEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        root = _cache_root(tmp_path)
        await provider.allocate(_plan(), _task(), cache_root=root)

    scripts = [" ".join(post["command"]) for post in stubs.guest_posts]
    assert any("snap refresh --hold=forever" in script for script in scripts)
    assert any("/var/lib/snapd/cache" in script for script in scripts)
    # The directory that actually fills on this image, cleared in the same step.
    assert any("/var/lib/snapd/snaps" in script for script in scripts)

    # EVERY hygiene post landed before upstream's reset captured the first
    # frame. Preparation that ran afterwards would leave that frame -- and the
    # setup writes preceding it -- on the disk this step exists to protect.
    posts_at_reset = _ResetRecordingEnv.posts_at_reset
    assert posts_at_reset is not None, "upstream reset never ran"
    assert posts_at_reset == len(stubs.guest_posts)
    assert posts_at_reset > 0
    # Every post uses the endpoint contract upstream itself uses: an argv list
    # with ``shell: false``, so the server execs it directly.
    assert all(post["shell"] is False for post in stubs.guest_posts)
    assert all(isinstance(post["command"], list) for post in stubs.guest_posts)

    report = json.loads((root / "guest-preparation.json").read_bytes())
    assert report["reclamation_attempted"] is True
    assert report["free_bytes_before"] == 2_200_000_000


@pytest.mark.asyncio
async def test_allocate_leaves_a_roomy_guest_alone_but_still_records_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _Stubs() as stubs:
        root = await _allocate_with_guest(stubs, monkeypatch, tmp_path)

    scripts = [" ".join(post["command"]) for post in stubs.guest_posts]
    assert not any("snap refresh" in script for script in scripts)
    report = json.loads((root / "guest-preparation.json").read_bytes())
    assert report["reclamation_attempted"] is False
    assert report["reason"] == "above-threshold"


@pytest.mark.asyncio
async def test_an_unreachable_guest_control_server_refuses_the_episode_at_preparation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """FAIL LOUD, at the provider boundary.

    The readiness probe already passed, so the guest was up when the hygiene
    posts started and answers nothing now -- which is what a guest losing its
    root filesystem looks like from here (the control server dies when it cannot
    write). This used to be swallowed, and the episode then died ~400 s later on
    an opaque transport error. A reclamation that could not be attempted is an
    unprepared guest, so the episode is refused BEFORE upstream's reset and
    before any model spend, with the failing steps named.

    The alternative -- recording it and walking on -- is what the four dead paid
    episodes were, and the operator only learned about it from a diagnostic that
    named neither the guest nor the knob.
    """

    with _Stubs() as stubs:
        stubs.guest_default = ConnectionError("connection refused")
        with pytest.raises(AllocationError) as excinfo:
            await _allocate_with_guest(stubs, monkeypatch, tmp_path)
        stubs.ec2_stub.assert_no_pending_responses()
        stubs.sched_stub.assert_no_pending_responses()

    message = str(excinfo.value)
    assert "clear-snapd-download-scratch" in message
    assert "OSWORLD_CLIENT_PASSWORD" in message

    report = json.loads((_cache_root(tmp_path) / "guest-preparation.json").read_bytes())
    assert report["free_bytes_before"] is None
    assert all(step["status"] == "unreachable" for step in report["steps"])
    assert report["blocking_steps"] == [
        "abort-in-flight-snap-changes",
        "hold-snap-auto-refresh",
        "clear-snapd-download-scratch",
    ]


@pytest.mark.asyncio
async def test_a_rejected_client_password_refuses_the_episode_before_the_environment_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """THE MEASURED FOUR-EPISODE FAILURE, at the level that spends money.

    Every privileged step comes back ``sudo: 1 incorrect password attempt`` --
    the value the campaign passed, which this image rejects. The disk then fills
    at ~6.8 MB/s and the episode dies in a 424-466 s window on a transport
    error. Nothing about that is the model's, so nothing about it should be
    billed to the model: the episode is refused here, the partial record is kept
    for the operator, and upstream's environment is never constructed.
    """

    _ResetRecordingEnv.posts_at_reset = None
    with _Stubs() as stubs:
        _ResetRecordingEnv.stubs = stubs
        stubs.guest_default = {"returncode": 0, "output": str(2_200_000_000), "error": ""}
        stubs.guest_responses = [
            (
                "sudo -S",
                {
                    "returncode": 1,
                    "output": "",
                    "error": "sudo: 1 incorrect password attempt",
                },
            )
        ]
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_ResetRecordingEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        with pytest.raises(AllocationError) as excinfo:
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()
        stubs.sched_stub.assert_no_pending_responses()

    message = str(excinfo.value)
    for name in (
        "abort-in-flight-snap-changes",
        "hold-snap-auto-refresh",
        "clear-snapd-download-scratch",
    ):
        assert name in message, message
    assert "OSWORLD_CLIENT_PASSWORD" in message, message
    # The knob is named BEFORE the guest's own text, which the RPC boundary
    # truncates: a reader must not have to guess which infra value to check.
    assert message.index("OSWORLD_CLIENT_PASSWORD") < message.index("incorrect password attempt")

    # Upstream's environment was never constructed, and therefore no task setup,
    # no observation and no model call followed the refusal.
    assert _ResetRecordingEnv.posts_at_reset is None

    # The partial record survives: the evidence of WHY the episode ended is in
    # the episode's own cache root, which is the thing the old fail-soft path
    # left behind with nobody reading it.
    report = json.loads((_cache_root(tmp_path) / "guest-preparation.json").read_bytes())
    assert report["reclamation_attempted"] is True
    assert report["blocking_steps"] == [
        "abort-in-flight-snap-changes",
        "hold-snap-auto-refresh",
        "clear-snapd-download-scratch",
    ]
    assert report["steps"][-1]["status"] == "ok"  # free space was still measured


@pytest.mark.asyncio
async def test_a_guest_returning_a_body_without_a_returncode_reads_as_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A server that did not say the command succeeded did not say it succeeded.

    Defaulting a missing ``returncode`` to 0 would let a malformed reply be
    recorded as a successful reclamation, which is the one thing the evidence
    must not be able to claim falsely -- and, because every step then reads as
    failed, it is also a guest the episode must not walk into.
    """

    with _Stubs() as stubs:
        stubs.guest_default = {"output": "", "error": "no returncode field"}
        with pytest.raises(AllocationError):
            await _allocate_with_guest(stubs, monkeypatch, tmp_path)

    report = json.loads((_cache_root(tmp_path) / "guest-preparation.json").read_bytes())
    assert report["free_bytes_before"] is None
    assert all(step["status"] == "failed" for step in report["steps"])


@pytest.mark.asyncio
async def test_the_preparation_report_never_carries_the_client_password(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The password reaches the guest through ``sudo -S`` and stops there.

    Same discipline as every other secret on this boundary: it may cross the
    wire to the guest, and it may not be written to the operator's disk.
    """

    with _Stubs() as stubs:
        stubs.guest_default = {"returncode": 0, "output": str(2_200_000_000), "error": ""}
        root = await _allocate_with_guest(stubs, monkeypatch, tmp_path)

    # ``_plan()``'s OSWORLD_CLIENT_PASSWORD is "pw" -- too short to search for
    # without false positives, so assert on the pipeline shape that carries it.
    scripts = [" ".join(post["command"]) for post in stubs.guest_posts]
    assert any("| sudo -S" in script for script in scripts)
    report = (root / "guest-preparation.json").read_text()
    assert "sudo -S" not in report
    assert "snap refresh" not in report


@pytest.mark.asyncio
async def test_schedule_is_created_before_readiness_and_its_failure_is_fatal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The lease covers the boot window: it is created right after
    run_instances, and if it cannot be, the instance is terminated and
    allocate raises. No warning path exists."""

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        stubs.sched_stub.add_client_error(
            "create_schedule",
            service_error_code="ValidationException",
            service_message="role cannot be assumed",
        )
        stubs.ec2_stub.add_response(
            "terminate_instances",
            {"TerminatingInstances": [{"InstanceId": INSTANCE}]},
            {"InstanceIds": [INSTANCE]},
        )
        provider = _provider(stubs, monkeypatch, desktop_env_factory=_FakeEnv)
        with pytest.raises(AllocationError, match="TTL lease .* could not be created"):
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()
        stubs.sched_stub.assert_no_pending_responses()
    # No readiness wait happened: the prober was never called.
    assert stubs.http_calls == []


@pytest.mark.asyncio
async def test_readiness_timeout_raises_after_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _Stubs(http_codes=[503]) as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs, monkeypatch, desktop_env_factory=_FakeEnv, readiness_timeout_s=12.0
        )
        with pytest.raises(ReadinessTimeout):
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
    # 12 s deadline at 5 s per probe: probes at t=0, 5, 10, 15; the last one
    # is past the deadline, so it raises instead of sleeping again.
    assert len(stubs.http_calls) == 4
    assert stubs.slept == [5.0, 5.0, 5.0]


@pytest.mark.asyncio
async def test_probe_asks_the_liveness_endpoint_and_200_is_reachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ambiguous-delivery probe is the mid-episode liveness GET.

    ``/platform``, not the allocation check's ``/terminal``: mid-episode the
    desktop may hold a terminal, and upstream's ``/terminal`` then walks the
    whole AT-SPI tree -- seconds -- so a live server would read as down. The
    answer is the boolean the session's gate acts on. The
    caller's ``timeout`` reaches the transport unchanged -- the bound is the
    caller's, so the short probe deadline stays the harness's decision.
    """

    with _Stubs(http_codes=[200]) as stubs:
        provider = _provider(stubs, monkeypatch)
        provider._public_ip = "203.0.113.5"
        assert await provider.probe_control_server(5.0) is True
    assert stubs.http_calls == ["http://203.0.113.5:5000/platform"]
    assert stubs.http_timeouts == [5.0]


@pytest.mark.asyncio
async def test_probe_collapses_every_not_answering_mode_to_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """False for a non-200 and for a transport refusal alike.

    The gate that reads this is fail-closed, and its caller re-raises the
    ORIGINAL ambiguous failure -- so the probe contributes one boolean and no
    diagnostic of its own. A refusal must not surface the transport text
    either (it can echo the URL that names the guest's address).
    """

    with _Stubs(http_codes=[503]) as stubs:
        provider = _provider(stubs, monkeypatch)
        provider._public_ip = "203.0.113.5"
        assert await provider.probe_control_server(5.0) is False
    assert stubs.http_calls == ["http://203.0.113.5:5000/platform"]

    def refused(url: str, timeout: float) -> int:
        del url, timeout
        raise ConnectionRefusedError("connection refused")

    with _Stubs() as stubs:
        stubs.clients.http_get = refused
        provider = _provider(stubs, monkeypatch)
        provider._public_ip = "203.0.113.5"
        assert await provider.probe_control_server(5.0) is False


@pytest.mark.asyncio
async def test_probe_before_allocation_answers_false_without_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No address, no question: before allocate there is no guest to ask.

    The adapter's own state gate refuses a probe before ``reset_start`` on the
    wire, and this is the second layer: even if one arrived, an unallocated
    provider cannot leak a request anywhere (the address is the thing allocate
    produces).
    """

    with _Stubs() as stubs:
        provider = _provider(stubs, monkeypatch)
        assert await provider.probe_control_server(5.0) is False
    assert stubs.http_calls == [] and stubs.http_timeouts == []


@pytest.mark.asyncio
async def test_allocate_refuses_a_plan_for_another_region(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _Stubs() as stubs:
        provider = AwsProvider(
            CREDS, region="eu-west-1", lease_ref="lop-ttl-x", clients=stubs.clients
        )
        with pytest.raises(AllocationError, match="region"):
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))


# ---------------------------------------------------------------------------
# the upstream boundary is sealed: no second launch, no unconfirmed close
# ---------------------------------------------------------------------------


async def _allocated(
    stubs: _Stubs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[AwsProvider, _FakeEnv]:
    _expect_describe_images(stubs)
    _expect_run_instances(stubs)
    _expect_create_schedule(stubs)
    _expect_running(stubs)
    envs: list[_FakeEnv] = []

    def factory(**kwargs: Any) -> _FakeEnv:
        env = _FakeEnv(**kwargs)
        envs.append(env)
        return env

    provider = _provider(
        stubs,
        monkeypatch,
        desktop_env_factory=factory,
        task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
    )
    await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
    stubs.ec2_stub.assert_no_pending_responses()
    return provider, envs[0]


@pytest.mark.asyncio
async def test_a_second_reset_on_a_used_env_is_refused_before_any_boto3_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """MAJOR-1. Upstream's second ``reset`` routes through
    ``_revert_to_snapshot`` -> ``AWSProvider.revert_to_snapshot``, which
    ``run_instances`` a NEW instance with no ClientToken, no lop:adapter tag
    and no TTL -- invisible to the audit, unreachable by rescue. The seal must
    raise before that provider method runs at all.

    The Stubber has no pending responses at this point, so any boto3 call
    would ALSO fail loudly -- but the assertion is on ``reached`` so the test
    proves the refusal happened before upstream code, not merely that boto3
    was unhappy afterwards.
    """

    with _Stubs() as stubs:
        provider, env = await _allocated(stubs, monkeypatch, tmp_path)
        assert env.reset_calls == [{"id": "task_plain", "instruction": "do it"}]
        assert env.is_environment_used is True
        with pytest.raises(aws_mod.UpstreamAllocationRefused, match="_revert_to_snapshot"):
            env.reset(task_config={"id": "again"})
        assert env.provider.reached == []
        assert env.reset_calls == [{"id": "task_plain", "instruction": "do it"}]
        # The direct provider paths are sealed too, not just the DesktopEnv entry.
        with pytest.raises(aws_mod.UpstreamAllocationRefused, match="revert_to_snapshot"):
            env.provider.revert_to_snapshot("i-x", "ami-x")
        with pytest.raises(aws_mod.UpstreamAllocationRefused, match="get_vm_path"):
            env.manager.get_vm_path()
        with pytest.raises(aws_mod.UpstreamAllocationRefused, match="_save_state"):
            env._save_state("snap")
        assert env.provider.reached == []


# ---------------------------------------------------------------------------
# reset retry: upstream's OWN retry after a failed first setup attempt
# ---------------------------------------------------------------------------


class _TransientSetupError(RuntimeError):
    """Stands in for upstream's ``EnvironmentSetupError``.

    The reset loop catches it, records the attempt as failed and continues --
    the failed-first-attempt trigger the sealed revert used to turn fatal.
    """


class _FakeSetupController:
    """The ``SetupController`` surface the reset loop consults.

    ``ready_failures`` scripts how many leading ``ensure_ready`` calls report
    the control server as unreachable. That is a loop ``continue``, not a
    raise, and it is the second retry trigger (with ``_proxy_setup``).
    """

    def __init__(self, *, ready_failures: int = 0) -> None:
        self.ready_failures = ready_failures
        self.ready_calls = 0

    def ensure_ready(self, use_proxy: bool = False) -> bool:
        self.ready_calls += 1
        return self.ready_calls > self.ready_failures

    def _proxy_setup(self, client_password: str = "") -> bool:
        return True


class _RetryingFakeEnv(_FakeEnv):
    """A ``_FakeEnv`` whose ``reset`` mirrors upstream's MAX_RETRIES loop.

    ``desktop_env.py:313-396``, condensed to the mechanics this defect turns
    on: the top of every attempt asks for a snapshot revert whenever
    ``is_environment_used`` is set; the flag is set True BEFORE task setup and
    is NOT cleared when an attempt fails; and a failed attempt ``continue``s
    into the next iteration. ``setup_failures`` scripts how many leading
    ``_setup_task`` calls raise before one succeeds, ``setup_returns_false``
    scripts leading calls that return ``(False, True)`` instead, and
    ``setup_error_message`` replaces the raised message (the wire-bound
    cells need a deliberately long one).
    """

    def __init__(
        self,
        *,
        setup_failures: int = 0,
        setup_returns_false: int = 0,
        setup_error_message: str | None = None,
        ready_failures: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.setup_calls = 0
        self.start_emulator_calls = 0
        self.setup_errors: list[Exception] = []
        self._setup_failures = setup_failures
        self._setup_returns_false = setup_returns_false
        self._setup_error_message = setup_error_message
        if ready_failures is not None:
            self.setup_controller = _FakeSetupController(ready_failures=ready_failures)

    def _start_emulator(self) -> None:
        self.start_emulator_calls += 1

    def _setup_task(self, task_config: Any, use_proxy: bool) -> tuple[bool, bool]:
        self.setup_calls += 1
        if self.setup_calls <= self._setup_failures:
            raise _TransientSetupError(
                self._setup_error_message
                or f"attempt {self.setup_calls} hit a transient setup fault"
            )
        if self.setup_calls <= self._setup_failures + self._setup_returns_false:
            return False, True
        return True, True

    def reset(self, task_config: Any) -> None:
        controller = getattr(self, "setup_controller", None)
        for _attempt in range(5):  # upstream MAX_RETRIES
            if self.is_environment_used:
                self._revert_to_snapshot()
                self._start_emulator()
                self.is_environment_used = False
            if task_config is not None:
                self.is_environment_used = True
                # Upstream calls ``_set_task_info(task_config)`` here (:370),
                # before ``_setup_task``; the cache it leaves behind is the
                # stale value the provider's post-reset read exists to see past.
                self._set_task_info(task_config)
                if controller is not None and not controller.ensure_ready(False):
                    continue
                try:
                    success, _used_setup = self._setup_task(task_config, False)
                except Exception as error:
                    self.setup_errors.append(error)
                    continue
                if success:
                    break
        else:
            raise _TransientSetupError("environment setup failed after retries")
        self.reset_calls.append(task_config)
        self._get_obs()


async def _allocated_retrying(
    stubs: _Stubs,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    **env_kwargs: Any,
) -> tuple[AwsProvider, _RetryingFakeEnv]:
    """Drive a full allocate against a retry-loop env; return both sides."""

    _expect_describe_images(stubs)
    _expect_run_instances(stubs)
    _expect_create_schedule(stubs)
    _expect_running(stubs)
    envs: list[_RetryingFakeEnv] = []

    def factory(**kwargs: Any) -> _RetryingFakeEnv:
        env = _RetryingFakeEnv(**env_kwargs, **kwargs)
        envs.append(env)
        return env

    provider = _provider(
        stubs,
        monkeypatch,
        desktop_env_factory=factory,
        task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
    )
    await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
    stubs.ec2_stub.assert_no_pending_responses()
    return provider, envs[0]


@pytest.mark.asyncio
async def test_a_transient_first_setup_failure_retries_instead_of_dying_on_the_sealed_revert(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The reset-retry hazard, reproduced end to end through ``allocate``.

    Attempt 1's setup fails transiently; attempt 2 asks
    ``_revert_to_snapshot`` because the loop set ``is_environment_used``
    before setup and never cleared it. On the shipped code this test dies
    with ``UpstreamAllocationRefused`` at the top of attempt 2 -- the
    episode-death class observed at ``reset_start`` with zero model calls --
    even though the retry loop exists precisely to survive such a failure.
    With the guard the loop retries on our own instance, and attempt 1's
    error is recorded and logged instead of swallowed.
    """

    caplog.set_level(logging.WARNING, logger=aws_mod.__name__)
    with _Stubs() as stubs:
        provider, env = await _allocated_retrying(stubs, monkeypatch, tmp_path, setup_failures=1)
    assert env.setup_calls == 2, "the retry must actually re-run setup"
    assert env.start_emulator_calls == 0, "nothing was reverted, so nothing needs starting"
    assert env.reset_calls == [{"id": "task_plain", "instruction": "do it"}]
    assert env.provider.reached == [], "the skip performs no boto3 call"
    # The trigger is persisted, not swallowed: the first attempt's error is
    # recoverable from the provider's record AND from the skip warning.
    assert provider._reset_first_failure == (
        "_TransientSetupError: attempt 1 hit a transient setup fault"
    )
    assert "attempt 1 hit a transient setup fault" in caplog.text
    # The guard is scoped: outside the retry window the upstream method runs
    # as it always did -- the passthrough is not a permanent skip.
    env._start_emulator()
    assert env.start_emulator_calls == 1


@pytest.mark.asyncio
async def test_a_later_revert_after_a_recovered_reset_is_refused_and_names_the_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The discrimination, pinned from the other side.

    Once the reset has COMPLETED, ``is_environment_used`` means what
    upstream says it means -- a used environment whose revert would
    ``run_instances`` an untagged replacement -- so the seal refuses exactly
    as it always did, and the refusal carries the recovered first failure so
    a refusal can never be read without the context that preceded it.
    """

    with _Stubs() as stubs:
        provider, env = await _allocated_retrying(stubs, monkeypatch, tmp_path, setup_failures=1)
        assert env.setup_calls == 2
        with pytest.raises(aws_mod.UpstreamAllocationRefused) as excinfo:
            env.reset(task_config={"id": "again"})
    assert "first reset setup attempt failed with" in str(excinfo.value)
    assert "attempt 1 hit a transient setup fault" in str(excinfo.value)
    assert env.provider.reached == []


@pytest.mark.asyncio
async def test_a_reset_that_never_succeeds_names_the_first_attempt_it_was_retrying(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Item 2 on the failure surface: the class no longer swallows its trigger.

    When every attempt fails, upstream's final error names only the LAST
    failure. The first attempt's error -- the reason the loop was retrying
    at all -- is attached to what leaves ``allocate``, which is the string a
    wire diagnostic renders. On the shipped code this test never gets that
    far: attempt 2 dies on the sealed revert with ``setup_calls == 1``.
    """

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        envs: list[_RetryingFakeEnv] = []

        def factory(**kwargs: Any) -> _RetryingFakeEnv:
            env = _RetryingFakeEnv(setup_failures=5, **kwargs)
            envs.append(env)
            return env

        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        with pytest.raises(_TransientSetupError) as excinfo:
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
    assert envs[0].setup_calls == 5, "all retries ran; the attempt-2 death is gone"
    assert "first reset setup attempt failed with" in str(excinfo.value)
    assert "attempt 1 hit a transient setup fault" in str(excinfo.value)


@pytest.mark.asyncio
async def test_a_control_server_that_never_answered_is_captured_as_the_first_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The other loop ``continue`` -- ``ensure_ready`` False -- is the same hazard.

    It leaves ``is_environment_used`` set without raising, so on the shipped
    code it triggers the sealed revert just as fatally and just as
    invisibly: the captured trigger must name it too.
    """

    with _Stubs() as stubs:
        provider, env = await _allocated_retrying(stubs, monkeypatch, tmp_path, ready_failures=1)
    assert env.setup_controller.ready_calls == 2
    assert env.setup_calls == 1, "setup itself succeeded on the first attempt that ran"
    assert provider._reset_first_failure == "the guest control server was not ready"


@pytest.mark.asyncio
async def test_a_setup_return_that_reports_failure_is_captured_too(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1-F3: ``(False, True)`` from ``_setup_task`` is a declared trigger.

    The loop treats an unsuccessful, non-raising return exactly like a raised
    error; the capture must classify it as the first failure too.
    """

    with _Stubs() as stubs:
        provider, env = await _allocated_retrying(
            stubs, monkeypatch, tmp_path, setup_returns_false=1
        )
    assert env.setup_calls == 2, "the retry ran after the False return"
    assert provider._reset_first_failure == "_setup_task reported an unsuccessful setup"
    assert env.provider.reached == []


@pytest.mark.asyncio
async def test_the_first_failure_note_leads_the_reset_error_within_the_wire_bound(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1-F1: the note must survive the wire's head-keep, not sit past the cut.

    ``worker._error_detail`` renders ``str(error)`` under
    ``MAX_DETAIL_MESSAGE`` keeping only the HEAD (``_control_safe``'s
    ``[:limit]``). The segment is bounded and leads, so a deliberately huge
    failure message -- which pushed a tail-appended note past the cut entirely
    before this round -- cannot displace it.
    """

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        envs: list[_RetryingFakeEnv] = []

        def factory(**kwargs: Any) -> _RetryingFakeEnv:
            env = _RetryingFakeEnv(
                setup_failures=5,
                setup_error_message="verify step " + "L" * 600,
                **kwargs,
            )
            envs.append(env)
            return env

        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        with pytest.raises(_TransientSetupError) as excinfo:
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
    head = str(excinfo.value)
    assert envs[0].setup_calls == 5
    assert head.startswith(aws_mod._FIRST_FAILURE_MARKER)
    assert "..." in head, "an oversized note is elided, not dropped"
    segment_end = head.index("]", len(aws_mod._FIRST_FAILURE_MARKER))
    assert segment_end <= len(aws_mod._FIRST_FAILURE_MARKER) + aws_mod._FIRST_FAILURE_NOTE_LIMIT
    assert len(head) <= adapter_rpc.MAX_DETAIL_MESSAGE


@pytest.mark.asyncio
async def test_the_refusal_note_heads_the_message_within_the_wire_bound(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1-F1 at the refusal site: the segment leads, and the message fits the wire.

    The refusal sentence is fixed-size and the note is bounded and leads, so
    neither can push the other past ``MAX_DETAIL_MESSAGE``.
    """

    with _Stubs() as stubs:
        provider, env = await _allocated_retrying(
            stubs,
            monkeypatch,
            tmp_path,
            setup_failures=1,
            setup_error_message="verify step " + "L" * 600,
        )
        with pytest.raises(aws_mod.UpstreamAllocationRefused) as excinfo:
            env.reset(task_config={"id": "again"})
    message = str(excinfo.value)
    assert message.startswith(aws_mod._FIRST_FAILURE_MARKER)
    assert "..." in message, "an oversized note is elided, not dropped"
    assert len(message) <= adapter_rpc.MAX_DETAIL_MESSAGE
    assert "refused before any boto3 call" in message


@pytest.mark.asyncio
async def test_a_second_environment_on_one_provider_re_arms_the_reset_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1-F2: the window belongs to the CURRENT environment.

    Every ``reset_start`` builds a fresh provider today, so a provider serving
    two environments is latent; its env #2 first-reset retry must still be
    inside ITS window -- otherwise the original defect's shape returns through
    a caller change instead of failing loudly.
    """

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        # The reset-window regression needs two environments, not a duplicate
        # launch of the same episode (now correctly refused by the fleet).
        second = provisioning.resolve(_task(), episode_id="ep-next", infra_values=_infra())
        _expect_describe_images(stubs)
        _expect_run_instances(stubs, plan=second)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        envs: list[_RetryingFakeEnv] = []

        def factory(**kwargs: Any) -> _RetryingFakeEnv:
            env = _RetryingFakeEnv(setup_failures=1, **kwargs)
            envs.append(env)
            return env

        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
        await provider.allocate(second, _task(), cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()
    assert [env.setup_calls for env in envs] == [2, 2], (
        "each environment's own retry must survive; a 1 here means the window "
        "never re-armed and env #2 died on the sealed revert"
    )


@pytest.mark.asyncio
async def test_upstream_close_is_refused_so_teardown_is_only_ever_confirmed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with _Stubs() as stubs:
        provider, env = await _allocated(stubs, monkeypatch, tmp_path)
        with pytest.raises(aws_mod.UpstreamAllocationRefused, match="close"):
            env.close()
        with pytest.raises(aws_mod.UpstreamAllocationRefused, match="stop_emulator"):
            env.provider.stop_emulator("i-x")
        assert env.provider.reached == []


def test_the_seal_covers_every_upstream_launch_and_release_method() -> None:
    """Pins the seal against the PINNED upstream: if a future OSWorld adds
    another path to ``run_instances``/``terminate_instances`` on the
    provider or manager, this list is where it must be added, and the
    static scan of the real checkout below is what flags it."""

    import os
    import pwd
    import re
    from pathlib import Path

    # The suite's conftest points HOME at a scratch directory; the pinned
    # checkout lives in the REAL home (or wherever OSWORLD_INPUTS_ROOT says).
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    inputs_root = Path(os.environ.get("OSWORLD_INPUTS_ROOT", real_home / "worktrees" / "osworld"))
    prepared = inputs_root / "prepared"
    provider_src = prepared / "desktop_env" / "providers" / "aws" / "provider.py"
    manager_src = prepared / "desktop_env" / "providers" / "aws" / "manager.py"
    if not provider_src.exists():  # pragma: no cover - inputs root absent on CI
        pytest.skip("pinned OSWorld checkout not present")
    sealed = {
        "revert_to_snapshot",
        "stop_emulator",
        "save_state",
        "get_vm_path",
    }
    launching_calls = re.compile(r"run_instances|terminate_instances|create_image")

    def launching_functions(source: str) -> set[str]:
        """Every function whose body reaches a launch call, DIRECTLY or through
        another function in the same module (``get_vm_path`` -> ``_allocate_vm``).
        AST-based: a regex on ``def name(self...)`` skipped signatures with a
        nested paren (``screen_size=(1920, 1080)``) and module-level helpers."""

        import ast

        tree = ast.parse(source)
        bodies: dict[str, str] = {}
        calls: dict[str, set[str]] = {}
        # Only module-level functions and class methods are reachable on the
        # env; a nested def (``_allocate_vm``'s ``signal_handler``) is
        # covered by sealing whatever encloses it.
        scopes: list[ast.Module | ast.ClassDef] = [tree]
        scopes.extend(node for node in tree.body if isinstance(node, ast.ClassDef))
        for scope in scopes:
            for node in scope.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    bodies[node.name] = ast.unparse(node)
                    calls[node.name] = {
                        c.func.id
                        for c in ast.walk(node)
                        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                    }
        direct = {name for name, body in bodies.items() if launching_calls.search(body)}
        # Transitive closure over same-module calls.
        found = set(direct)
        changed = True
        while changed:
            changed = False
            for name, callees in calls.items():
                if name not in found and callees & found:
                    found.add(name)
                    changed = True
        return found

    launching: set[str] = set()
    for src in (provider_src, manager_src):
        launching |= launching_functions(src.read_text())
    # Module-level helpers are not reachable on the env object, so they are
    # covered by sealing their callers; assert they were found at all so the
    # scan is provably looking at manager.py.
    assert "_allocate_vm" in launching
    assert "get_vm_path" in launching
    methods = launching - {"_allocate_vm"}
    # start_emulator only start_instances/describe -- never launches -- and is
    # exactly the one upstream method we rely on during __init__.
    assert methods <= sealed, f"unsealed upstream launch/release methods: {methods - sealed}"


def test_the_judge_capture_file_set_matches_the_pinned_upstream() -> None:
    """MINOR-4 (round 2). The capture filters on basename; a rename upstream
    would silently stop it. Pin the set against the pinned checkout."""

    import os
    import pwd
    from pathlib import Path

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    inputs_root = Path(os.environ.get("OSWORLD_INPUTS_ROOT", real_home / "worktrees" / "osworld"))
    evaluators = inputs_root / "prepared" / "desktop_env" / "evaluators"
    if not evaluators.exists():  # pragma: no cover - inputs root absent on CI
        pytest.skip("pinned OSWorld checkout not present")
    present = {p.name for p in evaluators.rglob("*.py")}
    assert aws_mod._JUDGE_SOURCE_FILES <= present, aws_mod._JUDGE_SOURCE_FILES - present
    # And those files really log on the loggers we attach to.
    for name in aws_mod._JUDGE_SOURCE_FILES:
        source = next(evaluators.rglob(name)).read_text()
        assert any(f'getLogger("{logger}")' in source for logger in aws_mod._JUDGE_LOGGERS), name


# ---------------------------------------------------------------------------
# terminate / delete_schedule / describe
# ---------------------------------------------------------------------------


def _tag_filters() -> list[dict[str, Any]]:
    return [
        {"Name": "tag:lop:episode", "Values": [EPISODE]},
        {"Name": "tag:lop:adapter", "Values": ["osworld-v2"]},
        {"Name": "instance-state-name", "Values": list(aws_mod.LIVE_STATES)},
    ]


@pytest.mark.asyncio
async def test_terminate_polls_until_terminated(monkeypatch: pytest.MonkeyPatch) -> None:
    with _Stubs() as stubs:
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("running"), {"Filters": _tag_filters()}
        )
        stubs.ec2_stub.add_response(
            "terminate_instances",
            {"TerminatingInstances": [{"InstanceId": INSTANCE}]},
            {"InstanceIds": [INSTANCE]},
        )
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("shutting-down"), {"InstanceIds": [INSTANCE]}
        )
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("terminated"), {"InstanceIds": [INSTANCE]}
        )
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref=f"lop-ttl-{EPISODE}", clients=stubs.clients
        )
        provider._sleep = stubs.sleep
        monkeypatch.setattr(aws_mod.time, "monotonic", stubs.monotonic)
        code = await provider.terminate(f"lop-ep-{EPISODE}")
        stubs.ec2_stub.assert_no_pending_responses()
    assert code == cleanup.EVIDENCE_INSTANCE_TERMINATED
    assert stubs.slept == [2.0]


@pytest.mark.asyncio
async def test_shutting_down_at_deadline_is_unconfirmed_not_terminated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``shutting-down`` lingers in practice. It must NOT be reported as
    confirmed: the adapter maps only ``instance-terminated`` to succeeded."""

    with _Stubs() as stubs:
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("running"), {"Filters": _tag_filters()}
        )
        stubs.ec2_stub.add_response(
            "terminate_instances",
            {"TerminatingInstances": [{"InstanceId": INSTANCE}]},
            {"InstanceIds": [INSTANCE]},
        )
        for _ in range(4):
            stubs.ec2_stub.add_response(
                "describe_instances", _instance("shutting-down"), {"InstanceIds": [INSTANCE]}
            )
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref=f"lop-ttl-{EPISODE}", clients=stubs.clients
        )
        provider._sleep = stubs.sleep
        provider._terminate_timeout_s = 6.0
        monkeypatch.setattr(aws_mod.time, "monotonic", stubs.monotonic)
        code = await provider.terminate(f"lop-ep-{EPISODE}")
        stubs.ec2_stub.assert_no_pending_responses()
    assert code == cleanup.EVIDENCE_TERMINATE_UNCONFIRMED


@pytest.mark.asyncio
async def test_no_tagged_instance_is_absent() -> None:
    with _Stubs() as stubs:
        stubs.ec2_stub.add_response(
            "describe_instances", {"Reservations": []}, {"Filters": _tag_filters()}
        )
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients
        )
        assert await provider.terminate(f"lop-ep-{EPISODE}") == cleanup.EVIDENCE_INSTANCE_ABSENT
        stubs.ec2_stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_unauthorized_terminate_is_denied() -> None:
    with _Stubs() as stubs:
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("running"), {"Filters": _tag_filters()}
        )
        stubs.ec2_stub.add_client_error(
            "terminate_instances", service_error_code="UnauthorizedOperation"
        )
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients
        )
        assert await provider.terminate(f"lop-ep-{EPISODE}") == cleanup.EVIDENCE_TERMINATE_DENIED


@pytest.mark.asyncio
async def test_terminate_rejects_a_ref_that_is_not_a_tag_ref() -> None:
    with _Stubs() as stubs:
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients
        )
        with pytest.raises(ValueError, match="lop-ep-"):
            await provider.terminate("i-0123456789abcdef0")


@pytest.mark.asyncio
async def test_delete_schedule_codes() -> None:
    with _Stubs() as stubs:
        stubs.sched_stub.add_response("delete_schedule", {}, {"Name": "lop-ttl-a"})
        stubs.sched_stub.add_client_error(
            "delete_schedule", service_error_code="ResourceNotFoundException"
        )
        stubs.sched_stub.add_client_error(
            "delete_schedule", service_error_code="ThrottlingException"
        )
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref="lop-ttl-a", clients=stubs.clients
        )
        assert await provider.delete_schedule("lop-ttl-a") == cleanup.EVIDENCE_SCHEDULE_DELETED
        assert await provider.delete_schedule("lop-ttl-a") == cleanup.EVIDENCE_SCHEDULE_ABSENT
        assert (
            await provider.delete_schedule("lop-ttl-a") == cleanup.EVIDENCE_SCHEDULE_DELETE_FAILED
        )
        stubs.sched_stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_describe_resolves_by_tag() -> None:
    with _Stubs() as stubs:
        stubs.ec2_stub.add_response(
            "describe_instances", _instance("running"), {"Filters": _tag_filters()}
        )
        stubs.ec2_stub.add_response(
            "describe_instances", {"Reservations": []}, {"Filters": _tag_filters()}
        )
        provider = AwsProvider.for_teardown(
            CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients
        )
        found = await provider.describe(f"lop-ep-{EPISODE}")
        assert found is not None and found["InstanceId"] == INSTANCE
        assert await provider.describe(f"lop-ep-{EPISODE}") is None


# ---------------------------------------------------------------------------
# evaluate: a judge error becomes ScoringUnavailable, never a zero
# ---------------------------------------------------------------------------


def _log_from(logger_name: str, pathname: str, message: str) -> None:
    """Emit an ERROR record attributed to ``pathname``, as if from that file.

    ``LogRecord.pathname`` is what the capture filters on; ``makeRecord``
    lets the test set it to the upstream file that would really have logged.
    """

    logger = logging.getLogger(logger_name)
    record = logger.makeRecord(logger_name, logging.ERROR, pathname, 1, message, (), None)
    logger.handle(record)


_LLM_METRICS = "/site-packages/desktop_env/evaluators/metrics/llm_metrics.py"
_DESKTOP_ENV = "/site-packages/desktop_env/desktop_env.py"


@pytest.mark.asyncio
async def test_a_benign_setup_retry_error_does_not_mask_a_good_score() -> None:
    """MAJOR-3. ``desktopenv.env`` carries both the judge's swallowed errors
    (llm_metrics.py logs on it) and benign setup-retry ERRORs from
    desktop_env.py. A good score after a recoverable retry must be SCORED."""

    class _RetriedThenScoredEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from(
                "desktopenv.env",
                _DESKTOP_ENV,
                "Environment setup failed, retrying (1/5)...",
            )
            _log_from("desktopenv.env", _DESKTOP_ENV, "No evaluator configured for task x")
            return 0.75

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _RetriedThenScoredEnv()
        assert await provider.evaluate() == 0.75


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("logger_name", "pathname", "message"),
    [
        ("desktopenv.env", _LLM_METRICS, "Error in compare_text_with_llm: boom"),
        ("desktopenv.env", _LLM_METRICS, "Error in compare_images_with_llm: 401"),
        ("desktopenv.eval_model", "/x/desktop_env/evaluators/model_client.py", "no key"),
    ],
)
async def test_a_judge_backend_error_raises_scoring_unavailable(
    logger_name: str, pathname: str, message: str
) -> None:
    """The other direction: an ERROR from a judge-owned file, on ANY of the
    loggers those files use, turns the swallowed 0.0 into ScoringUnavailable."""

    class _JudgeFailsEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from(logger_name, pathname, message)
            return 0.0

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _JudgeFailsEnv()
        with pytest.raises(scoring.ScoringUnavailable, match="judge"):
            await provider.evaluate()


@pytest.mark.asyncio
async def test_judge_error_and_benign_error_together_still_raise() -> None:
    class _BothEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from("desktopenv.env", _DESKTOP_ENV, "Environment setup failed, retrying (2/5)...")
            _log_from("desktopenv.env", _LLM_METRICS, "Error in _compare_answers_with_llm: timeout")
            return 0.0

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _BothEnv()
        with pytest.raises(scoring.ScoringUnavailable, match="_compare_answers_with_llm"):
            await provider.evaluate()


@pytest.mark.asyncio
async def test_evaluate_returns_raw_when_the_judge_is_quiet() -> None:
    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _FakeEnv()
        assert await provider.evaluate() == 0.5
        # The capture handler was removed afterwards, on every logger.
        for name in aws_mod._JUDGE_LOGGERS:
            assert not any(
                isinstance(h, aws_mod._JudgeErrorCapture) for h in logging.getLogger(name).handlers
            )


# ---------------------------------------------------------------------------
# evaluate: a tab getter that matched a target it could not read is UNSCORED
# ---------------------------------------------------------------------------

# The upstream getter module and logger, pinned. ``get_activate_tab_json``
# takes the FIRST page whose URL starts with the task's prefix, so a bare
# directory prefix can select Chrome's own directory listing -- which runs no
# scripts and cannot answer the page helper the getter needs.
_GETTER_CHROME = "/site-packages/desktop_env/evaluators/getters/chrome.py"
_GETTER_LOGGER = "desktopenv.getters.chrome"

# Upstream's own terminal lines for that getter, verbatim from the pinned
# checkout, and split by WHOSE failure each one is. The first three are the same
# "selected a target and could not read it" shape; the last is the getter
# refusing to run at all on a config its own task failed to supply -- an
# evaluator defect, and unscoreable for the same reason rather than because a
# page could not be read. The first is the one an arm already paid for
# (task_009, r1 arm 1830).
_UNREADABLE_TARGET = "[ACTIVATE_TAB_JSON] getJSON is not defined in target page"
_GETTER_FAILURES = (
    _UNREADABLE_TARGET,
    "[ACTIVATE_TAB_JSON] Failed to execute getJSON: Page crashed",
    "[ACTIVATE_TAB_JSON] Unexpected error: connect_over_cdp failed",
    "[ACTIVATE_TAB_JSON] Missing required config 'tab_prefix'",
)

# The one terminal outcome that IS the agent's to own: no page matched at all,
# so the artifact the evaluator asked for is absent from the guest.
_NO_TAB = "[ACTIVATE_TAB_JSON] No tab url starts with 'file:///home/user/Desktop/HKU-RIMS-System/'"


@pytest.mark.asyncio
@pytest.mark.parametrize("message", _GETTER_FAILURES)
async def test_a_getter_that_could_not_read_its_target_raises_scoring_unavailable(
    message: str,
) -> None:
    """The arm-1830 zero, at its source: the evaluator's getter selected a page
    it could not interrogate, logged that, and returned None -- which the task
    read as "no result" and the adapter sealed as a SCORED 0.0 the agent never
    earned. It is now an unscored episode whose reason quotes the getter."""

    class _UnreadableTargetEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from(_GETTER_LOGGER, _GETTER_CHROME, message)
            return 0.0

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _UnreadableTargetEnv()
        with pytest.raises(scoring.ScoringUnavailable, match="produced no reading"):
            await provider.evaluate()


@pytest.mark.asyncio
async def test_a_getter_that_matched_no_tab_stays_scored() -> None:
    """The exempt direction, and deliberately so: when NOTHING matches the
    prefix, the artifact the evaluator asked for is absent from the guest, and
    0.0 is the honest reading of an absent artifact. Exempting it is the
    conservative choice -- this guard must never inflate a score."""

    class _NoTabEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from(_GETTER_LOGGER, _GETTER_CHROME, _NO_TAB)
            return 0.0

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _NoTabEnv()
        assert await provider.evaluate() == 0.0


@pytest.mark.asyncio
async def test_another_getters_error_in_the_same_file_stays_scored() -> None:
    """``chrome.py`` holds ~a dozen page getters emitting ERRORs from the same
    file and logger, most of them legitimate readings an evaluator may score.
    Only the tagged getter is captured, so a different getter's error leaves a
    good score alone."""

    class _OtherGetterErrorEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from(_GETTER_LOGGER, _GETTER_CHROME, "[PAGE_INFO] Attempt 1 failed: timeout")
            _log_from(_GETTER_LOGGER, _GETTER_CHROME, "[OPEN_TABS_INFO] Error: boom")
            return 0.75

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _OtherGetterErrorEnv()
        assert await provider.evaluate() == 0.75


@pytest.mark.asyncio
async def test_the_tags_message_from_another_file_is_not_captured() -> None:
    """Neither half of the match is enough on its own, the same property the
    screenshot capture pins: a record reraised from elsewhere must not raise."""

    class _ElsewhereEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from(
                _GETTER_LOGGER,
                "/site-packages/desktop_env/desktop_env.py",
                _UNREADABLE_TARGET,
            )
            return 0.4

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _ElsewhereEnv()
        assert await provider.evaluate() == 0.4


@pytest.mark.asyncio
async def test_the_getter_capture_is_removed_after_a_quiet_evaluate() -> None:
    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _FakeEnv()
        assert await provider.evaluate() == 0.5
        assert not any(
            isinstance(h, aws_mod._UnreadGetterTargetCapture)
            for h in logging.getLogger(_GETTER_LOGGER).handlers
        )


@pytest.mark.asyncio
async def test_the_getter_capture_is_removed_when_it_raises() -> None:
    """The ``finally`` that removes it must also run on the raising path, or the
    worker's next score would inherit a handler holding this episode's errors."""

    class _UnreadableTargetEnv(_FakeEnv):
        def evaluate(self) -> Any:
            _log_from(_GETTER_LOGGER, _GETTER_CHROME, _UNREADABLE_TARGET)
            return 0.0

    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _UnreadableTargetEnv()
        with pytest.raises(scoring.ScoringUnavailable):
            await provider.evaluate()
        assert not any(
            isinstance(h, aws_mod._UnreadGetterTargetCapture)
            for h in logging.getLogger(_GETTER_LOGGER).handlers
        )


def test_the_getter_capture_target_matches_the_pinned_upstream() -> None:
    """The capture matches on four things at once -- the module basename, the
    logger, the tag and the one exempt message -- and all four are names a
    rename upstream would change silently, disarming the guard into a no-catch.
    Pin them against the pinned checkout, as the judge and screenshot captures
    are pinned. Skipped where that checkout is absent (CI)."""

    inputs_root = Path(
        os.environ.get(
            "OSWORLD_INPUTS_ROOT", Path(pwd.getpwuid(os.getuid()).pw_dir) / "worktrees" / "osworld"
        )
    )
    getter = inputs_root / "prepared" / "desktop_env" / "evaluators" / "getters" / "chrome.py"
    if not getter.exists():  # pragma: no cover - inputs root absent on CI
        pytest.skip("pinned OSWorld checkout not present")
    # The FILE half of the match is this module's own basename, and the tagged
    # getter really is defined in it (a move would leave the tag intact and the
    # file filter pointing at the wrong module).
    assert getter.name == aws_mod._GETTER_SOURCE_FILE
    source = getter.read_text()
    assert "def get_activate_tab_json(" in source
    # The LOGGER half, and the two texts the classification keys on.
    assert f'getLogger("{aws_mod._GETTER_LOGGER}")' in source
    assert aws_mod._GETTER_TAG in source, aws_mod._GETTER_TAG
    assert aws_mod._GETTER_NO_TARGET in source, aws_mod._GETTER_NO_TARGET


# ---------------------------------------------------------------------------
# observe: upstream's SWALLOWED capture failure becomes a bounded cause
# ---------------------------------------------------------------------------

# The upstream file that fetches frames, pinned. ``get_screenshot`` logs its
# per-attempt failures here and then returns None, which is why the adapter sees
# a frameless observation with no reason attached unless it captures them.
_CONTROLLER = "/site-packages/desktop_env/controllers/python.py"

# Upstream's own failure lines, verbatim from the pinned checkout.
_STATUS_502 = "Failed to get screenshot. Status code: 502"
_STATUS_504 = "Failed to get screenshot. Status code: 504"
_INVALID_PAYLOAD = "Invalid screenshot payload (attempt 1/3)."
_TRANSPORT = "An error occurred while trying to get the screenshot: HTTPConnectionPool(host='x')"
_EXHAUSTED = "Failed to get screenshot."


class _BlindEnv(_FakeEnv):
    """Upstream's shape for a guest that cannot answer ``/screenshot``.

    ``_get_obs`` logs the failed attempts and then returns a dict whose
    screenshot is None -- exactly what the pinned ``get_screenshot``/
    ``_get_obs`` pair does after its retries are exhausted. Each record names
    the logger AND the file it is attributed to, so a test can show that a
    record which does not come from that one function is not read as a capture
    attempt.
    """

    def __init__(self, records: list[tuple[str, str, str]]) -> None:
        super().__init__()
        self.records = records

    def _get_obs(self) -> dict[str, Any]:
        for logger_name, pathname, message in self.records:
            _log_from(logger_name, pathname, message)
        return {"screenshot": None, "instruction": "do it"}


async def _observe_blind(
    records: list[tuple[str, str, str]],
) -> dict[str, Any]:
    with _Stubs() as stubs:
        provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients)
        provider._env = _BlindEnv(records)
        observed = await provider.observe()
        # The handler is attached for the duration of the call only.
        assert not any(
            isinstance(h, aws_mod._ScreenshotFailureCapture)
            for h in logging.getLogger(aws_mod._SCREENSHOT_LOGGER).handlers
        )
        return observed


@pytest.mark.asyncio
async def test_observe_reports_upstreams_failed_attempts_as_a_bounded_cause() -> None:
    """The fact the harness could not obtain: why the frame was missing.

    "environment returned no screenshot frame" is all a bundle could say after
    two paid episodes died, because upstream logs the reason and returns None.
    The cause must name the attempt count and status codes, and the latencies
    that separate a refusal from a client timeout.
    """

    observed = await _observe_blind(
        [
            (aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _STATUS_502),
            (aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _STATUS_502),
            (aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _STATUS_504),
            (aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _EXHAUSTED),
        ]
    )
    assert observed["screenshot"] is None
    cause = observed[SCREENSHOT_CAUSE_KEY]
    assert cause.startswith("screenshot unavailable: ")
    assert "upstream_failures=4" in cause
    assert "kinds=status,status,status,exhausted" in cause
    assert "codes=502,502,504" in cause
    # The latencies are the discriminator the harness had to guess between.
    assert re.search(r"first_ms=\d+", cause)
    assert re.search(r"gaps_ms=\d+,\d+,\d+", cause)
    assert re.search(r"elapsed_ms=\d+", cause)
    assert len(cause) <= MAX_OBSERVATION_CAUSE


@pytest.mark.asyncio
async def test_observe_never_echoes_upstreams_message_text() -> None:
    """Only a closed KIND and an integer status cross; the text never does.

    Upstream's message can carry a URL, a guest path or a credential, and this
    side cannot scan a canary before bounding -- the harness can
    (``worker._redacted``), and it scans the worker's stderr tail, which is
    where upstream's own words are surfaced instead.
    """

    observed = await _observe_blind(
        [
            (aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _INVALID_PAYLOAD),
            (aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _TRANSPORT),
            (aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _EXHAUSTED),
        ]
    )
    cause = observed[SCREENSHOT_CAUSE_KEY]
    assert "kinds=payload,transport,exhausted" in cause
    assert "codes=" not in cause
    for leaked in ("HTTPConnectionPool", "host='x'", "ConnectionError", "Invalid screenshot"):
        assert leaked not in cause


@pytest.mark.asyncio
async def test_observe_adds_no_cause_when_upstream_said_nothing() -> None:
    """An absent cause stays absent: the builder's text is never embellished."""

    observed = await _observe_blind([])
    assert observed["screenshot"] is None
    assert SCREENSHOT_CAUSE_KEY not in observed


@pytest.mark.asyncio
async def test_observe_ignores_records_from_other_modules_and_loggers() -> None:
    """Only the pinned file, on the pinned logger, is read as a capture attempt."""

    observed = await _observe_blind(
        [
            # The right logger, but a record from another upstream module.
            (aws_mod._SCREENSHOT_LOGGER, _DESKTOP_ENV, _STATUS_502),
            # The right module, but another logger.
            ("desktopenv.other", _CONTROLLER, _STATUS_502),
            ("desktopenv.env", _CONTROLLER, _STATUS_502),
        ]
    )
    assert SCREENSHOT_CAUSE_KEY not in observed


@pytest.mark.asyncio
async def test_the_cause_count_is_uncapped_while_its_detail_is_bounded() -> None:
    """A long outage is counted honestly without inflating the artifact."""

    observed = await _observe_blind([(aws_mod._SCREENSHOT_LOGGER, _CONTROLLER, _STATUS_502)] * 40)
    cause = observed[SCREENSHOT_CAUSE_KEY]
    assert "upstream_failures=40" in cause
    assert cause.count("status") == aws_mod.MAX_CAUSE_RECORDS
    assert len(cause) <= MAX_OBSERVATION_CAUSE


def test_the_screenshot_capture_target_matches_the_pinned_upstream() -> None:
    """The capture filters on a module basename off a pinned logger name; a
    rename upstream would silently disarm it, so pin both against the
    checkout. Skipped where that checkout is absent (CI)."""

    inputs_root = Path(
        os.environ.get(
            "OSWORLD_INPUTS_ROOT", Path(pwd.getpwuid(os.getuid()).pw_dir) / "worktrees" / "osworld"
        )
    )
    controller = inputs_root / "prepared" / "desktop_env" / "controllers" / "python.py"
    if not controller.exists():  # pragma: no cover - inputs root absent on CI
        pytest.skip("pinned OSWorld checkout not present")
    source = controller.read_text()
    assert f'getLogger("{aws_mod._SCREENSHOT_LOGGER}")' in source
    for prefix, _kind in aws_mod._SCREENSHOT_RECORD_KINDS:
        assert prefix in source, prefix


@pytest.mark.asyncio
async def test_execute_over_real_http_reports_partial_subprocess_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise the control boundary, not X11: no guest display exists on CI."""
    import subprocess
    import sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from lop_osworld_v2_adapter.providers import aws

    marker = tmp_path / "committed.txt"
    requests_seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests_seen.append(payload)
            assert self.path == "/execute"
            assert payload["shell"] is False
            # The guest resolves `python` in its own environment. Use this test
            # environment's interpreter, but execute the received source intact.
            completed = subprocess.run(
                [sys.executable, *payload["command"][1:]], capture_output=True, text=True
            )
            body = json.dumps(
                {
                    "returncode": completed.returncode,
                    "output": completed.stdout,
                    "error": completed.stderr,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(aws, "GUEST_PORT", server.server_port)
    try:
        with _Stubs() as stubs:
            # The real HTTP closure makes requests; boto clients are constructed
            # with fixture credentials and are never invoked by execute().
            stubs.clients.http_post_json = aws.build_clients(CREDS, REGION).http_post_json
            provider = AwsProvider(
                CREDS,
                region=REGION,
                lease_ref="lop-ttl-x",
                clients=stubs.clients,
                sleep=stubs.sleep,
            )
            env = _FakeEnv()
            env.pkgs_prefix = "{command}"
            provider._env = env
            provider._public_ip = "127.0.0.1"
            write = f"from pathlib import Path; Path({str(marker)!r}).open('a').write('once\\n')"
            await provider.execute([write])
            with pytest.raises(GuestExecutionError, match=r"exit 7"):
                await provider.execute([write + "; raise SystemExit(7)", write])
            assert marker.read_text() == "once\nonce\n"
            assert len(requests_seen) == 2
            assert stubs.slept == [3.0]
            # Exercise the actual HTTP -> subprocess path, not just a source
            # string assertion: 100k Unicode cannot fit Linux's single-arg cap.
            large_marker = tmp_path / "large-text"
            text = "🙂" * 100_000
            large = f"from pathlib import Path; Path({str(large_marker)!r}).write_text({text!r})"
            await provider.execute([large])
            assert large_marker.read_text() == text
            assert len(requests_seen) == 3
            assert all(len(arg.encode("utf-8")) <= 64_000 for arg in requests_seen[-1]["command"])
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {"returncode": 7, "error": "PRIVATE_PAYLOAD"},
        {"error": "PRIVATE_PAYLOAD"},
        {"returncode": False},
        {"returncode": "0"},
        RuntimeError("PRIVATE_PAYLOAD"),
        TimeoutError("PRIVATE_PAYLOAD"),
    ],
)
async def test_execute_failure_stops_batch_without_retry_or_payload_leak(
    response: dict[str, Any] | Exception,
) -> None:
    with _Stubs() as stubs:
        provider = AwsProvider(
            CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients, sleep=stubs.sleep
        )
        env = _FakeEnv()
        provider._env = env
        provider._public_ip = "127.0.0.1"
        stubs.guest_default = response
        with pytest.raises(GuestExecutionError) as raised:
            await provider.execute(["first()", "must_not_run()"])
        assert "PRIVATE_PAYLOAD" not in str(raised.value)
        assert "batch not retried" in str(raised.value)
        assert len(stubs.guest_posts) == 1
        assert stubs.slept == []
        assert "executed" not in env.kwargs


@pytest.mark.asyncio
async def test_execute_settles_after_the_batch_and_respond_without_simulator_is_none() -> None:
    with _Stubs() as stubs:
        provider = AwsProvider(
            CREDS, region=REGION, lease_ref="lop-ttl-x", clients=stubs.clients, sleep=stubs.sleep
        )
        env = _FakeEnv()
        provider._env = env
        provider._public_ip = "127.0.0.1"
        await provider.execute(["pyautogui.click(1, 2)"])
        await provider.execute([])
        # The statement crosses as base64 (see ``python_source_argv``), so assert
        # the endpoint contract and decode the payload rather than pinning a
        # literal argv -- the literal shape is the argv exposure that encoding
        # exists to remove.
        #
        # The body also carries the guest's OWN subprocess deadline alongside
        # the command. It is derived from -- and strictly inside -- the socket
        # deadline, so a slow command expires on the guest and comes back as a
        # definite answer instead of expiring on our socket with the command
        # still running. ``test_guest_deadline.py`` pins the derivation.
        #
        # Both properties are asserted here because they are independent and
        # were introduced by separate changes: encoding removes the argv
        # exposure, the deadline makes a slow command answerable. Asserting the
        # dict wholesale would re-pin the literal argv this encoding removes,
        # so the command is decoded and the remaining keys are pinned exactly.
        assert len(stubs.guest_posts) == 1
        post = stubs.guest_posts[0]
        assert post["shell"] is False
        assert post["timeout"] == guest_deadline_for(GUEST_COMMAND_TIMEOUT_S)
        assert set(post) == {"command", "shell", "timeout"}
        command = post["command"]
        assert command[:3] == ["python", "-c", computer_input._SOURCE_BOOTSTRAP]
        assert base64.b64decode("".join(command[3:])).decode("utf-8") == (
            "import pyautogui; pyautogui.click(1, 2)"
        )
        assert "executed" not in env.kwargs
        assert stubs.slept == [3.0, 3.0]
        assert await provider.respond("?") is None
        assert (await provider.observe())["screenshot"] == b"png"


@pytest.mark.asyncio
async def test_the_settle_the_provider_sleeps_is_the_settle_the_harness_funds() -> None:
    """The apparatus pause and the harness's paper settle are ONE number.

    This value is declared twice by necessity, not by accident: this provider
    owns the pause it applies, and the harness script -- which funds the paper
    policy's ``execute`` deadline from it AND seals it in the episode manifest --
    runs with this distribution NOT installed (``scripts/osworld_tag_audit.py``
    documents that the harness does not install the adapter), so it cannot
    import the constant and mirrors it in ``_ACTION_SETTLE_SECONDS``. A mirror
    drifts silently, and in the worst direction available: a sealed bundle
    asserting an apparatus settle the apparatus never slept, which no later
    audit of that bundle can detect.

    So this test is the binding, and it MEASURES the pause rather than reading
    either constant: the default path's real sleep, the harness's mirror and the
    sealed metadata are asserted to be the same number. It lives in this suite
    because the measurement needs this package's stubs, and the adapter source
    tree is on ``sys.path`` here (see conftest) while it is not in the runner's.
    """

    from scripts import run_episode

    with _Stubs() as stubs:
        provider = AwsProvider(
            CREDS,
            region=REGION,
            lease_ref="lop-ttl-settle-mirror",
            clients=stubs.clients,
            sleep=stubs.sleep,
        )
        env = _FakeEnv()
        provider._env = env
        provider._public_ip = "127.0.0.1"
        await provider.execute([])

    # The adapter builds the paid provider with no ``action_delay_s`` (see
    # ``OSWorldV2Adapter._build_aws_provider``), so this is the pause every
    # settled execute pays and the funded deadline has to cover. It is the seam
    # name too: a default edited in ``aws.py`` without moving
    # ``DEFAULT_ACTION_DELAY_S`` fails here rather than silently re-creating the
    # second literal this test exists to prevent.
    assert stubs.slept == [DEFAULT_ACTION_DELAY_S] == [run_episode._ACTION_SETTLE_SECONDS]

    # The manifest's portable metadata subset has no floats, so the sealed value
    # is an integer: comparing numerically is what makes a fractional delay
    # (which would seal a truncated 3) fail here instead of passing on
    # ``int(3.5) == 3``.
    for policy in ("paper", "throughput"):
        metadata = run_episode._infra_disclosure_metadata(
            [f"OSWORLD_ACTION_SETTLE_POLICY={policy}"]
        )
        assert float(metadata["osworld_action_settle_seconds"]) == float(stubs.slept[0])


class _OpaqueSimulatorValue:
    def __str__(self) -> str:
        raise AssertionError("private simulator objects must not be stringified")


_SIMULATOR_VALUES = [
    None,
    123,
    {"internal": "PRIVATE_SIMULATOR_CANARY"},
    _OpaqueSimulatorValue(),
    "public answer",
    "",
    "   ",
]
_SIMULATOR_IDS = [
    "refusal",
    "number",
    "mapping",
    "opaque-object",
    "public-string",
    "empty",
    "whitespace",
]


def _answer_adapter(tmp_path: Path, stubs: _Stubs, value: Any) -> Any:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from lop_osworld_v2_adapter.adapter import OSWorldV2Adapter

    provider = AwsProvider(CREDS, region=REGION, lease_ref="lop-ttl-answer", clients=stubs.clients)
    respond = Mock(return_value=value)
    provider._env = SimpleNamespace(user_simulator=SimpleNamespace(respond=respond))
    adapter = OSWorldV2Adapter(workspace_root=tmp_path)
    # Only the upstream simulator is scripted. No task module, profile, cloud
    # allocation or FakeProvider participates in this answer-bearing boundary.
    adapter._task = taskfile.TaskDescriptor(
        task_id="synthetic",
        instruction="",
        source_sha256="0" * 64,
        user_simulator={"type": "scripted"},
    )
    adapter._provider = provider
    return adapter, respond


@pytest.mark.asyncio
@pytest.mark.parametrize("value", _SIMULATOR_VALUES, ids=_SIMULATOR_IDS)
@pytest.mark.parametrize("boundary", ["provider", "adapter"])
async def test_real_aws_simulator_answer_contract(
    tmp_path: Path, value: Any, boundary: str
) -> None:
    from pydantic import ValidationError

    from local_operator.evaluation.adapters.api import AskUserExchangeParams

    with _Stubs() as stubs:
        adapter, respond = _answer_adapter(tmp_path, stubs, value)
        params = AskUserExchangeParams(
            operation_id="begin", episode_id="episode", ask_id="ask", prompt="Public question?"
        )

        async def call() -> Any:
            if boundary == "provider":
                return await adapter._provider.respond(params.prompt)
            return await adapter.ask_user_exchange(params)

        if value is not None and not isinstance(value, str):
            with pytest.raises(TypeError) as error:
                await call()
            assert str(error.value) == "simulator response must be a string or None"
        elif boundary == "adapter" and isinstance(value, str) and not value.strip():
            with pytest.raises(ValidationError):
                await call()
        else:
            result = await call()
            if boundary == "provider":
                assert result is value
            else:
                assert result.accepted == (value is not None)
                assert result.answer == value and result.request_digest == params.request_digest
        respond.assert_called_once_with("Public question?")
        assert not stubs.http_calls and not stubs.guest_posts


@pytest.mark.asyncio
@pytest.mark.parametrize("value", _SIMULATOR_VALUES, ids=_SIMULATOR_IDS)
async def test_real_aws_answer_never_publishes_coerced_values(
    tmp_path: Path, episode_id: str, value: Any
) -> None:
    from types import SimpleNamespace

    from local_operator.evaluation.evidence.models import UserSimulatorExchangePayload
    from local_operator.evaluation.evidence.verify import verify_bundle
    from local_operator.evaluation.runner.episode import EpisodeRunner
    from tests.unit.evaluation.runner.conftest import (
        FakeAdapter,
        ScriptedModel,
        build_config,
        build_spec,
        payloads,
        selector,
    )

    with _Stubs() as stubs:
        adapter, respond = _answer_adapter(tmp_path, stubs, value)

        class AnswerTransport(FakeAdapter):
            # Reuse the existing no-cloud lifecycle fixture for everything
            # except the real OSWorld -> AwsProvider -> upstream answer path.
            async def handshake(self, *, timeout: float = 10.0) -> Any:
                result = await super().handshake(timeout=timeout)
                metadata = result.metadata.model_copy(
                    update={"capabilities": adapter.metadata.capabilities}
                )
                return result.model_copy(update={"metadata": metadata})

            async def _call_raw(
                self,
                method: Any,
                params: Any,
                result_type: Any,
                *,
                timeout: float,
                execution_overhead_seconds_per_action: float = 0.0,
                timeout_context: str | None = None,
            ) -> Any:
                if method == "ask_user_exchange":
                    self.calls.append(method)
                    return await adapter.ask_user_exchange(params)
                return await super()._call_raw(
                    method,
                    params,
                    result_type,
                    timeout=timeout,
                    execution_overhead_seconds_per_action=(execution_overhead_seconds_per_action),
                    timeout_context=timeout_context,
                )

        async def rescue(descriptor: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(complete=True)

        transport = AnswerTransport(tmp_path, episode_id)
        model = ScriptedModel(["ask", "finish"])
        outcome = await EpisodeRunner(
            build_spec(episode_id),
            build_config(tmp_path),
            selector=selector(tmp_path),
            model=model,
            launch=lambda _: transport,
            rescue=rescue,
            synthetic_model=True,
        ).run()
        respond.assert_called_once_with("What next?")
        assert transport.calls.count("ask_user_exchange") == 1
        assert outcome.bundle_root is not None
        report = verify_bundle(outcome.bundle_root)
        assert report.valid, report.issues
        exchanges = payloads(outcome.bundle_root, UserSimulatorExchangePayload)
        if isinstance(value, str) and value.strip():
            assert outcome.status == "completed", outcome.diagnostic
            assert len(exchanges) == 1 and model.calls == 2
            answer_file = next(
                path
                for path in outcome.bundle_root.rglob(exchanges[0].response_artifact.sha256)
                if path.is_file()
            )
            assert answer_file.read_text() == value
            assert model.histories[1][0].ask_answer == value
        else:
            assert outcome.status == (
                "cancelled" if value is None else "failed"
            ), outcome.diagnostic
            assert outcome.score is not None and outcome.score.status == "unscored"
            assert not exchanges and model.calls == 1
            assert all(turn.ask_answer is None for history in model.histories for turn in history)
            assert "execute" not in transport.calls and "score" not in transport.calls
            assert "PRIVATE_SIMULATOR_CANARY" not in (outcome.diagnostic or "")
            assert not any(
                b"PRIVATE_SIMULATOR_CANARY" in path.read_bytes()
                for path in outcome.bundle_root.rglob("*")
                if path.is_file()
            )
        assert not stubs.http_calls and not stubs.guest_posts


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def test_audit_lists_instances_volumes_and_schedules_or_empty() -> None:
    adapter_filter = [{"Name": "tag:lop:adapter", "Values": ["osworld-v2"]}]
    with _Stubs() as stubs:
        stubs.ec2_stub.add_response(
            "describe_instances",
            {
                "Reservations": [
                    {
                        "Instances": [
                            {
                                "InstanceId": INSTANCE,
                                "State": {"Name": "running"},
                                "Tags": [
                                    {"Key": "lop:episode", "Value": EPISODE},
                                    {"Key": "lop:lease", "Value": LEASE},
                                ],
                            }
                        ]
                    }
                ]
            },
            {
                "Filters": adapter_filter
                + [{"Name": "instance-state-name", "Values": list(aws_mod.LIVE_STATES)}]
            },
        )
        stubs.ec2_stub.add_response(
            "describe_volumes",
            {"Volumes": [{"VolumeId": "vol-1", "State": "available", "Tags": []}]},
            {"Filters": adapter_filter},
        )
        stubs.sched_stub.add_response(
            "list_schedules",
            {
                "Schedules": [
                    {"Name": f"lop-ttl-{EPISODE}", "State": "ENABLED"},
                    {"Name": LEASE, "State": "ENABLED"},
                    {"Name": cleanup.ATTEMPT_PREFIX + "2" * 32, "State": "ENABLED"},
                ]
            },
            {"NamePrefix": "lop-ttl-"},
        )
        found = AwsProvider.audit(stubs.clients)
        stubs.ec2_stub.assert_no_pending_responses()
        stubs.sched_stub.assert_no_pending_responses()
    assert [(f["kind"], f["id"], f["episode"]) for f in found] == [
        ("instance", INSTANCE, EPISODE),
        ("volume", "vol-1", None),
        ("schedule", f"lop-ttl-{EPISODE}", EPISODE),
        ("schedule", LEASE, EPISODE),
        ("schedule", cleanup.ATTEMPT_PREFIX + "2" * 32, None),
    ]

    with _Stubs() as stubs:
        stubs.ec2_stub.add_response("describe_instances", {"Reservations": []}, {"Filters": ANY})
        stubs.ec2_stub.add_response("describe_volumes", {"Volumes": []}, {"Filters": ANY})
        stubs.sched_stub.add_response(
            "list_schedules", {"Schedules": []}, {"NamePrefix": "lop-ttl-"}
        )
        assert AwsProvider.audit(stubs.clients) == []


# ---------------------------------------------------------------------------
# clients / ttl
# ---------------------------------------------------------------------------


def test_build_clients_pins_the_region_and_the_credential_values() -> None:
    clients = aws_mod.build_clients(CREDS, "us-east-1")
    assert clients.ec2.meta.region_name == "us-east-1"
    assert clients.scheduler.meta.region_name == "us-east-1"
    frozen = clients.ec2._request_signer._credentials
    assert frozen.access_key == "AKIATEST"
    assert frozen.secret_key == "marker-secret"


def test_ttl_seconds_derivation() -> None:
    assert ttl_seconds_for(None) == aws_mod.DEFAULT_TTL_SECONDS
    assert ttl_seconds_for(1_800_000) == 1800 + aws_mod.TTL_SLACK_SECONDS
    assert ttl_seconds_for(0) == aws_mod.TTL_SLACK_SECONDS
    assert ttl_seconds_for(1_800_000, override=60) == aws_mod.TTL_SLACK_SECONDS
    assert ttl_seconds_for(None, override=5000) == 5000


def test_credentials_repr_never_echoes_the_secret() -> None:
    assert "marker-secret" not in repr(CREDS)
    assert "marker-secret" not in str(CREDS)


def _volume_infra(value: str) -> tuple[ScopedInfraValue, ...]:
    return _infra() + (
        ScopedInfraValue(name="AWS_ROOT_VOLUME_SIZE", purpose="benchmark_compute", value=value),
    )


def _describe_images_response(size_gb: int) -> dict[str, Any]:
    return {
        "Images": [
            {
                "ImageId": _plan().ami_id,
                "RootDeviceName": "/dev/sda1",
                "BlockDeviceMappings": [
                    {"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": size_gb}},
                ],
            }
        ]
    }


@pytest.mark.asyncio
async def test_a_resolved_root_volume_override_reaches_run_instances(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The override must reach the actual API call, not merely the plan.

    A unit test of the pure function would still pass if ``volume_gb`` were
    dropped on the way to ``run_instances`` -- which is exactly the failure
    that would leave the guest on the 2.2 GB-free disk its recorder exhausts
    at ~t+383s, while every test stayed green. The stubbed client asserts the
    exact launch parameters, so ``VolumeSize`` here is the number AWS would
    actually receive.
    """

    task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")
    plan = provisioning.resolve(task, episode_id=EPISODE, infra_values=_volume_infra("120"))
    assert plan.volume_gb == 120

    with _Stubs() as stubs:
        # The floor check reads the AMI, so the lookup still happens -- but now
        # to validate rather than to supply the size.
        _expect_describe_images(stubs)
        _expect_run_instances(stubs, plan=plan, volume_gb=120)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_FakeEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        await provider.allocate(plan, task, cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_a_root_volume_smaller_than_the_ami_snapshot_is_refused_before_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """EBS cannot restore a snapshot into a smaller volume, so this is doomed.

    AWS refuses it with an InvalidBlockDeviceMapping that names neither size.
    Failing here instead produces a message carrying both numbers and the name
    of the knob to change -- and does it before run_instances, so no instance
    and no volume are ever created.
    """

    task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")
    plan = provisioning.resolve(task, episode_id=EPISODE, infra_values=_volume_infra("20"))
    assert plan.volume_gb == 20

    with _Stubs() as stubs:
        # The release AMI's own root snapshot is 30 GiB; 20 cannot hold it.
        stubs.ec2_stub.add_response(
            "describe_images", _describe_images_response(30), {"ImageIds": [_plan().ami_id]}
        )
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_FakeEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        with pytest.raises(AllocationError) as excinfo:
            await provider.allocate(plan, task, cache_root=_cache_root(tmp_path))
        message = str(excinfo.value)
        # Both numbers and the remedy, which is the entire point of the check.
        assert "20" in message and "30" in message
        assert "AWS_ROOT_VOLUME_SIZE" in message
        # No run_instances was queued, and the same episode can still reserve.
        stubs.ec2_stub.assert_no_pending_responses()
        fleet.Fleet.parse(_FLEET).reserve(EPISODE, 7200)


@pytest.mark.asyncio
async def test_a_root_volume_equal_to_the_ami_snapshot_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The floor is >=, not >. Rejecting an exact match would refuse a size AWS
    accepts, and would be invisible until an operator picked exactly 30."""

    task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")
    plan = provisioning.resolve(task, episode_id=EPISODE, infra_values=_volume_infra("30"))

    with _Stubs() as stubs:
        stubs.ec2_stub.add_response(
            "describe_images", _describe_images_response(30), {"ImageIds": [_plan().ami_id]}
        )
        _expect_run_instances(stubs, plan=plan, volume_gb=30)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_FakeEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        await provider.allocate(plan, task, cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_the_default_path_still_applies_osworlds_forty_gib_floor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Splitting the AMI lookup must not change the no-override behaviour.

    ``_resolve_root_volume_size`` keeps OSWorld's 40 GiB floor while the new
    floor CHECK needs the AMI's real 30; a single function serving both would
    have to pick one and be wrong for the other. This pins the default half.
    """

    task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")
    plan = _plan()
    assert plan.volume_gb is None

    with _Stubs() as stubs:
        _expect_describe_images(stubs)  # AMI declares 30
        _expect_run_instances(stubs, plan=plan, volume_gb=40)  # floor wins
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_FakeEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        await provider.allocate(plan, task, cache_root=_cache_root(tmp_path))
        stubs.ec2_stub.assert_no_pending_responses()


# ---------------------------------------------------------------------------
# the post-reset instruction read (the reset seam)
# ---------------------------------------------------------------------------


class _RuntimeInstructionEnv(_FakeEnv):
    """A fake whose mapping instruction CHANGES during setup.

    This is the shape the pinned DesktopEnv creates for a profile-dependent
    task: ``_set_task_info`` caches the mapping value BEFORE task setup
    (desktop_env.py:370 vs :375), the setup then updates the state the
    mapping computes from, and ``_get_obs`` keeps serving the cached -- now
    stale -- text. The provider must serve the POST-setup accessor value.
    """

    STALE = "Neutral task: open the app"
    FULL = "Neutral task: open the app, then finish the profile-governed flow"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.instruction_reads = 0
        self.instruction_value = self.STALE

    def _task_get(self, task_config: Any, key: str, default: Any = None) -> Any:
        if key == "instruction":
            self.instruction_reads += 1
            return self.instruction_value
        return _FakeEnv._task_get(task_config, key, default)

    def reset(self, task_config: Any) -> None:
        self.instruction_value = self.STALE
        super().reset(task_config)  # caches STALE: upstream's own read
        # The "setup" this reset just ran updated the profile the mapping
        # computes from; post-setup reads now see the full text.
        self.instruction_value = self.FULL


class _UnusableInstructionEnv(_FakeEnv):
    """The post-setup accessor read fails: None, blank, or an exception.

    The FIRST instruction read (upstream's own cache read inside reset)
    always succeeds; only the SECOND read -- the provider's post-reset one --
    hits the mode. That ordering is what makes these cases test the seam
    rather than upstream's reset.
    """

    def __init__(self, *, mode: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.mode = mode
        self.instruction_reads = 0
        self.instruction_value = "neutral pre-setup placeholder"

    def _task_get(self, task_config: Any, key: str, default: Any = None) -> Any:
        if key == "instruction":
            self.instruction_reads += 1
            if self.instruction_reads == 1:
                return self.instruction_value
            if self.mode == "missing":
                return None
            if self.mode == "blank":
                return "   \n  "
            raise RuntimeError("profile exploded while reading the instruction")
        return _FakeEnv._task_get(task_config, key, default)


class _NoAccessorEnv:  # pragma: no cover - see the helper-level test
    """A build without the official accessor: the seam refuses, never guesses.

    Deliberately NOT a ``_FakeEnv``: the whole point is that the attribute a
    provider looks for is absent, and subclassing would inherit it. This
    carries only what ``allocate`` touches before the seam read.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.provider = _UpstreamProviderShape()
        self.manager = self.provider
        self.is_environment_used = False
        self.path_to_vm: str = str(kwargs.get("path_to_vm", ""))
        self.snapshot_name: str = str(kwargs.get("snapshot_name", ""))

    def reset(self, task_config: Any) -> None:
        self.is_environment_used = True


def _instruction_provider(
    stubs: _Stubs,
    monkeypatch: pytest.MonkeyPatch,
    env_type: type[Any],
    envs: list[Any],
) -> AwsProvider:
    def factory(**kwargs: Any) -> Any:
        env = env_type(**kwargs)
        envs.append(env)
        return env

    return _provider(
        stubs,
        monkeypatch,
        desktop_env_factory=factory,
        task_factory=lambda t: {"id": t.task_id, "instruction": "neutral pre-setup placeholder"},
    )


@pytest.mark.asyncio
async def test_the_reset_observation_carries_the_post_setup_instruction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The frame the model first sees carries the FULL post-setup text.

    Upstream's cache is the pre-setup value; the observation must carry the
    accessor's post-setup read instead -- never the cache, never a prefix,
    never None. Also pins the READ COUNT: one seam read total, no matter how
    many frames are observed.
    """

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        envs: list[Any] = []
        provider = _instruction_provider(stubs, monkeypatch, _RuntimeInstructionEnv, envs)

        await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))
        first = await provider.observe()
        second = await provider.observe()
        stubs.ec2_stub.assert_no_pending_responses()

    assert first["instruction"] == _RuntimeInstructionEnv.FULL
    assert second["instruction"] == _RuntimeInstructionEnv.FULL
    # Equality is the discriminating evidence: the stale cache and the full
    # text differ, so this cannot be a prefix or the cached value.
    assert first["instruction"] != _RuntimeInstructionEnv.STALE
    assert envs[0].instruction == _RuntimeInstructionEnv.STALE
    # ONE accessor read at the seam, on top of upstream's own cache read; the
    # two observes above added none.
    assert envs[0].instruction_reads == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_fragment"),
    [("missing", "got NoneType"), ("blank", "got str")],
)
async def test_an_unusable_instruction_refuses_before_any_observation(
    mode: str, expected_fragment: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Absent or blank post-setup text: refuse at the seam, not later.

    The refusal lands inside ``allocate`` -- before any observation exists,
    therefore before any model request -- and the provider keeps no env,
    because a half-set-up environment must not be served from.
    """

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)

        def factory(**kwargs: Any) -> _FakeEnv:
            return _UnusableInstructionEnv(mode=mode, **kwargs)

        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {
                "id": t.task_id,
                "instruction": "neutral pre-setup placeholder",
            },
        )
        with pytest.raises(InstructionUnavailable) as excinfo:
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))

    assert expected_fragment in str(excinfo.value)
    assert provider._env is None


@pytest.mark.asyncio
async def test_a_getter_exception_is_chained_into_the_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A raising accessor is an apparatus error with its cause, not a default."""

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)

        def factory(**kwargs: Any) -> _FakeEnv:
            return _UnusableInstructionEnv(mode="raises", **kwargs)

        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=factory,
            task_factory=lambda t: {
                "id": t.task_id,
                "instruction": "neutral pre-setup placeholder",
            },
        )
        with pytest.raises(InstructionUnavailable) as excinfo:
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))

    cause = excinfo.value.__cause__
    assert isinstance(cause, RuntimeError)
    assert "profile exploded" in str(cause)


@pytest.mark.asyncio
async def test_a_build_without_the_accessor_refuses_rather_than_guessing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No ``_task_get`` at all: the seam cannot read the text, so it refuses."""

    with _Stubs() as stubs:
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        envs: list[Any] = []
        provider = _instruction_provider(stubs, monkeypatch, _NoAccessorEnv, envs)
        with pytest.raises(InstructionUnavailable) as excinfo:
            await provider.allocate(_plan(), _task(), cache_root=_cache_root(tmp_path))

    assert "_task_get" in str(excinfo.value)


# ----------------------------------------------------------------------
# Guest X-display leak fix (see ``guest_xcursor``)
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_allocate_always_records_the_xcursor_patch_outcome(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """FAIL-OPEN, NEVER SILENT: the stubbed guest is not the stock image, so
    the patch does not apply -- and the episode still allocates AND the record
    says ``applied: false`` with the reason. A silent no-op is the failure."""

    with _Stubs() as stubs:
        root = await _allocate_with_guest(stubs, monkeypatch, tmp_path)

    record = json.loads((root / guest_xcursor.EVIDENCE_FILENAME).read_bytes())
    assert record["applied"] is False
    assert record["status"] in ("unrecognised", "failed", "unreachable")
    assert record["reason"]
    assert record["upstream"]["merge_sha"] == guest_xcursor.UPSTREAM_MERGE_SHA


@pytest.mark.asyncio
async def test_allocate_patches_a_stock_guest_before_upstream_resets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The patch lands BEFORE upstream's reset, so the first frame is leak-free."""

    state = {"sha": guest_xcursor.STOCK_SHA256, "pids": [101, 102]}

    def inspect_reply() -> dict[str, Any]:
        return {
            "returncode": 0,
            "output": json.dumps({"sha256": state["sha"], "server_pids": state["pids"]}),
            "error": "",
        }

    _ResetRecordingEnv.posts_at_reset = None
    with _Stubs() as stubs:
        _ResetRecordingEnv.stubs = stubs
        original = stubs.clients.http_post_json

        def post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
            argv = payload.get("command", [])
            if argv[:2] == ["python3", "-c"] and argv[2] == guest_xcursor._INSPECT_SOURCE:
                stubs.guest_posts.append(payload)
                return inspect_reply()
            if argv[:2] == ["python3", "-c"] and argv[2] == guest_xcursor._WRITE_SOURCE:
                stubs.guest_posts.append(payload)
                assert (
                    hashlib.sha256(base64.b64decode(argv[5])).hexdigest()
                    == guest_xcursor.PATCHED_SHA256
                )
                state["sha"] = guest_xcursor.PATCHED_SHA256
                state["pids"] = [101, 103]  # werkzeug re-execs the serving child
                return {"returncode": 0, "output": json.dumps({"written": True}), "error": ""}
            return original(url, payload, timeout)

        stubs.clients.http_post_json = post
        _expect_describe_images(stubs)
        _expect_run_instances(stubs)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_ResetRecordingEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        root = _cache_root(tmp_path)
        await provider.allocate(_plan(), _task(), cache_root=root)

    record = json.loads((root / guest_xcursor.EVIDENCE_FILENAME).read_bytes())
    assert record["applied"] is True and record["status"] == "applied"
    assert provider.guest_xcursor_patch is not None and provider.guest_xcursor_patch.applied
    write_index = next(
        i for i, p in enumerate(stubs.guest_posts) if p["command"][2] == guest_xcursor._WRITE_SOURCE
    )
    assert _ResetRecordingEnv.posts_at_reset is not None
    assert write_index < _ResetRecordingEnv.posts_at_reset


@pytest.mark.asyncio
@pytest.mark.parametrize("volume", ["120", None])
async def test_the_root_filesystem_is_grown_exactly_when_a_volume_size_was_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, volume: str | None
) -> None:
    """Upstream's gate, wired: ``volume_size`` set grows, ``None`` does not.

    Every campaign record read ``disk_bytes`` 120 GiB around a 29.5G
    filesystem because the adapter sized the volume and never grew into it.
    ``DesktopEnv(volume_size=N)`` would have; the default would not -- so the
    override grows and the default leaves the AMI's filesystem alone.
    """

    task = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/task_plain.py")
    infra = _volume_infra(volume) if volume is not None else _infra()
    plan = provisioning.resolve(task, episode_id=EPISODE, infra_values=infra)

    with _Stubs() as stubs:
        stubs.guest_default = {"returncode": 0, "output": str(2_200_000_000), "error": ""}
        # The geometry before (29.5G in 120 GiB) and after the grow.
        stubs.guest_responses.append(
            ("--output=size", {"returncode": 0, "output": "30993747968\n128849018880\n"})
        )
        _expect_describe_images(stubs)
        _expect_run_instances(stubs, plan=plan, volume_gb=120 if volume else None)
        _expect_create_schedule(stubs)
        _expect_running(stubs)
        provider = _provider(
            stubs,
            monkeypatch,
            desktop_env_factory=_FakeEnv,
            task_factory=lambda t: {"id": t.task_id, "instruction": "do it"},
        )
        root = _cache_root(tmp_path)
        await provider.allocate(plan, task, cache_root=root)

    grow_posts = [post for post in stubs.guest_posts if "growpart" in " ".join(post["command"])]
    report = json.loads((root / "guest-preparation.json").read_bytes())
    names = [step["name"] for step in report["steps"]]
    if volume is None:
        assert grow_posts == []
        assert report["root_grow_requested"] is False
        assert "grow-root-filesystem" not in names
        return
    assert len(grow_posts) == 1
    # The grow's own ceiling reached the guest, not the 60 s reclamation one.
    assert grow_posts[0]["timeout"] == guest_deadline_for(guest_disk.GROW_TIMEOUT_S)
    assert report["root_grow_requested"] is True
    # The plan's size AND its source reach the record: PLAIN declares no
    # volume_size, so 120 is the override filling it -- the disclosed deviation.
    assert (report["requested_volume_gb"], report["volume_size_source"]) == (120, "override")
    assert names.index("clear-snapd-download-scratch") < names.index("grow-root-filesystem")
    assert "measure-geometry-after" in names
    assert report["blocking_steps"] == []


@pytest.mark.asyncio
async def test_a_hold_answered_500_once_is_retried_on_the_provider_cadence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The t33v-t054 refusal, replayed end to end through the real runner.

    ``http_post_json`` raises ``requests.HTTPError`` for the guest's 500, as
    the live run recorded; the provider's injected sleep paces the retry on
    its own recovery cadence, and the episode is no longer refused.
    """

    import requests

    response = requests.Response()
    response.status_code = 500
    calls = {"hold": 0}

    with _Stubs() as stubs:
        stubs.guest_default = {"returncode": 0, "output": str(2_200_000_000), "error": ""}
        original = stubs.clients.http_post_json

        def flaky_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
            if "snap refresh --hold" in " ".join(payload.get("command", [])):
                calls["hold"] += 1
                if calls["hold"] == 1:
                    stubs.guest_posts.append(payload)
                    raise requests.HTTPError("500 Server Error", response=response)
            return original(url, payload, timeout)

        stubs.clients = _Clients(
            ec2=stubs.clients.ec2,
            scheduler=stubs.clients.scheduler,
            http_get=stubs.clients.http_get,
            http_post_json=flaky_post,
        )
        root = await _allocate_with_guest(stubs, monkeypatch, tmp_path)

    report = json.loads((root / "guest-preparation.json").read_bytes())
    hold = next(s for s in report["steps"] if s["name"] == "hold-snap-auto-refresh")
    assert hold["status"] == "ok"
    assert hold["attempts"] == 2
    assert report["blocking_steps"] == []
    assert stubs.slept[:1] == [aws_mod._RECOVERY_PROBE_DELAYS_S[0]]
