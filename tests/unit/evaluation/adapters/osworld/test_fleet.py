"""Cloud-free admission tests at the shared ledger and native send boundary."""

from __future__ import annotations

import hashlib
import runpy
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any
from unittest.mock import Mock

import pytest
from lop_osworld_v2_adapter import fleet, provisioning

from benchmarks.osworld_v2_adapter.scripts import stage_aws_manager
from local_operator.evaluation.adapters.api import ScopedInfraValue


@pytest.fixture
def values(tmp_path: Path) -> dict[str, str]:
    return {
        fleet.RUN: "matched-A",
        fleet.LEDGER: str(tmp_path / "shared ledger.db"),
        fleet.HOURS: "5",
        fleet.EPISODE: "arm-1-task-2",
    }


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        (fleet.RUN, ""),
        (fleet.RUN, "not a tag"),
        (fleet.LEDGER, "relative.db"),
        (fleet.HOURS, "0"),
        (fleet.HOURS, "-1"),
        (fleet.HOURS, "NaN"),
        (fleet.HOURS, "inf"),
        (fleet.TRIAL, "124"),
        (fleet.TRIAL, "1000"),
        (fleet.TRIAL, "1001"),
    ],
)
def test_no_implicit_allowance_or_unlabelled_override(
    values: dict[str, str], key: str, bad: str
) -> None:
    with pytest.raises(fleet.FleetError, match=key):
        fleet.Fleet.parse({**values, key: bad})


def test_duplicate_or_wrong_scope_cannot_choose_a_different_policy() -> None:
    run = ScopedInfraValue(name=fleet.RUN, purpose="benchmark_compute", value="run")
    with pytest.raises(provisioning.ProvisioningError, match=fleet.RUN):
        provisioning.resolve_fleet((run, run))
    with pytest.raises(provisioning.ProvisioningError, match=fleet.RUN):
        provisioning.resolve_fleet((run.model_copy(update={"purpose": "artifact_storage"}),))


def test_only_offline_init_can_create_a_ledger_and_policy_is_immutable(
    values: dict[str, str],
) -> None:
    policy = fleet.Fleet.parse(values)
    with pytest.raises(sqlite3.OperationalError):
        policy.reserve("episode", 1)
    assert not policy.ledger.exists()
    policy.initialize()
    with pytest.raises(FileExistsError):
        policy.initialize()
    for key, val in ((fleet.RUN, "other"), (fleet.HOURS, "6"), (fleet.TRIAL, "125")):
        with pytest.raises(fleet.FleetError, match="mismatch"):
            fleet.Fleet.parse({**values, key: val}).reserve("episode", 1)
    policy.reserve("episode", 5 * 3600)
    with pytest.raises(fleet.FleetError, match="exhausted"):
        policy.reserve("next", 1)


@pytest.mark.parametrize("contents", [b"", b"not a SQLite ledger"])
def test_truncated_or_corrupt_ledger_never_grants_a_fresh_allowance(
    values: dict[str, str], contents: bytes
) -> None:
    policy = fleet.Fleet.parse(values)
    policy.ledger.write_bytes(contents)
    with pytest.raises(sqlite3.DatabaseError):
        policy.reserve("episode", 1)
    # Leave the original evidence intact for reconciliation, not auto-repair.
    assert policy.ledger.read_bytes() == contents


def test_workers_racing_for_one_remaining_lease(values: dict[str, str]) -> None:
    fleet.Fleet.parse(values).initialize()
    barrier = Barrier(4)

    def attempt(i: int) -> bool:
        controller = fleet.Fleet.parse(values)
        barrier.wait()
        try:
            controller.reserve(f"ep-{i}", 5 * 3600)
        except fleet.FleetError as error:
            assert "exhausted" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert sum(workers.map(attempt, range(4))) == 1


def _request() -> dict[str, Any]:
    return {
        "BlockDeviceMappings": [{"Ebs": {"Iops": 4000, "VolumeSize": 120, "Throughput": 1000}}],
        "TagSpecifications": [
            {"ResourceType": "instance", "Tags": [{"Key": "Name", "Value": "A"}]}
        ],
    }


@pytest.mark.parametrize("throughput", [1000, 125])
def test_native_preflight_and_atomic_request(
    values: dict[str, str], monkeypatch: pytest.MonkeyPatch, throughput: int
) -> None:
    monkeypatch.delenv(fleet.TRIAL, raising=False)
    if throughput != 1000:
        values[fleet.TRIAL] = str(throughput)
    for key, val in values.items():
        monkeypatch.setenv(key, val)
    fleet.Fleet.parse(values).initialize()
    for seconds, enabled, role in [(0, True, "role"), (1, False, "role"), (1, True, " ")]:
        with pytest.raises(fleet.FleetError):
            fleet.native_launch(_request(), seconds, enabled, role)
    with monkeypatch.context() as m:
        m.delenv(fleet.EPISODE)
        with pytest.raises(fleet.FleetError, match=fleet.EPISODE):
            fleet.native_launch(_request(), 18000, True, "role")
    params = _request()
    fleet.native_launch(params, 18000, True, "role")
    assert params["BlockDeviceMappings"][0]["Ebs"] == {
        "Iops": 4000,
        "VolumeSize": 120,
        "Throughput": throughput,
        "DeleteOnTermination": True,
    }
    expected = {"osworld:run": values[fleet.RUN], "osworld:episode": values[fleet.EPISODE]}
    if throughput != 1000:
        expected["osworld:gp3-trial-mibps"] = str(throughput)
    assert {
        spec["ResourceType"]: {t["Key"]: t["Value"] for t in spec["Tags"]}
        for spec in params["TagSpecifications"]
    } == {"volume": expected, "instance": {**expected, "Name": "A"}}
    retry = _request()
    with pytest.raises(fleet.FleetError, match="already reserved"):
        fleet.native_launch(retry, 18000, True, "role")
    assert retry["ClientToken"] == params["ClientToken"]
    # The adapter's independent connection sees the native charge too.
    with pytest.raises(fleet.FleetError, match="exhausted"):
        fleet.Fleet.parse(values).reserve("other", 1)


def test_refuse_unknown_native_source_without_writing(tmp_path: Path) -> None:
    source = tmp_path / "manager.py"
    source.write_bytes(b"# different upstream revision")
    output = tmp_path / "new"
    with pytest.raises(ValueError, match="SHA-256"):
        stage_aws_manager.stage(source, output)
    assert not output.exists()
    assert source.read_bytes() == b"# different upstream revision"


def test_staged_native_reset_only_terminates_after_admission(
    tmp_path: Path, values: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Minimal offline upstream shapes: pin both fixtures just for this build.
    # Exercise the generated code, including ordering, not just text matching.
    manager = tmp_path / "manager.py"
    provider = tmp_path / "provider.py"
    manager.write_text("""
def allocate(run_instances_params):
    if True:
        response = ec2_client.run_instances(**run_instances_params)
        instance_id = response['Instances'][0]['InstanceId']
        # Create TTL schedule
        raise AssertionError('warning-only lease path')
        waiter = ec2_client.get_waiter('instance_running')
""")
    provider.write_text("""
class Provider:
    region = 'test'
    def revert(self, path_to_vm, instance):
        if True:
            # Step 2: Terminate the old instance
            ec2_client.terminate_instances(InstanceIds=[path_to_vm])
            # Step 3: Launch a new instance
            run_instances_params = request()
            new_instance = ec2_client.run_instances(**run_instances_params)
            new_instance_id = new_instance['Instances'][0]['InstanceId']
            logger.info(f"Waiting for instance {new_instance_id}")
            ec2_client.get_waiter('instance_running')
            # Schedule cloud-side termination
            raise AssertionError('late lease path')
            try:
                instance_details = new_instance_id
                return instance_details
            finally:
                pass
""")
    for name, src in [("MANAGER_SHA256", manager), ("PROVIDER_SHA256", provider)]:
        monkeypatch.setattr(stage_aws_manager, name, hashlib.sha256(src.read_bytes()).hexdigest())
    output = tmp_path / "overlay"
    stage_aws_manager.stage(manager, output)
    assert (output / "_lop_fleet.py").read_bytes() == stage_aws_manager.GUARD.read_bytes()
    with pytest.raises(FileExistsError):
        stage_aws_manager.stage(manager, output)
    monkeypatch.setitem(sys.modules, "desktop_env.providers.aws._lop_fleet", fleet)
    monkeypatch.delenv(fleet.TRIAL, raising=False)
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    fleet.Fleet.parse(values).initialize()
    sdk = Mock()
    sdk.run_instances.side_effect = [{"Instances": [{"InstanceId": i}]} for i in ("i-old", "i-new")]
    context = dict(
        ec2_client=sdk,
        region="test",
        logger=Mock(),
        request=_request,
        schedule_instance_termination=sdk.schedule,
        ttl_seconds=9000,
        ttl_enabled=True,
        enable_ttl=True,
        AWS_SCHEDULER_ROLE_ARN="role",
    )
    runpy.run_path(str(output / "manager.py"), context)["allocate"](_request())
    revert = runpy.run_path(str(output / "provider.py"), context)["Provider"]().revert
    initial = sdk.run_instances.call_args.kwargs
    tags = initial["TagSpecifications"][0]["Tags"]
    sdk.reset_mock()
    for key in ["osworld:run", "osworld:episode"]:
        foreign = [t if t["Key"] != key else {"Key": key, "Value": "other"} for t in tags]
        with pytest.raises(fleet.FleetError, match="not owned"):
            revert("i-old", {"InstanceId": "i-old", "Tags": foreign})
    assert not sdk.mock_calls
    old = {"InstanceId": "i-old", "Tags": tags}
    assert revert("i-old", old) == "i-new"
    assert [call[0] for call in sdk.mock_calls] == [
        "terminate_instances",
        "run_instances",
        "schedule",
        "get_waiter",
    ]
    replacement = sdk.run_instances.call_args.kwargs
    assert replacement["ClientToken"] != initial["ClientToken"]
    for spec in replacement["TagSpecifications"]:
        assert {"Key": "osworld:replaces", "Value": "i-old"} in spec["Tags"]
        assert {"Key": "osworld:episode", "Value": values[fleet.EPISODE]} in spec["Tags"]
    sdk.reset_mock()
    with pytest.raises(fleet.FleetError, match="already reserved"):
        revert("i-old", old)
    with pytest.raises(fleet.FleetError, match="exhausted"):
        revert(
            "i-new", {"InstanceId": "i-new", "Tags": replacement["TagSpecifications"][0]["Tags"]}
        )
    assert not sdk.mock_calls
