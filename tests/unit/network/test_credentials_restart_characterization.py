"""Genuine-process restart characterization for borrowed credential grants.

Each phase is a new interpreter and process-group leader over the same synthetic
owner/borrower roots.  The real client, GrantCache, owner broker, AuthStore,
placement/lifecycle stores and audit JSONL are used; only the relay hop is an
in-process synthetic transport.  No OAuth UI, live provider or live mesh is used.

R = real owner _resolve_once entries. D = borrower grant frames dialled to the
owner. P = interactive start_grant calls. I = loopback IdP POSTs (kept separate).
Replies include cache hits; refusal replies and owner refusal audits are separate.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.network.credentials import lifecycle
from local_operator.network.store import audit_path
from tests.unit.network.test_credential_limit_skip import borrowed  # noqa: F401 — fixture
from tests.unit.network.test_credentials_owner import (  # noqa: F401 — fixtures by import
    BORROWER_DEVICE,
    OWNER_DEVICE,
    STUB_PROVIDER,
    idp,
    owner,
    stub_provider,
)

_FIXTURES = (borrowed, owner, idp, stub_provider)
pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
_NETWORK = "n_owner"
_SESSION = "sess-restart"
_SCOPE = "native:meshtest:c3ludGhldGlj"
_ACCESS_CANARY = "synthetic-access-restart-canary-5b21"
_REFRESH_CANARY = "synthetic-refresh-restart-canary-7c42"

_CHILD_SRC = r'''
import asyncio
import json
import os
import sys
import time
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
process_started_ns = time.time_ns()
owner_root = Path(cfg["owner_root"])
borrower_root = Path(cfg["borrower_root"])
key = cfg["key"]
session = cfg["session"]
mode = cfg["mode"]

import local_operator
from local_operator.network import relay as relay_mod
from local_operator.network import store as net_store
from local_operator.network.audit import AuditLog
from local_operator.network.credentials import _LocalOps
from local_operator.network.credentials import client as client_mod
from local_operator.network.credentials import lifecycle
from local_operator.network.credentials import owner as owner_mod
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials.client import MeshCredentialClient
from local_operator.network.credentials.state import PlacementState
from local_operator.network.credentials.types import BrokerError, Grant
from local_operator.providers import registry
from local_operator.providers.auth_store import AuthStore
import local_operator.mcp.grants as grant_ui

assert Path(local_operator.__file__).is_relative_to(cfg["worktree"])

async def no_refresh(*args, **kwargs):
    raise AssertionError("live synthetic rows must not refresh")

registry._BY_ID[key] = registry.ProviderDefinition(
    id=key,
    name="Restart synthetic",
    refresh_token=no_refresh,
    get_api_key=lambda creds: str(creds.get("access") or ""),
    store_credentials_as=key,
)

class Link:
    def __init__(self, device_id):
        self.device_id = device_id

resolves = []
dials = []
prompts = []
replies = []
req = 0
policy_changed = False
delayed_observed = False

auth = AuthStore(config_dir=owner_root)
audit = AuditLog(root=owner_root)
broker = owner_mod.MeshCredentialBroker(
    root=owner_root,
    self_device=cfg["owner_device"],
    self_device_name="owner-laptop",
    network_id=cfg["network"],
    auth_store=auth,
    audit=audit,
)
real_resolve = broker._resolve_once

async def counted_resolve(**fields):
    resolves.append({
        "by": fields.get("by", ""),
        "for_session": fields.get("for_session", ""),
        "peer_excluded": list(fields.get("peer_excluded", ())),
        "anchor": fields.get("anchor"),
        "policy": fields.get("policy", ""),
    })
    return await real_resolve(**fields)

broker._resolve_once = counted_resolve
client = MeshCredentialClient(
    root=borrower_root,
    self_device=cfg["borrower_device"],
    network_id=cfg["network"],
    placement=placement_mod.PlacementDocument.load(
        cfg["network"], borrower_root, self_device=cfg["borrower_device"]
    ),
    state=PlacementState(cfg["network"], root=borrower_root),
)
ops = _LocalOps(server=None)
ops._client = client


def observe(generation, state="available"):
    result = lifecycle.LifecycleStore(cfg["network"], borrower_root).observe(
        lifecycle.Observation(
            owner=cfg["owner_device"],
            key=key,
            account_scope_ref=cfg["scope"],
            login_chain_revision=1,
            material_generation=generation,
            state=state,
        )
    )
    assert result.reason in (lifecycle.OBSERVED, lifecycle.OBSERVED_REPLAY), result


def ask_owner(self, owner_device, frame, *, required_capability=""):
    global req, policy_changed, delayed_observed
    req += 1
    dials.append({
        "from_device": frame.get("from_device", ""),
        "for_session": frame.get("for_session", ""),
        "exclude": list(frame.get("exclude_credential_ids") or ()),
        "affinity": frame.get("affinity"),
        "demote": list(frame.get("demote_credential_ids") or ()),
        "model_id": frame.get("model_id", ""),
    })
    reply = broker.on_broker(Link(self.self_device), {**frame, "req": req})
    if mode == "policy" and req == 1:
        (owner_root / "config.yml").write_text(
            "values:\n  retry:\n    accountSelectionPolicy: fair\n", encoding="utf-8"
        )
        policy_changed = True
    if mode == "delayed" and req == 1:
        # The owner answered under the old generation; publish the new generation
        # before that old reply reaches the client's adoption/CAS boundary.
        observe(cfg["generation"] + 1)
        delayed_observed = True
    return reply


def control(_record, op, **frame):
    frame.pop("timeout", None)
    frame.pop("report_timeout", None)
    if op == "credential_grant":
        return {"op": "ack", "detail": ops.grant(frame)}
    raise AssertionError("unexpected op " + op)


async def prompt(*args, **kwargs):
    prompts.append("start_grant")
    raise AssertionError("this non-interactive characterization must not prompt")


net_store.find_own_relay = lambda _root: object()
relay_mod.control_request = control
client_mod.MeshCredentialClient._ask_owner_directly = ask_owner
grant_ui.start_grant = prompt


def cache_slots():
    # Private read is intentional: the proof is the actual process-memory map,
    # including its (key, session_id) partition, not a new client-object proxy.
    return sorted([list(pair) for pair in client.grants._grants])


def fence():
    return sorted([list(row) for row in client._lifecycle_fence(key)])


def stored_fence():
    stamp = client.grants.reuse_stamp(key, session)
    if stamp is None:
        return None
    return sorted([list(row) for row in stamp[2]])


def reply_row(reply):
    if isinstance(reply, Grant):
        return {
            "kind": "grant",
            "credential_id": int(reply.credential_ref.credential_id),
            "grant_id": reply.grant_id,
        }
    assert isinstance(reply, BrokerError), type(reply)
    return {"kind": "error", "code": reply.code}


def resolve(affinity=None):
    if isinstance(affinity, dict):
        affinity = (affinity["account_id"], affinity["account_created_at"])
    reply = client.request_grant_sync(
        key,
        provider=key,
        session_id=session,
        model_id="stub-model",
        affinity=affinity,
    )
    row = reply_row(reply)
    replies.append(row)
    return reply, row


def durable_rows():
    return [
        {"id": row.id, "created_at": row.created_at, "updated_at": row.updated_at}
        for row in auth.list_credentials(key)
    ]


result = {}
try:
    if mode == "unknown":
        lifecycle.lifecycle_path(cfg["network"], borrower_root).unlink(missing_ok=True)
    initial_slots = cache_slots()
    initial_fence = fence()
    first = second = third = None
    first_row = second_row = third_row = None
    stored_after_first = None
    fence_after_first = None
    reuse_after_first = "not-read"

    first, first_row = resolve(cfg.get("affinity"))
    stored_after_first = stored_fence()
    fence_after_first = fence()
    if mode == "unreadable":
        lifecycle.lifecycle_path(cfg["network"], borrower_root).write_bytes(b"{not-json")
    if mode == "revoke":
        with placement_mod.mutate(
            cfg["network"], owner_root, self_device=cfg["owner_device"]
        ) as document:
            document.revoke(key, cfg["borrower_device"], by=cfg["owner_device"])
        observe(cfg["generation"] + 1, "withdrawn")
    if mode == "unknown":
        reuse_after_first = client.grants.reuse_stamp(key, session)

    second, second_row = resolve(cfg.get("affinity"))
    if mode == "policy":
        third, third_row = resolve(cfg.get("alt_affinity"))

    result = {
        "pid": os.getpid(),
        "process_started_ns": process_started_ns,
        "proc_start_ticks": (
            int(Path(f"/proc/{os.getpid()}/stat").read_text().split()[21])
            if Path(f"/proc/{os.getpid()}/stat").exists()
            else None
        ),
        "source": local_operator.__file__,
        "mode": mode,
        "initial_slots": initial_slots,
        "initial_fence": initial_fence,
        "final_slots": cache_slots(),
        "final_fence": fence(),
        "stored_after_first": stored_after_first,
        "fence_after_first": fence_after_first,
        "reuse_after_first": reuse_after_first,
        "replies": replies,
        "first_is_second": first is second,
        "first_grant_id": first_row.get("grant_id"),
        "second_grant_id": second_row.get("grant_id"),
        "third": third_row,
        "resolves": resolves,
        "dials": dials,
        "prompts": prompts,
        "policy_changed": policy_changed,
        "delayed_observed": delayed_observed,
        "durable_rows": durable_rows(),
        "counts": {
            "R": len(resolves),
            "D": len(dials),
            "P": len(prompts),
            "I": 0,
            "replies": len(replies),
            "refusal_replies": sum(row["kind"] == "error" for row in replies),
        },
    }
finally:
    client.close()
    broker.close()
    audit.close()
    auth.close()

print("CHILD_JSON=" + json.dumps(result, sort_keys=True))
'''


def _observe(root: Path, generation: int, state: str = "available") -> None:
    result = lifecycle.LifecycleStore(_NETWORK, root).observe(
        lifecycle.Observation(
            owner=OWNER_DEVICE,
            key=STUB_PROVIDER,
            account_scope_ref=_SCOPE,
            login_chain_revision=1,
            material_generation=generation,
            state=state,
        )
    )
    assert result.reason in (lifecycle.OBSERVED, lifecycle.OBSERVED_REPLAY), result


def _reset_observation(root: Path, generation: int) -> None:
    lifecycle.lifecycle_path(_NETWORK, root).unlink(missing_ok=True)
    _observe(root, generation)


def _audit_rows(root: Path) -> tuple[str, list[dict[str, Any]]]:
    path = audit_path(root)
    raw = path.read_text(encoding="utf-8") if path.exists() else ""
    return raw, [json.loads(line) for line in raw.splitlines() if line]


def _durable(borrowed: Any) -> dict[str, Any]:
    rows = borrowed.owner.auth.list_credentials(STUB_PROVIDER)
    fence = lifecycle.LifecycleStore(_NETWORK, borrowed.root).load()
    return {
        "rows": [
            {"id": row.id, "created_at": row.created_at, "updated_at": row.updated_at}
            for row in rows
        ],
        "high_water": [
            [list(identity), list(stamp)]
            for identity, stamp in sorted(fence.high_water.items())
        ],
        "policy": borrowed.owner.broker._selection_policy(),
    }


def _run_child(
    borrowed: Any, tmp_path: Path, mode: str, generation: int, **extra: Any
) -> dict[str, Any]:
    root = tmp_path / f"child-{mode}"
    home = root / "home"
    config = root / "config"
    work = root / "cwd"
    scratch = root / "tmp"
    for directory in (home, config, work, scratch):
        directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "worktree": str(Path(__file__).resolve().parents[3]),
        "owner_root": str(borrowed.owner.root),
        "borrower_root": str(borrowed.root),
        "network": _NETWORK,
        "owner_device": OWNER_DEVICE,
        "borrower_device": BORROWER_DEVICE,
        "key": STUB_PROVIDER,
        "session": _SESSION,
        "scope": _SCOPE,
        "mode": mode,
        "generation": generation,
        **extra,
    }
    payload_path = root / "input.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    env = {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(borrowed.owner.root),
        "TMPDIR": str(scratch),
        "PATH": os.environ["PATH"],
        "TERM": "xterm-256color",
        "PYTHONPATH": os.environ["PYTHONPATH"],
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # Preserve only an external A/B source selector when one is in use; all
    # CMUX/LOP/XPC and credential variables stay stripped.
    if "LO_BASE_OWNER_SOURCE" in os.environ:
        env["LO_BASE_OWNER_SOURCE"] = os.environ["LO_BASE_OWNER_SOURCE"]
    started = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD_SRC, str(payload_path)],
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # n=14 on this host: median 0.961 s, max 0.999 s.  Ten seconds is >10x
        # the observed max; seven worst-case children still reap within 70 s,
        # below the 120 s outer invocation bound.
        stdout, stderr = proc.communicate(timeout=10)
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        raise AssertionError(f"child {mode} failed: rc={proc.returncode} stderr={stderr[-2000:]}")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    assert proc.returncode == 0, f"child {mode}: rc={proc.returncode} stderr={stderr[-2000:]}"
    lines = [line for line in stdout.splitlines() if line.startswith("CHILD_JSON=")]
    assert len(lines) == 1, f"child {mode}: stdout={stdout[-2000:]} stderr={stderr[-2000:]}"
    result = json.loads(lines[0].removeprefix("CHILD_JSON="))
    result["wall_ms"] = round((time.monotonic() - started) * 1000, 3)
    result["stderr"] = stderr
    return result


def _phase(
    borrowed: Any, tmp_path: Path, mode: str, generation: int, **extra: Any
) -> dict[str, Any]:
    raw_before, audit_before = _audit_rows(borrowed.owner.root)
    durable_before = _durable(borrowed)
    before_seq = max((int(row.get("seq") or 0) for row in audit_before), default=0)
    result = _run_child(borrowed, tmp_path, mode, generation, **extra)
    raw_after, audit_after = _audit_rows(borrowed.owner.root)
    new_rows = [row for row in audit_after if int(row.get("seq") or 0) > before_seq]
    result["audit"] = [
        {
            "event": row.get("event"),
            "actor": row.get("actor"),
            "subject": row.get("subject"),
            "session_id": row.get("session_id", ""),
            "detail": row.get("detail", {}),
        }
        for row in new_rows
        if row.get("event") in {"credential.grant", "credential.grant_refused"}
    ]
    result["durable_before"] = durable_before
    result["durable_after"] = _durable(borrowed)
    result["counts"]["grant_audits"] = sum(
        row["event"] == "credential.grant" for row in result["audit"]
    )
    result["counts"]["refusal_audits"] = sum(
        row["event"] == "credential.grant_refused" for row in result["audit"]
    )
    result["audit_raw"] = raw_after
    result["audit_raw_before"] = raw_before
    print(
        "RESTART_PHASE "
        + json.dumps(
            {
                "mode": mode,
                "pid": result["pid"],
                "proc_start_ticks": result["proc_start_ticks"],
                **result["counts"],
                "wall_ms": result["wall_ms"],
                "initial_slots": result["initial_slots"],
                "final_slots": result["final_slots"],
                "initial_fence": result["initial_fence"],
                "final_fence": result["final_fence"],
                "resolves": result["resolves"],
                "dials": result["dials"],
                "durable_before": result["durable_before"],
                "durable_after": result["durable_after"],
                "audit": [
                    {
                        "event": row["event"],
                        "subject": row["subject"],
                        "session_id": row["session_id"],
                        "code": row["detail"].get("code"),
                        "credential_id": row["detail"].get("credential_id"),
                    }
                    for row in result["audit"]
                ],
            },
            sort_keys=True,
        )
    )
    return result


def _restart_matrix(borrowed: Any, idp: Any, tmp_path: Path) -> list[dict[str, Any]]:
    _observe(borrowed.root, 1)
    first_anchor = {
        "account_id": borrowed.row_a.id,
        "account_created_at": borrowed.row_a.created_at,
    }
    second_anchor = {
        "account_id": borrowed.row_b.id,
        "account_created_at": borrowed.row_b.created_at,
    }
    phases: list[dict[str, Any]] = []
    phases.append(_phase(borrowed, tmp_path, "before", 1, affinity=first_anchor))

    before_rows = _durable(borrowed)["rows"]
    borrowed.owner.auth.upsert_credential(
        STUB_PROVIDER,
        {
            "type": "oauth",
            "access": _ACCESS_CANARY,
            "expires": int(time.time() * 1000) + 3_600_000,
            "refresh": _REFRESH_CANARY,
            "email": "owner@example.test",
        },
    )
    after_rows = _durable(borrowed)["rows"]
    assert [row["id"] for row in after_rows] == [row["id"] for row in before_rows]
    assert borrowed.owner.auth.get_credential(borrowed.row_a.id).data["access"] == _ACCESS_CANARY
    print("RELOGIN " + json.dumps({"before": before_rows, "after": after_rows}))
    _observe(borrowed.root, 2)
    phases.append(_phase(borrowed, tmp_path, "after", 2, affinity=first_anchor))

    (borrowed.owner.root / "config.yml").write_text(
        "values:\n  retry:\n    accountSelectionPolicy: reset-soonest\n", encoding="utf-8"
    )
    phases.append(
        _phase(
            borrowed,
            tmp_path,
            "policy",
            2,
            affinity=first_anchor,
            alt_affinity=second_anchor,
        )
    )
    phases.append(_phase(borrowed, tmp_path, "delayed", 2, affinity=first_anchor))
    phases.append(_phase(borrowed, tmp_path, "unknown", 3, affinity=first_anchor))
    _observe(borrowed.root, 4)
    phases.append(_phase(borrowed, tmp_path, "unreadable", 4, affinity=first_anchor))
    _reset_observation(borrowed.root, 5)
    phases.append(_phase(borrowed, tmp_path, "revoke", 5, affinity=first_anchor))
    assert idp.posts == []
    return phases


def _assert_restart_counts(phases: list[dict[str, Any]]) -> None:
    by_mode = {phase["mode"]: phase for phase in phases}
    assert len(by_mode) == 7
    assert len({phase["pid"] for phase in phases}) == 7
    assert len({(phase["pid"], phase["process_started_ns"]) for phase in phases}) == 7
    ticks = [phase["proc_start_ticks"] for phase in phases if phase["proc_start_ticks"] is not None]
    assert len(set(ticks)) == len(ticks)
    for mode in ("before", "after"):
        phase = by_mode[mode]
        assert phase["counts"] == {
            "R": 1,
            "D": 1,
            "P": 0,
            "I": 0,
            "replies": 2,
            "refusal_replies": 0,
            "grant_audits": 1,
            "refusal_audits": 0,
        }
        assert phase["initial_slots"] == []
        assert phase["first_is_second"] is True
    policy = by_mode["policy"]
    assert policy["counts"] == {
        "R": 2,
        "D": 2,
        "P": 0,
        "I": 0,
        "replies": 3,
        "refusal_replies": 0,
        "grant_audits": 2,
        "refusal_audits": 0,
    }
    assert policy["first_is_second"] is True
    assert policy["policy_changed"] is True
    assert [row["policy"] for row in policy["resolves"]] == ["reset-soonest", "fair"]
    delayed = by_mode["delayed"]
    assert delayed["counts"]["R"] == delayed["counts"]["D"] == 2
    assert delayed["counts"]["replies"] == 2
    assert delayed["first_is_second"] is False
    assert delayed["delayed_observed"] is True
    assert delayed["stored_after_first"] != delayed["fence_after_first"]
    unknown = by_mode["unknown"]
    assert unknown["counts"]["R"] == unknown["counts"]["D"] == 2
    assert unknown["counts"]["replies"] == 2
    assert unknown["first_is_second"] is False
    assert unknown["reuse_after_first"] is None
    unreadable = by_mode["unreadable"]
    assert unreadable["counts"] == {
        "R": 2,
        "D": 2,
        "P": 0,
        "I": 0,
        "replies": 2,
        "refusal_replies": 1,
        "grant_audits": 2,
        "refusal_audits": 0,
    }
    assert unreadable["replies"][-1] == {"kind": "error", "code": "consent_unverifiable"}
    assert unreadable["final_slots"] == []
    revoke = by_mode["revoke"]
    assert revoke["counts"] == {
        "R": 1,
        "D": 2,
        "P": 0,
        "I": 0,
        "replies": 2,
        "refusal_replies": 1,
        "grant_audits": 1,
        "refusal_audits": 1,
    }
    assert revoke["replies"][-1] == {"kind": "error", "code": "not_a_holder"}
    assert revoke["final_slots"] == []
    totals = {
        key: sum(phase["counts"][key] for phase in phases)
        for key in (
            "R",
            "D",
            "P",
            "I",
            "replies",
            "refusal_replies",
            "grant_audits",
            "refusal_audits",
        )
    }
    assert totals == {
        "R": 11,
        "D": 12,
        "P": 0,
        "I": 0,
        "replies": 15,
        "refusal_replies": 2,
        "grant_audits": 11,
        "refusal_audits": 1,
    }
    print("RESTART_SUMMARY " + json.dumps({"totals": totals, "pids": [p["pid"] for p in phases]}))


def test_real_subprocess_restart_count_characterization(
    borrowed: Any, idp: Any, tmp_path: Path
) -> None:
    phases = _restart_matrix(borrowed, idp, tmp_path)
    _assert_restart_counts(phases)
    for phase in phases:
        raw = phase["audit_raw"]
        for canary in (_ACCESS_CANARY, _REFRESH_CANARY, "bearer-a", "bearer-b"):
            assert canary not in raw


def test_real_subprocess_restart_audit_attribution(
    borrowed: Any, idp: Any, tmp_path: Path
) -> None:
    phases = _restart_matrix(borrowed, idp, tmp_path)
    _assert_restart_counts(phases)
    rows = [row for phase in phases for row in phase["audit"]]
    assert rows
    for row in rows:
        assert row["actor"] == OWNER_DEVICE
        assert row["subject"] == BORROWER_DEVICE
        assert row["session_id"] == _SESSION
        assert row["detail"]["act"] == OWNER_DEVICE
        assert row["detail"]["sub"] == BORROWER_DEVICE
        assert "session_id" not in row["detail"]
