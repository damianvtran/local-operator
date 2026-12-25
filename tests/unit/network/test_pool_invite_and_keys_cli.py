"""CLI & control-plane tests for ``lop network invite --pool`` and ``attestation-key``.

Pins the operator-facing activation surface for ENG-4225 Slice 3:

* ``lop network invite --pool`` mints an A8.1 pool grant (``member_kind="pool"``)
  through the versioned local control op ``net_invite_pool`` so an older or
  unresponsive registered relay fails closed and creates nothing;
* ``--pool --role admin`` is refused before reaching any relay or credential
  adoption;
* ``lop network attestation-key add|ls|rm`` pins, lists, and removes control-plane
  Ed25519 keys on ``NetworkRecord.attestation_keys`` (both direct ``<key_id>
  <public_key>`` and ``--from-file`` discovery JSON / HTTP response envelope),
  enforcing strict validation, conflict protection (``--replace``), duplicate-key
  aliasing refusal, bounded file reads, audit durability, and relay single-writer
  semantics.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from local_operator.network import audit as audit_mod
from local_operator.network import cli as net_cli
from local_operator.network import invite as invite_mod
from local_operator.network import relay, store, types
from tests.unit.network.test_invite_no_credential_offers import (
    _init_network,
    _outbox_tokens,
    _payload_of,
    _route_control_to,
)
from tests.unit.network.test_relay_e2e import devices  # noqa: F401 — pytest fixture

_KEY_1 = (
    base64.urlsafe_b64encode(
        Ed25519PrivateKey.from_private_bytes(bytes.fromhex("5c" * 32))
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )
    .decode("ascii")
    .rstrip("=")
)

_KEY_2 = (
    base64.urlsafe_b64encode(
        Ed25519PrivateKey.from_private_bytes(bytes.fromhex("7d" * 32))
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )
    .decode("ascii")
    .rstrip("=")
)


def _build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command")
    net_cli.add_parser(sub)
    return root


def _invite_args(
    network: str,
    *,
    role: str = "drive",
    pool: bool = True,
    no_offers: bool = False,
    json_mode: bool = True,
) -> argparse.Namespace:
    return argparse.Namespace(
        network=network,
        role=role,
        expires=600.0,
        hosts="",
        device="",
        no_credential_offers=no_offers,
        pool=pool,
        print_token=False,
        json=json_mode,
    )


def _as_older_relay_without_pool_ops(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = server._control_handlers  # noqa: SLF001

    def _old_table() -> dict[str, Any]:
        table = dict(current())
        table.pop("net_invite_pool", None)
        table.pop("net_attestation_key_add", None)
        table.pop("net_attestation_key_rm", None)
        return table

    monkeypatch.setattr(server, "_control_handlers", _old_table)


def _silent_registered_relay(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    ops: list[str] = []

    def _request(_record: Any, op: str, *, timeout: float = 5.0, **_fields: Any) -> Any:
        ops.append(op)
        return None

    monkeypatch.setattr(store, "find_own_relay", lambda *a, **k: object())
    monkeypatch.setattr(relay, "control_request", _request)
    return ops


def _no_running_relay(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(store, "find_own_relay", lambda *a, **k: None)
    monkeypatch.setattr(net_cli, "_audit", lambda *a, **k: None)


# ---------------------------------------------------------------------------
# Parser & local-op boundary invariants
# ---------------------------------------------------------------------------


def test_parser_registers_pool_invite_and_attestation_key_subcommands() -> None:
    parser = _build_parser()
    assert "attestation-key" in net_cli._ACTIONS  # noqa: SLF001

    parsed_invite = parser.parse_args(["network", "invite", "--pool", "--role", "read"])
    assert parsed_invite.pool is True
    assert parsed_invite.role == "read"

    parsed_default = parser.parse_args(["network", "invite"])
    assert parsed_default.pool is False

    parsed_add = parser.parse_args(
        ["network", "attestation-key", "add", "mynet", "k1", _KEY_1, "--replace", "--json"]
    )
    assert parsed_add.attestation_key_command == "add"
    assert parsed_add.network == "mynet"
    assert parsed_add.key_id == "k1"
    assert parsed_add.public_key == _KEY_1
    assert parsed_add.replace is True
    assert parsed_add.json is True

    parsed_file = parser.parse_args(
        ["network", "attestation-key", "add", "mynet", "--from-file", "/tmp/keys.json"]
    )
    assert parsed_file.from_file == "/tmp/keys.json"
    assert parsed_file.key_id == ""

    parsed_ls = parser.parse_args(["network", "attestation-key", "ls", "mynet", "--json"])
    assert parsed_ls.attestation_key_command == "ls" and parsed_ls.network == "mynet"

    parsed_rm = parser.parse_args(["network", "attestation-key", "rm", "mynet", "k1"])
    assert parsed_rm.attestation_key_command == "rm" and parsed_rm.key_id == "k1"


def test_new_control_ops_are_local_ops_only_and_audit_event_is_durable() -> None:
    for op in ("net_invite_pool", "net_attestation_key_add", "net_attestation_key_rm"):
        assert op in types.LOCAL_OPS
        assert op not in types.OP_CAPABILITY
    assert "attestation_keys_changed" in audit_mod.EVENT_KINDS
    assert "attestation_keys_changed" in audit_mod.DURABLE_EVENTS
    assert "attestation_keys_changed" in audit_mod.DETAIL_KEYS
    assert "member_kind" in audit_mod.DETAIL_KEYS["invite_minted"]


def test_bare_attestation_key_command_prints_usage_and_exits_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = argparse.Namespace(network_command="attestation-key", attestation_key_command=None)
    assert net_cli.main(args) == 2
    assert "lop network attestation-key <ls|add|rm>" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# ``lop network invite --pool``
# ---------------------------------------------------------------------------


def test_invite_pool_refuses_admin_role_before_touching_relay_or_adoption(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    ops = _route_control_to(server_a, monkeypatch)
    adopted: list[str] = []
    from local_operator.mcp import credential_sources

    monkeypatch.setattr(
        credential_sources, "adopt_literal_credentials", lambda c: adopted.append(str(c)) or {}
    )
    rc = net_cli._cmd_invite(  # noqa: SLF001
        _invite_args(record.network_id, role="admin", pool=True)
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "--pool" in err and "admin" in err
    assert ops == []
    assert adopted == []
    assert store.load(record.network_id, server_a.root).invites == []


def test_invite_pool_against_older_relay_fails_closed_and_mints_nothing(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    _as_older_relay_without_pool_ops(server_a, monkeypatch)
    ops = _route_control_to(server_a, monkeypatch)

    rc = net_cli._cmd_invite(  # noqa: SLF001
        _invite_args(record.network_id, role="drive", pool=True)
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "--pool" in err
    assert ops == ["net_invite_pool"]
    assert store.load(record.network_id, server_a.root).invites == []
    assert _outbox_tokens(server_a.root) == []


def test_invite_pool_against_silent_registered_relay_fails_closed(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    ops = _silent_registered_relay(monkeypatch)

    rc = net_cli._cmd_invite(  # noqa: SLF001
        _invite_args(record.network_id, role="drive", pool=True)
    )
    assert rc == 2
    assert "lop network status" in capsys.readouterr().err
    assert ops == ["net_invite_pool"]
    assert store.load(record.network_id, server_a.root).invites == []


@pytest.mark.parametrize("role", ["read", "drive"])
@pytest.mark.parametrize("no_offers", [False, True])
def test_invite_pool_via_running_relay_mints_pool_grant_and_warns_when_unpinned(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    role: str,
    no_offers: bool,
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    ops = _route_control_to(server_a, monkeypatch)

    assert (
        net_cli._cmd_invite(  # noqa: SLF001
            _invite_args(
                record.network_id, role=role, pool=True, no_offers=no_offers, json_mode=True
            )
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert ops == ["net_invite_pool"]
    assert payload["member_kind"] == "pool"
    assert payload["role"] == role
    assert payload["attestation_keys_pinned"] == 0
    expected_offers = types.CREDENTIAL_OFFERS_NONE if no_offers else ""
    assert payload["credential_offers"] == expected_offers

    saved = store.load(record.network_id, server_a.root).invite(payload["invite_id"])
    assert saved is not None and saved.member_kind == "pool"
    assert saved.credential_offers == expected_offers
    token = Path(payload["path"]).read_text(encoding="utf-8").strip()
    assert _payload_of(token)[invite_mod.MEMBER_KIND_KEY] == "pool"

    # Human output warns when 0 keys are pinned and prints the --automated --attestation hint.
    assert (
        net_cli._cmd_invite(  # noqa: SLF001
            _invite_args(
                record.network_id, role=role, pool=True, no_offers=no_offers, json_mode=False
            )
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "--automated --attestation" in out
    assert "lop network attestation-key add" in out


def test_invite_pool_offline_mints_locally_without_warning_when_key_pinned(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    with store.mutate(record.network_id, server_a.root) as rec:
        rec.attestation_keys["radient-prod-1"] = _KEY_1
        store.save(rec, server_a.root)
    _no_running_relay(server_a.root, monkeypatch)

    assert (
        net_cli._cmd_invite(  # noqa: SLF001
            _invite_args(record.network_id, role="drive", pool=True, json_mode=False)
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "--automated --attestation" in out
    assert "lop network attestation-key add" not in out
    saved = store.load(record.network_id, server_a.root).invites[-1]
    assert saved.member_kind == "pool"


def test_net_invite_pool_op_refuses_admin_and_bogus_offer_policy(
    devices: Any,  # noqa: F811
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)

    bad_role = server_a.control_dispatch(
        "net_invite_pool",
        {
            "op": "net_invite_pool",
            "req": 1,
            "network": record.network_id,
            "role": "admin",
        },
    )
    assert bad_role["op"] == "error" and bad_role["code"] == "bad_role"

    bad_policy = server_a.control_dispatch(
        "net_invite_pool",
        {
            "op": "net_invite_pool",
            "req": 2,
            "network": record.network_id,
            "role": "drive",
            "credential_offers": "bogus",
        },
    )
    assert bad_policy["op"] == "error" and bad_policy["code"] == "bad_offer_policy"

    non_str_policy = server_a.control_dispatch(
        "net_invite_pool",
        {
            "op": "net_invite_pool",
            "req": 3,
            "network": record.network_id,
            "role": "drive",
            "credential_offers": False,
        },
    )
    assert non_str_policy["op"] == "error" and non_str_policy["code"] == "bad_offer_policy"

    # Omitted role defaults consistently to "read" across validation and minting.
    default_role = server_a.control_dispatch(
        "net_invite_pool",
        {"op": "net_invite_pool", "req": 4, "network": record.network_id},
    )
    assert default_role["op"] == "ack"
    assert default_role["detail"]["role"] == "read"
    assert default_role["detail"]["member_kind"] == "pool"
    assert len(store.load(record.network_id, server_a.root).invites) == 1


# ---------------------------------------------------------------------------
# ``lop network attestation-key add|ls|rm``
# ---------------------------------------------------------------------------


def test_attestation_key_add_ls_rm_lifecycle_via_running_relay(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    ops = _route_control_to(server_a, monkeypatch)

    # Direct add
    add_args = argparse.Namespace(
        network=record.network_id,
        key_id="radient-2026-a",
        public_key=_KEY_1,
        from_file="",
        replace=False,
        json=True,
    )
    assert net_cli._cmd_attestation_key_add(add_args) == 0  # noqa: SLF001
    added = json.loads(capsys.readouterr().out)
    assert ops == ["net_attestation_key_add"]
    assert added["added"] == ["radient-2026-a"]
    assert added["count"] == 1
    assert store.load(record.network_id, server_a.root).attestation_keys == {
        "radient-2026-a": _KEY_1
    }

    # Idempotent re-add
    assert net_cli._cmd_attestation_key_add(add_args) == 0  # noqa: SLF001
    again = json.loads(capsys.readouterr().out)
    assert (
        again["added"] == [] and again["updated"] == [] and again["unchanged"] == ["radient-2026-a"]
    )

    # Overwrite with different key refused unless --replace
    conflict_args = argparse.Namespace(
        network=record.network_id,
        key_id="radient-2026-a",
        public_key=_KEY_2,
        from_file="",
        replace=False,
        json=True,
    )
    with pytest.raises(types.MeshRefusal) as exc_info:
        net_cli._cmd_attestation_key_add(conflict_args)  # noqa: SLF001
    assert exc_info.value.code == "attestation_key_exists"

    # Overwrite succeeds with --replace
    conflict_args.replace = True
    assert net_cli._cmd_attestation_key_add(conflict_args) == 0  # noqa: SLF001
    replaced = json.loads(capsys.readouterr().out)
    assert replaced["updated"] == ["radient-2026-a"]
    assert store.load(record.network_id, server_a.root).attestation_keys["radient-2026-a"] == _KEY_2

    # Two distinct key IDs naming the same key bytes are refused
    alias_args = argparse.Namespace(
        network=record.network_id,
        key_id="radient-2026-alias",
        public_key=_KEY_2,
        from_file="",
        replace=False,
        json=True,
    )
    with pytest.raises(types.MeshRefusal) as dup_exc:
        net_cli._cmd_attestation_key_add(alias_args)  # noqa: SLF001
    assert dup_exc.value.code == "remote_compute_attestation_duplicate_key_id"

    # List pinned keys
    monkeypatch.setattr(net_cli, "_resolve", lambda target: store.load(target, server_a.root))
    ls_args = argparse.Namespace(network=record.network_id, json=True)
    assert net_cli._cmd_attestation_key_ls(ls_args) == 0  # noqa: SLF001
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 1
    assert listed["keys"] == [{"key_id": "radient-2026-a", "public_key": _KEY_2}]

    # Remove key
    rm_args = argparse.Namespace(network=record.network_id, key_id="radient-2026-a", json=True)
    assert net_cli._cmd_attestation_key_rm(rm_args) == 0  # noqa: SLF001
    removed = json.loads(capsys.readouterr().out)
    assert removed["removed"] == "radient-2026-a" and removed["count"] == 0
    assert store.load(record.network_id, server_a.root).attestation_keys == {}

    # Removing absent key refuses cleanly
    with pytest.raises(types.MeshRefusal) as missing_exc:
        net_cli._cmd_attestation_key_rm(rm_args)  # noqa: SLF001
    assert missing_exc.value.code == "attestation_key_not_found"

    # Audit log recorded add, replace, and rm (not the idempotent re-add) with zero key material.
    events = [
        row
        for row in server_a.audit.tail(50, network_id=record.network_id)
        if row.get("event") == "attestation_keys_changed"
    ]
    assert len(events) == 3
    assert events[0]["detail"] == {
        "added": ["radient-2026-a"],
        "updated": [],
        "removed": [],
        "count": 1,
    }
    assert events[1]["detail"] == {
        "added": [],
        "updated": ["radient-2026-a"],
        "removed": [],
        "count": 1,
    }
    assert events[2]["detail"] == {
        "added": [],
        "updated": [],
        "removed": ["radient-2026-a"],
        "count": 0,
    }
    raw_audit = json.dumps(events)
    assert _KEY_1 not in raw_audit and _KEY_2 not in raw_audit

    # Non-boolean replace is refused strictly on the control socket.
    for bad_replace in ("false", "0", 1):
        reply = server_a.control_dispatch(
            "net_attestation_key_add",
            {
                "op": "net_attestation_key_add",
                "req": 99,
                "network": record.network_id,
                "keys": {"k-bad": _KEY_1},
                "replace": bad_replace,
            },
        )
        assert reply["op"] == "error" and reply["code"] == "bad_replace_flag"


@pytest.mark.parametrize("wrap_envelope", [False, True])
def test_attestation_key_add_from_file_accepts_discovery_result_and_envelope(
    devices: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    wrap_envelope: bool,
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    _route_control_to(server_a, monkeypatch)

    result_obj = {
        "keys": [
            {
                "key_id": "radient-cur",
                "alg": "Ed25519",
                "public_key": _KEY_1,
                "status": "current",
            },
            {
                "key_id": "radient-prev",
                "alg": "Ed25519",
                "public_key": _KEY_2,
                "status": "previous",
            },
        ]
    }
    doc = {"msg": "ok", "result": result_obj} if wrap_envelope else result_obj
    keys_file = tmp_path / "attestation-keys.json"
    keys_file.write_text(json.dumps(doc), encoding="utf-8")

    args = argparse.Namespace(
        network=record.network_id,
        key_id="",
        public_key="",
        from_file=str(keys_file),
        replace=False,
        json=True,
    )
    assert net_cli._cmd_attestation_key_add(args) == 0  # noqa: SLF001
    payload = json.loads(capsys.readouterr().out)
    assert payload["added"] == ["radient-cur", "radient-prev"]
    assert payload["count"] == 2
    assert store.load(record.network_id, server_a.root).attestation_keys == {
        "radient-cur": _KEY_1,
        "radient-prev": _KEY_2,
    }


def test_attestation_key_add_from_file_rejects_oversized_and_bad_usage(
    devices: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    _route_control_to(server_a, monkeypatch)

    big = tmp_path / "huge.json"
    big.write_bytes(b"{" + b" " * 70_000 + b"}")
    args = argparse.Namespace(
        network=record.network_id,
        key_id="",
        public_key="",
        from_file=str(big),
        replace=False,
        json=True,
    )
    with pytest.raises(types.MeshRefusal) as exc_info:
        net_cli._cmd_attestation_key_add(args)  # noqa: SLF001
    assert exc_info.value.code == "attestation_key_file_too_large"

    # Both positional and --from-file -> usage error exit 2
    both = argparse.Namespace(
        network=record.network_id,
        key_id="k1",
        public_key=_KEY_1,
        from_file=str(big),
        replace=False,
        json=True,
    )
    assert net_cli._cmd_attestation_key_add(both) == 2  # noqa: SLF001
    assert "--from-file" in capsys.readouterr().err

    # Unreadable path, invalid UTF-8, invalid JSON, and deeply nested JSON fail closed.
    missing_path = tmp_path / "does-not-exist.json"
    with pytest.raises(types.MeshRefusal) as unreadable_exc:
        net_cli._read_attestation_keys_file(str(missing_path))  # noqa: SLF001
    assert unreadable_exc.value.code == "attestation_key_file_unreadable"

    bad_utf8 = tmp_path / "bad-utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(types.MeshRefusal) as utf8_exc:
        net_cli._read_attestation_keys_file(str(bad_utf8))  # noqa: SLF001
    assert utf8_exc.value.code == "remote_compute_attestation_malformed_key_set"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(types.MeshRefusal) as json_exc:
        net_cli._read_attestation_keys_file(str(bad_json))  # noqa: SLF001
    assert json_exc.value.code == "remote_compute_attestation_malformed_key_set"

    deep_json = tmp_path / "deep.json"
    deep_json.write_text("[" * 2500 + "]" * 2500, encoding="utf-8")
    with pytest.raises(types.MeshRefusal) as deep_exc:
        net_cli._read_attestation_keys_file(str(deep_json))  # noqa: SLF001
    assert deep_exc.value.code == "remote_compute_attestation_malformed_key_set"


def test_apply_attestation_keys_fails_closed_when_existing_record_is_corrupt(
    devices: Any,  # noqa: F811
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    record.attestation_keys = {"corrupt-existing": "not-valid-base64"}
    before = dict(record.attestation_keys)
    with pytest.raises(types.MeshRefusal) as exc_info:
        relay.apply_attestation_keys(record, {"good-new": _KEY_1})
    assert exc_info.value.code == "remote_compute_attestation_malformed_key_set"
    assert record.attestation_keys == before


def test_attestation_key_mutations_fail_closed_against_older_or_silent_relay(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    _as_older_relay_without_pool_ops(server_a, monkeypatch)
    ops = _route_control_to(server_a, monkeypatch)

    add_args = argparse.Namespace(
        network=record.network_id,
        key_id="k1",
        public_key=_KEY_1,
        from_file="",
        replace=False,
        json=True,
    )
    assert net_cli._cmd_attestation_key_add(add_args) == 2  # noqa: SLF001
    assert ops == ["net_attestation_key_add"]
    assert store.load(record.network_id, server_a.root).attestation_keys == {}

    rm_args = argparse.Namespace(network=record.network_id, key_id="k1", json=True)
    assert net_cli._cmd_attestation_key_rm(rm_args) == 2  # noqa: SLF001
    assert ops == ["net_attestation_key_add", "net_attestation_key_rm"]

    ops_silent = _silent_registered_relay(monkeypatch)
    assert net_cli._cmd_attestation_key_add(add_args) == 2  # noqa: SLF001
    assert "lop network status" in capsys.readouterr().err
    assert net_cli._cmd_attestation_key_rm(rm_args) == 2  # noqa: SLF001
    assert "lop network status" in capsys.readouterr().err
    assert ops_silent == ["net_attestation_key_add", "net_attestation_key_rm"]


def test_attestation_key_offline_fallback_add_and_rm(
    devices: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_a, _server_b, _host, _port = devices
    record = _init_network(server_a)
    _no_running_relay(server_a.root, monkeypatch)

    add_args = argparse.Namespace(
        network=record.network_id,
        key_id="k-offline",
        public_key=_KEY_1,
        from_file="",
        replace=False,
        json=True,
    )
    assert net_cli._cmd_attestation_key_add(add_args) == 0  # noqa: SLF001
    payload = json.loads(capsys.readouterr().out)
    assert payload["added"] == ["k-offline"]
    assert "not running" in payload["relay"]
    assert store.load(record.network_id, server_a.root).attestation_keys == {"k-offline": _KEY_1}

    rm_args = argparse.Namespace(network=record.network_id, key_id="k-offline", json=True)
    assert net_cli._cmd_attestation_key_rm(rm_args) == 0  # noqa: SLF001
    assert store.load(record.network_id, server_a.root).attestation_keys == {}


def test_cli_network_pool_i18n_renders_every_key_in_all_supported_locales() -> None:
    from local_operator.i18n import messages as i18n_messages
    from local_operator.i18n.keys import cli_network_pool as keys_mod

    languages_doc = json.loads(
        (Path(__file__).resolve().parents[3] / "i18n" / "languages.json").read_text(
            encoding="utf-8"
        )
    )
    locales = [entry["code"] for entry in languages_doc["languages"]]
    sample_calls = [
        keys_mod.attestation_key_add_usage(),
        keys_mod.attestation_key_added(
            network="mynet", added="2", updated="0", unchanged="1", count="3"
        ),
        keys_mod.attestation_key_file_not_json(path="/tmp/keys.json"),
        keys_mod.attestation_key_file_too_large(path="/tmp/keys.json", limit="65536"),
        keys_mod.attestation_key_file_unreadable(path="/tmp/keys.json", error="FileNotFoundError"),
        keys_mod.attestation_key_ls_empty(network="mynet"),
        keys_mod.attestation_key_ls_header(network="mynet", network_id="n_abc", count=1),
        keys_mod.attestation_key_ls_header(network="mynet", network_id="n_abc", count=2),
        keys_mod.attestation_key_ls_header(network="mynet", network_id="n_abc", count=5),
        keys_mod.attestation_key_relay_no_answer(),
        keys_mod.attestation_key_relay_predates(),
        keys_mod.attestation_key_removed(key_id="radient-1", network="mynet", count="0"),
        keys_mod.attestation_key_subcommand_usage(),
        keys_mod.cmd_attestation_key_add_help(),
        keys_mod.cmd_attestation_key_help(),
        keys_mod.cmd_attestation_key_ls_help(),
        keys_mod.cmd_attestation_key_rm_help(),
        keys_mod.flag_attestation_key_from_file(),
        keys_mod.flag_attestation_key_replace(),
        keys_mod.flag_invite_pool(),
        keys_mod.invite_pool_join_hint(),
        keys_mod.invite_pool_no_keys_warning(),
        keys_mod.invite_pool_relay_no_answer(),
        keys_mod.invite_pool_relay_predates(),
        keys_mod.invite_pool_relay_unconfirmed(invite_id="inv_123"),
        keys_mod.invite_pool_role_refused(role="admin"),
        keys_mod.invite_pool_summary(invite_id="inv_123", role="drive", seconds="600"),
        keys_mod.invite_pool_summary_no_offers(invite_id="inv_123", role="read", seconds="300"),
    ]
    for locale in locales:
        for msg in sample_calls:
            rendered = i18n_messages.render(msg.code, msg.params, locale=locale)
            assert (
                rendered and "{" not in rendered and "}" not in rendered
            ), f"unexpanded placeholder in {locale} for {msg.code}: {rendered!r}"
