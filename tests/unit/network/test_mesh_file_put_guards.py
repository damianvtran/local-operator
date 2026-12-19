"""S2 of mesh file transfer: the receiver's guards, caps, sweep and registry rows.

``test_mesh_file_put.py`` pins the acceptance list through the CLI. These cells drive the
RECEIVER with raw frames over the real link (a hostile sender that skips its own CLI), and
pin the three caps (unfinished pushes per peer, staged bytes, idle transfers), the
start-up sweep, the pad's commit-time re-check, the sender's CLI courtesies and the
registry rows (``NET_OPS``/``LOCAL_OPS``/``OP_CAPABILITY``/``SLICE_*``/capability string).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import scratchpad
from local_operator.network import cli as net_cli
from local_operator.network import files, relay
from local_operator.network import types as mesh_types
from local_operator.network import wire
from tests.unit.network.test_mesh_file_put import (  # noqa: F401 — fixtures + helpers by import
    PEER,
    SESSION,
    Devices,
    _outgoing,
    _owned_session,
    _pad,
    _push,
    _received,
    _src,
    _staged,
    _store_blobs,
    devices,
    pair,
)
from tests.unit.network.test_relay_e2e import _pair_settled


@pytest.fixture()
def mesh(pair: Devices, monkeypatch: pytest.MonkeyPatch) -> Devices:  # noqa: F811
    """A owns SESSION; B is a DRIVE-role member of A's network (``prompt``)."""
    _pair_settled(pair, monkeypatch, role="drive")
    _owned_session(pair[0])
    return pair


def _sha(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _frame(server_b: Any, **fields: Any) -> dict[str, Any]:
    return {
        "op": "net_file_put",
        "req": server_b._next_relay_req(),  # noqa: SLF001
        "locality": "remote",
        "session_id": SESSION,
        **fields,
    }


def _ask(mesh: Devices, **fields: Any) -> dict[str, Any]:
    """One raw ``net_file_put`` frame from B to A, the reply as the wire carries it."""
    server_a, server_b, _host, _port = mesh
    link = server_b._ensure_link(server_a.identity.device_id)  # noqa: SLF001
    assert link is not None
    reply = link.request(_frame(server_b, **fields), timeout=30)
    assert reply is not None
    return reply


def _begin(mesh: Devices, payload: bytes, name: str = "a.txt", **extra: Any) -> dict[str, Any]:
    return _ask(
        mesh,
        phase="begin",
        name=name,
        bytes=len(payload),
        sha256=_sha(payload),
        mime="text/plain",
        **extra,
    )


def _chunk(mesh: Devices, transfer: str, offset: int, data: bytes, **extra: Any) -> dict[str, Any]:
    return _ask(
        mesh,
        phase="chunk",
        transfer_id=transfer,
        offset=offset,
        data=base64.b64encode(data).decode("ascii"),
        chunk_digest=_sha(data),
        **extra,
    )


def _detail(reply: dict[str, Any]) -> dict[str, Any]:
    assert reply.get("op") == "ack", reply
    detail = reply["detail"]
    assert isinstance(detail, dict)
    return detail


def test_the_chunk_phase_refuses_what_a_hostile_sender_can_send(mesh: Devices) -> None:
    server_a, _server_b, _host, _port = mesh
    payload = b"0123456789" * 1000
    began = _detail(_begin(mesh, payload))
    transfer = began["transfer_id"]
    assert began["have_bytes"] == 0
    # An offset that is not where the file is staged to (a skipped or replayed chunk).
    assert _chunk(mesh, transfer, 5, payload[:100]).get("code") == "bad_offset"
    # Past the size announced at begin.
    assert _chunk(mesh, transfer, 0, payload + b"x").get("code") == "too_much"
    # Not base64, and a chunk that is not its own digest.
    assert (
        _ask(mesh, phase="chunk", transfer_id=transfer, offset=0, data="@@@", chunk_digest="x").get(
            "code"
        )
        == "bad_request"
    )
    # An id nobody opened, and a malformed one.
    assert _chunk(mesh, "0" * 32, 0, b"x").get("code") == "unknown_transfer"
    assert _chunk(mesh, "../../etc", 0, b"x").get("code") == "unknown_transfer"
    # Commit before every byte arrived stages nothing visible and keeps the transfer.
    assert _detail(_chunk(mesh, transfer, 0, payload[:4000]))["have_bytes"] == 4000
    assert _ask(mesh, phase="commit", transfer_id=transfer).get("code") == "incomplete"
    assert not _received(server_a).exists() and _store_blobs(server_a) == []
    # ... and the rest completes it, once: a second commit has nothing to commit.
    assert _detail(_chunk(mesh, transfer, 4000, payload[4000:]))["have_bytes"] == len(payload)
    done = _detail(_ask(mesh, phase="commit", transfer_id=transfer))
    assert done["name"] == "a.txt" and done["sha256"] == _sha(payload)
    assert (_received(server_a) / "a.txt").read_bytes() == payload
    assert _ask(mesh, phase="commit", transfer_id=transfer).get("code") == "unknown_transfer"
    assert _staged(server_a) == []


def test_a_chunk_that_fails_its_digest_ends_the_transfer_and_removes_the_part(
    mesh: Devices,
) -> None:
    server_a, _server_b, _host, _port = mesh
    payload = os.urandom(5000)
    transfer = _detail(_begin(mesh, payload))["transfer_id"]
    assert _detail(_chunk(mesh, transfer, 0, payload[:1000]))["have_bytes"] == 1000
    bad = _ask(
        mesh,
        phase="chunk",
        transfer_id=transfer,
        offset=1000,
        data=base64.b64encode(payload[1000:2000]).decode("ascii"),
        chunk_digest=_sha(b"something else"),
    )
    assert bad.get("code") == "chunk_corrupt", bad
    assert _staged(server_a) == [], "a damaged transfer left its part behind"
    assert _chunk(mesh, transfer, 1000, payload[1000:2000]).get("code") == "unknown_transfer"


def test_a_frame_without_a_session_or_with_a_nested_one_is_refused(mesh: Devices) -> None:
    server_a, server_b, _host, _port = mesh
    link = server_b._ensure_link(server_a.identity.device_id)  # noqa: SLF001
    assert link is not None
    payload = b"hello"
    fields = {"phase": "begin", "name": "a.txt", "bytes": 5, "sha256": _sha(payload)}
    reply = link.request(
        _frame(server_b, **{**fields, "frame": {"session_id": SESSION}}), timeout=30
    )
    assert reply is not None and reply.get("code") == "bad_request", reply
    # A session this device does not own is refused by the chokepoint, before the handler.
    reply = link.request(_frame(server_b, **{**fields, "session_id": "0123456789ab"}), timeout=30)
    assert reply is not None and reply.get("op") == "error", reply
    assert "does not live on this device" in str(reply.get("message")), reply
    assert _staged(server_a) == [] and not _received(server_a).exists()


def test_at_most_two_unfinished_pushes_per_peer_and_a_third_stages_nothing(
    mesh: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, _server_b, _host, _port = mesh
    first, second, third = (os.urandom(300) for _ in range(3))
    _detail(_begin(mesh, first, "one.txt"))
    _detail(_begin(mesh, second, "two.txt"))
    refused = _begin(mesh, third, "three.txt")
    assert refused.get("code") == "too_many_transfers", refused
    assert sorted(_staged(server_a)) == sorted(
        f"{hashlib.sha256(p).hexdigest()}.put.part" for p in (first, second)
    ), "the refused third begin created a part"
    # A transfer that stopped asking for TRANSFER_IDLE_S stops counting against the cap.
    from local_operator.network import file_put

    monkeypatch.setattr(file_put, "TRANSFER_IDLE_S", 0.0)
    time.sleep(0.01)
    assert _detail(_begin(mesh, third, "three.txt"))["have_bytes"] == 0


def test_the_same_peer_beginning_the_same_bytes_again_resumes_instead_of_counting_twice(
    mesh: Devices,
) -> None:
    server_a, _server_b, _host, _port = mesh
    payload = os.urandom(3000)
    first = _detail(_begin(mesh, payload, "a.txt"))
    assert first["have_bytes"] == 0
    _detail(_chunk(mesh, first["transfer_id"], 0, payload[:1000]))
    # Beginning again is a resume, not a second open push: the old record is superseded
    # (so these never reach the cap of two) and the part, with its digest, is what comes back.
    for name in ("b.txt", "c.txt"):
        assert _detail(_begin(mesh, payload, name))["have_bytes"] == 1000
    # The part was kept across the begins; the last begin sees it (and its digest).
    again = _detail(_begin(mesh, payload, "d.txt"))
    assert again["have_bytes"] == 1000 and again["have_sha256"] == _sha(payload[:1000])
    assert _begin(mesh, payload, "e.txt", restart=True).get("op") == "ack"
    assert _detail(_begin(mesh, payload, "f.txt"))["have_bytes"] == 0, "restart did not truncate"
    assert len(_staged(server_a)) == 1


def test_the_staging_budget_is_enforced_at_begin_and_a_refusal_stages_nothing(
    mesh: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import file_put

    server_a, _server_b, _host, _port = mesh
    monkeypatch.setattr(file_put, "STAGING_MAX_BYTES", 5000)
    first, second = os.urandom(3000), os.urandom(3000)
    _detail(_begin(mesh, first, "one.txt"))
    refused = _begin(mesh, second, "two.txt")
    assert refused.get("code") == "staging_full", refused
    assert _staged(server_a) == [f"{hashlib.sha256(first).hexdigest()}.put.part"]


def test_the_pad_policy_is_checked_again_at_commit_not_only_at_begin(
    mesh: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, _server_b, _host, _port = mesh
    payload = os.urandom(4000)
    began = _detail(_begin(mesh, payload))
    _detail(_chunk(mesh, began["transfer_id"], 0, payload))
    # Between begin and commit another writer fills the pad: begin's answer is stale.
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 1000)
    refused = _ask(mesh, phase="commit", transfer_id=began["transfer_id"])
    assert refused.get("code") == "pad_refused", refused
    assert not _received(server_a).exists() or list(_received(server_a).iterdir()) == []
    assert _store_blobs(server_a) == [], "the store was filed before the pad accepted it"


def test_the_pads_per_write_ceiling_applies_to_a_push(
    mesh: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, _server_b, _host, _port = mesh
    monkeypatch.setattr(scratchpad, "SCRATCHPAD_MAX_WRITE_BYTES", 1000)
    refused = _begin(mesh, os.urandom(2000))
    assert refused.get("code") == "pad_refused", refused
    assert "takes files up to 1000 bytes" in str(refused["message"]), refused
    assert _staged(server_a) == []
    monkeypatch.setattr(files, "FILE_MAX_BYTES", 1500)
    refused = _begin(mesh, os.urandom(2000))
    assert refused.get("code") == "too_large", refused


def test_a_closed_link_forgets_its_transfers_but_keeps_the_resumable_part(
    mesh: Devices,
) -> None:
    server_a, server_b, _host, _port = mesh
    payload = os.urandom(3000)
    began = _detail(_begin(mesh, payload))
    _detail(_chunk(mesh, began["transfer_id"], 0, payload[:1000]))
    link = server_b._ensure_link(server_a.identity.device_id)  # noqa: SLF001
    assert link is not None
    link.close("test: the pusher's link drops")
    for _ in range(100):
        # The receiver's side closes on its own reader; wait for the registry to follow.
        if _chunk(mesh, began["transfer_id"], 1000, payload[1000:2000]).get("code") == (
            "unknown_transfer"
        ):
            break
        time.sleep(0.05)
    else:
        pytest.fail("the closed link's transfer is still open")
    assert _staged(server_a) == [f"{hashlib.sha256(payload).hexdigest()}.put.part"]
    assert _detail(_begin(mesh, payload))["have_bytes"] == 1000


def test_the_start_up_sweep_removes_day_old_parts_and_clones_and_keeps_fresh_ones(
    mesh: Devices,
) -> None:
    server_a, server_b, _host, _port = mesh
    old = time.time() - files.PART_MAX_AGE_S - 60
    staging = files.staging_root(Path(server_a.root))
    staging.mkdir(parents=True, exist_ok=True)
    stale_put, stale_pull, fresh = (
        staging / f"{name}.part" for name in ("a" * 64, "b" * 64, "c" * 64)
    )
    stale_put = staging / ("d" * 64 + ".put.part")
    for path in (stale_put, stale_pull, fresh):
        path.write_bytes(b"partial")
    for path in (stale_put, stale_pull):
        os.utime(path, (old, old))
    outgoing = Path(server_b.root).joinpath("network", "staging", "files-out")
    outgoing.mkdir(parents=True, exist_ok=True)
    stale_clone, fresh_clone = outgoing / ("e" * 32 + ".out"), outgoing / ("f" * 32 + ".out")
    for path in (stale_clone, fresh_clone):
        path.write_bytes(b"clone")
    os.utime(stale_clone, (old, old))

    for server in (server_a, server_b):
        hooks = dict(server._slice_start_hooks)  # noqa: SLF001
        assert "file-put-sweep" in hooks, sorted(hooks)
        hooks["file-put-sweep"]()
    assert sorted(p.name for p in staging.iterdir()) == [fresh.name]
    assert sorted(p.name for p in outgoing.iterdir()) == [fresh_clone.name]


def test_the_sender_refuses_what_only_it_can_see_before_it_dials(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server_a, server_b, _host, _port = mesh
    monkeypatch.setattr(
        server_b, "_ensure_link", lambda device_id: pytest.fail("dialled for a local refusal")
    )
    folder = tmp_path / "folder"
    folder.mkdir()
    empty = _src(tmp_path, "empty.txt", b"")
    original = _src(tmp_path, "original.txt", b"bytes")
    linked = tmp_path / "src" / "linked.txt"
    os.link(original, linked)
    cases = {
        str(tmp_path / "missing.txt"): "source_missing",
        str(folder): "not_a_file",
        str(empty): "empty_file",
        str(linked): "hard_linked",
        "": "source_missing",
    }
    for source, code in cases.items():
        rc, refused = _push(capsys, source)
        assert rc == 1 and refused["code"] == code, (source, refused)
    monkeypatch.setattr(files, "FILE_MAX_BYTES", 3)
    rc, refused = _push(capsys, _src(tmp_path, "big.txt", b"12345"))
    assert rc == 1 and refused["code"] == "too_large", refused
    assert _outgoing(server_b) == [] and _staged(server_a) == []


def test_the_clone_is_removed_after_a_push_whether_it_lands_or_not(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    rc, receipt = _push(capsys, _src(tmp_path, "ok.txt", b"lands"))
    assert rc == 0 and _outgoing(server_b) == [], receipt
    rc, refused = _push(capsys, _src(tmp_path, "bad.zip", b"refused suffix"))
    assert rc == 1 and refused["code"] == "pad_refused", refused
    assert _outgoing(server_b) == [], "a refused push left its clone behind"


def test_the_relay_takes_a_clone_token_never_a_path(mesh: Devices) -> None:
    from local_operator.network import file_put

    _server_a, server_b, _host, _port = mesh
    for hostile in ("/etc/hosts", "../../etc/hosts", "a" * 32, "a" * 32 + ".out/../x"):
        with pytest.raises(files.MeshRefusal) as refused:
            file_put.push_file(server_b, peer=PEER, session_id=SESSION, clone=hostile, name="x.txt")
        assert refused.value.code == "bad_request", (hostile, refused.value.sentence)
    with pytest.raises(files.MeshRefusal) as refused:
        file_put.push_file(
            server_b, peer=PEER, session_id=SESSION, clone="a" * 32 + ".out", name="x.txt"
        )
    assert refused.value.code == "source_missing"


def test_the_receipt_url_round_trips_through_the_scratchpads_own_parser(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, _server_b, _host, _port = mesh
    odd = "Q3 report #2 (final)?.txt"
    rc, receipt = _push(capsys, _src(tmp_path, "plain.txt", b"odd name"), name=odd)
    assert rc == 0, receipt
    target = scratchpad.parse_scratchpad_url(receipt["landed"]["scratchpad"], _pad(server_a))
    assert target.path.name == odd and target.path.read_bytes() == b"odd name"


def test_the_ops_and_the_capability_string_are_registered_and_closed() -> None:
    assert "net_file_put" in mesh_types.NET_OPS
    assert mesh_types.OP_CAPABILITY["net_file_put"] == "prompt"
    assert "session_file_push" in mesh_types.LOCAL_OPS
    assert "net_file_put" in relay.SLICE_PEER_OPS
    assert "session_file_push" in relay.SLICE_LOCAL_OPS
    assert "local_operator.network.file_put" in relay.SLICE_MODULES
    assert wire.MESH_FILE_PUT_V1 == "mesh-file-put-v1"
    assert wire.MESH_FILE_PUT_V1 in wire.LINK_CAPABILITIES
    # Distinct from the pull's string: a build with the pull alone must not look pushable.
    assert wire.MESH_FILE_PUT_V1 != wire.MESH_FILE_V1
    # A view member can read a session's files and may not write into it.
    caps = mesh_types.ROLE_CAPABILITIES
    assert "prompt" not in caps["read"] and "prompt" in caps["drive"]


def test_the_help_says_who_may_push_where_it_lands_and_shows_an_example(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser(prog="lop")
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    with pytest.raises(SystemExit):
        parser.parse_args(["network", "files", "push", "--help"])
    text = capsys.readouterr().out
    assert "Push one file of yours into a session on another device" in text
    assert "'prompt' capability" in text and "received/" in text
    assert "lop network files push laptop 9f3ac1e0b7d2 ./design.png" in text
    assert "--name NAME" in text and "--json" in text
    args = parser.parse_args(["network", "files", "push", "laptop", "9f3ac1e0b7d2", "x.png"])
    assert args.files_command == "push" and args.file == "x.png" and args.name is None
