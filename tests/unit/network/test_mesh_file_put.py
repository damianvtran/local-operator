"""S2 of mesh file transfer: ``lop network files push`` over a REAL two-relay link.

docs/design/mesh-file-transfer.md, slice S2. Every cell drives the CLI handler the person
runs (``network.cli.main`` → this device's control socket → B's relay → the peer link →
A's ``net_file_put``), on two serve-shaped relays on loopback with a real pairing. A is
the device that OWNS the session; B is the drive-role member that pushes into it.

WHAT IS PINNED, in the manager's acceptance numbering (the hostile-frame, cap, sweep and
registry cells are in ``test_mesh_file_put_guards.py``):

1. a drive member's push lands byte-identical in BOTH the peer's attachment store and the
   session's pad, the receipt's sha256 equal to a hash taken on both ends;
2. a read-role member is refused at ``begin`` with nothing staged;
3. ``../../x``, ``a/b``, ``.bashrc`` and a name with a NUL are refused;
4. a ``scratchpad/received`` symlink planted outside is refused by containment;
5. a name collision gives `` (1)`` and overwrites nothing;
6. an over-budget push and a refused suffix (``.zip``) are refused at ``begin``;
7. one tampered byte makes ``commit`` refuse, with no store file, pad file or part left;
8. a link cut mid-transfer resumes through ``have_bytes`` and still verifies;
9. a local source under ``~/.ssh`` (and ``.env``, the config dir) is refused by the
   SENDER before any dial;
10. a peer without ``mesh-file-put-v1`` gets the named update refusal and is never asked.

``file_put`` is deliberately not imported at module level: on a base without it every
cell must fail on its ASSERTION (the push is unknown), not on an ImportError.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import cli as net_cli
from local_operator.network import files, store, wire
from local_operator.session.attachments import AttachmentStore
from tests.unit.network.test_mobility import (  # noqa: F401 — fixtures by import
    SESSION,
    Devices,
    _owned_session,
    devices,
    pair,
)
from tests.unit.network.test_relay_e2e import _pair_settled

PEER = "device-a"
#: Not chunk-aligned on purpose: the last chunk is short, which is where an off-by-one in
#: the offset arithmetic would show.
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 12 + os.urandom(3 * 1024 * 1024 + 17)
LOG = "".join(f"2026-11-11T10:{i % 60:02d}:00Z worker[{i}] step ok\n" for i in range(30000))


@pytest.fixture()
def mesh(pair: Devices, monkeypatch: pytest.MonkeyPatch) -> Devices:  # noqa: F811
    """A owns SESSION; B is a DRIVE-role member of A's network (``prompt``)."""
    _pair_settled(pair, monkeypatch, role="drive")
    _owned_session(pair[0])
    return pair


def _pad(server: Any) -> Path:
    return Path(server.root) / "sessions" / SESSION / "scratchpad"


def _received(server: Any) -> Path:
    return _pad(server) / "received"


def _staged(server: Any) -> list[str]:
    directory = files.staging_root(Path(server.root))
    return sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []


def _outgoing(server: Any) -> list[str]:
    directory = Path(server.root).joinpath("network", "staging", "files-out")
    return sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []


def _store_blobs(server: Any) -> list[Path]:
    return sorted((Path(server.root) / "attachments").rglob("*.bin"))


def _src(tmp_path: Path, name: str, payload: bytes) -> Path:
    directory = tmp_path / "src"
    directory.mkdir(exist_ok=True)
    path = directory / name
    path.write_bytes(payload)
    return path


def _args(source: Path | str, *, name: str | None = None, session: str = SESSION) -> Namespace:
    return Namespace(
        network_command="files",
        files_command="push",
        peer=PEER,
        session=session,
        file=str(source),
        name=name,
        json=True,
    )


def _push(
    capsys: pytest.CaptureFixture[str],
    source: Path | str,
    *,
    name: str | None = None,
    session: str = SESSION,
) -> tuple[int, dict[str, Any]]:
    """Run ``lop network files push --json`` through the real CLI handler."""
    capsys.readouterr()
    rc = net_cli.main(_args(source, name=name, session=session))
    return rc, json.loads(capsys.readouterr().out)


def _read_only(server_a: Any, server_b: Any) -> None:
    record = store.list_networks(server_a.root)[0]
    with store.mutate(record.network_id, server_a.root) as mutable:
        member = mutable.member(server_b.identity.device_id)
        assert member is not None
        member.capabilities = ["list", "view"]
        store.save(mutable, server_a.root)


def _shasum(path: Path) -> str:
    """``shasum -a 256`` where the host has it, hashlib otherwise: the same digest."""
    tool = shutil.which("shasum")
    if tool is None:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    done = subprocess.run(
        [tool, "-a", "256", str(path)], capture_output=True, text=True, check=True, timeout=60
    )
    return done.stdout.split()[0]


def test_a_drive_members_push_lands_byte_identical_in_the_store_and_the_pad(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    for filename, payload, mime in (
        ("frame.png", PNG, "image/png"),
        ("run.log", LOG.encode(), "text/plain"),
    ):
        source = _src(tmp_path, filename, payload)
        rc, receipt = _push(capsys, source)
        assert rc == 0, receipt
        landed = _received(server_a) / filename
        assert landed.read_bytes() == payload, f"{filename}: the pad copy differs"
        sender_side = _shasum(source)
        owner_side = _shasum(landed)
        assert receipt["sha256"] == f"sha256:{sender_side}" == f"sha256:{owner_side}", receipt
        assert receipt["verified"] is True and receipt["resumed_bytes"] == 0, receipt
        assert receipt["direction"] == "push" and receipt["bytes"] == len(payload), receipt
        assert receipt["name"] == filename and receipt["mime"] == mime, receipt
        assert receipt["landed"]["scratchpad"] == f"scratchpad://received/{filename}", receipt
        digest = hashlib.sha256(payload).hexdigest()[:32]
        assert receipt["attachment"] == digest
        assert receipt["landed"]["store"] == f"attachment:{digest}", receipt
        assert AttachmentStore(Path(server_a.root) / "attachments").get_bytes(digest) == (
            payload,
            mime,
        ), "the peer's attachment store does not hold the same bytes"
        sidecar = json.loads((Path(server_a.root) / "attachments" / f"{digest}.json").read_text())
        assert sidecar == {"digest": digest, "mime_type": mime, "bytes": len(payload)}
    assert _staged(server_a) == [], "a finished push leaves nothing in the receiver's staging"
    assert _outgoing(server_b) == [], "a finished push leaves no clone on the sender"
    # The pad copy is a pad file the session can read by its own reference, and nothing else
    # was left beside it (the stage is hidden and removed).
    assert sorted(p.name for p in _received(server_a).iterdir()) == ["frame.png", "run.log"]
    # Nothing arrived on the SENDER's side of the link.
    assert not (Path(server_b.root) / "sessions" / SESSION).exists()


def test_a_read_role_member_is_refused_at_begin_with_nothing_staged(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    _read_only(server_a, server_b)
    rc, refused = _push(capsys, _src(tmp_path, "frame.png", PNG[:200_000]))
    assert rc == 1 and refused["code"] == "not_authorised", refused
    assert "device-a refused: device-b lacks the 'prompt' capability there" in refused["message"]
    assert "lop network member grant" in refused["message"], refused
    assert "device-b prompt" in refused["message"], refused
    assert _staged(server_a) == [] and not _received(server_a).exists()
    assert _store_blobs(server_a) == []
    assert _outgoing(server_b) == [], "the refused push left its clone on the sender"


@pytest.mark.parametrize(
    "bad",
    ["../../x", "a/b", ".bashrc", "evil\x00.txt", "a\\b", "..", "tab\there.txt", "x\u202etxt.exe"],
)
def test_a_name_that_is_not_a_plain_basename_is_refused_with_nothing_staged(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path, bad: str
) -> None:
    server_a, server_b, _host, _port = mesh
    source = _src(tmp_path, "ok.txt", b"hello push")
    rc, refused = _push(capsys, source, name=bad)
    assert rc == 1 and refused["code"] == "bad_name", (bad, refused)
    assert _staged(server_a) == [] and not _received(server_a).exists()
    assert not (_pad(server_a).parent / "x").exists() and not (_pad(server_a) / "x").exists()
    assert _outgoing(server_b) == []


def test_a_name_that_skips_the_sender_is_refused_by_the_receiver_too(
    mesh: Devices, tmp_path: Path
) -> None:
    """The CLI check is a courtesy: a hostile sender's raw ``begin`` meets the same rule."""
    server_a, server_b, _host, _port = mesh
    link = server_b._ensure_link(server_a.identity.device_id)  # noqa: SLF001
    assert link is not None
    sha = "sha256:" + hashlib.sha256(b"x").hexdigest()
    for bad in ("../../x", "a/b", ".bashrc", "evil\x00.txt"):
        reply = link.request(
            {
                "op": "net_file_put",
                "req": server_b._next_relay_req(),  # noqa: SLF001
                "locality": "remote",
                "session_id": SESSION,
                "phase": "begin",
                "name": bad,
                "bytes": 1,
                "sha256": sha,
                "mime": "text/plain",
            },
            timeout=30,
        )
        assert reply is not None and reply.get("op") == "error", (bad, reply)
        assert reply.get("code") == "bad_name", (bad, reply)
    assert _staged(server_a) == [] and not _received(server_a).exists()


def test_a_received_symlink_pointing_outside_is_refused_by_containment(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    outside = tmp_path / "outside"
    outside.mkdir()
    _pad(server_a).mkdir(parents=True)
    _received(server_a).symlink_to(outside, target_is_directory=True)
    rc, refused = _push(capsys, _src(tmp_path, "note.txt", b"must not escape"))
    assert rc == 1 and refused["code"] == "unsafe_path", refused
    assert list(outside.iterdir()) == [], "the push followed the planted link out of the pad"
    assert _staged(server_a) == [] and _store_blobs(server_a) == []
    # A symlinked PAD itself (or the session folder's scratchpad) is refused the same way.
    _received(server_a).unlink()
    shutil.rmtree(_pad(server_a))
    _pad(server_a).symlink_to(outside, target_is_directory=True)
    rc, refused = _push(capsys, _src(tmp_path, "note.txt", b"must not escape"))
    assert rc == 1 and refused["code"] == "unsafe_path", refused
    assert list(outside.iterdir()) == []


def test_a_name_collision_gets_a_numbered_name_and_overwrites_nothing(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, _server_b, _host, _port = mesh
    first = _src(tmp_path, "report.txt", b"first version\n")
    rc, one = _push(capsys, first)
    assert rc == 0 and one["name"] == "report.txt", one
    first.write_bytes(b"second version\n")
    rc, two = _push(capsys, first)
    assert rc == 0, two
    assert two["name"] == "report (1).txt" and two["requested_name"] == "report.txt", two
    assert two["landed"]["scratchpad"] == "scratchpad://received/report (1).txt", two
    first.write_bytes(b"third version\n")
    rc, three = _push(capsys, first)
    assert rc == 0 and three["name"] == "report (2).txt", three
    received = _received(server_a)
    assert (received / "report.txt").read_bytes() == b"first version\n", "the original was replaced"
    assert (received / "report (1).txt").read_bytes() == b"second version\n"
    assert (received / "report (2).txt").read_bytes() == b"third version\n"
    # A file or a link the SESSION put there counts as taken, and is never written through.
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"outside the pad")
    (received / "planted.txt").symlink_to(secret)
    rc, planted = _push(capsys, _src(tmp_path, "planted.txt", b"pushed bytes"))
    assert rc == 0 and planted["name"] == "planted (1).txt", planted
    assert secret.read_bytes() == b"outside the pad", "the push wrote through a planted link"
    assert (received / "planted (1).txt").read_bytes() == b"pushed bytes"


def test_an_over_budget_push_and_a_refused_suffix_are_refused_at_begin(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator import scratchpad

    server_a, server_b, _host, _port = mesh
    rc, refused = _push(capsys, _src(tmp_path, "bundle.zip", b"PK\x03\x04" + b"0" * 1000))
    assert rc == 1 and refused["code"] == "pad_refused", refused
    assert ".zip" in refused["message"], refused
    assert _staged(server_a) == [] and _store_blobs(server_a) == []

    # The pad's TOTAL budget, with room for only a few bytes: the pad's own policy is the
    # one definition, so a push is judged exactly as a write would be.
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 1024)
    rc, refused = _push(capsys, _src(tmp_path, "big.txt", b"b" * 4096))
    assert rc == 1 and refused["code"] == "pad_refused", refused
    assert "can hold in total (1.0 KiB)" in refused["message"], refused
    # And the per-write ceiling: the SENDER now says it before dialling (an advisory
    # check; the receiver's own refusal of the same file is pinned in the guards file).
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 10 * 1024 * 1024)
    monkeypatch.setattr(scratchpad, "SCRATCHPAD_MAX_WRITE_BYTES", 2048)
    rc, refused = _push(capsys, _src(tmp_path, "big.txt", b"b" * 4096))
    assert rc == 1 and refused["code"] == "too_large", refused
    assert "takes files up to 2.0 KiB" in refused["message"], refused
    assert _staged(server_a) == [] and _store_blobs(server_a) == []
    assert not _received(server_a).exists(), "a refused begin created the landing folder"
    assert _outgoing(server_b) == []


@pytest.mark.parametrize("where", ["before_the_chunk_digest", "in_transit"])
def test_one_tampered_byte_makes_the_push_refuse_with_nothing_landed(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    where: str,
) -> None:
    server_a, server_b, _host, _port = mesh
    source = _src(tmp_path, "frame.png", PNG)
    begins: list[int] = []
    serve = server_a._handlers["net_file_put"]  # noqa: SLF001
    if where == "before_the_chunk_digest":
        # The sender's own read is damaged, so its chunk digest AGREES with the bad bytes:
        # only the whole-file hash announced at ``begin`` can catch it, at ``commit``.
        real_read = files._read_span  # noqa: SLF001

        def flipped_read(fd: int, offset: int, limit: int) -> bytes:
            span = real_read(fd, offset, limit)
            if offset == files.FILE_CHUNK_BYTES:
                return span[:10] + bytes([span[10] ^ 0x01]) + span[11:]
            return span

        monkeypatch.setattr(files, "_read_span", flipped_read)
        monkeypatch.setitem(
            server_a._handlers,  # noqa: SLF001
            "net_file_put",
            lambda link, frame: (
                begins.append(1) if frame.get("phase") == "begin" else None,
                serve(link, frame),
            )[1],
        )
        expected = "integrity_failed"
    else:

        def tampered(link: Any, frame: dict[str, Any]) -> Any:
            if frame.get("phase") == "begin":
                begins.append(1)
            if frame.get("phase") == "chunk" and int(frame["offset"]) == files.FILE_CHUNK_BYTES:
                import base64

                data = bytearray(base64.b64decode(frame["data"]))
                data[10] ^= 0x01
                frame = {**frame, "data": base64.b64encode(bytes(data)).decode("ascii")}
            return serve(link, frame)

        monkeypatch.setitem(server_a._handlers, "net_file_put", tampered)  # noqa: SLF001
        expected = "integrity_failed"
    rc, refused = _push(capsys, source)
    assert rc == 1 and refused["code"] == expected, refused
    assert len(begins) == 2, "one retry from zero, then a refusal"
    assert not (_received(server_a) / "frame.png").exists(), "an unverified file reached the pad"
    assert not _received(server_a).exists() or list(_received(server_a).iterdir()) == []
    assert _store_blobs(server_a) == [], "unverified bytes were filed in the store"
    assert _staged(server_a) == [], "the damaged part was left behind"
    assert _outgoing(server_b) == []


def test_a_link_cut_mid_transfer_resumes_through_have_bytes(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server_a, server_b, _host, _port = mesh
    source = _src(tmp_path, "frame.png", PNG)
    serve = server_a._handlers["net_file_put"]  # noqa: SLF001
    seen: list[tuple[str, int]] = []
    cut = {"armed": True}

    def cut_after_three_chunks(link: Any, frame: dict[str, Any]) -> Any:
        seen.append((str(frame.get("phase")), int(frame.get("offset") or 0)))
        if (
            cut["armed"]
            and frame.get("phase") == "chunk"
            and int(frame["offset"]) == 3 * files.FILE_CHUNK_BYTES
        ):
            cut["armed"] = False
            link.close("test: the link drops mid-transfer")
        return serve(link, frame)

    monkeypatch.setitem(server_a._handlers, "net_file_put", cut_after_three_chunks)  # noqa: SLF001
    rc, first = _push(capsys, source)
    assert rc == 1 and first["code"] == "peer_unreachable", first
    assert "reached device-a intact and is kept there" in first["message"], first
    assert "run the same command again to resume" in first["message"], first
    sha = hashlib.sha256(PNG).hexdigest()
    assert _staged(server_a) == [f"{sha}.put.part"], "the staged prefix was not kept"
    assert not _received(server_a).exists() and _store_blobs(server_a) == []
    assert _outgoing(server_b) == [], "the failed push left its clone behind"

    rc, second = _push(capsys, source)
    assert rc == 0, second
    assert second["resumed_bytes"] == 3 * files.FILE_CHUNK_BYTES, second
    assert (_received(server_a) / "frame.png").read_bytes() == PNG and second["verified"] is True
    assert [p for p in seen if p[0] == "begin"] and ("chunk", 0) in seen
    # The second run did NOT resend the verified prefix.
    resent = [offset for phase, offset in seen[len(seen) // 2 :] if phase == "chunk"]
    assert 3 * files.FILE_CHUNK_BYTES in resent and 0 not in resent, seen
    assert _staged(server_a) == []


def test_a_staged_prefix_that_is_not_this_files_is_restarted_not_trusted(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_a, _server_b, _host, _port = mesh
    payload = PNG[:900_000]
    phases: list[tuple[str, int]] = []
    serve = server_a._handlers["net_file_put"]  # noqa: SLF001

    def record(link: Any, frame: dict[str, Any]) -> Any:
        phases.append((str(frame.get("phase")), int(frame.get("offset") or 0)))
        return serve(link, frame)

    monkeypatch.setitem(server_a._handlers, "net_file_put", record)  # noqa: SLF001
    staging = files.staging_root(Path(server_a.root))
    staging.mkdir(parents=True)
    # Same name as the real part, other bytes: what a damaged or hostile earlier attempt left.
    (staging / f"{hashlib.sha256(payload).hexdigest()}.put.part").write_bytes(b"\x00" * 300_000)
    rc, receipt = _push(capsys, _src(tmp_path, "frame.png", payload))
    assert rc == 0, receipt
    assert receipt["resumed_bytes"] == 0, receipt
    assert (_received(server_a) / "frame.png").read_bytes() == payload
    assert _staged(server_a) == []
    # The pusher noticed BEFORE sending: one begin of the first attempt asks for the
    # prefix's digest, and the retry restarts the part. It did not push a whole file onto
    # the bad prefix first and discover the damage at commit.
    assert [p for p in phases if p[0] == "commit"] == [("commit", 0)], phases
    assert phases[0] == ("begin", 0) and phases[1] == ("begin", 0), phases
    assert phases[2] == ("chunk", 0), "the push did not restart from zero"


def test_an_old_peer_gets_the_update_hint_and_is_never_asked(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server_a, server_b, _host, _port = mesh
    asked: list[dict[str, Any]] = []
    serve = server_a._handlers["net_file_put"]  # noqa: SLF001
    monkeypatch.setitem(
        server_a._handlers,  # noqa: SLF001
        "net_file_put",
        lambda link, frame: (asked.append(frame), serve(link, frame))[1],
    )
    link = server_b._ensure_link(server_a.identity.device_id)  # noqa: SLF001
    assert link is not None
    # A peer that has the PULL (mesh-file-v1) and not the push is the case that matters.
    assert wire.MESH_FILE_V1 in link.capabilities
    link.capabilities = frozenset(c for c in link.capabilities if c != wire.MESH_FILE_PUT_V1)
    rc, refused = _push(capsys, _src(tmp_path, "note.txt", b"hello"))
    assert rc == 1 and refused["code"] == "predates_file_transfer", refused
    assert "update device-a" in refused["message"], refused
    assert asked == [], "an old peer was sent an op it would refuse as unknown"
    assert _staged(server_a) == [] and _outgoing(server_b) == []


@pytest.mark.parametrize(
    "relative",
    [".ssh/id_rsa", "project/.env", "project/credentials.json", "project/server.pem"],
)
def test_a_credential_looking_source_is_refused_by_the_sender_before_any_dial(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    relative: str,
) -> None:
    server_a, server_b, _host, _port = mesh
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    secret = home / relative
    secret.parent.mkdir(parents=True)
    # The check is on the NAME (and where it resolves), never the content: any bytes will do.
    secret.write_text("synthetic stand-in, not a credential\n")
    dialled: list[str] = []
    real_ensure = server_b._ensure_link  # noqa: SLF001
    monkeypatch.setattr(
        server_b,
        "_ensure_link",
        lambda device_id: (dialled.append(device_id), real_ensure(device_id))[1],
    )
    for form in (str(secret), "~/" + relative):
        rc, refused = _push(capsys, form)
        assert rc == 1 and refused["code"] == "sensitive", (form, refused)
        assert "never leave a device over the mesh" in refused["message"], refused
    # A link to a credential under an innocent name is judged by what it resolves to.
    innocent = tmp_path / "notes.txt"
    innocent.symlink_to(secret)
    rc, refused = _push(capsys, innocent)
    assert rc == 1 and refused["code"] == "sensitive", refused
    assert dialled == [], "the sender dialled before refusing a credential file"
    assert _staged(server_a) == [] and _outgoing(server_b) == []


def test_this_devices_own_config_folder_is_never_a_source(
    mesh: Devices, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b, _host, _port = mesh
    secrets_file = Path(server_b.root) / "secrets" / "master.key"
    secrets_file.parent.mkdir(exist_ok=True)
    secrets_file.write_text("never leaves")
    transcript = Path(server_b.root) / "sessions" / "0123456789ab" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text("{}\n")
    monkeypatch.setattr(
        server_b, "_ensure_link", lambda device_id: pytest.fail("dialled for a config file")
    )
    for path in (secrets_file, transcript):
        rc, refused = _push(capsys, path)
        assert rc == 1 and refused["code"] == "sensitive", (path, refused)
        assert "configuration" in refused["message"], refused
    assert _outgoing(server_b) == []
