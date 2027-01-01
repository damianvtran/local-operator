"""Exercise both halves of a pull without a Unix control socket or a live pairing."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TextIO

import pytest

from local_operator.network import _windows_files, cli, files, sync, wire
from local_operator.session.attachments import AttachmentStore

SESSION = "fedcba987654"
DATA = bytes(range(256)) * (files.FILE_CHUNK_BYTES // 256) + b"\x00\x1a\r\n\xff"
SHA = hashlib.sha256(DATA).hexdigest()


class _Loopback:
    """Only the transport is local: both ends use the production phase handlers."""

    capabilities = (wire.MESH_FILE_V1,)

    def __init__(self, base: Path) -> None:
        self.root = base / "viewer"
        self.root.mkdir()
        self.owner = base / "owner"
        self.session = sync.session_dir(self.owner, SESSION)
        self.pad = self.session / "scratchpad"
        (self.pad / "shots").mkdir(parents=True)
        (self.pad / "shots" / "sample.bin").write_bytes(DATA)
        self.admissions: list[tuple[str, int, int]] = []
        self.disconnect = False
        self.corrupt = False

    def _resolve_peer(self, peer: str) -> str:
        return peer

    def _peer_label(self, peer: str) -> str:
        return peer

    def _ensure_link(self, device_id: str) -> _Loopback:
        return self

    def _next_relay_req(self) -> int:
        return len(self.admissions) + 1

    def slow_request_timeout(self, op: str) -> float:
        return files.FILE_OP_DEADLINE_S

    def request(self, frame: dict[str, Any], *, timeout: float) -> dict[str, Any] | None:
        assert frame["op"] == "net_file_get"
        if self.disconnect and frame.get("offset") == files.FILE_CHUNK_BYTES:
            return None
        detail = files.serve_file(
            self.owner,
            frame["session_id"],
            frame,
            admit=lambda ref, pos, count: self.admissions.append((ref, pos, count)),
        )
        if self.corrupt and frame["phase"] == "fetch":
            detail["chunk_digest"] = "sha256:" + "0" * 64
        return {"op": "ack", "detail": detail}

    def pull(self, **source: str) -> dict[str, Any]:
        server: Any = self
        return files.local_pull_handler(server)({"peer": "owner", "session_id": SESSION, **source})

    @property
    def part(self) -> Path:
        return files.staging_root(self.root) / f"{SHA}.part"


def test_binary_pull_survives_disconnect_and_verifies_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows lacks both positional APIs. Exercise that path on Unix CI as well.
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "pwrite", raising=False)
    link = _Loopback(tmp_path)
    source = "scratchpad://shots/sample.bin"
    link.disconnect = True
    with pytest.raises(files.MeshRefusal) as failure:
        link.pull(path=source)
    assert failure.value.code == "peer_unreachable"
    assert link.part.read_bytes() == DATA[: files.FILE_CHUNK_BYTES]
    assert not (link.root / "attachments").exists()
    link.disconnect = False
    result = link.pull(path=source)
    assert result["verified"] and result["sha256"] == "sha256:" + SHA
    assert result["resumed_bytes"] == files.FILE_CHUNK_BYTES
    assert link.admissions[-2:] == [
        (source, 0, files.FILE_CHUNK_BYTES),
        (source, files.FILE_CHUNK_BYTES, 5),
    ]
    store = Path(result["path"])
    assert store.read_bytes() == DATA
    output = tmp_path / "sample.bin"
    cli._land_out(store, output, result["sha256"], force=False)
    assert output.read_bytes() == DATA
    assert not list(link.part.parent.iterdir())


def test_referenced_attachment_only_and_cleanup(tmp_path: Path) -> None:
    link = _Loopback(tmp_path)
    ref = AttachmentStore(link.owner / "attachments").put_bytes(DATA, "image/png")
    assert ref is not None
    with pytest.raises(files.MeshRefusal) as failure:
        link.pull(attachment=ref.digest)
    assert failure.value.code == "not_referenced"
    assert not link.admissions
    (link.session / "transcript.jsonl").write_text(
        json.dumps({"content": [{"attachment": ref.digest}]}) + "\n", encoding="utf-8"
    )
    result = link.pull(attachment=ref.digest)
    assert result["verified"] and result["attachment"] == SHA[:32]
    assert Path(result["path"]).read_bytes() == DATA
    assert AttachmentStore(link.root / "attachments").get_bytes(ref.digest) == (DATA, "image/png")
    assert not list(link.part.parent.iterdir())


def test_missing_read_never_makes_parents_and_corruption_leaves_nothing(tmp_path: Path) -> None:
    link = _Loopback(tmp_path)
    with pytest.raises(files.MeshRefusal) as failure:
        link.pull(path="scratchpad://absent/child.bin")
    assert failure.value.code == "not_found"
    assert not (link.pad / "absent").exists() and not link.admissions
    link.corrupt = True
    with pytest.raises(files.MeshRefusal) as failure:
        link.pull(path="scratchpad://shots/sample.bin")
    assert failure.value.code == "integrity_failed"
    assert not list(link.part.parent.iterdir()) and not (link.root / "attachments").exists()


def test_bad_prefix_restarts_stale_part_swept_and_cache_hit(tmp_path: Path) -> None:
    link = _Loopback(tmp_path)
    link.part.parent.mkdir(parents=True)
    link.part.write_bytes(b"wrong prefix")
    stale = link.part.with_name("a" * 64 + ".part")
    stale.write_bytes(b"stale")
    os.utime(stale, (1, 1))
    source = "scratchpad://shots/sample.bin"
    result = link.pull(path=source, land="cache")
    assert result["verified"] and result["resumed_bytes"] == 0 and result["hit"] is False
    assert Path(result["path"]).read_bytes() == DATA
    assert not list(link.part.parent.iterdir())
    link.admissions.clear()
    hit = link.pull(path=source, land="cache")
    assert hit == {**result, "hit": True}, "the second pull is answered from the cache"
    assert link.admissions == [(source, 0, len(DATA))]


def test_scoped_reference_scan_streams_without_restoring_archives(tmp_path: Path) -> None:
    link = _Loopback(tmp_path)
    scope = sync.write_scope(link.owner, link.session)
    payload = json.dumps({"attachment": SHA[:32]}).encode()
    archive = link.session / "transcript.jsonl.gz"
    archive.write_bytes(gzip.compress(payload))
    assert sync.referenced_attachments_in(link.session, scope=scope) == [SHA[:32]]
    assert not (link.session / "transcript.jsonl").exists()
    outside = tmp_path / "unrelated"
    outside.write_bytes(payload)
    os.link(outside, link.session / "transcript.jsonl")
    assert not sync.referenced_attachments_in(link.session, scope=scope)


@pytest.mark.parametrize("writer_first", [False, True])
def test_scoped_scan_allows_journal_append_but_only_authorizes_opening_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer_first: bool
) -> None:
    link = _Loopback(tmp_path)
    scope = sync.write_scope(link.owner, link.session)
    journal = link.session / "transcript.jsonl"
    first, second = "a" * 32, "b" * 32
    journal.write_text(json.dumps({"attachment": first}) + "\n", encoding="utf-8")
    scan = sync._scan_references
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
        # Use the journal writer's real open mode, with the handles overlapping
        # in both orders. The append lands after fstat, before the first read.
        def open_writer() -> TextIO:
            return stack.enter_context(journal.open("a", encoding="utf-8"))

        writer = open_writer() if writer_first else None

        def append() -> None:
            handle = writer or open_writer()
            handle.write(json.dumps({"attachment": second}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        def during_scan(*args: Any, **kwargs: Any) -> tuple[str, ...]:
            pool.submit(append).result()
            return scan(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(sync, "_scan_references", during_scan)
            assert sync.referenced_attachments_in(link.session, scope=scope) == [first]
        assert not any(key[0] == str(journal) for key in sync._REFERENCE_MEMO)
    assert sync.referenced_attachments_in(link.session, scope=scope) == [first, second]


def test_corrupt_archive_body_never_authorizes_or_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = _Loopback(tmp_path)
    ref = AttachmentStore(link.owner / "attachments").put_bytes(DATA, "image/png")
    assert ref is not None
    payload = json.dumps({"attachment": ref.digest}).encode()
    # A complete reference, then a second gzip member with a reserved DEFLATE
    # block type. Its body raises zlib.error, not BadGzipFile or EOFError.
    broken = gzip.compress(payload) + gzip.compress(b"")[:10] + b"\x07"
    archive = link.session / "transcript.jsonl.gz"
    archive.write_bytes(broken)
    monkeypatch.setattr(sync, "_SCAN_WINDOW", len(payload))
    scope = sync.write_scope(link.owner, link.session)
    assert not sync.referenced_attachments_in(link.session, scope=scope)
    with pytest.raises(files.MeshRefusal) as failure:
        link.pull(attachment=ref.digest)
    assert failure.value.code == "not_referenced" and not link.admissions
    assert archive.read_bytes() == broken and not (link.session / "transcript.jsonl").exists()


def test_offset_write_handles_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "pwrite", raising=False)
    write = os.write
    path = tmp_path / "part"
    path.write_bytes(b"prefix")
    with path.open("r+b", buffering=0) as handle:
        monkeypatch.setattr(os, "write", lambda fd, data: write(fd, data[:2]))
        files._write_at(handle.fileno(), b"\r\n\x1a\xff!", 6)
    assert path.read_bytes() == b"prefix\r\n\x1a\xff!"


@pytest.mark.parametrize(
    "name", ["CON", "aux.png", "LPT².txt", "COM1 .zip", "NUL", "a:stream", r"..\out", "C:", ".. "]
)
def test_windows_names_refused_before_resolution(name: str, tmp_path: Path) -> None:
    assert not _windows_files.valid_component(name)
    if os.name == "nt":
        link = _Loopback(tmp_path)
        with pytest.raises(files.MeshRefusal) as failure:
            link.pull(path="scratchpad://shots/" + name)
        assert failure.value.code == "unsafe_path" and not link.admissions


@pytest.mark.skipif(os.name != "nt", reason="Requires native Windows junctions")
@pytest.mark.parametrize("at", ["inside-pad", "stage", "store"])
def test_windows_junction_never_redirects_pull(tmp_path: Path, at: str) -> None:
    link = _Loopback(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    name = "shots"
    if at == "inside-pad":
        # The ordinary URL parser resolves this to a valid file inside the pad.
        # The handle walk must still see the junction in the original spelling.
        name = "alias"
        junction, target = link.pad / name, link.pad / "shots"
    else:
        junction = link.root / ("network" if at == "stage" else "attachments")
        target = outside
    subprocess.run(
        ["cmd", "/d", "/c", "mklink", "/J", str(junction), str(target)],
        check=True,
        capture_output=True,
    )
    with pytest.raises(files.MeshRefusal) as failure:
        link.pull(path=f"scratchpad://{name}/sample.bin")
    assert (
        failure.value.code
        == {
            "inside-pad": "unsafe_path",
            "stage": "staging_failed",
            "store": "landing_failed",
        }[at]
    )
    assert not any(outside.iterdir()) and not link.part.exists()
    if at == "inside-pad":
        assert not link.admissions
        assert str(link.owner) not in failure.value.sentence


@pytest.mark.skipif(os.name != "nt", reason="Requires native Windows handle rename")
@pytest.mark.parametrize("collision", [False, True])
def test_windows_publish_held_part_into_empty_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collision: bool
) -> None:
    # Call publish directly so a native failure reports the original WinError,
    # not the redacted landing_failed refusal exposed to a remote peer.
    part = tmp_path / "stage" / "test.part"
    target = tmp_path / "cache" / "store" / f"{SHA[:32]}.bin"
    meta = target.with_suffix(".json")
    rename = _windows_files._publish

    def at_rename(fd: int, path: Path) -> None:
        # Even an initially empty store must have a held child while the
        # directory shares writes, or it could be converted into a junction.
        (guard,) = path.parent.iterdir()
        with pytest.raises(PermissionError):
            guard.unlink()
        with pytest.raises(PermissionError):
            path.parent.rename(tmp_path / "moved")
        with pytest.raises(PermissionError):
            part.read_bytes()
        if collision:
            path.write_bytes(b"concurrent file")
        rename(fd, path)

    monkeypatch.setattr(_windows_files, "_publish", at_rename)
    fd = _windows_files.open_regular(tmp_path, part, part=True, create=True)
    with os.fdopen(fd, "wb") as output:
        output.write(DATA)
        output.flush()
        if collision:
            with pytest.raises(OSError):
                _windows_files.publish(fd, tmp_path, target, SHA, b"{}")
        else:
            _windows_files.publish(fd, tmp_path, target, SHA, b"{}")
            with pytest.raises(PermissionError):
                target.read_bytes()  # The same exclusive handle survived the rename.
    if collision:
        assert part.read_bytes() == DATA and target.read_bytes() == b"concurrent file"
        assert set(target.parent.iterdir()) == {target}
    else:
        assert not part.exists() and target.read_bytes() == DATA and meta.read_bytes() == b"{}"
        assert set(target.parent.iterdir()) == {target, meta}


@pytest.mark.skipif(os.name != "nt", reason="Requires native Windows directory share modes")
def test_windows_pins_each_ancestor_until_leaf_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = _Loopback(tmp_path)
    original = _windows_files._open
    seen: list[Path] = []

    def checked(path: Path, **kwargs: Any) -> int:
        if path.name == "sample.bin":
            for folder in (link.owner, link.session.parent, link.session, link.pad, path.parent):
                with pytest.raises(PermissionError):
                    folder.rename(folder.with_name("moved"))
            seen.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(_windows_files, "_open", checked)
    assert link.pull(path="scratchpad://shots/sample.bin")["verified"]
    assert len(seen) == len(link.admissions)
    link.pad.rename(link.pad.with_name("released"))  # All handles have been released.


@pytest.mark.skipif(os.name != "nt", reason="Requires native Windows sharing and link counts")
def test_windows_hardlinked_part_cannot_modify_another_file(tmp_path: Path) -> None:
    link = _Loopback(tmp_path)
    link.part.parent.mkdir(parents=True)
    original = tmp_path / "original"
    original.write_bytes(b"unrelated")
    os.link(original, link.part)
    with pytest.raises(files.MeshRefusal) as failure:
        link.pull(path="scratchpad://shots/sample.bin")
    assert failure.value.code == "staging_failed" and original.read_bytes() == b"unrelated"
    assert not (link.root / "attachments").exists()
