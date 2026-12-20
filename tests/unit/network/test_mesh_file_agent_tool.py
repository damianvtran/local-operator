"""S3 of mesh file transfer: ``sessions op='pull'|'push'`` over a REAL two-relay link.

docs/design/mesh-file-transfer.md, slice S3. The tool is driven through ``execute_sessions``
(the entry the model calls). Its ``lop network files …`` child is run IN-PROCESS through the
real parser and the real ``network.cli.main`` (only the interpreter spawn is replaced, at
``builtin._mesh_cli_call``), so the chain is: tool argv → real ``files pull|push`` handler →
this device's control socket → B's relay → the peer link → A's ``net_file_get|put``. A OWNS
the remote session; B is the head node whose session calls the tool.

WHAT IS PINNED (the manager's S3 acceptance numbering):

1. a pull returns the receipt (name, size, full sha256, where it landed) and NO base64 run;
   a push likewise;
2. a pulled PNG is returned as an ``AttachmentContent`` block (an attachment row), landed in
   the caller's pad, and its digest is the store's;
3. refusals come back VERBATIM from the owner's own sentence (not found, the unsafe-path
   rule, over the cap, no view/prompt grant, an old peer's update hint);
4. the tool widens nothing: a push runs the sender's credential check and the session's
   confinement, and shows no agent-addressed advice to a person;
5. an argv-shaped ``path`` can never become an option of the child.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import AttachmentContent, ToolContext
from local_operator.network import cli as net_cli
from local_operator.network import files, store, wire
from local_operator.tools import builtin
from local_operator.tools.builtin import execute_sessions
from tests.unit.network.test_mobility import (  # noqa: F401 — fixtures by import
    SESSION,
    Devices,
    _owned_session,
    devices,
    pair,
)
from tests.unit.network.test_relay_e2e import _pair_settled

PEER = "device-a"
CALLER = "req000000001"
#: Two 512 KiB chunks and a short tail, so the offset arithmetic is exercised end to end.
WIDTH, HEIGHT = 700, 300
BASE64_RUN = re.compile(r"[A-Za-z0-9+/=]{200,}")


def _png(width: int = WIDTH, height: int = HEIGHT) -> bytes:
    """A VALID png (the tool sniffs it before it calls it an image) of incompressible rows."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + os.urandom(width * 3) for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 0))
        + chunk(b"IEND", b"")
    )


PNG = _png()
LOG = "".join(f"2026-11-11T10:{i % 60:02d}:00Z worker[{i}] step ok\n" for i in range(30000))


@pytest.fixture()
def mesh(pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Devices:  # noqa: F811
    """A owns SESSION; B (the caller's device) is a DRIVE-role member, so both ops are open."""
    _pair_settled(pair, monkeypatch, role="drive")
    _owned_session(pair[0])
    _pad_of(pair[0]).mkdir(parents=True, exist_ok=True)
    _caller_pad(pair[1]).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    return pair


@pytest.fixture()
def argvs(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Run the tool's child IN-PROCESS through the real parser and ``network.cli.main``."""
    parser = argparse.ArgumentParser()
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    seen: list[list[str]] = []

    async def child(argv: list[str], timeout: float, context: object | None = None):
        seen.append(list(argv))

        def run() -> tuple[int, str, str]:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    rc = net_cli.main(parser.parse_args(argv))
                except SystemExit as exit_:  # argparse's own refusal path
                    rc = int(exit_.code or 2)
            return rc, out.getvalue(), err.getvalue()

        return await asyncio.to_thread(run)

    monkeypatch.setattr(builtin, "_mesh_cli_call", child)
    return seen


def _pad_of(server: Any) -> Path:
    return Path(server.root) / "sessions" / SESSION / "scratchpad"


def _caller_pad(server: Any) -> Path:
    return Path(server.root) / "sessions" / CALLER / "scratchpad"


def _staged(server: Any) -> list[str]:
    directory = files.staging_root(Path(server.root))
    return sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []


def _context(server_b: Any, cwd: Path, **extra: Any) -> ToolContext:
    return ToolContext(
        cwd=str(cwd),
        session_id=CALLER,
        scratchpad_dir=str(_caller_pad(server_b)),
        subagent_launcher=lambda label, prompt, *, agent="task", **kwargs: "job-x",
        **extra,
    )


async def _call(server_b: Any, cwd: Path, args: dict[str, Any], **extra: Any) -> Any:
    return await execute_sessions("t", args, None, None, _context(server_b, cwd, **extra))


def _pull_args(path: str, **extra: Any) -> dict[str, Any]:
    return {"op": "pull", "peer": PEER, "session": SESSION, "path": path, **extra}


def _push_args(path: str, **extra: Any) -> dict[str, Any]:
    return {"op": "push", "peer": PEER, "session": SESSION, "path": path, **extra}


def _cli_refusal(op: str, *tail: str) -> dict[str, Any]:
    """What the person-facing CLI itself answers for the same call: the sentence to match."""
    parser = argparse.ArgumentParser()
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        net_cli.main(parser.parse_args(["network", "files", op, "--json", "--", *tail]))
    return json.loads(out.getvalue())


def _assert_plain(result: Any) -> None:
    """No base64 run anywhere the model or the transcript can read."""
    assert not BASE64_RUN.search(result.text), "base64-looking run in the result text"
    assert not BASE64_RUN.search(json.dumps(result.details, default=str)), "…or in its details"


@pytest.mark.asyncio
async def test_a_pulled_png_is_a_receipt_with_no_base64_and_an_attachment_row(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    (_pad_of(server_a) / "shot.png").write_bytes(PNG)
    sha = hashlib.sha256(PNG).hexdigest()

    result = await _call(server_b, tmp_path, _pull_args("scratchpad://shot.png"))

    assert not result.is_error, result.text
    _assert_plain(result)
    assert f"sha256:{sha}" in result.text, "the FULL digest is in the receipt"
    assert f"{len(PNG)} bytes" in result.text and "shot.png" in result.text, result.text
    assert "scratchpad://pulled/device-a/shot.png" in result.text, result.text
    landed = _caller_pad(server_b) / "pulled" / "device-a" / "shot.png"
    assert landed.read_bytes() == PNG, "the pad copy is byte-identical"
    assert (
        hashlib.sha256(
            (Path(server_b.root) / "attachments").joinpath(f"{sha[:32]}.bin").read_bytes()
        ).hexdigest()
        == sha
    ), "…and so is the store's"
    blocks = [b for b in result.content if isinstance(b, AttachmentContent)]
    assert len(blocks) == 1, [type(b).__name__ for b in result.content]
    assert blocks[0].kind == "image" and blocks[0].content_type == "image/png"
    assert blocks[0].attachment == sha[:32] and blocks[0].size_bytes == len(PNG)
    assert (blocks[0].width, blocks[0].height) == (WIDTH, HEIGHT)
    assert result.details["direction"] == "pull" and result.details["sha256"] == f"sha256:{sha}"
    assert result.details["landed"]["scratchpad"] == "scratchpad://pulled/device-a/shot.png"
    assert _staged(server_b) == [], "a finished pull leaves nothing in staging"
    # Same argv spelling every time: options first, then `--`, then the operands.
    assert argvs[-1][:5] == ["network", "files", "pull", "--json", "--"], argvs[-1]


@pytest.mark.asyncio
async def test_lossy_attachment_keeps_the_requested_logical_id_and_verifies_webp_bytes(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path
) -> None:
    """Like S1's Tier-1 roundtrip: a WebP rendition stands in for its original PNG."""
    from local_operator.session.attachments import AttachmentStore

    server_a, server_b, _host, _port = mesh
    original = hashlib.sha256(PNG).hexdigest()[:32]
    webp = b"RIFF\x16\0\0\0WEBPVP8 " + b"\0" * 7 + b"\x9d\x01\x2a\x01\0\x01\0"
    sha = hashlib.sha256(webp).hexdigest()
    assert sha[:32] != original
    staged = tmp_path / "rendition.webp"
    staged.write_bytes(webp)
    owner = AttachmentStore(Path(server_a.root) / "attachments")
    ref = owner.adopt_file(
        staged, "image/webp", expected_sha256=sha, logical_digest=original, tier="lossy"
    )
    assert ref is not None and ref.digest == original
    transcript = Path(server_a.root) / "sessions" / SESSION / "transcript.jsonl"
    with transcript.open("a", encoding="utf-8") as handle:
        row = {"id": "e_webp", "type": "user", "content": [{"attachment": original}]}
        handle.write(json.dumps(row) + "\n")
    result = await _call(server_b, tmp_path, _pull_args(f"attachment:{original}"))
    assert not result.is_error, result.text
    assert result.details["attachment"] == original and result.details["sha256"] == f"sha256:{sha}"
    assert AttachmentStore().get_bytes(original) == (webp, "image/webp")
    images = [item for item in result.content if isinstance(item, AttachmentContent)]
    assert len(images) == 1 and images[0].attachment == original
    assert images[0].content_type == "image/webp"


@pytest.mark.asyncio
async def test_a_pulled_log_is_idempotent_and_a_changed_repull_keeps_both_versions(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    (_pad_of(server_a) / "run.log").write_text(LOG)
    first = await _call(server_b, tmp_path, _pull_args("scratchpad://run.log"))
    assert not first.is_error, first.text
    assert not [b for b in first.content if isinstance(b, AttachmentContent)]
    pulled = _caller_pad(server_b) / "pulled" / "device-a" / "run.log"
    assert pulled.read_text() == LOG
    original = pulled.stat()
    same = await _call(server_b, tmp_path, _pull_args("scratchpad://run.log"))
    assert same.details["landed"] == first.details["landed"]
    assert pulled.stat().st_ino == original.st_ino
    changed = LOG + "one more line\n"
    (_pad_of(server_a) / "run.log").write_text(changed)
    second = await _call(server_b, tmp_path, _pull_args("scratchpad://run.log"))
    assert not second.is_error, second.text
    assert pulled.read_text() == LOG
    assert "already exists" in second.text and "replaced" not in second.text, second.text
    assert second.details["landed"]["scratchpad"] is None
    digest = hashlib.sha256(changed.encode()).hexdigest()[:32]
    assert second.details["landed"]["store"] == f"attachment:{digest}"
    assert (Path(server_b.root) / "attachments" / f"{digest}.bin").read_text() == changed
    assert str(server_b.root) not in second.text
    assert sorted(p.name for p in pulled.parent.iterdir()) == ["run.log"], "no temp left behind"


@pytest.mark.asyncio
async def test_pull_refusals_are_the_owners_sentences_verbatim(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b, _host, _port = mesh
    (_pad_of(server_a) / "secret.txt").write_text("x")
    cases: dict[str, str] = {
        # not found
        "missing": "scratchpad://nope.png",
        # the unsafe-path rule sentence
        "unsafe": "scratchpad://../outside.txt",
        # the credential vocabulary
        "credential": "scratchpad://.env",
    }
    for label, path in cases.items():
        result = await _call(server_b, tmp_path, _pull_args(path))
        assert result.is_error, (label, result.text)
        expected = _cli_refusal("pull", PEER, SESSION, path)
        assert expected["ok"] is False and expected["message"], (label, expected)
        assert expected["message"] in result.text, (label, expected["message"], result.text)
        assert result.details["mesh"]["code"] == expected["code"], label
        _assert_plain(result)
    assert not (_caller_pad(server_b) / "pulled").exists(), "a refusal lands nothing"
    assert _staged(server_b) == []

    # over the cap: refused before a byte moves
    monkeypatch.setattr(files, "FILE_MAX_BYTES", 1024 * 1024)
    (_pad_of(server_a) / "big.bin").write_bytes(b"\0" * (1024 * 1024 + 1))
    big = await _call(server_b, tmp_path, _pull_args("scratchpad://big.bin"))
    assert big.is_error and big.details["mesh"]["code"] == "too_large", big.text
    assert _cli_refusal("pull", PEER, SESSION, "scratchpad://big.bin")["message"] in big.text

    # no `view` grant: the owner's refusal, not a tool-invented one
    record = store.list_networks(server_a.root)[0]
    with store.mutate(record.network_id, server_a.root) as mutable:
        member = mutable.member(server_b.identity.device_id)
        assert member is not None
        member.capabilities = ["list"]
        store.save(mutable, server_a.root)
    denied = await _call(server_b, tmp_path, _pull_args("scratchpad://secret.txt"))
    assert denied.is_error and denied.details["mesh"]["code"] == "not_authorised", denied.text
    assert "device-a refused: device-b lacks the 'view' capability there" in denied.text


@pytest.mark.asyncio
async def test_an_old_peer_gets_the_update_hint_and_is_never_asked(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b, _host, _port = mesh
    (_pad_of(server_a) / "run.log").write_text(LOG)
    (tmp_path / "note.txt").write_text("hello")
    asked: list[str] = []
    for op in ("net_file_get", "net_file_put"):
        serve = server_a._handlers[op]  # noqa: SLF001
        monkeypatch.setitem(
            server_a._handlers,  # noqa: SLF001
            op,
            lambda link, frame, _serve=serve, _op=op: (asked.append(_op), _serve(link, frame))[1],
        )
    link = server_b._ensure_link(server_a.identity.device_id)  # noqa: SLF001
    assert link is not None
    link.capabilities = frozenset(
        c for c in link.capabilities if c not in (wire.MESH_FILE_V1, wire.MESH_FILE_PUT_V1)
    )
    pull = await _call(server_b, tmp_path, _pull_args("scratchpad://run.log"))
    push = await _call(server_b, tmp_path, _push_args("note.txt"))
    for result in (pull, push):
        assert result.is_error, result.text
        assert result.details["mesh"]["code"] == "predates_file_transfer", result.text
        assert "update device-a" in result.text, result.text
    assert asked == [], "an old peer was sent an op it would refuse as unknown"


@pytest.mark.asyncio
async def test_a_push_is_a_receipt_with_no_base64_and_a_relative_path_uses_the_session_cwd(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b, _host, _port = mesh
    work = tmp_path / "work"
    work.mkdir()
    (work / "design.png").write_bytes(PNG)
    # The child runs in the session's cwd in production (``_mesh_cli_call`` passes it); the
    # in-process double has to stand where that child would.
    monkeypatch.chdir(work)
    sha = hashlib.sha256(PNG).hexdigest()

    result = await _call(server_b, work, _push_args("design.png"))

    assert not result.is_error, result.text
    _assert_plain(result)
    assert f"sha256:{sha}" in result.text and f"{len(PNG)} bytes" in result.text, result.text
    assert "scratchpad://received/design.png" in result.text, result.text
    assert (_pad_of(server_a) / "received" / "design.png").read_bytes() == PNG
    assert (Path(server_a.root) / "attachments" / f"{sha[:32]}.bin").read_bytes() == PNG
    assert result.details["direction"] == "push" and result.details["sha256"] == f"sha256:{sha}"
    assert not [
        b for b in result.content if isinstance(b, AttachmentContent)
    ], "a push shows no row: the bytes went AWAY from this session"
    # State the consequence, not an example tool call addressed to the agent.
    assert "not notified" in result.text and "send(" not in result.text, result.text
    assert "lop network" not in result.text, "no CLI advice addressed to a person"
    assert argvs[-1][:5] == ["network", "files", "push", "--json", "--"], argvs[-1]
    # A second push of the same name never overwrites: the owner numbers it.
    again = await _call(server_b, work, _push_args("design.png"))
    assert not again.is_error and "design (1).png" in again.text, again.text


@pytest.mark.asyncio
async def test_a_push_without_the_prompt_grant_is_refused_by_the_owner_verbatim(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    (tmp_path / "frame.png").write_bytes(PNG[:200_000])
    record = store.list_networks(server_a.root)[0]
    with store.mutate(record.network_id, server_a.root) as mutable:
        member = mutable.member(server_b.identity.device_id)
        assert member is not None
        member.capabilities = ["list", "view"]
        store.save(mutable, server_a.root)
    result = await _call(server_b, tmp_path, _push_args(str(tmp_path / "frame.png")))
    assert result.is_error and result.details["mesh"]["code"] == "not_authorised", result.text
    assert "device-a refused: device-b lacks the 'prompt' capability there" in result.text
    assert not (_pad_of(server_a) / "received").exists()
    assert _staged(server_a) == []


@pytest.mark.asyncio
async def test_a_push_runs_the_senders_credential_check_and_the_sessions_confinement(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b, _host, _port = mesh
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("synthetic stand-in, not a credential\n")
    asked: list[str] = []
    serve = server_a._handlers["net_file_put"]  # noqa: SLF001
    monkeypatch.setitem(
        server_a._handlers,  # noqa: SLF001
        "net_file_put",
        lambda link, frame: (asked.append("put"), serve(link, frame))[1],
    )
    secret = await _call(server_b, tmp_path, _push_args(str(home / ".ssh" / "id_rsa")))
    assert secret.is_error and "credential" in secret.text, secret.text
    assert asked == [], "the sender refused before any dial"

    # A CONFINED session may only push what it may read: a file outside its root is refused
    # by the same grant `read` answers to, before the child is even spawned.
    jail = tmp_path / "jail"
    jail.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not in the jail")
    calls_before = len(argvs)
    confined = await _call(server_b, jail, _push_args(str(outside)), confinement_root=str(jail))
    assert confined.is_error and "confined" in confined.text, confined.text
    assert len(argvs) == calls_before, "no child was spawned for a refused path"
    inside = jail / "ok.txt"
    inside.write_text("inside the jail")
    monkeypatch.chdir(jail)
    allowed = await _call(server_b, jail, _push_args(str(inside)), confinement_root=str(jail))
    assert not allowed.is_error, allowed.text


@pytest.mark.asyncio
async def test_an_option_shaped_path_never_becomes_an_option_of_the_child(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    target = tmp_path / "planted.txt"
    result = await _call(server_b, tmp_path, _pull_args(f"--out={target}"))
    assert result.is_error, result.text
    assert "neither a scratchpad:// path nor an attachment" in result.text, result.text
    assert not target.exists(), "the operand was not parsed as --out"
    # …and the same for a push whose operand looks like an option.
    pushed = await _call(server_b, tmp_path, _push_args("--name=evil"))
    assert pushed.is_error, pushed.text
    assert "--name=evil" in pushed.text or "does not exist" in pushed.text, pushed.text


@pytest.mark.asyncio
async def test_a_pulled_name_that_the_pad_will_not_keep_is_reported_without_advice_to_a_person(
    mesh: Devices, argvs: list[list[str]], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    (_pad_of(server_a) / "sample.txt").write_text("not an archive, but named like one later")
    # A suffix the pad refuses on write: the owner serves it (no pad policy on a read), the
    # head node cannot keep it in ITS pad, and says so without the pad's agent-addressed tail.
    (_pad_of(server_a) / "bundle.zip").write_bytes(b"PK\x03\x04" + b"\0" * 64)
    result = await _call(server_b, tmp_path, _pull_args("scratchpad://bundle.zip"))
    assert not result.is_error, result.text
    assert "attachment:" in result.text, "the store handle is still reported"
    assert not (_caller_pad(server_b) / "pulled").exists()
    for advice in ("git worktree", "mktemp"):
        assert advice not in result.text, advice
    assert "not copied into this session's scratchpad" in result.text, result.text
