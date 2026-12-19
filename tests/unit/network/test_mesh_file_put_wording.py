"""S2 of mesh file transfer, round-1 remediation: what a PERSON reads, and two small guards.

``test_mesh_file_put.py`` and ``test_mesh_file_put_guards.py`` pin behaviour. These cells pin
the SENTENCES a person pushing a file reads (the review found the size limit unstated, the
pad's agent-facing advice forwarded to a person, "zip it" advice that led into a second
refusal, and a receipt with no session id or next step) plus the crash sweep, the landing
log line and the boolean-size refusal.

Each sentence is asserted whole, not just for the absence of a bad word: a copy edit should
fail a cell and be a decision. Everything drives the real CLI handler over the two-relay
loopback rig, or a raw ``net_file_put`` frame where the RECEIVER's own answer is the point.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import scratchpad
from local_operator.network import cli as net_cli
from local_operator.network import files
from tests.unit.network.test_mesh_file_put import (  # noqa: F401 — fixtures + helpers by import
    PEER,
    SESSION,
    Devices,
    _args,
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
from tests.unit.network.test_mesh_file_put_guards import _ask, _begin, _detail
from tests.unit.network.test_relay_e2e import _pair_settled


@pytest.fixture()
def mesh(pair: Devices, monkeypatch: pytest.MonkeyPatch) -> Devices:  # noqa: F811
    """A owns SESSION; B is a DRIVE-role member of A's network (``prompt``)."""
    _pair_settled(pair, monkeypatch, role="drive")
    _owned_session(pair[0])
    return pair


#: What an AGENT is told to do with an oversized or refused file. A person pushing a file has
#: no worktree to cut and no ``mktemp`` to run, and "zip it" walks them into the pad's
#: archive-suffix refusal.
AGENT_ADVICE = ("mktemp", "worktree", "TMPDIR", "compress", "[scratch]")


def _no_agent_advice(sentence: str) -> None:
    for word in AGENT_ADVICE:
        assert word not in sentence, f"{word!r} in {sentence!r}"
    # ``.zip`` is the NAME of what is refused; advice to zip something is the defect.
    assert "zip" not in sentence.replace(".zip", ""), sentence


def _push_text(
    capsys: pytest.CaptureFixture[str],
    source: Path | str,
    *,
    name: str | None = None,
    session: str = SESSION,
) -> tuple[int, list[str]]:
    """``lop network files push`` in its human (non ``--json``) mode: the stdout lines."""
    capsys.readouterr()
    args = _args(source, name=name, session=session)
    args.json = False
    rc = net_cli.main(args)
    return rc, capsys.readouterr().out.splitlines()


# ---------------------------------------------------------------------------
# D1: the real size limit is stated, and the sender says so before it dials
# ---------------------------------------------------------------------------


def test_a_file_over_the_pads_ceiling_is_refused_by_the_sender_before_any_dial(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server_a, server_b, _host, _port = mesh
    frames: list[dict[str, Any]] = []
    serve = server_a._handlers["net_file_put"]  # noqa: SLF001
    monkeypatch.setitem(
        server_a._handlers,  # noqa: SLF001
        "net_file_put",
        lambda link, frame: (frames.append(frame), serve(link, frame))[1],
    )
    monkeypatch.setattr(
        server_b, "_ensure_link", lambda device_id: pytest.fail("dialled for an oversized file")
    )
    # The REAL ceiling, with a sparse file that is never read (the check is on its size).
    big = tmp_path / "src" / "scan33.png"
    big.parent.mkdir()
    with big.open("wb") as handle:
        handle.truncate(33 * 1024 * 1024)
    rc, refused = _push(capsys, big)
    assert rc == 1 and refused["code"] == "too_large", refused
    assert refused["message"] == (
        f"{big} is 33.0 MiB; a session's scratchpad takes files up to 32.0 MiB. "
        "Make it smaller or split it, then push again"
    )
    _no_agent_advice(refused["message"])
    assert "256" not in refused["message"], "the transport's internal bound was shown as the limit"
    # The ceiling is the PAD's constant, read at call time, not a second number.
    monkeypatch.setattr(scratchpad, "SCRATCHPAD_MAX_WRITE_BYTES", 2048)
    small = _src(tmp_path, "notes.txt", b"n" * 4096)
    rc, refused = _push(capsys, small)
    assert rc == 1 and refused["code"] == "too_large", refused
    assert refused["message"] == (
        f"{small} is 4.0 KiB; a session's scratchpad takes files up to 2.0 KiB. "
        "Make it smaller or split it, then push again"
    )
    assert frames == [], f"the owner received {len(frames)} frame(s) for a sender-refused file"
    assert _outgoing(server_b) == [] and _staged(server_a) == []


def test_the_receiver_stays_authoritative_for_the_size_and_says_it_in_plain_units(
    mesh: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, _server_b, _host, _port = mesh
    monkeypatch.setattr(scratchpad, "SCRATCHPAD_MAX_WRITE_BYTES", 2048)
    refused = _begin(mesh, b"r" * 4096)
    assert refused.get("code") == "pad_refused", refused
    assert refused["message"] == (
        "the file is 4.0 KiB; a session's scratchpad takes files up to 2.0 KiB. "
        "Make it smaller or split it, then push again"
    )
    _no_agent_advice(str(refused["message"]))
    assert not re.search(r"\d{4,} bytes", str(refused["message"])), "raw byte counts in a sentence"
    assert _staged(server_a) == [] and not _received(server_a).exists()
    # Past the transport's own bound the sentence is the same, with no number to learn.
    monkeypatch.setattr(scratchpad, "SCRATCHPAD_MAX_WRITE_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(files, "FILE_MAX_BYTES", 3000)
    refused = _begin(mesh, b"r" * 4096)
    assert refused.get("code") == "too_large", refused
    assert refused["message"] == (
        "the file is 4.0 KiB, which is more than one push can carry. "
        "Make it smaller or split it, then push again"
    )
    _no_agent_advice(str(refused["message"]))


def test_the_sender_backstop_for_the_transport_bound_names_no_number(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _server_a, _server_b, _host, _port = mesh
    monkeypatch.setattr(files, "FILE_MAX_BYTES", 3)
    source = _src(tmp_path, "big.txt", b"12345")
    rc, refused = _push(capsys, source)
    assert rc == 1 and refused["code"] == "too_large", refused
    assert refused["message"] == (
        f"{source} is 5 bytes, which is more than one push can carry. "
        "Make it smaller or split it, then push again"
    )
    _no_agent_advice(refused["message"])


def test_the_help_states_the_pads_ceiling_and_what_it_refuses_and_is_wrapped() -> None:
    parser = argparse.ArgumentParser(prog="lop")
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    pull_help = _help(parser, "pull")
    push_help = _help(parser, "push")
    ceiling = scratchpad.scratchpad_size_text(scratchpad.SCRATCHPAD_MAX_WRITE_BYTES)
    assert ceiling == "32 MiB"
    assert f"Up to {ceiling} per file." in push_help
    for kind in (".zip", ".exe", ".pt"):
        assert kind in push_help, kind
    assert not re.search(r"\b256\b", push_help), "the transport bound is not a limit to teach"
    # Hard-wrapped (the formatter does not wrap): no line a terminal would cut.
    assert max(len(line) for line in push_help.splitlines()) <= 80, push_help
    assert "'report (1).txt'" in push_help and "'name (1)'" not in push_help
    # Its own epilog: the push example and what to do next, not the pull page's.
    assert "lop network files push laptop 9f3ac1e0b7d2 ./design.png" in push_help
    assert '"read scratchpad://received/design.png"' in push_help
    assert "A scratchpad:// path or attachment:<id> is what that session reports" not in push_help
    assert "files pull laptop" not in push_help
    # ...and the pull page still has the pull epilog (this commit does not touch it).
    assert "A scratchpad:// path or attachment:<id> is what that session reports" in " ".join(
        pull_help.split()
    )


def _help(parser: argparse.ArgumentParser, verb: str) -> str:
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit):
        parser.parse_args(["network", "files", verb, "--help"])
    return buffer.getvalue()


def test_the_network_help_row_for_files_names_both_directions() -> None:
    import contextlib
    import io

    parser = argparse.ArgumentParser(prog="lop")
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit):
        parser.parse_args(["network", "--help"])
    # Whitespace-normalised: argparse wraps the row to the terminal's width.
    assert "Copy files to and from sessions on other devices, verified" in " ".join(
        buffer.getvalue().split()
    )
    assert "S1 ships `pull` only" not in Path(net_cli.__file__).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# D2 / D3: pad refusals and the 75% note are sentences for a person, and no advice
# leads into a second refusal
# ---------------------------------------------------------------------------


def test_a_refused_suffix_reads_as_one_plain_sentence_with_a_next_step(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    rc, refused = _push(capsys, _src(tmp_path, "PHOTOS.ZIP", b"PK\x03\x04" + b"0" * 500))
    assert rc == 1 and refused["code"] == "pad_refused", refused
    assert refused["message"] == (
        "device-a refused: a session's scratchpad does not take .zip files (archives, programs "
        "and model files are turned away). If it is an archive, unpack it and push the files "
        "inside, one at a time"
    )
    assert refused["message"].count(PEER) == 1, "the device name is said twice"
    _no_agent_advice(refused["message"])
    rc, refused = _push(capsys, _src(tmp_path, "bundle.tar.gz", b"\x1f\x8b" + b"0" * 500))
    assert "does not take .tar.gz files" in refused["message"], refused
    assert _staged(server_a) == [] and _store_blobs(server_a) == [] and _outgoing(server_b) == []


def test_a_pad_that_is_too_small_or_too_full_says_so_in_mib_and_what_to_do(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server_a, _server_b, _host, _port = mesh
    # The file alone is bigger than the whole pad can ever hold.
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 1024)
    rc, refused = _push(capsys, _src(tmp_path, "big.txt", b"b" * 4096))
    assert rc == 1 and refused["code"] == "pad_refused", refused
    assert refused["message"] == (
        "device-a refused: the file is 4.0 KiB, more than a session's scratchpad can hold in "
        "total (1.0 KiB). Make it smaller or split it, then push again"
    )
    _no_agent_advice(refused["message"])
    assert refused["message"].count(PEER) == 1
    # The pad has room for the file in principle but not now: a file the session wrote.
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 10 * 1024)
    (_pad(server_a)).mkdir(parents=True, exist_ok=True)
    (_pad(server_a) / "notes.txt").write_bytes(b"n" * 8000)
    rc, refused = _push(capsys, _src(tmp_path, "more.txt", b"m" * 4096))
    assert rc == 1 and refused["code"] == "pad_refused", refused
    assert re.fullmatch(
        r"device-a refused: that session's scratchpad is too full to take this file "
        r"\(\d+(\.\d)? (bytes|KiB) of 10\.0 KiB used\), so nothing was saved\. "
        r"Ask the session to delete files it no longer needs, then push again",
        refused["message"],
    ), refused["message"]
    _no_agent_advice(refused["message"])
    assert refused["message"].count(PEER) == 1
    assert _staged(server_a) == [] and not _received(server_a).exists()


def test_a_pad_holding_too_many_entries_says_so_without_the_pads_agent_advice(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server_a, _server_b, _host, _port = mesh
    _pad(server_a).mkdir(parents=True, exist_ok=True)
    for index in range(6):
        (_pad(server_a) / f"f{index}.txt").write_bytes(b"x")
    monkeypatch.setattr(scratchpad, "SCRATCHPAD_BUDGET_SCAN_ENTRIES", 3)
    rc, refused = _push(capsys, _src(tmp_path, "one.txt", b"one"))
    assert rc == 1 and refused["code"] == "pad_refused", refused
    assert refused["message"] == (
        "device-a refused: that session's scratchpad already holds more than 3 files, so "
        "nothing was saved. Ask the session to delete files it no longer needs, then push again"
    )
    _no_agent_advice(refused["message"])


@pytest.mark.parametrize("human", [False, True])
def test_the_75_percent_note_on_a_receipt_carries_the_figure_and_no_agent_advice(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    human: bool,
) -> None:
    _server_a, _server_b, _host, _port = mesh
    # A 16 KiB pad and a 13,000-byte file: the push carries it across 75% (to 79%).
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 16 * 1024)
    source = _src(tmp_path, "heavy.txt", b"h" * 13000)
    note = "note: that session's scratchpad is now 79% full"
    if human:
        rc, lines = _push_text(capsys, source)
        assert rc == 0, lines
        # After the saved-in line, before the next-step line.
        assert lines[2] == note and lines[-1].startswith("next: tell the session"), lines
        _no_agent_advice("\n".join(lines))
    else:
        rc, receipt = _push(capsys, source)
        assert rc == 0, receipt
        assert receipt["warning"] == note, receipt
        _no_agent_advice(receipt["warning"])


def test_the_unreadable_note_still_yields_a_plain_sentence() -> None:
    from local_operator.network.file_put import _PutService

    assert _PutService._pad_note(
        "[scratch] The pad is 76% full (1 left) — remove it"
    ) == (  # noqa: SLF001
        "note: that session's scratchpad is now 76% full"
    )
    assert _PutService._pad_note("something this build cannot read") == (  # noqa: SLF001
        "note: that session's scratchpad is getting full"
    )


def test_a_folder_or_pipe_is_not_advised_to_be_zipped(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _server_a, server_b, _host, _port = mesh
    monkeypatch.setattr(
        server_b, "_ensure_link", lambda device_id: pytest.fail("dialled for a local refusal")
    )
    folder = tmp_path / "src"
    folder.mkdir()
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    for source in (folder, pipe):
        rc, refused = _push(capsys, source)
        assert rc == 1 and refused["code"] == "not_a_file", refused
        assert refused["message"] == (
            f"{source} is a folder or a special file, not a plain file; push the files inside "
            "it one at a time"
        )
        _no_agent_advice(refused["message"])


def test_a_dangling_link_reads_as_a_missing_path(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _server_a, server_b, _host, _port = mesh
    monkeypatch.setattr(
        server_b, "_ensure_link", lambda device_id: pytest.fail("dialled for a local refusal")
    )
    dangling = tmp_path / "latest.png"
    dangling.symlink_to(tmp_path / "gone.png")
    rc, refused = _push(capsys, dangling)
    assert rc == 1 and refused["code"] == "source_missing", refused
    assert refused["message"] == (
        f"{dangling} does not exist (it is a link to a file that is gone)"
    )
    rc, refused = _push(capsys, tmp_path / "never.png")
    assert refused["message"] == f"{tmp_path / 'never.png'} does not exist"


def test_a_tampered_push_says_what_to_do_and_does_not_print_a_digest(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _server_a, _server_b, _host, _port = mesh
    real_read = files._read_span  # noqa: SLF001

    def flipped(fd: int, offset: int, limit: int) -> bytes:
        span = real_read(fd, offset, limit)
        if offset == 0:
            return span[:10] + bytes([span[10] ^ 0x01]) + span[11:]
        return span

    monkeypatch.setattr(files, "_read_span", flipped)
    rc, refused = _push(capsys, _src(tmp_path, "frame.bin.dat", os.urandom(4096)))
    assert rc == 1 and refused["code"] == "integrity_failed", refused
    assert refused["message"] == (
        "the copy device-a received did not match the file you sent, so nothing was saved "
        "there. Push again; if it keeps happening, the file may be changing while it is sent, "
        "or the connection is damaging data"
    )
    assert "sha256" not in refused["message"] and not re.search(r"[0-9a-f]{32}", refused["message"])


# ---------------------------------------------------------------------------
# D4 / D5 / N1 / N3: the receipt
# ---------------------------------------------------------------------------


def test_the_receipt_names_the_session_and_the_runnable_next_step(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    source = _src(tmp_path, "frame.png", b"\x89PNG" + os.urandom(2000))
    rc, lines = _push_text(capsys, source)
    assert rc == 0, lines
    assert len(lines) == 3, lines
    assert re.fullmatch(
        r"pushed frame\.png to device-a: 2\.0 KiB \(2004 bytes\), sha256:[0-9a-f]{64}, verified",
        lines[0],
    ), lines[0]
    assert re.fullmatch(
        rf"saved in session {SESSION} as scratchpad://received/frame\.png, and in device-a's "
        r"attachment store as attachment:[0-9a-f]{32}",
        lines[1],
    ), lines[1]
    assert lines[2] == (
        "next: tell the session, e.g. lop network sessions --peer device-a "
        f'--send {SESSION} "read scratchpad://received/frame.png"'
    )
    # The line RUNS: the real parser reads it as a send of exactly that text to that session.
    parser = argparse.ArgumentParser(prog="lop")
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    argv = shlex.split(lines[2].removeprefix("next: tell the session, e.g. "))
    assert argv[:2] == ["lop", "network"]
    parsed = parser.parse_args(argv[1:])
    assert parsed.send == SESSION and parsed.peer == PEER
    assert parsed.text == ["read scratchpad://received/frame.png"], parsed.text


def test_a_name_with_awkward_characters_is_shown_readably_and_quoted_safely(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc, lines = _push_text(capsys, _src(tmp_path, "plain.txt", b"cafe"), name="café notes.txt")
    assert rc == 0, lines
    assert "as scratchpad://received/café notes.txt, and in" in lines[1], lines[1]
    assert "%C3%A9" not in "\n".join(lines)
    parser = argparse.ArgumentParser(prog="lop")
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    argv = shlex.split(lines[-1].removeprefix("next: tell the session, e.g. "))
    assert parser.parse_args(argv[1:]).text == ["read scratchpad://received/café notes.txt"]
    # A name the pad's parser would read differently stays percent-encoded, and a message
    # with a shell-special character is single-quoted whole instead of double-quoted.
    rc, lines = _push_text(capsys, _src(tmp_path, "q.txt", b"q"), name="Q3 $report #2.txt")
    assert rc == 0, lines
    assert "scratchpad://received/Q3 $report %232.txt" in lines[1], lines[1]
    assert lines[-1].endswith("'read scratchpad://received/Q3 $report %232.txt'"), lines[-1]
    argv = shlex.split(lines[-1].removeprefix("next: tell the session, e.g. "))
    assert parser.parse_args(argv[1:]).text == ["read scratchpad://received/Q3 $report %232.txt"]


def test_a_collision_is_explained_second_and_counts_the_files_that_were_there(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    source = _src(tmp_path, "report.txt", b"v1")
    _rc, first = _push_text(capsys, source)
    assert len(first) == 3 and "report" in first[0] and not first[1].startswith("saved as"), first
    source.write_bytes(b"v2")
    rc, second = _push_text(capsys, source)
    assert rc == 0, second
    assert second[0].startswith("pushed report.txt to device-a: 2 bytes, sha256:"), second[0]
    assert second[1] == (
        "saved as 'report (1).txt' because report.txt was already there; nothing was replaced"
    ), second
    assert second[2].startswith(
        f"saved in session {SESSION} as scratchpad://received/report (1).txt"
    )
    source.write_bytes(b"v3")
    _rc, third = _push_text(capsys, source)
    assert third[1] == (
        "saved as 'report (2).txt' because report.txt and report (1).txt were already there; "
        "nothing was replaced"
    ), third
    source.write_bytes(b"v4")
    _rc, fourth = _push_text(capsys, source)
    assert fourth[1] == (
        "saved as 'report (3).txt' because report.txt and 2 numbered copies of it were "
        "already there; nothing was replaced"
    ), fourth
    assert "kept both" not in "\n".join(first + second + third + fourth)


def test_a_tiny_file_is_not_called_1_bytes_or_repeated_in_brackets(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc, one = _push_text(capsys, _src(tmp_path, "one.txt", b"1"))
    assert rc == 0 and one[0].startswith("pushed one.txt to device-a: 1 byte, sha256:"), one
    rc, six = _push_text(capsys, _src(tmp_path, "six.txt", b"sixsix"))
    assert rc == 0 and six[0].startswith("pushed six.txt to device-a: 6 bytes, sha256:"), six
    assert "(1 bytes)" not in one[0] and "(6 bytes)" not in six[0]


# ---------------------------------------------------------------------------
# N2 / N4: names and the empty session argument
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad", "sentence"),
    [
        (
            "a/b",
            "'a/b' has a folder in it. Give --name a plain file name such as 'b'; pushed files "
            "are always filed under received/",
        ),
        (
            "a\\b",
            "'a\\b' has a folder in it. Give --name a plain file name such as 'b'; pushed files "
            "are always filed under received/",
        ),
        (
            "a/",
            "'a/' has a folder in it. Give --name a plain file name; pushed files are always "
            "filed under received/",
        ),
        (
            "tab\there.txt",
            "'tab\\there.txt' contains a control or invisible character",
        ),
        (
            ".bashrc",
            "'.bashrc' starts with '.', and a session's scratchpad does not list or read "
            "dotfiles; pass --name to give it another name",
        ),
    ],
)
def test_a_bad_name_is_explained_without_jargon_or_a_doubled_backslash(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    bad: str,
    sentence: str,
) -> None:
    rc, refused = _push(capsys, _src(tmp_path, "ok.txt", b"hello push"), name=bad)
    assert rc == 1 and refused["code"] == "bad_name", refused
    assert refused["message"] == sentence
    assert "basename" not in refused["message"] and "\\\\" not in refused["message"]


def test_an_empty_session_argument_says_how_to_find_one(
    mesh: Devices, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = mesh
    rc, refused = _push(capsys, _src(tmp_path, "ok.txt", b"hello push"), session="")
    assert rc == 1 and refused["code"] == "bad_request", refused
    assert refused["message"] == (
        "name the session to push into (see `lop network sessions --peer device-a`)"
    )
    assert "a file push names" not in refused["message"]
    assert _outgoing(server_b) == [] and _staged(server_a) == []


# ---------------------------------------------------------------------------
# MINOR-3: the crash sweep, MINOR-4: who pushed what, NIT: a boolean is not a size
# ---------------------------------------------------------------------------


def test_begin_sweeps_only_old_landing_stages_in_that_sessions_received_folder(
    mesh: Devices, tmp_path: Path
) -> None:
    server_a, _server_b, _host, _port = mesh
    received = _received(server_a)
    received.mkdir(parents=True)
    old = time.time() - files.PART_MAX_AGE_S - 3600
    stale = received / ".0123456789abcdef.4242.deadbeef.put"
    fresh = received / ".fedcba9876543210.4242.cafef00d.put"
    # Everything that must SURVIVE: other hidden files, files a session wrote, a directory
    # and a link that happen to carry the stage's name, an old non-stage ``.put`` file.
    lookalike_dir = received / ".1111111111111111.1.aaaaaaaa.put"
    link_target = tmp_path / "outside.txt"
    link_target.write_bytes(b"outside the pad")
    lookalike_link = received / ".2222222222222222.2.bbbbbbbb.put"
    keep_hidden = received / ".notes.put"
    keep_file = received / "report.txt"
    stale.write_bytes(b"x" * 5000)
    fresh.write_bytes(b"y")
    lookalike_dir.mkdir()
    (lookalike_dir / "inner.txt").write_bytes(b"inner")
    lookalike_link.symlink_to(link_target)
    keep_hidden.write_bytes(b"h")
    keep_file.write_bytes(b"r")
    for path in (stale, lookalike_dir, keep_hidden, keep_file):
        os.utime(path, (old, old))
    os.utime(lookalike_link, (old, old), follow_symlinks=False)

    began = _detail(_begin(mesh, b"sweep trigger"))
    assert began["transfer_id"]
    assert not stale.exists(), "a day-old landing stage a crash left was not swept"
    assert fresh.exists(), "a fresh stage (a landing in progress) was swept"
    assert (lookalike_dir / "inner.txt").read_bytes() == b"inner"
    assert lookalike_link.is_symlink() and link_target.read_bytes() == b"outside the pad"
    assert keep_hidden.exists() and keep_file.read_bytes() == b"r"


def test_the_sweep_frees_the_pad_budget_a_crash_stage_was_holding(
    mesh: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, _server_b, _host, _port = mesh
    received = _received(server_a)
    received.mkdir(parents=True)
    stale = received / ".0123456789abcdef.4242.deadbeef.put"
    stale.write_bytes(b"x" * 9000)
    old = time.time() - files.PART_MAX_AGE_S - 3600
    os.utime(stale, (old, old))
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 16 * 1024)
    # 9000 bytes held by the stage (a 12 KiB allocation) plus this 6000 would not fit.
    began = _begin(mesh, b"p" * 6000)
    assert began.get("op") == "ack", began
    assert not stale.exists()


def test_a_landing_logs_who_pushed_what_without_a_path_or_a_secret(
    mesh: Devices,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    server_a, server_b, _host, _port = mesh
    payload = b"who pushed this"
    with caplog.at_level(logging.INFO, logger="local_operator.network.file_put"):
        rc, receipt = _push(capsys, _src(tmp_path, "who.txt", payload), name="who (me).txt")
    assert rc == 0, receipt
    landed = [r.getMessage() for r in caplog.records if "filed" in r.getMessage()]
    assert landed == [
        f"file push: device {server_b.identity.device_id} filed who (me).txt in session "
        f"{SESSION} ({len(payload)} bytes, {receipt['sha256'][:19]})"
    ], landed
    for line in landed:
        assert str(server_a.root) not in line and str(tmp_path) not in line, line


def test_a_boolean_is_not_accepted_as_the_announced_size(mesh: Devices) -> None:
    server_a, _server_b, _host, _port = mesh
    refused = _ask(
        mesh,
        phase="begin",
        name="a.txt",
        bytes=True,
        sha256="sha256:" + "0" * 64,
        mime="text/plain",
    )
    assert refused.get("op") == "error" and refused.get("code") == "bad_request", refused
    assert refused["message"] == "a file push announces the file's size in bytes"
    assert _staged(server_a) == [] and not _received(server_a).exists()
