"""``lop network sessions --send/--steer/--slash`` over a real pair of relays.

WHY A SUBPROCESS CELL, next to the faked-viewer tests in
``test_sessions_pilot.py``: those pin this verb's OWN decisions before a frame is
written, and a fake viewer cannot answer the two questions that matter most about
the verb — does a turn actually reach a conversation on the other device, and is
a device that may not do it refused with the peer's own sentence? Both are
properties of the wire and of the peer's authoriser, so this file drives the real
entry point against a real relay pair.

WHAT IT DOES NOT DUPLICATE. The pilot matrix over two real relays —
prompt/steer/rename/goal/model/stop landing on the peer's runtime — is
``test_remote_viewer.py``'s subject, and the frame-level capability gate is
``test_stream_op_gate.py``'s. These cells are the CLI's half of the same claims:
the flags reach that seam, and the refusals arrive as something a person (and a
script) can act on.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import store as network_store
from tests.unit.network.test_relay_e2e import devices  # noqa: F401 — fixtures
from tests.unit.network.test_session_plane import (
    Devices,
    _create_named_session_on_a_real_peer,
)

#: How long one CLI run gets: the child imports the whole application and, for a
#: prompt, waits for a turn on the peer.
RUN_TIMEOUT_S = 90.0


@pytest.fixture()
def peer_pair(request: pytest.FixtureRequest) -> Devices:
    pair: Devices = request.getfixturevalue("devices")
    return pair


def _run_cli(root: Path, home: Path, *args: str) -> tuple[int | None, str, str]:
    """Run ``lop network …`` as a user would, and reap it.

    The environment is built from scratch (``test_remote_resume_cli``'s rule):
    ``LOP_*`` decides what a child runtime IS and ``CMUX_*`` names the operator's
    real workspaces, so an inherited value would make this cell measure the
    session that started it.
    """
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(root),
        "TERM": "xterm-256color",
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "local_operator.cli", "network", *args],
        env=env,
        cwd=str(home),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = process.communicate(timeout=RUN_TIMEOUT_S)
        return process.returncode, out, err
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        out, err = process.communicate()
        return None, out or "", err or ""


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "shell-home"
    home.mkdir(exist_ok=True)
    return home


def _user_texts(created: Any) -> list[str]:
    """Every user message the OWNER's transcript journalled, in order.

    The content is a list of blocks (``[{"text": …}]``), so it is dumped rather
    than stringified: ``str()`` renders the Python repr and a substring search
    against it then depends on the quoting, which is how a cell comes to pass for
    the wrong reason.
    """
    texts = []
    for entry in created.owner.transcript_entries():
        payload = entry.get("payload") or {}
        if payload.get("role") == "user":
            texts.append(json.dumps(payload.get("content")))
    return texts


def _said(created: Any, needle: str) -> bool:
    """Whether the OWNER's transcript holds ``needle`` in any user turn."""
    return any(needle in row for row in _user_texts(created))


async def _journals(created: Any, needle: str, timeout_s: float = 30.0) -> bool:
    """Whether the OWNER's journal holds ``needle``, waiting out the flush.

    ADMISSION IS NOT COMPLETION: a receipt that carries a ``request`` gets a turn
    started on the peer, and the journal line for that turn lands a moment AFTER
    the receipt comes back — while a read that lands inside the write raises rather
    than answering (CI saw ``JSONDecodeError`` at char 202 on exactly this cell).
    Both are timing, so the question is polled, and a malformed read is retried
    instead of reported as an answer.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        try:
            if await asyncio.to_thread(_said, created, needle):
                return True
        except ValueError:  # a partially flushed journal line: not an answer yet
            pass
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_a_follow_up_turn_reaches_the_peer_from_a_shell(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The act the whole flag exists for: a turn into a conversation that is
    ALREADY there, driven from a shell rather than from the TUI that could
    already do it."""
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-cli",
        prompt="first turn",
    )
    try:
        root_a = created.server_a.root
        # A REAL DEVICE HAS A CONFIGURED PROVIDER and the CLI refuses to boot
        # without one, before any factory runs — without this the cell would
        # measure the "not configured" banner instead of the verb.
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        assert _said(created, "first turn"), _user_texts(created)

        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--send",
            created.session_id,
            # FLAGS COME BEFORE THE PAYLOAD: the text is an argparse REMAINDER, so
            # a flag written after it is delivered as part of the prompt.
            "second turn from the shell",
        )
        assert code == 0, (code, out, err)
        payload = json.loads(out)
        assert payload["ok"] is True, payload
        assert payload["outcome"] == "finished", payload
        assert payload["session_id"] == created.session_id
        # THE OWNER RAN IT: the peer's own journal holds the turn the shell sent,
        # which is the claim a local-shadow implementation would fail.
        assert await asyncio.to_thread(_said, created, "second turn from the shell"), _user_texts(
            created
        )
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_device_without_the_prompt_capability_is_refused_in_words(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The adversarial half: a remote prompt is a remote execution path, and a peer
    that may not take one must say WHICH device and WHICH capability."""
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-caps",
        prompt="",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        # The revoke is written straight into the PEER's own record, on A's row
        # there, because THAT is the authoriser which decides whether A's frames
        # may reach B's session. The product's own route to it is
        # `lop network member revoke`, which needs the device to be admin — B joins
        # this fixture's network as ``drive``, and pairing it as admin to reach the
        # granting verb would make this cell about the inviter's roles rather than
        # about the refusal under test. The granting verb's own round trip and its
        # audit rows are `test_member_caps.py`'s subject; what is pinned here is
        # what a device that lost the capability is TOLD.
        server_b = created.server_b
        record = network_store.list_networks(server_b.root)[0]
        a_device_id = created.server_a.identity.device_id
        with network_store.mutate(record.network_id, server_b.root) as fresh:
            member = fresh.member(a_device_id)
            assert member is not None, "the peer holds no row for this device"
            assert "prompt" in member.capabilities, member.capabilities
            member.capabilities = [cap for cap in member.capabilities if cap != "prompt"]
            network_store.save(fresh, server_b.root)
        reloaded = network_store.load(record.network_id, server_b.root).member(a_device_id)
        assert reloaded is not None
        assert "prompt" not in reloaded.capabilities

        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--send",
            created.session_id,
            "you may not take this",
            "--json",
        )
        assert code == 1, (code, out, err)
        # THE PEER'S OWN SENTENCE, and it names the device and the capability —
        # 'it does not hold the prompt capability' is what tells a person whether
        # to grant something or to go elsewhere.
        combined = out + err
        assert "capability" in combined, combined
        assert "device-b" in combined or "device-a" in combined, combined
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_an_unreachable_peer_fails_fast_and_truthfully(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A peer that is down is a `doctor` question, not a hang and not a success."""
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-gone",
        prompt="",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        # The peer stops answering; A's own relay is still up, so the failure has
        # to come from the DIAL rather than from anything local.
        created.server_b.stop()
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--send",
            created.session_id,
            "anyone there?",
            "--json",
        )
        assert code == 1, (code, out, err)
        # NOT a hang, NOT an empty answer, and NOT the transport's own words: the
        # DEVICE is named as the component that failed, with the command that
        # diagnoses it. WHICH RUNG NOTICES IS A RACE — the reachability read can
        # refuse before any viewer is opened when its cached row already knows, and
        # the dial's own bind rung answers when the row was still fresh — so what
        # this cell pins is the CODE both rungs agree on, which is what a script
        # branches on (round 1, MINOR-4: a dial that produced no stream is the
        # device, and the guide's `session_unreachable` row moved to say so).
        assert '"code": "peer_unreachable"' in out, (out, err)
        combined = out + err
        assert "unreachable" in combined.lower(), combined
        assert "doctor" in combined, combined
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_flag_shaped_prompt_reaches_the_peers_journal_whole(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-1 MAJOR-1, through the REAL entry point over a real relay pair.

    ``--name`` is an option THIS subcommand declares, so the old parse consumed it
    as one: the owner ran a turn on ``check the`` and the command exited 0. The
    peer's own journal is what settles it — the words are in the record of the
    device that ran the turn, not in anything this side printed.
    """
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-argv",
        prompt="",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--send",
            created.session_id,
            "check",
            "the",
            "--name",
            "field",
        )
        assert code == 0, (code, out, err)
        payload = json.loads(out)
        assert payload["outcome"] == "finished", payload
        assert await asyncio.to_thread(_said, created, "check the --name field"), _user_texts(
            created
        )
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_success_receipt_names_the_device_the_turn_ran_on(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """QA round 1, Q1, over a real relay pair: a wrong ``--peer`` still runs the turn
    (the session id is what ROUTES it), and the receipt says which device that was
    instead of echoing the caller's string back as though it were the answer.

    Both halves matter: the device named is the one the turn LANDED on — its own
    journal has the text below — and the caller's word is kept beside it so the
    mistake is visible rather than silently corrected.
    """
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-named",
        prompt="",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "no-such-device",
            "--send",
            created.session_id,
            "name check",
        )
        assert code == 0, (code, out, err)
        payload = json.loads(out)
        assert payload["peer"] == "device-b", payload
        assert payload["peer_named"] == "no-such-device", payload
        assert await _journals(created, "name check"), _user_texts(created)
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_goal_slash_from_the_shell_runs_its_request_on_the_peer(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round-1 MAJOR-2, end to end: an ACTION-carrying receipt runs on the device
    that owns the conversation.

    ``/goal``, ``/agent`` and ``/team`` answer with a receipt whose ``request`` the
    owner submits ITSELF — unless the client declared that it renders that
    receipt, which is what the attached vocabulary means and what this verb used to
    declare by default. A one-shot viewer that declares nothing gets the turn run
    over there, and the peer's journal is where that shows.
    """
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-goal",
        prompt="",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--slash",
            created.session_id,
            "/goal wire the mesh end to end",
        )
        assert code == 0, (code, out, err)
        payload = json.loads(out)
        assert payload["ok"] is True, payload
        # THE RECEIPT IS THE OWNER'S, and so is the turn it asked for: the request
        # is in the peer's journal, which a declaring viewer suppresses.
        assert await _journals(created, "wire the mesh end to end"), _user_texts(created)
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_conversation_name_reaches_the_peer_over_a_real_pair(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """§3B, over the wire: `--send <name>` resolves against the peer's OWN rows.

    The id-or-name read is the part no fake can prove end to end — the rows come
    from a real fan-out, and the name the selector matches is the one the OWNER
    published for its session. What the receipt must carry is the resolved id,
    and what the peer's journal must hold is the turn.
    """
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-by-name",
        prompt="first turn",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--send",
            "pilot-by-name",
            "second turn by name",
        )
        assert code == 0, (code, out, err)
        payload = json.loads(out)
        assert payload["ok"] is True, payload
        assert payload["outcome"] == "finished", payload
        assert (
            payload["session_id"] == created.session_id
        ), "the receipt names the session the NAME resolved to"
        assert await asyncio.to_thread(_said, created, "second turn by name"), _user_texts(created)
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_peek_reads_a_live_tail_over_a_real_pair(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """§3C, over the wire: the tail window, resolved by name, served by the owner.

    A read with no fake in the path: the viewer is the real one, the rows come
    from the owner's synced display window over the real protocol, and the
    conversation's own words are what prove the window is the CONVERSATION's
    rather than an empty frame this side guessed at.
    """
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-peek",
        prompt="first turn",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--peek",
            "pilot-peek",
            "--steps",
            "5",
        )
        assert code == 0, (code, out, err)
        payload = json.loads(out)
        assert payload["ok"] is True and payload["verb"] == "peek", payload
        assert payload["session_id"] == created.session_id, payload
        assert payload["rows"], "the owner served no rows for a conversation with a turn"
        said = "\n".join(row["text"] for row in payload["rows"])
        assert "first turn" in said, payload
        # A GENUINELY SHORT SESSION (review round 1, F1's negative control):
        # fewer rows exist than the 5 asked for and the owner names nothing
        # older, so the display rows are the answer — no journal fallback.
        assert payload["steps"] < 5 and payload["has_older"] is False, payload
        assert "display_fallback" not in payload and "source" not in payload, payload
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_live_tail_too_large_for_one_display_page_reads_over_a_real_pair(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Repro 2026-12-07 (Mac -> lop-remote-node-2), over the wire: a LIVE
    session whose newest message group exceeded one display page made the owner
    answer ``full_required`` and ``--peek --steps 2`` refused the whole tail as
    "the dial ... produced no session". Now the same CLI returns the window
    from the owner's journal, the large row clipped with its marker.

    THE VERDICT IS THE OWNER'S REAL ONE, at a lowered threshold: the in-process
    owner's ``history_window.display_window`` runs with a page budget a few
    bytes over its own 8 KiB frame reserve, so the newest group cannot ride and
    the real reader escalates to ``full_required`` exactly as an over-budget
    group does at the shipped 512 KiB. The viewer (a real CLI subprocess) and
    both relays are unmodified."""
    from local_operator.session import history_window

    real_window = history_window.display_window

    def _tiny_pages(*args: Any, **kwargs: Any) -> Any:
        return real_window(*args, **{**kwargs, "max_wire_bytes": 8192 + 64})

    big = "BIG-HEAD " + "p" * 700_000 + " BIG-TAIL"
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="huge-peek",
        prompt=big,
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        assert await _journals(created, "BIG-TAIL"), "the owner never journalled the turn"
        monkeypatch.setattr(history_window, "display_window", _tiny_pages)
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--peek",
            "huge-peek",
            "--steps",
            "2",
        )
        assert code == 0, (code, out[:2000], err[-2000:])
        payload = json.loads(out)
        assert payload["source"] == "journal" and payload["mode"] == "tail", payload
        assert payload["display_fallback"] == "display_too_large", payload
        steps = payload["window"]["steps"]
        assert [step["kind"] for step in steps] == ["user", "assistant"], steps
        assert steps[0]["body"].startswith("BIG-HEAD") and steps[0]["body"].endswith("BIG-TAIL")
        assert "chars elided" in steps[0]["body"] and len(steps[0]["body"]) < 700
        assert payload["note"].startswith("The live display page was too large"), payload
        assert len(out) < 20_000, len(out)
        print(json.dumps(payload)[:1500])
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_display_page_short_of_the_requested_steps_reads_the_journal_over_a_real_pair(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review round 1, F1, at the SHIPPED page budget (nothing patched): a 700 KB
    user turn and its reply. The display page takes the reply, then stops at the
    user group that does not fit — so ``--peek --steps 2`` answered ONE row with
    ``has_older: false`` and no word of the other. Now the short window, with
    older history named by the owner's cursor, is served from the owner's
    journal: both rows, the large one clipped with its marker, and a reason a
    script can tell apart from the size verdict's."""
    big = "BIG-HEAD " + "p" * 700_000 + " BIG-TAIL"
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="short-peek",
        prompt=big,
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        assert await _journals(created, "BIG-TAIL"), "the owner never journalled the turn"
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--peek",
            "short-peek",
            "--steps",
            "2",
        )
        assert code == 0, (code, out[:2000], err[-2000:])
        payload = json.loads(out)
        assert payload["source"] == "journal" and payload["mode"] == "tail", payload
        assert payload["display_fallback"] == "display_window_short", payload
        steps = payload["window"]["steps"]
        assert [step["kind"] for step in steps] == ["user", "assistant"], steps
        assert steps[0]["body"].startswith("BIG-HEAD") and steps[0]["body"].endswith("BIG-TAIL")
        assert "chars elided" in steps[0]["body"] and len(steps[0]["body"]) < 700
        assert payload["note"].startswith("The live display page was too large"), payload
        assert len(out) < 20_000, len(out)
        print(json.dumps(payload)[:1500])
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_journal_peek_reads_the_original_request_over_a_real_pair(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``net_session_peek`` over two real relays: both builds advertise
    ``session-peek-v1``, the owner's session-scope chokepoint admits the frame,
    the slow lane runs the local readers on B's journal, and A prints the
    window — ``--head`` (the original request) and ``--query`` (a search),
    neither of which the v1 display tail could serve."""
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="journal-peek",
        prompt="original request: audit the ledger",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--peek",
            "journal-peek",
            "--head",
            "1",
        )
        assert code == 0, (code, out, err)
        payload = json.loads(out)
        assert payload["source"] == "journal" and payload["mode"] == "head", payload
        assert payload["session_id"] == created.session_id, payload
        steps = payload["window"]["steps"]
        assert len(steps) == 1 and "original request: audit the ledger" in steps[0]["body"]

        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--peer",
            "device-b",
            "--peek",
            created.session_id,
            "--query=audit the ledger",
            "--steps",
            "1",
        )
        assert code == 0, (code, out, err)
        assert "around the match for 'audit the ledger'" in out and "← match" in out, out
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_journal_search_continues_older_with_its_cursor_over_a_real_pair(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#5064 review F3 over two real relays: with the owner's window cut to the
    rows AFTER the original request, ``--query`` misses and returns a cursor;
    the same query with ``--scan-before`` (forwarded because the owner
    advertises ``session-peek-scan-before-v1``) scans the bytes before it and
    finds the request. The CLI checks the span ends at the cursor."""
    from local_operator.session import peek

    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="cursor-peek",
        prompt="original request: reconcile ledger-5064",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        assert await _journals(created, "ledger-5064"), "the owner never journalled the turn"
        path = created.server_b.root / "sessions" / created.session_id / "transcript.jsonl"
        data = path.read_bytes()
        after_request = data.index(b"\n", data.index(b"ledger-5064")) + 1
        # The owner relay runs in this process: its window is everything newer
        # than the request row (at least one byte, so the walk has a window).
        monkeypatch.setattr(peek, "_PEEK_SCAN_BYTES", max(1, len(data) - after_request))
        args = ("sessions", "--json", "--peer", "device-b", "--peek", created.session_id)
        code, out, err = await asyncio.to_thread(
            _run_cli, root_a, _home(tmp_path), *args, "--query=ledger-5064"
        )
        assert code == 0, (code, out, err)
        first = json.loads(out)["window"]
        assert first["match_count"] == 0 and first["has_older"] is True, first
        cursor = first["next_scan_before"]
        assert cursor and f"scan_before={cursor}" in first["miss"], first
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            *args,
            "--query=ledger-5064",
            f"--scan-before={cursor}",
        )
        assert code == 0, (code, out, err)
        older = json.loads(out)["window"]
        assert older["match_count"] == 1 and older["scan_end"] == first["scan_start"], older
        assert any("ledger-5064" in step["body"] for step in older["steps"]), older
        print(json.dumps({"first": first, "older": older})[:2000])
    finally:
        await asyncio.to_thread(created.stop)


@pytest.mark.asyncio
async def test_a_peek_names_the_model_the_owner_says_served_the_turn(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Operator report, 2026-11-07, over the wire: which model wrote the reply.

    The owner's mock stream is made to carry the serving identity production's
    failover layer stamps on every usage event (``failover._stamp_serving_spec``,
    which the mock path bypasses), plus an ``account_ref`` beside it. What is
    asserted is the ORIGIN's ``--peek`` child: the identity crossed the real
    display window and is printed, and the account reference is not.
    """
    from local_operator.harness.types import StreamEndEvent, StreamUsageEvent, Usage
    from local_operator.providers import clients

    original = clients.MockClient.stream

    def stamped(usage: Usage | None) -> Usage | None:
        if usage is None:
            return None
        return usage.model_copy(
            update={
                "provider": "openai",
                "model_id": "gpt-6.1-sol",
                "account_ref": "acct-must-not-cross",
            }
        )

    async def stream(self: Any, *args: Any, **kwargs: Any) -> Any:
        async for event in original(self, *args, **kwargs):
            if isinstance(event, (StreamUsageEvent, StreamEndEvent)):
                event = event.model_copy(update={"usage": stamped(event.usage)})
            yield event

    monkeypatch.setattr(clients.MockClient, "stream", stream)
    created = await asyncio.to_thread(
        _create_named_session_on_a_real_peer,
        peer_pair,
        monkeypatch,
        name="pilot-served",
        prompt="Reply with exactly: SOL_OK",
    )
    try:
        root_a = created.server_a.root
        (root_a / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
        )
        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--json",
            "--peer",
            "device-b",
            "--peek",
            "pilot-served",
        )
        assert code == 0, (code, out, err)
        rows = json.loads(out)["rows"]
        assistant = [row for row in rows if row["role"] == "assistant"]
        assert assistant and assistant[-1]["model"] == "openai/gpt-6.1-sol", rows
        assert "acct-must-not-cross" not in out

        code, out, err = await asyncio.to_thread(
            _run_cli,
            root_a,
            _home(tmp_path),
            "sessions",
            "--peer",
            "device-b",
            "--peek",
            "pilot-served",
        )
        assert code == 0, (code, out, err)
        assert "assistant (openai/gpt-6.1-sol): Hello from the mock provider!" in out, out
        assert "acct-must-not-cross" not in out
    finally:
        await asyncio.to_thread(created.stop)
