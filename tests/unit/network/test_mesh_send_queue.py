"""The durable mesh send queue (``network/mailqueue.py``) and its CLI/tool seams.

WHY (2026-12-07): ``send(peer=…, session=<id>)`` to a member that was alive but
too overloaded to answer failed with "<peer> is unreachable (asked, and it did
not answer)" and the message was lost. These tests pin the replacement:

* the real path, two relays on loopback: peer silent → ``queued_for_peer``
  receipt and a record on disk → peer answers → the relay's flusher replays it →
  delivered EXACTLY ONCE (a second replay of the same id is the receiver's
  ``duplicate``) → record gone; a member removed while queued gets NOTHING and
  the sender is told;
* each gate refuses with the bound/rule named: unknown device, removed member,
  missing capability, no live flusher, size, row count, expiry, a tampered
  record, ``now``, the ``target=`` spelling, and a peer that ANSWERED.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.network import cli as net_cli
from local_operator.network import mailqueue, relay, store
from local_operator.network.types import MemberRecord, MeshRefusal, NetworkRecord
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — the two-relay fixture
    devices,
)

SELF = "d_" + "a" * 32
PEER = "d_" + "b" * 32
OTHER = "d_" + "c" * 32
TARGET_SESSION = "79bddc262663"
SENDER = "5e11de75e11d"


# ---------------------------------------------------------------------------
# Local records
# ---------------------------------------------------------------------------


def _record(
    *,
    own_caps: tuple[str, ...] = ("prompt", "view"),
    peer_removed: bool = False,
    trust: str = "active",
    extra: tuple[MemberRecord, ...] = (),
) -> NetworkRecord:
    peer = MemberRecord(device_id=PEER, name="macbook", capabilities=["prompt", "view"])
    removed: list[str] = []
    if peer_removed:
        peer.removed_at = time.time()
        peer.lifecycle = "expired"
        removed.append(PEER)
    return NetworkRecord(
        network_id="n_" + "1" * 24,
        name="home",
        trust=trust,  # type: ignore[arg-type]
        self_device_id=SELF,
        self_capabilities=["prompt", "view"],
        members=[MemberRecord(device_id=SELF, name="node", capabilities=list(own_caps)), peer]
        + list(extra),
        removed_ids=removed,
    )


@pytest.fixture()
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "cfg"
    base.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(base))
    return base


def _target() -> mailqueue.QueueTarget:
    return mailqueue.QueueTarget(PEER, "macbook", "n_" + "1" * 24)


def _enqueue(root: Path, text: str = "hello", **kw: Any) -> tuple[dict[str, Any], bool]:
    from local_operator.mobile.peer_send import mint_peer_message_id

    return mailqueue.enqueue(
        root,
        target=_target(),
        session_id=TARGET_SESSION,
        text=text,
        wake=True,
        sender=kw.pop("sender", {"session_id": SENDER}),
        message_id=kw.pop("message_id", None) or mint_peer_message_id(),
        **kw,
    )


def _body(path: Path) -> dict[str, Any]:
    """A record's body line (the first line is the scan's header)."""
    return cast(dict[str, Any], json.loads(path.read_bytes().split(b"\n")[1]))


def _rewrite_body(path: Path, data: dict[str, Any]) -> None:
    """Hand-edit a record's body, keeping its header line as written."""
    head = path.read_bytes().split(b"\n")[0]
    path.write_bytes(head + b"\n" + json.dumps(data).encode("utf-8") + b"\n")


# ---------------------------------------------------------------------------
# send_authority: who may be queued for (local records only)
# ---------------------------------------------------------------------------


def test_a_trusted_active_member_with_prompt_and_view_may_be_queued_for(root: Path) -> None:
    store.save(_record(), root)
    for spelling in (PEER, "macbook"):
        target, why = mailqueue.send_authority(root, spelling)
        assert target is not None and target.device_id == PEER, why


def test_an_unknown_device_is_refused(root: Path) -> None:
    store.save(_record(), root)
    target, why = mailqueue.send_authority(root, "d_" + "f" * 32)
    assert target is None and "not a member of any network this device trusts" in why


def test_a_removed_member_is_refused(root: Path) -> None:
    store.save(_record(peer_removed=True), root)
    target, why = mailqueue.send_authority(root, PEER)
    assert target is None and "no longer an active member" in why


def test_an_untrusted_network_does_not_count(root: Path) -> None:
    store.save(_record(trust="untrusted"), root)
    target, why = mailqueue.send_authority(root, PEER)
    assert target is None and "not a member" in why


@pytest.mark.parametrize("caps", [("view",), ("prompt",), ()])
def test_a_device_without_prompt_and_view_is_refused(root: Path, caps: tuple[str, ...]) -> None:
    # Read from THIS device's own member row, not the create-time
    # ``self_capabilities`` (which still says prompt+view here): a later
    # narrowing must count.
    store.save(_record(own_caps=caps), root)
    target, why = mailqueue.send_authority(root, PEER)
    assert target is None and "does not hold" in why
    for cap in {"prompt", "view"} - set(caps):
        assert cap in why


def test_a_name_two_devices_share_is_refused(root: Path) -> None:
    twin = MemberRecord(device_id=OTHER, name="macbook", capabilities=["prompt", "view"])
    store.save(_record(extra=(twin,)), root)
    target, why = mailqueue.send_authority(root, "macbook")
    assert target is None and "2 different devices" in why


# ---------------------------------------------------------------------------
# The record and its bounds
# ---------------------------------------------------------------------------


def test_the_record_is_private_and_durable_and_identical_sends_share_one_id(root: Path) -> None:
    first, already = _enqueue(root)
    assert already is False
    path = mailqueue.peer_queue_dir(PEER, root) / f"{first['message_id']}.json"
    assert path.is_file() and (path.stat().st_mode & 0o777) == 0o600
    again, already = _enqueue(root)
    assert already is True and again["message_id"] == first["message_id"]
    assert len(mailqueue.pending(root, PEER)) == 1
    # Different words are a different message.
    other, already = _enqueue(root, text="something else")
    assert already is False and other["message_id"] != first["message_id"]


def test_a_message_over_the_receivers_body_cap_is_refused_naming_it(root: Path) -> None:
    from local_operator.mobile.peer_send import PEER_MESSAGE_MAX_BYTES

    with pytest.raises(MeshRefusal) as refused:
        _enqueue(root, text="x" * (PEER_MESSAGE_MAX_BYTES + 1))
    assert refused.value.code == "queue_message_too_large"
    assert "PEER_MESSAGE_MAX_BYTES" in refused.value.sentence
    assert str(PEER_MESSAGE_MAX_BYTES) in refused.value.sentence
    assert mailqueue.pending(root, PEER) == []


def test_the_pending_count_per_peer_is_bounded_by_the_receivers_spool_cap(root: Path) -> None:
    from local_operator.session.runtime.inbox import MAX_INBOX_ROWS

    for index in range(MAX_INBOX_ROWS):
        _enqueue(root, text=f"m{index}")
    with pytest.raises(MeshRefusal) as refused:
        _enqueue(root, text="one too many")
    assert refused.value.code == "queue_full"
    assert "MAX_INBOX_ROWS" in refused.value.sentence and str(MAX_INBOX_ROWS) in (
        refused.value.sentence
    )
    assert len(mailqueue.pending(root, PEER)) == MAX_INBOX_ROWS


def test_the_flusher_marker_must_name_the_live_relay(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert mailqueue.flusher_live(root) is False  # no marker, no relay
    mailqueue.write_flusher_marker(root, "inst-new")
    monkeypatch.setattr(store, "find_own_relay", lambda _root=None: None)
    assert mailqueue.flusher_live(root) is False  # no relay running
    monkeypatch.setattr(
        store, "find_own_relay", lambda _root=None: SimpleNamespace(instance_id="inst-old")
    )
    assert mailqueue.flusher_live(root) is False  # an older relay, no flusher of its own
    monkeypatch.setattr(
        store, "find_own_relay", lambda _root=None: SimpleNamespace(instance_id="inst-new")
    )
    assert mailqueue.flusher_live(root) is True


# ---------------------------------------------------------------------------
# The flusher's own gates (no peer needed: none of these may dial)
# ---------------------------------------------------------------------------


def _no_dial_server(root: Path) -> Any:
    def _link_for(_device: str) -> None:
        raise AssertionError("a gated record must never be dialled")

    return SimpleNamespace(root=root, _link_for=_link_for)


def _no_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    def _attempt(_server: Any, _entry: dict[str, Any]) -> tuple[str, str]:
        raise AssertionError("a gated record must never be attempted")

    monkeypatch.setattr(mailqueue, "_attempt", _attempt)


def _seed_sender(root: Path) -> None:
    """A stored sender session with real history: the cold notice spools to it."""
    from tests.unit.network.test_session_plane import _seed_journal

    _seed_journal(root, SENDER, ["please tell the mac"])


def _sender_inbox(root: Path) -> str:
    directory = root / "sessions" / SENDER
    return "".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in directory.rglob("*")
        if p.is_file() and p.name != "transcript.jsonl"
    )


def _stored(fragment: str) -> str:
    """``fragment`` as it appears inside the inbox's JSON-encoded notice text."""
    return json.dumps(fragment)[1:-1]


def _assert_conservative(told: str, *, refused: bool = False) -> None:
    """No terminal notice claims non-delivery or advises a blind resend (W3-M1/M2).

    The "unconfirmed" mark is best effort and written after the attempt, so its
    absence proves nothing: every notice says there is no confirmation and asks
    the agent to LOOK (``--peek``) before sending again.
    """
    assert told, "the sender was not told"
    assert "NOT delivered" not in told, told
    assert "Send it again" not in told and "if it still matters" not in told, told
    assert "--peek " in told and "before sending it again" in told, told
    assert "no confirmation about earlier attempts" in told or "UNCONFIRMED" in told, told
    if refused:
        assert "was refused" in told, told
    else:
        assert "was refused" not in told, told


def test_an_expired_message_is_dropped_unsent_and_the_sender_is_told(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.projection import ROW_TTL_S

    store.save(_record(), root)
    _seed_sender(root)
    _no_attempt(monkeypatch)
    entry, _ = _enqueue(root, now=time.time() - ROW_TTL_S - 1)
    dropped, silent = mailqueue.flush_device(_no_dial_server(root), PEER)
    assert (dropped, silent) == (1, False)
    assert mailqueue.pending(root, PEER) == []
    told = _sender_inbox(root)
    assert "expired" in told and "ROW_TTL_S" in told and entry["message_id"] in told
    assert mailqueue.notice_message_id(entry["message_id"]) in told
    _assert_conservative(told)


def test_a_member_removed_while_queued_gets_nothing_and_the_sender_is_told(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    _seed_sender(root)
    _no_attempt(monkeypatch)
    entry, _ = _enqueue(root)
    store.save(_record(peer_removed=True), root)
    assert mailqueue.flush_device(_no_dial_server(root), PEER) == (1, False)
    assert mailqueue.pending(root, PEER) == []
    told = _sender_inbox(root)
    assert "no longer an active member" in told and entry["message_id"] in told
    _assert_conservative(told)


def test_authority_narrowed_while_queued_is_rechecked_before_the_attempt(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    _seed_sender(root)
    _no_attempt(monkeypatch)
    _enqueue(root)
    store.save(_record(own_caps=("view",)), root)
    assert mailqueue.flush_device(_no_dial_server(root), PEER) == (1, False)
    assert "does not hold prompt" in _sender_inbox(root)


@pytest.mark.parametrize(
    "tamper, why",
    [
        (lambda e: e["sender"].update(session_id="000000000000"), "changed after it was queued"),
        (lambda e: e.update(session_id="ffffffffffff"), "changed after it was queued"),
        (lambda e: e.update(text="different words"), "does not match its digest"),
        (lambda e: e["sender"].update(pid=1), "fields a queued message may not"),
        (lambda e: e.update(device_id=OTHER), "does not match its queue"),
    ],
)
def test_a_record_edited_after_queueing_is_dropped_unsent_and_nobody_is_told(
    root: Path, monkeypatch: pytest.MonkeyPatch, tamper: Any, why: str
) -> None:
    """Replay delivers exactly what was queued: sender, target and words are bound."""
    store.save(_record(), root)
    _seed_sender(root)
    _no_attempt(monkeypatch)
    entry, _ = _enqueue(root)
    path = mailqueue.peer_queue_dir(PEER, root) / f"{entry['message_id']}.json"
    data = _body(path)
    tamper(data)
    _rewrite_body(path, data)
    assert mailqueue.verify_entry(path, data) and why in mailqueue.verify_entry(path, data)
    told: list[Any] = []
    monkeypatch.setattr(mailqueue, "notify_sender", lambda *a: told.append(a))
    assert mailqueue.flush_device(_no_dial_server(root), PEER) == (1, False)
    assert not path.exists() and told == []


def test_a_replay_is_never_a_steer(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def _direct(
        row: Any, session_id: str, device: str, text: str, mode: Any, *a: Any, **k: Any
    ) -> Any:
        seen.update(now=mode.now, message_id=mode.message_id, sender=mode.sender, sid=session_id)
        return None

    monkeypatch.setattr(net_cli, "_pilot_mailbox_direct", _direct)
    import asyncio

    entry = {
        "message_id": "peer-" + "e" * 32,
        "session_id": TARGET_SESSION,
        "device_id": PEER,
        "device_name": "macbook",
        "text": "x",
        "wake": True,
        "sender": {"session_id": SENDER},
    }
    asyncio.run(net_cli.deliver_queued(entry, Path("/nonexistent")))
    assert seen == {
        "now": False,
        "message_id": entry["message_id"],
        "sender": {"session_id": SENDER},
        "sid": TARGET_SESSION,
    }


def test_link_up_wakes_the_flusher_and_resets_its_backoff(root: Path) -> None:
    flusher = mailqueue._Flusher(
        cast(Any, SimpleNamespace(root=root))
    )  # noqa: SLF001 — not started
    flusher._attempts[PEER] = 9  # noqa: SLF001
    flusher._due[PEER] = time.time() + 600  # noqa: SLF001
    mailqueue._FLUSHERS[id(flusher.server)] = flusher  # noqa: SLF001
    try:
        mailqueue._link_up(
            flusher.server, cast(Any, SimpleNamespace(device_id=PEER))
        )  # noqa: SLF001
    finally:
        mailqueue._FLUSHERS.pop(id(flusher.server), None)  # noqa: SLF001
    assert flusher._wake.is_set() and flusher._due[PEER] == 0.0  # noqa: SLF001
    assert flusher._attempts[PEER] == 0  # noqa: SLF001


def test_the_retry_clock_backs_off_and_never_spins(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A silent peer is retried on ``redial.backoff_s`` (1 s → 60 s cap), not in a loop."""
    store.save(_record(), root)
    _enqueue(root)
    attempts: list[float] = []

    def _attempt(_server: Any, _entry: dict[str, Any]) -> tuple[str, str]:
        attempts.append(time.time())
        return "silent", "no answer"

    monkeypatch.setattr(mailqueue, "_attempt", _attempt)
    flusher = mailqueue._Flusher(cast(Any, SimpleNamespace(root=root)))  # noqa: SLF001
    flusher.pass_once()  # first sight: scheduled, not attempted (the CLI just tried)
    assert attempts == [] and flusher._sleep_s() > 0  # noqa: SLF001
    gaps = []
    for _ in range(8):
        flusher.pass_once(force=True)
        gaps.append(flusher._due[PEER] - time.time())  # noqa: SLF001
        flusher.pass_once()  # not due yet: nothing happens
    assert len(attempts) == 8
    assert all(gap > 0.5 for gap in gaps), gaps
    assert gaps[-1] > gaps[0] and max(gaps) <= 60.0 * 1.25 + 0.1, gaps
    # A link-up for a device that is owed nothing must not pin the sleep at 0.
    mailqueue.drop_message(root, PEER, mailqueue.pending(root, PEER)[0][1]["message_id"])
    flusher.link_up(OTHER)
    flusher.pass_once()
    assert flusher._sleep_s() > 0  # noqa: SLF001


# ---------------------------------------------------------------------------
# The CLI's enqueue gate
# ---------------------------------------------------------------------------


def _silent(code: str = "peer_unreachable") -> Any:
    return net_cli._PeerSilent(  # noqa: SLF001
        code, "macbook is unreachable (asked, and it did not answer)", session_id=TARGET_SESSION
    )


def _mode() -> Any:
    mode = net_cli._MailboxMode(  # noqa: SLF001
        wake=True,
        now=False,
        queue=True,
        message_id="peer-" + "d" * 32,
        sender={"session_id": SENDER},
    )
    mode.address = TARGET_SESSION
    return mode


def test_a_silent_peer_is_queued_with_a_truthful_receipt(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: True)
    payload, lines = net_cli._queue_unanswered(
        _silent(), _mode(), peer=PEER, text="hi"
    )  # noqa: SLF001
    assert payload["ok"] is False and payload["outcome"] == "queued_for_peer"
    assert payload["message_id"] == "peer-" + "d" * 32
    assert "delivered" not in payload.get("outcome", "")
    assert lines[0].startswith(
        "queued — macbook isn't answering; it will be delivered when it does"
    )
    assert "peer-" + "d" * 32 in lines[0]
    assert "expires" in lines[1]
    assert len(mailqueue.pending(root, PEER)) == 1


@pytest.mark.parametrize(
    "setup, why",
    [
        (lambda r: store.save(_record(peer_removed=True), r), "no longer an active member"),
        (lambda r: store.save(_record(own_caps=("view",)), r), "does not hold prompt"),
        (lambda r: None, "not a member of any network"),
    ],
)
def test_a_send_that_may_not_be_queued_keeps_its_refusal_and_says_why(
    root: Path, monkeypatch: pytest.MonkeyPatch, setup: Any, why: str
) -> None:
    setup(root)
    monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: True)
    with pytest.raises(MeshRefusal) as refused:
        net_cli._queue_unanswered(_silent(), _mode(), peer=PEER, text="hi")  # noqa: SLF001
    assert refused.value.code == "peer_unreachable"
    assert "it was NOT queued" in refused.value.sentence and why in refused.value.sentence
    assert not mailqueue.queue_dir(root).exists() or mailqueue.pending(root) == []


def test_no_live_flusher_means_no_queue(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store.save(_record(), root)
    monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: False)
    with pytest.raises(MeshRefusal) as refused:
        net_cli._queue_unanswered(_silent(), _mode(), peer=PEER, text="hi")  # noqa: SLF001
    assert "NOT queued" in refused.value.sentence and "flusher" in refused.value.sentence
    assert mailqueue.pending(root) == []


def test_an_answered_refusal_is_never_silence(monkeypatch: pytest.MonkeyPatch) -> None:
    answered = {"device_id": PEER, "reachable": False, "answered": True, "reason": "not authorised"}
    unanswered = {"device_id": PEER, "reachable": False, "reason": "asked, and it did not answer"}
    assert net_cli._block_silent(answered, None) is False  # noqa: SLF001
    assert net_cli._block_silent(unanswered, None) is True  # noqa: SLF001
    assert net_cli._block_silent(None, None) is False  # noqa: SLF001 — unknown device
    assert net_cli._block_silent(unanswered, ("relay_unavailable", "x")) is False  # noqa: SLF001
    for block, silent in ((answered, False), (unanswered, True)):
        monkeypatch.setattr(net_cli, "_pilot_peer_block", lambda _p, b=block: (b, None))
        assert net_cli._pilot_unresolved_detail(TARGET_SESSION, PEER)[2] is silent  # noqa: SLF001
    # Answers by code are never queued, whatever the catalogue says: an owner's
    # refusal (``session.peer_refused`` now always IS one — the relay's no-reply
    # arrives as ``session.peer_unreachable``), and this device's relay down.
    for code in (
        "session_unknown",
        "message_refused",
        "not_authorised",
        "relay_unavailable",
        "session.relay_unavailable",
        "session.peer_refused",
    ):
        assert net_cli._queue_worthy(MeshRefusal(code, "x")) is False  # noqa: SLF001
    for code in ("peer_unreachable", "session_unreachable", "session.peer_unreachable"):
        assert net_cli._queue_worthy(MeshRefusal(code, "x")) is True  # noqa: SLF001


class _RefusingLink:
    """Keep the handshake route even when the catalogue request goes unanswered."""

    capabilities: frozenset[str] = frozenset()

    def __init__(self, device_id: str, network_id: str, reply: dict[str, Any] | None) -> None:
        self.device_id = device_id
        self.network_id = network_id
        self.reply = reply

    def request(self, frame: dict[str, Any], timeout: float | None = None) -> Any:
        return self.reply


@pytest.mark.parametrize(
    "reply, answered",
    [({"op": "error", "code": "not_authorised", "message": "refused"}, True), (None, False)],
)
def test_the_catalogue_marks_a_peer_that_answered_with_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: Any, answered: bool
) -> None:
    from tests.unit.network.test_catalog_session_lookup import (
        OWNER,
        _admit_members,
        _server,
    )

    server = _server(tmp_path)
    record = _admit_members(server)
    monkeypatch.setattr(
        server,
        "_ensure_link_with_reason",
        lambda device_id, probe_timeout_s=None: (
            _RefusingLink(device_id, record.network_id, reply),
            "",
        ),
    )
    peers, _sessions = server._fan_out_catalog()  # noqa: SLF001
    assert peers[OWNER]["reachable"] is False
    assert bool(peers[OWNER].get("answered")) is answered
    assert net_cli._block_silent(peers[OWNER], None) is (not answered)  # noqa: SLF001


def _args(**overrides: Any) -> argparse.Namespace:
    base = dict(
        json=True,
        peer=PEER,
        text=["--", "hi"],
        mailbox=True,
        no_wake=False,
        now=False,
        queue=True,
        steps=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_queue_refuses_now_and_needs_the_mailbox(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        net_cli._cmd_pilot(_args(now=True), verb="send", session_id=TARGET_SESSION) == 2
    )  # noqa: SLF001
    assert "--queue does not go with --now" in capsys.readouterr().err
    assert (
        net_cli._cmd_pilot(_args(mailbox=False), verb="send", session_id=TARGET_SESSION) == 2
    )  # noqa: SLF001
    assert "--queue go with --send --mailbox" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The agent tool
# ---------------------------------------------------------------------------


def test_the_tool_asks_for_the_queue_only_for_an_exact_session_and_never_with_now() -> None:
    from local_operator.tools.builtin import _mesh_send_argv

    assert "--queue" in _mesh_send_argv(PEER, TARGET_SESSION, "hi", mailbox=True, queue=True)
    assert "--queue" not in _mesh_send_argv(
        PEER, TARGET_SESSION, "hi", mailbox=True, now=True, queue=True
    )
    assert "--queue" not in _mesh_send_argv(PEER, TARGET_SESSION, "hi", mailbox=True)
    # The flag sits before the payload separator, so it is never text.
    argv = _mesh_send_argv(PEER, TARGET_SESSION, "--queue", mailbox=True, queue=True)
    assert argv.index("--queue") < argv.index("--")


@pytest.mark.parametrize(
    "args, queued",
    [
        ({"session": TARGET_SESSION}, True),
        ({"target": TARGET_SESSION}, False),
        ({"session": TARGET_SESSION, "now": True}, False),
    ],
)
def test_the_send_tool_passes_queue_for_session_only(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Any], queued: bool
) -> None:
    import asyncio

    from local_operator.tools import builtin
    from local_operator.tools.builtin import SendParams

    seen: list[list[str]] = []

    async def _cli(argv: list[str], timeout: float, context: Any) -> Any:
        seen.append(argv)
        return (
            1,
            {
                "ok": False,
                "outcome": "queued_for_peer",
                "code": "queued_for_peer",
                "session_id": TARGET_SESSION,
                "peer": "macbook",
                "message_id": "peer-" + "d" * 32,
                "expires_at": time.time() + 3600,
            },
            "",
        )

    monkeypatch.setattr(builtin, "_mesh_cli_json", _cli)
    params = SendParams(peer=PEER, message="hi", **args)
    result = asyncio.run(builtin._execute_send_peer("t1", params, None))  # noqa: SLF001
    assert ("--queue" in seen[0]) is queued
    text = result.text
    assert text.startswith("queued — macbook isn't answering"), text
    assert not result.is_error, text  # held durably: an error would invite a retry


def test_queued_for_peer_is_not_a_tool_failure_but_other_non_completions_are() -> None:
    from local_operator.tools.builtin import _mesh_send_failed

    assert _mesh_send_failed({"ok": False, "outcome": "queued_for_peer"}) is False
    assert _mesh_send_failed({"ok": False, "outcome": "queued"}) is True
    assert _mesh_send_failed({"ok": False, "outcome": "failed"}) is True


# ---------------------------------------------------------------------------
# The real path: two relays on loopback
# ---------------------------------------------------------------------------


def _silence(server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """The peer stops answering, as THIS relay sees it: no link, and no dial lands.

    Instance attributes set directly (not through ``monkeypatch``) because the
    test lifts the silence mid-way; :func:`_unsilence` removes them again.
    """
    del monkeypatch  # the signature mirrors the other rigs; nothing is patched globally
    server.__dict__["_link_for"] = lambda *_a, **_k: None
    server.__dict__["_ensure_link"] = lambda *_a, **_k: None
    server.__dict__["_ensure_link_with_probe"] = lambda *_a, **_k: (
        None,
        "connect_failed:TimeoutError",
        [],
    )


def _unsilence(server: relay.RelayServer) -> None:
    for name in ("_link_for", "_ensure_link", "_ensure_link_with_probe"):
        server.__dict__.pop(name, None)


def _count(created: Any, text: str) -> int:
    """Owner transcript ROWS carrying ``text`` (one row may name it twice)."""
    return sum(1 for row in created.owner.transcript_entries() if text in json.dumps(row))


def test_a_silent_peer_gets_the_message_exactly_once_when_it_answers(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from local_operator.mobile import peer_send
    from tests.unit.network import conftest as net_fixtures
    from tests.unit.network.test_session_plane import (
        _create_named_session_on_a_real_peer,
    )

    peer_pair = request.getfixturevalue("devices")
    created = _create_named_session_on_a_real_peer(
        peer_pair, monkeypatch, name="queued", prompt="first"
    )
    server_a = created.server_a
    try:
        created.owner.wait_for_turn()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        monkeypatch.setattr(peer_send, "peer_sender_identity", lambda _pid: {"session_id": SENDER})
        _seed_sender(server_a.root)
        # The slice is installed and its flusher is the live relay's.
        assert net_fixtures.wait_for(lambda: mailqueue.flusher_live(server_a.root))
        text = "queued while the mac is overloaded"

        _silence(server_a, monkeypatch)
        capsys.readouterr()  # the rig's own pairing output
        rc = net_cli._cmd_pilot(  # noqa: SLF001 — the act the CLI and the tool both run
            _args(peer=created.peer_token, text=["--", text], no_wake=True),
            verb="send",
            session_id=created.session_id,
        )
        payload = json.loads(capsys.readouterr().out)
        assert rc == 1, payload  # not delivered yet: a script must not read success
        assert payload["outcome"] == "queued_for_peer", payload
        assert payload["session_id"] == created.session_id
        assert "isn't answering" not in payload.get("message", "")
        (path, entry), *rest = mailqueue.pending(server_a.root, created.peer_token)
        assert rest == [] and entry["message_id"] == payload["message_id"]
        assert entry["sender"] == {"session_id": SENDER}
        assert _count(created, text) == 0

        # The same send again while still silent: no second copy.
        rc = net_cli._cmd_pilot(  # noqa: SLF001
            _args(peer=created.peer_token, text=["--", text], no_wake=True),
            verb="send",
            session_id=created.session_id,
        )
        again = json.loads(capsys.readouterr().out)
        assert again["message_id"] == payload["message_id"] and again["already_queued"] is True
        assert len(mailqueue.pending(server_a.root, created.peer_token)) == 1

        # A flush while still silent keeps it.
        mailqueue.flush_once(server_a)
        assert path.exists() and _count(created, text) == 0

        saved = path.read_bytes()
        _unsilence(server_a)
        mailqueue.flush_once(server_a)
        assert not path.exists(), "a delivered message stayed queued"
        assert net_fixtures.wait_for(lambda: _count(created, text) == 1)

        # DUPLICATE FLUSH: the same record replayed (a lost ack, a crash before
        # the drop) is the receiver's duplicate — still one row, and dropped.
        path.write_bytes(saved)
        path.chmod(0o600)
        mailqueue.flush_once(server_a)
        assert not path.exists()
        time.sleep(0.5)
        assert _count(created, text) == 1, "a replay of the same id made a second row"
    finally:
        _unsilence(server_a)
        created.stop()


def test_a_member_removed_while_its_message_waits_is_sent_nothing(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from local_operator.mobile import peer_send
    from tests.unit.network import conftest as net_fixtures
    from tests.unit.network.test_session_plane import (
        _create_named_session_on_a_real_peer,
    )

    peer_pair = request.getfixturevalue("devices")
    created = _create_named_session_on_a_real_peer(
        peer_pair, monkeypatch, name="revoked", prompt="first"
    )
    server_a = created.server_a
    try:
        created.owner.wait_for_turn()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        monkeypatch.setattr(peer_send, "peer_sender_identity", lambda _pid: {"session_id": SENDER})
        _seed_sender(server_a.root)
        assert net_fixtures.wait_for(lambda: mailqueue.flusher_live(server_a.root))
        text = "must never arrive"
        _silence(server_a, monkeypatch)
        capsys.readouterr()  # the rig's own pairing output
        net_cli._cmd_pilot(  # noqa: SLF001
            _args(peer=created.peer_token, text=["--", text], no_wake=True),
            verb="send",
            session_id=created.session_id,
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["outcome"] == "queued_for_peer", payload

        # The removal, in THIS device's own record (the sender's view).
        (record,) = store.list_networks(server_a.root)
        with store.mutate(record.network_id, server_a.root) as live:
            member = live.member(created.peer_token)
            assert member is not None
            member.removed_at = time.time()
            member.lifecycle = "expired"
            live.removed_ids.append(created.peer_token)
            store.save(live, server_a.root)
        assert mailqueue.send_authority(server_a.root, created.peer_token)[0] is None

        _unsilence(server_a)
        mailqueue.flush_once(server_a)
        assert mailqueue.pending(server_a.root, created.peer_token) == []
        time.sleep(0.5)
        assert _count(created, text) == 0, "a removed member was sent a queued message"
        told = _sender_inbox(server_a.root)
        assert payload["message_id"] in told and "no longer an active member" in told
    finally:
        _unsilence(server_a)
        created.stop()


def test_a_removed_member_is_refused_before_anything_is_queued(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.network import conftest as net_fixtures
    from tests.unit.network.test_session_plane import (
        _create_named_session_on_a_real_peer,
    )

    peer_pair = request.getfixturevalue("devices")
    created = _create_named_session_on_a_real_peer(
        peer_pair, monkeypatch, name="gone", prompt="first"
    )
    server_a = created.server_a
    try:
        created.owner.wait_for_turn()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        assert net_fixtures.wait_for(lambda: mailqueue.flusher_live(server_a.root))
        (record,) = store.list_networks(server_a.root)
        with store.mutate(record.network_id, server_a.root) as live:
            member = live.member(created.peer_token)
            assert member is not None
            member.removed_at = time.time()
            member.lifecycle = "expired"
            live.removed_ids.append(created.peer_token)
            store.save(live, server_a.root)
        assert mailqueue.send_authority(server_a.root, created.peer_token)[0] is None
        _silence(server_a, monkeypatch)
        with pytest.raises(MeshRefusal) as refused:
            net_cli._cmd_pilot(  # noqa: SLF001
                _args(peer=created.peer_token, text=["--", "nope"]),
                verb="send",
                session_id=created.session_id,
            )
        # A removed member is not a device this network knows any more, so the
        # send is refused as it always was — nothing about it is "silence".
        assert "not a device this network knows" in refused.value.sentence
        assert not isinstance(refused.value, net_cli._PeerSilent)  # noqa: SLF001
        assert mailqueue.pending(server_a.root) == []
    finally:
        _unsilence(server_a)
        created.stop()


# ---------------------------------------------------------------------------
# Review round 1: silence vs. an owner's answer (B1, S1) — one classifier
# ---------------------------------------------------------------------------


def test_one_classifier_tells_silence_from_this_relay_from_an_owners_answer() -> None:
    for code in ("peer_unreachable", "session_unreachable", "session.peer_unreachable"):
        assert mailqueue.classify_refusal(code) == "silent", code
    for code in ("relay_unavailable", "session.relay_unavailable"):
        assert mailqueue.classify_refusal(code) == "local", code
    for code in ("not_authorised", "message_refused", "session.peer_refused", "session_unknown"):
        assert mailqueue.classify_refusal(code) == "answered", code


@pytest.mark.parametrize(
    "relay_code, no_reply, expected",
    [
        ("peer_unreachable", True, "session.peer_unreachable"),
        # W2-m2: the SAME code returned by the peer itself carries no relay
        # marker — it answered, so it is a refusal, never silence.
        ("peer_unreachable", False, "session.peer_refused"),
        ("not_authorised", False, "session.peer_refused"),
    ],
)
def test_the_engage_keeps_the_relays_no_reply_distinct_from_a_refusal(
    monkeypatch: pytest.MonkeyPatch, relay_code: str, no_reply: bool, expected: str
) -> None:
    """B1 at its source: the relay's "stopped answering" is not ``session.peer_refused``."""
    import asyncio

    from local_operator.network import projection

    def _call(*_a: Any, **_k: Any) -> dict[str, Any]:
        answer = projection._RelayRefusal(  # noqa: SLF001
            refused=True, detail="it said so", code=relay_code
        )
        answer.no_reply = no_reply
        return answer

    monkeypatch.setattr(projection, "_relay_call", _call)
    owner = object.__new__(projection.RemoteOwner)
    owner.__dict__.update(
        _root=None,
        _session_id=TARGET_SESSION,
        _facts=SimpleNamespace(device_id=PEER, device_name="macbook"),
    )
    with pytest.raises(projection.ProjectionRefusal) as refused:
        asyncio.run(owner.engage(cwd=""))
    assert refused.value.code == expected and refused.value.sentence == "it said so"


def test_relay_call_carries_the_relays_refusal_code(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.network import projection, relay

    monkeypatch.setattr(store, "find_own_relay", lambda _root=None: SimpleNamespace())
    monkeypatch.setattr(
        relay,
        "control_request",
        lambda *_a, **_k: {"op": "error", "code": "peer_unreachable", "message": "gone quiet"},
    )
    assert projection._relay_call(None, "net_peer_engage") == {  # noqa: SLF001
        "refused": True,
        "detail": "gone quiet",
        "code": "peer_unreachable",
    }


def test_an_owner_refusal_on_the_stream_is_an_answer_not_a_lost_link() -> None:
    """S1: ``RemoteStreamRefusal`` keeps its code; a dropped connection stays silence."""
    import asyncio

    from local_operator.network.projection import RemoteStreamRefusal

    def _deliver(exc: BaseException) -> Any:
        async def deliver(*_a: Any, **_k: Any) -> Any:
            raise exc

        return deliver

    mode = net_cli._MailboxMode(wake=True, now=False, sender={})  # noqa: SLF001
    refusal = RemoteStreamRefusal("not_authorised", "node may not do that here")
    with pytest.raises(MeshRefusal) as answered:
        asyncio.run(
            net_cli._deliver_mailbox(  # noqa: SLF001
                _deliver(refusal), TARGET_SESSION, "macbook", "hi", mode
            )
        )
    assert answered.value.code == "not_authorised"
    assert "macbook refused the message" in answered.value.sentence
    assert net_cli._queue_worthy(answered.value) is False  # noqa: SLF001
    with pytest.raises(MeshRefusal) as lost:
        asyncio.run(
            net_cli._deliver_mailbox(  # noqa: SLF001
                _deliver(ConnectionError("owner connection lost")),
                TARGET_SESSION,
                "macbook",
                "hi",
                mode,
            )
        )
    assert lost.value.code == "session_unreachable"
    assert net_cli._queue_worthy(lost.value) is True  # noqa: SLF001


def _attempt_raising(
    monkeypatch: pytest.MonkeyPatch, refusal: BaseException, *, handed_over: bool = False
) -> list[Any]:
    calls: list[Any] = []

    async def _deliver(entry: dict[str, Any], _config_dir: Path, **kw: Any) -> Any:
        calls.append(entry["message_id"])
        if handed_over:
            kw["on_handover"]()
        raise refusal

    monkeypatch.setattr(net_cli, "deliver_queued", _deliver)
    return calls


def _quiet_server(root: Path) -> Any:
    return SimpleNamespace(root=root, _link_for=lambda *_a: object())  # a link IS up


def test_a_peer_that_did_not_reply_on_a_live_link_stays_queued(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: the relay's no-reply (link up) is silence — kept, same id, backed off."""
    store.save(_record(), root)
    entry, _ = _enqueue(root)
    calls = _attempt_raising(
        monkeypatch,
        MeshRefusal("session.peer_unreachable", f"{PEER} stopped answering before it replied"),
    )
    assert mailqueue.flush_device(_quiet_server(root), PEER) == (0, True)
    assert calls == [entry["message_id"]]
    assert [e["message_id"] for _p, e in mailqueue.pending(root, PEER)] == [entry["message_id"]]


def test_an_owner_refusal_drops_the_record_and_tells_the_sender_once_quoted_and_bounded(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1 + S4: dropped at once (no 24 h retry), the peer's words attributed and cut."""
    store.save(_record(), root)
    entry, _ = _enqueue(root)
    long_reason = "node may not do that here \x1b[31m" + "x" * 1000
    _attempt_raising(monkeypatch, MeshRefusal("not_authorised", long_reason))
    told: list[tuple[str, str, Any]] = []
    monkeypatch.setattr(
        mailqueue,
        "notify_sender",
        lambda e, why, **kw: told.append((e["message_id"], why, kw.get("refused"))) or "ok",
    )
    assert mailqueue.flush_device(_quiet_server(root), PEER) == (1, False)
    assert mailqueue.pending(root, PEER) == []
    assert len(told) == 1 and told[0][0] == entry["message_id"]
    assert told[0][2] is True, "an owner refusal must use the refusal wording"
    why = told[0][1]
    assert "macbook refused it (not_authorised)" in why and 'macbook said: "' in why
    assert "\x1b" not in why and len(why) < 320 and "did not answer" not in why
    # Nothing is left to retry: a second pass tells nobody again.
    assert mailqueue.flush_device(_quiet_server(root), PEER) == (0, False) and len(told) == 1


def _gate_peer(server: relay.RelayServer) -> dict[str, Any]:
    """THE PEER RELAY STOPS ANSWERING WITH ITS LINK UP — the incident's overloaded Mac.

    Every request frame reaching ``server`` is swallowed (no reply), so the link
    stays admitted while nothing is answered. ``state["silent"] = False`` lifts it.
    """
    state: dict[str, Any] = {"silent": True, "dropped": []}
    real = relay.RelayServer.dispatch.__get__(server)

    def dispatch(link: Any, frame: dict[str, Any]) -> Any:
        if state["silent"]:
            state["dropped"].append(str(frame.get("op")))
            return None
        return real(link, frame)

    server.__dict__["dispatch"] = dispatch
    return state


def test_a_peer_that_stops_answering_with_its_link_up_keeps_the_message_until_it_answers(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """B1 on the real two-relay rig: link UP, peer relay silent → kept → answers → once."""
    from local_operator.mobile import peer_send
    from tests.unit.network import conftest as net_fixtures
    from tests.unit.network.test_session_plane import (
        _create_named_session_on_a_real_peer,
    )

    # The engage hop is the step that hears nothing; a short hop keeps the test
    # fast without changing which code the silence arrives as.
    monkeypatch.setattr(relay, "ENGAGE_DEADLINE_S", 1.0)
    peer_pair = request.getfixturevalue("devices")
    created = _create_named_session_on_a_real_peer(
        peer_pair, monkeypatch, name="busy-mac", prompt="first"
    )
    server_a, server_b = created.server_a, created.server_b
    try:
        created.owner.wait_for_turn()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        monkeypatch.setattr(peer_send, "peer_sender_identity", lambda _pid: {"session_id": SENDER})
        import dataclasses

        monkeypatch.setattr(
            server_a, "settings", dataclasses.replace(server_a.settings, op_wait_s=1.0)
        )
        assert net_fixtures.wait_for(lambda: mailqueue.flusher_live(server_a.root))
        text = "held while the mac is overloaded"
        verdicts: list[tuple[str, str]] = []
        real_attempt = mailqueue._attempt  # noqa: SLF001

        def _spy(server: Any, record: dict[str, Any]) -> tuple[str, str]:
            verdict = real_attempt(server, record)
            verdicts.append(verdict)
            return verdict

        monkeypatch.setattr(mailqueue, "_attempt", _spy)
        mailqueue._stop(server_a)  # noqa: SLF001 — this test drives the passes itself
        gate = _gate_peer(server_b)
        assert server_a._link_for(created.peer_token) is not None  # noqa: SLF001 — link UP
        capsys.readouterr()  # the rig's own pairing output
        net_cli._cmd_pilot(  # noqa: SLF001 — the act the CLI and the tool both run
            _args(peer=created.peer_token, text=["--", text], no_wake=True),
            verb="send",
            session_id=created.session_id,
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["outcome"] == "queued_for_peer", payload
        entry = {"message_id": payload["message_id"]}
        assert server_a._link_for(created.peer_token) is not None  # noqa: SLF001 — still UP
        mailqueue.flush_once(server_a)
        assert gate["dropped"], "the peer relay was never asked"
        assert verdicts and verdicts[-1][0] == "silent", verdicts
        assert [e["message_id"] for _p, e in mailqueue.pending(server_a.root)] == [
            entry["message_id"]
        ]
        assert _count(created, text) == 0

        gate["silent"] = False
        mailqueue.flush_once(server_a)
        assert verdicts[-1][0] == "delivered", verdicts
        assert mailqueue.pending(server_a.root) == []
        assert net_fixtures.wait_for(lambda: _count(created, text) == 1)
        time.sleep(0.5)
        assert _count(created, text) == 1
    finally:
        server_b.__dict__.pop("dispatch", None)
        created.stop()


def _narrow_us_at_the_owner(created: Any, capability: str) -> None:
    """The OWNER removes one of our capabilities in its own record (ours still says yes)."""
    a_id = store.list_networks(created.server_a.root)[0].self_device_id
    (record_b,) = store.list_networks(created.server_b.root)
    with store.mutate(record_b.network_id, created.server_b.root) as live:
        member = live.member(a_id)
        assert member is not None
        member.capabilities = [c for c in member.capabilities if c != capability]
        store.save(live, created.server_b.root)


def test_an_owner_that_refuses_is_never_queued_and_a_queued_copy_it_refuses_is_dropped(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """S1 on the real rig: the owner withdrew our ``prompt``.

    Live send with ``--queue``: refused at once with the owner's code, nothing
    queued. A copy queued while the owner was silent, refused once it answers:
    dropped, sender told once, owner transcript untouched.
    """
    from local_operator.mobile import peer_send
    from tests.unit.network import conftest as net_fixtures
    from tests.unit.network.test_session_plane import (
        _create_named_session_on_a_real_peer,
    )

    peer_pair = request.getfixturevalue("devices")
    created = _create_named_session_on_a_real_peer(
        peer_pair, monkeypatch, name="owner-says-no", prompt="first"
    )
    server_a = created.server_a
    try:
        created.owner.wait_for_turn()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        monkeypatch.setattr(peer_send, "peer_sender_identity", lambda _pid: {"session_id": SENDER})
        _seed_sender(server_a.root)
        assert net_fixtures.wait_for(lambda: mailqueue.flusher_live(server_a.root))
        mailqueue._stop(server_a)  # noqa: SLF001 — this test drives the passes itself

        # A copy queued while the owner was silent (it still granted us then).
        queued_text = "queued before the owner said no"
        _silence(server_a, monkeypatch)
        capsys.readouterr()
        net_cli._cmd_pilot(  # noqa: SLF001
            _args(peer=created.peer_token, text=["--", queued_text], no_wake=True),
            verb="send",
            session_id=created.session_id,
        )
        queued = json.loads(capsys.readouterr().out)
        assert queued["outcome"] == "queued_for_peer", queued
        assert "error" not in queued and queued["cause"]  # m2
        _unsilence(server_a)

        _narrow_us_at_the_owner(created, "prompt")
        # Our own record still grants it: only the owner's answer can say no.
        assert mailqueue.send_authority(server_a.root, created.peer_token)[0] is not None

        live_text = "sent after the owner said no"
        with pytest.raises(MeshRefusal) as refused:
            net_cli._cmd_pilot(  # noqa: SLF001
                _args(peer=created.peer_token, text=["--", live_text], no_wake=True),
                verb="send",
                session_id=created.session_id,
            )
        assert refused.value.code == "not_authorised", refused.value.sentence
        assert not isinstance(refused.value, net_cli._PeerSilent)  # noqa: SLF001
        assert [e["message_id"] for _p, e in mailqueue.pending(server_a.root)] == [
            queued["message_id"]
        ], "an owner's refusal was queued"

        # The rig serves B's sessions IN THIS PROCESS, and serving a dial points
        # the config env at B; the flusher (and its sender notice) is A's.
        real_deliver = net_cli.deliver_queued

        async def _deliver_as_a(entry: dict[str, Any], config_dir: Path, **kw: Any) -> Any:
            try:
                return await real_deliver(entry, config_dir, **kw)
            finally:
                os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(server_a.root)

        monkeypatch.setattr(net_cli, "deliver_queued", _deliver_as_a)
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        mailqueue.flush_once(server_a)
        assert mailqueue.pending(server_a.root) == []
        mailqueue.flush_once(server_a)
        time.sleep(0.5)
        assert _count(created, queued_text) == 0 and _count(created, live_text) == 0
        told = _sender_inbox(server_a.root)
        notice = mailqueue.notice_message_id(queued["message_id"])
        assert told.count(notice) >= 1 and "refused it (not_authorised)" in told
        assert "did not answer" not in told
        assert told.count(queued["message_id"] + ")") == 1, told  # one notice, once
    finally:
        _unsilence(server_a)
        created.stop()


# ---------------------------------------------------------------------------
# Review round 1: exact ids only (M1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("address", ["my-conversation", "79bddc26", "79BDDC262663x"])
def test_queue_refuses_a_name_or_partial_id_before_anything_is_tried(
    root: Path, capsys: pytest.CaptureFixture[str], address: str
) -> None:
    assert net_cli._cmd_pilot(_args(), verb="send", session_id=address) == 2  # noqa: SLF001
    err = capsys.readouterr().err
    assert "--queue needs an exact session id" in err and repr(address) in err
    assert mailqueue.pending(root) == []


def test_a_silent_send_is_queued_only_for_the_exact_id_it_was_armed_for(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: True)
    silent = net_cli._PeerSilent(  # noqa: SLF001
        "peer_unreachable", "macbook did not answer", session_id="0123456789ab"
    )
    with pytest.raises(MeshRefusal) as refused:
        net_cli._queue_unanswered(silent, _mode(), peer=PEER, text="hi")  # noqa: SLF001
    assert "NOT queued" in refused.value.sentence and "exact session id" in refused.value.sentence
    assert mailqueue.pending(root) == []


@pytest.mark.parametrize(
    "session, queued",
    [(TARGET_SESSION, True), ("my-conversation", False), ("79bddc26", False)],
)
def test_the_send_tool_queues_only_an_exact_session_id(
    monkeypatch: pytest.MonkeyPatch, session: str, queued: bool
) -> None:
    import asyncio

    from local_operator.tools import builtin
    from local_operator.tools.builtin import SendParams

    seen: list[list[str]] = []

    async def _cli(argv: list[str], timeout: float, context: Any) -> Any:
        seen.append(argv)
        return 0, {"ok": True, "outcome": "delivered", "session_id": session}, ""

    monkeypatch.setattr(builtin, "_mesh_cli_json", _cli)
    asyncio.run(
        builtin._execute_send_peer(  # noqa: SLF001
            "t1", SendParams(peer=PEER, message="hi", session=session), None
        )
    )
    assert ("--queue" in seen[0]) is queued


# ---------------------------------------------------------------------------
# Review round 1: file confinement (S2) and per-record isolation (S3)
# ---------------------------------------------------------------------------


def _precious(root: Path) -> Path:
    """A session directory the queue must never touch: plain files and a torn one."""
    session = root / "sessions" / "abcdef012345"
    session.mkdir(parents=True)
    (session / "meta.json").write_text(json.dumps({"name": "precious"}))
    (session / "torn.json").write_text("{not json")
    (session / ("peer-" + "1" * 32 + ".json")).write_text(json.dumps({"device_id": "x"}))
    return session


def _state(directory: Path) -> list[tuple[str, bytes]]:
    return sorted((p.name, p.read_bytes()) for p in directory.iterdir())


def test_c1_a_symlinked_queue_directory_is_never_followed(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    session = _precious(root)
    before = _state(session)
    (root / "network").mkdir(exist_ok=True)
    (root / "network" / "mailqueue").symlink_to(root / "sessions")
    assert mailqueue.pending(root) == [] and mailqueue.queued_devices(root) == []
    mailqueue.flush_once(cast(Any, _no_dial_server(root)))
    assert mailqueue.flush_device(_no_dial_server(root), "abcdef012345") == (0, False)
    with pytest.raises(MeshRefusal) as refused:
        _enqueue(root)
    assert refused.value.code == "queue_unsafe"
    assert mailqueue.flusher_live(root) is False
    assert _state(session) == before


def test_c2_a_symlinked_device_directory_is_never_followed(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    session = _precious(root)
    before = _state(session)
    queue = root / "network" / "mailqueue"
    queue.mkdir(parents=True)
    (queue / PEER).symlink_to(session)
    (queue / "d_evil").symlink_to(session)
    _no_attempt(monkeypatch)
    assert mailqueue.pending(root) == [] and mailqueue.queued_devices(root) == []
    assert mailqueue.flush_device(_no_dial_server(root), PEER) == (0, False)
    mailqueue.flush_once(cast(Any, _no_dial_server(root)))
    with pytest.raises(MeshRefusal) as refused:
        _enqueue(root)
    assert refused.value.code == "queue_unsafe"
    mailqueue.drop_message(root, PEER, "peer-" + "1" * 32)
    assert _state(session) == before


def test_c3_c4_only_regular_record_files_are_read_or_deleted(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    session = _precious(root)
    before = _state(session)
    good, _ = _enqueue(root)
    device = mailqueue.peer_queue_dir(PEER, root)
    (device / ("peer-" + "2" * 32 + ".json")).symlink_to(session / "meta.json")
    (device / ("peer-" + "3" * 32 + ".json")).symlink_to(session / "torn.json")
    (device / ("peer-" + "4" * 32 + ".json")).mkdir()
    (device / "x.json").mkdir()
    (device / "notes.json").write_text(json.dumps({"device_id": PEER}))  # valid JSON, no id
    os.mkfifo(device / ("peer-" + "5" * 32 + ".json"))
    entries_before = sorted(p.name for p in device.iterdir())
    attempted: list[str] = []
    monkeypatch.setattr(
        mailqueue, "_attempt", lambda _s, e: attempted.append(e["message_id"]) or ("delivered", "")
    )
    assert [e["message_id"] for _p, e in mailqueue.pending(root, PEER)] == [good["message_id"]]
    assert mailqueue.flush_device(_quiet_server(root), PEER) == (1, False)
    assert attempted == [good["message_id"]]
    left = sorted(p.name for p in device.iterdir())
    assert left == [n for n in entries_before if n != f"{good['message_id']}.json"]
    mailqueue.drop_message(root, PEER, "peer-" + "2" * 32)  # a link: skipped, not deleted
    assert (device / ("peer-" + "2" * 32 + ".json")).is_symlink()
    assert _state(session) == before


def test_c5_the_marker_is_never_written_or_chmodded_through_a_link(
    root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o755)
    outside.chmod(0o755)
    (root / "network").mkdir(exist_ok=True)
    (root / "network" / "mailqueue").symlink_to(outside)
    with pytest.raises(MeshRefusal):
        mailqueue.write_flusher_marker(root, "inst")
    assert (outside.stat().st_mode & 0o777) == 0o755 and list(outside.iterdir()) == []

    server = SimpleNamespace(root=root, instance_id="inst", _stop=None)
    assert mailqueue._start(cast(Any, server)) is None  # noqa: SLF001 — queue disabled
    assert id(server) not in mailqueue._FLUSHERS  # noqa: SLF001
    assert list(outside.iterdir()) == []


def test_c6_a_directory_swapped_mid_pass_cannot_redirect_a_drop(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    store.save(_record(), root)
    entry, _ = _enqueue(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / f"{entry['message_id']}.json"
    victim.write_text("victim")
    real_prepare = mailqueue._prepare  # noqa: SLF001

    def _swap(*args: Any, **kwargs: Any) -> Any:
        real_prepare(*args, **kwargs)  # the record IS read through the old directory
        device = mailqueue.peer_queue_dir(PEER, root)
        shutil.rmtree(device)
        device.symlink_to(outside)
        return None, "forced mismatch"  # → the drop path

    monkeypatch.setattr(mailqueue, "_prepare", _swap)
    mailqueue.flush_device(_no_dial_server(root), PEER)
    assert victim.read_text() == "victim"


def test_s3_one_bad_record_or_directory_does_not_stop_the_queue(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    good, _ = _enqueue(root)
    queue = mailqueue.queue_dir(root)
    stray = queue / "zzz"
    stray.mkdir()
    bad_id = "peer-" + "1" * 32
    (stray / f"{bad_id}.json").write_text(
        json.dumps({"v": 1, "queued_at": 0, "dedupe": "0" * 64})
        + "\n"
        + json.dumps({"message_id": bad_id, "device_id": "a:b", "queued_at": 0})
        + "\n"
    )
    (queue / "x.json").mkdir()
    # A record of the good peer whose queued_at the digest "covers" but is garbage.
    poison = mailqueue.peer_queue_dir(PEER, root) / ("peer-" + "6" * 32 + ".json")
    poison.write_text(json.dumps({"v": 1, "queued_at": 1.0, "dedupe": "0" * 64}) + "\n{}\n")
    attempted: list[str] = []
    monkeypatch.setattr(
        mailqueue, "_attempt", lambda _s, e: attempted.append(e["message_id"]) or ("delivered", "")
    )
    mailqueue.flush_once(cast(Any, _quiet_server(root)))
    assert attempted == [good["message_id"]]
    assert not poison.exists()  # ours, unusable: dropped alone
    assert not (stray / f"{bad_id}.json").exists()  # verify_entry: wrong device, dropped unsent
    assert (queue / "x.json").is_dir()  # not ours: left alone


# ---------------------------------------------------------------------------
# Review round 1: cheap enumeration (m3), lock (S5), expiry (N1), stop (m1)
# ---------------------------------------------------------------------------


def test_m3_enumeration_reads_headers_and_an_attempt_reads_one_body(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    ids = [_enqueue(root, text=f"m{i}", now=time.time() + i)[0]["message_id"] for i in range(6)]
    reads: list[str] = []
    real_read = mailqueue._read_entry  # noqa: SLF001
    monkeypatch.setattr(
        mailqueue, "_read_entry", lambda fd, name: reads.append(name) or real_read(fd, name)
    )
    assert mailqueue.queued_devices(root) == [PEER] and reads == []
    _enqueue(root, text="m6")  # the count and the dedupe scan: headers only
    assert reads == []
    assert mailqueue.find_identical(
        root, device_id=PEER, session_id=TARGET_SESSION, text="m3", sender={"session_id": SENDER}
    )
    assert reads == [f"{ids[3]}.json"]  # only the one whose header matched
    reads.clear()
    monkeypatch.setattr(mailqueue, "_attempt", lambda _s, _e: ("silent", "no answer"))
    assert mailqueue.flush_device(_quiet_server(root), PEER) == (0, True)
    assert reads == [f"{ids[0]}.json"]  # oldest first, and nothing past it


def test_s5_the_per_peer_bound_holds_under_concurrent_enqueues(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    real_bounds = mailqueue._bounds()  # noqa: SLF001
    monkeypatch.setattr(mailqueue, "_bounds", lambda: (real_bounds[0], 3, real_bounds[2]))
    results: list[str] = []
    barrier = threading.Barrier(12)

    def _one(index: int) -> None:
        barrier.wait()
        try:
            _enqueue(root, text=f"race {index}")
            results.append("ok")
        except MeshRefusal as refusal:
            results.append(refusal.code)

    workers = [threading.Thread(target=_one, args=(i,)) for i in range(12)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert results.count("ok") == 3 and results.count("queue_full") == 9, results
    assert len(mailqueue.pending(root, PEER)) == 3


def test_n1_an_expired_record_lends_no_id_to_a_retry(root: Path) -> None:
    from local_operator.network.projection import ROW_TTL_S

    old, _ = _enqueue(root, now=time.time() - ROW_TTL_S - 1)
    assert (
        mailqueue.find_identical(
            root,
            device_id=PEER,
            session_id=TARGET_SESSION,
            text="hello",
            sender={"session_id": SENDER},
        )
        is None
    )
    fresh, already = _enqueue(root)
    assert already is False and fresh["message_id"] != old["message_id"]


def test_m1_a_stop_between_records_ends_the_pass(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    store.save(_record(), root)
    for index in range(3):
        _enqueue(root, text=f"m{index}", now=time.time() + index)
    stop = threading.Event()
    attempted: list[str] = []

    def _attempt(_server: Any, entry: dict[str, Any]) -> tuple[str, str]:
        attempted.append(entry["message_id"])
        stop.set()
        return "delivered", ""

    monkeypatch.setattr(mailqueue, "_attempt", _attempt)
    mailqueue.flush_device(_quiet_server(root), PEER, stop=stop)
    assert len(attempted) == 1 and len(mailqueue.pending(root, PEER)) == 2


def test_a_record_whose_header_disagrees_with_its_body_is_dropped_unsent(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    entry, _ = _enqueue(root)
    path = mailqueue.peer_queue_dir(PEER, root) / f"{entry['message_id']}.json"
    body = path.read_bytes().split(b"\n")[1]
    path.write_bytes(
        json.dumps({"v": 1, "queued_at": time.time() + 9e6, "dedupe": "0" * 64}).encode()
        + b"\n"
        + body
        + b"\n"
    )
    _no_attempt(monkeypatch)
    assert mailqueue.flush_device(_no_dial_server(root), PEER) == (1, False)
    assert not path.exists()


# ---------------------------------------------------------------------------
# Review round 2: a lost reply AFTER the stream opened is AMBIGUOUS (W2-M1/S1)
# ---------------------------------------------------------------------------


def test_the_classifier_reads_only_the_relays_no_reply_code_as_ambiguous() -> None:
    assert mailqueue.classify_refusal(mailqueue.CODE_PEER_NO_REPLY) == "ambiguous"
    # Fail safe: an owner's legacy uncoded refusal and any code nobody knows are
    # ANSWERS (terminal), never a reason to retry.
    for code in ("message_refused", "not_authorised", "some_future_code", ""):
        assert mailqueue.classify_refusal(code) == "answered", code


def _viewer_frames(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every frame A's relay writes to a viewer (the stripped-marker check)."""
    seen: list[dict[str, Any]] = []
    real = relay._Stream.write_to_viewer  # noqa: SLF001

    def _spy(self: Any, frame: dict[str, Any]) -> Any:
        seen.append(dict(frame))
        return real(self, frame)

    monkeypatch.setattr(relay._Stream, "write_to_viewer", _spy)  # noqa: SLF001
    return seen


def _gate_stream_send(server_b: relay.RelayServer, server_a: relay.RelayServer) -> dict[str, Any]:
    """Lose the owner's answer to a forwarded ``net_stream send`` AFTER the stream opened.

    ``state["mode"]``:

    * ``"commit"`` — the OWNER RELAY forwards the frame (the owner admits the
      message: a row exists) but its ack is never sent, and the owner's reply
      push never reaches A: a lost ACK after an owner row;
    * ``"drop"`` — the frame is swallowed before the owner sees it: no row;
    * ``"stall"`` — the owner relay acks the send and the owner admits it (a
      row), but the owner's admission REPLY never reaches A: the sender's wait
      for it times out (``PILOT_REPLY_TIMEOUT_S``) with no ``mesh_no_reply``;
    * ``"stall_drop"`` — as ``"stall"``, but the owner never sees it: no row;
    * ``"push_error"`` — the owner never sees it and pushes ``state["error"]`` as
      its own answer to the inner request, then acks the send: an owner-runtime
      error push (legacy, uncoded — or carrying a FORGED ``mesh_no_reply``);
    * ``"relay_error"`` — the OWNER RELAY answers the forwarded send with its own
      ``error`` reply carrying ``state["error"]`` (e.g. a ``code`` it chose); the
      owner never sees the frame: no row;
    * ``None`` — everything passes.
    """
    state: dict[str, Any] = {"mode": None, "sends": 0, "error": {}, "committed": set()}
    real_dispatch = relay.RelayServer.dispatch.__get__(server_b)
    real_push = relay.RelayServer.route_stream_push.__get__(server_a)

    def dispatch(link: Any, frame: dict[str, Any]) -> Any:
        mode = state["mode"]
        if mode is None or frame.get("op") != "net_stream" or frame.get("action") != "send":
            return real_dispatch(link, frame)
        state["sends"] += 1
        if mode == "commit":
            # Armed BEFORE the owner sees it: its reply push may beat this return.
            state["committed"].add(str(frame.get("stream") or ""))
            real_dispatch(link, frame)
            return None
        if mode == "drop":
            return None
        if mode == "stall":
            state["committed"].add(str(frame.get("stream") or ""))
            return real_dispatch(link, frame)
        if mode == "stall_drop":
            return {"op": "ack", "req": frame.get("req"), "detail": {}}
        if mode == "relay_error":
            return {"op": "error", "req": frame.get("req"), **state["error"]}
        carried = frame.get("frame")
        inner: dict[str, Any] = carried if isinstance(carried, dict) else {}
        error = {"op": "error", "req": inner.get("req"), **state["error"]}
        link.send(
            {"op": "net_stream", "action": "push", "stream": frame.get("stream"), "frame": error}
        )
        return {"op": "ack", "req": frame.get("req"), "detail": {}}

    def route_stream_push(link: Any, frame: dict[str, Any]) -> bool:
        if str(frame.get("stream") or "") in state["committed"]:
            # The owner's reply push is lost with its ack — only on a stream whose
            # send was committed, so the open's welcome push still arrives.
            return True
        return bool(real_push(link, frame))

    server_b.__dict__["dispatch"] = dispatch
    server_a.__dict__["route_stream_push"] = route_stream_push
    return state


def _ungate(server_b: relay.RelayServer, server_a: relay.RelayServer) -> None:
    server_b.__dict__.pop("dispatch", None)
    server_a.__dict__.pop("route_stream_push", None)


class _QueueRig:
    """A real two-relay rig with one message queued for B while it was silent."""

    def __init__(
        self,
        request: pytest.FixtureRequest,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        name: str,
        text: str,
        *,
        prequeue: bool = True,
    ) -> None:
        import dataclasses

        from local_operator.mobile import peer_send
        from tests.unit.network import conftest as net_fixtures
        from tests.unit.network.test_session_plane import (
            _create_named_session_on_a_real_peer,
        )

        self.monkeypatch = monkeypatch
        self.capsys = capsys
        self.text = text
        self.created = _create_named_session_on_a_real_peer(
            request.getfixturevalue("devices"), monkeypatch, name=name, prompt="first"
        )
        self.server_a, self.server_b = self.created.server_a, self.created.server_b
        self.created.owner.wait_for_turn()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(self.server_a.root))
        monkeypatch.setattr(peer_send, "peer_sender_identity", lambda _pid: {"session_id": SENDER})
        # A's wait for the owner relay's answer to one forwarded frame: short, so
        # the lost reply is heard as lost in a second, not in the default bound.
        monkeypatch.setattr(
            self.server_a,
            "settings",
            dataclasses.replace(self.server_a.settings, op_wait_s=1.0),
        )
        _seed_sender(self.server_a.root)
        assert net_fixtures.wait_for(lambda: mailqueue.flusher_live(self.server_a.root))
        mailqueue._stop(self.server_a)  # noqa: SLF001 — the test drives the passes
        self.verdicts: list[tuple[str, str]] = []
        real_attempt = mailqueue._attempt  # noqa: SLF001
        server_a_root = self.server_a.root

        def _spy(server: Any, record: dict[str, Any]) -> tuple[str, str]:
            try:
                verdict = real_attempt(server, record)
            finally:
                # The rig serves B's sessions IN THIS PROCESS, and serving a dial
                # points the config env at B; the flusher and its notice are A's.
                os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(server_a_root)
            self.verdicts.append(verdict)
            return verdict

        monkeypatch.setattr(mailqueue, "_attempt", _spy)
        capsys.readouterr()  # the rig's own pairing output
        self.message_id = ""
        if prequeue:
            _silence(self.server_a, monkeypatch)
            self.cli()
            self.queued = json.loads(capsys.readouterr().out)
            assert self.queued["outcome"] == "queued_for_peer", self.queued
            self.message_id = str(self.queued["message_id"])
            _unsilence(self.server_a)
        self.gate = _gate_stream_send(self.server_b, self.server_a)

    def direct_as_a(self) -> None:
        """Keep the CLI's config env on A across a live attempt.

        The rig serves B's sessions IN THIS PROCESS and serving the dial points
        the config env at B; the queue the CLI writes afterwards is A's.
        """
        real_direct = net_cli._pilot_mailbox_direct  # noqa: SLF001
        root = str(self.server_a.root)

        async def _direct_as_a(*args: Any, **kw: Any) -> Any:
            try:
                return await real_direct(*args, **kw)
            finally:
                os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = root

        self.monkeypatch.setattr(net_cli, "_pilot_mailbox_direct", _direct_as_a)

    @property
    def peer(self) -> str:
        return str(self.created.peer_token)

    def cli(self, text: str | None = None) -> int:
        return int(
            net_cli._cmd_pilot(  # noqa: SLF001 — the act the CLI and the tool both run
                _args(peer=self.peer, text=["--", text or self.text], no_wake=True),
                verb="send",
                session_id=self.created.session_id,
            )
        )

    def pending_ids(self) -> list[str]:
        return [str(e["message_id"]) for _p, e in mailqueue.pending(self.server_a.root)]

    def rows(self, text: str | None = None) -> int:
        return _count(self.created, text or self.text)

    def close(self) -> None:
        _ungate(self.server_b, self.server_a)
        _unsilence(self.server_a)
        self.created.stop()


def test_r2_a_lost_ack_after_the_owner_row_keeps_the_record_and_replays_one_row(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """W2-M1 (i): owner commits, its answer is lost → KEPT → same-id replay → ``duplicate``."""
    from tests.unit.network import conftest as net_fixtures

    frames = _viewer_frames(monkeypatch)
    rig = _QueueRig(request, monkeypatch, capsys, "lost-ack", "kept although its ack was lost")
    try:
        rig.gate["mode"] = "commit"
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1, "the owner relay was never handed the frame"
        assert rig.verdicts[-1][0] == "ambiguous", rig.verdicts
        assert any(f.get("mesh_no_reply") is True for f in frames), "no marker reached A's viewer"
        assert net_fixtures.wait_for(lambda: rig.rows() == 1), "the owner did not commit"
        assert rig.pending_ids() == [rig.message_id], "an accepted message was dropped"
        ((_path, entry),) = mailqueue.pending(rig.server_a.root)
        assert entry["unconfirmed"]["attempts"] == 1
        assert "said" not in entry["unconfirmed"]["last_cause"]  # S4: our own words
        assert "stopped answering" not in rig.verdicts[-1][1]
        assert _sender_inbox(rig.server_a.root).count(rig.message_id) == 0, "nobody is told yet"

        rig.gate["mode"] = None
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1] == ("delivered", "duplicate"), rig.verdicts
        assert rig.pending_ids() == []
        time.sleep(0.5)
        assert rig.rows() == 1, "a replay of the same id made a second row"
    finally:
        rig.close()


def test_r3_a_send_the_owner_never_saw_survives_and_is_delivered_once(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """W2-M1 (ii): the forwarded send is dropped (no row) → KEPT → peer answers → once."""
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(request, monkeypatch, capsys, "lost-send", "kept although it never arrived")
    try:
        rig.gate["mode"] = "drop"
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1 and rig.verdicts[-1][0] == "ambiguous", rig.verdicts
        assert rig.pending_ids() == [rig.message_id]
        assert rig.rows() == 0

        rig.gate["mode"] = None
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1] == ("delivered", "delivered"), rig.verdicts
        assert rig.pending_ids() == []
        assert net_fixtures.wait_for(lambda: rig.rows() == 1)
        time.sleep(0.5)
        assert rig.rows() == 1
    finally:
        rig.close()


@pytest.mark.parametrize("forged", [False, True], ids=["legacy-uncoded", "forged-marker"])
def test_an_owner_error_push_is_terminal_even_when_it_forges_the_no_reply_marker(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    forged: bool,
) -> None:
    """W2-M1 (iii) + provenance (A/B): an owner's own uncoded error push is an ANSWER.

    A peer that writes ``mesh_no_reply`` into its push gets it stripped by A's
    relay before any viewer sees it, so it cannot buy itself a day of retries.
    """
    frames = _viewer_frames(monkeypatch)
    rig = _QueueRig(request, monkeypatch, capsys, "owner-error", "refused by the owner runtime")
    try:
        rig.gate["mode"] = "push_error"
        rig.gate["error"] = cast(dict[str, Any], {"message": "this window is not engaged"})
        if forged:
            rig.gate["error"]["mesh_no_reply"] = True
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1
        assert rig.verdicts[-1][0] == "refused", rig.verdicts
        assert "message_refused" in rig.verdicts[-1][1]
        assert not any("mesh_no_reply" in f for f in frames), "a peer's marker reached a viewer"
        assert rig.pending_ids() == []
        told = _sender_inbox(rig.server_a.root)
        notice = mailqueue.notice_message_id(rig.message_id)
        assert told.count(rig.message_id + ")") == 1, told  # one notice, once
        assert notice in told and "UNCONFIRMED" not in told
        _assert_conservative(told, refused=True)
        # n1: the quote holds the owner's words only, never this device's framing.
        assert _stored('said: "this window is not engaged"') in told, told
        assert _stored(' said: "device-b refused') not in told and "refused the message" not in told
        mailqueue.flush_once(rig.server_a)  # nothing left to retry, nobody told twice
        assert rig.gate["sends"] == 1 and _sender_inbox(rig.server_a.root) == told
        assert rig.rows() == 0
    finally:
        rig.close()


def test_a_member_removed_while_an_unconfirmed_record_waits_is_sent_nothing(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """W2-M1 (iv): the authority re-check still runs before every ambiguous retry."""
    rig = _QueueRig(request, monkeypatch, capsys, "removed-later", "never after the removal")
    try:
        rig.gate["mode"] = "drop"
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1][0] == "ambiguous" and rig.pending_ids() == [rig.message_id]
        (record,) = store.list_networks(rig.server_a.root)
        with store.mutate(record.network_id, rig.server_a.root) as live:
            member = live.member(rig.peer)
            assert member is not None
            member.removed_at = time.time()
            member.lifecycle = "expired"
            live.removed_ids.append(rig.peer)
            store.save(live, rig.server_a.root)
        rig.gate["mode"] = None
        attempts = len(rig.verdicts)
        mailqueue.flush_once(rig.server_a)
        assert len(rig.verdicts) == attempts, "a removed member was attempted"
        assert rig.gate["sends"] == 1 and rig.pending_ids() == []
        time.sleep(0.5)
        assert rig.rows() == 0
        told = _sender_inbox(rig.server_a.root)
        assert rig.message_id in told and "no longer an active member" in told
        # The earlier attempt was handed over unanswered: the notice must not say
        # "NOT delivered", nor tell the agent to resend blind.
        assert "UNCONFIRMED" in told and "Send it again if it still matters" not in told
    finally:
        rig.close()


def _spy_live_ids(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The message id each LIVE mailbox attempt put on the wire, in order."""
    ids: list[str] = []
    real = net_cli._deliver_mailbox  # noqa: SLF001

    async def _spy(deliver: Any, session_id: str, peer: str, text: str, mode: Any) -> Any:
        ids.append(str(mode.message_id))
        return await real(deliver, session_id, peer, text, mode)

    monkeypatch.setattr(net_cli, "_deliver_mailbox", _spy)
    return ids


def test_a_live_send_whose_reply_is_lost_is_queued_under_the_same_id_and_lands_once(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Queue on doubt (2026-12-09), DELIBERATELY REVERSING W2-M1 (v).

    The owner COMMITS the live frame and its reply is lost (``peer_no_reply``):
    the owner's answer is unknown, so the send is queued — under the very id the
    live attempt sent, marked unconfirmed — and the replay is the owner's
    ``duplicate``: one row. Before, this refused and asked the agent to peek
    before retrying, which is how a busy peer's messages were lost.
    """
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(request, monkeypatch, capsys, "live-lost", "lost reply", prequeue=False)
    try:
        rig.direct_as_a()
        live_ids = _spy_live_ids(monkeypatch)
        rig.gate["mode"] = "commit"
        assert rig.cli() == 1
        queued = json.loads(capsys.readouterr().out)
        assert queued["outcome"] == "queued_for_peer", queued
        assert rig.gate["sends"] == 1 and len(live_ids) == 1
        # EXACTLY-ONCE rests on this: the queued copy IS the live attempt's id.
        assert queued["message_id"] == live_ids[0], (queued, live_ids)
        assert net_fixtures.wait_for(lambda: rig.rows() == 1), "the owner did not commit"
        ((_path, entry),) = mailqueue.pending(rig.server_a.root)
        assert entry["message_id"] == live_ids[0]
        assert entry["unconfirmed"]["attempts"] == 1  # it was handed over

        rig.gate["mode"] = None
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1] == ("delivered", "duplicate"), rig.verdicts
        assert rig.pending_ids() == []
        time.sleep(0.5)
        assert rig.rows() == 1, "the queued copy of a landed send made a second row"
    finally:
        rig.close()


def test_expiry_after_an_ambiguous_attempt_says_unconfirmed_without_replay_advice(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """W2-M1 (vi): the owner may hold it — the notice says so and says LOOK first."""
    rig = _QueueRig(request, monkeypatch, capsys, "expires", "may have landed before expiry")
    try:
        rig.gate["mode"] = "commit"
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1][0] == "ambiguous"
        rig.gate["mode"] = None
        attempts = len(rig.verdicts)
        mailqueue.flush_once(rig.server_a, now=time.time() + mailqueue._bounds()[2] + 60)
        assert len(rig.verdicts) == attempts, "an expired record was replayed"
        assert rig.pending_ids() == []
        told = _sender_inbox(rig.server_a.root)
        assert told.count(rig.message_id + ")") == 1, told
        assert "UNCONFIRMED" in told and "may already have it" in told
        assert "handed it to" in told and "got no reply" in told  # the last cause, ours
        assert "Send it again if it still matters" not in told and "NOT delivered" not in told
        assert "--peek" in told and "before sending it again" in told
        assert " said: " not in told  # S4: the relay's sentence is never the peer's
    finally:
        rig.close()


#: The sender's wait for the owner's admission reply in the stall tests: long
#: enough for a loopback admission (A's relay answers its own hop within
#: ``op_wait_s`` = 1.0 s first), short enough that a stall is heard as one.
_STALL_REPLY_S = 3.0


def test_an_admission_stall_after_the_send_keeps_it_unconfirmed_and_replays_one_row(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Owner admits it but its reply misses the reply timeout → KEPT, UNCONFIRMED → one row.

    The timeout raises the same ``session_unreachable`` as a dial that never got
    through; only the handover tells them apart, and only after it may the owner
    hold the message.
    """
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(request, monkeypatch, capsys, "stalled", "admitted while its reply stalled")
    try:
        monkeypatch.setattr(net_cli, "PILOT_REPLY_TIMEOUT_S", _STALL_REPLY_S)
        rig.gate["mode"] = "stall"
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1, "the owner relay was never handed the frame"
        verdict, cause = rig.verdicts[-1]
        assert verdict == "ambiguous" and "did not confirm it" in cause, rig.verdicts
        assert net_fixtures.wait_for(lambda: rig.rows() == 1), "the owner did not commit"
        assert rig.pending_ids() == [rig.message_id], "an admitted message was dropped"
        ((_path, entry),) = mailqueue.pending(rig.server_a.root)
        assert entry["unconfirmed"]["attempts"] == 1
        assert "did not confirm it" in entry["unconfirmed"]["last_cause"]
        assert _sender_inbox(rig.server_a.root).count(rig.message_id) == 0, "nobody told yet"

        rig.gate["mode"] = None
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1] == ("delivered", "duplicate"), rig.verdicts
        assert rig.pending_ids() == []
        time.sleep(0.5)
        assert rig.rows() == 1, "a replay of the same id made a second row"
    finally:
        rig.close()


def test_an_admission_stall_that_never_commits_expires_unconfirmed(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A handed-over send that times out is never "NOT delivered" on expiry (W2 follow-on).

    Negative control: before the handover was tracked this attempt read as plain
    silence, the record stayed unmarked, and the expiry notice said "NOT
    delivered … Send it again" about a message the owner may have held.
    """
    rig = _QueueRig(request, monkeypatch, capsys, "stall-expires", "stalled then expired")
    try:
        monkeypatch.setattr(net_cli, "PILOT_REPLY_TIMEOUT_S", _STALL_REPLY_S)
        rig.gate["mode"] = "stall_drop"
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1 and rig.verdicts[-1][0] == "ambiguous", rig.verdicts
        assert rig.pending_ids() == [rig.message_id]
        rig.gate["mode"] = None
        attempts = len(rig.verdicts)
        mailqueue.flush_once(rig.server_a, now=time.time() + mailqueue._bounds()[2] + 60)
        assert len(rig.verdicts) == attempts, "an expired record was replayed"
        assert rig.pending_ids() == []
        told = _sender_inbox(rig.server_a.root)
        assert told.count(rig.message_id + ")") == 1, told
        assert "UNCONFIRMED" in told and "may already have it" in told
        assert "Send it again if it still matters" not in told and "NOT delivered" not in told
        assert "before sending it again" in told
        assert rig.rows() == 0
    finally:
        rig.close()


def test_a_record_that_only_met_a_down_link_expires_without_claiming_non_delivery(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Silence BEFORE anything was sent stays silence: unmarked, kept, then expired.

    DELIBERATELY CHANGED in round 3 (was ``…_still_expires_not_delivered``): an
    unmarked record is not proof of non-delivery (review W3-M1/W3-M2 — the mark
    is best effort and written after the attempt), so even this expiry says "no
    confirmed delivery" and asks the agent to look before resending.
    """
    rig = _QueueRig(request, monkeypatch, capsys, "link-down", "never left this device")
    try:
        _silence(rig.server_a, monkeypatch)
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts and rig.verdicts[-1][0] == "silent", rig.verdicts
        assert rig.gate["sends"] == 0
        ((_path, entry),) = mailqueue.pending(rig.server_a.root)
        assert "unconfirmed" not in entry
        mailqueue.flush_once(rig.server_a, now=time.time() + mailqueue._bounds()[2] + 60)
        assert rig.pending_ids() == []
        told = _sender_inbox(rig.server_a.root)
        assert told.count(rig.message_id + ")") == 1, told
        assert "UNCONFIRMED" not in told
        _assert_conservative(told)
    finally:
        rig.close()


def test_a_live_queue_send_that_stalls_after_the_send_is_queued_unconfirmed(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--queue``: the live attempt's own post-handover timeout queues a MARKED copy.

    The live refusal is unchanged (still queued as before, same receipt); only
    the stored record learns the owner may hold it.
    """
    rig = _QueueRig(request, monkeypatch, capsys, "live-stall", "the first queued one")
    try:
        monkeypatch.setattr(net_cli, "PILOT_REPLY_TIMEOUT_S", _STALL_REPLY_S)
        rig.gate["mode"] = "stall_drop"
        # The rig serves B's sessions IN THIS PROCESS and serving the dial points
        # the config env at B; the queue the CLI writes afterwards is A's.
        real_direct = net_cli._pilot_mailbox_direct  # noqa: SLF001

        async def _direct_as_a(*args: Any, **kw: Any) -> Any:
            try:
                return await real_direct(*args, **kw)
            finally:
                os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(rig.server_a.root)

        monkeypatch.setattr(net_cli, "_pilot_mailbox_direct", _direct_as_a)
        live = "sent live, its admission stalled"
        rig.cli(live)
        queued = json.loads(capsys.readouterr().out)
        assert queued["outcome"] == "queued_for_peer", queued
        assert rig.gate["sends"] == 1
        marks = {
            str(e["message_id"]): e.get("unconfirmed")
            for _p, e in mailqueue.pending(rig.server_a.root)
        }
        assert marks[rig.message_id] is None, "the link-down copy was marked"
        mark = marks[str(queued["message_id"])]
        assert mark is not None and mark["attempts"] == 1, marks
    finally:
        rig.close()


@pytest.mark.parametrize(
    "raised",
    [
        MeshRefusal("session_unreachable", "too busy to confirm the message within 60s"),
        MeshRefusal("relay_unavailable", "this device's relay did not answer"),
        TimeoutError(),
        OSError("owner connection lost"),
    ],
    ids=["reply-timeout", "local-relay", "act-bound", "unexpected"],
)
@pytest.mark.parametrize("handed_over", [True, False], ids=["after-send", "before-send"])
def test_a_non_answer_is_ambiguous_exactly_when_the_frame_was_handed_over(
    root: Path, monkeypatch: pytest.MonkeyPatch, raised: BaseException, handed_over: bool
) -> None:
    store.save(_record(), root)
    entry, _ = _enqueue(root)
    calls = _attempt_raising(monkeypatch, raised, handed_over=handed_over)
    assert mailqueue.flush_device(_quiet_server(root), PEER) == (0, True)
    assert calls == [entry["message_id"]]
    ((_path, kept),) = mailqueue.pending(root, PEER)
    assert kept["message_id"] == entry["message_id"]
    if handed_over:
        assert kept["unconfirmed"]["attempts"] == 1
        assert kept["unconfirmed"]["last_cause"] == mailqueue.handed_over_cause("macbook")
    else:
        assert "unconfirmed" not in kept


def test_an_owner_answer_after_the_handover_is_still_terminal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    _enqueue(root)
    _attempt_raising(monkeypatch, MeshRefusal("not_authorised", "no"), handed_over=True)
    monkeypatch.setattr(mailqueue, "notify_sender", lambda _e, _why, **_kw: "ok")
    assert mailqueue.flush_device(_quiet_server(root), PEER) == (1, False)
    assert mailqueue.pending(root, PEER) == []


@pytest.mark.parametrize("handed_over", [True, False])
def test_the_cli_queue_marks_its_copy_only_after_a_handover(
    root: Path, monkeypatch: pytest.MonkeyPatch, handed_over: bool
) -> None:
    store.save(_record(), root)
    monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: True)
    mode = _mode()
    mode.handed_over = handed_over
    payload, lines = net_cli._queue_unanswered(  # noqa: SLF001
        _silent("session_unreachable"), mode, peer=PEER, text="hi"
    )
    assert payload["outcome"] == "queued_for_peer"  # the receipt is unchanged
    assert lines[0].startswith("queued — macbook isn't answering")
    ((_path, kept),) = mailqueue.pending(root, PEER)
    assert ("unconfirmed" in kept) is handed_over


def test_a_peer_supplied_peer_unreachable_engage_code_is_an_answer(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """W2-m2 negative control: a PEER returning ``peer_unreachable`` is not silence.

    Its engage refusal arrives without A's ``mesh_no_reply`` marker, so a live
    ``--queue`` send is not queued and a queued copy is dropped, not retried.
    """
    rig = _QueueRig(request, monkeypatch, capsys, "peer-says-gone", "the queued copy")
    real_dispatch = relay.RelayServer.dispatch.__get__(rig.server_b)
    engages: list[int] = []

    def dispatch(link: Any, frame: dict[str, Any]) -> Any:
        if frame.get("op") == "net_session_engage":
            engages.append(1)
            return {
                "op": "error",
                "req": frame.get("req"),
                "code": "peer_unreachable",
                "message": "that runtime is unreachable from here",
            }
        return real_dispatch(link, frame)

    rig.server_b.__dict__["dispatch"] = dispatch
    try:
        with pytest.raises(MeshRefusal) as refused:
            rig.cli("sent live to a peer that says unreachable")
        assert engages, "the engage never reached the peer"
        assert refused.value.code == "session.peer_refused", refused.value.code
        assert not isinstance(refused.value, net_cli._PeerSilent)  # noqa: SLF001
        assert rig.pending_ids() == [rig.message_id], "a peer's answer was queued"
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1][0] == "refused", rig.verdicts
        assert rig.pending_ids() == []
    finally:
        rig.close()


def test_the_relay_marks_no_reply_only_when_the_owner_never_answered() -> None:
    """(vii): ``mesh_no_reply`` is written for ``reply is None`` and nothing else."""

    class _Link:
        def __init__(self, reply: dict[str, Any] | None) -> None:
            self.reply = reply

        def request(self, _frame: dict[str, Any], timeout: float | None = None) -> Any:
            return self.reply

    def _forward(reply: dict[str, Any] | None) -> list[dict[str, Any]]:
        written: list[dict[str, Any]] = []
        stream = SimpleNamespace(link=_Link(reply), stream_id="s1", write_to_viewer=written.append)
        server = object.__new__(relay.RelayServer)
        server.__dict__.update(
            settings=SimpleNamespace(op_wait_s=1.0),
            _next_relay_req=lambda: 7,
            _close_stream=lambda *_a, **_k: None,
        )
        server._forward_stream_frame(  # noqa: SLF001
            cast(Any, stream), {"req": 3, "op": "peer_message"}
        )
        return written

    (silent,) = _forward(None)
    assert silent["mesh_no_reply"] is True and silent["req"] == 3
    assert "mesh_refusal_code" not in silent
    (coded,) = _forward({"op": "error", "code": "not_authorised", "message": "no"})
    assert "mesh_no_reply" not in coded and coded["mesh_refusal_code"] == "not_authorised"
    (uncoded,) = _forward({"op": "error", "message": "no"})
    assert "mesh_no_reply" not in uncoded and uncoded["mesh_refusal_code"] == "not_authorised"
    assert _forward({"op": "ack", "req": 7}) == []


def test_a_peer_push_never_carries_the_no_reply_marker_to_a_viewer() -> None:
    written: list[dict[str, Any]] = []
    link = cast(Any, object())
    stream = SimpleNamespace(write_to_viewer=written.append)
    server = object.__new__(relay.RelayServer)
    server.__dict__["_stream_for"] = lambda lk, sid: stream if (lk, sid) == (link, "s1") else None
    pushed = {"op": "error", "req": 3, "message": "no", "mesh_no_reply": True}
    assert server.route_stream_push(link, {"stream": "s1", "frame": pushed}) is True
    assert written == [{"op": "error", "req": 3, "message": "no"}]
    assert pushed["mesh_no_reply"] is True  # a copy is written; the peer's frame is untouched
    assert server.route_stream_push(link, {"stream": "s2", "frame": pushed}) is False


@pytest.mark.parametrize(
    "raised, marked",
    [
        (lambda: relay._PeerNoReply("peer_unreachable", "x stopped answering"), True),
        (lambda: relay._PeerNotAsked("peer_unreachable", "x was not asked"), True),
        (lambda: MeshRefusal("peer_unreachable", "the peer's own words"), False),
        (lambda: MeshRefusal("not_authorised", "no"), False),
    ],
    ids=["no-reply", "not-asked", "peer-returned", "coded"],
)
def test_the_control_answer_marks_only_this_relays_own_no_answer(raised: Any, marked: bool) -> None:
    """W2-m2: decided by TYPE at the control seam; a peer's own code stays unmarked."""
    server = object.__new__(relay.RelayServer)

    def handler(_frame: dict[str, Any]) -> Any:
        raise raised()

    server.__dict__["_control_handlers"] = lambda: {"probe_op": handler}
    reply = server.control_dispatch("probe_op", {"req": 1})
    assert reply["op"] == "error" and reply["code"] == raised().code
    assert ("mesh_no_reply" in reply) is marked and reply.get("mesh_no_reply", True) is True


def test_a_no_link_engage_is_still_never_a_lost_create() -> None:
    """``_PeerNotAsked`` is not a ``_PeerNoReply``: a create never sent is never settled."""
    assert not issubclass(relay._PeerNotAsked, relay._PeerNoReply)  # noqa: SLF001
    assert issubclass(relay._PeerNotAsked, MeshRefusal)  # noqa: SLF001


def test_the_send_mailbox_maps_the_relays_no_reply_to_its_own_code() -> None:
    import asyncio

    from local_operator.network.projection import RemoteNoReply

    async def deliver(*_a: Any, **_k: Any) -> Any:
        raise RemoteNoReply("the device holding that session stopped answering")

    async def owner_says_no(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("this window is not engaged")

    mode = net_cli._MailboxMode(wake=True, now=False, sender={})  # noqa: SLF001
    send = net_cli._deliver_mailbox  # noqa: SLF001
    with pytest.raises(MeshRefusal) as lost:
        asyncio.run(send(deliver, TARGET_SESSION, "macbook", "hi", mode))
    assert lost.value.code == mailqueue.CODE_PEER_NO_REPLY
    # Queue on doubt (2026-12-09): a lost reply leaves the answer unknown.
    assert net_cli._queue_worthy(lost.value) is True  # noqa: SLF001
    with pytest.raises(MeshRefusal) as answered:
        asyncio.run(send(owner_says_no, TARGET_SESSION, "macbook", "hi", mode))
    assert answered.value.code == "message_refused"


def test_the_client_raises_no_reply_only_for_the_marker() -> None:
    from local_operator.network import projection

    client = object.__new__(projection.RemoteSessionClient)
    with pytest.raises(projection.RemoteNoReply):
        client._raise_for_reply_error(  # noqa: SLF001
            {"op": "error", "message": "gone", "mesh_no_reply": True}
        )
    for frame in (
        {"op": "error", "message": "gone"},
        {"op": "error", "message": "gone", "mesh_no_reply": "yes"},
    ):
        with pytest.raises(RuntimeError) as plain:
            client._raise_for_reply_error(frame)  # noqa: SLF001
        assert not isinstance(plain.value, projection.RemoteNoReply)
    with pytest.raises(projection.RemoteStreamRefusal):
        client._raise_for_reply_error(  # noqa: SLF001
            {"op": "error", "message": "no", "mesh_refusal_code": "not_authorised"}
        )


def test_an_unconfirmed_mark_survives_on_disk_and_never_resurrects_a_dropped_record(
    root: Path,
) -> None:
    store.save(_record(), root)
    entry, _ = _enqueue(root)
    name = f"{entry['message_id']}.json"
    qfd = os.open(mailqueue.peer_queue_dir(PEER, root), os.O_RDONLY)
    try:
        assert mailqueue._mark_unconfirmed(qfd, name, entry, "cause one")  # noqa: SLF001
        ((path, stored),) = mailqueue.pending(root, PEER)
        assert stored["unconfirmed"]["attempts"] == 1
        assert mailqueue.verify_entry(path, stored) == ""  # outside the binding
        assert mailqueue._mark_unconfirmed(qfd, name, stored, "cause two")  # noqa: SLF001
        assert mailqueue.pending(root, PEER)[0][1]["unconfirmed"] == {
            **mailqueue.pending(root, PEER)[0][1]["unconfirmed"],
            "attempts": 2,
            "last_cause": "cause two",
        }
        mailqueue.drop_message(root, PEER, entry["message_id"])
        assert not mailqueue._mark_unconfirmed(qfd, name, stored, "late")  # noqa: SLF001
        assert mailqueue.pending(root, PEER) == []
    finally:
        os.close(qfd)


def test_n1_stale_stages_are_swept_under_the_lock_and_nothing_else_is(
    root: Path, tmp_path: Path
) -> None:
    store.save(_record(), root)
    _enqueue(root, text="first")
    device = mailqueue.peer_queue_dir(PEER, root)
    stage = device / f".peer-{'1' * 32}.json.{'2' * 16}.tmp"
    stage.write_bytes(b"torn")
    keep = device / "notes.txt"
    keep.write_text("not ours")
    outside = tmp_path / "victim"
    outside.write_text("victim")
    linked = device / f".peer-{'3' * 32}.json.{'4' * 16}.tmp"
    linked.symlink_to(outside)
    _enqueue(root, text="second")  # the sweep runs under the device lock here
    assert not stage.exists()
    assert keep.read_text() == "not ours" and linked.is_symlink()
    assert outside.read_text() == "victim"
    assert len(mailqueue.pending(root, PEER)) == 2


def test_m_a_a_queue_write_failure_is_a_refusal_sentence(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: True)

    def _full(*_a: Any, **_k: Any) -> Any:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(mailqueue, "enqueue", _full)
    mailbox = net_cli._MailboxMode(wake=True, now=False, sender={})  # noqa: SLF001
    mailbox.address = TARGET_SESSION
    from local_operator.mobile.peer_send import mint_peer_message_id

    mailbox.message_id = mint_peer_message_id()
    silent = net_cli._PeerSilent(  # noqa: SLF001
        "peer_unreachable", "macbook did not answer", session_id=TARGET_SESSION, device_id=PEER
    )
    with pytest.raises(MeshRefusal) as refused:
        net_cli._queue_unanswered(silent, mailbox, peer=PEER, text="hi")  # noqa: SLF001
    assert refused.value.code == "peer_unreachable"
    assert "it was NOT queued" in refused.value.sentence
    assert "No space left on device" in refused.value.sentence


# ---------------------------------------------------------------------------
# Round 3 (PR #4956 W3-M1/W3-M2, m1, m2): no terminal notice claims
# non-delivery, and a peer-supplied "no reply" code is the peer's answer
# ---------------------------------------------------------------------------


def _expire(rig: _QueueRig) -> str:
    """One pass at a moment past the record's expiry; returns the sender's inbox."""
    attempts = len(rig.verdicts)
    rig.gate["mode"] = None
    mailqueue.flush_once(rig.server_a, now=time.time() + mailqueue._bounds()[2] + 60)
    assert len(rig.verdicts) == attempts, "an expired record was replayed"
    assert rig.pending_ids() == []
    told = _sender_inbox(rig.server_a.root)
    assert told.count(rig.message_id + ")") == 1, told  # one notice, once
    return told


def test_w3_a_lost_ack_whose_mark_cannot_be_written_never_expires_as_not_delivered(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """(a) The owner commits, its ack is lost, and the mark write gets a REAL EACCES.

    The record survives UNMARKED although the owner holds the message: the
    expiry notice must still not say "NOT delivered … Send it again".
    """
    import stat as stat_mod

    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(request, monkeypatch, capsys, "mark-eacces", "committed, its mark refused")
    try:
        ((path, _entry),) = mailqueue.pending(rig.server_a.root)
        device_dir = path.parent
        mode = stat_mod.S_IMODE(device_dir.stat().st_mode)
        rig.gate["mode"] = "commit"
        device_dir.chmod(0o500)  # the mark's stage file cannot be created: EACCES
        try:
            mailqueue.flush_once(rig.server_a)
        finally:
            device_dir.chmod(mode)
        assert rig.gate["sends"] == 1 and rig.verdicts[-1][0] == "ambiguous", rig.verdicts
        assert net_fixtures.wait_for(lambda: rig.rows() == 1), "the owner did not commit"
        ((_path, entry),) = mailqueue.pending(rig.server_a.root)
        assert "unconfirmed" not in entry, "the mark was written; this test proves nothing"
        told = _expire(rig)
        assert "UNCONFIRMED" not in told  # no mark to quote
        _assert_conservative(told)
        assert rig.rows() == 1
    finally:
        rig.close()


class _Crash(BaseException):
    """The process dying between the handover and the mark (never caught as Exception)."""


def test_w3_a_crash_between_the_handover_and_the_mark_never_expires_as_not_delivered(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(b) Handed over, then the relay dies before ``_mark_unconfirmed``; reopened later."""
    store.save(_record(), root)
    _seed_sender(root)
    entry, _ = _enqueue(root)
    _attempt_raising(
        monkeypatch, MeshRefusal(mailqueue.CODE_PEER_NO_REPLY, "no reply"), handed_over=True
    )
    real_mark = mailqueue._mark_unconfirmed  # noqa: SLF001

    def _die(*_a: Any, **_k: Any) -> bool:
        raise _Crash()

    monkeypatch.setattr(mailqueue, "_mark_unconfirmed", _die)
    with pytest.raises(_Crash):
        mailqueue.flush_device(_quiet_server(root), PEER)
    # The "restarted" relay: the real code again, and the record as the crash left it.
    monkeypatch.setattr(mailqueue, "_mark_unconfirmed", real_mark)
    _no_attempt(monkeypatch)
    ((_path, kept),) = mailqueue.pending(root, PEER)
    assert kept["message_id"] == entry["message_id"] and "unconfirmed" not in kept
    expired = time.time() + mailqueue._bounds()[2] + 60  # noqa: SLF001
    assert mailqueue.flush_device(_no_dial_server(root), PEER, now=expired) == (1, False)
    told = _sender_inbox(root)
    assert told.count(entry["message_id"] + ")") == 1, told
    _assert_conservative(told)


def test_w3_m1_an_identical_retry_reusing_the_queued_id_whose_reply_is_lost_is_never_not_delivered(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """(c) Queued id X; an IDENTICAL ``--queue`` retry reuses X; owner commits; reply lost.

    The retry's lost reply is doubt, so it answers ``queued_for_peer`` with
    ``already_queued`` (2026-12-09; it raised ``peer_no_reply`` before) and is
    NOT queued again — X is already there; X then expires. Before round 3
    nothing marked X and the notice said "NOT delivered … Send it again" about a
    message the owner held.
    """
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(request, monkeypatch, capsys, "reuse-lost", "queued, then retried identically")
    try:
        # The rig serves B's sessions IN THIS PROCESS and serving the dial points
        # the config env at B; the queue the CLI marks afterwards is A's.
        real_direct = net_cli._pilot_mailbox_direct  # noqa: SLF001

        async def _direct_as_a(*args: Any, **kw: Any) -> Any:
            try:
                return await real_direct(*args, **kw)
            finally:
                os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(rig.server_a.root)

        monkeypatch.setattr(net_cli, "_pilot_mailbox_direct", _direct_as_a)
        rig.gate["mode"] = "commit"
        assert rig.cli() == 1  # identical sender, target and words: reuses X
        again = json.loads(capsys.readouterr().out)
        assert again["outcome"] == "queued_for_peer", again
        assert again["message_id"] == rig.message_id, "the retry did not reuse the queued id"
        assert again["already_queued"] is True
        assert rig.gate["sends"] == 1
        assert net_fixtures.wait_for(lambda: rig.rows() == 1), "the owner did not commit"
        assert rig.pending_ids() == [rig.message_id]
        ((_path, entry),) = mailqueue.pending(rig.server_a.root)
        assert entry["unconfirmed"]["attempts"] == 1, entry  # informational mark
        told = _expire(rig)
        _assert_conservative(told)
        assert "UNCONFIRMED" in told and "may already have it" in told
        assert rig.rows() == 1
    finally:
        rig.close()


_PEER_NO_ANSWER_CODES = ("peer_no_reply", "peer_unreachable", "session_unreachable")


@pytest.mark.parametrize("code", _PEER_NO_ANSWER_CODES)
@pytest.mark.parametrize("path", ["owner-push", "owner-relay-error"])
def test_m1_a_peer_asserting_no_reply_or_unreachable_has_answered(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    code: str,
    path: str,
) -> None:
    """(e) A ``mesh_refusal_code`` is the PEER's word: terminal, attributed, never retried.

    Only THIS relay's stripped-then-asserted ``mesh_no_reply`` is a no-reply.
    """
    words = "that session is gone from here"
    rig = _QueueRig(request, monkeypatch, capsys, f"says-{code[:12]}", "answered by the peer")
    try:
        if path == "owner-push":
            rig.gate["mode"] = "push_error"
            rig.gate["error"] = {"message": words, "mesh_refusal_code": code}
        else:
            rig.gate["mode"] = "relay_error"
            rig.gate["error"] = {"code": code, "message": words}
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1
        verdict, why = rig.verdicts[-1]
        assert verdict == "refused", rig.verdicts
        assert "refused it (message_refused)" in why and f'said: "{words}"' in why, why
        assert rig.pending_ids() == [], "a peer's answer was kept for a retry"
        mailqueue.flush_once(rig.server_a)  # nothing left to retry
        assert rig.gate["sends"] == 1
        told = _sender_inbox(rig.server_a.root)
        assert told.count(rig.message_id + ")") == 1, told
        _assert_conservative(told, refused=True)
        assert _stored(f'said: "{words}"') in told and "refused the message" not in told
        assert rig.rows() == 0
    finally:
        rig.close()


@pytest.mark.parametrize("code", [*_PEER_NO_ANSWER_CODES, "relay_unavailable", ""])
def test_m1_the_mailbox_send_reports_any_peer_code_as_an_answer(code: str) -> None:
    """The live CLI keeps its sentence; only the code changes, and never to silence."""
    import asyncio

    from local_operator.network.projection import RemoteStreamRefusal

    async def deliver(*_a: Any, **_k: Any) -> Any:
        raise RemoteStreamRefusal(code, "that session is gone from here")

    mode = net_cli._MailboxMode(wake=True, now=False, sender={})  # noqa: SLF001
    with pytest.raises(MeshRefusal) as answered:
        asyncio.run(
            net_cli._deliver_mailbox(deliver, TARGET_SESSION, "macbook", "hi", mode)  # noqa: SLF001
        )
    expected = "not_authorised" if code == "" else "message_refused"
    assert answered.value.code == expected
    assert mailqueue.classify_refusal(answered.value.code) == "answered"
    assert net_cli._queue_worthy(answered.value) is False  # noqa: SLF001
    assert answered.value.sentence == "macbook refused the message: that session is gone from here"
    assert getattr(answered.value, "peer_words", None) == "that session is gone from here"


def test_m2_an_owner_typed_admission_refusal_is_an_answer() -> None:
    """(f) unit: ``attachment_missing`` decodes to a ``ValueError``; it is terminal."""
    import asyncio

    from local_operator.session.errors import AttachmentMissing

    async def deliver(*_a: Any, **_k: Any) -> Any:
        raise AttachmentMissing(filename="plan.pdf")

    mode = net_cli._MailboxMode(wake=True, now=False, sender={})  # noqa: SLF001
    with pytest.raises(MeshRefusal) as answered:
        asyncio.run(
            net_cli._deliver_mailbox(deliver, TARGET_SESSION, "macbook", "hi", mode)  # noqa: SLF001
        )
    assert answered.value.code == "attachment_missing"
    assert mailqueue.classify_refusal(answered.value.code) == "answered"
    assert net_cli._queue_worthy(answered.value) is False  # noqa: SLF001
    assert "plan.pdf" in answered.value.sentence


def test_m2_a_queued_copy_the_owner_refuses_for_a_missing_attachment_is_dropped(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """(f) real rig: the owner's ``error_code: attachment_missing`` push is terminal."""
    rig = _QueueRig(request, monkeypatch, capsys, "attach-missing", "refers to a missing file")
    try:
        rig.gate["mode"] = "push_error"
        rig.gate["error"] = {
            "message": "missing",
            "error_code": "attachment_missing",
            "error_name": "plan.pdf",
        }
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1
        verdict, why = rig.verdicts[-1]
        assert verdict == "refused" and "(attachment_missing)" in why, rig.verdicts
        assert rig.pending_ids() == []
        mailqueue.flush_once(rig.server_a)
        assert rig.gate["sends"] == 1, "an owner answer was retried"
        told = _sender_inbox(rig.server_a.root)
        assert told.count(rig.message_id + ")") == 1, told
        _assert_conservative(told, refused=True)
        assert "plan.pdf" in told
    finally:
        rig.close()


# ---------------------------------------------------------------------------
# Queue on doubt (2026-12-09): refuse a --queue send only on POSITIVE evidence
# ---------------------------------------------------------------------------
#
# The incident (v0.118.41, node2 -> the Mac): ``send(session=<id>, peer=<mac>)``
# found a CACHED row saying unreachable; the queue was used only if a second
# catalogue read PROVED silence, so a second read that itself timed out under
# load answered "unreachable (asked, and it did not answer)" and nothing was
# queued, and a peer that answered that read was refused without a live try.

_UNREACHABLE = "asked, and it did not answer"


def _cache_unreachable(rig: _QueueRig) -> None:
    """Leave the sender's cached row for the target saying UNREACHABLE.

    The row is the real one a listing read produced; only its reachability is
    the stale memory the incident's cache held.
    """
    from local_operator.session import peer_rows, remote_open

    root = Path(str(rig.server_a.root))
    row = remote_open.remote_row_for(rig.created.session_id, root)
    assert row is not None and row.reachable, row
    peer_rows.seed_peer_row(root, row._replace(reachable=False, unreachable_reason=_UNREACHABLE))
    cached = peer_rows.peer_session_row(rig.created.session_id, root)
    assert cached is not None and cached.reachable is False


def _stall_catalogue(
    rig: _QueueRig, monkeypatch: pytest.MonkeyPatch, *, facts: bool = True
) -> dict[str, Any]:
    """A's relay takes longer to answer a catalogue read than the client waits.

    A REAL control-socket timeout (the sender's relay too loaded to answer in
    time): the relay's own ``peer_session_rows`` handler blocks until released,
    and the client deadline every catalogue reader shares
    (``relay.LISTING_CLIENT_TIMEOUT_S``) is cut to one second so it expires.
    ``state["stall"]`` toggles it; ``state["reads"]`` counts the reads that hit it.

    ``facts`` (default) stalls the EXACT-ID ask too (``peer_session_facts``,
    which ``peer_rows.owner_session_row`` sends when the listing misses), so
    "every catalogue read fails" still means the owner could not be read at
    all. ``facts=False`` leaves that ask answering: the listing failed but the
    owner can still be asked about the one id. ``state["facts"]`` counts the
    exact asks that hit the stall.
    """
    import threading

    server = rig.server_a
    real = relay.RelayServer._ctl_peer_session_rows.__get__(server)  # noqa: SLF001
    real_facts = relay.RelayServer._ctl_peer_facts.__get__(server)  # noqa: SLF001
    state: dict[str, Any] = {
        "stall": True,
        "reads": 0,
        "facts": 0,
        "release": threading.Event(),
    }

    def _slow(frame: dict[str, Any]) -> Any:
        if state["stall"]:
            state["reads"] += 1
            state["release"].wait(10.0)
        return real(frame)

    def _slow_facts(frame: dict[str, Any]) -> Any:
        if state["stall"]:
            state["facts"] += 1
            state["release"].wait(10.0)
        return real_facts(frame)

    server.__dict__["_ctl_peer_session_rows"] = _slow
    if facts:
        server.__dict__["_ctl_peer_facts"] = _slow_facts
    monkeypatch.setattr(relay, "LISTING_CLIENT_TIMEOUT_S", 1.0)
    return state


def _unstall(rig: _QueueRig, state: dict[str, Any]) -> None:
    state["stall"] = False
    state["release"].set()
    rig.server_a.__dict__.pop("_ctl_peer_session_rows", None)
    rig.server_a.__dict__.pop("_ctl_peer_facts", None)


def _log_rows(root: Path, event: str) -> list[dict[str, Any]]:
    """The rows ``lop network log --json`` prints for ``event`` (the real reader)."""
    args = argparse.Namespace(
        export=None, since=None, follow=False, limit=200, network=None, json=True
    )
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert net_cli._cmd_log(args) == 0  # noqa: SLF001
    records = json.loads(out.getvalue())["records"]
    del root  # read through LOCAL_OPERATOR_CONFIG_DIR, as the command does
    return [r for r in records if r.get("event") == event]


def test_doubt_a_failed_second_read_queues_and_the_message_lands_once(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """THE INCIDENT: cached-unreachable row + a second read that timed out -> QUEUED."""
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(
        request, monkeypatch, capsys, "doubt-read", "held through a slow read", prequeue=False
    )
    stall: dict[str, Any] = {}
    try:
        _cache_unreachable(rig)
        stall = _stall_catalogue(rig, monkeypatch)
        assert rig.cli() == 1
        queued = json.loads(capsys.readouterr().out)
        assert queued["outcome"] == "queued_for_peer", queued
        assert stall["reads"] >= 1, "the second read never reached the relay"
        assert rig.gate["sends"] == 0 and rig.rows() == 0
        assert rig.pending_ids() == [queued["message_id"]]

        # The event log: one queued row with the code, why, and the elapsed time.
        (row,) = _log_rows(rig.server_a.root, "session.send_queued")
        assert row["session_id"] == rig.created.session_id and row["subject"] == rig.peer
        detail = row["detail"]
        assert detail["code"] == "peer_unreachable"
        assert detail["basis"] == "read_failed:relay_unavailable"
        assert detail["message_id"] == queued["message_id"]
        assert 1.0 <= detail["elapsed_s"] < 60.0, detail  # it waited out the read
        assert _log_rows(rig.server_a.root, "session.send_refused") == []

        _unstall(rig, stall)
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1] == ("delivered", "delivered"), rig.verdicts
        assert rig.pending_ids() == []
        assert net_fixtures.wait_for(lambda: rig.rows() == 1)
        time.sleep(0.5)
        assert rig.rows() == 1
    finally:
        if stall:
            _unstall(rig, stall)
        rig.close()


def test_doubt_an_owner_that_answered_with_a_refusal_is_refused_and_nothing_queued(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Positive evidence: the owner ANSWERED the second read with ``not_authorised``."""
    rig = _QueueRig(
        request, monkeypatch, capsys, "doubt-answer", "the owner says no", prequeue=False
    )
    try:
        _cache_unreachable(rig)
        (record,) = store.list_networks(rig.server_a.root)
        refusing = _RefusingLink(
            rig.peer,
            record.network_id,
            {"op": "error", "code": "not_authorised", "message": "refused"},
        )
        rig.server_a.__dict__["_ensure_link_with_reason"] = lambda _d, probe_timeout_s=None: (
            refusing,
            "",
        )
        with pytest.raises(MeshRefusal) as refused:
            rig.cli()
        assert not isinstance(refused.value, net_cli._PeerSilent)  # noqa: SLF001
        assert refused.value.code == "peer_unreachable"
        assert "NOT queued" not in refused.value.sentence  # refused outright, never tried
        assert mailqueue.pending(rig.server_a.root) == []
        assert rig.gate["sends"] == 0 and rig.rows() == 0
        (row,) = _log_rows(rig.server_a.root, "session.send_refused")
        assert row["detail"]["code"] == "peer_unreachable"
        assert row["detail"]["elapsed_s"] >= 0.0 and row["outcome"] == "refused"
        assert _log_rows(rig.server_a.root, "session.send_queued") == []
    finally:
        rig.server_a.__dict__.pop("_ensure_link_with_reason", None)
        rig.close()


def test_doubt_a_peer_reachable_on_the_second_read_gets_a_live_delivery(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A device that just ANSWERED is never "unreachable": re-read once, deliver live."""
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(request, monkeypatch, capsys, "doubt-live", "delivered live", prequeue=False)
    try:
        _cache_unreachable(rig)
        rig.direct_as_a()
        assert rig.cli() == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True and payload["outcome"] == "delivered", payload
        assert net_fixtures.wait_for(lambda: rig.rows() == 1)
        assert mailqueue.pending(rig.server_a.root) == []
    finally:
        rig.close()


def test_doubt_reachable_then_a_live_attempt_that_times_out_is_queued_and_lands_once(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reachable on the second read, but the live attempt's reply times out -> QUEUED."""
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(request, monkeypatch, capsys, "doubt-stall", "stalled live", prequeue=False)
    try:
        _cache_unreachable(rig)
        rig.direct_as_a()
        live_ids = _spy_live_ids(monkeypatch)
        monkeypatch.setattr(net_cli, "PILOT_REPLY_TIMEOUT_S", _STALL_REPLY_S)
        rig.gate["mode"] = "stall_drop"
        assert rig.cli() == 1
        queued = json.loads(capsys.readouterr().out)
        assert queued["outcome"] == "queued_for_peer", queued
        assert rig.gate["sends"] == 1 and queued["message_id"] == live_ids[0]
        assert rig.rows() == 0
        (row,) = _log_rows(rig.server_a.root, "session.send_queued")
        assert row["detail"]["code"] == "session_unreachable"
        assert row["detail"]["basis"] == "live:silent"

        rig.gate["mode"] = None
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1] == ("delivered", "delivered"), rig.verdicts
        assert rig.pending_ids() == []
        assert net_fixtures.wait_for(lambda: rig.rows() == 1)
        time.sleep(0.5)
        assert rig.rows() == 1
    finally:
        rig.close()


def test_doubt_an_unresolved_id_whose_catalogue_read_failed_is_queued(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No cached row, and every catalogue read times out: QUEUED, then delivered once."""
    from local_operator.session import peer_rows
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(
        request, monkeypatch, capsys, "doubt-unres", "an id nobody could resolve", prequeue=False
    )
    stall: dict[str, Any] = {}
    try:
        peer_rows.clear_cache()
        stall = _stall_catalogue(rig, monkeypatch)
        assert rig.cli() == 1
        queued = json.loads(capsys.readouterr().out)
        assert queued["outcome"] == "queued_for_peer", queued
        assert queued["session_id"] == rig.created.session_id and rig.rows() == 0
        # The exact-id ask was tried and failed too: "could not find out".
        assert stall["facts"] >= 1, "the exact-id ask never reached the relay"
        (row,) = _log_rows(rig.server_a.root, "session.send_queued")
        assert row["detail"]["basis"] == "read_failed:relay_unavailable"

        _unstall(rig, stall)
        mailqueue.flush_once(rig.server_a)
        assert rig.verdicts[-1] == ("delivered", "delivered"), rig.verdicts
        assert net_fixtures.wait_for(lambda: rig.rows() == 1)
        assert rig.pending_ids() == []
    finally:
        if stall:
            _unstall(rig, stall)
        rig.close()


def test_doubt_a_failed_listing_whose_exact_ask_the_owner_answers_is_delivered_once(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every LISTING read times out, but the owner answers the exact-id ask.

    The ask is the owner's own word that it holds the id (round 1, M-2), so the
    send is resolved and delivered live — exactly once, and never queued.
    """
    from local_operator.session import peer_rows
    from tests.unit.network import conftest as net_fixtures

    rig = _QueueRig(
        request, monkeypatch, capsys, "doubt-exact", "the owner answered", prequeue=False
    )
    stall: dict[str, Any] = {}
    try:
        peer_rows.clear_cache()
        rig.direct_as_a()
        stall = _stall_catalogue(rig, monkeypatch, facts=False)
        assert rig.cli() == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True and payload["outcome"] == "delivered", payload
        assert payload["session_id"] == rig.created.session_id, payload
        assert stall["reads"] >= 1, "the listing read never stalled; nothing is pinned"
        assert mailqueue.pending(rig.server_a.root) == []
        assert _log_rows(rig.server_a.root, "session.send_queued") == []
        assert net_fixtures.wait_for(lambda: rig.rows() == 1)
        time.sleep(0.5)
        assert rig.rows() == 1, "the message landed more than once"
    finally:
        if stall:
            _unstall(rig, stall)
        rig.close()


def test_doubt_never_queues_for_a_removed_member_even_when_the_read_failed(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No send authority is positive evidence: refused at once, whatever the read did.

    The flush-time half (removed WHILE queued -> nothing delivered) is
    ``test_a_member_removed_while_its_message_waits_is_sent_nothing``.
    """
    rig = _QueueRig(request, monkeypatch, capsys, "doubt-removed", "never queued", prequeue=False)
    stall: dict[str, Any] = {}
    try:
        _cache_unreachable(rig)
        (record,) = store.list_networks(rig.server_a.root)
        with store.mutate(record.network_id, rig.server_a.root) as live:
            member = live.member(rig.peer)
            assert member is not None
            member.removed_at = time.time()
            member.lifecycle = "expired"
            live.removed_ids.append(rig.peer)
            store.save(live, rig.server_a.root)
        stall = _stall_catalogue(rig, monkeypatch)
        with pytest.raises(MeshRefusal) as refused:
            rig.cli()
        assert not isinstance(refused.value, net_cli._PeerSilent)  # noqa: SLF001
        assert mailqueue.pending(rig.server_a.root) == []
        assert rig.gate["sends"] == 0 and rig.rows() == 0
        assert len(_log_rows(rig.server_a.root, "session.send_refused")) == 1
    finally:
        if stall:
            _unstall(rig, stall)
        rig.close()


@pytest.mark.parametrize(
    "block, failed, member, expected",
    [
        ({"reachable": False, "answered": True}, None, True, ("refuse", "answered")),
        (None, ("not_authorised", "no"), True, ("refuse", "answered:not_authorised")),
        (None, ("relay_unavailable", "slow"), True, ("queue", "read_failed:relay_unavailable")),
        (None, ("relay_unavailable", "slow"), False, ("refuse", "no_authority")),
        ({"reachable": False}, None, True, ("queue", "silent")),
        ({"reachable": False}, None, False, ("refuse", "no_authority")),
        (None, None, True, ("queue", "no_block")),
        (None, None, False, ("refuse", "no_authority")),
        ({"reachable": True}, None, True, ("reachable", "reachable")),
    ],
    ids=[
        "owner-answered",
        "answered-code",
        "read-failed",
        "read-failed-not-a-member",
        "silent",
        "silent-not-a-member",
        "no-block",
        "unknown-device",
        "reachable",
    ],
)
def test_owner_doubt_refuses_only_on_positive_evidence(
    root: Path, block: Any, failed: Any, member: bool, expected: tuple[str, str]
) -> None:
    store.save(_record(peer_removed=not member), root)
    assert net_cli._owner_doubt(block, failed, PEER, root) == expected  # noqa: SLF001


# ---------------------------------------------------------------------------
# Review round 1: the re-read is bound to the resolved owner device (S-1), an
# owner that answered without the id is refused (m1), refusals name their basis
# (m2), a queued cause carries no retry advice (n1), the subject is a device (n2)
# ---------------------------------------------------------------------------

_BODY = "a body that must never reach the event log 7f3a"


def _owner_row(device: str, *, reachable: bool, sid: str = TARGET_SESSION) -> Any:
    """A listing row shaped like ``peer_rows.SessionRow`` for the act's reads."""
    return SimpleNamespace(
        id=sid,
        is_remote=True,
        owner_device=device,
        owner_device_name="macbook" if device == PEER else "otherbox",
        reachable=reachable,
        live_state="live",
        unreachable_reason="" if reachable else _UNREACHABLE,
    )


class _BoundAct:
    """The act with every read and the live dial replaced, over a real store.

    The cached row says the OWNER (``PEER``) is unreachable; ``block`` is the
    second (catalogue) read; ``listing`` the forced re-read's ``(rows,
    unanswered)``. ``dialled`` records the device of every live attempt; the
    queue, its gates and the event log are the real ones.
    """

    def __init__(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        block: dict[str, Any] | None,
        failed: tuple[str, str] | None = None,
        listing: tuple[tuple[Any, ...], tuple[Any, ...]] = ((), ()),
        flusher: bool = True,
        peer_removed: bool = False,
        answer: MeshRefusal | None = None,
    ) -> None:
        from local_operator.session import peer_rows, remote_open

        other = MemberRecord(device_id=OTHER, name="otherbox", capabilities=["prompt", "view"])
        store.save(_record(peer_removed=peer_removed, extra=(other,)), root)
        self.root = root
        self.dialled: list[str] = []
        cached = _owner_row(PEER, reachable=False)
        monkeypatch.setattr(net_cli, "_resolve_act_target", lambda *_a: (cached, ()))
        monkeypatch.setattr(net_cli, "_pilot_peer_block", lambda _p: (block, failed))
        monkeypatch.setattr(peer_rows, "read_listing", lambda _root, ttl_s=0: listing)
        monkeypatch.setattr(remote_open, "unreachable_peer_sentence", lambda s, r: _UNREACHABLE)
        monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: flusher)

        async def _direct(row: Any, session_id: str, *_a: Any, **_k: Any) -> Any:
            self.dialled.append(str(row.owner_device))
            if answer is not None:
                raise answer
            return {"ok": True, "outcome": "delivered", "session_id": session_id}, ["ok"]

        monkeypatch.setattr(net_cli, "_pilot_mailbox_direct", _direct)
        monkeypatch.setattr(
            net_cli, "_pilot_named_receipt", lambda payload, lines, **_k: (payload, lines)
        )

    def send(self, capsys: pytest.CaptureFixture[str], **overrides: Any) -> dict[str, Any]:
        """Run the CLI send; the printed payload, or ``{"refused": <MeshRefusal>}``."""
        capsys.readouterr()
        args = _args(**{"peer": PEER, "text": ["--", _BODY], **overrides})
        try:
            net_cli._cmd_pilot(args, verb="send", session_id=TARGET_SESSION)  # noqa: SLF001
        except MeshRefusal as refused:
            return {"refused": refused}
        return cast(dict[str, Any], json.loads(capsys.readouterr().out))

    def queued_for(self, device: str) -> int:
        return len(mailqueue.pending(self.root, device))

    def log_text(self) -> str:
        """Every byte the audit log holds (``audit.jsonl`` and any spill), for the body check."""
        text = "".join(
            path.read_text(encoding="utf-8", errors="replace")
            for path in self.root.rglob("audit.jsonl*")
            if path.is_file()
        )
        assert "session.send_" in text, "the audit log was not where this check reads"
        return text


def _unanswered(device: str) -> Any:
    from local_operator.session.peer_rows import UnansweredPeer

    return UnansweredPeer(device, "macbook", "it did not answer")


def test_s1_the_reread_never_routes_to_another_device_holding_the_same_id(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Security repro R2: C's row with the same id is listed BEFORE B's -> live to B only."""
    act = _BoundAct(
        root,
        monkeypatch,
        block={"reachable": True, "device_id": PEER},
        listing=((_owner_row(OTHER, reachable=True), _owner_row(PEER, reachable=True)), ()),
    )
    payload = act.send(capsys)
    assert payload.get("ok") is True, payload
    assert act.dialled == [PEER], "the live attempt went to a device the caller did not address"
    assert act.queued_for(OTHER) == 0 and act.queued_for(PEER) == 0


def test_s1_a_reread_holding_only_another_devices_row_queues_for_the_owner(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The owner went silent on the re-read; C holds the id -> queued for B, C never dialled."""
    act = _BoundAct(
        root,
        monkeypatch,
        block={"reachable": True, "device_id": PEER},
        listing=((_owner_row(OTHER, reachable=True),), (_unanswered(PEER),)),
    )
    payload = act.send(capsys)
    assert payload.get("outcome") == "queued_for_peer", payload
    assert act.dialled == []
    assert act.queued_for(PEER) == 1 and act.queued_for(OTHER) == 0
    (row,) = _log_rows(root, "session.send_queued")
    assert row["subject"] == PEER and row["detail"]["basis"] == "reread_failed"


@pytest.mark.parametrize(
    "rows",
    [
        (_owner_row(PEER, reachable=True, sid="0123456789ab"),),
        (_owner_row(OTHER, reachable=True), _owner_row(PEER, reachable=True, sid="0123456789ab")),
    ],
    ids=["owner-holds-other-ids", "another-device-holds-the-id"],
)
def test_m1_an_owner_that_answered_without_the_id_is_refused_as_unknown(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rows: tuple[Any, ...],
) -> None:
    """The owner ANSWERED the forced re-read and holds no such row: the unresolved words."""
    act = _BoundAct(
        root, monkeypatch, block={"reachable": True, "device_id": PEER}, listing=(rows, ())
    )
    refused = act.send(capsys)["refused"]
    assert not isinstance(refused, net_cli._PeerSilent)  # noqa: SLF001
    expected = net_cli._pilot_unresolved_words(  # noqa: SLF001
        TARGET_SESSION, PEER, {"reachable": True, "device_id": PEER}, None
    )
    assert (refused.code, refused.sentence) == expected[:2]
    assert refused.code == "session_unknown"
    assert act.dialled == [] and mailqueue.pending(root) == []
    (row,) = _log_rows(root, "session.send_refused")
    assert row["detail"]["basis"] == "answered:session_unknown" and row["subject"] == PEER


@pytest.mark.parametrize(
    "listing",
    [((), ()), ((), (_unanswered(PEER),)), ((_owner_row(PEER, reachable=False),), ())],
    ids=["read-failed", "owner-unanswered", "owner-row-unreachable"],
)
def test_m1_a_reread_that_could_not_find_out_still_queues_for_the_owner(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    listing: tuple[tuple[Any, ...], tuple[Any, ...]],
) -> None:
    act = _BoundAct(
        root, monkeypatch, block={"reachable": True, "device_id": PEER}, listing=listing
    )
    payload = act.send(capsys)
    assert payload.get("outcome") == "queued_for_peer", payload
    assert act.dialled == [] and act.queued_for(PEER) == 1
    (row,) = _log_rows(root, "session.send_queued")
    assert row["detail"]["basis"] == "reread_failed"


@pytest.mark.parametrize(
    "setup, overrides, basis",
    [
        (dict(block={"reachable": False, "answered": True}), {}, "answered"),
        (dict(block=None, failed=("not_authorised", "no")), {}, "answered:not_authorised"),
        (
            dict(block=None, failed=("relay_unavailable", "slow"), peer_removed=True),
            {},
            "no_authority",
        ),
        (dict(block={"reachable": False}, flusher=False), {}, "not_queueable:no_flusher"),
        (
            dict(block={"reachable": True, "device_id": PEER}, flusher=False),
            {},
            "not_queueable:no_flusher",
        ),
        (
            dict(
                block={"reachable": True, "device_id": PEER},
                listing=((_owner_row(PEER, reachable=True),), ()),
                answer=net_cli._PeerAnswer(  # noqa: SLF001
                    "message_refused", "macbook refused the message: no", peer_words="no"
                ),
            ),
            {},
            "answered:message_refused",
        ),
        (dict(block={"reachable": False}), {"queue": False}, "no_queue:peer_unreachable"),
    ],
    ids=[
        "owner-answered",
        "answered-code",
        "no-authority",
        "no-flusher",
        "no-flusher-after-reread",
        "live-answer",
        "no-queue",
    ],
)
def test_m2_every_refused_send_logs_its_basis_and_never_its_body(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setup: dict[str, Any],
    overrides: dict[str, Any],
    basis: str,
) -> None:
    act = _BoundAct(root, monkeypatch, **setup)
    refused = act.send(capsys, **overrides)["refused"]
    assert isinstance(refused, MeshRefusal)
    (row,) = _log_rows(root, "session.send_refused")
    assert row["detail"]["basis"] == basis, row
    assert row["detail"]["code"] == refused.code
    assert set(row["detail"]) <= {"code", "elapsed_s", "basis"}
    assert _BODY not in json.dumps(row) and _BODY not in act.log_text()
    assert _log_rows(root, "session.send_queued") == []


def test_n2_the_refused_rows_subject_is_the_device_or_the_typed_peer_clipped(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resolved -> the device id; never resolved -> the typed ``--peer``, at most 128 chars."""
    act = _BoundAct(root, monkeypatch, block={"reachable": False, "answered": True})
    assert "refused" in act.send(capsys, peer="macbook")
    (row,) = _log_rows(root, "session.send_refused")
    assert row["subject"] == PEER

    typed = "x" * 300
    monkeypatch.setattr(net_cli, "_resolve_act_target", lambda *_a: (None, ()))
    monkeypatch.setattr(net_cli, "_pilot_peer_block", lambda _p: (None, ("unknown_device", "no")))
    assert "refused" in act.send(capsys, peer=typed)
    rows = _log_rows(root, "session.send_refused")
    assert rows[-1]["subject"] == typed[:128]


def test_n1_a_queued_no_reply_keeps_its_cause_without_the_retry_advice(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queued means "do not retry": the cause stays as context, the --peek advice goes."""
    store.save(_record(), root)
    monkeypatch.setattr(mailqueue, "flusher_live", lambda _root: True)
    fact = (
        f"{TARGET_SESSION} on macbook did not confirm the message (id peer-{'d' * 32}): "
        "this device's relay handed it on and got no reply, so it may or may not have arrived"
    )
    advice = (
        f" — check `lop network sessions --peer macbook --peek {TARGET_SESSION}` "
        "before you retry"
    )
    silent = net_cli._PeerSilent(  # noqa: SLF001
        mailqueue.CODE_PEER_NO_REPLY, fact + advice, session_id=TARGET_SESSION, device_id=PEER
    )
    payload, lines = net_cli._queue_unanswered(
        silent, _mode(), peer=PEER, text="hi"
    )  # noqa: SLF001
    assert payload["outcome"] == "queued_for_peer"
    assert payload["cause"] == fact
    assert "--peek" not in payload["cause"] and "retry" not in payload["cause"]
    assert not any("--peek" in line for line in lines)
