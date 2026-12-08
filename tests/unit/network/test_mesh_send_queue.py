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
import json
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
    data = json.loads(path.read_text(encoding="utf-8"))
    tamper(data)
    path.write_text(json.dumps(data), encoding="utf-8")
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
    mailqueue.drop(mailqueue.pending(root, PEER)[0][0])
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
    return net_cli._MailboxMode(  # noqa: SLF001
        wake=True,
        now=False,
        queue=True,
        message_id="peer-" + "d" * 32,
        sender={"session_id": SENDER},
    )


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
        refusal = MeshRefusal("session.peer_refused", "x")
        assert net_cli._queue_worthy(refusal, PEER) is silent  # noqa: SLF001
    # Answers by code are never queued, whatever the catalogue says.
    for code in ("session_unknown", "message_refused", "not_authorised", "relay_unavailable"):
        assert net_cli._queue_worthy(MeshRefusal(code, "x"), PEER) is False  # noqa: SLF001
    for code in ("peer_unreachable", "session_unreachable"):
        assert net_cli._queue_worthy(MeshRefusal(code, "x"), PEER) is True  # noqa: SLF001


class _RefusingLink:
    capabilities: frozenset[str] = frozenset()

    def __init__(self, reply: dict[str, Any] | None) -> None:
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
    _admit_members(server)
    monkeypatch.setattr(
        server,
        "_ensure_link_with_reason",
        lambda _device, probe_timeout_s=None: (_RefusingLink(reply), ""),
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
