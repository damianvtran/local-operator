"""Host-only G6 candidate: real on-disk stores, fake authenticated observations.

No Radient client, operator anchor or install key is used. SQLite is reopened
across independent connections, including after an abrupt child process exit.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
import stat
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from local_operator.guard import activity as act
from local_operator.guard import consent as C
from local_operator.guard import decisions as gd
from local_operator.guard import install_key
from local_operator.guard import posture as pst
from local_operator.guard import producers as P
from local_operator.network import approvals as A

if __name__ != "__main__":
    # Only pytest needs the fixture. Standalone crash children may not have the tests package.
    from tests.unit.guard._prompt_login import (  # noqa: F401 - autouse
        synthetic_guard_login,
    )

_DAY = dt.date(2026, 11, 27)


def _unexpected(*_args: Any, **_kwargs: Any) -> Any:
    pytest.fail("a network, key-store or reset dependency was reached")


@pytest.fixture(autouse=True)
def _no_credential_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_key, "default_store", _unexpected)
    monkeypatch.setattr(C, "default_transport", _unexpected)


def _host(path: Path, *, mirror: bool = False) -> C.GuardConsentHost:
    return C.GuardConsentHost(path, transport=_unexpected, mirror=mirror)


def _producer(path: Path) -> P.GuardProducers:
    return P.GuardProducers(path, transport_factory=_unexpected, install_sinks=False)


def _offer(tenant: str, **changes: Any) -> C.ConsentOffer:
    return C.ConsentOffer.from_wire(
        {
            "tenant": tenant,
            "org_display_name": "Fixture organization",
            "collection_rev": 1,
            "revocation_gen": 0,
            "scopes": ["decisions"],
            "added_scopes": [],
            "rendered_terms_digest": "sha256:" + "ab" * 32,
            "reason": "new_org",
            **changes,
        }
    )


def _observe(host: C.GuardConsentHost, epoch: int) -> C._NamespaceAdmission | None:
    return host._observe_namespace(C._AuthenticatedNamespaceStatus(epoch))


def _rows(path: Path, sql: str) -> list[tuple[Any, ...]]:
    assert path.is_file()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(sql).fetchall()


def _marker(host: C.GuardConsentHost) -> list[tuple[Any, ...]]:
    return _rows(host.store.path, "SELECT epoch, reset_pending FROM guard_namespace")


def _consent_state(host: C.GuardConsentHost, tenant: str) -> str:
    consent = host.consent(tenant)
    assert consent is not None
    return consent["state"]


def _seed_host(host: C.GuardConsentHost) -> None:
    assert host.offer(_offer("returning")).status == "queued"
    assert host.offer(_offer("unanswered")).status == "queued"
    assert host.offer(_offer("claimed")).status == "queued"
    with closing(host.store.connect()) as conn:
        conn.execute("UPDATE prompts SET state = 'accepted' WHERE tenant = 'returning'")
        conn.execute(
            "UPDATE prompts SET state = 'committing', claim = 'old' WHERE tenant = 'claimed'"
        )
        conn.executemany(
            "INSERT INTO consents VALUES (?, 1, '[\"decisions\"]', 10, ?)",
            [
                ("returning", "live"),
                ("stopped", "revoke_pending"),
                ("undelivered", "revoke_pending"),
            ],
        )
        conn.executemany(
            "INSERT INTO sticky VALUES (?, ?, ?, ?)",
            [("stopped", "revoked", "local", 18), ("declined", "declined", "local", 22)],
        )
        conn.execute("INSERT INTO declined_scopes VALUES ('scope-declined', 'posture', 14)")
        conn.execute("INSERT INTO install VALUES (1, 'fixture-install', 1)")
        conn.execute(
            "INSERT INTO notices (tenant, kind, org_display_name, scopes, at)"
            " VALUES ('returning', 'grant', 'Fixture', '[\"decisions\"]', 12)"
        )


def _seed_producers(root: Path) -> P.GuardProducers:
    producers = _producer(root)
    rec = gd.GuardDecisionRecord("block", "custom", "shell", day=_DAY.isoformat())
    assert producers.outbox.append(rec, today=_DAY).status == "stored"
    producers.activity.append(
        act.TaskTimeRecord(
            act.WORKFLOW_GENERAL, act.TERMINAL_DONE, act.duration_band(10), _DAY.isoformat()
        )
    )
    producers.activity.count_block("custom", day=_DAY.isoformat())
    with closing(producers.activity._connect()) as conn:
        conn.execute("INSERT INTO review_seen VALUES ('fixture-change', 'settled')")
    with closing(producers._state()) as conn:
        conn.execute(
            "INSERT INTO tenant_state VALUES ('returning', 1, 10, 0, 0, 0, 21, 1, NULL, NULL)"
        )
        conn.execute(
            "INSERT INTO delivered VALUES ('returning', 'decisions', 'old-record', 1, '2026-11-27')"
        )
        conn.execute("INSERT INTO posture_weeks (tenant, week) VALUES ('returning', '2026-W48')")
        conn.execute(
            "INSERT INTO posture_obs VALUES ('2026-W48', 'guardrails_enabled', 'recommended')"
        )
    return producers


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_baseline_migrates_old_store_without_purging_or_restamping_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    host = _host(tmp_path)
    _seed_host(host)
    old = host.prompt("unanswered", 1)
    assert old is not None
    path = host.store.path
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        if version == 1:
            conn.execute("ALTER TABLE prompts DROP COLUMN claim")
            conn.execute("PRAGMA user_version = 1")
        elif version == 3:
            conn.execute(C._NAMESPACE_DDL)
            conn.execute("ALTER TABLE prompts ADD COLUMN namespace_epoch INTEGER")
            conn.execute("INSERT INTO guard_namespace VALUES (1, 3, 0)")
            conn.execute("PRAGMA user_version = 3")
        elif version == 4:
            conn.execute(C._NAMESPACE_DDL)
            conn.execute(C._BOUND_STOP_DDL)
            conn.execute("ALTER TABLE prompts ADD COLUMN namespace_epoch INTEGER")
            conn.execute("INSERT INTO guard_namespace VALUES (1, 3, 0)")
            conn.execute("PRAGMA user_version = 4")
    assert _rows(path, "PRAGMA user_version") == [(version,)]
    path.parent.chmod(0o755)
    path.chmod(0o644)
    original_consents = _rows(path, "SELECT * FROM consents ORDER BY tenant")
    monkeypatch.setattr(P.GuardProducers, "namespace_reset", _unexpected)

    assert _observe(host, 3) is not None
    assert _observe(_host(tmp_path), 3) is not None
    assert _marker(host) == [(3, 0)]
    assert _rows(path, "PRAGMA user_version") == [(5,)]
    assert _rows(path, "SELECT * FROM guard_pending_revokes") == []
    assert _rows(path, "SELECT DISTINCT namespace_epoch FROM prompts") == [(None,)]
    assert host.prompt("unanswered", 1) == old  # existing digest/claim binding unchanged
    assert _rows(path, "SELECT * FROM consents ORDER BY tenant") == original_consents
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert sorted(p.name for p in path.parent.iterdir()) == ["consent.sqlite3"]


@pytest.mark.parametrize("field", [None, False, True, 0, -1, 2.0, "2", 2**63])
def test_invalid_or_absent_field_is_not_an_offer_or_a_reset(tmp_path: Path, field: object) -> None:
    host = _host(tmp_path)
    candidate = C._AuthenticatedNamespaceStatus(field)
    assert host._offer_for_namespace(host._observe_namespace(candidate), _offer("no")).status == (
        "namespace_unavailable"
    )
    assert not host.store.path.parent.exists()
    assert _observe(host, 3) is not None
    before = host.store.path.read_bytes()
    assert host._observe_namespace(candidate) is None
    assert host.store.path.read_bytes() == before


def test_never_team_has_no_reset_store_or_dependency_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(C, "team_tenants", lambda _root: [])
    monkeypatch.setattr(C.GuardConsentStore, "connect", _unexpected)
    monkeypatch.setattr(P.GuardProducers, "namespace_reset", _unexpected)
    host = _host(tmp_path, mirror=True)
    assert C.check_point(tmp_path, boundary="fixture", transport_factory=_unexpected) == []
    assert host._observe_namespace(None) is None  # no authenticated status / HTTP failure
    assert _producer(tmp_path).tick().skipped == "no_consent_store"
    assert not list(tmp_path.iterdir())


def test_higher_epoch_clears_old_work_but_keeps_decisions_memo_and_unverified_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _host(tmp_path)
    _seed_host(host)
    producers = _seed_producers(tmp_path)
    memo = pst.PostureMemo(tmp_path, rng=lambda: 0.0)
    assert memo.bit("fixture-account", pst.FACT_GUARDRAILS_ENABLED, pst.VALUE_RECOMMENDED) == 1
    memo_before = memo.path.read_bytes()
    before = host.prompt("unanswered", 1)
    assert before is not None
    monkeypatch.setattr(
        A,
        "local_anchor_trio",
        lambda _root: dict.fromkeys(("key_id", "spki_fp", "statement_digest"), "fixture-anchor"),
    )
    mirror_host = _host(tmp_path, mirror=True)
    old_card = mirror_host.offer(_offer("mirrored")).row
    denied = mirror_host.offer(_offer("desktop-denied")).row
    assert old_card is not None and old_card.approval_id
    assert denied is not None and denied.approval_id
    A.deny(denied.approval_id, root=tmp_path)
    assert mirror_host.sticky("desktop-denied") is None  # not folded before reset

    baseline = _observe(host, 1)
    assert baseline is not None
    assert producers.tick().skipped == "namespace_writer_unavailable"
    assert producers.outbox.count() == 1  # baseline did not run `_reconcile([])`
    assert _observe(host, 1) == baseline
    revoke_rows = "SELECT tenant, collection_rev, scopes, granted_at FROM consents WHERE state = "
    before_revokes = _rows(host.store.path, revoke_rows + "'revoke_pending' ORDER BY tenant")
    monkeypatch.setattr(C, "team_tenants", lambda _root: [])
    assert C.check_point(tmp_path, boundary="fixture-lapsed", transport_factory=_unexpected) == []
    admission = _observe(mirror_host, 2)
    assert admission is not None and _marker(host) == [(2, 0)]
    assert _rows(host.store.path, "SELECT tenant, state FROM consents ORDER BY tenant") == [
        ("stopped", "revoke_reset_unverified"),
        ("undelivered", "revoke_reset_unverified"),
    ]
    assert (
        _rows(host.store.path, revoke_rows + "'revoke_reset_unverified' ORDER BY tenant")
        == before_revokes
    )
    assert _rows(host.store.path, "SELECT origin, at FROM sticky WHERE tenant = 'stopped'") == [
        ("local", 18.0)
    ]
    assert host.sticky("undelivered") == "revoked"
    assert host.sticky("declined") == "declined"
    assert host.sticky("desktop-denied") == "declined"
    assert host.declined_scopes("scope-declined") == {"posture"}
    assert host.pending() == [] and host.notices() == []
    assert _rows(host.store.path, "SELECT count(*) FROM prompts") == [(0,)]
    assert host.install_id() == "fixture-install" and host.enrolled_install_id() is None
    host.retry_pending_revokes()  # must not resolve/send even for the formerly pending rows
    assert producers.outbox.count() == 0
    pp = P.producers_path(tmp_path)
    for table in ("tenant_state", "delivered", "posture_weeks", "posture_obs"):
        assert _rows(pp, f"SELECT count(*) FROM {table}") == [(0,)]  # noqa: S608
    for table in ("records", "review_seen", "friction"):
        counts = _rows(producers.activity.path, f"SELECT count(*) FROM {table}")  # noqa: S608
        assert counts == [(0,)]
    assert memo.path.read_bytes() == memo_before
    assert A.load_record(old_card.approval_id, root=tmp_path)["state"] == A.STATE_WITHDRAWN
    assert A.load_record(denied.approval_id, root=tmp_path)["state"] == A.STATE_DENIED

    assert mirror_host._offer_for_namespace(baseline, _offer("older")).status == (
        "namespace_unavailable"
    )
    for tenant in ("stopped", "declined", "desktop-denied"):
        assert mirror_host._offer_for_namespace(admission, _offer(tenant)).status == (
            "suppressed_sticky"
        )
    widening = _offer(
        "scope-declined",
        reason="widened",
        scopes=["decisions", "posture"],
        added_scopes=["posture"],
    )
    assert mirror_host._offer_for_namespace(admission, widening).status == (
        "suppressed_declined_scopes"
    )
    fresh = mirror_host._offer_for_namespace(admission, _offer("mirrored")).row
    assert fresh is not None and fresh.immutable() == old_card.immutable()
    assert fresh.digest != old_card.digest and fresh.approval_id != old_card.approval_id
    assert mirror_host._offer_for_namespace(admission, _offer("returning")).status == "queued"
    # Fresh epoch-2 prompt CAN be accepted by an epoch-bound writer carrying namespace_epoch=2,
    # while un-epoched legacy rows remain excluded from live_consents().
    granted_envelopes: list[dict[str, Any]] = []

    class _GrantTransport:
        def guard_grant(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
            granted_envelopes.append(dict(envelope))
            return {"kind": "started"}

        guard_status = guard_revoke = staticmethod(_unexpected)

    class _MemKeys:
        name = "memory"

        def __init__(self) -> None:
            self.items: dict[str, str] = {}

        def load(self, install_id: str) -> str | None:
            return self.items.get(install_id)

        def store(self, install_id: str, secret_hex: str) -> None:
            self.items[install_id] = secret_hex

        def delete(self, install_id: str) -> None:
            self.items.pop(install_id, None)

    grant_host = C.GuardConsentHost(
        tmp_path, transport=_GrantTransport(), key_store=_MemKeys(), mirror=False
    )
    accepted = grant_host.accept("mirrored", 1, capability=True, signature=None, source="tui")
    assert accepted.status == "granted"
    # BLOCKER-3: GrantPayload on agent-server uses DisallowUnknownFields and has no namespace_epoch.
    assert "namespace_epoch" not in granted_envelopes[0]["payload"]
    assert [(c["tenant"], c["namespace_epoch"]) for c in host.live_consents()] == [("mirrored", 2)]
    # Advancing to epoch 3 resets the epoch-2 grant while preserving memo & sticky stops.
    assert _observe(host, 3) is not None
    assert host.live_consents() == []
    assert memo.path.read_bytes() == memo_before
    assert host.sticky("stopped") == "revoked" and host.sticky("desktop-denied") == "declined"
    assert _consent_state(host, "stopped") == "revoke_reset_unverified"


def test_cleanup_error_stays_pending_and_does_not_log_input(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    host = _host(tmp_path)
    assert _observe(host, 1) is not None
    with patch.object(P.GuardProducers, "namespace_reset", side_effect=OSError("private fixture")):
        assert _observe(host, 2) is None
    assert _marker(host) == [(2, 1)]
    assert "guard namespace observation could not be applied" in caplog.text
    assert "private fixture" not in caplog.text
    assert _observe(host, 2) is not None and _marker(host) == [(2, 0)]


def _exit_during_activity_cleanup() -> None:
    # The outbox committed; activity, consent and the final marker did not.
    os._exit(73)


def _crash_in_reset(root: Path) -> None:
    with patch.object(act.ActivityStore, "purge", side_effect=_exit_during_activity_cleanup):
        _observe(_host(root), 2)


def test_abrupt_exit_mid_purge_reopens_pending_then_retries_idempotently(tmp_path: Path) -> None:
    host = _host(tmp_path)
    _seed_host(host)
    producers = _seed_producers(tmp_path)
    assert _observe(host, 1) is not None
    proc = subprocess.run(  # noqa: S603 -- this fixture script, with an isolated root
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)], check=False, timeout=10
    )
    assert proc.returncode == 73

    reopened = _host(tmp_path)
    assert _marker(reopened) == [(2, 1)]
    assert producers.outbox.count() == 0
    assert _rows(producers.activity.path, "SELECT count(*) FROM records") == [(1,)]
    assert _rows(reopened.store.path, "SELECT count(*) FROM prompts") == [(3,)]
    assert reopened.pending() == [] and reopened.prompt("unanswered", 1) is None
    assert reopened.consent("returning") is None
    accepted = reopened.accept("unanswered", 1, capability=True, signature=None, source="tui")
    assert accepted.status == "refused"
    assert reopened.offer(_offer("unscoped")).status == "namespace_unavailable"
    reopened.retry_pending_revokes()
    assert producers.tick().skipped == "namespace_writer_unavailable"
    assert _observe(reopened, 1) is None and reopened._observe_namespace(None) is None
    assert _marker(reopened) == [(2, 1)]
    assert _rows(producers.activity.path, "SELECT count(*) FROM records") == [(1,)]
    assert _observe(reopened, 2) is not None and _marker(reopened) == [(2, 0)]
    assert _rows(producers.activity.path, "SELECT count(*) FROM records") == [(0,)]
    assert _rows(reopened.store.path, "SELECT count(*) FROM prompts") == [(0,)]
    assert _observe(_host(tmp_path), 2) is not None


def test_two_observers_reject_lower_status_and_stale_cleanup(tmp_path: Path) -> None:
    slower, faster = _host(tmp_path), _host(tmp_path)
    e1 = _observe(slower, 1)
    assert e1 is not None
    marker_committed, let_slow_finish = threading.Event(), threading.Event()
    reconcile = slower._reconcile_namespace

    def paused_reconcile(status: C._AuthenticatedNamespaceStatus) -> bool:
        marker_committed.set()
        assert let_slow_finish.wait(10)
        return reconcile(status)

    with patch.object(slower, "_reconcile_namespace", side_effect=paused_reconcile):
        with ThreadPoolExecutor(max_workers=1) as executor:
            slow_result = executor.submit(_observe, slower, 2)
            try:
                assert marker_committed.wait(10)
                assert _marker(faster) == [(2, 1)]
                assert _observe(faster, 1) is None
                assert faster._offer_for_namespace(e1, _offer("older")).status == (
                    "namespace_unavailable"
                )
                assert _marker(faster) == [(2, 1)]
                e3 = _observe(faster, 3)
                assert e3 is not None and _marker(faster) == [(3, 0)]
                assert faster._offer_for_namespace(e3, _offer("newest")).status == "queued"
            finally:
                let_slow_finish.set()
            assert slow_result.result(timeout=10) is None
    assert _marker(slower) == [(3, 0)]
    assert [(r.tenant, r.namespace_epoch) for r in slower.pending()] == [("newest", 3)]


class _StopTransport:
    def __init__(self, send: Callable[[str, int | None], dict[str, Any]]) -> None:
        self.send = send

    guard_status = guard_grant = staticmethod(_unexpected)

    def guard_revoke(self, tenant_id: str, *, namespace_epoch: int | None = None) -> dict[str, Any]:
        return self.send(tenant_id, namespace_epoch)


def _crash_before_stop_io(root: Path) -> None:
    # Losing the process before acquiring the transport must not lose the epoch.
    host = C.GuardConsentHost(root, mirror=False, transport=lambda: os._exit(74))
    host.revoke("returning")


def test_bound_stop_restarts_with_same_epoch_and_cas_against_a_late_reply(tmp_path: Path) -> None:
    host = _host(tmp_path)
    _seed_host(host)
    assert _observe(host, 2) is not None
    proc = subprocess.run(  # noqa: S603 -- this fixture script, with an isolated root
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path), "stop"],
        check=False,
        timeout=10,
    )
    assert proc.returncode == 74
    assert host.sticky("returning") == "revoked"
    assert _consent_state(host, "returning") == "revoke_pending"
    assert [n["kind"] for n in host.notices()] == ["grant"]
    sent: list[tuple[str, int | None]] = []

    def good(tenant: str, epoch: int | None) -> dict[str, Any]:
        sent.append((tenant, epoch))
        return {"namespace_epoch": 2}

    def timeout(tenant: str, epoch: int | None) -> dict[str, Any]:
        sent.append((tenant, epoch))
        raise TimeoutError("fixture lost the reply")

    def delayed(tenant: str, epoch: int | None) -> dict[str, Any]:
        sent.append((tenant, epoch))
        fast = C.GuardConsentHost(tmp_path, mirror=False, transport=_StopTransport(good))
        fast.retry_pending_revokes()  # settles the durable action via a separate connection
        fresh = C.GuardConsentHost(tmp_path, mirror=False, transport=_StopTransport(timeout))
        assert fresh.revoke("returning").status == "failed"  # distinct action in the SAME epoch
        return {"namespace_epoch": 2}  # cannot take the fresh action's one notice

    slow = C.GuardConsentHost(tmp_path, mirror=False, transport=_StopTransport(delayed))
    slow.retry_pending_revokes()
    assert sent == [("returning", 2)] * 3
    assert _consent_state(slow, "returning") == "revoke_pending"
    assert [n["kind"] for n in slow.notices()] == ["grant", "revoke"]
    reopened = C.GuardConsentHost(tmp_path, mirror=False, transport=_StopTransport(good))
    reopened.retry_pending_revokes()
    reopened.retry_pending_revokes()  # the settled action is not sent again
    assert sent == [("returning", 2)] * 4
    assert _consent_state(reopened, "returning") == "revoked"
    assert [n["kind"] for n in reopened.notices()] == ["grant", "revoke", "revoke"]


@pytest.mark.parametrize("when", ["resolve", "in-flight"])
def test_reset_fences_a_bound_stop_even_without_a_consent_row(tmp_path: Path, when: str) -> None:
    observer = _host(tmp_path)
    assert _observe(observer, 2) is not None
    producers = _seed_producers(tmp_path)
    memo = pst.PostureMemo(tmp_path, rng=lambda: 0.0)
    assert memo.bit("fixture-account", pst.FACT_GUARDRAILS_ENABLED, pst.VALUE_RECOMMENDED) == 1
    before = memo.path.read_bytes()
    sent: list[tuple[str, int | None]] = []

    def send(tenant: str, epoch: int | None) -> dict[str, Any]:
        sent.append((tenant, epoch))
        if when == "in-flight":
            assert _observe(observer, 3) is not None
        return {"namespace_epoch": 2}

    def resolve() -> _StopTransport:
        if when == "resolve":
            assert _observe(observer, 3) is not None
        return _StopTransport(send)

    host = C.GuardConsentHost(tmp_path, mirror=False, transport=resolve)
    assert host.revoke("returning").status == "failed"
    assert sent == ([] if when == "resolve" else [("returning", 2)])
    assert _marker(host) == [(3, 0)]
    assert host.sticky("returning") == "revoked" and host.notices() == []
    assert producers.outbox.count() == 0 and memo.path.read_bytes() == before
    reopened = _host(tmp_path)
    reopened.retry_pending_revokes()
    assert reopened.revoke("returning").status == "failed"  # not a deferred new-epoch stop
    assert reopened.notices() == []


def test_stop_while_reset_is_pending_is_sticky_but_unbound(tmp_path: Path) -> None:
    host = _host(tmp_path)
    _seed_host(host)
    assert _observe(host, 2) is not None
    with patch.object(host, "_reconcile_namespace", return_value=False):
        assert _observe(host, 3) is None
    assert _marker(host) == [(3, 1)]

    assert host.revoke("returning").status == "failed"
    assert host.sticky("returning") == "revoked"
    assert _rows(host.store.path, "SELECT * FROM guard_pending_revokes") == []
    host.retry_pending_revokes()

    assert _observe(host, 3) is not None
    assert _consent_state(host, "returning") == "revoke_reset_unverified"
    host.retry_pending_revokes()
    assert host.notices() == [] and _marker(host) == [(3, 0)]


def test_headerless_in_flight_stop_cannot_claim_or_bind_after_baseline(tmp_path: Path) -> None:
    observer = _host(tmp_path)
    _seed_host(observer)
    sent: list[tuple[str, int | None]] = []

    def send(tenant: str, epoch: int | None) -> dict[str, Any]:
        sent.append((tenant, epoch))
        assert _observe(observer, 2) is not None
        return {"namespace_epoch": 2}  # even a coincidental echo is not proof

    host = C.GuardConsentHost(tmp_path, mirror=False, transport=_StopTransport(send))
    assert host.revoke("returning").status == "failed"
    assert sent == [("returning", None)]
    assert _consent_state(host, "returning") == "revoke_pending"
    observer.retry_pending_revokes()
    assert observer.revoke("returning").status == "failed"  # cannot attach the pending NULL
    assert _observe(observer, 3) is not None
    assert _consent_state(observer, "returning") == "revoke_reset_unverified"
    assert observer.sticky("returning") == "revoked" and observer.notices() == []


if __name__ == "__main__":
    # Executed only by the abrupt-exit fixtures, never by pytest collection.
    if sys.argv[2:] == ["stop"]:
        _crash_before_stop_io(Path(sys.argv[1]))
    else:
        _crash_in_reset(Path(sys.argv[1]))
