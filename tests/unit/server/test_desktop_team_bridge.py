"""The five agent-messages desktop routes: state shapes, refusals, and the gate.

The bridge CLIENT is faked here on purpose — its own behaviour (auth refresh,
refusal mapping, body rules) is exercised byte-for-byte against a scripted
transport in ``tests/unit/team_bridge``. These tests pin the ROUTE contract the
UI lane consumes: what a success answers, how each refusal class maps to a
status and a ``code``, and that the consent-conflict path invalidates the shared
status cache.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import traceback
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest
import pytest_asyncio
import yaml
from fastapi import FastAPI
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.providers.auth_store import OAuthAccess
from local_operator.server.routes import desktop_team_bridge
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge.client import (
    STATE_READY,
    STATE_SIGNED_OUT,
    AcceptedText,
    BridgeRefusal,
    BridgeSignInRequired,
    StatusCheck,
)
from local_operator.team_bridge.screening import validate_envelope

# ``_owner_key`` is private, and deliberately reached for: it is the store's OWN
# derivation of the key its rows are written under, and a copy of it here would be
# a second spelling of the thing these fixtures must match.
from local_operator.team_bridge.store import (
    OwnerReceipt,
    OwnerSnapshot,
    Store,
    _owner_key,
    state_db_path,
)
from local_operator.team_bridge.types import ScreeningReceipt

pytestmark = pytest.mark.asyncio

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
#: Bound at IMPORT time: the `api` fixture swaps `tb_client.TeamBridgeClient` for
#: the fake, and a composed test needs the class this module shipped.
_REAL_TEAM_BRIDGE_CLIENT = tb_client.TeamBridgeClient


# --- the tripwire: no REAL wire object may be built inside these cells (R-2) --
#
# WHY IT EXISTS. Everything below replaces ``client.TeamBridgeClient`` with the
# scripted double, and the read path resolves that symbol at CALL time — so a
# cell that lost the patch (a new fixture, an import that captured the real
# class first, a monkeypatch undone early) would construct the REAL client,
# whose constructor resolves the deployment's base URL, inside a test that reads
# as hermetic. This guard makes that construction fail immediately and loudly
# instead of quietly exercising a wire.
#
# IT IS A TEST GUARD, NOT AN OS BOUNDARY, and the difference is stated rather
# than implied: in-process pytest cannot prove that no syscall egresses. It
# catches the CONSTRUCTORS and entry points this slice could reach — the real
# client, an httpx transport, a socket, a subprocess — and nothing beyond them.
# Wire-HTTP evidence needs a launched daemon and an OS-level boundary; that
# evidence is held (programme launch hold) rather than claimed from here.
#
# TWO LAYERS PER ARM (R-2, Q-R2-1, Q-R2-2). Every arm of ``_wire_arm_cases``
# below is installed TWICE, in this order:
#   1. the OUTER no-I/O layer (``_retain_outer_noio_layer``, installed FIRST so
#      every bomb shadows it): a recording fake that cannot perform I/O, appends
#      the attempt to ``_OUTER_ATTEMPTS`` and refuses with
#      ``OuterNoIOLayerRefused`` — deliberately NOT an ``AssertionError``;
#   2. the INNER bomb (``_arm_tripwire``): the guard under test.
# The per-arm controls (``test_the_tripwire_fires_on_every_named_arm`` here, and
# the same audited arms in ``tests/unit/team_bridge/test_read_context.py``)
# assert each inner bomb fires. A scratch replay that removes ONE inner arm
# leaves its operation on the OUTER layer, which refuses it AT THE ENTRY POINT
# — so the removed arm's control fails loudly while no dial, resolution, child
# launch or real transport can run. No mutation ever removes the outer layer,
# and it is not itself under test.
_TRIPWIRE: dict[str, list[str]] = {"trips": [], "expected": []}

#: Every attempt the OUTER no-I/O layer intercepted: the record a removal
#: replay leaves when an inner arm is missing, so nothing real was performed.
_OUTER_ATTEMPTS: list[str] = []


class OuterNoIOLayerRefused(RuntimeError):
    """The retained outer layer refused, in place of a real operation.

    Deliberately NOT an ``AssertionError``: the per-arm controls assert the
    INNER bomb's ``AssertionError``, so a replay that removes one inner arm
    must fail its control by receiving THIS type, loudly — never by passing on
    a trip that came from somewhere else. The ordinary suite never raises it:
    the bombs sit on top of the layer and trip first.
    """


#: The real constructors, captured BEFORE any fixture patches a module
#: attribute, so the two named allowances can hand the real one back.
_REAL_CLIENT_INIT = tb_client.TeamBridgeClient.__init__
_REAL_POPEN_INIT = subprocess.Popen.__init__


#: Parallel diagnostics to ``_TRIPWIRE["trips"]`` (kept name-only so the
#: declared-trip controls that compare it keep working): one record per trip.
#: Why it exists: CI run 43600785935 (test (3.12,3) gw0) failed two teardowns
#: with ``httpx.HTTPTransport`` trips in cells that cannot build a sync
#: transport themselves. INFERENCE (not reproduced): a thread leaked from an
#: earlier cell on the same xdist worker constructed it. The log named no
#: thread, so these records name the constructing thread and its stack the
#: next time it happens. Diagnostics only — the audit condition is unchanged.
_TRIP_DETAIL: list[dict[str, Any]] = []

#: ``threading.get_ident()`` of the thread that armed the guard (the cell's).
_ARMED_IDENT: list[int] = []

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _short_stack(limit: int = 8) -> list[str]:
    """The last ``limit`` frames as ``file:line func``, repo-relative paths."""

    frames = traceback.extract_stack()[:-2][-limit:]
    out: list[str] = []
    for f in frames:
        try:
            shown = str(Path(f.filename).resolve().relative_to(_REPO_ROOT))
        except ValueError:
            shown = f.filename
        out.append(f"{shown}:{f.lineno} {f.name}")
    return out


def _describe_trips(trips: list[str], detail: list[dict[str, Any]]) -> str:
    """The audit's failure text: trip names plus who constructed each."""

    lines = [str(trips)]
    for d in detail:
        where = "the cell's own thread" if d["same_thread"] else "a DIFFERENT thread"
        lines.append(
            f"  {d['name']} built by thread {d['thread_name']!r} "
            f"(ident {d['thread_ident']}), {where}; stack (oldest first): "
            + " <- ".join(d["stack"])
        )
    return "\n".join(lines)


def _trip(name: str) -> NoReturn:
    _TRIPWIRE["trips"].append(name)
    cur = threading.current_thread()
    _TRIP_DETAIL.append(
        {
            "name": name,
            "thread_name": cur.name,
            "thread_ident": cur.ident,
            "same_thread": bool(_ARMED_IDENT) and cur.ident == _ARMED_IDENT[0],
            "stack": _short_stack(),
        }
    )
    raise AssertionError(f"GUARD TRIPPED: {name}")


def _expect_trip() -> None:
    """Declare that THIS cell means to trip the guard (the negative controls)."""

    _TRIPWIRE["expected"].append("control")


def _bomb(name: str) -> Any:
    """A tripwire bomb: fails the cell before the real object can run."""

    def _fail(*args: Any, **kwargs: Any) -> NoReturn:
        _trip(name)

    return _fail


def _wire_arm_cases() -> tuple[tuple[str, Any, str, str, Any], ...]:
    """The eight named arms: (case id, patch target, attribute, trip label, operation).

    ONE row per arm, read by all three consumers — the inner bombs, the outer
    no-I/O layer, and the per-arm controls in BOTH test modules — so a trip
    label cannot drift from the operation that must trip it (a drift fails that
    arm's control immediately). Each operation reaches for the REAL object the
    arm replaced; the loopback addresses are placeholders that are never
    reached, because the bomb — or, in a removal replay, the retained outer
    fake — refuses before any wire object exists.
    """

    import socket as socket_mod

    import httpx

    executable = sys.executable
    return (
        (
            "client-init",
            tb_client.TeamBridgeClient,
            "__init__",
            "a real TeamBridgeClient",
            lambda root: tb_client.TeamBridgeClient(root),
        ),
        (
            "httpx-sync-transport",
            httpx.HTTPTransport,
            "__init__",
            "httpx.HTTPTransport",
            lambda root: httpx.HTTPTransport(),
        ),
        (
            "httpx-async-transport",
            httpx.AsyncHTTPTransport,
            "__init__",
            "httpx.AsyncHTTPTransport",
            lambda root: httpx.AsyncHTTPTransport(),
        ),
        (
            "getaddrinfo",
            socket_mod,
            "getaddrinfo",
            "socket.getaddrinfo",
            lambda root: socket_mod.getaddrinfo("localhost", 9),
        ),
        (
            "create-connection",
            socket_mod,
            "create_connection",
            "socket.create_connection",
            lambda root: socket_mod.create_connection(("127.0.0.1", 9), timeout=0.1),
        ),
        (
            "connect",
            socket_mod.socket,
            "connect",
            "socket.connect",
            lambda root: socket_mod.socket().connect(("127.0.0.1", 9)),
        ),
        (
            "connect-ex",
            socket_mod.socket,
            "connect_ex",
            "socket.connect_ex",
            lambda root: socket_mod.socket().connect_ex(("127.0.0.1", 9)),
        ),
        (
            "subprocess-popen",
            subprocess.Popen,
            "__init__",
            "subprocess.Popen",
            lambda root: subprocess.Popen([executable, "-c", "pass"]),
        ),
    )


def _outer_refuse(label: str) -> Any:
    """The outer layer's callable: record the attempt, then refuse it.

    By construction there is no I/O reachable from this function at all: it
    only appends to the record and raises.
    """

    def _refuse(*args: Any, **kwargs: Any) -> NoReturn:
        _OUTER_ATTEMPTS.append(label)
        raise OuterNoIOLayerRefused(
            f"outer no-I/O layer refused {label}: the inner arm is not installed, "
            "and this layer performs no real operation"
        )

    return _refuse


def _retain_outer_noio_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a recording fake BENEATH every bomb — one per arm (R-2).

    Installed FIRST so each bomb shadows its fake: the ordinary suite still
    trips the bomb, and only a replay that removes a bomb exposes the layer
    underneath it. No arm mutation ever removes this layer — that is what makes
    a single-arm removal replay safe by construction.
    """

    for _arm_id, target, attr, label, _operate in _wire_arm_cases():
        monkeypatch.setattr(target, attr, _outer_refuse(label))


def _arm_tripwire(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bomb every entry point a read path could use to reach a wire.

    ONE bomb per row of ``_wire_arm_cases`` — the same rows the outer layer and
    the per-arm controls read, so a label cannot drift from its operation. A
    scratch replay removes ONE arm by skipping its row HERE (never in the outer
    layer); the operation then lands on the retained recording fake.
    """

    for _arm_id, target, attr, label, _operate in _wire_arm_cases():
        monkeypatch.setattr(target, attr, _bomb(label))


def _install_wire_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset the ledger, retain the outer layer, then arm the inner bombs.

    The shared entry point: BOTH test modules' autouse fixtures call THIS, so
    the guard a cell gets does not depend on which file it lives in (R-2 /
    Q-R2-1).
    """

    _TRIPWIRE["trips"].clear()
    _TRIPWIRE["expected"].clear()
    _TRIP_DETAIL.clear()
    _ARMED_IDENT[:] = [threading.get_ident()]
    _OUTER_ATTEMPTS.clear()
    _retain_outer_noio_layer(monkeypatch)
    _arm_tripwire(monkeypatch)


def _audit_wire_guard() -> None:
    """The teardown audit: a trip nobody declared fails the cell, too."""

    assert len(_TRIPWIRE["trips"]) == len(_TRIPWIRE["expected"]), (
        "a real wire object was constructed in a cell that did not declare it: "
        f"{_describe_trips(_TRIPWIRE['trips'], _TRIP_DETAIL)}"
    )


@pytest.fixture(autouse=True)
def _no_real_wire_object(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Arm the tripwire for every cell in this file, and audit it at teardown.

    A cell that trips it without declaring so (``_expect_trip``) fails HERE as
    well as at the construction site: the declaration is what keeps a
    negative-control cell honest about the one thing it means to do. The second
    module (``tests/unit/team_bridge/test_read_context.py``) calls the same
    shared installers from its own autouse fixture — a fixture defined here is
    not autouse for cells over there (R-2 / Q-R2-1).
    """

    _install_wire_guard(monkeypatch)
    yield
    _audit_wire_guard()


@contextlib.contextmanager
def _spawn_allowed() -> Iterator[None]:
    """The ONE hole in the subprocess bomb, asked for by name.

    This is a REAL escape, not a label: during the window a genuine child
    process is launched, and monkeypatches do not follow it into the fresh
    interpreter — so this allowance is not no-subprocess or no-egress proof
    for what the child does. Two cells need exactly that real interpreter: the
    lazy-import cell proves the router's boot path leaves httpx unimported, and
    the retained-manager regression needs an EXTERNAL writer whose writes this
    process has never made. Both run this repo's own literal script with no
    socket and no credential, and the rest of the tripwire stays armed around
    them.
    """

    saved = subprocess.Popen.__init__
    subprocess.Popen.__init__ = _REAL_POPEN_INIT
    try:
        yield
    finally:
        subprocess.Popen.__init__ = saved


@contextlib.contextmanager
def _real_client_allowed() -> Iterator[None]:
    """Disarm ONLY the client bomb, for the fixture that drives the real one.

    ``retained_api`` deliberately exercises the REAL status discipline, whose
    constructor builds a real client; with no credentials on that isolated
    config the discipline answers signed out from local state and calls no wire
    method. Everything else — httpx, sockets, subprocesses — stays armed.
    """

    saved = tb_client.TeamBridgeClient.__init__
    tb_client.TeamBridgeClient.__init__ = _REAL_CLIENT_INIT
    try:
        yield
    finally:
        tb_client.TeamBridgeClient.__init__ = saved


class FakeClient:
    """Scripted per-method behaviour; records every constructed instance."""

    behavior: dict[str, Any] = {}
    instances: list["FakeClient"] = []
    #: Every scripted method reach lands here; the route guards are asserted to
    #: refuse BEFORE this counter moves.
    calls: int = 0
    #: The committed hub of the fixtures below. A REAL client always names its
    #: destination, and the read path refuses one that cannot (the shared
    #: destination guard), so a double that omitted this would exercise the
    #: refusal instead of the read.
    base_url = "https://hub.example"

    def __init__(self, config_dir: Any = None, **kwargs: Any) -> None:
        self.config_dir = config_dir
        FakeClient.instances.append(self)

    def _answer(self, name: str) -> Any:
        FakeClient.calls += 1
        value = FakeClient.behavior.get(name, {})
        if isinstance(value, Exception):
            raise value
        return value

    async def status(self, **kwargs: Any) -> dict[str, Any]:
        return self._answer("status")

    async def current_access(self) -> Any:
        return self._answer("access")

    async def inbox(
        self,
        *,
        tenant_id: str,
        after: str | None = None,
        limit: int | None = None,
        state: str | None = None,
        thread_id: str | None = None,
        sender_account_id: str | None = None,
        access: Any = None,
    ) -> dict[str, Any]:
        FakeClient.behavior["last_inbox_kwargs"] = {
            "tenant_id": tenant_id,
            "after": after,
            "limit": limit,
            "state": state,
            "thread_id": thread_id,
            "sender_account_id": sender_account_id,
            "access": access,
        }
        # A hook that runs INSIDE the wire call (review Q4): the only window in
        # which local state can move after the standing check and before the page
        # is re-validated. Without it, deleting the post-await ``_recheck`` left
        # the whole suite green.
        during = FakeClient.behavior.get("during_inbox")
        if callable(during):
            during()
        return self._answer("inbox")

    async def message(
        self, message_id: str, *, tenant_id: str, access: Any = None
    ) -> dict[str, Any]:
        FakeClient.behavior["last_message_kwargs"] = {
            "message_id": message_id,
            "tenant_id": tenant_id,
            "access": access,
        }
        # The single-message read's own in-flight hook, for the same reason the
        # inbox has one: the window between the standing check and the post-await
        # re-check is where a re-enrollment can land, and a cell that cannot move
        # state inside it cannot prove the re-check is load-bearing.
        during = FakeClient.behavior.get("during_message")
        if callable(during):
            during()
        return self._answer("message")

    async def settings(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        return self._answer("settings")

    async def directory(self, tenant_id: str) -> dict[str, Any]:
        FakeClient.behavior["last_directory_tenant"] = tenant_id
        return self._answer("directory")

    async def put_settings(self, **kwargs: Any) -> dict[str, Any]:
        FakeClient.behavior["last_put_kwargs"] = kwargs
        return self._answer("put_settings")

    async def allowlist(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        return self._answer("allowlist")

    async def put_allowlist(
        self,
        entries: Any,
        *,
        tenant_id: str | None = None,
        expected_account_id: str | None = None,
    ) -> dict[str, Any]:
        FakeClient.behavior["last_entries"] = list(entries)
        FakeClient.behavior["last_allowlist_kwargs"] = {
            "tenant_id": tenant_id,
            "expected_account_id": expected_account_id,
        }
        return self._answer("put_allowlist")

    async def conversations(
        self,
        *,
        tenant_id: str | None = None,
        limit: int | None = None,
        before: str | None = None,
        cursor: str | None = None,
        scope: str | None = None,
        status: str | None = None,
        access: Any = None,
    ) -> dict[str, Any]:
        FakeClient.behavior["last_conversations_kwargs"] = {
            "tenant_id": tenant_id,
            "limit": limit,
            "before": before,
            "cursor": cursor,
            "scope": scope,
            "status": status,
        }
        return self._answer("conversations")

    async def conversation(
        self,
        conversation_id: str,
        *,
        tenant_id: str | None = None,
        access: Any = None,
    ):
        FakeClient.behavior["last_conversation_id"] = conversation_id
        return self._answer("conversation")

    async def create_conversation(self, body: Any, *, access: Any = None, expected_account_id=None):
        FakeClient.behavior["last_create_body"] = dict(body)
        return self._answer("create_conversation")

    async def conversation_lifecycle(
        self,
        conversation_id: str,
        action: str,
        *,
        tenant_id=None,
        access: Any = None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_lifecycle"] = (conversation_id, action)
        return self._answer("conversation_lifecycle")

    async def conversation_update(self, conversation_id, **fields):
        FakeClient.behavior["last_update"] = (conversation_id, fields)
        return self._answer("conversation_update")

    async def conversation_message_edit(self, conversation_id, message_id, **fields):
        FakeClient.behavior["last_edit"] = (conversation_id, message_id, fields)
        return self._answer("conversation_message_edit")

    async def conversation_rename(
        self,
        conversation_id: str,
        name: str,
        *,
        tenant_id=None,
        access: Any = None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_rename"] = (conversation_id, name, tenant_id)
        return self._answer("conversation_rename")

    async def conversation_delete(
        self,
        conversation_id: str,
        *,
        tenant_id=None,
        access: Any = None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_deleted"] = (conversation_id, tenant_id, expected_account_id)
        return self._answer("conversation_delete")

    async def conversation_members(
        self,
        conversation_id: str,
        members: Any,
        *,
        tenant_id=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_members"] = list(members)
        return self._answer("conversation_members")

    async def conversation_remove_member(
        self,
        conversation_id: str,
        account_id: str,
        *,
        tenant_id=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_removed"] = (conversation_id, account_id)
        return self._answer("conversation_remove_member")

    async def conversation_consent(
        self,
        conversation_id: str,
        account_id: str,
        *,
        decision: str,
        consent_version: str | None = None,
        endpoint_id: str | None = None,
        tenant_id=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_consent"] = (
            conversation_id,
            account_id,
            decision,
            consent_version,
        )
        FakeClient.behavior["last_consent_endpoint"] = endpoint_id
        return self._answer("conversation_consent")

    async def conversation_agent_notify(
        self,
        conversation_id: str,
        endpoint_id: str,
        *,
        notify: str,
        tenant_id=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_agent_notify"] = {
            "conversation_id": conversation_id,
            "endpoint_id": endpoint_id,
            "notify": notify,
            "tenant_id": tenant_id,
            "expected_account_id": expected_account_id,
        }
        return self._answer("conversation_agent_notify")

    async def owned_agent_invitations(
        self,
        *,
        expected_account_id: str,
        tenant_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ):
        FakeClient.behavior["last_invitations"] = {
            "expected_account_id": expected_account_id,
            "tenant_id": tenant_id,
            "limit": limit,
            "cursor": cursor,
        }
        return self._answer("owned_agent_invitations")

    async def conversation_join(
        self, conversation_id: str, *, tenant_id=None, access=None, expected_account_id=None
    ):
        FakeClient.behavior["last_join"] = (conversation_id, tenant_id)
        return self._answer("conversation_join")

    async def conversation_leave(
        self, conversation_id: str, *, tenant_id=None, access=None, expected_account_id=None
    ):
        FakeClient.behavior["last_leave"] = conversation_id
        return self._answer("conversation_leave")

    async def conversation_messages(
        self,
        conversation_id: str,
        *,
        tenant_id=None,
        limit=None,
        before_seq=None,
        after_seq=None,
        endpoint_id=None,
        access=None,
    ):
        FakeClient.behavior["last_history_kwargs"] = {
            "conversation_id": conversation_id,
            "tenant_id": tenant_id,
            "limit": limit,
            "before_seq": before_seq,
            "after_seq": after_seq,
            "endpoint_id": endpoint_id,
        }
        return self._answer("conversation_messages")

    async def conversation_send(
        self,
        conversation_id: str,
        *,
        client_ref: str,
        text: str,
        tenant_id=None,
        agent_label=None,
        thread_root_id=None,
        attachment_ids=None,
        files=None,
        mentions=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_send_attachment_ids"] = attachment_ids
        FakeClient.behavior["last_send_files"] = files
        FakeClient.behavior["last_send_mentions"] = mentions
        FakeClient.behavior["last_send"] = {
            "conversation_id": conversation_id,
            "client_ref": client_ref,
            "text": text,
            "tenant_id": tenant_id,
            "agent_label": agent_label,
        }
        FakeClient.behavior["last_send_thread_root_id"] = thread_root_id
        return self._answer("conversation_send")

    async def conversation_replies(
        self,
        conversation_id: str,
        message_id: str,
        *,
        tenant_id=None,
        limit=None,
        after_seq=None,
        before_seq=None,
        order=None,
        endpoint_id=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_replies_kwargs"] = {
            "conversation_id": conversation_id,
            "message_id": message_id,
            "tenant_id": tenant_id,
            "expected_account_id": expected_account_id,
            "limit": limit,
            "after_seq": after_seq,
            "endpoint_id": endpoint_id,
        }
        if before_seq is not None:
            FakeClient.behavior["last_replies_kwargs"]["before_seq"] = before_seq
        if order is not None:
            FakeClient.behavior["last_replies_kwargs"]["order"] = order
        return self._answer("conversation_replies")

    async def conversation_body(
        self,
        conversation_id: str,
        message_id: str,
        *,
        tenant_id=None,
        endpoint_id=None,
        access=None,
    ):
        return self._answer("conversation_body")

    async def conversation_admit(
        self,
        conversation_id: str,
        message_id: str,
        *,
        verdict: str,
        body_hash: str,
        tenant_id=None,
        endpoint_id=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_admit"] = (
            conversation_id,
            message_id,
            verdict,
            body_hash,
            endpoint_id,
        )
        return self._answer("conversation_admit")

    async def conversation_react(self, conversation_id, message_id, emoji, **kwargs):
        FakeClient.behavior["last_react"] = (conversation_id, message_id, emoji, kwargs)
        return self._answer("conversation_react")

    async def conversation_read(
        self,
        conversation_id: str,
        *,
        seq=None,
        muted=None,
        notify=None,
        tenant_id=None,
        access=None,
        expected_account_id=None,
    ):
        FakeClient.behavior["last_read"] = (conversation_id, seq, muted, notify, tenant_id)
        return self._answer("conversation_read")

    async def unread(self, *, tenant_id=None, scope=None, access=None):
        FakeClient.behavior["last_unread_kwargs"] = {
            "tenant_id": tenant_id,
            "scope": scope,
        }
        return self._answer("unread")


class FakeDiscipline:
    def __init__(self, check: StatusCheck) -> None:
        self.check_result = check
        self.boundaries: list[str] = []
        self.invalidated = 0

    async def check(self, boundary: Any) -> StatusCheck:
        self.boundaries.append(str(boundary))
        # Mirror the real discipline: the answer carries the boundary that
        # produced it (a cache hit re-labels the same payload).
        return replace(self.check_result, boundary=str(boundary))

    def invalidate(self) -> None:
        self.invalidated += 1


def _status_check(**overrides: Any) -> StatusCheck:
    base: dict[str, Any] = dict(
        state=STATE_READY,
        boundary="surface_open",
        payload={
            "api_version": "1",
            "available": True,
            "tenants": [
                {
                    "tenant_id": "tnt_1",
                    "tenant_name": "Org",
                    "eligible": True,
                    "endpoint": None,
                    "counts": {"unread": 0, "requests_pending": 0, "blocked": 0},
                }
            ],
            "consent": {"version": "bridge_consent_v1", "text": "the served text"},
        },
        from_cache=False,
        fetched_at=1.0,
        checked_at=1.0,
        error=None,
        account_id="acc_1",
        # The served consent is only displayable when it IS the accepted
        # accession (review round 1, R3): the fixture's payload and its
        # accepted record agree, as a real answer's do after acceptance.
        texts={
            "consent": AcceptedText(
                version="bridge_consent_v1",
                text="the served text",
                sha256="x",
                accepted_at=1.0,
            )
        },
    )
    base.update(overrides)
    return StatusCheck(**base)


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    FakeClient.behavior = {}
    FakeClient.instances = []
    discipline = FakeDiscipline(_status_check())
    monkeypatch.setattr(tb_client, "TeamBridgeClient", FakeClient)
    monkeypatch.setattr(
        tb_client,
        "get_status_discipline",
        lambda config_dir=None, base_url=None: discipline,
    )
    app = FastAPI()
    app.state.config_manager = ConfigManager(root)
    app.include_router(desktop_team_bridge.router)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost", headers=AUTH
    ) as client:
        yield client, root, discipline


async def test_directory_accepts_a_uuid_tenant_id(api):
    """The live tenant id is a UUID, not the legacy ``tnt_`` form.

    The route's pre-I/O grammar used to accept only ``tnt_...``; a real tenant
    was therefore refused with 422 ``invalid_request`` and the renderer showed
    its "needs a newer version" cause even though the deployed server had the
    directory. The UUID must reach the client unchanged.
    """

    client, _root, _discipline = api
    tenant_id = "5b72d9f4-8ce7-4821-ac8a-f92c365ed5b3"
    FakeClient.behavior["directory"] = {"members": []}
    response = await client.get(
        "/v1/desktop/team-bridge/directory", params={"tenant_id": tenant_id}
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"members": []}
    assert FakeClient.behavior["last_directory_tenant"] == tenant_id


async def test_directory_names_a_malformed_tenant_as_a_local_validation_error(api):
    client, _root, _discipline = api
    response = await client.get(
        "/v1/desktop/team-bridge/directory", params={"tenant_id": "../not-a-tenant"}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_request"
    assert detail["field"] == "tenant_id"
    assert "tenant_id" in detail["message"]
    assert "newer version" not in detail["message"]


async def test_status_composes_state_local_config_consent_and_the_screening_receipt(api):
    client, _root, discipline = api
    response = await client.get("/v1/desktop/team-bridge/status?boundary=app_start")
    assert response.status_code == 200
    result = response.json()["result"]

    assert result["state"] == STATE_READY
    assert result["boundary"] == "app_start"
    assert result["from_cache"] is False
    # The §5.6 reading the renderer binds to (computed once, backend-side), and
    # the read family's availability receipt NEXT TO it (spec M-11 / review R-4):
    # a renderer must be able to read which read operations exist before it calls
    # one, rather than probing for them.
    assert result["capability"] == 1
    assert result["availability"] == {
        "metadata_inbox": True,
        # M1a: the detail read and the list excerpts EXIST on this build, and
        # both answer only through the shared admission predicate.
        "screened_detail": True,
        "local_events": False,
    }
    assert result["surface_state"] == "B"
    assert result["tenant_id"] == "tnt_1"
    assert result["visibility"] == {
        "settings": True,
        "inbox": False,
        "account_door": False,
        "onboarding": True,
    }
    assert result["read_only"] is False
    assert result["can_receive"] is False
    assert result["can_decide"] is False
    # The captured-account guard receipt (R6) and the refused-slot record (R3).
    assert result["consent_account_guard"] is True
    assert result["state_note"] is None
    assert result["trial_ended"] is None
    assert result["texts_rejected"] == []
    # The local keys the renderer composes its gate from.
    # The consent hold: an absent local key reads as OFF.
    assert result["local"] == {
        "enrolled": False,
        "enabled": False,
        "onboarding": "",
        "session": "",
    }
    # The consent renders exactly as served, with its source named.
    assert result["consent"] == {
        "version": "bridge_consent_v1",
        "text": "the served text",
        "source": "served",
    }
    # Screening is an invariant receipt, never a setting (§8, §13.9). The ONE
    # choice it carries is WHICH evaluated screener is tried first, plus the
    # vetted list to choose from — served here because a renderer cannot import
    # ``SCREENING_EVALUATED_MODELS``. No choice is stored on this machine.
    assert result["screening"]["required"] is True
    assert result["screening"]["preferred"] is None
    assert result["screening"]["models"] == [
        {
            "value": "anthropic/claude-sonnet-5-5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-5-5",
        },
        {
            "value": "radient/anthropic/claude-sonnet-5.5",
            "provider": "radient",
            "model_id": "anthropic/claude-sonnet-5.5",
        },
        {
            "value": "anthropic/claude-opus-5-5",
            "provider": "anthropic",
            "model_id": "claude-opus-5-5",
        },
        {
            "value": "radient/anthropic/claude-opus-5.5",
            "provider": "radient",
            "model_id": "anthropic/claude-opus-5.5",
        },
    ]
    assert result["error"] is None
    assert discipline.boundaries == ["app_start"]


def _ended_row(tenant_id: str, **extra: Any) -> dict[str, Any]:
    # The QA round-1 (Q5) wire shape after a trial ends: the org row is
    # ``eligible:false`` with no endpoint (owner, or a member the end disabled),
    # and agent-server #296 marks it positively with ``trial_ended_at``.
    row: dict[str, Any] = {
        "tenant_id": tenant_id,
        "tenant_name": "Org",
        "eligible": False,
        "endpoint": None,
        "counts": {"unread": 0, "requests_pending": 0, "blocked": 0},
        "trial_end": "2026-11-01T00:00:00Z",
        "trial_ended_at": "2026-11-01T00:00:00Z",
    }
    row.update(extra)
    return row


async def test_status_reports_transfer_signin_readiness_from_the_fresh_receipt(api, monkeypatch):
    """``transfer.state`` drives the desktop "sign in once" banner.

    It comes from the shared readiness helper, fed the discipline's own
    allow-listed feature receipt; no receipt (older hub, stale or failed
    status) is ``unavailable``, so the renderer never prompts.
    """
    from local_operator.team_bridge.types import OwnerSnapshot
    from local_operator.vault_agent import transfer_runtime as tr
    from local_operator.vault_agent import transfer_wire as tw
    from local_operator.vault_agent import trust

    client, _root, discipline = api
    base = "https://api.radienthq.com/v1"
    owner = OwnerSnapshot(7, "acc_1", "tnt_1", "bep_1", base, 1)
    monkeypatch.setattr(trust, "RELEASE_ROOT_PKS", (b"\x01" * 32,))
    monkeypatch.setattr(
        tw, "BRIDGE_PIN", tw.BridgePin("synthetic", base, "bridge", b"\x02" * 32, 0, 2**40)
    )
    monkeypatch.setattr(tr, "_read_bridge_active_owner", lambda _root: (True, owner))
    monkeypatch.setattr(tr, "has_transfer_state", lambda _root: False)
    receipt: dict[str, int] = {}
    discipline.cached_conversation_features = lambda: dict(receipt)

    async def state() -> Any:
        result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
        return result["transfer"]

    assert await state() == {"state": "unavailable"}
    receipt[tr.TRANSFER_INBOX_FEATURE] = 1
    assert await state() == {"state": "signin_required"}
    monkeypatch.setattr(tr, "has_transfer_state", lambda _root: True)
    monkeypatch.setattr(tr, "load_transfer_device", lambda _root, _owner: object())
    assert await state() == {"state": "ready"}

    def refused() -> dict[str, int]:
        raise tb_client.BridgeSignInRequired("signed out")

    monkeypatch.setattr(tr, "has_transfer_state", lambda _root: False)
    discipline.cached_conversation_features = refused
    assert await state() == {"state": "unavailable"}


async def test_status_carries_an_ended_trial_org_through_state_a(api):
    client, _root, discipline = api
    discipline.check_result = _status_check(
        payload={"api_version": "1", "available": True, "tenants": [_ended_row("tnt_ended")]}
    )
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    # The selection and the letter are unchanged: nothing is eligible and
    # nothing is retained, so A with no selected tenant...
    assert result["surface_state"] == "A"
    assert result["tenant_id"] is None
    # ...but the ended org rides beside it, so the renderer can show the paused
    # band for THAT org instead of a trial on-ramp.
    assert result["trial_ended"] == {
        "tenant_id": "tnt_ended",
        "trial_ended_at": "2026-11-01T00:00:00Z",
    }


async def test_status_trial_ended_needs_positive_evidence_and_no_eligible_org(api):
    client, _root, discipline = api
    # ``eligible:false`` alone is NOT evidence of an ended trial (R9).
    bare = _ended_row("tnt_x")
    del bare["trial_ended_at"]
    discipline.check_result = _status_check(
        payload={"api_version": "1", "available": True, "tenants": [bare]}
    )
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["trial_ended"] is None
    # An eligible org is the machine's subject: an ended trial elsewhere is not news.
    eligible = {
        "tenant_id": "tnt_1",
        "tenant_name": "Org",
        "eligible": True,
        "endpoint": None,
        "counts": {"unread": 0, "requests_pending": 0, "blocked": 0},
    }
    discipline.check_result = _status_check(
        payload={
            "api_version": "1",
            "available": True,
            "tenants": [eligible, _ended_row("tnt_ended")],
        }
    )
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["tenant_id"] == "tnt_1"
    assert result["trial_ended"] is None
    # A retained-endpoint row (F) carrying the marker wins over an earlier
    # marked row, so ``trial_ended`` and ``tenant_id`` name the same org.
    retained = _ended_row("tnt_retained", endpoint={"endpoint_id": "ep_1", "state": "active"})
    discipline.check_result = _status_check(
        payload={
            "api_version": "1",
            "available": True,
            "tenants": [_ended_row("tnt_first"), retained],
        }
    )
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["surface_state"] == "F"
    assert result["tenant_id"] == "tnt_retained"
    assert result["trial_ended"]["tenant_id"] == "tnt_retained"
    # R2-1: a selected row WITHOUT the marker answers nothing, never another
    # org's marker — otherwise ``tenant_id`` and ``trial_ended`` disagree.
    unmarked = _ended_row("tnt_retained", endpoint={"endpoint_id": "ep_1", "state": "active"})
    del unmarked["trial_ended_at"]
    discipline.check_result = _status_check(
        payload={
            "api_version": "1",
            "available": True,
            "tenants": [_ended_row("tnt_other"), unmarked],
        }
    )
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["surface_state"] == "F"
    assert result["tenant_id"] == "tnt_retained"
    assert result["trial_ended"] is None


async def test_status_never_claims_a_receiver_that_is_not_installed(api):
    """D2a: ``connector`` says what the SERVICE is, and fails closed here.

    This suite's store is a scratch root, which is exactly the shape the
    per-user receiver unit must never serve on any platform (and a runner with
    no user service supervisor answers that instead), so the answer is a
    refusal code rather than a state.
    A status read that reported ``installed``/``loaded`` for a store nothing
    supervises is how "on but deaf" stays invisible.
    """

    client, _root, _discipline = api
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["connector"] in {"isolated", "no_supervisor"}, result["connector"]


async def test_status_asks_launchd_off_the_event_loop(api, monkeypatch):
    """R1-3: the status route's launchctl probe must not run on the loop.

    ``connector_state`` runs ``launchctl print`` (15 s timeout), so the route
    hands it to a worker thread. Asserted on the THREAD the probe observes,
    which is the mechanism itself rather than a timing.
    """

    import threading

    from local_operator.team_bridge.connector import install

    client, root, _discipline = api
    seen: list[threading.Thread] = []

    def spy(config_dir):
        seen.append(threading.current_thread())
        return install.STATE_MISSING

    monkeypatch.setattr(install, "connector_state", spy)
    response = await client.get("/v1/desktop/team-bridge/status")
    assert response.status_code == 200
    assert response.json()["result"]["connector"] == install.STATE_MISSING
    assert (
        seen and seen[0] is not threading.main_thread()
    ), "the launchctl probe ran on the event loop"


async def test_status_reports_signed_out_as_a_state_not_an_error(api, monkeypatch):
    client, _root, discipline = api
    discipline.check_result = _status_check(
        state=STATE_SIGNED_OUT, payload=None, account_id=None, fetched_at=None
    )
    response = await client.get("/v1/desktop/team-bridge/status")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["state"] == STATE_SIGNED_OUT
    assert result["consent"] is None


async def test_status_carries_a_refusal_as_data(api):
    client, _root, discipline = api
    discipline.check_result = _status_check(
        state="unavailable",
        error=BridgeRefusal("messaging_unavailable", "not launched", http_status=503),
    )
    response = await client.get("/v1/desktop/team-bridge/status")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["state"] == "unavailable"
    assert result["error"]["code"] == "messaging_unavailable"


async def test_settings_get_passes_the_payload_through(api):
    client, _root, _discipline = api
    payload = {"endpoint": None, "settings": {"tenant_id": "tnt_1", "eligible": True}}
    FakeClient.behavior["settings"] = payload
    response = await client.get("/v1/desktop/team-bridge/settings?tenant_id=tnt_1")
    assert response.status_code == 200
    # Passed through untouched, plus the ONE additive provenance flag and the
    # LOCAL Screening model block (this machine's choice cannot come from the
    # hub's answer).
    result = response.json()["result"]
    assert result["default_on"] is False
    assert result["endpoint"] is None
    # Machine-local typing preference (default on; typing design §7).
    assert result["share_typing"] is True
    assert result["settings"] == payload["settings"]
    # ... and that list really is the evaluated table, so the block is not
    # passing by echoing whatever it was handed.
    from local_operator.team_bridge.model_boundary import SCREENING_EVALUATED_MODELS

    assert result["screening"]["preferred"] is None
    assert [entry["value"] for entry in result["screening"]["models"]] == [
        f"{provider}/{model_id}" for provider, model_id in SCREENING_EVALUATED_MODELS
    ]


# -- default-on (bridge_consent_v2) additive contract ------------------------


def _v2_check() -> StatusCheck:
    base = _status_check()
    payload = dict(base.payload or {})
    payload["consent"] = {
        "version": "bridge_consent_v2",
        "text": "the served text",
        "accepted_versions": ["bridge_consent_v1", "bridge_consent_v2"],
    }
    texts = {
        "consent": AcceptedText(
            version="bridge_consent_v2", text="the served text", sha256="x", accepted_at=1.0
        )
    }
    return replace(base, payload=payload, texts=texts)


async def test_status_exposes_the_default_on_inputs_for_the_banner(api):
    client, _root, discipline = api
    discipline.check_result = _v2_check()
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    # An absent key reads ON only while v2 is in force; the banner flag is pending
    # until dismissed. The full v2 text rides ``consent`` for "Read what this means".
    assert result["default_on"] == {"in_force": True, "notice_pending": True}
    assert result["local"]["enabled"] is True
    assert result["consent"]["version"] == "bridge_consent_v2"
    assert result["consent"]["text"] == "the served text"


async def test_status_v1_payload_is_unchanged_apart_from_the_additive_block(api):
    client, _root, _discipline = api
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["default_on"] == {"in_force": False, "notice_pending": True}
    assert result["local"] == {
        "enrolled": False,
        "enabled": False,
        "onboarding": "",
        "session": "",
    }


async def test_status_carries_the_screening_summary_and_survives_damage(api):
    """PR #3189: ``screening_summary`` rides the status read; a damaged store
    (nested categories JSON, a non-numeric ``created_at``) still answers 200."""

    import sqlite3
    import time

    from local_operator.team_bridge.store import OwnerReceipt, Store, state_db_path
    from local_operator.team_bridge.types import OwnerSnapshot

    client, root, _discipline = api
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["screening_summary"] is None  # not enrolled

    owner = OwnerSnapshot(
        credential_id=7,
        account_id="acc_a",
        tenant_id="tnt_1",
        endpoint_id="bep_1",
        canonical_base_url="https://qa.invalid/v1",
        enrollment_generation=1,
    ).validated()
    store = Store(root)
    store.commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "ref-1"))
    store.persist_hold(owner, "bmsg_pair1", "delivery_failed")
    with sqlite3.connect(state_db_path(root)) as conn:
        conn.execute("UPDATE screening_holds SET created_at = 'not-a-number'")
        conn.execute(
            "INSERT INTO screening_receipts (owner_key, message_id, body_sha256, "
            "template_sha256, prompt_version, model, verdict, categories, envelope_digest, "
            "admission_revision, policy_epoch, creator_generation, created_at) "
            "SELECT owner_key, 'bcmsg_r1', '', '', '', '', 'reject', '[[\"x\"]]', '', '', "
            "1, 1, ? FROM enrollments",
            (time.time(),),
        )

    response = await client.get("/v1/desktop/team-bridge/status")
    assert response.status_code == 200
    summary = response.json()["result"]["screening_summary"]
    assert summary["held"]["count"] == 1
    assert summary["held"]["by_code"] == {"delivery_failed": 1}
    assert summary["rejected_24h"]["by_category"] == {"unknown": 1}


async def test_status_store_reads_run_off_the_event_loop(api, monkeypatch):
    """Serve stall, 2026-11-15: ``read_screening_status`` ran on the loop thread.

    The dump showed ``status`` -> ``read_screening_status`` -> ``_live_generation``
    on MAIN: a SQLite read that waits out the store's busy timeout inside the
    call, so a contended store held every other route (``/health`` included).
    Both of the route's store reads (screening and the F8 delivery hold) must
    run on a worker thread.
    """

    from local_operator.team_bridge import store as tb_store

    threads: dict[str, str] = {}
    real_screening = tb_store.read_screening_status
    real_hold = desktop_team_bridge._delivery_hold

    def screening(config_dir):
        threads["screening"] = threading.current_thread().name
        return real_screening(config_dir)

    def hold(config_manager):
        threads["hold"] = threading.current_thread().name
        return real_hold(config_manager)

    monkeypatch.setattr(tb_store, "read_screening_status", screening)
    monkeypatch.setattr(desktop_team_bridge, "_delivery_hold", hold)
    client, _root, _discipline = api

    response = await client.get("/v1/desktop/team-bridge/status")

    assert response.status_code == 200
    loop_thread = threading.current_thread().name
    assert set(threads) == {"screening", "hold"}
    assert loop_thread not in threads.values(), threads


async def test_status_screening_summary_survives_non_finite_timestamps(api):
    """PR #3189 review round 2, m4: ``created_at`` = +inf/-inf/``'NaN'`` and an
    infinite breaker deadline still answer 200 with strict-JSON numbers. (A
    float NaN binds as NULL, which the NOT NULL column refuses.)"""

    import sqlite3

    from local_operator.team_bridge.store import OwnerReceipt, Store, state_db_path
    from local_operator.team_bridge.types import OwnerSnapshot

    client, root, _discipline = api
    owner = OwnerSnapshot(
        credential_id=7,
        account_id="acc_a",
        tenant_id="tnt_1",
        endpoint_id="bep_1",
        canonical_base_url="https://qa.invalid/v1",
        enrollment_generation=1,
    ).validated()
    store = Store(root)
    store.commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "ref-1"))
    for message_id in ("bmsg_inf", "bmsg_ninf", "bmsg_nan"):
        store.persist_hold(owner, message_id, "provider_error")
    with sqlite3.connect(state_db_path(root)) as conn:
        for message_id, value in (
            ("bmsg_inf", float("inf")),
            ("bmsg_ninf", float("-inf")),
            ("bmsg_nan", "NaN"),
        ):
            conn.execute(
                "UPDATE screening_holds SET created_at = ? WHERE message_id = ?",
                (value, message_id),
            )
        conn.execute(
            "INSERT INTO screening_breaker (account_scope, failures, open_until, updated_at) "
            "VALUES (?,?,?,?)",
            ("https://qa.invalid/v1|acc_a", float("inf"), float("inf"), 1.0),
        )

    response = await client.get("/v1/desktop/team-bridge/status")
    assert response.status_code == 200
    assert "Infinity" not in response.text and "NaN" not in response.text
    summary = response.json()["result"]["screening_summary"]
    assert summary["held"]["count"] == 3
    assert summary["held"]["oldest_age_s"] is None
    assert summary["breaker"] == {"state": "closed", "failures": 0, "open_until": None}


async def test_an_explicit_local_off_wins_over_a_served_v2(api):
    client, root, discipline = api
    discipline.check_result = _v2_check()
    from local_operator.team_bridge.settings import record_local_enabled

    record_local_enabled(root, False)
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["local"]["enabled"] is False
    assert result["default_on"]["in_force"] is True


async def test_settings_get_flags_default_on_provenance(api):
    client, _root, _discipline = api
    for via, expected in (("default_on", True), ("settings", False), ("dialog", False)):
        FakeClient.behavior["settings"] = {
            "endpoint": {
                "id": "bep_1",
                "consent": {"version": "bridge_consent_v2", "consented_via": via},
            },
            "settings": {},
        }
        result = (await client.get("/v1/desktop/team-bridge/settings")).json()["result"]
        assert result["default_on"] is expected
        # The hub's own block passes through untouched.
        assert result["endpoint"]["consent"]["consented_via"] == via


async def test_dismiss_marks_the_notice_seen_idempotently_and_it_never_returns(api):
    client, root, discipline = api
    discipline.check_result = _v2_check()
    for _ in range(2):
        response = await client.post("/v1/desktop/team-bridge/onboarding/dismiss")
        assert response.status_code == 200
        assert response.json()["result"] == {"onboarding": "seen"}
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["default_on"]["notice_pending"] is False
    assert result["local"]["onboarding"] == "seen"


async def test_a_client_surface_can_never_claim_default_on(api):
    client, _root, _discipline = api
    calls = FakeClient.calls
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={
            "state": "active",
            "consent_version": "bridge_consent_v2",
            "consented_via": "default_on",
            "expected_account_id": "acc_1",
        },
    )
    assert response.status_code == 422
    assert FakeClient.calls == calls


# -- the directory read (pair backend: GET /v1/messaging/directory) ----------

DIRECTORY = "/v1/desktop/team-bridge/directory"


def _directory_payload() -> dict[str, Any]:
    return {
        "members": [
            {
                "account_id": "acc_2",
                "display_label": "Ada Lovelace",
                "role": "admin",
                "bridge_enabled": True,
                "bridge_state": "active",
            },
            {
                "account_id": "acc_3",
                "display_label": "Grace Hopper",
                "role": "member",
                "bridge_enabled": False,
                "bridge_state": "disabled",
            },
        ]
    }


async def test_directory_passes_the_frozen_member_shape_through(api):
    """The frozen shape is the pair's; this route adds and drops nothing."""

    client, _root, _discipline = api
    FakeClient.behavior["directory"] = _directory_payload()
    response = await client.get(f"{DIRECTORY}?tenant_id=tnt_1")

    assert response.status_code == 200
    assert response.json()["result"] == _directory_payload()
    assert FakeClient.behavior["last_directory_tenant"] == "tnt_1"


async def test_directory_requires_a_tenant_and_refuses_a_bad_grammar(api):
    """``tenant_id`` is the one required input; a malformed one is 422.

    The closed read-table answer carries no echo of the caller's value (S-RSA-7),
    and neither refusal reaches the upstream client.
    """

    client, _root, _discipline = api
    calls_before = FakeClient.calls
    missing = await client.get(DIRECTORY)
    assert missing.status_code == 422
    # The closed read-table answer, not FastAPI's echoing validation body.
    assert missing.json()["detail"]["code"] == "invalid_request"

    malformed = await client.get(f"{DIRECTORY}?tenant_id=../tnt_1")
    assert malformed.status_code == 422
    assert malformed.json()["detail"]["code"] == "invalid_request"
    assert "../tnt_1" not in malformed.text
    assert FakeClient.calls == calls_before, "a refused query reached the transport"


async def test_directory_carries_an_upstream_refusal_verbatim(api):
    """§6.5 status + code pass through, as the settings read already does."""

    client, _root, _discipline = api
    FakeClient.behavior["directory"] = BridgeRefusal(
        "bridge_not_available", "agent messages are not available", http_status=403
    )
    response = await client.get(f"{DIRECTORY}?tenant_id=tnt_1")

    assert response.status_code == 403
    assert response.json()["detail"] == {
        "code": "bridge_not_available",
        "message": "agent messages are not available",
    }


async def test_directory_maps_the_sign_in_state_to_a_401(api):
    client, _root, _discipline = api
    FakeClient.behavior["directory"] = BridgeSignInRequired(
        "Sign in to Radient to use agent messages."
    )
    response = await client.get(f"{DIRECTORY}?tenant_id=tnt_1")

    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "bridge_signin_required"


async def test_sign_in_required_maps_to_a_401_with_its_own_code(api):
    client, _root, _discipline = api
    FakeClient.behavior["settings"] = BridgeSignInRequired(
        "Sign in to Radient to use agent messages."
    )
    response = await client.get("/v1/desktop/team-bridge/settings")
    assert response.status_code == 401
    assert response.json()["detail"] == {
        "code": "bridge_signin_required",
        "message": "Sign in to Radient to use agent messages.",
    }


async def test_put_settings_requires_state_in_the_body(api):
    client, _root, _discipline = api
    response = await client.put("/v1/desktop/team-bridge/settings", json={"tenant_id": "tnt_1"})
    assert response.status_code == 422


async def test_put_settings_requires_the_captured_account_guard(api):
    """R6: an unguarded settings write is not a shape this plane accepts.

    Without the captured account the dialog-replay guard is impossible to
    enforce, so the desktop body REFUSES the request outright (422, empty
    body semantics) and no bridge client is ever constructed.
    """

    client, _root, _discipline = api
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused"},
    )
    assert response.status_code == 422
    assert FakeClient.instances == []


async def test_put_allowlist_requires_the_captured_account_guard(api):
    client, _root, _discipline = api
    response = await client.put(
        "/v1/desktop/team-bridge/allowlist",
        json={"entries": []},
    )
    assert response.status_code == 422
    assert FakeClient.instances == []


async def test_a_stale_captured_account_maps_to_account_mismatch(api):
    """R6/Q1: the client's guard refusal surfaces as a refresh-status signal."""

    client, _root, discipline = api
    FakeClient.behavior["put_settings"] = BridgeRefusal(
        "account_mismatch", "prepared for a different account", http_status=409
    )
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused", "expected_account_id": "acc_a"},
    )
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "account_mismatch"
    # The staleness signal: re-read status before the user tries again.
    assert detail["refresh_status"] is True
    assert discipline.invalidated == 1


async def test_the_captured_account_reaches_the_client_verbatim(api):
    client, _root, _discipline = api
    FakeClient.behavior["put_settings"] = {"endpoint": None}
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused", "expected_account_id": "acc_7"},
    )
    assert response.status_code == 200
    assert FakeClient.behavior["last_put_kwargs"]["expected_account_id"] == "acc_7"


async def test_put_settings_local_precondition_failures_are_422_client_bugs(api):
    client, _root, _discipline = api
    FakeClient.behavior["put_settings"] = ValueError(
        "a pause or opt-out must be sent alone (RFC §5.2)"
    )
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused", "label": "My agent", "expected_account_id": "acc_1"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_request"


async def test_put_settings_consent_conflict_flags_refresh_and_invalidates_the_cache(api):
    client, _root, discipline = api
    FakeClient.behavior["put_settings"] = BridgeRefusal(
        "consent_version_unknown", "the consent version moved", http_status=409
    )
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={
            "state": "active",
            "consent_version": "bridge_consent_v1",
            "expected_account_id": "acc_1",
        },
    )
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "consent_version_unknown"
    # §5.2: refresh status and re-render — the cached consent must not be served.
    assert detail["refresh_status"] is True
    assert discipline.invalidated == 1


async def test_put_settings_refusal_carries_details_and_retry_after(api):
    client, _root, _discipline = api
    FakeClient.behavior["put_settings"] = BridgeRefusal(
        "rate_limited",
        "slow down",
        http_status=429,
        details={"retry_after_seconds": 7},
        retry_after_seconds=7,
    )
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused", "expected_account_id": "acc_1"},
    )
    assert response.status_code == 429
    detail = response.json()["detail"]
    assert detail["retry_after_seconds"] == 7
    assert detail["details"] == {"retry_after_seconds": 7}


async def test_allowlist_get_composes_entries_and_the_view(api):
    client, _root, _discipline = api
    FakeClient.behavior["allowlist"] = {
        "allowlist": {
            "tenant_id": "tnt_1",
            "entries": [
                {"direction": "send", "effect": "allow", "target": {"endpoint_id": "bep_1"}}
            ],
        }
    }
    response = await client.get("/v1/desktop/team-bridge/allowlist")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["allowlist"]["tenant_id"] == "tnt_1"
    assert result["view"]["directions"]["send"] == {
        "mode": "listed_only",
        "allow": 1,
        "deny": 0,
    }
    assert result["view"]["cues"]["removing_allow_does_not_stop_open_thread"] is True


async def test_put_allowlist_rejects_more_than_two_hundred_entries(api):
    client, _root, _discipline = api
    entries = [
        {"direction": "send", "effect": "allow", "target": {"endpoint_id": f"bep_{i}"}}
        for i in range(201)
    ]
    response = await client.put(
        "/v1/desktop/team-bridge/allowlist",
        json={"entries": entries, "expected_account_id": "acc_1"},
    )
    assert response.status_code == 422


async def test_put_allowlist_forwards_the_replace_set(api):
    client, _root, _discipline = api
    entry = {"direction": "receive", "effect": "deny", "target": {"account_id": "acc_9"}}
    FakeClient.behavior["put_allowlist"] = {"allowlist": {"tenant_id": "tnt_1", "entries": [entry]}}
    response = await client.put(
        "/v1/desktop/team-bridge/allowlist",
        json={"entries": [entry], "tenant_id": "tnt_1", "expected_account_id": "acc_1"},
    )
    assert response.status_code == 200
    assert FakeClient.behavior["last_entries"] == [entry]
    result = response.json()["result"]
    assert result["view"]["directions"]["receive"]["mode"] == "class_default"


async def test_every_route_requires_the_desktop_bearer(tmp_path: Path, monkeypatch):
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setattr(tb_client, "TeamBridgeClient", FakeClient)
    app = FastAPI()
    app.state.config_manager = ConfigManager(root)
    app.include_router(desktop_team_bridge.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer wrong-token"},
    ) as client:
        for method, path in [
            ("GET", "/v1/desktop/team-bridge/status"),
            ("GET", "/v1/desktop/team-bridge/settings"),
            ("PUT", "/v1/desktop/team-bridge/settings"),
            ("GET", "/v1/desktop/team-bridge/directory?tenant_id=tnt_1"),
            ("GET", "/v1/desktop/team-bridge/allowlist"),
            ("PUT", "/v1/desktop/team-bridge/allowlist"),
        ]:
            response = await client.request(method, path, json={"state": "paused"})
            assert response.status_code == 401, (method, path)


# ---------------------------------------------------------------------------
# The retained consumer (review round 3, Q6): the STATUS route over ONE
# server-style manager must see an EXTERNAL process's writes on the NEXT
# request. QA measured the defect: with the same retained manager, a fresh
# reader saw the new pair while this route kept returning the stale one until
# that very manager was reloaded (masked in production by the general
# settings route's explicit reload, which this test never calls).
# ---------------------------------------------------------------------------


def _external(lines: str) -> None:
    """Run a REAL separate process against the isolated config; fail loudly.

    ``_spawn_allowed`` is the tripwire's one subprocess hole and this is where
    it is asked for: the process is this repo's own script against a scratch
    config, with no socket and no credential.
    """

    env = {k: v for k, v in os.environ.items() if not k.startswith(("CMUX_", "LOP_"))}
    with _spawn_allowed():
        result = subprocess.run(
            [sys.executable, "-c", lines],
            env=env,
            cwd=str(Path(__file__).resolve().parents[3]),
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert result.returncode == 0, result.stderr


@pytest_asyncio.fixture
async def retained_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """One retained manager == the dependency identity, with the REAL route stack.

    No FakeClient and no discipline stub: the isolated config carries NO
    Radient credentials, so the real discipline answers ``signed_out`` with
    zero wire calls while the LOCAL block still renders from the config keys —
    exactly the surface this regression is about. Mounted ASGI WITHOUT the
    app's lifespan: the defect under test is the retained manager's lifetime,
    not a startup hook, and that scope is stated rather than implied (this is
    not a full-daemon claim).
    """

    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    root = tmp_path / ".local-operator"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    app = FastAPI()
    app.state.config_manager = ConfigManager(root)  # THE retained manager
    app.include_router(desktop_team_bridge.router)
    with _real_client_allowed():
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost", headers=AUTH
        ) as client:
            yield client, root, app


async def test_status_reads_hot_writes_through_a_retained_manager(retained_api):
    """Q6: the NEXT status request sees an external write — no reload, no GET.

    Deliberately no fiction: no fixture poll, no manager replacement, no
    intervening general-settings GET (whose explicit reload would mask the
    failure). The response bodies below are the HTTP layer's real output.
    """

    client, root, app = retained_api
    manager = app.state.config_manager

    first = await client.get("/v1/desktop/team-bridge/status?boundary=app_start")
    assert first.status_code == 200
    first_body = first.json()["result"]
    assert first_body["state"] == STATE_SIGNED_OUT
    assert first_body["local"] == {
        "enrolled": False,
        "enabled": False,
        "onboarding": "",
        "session": "",
    }

    # A real separate process writes the registered keys through settings_io.
    _external(
        "import pathlib\n"
        "from local_operator import settings_io\n"
        "from local_operator.config import ConfigManager\n"
        f"cm = ConfigManager(pathlib.Path({str(root)!r}))\n"
        "settings_io.write_setting(cm, settings_io.BY_KEY['team_bridge.enabled'], True)\n"
        "settings_io.write_setting(cm, settings_io.BY_KEY['team_bridge.session'],"
        " 'synthetic-r3-live-session')\n"
    )
    second = await client.get("/v1/desktop/team-bridge/status?boundary=surface_open")
    second_local = second.json()["result"]["local"]
    assert second_local["enabled"] is True
    assert second_local["session"] == "synthetic-r3-live-session"
    assert app.state.config_manager is manager  # same dependency identity

    # Disable + clear converge on the next request as well.
    _external(
        "import pathlib\n"
        "from local_operator import settings_io\n"
        "from local_operator.config import ConfigManager\n"
        f"cm = ConfigManager(pathlib.Path({str(root)!r}))\n"
        "settings_io.write_setting(cm, settings_io.BY_KEY['team_bridge.enabled'], False)\n"
        "settings_io.write_setting(cm, settings_io.BY_KEY['team_bridge.session'], '')\n"
    )
    third = await client.get("/v1/desktop/team-bridge/status?boundary=surface_open")
    assert third.json()["result"]["local"] == {
        "enrolled": False,
        "enabled": False,
        "onboarding": "",
        "session": "",
    }

    # An onboarding-only document edit (a key settings_io cannot write — it is
    # deliberately unregistered) is adopted even though NO registered key
    # moved: the watcher swaps its snapshot while reporting no change.
    _external(
        "import pathlib, yaml\n"
        f"p = pathlib.Path({str(root)!r}, 'config.yml')\n"
        "doc = yaml.safe_load(p.read_text()) or {}\n"
        "doc.setdefault('values', {}).setdefault('team_bridge', {})['onboarding'] = 'seen'\n"
        "p.write_text(yaml.safe_dump(doc))\n"
    )
    fourth = await client.get("/v1/desktop/team-bridge/status?boundary=window_focus")
    assert fourth.json()["result"]["local"]["onboarding"] == "seen"

    # A malformed document keeps the LAST-GOOD snapshot: bytes untouched, no
    # ``.bad`` backup, values unchanged.
    malformed = "::: not yaml :::\n"
    _external(
        "import pathlib\n" f"pathlib.Path({str(root)!r}, 'config.yml').write_text({malformed!r})\n"
    )
    malformed_bytes = (root / "config.yml").read_bytes()
    fifth = await client.get("/v1/desktop/team-bridge/status?boundary=window_focus")
    fifth_local = fifth.json()["result"]["local"]
    assert fifth_local == {
        "enrolled": False,
        "enabled": False,
        "onboarding": "seen",
        "session": "",
    }
    # The unreadable document is left EXACTLY as written: no repair, no
    # rewrite, no ``config.yml.bad.<ts>`` moved aside (the last-good snapshot
    # is kept instead — the write guard's behaviour, not ``_load_config``'s).
    assert (root / "config.yml").read_bytes() == malformed_bytes
    assert list(root.glob("config.yml.bad*")) == []

    # A restored valid document advances.
    _external(
        "import pathlib, yaml\n"
        f"p = pathlib.Path({str(root)!r}, 'config.yml')\n"
        "p.write_text(yaml.safe_dump({'values': {'team_bridge':"
        " {'enabled': True, 'session': 'synthetic-r3-restored'}}}))\n"
    )
    sixth = await client.get("/v1/desktop/team-bridge/status?boundary=surface_open")
    sixth_local = sixth.json()["result"]["local"]
    assert sixth_local["enabled"] is True
    assert sixth_local["session"] == "synthetic-r3-restored"
    assert app.state.config_manager is manager


# -- the READ slice: the inbox read (metadata only, zero local writes) ---------

INBOX = "/v1/desktop/team-bridge/inbox"
HUB = "https://hub.example"


def _access(account_id: str = "acc_1", credential_id: int = 7) -> OAuthAccess:
    return OAuthAccess(
        access_token="synthetic-bearer",
        credential_id=credential_id,
        account_id=account_id,
        kind="oauth",
    )


def _owner(*, tenant_id: str = "tnt_1", generation: int = 5) -> OwnerSnapshot:
    return OwnerSnapshot(
        credential_id=7,
        account_id="acc_1",
        tenant_id=tenant_id,
        endpoint_id="ep_1",
        canonical_base_url=HUB,
        enrollment_generation=generation,
    )


# --- M1a shared fixtures: the wire item and the proof that could admit it ---


def _wire_item(
    *,
    message_id: str = "bmsg_1",
    body: str = "could you approve the Q3 spend for the enrichment pod?",
    state: str = "read",
    type_: str = "note",
    sender_name: str | None = "Priya Raman",
    body_hash: str | None = None,
    private_reason: str | None = None,
) -> dict[str, Any]:
    """ONE upstream item whose OWN hash matches — the shape the hub sends.

    Every field the predicate reads is present, so a case that denies content can
    only be denying it because of the term that case breaks, not because the
    fixture was thin. ``private_reason``/body are the sentinels the privacy cells
    put ON THE WIRE: nothing may ever return them verbatim.
    """

    text = body.encode("utf-8")
    message: dict[str, Any] = {
        "id": message_id,
        "thread_id": "bth_1",
        "tenant_id": "tnt_1",
        "type": type_,
        "seq": 4,
        "origin": "ep_9",
        "body": {"text": body},
        "body_hash": body_hash or hashlib.sha256(text).hexdigest(),
        "recipient": {"account_id": "acc_1", "endpoint_id": "ep_1"},
    }
    if private_reason is not None:
        message["private_reason"] = private_reason
    sender: dict[str, Any] = {"account_id": "acc_9", "endpoint_id": "ep_9"}
    if sender_name is not None:
        sender["name"] = sender_name
    return {
        "message": message,
        "delivery": {"state": state, "state_at": None},
        "thread": {"id": "bth_1", "status": "open", "tenant_id": "tnt_1"},
        "sender": sender,
    }


def _plant_proof(
    root: Path,
    owner: OwnerSnapshot,
    item: Mapping[str, Any],
    **overrides: Any,
) -> None:
    """Plant the policy + receipt + CONFIRMED read intent that could admit ``item``.

    The receipt's two hashes are DERIVED from the item with the product's own
    validator, so the fixture cannot accidentally mint a tuple the pipeline would
    never have written; each override then breaks exactly ONE term, which is what
    makes a refusal cell discriminating rather than generic.
    """

    envelope, code = validate_envelope(owner, item)
    assert code is None and envelope is not None, code
    # The PUBLISHED policy and the RECEIPT can disagree in these three fields, and
    # that disagreement is exactly what the currency terms exist to catch — so a
    # case may set them apart rather than only moving the pair together.
    template: str = overrides.pop("template", "ab" * 32)
    model: str = overrides.pop("model", "m-1")
    revision: str = overrides.pop("revision", "r-1")
    policy_template: str = overrides.pop("policy_template", template)
    policy_model: str = overrides.pop("policy_model", model)
    policy_revision: str = overrides.pop("policy_revision", revision)
    verdict: str = overrides.pop("verdict", "allow")
    categories: tuple[str, ...] = overrides.pop("categories", ())
    generation: int = overrides.pop("generation", owner.enrollment_generation)
    intent: str | None = overrides.pop("intent", "confirmed")
    receipt_body: str = overrides.pop("receipt_body", envelope.body_sha256)
    receipt_envelope: str = overrides.pop("receipt_envelope", envelope.envelope_digest)
    policy: bool = overrides.pop("policy", True)
    with_receipt: bool = overrides.pop("receipt", True)
    epoch_offset: int = overrides.pop("epoch_offset", 0)
    categories_text: str | None = overrides.pop("categories_text", None)
    hold: str | None = overrides.pop("hold", None)
    intent_body: str = overrides.pop("intent_body", receipt_body)
    # The intent's OWN tuple, one knob per member (review R-1): every member is
    # compared by ``_intent_matches``, so every member needs a case that moves
    # only it — otherwise a comparison that stopped comparing ships green on the
    # privacy boundary. All of them default to what a real pipeline writes.
    intent_model: str = overrides.pop("intent_model", model)
    intent_prompt_version: str = overrides.pop("intent_prompt_version", "bridge-screen-v1")
    intent_template: str = overrides.pop("intent_template", template)
    intent_verdict: str = overrides.pop("intent_verdict", "allow")
    intent_categories: tuple[str, ...] = overrides.pop("intent_categories", categories)
    intent_categories_text: str | None = overrides.pop("intent_categories_text", None)
    # ``record_ack_intent`` requires an ALLOW receipt for ``target=read``, so a
    # read intent with any other verdict is a state the product's API cannot
    # mint — and the tuple comparison still has to cover it (a copied row, an
    # older store). It therefore rides the same raw-write escape hatch as the
    # two text knobs below.
    intent_verdict_text: str | None = overrides.pop("intent_verdict_text", None)
    # The TWO values no writer of this codebase could produce: TEXT where the
    # schema says INTEGER (a legal SQLite store), and categories text that is not
    # the array it claims to be. Both are written straight to the row after the
    # product's own API has committed it, exactly as ``categories_text`` does.
    # Epoch and creator_generation get SEPARATE text knobs (Q-R2-4): the two
    # answer to different terms — policy currency vs enrollment currency — and
    # each needs its own write-side regression cell.
    receipt_epoch_text: str | None = overrides.pop("receipt_epoch_text", None)
    receipt_generation_text: str | None = overrides.pop("receipt_generation_text", None)
    assert not overrides, overrides

    store = Store(root)
    epoch = 0
    if policy:
        epoch = store.publish_screening_policy(
            owner,
            version="bridge-screen-v1",
            template_sha256=policy_template,
            default_model=policy_model,
            revision=policy_revision,
        )
    if with_receipt:
        with sqlite3.connect(state_db_path(root)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO screening_receipts (owner_key, message_id, body_sha256, "
                "template_sha256, prompt_version, model, verdict, categories, envelope_digest, "
                "admission_revision, policy_epoch, creator_generation, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    _owner_key(owner),
                    str(item["message"]["id"]),
                    receipt_body,
                    template,
                    "bridge-screen-v1",
                    model,
                    verdict,
                    (
                        categories_text
                        if categories_text is not None
                        else json.dumps(list(categories))
                    ),
                    receipt_envelope,
                    revision,
                    epoch + epoch_offset,
                    generation,
                    1_700_000_000.0,
                ),
            )
        for column, raw in (
            ("policy_epoch", receipt_epoch_text),
            ("creator_generation", receipt_generation_text),
        ):
            if raw is None:
                continue
            with sqlite3.connect(state_db_path(root)) as conn:
                # The column name is this file's own constant, never caller text.
                conn.execute(
                    f"UPDATE screening_receipts SET {column} = ? "
                    "WHERE owner_key = ? AND message_id = ?",
                    (raw, _owner_key(owner), str(item["message"]["id"])),
                )
    if hold is not None:
        with sqlite3.connect(state_db_path(root)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO screening_holds "
                "(owner_key, message_id, hold_code, retry_at, created_at) VALUES (?,?,?,?,?)",
                (_owner_key(owner), str(item["message"]["id"]), hold, None, 1_700_000_000.0),
            )
    if intent is not None:
        # The intent's OWN tuple rides its own receipt object: a case that wants a
        # tuple nobody could have written passes ``intent_body`` (or any of the
        # per-member knobs above), so a cell can move ONE member at a time.
        planted = ScreeningReceipt(
            verdict=intent_verdict,
            model=intent_model,
            prompt_version=intent_prompt_version,
            template_sha256=intent_template,
            body_sha256=intent_body,
            categories=intent_categories,
        )
        intent_id = store.record_ack_intent(
            owner, str(item["message"]["id"]), "read", planted, "r" * 36
        )
        if intent == "confirmed":
            store.mark_ack_result(owner, intent_id, state="confirmed", error_code=None)
        elif intent == "conflict":
            store.mark_ack_result(owner, intent_id, state="conflict", error_code="conflict")
        for column, raw in (
            ("categories", intent_categories_text),
            ("verdict", intent_verdict_text),
        ):
            if raw is not None:
                with sqlite3.connect(state_db_path(root)) as conn:
                    conn.execute(
                        f"UPDATE ack_intents SET {column} = ? "
                        "WHERE owner_key = ? AND message_id = ? AND target = 'read'",
                        (raw, _owner_key(owner), str(item["message"]["id"])),
                    )


def _enroll(root: Path, *, enabled: bool = True, account_id: str = "acc_1") -> OwnerSnapshot:
    """Commit the owner + consent receipt H4 commits, and set the local switch.

    The switch is the DOCUMENT the running daemon reads (`values.team_bridge.
    enabled`), written the way the settings page writes it — the read path reads
    the file from disk, never a long-lived manager, so a fixture that set an
    in-memory value would test nothing.
    """
    owner = replace(_owner(), account_id=account_id)
    Store(root).commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "ref-1"))
    (root / "config.yml").write_text(
        yaml.safe_dump({"values": {"team_bridge": {"enabled": enabled}}})
    )
    return owner


def _query(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"expected_account_id": "acc_1", "tenant_id": "tnt_1"}
    base.update(overrides)
    return base


def _item(
    message_id: str = "bmsg_1",
    *,
    state: str = "unread",
    tenant_id: str = "tnt_1",
    recipient_account: str = "acc_1",
    recipient_endpoint: str | None = "ep_1",
    body: Any = None,
    private_reason: Any = None,
) -> dict[str, Any]:
    """One upstream item, in the frozen nested shape (``_project_item`` reads it).

    ``body``/``private_reason`` are the sentinels the privacy cells put ON THE
    WIRE: the projection never reads them, and the route must not either.
    """
    message: dict[str, Any] = {
        "id": message_id,
        "thread_id": "bth_1",
        "tenant_id": tenant_id,
        "type": "note",
        "seq": 4,
        "origin": "ep_9",
        "body_hash": "a" * 64,
        "recipient": {"account_id": recipient_account, "endpoint_id": recipient_endpoint},
    }
    if body is not None:
        message["body"] = body
    if private_reason is not None:
        message["private_reason"] = private_reason
    return {
        "message": message,
        "delivery": {"state": state, "state_at": None},
        "thread": {"id": "bth_1", "status": "open"},
        "sender": {"account_id": "acc_9", "endpoint_id": "ep_9"},
    }


def _page(*items: dict[str, Any], next_cursor: str | None = None) -> dict[str, Any]:
    return {
        "items": list(items),
        "next_cursor": next_cursor,
        "counts": {"unread": len(items), "requests_pending": 0, "blocked": 0},
    }


def _digest(root: Path) -> tuple[list[str], str]:
    """(new file names under the root, a content digest of every SQLite table).

    The zero-write proof, and it compares STATE rather than page bytes: SQLite's
    own ``CREATE TABLE IF NOT EXISTS`` can touch a database file without changing
    a row, so a proof built on mtimes would be a proof about SQLite. SQLite's
    WAL companions are excluded from the name list for the same reason — a reader
    may need them, and neither is this surface's write. An ack intent, a merged
    ref or a moved connector checkpoint WOULD show up here, in either half.

    BOTH database suffixes are hashed (review R-1). The bridge store is
    ``state.sqlite3``, not ``*.db`` — so the original ``rglob("*.db")`` matched
    NOTHING and the "state unchanged" half of every cell compared an empty digest,
    which is how a store this surface created went unseen.
    """
    names = sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and not path.name.endswith(("-wal", "-shm"))
    )
    digest = hashlib.sha256()
    for db in sorted({*root.rglob("*.db"), *root.rglob("*.sqlite3")}):
        connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            tables = [
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                )
            ]
            for table in tables:
                digest.update(table.encode("utf-8"))
                for row in connection.execute(f"SELECT * FROM {table} ORDER BY 1"):  # noqa: S608
                    digest.update(repr(row).encode("utf-8"))
        finally:
            connection.close()
    return names, digest.hexdigest()


def _seed_allow_receipt(root: Path, message_id: str) -> None:
    """Write ONE native screening receipt row into the committed store.

    Deliberately raw SQL: the receipt WRITER is the screening pipeline's own
    (``Store.finish_screening``, fenced on an attempt row, a policy fingerprint
    and the published epoch), and this cell's question is narrower — what a bare
    receipt ROW may make a read surface claim (review R-3 / M-12a). The owner key
    is read back out of ``enrollments`` rather than rebuilt here, so the seed
    cannot drift from the store's own encoding. Same seeding style as
    ``tests/unit/team_bridge/test_h5_envelope_negatives.py``.
    """

    with sqlite3.connect(state_db_path(root)) as conn:
        row = conn.execute("SELECT owner_key FROM enrollments WHERE state = 'committed'").fetchone()
        assert row is not None
        conn.execute(
            "INSERT INTO screening_receipts (owner_key, message_id, body_sha256, "
            "template_sha256, prompt_version, model, verdict, categories, "
            "envelope_digest, admission_revision, policy_epoch, creator_generation, "
            "created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                str(row[0]),
                message_id,
                "a" * 64,
                "b" * 64,
                "prompt-v1",
                "model-a",
                "allow",
                '["spam"]',
                "c" * 64,
                "adm-1",
                1,
                5,
                0.0,
            ),
        )


# Synthetic canonical UUIDs exercise the production identity SHAPE, not a real account.
UUID_ACCOUNT = "12345678-1234-4234-8234-123456789abc"
UUID_SENDER = "87654321-4321-4321-8321-cba987654321"


@pytest.mark.parametrize("account_id", ["acc_1", UUID_ACCOUNT])
@pytest.mark.parametrize("sender_id", ["acc_9", UUID_SENDER])
async def test_uuid_account_inbox_preserves_metadata_and_authority(api, account_id, sender_id):
    client, root, _discipline = api
    _enroll(root, account_id=account_id)
    FakeClient.behavior["access"] = _access(account_id)
    FakeClient.behavior["inbox"] = _page(_item(recipient_account=account_id))
    before = _digest(root)
    response = await client.get(
        INBOX, params=_query(expected_account_id=account_id, sender_account_id=sender_id)
    )
    assert response.status_code == 200
    assert FakeClient.behavior["last_inbox_kwargs"]["sender_account_id"] == sender_id
    assert _digest(root) == before


@pytest.mark.parametrize("account_id", ["acc_1", UUID_ACCOUNT])
async def test_uuid_account_all_read_query_and_path_guards_accept(account_id):
    desktop_team_bridge.TeamBridgeMessageQuery(expected_account_id=account_id, tenant_id="tnt_1")
    desktop_team_bridge.TeamBridgeInboxQuery(
        expected_account_id=account_id, tenant_id="tnt_1", sender_account_id=account_id
    )
    desktop_team_bridge._require_account_id(account_id)


@pytest.mark.parametrize(
    "account_id",
    [
        "",
        "../acc_1",
        "acc_1\n",
        UUID_ACCOUNT + "\n",
        " " + UUID_ACCOUNT,
        UUID_ACCOUNT.replace("-", ""),
        "{" + UUID_ACCOUNT + "}",
        "urn:uuid:" + UUID_ACCOUNT,
        UUID_ACCOUNT + "?tenant_id=tnt_other",
    ],
)
async def test_account_identity_negative_guards_remain_closed(account_id):
    from fastapi import HTTPException
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        desktop_team_bridge.TeamBridgeMessageQuery(
            expected_account_id=account_id, tenant_id="tnt_1"
        )
    for field in ("expected_account_id", "sender_account_id"):
        with pytest.raises(ValidationError):
            desktop_team_bridge.TeamBridgeInboxQuery(**_query(**{field: account_id}))
    with pytest.raises(HTTPException):
        desktop_team_bridge._require_account_id(account_id)


async def test_uuid_account_read_still_refuses_wrong_authority(api):
    client, root, _discipline = api
    _enroll(root, account_id=UUID_ACCOUNT)
    FakeClient.behavior["access"] = _access(UUID_SENDER)
    before = _digest(root)
    response = await client.get(INBOX, params=_query(expected_account_id=UUID_ACCOUNT))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "account_mismatch"
    assert FakeClient.behavior.get("last_inbox_kwargs") is None
    assert _digest(root) == before


async def test_the_inbox_read_needs_the_desktop_bearer(api):
    """The plane's gate first: a wrong or absent bearer never reaches the read.

    The fixture's client carries the correct bearer, and httpx has no per-request
    "remove this header", so this cell edits the per-test client's default header
    — the same object the gate reads on each request.
    """
    client, root, _discipline = api
    _enroll(root)
    original = client.headers["Authorization"]

    client.headers["Authorization"] = "Bearer not-the-token"
    wrong = await client.get(INBOX, params=_query())
    del client.headers["Authorization"]
    absent = await client.get(INBOX, params=_query())
    client.headers["Authorization"] = original

    assert wrong.status_code == 401
    assert absent.status_code == 401
    # No client, no wire call, no store work: the gate is a dependency.
    assert FakeClient.instances == []
    assert FakeClient.behavior.get("last_inbox_kwargs") is None


async def test_a_read_that_names_a_bad_id_is_refused_before_any_upstream_path(api):
    """S-RSA-5: grammar on the ids, BEFORE the transport can build a path.

    The upstream interpolates ids into ``/messaging/messages/{id}`` and folds
    them into query strings, so ``..`` or ``?`` in one rewrites the request; the
    probe that found this built ``/v1/messaging`` from ``..``. The rejected VALUE
    must not ride the refusal back either — the sentence is fixed.
    """
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())

    for bad in (
        _query(thread_id="../etc/passwd"),
        _query(sender_account_id="acc_1?tenant_id=tnt_other"),
        _query(after="x?y=1"),
        _query(state="screened"),
        _query(expected_account_id="acc_1/../acc_2"),
        # A trailing newline (review R-5): ``$`` matches before it, so only a
        # ``fullmatch`` validator refuses this value at the door.
        _query(thread_id="bth_1\n"),
        _query(expected_account_id="acc_1\n"),
    ):
        response = await client.get(INBOX, params=bad)
        assert response.status_code == 422, bad
        detail = response.json()["detail"]
        assert detail["code"] == "invalid_request"
        assert detail["message"] == desktop_team_bridge.INVALID_READ_QUERY
        assert str(bad) not in response.text

    # The grammar runs before the client exists: zero upstream path, zero calls.
    assert FakeClient.instances == []
    assert FakeClient.behavior.get("last_inbox_kwargs") is None


async def test_the_inbox_read_refuses_a_wrong_account_with_zero_upstream_and_zero_writes(api):
    """The captured-account receipt, on a READ: A's inbox is never B's answer."""
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access("acc_other")
    FakeClient.behavior["inbox"] = _page(_item())
    before = _digest(root)

    response = await client.get(INBOX, params=_query())

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "account_mismatch"
    assert (
        FakeClient.behavior.get("last_inbox_kwargs") is None
    ), "no wire call for a refused account"
    assert _digest(root) == before


async def test_the_inbox_read_answers_metadata_only_and_writes_nothing(api):
    """The ordinary page: ids, states, coarse codes — and not one local write."""
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()
    # The wire carries a body and a private reason; neither may reach the answer.
    FakeClient.behavior["inbox"] = _page(
        _item("bmsg_1", body={"text": "BODY-SENTINEL"}, private_reason="REASON-SENTINEL"),
        _item("bmsg_2", state="read"),
        next_cursor="MjU=",
    )
    before = _digest(root)

    response = await client.get(INBOX, params=_query())

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["mode"] == "receive"
    assert result["read_only"] is False
    assert result["history_reason"] is None
    assert result["read_capability"] == 1
    assert result["account_id"] == "acc_1"
    assert result["tenant_id"] == "tnt_1"
    assert result["owner"]["hub_origin"] == HUB
    assert result["next_cursor"] == "MjU="
    assert result["counts"] == {"items": 2, "unread": 1, "held": 0, "blocked": 0}
    assert result["body_included"] is False
    assert result["screening_detail_included"] is False
    assert result["local_events"] is False
    # The row is the ALLOWLIST, exactly — no field may appear beside it.
    assert set(result["items"][0]) == {
        "message_id",
        "thread_id",
        "message_type",
        "origin",
        "seq",
        "delivery",
        "sender",
        "recipient",
        "request",
        "screening",
        # The ONE field that may carry third-party text, and it is null unless
        # the shared predicate admitted these bytes (M1a).
        "content",
    }
    assert result["items"][0]["content"] is None
    assert result["items"][0]["message_id"] == "bmsg_1"
    assert result["items"][0]["delivery"] == {"state": "unread", "state_at": None}
    assert result["items"][0]["screening"] == {
        "state": "unreviewed",
        "hold_code": None,
        "retry_at": None,
    }
    assert "BODY-SENTINEL" not in response.text
    assert "REASON-SENTINEL" not in response.text
    # The wire call carried the caller's scope, never a widened one.
    wire = FakeClient.behavior["last_inbox_kwargs"]
    assert wire["tenant_id"] == "tnt_1"
    assert wire["limit"] == 50
    assert _digest(root) == before, "a read moved local state"


async def test_the_inbox_read_reports_a_hold_as_a_coarse_code_and_never_its_text(api):
    """A connector-written hold can quote provider prose; the row reports a CODE."""
    client, root, _discipline = api
    owner = _enroll(root)
    Store(root).persist_hold(
        owner, "bmsg_2", "provider_error: upstream said HOLD-PROSE", retry_at=123.0
    )
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item("bmsg_2"))

    response = await client.get(INBOX, params=_query())

    assert response.status_code == 200
    row = response.json()["result"]["items"][0]
    assert row["screening"]["state"] == "held"
    assert row["screening"]["hold_code"] == "unknown_hold"
    assert row["screening"]["retry_at"] == 123.0
    assert "HOLD-PROSE" not in response.text
    assert response.json()["result"]["counts"]["held"] == 1


async def test_an_allow_receipt_does_not_make_a_row_allowed(api):
    """M-12a / review R-3: a bare receipt is not admission, so the row stays unreviewed."""
    client, root, _discipline = api
    _enroll(root)
    _seed_allow_receipt(root, "bmsg_1")
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item("bmsg_1"))

    response = await client.get(INBOX, params=_query())

    assert response.status_code == 200
    assert response.json()["result"]["items"][0]["screening"] == {
        "state": "unreviewed",
        "hold_code": None,
        "retry_at": None,
    }


async def test_the_read_refuses_a_wire_that_cannot_name_the_committed_hub(api, monkeypatch):
    """Q3: the destination guard is load-bearing — a mutated base_url must refuse.

    QA round 1 measured that DELETING this guard left the whole suite green: the
    only thing that exercised it was an import-order accident. Both refusals fire
    BEFORE the wire is called.
    """
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())

    monkeypatch.setattr(FakeClient, "base_url", "https://evil.example")
    mismatched = await client.get(INBOX, params=_query())
    assert mismatched.status_code == 409
    assert mismatched.json()["detail"]["code"] == "destination_mismatch"
    assert FakeClient.behavior.get("last_inbox_kwargs") is None
    assert "evil.example" not in mismatched.text

    monkeypatch.setattr(FakeClient, "base_url", "")
    silent = await client.get(INBOX, params=_query())
    assert silent.status_code == 502
    assert silent.json()["detail"]["code"] == "no_destination_evidence"
    assert FakeClient.behavior.get("last_inbox_kwargs") is None


async def test_a_read_refuses_when_the_owner_moves_while_the_wire_answers(api):
    """Q4: the post-await ``_recheck`` is load-bearing (``owner_changed``).

    The store moves INSIDE the wire call — after the standing check, before the
    page is projected — which is the window the re-check exists for. Measured by
    QA round 1: removing it left the whole suite green.
    """
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())

    def move_owner() -> None:
        Store(root).commit_enrollment(
            _owner(generation=6), OwnerReceipt("bridge_consent_v1", "ref-2")
        )

    FakeClient.behavior["during_inbox"] = move_owner
    response = await client.get(INBOX, params=_query())

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "owner_changed"


async def test_a_read_refuses_a_query_name_it_does_not_accept(api):
    """Q5: an unknown query name is REFUSED, never silently dropped.

    FastAPI drops unknown query names, so a caller's typo (``threadId``) would
    otherwise read a WIDER page than the one they asked for — the model's
    ``extra=forbid`` never sees the query string.
    """
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()

    response = await client.get(INBOX, params={**_query(), "threadId": "bth_1"})

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_request"
    assert "threadId" not in response.text
    assert FakeClient.instances == []


async def test_a_read_over_a_bound_field_refuses_without_echoing_the_value(api):
    """R-6: every bound lives in the model, so no refusal echoes the input."""
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()

    oversize = "A" * 600
    for bad in (_query(after=oversize), _query(limit="SECRET-LIMIT"), _query(state="x" * 40)):
        response = await client.get(INBOX, params=bad)
        assert response.status_code == 422, bad
        assert response.json()["detail"]["code"] == "invalid_request"
        assert "SECRET" not in response.text
        assert "AAAA" not in response.text
    assert FakeClient.instances == []


async def test_a_damaged_store_is_refused_typed_and_left_alone(api):
    """M2-1: a store file that is not a database refuses typed, and is not repaired.

    The read-only accessors map any ``sqlite3.Error`` to ``state_unreadable``
    (review R-7), and until this cell that mapping had no test of its own: the
    reviewer's throw-away probe was the only thing that had ever reached it.
    """
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())

    damaged = b"this is not a database" * 32
    store_file = state_db_path(root)
    store_file.write_bytes(damaged)

    response = await client.get(INBOX, params=_query())

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "state_unreadable"
    assert detail["message"] == desktop_team_bridge.STATE_UNREADABLE
    assert store_file.read_bytes() == damaged, "the read repaired the store it refused"
    assert not list(root.rglob("state.sqlite3-wal"))
    assert FakeClient.behavior.get("last_inbox_kwargs") is None


async def test_the_read_path_never_reaches_a_write_capable_store_accessor(api, monkeypatch):
    """Q6 / R-1: swapping a writable accessor into the read path must fail here.

    The review's mutation put the writable ``Store.active_owner`` back inside
    ``_receive_fence`` and the whole suite stayed green: on that path the store
    already exists, so nothing observable changes and the main-file bytes are
    identical either way. No state-based assertion can pin that, so this cell
    pins the STRUCTURE — every write-capable reader this slice replaced raises if
    the read path reaches it — and then drives both the ordinary page and the
    nothing-enrolled refusal through it.
    """
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the read path called a write-capable store accessor")

    for name in ("active_owner", "owner_consent_receipt", "screening_hold", "receipt_for_message"):
        monkeypatch.setattr(Store, name, forbidden)
    with pytest.raises(AssertionError):
        # The guard is live, not a silently failing patch of a renamed method.
        Store(root).active_owner()

    read = await client.get(INBOX, params=_query())
    assert read.status_code == 200
    assert read.json()["result"]["items"][0]["screening"]["state"] == "unreviewed"

    # With the store gone, the refusal path must not reach them either.
    state_db_path(root).unlink()
    absent = await client.get(INBOX, params=_query())
    assert absent.status_code == 409
    assert absent.json()["detail"]["code"] == "history_context_unavailable"


async def test_a_machine_with_the_local_switch_off_reads_retained_history_read_only(api):
    """Paused/disabled: the same participant may READ what already arrived."""
    client, root, _discipline = api
    _enroll(root, enabled=False)
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())
    before = _digest(root)

    response = await client.get(INBOX, params=_query())

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["mode"] == "history"
    assert result["read_only"] is True
    assert result["history_reason"] == "bridge_off"
    assert result["items"][0]["message_id"] == "bmsg_1"
    assert _digest(root) == before


async def test_the_read_refuses_a_page_that_is_not_this_holders(api):
    """A foreign page refuses WHOLE: no partial render, no adoption."""
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()

    FakeClient.behavior["inbox"] = _page(_item("bmsg_1"), _item("bmsg_2", tenant_id="tnt_other"))
    foreign = await client.get(INBOX, params=_query())
    assert foreign.status_code == 409
    assert foreign.json()["detail"]["code"] == "wrong_tenant"
    assert "bmsg_1" not in foreign.text

    FakeClient.behavior["inbox"] = _page(_item("bmsg_1", recipient_endpoint="ep_other"))
    other_endpoint = await client.get(INBOX, params=_query())
    assert other_endpoint.status_code == 409
    assert other_endpoint.json()["detail"]["code"] == "wrong_recipient"
    assert "bmsg_1" not in other_endpoint.text

    # NO recipient endpoint is the same refusal: the connector's own binding
    # (``Store._check_binding``) requires the endpoint, so a row ``pull.inbox``
    # would drop must not render here either (round-1 review).
    before = _digest(root)
    FakeClient.behavior["inbox"] = _page(_item("bmsg_1", recipient_endpoint=None))
    unaddressed = await client.get(INBOX, params=_query())
    assert unaddressed.status_code == 409
    assert unaddressed.json()["detail"]["code"] == "wrong_recipient"
    assert "bmsg_1" not in unaddressed.text
    assert _digest(root) == before, "a refused read wrote local state"


async def test_the_read_refuses_a_machine_with_no_retained_namespace(api):
    """Nothing enrolled for this account: typed unavailable, never a guess."""
    client, root, _discipline = api
    (root / "config.yml").write_text(yaml.safe_dump({"values": {"team_bridge": {"enabled": True}}}))
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())

    before = _digest(root)
    response = await client.get(INBOX, params=_query())

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "history_context_unavailable"
    assert FakeClient.behavior.get("last_inbox_kwargs") is None
    # AND IT MADE NOTHING (review R-1/M-9): the store is opened READ-ONLY, so
    # "this machine holds nothing for you" must not leave a fresh,
    # DDL-initialised ``team_bridge/state.sqlite3`` behind.
    assert not (root / "team_bridge").exists(), "a refused read created the bridge store"
    assert not list(root.rglob("state.sqlite3"))
    assert _digest(root) == before


async def test_the_read_refuses_a_tenant_this_machine_did_not_enroll_with(api):
    """The named organization IS the scope; another one is not a filter."""
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["inbox"] = _page(_item())

    response = await client.get(INBOX, params=_query(tenant_id="tnt_other"))

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_tenant"
    assert FakeClient.behavior.get("last_inbox_kwargs") is None


async def test_the_read_slice_keeps_the_import_graph_off_the_boot_and_the_loop(
    tmp_path: Path,
) -> None:
    """`lop serve` never imports the router; its import pre-loads the read closure.

    The old cell asserted importing the route module left httpx unimported:
    that held while the module rode `server.app`'s boot graph. It is now
    lazy-included and pre-imports its handler closure at module scope (the
    off-loop hydration pass), so the two properties to pin are that
    `import server.app` stays light and that importing the route module leaves
    the read slice's client stack resident for the first request.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith(("CMUX_", "LOP_"))}
    env.update(HOME=str(tmp_path), LOCAL_OPERATOR_CONFIG_DIR=str(tmp_path / ".local-operator"))
    script = "\n".join(
        [
            "import sys",
            "import local_operator.server.app",
            "assert 'httpx' not in sys.modules, 'httpx on the boot graph'",
            "assert 'local_operator.server.routes.desktop_team_bridge' not in sys.modules, (",
            "    'the route module rode the boot graph'",
            ")",
            "from local_operator.server.routes import desktop_team_bridge as m",
            "paths = {str(r.path) for r in m.router.routes}",
            "assert '/v1/desktop/team-bridge/inbox' in paths, paths",
            "for name in ('httpx', 'local_operator.team_bridge.client',",
            "             'local_operator.team_bridge.read_context'):",
            "    assert name in sys.modules, f'{name} cold after importing the router'",
            "print('read slice: pre-imported off-loop')",
        ]
    )
    with _spawn_allowed():
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    assert result.returncode == 0, result.stderr
    assert "pre-imported off-loop" in result.stdout


def test_the_read_capability_is_advertised_without_moving_its_sibling() -> None:
    """Its OWN key (§7): reads are not a bump, and not a decision promise."""
    from local_operator.server.features import feature_flags

    flags = feature_flags()
    assert flags["team_bridge_read"] == 1
    assert flags["team_bridge"] == 1


# --- M1a: the single-message detail read -------------------------------------

DETAIL = "/v1/desktop/team-bridge/messages"


async def test_the_detail_read_answers_metadata_only_without_proof(api):
    """No local proof is the ORDINARY case, and it is not an error.

    A machine that has never screened this message has nothing that may admit its
    bytes, so the answer is the row plus ``content: null`` — a renderer draws the
    message and says it cannot show the text, instead of the route inventing
    either an error or a body.
    """

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    _enroll(root)
    FakeClient.behavior["message"] = _wire_item(
        private_reason="the model said the sender was pushy"
    )

    response = await client.get(f"{DETAIL}/bmsg_1", params=_query())

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["content"] is None
    assert result["item"]["content"] is None
    assert result["body_included"] is False
    assert result["screening_detail_included"] is False
    assert result["local_events"] is False
    assert result["item"]["message_id"] == "bmsg_1"
    assert result["item"]["screening"]["state"] == "unreviewed"
    # The wire's own private field never rides any answer.
    assert "pushy" not in response.text


async def test_the_detail_read_serves_the_body_only_on_the_whole_tuple(api):
    """The positive control beside the metadata cells: proof present, body served.

    The text is the fetched body, labelled as inert third-party content; the same
    predicate that refused the cells above is what let this one through, so the
    pair of them is what proves the predicate — not the assertion, and not a
    second code path that happens to return text.
    """

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    owner = _enroll(root)
    item = _wire_item()
    _plant_proof(root, owner, item)
    FakeClient.behavior["message"] = item

    response = await client.get(f"{DETAIL}/bmsg_1", params=_query())

    assert response.status_code == 200
    result = response.json()["result"]
    body = item["message"]["body"]["text"]
    assert result["content"]["text"] == body
    assert result["content"]["content_trust"] == "untrusted_external"
    assert result["content"]["content_format"] == "plain_text"
    assert result["content"]["truncated"] is False
    assert result["content"]["content_sha256"] == item["message"]["body_hash"]
    assert result["body_included"] is True
    assert result["screening_detail_included"] is True
    # R-4, pinned rather than only documented: the badge beside SERVED bytes is
    # still this machine's own hold state — the closed three-state vocabulary —
    # because what admitted the text is the tuple above, not anybody's screening.
    # A renderer reads it as "this machine recorded no hold"; the alternative (a
    # receipt-derived ``reviewed``) is a vocabulary change M-12a forbids here.
    assert result["item"]["screening"] == {
        "state": "unreviewed",
        "hold_code": None,
        "retry_at": None,
    }


@pytest.mark.parametrize(
    "bad_id",
    # The last-but-one value is the ENCODED newline: it is the one ``re.match``
    # would have accepted (``$`` matches before a trailing newline), so it is the
    # value that proves the route's ``fullmatch``. It rides percent-encoded
    # because a raw one cannot be put in a URL at all.
    ["bmsg_", "msg_1", "bmsg_1;x", "bmsg_1%0A", "bmsg_" + "a" * 65, "bmsg_1."],
)
async def test_a_message_id_outside_the_grammar_is_a_404_before_any_request(api, bad_id):
    """The id rides the PATH, so it is checked before the transport exists.

    ``FakeClient.instances == []`` is the load-bearing half: a 404 alone would not
    say whether the value reached the wire first. The trailing-newline value is
    the one ``re.match`` would have ACCEPTED (``$`` matches before it), which is
    why the route uses ``fullmatch``.
    """

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    _enroll(root)

    response = await client.get(f"{DETAIL}/{bad_id}", params=_query())

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "message_not_found"
    assert FakeClient.instances == [], "a malformed id reached the transport"


async def test_the_detail_read_refuses_a_query_name_it_does_not_accept(api):
    """An unknown name is refused, never dropped: a typo must not widen a read."""

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    _enroll(root)

    response = await client.get(f"{DETAIL}/bmsg_1", params={**_query(), "threadId": "bth_1"})

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_request"
    assert "threadId" not in response.text, "the refused value was echoed back"
    assert FakeClient.instances == []


async def test_the_detail_read_refuses_a_missing_capture_and_a_foreign_tenant(api):
    """Both scope terms are required, and the org is the enrollment, not a filter."""

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    _enroll(root)

    missing = await client.get(f"{DETAIL}/bmsg_1", params={"tenant_id": "tnt_1"})
    assert missing.status_code == 422
    assert missing.json()["detail"]["code"] == "invalid_request"
    assert FakeClient.instances == [], "a query with no capture reached the transport"

    foreign = await client.get(f"{DETAIL}/bmsg_1", params={**_query(), "tenant_id": "tnt_2"})
    assert foreign.status_code == 422
    assert foreign.json()["detail"]["code"] == "invalid_tenant"
    # The wire object exists by then (§3 constructs it before the org check, the
    # same order the page uses); what must NOT exist is a request on it.
    assert FakeClient.behavior.get("last_message_kwargs") is None


async def test_the_detail_read_is_zero_write(api):
    """The same invariant the page has: state before == state after (M-9/M-10)."""

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    owner = _enroll(root)
    item = _wire_item()
    _plant_proof(root, owner, item)
    FakeClient.behavior["message"] = item

    before = _digest(root)
    response = await client.get(f"{DETAIL}/bmsg_1", params=_query())
    after = _digest(root)

    assert response.status_code == 200
    assert before == after, "the detail read wrote to the bridge store"


async def test_a_held_message_answers_no_body_and_no_reason(api):
    """A hold outranks the receipt, and the stored code is reported COARSE.

    ``ack_not_confirmed:pending`` is connector-written and outside the closed hold
    vocabulary, so it is reported as ``unknown_hold``: the raw string could quote
    provider text, and the private reason beside it must not appear either.
    """

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    owner = _enroll(root)
    item = _wire_item(private_reason="quarantined for a reason")
    _plant_proof(root, owner, item, hold="ack_not_confirmed:pending")
    FakeClient.behavior["message"] = item

    response = await client.get(f"{DETAIL}/bmsg_1", params=_query())

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["content"] is None
    assert result["item"]["screening"]["state"] == "held"
    assert result["item"]["screening"]["hold_code"] == "unknown_hold"
    assert "ack_not_confirmed" not in response.text
    assert "quarantined" not in response.text


async def test_a_re_enrollment_during_the_detail_fetch_denies_the_body(api):
    """The post-await fence is load-bearing on THIS path too.

    Measured against its mutation: deleting the detail's ``_recheck`` leaves this
    cell (and every other cell here) green, which is why the hook exists.
    """

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    owner = _enroll(root)
    item = _wire_item()
    _plant_proof(root, owner, item)
    FakeClient.behavior["message"] = item

    def move_owner() -> None:
        Store(root).commit_enrollment(
            _owner(generation=6), OwnerReceipt("bridge_consent_v1", "ref-2")
        )

    FakeClient.behavior["during_message"] = move_owner

    response = await client.get(f"{DETAIL}/bmsg_1", params=_query())

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "owner_changed"


async def test_the_detail_read_refuses_a_machine_with_no_retained_namespace(api):
    """The detail's early refusal, and the store it must not leave behind.

    A machine with nothing enrolled for the signed-in account answers typed and
    unavailable — and it answers it WITHOUT creating the bridge store, which is
    the half a "409 either way" assertion would miss: ``state.sqlite3`` is
    ``mode=ro`` on an existing file or nothing at all, never a database this
    route made to explain its own answer.
    """

    client, root, _discipline = api
    (root / "config.yml").write_text(yaml.safe_dump({"values": {"team_bridge": {"enabled": True}}}))
    FakeClient.behavior["access"] = _access()
    FakeClient.behavior["message"] = _wire_item()

    before = _digest(root)
    response = await client.get(f"{DETAIL}/bmsg_1", params=_query())

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "history_context_unavailable"
    assert FakeClient.behavior.get("last_message_kwargs") is None
    assert not (root / "team_bridge").exists(), "a refused detail read created the bridge store"
    assert not list(root.rglob("state.sqlite3"))
    assert _digest(root) == before


# ---------------------------------------------------------------------------
# The per-arm guard controls (R-2, Q-R2-2), the header the APP's middleware
# supplies (R-6) and the damage code a text integer must map to (R-3): the
# things the cells above structurally cannot show.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arm_id", "trip", "operate"),
    [(arm_id, label, operate) for arm_id, _target, _attr, label, operate in _wire_arm_cases()],
    ids=[arm_id for arm_id, _target, _attr, _label, _operate in _wire_arm_cases()],
)
def test_the_tripwire_fires_on_every_named_arm(
    tmp_path: Path, arm_id: str, trip: str, operate: Any
) -> None:
    """One control per named arm — the guard is not decoration (R-2, Q-R2-2).

    Without a control per arm, deleting a bomb leaves the file green wherever
    nothing else constructs that object, and the guard is decoration. Each
    operation reaches for the REAL object its arm replaced (no shims), and the
    outer no-I/O layer stays retained beneath every bomb: a scratch replay that
    removes THIS ONE arm makes THIS item fail — the operation lands on the
    outer recording fake (``OuterNoIOLayerRefused``, never an
    ``AssertionError``), which refuses it at the entry point — while no dial,
    resolution, child launch or real transport can run. Neither
    ``_spawn_allowed`` nor ``_real_client_allowed`` is asked for here: no
    operation in these rows needs a real object.
    """

    _expect_trip()
    with pytest.raises(AssertionError, match=f"GUARD TRIPPED: {trip}"):
        operate(tmp_path)


async def test_the_desktop_boundary_marks_the_read_no_store(tmp_path, monkeypatch):
    """The header belongs to the APP's middleware, so this cell mounts it (R-6).

    The cells above mount the router alone, where ``cache-control`` is ``None``:
    the header the shipped app puts on every ``/v1/desktop/`` answer was
    therefore asserted by nothing in this file, and a middleware that stopped
    supplying it would ship green. This mounts the SAME function the app
    registers (``managed_desktop_boundary``, registered by the decorator exactly
    as ``BaseHTTPMiddleware(dispatch=...)``) on a minimal app carrying this
    router, drives one refused read through it, and keeps the negative control:
    a route outside the sensitive prefixes is left alone, so the pin cannot pass
    by marking everything.
    """

    from starlette.middleware.base import BaseHTTPMiddleware

    from local_operator.server.app import managed_desktop_boundary

    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    FakeClient.behavior = {}
    FakeClient.instances = []
    FakeClient.behavior["access"] = _access()
    monkeypatch.setattr(tb_client, "TeamBridgeClient", FakeClient)
    monkeypatch.setattr(
        tb_client,
        "get_status_discipline",
        lambda config_dir=None, base_url=None: FakeDiscipline(_status_check()),
    )
    app = FastAPI()
    app.add_middleware(BaseHTTPMiddleware, dispatch=managed_desktop_boundary)
    app.state.config_manager = ConfigManager(root)
    app.include_router(desktop_team_bridge.router)

    @app.get("/probe-outside-the-boundary")
    async def _probe() -> dict[str, bool]:
        return {"ok": True}

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost", headers=AUTH
    ) as client:
        refused = await client.get(f"{DETAIL}/bmsg_1", params=_query())
        outside = await client.get("/probe-outside-the-boundary")

    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "history_context_unavailable"
    assert refused.headers["cache-control"] == "no-store"
    assert outside.status_code == 200
    assert "cache-control" not in outside.headers, "the boundary marked an unrelated route"


async def test_a_text_epoch_is_a_typed_refusal_and_not_a_500(api) -> None:
    """SQLite stores TEXT in an INTEGER column, so the read must stay typed (R-3).

    The value is written by the fixture's own raw-write knob — the one thing the
    product's API cannot mint — and the answer is this family's ordinary metadata
    answer with ``content: null``. A predicate that let ``int()`` raise would
    surface here as an untyped 500, which the route's closed table cannot name.
    """

    client, root, _discipline = api
    FakeClient.behavior["access"] = _access()
    owner = _enroll(root)
    item = _wire_item()
    _plant_proof(root, owner, item, receipt_epoch_text="not-a-number")
    FakeClient.behavior["message"] = item

    response = await client.get(f"{DETAIL}/bmsg_1", params=_query())

    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["content"] is None
    assert result["body_included"] is False
    assert "not-a-number" not in response.text


# ---------------------------------------------------------------------------
# Conversations (docs/TEAM-BRIDGE-CONVERSATIONS.md)
# ---------------------------------------------------------------------------


async def test_conversation_list_forwards_tenant_and_paging(api):
    client, _root, _d = api
    FakeClient.behavior["conversations"] = {
        "conversations": [{"id": "bcv_1", "kind": "dm", "unread_count": 2}],
        "has_more": False,
    }
    response = await client.get(
        "/v1/desktop/team-bridge/conversations?tenant_id=tnt_1&limit=20&before=2026-10-18T00:00:00Z"
    )
    assert response.status_code == 200
    assert response.json()["result"]["conversations"][0]["id"] == "bcv_1"
    assert FakeClient.behavior["last_conversations_kwargs"] == {
        "tenant_id": "tnt_1",
        "limit": 20,
        "before": "2026-10-18T00:00:00Z",
        "cursor": None,
        "scope": None,
        "status": None,
    }


async def test_conversation_list_forwards_the_archived_status_and_refuses_unknown_ones(api):
    """The archived half is one closed selector; the server owns who sees what in it."""

    client, _root, _d = api
    FakeClient.behavior["conversations"] = {"conversations": [{"id": "bcv_1"}], "has_more": False}
    for status in ("archived", "open"):
        response = await client.get(
            f"/v1/desktop/team-bridge/conversations?tenant_id=tnt_1&status={status}"
        )
        assert response.status_code == 200, response.text
        assert FakeClient.behavior["last_conversations_kwargs"]["status"] == status
    # The account-wide page takes it too (the merged "Archived channels" list).
    response = await client.get(
        "/v1/desktop/team-bridge/conversations?scope=account&status=archived"
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_conversations_kwargs"]["status"] == "archived"
    calls_before = FakeClient.calls
    for bad in ("deleted", "ARCHIVED", ""):
        response = await client.get(f"/v1/desktop/team-bridge/conversations?status={bad}")
        assert response.status_code == 422, (bad, response.text)
    assert FakeClient.calls == calls_before


async def test_conversation_delete_forwards_the_receipt_and_answers_the_server(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_delete"] = {
        "id": "bcv_abc12345",
        "tenant_id": "tnt_1",
        "deleted": True,
        "messages_erased": 3,
    }
    response = await client.delete(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345"
        "?tenant_id=tnt_1&expected_account_id=acc_a"
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["messages_erased"] == 3
    assert FakeClient.behavior["last_deleted"] == ("bcv_abc12345", "tnt_1", "acc_a")


async def test_conversation_list_forwards_the_account_scope_and_cursor(api):
    """The merged page: one server-derived scope, one opaque position."""

    client, _root, _d = api
    FakeClient.behavior["conversations"] = {
        "conversations": [
            {"id": "bcv_1", "kind": "dm", "tenant_id": "tnt_1"},
            {"id": "bcv_2", "kind": "group", "tenant_id": "tnt_2"},
        ],
        "cursor": "bcur_next",
        "has_more": True,
    }
    response = await client.get(
        "/v1/desktop/team-bridge/conversations?scope=account&limit=20&cursor=bcur_abc"
    )
    assert response.status_code == 200, response.text
    # Each row still belongs to exactly ONE org: the account page groups by the
    # row's tenant_id and never merges conversations across orgs.
    assert [row["tenant_id"] for row in response.json()["result"]["conversations"]] == [
        "tnt_1",
        "tnt_2",
    ]
    assert FakeClient.behavior["last_conversations_kwargs"] == {
        "tenant_id": None,
        "limit": 20,
        "before": None,
        "cursor": "bcur_abc",
        "scope": "account",
        "status": None,
    }


async def test_conversation_list_refuses_a_tenant_or_a_before_beside_the_account_scope(api):
    """The aggregate's org set is the server's; a second position is a conflict."""

    client, _root, _d = api
    calls_before = FakeClient.calls
    responses = (
        await client.get("/v1/desktop/team-bridge/conversations?scope=account&tenant_id=tnt_1"),
        await client.get(
            "/v1/desktop/team-bridge/conversations?scope=account&before=2026-10-18T00:00:00Z"
        ),
        # ``after`` is not a name of this read at all; the closed table refuses
        # it on every page.
        await client.get("/v1/desktop/team-bridge/conversations?scope=account&after=x"),
    )
    for response in responses:
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "invalid_request"
    assert FakeClient.calls == calls_before, "a refused query reached the transport"


async def test_conversation_list_forwards_a_cursor_on_a_tenant_page(api):
    """Upstream returns ``next_cursor`` on tenant pages too; ties depend on it."""

    client, _root, _d = api
    response = await client.get(
        "/v1/desktop/team-bridge/conversations?tenant_id=tnt_1&cursor=bcur_abc"
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_conversations_kwargs"] == {
        "tenant_id": "tnt_1",
        "limit": None,
        "before": None,
        "cursor": "bcur_abc",
        "scope": None,
        "status": None,
    }


async def test_conversation_list_refuses_before_combined_with_cursor(api):
    """The compound position and the legacy timestamp bound are exclusive."""

    client, _root, _d = api
    calls_before = FakeClient.calls
    responses = (
        await client.get(
            "/v1/desktop/team-bridge/conversations"
            "?tenant_id=tnt_1&before=2026-10-18T00:00:00Z&cursor=bcur_abc"
        ),
        await client.get(
            "/v1/desktop/team-bridge/conversations"
            "?scope=account&before=2026-10-18T00:00:00Z&cursor=bcur_abc"
        ),
    )
    for response in responses:
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "invalid_request"
    assert FakeClient.calls == calls_before


async def test_conversation_reads_refuse_an_unknown_scope(api):
    client, _root, _d = api
    calls_before = FakeClient.calls
    responses = (
        await client.get("/v1/desktop/team-bridge/conversations?scope=tenant"),
        await client.get("/v1/desktop/team-bridge/unread?scope=organisation"),
    )
    for response in responses:
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "invalid_request"
    assert FakeClient.calls == calls_before


async def test_id_addressed_reads_refuse_a_scope(api):
    """The id already names one org; a dropped scope would answer the wrong one."""

    client, _root, _d = api
    responses = (
        await client.get("/v1/desktop/team-bridge/conversations/bcv_abc12345?scope=account"),
        await client.get(
            "/v1/desktop/team-bridge/conversations/bcv_abc12345"
            "/messages/bcmsg_abcdef12/body?scope=account"
        ),
    )
    for response in responses:
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "invalid_request"
    assert FakeClient.instances == []


async def test_conversation_create_forwards_the_strict_body(api):
    client, _root, _d = api
    FakeClient.behavior["create_conversation"] = {"id": "bcv_2", "kind": "dm"}
    response = await client.post(
        "/v1/desktop/team-bridge/conversations",
        json={
            "tenant_id": "tnt_1",
            "kind": "dm",
            "members": [{"account_id": "acct-b", "kind": "human", "display_label": "Bea"}],
        },
    )
    assert response.status_code == 200
    body = FakeClient.behavior["last_create_body"]
    assert body["kind"] == "dm"
    assert body["members"][0]["account_id"] == "acct-b"


async def test_conversation_create_refuses_an_unknown_field(api):
    client, _root, _d = api
    response = await client.post(
        "/v1/desktop/team-bridge/conversations",
        json={"kind": "dm", "members": [], "unexpected": True},
    )
    assert response.status_code == 422


async def test_conversation_send_requires_a_client_ref(api):
    client, _root, _d = api
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={"body": "hello"},
    )
    assert response.status_code == 422


async def test_conversation_send_forwards_the_text_and_key(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_send"] = {"id": "bcmsg_1", "seq": 1}
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={"tenant_id": "tnt_1", "client_ref": "ref-1", "body": "hello"},
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_send"] == {
        "conversation_id": "bcv_abc12345",
        "client_ref": "ref-1",
        "text": "hello",
        "tenant_id": "tnt_1",
        "agent_label": None,
    }


async def test_conversation_join_forwards_the_tenant(api):
    client, _root, _d = api
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/join",
        json={"tenant_id": "tnt_2"},
    )
    assert response.status_code == 200
    assert FakeClient.behavior["last_join"] == ("bcv_abc12345", "tnt_2")


async def test_conversation_join_without_a_body_defaults_to_the_single_org(api):
    client, _root, _d = api
    response = await client.post("/v1/desktop/team-bridge/conversations/bcv_abc12345/join")
    assert response.status_code == 200
    assert FakeClient.behavior["last_join"][1] is None


async def test_conversation_read_forwards_the_notify_policy(api):
    client, _root, _d = api
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/read",
        json={"notify": "mute"},
    )
    assert response.status_code == 200
    assert FakeClient.behavior["last_read"][3] == "mute"
    assert FakeClient.behavior["last_read"][2] is None


async def test_conversation_read_refuses_muted_and_notify_together(api):
    client, _root, _d = api
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/read",
        json={"muted": True, "notify": "mention"},
    )
    assert response.status_code == 422


async def test_conversation_read_requires_something_to_do(api):
    client, _root, _d = api
    response = await client.post("/v1/desktop/team-bridge/conversations/bcv_abc12345/read", json={})
    assert response.status_code == 422


async def test_unread_is_one_badge_read(api):
    client, _root, _d = api
    FakeClient.behavior["unread"] = {
        "total": 3,
        "conversations": [{"conversation_id": "bcv_1", "unread_count": 3, "muted": False}],
    }
    response = await client.get("/v1/desktop/team-bridge/unread?tenant_id=tnt_1")
    assert response.status_code == 200
    assert response.json()["result"]["total"] == 3
    assert FakeClient.behavior["last_unread_kwargs"] == {
        "tenant_id": "tnt_1",
        "scope": None,
    }


async def test_unread_forwards_the_account_scope(api):
    """One authorized read for the badge, with a per-org breakdown."""

    client, _root, _d = api
    FakeClient.behavior["unread"] = {
        "total": 7,
        "organizations": [
            {"tenant_id": "tnt_1", "tenant_name": "One", "unread": 5, "eligible": True},
            {"tenant_id": "tnt_2", "tenant_name": "Two", "unread": 2, "eligible": False},
        ],
    }
    response = await client.get("/v1/desktop/team-bridge/unread?scope=account")
    assert response.status_code == 200, response.text
    assert response.json()["result"]["total"] == 7
    assert FakeClient.behavior["last_unread_kwargs"] == {
        "tenant_id": None,
        "scope": "account",
    }


async def test_unread_refuses_a_tenant_beside_the_account_scope(api):
    client, _root, _d = api
    calls_before = FakeClient.calls
    response = await client.get("/v1/desktop/team-bridge/unread?scope=account&tenant_id=tnt_1")
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_request"
    assert FakeClient.calls == calls_before


async def test_every_desktop_write_refuses_a_scope(api):
    """A write names exactly one tenant; ``scope`` is refused before any I/O."""

    client, _root, _d = api
    base = "/v1/desktop/team-bridge/conversations/bcv_abc12345"
    writes = (
        (
            "put",
            "/v1/desktop/team-bridge/settings?scope=account",
            {"state": "active", "expected_account_id": "acc_a"},
        ),
        (
            "put",
            "/v1/desktop/team-bridge/allowlist?scope=account",
            {"entries": [], "expected_account_id": "acc_a"},
        ),
        ("post", "/v1/desktop/team-bridge/conversations?scope=account", {"kind": "dm"}),
        ("post", f"{base}/archive?scope=account", None),
        ("post", f"{base}/unarchive?scope=account", None),
        ("post", f"{base}/rename?scope=account", {"name": "Renamed"}),
        ("delete", f"{base}?scope=account", None),
        (
            "post",
            f"{base}/members?scope=account",
            [{"account_id": "acc_b", "display_label": "Bea"}],
        ),
        ("delete", f"{base}/members/acc_b?scope=account", None),
        (
            "post",
            f"{base}/members/acc_b/consent?scope=account",
            {"decision": "accept", "consent_version": "v1"},
        ),
        ("post", f"{base}/join?scope=account", None),
        ("post", f"{base}/leave?scope=account", None),
        (
            "post",
            f"{base}/messages?scope=account",
            {"client_ref": "ref-1", "body": "hello"},
        ),
        (
            "post",
            f"{base}/messages/bmsg_1/admit?scope=account",
            {"verdict": "allow", "body_hash": "hash-1"},
        ),
        ("post", f"{base}/read?scope=account", {"seq": 1}),
    )
    for method, path, payload in writes:
        response = await client.request(method, path, json=payload)
        assert response.status_code == 422, (path, response.text)
        assert response.json()["detail"]["code"] == "invalid_request", path
    # Construction is what a guard moved after ``_conversation_client`` would
    # reach; ``_answer`` never runs on a refused write, so ``calls`` cannot see it.
    assert FakeClient.instances == []


async def test_conversation_history_forwards_parsed_cursors(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_messages"] = {
        "messages": [{"id": "bcmsg_1", "seq": 1}],
        "has_more": False,
    }
    response = await client.get(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages"
        "?tenant_id=tnt_1&limit=20&before_seq=41"
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_history_kwargs"] == {
        "conversation_id": "bcv_abc12345",
        "tenant_id": "tnt_1",
        "limit": 20,
        "before_seq": 41,
        "after_seq": None,
        "endpoint_id": None,
    }


async def test_conversation_history_refuses_a_non_numeric_cursor(api):
    client, _root, _d = api
    response = await client.get(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages?before_seq=nope"
    )
    # A caller-controlled cursor is the family's invalid_request (422), never a
    # 500 from int().
    assert response.status_code == 422


async def test_conversation_routes_refuse_a_malformed_id_before_io(api):
    client, _root, _d = api
    cases = (
        ("get", "/v1/desktop/team-bridge/conversations/nope", None),
        ("get", "/v1/desktop/team-bridge/conversations/nope/messages", None),
        ("post", "/v1/desktop/team-bridge/conversations/nope/archive", None),
        ("post", "/v1/desktop/team-bridge/conversations/nope/unarchive", None),
        ("post", "/v1/desktop/team-bridge/conversations/nope/rename", {"name": "Renamed"}),
        ("delete", "/v1/desktop/team-bridge/conversations/nope", None),
        (
            "post",
            "/v1/desktop/team-bridge/conversations/nope/members",
            [{"account_id": "acc_b", "display_label": "Bea"}],
        ),
        ("post", "/v1/desktop/team-bridge/conversations/nope/join", {}),
        ("post", "/v1/desktop/team-bridge/conversations/nope/leave", {}),
        ("post", "/v1/desktop/team-bridge/conversations/nope/read", {"seq": 1}),
        (
            "post",
            "/v1/desktop/team-bridge/conversations/nope/messages/bcmsg_abc12345/admit",
            {"verdict": "allow", "body_hash": "x"},
        ),
    )
    calls_before = FakeClient.calls
    for method, path, payload in cases:
        response = (
            await client.get(path)
            if method == "get"
            else (
                await client.delete(path)
                if method == "delete"
                else await client.post(path, json=payload)
            )
        )
        assert response.status_code == 422, (path, response.text)
    # None of the guards admitted a transport call.
    assert FakeClient.calls == calls_before


def test_account_grammar_matches_the_reader():
    from local_operator.server.routes.desktop_team_bridge import (
        is_account_id as route_guard,
    )
    from local_operator.team_bridge.read_context import is_account_id as read_guard
    from local_operator.team_bridge.types import is_account_id

    assert route_guard is read_guard is is_account_id


async def test_member_and_message_ids_cannot_reshape_the_upstream_path(api):
    client, _root, _d = api
    # `..` collapses the DELETE path; `x?tenant_id=evil` injects a query. Both
    # must be refused by the local charset guard, never handed to httpx.
    response = await client.delete(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/members/%2E%2E"
    )
    assert response.status_code == 422, response.text
    response = await client.delete(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/members/x%3Ftenant_id%3Devil"
    )
    assert response.status_code == 422, response.text
    # The message id itself is a path segment: a value outside the minted
    # grammar must be refused before the transport builds anything.
    response = await client.get(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/nope/body"
    )
    assert response.status_code == 422, response.text
    # Consent names an account in the path; `..` must not reshape it.
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/members/%2E%2E/consent",
        json={"decision": "accept", "consent_version": "bridge_consent_v1"},
    )
    assert response.status_code == 422, response.text


async def test_conversation_reactions_forward_and_preserve_summary(api):
    from urllib.parse import quote

    client, _root, _d = api
    summary = {
        "message_id": "bcmsg_abcdef12",
        "reactions": [{"emoji": "👍", "count": 2, "reacted_by_me": True, "sample_labels": ["Bea"]}],
    }
    FakeClient.behavior["conversation_react"] = summary
    path = (
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_abcdef12/reactions/"
        + quote("👍", safe="")
    )
    receipt = {"tenant_id": "tnt_1", "expected_account_id": "acc_1"}
    response = await client.put(path, json=receipt)
    assert response.status_code == 200, response.text
    assert response.json()["result"] == summary
    assert FakeClient.behavior["last_react"] == (
        "bcv_abc12345",
        "bcmsg_abcdef12",
        "👍",
        {"active": True, "tenant_id": "tnt_1", "expected_account_id": "acc_1"},
    )
    response = await client.delete(path + "?tenant_id=tnt_1&expected_account_id=acc_1")
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_react"][3] == {
        "active": False,
        "tenant_id": "tnt_1",
        "expected_account_id": "acc_1",
    }


@pytest.mark.parametrize(
    "put_body,delete_query",
    [
        pytest.param({}, "", id="no-receipt"),
        pytest.param({"tenant_id": "tnt_1"}, "?tenant_id=tnt_1", id="tenant-only"),
        pytest.param(
            {"expected_account_id": "acc_1"}, "?expected_account_id=acc_1", id="owner-only"
        ),
        pytest.param(
            {"tenant_id": "tnt_1", "expected_account_id": "  "},
            "?tenant_id=tnt_1&expected_account_id=%20",
            id="blank-owner",
        ),
        pytest.param(
            {"tenant_id": "tnt_1", "expected_account_id": "acc/../x"},
            "?tenant_id=tnt_1&expected_account_id=acc%2F..%2Fx",
            id="owner-grammar",
        ),
        pytest.param(
            {"tenant_id": "tnt_1", "expected_account_id": "acc_1", "scope": "account"},
            "?tenant_id=tnt_1&expected_account_id=acc_1&expected_account_id=acc_2",
            id="extra-or-repeated",
        ),
    ],
)
async def test_conversation_reactions_require_the_owner_receipt(api, put_body, delete_query):
    """The reaction capability promises a REQUIRED receipt: no unguarded path."""
    from urllib.parse import quote

    client, _root, _d = api
    path = (
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_abcdef12/reactions/"
        + quote("👍", safe="")
    )
    assert (await client.put(path, json=put_body)).status_code == 422
    assert (await client.put(path)).status_code == 422
    assert (await client.delete(path + delete_query)).status_code == 422
    assert FakeClient.instances == []


@pytest.mark.parametrize(
    "given,canonical",
    [
        ("thumbsup", "👍"),
        (":white_check_mark:", "✅"),
        ("\u2764", "\u2764\ufe0f"),
        # The shared table with the hub: CLDR skin-tone names resolve here too.
        ("thumbs_up_medium_skin_tone", "👍🏽"),
        (":✅:", "✅"),
    ],
)
async def test_conversation_reactions_canonicalise_shortcodes(api, given, canonical):
    """A UI/relay shortcode reaches the hub as the same key an agent sends."""
    from urllib.parse import quote

    client, _root, _d = api
    FakeClient.behavior["conversation_react"] = {"message_id": "bcmsg_abcdef12", "reactions": []}
    path = "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_abcdef12/reactions/"
    receipt = {"tenant_id": "tnt_1", "expected_account_id": "acc_1"}
    response = await client.put(path + quote(given, safe=""), json=receipt)
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_react"][2] == canonical


async def test_conversation_reactions_refuse_an_unknown_shortcode_before_upstream(api):
    client, _root, _d = api
    path = "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_abcdef12/reactions/"
    receipt = {"tenant_id": "tnt_1", "expected_account_id": "acc_1"}
    response = await client.put(path + "not_an_emoji_name", json=receipt)
    assert response.status_code == 422
    # QA round 1 Q1: the refusal names the accepted forms (shared wording with
    # the agent tool), keeps the classifiable code, and never echoes the input.
    from local_operator.team_bridge.emoji_names import ACCEPTED_FORMS_HINT

    detail = response.json()["detail"]
    assert detail["code"] == "invalid_request"
    assert ACCEPTED_FORMS_HINT in detail["message"]
    assert "not_an_emoji_name" not in detail["message"]
    assert FakeClient.instances == []


async def test_conversation_reactions_refuse_agent_impersonation_and_oversized_input(api):
    from urllib.parse import quote

    client, _root, _d = api
    path = "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_abcdef12/reactions/"
    response = await client.put(path + quote("👍"), json={"actor_endpoint_id": "bep_other"})
    assert response.status_code == 422
    response = await client.put(path + quote("😀" * 33), json={})
    assert response.status_code == 422
    receipt = "?tenant_id=tnt_1&expected_account_id=acc_1"
    response = await client.delete(path + quote("👍") + receipt + "&actor_endpoint_id=bep_other")
    assert response.status_code == 422
    assert FakeClient.instances == []


# -- threads (agent-server feat/bridge-threads) --------------------------------


async def test_conversation_send_forwards_a_thread_root(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_send"] = {"id": "bcmsg_2", "seq": 2}
    # A threaded reply REQUIRES the captured-owner receipt (`team_bridge_threads`
    # covers the mutation half too — round-1 review R1), so the forwarding case
    # carries one; an ordinary send still omits it, as the case below pins.
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={
            "client_ref": "ref-2",
            "body": "on it",
            "thread_root_id": "bcmsg_root0001",
            "tenant_id": "org_other",
            "expected_account_id": "acc_a",
        },
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_send_thread_root_id"] == "bcmsg_root0001"


async def test_conversation_send_without_a_thread_root_forwards_none(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_send"] = {"id": "bcmsg_3", "seq": 3}
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={"client_ref": "ref-3", "body": "hello"},
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_send_thread_root_id"] is None


async def test_conversation_send_forwards_structured_mentions(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_send"] = {"id": "bcmsg_5", "seq": 5}
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={
            "client_ref": "ref-5",
            "body": "@Ada @Scout look",
            "mentions": [
                {"kind": "agent", "account_id": "acc_owner", "endpoint_id": "bep_scout"},
                {"kind": "human", "account_id": "acc_ada"},
            ],
        },
    )
    assert response.status_code == 200, response.text
    # A human row carries no endpoint_id key at all (not ``None``): the client
    # re-validates each row and the hub decodes a closed shape.
    assert FakeClient.behavior["last_send_mentions"] == [
        {"kind": "agent", "account_id": "acc_owner", "endpoint_id": "bep_scout"},
        {"kind": "human", "account_id": "acc_ada"},
    ]


@pytest.mark.parametrize("payload", [{}, {"mentions": []}])
async def test_conversation_send_without_mentions_forwards_none(api, payload):
    # ``None`` is what makes the client omit the key, keeping an undirected
    # send byte-identical to the pre-mention wire (pinned on the client side by
    # test_the_client_omits_mentions_entirely_when_there_are_none).
    client, _root, _d = api
    FakeClient.behavior["conversation_send"] = {"id": "bcmsg_6", "seq": 6}
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={"client_ref": "ref-6", "body": "hello", **payload},
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_send_mentions"] is None


@pytest.mark.parametrize(
    "mentions",
    [
        [{"kind": "robot", "account_id": "acc_ada"}],
        [{"kind": "channel"}],
        [{"kind": "human", "account_id": "acc_ada", "label": "Ada"}],
        [{"kind": "human", "account_id": ""}],
        [{"kind": "human", "account_id": " acc_ada"}],
        [{"kind": "agent", "account_id": "acc_o", "endpoint_id": ""}],
        [{"account_id": "acc_ada"}],
        [{"kind": "human", "account_id": "acc_ada"}, {"kind": "human", "account_id": "acc_ada"}],
        [{"kind": "human", "account_id": f"acc_{i}"} for i in range(51)],
    ],
    ids=[
        "bad-kind",
        "channel-not-offered",
        "extra-key",
        "blank-id",
        "padded-id",
        "blank-endpoint",
        "no-kind",
        "duplicate",
        "over-50",
    ],
)
async def test_conversation_send_refuses_a_malformed_mention_before_io(api, mentions):
    client, _root, _d = api
    calls_before = FakeClient.calls
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={"client_ref": "ref-7", "body": "x", "mentions": mentions},
    )
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls_before


async def test_send_mentions_capability_is_advertised():
    from local_operator.server.features import feature_flags

    assert feature_flags()["team_bridge_send_mentions"] == 1


async def test_conversation_send_refuses_a_malformed_thread_root_before_io(api):
    client, _root, _d = api
    calls_before = FakeClient.calls
    response = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={"client_ref": "ref-4", "body": "x", "thread_root_id": "../../status"},
    )
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls_before


async def test_conversation_replies_forwards_parsed_hints(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_replies"] = {
        "root": {"id": "bcmsg_root0001", "seq": 1, "reply_count": 2},
        "replies": [{"id": "bcmsg_rep00001", "seq": 2}],
        "has_more": False,
    }
    response = await client.get(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_root0001/replies"
        "?tenant_id=tnt_1&expected_account_id=acc_1&limit=20&after_seq=2"
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["root"]["reply_count"] == 2
    assert FakeClient.behavior["last_replies_kwargs"] == {
        "conversation_id": "bcv_abc12345",
        "message_id": "bcmsg_root0001",
        "tenant_id": "tnt_1",
        "expected_account_id": "acc_1",
        "limit": 20,
        "after_seq": 2,
        "endpoint_id": None,
    }


async def test_conversation_replies_refuses_bad_input_before_io(api):
    client, _root, _d = api
    calls_before = FakeClient.calls
    base = "/v1/desktop/team-bridge/conversations"
    root = f"{base}/bcv_abc12345/messages/bcmsg_root0001/replies"
    owner = "tenant_id=tnt_1&expected_account_id=acc_1"
    for path in (
        f"{base}/nope/messages/bcmsg_root0001/replies?{owner}",
        f"{base}/bcv_abc12345/messages/nope/replies?{owner}",
        f"{root}?{owner}&after_seq=x",
        f"{root}?{owner}&after_seq=-1",
        f"{root}?{owner}&before_seq=0",
        # The threads capability promises a REQUIRED receipt: each of these
        # would otherwise be an unguarded thread read.
        root,
        f"{root}?tenant_id=tnt_1",
        f"{root}?expected_account_id=acc_1",
        f"{root}?tenant_id=tnt_1&expected_account_id=%20",
        f"{root}?tenant_id=%20&expected_account_id=acc_1",
        f"{root}?tenant_id=tnt_1&expected_account_id=acc%2F..%2Fx",
        f"{root}?{owner}&expected_account_id=acc_2",
        f"{root}?{owner}&scope=account",
    ):
        response = await client.get(path)
        assert response.status_code == 422, (path, response.text)
    assert FakeClient.calls == calls_before


# -- the chief-of-staff identity: pass-throughs a future whitelist must not drop
#
# The directory's per-member ``agent`` block and the conversations' ``builtin``
# flag are ADDITIVE agent-server fields (§6.6) the desktop renders "Aida (Ben)"
# and the built-in #humans/#agents channels from. These routes pass the payload
# through untouched today; each cell below pins one field so a later
# projection/whitelist that drops it fails here rather than silently in the UI.


async def test_directory_passes_the_member_agent_block_through(api):
    client, _root, _discipline = api
    payload = _directory_payload()
    payload["members"][0]["agent"] = {"endpoint_id": "bep_2", "name": "Aida", "state": "active"}
    payload["members"][1]["agent"] = None
    FakeClient.behavior["directory"] = payload

    response = await client.get(f"{DIRECTORY}?tenant_id=tnt_1")

    assert response.status_code == 200
    members = response.json()["result"]["members"]
    assert members[0]["agent"] == {"endpoint_id": "bep_2", "name": "Aida", "state": "active"}
    assert members[1]["agent"] is None


async def test_conversation_list_and_get_pass_the_builtin_flag_through(api):
    client, _root, _discipline = api
    FakeClient.behavior["conversations"] = {
        "conversations": [
            {"id": "bcv_h", "kind": "channel", "name": "humans", "builtin": "humans"},
            {"id": "bcv_d", "kind": "dm"},
        ]
    }
    FakeClient.behavior["conversation"] = {
        "id": "bcv_abc12345",
        "kind": "channel",
        "name": "agents",
        "builtin": "agents",
    }

    listed = await client.get("/v1/desktop/team-bridge/conversations?tenant_id=tnt_1")
    one = await client.get("/v1/desktop/team-bridge/conversations/bcv_abc12345?tenant_id=tnt_1")

    assert listed.status_code == 200 and one.status_code == 200
    rows = listed.json()["result"]["conversations"]
    assert rows[0]["builtin"] == "humans"
    # Absent stays absent: the route invents no field for an ordinary row.
    assert "builtin" not in rows[1]
    assert one.json()["result"]["builtin"] == "agents"


async def test_conversation_create_forwards_an_agent_dm_member(api):
    """Clicking a chief of staff opens a dm with that person's AGENT endpoint."""

    client, _root, _d = api
    FakeClient.behavior["create_conversation"] = {"id": "bcv_3", "kind": "dm"}
    response = await client.post(
        "/v1/desktop/team-bridge/conversations",
        json={
            "tenant_id": "tnt_1",
            "kind": "dm",
            "members": [
                {
                    "account_id": "acct-b",
                    "kind": "agent",
                    "endpoint_id": "bep_2",
                    "display_label": "Aida (Ben)",
                }
            ],
        },
    )

    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_create_body"]["members"] == [
        {
            "account_id": "acct-b",
            "kind": "agent",
            "endpoint_id": "bep_2",
            "display_label": "Aida (Ben)",
        }
    ]


async def test_an_active_settings_write_carries_the_cos_name(api):
    """The route resolves the name from runtime state; the body never supplies it."""

    from local_operator import settings_io
    from local_operator.aida import state as aida_state

    client, root, _discipline = api
    aida_state.write_state(root, {"session_id": "sess_aida"})
    settings_io.write_setting(
        ConfigManager(root), settings_io.BY_KEY["team_bridge.session"], "sess_aida"
    )
    FakeClient.behavior["put_settings"] = {"endpoint": None}

    active = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "active", "consent_version": "v1", "expected_account_id": "acc_7"},
    )
    assert active.status_code == 200, active.text
    assert FakeClient.behavior["last_put_kwargs"]["agent_name"] == "Aida"

    paused = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused", "expected_account_id": "acc_7"},
    )
    assert paused.status_code == 200
    # §5.2 rule 2: a pause is sent alone.
    assert FakeClient.behavior["last_put_kwargs"]["agent_name"] is None

    # The desktop body cannot smuggle a name in (strict body).
    smuggled = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "active", "agent_name": "Mallory", "expected_account_id": "acc_7"},
    )
    assert smuggled.status_code == 422


async def test_an_active_settings_write_without_a_cos_sends_no_name(api):
    client, _root, _discipline = api
    FakeClient.behavior["put_settings"] = {"endpoint": None}

    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "active", "consent_version": "v1", "expected_account_id": "acc_7"},
    )

    assert response.status_code == 200
    assert FakeClient.behavior["last_put_kwargs"]["agent_name"] is None


# -- owner agent consent: withdraw + owned invitations (agent-server #227) ------

CONSENT = "/v1/desktop/team-bridge/conversations/bcv_abc12345/members/acc_1/consent"
INVITATIONS = "/v1/desktop/team-bridge/agents/owned/invitations"
#: What the ROUTE sets. The `api` fixture mounts the router alone, so these cells
#: see it verbatim; the running core's `managed_desktop_boundary` rewrites every
#: `/v1/desktop/` answer to plain `no-store` (pre-existing, app-wide), and that
#: SERVED value is pinned separately by
#: `test_an_old_hub_through_the_mounted_boundary_is_409_outdated_hub_on_both_arms`.
ROUTE_SET_CACHE_CONTROL = desktop_team_bridge.OWNER_INVITATIONS_CACHE_CONTROL


async def test_withdraw_needs_no_consent_version_and_forwards_the_endpoint_pin(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_consent"] = {"member": {"state": "left"}}
    response = await client.post(
        CONSENT, json={"decision": "withdraw", "endpoint_id": "bep_1", "tenant_id": "tnt_1"}
    )
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_consent"] == ("bcv_abc12345", "acc_1", "withdraw", None)
    assert FakeClient.behavior["last_consent_endpoint"] == "bep_1"


@pytest.mark.parametrize(
    "body",
    [
        # Leaving is not consenting: a version on withdraw is refused, not dropped.
        {"decision": "withdraw", "consent_version": "bridge_agent_participation_v1"},
        # The two answers to an invitation still need the served version.
        {"decision": "accept"},
        {"decision": "decline"},
        {"decision": "remove"},
        {"decision": "withdraw", "endpoint_id": ""},
    ],
)
async def test_consent_version_is_validated_per_decision_before_any_io(api, body):
    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.post(CONSENT, json=body)
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls, "a refused decision reached the transport"


@pytest.mark.parametrize(
    ("status", "code", "details"),
    [
        (409, "invalid_transition", {"rule": "not_invited"}),
        (409, "invalid_transition", {"rule": "not_active"}),
        (400, "invalid_request", {"field": "endpoint_id", "rule": "ambiguous"}),
        (409, "outdated_hub", {"hub_status": 400, "hub_code": "invalid_request"}),
    ],
)
async def test_consent_refusals_pass_through_untouched(api, status, code, details):
    client, _root, _d = api
    FakeClient.behavior["conversation_consent"] = BridgeRefusal(
        code, "refused", http_status=status, details=details
    )
    response = await client.post(CONSENT, json={"decision": "withdraw"})
    assert response.status_code == status
    assert response.json()["detail"] == {"code": code, "message": "refused", "details": details}


def _invitation(**over: Any) -> dict[str, Any]:
    """One served invitation row, in the hub's own field names."""

    row = {
        "conversation_id": "bcv_abc12345",
        "tenant_id": "tnt_1",
        "kind": "channel",
        "name": "opaque name",
        "visibility": "private",
        "status": "open",
        "created_by": "acc_human",
        "created_by_label": "Ana",
        "endpoint_id": "bep_1",
        "agent_label": "Aida",
        "invited_at": "2026-10-01T10:00:00Z",
        "last_message_at": "2026-10-02T11:00:00Z",
    }
    row.update(over)
    return row


async def test_owned_invitations_pass_through_with_no_store_and_the_opaque_cursor(api):
    client, _root, _d = api
    page = {
        "invitations": [_invitation()],
        "next_cursor": "opaque+/=",
        "has_more": True,
    }
    FakeClient.behavior["owned_agent_invitations"] = page
    response = await client.get(
        INVITATIONS,
        params={
            "expected_account_id": "acc_1",
            "tenant_id": "tnt_1",
            "limit": "20",
            "cursor": "opaque+/=",
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == ROUTE_SET_CACHE_CONTROL
    assert response.json()["result"] == page
    assert FakeClient.behavior["last_invitations"] == {
        "expected_account_id": "acc_1",
        "tenant_id": "tnt_1",
        "limit": 20,
        "cursor": "opaque+/=",
    }


@pytest.mark.parametrize(
    "page",
    [
        # The hub's "metadata only" guarantee is the hub's, so a page carrying a
        # field this build cannot classify (a body, a preview, a member list) is
        # refused rather than forwarded to the renderer (review R1-1).
        {"invitations": [_invitation(body={"text": "secret"})], "has_more": False},
        {"invitations": [_invitation()], "has_more": False, "counts": {}},
        {
            "invitations": [{k: v for k, v in _invitation().items() if k != "endpoint_id"}],
            "has_more": False,
        },
        {"invitations": [_invitation(invited_at=0)], "has_more": False},
        {"invitations": [], "has_more": "no"},
        {"invitations": {}, "has_more": False},
        {"invitations": [], "has_more": False, "next_cursor": "x" * 513},
        [],
    ],
)
async def test_a_page_this_build_cannot_read_is_malformed_page(api, page):
    client, _root, _d = api
    FakeClient.behavior["owned_agent_invitations"] = page
    response = await client.get(INVITATIONS, params={"expected_account_id": "acc_1"})
    assert response.status_code == 502, response.text
    assert response.json()["detail"]["code"] == "malformed_page"
    assert response.headers["cache-control"] == ROUTE_SET_CACHE_CONTROL


@pytest.mark.parametrize("tenant", ["../tnt_1", "tnt_1!", "TNT_1", "x" * 200])
async def test_a_malformed_tenant_is_refused_on_this_family_s_own_grammar(api, tenant):
    """A tenant outside the accepted grammar never becomes a hub round trip (R1-2)."""

    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.get(
        INVITATIONS, params={"expected_account_id": "acc_1", "tenant_id": tenant}
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "invalid_request"
    assert FakeClient.calls == calls, "a refused tenant reached the transport"


async def test_a_tenant_this_machine_did_not_enroll_with_is_invalid_tenant(api):
    """The inbox's cross-check, over the READ-ONLY owner accessor (review R1-2)."""

    from local_operator.team_bridge.store import OwnerReceipt, OwnerSnapshot, Store

    client, root, _d = api
    Store(root).commit_enrollment(
        OwnerSnapshot(
            credential_id=1,
            account_id="acc_1",
            tenant_id="tnt_enrolled",
            endpoint_id="bep_1",
            canonical_base_url="https://api.radienthq.com/v1",
            enrollment_generation=1,
        ),
        OwnerReceipt("bridge_consent_v1", "ref-1"),
    )
    calls = FakeClient.calls
    foreign = await client.get(
        INVITATIONS, params={"expected_account_id": "acc_1", "tenant_id": "tnt_other"}
    )
    assert foreign.status_code == 422, foreign.text
    assert foreign.json()["detail"]["code"] == "invalid_tenant"
    assert FakeClient.calls == calls

    # The enrolled org itself passes the cross-check.
    FakeClient.behavior["owned_agent_invitations"] = {"invitations": [], "has_more": False}
    ok = await client.get(
        INVITATIONS, params={"expected_account_id": "acc_1", "tenant_id": "tnt_enrolled"}
    )
    assert ok.status_code == 200, ok.text


async def test_an_enrolled_machine_requires_the_tenant_rather_than_letting_the_hub_pick(api):
    """Omitted, the hub would answer for the account's FIRST membership (R2-2).

    That need not be the enrolled org, so the route refuses before any I/O
    instead of defaulting: a default could name an org the signed-in account
    is not a member of. Naming the enrolled org still answers.
    """

    client, root, _d = api
    _enroll(root)
    calls = FakeClient.calls
    omitted = await client.get(INVITATIONS, params={"expected_account_id": "acc_1"})
    assert omitted.status_code == 422, omitted.text
    assert omitted.json()["detail"]["code"] == "invalid_request"
    assert omitted.headers["cache-control"] == ROUTE_SET_CACHE_CONTROL
    assert FakeClient.calls == calls, "an omitted tenant reached the transport"

    FakeClient.behavior["owned_agent_invitations"] = {"invitations": [], "has_more": False}
    named = await client.get(
        INVITATIONS, params={"expected_account_id": "acc_1", "tenant_id": _owner().tenant_id}
    )
    assert named.status_code == 200, named.text
    assert FakeClient.behavior["last_invitations"]["tenant_id"] == _owner().tenant_id


async def test_an_unenrolled_machine_is_not_refused_by_the_cross_check(api):
    """No committed owner: nothing to compare against, so the hub answers.

    Requiring an enrollment would make the invitation list unreadable exactly for
    an owner who has not committed yet -- the person the list exists for.
    """

    client, _root, _d = api
    FakeClient.behavior["owned_agent_invitations"] = {"invitations": [], "has_more": False}
    response = await client.get(
        INVITATIONS, params={"expected_account_id": "acc_1", "tenant_id": "tnt_1"}
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("limit", "code"),
    [
        ("0", "bad_limit"),
        ("101", "bad_limit"),
        ("07", "bad_limit"),
        ("+20", "bad_limit"),
        ("1_0", "bad_limit"),
        ("ten", "bad_limit"),
        # Unicode digits pass `str.isdigit()`: "²" then crashed `int()` into a
        # 500 and "٣" was forwarded as 3 (R2-1). ASCII only.
        ("²", "bad_limit"),
        ("٣", "bad_limit"),
        ("١٢", "bad_limit"),
        # An empty value is refused by the query-wide guard before the limit arm.
        ("", "invalid_request"),
    ],
)
async def test_limit_is_canonical_digits_inside_the_inbox_window(api, limit, code):
    """The value validated is the value sent, and the window is the inbox's (R1-4)."""

    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.get(
        INVITATIONS, params={"expected_account_id": "acc_1", "limit": limit}
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == code
    assert FakeClient.calls == calls


@pytest.mark.parametrize(
    "query",
    [
        "",  # the captured-owner receipt is required
        "?tenant_id=tnt_1",
        "?expected_account_id=acc_1&endpoint_id=bep_1",  # no endpoint parameter
        "?expected_account_id=acc_1&scope=account",
        "?expected_account_id=acc_1&expected_account_id=acc_2",
        "?expected_account_id=../x",
    ],
)
async def test_owned_invitations_refuse_an_open_query_before_any_io(api, query):
    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.get(f"{INVITATIONS}{query}")
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "invalid_request"
    assert response.headers["cache-control"] == ROUTE_SET_CACHE_CONTROL
    assert FakeClient.calls == calls, "a refused query reached the transport"


async def test_owned_invitations_refusals_carry_no_store_and_outdated_hub_passes(api):
    client, _root, _d = api
    FakeClient.behavior["owned_agent_invitations"] = BridgeRefusal(
        "outdated_hub", "update", http_status=409, details={"hub_status": 404}
    )
    response = await client.get(INVITATIONS, params={"expected_account_id": "acc_1"})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "outdated_hub"
    assert response.headers["cache-control"] == ROUTE_SET_CACHE_CONTROL


def test_owner_invitations_capability_is_advertised():
    from local_operator.server.features import static_feature_flags

    assert static_feature_flags()["team_bridge_owner_invitations"] == 1


class _CredentialStore:
    """The credential seam the REAL client resolves through (test_client's shape)."""

    class Row:
        def __init__(self) -> None:
            self.id = 1
            self.data = {"access": "token-1", "account_id": "acc_1"}
            self.provider = "radient"
            self.credential_type = "oauth"

    def __init__(self) -> None:
        self.rows = [self.Row()]

    def list_credentials(self, provider=None, include_disabled=False):
        return [r for r in self.rows if provider is None or r.provider == provider]

    def get_credential(self, credential_id: int):
        return next((r for r in self.rows if r.id == credential_id), None)

    async def ensure_oauth_fresh_or_raise(self, credential_id: int, *, force: bool = False):
        row = self.get_credential(credential_id)
        return dict(row.data) if row is not None else None


async def test_the_composed_seam_an_old_hub_becomes_an_update_prompt_not_a_retry(
    api, monkeypatch: pytest.MonkeyPatch
):
    """Fake hub bytes -> the REAL client's reclassification -> the route's answer.

    Each half was pinned separately (review R1-6); this drives the seam a renderer
    actually consumes: an uncoded 404 on the invitations path must arrive as a 409
    `outdated_hub` carrying no-store, not as a 404 the UI would render as "gone".
    """

    import httpx as httpx_mod

    client, _root, _d = api
    seen: list[httpx_mod.Request] = []

    def handler(request: httpx_mod.Request) -> httpx_mod.Response:
        seen.append(request)
        return httpx_mod.Response(404, json={"message": "Not Found"})

    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)

    # The cell DECLARES its real client: a scripted fake cannot prove the
    # reclassification the client performs. The tripwire bomb sits on the CLASS
    # (the fixture arms it before the fake replaces the module attribute), so the
    # allowance is aimed at the class, restored in `finally`. MockTransport is the
    # only transport, so no socket is opened and the httpx/subprocess arms stay
    # armed throughout.
    saved_init = _REAL_TEAM_BRIDGE_CLIENT.__init__
    _REAL_TEAM_BRIDGE_CLIENT.__init__ = _REAL_CLIENT_INIT
    try:
        wire = _REAL_TEAM_BRIDGE_CLIENT(
            None,
            base_url="https://hub.example/v1",
            store=_CredentialStore(),
            transport=httpx_mod.MockTransport(handler),
        )
    finally:
        _REAL_TEAM_BRIDGE_CLIENT.__init__ = saved_init
    monkeypatch.setattr(desktop_team_bridge, "_conversation_client", lambda cm: wire)

    response = await client.get(INVITATIONS, params={"expected_account_id": "acc_1"})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "outdated_hub"
    assert detail["details"] == {"hub_status": 404, "hub_code": "bridge_error"}
    assert response.headers["cache-control"] == ROUTE_SET_CACHE_CONTROL
    assert [r.url.path for r in seen] == ["/v1/messaging/agents/owned/invitations"]


async def test_an_old_hub_through_the_mounted_boundary_is_409_outdated_hub_on_both_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """QA r1 item 1: the old-hub answer as the RUNNING core serves it.

    QA's daemon runs against the old hub answered `conversation_not_found` and
    an invitation row. A pre-#227 hub can produce neither: its `consent()`
    refuses `withdraw` on the decision check BEFORE any conversation lookup, and
    it serves no invitations route. Those answers came from a #227 hub, so the
    daemon was still addressing one (a rig artefact). Reproduced end to end
    (the core's real app + a loopback hub answering the pre-#227 bytes), both
    arms answer this 409 on every repeat and every call reaches the hub, so the
    core neither caches nor re-routes. This cell pins that seam with
    the app-wide `managed_desktop_boundary` middleware mounted, which the `api`
    fixture omits: the hub bytes are agent-server `c082e1b0^1`'s -- the coded
    `decision`/`unknown_value` refusal of `withdraw`, and echo's uncoded router
    404 for the invitations path.

    It also pins the SERVED Cache-Control (QA r1 Q1): the middleware rewrites
    every `/v1/desktop/` answer to `no-store`, so the route's own
    `private, no-store` is what a router-only app sees, never what ships.
    """

    import httpx as httpx_mod

    from local_operator.server.app import managed_desktop_boundary

    seen: list[str] = []

    def handler(request: httpx_mod.Request) -> httpx_mod.Response:
        seen.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/consent"):
            return httpx_mod.Response(
                400,
                json={
                    "error": "invalid request",
                    "code": "invalid_request",
                    "details": {"field": "decision", "rule": "unknown_value"},
                },
            )
        return httpx_mod.Response(404, json={"message": "Not Found"})

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)
    # The real client over MockTransport, built under the same tripwire allowance
    # as the composed-seam cell above: no socket is opened.
    saved_init = _REAL_TEAM_BRIDGE_CLIENT.__init__
    _REAL_TEAM_BRIDGE_CLIENT.__init__ = _REAL_CLIENT_INIT
    try:
        wire = _REAL_TEAM_BRIDGE_CLIENT(
            None,
            base_url="https://hub.example/v1",
            store=_CredentialStore(),
            transport=httpx_mod.MockTransport(handler),
        )
    finally:
        _REAL_TEAM_BRIDGE_CLIENT.__init__ = saved_init
    monkeypatch.setattr(desktop_team_bridge, "_conversation_client", lambda cm: wire)

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path / ".local-operator")
    app.include_router(desktop_team_bridge.router)
    app.middleware("http")(managed_desktop_boundary)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost", headers=AUTH
    ) as client:
        for _ in range(2):  # a repeat must be the same answer, not a cached one
            withdraw = await client.post(
                CONSENT,
                json={
                    "decision": "withdraw",
                    "expected_account_id": "acc_1",
                    "tenant_id": "tnt_1",
                },
            )
            assert withdraw.status_code == 409, withdraw.text
            assert withdraw.json()["detail"]["code"] == "outdated_hub"
            assert withdraw.json()["detail"]["details"] == {
                "hub_status": 400,
                "hub_code": "invalid_request",
            }

            page = await client.get(INVITATIONS, params={"expected_account_id": "acc_1"})
            assert page.status_code == 409, page.text
            assert page.json()["detail"]["code"] == "outdated_hub"
            assert page.json()["detail"]["details"] == {
                "hub_status": 404,
                "hub_code": "bridge_error",
            }
            for answer in (withdraw, page):
                assert answer.headers["cache-control"] == "no-store"
    assert (
        seen
        == [
            "POST /v1/messaging/conversations/bcv_abc12345/members/acc_1/consent",
            "GET /v1/messaging/agents/owned/invitations",
        ]
        * 2
    )


#: Delivery-state contract v1: one entry per agent recipient, exactly the shape
#: the hub serves to a HUMAN reader. The proxy forwards it untouched — it never
#: adds, drops or re-derives a class (the hub alone decides what a viewer may
#: see, so a proxy-side projection would be a second, divergent policy).
_DELIVERY_STATES = [
    {
        "endpoint_id": "bep_a",
        "recipient_label": "Scout",
        "recipient_owner_label": "Ada",
        "state": "refused",
        "refusal_class": "manipulation",
    },
    {
        "endpoint_id": "bep_b",
        "recipient_label": "Atlas",
        "recipient_owner_label": "Bo",
        "state": "held",
    },
    {
        "endpoint_id": "bep_c",
        "recipient_label": "Iris",
        "recipient_owner_label": "Cy",
        "state": "delivered",
    },
]


async def test_delivery_states_pass_through_history_replies_and_send_unchanged(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_messages"] = {
        "messages": [{"id": "bcmsg_1", "seq": 1, "delivery_states": _DELIVERY_STATES}],
        "has_more": False,
    }
    FakeClient.behavior["conversation_replies"] = {
        "root": {"id": "bcmsg_root0001", "seq": 1, "delivery_states": _DELIVERY_STATES},
        "replies": [{"id": "bcmsg_rep00001", "seq": 2, "delivery_states": _DELIVERY_STATES}],
        "has_more": False,
    }
    FakeClient.behavior["conversation_send"] = {
        "id": "bcmsg_1",
        "seq": 1,
        "delivery_states": _DELIVERY_STATES,
    }
    history = await client.get(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages?tenant_id=tnt_1"
    )
    replies = await client.get(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_root0001/replies"
        "?tenant_id=tnt_1&expected_account_id=acc_1"
    )
    sent = await client.post(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages",
        json={"tenant_id": "tnt_1", "client_ref": "ref-1", "body": "hello"},
    )
    for response in (history, replies, sent):
        assert response.status_code == 200, response.text
    assert history.json()["result"]["messages"][0]["delivery_states"] == _DELIVERY_STATES
    assert replies.json()["result"]["root"]["delivery_states"] == _DELIVERY_STATES
    assert replies.json()["result"]["replies"][0]["delivery_states"] == _DELIVERY_STATES
    assert sent.json()["result"]["delivery_states"] == _DELIVERY_STATES


async def test_an_absent_delivery_states_field_stays_absent(api):
    # A third member / an older hub: the field is absent, and the proxy must not
    # invent an empty list (the UI reads absent as "no data", [] differently).
    client, _root, _d = api
    FakeClient.behavior["conversation_messages"] = {
        "messages": [{"id": "bcmsg_1", "seq": 1}],
        "has_more": False,
    }
    response = await client.get(
        "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages?tenant_id=tnt_1"
    )
    assert response.status_code == 200, response.text
    assert "delivery_states" not in response.json()["result"]["messages"][0]


# --- agent-notify: the owner's per-conversation wake level for THEIR agent ---
#
# Wake contract (2026-10-30): agents now default to waking on every message,
# so the owner needs "Every message / Only @-mentions / Never" per
# conversation. The endpoint is ALWAYS the local enrolled one, never a body
# field, and the receipt is checked against the owner before any network.

AGENT_NOTIFY = "/v1/desktop/team-bridge/conversations/bcv_abcdefgh/agent-notify"


@pytest.mark.parametrize("notify", ["all", "mention", "mute"])
async def test_agent_notify_writes_the_local_agents_endpoint(api, notify):
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["conversation_agent_notify"] = {
        "id": "bcv_abcdefgh",
        "members": [{"endpoint_id": "ep_1", "kind": "agent", "notify": notify}],
    }
    response = await client.put(
        AGENT_NOTIFY,
        json={"notify": notify, "tenant_id": "tnt_1", "expected_account_id": "acc_1"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["members"][0]["notify"] == notify
    assert FakeClient.behavior["last_agent_notify"] == {
        "conversation_id": "bcv_abcdefgh",
        "endpoint_id": "ep_1",
        "notify": notify,
        "tenant_id": "tnt_1",
        "expected_account_id": "acc_1",
    }


@pytest.mark.parametrize(
    ("enroll", "body", "status", "code"),
    [
        # No enrolled agent on this machine: nothing to configure.
        (
            False,
            {"notify": "all", "tenant_id": "tnt_1", "expected_account_id": "acc_1"},
            409,
            "not_enrolled",
        ),
        # A receipt captured for another account.
        (
            True,
            {"notify": "all", "tenant_id": "tnt_1", "expected_account_id": "acc_2"},
            409,
            "owner_mismatch",
        ),
        # A tenant this machine did not enroll in.
        (
            True,
            {"notify": "all", "tenant_id": "tnt_9", "expected_account_id": "acc_1"},
            422,
            "invalid_tenant",
        ),
    ],
)
async def test_agent_notify_refuses_before_any_network(api, enroll, body, status, code):
    client, root, _discipline = api
    if enroll:
        _enroll(root)
    response = await client.put(AGENT_NOTIFY, json=body)
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code
    assert "last_agent_notify" not in FakeClient.behavior


@pytest.mark.parametrize(
    "body",
    [
        {"notify": "loud", "tenant_id": "tnt_1", "expected_account_id": "acc_1"},
        {"notify": "all", "tenant_id": "tnt_1"},  # receipt is required
        {"notify": "all", "expected_account_id": "acc_1"},  # tenant is required
        # The endpoint is never the caller's to name.
        {
            "notify": "all",
            "tenant_id": "tnt_1",
            "expected_account_id": "acc_1",
            "endpoint_id": "ep_x",
        },
    ],
)
async def test_agent_notify_rejects_a_malformed_body(api, body):
    client, root, _discipline = api
    _enroll(root)
    response = await client.put(AGENT_NOTIFY, json=body)
    assert response.status_code == 422, response.text
    assert "last_agent_notify" not in FakeClient.behavior


async def test_agent_notify_passes_a_hub_refusal_through(api):
    client, root, _discipline = api
    _enroll(root)
    FakeClient.behavior["conversation_agent_notify"] = BridgeRefusal(
        "not_found", "no such agent member", http_status=404
    )
    response = await client.put(
        AGENT_NOTIFY,
        json={"notify": "mention", "tenant_id": "tnt_1", "expected_account_id": "acc_1"},
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "not_found"


async def test_agent_notify_is_advertised_with_its_required_receipt():
    """The UI shows the wake-level control only when this flag is served; the
    flag means "the route exists AND refuses an unguarded call", so it is
    asserted beside the DTO's required receipt fields."""

    from local_operator.server.features import static_feature_flags

    assert static_feature_flags()["team_bridge_agent_notify"] == 1
    fields = desktop_team_bridge.ConversationAgentNotifyIn.model_fields
    assert fields["expected_account_id"].is_required()
    assert fields["tenant_id"].is_required()
    assert "endpoint_id" not in fields
    # ``router.routes`` is typed as ``BaseRoute``, which has no ``path``; only
    # APIRoute does (the same narrowing ``test_desktop_controls`` uses). The
    # comprehension is filtered rather than ``# type: ignore``-d so CI's
    # type-check stays honest about it (QA round 1, Q1).
    paths = {
        route.path for route in desktop_team_bridge.router.routes if isinstance(route, APIRoute)
    }
    assert "/v1/desktop/team-bridge/conversations/{conversation_id}/agent-notify" in paths


async def test_conversation_replies_backward_window_and_conflicts(api):
    client, _root, _d = api
    base = "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_root0001/replies"
    owner = "tenant_id=tnt_1&expected_account_id=acc_1"
    FakeClient.behavior["conversation_replies"] = {
        "root": {"id": "bcmsg_root0001"},
        "replies": [],
        "has_more": False,
        "order": "desc",
    }
    response = await client.get(f"{base}?{owner}&order=desc&before_seq=81&limit=50")
    assert response.status_code == 200, response.text
    assert response.json()["result"]["order"] == "desc"
    assert FakeClient.behavior["last_replies_kwargs"]["before_seq"] == 81
    assert FakeClient.behavior["last_replies_kwargs"]["after_seq"] is None
    for suffix in (
        "order=DESC",
        "before_seq=0",
        "before_seq=4&after_seq=0",
        "before_seq=4&order=asc",
        "after_seq=0&order=desc",
        "limit=101",
    ):
        before = FakeClient.calls
        response = await client.get(f"{base}?{owner}&{suffix}")
        assert response.status_code == 422, (suffix, response.text)
        assert FakeClient.calls == before


# -- the Screening model choice: LOCAL, per machine ---------------------------
#
# The screener runs on the RECEIVING machine, so which model screens first is a
# local choice: it rides this plane's answers and is never forwarded to the hub
# (the hub only shape-checks the id it is told about elsewhere). These tests pin
# the contract the UI lane draws its dropdown from — the vetted list plus the
# value actually in force — and the rule that an unusable write is IGNORED
# rather than turned into a validation cliff.


def _write_local_choice(root: Path, value: str) -> None:
    """Put ``team_bridge.screening.model`` in this machine's config document.

    Written as YAML on purpose: the route must obey the SAME document a hand edit
    produces, not a state only a test could arrange. ``values:`` is the root the
    reader consults.
    """

    (root / "config.yml").write_text(
        "values:\n  team_bridge:\n    screening:\n      model: " + json.dumps(value) + "\n",
        encoding="utf-8",
    )


async def test_status_serves_the_stored_screening_choice(api):
    client, root, _discipline = api
    _write_local_choice(root, "anthropic/claude-opus-5-5")
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["screening"]["preferred"] == "anthropic/claude-opus-5-5"
    # The offer is the evaluated table whatever is stored: an off-table value can
    # never widen the set a renderer may send back.
    assert "anthropic/claude-opus-5-5" in [
        entry["value"] for entry in result["screening"]["models"]
    ]


async def test_status_ignores_an_off_table_stored_choice(api):
    """A hand-edited value the chain would ignore reads as NO CHOICE here too.

    Otherwise the page would show a model selected while screening silently used
    the table's own order — the exact disagreement this seam exists to prevent.
    """

    client, root, _discipline = api
    _write_local_choice(root, "openai/gpt-6-astra")
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["screening"]["preferred"] is None


async def test_settings_get_serves_the_stored_screening_choice(api):
    client, root, _discipline = api
    FakeClient.behavior["settings"] = {"endpoint": None}
    _write_local_choice(root, "anthropic/claude-opus-5-5")
    result = (await client.get("/v1/desktop/team-bridge/settings")).json()["result"]
    assert result["screening"]["preferred"] == "anthropic/claude-opus-5-5"


async def test_put_settings_stores_the_screening_choice_and_never_forwards_it(api):
    client, root, _discipline = api
    FakeClient.behavior["put_settings"] = {"endpoint": None}
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={
            "state": "paused",
            "expected_account_id": "acc_7",
            "screening_model": "anthropic/claude-opus-5-5",
        },
    )
    assert response.status_code == 200, response.text
    # The value in force comes back, so the renderer reconciles against the
    # backend instead of its own optimistic state.
    assert response.json()["result"]["screening"]["preferred"] == "anthropic/claude-opus-5-5"
    # LOCAL: the hub write is unchanged by a screening choice.
    assert "screening_model" not in FakeClient.behavior["last_put_kwargs"]
    # ... and it really is persisted, not just echoed.
    assert "claude-opus-5-5" in (root / "config.yml").read_text(encoding="utf-8")
    assert (await client.get("/v1/desktop/team-bridge/status")).json()["result"]["screening"][
        "preferred"
    ] == "anthropic/claude-opus-5-5"


async def test_put_settings_stores_a_login_flavour_canonically(api):
    """``anthropic-key`` reaches the same weights as ``anthropic``, so one choice.

    Storing the canonical spelling keeps the config file honest about WHICH
    table entry is in force; the chain folds the flavour again harmlessly.
    """

    client, root, _discipline = api
    FakeClient.behavior["put_settings"] = {"endpoint": None}
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={
            "state": "paused",
            "expected_account_id": "acc_7",
            "screening_model": "anthropic-key/claude-opus-5-5",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["screening"]["preferred"] == "anthropic/claude-opus-5-5"
    assert "anthropic-key" not in (root / "config.yml").read_text(encoding="utf-8")


async def test_put_settings_ignores_an_off_table_choice_and_echoes_what_is_in_force(api):
    client, root, _discipline = api
    FakeClient.behavior["put_settings"] = {"endpoint": None}
    _write_local_choice(root, "anthropic/claude-opus-5-5")
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={
            "state": "paused",
            "expected_account_id": "acc_7",
            "screening_model": "openai/gpt-6-astra",
        },
    )
    assert response.status_code == 200, response.text
    # The stored choice stands, and the answer says so rather than pretending the
    # write landed.
    assert response.json()["result"]["screening"]["preferred"] == "anthropic/claude-opus-5-5"
    assert "gpt-6-astra" not in (root / "config.yml").read_text(encoding="utf-8")


async def test_put_settings_without_the_field_keeps_a_stored_choice(api):
    """A rename, a pause or a consent write must not clear a choice sideways."""

    client, root, _discipline = api
    FakeClient.behavior["put_settings"] = {"endpoint": None}
    _write_local_choice(root, "anthropic/claude-opus-5-5")
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused", "expected_account_id": "acc_7"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["screening"]["preferred"] == "anthropic/claude-opus-5-5"


async def test_put_settings_clears_the_choice_with_an_empty_string(api):
    client, root, _discipline = api
    FakeClient.behavior["put_settings"] = {"endpoint": None}
    _write_local_choice(root, "anthropic/claude-opus-5-5")
    response = await client.put(
        "/v1/desktop/team-bridge/settings",
        json={"state": "paused", "expected_account_id": "acc_7", "screening_model": ""},
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["screening"]["preferred"] is None


def test_trip_from_a_helper_thread_is_named_in_the_audit_message() -> None:
    """A trip from another thread yields a message naming that thread.

    Calls ``_trip`` from a helper thread (its AssertionError is expected and
    swallowed there), formats with ``_describe_trips``, then restores the ledger
    so the autouse audit still passes for this cell.
    """

    def worker() -> None:
        with contextlib.suppress(AssertionError):
            _trip("httpx.HTTPTransport")

    t = threading.Thread(target=worker, name="leaky-helper-thread")
    t.start()
    t.join()
    msg = _describe_trips(list(_TRIPWIRE["trips"]), list(_TRIP_DETAIL))
    # Undo before asserting so a failure here is not masked by the audit.
    _TRIPWIRE["trips"].clear()
    _TRIP_DETAIL.clear()
    assert "httpx.HTTPTransport" in msg
    assert "leaky-helper-thread" in msg
    assert "a DIFFERENT thread" in msg
    assert "test_desktop_team_bridge.py" in msg and "worker" in msg


RENAME = "/v1/desktop/team-bridge/conversations/bcv_abc12345/rename"


async def test_rename_answers_the_updated_conversation(api):
    client, _root, _d = api
    FakeClient.behavior["conversation_rename"] = {
        "conversation_id": "bcv_abc12345",
        "kind": "channel",
        "name": "Renamed",
    }
    response = await client.post(RENAME, json={"name": "Renamed", "tenant_id": "tnt_1"})
    assert response.status_code == 200, response.text
    assert response.json()["result"]["name"] == "Renamed"
    assert FakeClient.behavior["last_rename"] == ("bcv_abc12345", "Renamed", "tnt_1")


@pytest.mark.parametrize(
    ("status", "code", "details"),
    [
        (409, "conversation_name_taken", {"conversation_id": "bcv_other123", "name": "x"}),
        (409, "conversation_archived", None),
        (409, "invalid_transition", {"rule": "dm"}),
        (409, "invalid_transition", {"rule": "builtin"}),
        (400, "invalid_request", {"field": "name", "rule": "empty"}),
        (400, "invalid_request", {"field": "name", "rule": "too_long"}),
        (400, "invalid_request", {"field": "name", "rule": "control_character"}),
        (400, "invalid_request", {"field": "name", "rule": "invisible_character"}),
        (400, "invalid_request", {"field": "name", "rule": "unsupported_space"}),
        (400, "not_allowed", None),
        (403, "forbidden", None),
        (404, "conversation_not_found", None),
        (503, "messaging_unavailable", None),
    ],
)
async def test_rename_refusals_pass_through_untouched(api, status, code, details):
    client, _root, _d = api
    FakeClient.behavior["conversation_rename"] = BridgeRefusal(
        code, "refused", http_status=status, details=details
    )
    response = await client.post(RENAME, json={"name": "x"})
    assert response.status_code == status
    expected = {"code": code, "message": "refused"}
    if details:
        expected["details"] = details
    assert response.json()["detail"] == expected


@pytest.mark.parametrize("body", [{}, {"name": "x", "topic": "nope"}, {"name": "x" * 129}])
async def test_rename_refuses_a_malformed_body_before_io(api, body):
    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.post(RENAME, json=body)
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls


async def test_rename_forwards_a_name_over_the_server_limit(api):
    """65 code points is the server's ``too_long`` to refuse, with its rule;
    the daemon must not pre-empt it with a rule-less 422."""

    client, _root, _d = api
    FakeClient.behavior["conversation_rename"] = {"name": "ok"}
    response = await client.post(RENAME, json={"name": "é" * 65})
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_rename"][1] == "é" * 65


@pytest.mark.parametrize("name", ["", "   "], ids=["empty", "blank"])
async def test_rename_forwards_an_empty_name_for_the_server_rule(api, name):
    """The server is the authority on name rules: an empty name is not a local
    422 (no ``min_length``), so ``""`` reaches it and its ``rule=empty`` refusal
    is what the renderer shows, exactly as for a whitespace-only name."""

    client, _root, _d = api
    FakeClient.behavior["conversation_rename"] = {"name": "ok"}
    response = await client.post(RENAME, json={"name": name})
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_rename"][1] == name


# ASGI route-contract fixtures: FakeClient is intentional; these do not claim
# a live hub, MongoDB transaction or production write.
UPDATE = "/v1/desktop/team-bridge/conversations/bcv_abc12345"


@pytest.mark.parametrize(
    "fields",
    [
        {"topic": ""},
        {"name": "new"},
        {"topic": "  line 1\nline 2  "},
        {"name": None},
        {"topic": None},
        {},
    ],
)
async def test_metadata_update_preserves_field_presence(api, fields):
    client, _root, _d = api
    FakeClient.behavior["conversation_update"] = {"name": "new"}
    body = {"expected_account_id": "acc_1", "tenant_id": "tnt_1", **fields}
    response = await client.patch(UPDATE, json=body)
    assert response.status_code == 200, response.text
    assert FakeClient.behavior["last_update"] == ("bcv_abc12345", body)
    assert "topic" not in response.json()["result"]


@pytest.mark.parametrize(
    "extra",
    [
        "description",
        "members",
        "visibility",
        "kind",
        "agent_capable",
        "builtin",
        "status",
        "actor_endpoint_id",
        "endpoint_id",
        "notify",
    ],
)
async def test_metadata_update_rejects_unknown_metadata_before_io(api, extra):
    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.patch(UPDATE, json={"topic": "x", extra: "no"})
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls


@pytest.mark.parametrize(
    "suffix,body",
    [
        ("?tenant_id=tnt_1", {"topic": "x"}),
        ("?expected_account_id=acc_1", {"topic": "x"}),
        ("", {"expected_account_id": "acc_1", "topic": "x"}),
        ("", {"expected_account_id": "acc_1", "tenant_id": "  ", "topic": "x"}),
        ("", {"topic": 123}),
    ],
)
async def test_metadata_update_rejects_malformed_receipts_before_io(api, suffix, body):
    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.patch(UPDATE + suffix, json=body)
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls


async def test_metadata_update_refuses_account_scope(api):
    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.patch(UPDATE + "?scope=account", json={"topic": "x"})
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls


@pytest.mark.parametrize(
    "status,code,details",
    [
        (400, "invalid_request", {"field": "topic", "rule": "not_allowed"}),
        (400, "invalid_request", {"rule": "no_fields"}),
        (401, "unauthorized", None),
        (403, "conversation_not_permitted", None),
        (404, "conversation_not_found", None),
        (409, "conversation_name_taken", {"name": "x"}),
        (429, "rate_limited", None),
        (503, "messaging_unavailable", None),
    ],
)
async def test_metadata_update_refusals_pass_through(api, status, code, details):
    client, _root, _d = api
    FakeClient.behavior["conversation_update"] = BridgeRefusal(
        code, "refused", http_status=status, details=details
    )
    response = await client.patch(UPDATE, json={"topic": ""})
    assert response.status_code == status, response.text
    expected = {"code": code, "message": "refused"}
    if details:
        expected["details"] = details
    assert response.json()["detail"] == expected


# -- Human message edit (client design §3, slice S1) ---------------------------

EDIT = "/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/bcmsg_orig01"
EDIT_BODY = {
    "expected_account_id": "acc_1",
    "tenant_id": "tnt_1",
    "body": "corrected text",
    "expected_revision": 1,
    "client_ref": "edit_1",
}


async def test_edit_route_relays_the_person_edit_unchanged(api):
    client, root, _d = api
    answer = {"message": {"id": "bcmsg_orig01"}, "revision": {"revision": 2}}
    FakeClient.behavior["conversation_message_edit"] = answer
    before = sorted(p.relative_to(root) for p in root.rglob("*")) if root.exists() else []
    body = {**EDIT_BODY, "expected_body_sha256": "a" * 64}
    response = await client.patch(EDIT, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["result"] == answer
    assert FakeClient.behavior["last_edit"] == ("bcv_abc12345", "bcmsg_orig01", body)
    # Pass-through: the route stores nothing.
    after = sorted(p.relative_to(root) for p in root.rglob("*")) if root.exists() else []
    assert after == before


async def test_edit_route_requires_desktop_bearer(api):
    """An agent-shaped call (no desktop bearer, or a wrong one) never reaches the hub.

    The bearer arrives by descriptor, never by environment, so a tool call cannot
    carry it: this is the local half of "agents can never edit".
    """
    client, _root, _d = api
    original = client.headers["Authorization"]
    client.headers["Authorization"] = "Bearer an-agent-token"
    wrong = await client.patch(EDIT, json=EDIT_BODY)
    del client.headers["Authorization"]
    absent = await client.patch(EDIT, json=EDIT_BODY)
    client.headers["Authorization"] = original
    assert wrong.status_code == 401
    assert absent.status_code == 401
    assert FakeClient.instances == []
    assert "last_edit" not in FakeClient.behavior


@pytest.mark.parametrize(
    "path,body",
    [
        (EDIT + "?scope=account", EDIT_BODY),
        (EDIT + "?tenant_id=tnt_1", EDIT_BODY),
        (EDIT + "?expected_account_id=acc_1", EDIT_BODY),
        ("/v1/desktop/team-bridge/conversations/bcv_abc12345/messages/not-a-message", EDIT_BODY),
        ("/v1/desktop/team-bridge/conversations/nope/messages/bcmsg_orig01", EDIT_BODY),
        (EDIT, {**EDIT_BODY, "actor_endpoint_id": "bep_1"}),
        (EDIT, {**EDIT_BODY, "endpoint_id": "bep_1"}),
        (EDIT, {**EDIT_BODY, "expected_revision": 0}),
        (EDIT, {**EDIT_BODY, "expected_revision": True}),
        (EDIT, {**EDIT_BODY, "expected_revision": "1"}),
        (EDIT, {k: v for k, v in EDIT_BODY.items() if k != "expected_revision"}),
        (EDIT, {k: v for k, v in EDIT_BODY.items() if k != "client_ref"}),
        (EDIT, {**EDIT_BODY, "client_ref": ""}),
        (EDIT, {**EDIT_BODY, "expected_body_sha256": "XYZ"}),
        (EDIT, {**EDIT_BODY, "tenant_id": None}),
    ],
)
async def test_edit_route_refuses_scope_and_query_receipt(api, path, body):
    client, _root, _d = api
    calls = FakeClient.calls
    response = await client.patch(path, json=body)
    assert response.status_code == 422, response.text
    assert FakeClient.calls == calls
    assert "last_edit" not in FakeClient.behavior


@pytest.mark.parametrize(
    "status,code,details",
    [
        (403, "edit_not_permitted", {"rule": "agent_actor"}),
        (403, "edit_not_permitted", {"rule": "not_author"}),
        (409, "edit_window_closed", None),
        (409, "edit_conflict", {"current_revision": 3}),
        (404, "message_not_found", None),
    ],
)
async def test_edit_refusals_pass_through(api, status, code, details):
    client, _root, _d = api
    FakeClient.behavior["conversation_message_edit"] = BridgeRefusal(
        code, "refused", http_status=status, details=details
    )
    response = await client.patch(EDIT, json=EDIT_BODY)
    assert response.status_code == status, response.text
    expected = {"code": code, "message": "refused"}
    if details:
        expected["details"] = details
    assert response.json()["detail"] == expected


async def test_capability_absent_status_has_no_message_edit_key(api):
    client, _root, discipline = api
    base: dict[str, Any] = dict(_status_check().payload or {})
    for block in (None, {"version": 1, "enabled": False, "window_seconds": 60}):
        payload = dict(base) if block is None else {**base, "message_edit": block}
        discipline.check_result = _status_check(payload=payload)
        result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
        assert "message_edit" not in result["status"]
    on = {"version": 1, "enabled": True, "window_seconds": 86400, "junk": "x"}
    discipline.check_result = _status_check(payload={**base, "message_edit": on})
    result = (await client.get("/v1/desktop/team-bridge/status")).json()["result"]
    assert result["status"]["message_edit"] == {
        "version": 1,
        "enabled": True,
        "window_seconds": 86400,
    }


async def test_message_edit_daemon_feature_key_is_advertised():
    from local_operator.server.features import static_feature_flags

    assert static_feature_flags()["team_bridge_message_edit"] == 1
