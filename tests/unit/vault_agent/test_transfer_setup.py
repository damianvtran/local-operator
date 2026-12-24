"""Credential-transfer sign-in readiness: discoverable, then picked up live.

Existing Team members who signed in before transfers went live have no transfer
device, and only a fresh Radient browser sign-in can make one (the approved
trust boundary). These cells pin the read-only readiness state, its CLI and
inbox surfaces, the secret tool's closed remedy copy, and the per-turn pickup
of a device published by another process. Synthetic owners and devices only.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.team_bridge.types import OwnerSnapshot
from local_operator.variables import VariableStore
from local_operator.vault_agent import transfer_runtime as tr
from local_operator.vault_agent import transfer_wire as tw
from local_operator.vault_agent import trust

from .test_transfer import ARGS, BASE, TEXT, Relay

OWNER = OwnerSnapshot(7, "sender", "tnt_v2", "bep_sender", BASE, 1)
LIVE = {tr.TRANSFER_INBOX_FEATURE: 1}


@pytest.fixture(autouse=True)
def _english(monkeypatch):
    monkeypatch.setenv("LOP_I18N", "0")


@pytest.fixture
def pinned(monkeypatch):
    """A valid client pin, a signed-in Bridge owner and NO device by default."""

    now = 1_900_000_000
    monkeypatch.setattr(trust, "RELEASE_ROOT_PKS", (b"\x01" * 32,))
    monkeypatch.setattr(tr.time, "time", lambda: now)
    monkeypatch.setattr(
        tw,
        "BRIDGE_PIN",
        tw.BridgePin("synthetic", BASE, "bridge", b"\x02" * 32, now - 10, now + 60),
    )
    state: dict[str, Any] = {"owner": (True, OWNER), "device": None, "file": False}
    monkeypatch.setattr(tr, "_read_bridge_active_owner", lambda _root: state["owner"])
    monkeypatch.setattr(tr, "has_transfer_state", lambda _root: state["file"])
    monkeypatch.setattr(tr, "load_transfer_device", lambda _root, _owner: state["device"])
    return state


# -- the read-only helper ----------------------------------------------------


def test_signin_required_only_when_the_hub_advertises_transfers(config_dir, pinned):
    assert tr.transfer_setup_state(config_dir, features=LIVE) == "signin_required"
    # Absent key: an older hub, or transfers off -- never prompt anybody.
    assert tr.transfer_setup_state(config_dir, features={}) == "unavailable"
    assert tr.transfer_setup_state(config_dir) == "unavailable"
    # Only version 1, and a JSON ``true`` is not version 1.
    for value in (True, 2, "1", 0):
        features = {tr.TRANSFER_INBOX_FEATURE: value}
        assert tr.transfer_setup_state(config_dir, features=features) == "unavailable"
    # The callable form receives the owner it should read status for.
    seen: list[Any] = []
    assert (
        tr.transfer_setup_state(config_dir, features=lambda owner: seen.append(owner) or LIVE)
        == "signin_required"
    )
    assert seen == [OWNER]


def test_ready_with_a_device_never_reads_status(config_dir, pinned):
    pinned["file"], pinned["device"] = True, object()

    def boom(_owner):
        raise AssertionError("a ready machine must not pay a status read")

    assert tr.transfer_setup_state(config_dir, features=boom) == "ready"
    # A device file that no longer verifies (load wipes it) is not ready.
    pinned["device"] = None
    assert tr.transfer_setup_state(config_dir, features=LIVE) == "signin_required"


@pytest.mark.parametrize("case", ["signed_out", "store_error", "other_hub", "no_pin", "expired"])
def test_unavailable_whenever_a_signin_could_not_make_a_device(
    config_dir, pinned, monkeypatch, case
):
    if case == "signed_out":
        pinned["owner"] = (True, None)
    elif case == "store_error":
        pinned["owner"] = (False, None)
    elif case == "other_hub":
        pinned["owner"] = (
            True,
            OwnerSnapshot(7, "sender", "tnt_v2", "bep_sender", "https://x/v1", 1),
        )
    elif case == "no_pin":
        monkeypatch.setattr(tw, "BRIDGE_PIN", None)
    else:
        monkeypatch.setattr(tr.time, "time", lambda: 2_000_000_000.0)
    assert tr.transfer_setup_state(config_dir, features=LIVE) == "unavailable"


def test_a_failing_status_read_is_unavailable_not_an_error(config_dir, pinned):
    def fail(_owner):
        raise RuntimeError("synthetic outage")

    assert tr.transfer_setup_state(config_dir, features=fail) == "unavailable"


# -- the one-time inbox notice ------------------------------------------------


def _setup_items(config_dir):
    from local_operator.notifications.store import NotificationStore

    return NotificationStore(config_dir).find_by_key(tr.SETUP_NOTICE_KEY)


def test_setup_notice_is_raised_once_and_retired_when_ready(config_dir):
    from local_operator.notifications.store import NotificationStore

    assert tr.sync_setup_notice(config_dir, "s1", "unavailable") == "skipped"
    assert tr.sync_setup_notice(config_dir, "s1", "ready") == "skipped"
    assert _setup_items(config_dir) == []
    assert tr.sync_setup_notice(config_dir, "s1", "signin_required") == "created"
    # Another session admitting later does not add a second item.
    assert tr.sync_setup_notice(config_dir, "s2", "signin_required") == "standing"
    (item,) = _setup_items(config_dir)
    assert item["session_id"] == "s1"
    assert "lop login radient" in item["body_md"] and "Guard" not in item["body_md"]
    assert item["title"] == "Sign in once more to send credentials"
    # Dismissed by the operator: never nagged again.
    NotificationStore(config_dir).apply("dismiss", ids=[(item["id"], item["revision"])])
    assert tr.sync_setup_notice(config_dir, "s3", "signin_required") == "nonstanding"
    assert len(_setup_items(config_dir)) == 1


def test_setup_notice_title_fits_the_eighty_column_inbox_row():
    """#5541 design D2: the title says "once more" like its body and the desktop
    banner, and must still fit the TUI list row whole. 74 is the width the real
    ``OperatorApp`` hands ``row_line`` at 80x24 (measured), leaving 47 cells."""
    from rich.cells import cell_len

    from local_operator.i18n.catalogues import context
    from local_operator.i18n.keys import cli_vault as _k
    from local_operator.i18n.text import tr as text_tr
    from local_operator.tui import notifications_render as render

    title = text_tr("cli.vault")(_k.transfer_setup_title())
    assert title == "Sign in once more to send credentials"
    assert cell_len(title) <= context("en", "cli.vault")[_k.transfer_setup_title().code]["maxCells"]
    row = {"id": "n_x", "source": "notify", "priority": "normal", "title": title, "read": False}
    line = render.row_line(row, 74, cursor=True, selected=False).plain
    assert title in line and "…" not in line


def test_ready_retires_a_standing_setup_notice(config_dir):
    tr.sync_setup_notice(config_dir, "s1", "signin_required")
    assert tr.sync_setup_notice(config_dir, "s1", "ready") == "retired"
    (item,) = _setup_items(config_dir)
    assert item["dismissed"]
    assert tr.sync_setup_notice(config_dir, "s1", "ready") == "skipped"


def test_setup_notice_failure_is_chrome(config_dir, monkeypatch):
    from local_operator.notifications import store

    def broken(*_args, **_kwargs):
        raise OSError("synthetic")

    monkeypatch.setattr(store.NotificationStore, "notify_once", broken)
    assert tr.sync_setup_notice(config_dir, "s1", "signin_required") == "refused"


@pytest.mark.asyncio
@pytest.mark.parametrize(("state", "notice"), [("signin_required", 1), ("ready", 0)])
async def test_admission_records_readiness_and_raises_the_notice(config_dir, pinned, state, notice):
    from local_operator.team_bridge import host

    if state == "ready":
        pinned["file"], pinned["device"] = True, object()
    runtime: Any = SimpleNamespace(config_dir=config_dir, session_id="s1", transfer_setup=None)
    await host._note_transfer_setup(runtime, {"features": LIVE})
    assert runtime.transfer_setup == state
    assert len(_setup_items(config_dir)) == notice


def _text(result: Any) -> str:
    return str(getattr(result.content[0], "text", ""))


# -- lop vault status ---------------------------------------------------------


@pytest.fixture
def status_cli(config_dir, monkeypatch):
    from local_operator.vault_agent import cli, eligibility
    from local_operator.vault_agent.eligibility import Observation

    monkeypatch.setattr(cli, "_refresh", lambda _root: Observation(state="signed_out"))
    monkeypatch.setattr(eligibility, "gate", lambda _root: None)
    reads: list[Any] = []

    def features(root, owner):
        reads.append((root, owner))
        return LIVE

    monkeypatch.setattr(cli, "_bridge_status_features", features)

    def run(**kwargs):
        out, err = io.StringIO(), io.StringIO()
        rc = cli.status(config_dir, out=out, err=err, **kwargs)
        return rc, out.getvalue(), err.getvalue()

    return SimpleNamespace(run=run, reads=reads)


def test_status_json_reports_transfer_readiness(config_dir, pinned, status_cli):
    rc, out, _ = status_cli.run(as_json=True)
    assert rc == 0
    assert json.loads(out)["transfers"] == {"ready": False, "state": "signin_required"}
    assert status_cli.reads == [(config_dir, OWNER)]
    pinned["file"], pinned["device"] = True, object()
    _, out, _ = status_cli.run(as_json=True)
    assert json.loads(out)["transfers"] == {"ready": True, "state": "ready"}
    assert len(status_cli.reads) == 1  # ready: no status read
    pinned["owner"] = (True, None)
    _, out, _ = status_cli.run(as_json=True)
    assert json.loads(out)["transfers"] == {"ready": False, "state": "unavailable"}


def test_status_text_names_the_signin_only_when_required(config_dir, pinned, status_cli):
    rc, out, _ = status_cli.run()
    assert rc == 0
    line = "Credential transfers need one sign-in: lop login radient"
    assert out.splitlines()[0] == line
    pinned["file"], pinned["device"] = True, object()
    _, out, _ = status_cli.run()
    assert "Credential transfers" not in out


def test_status_while_locally_stopped_reads_nothing(config_dir, pinned, status_cli, monkeypatch):
    from local_operator.vault_agent import eligibility

    monkeypatch.setattr(eligibility, "is_locally_stopped", lambda _root: True)
    _, out, _ = status_cli.run(as_json=True)
    assert json.loads(out)["transfers"]["state"] == "unavailable"
    assert status_cli.reads == []


def test_status_features_read_failure_is_none(config_dir, monkeypatch):
    from local_operator.team_bridge import client
    from local_operator.vault_agent import cli

    class Down:
        def __init__(self, **_kwargs):
            pass

        async def status(self, **_kwargs):
            raise httpx.ConnectError("synthetic")

    monkeypatch.setattr(client, "TeamBridgeClient", Down)
    assert cli._bridge_status_features(config_dir, OWNER) is None


# -- the secret tool's closed remedy copy -------------------------------------


class _Relay(Relay):
    """The real transfer relay, with a 403 at one signed verb."""

    def http(self, req):
        verb = getattr(self, "deny", "")
        if verb and req.url.path.endswith("/share/" + verb):
            self.paths.append(req.url.path)
            return httpx.Response(403, json={"error": "upstream text never reflected"})
        return super().http(req)


@pytest.fixture
def relay(config_dir, monkeypatch):
    return _Relay(monkeypatch, config_dir)


@pytest.mark.asyncio
async def test_prepare_denied_while_ready_here_suggests_one_dm_never_a_resend(relay):
    relay.deny = "prepare"
    result = await relay.run()
    assert result.details == {"op": "transfer", "code": "transfer_unavailable"}
    text = _text(result)
    assert text.startswith("transfer_unavailable.")
    assert "recipient may not have credential transfers set up" in text
    assert "ONE plain `bridge` `dm`" in text and "lop login radient" in text
    assert "Do not resend or retry the transfer" in text
    # Nothing left, so the Vault item route is open, once the person asks again.
    assert (
        "use `vault_share` if this tool offers it" in text
        and "repeat the request, naming the credential and the person" in text
    )
    assert "upstream" not in text and "Guard" not in text
    assert not any(p.endswith(("/seal", "/commit")) for p in relay.paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["seal", ""])
async def test_other_refusals_keep_the_unconfirmed_copy(relay, verb):
    relay.deny = verb
    relay.bad = "" if verb else "401-prepare"
    result = await relay.run()
    assert _text(result) == (
        "transfer_unavailable. Transfer not confirmed. Do not resend or fall back."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "needle"),
    [
        ("signin_required", "run `lop login radient` yourself"),
        (None, "Check `lop vault status --json` (`transfers.state`)"),
        ("unavailable", "Check `lop vault status --json` (`transfers.state`)"),
    ],
)
async def test_no_device_here_points_at_signin_or_the_readiness_check(relay, setup, needle):
    relay.runtime.transfer_device = None
    relay.runtime.transfer_setup = setup
    result = await relay.run()
    text = _text(result)
    assert result.details["code"] == "transfer_unavailable" and needle in text
    # Not ready means the Vault item route, on the operator's request, comes first.
    assert text.index("use `vault_share` if this tool offers it") < text.index("lop login radient")
    assert "repeat the send request" in text and "Use no other route" in text
    # Conditional on the operator's own message, never stated as fact.
    assert "if your operator asked you in their own message to send this" in text.lower()
    assert "Since your operator asked" not in text
    assert not relay.paths  # nothing touched the network


def _later_trigger_witness(relay):
    """The host witness after a wake/monitor/injection followed the typed row."""
    from local_operator.harness import owner_turn

    def witness(text, snapshot=None):
        return owner_turn.decide_transfer(
            owner_host=True,
            is_subagent=False,
            operator_opened=True,
            owner_rows=[(relay.entry, relay.text)],
            untrusted_input=False,
            last_trigger_typed=False,
            required_text=text,
            snapshot=snapshot,
        )

    return witness


@pytest.mark.asyncio
@pytest.mark.parametrize("setup", ["signin_required", None])
@pytest.mark.parametrize(
    "cell",
    ["bridge_presented", "peer_run", "job", "child", "no_witness", "later_trigger", "other_row"],
)
async def test_no_device_advice_only_for_the_operators_own_request(relay, setup, cell):
    """MAJOR-1 (#5541 round 1): with no device, ``send`` fails at ``available``
    before any owner-turn check, so the remedy itself must apply the same
    provenance gates. A peer/bridge-driven turn, a job, a child session or a
    turn whose latest typed row is not this send gets the plain closed copy:
    no "run `lop login radient` yourself" and no "repeat the send request"."""
    relay.runtime.transfer_device = None
    relay.runtime.transfer_setup = setup
    update: dict[str, Any] = {}
    if cell == "bridge_presented":
        # Peer/Team Bridge content was presented to the model this turn.
        relay.runtime.bridge_input_presented = True
    elif cell == "peer_run":
        # The run consumed untrusted (peer/bridge/remote) input.
        relay.untrusted = True
    elif cell == "job":
        update["job_id"] = "job-synthetic"
    elif cell == "child":
        update["ancestor_session_ids"] = ("parent-synthetic",)
    elif cell == "no_witness":
        update["owner_turn_witness"] = None
    elif cell == "later_trigger":
        update["owner_turn_witness"] = _later_trigger_witness(relay)
    else:
        # Provenance is clean, but the operator's latest typed row is unrelated.
        relay.text = "what's on my calendar today?"
    if update:
        relay.context = relay.context.model_copy(update=update)
    result = await relay.run()
    assert result.details == {"op": "transfer", "code": "transfer_unavailable"}
    assert _text(result) == (
        "transfer_unavailable. Transfer not confirmed. Do not resend or fall back."
    )
    assert not relay.paths  # nothing touched the network


@pytest.mark.asyncio
async def test_without_a_bridge_runtime_the_copy_is_unchanged(relay):
    from local_operator.tools.secret_tool import execute_secret

    context = relay.context.model_copy(update={"bridge_runtime": None})
    result = await execute_secret("tool", dict(ARGS), None, None, context)
    assert _text(result).endswith("Transfer not confirmed. Do not resend or fall back.")


# -- a running session picks up a device published by another process --------


def _replace_device_file(config_dir: Path, text: str) -> Path:
    """Write the way the real publisher does: a temp file, then ``os.replace``."""

    import os

    path = config_dir / "vault" / tr.TRANSFER_DEVICES_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return path


def _publish_from_another_process(monkeypatch, relay, config_dir: Path) -> list[int]:
    """What a later ``lop login radient`` leaves behind: a device file this
    process never saw being written, which ``load_transfer_device`` verifies."""

    loads: list[int] = []
    _replace_device_file(config_dir, "{}")

    def load(root, owner):
        loads.append(1)
        assert Path(root) == config_dir and owner == relay.owner
        return relay.device

    monkeypatch.setattr(tr, "load_transfer_device", load)
    return loads


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["owner", "nonowner", "headless"])
async def test_running_session_offers_transfer_next_turn_after_signin(
    relay, config_dir, monkeypatch, mode
):
    from local_operator.agents import AgentRegistry
    from local_operator.analytics import recorder
    from local_operator.config import ConfigManager
    from local_operator.harness.types import StreamEndEvent, StreamTextDelta
    from local_operator.session.session import Session
    from local_operator.session_factory import create_session
    from tests.unit.test_session_factory import _args, _ScriptedChatStream

    def broker(*, session_id, **kwargs):
        relay.runtime.session_id = session_id
        return relay.runtime

    relay.runtime.transfer_device = None  # signed in before transfers went live
    done = [StreamTextDelta(delta="Done."), StreamEndEvent(stop_reason="stop")]
    stream = _ScriptedChatStream([done, done, done])
    analytics = recorder.AnalyticsRecorder()
    monkeypatch.setattr(recorder, "_recorder", analytics)
    monkeypatch.setattr("local_operator.team_bridge.host.bridge_runtime_for_session", broker)
    monkeypatch.setattr("local_operator.model.configure.create_stream_fn", lambda *a, **kw: stream)
    session = await create_session(
        _args(hosting="test", model="test"),
        ConfigManager(config_dir),
        AgentRegistry(config_dir),
        cwd=str(config_dir.parent),
        has_ui=mode != "headless",
        owner_prompt_consent=mode != "nonowner",
    )
    assert isinstance(session, Session)

    def ops(request) -> list[str]:
        (tool,) = [tool for tool in request.tools if tool.name == "secret"]
        return tool.parameters["properties"]["op"]["enum"]

    try:
        tool_context = session._build_tool_context()
        assert tool_context.bridge_runtime is relay.runtime
        await session.prompt("hello", input_surface="desktop")
        assert "transfer" not in ops(stream.requests[0])
        loads = _publish_from_another_process(monkeypatch, relay, config_dir)
        await session.prompt(TEXT, input_surface="desktop")
        offered = ops(stream.requests[1])
        assert offered.count("transfer") == int(mode == "owner")
        assert (relay.runtime.transfer_device is relay.device) == (mode == "owner")
        await session.prompt("thanks", input_surface="desktop")
        assert ops(stream.requests[2]).count("transfer") == int(mode == "owner")
        # Loaded once, then the runtime's device short-circuits every turn.
        assert len(loads) == int(mode == "owner")
    finally:
        await session.dispose()
        analytics.close()


def _reconcile_session(relay, config_dir, monkeypatch):
    from local_operator.tools.secret_tool import build_secret_tool
    from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

    session = _session(config_dir.parent, sid=relay.runtime.session_id)
    session._has_ui = True
    # The factory always gives a session its variable store (the redaction sink).
    session._variables = VariableStore()
    session.bridge_runtime = relay.runtime
    relay.runtime.transfer_device = None
    tool = build_secret_tool(session._build_tool_context())
    assert tool is not None and "transfer" not in tool.parameters["properties"]["op"]["enum"]
    session.refresh_tools([tool], republish=False)
    return session


def _offered(session) -> list[str]:
    (tool,) = [tool for tool in session._tools if tool.name == "secret"]
    return tool.parameters["properties"]["op"]["enum"]


@pytest.mark.asyncio
@pytest.mark.parametrize("guard", ["job", "parent", "side", "origin", "other_runtime"])
async def test_reconcile_never_extends_a_delegated_or_foreign_session(
    relay, config_dir, monkeypatch, guard
):
    session = _reconcile_session(relay, config_dir, monkeypatch)
    loads = _publish_from_another_process(monkeypatch, relay, config_dir)
    try:
        if guard == "job":
            session._job_id = "job_1"
        elif guard == "parent":
            session._parent_session_id = "s_parent"
        elif guard == "side":
            session._side_conversation = True
        elif guard == "origin":
            session._origin_parent_session_id = "s_agent"
        else:
            relay.runtime.session_id = "someone-else"
        session._reconcile_transfer_device()
        assert "transfer" not in _offered(session) and not loads
        assert relay.runtime.transfer_device is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_reconcile_is_cheap_until_the_device_file_changes(relay, config_dir, monkeypatch):
    session = _reconcile_session(relay, config_dir, monkeypatch)
    try:
        calls: list[int] = []
        monkeypatch.setattr(tr, "load_transfer_device", lambda *_: calls.append(1))
        session._reconcile_transfer_device()  # no state at all: zero loads
        assert calls == []
        _replace_device_file(config_dir, "{}")
        session._reconcile_transfer_device()
        session._reconcile_transfer_device()  # same file, already refused
        assert calls == [1]
        _replace_device_file(config_dir, '{"changed": 1}')
        session._reconcile_transfer_device()
        assert calls == [1, 1]
        # A refused load (stale state wiped by the loader) keeps the verb off.
        assert "transfer" not in _offered(session)
        # Now a verified device: added exactly once, notice retired.
        tr.sync_setup_notice(config_dir, "s1", "signin_required")
        _publish_from_another_process(monkeypatch, relay, config_dir)
        session._reconcile_transfer_device()
        session._reconcile_transfer_device()
        assert _offered(session).count("transfer") == 1
        assert relay.runtime.transfer_setup == "ready"
        assert all(item["dismissed"] for item in _setup_items(config_dir))
    finally:
        await session.dispose()
