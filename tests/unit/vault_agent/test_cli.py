"""``lop vault connect|status|disconnect`` with a stub transport and a fake clock."""

from __future__ import annotations

import io
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from local_operator.i18n.text import active_locale
from local_operator.vault_agent import cli, eligibility, keys, wire
from local_operator.vault_agent.eligibility import Observation

from .conftest import ENDPOINT, SEED, TENANT, Transport, make_client

GATE = eligibility.Gate(tenant_id=TENANT, endpoint_id=ENDPOINT, tenant_name="Acme")


@pytest.fixture(autouse=True)
def _english(monkeypatch):
    monkeypatch.setenv("LOP_I18N", "0")


@pytest.fixture
def wired(config_dir, monkeypatch):
    state = {"observation": Observation(state="open"), "gate": GATE}
    monkeypatch.setattr(cli, "_refresh", lambda _root: state["observation"])
    monkeypatch.setattr(eligibility, "gate", lambda _root: state["gate"])
    monkeypatch.setattr(keys, "load_or_create_seed", lambda endpoint, base=None: (SEED, True))
    return state


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _live_expiry(days: int = 1) -> str:
    """An ISO-Z expiry ``days`` after the REAL current time.

    ``read_grant`` drops an expired grant against ``time.time()`` (no injectable
    clock), so a fixed date here is a time-bomb: the fixture once hard-coded
    2026-11-14T00:00:00Z and every branch went red at that instant (2026-11-14
    incident). Deriving from now keeps the grant live whenever the test runs.
    Read through ``time.time()``, the same clock ``grant_expired`` consults, so
    a test that shifts that clock shifts this expiry with it.
    """

    when = datetime.fromtimestamp(time.time() + days * 86_400, timezone.utc)
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def _row(**overrides):
    row = {
        "delegation_id": "vdl_" + "c" * 32,
        "tenant_id": TENANT,
        "endpoint_id": ENDPOINT,
        "key_fingerprint": keys.fingerprint_for_seed(SEED),
        "expires_at": _live_expiry(),
        "state": "live",
    }
    row.update(overrides)
    return row


def _connect(root, transport, **kwargs):
    """``text`` is stdout then stderr: the order a person sees them in a terminal."""
    out = io.StringIO()
    err = io.StringIO()
    clock = Clock()
    opened: list[str] = []
    rc = cli.connect(
        root,
        out=out,
        err=err,
        sleep=clock.sleep,
        clock=clock,
        opener=lambda url: opened.append(url) or True,
        client_factory=lambda _root: make_client(transport),
        **kwargs,
    )
    _connect.err = err.getvalue()  # type: ignore[attr-defined]
    return rc, out.getvalue() + err.getvalue(), opened, clock


def test_connect_prints_the_4x4_grid_opens_the_link_and_caches_the_pickup(
    config_dir, wired
) -> None:
    transport = Transport(
        answers=[
            (200, {"delegations": [], "next_cursor": None}),  # pre-browser snapshot
            (200, {"delegations": [], "next_cursor": None}),  # not approved yet
            (200, {"delegations": [_row()], "next_cursor": None}),
        ]
    )
    rc, text, opened, clock = _connect(config_dir, transport)
    assert rc == cli.EXIT_OK
    fingerprint = keys.fingerprint_for_seed(SEED)
    lines = text.splitlines()
    grid = [f"  {line}" for line in wire.fingerprint_grid(fingerprint)]
    first = lines.index(grid[0])
    assert lines[first : first + 4] == grid
    # Set apart by blank lines, the instruction BEFORE the grid, console labels.
    assert lines[first - 1] == "" and lines[first + 4] == ""
    # The instructions sit ABOVE the label, so the label is directly over its value.
    assert lines[first - 2] == "Key fingerprint:"
    assert lines[first - 3] == "If they differ, stop."
    assert "exactly these 16 groups" in lines[first - 4]
    assert lines[first - 5] == f"Agent endpoint: {ENDPOINT}"
    assert lines[first - 6] == "Radient Vault agent access · Acme"
    # The URL alone on its line, unindented, plain (stdout is not a TTY here).
    assert lines[lines.index("Opening the approval page in your browser:") + 1] == opened[0]
    # The link: console origin, the delegate route, and identifiers + public key only.
    (url,) = opened
    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
        "https://console.radienthq.com/dashboard/vaults/delegate"
    )
    assert parse_qs(parts.query) == {
        "tenant": [TENANT],
        "ep": [ENDPOINT],
        "pk": [wire.b64url(keys.public_key_from_seed(SEED))],
    }
    assert SEED.hex() not in url
    assert any(line.startswith("Connected until ") for line in lines)
    assert "This agent can read the vaults you shared with it." in lines
    assert "Grants:" in lines
    assert _connect.err == ""  # type: ignore[attr-defined]
    assert clock.now == cli.POLL_SECONDS  # one wait between the two reads
    grant = eligibility.read_grant(
        config_dir, tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fingerprint
    )
    assert grant is not None and grant.delegation_id == "vdl_" + "c" * 32


def test_connect_stops_at_once_on_the_dark_503(config_dir, wired) -> None:
    transport = Transport(answers=[(503, {"code": "vault_unavailable"})])
    rc, text, _opened, clock = _connect(config_dir, transport)
    assert rc == cli.EXIT_NOT_CONNECTED
    assert text.rstrip().endswith("Agent access isn't available yet.")
    assert _connect.err == "Agent access isn't available yet.\n"  # type: ignore[attr-defined]
    assert len(transport.calls) == 1 and clock.now == 0.0


def test_connect_maps_401_to_sign_in_and_403_to_membership(config_dir, wired) -> None:
    rc, text, _o, _c = _connect(config_dir, Transport(answers=[(401, {"code": "unauthorized"})]))
    assert rc == cli.EXIT_NOT_CONNECTED
    assert text.splitlines()[-1] == "Sign in to Radient first: run `lop login radient`."
    rc, text, _o, _c = _connect(config_dir, Transport(answers=[(403, {"code": "vault_no_access"})]))
    assert rc == cli.EXIT_NOT_CONNECTED
    assert "Ask an organization owner or admin" in text.splitlines()[-1]


def test_connect_maps_403_team_trial_ended_to_paused_and_closes_gate(config_dir, wired) -> None:
    rc, text, _o, _c = _connect(
        config_dir, Transport(answers=[(403, {"code": "team_trial_ended"})])
    )
    assert rc == cli.EXIT_NOT_CONNECTED
    assert text.splitlines()[-1] == (
        "Radient Vault is paused for Acme because its free Team trial ended. "
        "Existing vault items are kept and will unlock when an owner subscribes."
    )
    record = eligibility._read_json(
        eligibility.vault_dir(config_dir) / eligibility.ELIGIBILITY_NAME
    )
    assert (
        record is not None
        and record["eligible"] is False
        and record["closed_by"] == "team_trial_ended"
    )


@pytest.mark.parametrize(
    ("timeout", "phrase"),
    [
        (30, "up to 30 seconds"),
        (60, "up to 1 minute;"),
        (90, "up to 2 minutes"),
        (600, "10 minutes"),
    ],
)
def test_the_wait_is_rounded_up_never_down(timeout, phrase) -> None:
    assert phrase in cli._waiting(timeout)


def test_a_naive_expiry_is_read_as_utc() -> None:
    naive = eligibility.parse_instant("2026-11-14T00:00:00")
    aware = eligibility.parse_instant("2026-11-14T00:00:00Z")
    assert naive is not None and naive == aware
    assert eligibility.parse_instant("not a time") is None


def test_the_link_is_hyperlinked_only_on_a_capable_tty(monkeypatch) -> None:
    import local_operator.terminals as terminals

    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    url = "https://console.radienthq.com/dashboard/vaults/agents"
    monkeypatch.setattr(terminals, "is_hyperlinked", lambda env=None: True)
    assert cli._link(url, io.StringIO()) == url
    assert cli._link(url, Tty()) == f"\x1b]8;;{url}\x1b\\{url}\x1b]8;;\x1b\\"
    monkeypatch.setattr(terminals, "is_hyperlinked", lambda env=None: False)
    assert cli._link(url, Tty()) == url


def test_connect_times_out_with_a_next_step(config_dir, wired) -> None:
    transport = Transport(answers=[(200, {"delegations": [], "next_cursor": None})] * 4)
    rc, text, _opened, _clock = _connect(config_dir, transport, timeout=10)
    assert rc == cli.EXIT_NOT_CONNECTED
    assert "lop vault connect" in text.splitlines()[-1]


@pytest.mark.parametrize(
    ("state", "phrase"),
    [
        ("signed_out", "lop login radient"),
        ("not_team", "Radient Team plan"),
        ("no_endpoint", "lop team-bridge setup"),
        ("unavailable", "Agent access isn't available yet."),
        ("not_approved", "isn't approved yet"),
        ("paused", "free Team trial ended"),
        ("frozen", "frozen"),
        ("error", "Try again"),
    ],
)
def test_a_closed_gate_prints_one_reason_and_touches_nothing(
    config_dir, wired, monkeypatch, state, phrase
) -> None:
    wired["observation"] = Observation(state=state, tenant_name="Acme")
    wired["gate"] = None
    created: list[str] = []
    monkeypatch.setattr(keys, "load_or_create_seed", lambda *a, **k: created.append("x"))
    transport = Transport()
    rc, text, opened, _clock = _connect(config_dir, transport)
    assert rc == cli.EXIT_NOT_CONNECTED
    assert phrase in text and len(text.strip().splitlines()) == 1
    assert created == [] and opened == [] and transport.calls == []


def test_closed_reason_paused_without_org_name_uses_generic_fallback() -> None:
    assert cli._closed_reason(Observation(state="paused")) == (
        "Radient Vault is paused because this organization's free Team trial ended. "
        "Existing vault items are kept and will unlock when an owner subscribes."
    )


def _grant(config_dir) -> None:
    eligibility.write_grant(
        config_dir,
        eligibility.Grant(
            "vdl_x", "2999-01-01T00:00:00Z", TENANT, ENDPOINT, keys.fingerprint_for_seed(SEED)
        ),
    )


def _status(config_dir, **kwargs) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli.status(config_dir, out=out, err=err, **kwargs)
    return rc, out.getvalue(), err.getvalue()


def test_status_shows_the_grid_and_the_grant(config_dir, wired, monkeypatch) -> None:
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    _grant(config_dir)
    rc, text, _err = _status(config_dir)
    assert rc == cli.EXIT_OK
    lines = text.splitlines()
    assert lines[0] == "Radient Vault agent access · Acme"
    assert text.count("Acme") == 1  # the org is printed once
    assert f"  {wire.fingerprint_grid(keys.fingerprint_for_seed(SEED))[3]}" in lines
    assert any(line.startswith("Connected until ") for line in lines)
    assert "Grants:" in lines


@pytest.mark.parametrize(
    ("state", "last"),
    [
        ("unavailable", "Agent access isn't available yet."),
        ("signed_out", "Sign in to Radient first: run `lop login radient`."),
        (
            "paused",
            "Radient Vault is paused for Acme because its free Team trial ended. "
            "Existing vault items are kept and will unlock when an owner subscribes.",
        ),
    ],
)
def test_status_with_a_closed_gate_never_says_connected_nor_advises_connect(
    config_dir, wired, monkeypatch, state, last
) -> None:
    """A key and an unexpired cached grant, but the gate closed (design D2)."""
    wired["observation"] = Observation(state=state, tenant_name="Acme")
    wired["gate"] = None
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    monkeypatch.setattr(
        "local_operator.team_bridge.store.Store.active_owner_readonly",
        lambda self: SimpleNamespace(tenant_id=TENANT, endpoint_id=ENDPOINT),
    )
    _grant(config_dir)
    rc, text, _err = _status(config_dir)
    assert rc == cli.EXIT_OK
    assert text.splitlines()[-1] == last  # the reason is the line people act on
    assert "Connected" not in text and "lop vault connect" not in text
    assert "this machine still holds this key" in text and "Acme" in text
    _rc, payload, _err = _status(config_dir, as_json=True)
    assert '"connected": false' in payload and '"available": false' in payload
    assert f'"state": "{state}"' in payload


def test_status_json_reports_connected(config_dir, wired, monkeypatch) -> None:
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    _grant(config_dir)
    import json

    _rc, payload, _err = _status(config_dir, as_json=True)
    data = json.loads(payload)
    assert data["connected"] is True and data["delegation_id"] == "vdl_x"


def test_status_with_a_damaged_key_gives_a_remedy_not_a_traceback(
    config_dir, wired, monkeypatch
) -> None:
    from local_operator.secrets.errors import SecretCorrupt

    def damaged(endpoint, base=None):
        raise SecretCorrupt("damaged")

    monkeypatch.setattr(keys, "load_seed", damaged)
    rc, text, err = _status(config_dir)
    assert rc == cli.EXIT_OK and text == ""
    assert "lop vault disconnect" in err and "lop vault connect" in err


def test_disconnect_deletes_every_key_and_points_at_the_console(config_dir) -> None:
    """Every LOP_VAULT_DELEGATION_* row, with NO Team Bridge owner (security S-2):
    the current endpoint's and a stale endpoint's alike, in a real store."""
    keys.load_or_create_seed(ENDPOINT, config_dir)
    keys.load_or_create_seed("bep_old", config_dir)
    _grant(config_dir)
    out = io.StringIO()
    assert cli.disconnect(config_dir, out=out) == cli.EXIT_OK
    assert keys.load_seed(ENDPOINT, config_dir) is None
    assert keys.load_seed("bep_old", config_dir) is None
    assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("Removed 2 agent keys from this machine.")
    assert lines[-1] == "https://console.radienthq.com/dashboard/vaults/agents"
    # Nothing left: the truthful zero.
    out = io.StringIO()
    assert cli.disconnect(config_dir, out=out) == cli.EXIT_OK
    assert out.getvalue().splitlines()[0] == "This machine has no agent key to remove."


@pytest.mark.parametrize("partial", [False, True], ids=["store_unavailable", "partial_erasure"])
def test_disconnect_reports_unconfirmed_removal_without_clearing_access(
    config_dir, monkeypatch, partial
) -> None:
    from local_operator.secrets.errors import SecretStoreError

    keys.load_or_create_seed(ENDPOINT, config_dir)
    keys.load_or_create_seed("bep_old", config_dir)
    _grant(config_dir)
    grant = config_dir / "vault" / eligibility.GRANT_NAME
    before = grant.read_bytes()
    revision = eligibility.grant_cache_revision(config_dir)

    def broken(base=None):
        if partial:
            assert keys.delete_seed(ENDPOINT, base)
        raise SecretStoreError("synthetic signer erasure failure")

    monkeypatch.setattr(keys, "delete_all_seeds", broken)
    out, err = io.StringIO(), io.StringIO()
    assert cli.disconnect(config_dir, out=out, err=err) == cli.EXIT_NOT_CONNECTED
    assert out.getvalue() == ""
    assert err.getvalue().splitlines() == [
        "Could not confirm removal of this machine's Vault agent keys. "
        "Local Vault cleanup was not attempted.",
        "To revoke the access you gave, open Agent access in the console:",
        "https://console.radienthq.com/dashboard/vaults/agents",
    ]
    assert (keys.load_seed(ENDPOINT, config_dir) is None) == partial
    assert keys.load_seed("bep_old", config_dir) is not None
    assert eligibility.grant_cache_revision(config_dir) == revision
    assert grant.read_bytes() == before


def test_english_is_pinned_for_these_assertions() -> None:
    assert active_locale() == "en"


def test_a_title_without_an_organization_name_never_shows_the_tenant_id(
    config_dir, wired, monkeypatch
) -> None:
    """Design round 2, D9: signed out, a key on disk, no name known."""
    wired["observation"] = Observation(state="signed_out")
    wired["gate"] = None
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    monkeypatch.setattr(
        "local_operator.team_bridge.store.Store.active_owner_readonly",
        lambda self: SimpleNamespace(tenant_id=TENANT, endpoint_id=ENDPOINT),
    )
    _rc, text, _err = _status(config_dir)
    assert text.splitlines()[0] == "Radient Vault agent access"
    assert TENANT not in text


def test_connect_and_status_persist_and_display_write_grant_and_max_ttl(
    config_dir, wired, monkeypatch
) -> None:
    import json

    vlt_id = "vlt_" + "1" * 24
    transport = Transport(
        answers=[
            (200, {"delegations": [], "next_cursor": None}),  # pre-browser snapshot
            (
                200,
                {
                    "delegations": [
                        _row(
                            vault_ids=[vlt_id],
                            tenant_wide=False,
                            write=True,
                            max_share_ttl_seconds=3600,
                        )
                    ],
                    "next_cursor": None,
                },
            ),
        ]
    )
    rc, text, _opened, _clock = _connect(config_dir, transport)
    assert rc == cli.EXIT_OK
    assert "Access: Read & share (max TTL: 1h)" in text
    assert f"read+write | vaults: {vlt_id} | max share TTL: 1h | expires " in text

    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    rc_st, st_text, _err = _status(config_dir)
    assert rc_st == cli.EXIT_OK
    assert "Access: Read & share (max TTL: 1h)" in st_text
    assert f"read+write | vaults: {vlt_id} | max share TTL: 1h | expires " in st_text

    rc_json, payload, _err = _status(config_dir, as_json=True)
    assert rc_json == cli.EXIT_OK
    data = json.loads(payload)
    assert data["connected"] is True
    assert data["write"] is True
    assert data["can_share"] is True
    assert data["vault_ids"] == [vlt_id]
    assert data["tenant_wide"] is False
    assert data["max_share_ttl_seconds"] == 3600
    assert len(data["grants"]) == 1 and data["grants"][0]["vault_ids"] == [vlt_id]


def test_connect_waits_for_new_grant_when_existing_grant_is_already_live(config_dir, wired) -> None:
    """P0 fix 1: an already-live grant must NOT cause ``lop vault connect`` to
    exit immediately before the user approves a new grant in the browser."""

    vlt_rw = "vlt_" + "2" * 24
    existing_ro = _row(
        delegation_id="vdl_existing_ro",
        expires_at=_live_expiry(days=30),
        tenant_wide=True,
        vault_ids=[],
        write=False,
    )
    newly_approved_rw = _row(
        delegation_id="vdl_new_rw",
        expires_at=_live_expiry(days=7),
        tenant_wide=False,
        vault_ids=[vlt_rw],
        write=True,
        max_share_ttl_seconds=86_400,
    )
    transport = Transport(
        answers=[
            # Snapshot before browser opens sees existing_ro.
            (200, {"delegations": [existing_ro], "next_cursor": None}),
            # Poll 1 still sees only existing_ro -> MUST keep waiting!
            (200, {"delegations": [existing_ro], "next_cursor": None}),
            # Poll 2 sees both existing_ro and newly_approved_rw -> succeeds and caches both!
            (200, {"delegations": [existing_ro, newly_approved_rw], "next_cursor": None}),
        ]
    )
    rc, text, opened, clock = _connect(config_dir, transport)
    assert rc == cli.EXIT_OK
    assert len(opened) == 1
    assert clock.now == cli.POLL_SECONDS  # slept past poll 1 instead of exiting immediately
    assert "read+write" in text and vlt_rw in text and "max share TTL: 1d" in text
    assert "read | all console vaults" in text

    fp = keys.fingerprint_for_seed(SEED)
    cached = eligibility.read_grants(
        config_dir, tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fp
    )
    assert {g.delegation_id for g in cached} == {"vdl_existing_ro", "vdl_new_rw"}
    primary = eligibility.read_grant(
        config_dir, tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fp
    )
    assert primary is not None and primary.delegation_id == "vdl_new_rw"


def test_connect_tolerates_transient_snapshot_error_and_recovers(config_dir, wired) -> None:
    """Transient network/5xx error during pre-browser snapshot is caught cleanly."""

    fp = keys.fingerprint_for_seed(SEED)
    # Seed a previously cached grant so transient snapshot fallback still skips it.
    eligibility.write_grant(
        config_dir,
        eligibility.Grant(
            delegation_id="vdl_cached_old",
            expires_at=_live_expiry(days=10),
            tenant_id=TENANT,
            endpoint_id=ENDPOINT,
            key_fingerprint=fp,
            tenant_wide=True,
        ),
    )
    old_row = _row(delegation_id="vdl_cached_old", tenant_wide=True)
    new_row = _row(delegation_id="vdl_brand_new", vault_ids=["vlt_" + "3" * 24], write=True)
    transport = Transport(
        answers=[
            (500, {"code": "internal_error"}),  # transient snapshot error -> falls back to cache
            (200, {"delegations": [old_row], "next_cursor": None}),  # skipped (in cached ids)
            (200, {"delegations": [old_row, new_row], "next_cursor": None}),  # new grant arrives
        ]
    )
    rc, _text, opened, clock = _connect(config_dir, transport)
    assert rc == cli.EXIT_OK
    assert len(opened) == 1
    assert clock.now == cli.POLL_SECONDS


def test_connect_sync_refreshes_existing_grants_without_opening_browser(
    config_dir, wired, monkeypatch
) -> None:
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    vlt_id = "vlt_" + "4" * 24
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(
                            delegation_id="vdl_synced",
                            vault_ids=[vlt_id],
                            tenant_wide=False,
                            write=True,
                            max_share_ttl_seconds=86_400,
                        )
                    ],
                    "next_cursor": None,
                },
            )
        ]
    )
    rc, text, opened, clock = _connect(config_dir, transport, sync=True)
    assert rc == cli.EXIT_OK
    assert opened == []
    assert clock.now == 0.0
    assert vlt_id in text and "read+write" in text and "max share TTL: 1d" in text
    grant = eligibility.read_grant(
        config_dir,
        tenant_id=TENANT,
        endpoint_id=ENDPOINT,
        fingerprint=keys.fingerprint_for_seed(SEED),
    )
    assert grant is not None and grant.delegation_id == "vdl_synced"

    # Empty live delegations on --sync clears stale cache and exits non-zero.
    empty_transport = Transport(answers=[(200, {"delegations": [], "next_cursor": None})])
    rc_empty, _text_empty, opened_empty, _clock_empty = _connect(
        config_dir, empty_transport, sync=True
    )
    assert rc_empty == cli.EXIT_NOT_CONNECTED
    assert opened_empty == []
    assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()


def test_status_displays_all_live_grants_and_refreshes_from_route_29(
    config_dir, wired, monkeypatch
) -> None:
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    vlt_w = "vlt_" + "5" * 24
    vlt_r = "vlt_" + "6" * 24
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(
                            delegation_id="vdl_write",
                            expires_at=_live_expiry(days=14),
                            vault_ids=[vlt_w],
                            tenant_wide=False,
                            write=True,
                            max_share_ttl_seconds=86_400,
                        ),
                        _row(
                            delegation_id="vdl_read_tw",
                            expires_at=_live_expiry(days=7),
                            vault_ids=[],
                            tenant_wide=True,
                            write=False,
                        ),
                        _row(
                            delegation_id="vdl_read_scoped",
                            expires_at=_live_expiry(days=3),
                            vault_ids=[vlt_r],
                            tenant_wide=False,
                            write=False,
                        ),
                    ],
                    "next_cursor": None,
                },
            )
        ]
    )
    rc, text, err = _status(config_dir, client_factory=lambda _root: make_client(transport))
    assert rc == cli.EXIT_OK and err == ""
    assert "Grants:" in text
    assert f"read+write | vaults: {vlt_w} | max share TTL: 1d | expires " in text
    assert "read | all console vaults | expires " in text
    assert f"read | vaults: {vlt_r} | expires " in text
    # All 3 live grants were cached to disk by status refresh.
    cached = eligibility.read_grants(
        config_dir,
        tenant_id=TENANT,
        endpoint_id=ENDPOINT,
        fingerprint=keys.fingerprint_for_seed(SEED),
    )
    assert {g.delegation_id for g in cached} == {"vdl_write", "vdl_read_tw", "vdl_read_scoped"}


def test_format_grant_line_sanitizes_ansi_and_labels_empty_scope_as_no_vaults() -> None:
    """S-2 & reviewer minor regression: ANSI/OSC/newline/BiDi sequences are stripped
    from rendered grant lines, and unscoped empty vault_ids render as ``no vaults``."""

    fp = keys.fingerprint_for_seed(SEED)
    poisoned = eligibility.Grant(
        delegation_id="vdl_p",
        expires_at="2027-01-01\x1b[2J\x1b]0;pwn\x07\nForged",
        tenant_id=TENANT,
        endpoint_id=ENDPOINT,
        key_fingerprint=fp,
        vault_ids=("\x1b[31mvlt_abc\x1b[0m\nNextLine\u202e",),
        tenant_wide=False,
        write=True,
        max_share_ttl_seconds=3600,
    )
    rendered = cli._format_grant_line(poisoned)
    assert "\x1b" not in rendered
    assert "\n" not in rendered
    assert "\u202e" not in rendered
    assert "pwn" not in rendered

    empty_scope = eligibility.Grant(
        delegation_id="vdl_empty",
        expires_at="2999-01-01T00:00:00Z",
        tenant_id=TENANT,
        endpoint_id=ENDPOINT,
        key_fingerprint=fp,
        vault_ids=(),
        tenant_wide=False,
        write=False,
    )
    empty_line = cli._format_grant_line(empty_scope)
    assert "no vaults" in empty_line
    assert "shared vaults" not in empty_line


def test_status_suppresses_oserror_when_cache_dir_is_unwritable(
    config_dir, wired, monkeypatch
) -> None:
    """Reviewer minor regression: ``lop vault status`` still exits 0 and prints live
    grants if caching the refreshed grants raises OSError (e.g. read-only config dir)."""

    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)

    def read_only(*_args, **_kwargs):
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(eligibility, "write_grant", read_only)
    vlt_w = "vlt_" + "7" * 24
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(
                            delegation_id="vdl_ro_fs",
                            vault_ids=[vlt_w],
                            tenant_wide=False,
                            write=True,
                            max_share_ttl_seconds=3600,
                        )
                    ],
                    "next_cursor": None,
                },
            )
        ]
    )
    rc, text, err = _status(config_dir, client_factory=lambda _root: make_client(transport))
    assert rc == cli.EXIT_OK and err == ""
    assert vlt_w in text and "read+write" in text
