"""``lop vault enroll`` as one command, run for real: subprocess, loopback HTTP, own HOME.

One server on 127.0.0.1 plays Radient, the sign-in provider and Console. The driver
injects only what the CLI refuses to take from its environment (the trust anchor and the
provider URLs) and replaces ``webbrowser.open``, so no real browser can ever open.
"""

from __future__ import annotations

import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx
import pytest

from local_operator.providers.auth_store import AuthStore
from local_operator.vault_agent import cli, crypto, eligibility, enroll, keys, wire

from ._v21_harness import DLG_V2, EID_V2, NOW, VAULT_V2, VEI_V2, FixtureAuthority
from .test_agent_handoff import seal
from .test_eligibility import _native_status_body, _team_membership_answer
from .test_v21_enroll_and_cli import GOOGLE_SECRET, _enrol_config, _make_fake_jws

REPO = Path(__file__).parents[3]
SETUP, SYNC = cli.SETUP_PATH, cli.DELEGATE_SYNC_PATH
SETUP_URL = f"{cli.CONSOLE_ORIGIN}{SETUP}?eid={VEI_V2}"
DEVICES_URL = f"{cli.CONSOLE_ORIGIN}{cli.DEVICES_PATH}"
FINISH = "run `lop vault connect --sync` to finish"
PERSON = "-".join(("fixture", "person"))
WAIT_SECONDS = 25.0

_DRIVER = """
import sys, urllib.parse, urllib.request, webbrowser

base = sys.argv.pop(1)


def show(url, *_args, **_kwargs):
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    direct.open(base + "/__open?" + urllib.parse.urlencode({"url": url}), timeout=10).read()
    return True


webbrowser.open = webbrowser.open_new = webbrowser.open_new_tab = show
from local_operator.vault_agent import cli, enroll, trust
from tests.unit.vault_agent._v21_harness import FixtureAuthority

anchor = FixtureAuthority().anchor()
trust.TrustAnchor.default = classmethod(lambda cls: anchor)
enroll.build_google_profile = lambda **_kw: enroll.ProviderProfile(
    profile_id=enroll.GOOGLE_ENROL_PROFILE_ID,
    provider="google",
    client_id=enroll.DEFAULT_GOOGLE_CLIENT_ID,
    authorize_url=base + "/authorize",
    token_url=base + "/token",
    expected_issuers=enroll.GOOGLE_ISSUERS,
)
enroll.enroll_device.__kwdefaults__["poll_interval"] = 0.1
cli.APPROVAL_SETTLE_SECONDS = 0.1
from local_operator.cli import main

sys.argv[0] = "lop"
sys.exit(main())
"""


class World:
    """Radient, the sign-in provider, Console and the person, behind one loopback port."""

    def __init__(self, scratch: Path) -> None:
        self.auth = FixtureAuthority()
        self.home = scratch / "home"
        self.home.mkdir(exist_ok=True)
        self.opened: list[str] = []
        self.unknown: list[str] = []
        self.sign_ins = self.submissions = 0
        self.id_token = ""
        self.pk32 = b""
        self.intake: dict[str, Any] = {}
        self.receipts: list[str] = []
        self.activated = self.approved = False
        #: The current device. A second submission gets a new intake and endpoint id.
        self.intake_id, self.eid = VEI_V2, EID_V2
        #: The live endpoint: its epoch, and what a status question about it answers.
        self.epoch = 1
        self.refusal: tuple[int, str] | None = None
        self.poll_refusal: tuple[int, str] | None = None
        self.member = True
        self.nonce = ""
        #: What the person does when the browser shows a page.
        self.on_setup: Callable[[], None] = self.press_setup
        self.on_sync: Callable[[str], None] = self.send_once_allowed
        self._people: list[threading.Thread] = []
        world = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _handle(self) -> None:
                parts = urlsplit(self.path)
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                status, body = world.answer(parts.path, dict(parse_qsl(parts.query)), raw)
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _handle

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = enroll._LoopbackHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.base = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        for person in self._people:
            person.join(timeout=5)

    # -- the servers -------------------------------------------------------------

    def answer(self, path: str, query: dict[str, str], raw: bytes) -> tuple[int, Any]:
        now = int(time.time())
        if path == "/__open":
            self.opened.append(query["url"])
            person = threading.Thread(target=self._show, args=(query["url"],), daemon=True)
            self._people.append(person)
            person.start()
            return 200, {}
        if path == "/token":
            claims = {
                "iss": enroll.GOOGLE_ISSUERS[0],
                "sub": "fixture-subject",
                "aud": enroll.DEFAULT_GOOGLE_CLIENT_ID,
                "nonce": self.nonce,
                "exp": now + 3600,
            }
            self.id_token = _make_fake_jws(claims)
            return 200, {"id_token": self.id_token}
        route = path.removeprefix("/v1")
        if route == "/me/memberships":
            status, body = _team_membership_answer()
            return (status, body) if self.member else (200, {"result": {"memberships": []}})
        if route == "/vaults/status":
            return 200, _native_status_body()
        if route == "/vaults/agent/bootstrap":
            return 200, self.auth.make_bootstrap(
                valid_until=now + 3600, beacon_valid_until=now + 600
            )
        if route == "/vaults/agent/enrol/config":
            return 200, _enrol_config()
        body = json.loads(raw or b"{}")
        if route == "/vaults/agent/enrol":
            self.submissions += 1
            if self.submissions > 1:
                self.intake_id = f"vei_{self.submissions:032x}"
                self.eid = f"vep_{self.submissions:032x}"
                self.activated = self.approved = False
                self.epoch, self.refusal = 1, None
            self.pk32 = crypto.b64url_decode_strict(body["pk"])
            self.intake = self.auth.sign_intake_receipt(
                intake_id=self.intake_id,
                ch_id=crypto.b64url_decode_strict(body["ch"]),
                pk32=self.pk32,
                exp_unix=now + 900,
                authority_time=now,
            )
            return 200, self.intake
        if route == "/vaults/agent/enrol/status":
            assert body["intake_id"] == self.intake_id
            if self.poll_refusal is not None:
                return self.poll_refusal[0], {"code": self.poll_refusal[1]}
            assert crypto.b64url_decode_strict(body["pk"]) == self.pk32
            if not self.activated:
                return 200, {"status": "pending", "receipt": self.intake}
            return 200, {
                "status": "active",
                "receipt": self.auth.sign_endpoint_receipt(
                    eid=self.eid, pk32=self.pk32, authority_time=now
                ),
            }
        if route == "/vaults/agent/op-status":
            assert crypto.verify_ed25519_strict(
                self.pk32,
                wire.op_status_req_sig_message(op_id=body["op"], eid=self.eid, ts_unix=body["ts"]),
                crypto.b64url_decode_strict(body["sig"]),
            )
            if self.refusal is not None:
                return self.refusal[0], {"code": self.refusal[1]}
            return 200, self.auth.sign_op_status(
                op_id=body["op"], state="none", row_rev=0, authority_time=now
            )
        if route == "/vaults/agent/challenge":
            if not self.approved:
                return 403, {"code": "delegation_required"}
            return 200, self.auth.sign_challenge(
                op_kind="resolve", eid=self.eid, ae=self.epoch, exp_unix=now + 60
            )
        self.unknown.append(path)
        return 404, {}

    # -- the person --------------------------------------------------------------

    def _show(self, url: str) -> None:
        parts = urlsplit(url)
        if parts.path == "/authorize":
            query = dict(parse_qsl(parts.query))
            self.sign_ins += 1
            self.nonce = query["nonce"]
            back = urlencode({"code": "fixture-code", "state": query["state"]})
            httpx.get(f"{query['redirect_uri']}?{back}", trust_env=False)
        elif parts.path == SETUP:
            self.on_setup()
        elif parts.path == SYNC:
            assert dict(parse_qsl(parts.query)) == {"eid": self.eid}
            self.on_sync(parts.fragment)

    def press_setup(self) -> None:
        """The one button: activation first, access just after it."""
        self.activated = True
        time.sleep(0.3)
        self.approved = True

    def send_once_allowed(self, fragment: str) -> None:
        deadline = time.monotonic() + 10
        while not self.approved and time.monotonic() < deadline:
            time.sleep(0.05)
        self.send_access(fragment)

    def send_access(self, fragment: str) -> None:
        """Console's sync page: re-reads the approvals when the person presses Send."""
        request = json.loads(crypto.b64url_decode_strict(fragment.split("=", 1)[1]))
        assert crypto.verify_ed25519_strict(
            self.pk32,
            cli_handoff_bytes(request),
            crypto.b64url_decode_strict(request["sig"]),
        )
        now = int(time.time())
        row = {
            "id": DLG_V2,
            "eid": self.eid,
            "ae": 1,
            "tm_inc": 1,
            "fingerprint": wire.key_fingerprint(self.pk32),
            "vaults": [VAULT_V2],
            "write": True,
            "max_ttl": 600,
            "state": "active",
            "created_at": now,
            "expires_at": now + 3600,
        }
        receipt = seal(request, [row] if self.approved else [])
        self.receipts.append(receipt)
        origin = f"http://127.0.0.1:{request['port']}"
        httpx.post(
            f"{origin}/radient-vault/agent-connect",
            content=receipt,
            headers={"Origin": origin, "Content-Type": "application/jose"},
            trust_env=False,
        )

    # -- the terminal ------------------------------------------------------------

    def pages(self) -> list[str]:
        return [urlsplit(url).path for url in self.opened]

    def start(self, config_dir: Path, *argv: str) -> subprocess.Popen[str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("LOP_", "LOCAL_OPERATOR_", "RADIENT_", "SSH_", "PYTEST_"))
            and key != "CI"
        }
        env.update(
            HOME=str(self.home),
            PYTHONPATH=str(REPO),
            LOCAL_OPERATOR_CONFIG_DIR=str(config_dir),
            RADIENT_API_BASE_URL=f"{self.base}/v1",
            RADIENT_ORG_ALLOW_NONCANONICAL_BASE="1",
            BROWSER="fixture-browser",
            DISPLAY=":0",
            NO_PROXY="127.0.0.1",
            PYTHONUNBUFFERED="1",
        )
        return subprocess.Popen(
            [sys.executable, "-c", _DRIVER, self.base, "vault", *argv],
            cwd=self.home,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    def finish(self, process: subprocess.Popen[str]) -> tuple[int, str]:
        try:
            text, _ = process.communicate(timeout=WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            text, _ = process.communicate()
            raise AssertionError(
                f"the command never ended:\n{self.pages()} {self.unknown}\n{text}"
            ) from None
        # Whatever the outcome: no sign-in, provider or hand-off material in the terminal.
        for hidden in (self.id_token, GOOGLE_SECRET, PERSON, *self.receipts):
            assert not hidden or hidden not in text
        return process.returncode, text

    def run(self, config_dir: Path, *argv: str) -> tuple[int, str]:
        return self.finish(self.start(config_dir, *argv))

    def interrupt(self, config_dir: Path, *argv: str, when: Callable[[], bool]) -> tuple[int, str]:
        process = self.start(config_dir, *argv)
        deadline = time.monotonic() + WAIT_SECONDS
        while not when() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)  # Past the browser call, into the wait itself.
        process.send_signal(signal.SIGINT)
        return self.finish(process)


def cli_handoff_bytes(request: dict[str, Any]) -> bytes:
    from local_operator.vault_agent import handoff

    return handoff.signed_intent_bytes(request)


@pytest.fixture
def world(config_dir: Path, tmp_path: Path) -> Iterator[World]:
    store = AuthStore(config_dir / "auth.db", config_dir=config_dir)
    try:
        row: dict[str, Any] = {"type": "oauth", "account_id": "fixture-account"}
        row["access"] = PERSON
        row["expires"] = int(time.time() * 1000) + 3_600_000
        store.upsert_credential("radient", row)
    finally:
        store.close()
    running = World(tmp_path)
    yield running
    running.close()


def _cached(config_dir: Path) -> list[str]:
    data = eligibility._read_json(eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME)
    return [] if data is None else [row["delegation_id"] for row in data["grants"]]


# -- the whole setup ------------------------------------------------------------------


def test_one_command_ends_with_verified_access(config_dir: Path, world: World) -> None:
    code, text = world.run(config_dir, "enroll", "--label", "Laptop")
    assert code == 0, text
    assert world.pages() == ["/authorize", SETUP, SYNC]
    assert world.opened[1] == SETUP_URL
    assert SETUP_URL in text and DEVICES_URL in text
    grid = wire.fingerprint_grid(wire.key_fingerprint(world.pk32))
    assert all(text.count(line) == 2 for line in grid)  # Setup page, then sync page.
    assert "Verified read access to 1 vault." in text and "Vault setup is complete." in text
    assert urlsplit(world.opened[2]).fragment not in text
    assert _cached(config_dir) == [DLG_V2]
    assert enroll.read_pending(config_dir) is None

    # Asking again changes nothing: no page, no sign-in, no second device.
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and "already set up" in text, text
    assert (len(world.opened), world.sign_ins, world.submissions) == (3, 1, 1)


def test_slow_approval_is_picked_up_by_the_same_command(config_dir: Path, world: World) -> None:
    world.on_setup = lambda: setattr(world, "activated", True)

    def approve_then_send(fragment: str) -> None:
        time.sleep(2)
        world.approved = True
        world.send_access(fragment)

    world.on_sync = approve_then_send
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and "Vault setup is complete." in text, text


def test_no_approval_ends_with_one_next_step_that_works(config_dir: Path, world: World) -> None:
    world.on_setup = lambda: setattr(world, "activated", True)
    world.on_sync = lambda _fragment: None
    code, text = world.run(config_dir, "enroll", "--timeout", "3")
    assert code == 1 and text.count(FINISH) == 1, text
    assert "Vault setup is complete." not in text
    assert _cached(config_dir) == []

    world.approved, world.on_sync = True, world.send_access
    code, text = world.run(config_dir, "connect", "--sync")
    assert code == 0 and "Verified read access to 1 vault." in text, text
    assert world.submissions == 1 and _cached(config_dir) == [DLG_V2]


def test_sending_before_approving_ends_with_one_next_step(config_dir: Path, world: World) -> None:
    """Console offers "Send empty result" when nothing is approved; that is not access."""

    world.on_setup = lambda: setattr(world, "activated", True)
    world.on_sync = world.send_access
    code, text = world.run(config_dir, "enroll")
    assert code == 1 and text.count("lop vault connect --sync") == 1, text
    assert _cached(config_dir) == []


def test_console_signed_in_as_someone_else_enrolls_nothing(config_dir: Path, world: World) -> None:
    """The setup page refuses another account's device, so nothing is ever activated."""

    world.on_setup = lambda: None
    code, text = world.run(config_dir, "enroll", "--timeout", "2")
    assert code == 1 and "Run `lop vault enroll` again to continue" in text, text
    assert SYNC not in world.pages()
    assert eligibility.read_enrollment(config_dir) is None and _cached(config_dir) == []


def test_radient_account_outside_the_team_gets_no_sync_link(config_dir: Path, world: World) -> None:
    world.member = False
    code, text = world.run(config_dir, "enroll")
    assert code == 1 and text.count(FINISH) == 1, text
    assert SYNC not in world.pages() and _cached(config_dir) == []


def test_older_console_works_from_the_printed_devices_link(config_dir: Path, world: World) -> None:
    """No setup page: activate in Devices, approve from the sync page, reload it, send."""

    def dead_page() -> None:
        time.sleep(1)
        world.activated = True  # In Devices, from the printed link.

    def approve_then_send(fragment: str) -> None:
        world.approved = True
        world.send_access(fragment)

    world.on_setup, world.on_sync = dead_page, approve_then_send
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and DEVICES_URL in text, text
    assert _cached(config_dir) == [DLG_V2]


def test_interrupt_and_rerun_continue_with_the_same_device(config_dir: Path, world: World) -> None:
    # Stopped before activation; the person presses the button with nothing running.
    world.on_setup = lambda: None
    code, text = world.interrupt(config_dir, "enroll", when=lambda: SETUP in world.pages())
    assert code == 130 and "Run `lop vault enroll` again to continue" in text, text
    assert eligibility.read_enrollment(config_dir) is None

    # Not activated yet: the rerun shows the same link again.
    code, text = world.interrupt(config_dir, "enroll", when=lambda: world.pages().count(SETUP) == 2)
    assert code == 130 and SETUP_URL in text, text
    world.activated = True

    # The next one collects that device, and is stopped again while waiting for access.
    world.on_sync = lambda _fragment: None
    code, text = world.interrupt(config_dir, "enroll", when=lambda: SYNC in world.pages())
    assert code == 130 and text.count(FINISH) == 1, text
    assert "Continuing the enrollment you already started" in text
    enrolled = eligibility.read_enrollment(config_dir)
    assert enrolled is not None
    assert enrolled.key_fingerprint == wire.key_fingerprint(world.pk32)

    # The last run only syncs.
    world.approved, world.on_sync = True, world.send_access
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and "already enrolled" in text and "Vault setup is complete." in text, text
    assert (world.sign_ins, world.submissions) == (1, 1)
    assert world.pages() == ["/authorize", SETUP, SETUP, SYNC, SYNC]


# -- a device that was already enrolled --------------------------------------------------
#
# The Authority refuses a challenge with the same 403 whether the approval ended or the
# device did. World.approved=False is that 403 in every case below.


START_OVER = "run `lop vault disconnect`, then `lop vault enroll`."


def _set_up(config_dir: Path, world: World) -> None:
    code, text = world.run(config_dir, "enroll")
    assert code == 0, text
    world.approved = False


def _device(config_dir: Path) -> str | None:
    enrolled = eligibility.read_enrollment(config_dir)
    return None if enrolled is None else enrolled.eid


def test_a_revoked_device_is_enrolled_again_in_the_same_run(config_dir: Path, world: World) -> None:
    _set_up(config_dir, world)
    world.refusal = (403, "delegation_required")
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and "Vault setup is complete." in text, text
    assert text.count("no longer valid") == 1
    assert (world.sign_ins, world.submissions) == (2, 2)
    assert world.pages() == ["/authorize", SETUP, SYNC] * 2
    assert _device(config_dir) == world.eid != EID_V2


def test_a_signed_newer_epoch_enrolls_again_in_the_same_run(config_dir: Path, world: World) -> None:
    world.on_setup = lambda: setattr(world, "activated", True)
    world.on_sync = lambda _fragment: None
    assert world.run(config_dir, "enroll", "--timeout", "2")[0] == 1

    world.approved, world.epoch = True, 2
    world.on_setup, world.on_sync = world.press_setup, world.send_once_allowed
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and text.count("no longer valid") == 1, text
    assert world.submissions == 2 and _device(config_dir) == world.eid != EID_V2


def test_a_paused_and_resumed_device_ends_with_the_route_that_works(
    config_dir: Path, world: World
) -> None:
    """Active again, but its approvals are dead: only Console knows, and it sends nothing."""

    _set_up(config_dir, world)
    world.on_sync = lambda _fragment: None
    code, text = world.run(config_dir, "enroll", "--timeout", "2")
    assert code == 1 and text.rstrip().endswith(START_OVER), text
    assert world.submissions == 1

    world.on_sync = world.send_once_allowed
    assert world.run(config_dir, "disconnect")[0] == 0
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and world.submissions == 2, text


def test_an_ended_approval_on_a_live_device_never_enrolls_again(
    config_dir: Path, world: World
) -> None:
    _set_up(config_dir, world)

    def approve_then_send(fragment: str) -> None:
        world.approved = True
        world.send_access(fragment)

    world.on_sync = approve_then_send
    code, text = world.run(config_dir, "enroll")
    assert code == 0 and "already enrolled" in text and "no longer valid" not in text, text
    assert (world.sign_ins, world.submissions) == (1, 1)
    assert _device(config_dir) == EID_V2


@pytest.mark.parametrize("refusal", [(503, "vault_unavailable"), (403, "vault_no_access")])
def test_unclear_evidence_never_enrolls_again(
    config_dir: Path, world: World, refusal: tuple[int, str]
) -> None:
    _set_up(config_dir, world)
    world.refusal, world.on_sync = refusal, world.send_access  # An empty result.
    code, text = world.run(config_dir, "enroll")
    assert code == 1 and text.rstrip().endswith(START_OVER), text
    assert world.submissions == 1 and _device(config_dir) == EID_V2


def test_a_lasting_refusal_names_the_way_to_start_over(config_dir: Path, world: World) -> None:
    world.poll_refusal = (403, "vault_no_access")
    code, text = world.run(config_dir, "enroll")
    assert code == 1 and "run `lop vault disconnect` first to start over" in text, text


# -- the local record ----------------------------------------------------------------


def _pending(expires_at: int) -> enroll.PendingEnrollment:
    return enroll.PendingEnrollment(
        VEI_V2,
        keys.fingerprint_for_seed(FixtureAuthority().dev_seed),
        crypto.b64url_encode(b"c" * 32),
        "Laptop",
        "",
        expires_at,
    )


def test_pending_record_holds_no_key_and_dies_with_it(config_dir: Path) -> None:
    pending, seed = _pending(NOW + 600), FixtureAuthority().dev_seed
    enroll._remember_pending(config_dir, pending, seed)
    path = eligibility.vault_dir(config_dir) / enroll.PENDING_NAME
    assert path.stat().st_mode & 0o777 == 0o600
    assert seed.hex() not in path.read_text(encoding="utf-8")
    assert enroll.read_pending(config_dir) == pending
    # `lop vault disconnect` is the way to start over.
    eligibility.clear_device_access(config_dir)
    assert enroll.read_pending(config_dir) is None


def test_pending_record_for_another_key_is_ignored(config_dir: Path) -> None:
    enroll._remember_pending(config_dir, _pending(NOW + 600), bytes([9]) * 32)
    assert enroll.read_pending(config_dir) is None


def test_finishing_one_run_keeps_the_record_of_another(config_dir: Path) -> None:
    seed = FixtureAuthority().dev_seed
    first = _pending(NOW + 600)
    second = replace(first, intake_id="vei_" + "2" * 32)
    enroll._remember_pending(config_dir, first, seed)
    enroll._remember_pending(config_dir, second, seed)
    enroll.forget_pending(config_dir, first)
    assert keys.load_seed(first.intake_id, config_dir) is None
    assert enroll.read_pending(config_dir) == second


def test_activation_for_another_key_is_refused(config_dir: Path) -> None:
    auth = FixtureAuthority()
    pending = _pending(NOW + 600)
    enroll._remember_pending(config_dir, pending, auth.dev_seed)
    other = keys.public_key_from_seed(bytes([9]) * 32)

    class Client:
        def agent_bootstrap(self) -> Any:
            return auth.make_bootstrap()

        def agent_enrol_status(self, _payload: Any) -> Any:
            return {"status": "active", "receipt": auth.sign_endpoint_receipt(pk32=other)}

    client: Any = Client()
    with pytest.raises(enroll.EnrolError):
        enroll.enroll_device(
            config_dir,
            client=client,
            provider_profile=enroll.build_google_profile(),
            trust_anchor=auth.anchor(),
            headless_check=lambda: False,
            clock=lambda: float(NOW),
            pending=pending,
        )
    assert eligibility.read_enrollment(config_dir) is None
    assert keys.load_seed(EID_V2, config_dir) is None


def test_expired_pending_starts_over_and_names_the_old_key(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pending = _pending(NOW)
    enroll._remember_pending(config_dir, pending, FixtureAuthority().dev_seed)

    class Unreachable:
        def agent_bootstrap(self) -> Any:
            raise ConnectionError

    code = cli.enroll(
        config_dir,
        client_factory=lambda _root: Unreachable(),
        headless_check=lambda: False,
        clock=lambda: float(NOW + 1),
    )
    shown = capsys.readouterr().out
    assert code == cli.EXIT_NOT_CONNECTED
    assert "expired unfinished" in shown and "revoke it" in shown
    assert all(line in shown for line in wire.fingerprint_grid(pending.key_fingerprint))
    assert enroll.read_pending(config_dir) is None


@pytest.mark.parametrize("seed_saved", [False, True])
def test_a_run_stopped_while_saving_the_device_is_repaired(
    config_dir: Path, seed_saved: bool
) -> None:
    """Stopped after activation was seen but before the enrolment record was written."""

    auth = FixtureAuthority()
    pending = _pending(NOW + 600)
    enroll._remember_pending(config_dir, pending, auth.dev_seed)
    if seed_saved:
        keys.store_seed(EID_V2, auth.dev_seed, config_dir)

    class Client:
        def agent_bootstrap(self) -> Any:
            return auth.make_bootstrap()

        def agent_enrol_status(self, _payload: Any) -> Any:
            return {"status": "active", "receipt": auth.sign_endpoint_receipt(pk32=auth.dev_pk)}

    client: Any = Client()
    result = enroll.enroll_device(
        config_dir,
        client=client,
        provider_profile=enroll.build_google_profile(),
        trust_anchor=auth.anchor(),
        headless_check=lambda: False,
        clock=lambda: float(NOW),
        pending=pending,
    )
    assert result.enrollment.eid == EID_V2
    assert keys.load_seed(EID_V2, config_dir) == auth.dev_seed
    assert enroll.read_pending(config_dir) is None
