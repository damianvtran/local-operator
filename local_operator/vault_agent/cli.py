"""``lop vault connect|status|disconnect``: the person's side of agent access.

WHY A COMMAND AND NOT A TOOL VERB. Granting an agent access is a HUMAN act: the
person compares a fingerprint and approves with their own sign-in on a trusted
page (VAULT.md §4, §6.20). The agent never starts it; the ``secret`` tool tells
the agent to ask its person to run ``lop vault connect``.

``connect``:

1. Forces a refresh of the Team record and the Vault record (the gate,
   ``eligibility.py``). A closed gate prints the one sentence that names why
   (signed out, no Team plan, no Team Bridge, not approved, not available yet)
   and stops. In production today route 1 reports ``delegations_available:
   false``, so this prints "Agent access isn't available yet." and exits — the
   dark state, never an error loop.
2. Loads or creates the delegation key for the owner's endpoint.
3. Prints the key fingerprint as 4 lines of 4 groups, the same grouping the
   approval page shows, with the instruction to compare them.
4. Opens ``/dashboard/vaults/delegate?tenant=&ep=&pk=`` (VAULT.md §4: the link
   carries identifiers and the public key only, never a secret).
5. Reads route 29 every :data:`POLL_SECONDS` until a ``live`` row matches this
   endpoint and fingerprint exactly, caches it, and prints its expiry. A
   ``503`` stops the wait with the same "not available yet" sentence.

``disconnect`` deletes the key and forgets the grant, then points at the
console list: revocation is human-asserted, so the harness cannot revoke a
grant itself, and a grant without its key can never be used anyway.

The help is LISTED only when the gate is open (operator constraint: advertised
only with access), with the hide idiom ``hub_org.cli`` uses. Copy is keyed
(``cli.vault``/``cli.vault_help``); the fingerprint hex, ids and URLs are data.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import urlencode

from local_operator.i18n.keys import cli_vault as _v
from local_operator.i18n.keys import cli_vault_help as _vh

if TYPE_CHECKING:
    from local_operator.vault_agent.client import VaultClient
    from local_operator.vault_agent.eligibility import Gate, Grant
    from local_operator.vault_agent.native_grants import ReadEvidence

#: The console origin the person approves on. A constant, as the tunnel and
#: recovery surfaces spell theirs: the console is not configurable per machine,
#: and a configurable approval origin would be a phishing lever.
CONSOLE_ORIGIN = "https://console.radienthq.com"
DELEGATE_PATH = "/dashboard/vaults/delegate"
DELEGATE_SYNC_PATH = f"{DELEGATE_PATH}/sync"
AGENTS_PATH = "/dashboard/vaults/agents"
DEVICES_PATH = "/dashboard/vaults/devices"

#: Exact Agent Delegate v2.1 §A6.1 local-stop copy (device-only; never claims Authority pause).
LOCAL_STOP_PRIMARY = "This device has stopped sending Vault requests."
LOCAL_STOP_SECONDARY = (
    "This is a local stop on this device only — it does not pause or revoke "
    "the endpoint at the Authority. To pause or revoke this device at the "
    "Authority, open Devices in the Radient Console:"
)

#: Design §4.4: every 5 s for up to 10 min. A grant takes a person a minute or
#: two; polling faster buys nothing and spends the account's rate limit.
POLL_SECONDS = 5.0
DEFAULT_TIMEOUT_SECONDS = 600
#: Consecutive transient route-29 failures tolerated before giving up the wait.
MAX_POLL_ERRORS = 3

EXIT_OK = 0
EXIT_NOT_CONNECTED = 1
EXIT_INTERRUPTED = 130


def _t(msg: Any) -> str:
    return msg.envelope()["text"]


def _root() -> Path:
    from local_operator.paths import config_dir

    return Path(config_dir())


def _gate_open(root: Path) -> bool:
    from local_operator.vault_agent.eligibility import is_open

    try:
        return is_open(root)
    except Exception:  # noqa: BLE001 - parser construction never fails over the gate
        return False


def add_parser(subparsers: Any, *, parent_parser: Any, help_locale: str | None = None) -> None:
    """Register ``vault``; LISTED in help only when the cached gate is open."""

    def h(msg: Any) -> str:
        return msg.envelope(locale=help_locale)["text"] if help_locale else _t(msg)

    try:
        shown = _gate_open(_root())
    except Exception:  # noqa: BLE001
        shown = False
    # No ``help=`` hides a subparser row (``help=SUPPRESS`` would print the
    # sentinel); see ``resume-click`` in ``cli.py``.
    kwargs: dict[str, Any] = {"help": h(_vh.vault())} if shown else {}
    vault = subparsers.add_parser("vault", parents=[parent_parser], **kwargs)
    actions = vault.add_subparsers(dest="vault_command")
    connect_help = h(_v.sync_connect_help())
    connect = actions.add_parser(
        "connect", help=connect_help, description=connect_help, parents=[parent_parser]
    )
    connect.add_argument("--no-open", action="store_true", help=h(_v.sync_no_open_help()))
    connect.add_argument(
        "--sync",
        action="store_true",
        help=h(_v.sync_flag_help()),
    )
    connect.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=h(_v.sync_timeout_help()),
    )
    status = actions.add_parser("status", help=h(_vh.status()), parents=[parent_parser])
    status.add_argument("--json", action="store_true", help=h(_vh.json()))
    actions.add_parser("disconnect", help=h(_vh.disconnect()), parents=[parent_parser])

    # Agent Delegate v2.1: browser + RFC 8252 loopback + PKCE enrolment (zero bypass flags).
    enroll_parser = actions.add_parser(
        "enroll",
        help=(  # i18n: ignore v2.1 enroll subcommand help
            "Enroll this device with the Radient Vault Authority via browser sign-in"
        ),
        parents=[parent_parser],
    )
    enroll_parser.add_argument(
        "--provider",
        choices=("google", "microsoft"),
        default="google",
        help=(  # i18n: ignore v2.1 enroll provider flag help
            "OIDC identity provider for device enrolment (google or microsoft)"
        ),
    )
    enroll_parser.add_argument(
        "--microsoft-tenant",
        default=None,
        metavar="TENANT_GUID",
        help=(  # i18n: ignore v2.1 microsoft tenant flag help
            "Explicit Microsoft Entra tenant GUID (required for --provider microsoft)"
        ),
    )
    enroll_parser.add_argument(
        "--label",
        default=None,
        help=(  # i18n: ignore v2.1 device label flag help
            "Human-readable label for this device (UTF-8 NFC, max 40 chars / 160 bytes)"
        ),
    )
    enroll_parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=h(_vh.timeout()),
    )

    # Agent Delegate v2.1 §A6.1: device-only local stop (never claims Authority pause).
    actions.add_parser(
        "stop",
        help=(  # i18n: ignore v2.1 local stop subcommand help
            "Stop this device from sending Vault requests locally (does not pause at Authority)"
        ),
        parents=[parent_parser],
    )
    revoke_parser = actions.add_parser(
        "revoke",
        help=(  # i18n: ignore vault revoke subcommand help
            "Remove this computer, or a lost one, from Radient Vault"
        ),
        parents=[parent_parser],
    )
    revoke_parser.add_argument(
        "device",
        nargs="?",
        metavar="vep_...",
        help=(  # i18n: ignore vault revoke device id help
            "The device to remove; without it, this computer"
        ),
    )
    revoke_parser.add_argument(
        "--yes",
        action="store_true",
        help="Don't ask before removing another device",  # i18n: ignore vault revoke --yes help
    )
    pause_parser = actions.add_parser(
        "pause",
        help=(  # i18n: ignore v2.1 pause subcommand help
            "Stop sending Vault requests on this device (--local only; durable pause is in Console)"
        ),
        parents=[parent_parser],
    )
    pause_parser.add_argument(
        "--local",
        action="store_true",
        help=(  # i18n: ignore v2.1 pause --local flag help
            "Stop this device locally without claiming Authority pause"
        ),
    )


# -- shared pieces -----------------------------------------------------------------


def delegate_url(*, tenant_id: str, endpoint_id: str, public_key_b64url: str) -> str:
    """The console approval link. Identifiers and the public key, never a secret."""

    query = urlencode({"tenant": tenant_id, "ep": endpoint_id, "pk": public_key_b64url})
    return f"{CONSOLE_ORIGIN}{DELEGATE_PATH}?{query}"


def _local_time(stamp: str) -> str:
    """An RFC 3339 instant in the person's local time zone, unambiguous.

    A stamp without an offset is UTC per the contract (``parse_instant``), never
    this machine's local time.
    """

    from local_operator.vault_agent.eligibility import parse_instant

    when = parse_instant(stamp)
    if when is None:
        return stamp
    return when.astimezone().strftime("%Y-%m-%d %H:%M %Z").strip()


def _closed_reason(observation: Any) -> str:
    org = observation.tenant_name or observation.tenant_id or ""
    return {
        "signed_out": lambda: _t(_v.signed_out()),
        "not_team": lambda: _t(_v.not_team()),
        "enroll_required": lambda: "lop vault enroll",
        "no_endpoint": lambda: (
            f"{CONSOLE_ORIGIN}{DEVICES_PATH}"
            if (observation.endpoint_id or "").startswith("vep_")
            else _t(_v.no_endpoint())
        ),
        "not_eligible": lambda: _t(_v.not_eligible(org=org)),
        "paused": lambda: (  # i18n: ignore paused Team trial explanation matching Console wording
            f"Radient Vault is paused for {org} because its free Team trial ended. "
            "Existing vault items are kept and will unlock when an owner subscribes."
            if org
            else "Radient Vault is paused because this organization's free Team trial ended. "
            "Existing vault items are kept and will unlock when an owner subscribes."
        ),
        "frozen": lambda: _t(_v.frozen(org=org)),
        "disabled": lambda: _t(_v.disabled(org=org)),
        "not_approved": lambda: _t(_v.not_approved(org=org)),
        "unavailable": lambda: _t(_v.unavailable()),
    }.get(observation.state, lambda: _t(_v.error()))()


def _refresh(root: Path) -> Any:
    """Force both gate records; return the Vault observation."""

    from local_operator.hub_org import eligibility as hub
    from local_operator.vault_agent import eligibility

    hub.refresh(root, boundary="explicit", force=True)
    return eligibility.refresh(root, boundary="explicit", force=True)


def _bridge_status_features(root: Path, owner: Any) -> Any:
    """One owner-pinned ``/v1/messaging/status`` read for its ``features`` map.

    A CLI process has no status cache, and "is transfer sign-in needed" must
    come from the hub's own advertisement (absent: never prompt). Only the
    plain client read the session admission makes: no status discipline, so
    no default-on enrolment and no identity publish. Failure is ``None``.
    """

    import asyncio

    from local_operator.team_bridge.client import TeamBridgeClient

    try:
        client = TeamBridgeClient(config_dir=root, credential_id=owner.credential_id)
        payload = asyncio.run(client.status(expected_account_id=owner.account_id))
    except Exception:  # noqa: BLE001 - unknown is "unavailable", never a prompt
        return None
    return payload.get("features") if isinstance(payload, dict) else None


def _transfers_state(root: Path, *, local_stopped: bool) -> str:
    """``ready | signin_required | unavailable`` for ``status`` (never raises)."""

    if local_stopped:
        # Zero network/disk writes while locally stopped (MINOR-2), and a
        # stopped device sends nothing, transfers included.
        return "unavailable"
    from local_operator.vault_agent.transfer_runtime import transfer_setup_state

    return transfer_setup_state(root, features=lambda owner: _bridge_status_features(root, owner))


def _link(url: str, out: Any) -> str:
    """``url`` on its own line, as one OSC 8 hyperlink when that is safe.

    Unindented and alone on its line so the terminal's own URL detection sees
    the whole link however many rows it wraps to (an indent split the click
    target at the first row). OSC 8 only on a TTY whose emulator is known to
    render it (``terminals.is_hyperlinked``): piped into a file or a script,
    the escape would be noise, so the plain URL is the fallback.
    """

    from local_operator.terminals import is_hyperlinked

    isatty = getattr(out, "isatty", None)
    try:
        linked = bool(callable(isatty) and isatty()) and is_hyperlinked()
    except Exception:  # noqa: BLE001 - the plain URL is always correct
        linked = False
    return f"\x1b]8;;{url}\x1b\\{url}\x1b]8;;\x1b\\" if linked else url


def _print_title(org: str | None, *, out: Any) -> None:
    # The organization NAME only: a bare ``tnt_`` id is accurate but tells a
    # person nothing, so when no name is known the title stands alone.
    print(_t(_v.title(org=org) if org else _v.title_bare()), file=out)


def _print_key_block(
    *,
    org: str | None,
    endpoint_id: str,
    fingerprint: str,
    out: Any,
    held: bool = False,
    compare: bool = True,
    native_sync: bool = False,
) -> None:
    """The title, the endpoint row and the fingerprint, set apart for comparing.

    The two labels are the console's own ("Agent endpoint", "Key fingerprint")
    so the person matches the two screens at a glance. The instruction comes
    BEFORE the label (people read what to do, then compare), so "Key
    fingerprint:" sits directly over its value, and blank lines set the grid
    apart. Every row stays short of 60 cells, so nothing wraps mid-identifier.
    """

    from local_operator.vault_agent.wire import fingerprint_grid

    _print_title(org, out=out)
    print(_t(_v.endpoint_row(endpoint=endpoint_id)), file=out)
    # ``held``: the gate is closed, so the key exists but is not usable now.
    # ``compare``: only ``connect`` asks for the comparison; ``status`` reports.
    if compare and not held:
        print(_t(_v.sync_compare() if native_sync else _v.compare()), file=out)
        print(_t(_v.compare_stop()), file=out)
    print(_t(_v.fingerprint_held() if held else _v.fingerprint_label()), file=out)
    print(file=out)
    for line in fingerprint_grid(fingerprint):
        print(f"  {line}", file=out)
    print(file=out)


def _format_grant_line(grant: Any) -> str:
    """One scannable summary line per live grant: scope, vaults, max TTL, expiry."""

    from local_operator.ansi import sanitize_prompt_line
    from local_operator.vault_agent.share import format_ttl_short

    raw_vault_ids = tuple(
        clean
        for v in (getattr(grant, "vault_ids", ()) or ())
        if (clean := sanitize_prompt_line(str(v), limit=160))
    )
    write_enabled = (
        bool(getattr(grant, "write", False))
        and not bool(getattr(grant, "tenant_wide", False))
        and bool(raw_vault_ids)
    )
    scope = "read+write" if write_enabled else "read"
    if getattr(grant, "tenant_wide", False):
        vaults = "all console vaults"
    elif raw_vault_ids:
        vaults = f"vaults: {', '.join(raw_vault_ids)}"
    else:
        vaults = "no vaults"
    parts = [scope, vaults]
    if write_enabled:
        cap = format_ttl_short(getattr(grant, "max_share_ttl_seconds", 0))
        parts = [*parts, f"max share TTL: {cap}"]
    expiry = sanitize_prompt_line(_local_time(str(getattr(grant, "expires_at", ""))), limit=64)
    parts = [*parts, f"expires {expiry}"]
    return "  - " + sanitize_prompt_line(" | ".join(parts), limit=2000)


def _print_connected(grant: Any, *, out: Any, grants: list[Any] | None = None) -> None:
    # The state and the one fact that matters later lead the line.
    expires_at = grant if isinstance(grant, str) else grant.expires_at
    print(_t(_v.connected_until(until=_local_time(expires_at))), file=out)
    candidates = grants if grants is not None else ([] if isinstance(grant, str) else [grant])
    write_grant = next(
        (
            g
            for g in candidates
            if getattr(g, "write", False)
            and not getattr(g, "tenant_wide", False)
            and bool(getattr(g, "vault_ids", ()))
        ),
        None,
    )
    if write_grant is not None:
        from local_operator.vault_agent.share import format_ttl_short

        if write_grant.max_share_ttl_seconds > 0:
            cap = format_ttl_short(write_grant.max_share_ttl_seconds)
            print(  # i18n: ignore vault grant scope badge matching Console label
                f"Access: Read & share (max TTL: {cap})", file=out
            )
        else:
            print(  # i18n: ignore vault grant scope badge matching Console label
                "Access: Read & share", file=out
            )
    else:
        print(_t(_v.connected_scope()), file=out)
    if candidates:
        print("Grants:", file=out)  # i18n: ignore vault grant scope list heading
        for item in candidates:
            print(_format_grant_line(item), file=out)  # i18n: ignore vault grant scope row


def _terminal_poll_error(exc: Exception, gate: Any, *, root: Path | None = None) -> str | None:
    """Map non-retryable route-29 failures to their operator message, else ``None``."""

    status = getattr(exc, "status_code", None)
    code = getattr(exc, "code", None)
    if status == 503 or code == "vault_unavailable":
        # The dark gate or an outage: one sentence, no loop.
        return _t(_v.unavailable())
    if status == 401:
        # A refused sign-in, not a membership problem: naming the
        # membership would send the person to an admin for nothing.
        return _t(_v.signed_out())
    if code == "team_trial_ended":
        from local_operator.vault_agent import eligibility

        if root is not None:
            eligibility.close(root, reason=code)
        return _closed_reason(
            eligibility.Observation(
                state="paused",
                tenant_id=getattr(gate, "tenant_id", None),
                tenant_name=getattr(gate, "tenant_name", None),
            )
        )
    if status == 403 and code in ("org_mfa_enrollment_required", "org_mfa_reauth_required"):
        from local_operator.providers.auth_cli import org_mfa_cli_guidance
        from local_operator.providers.oauth.callback_server import (
            extract_org_mfa_org_name,
            sanitize_org_name,
        )

        # Hybrid org-MFA 403: do NOT misreport as "no Vault access"; instruct
        # ``lop login radient`` directly so the operator sets up / completes MFA.
        clean_org = extract_org_mfa_org_name(getattr(exc, "details", None)) or sanitize_org_name(
            getattr(gate, "tenant_name", None)
        )
        return org_mfa_cli_guidance(code, org_name=clean_org)
    if code == "vault_no_access" or status == 403:
        org = gate.tenant_name or gate.tenant_id
        return _t(_v.no_access(org=org))
    return None


def _waiting(timeout: int, *, native_sync: bool = False) -> str:
    # Rounded UP: "up to 1 minute" for a 90 s wait would be a promise the wait
    # does not keep.
    if timeout < 60:
        waiting_seconds = _v.sync_waiting_seconds if native_sync else _v.waiting_seconds
        return _t(waiting_seconds(seconds=max(1, timeout)))
    waiting_minutes = _v.sync_waiting if native_sync else _v.waiting
    return _t(waiting_minutes(minutes=math.ceil(timeout / 60)))


# -- verbs -------------------------------------------------------------------------


def _confirm_native_scopes(
    root: Path,
    gate: Gate,
    candidates: list[Grant],
    seed: bytes,
    client_factory: Callable[[Path], VaultClient | None],
) -> tuple[list[Grant], str, ReadEvidence | None]:
    """One signed bootstrap; only the bounded, supplied (delegation, vault) pairs."""
    from local_operator.vault_agent import eligibility
    from local_operator.vault_agent.native_grants import ReadEvidence
    from local_operator.vault_agent.resolve import (
        NativeChallengeEpochMismatch,
        NativeScopeDenied,
        native_resolve_bootstrap,
        native_resolve_challenge,
    )

    limit = eligibility.NATIVE_GRANT_LIMIT
    if not 1 <= len(candidates) <= limit or any(
        not 1 <= len(g.vault_ids) <= limit or len(set(g.vault_ids)) != len(g.vault_ids)
        for g in candidates
    ):
        return [], "unknown", None
    try:
        client = client_factory(root)
        if client is None or eligibility.gate(root) != gate:
            return [], "unknown", None
        admission = native_resolve_bootstrap(root, client)
        proof = {}
        for grant in candidates:
            for vault_id in grant.vault_ids:
                if eligibility.gate(root) != gate:
                    return [], "unknown", None
                if eligibility.grant_expired(grant):
                    break
                try:
                    _, challenge = native_resolve_challenge(
                        root,
                        gate=gate,
                        grant=grant,
                        seed=seed,
                        client=client,
                        vault_id=vault_id,
                        admission=admission,
                    )
                except NativeScopeDenied:
                    # This 403 also means a transient creator-standing failure;
                    # it does not remove any locally retained pair.
                    continue
                bundle = challenge.bootstrap
                cert = bundle.cert_for("resolve-op", challenge.kid)
                proof[grant.delegation_id, vault_id] = (
                    int(time.time()),
                    min(
                        challenge.exp_unix,
                        cert.valid_until,
                        bundle.krl.valid_until,
                        bundle.floor.valid_until,
                    ),
                )
        if eligibility.gate(root) != gate:
            return [], "unknown", None
        evidence = ReadEvidence(admission[1], proof)
        verified = evidence.verified(candidates, now=time.time())
        return verified, "open" if verified else "unknown", evidence
    except NativeChallengeEpochMismatch:
        return [], "enroll_required", None
    except Exception:  # noqa: BLE001 - no valid Authority evidence is not a positive probe
        return [], "unknown", None


def _print_native_verified(grants: list[Grant], *, out: Any) -> None:
    scope_count = len({scope for grant in grants for scope in grant.vault_ids})
    print(_t(_v.sync_verified(count=scope_count)), file=out)


def _native_epoch_message() -> str:
    from local_operator.vault_agent.handoff import SYNC_COMMAND

    return _t(_v.sync_epoch_changed(enroll="lop vault enroll", connect=SYNC_COMMAND))


def _connect_native(
    root: Path,
    gate: Gate,
    *,
    revision: int,
    open_browser: bool,
    timeout: int,
    out: Any,
    err: Any,
    opener: Callable[[str], Any] | None,
    client_factory: Callable[[Path], VaultClient | None],
) -> int:
    from local_operator.vault_agent import eligibility, handoff, keys, native_grants

    command = handoff.SYNC_COMMAND
    try:
        seed = keys.load_seed(gate.endpoint_id, root)
    except Exception:  # noqa: BLE001 - damaged row or store failure
        print(_t(_v.sync_key_unreadable(command="lop vault enroll")), file=err)
        return EXIT_NOT_CONNECTED
    if seed is None or keys.fingerprint_for_seed(seed) != gate.key_fingerprint:
        print(_t(_v.sync_key_unreadable(command="lop vault enroll")), file=err)
        return EXIT_NOT_CONNECTED
    try:
        with handoff.AgentHandoff(gate, seed, mode="sync", timeout=timeout) as pending:
            _print_key_block(
                org=gate.tenant_name,
                endpoint_id=gate.endpoint_id,
                fingerprint=gate.key_fingerprint,
                out=out,
                native_sync=True,
            )
            query = urlencode({"eid": gate.endpoint_id})
            url = f"{CONSOLE_ORIGIN}{DELEGATE_SYNC_PATH}?{query}{pending.fragment}"
            opened = False
            if open_browser:
                if opener is None:
                    import webbrowser

                    opener = webbrowser.open
                with contextlib.suppress(
                    Exception
                ):  # browser refusal leaves the printed link usable
                    opened = bool(opener(url))
            print(_t(_v.sync_opening() if opened else _v.sync_open_manually()), file=out)
            # The manually opened path needs the one-time URL; don't otherwise put it in output.
            if not opened:
                print(_link(url, out), file=out, flush=True)
            print(
                _waiting(min(timeout, handoff.MAX_INTENT_SECONDS), native_sync=True),
                file=out,
                flush=True,
            )
            candidates = pending.wait()
    except KeyboardInterrupt:
        print(_t(_v.sync_interrupted()), file=err)
        return EXIT_INTERRUPTED
    except (OSError, ValueError):
        print(_t(_v.error()), file=err)
        return EXIT_NOT_CONNECTED
    if candidates is None:
        print(_t(_v.sync_timeout(command=command)), file=err)
        return EXIT_NOT_CONNECTED
    if eligibility.gate(root) != gate:
        print(_t(_v.sync_unverified(command=command)), file=err)
        return EXIT_NOT_CONNECTED
    if not candidates:
        # The browser snapshot is evidence of what it sent, not a revoke signal.
        # An empty snapshot and a missing reply both preserve independent candidates.
        print(_t(_v.sync_empty(command=command)), file=err)
        return EXIT_NOT_CONNECTED
    verified, state, proof = _confirm_native_scopes(root, gate, candidates, seed, client_factory)
    if not verified or proof is None:
        print(
            (
                _native_epoch_message()
                if state == "enroll_required"
                else _t(_v.sync_unverified(command=command))
            ),
            file=err,
        )
        return EXIT_NOT_CONNECTED
    try:
        committed = native_grants.commit(root, gate, revision, candidates, proof)
    except OSError:
        print(_t(_v.sync_store_error()), file=err)
        return EXIT_NOT_CONNECTED
    if not committed:
        print(_t(_v.sync_unverified(command=command)), file=err)
        return EXIT_NOT_CONNECTED
    _print_native_verified(committed, out=out)
    return EXIT_OK


def connect(
    root: Path,
    *,
    open_browser: bool = True,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    sync: bool = False,
    out: Any = None,
    err: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    opener: Callable[[str], Any] | None = None,
    client_factory: Callable[[Path], Any] | None = None,
) -> int:
    """Refusals, timeouts and errors go to ``err`` (stderr), as ``hub_org`` and
    the tunnel CLI do; the key block, the link and success go to ``out``."""

    from local_operator.vault_agent import eligibility, keys, wire
    from local_operator.vault_agent.resolve import default_client_factory, pick_up_all

    out = out or sys.stdout
    err = err or sys.stderr
    if eligibility.is_locally_stopped(root):
        # Zero network/disk writes while locally stopped (MINOR-2).
        print(LOCAL_STOP_PRIMARY, file=err)  # i18n: ignore v2.1 §A6.1 local-stop copy
        print(  # i18n: ignore v2.1 local-stop connect guidance
            "Run `lop vault enroll` to re-enable this device before connecting.",
            file=err,
        )
        return EXIT_NOT_CONNECTED
    try:
        revision = eligibility.grant_cache_revision(root)
    except OSError:
        print(_t(_v.error()), file=err)
        return EXIT_NOT_CONNECTED
    observation = _refresh(root)
    gate = eligibility.gate(root)
    if gate is None:
        print(_closed_reason(observation), file=err)
        return EXIT_NOT_CONNECTED
    if gate.is_gen2:
        return _connect_native(
            root,
            gate,
            revision=revision,
            open_browser=open_browser,
            timeout=timeout,
            out=out,
            err=err,
            opener=opener,
            client_factory=client_factory or default_client_factory,
        )

    expected_ae = None
    min_gen = 1
    if sync:
        try:
            seed = keys.load_seed(gate.endpoint_id, root)
        except Exception:  # noqa: BLE001 - damaged row or store failure
            print(_t(_v.key_unreadable()), file=err)
            return EXIT_NOT_CONNECTED
        if seed is None:
            print(_t(_v.status_no_key()), file=err)
            return EXIT_NOT_CONNECTED
        fingerprint = keys.fingerprint_for_seed(seed)
        try:
            client = (client_factory or default_client_factory)(root)
        except Exception:  # noqa: BLE001 - an unreadable sign-in reads as signed out
            client = None
        if client is None:
            print(_t(_v.signed_out()), file=err)
            return EXIT_NOT_CONNECTED
        try:
            grants = pick_up_all(
                client,
                tenant_id=gate.tenant_id,
                endpoint_id=gate.endpoint_id,
                fingerprint=fingerprint,
                expected_ae=expected_ae,
                min_generation=min_gen,
            )
        except Exception as exc:  # noqa: BLE001 - classified
            terminal = _terminal_poll_error(exc, gate, root=root)
            print(terminal or _t(_v.error()), file=err)
            return EXIT_NOT_CONNECTED
        if not grants:
            eligibility.clear_grant(root, expected_revision=revision)
            print(_t(_v.status_not_connected()), file=err)
            return EXIT_NOT_CONNECTED
        if not eligibility.write_grant(root, grants[0], grants=grants, expected_revision=revision):
            print(_t(_v.error()), file=err)
            return EXIT_NOT_CONNECTED
        _print_connected(grants[0], grants=grants, out=out)
        return EXIT_OK

    try:
        seed, _created = keys.load_or_create_seed(gate.endpoint_id, root)
    except Exception:  # noqa: BLE001 - a damaged row or store failure: a remedy, not a traceback
        print(_t(_v.key_unreadable()), file=err)
        return EXIT_NOT_CONNECTED
    public_key = keys.public_key_from_seed(seed)
    fingerprint = wire.key_fingerprint(public_key)

    try:
        client = (client_factory or default_client_factory)(root)
    except Exception:  # noqa: BLE001 - an unreadable sign-in reads as signed out
        client = None
    if client is None:
        print(_t(_v.signed_out()), file=err)
        return EXIT_NOT_CONNECTED

    # Snapshot already-live delegation IDs BEFORE opening the browser so an
    # existing grant (e.g. read-only access) never causes ``connect`` to exit
    # immediately when the user is adding a new or wider grant.
    existing_ids: set[str]
    try:
        existing_grants = pick_up_all(
            client,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
            expected_ae=expected_ae,
            min_generation=min_gen,
        )
        existing_ids = {g.delegation_id for g in existing_grants}
    except Exception as exc:  # noqa: BLE001 - terminal errors stop; transient falls back
        terminal = _terminal_poll_error(exc, gate, root=root)
        if terminal is not None:
            print(terminal, file=err)
            return EXIT_NOT_CONNECTED
        cached_existing = eligibility.read_grants(
            root,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
            expected_ae=expected_ae,
            min_generation=min_gen,
        )
        existing_ids = {g.delegation_id for g in cached_existing}

    _print_key_block(
        org=gate.tenant_name,
        endpoint_id=gate.endpoint_id,
        fingerprint=fingerprint,
        out=out,
    )
    url = delegate_url(
        tenant_id=gate.tenant_id,
        endpoint_id=gate.endpoint_id,
        public_key_b64url=wire.b64url(public_key),
    )
    opened = False
    if open_browser:
        if opener is None:
            import webbrowser

            opener = webbrowser.open
        try:
            opened = bool(opener(url))
        except Exception:  # noqa: BLE001 - the printed link is the fallback
            opened = False
    print(_t(_v.opening() if opened else _v.open_manually()), file=out)
    print(_link(url, out), file=out)

    print(_waiting(timeout), file=out, flush=True)
    deadline = clock() + max(0, timeout)
    errors = 0
    try:
        while True:
            try:
                grants = pick_up_all(
                    client,
                    tenant_id=gate.tenant_id,
                    endpoint_id=gate.endpoint_id,
                    fingerprint=fingerprint,
                    expected_ae=expected_ae,
                    min_generation=min_gen,
                )
                new_grants = [g for g in grants if g.delegation_id not in existing_ids]
                grant = new_grants[0] if new_grants else None
                errors = 0
            except Exception as exc:  # noqa: BLE001 - classified
                terminal = _terminal_poll_error(exc, gate, root=root)
                if terminal is not None:
                    print(terminal, file=err)
                    return EXIT_NOT_CONNECTED
                errors += 1
                if errors >= MAX_POLL_ERRORS:
                    print(_t(_v.error()), file=err)
                    return EXIT_NOT_CONNECTED
                grants = []
                grant = None
            if grant is not None:
                if not eligibility.write_grant(
                    root, grant, grants=grants, expected_revision=revision
                ):
                    print(_t(_v.error()), file=err)
                    return EXIT_NOT_CONNECTED
                _print_connected(grant, grants=grants, out=out)
                return EXIT_OK
            if clock() >= deadline:
                print(_t(_v.timed_out()), file=err)
                return EXIT_NOT_CONNECTED
            sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print(_t(_v.interrupted()), file=err)
        return EXIT_INTERRUPTED


def status(
    root: Path,
    *,
    as_json: bool = False,
    out: Any = None,
    err: Any = None,
    client_factory: Callable[[Path], Any] | None = None,
) -> int:
    """Report, never act: exit 0 in every state, as ``lop tunnel status`` does.

    A script reads ``connected`` from ``--json`` instead of an exit code: it is
    true only when the gate is open AND a matching unexpired grant is cached.
    Gen 2 additionally verifies a current Authority admission challenge before
    either output may say connected. A CLOSED gate never
    says "Connected" (a cached grant the closed gate will not let
    ``vault_resolve`` use is not access) and never advises ``connect``, which
    would only refuse on the reason printed; that reason is the LAST line, the
    one people act on.
    """

    from local_operator.team_bridge.store import Store
    from local_operator.vault_agent import eligibility, keys
    from local_operator.vault_agent.handoff import SYNC_COMMAND
    from local_operator.vault_agent.resolve import default_client_factory, pick_up_all

    out = out or sys.stdout
    err = err or sys.stderr
    local_stopped = eligibility.is_locally_stopped(root)
    enr = eligibility.read_enrollment(root, check_hwm=False)
    revision = None
    if local_stopped:
        # Zero network/disk writes while locally stopped (MINOR-2).
        observation = eligibility.Observation(state="local_stopped")
        gate = None
    else:
        with contextlib.suppress(OSError):
            revision = eligibility.grant_cache_revision(root)
        observation = _refresh(root)
        gate = eligibility.gate(root)
    # Independent of the Vault gate: transfers ride Team Bridge plus a device
    # made by a fresh Radient sign-in, never by `lop vault enroll`.
    transfers = _transfers_state(root, local_stopped=local_stopped)
    owner: Any | None = gate
    if owner is None and enr is not None:
        owner = type("_EnrOwner", (), {"tenant_id": enr.tenant_id, "endpoint_id": enr.eid})()
    if owner is None:
        owner = Store(root).active_owner_readonly()
    unreadable = False
    try:
        seed = keys.load_seed(owner.endpoint_id, root) if owner is not None else None
    except Exception:  # noqa: BLE001 - a damaged row or store failure: a remedy, not a traceback
        seed, unreadable = None, True
    fingerprint = keys.fingerprint_for_seed(seed) if seed is not None else None
    grant: eligibility.Grant | None = None
    grants: list[eligibility.Grant] = []
    native_state: str | None = None
    native = gate is not None and gate.is_gen2
    if gate is not None and native:
        if seed is None or fingerprint != gate.key_fingerprint:
            unreadable = True
            native_state = "unknown"
        else:
            from local_operator.vault_agent import native_grants

            cached = native_grants.read_views(root, gate).primary
            native_state = "awaiting_sync"
            if cached:
                grants, native_state, _ = _confirm_native_scopes(
                    root, gate, cached, seed, client_factory or default_client_factory
                )
                grant = grants[0] if grants else None
    elif gate is not None and owner is not None and fingerprint is not None:
        expected_ae = None
        min_gen = 1
        # Best-effort live route-29 sync so ``lop vault status`` refreshes the
        # cached multi-grant set without requiring a new delegation; degrades
        # cleanly to cached grants when offline or signed out.
        refreshed: list[eligibility.Grant] | None = None
        try:
            client = (client_factory or default_client_factory)(root)
        except Exception:  # noqa: BLE001
            client = None
        if client is not None:
            try:
                refreshed = pick_up_all(
                    client,
                    tenant_id=owner.tenant_id,
                    endpoint_id=owner.endpoint_id,
                    fingerprint=fingerprint,
                    expected_ae=expected_ae,
                    min_generation=min_gen,
                )
            except Exception:  # noqa: BLE001 - status never fails over route-29 outage
                refreshed = None
        if refreshed is not None and revision is not None:
            if refreshed:
                with contextlib.suppress(OSError):
                    if not eligibility.write_grant(
                        root, refreshed[0], grants=refreshed, expected_revision=revision
                    ):
                        refreshed = None
            else:
                eligibility.clear_grant(root, expected_revision=revision)
        if refreshed is not None:
            grants = refreshed
            grant = refreshed[0] if refreshed else None
        else:
            grants = eligibility.read_grants(
                root,
                tenant_id=owner.tenant_id,
                endpoint_id=owner.endpoint_id,
                fingerprint=fingerprint,
                expected_ae=expected_ae,
                min_generation=min_gen,
            )
            grant = eligibility.read_grant(
                root,
                tenant_id=owner.tenant_id,
                endpoint_id=owner.endpoint_id,
                fingerprint=fingerprint,
                expected_ae=expected_ae,
                min_generation=min_gen,
            )
            if grant is None and grants:
                grant = grants[0]
    org = getattr(gate, "tenant_name", None) or observation.tenant_name
    if as_json:
        payload: dict[str, Any] = {
            "available": gate is not None and native_state != "enroll_required",
            "connected": grant is not None,
            "local_stopped": local_stopped,
            "state": (
                "local_stopped"
                if local_stopped
                else (native_state or ("open" if gate is not None else observation.state))
            ),
            "tenant_id": getattr(owner, "tenant_id", None),
            "endpoint_id": getattr(owner, "endpoint_id", None),
            "key_fingerprint": fingerprint,
            "delegation_id": grant.delegation_id if grant else None,
            # Native read admission neither verifies the declared grant expiry
            # nor proves the write flag or a share TTL. Don't publish them as evidence.
            "expires_at": grant.expires_at if grant and not native else None,
            "write": grant.write if grant and not native else None,
            "vault_ids": list(grant.vault_ids) if grant else None,
            "tenant_wide": grant.tenant_wide if grant else None,
            "max_share_ttl_seconds": grant.max_share_ttl_seconds if grant and not native else None,
            "can_share": not native
            and any(g.write and not g.tenant_wide and bool(g.vault_ids) for g in grants),
            "grants": [
                {
                    "delegation_id": g.delegation_id,
                    "expires_at": g.expires_at if not native else None,
                    "write": g.write if not native else None,
                    "vault_ids": list(g.vault_ids),
                    "tenant_wide": g.tenant_wide,
                    "max_share_ttl_seconds": g.max_share_ttl_seconds if not native else None,
                }
                for g in grants
            ],
        }
        if enr is not None:
            payload["eid"] = enr.eid
            payload["ae"] = enr.ae
            payload["row_rev"] = enr.row_rev
            payload["generation"] = enr.generation
            payload["endpoint_state"] = enr.state
            payload["claimed_bridge_hint"] = enr.claimed_bridge_hint or None
        payload["transfers"] = {"ready": transfers == "ready", "state": transfers}
        print(json.dumps(payload, indent=2), file=out)
        return EXIT_OK
    if transfers == "signin_required":
        # First, on its own line: the rest of this output is about Vault access
        # (whose own remedy, e.g. `lop vault enroll`, does NOT enable transfers).
        print(_t(_v.status_transfers_signin(command="lop login radient")), file=out)
    if unreadable:
        message = (
            _v.sync_key_unreadable(command="lop vault enroll")
            if native or enr is not None
            else _v.key_unreadable()
        )
        print(_t(message), file=err)
        return EXIT_OK
    if local_stopped:
        print(LOCAL_STOP_PRIMARY, file=out)  # i18n: ignore v2.1 §A6.1 local-stop copy
        print(LOCAL_STOP_SECONDARY, file=out)  # i18n: ignore v2.1 §A6.1 local-stop copy
        print(_link(f"{CONSOLE_ORIGIN}{DEVICES_PATH}", out), file=out)
        return EXIT_OK
    if gate is None:
        if owner is not None and fingerprint is not None:
            _print_key_block(
                org=org, endpoint_id=owner.endpoint_id, fingerprint=fingerprint, out=out, held=True
            )
        print(_closed_reason(observation), file=out)
        return EXIT_OK
    if fingerprint is None:
        _print_title(org, out=out)
        print(_t(_v.status_no_key()), file=out)
        return EXIT_OK
    _print_key_block(
        org=org, endpoint_id=gate.endpoint_id, fingerprint=fingerprint, out=out, compare=False
    )
    if native:
        if grants:
            _print_native_verified(grants, out=out)
        elif native_state == "enroll_required":
            print(_native_epoch_message(), file=out)
        elif native_state == "awaiting_sync":
            print(_t(_v.sync_approval_required(command=SYNC_COMMAND)), file=out)
            print(
                _link(
                    f"{CONSOLE_ORIGIN}{DELEGATE_PATH}?{urlencode({'eid': gate.endpoint_id})}", out
                ),
                file=out,
            )
        else:
            print(_t(_v.sync_unverified(command=SYNC_COMMAND)), file=out)
    elif grant is not None:
        _print_connected(grant, grants=grants, out=out)
    else:
        print(_t(_v.status_not_connected()), file=out)
    return EXIT_OK


def disconnect(root: Path, *, out: Any = None, err: Any = None) -> int:
    """Delete EVERY delegation key on this machine and forget the cached grant.

    Every key, not the current endpoint's: an earlier enrolment's key is
    otherwise unremovable (``keys.delete_all_seeds``). Report its count only
    when erasure completes, separately from the local cleanup outcome.
    """

    from local_operator.vault_agent import eligibility

    out = out or sys.stdout
    err = err or sys.stderr
    try:
        removed = eligibility.clear_device_access(root)
    except Exception as exc:  # noqa: BLE001 - report the outcome, not raw store/trust details
        # Erasure itself may fail after deleting some keys. A completed erase
        # still has a known count when local cleanup fails afterwards.
        removed_on_error = (
            exc.removed if isinstance(exc, eligibility._DeviceAccessCleanupError) else None
        )
        message = _v.disconnect_incomplete(
            result="keys" if removed_on_error is None else "cleanup", count=removed_on_error or 0
        )
        stream, code = err, EXIT_NOT_CONNECTED
    else:
        message = _v.disconnected(count=removed) if removed else _v.nothing_to_remove()
        stream, code = out, EXIT_OK
    print(_t(message), file=stream)
    print(_t(_v.revoke_hint()), file=stream)
    print(_link(f"{CONSOLE_ORIGIN}{AGENTS_PATH}", stream), file=stream)
    return code


def stop_local(root: Path, *, out: Any = None, err: Any = None) -> int:
    """Device-only local stop (Annex §A6.1): writes nothing to the Authority."""

    from local_operator.vault_agent import eligibility

    out = out or sys.stdout
    eligibility.set_local_stop(root, True)
    print(LOCAL_STOP_PRIMARY, file=out)  # i18n: ignore v2.1 §A6.1 local-stop copy
    print(LOCAL_STOP_SECONDARY, file=out)  # i18n: ignore v2.1 §A6.1 local-stop copy
    print(_link(f"{CONSOLE_ORIGIN}{DEVICES_PATH}", out), file=out)
    return EXIT_OK


def pause(root: Path, *, local: bool = False, out: Any = None, err: Any = None) -> int:
    """Local-only pause (``--local``); refuses durable pause from the device CLI."""

    err = err or sys.stderr
    if local:
        return stop_local(root, out=out, err=err)
    print(  # i18n: ignore v2.1 durable pause refusal copy
        "Durable Authority pause cannot be triggered from this device. "
        "Pass `--local` (or run `lop vault stop`) to stop this device locally, "
        f"or pause the endpoint in Console Devices: {CONSOLE_ORIGIN}{DEVICES_PATH}",
        file=err,
    )
    return EXIT_NOT_CONNECTED


def _revoke_teams(root: Path, enrollment: Any) -> list[str]:
    """The Teams the device may be in, likeliest first: the id alone doesn't say."""

    from local_operator.hub_org.eligibility import eligible_orgs
    from local_operator.vault_agent import eligibility

    owner = eligibility._owner(root)
    teams = [enrollment.tenant_id] if enrollment is not None else []
    teams += [owner.tenant_id] if owner is not None else []
    return list(dict.fromkeys([*teams, *(org.tenant_id for org in eligible_orgs(root))]))


def revoke(
    root: Path,
    device: str | None = None,
    *,
    yes: bool = False,
    out: Any = None,
    err: Any = None,
    ask: Callable[[str], str] | None = None,
    client_factory: Callable[[Path], VaultClient | None] | None = None,
) -> int:
    """Remove a Vault device at the Authority. The server also ends its sign-in.

    Without that, whoever holds a stolen sign-in could add a new device at once. So
    removing any other device signs the person out everywhere, this computer included.
    Removing this one, proven by its own key, ends only this computer's sign-in.
    Only narrows access, so it needs no device key: the key may be on a lost laptop.
    """

    from local_operator.vault_agent import auto, eligibility, wire
    from local_operator.vault_agent.resolve import (
        SIGN_IN_CODES,
        _code,
        default_client_factory,
    )

    out, err = out or sys.stdout, err or sys.stderr

    def say(text: str, stream: Any) -> None:
        print(text, file=stream, flush=True)  # i18n: ignore vault revoke copy

    def agreed(question: str) -> bool:
        if yes:
            return True
        if ask is None and not sys.stdin.isatty():
            say("Nothing was removed. To go ahead, run it again with --yes.", err)
            return False
        if (ask or input)(question).strip().lower() in ("y", "yes"):
            return True
        say("Nothing was removed.", out)
        return False

    current = eligibility.read_enrollment(root, check_hwm=False)
    target = (device or "").strip() or (current.eid if current is not None else "")
    if not target:
        say(
            "This computer has no Vault device to remove. To remove another one, add its id "
            "from the email or Console: lop vault revoke vep_...",
            err,
        )
        return EXIT_NOT_CONNECTED
    if not wire.ENDPOINT_ID_V2_RE.fullmatch(target):
        say("That isn't a Vault device id. It looks like vep_ and 32 letters and digits.", err)
        return EXIT_NOT_CONNECTED
    here = current is not None and target == current.eid
    # Only the device's own key proves this is that computer; an id can be copied. A wrong
    # "this device" would leave a thief's sign-in open.
    mine = here and current is not None and _holds_key(root, current)
    if mine:
        say(
            "Removing this computer from Radient Vault. This signs you out of Radient on this "
            "computer.",
            out,
        )
    else:
        # Said before anything happens: it reaches every computer they use.
        say(
            f"Removing {target} signs you out of Radient everywhere, on this computer too. "
            "Afterwards, sign in again with `lop login radient`.",
            out,
        )
        if not agreed("Remove it? [y/N] "):
            return EXIT_NOT_CONNECTED

    signed_out = (
        "You aren't signed in to Radient here. Run `lop login radient`, then run this again to "
        "make sure the device is removed."
    )
    signed_out_now = (
        "You're signed out of Radient on this computer. Sign in again with `lop login radient`."
        if mine
        else "You're signed out of Radient everywhere, on this computer too. Sign in again with "
        "`lop login radient`."
    )
    in_console = f"Check it in Console Devices: {CONSOLE_ORIGIN}{DEVICES_PATH}"
    try:
        client = (client_factory or default_client_factory)(root)
    except Exception:  # noqa: BLE001 - an unreadable sign-in reads as signed out
        client = None
    if client is None:
        say(signed_out, err)
        return EXIT_NOT_CONNECTED
    if here and current is not None:
        # Before the request: if its answer is lost, this computer must still not add
        # itself again.
        auto.remember_revoked(root, current.tenant_id, current.key_fingerprint)

    def failed(exc: BaseException) -> int:
        """Say what an unclear or refused answer means. No upstream text is shown."""
        status, code, details = _code(exc)
        if details.get("signed_out") is True:
            # Sign-ins end first, so the device itself may still be there.
            say(f"Radient didn't confirm that the device is removed. {signed_out_now}", err)
            say("Then run the same command again; repeating it is safe.", err)
        elif status == 401:
            say(signed_out, err)
        elif status == 403 and code in SIGN_IN_CODES:
            say(
                "The device isn't removed yet: your Team needs a new sign-in first. Run `lop "
                "login radient` (choose Continue with SSO if your Team uses it, and have your "
                "two-step code ready), then run the same command again.",
                err,
            )
        elif status == 429:
            say("Too many tries. Wait a few minutes, then run the same command again.", err)
        elif code == "team_not_ready":
            say(
                "Radient is still setting up your Team, so nothing was removed. Run the same "
                "command again in a few minutes.",
                err,
            )
        elif status in (404, 405):
            say(f"Radient can't remove devices from here yet. {in_console}", err)
        elif status is not None and status < 500:
            say(f"Radient didn't accept this, so nothing was removed. {in_console}", err)
        elif not auto.is_outage(status, code):
            say(f"Radient didn't confirm that the device is removed. {in_console}", err)
        else:
            say(
                "Radient didn't confirm that the device is removed. Run the same command "
                "again; repeating it is safe.",
                err,
            )
        return EXIT_NOT_CONNECTED

    answer: dict[str, Any] | None = None
    blocked: BaseException | None = None
    refused: BaseException | None = None
    unrecorded: list[str] = []
    teams = [current.tenant_id] if mine and current is not None else _revoke_teams(root, current)
    for tenant in teams:
        try:
            answer = client.agent_device_revoke(tenant_id=tenant, eid=target, this_device=mine)
            break
        except Exception as exc:  # noqa: BLE001 - classified in ``failed``
            status, code, details = _code(exc)
            if code == "not_found" and details.get("reason") == "device_not_recorded":
                unrecorded.append(tenant)
            elif status == 403 and code in SIGN_IN_CODES:
                blocked = exc  # This Team wants a new sign-in; another may have the device.
            elif code not in ("vault_no_access", "team_not_ready", "identity_unsupported"):
                return failed(exc)
            else:
                refused = exc  # Another Team may still have the device.
    if answer is None and blocked is not None:
        return failed(blocked)
    if answer is None and not unrecorded and refused is not None:
        return failed(refused)
    if answer is None and len(unrecorded) != 1:
        # A confirmed call ends this sign-in whether or not the Team was right, so it is
        # never a guess between Teams.
        say(f"Radient has no record of {target}, and nothing has changed. {in_console}", err)
        return EXIT_NOT_CONNECTED
    if answer is None:
        # A typo, someone else's id, or a device added by hand. Radient can only find out by
        # signing the person out first.
        say(
            f"Radient has no record of {target}, and nothing has changed. Check the id first. If "
            "it is your device, going on signs you out of Radient "
            + ("on this computer" if mine else "everywhere")
            + " and then removes it.",
            out,
        )
        if not agreed("Sign out and remove it? [y/N] "):
            return EXIT_NOT_CONNECTED
        try:
            answer = client.agent_device_revoke(
                tenant_id=unrecorded[0], eid=target, this_device=mine, confirm_sign_out=True
            )
        except Exception as exc:  # noqa: BLE001 - classified in ``failed``
            status, code, details = _code(exc)
            if status != 404 or code != "not_found":
                return failed(exc)
            if details.get("signed_out") is True:
                say(signed_out_now, err)
            say(f"Radient couldn't find {target}, so nothing was removed. {in_console}", err)
            return EXIT_NOT_CONNECTED
    if answer.get("eid") != target or answer.get("state") != "revoked":
        say("Radient's answer wasn't clear. Run the same command again to be sure.", err)
        return EXIT_NOT_CONNECTED
    say(f"Removed {target} from Radient Vault.", out)
    exit_code = EXIT_OK
    if here:
        try:
            eligibility.clear_device_access(root)
        except Exception:  # noqa: BLE001 - the device is gone; its useless key may remain
            say("Its key is still on this computer. Run `lop vault disconnect` to erase it.", err)
            exit_code = EXIT_NOT_CONNECTED
        say("It won't set itself up again. To use Vault here later, run `lop vault enroll`.", out)
    # What the server says happened, not what was asked for.
    if answer.get("signed_out") is True:
        say(signed_out_now, out)
    else:
        say("You're still signed in to Radient on this computer.", out)
    return exit_code


def _holds_key(root: Path, enrollment: Any) -> bool:
    from local_operator.vault_agent import keys

    try:
        seed = keys.load_seed(enrollment.eid, root)
    except Exception:  # noqa: BLE001 - an unreadable key proves nothing
        return False
    return seed is not None and keys.fingerprint_for_seed(seed) == enrollment.key_fingerprint


def enroll(
    root: Path,
    *,
    provider: str = "google",
    microsoft_tenant: str | None = None,
    label: str | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    out: Any = None,
    err: Any = None,
    client_factory: Callable[[Path], Any] | None = None,
    trust_anchor: Any = None,
    provider_profile: Any = None,
    browser_opener: Callable[[str], bool] | None = None,
    headless_check: Callable[[], bool] | None = None,
    oidc_http_request: Callable[..., Any] | None = None,
    clock: Callable[[], float] = time.time,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run ``lop vault enroll`` (Agent Delegate v2.1).

    Interactive browser + RFC 8252 loopback + PKCE only; refuses headless
    environments and accepts zero CLI/env/file bypasses for ``code``,
    ``id_token``, ``--yes``, or ``root_pk``.
    """

    from local_operator.vault_agent import enroll as enrol_mod
    from local_operator.vault_agent.resolve import default_client_factory
    from local_operator.vault_agent.wire import fingerprint_grid

    out = out or sys.stdout
    err = err or sys.stderr

    check_headless = (
        headless_check if headless_check is not None else enrol_mod.is_headless_environment
    )
    if check_headless():
        print(  # i18n: ignore v2.1 headless refusal copy
            "lop vault enroll requires a local browser and loopback listener (127.0.0.1) "
            "and cannot run in a headless or non-browser environment.",
            file=err,
        )
        return EXIT_NOT_CONNECTED

    profile = provider_profile
    if profile is None:
        try:
            if provider == "google":
                profile = enrol_mod.build_google_profile()
            elif provider == "microsoft":
                profile = enrol_mod.build_microsoft_profile(tenant_id=microsoft_tenant or "")
            else:
                raise enrol_mod.EnrolError(
                    "invalid_provider", f"Unsupported provider {provider!r}."
                )
        except enrol_mod.EnrolError as exc:
            print(str(exc), file=err)
            return EXIT_NOT_CONNECTED

    try:
        client = (client_factory or default_client_factory)(root)
    except Exception:  # noqa: BLE001
        client = None
    if client is None:
        print(_t(_v.signed_out()), file=err)
        return EXIT_NOT_CONNECTED

    def _on_pending(intake_id: str, fingerprint: str, dev_label: str, hint: str) -> None:
        print(  # i18n: ignore v2.1 enroll pending header
            f"Pending Vault device enrolment ({dev_label}) · intake {intake_id}",
            file=out,
        )
        if hint:
            print(  # i18n: ignore v2.1 unverified bridge hint disclosure
                f"Reported bridge hint (not verified): {hint}",
                file=out,
            )
        print(_t(_v.compare()), file=out)
        print(_t(_v.compare_stop()), file=out)
        print(_t(_v.fingerprint_label()), file=out)
        print(file=out)
        for line in fingerprint_grid(fingerprint):
            print(f"  {line}", file=out)
        print(file=out)
        print(  # i18n: ignore v2.1 activate instruction
            "Activate this device on the Console Devices page:",
            file=out,
        )
        print(_link(f"{CONSOLE_ORIGIN}{DEVICES_PATH}", out), file=out, flush=True)

    try:
        kwargs: dict[str, Any] = {
            "client": client,
            "provider_profile": profile,
            "label": label,
            "trust_anchor": trust_anchor,
            "browser_opener": browser_opener,
            "oidc_http_request": oidc_http_request,
            "clock": clock,
            "monotonic": monotonic,
            "sleep": sleep,
            "activation_timeout": max(0, int(timeout)),
            "on_pending": _on_pending,
        }
        if headless_check is not None:
            kwargs["headless_check"] = headless_check
        result = enrol_mod.enroll_device(root, **kwargs)
    except KeyboardInterrupt:
        print(_t(_v.interrupted()), file=err)
        return EXIT_INTERRUPTED
    except enrol_mod.EnrolError as exc:
        print(str(exc), file=err)
        return EXIT_NOT_CONNECTED

    enr = result.enrollment
    print(  # i18n: ignore v2.1 enroll active receipt summary
        f"Enrolled Vault device {enr.eid} (ae={enr.ae}, row_rev={enr.row_rev}, state={enr.state}).",
        file=out,
    )
    return EXIT_OK


def main(args: argparse.Namespace) -> int:
    root = _root()
    command = getattr(args, "vault_command", None) or "status"
    if command == "connect":
        return connect(
            root,
            open_browser=not args.no_open,
            timeout=args.timeout,
            sync=bool(getattr(args, "sync", False)),
        )
    if command == "enroll":
        return enroll(
            root,
            provider=str(getattr(args, "provider", "google")),
            microsoft_tenant=getattr(args, "microsoft_tenant", None),
            label=getattr(args, "label", None),
            timeout=int(getattr(args, "timeout", DEFAULT_TIMEOUT_SECONDS)),
        )
    if command == "revoke":
        return revoke(root, getattr(args, "device", None), yes=bool(getattr(args, "yes", False)))
    if command == "stop":
        return stop_local(root)
    if command == "pause":
        return pause(root, local=bool(getattr(args, "local", False)))
    if command == "disconnect":
        return disconnect(root)
    return status(root, as_json=bool(getattr(args, "json", False)))
