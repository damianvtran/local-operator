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
#: One page to activate a pending device, choose vaults and allow the agent.
SETUP_PATH = "/dashboard/vaults/setup"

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
#: The setup page allows access just after it activates the device, and the sync page
#: counts approvals once, when it loads. This gives them time to land; if they take
#: longer, the sync page stays usable for the whole hand-off window.
APPROVAL_SETTLE_SECONDS = 8.0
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
            "Set up Vault on this device: sign in, then activate it and allow access in Console"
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
        VaultAgentRefusal,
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
    except VaultAgentRefusal as exc:
        # A revoked device needs a new key; any other refusal proves nothing.
        return [], "enroll_required" if exc.code == "endpoint_revoked" else "unknown", None
    except Exception:  # noqa: BLE001 - no valid Authority evidence is not a positive probe
        return [], "unknown", None


def _print_native_verified(grants: list[Grant], *, out: Any) -> None:
    scope_count = len({scope for grant in grants for scope in grant.vault_ids})
    print(_t(_v.sync_verified(count=scope_count)), file=out)


def _native_epoch_message() -> str:
    from local_operator.vault_agent.handoff import SYNC_COMMAND

    return _t(_v.sync_epoch_changed(enroll="lop vault enroll", connect=SYNC_COMMAND))


class _ActivationMoved(Exception):
    """During ``enroll``: the Authority signed a newer activation than this device holds."""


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
    next_step: str | None = None,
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
        print(next_step or _t(_v.sync_interrupted()), file=err)
        return EXIT_INTERRUPTED
    except (OSError, ValueError):
        print(next_step or _t(_v.error()), file=err)
        return EXIT_NOT_CONNECTED
    if candidates is None:
        print(next_step or _t(_v.sync_timeout(command=command)), file=err)
        return EXIT_NOT_CONNECTED
    if eligibility.gate(root) != gate:
        print(next_step or _t(_v.sync_unverified(command=command)), file=err)
        return EXIT_NOT_CONNECTED
    if not candidates:
        # The browser snapshot is evidence of what it sent, not a revoke signal.
        # An empty snapshot and a missing reply both preserve independent candidates.
        print(next_step or _t(_v.sync_empty(command=command)), file=err)
        return EXIT_NOT_CONNECTED
    verified, state, proof = _confirm_native_scopes(root, gate, candidates, seed, client_factory)
    if not verified or proof is None:
        if next_step and state == "enroll_required":
            raise _ActivationMoved
        print(
            (
                _native_epoch_message()
                if state == "enroll_required"
                else next_step or _t(_v.sync_unverified(command=command))
            ),
            file=err,
        )
        return EXIT_NOT_CONNECTED
    try:
        committed = native_grants.commit(root, gate, revision, candidates, proof)
    except OSError:
        print(_t(_v.sync_store_error()), file=err)
        if next_step:
            print(next_step, file=err)
        return EXIT_NOT_CONNECTED
    if not committed:
        print(next_step or _t(_v.sync_unverified(command=command)), file=err)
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
    next_step: str | None = None,
) -> int:
    """Refusals, timeouts and errors go to ``err`` (stderr), as ``hub_org`` and
    the tunnel CLI do; the key block, the link and success go to ``out``.

    ``next_step`` is ``enroll``'s last line when the hand-off gives no access. With it, signed
    evidence of a newer activation raises ``_ActivationMoved`` instead of ending the run."""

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
        if next_step:
            print(next_step, file=err)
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
            next_step=next_step,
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


#: The one next step once this device is enrolled but its access has not arrived.
_FINISH_SETUP = (
    "This device is enrolled, but its access is not confirmed yet. Approve access for it in "
    "Console, then run `lop vault connect --sync` to finish."
)
#: The same for a device enrolled earlier. The Authority does not tell a device that it was
#: paused and resumed, which only a new enrolment repairs; Console does tell the person.
_FINISH_OR_START_OVER = (
    "No access was confirmed. If this device still needs approval, approve it in Console, then "
    "run `lop vault connect --sync`. If Console says its activation changed or doesn't recognize "
    "it, run `lop vault disconnect`, then `lop vault enroll`."
)


def _already_enrolled(root: Path) -> bool:
    """Whether this device still holds an enrolment it can use, so must not enrol again."""

    from local_operator.vault_agent import eligibility, keys

    # `lop vault stop` is lifted only by a new activation, as before: never by a rerun.
    if eligibility.is_locally_stopped(root):
        return False
    enr = eligibility.read_enrollment(root)
    if enr is None or enr.state != "active":
        return False
    try:
        seed = keys.load_seed(enr.eid, root)
    except Exception:  # noqa: BLE001 - an unreadable key is exactly what enrolling again repairs
        return False
    return seed is not None and keys.fingerprint_for_seed(seed) == enr.key_fingerprint


def _live_access(
    root: Path, client_factory: Callable[[Path], VaultClient | None]
) -> tuple[list[Grant], str]:
    """This enrolled device's Authority-checked access, and the state behind it."""

    from local_operator.vault_agent import eligibility, keys, native_grants

    gate = eligibility.gate(root)
    if gate is None:
        observation = _refresh(root)
        gate = eligibility.gate(root)
        if gate is None:
            return [], observation.state
    cached = native_grants.read_views(root, gate).primary
    seed = keys.load_seed(gate.endpoint_id, root)
    if not cached or seed is None:
        return [], "awaiting_sync"
    grants, state, _ = _confirm_native_scopes(root, gate, cached, seed, client_factory)
    return grants, state


def _device_retired(root: Path, client: VaultClient) -> bool:
    """Whether the Authority says this enrolled device is revoked or paused."""

    from local_operator.vault_agent import eligibility, keys
    from local_operator.vault_agent.resolve import endpoint_is_retired

    enr = eligibility.read_enrollment(root)
    seed = keys.load_seed(enr.eid, root) if enr is not None else None
    if enr is None or seed is None:
        return False
    return endpoint_is_retired(client, seed=seed, eid=enr.eid)


def _sync_after_enroll(
    root: Path,
    *,
    next_step: str,
    timeout: int,
    out: Any,
    err: Any,
    opener: Callable[[str], Any] | None,
    client_factory: Callable[[Path], VaultClient | None],
) -> int:
    """The same hand-off, checks and commit as ``lop vault connect --sync``."""

    code = connect(
        root,
        sync=True,
        timeout=max(1, timeout),
        out=out,
        err=err,
        opener=opener,
        client_factory=client_factory,
        next_step=next_step,
    )
    if code == EXIT_OK:
        print("Vault setup is complete.", file=out)  # i18n: ignore v2.1 enroll completion
    return code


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
    """Run ``lop vault enroll`` (Agent Delegate v2.1): from sign-in to usable access.

    One command for the whole setup. It enrols the device, waits for the person to
    activate it, then runs the ``connect --sync`` hand-off. A rerun continues where the
    last one stopped, so it never enrols a device this machine already holds.

    Interactive browser + RFC 8252 loopback + PKCE only; refuses headless
    environments and accepts zero CLI/env/file bypasses for ``code``,
    ``id_token``, ``--yes``, or ``root_pk``.
    """

    from local_operator.vault_agent import eligibility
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
        url = f"{CONSOLE_ORIGIN}{SETUP_PATH}?{urlencode({'eid': intake_id})}"
        opener = browser_opener
        if opener is None:
            import webbrowser

            opener = webbrowser.open
        # Always printed too: a browser can claim to open a page it never shows.
        with contextlib.suppress(Exception):
            opener(url)
        print(  # i18n: ignore v2.1 setup page instruction
            "Finish in Console: check the fingerprint, choose vaults and allow your agent.",
            file=out,
        )
        print(_link(url, out), file=out)
        print(  # i18n: ignore v2.1 fallback for a Console without the setup page
            "If that page isn't available, activate this device in Devices instead:",
            file=out,
        )
        print(_link(f"{CONSOLE_ORIGIN}{DEVICES_PATH}", out), file=out, flush=True)

    make_client = client_factory or default_client_factory
    pending = enrol_mod.read_pending(root)
    if pending is not None:
        saved = eligibility.read_enrollment(root)
        if saved is not None and saved.key_fingerprint == pending.key_fingerprint:
            # The last run saved the device and stopped before tidying up.
            enrol_mod.forget_pending(root, pending)
            pending = None
        elif clock() >= pending.expires_at:
            # The Authority hands an activation over only while the intake lives, so a
            # device activated in that window with nobody waiting cannot be collected.
            print(  # i18n: ignore v2.1 expired earlier enrolment
                f"An earlier enrollment of this device ({pending.label}) expired unfinished, "
                "so this starts a new one. If Devices lists one with this fingerprint, "
                "revoke it:",
                file=out,
            )
            for line in fingerprint_grid(pending.key_fingerprint):
                print(f"  {line}", file=out)
            enrol_mod.forget_pending(root, pending)
            pending = None
    try:
        if pending is not None:
            print(  # i18n: ignore v2.1 resumed enrolment
                "Continuing the enrollment you already started. To sign in with another "
                "account instead, run `lop vault disconnect` first.",
                file=out,
            )
        elif _already_enrolled(root):
            grants, state = _live_access(root, make_client)
            if grants:
                _print_native_verified(grants, out=out)
                print(  # i18n: ignore v2.1 nothing left to set up
                    "This device is already set up. Change its access in Console:", file=out
                )
                print(_link(f"{CONSOLE_ORIGIN}{AGENTS_PATH}", out), file=out)
                return EXIT_OK
            if state != "enroll_required" and not _device_retired(root, client):
                print(  # i18n: ignore v2.1 already enrolled, access still to sync
                    "This device is already enrolled, so only its access needs syncing. If "
                    "Console says its activation changed or doesn't recognize it, run "
                    "`lop vault disconnect`, then `lop vault enroll`.",
                    file=out,
                )
                with contextlib.suppress(_ActivationMoved):
                    return _sync_after_enroll(
                        root,
                        next_step=_FINISH_OR_START_OVER,
                        timeout=timeout,
                        out=out,
                        err=err,
                        opener=browser_opener,
                        client_factory=make_client,
                    )
            print(  # i18n: ignore v2.1 this device's old enrolment is unusable
                "This device's old entry in Console Devices is no longer valid, so this enrolls "
                "it again as a new one.",
                file=out,
            )
    except KeyboardInterrupt:
        print(_FINISH_OR_START_OVER, file=err)
        return EXIT_INTERRUPTED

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
            "pending": pending,
        }
        if headless_check is not None:
            kwargs["headless_check"] = headless_check
        result = enrol_mod.enroll_device(root, **kwargs)
    except KeyboardInterrupt:
        print(  # i18n: ignore v2.1 enroll interrupted before activation was seen
            "Stopped. Run `lop vault enroll` again to continue.", file=err
        )
        return EXIT_INTERRUPTED
    except enrol_mod.EnrolError as exc:
        print(str(exc), file=err)
        if isinstance(exc, enrol_mod.EnrolRefused):
            print(  # i18n: ignore v2.1 enroll status refused
                "Run `lop vault enroll` again to continue with this device. If it is refused "
                "again, run `lop vault disconnect` first to start over.",
                file=err,
            )
        elif enrol_mod.read_pending(root) is not None:
            print(  # i18n: ignore v2.1 enroll can be continued
                "Run `lop vault enroll` again to continue with this device.", file=err
            )
        return EXIT_NOT_CONNECTED

    enr = result.enrollment
    print(  # i18n: ignore v2.1 enroll active receipt summary
        f"Enrolled Vault device {enr.eid} (ae={enr.ae}, row_rev={enr.row_rev}, state={enr.state}).",
        file=out,
    )
    print(  # i18n: ignore v2.1 enroll hand-off instruction
        "Last step: on the Vault sync page that opens next, choose Send approved access. If it "
        "shows no approvals yet, approve access first, then reload that page.",
        file=out,
        flush=True,
    )
    try:
        sleep(APPROVAL_SETTLE_SECONDS)
        return _sync_after_enroll(
            root,
            next_step=_FINISH_SETUP,
            timeout=timeout,
            out=out,
            err=err,
            opener=browser_opener,
            client_factory=make_client,
        )
    except _ActivationMoved:
        print(_native_epoch_message(), file=err)
        return EXIT_NOT_CONNECTED
    except KeyboardInterrupt:
        print(_FINISH_SETUP, file=err)
        return EXIT_INTERRUPTED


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
    if command == "stop":
        return stop_local(root)
    if command == "pause":
        return pause(root, local=bool(getattr(args, "local", False)))
    if command == "disconnect":
        return disconnect(root)
    return status(root, as_json=bool(getattr(args, "json", False)))
