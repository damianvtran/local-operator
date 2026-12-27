"""Small CLI surface, also used by /mobile; no permanent agent-tool schema."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import socket
import sys
import uuid
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx

from local_operator import launchd
from local_operator.i18n.keys import tunnel_status
from local_operator.i18n.text import tr
from local_operator.providers.auth_store import self_clearing_window
from local_operator.tunnels import config, gateway, report, request_log, state
from local_operator.tunnels.api import (
    RadientTunnels,
    credential_id,
    usable_credential_id,
)
from local_operator.tunnels.errors import (
    LocalPrerequisite,
    RecordNotFound,
    RequestFailed,
)
from local_operator.tunnels.service import (
    authorization_failure_reason,
    cloudflared_binary,
    tunnel_path,
)

#: Copy added to this module since the catalogues exist is keyed (AGENTS.md
#: "Internationalization"); resolved at call time so a language change applies.
_t = tr("tunnel.status")


def _read_origin_auth(path: Path) -> dict[str, str]:
    """Read the OpenCode harness credentials, refusing a world-readable file.

    The mode check is a POSIX-ONLY heuristic, and gating it on ``os.name`` is
    the fix for a real defect rather than tidiness: on Windows every ordinary
    file reports ``st_mode & 0o077 == 0o066``, so this gate rejected THE CORRECT
    FILE every time — the OpenCode harness on a Radient tunnel was unusable, and
    the remedy the message named (``chmod 600``) does not exist on that
    platform. Windows protects the file with its profile ACL instead; the
    guarantee that still holds everywhere is the content check below, which runs
    on every read regardless of platform.
    """
    if os.name != "nt" and path.stat().st_mode & 0o077:
        raise ValueError("The OpenCode auth file must be private (chmod 600).")
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != {"username", "password"}:
        raise ValueError("OpenCode auth file must contain username and password only.")
    if any(not isinstance(v, str) or not v or "\n" in v or "\r" in v for v in data.values()):
        raise ValueError("OpenCode credentials must be nonempty single-line strings.")
    if ":" in data["username"]:
        raise ValueError("OpenCode username cannot contain a colon.")
    return data


def _harnesses(
    args: argparse.Namespace, previous: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    rows = {h["id"]: {k: h[k] for k in ("id", "enabled", "port")} for h in previous or []}
    if not rows:
        rows["local-operator"] = {"id": "local-operator", "enabled": True, "port": 4098}
    for name, prefix in (("local-operator", "mobile"), ("opencode", "opencode")):
        selected_port = getattr(args, prefix + "_port", None)
        if selected_port is not None:
            rows[name] = {"id": name, "enabled": True, "port": config.port(selected_port)}
        if getattr(args, "no_" + prefix, False) and name in rows:
            rows[name]["enabled"] = False
    if previous is None and not any(h["enabled"] for h in rows.values()):
        raise ValueError("Enable at least one harness.")
    return list(rows.values())


def _summary(record: dict[str, Any], source: str = "live", *, stopped: bool = False) -> str:
    """The cloud's own view of the tunnel, with its provenance on the status line.

    `source` is what stops the stale copy reading as live: when the cloud read
    fails, this command falls back to the record stored locally at the last
    `create`/`connect`/`configure`, and an operator reading `Status: active` off
    a cached copy — with the caveat trailing three lines below — is exactly how
    a withdrawn tunnel looked healthy.

    The explanatory line states PROVENANCE and no verdict (review round 1, D7).
    It used to print the relay vocabulary's own refusal sentence — "Radient
    refused the connector's authorization check, so the relay stopped serving" —
    immediately under a line that had just said the cloud could not be read: a
    verdict asserted by the command that could not obtain it, and one that
    repeated the sign-in advice and the billing link a third time. A local verdict
    belongs on the `Connector:` line, which reads this device; this line's job is
    only to say which copy of the cloud's record is being shown. `--json` still
    carries `cloud.reason` for a caller that wants the cause.

    `stopped` gates the line off entirely: nothing about a tunnel the operator
    deliberately stopped needs explaining, and the `(cached — cloud read failed)`
    marker on the line above already names the provenance (review round 1, D5).
    """
    provenance = "" if source == "live" else " (cached — cloud read failed)"
    lines = [
        f"Tunnel: {record.get('id', 'not created')}",
        f"Status: {record.get('status', 'configured')}{provenance}",
    ]
    if source != "live" and not stopped:
        lines.append("Cloud status: unavailable — showing the record stored at the last connect.")
    for harness in record.get("harnesses", []):
        if harness.get("enabled") and harness.get("hostname"):
            lines.append(f"{harness['id']}: https://{harness['hostname']}")
    billing = record.get("billing")
    if "suspend" in str(record.get("status", "")) or (
        isinstance(billing, dict) and not billing.get("eligible")
    ):
        lines.append("Tunnel billing is suspended.")
        lines.append(
            "Add Radient credit and reactivate from "
            "https://console.radienthq.com/dashboard/tunnels."
        )
    return "\n".join(lines)


def _stamp(seconds: Any) -> str:
    """A park's age on one line: the clock time today, the date too otherwise.

    A bare `14:32` on a park from last week would read as this afternoon, which
    is the one thing an operator must not get wrong about a state that has been
    holding since before they looked.
    """
    if not isinstance(seconds, int) or isinstance(seconds, bool):
        return ""
    when = datetime.datetime.fromtimestamp(seconds).astimezone()
    if when.date() == datetime.datetime.now().astimezone().date():
        return when.strftime("%H:%M")
    return when.strftime("%Y-%m-%d %H:%M")


def _status_text(
    payload: dict[str, Any],
    record: dict[str, Any],
    source: str,
    *,
    stopped: bool = False,
    stale_build: str = "",
) -> str:
    """`lop tunnel status`, human form: the connector leads, then the login.

    The connector first because that is the thing the operator is asking about,
    and because the old order put a cached cloud record — which can read
    `active` for a connector that is not running — at the top of the answer.

    ONE LINE, THEN A CONTINUATION (review round 1, D2). The first line used to be
    a single 317-cell paragraph: at 80 columns five rendered rows whose actionable
    clause sat on the third, with the state itself in the first three words, and
    the sign-in advice printed again on the `Login:` line and a third time in the
    cloud block. The read in a hurry is state → remedy → provenance, so the state
    line carries the state and its age, the park's own sentence follows indented
    beneath it, and the command appears once — on the `Login:` line, which is where
    this device's credential store reports its verdict.

    The command is appended HERE, from `TERMINAL_REMEDY`, and not baked into the
    sentence the park file carries: that sentence is also printed by the TUI card
    and forwarded to the desktop as `connector.detail`, so it names no command at
    all (review round 1, D1/M2) and each surface appends the one it can run.
    """
    connector = payload["connector"]
    line = f"Connector: {connector['state']}"
    if connector["reason"]:
        line += f" — {gateway.reason_label(connector['reason'])}"
    since = _stamp(connector.get("since"))
    if since:
        line += f" (since {since})"
    lines = [line]
    if connector["detail"]:
        # Indented, because the reason it is not appended to the line above is in
        # the docstring: a paragraph welded to the state is what buried the
        # command four rows down.
        lines.append(f"  {connector['detail']}")
    last_error = connector.get("last_error")
    if isinstance(last_error, dict) and last_error.get("reason"):
        # The connector's own last retrying exit, from service.log: shown so the
        # cause is on this screen rather than only in a log file (field report:
        # an upstream 503 visible only in service.log).
        # It may be HISTORY (`current: false`): `report.probe` decides whether
        # it explains the present state; this row only says when it happened.
        at = _stamp(last_error.get("at"))
        label = gateway.reason_label(str(last_error["reason"]))
        lines.append(
            _t(tunnel_status.last_exit_at(label=label, at=at))
            if at
            else _t(tunnel_status.last_exit_plain(label=label))
        )
    transport = connector.get("transport")
    if transport:
        # `relay` / `cloudflare` are protocol identifiers, like the state words
        # above; the dual-run note says cloudflared is still up beside the relay.
        overlap = (
            " (cloudflared still running)"
            if transport == "relay" and connector.get("cloudflared")
            else ""
        )
        lines.append(f"Transport: {transport}{overlap}")
    if stale_build:
        # A connector on an OLD BUILD answers like a current one; after an
        # upgrade that is what kept remote access on old code (2026-11-18).
        # Already keyed copy, from `services.stale_daemon_status_line`; printed
        # bare so this English-labelled block adds no untranslated word.
        lines.append(stale_build)
    login = payload["login"]
    if login["state"] == "login_required":
        if stopped:
            # The fact stays, with its reason attached, and no command is offered:
            # remote access the operator switched off is not waiting on a sign-in,
            # which `report.remedy()` already honours for `--json` (review round
            # 1, D5).
            lines.append("Login: sign-in expired (not in use — tunnel stopped)")
        elif login.get("successor_credential_id") is not None:
            # A newer sign-in to the SAME account is already on this device, so
            # another sign-in would only rewrite that row: the fix is the
            # re-point, named from the same table `report.remedy()` reads.
            command = gateway.TERMINAL_REMEDY[gateway.LOGIN_SUPERSEDED]
            lines.append(
                "Login: sign-in expired; a newer sign-in for this account is here — "
                f"run {command} to use it."
            )
        else:
            command = gateway.TERMINAL_REMEDY[gateway.LOGIN_REQUIRED]
            lines.append(f"Login: sign-in expired — run {command}")
    elif login["state"] == gateway.OWNER_MISSING:
        # The configuration names a login this device does not have, so this is
        # NOT the sign-in line above: a fresh sign-in makes a NEW row and nothing
        # re-points the configuration at it, which is why that remedy looped
        # forever (issue #1711). The line names the re-point instead, and the
        # command comes from the same table every other one does.
        if stopped:
            lines.append(
                "Login: this tunnel's saved login is gone from this device "
                "(not in use — tunnel stopped)"
            )
        else:
            command = gateway.TERMINAL_REMEDY[gateway.OWNER_MISSING]
            # 156 cells → two 80-column rows (review round 1, D1): the previous
            # spelling ran to three rows and framed a sign-in as an alternative
            # fix, which it never is — only the re-point clears the state; a
            # sign-in is a precondition when the owning account is not on this
            # device, hence the conditional clause.
            lines.append(
                "Login: this tunnel's saved login is gone from this device — "
                f"run {command} to re-point it (sign in to the account that owns "
                "the tunnel if needed)."
            )
    elif login["state"] == "deferred":
        # A state the store is WAITING OUT — the refresh token's last exchange is
        # unsettled — not a fault and not an expired login, so it names no command
        # (there is nothing to run: it clears by itself, and `report.remedy()`
        # returns `None` for it) and neither phrase above may appear here. This
        # case used to print "could not be checked", which was wrong twice: the
        # check did run, and no network had anything to do with it.
        #
        # The WINDOW is deliberately not on this line (UX round 1, U2): the
        # connector's own sentence, two rows up, carries it — that sentence is the
        # only one the desktop callout and the park file get (see
        # `TERMINAL_DETAIL[AUTHORIZATION_DEFERRED]`) — so repeating it here printed
        # the same fact twice and pushed the fact a reader needs onto the second
        # line of the screen. What stays here is the state, that it is retried
        # without anyone acting, and the escalation: the window re-arms on a
        # repeating stall (one deferral, not the state), so "nothing else is
        # needed" is a claim this line must not make.
        # The WINDOW and the escalation are stated once on the screen (UX round 1,
        # U2), and this line takes them only when nothing above already carries them:
        # the connector's own sentence — which travels to the desktop callout and the
        # park file, so it has to hold the number (see
        # `TERMINAL_DETAIL[AUTHORIZATION_DEFERRED]`) — is printed as the indented
        # detail whenever a gateway answered, and a second copy here printed one fact
        # twice and pushed it to the bottom. It is NOT printed for a STOPPED tunnel
        # (the state word says everything) or when no gateway was reachable, and there
        # this line is the only carrier left, so it names the window — derived from
        # the store's own bound rather than typed (agent review round 1, R2) — and the
        # escalation (UX round 1, U1: the window re-arms, so a deferral that keeps
        # returning is where a sign-in becomes the remedy).
        # The branch is decided by the REASON CODE, not by matching prose in a rendered
        # sentence (agent review round 2, R4). The payload carries the structural fact,
        # and it is exactly the condition under which the detail above IS this state's
        # own sentence: `report.probe` composes the detail from
        # `gateway.terminal_detail(reason, …)`, a parked tunnel carries the park's reason
        # and sentence together, and a stopped or unreachable one carries no reason and
        # no detail. Keying on the window's text instead let a copy edit that rewrote
        # the sentence AROUND the window silently flip which line a user sees, and flip
        # the duplication UX round 1 (U2) back in with it; the sentence still has to
        # carry the window, and that is pinned where the copy lives.
        #
        # The two branches exist because the screen varies: with a reason above, that row
        # already states the window and the escalation, so this line adds only the state;
        # with no reason above (a STOPPED tunnel, or a gateway that never answered) there
        # is no such row and this line is the only carrier, so it names the window —
        # derived from the store's own bound rather than typed (R2) — and the escalation
        # (U1: the window re-arms, so a deferral that keeps returning is where a sign-in
        # becomes the remedy).
        if connector["reason"] == gateway.AUTHORIZATION_DEFERRED:
            lines.append(_t(tunnel_status.login_deferred_retried()))
        else:
            window = f"about {self_clearing_window()}"
            lines.append(
                f"Login: refresh deferred — it clears by itself within {window}; "
                "sign in again only if it persists."
            )
    elif login["state"] == "unknown":
        # Never "sign-in expired": this state means the check itself could not run,
        # and naming it anything else sends an operator whose network is down to a
        # login that cannot help them.
        lines.append(_t(tunnel_status.login_unchecked()))
    lines.extend(_summary(record, source, stopped=stopped).splitlines())
    lines.extend(request_log.render(payload.get("requests") or {}))
    return "\n".join(lines)


def _billing_line(quote: dict[str, Any]) -> str:
    """The quote's Radient line: the billing mode for unlimited, else the balance.

    A postpaid or comp tenant funds tunnel usage without a prepaid balance, so
    printing one (or a zero) would misstate what pays for it. The mode label
    is the same wording the console's tunnels strip prints. Anything else —
    including an older backend without ``billing_mode`` — keeps today's line.
    """
    from local_operator.providers.billing_mode import COMP, unlimited_mode

    mode = unlimited_mode(quote)
    if mode == COMP:
        return _t(tunnel_status.quote_complimentary())
    if mode:
        return _t(tunnel_status.quote_metered())
    return f"Radient balance: USD {quote['balance_usd']}"


def _billing_summary(quote: dict[str, Any]) -> str:
    return (
        f"Monthly underlying cost: USD {quote['monthly_cost_usd']}\n"
        f"Monthly tunnel price: USD {quote['monthly_price_usd']}\n"
        f"{_billing_line(quote)}\n"
        f"Amount due: USD {quote['amount_due_usd']}\n"
        "Billing and credit: https://console.radienthq.com/dashboard/tunnels"
    )


def _positive_balance(quote: dict[str, Any]) -> bool:
    """Enrollment requires real credit; renewal still uses the cloud's -$1 floor.

    Missing/boolean/nonfinite amounts are unavailable, never a free-account
    shortcut. This reads the fresh owner-pinned quote, not the usage cache.

    A postpaid or comp tenant funds usage without a prepaid balance: the
    quote's ``billing_mode`` makes this gate pass whatever ``balance_usd``
    says (or omits). A missing or unknown mode keeps the balance test, so an
    unrecognised value can never unlock enrollment.
    """
    from local_operator.providers.billing_mode import unlimited_mode

    if unlimited_mode(quote):
        return True
    value = quote.get("balance_usd")
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return False
    try:
        balance = Decimal(str(value))
    except InvalidOperation:
        return False
    return balance.is_finite() and balance > 0


async def _ensure_billing(
    api: RadientTunnels, accepted: str | None, *, setup: bool = False
) -> dict[str, Any]:
    quote = await api.request("GET", "/billing")
    if setup and (not isinstance(quote, dict) or not _positive_balance(quote)):
        raise ValueError(
            "Tunnel setup requires a verified Radient balance above USD 0. "
            "Add credit at https://console.radienthq.com/dashboard/tunnels, then rerun "
            "lop tunnel billing --json with the same --credential-id."
        )
    if quote.get("eligible"):
        return quote
    if accepted is None:
        raise ValueError(
            _billing_summary(quote) + "\nAccept this quote with --accept-monthly-price <amount>."
        )
    try:
        amount = Decimal(accepted)
        expected = Decimal(str(quote["monthly_price_usd"]))
    except InvalidOperation:
        raise ValueError("Accepted monthly price must be a valid USD amount.") from None
    if not amount.is_finite() or amount != expected:
        raise ValueError(
            _billing_summary(quote) + "\nThe accepted price differs from the current quote."
        )
    result = await api.request(
        "POST", "/billing/activate", body={"accepted_monthly_price_usd": float(amount)}
    )
    if not result.get("eligible") or (setup and not _positive_balance(result)):
        raise ValueError(_billing_summary(result) + "\nAdd credit before activating the tunnel.")
    return result


async def _missing_record_message(api: RadientTunnels, old: dict[str, Any]) -> str:
    """The sentence for a 404 on this tunnel's record under the selected login.

    A 404 under an OWNER-PINNED request has two common causes — the enrolled
    owner account is not the selected login, or the tunnel was revoked — and the
    status code alone cannot tell them apart (issue #1711). So the sentence is
    composed from what this device CAN check: the selected login's own account
    (``GET /v1/me``, read live by `api.account_id`) against the owner the stored
    record names (``record.owner_account_id``, written when this device last
    accepted the cloud's record). Three outcomes, one branch each:

    * a MISMATCH names the different account and the re-point command;
    * a MATCH says only what is left — the tunnel may have been revoked — and
      asks nothing (the account that owns it is exactly the one selected);
    * no comparison possible (no stored owner, the account read fails, or the
      record describes a DIFFERENT tunnel than the one being read — callers pass
      a record-less dict for that last case) names both possibilities.

    Provider bodies are never echoed (see `api.request`'s redaction rule); the
    only thing taken from the refusal is that it was a 404, and everything else
    here is local. ``old`` must therefore be evidence about the tunnel actually
    read — the stored configuration when it is, an empty dict when it is not
    (review round 1, F1: `connect --tunnel-id B` while the config holds A must
    not blame A's owner for B's 404).
    """
    record = old.get("record")
    owner = record.get("owner_account_id") if isinstance(record, dict) else None
    account = await api.account_id() if isinstance(owner, str) and owner else None
    if account is not None and account != owner:
        return (
            "This tunnel belongs to a different Radient account than the selected login. "
            "Sign in to the account that owns the tunnel, then re-point this device: "
            "lop tunnel configure --credential-id <that login's id> (lop login-status "
            "lists ids)."
        )
    if account is not None and account == owner:
        # The comparison IS made and MATCHES (review round 1, F2/D2): the other
        # sentence's first possibility — a different account — is excluded by
        # this login's own account, so only the revoked possibility is left,
        # and nothing is asked.
        return (
            "Radient has no record of this tunnel for the selected login; it may "
            f"have been revoked. Check it in the Radient console ({gateway.CONSOLE_URL})."
        )
    return (
        "Radient has no record of this tunnel for the selected login: it may belong to "
        "a different Radient account, or it may have been revoked. Check it in the "
        f"Radient console ({gateway.CONSOLE_URL}); if the selected login is not the "
        "account that owns the tunnel, sign in to that account and re-point this "
        "device with lop tunnel configure --credential-id <that login's id>."
    )


async def _adopt_conflicting_create(api: RadientTunnels, pending: dict[str, Any]) -> dict[str, Any]:
    """The record a 409 on a pending create conflicts with, when it is provably ours.

    Why this exists (field report on 0.96.5, still present on 0.102.4): the
    control plane answered the first `POST /v1/tunnels` with a 503 AFTER it had
    created the record, so the retry with the SAME `Idempotency-Key` from
    `create.json` answered 409 — and nothing ever saved `config.json`, leaving
    `lop tunnel setup apply` stuck at `reservation_outcome=unconfirmed` forever.

    The proof that the conflicting record is this machine's own reservation is
    the `device_id`: it is a UUID this machine generated and persisted in the
    pending intent before the first POST, and the list read is owner-pinned to
    the same login, so a match cannot be another device's or another account's
    tunnel. The name is checked as well so a reused device id under a renamed
    pending request is not silently adopted. Exactly one match, or nothing: an
    ambiguous list must not pick a tunnel to bind (and bill) on a guess.

    A 409 with no matching record stays a failure, with a sentence that names
    the conflict rather than a bare status, because "HTTP 409" gives the
    operator nothing to act on.
    """
    device_id = pending.get("device_id")
    name = pending.get("name")
    # Exact, typed matches only (review round 1, R1-2): a pending intent saved
    # from a config whose record had no device id carries `None`, and `None ==
    # None` would match every same-name record without one; a defaulted name
    # would let a NAMELESS record match. Either is a guess, and a guess here
    # binds (and bills) a tunnel, so a missing proof means no adoption.
    if not isinstance(device_id, str) or not device_id or not isinstance(name, str):
        raise ValueError(_t(tunnel_status.create_conflict_unmatched()))
    records = await api.request("GET")
    if isinstance(records, dict):
        records = records.get("tunnels", [])
    matches = [
        record
        for record in (records if isinstance(records, list) else [])
        if isinstance(record, dict)
        and isinstance(record.get("id"), str)
        and record.get("device_id") == device_id
        and record.get("name") == name
    ]
    if len(matches) != 1:
        raise ValueError(_t(tunnel_status.create_conflict_unmatched()))
    return matches[0]


def _mobile_build_is_stale() -> bool:
    """Whether the supervised mobile daemon is PROVEN to run an older build."""
    from local_operator import update
    from local_operator.mobile import install as mobile_install

    pid = mobile_install._supervised_pid()
    return pid is not None and update.generation_staleness_of_process(pid) is True


def _prepare_mobile(value: dict[str, Any]) -> str:
    """Make sure the mobile relay the tunnel fronts is installed and current.

    Returns the mobile install's running-build step when this call restarted a
    stale mobile daemon (review R1-3: `lop tunnel install` used to bounce the
    phone's relay without saying so), else ``""``.
    """
    from local_operator.mobile import install as mobile_install

    mobile = next(
        (h for h in value["record"]["harnesses"] if h["id"] == "local-operator" and h["enabled"]),
        None,
    )
    if mobile is None:
        return ""
    serving = mobile_install.health(mobile["port"]) and mobile_install.gate_closed(mobile["port"])
    # A HEALTHY MOBILE DAEMON ON AN OLD BUILD is not "prepared" (field finding,
    # 2026-11-18: the phone kept old code after an upgrade). A proven-stale one
    # goes through `install`, whose skip branch restarts it onto the new build;
    # an unproven one is left to `lop mobile install`, so a tunnel restart does
    # not also bounce the phone's relay on a guess.
    stale = bool(serving) and _mobile_build_is_stale()
    if serving and not stale:
        return ""
    result = mobile_install.install(port=mobile["port"])
    if not result.get("ok"):
        if stale and result.get("error"):
            # The build restart itself was refused: its keyed line names
            # `lop mobile restart`, which is the fix — not a re-install.
            raise ValueError(str(result["error"]))
        raise ValueError(
            "Mobile relay installation failed. Run lop mobile install; "
            "on Linux run lop mobile serve first."
        )
    return str(result.get("build") or "") if stale else ""


async def dispatch(args: argparse.Namespace) -> str:
    from local_operator.tunnels import install

    action = args.tunnel_command
    if action == "setup":
        from local_operator.tunnels.setup import command

        return await command(args)
    if action in {"billing", "activate"}:
        async with httpx.AsyncClient(trust_env=False) as client:
            selected = credential_id(getattr(args, "credential_id", None))
            api = RadientTunnels(selected, client)
            result = (
                await api.request("GET", "/billing")
                if action == "billing"
                else await _ensure_billing(api, args.accept_monthly_price)
            )
        if action == "billing" and getattr(args, "json", False):
            # Emit only the billing contract, never arbitrary provider fields.
            # A successful request proves this selected login is valid now.
            return json.dumps(
                {
                    "credential_id": selected,
                    "account_valid": True,
                    "positive_balance": _positive_balance(result),
                    "setup_ready": _positive_balance(result) and result.get("eligible") is True,
                    "billing": {
                        key: result.get(key)
                        for key in (
                            "active",
                            "eligible",
                            "monthly_cost_usd",
                            "monthly_price_usd",
                            "balance_usd",
                            "amount_due_usd",
                        )
                    },
                },
                allow_nan=False,
            )
        return _billing_summary(result)
    if action == "list":
        async with httpx.AsyncClient(trust_env=False) as client:
            records = await RadientTunnels(
                credential_id(getattr(args, "credential_id", None)), client
            ).request("GET")
        if isinstance(records, dict):
            records = records.get("tunnels", [])
        return "\n\n".join(_summary(record) for record in records) or "No Radient tunnels."
    if action in {"create", "connect", "configure"}:
        old: dict[str, Any] = {}
        if (config.directory() / "config.json").exists():
            old = config.load()
        if action == "create" and old.get("tunnel_id"):
            raise ValueError(
                "A tunnel is already configured. Use configure or revoke before creating another."
            )
        # Only the DEFAULT selection falls back from a stale pin; an explicit
        # `--credential-id` still goes through `credential_id` and fails loudly
        # when it names nothing. A pin whose row is gone (or is not a Radient
        # oauth row) must not be re-proposed: `credential_id(pin)` would then
        # answer "log in first" while a current login sits right there, which is
        # half of the loop issue #1711 describes (the other half: nothing ever
        # re-pointed the configuration at the new row).
        requested = getattr(args, "credential_id", None)
        if requested is None:
            # The cached record's owner is the same-account evidence a GONE pin
            # can still offer (`api.same_account_successor`); a dead-but-present
            # pin carries its own account on the row.
            cached = old.get("record")
            requested = usable_credential_id(
                old.get("credential_id"),
                owner_account=cached.get("owner_account_id") if isinstance(cached, dict) else None,
            )
        selected = credential_id(requested)
        gateway_port = config.port(
            getattr(args, "gateway_port", None)
            or old.get("gateway_port", config.DEFAULT_GATEWAY_PORT)
        )
        local_auth = old.get("opencode_basic")
        if args.opencode_auth_file:
            local_auth = _read_origin_auth(args.opencode_auth_file)
        async with httpx.AsyncClient(trust_env=False) as client:
            api = RadientTunnels(selected, client)
            if action in {"create", "connect"}:
                # A lost create response or reconnect is recovery, not a new
                # enrollment. The cloud replays the same owner/key reservation
                # and still rejects a genuinely new reservation without credit.
                # Do not strand an existing connector at zero credit while its
                # established subscription remains above the -$1 floor.
                recovering = (
                    action == "create" and (config.directory() / "create.json").exists()
                ) or (
                    action == "connect"
                    and old.get("credential_id") == selected
                    and old.get("tunnel_id") is not None
                    and (args.tunnel_id or old["tunnel_id"]) == old["tunnel_id"]
                )
                await _ensure_billing(api, args.accept_monthly_price, setup=not recovering)
            if action == "create":
                harnesses = _harnesses(args)
                if any(h["port"] == gateway_port for h in harnesses):
                    raise ValueError("Gateway and harness ports must differ.")
                payload = {
                    "name": args.name or socket.gethostname(),
                    "device_id": old.get("device_id", str(uuid.uuid4())),
                    "gateway_port": gateway_port,
                    "harnesses": harnesses,
                }
                # Retain a create intent before contacting the cloud. If its
                # response is lost, rerunning the same command reuses the key
                # and cannot silently provision/bill a second connector.
                pending = config.directory() / "create.json"
                candidate = {
                    "credential_id": selected,
                    "key": str(uuid.uuid4()),
                    "payload": payload,
                }
                config.private_write(pending, json.dumps(candidate), exclusive=True)
                intent = json.loads(pending.read_text())
                if intent["credential_id"] != selected:
                    raise ValueError("A create request for another login is pending.")
                payload["device_id"] = intent["payload"]["device_id"]
                if payload != intent["payload"]:
                    raise ValueError(
                        "A different create request is pending; retry its original arguments."
                    )
                try:
                    record = await api.request("POST", body=payload, idempotency_key=intent["key"])
                except RequestFailed as failure:
                    if failure.status != 409:
                        raise
                    record = await _adopt_conflicting_create(api, intent["payload"])
            elif action == "connect":
                identifier = args.tunnel_id or old.get("tunnel_id")
                if not identifier:
                    raise ValueError("Supply the tunnel ID shown in the Radient console.")
                try:
                    record = await api.request("GET", tunnel_path({"tunnel_id": identifier}))
                except RecordNotFound as failure:
                    # The stored record is evidence about the tunnel BEING READ
                    # only when it is the same one: `connect --tunnel-id B` while
                    # the config holds A must not blame A's owner for B's 404
                    # (review round 1, F1). A record-less dict composes the
                    # both-possibilities sentence instead.
                    stored = old if identifier == old.get("tunnel_id") else {}
                    raise ValueError(await _missing_record_message(api, stored)) from failure
                gateway_port = config.port(record["gateway_port"])
            else:
                if not old.get("tunnel_id"):
                    raise ValueError("Create or connect a tunnel first.")
                try:
                    current = await api.request("GET", tunnel_path(old))
                except RecordNotFound as failure:
                    raise ValueError(await _missing_record_message(api, old)) from failure
                if gateway_port != current["gateway_port"]:
                    # A remote ingress update reaches the existing cloudflared
                    # immediately, before a proof gateway can own the new port.
                    raise ValueError("Gateway port is fixed. Revoke and recreate to change it.")
                payload = {
                    "harnesses": _harnesses(args, current["harnesses"]),
                    "gateway_port": gateway_port,
                }
                if args.name:
                    payload["name"] = args.name
                if args.remote_enabled is not None:
                    if args.remote_enabled:
                        await _ensure_billing(api, args.accept_monthly_price)
                    payload["enabled"] = args.remote_enabled
                try:
                    record = await api.request("PATCH", tunnel_path(old), body=payload)
                except RecordNotFound as failure:
                    raise ValueError(await _missing_record_message(api, old)) from failure
        value = {
            "tunnel_id": record["id"],
            "credential_id": selected,
            "gateway_port": gateway_port,
            "device_id": record.get("device_id"),
            "record": record,
            "stopped": (
                bool(old.get("stopped"))
                if action == "configure"
                else action == "connect" and args.no_start
            ),
        }
        if old.get("tunnel_id") == record["id"] and old.get("credential_id") == selected:
            for key in ("cloudflared_path", "mobile_password"):
                if key in old:
                    value[key] = old[key]
        if local_auth is not None:
            value["opencode_basic"] = local_auth
        config.save(value)
        # Retain the intent until revocation. A concurrent create that began
        # before config.json was published must still reuse this reservation.
        if action == "connect" and not args.no_start:
            receipt = await dispatch(argparse.Namespace(tunnel_command="install"))
            return _summary(record) + "\n" + receipt
        return _summary(record) + "\nRun lop tunnel install to enable remote access on this device."
    value = config.load()
    if action == "status":
        # Self-heal first, silently: a parked connector plus a login that already
        # works (the operator re-authenticated before this build, or from another
        # surface) should not need a second command. This is the same call the
        # credential-write hook makes, so both paths agree on what re-arms.
        install.rearm_if_parked(provider="radient", credential_id=value["credential_id"])
        # The same read `report.local_payload` makes of the same key, because the
        # same hand is on the same file: a `config.json` that parses but carries
        # no `record` (hand-edited, or written by a build that stored it
        # elsewhere) is a configuration this command can still DESCRIBE — every
        # field `_summary` prints already defaults — not a bare
        # `KeyError: 'record'` rendered as a stack trace (review round 2, n2).
        stored = value.get("record")
        record = stored if isinstance(stored, dict) else {}
        source = "live"
        cloud_reason = ""
        try:
            async with httpx.AsyncClient(trust_env=False) as client:
                record = await RadientTunnels(value["credential_id"], client).request(
                    "GET", tunnel_path(value)
                )
        except (ValueError, httpx.HTTPError) as failure:
            # A network fault and an unusable login are different jobs for the
            # operator, and one shared line sent both to /login radient. Telling
            # them apart takes the classifier, not the exception class: a refresh
            # that could not reach Radient during this very request arrives as a
            # ValueError too (see `RadientTunnels.request`), and the cloud read is
            # unavailable in both cases, so this is the only surface that can.
            #
            # The read failing is not fatal to the command any more: the cached
            # record is still printed, now clearly marked as cached, and the
            # connector's own state is read from this device where the answer
            # actually is.
            source = "cached"
            cloud_reason = authorization_failure_reason(failure)
        connector = await report.connector_state(value)
        login = await report.login_verdict(value)
        payload = report.payload(
            value,
            record,
            source=source,
            cloud_reason=cloud_reason,
            connector=connector,
            login=login,
        )
        # Additive: the connector's recent relayed requests and their status
        # classes, read from the bounded file the gateway writes. This is the
        # evidence for "the phone says Not answering while this Mac looks fine":
        # an empty list while the phone is retrying means nothing reached here.
        payload["requests"] = request_log.read_tail(
            config.directory() / request_log.REQUEST_LOG_NAME
        )
        from local_operator.services import (
            stale_background_daemons,
            stale_daemon_status_line,
        )

        # ONE census read serves both forms, so `--json` (the TUI and report's
        # reader) cannot disagree with the human line (review R1-5). Additive
        # key: the generation the connector is PROVEN to still run, else null.
        rows = await asyncio.to_thread(stale_background_daemons)
        payload["running_build_stale"] = next(
            (d.generation for d in rows if d.name == "tunnel"), None
        )
        if getattr(args, "json", False):
            return json.dumps(payload, allow_nan=False)
        return _status_text(
            payload,
            record,
            source,
            stopped=bool(value.get("stopped")),
            stale_build=stale_daemon_status_line("tunnel", "lop tunnel restart", daemons=rows),
        )
    if action == "stop":
        value["stopped"] = True
        config.save(value)
        # A deliberate stop is not a park: the operator is not using the tunnel,
        # so every surface must stop describing a connector that is waiting on
        # them. Cleared here as well as in `run` because `bootout` can take the
        # process out without it ever reaching its own stopped branch.
        state.clear()
        try:
            install.action("stop")
        except (launchd.JobNotOurs, launchd.IdentityUnverifiable):
            # A REFUSAL IS NOT "NO SUPERVISED JOB" (review round 3, QA Q-2). The
            # branch below is right for the foreground case and was a false
            # success for this one: the identity guard declined, nothing was
            # called, and this printed "Stop requested …" with exit 0. Letting it
            # reach the outer handler prints the refusal's own sentence and exits
            # non-zero, which is what the operator needs to know. Both refusal
            # types, because "cannot tell" is a refusal too (round 4).
            raise
        except ValueError:
            return (
                "Stop requested; foreground connector checks within 10 seconds. "
                "Local sessions continue."
            )
        return "Remote connector stopped; local operator sessions continue."
    if action == "revoke":
        value["stopped"] = True
        config.save(value)
        state.clear()
        try:
            install.action("stop")
        except ValueError:
            pass
        async with httpx.AsyncClient(trust_env=False) as client:
            await RadientTunnels(value["credential_id"], client).request(
                "DELETE", tunnel_path(value)
            )
        install.uninstall()
        (config.directory() / "config.json").unlink(missing_ok=True)
        (config.directory() / "create.json").unlink(missing_ok=True)
        return "Tunnel revoked. Its public routes can no longer reach this device."
    if action == "uninstall":
        value["stopped"] = True
        config.save(value)
        state.clear()
        install.uninstall()
        return "Local connector uninstalled. Use lop tunnel revoke to delete cloud routes too."
    if action in {"install", "start", "restart"}:
        try:
            value["cloudflared_path"] = await asyncio.to_thread(
                cloudflared_binary, value.get("cloudflared_path")
            )
        except LocalPrerequisite:
            # The relay connector is built in: once /connect has offered it
            # (and the kill switch is off), cloudflared is a dual-run extra the
            # service uses when present, not a prerequisite for installing.
            if not await asyncio.to_thread(config.relay_offered):
                raise
        mobile_note = await asyncio.to_thread(_prepare_mobile, value)
        # User services do not inherit the terminal's environment. An explicit
        # foreground/Linux origin password stays in private local config;
        # Keychain-backed macOS installs need no redundant password copy.
        if os.environ.get("LOP_MOBILE_PASSWORD"):
            value["mobile_password"] = os.environ["LOP_MOBILE_PASSWORD"]
        value["stopped"] = False
        config.save(value)
        # The install's note: a connector that was restarted onto the new build,
        # or whose running build could not be confirmed (it used to be silent).
        note = ""
        if action == "install":
            note = await asyncio.to_thread(install.install)
        else:
            await asyncio.to_thread(install.action, action)
        started = (
            "Tunnel service started. Run lop tunnel status, then open your harness URL "
            "and log in with Radient."
        )
        # The mobile line is bare keyed copy naming "the running service"; the
        # "mobile:" prefix says which one, since the tunnel's own note may follow.
        notes = [f"mobile: {mobile_note}" if mobile_note else "", note]
        return "\n".join([*(n for n in notes if n), started])
    raise ValueError(
        "Use lop tunnel --help to create, configure, start, stop, or revoke remote access."
    )


def main(args: argparse.Namespace) -> int:
    if args.tunnel_command == "serve":
        from local_operator.tunnels.service import main as serve

        try:
            value = config.load()
            value["stopped"] = False
            config.save(value)
        except (OSError, ValueError):
            print("Create or connect a tunnel before starting its connector.", file=sys.stderr)
            return 1
        return serve()
    try:
        print(asyncio.run(dispatch(args)))
        return 0
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, httpx.HTTPError):
        print(
            "Tunnel operation failed; check network access and your Radient login.", file=sys.stderr
        )
        return 1


def mobile_action(
    action: str,
    accepted: str | None = None,
    *,
    selected: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> str:
    """The TUI calls this in a worker thread; CLI and slash flows cannot drift."""
    from local_operator.tunnels.arguments import add_parser

    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())

    async def run() -> str:
        if action in {"enable", "status"}:
            from local_operator.tunnels import setup

            if await asyncio.to_thread(setup.auto_reconnecting):
                # The post-sign-in run owns `setup.lock`: say so (a wait, no
                # command) rather than the stale paused step it is clearing, or an
                # `enable` that would only meet "setup is in progress". The desktop
                # routes answer the same plan (U10), so the TUI cannot disagree.
                return setup.text(setup.reconnecting_plan(), surface="tui")
            plan = (
                # A typed `/mobile enable` is the person asking for phone access
                # back, so it may lift a deliberate stop (`setup.apply`'s
                # `resume_stopped`); the auto-hook never reaches this function.
                await setup.apply(selected, accepted, progress=progress, resume_stopped=True)
                if action == "enable"
                else await setup.observe(selected)
            )
            return setup.text(plan, surface="tui", include_receipts=progress is None)
        args = ["tunnel", action]
        if action == "billing" and selected is not None:
            args += ["--credential-id", str(selected)]
        return await dispatch(parser.parse_args(args))

    try:
        return asyncio.run(run())
    except ValueError as exc:
        return str(exc)
    except (OSError, httpx.HTTPError):
        # This function only answers the TUI (`_cmd_mobile` shows its return
        # value verbatim), so the remedy is the TUI's own `/login radient`, keyed
        # like every other line of the card. It used to be hard-coded English
        # naming the shell command `lop login radient`, which a TUI user cannot
        # run where they are (#3958 review round 1, R2). The CLI's own failure
        # line lives in `main` above and is unchanged.
        from local_operator.i18n.keys import mobile_setup as ms

        return tr("mobile.setup")(ms.operation_failed_tui())
