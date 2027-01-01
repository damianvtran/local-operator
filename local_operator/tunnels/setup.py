"""Derived mobile setup: existing records are the journal, never a second store.

Observation cannot re-arm services (unlike legacy ``status``). Only explicit
apply advances the existing idempotent CLI operations; local prerequisites must
hold before even billing activation, since a failed install cannot undo a cloud
reservation or the user's price acceptance. Authentication/terms and software
installation remain outside this runner's authority.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import closing
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlsplit

import httpx

from local_operator import supervisors
from local_operator.async_http import tls_options
from local_operator.config_writer import nonblocking_file_claim
from local_operator.i18n.keys import mobile_setup as ms
from local_operator.i18n.messages import Msg
from local_operator.i18n.text import tr
from local_operator.mobile import install as mobile_install
from local_operator.network.credentials.offers import mask_label
from local_operator.owned_tasks import join_owned
from local_operator.providers.auth_store import (
    AuthStore,
    AuthStoreError,
    credential_identity,
)
from local_operator.tunnels import api, autosetup, config, install, report
from local_operator.tunnels.api import (
    RadientTunnels,
    credential_id,
    usable_credential_id,
)
from local_operator.tunnels.service import cloudflared_binary, tunnel_path

_t = tr("mobile.setup")

# All in-process owners share this guard; the kernel claim below also excludes
# a separate CLI process against the same journal. Never keyed by credential:
# two accounts still contend for one machine's connector/configuration.
_APPLY_GUARD = threading.Lock()


class CorruptSetupIntent(ValueError):
    """An existing create journal cannot safely identify its original request."""


def _pending_intent(*, configured: bool) -> dict[str, Any]:
    # A completed config outranks its unused old intent. Reading/validating that
    # file on a healthy setup could turn harmless leftover corruption into a
    # service repair or account-choice prompt. Never overwrite or repair either.
    path = config.directory() / "create.json"
    if configured or not path.exists():
        return {}
    try:
        intent = json.loads(path.read_text())
        if not isinstance(intent, dict):
            raise ValueError
        owner = intent.get("credential_id")
        if not isinstance(owner, int) or isinstance(owner, bool) or owner < 1:
            raise ValueError
        if not isinstance(intent.get("key"), str) or not intent["key"]:
            raise ValueError
        payload = intent.get("payload")
        if not isinstance(payload, dict):
            raise ValueError
        if any(
            not isinstance(payload.get(k), str) or not payload[k] for k in ("name", "device_id")
        ):
            raise ValueError
        config.port(payload.get("gateway_port"))
        harnesses = payload.get("harnesses")
        if not isinstance(harnesses, list) or not harnesses:
            raise ValueError
        for harness in harnesses:
            if not isinstance(harness, dict) or not isinstance(harness.get("id"), str):
                raise ValueError
            if not harness["id"] or not isinstance(harness.get("enabled"), bool):
                raise ValueError
            config.port(harness.get("port"))
    except (ValueError, TypeError):
        # Fixed copy only: even a malformed journal may contain private fields.
        # The caller gets a typed refusal, never AttributeError or raw JSON.
        raise CorruptSetupIntent(_t(ms.corrupt_intent())) from None
    return intent


class SetupInProgress(ValueError):
    """Another owner still holds this machine's mutation journal."""


async def apply(
    selected: int | None = None,
    accepted: str | None = None,
    *,
    progress: Callable[[str], None] | None = None,
    on_claim: Callable[[], None] | None = None,
    resume_stopped: bool = False,
) -> dict[str, Any]:
    """Observe, then perform the next ready step under `setup.lock`.

    ``on_claim`` runs once `setup.lock` is HELD and before any mutation: it is
    how the unattended run journals ``running`` only while it really owns the
    lock (#3945 round 1, R1), so a run that loses the claim never claims to be
    the one reconnecting.

    ``resume_stopped`` is THE ONLY signal that may bring back a tunnel the
    operator deliberately stopped (`lop tunnel stop`, `/mobile stop`). It means
    "a person just pressed the button": exactly two callers set it, the desktop
    route's POST (a click on the setup card; the renderer's polls are GETs that
    never apply) and the TUI's typed `/mobile enable`. `command` — the CLI and
    the post-sign-in `--no-spend` auto-hook it serves — never does, and
    `test_auto_hook_never_resumes_a_stopped_tunnel` pins that. Without it a
    stopped tunnel is reported (step ``stopped``) and nothing is written.

    Resuming spends nothing by itself: the plan beneath the stop goes through
    the same `_unaccepted_price` gate as every run, so a tunnel that needs a
    price accepted or credit added answers that step (``accept_quote`` /
    ``add_credit``) and the stop stays in place until a run can really proceed.
    """
    plan = await observe(selected, resume_stopped=resume_stopped)
    if plan["step"] == "stopped":
        # Ready on the surfaces (the button is the fix), never advanced without
        # the person's signal: no claim, no lease file, no write.
        return plan
    if (
        plan["verified"]
        or not plan["ready"]
        or (
            plan.get("activation_required") and not _same_price(accepted, plan["monthly_price_usd"])
        )
    ):
        # Read-only/healthy cases must not create a lease file as a hidden write.
        return await _apply(selected, accepted, progress=progress, initial_plan=plan)
    if not _APPLY_GUARD.acquire(blocking=False):
        raise SetupInProgress(_t(ms.in_progress()))
    try:
        with nonblocking_file_claim(config.directory() / "setup.lock") as acquired:
            if not acquired:
                raise SetupInProgress(_t(ms.in_progress()))
            # A setup run may change the very state the connector's cached
            # inactive cause describes (R3 invariant: invalidated on a run).
            from local_operator.tunnels.service import invalidate_refinement

            invalidate_refinement()
            if on_claim is not None:
                on_claim()
            operation = asyncio.create_task(
                _apply(selected, accepted, progress=progress, resume_stopped=resume_stopped)
            )
            # Reobserve under the claim, and drain even a repeatedly cancelled
            # response before its lease can be released around blocking install.
            return await join_owned(operation)
    finally:
        _APPLY_GUARD.release()


def _plan(step: str, remedy: str, **fields: Any) -> dict[str, Any]:
    return {
        "step": step,
        "ready": False,
        "verified": False,
        "remedy": remedy,
        "receipts": [],
        "url": None,
        **fields,
    }


def _price(value: object) -> str | None:
    # Provider responses are not transcript-safe. Only finite nonnegative money
    # crosses the setup contract; arbitrary response fields and errors do not.
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return str(amount) if amount.is_finite() and amount >= 0 else None


def _same_price(accepted: object, current: object) -> bool:
    left, right = _price(accepted), _price(current)
    return left is not None and right is not None and Decimal(left) == Decimal(right)


def _lift_deliberate_stop() -> None:
    """Clear `stopped` in the tunnel configuration, keeping every other key.

    Called only under `setup.lock` by a run that carries the person's
    ``resume_stopped`` signal. Re-read just before the save, like every writer
    of this file: a configuration that is no longer stopped is left alone.
    """
    current = config.load()
    if current.get("stopped"):
        config.save({**current, "stopped": False})


def _unaccepted_price(plan: dict[str, Any], accepted: str | None) -> dict[str, Any] | None:
    """The plan to report while the price on offer is not the accepted one.

    ONE copy for both call sites in :func:`_apply`: the plan it was handed, and
    the FRESH plan re-observed after a re-point. The second is why this is a
    function at all — a re-point plan is built before any upstream read (its
    quote only exists after the pin moves), so it cannot carry
    ``activation_required``, and a gate that ran once at the top let the billing
    stage dispatch ``tunnel activate`` with ``accepted=None`` (#3651).
    """
    if not plan.get("activation_required") or _same_price(accepted, plan.get("monthly_price_usd")):
        return None
    # Nothing accepted yet, or no readable price to compare against: wait for an
    # explicit acceptance instead of inventing a moved quote for the operator.
    current = plan.get("monthly_price_usd")
    if accepted is None or current is None:
        return {**plan, "ready": False}
    return {
        **plan,
        "step": "quote_changed",
        "ready": False,
        "accepted_price_usd": _price(accepted),
        "remedy": _t(ms.quote_changed(accepted=str(_price(accepted)), current=str(current))),
    }


def _cloudflared_preflight(configured: str | None = None) -> str:
    # Existing connector capability probe protects --token-file. Setup also
    # binds the documented minimum version instead of trusting feature text
    # from an older/backported binary as permission to mutate cloud resources.
    try:
        binary = cloudflared_binary(configured)
        result = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("cloudflared prerequisite unavailable") from exc
    match = re.search(r"cloudflared version (\d+)\.(\d+)\.(\d+)", result.stdout)
    if result.returncode or not match or tuple(map(int, match.groups())) < (2025, 4, 0):
        raise ValueError("cloudflared minimum version is 2025.4.0")
    return binary


def _identity_label(selected: int) -> str:
    # Share credential disclosure's whitelist and masking; never serialize a
    # login payload or the fresh /me response into a setup receipt.
    with closing(AuthStore()) as store:
        row = store.get_credential(selected)
        identity = credential_identity(row) if row is not None else None
    return mask_label(identity) if identity else _t(ms.identity_unavailable())


def _mobile_preflight(value: dict[str, Any], pending: dict[str, Any]) -> bool:
    # Mirror _prepare_mobile's healthy-origin skip, including its auth gate.
    # Otherwise require the installer's guard without a build, password write
    # or service start: source installs prepare mobile with normal tool approval
    # BEFORE a billing/reservation POST. The existing verifier is bounded.
    record = value.get("record") or pending.get("payload") or {}
    mobile = next((h for h in record.get("harnesses", []) if h.get("id") == "local-operator"), None)
    if mobile and not mobile.get("enabled"):
        return False
    port = mobile.get("port") if mobile else mobile_install.DEFAULT_PORT
    if mobile_install.health(port) and mobile_install.gate_closed(port):
        return True
    ok, _private_detail = mobile_install.ensure_bundle(build=False)
    return ok


def _mobile_url(record: dict[str, Any]) -> str | None:
    for harness in record.get("harnesses", []):
        if harness.get("id") == "local-operator" and harness.get("enabled"):
            hostname = harness.get("hostname")
            if not isinstance(hostname, str) or not hostname:
                continue
            if not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?", hostname):
                continue
            parsed = urlsplit("https://" + hostname)
            if (
                parsed.hostname == hostname
                and parsed.username is None
                and not parsed.path
                and not parsed.query
                and not parsed.fragment
            ):
                return "https://" + hostname
    return None


def local_credential_choices() -> list[dict[str, Any]]:
    """Read-only identity whitelist shared by the local poll and transport."""
    with closing(AuthStore(read_only=True)) as store:
        rows = [r for r in store.list_credentials("radient") if r.credential_type == "oauth"]
    return [
        {
            "id": row.id,
            "identity_label": mask_label(credential_identity(row) or "")
            or _t(ms.identity_unavailable()),
        }
        for row in rows
    ]


def _read_only_successor(value: dict[str, Any], pin: object) -> int | None:
    """``pin``'s provable same-account successor, resolved WITHOUT writing (#3520).

    :func:`api.usable_credential_id` answers the same question for the fresh
    plan, but through the WRITABLE store, whose constructor creates the auth
    database, its WAL and its schema. The desktop poll may do none of that
    (:func:`observe_local`'s contract), so the same proof runs over a
    ``read_only=True`` handle: every step of it is a store read, and an absent
    database reads as an empty store. A store that cannot answer answers
    ``None`` — the poll then keeps the honest plan it already had rather than
    failing the whole affordance over a question it can live without.

    ``owner_account`` is the cached record's ``owner_account_id``: for a pin
    whose row is GONE it is the only same-account evidence left, and for a dead
    row it must agree with the row's own account or the proof declines.
    """
    if not isinstance(pin, int) or isinstance(pin, bool):
        return None
    record = value.get("record")
    cached_owner = record.get("owner_account_id") if isinstance(record, dict) else None
    owner = cached_owner if isinstance(cached_owner, str) and cached_owner.strip() else None
    try:
        return api.same_account_successor(pin, owner_account=owner, read_only=True)
    except (AuthStoreError, OSError, ValueError):
        return None


def _read_observe_local_snapshot() -> tuple[dict[str, Any], Any, int | None, list[dict[str, Any]]]:
    """Read local tunnel config, intent, successor and credential choices off-loop.

    Executed via ``asyncio.to_thread`` from :func:`observe_local` so the desktop
    poll (``GET /v1/desktop/tunnel/setup``) never blocks the event loop on
    filesystem I/O or a busy SQLite ``AuthStore`` lock. Module-level helpers
    are looked up dynamically so test monkeypatches apply unchanged.
    """
    value = config.load() if (config.directory() / "config.json").exists() else {}
    pending = _pending_intent(configured=bool(value))
    pin = value.get("credential_id") if value else pending.get("credential_id")
    # A dead or gone pin with a provable same-account successor is reported as
    # the plan's own credential HERE too (issue #3520), through the read-only
    # store: this is the surface the desktop polls, and it must never tick
    # between `owner_missing` (this poll) and `repoint` (the fresh plan).
    successor = _read_only_successor(value, pin)
    choices = local_credential_choices()
    return value, pin, successor, choices


async def observe_local(selected: int | None = None) -> dict[str, Any]:
    """Poll-on-open facts without upstream reads, refreshes or store writes.

    A cached active record is not a verified route. Even a connected loopback
    probe cannot supply fresh billing/account/cloud authority to a desktop poll.
    Metadata-only AuthStore is intentional: its constructor cannot create an
    auth database or mutate WAL/schema while merely opening this affordance.
    """
    value, pin, successor, choices = await asyncio.to_thread(_read_observe_local_snapshot)
    effective = successor if successor is not None else pin
    fields: dict[str, Any] = {
        "configured": bool(value),
        "credential_choices": choices,
        "credential_id": selected if selected is not None else effective,
    }
    # The guard is about which row would carry the tunnel, so it compares
    # against the RESOLVED id: the desktop's run posts the id this plan named,
    # which for a dead pin is the successor, and rejecting it as an account
    # switch would refuse the repair the plan just offered. An explicit PIN is
    # not a switch either — it is the id the repair moves — so it is allowed
    # through to the state below, which answers `login` or the re-point itself.
    if pin is not None and selected is not None and selected not in (pin, effective):
        return _plan("owner_choice", _t(ms.owner_mismatch()), **fields)
    requested = selected if selected is not None else effective
    matches = [r for r in choices if requested is None or r["id"] == requested]
    if len(matches) != 1:
        return _plan(
            (
                "owner_missing"
                if pin is not None and not matches
                else "owner_choice" if len(matches) > 1 else "login"
            ),
            _t(ms.owner_missing()) if pin is not None and not matches else _t(ms.choose_login()),
            **fields,
        )
    fields.update(credential_id=matches[0]["id"], identity_label=matches[0]["identity_label"])
    if value.get("stopped"):
        # `install._repoint_pin` declines a stopped tunnel on purpose, so the
        # plan must not offer an action the repair would refuse: the connector's
        # own start-time heal moves the pin when the operator resumes, and the
        # identity line still names the live successor. READY: the fix is the
        # surface's own "turn it back on" button, whose click (and only that)
        # `apply(resume_stopped=True)` honours.
        return _plan("stopped", _t(ms.stopped()), ready=True, **fields)
    if value and successor is not None:
        return _plan(
            "repoint",
            _t(ms.repoint()),
            ready=True,
            **fields,
        )
    if value:
        # A poll must remain loopback-only even with malformed local config;
        # do not interpolate an unchecked authority/userinfo string into a URL.
        value = {**value, "gateway_port": config.port(value.get("gateway_port"))}
        fields["connector"] = await report.connector_state(value)
        blocked = _client_update_plan(fields["connector"], fields)
        if blocked is not None:
            return blocked
    return _plan("quote_unread", _t(ms.quote_unread()), **fields)


def _read_observe_preamble(
    selected: int | None,
) -> tuple[
    dict[str, Any] | None,
    tuple[dict[str, Any], dict[str, Any], Any, int | None, int, str] | None,
]:
    """Read local config, pending intent, pinned/selected credential and label off-loop.

    Executed via ``asyncio.to_thread`` from :func:`observe` so local disk and
    SQLite ``AuthStore`` reads never block the event loop. Looks up module
    globals dynamically so test monkeypatches apply unchanged.
    """
    value: dict[str, Any] = {}
    if (config.directory() / "config.json").exists():
        value = config.load()
    pending = _pending_intent(configured=bool(value))
    pin = value.get("credential_id") if value else pending.get("credential_id")
    # Resolve the pin through the SAME-ACCOUNT proof, with the cached record's
    # owner as evidence (issue #3520). Without ``owner_account`` a pin whose row
    # is gone answers `owner_missing` even when the very same account has a live
    # newer row on this device — and the only remedy left is a terminal command
    # a desktop operator cannot run. A dead (grant-refused) row carries its own
    # account id, a gone one keeps only what the record remembered, so both are
    # needed: the row wins and the record must agree when it has one.
    record = value.get("record")
    cached_owner = record.get("owner_account_id") if isinstance(record, dict) else None
    owner = cached_owner if isinstance(cached_owner, str) and cached_owner.strip() else None
    usable = usable_credential_id(pin, owner_account=owner) if pin is not None else None
    if pin is not None and usable is None:
        return _plan("owner_missing", _t(ms.owner_missing())), None
    # `usable` is the successor when the pin is dead or gone, else the pin
    # itself; it is therefore the credential this plan is ABOUT, and the
    # account-switch guard compares against it. The desktop's run posts the id
    # the plan named, so comparing against the dead pin would answer
    # `owner_choice` to the repair the plan just offered. The pin itself is
    # allowed through too: an explicit pin is the id the repair moves, not a
    # switch (base carried it past this guard and answered `login`).
    effective = usable if usable is not None else pin
    if pin is not None and selected is not None and selected not in (pin, effective):
        return _plan("owner_choice", _t(ms.owner_mismatch())), None
    try:
        resolved = credential_id(selected if selected is not None else effective)
    except ValueError:
        with closing(AuthStore()) as store:
            choices = [
                row.id
                for row in store.list_credentials("radient")
                if row.credential_type == "oauth"
            ]
        return (
            _plan(
                "owner_choice" if len(choices) > 1 else "login",
                _t(ms.choose_login()) if len(choices) > 1 else _t(ms.login()),
                credential_choices=choices,
            ),
            None,
        )
    return None, (value, pending, pin, usable, resolved, _identity_label(resolved))


async def observe(selected: int | None = None, *, resume_stopped: bool = False) -> dict[str, Any]:
    """Read fresh owner/billing/route and local health without service writes.

    ``resume_stopped`` (see `apply`) reads a deliberately stopped tunnel as the
    tunnel beneath the stop — its login, quote and billing — and marks the plan
    ``resuming`` so `_apply` lifts the stop under its claim before anything
    else runs. Still read-only here.
    """
    from local_operator.tunnels.cli import _positive_balance

    early_plan, local_state = await asyncio.to_thread(_read_observe_preamble, selected)
    if early_plan is not None:
        return early_plan
    assert local_state is not None
    value, pending, pin, usable, selected, identity_label = local_state
    fields: dict[str, Any] = {
        "credential_id": selected,
        "configured": bool(value),
        "identity_label": identity_label,
    }
    if value.get("stopped"):
        # A stopped tunnel is one the operator is not using: `install._repoint_pin`
        # declines it on purpose and the connector's own start-time heal moves the
        # pin when it is resumed, so offering a re-point here would promise an
        # action the repair refuses. The successor still names the identity line,
        # because that is the row a resumed connector will use. Ready, as in
        # `observe_local`: the click that resumes it is the remedy.
        if not resume_stopped:
            return _plan("stopped", _t(ms.stopped()), ready=True, **fields)
        fields["resuming"] = True
    if value and usable is not None and usable != pin:
        # A provable successor, an existing configuration and a tunnel in use:
        # the re-point is a READY step, so the desktop renders its primary
        # control and `_apply` performs it. Nothing else is claimed here — the
        # quote, the cloud record and activation state are all still unread, and
        # the ordinary flow re-observes after the pin moves.
        return _plan(
            "repoint",
            _t(ms.repoint()),
            ready=True,
            **fields,
        )
    if value:
        login = await report.login_verdict(value)
        if login.get("state") != "ok":
            return _plan("login", _t(ms.login()), **fields)
    try:
        async with httpx.AsyncClient(trust_env=False, **tls_options()) as client:
            api = RadientTunnels(selected, client)
            account = await api.account_id()
            quote = await api.request("GET", "/billing")
            record = await api.request("GET", tunnel_path(value)) if value else {}
    except (ValueError, OSError, httpx.HTTPError) as failure:
        return _plan(*_unreadable_step(failure), **fields)
    if not account or not isinstance(quote, dict) or not isinstance(record, dict):
        return _plan("account", _t(ms.invalid_response()), **fields)
    old_record = value.get("record")
    old_owner = old_record.get("owner_account_id") if isinstance(old_record, dict) else None
    owner = record.get("owner_account_id")
    if (old_owner is not None and old_owner != account) or (owner is not None and owner != account):
        return _plan("owner_choice", _t(ms.owner_mismatch()), **fields)
    if value and (
        not isinstance(record.get("harnesses"), list)
        or any(not isinstance(h, dict) for h in record["harnesses"])
    ):
        return _plan("account", _t(ms.invalid_response()), **fields)
    fields.update(
        account_valid=True,
        positive_balance=_positive_balance(quote),
        activation_required=quote.get("eligible") is not True,
        monthly_price_usd=_price(quote.get("monthly_price_usd")),
        cloud_active=record.get("status") == "active",
    )
    # A healthy configuration is observed, never configured again. Cloud active
    # alone is insufficient: the closed origin gate and actual connector matter.
    if value:
        connector = await report.connector_state(value)
        if fields["cloud_active"]:
            blocked = _client_update_plan(connector, fields)
            if blocked is not None:
                return blocked
        harness = next(
            (
                h
                for h in record.get("harnesses", [])
                if h.get("id") == "local-operator" and h.get("enabled")
            ),
            None,
        )
        port = harness.get("port") if harness else None
        if isinstance(port, int) and not isinstance(port, bool):
            healthy, closed = await asyncio.to_thread(
                lambda: (mobile_install.health(port), mobile_install.gate_closed(port))
            )
        else:
            healthy, closed = None, False
        url = _mobile_url(record)
        gateway_healthy = await asyncio.to_thread(install.gateway_answers)
        if (
            connector.get("state") == "connected"
            and record.get("status") == "active"
            and gateway_healthy
            and healthy is not None
            and closed
            and url
        ):
            return _plan(
                "complete", _t(ms.complete()), ready=True, verified=True, url=url, **fields
            )
        if record.get("enabled") is False:
            # Switched off in the Radient console. NOT a ready step: setup's
            # `configure --enable` could flip it back, but the owner turned it off
            # where they manage it, and an automatic run (the post-sign-in hook)
            # must never override that choice. The console is the remedy.
            return _plan("disabled", _t(_disabled_copy(fields)), url=None, **fields)
    if (
        fields["activation_required"]
        and quote.get("active") is True
        and not fields["positive_balance"]
    ):
        # LAPSED, not never-activated (the split of `activation_required`): the
        # quote was accepted once and the balance no longer covers it. Accepting
        # the price again is not the fix and would ask for a second purchase
        # decision; adding credit is, and the connector resumes by itself.
        # Active-but-ineligible WITH credit (a re-acceptance after a price change)
        # is not lapsed: it falls through to the quote step below (#3945 round 1,
        # R4), the same rule `service.refine_inactive` applies.
        return _plan("billing_lapsed", _t(_billing_lapsed_copy(fields)), **fields)
    # An interrupted create reuses its reservation rather than treating renewal
    # as a new enrollment. It still needs a fresh valid account and quote.
    if not fields["positive_balance"] and not pending:
        return _plan("balance", _t(ms.balance()), **fields)
    # Optional once this device's last /connect offered the AWS relay (and the
    # `tunnel.transport: cloudflare` kill switch is off): the built-in relay
    # connector needs no external binary, so a missing cloudflared must not
    # block setup. Without that marker the preflight is exactly as before.
    if not await asyncio.to_thread(config.relay_offered):
        try:
            await asyncio.to_thread(_cloudflared_preflight, value.get("cloudflared_path"))
        except (ValueError, OSError):
            return _plan("cloudflared", _t(ms.cloudflared()), **fields)
    if supervisors.supervisor() is None:
        return _plan("supervisor", install.NO_SUPERVISOR_ERROR, **fields)
    if not await asyncio.to_thread(_mobile_preflight, value, pending):
        return _plan("mobile_bundle", _t(ms.mobile_bundle()), **fields)
    if fields["activation_required"]:
        if fields["monthly_price_usd"] is None:
            return _plan("quote", _t(ms.price_unavailable()), **fields)
        command = (
            f"lop tunnel setup apply --credential-id {selected} "
            f"--accept-monthly-price {fields['monthly_price_usd']}"
        )
        return _plan("quote", _t(ms.quote()), ready=True, apply_command=command, **fields)
    command = f"lop tunnel setup apply --credential-id {selected}"
    if value and not fields["cloud_active"]:
        # Suspended with billing in order: the ordinary run (`configure
        # --enable`, install, verify) reconnects it and spends nothing. Its own
        # step so the surfaces can say "Reconnect" rather than "Set up".
        return _plan("reconnect", _t(ms.reconnect()), ready=True, apply_command=command, **fields)
    return _plan("apply", _t(ms.apply(command=command)), ready=True, **fields)


def _billing_lapsed_copy(plan: dict[str, Any]) -> Msg:
    """Lapsed-credit copy that stays true for a blocked resume.

    The ordinary sentence promises phone access "reconnects by itself": true for
    a running tunnel, whose connector retries once credit lands. A resume
    (``resuming``: a click or `/mobile enable` on a deliberately STOPPED tunnel)
    that billing blocks keeps the stop on purpose (`_apply` never lifts it for a
    plan that is not ready), so nothing reconnects until the person turns phone
    access back on again (#3958 QA round 1, Q1). Shared by the CLI/TUI sentence
    and the desktop's `_PLAIN_REMEDY`, so the surfaces cannot disagree.
    """
    return ms.billing_lapsed_resume() if plan.get("resuming") else ms.billing_lapsed()


def _disabled_copy(plan: dict[str, Any]) -> Msg:
    """Console-switch copy that stays true for a blocked resume.

    Same reason as `_billing_lapsed_copy`: a stopped tunnel stays stopped after
    the console switch is turned back on, so the copy must not promise that it
    reconnects by itself.
    """
    return ms.disabled_resume() if plan.get("resuming") else ms.disabled()


def _client_update_plan(connector: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any] | None:
    from local_operator.tunnels import gateway

    # GET polling does not negotiate bootstrap. Preserve a known 426 while the
    # explicit override still forbids the relay, rather than calling it a login
    # failure or offering setup that cannot succeed. After it is cleared, this
    # capability-advertising build may reobserve/reconnect on an explicit action.
    if (
        connector.get("reason") == gateway.CLIENT_UPGRADE_REQUIRED
        and config.transport_override() == config.TRANSPORT_CLOUDFLARE
    ):
        return _plan(
            "client_update", gateway.terminal_detail(gateway.CLIENT_UPGRADE_REQUIRED, ""), **fields
        )
    return None


def _unreadable_step(failure: BaseException) -> tuple[str, str]:
    """The ``(step, remedy)`` for a fresh read that did not complete.

    It used to be one `account` step for every cause, which told a person whose
    laptop had just changed networks to check their Radient account. The
    connector's own classifier already separates "never reached Radient" and
    "Radient answered with its own error" from a real account problem, so the
    same function decides here and the two surfaces cannot disagree. Both new
    steps are waits (`wait_network`, `wait_radient`): no button, because the
    relay's backoff and the supervisor already reconnect once the network or
    Radient is back.
    """
    from local_operator.tunnels import gateway
    from local_operator.tunnels.service import authorization_failure_reason

    reason = authorization_failure_reason(failure)
    if reason == gateway.CLIENT_UPGRADE_REQUIRED:
        return "client_update", gateway.terminal_detail(reason, "")
    if reason in (gateway.UNREACHABLE, gateway.CONTROL_PLANE_TIMEOUT):
        return "network", _t(ms.network())
    if reason == gateway.SERVER_UNAVAILABLE:
        return "radient_unavailable", _t(ms.radient_unavailable())
    return "account", _t(ms.account_failed())


async def _apply(
    selected: int | None = None,
    accepted: str | None = None,
    *,
    progress: Callable[[str], None] | None = None,
    initial_plan: dict[str, Any] | None = None,
    resume_stopped: bool = False,
) -> dict[str, Any]:
    """Advance under an owned claim; blocked observations never take a claim."""
    from local_operator.tunnels.arguments import add_parser
    from local_operator.tunnels.cli import dispatch

    plan = (
        initial_plan
        if initial_plan is not None
        else await observe(selected, resume_stopped=resume_stopped)
    )
    if plan["verified"] or not plan["ready"] or plan["step"] == "stopped":
        return plan
    gated = _unaccepted_price(plan, accepted)
    if gated is not None:
        return gated
    if plan.get("resuming"):
        # The person asked for phone access back and the plan beneath the stop
        # can proceed without a purchase decision (the gate above): lift the
        # deliberate stop FIRST, because every stage below honours it —
        # `_repoint_pin` declines a stopped tunnel, and the connector's own
        # start-time heal only runs once it is started again.
        await asyncio.to_thread(_lift_deliberate_stop)
    selected = plan["credential_id"]
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    receipts: list[str] = []
    receipt_steps: list[str] = []
    stage = "prerequisites"
    billing = "not_activated" if plan.get("activation_required") else "already_active"
    reservation = "existing" if plan["configured"] else "not_requested"

    def phase(message: str) -> None:
        if progress:
            progress(message)

    def receipt(message: str) -> None:
        receipts.append(message)
        receipt_steps.append(stage)
        if progress:
            progress(message)

    try:
        if plan.get("step") == "repoint":
            # THE ORDER IS THE FIX (issue #3520). Every stage below reads the pin
            # out of `config.json` (install starts the connector with it, and
            # `tunnel configure` WRITES that file from scratch), so the pin has
            # to move BEFORE any of them runs. The move itself is the shared
            # file-side heal, not a hand-rolled write and not a bare
            # `tunnel configure`: `_repoint_pin` proves the successor under
            # compare-and-swap and keeps every other key — `cloudflared_path`
            # and `mobile_password` among them, which a bare configure drops
            # (#3519), silently breaking a cloud-active tunnel that needs no
            # re-configuration at all.
            stage = "configuration"
            phase(_t(ms.configuring()))
            moved = await asyncio.to_thread(
                install._repoint_pin,
                fresh_id=None,
                trigger=install.HEAL_TRIGGER_SETUP_REPOINT,
            )
            if moved is None:
                # The proof can vanish between the plan and this run: the
                # successor row was deleted (a logout), a second same-account
                # row appeared, or a concurrent configure moved the pin. Never
                # claim success and never carry on against the dead pin — report
                # the state that is true NOW, which is also what a retry will
                # plan from.
                fresh = await observe(selected)
                if fresh.get("step") == "repoint":
                    fresh = {**fresh, "step": "failed", "ready": False, "remedy": _t(ms.failed())}
                return {**fresh, "receipts": receipts, "receipt_steps": receipt_steps}
            receipt(_t(ms.repointed(id=str(moved[1]))))
            selected = moved[1]
            plan = await observe(selected)
            billing = "not_activated" if plan.get("activation_required") else "already_active"
            reservation = "existing" if plan["configured"] else "not_requested"
            if plan["verified"] or not plan["ready"]:
                # Re-pointed, and nothing else to advance: return the ordinary
                # outcome for the moved pin (the receipt above stays, because a
                # completed re-point is not rolled back).
                return {
                    **plan,
                    "receipts": receipts,
                    "receipt_steps": receipt_steps,
                    "billing_outcome": billing,
                    "reservation_outcome": reservation,
                }
            gated = _unaccepted_price(plan, accepted)
            if gated is not None:
                # The same gate the entry above applied, for the plan we have NOW:
                # this account's activation state was unreadable before the pin
                # moved, so without it the billing stage would activate a price
                # nobody accepted. The completed re-point still stands.
                return {
                    **gated,
                    "receipts": receipts,
                    "receipt_steps": receipt_steps,
                    "billing_outcome": billing,
                    "reservation_outcome": reservation,
                }
        if plan.get("activation_required"):
            stage = "billing"
            billing = "unconfirmed"
            phase(_t(ms.activating()))
            # Keep activation as its own receipt: a failed reservation cannot
            # undo billing that the user already accepted and the server applied.
            args = [
                "tunnel",
                "activate",
                "--credential-id",
                str(selected),
                "--accept-monthly-price",
                str(accepted),
            ]
            await dispatch(parser.parse_args(args))
            receipt(_t(ms.billing_activated()))
            billing = "activated"
            plan = {**plan, "activation_required": False}
        value = config.load() if plan["configured"] else {}
        if not value:
            stage = "reservation"
            reservation = "unconfirmed"
            phase(_t(ms.reserving()))
            # Reuse the ORIGINAL payload as well as the existing key: hostname
            # changes between attempts must not make a lost response unresumable.
            args = ["tunnel", "create", "--credential-id", str(selected)]
            pending = config.directory() / "create.json"
            if pending.exists():
                payload = json.loads(pending.read_text())["payload"]
                args += ["--name", payload["name"], "--gateway-port", str(payload["gateway_port"])]
                for name, flag in (("local-operator", "mobile"), ("opencode", "opencode")):
                    harness = next((h for h in payload["harnesses"] if h["id"] == name), None)
                    if harness:
                        args += [f"--{flag}-port", str(harness["port"])]
                        if not harness["enabled"]:
                            args += [f"--no-{flag}"]
            if accepted is not None:
                args += ["--accept-monthly-price", accepted]
            await dispatch(parser.parse_args(args))
            receipt(_t(ms.reserved()))
            reservation = "saved"
        elif plan.get("activation_required") or not plan.get("cloud_active"):
            stage = "configuration"
            phase(_t(ms.configuring()))
            args = ["tunnel", "configure", "--enable", "--credential-id", str(selected)]
            if accepted is not None:
                args += ["--accept-monthly-price", accepted]
            await dispatch(parser.parse_args(args))
            receipt(_t(ms.activated()))
        stage = "installation"
        phase(_t(ms.installing()))
        await dispatch(parser.parse_args(["tunnel", "install"]))
        receipt(_t(ms.installed()))
        # Startup is asynchronous. Bound observation without inventing a URL or
        # turning a starting connector into a success claim.
        stage = "verification"
        phase(_t(ms.verifying()))
        for attempt in range(5):
            plan = await observe(selected)
            if plan["verified"]:
                break
            if attempt < 4:
                await asyncio.sleep(1)
        if not plan["verified"]:
            plan = {**plan, "step": "verification", "ready": False, "remedy": _t(ms.verification())}
    except (ValueError, OSError, httpx.HTTPError, KeyError, TypeError) as failure:
        # Error bodies, saved records and connector tokens never enter a receipt.
        # Earlier successes remain visible so retry is not mistaken for rollback.
        # A lost activation response is NOT proof that billing rolled back.
        # One fresh observation may confirm eligibility or a moved quote, without
        # carrying an arbitrary exception/provider response into the transcript.
        moved_quote = False
        if stage == "billing":
            fresh = await observe(selected)
            if fresh.get("account_valid"):
                moved_quote = (
                    accepted is not None
                    and fresh.get("activation_required")
                    and not _same_price(accepted, fresh.get("monthly_price_usd"))
                )
                if fresh.get("activation_required") is False:
                    billing = "activated"
                elif moved_quote:
                    billing = "not_activated"
                plan = fresh
        if stage == "reservation":
            if (config.directory() / "config.json").exists():
                reservation = "saved"
            elif not (config.directory() / "create.json").exists():
                reservation = "not_requested"
        plan = {
            **plan,
            "step": "quote_changed" if moved_quote else "failed",
            "accepted_price_usd": _price(accepted),
            "failure_stage": stage,
            "ready": False,
            "verified": False,
            "url": None,
            "remedy": (
                _t(
                    ms.quote_changed(
                        accepted=str(_price(accepted)), current=str(plan.get("monthly_price_usd"))
                    )
                )
                if moved_quote
                else _t(ms.failed())
            ),
        }
        # A rejected create/connect is a permanent bootstrap prerequisite, not
        # a failed sign-in or an automatic setup retry. Keep prior receipts.
        step, remedy = _unreadable_step(failure)
        if step == "client_update":
            plan = {**plan, "step": step, "remedy": remedy}
    return {
        **plan,
        "receipts": receipts,
        "receipt_steps": receipt_steps,
        "billing_outcome": billing,
        "reservation_outcome": reservation,
    }


def _apply_command(plan: dict[str, Any], surface: str) -> str:
    command = "/mobile enable" if surface == "tui" else "lop tunnel setup apply"
    if plan.get("activation_required") and plan.get("monthly_price_usd") is not None:
        amount = str(plan["monthly_price_usd"])
        command += f" {amount}" if surface == "tui" else f" --accept-monthly-price {amount}"
    if plan.get("credential_id") is not None:
        command += f" --credential-id {plan['credential_id']}"
    return command


#: The `remedy.kind` each step offers, for the TEXT surfaces (`lop tunnel setup`,
#: the TUI's `/mobile status`). The desktop route derives the same kinds from its
#: own step -> blocker -> kind tables; `test_setup_text_kinds_match_the_route`
#: holds the two equal so a terminal and a button can never name different
#: fixes for one step. Only the steps whose action line is chosen by kind are
#: listed: every other step keeps its existing copy unchanged.
STEP_REMEDY_KIND = {
    "reconnect": "run",
    "repoint": "run",
    # Turning a deliberately stopped tunnel back on is the surface's own button
    # (`apply(resume_stopped=True)`), never a terminal command.
    "stopped": "run",
    # The desktop renders `restore_owner` as its sign-in control; the TUI's
    # action line is `/login radient`, its spelling of the same fix.
    "owner_missing": "restore_owner",
    "quote": "accept_quote",
    "billing_lapsed": "add_credit",
    "disabled": "open_console",
    "network": "wait_network",
    "radient_unavailable": "wait_radient",
    "client_update": "update_client",
    "reconnecting": "wait_reconnect",
}


def _kind_action(plan: dict[str, Any], surface: str) -> str | None:
    """The one action line a step's KIND calls for, or ``None`` for no line.

    Keyed on the kind, never on the reason or the remedy sentence (#3945 round
    1, Q2/D4): before this the six new steps printed under "could not finish
    setup" with nothing to do, because the action line was hard-wired to three
    steps. The rules, matching the buttons the desktop renders for each kind:

    - ``run`` names the setup run in the surface's own spelling (`/mobile enable`
      in the TUI, `lop tunnel setup apply` only on the CLI);
    - ``accept_quote`` keeps the existing price/consent/command lines in
      `text`, which show the price before the command;
    - ``add_credit`` / ``open_console`` name the Radient console and its URL and
      NO setup command — setup cannot add credit, and it deliberately never
      overrides a console switch-off;
    - the waits (``wait_*``) print nothing: they clear by themselves.
    """
    from local_operator.tunnels import gateway

    kind = STEP_REMEDY_KIND.get(plan["step"])
    if plan["step"] == "stopped" and surface != "tui":
        # `lop tunnel setup apply` does not resume a deliberate stop (only a
        # click or a typed `/mobile enable` does), so the CLI keeps its own
        # `lop tunnel start` sentence and gets no action line that would fail.
        return None
    if kind == "run":
        return _t(ms.apply(command=_apply_command(plan, surface)))
    if kind == "restore_owner":
        return _t(ms.login_tui()) if surface == "tui" else None
    if kind == "add_credit":
        return _t(ms.action_add_credit(url=gateway.CONSOLE_URL))
    if kind == "open_console":
        return _t(ms.action_open_console(url=gateway.CONSOLE_URL))
    return None


#: The sentence each step shows where nobody has a terminal: the desktop's
#: `remedy.text` (rendered verbatim by local-operator-ui) and the TUI's fallback.
#: TOTAL BY CONSTRUCTION, and built from the plan's step and fields, never from
#: ``plan["remedy"]``: that is the CLI's sentence, and it names commands
#: (`lop tunnel start`, `lop login-status`, ...) a person without a terminal
#: cannot run — two of which a desktop rendered as the whole fix (#3945 U1).
#: The action itself is the remedy KIND's button, so these say what the state is
#: and what the button does, in plain words. An unknown step (another build's
#: vocabulary) reads as `failed`, the same fallback the route's blocker table
#: takes. `test_no_remedy_text_on_a_graphical_surface_names_a_command` feeds
#: every step a command-laden CLI sentence and checks none of it survives.
_PLAIN_REMEDY: dict[str, Callable[[dict[str, Any]], Msg]] = {
    "complete": lambda _p: ms.complete_plain(),
    "apply": lambda _p: ms.apply_plain(),
    "owner_choice": lambda _p: ms.choose_account_plain(),
    "owner_missing": lambda _p: ms.owner_missing_plain(),
    "repoint": lambda _p: ms.repoint(),
    "login": lambda _p: ms.login_plain(),
    "quote": lambda p: (
        ms.quote() if p.get("monthly_price_usd") is not None else ms.price_unavailable()
    ),
    "quote_changed": lambda p: ms.quote_changed(
        accepted=str(p.get("accepted_price_usd")), current=str(p.get("monthly_price_usd"))
    ),
    "quote_unread": lambda _p: ms.quote_unread(),
    "account": lambda _p: ms.account_plain(),
    "cloudflared": lambda _p: ms.cloudflared_plain(),
    "mobile_bundle": lambda _p: ms.mobile_bundle_plain(),
    "supervisor": lambda _p: ms.supervisor_plain(),
    "balance": lambda _p: ms.balance(),
    "stopped": lambda _p: ms.stopped_plain(),
    "verification": lambda _p: ms.verification_plain(),
    "failed": lambda _p: ms.failed_plain(),
    "reconnect": lambda _p: ms.reconnect(),
    "billing_lapsed": _billing_lapsed_copy,
    "disabled": _disabled_copy,
    "network": lambda _p: ms.network(),
    "radient_unavailable": lambda _p: ms.radient_unavailable(),
    "reconnecting": lambda _p: ms.reconnecting(),
}

#: A shell command in a sentence: the `lop` CLI by name, or anything quoted as
#: code. Slash commands (`/mobile enable`) are the TUI's own input, not a shell.
#: Deliberately narrow: other shell shapes (`brew install cloudflared`, the
#: supervisor's hand-run connector) are kept off the TUI by the `specific`
#: overrides in `text`, not by this pattern, so a new step whose CLI sentence
#: names such a command needs its own plain entry there (#3958 review, R4).
_SHELL_COMMAND = re.compile(r"(?<![\w/.-])lop\s+[a-z]|`")


def plain_remedy(plan: dict[str, Any]) -> str:
    """The command-free remedy sentence for ``plan`` (see `_PLAIN_REMEDY`)."""
    if plan.get("step") == "client_update":
        from local_operator.tunnels.upgrade import plain

        return plain()
    build = _PLAIN_REMEDY.get(str(plan.get("step")), _PLAIN_REMEDY["failed"])
    return _t(build(plan))


def text(plan: dict[str, Any], *, surface: str = "cli", include_receipts: bool = True) -> str:
    titles = {
        # Each of these is a state, not a setup failure: titled by what it is so
        # a paused or waiting tunnel does not read "could not finish setup".
        "reconnect": ms.title_reconnect,
        "billing_lapsed": ms.title_billing_lapsed,
        "disabled": ms.title_disabled,
        "network": ms.title_network,
        "radient_unavailable": ms.title_radient_unavailable,
        "reconnecting": ms.title_reconnecting,
        "login": ms.title_login,
        "owner_choice": ms.title_owner_choice,
        "owner_missing": ms.title_owner_missing,
        "repoint": ms.title_repoint,
        "quote": ms.title_quote,
        "quote_changed": ms.title_quote_changed,
        "cloudflared": ms.title_cloudflared,
        "mobile_bundle": ms.title_mobile_bundle,
        "supervisor": ms.title_supervisor,
        "balance": ms.title_balance,
        "account": ms.title_account,
        "apply": ms.title_apply,
        "complete": ms.title_complete,
        "verification": ms.title_verification,
        "failed": ms.title_failed,
        "stopped": ms.title_stopped,
    }
    if plan["step"] == "client_update":
        from local_operator.tunnels.upgrade import label

        lines = [label()]
    else:
        lines = [_t(titles.get(plan["step"], ms.title_failed)())]
    if plan.get("credential_id") is not None:
        lines.append(
            _t(
                ms.account(
                    identity=str(plan.get("identity_label") or _t(ms.identity_unavailable())),
                    id=str(plan["credential_id"]),
                )
            )
        )
    if plan.get("activation_required") and plan.get("monthly_price_usd") is not None:
        lines.append(_t(ms.price(amount=str(plan["monthly_price_usd"]))))
        if plan["step"] in {"quote", "quote_changed"}:
            lines.append(_t(ms.consent(amount=str(plan["monthly_price_usd"]))))
    if plan["verified"]:
        lines.append(_t(ms.verified_url(url=str(plan["url"]))))
    if include_receipts:
        lines.extend(plan["receipts"])
    stages = {
        "billing": ms.stage_billing,
        "reservation": ms.stage_reservation,
        "configuration": ms.stage_configuration,
        "installation": ms.stage_installation,
        "verification": ms.stage_verification,
        "prerequisites": ms.stage_prerequisites,
    }
    if plan.get("failure_stage") in stages:
        lines.append(_t(ms.failure_stage(stage=_t(stages[plan["failure_stage"]]()))))
    billing = {
        "not_activated": ms.billing_not_activated,
        "already_active": ms.billing_already_active,
        "activated": ms.billing_activated_status,
        "unconfirmed": ms.billing_unconfirmed,
    }
    reservation = {
        "saved": ms.reservation_saved,
        "existing": ms.reservation_existing,
        "unconfirmed": ms.reservation_unconfirmed,
    }
    if plan.get("billing_outcome") in billing:
        lines.append(_t(billing[plan["billing_outcome"]]()))
    if plan.get("reservation_outcome") in reservation:
        lines.append(_t(reservation[plan["reservation_outcome"]]()))
    remedy = plan["remedy"]
    if plan["step"] == "client_update":
        from local_operator.tunnels.upgrade import detail

        remedy = detail(surface)
    if plan["step"] == "quote_changed":
        remedy = _t(
            ms.quote_changed(
                accepted=str(plan.get("accepted_price_usd")),
                current=str(plan.get("monthly_price_usd")),
            )
        )
    if surface == "tui":
        specific = {
            "supervisor": ms.supervisor_tui,
            "cloudflared": ms.cloudflared_tui,
            "verification": ms.verification_tui,
            "complete": ms.complete_tui,
            # Plain copy where the CLI sentence's command has no slash twin that
            # does the same thing: `/mobile start` would bypass setup's checks,
            # and the bundle install is the agent's job. The action line below
            # (`/mobile enable`, `/login radient`) carries the step.
            "stopped": ms.stopped_plain,
            "owner_missing": ms.owner_missing_plain,
            "mobile_bundle": ms.mobile_bundle_plain,
        }
        if plan["step"] in specific:
            remedy = _t(specific[plan["step"]]())
        elif plan["step"] == "failed":
            remedy = _t(ms.failed_tui(command=_apply_command(plan, surface)))
        elif plan["step"] == "login" and len(plan.get("credential_choices", [])) < 2:
            remedy = _t(ms.login_tui())
        # Only established command tokens are rewritten; no invented slash
        # equivalent for foreground serve or installing a background supervisor.
        remedy = remedy.replace("lop tunnel setup apply", "/mobile enable")
        remedy = remedy.replace("--accept-monthly-price ", "")
        remedy = remedy.replace("lop tunnel setup --json", "/mobile status")
        remedy = remedy.replace("lop tunnel setup", "/mobile status")
        remedy = remedy.replace("lop login-status", "/login status")
        remedy = remedy.replace("lop login radient", "/login radient")
        remedy = remedy.replace("lop tunnel start", "/mobile start")
        if _SHELL_COMMAND.search(remedy):
            # A CLI sentence the rewrites above do not cover (new copy, or a
            # translation that moved a token) must never reach the TUI as a
            # shell command: the step's plain sentence stands in.
            remedy = plain_remedy(plan)
    lines.append(remedy)
    # The remedy says what the state IS; the action is on its own labelled line
    # (`mobile.setup.apply`, exactly as the apply step does) so it does not read
    # as the remedy's last sentence. Surface-aware (`/mobile enable` for the TUI)
    # and appended AFTER the token rewrites above, which do not know this copy.
    action = _kind_action(plan, surface)
    if action is not None:
        lines.append(action)
    if plan.get("activation_required") and plan["step"] in {"quote", "quote_changed"}:
        lines.append(_apply_command(plan, surface))
    if plan.get("credential_choices"):
        lines.append(_t(ms.credential_ids(ids=", ".join(map(str, plan["credential_choices"])))))
    return "\n".join(lines)


def parse_mobile(arg: str) -> tuple[str, str | None, int | None]:
    """Small slash grammar shared by tests and the app, with no implicit apply."""
    pieces = arg.split()
    action = pieces.pop(0) if pieces else "status"
    if action not in {"status", "enable", "billing", "start", "stop"}:
        raise ValueError("Unknown mobile action")
    selected = None
    if "--credential-id" in pieces:
        index = pieces.index("--credential-id")
        if index + 1 >= len(pieces):
            raise ValueError("Missing credential id")
        selected = int(pieces[index + 1])
        if selected <= 0 or action in {"start", "stop"}:
            raise ValueError("Invalid credential selection")
        del pieces[index : index + 2]
    if len(pieces) > 1 or (pieces and action != "enable"):
        raise ValueError("Unexpected mobile arguments")
    accepted = pieces[0] if pieces else None
    if accepted is not None and _price(accepted) is None:
        raise ValueError("Invalid monthly price")
    return action, accepted, selected


#: Re-exported for the routes and tests that already import `setup`.
auto_reconnecting = autosetup.auto_reconnecting


def reconnecting_plan(**fields: Any) -> dict[str, Any]:
    """The plan a surface shows while the background reconnect is running."""
    return _plan("reconnecting", _t(ms.reconnecting()), **fields)


def unknown_credential_plan(choices: list[Any]) -> dict[str, Any]:
    """`observe`'s answer for a credential id this device does not hold.

    The same `owner_choice` step and sentence `observe` returns for an id that
    is neither the pin nor its successor, with NO ``credential_id``: a surface
    must never restate an unverified client id as the plan's own (Q4).
    """
    return _plan("owner_choice", _t(ms.owner_mismatch()), credential_choices=choices)


async def command(args: argparse.Namespace) -> str:
    # `--no-spend` pins `accepted` to None, and that is the whole guarantee: every
    # billing write `apply` can reach is gated on `_same_price(accepted, quote)`
    # (`apply`'s claim test, `_unaccepted_price`, and `cli._ensure_billing` for
    # create/configure), which is False for None. The flag exists so the
    # unattended post-sign-in run says so in its argv rather than relying on an
    # omitted option.
    no_spend = bool(getattr(args, "no_spend", False))
    accepted = None if no_spend else args.accept_monthly_price
    unattended = no_spend and args.setup_action == "apply"
    claimed = False

    def journal_running() -> None:
        # Written only once `setup.lock` is HELD (R1): `running` then means
        # "this pid owns the lock", which `autosetup.auto_reconnecting` checks
        # with the pid's liveness too, so a SIGKILLed run reads as not running.
        nonlocal claimed
        claimed = True
        autosetup.write_journal(
            {"state": "running", "pid": os.getpid(), "started_at": int(time.time())}
        )

    try:
        plan = await (
            apply(args.credential_id, accepted, on_claim=journal_running if unattended else None)
            if args.setup_action == "apply"
            else observe(args.credential_id)
        )
    except SetupInProgress:
        # Lost the claim to another run: that run's journal is the truth, and
        # writing `failed` here wiped a live winner's `running` (R1a).
        raise
    except BaseException:
        if unattended and claimed:
            autosetup.write_journal({"state": "failed", "finished_at": int(time.time())})
        raise
    if unattended:
        # Where it stopped (quote, balance, login, owner choice, a prerequisite)
        # is recorded as the step and its kind only — never the remedy text or
        # any provider field — so a later surface can say why the background
        # run did not finish without this file becoming a second plan store.
        # A run that never claimed must not overwrite a live claimant's record.
        autosetup.write_journal(
            {
                "state": "finished",
                "finished_at": int(time.time()),
                "step": str(plan.get("step")),
                "verified": bool(plan.get("verified")),
            },
            unless_live_other=not claimed,
        )
    return json.dumps(plan, allow_nan=False) if args.json else text(plan)
