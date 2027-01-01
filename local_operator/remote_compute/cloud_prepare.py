"""Explicit, owner-bound CLI and desktop approval and first prompt for a paid cloud draft.

Nothing is saved locally. The approval and first-send codes carry the operation
UUID plus a checksum, not a bearer or authority. The API must still enforce the
owner, accepted price, draft generation and identical-text replay atomically.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import re
import shutil
import signal
import sys
import textwrap
import threading
import uuid
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from typing import TypedDict, TypeGuard

from local_operator.i18n.format import format_duration
from local_operator.i18n.keys import cli_cloud_prepare as copy
from local_operator.i18n.messages import Msg
from local_operator.i18n.text import active_locale, tr
from local_operator.providers.auth_store import AuthStore
from local_operator.remote_compute.cloud_client import (
    CLOUD_SESSION_STATUSES,
    STEER_MAX_TEXT_BYTES,
    CloudCapacity,
    CloudComputeClient,
)
from local_operator.remote_compute.cloud_tiers import (
    MODE_IDLE_TIMEOUT_SECONDS,
    MODE_TO_POOL,
)
from local_operator.remote_compute.hosting import radient_model_id
from local_operator.tunnels import api as tunnels_api
from local_operator.tunnels.errors import LoginRequired

_t = tr("cli.cloud_prepare")
_LIVE = ("provisioning", "running")
# v1 binds this schedule by version, not by echoing each duration back. A
# different schedule must not be approved under the same version.
_POLICY = {
    "version": 1,
    "draft_idle_seconds": 300,
    "minimum_billable_seconds": 60,
    "hold_horizon_seconds": 7200,
}


def _refuse(message: Msg, status: int = 1) -> int:
    print(_t(message), file=sys.stderr)
    return status


def _failure(exc: Exception, otherwise: Msg) -> int:
    status = getattr(exc, "status", None)
    if isinstance(exc, LoginRequired) or status == 401:
        return _refuse(copy.error_login())
    if status in (402, 403):
        return _refuse(copy.error_denied())
    if status == 409:
        return _refuse(copy.error_conflict())
    # Never render the body, the material in an exception, or a prompt.
    return _refuse(otherwise)


def valid_prepare_id(value: object) -> TypeGuard[str]:
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        parsed = uuid.UUID(value)
        return parsed.int != 0 and str(parsed) == value
    except ValueError:
        return False


def valid_prepare_generation(value: str) -> bool:
    # The API uses a positive int64; carry it inside the receipt rather than
    # risking a round-trip through a JavaScript number above 2**53.
    return re.fullmatch("[1-9][0-9]{0,18}", value) is not None and int(value) < 2**63


def prepare_model(value: object) -> str | None:
    if not isinstance(value, str) or not value.isascii() or not value.isprintable():
        return None
    model = radient_model_id(value)
    if not model or " " in model or len(model) > 200 or model.casefold() in ("default", "auto"):
        return None
    return model


def _disclose(message: Msg) -> None:
    text = _t(message)
    if sys.stderr.isatty():
        text = textwrap.fill(
            text,
            width=max(1, shutil.get_terminal_size().columns),
            break_on_hyphens=False,
            break_long_words=False,
        )
    print(text, file=sys.stderr, flush=True)


def prepare_receipt(prefix: str, *binding: object) -> str:
    # Account/origin changes are especially dangerous: the UUID is unique only
    # within the server's owner namespace. Include both in every retry code.
    encoded = json.dumps([prefix, *binding], separators=(",", ":"), sort_keys=True).encode()
    return f"{prefix}.{hashlib.sha256(encoded).hexdigest()[:24]}"


@dataclass(frozen=True)
class PrepareQuote:
    mode: str
    model: str
    rate: str
    idle: int
    policy: dict[str, int]

    @classmethod
    def read(cls, capacity: CloudCapacity, mode: str, model: str) -> PrepareQuote | None:
        # The listing decoder is deliberately tolerant (e.g. bool("false")).
        # Never use its defaults or the rounded display_price for payment.
        raw = capacity.raw
        policy = raw.get("prepare_policy")
        modes = raw.get("compute_modes")
        if (
            not isinstance(policy, dict)
            or any(type(policy.get(k)) is not int or policy[k] != v for k, v in _POLICY.items())
            or any(raw.get(k) is not True for k in ("enabled", "eligible", "funded"))
            or raw.get("offered", True) is not True
            or raw.get("reason_code")
            or raw.get("size") != "m"
            or not isinstance(modes, list)
            or mode not in MODE_TO_POOL
        ):
            return None
        rows = [r for r in modes if isinstance(r, dict) and r.get("id") == mode]
        if len(rows) != 1:
            return None
        row = rows[0]
        rate = row.get("price_usd_per_hour")
        idle = row.get("idle_timeout_seconds")
        if (
            row.get("ready") is not True
            or row.get("pool") != MODE_TO_POOL[mode]
            or type(idle) is not int
            or idle != MODE_IDLE_TIMEOUT_SECONDS[mode]
            or not isinstance(rate, str)
            # v1 expands the shortest float64 decimal times 3/2 exactly:
            # at most 309 integer digits or 324 decimal places plus one for /2.
            or not re.fullmatch(r"(?:0|[1-9][0-9]{0,308})(?:\.[0-9]{1,325})?", rate)
            or Decimal(rate) <= 0
        ):
            return None
        return cls(mode, model, rate, idle, {k: policy[k] for k in _POLICY})

    async def reserve(
        self, client: CloudComputeClient, request: str
    ) -> tuple[str, str, int] | None:
        """Only call after accepting this exact offer. An incomplete reply is ambiguous."""
        result = await client.prepare(
            compute_mode=self.mode,
            model=self.model,
            client_request_id=request,
            accepted_price=self.rate,
        )
        sid = result.get("session_id")
        state = result.get("status")
        generation = result.get("active_generation")
        if (
            not isinstance(sid, str)
            or not re.fullmatch("[0-9a-f]{32}", sid)
            or state not in _LIVE
            or result.get("compute_mode") != self.mode
            or result.get("model") != self.model
            or result.get("is_prewarm_draft") is not True
            or type(generation) is not int
            or not 0 < generation < 2**63
        ):
            return None
        return sid, state, generation

    def disclose(self) -> None:
        locale = active_locale()
        # Keep the server's exact decimal: the regular display formatter rounds
        # to three places, which can change the price being accepted.
        for line in (
            copy.quote_rate(mode=self.mode, model=self.model, rate=self.rate),
            copy.quote_compute(
                minimum=format_duration(self.policy["minimum_billable_seconds"], locale)
            ),
            copy.quote_hold(horizon=format_duration(self.policy["hold_horizon_seconds"], locale)),
            copy.quote_idle(
                draft_idle=format_duration(self.policy["draft_idle_seconds"], locale),
                session_idle=format_duration(self.idle, locale),
            ),
            copy.quote_wake(),
        ):
            _disclose(line)


async def prepare_offer(
    client: CloudComputeClient, mode: str, model: str
) -> tuple[PrepareQuote | None, bool]:
    """Read-only: neither a local model entry nor the rounded tier display is evidence."""
    capacity, offered = await asyncio.gather(client.capacity(), client.offers_text_model(model))
    return PrepareQuote.read(capacity, mode, model), offered


class PreparedAck(TypedDict):
    accepted: bool
    queued: bool
    status: str
    command_id: str


async def send_prepared(
    client: CloudComputeClient,
    *,
    sid: str,
    request: str,
    generation: int,
    mode: str,
    model: str,
    text: str,
) -> PreparedAck | None:
    # Never publish the prepare UUID as the command's request ID. Derive a
    # distinct stable ID independent of the text so changed-text retries conflict.
    first_id = str(uuid.uuid5(uuid.UUID(request), sid))
    result = await client.steer(
        sid,
        text,
        request_id=first_id,
        prepared={
            "version": 1,
            "client_request_id": request,
            "active_generation": generation,
            "compute_mode": mode,
            "model": model,
        },
    )
    state = result.get("status")
    command_id = result.get("command_id")
    if (
        result.get("accepted") is not True
        or type(result.get("queued")) is not bool
        or not isinstance(state, str)
        or state not in CLOUD_SESSION_STATUSES
        or not valid_prepare_id(command_id)
    ):
        return None
    return {"accepted": True, "queued": result["queued"], "status": state, "command_id": command_id}


@dataclass
class _Attempt:
    # Survives cancellation and the async client's teardown, even if the
    # response never arrives. Uncertainty must never look like a refusal.
    dispatched: bool = False


def _confirm() -> bool:
    # asyncio.run normally cancels a task on the first SIGINT. A synchronous
    # terminal read cannot observe that cancellation until the user types again.
    # Restore the default interrupt just for readline, then return it to asyncio.
    main = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGINT)
    if main:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        print(_t(copy.quote_confirm()), end=" ", file=sys.stderr, flush=True)
        return sys.stdin.readline() == "yes\n"
    except EOFError:
        return False
    finally:
        if main:
            signal.signal(signal.SIGINT, previous)


async def _prepare(
    client: CloudComputeClient, owner: str, args: argparse.Namespace, attempt: _Attempt
) -> int:
    model = prepare_model(args.model)
    if not model or args.hosting not in (None, "radient"):
        return _refuse(copy.error_model(), 2)
    request = args.accept.split(".", 1)[0] if args.accept is not None else str(uuid.uuid4())
    if not valid_prepare_id(request):
        return _refuse(copy.error_approval(), 2)
    try:
        quote, offered = await prepare_offer(client, args.mode, model)
    except Exception as exc:
        return _failure(exc, copy.error_quote())
    if not quote:
        return _refuse(copy.error_quote())
    if not offered:
        return _refuse(copy.error_model())
    code = prepare_receipt(
        request, client.api_url, owner, args.mode, model, quote.rate, quote.idle, quote.policy
    )
    quote.disclose()
    if args.quote_only:
        print(code)
        return 0
    if args.accept is not None and args.accept != code:
        return _refuse(copy.error_approval(), 2)
    # The UUID must be recoverable even if the response (or process) is lost.
    # Non-interactive callers must first obtain and explicitly accept the quote.
    _disclose(copy.quote_retry(code=code))
    if args.accept is None:
        if not sys.stdin.isatty() or not sys.stderr.isatty():
            return _refuse(copy.quote_declined(), 2)
        if not _confirm():
            return _refuse(copy.quote_declined())
    attempt.dispatched = True
    try:
        result = await quote.reserve(client, request)
    except Exception as exc:
        return _failure(exc, copy.error_uncertain())
    if result is None:
        return _refuse(copy.error_uncertain())
    sid, state, generation = result
    # Carry the original binding, not a reference to mutable session details.
    # A GET before steer would race adoption, delay first delivery and prevent
    # recovering an accepted command after the session goes to sleep. The model
    # is encoded solely to keep arbitrary catalogue IDs out of shell syntax.
    encoded = base64.urlsafe_b64encode(model.encode()).decode()
    receipt = prepare_receipt(
        f"{request}.{generation}.{quote.mode}.{encoded}", client.api_url, owner, sid
    )
    session = f"cloud:{sid}"
    print(_t(copy.result_draft(session=session, state=state, mode=quote.mode, model=model)))
    # A truncated first line must not be a runnable, wake-capable command.
    # Empty quotes are inert; the option terminator preserves literal flags.
    command = f"lop cloud resume --prepared {receipt} -- {session} ''"
    print(_t(copy.result_send(command=("\n" if sys.stdout.isatty() else "") + command)))
    return 0


async def _send(
    client: CloudComputeClient, owner: str, args: argparse.Namespace, attempt: _Attempt
) -> int:
    sid = args.session_id.removeprefix("cloud:")
    text = args.prompt
    prefix = args.prepared.rpartition(".")[0]
    try:
        request, generation, mode, encoded = prefix.split(".")
        model = base64.b64decode(encoded, altchars=b"-_", validate=True).decode("ascii")
        if (
            not re.fullmatch("[0-9a-f]{32}", sid)
            or not valid_prepare_id(request)
            or not valid_prepare_generation(generation)
            or mode not in MODE_TO_POOL
            or prepare_model(model) != model
            or (args.model is not None and prepare_model(args.model) != model)
            or args.hosting not in (None, "radient")
            or not text
            or not text.strip()
            or len(text.encode()) > STEER_MAX_TEXT_BYTES
        ):
            return _refuse(copy.error_input(), 2)
    except ValueError:
        return _refuse(copy.error_input(), 2)
    if prepare_receipt(prefix, client.api_url, owner, sid) != args.prepared:
        return _refuse(copy.error_unavailable())
    attempt.dispatched = True
    try:
        result = await send_prepared(
            client,
            sid=sid,
            request=request,
            generation=int(generation),
            mode=mode,
            model=model,
            text=text,
        )
    except Exception as exc:
        return _failure(exc, copy.error_uncertain())
    if result is None:
        return _refuse(copy.error_uncertain())
    ack = copy.result_queued if result["queued"] else copy.result_accepted
    print(
        _t(
            ack(
                session=f"cloud:{sid}",
                state=result["status"],
                mode=mode,
                model=model,
                command_id=result["command_id"],
            )
        )
    )
    return 0


async def _run(args: argparse.Namespace, attempt: _Attempt) -> int:
    # None would re-select a login between quote, consent and POST. The
    # canonical OAuth account and hub also bind retries across CLI processes.
    try:
        selected = tunnels_api.credential_id()
        with closing(AuthStore()) as store:
            row = store.get_credential(selected)
        if row is None or row.provider != "radient" or row.credential_type != "oauth":
            return _refuse(copy.error_login())
        owner = row.data.get("account_id")
        if not isinstance(owner, str) or not owner.strip():
            return _refuse(copy.error_login())
        client = CloudComputeClient(credential_id=selected, expected_owner=owner)
    except Exception:
        return _refuse(copy.error_login())
    async with client:
        if row.data.get("api_endpoint") != client.api_url + "/v1":
            return _refuse(copy.error_login())
        if args.cloud_command == "prepare":
            return await _prepare(client, owner, args, attempt)
        return await _send(client, owner, args, attempt)


def prepared_command(args: argparse.Namespace) -> int:
    attempt = _Attempt()
    try:
        return asyncio.run(_run(args, attempt))
    except (KeyboardInterrupt, asyncio.CancelledError):
        if sys.stderr.isatty():
            print(file=sys.stderr)  # Keep the warning separate from the terminal's ^C.
        if attempt.dispatched:
            return _refuse(copy.error_uncertain(), 130)
        if args.cloud_command == "prepare":
            return _refuse(copy.quote_declined(), 130)
        return _refuse(copy.error_unavailable(), 130)
