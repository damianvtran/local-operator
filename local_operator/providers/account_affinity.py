"""Machine-local, success-derived account leases, never a cache-hit promise.

Receipts do not travel in transcripts or mutate the credential database. A
copied session, recreated row or different auth root therefore cannot inherit
an unrelated account binding. Request construction supplies the actual wire
lifetime; selection/inspection are read-only and cannot create sliding leases.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

from local_operator.model.ids import is_gemini_model

if TYPE_CHECKING:
    from local_operator.harness.types import ChatRequest
    from local_operator.providers.auth_store import OAuthAccess

logger = logging.getLogger(__name__)
_SCHEMA = 1
_MAX_TTL_MS = 60 * 60_000
# Persisted durations must stay inside the same endpoint-specific evidence
# envelope as their original wire hints, not merely a generous global cap.
_LIFETIMES = {
    "anthropic:messages": {(300_000, "explicit-wire"), (3_600_000, "explicit-wire")},
    "openai:responses": {
        (1_800_000, "documented-default"),
        (1_800_000, "bounded-heuristic"),
        (300_000, "bounded-heuristic"),
    },
    "openai:chat": {(300_000, "bounded-heuristic")},
    "codex:responses": {(300_000, "bounded-heuristic")},
    "google:content": {(300_000, "bounded-heuristic"), (3_600_000, "bounded-heuristic")},
    "google-vertex:content": {(300_000, "bounded-heuristic"), (3_600_000, "bounded-heuristic")},
}
#: Vertex affinity receipts bind to a credential-free 16-hex digest of the
#: effective route ``(host, auth_kind, project_id, location)`` so switching GCP
#: project, region, host, or OAuth-vs-API-key auth never reuses an unrelated
#: cache receipt while sharing ``google-vertex:content``'s lifetime envelope.
_VERTEX_SCOPED_MODE_RE = re.compile(r"^google-vertex:content:[0-9a-f]{16}$")


def _lifetime_key_for_endpoint_mode(mode: str) -> str | None:
    """Resolve ``mode`` to its ``_LIFETIMES`` envelope key, or ``None``."""
    if mode in _LIFETIMES:
        return mode
    if _VERTEX_SCOPED_MODE_RE.fullmatch(mode):
        return "google-vertex:content"
    return None


def _effective_affinity_tool_choice(request: "ChatRequest") -> str:
    """Wire-effective ``tool_choice`` for prefix-compatibility hashing.

    Warm-prefix forks (``complete_aside``, ``_complete_warm_fork``,
    ``advise_compaction``, ``_cache_keepalive_ping``) send the turn's live
    non-empty ``tools`` with ``tool_choice="none"``, and the Google/Vertex,
    Anthropic Messages, and Gemini-on-OpenAI-compat wires deliberately send
    ``"auto"``/``"AUTO"`` on the wire so the fork reads the main turn's cached
    prefix. Hashing literal ``"none"`` gave forks a different compatibility
    signature, routing them to a different OAuth account and overwriting the
    main turn's sole affinity receipt. Non-Gemini OpenAI-compatible models,
    Ollama, and empty-tools requests keep literal ``request.tool_choice``.
    """
    if not request.tools or request.tool_choice != "none":
        return request.tool_choice
    spec = request.model
    provider = spec.provider
    if provider in (
        "google",
        "google-vertex",
        "google-vertex-key",
        "google-vertex-sa",
        "anthropic",
        "anthropic-key",
    ):
        return "auto"
    if provider != "ollama" and spec.supports_tools and is_gemini_model(spec.model_id):
        return "auto"
    return request.tool_choice


_MAX_RECEIPT_BYTES = 64 * 1024

# Task-local selection context cannot leak an old request into inspection or a
# concurrent isolated errand. The wire hint is set only by built-in builders.
_selection_signature: ContextVar[str | None] = ContextVar(
    "account_selection_signature", default=None
)
_wire_hint: ContextVar[CacheAffinityHint | None] = ContextVar("account_wire_affinity", default=None)
_selection_policy: ContextVar[str | None] = ContextVar("account_selection_policy", default=None)
_isolated_request: ContextVar[bool] = ContextVar("account_isolated_request", default=False)
EndpointModeResolver = Callable[["OAuthAccess"], str | None]
_selection_endpoint: ContextVar[EndpointModeResolver | None] = ContextVar(
    "account_selection_endpoint", default=None
)
_wire_attempt: ContextVar[WireHintCapture | None] = ContextVar("account_wire_attempt", default=None)
# A LEND's selection inputs (see :func:`lend_selection_context`). Task-local for
# the same reason as the request context above: the owner's broker serves many
# peers' lends on one loop, and one peer's anchor must never steer another's.
_lend_anchor: ContextVar[tuple[int, int] | None] = ContextVar("account_lend_anchor", default=None)
_lend_demotions: ContextVar[frozenset[int]] = ContextVar(
    "account_lend_demotions", default=frozenset()
)
_StreamItem = TypeVar("_StreamItem")


@dataclass
class AccountRequestBoundary:
    """Tentative picks for ONE active request, never successful cache evidence.

    The single session owner replaces this object at request entry; identity-
    checked cleanup cannot clear a newer request when an old generator closes.
    No timestamps slide and nothing here is written to disk.
    """

    provider: str
    model_id: str
    compatibility: str
    picks: dict[str, int] = field(default_factory=dict)
    endpoint_mode: EndpointModeResolver | None = None


#: Number of leading system blocks considered cache-prefix-stable (matching
#: ``prompts_api.STABLE_HEAD_BLOCK_COUNT`` without importing the prompt builder).
_STABLE_HEAD_BLOCK_COUNT = 2


def request_compatibility(request: "ChatRequest") -> str:
    """Hash cache-prefix-anchoring compatibility inputs, never store prompts.

    Excludes per-turn auto-effort (``reasoning`` / ``effort_override`` /
    ``effort_ceiling``), volatile tail ``system_blocks`` beyond the stable head,
    and appended deferred tools so routine turn-to-turn adjustments preserve the
    warm subscription receipt and prompt cache on the same OAuth account.
    """
    spec = request.model
    stable_system = (
        list(request.system_blocks[:_STABLE_HEAD_BLOCK_COUNT]) if request.system_blocks else []
    )
    payload = {
        "provider": spec.provider,
        "model": spec.model_id,
        "endpoint": spec.base_url,
        "responses": spec.supports_responses_api,
        "fast": spec.fast_mode,
        "system_head": stable_system,
        "has_tools": bool(request.tools),
        "tool_choice": _effective_affinity_tool_choice(request),
        "first_message": (
            request.messages[0].model_dump(
                mode="json", include={"role", "content", "tool_calls", "tool_call_id", "tool_name"}
            )
            if request.messages
            else None
        ),
        "cache_key": request.prompt_cache_key,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


@contextmanager
def selection_context(
    request: "ChatRequest",
    policy: str | None = None,
    *,
    endpoint_mode: EndpointModeResolver | None = None,
):
    token = _selection_signature.set(request_compatibility(request))
    policy_token = _selection_policy.set(policy)
    isolated_token = _isolated_request.set(request.isolated)
    endpoint_token = _selection_endpoint.set(endpoint_mode)
    try:
        yield
    finally:
        _selection_signature.reset(token)
        _selection_policy.reset(policy_token)
        _isolated_request.reset(isolated_token)
        _selection_endpoint.reset(endpoint_token)


@contextmanager
def lend_selection_context(
    policy: str | None,
    anchor: tuple[int, int] | None = None,
    demoted: frozenset[int] = frozenset(),
):
    """The inputs a credential OWNER feeds its own selector for one peer's lend.

    WHY THIS EXISTS. A lend runs ``AuthStore.get_oauth_access`` — the same
    selector a local turn runs — but without the three inputs a local turn has:
    the operator's ``retry.accountSelectionPolicy`` (a local turn carries it in
    :func:`selection_context`), a success receipt (the borrower holds the
    conversation, so the receipt lives there), and the turn's own 5xx demotion
    (``rotate_sibling`` writes it into the store the turn owns). Without them a
    remote session was re-ranked from scratch on every request and moved account
    whenever the usage evidence moved, and a 529 re-served the same row.

    The anchor is ``(owner row id, row created_at)`` from the BORROWER's receipt;
    ``AuthStore._affinity_credential_id`` honours it only when that exact row is
    still among the eligible candidates (not excluded, blocked or depleted), so
    it is a preference among rows the peer could already be lent, never a way to
    reach one. ``demoted`` is unioned into ``_active_demotions`` for this resolve
    only. NOTHING HERE IS WRITTEN TO THE OWNER'S STORE: a lend is ``read_only``
    and a peer's word must never move the owner's own routing (§2.1, F3).
    """
    policy_token = _selection_policy.set(policy)
    anchor_token = _lend_anchor.set(anchor)
    demoted_token = _lend_demotions.set(frozenset(demoted))
    try:
        yield
    finally:
        _selection_policy.reset(policy_token)
        _lend_anchor.reset(anchor_token)
        _lend_demotions.reset(demoted_token)


def current_lend_anchor() -> tuple[int, int] | None:
    return _lend_anchor.get()


def current_lend_demotions() -> frozenset[int]:
    return _lend_demotions.get()


def receipt_endpoint_matches(
    receipt: "AccountAffinityReceipt",
    identity: "OAuthAccess",
    endpoint: EndpointModeResolver | None,
) -> bool:
    """Whether a receipt's cache endpoint is still the one this dispatch would use.

    ONE rule for both holders of a receipt: ``AuthStore`` (a local row) and the
    mesh borrower (an owner's row). A receipt earned on one wire mode is no
    evidence of a warm prefix on another, so it must not anchor there. With no
    resolver in context the mode is unknowable and the receipt stands, which is
    the rule ``_affinity_credential_id`` has always applied.
    """
    return endpoint is None or endpoint(identity) == receipt.endpoint_mode


def current_selection_signature() -> str | None:
    return _selection_signature.get()


def current_selection_policy() -> str | None:
    return _selection_policy.get()


def current_request_isolated() -> bool:
    return _isolated_request.get()


def current_selection_endpoint() -> EndpointModeResolver | None:
    return _selection_endpoint.get()


def endpoint_mode_resolver(client: object, request: "ChatRequest") -> EndpointModeResolver:
    """Use the actual client's mode decision, including credential-specific Codex.

    Capability flags alone cannot distinguish a Responses-capable model sent
    through Chat Completions. Unknown/custom clients fail closed on affinity.
    """

    def resolve(access: "OAuthAccess") -> str | None:
        method = getattr(client, "account_cache_endpoint_mode", None)
        mode = method(request, access) if callable(method) else None
        return (
            mode
            if isinstance(mode, str) and _lifetime_key_for_endpoint_mode(mode) is not None
            else None
        )

    return resolve


@dataclass
class WireHintCapture:
    """One attempt's wire facts; never the last ambient nested request's hint."""

    hint: CacheAffinityHint | None = None
    inline_ui_source_version: Literal[1] | None = None


def record_inline_ui_wire_receipt(version: Literal[1] | None) -> None:
    """Record the discovery suffix on the wire, never infer it from a model selector.

    Use the same scoped capture as the cache wire facts. Without a failover
    owner there is no ambient receipt for another stream to inherit.
    """
    capture = _wire_attempt.get()
    if capture is not None:
        capture.inline_ui_source_version = version


@contextmanager
def _bind_wire_capture(capture: WireHintCapture):
    token = _wire_attempt.set(capture)
    try:
        yield
    finally:
        _wire_attempt.reset(token)


async def capture_wire_stream(
    stream: AsyncIterator[_StreamItem], capture: WireHintCapture
) -> AsyncIterator[_StreamItem]:
    # Bind ONLY while advancing/closing the provider iterator, never across a
    # yield to its consumer. Nested same-coroutine streams get their own owner;
    # closing from another task cannot reset a token created before a yield.
    try:
        while True:
            with _bind_wire_capture(capture):
                try:
                    item = await anext(stream)
                except StopAsyncIteration:
                    return
            yield item
    finally:
        close = getattr(stream, "aclose", None)
        if callable(close):
            with _bind_wire_capture(capture):
                closed = close()
                if inspect.isawaitable(closed):
                    await closed


def clear_wire_hint() -> None:
    capture = _wire_attempt.get()
    if capture is not None:
        capture.hint = None
    else:
        _wire_hint.set(None)


def wire_hint() -> "CacheAffinityHint | None":
    capture = _wire_attempt.get()
    return capture.hint if capture is not None else _wire_hint.get()


def set_wire_hint(
    request: "ChatRequest",
    endpoint_mode: str,
    ttl_ms: int,
    source: Literal["explicit-wire", "documented-default", "bounded-heuristic"],
) -> None:
    if source not in ("explicit-wire", "documented-default", "bounded-heuristic"):
        return
    hint = CacheAffinityHint(endpoint_mode, request_compatibility(request), ttl_ms, source)
    capture = _wire_attempt.get()
    if capture is not None:
        capture.hint = hint
    else:
        # Retain direct-builder inspection for existing callers, but public
        # requests never consume this unowned inspection slot as cache proof.
        _wire_hint.set(hint)


@dataclass(frozen=True)
class CacheAffinityHint:
    """Locally derived wire facts, not provider-controlled response content."""

    endpoint_mode: str
    compatibility: str
    ttl_ms: int
    ttl_source: Literal["explicit-wire", "documented-default", "bounded-heuristic"]


@dataclass(frozen=True)
class AccountAffinityReceipt:
    schema: int
    session_id: str
    provider: str
    namespace: str
    account_id: int
    account_created_at: int
    model_id: str
    endpoint_mode: str
    compatibility: str
    sent_at_ms: int
    completed_at_ms: int
    expires_at_ms: int
    ttl_source: str

    def valid(self, now_ms: int) -> bool:
        times = (self.sent_at_ms, self.completed_at_ms, self.expires_at_ms)
        return (
            type(self.schema) is int
            and self.schema == _SCHEMA
            and all(type(value) is int and value > 0 for value in times)
            and self.sent_at_ms <= self.completed_at_ms <= now_ms
            and self.sent_at_ms <= now_ms < self.expires_at_ms
            and 0 < self.expires_at_ms - self.sent_at_ms <= _MAX_TTL_MS
            and type(self.account_id) is int
            and self.account_id > 0
            and type(self.account_created_at) is int
            and 0 < self.account_created_at <= self.sent_at_ms
            and all(
                isinstance(value, str) and 0 < len(value) <= maximum
                for value, maximum in (
                    (self.session_id, 1024),
                    (self.provider, 128),
                    (self.namespace, 128),
                    (self.model_id, 256),
                    (self.endpoint_mode, 256),
                    (self.compatibility, 128),
                )
            )
            and isinstance(self.ttl_source, str)
            and (self.expires_at_ms - self.sent_at_ms, self.ttl_source)
            in _LIFETIMES.get(_lifetime_key_for_endpoint_mode(self.endpoint_mode) or "", set())
            and self.ttl_source in ("explicit-wire", "documented-default", "bounded-heuristic")
        )


class AccountAffinityStore:
    """One local owner writes its bounded provider map atomically per session.

    This deliberately does not introduce auth-DB bootstrap/locking changes.
    File failure degrades to memory, explicitly losing restart continuity; no
    failed persistence operation is allowed to replay successful inference.
    """

    def __init__(self, auth_path: Path):
        self.namespace = hashlib.sha256(str(auth_path.resolve()).encode()).hexdigest()
        self.root = auth_path.parent / "account-affinity" / self.namespace
        self._loaded: set[str] = set()
        self._receipts: dict[str, dict[str, AccountAffinityReceipt]] = {}
        self._deadlines: dict[tuple[str, str], float] = {}

    def path_for(self, session_id: str) -> Path:
        # Session ids are opaque input, not path components supplied by callers.
        digest = hashlib.sha256(session_id.encode()).hexdigest()
        return self.root / f"{digest}.json"

    def _load(self, session_id: str) -> dict[str, AccountAffinityReceipt]:
        if session_id in self._loaded:
            return self._receipts[session_id]
        self._loaded.add(session_id)
        receipts: dict[str, AccountAffinityReceipt] = {}
        self._receipts[session_id] = receipts
        try:
            path = self.path_for(session_id)
            with path.open("rb") as stream:
                raw = stream.read(_MAX_RECEIPT_BYTES + 1)
            if len(raw) > _MAX_RECEIPT_BYTES:
                return receipts
            payload = json.loads(raw)
            if (
                not isinstance(payload, dict)
                or type(payload.get("schema")) is not int
                or payload.get("schema") != _SCHEMA
            ):
                return receipts
            records = payload.get("providers")
            if not isinstance(records, dict) or len(records) > 128:
                return receipts
            for provider, record in records.items():
                if not isinstance(provider, str) or not isinstance(record, dict):
                    continue
                try:
                    receipt = AccountAffinityReceipt(**record)
                except (TypeError, ValueError):
                    continue
                if (
                    receipt.namespace == self.namespace
                    and receipt.session_id == session_id
                    and receipt.provider == provider
                    and receipt.valid(int(time.time() * 1000))
                ):
                    receipts[provider] = receipt
                    self._deadlines[(session_id, provider)] = (
                        time.monotonic() + (receipt.expires_at_ms - time.time() * 1000) / 1000
                    )
        except (OSError, ValueError, TypeError):
            pass  # Missing/corrupt receipts are a policy re-pick, not an outage.
        return receipts

    def get(
        self,
        session_id: str,
        provider: str,
        model_id: str,
        compatibility: str,
        *,
        now_ms: int | None = None,
        monotonic: float | None = None,
    ) -> AccountAffinityReceipt | None:
        """Read lifetime/model/prefix-compatible metadata without renewing it.

        AuthStore must additionally compare endpoint_mode using the actual
        client and candidate identity before this receipt can select an account.
        A raw inspection has neither of those concrete dispatch inputs.
        """
        receipt = self._load(session_id).get(provider)
        now = int(time.time() * 1000) if now_ms is None else now_ms
        mono = time.monotonic() if monotonic is None else monotonic
        deadline = self._deadlines.get((session_id, provider), -math.inf)
        if (
            receipt is None
            or not receipt.valid(now)
            or mono >= deadline
            or receipt.model_id != model_id
            or receipt.compatibility != compatibility
        ):
            return None
        return receipt

    def copy_session_receipts(self, source_session_id: str, target_session_id: str) -> None:
        """One-way seed ``target_session_id`` with valid receipts from ``source_session_id``.

        Copies into ``target_session_id``'s own in-memory map (without sharing
        mutable state or extending expiries) so a true transcript fork hits the
        parent's warm account on its first turn while independent child failures
        never mutate the parent's receipts.
        """
        if not source_session_id or not target_session_id or source_session_id == target_session_id:
            return
        source = self._load(source_session_id)
        if not source:
            return
        now = int(time.time() * 1000)
        mono = time.monotonic()
        target = self._load(target_session_id)
        changed = False
        for provider, receipt in source.items():
            if provider in target:
                continue
            deadline = self._deadlines.get((source_session_id, provider), -math.inf)
            if not receipt.valid(now) or mono >= deadline:
                continue
            target[provider] = AccountAffinityReceipt(
                receipt.schema,
                target_session_id,
                receipt.provider,
                receipt.namespace,
                receipt.account_id,
                receipt.account_created_at,
                receipt.model_id,
                receipt.endpoint_mode,
                receipt.compatibility,
                receipt.sent_at_ms,
                receipt.completed_at_ms,
                receipt.expires_at_ms,
                receipt.ttl_source,
            )
            self._deadlines[(target_session_id, provider)] = deadline
            changed = True
        if changed:
            self._receipts[target_session_id] = target

    def record(
        self,
        session_id: str,
        provider: str,
        account_id: int,
        account_created_at: int,
        model_id: str,
        hint: CacheAffinityHint,
        *,
        sent_at_ms: int,
        sent_monotonic: float,
        completed_at_ms: int | None = None,
    ) -> bool:
        now = int(time.time() * 1000) if completed_at_ms is None else completed_at_ms
        if type(hint.ttl_ms) is not int or not 0 < hint.ttl_ms <= _MAX_TTL_MS:
            return False
        if not math.isfinite(sent_monotonic) or not 0 <= sent_monotonic <= time.monotonic():
            return False
        receipt = AccountAffinityReceipt(
            _SCHEMA,
            session_id,
            provider,
            self.namespace,
            account_id,
            account_created_at,
            model_id,
            hint.endpoint_mode,
            hint.compatibility,
            sent_at_ms,
            now,
            sent_at_ms + hint.ttl_ms,
            hint.ttl_source,
        )
        if not receipt.valid(now):
            return False
        records = self._load(session_id)
        previous = records.get(provider)
        if previous is not None and previous.valid(now) and previous.sent_at_ms > sent_at_ms:
            # A slow old response cannot switch a newer account/prefix. For the
            # exact same compatible identity, retain a genuinely longer observed
            # wire lease rather than shortening it merely by completion order.
            same_identity = (
                previous.account_id == account_id
                and previous.account_created_at == account_created_at
                and previous.model_id == model_id
                and previous.endpoint_mode == hint.endpoint_mode
                and previous.compatibility == hint.compatibility
            )
            if not same_identity or receipt.expires_at_ms <= previous.expires_at_ms:
                return False
        if (
            previous is not None
            and previous.valid(now)
            and previous.account_id == account_id
            and previous.account_created_at == account_created_at
            and previous.model_id == model_id
            and previous.compatibility == hint.compatibility
            and previous.expires_at_ms >= receipt.expires_at_ms
        ):
            # A shorter compatible wire lease does not erase a longer useful
            # success already observed for the same immutable account.
            return False
        records[provider] = receipt
        self._deadlines[(session_id, provider)] = sent_monotonic + hint.ttl_ms / 1000
        self._save(session_id, records)
        return True

    def invalidate(
        self,
        session_id: str,
        provider: str,
        *,
        account_id: int | None = None,
        sent_at_ms: int | None = None,
    ) -> None:
        records = self._load(session_id)
        receipt = records.get(provider)
        if receipt is None:
            return
        if account_id is not None and receipt.account_id != account_id:
            return
        if sent_at_ms is not None and receipt.sent_at_ms > sent_at_ms:
            return
        if records.pop(provider, None) is not None:
            self._deadlines.pop((session_id, provider), None)
            self._save(session_id, records)

    def _save(self, session_id: str, records: dict[str, AccountAffinityReceipt]) -> None:
        temporary: str | None = None
        try:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            payload = json.dumps(
                {
                    "schema": _SCHEMA,
                    "providers": {
                        provider: asdict(receipt) for provider, receipt in records.items()
                    },
                },
                sort_keys=True,
            )
            # Same private tempfile+replace pattern used by monitors/state.py;
            # a partial write must never turn a previous receipt into a lease.
            fd, temporary = tempfile.mkstemp(prefix=".affinity-", dir=self.root)
            with os.fdopen(fd, "w") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path_for(session_id))
            temporary = None
        except OSError:
            logger.warning("Account affinity retained in memory only; local receipt write failed")
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
