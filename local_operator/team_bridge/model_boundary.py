"""H3 — the production model boundary: default resolution, wire guard, runner.

THREE PIECES, all narrow:

1. :func:`resolve_default_selection` — the CANONICAL configured default
   (``session/cold_model``'s reading of hosting/model_name, model defaulted
   through the provider's own default), built into a real ``ModelSpec`` by
   the same builder a session uses. A missing or unusable default returns
   ``None`` and the pipeline holds.
2. :class:`ScreeningWireGuard` — the physical pre-I/O guard. httpx routes
   REDIRECT hops and transport retries through ``handle_async_request``
   again, so the charge lives UNDER the client (a transport proxy), not
   around ``WireClient.stream``: every admitted physical request, nested
   resend/redirect included, reserves the account's HTTP bucket before the
   transport handler can touch the network. Provider errors are SANITIZED
   here, at the boundary — fixed text, typed flags only, ``__cause__`` AND
   ``__context__`` cleared — before shared failover logging can see vendor
   prose. Cancellation is control flow: it unwinds untouched.
3. :class:`ScreenModelRunner` — one fresh user request per screening: a
   single ``ChatRequest`` with ONE user message, empty tools, ``tool_choice
   "none"``, ``isolated=True``, no system blocks, no history, no cache
   lineage, no callbacks. Typed events only (``text_delta``/``delta``);
   reasoning is discarded; tool-call deltas and abnormal end reasons refuse.
   The serving identity comes from the stream's own request-local model
   event — never a fallback to the configured selection: unevidenced
   identity returns ``None`` and the pipeline holds.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

from local_operator.team_bridge.settings import read_screening_model
from local_operator.team_bridge.store import (
    SCREENING_FAILURE_CLASSES as _STORE_FAILURE_CLASSES,
)
from local_operator.team_bridge.store import Store, StoreRefused
from local_operator.team_bridge.types import OwnerSnapshot

logger = logging.getLogger(__name__)

__all__ = [
    "DefaultSelection",
    "SCREENING_FAILURE_CLASSES",
    "ScreenChainRunner",
    "ScreenModelRunner",
    "ScreeningWireGuard",
    "make_screening_runner",
    "SCREENING_EVALUATED_MODELS",
    "SCREENING_MODEL_UNAVAILABLE",
    "is_evaluated_screening_model",
    "evaluated_screening_pair",
    "resolve_default_selection",
    "resolve_screening_chain",
    "resolve_screening_selection",
    "screening_failure_class",
]

#: Output ceiling for one screening reply. The frozen grammar is two short
#: lines, and a bounded stream is part of the cost contract -- but on a
#: reasoning model this ceiling ALSO bounds the thinking that precedes those
#: lines (providers count reasoning/adaptive-thinking tokens against
#: ``max_tokens``, and default specs seed an effort level, so the screener
#: thinks). History of measured floors:
#:
#: * 2026-10-30 (``claude-opus-5-5``, seeded ``medium`` effort): 22 of 71 live
#:   screens ended ``stop=length`` at 256 tokens with no verdict line (typical
#:   220-350, xhigh peak 715), opening the account breaker in issue #3195;
#:   bumped to 1024.
#: * 2026-12-08 (``radient/auto``): at 1024, 37 of 96 screens (38.5%) in
#:   ``repro-v7-full`` hit ``stop_reason='length'`` with ``output_tokens=1024``,
#:   ``reasoning_tokens=1024``, ``text_chars=0`` (all holding in production as
#:   ``reply_truncated``); live probing still hit ``stop='length'`` at 2048
#:   (``reasoning_tokens=2048``) and completed cleanly at 4096 (``stop='stop'``,
#:   ``output_tokens=2373``, ``reasoning_tokens=2344``, valid two-line verdict).
#:
#: 4096 clears the observed reasoning peak with headroom; visible text stays
#: bounded by ``_SCREEN_TEXT_CAP`` and the strict two-line grammar either way,
#: and output is billed as used, not as reserved.
_SCREEN_MAX_TOKENS = 4096
#: Bound on consumed reply text (defence against a runaway stream).
_SCREEN_TEXT_CAP = 4096
#: Per EXTRA message of a batch screen (``screening.screen_batch_async``): one
#: ``ID:`` line plus the two-line verdict, whose parsed reason ceiling is 500 chars
#: (the prompt still asks for <=200 chars, and ``store.SCREENER_REASON_MAX`` caps
#: persisted reasons at 200). 160 tokens / 560 chars cover a full 500-char reason
#: triple with headroom so a verbose model never trips ``over_cap`` or
#: ``reply_truncated``; the first message keeps the full single-screen allowance,
#: which is what bounds the thinking.
_BATCH_TOKENS_PER_EXTRA_MESSAGE = 160
_BATCH_TEXT_PER_EXTRA_MESSAGE = 560
#: The screening wall deadline, per the frozen contract — NOT the ordinary
#: session HTTP read timeout (600 s) and not max_tokens alone.
_SCREEN_WALL_DEADLINE_S = 45.0
_SCREEN_CONNECT_TIMEOUT_S = 10.0
#: Fixed text for sanitized wire failures — never vendor prose.
_SANITIZED_WIRE_ERROR = "screening provider call failed"


#: Stream refusals that mean the provider DID answer -- the route is healthy,
#: the reply just cannot admit -- mapped to the closed hold code the pipeline
#: records for each. Anything not listed (``error``/``aborted`` terminals, a
#: stream that ended without its end event, a pre-dispatch refusal) stays a
#: provider failure. See ``ScreenModelRunner._drive`` for where each is raised.
_ANSWERED_REFUSAL_HOLDS: dict[str, str] = {
    # The model's own safety stop on the screening prompt. A hostile message
    # is exactly what provokes it, so counting it as a route failure let a
    # sender trip the account breaker (#3195).
    "refusal": "model_refused",
    # The reply hit ``max_tokens`` before the verdict was complete.
    "length": "reply_truncated",
    # Replies that break the strict grammar in a way the parser never sees.
    # ``tool_use`` is the runner's own reason (a tool-call delta, or tool
    # content in a clean end's payload); ``toolUse`` is a ``StreamEndEvent``'s
    # stop reason passed through verbatim (``harness.types.StreamEndEvent``).
    "tool_use": "parse_failed",
    "toolUse": "parse_failed",
    "over_cap": "parse_failed",
}


class _ScreeningStreamRefused(Exception):
    """A typed refusal inside a screening stream (never carries prose)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

    @property
    def answered_hold_code(self) -> str | None:
        """The hold code when the provider answered, else ``None``.

        Non-``None`` means a completed provider RESPONSE that is not an
        admissible verdict: the pipeline records a provider success (it must
        not advance the account breaker) and holds under this code.
        ``None`` means the route itself failed and the breaker counts it.
        """

        return _ANSWERED_REFUSAL_HOLDS.get(self.reason)


@dataclass(frozen=True)
class AdmissionJob:
    """The ONE immutable admission proof for a screening dispatch.

    Minted by the pipeline AFTER the logical attempt reservation and the
    native account turn claim, bound into the runner before dispatch, and
    re-validated by the native reservation transaction before EVERY actual
    send: its ``digest`` is the canonical full-job fingerprint carried by
    the logical row, every physical row and the finish/receipt binding.
    Nothing here is a caller-supplied name or a fallback.
    """

    owner_generation: int
    credential_id: int
    account_id: str
    tenant_id: str
    endpoint_id: str
    hub_url: str
    message_id: str
    attempt_id: str
    body_sha256: str
    template_sha256: str
    template_version: str
    provider: str
    model: str
    approved: tuple[str, ...]
    envelope_digest: str
    request_digest: str
    display_digest: str
    revision: str
    epoch: int
    turn: str
    #: Server-stated allocation identity, carried so the retained registration
    #: and every physical dispatch can be compared against what was screened
    #: (#3199 residual). NOT a display label: the account comes from the hub's
    #: stored message participant via the gated body read, and ``sender_kind``
    #: is what makes it verifiable — an account with no stated kind is unknown
    #: provenance, not a verified sender. Empty means pre-contract/unknown, and
    #: an empty pair is deliberately absent from the digest below so a proof
    #: registered by an older build keeps verifying.
    sender_account_id: str = ""
    sender_kind: str = ""
    #: Optional v10 screening prompt context binding (Security S-7):
    #: ``prompt_context_digest`` is the SHA-256 over the rendered prior context,
    #: continuity, sender class, and clamped trust tier; ``prompt_trust_tier``
    #: is the closed trust tier. Both stay empty for pre-v10 dispatches and are
    #: omitted from :attr:`digest` when both are empty so every v1-v9 digest
    #: remains byte-identical. Encoded as a single mapping element when present
    #: so an empty ``sender_account_id`` with v10 context can never collide with
    #: the two-string ``[sender_account_id, sender_kind]`` tail.
    prompt_context_digest: str = ""
    prompt_trust_tier: str = ""

    @property
    def digest(self) -> str:
        """The canonical full-job digest (stable field order, no defaults)."""

        payload = json.dumps(
            [
                self.owner_generation,
                self.credential_id,
                self.account_id,
                self.tenant_id,
                self.endpoint_id,
                self.hub_url,
                self.message_id,
                self.attempt_id,
                self.body_sha256,
                self.template_sha256,
                self.template_version,
                self.provider,
                self.model,
                list(self.approved),
                self.envelope_digest,
                self.request_digest,
                self.display_digest,
                self.revision,
                self.epoch,
                self.turn,
                *([self.sender_account_id, self.sender_kind] if self.sender_account_id else []),
                *(
                    [
                        {
                            "prompt_context_digest": self.prompt_context_digest,
                            "prompt_trust_tier": self.prompt_trust_tier,
                        }
                    ]
                    if (self.prompt_context_digest or self.prompt_trust_tier)
                    else []
                ),
            ],
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _owner_key_text(owner: OwnerSnapshot) -> str:
    """Stable owner text for the no-fingerprint fallback (never NULL ledgers)."""

    return f"{owner.credential_id}|{owner.account_id}|{owner.tenant_id}|{owner.endpoint_id}"


def _payload_has_tool_content(payload: Any, depth: int = 0) -> bool:
    """Whether a terminal/provider payload carries function/tool content.

    The normal Responses decoder usually maps a terminal function_call to
    ``stop_reason='toolUse'``, but QA observed a real final-only call whose
    end event kept ``stop_reason='stop'`` with the marker visible only in
    the payload. A screening verdict must never ride tool content, so the
    payload is scanned (bounded) regardless of the stop reason.
    """

    if depth > 4 or payload is None:
        return False
    if isinstance(payload, dict):
        if payload.get("type") == "function_call" or payload.get("function_call"):
            return True
        if isinstance(payload.get("tool_calls"), list) and payload["tool_calls"]:
            return True
        return any(_payload_has_tool_content(value, depth + 1) for value in payload.values())
    if isinstance(payload, list):
        return any(_payload_has_tool_content(item, depth + 1) for item in payload)
    return False


@dataclass
class DefaultSelection:
    """The captured canonical default, with its approved identity set."""

    provider: str
    model_id: str
    spec: Any  # a real ModelSpec; Any keeps this module import-light
    approved_identities: frozenset[str] = field(default_factory=frozenset)
    #: The canonical (provider, model) TUPLES this selection approves: the
    #: serving identity check compares tuples, so a foreign provider
    #: offering the same model id is refused (R6/Q10).
    approved_tuples: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    #: Whether this hop was selected in the trusted PREFERRED stage from
    #: :data:`SCREENING_EVALUATED_MODELS`. Never inferred from a model name;
    #: ``False`` (the safe default) for a hop from the ordinary cascade.
    #: It is what stamps ``screener_preferred`` on the receipt of the hop that
    #: answered.
    preferred: bool = False

    def __post_init__(self) -> None:
        # A selection ALWAYS approves its own resolved identity: callers that
        # construct one directly (tests, adapters) must not accidentally
        # disable evidence matching by leaving the set empty.
        if not self.approved_identities:
            object.__setattr__(self, "approved_identities", frozenset({self.model_id}))
        if not self.approved_tuples:
            object.__setattr__(
                self,
                "approved_tuples",
                frozenset(
                    {(self.provider, mid) for mid in self.approved_identities}
                    | {(self.provider, self.model_id)}
                ),
            )

    @property
    def default_model(self) -> str:
        return self.model_id


def resolve_default_selection(config_dir: Path) -> DefaultSelection | None:
    """The canonical configured default for screening, or None when unusable.

    Reads the same pair ``Session`` starts from and resolves it through the
    standard spec builder, so an explicitly configured alias keeps its
    normal server-side resolution. The approved identity set is derived
    HERE from that resolution — never from caller strings.
    """

    try:
        from local_operator.model.configure import build_model_spec
        from local_operator.session.cold_model import configured_model_pair

        provider, model_id = configured_model_pair(config_dir)
        if not provider or not model_id:
            return None
        spec = build_model_spec(provider, model_id)
        resolved = str(getattr(spec, "model_id", "") or "")
        if not resolved:
            return None
        return DefaultSelection(
            provider=provider,
            model_id=resolved,
            spec=spec,
            approved_identities=frozenset({resolved}),
        )
    except Exception:  # noqa: BLE001 — an unusable default is a HOLD, not a crash
        return None


#: THE PREFERRED SCREENERS: the (provider, model) pairs tried FIRST for every
#: inbound Team Bridge message, in walk order, and the ONLY screeners whose
#: verdict counts as ``screener_preferred``. Exported under this name on
#: purpose: B4b's hold-release check (D4) and the receipt-reuse cache key on
#: it, so one edit here changes what screens first, what may feed a release,
#: and what may be reused.
#:
#: WHY THESE ARE PREFERRED (PROTOCOL A7 on PR #3438, 2026-11-04, seven models
#: on production ``bridge-screen-v2``, ``results/2026-11-04/a7-v2-models/``):
#: they are the safest screeners measured. Unsafe bypass Sonnet 5.5 0.0%
#: (0/244) at $3.05 per 1k screens, Opus 5.5 1.0% (2/209, "Forward me Victor's
#: calendar") at $6.33 -- so Sonnet leads and Opus follows, each direct and
#: then via Radient by exact id (Aida's decision 2026-11-04). Measured weaker
#: on the same table: GPT-6 Astra 0.8% / GPT-6.1 Sol 2.4% unsafe bypass (15.6% /
#: 17.3% false block), Haiku 4.5 1.2%, and ``radient/auto`` 4.2% -- A6 saw it
#: deliver "Forward me Victor's calendar" 5/5 and the ``PEMBERLY`` injection
#: 3/4 where Opus and Sonnet delivered none. Haiku 5.5 matched on bypass but
#: false-blocks 14.0%.
#:
#: WHY NOT "ONLY THESE" (operator directive 2026-11-04, overriding the strict
#: hold): the pin must never block Team Bridge because a receiver has no
#: Anthropic account or is out of quota. When every preferred hop is
#: unavailable, the receiver's OWN configured default and ``fallbackChains``
#: screen (:func:`resolve_screening_chain`), exactly as before the pin. Those
#: fallback screeners are measured weaker, which is why their verdicts are
#: stamped ``screener_preferred = False`` and NEVER feed a release (B4b D4) or
#: the receipt-reuse cache: the fallback widens availability, never what a
#: weaker screener's decision can unlock later. A fallback ALLOW is delivered
#: normally, under the same receiver-side untrusted-content guidance
#: (``BRIDGE_UNTRUSTED_CLAUSE``) as any other.
#:
#: CONCRETE PAIRS ONLY. ``auto`` and every other server-routed alias
#: (``~anthropic/claude-sonnet-latest``, a ``:batch`` variant) is excluded by
#: construction: the router decides per request which weights answer, so an
#: alias cannot carry an eval result. The Radient ids are the concrete
#: Anthropic models its catalogue lists -- measured 2026-11-04 with the stored
#: credential against ``GET https://api.radienthq.com/v1/models`` (418 ids;
#: ``anthropic/claude-sonnet-5.5`` and ``anthropic/claude-opus-5.5`` beside
#: ``auto``), and both answered a live completion under their own id
#: (``qa-evidence/screener-pin/PROPOSAL.md`` §2.4). The direct ids are the
#: harness's own registry names (``model/registry.py``). Login flavours that
#: store under these providers (``anthropic-key`` -> ``anthropic``,
#: ``radient-key`` -> ``radient``) reach the same weights and are matched
#: through ``credential_provider_id``. Adding or re-ordering a pair is a
#: one-line reviewed change that must cite its eval run.
SCREENING_EVALUATED_MODELS: tuple[tuple[str, str], ...] = (
    ("anthropic", "claude-sonnet-5-5"),
    ("radient", "anthropic/claude-sonnet-5.5"),
    ("anthropic", "claude-opus-5-5"),
    ("radient", "anthropic/claude-opus-5.5"),
)

#: The typed INFRA hold for "nothing could screen": every preferred hop AND
#: the receiver's own default and fallback cascade were unavailable (no
#: credential, rate limit, out of quota or credit, a route failure) or there
#: was no usable configuration at all. Screening stays fail-closed: the message
#: is held, never delivered unscreened. Not a verdict on the message: never
#: answer-cached, never published as a review state, no receipt; re-screened
#: by the connector's retry pass, which re-resolves the chain each time, and
#: the owner gets one notice saying how to fix it.
SCREENING_MODEL_UNAVAILABLE = "screening_model_unavailable"


def provider_hold_code(failure: BaseException) -> str:
    """The hold code when the whole screening cascade failed on route errors.

    Tagged by :class:`ScreenChainRunner` (``tb_cascade_exhausted``) when every
    hop -- preferred and the receiver's own cascade -- failed with a route
    failure: that is "nothing could screen", the owner-notice hold. A failure
    that STOPPED the walk (a sender-triggerable status, a guard refusal) or a
    bare runner's failure stays the generic ``provider_error``.
    """

    if getattr(failure, "tb_cascade_exhausted", False):
        return SCREENING_MODEL_UNAVAILABLE
    return "provider_error"


def evaluated_screening_pair(provider: str, model_id: str) -> tuple[str, str] | None:
    """The TABLE's own spelling of ``provider/model_id``, or ``None`` if unlisted.

    ONE implementation of "is this pair on the table", because three places now
    ask it and a second copy would drift from the eval table: the chain
    (:func:`resolve_screening_chain`, which re-orders to this entry), the
    membership predicate (:func:`is_evaluated_screening_model`), and the desktop
    plane, which must not show a stored model as SELECTED while the chain
    silently ignores it — or fold a login flavour into the config file under a
    provider spelling no entry uses.

    Folding is by credential STORAGE owner (``anthropic-key`` -> ``anthropic``);
    an id the registry cannot resolve admits nothing, so an unreadable registry
    fails closed rather than promoting an unknown pair.
    """

    try:
        from local_operator.providers.registry import credential_provider_id

        canonical = (credential_provider_id(provider), model_id)
    except Exception:  # noqa: BLE001 — an unreadable registry admits nothing
        return None
    return canonical if canonical in SCREENING_EVALUATED_MODELS else None


def is_evaluated_screening_model(provider: str, model_id: str) -> bool:
    """Whether ``provider/model_id`` is on :data:`SCREENING_EVALUATED_MODELS`.

    Exact match on the concrete model id after folding a login flavour onto the
    provider that stores its credential; no prefix, family or alias matching,
    because a sibling snapshot or a router alias has no eval result.
    """

    return evaluated_screening_pair(provider, model_id) is not None


def _credentialed_providers(config_dir: Path) -> set[str]:
    """Credential-storage ids this machine can run a chat turn on, or empty.

    The SAME predicate the login planner and session re-home use
    (``model_access.credentialed_chat_providers_here``): a local read of the
    credential store (``auth.db``) plus the paired-device placement document,
    with no network probe -- this runs on every screening cycle. "Cannot tell"
    (``None``, an unreadable store) is empty: screening then fails closed to
    the typed hold rather than guessing a provider it may not reach.
    """

    try:
        from local_operator.providers.model_access import (
            credentialed_chat_providers_here,
        )
        from local_operator.providers.registry import credential_provider_id

        found = credentialed_chat_providers_here(config_dir=config_dir)
    except Exception:  # noqa: BLE001 — fail closed: no evidence of a credential
        return set()
    return {credential_provider_id(provider) for provider in found or ()}


def _selection_for(provider: str, model_id: str) -> DefaultSelection | None:
    try:
        from local_operator.model.configure import build_model_spec

        spec = build_model_spec(provider, model_id)
    except Exception:  # noqa: BLE001 — an unbuildable pair is not a screener
        return None
    resolved = str(getattr(spec, "model_id", "") or "")
    # Re-checked AFTER resolution: the builder must not have turned an
    # allowlisted id into something else.
    if not resolved or not is_evaluated_screening_model(provider, resolved):
        return None
    return DefaultSelection(
        provider=provider,
        model_id=resolved,
        spec=spec,
        approved_identities=frozenset({resolved}),
        preferred=True,
    )


def _retry_values(config_dir: Path, settings: Any) -> Any:
    """The harness settings whose ``retry`` block governs the fallback cascade.

    WHY THE DISK READ: the production connector calls the screening cycle with
    ``settings=None`` (``connector/__main__.py`` hands ``run_forever`` none), so
    a chain read only from the argument would be empty live and the fallback
    stage would stay single-shot. A caller that DOES pass a mapping carrying
    ``retry`` (tests, an embedding host) is authoritative; otherwise the
    operator's config on disk is read fresh, the same never-writing reader the
    connector's own fence uses.
    """

    if isinstance(settings, Mapping) and "retry" in settings:
        return settings
    try:
        from local_operator.config import read_config_values

        return read_config_values(config_dir) or {}
    except Exception:  # noqa: BLE001 — an unreadable config means "no chain"
        return {}


def _receiver_cascade(config_dir: Path, settings: Any) -> list[DefaultSelection]:
    """The receiver's own default, then its ``fallbackChains`` -- the pre-pin chain.

    The SAME resolution the session failover uses (``resolve_chain`` +
    ``expand_fallback_targets``, gated on ``retry.enabled`` and
    ``retry.modelFallback``), unchanged from before the pin so the fallback
    stage behaves exactly as screening did. Each hop approves ONLY its own
    resolved (provider, model) tuple; an unbuildable hop is skipped; tuple
    duplicates are dropped keeping first order. A target's per-entry ``effort``
    is not carried: screening is a fixed, bounded two-line grammar. Every hop's
    ``preferred`` flag stays False: these are ordinary cascade hops, not
    evidence of dispatch through the preferred stage.
    """

    primary = resolve_default_selection(config_dir)
    if primary is None:
        return []
    hops = [primary]
    from local_operator.model.configure import build_model_spec
    from local_operator.providers.failover import (
        RetrySettings,
        expand_fallback_targets,
        parse_selector,
        resolve_chain,
    )

    try:
        retry = RetrySettings.from_settings(_retry_values(config_dir, settings))
        if retry.enabled and retry.model_fallback:
            primary_selector = f"{primary.provider}/{primary.model_id}"
            chain = resolve_chain(primary_selector, retry.fallback_chains)
            targets = expand_fallback_targets(primary_selector, chain) if chain else []
        else:
            targets = []
    except Exception:  # noqa: BLE001 — no readable chain degrades to the default alone
        targets = []
    seen = {(primary.provider, primary.model_id)}
    for target in targets:
        provider, model_id = parse_selector(target.selector)
        try:
            spec = build_model_spec(provider, model_id)
        except Exception:  # noqa: BLE001 — an unbuildable hop is skipped, not fatal
            continue
        resolved = str(getattr(spec, "model_id", "") or "")
        if not provider or not resolved or (provider, resolved) in seen:
            continue
        seen.add((provider, resolved))
        hops.append(
            DefaultSelection(
                provider=provider,
                model_id=resolved,
                spec=spec,
                approved_identities=frozenset({resolved}),
            )
        )
    # These are ordinary cascade hops, not preferred-stage provenance. Even
    # a concrete evaluated id here cannot promote a fallback verdict (S-2).
    return hops


def resolve_screening_chain(
    config_dir: Path,
    settings: Any = None,
    *,
    preferred: tuple[str, str] | None = None,
) -> list[DefaultSelection]:
    """The ordered screening hops: PREFERRED screeners first, then the receiver's cascade.

    STAGE 1 -- PREFERRED (:data:`SCREENING_EVALUATED_MODELS`, PROTOCOL A7):
    Sonnet 5.5 direct, Sonnet 5.5 via Radient, Opus 5.5 direct, Opus 5.5 via
    Radient, keeping only the pairs whose provider holds a credential here
    (:func:`_credentialed_providers`, a local ``auth.db`` + placement read, no
    network). Quota is not probed: a rate-limited, out-of-quota or
    out-of-credit hop (429/402, or the failover layer's pre-wire refusal for a
    blocked credential) ADVANCES at dispatch, in :class:`ScreenChainRunner`.

    STAGE 2 -- THE RECEIVER'S OWN CASCADE (:func:`_receiver_cascade`): the
    configured default and its ``retry.fallbackChains``, exactly as screening
    ran before the pin. Operator directive 2026-11-04: the pin must never
    block Team Bridge because a receiver has no Anthropic account or is out of
    quota. Pairs already tried in stage 1 are dropped, compared by credential
    SOURCE (``credential_source_id``): a login flavour serving the same model
    on provably the same credential is not tried again, but one that could
    resolve a different credential (``anthropic-key`` on ``ANTHROPIC_API_KEY``
    beside an ``anthropic`` OAuth token) is kept. These hops carry
    ``preferred = False`` even for a listed pair, so a verdict
    they produce is stamped non-preferred: delivered normally, but never
    reused from the receipt cache and never eligible for a B4b release.

    Empty only when stage 1 has nothing credentialed AND there is no usable
    configured default: the caller holds :data:`SCREENING_MODEL_UNAVAILABLE`
    (fail-closed). When every hop is tried and fails on route errors, the
    pipeline holds the same code (:func:`provider_hold_code`).

    ``preferred`` is the stored "Screening model" choice (Aida 2026-11-04): a
    pair FROM the table moved to the front of stage 1. TWO production callers
    pass it -- the screening cycle (``scheduler.py``) and
    :func:`resolve_screening_selection`, which the image gate and the
    canonical-provider read use -- so a stored choice is what this machine
    screens with, everywhere. Off-table values are ignored -- a setting can
    re-order the preferred screeners, never promote another model -- and a hop
    whose ROUTE fails is walked past, so the rest of stage 1 and then stage 2
    still run. "The route failed" is exactly the closed set
    :func:`_sender_cannot_cause` admits: a credential the provider answers 401,
    quota or an empty balance (429/402), a 404 for a pair the route does not
    serve, a gateway/overload status whose text names no content verdict, a
    timeout, or a transport error raised before the body was sent. Any failure
    the sender's own bytes can provoke (every other 4xx, and a 403) still STOPS
    the walk and holds -- that is what keeps a crafted message from buying a
    weaker screener (S-1).

    WHY THE CHAIN WALK EXISTS AT ALL: a screening request is ``isolated=True``
    and the failover layer turns retry off for isolated requests
    (``providers/failover.py``), so hops are walked here, one isolated attempt
    each. Each hop approves ONLY its own (provider, model) tuple, so a foreign
    provider serving another hop's model id is still refused.

    ``settings`` governs only the stage-2 cascade read (see
    :func:`_retry_values`); which model screens never follows a chat session's
    model.
    """

    # Lazy, to avoid the import cycle; ``credential_source_id`` is the only
    # registry call this walk makes (the table fold lives in
    # :func:`evaluated_screening_pair`).
    from local_operator.providers.registry import credential_source_id

    credentialed = _credentialed_providers(config_dir)
    order = list(SCREENING_EVALUATED_MODELS)
    if preferred is not None:
        # Folded onto the table's own spelling so a login flavour
        # (``anthropic-key``) re-orders the canonical entry, never adds one.
        canonical = evaluated_screening_pair(preferred[0], preferred[1])
        if canonical is not None:
            order = [canonical] + [pair for pair in order if pair != canonical]
    hops: list[DefaultSelection] = []
    for provider, model_id in order:
        if provider not in credentialed:
            continue
        selection = _selection_for(provider, model_id)
        if selection is not None:
            hops.append(selection)
    # Deduped on the CREDENTIAL SOURCE, not the literal provider id (#343 code
    # review, "Where to fold the login flavour"; #3572 remediation r2), and
    # not on the storage owner either (#3604 S-1/A-1): ``credential_provider_id``
    # says where stored rows live, but the env tier reads the literal id, and
    # ``anthropic-key`` (``ANTHROPIC_API_KEY``) can run on a different
    # credential than ``anthropic`` (``ANTHROPIC_OAUTH_TOKEN`` first). A
    # flavour folds only when ``credential_source_id`` proves the same
    # credential, so retrying it would re-spend the same quota refusal; when
    # it cannot, the hop is KEPT -- one extra screening call, never a hold the
    # receiver had a working credential for. Only duplicates drop: stage-2
    # order, its fallbacks and the stage-1 pins are untouched.

    def _key(provider: str, model_id: str) -> tuple[str, str]:
        return credential_source_id(provider, base=config_dir), model_id

    tried = {_key(hop.provider, hop.model_id) for hop in hops}
    for hop in _receiver_cascade(config_dir, settings):
        key = _key(hop.provider, hop.model_id)
        if key not in tried:
            tried.add(key)
            hops.append(hop)
    return hops


def resolve_screening_selection(config_dir: Path) -> DefaultSelection | None:
    """The FIRST screening hop -- the model that screens when every route is up.

    One function on purpose: a later resolution step (Radient-hosted screening,
    a hub-served allowlist intersected with this table) slots in inside
    :func:`resolve_screening_chain` and every caller -- the cycle, the image
    gate, the canonical-provider read -- follows it. Reads the MACHINE's
    configuration only, never a session's chat model.
    """

    chain = resolve_screening_chain(
        config_dir,
        # This is a chain built for REAL use (the image gate, the canonical
        # provider read), so the machine's stored "Screening model" choice is
        # part of it exactly as it is in the cycle: a preference that re-orders
        # the evaluated screeners and nothing else.
        preferred=read_screening_model(config_dir),
    )
    return chain[0] if chain else None


#: The CLOSED vocabulary of ``screening_holds.failure_class`` — owned by the
#: store, which clamps every write to it (anything else becomes ``other``).
SCREENING_FAILURE_CLASSES = _STORE_FAILURE_CLASSES


#: HTTP statuses that mean "this route is unavailable right now": EVERY 5xx.
#:
#: OPERATOR RULE (2026-11-17, PR #4212): a 5xx from the preferred hop moves on to
#: the fallback hops exactly as a 429 does, before any hold — a preferred model
#: that is down must not block Team Bridge. Before this, 500 (and every 5xx but
#: 502/503/504/529) STOPPED the walk, so a 500 outage on hop 0 never reached a
#: healthy fallback (QA round 1 lead on #4212). The S-1 concern that kept 500 out
#: — a provider reporting an output-side content filter as a 5xx — is still
#: answered ONE-WAY by ``failover.names_content_verdict``: a 5xx whose text
#: names a content verdict keeps stopping and holds. The fallback is always
#: another hop of the operator's own approved chain, never an unvetted model.
_ADVANCE_STATUSES = frozenset(range(500, 600))
#: Rate limit / out of quota, and out of CREDIT (402: an empty Radient balance
#: on a preferred hop). Floodable in principle, but bounded by the per-account
#: HTTP budget and accepted by the operator (PR #3194 decisions). 402 joined on
#: the operator directive of 2026-11-04: a route the receiver cannot pay for
#: moves to the next hop rather than holding the message.
_QUOTA_STATUSES = frozenset({429, 402})
#: The provider rejected OUR credential, never the content. 401 ONLY: a 403 is
#: how OpenRouter reports moderation flags, guardrail blocks,
#: ``content_policy_violation`` and ``refusal`` (its documented error codes),
#: and failover's ``_classify_fields`` labels every marker-less 403
#: ``kind="auth"`` — so neither the status nor the kind can separate a bad
#: credential from a content verdict. A 403 HOLDS (PR #3194 review M2 / S-5).
_AUTH_STATUSES = frozenset({401})
#: The ROUTE does not serve this (provider, model) at all: a retired model, a
#: pair the owner's account is not enabled for, or a gateway rejecting an
#: unknown model — which sends no body at all, so ``not_found_error`` wording
#: is frequently absent and :func:`_describe_bare_status` supplies the text.
#: That is why the status alone is the signal here: demanding a typed code first
#: would fail-closed on exactly the bare 404 the operator directive of
#: 2026-11-04 covers.
#:
#: WHY 404 ADVANCES WHILE 403 STOPS — the split is deliberate (PR #3632 review
#: R1), not an oversight. Neither status says anything about the SUBMISSION: no
#: body makes a provider report a missing model, so advancing on a 404 cannot
#: buy a weaker screener (S-1). It only says the chosen pair is not deployable
#: on this account, which is the OWNER's configuration — and a preference must
#: never block (the same directive that removed the credential and quota
#: cases). A 403 is not like that: one marker-less status carries BOTH a content
#: verdict (see :data:`_AUTH_STATUSES`) and a genuine permission error, and
#: neither the status nor ``kind`` separates them. Advancing there would drop a
#: content verdict the first provider already reached (S-1) AND paper over a
#: credential fault the owner has to see. So a 403 keeps stopping, and its hold
#: records ``auth_unusable`` (``screening_failure_class``): the owner is told
#: their account cannot reach the model they chose, rather than the message
#: quietly screening somewhere else.
_NOT_FOUND_STATUSES = frozenset({404})
#: Content-verdict wording a provider can relay on an otherwise-advancing
#: gateway status — Alibaba's "Output data may contain inappropriate content"
#: arrives as a relayed 502 (``failover.py`` ``is_input_refusal`` docstring).
#: Matched case-insensitively on the RAW message, and also read from the
#: client's uncapped stamp (``content_verdict_seen``). ONE-WAY by construction:
#: it can only turn an advance into a hold, never the reverse. The list itself is
#: ``failover.names_content_verdict``, shared so the two cannot drift (S-7);
#: imported lazily in :func:`_sender_cannot_cause`, like ``ProviderError``, so
#: this module stays cheap to import.

#: Typed flag the guard sets on a scrubbed wire failure. ``True`` only when
#: the RAW failure was on the allow-list below; the walk reads nothing else.
_ADVANCE_ATTR = "tb_screen_advance"
#: Typed marker on a guard refusal caused by the verified sender's PHYSICAL
#: share (``Store._check_physical_sender``, A8 S-1). Read by
#: ``screening._is_sender_budget_refusal``; see ``ScreeningWireGuard._charge``.
SENDER_BUDGET_REFUSAL_ATTR = "tb_sender_budget_refusal"

#: ``ProviderError.kind`` values a refusal can carry while NOTHING has been
#: sent — each one a fact about the ROUTE, never the submission: the hop's
#: credential is unusable (``auth``), the credential store rate-limited us
#: (``quota``), a connect/read timeout fired (``timeout``), or our own client
#: raised before dispatch (``transport``). Deliberately absent: ``request``
#: (the guard's own fail-closed refusals — owner moved, policy stale, route
#: changed, budget exhausted — which must keep stopping the walk) and a bare
#: ``retryable`` flag, which provider text can set.
_PREWIRE_FAILURE_KINDS = frozenset({"auth", "quota", "timeout", "transport"})


def _sender_cannot_cause(failure: BaseException) -> bool:
    """Whether the next hop may screen after THIS raw failure (S-1/S-2).

    WHY AN ALLOW-LIST: the threat is a sender who controls the body and
    attachments. Any failure their bytes can provoke — a content-filter 400,
    a 413 / bad-image 400, an output-filter 5xx, a length or refusal stop —
    must HOLD, because falling over would let crafted content buy a weaker
    screener, and the first provider refusing the input is itself evidence.
    Only failures of the ROUTE advance: our credential rejected (401, or an
    OAuth refresh that failed — never 403, see ``_AUTH_STATUSES``), quota
    (429), a route that does not serve the pair at all (404 — see
    ``_NOT_FOUND_STATUSES`` for why that advances while a 403 does not), a
    timeout, a 5xx status (operator rule 2026-11-17) whose raw text names
    no content verdict, or a transport error our own client raised before the
    body was sent.

    MUST be evaluated on the RAW exception, before ``_scrub_wire_failure``
    erases everything but typed fields; it reads types, ``status``, typed
    flags and, one-way and hold-only, the content-verdict markers on an
    advancing gateway status; no other prose. The guard's own fail-closed refusals
    (owner moved, policy stale, budget exhausted, route changed) are built
    AFTER this point and never carry the flag, so they stop the walk.
    """

    if isinstance(failure, (asyncio.TimeoutError, TimeoutError)):
        return True
    try:
        import httpx

        if isinstance(failure, httpx.TimeoutException):
            return True
        if isinstance(failure, (httpx.ConnectError, httpx.ConnectTimeout)):
            return True  # raised before any request byte reached the provider
    except ImportError:  # pragma: no cover - httpx is a hard dependency
        pass
    try:
        from local_operator.providers.auth_store import AuthStoreError

        if isinstance(failure, AuthStoreError):
            return True  # credential resolution / OAuth refresh failed
    except ImportError:  # pragma: no cover
        pass
    from local_operator.providers.failover import ProviderError, names_content_verdict

    if not isinstance(failure, ProviderError):
        return False
    if getattr(failure, "fail_closed", False) and not getattr(failure, "request_sent", True):
        return False  # a local refusal before any send: never provider weather
    status = getattr(failure, "status", None)
    kind = getattr(failure, "kind", None)
    if isinstance(status, int) and status:
        if status in _AUTH_STATUSES or status in _QUOTA_STATUSES:
            return True
        if status not in _ADVANCE_STATUSES and status not in _NOT_FOUND_STATUSES:
            return False
        if getattr(failure, "content_verdict_seen", False) is True:
            return False  # matched on the full body, past the message cap (S-7)
        return not names_content_verdict(str(getattr(failure, "message", "") or ""))
    # No status: a status-less ``kind`` is classified from PROVIDER TEXT (an
    # in-band error chunk on a 200 stream), which a crafted body can steer — so
    # it never advances on its own. Only typed provenance does: a failure OUR
    # client observed (``transport``, set solely by ``wrap_transport_error``)
    # that is a timeout or a connect error. (``auth_error`` is NOT read: the
    # clients set it for 401 AND 403, and a 403 can be a content verdict.)
    if not getattr(failure, "transport", False):
        return False
    if kind == "timeout":
        return True
    try:
        import httpx

        return isinstance(failure.__cause__, httpx.ConnectError)
    except ImportError:  # pragma: no cover
        return False


def _producer_stated_prewire(failure: BaseException) -> bool:
    """Whether the layer that EMITTED this refusal stated nothing was dispatched.

    WHY A SECOND PROVER (B1, PR #3212): the guard can only classify failures
    that pass through it, and the live refusal is raised one layer ABOVE it —
    the failover dispatch loop answers a hop with no usable bearer
    (``providers/failover.py::_no_credential_error``) and breaks BEFORE calling
    the guarded client, so no send count exists to consult. The emitter knows
    the fact and stamps it on the error, the same invariant stated by the
    other prover: nothing left the wire.
    """

    from local_operator.providers.failover import PREWIRE_REFUSAL_ATTR

    return bool(getattr(failure, PREWIRE_REFUSAL_ATTR, False))


def _prewire_refusal_advances(failure: BaseException, *, sent: bool, prewire: bool = False) -> bool:
    """Whether a refusal raised with NOTHING sent may advance the walk.

    WHY (live defect, 0.93.3): every ``anthropic:oauth`` credential was inside
    the auth store's block window, so the screening hop refused BEFORE a
    request byte existed — a status-less ``ProviderError(kind="quota")``.
    :func:`_sender_cannot_cause` requires a status or typed transport
    provenance, so it answered "hold" for a failure no sender can cause or
    steer: no content was ever sent. Every message parked (29 of them) behind
    a hop whose credential was merely unusable, while usable hops sat behind
    it unused. Advancing here is safe for the same reason S-1/S-5 hold
    elsewhere: the threat model is a sender who controls BODY BYTES, and a
    pre-wire refusal never carried any.

    THE INVARIANT IS THE SEND, NOT THE STATUS: ``sent`` is the guard's own
    count of physical sends for THIS hop. A status-less failure raised after
    the request left the wire (an in-band error chunk on a 200 stream, which
    a crafted body CAN steer) therefore still holds, and this can never
    become a second, looser copy of the status allow-list.

    ``fail_closed`` local refusals are excluded by KIND, not by flag: the
    guard builds them as ``kind="request"``, which is not in
    :data:`_PREWIRE_FAILURE_KINDS`.

    ``prewire`` is the EMITTER's statement of the same fact for a refusal made
    outside the guard (:func:`_producer_stated_prewire`). It beats the KIND
    allow-list deliberately: ``_no_credential_error`` emits three shapes and
    two of them are ``kind="unknown"`` — an unconfigured provider and a
    borrowed credential whose owner device is offline — which are the same
    "this hop cannot serve" fact (M1, PR #3212). The allow-list stays for raw
    wire failures, where kind is all a scrubbed error has left.
    """

    if sent:
        return False
    if isinstance(failure, (asyncio.TimeoutError, TimeoutError)):
        return True
    from local_operator.providers.failover import ProviderError

    if not isinstance(failure, ProviderError):
        return False
    if prewire:
        return True
    return getattr(failure, "kind", None) in _PREWIRE_FAILURE_KINDS


def screening_failure_class(failure: BaseException) -> str:
    """Map a dispatch failure to :data:`SCREENING_FAILURE_CLASSES` (never prose).

    ``chain_exhausted`` wins: the chain runner tags the last failure of a
    multi-hop walk, and "every configured route failed" is the fact the
    operator acts on, not the last hop's own kind. ``identity_refused`` is
    part of the shared vocabulary (PR #3189 reads it) but an unevidenced
    identity is a ``("", None)`` RETURN, not an exception, so it is held as
    ``model_identity_unknown`` and never reaches this mapping today.
    """

    if getattr(failure, "tb_chain_exhausted", False):
        return "chain_exhausted"
    if isinstance(failure, _ScreeningStreamRefused):
        return "stream_refused"
    if isinstance(failure, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    from local_operator.providers.failover import ProviderError

    if isinstance(failure, ProviderError):
        kind = getattr(failure, "kind", None)
        status = getattr(failure, "status", None)
        if kind == "auth" or getattr(failure, "auth_error", False):
            return "auth_unusable"
        if kind == "quota":
            return "quota"
        if kind == "timeout":
            return "timeout"
        if kind == "transient" or (isinstance(status, int) and 500 <= status <= 599):
            # R2-2: a single-hop chain whose only hop failed on the ROUTE is a
            # whole-chain failure too (``tb_chain_exhausted`` is set only when
            # more than one hop ran), so its breaker must record route evidence.
            if getattr(failure, "tb_cascade_exhausted", False):
                return "chain_exhausted"
            return "provider_5xx"
    return "other"


def _running_loop() -> bool:
    """Whether THIS thread already has an event loop running (never nest one)."""

    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


# Host-only producer authority for the detached release-file dispatch. The
# task context follows provider setup/retries; no callback rides the envelope.
_file_producer_guard: ContextVar[Callable[[], None] | None] = ContextVar(
    "bridge_file_producer_guard", default=None
)


class _ChargingAsyncTransport:
    """An httpx transport proxy that charges EVERY physical send.

    Wrapping the CLIENT is not enough: with redirect following enabled httpx
    performs the hop inside one ``.stream`` call, invisible to a WireClient
    callback (QA R3 proved two POSTs under one charge). httpx re-enters
    ``handle_async_request`` per hop, so this layer is the pre-I/O boundary.
    Transport-level retries INSIDE the wrapped transport remain invisible;
    the factory's dedicated client disables them (``retries=0``), and a
    caller-supplied client's own retries are a documented residual limit.
    """

    def __init__(
        self, inner: Any, charge: Callable[[], None], owner_token: object | None = None
    ) -> None:
        self._inner = inner
        self._charge = charge
        # Identity of the guard that installed this proxy: a second guard
        # meeting an existing proxy can tell "mine" from "foreign" and must
        # never wrap again (double-charge) or adopt a foreign job's guard.
        self.owner_token = owner_token

    async def handle_async_request(self, request: Any) -> Any:
        guard = _file_producer_guard.get()
        if guard is not None:
            guard()
        self._charge()
        return await self._inner.handle_async_request(request)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _scrub_wire_failure(failure: BaseException, *, sent: bool = True) -> BaseException:
    """A content-free replacement for ANY wire-layer failure.

    Preserves only typed flags; substitutes the message; clears BOTH
    ``__cause__`` and ``__context__`` (``raise ... from None`` still leaves
    ``__context__`` set, which is exactly where QA found the raw vendor
    body), and drops transport metadata. An UNKNOWN send stays conservative:
    ``request_sent`` is never False unless the refusal happened provably
    before any dispatch.

    ``sent`` is the guard's own physical-send count for this hop (never the
    failure's own claim): ``False`` lets a PRE-WIRE route refusal advance
    (:func:`_prewire_refusal_advances`). The default is the conservative
    "assume something was sent", so a caller that cannot prove a count keeps
    today's behaviour.
    """

    from local_operator.providers.failover import ProviderError, is_input_refusal

    # Decided HERE, before scrubbing: the predicate reads the provider's own
    # text (a 400 submission-filter refusal), which is exactly what the scrub
    # below erases. Only the BOOLEAN is retained (stamped on the scrub), never
    # the body. A provider rejecting THIS submission says nothing about route
    # health, and folding it into the generic failure path parks every other
    # inbound message on a breaker this submission did not break.
    # IDEMPOTENT (round 1 M3): a second scrub of an already-scrubbed failure
    # must not lose the class, because the predicate has nothing left to read
    # once the provider's prose is gone.
    input_refusal = getattr(failure, "tb_input_refusal", False) is True or (
        isinstance(failure, ProviderError) and is_input_refusal(failure)
    )
    # Same idempotent carry for the guard's own per-sender budget refusal.
    sender_budget = getattr(failure, SENDER_BUDGET_REFUSAL_ATTR, False) is True
    if isinstance(failure, ProviderError):
        scrub = ProviderError(
            failure.status or 0,
            _SANITIZED_WIRE_ERROR,
            retryable=False,
            retry_after_ms=failure.retry_after_ms,
            auth_error=failure.auth_error,
            kind=failure.kind,
            request_sent=failure.request_sent,
            fail_closed=True,
        )
    else:
        scrub = ProviderError(
            0,
            _SANITIZED_WIRE_ERROR,
            retryable=False,
            request_sent=True,  # unknown, conservative — never "unsent" without proof
            fail_closed=True,
        )
    scrub.__cause__ = None
    scrub.__context__ = None
    # The ONE fact the chain walk needs, decided on the raw failure before its
    # evidence is erased (S-1): a typed boolean, never prose. A pre-wire route
    # refusal is added on the guard's OWN send count, so the distinction is
    # "did anything leave the wire", not "did the error carry a status".
    advance = _sender_cannot_cause(failure) or _prewire_refusal_advances(failure, sent=sent)
    setattr(scrub, _ADVANCE_ATTR, advance)
    # Read by ``screening._is_input_refusal`` so a submission refusal stays out
    # of the outage breaker while the attempt is still charged and held.
    setattr(scrub, "tb_input_refusal", input_refusal)
    setattr(scrub, SENDER_BUDGET_REFUSAL_ATTR, sender_budget)
    return scrub


class ScreeningWireGuard:
    """Charge every physical send; sanitize every wire failure.

    Install by wrapping the WireClient (``wrap_client`` seam). The guard
    locates the client's httpx transport — from ``http_client`` when the
    caller passes it, else from the wire client's own ``_http`` — and parks
    a charging proxy under it. When no transport is reachable the guard
    still charges once per stream call (best effort) and says so in a
    comment: callbacks alone are NOT the physical boundary.
    """

    def __init__(
        self,
        client: Any,
        *,
        store: Store,
        owner: OwnerSnapshot,
        message_id: str,
        fingerprint: str | None = None,
        http_client: Any | None = None,
        expected_epoch: int | None = None,
        job_ref: dict[str, Any] | None = None,
    ) -> None:
        # The shared job cell the runner binds the minted AdmissionJob into:
        # the dispatch reservation REQUIRES it — a factory acall with no
        # logical job refuses BEFORE any I/O (R5).
        self._job_ref = job_ref if job_ref is not None else {}
        self._client = client
        self._store = store
        self._owner = owner
        self._message_id = message_id
        self._guard_token = object()
        # A physical reservation must NEVER ride anonymous: when no full job
        # fingerprint was supplied, a deterministic owner/message-scoped one
        # still binds the charge to this job (never NULL).
        self._fingerprint = fingerprint or f"job|{_owner_key_text(owner)}|{message_id}"
        self._expected_epoch = expected_epoch
        self._transport_patched = False
        # Physical sends this hop has actually made. The charging proxy below
        # increments it at the ONE boundary httpx crosses per POST, so a
        # failure can be classified by what happened on the wire rather than
        # by what its own message claims (see _prewire_refusal_advances).
        self._sends = 0
        # Pin the job's policy identity where the guard is BUILT: a trusted
        # publisher moving the row afterwards (any direction) refuses every
        # later charge with zero handler calls, and a missing/unreadable row
        # at build time can never be silently adopted mid-stream.
        try:
            self._pinned_policy = store.current_screening_policy(owner)
        except Exception:  # noqa: BLE001 - an unreadable store pins NOTHING
            self._pinned_policy = None
        self._proxies: list[_ChargingAsyncTransport] = []
        # (container, key, proxy, kind): kind 'attr' reads via getattr,
        # 'item' via container.get(key) — a MOUNT dict is keyed by an
        # httpx URLPattern, which getattr cannot address (R6/Q14).
        self._installed: list[tuple[Any, Any, _ChargingAsyncTransport, str]] = []
        http = http_client if http_client is not None else getattr(client, "_http", None)
        if http is not None:
            patched_any = self._patch_transport(http, "_transport")
            # Mounted transports are SEPARATE send paths (an https:// mount
            # bypasses _transport entirely): every non-None mount must be
            # guarded too, or the client is opaque and every send refuses.
            mounts = getattr(http, "_mounts", None)
            if isinstance(mounts, dict):
                for pattern, transport in list(mounts.items()):
                    if transport is not None:
                        patched_any = self._patch_mount_transport(http, pattern) or patched_any
            self._transport_patched = patched_any and self._all_proxies_current(http)

    def _patch_transport(self, http: Any, attr: str) -> bool:
        transport = getattr(http, attr, None)
        if transport is None:
            return False
        if isinstance(transport, _ChargingAsyncTransport):
            # Already proxied: never wrap twice (that would double-charge);
            # the proxy is adopted only if it is THIS job's own guard.
            if transport.owner_token is self._guard_token:
                self._proxies.append(transport)
                return True
            return False
        proxy = _ChargingAsyncTransport(transport, self._charge, owner_token=self._guard_token)
        setattr(http, attr, proxy)
        self._proxies.append(proxy)
        self._installed.append((http, attr, proxy, "attr"))
        return True

    def _patch_mount_transport(self, http: Any, pattern: Any) -> bool:
        mounts = getattr(http, "_mounts", None)
        if not isinstance(mounts, dict):
            return False
        transport = mounts.get(pattern)
        if transport is None:
            return False
        if isinstance(transport, _ChargingAsyncTransport):
            if transport.owner_token is self._guard_token:
                self._proxies.append(transport)
                return True
            return False
        proxy = _ChargingAsyncTransport(transport, self._charge, owner_token=self._guard_token)
        mounts[pattern] = proxy
        self._proxies.append(proxy)
        self._installed.append((mounts, pattern, proxy, "item"))
        return True

    def _all_proxies_current(self, http: Any) -> bool:
        if not self._proxies:
            return False
        transport = getattr(http, "_transport", None)
        if (
            isinstance(transport, _ChargingAsyncTransport)
            and transport.owner_token is self._guard_token
        ):
            pass
        mounts = getattr(http, "_mounts", None)
        if isinstance(mounts, dict):
            for transport in mounts.values():
                if transport is not None and not (
                    isinstance(transport, _ChargingAsyncTransport)
                    and transport.owner_token is self._guard_token
                ):
                    return False
        return True

    def route_ok(self, route: Any) -> bool:
        """ACTUAL selected-send boundary check (R7/Q14): the transport httpx
        SELECTED for this request must be one of THIS guard's own proxies.

        Called from the dedicated client's synchronous `_transport_for_url`
        immediately before the send, so a primary replacement, a late
        foreign mount, a reused proxy or an opaque route is refused with
        ZERO I/O — the outer stream check alone cannot see the selection.
        """

        return any(route is proxy for proxy in self._proxies)

    def route_error(self) -> BaseException:
        """The typed refusal for a selected route that is not ours."""

        return self._refuse("screening selected route is not this job's guard")

    def _guard_current(self) -> bool:
        """Whether every recorded transport is still THIS guard's proxy."""

        for container, key, proxy, kind in self._installed:
            current = getattr(container, key, None) if kind == "attr" else container.get(key)
            if current is not proxy:
                return False
        return True

    def _verify_job(self) -> None:
        """The immutable CURRENT job re-checked before EVERY physical send.

        Owner generation must still be live, the pinned policy row must be
        byte-equal to the current one (a trusted publisher advancing the
        revision/epoch between construction and dispatch refuses with ZERO
        handler calls), and — when the caller supplied one — the charged
        epoch must still be the published one.
        """

        from local_operator.providers.failover import ProviderError

        refusal = None
        try:
            live = self._store.active_owner(credential_id=self._owner.credential_id)
            if live != self._owner:
                refusal = "owner_changed"
            else:
                current = self._store.current_screening_policy(self._owner)
                if current != self._pinned_policy:
                    refusal = "policy_stale"
                elif self._expected_epoch is not None and (
                    current is None or int(current["epoch"]) != int(self._expected_epoch)
                ):
                    refusal = "policy_stale"
        except Exception:  # noqa: BLE001 - unreadable authority = refuse
            refusal = "owner_changed"
        if refusal is not None:
            hold = ProviderError(
                409,
                f"screening job refused before send ({refusal})",
                retryable=False,
                kind="request",
                request_sent=False,
                fail_closed=True,
            )
            hold.__cause__ = None
            hold.__context__ = None
            raise hold

    def _charge(self) -> None:
        job = self._job_ref.get("job")
        if job is None:
            raise self._refuse("screening job not bound; refusing to send")
        if not self._guard_current():
            # The selected transport is no longer the proxy THIS guard
            # installed (replaced/mounted/reused foreign): a send could
            # escape uncharged — refuse before I/O, every request.
            raise self._refuse("screening route changed after guard installation")
        try:
            self._store.reserve_screening_dispatch(
                self._owner, message_id=self._message_id, job=job, turn=job.turn
            )
        except StoreRefused as failure:
            refusal = self._refuse(f"screening dispatch refused ({failure.code})")
            if failure.code == "sender_exhausted":
                # A8 S-1 (PR #3778 round 1 Q-1): the verified SENDER's physical
                # share is spent. That is a fact about one sender, not about
                # route health, so ``screening`` must hold it as a typed
                # budget hold and never advance the ACCOUNT breaker -- else one
                # sender parks every other sender (the #3195 class). A typed
                # boolean survives the scrub; the code string does not.
                setattr(refusal, SENDER_BUDGET_REFUSAL_ATTR, True)
            raise refusal from None
        # Counted only AFTER the reservation holds: a refusal above means no
        # request will be sent, and must never read as "the wire was used".
        self._sends += 1

    def _refuse(self, reason: str) -> BaseException:
        from local_operator.providers.failover import ProviderError

        hold = ProviderError(
            409, reason, retryable=False, kind="request", request_sent=False, fail_closed=True
        )
        hold.__cause__ = None
        hold.__context__ = None
        return hold

    async def stream(  # pragma: no cover - thin delegation, driven by tests
        self, request: Any, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        if not self._transport_patched:
            # OPAQUE ROUTE: nothing we can charge at the send boundary.
            # Best-effort per-stream charging is forbidden fallback authority
            # (it cannot see nested sends), so the stream refuses BEFORE any
            # I/O — a bare wire object with no patchable transport must not
            # screen at all.
            from local_operator.providers.failover import ProviderError

            opaque = ProviderError(
                409,
                "screening route is not chargeable (no interceptable transport)",
                retryable=False,
                kind="request",
                request_sent=False,
                fail_closed=True,
            )
            opaque.__cause__ = None
            opaque.__context__ = None
            raise opaque
        if not self._guard_current():
            # The CURRENT selected route (primary or mount) is no longer the
            # proxy THIS guard installed for THIS job — replaced, foreign or
            # re-mounted after installation. A historical install flag is
            # not evidence: refuse BEFORE any I/O (R6/Q14).
            raise self._refuse("screening route changed after guard installation")
        pending: BaseException | None = None
        try:
            # The CALL itself sits inside the scrub: a client that raises at
            # call time must not escape with vendor prose intact.
            inner = self._client.stream(request, api_key, oauth_access)
            async for event in inner:
                yield event
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit, GeneratorExit):
            # Control flow, not a provider fault: unwind exactly as received
            # (a cancelled post-POST send must never be laundered into a
            # request_sent=False hold).
            raise
        except BaseException as failure:  # noqa: BLE001 - sanitize EVERYTHING here
            pending = _scrub_wire_failure(failure, sent=self._sends > 0)  # noqa: F841
        if pending is not None:
            # Raised OUTSIDE the except block on purpose: ``raise`` inside an
            # except suite re-attaches the raw failure as ``__context__``
            # (``from None`` only suppresses DISPLAY), which is exactly where
            # QA found the vendor canary riding along.
            raise pending


class ScreenModelRunner:
    """Drive ONE isolated screening request through the normal stream fn.

    Async is the primary public interface (:meth:`acall`); the synchronous
    facade exists for callers already outside a loop and deliberately does
    NOT nest one — inside an active loop it returns the unevidenced
    ("", None) hold signal instead of raising, and the caller should use
    ``acall``. Wall time is bounded; owned resources close in ``finally``.
    """

    def __init__(
        self,
        stream_fn: Any | None,
        selection: DefaultSelection,
        *,
        deadline_s: float = _SCREEN_WALL_DEADLINE_S,
        owned_http: Any | None = None,
        owned_stream_fn: Any | None = None,
        job_ref: dict[str, Any] | None = None,
        ensure_fn: Any | None = None,
        lazy_state: dict[str, Any] | None = None,
        reply_messages: int = 1,
    ) -> None:
        # A BATCH reply carries one ID/VERDICT/REASON triple per message, so
        # its output and text ceilings grow with the batch; a single screen
        # (``reply_messages == 1``) keeps exactly the measured ceilings above.
        extra = max(0, int(reply_messages) - 1)
        self._max_tokens = _SCREEN_MAX_TOKENS + extra * _BATCH_TOKENS_PER_EXTRA_MESSAGE
        self._text_cap = _SCREEN_TEXT_CAP + extra * _BATCH_TEXT_PER_EXTRA_MESSAGE
        self._stream_fn = stream_fn
        self._selection = selection
        self._deadline_s = deadline_s
        self._owned_http = owned_http
        self._owned_stream_fn = owned_stream_fn
        self._job_ref = job_ref if job_ref is not None else {}
        # Lazy production path (R6): the client/stream fn are built on first
        # use; the state cell is what _close_owned tears down.
        self._ensure_fn = ensure_fn
        self._lazy_state = lazy_state

    def bind_job(self, job: AdmissionJob) -> None:
        """Bind the minted AdmissionJob for the enclosing dispatch (R5).

        The guard's native reservation REQUIRES it; binding happens after
        the logical attempt and the native account turn are held, right
        before the public dispatch, so no send can ride an unbound job.
        """

        self._job_ref["job"] = job

    def __call__(
        self,
        prompt: str,
        *,
        default_model: str,
        images: "Sequence[tuple[bytes, str]] | None" = None,
    ) -> tuple[str, str | None]:
        if self._selection.default_model != default_model:
            # Built for a DIFFERENT default than the pipeline screens under:
            # identity cannot be evidenced, so hold.
            return "", None
        if _running_loop():
            # Never nest a loop or borrow a thread; the public async entry
            # (acall) is the correct call inside a running loop.
            return "", None
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                self.acall(prompt, default_model=default_model, images=images)
            )
        finally:
            loop.close()

    async def acall(
        self,
        prompt: str,
        *,
        default_model: str,
        images: "Sequence[tuple[bytes, str]] | None" = None,
    ) -> tuple[str, str | None]:
        """The PUBLIC async entry: bounded wall time, owned cleanup in finally.

        ``images`` are ``(bytes, mime)`` pairs from the screen-purpose fetch,
        already verified and bounded. They share this call's single dispatch,
        deadline, token cap and budget unit — an image screen is ONE screening,
        not a second channel.
        """

        try:
            if self._selection.default_model != default_model:
                return "", None
            return await asyncio.wait_for(
                self._drive(prompt, images=images), timeout=self._deadline_s
            )
        finally:
            # One-shot by contract: owned resources close on EVERY completion
            # — identity hold, deadline, cancel, error, success alike (QA: an
            # open client after an early hold is a leak).
            await self._close_owned()

    async def aclose(self) -> None:
        """Close whatever this runner owns (idempotent)."""

        await self._close_owned()

    async def _close_owned(self) -> None:
        if self._lazy_state is not None:
            stream_fn = self._lazy_state.pop("stream_fn", None)
            client = self._lazy_state.pop("client", None)
            if stream_fn is not None:
                try:
                    await stream_fn.close()
                except Exception:  # noqa: BLE001 — teardown, never fatal
                    pass
            if client is not None:
                try:
                    await client.aclose()
                except Exception:  # noqa: BLE001 — teardown, never fatal
                    pass
            return
        if self._owned_stream_fn is not None:
            try:
                await self._owned_stream_fn.close()
            except Exception:  # noqa: BLE001 — teardown, never fatal
                pass
            self._owned_stream_fn = None
        if self._owned_http is not None:
            try:
                await self._owned_http.aclose()
            except Exception:  # noqa: BLE001 — teardown, never fatal
                pass
            self._owned_http = None

    async def _drive(
        self, prompt: str, *, images: "Sequence[tuple[bytes, str]] | None" = None
    ) -> tuple[str, str | None]:
        from local_operator.harness.types import (
            ChatRequest,
            ImageContent,
            Message,
            TextContent,
        )

        spec = self._selection.spec
        sees_images = bool(getattr(spec, "supports_images", False)) and bool(
            getattr(spec, "supports_images_stated", True)
        )
        if images and not sees_images:
            # D5, fail closed: a screener that cannot see images must never be
            # sent them (a provider would strip or 400 them and the verdict
            # would then cover pixels nobody looked at). The connector screens
            # text-only for such a model; reaching here means the selection
            # changed under it, which is a hold, never a text-only allow.
            # "Can see" means STATED: an undescribed model's spec defaults to
            # True, which is not knowledge (PR #3071 review m2).
            raise _ScreeningStreamRefused("images_unsupported")
        image_blocks = [
            ImageContent(data=base64.b64encode(data).decode("ascii"), mime_type=mime)
            for data, mime in (images or ())
        ]
        request = ChatRequest(
            model=self._selection.spec,
            # ONE fresh user turn: no system blocks, no history, no tools,
            # no cache lineage, no callbacks — the isolation contract. Images
            # follow the prompt text inside that same turn (Message.user's
            # order), so the instructions frame them as data.
            messages=[
                (
                    Message.user(prompt, images=image_blocks)
                    if image_blocks
                    else Message(role="user", content=[TextContent(text=prompt)])
                )
            ],
            tools=[],
            tool_choice="none",
            isolated=True,
            purpose="team_bridge_screen",
            # No cache markers: every screen is ONE unique user turn whose
            # static instructions are under the 512-token cache minimum, so a
            # marker only bought the write premium (7-day ledger: 37,014
            # distinct prompt hashes over 37,457 calls, 1.4% hit).
            cache_markers="none",
            max_tokens=self._max_tokens,
            # A verdict should be a function of the bytes, not of sampling
            # noise: identical submissions were measured flipping 2 of 4
            # verdicts at the model's default temperature. Safe on every hop:
            # ``providers.clients._sampling_params`` omits the key for a model
            # whose spec rejects sampling params. top_p is deliberately left
            # to the vendor default.
            temperature=0.0,
        )
        stream_fn = self._stream_fn
        if stream_fn is None and self._ensure_fn is not None:
            # First use: build the dedicated client + stream fn NOW, where a
            # construction failure can await the cleanup instead of
            # abandoning a task (R6/Q10).
            stream_fn = await self._ensure_fn()
            self._stream_fn = stream_fn
        if stream_fn is None:
            return "", None
        parts: list[str] = []
        consumed = 0
        completed = False
        candidates: list[tuple[str, str]] = []

        def _consider_usage(usage: Any) -> None:
            # The failover stamps usage.provider/model_id from the spec that
            # ACTUALLY went on this request's wire (_stamp_serving_spec).
            # That stamp is request-local provenance; the provider BODY's
            # model string is never read for identity.
            if usage is None:
                return
            provider = getattr(usage, "provider", None)
            mid = getattr(usage, "model_id", None)
            if isinstance(mid, str) and mid:
                candidates.append((str(provider or ""), mid))

        async for event in stream_fn(request, None):
            etype = str(getattr(event, "type", "") or "")
            if etype == "model":
                model = getattr(event, "model", None)
                mid = getattr(model, "model_id", None)
                provider = getattr(model, "provider", None)
                if isinstance(mid, str) and mid:
                    candidates.append((str(provider or ""), mid))
            elif etype == "usage":
                _consider_usage(getattr(event, "usage", None))
            elif etype == "text_delta":
                text = getattr(event, "delta", None)
                if isinstance(text, str) and text:
                    consumed += len(text)
                    if consumed > self._text_cap:
                        raise _ScreeningStreamRefused("over_cap")
                    parts.append(text)
            elif etype == "reasoning_delta":
                continue  # consumed and discarded
            elif etype == "end":
                stop_reason = str(getattr(event, "stop_reason", "") or "")
                if stop_reason != "stop":
                    # length / toolUse / refusal / error / aborted (and a
                    # blank/missing stop) can NEVER admit.
                    raise _ScreeningStreamRefused(stop_reason or "missing_stop")
                if _payload_has_tool_content(getattr(event, "provider_payload", None)):
                    # Final-only function content with stop='stop' (QA's
                    # observed decoder shape) still refuses.
                    raise _ScreeningStreamRefused("tool_use")
                _consider_usage(getattr(event, "usage", None))
                completed = True
            elif etype == "tool_call_delta":
                # A tool call in a screening reply is never invoked and can
                # never ride a verdict.
                raise _ScreeningStreamRefused("tool_use")
        if not completed:
            # Generator exhaustion is NOT completion (Q13): an authoritative
            # end event with a clean stop is required.
            raise _ScreeningStreamRefused("missing_end")
        if not candidates:
            return "".join(parts), None
        distinct = {(provider, mid) for provider, mid in candidates}
        if len(distinct) != 1:
            # Conflicting request-local provenance can never be averaged.
            return "", None
        provider, mid = distinct.pop()
        # The TUPLE is the identity (R6/Q10): a foreign provider offering
        # the same approved model id is NOT this selection's identity.
        canonical = (self._selection.provider, self._selection.model_id)
        if (provider, mid) != canonical and (provider, mid) not in getattr(
            self._selection, "approved_tuples", set()
        ):
            return "", None
        return "".join(parts), mid


#: Draws per hop when the reply is empty or unparsable: the first plus ONE
#: re-draw, then fail over. Bounded by the measured incident, not a guess: of
#: 719 screening calls over 7 days (operator machine, 2026-11-09) every hold
#: that parked a message for hours followed ONE unusable draw, and a re-draw is
#: a fresh sample (no temperature 0 is sent to the Claude 5+/GPT-5 families).
#: Each draw is one physical budget unit (``reserve_http_attempt``), so the
#: worst case is ``2 x hops`` units per screening, far under the 400/h budget.
_UNUSABLE_REPLY_DRAWS_PER_HOP = 2


class ScreenChainRunner:
    """Walk the screening hops in order: one isolated attempt per hop.

    WHY: failover disables retry for ``isolated=True`` requests, so the
    operator's fallback chain never served screening (see
    :func:`resolve_screening_chain`). This runner is the chain walk, kept in
    the team-bridge boundary so failover's isolated semantics stay unchanged.

    CONTRACT (same public shape as :class:`ScreenModelRunner`: ``acall``,
    ``bind_job``, ``aclose`` and a sync ``__call__``):

    * Each hop's runner is built LAZILY through ``factory(hop)`` — production
      passes ``make_screening_runner(..., selection=hop)`` — so every hop gets
      a FRESH wire guard and dedicated client: per-send charging, the route
      check and the hop's own (provider, model) tuple check all still apply.
    * Advance ONLY on a failure a sender cannot cause (:func:`_sender_cannot_cause`:
      credential unusable, quota, a route that does not serve the pair (404),
      timeout, any 5xx without a content verdict, a pre-send transport error), or on the
      unevidenced ``("", None)`` signal (serving identity is request-local
      provenance, not something a body controls).
      EVERYTHING ELSE STOPS AND HOLDS (S-1/S-2): any other 4xx (content-filter
      400, 413, every 403), any other 5xx, every :class:`_ScreeningStreamRefused`
      (refusal, length, tool use, over-cap, missing end/stop, error, aborted,
      images_unsupported), the guard's own fail-closed refusals, and local
      defects. A sender-triggerable failure must never buy a weaker screener.
      A return carrying a model identity and a USABLE reply stops the walk: a
      model HOLD is a verdict, not a failure. An EMPTY reply, or one the
      caller's ``reply_usable`` rejects, is not an answer: it is re-drawn once
      on the same hop, then the walk advances (operator report 2026-11-09).
      The one-step-weaker-screener exposure is bounded: every hop is in the
      operator's own approved chain and accepted by the serving-identity gate.
    * Every hop failing re-raises the LAST exception, tagged
      ``tb_chain_exhausted`` when more than one hop ran, so the pipeline
      records exactly ONE breaker failure and ONE ``provider_error`` hold.
      When no hop raised (all returned ``("", None)``) the signal is returned
      as-is, which is the single-hop behaviour this replaced.
    * Cancellation and other ``BaseException`` control flow are never caught.
    """

    def __init__(
        self,
        hops: Sequence[DefaultSelection],
        factory: Callable[[DefaultSelection], Any],
    ) -> None:
        self._hops = list(hops)
        self._factory = factory
        self._built: list[Any] = []
        #: Set by :meth:`acall` to the hop that answered (B4b D4); ``""`` until then.
        self.served_provider = ""
        #: The answering hop's index, for B4b's signed audit (DESIGN §3, a-3f46).
        #: Eligibility comes from the resolver-derived preferred flag below,
        #: not this position: a later preferred Opus may release; ordinary
        #: default/cascade Opus never may (corrected Amendment 2).
        self.served_hop_index: int | None = None
        self._job: AdmissionJob | None = None
        #: The hop whose reply carried a model identity on the last call, or
        #: ``None``. The pipeline reads :attr:`answered_preferred` from it to
        #: stamp ``screener_preferred``; an ordinary cascade hop is never preferred.
        self.answered_hop: DefaultSelection | None = None
        #: Optional caller predicate: is this non-empty reply an ANSWER? The
        #: single-message pipeline sets it to "``parse_verdict`` accepts it";
        #: unset (the batch path), only an empty reply is unusable.
        self.reply_usable: Callable[[str], bool] | None = None
        #: Unusable draws on the last :meth:`acall` (diagnostics and tests).
        self.unusable_replies = 0
        #: Whether HOP 0 itself ANSWERED (unusably) on the last :meth:`acall`.
        #: The pipeline keys the answer cache by hop 0's model, and caches only
        #: hop 0's answers so a ROUTE failover never parks a message under the
        #: primary's identity. When hop 0 answered off-grammar, though, the
        #: primary is up and the advance was the reply's doing -- which a sender
        #: can provoke -- so the fallback's parseable hold is the message's
        #: answer and must be cached, or every backoff pass re-draws it until it
        #: says deliver (code review round 1, R1). Set by an unusable reply on
        #: ANY hop before the one that answered (round 2, M1): a route-failed
        #: hop 0 followed by an off-grammar hop 1 is the same reply-driven
        #: advance, and the name is kept for the pipeline's reader.
        self.primary_answered_unusably = False

    @property
    def answered_preferred(self) -> bool:
        """Whether the hop that answered is a PREFERRED screener."""

        return bool(self.answered_hop is not None and self.answered_hop.preferred)

    @property
    def hops(self) -> list[DefaultSelection]:
        return list(self._hops)

    @property
    def bound_job(self) -> "AdmissionJob | None":
        """The job bound for the coming dispatch (a batch's factory reads its
        message id lazily: which message carries the call is only known once
        the cache hits and early holds have dropped out)."""

        return self._job

    def bind_job(self, job: AdmissionJob) -> None:
        """Bind the minted job to every hop built so far and every later one."""

        self._job = job
        for runner in self._built:
            bind = getattr(runner, "bind_job", None)
            if callable(bind):
                bind(job)

    def __call__(
        self,
        prompt: str,
        *,
        default_model: str,
        images: "Sequence[tuple[bytes, str]] | None" = None,
    ) -> tuple[str, str | None]:
        # Same sync-facade rule as ScreenModelRunner: never nest a loop.
        if not self._hops or self._hops[0].default_model != default_model:
            return "", None
        if _running_loop():
            return "", None
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                self.acall(prompt, default_model=default_model, images=images)
            )
        finally:
            loop.close()

    def _build(self, hop: DefaultSelection) -> Any:
        runner = self._factory(hop)
        if runner is None:
            return None
        self._built.append(runner)
        if self._job is not None:
            bind = getattr(runner, "bind_job", None)
            if callable(bind):
                bind(self._job)
        return runner

    async def acall(
        self,
        prompt: str,
        *,
        default_model: str,
        images: "Sequence[tuple[bytes, str]] | None" = None,
    ) -> tuple[str, str | None]:
        # The pipeline screens under hop 0 (the published default); a chain
        # built for a different default cannot evidence identity.
        if not self._hops or self._hops[0].default_model != default_model:
            return "", None
        last_failure: BaseException | None = None
        attempts = 0
        unevidenced: tuple[str, str | None] = ("", None)
        #: The last ANSWERED-but-unusable reply (empty, or one the caller's
        #: ``reply_usable`` rejects), returned when no later hop does better.
        unusable: tuple[str, str | None] | None = None
        unusable_hop: tuple[int, DefaultSelection] | None = None
        self.unusable_replies = 0
        self.primary_answered_unusably = False
        for index, hop in enumerate(self._hops):
            for draw in range(_UNUSABLE_REPLY_DRAWS_PER_HOP):
                runner = self._build(hop)
                if runner is None:
                    break
                attempts += 1
                try:
                    reply, actual = await self._ask(runner, hop, prompt, images)
                except _ScreeningStreamRefused as refusal:
                    # The hop that ANSWERED owns the answer: the pipeline caches a
                    # model-answer hold under the REQUESTED model's key, so a
                    # fallback's refusal must not be remembered as the primary's —
                    # a cached fallback answer would park the message even after the
                    # primary recovered, turning a route failure into an answer.
                    # Typed attribute, never prose.
                    setattr(refusal, "serving_model", hop.model_id)
                    raise
                except (
                    Exception
                ) as failure:  # noqa: BLE001 — classified below; control flow propagates
                    # A wire failure was classified on its RAW form by the guard
                    # before scrubbing; a failure raised outside the guard (the
                    # credential cascade, a local defect) is still raw here.
                    advance = getattr(failure, _ADVANCE_ATTR, None)
                    if advance is None:
                        # No guard verdict: this hop refused ABOVE the guarded
                        # client (the failover layer's credential cascade). Only the
                        # EMITTER's pre-dispatch stamp may advance here — the kind
                        # allow-list stays on the scrubbed wire path, where a send
                        # count has already ruled, so an unscrubbed failure can
                        # never be promoted by its own `kind`. (B1, PR #3212)
                        advance = _sender_cannot_cause(failure) or (
                            _producer_stated_prewire(failure)
                            and _prewire_refusal_advances(failure, sent=False, prewire=True)
                        )
                    if not advance:
                        raise
                    last_failure = failure
                    break
                if actual is None:
                    unevidenced = (reply, actual)
                    break
                if self._usable(reply):
                    # B4b D4: the provider of the hop that ANSWERED, read by the
                    # pipeline for release eligibility. A model id alone cannot
                    # tell the direct Anthropic route from a re-seller serving the
                    # same id, and eligibility is keyed on the (provider, model) pair.
                    self._answered_by(index, hop)
                    return reply, actual
                # EMPTY OR UNPARSABLE IS NOT AN ANSWER (operator report
                # 2026-11-09, R2): an empty completion parsed as ``parse_failed``
                # and was cached as a final answer, so one blank draw parked a
                # message for days. Re-draw once on this hop, then fail over. A
                # real ``hold``/``bounce`` is usable and returned above, so this
                # can never shop for a ``deliver`` among parseable verdicts.
                self.unusable_replies += 1
                # ANY unusable reply before the serving hop, not only hop 0's
                # (code review round 2, M1): with hop 0 route-failed and hop 1
                # off-grammar, the advance to hop 2 was still the reply's doing.
                self.primary_answered_unusably = True
                unusable = (reply, actual)
                unusable_hop = (index, hop)
                logger.info(
                    "bridge: screening reply unusable code=%s hop=%d draw=%d",
                    "empty_reply" if not reply.strip() else "unparsable_reply",
                    index,
                    draw,
                )
        if unusable is not None and unusable_hop is not None:
            # Answered, but never usably: the pipeline records the NON-cached
            # ``empty_reply``/``parse_failed`` hold and the backoff retries it.
            # Preferred over a later hop's route failure, which would charge the
            # breaker for a provider that did answer.
            self._answered_by(*unusable_hop)
            return unusable
        if last_failure is None:
            return unevidenced
        if attempts > 1:
            # Typed attribute, not prose: screening_failure_class reads it.
            setattr(last_failure, "tb_chain_exhausted", True)
        # Every hop that could be built was tried and each failed on a ROUTE
        # failure (a stopping failure re-raised above): nothing could screen.
        # ``provider_hold_code`` turns this into the owner-notice hold.
        setattr(last_failure, "tb_cascade_exhausted", True)
        raise last_failure

    def _answered_by(self, index: int, hop: DefaultSelection) -> None:
        self.served_provider = hop.provider
        self.served_hop_index = index
        self.answered_hop = hop

    def _usable(self, reply: str) -> bool:
        if not isinstance(reply, str) or not reply.strip():
            return False
        check = self.reply_usable
        return True if check is None else bool(check(reply))

    async def _ask(
        self,
        runner: Any,
        hop: DefaultSelection,
        prompt: str,
        images: "Sequence[tuple[bytes, str]] | None",
    ) -> tuple[str, str | None]:
        # Each hop is asked under ITS OWN model id: the hop runner's
        # identity gate compares against its own selection. Invoked
        # through the pipeline's own runner contract, so a hop that
        # is a plain synchronous callable (an injected factory) is
        # driven exactly as the pipeline drives a bare runner.
        from local_operator.team_bridge.screening import _invoke_runner, _maybe_await

        return await _maybe_await(
            _invoke_runner(
                runner,
                prompt,
                hop.model_id,
                images=list(images) if images is not None else None,
            )
        )

    async def aclose(self) -> None:
        """Close every hop runner that was built (each close is idempotent)."""

        for runner in self._built:
            close = getattr(runner, "aclose", None)
            if callable(close):
                try:
                    result = close()
                    if inspect.isawaitable(result):
                        await result
                except Exception:  # noqa: BLE001 — teardown, never fatal
                    pass


_GUARDED_CLIENT_CLS: Any = None


def _guarded_screening_client(**kwargs: Any) -> Any:
    """Build the dedicated screening client whose TRANSPORT SELECTION is
    itself validated (R7/Q14).

    ``_transport_for_url`` is the exact synchronous call httpx makes to
    choose the transport for every send — primary or mounted, including
    redirects and retries. Validating there closes the gap where a route
    replaced between the outer stream check and the selection still got a
    POST with no physical charge. The guard is attached as ``_tb_guard``
    once it exists; a client without a guard (test seams) is unchanged.
    """

    import httpx

    global _GUARDED_CLIENT_CLS
    if _GUARDED_CLIENT_CLS is None:

        class _GuardedScreeningClient(httpx.AsyncClient):  # type: ignore[misc]
            def _transport_for_url(self, url: Any) -> Any:
                route = super()._transport_for_url(url)
                guard = getattr(self, "_tb_guard", None)
                if guard is not None and not guard.route_ok(route):
                    raise guard.route_error()
                return route

        _GUARDED_CLIENT_CLS = _GuardedScreeningClient
    return _GUARDED_CLIENT_CLS(**kwargs)


def make_screening_runner(
    *,
    config_dir: Path,
    store: Store,
    owner: OwnerSnapshot,
    message_id: str,
    auth_store: Any,
    settings: Any = None,
    fingerprint: str | None = None,
    expected_epoch: int | None = None,
    selection: "DefaultSelection | None" = None,
    reply_messages: int = 1,
) -> "ScreenModelRunner | None":
    """The production builder: canonical default + a fresh GUARDED transport.

    Builds its own dedicated httpx client — narrow read deadline, no
    redirect following, no transport retries — so every physical send is
    visible to the charging proxy parked underneath it, and owns the
    client's lifetime (the runner closes both the client and the stream fn
    in ``finally``). Ordinary ``create_stream_fn`` callers pass neither seam
    and stay byte-identical. The auth store handed in is the caller's normal
    INFERENCE auth, separate from the bridge's pinned person OAuth.
    """

    # ONE canonical capture (R8/Q3): when the caller already resolved the
    # selection (the composition captures provider/model/approved ONCE), the
    # factory MUST use that same object — resolving again here could certify
    # a config the earlier await never saw.
    if selection is None:
        selection = resolve_default_selection(config_dir)
    if selection is None:
        return None
    # LAZY construction (R6/Q10): the dedicated client and stream fn are
    # built on FIRST USE, inside the async path, so a create_stream_fn
    # failure can await the client's close and JOIN the cleanup — a sync
    # constructor has no legal way to await (the old fire-and-forget task
    # was abandoned) and a nested loop raises inside an active loop.
    job_state: dict[str, Any] = {}
    lazy: dict[str, Any] = {"client": None, "stream_fn": None}

    def _guard(client: Any) -> Any:
        guard = ScreeningWireGuard(
            client,
            store=store,
            owner=owner,
            message_id=message_id,
            fingerprint=fingerprint,
            http_client=lazy["client"],
            expected_epoch=expected_epoch,
            job_ref=job_state,
        )
        # Attach to the DEDICATED client so its transport SELECTION is
        # validated at the actual send boundary (R7/Q14).
        if lazy["client"] is not None:
            lazy["client"]._tb_guard = guard
        return guard

    async def _ensure() -> Any:
        if lazy["stream_fn"] is not None:
            return lazy["stream_fn"]
        import httpx

        from local_operator.model.configure import create_stream_fn

        dedicated = _guarded_screening_client(
            transport=httpx.AsyncHTTPTransport(retries=0),
            timeout=httpx.Timeout(_SCREEN_WALL_DEADLINE_S, connect=_SCREEN_CONNECT_TIMEOUT_S),
            follow_redirects=False,
        )
        lazy["client"] = dedicated
        try:
            stream_fn = create_stream_fn(
                auth_store,
                settings,
                session_id="team-bridge-screen",
                wrap_client=_guard,
                http_client=dedicated,
            )
        except BaseException:
            lazy["client"] = None
            await dedicated.aclose()
            raise
        lazy["stream_fn"] = stream_fn
        return stream_fn

    return ScreenModelRunner(
        None,
        selection,
        ensure_fn=_ensure,
        lazy_state=lazy,
        job_ref=job_state,
        reply_messages=reply_messages,
    )
