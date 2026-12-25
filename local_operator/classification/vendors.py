"""The three cascade legs: Radient, TypeSafe, OpenRouter.

They are three `POST`s with byte-identical bodies (`docs/design/classification-layer.md`
§3), which is the whole reason the cascade is a list and not a branch. This
module owns only the parts that genuinely differ per leg — endpoint, model id,
credential resolution — plus the one shared wire codec and the one shared error
taxonomy. Everything about *ordering*, fallback and disabling lives in
:mod:`local_operator.classification.cascade` and
:mod:`local_operator.classification.service`.

WHY THE CLIENT IS INJECTED, AND WHO OWNS IT
===========================================

A leg takes an ``httpx.AsyncClient`` rather than making one per request. A
connection plus a TLS handshake to ``api.radienthq.com`` is 50-150 ms on its
own, and this layer runs once per user message on the critical path before the
turn's first token — so paying that per message would spend the entire latency
budget on a handshake. :class:`~local_operator.classification.service.ClassificationService`
therefore owns ONE keep-alive client for the session and injects it here (and
``httpx.MockTransport`` is how the tests inject a fake one). A leg used without
an injected client still works — it opens one for the call — which keeps the
classes usable on their own in a diagnostic or a one-off script.

HOW A LEG FINDS ITS CREDENTIAL — LOGIN FIRST, LEGACY KEY BEHIND IT
=================================================================

The order is the provider stack's, and it is the same for all three legs
(:meth:`_HttpDecisionVendor._resolve_key`):

1. **The ``AuthStore`` row for the provider** — ``auth.db``, read-only. This is
   where an interactive login puts a key: ``ProviderController.login`` does
   ``upsert_credential(store_credentials_as or provider_id, {"key": <pasted>,
   "source": "login", "type": "api_key"})``, and for Radient it is the OAuth
   session ``lop login radient`` wrote. A leg that skipped this store silently
   ignored ``lop login typesafe`` — the user saw "Stored API key" and the
   classifier then fell through to the next leg, or to no vendor at all.

   **This tier is PREFERRED, deliberately.** An OAuth session is the account the
   operator is signed into and the route we bill; a pasted key is the legacy
   path, kept working rather than leading. So a machine that has BOTH uses the
   login row, and the static key is a fallback rather than the default.
2. **The provider-class store row, then the process environment** — the
   ``LOP_PROVIDER_<env key>`` row a login or ``lop credential update`` wrote,
   else an exported variable. Still needed explicitly: the store's own env tier
   reads only a provider's *single-string* ``env_keys``, so a tuple like
   TypeSafe's ``("TYPESAFE_API_KEY", "JEV_API_KEY")`` is not covered there,
   and neither is ``OPENROUTER_API_KEY_DEV``. This is the LEGACY tier the
   ladder below falls back to when the login row cannot serve. The plaintext
   ``credentials.env`` leg is GONE (PR2a) — a name neither the store nor the
   environment holds resolves to nothing.
3. **The vendor-specific alternates** — ``JEV_API_KEY`` for TypeSafe,
   ``OPENROUTER_API_KEY_DEV`` behind the production key for OpenRouter.
4. ``None`` — "this leg has no credential", which the cascade treats as "skip".

``read_only=True`` for the same reason ``providers/radient_credentials.py`` uses
it: a decorative classifier call must not block a credential, move account
stickiness or decide routing. A required OAuth refresh still persists centrally
inside the store, which is that account's own bookkeeping.

CREDENTIALS ARE MEMOIZED WITH A SHORT TTL
=========================================

``AuthStore.get_api_key`` walks a 7-step cascade over SQLite and can refresh an
OAuth grant over the network; on this path that may happen once per user
message. So a resolved credential is memoized on the LEG INSTANCE — which lives
on the service instance, never in a module-level global, because two sessions in
one process may be signed into different accounts and a global would send one
account's key in another's request.

The memo expires after :data:`CREDENTIAL_TTL_S` (5 minutes), matching the
agent-server's own auth cache (``internal/cache/auth_cache.go``,
``defaultAuthCacheTTL = 5 * time.Minute``). The TTL is what bounds staleness: a
memo with no TTL keeps using a key the operator has since rotated or logged out
of, for the whole session. And when a leg answers 401/403, the memo is dropped
and the credential re-resolved ONCE — never in a loop — so a rotated key heals
on the next message while a genuinely dead one stops costing a request per
message. If that re-resolve hands back the SAME value, the tier itself is dead
for this session and the walk advances to the next one: a stored login that
cannot serve must not strand the legacy static key sitting one tier below it
(:meth:`_HttpDecisionVendor._advance_tier`).

NO KEY EVER LEAVES THIS MODULE
==============================

Credential values are read here and handed straight to an ``Authorization``
header. They are never logged, never interpolated into an error message and
never returned in :class:`~local_operator.classification.types.DecisionResponse`.
:class:`DecisionVendorError` carries the upstream status and a truncated body —
and that body goes through the shared ``scrub_secrets`` (with THIS leg's own
credential passed as an exact value), because an upstream that echoes the
``Authorization`` header back in a refusal is the one realistic route by which a
key could otherwise reach a log line from here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import httpx
from pydantic import SecretStr

from local_operator.classification.accounting import note_post
from local_operator.classification.advisory import VERTEX_HINTS, AdvisoryVendor
from local_operator.classification.gemini import DECISION_ROUTES, GeminiDecisionVendor
from local_operator.classification.types import (
    Answer,
    DecisionRequest,
    DecisionResponse,
    DecisionSchemaError,
    DecisionVendor,
    DecisionVendorError,
    Question,
)
from local_operator.clients._http import scrub_secrets
from local_operator.clients.radient_attribution import radient_client_headers
from local_operator.clients.radient_cost import RadientCost, cost_from_payload
from local_operator.decision_models import (
    OPENROUTER_DECISIONS_MODEL,
    PINNED_DECISIONS_MODEL,
)
from local_operator.providers.openrouter_attribution import (
    openrouter_attribution_headers,
)
from local_operator.providers.registry import get_provider_definition
from local_operator.session.channel_spend import BASIS_NOT_TRACKED

if TYPE_CHECKING:
    from pathlib import Path

    from local_operator.classification.advisory import AdvisoryAuthSource

logger = logging.getLogger(__name__)

RADIENT_ENDPOINT = "https://api.radienthq.com/v1/decisions"
"""Radient's passthrough of the TypeSafe shape (§10)."""

_RADIENT_ROUTE_HEADER = "X-Radient-Decision-Route"

TYPESAFE_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
"""TypeSafe's native "System One" endpoint — the shape the other two copy."""

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
"""OpenRouter's ALPHA decisions route.

NOT ``/api/v1/chat/completions``: OpenRouter rejects this model there with a 400
that names the alpha path, so moving the leg onto the chat route "to simplify"
turns every OpenRouter call into a fall-through (§3).
"""

#: Wire ids the three legs request. The canonical/pinned/catalogue distinction
#: and the alias registry live in ``local_operator.decision_models``; these names stay
#: because they are what each vendor's request body must carry verbatim.
#: Radient's ``/v1/decisions`` route currently requires the pinned ``jev-1.16.0``
#: spelling (bare ``jev-1.16`` returns 502 until agent-server adds an alias).
RADIENT_MODEL = PINNED_DECISIONS_MODEL
TYPESAFE_MODEL = PINNED_DECISIONS_MODEL
OPENROUTER_MODEL = OPENROUTER_DECISIONS_MODEL

#: How long a resolved credential is reused before it is resolved again.
#: Matches the agent-server's auth cache TTL (``internal/cache/auth_cache.go``,
#: ``defaultAuthCacheTTL = 5 * time.Minute``) so the two halves of the system age
#: a credential out on the same schedule.
CREDENTIAL_TTL_S = 300.0

#: Connection-pool policy for a decision client: keep-alive is the whole point
#: (the cascade is at most one request per user message, so a wide pool would
#: only hold sockets the process is not using), and the idle expiry keeps a
#: long-lived session from holding a server-closed connection open.
_LIMITS = httpx.Limits(max_connections=4, max_keepalive_connections=2, keepalive_expiry=30.0)

#: Bodies above this length are truncated in an error message. An upstream
#: error body is prose for a human; 400 characters is enough to see the shape
#: of a schema complaint and short enough that a stray HTML error page cannot
#: flood a log line.
_ERROR_BODY_CHARS = 400


def questions_payload(questions: Sequence[Question]) -> dict[str, dict[str, Any]]:
    """Serialize questions into the vendor's ``{id: {type, instructions, criteria}}`` map.

    The two shapes this must get right, both measured against the live alpha
    route on 2026-09-18:

    * a ``choice``/``noul`` criterion VALUE is a **string** — the rich
      ``{what, includes, not_for}`` object form is what TypeSafe's own docs show,
      and the contract forbids it here (§3);
    * a ``score`` criterion is an **array**, in level order, because the vendor
      answers a score question with a float index into it.

    Both are asserted in the unit tests, and the live test in
    ``tests/unit/classification/test_live_openrouter.py`` exercises the string
    form against the real route.
    """
    payload: dict[str, dict[str, Any]] = {}
    for question in questions:
        payload[question.id] = {
            "type": question.kind,
            "instructions": question.instructions,
            "criteria": _criteria_payload(question),
        }
    return payload


def _criteria_payload(question: Question) -> Any:
    """The JSON value of one question's criteria: a map for choice/noul, an array for score.

    The shape is checked here rather than assumed from the annotation for the
    same reason ``Question.__post_init__`` checks it at construction: a wrong
    shape must fail as a local error in a stack trace we own, not as a vendor
    refusal whose only trace is a status code. Reaching a raise here means
    something built a ``Question`` without going through the dataclass.
    """
    criteria = question.criteria
    if question.kind == "score":
        if isinstance(criteria, dict):
            raise DecisionSchemaError(
                f"score question {question.id!r} carries a mapping; it needs an array of levels"
            )
        return list(criteria)
    if not isinstance(criteria, dict):
        raise DecisionSchemaError(
            f"{question.kind} question {question.id!r} carries an array; it needs option "
            "descriptions"
        )
    return dict(criteria)


def request_body(request: DecisionRequest, model: str | None) -> dict[str, Any]:
    """A server-selected model must be absent, not even a JSON null."""
    return {
        **({"model": model} if model is not None else {}),
        "state": request.state,
        "questions": questions_payload(request.questions),
    }


def _error_text(response: httpx.Response, secret: str) -> str:
    """The upstream's own words, truncated and SCRUBBED, for a human reading a log line.

    Scrubbed with this package's own credential passed as an exact value, on top
    of the shared shape-based scrubber: an upstream that echoes the
    ``Authorization`` header back in an error body is the one realistic way a
    key could reach a log line from here, and the fix is cheaper than the audit.
    """
    text = response.text or ""
    return scrub_secrets(text[:_ERROR_BODY_CHARS], (secret,))


def _schema_error(response: httpx.Response, secret: str) -> DecisionSchemaError | None:
    """A request-shape rejection, or ``None`` when the status is not one.

    Two rules, because the two statuses are not the same event — and the live
    route proved it (measured 2026-09-18):

    * **422 — ours, always.** §4 names a 422 as our bug, so it is a
      :class:`DecisionSchemaError` whatever its body says. The body is still read
      for a question id, because disabling one shape beats disabling nothing.
    * **400 — ours only when the body names one of OUR question fields.** The
      alpha route answers a malformed question with 400, and it answers an
      unknown model id with 400 too — and that second one is weather, i.e. the
      next leg's turn. What separates them is a field ``path`` pointing into
      ``questions.<question id>...``; a 400 without one stays a
      :class:`DecisionVendorError` and falls through, exactly as §3 says.

    See ``_schema_problem`` for the shapes the complaint arrives in.
    """
    status = response.status_code
    if status not in (400, 422):
        return None
    shape, detail = _schema_problem(response)
    if status == 400 and shape is None:
        return None
    named = f" {shape!r}" if shape else ""
    return DecisionSchemaError(
        scrub_secrets(
            f"vendor rejected our request shape{named} with {status}: {detail}", (secret,)
        ),
        shape=shape,
        status=status,
    )


def _schema_problem(response: httpx.Response) -> tuple[str | None, str]:
    """The rejected question id and the vendor's detail, from whatever shape the body took.

    Tolerant on purpose. On the live route the complaint arrives as a JSON
    *string* holding a Zod issue list:

        {"error":
          {"message": "[{\"path\": [\"questions\", \"recommend_skill\", \"criteria\"], ...}]"}}

    but the same information is a plain list on a 422 from another surface, so
    both are read rather than one being assumed. A body that cannot be parsed at
    all yields ``(None, "")``: no shape to disable, and the caller's status rule
    decides what the refusal means.
    """
    try:
        body = response.json()
    except (ValueError, json.JSONDecodeError):
        return None, ""
    if not isinstance(body, Mapping):
        return None, ""
    error = body.get("error", body)
    message = error.get("message") if isinstance(error, Mapping) else None
    problems: Any = message
    if isinstance(message, str):
        try:
            problems = json.loads(message)
        except (ValueError, json.JSONDecodeError):
            return None, message
    if isinstance(problems, Mapping):
        problems = [problems]
    if not isinstance(problems, list):
        return None, ""
    for problem in problems:
        if not isinstance(problem, Mapping):
            continue
        path = problem.get("path")
        if isinstance(path, list) and path and path[0] == "questions":
            # The whole path is carried into the message, not just the question
            # id: when this fires the operator needs to know WHICH field of the
            # question was refused (criteria? type?), and that is the one detail
            # the vendor was willing to give us.
            field_path = ".".join(str(part) for part in path)
            return (
                str(path[1]) if len(path) > 1 else None
            ), f"{field_path}: {problem.get('message', '')}"
    return None, ""


def _vendor_error(response: httpx.Response, secret: str) -> DecisionVendorError:
    """Classify a non-200 into the transport-class error the cascade falls through on."""
    status = response.status_code
    if status in (401, 403):
        kind = "auth"
    elif status == 429:
        kind = "rate-limit"
    elif status == 529:
        kind = "overloaded"
    elif status >= 500:
        kind = "server"
    else:
        kind = "http"
    return DecisionVendorError(
        f"decision vendor returned {status}: {_error_text(response, secret)}",
        kind=kind,
        status=status,
    )


def _refusal(
    response: httpx.Response, secret: str
) -> DecisionSchemaError | DecisionVendorError | None:
    """Why this response is not an answer, or ``None`` when it is a 200 we can parse.

    One place decides, so ``decide`` can ask the question twice (before and after
    a credential retry) without re-deriving the order: schema error first, then
    the transport-class refusal, then "this was fine".
    """
    schema_error = _schema_error(response, secret)
    if schema_error is not None:
        return schema_error
    if response.status_code == 200:
        return None
    return _vendor_error(response, secret)


def _answer_from_payload(question: Question, payload: Any) -> Answer:
    """One answer, shaped by what we ASKED, not by what came back.

    Taking the kind from our own question is what makes an unexpected body a
    loud failure (``DecisionVendorError``, next leg) rather than a silently
    mis-typed answer, and it is also what lets the ``noul`` answer — which
    carries neither probabilities nor confidence — come back as a plain
    probability instead of a ``None`` value.
    """
    if not isinstance(payload, Mapping):
        raise DecisionVendorError(f"answer for {question.id!r} is not an object", kind="response")
    if question.kind == "choice":
        choice = payload.get("choice")
        if not isinstance(choice, str):
            raise DecisionVendorError(
                f"choice answer for {question.id!r} carries no choice id", kind="response"
            )
        if isinstance(question.criteria, dict) and choice not in question.criteria:
            # The vendor cannot invent an option; if it names one we never
            # offered, the answer is unusable and the leg is not to be trusted
            # for this turn. Falling through is the contract's response to any
            # unusable answer, so it is the response here too.
            raise DecisionVendorError(
                f"choice answer for {question.id!r} named an option we never offered",
                kind="response",
            )
        probabilities = payload.get("probabilities")
        confidence = payload.get("confidence")
        return Answer(
            id=question.id,
            kind="choice",
            value=choice,
            probabilities=_probabilities(probabilities),
            confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
        )
    if question.kind == "noul":
        noul = payload.get("noul")
        # As on Gemini, exclude bool and require a unit probability. Check before
        # converting to float: NaN fails the range test and huge ints cannot overflow.
        if (type(noul) is not int and type(noul) is not float) or not 0 <= noul <= 1:
            raise DecisionVendorError(
                f"noul answer for {question.id!r} carries no valid probability", kind="response"
            )
        return Answer(id=question.id, kind="noul", value=float(noul))
    score = payload.get("score")
    if not isinstance(score, (int, float)):
        raise DecisionVendorError(
            f"score answer for {question.id!r} carries no value", kind="response"
        )
    # ``legend`` is the vendor's index -> level-name map; it is kept inside
    # ``probabilities`` (keyed by index, as the per-level distribution already
    # is) rather than re-shaped into a second field, so nothing here guesses
    # which level a float landed on.
    return Answer(
        id=question.id,
        kind="score",
        value=float(score),
        probabilities=_probabilities(payload.get("probabilities")),
        confidence=(
            float(payload["confidence"])
            if isinstance(payload.get("confidence"), (int, float))
            else None
        ),
    )


def _probabilities(raw: Any) -> dict[str, float]:
    """Whatever the vendor sent as a distribution, defensively."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[str(key)] = float(value)
    return out


def storage_provider_id(provider: str) -> str:
    """The provider id a pasted key is STORED under: ``store_credentials_as or id``.

    Mirrors ``ProviderController.login`` (``providers/controller.py``), which
    resolves the same expression before writing the row — deriving it rather than
    hardcoding each name means an alias added to the registry (``xai-oauth``
    stores under ``xai``) is honoured here without an edit. A provider id with no
    registry row falls back to the id itself, so this leg behaves sensibly in a
    tree where the registry entry has not landed yet.
    """
    definition = get_provider_definition(provider)
    if definition is None:
        return provider
    return definition.store_credentials_as or definition.id


async def auth_store_api_key(config_dir: "Path | None", provider: str) -> str | None:
    """The ``AuthStore`` row a login wrote for ``provider``, or ``None``.

    Read-only (see the module docstring), and every failure degrades to ``None``:
    a corrupt or half-migrated ``auth.db``, or a network failure while refreshing
    an expired grant, must land on "this tier said nothing" so the static tiers
    below still get their turn. This layer is advisory; it may not fail a turn.

    The PROCESS-level store, and NOT closed here. This is the classification
    cascade's own store probe and it is reached once per vendor leg per
    classification — three constructions per boot on this tree, each opening a
    fresh connection to the same ``auth.db``. The connection's lifetime is the
    process's (``shared_auth_store`` owns the teardown), so this function no
    longer closes what it did not open. It still degrades identically on
    failure: a dead store raises inside the call and lands on the ``None``
    below, exactly as a dead per-call store did.

    WHEN THE LOCAL STORE HAS NOTHING, ONE BORROW RUNG IS TRIED last
    (:func:`local_operator.network.credentials.borrowed_provider_key`):
    the provider login may live on the mesh head and be lent to this device.
    That rung is itself a no-op on a zero-peer device, and every failure —
    local or borrowed — still lands on ``None``. The value is never logged.
    """
    from local_operator.providers.auth_store import shared_auth_store

    # The registry alias may raise (a broken import in a caller-supplied tree);
    # the leg id is then still the right borrow key, so initialise to it rather
    # than let a registry fault turn "this tier said nothing" into a raise.
    storage = provider
    try:
        storage = storage_provider_id(provider)
        # Cold SQLite bootstrap can wait on a file lock. Offload only acquisition:
        # cancellation must leave no worker that can go on to request a key.
        store = await asyncio.to_thread(
            shared_auth_store,
            (config_dir / "auth.db") if config_dir is not None else None,
            config_dir=config_dir,
        )
        local = await store.get_api_key(storage, read_only=True, offload_static_key=True)
        if local:
            return local
    except Exception:  # noqa: BLE001 — a leg that cannot resolve is not this leg
        logger.warning("classification: %s auth store unavailable", provider, exc_info=True)
    # The borrow helper catches its own failures; the local ``except`` above and
    # this one both keep the "advisory, never fails a turn" contract even when a
    # test double (or a future implementation) raises through it.
    try:
        from local_operator.network.credentials import borrowed_provider_key

        return await borrowed_provider_key(storage, config_dir)
    except Exception:  # noqa: BLE001 — a leg that cannot resolve is not this leg
        logger.debug("classification: %s provider borrow unavailable", provider, exc_info=True)
        return None


class _HttpDecisionVendor:
    """Shared wire behaviour; subclasses supply endpoint, model and credential.

    Not part of the public surface — the three named legs below are.
    """

    #: The cascade's identifier for this leg; also what lands in ``DecisionResponse.vendor``.
    name: str = ""
    endpoint: str = ""
    default_model: str = ""
    #: The provider whose login row this leg reads from ``auth.db``. Equals
    #: :attr:`name` for all three legs; kept separate because they are different
    #: vocabularies (a cascade id versus a provider id) that happen to coincide.
    provider_id: str = ""
    #: The env-var names to try after the store row, in order.
    env_key_names: tuple[str, ...] = ()

    def __init__(
        self,
        config_dir: "Path | None",
        *,
        model: str = "",
        client: httpx.AsyncClient | None = None,
        credential_ttl_s: float = CREDENTIAL_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config_dir = config_dir
        # An empty override means "the vendor's own id" — §8's ``model`` key
        # defaults to "", and an empty string is not a model id to send.
        self._model_pinned = bool(model)
        self.model_id = model or self.default_model
        self._client = client
        self._credential_ttl_s = credential_ttl_s
        # ``time.monotonic`` and not the wall clock: a TTL is about elapsed time,
        # and a clock that steps (NTP, a laptop resuming) must not expire a
        # credential early or keep a dead one alive. Injectable so the TTL is
        # testable without sleeping for five minutes.
        self._clock = clock
        self._key: SecretStr | None = None
        self._key_expires_at = 0.0
        #: When the last resolve SETTLED — a value or, deliberately, a nothing.
        #: ``None`` until the first resolve. This is what "the memo lapsed" is
        #: measured against (:meth:`credential`), and it is why it is a timestamp of
        #: its own rather than a check on ``_key``: a walk that ends with no
        #: credential at all is exactly the case a re-login has to be able to undo,
        #: and a ``_key is not None`` test cannot see it (agent review round 2).
        self._memo_settled_at: float | None = None
        #: The tier index the NEXT resolve starts at, and the tier the current
        #: memo came from. Both are per SERVICE, like the memo: they exist so the
        #: 401/403 ladder in :meth:`decide` can move past a dead tier instead of
        #: re-reading it forever. ``_key_tier`` is ``None`` while nothing is
        #: memoized — see :meth:`_advance_tier` for the blame rule.
        self._tier = 0
        self._key_tier: int | None = None

    @property
    def credential_tiers(self) -> tuple[str, ...]:
        """The credential tiers in PREFERENCE ORDER: the login row, then static keys.

        ``"authstore"`` is the provider stack's own row — for Radient that is the
        OAuth session an interactive login wrote, which is the preferred way to
        bill this call; every name after it is a static key the operator pasted
        or exported, which is the LEGACY tier. The order is the contract (see the
        module docstring), and the members are the provider env-key names,
        so a tier can be named in a log line without a value ever being printed.
        """
        return ("authstore", *self.env_key_names)

    async def _resolve_key(self, config_dir: "Path | None") -> tuple[SecretStr | None, int | None]:
        """The first tier at or after :attr:`_tier` that yields a value.

        One implementation for all three legs because the order is the provider
        stack's, not a per-vendor detail; the legs differ only in the ids and key
        names they declare. See the module docstring for why each tier is needed.

        Returns ``(value, tier index)`` rather than the value alone: the index is
        what lets an auth refusal move PAST the tier that refused us
        (:meth:`_advance_tier`) instead of re-reading it for the rest of the
        session. ``(None, None)`` is "no tier has anything", which the cascade
        reads as "skip this leg".

        The starting tier is READ from :attr:`_tier` rather than taken as an
        argument, deliberately: subclasses in this repo's own tests wrap this
        method to count resolves (``_Counting._resolve_key(self, config_dir)``), and
        a new REQUIRED keyword would break every one of them — a private seam that
        quietly raises through a test double is worse than one that reads its own
        state.

        The static-key tiers are resolved STORE-FIRST: for each name in
        ``env_key_names`` the provider-class store row (``LOP_PROVIDER_<name>``)
        is read before falling through to the process environment, so a store
        row the operator saved outranks an ambient export. That keeps the tier
        vocabulary unchanged — an index still names one credential. The legacy
        ``credentials.env`` rung is GONE (PR2a): a name neither the store nor
        the environment holds resolves to nothing.
        """
        from local_operator.providers.registry import provider_secret_value

        for index, tier in enumerate(self.credential_tiers[self._tier :], start=self._tier):
            if tier == "authstore":
                stored = await auth_store_api_key(config_dir, self.provider_id)
                if stored:
                    return SecretStr(stored), index
                continue

            # Secret/broker access is synchronous and may stall; the turn
            # and the decision deadline must remain cancellable.
            stored_key = await asyncio.to_thread(provider_secret_value, tier, base=config_dir)
            if stored_key:
                return SecretStr(stored_key), index
            # An exported variable is a real instruction and is not what PR2a
            # removes. The tier NAME is itself the env-key name a leg declares,
            # so the environment rung is that name exported.
            exported = os.environ.get(tier)
            if exported:
                return SecretStr(exported), index
        return None, None

    async def credential(self, config_dir: "Path | None") -> SecretStr | None:
        """The bearer for this leg, memoized for :data:`CREDENTIAL_TTL_S`.

        Memoized on the instance — i.e. per vendor, per service, per session.
        NOT in a module-level global: two sessions in one process may be signed
        into different accounts, and a global cache would put one account's key
        into another's request. The TTL is what stops a memo from outliving a
        rotated or logged-out credential; see the module docstring.
        """
        if self._key is not None and self._clock() < self._key_expires_at:
            return self._key
        now = self._clock()
        lapsed = (
            self._memo_settled_at is not None
            and now >= self._memo_settled_at + self._credential_ttl_s
        )
        if self._tier and lapsed:
            # A LAPSED MEMO IS THE WALK'S ONLY RESET, and it is what makes the
            # fallback reversible: the tier index only advances on a refusal, so
            # without this a session that fell back once would never consult the
            # preferred login row again — `lop login` could not revive a running
            # session, and a bare 403 (quota or entitlement rather than a dead
            # credential) would downgrade the rest of it (agent review rounds 1-2).
            #
            # "LAPSED", not "expired", and measured on its own timestamp: the walk
            # can end with NO credential at all (every tier refused, or the fallback
            # tier empty), and a reset keyed on the memo still holding a value would
            # never fire for that session. The retry costs the preferred tier's
            # refusals again — up to two refused POSTs per TTL period, not zero — and
            # it cannot fire on the INVALIDATION path, which resolves again within
            # the same call and so has not lapsed.
            logger.info(
                "classification: %s credential memo lapsed; re-starting at the "
                "preferred tier (%s)",
                self.name,
                self.credential_tiers[0],
            )
            self._tier = 0
        self._key, self._key_tier = await self._resolve_key(config_dir)
        self._memo_settled_at = now
        self._key_expires_at = now + self._credential_ttl_s
        return self._key

    def invalidate_credential(self) -> None:
        """Drop the memo so the next :meth:`credential` re-reads the store.

        Called on a 401/403 (see :meth:`decide`) and nowhere else, and only once
        per call: a leg that re-resolves in a loop turns a revoked key into a
        request storm against the credential store. The tier INDEX is not reset
        here — it belongs to the session's walk, and only
        :meth:`_advance_tier` moves it.
        """
        self._key = None
        self._key_expires_at = 0.0
        self._key_tier = None

    def _advance_tier(self) -> bool:
        """Move past the tier that just refused us; ``False`` when none is left.

        The other half of "the login row is preferred": a preferred tier that
        cannot serve must FALL BACK rather than shadow the legacy key behind it.
        Before this, the once-only retry re-resolved from the top, so a stored
        OAuth row that could not refresh was handed back for the whole session
        and the static key was unreachable in practice.

        The walk is MONOTONE within a credential MEMO's lifetime: the index only
        moves forward, so a session cannot oscillate between a dead login row and
        the key behind it, and the number of auth refusals it will pay for is
        bounded by the number of tiers. It is not monotone for the whole session —
        :meth:`credential` re-starts at the preferred tier when the memo expires, so
        a re-login does revive a running session instead of waiting for a restart.

        ``403`` advances the walk exactly as ``401`` does: the two are
        indistinguishable from here without parsing entitlement semantics out of the
        vendor's body, and the fallback is a downgrade a session recovers from at the
        next memo expiry rather than a one-way door.

        Falls back to the CURRENT index when there is no memo to blame (a refusal can
        only follow a resolved credential, so that arm is unreachable in practice and
        answered rather than asserted).
        """
        blame = self._tier if self._key_tier is None else self._key_tier
        if blame + 1 >= len(self.credential_tiers):
            return False
        self._tier = blame + 1
        self.invalidate_credential()
        return True

    def request_model(self, request: DecisionRequest) -> str | None:
        """The wire and the ledger must agree about which model was requested."""
        if (
            isinstance(self, RadientVendor)
            and request.radient_suggestions
            and not self._model_pinned
        ):
            return None
        return self.model_id

    async def decide(
        self,
        request: DecisionRequest,
        *,
        timeout_s: float,
        check_radient: Callable[[], Awaitable[None]] | None = None,
    ) -> DecisionResponse:
        # A native leg can suspend for credentials too, including between
        # POSTs after a refusal. Guard each send, not just entry to the leg.
        async def resolve_key() -> SecretStr | None:
            key = await self.credential(self._config_dir)
            if check_radient is not None:
                await check_radient()
            return key

        key = await resolve_key()
        if key is None or not key.get_secret_value():
            # Preserve the direct vendor's auth error, but distinguish a local
            # miss from a real 401 so a cascade of empty legs isn't an outage.
            raise DecisionVendorError(
                f"{self.name} has no credential", kind="auth", status=401, attempts=0
            )
        model = self.request_model(request)
        body = request_body(request, model)

        async def send(credential: SecretStr) -> httpx.Response:
            # Rebuild only the credential on a retry; never mutate the shared
            # client's headers or carry routing intent into another decision.
            headers = self._headers(credential.get_secret_value())
            if model is None:
                headers[_RADIENT_ROUTE_HEADER] = "resource-suggestions-v1"
            return await self._send_with(self._client, body, headers, timeout_s)

        started = time.monotonic()
        response = await send(key)
        refusal = _refusal(response, key.get_secret_value())
        if isinstance(refusal, DecisionSchemaError):
            # Ours, not the vendor's: never quietly retried, never another leg's
            # problem (§4). The cascade turns this into a disabled question shape.
            raise refusal
        if isinstance(refusal, DecisionVendorError) and refusal.status in (401, 403):
            # Two steps, and both are needed:
            #
            # 1. re-resolve ONCE in place. A rotated or centrally refreshed value
            #    heals here — that is the case ``test_a_login_stored_key_is_
            #    memoized_and_re_resolved_once_on_a_401`` pins, where the store row
            #    changes between the two attempts.
            # 2. if that re-resolve hands back the SAME value, the tier itself
            #    cannot serve this session, so the walk moves to the tier behind
            #    it (``_advance_tier``) and tries once more. Without this arm, the
            #    preferred login row shadowed the legacy static key forever: the
            #    re-resolve returned the same dead OAuth row, the leg failed, and
            #    the cascade skipped a key that would have worked.
            #
            # Written out rather than looped so the bound is visible: at most three
            # requests and one extra store read per call, all of them one-time —
            # the tier index only ever advances, so the next message starts where
            # this one ended.
            logger.info(
                "classification: %s rejected the memoized credential; re-resolving once",
                self.name,
            )
            self.invalidate_credential()
            refreshed = await resolve_key()
            if refreshed is None or not refreshed.get_secret_value():
                raise refusal
            response = await send(refreshed)
            refusal = _refusal(response, refreshed.get_secret_value())
            if (
                isinstance(refusal, DecisionVendorError)
                and refusal.status in (401, 403)
                and self._advance_tier()
            ):
                # Two refusals — one of them against a value re-read from the
                # store — is the signal that the TIER is dead for this session
                # rather than the value being stale, so the walk moves to the
                # legacy tier behind it and answers THIS message from there.
                # That is the half that was missing: the re-resolve handed back
                # the same dead login row for the rest of the session, so an
                # exported static key was unreachable in practice.
                logger.info(
                    "classification: %s credential tier did not serve; "
                    "falling back to the next tier (%s)",
                    self.name,
                    self.credential_tiers[self._tier],
                )
                fallback = await resolve_key()
                if fallback is None or not fallback.get_secret_value():
                    raise refusal
                response = await send(fallback)
                refusal = _refusal(response, fallback.get_secret_value())
        if refusal is not None:
            raise refusal

        latency_s = time.monotonic() - started
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise DecisionVendorError(
                f"{self.name} returned a body that is not JSON", kind="response"
            ) from exc
        return _parse_response(self.name, self.model_id, payload, request, latency_s)

    def _headers(self, secret: str) -> dict[str, str]:
        """The two headers every leg sends. The credential never leaves this dict."""
        return {"Authorization": f"Bearer {secret}", "Content-Type": "application/json"}

    async def _send_with(
        self,
        client: httpx.AsyncClient | None,
        body: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> httpx.Response:
        """Send on the injected client, or on a client made for this one call.

        The fallback exists so a leg is usable without a service around it; the
        service always injects, because a per-message TLS handshake would spend
        the whole latency budget before the vendor was even asked.
        """
        if client is not None:
            return await self._send(client, body, headers, timeout_s)
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), limits=_LIMITS) as own:
            return await self._send(own, body, headers, timeout_s)

    async def _send(
        self,
        client: httpx.AsyncClient,
        body: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> httpx.Response:
        """One POST, with every transport failure mapped into the fall-through class.

        ``httpx.HTTPError`` covers connect/read/write timeouts and every request
        error, so the caller's timeout and a refused connection arrive here in
        the same shape — which is correct: from the cascade's point of view both
        mean "ask the next leg".
        """
        # The ONE place a decision request leaves the process, so it is the one place
        # that counts it for the channel ledger (``classification.accounting``): a
        # 401/403 re-send inside a single ``decide`` is a second billable request that
        # no return value would otherwise report.
        radient = isinstance(self, RadientVendor)
        note_post(radient_headers=headers if radient else None)
        try:
            # An injected client may follow redirects. Neither the opt-in nor
            # correlation headers belong at a redirect target, even when pinned.
            return await client.post(
                self.endpoint,
                json=body,
                headers=headers,
                timeout=timeout_s,
                follow_redirects=False if radient else httpx.USE_CLIENT_DEFAULT,
            )
        except httpx.HTTPError as exc:
            raise DecisionVendorError(
                f"{self.name} transport failure: {type(exc).__name__}",
                kind="transport",
                # A failure BEFORE the request reached the vendor (no connection, no
                # pool slot) cannot have been billed. Every other transport failure —
                # a read timeout, a reset mid-response — leaves the outcome unknown,
                # and the ledger must say so instead of presuming the call free.
                outcome_lost=not isinstance(
                    exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
                ),
            ) from exc


def _parse_response(
    vendor: str,
    model: str,
    payload: Any,
    request: DecisionRequest,
    latency_s: float,
) -> DecisionResponse:
    """Turn a 200 body into a :class:`DecisionResponse`, or refuse it.

    Refusing is the point: a 200 whose ``answers`` block is missing or is not an
    object is not "no recommendations", it is a vendor that did not answer the
    question we asked, and the cascade should try the next leg.
    """
    if not isinstance(payload, Mapping):
        raise DecisionVendorError(f"{vendor} returned a non-object body", kind="response")
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, Mapping):
        raise DecisionVendorError(f"{vendor} returned no answers block", kind="response")
    answers: dict[str, Answer] = {}
    for question in request.questions:
        candidate = raw_answers.get(question.id)
        if candidate is None:
            # A question the vendor skipped is not a failure of the whole leg:
            # the caller renders what came back, and an unanswered kind simply
            # contributes no recommendations.
            continue
        answers[question.id] = _answer_from_payload(question, candidate)
    usage = payload.get("usage")
    usage_map: Mapping[str, Any] = usage if isinstance(usage, Mapping) else {}
    raw_cost = usage_map.get("cost")
    usage_cost = _reported_cost(raw_cost)
    # Parse the top-level object ONCE: its amount/basis feed the ledger row and
    # its ``model`` is the id agent-server says the amount was priced from.
    # That priced-from id, not the vendor's echo below, is the row's billing
    # identity (``accounting.answered_record``); parsing it twice would let a
    # future edit read two different objects for the two facts.
    server_cost = cost_from_payload(payload)
    usage_id = price_version = ""
    if vendor == "radient" and server_cost is not None:
        # The shared adapter tolerates non-string fields by stringifying them.
        # Never turn a number/bool/object into a receipt id. Match the Saver
        # receipt grammar and allow the registry@date version spelling too.
        raw = payload["cost"]
        if isinstance(raw.get("usage_record_id"), str) and re.fullmatch(
            r"[A-Za-z0-9_.:-]{1,128}", server_cost.usage_record_id
        ):
            usage_id = server_cost.usage_record_id
        if isinstance(raw.get("price_version"), str) and re.fullmatch(
            r"[A-Za-z0-9_.:@-]{1,64}", server_cost.price_version
        ):
            price_version = server_cost.price_version
    cost_usd: float | None
    if usage_cost is not None:
        # The leg stated its own charge inline (OpenRouter and TypeSafe both do).
        # It wins, and it carries no basis: a `usage.cost` is the request's own
        # receipt, and the basis field is the top-level object's vocabulary.
        cost_usd, cost_basis = usage_cost, None
    else:
        # Radient's decision route sends NO `usage.cost` at all. Its charge is a
        # top-level, versioned `cost` object stating the exact per-call amount
        # — measured on the wire 2026-10-16 — which this parser used to drop on
        # the floor, so a priced inference row sat beside a `$—` classification
        # row tagged "price not stated" for every Radient decision call.
        cost_usd, cost_basis = _server_cost_usd(server_cost)
    return DecisionResponse(
        vendor=vendor,
        model=str(payload.get("model") or model),
        answers=answers,
        input_tokens=_count(usage_map.get("input_tokens")),
        output_tokens=_count(usage_map.get("output_tokens")),
        cost_usd=cost_usd,
        cost_basis=cost_basis,
        cost_model=(server_cost.model or None) if server_cost is not None else None,
        usage_record_id=usage_id,
        price_version=price_version,
        latency_s=latency_s,
    )


def _server_cost_usd(parsed: RadientCost | None) -> tuple[float | None, str | None]:
    """A parsed top-level ``cost`` object's charge as ``(usd, basis)``, or ``(None, None)``.

    WHY A VENDOR-REPORTED AMOUNT WINS OVER ANY DERIVED PRICE
    -------------------------------------------------------
    The ``cost`` object is the server's own statement of what this call was
    charged (``basis: "billed"``) or would be charged (``basis: "quote"``). A
    listing — a ``/v1/models`` row, a models.dev entry, a published rate table —
    is an estimate OF that figure, made by someone who did not place the call.
    So the server's figure is preferred and no derivation path exists here: the
    "compute it from the configured price row" fallback the contract names has
    no row to read for a decision model (Radient's own listing carries no
    ``jev-1.13`` row, ``/v1/prices`` has no inference table, OpenRouter's public
    listing has no ``typesafe/jev-1.13`` price and models.dev does not cover the
    id — all checked 2026-10-16).

    WHY UNKNOWN IS NOT ZERO
    -----------------------
    A body with neither source returns ``(None, None)``, never ``(0.0, ...)``.
    Free and unknown are different facts, and a fabricated ``0`` would put a
    confident "this call cost nothing" on the operator's cost line beside a
    genuine figure — the exact unreadable claim this accounting removes.

    THE UNIT RULE (do not "simplify" a multiply in here)
    ----------------------------------------------------
    ``amount_usd`` is an ABSOLUTE dollar amount for THIS call, not a rate.
    Micro-USD is therefore ``amount_usd * 1e6`` and the USD figure is that
    divided by ``1_000_000`` — a single constant factor, nothing per-token. The
    per-1k vs per-1M trap belongs to TOKEN-RATE rows (``RadientModelPricing``,
    models.dev ``$/MTok``), which multiply a token count by a published rate;
    this path has no token count in the arithmetic and must not be converted as
    though it did.

    ``cost_from_payload`` is the repo's ONE adapter for this object's field
    names (v / amount_usd / basis / units / unit_price_usd / price_version), so
    it is reused rather than re-parsed here; ``quote`` already maps to
    ``estimated`` inside it, which is what keeps a quote from being presented as
    a charge.

    THREE GUARDS THE ADAPTER'S RAW FIELDS STILL NEED
    -----------------------------------------------
    * The amount is RANGE-CHECKED before it is divided, against the same bound
      :func:`~local_operator.classification.accounting.answered_record` applies
      to the ledger row. A wire ``amount_usd`` of 401 nines parses to a
      408-digit integer micro-USD, and ``int / 1_000_000`` on it raises
      ``OverflowError: integer division result too large for a float`` — an
      escape out of :func:`_parse_response` that the ``usage.cost`` arm never
      had. An amount outside SQLite's signed INTEGER range is not a usable
      receipt either, so it reads as unknown here: never a crash, never a
      fabricated figure (same bound, same reason as the ledger's).
    * The amount then goes through :func:`_reported_cost`, the same guard the
      ``usage.cost`` arm applies: a negative or non-finite ``amount_usd`` is a
      malformed receipt, not a credit and not a figure, so it reads as unknown
      (``None``) instead of putting ``$-2.500000`` on the operator's cost line.
    * An ABSENT wire ``basis`` maps to the adapter's ``not_tracked``, which is
      OUR spelling for "nothing was stated" — the wire vocabulary is
      ``quote``/``billed``/``estimated`` (plus the subscription spelling), so
      the server never sends it. Returning that sentinel would be truthy and
      ``answered_record``'s ``cost_basis or BASIS_BILLED`` default would keep
      it, dropping a genuinely billed amount into ``not_tracked_micro``. It is
      mapped to ``None`` here so the caller's honest default applies.
    """
    if parsed is None or parsed.amount_micro is None:
        return None, None
    if not 0 <= parsed.amount_micro <= (1 << 63) - 1:
        # Outside the storable range, so not a usable receipt — and the only
        # guard that can run before the division below, which would otherwise
        # raise on a huge integer rather than read as unknown.
        return None, None
    # micro-USD -> USD: the adapter's integer micros divided by 1e6 (the mirror
    # of ``micro_from_amount``'s multiply), NOT a per-token conversion.
    usd = _reported_cost(parsed.amount_micro / 1_000_000)
    if usd is None:
        # Unusable amount: the basis describes nothing, so it goes with it.
        return None, None
    basis = None if parsed.basis == BASIS_NOT_TRACKED else parsed.basis
    return usd, basis


def _reported_cost(value: Any) -> float | None:
    """A decision charge, not a general credit/refund entry: malformed means unknown.

    Booleans are numbers in Python but not monetary receipts. Non-finite/negative
    values cannot describe this route's per-request charge; an enormous integer can
    also overflow coercion. None of these may turn a valid answer into an error or
    claim a fabricated charge. The channel emitter separately checks storage range.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        amount = float(value)
    except (OverflowError, ValueError):
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


def _count(value: Any) -> int | None:
    """A reported token count, or ``None`` when the vendor did not send one.

    ``None`` rather than ``0`` because the two are different facts and only one
    of them is true of an absent key: ``usage`` is optional on this wire (the
    route answers 200 with no ``usage`` block), and ``0`` is a real figure the
    Radient route is documented to send for output tokens. Collapsing them would
    put a fabricated ``0`` on the operator's cost line beside a genuine cost —
    the reader cannot tell "the vendor said zero" from "nobody said anything".

    A non-numeric value is also ``None``: a vendor sending ``"n/a"`` has told us
    nothing countable, which is not the same as telling us zero.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


class RadientVendor(_HttpDecisionVendor):
    """Leg one: Radient's own route, billed to the signed-in Radient account.

    The pattern the other two copy: the OAuth session (or a pasted key) lives in
    the store, and ``RADIENT_API_KEY`` is only the static tier behind it.
    """

    name = "radient"
    endpoint = RADIENT_ENDPOINT
    default_model = RADIENT_MODEL
    provider_id = "radient"
    env_key_names = ("RADIENT_API_KEY",)

    def _headers(self, secret: str) -> dict[str, str]:
        # Only the Radient leg carries harness attribution; TypeSafe native and
        # OpenRouter alpha must never see X-Radient-* or our User-Agent.
        return {**super()._headers(secret), **radient_client_headers()}


class TypeSafeVendor(_HttpDecisionVendor):
    """Leg two: TypeSafe's native endpoint, the leg that needs no proxy."""

    name = "typesafe"
    endpoint = TYPESAFE_ENDPOINT
    default_model = TYPESAFE_MODEL
    provider_id = "typesafe"
    # ``JEV_API_KEY`` is the vendor's older name for the same credential (§3); it
    # stays behind the current key so a machine carrying both uses the one the
    # registry advertises.
    env_key_names = ("TYPESAFE_API_KEY", "JEV_API_KEY")


def _openrouter_custom_base_active() -> bool:
    """Whether OpenRouter is redirected away from the canonical public API host.

    ``OpenRouterVendor`` targets OpenRouter's alpha decisions route on
    ``https://openrouter.ai/api/alpha/decisions``, which custom gateways and
    sandboxed loopback shims do not expose. When ``OPENROUTER_API_BASE`` (or
    ``OPENROUTER_BASE_URL``) redirects OpenRouter away from
    :data:`~local_operator.env.DEFAULT_OPENROUTER_API_BASE`, this leg MUST fail
    closed rather than sending ``OPENROUTER_API_KEY`` and prompt text directly
    to ``openrouter.ai``.
    """
    from local_operator.env import (
        DEFAULT_OPENROUTER_API_BASE,
        resolve_openrouter_api_base,
    )

    return resolve_openrouter_api_base() != DEFAULT_OPENROUTER_API_BASE


class OpenRouterVendor(_HttpDecisionVendor):
    """Leg three: OpenRouter's alpha decisions route, the leg that is always available."""

    name = "openrouter"
    endpoint = OPENROUTER_ENDPOINT
    default_model = OPENROUTER_MODEL
    provider_id = "openrouter"
    # ``OPENROUTER_API_KEY_DEV`` is the documented second tier (§3) — a developer
    # key, deliberately behind the production one so a machine that has both
    # never spends the dev quota for real work.
    env_key_names = ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_DEV")

    def _headers(self, secret: str) -> dict[str, str]:
        # Endpoint is pinned to openrouter.ai (custom base fails closed), so
        # alpha decision tokens must also credit Local Operator's app page.
        return {**super()._headers(secret), **openrouter_attribution_headers()}

    async def _resolve_key(self, config_dir: "Path | None") -> tuple[SecretStr | None, int | None]:
        # Fail closed when OpenRouter is redirected to a custom gateway/shim:
        # this leg's endpoint is pinned to openrouter.ai's alpha decisions route,
        # so resolving a key would leak OPENROUTER_API_KEY + prompt text outside
        # the configured base URL.
        if _openrouter_custom_base_active():
            return None, None
        return await super()._resolve_key(config_dir)

    async def credential(self, config_dir: "Path | None") -> SecretStr | None:
        # Check before consulting any memoized key so an override installed
        # after an earlier resolve still fails closed with zero egress.
        if _openrouter_custom_base_active():
            return None
        return await super().credential(config_dir)


#: The leg classes by name, so the cascade can build a pinned leg without a
#: branch of its own and a typo in the pin is visible in one place.
VENDOR_CLASSES: dict[str, type[_HttpDecisionVendor]] = {
    RadientVendor.name: RadientVendor,
    TypeSafeVendor.name: TypeSafeVendor,
    OpenRouterVendor.name: OpenRouterVendor,
}


def has_local_fallback(legs: Sequence[DecisionVendor], config_dir: Path | None) -> bool:
    """Can a later native leg use a known key? Never refresh or borrow to budget a call.

    A normal ``credential`` lookup can contact a mesh peer or refresh OAuth. This
    lookahead must not: consult only the existing memo, usable API-key rows and
    static key names, leaving the actual credential resolution to the winning leg.
    Run off-loop like other synchronous store checks.
    """
    from local_operator.providers.auth_store import default_db_path, shared_auth_store
    from local_operator.providers.registry import stored_provider_env_keys

    db = config_dir / "auth.db" if config_dir is not None else default_db_path()
    names: set[str] = set()
    for leg in legs:
        if not isinstance(leg, _HttpDecisionVendor):
            continue
        # Fail closed alongside OpenRouterVendor._resolve_key / credential so
        # the cascade does not treat a redirected OpenRouter leg as a local
        # fallback or reserve Google deadline budget for it.
        if isinstance(leg, OpenRouterVendor) and _openrouter_custom_base_active():
            continue
        now = leg._clock()
        if leg._key and now < leg._key_expires_at:
            return True
        # Don't reserve for a tier the 401/403 walk has already left behind.
        settled = leg._memo_settled_at
        tier = leg._tier if settled is not None and now < settled + leg._credential_ttl_s else 0
        names.update(leg.credential_tiers[max(1, tier) :])
        # Creating a missing auth.db would itself trip the Radient login fence.
        if tier == 0 and db.is_file():
            try:
                store = shared_auth_store(db, config_dir=config_dir)
                provider = storage_provider_id(leg.provider_id)
                if store.override_keys(provider) or any(
                    row.data.get("key")
                    for row in store._usable_key_rows(provider, "api_key", source=None)
                ):
                    return True
            except Exception:  # A broken auth store doesn't rule out static keys.
                logger.debug("classification: %s local key probe failed", leg.name)
    return any(os.environ.get(name) for name in names) or bool(
        names and names.intersection(stored_provider_env_keys(config_dir))
    )


def build_vendor(
    name: str,
    config_dir: "Path | None",
    *,
    model: str = "",
    client: httpx.AsyncClient | None = None,
    auth_store: AdvisoryAuthSource | None = None,
    session_id: str | None = None,
) -> DecisionVendor:
    """Construct a native leg or a private, auto-only structured hint leg."""
    if name in DECISION_ROUTES:
        return GeminiDecisionVendor(
            name, config_dir, client=client, auth_store=auth_store, session_id=session_id
        )
    if name == VERTEX_HINTS:
        return AdvisoryVendor(
            config_dir, client=client, auth_store=auth_store, session_id=session_id
        )
    return VENDOR_CLASSES[name](config_dir, model=model, client=client)
