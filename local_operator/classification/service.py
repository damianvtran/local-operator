"""``ClassificationService``: one classification per user message, never a failure.

THE CONTRACT THIS CLASS IMPLEMENTS (§4)
=======================================

* :meth:`ClassificationService.recommend_resources` returns an empty
  :class:`~local_operator.classification.recommend.Recommendation` with
  ``skipped`` set for EVERY failure mode. It never raises. A layer whose whole
  purpose is to add an advisory line to a prompt may not be able to break a
  turn, and "it raised and the turn died" is not a failure mode a caller can
  defend against from outside.
* No vendor call happens when the setting is off, the roster is empty, no leg is
  usable, or the circuit breaker is open.
* Results are cached by ``sha256(user_message + candidates_digest)`` in a bounded
  per-session LRU (64 entries). A hit costs nothing, including no tokens, and
  reports ``latency_s`` ≈ 0.
* Three consecutive failures open the breaker for the rest of the session.
* A 422 — or, as measured, a 400 whose body names one of our question fields —
  is NOT a transport failure: it disables that question shape for the session
  and is logged at ERROR, because it is a bug in this layer rather than weather.
* Concurrent callers share one in-flight call per cache key.

The instance ALSO serves the MONITOR GATE (``docs/design/monitor-tool.md``
§8.2): :meth:`ClassificationService.decide` answers one typed question about
one bounded state — the changed-monitor fork's materiality question — under
the SAME guards (enabled, leg resolution, the breaker, ``timeoutMs``, the
fail-open posture) with its own small LRU. The monitor contract owns the
fork's semantics; placing the method here is what makes the guards literally
the same instance state instead of a copy that can drift.

THE LATENCY BUDGET (the constraint that shapes this class)
=========================================================

This layer runs ONCE PER USER MESSAGE, on the critical path, before the turn's
first token — and **the caller owns how long the turn may wait for it**: §7's
wiring gives it ``values.classification.waitMs`` (default 50 ms) and delivers a
late answer on a later turn rather than blocking. So this class makes no claim
about the turn's added wall clock. What it does promise is its own overhead and
its own deadline:

* **OUR OWN OVERHEAD, measured: 0.011-0.2 ms per message** — the work that
  happens whether or not a vendor answers: settings reads, the cache key, the
  roster memo, the state build, the question build, the credential memo hit and
  the serialization. ``tests/unit/classification/test_latency_budget.py`` pins it
  with a deliberately loose 10 ms assertion so a loaded shared host cannot flake
  it; the measured figure is in the report on the MR.
* ``values.classification.timeoutMs`` (default 1500) is the **ceiling on the call
  itself** — the deadline this service enforces around the vendor request — not a
  promise that a turn waits that long. A caller that stops waiting earlier simply
  gets the empty outcome on its side, and a call that does land is cached for the
  next message either way.

That is why §7's wiring runs this inside an ``asyncio.gather`` beside the
existing skill/guide selection: the added wall time is then the DIFFERENCE
between the two, not their sum. Three things in this class exist only to keep
the per-message cost down, and they are the three to preserve if this is ever
refactored:

* the credential memo (per leg, on this instance, TTL 5 minutes) — because
  ``AuthStore.get_api_key`` walks a 7-step SQLite cascade and can refresh an
  OAuth grant (``vendors.CREDENTIAL_TTL_S``);
* ONE keep-alive ``httpx.AsyncClient`` for the session
  (:meth:`ClassificationService._client`), because a per-message TLS handshake
  to ``api.radienthq.com`` is 50-150 ms and would blow the budget on its own;
* the roster memo (:class:`~local_operator.classification.context.RosterCache`),
  because the candidate lines change only when the roster does, not per message.

THE GENERAL PRINCIPLE, since the same shape will be wanted elsewhere: on a
per-message path, anything slow to look up — credentials, pricing rows,
catalogue entries — is resolved once and cached with a SHORT TTL, never looked
up per message; and never cached for so long that a revoked credential outlives
its usefulness. The TTL is what makes the cache safe; the cache is what makes
the path affordable.

There is exactly ONE network call in here. No credential preflight, no model
listing, no usage probe, no warm-up request: the decision call is the only thing
that leaves the process, and a leg that needs a token exchange does it once at
resolve time.

WHAT "SESSION" MEANS
====================

The instance. One service is built per session (§8: the settings are
``Section``-scoped because the service is per session), so every piece of
mutable state here — the cache, the breaker, the disabled shapes, the resolved
leg — is session-scoped by construction rather than by a key that could collide
between two sessions in one process. That is also why the cache key does not
include a session id.

THE BREAKER HAS NO HALF-OPEN STATE
==================================

§4 says it opens after three consecutive failures and "leaves it open for the
rest of the session". There is deliberately no clock-driven half-open probe: the
failure this guards against is a vendor being down or a key being exhausted, a
session's worth of retries is a rounding error of quota, and a half-open state
would mean a doomed network call per user message for an unknown length of time.
The next session starts closed, which is the natural retry.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import hashlib
import json
import logging
import random
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import httpx

from local_operator.classification import accounting
from local_operator.classification.advisory import (
    GOOGLE_VERTEX,
    VERTEX_HINTS,
    AdvisoryVendor,
    RadientCredentialsChanged,
    RadientStamp,
    radient_stamp,
)
from local_operator.classification.cascade import (
    DEFAULT_VENDOR,
    VendorResolution,
    classification_section,
    leg_order,
    model_override,
    pinned_vendor,
    resolve_vendor_with_trace,
    vendor_status,
)
from local_operator.classification.context import (
    RosterCache,
    build_state,
    candidates_digest,
    max_candidates,
    select_candidates,
    setting_int,
)
from local_operator.classification.gemini import STUDIO, GeminiDecisionVendor
from local_operator.classification.recommend import (
    DEFAULT_MAX_RECOMMENDATIONS,
    QUESTION_ID_PREFIX,
    QuestionPlan,
    Recommendation,
    RecommendationRequest,
    build_decision_request,
    build_questions,
    collect_resources,
    max_recommendations,
    render_block,
    team_pick_auto_attach_confident,
)
from local_operator.classification.types import (
    Answer,
    DecisionRequest,
    DecisionResponse,
    DecisionSchemaError,
    DecisionVendor,
    DecisionVendorError,
    Question,
)
from local_operator.classification.vendors import (
    RadientVendor,
    _HttpDecisionVendor,
    build_vendor,
    has_local_fallback,
)
from local_operator.clients.radient_correlation import new_correlation_id
from local_operator.settings_io import strict_bool

if TYPE_CHECKING:
    from pathlib import Path

    from local_operator.classification.advisory import AdvisoryAuthSource

logger = logging.getLogger(__name__)

#: ``values.classification.auto`` — off means the prompt is byte-identical to a
#: harness without this feature. Default TRUE since 2026-09-18.
#:
#: WHY THE DEFAULT FLIPPED (the earlier value was argued for here and in §8)
#: ------------------------------------------------------------------------
#: It shipped off so an upgrade could never silently change behaviour or spend,
#: by analogy with ``values.effort.auto``. Three measurements replaced the
#: analogy with a decision: (1) the spend is bounded and small — a full default
#: roster estimates ~2.7k input tokens per user message
#: (:mod:`~local_operator.classification.recommend` shows the arithmetic, and the
#: one live Radient call measured while writing this billed $0.000027); (2) the
#: latency is not the operator's — the turn waits ``waitMs`` (50 ms) and a slower
#: answer rides the NEXT message, so the vendor's ~250 ms never lands in a turn;
#: (3) the failure mode is a line of context, not a wrong action: every answer is
#: advisory and nothing here may gate a capability (§6).
#:
#: The cost of the flip is real and it is in the import graph: with ``auto``
#: absent now meaning ON, a session built without the key builds the seam and
#: pays the package's cold import during session construction (an explicit
#: ``auto: false`` is still the byte-identical, no-import path). That is the
#: deliberate trade — a layer that must be discovered and switched on by hand
#: does not make the operator's installed skills reachable, which is its point.
DEFAULT_AUTO = True

#: ``values.classification.timeoutMs`` — per-call deadline, in milliseconds.
DEFAULT_TIMEOUT_MS = 1500

# PR #5335 matched decision replay (472 per arm): Jev 1.14 / 1.13 medians
# 111 / 109 ms, maxima 785.28 / 640.74 ms. Vertex median 297 ms, but 10/472
# exhausted the entire 1500 ms. Reserve above both Jev maxima only if a later
# credential exists; this is part of the original deadline, not a new timeout.
_LEGACY_RESERVE_MS = 800

#: Consecutive failures after which the breaker opens for the session (§4).
CIRCUIT_FAILURE_THRESHOLD = 3

#: How many times the WHOLE leg list is walked before the pass is declared failed.
#:
#: A retry pass, not a retry loop inside one leg: the first walk crosses every leg, so
#: a dead leg still costs one attempt and the next leg is reached immediately — the
#: failover stays fast, and only a failure that NO leg could answer is reconsidered.
#: That second pass is what clears a blip (a refused connection, a reset, a 5xx, an
#: overloaded vendor, a 429 — see :data:`RETRYABLE_KINDS`) instead of losing the
#: message's recommendation to it. Everything else (a dead credential, a body we
#: cannot parse) is a property of the leg rather than of the moment, so re-walking
#: would buy the same answer twice.
#:
#: The leg's own deadline still bounds each attempt and the caller's
#: ``asyncio.timeout`` bounds the whole cascade, so a retry cannot extend a message
#: past ``timeoutMs``.
DEFAULT_CASCADE_ATTEMPTS = 2

#: Base delay before that second walk, jittered.
#:
#: Short on purpose: it exists to clear a blip, not to wait out an outage. Measured
#: on the operator's machine (2026-09-18) the vendor answers in 540-1500 ms, so a
#: 150 ms backoff is noise beside the call it is retrying — and against a vendor that
#: is simply down, the breaker opens after three failed messages, which is the
#: mechanism that stops the cost rather than a backoff ladder.
DEFAULT_RETRY_BACKOFF_S = 0.15

#: The kinds worth a second walk: weather, not identity.
RETRYABLE_KINDS = frozenset({"transport", "server", "overloaded", "rate-limit"})

#: Consecutive guardrail System 1 failures open a time-bounded cooldown
#: rather than a sticky session-long lockout so a brief outage recovers
#: automatically without losing fast pre-execution triage for the whole session.
GUARDRAIL_CIRCUIT_COOLDOWN_S = 60.0

#: Per-leg cap for a native Jev leg in the GUARDRAIL lane while a later leg is
#: usable (:meth:`ClassificationService._walk_cascade`). Typed/advisory legs get none.
#:
#: MEASURED BEFORE CAPPED (2026-12-19, 24 h, 235 guardrail-lane calls to
#: ``radient/jev-1.16.0``): p50 0.33 s, p90 1.51 s, p95 2.87 s, p99 7.25 s,
#: p99.5 7.51 s. Exactly one completed call took longer than 8 s (50.3 s, far past
#: the 15 s System 1 share of the guard budget), and three more hung until the
#: caller cancelled them 16.5-27.7 s in. Without a cap, a hung Radient POST spent
#: that whole 15 s share (``guardrails.judge_timeout_s`` 30 s, halved by
#: ``check._run_review``). The cascade never reached the configured next Jev leg,
#: so the guard fell back to the slower context-free chat judge (~25 s each).
#: 8.0 s is above the p99.5 and above every call that finished inside the
#: budget, so only the hung tail gets cut.
#:
#: SOFT, not a timeout: at the cap the leg is abandoned only if a later leg has a
#: usable credential. The last usable leg keeps the full remaining deadline,
#: because cutting it would just trade a slow answer for none.
GUARDRAIL_LEG_CAP_S = 8.0

#: Cache entries before the oldest is evicted (§4: 64).
CACHE_SIZE = 64

#: Cache entries for :meth:`ClassificationService.decide` before the oldest is
#: evicted (design monitor-tool.md §8.2: 32). Smaller than the message path's
#: 64 because the key space is deltas — a monitor that flaps between two
#: states re-asks the same question, and nothing else does.
DECIDE_CACHE_SIZE = 32


def _cache_key(request: RecommendationRequest, limit: int | None) -> str:
    """``sha256(user_message + candidates_digest)`` over the roster AS SENT.

    The digest covers the roster's names, URLs and descriptions, so a session
    whose discovered descriptions changed does not serve a recommendation built
    from the old rubric. Deliberately NOT part of the key: ``max_recommendations``
    and the timeout. Both are session settings rather than per-request ones, and
    :meth:`ClassificationService.recommend_resources` re-applies the cap to a
    cached result anyway, which keeps the key exactly what the contract says it
    is.

    WHY THE CAPPED ROSTER AND NOT THE DISCOVERED ONE
    ------------------------------------------------
    ``limit`` is ``values.classification.maxCandidates``, and the roster is
    capped by it BEFORE it is sent — :func:`select_candidates`, called by both
    :func:`~local_operator.classification.context.build_state` and
    :func:`~local_operator.classification.recommend.build_questions`. So an
    entry past the cap never reaches the vendor and cannot change the question
    that was asked. Digesting the DISCOVERED list instead made the key sensitive
    to roster changes the request cannot carry: one more skill on disk moved the
    key while the body stayed byte-identical, and the session paid for a second
    call to re-ask a question it had already answered. Keying on the capped roster
    is what makes the ROSTER half of the key a digest of the ROSTER half of the
    body.

    Context participates because a short follow-up can mean different things
    after an image edit and after an OCR request. Reusing a decision across
    those histories would silently discard the intent the caller preserved.
    ``maxStateChars`` remains a session setting, not a per-turn input.

    It stays a plain function taking the limit rather than reading the settings
    itself, because the caller is the one that knows which limit its request
    builder will apply — and the two must agree, or the key covers a different
    roster than the body. ``limit`` has no default for that reason: a caller that
    forgot it would key on the DEFAULT cap while its body carried the configured
    one, and a configured cap ABOVE the default would then answer a changed
    roster out of cache — a false hit, which is the expensive direction of this
    mistake.
    """
    roster = select_candidates(request.candidates, limit)
    payload = json.dumps(
        [request.user_message, request.context, candidates_digest(roster)],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _decide_key(state: str, question: Question) -> str:
    """``sha256(question id + state)`` for :meth:`ClassificationService.decide`.

    The monitor contract (§8.2) asks for a cache "keyed by ``sha256(state)``";
    the question id rides in front as a domain separator because ``decide`` is
    a public seam that TAKES a question, and a key that ignored it would serve
    one question's answer to another — a false hit, the expensive direction.
    With the single ``monitor_materiality`` question in use the two keys are
    equivalent per state, which is what the contract's sentence describes.
    """
    payload = f"{question.id}\x00{state}"
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()


@dataclasses.dataclass(slots=True)
class _Dispatch:
    """One decision's progress across all legs, including a login-triggered restart."""

    purpose: str
    started: float
    structured: bool = False
    posted_at: float | None = None
    external: bool = False

    @property
    def attempted(self) -> bool:
        return self.posted_at is not None or self.external

    def mark_post(self) -> None:
        self.posted_at = asyncio.get_running_loop().time()

    def interrupted(self, reason: str) -> None:
        # No question text, arbitrary ids, credential details or request bodies.
        now = asyncio.get_running_loop().time()
        phase = "post" if self.posted_at is not None else "vendor" if self.external else "preflight"
        logger.warning(
            "classification: %s purpose=%s phase=%s elapsed_ms=%.0f post_ms=%s",
            reason,
            self.purpose,
            phase,
            (now - self.started) * 1000,
            "-" if self.posted_at is None else round((now - self.posted_at) * 1000),
        )


class _NoUsableLeg(DecisionVendorError):
    """No leg resolved a credential — a configuration state, not an outage.

    Kept apart from an ordinary leg failure because the service reports it as
    ``skipped="no-vendor"`` rather than as an error, and because it must NOT
    count toward the circuit breaker: a session with no credentials is not a
    vendor being down, and three messages into it the operator should still be
    told "no vendor", not "circuit open".
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, kind="auth", status=401)


class _LegDeadlineMiss(DecisionVendorError):
    """A leg cut off by a per-leg deadline THIS service imposed, not by the caller.

    Same ``kind`` / ``attempts`` / ``outcome_lost`` as any other leg failure, so the
    ledger row and the walk are unchanged. The type exists so the guardrail lane can
    tell "we stopped waiting" apart from a real leg failure when it decides whether
    to drop its resolved legs: a cutoff we chose says nothing about a credential.
    """


class ClassificationService:
    """Recommends skills, guides and MCP servers for one session's prompts."""

    def __init__(
        self,
        *,
        config_dir: "Path | None",
        settings: Mapping[str, Any] | None = None,
    ) -> None:
        self._config_dir = config_dir
        self._settings = settings
        self._cache: OrderedDict[str, Recommendation] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[Recommendation]] = {}
        #: :meth:`decide`'s own LRU (§8.2), separate from ``_cache`` because the
        #: key spaces and value types differ: a recommendation is built from a
        #: roster digest, a decision answer from one bounded delta. Only
        #: successful answers are cached — a ``None`` covers "breaker open" and
        #: "timed out", and caching either would serve a failure to a later
        #: call that might have succeeded.
        self._decide_cache: OrderedDict[str, Answer] = OrderedDict()
        self._consecutive_failures = 0
        self._circuit_open = False
        self._structured_failures = 0
        self._structured_circuit_open = False
        #: Question ids the vendor rejected on this session, disabled until the
        #: session ends (a 422/field-level 400 is our bug, and re-asking it every
        #: message would spend a request per message to re-learn one fact).
        self._disabled_shapes: set[str] = set()
        # Guardrail System 1 lane keeps its own circuit breaker (with time-
        # bounded half-open cooldown) and disabled-shape set so transient
        # advisory failures or advisory schema rejections never disable
        # System 1 guardrail triage for the session, and vice versa.
        self._guardrail_consecutive_failures = 0
        self._guardrail_circuit_until: float = 0.0
        self._guardrail_disabled_shapes: set[str] = set()
        self._vendor_name: str | None = None
        self._legs: tuple[DecisionVendor, ...] | None = None
        # Typed calls must not resolve or reuse a generated-hint route, even
        # when they ask a choice question. Hold separate memos for the two lanes.
        self._typed_legs: tuple[DecisionVendor, ...] | None = None
        # Only a fenced resolution can vouch that Radient was absent when a
        # lower-priority native leg was selected. The plain probe cannot.
        self._typed_radient_stamp: RadientStamp | None = None
        self._typed_trace: VendorResolution | None = None
        # Guardrail System 1 lane keeps its own leg-order memo (native Jev 1.16
        # legs first, then Google Decisions fallback) so it never perturbs the
        # message/typed lane's order.
        self._guardrail_legs: tuple[DecisionVendor, ...] | None = None
        self._guardrail_radient_stamp: RadientStamp | None = None
        self._guardrail_trace: VendorResolution | None = None
        self._auth_store: AdvisoryAuthSource | None = None
        self._advisory_session_id: str | None = None
        #: Why the first leg was skipped, when it was. Set by :meth:`_available_legs`
        #: from the resolution trace and cleared with ``_legs`` so a stale reason can
        #: never describe a newly resolved cascade. ``None`` means "not resolved yet";
        #: a resolution that found a first-leg credential leaves it with no skipped
        #: rows, which reads the same as "nothing was skipped".
        self._routing_trace: VendorResolution | None = None
        self._vendors: dict[str, DecisionVendor] = {}
        #: One keep-alive client for the session; created on first use so a
        #: session that never classifies never opens a socket, and closed by
        #: :meth:`aclose`.
        self._http: httpx.AsyncClient | None = None
        #: The candidate lines, built once per roster (see the class docstring).
        self._roster_cache = RosterCache()
        #: Where each leg attempt's channel-ledger row goes (``Session.record_channel_spend``
        #: in production). ``None`` until :meth:`bind_spend_sink` — the service is built
        #: BEFORE the session exists (``session_factory._attach_classification``), so the
        #: sink can only be bound late. A service with no sink (a bare unit test, a probe
        #: script) records nothing and behaves exactly as before.
        self._spend_sink: accounting.SpendSink | None = None

    # -- configuration -----------------------------------------------------

    def bind_advisory_route(self, auth_store: AdvisoryAuthSource, session_id: str) -> None:
        """Use the session's own account selector without modifying its affinity."""
        # No leg selected before binding may retain a different session's
        # owner policy or login selector, even as a later fallback.
        self._vendors.clear()
        self._legs = self._typed_legs = self._guardrail_legs = None
        self._routing_trace = self._typed_trace = self._guardrail_trace = None
        self._typed_radient_stamp = self._guardrail_radient_stamp = None
        self._auth_store = auth_store
        self._advisory_session_id = session_id

    def bind_spend_sink(self, sink: "accounting.SpendSink | None") -> None:
        """Bind (or, with ``None``, unbind) the channel-ledger sink for this session.

        WHY A SETTER AND NOT A CONSTRUCTOR ARGUMENT: the factory builds this service
        during knowledge setup, long before ``Session`` exists, and the session is the
        only thing that can ingest a record (fold, journal, analytics, publish). The
        same late-bind shape the tools use for ``ToolContext.record_channel_spend``.

        ONE service serves five call sites (the message path, the monitor gate, the
        title-fit check, the supplements decision) and they all pass through
        :meth:`_call_cascade`, so binding here accounts for all of them with no
        call-site edit — and a new sixth call site is accounted for by construction.
        """
        self._spend_sink = sink

    @property
    def enabled(self) -> bool:
        """``values.classification.auto``, read as a REAL boolean.

        Through ``settings_io.strict_bool`` rather than ``bool(...)``: a
        hand-edited ``auto: "false"`` is a non-empty string, and reading it as
        truthy is exactly the toggle-that-does-nothing defect ``strict_bool``
        exists to close.
        """
        return strict_bool(classification_section(self._settings).get("auto"), DEFAULT_AUTO)

    @property
    def timeout_s(self) -> float:
        """The per-call deadline in seconds, from ``timeoutMs``."""
        return setting_int(self._settings, "timeoutMs", DEFAULT_TIMEOUT_MS) / 1000.0

    @property
    def vendor_name(self) -> str | None:
        """The leg this session will use — lazily resolved, cached for the session.

        Before the first call this is an ESTIMATE: it reports the pin, or the
        first leg whose credential is visible without I/O
        (:func:`~local_operator.classification.cascade.vendor_status`), which
        cannot see a Radient OAuth session. After the first call the property
        reports the leg that actually answered or was resolved, so a diagnostics
        line is precise from the second message onwards. Making this
        a plain property rather than a coroutine is §4's choice, and the price of
        it is exactly this documented estimation window.
        """
        if self._vendor_name is not None:
            return self._vendor_name
        pin = pinned_vendor(self._settings)
        if pin != DEFAULT_VENDOR:
            return pin
        for name, available in vendor_status(self._config_dir, self._settings):
            if available:
                return name
        return None

    @property
    def routing_note(self) -> str:
        """One sentence naming the preferred leg this session had to skip, or "".

        Empty when the first preferred leg resolved (the ordinary case), when the
        cascade has not resolved yet, and when it resolved nothing at all — there
        is no "using X" to say in the last case. After a fallback it names the
        skipped leg and the trace's reason, e.g. ``"radient could not be borrowed on this
        device (borrow_unavailable); using openrouter"``, so a diagnostics surface can
        report the downgrade instead of presenting it as the choice.

        Cleared with ``_legs`` (see :attr:`_routing_trace`): a reason describes one
        resolution and must not outlive it.
        """
        trace = self._routing_trace or self._typed_trace
        if trace is None or trace.vendor is None or not trace.skipped:
            return ""
        first = trace.skipped[0]
        return (
            f"{first['vendor']} could not be borrowed on this device ({first['reason']}); "
            f"using {trace.vendor.name}"
        )

    # -- public API --------------------------------------------------------

    @property
    def vertex_hint_enabled(self) -> bool:
        return (
            self.enabled
            and self._auth_store is not None
            and (VERTEX_HINTS in leg_order(self._settings, advisory=True))
            and not self._structured_circuit_open
        )

    async def recommend_resources(
        self,
        request: RecommendationRequest,
        *,
        automatic: bool | None = None,
        deadline: float | None = None,
    ) -> Recommendation:
        """Recommend resources for one user message. Never raises; see the module docstring.

        ``automatic=None`` is the public native-only seam. The session hook
        passes False for the foreground (native only with the takeover fence)
        or True for its detached native-miss fallback. Never await True on a
        chat-model step. A session supplies its absolute event-loop deadline
        because the native availability probe has already spent some of it.

        The only exception that may leave this coroutine is cancellation, which
        is not a failure to swallow: a cancelled turn must stay cancelled rather
        than be turned into an empty recommendation the caller then injects.
        """
        try:
            return await self._recommend(request, automatic=automatic, deadline=deadline)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — the classifier may never fail a turn
            logger.warning("classification: recommendation failed", exc_info=True)
            self._record_failure("error")
            return Recommendation(skipped="error")

    async def decide(self, *, state: str, question: Question) -> Answer | None:
        """One typed question under the same guards as ``recommend_resources``.

        The monitor gate's seam (design monitor-tool.md §8.2): one call per
        question over one bounded state, for the changed-monitor fork. ``None``
        covers every non-answer — the layer disabled, no usable leg, the
        breaker open, this question's shape disabled by a schema rejection, a
        timeout, a transport failure — and callers treat ``None`` as "no
        classifier" and fail OPEN (deliver). Never raises, cancellation
        excepted.

        A method on THIS service, not a service of its own, because the guards
        it must share are instance state: the leg resolution with its credential
        memo, the one keep-alive client, the circuit breaker, the disabled
        question shapes. A second service would be a second client, a second
        credential resolution and a second breaker — three pairs to get out of
        step with each other.

        The answer is cached in a small bounded LRU of its own keyed by
        ``sha256(question id + state)`` (§8.2; see :func:`_decide_key`), so a
        monitor flapping between two states re-asks each state once. Only
        successful answers are cached — the message path's rule — so a ``None``
        is never served from here.

        The spend is logged at INFO by this method (see :func:`_log_decide_cost`):
        the ``Answer`` return carries no figures, and the monitor path's caller
        has no access to the vendor's accounting, so the layer's cost convention
        lives where the call does.
        """
        if not self.enabled:
            logger.debug("classification: decide skipped (disabled)")
            return None
        if self._circuit_open:
            logger.debug("classification: decide skipped (circuit open)")
            return None
        if question.id in self._disabled_shapes:
            # A schema rejection disabled this shape for the session; re-asking
            # would spend a request per call to re-learn one fact (§4).
            #
            # Unlike the message path, this check runs BEFORE the cache read:
            # ``_recommend`` serves a warm entry first and filters disabled
            # shapes only on a miss (``_plan_for``). The difference is
            # observable in one case — a state cached before the rejection
            # stops being served — and it is the conservative direction: once
            # the vendor has rejected this shape, the gate does not keep
            # deciding from it, and every affected change falls OPEN to a
            # delivery.
            logger.debug("classification: decide skipped (shape %r disabled)", question.id)
            return None
        key = _decide_key(state, question)
        cached = self._decide_cache.get(key)
        if cached is not None:
            self._decide_cache.move_to_end(key)
            return cached
        try:
            return await self._decide_attempt(state, question, key)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — the fail-open posture covers every fault
            logger.warning("classification: decide failed", exc_info=True)
            self._record_failure("error")
            return None

    async def decide_batch(
        self,
        request: DecisionRequest,
        *,
        timeout_s: float,
        lane: Literal["typed", "guardrail"] = "typed",
    ) -> DecisionResponse | None:
        """Run a multi-question decision batch over the shared keep-alive cascade.

        When ``lane == "guardrail"``:
        * bypasses ``self.enabled`` (``values.classification.auto``) so disabling
          advisory resource hints never disables System 1 guardrails;
        * forces ``radient_suggestions=False``;
        * never reads or writes :attr:`_decide_cache` so guardrail reviews
          always reflect fresh filesystem, git, and operator state;
        * walks native Jev 1.16 legs first (``radient`` -> ``typesafe`` ->
          ``openrouter``), falling back to Gemini Decision 2 only if no native
          Jev credential is available;
        * returns ``None`` on no-vendor, timeout, circuit-open, exhausted
          cascade, or schema rejection so the guardrail checkpoint falls back
          cleanly to its context-free chat judge.
        """
        is_guardrail = lane == "guardrail"
        if not is_guardrail and not self.enabled:
            logger.debug("classification: decide_batch skipped (disabled)")
            return None
        if is_guardrail:
            if self._guardrail_circuit_until > time.monotonic():
                logger.debug("classification: decide_batch (guardrail) skipped (circuit cooldown)")
                return None
        elif self._circuit_open:
            logger.debug("classification: decide_batch skipped (circuit open)")
            return None
        if not request.questions:
            return None
        disabled_shapes = self._guardrail_disabled_shapes if is_guardrail else self._disabled_shapes
        disabled = [q.id for q in request.questions if q.id in disabled_shapes]
        if disabled:
            logger.debug(
                "classification: decide_batch (%s) skipped (shape(s) %r disabled)",
                lane,
                disabled,
            )
            return None
        effective_request = (
            DecisionRequest(
                state=request.state,
                questions=request.questions,
                radient_suggestions=False,
            )
            if is_guardrail and request.radient_suggestions
            else request
        )
        started = time.monotonic()
        budget_s = max(0.05, float(timeout_s))
        dispatch = _Dispatch(
            "guardrail" if is_guardrail else "typed",
            asyncio.get_running_loop().time(),
        )
        try:
            deadline = asyncio.get_running_loop().time() + budget_s
            async with asyncio.timeout_at(deadline):
                response = await self._call_cascade(
                    effective_request,
                    deadline,
                    dispatch=dispatch,
                    guardrail=is_guardrail,
                )
        except TimeoutError:
            dispatch.interrupted("timed out")
            if dispatch.attempted:
                self._record_failure("timeout", guardrail=is_guardrail)
            return None
        except DecisionSchemaError as exc:
            self._disable_shape(exc.shape, guardrail=is_guardrail)
            return None
        except _NoUsableLeg:
            return None
        except DecisionVendorError as exc:
            logger.warning(
                "classification: decide_batch (%s) failed after %d attempt(s) in %.0f ms (%s: %s)",
                lane,
                exc.attempts,
                (time.monotonic() - started) * 1000,
                exc.kind,
                exc,
            )
            self._record_failure(exc.kind, guardrail=is_guardrail)
            return None
        except asyncio.CancelledError:
            dispatch.interrupted("cancelled")
            raise
        except Exception:  # noqa: BLE001 — callers handle None as clean fallback
            logger.warning("classification: decide_batch (%s) call failed", lane, exc_info=True)
            self._record_failure("error", guardrail=is_guardrail)
            return None

        elapsed = time.monotonic() - started
        if is_guardrail:
            self._guardrail_consecutive_failures = 0
            self._guardrail_circuit_until = 0.0
        else:
            self._consecutive_failures = 0
        if response.latency_s <= 0.0:
            response = dataclasses.replace(response, latency_s=elapsed)
        cost = response.cost_usd
        logger.info(
            "classification: decide_batch lane=%s vendor=%s model=%s "
            "tokens=%s/%s cost=%s latency=%.3fs",
            lane,
            response.vendor,
            response.model,
            response.input_tokens if response.input_tokens is not None else "-",
            response.output_tokens if response.output_tokens is not None else "-",
            f"${cost:.6f}" if cost is not None else "-",
            elapsed,
        )
        return response

    # NO ``notice()`` METHOD, and its absence is the point rather than an omission.
    #
    # The seam used to render a one-line sentence per message ("Suggestion added for
    # this message: <urls>") and the harness painted it through the session's notice
    # event, held by ``queue_notice`` until the answer landed — which put a line about
    # an internal resource-selection step underneath the reply the operator was
    # reading. That is harness plumbing, not something the user asked to see, and it
    # is now DELETED rather than gated: a ``values.classification.notice`` switch that
    # gates a surface which no longer exists is a lie in the settings page, and a dead
    # branch behind it is the second way of doing things this package's own
    # conventions call a defect (the key itself is a retired row in ``settings_io``).
    #
    # What it did is not lost. The spend, the leg and the token counts were only ever
    # duplicated here for the user's benefit and are recorded at INFO
    # (``session_factory._log_classification_cost``), which is the surface the guide
    # points at; a user's money belongs in ``/usage``. Nothing else read the line, so
    # removing it removes no signal an operator or a support engineer relied on.

    # -- internals ---------------------------------------------------------

    async def _recommend(
        self,
        request: RecommendationRequest,
        *,
        automatic: bool | None,
        deadline: float | None,
    ) -> Recommendation:
        """The real body, with the gates applied in their documented order."""
        if not self.enabled:
            return Recommendation(skipped="disabled")
        if not request.candidates:
            # Before the breaker and before the vendor: an empty roster is not a
            # failure, it is a session with nothing installed, and it must not
            # count toward opening the breaker.
            return Recommendation(skipped="empty-roster")
        if self._circuit_open:
            return Recommendation(skipped="circuit-open")

        # A foreground caller must never join a detached Vertex attempt.
        key = _cache_key(request, max_candidates(self._settings))
        if automatic is True:
            key = f"vertex:{key}"
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            # A hit costs nothing — no tokens, no time. ``cost_usd`` becomes
            # None rather than the original spend, because THIS call spent
            # nothing; the resources themselves are free to reuse. The token
            # counts are cleared with it, so the cost line cannot report a spend
            # for a call that was not made.
            return self._capped(
                dataclasses.replace(
                    cached,
                    cost_usd=None,
                    input_tokens=None,
                    output_tokens=None,
                    latency_s=0.0,
                ),
                request.max_recommendations,
            )

        task = self._inflight.get(key)
        if task is None:
            # One in-flight call per (session, cache key): the second caller for
            # the same message joins the first rather than spending a second
            # request against a 0.5 req/s key (§3).
            task = asyncio.create_task(
                self._attempt(request, key, automatic=automatic, deadline=deadline)
            )
            self._inflight[key] = task
            task.add_done_callback(lambda _finished: self._inflight.pop(key, None))
        # ``shield`` keeps the shared call alive when a joiner is cancelled: the
        # other callers are still waiting for it, and its result is about to be
        # cached for the messages after this one.
        return await asyncio.shield(task)

    async def _attempt(
        self,
        request: RecommendationRequest,
        key: str,
        *,
        automatic: bool | None,
        deadline: float | None,
    ) -> Recommendation:
        """Build, call the cascade, map the answers — and cache the outcome."""
        started = time.monotonic()
        plan = self._plan_for(request)
        if not plan.questions:
            # Every question shape was disabled by a schema error, so there is
            # nothing to ask. Reported as an error rather than as "nothing
            # relevant": the vendor never had a chance to answer.
            logger.error(
                "classification: every question shape is disabled for this session (%s)",
                sorted(self._disabled_shapes),
            )
            return Recommendation(skipped="error", latency_s=time.monotonic() - started)

        state = build_state(
            user_message=request.user_message,
            context=request.context,
            candidates=request.candidates,
            settings=self._settings,
            roster_cache=self._roster_cache,
        )
        decision_request = build_decision_request(
            plan,
            state,
            radient_suggestions=(
                pinned_vendor(self._settings) == DEFAULT_VENDOR
                and not model_override(self._settings)
            ),
        )
        if deadline is None:
            deadline = asyncio.get_running_loop().time() + self.timeout_s
        # The session supplies admission time as well as the absolute cutoff:
        # elapsed time must include discovery, queueing and roster construction.
        dispatch = _Dispatch(
            "suggestions",
            getattr(request, "admitted_at", None) or asyncio.get_running_loop().time(),
            structured=automatic is True,
        )

        try:
            async with asyncio.timeout_at(deadline):
                response = await self._call_cascade(
                    decision_request, deadline, automatic=automatic, dispatch=dispatch
                )
        except TimeoutError:
            dispatch.interrupted("timed out")
            if dispatch.attempted:
                self._record_failure("timeout", structured=dispatch.structured)
            return Recommendation(skipped="timeout", latency_s=time.monotonic() - started)
        except DecisionSchemaError as exc:
            self._disable_shape(exc.shape)
            return Recommendation(skipped="error", latency_s=time.monotonic() - started)
        except _NoUsableLeg:
            # Neither an outage nor our bug: there is simply nothing to call, so
            # it neither opens the breaker nor logs a warning.
            return Recommendation(skipped="no-vendor", latency_s=time.monotonic() - started)
        except DecisionVendorError as exc:
            # ONE WARNING, AND ONLY WHERE IT MEANS SOMETHING. The caller reaches this
            # branch only after the cascade ran out of legs, so a provider existed
            # (``provider_available`` gated the call) and every leg failed: that is the
            # case the operator asked to be able to see. ``exc`` carries the per-leg
            # attempt summary, which is what turns "it failed" into "which leg, how
            # many times, and how". The message repeats at most
            # :data:`CIRCUIT_FAILURE_THRESHOLD` times per session — the breaker opens on
            # the third consecutive failure and later messages short-circuit before any
            # call — so visibility does not become spam.
            logger.warning(
                "classification: recommendation failed after %d attempt(s) in %.0f ms (%s: %s)",
                exc.attempts,
                (time.monotonic() - started) * 1000,
                exc.kind,
                exc,
            )
            self._record_failure(exc.kind, structured=dispatch.structured)
            return Recommendation(skipped="error", latency_s=time.monotonic() - started)
        except asyncio.CancelledError:
            dispatch.interrupted("cancelled")
            raise
        except Exception:  # noqa: BLE001 — see the module docstring
            logger.warning("classification: vendor call failed", exc_info=True)
            self._record_failure("error", structured=dispatch.structured)
            return Recommendation(skipped="error", latency_s=time.monotonic() - started)

        resources = collect_resources(
            response,
            plan,
            max_recommendations=min(
                request.max_recommendations, max_recommendations(self._settings)
            ),
        )
        trace = self._routing_trace if automatic is True else self._typed_trace
        skipped = trace.skipped if trace is not None else ()
        # Confidence/margin gate for PRE-CALL auto-attach only: resources and
        # advisory block are unchanged so an abstained pick still renders as a
        # `team:` line instead of silently claiming the session's speaker slot.
        team_auto_confident = True
        if any(c.kind == "team" for c in resources):
            team_auto_confident = team_pick_auto_attach_confident(
                response.answers.get(f"{QUESTION_ID_PREFIX}team")
            )
        recommendation = Recommendation(
            resources=resources,
            block=render_block(resources),
            vendor=response.vendor,
            team_auto_attach_confident=team_auto_confident,
            # The RESOLUTION's skipped leg, not the answering leg: a later leg can
            # also answer after the first resolved one failed at request time, and
            # that runtime fallback is a different event (it is in the attempts log,
            # not in the credential trace). Empty when nothing was skipped.
            fallback_from=skipped[0]["vendor"] if skipped else "",
            fallback_reason=skipped[0]["reason"] if skipped else "",
            cost_usd=response.cost_usd,
            # The vendor's own counts, carried so the harness's cost line can print
            # them: input is what this layer is billed for, so a line that could not
            # show it could not answer "what does one of these calls cost".
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_s=time.monotonic() - started,
        )
        # A generated answer is not evidence that the native route recovered.
        if dispatch.structured:
            self._structured_failures = 0
        else:
            self._consecutive_failures = 0
        self._remember(key, recommendation)
        return recommendation

    async def _decide_attempt(self, state: str, question: Question, key: str) -> Answer | None:
        """One :meth:`decide` call: same deadline, same failure ladder, same cascade.

        The ``_attempt`` shape minus everything that belongs to a roster: no
        state builder (the caller bounded the state), no plan (one question),
        no resource mapping. The failure branches map every outcome to
        ``None`` — the caller's fail-open signal — and keep the layer's
        accounting honest: a timeout or a vendor failure counts toward the
        breaker (the vendor's own failures, once per call), while "no leg"
        does not.
        """
        started = time.monotonic()
        request = DecisionRequest(state=state, questions=(question,))
        dispatch = _Dispatch(
            "title_fit" if question.id == "title_fit" else "typed",
            asyncio.get_running_loop().time(),
        )
        try:
            deadline = asyncio.get_running_loop().time() + self.timeout_s
            async with asyncio.timeout_at(deadline):
                response = await self._call_cascade(request, deadline, dispatch=dispatch)
        except TimeoutError:
            dispatch.interrupted("timed out")
            if dispatch.attempted:
                self._record_failure("timeout")
            return None
        except DecisionSchemaError as exc:
            self._disable_shape(exc.shape)
            return None
        except _NoUsableLeg:
            # Not an outage and not our bug: nothing to call. No warning, no
            # breaker movement — the ``_attempt`` rule, verbatim.
            return None
        except DecisionVendorError as exc:
            logger.warning(
                "classification: decide failed after %d attempt(s) in %.0f ms (%s: %s)",
                exc.attempts,
                (time.monotonic() - started) * 1000,
                exc.kind,
                exc,
            )
            self._record_failure(exc.kind)
            return None
        except asyncio.CancelledError:
            dispatch.interrupted("cancelled")
            raise
        except Exception:  # noqa: BLE001 — see the module docstring
            logger.warning("classification: decide call failed", exc_info=True)
            self._record_failure("error")
            return None

        answer = response.answers.get(question.id)
        if answer is None:
            # A 200 that does not answer THIS question is a non-answer like the
            # rest (the parser deliberately tolerates a skipped question): fail
            # open, and do NOT count it as a failure — the call itself worked.
            logger.debug("classification: decide got no answer for %r", question.id)
            return None
        self._consecutive_failures = 0
        self._remember_decision(key, answer)
        self._log_decide_cost(response, question.id, answer, time.monotonic() - started)
        return answer

    def _plan_for(self, request: RecommendationRequest) -> QuestionPlan:
        """Questions for this request, minus the shapes this session disabled."""
        return build_questions(
            request.candidates,
            limit=max_candidates(self._settings),
            skip_question_ids=frozenset(self._disabled_shapes),
        )

    async def _call_cascade(
        self,
        request: DecisionRequest,
        deadline: float,
        *,
        automatic: bool | None = None,
        dispatch: _Dispatch,
        guardrail: bool = False,
    ) -> DecisionResponse:
        # A late login can supersede either lane. Re-select within the same
        # absolute budget, without recording a vendor failure or a phantom POST.
        while True:
            try:
                return await self._walk_cascade(
                    request,
                    deadline,
                    advisory=automatic is True,
                    dispatch=dispatch,
                    guardrail=guardrail,
                )
            except RadientCredentialsChanged:
                self._legs = self._typed_legs = self._guardrail_legs = None
                self._routing_trace = self._typed_trace = self._guardrail_trace = None
                await asyncio.sleep(0)

    async def _walk_cascade(
        self,
        request: DecisionRequest,
        deadline: float,
        *,
        advisory: bool,
        dispatch: _Dispatch,
        guardrail: bool = False,
    ) -> DecisionResponse:
        """Walk the legs in order; the first that answers wins.

        A ``DecisionSchemaError`` is re-raised rather than caught: it is our bug
        and §4 forbids pretending it is weather. Every other
        :class:`DecisionVendorError` moves to the next leg, and having exhausted
        the legs, the last error is raised for the caller to classify.

        A failed leg invalidates the resolved leg set so the next message
        re-resolves credentials: a key revoked or topped up mid-session is
        picked up without restarting the session.
        """
        loop = asyncio.get_running_loop()

        def remaining() -> float:
            # An expired timeout only cancels on the next event-loop cycle.
            # Never start work (or another leg) on that scheduling grace.
            seconds = deadline - loop.time()
            if seconds <= 0:
                raise TimeoutError
            return seconds

        remaining()
        cached = (
            self._legs if advisory else (self._guardrail_legs if guardrail else self._typed_legs)
        )
        # Guard lower-priority routes on BOTH native calls and detached hints.
        # A warm Radient success needs neither a stamp nor any Google lookup.
        auto_route = GOOGLE_VERTEX in leg_order(self._settings, guardrail=guardrail)
        fenced = auto_route and (not cached or cached[0].name != "radient")

        async def snapshot() -> RadientStamp:
            stamp = await asyncio.to_thread(radient_stamp, self._config_dir, deadline=deadline)
            # Cancellation alone cannot prevent a send if a worker completion
            # is scheduled ahead of the loop's timeout callback.
            remaining()
            return stamp

        authorized_stamp = await snapshot() if fenced else None

        async def check_radient() -> None:
            if authorized_stamp != await snapshot():
                raise RadientCredentialsChanged

        after_probe = check_radient if fenced else None
        legs = await self._available_legs(
            advisory=advisory,
            guardrail=guardrail,
            radient_snapshot=authorized_stamp,
            after_probe=after_probe,
        )
        if not legs:
            if after_probe is not None:
                await after_probe()
            raise _NoUsableLeg("no leg has a usable credential")
        guard = after_probe if legs[0].name != "radient" else None
        attempts: list[str] = []
        last: DecisionVendorError | None = None
        for walk in range(DEFAULT_CASCADE_ATTEMPTS):
            attempts_walk: list[str] = []
            google_deadlines: dict[str, float] | None = None
            for index, vendor in enumerate(legs):
                dispatch.structured = isinstance(vendor, AdvisoryVendor)
                leg_deadline = None
                leg_cutover: Callable[[], Awaitable[bool]] | None = None
                if isinstance(vendor, GeminiDecisionVendor):
                    if auto_route and guard is None:
                        # Radient resolved but the call failed. Fence a new login
                        # during the lazy fallback lookup, not Radient's own refresh.
                        authorized_stamp = await snapshot()
                        guard = check_radient
                    if google_deadlines is None:
                        google_deadlines = await self._google_deadlines(legs[index + 1 :], deadline)
                    leg_deadline = google_deadlines.get(vendor.name)
                elif (
                    guardrail
                    and isinstance(vendor, _HttpDecisionVendor)
                    and index + 1 < len(legs)
                    and loop.time() + GUARDRAIL_LEG_CAP_S < deadline
                ):
                    # A hung native POST must not spend System 1's whole share of
                    # the guard budget while another Jev leg could answer (see
                    # GUARDRAIL_LEG_CAP_S). Whether a later leg is usable is only
                    # checked once the cap is reached, so the normal path pays
                    # nothing. A credential-less leg is not memoized, so checking
                    # up front would cost a store read on every guard call.
                    leg_deadline = loop.time() + GUARDRAIL_LEG_CAP_S
                    later = legs[index + 1 :]

                    async def later_leg_usable() -> bool:
                        return await self._any_leg_usable(later)

                    leg_cutover = later_leg_usable
                try:
                    fallback_note = self._fallback_note(advisory=advisory, guardrail=guardrail)
                    if guardrail:
                        note = f"guardrail; {fallback_note}" if fallback_note else "guardrail"
                    else:
                        note = fallback_note
                    response = await self._metered_decide(
                        vendor,
                        request,
                        remaining(),
                        dispatch=dispatch,
                        deadline=deadline,
                        note=note,
                        check_radient=guard,
                        leg_deadline=leg_deadline,
                        leg_cutover=leg_cutover,
                    )
                except DecisionSchemaError:
                    raise
                except DecisionVendorError as exc:
                    if exc.kind == "unavailable" or exc.attempts == 0:
                        # A grant can disappear between selection and dispatch.
                        # Don't let a missing key hide a real earlier error.
                        continue
                    # A failed leg invalidates the resolved leg set so the next message
                    # re-resolves credentials: a key revoked or topped up mid-session is
                    # picked up without restarting the session.
                    last = exc
                    attempts.append(f"{vendor.name}:{exc.kind}")
                    attempts_walk.append(f"{vendor.name}:{exc.kind}")
                    if guardrail and isinstance(exc, _LegDeadlineMiss):
                        # Keep the guardrail legs cached when the only problem was a
                        # cutoff we imposed. A timeout says nothing about a revoked or
                        # topped-up key (a 401/403 is handled inside the leg), and
                        # dropping the cache costs real time: the next guard call
                        # re-resolves every leg. That means fresh instances with empty
                        # credential memos, an auth-store read and, when fenced, two
                        # Radient stamp thread hops. Measured on the shipped stack
                        # (py3.14, httpx 0.29, load ~36, n=20): 0.03 ms median to the
                        # POST when warm vs 1.23 ms median / 87.6 ms max after
                        # invalidation, before any OAuth refresh.
                        pass
                    elif advisory:
                        self._legs = None
                        self._routing_trace = None
                    elif guardrail:
                        self._guardrail_legs = None
                        self._guardrail_trace = None
                    else:
                        self._typed_legs = None
                        self._typed_trace = None
                    self._vendor_name = None
                    logger.debug(
                        "classification: leg %s failed (%s), trying next", vendor.name, exc.kind
                    )
                    continue
                self._vendor_name = vendor.name
                return response
            if not attempts_walk or not all(
                kind.split(":", 1)[1] in RETRYABLE_KINDS for kind in attempts_walk
            ):
                # EVERY failure in the walk must be weather before re-walking. One
                # ``auth`` in the mix is a leg that will answer the same way forever
                # (review round 1, minor): re-walking spends an attempt on it to reach
                # the retryable leg, and the message is better served by the next
                # message's fresh resolution than by a second walk now.
                break
            if walk + 1 < DEFAULT_CASCADE_ATTEMPTS:
                logger.debug(
                    "classification: every leg failed (%s); walking the cascade once more",
                    ", ".join(attempts_walk),
                )
                await asyncio.sleep(DEFAULT_RETRY_BACKOFF_S * (0.5 + random.random()))
        if last is None:
            self._legs = self._typed_legs = self._guardrail_legs = None
            self._vendor_name = None
            raise _NoUsableLeg("no leg still has a usable credential")
        counts = collections.Counter(attempts)
        summary = ", ".join(f"{name} x{count}" for name, count in counts.items())
        raise DecisionVendorError(
            f"no leg answered after {len(attempts)} attempt(s): {summary}",
            kind=last.kind,
            attempts=len(attempts),
        )

    async def _any_leg_usable(self, legs: tuple[DecisionVendor, ...]) -> bool:
        """Whether any of ``legs`` has a usable credential. Only called at a guardrail leg cap.

        Uses the real ``credential`` lookup, not the no-network ``has_local_fallback``
        lookahead. That lookahead exists to budget a call BEFORE it is placed, so it
        must not refresh or borrow. This check runs while an overdue request is
        still in flight, so a refresh or mesh borrow adds nothing to a healthy call.
        It also warms the memo the next leg resolves anyway. Missing a borrowed or
        OAuth credential here would keep the hang this cap exists to cut.
        """
        for leg in legs:
            try:
                if await leg.credential(self._config_dir):
                    return True
            except Exception:  # noqa: BLE001 — an unresolvable leg is just not usable
                logger.debug("classification: %s credential probe failed at leg cap", leg.name)
        return False

    async def _google_deadlines(
        self, later: tuple[DecisionVendor, ...], deadline: float
    ) -> dict[str, float]:
        """Share one absolute Google budget; never restart it for Studio."""
        studio = False
        for leg in later:
            if isinstance(leg, GeminiDecisionVendor):
                studio = bool(await leg.credential(self._config_dir))
        legacy = await asyncio.to_thread(has_local_fallback, later, self._config_dir)
        now = asyncio.get_running_loop().time()
        # Short settings and time already spent on Radient shrink the reserve
        # proportionally. Longer settings give all extra time to Google.
        cutoffs: dict[str, float] = {}
        end = deadline
        if legacy:
            reserve = min(
                _LEGACY_RESERVE_MS / 1000,
                (deadline - now) * _LEGACY_RESERVE_MS / DEFAULT_TIMEOUT_MS,
            )
            end -= reserve
            cutoffs[GOOGLE_VERTEX] = cutoffs[STUDIO] = end
        if studio:
            # Both logins are usable. Studio inherits any unused Vertex time;
            # without it Vertex keeps all available time up to the legacy reserve.
            cutoffs[GOOGLE_VERTEX] = now + (end - now) / 2
        return cutoffs

    async def _metered_decide(
        self,
        vendor: DecisionVendor,
        request: DecisionRequest,
        timeout_s: float,
        *,
        note: str = "",
        dispatch: _Dispatch | None = None,
        deadline: float | None = None,
        check_radient: Callable[[], Awaitable[None]] | None = None,
        leg_deadline: float | None = None,
        leg_cutover: Callable[[], Awaitable[bool]] | None = None,
    ) -> DecisionResponse:
        """One leg attempt, with exactly one channel-ledger row for the request(s) it placed.

        ``leg_deadline`` is a per-leg cutoff this service imposes on top of the
        caller's ``deadline``. Without ``leg_cutover`` it is HARD (the Google share):
        the leg's own request timeout shrinks to it too. With ``leg_cutover`` it is
        SOFT (the guardrail native cap): the leg keeps its full ``timeout_s``, and at
        ``leg_deadline`` it is abandoned only if ``leg_cutover()`` says a later leg
        can answer. Either way only OUR cutoff becomes a leg failure. A caller's
        cancel or the outer deadline still propagates unchanged.

        THE ONE ACCOUNTING POINT. Every vendor request this layer places — whichever of
        the five call sites asked — is made by a leg inside this method, so the row is
        written here and nowhere else. ``self._spend_sink`` bound to nothing makes the
        whole method a thin pass-through.

        WHAT RECORDS, AND WHAT DOES NOT (each case has a test):

        * answered -> ``ok`` with the amount the leg stated — its inline ``usage.cost``,
          else the server-reported top-level ``cost`` object Radient's decision route
          sends instead, else unknown (never zero);
        * refused / unusable -> ``failed``, ``ok``-unknown or ``cancelled``-unknown per
          :func:`~local_operator.classification.accounting.failed_record`;
        * cancelled mid-request (the call's ``timeoutMs`` deadline, a dispose, a caller
          cancel) -> ``cancelled`` with no amount: the request may already have been
          billed, and an attempt that is not recorded cannot be counted;
        * NO request placed (no credential, cancelled while still resolving one) -> NO
          row: a row is a claim that a request was made, and the meter says none was;
        * a cache hit never reaches here (the caches are read first), so it records
          nothing.

        Recording in a ``finally``-shaped handler rather than at each caller keeps a
        cancellation from dropping its row: ``CancelledError`` is not an ``Exception``
        and would skip a plain ``except Exception``.
        """

        async def call(seconds: float) -> DecisionResponse:
            if check_radient is not None:
                if isinstance(vendor, (AdvisoryVendor, GeminiDecisionVendor, _HttpDecisionVendor)):
                    return await vendor.decide(
                        request, timeout_s=seconds, check_radient=check_radient
                    )
            return await vendor.decide(request, timeout_s=seconds)

        async def send() -> DecisionResponse:
            if leg_deadline is None:
                return await call(timeout_s)
            cutoff = leg_deadline
            loop = asyncio.get_running_loop()
            # The existing Google messages are kept verbatim; other legs name themselves.
            label = "Google" if isinstance(vendor, GeminiDecisionVendor) else vendor.name
            available = cutoff - loop.time()
            if available <= 0:
                raise _LegDeadlineMiss(f"{label} budget exhausted", kind="unavailable")
            soft = leg_cutover is not None
            # A soft cutoff starts unarmed; the watchdog arms it only once a later
            # leg is known to be usable.
            budget = asyncio.timeout(None) if soft else asyncio.timeout_at(cutoff)

            async def watchdog() -> None:
                assert leg_cutover is not None
                await asyncio.sleep(max(0.0, cutoff - loop.time()))
                if await leg_cutover():
                    logger.info(
                        "classification: %s passed its %.1fs guardrail leg cap with a "
                        "later leg usable; abandoning it",
                        vendor.name,
                        GUARDRAIL_LEG_CAP_S,
                    )
                    # Expire on the next loop cycle. Still inside ``budget`` because
                    # this task is cancelled before the leg leaves it (below).
                    budget.reschedule(loop.time())

            try:
                async with budget:
                    guard = loop.create_task(watchdog()) if soft else None
                    try:
                        # Soft: the leg may outlive the cap, so it keeps the full
                        # remaining timeout. Hard: its own timeout is the cutoff.
                        return await call(timeout_s if soft else available)
                    finally:
                        if guard is not None:
                            guard.cancel()
            except TimeoutError:
                if not budget.expired():
                    raise
                # Only our own cutoff is a leg miss. Outer and caller
                # cancellations still propagate through the meter below.
                if not meter.posts:
                    raise _LegDeadlineMiss(
                        f"{label} preflight deadline", kind="unavailable", attempts=0
                    ) from None
                raise _LegDeadlineMiss(
                    f"{label} fallback deadline" if not soft else f"{label} leg cap",
                    kind="transport",
                    outcome_lost=True,
                ) from None

        # An unpinned Radient suggestion requests no particular model. Prefer
        # the receipt, then the actual answer, not the leg's legacy default.
        def requested_model() -> str:
            if isinstance(vendor, _HttpDecisionVendor):
                return vendor.request_model(request) or ""
            return accounting.model_of(vendor)

        # Even a ledger-less service needs the real send boundary for its
        # breaker. accounting.emit still skips row construction without a sink.
        meter, token = accounting.begin_attempt()
        try:
            meter.deadline = deadline
            if dispatch is not None:
                meter.on_post = dispatch.mark_post
                # External DecisionVendor implementations need not instrument
                # HTTP. For them decide() itself remains the vendor boundary.
                if not isinstance(
                    vendor, (_HttpDecisionVendor, AdvisoryVendor, GeminiDecisionVendor)
                ):
                    dispatch.external = True
            if self._spend_sink is not None and isinstance(vendor, RadientVendor):
                meter.session_id = self._advisory_session_id
                meter.client_request_id = new_correlation_id()
            response = await send()
        except asyncio.CancelledError:
            if meter.posts:
                self._emit(
                    lambda: accounting.interrupted_record(
                        vendor.name,
                        requested_model(),
                        posts=meter.posts,
                        note=note,
                    )
                )
            raise
        except Exception as exc:
            if meter.posts:
                error = exc
                self._emit(
                    lambda: accounting.failed_record(
                        vendor.name,
                        requested_model(),
                        error,
                        posts=meter.posts,
                        note=note,
                    )
                )
            raise
        else:
            if meter.posts:
                self._emit(
                    lambda: accounting.answered_record(
                        response,
                        requested_model=requested_model(),
                        posts=meter.posts,
                        note=note,
                    )
                )
            return response
        finally:
            accounting.end_attempt(token)

    def _fallback_note(self, *, advisory: bool, guardrail: bool = False) -> str:
        """The spend row's routing note, or "" for the ordinary first-leg path.

        Names the FIRST preferred leg the resolution skipped. That is the leg the
        operator would have been billed on had it been available here, so it is the
        one a reconciled row has to mention — naming the answering leg alone would
        present the fallback as the choice (the defect this slice closes). Empty
        when nothing was skipped, which keeps every pre-slice row identical.
        """
        trace = (
            self._routing_trace
            if advisory
            else (self._guardrail_trace if guardrail else self._typed_trace)
        )
        if trace is None or not trace.skipped:
            return ""
        first = trace.skipped[0]
        return f"fallback from {first['vendor']}: {first['reason']}"

    def _emit(self, build: Callable[[], Any]) -> None:
        """Build and hand over one row within the same fail-soft boundary."""
        accounting.emit(self._spend_sink, build)

    async def provider_available(self) -> bool:
        """Whether any leg has a usable credential, without calling anything.

        The wiring asks this inside its budgeted task, before it builds a request, so an
        install with no recommender provider places no decision call and appends no
        block — and the turn waits only as long as this probe takes, bounded
        by ``waitMs``.

        What it costs: the credential resolution the cascade would perform anyway,
        cached on the service after the first call. That resolution is not purely
        local — ``cascade.resolve_vendor`` can refresh an expired Radient OAuth grant
        over the network — which is exactly why the wiring awaits this INSIDE the
        ``waitMs``-bounded task rather than in front of it, and why "no provider" costs
        a probe rather than nothing. What it never does is place a decision call. It is
        deliberately NOT the same question as ``vendor_status``:
        that one is documented to perform no I/O at all and therefore cannot see a
        Radient OAuth session, which is the commonest configured provider here —
        asking it would silently disable the layer for the operator whose login is
        exactly the credential we want.

        Failure is reported as ``True``: a probe that cannot answer must not decide
        that there is nothing to ask.
        """
        if not self.enabled:
            return False
        if self._circuit_open:
            # Nothing will be called this session anyway, but the honest answer here is
            # "a provider exists" — the breaker is our own state, not the operator's
            # configuration, and the caller's warning is about the latter.
            return True
        try:
            # A warm negative probe must not hide a new login from the
            # foreground (which otherwise wouldn't enter the fenced walk).
            stamp = None
            if self._typed_legs == () and GOOGLE_VERTEX in leg_order(self._settings):
                stamp = await asyncio.to_thread(
                    radient_stamp,
                    self._config_dir,
                    deadline=asyncio.get_running_loop().time() + self.timeout_s,
                )
            legs = await self._available_legs(advisory=False, radient_snapshot=stamp)
        except Exception:  # noqa: BLE001 — a probe must never fail a turn
            logger.debug("classification: provider probe failed", exc_info=True)
            return True
        return bool(legs)

    async def _available_legs(
        self,
        *,
        advisory: bool,
        guardrail: bool = False,
        radient_snapshot: RadientStamp | None = None,
        after_probe: Callable[[], Awaitable[None]] | None = None,
    ) -> tuple[DecisionVendor, ...]:
        """Resolve the cascade once per session, keeping the instances.

        Uses :func:`~local_operator.classification.cascade.resolve_vendor_with_trace`
        — the one definition of "first usable leg" plus the skipped rows — and then
        builds the legs AFTER the resolved one, because a leg ahead of it has just
        been proven unusable. Instances are cached, so a leg's credential is
        not needlessly re-probed for the whole route on every message. The
        background route re-probes a native miss before Vertex.
        The trace is kept on the service (:attr:`routing_note`).
        """
        cached = (
            self._legs if advisory else (self._guardrail_legs if guardrail else self._typed_legs)
        )
        cached_stamp = self._guardrail_radient_stamp if guardrail else self._typed_radient_stamp
        order = leg_order(
            self._settings,
            advisory=advisory and not self._structured_circuit_open,
            guardrail=guardrail,
        )
        if advisory and (not cached or cached[0].name != "radient"):
            # Re-prove that all native routes are unavailable on each distinct
            # hint; a new TypeSafe/OpenRouter login also outranks Vertex.
            cached = None
        if (
            not advisory
            and radient_snapshot is not None
            and (not cached or cached[0].name != "radient")
            and radient_snapshot != cached_stamp
        ):
            # A warm foreground miss is only valid for the auth generation
            # that selected it. Also re-prove a memo from an availability
            # probe, which can run without a snapshot.
            cached = None
        if cached == () and self._auth_store is not None and GOOGLE_VERTEX in order:
            # A bound session can recover local ownership without a DB write.
            cached = None
        if cached and isinstance(cached[0], GeminiDecisionVendor):
            # Token freshness and mesh ownership can change with no DB/WAL
            # write. Revalidate a warm selection even on the availability probe.
            if not await cached[0].credential(self._config_dir):
                cached = None
                self._vendor_name = None
        if cached is not None:
            return cached
        resolution = await resolve_vendor_with_trace(
            self._config_dir,
            self._settings,
            client=self._client(),
            order=order,
            auth_store=self._auth_store,
            session_id=self._advisory_session_id,
            after_probe=after_probe,
        )
        # Record the trace even when nothing resolved: the next re-resolution starts
        # from ``_legs is None`` anyway, and keeping the skipped rows here lets the
        # caller's diagnostics explain WHY no leg was available.
        if advisory:
            self._routing_trace = resolution
        elif guardrail:
            self._guardrail_trace = resolution
        else:
            self._typed_trace = resolution
        note = (
            self.routing_note
            if advisory
            else self._fallback_note(advisory=False, guardrail=guardrail)
        )
        if note:
            # ONE LINE PER RESOLUTION, and that is the point: the recommendation and
            # the spend row carry the downgrade, but this is the surface an operator
            # reads without inspecting either — the silent fall-through this slice
            # exists to remove must be visible here too.
            logger.info("classification: %s", note)
        first = resolution.vendor
        legs: tuple[DecisionVendor, ...] = ()
        if first is not None:
            self._vendor_name = self._vendor_name or first.name
            if isinstance(first, AdvisoryVendor):
                # Flash-Lite shares the Vertex billing identity, never the
                # native memo. A native refusal isn't "no native provider".
                legs = (first,)
            else:
                order = leg_order(self._settings, guardrail=guardrail)
                start = order.index(first.name)
                self._vendors[first.name] = first
                legs = tuple(self._vendor_for(name) for name in order[start:])
        if advisory:
            self._legs = legs
            if legs and not isinstance(first, AdvisoryVendor):
                self._typed_legs, self._typed_trace = legs, resolution
                self._typed_radient_stamp = radient_snapshot
        elif guardrail:
            self._guardrail_legs = legs
            self._guardrail_radient_stamp = radient_snapshot
        else:
            self._typed_legs = legs
            self._typed_radient_stamp = radient_snapshot
        return legs

    def _client(self) -> httpx.AsyncClient:
        """The session's keep-alive HTTP client, created on first use.

        One client for the session, not one per call: a connection plus TLS
        handshake is 50-150 ms, and this path runs before the turn's first token.
        The pool is deliberately small (a decision call is at most one request per
        user message) and the per-request timeout is still passed by each leg, so
        a settings change cannot leave a stale deadline on the client.
        """
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s),
                limits=httpx.Limits(
                    max_connections=4, max_keepalive_connections=2, keepalive_expiry=30.0
                ),
            )
        return self._http

    async def aclose(self) -> None:
        """Release the session's client and abandon whatever it still has in flight.

        The credential and roster memos are dropped with it, so the service is
        usable again afterwards (a fresh client is created on the next call) —
        which is what makes this safe to call from a teardown path that may run
        before a later message, rather than only at process exit.

        IN-FLIGHT FIRST, and that is the whole reason this is not just a client
        close: the session's wait is 50 ms against a ~250 ms answer, so a session
        disposed right after a message ALWAYS has one attempt running. Closing the
        keep-alive client under it failed that attempt with a transport error — a
        warning with a traceback, from a call whose answer nobody could use any
        more (review round 2, MINOR 2). Cancelling it first is the honest outcome:
        the work belonged to a session that is ending. ``gather(...,
        return_exceptions=True)`` because a cancelled attempt may finish with
        ``CancelledError`` rather than returning, and because teardown must never
        fail on the failure of the thing it is tearing down.
        """
        pending = [task for task in self._inflight.values() if not task.done()]
        for task in pending:
            # ``_recommend`` shields the attempt so a JOINER's cancellation cannot
            # kill a call other callers are waiting for. This is not a joiner: the
            # session is going away, so the attempt itself is what has to stop.
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._inflight.clear()
        client, self._http = self._http, None
        if client is not None:
            await client.aclose()
        self._vendors.clear()
        self._legs = None
        self._routing_trace = None
        self._typed_legs = None
        self._typed_trace = None
        self._typed_radient_stamp = None
        self._guardrail_legs = None
        self._guardrail_trace = None
        self._guardrail_radient_stamp = None
        self._vendor_name = None

    def warm_up(self) -> None:
        """Build the keep-alive client NOW, so a session's first message does not.

        WHAT IT COSTS AND WHAT IT BUYS, measured (``scripts/classification_latency_probe.py
        --clients-only``, a fresh process per run, five constructions each): **tens of
        milliseconds for the first ``httpx.AsyncClient``, then 3-6 ms each** — 19.4 /
        23.0 / 36.0 ms in three quiet runs here and 27.0 / 81.3 / 42.0 ms in three on a
        loaded machine, which is the spread to expect, because the SSL context it builds
        dominates and the host is shared. It is built synchronously, before the call
        reaches its first await, so no wait budget can bound it; ``--prewarm`` pays it at
        session build.

        AN HONEST LIMIT ON THE CLAIM: paired runs of that probe (three per arm, same
        machine, same roster) put a session's FIRST message at +22 to +32 ms of our own
        time either way — 30.7 ms median without this call, 32.0 ms with it — so the
        prewarm did NOT measurably move the first message here, and an earlier draft of
        this docstring (which attributed the whole first-message cost to the client
        construction, at a 139 ms figure that does not reproduce) was wrong. What this
        does demonstrably is take a known one-off out of the first call and pay it where
        the operator is already waiting on skill discovery. The residual first-message
        cost is the package's own first-call setup — ``build_state`` measures 0.05 ms,
        so it is not the state build either — and the contract records it as open
        rather than explaining it away here.

        NOT a network call and NOT a credential read: this builds the client object
        only, and nothing connects until a request is made, which is what keeps it
        side-effect-free at boot. Enabled-only, so a default install — which never
        builds a service at all — still opens no client and imports nothing.
        """
        if not self.enabled:
            return
        self._client()

    def _vendor_for(self, name: str) -> DecisionVendor:
        """One cached leg instance per name for this session."""
        vendor = self._vendors.get(name)
        if vendor is None:
            vendor = build_vendor(
                name,
                self._config_dir,
                model=model_override(self._settings),
                client=self._client(),
                auth_store=self._auth_store,
                session_id=self._advisory_session_id,
            )
            self._vendors[name] = vendor
        return vendor

    def _record_failure(
        self, kind: str, *, structured: bool = False, guardrail: bool = False
    ) -> None:
        """Count a consecutive failure and open the breaker at the threshold.

        Only transport-class failures ever reach here (the schema path is
        handled separately), which is what keeps a malformed question from
        tripping a breaker that is meant to stop network calls.
        """
        if guardrail:
            self._guardrail_consecutive_failures += 1
            if self._guardrail_consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD:
                self._guardrail_circuit_until = time.monotonic() + GUARDRAIL_CIRCUIT_COOLDOWN_S
                logger.warning(
                    "classification: guardrail circuit breaker opened for %.0fs after %d "
                    "consecutive failures (last: %s)",
                    GUARDRAIL_CIRCUIT_COOLDOWN_S,
                    self._guardrail_consecutive_failures,
                    kind,
                )
            return
        if structured:
            # Structured-provider trouble must not suppress a typed decision,
            # nor a later Radient/native recommendation on a different account.
            self._structured_failures += 1
            if self._structured_failures >= CIRCUIT_FAILURE_THRESHOLD:
                self._structured_circuit_open = True
                self._legs = None
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD and not self._circuit_open:
            self._circuit_open = True
            logger.warning(
                "classification: circuit breaker opened after %d consecutive failures (last: %s)",
                self._consecutive_failures,
                kind,
            )

    def _disable_shape(self, shape: str | None, *, guardrail: bool = False) -> None:
        """Log a schema rejection loudly and stop asking that question this session.

        ``logger.error`` and not ``logger.warning``: this is our bug — a request
        shape the vendor refuses — and §4 is explicit that it must never be
        smoothed over into "try the next vendor". When the body named a question,
        that question id is disabled; when it named none, nothing is disabled and
        the next message will try again (and fail the same way, loudly, which is
        the correct signal for a bug we cannot yet attribute).
        """
        lane_label = "guardrail" if guardrail else "advisory"
        if shape is None:
            logger.error(
                "classification: vendor rejected our %s request shape but named no question; "
                "the next attempt will repeat it",
                lane_label,
            )
            return
        target = self._guardrail_disabled_shapes if guardrail else self._disabled_shapes
        target.add(shape)
        logger.error(
            "classification: vendor rejected %s question %r; disabled for this session",
            lane_label,
            shape,
        )

    def _remember(self, key: str, recommendation: Recommendation) -> None:
        """Insert into the bounded LRU, evicting the oldest entry past the cap."""
        self._cache[key] = recommendation
        self._cache.move_to_end(key)
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)

    def _remember_decision(self, key: str, answer: Answer) -> None:
        """Insert one answered decision question into its own bounded LRU (§8.2)."""
        self._decide_cache[key] = answer
        self._decide_cache.move_to_end(key)
        while len(self._decide_cache) > DECIDE_CACHE_SIZE:
            self._decide_cache.popitem(last=False)

    def _log_decide_cost(
        self, response: DecisionResponse, question_id: str, answer: Answer, latency_s: float
    ) -> None:
        """Record what one :meth:`decide` cost, at INFO, on the vendor's own figures.

        The message path's convention (``session_factory._log_classification_cost``),
        moved into the service because the return value cannot carry it: the
        seam returns an ``Answer``, which has no cost fields, and adding them
        would be a second place the vendor's accounting shape lives. A figure
        the vendor did not send reads ``-``, never a fabricated zero — the
        package's own rule (``DecisionResponse``).
        """
        cost = response.cost_usd
        logger.info(
            "classification: decide vendor=%s model=%s tokens=%s/%s cost=%s latency=%.3fs "
            "question=%s answer=%s",
            response.vendor,
            response.model,
            response.input_tokens if response.input_tokens is not None else "-",
            response.output_tokens if response.output_tokens is not None else "-",
            f"${cost:.6f}" if isinstance(cost, (int, float)) else "-",
            latency_s,
            question_id,
            answer.value,
        )

    def _capped(self, recommendation: Recommendation, cap: int) -> Recommendation:
        """Apply the caller's cap to a cached recommendation.

        Needed because the cache key deliberately excludes the cap (§4's key is
        message + roster): a cached three-resource result served to a caller who
        asked for one must be trimmed, block included, rather than silently
        exceeding the caller's budget.
        """
        limit = max(0, min(cap, max_recommendations(self._settings)))
        if len(recommendation.resources) <= limit:
            return recommendation
        resources = recommendation.resources[:limit]
        return dataclasses.replace(
            recommendation, resources=resources, block=render_block(resources)
        )


__all__ = [
    "CACHE_SIZE",
    "CIRCUIT_FAILURE_THRESHOLD",
    "DECIDE_CACHE_SIZE",
    "DEFAULT_AUTO",
    "DEFAULT_MAX_RECOMMENDATIONS",
    "DEFAULT_TIMEOUT_MS",
    "GUARDRAIL_CIRCUIT_COOLDOWN_S",
    "ClassificationService",
]
