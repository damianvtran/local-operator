"""The per-session spend accumulator: one exact number, computed once.

Why this module exists (see ``docs/design-session-spend-ledger.md``): the
session already owned a correct in-memory accumulator, but it was durable only
as a fat, UI-gated checkpoint (7.7% of the real store), so a resumed session
priced ONE restored provider reading and painted it as a FLOOR (``≥``) — a mark
that said "this is a lower bound" for a reason that had nothing to do with the
money. Measured over the operator's store, that one reading is a median 64x
below the session's own turn rows — and, because the store keeps growing, that
factor is a SNAPSHOT of one quantity rather than a constant: the same
measurement read 81.6x on the 2,053-session store the PR's census walked. Both
figures are reproducible with ``scripts/spend_ledger_probe.py --census``, and
the command is the authority rather than either number.

The fix is not a second store: it is this accumulator, made durable as one
small ``session_spend.v1`` transcript row and RECALLED in O(1) instead of
re-derived. Three properties are load-bearing, and each is why the code below
is shaped the way it is:

- **Integer micro-USD.** The sum must be exact, so the accumulator holds
  ``micro`` (USD x 1e6) as an ``int`` — the analytics ledger's own convention
  (``analytics/model.py``: "Integer so the aggregate SUM is exact"). Floats
  would drift over ten thousand accruals, and the drift would be invisible
  because the band rounds.
- **One arithmetic site.** Accruals arrive from the frontend store's per-call
  and turn-end branches and from detached leaf calls, but every addition
  happens in :meth:`SessionSpend.accrue` / :meth:`SessionSpend.adjust`. A
  second addition site is how a turn gets billed twice; see the design's §5.1.
- **Replacement state, never a delta.** The persisted row carries the running
  total, so a reader takes the newest row and never sums the file. Two writers
  therefore cannot double-bill — the same rule the frontend checkpoint already
  states (``session.py``: "The checkpoint is replacement state, never an
  additive delta, so takeover cannot double it").
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.session.channel_spend import (
    BASIS_BILLED,
    BASIS_NOT_TRACKED,
    BASIS_SUBSCRIPTION,
    BILLED_SOURCES,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.session.frontend_state import CostKnowledge
    from local_operator.session.transcript import TranscriptEntry

logger = logging.getLogger(__name__)

#: Transcript custom type carrying the durable accumulator. Deliberately NOT in
#: ``session._PERSISTABLE_CUSTOM_TYPES``: this is bookkeeping about the session
#: and must never enter LLM context.
SESSION_SPEND_CUSTOM_TYPE = "session_spend.v1"

#: Schema version of the record's ``details``. A reader that does not recognise
#: the version degrades to "no record" — never to a confident zero, because zero
#: is the one reading that is certainly false for a session that spent money.
SESSION_SPEND_VERSION = 1

#: Identifies WHICH process wrote a record, so a foreign append to one session
#: directory (the attach invariant in ``transcript.py`` broken) is detectable
#: rather than silently overwriting this process's total.
_BOOT_ID = int(time.time())

#: Cap on NAMED per-identity split entries (design §3.3): a session that walked
#: a hundred models keeps 32 names and folds the rest into ``"other"`` so one
#: record cannot grow without bound. The cap is enforced at accrual, the only
#: writer.
IDENTITY_CAP = 32

#: The overflow bucket's key in :attr:`SessionSpend.by_identity`.
IDENTITY_OTHER = "other"


def writer_stamp() -> str:
    """``"<pid>:<boot-second>"`` for the record's ``writer`` field."""
    return f"{os.getpid()}:{_BOOT_ID}"


def _as_int(value: Any) -> int | None:
    """``value`` as an ``int``, or ``None`` when it is not a plain number.

    ``bool`` is rejected on purpose: ``True`` is an ``int`` in Python, and a
    malformed row must not be able to contribute a silent ``1`` micro-dollar.
    Strings are rejected too — ``json`` writes a number as a number, so a quoted
    one is a malformed row, and coercing it would let a broken writer's
    ``"5"`` read as a confident five micro-dollars.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _identity_of(
    usage: Any, fallback_provider: str = "", fallback_model: str = ""
) -> dict[str, str]:
    """The serving identity for one call, for the record's ``last_identity``.

    The usage's own fields win: the failover layer stamps the model that
    ACTUALLY served onto ``Usage``, and reading the session's selected model
    instead would file a fallback call under the primary it never ran on.
    """
    provider = str(getattr(usage, "provider", "") or fallback_provider or "")
    model_id = str(getattr(usage, "model_id", "") or fallback_model or "")
    identity: dict[str, str] = {}
    if provider:
        identity["provider"] = provider
    if model_id:
        identity["model_id"] = model_id
    return identity


def serving_identity(usage: Any, effective_model: Any = None) -> dict[str, str]:
    """The serving identity for one call, falling back to the session's model.

    ONE rule, used by both the frontend store and the session: the usage's own
    stamp wins, and only an unstamped usage (a primary success, a direct call, a
    rehydrated row) is attributed to the effective model. Two spellings of this
    would put a fallback call's tokens on the primary's rates in one place and
    the right ones in the other.
    """
    return _identity_of(
        usage,
        str(getattr(effective_model, "provider", "") or ""),
        str(getattr(effective_model, "model_id", "") or ""),
    )


def usage_prices_known(usage: Any) -> bool:
    """Whether ``usage`` carries a provider receipt, so pricing cannot change.

    A receipt (``usd_cost``) is the provider's own bill and short-circuits both
    the paint resolver and the full one; a call that has one needs no off-loop
    re-pricing (design §5.2, step 1).
    """
    from local_operator.model.configure import _usage_cost

    return _usage_cost(usage) is not None


def inference_billing_labels(
    provider: str, usd_cost: float | None, *, credential_kind: str | None = None
) -> tuple[str, str]:
    """Payment relationship for one call, using its dispatched credential.

    Local self-hosted providers never carry metered cloud charges or plan
    quotas. Plan-only providers always map to subscription API-equivalent, while
    OAuth credentials map to subscription ONLY for providers whose OAuth grant
    backs a subscription plan (never cloud-SSO/aggregator OAuth like
    ``google-vertex`` or ``radient``). Explicit API keys override the dual-mode
    OpenAI legacy default. Unstamped callers retain historical defaults, and
    subscription amounts stay catalogue equivalents rather than cash receipts.
    """
    from local_operator.providers.registry import (
        LOCAL_BILLING_PROVIDER_IDS,
        PLAN_ONLY_PROVIDER_IDS,
        SUBSCRIPTION_OAUTH_PROVIDER_IDS,
        subscription_login_flavour,
    )

    provider = str(provider or "").strip().lower()
    if provider in LOCAL_BILLING_PROVIDER_IDS:
        return BASIS_NOT_TRACKED, "local"
    if provider in {"test", "noop"}:
        return BASIS_NOT_TRACKED, "none"
    if provider == "openai-compatible" and usd_cost is None:
        return BASIS_NOT_TRACKED, "none"
    plan = (
        provider in PLAN_ONLY_PROVIDER_IDS
        or (credential_kind == "oauth" and provider in SUBSCRIPTION_OAUTH_PROVIDER_IDS)
        or (credential_kind is None and subscription_login_flavour(provider))
    )
    if plan:
        return BASIS_SUBSCRIPTION, "catalogue"
    return BASIS_BILLED, "provider_reported" if usd_cost is not None else "catalogue"


def price_call(provider: str, model_id: str, usage: Any) -> tuple[int, bool]:
    """``(micro-USD, known)`` for ONE provider call, priced at record time.

    Runs on a worker thread and calls the FULL ``resolve_model_info``, not the
    paint-safe one: measured on the operator's store, the paint resolver cannot
    price 6.86% of all rows at all, including 165 calls worth $58.51 in one
    session — 86% of its true cost (design §2.4). The provider's receipt wins
    when present; otherwise the table estimate does.

    The same order and the same pair :func:`analytics.model.price_snapshot`
    uses, and a test prices a fixture both ways and asserts equality: if these
    two drift, the band and ``/analytics`` report the same call differently,
    which is the defect class ``tui/costs.py`` exists to prevent.

    Never raises: an unpriceable call is not an error, and this runs in a task
    whose failure must not reach the turn.
    """
    try:
        from local_operator.model.configure import (
            _usage_cost,
            cost_for_usage,
            resolve_model_info,
        )

        reported = _usage_cost(usage)
        if reported is not None:
            return int(round(reported * 1_000_000)), True
        if not provider or not model_id:
            return 0, False
        info = resolve_model_info(provider, model_id)
        if not (info.input_price or info.output_price):
            return 0, False
        return int(round(cost_for_usage(provider, info, usage) * 1_000_000)), True
    except Exception:  # noqa: BLE001 — an unpriceable call is not an error
        return 0, False


def has_reported_tokens(usage: Any) -> bool:
    """Whether ``usage`` reports any tokens, i.e. the call really happened.

    A rebuild must count a token-carrying but unpriceable call as an UNPRICED
    call (it is evidence the session spent money we cannot name the size of),
    while a call with no tokens at all — an aborted or never-answered request —
    is not spend and contributes nothing to either count.
    """
    # A first-party unknown-tier stamp can only be emitted with a usage
    # receipt. Even an all-zero receipt is a call whose price coverage is
    # unresolved; dropping it on rebuild would turn a partial total into free.
    tier = (
        usage.get("openai_service_tier")
        if isinstance(usage, Mapping)
        else getattr(usage, "openai_service_tier", None)
    )
    if tier == "unknown":
        return True
    for field_name in (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
    ):
        value = (
            usage.get(field_name) if isinstance(usage, Mapping) else getattr(usage, field_name, 0)
        )
        if value:
            return True
    return False


def price_rows(rows: Sequence[Mapping[str, Any]]) -> list[tuple[int, bool]]:
    """Price a whole rebuild's rows in ONE worker-thread hop.

    A single ``asyncio.to_thread`` for the batch rather than one per row: the
    resolver's cold-memo miss is the expensive part and it is per MODEL, not per
    row, so batching keeps the thread-pool traffic proportional to the session
    rather than to its call count, and it is what makes the structural claim
    testable (every price in a rebuild happens on a thread that is not the
    event loop's).

    Module-level and separately importable so a test can wrap it and record
    ``threading.get_ident()`` — the repo's established structural way to assert
    "this ran off the loop" (see ``test_store_maintenance_callbacks_run_off_the
    _event_loop_thread``) rather than a wall-clock bound.
    """
    return [
        price_call(
            str(row.get("provider", "") or ""),
            str(row.get("model_id", "") or ""),
            row,
        )
        for row in rows
    ]


@dataclass
class SessionSpend:
    """The session's own model-turn spend, as one exact recalled number.

    ``micro`` counts only dollars that were actually RECORDED — a provider
    receipt or a table price computed at the call boundary. Calls the resolver
    could not price are counted in ``unpriced_calls`` instead, because "we do
    not know" and "it was free" are different facts and only one of them may be
    painted as a number (design §5.4).
    """

    micro: int = 0
    calls: int = 0
    priced_calls: int = 0
    unpriced_calls: int = 0
    #: True only when the total is missing rows that no longer exist — a
    #: rebuilt sum over a journal carrying a compaction or prune marker. This is
    #: what ``≥`` is allowed to mean after this change, and nothing else.
    floor: bool = False
    #: True when this accumulator came from the one-time rebuild, so the record
    #: it writes is recognisable as reconstructed rather than live-accrued.
    rebuilt: bool = False
    writer: str = ""
    last_identity: dict[str, str] | None = None
    #: Per-IDENTITY split of this accumulator, additive in ``session_spend.v1``:
    #: ``{"<provider>/<model>": {provider, model_id, micro, calls, unpriced}}``.
    #: This is what gives ``/session`` and the UI an inference-by-model split
    #: from the SAME record as the headline (design §3.3), without a second
    #: store. Optional on read: a row written before this field existed simply
    #: has no breakdown, and the surfaces then say "not tracked" while the
    #: total stays exact — the one degradation that never fakes a number.
    #:
    #: Capped at :data:`IDENTITY_CAP` named entries; further identities fold
    #: into an ``"other"`` bucket so a session that walked a hundred models
    #: cannot grow this record without bound. The cap is enforced at ACCRUAL,
    #: which is the only writer, so a resumed record is already capped.
    by_identity: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Per-call prices still eligible for an authoritative correction. In-memory
    #: only: a recalled record is already authoritative, and keeping the map
    #: across a resume would let a correction land against a call that this
    #: process never priced.
    _estimates: dict[int, int | None] = field(default_factory=dict, repr=False)
    #: The by-identity key each accrued call was attributed to, so a later
    #: ``correct`` moves the SAME split entry it moved the total by. In-memory
    #: only, like ``_estimates``: a recalled record is already authoritative.
    _identity_keys: dict[int, str] = field(default_factory=dict, repr=False)
    #: The billing basis each accrued call was labelled with, so a correction
    #: moves the entry's ``bases`` split by the same delta it moves ``micro``
    #: by. In-memory only, like its neighbours.
    _identity_bases: dict[int, tuple[str, str | None]] = field(default_factory=dict, repr=False)
    _next_index: int = field(default=0, repr=False)

    # -- properties -------------------------------------------------------

    @property
    def usd(self) -> float:
        """``micro`` in whole dollars, for the wire fields that stay floats."""
        return self.micro / 1_000_000.0

    @property
    def has_calls(self) -> bool:
        return self.calls > 0

    # -- accrual ----------------------------------------------------------

    def accrue(
        self,
        micro: int | None,
        identity: Mapping[str, Any] | None = None,
        *,
        basis: str | None = None,
        funding: str | None = None,
    ) -> int:
        """Add one provider call. Returns a token for a later correction.

        ``micro is None`` (or a call the caller could not price) counts the call
        as UNPRICED, which is what makes the total an honest lower bound instead
        of a complete-looking sum that silently omitted it.

        ``basis`` is the call's billing basis (PR-3), the same label the
        analytics ledger records for the call; a caller that does not know one
        passes nothing and the bucket stays outside every basis — the wire
        reads that as ``not_tracked`` rather than guessing. Money is what the
        entry's ``bases`` split tracks: an unpriced call states no basis
        because it states no money.
        """
        index = self._next_index
        self._next_index += 1
        self.calls += 1
        value = _as_int(micro) if micro is not None else None
        if value is None:
            self.unpriced_calls += 1
        else:
            self.micro += value
            self.priced_calls += 1
        self._estimates[index] = value
        if identity:
            provider = str(identity.get("provider", "") or "")
            model_id = str(identity.get("model_id", "") or "")
            if provider or model_id:
                self.last_identity = {
                    **({"provider": provider} if provider else {}),
                    **({"model_id": model_id} if model_id else {}),
                }
            if basis != BASIS_BILLED or funding not in BILLED_SOURCES:
                funding = None
            key = self._bump_identity(provider, model_id, value, basis, funding)
            if key is not None:
                self._identity_keys[index] = key
                if basis:
                    # Kept even when the call is UNPRICED: the basis describes
                    # the billing relationship, and a later correction that
                    # prices the call must book the value into the bucket the
                    # call always belonged to rather than dropping it into
                    # not_tracked.
                    self._identity_bases[index] = (basis, funding)
        return index

    def _bump_identity(
        self,
        provider: str,
        model_id: str,
        value: int | None,
        basis: str | None,
        funding: str | None,
    ) -> str | None:
        """Fold ONE call into the by-identity split. Returns its bucket key.

        A call with neither provider nor model is NOT attributed: an
        unattributed call is exactly the remainder ``channel_spend``'s combiner
        states as its own row, and inventing a bucket here would hide that
        difference inside a named identity nobody served.
        """
        if not provider and not model_id:
            return None
        key = f"{provider}/{model_id}" if provider and model_id else (provider or model_id)
        entry = self.by_identity.get(key)
        if entry is None:
            named = sum(1 for name in self.by_identity if name != IDENTITY_OTHER)
            key = key if named < IDENTITY_CAP else IDENTITY_OTHER
            entry = self.by_identity.get(key)
            if entry is None:
                entry = {
                    "provider": "" if key == IDENTITY_OTHER else provider,
                    "model_id": "" if key == IDENTITY_OTHER else model_id,
                    "micro": 0,
                    "calls": 0,
                    "unpriced": 0,
                }
                self.by_identity[key] = entry
        entry["calls"] += 1
        if value is None:
            entry["unpriced"] += 1
        else:
            entry["micro"] += value
            self._move_splits(entry, basis, funding, value)
        return key

    def correct(self, index: int, micro: int | None) -> int:
        """Replace an accrued call's estimate with its authoritative price.

        The one-tick path: the band paints the paint-resolver's answer
        immediately, and this converges it to the price computed off-loop with
        the full resolver (design §5.2). Returns the DELTA the correction moved
        this total by, in micro-USD (0 for a no-op), so a caller can tell how
        much of the accumulator arrived as a re-price rather than as a new call:
        the front end's turn-end remainder measures the turn against the prices
        it already counted, and a correction it cannot see there is billed a
        second time (review R1-1). The delta stays truthy, so
        ``if spend.correct(...)`` keeps meaning "something changed".
        """
        if index not in self._estimates:
            return 0
        previous = self._estimates.pop(index)
        value = _as_int(micro) if micro is not None else None
        self._correct_identity(index, previous, value)
        if value == previous:
            return 0
        if previous is None:
            if value is None:
                return 0
            self.unpriced_calls -= 1
            self.priced_calls += 1
            self.micro += value
            return value
        if value is None:
            self.priced_calls -= 1
            self.unpriced_calls += 1
            self.micro -= previous
            return -previous
        self.micro += value - previous
        return value - previous

    @staticmethod
    def _move_splits(
        entry: dict[str, Any], basis: str | None, funding: str | None, delta: int
    ) -> None:
        # Add both splits lazily, including when a correction is the first
        # price we learn. An unstamped call never acquires a source on replay.
        for field_name, label in (("bases", basis), ("funding", funding)):
            if label:
                split = entry.setdefault(field_name, {})
                split[label] = int(split.get(label, 0)) + delta

    def _correct_identity(self, index: int, previous: int | None, value: int | None) -> None:
        """Move the by-identity split with the total, for ONE correction.

        Without this the split and the headline drift apart the moment a
        re-price lands, and the wire's rows would stop summing to its total —
        the quiet disagreement between the parts and the whole that this whole
        project exists to remove. A no-op when the correction changes nothing
        or the call was unattributed.
        """
        key = self._identity_keys.pop(index, None)
        basis, funding = self._identity_bases.pop(index, (None, None))
        if key is None or previous == value:
            return
        entry = self.by_identity.get(key)
        if entry is None:
            return

        entry["unpriced"] += int(value is None) - int(previous is None)
        delta = (value or 0) - (previous or 0)
        entry["micro"] += delta
        self._move_splits(entry, basis, funding, delta)

    def adjust(self, delta_micro: int) -> bool:
        """Apply a turn-level remainder, which is not a call.

        ``FrontendStateStore`` reconciles a turn once at its end
        (``remainder = max(0, total - current_turn_accrued_cost)``) because the
        aggregate's price is not the sum of its calls' prices. That remainder is
        money, not a provider call, so it must not move ``calls`` — the count is
        what the knowledge state is derived from.
        """
        value = _as_int(delta_micro)
        if not value:
            return False
        self.micro += value
        return True

    # -- knowledge --------------------------------------------------------

    def knowledge(self) -> "CostKnowledge":
        """The ONE derivation of how much this figure is worth trusting.

        The precedence is the analytics panel's own rule, reused rather than
        re-invented: an unpriced call makes the total a lower bound (PARTIAL),
        and a sum over rows a compaction or prune removed can never be whole
        (FLOOR). UNKNOWN takes precedence over both because ``≥ unknown`` is a
        contradiction — a fully-unpriced session renders ``$—`` with no mark.

        UNKNOWN is derived from the MONEY, not from the call counts (review
        R3-1): it means "there is money here we cannot state", which is
        ``micro == 0`` **and** an unpriced call and **no** priced one. Deriving it
        from ``priced_calls == 0`` alone called a session that ADOPTED a store
        mid-turn unknown while its record held $2.00, and hid the figure. A total
        of exactly zero with priced calls is a figure we can state (a free
        model), and a record with money and no counted calls is one we can state
        too — the turn-end remainder this accumulator documents.
        """
        from local_operator.session.frontend_state import CostKnowledge

        if self.micro == 0 and not self.priced_calls:
            # Two shapes, one answer: a call we could not size puts NO money in
            # the accumulator (that is the `$—` state), and an accumulator with no
            # accruals yet knows nothing either — both spell `$—`, and the
            # surfaces distinguish them by `unknown_money` rather than by
            # re-deriving the counts.
            return CostKnowledge.UNKNOWN
        if self.unpriced_calls:
            return CostKnowledge.PARTIAL
        if self.floor:
            return CostKnowledge.FLOOR
        return CostKnowledge.EXACT

    @property
    def unknown_money(self) -> bool:
        """A call happened and left NOTHING we can state in the accumulator.

        The state design §8.2 spells ``$—``: money exists in principle (calls were
        made) but the record cannot state a figure, because nothing was priced.
        Distinct from an empty accumulator (no calls at all), which every surface
        omits rather than calling unknown, and from a known ZERO (calls priced at
        nothing — a free model), which is a figure we can state (QA round 2 Q3).
        """
        return self.micro == 0 and self.calls > 0 and not self.priced_calls

    @property
    def has_money(self) -> bool:
        """Does this record hold a figure at all?

        THE gate for whether a money row exists, on every surface: money is
        ``micro > 0``, never a call count. ``calls == 0`` with money in the
        accumulator is a state this class documents — ``adjust`` says a turn-end
        remainder "is money, not a provider call, so it must not move ``calls``",
        and a store adopted mid-turn records ``micro: 2000000, calls: 0`` (review
        R3-1). Gating on ``calls`` hid that money on both surfaces and let the
        band paint a one-receipt floor ABOVE it (QA round 2, Q3).
        """
        return self.micro > 0

    def published_usd(self) -> float | None:
        """What a surface may PAINT for this record: the figure, or ``None``.

        ``None`` does not mean "no money" — that is a zero total, which the
        band's zero policy drops and which every surface omits. It means "money
        we cannot state", and it exists so the cold seed, the store's publish
        path and the live band reach ONE answer from ONE journal (QA round 1 Q1
        and round 2 Q3 both came from those three disagreeing).
        """
        return None if self.unknown_money else self.usd

    # -- persistence ------------------------------------------------------

    def to_details(self) -> dict[str, Any]:
        """The record's ``details`` payload (see the design's §5.3)."""
        details: dict[str, Any] = {
            "version": SESSION_SPEND_VERSION,
            "micro": int(self.micro),
            "calls": int(self.calls),
            "priced_calls": int(self.priced_calls),
            "unpriced_calls": int(self.unpriced_calls),
            "floor": bool(self.floor),
            "rebuilt": bool(self.rebuilt),
            "writer": self.writer or writer_stamp(),
        }
        if self.last_identity:
            details["last_identity"] = dict(self.last_identity)
        if self.by_identity:
            # Only when non-empty: a row without the key is the documented
            # "no breakdown" state, and writing an empty map would claim the
            # same thing while looking like data.
            details["by_identity"] = {
                str(key): {
                    "provider": str(entry.get("provider", "") or ""),
                    "model_id": str(entry.get("model_id", "") or ""),
                    "micro": int(entry.get("micro", 0) or 0),
                    "calls": int(entry.get("calls", 0) or 0),
                    "unpriced": int(entry.get("unpriced", 0) or 0),
                    **{
                        split: dict(entry[split])
                        for split in ("bases", "funding")
                        if isinstance(entry.get(split), dict) and entry[split]
                    },
                }
                for key, entry in self.by_identity.items()
            }
        return details

    @classmethod
    def from_details(cls, details: Any) -> "SessionSpend | None":
        """Recall a record, or ``None`` when there is nothing trustworthy.

        ``None`` — not an empty accumulator — for a missing, malformed or
        unknown-version row: a caller must be able to tell "no record" from
        "recorded zero", because only the second is a claim about the money.
        """
        if not isinstance(details, Mapping):
            return None
        if _as_int(details.get("version")) != SESSION_SPEND_VERSION:
            return None
        micro = _as_int(details.get("micro", 0))
        calls = _as_int(details.get("calls", 0))
        priced = _as_int(details.get("priced_calls", 0))
        unpriced = _as_int(details.get("unpriced_calls", 0))
        if None in (micro, calls, priced, unpriced):
            return None
        if min(micro, calls, priced, unpriced) < 0:  # type: ignore[arg-type]
            return None
        # Every call is either priced or unpriced; a row that says otherwise is
        # internally inconsistent and is dropped rather than repaired into a
        # number this process would then present as fact.
        if priced + unpriced != calls:  # type: ignore[operator]
            return None
        last_identity = details.get("last_identity")
        return cls(
            micro=micro,  # type: ignore[arg-type]
            calls=calls,  # type: ignore[arg-type]
            priced_calls=priced,  # type: ignore[arg-type]
            unpriced_calls=unpriced,  # type: ignore[arg-type]
            floor=bool(details.get("floor", False)),
            rebuilt=bool(details.get("rebuilt", False)),
            writer=str(details.get("writer", "") or ""),
            last_identity=(
                {str(k): str(v) for k, v in last_identity.items()}
                if isinstance(last_identity, Mapping)
                else None
            ),
            by_identity=_parse_identity_split(details.get("by_identity")),
        )


def _parse_identity_split(raw: Any) -> dict[str, dict[str, Any]]:
    """Parse the optional by-identity split, dropping malformed entries.

    Optional by design (design §3.3): a row written before the field existed
    reads as NO breakdown, which the surfaces render as "inference by model:
    not tracked" beside an exact total. Never as an empty map pretending the
    split was consulted and found empty.
    """
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, entry in raw.items():
        if not isinstance(entry, Mapping):
            continue
        micro = _as_int(entry.get("micro", 0))
        calls = _as_int(entry.get("calls", 0))
        unpriced = _as_int(entry.get("unpriced", 0))
        if micro is None or calls is None or unpriced is None:
            continue
        if min(micro, calls, unpriced) < 0:
            continue
        out[str(key)] = {
            "provider": str(entry.get("provider", "") or ""),
            "model_id": str(entry.get("model_id", "") or ""),
            "micro": micro,
            "calls": calls,
            "unpriced": unpriced,
        }
        bases = entry.get("bases")
        if isinstance(bases, Mapping):
            parsed = {
                str(name): int(amount)
                for name, amount in bases.items()
                if _as_int(amount) is not None and int(amount) > 0
            }
            if parsed:
                out[str(key)]["bases"] = parsed
                funding = entry.get("funding")
                if isinstance(funding, Mapping):
                    amounts = {k: funding[k] for k in BILLED_SOURCES if k in funding}
                    if (
                        amounts
                        and all(type(v) is int and v >= 0 for v in amounts.values())
                        and sum(amounts.values()) <= parsed.get(BASIS_BILLED, 0)
                    ):
                        out[str(key)]["funding"] = amounts
    return out


@dataclass(frozen=True)
class SpendBoundary:
    """A branch owns its writes, never a range on a wall clock.

    Only forks created before writer stamps existed need a time approximation
    for unmarked rows. New writes on those old branches are stamped too.
    """

    session_id: str
    legacy_cut: float | None = None

    def owns(self, ts: float | None, writer: object) -> bool:
        if writer is not None:
            return writer == self.session_id
        return self.legacy_cut is not None and ts is not None and ts > self.legacy_cut

    def owns_entry(self, entry: TranscriptEntry) -> bool:
        return self.owns(entry.ts, entry.payload.get("spend_session_id"))


def spend_boundary(directory: Path) -> SpendBoundary | None:
    """Only real branches have a cut. A replica or move can also say 'fork'."""
    from local_operator.fork import _origin_payload, fork_instant

    origin = _origin_payload(directory)
    if origin is None:
        return None
    if origin.get("spend_session_id") == directory.name:
        return SpendBoundary(directory.name)
    # Only the legacy path needs the validated epoch. In particular, a JSON
    # boolean or an arbitrarily large integer is not proof of a real cut.
    cut = fork_instant(directory)
    return SpendBoundary(directory.name, cut) if cut is not None else None


def owns_total(details: Any, session_id: str, boundary: SpendBoundary | None) -> bool:
    """A legacy fork's *own* later snapshots still included the parent's money.

    Only trust aggregates written under the new rule. Rebuild older forks from
    their local call receipts instead of subtracting an unknown parent total.
    No stamp is needed on an ordinary session or a move of the same history.
    """
    return boundary is None or (
        isinstance(details, dict) and details.get("spend_session_id") == session_id
    )


def recall(transcript: Any) -> SessionSpend | None:
    """The durable accumulator this transcript carries, or ``None``.

    One dict lookup on the index the transcript's constructor already built —
    no scan, no re-parse, no re-price. That O(1) recall is the operator's
    requirement: a number to CONSULT rather than a recount to walk backward
    through.
    """
    if transcript is None:
        return None
    try:
        details = transcript.latest_custom(SESSION_SPEND_CUSTOM_TYPE)
        if getattr(transcript, "spend_boundary", None) is not None and not owns_total(
            details, transcript.directory.name, transcript.spend_boundary
        ):
            return None
    except Exception:  # noqa: BLE001 — a missing index is "no record", not an error
        return None
    return SessionSpend.from_details(details)
