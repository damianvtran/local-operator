"""Pricing a turn: usage plus a model label becomes dollars, or ``None``.

This is the ADAPTATION layer over :func:`local_operator.model.configure.cost_for_usage`,
which owns the arithmetic next to the pricing table. What lives here is the part
that is about harness values rather than about prices:

- a model LABEL (``provider/model_id``) rather than a resolved ``ModelInfo``,
  because that is what a session and a job carry;
- ``None`` for "this model has no published price" as distinct from ``0.0`` for
  "this cost nothing", the distinction the band's ``$—`` exists to make;
- an :class:`~local_operator.harness.jobs.AsyncJob` — duck-typed — as an input,
  so a subagent's spend can be read straight off the ledger it is rendered from.

WHY IT IS NOT IN ``local_operator.tui.costs`` ANY MORE. It used to be: the three
functions here are as much the session's business as the TUI's (the frontend
state prices a turn and a job for every viewer), and ``session/frontend_state``
reached in for them at MODULE scope. That single import dragged the whole TUI
package — Textual, the widgets, the theme — into any process that merely built a
frontend state, which includes the runtime child on the far side of a cold
engage, where every imported module sits between the user and a bound session.
It also forced the cycle ``session/protocol.py`` documents: ``tui.costs`` lives
in a package whose ``__init__`` imports ``session.protocol``. ``tui.costs``
re-exports these names, so every existing caller is unchanged.

Nothing here raises. A price is never worth a broken frame.
"""

from __future__ import annotations

from typing import Any, NamedTuple


def _resolve_for_paint(provider: str, model_id: str):
    """The paint-safe resolver, with a background refresh fired on a cold miss.

    One seam so ``turn_cost`` and the per-component loop share the exact
    policy: resolve from the warm memo or registry ONLY (never discovery,
    which is synchronous HTTP), and when the memo has no entry for this
    model, hand the full resolution to a background thread so the NEXT tick
    paints the real number. The refresh is what keeps a memo rollover from
    silently switching the band to the (possibly stale) registry row; the
    paint-only resolution is what keeps the keyboard live while it happens.
    """
    from local_operator.model.configure import (
        refresh_model_info_background,
        resolve_model_info_paint,
    )

    info, memo_hit = resolve_model_info_paint(provider, model_id)
    if not memo_hit:
        # Missed the paint memo: either a model this process never resolved
        # (the registry row may carry no price — exactly the population the
        # discovery legs exist for) or the TTL bucket rolled over mid-session
        # (the registry row carries a price that may be staler than the
        # discovery answer the band showed until that moment). Both want the
        # same thing: the real answer, fetched OFF the loop, landing next
        # tick. The band still shows this tick's honest answer — None when
        # unpriceable, the registry price otherwise — rather than blocking.
        refresh_model_info_background(provider, model_id)
    return info


def turn_cost(model_label: str, usage: Any) -> float | None:
    """What ``usage`` cost on the model named by ``model_label``, or ``None``.

    ``model_label`` is the ``provider/model_id`` spelling that
    :attr:`Session.model_label` produces.

    ``None`` means the price is genuinely unknown — no registry row, no provider
    listing and no aggregator entry could put a number on this model. It is NOT
    the same as ``0.0``, and a caller must not collapse the two: a confident
    ``$0.0000`` on a turn that billed tokens reads as "that was free", which is
    the more expensive lie of the two.

    Resolution for the PAINT path is memo-or-registry only
    (:func:`~local_operator.model.configure.resolve_model_info_paint`): the
    full resolver's discovery legs are synchronous HTTP (measured 418 ms
    warm-disk, 10 s + 3 s worst case for an unlisted model), and this
    function runs on the Textual loop at ``message_end" and on the 1 Hz
    subagent harvest — a blocking miss there is the frozen-keyboard
    regression, not a slow number. A cold miss fires one background refresh
    per model so the following tick prices from the warm memo; ``None" for
    one tick is the same honest degradation the band already renders.
    """
    if usage is None or not model_label:
        return None
    try:
        # A provider-reported dollar amount is authoritative without a table:
        # OpenRouter (and any aggregator that precomputes billing) returns the
        # exact charge it printed, per-routed-provider pricing and reasoning
        # splits included. It must win even when the model has no published price
        # row, because the provider's bill is the fact the table is an estimate of.
        #
        # Coerced and floored through the SAME helper the pricing path uses on
        # the wire values rather than a bare ``float()`` here: a negative or
        # non-numeric amount is malformed provider data and must fall back to the
        # estimate, not render an upside-down credit or degrade the whole turn to
        # unpriceable while a table price exists. (The wire client already drops
        # these to ``None``, but ``turn_cost`` also serves rehydrated mappings.)
        from local_operator.model.configure import cost_for_usage

        provider, _, model_id = model_label.partition("/")
        components = getattr(usage, "cost_components", None)
        if components:
            # A mixed aggregate cannot put a partial receipt in ``usd_cost``:
            # that would make the pricing helper skip estimates for every other
            # call. Price each original call on its serving identity instead.
            total = 0.0
            for component in components:
                component_provider = getattr(component, "provider", None) or provider
                component_model = getattr(component, "model_id", None) or model_id
                reported = _recorded_cost(component)
                if reported is not None:
                    total += reported
                    continue
                info = _resolve_for_paint(component_provider, component_model)
                if not (info.input_price or info.output_price):
                    return None
                total += cost_for_usage(component_provider, info, component)
            return total

        reported = _recorded_cost(usage)
        if reported is not None:
            return reported

        info = _resolve_for_paint(provider, model_id)
        if not (info.input_price or info.output_price):
            return None
        return cost_for_usage(provider, info, usage)
    except Exception:  # noqa: BLE001 — an unpriceable model is not a render error
        return None


def stamp_record_estimate(usage: Any, provider: str, model_id: str) -> Any:
    """Attach the table's price to a wire usage that carries no receipt.

    WHY A RECORD-TIME STAMP RATHER THAN A RENDER-TIME LOOKUP. Every consumer that
    can price a call today (the TUI band, a job row, the session arm's close-out
    ``requests`` row) does so by CALLING BACK into the price table with a model
    label it happens to hold. That answer is never written down, so the one
    durable artefact -- the provider usage on the sealed turn -- says only
    ``usd_cost: null`` on every direct route, which is indistinguishable from
    "nobody priced this". Measured: OSWorld ``t27a-t001`` (route
    ``deepseek/deepseek-flash``) sealed 56 ``message_end`` rows with real token
    counts and no money at all, while the SAME usages priced to $0.026 from the
    table at close-out. ``Usage.estimated_usd_cost`` exists for exactly this
    ("a record-time table estimate is durable money, but NOT a provider
    receipt") and had no writer on the wire path.

    THE BRANCHES BELOW ARE THE WHOLE CONTRACT, so each is deliberate:

    - A provider receipt is left completely alone. OpenRouter bills the request
      itself; an estimate must never shadow or overwrite a real bill.
    - A priced route with no receipt gets ``estimated_usd_cost`` and keeps
      ``usd_cost`` at ``None``, so ``_recorded_cost``/``cost_summary`` can count
      the money while the receipt field still says the provider did not bill it.
    - An UNPRICED route is left untouched -- no field at all. ``0.0`` would read
      as a free call, and "we could not look" must stay distinguishable from
      "this cost nothing"; that distinction is what the budget caps need.
    - A usage whose COUNTERS the provider never stated is left untouched for
      the same reason the unpriced route is: the adapters zero-fill a missing
      counter for display and flag it, so pricing those zeros would stamp a
      confident estimate for tokens nobody measured. See the guard below.

    PAINT-SAFE BY CONSTRUCTION: :func:`turn_cost` resolves from the warm memo or
    the static registry and schedules a background refresh on a miss (the same
    policy the TUI and the runner's evidence pricing use), so this can run on the
    event loop for every usage event without ever blocking on discovery.

    Returns the usage unchanged when nothing can be priced, and never raises: a
    pricing concern must not be able to drop a provider's usage event.
    """
    if usage is None:
        return usage
    try:
        if getattr(usage, "usd_cost", None) is not None:
            return usage
        if getattr(usage, "estimated_usd_cost", None) is not None:
            return usage
        if not provider or not model_id:
            return usage
        # AN UNREPORTED COUNTER IS NOT A ZERO. The wire adapters replace a
        # missing or malformed counter with a display-safe ``0`` and record
        # that they did (``Usage._token_counts_reported``), so the numbers on
        # this usage are placeholders, not measurements: pricing them writes a
        # durable ``estimated_usd_cost`` for tokens nobody stated, and
        # ``_recorded_cost`` then reports it as known money. That is exactly
        # the "we could not look" -> "this cost nothing" collapse the unpriced
        # branch above exists to prevent, arriving by a second route. The
        # evaluation runner's sibling pricer already refuses this shape
        # (``runner/provider_client._usage_from`` returns ``known=False``);
        # this seam must agree with it, or the record and the cap disagree
        # about the same call. ``None`` is left alone: that is a usage no wire
        # adapter built (a manual client's explicit counters), not a flagged
        # one, and the every-adapter-sets-it invariant is what makes the flag
        # authoritative here.
        if getattr(usage, "_token_counts_reported", None) is False:
            return usage
        estimate = turn_cost(f"{provider}/{model_id}", usage)
        if estimate is None:
            return usage
        return usage.model_copy(update={"estimated_usd_cost": estimate})
    except Exception:  # noqa: BLE001 — an unpriceable call is not a stream error
        return usage


def _recorded_cost(usage: Any) -> float | None:
    from local_operator.model.configure import _usage_cost

    receipt = _usage_cost(usage)
    if receipt is not None:
        return receipt
    return _usage_cost({"usd_cost": getattr(usage, "estimated_usd_cost", None)})


def cost_summary(
    components: Any, *, model_label: str = "", recorded_only: bool = False
) -> tuple[float | None, bool]:
    """Known spend and whether any component is unknown; never lose a lower bound.

    Components, not aggregate tokens, own price provenance. A failed or offline
    lookup must not erase already-priced siblings, and an empty ledger must not
    masquerade as a provider-reported zero.
    """
    total: float | None = None
    unknown = False
    for component in components:
        provider = getattr(component, "provider", None)
        model_id = getattr(component, "model_id", None)
        label = f"{provider}/{model_id}" if provider and model_id else model_label
        cost = _recorded_cost(component) if recorded_only else turn_cost(label, component)
        if cost is None:
            unknown = True
        else:
            total = (total or 0.0) + cost
    return total, unknown


def cost_summary_by_basis(
    components: Any, *, model_label: str = "", recorded_only: bool = False
) -> tuple[float | None, bool, dict[str, int]]:
    """Preserve the existing three-part API for basis-only readers."""
    total, unknown, bases, _ = cost_summary_by_funding(
        components, model_label=model_label, recorded_only=recorded_only
    )
    return total, unknown, bases


def cost_summary_by_funding(
    components: Any, *, model_label: str = "", recorded_only: bool = False
) -> tuple[float | None, bool, dict[str, int], dict[str, int]]:
    """Price each component once for both the child total and payment split.

    Legacy/foreign bases stay unknown, not inferred from today's login. Round
    after accumulating USD per basis so tiny calls do not each gain a micro.
    The final micro residual belongs to the unknown bucket, never to cash.
    """
    from local_operator.session.channel_spend import (
        BASIS_BILLED,
        BASIS_NOT_TRACKED,
        BASIS_VALUES,
        BILLED_SOURCES,
    )

    total: float | None = None
    unknown = False
    amounts = {basis: 0.0 for basis in BASIS_VALUES}
    sources: dict[str, float] = {}
    for component in components:
        provider = getattr(component, "provider", None)
        model_id = getattr(component, "model_id", None)
        label = f"{provider}/{model_id}" if provider and model_id else model_label
        cost = _recorded_cost(component) if recorded_only else turn_cost(label, component)
        if cost is None:
            unknown = True
            continue
        total = (total or 0.0) + cost
        basis = getattr(component, "billing_basis", None)
        amounts[basis if basis in BASIS_VALUES else BASIS_NOT_TRACKED] += cost
        source = getattr(component, "funding", None)
        if basis == BASIS_BILLED and source in BILLED_SOURCES:
            sources[source] = sources.get(source, 0.0) + cost
    micros = {basis: round(value * 1_000_000) for basis, value in amounts.items()}
    micros[BASIS_NOT_TRACKED] += round((total or 0.0) * 1_000_000) - sum(micros.values())
    # A rounding correction must not publish negative unknown spend. Take the
    # micro from the largest bucket when rounded known buckets overshoot.
    if micros[BASIS_NOT_TRACKED] < 0:
        largest = max(micros, key=lambda basis: micros[basis])
        micros[largest] += micros[BASIS_NOT_TRACKED]
        micros[BASIS_NOT_TRACKED] = 0
    # Allocate rounded cumulative differences within billed, so even two
    # half-micro sources reconcile to one micro. Legacy bills keep the rest.
    funding: dict[str, int] = {}
    cumulative = 0.0
    allocated = 0
    for name in BILLED_SOURCES:
        cumulative += sources.get(name, 0.0)
        end = min(micros[BASIS_BILLED], round(cumulative * 1_000_000))
        if end > allocated:
            funding[name] = end - allocated
            allocated = end
    return total, unknown, micros, funding


def job_cost(job: Any, *, default_model_label: str | None = None) -> float | None:
    """What one subagent job's OWN calls have cost, or ``None`` when unpriceable.

    Direct spend only. A row on screen shows :func:`job_subtree_cost`, which adds
    the job's descendants; this stays for callers that want the job alone.

    ``job`` is duck-typed: anything carrying ``usage`` and ``model_label``, which
    in production is an :class:`~local_operator.harness.jobs.AsyncJob`. A job with
    no recorded usage — a ``bash`` job, or a child that has not reported a turn
    yet — returns ``None`` rather than ``0.0``, because "spent nothing" and "has
    not told us yet" are different facts and only one of them is worth a number
    on screen.

    ``default_model_label`` is the PARENT's model, used when the job did not
    record one of its own. That is the common case rather than a fallback: every
    child inherits the parent's spec unless ``run_subagent`` was given a
    ``model_spec`` override, and a child that WAS overridden records its own
    label — so the two together price a mixed-model fan-out correctly.

    MUST NOT BLOCK, and every path it takes is now a warm-memo hit, pure
    arithmetic, or a fire-and-forget background refresh. It is called from
    the Textual event loop (`app.py`'s `_harvest_subagent_costs`, on the 1 Hz
    poll), so anything added here that can wait on I/O freezes the keyboard.
    The paint-safe resolver (:func:`turn_cost`'s seam) is what keeps that
    true on a cold memo: a miss returns the registry row immediately and
    resolves the real price in a thread, so a child on a model this process
    has never priced costs one tick of "unpriceable", not a stalled frame.
    A new caller on the event loop should assume the memo is cold.

    Duck-typed means the two field reads are guarded, not just the pricing. The
    TUI runs against embedder hosts and replayed ledgers whose job objects are
    not ``AsyncJob`` at all, so ``job.usage`` can be a property with real work
    behind it; an exception escaping here takes down the whole band repaint, so
    one unreadable ledger row would cost every other row its number too.
    """
    try:
        usage = getattr(job, "usage", None)
        if usage is None:
            return None
        label = getattr(job, "model_label", None)
    except Exception:  # noqa: BLE001 — an unreadable job is not a render error
        return None
    return turn_cost(label or default_model_label or "", usage)


class SubtreeComponents(NamedTuple):
    """One row's gathered, not yet priced, subtree spend.

    Split from pricing so the two halves can run where each is safe: gathering
    reads the live job manager and must stay on the loop that owns it, pricing is
    pure arithmetic over detached values and may run on the panel's worker thread.
    """

    components: list[Any]
    #: False when the live child branch could not be read, so the figure built
    #: from these components is a lower bound and must be marked as one.
    complete: bool = True


def subtree_components(job: Any) -> SubtreeComponents:
    """Gather what one task row's whole subtree has spent, from the ledger's own rollup.

    ``harness.jobs.job_subtree_components`` is the single definition of "a row's
    subtree" (own calls, settled descendants, the LIVE child manager), shared with
    ``AsyncJobManager.accounting_components`` — this module only prices it. Never
    raises. Must run on the loop that owns the job manager (see that function).
    """
    from local_operator.harness.jobs import job_subtree_summary

    problems: list[str] = []
    try:
        return SubtreeComponents(job_subtree_summary(job, problems=problems), not problems)
    except Exception:  # noqa: BLE001 — the live branch failed; keep the settled part
        problems = []
        try:
            return SubtreeComponents(job_subtree_summary(job, live=False, problems=problems), False)
        except Exception:  # noqa: BLE001
            return SubtreeComponents([], False)


def subtree_cost(
    subtree: SubtreeComponents, *, default_model_label: str | None = None
) -> tuple[float | None, bool]:
    """``(known spend, any part unknown)`` for a gathered subtree.

    Each component is priced at ITS OWN serving identity (a Sonnet child under a
    Radient parent costs Sonnet rates; a provider receipt beats a table estimate),
    through :func:`cost_summary`, so ``None`` still means "no price anywhere" and
    never ``0.0``, and a priced sibling survives an unpriced one as a lower bound.
    ``default_model_label`` only prices a component that carries no identity of
    its own (a child that inherited the parent's spec and recorded none).
    """
    total, unknown = cost_summary(subtree.components, model_label=default_model_label or "")
    return total, unknown or not subtree.complete


def job_subtree_cost(
    job: Any, *, default_model_label: str | None = None
) -> tuple[float | None, bool]:
    """What one task row's whole subtree has spent: ``(cost, lower_bound)``.

    The figure a ROW shows, so that a parent's row and the session footer agree:
    own spend plus every descendant, settled or still running. Same non-blocking
    contract as :func:`job_cost` (paint-safe pricing, no I/O); loop-only for the
    reason :func:`subtree_components` gives.
    """
    return subtree_cost(subtree_components(job), default_model_label=default_model_label)


def carry_floor(prior: float | None, cost: float | None, lower_bound: bool) -> float | None:
    """The figure to store for a row whose subtree is only partly priceable this tick.

    A row's spend only grows, and a price can be briefly unknown (a cold memo
    answers ``None`` for one tick, see :func:`job_cost`). Storing the priced part
    of a lower bound would make the number dip and recover; keeping the larger of
    it and what was already shown does not. ``None`` means "nothing to store".
    """
    if cost is None:
        return None
    if lower_bound and prior is not None:
        return max(prior, cost)
    return cost
