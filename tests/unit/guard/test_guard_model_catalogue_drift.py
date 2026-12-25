"""Guard's ``model_id`` allowlist must keep up with the models the product ships.

Guard uploads a ``model_id`` only when it matches a public catalogue entry
(``ingest.canonical_observability_model``): the shipped registry, the reviewed
supplement, or the public models.dev listing already cached for pricing. Anything
else is dropped so the dashboard row reads ``<provider>/unknown`` rather than
echoing a private deployment name, fine-tune id or endpoint. That privacy rule
is deliberate and stays. The failure this file pins is the OTHER direction: a
real, public model the product already knows about being dropped because nobody
extended the allowlist when the model shipped (measured on 2026-12-08: ~9% of
Guard sessions reached the dashboard as ``<provider>/unknown``, led by
``claude-fable-5-1`` and ``claude-fable-5-2``, which together were ~14% of the
operator's 14-day cost).

Two halves:

* regression rows for the ids that were being dropped, and negative rows proving
  the privacy rule did not loosen;
* a DRIFT test that walks the tables the product ships as "known models" and
  fails when one is not accepted, unless it sits in :data:`_NOT_UPLOADED` with a
  reason. The exclusion list is itself checked for staleness, so it can only
  shrink as the catalogue catches up.
"""

from __future__ import annotations

import pytest

from local_operator.guard import activity as act
from local_operator.guard import decisions as gd
from local_operator.guard import ingest
from local_operator.model import defaults, registry


@pytest.fixture(autouse=True)
def _no_models_dev_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep static-catalogue tests hermetic from the host's public listing cache."""

    monkeypatch.setattr(ingest, "_listed_model_ids_by_provider", lambda: {})


@pytest.mark.parametrize(
    "raw",
    [
        # Anthropic ids with no first-party registry row (resolved through the
        # family fallback, so they are known to the product but not enumerable).
        "claude-fable-5-1",
        "claude-fable-5-2",
        # OpenAI ids in the operator's real usage that the registry never got a row for.
        "gpt-6.2-astra",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        # Gemini ids published for AI Studio and Vertex alongside gemini-4-neon.
        "gemini-4-carbon",
        "gemini-4-hydrogen",
    ],
)
def test_public_first_party_model_ids_are_uploaded(raw: str) -> None:
    assert ingest.canonical_observability_model(raw) == raw
    # The upload path, not just the predicate: ``_enriched_trace`` pops the id
    # unless it is canonical, which is exactly where the dashboard lost it.
    assert ingest._enriched_trace({"provider": "anthropic", "model_id": raw})["model_id"] == raw


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        # An aggregator namespaces what it routes; the catalogue id is the same model.
        ("openai/gpt-6.2-sol", "gpt-6.2-sol"),
        ("openai/gpt-6.1-terra", "gpt-6.1-terra"),
        ("moonshotai/kimi-k3.1-pro", "kimi-k3.1-pro"),
        ("google/gemini-4-carbon", "gemini-4-carbon"),
        # OpenRouter / Radient spell Anthropic versions with a dot; the registry uses a dash.
        ("anthropic/claude-sonnet-5.5", "claude-sonnet-5-5"),
        ("anthropic/claude-opus-5.5", "claude-opus-5-5"),
        ("z-ai/glm-5.4", "glm-5.4"),
        # The literal spelling still wins when the dotted rewrite would differ.
        ("openai/gpt-6.2-astra", "gpt-6.2-astra"),
    ],
)
def test_gateway_namespaced_spellings_resolve_to_the_catalogue_id(raw: str, canonical: str) -> None:
    assert ingest.canonical_observability_model(raw) == canonical
    assert ingest._enriched_trace({"model_id": raw})["model_id"] == canonical


@pytest.mark.parametrize(
    "raw",
    [
        # Custom / fine-tune / deployment / endpoint / path / URL spellings.
        "ft:gpt-6.2-sol:acme::AbC123xyz",
        "openai/ft:gpt-6.2-sol:acme::AbC123xyz",
        "acme-gpt-6.2-sol-prod",
        "gpt-6.2-sol-internal",
        "projects/acme/locations/us/models/gpt-6.2-sol",
        "https://llm.acme.example/v1/gpt-6.2-sol",
        "/etc/passwd",
        "../gpt-6.2-sol",
        "openai/../gpt-6.2-sol",
        "openai/gpt-6.2-sol/extra",
        "gpt-6.2-sol:free",
        "openai/gpt-6.2-sol:free",
        # A vendor namespace that does not own the id is not a catalogue entry.
        "openai/claude-sonnet-5-5",
        "anthropic/gpt-6.2-sol",
        "acme/gpt-6.2-sol",
        "OpenAI/gpt-6.2-sol",
        # Private/unlisted ids remain withheld even though public listing ids are
        # accepted (covered separately below).
        "moonshotai/kimi-k2",
        "global.amazon.ergo-1.0",
        "global.openai.gpt-6.1-terra",
        "mock-test",
        # Non-strings and the empty id.
        "",
        None,
        42,
    ],
)
def test_privacy_rule_did_not_loosen(raw: object) -> None:
    assert ingest.canonical_observability_model(raw) is None
    assert "model_id" not in ingest._enriched_trace({"model_id": raw})


def _uploaded_trace_model(raw: object) -> str | None:
    """The ``model_id`` a session's trace would carry on the wire, via the real producer path.

    Two stages, both real: ``sanitize_trace_enrichment`` is what the recorder runs on a
    session's model before it is stored (a closed GRAMMAR: it drops URLs, paths and
    zero-width junk), and ``build_trace_payload`` is what builds the upload (it applies the
    CATALOGUE gate, ``canonical_observability_model``). Testing only the gate would let a
    regression in either stage hide behind the other.
    """

    record: dict[str, object] = {
        "trace_id": "a" * 32,
        "day": "2026-12-12",
        "workflow_class": act.WORKFLOW_GENERAL,
        "outcome": act.TERMINAL_DONE,
        "spans": [{"span_id": "b" * 32, "kind": "model_call", "offset_ms": 0, "duration_ms": 420}],
    }
    record.update(ingest.sanitize_trace_enrichment({"model_id": raw}))
    payload = ingest.build_trace_payload(
        tenant="ten_catalogue_drift",
        install_id="inst_1",
        collection_rev=1,
        revocation_gen=0,
        ts=1_764_900_000,
        nonce="0" * 32,
        traces=[record],
        observability_enrichment=True,
    )
    return payload["traces"][0].get("model_id")


def _uploaded_decision_model(raw: object) -> str | None:
    """The same, for a ``guard_decision_v1`` row: the other upload site that applies the gate."""

    record: dict[str, object] = {
        "record_id": "1" * 32,
        "schema": gd.DECISION_SCHEMA,
        "day": "2026-12-12",
        "outcome": gd.OUTCOME_BLOCK,
        "rule_class": gd.RULE_CLASS_DANGEROUS_DELETE,
        "tool_class": "shell",
    }
    record.update(ingest.sanitize_decision_metadata({"model_id": raw}))
    payload = ingest.build_payload(
        tenant="ten_catalogue_drift",
        install_id="inst_1",
        collection_rev=1,
        revocation_gen=0,
        families={ingest.FAMILY_DECISIONS: [record]},
        ts=1_764_900_000,
        nonce="0" * 32,
        observability_enrichment=True,
    )
    return payload[ingest.FAMILY_DECISIONS][0].get("model_id")


@pytest.mark.parametrize("raw", ["gpt-6.3-astra", "openai/gpt-6.3-astra"])
def test_gpt_6_3_astra_reaches_the_upload_under_its_vendor_id(raw: str) -> None:
    """``openai/unknown`` was 37% of sessions because this id never left the machine.

    The uploaded spelling is the vendor's own id for BOTH inputs: the dashboard's label
    catalogue is keyed by it, never by the aggregator's ``openai/`` namespaced form.
    """

    assert ingest.canonical_observability_model(raw) == "gpt-6.3-astra"
    assert _uploaded_trace_model(raw) == "gpt-6.3-astra"
    assert _uploaded_decision_model(raw) == "gpt-6.3-astra"


@pytest.mark.parametrize(
    "raw",
    [
        # Sibling ids that merely LOOK like the one we named: no catalogue entry, so
        # naming gpt-6.3-astra must not open the gpt-6.3 family or the astra family.
        "openai/gpt-6.3-sol",
        "gpt-6.3",
        "openai/gpt-6.3",
        "gpt-6.4-astra",
        # Suffixed variants are a different (or private) deployment, not the public id.
        "gpt-6.3-astra-private",
        "openai/gpt-6.3-astra-mini",
        # OpenRouter really lists ``openai/gpt-6.3-astra:batch`` (fetched 2026-12-12); it is a
        # routing variant the catalogue does not name, so it is withheld, not rewritten.
        "gpt-6.3-astra:batch",
        "openai/gpt-6.3-astra:batch",
        # The id under a vendor namespace that does not own it, or under no known vendor.
        "anthropic/gpt-6.3-astra",
        "acme/gpt-6.3-astra",
        "OpenAI/gpt-6.3-astra",
        "GPT-6.3-ASTRA",
        # Fine-tune and path-shaped spellings of the same base model.
        "ft:gpt-6.3-astra:acme::x1",
        "a/b/gpt-6.3-astra",
        "openai/gpt-6.3-astra/extra",
        # An invisible character makes it a different string that renders identically.
        "gpt-6.3-astra\u200b",
        "openai/gpt-6.3-astra\u200b",
        "gpt\u200b-6.3-astra",
    ],
)
def test_gpt_6_3_astra_neighbours_stay_withheld(raw: str) -> None:
    # The catalogue gate alone, so a grammar-stage drop cannot mask a gate regression...
    assert ingest.canonical_observability_model(raw) is None
    # ...and the whole producer path, so a gate-stage drop cannot mask a grammar one.
    assert _uploaded_trace_model(raw) is None
    assert _uploaded_decision_model(raw) is None


def test_public_models_dev_listing_ids_reach_both_upload_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New public models must not wait for a release to stop showing as unknown.

    models.dev is already refreshed on disk for pricing; Guard reads the same
    public projection. Vendor namespaces resolve to their public catalogue ids,
    while aggregator-only ids stay exactly as their public listing spells them.
    Private/unlisted strings still fail closed.
    """

    listed = {
        "anthropic": frozenset({"claude-opus-5-6", "claude-sonnet-5-6"}),
        "mistral": frozenset({"mistral-5-flash"}),
        "openai": frozenset({"gpt-5.4"}),
        "openrouter": frozenset(
            {
                "deepseek/deepseek-v4.1-flash-1214",
                "mistralai/mistral-5-flash",
                "openrouter/auto",
            }
        ),
    }
    monkeypatch.setattr(ingest, "_listed_model_ids_by_provider", lambda: listed)
    cases = {
        "claude-opus-5-6": "claude-opus-5-6",
        "anthropic/claude-opus-5-6": "claude-opus-5-6",
        "anthropic/claude-opus-5.6": "claude-opus-5-6",
        "claude-sonnet-5-6": "claude-sonnet-5-6",
        "mistralai/mistral-5-flash": "mistral-5-flash",
        "gpt-5.4": "gpt-5.4",
        "deepseek/deepseek-v4.1-flash-1214": "deepseek/deepseek-v4.1-flash-1214",
        "openrouter/auto": "openrouter/auto",
    }
    for raw, canonical in cases.items():
        assert ingest.canonical_observability_model(raw) == canonical, raw
        assert _uploaded_trace_model(raw) == canonical, raw
        assert _uploaded_decision_model(raw) == canonical, raw
    # A populated public catalogue does not turn Guard into a free-text channel.
    for raw in (None, "", "Unregistered-Private-Model", "acme/gpt-6.2-sol"):
        assert ingest.canonical_observability_model(raw) is None, raw
        assert _uploaded_trace_model(raw) is None, raw


#: Product-known ids Guard deliberately does NOT upload, each with the reason.
#: An entry whose id is now accepted fails ``test_exclusions_are_not_stale`` so
#: this list only shrinks; adding to it is a reviewed decision, never a way to
#: make the drift test green.
_NOT_UPLOADED: dict[str, str] = {
    "claude-mythos-5": (
        "Only listed by the repo's transcription of the AWS prompt-caching table; no first-party "
        "catalogue (models.dev anthropic / amazon-bedrock) lists it and no session has used it. "
        "Admit once a second source confirms it is generally available."
    ),
    "claude-mythos-5-1": "Same as claude-mythos-5: single-source id, no observed usage.",
    "claude-mythos-5-2": "Same as claude-mythos-5: single-source id, no observed usage.",
}


def _product_known_ids() -> dict[str, str]:
    """``id -> where the product ships it`` for every table that declares a known model."""

    known: dict[str, str] = {}
    for hosting in registry.STATIC_MODEL_HOSTINGS:
        for model_id in registry.static_models(hosting):
            known.setdefault(model_id, f"static_models({hosting!r})")
    for hosting, suggested in defaults.SUGGESTED_MODELS.items():
        known.setdefault(suggested.id, f"SUGGESTED_MODELS[{hosting!r}]")
    for model_id in registry.BEDROCK_1H_CACHE_EXTRA_ANTHROPIC_IDS:
        known.setdefault(model_id, "BEDROCK_1H_CACHE_EXTRA_ANTHROPIC_IDS")
    for model_id in registry.BEDROCK_ANTHROPIC_MODEL_IDS:
        known.setdefault(model_id, "BEDROCK_ANTHROPIC_MODEL_IDS")
    return known


def test_radient_auto_router_alias_is_uploaded() -> None:
    """``auto`` names the Radient gateway's automatic router, not a blank model id.

    The server label catalogue admits ``auto`` and ``radient/auto`` as synthetic
    router ids (guard_label_catalog.go, step 1). Sessions on ``radient/auto``
    select model_id ``auto``; dropping it client-side left them reading
    ``radient/unknown`` (130 of 861 sessions on 2026-12-25).
    """

    assert ingest.canonical_observability_model("auto") == "auto"
    assert _uploaded_trace_model("auto") == "auto"


def test_openrouter_brand_prefixed_slug_resolves_to_vendor_catalogue_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenRouter spells it ``moonshotai/kimi-k3.2-flash``; Kimi ships ``k3.2-flash``."""

    listed = {"moonshotai": frozenset({"k3.2-flash"})}
    monkeypatch.setattr(ingest, "_listed_model_ids_by_provider", lambda: listed)

    raw = "moonshotai/kimi-k3.2-flash"
    assert ingest.canonical_observability_model(raw) == "k3.2-flash"
    assert ingest._enriched_trace({"provider": "openrouter", "model_id": raw}) == {
        "provider": "openrouter",
        "model_id": "k3.2-flash",
    }
    assert _uploaded_trace_model(raw) == "k3.2-flash"
    assert _uploaded_decision_model(raw) == "k3.2-flash"


def test_openrouter_free_variant_strips_to_publicly_listed_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``:free`` is a serving tier of a public OpenRouter model, not a private model id."""

    listed = {
        "moonshotai": frozenset({"k3.2-flash"}),
        "openrouter": frozenset({"minimax/minimax-m3.1-flash", "moonshotai/kimi-k3.2-flash"}),
    }
    monkeypatch.setattr(ingest, "_listed_model_ids_by_provider", lambda: listed)

    raw = "minimax/minimax-m3.1-flash:free"
    assert ingest.canonical_observability_model(raw) == "minimax/minimax-m3.1-flash"
    assert ingest._enriched_trace({"provider": "openrouter", "model_id": raw}) == {
        "provider": "openrouter",
        "model_id": "minimax/minimax-m3.1-flash",
    }
    assert _uploaded_trace_model(raw) == "minimax/minimax-m3.1-flash"
    # A gateway namespace that maps a vendor catalogue still prefers that id.
    assert ingest.canonical_observability_model("moonshotai/kimi-k3.2-flash:free") == "k3.2-flash"


@pytest.mark.parametrize(
    "raw",
    [
        "moonshotai/kimi-not-real",
        "acme/kimi-k3.2-flash",
        "moonshotai/kimi-k3.2-flash/extra",
        "openai/ft:gpt-6.1-sol",
        "openai/ft:foo",
        # Unlisted base models must not launder through the `:free` suffix even
        # when the base id exists in a non-listing table (registry supplement).
        "openai/gpt-6.1-sol:free",
        "acme/minimax-m3.1-flash:free",
        "minimax/moonshotai/kimi-k3.2-flash:free",
    ],
)
def test_public_gateway_variants_keep_privacy_rule(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    listed = {
        "moonshotai": frozenset({"k3.2-flash"}),
        "openrouter": frozenset({"minimax/minimax-m3.1-flash", "moonshotai/kimi-k3.2-flash"}),
    }
    monkeypatch.setattr(ingest, "_listed_model_ids_by_provider", lambda: listed)

    assert ingest.canonical_observability_model(raw) is None
    assert "model_id" not in ingest._enriched_trace({"model_id": raw})
    assert _uploaded_trace_model(raw) is None
    assert _uploaded_decision_model(raw) is None


def test_every_product_known_model_is_uploaded_or_explicitly_excluded() -> None:
    missing = {
        model_id: source
        for model_id, source in _product_known_ids().items()
        if model_id not in _NOT_UPLOADED
        # A hosting-qualified spelling is resolved to its catalogue id, so the
        # check is on what would actually be uploaded, not on the raw string.
        and ingest.canonical_observability_model(model_id) is None
    }
    assert not missing, (
        "the product ships these model ids as known but Guard would drop them "
        "(the dashboard shows <provider>/unknown): add them to "
        "ingest._GUARD_PUBLIC_MODEL_SUPPLEMENT with catalogue evidence, or to "
        f"_NOT_UPLOADED with a reason: {missing}"
    )


def test_exclusions_are_not_stale() -> None:
    known = _product_known_ids()
    not_known = sorted(set(_NOT_UPLOADED) - set(known))
    now_accepted = sorted(
        model_id
        for model_id in _NOT_UPLOADED
        if ingest.canonical_observability_model(model_id) is not None
    )
    assert not not_known, f"exclusions no longer shipped by the product: {not_known}"
    assert not now_accepted, f"exclusions Guard now accepts, remove them: {now_accepted}"


def test_supplement_never_shadows_the_registry() -> None:
    """A supplement row the registry has since learned is dead weight that hides drift."""

    for hosting, ids in ingest._GUARD_PUBLIC_MODEL_SUPPLEMENT.items():
        assert hosting in registry.STATIC_MODEL_HOSTINGS, hosting
        shadowed = sorted(set(ids) & set(registry.static_models(hosting)))
        assert (
            not shadowed
        ), f"{hosting}: the registry now ships {shadowed}; drop the supplement row"
