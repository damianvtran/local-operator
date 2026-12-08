"""Guard's ``model_id`` allowlist must keep up with the models the product ships.

Guard uploads a ``model_id`` only when it matches a reviewed public catalogue
entry (``ingest.canonical_observability_model``); anything else is dropped so the
dashboard row reads ``<provider>/unknown`` rather than echoing a private
deployment name, fine-tune id or endpoint. That privacy rule is deliberate and
stays. The failure this file pins is the OTHER direction: a real, public model
the product itself already knows about being dropped because nobody extended the
allowlist when the model shipped (measured on 2026-12-08: ~9% of Guard sessions
reached the dashboard as ``<provider>/unknown``, led by ``claude-fable-5-1`` and
``claude-fable-5-2``, which together were ~14% of the operator's 14-day cost).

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

from local_operator.guard import ingest
from local_operator.model import defaults, registry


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
        # Ids with no reviewed public catalogue entry, decided per id in the PR.
        "deepseek/deepseek-v4.1-flash",
        "deepseek/deepseek-v4.1-flash-1017",
        "moonshotai/kimi-k2",
        "amazon/ergo-1.0",
        "global.amazon.ergo-1.0",
        "global.openai.gpt-6.1-terra",
        "mock-test",
        # Router aliases name no model at all.
        "auto",
        "openrouter/auto",
        # ``gpt-5.4`` is deliberately uploaded WITHOUT a model id by
        # ``test_guard_q1q4_insights``; the registry has no row for it, so it stays out.
        "gpt-5.4",
        "openai/gpt-5.4",
        # Non-strings and the empty id.
        "",
        None,
        42,
    ],
)
def test_privacy_rule_did_not_loosen(raw: object) -> None:
    assert ingest.canonical_observability_model(raw) is None
    assert "model_id" not in ingest._enriched_trace({"model_id": raw})


#: Product-known ids Guard deliberately does NOT upload, each with the reason.
#: An entry whose id is now accepted fails ``test_exclusions_are_not_stale`` so
#: this list only shrinks; adding to it is a reviewed decision, never a way to
#: make the drift test green.
_NOT_UPLOADED: dict[str, str] = {
    "auto": (
        "Radient's router alias (SUGGESTED_MODELS['radient']). It names no model, so uploading "
        "it would label a session with a word that is not a catalogue entry and says nothing "
        "about the model that actually served it."
    ),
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
