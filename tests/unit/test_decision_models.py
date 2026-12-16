"""Unit tests for canonical Jev 1.13 and multimodal Jev 1.14 decision model IDs."""

from __future__ import annotations

import pytest

from local_operator.decision_models import (
    CANONICAL_DECISIONS_MODEL,
    CANONICAL_MULTIMODAL_DECISIONS_MODEL,
    DECISION_MODEL_ALIASES,
    MULTIMODAL_DECISION_MODEL_ALIASES,
    OPENROUTER_DECISIONS_MODEL,
    OPENROUTER_MULTIMODAL_DECISIONS_MODEL,
    PINNED_DECISIONS_MODEL,
    PINNED_MULTIMODAL_DECISIONS_MODEL,
    PREVIEW_MULTIMODAL_DECISIONS_MODEL,
    canonical_model_id,
)


def test_jev_113_constants_and_aliases_unchanged() -> None:
    assert CANONICAL_DECISIONS_MODEL == "jev-1.13"
    assert PINNED_DECISIONS_MODEL == "jev-1.13.0"
    assert OPENROUTER_DECISIONS_MODEL == "typesafe/jev-1.13"
    assert DECISION_MODEL_ALIASES == frozenset({"jev-1.13", "jev-1.13.0", "typesafe/jev-1.13"})


def test_jev_114_multimodal_constants_and_aliases() -> None:
    assert CANONICAL_MULTIMODAL_DECISIONS_MODEL == "jev-1.14"
    assert PINNED_MULTIMODAL_DECISIONS_MODEL == "jev-1.14.0"
    assert PREVIEW_MULTIMODAL_DECISIONS_MODEL == "jev-preview"
    assert OPENROUTER_MULTIMODAL_DECISIONS_MODEL == "typesafe/jev-1.14"
    assert MULTIMODAL_DECISION_MODEL_ALIASES == frozenset(
        {"jev-1.14", "jev-1.14.0", "jev-preview", "typesafe/jev-1.14"}
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Jev 1.13 family (100% preserved)
        ("jev-1.13", "jev-1.13"),
        ("jev-1.13.0", "jev-1.13"),
        ("typesafe/jev-1.13", "jev-1.13"),
        ("jev-1.13-20260918", "jev-1.13"),
        ("typesafe/jev-1.13-20260918", "jev-1.13"),
        ("  jev-1.13.0  ", "jev-1.13"),
        # Jev 1.14 multimodal System 1 family
        ("jev-1.14", "jev-1.14"),
        ("jev-1.14.0", "jev-1.14"),
        ("jev-preview", "jev-1.14"),
        ("typesafe/jev-1.14", "jev-1.14"),
        ("jev-1.14-20261215", "jev-1.14"),
        ("typesafe/jev-1.14-20261215", "jev-1.14"),
        ("  jev-preview \n", "jev-1.14"),
        # Empty / None
        (None, ""),
        ("", ""),
        # Unknown ids MUST stay untouched (including whitespace)
        ("jev-1.15", "jev-1.15"),
        ("jev-1.14-bad", "jev-1.14-bad"),
        ("jev-1.14-2026121", "jev-1.14-2026121"),
        ("gpt-4.1-mini", "gpt-4.1-mini"),
        ("  custom-model  ", "  custom-model  "),
    ],
)
def test_canonical_model_id_normalizes_jev_113_and_114(raw: str | None, expected: str) -> None:
    assert canonical_model_id(raw) == expected
