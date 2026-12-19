"""Unit tests for canonical model-id helpers in ``local_operator.model.ids``."""

from __future__ import annotations

import pytest

from local_operator.model.ids import (
    _strip_gemini_segment,
    gemini_model_version,
    is_gemini_2_5_or_later,
    is_gemini_3_or_later,
    is_gemini_4_or_later,
    is_gemini_model,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("gemini-4-neon", "gemini-4-neon"),
        ("google/gemini-4-hydrogen:nitro", "gemini-4-hydrogen"),
        ("publishers/google/models/gemini-4@001", "gemini-4"),
        ("models/gemini-2.5-pro", "gemini-2.5-pro"),
        ("google/gemini-3.8-flash:floor", "gemini-3.8-flash"),
        ("google/gemini-4-neon@001:nitro", "gemini-4-neon"),
        ("  GOOGLE/Gemini-4-Neon:Thinking  ", "gemini-4-neon"),
        ("openrouter/auto", "auto"),
    ],
)
def test_strip_gemini_segment(raw: str, expected: str) -> None:
    assert _strip_gemini_segment(raw) == expected


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("gemini-4-neon", (4, 0)),
        ("gemini-helium", (4, 0)),
        ("google/gemini-helium:batch", (4, 0)),
        ("publishers/google/models/gemini-helium@default", (4, 0)),
        ("models/gemini-helium", (4, 0)),
        ("gemini-helium-20261218", (4, 0)),
        ("google/gemini-4-hydrogen:nitro", (4, 0)),
        ("publishers/google/models/gemini-4@001", (4, 0)),
        ("gemini-4-neon@default", (4, 0)),
        ("models/gemini-2.5-pro", (2, 5)),
        ("google/gemini-3.8-flash:floor", (3, 8)),
        ("google/gemini-3.1-pro-preview:thinking", (3, 1)),
        ("gemini-10-ultra", (10, 0)),
        ("gemini-2@001", (2, 0)),
        ("gemini-2.5", (2, 5)),
        ("gemini-1.5-pro", (1, 5)),
        # Non-versioned Gemini or non-Gemini families must return None.
        ("gemini-exp-1206", None),
        ("gemini-heliumx", None),
        ("xgemini-helium", None),
        ("gemini", None),
        ("gemma-3-27b", None),
        ("google/gemma-3-27b-it", None),
        ("xgemini-4", None),
        ("my-gemini-proxy", None),
        ("openrouter/auto", None),
        ("radient/auto", None),
        ("claude-sonnet-5", None),
        ("", None),
    ],
)
def test_gemini_model_version(model_id: str, expected: tuple[int, int] | None) -> None:
    assert gemini_model_version(model_id) == expected


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("gemini-4-neon", True),
        ("gemini-2.5-pro", True),
        ("gemini-exp-1206", True),
        ("gemini", True),
        ("gemini.pro", True),
        ("google/gemini-3.1-pro-preview:thinking", True),
        ("publishers/google/models/gemini-4@001", True),
        ("models/gemini-2.0-flash", True),
        ("GOOGLE/GEMINI-4-HYDROGEN:NITRO", True),
        # Negative controls: sibling families, substrings, opaque auto-routers.
        ("gemma-3-27b", False),
        ("google/gemma-3-27b-it", False),
        ("google/gemma-4-31b-it:free", False),
        ("xgemini-4", False),
        ("my-gemini-proxy", False),
        ("openrouter/auto", False),
        ("radient/auto", False),
        ("claude-sonnet-5", False),
        ("anthropic/claude-opus-4-6", False),
        ("", False),
    ],
)
def test_is_gemini_model(model_id: str, expected: bool) -> None:
    assert is_gemini_model(model_id) is expected


@pytest.mark.parametrize(
    ("model_id", "g25", "g3", "g4"),
    [
        ("gemini-1.5-pro", False, False, False),
        ("gemini-2.0-flash", False, False, False),
        ("gemini-2@001", False, False, False),
        ("models/gemini-2.5-pro", True, False, False),
        ("gemini-3-flash", True, True, False),
        ("google/gemini-3.8-flash:floor", True, True, False),
        ("publishers/google/models/gemini-3@002", True, True, False),
        ("gemini-4-neon", True, True, True),
        ("gemini-helium", True, True, True),
        ("google/gemini-helium:batch", True, True, True),
        ("publishers/google/models/gemini-helium@default", True, True, True),
        ("models/gemini-helium", True, True, True),
        ("gemini-helium-20261218", True, True, True),
        ("google/gemini-4-hydrogen:nitro", True, True, True),
        ("publishers/google/models/gemini-4@001", True, True, True),
        ("gemini-10-ultra", True, True, True),
        ("gemini-exp-1206", False, False, False),
        ("gemma-3-27b", False, False, False),
        ("openrouter/auto", False, False, False),
    ],
)
def test_gemini_generation_predicates(model_id: str, g25: bool, g3: bool, g4: bool) -> None:
    assert is_gemini_2_5_or_later(model_id) is g25
    assert is_gemini_3_or_later(model_id) is g3
    assert is_gemini_4_or_later(model_id) is g4
