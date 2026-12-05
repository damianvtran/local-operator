"""Editable example USD per million tokens; never infer prices from model substrings."""

import math
import re

COMPONENTS: tuple[str, ...] = (
    "fresh_input",
    "cache_read",
    "cache_write_5m",
    "cache_write_1h",
    "output",
)
TOKENS = (
    "input_tokens",
    "cache_read_tokens",
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "output_tokens",
)
DEFAULT_MODEL = "ca.anthropic.claude-sonnet-5-5"
RATES = {
    DEFAULT_MODEL: (2.20, 0.11, 2.75, 4.40, 11.0),
    **{
        m: (3.0, 0.3, 3.75, 6.0, 15.0)
        for m in (
            "claude-sonnet-4-5-20250929",
            "claude-sonnet-4-6",
            "us.anthropic.claude-sonnet-4-6",
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        )
    },
}


def acceptable_served_models(requested: str) -> set[str]:
    """A Bedrock profile and its exact wire ID identify the same model."""
    match = re.fullmatch(
        r"(?:(?:global|us|eu|ap|ca|jp)\.)?anthropic\.(claude-[a-z0-9._-]+?)(?:-v\d+:\d+)?",
        requested,
    )
    return {requested, match[1]} if match else {requested}


def costs(
    turns: list[dict[str, int]],
    rates: tuple[float, ...],
    *,
    cache_write_ttl_fallback: str | None = None,
) -> dict[str, float]:
    if cache_write_ttl_fallback not in (None, "5m"):
        raise ValueError("unsupported cache write TTL fallback")
    if len(rates) != 5 or any(not math.isfinite(r) or r < 0 for r in rates):
        raise ValueError("five finite nonnegative rates required")
    result = dict.fromkeys(COMPONENTS, 0.0)
    for t in turns:
        if any(type(t[k]) is not int or t[k] < 0 for k in (*TOKENS, "cache_write_tokens")):
            raise ValueError("missing or negative usage")
        split = t[TOKENS[2]] + t[TOKENS[3]]
        if not split and t["cache_write_tokens"] and cache_write_ttl_fallback == "5m":
            # Price a copy: the original receipt must still show its absent split.
            t = {**t, TOKENS[2]: t["cache_write_tokens"]}
        elif t["cache_write_tokens"] != split:
            raise ValueError("cannot price unresolved cache write TTL")
        for component, key, rate in zip(COMPONENTS, TOKENS, rates, strict=True):
            result[component] += t[key] * rate / 1e6
    return result
