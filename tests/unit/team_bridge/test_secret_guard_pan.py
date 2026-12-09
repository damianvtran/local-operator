"""RFC v2 §3.5 / §5 T9 / §6.1: Luhn-validated 13–19 digit PAN guard in Team Bridge."""

from __future__ import annotations

import logging

import pytest

from local_operator.team_bridge.secret_guard import (
    SECRET_DETECTED_CODE,
    credential_classes,
    refuse_secret_in,
)

# Synthetic Luhn-valid test PANs (never live cards; Stripe / standard test vectors).
VISA_16_BARE = "4111111111111111"
VISA_16_SPACED = "4111 1111 1111 1111"
VISA_16_DASHED = "4111-1111-1111-1111"
VISA_13_BARE = "4222222222222"
VISA_19_BARE = "4000000000000000006"
AMEX_15_BARE = "378282246310005"
AMEX_15_SPACED = "3782 822463 10005"
AMEX_15_DASHED = "3782-822463-10005"
MC_16_BARE = "5555555555554444"
MC_16_SPACED = "5555 5555 5555 4444"
MC_2SERIES_DASHED = "2223-0000-4840-0011"
DISCOVER_16_SPACED = "6011 1111 1111 1117"


@pytest.mark.parametrize(
    "sample",
    [
        VISA_16_BARE,
        VISA_16_SPACED,
        VISA_16_DASHED,
        VISA_13_BARE,
        VISA_19_BARE,
        AMEX_15_BARE,
        AMEX_15_SPACED,
        AMEX_15_DASHED,
        MC_16_BARE,
        MC_16_SPACED,
        MC_2SERIES_DASHED,
        DISCOVER_16_SPACED,
        f"Please charge {VISA_16_SPACED} for the cloud invoice.",
        f"Card:{MC_16_BARE}",
    ],
)
def test_secret_guard_refuses_luhn_valid_pans_without_echoing_digits(
    sample: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    classes = credential_classes(sample)
    assert "payment-card-number" in classes

    refusal = refuse_secret_in("channel_post", sample)
    assert refusal is not None
    assert refusal["ok"] is False
    assert refusal["code"] == SECRET_DETECTED_CODE
    assert "payment-card-number" in refusal["classes"]

    # Value-free invariant: matched PAN digits must NEVER appear in refusal or logs.
    digits_only = "".join(ch for ch in sample if ch.isdigit())
    assert digits_only not in refusal["error"]
    assert sample not in refusal["error"]
    assert digits_only not in caplog.text


@pytest.mark.parametrize(
    "benign",
    [
        # Non-Luhn 16-digit Visa-shaped number
        "4111 1111 1111 1112",
        "5555-5555-5555-4445",
        "378282246310006",
        # Too short (< 13 digits)
        "4111 1111 1111",
        # Repeated digits
        "0000 0000 0000 0000",
        "0000000000000000",
        # Phone numbers
        "Call +1-415-555-0199 or 1-800-555-0199",
        "+44 20 7946 0958",
        # Unix-ms timestamps (13 digits starting with 1 -> outside card IINs)
        "event_ts=1733700000000",
        "created_at 1700000000004",
        # UUIDs
        "trace_id=550e8400-e29b-41d4-a716-446655440000",
        # Prefixed order IDs / commit SHAs (word/hyphen boundary rejects)
        "ORD-4111111111111111",
        "commit 4111111111111111abcdef0123456789abcdef",
        # Masked last4 displays used in Team Bridge pills
        "Virtual card Cloud Infra •••• 4242 ($342.00 USD left of $500.00/mo)",
        "Card ending in **** **** **** 4242",
    ],
)
def test_secret_guard_allows_benign_numeric_and_masked_card_strings(benign: str) -> None:
    assert "payment-card-number" not in credential_classes(benign)
    assert refuse_secret_in("channel_post", benign) is None
