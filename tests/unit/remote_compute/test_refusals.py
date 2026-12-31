"""The refusal tables: every code, the fallback, the 409, and ``Retry-After``.

WHY THESE ARE PURE-FUNCTION TESTS. The client's tests prove the plumbing — a
response becomes one typed error — while these pin the DECISIONS the tables
encode, one row per contract code. A code the contract gains that this build
does not map fails here rather than surfacing to an operator as a generic
failure, so the test is the review of the table rather than a sample of it.
"""

from __future__ import annotations

import datetime
import email.utils

import pytest

from local_operator.remote_compute.errors import (
    ATTESTATION_CODE_PREFIX,
    ERROR_BY_CODE,
    ERROR_BY_STATUS,
    LOGIN_REQUIRED,
    REFUSAL_CODES,
    RETRY_AFTER_MAX_S,
    BillingExhaustedRunning,
    BillingInactive,
    CapacityUnavailable,
    Conflict,
    IdempotencyConflict,
    InsufficientCredit,
    InvalidRequest,
    PreviewNotEnabled,
    RemoteComputeError,
    RemoteComputeRevoked,
    RunBusy,
    RunLimitReached,
    RunNotFound,
    refusal_code,
    refusal_for,
    refusal_message,
    retry_after_seconds,
)
from local_operator.tunnels.errors import LoginRequired

#: Code → the class an operator's remedy is named by, as the contract defines it.
EXPECTED_BY_CODE: dict[str, type[RemoteComputeError] | object] = {
    "preview_not_enabled": PreviewNotEnabled,
    "insufficient_credits": InsufficientCredit,
    "run_limit": RunLimitReached,
    "workload_limit": RunLimitReached,
    "idempotency_conflict": IdempotencyConflict,
    "run_busy": RunBusy,
    "workload_busy": RunBusy,
    "name_claimed": Conflict,
    "not_found": RunNotFound,
    "run_finished": Conflict,
    "revoked": RemoteComputeRevoked,
    "invalid_request": InvalidRequest,
    "invalid_idempotency_key": InvalidRequest,
    "capacity_unavailable": CapacityUnavailable,
    "admission_unavailable": CapacityUnavailable,
    "not_configured": Conflict,
    "credential_lease_unavailable": Conflict,
    "custody_handback_required": Conflict,
    "org_mfa_enrollment_required": LOGIN_REQUIRED,
    "org_mfa_reauth_required": LOGIN_REQUIRED,
    "billing_inactive": BillingInactive,
    "billing_exhausted_running": BillingExhaustedRunning,
    "session_deleting": Conflict,
    "session_running": Conflict,
    "session_terminal": Conflict,
    "cloud_images_unsupported": InvalidRequest,
    "invalid_compute_mode": InvalidRequest,
    "invalid_size": InvalidRequest,
    "file_too_large": InvalidRequest,
    "relay_not_ready": CapacityUnavailable,
}


def test_every_contract_code_is_mapped_and_every_mapped_code_is_a_contract_code() -> None:
    """The table and the accepted-body set are the same set, both directions.

    A code accepted from a body but absent from the table would fall through to
    the status (a silent regression); a code in the table but not accepted from a
    body could never fire.
    """
    assert set(ERROR_BY_CODE) == REFUSAL_CODES
    assert set(EXPECTED_BY_CODE) == REFUSAL_CODES


@pytest.mark.parametrize(("code", "expected"), sorted(EXPECTED_BY_CODE.items()))
def test_each_code_maps_to_its_class(code: str, expected: type[Exception] | object) -> None:
    error = refusal_for(409, code=code)
    if expected is LOGIN_REQUIRED:
        assert isinstance(error, LoginRequired)
    else:
        assert type(error) is expected
    # The code is carried on the RemoteComputeError either way, so a surface can
    # be more precise than the class it shares with a sibling code.
    if isinstance(error, RemoteComputeError):
        assert error.code == code
        assert error.status == 409


@pytest.mark.parametrize(
    "code",
    sorted(EXPECTED_BY_CODE),
)
def test_a_coded_refusal_does_not_depend_on_its_status(code: str) -> None:
    """The STATUS cannot change the reading once a code is present (revoked included)."""
    by_conflict = refusal_for(409, code=code)
    by_bad_request = refusal_for(400, code=code)
    assert type(by_conflict) is type(by_bad_request)


def test_a_codeless_refusal_falls_back_to_the_status() -> None:
    """Today's servers send no code; their behaviour is unchanged but for 409."""
    assert isinstance(refusal_for(400), InvalidRequest)
    assert isinstance(refusal_for(402), InsufficientCredit)
    assert isinstance(refusal_for(403), PreviewNotEnabled)
    assert isinstance(refusal_for(404), RunNotFound)
    assert isinstance(refusal_for(503), CapacityUnavailable)
    assert isinstance(refusal_for(401), LoginRequired)


def test_an_unlisted_status_is_the_base_class_and_not_a_guess() -> None:
    error = refusal_for(500)
    assert type(error) is RemoteComputeError
    assert error.status == 500


def test_a_codeless_409_is_generic_rather_than_an_idempotency_conflict() -> None:
    assert type(refusal_for(409)) is Conflict


def test_a_codeless_409_naming_idempotency_is_a_conflict_of_that_kind() -> None:
    message = "This idempotency key was already used with a different request body."
    assert type(refusal_for(409, message=message)) is IdempotencyConflict


@pytest.mark.parametrize(
    "message",
    [
        "You have reached your concurrent run limit.",
        "The workload is busy.",
        "This name is already claimed by another run.",
        "The run has already finished.",
        "idempotency",
    ],
)
def test_a_codeless_409_naming_something_else_stays_generic(message: str) -> None:
    """The message is consulted for ONE reading, and only when it is precise."""
    assert type(refusal_for(409, message=message)) is Conflict


def test_an_attestation_code_is_a_conflict_this_build_cannot_remedy() -> None:
    error = refusal_for(409, code=ATTESTATION_CODE_PREFIX + "nonce")
    assert type(error) is Conflict
    assert isinstance(error, RemoteComputeError)
    assert error.code == ATTESTATION_CODE_PREFIX + "nonce"


def test_an_unknown_code_is_ignored_and_the_status_answers() -> None:
    assert type(refusal_for(403, code="some_future_code")) is PreviewNotEnabled


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"code": "run_limit"}, "run_limit"),
        ({"error": {"code": "run_busy"}}, "run_busy"),
        ({"detail": {"code": "not_found"}}, "not_found"),
        ({"code": "attestation_image"}, "attestation_image"),
        ({"code": "not_a_code"}, None),
        ({"code": ""}, None),
        ({"code": 7}, None),
        ({"error": "plain text"}, None),
        ({"msg": "no code here"}, None),
        (None, None),
        ([], None),
        ("body", None),
    ],
)
def test_only_a_contract_code_is_read_out_of_a_body(body: object, expected: str | None) -> None:
    """A body can carry one enum member into an error, and nothing else."""
    assert refusal_code(body) == expected


@pytest.mark.parametrize(
    "body",
    [
        {"msg": "the sentence"},
        {"message": "the sentence"},
        {"error": "the sentence"},
        {"detail": "the sentence"},
        {"msg": ""},
        {"msg": 3},
        {},
        None,
    ],
)
def test_the_disambiguation_sentence_is_read_or_absent(body: object) -> None:
    sentence = refusal_message(body)
    assert sentence is None or sentence == "the sentence"


def test_a_long_message_is_capped_before_it_is_kept() -> None:
    assert refusal_message({"msg": "x" * 5000}) == "x" * 500


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("0", 0.0),
        ("17", 17.0),
        ("17.5", None),
        ("-5", None),
        ("Wed, 21 Oct 2015 07:28:00 GMT", 0.0),
        ("nonsense", None),
    ],
)
def test_retry_after_parsing_that_does_not_need_a_clock(
    value: str | None, expected: float | None
) -> None:
    assert retry_after_seconds(value) == expected


def test_retry_after_as_a_date_is_measured_from_now() -> None:
    now = datetime.datetime(2026, 11, 17, 12, 0, 0, tzinfo=datetime.timezone.utc)
    later = now + datetime.timedelta(seconds=120)
    header = email.utils.format_datetime(later, usegmt=True)
    assert retry_after_seconds(header, now=now) == pytest.approx(120.0, abs=1)


def test_retry_after_in_the_past_is_zero_rather_than_negative() -> None:
    now = datetime.datetime(2026, 11, 17, 12, 0, 0, tzinfo=datetime.timezone.utc)
    earlier = now - datetime.timedelta(hours=1)
    header = email.utils.format_datetime(earlier, usegmt=True)
    assert retry_after_seconds(header, now=now) == 0.0


def test_retry_after_absent_from_the_error_when_the_header_is_absent() -> None:
    plain = refusal_for(503)
    assert isinstance(plain, RemoteComputeError)
    assert plain.retry_after is None
    delayed = refusal_for(503, retry_after=5.0)
    assert isinstance(delayed, RemoteComputeError)
    assert delayed.retry_after == 5.0


def test_the_status_table_names_only_statuses_the_contract_has() -> None:
    """A row for a status the contract never sends would be dead code."""
    assert set(ERROR_BY_STATUS) <= {400, 401, 402, 403, 404, 409, 429, 503}
    assert ERROR_BY_STATUS[409] is Conflict


# ---------------------------------------------------------------------------
# The Retry-After cap: both shapes, one bound, and nothing that can raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # A legal but enormous delta: `int()` handles it, `float(int(...))` would
        # raise OverflowError out of the refusal path, so the cap is applied to
        # the integer.
        ("9" * 400, RETRY_AFTER_MAX_S),
        # Above the cap but an ordinary number: clamped, not raised.
        ("7201", RETRY_AFTER_MAX_S),
        # The largest the server really sends (the hourly bucket) passes through.
        ("3600", 3600.0),
        # An HTTP-date far in the future is the second unbounded branch.
        ("Fri, 31 Dec 9999 23:59:59 GMT", RETRY_AFTER_MAX_S),
        # Negative and non-numeric deltas are not deltas at all.
        ("-5", None),
        ("-99999999999999999999", None),
        ("garbage", None),
        ("1e9", None),
    ],
)
def test_retry_after_is_bounded_and_never_raises(value: str, expected: float | None) -> None:
    assert retry_after_seconds(value) == expected


def test_an_unlisted_status_keeps_the_generic_failure_sentence() -> None:
    """The generic wording is stable: nothing keyed replaces it.

    A status the contract does not name has no code to pick copy by, so its
    sentence is the one logs and tracebacks have always carried. Changing it
    breaks anything scanning them for no user-visible gain.
    """
    error = refusal_for(418)
    assert isinstance(error, RemoteComputeError)
    assert str(error) == "Radient remote-compute request failed (HTTP 418)."


def test_the_retry_after_the_server_really_sends_is_carried_uncapped() -> None:
    """The cap must not clamp a value the server can legitimately send."""
    error = refusal_for(429, retry_after=retry_after_seconds("3600"))
    assert isinstance(error, RemoteComputeError)
    assert error.retry_after == 3600.0


def test_revoked_never_raises_login_required_even_on_401() -> None:
    """P4 brief: `revoked` is a revoked run/session token, never a dead OAuth login."""
    for status in (400, 401, 409):
        err = refusal_for(status, code="revoked")
        assert isinstance(err, RemoteComputeRevoked)
        assert not isinstance(err, LoginRequired)
        assert err.code == "revoked"
        assert err.status == status


def test_unauthenticated_401_without_revoked_code_still_maps_to_login_required() -> None:
    assert isinstance(refusal_for(401), LoginRequired)
    assert isinstance(refusal_for(401, code="not_configured"), LoginRequired)
