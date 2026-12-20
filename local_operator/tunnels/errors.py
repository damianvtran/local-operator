"""Why a connector failure needs a person, as types rather than prose.

`tunnels/api.py` deliberately refuses to echo anything a provider said — a
response body can carry a bearer, a client secret or a connector token — so
every failure it raises carries a fixed literal sentence. That redaction rule
means the *message* cannot be what a caller classifies on: it says "the login
could not be refreshed" for a network fault and for a revoked grant alike,
which is exactly the misdirection that sent a lost network to /login.

The exception class is the signal instead. Each type here answers one question
the supervisor has to get right: can a retry help at all, or does this state
need an act that only the operator can perform? A type per answer keeps the
classification free of substring matching against wording that is free to
change, and keeps it in ONE place (`tunnels/service.classify_failure`) rather
than in each module that happens to raise it.
"""

from __future__ import annotations


class LoginRequired(ValueError):
    """The tunnel's Radient login is unusable; only a re-login can fix it.

    Raised where the credential store has already made that judgement — it is
    the wrapper `tunnels/api.py` puts around
    :class:`~local_operator.providers.auth_store.CredentialInvalidError`, and
    the type `is_terminal_grant_response` earns through it.

    A subclass of ``ValueError`` on purpose: every existing handler on this
    path (`tunnels/cli.py`, `tunnels/service.main`) catches ``ValueError``, and
    none of them should have to learn a new base class to keep working.
    """

    def __init__(
        self,
        *args: object,
        code: str | None = None,
        org_name: str | None = None,
    ) -> None:
        super().__init__(*args)
        self.code = code
        self.org_name = org_name


class LocalPrerequisite(ValueError):
    """A local prerequisite is missing, so no retry can change the outcome.

    Missing or too-old cloudflared, no tunnel configuration on this device, an
    uninstalled mobile relay. The remedy is a local command
    (``lop tunnel install`` / ``lop tunnel create`` / ``lop mobile install``),
    and each of those re-arms a parked connector, so parking is recoverable
    without the operator doing anything beyond the fix they already had to make.
    """


class ReenrolmentRequired(ValueError):
    """The cloud's own answer invalidates this device's enrolment.

    A console-side gateway-port or harness-port change, or a harness the
    console added: the connector must not accept the new shape (see
    ``service.enforce_harness_ports``) and the same command that renews the
    local record — ``lop tunnel connect`` — is what clears the park.
    """


class RecordNotFound(ValueError):
    """The control plane answered 404 for this tunnel under the SELECTED login.

    A type rather than only a status code inside a sentence, because the tunnel
    commands TRANSLATE this one: under an owner-pinned request a 404 usually
    means the enrolled owner account is not the selected login, and the sentence
    that says so is composed where the two can be compared — the stored record's
    ``owner_account_id`` against the selected login's own account
    (``cli._missing_record_message``), because the status code alone cannot tell
    "belongs to another account" from "revoked". Every other status keeps the
    generic fixed literal, and this stays a ``ValueError`` subclass so every
    existing handler on this path keeps working unchanged.
    """


class RequestFailed(ValueError):
    """The control plane answered a non-404 error status; ``status`` carries it.

    The sentence stays the fixed literal every tunnel command already prints
    (provider error bodies are never surfaced — they may echo a bearer), and it
    stays a ``ValueError`` so every existing handler keeps working. The status
    is attached as DATA because the mobile push transport has to report it: the
    push worker's refusal record (``push_worker.EmitRefused``) carries the
    status as the whole of what its one drop line can say after the third try,
    and parsing it back out of a sentence would couple that log to prose.

    ``retry_after`` is the wait, in seconds, Radient asked for — its
    ``Retry-After`` header, or else the edge WAF body's
    ``details.retry_after_seconds`` (radient-infra #138) or its older "retry in
    N seconds" sentence — or ``None`` when it named none. It is a
    NUMBER read out of the answer, never the body itself, so the redaction rule
    above still holds. The connector's poller backs off by it (see
    ``service.transient_poll_delay``): re-asking inside a WAF block only keeps
    the source IP over the limit, and the WAF counts blocked requests too.
    """

    def __init__(self, message: str, *, status: int, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class ClientUpgradeRequired(RequestFailed):
    """A fixed HTTP 426 mapping: retry/login/billing cannot add a capability."""

    def __init__(self) -> None:
        from local_operator.tunnels.upgrade import detail

        super().__init__(detail(), status=426)


class TunnelInactive(ValueError):
    """Radient declined to serve this tunnel, refined to the cause that blocks it.

    Raised by the connector's cold start when `/connect` answers 402/403 or an
    inactive record, AFTER it has read `/billing` (and the tunnel record) to tell
    the four causes apart — see `gateway.TUNNEL_INACTIVE` and its siblings. The
    refinement happens where an async client and the owner-pinned login are
    already open, so the classifier that reads this (`service.classify_failure`,
    which is synchronous and does no I/O) only has to read ``reason`` off the
    chain.

    The sentence stays a fixed literal (never a provider body), and the type stays
    a ``ValueError`` so `service.main`'s existing retrying arm handles it: every
    one of these causes clears from outside this process, so the connector keeps
    its 10-second retry floor rather than parking.
    """

    def __init__(self, reason: str) -> None:
        super().__init__("Radient is not serving this tunnel.")
        self.reason = reason
