"""Why a remote-compute call failed, as types rather than prose.

SAME REDACTION RULE AS THE TUNNELS CLIENT. A Radient response body can echo a
bearer, an account identifier or a pricing field, so nothing this package raises
carries one: every sentence here is a fixed literal and the only variable part
is the HTTP status. That rule is what makes the CLASS the signal — a 402 and a
503 both read as "the request was not admitted", and only a caller that can tell
the types apart knows whether waiting (capacity) or paying (credit) is the fix.

``LoginRequired`` IS REUSED, NOT RESPELLED. A 401 here and a 401 there mean the
same thing to the operator (log in again), and ``tunnels.errors.LoginRequired``
is already the type every surface on that path knows. A second class with the
same meaning would be the kind of duplicate that gets caught one handler at a
time.
"""

from __future__ import annotations

import datetime
import email.utils

# MODULE-LEVEL, and that is safe: ``tunnels.errors`` is a family of ``ValueError``
# subclasses with no imports of its own, and the shared login type has to be
# constructible here for a coded ``revoked`` refusal. The tunnels PACKAGE is a
# five-line docstring, so this costs an import of two small modules, not a walk
# into the mesh or session layers.
from local_operator.tunnels.errors import LoginRequired


class RemoteComputeError(ValueError):
    """Base for every remote-compute failure that is not a login problem.

    A ``ValueError`` subclass on purpose, exactly as ``tunnels.errors`` is: the
    CLI and every other handler on the Radient path already catch
    ``ValueError``, and none of them should have to learn a new base class to
    keep reporting a failed request.

    EVERY INSTANCE MAY CARRY THE SERVER'S OWN ACCOUNT OF THE REFUSAL, and does
    whenever the client raised it from an HTTP answer: ``code`` is the contract's
    machine code (``run_limit``, ``preview_not_enabled``, …) when that answer
    named one, ``status`` the HTTP status, and ``retry_after`` the parsed
    ``Retry-After`` when the server sent one. They are FIELDS rather than part of
    the sentence because the sentence is an English literal this module owns for
    logs and tracebacks, while a surface with keyed copy needs the code to pick
    the right translated sentence, and a caller that may retry needs the delay as
    a number.

    THE CLASS IS COARSER THAN THE CODE, on purpose (see :data:`ERROR_BY_CODE`):
    the class names the REMEDY — pay, wait, log in, pick a new name — and that is
    the distinction an ``isinstance`` handler can act on without knowing every
    code. A surface that needs to be more precise than the remedy reads ``code``.
    """

    #: The contract's refusal code, when the answer carried one this build knows.
    code: str | None = None
    #: The HTTP status that refused the request, when there was one.
    status: int | None = None
    #: Seconds the server asked the caller to wait, parsed from ``Retry-After``.
    retry_after: float | None = None
    limit: int | None = None

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        retry_after: float | None = None,
        limit: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after = retry_after
        # Structured server limit (e.g. `run_limit`) for `{limit}` copy interpolation.
        self.limit = limit


class InvalidRequest(RemoteComputeError):
    """400 — the server refused the body's shape or a query parameter.

    A LOCAL bug or a contract drift, never something the operator can retype
    their way out of: the message says so rather than asking them to check a
    field, because the client is the one that composed it.
    """


class InsufficientCredit(RemoteComputeError):
    """402 — admission refused for credit, so no retry changes the answer."""


class BillingExhaustedRunning(InsufficientCredit):
    """Mid-run balance exhaustion / wake refusal (`billing_exhausted_running`).

    Subclasses `InsufficientCredit` so existing balance handlers still catch it,
    while UI copy distinguishes pre-start refusal from post-exhaustion sleep.
    """


class BillingInactive(RemoteComputeError):
    """402 ``billing_inactive`` — billing account is non-active/suspended/funding-reversed.

    Kept distinct from :class:`InsufficientCredit` per RFC §5: a top-up does not
    reactivate a suspended billing account; its remedy is `Open Radient billing`,
    not `Add credits` (§7.4 `refusal.billing_inactive`).
    """


class RemoteComputeRevoked(RemoteComputeError):
    """The server refused with code ``revoked`` (run/session/token revoked).

    Distinct from :class:`~local_operator.tunnels.errors.LoginRequired`: on
    Radient Cloud a ``revoked`` answer is a revoked run token or revoked cloud
    session segment, NOT a dead Radient OAuth login — telling the user to
    ``lop login radient`` for a revoked session token sent them through a login
    that could never fix the session.
    """


class PreviewNotEnabled(RemoteComputeError):
    """403 — remote compute is not on this account's preview allowlist yet.

    The server-side preview is admitted per account, so a login the allowlist
    does not carry is refused before any run is composed. It is NOT a login
    problem (401 answers the same status for an expired grant) and not a credit
    problem (402 names that), which is why it gets its own type: the remedy is
    "wait for the preview to reach this account", and no retry or new key
    changes it.
    """


class RunNotFound(RemoteComputeError):
    """404 — no such run under the selected login, or the path is wrong."""


class IdempotencyConflict(RemoteComputeError):
    """409 ``idempotency_conflict`` — the key was already used with a DIFFERENT body.

    Distinct from a replay (same key, same body, same run): a conflict means the
    caller reused a key for new work, and retrying it unchanged can never
    succeed.

    A 409 IS NOT ALWAYS THIS, which is why the class is no longer the 409's only
    answer (see :data:`ERROR_BY_CODE`): the server also refuses a run at its
    concurrent limit, a lease that is still busy, a name another run claimed and
    a run that already finished with 409, and reporting any of those as an
    idempotency conflict told the operator to change a key when the fix was to
    wait or to free a slot.
    """


class RunLimitReached(RemoteComputeError):
    """``run_limit``/``workload_limit`` — the account is at a concurrency limit.

    The remedy is to finish or cancel something and try again; a new key, more
    credit or a re-login changes nothing. The distinction from
    :class:`InsufficientCredit` is the whole point: an account inside its plan
    that is merely busy was being told, via the old status table, that its
    idempotency key had conflicted.

    The CODE says which limit, and both are one class because both are one
    remedy; the copy therefore names a concurrent limit rather than a "run" one.
    """


class RunBusy(RemoteComputeError):
    """``run_busy``/``workload_busy`` — that run or workload is already occupied.

    The server answers 409 while another operation holds the same run or
    workload, so the request may succeed once it is free. Waiting is the remedy;
    retrying immediately is the same request and the same refusal.
    """


class Conflict(RemoteComputeError):
    """A 409 (or a coded conflict) whose precise cause this build cannot name.

    THE GENERIC ARM OF THE 409, kept so an unrecognised conflict is honest: an
    answer that carries no code and no message this build can attribute to one
    cause is reported as a conflict, never as an idempotency problem. ``code``
    still carries whatever the answer did name (``name_claimed``,
    ``run_finished``), so a surface can refine the sentence without a new class.

    It is also the answer for a coded conflict whose remedy is not covered by a
    class of its own: report the conflict, do not invent a remedy for it.
    """


class CapacityUnavailable(RemoteComputeError):
    """503 — capacity or substrate is unavailable; the same call may work later."""


class NetworkMismatch(RemoteComputeError):
    """The run Radient answered with is not the network's run.

    A run is keyed by the network it was submitted through, so a response that
    names ANOTHER network — or names none at all — is not evidence the work
    landed where it was addressed. There is no retry that repairs that: the run
    exists, it is just not this tenant's, and treating it as one would report
    another network's work as this network's receipt.

    A MISSING ``network_id`` IS A MISMATCH, deliberately. The field is in the
    public contract, so its absence is a response this client cannot verify;
    accepting it would mean a build that silently stops checking the tenant.
    """


class RunIdentityMismatch(RemoteComputeError):
    """The run Radient answered with is not the run that was asked for.

    Every read is addressed by id (``GET /runs/:id``, ``POST /runs/:id/cancel``),
    so a body naming another run is a response this client cannot attribute: a
    cached page, a proxy that answered the wrong path, or a server bug. Printing
    it would show a state that belongs to work the operator did not ask about,
    and a cancel would look applied to a run nobody cancelled.

    There is nothing to retry: the id is either the one sent or it is not.

    BOTH IDS ARE CARRIED, as fields rather than only inside the sentence. The
    surface that reports this has keyed copy, so it has to build the sentence
    itself and name both runs; parsing them back out of an English message would
    make the copy a wire format.
    """

    def __init__(self, *, asked_for: str, answered: str) -> None:
        super().__init__(
            f"Radient answered for run {answered!r}, not the run {asked_for!r} that was asked for."
        )
        self.asked_for = asked_for
        self.answered = answered


class InvalidApiOverride(RemoteComputeError):
    """``LOP_REMOTE_COMPUTE_API_URL`` names a base this client will not use.

    The bearer goes to whatever host is named, so the override is held to the
    rules :func:`local_operator.remote_compute.config.resolve_api_url` states
    and an unusable value is a REFUSAL, never a silent fall back to production:
    a run sent to the wrong host is work nobody can account for, and the
    operator set the variable on purpose.
    """


class InvalidIdempotencyKey(RemoteComputeError):
    """A key this client will not put in the header, and WHY, as a code.

    The reason is a machine code rather than a sentence because each reason has
    its own remedy and the copy is keyed, so the wording lives in the locale
    catalogues and the client (which has no locale) only classifies. Refused
    here rather than left to the server: a 400 after submission cannot tell the
    operator which of their keys was wrong.

    ``reason`` is ``empty``, ``too_long`` or ``not_printable``; ``max_bytes`` is
    the contract bound, carried so the surface can name it without importing the
    client's constant into its copy.
    """

    def __init__(self, reason: str, *, max_bytes: int = 0) -> None:
        super().__init__(f"the idempotency key is {reason}")
        self.reason = reason
        self.max_bytes = max_bytes


class UnusableRepo(RemoteComputeError):
    """A directory whose repository cannot be handed to a remote run, and WHY.

    The reason is a machine code rather than a sentence for the same reason
    :class:`InvalidIdempotencyKey`'s is: each reason has its own remedy and its
    own keyed copy, and this module has no locale. ``reason`` is
    ``not_https_remote`` (the origin is not a credential-free ``https://`` URL —
    an ssh or scp-like form needs a key and an agent the container does not
    have), ``unpushed_commit`` (HEAD is on no ``origin`` tracking ref, so the
    container would clone a repository that does not contain the commit) or
    ``no_remote`` (no origin, no commit, or not a repository at all).

    REFUSED LOCALLY RATHER THAN SUBMITTED: a run whose commit the container
    cannot fetch is work that fails minutes later at the far end, with a message
    about a checkout the operator cannot see.
    """

    def __init__(self, reason: str, *, detail: str = "") -> None:
        super().__init__(f"this repository cannot be used for a remote run: {reason}")
        self.reason = reason
        #: The remote URL, branch or path the refusal is about, already scrubbed
        #: of userinfo by :mod:`local_operator.remote_compute.repo`; empty when
        #: there is nothing useful to name.
        self.detail = detail


class UnreadableEnvelope(RemoteComputeError):
    """A success body that looks like an envelope this build cannot parse.

    The envelope's key set is exact (``msg``/``result``/``error``), and a body
    that names ``result`` BESIDE keys outside that set is neither a true envelope
    nor the payload itself. The strict test is kept on purpose — loosening it to
    "carries a ``result``" would truncate any object that grows such a field —
    so the unreadable shape is surfaced as its own failure instead of being
    guessed at.

    It means Radient's response format changed after this build was cut, and the
    remedy is a newer lop, not a retry.
    """


class Unreachable(RemoteComputeError):
    """The request never produced a response (DNS, TLS, timeout, refused).

    Typed rather than left as the raw ``httpx`` error so a caller can report
    "could not reach Radient" without importing the transport's exception tree.

    THE CHAIN IS CUT ON PURPOSE (``raise ... from None`` at the raise site). An
    ``httpx`` transport error carries the REQUEST it failed on, and that request
    carries the ``Authorization`` header — so keeping ``__cause__`` available, as
    this class used to argue for, put a bearer one ``traceback.format_exception``
    away from any log or support paste. The redaction rule at the top of this
    module wins over the debugging convenience: the fault is reported by its
    TYPE in this sentence, and the raw chain is never re-attached.
    """


class ResultsUnavailable(RemoteComputeError):
    """A run's results could not be fetched here, and WHY, as a machine code.

    The reason is a code rather than a sentence for the same reason
    :class:`UnusableRepo`'s is: each reason has its own remedy, its own copy and
    its own wire code, and this module has no locale. The reasons this build
    produces are ``no_results`` and ``no_bundle`` (the run published no such
    artifact), ``download_refused`` (the presigned GET answered a status other
    than 200 — an expired signature is the ordinary cause), ``destination_exists``
    (nothing is extracted over a directory that is already there),
    ``relative_destination`` (a destination must be absolute, because the daemon's
    working directory is not the operator's), ``unreadable_archive`` (the bytes
    are not a gzipped tar) and ``invalid_run_id`` (an id this build will not turn
    into a path component or a git ref).

    ``detail`` names the artifact, path or status the refusal is about, and it is
    never a presigned URL: see :mod:`local_operator.remote_compute.results`.
    """

    def __init__(self, reason: str, *, detail: str = "") -> None:
        super().__init__(f"this run's results could not be fetched: {reason} {detail}".strip())
        self.reason = reason
        self.detail = detail


class UnsafeArchive(RemoteComputeError):
    """A results archive carrying an entry this device will not write, and WHY.

    A REASON CODE, because the answer is a refusal rather than a repair: an
    archive that names an absolute path, escapes the destination, or carries a
    link or a device file is not a results archive this build can extract, and
    the operator's remedy is to report it, not to retype anything. The reasons
    are ``absolute_path``, ``outside_destination``, ``link`` (a symbolic or hard
    link of any kind, in or out of the destination), ``special_file``
    (anything that is neither a regular file nor a directory), ``archive_member_unwritable``
    (the member's own write failed — a name the filesystem refuses, a path through a
    file, a file over a directory, no space) and ``archive_too_large`` (the archive
    would expand past :data:`~local_operator.remote_compute.results.EXPANSION_LIMIT`
    times its compressed size, or carry more members than
    :data:`~local_operator.remote_compute.results.MAX_MEMBERS`).
    """

    def __init__(self, reason: str, *, detail: str = "") -> None:
        super().__init__(
            f"the results archive carries an entry this device will not extract: "
            f"{reason} {detail}".strip()
        )
        self.reason = reason
        self.detail = detail


class ResultsUnreachable(RemoteComputeError):
    """A presigned download that never completed: refused, dropped or timed out.

    A TRANSPORT FAILURE rather than a refusal about the run. Nothing about the run's
    state is wrong and nothing the operator could retype would help: the artifact
    host could not be reached, or the transfer broke mid-body. The remedy is a FRESH
    LISTING — a presigned URL lives minutes and cannot be resumed — which is why this
    is its own class: the results family's refusals are 409s about what the run
    published, while an unreachable artifact host is the far end being unavailable,
    and surfaces answer it 503.

    ``detail`` names the artifact and the transport error's TYPE, never the request:
    a presigned URL is a bearer (see :mod:`local_operator.remote_compute.results`),
    and httpx's own exception carries it, so no chain is kept either.
    """

    def __init__(self, *, detail: str = "") -> None:
        super().__init__(f"the run's results could not be downloaded: {detail}".strip())
        self.detail = detail


class SizeMismatch(RemoteComputeError):
    """A download whose byte count is not the ``size_bytes`` the server advertised.

    BOTH COUNTS ARE FIELDS, not only prose: the surface that reports this names
    them, and parsing numbers back out of an English sentence would make the copy
    a wire format (the same rule :class:`RunIdentityMismatch` follows for its two
    ids). A truncated or padded body is refused rather than extracted: the size
    the artifact listing carries is the one check this device can make on bytes
    it did not produce.
    """

    def __init__(self, *, artifact: str, expected: int, actual: int) -> None:
        super().__init__(
            f"the {artifact} download is {actual} bytes, not the {expected} the server advertised"
        )
        self.artifact = artifact
        self.expected = expected
        self.actual = actual


class BundleApplyFailed(RemoteComputeError):
    """A run's repository bundle could not be applied to a local repository, and WHY.

    A REASON CODE, and the reasons separate the two ends: ``invalid_run_id`` (an
    id that is not one this build will write into a ref name), ``relative_destination``
    (a caller-supplied path must be absolute, because the daemon's working directory
    is not the operator's), ``not_a_directory`` (the target does not exist or is not
    a directory), ``not_a_repository`` (it is not inside a git repository at all),
    ``not_repository_root`` (it is inside one but is not its root, so a fetch there
    would write a ref into a repository the caller did not name), ``bundle_invalid``
    (``git bundle verify`` refused it — most often because the run's base commit is
    not in this clone) and ``fetch_refused`` (git would not create the ref).
    ``detail`` names the ref or the path, and never carries git's own stderr: a fixed
    sentence is what this module's redaction rule allows, and a refusal is reported by
    its reason.
    """

    def __init__(self, reason: str, *, detail: str = "") -> None:
        super().__init__(
            f"the run's repository bundle could not be applied: {reason} {detail}".strip()
        )
        self.reason = reason
        self.detail = detail


#: The refusal codes the server's contract names, as this build knows them.
#:
#: A CLOSED SET, and that is load-bearing twice. It is what
#: :func:`refusal_code` will accept out of a response body — an unknown string is
#: dropped rather than carried into an error or a log — and it is what a test can
#: enumerate so a code the contract gains later fails here instead of falling
#: through to the status table.
REFUSAL_CODES: frozenset[str] = frozenset(
    {
        "preview_not_enabled",
        "insufficient_credits",
        "run_limit",
        "workload_limit",
        "idempotency_conflict",
        "run_busy",
        "workload_busy",
        "name_claimed",
        "not_found",
        "run_finished",
        "revoked",
        "invalid_request",
        "invalid_idempotency_key",
        "capacity_unavailable",
        "admission_unavailable",
        "not_configured",
        "org_mfa_enrollment_required",
        "org_mfa_reauth_required",
        # Radient Cloud `/cloud/*` contract codes (RFC §5). Listed here so
        # `refusal_code` recognises them and surfaces can map `code` to their
        # locked copy key rather than losing the code or reading raw `msg`.
        "billing_inactive",
        "billing_exhausted_running",
        "session_deleting",
        "session_running",
        "session_terminal",
        "cloud_images_unsupported",
        "invalid_compute_mode",
        "invalid_size",
        "relay_not_ready",
        "file_too_large",
        # Radient Cloud credential-lease routes (design §4.4): a 404 carrying
        # this code is the flag-off / feature-not-enabled answer, distinct
        # from a 404 for an unknown or cross-account lease id.
        "credential_lease_unavailable",
        # 409 fence on PUT while a refresh_custody lease is active: the owner
        # must handback before publishing material again.
        "custody_handback_required",
    }
)

#: The prefix every attestation refusal shares (``attestation_*``).
#:
#: A prefix rather than an enumeration: the family is the far end's to extend
#: (nonce, image, measurement, …), and a new member means "this run was not
#: admitted because the machine could not be vouched for", which is one remedy
#: this build already reports. A code that is not in :data:`REFUSAL_CODES` and
#: does not carry this prefix is dropped.
ATTESTATION_CODE_PREFIX = "attestation_"


class _LoginRequiredSentinel:
    """The table's value for "this refusal's type is the SHARED login error".

    A distinct TYPE rather than a marker string, so the tables stay honestly
    typed (``dict[str, type[RemoteComputeError] | _LoginRequiredSentinel]``) and
    a reader cannot pass a stack of strings to a branch that expects a class.
    :data:`~local_operator.tunnels.errors.LoginRequired` itself cannot sit in the
    table because it is deliberately NOT a ``RemoteComputeError``.
    """


#: The single instance :data:`ERROR_BY_CODE` uses for ``revoked``.
LOGIN_REQUIRED = _LoginRequiredSentinel()

#: Code → type: the server's own reason, when the answer carried one.
#:
#: READ BEFORE THE STATUS, ALWAYS. A status is the transport's word for a class
#: of refusals (409 covers four of them), so the status table below is only the
#: fallback for a server that does not send a code yet — the whole point of this
#: table is that a 409 says WHICH 409 it is.
#:
#: WHERE TWO CODES SHARE A CLASS, they share a REMEDY and nothing else: the code
#: still travels on the error, so a surface can be more precise than the class.
#: ``revoked`` maps to the shared login error because the remedy is a re-login,
#: and a second type for "log in again" is exactly the duplicate this package's
#: docstring refuses.
ERROR_BY_CODE: dict[str, type[RemoteComputeError] | _LoginRequiredSentinel] = {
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
    # A key the SERVER calls invalid is a contract disagreement, not a typo: this
    # client checks shape before sending (``check_idempotency_key``), so a key it
    # sent and the server refused is a bug on one of the two sides — the same
    # reading ``InvalidRequest`` already carries.
    "invalid_idempotency_key": InvalidRequest,
    "capacity_unavailable": CapacityUnavailable,
    "admission_unavailable": CapacityUnavailable,
    "not_configured": Conflict,
    # Flag-off answer for the credential-lease routes (design §4.4): the
    # feature is not enabled on this deployment — a configuration answer, so
    # the same class as `not_configured`.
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

#: Status → type, one row per status the public contract names EXCEPT 401,
#: whose type is the shared :class:`~local_operator.tunnels.errors.LoginRequired`
#: and is therefore not a ``RemoteComputeError`` (see ``client._failed``).
#:
#: THE FALLBACK, for a server that sends no code. It is unchanged from before the
#: codes existed so an older server maps exactly as it always did, with ONE
#: exception: 409's row is the generic :class:`Conflict`, because a codeless 409
#: is not evidence of an idempotency problem. :func:`refusal_for` is what
#: recovers the idempotency reading when the message says so.
ERROR_BY_STATUS: dict[int, type[RemoteComputeError]] = {
    400: InvalidRequest,
    402: InsufficientCredit,
    403: PreviewNotEnabled,
    404: RunNotFound,
    409: Conflict,
    429: CapacityUnavailable,
    503: CapacityUnavailable,
}

#: Message fragments that identify an IDEMPOTENCY conflict in a codeless 409.
#:
#: A codeless 409 is ambiguous by construction, and the alternative to this table
#: is telling an operator at their run limit to change a key. So the message is
#: consulted, but ONLY for the one reading that changes the remedy: the phrase
#: must name idempotency AND a reuse/conflict of it, and anything else stays the
#: generic conflict. Matching is case-folded and deliberately narrow — a message
#: this build does not recognise is a conflict it does not name, never a guess.
_IDEMPOTENCY_HINTS: tuple[str, ...] = (
    "idempotency key",
    "idempotency-key",
)
_IDEMPOTENCY_CONFLICT_HINTS: tuple[str, ...] = (
    "already used",
    "already been used",
    "different request",
    "different body",
    "conflict",
)


def _sentence(status: int) -> str:
    """The fixed sentence an error carries; the status is the only variable part.

    THE WORDING IS DELIBERATELY THE GENERIC ONE it has always been: an unlisted
    status says the request failed and nothing more, because this module does not
    know why it did. A refusal the contract names has a CODE and a CLASS for the
    why (see :data:`ERROR_BY_CODE`), and a surface that needs copy picks its key
    from those; the sentence here reaches logs and tracebacks, where changing it
    is a needless churn for anything scanning them.
    """
    return f"Radient remote-compute request failed (HTTP {status})."


def refusal_code(body: object) -> str | None:
    """The refusal code in a response body, or ``None`` when there is none here.

    THE ONLY PLACE A BODY IS READ FOR AN ERROR, and it reads a CLOSED set of
    strings: the field is looked for at the envelope's own level, inside an
    ``error`` object and inside a ``detail`` object (the three shapes a refusal
    envelope has been seen in), and a value outside :data:`REFUSAL_CODES` that
    does not carry :data:`ATTESTATION_CODE_PREFIX` is DROPPED. So a body cannot
    smuggle prose, an account id or a token into a log through this door — what
    comes out is one enum member or nothing.
    """
    if not isinstance(body, dict):
        return None
    for candidate in _code_candidates(body):
        if candidate in REFUSAL_CODES or candidate.startswith(ATTESTATION_CODE_PREFIX):
            return candidate
    return None


def _code_candidates(body: dict[str, object]) -> list[str]:
    """Every plausible ``code`` string in a refusal body, in reading order."""
    values: list[str] = []
    candidates = (
        body.get("code"),
        _nested_code(body.get("error")),
        _nested_code(body.get("detail")),
    )
    for value in candidates:
        if isinstance(value, str) and value:
            values.append(value)
    return values


def _nested_code(container: object) -> object:
    """``container["code"]`` when ``container`` is an object, else ``None``."""
    return container.get("code") if isinstance(container, dict) else None


def refusal_message(body: object) -> str | None:
    """The server's own sentence for a refusal, or ``None``.

    USED FOR DISAMBIGUATION ONLY, never reported: the 409 fallback needs to know
    whether a codeless conflict names idempotency. Capped so a pathological body
    cannot turn into a large string here, and never stored on the error.
    """
    if not isinstance(body, dict):
        return None
    for key in ("msg", "message", "detail", "error"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value[:500]
    return None


#: The largest ``Retry-After`` this client will honour, in seconds.
#:
#: NO SERVER-SIDE BOUND IS DOCUMENTED, so this is not sized from a distribution
#: of observed headers: ``agent-server``'s ``docs/REMOTE_COMPUTE_CLIENT.md``
#: mentions retries ("retry shortly", `lop remote retry`) and never names a
#: value. The bound that IS sent is the middlewares' token-bucket refill
#: interval (``retryAfterSeconds`` in ``agent_write_ratelimit.go`` and
#: ``artifact_read_ratelimit.go``, mirrored into ``Retry-After`` by
#: ``bridge_limiter.go``), and the largest bucket configured there is the hourly
#: write limiter, whose own tests assert ``Retry-After: 3600``. Twice that is the
#: cap below: every value the server really sends passes through unclamped, while
#: a corrupt or hostile header — a 400-digit delta, a date in the year 9999 — is
#: bounded at a delay a surface can act on instead of one it cannot.
RETRY_AFTER_MAX_S = 7200.0


def retry_after_seconds(value: str | None, *, now: datetime.datetime | None = None) -> float | None:
    """``Retry-After`` as seconds from now, or ``None`` when it is not usable.

    THE HEADER HAS TWO LEGAL SHAPES — delta-seconds (``120``) and an HTTP-date
    (``Wed, 21 Oct 2015 07:28:00 GMT``) — and both are parsed here so a caller
    never has to know which one the server chose. A date is converted against
    ``now`` (UTC when it carries no offset); a date in the past is ``0.0`` rather
    than a negative delay, because "negative seconds from now" is a number no
    caller can sleep on. Anything unparsable is ``None``: an unreadable header is
    the absence of a hint, not a zero-second one.

    BOTH BRANCHES ARE CAPPED AT :data:`RETRY_AFTER_MAX_S`, and the cap is applied
    to the INTEGER rather than to the converted float: a delta of 400 nines is a
    legal header whose value overflows ``float()``, and an ``OverflowError``
    raised here would escape as a non-``RemoteComputeError`` out of
    ``client._failed`` — a header alone turning a typed refusal into a crash.
    Compared as an ``int`` it clamps to the cap instead.
    """
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.isdigit():
        return float(min(int(raw), RETRY_AFTER_MAX_S))
    try:
        parsed = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    current = now if now is not None else datetime.datetime.now(datetime.timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=datetime.timezone.utc)
    return min(max(0.0, (parsed - current).total_seconds()), RETRY_AFTER_MAX_S)


def refusal_for(
    status: int,
    *,
    code: str | None = None,
    message: str | None = None,
    retry_after: float | None = None,
    org_name: str | None = None,
    limit: int | None = None,
) -> RemoteComputeError | LoginRequired:
    """The typed failure for an HTTP answer, by CODE first and status second.

    THE ORDER IS THE FIX. A status is a class of refusals: 409 alone covers a run
    at its limit, a busy lease, a claimed name and an idempotency conflict, so
    mapping on it told a user at their run limit that their idempotency key had
    conflicted. The code says which one, and only a server that does not send one
    falls back to the status table.

    WHAT IS NOT KNOWN IS NOT INVENTED. An unknown code is treated exactly like no
    code (the status table answers), and an ambiguous 409 with no code is only
    attributed to idempotency when ``message`` says so — see
    :data:`_IDEMPOTENCY_HINTS`. Everything else is :class:`Conflict`.

    ``retry_after`` is carried, never applied: this module knows no policy for
    how long a caller should wait, and the one caller that sleeps owns it.

    THE RETURN TYPE IS A UNION, and one member is not a ``RemoteComputeError``:
    a 401, or a code that names an expired login, answers
    :class:`~local_operator.tunnels.errors.LoginRequired`, which carries none of
    ``code``/``status``/``retry_after`` (it is shared with the tunnels path, which
    has no use for them). A caller that needs those fields must narrow with
    ``isinstance(error, RemoteComputeError)`` — a ``getattr`` default read would
    silently answer ``None`` for a real refusal that omitted the field.
    """
    error_type = _error_for(status, code=code, message=message)
    # A `code: "revoked"` answer maps to RemoteComputeRevoked even on HTTP 401: the
    # run/session token was revoked, not the operator's Radient OAuth login, and
    # telling them to `lop login radient` would send them through a dead remedy.
    if status == 401 and code != "revoked":
        return LoginRequired(
            "The Radient login was refused for this remote-compute request (HTTP 401); log in "
            "again with `lop login radient`."
        )
    if isinstance(error_type, _LoginRequiredSentinel):
        if code in ("org_mfa_enrollment_required", "org_mfa_reauth_required"):
            from local_operator.providers.auth_cli import org_mfa_cli_guidance
            from local_operator.providers.oauth.callback_server import sanitize_org_name

            clean_org = sanitize_org_name(org_name)
            return LoginRequired(
                org_mfa_cli_guidance(code, org_name=clean_org),
                code=code,
                org_name=clean_org,
            )
        return LoginRequired(
            "The Radient login for this remote-compute request is no longer valid; log in "
            "again with `lop login radient`."
        )
    if error_type is None:
        return RemoteComputeError(
            _sentence(status),
            code=code,
            status=status,
            retry_after=retry_after,
            limit=limit,
        )
    return error_type(
        _sentence(status),
        code=code,
        status=status,
        retry_after=retry_after,
        limit=limit,
    )


def _error_for(
    status: int, *, code: str | None, message: str | None
) -> type[RemoteComputeError] | _LoginRequiredSentinel | None:
    """The class for this answer, by code first; ``None`` means the base class."""
    if code is not None:
        mapped = ERROR_BY_CODE.get(code)
        if mapped is not None:
            return mapped
        # An attestation refusal is the far end saying it could not vouch for the
        # machine. It is a conflict this build cannot remedy, and it must not be
        # reported as one it can (a retry, a payment, a new key).
        if code.startswith(ATTESTATION_CODE_PREFIX):
            return Conflict
        return ERROR_BY_STATUS.get(status)
    mapped_status = ERROR_BY_STATUS.get(status)
    if status == 409 and mapped_status is Conflict and _names_idempotency(message):
        return IdempotencyConflict
    return mapped_status


def _names_idempotency(message: str | None) -> bool:
    """Whether a codeless 409's message precisely names an idempotency conflict."""
    if not message:
        return False
    folded = message.casefold()
    if not any(hint in folded for hint in _IDEMPOTENCY_HINTS):
        return False
    return any(hint in folded for hint in _IDEMPOTENCY_CONFLICT_HINTS)


__all__ = [
    "ATTESTATION_CODE_PREFIX",
    "ERROR_BY_CODE",
    "ERROR_BY_STATUS",
    "LOGIN_REQUIRED",
    "REFUSAL_CODES",
    "BillingExhaustedRunning",
    "BillingInactive",
    "RemoteComputeRevoked",
    "BundleApplyFailed",
    "CapacityUnavailable",
    "Conflict",
    "IdempotencyConflict",
    "InsufficientCredit",
    "InvalidApiOverride",
    "InvalidIdempotencyKey",
    "InvalidRequest",
    "NetworkMismatch",
    "PreviewNotEnabled",
    "RETRY_AFTER_MAX_S",
    "RemoteComputeError",
    "ResultsUnavailable",
    "ResultsUnreachable",
    "RunBusy",
    "RunIdentityMismatch",
    "RunLimitReached",
    "RunNotFound",
    "SizeMismatch",
    "Unreachable",
    "UnreadableEnvelope",
    "UnsafeArchive",
    "UnusableRepo",
    "refusal_code",
    "refusal_for",
    "refusal_message",
    "retry_after_seconds",
]
