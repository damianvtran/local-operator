"""The remote-compute HTTP client: owner-pinned Radient calls, never a key cascade.

REUSE, BY COMPOSITION. This client makes the same requests the tunnels client
makes, against the same OAuth grant, so it reuses that client's parts rather
than re-deriving them: ``tunnels.api.credential_id`` for "which signed-in
Radient account is this device's", and ``tunnels.errors.LoginRequired`` for the
one failure a retry cannot fix. The HOST comes from
:func:`local_operator.remote_compute.config.resolve_api_url`, whose default is
``tunnels.config.DEFAULT_API_URL``. That is the one place the two products
differ on purpose: remote compute may be pointed at a non-production Radient
for testing, while a tunnel's credential stays pinned to the host its origin
proof is issued for. What it does NOT do is share the request method: the tunnels
one prefixes ``/v1/tunnels``, unwraps the tunnel envelope and maps 404 to a
tunnel-specific type, so a shared method would have to be parameterised by path,
envelope and error table — three knobs for two callers, which is the shape where
the next divergent detail gets special-cased. The reasoning the two share is
the ORDER (resolve owner → refresh → fixed headers → one request → typed error,
never a body) and that order is written down in both places, twice, on purpose:
it is nine lines, and the alternative is a shared helper whose every sentence
would have to be parameterised by which product is failing.

WHOLE-BODY REDACTION, EXACTLY AS THERE. No failure this module raises carries a
word of the provider's response: status codes and fixed sentences only. A body
can hold a bearer, an account id or a credit figure, and none of those belong in
a log, a transcript, or a support paste.

A REMOTE COMPUTE REQUEST IS ALWAYS BUILT FROM A :class:`RunCreateRequest`. The
create method's parameter is that type and not a mapping, so the tenant field
can only come from a binding ``resolve_network`` issued — the guarantee is a
type fact at the network boundary, not a rule a caller is asked to follow.

THE ENVELOPE AND THE NESTED RUN. Every 2xx body is ``{"msg": <sentence>,
"result": <body>}``, and a create's ``result`` is a WRAPPER around the run:
``{"run": <Run>, "run_token"?: <secret>, "tunnel"?: <secret>}``. So a create
reads one level deeper than a read does, and :func:`_decoded` stays a plain
envelope unwrapper rather than learning about runs.

THE CREATE WRAPPER CARRIES SECRETS, AND THIS MODULE BINDS NONE OF THEM.
``run_token`` authenticates the pod to the server and ``tunnel`` carries a
cloudflared token and an origin credential; both are returned once, on the
201, meant for the pod and for nobody on this machine. :meth:`create_run`
reads ``run`` and lets the wrapper go out of scope, so there is no value here
to log, print, cache or serialise by accident — the rule is structural, not a
redaction step someone has to remember to run.

AN ARTIFACT URL IS A BEARER TOO, AND THIS MODULE DOES BIND IT. A run's artifact
listing answers a presigned GET per file, which authorises that download for a
few minutes without any Radient header at all. So the URL is a field of
:class:`Artifact` that is kept out of its ``repr`` and out of :meth:`Artifact.to_json`:
the download needs it, every other surface must not have it, and a single filter
in the type is what makes that true of the CLI, the route and any log line in
between.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import urllib.parse
import uuid
from contextlib import closing
from typing import Any

import httpx

from local_operator.providers.auth_store import (
    AuthStore,
    AuthStoreError,
    CredentialInvalidError,
    StoredCredential,
)
from local_operator.remote_compute.config import (
    invalid_override,
    is_loopback_host,
    resolve_api_url,
)
from local_operator.remote_compute.errors import (
    InvalidIdempotencyKey,
    NetworkMismatch,
    RemoteComputeError,
    RunIdentityMismatch,
    Unreachable,
    UnreadableEnvelope,
    refusal_code,
    refusal_for,
    refusal_message,
    retry_after_seconds,
)
from local_operator.remote_compute.request import RunCreateRequest
from local_operator.remote_compute.tiers import tier_from_server
from local_operator.tunnels import api as tunnels_api
from local_operator.tunnels.errors import LoginRequired

logger = logging.getLogger(__name__)

#: Where the run endpoints live, relative to the API host.
RUNS_PATH = "/v1/remote-compute/runs"

#: Where the capacity read lives. A SIBLING of ``RUNS_PATH``, not a child of it:
#: the tiers this deployment can provision answer "can a run be admitted at
#: all", which a surface asks BEFORE it offers one.
CAPACITY_PATH = "/v1/remote-compute/capacity"

#: The page size the logs endpoint uses when the caller names none, and the
#: contract's bound on it.
#:
#: THE CONTRACT'S OWN NUMBERS (1-1000, default 200) rather than this build's
#: preference: a page is the server's answer about how much it will return at
#: once, and asking for more than the contract admits is a 400 for a request this
#: client could have sized correctly.
LOGS_PAGE_DEFAULT = 200
LOGS_PAGE_MINIMUM = 1
LOGS_PAGE_MAXIMUM = 1000

#: The keys a log entry may carry.
#:
#: A WHITELIST, for the reason :data:`SECRET_RUN_FIELDS` exists in the other
#: direction: a log entry is republished by a GUI's log panel, so a field the
#: contract does not name is dropped here rather than passed to a renderer that
#: would have to remember not to paint it. A TUPLE rather than a set, so the
#: surviving keys come out in the contract's order on every run instead of in a
#: hash order a reader would have to check twice.
LOG_EVENT_KEYS: tuple[str, ...] = ("timestamp", "message")

#: The keys the run's git summary may carry. Whitelisted for the same reason.
GIT_RESULT_KEYS: tuple[str, ...] = ("branch", "commit", "bundle_present")

#: The keys a run object may carry that are SECRETS when they appear at all.
#:
#: Named here rather than in a surface because the create wrapper is this
#: module's fact: ``run_token`` authenticates the pod and ``tunnel`` carries its
#: cloudflared credentials, both returned once on the 201 (see the module
#: docstring). :meth:`RemoteComputeClient.create_run` already refuses to carry
#: either, and this list is the same rule applied to a whole body a surface is
#: about to print or return — defence in depth, not a response to a known leak.
SECRET_RUN_FIELDS: tuple[str, ...] = ("run_token", "tunnel")


def without_secrets(payload: dict[str, Any]) -> dict[str, Any]:
    """The run without the fields that are secrets when they appear at all.

    ONE implementation for every surface that publishes a run (the CLI's
    ``--remote-status`` and the desktop route both call this): two copies of a
    filter is how one surface comes to print a field the other redacts.
    """
    return {key: value for key, value in payload.items() if key not in SECRET_RUN_FIELDS}


#: The keys the v1 response envelope may carry, and nothing else.
#:
#: The envelope is ``{"msg": "<sentence>", "result": <body>}``. Membership is
#: checked as a WHOLE-KEY-SET test rather than "does a ``result`` key exist",
#: because the run object has twenty-odd top-level fields of its own and a run
#: that ever carried one called ``result`` would be truncated to that field by
#: the narrower rule. ``error`` is listed because an error envelope names it —
#: an error body is never surfaced, but an error-shaped body with a ``result``
#: beside it is still an envelope, not a run. A body that names ``result``
#: BESIDE a key outside this set is refused as :class:`UnreadableEnvelope`
#: rather than quietly treated as the payload (see ``_decoded``).
ENVELOPE_KEYS: frozenset[str] = frozenset({"msg", "result", "error"})

#: The contract's bound on ``Idempotency-Key``: 1 to 128 BYTES.
MAX_IDEMPOTENCY_KEY_BYTES = 128

#: Statuses after which a run will not change again, so polling can stop.
#:
#: ``stopped`` covers every way a run can end (the OUTCOME says which), and
#: ``deleted`` is the state after the record is gone. ``error`` is deliberately
#: NOT here: the server retries an errored run, so a watch that stopped on it
#: would report work as finished that is about to run again.
TERMINAL_RUN_STATUSES: frozenset[str] = frozenset({"stopped", "deleted"})

#: Every status the contract's closed set names.
#:
#: Anything outside it is a status this client cannot read, so it is neither
#: terminal nor announced as understood — the watch says so once rather than
#: pretending it is one of these.
KNOWN_RUN_STATUSES: frozenset[str] = frozenset(
    {
        "pending",
        "reconciling",
        "running",
        "stopping",
        "stopped",
        "revoking",
        "deleted",
        "error",
    }
)

#: The statuses a run may be DELETED in, mirroring the desktop app's rule.
#:
#: `remoteRunPhase` in the desktop UI (local-operator-ui's
#: `remote-compute-types.ts`) lets a person delete a run only once its phase is
#: settled; here that is spelled as a closed set of settled tokens. `error` and
#: `stopping` stay OUT on purpose: the server retries an errored run and re-drives
#: it, and `stopping` is the window after a cancel press in which the run can still
#: spend. An unrecognised token is not here either, because the UI reads it as in
#: flight and a permissive answer would delete a live run. `deleted` IS here: it is
#: what a second delete finds, and an idempotent repeat must not be refused.
DELETABLE_RUN_STATUSES: frozenset[str] = frozenset(
    {
        "succeeded",
        "success",
        "complete",
        "completed",
        "done",
        "stopped",
        "failed",
        "timed-out",
        "timed_out",
        "timeout",
        "expired",
        "cancelled",
        "canceled",
        "deleted",
    }
)

#: The outcomes a stopped run can carry, as the contract spells them.
#:
#: ``succeeded`` is exit 0, ``failed`` any other exit, ``expired`` a deadline and
#: ``cancelled`` a user cancel. Anything else (including absent) is reported as
#: unknown rather than guessed from ``status``: two ways of spelling a run's end
#: is the disagreement this vocabulary exists to prevent.
KNOWN_RUN_OUTCOMES: frozenset[str] = frozenset({"succeeded", "failed", "expired", "cancelled"})

#: The status a live HTTP answer uses to say "this was a replay, not a new run".
REPLAY_STATUS = 200


def new_idempotency_key() -> str:
    """A fresh key per invocation; a retry reuses it through ``--idempotency-key``."""
    return str(uuid.uuid4())


def check_idempotency_key(key: str) -> str:
    """The contract's header rule, checked before a request is composed.

    BYTES, not characters: the header is bytes on the wire, and a 100-character
    key of non-ASCII script is over the limit the server enforces. PRINTABLE
    ASCII only, for the same reason at the other end of the range — a key with a
    newline or a control byte is not a header value, and a server that accepts
    it would be storing a key no retry can reproduce byte-for-byte.

    A refusal carries a REASON CODE (see :class:`InvalidIdempotencyKey`) rather
    than a sentence: the caller is a CLI whose copy is keyed per locale.
    """
    if not isinstance(key, str) or not key:
        raise InvalidIdempotencyKey("empty")
    if len(key.encode("utf-8")) > MAX_IDEMPOTENCY_KEY_BYTES:
        raise InvalidIdempotencyKey("too_long", max_bytes=MAX_IDEMPOTENCY_KEY_BYTES)
    if any(not 0x20 <= ord(character) <= 0x7E for character in key):
        raise InvalidIdempotencyKey("not_printable")
    return key


def _run_path(run_id: str) -> str:
    """``/<id>``, quoted so a caller's string cannot address another endpoint."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("a remote run id is required")
    return "/" + urllib.parse.quote(run_id, safe="")


def _decoded(response: httpx.Response) -> Any:
    """The result payload, unwrapped from the envelope.

    ONLY AN ENVELOPE IS UNWRAPPED, and the test is exact: the payload's whole key
    set is a subset of :data:`ENVELOPE_KEYS` and names ``result``. The narrower
    "a ``result`` key exists" rule truncated any object that happened to have a
    top-level field of that name, and the run object is exactly the kind of thing
    that grows fields.

    A BODY THAT NAMES ``result`` BESIDE OTHER KEYS IS NOT GUESSED AT. It is
    neither an envelope (the keys are outside the set) nor the payload itself
    (the payload of a per-run endpoint is a run, and a run's ``result`` field
    arrives here only after unwrapping, never at this level) — so it is the
    response format having moved on without this build. Refusing it by type is
    the honest answer; accepting it would either truncate a run to one field or
    hand the CLI a body it would report as a run.

    AN UNPARSEABLE BODY IS RAISED OUTSIDE THE HANDLER. ``json.JSONDecodeError``
    keeps the whole document on ``.doc``, so raising it (or chaining it) would
    park a provider body — and whatever the server echoed in it — on an
    exception the CLI prints. Leaving the ``except`` block first means neither
    ``__cause__`` nor ``__context__`` exists to be walked to it.
    """
    unparseable = False
    payload: Any = None
    try:
        payload = response.json()
    except ValueError:
        unparseable = True
    if unparseable:
        raise RemoteComputeError("Radient returned an invalid remote-compute response.")
    if isinstance(payload, dict) and "result" in payload:
        if payload.keys() <= ENVELOPE_KEYS:
            return payload["result"]
        raise UnreadableEnvelope(
            "Radient returned a body that looks like an envelope with keys this build does "
            "not know, so its response format has changed."
        )
    return payload


def _confirm_network(run: dict[str, Any], *, expected: str) -> str:
    """The run's network, refused as a typed mismatch when it is not ``expected``.

    Takes the RUN, never the response wrapper: the tenant field is a run field,
    so a create has to reach through ``result["run"]`` to be checked at all. A
    client that checked the wrapper would find no ``network_id`` there and
    either miss the field entirely or read the wrong level.

    Returns the value the SERVER sent, so a caller that reports a network is
    reporting what Radient confirmed rather than what it asked for; the two are
    equal here by construction, but only this one is evidence.
    """
    returned = run.get("network_id")
    if not isinstance(returned, str) or not returned:
        raise NetworkMismatch(
            "Radient returned a remote run without a network id, so it cannot be "
            "confirmed as this network's run."
        )
    if returned != expected:
        raise NetworkMismatch(
            "Radient returned a remote run from a different network than the one it "
            "was submitted to."
        )
    return returned


def _failed(response: httpx.Response) -> RemoteComputeError | LoginRequired:
    """The typed error for this refusal, BY CODE and then by status.

    ``401`` is answered with the SHARED ``LoginRequired`` rather than a row in
    :data:`~local_operator.remote_compute.errors.ERROR_BY_STATUS`: its remedy is the
    one a tunnel request's is (run
    ``lop login radient``), and a second class for the same meaning would make
    every handler learn the difference.

    THE BODY IS READ HERE AND NOWHERE ELSE, and only through the two closed
    readers in :mod:`local_operator.remote_compute.errors`: a ``code`` that is a
    member of the contract's set, and the server's sentence for the ONE
    disambiguation a codeless 409 needs. Neither is carried on the error, so the
    redaction rule (no word of a provider body reaches a log) still holds; a body
    that will not parse leaves both ``None`` and the status table answers, which
    is how an older server behaves.
    """
    status = response.status_code
    body = _refusal_body(response)
    code = refusal_code(body)
    mfa_org: str | None = None
    if (
        status == 403
        and isinstance(body, dict)
        and code in ("org_mfa_enrollment_required", "org_mfa_reauth_required")
    ):
        from local_operator.providers.oauth.callback_server import (
            extract_org_mfa_org_name,
        )

        mfa_org = extract_org_mfa_org_name(body)
    return refusal_for(
        status,
        code=code,
        message=refusal_message(body),
        retry_after=retry_after_seconds(response.headers.get("Retry-After")),
        org_name=mfa_org,
    )


def _refusal_body(response: httpx.Response) -> object:
    """The refusal body as JSON, or ``None`` when it is not one.

    A body is allowed to be prose, HTML from a proxy, or empty; none of those is
    an error here, because a refusal with no readable code is exactly the case
    the status fallback exists for.
    """
    try:
        return response.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None


@dataclasses.dataclass(frozen=True)
class CreatedRun:
    """A submitted run, and whether the server replayed an earlier submission.

    ``replayed`` is the 200-vs-201 distinction: a 201 created this run, a 200
    answered an idempotent replay with the run an earlier POST created. The run
    is the same either way, which is exactly why the status has to be carried
    beside it rather than read back out of it.

    THE POD'S SECRETS ARE NOT HERE. The create wrapper's ``run_token`` and
    ``tunnel`` are for the far end; this type is the whole of what a create
    hands back, so no caller can reach them from what it is given.
    """

    run: dict[str, Any]
    replayed: bool


@dataclasses.dataclass(frozen=True)
class _Reply:
    """A decoded payload and the status that carried it."""

    payload: Any
    status: int


@dataclasses.dataclass(frozen=True)
class Artifact:
    """One file a run published, and the presigned GET that would fetch it.

    ``url`` IS A BEARER CREDENTIAL. It is kept out of ``repr`` on purpose: the
    value authorises the download for about five minutes without any Radient
    header, so an object printed into a log, a traceback or a support paste would
    hand over the run's results. :meth:`to_json` is the shape a surface may
    publish, and it has no url — see this module's docstring.
    """

    name: str
    size_bytes: int
    url: str = dataclasses.field(repr=False)
    expires_at: str | None = None

    def to_json(self) -> dict[str, Any]:
        """The artifact WITHOUT its url: what a panel or a route may publish."""
        return {"name": self.name, "size_bytes": self.size_bytes, "expires_at": self.expires_at}


@dataclasses.dataclass(frozen=True)
class RunArtifacts:
    """What a run produced: its files, its status, and its git summary."""

    run_status: str
    artifacts: tuple[Artifact, ...]
    git: dict[str, Any] | None = None

    def artifact(self, name: str) -> Artifact | None:
        """The artifact with this name, or ``None`` when the run published none."""
        return next((artifact for artifact in self.artifacts if artifact.name == name), None)


@dataclasses.dataclass(frozen=True)
class LogPage:
    """One page of a run's logs, as the server returned it.

    ``next_token`` is OPAQUE and run-scoped: it is passed back byte for byte and
    never parsed. ``None`` means the server sent none, and a follower reads that
    as "nothing further from this page" rather than as a token to invent.
    """

    events: tuple[dict[str, Any], ...]
    next_token: str | None
    run_status: str

    @property
    def empty(self) -> bool:
        """Whether this page carried no lines at all."""
        return not self.events

    @property
    def terminal(self) -> bool:
        """Whether the run will not change again, so an empty page is the end."""
        return self.run_status in TERMINAL_RUN_STATUSES


class RemoteComputeClient:
    """Owner-pinned calls against ``/v1/remote-compute``.

    ``credential_id`` pins one Radient OAuth row. ``None`` resolves the device's
    current login on every call — the right default for a CLI invocation, which
    is one call in one process, and the reason a re-login mid-session is picked
    up without rebuilding the client.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        credential_id: int | None = None,
        expected_owner: str | None = None,
    ) -> None:
        self.client = client
        self.selected = credential_id
        self._expected_owner = expected_owner
        # RESOLVED ONCE PER CLIENT, not per request: an unusable override has to
        # be refused BEFORE a request is composed, and the destination warning
        # then lands once rather than ahead of every poll of a watch.
        self.api_url = resolve_api_url()

    def _require_owner(self, data: dict[str, Any]) -> None:
        if (
            not self._expected_owner
            or data.get("account_id") != self._expected_owner
            or data.get("api_endpoint") != self.api_url + "/v1"
        ):
            raise LoginRequired("radient_identity_changed")

    def _guard_login(self, row: StoredCredential) -> None:
        if row.provider != "radient" or row.credential_type != "oauth":
            raise LoginRequired("radient_identity_changed")
        self._require_owner(row.data)

    async def _headers(self) -> dict[str, str]:
        """A fresh bearer, or a typed refusal — never a fallback to an API key.

        The inference resolver rotates credentials and may fall back to an
        environment key. That policy is unusable here: a remote run is billed to,
        owned by and visible to ONE account, so a quota event or an expired login
        may not silently switch which account the work belongs to.
        """
        selected = self.selected if self.selected is not None else tunnels_api.credential_id(None)
        with closing(AuthStore()) as store:
            row = store.get_credential(selected)
            if row is None or row.provider != "radient" or row.credential_type != "oauth":
                # LoginRequired, not the generic error: no retry can conjure the
                # credential row back, so the caller must be told to stop asking
                # and log in again.
                raise LoginRequired(
                    "The remote-compute Radient login is unavailable; log in again with "
                    "`lop login radient`."
                )
            try:
                if self._expected_owner is None:
                    credentials = await store.ensure_oauth_fresh_or_raise(selected)
                else:
                    # A profile switch can reuse the same numeric row ID. Check
                    # each acquisition (including refresh-lock rereads) AND the
                    # exact returned snapshot from which we take the bearer.
                    self._guard_login(row)
                    credentials = await store.ensure_oauth_fresh_or_raise(
                        selected, row_guard=self._guard_login
                    )
                    if credentials is not None:
                        self._require_owner(credentials)
            except AuthStoreError as failure:
                # Chained, never flattened: a token endpoint that could not be
                # reached and a grant the IdP revoked arrive here as one
                # sentence, and only the chain can tell an operator which it was.
                # The revoked case gets the class a caller can act on; the
                # reachability case stays a fixed sentence with its cause.
                if isinstance(failure, CredentialInvalidError):
                    raise LoginRequired(
                        "The remote-compute Radient login could not be refreshed; log in again "
                        "with `lop login radient`."
                    ) from failure
                raise RemoteComputeError(
                    "The remote-compute Radient login could not be refreshed."
                ) from failure
        token = credentials.get("access") if credentials else None
        if not isinstance(token, str) or not token:
            raise LoginRequired(
                "The remote-compute Radient login expired; log in again with `lop login radient`."
            )
        return {"Authorization": f"Bearer {token}"}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        empty_body_ok: bool = False,
    ) -> _Reply:
        """One call, as the payload plus the status that answered it.

        ``path`` is relative to the API HOST, so each endpoint names its own
        collection (``RUNS_PATH``, ``CAPACITY_PATH``) at the call site and this
        method never has to be told which family it is speaking for. The
        alternative — a base-path parameter — would be a knob whose only two
        values are those constants.

        The STATUS comes back beside the payload because 200 and 201 mean
        different things on a create (replay versus created) and the body is
        identical either way, so the status is not recoverable from it.

        A request httpx refuses to BUILD raises
        :class:`~local_operator.remote_compute.errors.InvalidApiOverride`, not
        :class:`Unreachable`: nothing was tried, so there is nothing to retry.
        """
        headers = await self._headers()
        if idempotency_key is not None:
            headers["Idempotency-Key"] = check_idempotency_key(idempotency_key)
        # THE FAILURE IS RAISED OUTSIDE THE HANDLER, on purpose. ``from None``
        # only suppresses the traceback's "during handling" banner; the httpx
        # error is still reachable as ``__context__``, and it carries the
        # request, which carries the Authorization header. Leaving the
        # ``except`` block first means neither ``__cause__`` nor
        # ``__context__`` exists, so there is no object to walk to a bearer.
        response: httpx.Response | None = None
        unbuildable = False
        try:
            response = await self.client.request(
                method,
                self.api_url + path,
                json=body,
                params=params,
                headers=headers,
                timeout=30,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            pass
        except (httpx.InvalidURL, UnicodeError):
            # A REQUEST httpx will not BUILD, as opposed to one it could not
            # DELIVER. The expected source is the base: ``resolve_api_url``
            # accepted it and httpx's own parse refuses it, which is the
            # override's condition arriving one step late. Reporting that as
            # ``Unreachable`` would tell the operator to retry a host that will
            # never work, so it becomes the typed refusal the CLI maps to its
            # own sentence. Raised outside the handler above for the bearer
            # reason stated there.
            unbuildable = True
        if unbuildable:
            raise invalid_override()
        if response is None:
            raise Unreachable("Radient could not be reached for this remote-compute request.")
        # Never surface a provider body — see the module docstring.
        if response.status_code >= 400:
            raise _failed(response)
        if empty_body_ok and not response.content.strip():
            # A cancel answers 204 (or a bodiless 200) on success, and a bodiless
            # success is not a malformed response.
            return _Reply(payload={}, status=response.status_code)
        return _Reply(payload=_decoded(response), status=response.status_code)

    async def create_run(self, request: RunCreateRequest, *, idempotency_key: str) -> CreatedRun:
        """Submit one run. A replay with the same key AND body returns the same run.

        ``idempotency_key`` is a required keyword with no default: a retry that
        silently minted a new key would submit the work twice, and the whole
        point of the header is that the caller decided what "the same request"
        means.

        ONLY ``result["run"]`` IS READ. The same wrapper carries ``run_token``
        and ``tunnel`` — the pod's secrets, returned once — and this method
        never names either: there is no binding to leak into a return value, a
        log line or a cache, and none is created here for a later edit to
        discover it can read.
        """
        if not isinstance(request, RunCreateRequest):
            raise TypeError(
                "create_run takes a RunCreateRequest built from a resolved network "
                "binding; a mapping could name a network this device is not in"
            )
        reply = await self._request(
            "POST", RUNS_PATH, body=request.to_json(), idempotency_key=idempotency_key
        )
        wrapper = reply.payload
        run = wrapper.get("run") if isinstance(wrapper, dict) else None
        if not isinstance(run, dict):
            raise RemoteComputeError("Radient returned a remote-compute response without a run.")
        # The tenant is CONFIRMED off the nested RUN, not assumed from the request
        # and not read off the wrapper (which has no such field): a server that
        # answered with another network's run would otherwise be reported as this
        # network's receipt.
        _confirm_network(run, expected=request.network_id)
        return CreatedRun(run=_tier_mapped_run(run), replayed=reply.status == REPLAY_STATUS)

    async def get_run(
        self, identifier: str, *, expected_network: str | None = None
    ) -> dict[str, Any]:
        """One run by id, and — when the caller names the network — its tenant confirmed.

        ``expected_network`` exists for the watch loop, which is following a run
        it already submitted: a poll that starts answering about a different
        network's run must stop the watch with a typed failure rather than
        reporting that run's status as the one being watched.
        """
        reply = await self._request("GET", RUNS_PATH + _run_path(identifier))
        run = _single_run(reply.payload, identifier)
        if expected_network is not None:
            _confirm_network(run, expected=expected_network)
        return run

    async def run_logs(
        self, identifier: str, *, next_token: str | None = None, limit: int = LOGS_PAGE_DEFAULT
    ) -> LogPage:
        """One page of a run's logs.

        THE TOKEN IS PASSED BACK BYTE FOR BYTE and never inspected: it is opaque
        and run-scoped, so parsing or normalising it would address a page the
        server did not mean. An EMPTY token is refused here rather than sent —
        the endpoint answers 400 for one, and an empty value in a query string is
        almost always an unset variable the caller meant to leave out (the rule
        :meth:`list_runs` applies to a blank ``network_id``).

        ``limit`` is bounded locally by the contract's own range, so a page size
        outside it is a sentence naming the range rather than a 400 for a request
        this client could have sized correctly.

        A PAGE WITH NO RUN STATUS IS REFUSED. A follower's stop rule is "terminal
        AND empty", so a page without a status cannot be acted on; reporting its
        events anyway would leave the follower polling a run that has finished.
        """
        if next_token is not None and not next_token.strip():
            raise ValueError("next_token must be an opaque token or omitted, not an empty string")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer page size")
        if not LOGS_PAGE_MINIMUM <= limit <= LOGS_PAGE_MAXIMUM:
            raise ValueError(
                f"limit must be from {LOGS_PAGE_MINIMUM} to {LOGS_PAGE_MAXIMUM} log entries"
            )
        params: dict[str, Any] = {"limit": limit}
        if next_token is not None:
            params["next_token"] = next_token
        path = RUNS_PATH + _run_path(identifier) + "/logs"
        reply = await self._request("GET", path, params=params)
        return _log_page(reply.payload)

    async def run_artifacts(self, identifier: str) -> RunArtifacts:
        """The files a run published, each with a presigned GET, plus its git summary.

        THE URL IS A BEARER, so it is validated before it is carried: ``https://``
        only, except on a loopback host — the one exception
        :func:`~local_operator.remote_compute.config.resolve_api_url` makes, and
        deliberately the same predicate rather than a second spelling of "this
        connection stays on the machine". A plaintext host would hand the run's
        results to anything on the path.

        THE GIT SUMMARY IS WHITELISTED. It is republished by the results route,
        and ``branch``/``commit``/``bundle_present`` are the whole of what a
        surface paints: a field the contract does not name is dropped rather than
        forwarded to a renderer that would have to know not to show it.
        """
        reply = await self._request("GET", RUNS_PATH + _run_path(identifier) + "/artifacts")
        return _run_artifacts(reply.payload)

    async def list_runs(
        self,
        *,
        status: str | None = None,
        network_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """One page of runs, newest first by the server's ordering.

        ``network_id`` narrows the listing. An EMPTY string is refused here
        rather than sent: the endpoint answers 400 for it, and an empty value in
        a query string is almost always an unset variable the caller meant to
        leave out.

        ``status`` is the same kind of filter and gets the same refusal. It is
        NOT checked against :data:`KNOWN_RUN_STATUSES`: that set is what this
        build can READ, and a server that gained a status the client does not
        know yet can still be asked about it — filtering it locally would make
        the panel silently empty instead of showing what the server holds.

        The page is ``result["runs"]``, with the page's own ``limit``/``offset``
        beside it; only the runs are returned, because a caller that read the
        echoed paging back would be trusting the server's copy of its own request.
        """
        if network_id is not None and not network_id.strip():
            raise ValueError("network_id must be a network id or omitted, not an empty string")
        if status is not None and not status.strip():
            raise ValueError("status must be a run status or omitted, not an empty string")
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if network_id is not None:
            params["network_id"] = network_id
        if status is not None:
            params["status"] = status
        reply = await self._request("GET", RUNS_PATH, params=params)
        page = reply.payload
        runs = page.get("runs") if isinstance(page, dict) else None
        if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
            raise RemoteComputeError("Radient returned an invalid remote-compute run list.")
        return [_tier_mapped_run(run) for run in runs]

    async def capacity(self) -> list[dict[str, Any]]:
        """Every tier this deployment can provision, and whether each is ready now.

        THE SERVER'S ENVELOPE, IN THE SERVER'S VOCABULARY, TRANSLATED ONCE. The
        read answers ``result["providers"]`` — one row per provider the deployment
        can provision on — and each row's ``tier`` is the server's name for WHERE
        the work runs (``fargate``, ``kubernetes``), not the id a surface offers
        (``cloud_run``, ``dedicated``). Both are normalised HERE, at the one boundary
        every caller crosses, through
        :data:`~local_operator.remote_compute.tiers.SERVER_TIER_TO_TIER`: a surface
        comparing the server's word paints a ready tier as unavailable.

        A ROW WHOSE TIER THIS BUILD CANNOT NAME IS DROPPED, at debug. There is no
        row to render — a surface matches an id it knows — and guessing one would
        offer capacity under a word the server does not admit. A deployment that
        grew a third tier is then a line in a log rather than a mislabelled row.

        ``ready`` and ``detail`` are PASSED THROUGH WHOLE, AND NOTHING IS FILTERED
        OUT OF THEM. ``detail`` is the deployment's own string map about its own
        infrastructure, republished as it arrived: this module neither reads it nor
        strips a rate or a pool name from it. The guarantee that the answer carries
        no price is the SERVER's — it documents ``{tier, ready, detail}`` and no
        money — so a surface must not assume a filter on this side backs it up.
        """
        reply = await self._request("GET", CAPACITY_PATH)
        page = reply.payload
        rows = page.get("providers") if isinstance(page, dict) else None
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise RemoteComputeError("Radient returned an invalid remote-compute capacity list.")
        mapped: list[dict[str, Any]] = []
        for row in rows:
            wire = row.get("tier")
            tier = tier_from_server(wire) if isinstance(wire, str) else None
            if tier is None:
                logger.debug("remote compute: capacity row carries tier %r, dropped", wire)
                continue
            mapped.append({**row, "tier": tier})
        return mapped

    async def cancel_run(self, identifier: str) -> dict[str, Any]:
        """Cancel a run. Idempotent: cancelling a finished run is not an error.

        A bodiless 2xx (204, or a 200 with no body) is SUCCESS: the cancel
        endpoint documents no response body, and reading the absence as a
        malformed response turned a cancel that worked into an error report.

        The answer, when there is one, must name the run that was cancelled: a
        body about another run would make this command report work cancelled
        that nobody cancelled.
        """
        reply = await self._request(
            "POST", RUNS_PATH + _run_path(identifier) + "/cancel", empty_body_ok=True
        )
        if not reply.payload:
            return {}
        return _single_run(reply.payload, identifier)

    async def delete_run(self, identifier: str) -> dict[str, Any]:
        """Delete a run's record. A bodiless 2xx is SUCCESS, as a cancel's is.

        The endpoint is ``DELETE /v1/remote-compute/runs/:id`` and it documents no
        response body; the run's secrets are gone with it, so nothing here keeps
        a copy. When a body does come back it must name the run that was deleted —
        an answer about another run would have this method report work deleted
        that nobody deleted.
        """
        reply = await self._request("DELETE", RUNS_PATH + _run_path(identifier), empty_body_ok=True)
        if not reply.payload:
            return {}
        return _single_run(reply.payload, identifier)


def _single_run(payload: Any, asked_for: str) -> dict[str, Any]:
    """The run in a per-run response, refused unless it is the run asked for.

    Every per-run endpoint is addressed by id, so the id in the body is the one
    check that ties an answer to the question. A missing ``id`` is refused by
    :func:`run_id`; a different one is refused here.
    """
    if not isinstance(payload, dict):
        raise RemoteComputeError("Radient returned an invalid remote-compute response.")
    answered = run_id(payload)
    if answered != asked_for:
        raise RunIdentityMismatch(asked_for=asked_for, answered=answered)
    return _tier_mapped_run(payload)


def _tier_mapped_run(payload: dict[str, Any]) -> dict[str, Any]:
    """The run with the server's tier word replaced by this build's tier id.

    A run row carries the SERVER's tier (``fargate``/``kubernetes``) — where the
    deployment runs the work — and not the id a surface offers. The join is
    :data:`~local_operator.remote_compute.tiers.SERVER_TIER_TO_TIER`, applied here
    so every run this client hands back (a create's receipt, a per-run read, a
    listing) speaks the one vocabulary a surface matches; a surface comparing the
    server's word would find no tier it can label.

    A ROW THAT ALREADY CARRIES THIS BUILD'S ID IS LEFT ALONE:
    :func:`~local_operator.remote_compute.tiers.tier_from_server` answers an id in
    :data:`~local_operator.remote_compute.tiers.TIERS` with itself, which is the
    absence of a translation rather than a guess. Without that, a server build that
    had caught up to this one had its tier silently removed from the row.

    A TIER THIS BUILD CANNOT NAME LOSES THE FIELD AND THE ROW IS KEPT. A run is
    work in flight: hiding it would make a running task vanish from the panel
    exactly when the server's vocabulary moved ahead of this build, and the rest of
    the row still says how to cancel it.
    """
    if "tier" not in payload:
        return payload
    wire = payload["tier"]
    tier = tier_from_server(wire) if isinstance(wire, str) else None
    if tier is None:
        logger.debug("remote compute: a run carries tier %r, which this build cannot name", wire)
        return {key: value for key, value in payload.items() if key != "tier"}
    return {**payload, "tier": tier}


def _log_page(payload: Any) -> LogPage:
    """A log page, validated: entries, the opaque next token, and the run's status.

    EVERY REFUSAL HERE IS A FIXED SENTENCE, because this is where a body is
    interpreted for the first time and the redaction rule applies: nothing from
    the document beyond the fields this build names may reach a caller.
    """
    if not isinstance(payload, dict):
        raise RemoteComputeError("Radient returned an invalid remote-compute log page.")
    events = payload.get("events")
    status = payload.get("run_status")
    if not isinstance(events, list) or not isinstance(status, str) or not status:
        raise RemoteComputeError(
            "Radient returned a remote-compute log page without its events or the run's status."
        )
    token = payload.get("next_token")
    # A BLANK TOKEN IS REFUSED, NOT READ AS "THE END". Sending it back is refused
    # locally (it would be a 400), and treating it as absent would restart the
    # paging from the beginning and duplicate every line already reported.
    if token is not None and (not isinstance(token, str) or not token):
        raise RemoteComputeError(
            "Radient returned a remote-compute log page with an unreadable next token."
        )
    return LogPage(
        events=tuple(_log_event(event) for event in events),
        next_token=token,
        run_status=status,
    )


def _log_event(event: Any) -> dict[str, Any]:
    """One log entry, narrowed to the keys the contract names.

    ``message`` IS REQUIRED: an entry with no text is not a line a panel can
    paint, and dropping it silently would lose the one thing a log exists for.
    """
    if not isinstance(event, dict):
        raise RemoteComputeError("Radient returned a log entry that is not an object.")
    message = event.get("message")
    if not isinstance(message, str) or not message:
        raise RemoteComputeError("Radient returned a log entry without a message.")
    kept = {key: event[key] for key in LOG_EVENT_KEYS if key in event}
    timestamp = kept.get("timestamp")
    if timestamp is not None and not isinstance(timestamp, str):
        raise RemoteComputeError("Radient returned a log entry with an unreadable timestamp.")
    return kept


def _run_artifacts(payload: Any) -> RunArtifacts:
    """An artifact listing, validated: the run's status, its files, its git summary."""
    if not isinstance(payload, dict):
        raise RemoteComputeError("Radient returned an invalid remote-compute artifact list.")
    status = payload.get("run_status")
    rows = payload.get("artifacts")
    if not isinstance(status, str) or not status:
        raise RemoteComputeError(
            "Radient returned a remote-compute artifact list without the run's status."
        )
    if not isinstance(rows, list):
        raise RemoteComputeError(
            "Radient returned a remote-compute artifact list without its artifacts."
        )
    return RunArtifacts(
        run_status=status,
        artifacts=tuple(_artifact(row) for row in rows),
        git=_git_results(payload.get("git")),
    )


def _artifact(row: Any) -> Artifact:
    """One artifact, validated, with its URL held to :func:`_presigned_url`."""
    if not isinstance(row, dict):
        raise RemoteComputeError("Radient returned an artifact that is not an object.")
    name = row.get("name")
    size = row.get("size_bytes")
    url = row.get("url")
    expires = row.get("expires_at")
    if not isinstance(name, str) or not name:
        raise RemoteComputeError("Radient returned an artifact without a name.")
    # ``bool`` is an ``int`` to ``isinstance`` and ``True`` is not a size.
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise RemoteComputeError("Radient returned an artifact without a readable size.")
    if not isinstance(url, str) or not url:
        raise RemoteComputeError("Radient returned an artifact without a download URL.")
    if expires is not None and not isinstance(expires, str):
        raise RemoteComputeError("Radient returned an artifact with an unreadable expiry.")
    return Artifact(name=name, size_bytes=size, url=_presigned_url(url), expires_at=expires)


def _presigned_url(url: str) -> str:
    """The artifact URL, refused unless a bearer may travel to it.

    ``https://`` ONLY, except on a loopback host — the exception
    :func:`~local_operator.remote_compute.config.resolve_api_url` makes for a local
    test server, and deliberately its predicate (``is_loopback_host``) rather than
    a second spelling of "this connection stays on the machine". The URL carries
    the signature that authorises one GET, so a host that cannot present TLS does
    not get this run's results.
    """
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme == "https" and host:
        return url
    if parts.scheme == "http" and host and is_loopback_host(host):
        return url
    raise RemoteComputeError(
        "Radient returned an artifact download URL that is not https, so this build will not "
        "send the request it authorises."
    )


def _git_results(summary: Any) -> dict[str, Any] | None:
    """The run's git summary, narrowed to the keys the contract names."""
    if summary is None:
        return None
    if not isinstance(summary, dict):
        raise RemoteComputeError("Radient returned a git summary that is not an object.")
    return {key: summary[key] for key in GIT_RESULT_KEYS if key in summary}


def run_status(payload: dict[str, Any]) -> str:
    """The run's status, or a typed refusal — never an empty string to compare."""
    status = payload.get("status")
    if not isinstance(status, str) or not status:
        raise RemoteComputeError("Radient returned a remote run without a status.")
    return status


def run_id(payload: dict[str, Any]) -> str:
    """The run's id, or a typed refusal."""
    identifier = payload.get("id")
    if not isinstance(identifier, str) or not identifier:
        raise RemoteComputeError("Radient returned a remote run without an id.")
    return identifier


def run_network(payload: dict[str, Any]) -> str:
    """The run's network AS THE SERVER RETURNED IT, or a typed refusal.

    Read after :meth:`RemoteComputeClient.create_run` has confirmed it, so this
    is the value a receipt may call confirmed; it is never the caller's
    expectation.
    """
    network = payload.get("network_id")
    if not isinstance(network, str) or not network:
        raise NetworkMismatch("Radient returned a remote run without a network id.")
    return network


def is_terminal(payload: dict[str, Any]) -> bool:
    """Whether polling may stop for this run."""
    return run_status(payload) in TERMINAL_RUN_STATUSES


def is_deletable(payload: dict[str, Any]) -> bool:
    """Whether this run may be deleted — one rule for the CLI and the desktop app.

    A status this build cannot name is NOT deletable: the UI treats an unknown
    token as in flight, and a permissive reading here would let `--remote-delete`
    free a slot by destroying a run that is still spending.
    """
    return run_status(payload).lower() in DELETABLE_RUN_STATUSES


def run_name(payload: dict[str, Any]) -> str | None:
    """The run's label, or ``None`` when it carries none.

    ``None`` rather than an empty string because every caller renders it: a
    listing row needs to know whether it has a name to show beside the id.
    """
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    return name


def run_outcome(payload: dict[str, Any]) -> str:
    """The run's OUTCOME, or ``"unknown"`` when the server named none.

    An outcome is only meaningful once a run has stopped, and the contract says
    so; a run still running has none. ``unknown`` rather than an empty string
    because every caller renders it: the finished line needs a word to print,
    and the exit code needs a case it can map to failure without inventing
    success.

    A value outside the four known outcomes is returned AS GIVEN, and
    ``unknown`` only covers absence — a build that mapped a new outcome to
    ``failed`` would be claiming a result the server did not report.
    """
    outcome = payload.get("outcome")
    if not isinstance(outcome, str) or not outcome:
        return "unknown"
    return outcome


def run_exit_code(payload: dict[str, Any]) -> int | None:
    """The run's exit code when the server reported one, else ``None``.

    ``None`` and 0 are different answers and are never collapsed: a run with no
    exit code (expired, cancelled, never started) did not exit 0. ``bool`` is
    excluded because it is an ``int`` to ``isinstance`` and ``True`` is not an
    exit code.
    """
    code = payload.get("exit_code")
    if isinstance(code, bool) or not isinstance(code, int):
        return None
    return code


def charged_amount(payload: dict[str, Any]) -> str | None:
    """What the run was charged, as the server reported it, or ``None``.

    DISPLAYED, NEVER COMPUTED. ``charged_usd`` is the settled amount and wins
    when present; ``cost`` is the breakdown the server also sends, shown as its
    JSON when there is no settled amount. This client knows no prices, so it
    quotes whatever the run carries rather than doing arithmetic on someone
    else's rate card.
    """
    charged = payload.get("charged_usd")
    if isinstance(charged, bool) or not isinstance(charged, (int, float, str)):
        cost = payload.get("cost")
        if isinstance(cost, dict) and cost:
            return json.dumps(cost, ensure_ascii=False, sort_keys=True)
        return None
    return str(charged)


def run_max_hours(payload: dict[str, Any]) -> float | None:
    """The run's ``max_hours`` as the server admitted it, or ``None``.

    The server may cap what was asked for, so this is the value a watch must
    bound itself by; ``None`` (absent, or not a number) is the caller's cue to
    fall back to the hours it requested. ``bool`` is excluded for the same
    reason as in :func:`run_exit_code`.
    """
    hours = payload.get("max_hours")
    if isinstance(hours, bool) or not isinstance(hours, (int, float)):
        return None
    return float(hours)


__all__ = [
    "Artifact",
    "CAPACITY_PATH",
    "CreatedRun",
    "ENVELOPE_KEYS",
    "GIT_RESULT_KEYS",
    "KNOWN_RUN_OUTCOMES",
    "KNOWN_RUN_STATUSES",
    "LOG_EVENT_KEYS",
    "LOGS_PAGE_DEFAULT",
    "LOGS_PAGE_MAXIMUM",
    "LOGS_PAGE_MINIMUM",
    "LogPage",
    "MAX_IDEMPOTENCY_KEY_BYTES",
    "REPLAY_STATUS",
    "RUNS_PATH",
    "RunArtifacts",
    "SECRET_RUN_FIELDS",
    "TERMINAL_RUN_STATUSES",
    "RemoteComputeClient",
    "charged_amount",
    "check_idempotency_key",
    "is_terminal",
    "new_idempotency_key",
    "run_exit_code",
    "run_id",
    "run_max_hours",
    "run_network",
    "run_outcome",
    "run_status",
    "without_secrets",
]
