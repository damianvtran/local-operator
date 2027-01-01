"""Classification and the two check arms (design B1.3, B1.4).

One classification for agents and teams: :func:`classify` compares the three
texts (or their fingerprints) and says which side moved. The arms do the I/O
(fetch the remote, read the local row, read the baseline) and hand a
:class:`ItemCheck` to the service; neither arm writes anything.

CREDENTIALS DIFFER BY FAMILY (design B0.6). A public agent downloads anonymously;
an organization agent and EVERY team call needs the signed-in person's bearer.
The arms therefore take ``client_for_tenant(tenant_id)`` and pick per item, and
the tenant a row was pulled from comes from its baseline record — never from the
remote. A 404 is "unavailable / hub-item-missing" and is NEVER read as "the hub
removed it, delete locally": removal and lost membership are indistinguishable.

THE SKILL READ IS CONDITIONAL (client half of agent-server #175). The skill arm
sends the revision the link already holds as ``If-None-Match``, so an unchanged
row answers ``304`` and transfers headers instead of the whole manifest. A
``304`` means exactly what "remote equals baseline" means everywhere below --
unchanged, no body, no merge, no revision advance -- and is NEVER a failed
check. See :func:`check_hub_skills`.
"""

from __future__ import annotations

import builtins
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from local_operator.hub_sync import provenance as prov
from local_operator.hub_sync.identity import refusal_text_en
from local_operator.hub_sync.segment import norm

logger = logging.getLogger(__name__)

State = Literal["up-to-date", "remote-only", "local-only", "both-changed", "baseline-unknown"]
Verdict = Literal["up-to-date", "available", "unavailable"]

ClientFor = Callable[[str | None], Any]

#: Bound on ONE hub request (design B3.3, "per-request timeout 20 s"). Every check
#: runs in a worker thread that cannot be cancelled; without a socket timeout a
#: stalled connection would hold the runner tick, its lock and the update lease,
#: and daemon shutdown could hang at interpreter exit.
REQUEST_TIMEOUT_S = 20.0


@dataclass(frozen=True)
class Classification:
    state: State
    baseline: Literal["known", "unknown"]


def classify(
    base_fp: str | None, local_fp: str, remote_fp: str, *, baseline_known: bool = True
) -> Classification:
    """Which side moved, from fingerprints (design B1.4).

    ``local-only`` (L != B, R == B) is up-to-date for a PULL: there is nothing to
    fetch and the push side owns it.
    """

    if local_fp == remote_fp:
        return Classification("up-to-date", "known" if baseline_known else "unknown")
    if not baseline_known or base_fp is None:
        return Classification("baseline-unknown", "unknown")
    if remote_fp == base_fp:
        return Classification("local-only", "known")
    if local_fp == base_fp:
        return Classification("remote-only", "known")
    return Classification("both-changed", "known")


@dataclass(frozen=True)
class ItemCheck:
    """One linked item, compared with the hub. ``remote`` is not persisted."""

    kind: Literal["agent", "team", "skill"]
    local_id: str
    name: str
    hub_id: str
    tenant_id: str | None
    verdict: Verdict
    classification: Classification | None = None
    local_fp: str | None = None
    remote_fp: str | None = None
    #: Fields of the row as read for this check — the ``L`` a merge is computed
    #: from, and what the apply re-verifies under the lock (B2.8.3).
    local: Mapping[str, Any] | None = None
    remote: Mapping[str, Any] | None = None
    base: Mapping[str, Any] | None = None
    #: The publisher a bundle row NAMED (``published_by``), when it named one.
    #: Carried so an apply can compare it with the link's persisted pin without a
    #: second fetch; ``None`` when the row named none.
    publisher: Mapping[str, Any] | None = None
    #: The record's explicit content state. ``absent`` means this link has no
    #: managed copy (subscribe-without-pull, or an unpulled copy): the check has
    #: no local side, and the runner/apply must never treat a merge as possible.
    content_state: Literal["present", "absent"] = "present"
    #: B4.3 failure class when ``verdict == "unavailable"``.
    reason: str = ""
    detail: str = ""
    #: The sub-class of ``reason``, kept OUT of ``reason`` so every consumer that
    #: compares ``reason`` / ``error_class`` with ``"no-credential"`` (the SYSTEMIC
    #: stop, the desktop route's sign-in answer) keeps matching. ``"rejected"``
    #: under ``no-credential`` means a credential WAS sent and the hub refused it
    #: (HTTP 401) -- see ``_failure_reason``.
    reason_subclass: str | None = None
    #: The confirmed link id when the baseline carries an identity (None for a
    #: legacy unknown-origin link). The runner keys per-link policy on it.
    link_id: str | None = None
    #: The OPAQUE remote revision (ETag token, quotes included) the fetched
    #: document was read at, when the response carried one. This is the value a
    #: conditional push must send as If-Match: it is what the merge derived from.
    #: None when the fetch path cannot expose one (the legacy agent zip pull),
    #: which makes a push fall back to the recorded baseline revision or refuse.
    remote_revision: str | None = None
    #: The server's ``sync_contract`` from this response, when present. Its
    #: observation is what makes a source's revision-CAS capability ATTESTED (the
    #: status store records it per source; eligibility reads that record).
    sync_contract: Mapping[str, Any] | None = None
    #: The NORMALIZED credential-free base this check's response actually came
    #: FROM (round-2 R14). The attestation is keyed by this, never by the link's
    #: recorded source: only the base that answered can be trusted for what the
    #: answer proved, and eligibility still requires it to equal the link's
    #: ``hub_source``.
    served_by: str | None = None


def _served_by(client: Any) -> str | None:
    """The normalized base a response actually came from (None when unreadable)."""

    from local_operator.hub_sync.identity import normalize_source

    try:
        return normalize_source(str(getattr(client, "base_url", "")).rstrip("/"))
    except Exception:  # noqa: BLE001 - an unreadable base cannot be credited to anyone
        return None


def _detail_read_auth(tenant: str | None) -> dict[str, bool]:
    """Credential keywords for a team/agent DETAIL read of a link in ``tenant``.

    An organization link (a tenant) is readable only as an entitled member, so
    it sends this client's bearer. A PUBLIC link (no tenant) must send NO
    credential at all: ``with_credential=False`` alone only drops the bearer,
    and ``requests`` would still attach an ambient ``~/.netrc`` entry for the
    hub's host as HTTP Basic auth. A public read that authenticates leaks the
    person's netrc secret to the hub on every update check, and its answer is
    then a signed-in answer mistaken for what the public is served -- the same
    hazard the legacy public-scope probe closed in #3813. ``credential_free``
    removes that header and refuses redirects (a followed redirect re-reads
    netrc for the target). A refused redirect on a team surfaces as an ordinary
    ``unavailable`` row; on an agent it is a failed detail read, which falls to
    the zip download -- and the public arm of that fallback is credential-free
    and redirect-refusing too (``check_hub_agents``). Public SKILL reads get
    the same guarantee from ``_fetch_skill``.

    One helper for both kinds and for the re-read after a scope repair (which
    runs these same checks on the now tenant-free row), so no public detail
    read can drift back to the leaky shape.
    """

    if tenant:
        return {"with_credential": True}
    return {"with_credential": False, "credential_free": True}


def _trusted_validator(record: prov.BaselineRecord) -> str | None:
    """The If-None-Match validator to send, or None when B cannot stand in for it.

    A 304 makes the check use the baseline's FIELDS as the hub's document, so the
    validator is only honest while those fields really are the document at that
    revision. Records written before the stale-baseline fix (2026-11-04) can
    break that: a revision advanced without its fields. Such a record is
    provable when the outbound receipt names the SAME revision with a DIFFERENT
    accepted document -- one revision cannot hold two documents, and the receipt
    is the server's own accepted copy. Then this check reads unconditionally (a
    full body, ~one manifest) so the stale fields can never be substituted as R;
    the next integration rewrites B consistently and the cheap path resumes.
    """

    revision = record.remote_revision
    outbound = record.outbound
    if not revision or outbound is None or outbound.remote_revision != revision:
        return revision
    try:
        agrees = prov.fingerprint_snapshot(
            record.kind, dict(outbound.accepted_fields)
        ) == prov.fingerprint_snapshot(record.kind, dict(record.fields))
    except Exception:  # noqa: BLE001 - an unprovable pair is not trusted as a 304 stand-in
        agrees = False
    return revision if agrees else None


def _remote_meta(document: Mapping[str, Any]) -> tuple[str | None, Mapping[str, Any] | None]:
    """``(revision, sync_contract)`` from a hub detail/preview result, tolerantly.

    The revision token is copied VERBATIM (it is an opaque ETag including its
    quotes); the sync contract is passed through only when it is a mapping. Both
    are additive response facts -- an older server that omits them yields
    ``None``s, which the push side treats as unverifiable (refuse, never an
    unconditional write).
    """

    revision = document.get("revision")
    contract = document.get("sync_contract")
    return (
        str(revision) if isinstance(revision, str) and revision else None,
        contract if isinstance(contract, Mapping) else None,
    )


def _status_of(error: BaseException) -> int | None:
    return getattr(error, "status_code", None)


def _auth_rejected(error: BaseException) -> bool:
    """Whether the hub answered HTTP 401 anywhere along the cause chain.

    The team and skill clients raise ``APIError`` carrying ``status_code``; the
    legacy agent download wraps the ``requests.HTTPError`` in a bare
    ``RuntimeError`` ("Failed to download agent ... 401 Client Error"), so the
    status lives only on ``__cause__.response``. Both shapes reached the
    operator's store as counted ``hub-error`` rows (qa-tester, 2026-11-11).
    """

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(current, "status_code", None)
        if status is None:
            status = getattr(getattr(current, "response", None), "status_code", None)
        if type(status) is int and status == 401:
            return True
        current = current.__cause__ or current.__context__
    return False


def _split_reason(reason: str) -> tuple[str, str | None]:
    """``"no-credential/rejected"`` -> ``("no-credential", "rejected")``.

    ``_failure_reason`` returns one string so its callers and tests keep their
    2-tuple; the arms split it here into ``ItemCheck.reason`` (the class every
    consumer compares) and ``ItemCheck.reason_subclass``.
    """

    cls, _, sub = reason.partition("/")
    return cls, sub or None


#: Transport failures by the phrase a person can act on, most specific first (a
#: ``ConnectTimeout`` is both a ``Timeout`` and a ``ConnectionError`` in
#: ``requests``, and an ``SSLError`` is a ``ConnectionError``). Matched by class
#: NAME across the cause chain so this module needs neither ``requests`` nor
#: ``httpx`` -- the agent, team and skill fetchers use different transports.
_TRANSPORT_PHRASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("ConnectTimeout",), "the connection timed out"),
    (("ReadTimeout", "ReadTimeoutError"), "the hub did not answer in time"),
    (
        # ``TimeoutError`` is the builtin (and ``socket.timeout`` on 3.10+): a
        # client that lets the raw socket error escape names none of the others.
        ("Timeout", "TimeoutException", "PoolTimeout", "WriteTimeout", "TimeoutError"),
        "the request timed out",
    ),
    (("SSLError",), "the secure connection failed"),
    (("ProxyError",), "the proxy refused the connection"),
    (
        ("ConnectionError", "ConnectError", "NetworkError", "RemoteProtocolError"),
        "the connection failed",
    ),
)


def _cause_chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain and len(chain) < 8:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _class_names(exc: BaseException) -> set[str]:
    """Names of ``exc``'s classes, with ``TimeoutError`` meaning only the builtin.

    urllib3 defines its OWN ``urllib3.exceptions.TimeoutError``, the base of
    ``ConnectTimeoutError`` and therefore of ``NewConnectionError`` -- which is
    what a refused port, a DNS failure or a dead proxy raises. Matching that by
    name sent every one of them to "the request timed out" (round-2 R2-1), so
    the name counts only for ``builtins.TimeoutError`` (``socket.timeout``).
    """

    return {
        cls.__name__
        for cls in type(exc).__mro__
        if cls.__name__ != "TimeoutError" or cls is builtins.TimeoutError
    }


def _transport_phrase(error: BaseException) -> tuple[str, str] | None:
    """``(phrase, exception class)`` for a request that never got a response.

    The phrase table is the OUTER loop so "most specific first" holds across the
    WHOLE chain: ``APIError -> ConnectionError -> ReadTimeoutError`` is a read
    timeout, not "the connection failed" just because the shallower wrapper was
    visited first.
    """

    chain = [(exc, _class_names(exc)) for exc in _cause_chain(error)]
    for candidates, phrase in _TRANSPORT_PHRASES:
        for exc, names in chain:
            if names.intersection(candidates):
                return phrase, type(exc).__name__
    return None


#: C0 controls and DEL. A hub body is untrusted text that ends up in a person's
#: terminal via the live report: an ANSI escape, CR (line overwrite), LF or NUL
#: must not survive into it. Each becomes a SPACE, not a deletion, so
#: ``"line one\nline two"`` stays two words apart.
_CONTROL_CHARS = dict.fromkeys([*range(0x20), 0x7F], " ")


def _plain(text: str) -> str:
    """``text`` with control characters replaced by a space and whitespace collapsed."""

    return " ".join(text.translate(_CONTROL_CHARS).split())


def _failure_reason(
    error: BaseException, *, kind: str = "", hub_id: str | None = None
) -> tuple[str, str]:
    """``(error_class, sentence)`` for a failed fetch (credentials are scrubbed upstream).

    THE SENTENCE MUST SAY WHY. The clients raise ``APIError`` from a
    ``RequestException`` and, when the request got NO response (a timeout, a
    refused or reset connection), keep only their generic fallback -- "Could not
    pull the team from the Radient Agent Hub" -- with ``status_code=None``. That
    exact sentence is what an org team link stored (radientdev, 2026-10-28)
    while the same GET answered 200 on every later read: the transport cause
    lived only in ``__cause__``, which nothing read or logged, so neither the
    sidebar nor the operator could tell a blip from a broken link. This reads
    the cause chain and names it, and states the HTTP status plus the hub's own
    message when there WAS a response. The class name goes to the log, never
    the raw transport text (it carries URLs and pool internals, not prose).

    ``kind`` and ``hub_id`` (``agent``/``team``/``skill`` and the hub-supplied
    id) are the only identity the log line carries, so one dead hub does not
    log N identical lines; both are non-secret. The id comes from a hub
    document and is not guaranteed to be a UUID, so it is control-stripped and
    truncated before it reaches the log (a newline would forge a log line).
    """

    subject = _plain(" ".join(part for part in (kind, hub_id) if part))[:128] or "unknown item"
    status = _status_of(error)
    text = _plain(str(error))
    if status == 404 or "404" in text[:200] and "Not Found" in text:
        return (
            "hub-item-missing",
            "the hub no longer lists this item, or this account cannot see it",
        )
    if _auth_rejected(error):
        # A 401 IS A SIGN-IN FACT, NOT A HUB FAILURE (operator report, 2026-11-11).
        # The startup tick can run before the Radient token is refreshed or
        # loaded; every org link then answered 401 and was stored as a COUNTED
        # ``hub-error`` -- red "Retry" marks on ten teams, and a both-changed row
        # (radientdev) that climbed past MAX_ATTEMPTS and retired its automatic
        # retry for good. ``no-credential`` is the class built for this: uncounted,
        # never "failed" in the projections, withdrawn by a later login, and
        # retired by the first successful fetch. The ``rejected`` sub-class keeps
        # the hub's own sentence so the tooltip can say a credential WAS sent and
        # refused, which is different from "you are not signed in". 403 stays a
        # refusal: it is an entitlement answer (``team_plan_required``), not a
        # credential the next refresh can fix.
        logger.warning("hub fetch rejected the sign-in: HTTP 401 for %s", subject)
        reason = text if "HTTP 401" in text else f"HTTP 401: {text}"
        return "no-credential/rejected", f"the hub did not accept the sign-in ({reason[:200]})"
    # ``bool`` is an ``int`` subclass; ``True`` is not an HTTP status.
    if type(status) is int and 100 <= status <= 599:
        logger.warning(
            "hub fetch refused: HTTP %s (%s) for %s", status, type(error).__name__, subject
        )
        # ``text`` is the hub's designed ``error`` string, or the client's
        # fallback already suffixed "(HTTP n)"; do not say the status twice.
        reason = text if f"HTTP {status}" in text else f"HTTP {status}: {text}"
        # Only a 4xx is the hub declining the request; a 5xx is the hub failing.
        verb = "refused the request" if 400 <= status < 500 else "returned an error"
        return "hub-error", f"the hub {verb} ({reason[:200]})"
    transport = _transport_phrase(error)
    if transport is not None:
        phrase, cause = transport
        logger.warning("hub fetch got no response: %s (%s) for %s", phrase, cause, subject)
        return "hub-error", f"could not reach the hub: {phrase} ({text[:160]})"
    logger.warning("hub fetch failed: %s for %s", type(error).__name__, subject)
    return "hub-error", f"could not reach the hub: {text[:200]}"


# -- agent arm -----------------------------------------------------------------------------


def _agent_fields(instructions: str, description: str) -> dict[str, str]:
    return {"instructions": norm(instructions), "description": norm(description)}


def check_hub_agents(
    registry: Any,
    *,
    client_for_tenant: ClientFor,
    names: Sequence[str] | None = None,
    only_ids: "set[str] | None" = None,
    fetch: Callable[..., tuple[str, str]] | None = None,
) -> list[ItemCheck]:
    """Compare every hub-pulled agent (or the named ones) with its listing.

    Baseline resolution (A2.3): the record if present; else, when the row still
    equals its pulled fingerprint (``hub_sha256:`` tag, legacy or canonical form),
    B := L exactly and the record is written lazily; else the baseline is unknown
    and the item is check-only.
    """

    from local_operator.agents import (
        HUB_SHA256_PREFIX,
        _fetch_hub_profile,
        hub_origin,
        marker_value,
    )

    fetcher = fetch or _fetch_hub_profile
    wanted = {str(n).strip().lower() for n in names} if names else None
    config_dir = Path(registry.config_dir)
    rows = [
        a
        for a in registry.list_agents()
        if hub_origin(a) is not None
        and (wanted is None or str(a.name or "").strip().lower() in wanted)
        and (only_ids is None or a.id in only_ids)
    ]
    rows.sort(key=lambda a: str(a.name or "").lower())
    checks: list[ItemCheck] = []
    for agent in rows:
        hub_id = hub_origin(agent) or ""
        name = str(agent.name or "")
        record = prov.read_baseline(config_dir, "agent", agent.id)
        tenant = record.tenant_id if record else None
        try:
            local_text = registry.get_agent_system_prompt(agent.id)
        except Exception as error:  # noqa: BLE001 - one row never ends the run
            checks.append(
                ItemCheck(
                    "agent",
                    agent.id,
                    name,
                    hub_id,
                    tenant,
                    "unavailable",
                    reason="hub-error",
                    detail=f"could not read the local row: {error}",
                )
            )
            continue
        local = _agent_fields(local_text, str(agent.description or ""))
        local_fp = prov.fingerprint_agent(local["instructions"], local["description"])

        client = client_for_tenant(tenant)
        if client is None:
            checks.append(
                ItemCheck(
                    "agent",
                    agent.id,
                    name,
                    hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="no-credential",
                    detail="no Radient credential is available for this item",
                )
            )
            continue
        # ONE CONSISTENT SNAPSHOT (round-3 R18): the hub DETAIL read carries the
        # agent's instructions+description AND its revision+sync_contract in ONE
        # response (server source: internal/responses/agent.go AgentResponse), so
        # the content a push merges from and the ETag it conditions on can never
        # come from two different moments -- the two-read shape let a CAS write
        # silently erase an edit made between the reads. The legacy zip read
        # stays as the fallback; it cannot expose a revision, and a revision is
        # NEVER borrowed from a later read (that is the same hazard again).
        detail_payload: Mapping[str, Any] | None = None
        try:
            fetched = client.get_agent(hub_id, **_detail_read_auth(tenant))
        except Exception:  # noqa: BLE001 - the zip fallback below is the report
            fetched = None
        if isinstance(fetched, Mapping):
            # The hub's API-wide envelope is a mapping with ``result``; a flat
            # mapping (an older client or a test stub) is the result itself.
            inner = fetched.get("result")
            detail_payload = inner if isinstance(inner, Mapping) else fetched
        if detail_payload is not None and detail_payload.get("archived_at"):
            # ARCHIVED ON THE HUB: detail reads stay authorized and carry
            # ``archived_at`` while lists exclude the row. Surface it as its own
            # class (not a failed read): the remedy is restore, and a push would
            # be refused 409 item_archived.
            checks.append(
                ItemCheck(
                    "agent",
                    agent.id,
                    name,
                    hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="archived",
                    detail="this agent is archived on the hub; restore it before syncing",
                    served_by=_served_by(client),
                )
            )
            continue
        if detail_payload is not None and isinstance(detail_payload.get("instructions"), str):
            remote = _agent_fields(
                str(detail_payload.get("instructions") or ""),
                str(detail_payload.get("description") or ""),
            )
            revision, sync_contract = _remote_meta(detail_payload)
        else:
            # Content without a revision: the name-refusing push path, never an
            # unconditional write.
            try:
                if tenant:
                    text, desc = fetcher(
                        client, hub_id, with_credential=True, timeout=REQUEST_TIMEOUT_S
                    )
                else:
                    # The public arm of the zip fallback is held to the same
                    # rule as the detail read (``_detail_read_auth``): no
                    # credential, not even netrc's, and no redirect. It runs
                    # exactly when that read failed or lacked instructions --
                    # a refused 3xx included -- so leaving it ambient would
                    # move the leak here rather than close it.
                    text, desc = fetcher(
                        client, hub_id, timeout=REQUEST_TIMEOUT_S, credential_free=True
                    )
            except Exception as error:  # noqa: BLE001 - classified below
                reason, detail = _failure_reason(error, kind="agent", hub_id=hub_id)
                reason, subclass = _split_reason(reason)
                checks.append(
                    ItemCheck(
                        "agent",
                        agent.id,
                        name,
                        hub_id,
                        tenant,
                        "unavailable",
                        local_fp=local_fp,
                        local=local,
                        reason=reason,
                        reason_subclass=subclass,
                        detail=detail,
                    )
                )
                continue
            remote = _agent_fields(text, desc)
            revision, sync_contract = None, None
        remote_fp = prov.fingerprint_agent(remote["instructions"], remote["description"])
        served_by = _served_by(client)

        base_fields: Mapping[str, Any] | None = None
        base_fp: str | None = None
        if record is not None:
            base_fields, base_fp = record.fields, prov.fingerprint_fields("agent", record.fields)
        else:
            tag = marker_value(agent, HUB_SHA256_PREFIX)
            if tag and tag in (
                local_fp,
                prov.legacy_agent_fingerprint(local_text, str(agent.description or "")),
            ):
                # Unedited since the pull: B == L exactly, not a guess. Adopt lazily.
                base_fields, base_fp = local, local_fp
                prov.record_agent_baseline(
                    config_dir,
                    local_id=agent.id,
                    hub_id=hub_id,
                    instructions=local["instructions"],
                    description=local["description"],
                    tenant_id=None,
                    recorded_by="adopt",
                )
        classification = classify(
            base_fp, local_fp, remote_fp, baseline_known=base_fields is not None
        )
        checks.append(
            ItemCheck(
                "agent",
                agent.id,
                name,
                hub_id,
                tenant,
                (
                    "up-to-date"
                    if classification.state in ("up-to-date", "local-only")
                    else "available"
                ),
                classification=classification,
                local_fp=local_fp,
                remote_fp=remote_fp,
                local=local,
                remote=remote,
                base=base_fields,
                link_id=(
                    record.identity.link_id
                    if record is not None and record.identity is not None
                    else None
                ),
                remote_revision=revision,
                sync_contract=sync_contract,
                served_by=served_by,
            )
        )
    return checks


# -- team arm -----------------------------------------------------------------------------------


def team_fields_of(team: Any) -> dict[str, Any]:
    return prov.team_fields(
        description=team.description,
        manager=team.manager,
        members=team.members,
        instructions=team.instructions,
        project=team.project,
    )


def agent_inventory_complete(registry: Any) -> bool:
    """Whether an AGENT listing is authoritative enough to PRUNE status rows.

    ``AgentRegistry`` answers "no agents" for BOTH "there are none" and "I could not
    read them": a row whose ``agent.yml`` is unreadable is skipped and recorded in
    ``_incomplete_agent_dirs``, and a vanished ``agents_dir`` scans as empty. Pruning
    on either would delete the row of an item that still exists -- its retry
    schedule, timestamps and backup pointer with it -- so the caller asks this first
    and skips the prune when the answer is no.

    A MISSING ``agents_dir`` is not authoritative here, unlike an empty listing: the
    registry CREATES that directory when it is constructed, so a live registry that
    cannot see it is looking at a directory that vanished between the scan and this
    question, not at a profile that never had agents.

    The row twin of what ``prune``'s ``confirmed_absent`` guard already does for
    baselines: a listing that could not read an item never authorizes destroying
    what that item owned.
    """

    if getattr(registry, "_metadata_complete", True) is False:
        return False
    directory = getattr(registry, "agents_dir", None)
    if directory is None:
        return False
    try:
        # The directory must also be READABLE: ``Path.is_dir`` succeeds on an
        # unreadable one, and ``Path.exists`` below swallows EACCES, which would
        # turn "cannot list" into "nothing there".
        with os.scandir(directory):
            return True
    except OSError:  # noqa: BLE001 - an unreadable directory is not an authoritative one
        return False


def _absent(path: Path) -> bool:
    """True only when ``path`` does not exist (ENOENT).

    ``Path.exists()`` answers False on EACCES as of Python 3.14 -- the runtime this
    ships on -- so an ``agents/`` or ``hub/baselines`` directory a process may READ
    but not TRAVERSE makes every item under it look deleted, and its row pruned
    (round-3 m1). ``Path.exists`` also cannot tell that case from a real absence on
    older interpreters, so the decision is made here instead: only FileNotFoundError
    is absence; every other OSError -- and a path that cannot exist at all, such as
    a stored id carrying a NUL byte (round-4 m1) -- is UNKNOWN, which the callers
    answer by keeping the row.
    """

    try:
        os.stat(path)
        return False
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        # ValueError covers an id that can never be a path at all -- ``os.stat``
        # raises "embedded null character" for a stored ``local_id`` carrying a NUL
        # byte, before any syscall. A corrupted or hand-edited ``status.json`` can
        # hold one, and crashing here would abort EVERY full check and every runner
        # tick that retries it (round-4 m1). Keep is the conservative answer.
        return False


def agent_confirmed_gone(registry: Any, agent_id: str) -> bool:
    """True when the agent is DELETED, or still on disk but NO LONGER LINKED.

    The directory, not the baseline, is what proves an agent deleted: a delete
    removes the directory and KEEPS the baseline (round-1 E5), so a
    baseline-based answer would call a deleted agent live forever.

    A PRESENT directory can still be gone as a LINK. The desktop Tags editor lets
    a person remove ``hub:<id>``/``hub_sha256:<hex>`` like any other tag, and
    ``check_hub_agents`` enumerates only rows that still carry the marker; an
    unlinked row would otherwise never be listed, never confirmed gone, and keep
    its ``local-only`` row advertising unpublished changes for ever (round-3 M1).
    A definition the registry can READ and that names no hub origin is positive
    evidence of that state -- the same evidence ``check_hub_agents`` needs to stop
    listing it, so the two answers cannot disagree.

    Any doubt answers False: an unreadable definition (``get_agent`` raises), an
    id that cannot be a path segment, or a tree that cannot be listed.
    """

    agents_dir = getattr(registry, "agents_dir", None)
    if agents_dir is None or not agent_id or "/" in agent_id or agent_id.startswith("."):
        return False
    try:
        if not agents_dir.is_dir():
            return False
        if _absent(agents_dir / agent_id):
            # Confirmed gone from a tree that must also be LISTABLE: a directory
            # whose entries we may not enumerate cannot report an absence.
            with os.scandir(agents_dir):
                return True
    except OSError:
        return False
    try:
        row = registry.get_agent(agent_id)
    except Exception:  # noqa: BLE001 - an unreadable definition is unknown, never gone
        return False
    if row is None:
        return False
    from local_operator.agents import hub_origin

    return hub_origin(row) is None


def team_confirmed_gone(registry: Any, team_id: str) -> bool:
    """True only when ``teams/<id>`` is absent AND no swap-in-progress sibling exists.

    Any doubt (an unreadable directory, a hidden ``.<id>.*`` staging/backup entry
    from a save in flight, an id that cannot be a path segment) answers False, i.e.
    "keep the baseline".
    """

    teams_dir = getattr(registry, "teams_dir", None)
    if teams_dir is None or not team_id or "/" in team_id or team_id.startswith("."):
        return False
    try:
        if not teams_dir.is_dir() or not _absent(teams_dir / team_id):
            return False
        return not any(child.name.startswith(f".{team_id}.") for child in teams_dir.iterdir())
    except OSError:
        return False


def skill_confirmed_gone(config_dir: Path, local_id: str) -> bool:
    """True only when a skill link has NO baseline FILE (existence, not readability).

    ``iter_baselines`` skips a record it cannot read, which looks exactly like a
    link that is gone. The file still existing is the proof that it is not; only its
    ABSENCE -- from a directory the caller has already proved listable -- confirms
    the link was removed.
    """

    try:
        return _absent(prov.baseline_path(config_dir, "skill", local_id))
    except prov.BaselineError:
        return False


def check_hub_teams(
    registry: Any,
    *,
    client_for_tenant: ClientFor,
    names: Sequence[str] | None = None,
    only_ids: "set[str] | None" = None,
) -> list[ItemCheck]:
    """Compare every LINKED team (one with a baseline record) with the hub.

    A team with no record was never linked (pulled before this feature, or made
    locally) and is not touched. The whole document — briefs included — is one
    small JSON GET, so a team check is cheap. ``name`` is never compared: a hub
    rename must never rename the local row (A7).
    """

    config_dir = Path(registry.config_dir)
    wanted = {str(n).strip().lower() for n in names} if names else None
    teams = sorted(registry.list_teams(), key=lambda t: t.name.lower())
    # A baseline is what keeps a deleted brief section from being re-added, so it is
    # pruned only when the team is CONFIRMED gone on disk right now. The listing alone
    # is not authoritative: ``TeamRegistry._load`` skips a row whose directory is
    # mid-swap (the documented publish gap) and reads as EMPTY on an ``iterdir``
    # error, so a check racing a user's save would otherwise unlink the baseline and
    # silently unlink the team.
    prov.prune(
        config_dir,
        "team",
        {t.id for t in teams},
        confirmed_absent=lambda team_id: team_confirmed_gone(registry, team_id),
    )
    checks: list[ItemCheck] = []
    for meta in teams:
        if wanted is not None and meta.name.strip().lower() not in wanted:
            continue
        if only_ids is not None and meta.id not in only_ids:
            continue
        record = prov.read_baseline(config_dir, "team", meta.id)
        if record is None:
            continue
        tenant = record.tenant_id
        try:
            team = registry.get_team(meta.id)
        except Exception as error:  # noqa: BLE001
            checks.append(
                ItemCheck(
                    "team",
                    meta.id,
                    meta.name,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    reason="hub-error",
                    detail=f"could not read the local team: {error}",
                )
            )
            continue
        local = team_fields_of(team)
        local_fp = prov.fingerprint_team(local)
        client = client_for_tenant(tenant)
        if client is None:
            checks.append(
                ItemCheck(
                    "team",
                    meta.id,
                    meta.name,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="no-credential",
                    detail="teams need `lop login radient` (organization sign-in)",
                )
            )
            continue
        try:
            # Public baselines select the anonymous client. Optional-auth detail
            # reads must explicitly omit credentials rather than demanding a key,
            # and a public read must carry none at all -- not even netrc's.
            document = client.get_team(
                record.hub_id, timeout=REQUEST_TIMEOUT_S, **_detail_read_auth(tenant)
            )
        except Exception as error:  # noqa: BLE001
            reason, detail = _failure_reason(error, kind="team", hub_id=record.hub_id)
            reason, subclass = _split_reason(reason)
            checks.append(
                ItemCheck(
                    "team",
                    meta.id,
                    meta.name,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason=reason,
                    reason_subclass=subclass,
                    detail=detail,
                    served_by=_served_by(client),
                )
            )
            continue
        owner = str(document.get("tenant_id") or "")
        if document.get("archived_at"):
            checks.append(
                ItemCheck(
                    "team",
                    meta.id,
                    meta.name,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="archived",
                    detail="this team is archived on the hub; restore it before syncing",
                    served_by=_served_by(client),
                )
            )
            continue
        if tenant and owner and owner != tenant:
            # Same rule as the pull route's 409: never store under the wrong tenant.
            checks.append(
                ItemCheck(
                    "team",
                    meta.id,
                    meta.name,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="hub-error",
                    detail=f"the hub now reports this team under organization {owner}",
                    served_by=_served_by(client),
                )
            )
            continue
        remote = prov.team_fields(
            description=str(document.get("description") or ""),
            manager=str(document.get("manager") or ""),
            members=document.get("members"),
            instructions=str(document.get("instructions") or ""),
            project=str(document.get("project") or ""),
        )
        remote_fp = prov.fingerprint_team(remote)
        known = record.recorded_by != prov.UNKNOWN_BASELINE
        base_fp = prov.fingerprint_fields("team", record.fields) if known else None
        classification = classify(base_fp, local_fp, remote_fp, baseline_known=known)
        note = ""
        remote_name = str(document.get("name") or "")
        if remote_name and remote_name != meta.name:
            note = "remote-renamed"
        revision, sync_contract = _remote_meta(document)
        checks.append(
            ItemCheck(
                "team",
                meta.id,
                meta.name,
                record.hub_id,
                tenant,
                (
                    "up-to-date"
                    if classification.state in ("up-to-date", "local-only")
                    else "available"
                ),
                classification=classification,
                local_fp=local_fp,
                remote_fp=remote_fp,
                local=local,
                remote=remote,
                base=record.fields if known else None,
                link_id=record.identity.link_id if record.identity is not None else None,
                detail=note,
                remote_revision=revision,
                sync_contract=sync_contract,
                served_by=_served_by(client),
            )
        )
    return checks


@dataclass(frozen=True)
class Link:
    """A linked item, without any network: enough to order and bound a tick.

    ``link_id`` is present only when the record carries a confirmed source+scope
    (an identity). A legacy row with a hub id but no identity has ``link_id=None``
    and is enumerated by ``(kind, local_id)`` instead -- the two are never mixed.
    """

    kind: Literal["agent", "team", "skill"]
    local_id: str
    name: str
    hub_id: str
    tenant_id: str | None
    link_id: str | None = None

    @property
    def item_key(self) -> str:
        """The (kind, local_id) key a store row and a check both address by."""
        return f"{self.kind}:{self.local_id}"


def check_hub_skills(
    *,
    config_dir: Path,
    client_for_tenant: ClientFor,
    names: Sequence[str] | None = None,
    only_ids: "set[str] | None" = None,
    fetch: Callable[..., dict[str, Any]] | None = None,
) -> list[ItemCheck]:
    """Compare every LINKED skill (one with a baseline record) with the hub.

    A skill's local content lives in a managed alias directory, read through
    ``ManagedSkillStorage.snapshot`` (which recovers a crashed transaction first).
    The remote document is a strict manifest; its canonical projection is
    ``adapters.SkillAdapter.canonical_fields`` so a check and an outbound
    projection exclude the same local-only bytes. A skill with no baseline was
    never linked (or was made locally) and is not touched.

    A link whose record says ``content_state: absent`` has NO local side: the
    check still FETCHES the remote (that is the whole point of subscribing) and
    reports it as a normal ``available`` item, with no three-way comparison and
    no local fingerprint, instead of erroring on the missing directory. The
    absence is read from the record, never inferred from the filesystem -- a
    directory that is genuinely lost keeps the ``local-concurrent-edit`` error
    it always had.
    """

    from local_operator.clients.radient import NotModified
    from local_operator.hub_sync.adapters import SkillAdapter
    from local_operator.hub_sync.skill_storage import ManagedSkillStorage

    adapter = SkillAdapter()
    storage = ManagedSkillStorage(config_dir)
    wanted = {str(n).strip().lower() for n in names} if names else None
    checks: list[ItemCheck] = []
    for record in prov.iter_baselines(config_dir):
        if record.kind != "skill":
            continue
        alias = record.local_alias or record.local_id
        if wanted is not None and alias.strip().lower() not in wanted:
            continue
        if only_ids is not None and record.local_id not in only_ids:
            continue
        tenant = record.tenant_id
        absent = record.content_state == "absent"
        # FORM: a bundle link's baseline stores the archive manifest, and its
        # local reading is the managed directory's tree hash. The adapter already
        # dispatches on exactly this key, so the check reuses it instead of
        # re-reading a bundle as a text document (which would refuse every file
        # byte) -- design §8.2's fingerprints ARE those values.
        is_bundle = "bundle" in (record.fields or {})
        local: Mapping[str, Any] | None = None
        local_fp: str | None = None
        snapshot: Any = None
        if not absent:
            try:
                if is_bundle:
                    local = dict(adapter.snapshot(config_dir, record.local_id).fields)
                    local_fp = prov.fingerprint_snapshot("skill", local)
                else:
                    snapshot = storage.snapshot(record.local_id)
            except Exception as error:  # noqa: BLE001
                # A crashed unpull is settled from its own durable evidence. When
                # that settles the record to absent this is a normal absent check;
                # when it does not, the missing directory IS the error it has
                # always been (an unknown loss is never re-labelled as absence).
                try:
                    storage.recover_unpull(local_id=record.local_id)
                except Exception:  # noqa: BLE001 - one item's recovery never ends the tick
                    # A config-lock timeout or an unreadable marker is THIS
                    # item's failure: keep the original error and let the rest
                    # of the checks proceed.
                    logger.warning("could not settle unpull for %s", record.local_id, exc_info=True)
                settled = prov.read_baseline(config_dir, "skill", record.local_id)
                if settled is None or settled.content_state != "absent":
                    checks.append(
                        ItemCheck(
                            "skill",
                            record.local_id,
                            alias,
                            record.hub_id,
                            tenant,
                            "unavailable",
                            reason="local-concurrent-edit",
                            # ``detail`` is persisted (status.json last_error) and read
                            # by the model, so a catalogued LinkError from the storage
                            # (e.g. projection-unsupported) is re-rendered pinned to
                            # English instead of the active locale's ``str(error)``.
                            detail=f"could not read the local skill: {refusal_text_en(error)}",
                            link_id=(
                                record.identity.link_id if record.identity is not None else None
                            ),
                        )
                    )
                    continue
                record = settled
                absent = True
            else:
                if not is_bundle and snapshot is not None:
                    local = adapter.canonical_fields(snapshot.document.to_json())
                    local_fp = prov.fingerprint_snapshot("skill", local)
        client = client_for_tenant(tenant)
        if client is None:
            checks.append(
                ItemCheck(
                    "skill",
                    record.local_id,
                    alias,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="no-credential",
                    detail="skills need `lop login radient` (organization sign-in)",
                    link_id=record.identity.link_id if record.identity is not None else None,
                    content_state=record.content_state,
                )
            )
            continue
        fetcher = fetch or _fetch_skill
        conditional_match = False
        matched_revision: str | None = None
        # CONDITIONAL READ (client half of agent-server #175): revalidate against
        # the revision this link already holds -- the same baseline
        # ``remote_revision`` the push CAS sends as ``If-Match`` -- so an unchanged
        # row costs headers instead of the whole manifest (~55 KiB each across the
        # catalogue, hourly, per client). ``None`` (a first pull, or a legacy
        # baseline that recorded no revision) sends NO header: there is nothing to
        # revalidate against, and an unconditional 200 is the only honest read.
        try:
            document = fetcher(
                client,
                record.hub_id,
                timeout=REQUEST_TIMEOUT_S,
                if_none_match=_trusted_validator(record),
            )
        except NotModified as not_modified:
            # THE HUB SAYS THE REPRESENTATION WE HOLD IS STILL CURRENT, which is
            # the "remote equals baseline" case with zero bytes on the wire.
            # Continuing with the baseline fields as R takes the SAME downstream
            # path a 200 carrying identical bytes takes -- canonical projection,
            # name-space comparison, classification, merge, apply -- so a 304 can
            # never read as a change; `matched_revision` below keeps the revision
            # from advancing. It is emphatically NOT a failed check.
            document = dict(record.fields)
            conditional_match = True
            matched_revision = record.remote_revision or not_modified.etag
        except Exception as error:  # noqa: BLE001
            reason, detail = _failure_reason(error, kind="skill", hub_id=record.hub_id)
            reason, subclass = _split_reason(reason)
            checks.append(
                ItemCheck(
                    "skill",
                    record.local_id,
                    alias,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason=reason,
                    reason_subclass=subclass,
                    detail=detail,
                    link_id=record.identity.link_id if record.identity is not None else None,
                    served_by=_served_by(client),
                    content_state=record.content_state,
                )
            )
            continue
        if not conditional_match and isinstance(document, Mapping) and document.get("archived_at"):
            checks.append(
                ItemCheck(
                    "skill",
                    record.local_id,
                    alias,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="archived",
                    detail="this skill is archived on the hub; restore it before syncing",
                    link_id=record.identity.link_id if record.identity is not None else None,
                    served_by=_served_by(client),
                    content_state=record.content_state,
                )
            )
            continue
        try:
            remote = adapter.canonical_fields(document)
        except Exception as error:  # noqa: BLE001 - one bad payload stays ONE item
            # A malformed/unknown-key remote payload is a named per-item
            # 'unavailable', never an exception out of check_items: before this
            # guard, ONE metadata key in a skill GET crashed the whole tick and
            # took the agent/team checks with it (round-2 QN1).
            checks.append(
                ItemCheck(
                    "skill",
                    record.local_id,
                    alias,
                    record.hub_id,
                    tenant,
                    "unavailable",
                    local_fp=local_fp,
                    local=local,
                    reason="invalid-remote-manifest",
                    detail=str(error)[:200],
                    link_id=record.identity.link_id if record.identity is not None else None,
                    served_by=_served_by(client),
                    content_state=record.content_state,
                )
            )
            continue
        remote_fp = prov.fingerprint_snapshot("skill", remote)
        revision, sync_contract = _remote_meta(document)
        if conditional_match:
            # A 304 has no body, so no ``revision``/``sync_contract`` keys to read.
            # The revision is the one the hub just CONFIRMED as current -- the
            # value we already held, never an advance -- and a contract can only be
            # observed in a body, so this response records none (the per-source
            # attestation stays exactly as the last real response left it).
            revision = matched_revision
        publisher = _document_publisher(document)
        if absent:
            # NO LOCAL SIDE TO COMPARE. The remote is reported as AVAILABLE, which
            # is the action the operator still has to take (an explicit pull);
            # calling it up-to-date would hide that nothing is installed.
            checks.append(
                ItemCheck(
                    "skill",
                    record.local_id,
                    alias,
                    record.hub_id,
                    tenant,
                    "available",
                    local_fp=None,
                    remote_fp=remote_fp,
                    local=None,
                    remote=remote,
                    base=None,
                    link_id=record.identity.link_id if record.identity is not None else None,
                    remote_revision=revision,
                    sync_contract=sync_contract,
                    served_by=_served_by(client),
                    content_state="absent",
                    publisher=publisher,
                )
            )
            continue
        if local is None or local_fp is None:
            # Unreachable by construction: an absent row continued above, and a
            # present row loaded its snapshot. The guard is what keeps the
            # compare/merge path from ever running without a local side.
            continue
        # Source-name space: the local alias is display-only, but the manifest
        # name is part of the document the engine fingerprints and merges. Rename
        # the LOCAL copy's name to the remote spelling for comparison so a local
        # alias rename is not an eternal both-changed, and so the merge/write
        # layer speaks one name; the write re-renders the alias (see _apply_skill).
        remote_name = str(document.get("name") or "")
        if not is_bundle and remote_name and str(local.get("name") or "") != remote_name:
            from local_operator.hub_sync.skill_document import SkillDocument

            local = SkillDocument.from_json(dict(local)).with_name(remote_name).to_json()
            local_fp = prov.fingerprint_snapshot("skill", local)
        known = record.recorded_by != prov.UNKNOWN_BASELINE
        base_fp = prov.fingerprint_fields("skill", record.fields) if known else None
        classification = classify(base_fp, local_fp, remote_fp, baseline_known=known)
        checks.append(
            ItemCheck(
                "skill",
                record.local_id,
                alias,
                record.hub_id,
                tenant,
                (
                    "up-to-date"
                    if classification.state in ("up-to-date", "local-only")
                    else "available"
                ),
                classification=classification,
                local_fp=local_fp,
                remote_fp=remote_fp,
                local=local,
                remote=remote,
                base=record.fields if known else None,
                link_id=record.identity.link_id if record.identity is not None else None,
                remote_revision=revision,
                sync_contract=sync_contract,
                served_by=_served_by(client),
                content_state=record.content_state,
                publisher=publisher,
            )
        )
    return checks


def _document_publisher(document: Mapping[str, Any]) -> dict[str, str] | None:
    """The publisher a hub row NAMED (``published_by``), or None when it named none.

    ``published_by.account_id`` is the binding value (design §6.2); a display
    name is user-controlled and therefore optional. A missing object is None and
    the CALLERS refuse or skip -- this never falls back to a top-level
    ``account_id``, which in some envelopes is the requester's.
    """

    raw = document.get("published_by")
    if not isinstance(raw, Mapping):
        return None
    account_id = raw.get("account_id")
    if not isinstance(account_id, str) or not account_id.strip():
        return None
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        metadata = document.get("account_metadata")
        candidate = metadata.get("name") if isinstance(metadata, Mapping) else None
        name = candidate if isinstance(candidate, str) else ""
    publisher = {"id": account_id.strip()}
    if name.strip():
        publisher["name"] = name.strip()
    return publisher


def _fetch_skill(
    client: Any,
    skill_id: str,
    *,
    timeout: float,
    if_none_match: str | None = None,
) -> Mapping[str, Any]:
    """Default skill fetch: the client's manifest pull, through the tested seam.

    PUBLIC skill rows are readable UNAUTHENTICATED -- the server registers
    ``GET /v1/skills/:skillid`` behind optionalAuth (routes.go:453, checked at
    agent-server@bdd03ab) -- so the anonymous client must not demand a key while
    the signed-in client still carries its bearer (an org row answers 404 to
    anyone who cannot prove membership). Before this, a public skill link was
    'unavailable: Radient API key is required' with zero requests (round-2 QN3).

    ``if_none_match`` is the validator the caller holds (this link's baseline
    revision). The client turns a match into ``NotModified`` -- HTTP 304, no
    body -- and this seam passes that through untouched: translating it here
    would hide the one fact the caller needs, that the row did not move.

    The anonymous client is the one ``client_for_tenant`` returns for a PUBLIC
    link, and its read is ``credential_free`` -- no ambient ``~/.netrc`` Basic
    auth either -- for the reason ``_detail_read_auth`` gives for teams and
    agents. Keyed on the client (not a tenant) so this seam keeps its
    signature for injected fetchers.
    """

    send_bearer = bool(getattr(client, "api_key", None))
    if send_bearer:
        return client.get_skill(
            skill_id, timeout=timeout, if_none_match=if_none_match, with_credential=True
        )
    return client.get_skill(
        skill_id,
        timeout=timeout,
        if_none_match=if_none_match,
        with_credential=False,
        credential_free=True,
    )


def list_links(agent_registry: Any, team_registry: Any) -> list[Link]:
    """Every linked agent (``hub:`` tag) and team (baseline record). Local reads only."""

    from local_operator.agents import hub_origin

    links: list[Link] = []
    config_dir = Path((agent_registry or team_registry).config_dir)
    if agent_registry is not None:
        for agent in agent_registry.list_agents():
            hub_id = hub_origin(agent)
            if hub_id is None:
                continue
            record = prov.read_baseline(config_dir, "agent", agent.id)
            links.append(
                Link(
                    "agent",
                    agent.id,
                    str(agent.name or ""),
                    hub_id,
                    record.tenant_id if record else None,
                    link_id=(
                        record.identity.link_id
                        if record is not None and record.identity is not None
                        else None
                    ),
                )
            )
    if team_registry is not None:
        for team in team_registry.list_teams():
            record = prov.read_baseline(config_dir, "team", team.id)
            if record is not None:
                links.append(
                    Link(
                        "team",
                        team.id,
                        team.name,
                        record.hub_id,
                        record.tenant_id,
                        link_id=record.identity.link_id if record.identity is not None else None,
                    )
                )
    # SKILLS: a linked skill IS one with a baseline record; the alias lives on the
    # record, not on a registry row. One kind adapter's worth of enumeration, kept
    # here so the runner sees skills through the SAME link list as agents/teams.
    for record in prov.iter_baselines(config_dir):
        if record.kind != "skill":
            continue
        links.append(
            Link(
                "skill",
                record.local_id,
                record.local_alias or record.local_id,
                record.hub_id,
                record.tenant_id,
                link_id=record.identity.link_id if record.identity is not None else None,
            )
        )
    return links
