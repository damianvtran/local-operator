"""Session-side client for the browser bridge's authenticated HTTP leg."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from local_operator import browser_files
from local_operator.browser_bridge import state as state_store
from local_operator.browser_bridge.protocol import (
    COMMAND_TIMEOUTS,
    ORIGIN_PROMPT_WINDOW_S,
    PROTO_VERSION,
    ErrorCode,
    ErrorDetail,
    Request,
    Response,
    extension_older,
)

#: Slack on top of the daemon's worst-case budget so scheduling jitter and the
#: daemon's own response serialization never push a legitimate typed answer
#: past the client's deadline.
_CLIENT_TIMEOUT_MARGIN_S = 5.0

#: Model-facing copy for the codes whose remedy is EXTENSION-specific. Kept as
#: the public ``ERROR_MESSAGES`` name because every existing consumer (and the
#: tool's `_bridge_absent_result`) means "the extension host's table", and the
#: UI host's table below is a partial OVERRIDE rather than a parallel universe:
#: the shared codes (`tab_closed`, `nav_failed`, `busy`, `tab_limit`, …) keep
#: one spelling for every host, because two spellings of the same fact is how
#: copy drifts.
_EXTENSION_ERROR_MESSAGES = {
    ErrorCode.EXTENSION_DISCONNECTED: (
        "browser extension not connected: the bridge daemon is running but no browser is "
        "attached. Ask the user to open their browser (the extension reconnects automatically), "
        "or check the extension is enabled."
    ),
    ErrorCode.NOT_PAIRED: (
        "browser bridge not paired: run 'lop browser pair' now, then write the 6-digit code "
        "it prints into your reply (bold, before any other tool call) and tell the user to "
        "type it in the Local Operator tab or extension in their browser. Do not ask them to "
        "open the popup first. Retry once they say it is paired."
    ),
    ErrorCode.DEBUGGER_CONFLICT: (
        "cannot drive the tab: DevTools (or another debugger) is attached to it. Ask the "
        "user to close DevTools on that tab."
    ),
    ErrorCode.BUSY: "the browser bridge is busy with another command; retry this action once.",
    ErrorCode.EXTENSION_UNRESPONSIVE: (
        # Every clause names an action that measurably works. The remedy it leads
        # to is the one with a measurement behind it: toggling the extension OFF
        # then ON in `chrome://extensions` reloads the wedged worker and
        # PRESERVES pairing (verified on real hardware — GUIDE, "failure UX").
        #
        # The previous text sent the reader to "retry in a few seconds", which
        # landed on EXTENSION_DISCONNECTED — "no browser is attached… ask the
        # user to open their browser" — for a browser that is open, i.e. the
        # exact misdirection class this code exists to remove (design D1). The
        # daemon no longer answers with that string during the cooling-off
        # window either (see `_drop_unproven_link` / `LINK_DROP_TTL_S`), so a
        # retry now lands here or on a live link.
        #
        # "toggle … OFF then ON" rather than "reload": chrome://extensions also
        # offers Update and Remove right there, and only the toggle has a
        # measurement attached (design D7).
        #
        # Deliberately NOT reusing EXTENSION_DISCONNECTED's copy.
        "the browser extension is attached and paired but has stopped answering, so the "
        "browser cannot be driven. Retry once in a few seconds. If the same action fails "
        "again the worker is wedged and only a reload clears it: ask the user to toggle "
        "the Local Operator extension OFF then ON in chrome://extensions — pairing is "
        "preserved, but open tab handles, snapshot refs and pending site decisions are "
        "lost, so re-'open' and re-'snapshot' afterwards. A daemon restart does not help."
    ),
    ErrorCode.PROTO_MISMATCH: (
        "browser bridge protocol mismatch: update Local Operator and the browser extension, "
        "then restart the bridge daemon."
    ),
}

#: The extension host's table, under its historical public name.
ERROR_MESSAGES = _EXTENSION_ERROR_MESSAGES

#: Codes whose remedy differs on the UI host. ADDITIVE: every code absent here
#: falls through to the shared table above. The ones overridden are exactly the
#: codes that name a remedy only the extension has (open your browser, toggle
#: the extension in `chrome://extensions`, `lop browser install`) — telling the
#: user of a running desktop app to install or restart a daemon they do not have
#: is the misdirection class this table exists to remove.
_UI_ERROR_MESSAGES = {
    ErrorCode.EXTENSION_DISCONNECTED: (
        "the Local Operator desktop app's browser host has no browser tab attached. "
        "Ask the user to open a browser tab in the app, then retry."
    ),
    ErrorCode.NOT_PAIRED: (
        "the Local Operator desktop app's browser host is not authenticated for this "
        "session. Ask the user to restart the desktop app, then retry."
    ),
    ErrorCode.EXTENSION_UNRESPONSIVE: (
        "the Local Operator desktop app's browser host is running but has stopped "
        "answering, so the browser cannot be driven. Retry once; if the same action "
        "fails again, ask the user to restart the desktop app — tab handles, snapshot "
        "refs and pending site decisions are lost with it, so re-'open' and "
        "re-'snapshot' afterwards."
    ),
    ErrorCode.PROTO_MISMATCH: (
        "the Local Operator desktop app's browser host speaks a different bridge "
        "protocol than this Local Operator. Update the desktop app or Local Operator, "
        "then retry."
    ),
}


def error_messages(host: str) -> dict[ErrorCode, str]:
    """The message table for one host: shared codes plus that host's overrides."""
    if host == HOST_UI:
        return {**_EXTENSION_ERROR_MESSAGES, **_UI_ERROR_MESSAGES}
    return _EXTENSION_ERROR_MESSAGES


#: The one `extension_disconnected` shape that is NOT "no browser is attached":
#: the daemon's wire fence detected that the extension REPLACED its connection
#: while a command was in flight (see `daemon.py`'s `_admit`/`_complete` send and
#: response fences). The browser is open and the worker has already re-dialled,
#: so "ask the user to open their browser" names an action that does not apply
#: and `lop browser install` is not even in scope — it resolves itself in about a
#: second (design D3-3). Selected by the `phase` the daemon carries, because the
#: code alone cannot tell this apart from a genuinely absent browser.
REPLACED_PHASE = "replaced"
REPLACED_PHASE_MESSAGE = (
    "the browser extension replaced its connection while this command was in flight, so the "
    "command was never answered. The browser is open and reconnected — retry the action; no "
    "user action is needed."
)


class BridgeError(RuntimeError):
    def __init__(self, code: ErrorCode, message: str, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data or {}


class BridgeUnreachable(RuntimeError):
    pass


class HostPreDeliveryFailure(BridgeUnreachable):
    """The command was not dispatched; a UI rediscovery may safely retry once.

    Never use for read/write timeout or mid-request disconnect: those can follow
    a side effect. The extension client preserves its existing no-retry behavior.
    """


#: The two host identifiers the copy and the client seam are parameterised by.
#: Strings rather than an enum because the same spelling travels outside Python —
#: in the `ui:`/`bridge:` surface prefixes and in the resource record's `host`
#: field — so there is one spelling shared by the tool, the record and the tests.
HOST_EXTENSION = "extension"
HOST_UI = "ui"


@dataclass(frozen=True)
class HostCopy:
    """One host's sentences for the transport failures `HostClient.call` raises.

    A per-host record rather than an `if host == …` spray inside `call`, because
    each of these five sentences is a claim about WHICH PROCESS the reader should
    go and look at, and a reader told to restart the wrong one is worse off than
    one told nothing. The extension strings are byte-identical to what the
    client raised before this seam existed.
    """

    #: What to call the thing that did not answer, in prose.
    label: str
    #: There is no live discovery record at all.
    no_state: str
    #: The record exists but its socket is not answering (refused/died/reset).
    not_answering: str
    #: Connected, accepted the command, never answered within the budget.
    timeout: str
    #: The record's key was rejected (HTTP 401).
    rejected_key: str
    #: A 2xx whose body is not a valid Response envelope.
    invalid_response: str


HOST_COPY: dict[str, HostCopy] = {
    HOST_EXTENSION: HostCopy(
        label="browser bridge",
        no_state=(
            "browser bridge unreachable: no live daemon state. Run 'lop browser status'; "
            "'lop browser install' starts it."
        ),
        not_answering=(
            "browser bridge unreachable: the daemon at 127.0.0.1:{port} is not "
            "answering. Run 'lop browser status'; 'lop browser install' starts it."
        ),
        timeout=(
            "the browser bridge accepted '{method}' but did not answer within "
            "{timeout:.0f}s. The command may be stuck in the browser — e.g. waiting "
            "on a site-permission decision in the extension popup. Ask the user to "
            "check the extension popup before restarting anything."
        ),
        rejected_key=(
            "browser bridge rejected its state-file key; restart with 'lop browser restart'."
        ),
        invalid_response="browser bridge returned an invalid response (HTTP {status}).",
    ),
    HOST_UI: HostCopy(
        # Deliberately never says "run 'lop browser install'": the bridge daemon is
        # not what this host is, and installing it changes nothing about an app
        # that is closed (design, failure-UX table).
        label="Local Operator desktop app's browser host",
        no_state=(
            "the Local Operator desktop app's browser host is unavailable: no ready host "
            "record. The app may still be running with incomplete browser startup. "
            "Check its browser status before retrying; this does not prove the app is closed."
        ),
        not_answering=(
            "the Local Operator desktop app is no longer answering at 127.0.0.1:{port}; "
            "if you quit it, re-open it and retry."
        ),
        timeout=(
            "the Local Operator desktop app's browser host accepted '{method}' but did "
            "not answer within {timeout:.0f}s. The command may be waiting on a site "
            "decision in the app. Ask the user to check the app's browser tab before "
            "restarting anything."
        ),
        rejected_key=(
            "the Local Operator desktop app rejected the state-file key; ask the user to "
            "restart the app."
        ),
        invalid_response=(
            "the Local Operator desktop app's browser host returned an invalid response "
            "(HTTP {status})."
        ),
    ),
}


#: Ceiling on the confirmation probe below. It runs at most once per browser
#: action and ONLY when the cheap file check was about to condemn a daemon
#: whose pid is still alive, so it is never on the common path. Short because
#: a loopback /health answers in single-digit milliseconds; anything slower is
#: a daemon that is genuinely not serving.
HEALTH_PROBE_TIMEOUT_S = 1.5


def bridge_browser_available(root: Path | None = None) -> bool:
    """File-only "known-good right now" probe: no socket, no subprocess, never raises.

    Stays file-only on purpose: it runs while constructing EVERY session, where
    a socket round-trip would tax startup for every session on the machine. The
    stale-but-alive rescue lives in :func:`bridge_browser_reachable`, on the
    browser path.

    Use :func:`bridge_browser_advertisable` for tool GATING, which is a weaker
    commitment and must not hide a stale-but-alive daemon.
    """
    try:
        return state_store.available(root)
    except Exception:  # noqa: BLE001 - session startup must not fail on discovery
        return False


def bridge_browser_advertisable(root: Path | None = None) -> bool:
    """File-only gate for whether the `browser` TOOL is offered at all.

    Same cost and the same no-socket/no-subprocess contract as
    :func:`bridge_browser_available`, but it also accepts a STALE heartbeat
    whose pid is alive, so the RC2 rescue in ``execute_browser`` can actually
    be reached on a host with no cmux. See
    :func:`local_operator.browser_bridge.state.advertisable` for the full
    reasoning and the hot-path constraint it preserves.
    """
    try:
        return state_store.advertisable(root)
    except Exception:  # noqa: BLE001 - session startup must not fail on discovery
        return False


async def bridge_browser_reachable(
    root: Path | None = None,
    *,
    classified: tuple[state_store.Liveness, state_store.BridgeState | None] | None = None,
) -> bool:
    """Availability for the BROWSER PATH: file first, socket only to acquit.

    The file heartbeat is a proxy that lies in both directions, and when it
    lied the failure was silent and total: a daemon whose heartbeat writer had
    died kept serving ``/health`` while every session read the file, concluded
    the extension was gone, and fell back to cmux — disagreeing with
    ``lop browser status``, which reads the live socket. Nothing reconciled
    them, so both the agent and the user concluded a phantom tab held a lock.

    The contract that removes the contradiction, without slowing the common
    case:

    - ``FRESH``  → available. No probe (the overwhelmingly common path).
    - ``ABSENT`` → unavailable. No probe; there is nothing to acquit.
    - ``STALE``  → the file cannot tell, and the pid is alive, so spend ONE
      bounded ``/health`` request before condemning the bridge.

    A daemon that answers is available regardless of what the file says.

    ``classified`` lets a caller that has ALREADY classified the daemon pass
    its answer in, so one browser action performs one file read instead of
    several and the demotion diagnostic cannot describe a different reading
    than the decision it explains.
    """
    try:
        status, current = classified if classified is not None else state_store.liveness(root)
    except Exception:  # noqa: BLE001 - discovery must never raise at a call site
        return False
    if status is state_store.Liveness.FRESH:
        return True
    if status is not state_store.Liveness.STALE or current is None:
        return False
    return await _health_ok(current.port)


async def _health_ok(port: int) -> bool:
    """One bounded loopback /health probe; any failure means "not reachable"."""
    try:
        async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
            response = await client.get(f"http://127.0.0.1:{port}/health")
        return response.status_code == 200 and bool(
            response.json().get("extension_connected", False)
        )
    except Exception:  # noqa: BLE001 - unreachable, malformed, or timed out
        return False


def _origin(value: str) -> str:
    parsed = urlsplit(value)
    return f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else value


def node_approval_steps(origin: str, url: str) -> str:
    """Model-facing ``origin_not_allowed`` on a HEADLESS NODE: the signed-card flow.

    The extension host's ordinary copy sends the operator to the extension
    popup, which nobody can reach in a node-managed headless Chrome (PR #3935
    round 1, U1). With operator-signed approvals (#3938) the same
    ``request_access`` call raises a card the operator answers on their OWN
    device instead (``tools/builtin._node_site_access``), so the steps are the
    usual ones minus the popup. English by design: tool results are
    model-facing, like every sibling here.
    """
    return (
        f"site {origin or '(unknown origin)'} is not allowed yet. Nobody can approve "
        f"anything inside this headless node's browser: call browser "
        f"action='request_access' url={url}, which raises a card the operator answers "
        "on their own device, signed with their operator key (do not write your own "
        f"ask for it), then action='await_access' url={url} until it returns allowed "
        "or denied. Never work around it with another browser (guide://browser "
        "'On a headless node')."
    )


def node_approval_unavailable(origin: str) -> str:
    """Model-facing: this node's EXTENSION cannot take a signed approval.

    ``request_access`` reached an extension that answered without an
    ``approval`` field — a build older than operator-signed approvals — so its
    prompt would sit in a popup nobody can reach (PR #3935 round 1, U1). The
    entry is withdrawn by the caller; the remedy is a current extension build.
    """
    return (
        f"site {origin or '(unknown origin)'} is not allowed, and this headless node's "
        "browser extension is too old to take the operator's signed approval, so "
        "nothing on this node can present the request. Do not work around it with "
        "another browser. Tell the operator which site you needed and why, that the "
        "node's browser needs `lop browser setup --node --repair --authorised-by "
        "'<who, when>'` with a current build, and stop the browser part of the task "
        "(guide://browser 'Headless nodes')."
    )


def _on_headless_node() -> bool:
    """Read once per process (``node_host.headless_node_once``); never raises.

    The first call runs ``loginctl`` synchronously (Linux only, 5 s cap) inside
    the async tool path; being cached, a host that joins a mesh after this
    process started keeps the user-machine copy until restart (round 2, R2-5).
    """
    try:
        from local_operator.browser_bridge import node_host

        return bool(node_host.headless_node_once())
    except Exception:  # noqa: BLE001 - copy selection must never break an error path
        return False


#: Where an approval decision lands, per host, for the sites that name it.
_APPROVAL_SURFACE = {
    HOST_EXTENSION: "the Local Operator extension popup",
    HOST_UI: "the Local Operator desktop app's browser tab",
}

#: `origin_denied` / `origin_prompt_pending` are the two codes whose remedy is
#: "go look at the consent UI", said in one sentence per host. Templates rather
#: than a fragment, because each is a whole claim about WHERE the user looks and
#: splicing a noun into one of them reads as machine copy.
_ORIGIN_DENIED_COPY = {
    HOST_EXTENSION: (
        " Do not retry the same origin; ask the user to allow it from the extension "
        "popup if it is needed."
    ),
    HOST_UI: (
        " Do not retry the same origin; ask the user to allow it in the Local Operator "
        "desktop app's browser tab if it is needed."
    ),
}
_ORIGIN_PROMPT_PENDING_COPY = {
    HOST_EXTENSION: "the extension is waiting for the user to approve this site in its popup.",
    HOST_UI: (
        "the Local Operator desktop app is waiting for the user to approve this site in "
        "its browser tab."
    ),
}

#: The one remedy that measurably clears a wedged browser side, per host. These
#: differ because the PROCESS differs: the extension is reloaded in
#: `chrome://extensions`, the app is restarted. Naming the other host's remedy is
#: not a cosmetic error — it sends the user to a page that cannot fix anything.
_WEDGE_REMEDY = {
    HOST_EXTENSION: (
        "ask the user to toggle the Local Operator extension OFF then ON in "
        "chrome://extensions (pairing is preserved)"
    ),
    HOST_UI: "ask the user to restart the Local Operator desktop app",
}

#: What the sentence's SUBJECT is called in prose: the thing that received a
#: command and did not answer it. Distinct from `HostCopy.label`, which names the
#: TRANSPORT ("browser bridge") for the fallback error line.
_HOST_SUBJECT = {
    HOST_EXTENSION: "the browser extension",
    HOST_UI: "the Local Operator desktop app's browser host",
}


#: How many candidates a miss may name. Five fits one screen and one line each;
#: the point is a correction, not a listing.
MAX_MISS_CANDIDATES = 5


def _element_not_found_copy(error: BridgeError) -> str:
    """The miss, plus the nearest real elements when the host could name them.

    THE MEASURED FAILURE this exists for: nine CSS guesses on GitHub's "Create
    GitHub App" form, each one a whole tool call, each answering only "element
    not found" — so the agent learned nothing and guessed again. A host that can
    see the accessibility tree answers with the elements that DO exist and the
    locator that names each one, which turns the same failure into one
    correction.

    Three shapes, in order of usefulness:
    1. the host named candidates → list them with their locators;
    2. the selector was not valid CSS (the host says so) → say that, and point at
       the locator forms, because "take a new snapshot" is the wrong advice for a
       syntax mistake;
    3. a plain miss → the historical sentence, unchanged.
    """
    message = f"element not found: {error.message}"
    raw = error.data.get("candidates")
    candidates = (
        [entry for entry in raw if isinstance(entry, dict)] if isinstance(raw, list) else []
    )
    lines: list[str] = []
    for entry in candidates[:MAX_MISS_CANDIDATES]:
        role = str(entry.get("role") or "")
        name = str(entry.get("name") or "")
        locator = str(entry.get("locator") or "")
        if not (role or name or locator):
            continue
        label = (
            f"{role} {json.dumps(name, ensure_ascii=False)}".strip()
            if role
            else json.dumps(name, ensure_ascii=False)
        )
        lines.append(f"  - {label}" + (f"  →  {locator}" if locator else ""))
    if lines:
        return (
            f"{message}. Closest matches in the accessibility tree:\n"
            + "\n".join(lines)
            + "\nRetry with one of those locators (they take a role/label/text and "
            "survive framework-generated ids), or take a snapshot for refs."
        )
    if "not valid" in error.message:
        return (
            f"{message}. Fix the selector — or name the element by what it IS: "
            'role=checkbox[name="Active"], label="Homepage URL", '
            'text="Create GitHub App".'
        )
    return f"{message}. Take a new snapshot and retry with a fresh ref."


#: An http(s) URL inside free text, up to the first whitespace or quote.
_MESSAGE_URL = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
#: Punctuation that ends a sentence rather than a URL. Stripped from the MATCH and
#: appended back after redaction, so `(see https://x.test/a).` keeps its `).`
#: while the URL itself is reduced. Inside a path, parentheses and brackets are
#: legitimate (`/wiki/Foo_(bar)`), which is why they are not excluded from the
#: match class (agent review round 6, R6-2).
_MESSAGE_URL_TRAILING = ".,;:)]}"


def _redact_message_urls(text: str) -> str:
    """Reduce every URL in an untrusted message to its safe, value-free shape."""

    def _safe(match: re.Match[str]) -> str:
        from urllib.parse import urlparse, urlunsplit

        from local_operator.tools.builtin import _network_safe_url

        raw = match.group(0)
        trailing = ""
        while raw and raw[-1] in _MESSAGE_URL_TRAILING:
            trailing = raw[-1] + trailing
            raw = raw[:-1]
        try:
            parsed = urlparse(raw)
        except ValueError:
            return "(a URL was withheld)" + trailing
        # `_network_safe_url` is the ONE renderer of a network URL in this
        # codebase; reusing it is what stops this path inventing a second rule.
        safe = _network_safe_url(
            urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""))
        )
        return (safe or "(a URL was withheld)") + trailing

    return _MESSAGE_URL.sub(_safe, text)


def is_extension_attach_refusal(error: BridgeError, *, host: str) -> bool:
    """Identify Chrome's typed refusal without trusting another host or the prose."""
    return (
        host == HOST_EXTENSION
        and error.code == ErrorCode.INTERNAL
        and error.data.get("undrivable_tab") == "different_extension"
    )


def format_error(
    error: BridgeError, *, action: str = "", surface: str = "", host: str = HOST_EXTENSION
) -> str:
    """Map every wire error to one actionable model-facing diagnostic.

    ``host`` selects the host-specific copy only. Both hosts speak the same wire
    and therefore raise the same codes; what differs is the remedy, because the
    process the reader has to go and look at differs. Every branch below is
    shared unless the sentence names chrome (`chrome://extensions`, the extension
    popup, `lop browser install`) — see `_APPROVAL_SURFACE`/`_WEDGE_REMEDY`.
    """
    messages = error_messages(host)
    label = HOST_COPY.get(host, HOST_COPY[HOST_EXTENSION]).label
    subject = _HOST_SUBJECT.get(host, _HOST_SUBJECT[HOST_EXTENSION])
    approval = _APPROVAL_SURFACE.get(host, _APPROVAL_SURFACE[HOST_EXTENSION])
    denied_copy = _ORIGIN_DENIED_COPY.get(host, _ORIGIN_DENIED_COPY[HOST_EXTENSION])
    pending_copy = _ORIGIN_PROMPT_PENDING_COPY.get(
        host, _ORIGIN_PROMPT_PENDING_COPY[HOST_EXTENSION]
    )
    remedy = _WEDGE_REMEDY.get(host, _WEDGE_REMEDY[HOST_EXTENSION])
    # Checked BEFORE the table: this code's own copy is the "no browser is
    # attached" one, and it is exactly wrong for a replaced wire — the browser is
    # open, mid-reconnect, and the command may simply be retried (design D3-3).
    if error.code == ErrorCode.EXTENSION_DISCONNECTED and error.data.get("phase") == REPLACED_PHASE:
        return REPLACED_PHASE_MESSAGE
    # Also before the table, and for the same reason: `proto_mismatch` on the UI
    # host is only actionable with BOTH numbers, and the table is a static string.
    # The wire key is `proto`, the name every other frame in this protocol uses
    # for it. No producer in THIS repo emits this code yet (the extension leg
    # validates at the socket instead), so the table's sentence is what usually
    # renders; this branch is what renders once a host reports its revision.
    if error.code == ErrorCode.PROTO_MISMATCH and host == HOST_UI:
        peer = error.data.get("proto")
        if peer is not None:
            return (
                "the Local Operator desktop app's browser host speaks bridge protocol "
                f"{peer}; this Local Operator speaks {PROTO_VERSION}. Update the "
                "desktop app or Local Operator, then retry."
            )
    if error.code == ErrorCode.CAPABILITY_UNSUPPORTED:
        # Same reason as the two branches above: the sentence depends on the
        # payload (which method, which build, whether any build could serve it),
        # so a static table entry cannot carry it.
        return _capability_message(error, host=host)
    cooperation = _COOPERATION_BUSY_COPY.get(str(error.data.get("reason") or ""))
    if error.code == ErrorCode.BUSY and cooperation:
        # Keyed by `data.reason` under the EXISTING `busy` code, never a new
        # one: a released session drops a code it does not know, and the worst
        # an older harness can do with these is print the table's generic busy
        # sentence and retry once. A plain `busy` (the per-tab lane held by
        # another command) has no reason and still falls through to the table.
        return cooperation
    record = _record_reason_message(error, str(error.data.get("reason") or ""))
    if record:
        # Keyed by `data.reason`, not by the code: every recording failure is a
        # distinct remedy, and the host's own English `message` is the fallback
        # for a reason this build does not know (D9). Rendered ahead of the
        # table so a generic `internal` sentence can never stand in for it.
        return record
    if error.code == ErrorCode.INTERNAL and error.data.get("reason") == "invalid_arguments":
        # The desktop host reports a refused argument (hover/press target shape)
        # as `internal` + this reason rather than a new ErrorCode: a code a
        # released daemon/session does not know hangs it. The harness validates
        # these arguments before sending, so this only renders for a host whose
        # rules are stricter or newer — and "the bridge broke" would be the wrong
        # reading of a plain bad argument.
        detail = str(error.message or "").strip()
        return (
            "the browser host rejected this call's arguments"
            + (f": {detail}" if detail else "")
            + ". Nothing was changed; fix the argument and retry."
        )
    if error.code in messages:
        return messages[error.code]
    if error.code == ErrorCode.TAB_CLOSED:
        if host == HOST_EXTENSION:
            # This code also covers a pruned or stale capability, not just a
            # physical tab removal. Do not infer one from the other.
            return (
                "This browser tab handle is no longer usable. The tab may still be open. "
                "Use 'open' with a URL to get a new tab."
            )
        return (
            f"browser tab {surface or '(unknown)'} is gone; dropped the handle. "
            "Use 'open' with a URL to get a new tab."
        )
    # Proto mismatch on the UI host names BOTH numbers when the peer reported
    # one, because "update the app or Local Operator" is not actionable without
    # knowing which side is behind. Implemented above the table lookup.
    if error.code == ErrorCode.ORIGIN_DENIED:
        # The network actions reuse `origin_denied` for a POLICY refusal that has
        # nothing to do with a navigation: a body scope that is not an exact
        # non-root URL, or a capture that belongs to another requester. The
        # navigation sentence ("a prompt went unanswered") sent an agent chasing
        # an approval that does not exist (QA finding, 2026-10-26), so the host's
        # own message is rendered when it has one for these actions.
        if action.startswith("network_") and str(error.message or "").strip():
            # Host copy is untrusted input on this path, so any URL it carries is
            # reduced to the same safe shape the metadata renderer uses: scheme,
            # host, path and query KEYS, never a value or a fragment. Today's
            # host messages are fixed strings; this is what keeps the contract
            # true if one ever quotes the refused URL (agent review round 4,
            # R4-1).
            return f"{_redact_message_urls(str(error.message))} Nothing was captured by this call."
        origin = str(error.data.get("origin") or _origin(str(error.data.get("url", ""))))
        return (
            f"navigation to {origin or '(unknown origin)'} was denied by the user (or the "
            "permission prompt went unanswered)." + denied_copy
        )
    if error.code == ErrorCode.NAV_TIMEOUT:
        return f"navigation did not complete: {error.message}"
    if error.code == ErrorCode.NAV_FAILED:
        return f"navigation failed: {error.message}"
    if error.code == ErrorCode.ELEMENT_NOT_FOUND:
        return _element_not_found_copy(error)
    if error.code == ErrorCode.EMPTY_ELEMENT_TEXT:
        # The host's own message is deliberately NOT relayed: it is composed by
        # the peer and could quote what the page held, and this action's whole
        # contract is that no copied value travels in a result, a log or an
        # error string. Fixed copy, naming the likelier mistake instead.
        return (
            "the element held no text to copy (an empty value, or whitespace only), so "
            "nothing was written to the clipboard. Name the element that CARRIES the "
            "value — for a key shown once that is the field or the code block itself, "
            "not the label beside it."
        )
    if error.code == ErrorCode.CLIPBOARD_WRITE_FAILED:
        # Same rule, same reason (the page's text must not ride an error string),
        # and the remedy is actionable without it: the value is still on the page.
        return (
            "the element's text was read but the OS clipboard refused the write, so "
            "nothing landed — the value is still on the page. Retry once; if it "
            "repeats, the desktop app's main process cannot reach the clipboard on "
            "this machine."
        )
    if error.code == ErrorCode.ORIGIN_PROMPT_PENDING:
        return pending_copy
    if error.code == ErrorCode.TAB_LIMIT:
        # The extension's message already names the cap and the remedy; append
        # the discovery verb. A session that owns none of the capped tabs
        # cannot close one (handles in the listing are redacted, deliberately);
        # its remedy is asking the other sessions — or the user — to close.
        return (
            f"{error.message}. Use 'tabs' to see what is open; close only YOUR tab "
            "if one is marked '(yours)'. If none is yours, another session (or the user) "
            "must close one."
        )
    if error.code == ErrorCode.TAB_AMBIGUOUS:
        # Under-specified close, not a fault: relay the extension's message,
        # which already names the (redacted) live handles.
        return error.message
    if error.code == ErrorCode.ORIGIN_NOT_ALLOWED:
        # The teaching error of the approval flow: it must name the exact next
        # actions, because the failure it replaces (blocking the navigation on
        # a popup prompt) had agents misread the bridge as broken while the
        # prompt expired unseen. The url is echoed back so the agent can paste
        # it into the follow-up calls without re-deriving it. The agent is the
        # PRIMARY notification channel — Chrome's own banner is best-effort
        # (macOS frequently suppresses it without Notification Center
        # authorization), so the instruction to message the user is load-
        # bearing, not politeness.
        origin = str(error.data.get("origin") or _origin(str(error.data.get("url", ""))))
        url = str(error.data.get("url") or origin)
        # A node's managed Chrome is served by the EXTENSION host; the desktop
        # app's host never runs on a node.
        if host == HOST_EXTENSION and _on_headless_node():
            return node_approval_steps(origin, url)
        steps = (
            f"site {origin or '(unknown origin)'} is not allowed yet. Call browser "
            f"action='request_access' url={url} to raise the approval prompt, then NOTIFY "
            f"THE USER (via the ask tool or a message) to approve it in {approval} — the "
            "popup badge alone is not reliably seen — and only then "
            f"action='await_access' url={url} to wait for the decision."
        )
        # A desktop app that opens the approved page in its own browser on
        # Allow advertises it with ``opens_on_approval``. Without this sentence
        # agents asked "approve, then sign in" and the operator, after Allow,
        # had no tab to sign in to — a second round trip per site (operator
        # report, 2026-11-17). Gated on the flag, never on the host alone: an
        # older app sends no flag and opens nothing, so the text stays exactly
        # what that app actually does. ``opened_tab`` means that page is ALREADY
        # open from an earlier Allow whose allow-once grant lapsed before the
        # agent's `open`: asking for a fresh sign-in there would send the
        # operator to redo work they finished (UX round 1, U1).
        if host == HOST_UI and error.data.get("opened_tab") is True:
            steps += (
                " The page from an earlier approval is still open in the app's Browser: "
                "ask the user to approve again; the page they already used comes back, "
                "so there is no need to sign in again."
            )
        elif host == HOST_UI and error.data.get("opens_on_approval") is True:
            steps += (
                " Approving opens this page in the app's Browser. If the site needs a "
                "sign-in, ask once: approve, sign in on the page that opens in the "
                "app's Browser, then reply here."
            )
        return steps
    if error.code == ErrorCode.INTERNAL and error.data.get("tab_crashed"):
        return (
            f"the browser tab crashed while {action or 'the action'} was running. "
            "'open' the URL again to recover."
        )
    if error.code == ErrorCode.INTERNAL and error.data.get("stalled"):
        # An extension-side per-call deadline fired: the op SETTLED rather than
        # hung, which is what drains the extension's serialized chains and lets
        # the next command run. Retry is genuinely correct here, unlike for
        # EXTENSION_UNRESPONSIVE.
        return (
            f"{subject} stalled on {error.data['stalled']} and gave up on this "
            f"command. Retry; if it repeats, {remedy}."
        )
    if is_extension_attach_refusal(error, host=host):
        # The wire discriminator names Chrome's error family, not the page.
        # Only a new worker that completed cleanup sends a positive receipt.
        handle_status = (
            "The extension retired the handle; Chrome may still have the tab open."
            if error.data.get("surface_retired") is True
            else (
                "Do not retry the old handle. Use 'tabs' to check your owned tab. "
                "If it is no longer listed as yours, use 'open' with a URL for a new tab. "
                "If it is still listed as yours, stop and ask the user to close that tab."
            )
        )
        return (
            "Chrome refused debugger attachment to this tab. The refusal does not identify "
            f"the top-level page. {handle_status}"
        )
    if error.code == ErrorCode.INTERNAL and "timeout_s" in error.data:
        # The daemon's own budget expired with no typed answer from the
        # extension. P3 correctly stopped this reading as a version mismatch,
        # but left it on the generic fallback: a raw internal code and the
        # daemon's internal verb name for `owner_recover`, with NO remedy, on
        # the one command whose entire job is recovery (design D5). Name the
        # action the model took and give the remedy that measurably clears a
        # wedged worker; the code and the budget stay in details, out of the
        # sentence.
        seconds = error.data.get("timeout_s")
        budget = f" within {seconds:g}s" if isinstance(seconds, (int, float)) else ""
        return (
            f"{subject} received {action or 'the command'} but did not answer"
            f"{budget}. Retry once; if it repeats, the browser side is unhealthy rather "
            f"than slow — {remedy}."
        )
    return f"{label} error ({error.code.value}): {error.message}"


@dataclass(frozen=True)
class HostCapabilities:
    """What a host's discovery record says it serves, and which build said so.

    Read from the FILE and never over a socket, deliberately: the whole point of
    the advertisement is that the decision costs no round trip and works between
    dials (design §6.3). The tool needs the answer BEFORE it dispatches, because
    the alternative — sending the method and reading the peer's refusal — spends
    the command budget on a method the worker answers with a bare `internal`.

    An empty ``methods`` is the honest answer for a host that told us nothing,
    and it is exactly what the refusal is for: a pre-feature extension never sent
    the event, and a pre-feature app record has no key at all. ``version`` is
    whichever stamp that host's record carries (``extension_version`` on the
    bridge, ``app_version`` on the app host), so the copy can tell "predates the
    feature" from "current but not advertising".
    """

    methods: tuple[str, ...] = ()
    version: str = ""
    #: Whether the record's WRITER knows the advertisement at all — the bridge
    #: daemon's own stamp, not the peer's. An empty ``methods`` has two causes
    #: with opposite remedies (a peer that advertised nothing vs a daemon that
    #: predates the field), and this is the only thing that separates them
    #: (design §6.4; review round 1, R4).
    capabilities_known: bool = False
    #: The methods this build CAN serve but whose OPERATOR switch is off.
    #:
    #: Read from the same record as `methods`, and the reason the three states are
    #: distinguishable at all: `methods` alone says a method is unavailable, and
    #: this says WHY when the reason is a consent the user can change (design
    #: §17.13). Empty when the peer never reported switches, so a pre-switch build
    #: reads exactly as it did before.
    #:
    #: Declared AFTER ``capabilities_known`` on purpose: the three fields above are
    #: positional at their call sites, and a field inserted in the middle would
    #: silently reassign a test's third argument to "disabled".
    disabled: tuple[str, ...] = ()
    #: Whether that peer's record carries a switch answer at all — the daemon's own
    #: stamp (state.BridgeState.switches_known). Without it an empty `disabled`
    #: would be indistinguishable from "this build has no switches", and the copy
    #: would offer a switch to a user who has no such switch to turn on.
    switches_known: bool = False

    def serves(self, method: str) -> bool:
        return method in self.methods

    def switched_off(self, method: str) -> bool:
        """Whether the peer REPORTED this method as switched off by its operator.

        Separate from ``serves`` on purpose: a caller that only asked "is it
        available" would lose the difference between a build that cannot and a
        consent that is absent, which is the whole distinction the record carries.
        """
        return method in self.disabled


#: The remedy sentence for a capability refusal, per host. Two hosts, two
#: processes, and the reader is sent to a different one — the same reason
#: `_WEDGE_REMEDY` is a table rather than a branch.
_CAPABILITY_HOST_REMEDY = {
    HOST_EXTENSION: (
        "update the browser extension in Chrome when a newer version is offered, then retry"
    ),
    HOST_UI: "update the desktop app, then retry",
}


#: The first DESKTOP-APP version that serves each capability-gated method.
#:
#: EMPTY on purpose, and the refusal says so in words rather than guessing. The
#: app half of a capability ships from a different repository on its own release
#: train, so this runtime cannot derive a floor from its own version, and no
#: released desktop build's floor has been measured for any method here. A
#: number invented from the harness release is worse than no number: the measured
#: 2026-11-06 incident is a user who read "update the desktop app" as a dead end
#: — the app may already be current, and updating again cannot help — and
#: photographed a tenant-wide admin API key off the screen instead of using
#: `copy`, which that very build predated.
#:
#: Record a measured value here (as ``CAPABILITY_MIN_EXTENSION_VERSION`` does for
#: the extension) and the floor sentence names it, comparing it against the
#: app's own reported version, with no copy edit. The update wording itself stays
#: in ``_CAPABILITY_HOST_REMEDY``.
_CAPABILITY_MIN_APP_VERSION: dict[str, str] = {}

#: Where a refused desktop-only method sends the reader when updating cannot help.
#:
#: "Update the desktop app, then retry" is a loop when the latest release does
#: not serve the method either, and on 2026-11-06 that loop ended with an API key
#: photographed off the screen. So `copy` names the way out that does not depend
#: on any build: the service's own API or a download. Worded conditionally ("if
#: the latest desktop app still refuses it") so it stays true after the app half
#: ships. Methods without an entry keep the generic close.
_CAPABILITY_APP_EXIT: dict[str, str] = {
    "copy": (
        "if the latest desktop app still refuses it, take the value from the service's "
        "API or a download instead, never from the screen. Every other browser action "
        "still works."
    ),
}


def capability_refusal(
    method: str,
    *,
    host: str = HOST_EXTENSION,
    capabilities: HostCapabilities | None = None,
) -> BridgeError:
    """The typed refusal for a method this host did not advertise.

    Built in ONE place so the two producers cannot word it differently: the tool
    raises it when the discovery record already settles the question (no socket
    call at all), and the daemon raises the same code over the wire when the
    record was premature. :func:`format_error` renders both from the payload.
    """
    current = capabilities or HostCapabilities()
    return BridgeError(
        ErrorCode.CAPABILITY_UNSUPPORTED,
        f"{method} is not served by this host",
        {
            "method": method,
            "advertised": sorted(current.methods),
            "extension_version": current.version,
            "capabilities_known": current.capabilities_known,
            "disabled": sorted(current.disabled),
            "switches_known": current.switches_known,
            "host": host,
        },
    )


def _switch_refusal_sentence(method: str) -> str:
    """The consent refusal, with the permission mechanics the user is about to meet.

    ONE function, because two arrivals must read identically: the harness refusing
    on the RECORD (the switch was off when the extension last dialled) and the
    extension's own last gate refusing at execution. They used to differ — the
    record's sentence was the full one, and the peer's was a bare
    `capability_unsupported` with empty data that rendered as "no browser is
    attached" and named no method (round-1 R4/R5) — so the model's remedy depended
    on which of two paths had produced the same fact.

    The grant clause is load-bearing and came from the extension's own copy
    (round-1 D5): turning the switch on asks Chrome for a permission, and an agent
    that tells the user "turn it on" without saying a browser prompt will appear
    has sent them into a dialog nothing warned them about. "has not enabled" rather
    than "has not turned on" for the same reason the sentence carries a location:
    the state it describes holds whether the user never turned it on or turned it
    on and had the grant refused, and the switch ends up OFF in both.
    """
    from local_operator.browser_bridge.protocol import (
        CAPABILITY_SWITCH_LABEL,
        CAPABILITY_SWITCH_LOCATION,
        CAPABILITY_SWITCH_PERMISSION,
    )

    label = CAPABILITY_SWITCH_LABEL.get(method)
    if not label:
        return ""
    permission = CAPABILITY_SWITCH_PERMISSION.get(method)
    grant = (
        f" Turning it on asks Chrome for the '{permission}' permission; if the user refuses "
        "that, the switch stays off."
        if permission
        else ""
    )
    return (
        f"'{method}' is switched off in the browser extension: the operator has not enabled "
        f'"{label}" in {CAPABILITY_SWITCH_LOCATION}.{grant} Ask the user to turn it on there, '
        "then retry — nothing else about this tab is affected. (No update is involved: this "
        "build can already serve it.)"
    )


def _capability_message(error: BridgeError, *, host: str) -> str:
    """The model-facing sentence for a `capability_unsupported`.

    Five cases, and they must not be merged. The extension host's two
    unavailability answers are the ones this function exists to keep apart, because
    only one of them is about VERSION: a build that cannot serve the method at all
    (update it — `CAPABILITY_MIN_EXTENSION_VERSION`), and a build that can serve it
    while its OPERATOR has not turned the capability's switch on (send the user to
    the switch; no update can help). The rest are a BRIDGE that predates the
    advertisement (so the extension was never asked what it can do — restart the
    bridge), a host that is not attached at all, and a current host that did not
    advertise it and did not report a switch (which is a wedge, not a version).
    Getting this wrong sends the user to a remedy that cannot help, which is the
    defect `OWNERSHIP_MIN_EXTENSION_VERSION` exists to stop repeating.
    """
    from local_operator.browser_bridge.protocol import (
        CAPABILITY_MIN_EXTENSION_VERSION,
        CAPABILITY_SWITCH_LABEL,
        CAPABILITY_SWITCH_LOCATION,
        DESKTOP_ONLY_METHODS,
    )

    if error.data.get("reason") == "aria_select_unsupported":
        # This extension build safely serves native <select> without Input.*,
        # not application-specific ARIA popups. An update/re-pair cannot turn
        # native setters into an ARIA selection flow.
        return (
            "the extension can select native <select> options, but this target is an "
            "ARIA/custom control. Open the page with backend='ui' to select it."
        )
    method = str(error.data.get("method") or "that action")
    peer = str(error.data.get("extension_version") or "")
    remedy = _CAPABILITY_HOST_REMEDY.get(host, _CAPABILITY_HOST_REMEDY[HOST_EXTENSION])
    if method == "record_size":
        # A capability on an action that ALREADY EXISTS, so the
        # "built before this action existed" copy below would be false twice:
        # `record_start` works on that build, at its default size. Kept in this
        # function because it is the one place a capability refusal is worded,
        # and named by its own remedy — update, or drop the size and record now.
        if host == HOST_UI:
            return (
                "this build of the Local Operator desktop app cannot record at a chosen "
                "size: it records only at the default 1280x720. Update Local Operator "
                f"({remedy}) and retry at the size asked for, or call 'record_start' "
                "without width/height for a 1280x720 clip — that works now."
            )
        # `record_start` itself is DESKTOP_ONLY (`protocol.DESKTOP_ONLY_METHODS`),
        # so on an extension host the real gate fires on the ACTION first and
        # this capability is never asked (review NIT). The arm stays only so a
        # direct `capability_refusal("record_size", host=…)` cannot fall through
        # to the "no browser is attached" copy below, and it says the same thing
        # as that action gate rather than a second version story.
        return (
            "sized recording is served only by the Local Operator desktop app's "
            "browser; the Chrome extension records the page at its own size. Open the "
            "page with backend='ui' to record at a chosen size."
        )
    if method == "record_quality":
        # Same shape as `record_size` above, and for the same reason: the action
        # exists on that build (`record_start` works, as the default AV1 clip),
        # so "built before this action existed" would be false.
        if host == HOST_UI:
            return (
                "this build of the Local Operator desktop app cannot record in high "
                "quality: it records only the default clip. To use quality='high', "
                f"{remedy}; or call 'record_start' without quality for the default "
                "clip — that works now. Nothing was started."
            )
        return (
            "high-quality recording is served only by the Local Operator desktop app's "
            "browser; the Chrome extension cannot record at all. Open the page with "
            "backend='ui' to record."
        )
    if host == HOST_EXTENSION and method in DESKTOP_ONLY_METHODS:
        # A desktop-only method has NO remedy inside the extension: no update,
        # toggle or re-pair makes it servable, and the old copy sent the user to
        # `chrome://extensions` to hunt for a switch that does not exist (D12).
        # Checked before every other arm, including "no browser is attached":
        # opening the extension's browser cannot help either.
        return (
            f"'{method}' is served only by the Local Operator desktop app's browser; "
            "the Chrome extension cannot do it. Open the page with backend='ui'."
        )
    if host == HOST_UI:
        # Names the METHOD, the HOST that serves it and the VERSION story, because
        # the copy that stopped at "update the desktop app" read as a dead end: it
        # left the reader unable to tell "an update fixes this" from "this app is
        # current and the action is not here at all" (measured 2026-11-06). The
        # scope clause is DESKTOP_ONLY only — for a method both hosts serve,
        # claiming the app is the only one that can would send the caller away from
        # a host that works.
        minimum = _CAPABILITY_MIN_APP_VERSION.get(method)
        scope = ", and only that host serves it" if method in DESKTOP_ONLY_METHODS else ""
        close = _CAPABILITY_APP_EXIT.get(method, "every other browser action still works.")
        head = f"the Local Operator desktop app's browser host does not provide '{method}'{scope}"
        if minimum and not extension_older(peer, minimum):
            # A recorded floor the app already meets (or a version we cannot
            # parse): "update" would be the misdiagnosis the extension arm's
            # `extension_older` check exists to avoid, so offer only the exit.
            return (
                f"{head}. This app reports version {peer or 'unknown'}, and '{method}' "
                f"first shipped in {minimum}, so updating is not the fix; {close}"
            )
        floor = (
            f"this app ({peer}) predates {minimum}, the first desktop-app version that " "serves it"
            if minimum
            else "the app that answered was built before this action existed, and no "
            "desktop-app version floor is recorded for it"
        )
        return f"{head} — {floor}. Please {remedy}; {close}"
    if str(error.data.get("method") or "") in (error.data.get("disabled") or []):
        # The OPERATOR'S consent, not a version: this build serves the method and
        # the switch is off. Named by its own label and located, because a refusal
        # that says "not enabled" without saying WHERE leaves the user hunting
        # through a popup, an options page and Chrome's own extension page. The
        # switch label comes from `CAPABILITY_SWITCH_LABEL` and the same generated
        # table backs the extension's copy, so the user reads the same words in
        # both places.
        sentence = _switch_refusal_sentence(method)
        if sentence:
            return sentence
    if error.data.get("disabled_by_operator"):
        # The PEER's own last gate refused it (`consent.ts::requireConsent`), so
        # this is consent and never a version — and the payload carries no record,
        # because the refusal never reached the advertisement: `advertised`,
        # `capabilities_known` and `extension_version` are all absent. Which is
        # exactly why this branch sits BEFORE the "no browser is attached"
        # fallback an empty payload used to fall through to, rendering a consent
        # refusal as a connection problem with no method named (round-1 R4).
        sentence = _switch_refusal_sentence(method)
        if sentence:
            return sentence
    if not peer:
        return (
            f"no browser is attached, so '{method}' cannot run. Ask the user to open their "
            "browser (the extension reconnects automatically) and retry; 'lop browser status' "
            "shows the connection."
        )
    if not bool(error.data.get("capabilities_known", True)):
        # The record was written by a bridge that predates the advertisement, so
        # an empty list says nothing about the EXTENSION at all. Naming a version
        # or an extension toggle here would send the user to a remedy that cannot
        # help — the misdiagnosis class this function's own docstring exists for
        # (review round 1, R4; design §6.4 row "new harness + old daemon").
        return (
            f"the running browser bridge predates '{method}', so it never learned what this "
            "extension can do and the command was not sent. Restart it with 'lop browser "
            "restart' (pairing is preserved and the extension reconnects automatically), then "
            "retry; nothing else about this tab is affected."
        )
    minimum = CAPABILITY_MIN_EXTENSION_VERSION.get(method)
    if minimum and extension_older(peer, minimum):
        # The update remedy, plus the switch hint when the first build that serves
        # this method ALSO gates it: without the hint the user updates, retries, and
        # meets the same refusal for a different reason — the second misdiagnosis in
        # a row, which is the thing this function is written to avoid.
        label = CAPABILITY_SWITCH_LABEL.get(method)
        hint = (
            f' After updating, turn on "{label}" in {CAPABILITY_SWITCH_LOCATION}; the '
            "capability is off until the operator enables it there."
            if label
            else ""
        )
        return (
            f"the attached browser extension (version {peer}) does not provide '{method}': the "
            f"first version that does is {minimum}. Please {remedy}; nothing else about this "
            f"tab is affected.{hint}"
        )
    return (
        f"the attached browser extension reports version {peer} but did not advertise "
        f"'{method}', so the command was not sent. Ask the user to toggle the Local Operator "
        "extension OFF then ON in chrome://extensions (pairing is preserved), then retry."
    )


#: Why the host refused to ACT, when the reason is a person rather than a
#: command (docs/design/ui-browser-tab.md §11.10). The two differ in what the
#: agent should do next, which is the whole reason they are not one sentence:
#:
#: * ``human_active`` is momentary. The host already held the command for the
#:   person to finish and gave up; the same action is expected to succeed on
#:   the next try, so the copy says retry.
#: * ``user_takeover`` is a standing decision by the person. Retrying is the
#:   wrong response -- it would spend a model turn per attempt against a pause
#:   only the person lifts -- so the copy says stop and wait to be told.
_COOPERATION_BUSY_COPY: dict[str, str] = {
    "human_active": (
        "the user is interacting with this tab right now; wait a few seconds and "
        "retry this action once."
    ),
    "user_takeover": (
        "the user took control of this browser tab in the app. Do not act on it; "
        "tell the user you are waiting, and continue only after they resume or ask "
        "you to."
    ),
}


def _record_reason_message(error: BridgeError, reason: str) -> str:
    """The model-facing sentence for one recording failure, or "" for none.

    The host reports WHY in ``data.reason`` and its own English ``message`` as
    context; the copy lives here because that is where every other remedy lives
    and because the harness must be able to reword a sentence without shipping a
    new app (D9). An unknown ``record_*`` reason is NOT rendered from this table
    — it falls through to the host's message, so a newer app's new failure mode
    is reported in its own words rather than as a generic internal error.
    """
    if not reason.startswith("record_"):
        return ""
    detail = str(error.message or "").strip()
    if reason == "record_unsupported":
        chromium = str(error.data.get("chromium") or "").strip()
        engine = f"Chromium {chromium}" if chromium else "an older Chromium"
        return (
            f"the desktop app's browser engine ({engine}) has no video recording; it "
            "needs Chromium 153 or newer. Update the desktop app and retry. "
            "Screenshots still work. Nothing was written."
        )
    if reason == "record_av1_unavailable":
        return (
            "this browser engine build cannot encode AV1, which video recording needs. "
            "Nothing was written."
        )
    if reason == "record_path":
        asked = f" ({detail})" if detail else ""
        return (
            f"the recording path was refused{asked}. Nothing was written and no "
            "recording started; choose another .mp4 path in a writable directory "
            "that does not already exist, then retry."
        )
    if reason == "record_active":
        where = str(error.data.get("path") or "").strip()
        # `age_ms`, the host's unit (ui `recording.ts` sends integer
        # milliseconds). Reading `age_s` here dropped the age from the copy on
        # every real refusal, which is what review round 1 (R1-1) caught.
        age = error.data.get("age_ms")
        if isinstance(age, bool) or not isinstance(age, int | float):
            ago = ""
        else:
            ago = f", started {float(age) / 1000:.1f} s ago"
        running = f" ({where}{ago})" if where else ""
        return (
            f"a recording is already running for this session{running}; stop it with "
            "'record_stop' before starting another. Nothing was changed."
        )
    if reason == "record_not_active":
        return (
            "no recording is running on this tab for this session, so there was nothing "
            "to stop. A recording the browser interrupted is reported as discarded, not "
            "as stopped; start a new one if you still need the clip."
        )
    if reason == "record_limit":
        limit = error.data.get("limit")
        if isinstance(limit, int) and not isinstance(limit, bool):
            # ONLY the global count is a limit. The host raises the same reason
            # for the size rule (one clip above 1920x1080 at a time), where
            # "its maximum of 1 recordings" would be false for a caller that
            # could start a 720p clip beside the 4K one it is really colliding
            # with (review m2).
            return (
                f"the desktop app is already running its maximum of {limit} recordings; "
                "nothing else may start until one stops or its timer fires. Nothing was "
                "recorded."
            )
        # ...so for the size rule the host's own message carries the remedy (stop
        # the large clip, or record at 1080p or below); pass it through rather
        # than inventing a cap.
        if detail:
            return detail
        return (
            "the desktop app refused to start this recording: only one recording above "
            "1920x1080 may run at a time, and another one is already running. Stop it with "
            "'record_stop' (or wait for its timer), or record at 1920x1080 or below. "
            "Nothing was recorded."
        )
    if reason == "record_size":
        why = str(error.data.get("why") or "")
        cause = {
            "incomplete": "both width and height are required",
            "range": "each side must be 240 to 3840 pixels",
            "odd": "both sides must be even",
            "area": "the area may not exceed 3840x2160",
            "visible": "a tab the user is looking at cannot be resized out from under them",
            "not_applied": "the app could not apply that viewport to the tab",
        }.get(why, detail or "the app refused the size")
        # The host's message carries the REMEDY for the two runtime causes
        # ("activate another tab, or omit width/height"), which the table above
        # only names the cause of; dropping it left a refusal with no way
        # forward (review m2). The static causes keep the harness's own words.
        remedy = f" {detail}" if detail and why in {"visible", "not_applied"} else ""
        return (
            f"the clip was not started at the size asked for: {cause}.{remedy} Nothing was started."
        )
    if reason == "record_quality":
        return (
            "quality must be 'standard' or 'high'; omit it for the default clip. "
            "Nothing was started."
        )
    if reason == "record_quality_unavailable":
        why = str(error.data.get("why") or "")
        cause = {
            "no_h264_encoder": "this machine has no H.264 encoder the desktop app can use",
            "software_over_1080p": (
                "only a software H.264 encoder is available here, and it is limited to "
                "1920x1080 or smaller"
            ),
            "size_unsupported": "the H.264 encoder here does not support that clip size",
            "encoder_start": "the H.264 encoder failed to start",
        }.get(why, detail or "the app has no usable high-quality encoder")
        # The app never falls back to the default clip by itself (the caller asked
        # for the sharper one), so the way forward is spelled out per cause: a
        # smaller size where the size is the problem, a retry where the failure
        # may be transient, and in every case the default clip, knowingly.
        retry = {
            "software_over_1080p": " Retry at 1920x1080 or smaller, or",
            "size_unsupported": " Retry at a smaller width/height, or",
            "encoder_start": " Retry, or",
        }.get(why, " Instead,")
        return (
            f"high-quality recording is not available: {cause}.{retry} call 'record_start' "
            "without quality for the default AV1 clip, which is lower quality. Nothing "
            "was started."
        )
    if reason == "record_too_large":
        cap = error.data.get("max_bytes")
        size = (
            f"larger than {int(cap) // (1024 * 1024)} MiB"
            if isinstance(cap, int) and cap > 0
            else "larger than the recording size limit"
        )
        # When the host names the size it was recording, the refusal says
        # WHICH ceiling was hit — at 4K the same 64 MiB is ~150 s, not ~16 min.
        width, height = error.data.get("width"), error.data.get("height")
        at_size = (
            f" at {width}x{height}" if isinstance(width, int) and isinstance(height, int) else ""
        )
        return (
            f"the recording is {size}{at_size}, so nothing was saved: a truncated MP4 is "
            "invalid and a partial file would be reported as a clip. Record a shorter span "
            "(timeout_s) and retry."
        )
    if reason == "record_aborted":
        return (
            "another debugger took this tab while it was recording, so the clip was "
            "discarded. Nothing was written. Start a new recording once the tab is "
            "yours again."
        )
    if reason == "record_failed":
        return (
            detail or "the recording failed in the desktop app's browser and nothing was written."
        )
    return ""


def client_timeout(method: str, requested_s: Any = None) -> float:
    """HTTP budget for one RPC: the daemon's worst case, plus margin.

    The timeout chain (finding A3) is extension deny 60 s < daemon prompt
    window 65 s < this. The daemon deliberately holds a command open for
    base + ORIGIN_PROMPT_WINDOW_S while the extension shows its approval
    popup, so the client must outlive that whole budget or it fabricates an
    "unreachable" failure mid-prompt while the daemon is healthy and about to
    deliver a typed origin_denied/result (the flat 35 s timeout this replaces
    did exactly that; QA transcript 0ee4974ba84a). Unknown methods get the
    most conservative budget — the daemon rejects them quickly anyway.

    Known residual gap: a redirect chain can pause on SEVERAL origins in one
    command (origins.ts keys prompts by origin for this reason) and the daemon
    re-extends its deadline per pause, so two human-prompted hops can hold a
    legitimate wait past this budget. We deliberately do NOT size for N
    prompts: the chain depth is unbounded so any N is arbitrary, and every
    second added here delays reporting a genuinely hung daemon. Instead the
    timeout error's message points at the extension popup, which is the right
    advice in exactly that overrun.
    """
    base = COMMAND_TIMEOUTS.get(method, max(COMMAND_TIMEOUTS.values()))
    # A caller may ask for longer on the ONE method that waits on a page rather
    # than on us (`download`: a 200 MB file on a slow link), and the DAEMON honours
    # the same wire parameter — so the client has to outlive it or it fabricates an
    # "unreachable" failure while the daemon is healthy and about to deliver the
    # files (the same class of mismatch the origin-prompt window below exists for).
    # Clamped to the shared ceiling and refused for a non-number, so no caller can
    # extend its own budget by inventing a value.
    if (
        method == "download"
        and isinstance(requested_s, (int, float))
        and not isinstance(requested_s, bool)
        and requested_s > 0
    ):
        base = max(base, min(float(requested_s), browser_files.DOWNLOAD_TIMEOUT_MAX_S))
    return base + ORIGIN_PROMPT_WINDOW_S + _CLIENT_TIMEOUT_MARGIN_S


class HostClient:
    """One host's authenticated loopback leg, over that host's discovery file.

    The transport is ~65 lines and it is the same transport for every host: one
    JSON `Request` POSTed to `http://127.0.0.1:<port>/rpc` with the session key
    from the host's own 0600 discovery file, mapped back to a result or a typed
    error. What differs between hosts is WHICH record to read (`store`) and WHICH
    PROCESS the failure copy should name (`host`).

    A subclass rather than a parameter so the extension's call sites keep their
    `BridgeClient()` spelling and therefore keep working unchanged, while the UI
    host gets the same code with a different record and a different voice —
    duplicating this method would mean two places to fix the next transport bug.
    """

    #: Selects both the copy (`HOST_COPY`) and, on the UI side, the message
    #: overrides. Subclasses set it; it is not derived from the store, because a
    #: test's fake store must not be able to change the copy silently.
    host: str = HOST_EXTENSION

    #: Optional override of the failure copy, for a client whose PROCESS is the
    #: same as another's but whose CAPABILITY is not. `host` selects a table
    #: entry, and the table is keyed by process because that is what each
    #: sentence tells the reader to go and look at; the console rides the app
    #: host (design ui-console-tab §10.1) and yet "the app's browser host is not
    #: running" is the wrong sentence to hand a session that asked the console to
    #: read a surface — the remedy differs (open a browser tab vs open the
    #: console), and a reader told to go and look in the wrong place is worse off
    #: than one told nothing. Declared here rather than as a second `host` key in
    #: the table so the console's own sentences live in the console's module.
    failure_copy: HostCopy | None = None

    def __init__(self, store: Any = state_store, root: Path | None = None) -> None:
        # The namespace is the STORE's business, never a client parameter: every
        # host's state module fixes its own directory and filename, so a client
        # that could also pass them would be a second place to get them wrong.
        self.store = store
        self.root = root

    def copy_for(self) -> HostCopy:
        """The sentences a transport failure is reported in."""
        return self.failure_copy or HOST_COPY.get(self.host, HOST_COPY[HOST_EXTENSION])

    def timeout_for(self, method: str, params: dict[str, Any]) -> float:
        """The HTTP budget for ONE call.

        A method rather than a direct :func:`client_timeout` call for the same
        reason as :meth:`copy_for`: the browser's budget is `base +
        ORIGIN_PROMPT_WINDOW_S + margin` because its host may sit on a HUMAN's
        site-approval popup, and every console method is refused or answered by
        the app within a second or two — inheriting the browser's 190 s ceiling
        for an unknown name would turn a wedged app into a tool call that hangs
        for three minutes, which is exactly the failure the console's absence
        copy exists to avoid. A subclass therefore supplies its own table; the
        default keeps every existing host's arithmetic byte-identical.
        """
        return client_timeout(method, params.get("timeout_s"))

    def unreadable_response(self, http_response: httpx.Response) -> str:
        """The sentence for a body this version cannot read as a ``Response``.

        A hook rather than a direct ``copy.invalid_response`` call, for the same
        reason as :meth:`copy_for` and :meth:`timeout_for`: two different events
        land here and their remedies are opposite. A torn or non-JSON body is a
        fault; a WELL-FORMED refusal whose ``ErrorDetail.code`` this version does
        not model is version skew, and it fails validation at exactly the same
        line because ``code`` is typed on the shared enum. Only a client that knows
        its own vocabulary can tell them apart, so the client is what decides.

        The default is byte-identical to what every host reported before this hook
        existed; a subclass that can name the case overrides it (see
        ``ui_console.backend.ConsoleHostClient``, which reads the raw body for the
        one field that separates a newer app from a broken one).
        """
        return self.copy_for().invalid_response.format(status=http_response.status_code)

    def _read(self) -> Any:
        return self.store.read(self.root)

    def capabilities(self) -> HostCapabilities:
        """What this host's discovery record says it serves (design §6.3).

        File-only, and never raising: this decides whether a command is sent at
        all, and it must work between dials — the refusal is at stake, not the
        transport. A record with no ``capabilities`` key reads as "this host told
        us nothing", which is the refusal case rather than an error, and an
        absent or unreadable record is the same answer for the same reason.
        """
        try:
            current = self._read()
        except Exception:  # noqa: BLE001 - discovery may never raise at a call site
            return HostCapabilities()
        if current is None:
            return HostCapabilities()
        methods = getattr(current, "capabilities", None) or []
        version = str(
            getattr(current, "extension_version", "") or getattr(current, "app_version", "")
        )
        return HostCapabilities(
            methods=tuple(str(name) for name in methods),
            version=version,
            # Only the bridge writes this, and only a bridge at or after the
            # advertisement sets it true (state.BridgeState.capabilities_known).
            # The app host has no equivalent and needs none: its remedy
            # ("update the app") is correct whether or not it knew the field.
            capabilities_known=bool(getattr(current, "capabilities_known", False)),
            # The switch answer, read the same way and blank-safe: an absent key is
            # the empty tuple, which is what a pre-switch record must read as.
            disabled=tuple(
                str(name) for name in (getattr(current, "disabled_capabilities", None) or [])
            ),
            switches_known=bool(getattr(current, "switches_known", False)),
        )

    def request_headers(self, current: Any) -> dict[str, str]:
        """Authentication for one pinned discovery record; hosts may add identity."""
        return {"X-Bridge-Key": current.session_key}

    async def preflight(self, current: Any, *, deadline: float | None = None) -> None:
        """Host-specific pre-delivery validation; legacy/extension paths do none."""

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        current = self._read()
        if current is None:
            # Typed pre-delivery (60334 R4 MINOR-1): with no state file nothing
            # was sent, so a site decision that hits this is provably
            # undelivered and its card reopens rather than going ``unknown``.
            # A subclass of BridgeUnreachable, so every existing handler holds.
            raise HostPreDeliveryFailure(self.copy_for().no_state)
        return await self.call_once(current, method, params)

    async def call_once(
        self, current: Any, method: str, params: dict[str, Any], *, deadline: float | None = None
    ) -> dict[str, Any]:
        """Execute against the SAME record validated by preflight, without replay."""
        copy = self.copy_for()
        await self.preflight(current, deadline=deadline)
        request_id = f"r-{secrets.token_hex(6)}"
        request = Request(id=request_id, method=method, params=params)
        timeout = self.timeout_for(method, params)
        if deadline is not None:
            # The UI lane owns one outer operation deadline, including health
            # and a possible pre-delivery rediscovery. Never renew it per socket.
            timeout = min(timeout, deadline - asyncio.get_running_loop().time())
            if timeout <= 0:
                raise TimeoutError("browser operation deadline exhausted before delivery")
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                http_response = await client.post(
                    f"http://127.0.0.1:{current.port}/rpc",
                    headers=self.request_headers(current),
                    json=request.model_dump(mode="json"),
                )
        except httpx.ConnectTimeout as exc:
            # Timeout WHILE connecting: nothing was ever reached, so this
            # belongs with the unreachable branch below, not the popup one —
            # httpx.ConnectTimeout subclasses TimeoutException, not
            # ConnectError, so ordering matters here (review finding m1).
            raise HostPreDeliveryFailure(copy.not_answering.format(port=current.port)) from exc
        except httpx.TimeoutException as exc:
            # Read/write/pool timeout AFTER connecting: the host accepted the
            # command and never answered within a budget that already covers
            # every legitimate wait (base + prompt window + margin). Calling
            # this "unreachable" sent a QA session (transcript 0ee4974ba84a)
            # into an hour of restarting a healthy daemon while the extension
            # popup sat waiting on the human, so name the likely cause. We only
            # KNOW the connection was accepted — say that, not "running".
            raise BridgeUnreachable(copy.timeout.format(method=method, timeout=timeout)) from exc
        except httpx.ConnectError as exc:
            # Connection refused: no HTTP request reached a dispatcher. This
            # classification is intentionally narrower than RequestError below.
            raise HostPreDeliveryFailure(copy.not_answering.format(port=current.port)) from exc
        except httpx.RequestError as exc:
            # Everything else — ConnectError (refused), ReadError /
            # RemoteProtocolError (daemon died mid-request), reset — means the
            # daemon is gone or dying, so restart advice is honest here
            # (review finding m2: these must NOT get the popup message).
            raise BridgeUnreachable(copy.not_answering.format(port=current.port)) from exc
        if http_response.status_code == 401:
            raise HostPreDeliveryFailure(copy.rejected_key)
        if http_response.status_code == 409 and "X-UI-Browser-Instance" in self.request_headers(
            current
        ):
            try:
                rejected = http_response.json()
            except ValueError:
                rejected = None
            if rejected == {"detail": "host instance changed"}:
                raise HostPreDeliveryFailure(
                    "the desktop browser host generation changed before dispatch; rediscover it"
                )
        try:
            response = Response.model_validate(http_response.json())
        except (ValueError, json.JSONDecodeError) as exc:
            raise BridgeUnreachable(self.unreadable_response(http_response)) from exc
        if not response.ok:
            detail = response.error or ErrorDetail(
                code=ErrorCode.INTERNAL, message="unknown failure"
            )
            raise BridgeError(detail.code, detail.message, detail.data)
        return response.result or {}


class BridgeClient(HostClient):
    """The extension bridge's client. Constructor signature unchanged."""

    host = HOST_EXTENSION

    def __init__(self, root: Path | None = None) -> None:
        super().__init__(state_store, root)
