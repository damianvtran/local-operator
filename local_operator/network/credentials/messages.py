"""The one home for what a person reads when a borrow is refused (design §4/§2.5).

Every sentence the credential broker can put in front of a human is spelled here
and NOWHERE else. The reason is the one ``relay._owning_document`` gives for its
own table: a refusal that is written at three call sites drifts into three
refusals, and the drift is invisible until an operator is told to run a command
that does not exist.

WHAT EVERY SENTENCE MUST DO, because these are read mid-task:

* name the DEVICE that owns the credential, by the name the operator gave it;
* say what to do NEXT, and say the local remedy only where there is one — "run
  ``lop login openai`` here to use your own account" is real advice, and
  "contact support" would not be;
* never name a token, key, prefix or hash. Not one of these functions takes a
  credential VALUE, which is the structural half of that rule: there is nothing
  to accidentally interpolate.

The codes themselves are closed (``types.BROKER_ERROR_CODES``); an unknown code
falls through to :func:`_generic`, which still names the owner — a refusal that
tells the operator nothing is the failure mode this module exists to prevent.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from local_operator.i18n.keys import wire_github as _github_strings
from local_operator.i18n.text import tr as _github_tr
from local_operator.network.credentials.github import (
    GITHUB_KEY,
    SAVE_TOKEN_COMMAND,
    limited_token_url,
    no_source_arms,
    replace_on_step,
)
from local_operator.network.credentials.types import (
    CAUSE_GRANT,
    CAUSE_OWNER_LOGIN,
    CAUSE_UNREACHABLE,
    GITHUB_RENDERED_REASONS,
    BrokerError,
    is_mcp_key,
    is_secret_key,
    mcp_url_from_key,
    secret_name_from_key,
)

_github_text = _github_tr("wire.github")

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.session.credential_binding import CredentialBinding


def _owner_name(error: BrokerError, fallback: str) -> str:
    return error.owner_device_name or error.owner_device or fallback


def render_key_name(key: str) -> str:
    """The NAME a person reads for a placement key: one spelling per secret.

    A store secret's placement key is ``secret:<NAME>`` (the prefix keeps it from
    colliding with a provider placement of the same name, ``types.SECRET_KEY_PREFIX``),
    but what the person typed, and what ``lop secret list`` prints, is ``<NAME>`` — and
    ``credential mark|share|revoke`` all accept it. PROSE therefore says ``<NAME>``
    (design review round 1, D5: ``mark`` said ``CRM_API_KEY`` while the receipt beside
    it said ``secret:CRM_API_KEY``, and the operator had to recognise one as the other).
    An IDENTIFIER — a listing row, a ``--json`` field, an audit detail — keeps the
    placement key, because those are matched on rather than read. Every other key comes
    out as typed: a provider name, ``mcp:<url>``, ``github``.
    """
    return secret_name_from_key(key) if is_secret_key(key) else key


def render_last_seen(seconds: float | None) -> str:
    """``4 min ago`` / ``just now`` / ``never`` — for the owner-offline sentence.

    Round numbers and one unit, deliberately: the operator needs to judge "is that
    machine asleep or did I shut it down", and seconds-of-precision would suggest
    this is a measurement when it is an observation with a heartbeat behind it.
    """
    if seconds is None:
        return "never"
    if seconds < 90:
        return "just now"
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{int(round(minutes))} min ago"
    hours = minutes / 60.0
    if hours < 36:
        return f"{int(round(hours))} h ago"
    return f"{int(round(hours / 24.0))} d ago"


def render_retry_after(ms: float | int | None) -> str:
    """``45 s`` / ``2 min`` — the forward twin of :func:`render_last_seen`.

    Round numbers, one unit, for the same reason as there: the operator is judging
    "retry now or move on", and a second-by-second figure would read as a
    measurement rather than as the hint the owner actually sent. The value it
    renders was clamped at the wire boundary when it came from an owner
    (``MAX_PEER_RETRY_AFTER_MS``) and is counted down by
    ``MeshCredentialClient.cached_refusal`` only when one was stated, so the
    sentence never promises more than the cache will honour. ``""`` means "nothing
    to say" — no owner value was sent, or the boundary dropped one.
    """
    if not ms or ms <= 0:
        return ""
    seconds = float(ms) / 1000.0
    if seconds < 60:
        # Five-second steps: the coarsest step that still tells a 45 s wait apart
        # from a 5 s one, and never a ``0 s``.
        return f"{max(5, int(seconds / 5.0 + 0.5) * 5)} s"
    return f"{max(1, int(seconds / 60.0 + 0.5))} min"


#: The fixed middles of the two GitHub-list sentences. They make rendering
#: idempotent (see the ``github_repositories_unset`` arm) without comparing owner
#: names, which the relay leg and the runtime client may spell differently.
_GITHUB_UNSET_MARK = " has no GitHub repository it can lend access for"
_GITHUB_OVERFLOW_MARK = " has more GitHub repositories than one share can carry"


def render_waited(seconds: float) -> str:
    """``1 s`` / ``7 min 30 s``: how long a turn ACTUALLY waited, never rounded up.

    The forward twin (:func:`render_retry_after`) rounds to the nearest 5 s with a
    5 s floor, which is right for a hint and wrong for a past fact: a 1.5 s wait
    must not read as five seconds. Minutes keep their seconds (floored) so the
    default 450 s bound reads as itself, not as "7 min".
    """
    whole = max(1, int(max(0.0, float(seconds))))
    if whole < 60:
        return f"{whole} s"
    minutes, rest = divmod(whole, 60)
    return f"{minutes} min {rest} s" if rest else f"{minutes} min"


def render_owner_wait_expired(
    label: str, owner: str, waited_s: float, last_seen_s: float | None, login: str
) -> str:
    """The ``owner_offline`` sentence for a turn that waited its bound (PR-D)."""
    return (
        f"No credential for '{label}' is reachable: this turn waited {render_waited(waited_s)} "
        f"for {owner}, which owns it and was last seen {render_last_seen(last_seen_s)}. "
        f"Bring {owner} online and send again, or run '{login}' here to use your own account."
    )


def github_refusal_sentence(code: str, owner: str) -> str:
    """A remembered GitHub refusal, for a surface that kept only its code."""
    return render_broker_error(BrokerError(code=code), key=GITHUB_KEY, owner_name=owner)


def render_broker_error(
    error: BrokerError,
    *,
    key: str = "",
    owner_name: str = "the owner device",
    last_seen_s: float | None = None,
    provider: str = "",
    accounts: tuple[str, ...] = (),
) -> str:
    """The sentence for ``error``, with the remedy its code implies.

    ``accounts`` names WHICH of the owner's logins a ``quota_blocked`` is about,
    by their non-secret identity labels (email or account id) — only when this
    device itself saw those accounts rate-limited (``client._resting_refusal``).
    An owner with several logins for one provider otherwise reads as "the
    provider is rate-limited" when one account is resting and another may not be.

    ``key`` is the placement key the borrow was for; ``provider`` is the provider
    the operator would type at ``lop login``. They differ for MCP, where the key
    is ``mcp:<url>`` and there is no provider verb — which is why the MCP arms say
    ``/mcp login`` and not ``/login``.
    """
    owner = _owner_name(error, owner_name)
    label = provider or key or "that credential"
    # The bare NAME a person reads for a store secret (design review round 1, D5). Only
    # the two copy-path arms below use it: their subject is always a store secret, and
    # every other arm keeps ``label`` exactly as it was.
    shown = render_key_name(label)
    is_mcp = key.startswith("mcp:")
    # ONE SPELLING, and no URL in a command (review R1-1/R2): the sentence names a
    # FORM here because this module has no config root to resolve a server name from.
    login = mcp_login_command(key) if is_mcp else f"lop login {label}"
    is_github = provider == GITHUB_KEY or key == GITHUB_KEY

    if is_github:
        # THE GITHUB ARMS COME FIRST, and each says only what is true for this
        # credential. It has no local-login remedy (there is no 'lop login github'
        # in this build), and after the source ladder (§3.2) its "the owner has
        # nothing" state means NO arm is configured — so the remedy sentence
        # composes around ``no_source_arms()``, the ONE enumeration the device's
        # own refusal also uses (review round 1, n1: the list cannot drift).
        if error.code == "no_local_credential":
            return (
                f"{owner} holds no GitHub credential: push and PR-write through the mesh "
                f"are unavailable until one is configured there ({no_source_arms()}). "
                "Public clones and non-GitHub work are unaffected."
            )
        if error.code == "not_a_holder":
            return (
                f"{owner} does not share its GitHub credential with this device. Ask "
                f"the operator on {owner} to share it (on that device: 'lop network "
                "credential share github --with <this device>'). Public clones and "
                "non-GitHub work are unaffected."
            )
        if error.code == "owner_offline":
            return (
                f"No GitHub credential is reachable: {owner} owns it and was last "
                f"seen {render_last_seen(last_seen_s)}. Reconnect that device; public "
                "clones and non-GitHub work are unaffected."
            )

    if is_mcp and error.code in (
        "github_token_not_limited",
        "github_token_unusable",
        "github_token_unverified",
    ):
        detail = str(error.message or "").strip()
        if not detail:
            detail = "its token is not a limited (fine-grained) one, so nothing was lent."
        return f"{owner} refused to lend {render_lend_label(key)}: {detail}"

    if error.code == "device_scope_required":
        return (
            f"{owner} refused to lend '{label}' to a session: this credential is "
            "bound to the DEVICE, not to a session id (any process on the borrowing "
            "device may use it while the share stands). Nothing was lent; re-share "
            f"it with 'lop network credential share {label} --with <device> --scope "
            "device'."
        )
    if error.code == "github_app_unusable":
        return (
            f"{owner} could not use its GitHub App credential, so nothing was minted "
            f"(re-store the key there: 'lop secret update GITHUB_APP' on {owner} — the "
            "network guide has the App section). Nothing was lent."
        )
    if error.code == "github_repositories_unset":
        # New relay/runtime hops use a code-bound presentation tag, not English
        # parsing. Keep the old marker solely for older peers' English replies.
        if (
            error.reason == GITHUB_RENDERED_REASONS[error.code]
            or _GITHUB_UNSET_MARK in error.message
        ):
            return error.message
        if not error.message:
            return _github_text(
                _github_strings.borrower_unset_default(
                    owner=owner, command="lop network credential github repos"
                )
            )
        return _github_text(_github_strings.borrower_unset(owner=owner, detail=error.message))
    if error.code == "github_repositories_overflow":
        if (
            error.reason == GITHUB_RENDERED_REASONS[error.code]
            or _GITHUB_OVERFLOW_MARK in error.message
        ):
            return error.message
        detail = f" ({error.message})" if error.message else ""
        return _github_text(_github_strings.borrower_overflow(owner=owner, detail=detail))
    if error.code == "github_repo_refused":
        detail = f" ({error.message})" if error.message else ""
        return (
            f"GitHub refused the mint for a repository {owner} designated{detail}. "
            f"Check that the App installation on {owner} covers the designated "
            "repositories; nothing was lent."
        )
    # THE LIMITED-CREDENTIAL REFUSALS, each ending in the one step that repairs it on
    # the owner. ``github_gh_unusable`` comes only from an owner older than the rule;
    # the same step repairs it there, because a stored token outranks a gh login in
    # every build that has the ladder.
    if error.code in ("github_limited_token_required", "github_gh_unusable"):
        return _github_text(
            _github_strings.borrower_limited_required(
                owner=owner, url=limited_token_url(), command=SAVE_TOKEN_COMMAND
            )
        )
    if error.code == "github_token_not_limited":
        reason = _github_text(_github_strings.borrower_token_not_limited(owner=owner))
        return f"{reason} {replace_on_step(owner)}"
    if error.code == "github_token_unusable":
        reason = _github_text(_github_strings.borrower_token_unusable(owner=owner))
        return f"{reason} {replace_on_step(owner)}"
    if error.code == "github_token_unverified":
        return _github_text(_github_strings.borrower_token_unverified(owner=owner))
    if error.code == "github_store_unreadable":
        return (
            f"{owner}'s encrypted secret store could not be read, so no GitHub "
            "credential could be resolved there: nothing was lent (repair or restore it on "
            f"{owner} — the network guide has the ladder)."
        )
    if error.code == "github_app_not_shareable":
        return f"{owner}: {_github_text(_github_strings.app_key_stays())}"

    if error.code == "owner_offline":
        return (
            f"No credential for '{label}' is reachable: {owner} owns it and was last seen "
            f"{render_last_seen(last_seen_s)}. Reconnect that device, or run '{login}' here "
            "to use your own account."
        )
    if error.code == "not_a_holder":
        return (
            f"{owner} does not share '{label}' with this device. Ask the operator on "
            f"{owner} to share it (on that device: 'lop network credential share {label} "
            "--with <this device>'), or run '"
            f"{login}' here to use your own account."
        )
    if error.code == "not_owner":
        return (
            f"{owner} does not hold '{label}': the device that signed in to it is another "
            "one. Nothing was changed; ask the device that owns it to share it, or run "
            f"'{login}' here to use your own account."
        )
    if error.code == "revoked":
        return (
            f"{owner} no longer shares '{label}' with this device. Nothing was changed here; "
            f"if that was not intended, share it again on {owner}."
        )
    if error.code == "grant_invalid":
        return (
            f"the credential for '{label}' that {owner} lends out was refused by the "
            f"provider and cannot be revived by retrying. Re-run '{login}' on {owner}. "
            "Nothing is disabled on either device."
        )
    if error.code == "consent_unverifiable":
        return (
            f"{owner} could not read the approval or login state it needs to lend '{label}' "
            "to this device just now. This is usually momentary and is retried "
            f"automatically; if it persists, check {owner}'s credential files "
            "(auth.db and the network credentials directory) are readable."
        )
    if error.code in ("scope_mismatch", "scope_unknown", "consent_withdrawn"):
        # THE OWNER-SIDE REMEDY, named on the owner: this device cannot fix any of the
        # three (the approval and the login both live there). They differ in what to do.
        remedy = {
            "scope_mismatch": (
                f"{owner} is signed in to '{label}' as an account the approval for this "
                f"device does not cover. Sign in to '{label}' on {owner} as the approved "
                f"account ('{login}'), or approve this device for the account that is signed in."
            ),
            "scope_unknown": (
                f"{owner} cannot confirm which '{label}' account is signed in there, so the "
                f"approval for this device cannot be applied. Sign in again on {owner} "
                f"('{login}'); if it persists, re-approve this device."
            ),
            "consent_withdrawn": (
                f"{owner}'s approval for this device to use '{label}' is no longer in effect "
                f"(withdrawn, expired or changed). Nothing was lent; re-approve this device "
                f"on {owner} if it should have access."
            ),
        }[error.code]
        return remedy
    if error.code == "device_bound":
        return (
            f"{label} logins are bound to the device that made them, so {owner} cannot lend "
            f"this one; run '{login}' on the device that needs it."
        )
    if error.code == "quota_blocked":
        # THE REMAINDER, WHEN THE OWNER MEASURED ONE (design round 1, D1). The
        # producer sends the earliest unblock and the cache keeps counting it down;
        # "for now" read as if nothing were known, and the design's §4.9 row shows a
        # time for exactly this refusal. Absent (an older owner, or a value the
        # boundary dropped) keeps the old wording.
        left = render_retry_after(error.retry_after_ms)
        # The owner's reset is LATER than the boundary lets a borrower wait (see
        # ``BrokerError.retry_after_is_floor``): say the floor plainly, never as the
        # reset time.
        span = f"at least {left}" if error.retry_after_is_floor else f"another {left}"
        # SAY ONLY WHAT THIS REFUSAL KNOWS (2026-11-12, lop-remote-node-2). The old
        # tail, "The usual failover to another of your own logins is already
        # running", was a promise about the TURN made from the broker, which never
        # starts one: the turn's failover is the borrower's own fallback chain, and on
        # a remote whose chain was empty the turn simply stopped under a sentence
        # saying it had not. What IS known here is what was tried — the owner was
        # asked and had no free login to lend — so that is the whole sentence; the
        # failover driver walks the chain (classifying this as ``quota``, see
        # ``store.no_credential_limit``) and reports what it reached.
        tried = f"so nothing was borrowed: no login on {owner} was free to lend."
        if accounts and left:
            return (
                f"'{label}' on {owner} is rate-limited for {span} "
                f"({', '.join(accounts)}), {tried}"
            )
        if left:
            return f"'{label}' on {owner} is rate-limited for {span}, {tried}"
        return f"'{label}' on {owner} is rate-limited for now, {tried}"
    if error.code == "interactive_required":
        # "can run", not "has been asked to": nothing asks the owner (review round 2, M3 —
        # the design's §4.7 ``credential_repair`` op is not built, which is what the
        # amended row records). A sentence promising a request nobody sent is the same
        # class of drift the amendment exists to remove.
        return (
            f"'{label}' needs an interactive sign-in on {owner} before it can be lent out; "
            f"the operator there can run '{login}'."
        )
    if error.code == "epoch_stale":
        return (
            f"{owner} and this device disagree about the network's epoch, so nothing was "
            "borrowed. Reconnect and try again."
        )
    if error.code == "refresh_failed":
        return (
            f"{owner} could not refresh '{label}' just now (a transient provider or network "
            "failure). This is a retryable outage, not a broken login."
        )
    if error.code == "owner_busy":
        source = "its GitHub login" if error.key == "github" else f"the '{label}' login"
        return f"{owner} could not finish reading {source} in time. Retry shortly."
    if error.code == "rate_limited":
        return (
            f"{owner} is handling too many credential requests at the moment and declined this "
            "one rather than queueing it. Try again shortly."
        )
    if error.code == "not_authorised":
        return (
            f"{owner} refused this request: this device is not allowed to ask for '{label}'. "
            "Nothing was changed on either device."
        )
    if error.code == "local_only":
        # §4.2's kill switch, said where a would-be borrower meets it: the mark
        # is the operator's, on the owning device, and the remedy is named
        # there rather than here.
        return (
            f"'{shown}' is marked local-only on {owner}, so it never crosses to another "
            "device. Nothing was copied; if it should travel, remove the mark on "
            f"{owner} ('lop network credential mark {shown} default')."
        )
    if error.code == "copy_stale":
        # THE COPY PATH'S ONE ADDED CODE (design §6.1): the value this device
        # holds is older than the owner's and the provider refused it. The
        # remedy is the owner's own next contact; the ending, if it never
        # heals, is the §2.3 ceiling sentence — a copied secret ends at its
        # source, not at the device.
        return (
            f"the stored copy of '{shown}' is older than {owner}'s, and the provider "
            f"refused it. {owner} announces the current value on its next contact — "
            "nothing is blocked meanwhile; if it keeps failing, rotate the secret at "
            "its source."
        )
    if error.code == "identity_mismatch":
        return (
            f"{owner} refused this request because it named a different sending device than "
            "the one it arrived from. Nothing was lent or changed on either device; if this "
            "repeats, update both devices to the same build."
        )
    if error.code == "unsupported":
        return (
            f"{owner} runs a build that cannot lend credentials, so '{label}' cannot be "
            "borrowed from it. This behaves exactly as it did before the mesh: the request "
            "runs with the logins this device has."
        )
    if error.code == "no_local_credential":
        return (
            f"{owner} holds no usable credential for '{label}' either, so there is nothing to "
            f"borrow. Run '{login}' on {owner} to sign in there."
        )
    if error.code == "not_implemented":
        return (
            f"this build cannot lend credentials yet ({owner} answered that the broker is not "
            "implemented), so '{label}' was not borrowed. Nothing was changed."
        )
    return _generic(error, label=label, owner=owner, login=login)


def _generic(error: BrokerError, *, label: str, owner: str, login: str) -> str:
    """The last resort: still names the owner, the credential and the remedy.

    Reached for a code this build does not know, which means a NEWER owner
    refused for a reason we cannot classify. Saying so is more useful than
    rendering the owner's internal code at the operator.
    """
    detail = f" ({error.message})" if error.message else ""
    return (
        f"{owner} declined to lend '{label}'{detail}. Nothing was changed on either device; "
        f"run '{login}' here to use your own account."
    )


def render_borrowed_signin(owner: str, name: str) -> str:
    """The borrower's line when an MCP server refuses a BROKERED sign-in.

    WHY THIS EXISTS (review round 1, R1 — audit round 2's F5). ``_auth_required_text``
    answered every 401-without-a-local-grant with ``/mcp login <name> to authorize``,
    and on a BORROWING device that command is wrong twice over: a headless borrower
    cannot open a browser at all, and a borrower with one creates a LOCAL grant that
    wins over the borrow (``manager._brokered_mcp_auth``'s local-wins rule) — a silent
    account switch. The sign-in this failure is about lives on ``owner``, so the line
    names the owning device and puts the command THERE.

    Short on purpose: this string is the tail of the toast's ``failed: <name> — …``,
    whose budget has already paid for the label — measured at the widest card as 56
    cells (``TOAST_MAX_WIDTH 60 - TOAST_PADDING_CELLS 2`` minus the detail row's own
    2), of which the label spends 17 for ``linear`` (review round 2, M1: the first
    version of this sentence was 55 cells and composed into a 72-cell row, so the
    command the operator was told to run was cut to ``/mcp l…``).

    The COMPOSED row is the contract, not this string: 38 cells here and 55 composed
    for the canonical pair (19-cell device name ``damians-MacBook-Pro``, 6-cell
    server ``linear``), which fits. Longer names do not, and then
    ``toast._fit_failure_line`` keeps the OWNER and the command's HEAD and sheds the
    server name the command repeats from the row's own label —
    ``failed: launchdarkly — damians-MacBook-Pro: /mcp login …``, 56 cells against the
    widest card's budget (design round 1, D1: the owner is WHERE the sign-in is, so a
    row that sheds it prints the local instruction this family exists to replace,
    while the elided argument is the one part the row already carries in its label).
    Only below THAT does the command outrank the owner, and then it is the command
    base printed (design round 1, D2). The owner still leads whenever both fit,
    because the command is only meaningful on that device: a reader who cannot see
    WHERE it runs may run it here.
    """
    return f"{owner}: /mcp login {name}"


def render_mcp_disconnect(
    key: str,
    *,
    cause: str,
    code: str = "",
    owner_name: str = "",
    peer_name: str = "",
) -> str:
    """WHY a borrowed MCP sign-in stopped working, and the one command that repairs it.

    WHY THIS IS NOT ANOTHER ``render_broker_error`` ARM. That function speaks about a
    BORROW (it is rendered the moment the owner answers), and its subject is the
    credential the owner refused to serve. This one speaks about a CONNECTION that
    already held a borrowed sign-in and lost it, so its subject is the server and the
    repair runs on the owning device — which is a different sentence even when both
    derive from the same code.

    THE FOUR CAUSES ARE THE FOUR THAT CAN BE PROVED, and each has a different
    remedy. ``owner_login``: the server refused the sign-in the owner serves (the
    owner's token expired or was signed out) — the owner signs in, then re-shares.
    ``grant``: the share itself was withdrawn, so nothing on the owner needs signing
    in. ``unreachable``: no answer from the owner, which proves nothing about the
    credential and needs only a reconnect. ``unknown``: this build cannot classify
    it, and says so rather than guessing one of the three.

    WHERE IT IS RENDERED, AND WHAT A CLAMP COSTS. Three surfaces: the ``/mcp`` credential
    row (``credential_status``'s ``_bounded``, 200 cells), the CLI's repair output, and
    the startup/transcript hint — the manager's ``_credential_hint`` returns exactly
    this row's ``reason`` for a borrowed ``expired``/``revoked`` row and passes it as
    ``credential_hint`` into ``_auth_failure_text``; ``render_borrowed_signin`` is only
    the fallback when that hint is empty. So this line IS toast text, and the toast
    clamps to card width — there is no 32-cell variant of it. A reader must not assume
    it is clamp-proof: the share command sits mid-sentence, so a narrow card truncates
    the command, which is why the sentence leads with the owner and the cause and why
    nothing here may claim otherwise.

    ``key`` is the placement key (``mcp:<url>``), which is exactly what the share
    verb takes, and ``peer_name`` is the device reading this line — the device the
    share must name, since the grant is per holder. No value, no token and no path
    is in reach of this function; it composes names only.
    """
    peer = peer_name or "<this device>"
    owner = owner_name or "the owning device"
    share = f"lop network credential share {key} --with {peer}"
    if cause == CAUSE_OWNER_LOGIN:
        # TWO LOGIN FAILURES, TWO FACTS, and the tail is where they differ: the
        # server refused a bearer the owner had just served (``http_401``), or the
        # owner could not refresh the token at all (``refresh_failed``). Calling a
        # failed refresh "the server refused it" was untrue and sent the operator
        # looking for a rejection the server never made.
        if code == "refresh_failed":
            detail = "the token refresh failed there"
        elif code == "http_401":
            detail = "the server rejected the sign-in there"
        else:
            detail = "its sign-in stopped working there"
        return f"on {owner}: sign in to this server again, then '{share}' — {detail}"
    if cause == CAUSE_GRANT:
        return (
            f"on {owner}: '{share}' — it no longer shares this server with {peer}, "
            "and nothing here was changed"
        )
    if cause == CAUSE_UNREACHABLE:
        return (
            f"{owner} cannot be reached, so this borrowed sign-in cannot be repaired "
            "yet; reconnect that device (nothing here was changed)"
        )
    return f"no usable sign-in for this server here or on {owner}; run 'lop network doctor'"


def render_success(provider: str, owner_name: str, *, cached: bool = False) -> str:
    """What `lop network credential ... --json`-less output says about a live borrow."""
    verb = "using the borrowed" if cached else "borrowed"
    return (
        f"{verb} '{provider}' from {owner_name} "
        "(access only; no refresh token leaves that device)"
    )


#: THE MCP LOGIN COMMAND, ONE SPELLING — and it never carries a URL.
#:
#: ``/mcp login`` resolves a server NAME (``mcp.grants.resolve_server`` ->
#: ``manager.get_server_config``), so ``/mcp login <url>`` is a command the product
#: refuses (review R1-1). This module renders on devices and about devices it cannot
#: read, so the name is optional: given one, the command names it; without one, the
#: placeholder ``<name>`` keeps the sentence a FORM rather than pretending to be
#: something a reader can paste. Callers with a config root in hand pass the name
#: (``readiness.mcp_server_name_for_url``).
def mcp_login_command(key: str, *, name: str = "") -> str:
    return f"/mcp login {name or '<name>'}" if key.startswith("mcp:") else ""


#: The interactive login that clears an ``interactive_required`` repair — the ONE
#: spelling of the command, shared by the wire diagnostic below, the owner-side
#: repair notice (``credentials/repair.py``) and its doctor row's remedy: three
#: surfaces tell a reader to run the same thing, so the thing is spelled once.
def repair_command(key: str, *, name: str = "") -> str:
    return mcp_login_command(key, name=name) if key.startswith("mcp:") else f"/login {key}"


#: The WIRE DIAGNOSTIC an owner sends with an ``interactive_required`` refusal —
#: and the wording the owner-side repair notice reuses (``credentials/repair.py``),
#: so the wire and the owner's own surfaces say one thing.
#:
#: WHAT IT IS NOT: the sentence the borrower's operator reads. Since review round 1
#: (audit round 2, F1) the requester renders EVERY code from this module, so an
#: owner's own words reach a person only through :func:`_generic`'s parenthetical,
#: where they are the detail of a code this build cannot classify. On the wire, this
#: string's reader is a human reading a wire capture or the owner's logs.
#:
#: The design's §4.7 row asked for a ``credential_repair`` op that raises a durable
#: notice on the owning device; NO SUCH OP IS BUILT, and none is needed. What ships
#: is DERIVED from the ``credential.report`` audit record written beside this
#: refusal: ``credentials/repair.py`` turns an open report into a
#: ``credential_repair`` check row that ``lop network doctor`` (relay path and local
#: fallback) and the ``/network`` panel show on the OWNER, and
#: ``credentials/repair_inbox.py`` turns the same derivation into one
#: ``notifications.db`` item per open key — high on its first raise, so the banner
#: ladder tells the owner's operator once without a panel open (#3522). That is the
#: sense in which this wording reaches an operator: recomposed on their own
#: surfaces, never sent to them. What the borrower has is the
#: ``interactive_required`` sentence in :func:`render_broker_error` — which names
#: the owner and the command to run there, and is the reason the composed MCP
#: failure line can be truthful without a repair op.
#:
#: ``key`` is the placement key (``mcp:<url>`` or a provider name); the quoting is
#: deliberate, because the operator pastes the command.
def render_repair_notice(peer_name: str, key: str, *, name: str = "") -> str:
    """The owner-side sentence; ``name`` when the owner's config resolved one.

    A reader of this sentence is being sent to a command on the device that holds
    the login, so the same rule as :func:`mcp_login_command` applies: with a name
    the command resolves, without one it stays a form (review R2/Q2).
    """
    return (
        f"{peer_name} needs '{repair_command(key, name=name)}' here — "
        "its borrowed credential cannot be refreshed"
    )


def render_owner_refresh_outcome(
    key: str, owner: str, *, code: str, retry_after_ms: int | float | None = None
) -> str:
    """The BORROWER's sentence when the owner could not refresh a refused sign-in.

    Reached from ``MeshCredentialClient`` when the provider refused a borrowed
    bearer here, this device reported it, the owner's forced refresh produced no
    new token (#3560's ``refresh_failed`` / ``unchanged`` reply), AND the owner has
    no other login to lend. It is the turn's error text, so it carries the whole
    remedy on its own, in as few words as that takes (#3616 design review D2: the
    owner is named at most twice):

    * ``grant_invalid`` is the IdP's own verdict, the one case where signing in
      again on the owner is certainly the fix — so it says so directly, and gives
      no wait, because waiting fixes nothing;
    * every other reason (a transient refresh failure, a row the owner cannot
      refresh, a refresh that produced nothing) LEADS WITH THE WAIT and makes the
      sign-in conditional (D1): an IdP outage is not a broken login, and telling
      the operator to sign in for one sends them to fix what is not broken.

    "Try again in about …", never "this device asks again" (D4): nothing re-sends
    the turn, and the hold can end EARLIER than the stated time when the owner
    announces a new sign-in — so the time is when a retry certainly reaches that
    login again, a bound that cannot be wrong, rather than a promise of an event.

    The command is the borrower-side spelling ``render_broker_error`` uses for the
    same fact (``lop login <provider>``, ``/mcp login <name>``; D3) — the reader
    of this line sees the borrow-time refusals too, and one fix must not have two
    commands. ``owner`` is written by another device (the placement document), so
    it is made safe for ONE line here (#3616 m1/Q5): control sequences, newlines,
    bidi and zero-width characters cannot repaint the error or forge a second
    line, and the name is bounded like a notice label. Takes no credential value.
    """
    named = _one_line_device_name(owner)
    owner = named or "the owner device"
    # The temporary arms START with the owner, so the unnamed fallback must not open
    # the sentence in lowercase (#3616 design D7). A name the operator chose keeps
    # its own case, even at the start.
    lead = named or "The owner device"
    label = render_key_name(key) or "that credential"
    command = mcp_login_command(key) if key.startswith("mcp:") else f"lop login {label}"
    if code == "grant_invalid":
        return (
            f"The '{label}' sign-in on {owner} has expired. Run '{command}' on {owner}, "
            "then try again."
        )
    left = render_retry_after(retry_after_ms)
    when = f"Try again in about {left}" if left else "Try again shortly"
    if code == "refresh_failed":
        head = f"{lead} could not refresh the '{label}' sign-in just now."
    else:
        head = f"{lead} has no newer '{label}' token than the one the provider refused."
    return f"{head} {when}; if it keeps failing, run '{command}' on {owner}."


def _one_line_device_name(name: str) -> str:
    """A peer-authored device name, safe and bounded for one line of an error.

    The same treatment a notice label gets (:func:`_account_label`):
    ``ansi.sanitize_prompt_line`` strips control sequences, collapses every run
    of whitespace (newline, CR) to one space and makes format characters (RLO,
    zero-width) visible; the result is middle-elided to the notice bound.
    """
    from local_operator.ansi import sanitize_prompt_line

    text = sanitize_prompt_line(name or "", limit=_NOTICE_LABEL_SOURCE_LIMIT).strip()
    if len(text) <= _NOTICE_LABEL_LIMIT:
        return text
    return _middle_elide(text, _NOTICE_LABEL_LIMIT)


#: THE ONE COMMITMENT THE DESIGN MAKES ABOUT ENDING A COPY (§2.3). These exact lines close
#: ``credential revoke`` on a stored secret, every ``member rm`` ending, and the network
#: guide's credentials section. Two surfaces say the same thing in their own words instead:
#: the ``mark`` receipt (it only SETS a policy, so it speaks of a holder that never
#: reconnects) and ``credential revoke`` on a provider key, whose pre-S4 closing sentence
#: ("a copy of the key taken out of that device never expires ...") carries the second half
#: for THAT credential. A test pins that boundary, so the day it prints these lines too the
#: guide and the design doc that scope the claim fail with it. It is not a disclaimer: it
#: states the actual limit of a wipe (a copy the owner can still reach ends; one that has
#: left the owner's control does not) and the only effective ending (rotation at the source).
#:
#: TENSE-FREE, AND NEVER THE TOMBSTONE'S VERB (design review round 1, D2). It is printed
#: after states in which nothing has been removed yet ("a wipe notice … is queued", "…
#: could NOT be confirmed deleted"), where the first draft's "This removed the copies it
#: could reach" claimed a completed action on exactly the arms that say nothing completed;
#: and on the ``member rm`` receipt it re-used "removed" — the tombstone's verb, printed a
#: line above it — for the wipe. "Ends" is the design's own word for the ending and is true
#: in every state.
#:
#: TWO LINES, ONE FACT EACH: every neighbouring receipt appends one fact per line, and the
#: joined sentence was a single 132-column line carrying two claims. ``COPY_CEILING_SENTENCE``
#: is the same words joined by a space — the form the guide and the design quote — and a
#: test reads both documents back through it, so the three places the commitment lives
#: cannot drift apart unnoticed.
COPY_CEILING_LINES: tuple[str, str] = (
    "This ends the copies the owner can still reach.",
    (
        "A copy that has left the owner's control can only be ended by rotating the secret "
        "at its source."
    ),
)
COPY_CEILING_SENTENCE = " ".join(COPY_CEILING_LINES)


def render_copy_revoke_notice(
    peer_name: str, key: str, *, copied: bool, wiped: bool, unacknowledged: bool = False
) -> list[str]:
    """What a revoke says about the COPY half, per state (§4.3, "which happened"), as lines.

    ``copied`` — the owner's ack ledger holds a row for this member's copy of ``key``;
    ``wiped`` — that row has since been confirmed deleted. ``unacknowledged``
    means a durable dispatch without a confirming ACK; it is never promoted to
    ``copied``. Both receipt and wipe selection use the same conservative open-copy
    union, so losing a delivery ACK cannot make a known send disappear.

    A RECEIPT SAYS WHAT THE LEDGER HOLDS, NEVER WHAT THE WORLD HOLDS (design review round 1,
    D1). An absent record is not proof that a device holds nothing. Dispatch-aware callers
    report known sends separately even when their delivery ACK was lost; the no-copy arm
    must not deny that tracking or promise that historical/unrecorded copies never existed.
    The stored-secret caller prints the source-rotation ceiling after EVERY arm (the
    provider-key caller keeps its own closing sentence).

    ``key`` is the placement key; a store secret is named by its bare name
    (:func:`render_key_name`) and any other key as typed.
    """
    name = render_key_name(key)
    if not copied and not unacknowledged:
        return [
            f"no copy of '{name}' is recorded on {peer_name}, so there is no wipe to send",
        ]
    if wiped:
        return [f"the copy of '{name}' on {peer_name} was already wiped"]
    pending = (
        [f"a copy of '{name}' was sent to {peer_name} but its delivery was never acknowledged"]
        if unacknowledged
        else []
    )
    return [
        *pending,
        f"a wipe notice for '{name}' is queued for {peer_name}: the copy is deleted on "
        "its next contact",
    ]


def render_lend_label(key: str) -> str:
    """The name a removal receipt shows for a lent credential (G9 review R1-3).

    PROSE, not an identifier (:func:`render_key_name`'s split): an ``mcp:<url>``
    key shows only the server's host (``MCP server mcp.example.com``), because the
    full URL is an internal spelling and may carry a query string the operator
    never typed and should not see echoed. Everything else reads as
    :func:`render_key_name` renders it. ``--json`` keeps the raw ``key``.
    """
    if is_mcp_key(key):
        try:
            host = urlsplit(mcp_url_from_key(key)).hostname or ""
        except ValueError:
            host = ""
        return f"MCP server {host}" if host else "an MCP server"
    return render_key_name(key)


def render_removal_lends(
    peer_name: str,
    *,
    revoked: int,
    open_lends: list[dict[str, Any]],
    told: int,
    renewal_ended: int = 0,
    now_ms: int | None = None,
) -> list[str]:
    """What a ``member rm`` receipt says about the credentials it LENT that member (G9).

    The copies sentence covers stored secrets; this one covers lends — bearers the
    member borrowed and may hold in memory. Four classes, never merged:

    - revocation requested at the source: GitHub App tokens the live broker still
      tracks. The DELETE runs off-thread after this receipt and retries while the
      relay runs, so this never says "revoked" (review R1-1 / S1 / QA-F1);
    - renewal handed back: this device renews that login itself again. Nothing on
      the member is revoked by it, so it is never counted with the above (R1-2);
    - told: the member was reachable, so the removal reached it over its link and
      its own client drops what it borrowed — told, not confirmed;
    - left usable: the member was NOT reachable, so it keeps serving each from its
      offline hold until the named moment. A removed member is never contacted
      again, so nothing will shorten that from here; the only remedy is the
      copies' one — rotate at the source. That sentence is said ONCE, then the
      credentials are listed (R1-5).

    Display labels and absolute UTC moments only (:func:`render_lend_label`): no
    token, no account label, no raw key.
    """
    lines: list[str] = []
    if revoked > 0:
        noun = "lend" if revoked == 1 else "lends"
        lines.append(
            f"revocation requested at the source for {revoked} GitHub App {noun} to "
            f"{peer_name} (retried while this relay runs; each token expires within its hour)"
        )
    if renewal_ended > 0:
        noun, pronoun = ("login", "it") if renewal_ended == 1 else ("logins", "them")
        lines.append(
            f"this device stopped waiting on {peer_name} for {renewal_ended} lent {noun} "
            f"and renews {pronoun} itself again (this ends no token {peer_name} already holds)"
        )
    if told > 0:
        noun = "lend" if told == 1 else "lends"
        lines.append(
            f"{peer_name} was told over its live link to drop {told} borrowed {noun} "
            "(its own client ends them; this device cannot confirm it)"
        )
    now = time.time() * 1000 if now_ms is None else now_ms
    still = [lend for lend in open_lends if int(lend.get("until_ms") or 0) > now]
    if still:
        lines.append(
            f"{peer_name} was not reachable, so these stay usable there until the time "
            "shown; nothing can revoke them from here and a removed member is never "
            "contacted again — rotate each at its source to end it sooner:"
        )
        for lend in still:
            until_ms = int(lend.get("until_ms") or 0)
            until = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(until_ms / 1000))
            lines.append(f"  {render_lend_label(str(lend.get('key') or ''))} until {until}")
    return lines


def render_removal_endings(
    peer_name: str, *, copies: int, wiped: int, timed_out: int = 0, unacknowledged: int = 0
) -> list[str]:
    """What a ``member rm`` receipt says about the copies that member holds.

    §2.3's discipline, applied to the removal path (review round 1, Q1): an
    ending that cannot complete must SAY SO rather than read as done. A removed
    member is never contacted again, so there is no "next contact" to defer to —
    whatever the removal exchange confirmed is final, and every unconfirmed copy
    is the operator's to end by rotation. The counts come from the same ledger
    the listing reads, so receipt and ledger cannot disagree.

    THREE CLASSES, because they mean different things (review round 2, F1):
    ``wiped`` is confirmed by the member's own answer; ``timed_out`` is an
    attempt whose answer did not arrive inside the frame bound — the member MAY
    still be completing the delete (measured: it finished ~2 s after the owner
    gave up) — and the remainder were never contacted at all (no link, an error
    answer, or the budget ran out), where the copy is certainly still there.
    The timeout line must not be the unreachable line: an operator told
    "could NOT be confirmed deleted" about a copy that was deleted reads the
    ledger as still holding material it does not hold.

    ONE NOUN, IN THE RIGHT NUMBER, AND THE CEILING ON EVERY ARM (design review round 1,
    D8 and D1's shape). "copied secret(s)" was a third noun for what the whole family
    calls a copy, and the all-confirmed arm was the one removal state without the
    ceiling — the state that claims the most withholding the sentence about what it did
    not do. The noun agrees with the TOTAL (``2 of 3 copies``, ``1 of 1 copy``); the
    ``mark`` receipt next door already pluralises the same way.
    """
    if copies <= 0:
        return []
    noun = "copy" if copies == 1 else "copies"
    unconfirmed = max(0, copies - wiped)
    if unconfirmed == 0:
        verb = "was" if copies == 1 else "were"
        return [
            f"{copies} {noun} on {peer_name} {verb} deleted (the ending is confirmed)",
            *COPY_CEILING_LINES,
        ]
    lines: list[str] = []
    timed = min(max(0, timed_out), unconfirmed)
    missed = unconfirmed - timed
    if timed:
        lines.append(
            f"{timed} of {copies} {noun} on {peer_name} timed out — the member "
            "may still complete the deletion; it is never contacted again, so it cannot "
            "be re-checked"
        )
    if missed:
        lines.append(
            f"{missed} of {copies} {noun} on {peer_name} could NOT be confirmed "
            "deleted; a removed member is never contacted again"
        )
    # SENT IS NOT HELD. A copy the owner sent whose ack never arrived is counted
    # as open (the member may hold it), but the receipt must not let it read as a
    # copy the member confirmed: it says which of the open ones that is.
    pending = min(max(0, unacknowledged), unconfirmed)
    if pending == 1:
        lines.append(f"1 copy on {peer_name} was sent but its delivery was never acknowledged")
    elif pending > 1:
        lines.append(
            f"{pending} copies on {peer_name} were sent but their delivery was never acknowledged"
        )
    lines.extend(COPY_CEILING_LINES)
    return lines


#: The head every account-change notice carries. The '[session …]' form is this
#: tree's convention for session records that are not conversation (incidents,
#: the MCP warning), and '[session credential]' is the family's own credential
#: head — measured at 20 cells against the first cut's 28, which wrapped the
#: sentence onto a third row at 60 columns (design round 1, D5). The message TYPE
#: carries the distinction now; nothing consumes the longer words, and there is no
#: peek heading of this type at all — a peek step is model context, so
#: ``harness/comms.py``'s ``is_peek_step_entry`` refuses this row outright (#3098
#: round 1, R1).
_BINDING_NOTICE_HEAD = "[session credential] "


def _device_phrase(name: str, fallback: str) -> str:
    """The owner as a person reads it: the operator's name for the device.

    §2.5's rule — never a device id in a person-facing sentence; the id is
    meaningless to a reader, and when no name is known the sentence says WHAT
    the thing is ("another device") rather than inventing a name for it.
    """
    return name.strip() or fallback


#: Display bound for a sign-in label inside a notice, in characters — the same
#: bound the offer frame puts on the label (``offers.MAX_OFFER_LABEL``), so one
#: account reads the same length on both surfaces.
_NOTICE_LABEL_LIMIT = 64

#: How much of a label is sanitised before the display bound is applied. Well
#: above ``providers/auth_store.IDENTITY_LIMIT`` (256), so a real label is
#: shortened as a whole rather than pre-cut at an arbitrary point; a label past
#: even this is bounded first, which is a stated limit rather than a silent one.
_NOTICE_LABEL_SOURCE_LIMIT = 4096


def _middle_elide(text: str, limit: int) -> str:
    """``text`` shortened to ``limit`` cells with its MIDDLE dropped.

    WHY BOTH ENDS SURVIVE (design round 1, D1): a plain tail cut throws away
    exactly where two labels most often differ — the end of the local part — so
    two accounts rendered the identical sentence and a genuine account switch
    could not be seen at all. Keeping a prefix AND a suffix means a difference
    near either end stays visible.

    The elision is taken INSIDE the local part when the value is an email: two
    logins on one account provider share the domain, so spending the tail's
    budget on it would waste the very characters that distinguish them.

    This is a display convenience, never an identity. Sentences can still
    coincide when two labels differ only in the middle that was cut; the journal
    row's own ``credential_id`` is what separates accounts for the transcript's
    fold (``tui/session_presentation.py``), so a real change is never lost to a
    rendering collision.
    """
    local, at, domain = text.partition("@")
    if len(text) <= limit:
        return text
    if at and len(domain) + 9 <= limit and len(local) >= 4:
        room = limit - len(domain) - 2  # the "@" and one ellipsis
        head = room // 2
        tail = max(1, room - head)
        return f"{local[:head]}\u2026{local[-tail:]}@{domain}"
    room = limit - 1  # one ellipsis
    head = room // 2
    tail = max(1, room - head)
    return f"{text[:head]}\u2026{text[-tail:]}"


def _account_label(label: str) -> str:
    """The sign-in label as it may appear in a notice: one printable line.

    WHY SANITISED: a borrowed row's label is the grant's identity, i.e. text a
    PEER device chose, and the notice is painted verbatim into the operator's
    terminal on every replay. ``sanitize_prompt_line`` is the tree's one
    helper for "untrusted text rendered as one line a person must read
    literally": escapes stripped, format characters made visible, whitespace
    collapsed, length bounded.

    WHY MIDDLE-ELIDED rather than truncated: see :func:`_middle_elide` — a tail
    cut made two distinct accounts render one sentence (design round 1, D1).

    AND NO DIGEST, HASH OR OTHER DERIVED IDENTIFIER IS APPENDED. An unkeyed
    digest of a low-entropy label (an email) is dictionary-reversible, and
    recording it in a transcript row would put a linkable pseudonym for the
    operator's account into the journal, the move copies and every peer replica
    — the very class of leak this row's operator-only rule exists to stop. The
    identity a fold needs is the row's own ``credential_id``.

    WHERE IT MAY APPEAR: the operator-facing transcript row, and nowhere else —
    the surface list lives on ``SESSION_BINDING_NOTICE_MESSAGE_TYPE`` in
    ``harness/message_types.py``. A peek/step result is model context and must
    never receive this string (``harness/comms.py`` ``is_peek_step_entry``).
    """
    from local_operator.ansi import sanitize_prompt_line

    text = sanitize_prompt_line(label or "", limit=_NOTICE_LABEL_SOURCE_LIMIT)
    if len(text) <= _NOTICE_LABEL_LIMIT:
        return text
    return _middle_elide(text, _NOTICE_LABEL_LIMIT)


def _login_phrase(label: str, provider: str, owner: str) -> str:
    """The serving login as the row knows it: label first, else provider+owner.

    The ONE noun across the arms is "login" — the word the module's own remedy
    tells the operator to run (`lop login openai`) — and the label (the
    operator-facing account string, when the row carries one) is what answers
    "which of my two logins" when both belong to the same owner.
    """
    label = _account_label(label)
    if label:
        return f"{label} on {owner}"
    return f"the {provider} login on {owner}"


def render_binding_notice_repeat(text: str, *, seen: int, accounts: int = 1) -> str:
    """``text`` with a quiet count of the rows it stands for — the operator row ONLY.

    WHY (design round 1, D2, and the manager's group fold): a run of identical
    notices paints as ONE row now, so a reader could not tell a single change
    from a run of forty, and a fold that hides its own arithmetic is a quieter
    version of the flood it replaced.

    TWO counts, because they are two facts. ``seen`` is how many rows folded in.
    ``accounts`` is how many distinct store rows the run named, and it is the
    honesty that makes the fold safe: two accounts CAN render one sentence (the
    label is a bounded rendering), and a run that covered both says so instead of
    silently reporting one. A run naming one account, or naming none (an older
    row with no ``credential_id``), prints the bare multiplier.

    WHAT IT STILL DOES NOT SAY: "N account changes". The rows behind a run are the
    recording's own repetitions — one account re-announced, or the resolves of a
    subagent misattributed to its parent — so ``seen`` is a volume fact, and
    ``accounts`` is the disclosure of what that volume contained.

    WHY "logins", AND WHY THIS SPELLING (design round 2, D3): "login" is the noun
    the rest of this module already uses for one account on one owner
    (``_login_phrase``, and the remedy ``lop login <provider>``), so the marker
    names the thing the operator has two of rather than introducing a second word
    for it. It is 2 cells shorter than "accounts".

    AND THE MARKER MOVES WHOLE, NEVER IN PIECES (design round 3, D4). The
    notice's wrapper is ``wrap_cells``, which breaks on the ASCII SPACE only, so
    the two spaces before ``×`` are the marker's one legal break point and
    everything after it is NBSP-joined — the same trick, and the same reason, as
    ``SendFailureNotice._SEND_AGAIN_CONTROLS`` in ``tui/session_presentation.py``.
    So the marker either stays inline or moves under the sentence WHOLE: at 100
    columns a 77-cell flood sentence reads ``… on my-mac.`` / ``×20 · 2 logins``,
    and a longer device name (``damians-macbook-pro``) reads the same way — the
    marker whole on the second line either way, which both round-3 frames show.
    The one bound: this holds while the notice's text area is at least as wide as
    the marker itself (14 cells), because below that ``wrap_cells`` has no choice
    but to break a token that no longer fits (design review round 3, NIT-1).

    It lives HERE, beside the sentence it annotates, because this module is the
    credential copy home; the fold in ``tui/session_presentation.py`` calls it
    rather than spelling a marker of its own.
    """
    if accounts > 1:
        return f"{text}  \u00d7{seen}\u00a0\u00b7\u00a0{accounts}\u00a0logins"
    return f"{text}  \u00d7{seen}"


def render_binding_change_notice(
    binding: CredentialBinding,
    previous: CredentialBinding,
    *,
    self_device: str,
) -> str:
    """The ONE operator-visible notice for an account change (memo D1, M3-M6).

    Written once per appended change row by the recorder's ``on_change`` seam
    (``Session.journal_credential_binding_change``); the row persists it to the
    transcript, and it is deliberately NOT model-visible (see
    ``SESSION_BINDING_NOTICE_MESSAGE_TYPE``).

    Returns ``""`` — "nothing a person must be told", a label-only refinement
    of the same account — and the caller journals nothing; the ROW still
    records the refinement, because the replacement-state rule keeps the
    newest snapshot complete.

    TWO CONSTRAINTS PIN THE SENTENCES (design round 1, D1/D2):

    * **state the fact, not the cause.** The sibling-pick arm fires on ANY
      blocked row — a real quota verdict, a plain 429 rotation, a
      family-scoped block (`model:<family>`, which stops one family and not the
      account), or a remote borrower's report — and the row cannot tell them
      apart, so the sentence may not name a cause only one of them has.
    * **no deictics.** The row is persisted, replayed, and MOVES between
      devices (this slice's E2 cell), so "this turn" and "this device" would
      point at whatever is around them when read back. Every arm is framed as a
      recorded transition and names its devices from the rows themselves.

    ``self_device`` is the recording device's id, which the row cannot carry:
    it is what lets M4 (the session moved onto the recording device's own
    login) be told apart from M6 (the owner moved). The design round owns the
    copy; the STRUCTURE (which change produces which sentence, and that a
    change is never silent) is what the cells pin.
    """
    provider = binding.provider or "credential"
    # THE ACCOUNT IS NAMED in every arm that has a label: two logins on one
    # device rendered the identical sentence, so a genuine switch and a
    # spurious one (a subagent's account misattributed to its parent) were
    # indistinguishable on screen. The label is what tells them apart.
    now_label = _account_label(binding.identity_label)
    was_label = _account_label(previous.identity_label)
    owner_changed = binding.owner_device != previous.owner_device
    id_changed = binding.credential_id != previous.credential_id
    if not owner_changed and not id_changed:
        # A label refinement, or nothing at all: the same account still serves.
        return ""

    if owner_changed and binding.owner_device == self_device:
        # M4 — the recording device gained its own login and the local-first
        # cascade took the session onto it. Names the account it came FROM and
        # the device it landed on (the row's own name field).
        where = _device_phrase(previous.owner_device_name, "another device")
        was = f"using {_login_phrase(was_label, provider, where)}"
        landed = _device_phrase(binding.owner_device_name, "the recording device")
        which = f" ({now_label})" if now_label else ""
        return (
            f"{_BINDING_NOTICE_HEAD}This session was {was}; "
            f"it moved onto {landed}'s own {provider} login{which}."
        )

    if owner_changed and previous.owner_device == self_device:
        # M4's mirror — the local login the session was using is gone (deleted,
        # or no longer resolvable), so the borrow rung answers now.
        was_local = _device_phrase(previous.owner_device_name, "the recording device")
        who = _device_phrase(binding.owner_device_name, "another device")
        now = _login_phrase(now_label, provider, who)
        return (
            f"{_BINDING_NOTICE_HEAD}This session was running on "
            f"{_login_phrase(was_label, provider, was_local)}; it is now served by {now}."
        )

    if owner_changed:
        # M6 — an ownership move (the placement ceremony ran elsewhere). Names
        # the NEW owner once, with the old one as context.
        was_owner = _device_phrase(previous.owner_device_name, "another device")
        now_owner = _device_phrase(binding.owner_device_name, "another device")
        now = _login_phrase(now_label, provider, now_owner)
        return (
            f"{_BINDING_NOTICE_HEAD}This session is now using {now} "
            f"(previously served by {was_owner})."
        )

    if binding.owner_device == self_device:
        # Same device, different row: the local walk re-picked (a re-login, or a
        # sibling the operator added). Rare, and still an account change.
        landed = _device_phrase(binding.owner_device_name, "the recording device")
        now = _login_phrase(now_label, provider, landed)
        return f"{_BINDING_NOTICE_HEAD}This session is now using {now}."

    # M3 — the owner-side sibling pick: same owner, a different row. States the
    # FACT of the rotation, never its cause (the row cannot tell the four
    # block writers apart), and names the login it landed on when the row
    # carries a label (design D6). "another", not "its other": the number of
    # logins is unknown, and a third sibling would make "other" a lie
    # (design round 2, N2).
    owner = _device_phrase(previous.owner_device_name, "the owner device")
    landed_on = f" ({now_label})" if now_label else ""
    return (
        f"{_BINDING_NOTICE_HEAD}The {provider} login on {owner} went out of "
        f"rotation, and the next turn ran on another {provider} login{landed_on}."
    )
