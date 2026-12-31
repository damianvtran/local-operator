"""The ``github`` credential: a forge bearer from the owner's source ladder.

WHAT THIS CREDENTIAL IS, AND WHY IT IS NOT A PROVIDER LOGIN. Every other key in
``placement`` names a login this device holds in its own ``auth.db`` and serves
through ``AuthStore``. ``github`` has no row anywhere: the OWNER serves a bearer
resolved at serve time from the source ladder below, hands it to a borrower over
the existing broker wire, and the borrower uses it for ``git`` and ``gh`` —
never for provider calls. So this module is the adapter the broker dispatches
to, plus the borrower-side delivery (env construction, the git credential
helper, and the self-revoke belt).

THE SOURCE LADDER (``docs/design/mesh-consent-provisioning.md`` §3.2), strongest
first, resolved by :func:`resolve_source` on the owner at EVERY serve:

1. ``GITHUB_APP`` — one JSON blob (``app_id``, ``installation_id``, PEM private
   key) in the owner's encrypted secret store; today's mint path runs unchanged.
   The optional STRONGER arm: server-side narrowed at mint and revocable per
   token (``DELETE /installation/token``). A configured-but-broken App REFUSES
   rather than falling through — falling through would silently lend a wider
   credential than the operator configured.
2. ``GITHUB_TOKEN`` — a PAT-class secret in the same store: the durable,
   revocable-at-the-forge arm the guide teaches (a fine-grained PAT scoped to
   the designated repositories with an expiry). Not minted here, so there is no
   server-side revoke handle and the revocation receipt says so (§3.3).
   Lent only after :func:`check_limited_token` confirms with GitHub that it IS a
   fine-grained token; every other kind, and a check that cannot be completed,
   is refused.

A DEVICE LENDS ONLY A LIMITED CREDENTIAL. The owner's ``gh`` CLI login is the
account's full user token, so it is never lent: :func:`resolve_source` still
names it (:data:`SOURCE_GH`) when it is all this device has, and the serve path
answers with :data:`CODE_LIMITED_TOKEN_REQUIRED` and the one step that repairs
it. The device's OWN use of ``gh`` (``code_requests``, the operator's shell) does
not pass through here and is unchanged.

With nothing at all the adapter refuses ``no_local_credential`` in the reader's
own terms (push and PR-write are unavailable until a source is configured; public
clones and non-GitHub work are unaffected).

THE NARROWING TRAVELS WITH THE GRANT (field finding, live remote-node E2E). The
allow-list is an owner-side designation, but its ENFORCEMENT is the borrower's
helper, so it must reach the borrower's config — a list that lives only on the
owner shipped a live node whose every push died at ``could not read Username``
because its own config had none. The owner now attaches its CURRENT designation
to every github grant (:func:`grant_narrowing` → ``Grant.narrowing``), and the
borrower writes it into its own config before the child runs
(:func:`remember_delivered_repositories` — idempotent, receipted, never fatal).
A device with no list still refuses: the fail-closed backstop is unchanged, it
is just no longer a manual step on every node.

THE DEFAULT DESIGNATION IS ENUMERATED, NEVER A WILDCARD (operator decision,
2026-11-12). An owner that sets no ``repositories`` lends for every repository
its serving arm can PUSH to, minus ``network.credentials.github.excluded``:
:func:`designation` asks GitHub for that list (``GET /user/repos`` keeping
``permissions.push`` for a token, ``GET /installation/repositories`` for the App),
caches it with its timestamp, and the result is an explicit, enumerated list — on the
share receipt, in readiness, on the wire, and as the App mint's ``repositories``.
Nothing anywhere becomes "all repositories"; a
failed enumeration falls back to the last good list and SAYS so, and with no
last good list the serve is refused by name.

Each authoritative delivery carries ``{digest, generation}``: it REPLACES the
borrower's list (an explicit clear is refuse-all), and an older cached delivery
never overwrites a newer one. Enumeration does not bypass that ordering fence.

DEVICE-SCOPED BY CONSTRUCTION (design F3). The borrower side has no
rail-authenticated session identity — a same-uid process can claim any
``for_session`` — so a session-scoped grant would enforce nothing. A session id
therefore travels ONLY as attribution (audit rows, cache keying), and both
directions refuse a session-scoped row by name: the share verb at the document
(``placement.py``) and the owner at serve time (:meth:`MeshCredentialBroker`
dispatch in ``owner.py``). The disclosure that follows — any process or session
on the borrower node can borrow while the share stands — is stated on the share
receipt and in the network guide (the mandated T7(b) copy), and §3.4's honesty
clause rides it for the token arms: only the App is narrowed server-side, so
the end the operator wants must be named for the arm that served.

DEVICE-SCOPED BY CONSTRUCTION (design F3). The borrower side has no
rail-authenticated session identity — a same-uid process can claim any
``for_session`` — so a session-scoped grant would enforce nothing. A session id
therefore travels ONLY as attribution (audit rows, cache keying), and both
directions refuse a session-scoped row by name: the share verb at the document
(``placement.py``) and the owner at serve time (:meth:`MeshCredentialBroker`
dispatch in ``owner.py``). The disclosure that follows — any process or session
on the borrower node can borrow while the share stands — is stated on the share
receipt and in the network guide (the mandated T7(b) copy).

THE F1 CLOSE, WHICH IS WHY THE ENV IS SAFE. A node's global
``credential.helper=store`` would otherwise receive the brokered token on
``approve`` and write it to ``~/.git-credentials``. The delivery therefore resets
the helper list FOR GITHUB.COM ONLY before adding the brokered helper
(``GIT_CONFIG_COUNT=3`` + the empty first entry) — spike-proven: with the reset,
github.com resolves to the brokered helper alone while other hosts keep their
configured helpers; without it the store receives and persists the token. The
helper itself re-checks ``protocol``/``host`` and requires a well-formed ``path``
in the configured allow-list, so a lookalike host or a naive
``git credential fill`` extraction is refused. `git` rides the helper;
``gh`` rides ``GH_TOKEN``/``GITHUB_TOKEN`` (gh has no credential-helper
protocol, so the env is the only carrier for that leg).

MINT-REVOKE (design F4). The owner keeps a bounded in-memory registry of
minted-but-unrevoked tokens per ``(key, holder)`` and calls
``DELETE /installation/token`` at each token's HOLD end on the broker's own
loop; ``credential revoke`` and a panic revoke immediately (the
``credential_revoke`` local op, ``revoke_all_outstanding``). Revoke is idempotent: a
token that no longer authenticates IS the goal state. A failed call is recorded and
retried while this process lives; if no revoke can ever be delivered, the token falls
back to its own 60-minute ceiling. The borrower holds a best-effort belt: it
self-revokes the installation tokens it fetched at their hold end, and at once when
it drops one for a panic, a share revoke or a lost membership (:func:`revoke_now`).

WHY THE HOLD END AND NOT THE 15-MINUTE GRANT WINDOW (operator decision
2026-11-14, "Yes, GitHub and MCP"): a node keeps a lent GitHub login through the
24 h offline hold (#3922) exactly like a model login. A window-end DELETE would hand
the held serve a token this device or its owner had already killed, so both
scheduled revokes moved to ``Grant.hold_end_ms`` — which for an installation token
is its own 1 h ceiling, because the hold never outlives the token. Only App
installation tokens are DELETEd: a PAT has no revoke endpoint, so a DELETE at one was
a 401 that only looked like a revoke.

Stdlib only at import: the relay imports the credentials package at
construction, so ``jwt`` and ``httpx`` are imported inside the functions that
reach the wire.
"""

from __future__ import annotations

import binascii
import contextlib
import dataclasses
import datetime
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence
from urllib.parse import unquote_to_bytes, urlsplit

from local_operator.i18n.keys import wire_github as _github_strings
from local_operator.i18n.text import tr as _github_tr

_github_text = _github_tr("wire.github")

logger = logging.getLogger("local_operator.network.credentials.github")

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

#: The placement key AND the provider spelling: this credential is not a
#: provider login, so the two are the same string on purpose (a second spelling
#: is how a share and a borrow come to disagree about which key they mean).
GITHUB_KEY = "github"

#: The placement row's kind. ``CredentialRef.kind`` on the wire carries it too.
#: The kind names the ROW (one github placement), not the arm that served this
#: window: the ladder can change arm between windows (a token today, an App
#: tomorrow) while the share stands. Per-source wording therefore branches on
#: ``resolve_source``, never on this string.
GITHUB_KIND = "github-app"

#: The owner's secret-store entry. ONE JSON blob: ``app_id``, ``installation_id``,
#: ``private_key`` (PEM). One name, so the checklist is one command; see
#: ``local_operator/guides/network/GUIDE.md``.
APP_SECRET_NAME = "GITHUB_APP"

#: The desktop GitHub integration's stored token (``server/plugin_catalog.py``),
#: referenced by its MCP header as ``${GITHUB_MCP_TOKEN}``. A class-2 store secret
#: that follows the SAME limited-token rule as ``GITHUB_TOKEN``: a classic or OAuth
#: token in this name is never copied to another device.
MCP_TOKEN_SECRET_NAME = "GITHUB_MCP_TOKEN"

#: Hosts whose MCP server definitions are GitHub: an MCP login behind one is a
#: GitHub credential and is lent only after the same limited-token check. A
#: subdomain of these domains is GitHub-owned too.
GITHUB_MCP_HOSTS: frozenset[str] = frozenset(
    {"api.githubcopilot.com", "api.github.com", "github.com"}
)

#: Where the designated repositories live. The SAME key is read by the owner (the
#: mint narrows to it — and refuses when it is empty rather than minting a token
#: that covers the whole installation) and by the borrower's helper as its
#: use-time backstop.
REPOSITORIES_PATH: tuple[str, ...] = ("network", "credentials", "github", "repositories")

#: The default: no EXPLICIT list. An unset designation is no longer a refusal: the
#: owner enumerates what its arm can push to (:func:`designation`). An empty list
#: still never means "no narrowing" anywhere — ``repositories`` absent on the
#: wire would grant the token access to everything the installation covers, so
#: the mint and the helper both refuse an empty one.
DEFAULT_REPOSITORIES: tuple[str, ...] = ()

#: The operator's per-repository opt-outs from the enumerated default. Read on
#: EVERY serve (never cached), because removal is the security direction: a repo
#: excluded here stops being pushable on borrowers at their next borrow/refresh.
EXCLUDED_PATH: tuple[str, ...] = ("network", "credentials", "github", "excluded")

#: How long an enumerated list is reused before the next serve re-asks GitHub.
#: Six hours: a repo the owner GAINS reaches borrowers within that bound (or at
#: once through ``credential github repos --refresh`` and every share), and a
#: repo the owner LOSES push to is refused by GitHub itself whatever the list
#: says, so staleness here can only delay a widening, never cause one. Shorter
#: would put a paginated API walk on the serve path several times an hour.
ENUMERATION_MAX_AGE_S = 6 * 3600.0

#: ``per_page`` is GitHub's maximum; the page bound keeps one walk finite (3000
#: repositories). A login past it is refused by name rather than listed partly:
#: a truncated enumeration would silently drop repos the operator expects.
ENUMERATION_PAGE_SIZE = 100
ENUMERATION_MAX_PAGES = 30

#: The largest designation that may travel on a grant. It equals the peer
#: boundary's own bound (``credentials.types.MAX_NARROWING_LIST_ENTRIES``, pinned
#: equal by a unit test) and the owner REFUSES a larger list instead of sending
#: it, because a boundary that truncated it would deliver a different list than
#: the owner designated — the digest check that rides with #3841 fails on exactly
#: that, and a silent cut would drop repos from the borrower's backstop.
MAX_DESIGNATED_REPOSITORIES = 2000

#: GitHub's own limit on ``repositories`` in one installation-token request. One
#: bearer cannot be chunked across mints, so an App designation over it is
#: refused with the remedy (opt some out, or set an explicit list).
APP_MINT_MAX_REPOSITORIES = 500

#: The enumeration cache, under the network root: ``{arm, identity, fetched_at,
#: repositories, error, error_at}``. Not a secret (repository names), written
#: 0600 through the package's one private-JSON writer anyway.
ENUMERATION_CACHE_NAME = "github-pushable.json"

#: Where a designation came from — the word readiness and the receipt print.
ORIGIN_EXPLICIT = "explicit"
ORIGIN_ENUMERATED = "enumerated"
ORIGIN_LAST_GOOD = "last_good"
ORIGIN_UNAVAILABLE = "unavailable"

#: The API surface. ``2022-11-28`` is the version the shipped endpoint shapes
#: were verified against (mint: ``repositories`` + ``permissions``; revoke:
#: ``DELETE /installation/token`` -> 204, idempotent).
GITHUB_API_BASE = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"

#: The permissions the mint asks for, fixed rather than configurable: the two a
#: git push and a pull request need. A narrower request would refuse at the
#: first ``git push``; a wider one would be a capability nobody asked for.
GITHUB_PERMISSIONS: dict[str, str] = {"contents": "write", "pull_requests": "write"}

#: The stored PAT-class secret (the ladder's second arm): ONE opaque short line,
#: the token itself — a fine-grained PAT scoped to the designated repositories
#: with an expiry is the shape the guide teaches. A ``GITHUB_TOKEN``-class NAME
#: on purpose: it is the spelling a ``gh``/CI user already recognises.
TOKEN_SECRET_NAME = "GITHUB_TOKEN"

#: What this device has, strongest first (§3.2). ``""`` — nothing — is
#: ``no_local_credential`` at serve time. THE ONE ORDER: the lender resolves
#: with :func:`resolve_source` and the receipts name the arm with it, so
#: "which source serves" cannot drift between serving and the copy.
#: ``SOURCE_GH`` is an answer, not an arm: a ``gh`` login is all there is here,
#: and it is not in :data:`LENDABLE_SOURCES`.
SOURCE_APP = "app"
SOURCE_TOKEN = "token"
SOURCE_GH = "gh"

#: The sources another device may be lent from. Every "can this device lend?"
#: question reads this one tuple, so a surface cannot promise what the serve
#: path refuses.
LENDABLE_SOURCES: tuple[str, ...] = (SOURCE_APP, SOURCE_TOKEN)

#: GitHub's documented prefix for a fine-grained personal access token. Necessary,
#: not sufficient: :func:`check_limited_token` also asks GitHub.
LIMITED_TOKEN_PREFIX = "github_pat_"

#: GitHub states an OAuth-scoped credential's scopes in this response header (a
#: classic token, an OAuth login; EMPTY for one with no scopes). A fine-grained
#: token has permissions instead of scopes, so the header's presence alone, not
#: its value, says "not limited".
SCOPES_HEADER = "x-oauth-scopes"

#: When the authenticating token expires; absent for a token with no expiry.
EXPIRY_HEADER = "github-authentication-token-expiration"

#: From this long before expiry the surfaces ask for a replacement.
EXPIRY_WARN_S = 14 * 86400.0

#: The prefilled fine-grained token form. ``name``, ``description``,
#: ``expires_in`` and the permission names are GitHub's documented template
#: parameters ("Pre-filling fine-grained personal access token details using URL
#: parameters"). Repositories have no parameter, so the person picks them there.
LIMITED_TOKEN_FORM_URL = "https://github.com/settings/personal-access-tokens/new"
LIMITED_TOKEN_EXPIRES_DAYS = 90

#: The ladder's "we cannot tell" answer: the encrypted store EXISTS but cannot
#: be read, so an arm may be present that must not be skipped (review round 1,
#: M1). Deliberately distinct from ``""`` — an empty ladder falls through to
#: ``no_local_credential``; an unreadable store REFUSES by name, because the
#: repair is the store and not a new credential.
SOURCE_UNREADABLE = "unreadable"

#: How much of ``gh``'s hosts file one read may take. gh writes a few hundred
#: bytes; the bound exists so a pathological file cannot make the lender read
#: it wholesale — and an oversized file is refused BY NAME, never parsed
#: partially (a half-read credential file must not serve half a token).
_GH_HOSTS_READ_LIMIT = 64 * 1024

#: The refusal codes the ladder's arms add to the broker's closed set
#: (registered in ``types.BROKER_ERROR_TTL_MS``; borrower sentences in
#: ``messages.py``). Both are OWNER-side states no retry from the borrower can
#: change — the operator repairs the owner — so they cache long like the
#: App's own codes.
CODE_TOKEN_UNUSABLE = "github_token_unusable"
#: No limited credential here: the only GitHub login is the ``gh`` CLI's.
CODE_LIMITED_TOKEN_REQUIRED = "github_limited_token_required"
#: A token is stored, but it is not a fine-grained one. Its own code because the
#: repair is a different command: ``lop secret set`` refuses an existing name.
CODE_TOKEN_NOT_LIMITED = "github_token_not_limited"
#: GitHub could not confirm the token's kind just now. Refused like the others
#: (fail closed), but the repair is a retry, so the borrower may ask again soon.
CODE_TOKEN_UNVERIFIED = "github_token_unverified"
#: The refusals a person repairs on the owner with a limited token. A borrower
#: keeps the last of these durably, so a lend that ended says why it did.
NOT_LENDABLE_CODES: tuple[str, ...] = (
    CODE_LIMITED_TOKEN_REQUIRED,
    CODE_TOKEN_NOT_LIMITED,
    CODE_TOKEN_UNUSABLE,
)
#: The store itself could not be read, so no arm could be resolved. Its own
#: code rather than a token/App one: the refusal is about the door, not an arm.
CODE_STORE_UNREADABLE = "github_store_unreadable"

#: The refusal codes this adapter adds to the broker's closed set (registered in
#: ``types.BROKER_ERROR_TTL_MS``; sentences in ``messages.py``).
CODE_DEVICE_SCOPE = "device_scope_required"
CODE_APP_UNUSABLE = "github_app_unusable"
CODE_REPOSITORIES_UNSET = "github_repositories_unset"
CODE_REPOSITORIES_OVERFLOW = "github_repositories_overflow"
CODE_REPO_REFUSED = "github_repo_refused"
#: The App key is never shared or copied to another device: it stays on the
#: device that holds it, and GitHub access is lent through the ``github`` key.
CODE_APP_NOT_SHAREABLE = "github_app_not_shareable"

#: How long a fetch may block on one HTTP round trip. Sequential and bounded: a
#: mint sits inside one slow-op worker, and the CLI's revoke op waits for its
#: DELETE calls.
HTTP_TIMEOUT_S = 10.0

#: How often a failed revoke is retried while this process lives.
REVOKE_RETRY_S = 60.0

#: Bound for one ``gh auth token`` call: gh answers locally (keychain read or
#: keyfile read), so this is generous for a healthy install and still bounded
#: for a wedged one. The call runs in the broker's executor, never on the relay
#: loop (a hung gh must not stall the relay — the mint's own rule).
GH_CLI_TIMEOUT_S = 10.0

#: The most tokens tracked per ``(key, holder)``. Each grant is one window
#: (<= ``grant_ttl_s``), so 16 is far above any honest overlap; past it the
#: OLDEST outstanding token is revoked immediately rather than forgotten — a
#: registry that drops records would silently lose revokability.
MAX_TRACKED_PER_HOLDER = 16

#: The most tokens one synchronous ``revoke_all`` will DELETE before scheduling
#: the rest. Bounds the control op's wait: each call is bounded by
#: ``HTTP_TIMEOUT_S``, and a holder's outstanding set is one window deep in any
#: honest workflow.
REVOKE_SYNC_MAX = 4


def is_github_key(key: str) -> bool:
    """Whether ``key`` names this adapter's credential. The one spelling rule."""
    return str(key or "") == GITHUB_KEY


def _secret_key_name(key: str) -> str:
    """The upper-cased, store-normalised secret NAME of a ``secret:<name>`` key, or ``""``."""
    from local_operator.network.credentials.types import (
        is_secret_key,
        secret_name_from_key,
    )
    from local_operator.secrets.crypto import normalize_name

    text = str(key or "")
    if not is_secret_key(text):
        return ""
    try:
        return normalize_name(secret_name_from_key(text)).upper()
    except ValueError:
        return ""


def is_app_secret_key(key: str) -> bool:
    """Whether ``key`` names the GitHub App key's secret-store row."""
    return _secret_key_name(key) == APP_SECRET_NAME


def is_mcp_token_secret_key(key: str) -> bool:
    """Whether ``key`` names the desktop GitHub integration's stored MCP token."""
    return _secret_key_name(key) == MCP_TOKEN_SECRET_NAME


def is_limited_token_secret_key(key: str) -> bool:
    """Whether ``key`` names a store secret that is copied under the limited-token rule."""
    return is_token_secret_key(key) or is_mcp_token_secret_key(key)


def is_github_mcp_url(url: str) -> bool:
    """Whether an MCP server URL is on a GitHub host (the server definition is GitHub)."""
    try:
        host = (urlsplit(str(url or "")).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    if not host:
        return False
    return (
        host in GITHUB_MCP_HOSTS
        or host.endswith(".github.com")
        or host.endswith(".githubcopilot.com")
    )


# ---------------------------------------------------------------------------
# The configured allow-list
# ---------------------------------------------------------------------------


def normalise_repository(entry: Any) -> str:
    """``owner/repo`` from a config entry, or ``""`` when unusable.

    Tolerates a trailing ``.git`` (git writes ``path=owner/repo.git`` in the
    helper input, so an operator copying that spelling should not get a silent
    non-match). Case is preserved: GitHub treats owner/repo case-insensitively
    but the allow-list is compared exactly, and normalising case would make the
    receipt less copy-pasteable.
    """
    text = str(entry or "").strip()
    if text.endswith(".git"):
        text = text[: -len(".git")]
    parts = text.split("/")
    if len(parts) != 2:
        return ""
    owner, name = parts[0].strip(), parts[1].strip()
    if not owner or not name or owner in (".", "..") or name in (".", ".."):
        return ""
    return f"{owner}/{name}"


def repositories_for(root: Path | None = None) -> tuple[str, ...]:
    """The designated repositories, normalised, from this device's config.

    Read through ``network.store.read_config`` (the package's ONE reader), and
    re-read per call: the config can change while a relay runs, and the mint is
    the moment the list has to be true.
    """
    from local_operator.network import store

    raw = store.read_config(REPOSITORIES_PATH, DEFAULT_REPOSITORIES, root)
    return _normalised_designation(raw)


def _normalised_designation(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return DEFAULT_REPOSITORIES
    normalised = [normalise_repository(entry) for entry in raw]
    return tuple(entry for entry in normalised if entry)


#: "Never set" for :func:`designation_for`. A private sentinel, because every
#: real config value (including ``[]`` and ``None``) is a legitimate reading.
_UNSET: Any = object()


def designation_for(root: Path | None = None) -> tuple[tuple[str, ...], bool]:
    """``(repositories, explicit)`` — the designation AND whether it was set at all.

    WHY THE SECOND HALF EXISTS: an operator who CLEARS the list (``[]``) has said
    "lend for nothing", which every borrower must learn (refuse-all); a device that
    never set the key has said nothing, and a borrower's hand-set backstop must
    survive that silence. :func:`repositories_for` reads both as ``()``, which is
    right for the mint (both refuse) but loses the distinction the delivery needs.
    """
    from local_operator.network import store

    raw = store.read_config(REPOSITORIES_PATH, _UNSET, root)
    if raw is _UNSET:
        return DEFAULT_REPOSITORIES, False
    return _normalised_designation(raw), True


#: The OWNER's "I have lent a designation" marker (see :func:`owner_designation`).
#: Beside the network plane, not in ``config.yml``: bookkeeping nobody edits.
OWNER_DESIGNATION_MARKER = "github-designation-delivered.json"


def _owner_marker_path(root: Path | None) -> Path:
    from local_operator.network.identity import network_root

    return network_root(root) / OWNER_DESIGNATION_MARKER


@contextlib.contextmanager
def _owner_designation_transaction(root: Path | None) -> Iterator[Path]:
    """Serialize the owner list AND its clear fence with the existing config lock.

    CLI and relay are separate processes. An unlocked marker writer could read
    the old explicit list, then recreate its fence after --use-default removed
    it. Reuse the reentrant cross-process config transaction, not a second lock
    or a new authority record. Keep GitHub HTTP work outside this short section.
    """
    from local_operator.config_writer import config_write_lock
    from local_operator.paths import config_dir

    directory = Path(root) if root is not None else config_dir()
    with config_write_lock(directory):
        yield directory


def use_default_repositories(root: Path | None = None) -> None:
    """Explicitly leave the hand-picked/cleared policy; preserve all opt-outs.

    Both serving readers and marker writers hold the same lock, so no borrower
    sees a half-reset and no old reader can resurrect the marker. Delete the
    config key only AFTER arming the existing clear fence (even if this owner
    never lent the override). A failed marker removal then stays refuse-all,
    never silently opts in. Only a completed explicit call
    enables enumeration; it does not extend a token or change holder permission.
    """
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.network import store

    with _owner_designation_transaction(root) as directory:
        marker = _owner_marker_path(directory)
        if not marker.exists():
            # Unlike best-effort marking during a serve, this write MUST succeed
            # before removing the override; otherwise failed cleanup could widen.
            store._write_private_json(marker, {"delivered": True})  # noqa: SLF001
        settings_io._delete(  # noqa: SLF001 — the shared locked config deletion primitive
            ConfigManager(directory), REPOSITORIES_PATH
        )
        marker.unlink(missing_ok=True)


def mark_designation_delivered(root: Path | None = None) -> None:
    """Record (once) that this owner has served a non-empty designation.

    Never raises: a marker that cannot be written costs only the clear-reaches-
    borrowers guarantee for a later clear, never the serve that is happening now.
    """
    try:
        with _owner_designation_transaction(root):
            path = _owner_marker_path(root)
            if path.exists():
                return
            from local_operator.network import store

            store._write_private_json(path, {"delivered": True})  # noqa: SLF001 — the ONE writer
    except Exception as exc:  # noqa: BLE001 — see the docstring
        logger.warning("github designation: the delivered marker was not written: %s", exc)


def owner_designation(root: Path | None = None) -> tuple[tuple[str, ...], bool]:
    """The designation the OWNER delivers: :func:`designation_for`, plus the clear.

    WHY A MARKER AND NOT THE CONFIG KEY: the settings row is ``empty_unsets`` — the
    TUI, ``lop config set ... ""``, PATCH /v1/settings and the agent seam all clear
    it by DELETING the key, which :func:`designation_for` reads as "never set" and
    the owner then delivers nothing, so token borrowers kept the wider list after
    an operator cleared it (PR #3841 review R1-1). The row's ``empty_unsets`` is
    left alone because the page, ``config get`` and reset surfaces read "unset" from
    it. Instead: an owner that has EVER delivered a non-empty list treats a missing
    key as an explicit clear and sends ``[]`` with a digest (borrowers refuse all).
    A device that never lent a list still sends nothing, so a borrower's hand-set
    backstop survives an owner that has said nothing.
    """
    with _owner_designation_transaction(root):
        repositories, explicit = designation_for(root)
        if explicit and repositories:
            mark_designation_delivered(root)
            return repositories, True
        if not explicit:
            try:
                explicit = _owner_marker_path(root).exists()
            except OSError:
                explicit = False
        return repositories, explicit


def designation_digest(repositories: Sequence[str]) -> str:
    """A short, order-sensitive digest of a normalised allow-list.

    Order-sensitive on purpose: the borrower's idempotence check compares lists
    in order, and two digests for one list would make the "did it change" answer
    disagree with the write. 128 bits is an identity check against a stale or
    garbled delivery, not a security boundary — the list itself is not secret.
    """
    import hashlib

    body = "\n".join(str(entry) for entry in repositories)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]


def grant_narrowing(
    repositories: Sequence[str],
    *,
    explicit: bool | None = None,
    generation_ms: int | None = None,
) -> dict[str, Any]:
    """The narrowing metadata a github grant carries (design §3.4: the enforced
    bound is the helper's allow-list).

    ``{repositories, digest, generation}``. The DIGEST marks the delivery as
    AUTHORITATIVE: a borrower replaces its list with exactly this one, including
    an empty list (refuse-all), and only a delivery with a digest may do that.
    The GENERATION (the owner's wall clock at serve time, ms, as a string so the
    peer boundary's ``_bounded_narrowing`` carries it unchanged) orders deliveries
    from one owner: a borrower never lets an older one overwrite a newer one —
    the live finding was a node whose list flapped between the old and new
    designation, because sessions holding grants cached before the change kept
    re-applying the list those grants carried.

    ABSENT IS NOT EMPTY: a NEVER-SET designation (``explicit`` false) is still
    delivered as "nothing", and the borrower leaves its standing list alone — an
    older owner build sends no field at all, and wiping a working backstop from
    that ambiguous signal is the wrong direction for a fail-closed check. A
    non-empty list is always explicit. The borrower's half is
    :func:`remember_delivered_repositories`.
    """
    # De-duplicated in order, as the borrower normalises: the digest is checked
    # against the borrower's own normalisation, so both must agree on the list.
    entries = list(dict.fromkeys(str(entry) for entry in repositories if str(entry)))
    if not entries and not explicit:
        return {}
    if generation_ms is None:
        generation_ms = time.time_ns() // 1_000_000
    return {
        "repositories": entries,
        "digest": designation_digest(entries),
        "generation": str(int(generation_ms)),
    }


def mint_repository_names(repositories: Sequence[str]) -> list[str]:
    """The wire form of the allow-list: BARE repository names.

    ``POST /app/installations/{id}/access_tokens`` documents ``repositories`` as
    "list of repository names", and the official ``actions/create-github-app-token``
    action splits its ``owner/repo`` inputs down to the bare name before
    sending (``lib/main.js``: ``repositories.map(parseRepositoryInput)`` then
    ``repositoryNames``). The owner portion is fixed by the installation, so
    sending it is at best ignored and at worst a 422; the config keeps
    ``owner/repo`` because the helper's path check compares against git's own
    ``owner/repo`` spelling.
    """
    names: list[str] = []
    for entry in repositories:
        parts = str(entry).split("/", 1)
        if len(parts) == 2 and parts[1] and parts[1] not in names:
            names.append(parts[1])
    return names


# ---------------------------------------------------------------------------
# The effective designation: explicit, or enumerated minus opt-outs
# ---------------------------------------------------------------------------


def explicit_repositories(root: Path | None = None) -> tuple[str, ...] | None:
    """The hand-picked list, or ``None`` when the operator never set one.

    ``None`` is the enumerated default; a set list (even one that normalises to
    nothing) is the operator's override and is never widened by enumeration.
    """
    from local_operator.network import store

    with _owner_designation_transaction(root):
        raw = store.read_config(REPOSITORIES_PATH, _UNSET, root)
        if raw is _UNSET:
            # A plain settings clear remains refuse-all. Only --use-default
            # removes this marker together with the override under this lock.
            previous, delivered = owner_designation(root)
            return previous if delivered else None
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple)):
            return ()
        return tuple(entry for entry in (normalise_repository(item) for item in raw) if entry)


def excluded_repositories(root: Path | None = None) -> tuple[str, ...]:
    """The operator's opt-outs, normalised. Re-read per call (see ``EXCLUDED_PATH``)."""
    from local_operator.network import store

    raw = store.read_config(EXCLUDED_PATH, [], root)
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    for item in raw:
        entry = normalise_repository(item)
        if entry and entry.lower() not in {seen.lower() for seen in out}:
            out.append(entry)
    return tuple(out)


def write_excluded(root: Path | None, entries: Sequence[str]) -> None:
    """Persist the opt-out list through ``settings_io._store`` (reload, lock, write).

    The same writer ``team_bridge/privacy_pass.py`` uses for operator state that
    has a CLI rather than a ``/settings`` row: it merges into the
    ``network.credentials.github`` sub-mapping under the config write lock, so a
    concurrent write to a sibling (``repositories``) is never reverted. An empty
    list is written as ``[]``, which reads exactly like "never set".
    """
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    directory = Path(root) if root is not None else config_dir()
    settings_io._store(  # noqa: SLF001 — the shared nested writer (see docstring)
        ConfigManager(directory), EXCLUDED_PATH, [str(entry) for entry in entries]
    )


def enumeration_failure_words(error: str) -> str:
    """Fixed local words, never GitHub reply text, for any public listing failure.

    Older caches contain ``kind: upstream detail``. Only the owned discriminator
    is read; unknown values get a generic sentence. Already-rendered values are
    idempotent so cache replay, readiness, CLI JSON and borrower refusals share
    one safe boundary rather than each trusting a different error string.
    """
    earlier_login = "the saved list is for an earlier GitHub login"
    unknown_login = "the GitHub login for the saved repository list is unknown"
    words = {
        "auth": "GitHub refused that login",
        "offline": "GitHub could not be reached",
        "server": "GitHub returned an error",
        "coverage": "GitHub could not list every pushable repository",
        "unknown": "GitHub repository listing failed",
        "not fetched yet": "the repository list has not been fetched yet",
        earlier_login: earlier_login,
        unknown_login: unknown_login,
    }
    if not error:
        return ""
    if error in words.values():
        return error
    return words.get(error.partition(":")[0].strip(), words["unknown"])


def designation_overflow_text(count: int, limit: int) -> str:
    """The owner-localized detail; the borrower still names the lending device."""
    return _github_text(_github_strings.owner_overflow(count=count, limit=limit))


def listing_failure_text(error: str) -> str:
    """Translate an owned legacy discriminator, never arbitrary upstream prose.

    Cache/wire matching must not depend on the process locale. Keep the legacy
    canonical values in enumeration_failure_words; render only at the edge.
    """
    canonical = enumeration_failure_words(error)
    if not canonical:
        return ""
    keys = {
        "GitHub refused that login": _github_strings.failure_auth,
        "GitHub could not be reached": _github_strings.failure_offline,
        "GitHub returned an error": _github_strings.failure_server,
        "GitHub could not list every pushable repository": _github_strings.failure_coverage,
        "GitHub repository listing failed": _github_strings.failure_unknown,
        "the repository list has not been fetched yet": _github_strings.failure_unfetched,
        "the saved list is for an earlier GitHub login": _github_strings.failure_earlier_login,
        "the GitHub login for the saved repository list is unknown": (
            _github_strings.failure_unknown_login
        ),
    }
    return _github_text(keys[canonical]())


@dataclasses.dataclass(frozen=True)
class Designation:
    """The list a grant is narrowed to, and where it came from.

    ``repositories`` is ALWAYS an enumerated list of ``owner/repo`` — never a
    wildcard. Empty means refuse; :meth:`refusal` names why.
    """

    repositories: tuple[str, ...]
    origin: str
    excluded: tuple[str, ...] = ()
    #: How many entries the opt-outs removed from the candidate list.
    excluded_count: int = 0
    #: How many the candidate list held before the opt-outs.
    candidates: int = 0
    fetched_at: float = 0.0
    error: str = ""
    #: The candidate NAMES before the opt-outs, so ``exclude`` can tell a typo
    #: from a real repository (UX round 1, U1).
    listed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # This object crosses human/peer boundaries (including JSON), so raw API
        # detail must not survive even a direct constructor or legacy cache read.
        object.__setattr__(self, "error", enumeration_failure_words(self.error))

    def age_s(self, now: float | None = None) -> float:
        if not self.fetched_at:
            return 0.0
        return max(0.0, (now if now is not None else time.time()) - self.fetched_at)

    def reason(self, whose: str = "its") -> str:
        """Localized reason clause; account/error matching stays canonical metadata."""
        local = whose == "this device's"
        if self.origin == ORIGIN_EXPLICIT:
            return _github_text(_github_strings.reason_explicit())
        if self.origin == ORIGIN_UNAVAILABLE:
            failure = f" ({listing_failure_text(self.error)})" if self.error else ""
            key = (
                _github_strings.reason_unavailable_local
                if local
                else _github_strings.reason_unavailable_remote
            )
            return _github_text(key(failure=failure))
        if self.candidates and self.excluded_count >= self.candidates:
            key = (
                _github_strings.reason_excluded_local
                if local
                else _github_strings.reason_excluded_remote
            )
            return _github_text(key(count=self.candidates))
        return _github_text(
            (
                _github_strings.reason_no_repos_local
                if local
                else _github_strings.reason_no_repos_remote
            )()
        )

    def remedy(self) -> str:
        """The repairing command is technical; its surrounding words are keyed."""
        if self.origin == ORIGIN_EXPLICIT:
            return _github_text(
                _github_strings.remedy_explicit(
                    command="lop network credential github repos --use-default"
                )
            )
        if self.origin == ORIGIN_UNAVAILABLE:
            return _github_text(
                _github_strings.remedy_unavailable(
                    command="lop network credential github repos --refresh"
                )
            )
        if self.candidates and self.excluded_count >= self.candidates:
            return _github_text(
                _github_strings.remedy_excluded(
                    command="lop network credential github include <owner/repo>"
                )
            )
        return _github_text(_github_strings.remedy_no_repos())

    def refusal(self) -> str:
        """Owner-localized detail; no upstream listing/API text crosses this boundary."""
        return _github_text(
            _github_strings.refusal_detail(reason=self.reason(), remedy=self.remedy())
        )


def listed_ago(seconds: float | None) -> str:
    """One localized age formatter for owner receipts and peer readiness."""
    if seconds is None:
        return _github_text(_github_strings.age_unknown())
    value = max(0, int(seconds))
    if value < 60:
        return _github_text(_github_strings.age_now())
    if value < 120 * 60:
        return _github_text(_github_strings.age_minutes(count=value // 60))
    if value < 48 * 3600:
        return _github_text(_github_strings.age_hours(count=value // 3600))
    return _github_text(_github_strings.age_days(count=value // 86400))


def source_hint(source: str, root: Path | None = None) -> str:
    """Which login a cached list was fetched for, from METADATA only (no secret value).

    The serve keys the cache by the token's own hash (:func:`source_identity`),
    which needs the token in hand. Readiness never reads a token, so it matches
    on this instead (review M4 / QA F2: after a re-login as another account,
    readiness showed the previous account's list): the stored secret's record id
    and update time. ``""`` when it cannot be read — never a match.
    """
    try:
        if source in LENDABLE_SOURCES:
            from local_operator.secrets import access
            from local_operator.secrets.keys import store_path

            if not store_path(root).exists():
                return ""
            name = APP_SECRET_NAME if source == SOURCE_APP else TOKEN_SECRET_NAME
            record = access.open_store(root).describe(name)
            return f"{source}:{record.record_id}:{record.updated_at}"
    except Exception:  # noqa: BLE001 — an unreadable hint is "unknown", never a match
        return ""
    return ""


def _cache_path(root: Path | None) -> Path:
    from local_operator.network.identity import network_root

    return network_root(root) / ENUMERATION_CACHE_NAME


def read_enumeration_cache(root: Path | None = None) -> dict[str, Any]:
    """The cache record, or ``{}``. A corrupt record reads as empty (re-enumerate)."""
    try:
        data = json.loads(_cache_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_enumeration_cache(root: Path | None, record: dict[str, Any]) -> None:
    from local_operator.network import store
    from local_operator.network.identity import ensure_network_root

    ensure_network_root(root)
    store._write_private_json(_cache_path(root), record)  # noqa: SLF001 — the ONE writer


def source_identity(source: str, *, token: str = "", app: "GithubAppKey | None" = None) -> str:
    """Which account a cached list belongs to: an App installation, or a token's hash.

    A list enumerated for one login must never be served for another (a rotated
    PAT for another account), even as a "last good" fallback. The token is reduced to
    16 hex of its sha256 — enough to tell two logins apart, nothing a reader could use.
    """
    import hashlib

    if source == SOURCE_APP and app is not None:
        return f"app:{app.app_id}:{app.installation_id}"
    if token:
        return f"{source}:{hashlib.sha256(token.encode('utf-8')).hexdigest()[:16]}"
    return source


def _without_worker_owners(candidates: Sequence[str], root: Path | None) -> list[str]:
    """``candidates`` minus every owner a GitHub bot is configured for on this device.

    One repository is reached one way: through its bot, whose rules the owner checks, or
    through this lend, which has none. Unreadable bot settings leave nothing.
    """
    from local_operator.network.credentials.forge import workers

    owners = workers.github_owners(root)
    if owners is None:
        logger.warning("github: the forge workers' settings cannot be read, so nothing is lent")
        return []
    return [entry for entry in candidates if entry.partition("/")[0].lower() not in owners]


def _apply_exclusions(
    candidates: Sequence[str], excluded: Sequence[str]
) -> tuple[tuple[str, ...], int]:
    """``candidates`` minus ``excluded``, compared case-insensitively.

    GitHub treats owner/repo case-insensitively, and an opt-out is the security
    direction: ``Owner/Repo`` typed by hand must remove ``owner/repo``.
    """
    dropped = {entry.lower() for entry in excluded}
    kept: list[str] = []
    seen: set[str] = set()
    removed = 0
    for entry in candidates:
        folded = entry.lower()
        if folded in dropped:
            removed += 1
            continue
        if folded not in seen:
            seen.add(folded)
            kept.append(entry)
    return tuple(kept), removed


def designation(
    root: Path | None = None,
    *,
    source: str,
    token: str = "",
    app: "GithubAppKey | None" = None,
    minter: "GithubMinter | None" = None,
    refresh: bool = False,
    allow_fetch: bool = True,
    now: float | None = None,
) -> Designation:
    """The effective list for ``source``: explicit, or enumerated minus opt-outs.

    BLOCKING (it may walk GitHub's API): owners call it off their loop.
    ``allow_fetch=False`` is the read-only form readiness uses — the cache as it
    stands, any age, never a network call.

    Fallback order on an enumeration failure: the last good list for the SAME
    arm and account (said so through ``origin=last_good`` and ``error``), else
    nothing (``origin=unavailable``) — never "all repositories".
    """
    moment = now if now is not None else time.time()
    excluded = excluded_repositories(root)
    explicit = explicit_repositories(root)
    if explicit is not None:
        explicit = _without_worker_owners(explicit, root)
        kept, removed = _apply_exclusions(explicit, excluded)
        return Designation(
            repositories=kept,
            origin=ORIGIN_EXPLICIT,
            excluded=excluded,
            excluded_count=removed,
            candidates=len(explicit),
            listed=tuple(explicit),
        )
    identity = source_identity(source, token=token, app=app)
    cache = read_enumeration_cache(root)
    cached = [
        entry
        for entry in (normalise_repository(item) for item in cache.get("repositories") or [])
        if entry
    ]
    try:
        fetched_at = float(cache.get("fetched_at") or 0.0)
    except (TypeError, ValueError):
        fetched_at = 0.0
    # A cache is THIS account's only when both the arm and the account match.
    # The serve matches the token's own hash; readiness (no token in hand) matches
    # the metadata hint written beside it, so after a re-login as another account
    # neither path presents the previous account's list (review M4 / QA F2).
    hint = source_hint(source, root)
    if allow_fetch:
        account_matches = str(cache.get("identity") or "") == identity
    else:
        account_matches = bool(hint) and str(cache.get("hint") or "") == hint
    ours = cache.get("arm") == source and account_matches
    fresh = ours and bool(cached) and 0.0 <= moment - fetched_at < ENUMERATION_MAX_AGE_S
    error = str(cache.get("error") or "") if ours else ""
    if not ours and not allow_fetch and cache.get("arm") == source and cached:
        error = (
            "the saved list is for an earlier GitHub login"
            if hint and cache.get("hint") and hint != cache["hint"]
            else "the GitHub login for the saved repository list is unknown"
        )
    # Failure-only metadata does not replace another account's last-good list.
    # It lets read-only readiness explain a first failed listing without lending
    # any repository or re-fetching. No raw provider text is stored here.
    failure = cache.get("last_failure")
    if isinstance(failure, dict) and failure.get("arm") == source:
        failure_matches = (
            failure.get("identity") == identity
            if allow_fetch
            else bool(hint) and failure.get("hint") == hint
        )
        if failure_matches:
            error = enumeration_failure_words(str(failure.get("error") or ""))
    if allow_fetch and (refresh or not fresh):
        try:
            listed = _enumerate(source, token=token, app=app, minter=minter)
        except GithubApiError as exc:
            error = enumeration_failure_words(exc.kind)
            # Raw reply/exception detail is diagnostic only on this OWNER's log,
            # never a borrower sentence, public JSON value or cached UI detail.
            logger.warning(
                "github: enumerating pushable repositories failed (%s): %r", exc.kind, str(exc)
            )
            record = dict(cache)
            record["last_failure"] = {
                "arm": source,
                "identity": identity,
                "hint": hint,
                "error": error,
                "at": moment,
            }
            if ours:
                record.update({"error": error, "error_at": moment})
            _safe_write_cache(root, record)
        else:
            _safe_write_cache(
                root,
                {
                    "arm": source,
                    "identity": identity,
                    "hint": hint,
                    "fetched_at": moment,
                    "repositories": listed,
                    "error": "",
                    "error_at": 0,
                },
            )
            listed = _without_worker_owners(listed, root)
            kept, removed = _apply_exclusions(listed, excluded)
            return Designation(
                repositories=kept,
                origin=ORIGIN_ENUMERATED,
                excluded=excluded,
                excluded_count=removed,
                candidates=len(listed),
                fetched_at=moment,
                listed=tuple(listed),
            )
    if ours and cached:
        cached = _without_worker_owners(cached, root)
        kept, removed = _apply_exclusions(cached, excluded)
        stale = not fresh or bool(allow_fetch and refresh)
        return Designation(
            repositories=kept,
            origin=ORIGIN_LAST_GOOD if stale or error else ORIGIN_ENUMERATED,
            excluded=excluded,
            excluded_count=removed,
            candidates=len(cached),
            fetched_at=fetched_at,
            error=error,
            listed=tuple(cached),
        )
    return Designation(
        repositories=(),
        origin=ORIGIN_UNAVAILABLE,
        excluded=excluded,
        error=error or ("not fetched yet" if not allow_fetch else ""),
    )


def default_minter() -> "GithubMinter":
    """The API client a caller without a broker uses (the CLI's receipt, ``repos``).

    One factory rather than ``GithubMinter()`` at each site, so the test suite's
    network guard (``tests/unit/network/conftest.py``) can route every
    un-stubbed enumeration to an offline transport: no unit test may reach
    api.github.com.
    """
    return GithubMinter()


def _safe_write_cache(root: Path | None, record: dict[str, Any]) -> None:
    try:
        _write_enumeration_cache(root, record)
    except Exception:  # noqa: BLE001 — a cache that cannot be written costs a re-walk
        logger.warning("github: the enumeration cache could not be written", exc_info=True)


def _enumerate(
    source: str,
    *,
    token: str = "",
    app: "GithubAppKey | None" = None,
    minter: "GithubMinter | None" = None,
) -> list[str]:
    """Ask GitHub what ``source`` can push to. Raises :class:`GithubApiError`."""
    client = minter if minter is not None else default_minter()
    if source == SOURCE_APP:
        if app is None:
            raise GithubApiError("auth", "no App key to enumerate with")
        return client.installation_repositories(app)
    if source == SOURCE_TOKEN:
        if not token:
            raise GithubApiError("auth", "no token to enumerate with")
        return client.pushable_user_repositories(token)
    raise GithubApiError("auth", f"the {source or 'unknown'} source cannot be enumerated")


# ---------------------------------------------------------------------------
# The App key (owner side)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GithubAppKey:
    """The three fields the checklist stores, parsed."""

    app_id: str
    installation_id: str
    private_key: str


class GithubAppKeyError(Exception):
    """``GITHUB_APP`` is absent or unusable. ``kind``: ``absent`` | ``unusable``."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class GithubTokenError(Exception):
    """The ``GITHUB_TOKEN`` secret is absent, unusable, or not lendable.

    ``absent`` and ``unusable`` are :class:`GithubAppKeyError`'s two kinds: "this
    arm is not configured", and a NAMED refusal for one that is present but
    broken. :func:`check_limited_token` adds ``rejected`` (GitHub answered 401),
    ``not_limited`` (some other kind of token) and ``unverified`` (GitHub's answer
    did not settle it). The message never carries the token or GitHub's own text.
    """

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class GithubGhError(Exception):
    """The ``gh`` CLI login: absent (no stored login) or unusable (broken)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _secret_state(root: Path | None, name: str) -> bool | None:
    """Whether ``name`` is configured: ``True`` / ``False`` / ``None`` = UNKNOWN.

    The tri-state is what the LADDER needs and a single-arm probe did not:
    ``False`` must mean "definitely not configured" so resolution may fall
    through to the next arm, while an unreadable store is ``None`` — we cannot
    know what the operator set up there, so resolution stops and says so
    (review round 1, M1 / QA Q2) rather than answering for a different source.

    ``describe`` only — metadata, never value material. A store that was never
    created is a definite ``False``: opening one with ``create=True`` would
    make a read a writer.
    """
    try:
        from local_operator.secrets import access
        from local_operator.secrets.errors import SecretNotFound
        from local_operator.secrets.keys import store_path

        if not store_path(root).exists():
            return False
        try:
            store = access.open_store(root)
        except Exception:  # noqa: BLE001 — present but unopenable is UNKNOWN
            return None
        try:
            store.describe(name)
            return True
        except SecretNotFound:
            return False
        except Exception:  # noqa: BLE001 — anything else is UNKNOWN, never False
            return None
    except Exception:  # noqa: BLE001 — even the store_path probe failing is UNKNOWN
        return None


def app_secret_present(root: Path | None = None) -> bool:
    """Whether a ``GITHUB_APP`` secret exists, WITHOUT reading its value.

    The closed-direction bool view of :func:`_secret_state` (``None`` folds to
    ``False``): for callers that only need "is a source configured here for a
    yes/no promise", an unknown store is not a promise. Callers that RESOLVE
    the ladder must use :func:`resolve_source`, which distinguishes the two.
    """
    return _secret_state(root, APP_SECRET_NAME) is True


def read_app_key(root: Path | None = None) -> GithubAppKey:
    """The App key from the owner's secret store. Raises :class:`GithubAppKeyError`.

    The VALUE is read through ``access.retrieve_secret`` — the one announced
    path (design §6) — rather than a bare ``open_store().get``, so the read is
    attributed exactly like every other value retrieval in this tree. The key
    itself never reaches a model-visible channel; only the tokens minted FROM it
    do (and those are exact-value registered on the borrower).
    """
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound, SecretStoreError
    from local_operator.secrets.keys import store_path

    if not store_path(root).exists():
        raise GithubAppKeyError(
            "absent",
            f"no secret store exists here, so no {APP_SECRET_NAME} is configured",
        )
    try:
        raw = access.retrieve_secret(APP_SECRET_NAME, root)
    except SecretNotFound as exc:
        raise GithubAppKeyError("absent", str(exc)) from exc
    except SecretStoreError as exc:
        # Present but unreadable is NOT "absent": the ladder must refuse here
        # rather than fall through to a wider arm (review round 1, M1).
        raise GithubAppKeyError(
            "unusable", f"{APP_SECRET_NAME} exists but could not be read ({exc.__class__.__name__})"
        ) from exc
    except Exception as exc:  # noqa: BLE001 — a locked/hardened store is a store that cannot serve
        raise GithubAppKeyError(
            "unusable", f"{APP_SECRET_NAME} could not be read ({exc.__class__.__name__})"
        ) from exc
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 — malformed is its own answer
        raise GithubAppKeyError("unusable", f"{APP_SECRET_NAME} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise GithubAppKeyError("unusable", f"{APP_SECRET_NAME} is not a JSON object")
    app_id = str(payload.get("app_id") or "").strip()
    installation_id = str(payload.get("installation_id") or "").strip()
    private_key = str(payload.get("private_key") or "")
    missing = [
        name
        for name, value in (
            ("app_id", app_id),
            ("installation_id", installation_id),
            ("private_key", private_key),
        )
        if not value
    ]
    if missing:
        raise GithubAppKeyError("unusable", f"{APP_SECRET_NAME} is missing {', '.join(missing)}")
    return GithubAppKey(app_id=app_id, installation_id=installation_id, private_key=private_key)


# ---------------------------------------------------------------------------
# The source ladder: which arm serves here (owner side)
# ---------------------------------------------------------------------------


def token_secret_present(root: Path | None = None) -> bool:
    """Whether a ``GITHUB_TOKEN`` secret is configured, WITHOUT reading it.

    The closed-direction bool view of :func:`_secret_state`, like
    :func:`app_secret_present`; :func:`resolve_source` is the caller that must
    distinguish "absent" from "unreadable".
    """
    return _secret_state(root, TOKEN_SECRET_NAME) is True


def read_token_secret(root: Path | None = None, *, name: str = TOKEN_SECRET_NAME) -> str:
    """The ``GITHUB_TOKEN``-class secret's VALUE. Raises :class:`GithubTokenError`.

    ``name`` is another spelling of that name when a copy asks for one
    (:func:`is_token_secret_key`); lending always reads the canonical one.

    Read through ``access.retrieve_secret`` — the one announced path (design
    §6) — exactly like the App key: the read is attributed like every other
    value retrieval in this tree, and the value never reaches a model-visible
    channel (it is exact-value registered on the borrower when served).
    """
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound, SecretStoreError
    from local_operator.secrets.keys import store_path

    if not store_path(root).exists():
        raise GithubTokenError("absent", f"no secret store exists here, so no {name} is configured")
    try:
        raw = access.retrieve_secret(name, root)
    except SecretNotFound as exc:
        raise GithubTokenError("absent", str(exc)) from exc
    except SecretStoreError as exc:
        # A store that exists but cannot produce the value is NOT "absent":
        # aborting the ladder here is the whole point of the tri-state (M1).
        raise GithubTokenError(
            "unusable",
            f"{name} exists but could not be read ({exc.__class__.__name__})",
        ) from exc
    except Exception as exc:  # noqa: BLE001 — a locked/hardened store cannot serve
        raise GithubTokenError(
            "unusable", f"{name} could not be read ({exc.__class__.__name__})"
        ) from exc
    token = raw.decode("utf-8", "replace").strip()
    # A token is ONE short opaque line. A value that is empty, multi-line, or
    # absurdly long is not a token the forge will ever accept — refusing HERE,
    # by name, beats surfacing the shape error as a 401 at the first push.
    if not token or "\n" in token or len(token) > 512:
        raise GithubTokenError(
            "unusable",
            f"{name} does not look like a token (one short line expected)",
        )
    return token


def gh_hosts_path(home: Path | None = None) -> Path:
    """``~/.config/gh/hosts.yml`` — the DEFAULT path only, deliberately.

    ``readiness._gh_auth_fact`` states the same position for its structural
    scan: a ``GH_CONFIG_DIR``/``XDG_CONFIG_HOME`` relocation is not chased in
    v1, so the report and the lender cannot come to different conclusions about
    which login exists.
    """
    root = Path.home() if home is None else home
    return root / ".config" / "gh" / "hosts.yml"


def _read_gh_hosts(home: Path | None = None) -> dict[str, Any]:
    """gh's hosts file parsed, or a :class:`GithubGhError` naming the state.

    Bounded read (``_GH_HOSTS_READ_LIMIT``): an oversized file is refused, not
    half-parsed. ``FileNotFoundError`` is ``absent``; every other failure is
    ``unusable`` — never a guess, and never a partial answer.
    """
    path = gh_hosts_path(home)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise GithubGhError("absent", f"no gh CLI login is stored here ({path})") from exc
    except OSError as exc:
        raise GithubGhError(
            "unusable", f"the gh CLI's hosts file could not be read ({exc.__class__.__name__})"
        ) from exc
    if len(raw) > _GH_HOSTS_READ_LIMIT:
        raise GithubGhError("unusable", "the gh CLI's hosts file is unexpectedly large")
    try:
        from local_operator.yaml_io import yaml_safe_load

        parsed = yaml_safe_load(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 — malformed is its own answer
        raise GithubGhError(
            "unusable", f"the gh CLI's hosts file is not valid YAML ({exc.__class__.__name__})"
        ) from exc
    if not isinstance(parsed, dict):
        raise GithubGhError("unusable", "the gh CLI's hosts file is not a YAML mapping")
    return parsed


def gh_login_present(home: Path | None = None) -> bool:
    """Whether gh stores a ``github.com`` login here, without reading the token.

    An unreadable-but-present hosts file resolves to the arm (``True``) so the
    serve-time refusal names it; only a definite absence — no file, or no
    ``github.com`` entry — is ``False``. The direction matters: a file left
    behind by ``gh auth logout`` (entry gone) must fall through to
    ``no_local_credential``, not refuse as though a login existed. The parse
    reads the file's mapping (the file IS gh's storage); the token string is
    only extracted where a serve needs it, never here.
    """
    try:
        hosts = _read_gh_hosts(home)
    except GithubGhError as exc:
        return exc.kind == "unusable"
    return isinstance(hosts.get("github.com"), dict)


#: Absolute fallback directories for gh discovery, after this process's PATH and
#: the user-local bin: the two standard install prefixes (Homebrew on arm64 and
#: on x86_64, plus locally-built installs). The relay's launchd job hands it
#: PATH=/usr/bin:/bin:/usr/sbin:/sbin (measured on the operator's machine), where
#: a Homebrew gh is invisible to a PATH probe — this fallback is what lets the
#: arm serve there (review round 2, B2), and ``relay.render_plist`` teaches the
#: job the same directories so the two cannot disagree.
GH_FALLBACK_BIN_DIRS: tuple[str, ...] = ("/opt/homebrew/bin", "/usr/local/bin")


def _resolve_program(name: str, *, path: str | None = None) -> str | None:
    """``shutil.which`` behind ONE name, so the probe has one seam.

    The same seam shape as ``readiness._resolve_program`` (that module's tooling
    row): tests pin discovery without touching the process PATH, and production
    keeps exactly one spelling of "where is gh".
    """
    import shutil

    return shutil.which(name, path=path)


def find_gh(home: Path | None = None) -> str | None:
    """The gh executable as this device would run it — off-PATH included.

    Probes, in order: this PROCESS's PATH; the user-local bin directory; then
    the standard install prefixes (:data:`GH_FALLBACK_BIN_DIRS`). The order is
    the one ``relay._launchd_path`` teaches the relay's own job, so the job's
    environment and this fallback agree about which gh wins. The relay runs
    under launchd with a minimal PATH on macOS and gh is commonly installed
    where that PATH does not reach; the borrower never runs this (owner-side
    only), so the probe answers for the same ambient user the broker serves as.
    """
    try:
        found = _resolve_program("gh")
    except Exception:  # noqa: BLE001 — a broken probe is "not found here"
        found = None
    if found:
        return found
    root = Path.home() if home is None else home
    fallbacks = (root / ".local" / "bin", *(Path(entry) for entry in GH_FALLBACK_BIN_DIRS))
    for directory in fallbacks:
        try:
            found = _resolve_program("gh", path=str(directory))
        except Exception:  # noqa: BLE001 — see above
            continue
        if found:
            return found
    return None


def read_gh_token(home: Path | None = None) -> str:
    """The token the owner's own gh CLI holds for ``github.com`` (owner side).

    ``by asking gh itself`` — the design's literal wording (§3.2), and what a
    default macOS install needs: gh keeps the token in the OS keychain there,
    and ``hosts.yml`` carries the login WITHOUT an ``oauth_token`` (verified
    live: gh 2.100.0, ``gh auth status`` shows ``(keyring)``). So resolution is
    two-step, cheapest first:

    1. gh's own hosts file, when it holds a token (``--insecure-storage`` /
       keyring-less installs) — a bounded local read, no process at all;
    2. ``gh auth token --hostname github.com`` — gh's own resolution, the
       default for keyring-stored logins. The binary is resolved off-PATH too
       (:func:`find_gh`, the launchd lesson); stdout is captured and never
       logged, and only a single-line answer is accepted.

    Resolved fresh at EVERY serve — no cache, so a re-login or rotation
    reaches the node's next command (§3.3). The value never reaches a
    model-visible channel (exact-value registered when served).
    """
    hosts = _read_gh_hosts(home)
    entry = hosts.get("github.com")
    if isinstance(entry, dict):
        token = str(entry.get("oauth_token") or "").strip()
        if token:
            return token
    exe = find_gh(home)
    if exe is None:
        if isinstance(entry, dict):
            raise GithubGhError(
                "unusable",
                "the gh CLI's github.com login stores no token in its file and no gh "
                "executable was found to ask (probed PATH, ~/.local/bin, "
                "/opt/homebrew/bin and /usr/local/bin): install gh if it is genuinely "
                "absent, and check that directory list if it is not — nothing was lent "
                "(the network guide has the ladder)",
            )
        raise GithubGhError("absent", "the gh CLI stores no github.com login here")
    try:
        proc = subprocess.run(
            [exe, "auth", "token", "--hostname", "github.com"],
            capture_output=True,
            text=True,
            timeout=GH_CLI_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 — a timeout or spawn failure is the arm being unusable
        raise GithubGhError(
            "unusable", f"gh could not be asked for a token ({exc.__class__.__name__})"
        ) from exc
    token = proc.stdout.strip()
    if proc.returncode != 0 or not token or "\n" in token:
        # STRUCTURAL only: gh's stderr can carry account and host detail and is
        # never reproduced (the readiness probe's names-only discipline).
        raise GithubGhError(
            "unusable",
            f"gh could not produce a github.com token (exit {proc.returncode}): sign in "
            "again with the gh CLI on this device (the network guide has the ladder)",
        )
    return token


# ---------------------------------------------------------------------------
# The limited-token check (owner side)
# ---------------------------------------------------------------------------

#: ``expires`` as it travels on a grant and rests in the check record: one of
#: these two words, or the moment as ``YYYY-MM-DDTHH:MM:SSZ``.
EXPIRES_NEVER = "none"
EXPIRES_UNKNOWN = "unknown"

#: What the last completed check of the stored token said: ``{hint, result,
#: expires, checked_at}``, under the network root. No secret in it; ``hint`` is the
#: store row's id and update time, so a replaced token never shows the old one's
#: date. DISPLAY ONLY: the CLI and readiness run in other processes than the
#: relay and never dial, and no lend decision reads this file.
TOKEN_CHECK_NAME = "github-token-check.json"
CHECK_LIMITED = "limited"


def normalise_expires(value: Any) -> str:
    """``value`` as one of the ``expires`` spellings, or ``""`` for anything else.

    Peers and files send this, so it is parsed rather than trusted: what a
    surface prints is always a date this function produced.
    """
    text = str(value or "").strip()
    if text in (EXPIRES_NEVER, EXPIRES_UNKNOWN):
        return text
    moment = expires_at(text)
    return _expires_text(moment) if moment else ""


def _expires_text(moment: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(moment))


def expires_at(expires: str) -> float:
    """The epoch seconds ``expires`` names, or ``0.0`` when it names no moment."""
    try:
        parsed = datetime.datetime.strptime(str(expires)[:40], "%Y-%m-%dT%H:%M:%SZ")
        return parsed.replace(tzinfo=datetime.timezone.utc).timestamp()
    except (ValueError, OverflowError):
        return 0.0


def _expires_from_header(value: str | None) -> str:
    """GitHub's expiration header in our spelling.

    GitHub writes ``2027-01-05 10:00:00 UTC`` and, for some tokens, a numeric
    offset instead of the zone name. An unreadable value is ``unknown`` rather
    than ``none``: a token with a date must not be presented as one without.
    """
    if value is None:
        return EXPIRES_NEVER
    text = value.strip()
    if text.endswith(" UTC"):
        text = text[:-4] + " +0000"
    try:
        return _expires_text(datetime.datetime.strptime(text, "%Y-%m-%d %H:%M:%S %z").timestamp())
    except (ValueError, OverflowError):
        return EXPIRES_UNKNOWN


def check_limited_token(token: str, *, minter: "GithubMinter | None" = None) -> str:
    """Confirm with GitHub that ``token`` is fine-grained; return its ``expires``.

    BOTH must hold: the documented prefix, and an authenticated answer with no
    scopes header. The prefix alone is a spelling anyone can type; the header
    alone would mean sending a full token over the wire to learn what its prefix
    already says. Raises :class:`GithubTokenError` for everything else, including
    every answer that does not settle the question (fail closed). Blocking.
    """
    if not token.startswith(LIMITED_TOKEN_PREFIX):
        raise GithubTokenError("not_limited", _token_reason("not_limited"))
    client = minter if minter is not None else default_minter()
    try:
        reply = client.authenticated_user(token)
    except GithubApiError as exc:
        logger.warning("github: the token check did not complete (%s)", exc.kind)
        raise GithubTokenError("unverified", _token_reason("unverified")) from exc
    if reply.status == 401:
        raise GithubTokenError("rejected", _token_reason("rejected"))
    login = reply.body.get("login")
    if reply.status != 200 or not isinstance(login, str) or not login:
        logger.warning("github: the token check got an unexpected answer (%s)", reply.status)
        raise GithubTokenError("unverified", _token_reason("unverified"))
    if SCOPES_HEADER in reply.headers:
        raise GithubTokenError("not_limited", _token_reason("not_limited"))
    return _expires_from_header(reply.headers.get(EXPIRY_HEADER))


#: How long a successful limited-token answer is remembered for one token value.
CHECK_MEMORY_S = 300.0
#: How long a failed answer is reused for the same token value (a burst of retries
#: shares one request); long enough to stop a retry storm, short enough to retry.
CHECK_RETRY_S = 5.0
#: ``sha256(root + NUL + token)`` -> ``(failure_kind, expires, checked_at_monotonic)``.
#: Only a digest is stored, never the token or a value derived from it that can be
#: reversed; the map is process-local and cleared with the process.
_REMEMBERED_CHECKS: dict[str, tuple[str, str, float]] = {}
_REMEMBERED_CHECKS_LOCK = threading.Lock()


def _remembered_check_key(root: Path | None, token: str) -> str:
    return hashlib.sha256(f"{root or ''}\0{token}".encode("utf-8", "replace")).hexdigest()


def check_limited_token_remembered(
    token: str,
    *,
    root: Path | None = None,
    minter: "GithubMinter | None" = None,
    check: Callable[..., str] | None = None,
) -> str:
    """:func:`check_limited_token` remembered per token VALUE and config root.

    The same token value is not sent to GitHub again within :data:`CHECK_MEMORY_S`
    after a confirmation, nor within :data:`CHECK_RETRY_S` after a refusal. Both
    clocks guard the entry like the relay's source (a sleep can exclude a
    monotonic clock), and a remembered confirmation never outlives the token's
    own expiry. Failing closed: an unexpected error is remembered and raised as
    ``unverified``.
    """
    key = _remembered_check_key(root, token)
    now = time.monotonic()
    with _REMEMBERED_CHECKS_LOCK:
        row = _REMEMBERED_CHECKS.get(key)
    if row is not None:
        kind, expires, at = row
        ttl = CHECK_RETRY_S if kind else CHECK_MEMORY_S
        if 0 <= now - at < ttl:
            if kind:
                raise token_error(kind)
            ends = expires_at(expires)
            if not ends or time.time() < ends:
                return expires
        with _REMEMBERED_CHECKS_LOCK:
            if _REMEMBERED_CHECKS.get(key) == row:
                _REMEMBERED_CHECKS.pop(key, None)
    try:
        if check is not None:
            expires = check(token, minter=minter)
        else:
            from local_operator.network.credentials import github_source

            expires = github_source.confirm_shared(token, root=root, minter=minter)
    except GithubTokenError as exc:
        with _REMEMBERED_CHECKS_LOCK:
            _REMEMBERED_CHECKS[key] = (exc.kind, "", time.monotonic())
        raise
    except Exception as exc:  # noqa: BLE001 — no answer is a refusal, never a pass
        with _REMEMBERED_CHECKS_LOCK:
            _REMEMBERED_CHECKS[key] = ("unverified", "", time.monotonic())
        raise token_error("unverified") from exc
    with _REMEMBERED_CHECKS_LOCK:
        _REMEMBERED_CHECKS[key] = ("", expires, time.monotonic())
    return expires


def _remembered_refusal(root: Path | None, token: bytes) -> str:
    """The remembered refusal kind for this value, or ``""`` (no call, sync tick safe)."""
    try:
        text = token.decode("utf-8", "replace").strip()
    except Exception:  # noqa: BLE001 — undecodable is not a token we confirmed
        return "not_limited"
    key = _remembered_check_key(root, text)
    with _REMEMBERED_CHECKS_LOCK:
        row = _REMEMBERED_CHECKS.get(key)
    if row is None:
        return ""
    kind, _expires, at = row
    ttl = CHECK_RETRY_S if kind else CHECK_MEMORY_S
    if not 0 <= time.monotonic() - at < ttl:
        return ""
    return kind if kind in ("not_limited", "rejected") else ""


def check_stored_token(
    root: Path | None,
    token: str,
    *,
    hint: str,
    minter: "GithubMinter | None" = None,
    check: Callable[..., str] | None = None,
) -> str:
    """:func:`check_limited_token` for the stored token, recording what it said.

    ``check`` replaces that call: the relay passes ``GithubSource.confirm``, which is
    the same check with a time limit and shared between concurrent callers.

    ``hint`` must be read BEFORE the token: if the secret is replaced in between,
    the record then names the old row and matches nothing, instead of describing
    the new token with the old one's date. An ``unverified`` check records
    nothing, because it learned nothing.
    """
    try:
        expires = (check or check_limited_token)(token, minter=minter)
    except GithubTokenError as exc:
        if exc.kind != "unverified":
            # A token GitHub stopped accepting usually expired: keep the date the
            # earlier check of this same token read, so the surfaces can say when.
            known = str(token_check(root).get("expires") or "") if exc.kind == "rejected" else ""
            _write_token_check(root, hint=hint, result=exc.kind, expires=known)
        raise
    _write_token_check(root, hint=hint, result=CHECK_LIMITED, expires=expires)
    return expires


def lendable_token(
    root: Path | None = None,
    *,
    minter: "GithubMinter | None" = None,
    check: Callable[..., str] | None = None,
) -> tuple[str, str]:
    """``(token, expires)`` for the stored token once GitHub confirms it. Blocking."""
    hint = source_hint(SOURCE_TOKEN, root)
    token = read_token_secret(root)
    return token, check_stored_token(root, token, hint=hint, minter=minter, check=check)


def token_error(kind: str) -> GithubTokenError:
    """The refusal :func:`check_limited_token` raises for ``kind``."""
    return GithubTokenError(kind, _token_reason(kind))


def token_refusal_code(kind: str) -> str:
    """The broker code for a :class:`GithubTokenError` ``kind``."""
    return {
        "not_limited": CODE_TOKEN_NOT_LIMITED,
        "unverified": CODE_TOKEN_UNVERIFIED,
    }.get(kind, CODE_TOKEN_UNUSABLE)


# THE COPY ROUTE. ``secret:GITHUB_TOKEN`` can also be COPIED to a device, which is how
# a mirrored MCP server that declares ``ref:GITHUB_TOKEN`` gets its value: the lend
# reaches shell commands only, never an MCP server's environment. So the copy stays,
# under the same rule as the lend, instead of being refused outright.


def is_token_secret_key(key: str) -> bool:
    """Whether ``key`` is the ``secret:`` row of the GitHub token, however it is spelled.

    Through the store's own ``normalize_name`` (NFKC, stripped), because that is what
    decides which record a spelling reads. Case is folded on top: the store keeps
    ``github_token`` apart, but a GitHub token saved there is the same thing to copy.
    """
    from local_operator.network.credentials.types import (
        is_secret_key,
        secret_name_from_key,
    )
    from local_operator.secrets.crypto import normalize_name

    text = str(key or "")
    return is_secret_key(text) and (
        normalize_name(secret_name_from_key(text)).upper() == TOKEN_SECRET_NAME
    )


#: GitHub documents ``gho_`` then ``[A-Za-z0-9_]``, 40 characters in all today and up to
#: 255 later. Not anchored on either side: at this length a chance match does not happen,
#: so no text around a token can hide it.
_OAUTH_TOKEN = re.compile(rb"gho_[A-Za-z0-9_]{36}")
#: A base64 run long enough to hold one (40 bytes are 54 characters).
_BASE64_RUN = re.compile(rb"[A-Za-z0-9+/_-]{54,}")
_LINE_WRAP = re.compile(rb"[ \t]*\r?\n[ \t]*")
_JSON_ESCAPE = re.compile(rb'\\(?:u([0-9A-Fa-f]{4})|(["\\/bfnrt]))')
_JSON_SHORT = dict(zip(b'"\\/bfnrt', b'"\\/\b\f\n\r\t'))
#: Bounds of one scan. A value that is not fully decoded within them is not copied. A
#: Kubernetes Secret holding a kubeconfig is four base64 layers around PEM keys, and a
#: chance escape in decoded bytes costs a round too, so the rounds leave ample room.
SCAN_MAX_BYTES = 16 * 1024 * 1024
SCAN_ROUNDS = 32


def oauth_token_scan(value: bytes) -> str:
    """``"found"`` when a GitHub OAuth token (``gho_``) is inside a stored value, else ``""``.

    That is the kind a ``gh`` login holds. Nothing here ever stores one, but a person can
    paste one under any name and a mirrored MCP server can then declare ``ref:<that
    name>``, so the copy route looks at the value and not only at the row's name.

    Undone, in any order and nesting: percent-encoding, JSON string escapes, and base64
    or base64url, line-wrapped or not. That is what URLs, headers and config files use;
    a value disguised on purpose is out of scope. ``"unfinished"`` when a bound stops the
    scan: what was not read is not vouched for, so callers refuse that as well.
    """
    for _ in range(SCAN_ROUNDS):
        if len(value) > SCAN_MAX_BYTES:
            break
        if _OAUTH_TOKEN.search(value):
            return "found"
        plainer = _JSON_ESCAPE.sub(_json_character, unquote_to_bytes(value))
        # Base64 only once the text around it is plain, so the two do not multiply.
        value = plainer if plainer != value else _decoded_base64(value)
        if not value:
            return ""
    return "unfinished"


def _json_character(escape: "re.Match[bytes]") -> bytes:
    if escape[1]:
        return chr(int(escape[1], 16)).encode("utf-8", "surrogatepass")
    return bytes([_JSON_SHORT[escape[2][0]]])


def _decoded_base64(text: bytes) -> bytes:
    """What the base64 runs in ``text`` decode to, or ``b""`` when it has none.

    Every run from each of its four alignments, because the characters before it (a URL
    path, the end of the previous line) can belong to the same alphabet.
    """
    out: list[bytes] = []
    for run in _BASE64_RUN.findall(_LINE_WRAP.sub(b"", text)):
        run = run.translate(bytes.maketrans(b"-_", b"+/"))
        for start in range(4):
            part = run[start:]
            if len(part) % 4 == 1:  # one character left over holds no byte
                part = part[:-1]
            out.append(binascii.a2b_base64(part + b"=" * (-len(part) % 4)))
    return b"\n".join(out)


def _is_canonical_token_key(key: str) -> bool:
    from local_operator.network.credentials.types import secret_name_from_key
    from local_operator.secrets.crypto import normalize_name

    return normalize_name(secret_name_from_key(key)) == TOKEN_SECRET_NAME


def copy_ruled_out(key: str, token: bytes, root: Path | None = None) -> str:
    """``not_limited`` / ``rejected`` when that is known WITHOUT a call, else ``""``.

    For the sync tick, which runs often and under a file lock, so it may not ask
    GitHub. ``""`` is not permission: :func:`check_token_copy` runs before a value
    leaves. The last check's record describes the canonical row only.
    """
    if not token.strip().startswith(LIMITED_TOKEN_PREFIX.encode()):
        return "not_limited"
    remembered = _remembered_refusal(root, token)
    if remembered:
        return remembered
    known = token_check(root).get("result", "") if _is_canonical_token_key(key) else ""
    return known if known in ("not_limited", "rejected") else ""


def check_token_copy(
    key: str,
    root: Path | None = None,
    *,
    minter: "GithubMinter | None" = None,
    check: Callable[..., str] | None = None,
) -> bytes:
    """The token under ``key`` once GitHub confirms it is limited. Blocking.

    Raises :class:`GithubTokenError` otherwise. The caller compares the value it is
    about to send with the one returned: the secret can be replaced in between.
    """
    from local_operator.network.credentials.types import secret_name_from_key

    if _is_canonical_token_key(key):
        return lendable_token(root, minter=minter, check=check)[0].encode()
    name = secret_name_from_key(key)
    token = read_token_secret(root, name=name)
    if is_mcp_token_secret_key(key):
        check_limited_token_remembered(token, root=root, minter=minter, check=check)
    else:
        (check or check_limited_token)(token, minter=minter)
    return token.encode()


def check_mcp_token_secret(
    root: Path | None = None,
    *,
    name: str = MCP_TOKEN_SECRET_NAME,
    minter: "GithubMinter | None" = None,
    check: Callable[..., str] | None = None,
) -> str:
    """Confirm the stored ``GITHUB_MCP_TOKEN`` row is a limited token (remembered)."""
    token = read_token_secret(root, name=name)
    return check_limited_token_remembered(token, root=root, minter=minter, check=check)


def mcp_login_token(url: str, root: Path | None = None) -> str:
    """The stored access token for an MCP server URL, or ``""`` (never raises)."""
    try:
        from local_operator.mcp.auth import McpTokenStorage
        from local_operator.network import readiness as readiness_mod

        base = root
        if base is None:
            from local_operator.paths import config_dir

            base = config_dir()
        store = readiness_mod._open_store(base)  # noqa: SLF001 — the one read-only store guard
        if store is None:
            return ""
        try:
            return McpTokenStorage(url, store=store).stored_access_token()
        finally:
            try:
                store.close()
            except Exception:  # noqa: BLE001 — a close failure changes nothing
                pass
    except Exception:  # noqa: BLE001 — an unreadable login is not a lendable token
        return ""


def mcp_login_refusal_message(kind: str, url: str) -> str:
    """The refusal sentence for a GitHub-hosted MCP server login of ``kind``."""
    host = ""
    try:
        host = urlsplit(str(url or "")).hostname or ""
    except ValueError:
        host = ""
    host = host or "a GitHub host"
    reason_kind = kind if kind in ("not_limited", "rejected", "unverified") else "unverified"
    return _token_reason(reason_kind, f"the GitHub MCP server login for {host}")


def check_github_mcp_login(
    url: str,
    root: Path | None = None,
    *,
    minter: "GithubMinter | None" = None,
    check: Callable[..., str] | None = None,
) -> str:
    """Confirm the MCP login behind a GitHub-hosted server is a limited token.

    Raises :class:`GithubTokenError` when the token is not a limited one, its
    kind cannot be confirmed, or it cannot be read at all (fail closed).
    """
    token = mcp_login_token(url, root)
    if not token:
        raise GithubTokenError("unverified", mcp_login_refusal_message("unverified", url))
    try:
        return check_limited_token_remembered(token, root=root, minter=minter, check=check)
    except GithubTokenError as exc:
        raise GithubTokenError(exc.kind, mcp_login_refusal_message(exc.kind, url)) from exc


def app_key_refusal() -> tuple[str, str]:
    """``(code, why)`` the GitHub App key is never shared or copied to another device."""
    return CODE_APP_NOT_SHAREABLE, _github_text(_github_strings.app_key_stays())


def _token_check_path(root: Path | None) -> Path:
    from local_operator.network.identity import network_root

    return network_root(root) / TOKEN_CHECK_NAME


def _write_token_check(root: Path | None, *, hint: str, result: str, expires: str) -> None:
    from local_operator.network import store
    from local_operator.network.identity import ensure_network_root

    row = {"hint": hint, "result": result, "expires": expires, "checked_at": time.time()}
    try:
        ensure_network_root(root)
        store._write_private_json(_token_check_path(root), row)  # noqa: SLF001 — the ONE writer
    except Exception:  # noqa: BLE001 — a lost display record must not change a lend
        logger.warning("github: the token check could not be recorded", exc_info=True)


def token_check(root: Path | None = None) -> dict[str, str]:
    """``{result, expires}`` of the last check of the token stored NOW, or ``{}``."""
    try:
        row = json.loads(_token_check_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    hint = source_hint(SOURCE_TOKEN, root)
    if not isinstance(row, dict) or not hint or row.get("hint") != hint:
        return {}
    return {
        "result": str(row.get("result") or ""),
        "expires": normalise_expires(row.get("expires")),
    }


# ---------------------------------------------------------------------------
# What the surfaces say about a lend (one spelling for CLI, tool and readiness)
# ---------------------------------------------------------------------------


def limited_token_url() -> str:
    """The prefilled fine-grained token form (see :data:`LIMITED_TOKEN_FORM_URL`)."""
    from urllib.parse import urlencode

    return f"{LIMITED_TOKEN_FORM_URL}?" + urlencode(
        {
            "name": "Local Operator",
            "description": "Lent to your other Local Operator devices",
            "expires_in": LIMITED_TOKEN_EXPIRES_DAYS,
            # What a push and a pull request need: the App mint asks for the same.
            **GITHUB_PERMISSIONS,
        }
    )


#: ``set`` stores a new name and refuses an existing one; ``update`` the reverse.
SAVE_TOKEN_COMMAND = f"lop secret set {TOKEN_SECRET_NAME}"
REPLACE_TOKEN_COMMAND = f"lop secret update {TOKEN_SECRET_NAME}"


def _token_reason(kind: str, name: str = TOKEN_SECRET_NAME) -> str:
    key = {
        "not_limited": _github_strings.reason_token_not_limited,
        "rejected": _github_strings.reason_token_rejected,
        "unverified": _github_strings.reason_token_unverified,
    }[kind]
    return _github_text(key(name=name))


def not_lent_reason(source: str, root: Path | None = None) -> str:
    """Why this device's own GitHub credential is known not to be lendable, or ``""``.

    From metadata and the last check only, so ``""`` is not a promise to lend.
    """
    if source == SOURCE_GH:
        return _github_text(_github_strings.reason_only_gh())
    result = token_check(root).get("result", "") if source == SOURCE_TOKEN else ""
    return _token_reason(result) if result in ("not_limited", "rejected") else ""


def limited_token_step(source: str, *, name: str = TOKEN_SECRET_NAME) -> str:
    """The one step that makes this device able to lend, for what it has now."""
    if source == SOURCE_TOKEN:
        command = (
            REPLACE_TOKEN_COMMAND if name == TOKEN_SECRET_NAME else f"lop secret update {name}"
        )
        return _github_text(_github_strings.step_replace(url=limited_token_url(), command=command))
    return _github_text(
        _github_strings.step_create(url=limited_token_url(), command=SAVE_TOKEN_COMMAND)
    )


def oauth_copy_refusal(name: str, scan: str) -> tuple[str, str]:
    """``(code, why)`` the secret ``name`` is not copied, for :func:`oauth_token_scan`; no step.

    An unfinished scan says nothing about what the secret is, so it is refused as a value
    that cannot be copied and not as a token of the wrong kind.
    """
    if scan == "found":
        return CODE_TOKEN_NOT_LIMITED, _token_reason("not_limited", name)
    return "no_value", (
        f"'{name}' could not be fully checked for a GitHub login token, because it is too "
        "large or too deeply encoded; nothing was copied"
    )


def limited_token_required_message() -> str:
    """The device-side refusal when a ``gh`` login is all there is."""
    return f"{not_lent_reason(SOURCE_GH)} {limited_token_step(SOURCE_GH)}"


def source_label(source: str, root: Path | None = None) -> str:
    """What a listing calls the credential this device lends (never a secret).

    The row's machine ``kind`` stays :data:`GITHUB_KIND` for every source: it is
    the placement's wire type, the offer table's key and the relay's grant filter.
    """
    if source == SOURCE_GH:
        return _github_text(_github_strings.label_gh())
    if source == SOURCE_TOKEN:
        result = token_check(root).get("result", "")
        if result == CHECK_LIMITED:
            return lent_label(source)
        if result:
            return _github_text(_github_strings.label_token_not_lent())
        return _github_text(_github_strings.label_token_unchecked())
    return lent_label(source) or GITHUB_KIND


def expiry_words(expires: str, *, now: float | None = None) -> tuple[str, bool]:
    """``(sentence, needs_attention)`` for a lent token's ``expires``; ``("", False)`` for none.

    Attention starts :data:`EXPIRY_WARN_S` before the date. The day count is
    rounded UP so the last day reads "1 day", never "0 days", while it still works.
    """
    if expires == EXPIRES_NEVER:
        return _github_text(_github_strings.expiry_none()), False
    if expires == EXPIRES_UNKNOWN:
        return _github_text(_github_strings.expiry_unknown()), False
    moment = expires_at(expires)
    if not moment:
        return "", False
    date = expires[:10]
    left = moment - (now if now is not None else time.time())
    if left <= 0:
        return _github_text(_github_strings.expiry_past(date=date)), True
    if left <= EXPIRY_WARN_S:
        days = int(-(-left // 86400))
        return _github_text(_github_strings.expiry_soon(date=date, count=days)), True
    return _github_text(_github_strings.expiry_on(date=date)), False


def lend_lines(source: str, root: Path | None = None) -> list[str]:
    """The lines under this device's own GitHub row: why it is not lent, or its expiry."""
    if source not in (SOURCE_TOKEN, SOURCE_GH):
        return []
    reason = not_lent_reason(source, root)
    words, attention = "", False
    if source == SOURCE_TOKEN:
        words, attention = expiry_words(token_check(root).get("expires", ""))
    lines = [text for text in (reason, words) if text]
    if reason or attention:
        lines.append(limited_token_step(source))
    return lines


def lent_label(source: str) -> str:
    """What a borrower calls the credential it was lent, or ``""`` when the owner did not say."""
    if source == SOURCE_APP:
        return _github_text(_github_strings.label_app())
    return _github_text(_github_strings.label_token()) if source == SOURCE_TOKEN else ""


def lent_expiry_lines(source: str, expires: str, *, owner: str) -> list[str]:
    """A lent token's expiry as its borrower reads it, with the owner's step when due.

    Nothing for the App: its tokens last an hour and are minted again on use, so a
    date there would ask for a repair nobody needs to make.
    """
    words, attention = expiry_words(expires) if source == SOURCE_TOKEN else ("", False)
    lines = [words] if words else []
    if attention:
        lines.append(replace_on_step(owner))
    return lines


def replace_on_step(owner: str) -> str:
    """The replacement step as a borrower reads it: it happens on the owner."""
    return _github_text(
        _github_strings.step_replace_on(
            owner=owner, url=limited_token_url(), command=REPLACE_TOKEN_COMMAND
        )
    )


def no_source_arms() -> str:
    """The one enumeration of the lendable sources, shared by every refusal voice.

    Kept CLAUSE-level so the device-side refusal (:func:`no_source_message`),
    the share verb's refusal and the borrower's rendered sentence
    (``messages.py``) cannot drift in WHICH sources they teach — the fact a person
    acts on. Order is remedy-first (cheapest to set up first); the network
    guide's ladder lists the same two strongest-first, and this clause points
    there.
    """
    return (
        "a limited (fine-grained) token saved as GITHUB_TOKEN, or the stronger "
        "GitHub App — the network guide has the ladder"
    )


def no_source_message() -> str:
    """The device-side sentence for "nothing is configured here".

    This sentence (not a second literal) is what the broker refusal and the
    share verb emit; its sources clause is :func:`no_source_arms`, shared with the
    borrower's sentence in ``messages.py`` so the enumeration cannot drift.
    """
    return (
        f"no GitHub credential is configured here yet: {no_source_arms()}. Push and "
        "PR-write stay unavailable until one of them exists; public clones and "
        "non-GitHub work are unaffected"
    )


def resolve_source(root: Path | None = None, *, home: Path | None = None) -> str:
    """Which GitHub credential this device has right now, strongest first.

    Answers ``SOURCE_APP`` / ``SOURCE_TOKEN`` / ``SOURCE_GH`` / ``""`` (nothing),
    or ``SOURCE_UNREADABLE`` when the encrypted store EXISTS but cannot be read:
    the ladder STOPS there rather than guessing, because the store may hold the
    App or token the operator set up (review round 1, M1 / QA Q2).
    Callers that only need "may this device serve at all" use
    :func:`source_present`, which folds the unknown to not-a-promise.

    PRESENCE, not usability: a configured but broken App or token RESOLVES so the
    serve-time refusal can name it. THE ONE ORDER: the lender serves with this,
    and the receipts name the source with it.

    ORDER, first match wins:

    1. ``SOURCE_APP`` — the ``APP_SECRET_NAME`` entry in the encrypted store;
    2. ``SOURCE_TOKEN`` — the ``TOKEN_SECRET_NAME`` entry in that store, lent only
       once :func:`check_limited_token` confirms it;
    3. ``SOURCE_GH`` — only a ``gh`` CLI login (:func:`gh_login_present`). It is
       NEVER lent; it is named so the refusal can say what to set up instead;
    4. ``""`` — nothing.

    An unreadable store at step 1 or 2 answers ``SOURCE_UNREADABLE`` and stops.
    """
    app_state = _secret_state(root, APP_SECRET_NAME)
    if app_state is None:
        return SOURCE_UNREADABLE
    if app_state:
        return SOURCE_APP
    token_state = _secret_state(root, TOKEN_SECRET_NAME)
    if token_state is None:
        return SOURCE_UNREADABLE
    if token_state:
        return SOURCE_TOKEN
    if gh_login_present(home):
        return SOURCE_GH
    return ""


def source_present(root: Path | None = None) -> bool:
    """Whether this device has a credential of a kind it may lend.

    The closed direction for yes/no surfaces (the offer candidate gate, the
    ledger row): an unreadable store is not a promise, and neither is an empty
    ladder or a ``gh`` login.
    """
    return resolve_source(root) in LENDABLE_SOURCES


# ---------------------------------------------------------------------------
# The wire calls (mint + revoke)
# ---------------------------------------------------------------------------


class GithubApiError(Exception):
    """One failed API call. ``kind``: ``auth`` | ``coverage`` | ``offline`` | ``server``.

    The kinds are the owner's mapping table to refusal codes; the HTTP status is
    kept for the diagnostic (the borrower never sees it — messages are rendered
    from codes, and a status is not a sentence).
    """

    def __init__(self, kind: str, message: str, *, status: int = 0) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status


@dataclasses.dataclass(frozen=True)
class MintedToken:
    """One fresh installation token. The token is material; nothing logs it."""

    token: str
    expires_at_ms: int


@dataclasses.dataclass(frozen=True)
class _Reply:
    status: int
    body: dict[str, Any]
    #: A JSON ARRAY reply (``GET /user/repos``); ``body`` stays the object form.
    items: list[Any] = dataclasses.field(default_factory=list)
    #: Response headers, names lowercased: the token check reads two of them.
    headers: dict[str, str] = dataclasses.field(default_factory=dict)


class _HttpxTransport:
    """The production transport: one ``httpx`` client per call.

    ``httpx`` is imported HERE (see the module docstring's stdlib-at-import
    rule). ``follow_redirects=False``: api.github.com does not redirect the two
    endpoints this module calls, and following one would re-send the
    Authorization header to wherever it pointed.
    """

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json_body: dict[str, Any] | None = None,
    ) -> _Reply:
        import httpx

        with httpx.Client(timeout=HTTP_TIMEOUT_S, follow_redirects=False) as client:
            response = client.request(method, url, headers=headers, json=json_body)
        body: dict[str, Any] = {}
        items: list[Any] = []
        try:
            decoded = response.json()
            if isinstance(decoded, dict):
                body = decoded
            elif isinstance(decoded, list):
                items = decoded
        except Exception:  # noqa: BLE001 — a non-JSON body is empty; the status is the answer
            body = {}
        return _Reply(
            status=response.status_code,
            body=body,
            items=items,
            headers={name.lower(): value for name, value in response.headers.items()},
        )


def _full_names(rows: Iterable[dict[str, Any]]) -> list[str]:
    """``full_name`` of each listed repo, normalised and de-duplicated, in order."""
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        entry = normalise_repository(row.get("full_name"))
        if entry and entry.lower() not in seen:
            seen.add(entry.lower())
            names.append(entry)
    return names


def _app_jwt(app: GithubAppKey, now: float | None = None) -> str:
    """The App JWT: ``iss`` = app id, ``iat`` 60 s back (clock skew), 10-min cap.

    GitHub's documented bounds: ``iat`` no more than 60 s in the past, ``exp`` no
    more than 10 minutes ahead. ``jwt`` (pyjwt[crypto]) is a direct dependency
    and is imported here, not at module scope.
    """
    import jwt

    moment = int(now if now is not None else time.time())
    return jwt.encode(
        {"iat": moment - 60, "exp": moment + 600, "iss": app.app_id},
        app.private_key,
        algorithm="RS256",
    )


def _expires_at_ms(expires_at: Any, now: float) -> int:
    """GitHub's ISO-8601 ``expires_at`` as epoch ms, or ``now + 1 h`` when unreadable.

    One hour is the documented lifetime of an installation token; a reply whose
    timestamp this build cannot parse still gets a correct-enough window rather
    than an epoch-zero expiry that would look already-dead.
    """
    try:
        parsed = datetime.datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        return int(parsed.timestamp() * 1000)
    except Exception:  # noqa: BLE001 — see above
        return int(now * 1000) + 3600_000


class GithubMinter:
    """The GitHub API calls this adapter makes, over one base URL and transport."""

    def __init__(self, *, base_url: str = GITHUB_API_BASE, transport: Any = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport if transport is not None else _HttpxTransport()

    def mint(self, app: GithubAppKey, repositories: Sequence[str]) -> MintedToken:
        """Mint a token narrowed to ``repositories`` (bare names on the wire).

        THE MINT IS THE ALLOW-LIST CHECK (§D4): ``repositories`` names the
        covered set, ``permissions`` narrows the authority, and GitHub refuses
        (422) a repository the installation does not cover — "no silent
        widening, no separate convention". Callers let :class:`GithubApiError`
        carry the kind; nothing here retries (a retry loop lives in the caller
        only where the caller owns a schedule).
        """
        now = time.time()
        names = mint_repository_names(repositories)
        if not names:
            # THE BELT UNDER THE OWNER'S CHECK: minting without ``repositories``
            # would hand the token access to EVERYTHING the installation covers
            # (docs: absent means the installation's full set), so an empty
            # allow-list is refused here rather than widened silently.
            raise GithubApiError("coverage", "no repositories are designated")
        url = f"{self.base_url}/app/installations/{app.installation_id}/access_tokens"
        headers = {
            "Authorization": f"Bearer {_app_jwt(app, now)}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
        }
        try:
            reply = self._transport.request(
                "POST",
                url,
                headers=headers,
                json_body={"repositories": names, "permissions": dict(GITHUB_PERMISSIONS)},
            )
        except Exception as exc:  # noqa: BLE001 — any transport failure is "offline"
            raise GithubApiError("offline", f"{exc.__class__.__name__}") from exc
        if reply.status == 201:
            token = str(reply.body.get("token") or "")
            if not token:
                raise GithubApiError("server", "the mint reply carried no token", status=201)
            return MintedToken(
                token=token, expires_at_ms=_expires_at_ms(reply.body.get("expires_at"), now)
            )
        message = str(reply.body.get("message") or f"HTTP {reply.status}")
        if reply.status in (401, 403, 404):
            # The App's own authentication was refused, or the installation id
            # does not exist. The remedy is on the owner's setup, not a retry.
            raise GithubApiError("auth", message, status=reply.status)
        if reply.status == 422:
            # Under-covered repositories (or a malformed request). The remedy is
            # the installation/allow-list, and the sentence names the repos.
            raise GithubApiError("coverage", message, status=reply.status)
        raise GithubApiError("server", message, status=reply.status)

    def _get_pages(self, path: str, token: str, *, key: str = "") -> list[dict[str, Any]]:
        """Every page of one listing, ``per_page=100``, until a short page.

        Page-number pagination rather than ``Link`` headers: both endpoints
        document ``page``/``per_page``, and a short page is an unambiguous end.
        """
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
        }
        rows: list[dict[str, Any]] = []
        separator = "&" if "?" in path else "?"
        # One page PAST the bound is asked only when every page so far was full:
        # a login with exactly the bound fills the last page, and only a
        # non-empty page after it means "more than" (review N1).
        for page in range(1, ENUMERATION_MAX_PAGES + 2):
            url = f"{self.base_url}{path}{separator}per_page={ENUMERATION_PAGE_SIZE}&page={page}"
            try:
                reply = self._transport.request("GET", url, headers=headers)
            except Exception as exc:  # noqa: BLE001 — any transport failure is "offline"
                raise GithubApiError("offline", f"{exc.__class__.__name__}") from exc
            if reply.status != 200:
                message = str(reply.body.get("message") or f"HTTP {reply.status}")
                kind = "auth" if reply.status in (401, 403, 404) else "server"
                raise GithubApiError(kind, message, status=reply.status)
            batch = reply.body.get(key) if key else reply.items
            if not isinstance(batch, list):
                raise GithubApiError("server", "the listing reply had no list", status=200)
            if page > ENUMERATION_MAX_PAGES:
                if not batch:
                    return rows
                break
            rows.extend(item for item in batch if isinstance(item, dict))
            if len(batch) < ENUMERATION_PAGE_SIZE:
                return rows
        raise GithubApiError(
            "coverage",
            f"more than {ENUMERATION_PAGE_SIZE * ENUMERATION_MAX_PAGES} repositories — pick the "
            "ones to lend with the GitHub repositories setting (search it in /settings)",
        )

    def authenticated_user(self, token: str) -> _Reply:
        """``GET /user`` as ``token``: the whole reply, for :func:`check_limited_token`.

        This endpoint needs no permission from a fine-grained token and refuses an
        unauthenticated call, so a 200 naming a login proves GitHub looked at THIS
        token and its headers describe it.
        """
        try:
            return self._transport.request(
                "GET",
                f"{self.base_url}/user",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": GITHUB_API_VERSION,
                },
            )
        except Exception as exc:  # noqa: BLE001 — any transport failure is "offline"
            raise GithubApiError("offline", f"{exc.__class__.__name__}") from exc

    def pushable_user_repositories(self, token: str) -> list[str]:
        """``GET /user/repos``: every repo this login can PUSH to, as ``owner/repo``.

        All three affiliations (owned, collaborator, organisation member), then
        ``permissions.push`` — the listing also returns repos the login can only
        read, and lending for those would put repos on the list that a push
        refuses anyway.
        """
        rows = self._get_pages(
            "/user/repos?affiliation=owner,collaborator,organization_member", token
        )
        return _full_names(row for row in rows if (row.get("permissions") or {}).get("push"))

    def installation_repositories(self, app: GithubAppKey) -> list[str]:
        """``GET /installation/repositories`` for the App's installation.

        The listing needs an installation token. It is minted with
        ``metadata: read`` ONLY — the narrowest permission the endpoint accepts —
        used for this walk, and revoked before returning, so the one
        installation-wide token this design ever creates can read repository
        names and nothing else, and does not outlive the call.
        """
        now = time.time()
        url = f"{self.base_url}/app/installations/{app.installation_id}/access_tokens"
        headers = {
            "Authorization": f"Bearer {_app_jwt(app, now)}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
        }
        try:
            reply = self._transport.request(
                "POST", url, headers=headers, json_body={"permissions": {"metadata": "read"}}
            )
        except Exception as exc:  # noqa: BLE001 — any transport failure is "offline"
            raise GithubApiError("offline", f"{exc.__class__.__name__}") from exc
        token = str(reply.body.get("token") or "") if reply.status == 201 else ""
        if not token:
            message = str(reply.body.get("message") or f"HTTP {reply.status}")
            kind = "auth" if reply.status in (401, 403, 404) else "server"
            raise GithubApiError(kind, message, status=reply.status)
        try:
            rows = self._get_pages("/installation/repositories", token, key="repositories")
        finally:
            # ONE retry, then a warning (review M1): ``revoke`` swallows transport
            # errors and returns False, and a metadata-read token that silently
            # survives would live out GitHub's one-hour ceiling with no trace.
            if not self.revoke(token) and not self.revoke(token):
                logger.warning(
                    "github: the metadata-read listing token could not be revoked after "
                    "one retry; it expires at GitHub within the hour"
                )
        return _full_names(rows)

    def revoke(self, token: str) -> bool:
        """``DELETE /installation/token``. Idempotent: "already dead" is success.

        204 is the documented success. 401/403/404 are ALSO success: the only
        way this call can be refused authentication is that the token itself no
        longer authenticates — which is the goal state, because the call
        authenticates WITH the token it revokes. Anything else is a failure the
        caller records and retries while it lives.
        """
        url = f"{self.base_url}/installation/token"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
        }
        try:
            reply = self._transport.request("DELETE", url, headers=headers)
        except Exception:  # noqa: BLE001 — a failed call is retried by the lender
            return False
        return reply.status in (204, 401, 403, 404)


# ---------------------------------------------------------------------------
# The owner's mint-revoke registry
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _TrackedToken:
    """One minted-but-unrevoked token, kept ONLY to be revocable."""

    key: str
    holder: str
    grant_id: str
    token: str
    #: When the scheduled DELETE fires: the grant's HOLD end (``hold_until_ms``),
    #: not its 15-minute window, so a borrower serving the token from the offline
    #: hold is never handed a token its owner already killed (2026-11-14).
    revoke_at_ms: int
    token_exp_ms: int
    attempts: int = 0
    last_error: str = ""


class GithubLender:
    """Mints on demand and revokes at each token's hold end (design F4, 2026-11-14).

    ONE instance per broker process, owned by :class:`MeshCredentialBroker`. The
    registry is IN MEMORY and intentionally so: a token's life is one window
    (<= ``grant_ttl_s``) and the hard fallback is the token's own one-hour
    ceiling, so persistence would buy a durability claim this design does not
    make. What it buys instead is the scheduled DELETE on the broker's own loop
    (:meth:`schedule`) and the immediate one on ``credential revoke``
    (:meth:`revoke_holder`).
    """

    def __init__(
        self,
        *,
        minter: GithubMinter | None = None,
        clock: Callable[[], float] = time.time,
        retry_s: float = REVOKE_RETRY_S,
    ) -> None:
        self._minter = minter if minter is not None else default_minter()
        self._clock = clock
        self._retry_s = retry_s
        self._lock = threading.Lock()
        #: ``(key, holder) -> {grant_id: _TrackedToken}``, insertion-ordered.
        self._tracked: dict[tuple[str, str], dict[str, _TrackedToken]] = {}
        self._loop: Any = None
        self._tasks: set[Any] = set()
        #: Set by the broker so scheduled fires can report without re-importing.
        self._audit_sink: Any = None

    # -- construction -------------------------------------------------------

    def attach_loop(self, loop: Any) -> None:
        """Bind the broker's one long-lived loop; call once, before any mint."""
        self._loop = loop

    def attach_audit(self, sink: "Callable[[str, str, str, int, int], None]") -> None:
        """``sink(cause, key, holder, revoked, deferred)`` — the broker's audit hook.

        A callable rather than the broker itself on purpose: this module must
        not import ``owner.py`` (the relay's construction path imports BOTH,
        and a cycle would be resolved by an import-time failure elsewhere).
        """
        self._audit_sink = sink

    # -- mint ---------------------------------------------------------------

    def mint(self, app: GithubAppKey, repositories: Sequence[str]) -> MintedToken:
        """Pass-through to the minter; kept on the lender so tests inject ONE seam."""
        return self._minter.mint(app, repositories)

    @property
    def minter(self) -> GithubMinter:
        """The same seam, for the owner's enumeration (one base URL, one transport)."""
        return self._minter

    # -- registry -----------------------------------------------------------

    def register(
        self,
        *,
        key: str,
        holder: str,
        grant_id: str,
        token: str,
        revoke_at_ms: int,
        token_exp_ms: int,
    ) -> None:
        """Track a fresh token and schedule its revoke at ``revoke_at_ms`` (the hold end)."""
        record = _TrackedToken(
            key=key,
            holder=holder,
            grant_id=grant_id,
            token=token,
            revoke_at_ms=revoke_at_ms,
            token_exp_ms=token_exp_ms,
        )
        overflow: list[_TrackedToken] = []
        with self._lock:
            slot = self._tracked.setdefault((key, holder), {})
            slot[grant_id] = record
            while len(slot) > MAX_TRACKED_PER_HOLDER:
                _oldest_id, oldest = next(iter(slot.items()))
                del slot[_oldest_id]
                overflow.append(oldest)
        # Overflow is revoked EARLY, never forgotten: the registry's bound must
        # not be a way to lose revokability (see MAX_TRACKED_PER_HOLDER).
        for spilled in overflow:
            self._schedule(spilled, delay_s=0.0)
        self._schedule(record)

    def outstanding(self, *, key: str = GITHUB_KEY, holder: str = "") -> int:
        with self._lock:
            if holder:
                return len(self._tracked.get((key, holder), {}))
            return sum(
                len(slot) for (slot_key, _holder), slot in self._tracked.items() if slot_key == key
            )

    def revoke_holder(self, holder: str, *, key: str = GITHUB_KEY, cause: str = "revoked") -> int:
        """Revoke every outstanding token for ``(key, holder)`` NOW. Returns how many died.

        Blocking with a bounded shape (see REVOKE_SYNC_MAX): the caller is a
        control-op worker answering ``credential revoke``, and the operator is
        owed a count. Tokens past the sync budget are revoked via the loop (or
        synchronously when no loop is attached, which is the CLI-only case).
        """
        with self._lock:
            slot = self._tracked.get((key, holder), {})
            records = list(slot.values())
        revoked = 0
        deferred = 0
        for index, record in enumerate(records):
            if index < REVOKE_SYNC_MAX or self._loop is None:
                ok = self._revoke_now(record)
                if not ok and self._loop is not None:
                    # The retry contract covers the OPERATOR's immediate revoke
                    # too: a DELETE that failed must come back while the relay
                    # lives, not merely be counted as missing.
                    self._schedule(record, delay_s=self._retry_s)
            else:
                ok = False
                deferred += 1
                self._schedule(record, delay_s=0.0)
            if ok:
                revoked += 1
        self._record(cause=cause, key=key, holder=holder, revoked=revoked, deferred=deferred)
        return revoked

    def revoke_all_holders(self, *, key: str = GITHUB_KEY, cause: str = "revoked") -> int:
        """Every outstanding token for ``key``, whatever the holder. Returns the count."""
        with self._lock:
            holders = sorted({holder for (slot_key, holder) in self._tracked if slot_key == key})
        return sum(self.revoke_holder(holder, key=key, cause=cause) for holder in holders)

    # -- internals ----------------------------------------------------------

    def _revoke_now(self, record: _TrackedToken) -> bool:
        """One immediate DELETE. True when nothing is left to do for the token.

        True covers both success and "past the token's own ceiling": a token
        past its 1-hour expiry is dead by GitHub's clock, and a DELETE cannot
        authenticate with a dead token, so retrying it would be a loop with no
        reachable success. False means the caller should retry later.
        """
        ok = self._minter.revoke(record.token)
        with self._lock:
            slot = self._tracked.get((record.key, record.holder), {})
            if ok or self._clock() * 1000 >= record.token_exp_ms:
                slot.pop(record.grant_id, None)
                if not slot:
                    self._tracked.pop((record.key, record.holder), None)
                return True
            record.attempts += 1
            record.last_error = "revoke call failed"
            return False

    def _schedule(self, record: _TrackedToken, *, delay_s: float | None = None) -> None:
        """Queue one revoke on the broker's loop (thread-safe), or run it inline."""
        if delay_s is None:
            delay_s = max(0.05, record.revoke_at_ms / 1000.0 - self._clock())
        loop = self._loop
        if loop is None:
            # No loop (a unit-test lender, or a process that never bound one):
            # the token's own ceiling remains, stated rather than hidden.
            return
        loop.call_soon_threadsafe(self._fire_on_loop, record, max(0.05, delay_s))

    def _fire_on_loop(self, record: _TrackedToken, delay_s: float) -> None:
        """Runs on the loop thread: schedule the DELETE off the loop."""
        loop = self._loop
        if loop is None:  # pragma: no cover — close() raced the fire
            return
        loop.call_later(delay_s, self._start_reap, record)

    def _start_reap(self, record: _TrackedToken) -> None:
        """Create the reap task and RETAIN it: ``create_task`` holds a weak
        reference, so a task nobody keeps can be collected mid-run."""
        import asyncio

        task = asyncio.get_running_loop().create_task(self._reap(record))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _reap(self, record: _TrackedToken) -> None:
        """Off-loop DELETE; on failure retry while this process lives."""
        import asyncio

        with self._lock:
            slot = self._tracked.get((record.key, record.holder), {})
            if record.grant_id not in slot:
                return  # already revoked through another path; nothing to report
        loop = asyncio.get_running_loop()
        retry = record.attempts > 0
        ok = await loop.run_in_executor(None, self._revoke_now, record)
        if not ok:
            self._schedule(record, delay_s=self._retry_s)
        # EVERY fire reports, so the window-end DELETE and its retries are visible
        # to an incident reader — not only the operator-issued ones. The cause
        # tells them apart (see ``_github_audit_sink``).
        self._record(
            cause="revoke_retry" if retry else "grant_expired",
            key=record.key,
            holder=record.holder,
            revoked=1 if ok else 0,
            deferred=0,
        )

    def _record(self, *, cause: str, key: str, holder: str, revoked: int, deferred: int) -> None:
        sink = self._audit_sink
        if sink is None:
            return
        try:
            sink(cause, key, holder, revoked, deferred)
        except Exception:  # noqa: BLE001 — a log that cannot be written is not a refusal
            pass

    def close(self) -> None:
        """Cancel any pending fires; the loop itself is the broker's to stop."""
        loop = self._loop
        if loop is None:
            return
        for task in list(self._tasks):
            try:
                loop.call_soon_threadsafe(task.cancel)
            except Exception:  # noqa: BLE001 — a closed loop is already stopped
                pass
        self._tasks.clear()


# ---------------------------------------------------------------------------
# The borrower's delivery
# ---------------------------------------------------------------------------


def helper_command() -> str:
    """The ``GIT_CONFIG`` helper value: ``!`` + THIS BUILD's CLI, shell-quoted.

    Spelled with ``python_argv`` rather than a bare ``lop``: the helper MUST be
    the build that constructed the env (its host/protocol semantics are what the
    injected reset pair is paired with), and a ``lop`` resolved from the child's
    PATH may be a different generation entirely — the same reasoning
    ``builtin._sessions_launch`` states for spawning this build's CLI. The
    subcommand still ships as ``lop credential git-helper`` for a person to run
    and for tests to invoke.
    """
    from local_operator.interpreter import python_argv

    return "!" + shlex.join(python_argv("-m", "local_operator.cli", "credential", "git-helper"))


def git_env_for_token(token: str) -> dict[str, str]:
    """The exact child env for one grant (design §D1, spike-verified form).

    ``GIT_CONFIG_COUNT=3`` with the EMPTY first entry: the github.com-scoped
    helper list is reset before the brokered helper is added, so a node's
    global ``credential.helper=store`` (or any other persisting helper, global
    or repo-local) never receives the value — while other hosts keep their own
    helpers untouched (an unscoped reset would strip those too). The order is
    load-bearing: git consults same-scope entries in order and the empty value
    RESETS the accumulated list, so the reset must precede the addition.
    ``useHttpPath=true`` is what puts ``path=owner/repo.git`` in the helper's
    input, which is what the helper's allow-list check reads.
    """
    return {
        "GH_TOKEN": token,
        "GITHUB_TOKEN": token,
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_0": "credential.https://github.com.helper",
        "GIT_CONFIG_VALUE_0": "",
        "GIT_CONFIG_KEY_1": "credential.https://github.com.helper",
        "GIT_CONFIG_VALUE_1": helper_command(),
        "GIT_CONFIG_KEY_2": "credential.https://github.com.useHttpPath",
        "GIT_CONFIG_VALUE_2": "true",
    }


#: One client per process per root, built lazily. NOT keyed per session: the
#: GrantCache inside is already keyed ``(key, session_id)``, and the refusal
#: document is per network. A ``None`` answer is deliberately NOT cached — a
#: share that arrives while this process lives must be seen by the next command
#: (the same staleness class ``MeshCredentialBroker``'s docstring describes on
#: the other side).
_GIT_CLIENTS: dict[str, Any] = {}
_GIT_CLIENTS_LOCK = threading.Lock()

#: Tokens this process has already scheduled a self-revoke for, by token string.
_SELF_REVOKE_SCHEDULED: set[str] = set()
#: The pending belt timers, by token. Kept so an immediate revoke (:func:`revoke_now`)
#: cancels the belt it supersedes: since the belt moved to the hold end it can be
#: pending for up to the token's hour, and a second DELETE then is noise.
_SELF_REVOKE_TIMERS: dict[str, threading.Timer] = {}
#: Tokens whose belt is INSIDE its fire (the DELETE has been committed to). A
#: firing timer ignores ``cancel()``, so :func:`_cancel_self_revoke` leaves it
#: registered and its own ``finally`` removes it: a teardown that joins the
#: registry must keep seeing it until the DELETE returns (PR #4263 R1/Q1).
_SELF_REVOKE_FIRING: set[str] = set()
_SELF_REVOKE_LOCK = threading.Lock()
#: Name every belt timer carries, so an overrun teardown names it and a thread
#: listing tells a belt from an anonymous ``Thread-N``.
SELF_REVOKE_BELT_THREAD_NAME = "lop-github-revoke-belt"


def _client_for(root: Path | None) -> Any:
    from local_operator.network.credentials.client import MeshCredentialClient

    cache_key = str(root or "")
    with _GIT_CLIENTS_LOCK:
        client = _GIT_CLIENTS.get(cache_key)
        if client is not None:
            return client
    client = MeshCredentialClient.for_this_device(root)
    if client is not None:
        with _GIT_CLIENTS_LOCK:
            _GIT_CLIENTS[cache_key] = client
    return client


def _schedule_self_revoke(token: str, revoke_at_ms: int) -> None:
    """The borrower's best-effort belt: DELETE the token at its HOLD end.

    Fires only while THIS process lives; the owner-side revoker is the primary,
    and the token's own ceiling is the floor under both. Duplicate scheduling is
    suppressed per token: the env path re-reads the same cached grant for every
    command in a window, and one timer per command would be a thread storm.

    ``revoke_at_ms`` is :func:`belt_revoke_at_ms`, never the 15-minute grant window:
    the offline hold (2026-11-14) keeps serving this token after the window, and a
    belt that fired there would kill the very token the hold hands out.
    """
    if not token:
        return
    with _SELF_REVOKE_LOCK:
        if token in _SELF_REVOKE_SCHEDULED:
            return
        _SELF_REVOKE_SCHEDULED.add(token)
    delay = max(0.1, revoke_at_ms / 1000.0 - time.time())

    def _fire() -> None:
        # Commit to the DELETE under the lock, and only if this timer is still the
        # registered one: a cancel that won the race between the Timer's wait
        # ending and this line has already popped it, and ``cancel()`` could no
        # longer stop us, so we stand down here instead of firing untracked.
        with _SELF_REVOKE_LOCK:
            if _SELF_REVOKE_TIMERS.get(token) is not timer:
                return
            _SELF_REVOKE_FIRING.add(token)
        try:
            revoke_installation_token(token)
        finally:
            with _SELF_REVOKE_LOCK:
                _SELF_REVOKE_FIRING.discard(token)
                _SELF_REVOKE_SCHEDULED.discard(token)
                if _SELF_REVOKE_TIMERS.get(token) is timer:
                    del _SELF_REVOKE_TIMERS[token]

    timer = threading.Timer(delay, _fire)
    timer.name = SELF_REVOKE_BELT_THREAD_NAME
    timer.daemon = True
    with _SELF_REVOKE_LOCK:
        _SELF_REVOKE_TIMERS[token] = timer
    timer.start()


def _cancel_self_revoke(token: str) -> None:
    """Cancel a pending belt for ``token`` (it is being revoked now, or never will be)."""
    with _SELF_REVOKE_LOCK:
        if token in _SELF_REVOKE_FIRING:
            # Too late to cancel: leave it registered (its ``finally`` removes it)
            # so pending_self_revoke_threads() still reports it until it returns.
            return
        timer = _SELF_REVOKE_TIMERS.pop(token, None)
        _SELF_REVOKE_SCHEDULED.discard(token)
    if timer is not None:
        timer.cancel()


def cancel_pending_self_revokes(*, join_timeout_s: float | None = None) -> int:
    """Cancel every pending belt in this process; returns how many. For teardown.

    A test that scheduled a belt at a hold end seconds away must not leave it to fire
    after its loopback GitHub is gone — the module base it reads at call time would
    then be the real ``api.github.com``.

    ``join_timeout_s`` makes the teardown JOINABLE, not just cancelling: a timer
    whose ``_fire`` is already running ignores ``cancel()`` and stays in
    ``_SELF_REVOKE_TIMERS`` until its DELETE returns, so cancel alone can hand a
    live DELETE to whatever runs next in the process (measured: a 600 s belt armed
    by ``test_github_helper_diagnostic`` fired inside an unrelated
    ``test_cli_remote`` cell on the same xdist worker, run 44408211857). With a
    bound, each cancelled timer is joined for up to that long; the caller checks
    :func:`pending_self_revoke_threads` for anything that outlived it. ``None``
    keeps the old cancel-only behaviour for callers that must not block.
    """
    with _SELF_REVOKE_LOCK:
        tokens = list(_SELF_REVOKE_TIMERS)
        timers = list(_SELF_REVOKE_TIMERS.values())
    for token in tokens:
        _cancel_self_revoke(token)
    if join_timeout_s is not None:
        for timer in timers:
            if timer is not threading.current_thread():
                timer.join(timeout=join_timeout_s)
    return len(tokens)


#: Name every :func:`revoke_now` thread carries, so an overrun teardown names it
#: and a thread listing tells an immediate revoke from an anonymous ``Thread-N``.
REVOKE_NOW_THREAD_NAME = "lop-github-revoke-now"
#: Every :func:`revoke_now` thread this process started, guarded by
#: ``_SELF_REVOKE_LOCK``. The joinable contract reads THIS, never
#: ``threading.enumerate()``: ``tests/unit/conftest.py`` runs
#: :func:`pending_self_revoke_threads` after every unit cell, and a per-cell
#: thread scan is both wasted cost on thousands of cells and a breach of the
#: thread-leak reporter's contract, whose own tests monkeypatch ``enumerate`` to
#: fail (merge gate 44481472281, shard 4). With nothing ever scheduled the read
#: is an empty-set copy, no ``threading`` sampling at all. A ``WeakSet`` because a
#: live thread is held strongly by ``threading`` itself, so it stays visible until
#: it finishes, and a finished one the caller dropped needs no pruning.
_REVOKE_NOW_THREADS: weakref.WeakSet[threading.Thread] = weakref.WeakSet()


def pending_self_revoke_threads() -> list[threading.Thread]:
    """Every borrower-side revoke thread still alive in this process.

    The belt timers (pending or firing) and the :func:`revoke_now` threads: the
    two borrower paths that can send a ``DELETE /installation/token`` from a
    thread nobody awaits. A test teardown joins these so no revoke started by one
    cell can land inside the next one's network tripwire.
    """
    with _SELF_REVOKE_LOCK:
        alive: list[threading.Thread] = [t for t in _SELF_REVOKE_TIMERS.values() if t.is_alive()]
        alive.extend(t for t in _REVOKE_NOW_THREADS if t.is_alive())
    return alive


def may_be_gh_login(grant: Any) -> bool:
    """Whether ``grant`` is a GitHub token whose owner did not say which kind it lent.

    Owners from before the limited-token rule never set ``lent_source``, for a ``gh``
    login and a stored token alike. An App's installation token is told apart by its
    expiry and is limited whoever minted it.
    """
    return (
        grant.credential_ref.kind == GITHUB_KIND
        and not grant.lent_source
        and not is_installation_grant(grant)
    )


def is_installation_grant(grant: Any) -> bool:
    """Whether ``grant`` carries an App INSTALLATION token, the one arm GitHub can revoke.

    Both arms travel as ``kind="github-app"`` (``owner._serve_github_app`` and
    ``owner._grant_from_owner_token``), so the kind cannot tell them apart. The
    token's stated expiry can: the App arm sends the mint's ``expires_at`` (GitHub
    caps it at 1 h), while the token arm sends ``0``, the store's encoding
    for "no known expiry" (``_grant_from_owner_token``'s docstring); that token's own
    date travels as ``Grant.lent_expires`` so it cannot be read as an App's. A DELETE
    at a PAT is a 401 that revokes nothing, so those are skipped rather than reported
    as revoked.
    """
    ref = getattr(grant, "credential_ref", None)
    return (
        getattr(ref, "kind", "") == GITHUB_KIND
        and int(getattr(grant, "token_expires_at_ms", 0) or 0) > 0
        and bool(getattr(grant, "access_token", ""))
    )


def belt_revoke_at_ms(grant: Any, root: Path | None = None) -> int:
    """When the borrower's belt DELETEs ``grant``'s token: the end of its offline hold.

    A held serve already carries the end it was served under (``held_until_ms``);
    a fresh one computes the same bound with :meth:`Grant.hold_end_ms` — the owner's
    ``hold_until_ms`` capped by the token's own expiry and THIS device's receipt
    clocks. A grant this process never stamped (or an older owner that states no
    hold) ends at ``grant_expires_at_ms``, which is today's window-end behaviour.
    """
    held_until = int(getattr(grant, "held_until_ms", 0) or 0)
    if held_until:
        return held_until
    from local_operator.network.credentials.types import Grant

    if isinstance(grant, Grant):
        from local_operator.network.credentials import offline_hold_s
        from local_operator.network.credentials.client import _sleep_inclusive_clock

        end = grant.hold_end_ms(offline_hold_s(root), _sleep_inclusive_clock())
        if end:
            return end
    return int(getattr(grant, "grant_expires_at_ms", 0) or 0)


#: Tokens :func:`revoke_now` has already DELETEd (or is DELETEing) in this process.
#: Bounded like ``_STALE_ACCEPTED``: every drop path may see the same grant, and one
#: DELETE per token is the whole contract.
_REVOKED_NOW: dict[str, None] = {}
_REVOKED_NOW_MAX = 256


def revoke_now(grants: Any, *, base_url: str | None = None) -> list[threading.Thread]:
    """DELETE every installation token in ``grants`` NOW, off the caller's thread.

    THE BORROWER HALF OF "PANIC, SHARE REVOKE AND MEMBERSHIP LOSS END IT AT ONCE"
    (operator decision 2026-11-14). Once a node may hold a lent GitHub token for up
    to its hour, the scheduled belt at the hold end is not enough for those three
    causes: the owner may be the device that is away (it cannot revoke) or the one
    that was lost. The client calls this with the grants it just dropped for one of
    them. Off-thread because the caller is a request path and a DELETE can take
    ``HTTP_TIMEOUT_S``; daemon threads because a revoke that cannot finish before
    exit still has the token's own ceiling under it. Returns the started threads so
    a test can join them. Never raises.
    """
    started: list[threading.Thread] = []
    for grant in grants or ():
        if not is_installation_grant(grant):
            continue
        token = str(grant.access_token)
        _cancel_self_revoke(token)
        with _SELF_REVOKE_LOCK:
            if token in _REVOKED_NOW:
                continue
            _REVOKED_NOW[token] = None
            while len(_REVOKED_NOW) > _REVOKED_NOW_MAX:
                del _REVOKED_NOW[next(iter(_REVOKED_NOW))]
        thread = threading.Thread(
            target=revoke_installation_token,
            args=(token,),
            kwargs={"base_url": base_url},
            name=REVOKE_NOW_THREAD_NAME,
            daemon=True,
        )
        # Registered before start so no window exists where it runs untracked.
        with _SELF_REVOKE_LOCK:
            _REVOKE_NOW_THREADS.add(thread)
        try:
            thread.start()
        except RuntimeError:  # interpreter shutting down; the ceiling remains
            with _SELF_REVOKE_LOCK:
                _REVOKE_NOW_THREADS.discard(thread)
            continue
        started.append(thread)
    return started


def revoke_installation_token(token: str, *, base_url: str | None = None) -> bool:
    """One borrower-side DELETE. Best effort; never raises.

    ``base_url`` is read at CALL time (``None`` means the module's real host), so
    a test's loopback GitHub stands in without touching the constant — the same
    reason the minter is injectable on the owner side.
    """
    try:
        return GithubMinter(base_url=base_url or GITHUB_API_BASE).revoke(token)
    except Exception:  # noqa: BLE001 — a belt, not a mechanism of record
        return False


def remember_delivered_repositories(
    repositories: Any,
    *,
    root: Path | None = None,
    self_device: str = "",
    owner_device: str = "",
    network_id: str = "",
    digest: str = "",
    generation: Any = 0,
) -> dict[str, Any]:
    """Materialise a delivered narrowing into THIS device's config (borrower side).

    THE BOUND LANDS WITH THE BEARER (design §3.4): the owner attaches its current
    designation to every github grant it serves, and this writes it where the git
    credential helper — a separate process git starts later, reading
    :func:`repositories_for` at use time — will find it. Idempotent (an equal
    list writes nothing), receipted (a change appends
    ``credential.narrowing_applied`` to the audit trail), and NEVER fatal: every
    failure is returned in the result and recorded (``credential.narrowing_refused``
    where the trail is writable), because the borrow that carried the value must
    not fail over its own receipt.

    TWO DELIVERY SHAPES, told apart by ``digest`` (see :func:`grant_narrowing`):

    * AUTHORITATIVE (``digest`` present): the list REPLACES this device's list,
      widening and narrowing alike, and an empty list writes ``[]`` — refuse-all,
      never allow-all. The digest must match the list it arrived with (a mismatch
      is refused, recorded). ``generation`` orders deliveries per owner: one OLDER
      than the last one applied from that owner is skipped (``stale``) and writes
      nothing, so a grant cached in another process before the owner's change can
      never put the old list back. The order record is
      :func:`_narrowing_state_path`, read-compare-written under a cross-process
      lock because every session process on this device delivers independently.
    * LEGACY (no digest, an owner build that predates it): only a list/tuple with
      at least one USABLE ``owner/repo`` entry writes; a shape that normalises to
      nothing is a wire anomaly — recorded and ignored, never a silent clearing of
      a list an operator set here by hand.

    The result is ``{changed, repositories, error}``; the authoritative shape adds
    ``digest``, ``generation``, ``stale`` and ``previous`` (the list it replaced).
    """
    result: dict[str, Any] = {"changed": False, "repositories": [], "error": ""}
    normalised: list[str] = []
    if isinstance(repositories, (list, tuple)):
        for entry in repositories:
            cleaned = normalise_repository(entry)
            if cleaned and cleaned not in normalised:
                normalised.append(cleaned)
    result["repositories"] = normalised
    digest = str(digest or "")
    if digest:
        return _remember_authoritative(
            repositories,
            normalised,
            result,
            root=root,
            self_device=self_device,
            owner_device=owner_device,
            network_id=network_id,
            digest=digest,
            generation=_generation_int(generation),
        )
    if not normalised:
        reason = (
            "unreadable" if not isinstance(repositories, (list, tuple)) else "no_usable_entries"
        )
        result["error"] = reason
        _record_narrowing(root, self_device, owner_device, network_id, applied=False, reason=reason)
        return result
    try:
        current = list(repositories_for(root))
    except Exception as exc:  # noqa: BLE001 — an unreadable config reads as "unknown"
        result["error"] = exc.__class__.__name__
        _record_narrowing(
            root,
            self_device,
            owner_device,
            network_id,
            applied=False,
            reason=exc.__class__.__name__,
        )
        return result
    if normalised == current:
        return result
    try:
        _write_repositories(root, normalised)
    except Exception as exc:  # noqa: BLE001 — recorded, never fatal; see the docstring
        result["error"] = exc.__class__.__name__
        logger.warning("github narrowing: the delivered repositories were not written: %s", exc)
        _record_narrowing(
            root,
            self_device,
            owner_device,
            network_id,
            applied=False,
            reason=exc.__class__.__name__,
        )
        return result
    result["changed"] = True
    _record_narrowing(
        root, self_device, owner_device, network_id, applied=True, repositories=normalised
    )
    return result


def _owner_key(outcome: Any, client: Any) -> str:
    """The device that SERVED this grant — the key its delivery is ordered under.

    The grant's own ``credential_ref.owner_device`` first (then ``served_by``): a
    grant cached from a previous owner and applied after ownership moved must be
    compared with that owner's deliveries, not the new one's (review R1-4). The
    client's current ``owner_of`` is only the fallback for a grant that names
    nobody. ``""`` means unknown, which the caller must never use as a key (R1-3).
    """
    if isinstance(outcome, dict):
        ref = outcome.get("credential_ref")
        owner = str(ref.get("owner_device") or "") if isinstance(ref, dict) else ""
        served_by = str(outcome.get("served_by") or "")
    else:
        ref = getattr(outcome, "credential_ref", None)
        owner = str(getattr(ref, "owner_device", "") or "")
        served_by = str(getattr(outcome, "served_by", "") or "")
    if owner or served_by:
        return owner or served_by
    owner_of = getattr(client, "owner_of", None)
    try:
        return str(owner_of(GITHUB_KEY) or "") if callable(owner_of) else ""
    except Exception:  # noqa: BLE001 — attribution only
        return ""


def _generation_int(value: Any) -> int:
    """A peer-carried generation as a non-negative int; garbage reads as 0 (oldest)."""
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return 0
    return number if 0 <= number < 10**16 else 0


def _remember_authoritative(
    raw: Any,
    normalised: list[str],
    result: dict[str, Any],
    *,
    root: Path | None,
    self_device: str,
    owner_device: str,
    network_id: str,
    digest: str,
    generation: int,
) -> dict[str, Any]:
    """The digest-carrying half of :func:`remember_delivered_repositories`."""
    result.update({"digest": digest, "generation": generation, "stale": False, "previous": []})

    def refuse(reason: str) -> dict[str, Any]:
        result["error"] = reason
        _record_narrowing(root, self_device, owner_device, network_id, applied=False, reason=reason)
        return result

    if not isinstance(raw, (list, tuple)):
        return refuse("unreadable")
    # The digest is over the OWNER's normalised list; a borrower that normalises
    # to something else (an entry this build reads as junk) must not apply a
    # list the owner never designated — refuse rather than guess.
    if designation_digest(normalised) != digest:
        from local_operator.network.credentials.types import MAX_NARROWING_LIST_ENTRIES

        # A list AT the peer boundary's ceiling that fails its digest was cut
        # there (an owner list longer than the validator allows, hand-edited):
        # name that, rather than a garbled-looking mismatch. Applied it never is.
        if len(raw) >= MAX_NARROWING_LIST_ENTRIES:
            return refuse("too_many_entries")
        return refuse("digest_mismatch")
    if not owner_device:
        # UNKNOWN OWNER (review R1-3): filing this under ``owners[""]`` would let
        # it be compared against a different owner's generations and re-open the
        # flap this record exists to stop. The digest-verified list still applies
        # (a clear must land), but the order record is neither read nor advanced,
        # and the result says so for the receipt.
        result["owner_unknown"] = True
        try:
            current = list(repositories_for(root))
            result["previous"] = current
            if normalised != current:
                _write_repositories(root, normalised)
                result["changed"] = True
        except Exception as exc:  # noqa: BLE001 — recorded, never fatal
            logger.warning("github narrowing: the delivered repositories were not written: %s", exc)
            return refuse(exc.__class__.__name__)
        logger.warning("github narrowing: applied a delivery with no owner; order not recorded")
        if result["changed"]:
            _record_narrowing(
                root,
                self_device,
                owner_device,
                network_id,
                applied=True,
                repositories=normalised,
                digest=digest,
                generation=generation,
            )
        return result
    try:
        with _narrowing_state_lock(root):
            state = _read_narrowing_state(root)
            owners = state.setdefault("owners", {})
            prior = owners.get(owner_device) if isinstance(owners, dict) else None
            prior_generation = (
                _generation_int(prior.get("generation")) if isinstance(prior, dict) else 0
            )
            if generation < prior_generation:
                result["repositories"] = list(repositories_for(root))
                if isinstance(prior, dict) and str(prior.get("digest") or "") == digest:
                    # An older grant for the SAME designation is not stale in
                    # any way that matters; calling it stale would make two
                    # processes force re-mints at each other on every command.
                    return result
                # Not a refusal and not receipted: a stale cached grant in another
                # process re-delivers on every command, and one audit row per
                # spawn would bury the rows that matter.
                result["stale"] = True
                return result
            current = list(repositories_for(root))
            result["previous"] = current
            if normalised != current:
                _write_repositories(root, normalised)
                result["changed"] = True
            owners[owner_device] = {"generation": generation, "digest": digest}
            _write_narrowing_state(root, state)
    except Exception as exc:  # noqa: BLE001 — recorded, never fatal; see the docstring
        logger.warning("github narrowing: the delivered repositories were not written: %s", exc)
        return refuse(exc.__class__.__name__)
    if result["changed"]:
        _record_narrowing(
            root,
            self_device,
            owner_device,
            network_id,
            applied=True,
            repositories=normalised,
            digest=digest,
            generation=generation,
        )
    return result


#: The borrower's per-owner delivery order record (see
#: :func:`remember_delivered_repositories`). Beside the network plane, not in
#: ``config.yml``: it is bookkeeping, not a setting anyone edits.
NARROWING_STATE_NAME = "github-narrowing.json"


def _narrowing_state_path(root: Path | None) -> Path:
    from local_operator.network.identity import network_root

    return network_root(root) / NARROWING_STATE_NAME


def _read_narrowing_state(root: Path | None) -> dict[str, Any]:
    """The order record, or ``{}``. A corrupt record reads as empty: the worst case
    is one stale delivery applied, which the next fresh one corrects."""
    try:
        data = json.loads(_narrowing_state_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_narrowing_state(root: Path | None, state: dict[str, Any]) -> None:
    from local_operator.network import store

    store._write_private_json(_narrowing_state_path(root), state)  # noqa: SLF001 — the ONE writer


def designation_delivered(root: Path | None, owner_device: str) -> dict[str, Any]:
    """What this device last applied from ``owner_device``: ``{generation, digest}`` or ``{}``."""
    owners = _read_narrowing_state(root).get("owners")
    entry = owners.get(owner_device) if isinstance(owners, dict) else None
    return dict(entry) if isinstance(entry, dict) else {}


@contextlib.contextmanager
def _narrowing_state_lock(root: Path | None) -> Iterator[None]:
    """Serialise the read-compare-write ACROSS PROCESSES (every session delivers).

    ``wakes.lock``'s primitive, because it has a Windows arm: a bare ``fcntl``
    here refused every delivered GitHub repository list on Windows.
    """
    from local_operator.network.identity import ensure_network_root
    from local_operator.wakes.lock import _lock, _unlock

    ensure_network_root(root)
    path = _narrowing_state_path(root).with_suffix(".lock")
    # 0600 like every other file in the network plane (QA NIT): it holds nothing,
    # but a uniform mode keeps permission audits of the directory simple.
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
    handle = os.fdopen(fd, "a+", encoding="utf-8")  # noqa: SIM115 — held for the block
    try:
        _lock(handle.fileno())
        try:
            yield
        finally:
            _unlock(handle.fileno())
    finally:
        handle.close()


def _write_repositories(root: Path | None, repositories: list[str]) -> None:
    """Write the allow-list through the settings registry — the ONE writer.

    The same row the ``/settings`` UI edits, so a delivered value and a
    hand-typed one cannot disagree about the path, the validation, or the merge
    rule; and the write funnels through ``write_setting``'s reload-before-write,
    so a config another process edited a moment ago is merged rather than
    reverted by a stale snapshot.
    """
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    directory = Path(root) if root is not None else config_dir()
    setting = next(
        candidate
        for candidate in settings_io.settings_for("network")
        # Matched on the PATH, not the dotted key: ``REPOSITORIES_PATH`` is the
        # one spelling both sides of the share already read, and a matching
        # criterion cannot drift from it.
        if candidate.path == REPOSITORIES_PATH
    )
    settings_io.write_setting(ConfigManager(directory), setting, list(repositories))


def _record_narrowing(
    root: Path | None,
    self_device: str,
    owner_device: str,
    network_id: str,
    *,
    applied: bool,
    repositories: Sequence[str] = (),
    reason: str = "",
    digest: str = "",
    generation: int = 0,
) -> None:
    """One audit row for a narrowing that landed — or one that was refused.

    The borrow path's own discipline (``cli._audit_placement``'s shape): a
    one-shot writer, closed after its row, and a trail that cannot be written
    must never fail the delivery. ``act``/``sub`` are the devices the delegation
    ran between, so an incident reader can line the receipt up with the grant.
    """
    try:
        from local_operator.network.audit import AuditEvent, AuditLog

        detail: dict[str, Any] = {
            "credential_key": GITHUB_KEY,
            "act": self_device,
            "sub": owner_device,
        }
        if applied:
            if digest:
                # Which designation landed, so a reader can line rows up in order.
                # BEFORE the list: the audit writer truncates an oversize detail
                # by dropping trailing keys, and a designation of up to
                # MAX_DESIGNATION_ENTRIES overflows it — the identity must survive.
                detail["digest"] = digest
                detail["generation"] = int(generation)
            detail["repositories"] = list(repositories)
            event = "credential.narrowing_applied"
        else:
            detail["reason"] = reason
            event = "credential.narrowing_refused"
        log = AuditLog(root)
        log.record(
            AuditEvent(
                event=event,
                network_id=network_id,
                actor=self_device,
                subject=owner_device,
                actor_kind="device",
                detail=detail,
            )
        )
        log.close()
    except Exception:  # noqa: BLE001 — a receipt is never worth a lost env
        pass


def apply_grant_narrowing(outcome: Any, *, client: Any, root: Path | None = None) -> dict[str, Any]:
    """Apply the narrowing a served github grant carries; ``{}`` when it carries none.

    The ONE place a grant's narrowing becomes this device's allow-list, shared
    by the bash spawn path (:func:`borrowed_git_env`) and ``lop network
    credential refresh`` — the refresh used to re-mint on the owner and then
    discard the delivery, so a changed designation never reached the node.
    Never raises (``remember_delivered_repositories``'s contract).
    """
    narrowing = getattr(outcome, "narrowing", None)
    if isinstance(outcome, dict):
        narrowing = outcome.get("narrowing")
    if not isinstance(narrowing, dict):
        return {}
    delivered = narrowing.get("repositories")
    if not isinstance(delivered, list):
        return {}
    try:
        return remember_delivered_repositories(
            delivered,
            root=root,
            self_device=str(getattr(client, "self_device", "") or ""),
            owner_device=_owner_key(outcome, client),
            network_id=str(getattr(client, "network_id", "") or ""),
            digest=str(narrowing.get("digest") or ""),
            generation=narrowing.get("generation") or 0,
        )
    except Exception as exc:  # noqa: BLE001 — see the docstring
        return {"changed": False, "repositories": [], "error": exc.__class__.__name__}


#: The owner-outage refusals that, with no saved access, leave a bash child with no
#: GitHub login: ``borrowed_git_env`` reports them through ``on_refusal``. A deny,
#: a withdrawn share or a panic is not an outage and keeps its existing copy.
OUTAGE_REFUSALS: frozenset[str] = frozenset({"owner_offline", "owner_unreachable", "owner_busy"})

#: In-process github bearer delivered by the Radient Cloud credential lease
#: service (design §4.7; slice S2). The cloud runner sets it when a ``github``
#: lease is applied and clears it on revoke/teardown. Heap only — never a file,
#: never a log line — and empty means "no cloud lease on this process".
_LEASED_GITHUB_TOKEN: str = ""
_LEASED_GITHUB_LOCK = threading.Lock()


def set_leased_github_token(token: str) -> None:
    """Set (or clear with ``""``) the in-memory cloud-lease github bearer.

    SINGLE-TENANT-PROCESS INVARIANT. This slot is process-global because a
    Radient Cloud runner process hosts exactly ONE account's ONE session; the
    runner's credential-lease applier is the only writer, and it clears the
    slot on lease drop, local expiry, a 401/403 from the lease service, and
    teardown. It is never set by an ordinary (multi-tenant) daemon and never
    persisted — heap only, no file, no log line.
    """
    global _LEASED_GITHUB_TOKEN
    with _LEASED_GITHUB_LOCK:
        _LEASED_GITHUB_TOKEN = str(token or "")


def leased_github_token() -> str:
    """The in-memory cloud-lease github bearer, or ``""``.

    Single-tenant-process invariant: see :func:`set_leased_github_token` — one
    cloud runner process serves one account's one session, so a process-global
    slot cannot cross tenants or sessions.
    """
    with _LEASED_GITHUB_LOCK:
        return _LEASED_GITHUB_TOKEN


def borrowed_git_env(
    *,
    root: Path | None = None,
    session_id: str = "",
    client: Any = None,
    on_timeout: Callable[[Any], object] | None = None,
    on_refusal: Callable[[Any], object] | None = None,
    hold_fallback_session_ids: tuple[str, ...] = (),
) -> tuple[dict[str, str], str]:
    """Fetch-on-use: ``(env, token)`` for one child, or ``({}, "")``. Never raises.

    ``hold_fallback_session_ids`` are the session's ancestors in the harness's
    task tree; while the owner is away a subagent may serve its ancestor's held
    grant (``MeshCredentialClient._bridge_ancestor_hold``). ``on_refusal`` hears
    an owner-outage refusal that left nothing to inject (:data:`OUTAGE_REFUSALS`).

    ``{}`` is every not-now answer on purpose — this runs on the bash tool's
    spawn path, and a command must never fail because a borrow could not: the
    child then behaves exactly as it did before brokering existed. A refusal is
    left in the client's own cache for the surfaces that render sentences.

    ``session_id`` travels as ATTRIBUTION (the audit row's ``for_session``, the
    grant cache's partition) and nothing else; see the module docstring.
    """
    try:
        # A process holding a Radient Cloud `github` lease serves THAT bearer
        # (the lease service is the authority for it) with the same env contract
        # as a mesh grant: gh rides GH_TOKEN/GITHUB_TOKEN.
        leased = leased_github_token()
        if leased:
            return git_env_for_token(leased), leased
        if client is None:
            client = _client_for(root)
        if client is None:
            return {}, ""
        if not client.should_borrow(GITHUB_KEY):
            return {}, ""
        # Only when there are ancestors, so a caller (or test double) without any
        # keeps the exact call it always made.
        bridge: dict[str, Any] = (
            {"hold_fallback_session_ids": tuple(hold_fallback_session_ids)}
            if hold_fallback_session_ids
            else {}
        )
        outcome = client.request_grant_sync(
            GITHUB_KEY, session_id=session_id, provider=GITHUB_KEY, **bridge
        )
    except Exception:  # noqa: BLE001 — see the docstring
        return {}, ""
    token = str(getattr(outcome, "access_token", "") or "")
    if not token:
        from .types import BorrowTimeout

        if isinstance(outcome, BorrowTimeout):
            if on_timeout is not None:
                # A local diagnostic only. Denials, missing sinks and policy answers
                # do not become timeouts, and nothing enters the child's environment.
                try:
                    on_timeout(outcome)
                except Exception:  # noqa: BLE001 — diagnostics cannot break a command
                    pass
        elif on_refusal is not None and getattr(outcome, "code", "") in OUTAGE_REFUSALS:
            # WHY: an outage with no saved access used to return silently, and
            # ``gh`` then said only "set the GH_TOKEN environment variable" (remote
            # review/QA subagents, 2026-11-21). Codes and the owner label only.
            try:
                on_refusal(outcome)
            except Exception:  # noqa: BLE001 — diagnostics cannot break a command
                pass
        return {}, ""
    # THE BOUND LANDS WITH THE BEARER (§3.4): a grant that carries the owner's
    # narrowing writes it to this device's config HERE, before the child that
    # will run the helper is spawned — the helper is a separate process that
    # reads ``repositories_for`` at use time, and this is the moment the value
    # and its use are guaranteed in order. Best effort by construction:
    # ``remember_delivered_repositories`` never raises, and a device that
    # received no narrowing keeps whatever its own config holds (no list still
    # refuses).
    try:
        applied = apply_grant_narrowing(outcome, client=client, root=root)
        if applied.get("stale"):
            # A GRANT CACHED BEFORE THE OWNER'S DESIGNATION MOVED (another process
            # on this device already applied a newer one). Its list is not
            # applied, and its token is not used either: an App token is narrowed
            # SERVER-SIDE to the old list, so it cannot reach a newly added repo
            # until it is re-minted. The cached grant is DROPPED and the owner
            # asked again, which re-mints (App) or re-delivers (token) — not
            # ``force_refresh``, which the owner grants to admin devices only and
            # which a github serve does not need (every serve reads the list
            # fresh). If the re-ask fails the stale token is still the best bearer
            # this device has, so it is kept rather than dropping the env.
            # A grant in _STALE_ACCEPTED was ALREADY the answer to a re-ask and
            # came back stale too (review R1-2): use it, never re-ask for it again.
            grant_id = str(getattr(outcome, "grant_id", "") or "")
            if not (grant_id and grant_id in _STALE_ACCEPTED):
                grants = getattr(client, "grants", None)
                if grants is not None:
                    grants.drop(GITHUB_KEY)
                fresh = client.request_grant_sync(
                    GITHUB_KEY, session_id=session_id, provider=GITHUB_KEY, **bridge
                )
                fresh_token = str(getattr(fresh, "access_token", "") or "")
                if fresh_token:
                    outcome, token = fresh, fresh_token
                    again = apply_grant_narrowing(outcome, client=client, root=root)
                    if again.get("stale"):
                        _accept_stale(outcome, client=client, root=root)
    except Exception:  # noqa: BLE001 — a delivery receipt is never worth a lost env
        pass
    # THE BELT FIRES AT THE HOLD END, AND ONLY FOR AN INSTALLATION TOKEN
    # (2026-11-14): the grant window is 15 min but the offline hold keeps serving
    # this token after it, so a window-end DELETE would kill the token the hold
    # hands to the next push. A PAT has no revoke endpoint.
    if is_installation_grant(outcome):
        _schedule_self_revoke(token, belt_revoke_at_ms(outcome, root))
    env = git_env_for_token(token)
    # Optional display metadata is constructed only after the existing borrow
    # and narrowing checks. It authorizes NOTHING and causes no extra request.
    # A stale/missing/unapplied list gives no hint rather than guessing account.
    try:
        narrowing = getattr(outcome, "narrowing", None)
        stated = narrowing.get("repositories") if isinstance(narrowing, dict) else None
        if isinstance(stated, list) and stated and _owner_key(outcome, client):
            checked = tuple(normalise_repository(str(item)) for item in stated)
            if all(checked):
                normalized = tuple(item for item in checked if item is not None)
                if normalized == repositories_for(root):
                    env[_DIAGNOSTIC_SCOPE_ENV] = _diagnostic_scope(token, normalized)
    except Exception as exc:  # noqa: BLE001 — a display hint must not change credential use
        logger.debug("github: diagnostic scope unavailable (%s)", type(exc).__name__)
    return env, token


def lent_github_env(
    *,
    session_id: str,
    register: Callable[[str], object] | None,
    client: Any = None,
    on_timeout: Callable[[Any], object] | None = None,
    on_refusal: Callable[[Any], object] | None = None,
    hold_fallback_session_ids: tuple[str, ...] = (),
) -> tuple[dict[str, str], str]:
    """The ONE door a mesh-lent github bearer takes into a local consumer.

    ``(env, token)`` for one child or read, or ``({}, "")``. Never raises.

    WHY ONE DOOR. Three surfaces hand this device's borrowed github login to
    something that runs: the bash spawn path (every ``gh``/``git`` the agent
    runs), the monitor ticks that run those same commands unattended (in
    session, and in the parked-session probe subprocess), and the code-request
    credential resolver. Each used to make its own ``borrowed_git_env`` call
    with its own idea of scrubbing, and the copies drifted: the parked probe
    built a context with no redaction ledger, so the bash path's "no ledger, no
    injection" rule silently gave its ``gh`` nothing and every tick failed with
    "gh: To use GitHub CLI in automation, set the GH_TOKEN environment
    variable." while the same command in the session worked.

    THE CONTRACT, in order:

    1. **No scrubber, no bearer.** ``register`` is the caller's redaction sink
       (a session ``VariableStore.register_redaction``, or the process-wide
       store). A caller that cannot mask the value does not get it: an
       injected token nobody can scrub is a plaintext tool result or monitor
       snapshot waiting to happen (design §D5; the T8e ``printenv`` invariant).
    2. **The borrow is delegated, never re-implemented.** ``borrowed_git_env``
       owns ``should_borrow`` (revoked share, withdrawn consent), the grant
       cache and its per-session partition, the owner's narrowing and the
       self-revoke at expiry; ``session_id`` is attribution only.
    3. **Registered BEFORE it is returned.** The token is in the sink before any
       child that could print it exists. A sink that raises is treated as no
       sink (fail closed): the caller gets ``({}, "")``, which is exactly the
       pre-brokering behaviour every caller already handles.

    Blocking (one bounded owner round trip on a cache miss): async callers run
    it off the event loop.
    """
    if not callable(register):
        return {}, ""
    try:
        # Only when asked for: a caller (or test double) that never passes it keeps
        # the exact call it always made.
        extra: dict[str, Any] = {"on_timeout": on_timeout} if on_timeout is not None else {}
        if on_refusal is not None:
            extra["on_refusal"] = on_refusal
        if hold_fallback_session_ids:
            extra["hold_fallback_session_ids"] = tuple(hold_fallback_session_ids)
        env, token = borrowed_git_env(session_id=session_id, client=client, **extra)
    except Exception:  # noqa: BLE001 — borrowed_git_env never raises; belt and braces
        return {}, ""
    if not env or not token:
        return {}, ""
    try:
        register(token)
    except Exception:  # noqa: BLE001 — an unmaskable bearer is withheld, not raised
        return {}, ""
    context = env.get(_DIAGNOSTIC_SCOPE_ENV)
    if context:
        try:
            # These values are display metadata, not bearer authority, but must
            # not leak through a caller's environment dump or recorded output.
            register(context)
            register(json.loads(context)["identity"])
        except Exception:  # noqa: BLE001 — drop only the optional diagnostic
            env = {key: value for key, value in env.items() if key != _DIAGNOSTIC_SCOPE_ENV}
    return env, token


#: Grant ids whose FRESH re-ask came back stale too (see :func:`_accept_stale`).
#: Per process, bounded: ids are unique per serve, so the set only has to outlive
#: one grant's cache lifetime, and the oldest are dropped first.
_STALE_ACCEPTED: dict[str, None] = {}
_STALE_ACCEPTED_MAX = 64


def _accept_stale(outcome: Any, *, client: Any, root: Path | None) -> None:
    """Stop re-asking for a grant the owner keeps serving "stale" (review R1-2).

    A fresh grant that is ALSO older than the order record means the owner's
    generation went backwards (clock stepped back, or a recorded generation far in
    the future) — every later spawn would see the cached grant as stale, drop it,
    re-ask and, on the App arm, re-mint, once per git command in every session.
    Remember its id so the next spawn uses it, and receipt the anomaly ONCE
    (``generation_regressed``) so the operator can find it; the recovery for a
    clock that ran ahead is deleting ``network/github-narrowing.json``.
    """
    grant_id = str(getattr(outcome, "grant_id", "") or "")
    if not grant_id:
        return
    _STALE_ACCEPTED[grant_id] = None
    while len(_STALE_ACCEPTED) > _STALE_ACCEPTED_MAX:
        _STALE_ACCEPTED.pop(next(iter(_STALE_ACCEPTED)))
    _record_narrowing(
        root,
        str(getattr(client, "self_device", "") or ""),
        _owner_key(outcome, client),
        str(getattr(client, "network_id", "") or ""),
        applied=False,
        reason="generation_regressed",
    )


# ---------------------------------------------------------------------------
# The git credential helper
# ---------------------------------------------------------------------------

#: The hosts the helper serves, exactly, lowercased. ``github.com:443``
#: is the spelling git writes when the URL carried an explicit port; both mean
#: the same HTTPS endpoint, and anything else — ``github.com.evil.com``, a
#: different host, a different scheme — is refused.
_ALLOWED_HOSTS = frozenset({"github.com", "github.com:443"})


def _parse_credential_request(lines: Iterable[str]) -> dict[str, str]:
    """``key=value`` lines from git's credential protocol, last one wins.

    Malformed lines are skipped rather than fatal: the protocol is line-oriented
    and only the three fields this helper reads (`protocol`, `host`, `path`)
    matter. ``wwwauth[]``/``capability[]``/``url`` and friends are ignored.
    """
    fields: dict[str, str] = {}
    for line in lines:
        text = str(line).rstrip("\r\n")
        if not text or text == "\n":
            continue
        name, sep, value = text.partition("=")
        if not sep:
            continue
        fields[name.strip().lower()] = value
    return fields


def _path_allowed(path: str, repositories: Sequence[str]) -> bool:
    """Whether ``path`` is a repo this helper may serve.

    FAIL-CLOSED EDGES FIRST: absent, empty or malformed paths are refused (a
    bare ``git credential fill`` has no path, and serving it would hand the
    token out for any interaction against github.com), and NO LIST CONFIGURED IS
    ALSO A REFUSAL — not a wildcard. The mint refuses to produce a token under
    an empty list in the first place, so a token that reaches a helper without a
    list is outside the mechanism; the mechanism never widens for it.
    """
    normalised = normalise_repository(path)
    if not normalised:
        return False
    return normalised in set(repositories)


def git_helper_reply(
    operation: str,
    request_lines: Iterable[str],
    *,
    token: str,
    repositories: Sequence[str] = (),
) -> str:
    """The helper's pure core: git's request in, git's response out (or ``""``).

    Semantics are the spike's, verbatim: serve ONLY ``protocol=https`` to
    ``github.com``/``github.com:443`` with a present, allow-listed path; ``get``
    prints the two lines git expects and NOTHING else; ``store``/``erase`` are
    no-ops; every refusal is silence with exit 0, because a credential helper's
    way of saying "I have nothing" is to print nothing — an error message would
    surface it as git's own failure. The helper never reads or writes a file,
    and the token it serves is whatever ``$GH_TOKEN`` its environment carries
    (the session injected it; a helper started bare has none and refuses).
    """
    op = str(operation or "").strip().lower()
    if op in ("store", "erase"):
        return ""
    if op != "get":
        return ""
    fields = _parse_credential_request(request_lines)
    if fields.get("protocol", "").lower() != "https":
        return ""
    if fields.get("host", "").lower() not in _ALLOWED_HOSTS:
        return ""
    if not _path_allowed(fields.get("path", ""), repositories):
        return ""
    if not token:
        return ""
    return f"username=x-access-token\npassword={token}\n"


# Diagnostic-only child metadata: never a credential source or authorization input.
_DIAGNOSTIC_SCOPE_ENV = "LOCAL_OPERATOR_GITHUB_DIAGNOSTIC_SCOPE"


def _diagnostic_scope(token: str, repositories: Sequence[str]) -> str:
    """Bind a human hint to this already-borrowed bearer/list; persist nothing."""
    import hashlib

    return json.dumps(
        {
            "version": 1,
            "identity": hashlib.sha256(token.encode()).hexdigest(),
            "designation": designation_digest(repositories),
        },
        separators=(",", ":"),
    )


def _repository_diagnostic(
    operation: str, lines: Sequence[str], *, token: str, repositories: Sequence[str], context: str
) -> str:
    """Optional stderr only. Forged metadata cannot influence credential stdout.

    The ordinary pure helper still selects credentials without this context.
    Missing/stale/unknown context means no human attribution, not permission.
    Reject ambiguous/malformed protocol even though the legacy core tolerates it.
    """
    if operation.strip().lower() != "get" or not token or not repositories or not context:
        return ""
    seen: set[str] = set()
    ended = False
    for line in lines:
        if not line:
            ended = True
            continue
        if ended or "=" not in line or any(ord(c) < 32 for c in line):
            return ""
        raw_name, _, value = line.partition("=")
        if not raw_name or any(c.isspace() for c in raw_name) or value != value.strip():
            return ""
        name = raw_name.lower()
        if name in {"protocol", "host", "path"}:
            if name in seen:
                return ""
            seen.add(name)
    fields = _parse_credential_request(lines)
    repo = normalise_repository(fields.get("path", ""))
    if (
        fields.get("protocol", "").lower() != "https"
        or fields.get("host", "").lower() not in _ALLOWED_HOSTS
        or not repo
        or _path_allowed(fields.get("path", ""), repositories)
    ):
        return ""
    try:
        metadata = json.loads(context)
    except (ValueError, TypeError):
        return ""
    expected = json.loads(_diagnostic_scope(token, repositories))
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("version")) is not int
        or metadata != expected
    ):
        return ""
    notice = _github_text(
        _github_strings.wrapper_denied(repo=repo, command="lop network credential github repos")
    )
    # Even a repository deliberately named after sensitive context must not
    # turn a human diagnostic into a way to echo bearer/fingerprint material.
    if any(
        value and value.casefold() in notice.casefold()
        for value in (token, expected["identity"], context)
    ):
        return ""
    return notice


def run_git_helper_cli(operation: str) -> int:
    """Run git's unchanged credential stdout protocol, always exit 0.

    A known borrowed scope can add an owned stderr explanation for one valid
    denied repository. Unknown/mismatched context and every other refusal stay
    silent; no protocol input, token, fingerprint or context value is printed.
    """
    import sys

    try:
        lines = sys.stdin.read().splitlines()
    except Exception:  # noqa: BLE001 — no stdin is "no request"
        lines = []
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    repositories = repositories_for(None)
    reply = git_helper_reply(operation, lines, token=token, repositories=repositories)
    if reply:
        sys.stdout.write(reply)
        sys.stdout.flush()
    else:
        notice = _repository_diagnostic(
            operation,
            lines,
            token=token,
            repositories=repositories,
            context=os.environ.get(_DIAGNOSTIC_SCOPE_ENV, ""),
        )
        if notice:
            print(notice, file=sys.stderr)
    return 0
