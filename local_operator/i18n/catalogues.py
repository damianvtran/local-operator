"""Catalogue access: ``catalogues/<locale>/<namespace>.json`` message maps.

A catalogue is one flat JSON object of message-id -> ICU message string (§2.2).
This module is the only reader of those files: the loader, the raw bytes behind
``content_sha256``/``ETag``, and the locale/namespace listings the pickers and
the route use.

SECURITY, because a public route takes these two path components: every
component is validated against a conservative grammar and the resolved path is
checked to stay inside the catalogue root. ``..`` and separators are refused at
the component level, so a traversal attempt raises :class:`CatalogueNotFound`
before any filesystem call — the route then answers 404 like any other unknown
name, and a malicious input never gets to describe a path back to the caller.

The hash rule is part of the contract, not an implementation detail: the
``content_sha256`` of a catalogue is the SHA-256 of the COMMITTED FILE BYTES
(not of a re-serialised map), because the translation ledger's
``source_sha256`` (§6) is taken the same way. Two spellings of the same map
would hash differently and staleness would fire; one spelling cannot.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

#: The shipped root. Tests monkeypatch it to point at fixture trees; the route
#: and the runtime always go through the module attribute so that stays true.
_CATALOGUES = Path(__file__).with_name("catalogues")
#: Frozen import-time reference to the shipped catalogue directory so unpatched
#: ``site-packages`` installs can serve validated cache hits with zero stats.
_SHIPPED_CATALOGUES = _CATALOGUES

#: Conservative component grammar for a locale or a namespace: letters, digits,
#: dot, dash, underscore — and it must START with a letter or digit, so `.`,
#: `..` and dot-files are structurally impossible.
_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

#: Suffix distinguishing the en-only context sidecar from a namespace file.
CONTEXT_SUFFIX = ".context.json"

#: The EXACT English context-sidecar vocabulary shared by every writer (core,
#: desktop, mobile) and by the ``read_public_copy`` reader. Operator decision
#: 2026-11-17 (ask a-82fb, "Extend the reader with exact typed fields"): the
#: reader serves these sidecars outside the redaction path, so it must accept a
#: closed, typed schema rather than arbitrary metadata, and writers must fail at
#: authoring time on anything else. ``width``/``length`` are the free-text width
#: hints core and desktop already author; ``placeholders`` maps an ICU argument
#: name to a one-line description (``{}`` is a valid "no arguments" record).
#: Adding a field is a reviewed change here, never a per-repo extension.
CONTEXT_STRING_FIELDS = frozenset({"role", "tone", "note", "width", "length"})
CONTEXT_FIELDS = CONTEXT_STRING_FIELDS | {"maxCells", "placeholders"}


def context_entry_problem(entry: object) -> tuple[str, str | None] | None:
    """Why one sidecar entry breaks the shared schema, or ``None`` when it fits.

    Returns ``(kind, field)`` with ``kind`` one of ``"not-object"``,
    ``"unsupported-field"`` or ``"invalid-type"``. Callers word their own
    message: the authoring check may name the field (committed source), while
    the reader keeps fixed refusals that never echo file content, because an
    invalid file is exactly the one that may carry stray data. Never a value.
    """
    if not isinstance(entry, dict):
        return ("not-object", None)
    for field, value in entry.items():
        if field not in CONTEXT_FIELDS:
            return ("unsupported-field", str(field))
        if field in CONTEXT_STRING_FIELDS:
            valid = isinstance(value, str)
        elif field == "maxCells":
            # bool is an int subclass, but is not a documented width value.
            valid = type(value) is int
        else:  # placeholders: flat str -> str, no nesting and no empty name
            valid = isinstance(value, dict) and all(
                isinstance(name, str) and name and isinstance(text, str)
                for name, text in value.items()
            )
        if not valid:
            return ("invalid-type", field)
    return None


#: Backend-owned namespaces a client is allowed to fetch. RFC §2.1: `wire.*`
#: is core-owned and served; every client-owned namespace (`ui.*`, `tui.*`,
#: `relay.*`, ...) bundles with its own client, so serving it here would create
#: a second source of truth for strings that client already ships.
WIRE_NAMESPACE_PREFIX = "wire."

#: Wire namespaces excluded from the EAGER per-locale bundle and served on
#: demand through the existing per-namespace route instead.
#:
#: THE CRITERION, which every entry here had to satisfy in review: no producer
#: returns the namespace's messages as an ENVELOPE IDENTITY. An envelope is
#: ``{code, params, text}`` (see :func:`local_operator.i18n.messages.envelope`),
#: and it is the ``code`` — the catalogue key itself — that a client resolves,
#: so a namespace whose keys cross the boundary must stay eager: deferring it
#: would leave a released client holding a code it has nothing to resolve
#: (that is why every ``wire.errors.*`` plane stays eager). A namespace whose
#: copy crosses as a FINISHED STRING is safe to defer: the renderer is
#: in-process — it reads the catalogue file directly, never the bundle — and
#: the wire only ever carries the rendered sentence: a printed CLI line, a
#: registry ``label``/``help`` string, an already-rendered bridge row.
#:
#: Deferral is also chosen over RE-SPLITTING these files into child
#: namespaces: a split would move already-audited translated content into new
#: namespaces and invalidate the translation ledger's per-namespace
#: ``source_sha256`` records, while deferral keeps that audit trail intact and
#: removes the same bytes from the eager load.
#:
#: The set is a reviewed policy, not a size heuristic. Two tests pin it:
#: ``tests/unit/i18n/test_catalogue_sizes.py`` asserts the exact key set, and
#: ``tests/unit/i18n/test_deferred_references.py`` refuses a new reference — a
#: new render point — to any namespace listed here. That census, each entry's
#: verified render points and its reason live in
#: ``local_operator/i18n/deferred_wire_inventory.json``; the reason is
#: asserted equal to the one below, so the two cannot drift. A namespace with
#: an envelope producer therefore cannot be parked here quietly: the inventory
#: has no plain-string render point to record for it, and both tests name the
#: two legitimate fixes (make it eager again, or split it).
#:
#: Ordered by family, then roughly by size: the settings registry and the small
#: child namespaces ``settings_io._CHILD_SETTINGS_NAMESPACES`` merges into it,
#: the two CLI surfaces (``exec``, ``remote_compute``), the slash registry, and
#: the bridge rows. A new entry goes at the end of its family — a reviewer reads
#: families, not collation.
DEFERRED_NAMESPACES: dict[str, str] = {
    "wire.settings": (
        "settings registry labels/help, consumed as plain strings by the "
        "settings surface; no desktop envelope identity uses this namespace"
    ),
    "wire.settings.hub_defaults": (
        "hub settings keys rendered in-process by settings_io._t as plain strings"
    ),
    "wire.settings.hub_org": (
        "org Agent Hub settings section rendered in-process by settings_io._t as plain strings"
    ),
    "wire.settings.network_forge": (
        "forge worker settings labels/help rendered in-process by settings_io._t as plain strings"
    ),
    "wire.settings.network_preauth": (
        "relay pre-auth settings labels/help rendered in-process by settings_io._t as plain strings"
    ),
    "wire.settings.heavy_jobs_scope": (
        "bash heavy-job memory scope switch rendered in-process by settings_io._t as plain strings"
    ),
    "wire.settings.recovery_probe": (
        "failover recovery probe settings labels/help and choice descriptions "
        "rendered in-process by settings_io._t as plain strings"
    ),
    "wire.console": "console section title/description and row labels rendered by settings_io._t",
    "wire.memory": "memory section rows rendered by settings_io._t as plain label/help strings",
    "wire.host_speed": "host-speed threshold label/help rendered by settings_io._t",
    "wire.runtime_memory": (
        "per-runtime memory guard settings rows rendered by settings_io._t, and the "
        "sessions tool's force-stop hint and approval prompt rendered in-process as "
        "plain strings"
    ),
    "wire.vpn": (
        "VPN keep-alive settings section, row labels, help text, choice descriptions "
        "rendered in-process by settings_io._t, VPN inbox alerts rendered in-process by "
        "vpn/coordinator.py, and CLI/service validation errors rendered in-process by "
        "vpn/cli.py and vpn/install.py as plain strings"
    ),
    "wire.guardrails": (
        "guardrails section title/description and row label/help rendered by settings_io._t"
    ),
    "wire.radient_saver": (
        "radient-saver section and mode choices rendered by settings_io._t; "
        "saver/chain.py::notice_message returns a Msg its caller prints"
    ),
    "wire.aida_cadence": "AIDA cadence label rendered by settings_io._t as a plain string",
    "wire.notification_sound": (
        "notification-sound settings rows rendered by settings_io._t, lop sound "
        "argparse help and CLI refusals printed in-process, and desktop refusals "
        "sent as finished text under MACHINE codes (too_large, too_long, ...), "
        "never as message ids"
    ),
    # Deferred rather than raising the eager total ceiling (PR #5347): the 26
    # Radient Voice Lock settings keys (5,345 B in hi) pushed hi's eager total
    # to 86,903 B against EAGER_TOTAL_MAX_BYTES (81,920 B). Every key is
    # rendered in-process by settings_io._t as a plain string for /settings and
    # /v1/settings; no envelope identity uses this namespace.
    "wire.voice_lock": (
        "Radient Voice Lock settings section, row labels, help text, and choice "
        "labels/descriptions rendered in-process by settings_io._t as plain strings; "
        "no envelope identity uses this namespace"
    ),
    "wire.exec": (
        "exec CLI/TUI copy printed by exec_mode.py and exec_session.py "
        '(_t = tr("wire.exec") at module level); the sentence is printed'
    ),
    "wire.remote_compute": (
        "remote-run CLI copy printed by remote_compute/cli.py "
        '(_t = tr("wire.remote_compute") printed through _refuse/print)'
    ),
    "wire.slash": "slash registry descriptions rendered by slash_commands.py::_desc via render()",
    "wire.slash.library": "the /library page descriptions rendered by slash_commands.py::_desc",
    "wire.slash.notifications_page": (
        "the notifications page description rendered by slash_commands.py::_desc"
    ),
    "wire.settings.keymap": (
        "hotkey row labels/help rendered by settings_io._t as plain label/help strings"
    ),
    "wire.settings.transcript_display": (
        "transcript layout row label/help and its two choice labels/descriptions "
        "rendered by settings_io._t as plain strings; the slash command reuses the "
        "rendered label as a receipt, never a code"
    ),
    "wire.language_receipts": (
        "the /language receipts printed by tui/app.py and returned as finished "
        "text by session/runtime/serving.py; no envelope identity is sent"
    ),
    "wire.voice_availability": (
        "provider availability reasons rendered in-process by the tts/stt/audiogen/"
        "video cascades and sent to the desktop as finished text"
    ),
    "wire.harness_import_detail": (
        "import-source detail lines rendered in-process by harness_import.types "
        "and sent to the desktop/terminal as finished text"
    ),
    "wire.wakes_supervisor": (
        "supervisor detail line rendered in-process by wakes/install.py and "
        "sent to the desktop Schedules page as finished text"
    ),
    "wire.session_status": (
        "sidebar/picker row status suffix rendered in-process by "
        "session/catalog.py and printed verbatim by clients"
    ),
    "wire.tool_rows.bridge": (
        "bridge rows reach the phone as already-rendered text "
        '(harness/bridge_copy.py, _t = tr("wire.tool_rows.bridge"))'
    ),
    # DEFERRED 2026-11-12 (session park, PR #3850, i18n finding I26): the
    # audited park copy grew hi's wire.sessions from 3,895 B to 6,695 B and
    # took hi's eager total to 67,987 B, over the 64 KiB per-locale ceiling.
    # No client renders this namespace from the bundle: every key is resolved
    # in-process by the sessions tool and leaves as finished text, so the
    # bundle was carrying it for nobody.
    "wire.sessions": (
        "sessions tool receipts/approval prompts rendered in-process by "
        'tools/builtin.py (_sessions_copy = tr("wire.sessions")) and returned '
        "as finished tool text"
    ),
    # The idle-only remote stop's receipts (``builtin._sessions_stop_peer_idle``): its
    # own namespace so adding them could not move the audited ``wire.sessions``
    # bytes (and lapse its ledger rows), the ``wire.runtime_memory`` precedent.
    "wire.sessions_remote_stop": (
        "sessions tool remote idle-only stop receipts and approval prompt rendered "
        "in-process by tools/builtin.py (_sessions_remote_stop_copy) and returned "
        "as finished tool text"
    ),
    # Deferred rather than raising the eager total ceiling: the phone-approvals
    # setup copy (mostly the terminal-only `tui.*` report/usage lines) pushed hi
    # past EAGER_TOTAL_MAX_BYTES, yet no client resolves one of its keys. The
    # desktop route overrides the envelope `code` with the machine outcome token
    # (`on`, `cancelled`, `file_only`, ...) and paints the server-rendered `text`.
    "wire.operator_setup": (
        "phone-approvals setup copy rendered in-process by operator/elevate.py, "
        "tui/app.py and session/runtime/serving.py; the desktop setup route sends "
        "server-rendered text under a machine outcome code, never a catalogue key"
    ),
    # Deferred rather than raising the eager total ceiling (PR #4052): the new
    # GitHub repository-sharing copy pushed hi to 81,230 B, past
    # EAGER_TOTAL_MAX_BYTES, yet no client resolves one of its keys. Every
    # producer binds `_github_text = tr("wire.github")` and hands on a FINISHED
    # sentence: CLI lines and MeshRefusal text (network/cli.py), readiness rows
    # (network/readiness.py), borrower refusal text (credentials/messages.py),
    # and the owner's refusal detail / git-helper stderr notice (github.py).
    "wire.github": (
        "GitHub repository-sharing copy rendered in-process through "
        'tr("wire.github") by network/cli.py, network/readiness.py, '
        "network/credentials/messages.py and network/credentials/github.py; "
        "the wire and stderr carry finished text, never a catalogue key"
    ),
    # Deferred rather than raising the eager total ceiling (PR #4266, merge
    # gate run 44521486072): the Amazon Bedrock remedies (4,166 B in hi) took
    # hi's eager total to 74,237 B, past EAGER_TOTAL_MAX_BYTES, yet no client
    # resolves one of its keys. providers/bedrock/errors.py and check.py render
    # every key in-process through ``_text`` (``render_resolved``) and hand on a
    # FINISHED sentence as ProviderError / KeyCheck text.
    "wire.errors.bedrock": (
        "Amazon Bedrock error remedies and connection-check results rendered "
        "in-process by providers/bedrock/errors.py and providers/bedrock/check.py "
        "(_text = render_resolved), and server/routes/auth.py renders refusal "
        "envelopes with machine-category codes; all carry finished text, never "
        "a catalogue key"
    ),
    # Login copy is composed before callbacks: CLI/TUI pickers and desktop
    # operation snapshots receive strings, not keys for a client to resolve.
    # Keep it out of the eager bundle rather than raising the total ceiling.
    "wire.login.bedrock": (
        "Amazon Bedrock login copy rendered in-process through render_resolved "
        "by providers/bedrock/login.py, providers/bedrock/sso_login.py, "
        "providers/auth_cli.py, server/utils/desktop_auth.py and tui/app.py; "
        "callbacks and operation snapshots carry finished text, never a catalogue key"
    ),
    # Deferred in PR #5255: every key is rendered in-process into a finished
    # string (API-key check verdicts in providers/key_check.py, the rejected-key
    # CLI/TUI retry CTA in providers/registry.py, and the Radient router display
    # name in model/defaults.py); zero envelope identities reference this
    # namespace, removing 1,601 B from hi's eager wire bundle.
    "wire.providers.connect": (
        "provider-connect API-key check verdicts, rejected-key login CTA, and "
        "router suggestion display name rendered in-process by "
        "providers/key_check.py (_text = render_resolved), providers/registry.py "
        '(_t = tr("wire.providers.connect")), and model/defaults.py '
        "(_keyed_name = render_resolved); all consumers carry finished strings, "
        "never a catalogue key"
    ),
    # Deferred rather than raising the eager total ceiling (PR #4356): with
    # these four keys hi's eager total reached 78,943 B against
    # EAGER_TOTAL_MAX_BYTES (77,824 B), and no client resolves one of them.
    # The failover notice is rendered by ``sign_in_required_text`` and handed
    # to every host as a finished NoticeEvent ``text`` (no ``code``); the
    # ``lop login-status`` / ``/login status`` state word is rendered by
    # ``_sign_in_required_state`` into a plain line.
    "wire.providers.reauth": (
        "Google sign-in recovery notice and login-status state words rendered "
        "in-process: providers/failover.py::sign_in_required_text (render_record) "
        "and providers/auth_cli.py::_sign_in_required_state (render_resolved); "
        "the session notice and the login-status line carry finished text, never "
        "a catalogue key"
    ),
    # Deferred rather than raising the eager total ceiling (PR #4349, merge gate
    # run 44849201008): adding mcp_ready_timeout_invalid took hi's eager total to
    # 77,924 B, 100 B past EAGER_TOTAL_MAX_BYTES (77,824 B); this namespace alone
    # is 5,603 B in hi. No client resolves one of its keys: the SDK refusals are
    # rendered in the EMBEDDING process by ``spec_refusal_text`` (active locale)
    # and raised as a one-string SessionSpecError with no code attribute, so
    # nothing a desktop/phone client loads at startup ever needs this copy.
    "wire.errors.sdk_spec": (
        "SDK specification refusals rendered in-process by session/spec.py and "
        "sdk.py through spec_refusal_text (active locale) and raised as a "
        "one-string SessionSpecError; the exception carries finished text, never "
        "a catalogue key"
    ),
    # Host status codes are diagnostics, not message identities. Keep the
    # launcher guidance out of the eager budget without changing its locale.
    "wire.errors.session_host": (
        "Session host and bootstrap refusals rendered in-process by "
        "session/runtime/launch.py; actionable carries finished text, never a catalogue key"
    ),
    # Deferred rather than raising the eager total ceiling (PR #4297, merge gate
    # run 44928980132): this namespace's 22 keys took hi's eager total to
    # 78,277 B against EAGER_TOTAL_MAX_BYTES (77,824 B); it is 3,805 B in hi.
    # No client resolves one of its keys: ``ask_question`` renders the consent
    # card in-process and the integrations tool files the finished question,
    # option labels and descriptions as plain strings (the affirm/decline labels
    # are then matched as text), so no startup surface needs this copy.
    "wire.team_integrations": (
        "Team Integrations consent-card copy rendered in-process by "
        "team_bridge/integrations.py::ask_question; the integrations tool files "
        "the finished question and option labels as plain strings, never a "
        "catalogue key"
    ),
    # The localized delete copy took hi's eager total to 78,726 B, above
    # 77,824 B. No client resolves these keys; only the host renders them.
    "wire.credential_delete": (
        "Credential deletion consent rendered in-process by secrets/approval_copy.py; "
        "the approval detail and terminal prompt carry finished text, never a catalogue key"
    ),
    # The refusal is rendered by the Python endpoint or follower, not by a
    # client catalogue lookup. Keep its bytes out of the eager boot budget.
    "wire.errors.approval": (
        "Approval review refusal rendered in-process by session/errors.py; "
        "the runtime and HTTP responses carry finished text under a machine code"
    ),
    # Local signer/gesture/challenge refusal copy is rendered by Python into
    # plain exception text; no startup client resolves these keys. Keep its
    # bytes out of the eager boot budget alongside wire.errors.approval.
    "wire.errors.approval_signing": (
        "Local signer, gesture and challenge refusals rendered in-process by "
        "session/errors.py through render_resolved; exceptions and HTTP/socket "
        "responses carry finished plain text under a machine code, never a "
        "catalogue key (deferred alongside wire.errors.approval)"
    ),
    # Deferred rather than raising the eager total ceiling (PR #5093, merge
    # gate run 48614010868): hi reached 78,269 B against 77,824 B, and this
    # namespace accounts for 1,955 B. The host renders both consent cards
    # before filing them, so no startup client needs their catalogue keys.
    "wire.hub_pull": (
        "Hub pull and Team subscription consent copy rendered in-process by "
        "hub_org/consent.py; the queued questions, option labels and descriptions "
        "carry finished strings, never catalogue keys"
    ),
}


class CatalogueNotFound(KeyError):
    """No catalogue file exists for the requested (locale, namespace)."""


class CatalogueInvalid(ValueError):
    """A catalogue file exists but is not a flat string->string JSON object."""


def catalogue_root() -> Path:
    """The directory catalogues are read from (monkeypatch point for tests)."""
    return _CATALOGUES


#: Frozen import-time reference to :func:`catalogue_root` so monkeypatching the
#: helper immediately restores per-call stat validation.
_DEFAULT_CATALOGUE_ROOT = catalogue_root


def _component(value: str, kind: str) -> str:
    if not _COMPONENT_RE.match(value):
        raise CatalogueNotFound(f"{kind} {value!r} is not a valid catalogue name")
    return value


def _file(locale: str, namespace: str, suffix: str = ".json") -> Path:
    safe_locale = _component(locale, "locale")
    safe_namespace = _component(namespace, "namespace")
    root = catalogue_root()
    resolved_root = root.resolve()
    path = (resolved_root / safe_locale / f"{safe_namespace}{suffix}").resolve()
    # Belt and braces after the grammar check: a symlinked locale directory
    # must not be able to escape the root.
    try:
        path.relative_to(resolved_root)
    except ValueError:
        raise CatalogueNotFound(f"{locale}/{namespace} escapes the catalogue root") from None
    return path


def _path(locale: str, namespace: str) -> Path:
    return _file(locale, namespace)


def locales() -> tuple[str, ...]:
    """Locales that have at least one namespace file, sorted."""
    root = catalogue_root()
    if not root.is_dir():
        return ()
    found = {
        child.name
        for child in root.iterdir()
        if child.is_dir() and any((child / f).name.endswith(".json") for f in child.iterdir())
    }
    return tuple(sorted(found))


def namespaces(locale: str) -> tuple[str, ...]:
    """Namespaces of ``locale``: its namespace files, sidecars excluded, sorted."""
    safe_locale = _component(locale, "locale")
    directory = catalogue_root() / safe_locale
    if not directory.is_dir():
        raise CatalogueNotFound(f"locale {locale!r} is not shipped")
    found = {
        entry.name[: -len(".json")]
        for entry in directory.iterdir()
        if entry.name.endswith(".json") and not entry.name.endswith(CONTEXT_SUFFIX)
    }
    return tuple(sorted(found))


def catalogue_bytes(locale: str, namespace: str) -> bytes:
    """The raw committed bytes of one catalogue file (hash input, ETag source)."""
    path = _path(locale, namespace)
    if not path.is_file():
        raise CatalogueNotFound(f"no catalogue for {locale}/{namespace}")
    return path.read_bytes()


#: Reference to the unpatched loader so :func:`load_catalogue` can bypass the
#: on-disk stat cache if a test monkeypatches ``catalogue_bytes`` directly.
_DEFAULT_CATALOGUE_BYTES = catalogue_bytes

#: Stat identity tuple for a regular non-symlink catalogue file inside a regular
#: non-symlink locale directory under ``catalogue_root()``:
#: ``(root_dev, root_ino, dir_dev, dir_ino, file_dev, file_ino, mtime_ns, size)``.
_CatalogueStamp = tuple[int, int, int, int, int, int, int, int]

#: Parsed catalogue cache keyed by ``(str(catalogue_root()), locale, namespace)``.
#: Each entry stores ``(stamp, data)``.
#:
#: Why stat-validate the logical path instead of a pure ``lru_cache``:
#: 1. ``messages.render_record`` / ``build_cli_parser`` call ``load_catalogue``
#:    thousands of times per process; re-resolving ``Path.resolve()`` and
#:    re-parsing JSON on every call burned ~35k ``lstat`` syscalls and ~4s per
#:    CLI boot.
#: 2. Tests routinely monkeypatch ``catalogues._CATALOGUES`` / ``catalogue_root``,
#:    swap a symlinked root, or rewrite/unlink/repoint fixture files inside
#:    ``tmp_path``. Validating the logical ``root`` (via ``os.stat``),
#:    ``root/<locale>`` (via ``os.lstat`` + ``S_ISDIR``), and
#:    ``root/<locale>/<namespace>.json`` (via ``os.lstat`` + ``S_ISREG``)
#:    guarantees immediate invalidation on root switches, symlinked-root swaps,
#:    in-place edits, deletions, or symlink replacements without requiring
#:    callers to flush a global cache. Symlinked locale dirs or catalogue files
#:    bypass cache storage completely and always go through :func:`_path` for
#:    fresh resolution and root-containment checks.
#: 3. Capped at ``_CATALOGUE_CACHE_MAX`` so long-lived test workers cycling
#:    through hundreds of temporary catalogue roots cannot grow unbounded.
_CATALOGUE_CACHE_MAX = 2048
_CATALOGUE_CACHE: dict[
    tuple[str, str, str], tuple[_CatalogueStamp, dict[str, str], Mapping[str, str]]
] = {}


def _is_immutable_shipped_root(root: Path) -> bool:
    """Whether ``root`` is the unpatched wheel-installed catalogue directory.

    Wheel installs under ``site-packages`` are read-only for the lifetime of a
    process, so once a regular non-symlink catalogue file has been verified and
    cached, subsequent reads skip ``_direct_catalogue_stamp``'s 3 stat/lstat
    syscalls. Overridden, monkeypatched, or editable-checkout roots keep
    per-call stat validation so hot-reload and symlink tests stay immediate.
    """
    return (
        catalogue_root is _DEFAULT_CATALOGUE_ROOT
        and root == _SHIPPED_CATALOGUES
        and "site-packages" in root.parts
    )


def _direct_catalogue_stamp(root: Path, locale_dir: Path, raw_path: Path) -> _CatalogueStamp | None:
    """Return a stat stamp if ``raw_path`` is a direct regular file under ``root``.

    ``os.stat(root)`` tracks the resolved target directory of ``root`` (so
    swapping a symlinked root such as ``current -> rel1`` to ``rel2`` or
    changing cwd for a relative root changes ``(st_dev, st_ino)``).
    ``os.lstat(locale_dir)`` and ``os.lstat(raw_path)`` refuse symlinks inside
    ``root``: any symlinked locale directory or catalogue file returns ``None``
    so :func:`load_catalogue` bypasses the cache and runs :func:`_path`'s full
    resolution and containment check every time.
    """
    try:
        root_st = os.stat(root)
        dir_st = os.lstat(locale_dir)
        file_st = os.lstat(raw_path)
    except OSError:
        return None
    if (
        not stat.S_ISDIR(root_st.st_mode)
        or not stat.S_ISDIR(dir_st.st_mode)
        or not stat.S_ISREG(file_st.st_mode)
    ):
        return None
    return (
        root_st.st_dev,
        root_st.st_ino,
        dir_st.st_dev,
        dir_st.st_ino,
        file_st.st_dev,
        file_st.st_ino,
        file_st.st_mtime_ns,
        file_st.st_size,
    )


def clear_catalogue_cache() -> None:
    """Drop all cached parsed catalogues (useful for tests or explicit reloads)."""
    _CATALOGUE_CACHE.clear()


def catalogue_sha256(locale: str, namespace: str) -> str:
    """``sha256`` hex digest of the file bytes — the ``content_sha256`` contract."""
    return hashlib.sha256(catalogue_bytes(locale, namespace)).hexdigest()


def _parse_catalogue(locale: str, namespace: str, raw: bytes) -> dict[str, str]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        # Decode/parse failures surface as THE catalogue exception the render
        # path handles. A bare ValueError here would escape `messages.render`
        # (and the resolver's probe) and break the never-raise contract a wire
        # client reads through — the runtime twin of the checker's parse gate.
        raise CatalogueInvalid(f"{locale}/{namespace}: file is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise CatalogueInvalid(f"{locale}/{namespace}: catalogue root must be an object")
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise CatalogueInvalid(
                f"{locale}/{namespace}: message {key!r} must map a string id to a string"
            )
    return data


def _load_catalogue_entry(locale: str, namespace: str) -> tuple[dict[str, str], Mapping[str, str]]:
    """Return ``(backing_dict, read_only_view)`` for one validated catalogue."""
    if catalogue_bytes is not _DEFAULT_CATALOGUE_BYTES:
        parsed = _parse_catalogue(locale, namespace, catalogue_bytes(locale, namespace))
        return parsed, MappingProxyType(parsed)

    safe_locale = _component(locale, "locale")
    safe_namespace = _component(namespace, "namespace")
    root = catalogue_root()
    cache_key = (str(root), safe_locale, safe_namespace)
    immutable = _is_immutable_shipped_root(root)
    if immutable:
        cached = _CATALOGUE_CACHE.get(cache_key)
        if cached is not None:
            return cached[1], cached[2]

    locale_dir = root / safe_locale
    raw_path = locale_dir / f"{safe_namespace}.json"
    stamp = _direct_catalogue_stamp(root, locale_dir, raw_path)
    if stamp is not None and not immutable:
        cached = _CATALOGUE_CACHE.get(cache_key)
        if cached is not None and cached[0] == stamp:
            return cached[1], cached[2]
    _CATALOGUE_CACHE.pop(cache_key, None)

    path = _path(safe_locale, safe_namespace)
    if not path.is_file():
        raise CatalogueNotFound(f"no catalogue for {locale}/{namespace}")
    data = _parse_catalogue(locale, namespace, path.read_bytes())
    view: Mapping[str, str] = MappingProxyType(data)
    if stamp is not None and _direct_catalogue_stamp(root, locale_dir, raw_path) == stamp:
        if len(_CATALOGUE_CACHE) >= _CATALOGUE_CACHE_MAX:
            _CATALOGUE_CACHE.clear()
        _CATALOGUE_CACHE[cache_key] = (stamp, data, view)
    return data, view


def _load_catalogue_view(locale: str, namespace: str) -> Mapping[str, str]:
    """Internal read-only view of one cached catalogue (no per-call ``.copy()``)."""
    return _load_catalogue_entry(locale, namespace)[1]


def load_catalogue(locale: str, namespace: str) -> dict[str, str]:
    """Parse one catalogue into a message map, validating its shape.

    A catalogue must be valid UTF-8 JSON forming an object whose values are
    all strings; anything else — a truncated or garbled file included — raises
    :class:`CatalogueInvalid` rather than handing a half-typed map to a
    renderer. The checker validates the same shape at build time, so this
    is the runtime twin of that guarantee, not the only line of defence.

    Results are cached per ``(catalogue_root, locale, namespace)`` for regular
    non-symlink catalogue files in regular non-symlink locale directories,
    validated against the logical path's ``(root, locale_dir, file)`` stat
    stamp so repeated lookups skip redundant ``Path.resolve()`` walks and JSON
    decoding while staying coherent across test monkeypatches, in-place edits,
    deletions, and symlink swaps. Unpatched wheel installs under
    ``site-packages`` skip per-hit stat revalidation after the first verified
    non-symlink load (cleared by :func:`clear_catalogue_cache`). Symlinked
    entries bypass caching and run :func:`_path` fresh. A shallow copy is
    returned so callers cannot mutate the cached map.
    """
    return _load_catalogue_entry(locale, namespace)[0].copy()


#: Reference to the unpatched loader so ``i18n.messages`` can use the zero-copy
#: :func:`_load_catalogue_view` fast path while still honouring tests that
#: monkeypatch :func:`load_catalogue`.
_DEFAULT_LOAD_CATALOGUE = load_catalogue


def wire_namespaces(locale: str) -> tuple[str, ...]:
    """The ``wire.*`` namespaces a locale carries, sorted.

    Deliberately scoped to :data:`WIRE_NAMESPACE_PREFIX`: the per-locale bundle
    serves the backend-owned set only, and the client-owned namespaces that ship
    alongside it in the same package are not this route's to serve.
    """
    return tuple(
        namespace for namespace in namespaces(locale) if namespace.startswith(WIRE_NAMESPACE_PREFIX)
    )


def wire_bundle(locale: str) -> dict[str, Any]:
    """Every ``wire.*`` namespace of one locale, ready for one client fetch.

    The eager part is the flattened message map: keys already repeat their
    namespace, so merging the files cannot collide (the checker guarantees the
    prefixes). Namespaces in :data:`DEFERRED_NAMESPACES` are described in
    ``deferred`` but their messages are omitted; a client fetches one later with
    the per-namespace route when a surface actually needs it.

    ``content_sha256`` is the bundle's cache identity: it covers the locale,
    every wire namespace's committed-file hash, and each namespace's eager or
    deferred membership. The membership term is load-bearing, not decoration:
    a client revalidates with the ETag and re-registers only on a 200 (see the
    desktop catalogue loader), so a namespace moving between the two sets must
    change the validator even though its own bytes did not. Without it, a
    namespace that became newly eager kept its old ETag, the client got a 304,
    and those messages stayed English indefinitely. It is a digest of the
    hashes and membership markers, not of a re-serialised map, keeping the same
    raw-bytes rule as the file hashes.
    """
    digest = hashlib.sha256()
    digest.update(locale.encode("utf-8") + b"\n")
    eager: dict[str, str] = {}
    eager_hashes: dict[str, str] = {}
    deferred: list[dict[str, Any]] = []
    for namespace in wire_namespaces(locale):
        sha = catalogue_sha256(locale, namespace)
        deferred_flag = namespace in DEFERRED_NAMESPACES
        digest.update(
            f"{namespace}\t{sha}\t{'deferred' if deferred_flag else 'eager'}\n".encode("utf-8")
        )
        if deferred_flag:
            deferred.append(
                {
                    "namespace": namespace,
                    "content_sha256": sha,
                    "bytes": len(catalogue_bytes(locale, namespace)),
                    "keys": len(load_catalogue(locale, namespace)),
                }
            )
            continue
        eager_hashes[namespace] = sha
        eager.update(load_catalogue(locale, namespace))
    return {
        "locale": locale,
        "messages": eager,
        "namespaces": eager_hashes,
        "deferred": deferred,
        "content_sha256": digest.hexdigest(),
    }


def context(locale: str, namespace: str) -> dict[str, dict[str, Any]]:
    """The en-only context sidecar for a namespace, or ``{}`` when absent.

    The sidecar (role/tone/maxCells/notes per key) is part of the contract for
    width-sensitive TUI strings; absent is a valid state until a slice adds it.
    """
    path = _file(locale, namespace, suffix=CONTEXT_SUFFIX)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise CatalogueInvalid(f"{locale}/{namespace} context sidecar must be an object")
    return data
