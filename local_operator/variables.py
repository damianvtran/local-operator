"""Session-visible variables behind the ``list_variables`` / ``read_variable``
tools.

The token budget is the whole point: variable VALUES are never written into
the system prompt. The agent discovers what is available through
``list_variables`` (names only) and pulls a single value on demand with
``read_variable``. That keeps large or secret values out of the rolling
context until the agent actually needs them.

Security is a hard constraint, not an afterthought. The process environment
is a credential minefield (API keys, tokens, AWS secrets), so it is NOT
exposed wholesale to an auto-approved tool. What is visible:

1. ``config_values`` — a mapping (e.g. the config's ``variables`` section)
   injected at session creation. Highest precedence.
2. A project-local ``.local-operator.env`` file in the working directory,
   parsed as ``KEY=VALUE`` lines.
3. ONLY environment variables whose name starts with the ``LOCAL_OPERATOR_``
   opt-in prefix. Anything else in the environment is invisible to the agent.

Names matching secret patterns are excluded from BOTH listing and reading,
regardless of source, so a teammate-supplied project file cannot smuggle a
credential past the denylist. The pattern targets credential KINDS
(``secret``, ``token``, ``password``/``passwd``, ``credential``,
``authorization``, ``bearer``, ``api_key``/``apikey``) plus a name that ends
in ``_key`` or is exactly ``key`` — deliberately NOT any name merely
containing "key", which is far too common in legitimate config
(``keyboard_layout``, ``monkeypatch``). Names are NFKC-normalised before
matching so a Unicode homoglyph cannot slip a credential past it.
Over-matching is the safe direction: it hides more, never less.

Redaction has TWO passes, and both matter here: the values this session KNOWS
(above) and the credential SHAPES anything may print — a DSN, a connection
string, an ``AWS_SECRET_ACCESS_KEY=`` line, a PEM block, an issuer-prefixed
token. ``VariableStore.redact`` composes them, and that one callable is what
every model-visible surface reads; see :mod:`local_operator.redaction_shapes`
for what the shape pass does and does not guarantee.

Session credentials (``/credential``, ``ask`` with ``secret=true``) are a
fourth, memory-only source that inverts that rule on purpose. The operator
hands the process a secret the agent must USE and must never READ: the name
is advertised (system-prompt block, ``credential_names``), the value is
injected into every ``bash`` environment, and ``list_variables`` /
``read_variable`` still refuse it. Nothing is written to disk and nothing
survives the session. They live in their own map so a non-secret-shaped
name (``DATABASE_URL``) cannot leak through ``read`` the way a config
override would.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# The shared credential-shape table. STDLIB-ONLY and leaf, deliberately: this
# module sits on the CLI startup path (``tests/unit/test_import_graph.py`` pins
# that) and the shape pass has to be reachable from the result path without
# dragging a session or a provider layer in behind it.
from local_operator.redaction_shapes import (
    ShapeHit,
    ShapeReport,
    current_redaction_scope,
    is_registerable_component,
    scrub_known_json_string_values,
    scrub_secrets_with_hits,
    scrub_shapes_for_arguments,
    scrub_values,
    shape_report,
)

#: Environment variables only surface to the agent when opted in with this
#: prefix. Everything else in the process env stays invisible.
ENV_ALLOW_PREFIX = "LOCAL_OPERATOR_"

#: Secret-shaped names are never listed or read, whatever their source. This
#: targets credential KINDS (secret/token/password/.../api_key), not the bare
#: token "key" which is far too common in legitimate config names. The
#: matching is deliberately loose — over-matching only hides more.
logger = logging.getLogger(__name__)

_SECRET_RE = re.compile(
    r"(?i)(secret|token|password|passwd|credential|authorization|bearer|"
    r"api[_-]?key|apikey|[_-]key$|^key([_\-.]|$))"
)


#: Where a stored session credential came from. Operator-facing only.
#: ``vault`` is a value the agent resolved from Radient Vault (``secret`` tool,
#: ``vault_resolve``): the operator did not paste it, a teammate shared it.
CredentialSource = Literal["command", "ask", "vault"]

#: Why :meth:`VariableStore.store_credential` refused to store anything.
CredentialStoreFailure = Literal["empty-key", "empty-value"]


@dataclass(frozen=True, slots=True)
class SessionCredential:
    """A credential the operator has handed this session. Carries no secret bytes."""

    key: str
    source: CredentialSource


@dataclass(frozen=True, slots=True)
class CredentialStoreResult:
    """Outcome of one :meth:`VariableStore.store_credential` call."""

    ok: bool
    credential: SessionCredential | None = None
    replaced: bool = False
    reason: CredentialStoreFailure | None = None


def normalize_credential_key(raw: str) -> str | None:
    """Collapse an operator-supplied label to env-var shape.

    ``github token``, ``github-token`` and ``GITHUB_TOKEN`` all become
    ``GITHUB_TOKEN``, so the same credential is addressable however it was
    typed. Returns ``None`` when nothing usable remains, which the caller
    reports rather than guessing a name.
    """
    pieces = [part for part in re.split(r"[^A-Za-z0-9]+", raw.strip()) if part]
    if not pieces:
        return None
    return "_".join(pieces).upper()


def describe_store_failure(reason: CredentialStoreFailure, key: str) -> str:
    """Operator-facing explanation for a refused store."""
    if reason == "empty-key":
        return f"Not a usable credential key: {key}"
    return "Nothing pasted; no credential stored."


#: Verbs are flag-shaped (``--forget``) rather than bare words so they can
#: never collide with a credential key: keys normalize to ``[A-Z0-9_]``,
#: which cannot begin with ``-``.
@dataclass(frozen=True, slots=True)
class CredentialCommand:
    """What ``/credential <args>`` asked for."""

    action: Literal["list", "store", "forget", "forget-all", "persist", "error"]
    key: str = ""
    message: str = ""


#: The operator-facing help for the command, shown on every parse error.
#:
#: The INLINE gesture leads, because it is the one an operator reaches for and
#: the one that used to fail silently: typing `/credential <secret>` fell
#: through to the `<KEY>` form with the secret as its key argument, and the
#: value landed in the transcript in plaintext. Naming the space and the
#: terminating Enter here is what makes the mode discoverable from the error an
#: operator sees when they get it wrong.
#:
#: THE TYPED ``<KEY>`` FORM IS NOT LISTED, because it can no longer be TYPED and
#: help that cannot be followed is worse than help that is missing. The space
#: after the token now always opens a masked capture, so a hand-typed key name
#: is minted as a short secret rather than reaching the prompt — measured on
#: this branch, ``/credential MYKEY`` produced ``[Credential #1, 5 chars]`` (QA
#: round 1, Q1). The form itself still EXISTS and is still parsed: a pasted
#: whole line reaches it, and it is the route a viewer session uses to hand a
#: secret to its owner. It is simply not something to advertise as typable.
#: Naming a credential yourself is what was lost; the generated ``LOP_SECRET_``
#: name in the chip is what ``--persist`` and ``--forget`` take instead.
#:
#: ONE ALIGNED COMMENT COLUMN, and a lead short enough not to wrap. The previous
#: first line was 74 cells and folded in the notice column, splitting
#: ``# masked; Enter`` from ``chips it`` and leaving the rest of the block at a
#: different indent, with the ``#`` column unaligned across three different
#: offsets (design round 1, D6).
#:
#: THE FIRST LINE IS BUDGETED FOR ITS CALLER'S PREFIX, which is what the earlier
#: attempt missed. ``format_credential_list`` prepends
#: ``No credentials stored for this session. `` (40 cells) before this string, so
#: the lead is measured against that too: ``NoticeBlock.body_budget(100)`` is 94
#: cells, leaving ~54 for line one. Measured in a rendered frame rather than
#: counted in the source — the first version of this block still wrapped at 100
#: columns because only the bare string was checked.
CREDENTIAL_USAGE = (
    "Usage: /credential <space> then the secret\n"
    "       Enter chips it, Esc cancels     # it never enters the line\n"
    "       /credential                     # list\n"
    "       /credential --persist <KEY>     # also save it long-term\n"
    "       /credential --forget <KEY>      # forget one\n"
    "       /credential --forget-all        # forget every one"
)


def parse_credential_command(args: str) -> CredentialCommand:
    """What ``/credential <args>`` asked for."""
    trimmed = args.strip()
    if not trimmed:
        return CredentialCommand("list")
    if trimmed == "--forget-all":
        return CredentialCommand("forget-all")
    if trimmed.startswith("--forget"):
        rest = trimmed[len("--forget") :].strip()
        if not rest:
            return CredentialCommand("error", message=f"Missing key. {CREDENTIAL_USAGE}")
        key = normalize_credential_key(rest)
        if key is None:
            return CredentialCommand("error", message=f"Not a usable credential key: {rest}")
        return CredentialCommand("forget", key=key)
    if trimmed.startswith("--persist"):
        # Design §5.4: the session path is unchanged and GAINS a route. The
        # credential named here stays in session memory and is additionally
        # written to the encrypted long-term store.
        rest = trimmed[len("--persist") :].strip()
        if not rest:
            return CredentialCommand("error", message=f"Missing key. {CREDENTIAL_USAGE}")
        key = normalize_credential_key(rest)
        if key is None:
            return CredentialCommand("error", message=f"Not a usable credential key: {rest}")
        return CredentialCommand("persist", key=key)
    if trimmed.startswith("-"):
        option = trimmed.split()[0]
        return CredentialCommand("error", message=f"Unknown option: {option}. {CREDENTIAL_USAGE}")
    key = normalize_credential_key(trimmed)
    if key is None:
        return CredentialCommand("error", message=f"Not a usable credential key: {trimmed}")
    return CredentialCommand("store", key=key)


#: Provenance is the one thing the listing reports, so every source is mapped
#: explicitly with no catch-all: a Vault value once fell into an ``else`` arm and
#: was shown as something the operator had pasted. A new source added to
#: :data:`CredentialSource` without a label fails loudly here, not silently.
_CREDENTIAL_SOURCE_LABEL: dict[str, str] = {
    "command": "/credential",
    "ask": "ask",
    "vault": "Radient Vault",
}


def credential_source_from_wire(raw: object) -> CredentialSource:
    """A source string read off the remote-viewer wire, as the typed Literal.

    Every source with a label is carried as itself; only an unrecognised value
    falls back to ``"command"`` (the row exists either way).
    """

    text = str(raw or "")
    if text == "ask":
        return "ask"
    if text == "vault":
        return "vault"
    return "command"


def format_credential_list(credentials: list[SessionCredential]) -> str:
    """Operator-facing listing. Names and sources only — never values."""
    if not credentials:
        return f"No credentials stored for this session. {CREDENTIAL_USAGE}"
    width = max(len(item.key) for item in credentials)
    rows = [
        f"  {item.key.ljust(width)}  from {_CREDENTIAL_SOURCE_LABEL[item.source]}"
        for item in credentials
    ]
    return "\n".join(
        [
            f"Session credentials ({len(credentials)}) — held in memory for this session only:",
            *rows,
            "Injected into every bash command as environment variables. "
            "The agent cannot read the values.",
        ]
    )


def format_credential_forget(removed: bool, key: str) -> str:
    if removed:
        return f"Forgot {key}. The agent can no longer use it in this session."
    return f"No credential named {key}."


def format_credential_forget_all(count: int) -> str:
    if count == 0:
        return "No credentials stored for this session."
    noun = "credential" if count == 1 else "credentials"
    return f"Forgot {count} {noun}."


def redact_secret_values(text: str, secrets: Mapping[str, str] | Sequence[str]) -> str:
    """Replace every known secret byte-string in ``text`` with ``[redacted]``.

    Longest first so a value that is a prefix of another cannot leave a tail
    behind, and in every SPELLING the value may be printed in
    (:func:`~local_operator.redaction_shapes.credential_forms`) rather than only
    verbatim. Empty strings are skipped: replacing nothing with a marker would
    insert ``[redacted]`` between every character.

    The loop itself lives in :func:`~local_operator.redaction_shapes.scrub_values`
    and this delegates to it rather than repeating it. Two copies of a mask policy
    is how they drift — the copy that misses a spelling is the one that leaks — and
    the surfaces here (MCP diagnostics) and there (the composed result pass, the
    eval ledger) are all hiding the same values.
    """
    values = list(secrets.values()) if isinstance(secrets, Mapping) else list(secrets)
    return scrub_values(text, values)


def _is_secret(name: str) -> bool:
    """True when a name looks like a credential and must stay invisible.

    The name is NFKC-normalised first, which folds COMPATIBILITY codepoints:
    fullwidth ``ＡＰＩ_ＫＥＹ`` and mathematical-bold ``𝐀𝐏𝐈_𝐊𝐄𝐘`` both become
    ``API_KEY``. Without it those read as different strings to the regex while
    still naming the same variable, which is a silent exfiltration path through
    a teammate-supplied project file.

    NFKC does NOT fold cross-script confusables — Cyrillic ``а`` in
    ``pаssword`` survives — so this narrows the gap rather than closing it.
    That is acceptable because the denylist is defence in depth, not the
    control: the ``LOCAL_OPERATOR_`` opt-in prefix is what actually keeps the
    process environment invisible, and a name has to be deliberately opted in
    before the denylist is ever consulted.
    """
    return bool(_SECRET_RE.search(unicodedata.normalize("NFKC", name)))


#: Markers a render site wraps around an IDENTIFIER it is about to print (LOH-28).
#: Private-use code points, so ordinary text does not contain them; the redaction
#: pass replaces a marked span with a placeholder before either scrubber runs and
#: puts the identifier back afterwards. The span is scoped to the bytes the
#: renderer marks — never a session-wide set — so a project key named ``token``
#: cannot exempt a later ``token: <secret>`` line.
IDENTIFIER_SPAN_OPEN = "\ue000"
IDENTIFIER_SPAN_CLOSE = "\ue001"

#: The range span placeholders are drawn from: one character per span, below every
#: shape rule's value floor (4), so a placeholder is never credential-shaped on its
#: own. A mask that swallows one keeps the run masked; the identifier is not
#: partially restored.
_IDENTIFIER_PLACEHOLDER_FIRST = 0xF000
_IDENTIFIER_PLACEHOLDER_LAST = 0xF8FF
_IDENTIFIER_PLACEHOLDER_SPAN = _IDENTIFIER_PLACEHOLDER_LAST - _IDENTIFIER_PLACEHOLDER_FIRST + 1

#: The visible replacement for marker/placeholder code points found in
#: user-controlled text. U+FFFD, not deletion: one-for-one keeps a name from
#: being silently joined to its neighbours, and the reader can see something
#: was removed without seeing what it was.
_IDENTIFIER_NEUTRAL = "\ufffd"


def _is_identifier_control(char: str) -> bool:
    """Whether ``char`` is one of the span/placeholder code points."""
    code = ord(char)
    return (
        char == IDENTIFIER_SPAN_OPEN
        or char == IDENTIFIER_SPAN_CLOSE
        or _IDENTIFIER_PLACEHOLDER_FIRST <= code <= _IDENTIFIER_PLACEHOLDER_LAST
    )


#: Exactly the break set ``str.splitlines`` uses, and therefore the set
#: ``SpillStore`` numbers lines by. Position tracking MUST agree with it: a
#: lone ``\r``/form-feed/``\u2028`` counted as content shifts every later
#: spill range one line early, and a range landing on an aligned credential
#: would exempt it (R4-1).
_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"


def _strip_line_ending(part: str) -> tuple[str, str]:
    """``(body, ending)`` for one ``splitlines(keepends=True)`` part."""
    if part.endswith("\r\n"):
        return part[:-2], "\r\n"
    if part and part[-1] in _LINE_BREAKS:
        return part[:-1], part[-1]
    return part, ""


def _neutralize_identifier_chars(text: str) -> str:
    """Replace marker/placeholder code points in user-controlled text with U+FFFD."""
    if not any(_is_identifier_control(char) for char in text):
        return text
    return "".join(_IDENTIFIER_NEUTRAL if _is_identifier_control(char) else char for char in text)


def _next_identifier_placeholder(taken: set[str], start: int) -> str | None:
    """The next free placeholder at or after ``start``, wrapping in its range."""
    for offset in range(_IDENTIFIER_PLACEHOLDER_SPAN):
        code = _IDENTIFIER_PLACEHOLDER_FIRST + (
            (start - _IDENTIFIER_PLACEHOLDER_FIRST + offset) % _IDENTIFIER_PLACEHOLDER_SPAN
        )
        candidate = chr(code)
        if candidate not in taken:
            return candidate
    return None


class VariableStore:
    """Named, lazily-read, denylist-filtered variables for one session."""

    def __init__(
        self,
        cwd: str | None = None,
        config_values: Mapping[str, str] | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        # ``env`` is overridable for tests; defaults to the real process env,
        # resolved lazily so values are read at call time, never frozen.
        self._env = env
        self._config_values = dict(config_values or {})
        self._cwd = cwd or os.getcwd()
        # PER STORE, never class-level: a mutable default in the class body is shared by
        # every VariableStore in the process (`.add()` cannot create an instance
        # attribute), so one session's registered credentials were scanned in another's
        # results and the 64-value cap ran out process-wide — containment silently
        # stopping for every session, with the warning logged once on nobody's behalf.
        # Two consequences surfaced it: a red CI shard where an earlier test had filled
        # the shared set, and the cross-session coupling the design note forbids.
        self._shape_registrations: set[str] = set()
        self._shape_registration_cap_logged = False
        # Insertion-ordered so the prompt block and ``/credential`` listing
        # agree. Values live only here: never serialized, never listed, never
        # returned by ``get``/``read``.
        self._credentials: dict[str, str] = {}
        self._credential_meta: dict[str, SessionCredential] = {}
        # Values to SCRUB but never to inject or advertise (design §6). A
        # long-term secret a child fetched through the broker lands here so
        # `redact` catches it in that child's output, while `credential_env`
        # and `credential_names` stay untouched — registering a value for
        # scrubbing must never make it readable or injectable, which is why
        # this is a separate set rather than another entry in `_credentials`.
        self._redactions: set[str] = set()
        # Short-lived values have independent OWNERS, unlike the value-keyed set
        # above. Releasing one owner must neither unregister a parallel owner's
        # identical value nor remove a pre-existing broker registration.
        self._scoped_redactions: dict[str, str] = {}
        # PER-SESSION span authority (LOH-28). A static OPEN/CLOSE pair is
        # forgeable: a tool result or a prompt could print the bare markers
        # around a credential and suppress its mask. The render prefix carries
        # this token, so only spans this store minted are exempt; anything else
        # is neutralized and redacts normally. Random per store, never derived
        # from input, and stripped before a spill file or model result is
        # written (see strip_identifier_spans).
        self._span_token = secrets.token_hex(16)

    # -- sources -----------------------------------------------------------
    def _project_file(self) -> dict[str, str]:
        """Parse ``.local-operator.env`` from the working directory."""
        path = Path(self._cwd) / ".local-operator.env"
        out: dict[str, str] = {}
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return out
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip().strip('"').strip("'")
        return out

    def _live_env(self) -> Mapping[str, str]:
        return self._env if self._env is not None else os.environ

    def _env_visible(self) -> dict[str, str]:
        """Only opted-in (``LOCAL_OPERATOR_*``), non-secret env variables."""
        return {
            k: v
            for k, v in self._live_env().items()
            if k.startswith(ENV_ALLOW_PREFIX) and not _is_secret(k)
        }

    # -- public API --------------------------------------------------------
    def names(self) -> list[str]:
        """All non-secret variable names, sorted, deduplicated (no values)."""
        names = set(self._config_values)
        names.update(self._project_file())
        names.update(self._env_visible())
        return sorted(n for n in names if not _is_secret(n))

    def get(self, name: str) -> str | None:
        """Resolve ``name`` live; None when unknown or secret-shaped.

        Precedence: config > project file > opted-in env. A secret-shaped
        name is never resolved regardless of source.
        """
        if not name or _is_secret(name):
            return None
        if name in self._config_values:
            return str(self._config_values[name])
        project = self._project_file()
        if name in project:
            return project[name]
        if name.startswith(ENV_ALLOW_PREFIX):
            return self._live_env().get(name)
        return None

    def read(self, name: str) -> str:
        """Read a variable, or raise ``KeyError`` when unknown/denied."""
        value = self.get(name)
        if value is None:
            raise KeyError(name)
        return value

    # -- session credentials -----------------------------------------------
    def store_credential(
        self,
        raw_key: str,
        value: str,
        source: CredentialSource = "command",
        *,
        trim: bool = True,
    ) -> CredentialStoreResult:
        """Capture a secret under ``raw_key`` for this session only.

        The value is trimmed because a paste routinely carries a trailing
        newline, and a credential with stray whitespace fails authentication
        in a way that is invisible to everyone involved. Empty after trim is
        a refusal, not a stored blank: a blank env var is how a tool silently
        falls back to some other credential the operator did not intend.

        ``trim=False`` is for a value that did NOT come from a paste: a Radient
        Vault item is stored byte for byte by whoever shared it, and its leading
        or trailing bytes can be meaningful (a PEM's final newline), so silently
        stripping one would hand the agent a different credential than the one
        shared. A whitespace-only value is still refused. The stripped core is
        also registered for scrubbing, so output that prints the value without
        its trailing newline is masked too.
        """
        key = normalize_credential_key(raw_key)
        if key is None:
            return CredentialStoreResult(ok=False, reason="empty-key")
        trimmed = value.strip()
        if not trimmed:
            return CredentialStoreResult(ok=False, reason="empty-value")
        replaced = key in self._credentials
        if not trim and trimmed != value:
            self.register_redaction(trimmed)
        self._credentials[key] = trimmed if trim else value
        meta = SessionCredential(key=key, source=source)
        self._credential_meta[key] = meta
        return CredentialStoreResult(ok=True, credential=meta, replaced=replaced)

    def forget_credential(self, raw_key: str, *, expected: SessionCredential | None = None) -> bool:
        """Drop a session credential, optionally only the instance shown for approval."""
        key = normalize_credential_key(raw_key)
        if key is None or key not in self._credentials:
            return False
        # Every capture installs a new metadata object, even for the same name
        # and source. Identity, not equality, detects a replacement during consent.
        if expected is not None and self._credential_meta[key] is not expected:
            return False
        del self._credentials[key]
        self._credential_meta.pop(key, None)
        return True

    def clear_credentials(self) -> int:
        """Drop every session credential. Returns how many were stored."""
        count = len(self._credentials)
        self._credentials.clear()
        self._credential_meta.clear()
        return count

    def credential_names(self) -> list[str]:
        """Stored credential keys, in insertion order. Never values."""
        return list(self._credentials)

    def list_credentials(self) -> list[SessionCredential]:
        """Operator-facing metadata for every stored credential."""
        return [self._credential_meta[key] for key in self._credentials]

    def credential_env(self) -> dict[str, str]:
        """A copy of the credential map for injecting into a child process.

        A copy, not a view: the caller mutates the process env it is building,
        and must not be able to write back into this store.
        """
        return dict(self._credentials)

    def register_redaction(self, value: str) -> bool:
        """Scrub ``value`` from future output without storing it as a credential.

        The §6 sink for broker retrievals: a value a CHILD fetched (via
        ``$(lop secret get X)``) never passes through this process, so the
        session is told about it out of band and records it here before the
        child is allowed to produce any output. Returns whether it was newly
        registered.
        """
        trimmed = value.strip()
        if not trimmed:
            return False
        if trimmed in self._redactions:
            return False
        self._redactions.add(trimmed)
        return True

    def acquire_scoped_redaction(self, value: str) -> str:
        """Register one owned, memory-only redaction lease.

        The opaque token is the only ownership handle. It is never derived from
        the value, and releasing it is idempotent so run cleanup can be
        unconditional without disturbing another lease or a long-term registration.
        """
        if not isinstance(value, str) or not value:
            raise ValueError("Scoped redaction value must be a non-empty string.")
        token = secrets.token_urlsafe(24)
        while token in self._scoped_redactions:
            token = secrets.token_urlsafe(24)
        self._scoped_redactions[token] = value
        return token

    def release_scoped_redaction(self, token: str) -> bool:
        """Release only the caller's lease; return whether it was still live."""
        return self._scoped_redactions.pop(token, None) is not None

    def redaction_values(self) -> list[str]:
        """Every value to scrub: session credentials plus §6 registrations.

        Values only, never names — the caller is a filter, not a reader.
        """
        return [
            *self._credentials.values(),
            *self._redactions,
            *self._scoped_redactions.values(),
        ]

    def redact_arguments(self, text: str) -> str:
        """``LoopConfig.redact_tool_arguments``: mask credentials typed into CODE.

        Tool-call arguments are the program the harness executes and the model reads
        back from its own replayed history, so the two heuristics that are fine on a
        tool RESULT — a name-driven assignment guess, and registering whatever it
        matched — are wrong here. Session 6ccea512c372 showed the whole chain: a
        Python keyword masked as an assignment value in a ``bash`` call, the masked
        call replayed, the model writing new cells from that copy, and the cells
        dying with ``NameError: name 'redacted' is not defined``.

        So the passes are, in order:

        1. the EXACT-value pass over what the session already knows
           (:meth:`redaction_values`) — a credential typed into a command is still
           contained, byte for byte, whatever its shape;
        2. :func:`scrub_shapes_for_arguments` — the shape table with a value-level
           confidence floor, which keeps the spelling-evidence rules (DSN, bearer,
           PEM, vendor prefixes) and releases keywords, identifier-shaped names and
           bare lowercase words;
        3. :func:`scrub_known_json_string_values` on the copy that survives — the
           JSON-escape spelling of a known value (a short value carried inside a
           ``write`` body's JSON text is exactly the case this exists for), in the
           same order :meth:`redact_with_report` uses: shape judgement first, decode
           only the surviving published copy.

        Shape hits are deliberately NOT registered: a value found in code is the
        least trustworthy evidence in the session, and promoting one is what made
        the incident outlive its line. A real credential reaching this path is
        reported by the RESULT pass when its output is read — where the evidence
        actually is.
        """
        values = self.redaction_values()
        scrubbed = scrub_shapes_for_arguments(scrub_values(text, values))
        return scrub_known_json_string_values(scrubbed, values)

    def identifier_span(self, value: str) -> str:
        """Wrap ``value`` in the markers that make it a redaction-exempt span.

        WHY A SPAN RATHER THAN A REGISTERED VALUE: a render site knows which
        bytes it is printing as an IDENTIFIER, but a session-wide value set
        answers "is this string a name?" for every later result too — so a
        project key named ``token`` exempted the word everywhere, and an
        unrelated ``token: <secret>`` line came back unmasked. A span is scoped
        to the exact occurrence the renderer marked.

        A marker or placeholder character INSIDE ``value`` is user-controlled
        and is neutralized to U+FFFD here, so an identifier can never smuggle a
        live placeholder or an early close into the span protocol. The
        per-session TOKEN after OPEN is what makes the prefix unforgeable: a
        bare ``OPEN ... CLOSE`` pair in any other text is not a span and its
        content redacts normally. The token is minted from ``secrets`` per
        store and the placeholder start per render; neither is derived from
        input. Restoration removes the token from every result, and
        :meth:`strip_identifier_spans` removes it from a spill, so it never
        reaches a model-visible result or a spill file.
        """
        if not value:
            return value
        return (
            IDENTIFIER_SPAN_OPEN
            + self._span_token
            + ":"
            + _neutralize_identifier_chars(value)
            + IDENTIFIER_SPAN_CLOSE
        )

    def _truncated_prefix_bytes(self, text: str, index: int) -> int:
        """Bytes after an OPEN that belong to this store's (truncated) prefix.

        A row truncator can cut inside the per-session token, leaving
        ``OPEN + token[:n]`` with no colon or close. Those bytes are a
        fragment of the span protocol, not content: neutralizing only the
        OPEN would print part of the session token into a model-visible
        result. Forged OPENs with an unrelated tail match nothing here.
        """
        rest = text[index + 1 :]
        matched = 0
        for length in range(1, len(self._span_token) + 1):
            if rest.startswith(self._span_token[:length]):
                matched = length
            else:
                break
        if matched and rest[matched : matched + 1] == ":":
            matched += 1
        return matched

    def _extract_identifier_spans(self, text: str) -> tuple[str, dict[str, str]]:
        """Replace marked identifier spans with per-call random placeholders.

        Runs BEFORE both redaction passes. Markers are private-use code points
        only a render site inserts; any OTHER marker/placeholder code point in
        the text is user-controlled and is neutralized in the same walk, so it
        can never be confused with a placeholder this call created.

        Placeholders are drawn from one range at a PER-CALL random start
        (``secrets``), one character per span, and are absent from the text.
        An output that happens to contain a placeholder-shaped character
        therefore cannot collide with — or be restored as — an identifier this
        pass did not create. A placeholder that a mask swallows is not restored.

        FORGERY: an OPEN is a span only when the text at that offset carries
        THIS store's ``OPEN + token + ":"`` prefix. A static or wrong-token
        pair is not a span: the OPEN is neutralized, the content stays ordinary
        text, and any credential inside it masks normally. An own-token prefix
        with no following CLOSE is likewise neutralized whole rather than
        treated as an exemption.

        BOUNDARY OVERLAP (review R2-1 / QA Q2-2): spans are NOT extracted when
        their ``[content_start, close)`` interval overlaps ANY occurrence of a
        KNOWN secret in the LOGICAL text (span contents inlined). Measuring the
        raw text misses a secret split by the marker prefix — ``vorn-`` before
        the OPEN and ``kell-tarn`` inside the span is one printed value. The
        interval check catches exact, prefix, suffix and partial boundary
        overlaps, so the exact-value pass can still mask the secret whole.
        """
        if IDENTIFIER_SPAN_OPEN not in text:
            return text, {}
        known_secrets = self.redaction_values()
        prefix = IDENTIFIER_SPAN_OPEN + self._span_token + ":"
        # PASS 1: find own spans and build the LOGICAL text (span contents
        # inlined). Secret overlap must be measured here, not on the raw text:
        # a marker prefix between ``vorn-`` and ``kell-tarn`` hides the secret
        # from ``str.find`` even though the renderer printed it as one value.
        #
        # SEGMENTS, not characters: ``find(OPEN)`` walks span to span and each
        # raw run between markers is appended once. The first cut built a
        # 3-tuple per character (1 MB -> 21 s and 93 MB, 4 MB -> 70 s and
        # 376 MB); the structure is O(spans) pieces now.
        pieces: list[tuple[str, str, int]] = []
        unmarked_parts: list[str] = []
        regions: list[tuple[int, int]] = []
        logical_len = 0
        index = 0
        length = len(text)
        while True:
            start = text.find(IDENTIFIER_SPAN_OPEN, index)
            if start < 0:
                if index < length:
                    segment = text[index:]
                    pieces.append(("raw", segment, -1))
                    unmarked_parts.append(segment)
                    logical_len += len(segment)
                break
            if start > index:
                segment = text[index:start]
                pieces.append(("raw", segment, -1))
                unmarked_parts.append(segment)
                logical_len += len(segment)
            if not text.startswith(prefix, start):
                consumed = 1 + self._truncated_prefix_bytes(text, start)
                neutral = _IDENTIFIER_NEUTRAL * consumed
                pieces.append(("raw", neutral, -1))
                unmarked_parts.append(neutral)
                logical_len += consumed
                index = start + consumed
                continue
            content_start = start + len(prefix)
            close = text.find(IDENTIFIER_SPAN_CLOSE, content_start)
            if close < 0:
                neutral = _IDENTIFIER_NEUTRAL * len(prefix)
                pieces.append(("raw", neutral, -1))
                unmarked_parts.append(neutral)
                logical_len += len(neutral)
                index = content_start
                continue
            content = text[content_start:close]
            regions.append((logical_len, logical_len + len(content)))
            pieces.append(("span", content, len(regions) - 1))
            unmarked_parts.append(content)
            logical_len += len(content)
            index = close + 1

        unmarked = "".join(unmarked_parts)
        secret_intervals: list[tuple[int, int]] = []
        for secret in known_secrets:
            if not secret:
                continue
            found = unmarked.find(secret)
            while found != -1:
                secret_intervals.append((found, found + len(secret)))
                found = unmarked.find(secret, found + 1)
        overlapping = [
            any(
                region_start < interval_end and interval_start < region_end
                for interval_start, interval_end in secret_intervals
            )
            for region_start, region_end in regions
        ]

        # PASS 2: placeholders for spans clear of every known secret; content
        # alone for a span whose logical interval overlaps one (the exact-value
        # pass then masks the secret whole).
        spans: dict[str, str] = {}
        parts: list[str] = []
        taken: set[str] = set(text)
        cursor = _IDENTIFIER_PLACEHOLDER_FIRST + secrets.randbelow(_IDENTIFIER_PLACEHOLDER_SPAN)
        for kind, value, span_index in pieces:
            if kind == "raw":
                parts.append(_neutralize_identifier_chars(value))
                continue
            content = _neutralize_identifier_chars(value)
            if overlapping[span_index]:
                parts.append(content)
                continue
            placeholder = _next_identifier_placeholder(taken, cursor)
            if placeholder is None:
                parts.append(content)
            else:
                taken.add(placeholder)
                spans[placeholder] = content
                parts.append(placeholder)
                cursor = ord(placeholder) + 1
        return "".join(parts), spans

    def _restore_identifier_spans(self, text: str, spans: Mapping[str, str]) -> str:
        """Put surviving identifiers back and neutralize any stray markers.

        Only the exact placeholder characters this call created are restored,
        and only where they survived both passes: a mask that swallowed one
        leaves the whole run masked (all-or-none), and a placeholder-shaped
        byte in the input was neutralized before the passes — so nothing here
        can restore an identifier the pass did not create. Any marker left in
        the output (a malformed pair, or a fast-path lone close) is neutralized
        so it never reaches the model.
        """
        for placeholder, identifier in spans.items():
            if placeholder in text:
                text = text.replace(placeholder, identifier)
        return _neutralize_identifier_chars(text)

    def strip_identifier_spans(self, text: str) -> str:
        """Remove this session's span markers from a persisted/streamed copy.

        THE TOKEN NEVER OUTLIVES THE RESULT IT PROTECTED. A marked value exists
        only between the render site and the redaction pass; a spill file keeps
        the full output, so it must not keep a token that could be lifted and
        replayed (even though a token from another result cannot authenticate a
        span in this one, there is no reason to store it). Own spans are
        replaced by their content; any marker or placeholder byte left over is
        neutralized. A span minted by ANOTHER store is not ours: its markers are
        neutralized and its token is treated as ordinary text, never as an
        authority.
        """
        return self.strip_identifier_spans_with_ranges(text)[0]

    def strip_identifier_spans_with_ranges(
        self, text: str
    ) -> tuple[str, list[tuple[int, int, int]]]:
        """``(plain, [(line, start, end), ...])`` for a persisted copy.

        Ranges are how a spill read-back re-protects an identifier WITHOUT a
        marker or token on disk: the sidecar keeps only integer positions in
        the plain text, and the reading store mints its own span around those
        substrings before the read result is redacted (LOH-28 R3-2). Line is
        1-based; start/end are character offsets within that line. A span that
        crosses a newline yields one range per line, because read-back serves
        whole lines.
        """
        if not text:
            return text, []
        prefix = IDENTIFIER_SPAN_OPEN + self._span_token + ":"
        parts: list[str] = []
        ranges: list[tuple[int, int, int]] = []
        line = 1
        column = 0

        def advance(value: str) -> None:
            nonlocal line, column
            if not value:
                return
            breaks = 0
            tail = ""
            for part in value.splitlines(keepends=True):
                body, ending = _strip_line_ending(part)
                if ending:
                    breaks += 1
                    tail = ""
                else:
                    tail = body
            if breaks:
                line += breaks
                column = len(tail)
            else:
                column += len(value)

        def append_raw(value: str) -> None:
            neutral = _neutralize_identifier_chars(value)
            parts.append(neutral)
            advance(neutral)

        def append_span(content: str) -> None:
            nonlocal line, column
            parts.append(content)
            for part in content.splitlines(keepends=True):
                body, ending = _strip_line_ending(part)
                if body:
                    ranges.append((line, column, column + len(body)))
                if ending:
                    line += 1
                    column = 0
                else:
                    column += len(body)

        index = 0
        length = len(text)
        while True:
            start = text.find(IDENTIFIER_SPAN_OPEN, index)
            if start < 0:
                if index < length:
                    append_raw(text[index:])
                break
            if start > index:
                append_raw(text[index:start])
            if not text.startswith(prefix, start):
                consumed = 1 + self._truncated_prefix_bytes(text, start)
                append_raw(_IDENTIFIER_NEUTRAL * consumed)
                index = start + consumed
                continue
            content_start = start + len(prefix)
            close = text.find(IDENTIFIER_SPAN_CLOSE, content_start)
            if close < 0:
                append_raw(_IDENTIFIER_NEUTRAL * len(prefix))
                index = content_start
                continue
            append_span(text[content_start:close])
            index = close + 1
        return "".join(parts), ranges

    def unregister_redaction(self, value: str) -> bool:
        """Stop scrubbing a §6 registration; returns whether anything was dropped.

        The counterpart :meth:`register_redaction` needs. Without it the redaction
        set can only GROW, so a registration outlives its reason and any test (or
        short-lived resolver) that made one leaves the process scrubbing that value
        for everything that runs afterwards — measured as one store test's
        three-character value rewriting an unrelated provider warning in a later
        test of the same worker (agent review R-1 / QA Q1).

        Only §6 registrations are droppable: a value held in ``_credentials`` is a
        credential for as long as the session holds it, so dropping it from the
        scrub list is not reachable here.
        """
        trimmed = value.strip()
        if not trimmed:
            return False
        # ``discard`` returns None, so the membership has to be read before the
        # removal for the return value to mean what the docstring says.
        dropped = trimmed in self._redactions
        self._redactions.discard(trimmed)
        return dropped

    def redact(self, text: str) -> str:
        """Remove every known credential, then every credential SHAPE, from ``text``.

        **The ONE callable that makes coverage universal.** This is what
        ``session/session.py`` hands to the harness loop as
        ``redact_tool_result``, and what ``tools/builtin._redact_tool_text``
        reads for the live surfaces that run before a result exists (the bash
        stream, a background job's peek buffer, the abort receipt). Widening it
        here is therefore what covers every agent, subagent, fork, exec and
        headless run at once — a per-surface scrubber is one a new surface can
        forget, which is exactly how a credential printed by ``kubectl exec …
        env`` reached a transcript in full.

        Two passes, in this order:

        1. values the session KNOWS — session credentials and registered
           redactions (:meth:`redaction_values`), replaced byte-for-byte;
        2. credential SHAPES (:mod:`local_operator.redaction_shapes`) — a
           credential recognised by how it is SPELLED, which is the only thing
           that can catch a secret this session was never told. A remote host's
           environment is precisely that set.

        Values the shape pass MATCHES are registered back into (1) —
        :meth:`_register_shape_hits` — so the same secret is contained for the
        rest of the session even in a later form the table does not know.

        Declared DISPLAY identifiers are protected by MARKED SPANS
        (:meth:`identifier_span`): a render site wraps the exact bytes it prints,
        the span becomes a placeholder before both passes, and the identifier is
        restored after them. The exemption is scoped to that occurrence, so it
        cannot release the same word in a later result — see
        :meth:`_extract_identifier_spans` for the threat model.

        WHAT THIS STILL DOES NOT GUARANTEE: an opaque value with none of the
        table's spellings around it (a bare tenant id, a pasted fragment, a
        secret whose name the table does not recognise) passes through. That
        residual is stated in the shapes module rather than implied away here.
        """
        scrubbed, _ = self.redact_with_hits(text)
        return scrubbed

    def redact_with_report(self, text: str) -> tuple[str, ShapeReport]:
        """:meth:`redact`, plus the CLASSIFICATION of everything the shape pass found.

        The richer sibling of :meth:`redact_with_hits`, and the reason it exists:
        the session's incident path has to say whether the value reached the
        model's context or was contained before it, and a bare list of labels
        cannot express that — it names the shapes whose mask was whole, which is
        precisely the CONTAINED set, while the compromise is the hit that left
        readable material behind. Two views of one pass, so they cannot disagree:
        the notice's wording comes from ``labels``, its severity from
        ``reached_model``.

        Labels only, never values: the caller of this is the session's incident
        path, which puts what happened in the transcript, and a notice that
        carried the credential would be the leak it exists to report.

        Values are registered for containment here rather than by the caller, so
        every path that masks ALSO CONTAINS, in-tree: this one, the live-text path
        that never sees this return value, and the bash pipe filter, which masks
        before a result exists and therefore registers through
        :meth:`register_shape_hits_for_containment` instead (it is handed text that
        is already masked, so it could never match the credential here). A store
        outside this tree that offers only the labels-only view keeps whatever
        behaviour it has — ``tools/builtin._redact_tool_text`` reads that view as
        the ESCALATED case, and says why in place.

        Declared identifiers ride through untouched: a render site marks them
        (:meth:`identifier_span`), they are replaced by private-use placeholders
        before either pass, and restored after both. The markers are scoped to
        the exact occurrence, so an identifier named ``token`` cannot exempt a
        later ``token: <secret>`` line; a mask that swallows a placeholder keeps
        the whole run masked (see :meth:`_extract_identifier_spans`).
        """
        protected, spans = self._extract_identifier_spans(text)
        values = self.redaction_values()
        # See ``redaction_shapes.RedactionScope``: a details COPY masks in place
        # without registering, and an identifier-shaped details string gets the
        # exact values only.
        scope = current_redaction_scope()
        if scope == "values":
            scrubbed = scrub_values(protected, values)
            scrubbed = scrub_known_json_string_values(scrubbed, values)
            return self._restore_identifier_spans(scrubbed, spans), ShapeReport()
        scrubbed, hits = scrub_secrets_with_hits(protected, values)
        if hits and scope == "full":
            self._register_shape_hits(hits)
        # The original shape judgement must run FIRST: a short known value can
        # occur inside an unknown credential, and pre-masking it would break the
        # shape that contains the rest. Decode only the surviving published copy.
        scrubbed = scrub_known_json_string_values(scrubbed, self.redaction_values())
        scrubbed = self._restore_identifier_spans(scrubbed, spans)
        if not hits:
            return scrubbed, ShapeReport()
        # Containment takes EVERY hit (above, unconditionally); the REPORT takes
        # only the complete ones as nameable labels, plus the exposure flag that
        # separates "masked whole" from "part of it is in the model's context".
        # ``shape_report`` is the one place that judgement is made, so this view
        # and the escalated one can never disagree about what fired.
        return scrubbed, shape_report(hits)

    def redact_with_hits(self, text: str) -> tuple[str, list[str]]:
        """:meth:`redact`, plus the LABELS of the shapes that were contained whole.

        The narrower view, kept for the surfaces that only need to name what was
        masked — and for a store whose caller is older than
        :meth:`redact_with_report`. A caller that has to classify the hit reads
        that one instead: this list is exactly the contained set, so treating it
        as "what was found" would silently drop the compromise case.
        """
        scrubbed, report = self.redact_with_report(text)
        return scrubbed, list(report.labels)

    #: How many DETECTED components one session may register. A bound, not a
    #: budget: every registration is a value the exact-value pass scans for in
    #: every later result of the session, so an unbounded set is a per-result cost
    #: that grows with the session's age. On reaching it, detections keep being
    #: counted and noticed — the ticket still fires — and only the CONTAINMENT
    #: stops. Counted in registered values, not matches: a URI contributes two.
    MAX_DETECTED_REGISTRATIONS = 64

    def _register_shape_hits(self, hits: Sequence[ShapeHit]) -> None:
        """Register each matched credential as a value to scrub, for this session.

        Containment rather than tidy bookkeeping: the shape pass catches a
        DSN's password once, and the SAME secret can reappear later in a form
        the table has no rule for (quoted alone, concatenated into another
        command's line). Registering it means the exact-value pass — which runs
        first on every later result — catches that too.

        Only §6 registrations are written, the same sink the broker uses, so a
        matched value never becomes injectable into a child's environment or
        readable by ``read_variable``: registering a value for SCRUBBING must
        never make it readable, which is the distinction ``_credentials`` and
        ``_redactions`` draw. The floor is the shapes module's — a matched value
        shorter than that is not registered, because a short value registered
        process-wide rewrites ordinary text (the measured failure on
        ``mcp.redaction``'s three-character value).
        """
        for hit in hits:
            # The FLOOR and the placeholder rule govern REGISTRATION only; the hit
            # itself is recorded for every mask (see ``_run_shapes``), so a short
            # credential still produces its notice. The hit's LABEL goes in: it is
            # what distinguishes a value a spelling-evidence rule recognised from one
            # a name-driven rule guessed at, and only the latter may be refused for
            # being spelled like an identifier. Its assignment CONTEXT goes in too: a match
            # whose own prefix carries an ``=`` operator is a token being typed and
            # stays contained, where a ``secret:`` label is a reference to an object
            # name.
            if not is_registerable_component(hit.value, label=hit.label, assigned=hit.assigned):
                continue
            if hit.value in self._shape_registrations:
                continue
            if len(self._shape_registrations) >= self.MAX_DETECTED_REGISTRATIONS:
                if not self._shape_registration_cap_logged:
                    self._shape_registration_cap_logged = True
                    logger.warning(
                        "shape registration cap reached (%d values); detections keep "
                        "being counted and noticed, containment stops here",
                        self.MAX_DETECTED_REGISTRATIONS,
                    )
                continue
            self._shape_registrations.add(hit.value)
            self.register_redaction(hit.value)

    def register_shape_hits_for_containment(self, hits: Sequence[ShapeHit]) -> None:
        """Contain hits a masking layer has ALREADY removed from the bytes.

        The entry point for the one masking surface that does not hand this store
        any text: the bash pipe filter masks a running command's bytes before a
        tool result exists, so the text the result path later gives
        :meth:`redact_with_report` contains this store's own marker instead of the
        credential and that pass matches nothing to register. Measured on the
        shape this feature exists for (a ``kubectl exec … env`` whose credential
        is in the OUTPUT and nowhere in the command): ``registered values: 0``,
        and a later ``cat`` of the bare value — no shape around it, which is the
        form the table cannot know — came back in the clear.

        Same registration as :meth:`redact_with_report`, deliberately: identity
        floor, dedupe and cap all live in :meth:`_register_shape_hits`, so the two
        callers cannot disagree about what containment means. Values only reach
        the §6 sink, never ``read_variable``.
        """
        self._register_shape_hits(hits)
