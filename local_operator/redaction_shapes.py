"""Credential SHAPES: the scrubber that does not need to be told the secret.

**Why this module exists, and why it is the one place the patterns live.** The
harness already removed credentials it KNOWS about — session credentials and
values registered for scrubbing — by exact byte-for-byte replacement
(:func:`local_operator.variables.VariableStore.redact`). That covers a secret
the session was handed, and it covers nothing else. A remote host's environment
is precisely the set of secrets the harness has never seen: on 2026-09-18 a
subagent ran ``kubectl exec -n backend-services <pod> -- sh -c 'env | grep -iE
...'`` against a production pod and the tool result came back carrying
``MONGO_DSN`` set to a ``mongodb+srv://`` DSN with a live password in
full. The masking in that pipeline was the AGENT's own ``sed``, its pattern had
no ``DSN``, and the harness had no fallback: nothing on the result path
recognised a credential that was never handed to the session. The value was
then plaintext in a transcript on disk, and a transcript is read by humans,
copied into bug reports and replayed into later model calls.

The response is a SHAPE pass: a pattern table that masks a value from the way
it is SPELLED — a DSN, a connection string, an ``AWS_SECRET_ACCESS_KEY=`` line,
a PEM block, an issuer-prefixed token — not because the session knew it. It is
deliberately the same policy the HTTP clients already shipped
(:mod:`local_operator.clients._http`), moved here so there is ONE table rather
than a second copy per surface, and widened to the shapes a real CLI prints.

**STDLIB ONLY, and no imports from the rest of the package.** This module is
imported from :mod:`local_operator.variables`, which is deliberately
stdlib-only and sits on the CLI startup path (see
``tests/unit/test_import_graph.py``). Anything heavier here would tax every
``lop --version`` and every scheduler tick, and a package import would also risk
a cycle through the session layer.

**What this does NOT guarantee, stated plainly rather than implied.** It
recognises a credential that is spelled the way something spells a credential.
It does NOT recognise an opaque value with none of these spellings around it: a
bare tenant id, a session cookie pasted without its header, a high-entropy
fragment quoted in isolation, a secret whose name the table does not know. That
residual is real and is the reason overlap with the exact-value pass matters
(a value the session once saw, or one this pass has already matched and the
store registered, is contained for the rest of the session). There is
deliberately no "looks random" / entropy rule: see the note on
:data:`CREDENTIAL_SHAPES`.

**A plain-word secret is masked as a WORD, not as a substring.** A registered value
made only of ASCII letters is matched on letter-run boundaries (see
:func:`_is_word_like`): it is masked wherever it stands alone or beside a digit,
symbol or backslash escape (a ``\\n`` before a value at the start of a raw-JSON line
is a boundary too — :func:`_word_pattern` carries the why), and it is NOT masked
inside a longer run of letters. The residual, accepted
on purpose: a password that is an ordinary word and appears embedded in a longer
word (``unsynthetically`` for the password ``synthetic``) is shown. Masking it
rewrote vocabulary in tool output the model copies back into source files.

**Two model-visible surfaces this pass does not reach, named rather than
implied.** The composed scrubber is the tool/result seam and everything the
session hands to the loop, which is where the audit that produced this module
looked and where it found the leak. It is NOT on:

* the **system-prompt blocks** (``prompts_api.build_system_blocks``: repo
  guidance, the skills block, the base prompt). A credential sitting in a
  checked-in file that the session injects therefore reaches the model verbatim;
  the session is not the source of that value and cannot contain it;
* the **MCP diagnostics scrubber** (``mcp/redaction.py``), which stays values-only
  by design — the surfaces it protects (``report_failure`` logs, ``explain()``
  text, the TUI notice) are not model-visible, and every model-visible MCP path
  crosses the loop's result hook.

Claiming "every model-visible surface" without those two would be overclaiming,
so this module states the set it covers instead.

**Over-masking is a defect, not headroom.** Every rule below is
context-anchored — a credential has to be spelled the way its issuer spells one
— because the text this runs over is also the text the agent must be able to
read to do its job. A guard that masks every ``*_URL`` or every occurrence of
the word "token" blinds the agent to ordinary output and teaches it to
distrust tool results. ``tests/unit/secrets/test_credential_shapes.py`` pins
both directions: the corpus carries a large NEGATIVE set that must survive
byte-identical, and it is as much a part of the contract as the positive set.


INVARIANT: **a mask is all of the credential or none of it** — never a masked prefix
with the remainder readable. A notice that says a credential was masked has to be
true: a readable fragment left behind has entered the model's context window, which
is the one condition this harness treats as a compromise (see the next paragraph).
`_close_partial_masks` enforces it for every rule, and
`tests/unit/secrets/test_credential_shapes.py` sweeps it over the corpus with a
frozen, ratcheted residual (three rules, each with its reason recorded beside the
table).

**WHAT "COMPROMISED" MEANS HERE, because the severity of the notice hangs off it.**
A credential is compromised when a VALUE reaches the MODEL'S CONTEXT WINDOW — the
unmasked text of a request, the transcript it is journaled to, and so plausibly a
training corpus. A credential that reaches `bash` (its `argv`, a child's
environment), that lives in this process's memory, or that is written to disk in
plaintext is NOT compromised: each of those is a containment, and the only thing it
owes anyone is cleanup. That is why :attr:`ShapeHit.exposed` exists and why it is
the sole input to the escalated notice: only a fragment that survived into the text the
model reads escalates, and a hit that was masked whole is CONTAINED.

**CONTAINED IS SILENT, and the cleanup obligation went with it.** The operator's
instruction is that the contained case files nothing — "as long as something wasn't
actually leaked to the transcript we shouldn't get a session incident indicated
anywhere" — and one consequence belongs here rather than in a diff comment: the
contained wording carried the only cleanup obligation this system ever stated,
*delete any plaintext copy a tool call may have written*, and with contained hits
filed nowhere in-tree there is now no surface that tells an operator a plaintext
copy may be sitting on disk. That is a deliberate trade, not an oversight; the
wording is kept in :func:`~local_operator.incidents.format_shape_incident_message`
for a caller that deliberately has something to say about a contained hit, and
today nothing in-tree does.

This paragraph is about SEVERITY; it changes nothing about
coverage, where under-masking is still a leak and over-masking is still a defect.
"""

from __future__ import annotations

import base64
import codecs
import functools
import json
import math
import re
import urllib.parse
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    Match,
    NamedTuple,
    Optional,
    Pattern,
    Sequence,
    Union,
)

#: How far a session redactor may act on the text it is handed right now.
#:
#: ``"full"`` (the default, every tool result's text): exact values, then the
#: shape pass, and every shape hit is REGISTERED as a value to scrub for the rest
#: of the session.
#:
#: ``"uncontained"``: the same masking, but nothing is registered. For a COPY of
#: content the session already scanned — a result's ``details`` (PR #3789 review
#: R1). A shape match that appears only there must mask that copy in place and
#: nothing else: registered, a details-only false positive (``kubectl logs -p
#: <pod-uuid>`` beside a ``psql`` word) masked the same UUID in every later,
#: unrelated result. This is the stance the plan and indirect-name rules
#: already take. Anything that also reached the content was registered there.
#:
#: ``"values"``: only the exact values the session already holds. For an
#: IDENTIFIER-shaped string (no whitespace, ``=`` or ``:``) whose reader matches
#: it exactly: shapes misfire on ids and model names, but a value the session
#: already knows is a credential carries no false-positive risk (review R3).
#:
#: A ContextVar rather than a parameter because the loop holds only an opaque
#: ``redact(text)`` callable; it rides into the ``to_thread`` worker with the
#: context copy, like ``harness.redaction.tool_source``.
RedactionScope = Literal["full", "uncontained", "values"]
_REDACTION_SCOPE: ContextVar[RedactionScope] = ContextVar("redaction_scope", default="full")


def current_redaction_scope() -> RedactionScope:
    """The :data:`RedactionScope` the caller published, ``"full"`` by default."""
    return _REDACTION_SCOPE.get()


@contextmanager
def redaction_scope(scope: RedactionScope) -> Iterator[None]:
    """Publish ``scope`` for the redactor calls made inside the block."""
    token = _REDACTION_SCOPE.set(scope)
    try:
        yield
    finally:
        _REDACTION_SCOPE.reset(token)


REDACTION_MARKER = "[redacted]"
"""What a credential is replaced with in anything about to be surfaced.

Defined here rather than in the HTTP client because every surface shares it: a
second marker string in a second module is how two redaction paths drift into
disagreeing about what a scrubbed value looks like, and the marker is also what
:func:`scrub_shapes` uses to avoid re-masking what it has already masked.
"""


@dataclass(frozen=True)
class Shape:
    """One credential shape: how to find it, which part is the credential, and
    what the masked text looks like.

    ``replacement`` is a template string for the rules that keep a prefix and
    mask a suffix, and a CALLABLE for the two rules that have to keep text on
    both sides of the credential (a DSN password sits between the user and the
    host; an assignment's value sits after its name).

    ``secret_group`` names the capture group holding the CREDENTIAL rather than
    the whole match, so a caller can register exactly that value for later
    exact-value scrubbing (containment) instead of registering a whole sentence.
    ``None`` means the whole match is the credential — which is the right answer
    for a bare issuer-prefixed token and for a PEM block.
    """

    label: str
    pattern: Pattern[str]
    #: ``None`` only for a GUARDED rule: the guard decides, and the guarded path
    #: renders the mask from the group the credential is in. Constructing a shape
    #: with neither a replacement nor a guard raises at import (see
    #: :meth:`__post_init__`) — a rule that matched and then published the
    #: credential unchanged is the one failure mode this table must not have.
    replacement: Optional[Union[str, Callable[[Match[str]], str]]] = None
    secret_group: Optional[int] = None
    #: A condition the PATTERN cannot express cheaply, checked only on a match.
    #:
    #: **Why it is not in the pattern.** The two name-driven rules have to ask
    #: whether an identifier ENDS in a credential word and whether it is a
    #: count-shaped false friend (``max_tokens``). Expressing that as lookarounds
    #: puts a fixed-width assertion per rejected word at EVERY character position
    #: of every input, and this pass runs over every tool result and every live
    #: pipe chunk: measured at 3.0 µs per input byte (1.4 s for 460 KB of
    #: ordinary log output) with the guards in the pattern, against 0.4 µs with
    #: them here, checked on the handful of positions where an assignment
    #: actually is. The semantics are the same and the corpus pins them.
    guard: Optional[Callable[[Match[str]], bool]] = None

    def __post_init__(self) -> None:
        """Refuse a shape that could DETECT a credential and let it through.

        The two optional halves of a rule are the replacement and the guard, and
        exactly one of them must be present: a template or callable renders the
        mask, or a guard decides whether to render one. A shape with neither
        would match, do nothing, and register nothing — the silent
        detect-but-publish state this whole module exists to prevent — so it is
        rejected where it is written, at import, rather than at the first tool
        result that happens to match it.
        """
        if self.replacement is None and self.guard is None:
            raise ValueError(
                f"shape {self.label!r} has neither a replacement nor a guard: "
                "it would match text and mask nothing"
            )
        if self.replacement is not None and self.guard is not None:
            raise ValueError(
                f"shape {self.label!r} has both a replacement and a guard: "
                "the guarded path renders the mask, so the replacement is dead"
            )
        if self.guard is not None and self.secret_group is None:
            raise ValueError(
                f"shape {self.label!r} is guarded but names no secret_group: "
                "the guarded path masks the group holding the credential"
            )


# --- shared sub-patterns -----------------------------------------------------

#: The value characters an assignment may carry: a token, a URL, a base64 blob.
#: Stops at whitespace, quotes, commas and closing braces so the mask cannot run
#: away into the rest of a document when a value is unterminated.
_ASSIGNED_VALUE = r"[^\s]{4,200}"

#: The shortest value the two grammars below accept: the run plus the character
#: that must END it. Named because the value JUDGEMENT asks the same question of a
#: rendered value — see :func:`_value_before_an_escape`, which refuses to treat an
#: escape as the value's end below this floor.
_ASSIGNED_VALUE_MIN_CHARS = 8

#: The value of a named assignment, floored at 8 characters and required NOT to
#: END on a separator character.
#:
#: The last-character rule is what keeps the rule off prose. In
#: ``invalid key: Authorization: Bearer …`` a colon-tolerant value class makes
#: ``Authorization:`` look like the value of a variable named ``key``, and the
#: mask lands on a header name rather than on a credential; requiring the value
#: to end on a value character (plus the assertion at the call site) makes that
#: match impossible instead of merely unlikely.
#: A value is any run of non-whitespace, bounded, TERMINATED by a delimiter.
#:
#: The old class EXCLUDED ``,;{}"'``, which meant a credential containing one of
#: them was published in part (the mask stopped at the comma, the tail after
#: it staying readable) or in full (a JSON ``"password"`` value, whose quotes
#: the group could not cross) — nothing masked at all, because the group could
#: not reach its own floor). Excluding characters from a credential's charset is
#: the wrong direction to bound a match in: the bound belongs in a LENGTH and a
#: terminating delimiter, so the value keeps every character a real credential
#: can contain and still cannot run away into the rest of a document.
_ASSIGNED_VALUE_GROUP = (
    # Greedy run of non-whitespace, whose LAST character must be a value
    # character (not a separator, a closer, a quote or a full stop) and which
    # must be followed by a delimiter or the end. Greedy is what makes
    # a comma-containing value masks the COMMA TOO rather than stopping at it;
    # the last-character rule is what makes ``{"password": "<value>"}`` stop
    # before the closing quote instead of swallowing it.
    #
    # There is deliberately NO UPPER BOUND on the value. A bound with a
    # "followed by a delimiter" requirement is a leak for a credential longer
    # than the bound in a whitespace-free run: the engine finds no delimiter
    # inside the window, gives up, and publishes the whole thing untouched.
    # ``[^\s]`` cannot cross a REAL line, and a real line is the only kind this
    # class may stop at.
    #
    # IT CROSSES A RENDERED LINE, AND THAT IS THE SAFE DIRECTION. A JSON payload
    # spells every newline inside a string as the two characters ``\\`` and ``n``,
    # and neither of them is whitespace, so a value arriving in a rendering runs
    # past the line break and takes the next line's material with it. Masking that
    # material is an over-mask — it can hide the following line of ordinary code in
    # a notice that stays CONTAINED (``complete=True``, ``exposed=False``) — and the
    # alternative was measured and refused (agent review R1-2, 2026-09-21):
    #
    #   A VALUE THAT STOPS AT THE ESCAPE LOSES CREDENTIAL MATERIAL. Through both
    #   modules in one process: a credential-named assignment whose own bytes carry
    #   an escaped break — a JSON "client_secret" field holding a short run, then
    #   the two characters backslash and ``n``, then forty more characters of
    #   body — is masked WHOLE and contained at ``origin/main``, and with the
    #   exclusion in
    #   place came back with the tail readable while the hit was still graded
    #   ``complete=True``, so the notice claimed a containment that did not happen;
    #   and when the run before the escape was shorter than the seven-character
    #   floor the rule did not fire AT ALL — the value readable, and nothing
    #   registered for containment either, so no later pass could contain it.
    #
    # Under-masking a real credential is the one direction this table refuses to
    # buy with an over-mask, so the value keeps every byte the rendering gave it.
    # The escape is handled where it belongs — on the NAME, by
    # ``_name_after_an_escape``, which is what actually closed the false positive
    # this rule was being changed for.
    r"([^\s]{"
    + str(_ASSIGNED_VALUE_MIN_CHARS - 1)
    + r",}[^\s,;)\]}\"'.])(?=[\s,;)\]}\"']|$)"
)

#: The value of an assignment whose value is QUOTED, sharing the grammar above
#: with one addition: the run may not cross a quote that TERMINATES it.
#:
#: **Why a second value grammar rather than a smarter class in the one above.**
#: The greedy run above is bounded by a LENGTH and a terminating delimiter, and
#: a delimiter is exactly what a quote looks like in compact JSON — so on the
#: surface JSON actually travels on (no whitespace anywhere) the run walked
#: straight through the closing quote and into the NEXT FIELD. Measured on the
#: operator's own transcripts (2026-09-20):
#:
#:   \{"access_token":"…","refresh_token":"…"\}
#:
#: matched the value `access_token`s value PLUS `","refresh_token":"…`, so the
#: mask destroyed the neighbouring KEY (over-masking, the defect the negative
#: corpus exists to prevent) and the grader — correctly, given that match — found
#: a six-character window of the swallowed text inside the unmasked first key and
#: filed a rotation demand for a credential that had been masked whole.
#:
#: The rule added here is the bound the greedy class cannot express: the run stops
#: at the opening quote when that quote is followed by a delimiter or the end,
#: because that is where the value ENDS. It is the last-character rule of the
#: class above, applied recursively to the char that delimits the spelling, and it
#: keeps every case the greedy form handled correctly — `"abc,defghij"`, an
#: escaped quote (`"abc\"def"`) and an inner quote followed by a value
#: character (`"abc"def"`, which is today's behaviour: the value runs to the last
#: quote) all take the same span as before, while the field-crossing match does
#: not exist any more.
#:
#: The unquoted spelling deliberately keeps the grammar above: an unquoted value
#: has NO delimiter to stop at, and narrowing it would publish the tail of a
#: credential containing a quote (the case the negative corpus already carries as
#: `DB_PASSWORD=abc"defghij"`).
_QUOTED_ASSIGNED_VALUE_GROUP = (
    r"((?:(?!(?P=quote)(?=[\s,;)\]}\"']|$))[^\s]){"
    + str(_ASSIGNED_VALUE_MIN_CHARS - 1)
    + r",}[^\s,;)\]}\"'.])(?=[\s,;)\]}\"']|$)"
)

#: A guard for the two rules that consume a WHOLE value: skip when that value
#: already carries the marker.
#:
#: Rules run in order, so one value can be reached twice — ``MONGO_DSN=`` is
#: caught by the DSN rule first (password masked, user and host kept), and the
#: assignment rule would then match the same value again and swallow the whole
#: thing INCLUDING the host it had just preserved — or split the marker on the
#: ``]`` the value charset stops at. Measured while building this table, the
#: unguarded pair produced ``MONGO_DSN=[redacted]]@host``.
_NOT_ALREADY_MASKED = r"(?!\S*\[redacted\])"

#: A credential NAME, in the forms real environments use.
#:
#: This is the part the first version got wrong. The original pattern was a bare
#: word match (``\b(token|secret|...)\b``), which misses every name an actual
#: environment carries: ```` is ``TOKEN`` preceded by ``_``, and ``_`` is a
#: word character, so there is no word boundary to match. That is exactly the
#: incident that motivated this module — ``MONGO_DSN`` — and the same hole
#: covered ``AWS_SECRET_ACCESS_KEY``, ``DB_PASSWORD``, ``GITHUB_TOKEN`` and
#: ``API_KEY``.
#:
#: The shape is therefore: an identifier-ish prefix made of ``word-`` segments,
#: an optional single leading separator (``_authToken``, ``.netrc``-style names),
#: an optional qualifier, and then the credential word as the LAST segment —
#: anchored at a boundary on BOTH sides so ``monkey`` is not ``key`` and
#: ``keyboard_layout`` is not ``key``.
_CREDENTIAL_NAME = (
    r"(?<![A-Za-z0-9])"
    r"(?:[A-Za-z0-9]+[_.\-])*"
    r"[_.\-]?"
    r"(?:"
    r"(?:api|auth|access|refresh|id|session|private|public|client|proxy|secret|"
    r"signing|signed|encryption|master|service|bearer|oauth)[_.\-]?"
    r")?"
    r"(?:key|keys|key[_.\-]?data|token|tokens|secret|secrets|password|passwords|"
    r"passwd|pwd|credential|credentials|dsn)"
    r"\b"
)

#: Names that END in a credential word but are ordinary counts or cache handles,
#: not credentials.
#:
#: ``max_tokens`` is the measured trap: it is a model parameter that appears in
#: tool output and in provider echoes constantly, and masking its value would
#: hide a number the agent needs while protecting nothing. The distinction is
#: real rather than stylistic — a token COUNT is plural and carries no secret, a
#: token is singular — but it cannot be inferred from the tail word alone, so
#: the count-shaped prefixes are named here explicitly. This is half the reason
#: the negative corpus is as large as the positive one.
#:
#: TWO guards, because a regex can reach the same name from two positions and
#: both have to be closed:
#:
#: * the lookbehinds close a match that starts AT the tail — ``context_tokens``
#:   offers ``tokens`` as a name start, and ``_`` is not a word character, so the
#:   boundary check alone lets it through;
#: * the lookahead closes a match that starts at the FRONT of the name, where
#:   ``context_`` is consumed as an ordinary prefix segment.
#:
#: Each lookbehind is a separate fixed-width assertion because Python's ``re``
#: refuses an alternation of different lengths in a lookbehind.
_COUNT_PREFIX_WORDS = (
    "max",
    "min",
    "num",
    "n",
    "total",
    "sum",
    "count",
    "avg",
    "average",
    "context",
    "ctx",
    "prompt",
    "completion",
    "input",
    "output",
    "usage",
    "used",
    "cache",
    "cached",
    "remaining",
    "left",
    "budget",
    "free",
    "limit",
)
_COUNT_TAIL_WORDS = (
    "tokens",
    "token",
    "keys",
    "key",
    "secrets",
    "secret",
    "passwords",
    "password",
    "dsn",
)
_COUNT_PREFIXES = (
    "".join(rf"(?<!{w}[_.\-])" for w in _COUNT_PREFIX_WORDS)
    + "(?!"
    + "|".join(rf"{w}[_.\-]?(?:{'|'.join(_COUNT_TAIL_WORDS)})\b" for w in _COUNT_PREFIX_WORDS)
    + ")"
)

#: Credential names that RUN the prefix into the word, with no separator for the
#: grammar above to split on: ``PGPASSWORD``, ``PGPASSFILE``, ``sshpass``. Listed
#: explicitly because no rule can derive them — the boundary check that keeps
#: ``monkey`` out of ``key`` is exactly what makes ``PGPASSWORD`` invisible, and
#: ``PGPASSWORD=`` is the conventional way to hand postgres a password to a
#: ``pg_dump`` in CI.
_RUN_TOGETHER_NAMES = r"(?:pgpassword|pgpassfile|pgpass|dbpassword|appsecret|sshpass)"

#: The schemes a connection string is spelled with. ``http(s)`` is in the list
#: only because the pattern below requires userinfo: a bare endpoint URL never
#: matches it (see :data:`CREDENTIAL_SHAPES` on over-masking).
_DSN_SCHEMES = (
    r"mongodb(?:\+srv)?|postgres(?:ql)?|mysql|mariadb|rediss?|amqps?|mssql|"
    r"clickhouse|jdbc:[a-z][a-z0-9]*|https?|ftp|sftp|ssh|ldaps?"
)

#: The schemes the TRUNCATED-connection-string rule accepts, which is the list
#: above MINUS ``http(s)``.
#:
#: **The exclusion is the whole false-positive boundary of that rule.** A
#: truncated value carries no host, so the rule has to decide from the userinfo
#: alone whether it is looking at a credential or at a host and port — and the
#: only in-band signal is that a PORT IS ALWAYS DIGITS (see
#: :data:`_DSN_TRUNCATED_PATTERN`). A local development URL is exactly the
#: spelling where a non-numeric reading would be wrong, and it is the scheme those
#: URLs use, so leaning on the scheme list as well as the digit test keeps the two
#: signals independent rather than making one carry both.
_DSN_TRUNCATED_SCHEMES = (
    r"mongodb(?:\+srv)?|postgres(?:ql)?|mysql|mariadb|rediss?|amqps?|mssql|"
    r"clickhouse|jdbc:[a-z][a-z0-9]*|ftp|sftp|ssh|ldaps?"
)

#: Triple-grouped so the password can be masked with the user and host kept:
#: ``(scheme://user:)(password)(@)``. ``[^\s:/@"']*`` allows an EMPTY user,
#: which is how ``redis://:password@host`` is spelled.
#: ``scheme://user:password@host``.
#:
#: The password class admits ``@`` and ``/`` and is GREEDY, so it takes the run
#: that ends at the LAST ``@`` of the authority rather than the first: a password
#: containing either character (``p@ssw0rd``, ``p/ssw0rd`` — both ordinary in
#: base64 and generated secrets) was masked up to the first one and the REST WAS
#: PUBLISHED, with an incident row then telling the model the credential had been
#: masked. Measured before the fix: a ``mongodb+srv://`` DSN whose userinfo
#: password contains ``@`` was masked up to that first ``@`` while the rest was
#: published, and a ``postgres://`` DSN whose name is not credential-shaped — so
#: the assignment rule cannot rescue it — was not masked at all, with ZERO incidents.
#: The class still refuses whitespace, quotes and ``:``, so an unterminated line cannot
#: run away, and the authority part (``user``) still cannot contain ``:``/``@``.
_DSN_PATTERN = re.compile(
    rf"(?i)\b((?:{_DSN_SCHEMES})://[^\s:/@\"']*:)(?!\[redacted\])"
    r"([^\s]*?)@(?=[A-Za-z0-9_.\-]*\.[A-Za-z0-9_.\-]+(?:[/:?#]|$))"
)

#: A connection string CUT BEFORE ITS HOST — the userinfo is complete and the
#: ``@host`` tail is missing (the shape a line-wrapped log, a truncated read or a
#: ``head -c`` produces).
#:
#: **Why the rules above cannot see it.** :data:`_DSN_PATTERN` and
#: :data:`_DSN_PATTERN_PLAIN` both REQUIRE the literal ``@`` plus a host
#: lookahead, and the named-URL fallback decides through
#: :func:`_url_contains_credential`, whose two userinfo patterns also start at
#: ``://`` and END at ``@``. The at-sign is the match condition at both layers, so
#: a cut value is proposed to no rule at all and is published in full.
#:
#: **Why this fires only on the PROVABLE subset.** The value must already carry
#: (1) a KNOWN credential scheme, (2) an explicit userinfo with the ``SEP``
#: separator below, and (3) a password run that is NOT all digits. Signal (3) is
#: the line between a credential and a port: in a URL authority a port is always
#: digits, so a scheme whose userinfo separator is followed by digits then a path
#: is a host and port and stays readable, while a NON-numeric run after a
#: scheme's userinfo separator is a password. That is the same distinction the
#: existing rules make structurally (they only accept a host after the tail
#: separator), extended to the case where the host is gone.
#:
#: **A host tail DISQUALIFIES a value, and that is not a heuristic.** This rule is
#: for a value that was CUT, so a completed ``userinfo`` followed by the tail
#: separator is a whole connection string, which the rules above already own. The
#: pattern therefore refuses a match followed by the separator — the same test
#: that keeps this module's own prose (which documents the complete spelling)
#: from matching itself.
#:
#: **The run takes the WHOLE remainder, and that is load-bearing.** A password is
#: a token, not a word: stopping the run at the first space published the tail of
#: a multi-word passphrase (``correct horse battery staple`` became ``[redacted]
#: horse battery staple`` — a leak with an incident row claiming the credential
#: was masked) and, worse, CLIPPED a whitespace-bearing placeholder
#: (``<your password here>``, ``[[fixture name]]``, ``${CI TOKEN}``) so the guard
#: saw a broken prefix it could neither recognise nor back out, publishing
#: ``[redacted] password here>``. So the class admits whitespace (but not a
#: newline, the one boundary a line-oriented sink needs) and is POSSESSIVE
#: (``{4,}+``): it cannot give characters back, so the separator check below
#: refuses a whole connection string rather than allowing the engine to shorten
#: the run to slip past it, and a whole ``<…>``/``[[…]]``/``${…}`` reference is
#: handed INTACT to the guard, which correctly leaves it unmasked.
#:
#: **The whitespace run over-masks same-line PROSE, and that is accepted.** The
#: run cannot tell a multi-word passphrase from a credential followed by running
#: text, so a userinfo password that continues into a sentence masks that
#: trailing text too. It fails toward masking -- no credential is published -- and
#: the alternative (stopping at the first space) is the R2-1 leak, so the bound is
#: the whole line and this is the recorded residual. (The example is DESCRIBED,
#: not spelled, because this file documents the shapes and a literal spelling in
#: its own prose would be a live match -- see
#: ``test_the_shape_table_never_matches_its_own_source``.)
#:
#: **What it deliberately does NOT decide.** A bare ``x:y`` with no scheme — a
#: host and port and a user and password are the same spelling with no in-band
#: signal between them — is left alone, as is an all-digit password
#: (indistinguishable from a port), and a value cut exactly AT the separator
#: (``…:pass@``), which the rules above already own. All are recorded residuals,
#: not oversights.
_DSN_TRUNCATED_PATTERN = re.compile(
    rf"(?i)\b((?:{_DSN_TRUNCATED_SCHEMES})://[^\s:/@\"']*:)(?!\[redacted\])"
    r"((?![0-9]+(?:[/:?#]|\s|$))[^\n:/@\"'`]{4,}+)(?!@)"
)

#: Triple-grouped so the password can be masked with the user and host kept:
#: ``(scheme://user:)(password)(@)``. ``[^\s:/@"']*`` allows an EMPTY user,
#: which is how ``redis://:password@host`` is spelled.
#: ``scheme://user:password@host``.
#:
#: The password class admits ``@`` and ``/`` and is GREEDY, so it takes the run
#: that ends at the LAST ``@`` of the authority rather than the first: a password
#: containing either character (``p@ssw0rd``, ``p/ssw0rd`` — both ordinary in
#: base64 and generated secrets) was masked up to the first one and the REST WAS
#: PUBLISHED, with an incident row then telling the model the credential had been
#: masked. Measured before the fix: a ``mongodb+srv://`` DSN whose userinfo
#: password contains ``@`` was masked up to that first ``@`` while the rest was
#: published, and a ``postgres://`` DSN whose name is not credential-shaped — so
#: the assignment rule cannot rescue it — was not masked at all, with ZERO incidents.
#: The class still refuses whitespace, quotes and ``:``, so an unterminated line cannot
#: run away, and the authority part (``user``) still cannot contain ``:``/``@``.
#: The words a NAME may end in, and the qualifiers that may precede one inside a
#: run-together name (``apiKey``, ``authToken``). Kept as data rather than as a
#: regex so the check runs on a MATCH instead of at every character position —
#: see :attr:`Shape.guard` for the measurement that forced the move.
_CRED_TAIL_WORDS = (
    "key",
    "keys",
    "keydata",
    "token",
    "tokens",
    "secret",
    "secrets",
    "password",
    "passwords",
    "passwd",
    "pwd",
    "credential",
    "credentials",
    "dsn",
)
_CRED_QUALIFIERS = (
    "api",
    "auth",
    "access",
    "refresh",
    "id",
    "session",
    "private",
    "public",
    "client",
    "proxy",
    "secret",
    "signing",
    "signed",
    "encryption",
    "master",
    "service",
    "bearer",
    "oauth",
)
#: Every spelling a name (or its last separator-delimited segment) may have.
_CRED_NAME_FORMS = frozenset(
    qualifier + tail for qualifier in _CRED_QUALIFIERS for tail in _CRED_TAIL_WORDS
) | frozenset(_CRED_TAIL_WORDS)

#: Names that RUN the qualifier into the word with no separator at all, which no
#: split can recover: ``PGPASSWORD`` is how CI hands postgres a password.
_RUN_TOGETHER_NAMES = frozenset(
    {"pgpassword", "pgpassfile", "pgpass", "dbpassword", "appsecret", "sshpass"}
)

#: Prefixes that mark a name as a COUNT or a cache/handle rather than a
#: credential (``max_tokens``, ``context_tokens``, ``cache_key``). Named
#: explicitly because the distinction cannot be inferred from the tail word.
#: The tail nouns that make a count word in a NON-first segment decisive.
#:
#: Not "any credential word the name could end in" — that is the leak this set
#: exists to prevent — and not ``token``, which is a credential word that
#: happens to be spelled like one of these (``FACEBOOK_PAGE_ACCESS_TOKEN``).
#: A tail here is a QUANTITY by itself, so no qualifier can make it a secret.
#:
#: **What that trades away, stated rather than left to a differential** (QA round 2,
#: Q2-1). A name of the form ``PREFIX_<count word>_TOKENS`` — ``REDIS_CACHE_TOKENS``
#: and its relatives, 300 spellings in QA's sweep — was masked at ``origin/main``
#: (its first segment is not a count word, and the first-segment arm was all there
#: was) and is released here, because this arm reads the TAIL as a quantity. The
#: reading is deliberate: a qualified ``TOKENS``/``COUNT`` tail is a count whatever
#: precedes it, which is the same judgement that keeps the Anthropic counters
#: unmasked, and QA's round-2 pass read them the same way. It is pinned in the
#: NEGATIVE half of the corpus (``COUNT_TAIL_RELEASED_NAMES``) rather than left to
#: agree with a differential, and what would change it is a real credential
#: spelling in that family — a corpus case, not a hunch.
_COUNT_TAIL_NOUNS = frozenset({"tokens", "count", "counts"})

_COUNT_WORDS = frozenset(
    {
        "max",
        "min",
        "num",
        "n",
        "total",
        "sum",
        "count",
        "avg",
        "average",
        "context",
        "ctx",
        "prompt",
        "completion",
        "input",
        "output",
        "usage",
        "used",
        "cache",
        "cached",
        "remaining",
        "left",
        "budget",
        "free",
        "limit",
        "page",
    }
)

_SPLIT_NAME = re.compile(r"[_.\-]")


def _name_segments(name: str) -> list[str]:
    return [part for part in _SPLIT_NAME.split(name.strip("_.-").lower()) if part]


#: Trailing ENVIRONMENT qualifiers a deployment appends to a credential name
#: (``MINERVA_API_KEY_PROD``, ``API_KEY_STAGING``, ``DB_PASSWORD_2``). The tail
#: rule below reads the LAST segment, so a qualifier there hid the credential
#: word entirely and the value was published (2026-11 follow-up to PR #3756: a
#: ``…_API_KEY_PROD`` Secret key name went unjudged). Stripping them is the
#: whole change — the name still has to END in a credential word once they are
#: gone, so ``PROD_REGION`` or ``TEST_URL`` gain nothing. Deliberately an
#: explicit list, not "any short segment": ``…_KEY_ID`` must stay judged as
#: written, and ``id`` is a qualifier word elsewhere in this module.
#:
#: ONLY the ``_`` spelling, the environment-variable one (measured, FP pass on
#: the 200 most recent sessions): a hyphenated ``minerva-nexus/secrets-prod`` is
#: a Secret/store RESOURCE name, not a variable, and stripping its ``-prod`` made
#: the prose after it (``secrets-prod: fail``) a "credential value".
_ENV_QUALIFIER_SUFFIX = re.compile(
    r"(?:_(?:prod|production|dev|staging|stg|qa|test|live|sandbox|[0-9]+))+$", re.IGNORECASE
)

#: Compound names whose last segment is a CONTAINER word (``json``/``url``), so
#: the tail rule cannot see them, yet whose whole spelling names a credential.
#: Precise on purpose (operator, 2026-11: "most precise set of changes"): a
#: generic ``*_JSON`` or ``*_URL`` is configuration, and only these spellings
#: are measured credential carriers — a Google service-account key file
#: (``GOOGLE_SERVICE_ACCOUNT_JSON``, ``GOOGLE_APPLICATION_CREDENTIALS_JSON``) and
#: a chat incoming-webhook URL, whose PATH is the bearer secret
#: (``SANCTIONS_GOVERNANCE_SLACK_WEBHOOK_URL``).
_CREDENTIAL_JSON_PREFIXES = (("service", "account"), ("credentials",), ("credential",))
_WEBHOOK_VENDOR_SEGMENTS = frozenset({"slack", "discord", "teams", "msteams"})


def _qualified_segments(name: str) -> list[str]:
    """``name``'s segments without trailing ``_``-joined environment qualifiers.

    The whole name is kept when it is nothing but qualifiers, so ``PROD`` or
    ``_2`` is judged as itself (and is not a credential word).
    """
    bare = name.strip("_.-")
    return _name_segments(_ENV_QUALIFIER_SUFFIX.sub("", bare) or bare)


def _is_compound_credential_name(segments: list[str]) -> bool:
    """``…_SERVICE_ACCOUNT_JSON``, ``…_CREDENTIALS_JSON``, ``…_SLACK_WEBHOOK_URL``."""
    if len(segments) < 2:
        return False
    if segments[-1] == "json":
        head = segments[:-1]
        return any(tuple(head[-len(prefix) :]) == prefix for prefix in _CREDENTIAL_JSON_PREFIXES)
    if segments[-1] == "url" and segments[-2] == "webhook":
        return any(segment in _WEBHOOK_VENDOR_SEGMENTS for segment in segments[:-2])
    return False


def is_webhook_credential_name(name: str) -> bool:
    """Whether ``name`` is a chat incoming-webhook URL name (its URL is the secret)."""
    segments = _qualified_segments(name)
    return len(segments) > 2 and segments[-1] == "url" and _is_compound_credential_name(segments)


def is_credential_name(name: str) -> bool:
    """Whether an identifier ENDS in a credential word, at a segment boundary.

    ``AWS_SECRET_ACCESS_KEY``, ``MONGO_DSN``, ``DB_PASSWORD``, ``_authToken``,
    ``apiKey`` and ``PGPASSWORD`` are; ``monkey`` is not (the word must start a
    segment), ``keyboard_layout`` is not (it does not END in one), and
    ``num_tokens`` is not a credential either — it is rejected as a count, which
    is the separate judgement :func:`is_count_shaped` makes.

    Trailing environment qualifiers are stripped first (``API_KEY_PROD`` is
    ``API_KEY``; see :data:`_ENV_QUALIFIER_SUFFIX`), and a short list of
    compound credential names ending in ``json``/``url`` is recognised (see
    :data:`_CREDENTIAL_JSON_PREFIXES`). The NAME is only ever a reason to judge
    the VALUE beside it: no rule masks a name itself.
    """
    lowered = name.strip("_.-").lower()
    if not lowered:
        return False
    if lowered in _RUN_TOGETHER_NAMES:
        return True
    segments = _qualified_segments(lowered)
    if not segments:
        return False
    if len(segments) == 1 and segments[0] in _RUN_TOGETHER_NAMES:
        return True  # ``PGPASSWORD_PROD``
    tail = segments[-1]
    if tail in _CRED_NAME_FORMS:
        return True
    # A trailing pair split apart by the separator: ``client-key-data`` is
    # kubeconfig's private key, spelled in three segments.
    if len(segments) > 1 and segments[-2] + tail in _CRED_NAME_FORMS:
        return True
    return _is_compound_credential_name(segments)


def is_count_shaped(name: str) -> bool:
    """Whether a credential-shaped name is actually a count or a cache handle.

    Plural token COUNTS (``max_tokens``, ``context_tokens``) and cache handles
    (``cache_key``) end in a credential word and carry no secret. Masking them
    would hide numbers the agent needs while protecting nothing.

    **The first segment decides, and then the TAIL decides.** The first-segment
    form is right for the vocabulary above and wrong for the Anthropic usage
    counters the Bedrock cost-tracking work is full of:
    ``ephemeral_5m_input_tokens`` and ``ephemeral_1h_input_tokens`` are counts,
    but their first segment is a MODE, so the tail ``tokens`` won the judgement,
    the counter was masked, and the grader then found a fragment inside the
    swallowed next field and filed a rotation demand for a NUMBER (the operator's
    ``write`` of ``idv-bedrock-ca-pin/EVIDENCE.md``, 2026-09-20).

    The obvious widening — a count word anywhere in the name — is a LEAK, and it
    was measured on the shipped store path before it shipped.
    :func:`is_credential_name` asks only that the TAIL be a credential word, so a
    qualifier that merely CONTAINS a quantity word released real credential names
    that ``origin/main`` masks: ``REDIS_CACHE_PASSWORD`` (``cache``),
    ``KAFKA_OUTPUT_SECRET`` (``output``), ``OPENAI_PROMPT_KEY`` (``prompt``),
    ``MY_PAGE_ACCESS_TOKEN`` (``page``) and their relatives — left fully
    readable, with no mask, no label and nothing registered for containment
    (agent review R1-1, QA round 1 Q-1).

    So the sweep is scoped by the TAIL, which is the segment that says what a name
    IS. A tail that is itself a quantity (``tokens``, ``count``) makes the name a
    count whatever qualifies it; ``…_ACCESS_TOKEN`` and ``…_CACHE_PASSWORD`` are
    credentials whatever qualifies them. The first-segment arm is kept exactly as
    ``origin/main`` had it, because it carries the vocabulary the tail cannot: a
    cache HANDLE keys a count, and a model parameter is named for what it limits.

    One residual is knowingly left, and it is pre-existing rather than this rule's:
    a name whose FIRST segment is a count word and whose tail is a credential word
    — the shape where a quantity word opens the name and a credential word closes
    it — is released here, and was released at ``origin/main`` too, because
    ``segments[0]`` is what that arm reads. Closing it means re-deciding the first
    arm (which would re-mask ``cache_key``, the case that arm exists for), not
    widening this sweep, so it is recorded rather than fixed here.
    """
    segments = _name_segments(name)
    if len(segments) < 2:
        return False
    if segments[0] in _COUNT_WORDS:
        return True
    return segments[-1] in _COUNT_TAIL_NOUNS and any(
        segment in _COUNT_WORDS for segment in segments[1:-1]
    )


def _tail_is_a_quantity_noun(name: str) -> bool:
    """Whether a name's LAST segment is a quantity by itself.

    The narrow half of :func:`is_count_shaped`, and the scope a value judgement
    needs (agent review R1-1). ``is_count_shaped`` releases a name whose FIRST
    segment is a count word, which is the vocabulary a model parameter is named
    with, and its tail arm needs a count word in the middle as well — so a usage
    counter that names no quantity (``reasoning_tokens``, ``extra_native_tokens``)
    is a credential-shaped name to both of those and to everything else in this
    table.

    What the tail alone buys is the one judgement those counters need: a name whose
    tail is ``tokens``/``count``/``counts`` cannot hold a secret, because a plural
    quantity noun IS the quantity. That is deliberately NOT extended to the
    singular ``token``: a ``…_TOKEN`` name is how every issuer credential is
    spelled, and it stays under the full credential judgement.
    """
    segments = _name_segments(name)
    return bool(segments) and segments[-1] in _COUNT_TAIL_NOUNS


#: Issuer prefixes whose separator is one of ``-``/``_`` (so the gate needs both
#: spellings) and the ones that carry a fixed literal separator already.
_VENDOR_SEPARATED_PREFIXES: tuple[str, ...] = (
    "sk",
    "pk",
    "rk",
    "hf",
    "gsk",
    "xai",
    "tvly",
    "fal",
    "serp",
    "glpat",
    "ya29",
    "npm",
    "pypi",
)
_VENDOR_FIXED_PREFIXES: tuple[str, ...] = (
    "whsec",
    "dckr_pat",
    "shpat",
    "shpss",
    "lin_api",
    "syt_",
    "doo_v1",
    "pat_",
    # Radient Team Integrations show-once credentials (RFC §4.1): app tokens,
    # automation bearer secrets and Grafana signing secrets. Sealed straight
    # into the secret store by the ``integrations`` tool; listed here so a copy
    # that escapes by any other route is still masked by shape.
    "rdi_at_",
    "rdi_hk_",
    "rdi_whs_",
)

#: The token-tail grammar, shared by every vendor prefix: a run of at least 8
#: token characters carrying NO dot. Three structural decisions, each measured:
#:
#: * **8 characters, not 12** — pre-existing callers of this pass treat a
#:   9-character tail as a credential, and a longer floor published it. Reading
#:   all-letter runs of this length is deliberate: what keeps a NAME among them from
#:   being read as a token is the GUARD rather than the charset — round 1's own
#:   repro (``pk-`` plus sixteen letters) is masked precisely because its tail
#:   carries no separator, and that is :func:`_vendor_tail_guard`'s rule;
#: * **no dot** — a dot is what a filename has and an issuer token does not, and
#:   it is what separates ``pypi-local-operator.json`` and
#:   ``pypi-local-operator.json.<random>.tmp`` (ordinary cache filenames, both
#:   published while the dot counted toward a length floor) from a real tail; the
#:   lookahead keeps both readable;
#: * **no digit requirement** — the charset witnesses a token's ALPHABET and
#:   nothing more. "Must include a digit" was the first attempt at separating a
#:   token from an ordinary hyphenated name, and it is wrong in both directions: a
#:   tail of nothing but letters is a credential to the callers above, and a NAME
#:   may carry digits (``npm_config_manage_package_manager_versions=11.22.0``).
#:
#: The token/name discrimination is therefore the GUARD's, and the reason it is a
#: guard rather than part of this pattern is representational: a phrase cannot be
#: spelled in a look-behind (Python requires fixed width), and a guard runs only on
#: a match, so it costs nothing on text that never reaches a prefix.
_VENDOR_TAIL = r"[A-Za-z0-9_+/=\-]{8,}(?![A-Za-z0-9.])"

_VENDOR_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(_VENDOR_SEPARATED_PREFIXES)
    + r")[-_]"
    + _VENDOR_TAIL
    + r"|\b(?:"
    + "|".join(_VENDOR_FIXED_PREFIXES)
    + r")"
    + _VENDOR_TAIL
)

#: Anchors DERIVED from that table — both separator spellings for every
#: separated prefix, the literal for the rest. Derivation is the point: an anchor
#: list maintained by hand beside a pattern is exactly how `pk-` went missing.
_VENDOR_ANCHORS: tuple[str, ...] = (
    tuple(
        f"{prefix}{separator}" for prefix in _VENDOR_SEPARATED_PREFIXES for separator in ("_", "-")
    )
    + _VENDOR_FIXED_PREFIXES
)


#: ``scheme://user:password@``, for the URL-named rule's value check.
_URL_USERINFO_PASSWORD = re.compile(
    r"://[^\s:/@\"']*:(?!\[redacted\])[^\s]*?@"
    r"(?=[A-Za-z0-9_.\-]*\.[A-Za-z0-9_.\-]+(?:[/:?#]|$))"
)

#: A credential-shaped query parameter, for the same check.
#: A userinfo with NO password but a key-shaped user part — Sentry's DSN
#: spelling (``https://<key>@o1.ingest.sentry.io/2``), where the public key IS
#: the credential. Hex/base64-ish and long, so an ordinary ``user@host`` URL is
#: not caught by it.
#: The same shape for a host with no dot: a DSN whose userinfo is a user and a
#: password ahead of a dotless host (``mongodb://``, ``postgresql://``). It is a SECOND
#: rule rather than a relaxed lookahead on the first because the dotted form must
#: be tried FIRST: with a dotless lookahead the lazy class settles on the earliest
#: ``@``, which is right for a real host and wrong for a password containing one
#: (``svc:qA2S3n7x9@x/y,z"w@db.invalid/x`` masked to the first ``@`` with the
#: rest published). Ordered, the dotted rule takes every host that has a dot and
#: this one only sees what is left.
_DSN_PATTERN_PLAIN = re.compile(
    rf"(?i)\b((?:{_DSN_SCHEMES})://[^\s:/@\"']*:)(?!\[redacted\])"
    r"([^\s]*?)@(?=[A-Za-z0-9_.\-]+(?:[/:?#]|$))"
)

_URL_USERINFO_PASSWORD_PLAIN = re.compile(
    r"://[^\s:/@\"']*:(?!\[redacted\])[^\s]*?@(?=[A-Za-z0-9_.\-]+(?:[/:?#]|$))"
)

_URL_KEY_USERINFO = re.compile(r"://[A-Za-z0-9_.\-]{16,}@")

_URL_CRED_QUERY = re.compile(
    r"(?i)(?:^|[?&])(?:api[-_]?key|apikey|key|token|access[-_]?token|secret|password|"
    r"passwd|pwd|sig|signature)=(?!\[redacted\])"
)

#: Names whose VALUE decides whether the rule fires at all.
_URL_NAME_HINTS = ("uri", "url", "dsn", "endpoint", "conn")


def _HEADER_SCHEME_REPLACEMENT(match: Match[str]) -> str:
    """Keep the header/flag context and the scheme keyword; mask the value."""
    return match.group(0)[: match.start(3) - match.start(0)] + REDACTION_MARKER


#: Values that are CODE rather than credentials, whatever the name says.
#:
#: Reading and editing source is a first-class tool surface, so the cost of a
#: false positive is not cosmetic: a masked token inside a line the agent may
#: write back into a file is a correctness bug. Measured on this repository's own
#: ``local_operator/**`` before these rules: 1044 lines rewritten in 209 files,
#: 948 of them by this one rule (``key = key.strip()`` → ``key = [redacted]``,
#: ``COMPONENT_KEYS: tuple[str, ...] = (`` → ``COMPONENT_KEYS: [redacted]``).
_EXPRESSION_CHARS = "()[]{}"


#: Something a credential has and an ordinary word does not: a digit, or one of
#: the characters every token/blob/DSN is full of. ``-``/``_``/``:``/``.`` are
#: deliberately NOT in here — they are identifier and prose punctuation, and
#: admitting them put ``ctrl+pageup``, ``models-dev.listing`` and
#: ``PRESERVED_USER_TURN_KEY`` back on the masking side.
_CREDENTIALISH = re.compile(r"[0-9=@/,;]")

#: A bare URL, which is not a credential unless it carries one (see
#: :func:`_url_value_guard` for the same judgement on ``*_URL`` names).
_URL_LIKE = re.compile(r"(?i)^[a-z][a-z0-9+.\-]*://")

#: A dotted attribute path (``current.session_key``, ``models-dev.listing``).
_DOTTED_PATH = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+")

#: The characters a type ANNOTATION may be spelled with, used as a whole-value
#: confinement check — NECESSARY, not sufficient.
#:
#: A value outside it is decidable as a credential by alphabet alone: a quote, ``/``,
#: ``@``, ``=``, ``$``, ``%`` or a backtick is in no type annotation, so membership
#: REJECTS a credential spelling that carries one of those. It does NOT accept a
#: value as a type, and that distinction is what agent review R1-1 measured the cost
#: of believing: a human-chosen password is usually spelled with no symbol at all,
#: and ``&Secret1`` and ``Camel::Word9`` are both confined to this alphabet while
#: being credential material. The alphabet narrows the class; the parser and the
#: conditions in :func:`_is_type_expression` are what decide.
#:
#: ``[``/``]``/``(``/``)`` are deliberately absent: a value carrying one of them is
#: released by :data:`_EXPRESSION_CHARS` before this test runs — a PRE-EXISTING
#: release, identical at base and head, and not one this clause introduces.
_TYPE_ALPHABET = frozenset(
    "abcdefghijklmnopqrstuvwxyz" "ABCDEFGHIJKLMNOPQRSTUVWXYZ" "0123456789" "_<>,:&'."
)

#: Primitive type names, in every language whose source this pass reads.
#:
#: A primitive is what lets a generic's ARGUMENT prove itself a type without being
#: CamelCase: ``Vec<u8>``, ``Map<string, string>``, ``Optional[str]``. Without it
#: the argument rule would have to accept any lowercase word, and a value spelled
#: ``SomePassword<secret>`` would be read as a type.
#:
#: **A primitive proves a type only as an ARGUMENT of a parsed generic application**
#: (agent review R1-2). Several of these words are ordinary English in the languages
#: that use them — ``any``, ``void``, ``object``, ``null``, ``type`` — so an ungated
#: allowance released ``Pass<int>`` and ``Pass<any>``, a passphrase whose
#: argument happens to be one. The gate is enforced where the argument is read, in
#: :func:`_parse_type_expression`; a value with no argument list never reaches the
#: allowance at all, which is also what keeps a bare ``&Password1`` out.
_TYPE_PRIMITIVES = frozenset(
    {
        # Rust
        "bool",
        "char",
        "str",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "usize",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "isize",
        "f32",
        "f64",
        # TypeScript / JavaScript
        "string",
        "number",
        "boolean",
        "any",
        "unknown",
        "never",
        "void",
        "object",
        "symbol",
        "bigint",
        "undefined",
        "null",
        # Python
        "int",
        "float",
        "complex",
        "bytes",
        "bytearray",
        "list",
        "dict",
        "set",
        "tuple",
        "frozenset",
        "type",
        "None",
    }
)

#: How deep a nested type application may go before the value stops being read as
#: a type. ``Arc<Mutex<String>>`` is 2, ``Option<Vec<HashMap<K, V>>>`` is 3. This
#: is a bound on RECURSION — a pathological value must not drive the parser — and
#: not a claim about how deeply real annotations nest.
_TYPE_NESTING_LIMIT = 8

#: The spelling of a TYPE NAME: CamelCase, or a single capital with anything after
#: it. This is the same judgement the bare-name clause in
#: :func:`_value_is_not_a_credential` makes inline, named here because the type
#: parser needs it too and two spellings of one rule drift.
#:
#: A digit is ALLOWED here, unlike in that clause: a type name legitimately carries
#: one (``Base64``, ``Sha256``, ``Utf8``), and the digit test there exists to keep a
#: real AWS session token — a bare CamelCase run of digits and letters — out. A
#: value reaching this test has already had to parse as a type application, which
#: no session token does. **Where a digit is allowed is decided by
#: :func:`_carries_a_non_primitive_digit`, not by this pattern**: the release is
#: confined to the digit-free residual, so a digit-carrying name is read as a type
#: only when it is a primitive.
_TYPE_NAME = re.compile(r"[A-Z][A-Za-z0-9]*|[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*")

#: One IDENTIFIER in a value, for the digit confinement below: a name may carry
#: digits, and ``1`` alone (a const-generic argument) is deliberately not a match.
_TYPE_NAME_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: The stems a CREDENTIAL WORD begins with, matched against a type application's
#: BASE (agent review R1-2). A primitive argument is ordinary English in the
#: languages that use primitives — ``any``, ``void``, ``object``, ``null``, ``int``
#: — so an application whose base is spelled like a credential and whose argument is
#: a bare primitive (``Pass<int>``, ``Secret<str>``, ``Token<void>``) is a
#: passphrase, not an annotation. ``Pass`` is not a whole credential word, which is
#: why the match is a STEM and not :func:`is_credential_name`.
_CREDENTIAL_STEMS = (
    "pass",
    "passwd",
    "pwd",
    "secret",
    "token",
    "credential",
    "auth",
    "login",
    "apikey",
)

#: A qualified path with NO argument list: ``Sv::Secret``, ``collections::HashMap``.
#: Used only to refuse a value that is a path and nothing else — the spelling a person
#: reaches for when a credential carries ``::`` (agent review R1-1).
_TYPE_PATH_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+")


#: Qualifier words that make an otherwise ambiguous ``*_KEY``/``*_KEYS`` name a
#: CREDENTIAL name rather than a code one. ``PRIVATE_KEY`` is a secret;
#: ``env_keys``, ``class_key``, ``exclude_keys`` and ``TOKENS_OBTAINED_AT_KEY``
#: are variable names, and the value beside them is a reference to another
#: variable.
_KEY_QUALIFIERS = (
    "api",
    "private",
    "public",
    "signing",
    "encryption",
    "master",
    "access",
    "secret",
    "client",
    "auth",
    "session",
    "ssh",
    "rsa",
    "pgp",
    "gpg",
    "jwt",
    "webhook",
    "aws",
    "gcp",
    "azure",
    "openai",
    "anthropic",
    "github",
    "gitlab",
    "stripe",
    "slack",
    "npm",
    "pypi",
    "docker",
    "hugging",
)

#: Credential words that make a name strong on their own, whatever else it says.
_STRONG_CRED_WORDS = (
    "password",
    "passwd",
    "passphrase",
    "pwd",
    "secret",
    "credential",
    "credentials",
    "token",
    "tokens",
    "dsn",
)


def is_strong_credential_name(name: str) -> bool:
    """Whether a credential reading is the ONLY reading of this name.

    The split exists because the value proof that removed most of the
    ordinary-code rewrites (``key = key.strip()``, ``env_keys="OPENAI_API_KEY"``)
    also refused every credential VALUE with no digit in it — ``PASSWORD=
    swordfish``, ``token=abcdefghijklmnop``, ``AWS_SECRET_ACCESS_KEY=<26
    letters>`` — which is a leak, and the corpus is the specification for this
    control. Measured both ways: with the digit clause applied to every name the
    corpus's own positives escape; applied to none, the census returns to
    210 lines / 69 files from 28 / 13.

    So the proof is applied where the name is WEAK — ``key``, ``keys``, and
    composites whose qualifier is code-ish — and a strong name masks any opaque,
    non-expression, non-path value whatever it contains. The clauses that do not
    depend on digits (an expression, a quoted path, a bare filesystem path, a
    credential-less URL, a value that repeats its own name) apply to both.
    """
    segments = _qualified_segments(name)
    if not segments:
        return False
    # Judged on the name WITHOUT its environment qualifiers, the same reading
    # :func:`is_credential_name` takes: ``API_KEY_PROD`` is as strong as ``API_KEY``.
    lowered = "_".join(segments)
    if any(word in lowered for word in _STRONG_CRED_WORDS):
        return True
    if _is_compound_credential_name(segments):
        # A service-account key file or a webhook URL is a credential under ANY
        # value spelling; the weak-name digit proof would release a hook path.
        return True
    squashed = lowered.replace("_", "").replace("-", "")
    if squashed.endswith(("key", "keys", "keydata", "keystore")):
        # ``apikey``/``authToken``/``PRIVATE_KEY`` are credential names; ``envkeys``
        # and ``classkey`` are not, which is what the qualifier list decides.
        return any(qualifier in squashed for qualifier in _KEY_QUALIFIERS)
    return False


#: A PLACEHOLDER, not a credential. Masking ``$TOKEN`` hides the variable NAME the
#: model needs to fix the command, and registering it contains nothing. Detection is
#: still COUNTED for these (the notice is the signal for a bare value), so this is a
#: predicate over masking and registration alone.
# Keep the structural alternatives shared with the existing placeholder policy,
# but separate them from repeated characters and generic words. A DSN or CLI
# password can genuinely be one of those words/repetitions; releasing them there
# would weaken an existing credential shape rather than fix reference syntax.
_PLACEHOLDER_REFERENCE_BODY = (
    r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|"  # ${CI_JOB_TOKEN}, $GITLAB_TOKEN
    r"<[^<>]{1,40}>|"  # <password>
    r"%s|%\([a-z_]+\)s|"  # printf-style
    r"\{\{[^{}]{1,80}\}\}|"  # {{ … }}
    r"\[\[.*?\]\]"
)
_PLACEHOLDER_REFERENCE_SHAPES = re.compile(r"(?:" + _PLACEHOLDER_REFERENCE_BODY + r")")
_PLACEHOLDER_SHAPES = re.compile(
    r"^(?:" + _PLACEHOLDER_REFERENCE_BODY + r"|(.)\1{2,})$"  # ***, xxx, ...
)

_PLACEHOLDER_WORDS = frozenset(
    {
        "changeme",
        "change-me",
        "change_me",
        "example",
        "gitlab-ci-token",
        "nonemptystring",
        "notset",
        "password",
        "placeholder",
        "redacted",
        "replace-me",
        "secret",
        "token",
        "todo",
        "your-token-here",
    }
)


def is_placeholder_component(value: str) -> bool:
    """Whether a matched component is a PLACEHOLDER rather than a credential.

    ``${CI_JOB_TOKEN}``, ``$GITLAB_TOKEN``, ``<password>``, ``%s``, ``{{ … }}``,
    ``changeme``, ``gitlab-ci-token``, ``nonEmptyString``, a single repeated
    character. Two consequences, and they are different decisions:

    * it is never MASKED — the text stays readable, because the value IS the
      variable's name and the model needs it to fix the command;
    * it is never REGISTERED session-wide — there is nothing to contain.

    The DETECTION is still counted and still noticed: for a bare value the notice is
    the only signal there is, and a detector that went quiet on placeholders would
    also go quiet on a real credential spelled like one.
    """
    stripped = value.strip()
    if not stripped:
        return True
    if _PLACEHOLDER_SHAPES.match(stripped):
        return True
    return stripped.lower() in _PLACEHOLDER_WORDS


def _is_structural_placeholder_reference(value: str) -> bool:
    """A whole reference/usage token, never prose or a guessed encoded value.

    Assignment rules already preserve this syntax; unconditional DSN masking and
    the CLI guard previously destroyed it, so even a documented reference became
    a mask in the published copy. Known-value masking still runs first and wins
    if this exact spelling was independently registered as a real secret.

    No partial match, percent decoding, repeated-character or placeholder-word
    release belongs here. An unknown password byte-identical to admitted syntax
    remains indistinguishable from a reference under this existing contract.
    """
    if _PLACEHOLDER_REFERENCE_SHAPES.fullmatch(value) is None:
        return False
    # The older general policy tolerates incomplete shell-reference braces.
    # This narrower release needs a complete token: partial references can be
    # actual credentials and must retain their original DSN/CLI mask.
    return not value.startswith("$") or value.startswith("${") == value.endswith("}")


def _is_complete_brace_reference(value: str) -> bool:
    """A WHOLE ``${...}`` token, whitespace inside its braces included.

    The DSN rules must hand a COMPLETE reference to the release path rather than
    mask a prefix of it (agent review round 2, R2-1). The general predicate above
    spells the braced form as a bare identifier, so a reference written with a
    space inside -- ``${CI TOKEN}`` -- fails it and would be masked. The
    assignment rule already releases that exact string, so refusing it in the DSN
    shapes would be STRICTER than the policy they sit beside; this helper only
    makes the two agree.

    **Blast radius (stated because an earlier comment here claimed "this shape
    only" and was wrong).** It is OR'd into the guard of EVERY DSN drawing the
    userinfo value from group 2: :data:`dsn-password`,
    :data:`dsn-password-plain` and :data:`dsn-password-truncated`. Only the
    values those shapes were ALREADY going to mask can be affected, and only the
    whitespace/empty brace forms are newly released (``${CI TOKEN}``, ``${ }``,
    ``${}``); ``${ident}``, ``<…>`` and ``[[…]]`` were already released by the
    general predicate, and a nested or unterminated brace still is not. The
    helper is deliberately narrow for that reason: a single balanced ``${...}``
    with no nested brace.
    """
    return (
        value.startswith("${")
        and value.endswith("}")
        and value.count("${") == 1
        and "{".join(value.split("{")[1:]).count("{") == 0
        and value.count("}") == 1
    )


def _repeats_its_own_name(value: str, name: str) -> bool:
    """Whether the value is a REFERENCE to the name rather than a secret.

    ``"access_token": access_token``, ``exclude_keys=exclude_keys``,
    ``tokens=tokens_before``, ``TOKENS_OBTAINED_AT_KEY = "tokens_obtained_at"`` —
    the value is plumbing, and masking it mangles a line the agent may write back
    into a file. A credential never spells its own variable name.
    """
    value_norm = re.sub(r"[^a-z0-9]", "", value.lower())
    name_norm = re.sub(r"[^a-z0-9]", "", name.lower())
    if not value_norm or not name_norm:
        return False
    return value_norm in name_norm or name_norm in value_norm


def _carries_a_non_primitive_digit(value: str) -> bool:
    """Whether any NAME in ``value`` carries a digit without being a primitive.

    The release is confined to the DIGIT-FREE residual, and this is the
    enforcement of that half of the condition: a digit is read as a type's only
    where it belongs to a primitive type name (``u8``, ``i32``, ``f64``), because
    ``Option<Vec<u8>>`` is a real annotation and no human password is spelled
    ``u8``. Everywhere else a digit is exactly what separates a chosen password
    from a type spelling: ``Ident<Ident7>`` and ``Ident7<Ident>`` are released
    WHOLE by an arm that ignores this, with no hit at all — the dangerous
    direction, and one the corpus had no row for (agent review R1-1).

    The cost is the false positive this re-admits, deliberately: ``Option<Sha256>``
    is a real type name and is now masked. That is the safe direction — the same
    class the clause exists to *reduce* rather than to eliminate — and masking a
    type is strictly better than releasing a credential.
    """
    for token in _TYPE_NAME_TOKEN.findall(value):
        if any(char.isdigit() for char in token) and token not in _TYPE_PRIMITIVES:
            return True
    return False


def _is_type_leaf_name(segment: str) -> bool:
    """Whether a path segment is spelled as a TYPE name rather than a word.

    This is the existing CamelCase judgement, reused: a type's own name begins
    with a capital (``String``, ``HashMap``, ``Foo``) or is a single capital
    (``T``, ``K``), and a language primitive is in :data:`_TYPE_PRIMITIVES`. A
    lowercase word is neither, which is what keeps ``Foo<word>`` out.
    """
    if not segment:
        return False
    if segment in _TYPE_PRIMITIVES or segment == "_":
        return True
    return bool(_TYPE_NAME.fullmatch(segment))


def _parse_generic_argument(text: str, index: int, end: int, depth: int) -> tuple[bool, int, bool]:
    """Parse one generic argument: a lifetime, a const integer, or a type.

    The third value says whether the argument is evidence that the enclosing
    value is a TYPE. A lifetime and a const-generic integer are both legal
    arguments (``Cow<'a, str>``, ``GenericArray<u8, N>``) but neither is proof on
    its own, which is why the caller requires at least one argument that is.
    """
    if index < end and text[index] == "'":
        index += 1
        start = index
        while index < end and (text[index].isalnum() or text[index] == "_"):
            index += 1
        return (index > start), index, True
    if index < end and text[index].isdigit():
        while index < end and text[index].isdigit():
            index += 1
        return True, index, False
    return _parse_type_expression(text, index, end, depth)


def _parse_type_expression(text: str, index: int, end: int, depth: int) -> tuple[bool, int, bool]:
    """Parse ONE type expression from ``text[index:end]``.

    The grammar is the one real annotations are written in, and it is checked on
    the WHOLE value rather than searched inside it. That is the load-bearing
    part: a credential that merely contains an angle bracket does not parse as a
    type, and the parser has to run out of characters at the same place the value
    does.

    Returns ``(parsed, next_index, is_a_type_name)``, where the last element says
    whether what was parsed is spelled as a type NAME — the distinction the
    caller uses to reject ``abc::def`` and ``Foo<word>``.

    **An unterminated argument list is accepted**, and that is the common case
    rather than an edge: the assigned-value group cannot cross whitespace, so
    ``HashMap<String, String>`` reaches this rule as ``HashMap<String`` and
    ``Option<Vec<u8>>`` as ``Option<Vec<u8``. The value is therefore allowed to
    run out of characters inside a generic, provided the arguments it did carry
    are types — which is what an annotation looks like when it is cut at a
    delimiter, and what no credential-shaped value looks like.
    """
    if depth > _TYPE_NESTING_LIMIT:
        return False, index, False
    # An optional reference marker, with its optional lifetime: ``&``, ``&'a``.
    while index < end and text[index] == "&":
        index += 1
        if index < end and text[index] == "'":
            index += 1
            while index < end and (text[index].isalnum() or text[index] == "_"):
                index += 1
    start = index
    while index < end and (text[index].isalnum() or text[index] == "_"):
        index += 1
    if index == start:
        return False, index, False
    segments = [text[start:index]]
    while text.startswith("::", index):
        index += 2
        segment_start = index
        while index < end and (text[index].isalnum() or text[index] == "_"):
            index += 1
        if index == segment_start:
            return False, index, False
        segments.append(text[segment_start:index])
    # Only the LEAF has to be a type name: ``std::collections::HashMap`` is
    # spelled with lowercase module segments, and demanding case from them would
    # miss every qualified path in real code.
    is_a_type_name = _is_type_leaf_name(segments[-1])
    if index < end and text[index] == "<":
        index += 1
        argument_is_a_type = False
        argued = False
        argument_names_are_types = True
        while index < end:
            argument_start = index
            parsed, index, argument_is_a_type_here = _parse_generic_argument(
                text, index, end, depth + 1
            )
            if not parsed:
                return False, index, is_a_type_name
            argued = True
            if argument_is_a_type_here:
                argument_is_a_type = True
            elif not _is_type_leaf_name(text[argument_start:index]):
                # A lowercase word that is NOT a type name: ``Foo<word>``. A
                # PRIMITIVE is a type name here, which is how ``Vec<u8>`` passes —
                # and the allowance is spent only where an argument list was
                # actually parsed.
                #
                # The WHOLE slice is read here, and that is deliberate (the family
                # hunt's site 6). This line is reached only when the argument parsed as
                # a NON-type, so it can only ever MASK — a whole-string read in the
                # safe direction. A previous round claimed that token-splitting it
                # would RELEASE qualified arguments; that claim has NO witness and is
                # withdrawn. Patching this line to split the slice on ``::`` and accept
                # any token moved the final verdict for 0 of 400 candidate values (and
                # 0 in the reviewer's own 4752- and 1080-candidate sweeps): a
                # ``::``-qualified slice that IS a type name is consumed as a type
                # upstream and never arrives here. Leaving the whole-slice read is
                # still the right call; the reason is that it is harmless, not that
                # splitting it would leak (agent review R4-2).
                argument_names_are_types = False
            if index < end and text[index] == ",":
                index += 1
                continue
            if index < end and text[index] == ">":
                index += 1
            break
        if not argued or not argument_names_are_types:
            # ``Foo<>`` (nothing to prove) or ``Foo<word>`` (a word is not a type):
            # neither is an application, so neither is released.
            return False, index, is_a_type_name
        if not argument_is_a_type:
            # ``Foo<word>`` — a generic application whose arguments are not
            # types. That spelling is exactly how a person writes a passphrase
            # with angle brackets in it, so it is NOT released.
            return False, index, is_a_type_name
        # The BASE's own verdict is NOT overwritten here, and that is the second
        # half of R1-1: forcing it True released a lowercase base (``foo<Bar>``,
        # ``abc::def<Bar>``, ``Correcthorse<Battery7>``) under a strong credential
        # name. Only the argument is new evidence; a generic spelling does not
        # make a word-shaped base into a type.
    return True, index, is_a_type_name


def _type_token_segments(token: str) -> tuple[str, ...]:
    """EVERY name a type token is spelled with, markers and qualification stripped.

    A token in this grammar carries things beside its own name: a ``::``
    qualification (``foo::bar::Baz``) and a reference marker (``&``, ``&&``). Both are
    SPELLING, and every guard here that decides a release on what a token is CALLED has
    to read the same part of it.

    **A POSITION, not a SITE, is what this returns — and that is the lesson of the
    fifth round on this clause.** R1-1 was a digit position; R1-2 and R2-1 read the
    ARGUMENT where the fact was the base; R3-1 read the WHOLE BASE where the fact is the
    leaf; R4-1 read the FIRST and LAST segments where the fact is ANY segment. The three
    earlier fixes each widened a read at a call SITE and then enumerated SITES — and
    R4-1 hid INSIDE site 1, one the enumeration marked FIXED, because a site can be
    named correctly while the window it reads is still narrower than the vocabulary it
    refuses. So this returns the whole segment set rather than one leaf: a consumer that
    tests every entry cannot read a narrower window than the vocabulary it refuses, and
    a positional omission is then structurally impossible rather than enumerated away.

    One helper rather than a ``split`` per call site, because the two release-side tests
    in :func:`_is_type_expression` are the SAME extraction
    (:func:`_base_is_a_credential_stem` and :func:`is_credential_name`), and a fix
    applied to one of them and not the other is exactly the miss R3-1 was.

    The token's OWN spelling leads the tuple, so a consumer keeps the whole-string read
    the first-segment test used to provide (``startswith`` on the whole token can only
    see segment 0) while gaining the interior ones.

    Only ``::`` and ``&`` are stripped, and that is the whole REACHABLE set: the
    assigned value's own grammar excludes whitespace, so a lifetime reference can only
    arrive FUSED to the name it qualifies, and a fused lifetime is not separable from
    that name by any split — there is no marker left to cut on. A reference to a
    primitive therefore still reads as that primitive, which is what keeps ``&str``
    released.
    """
    stripped = token.lstrip("&")
    # ``dict.fromkeys`` de-duplicates while keeping the order, so a single-segment token
    # (``Pass``, ``&str``) yields one entry rather than the same name twice.
    return tuple(dict.fromkeys((stripped, *stripped.split("::"))))


def _base_is_a_credential_stem(base: str) -> bool:
    """Whether a type application's BASE is spelled like a credential word.

    It decides the release on the BASE alone, whatever the argument is (agent
    review R1-2, R2-1). ``Vec<u8>``, ``Map<string, string>`` and ``Arc<Mutex<str>>``
    keep their release because a type's own base is a type name; a base a person
    reaches for when they choose a password — ``Pass``, ``Passphrase``, ``Passkey``,
    ``Passwd``, ``Secret``, ``Token``, ``Auth``, ``Login``, ``ApiKey`` — does not,
    because a passphrase over such a base is a chosen value far more often than it
    is an annotation, and a credential released is worse than a type masked.

    **The test is on the BASE and not the argument, and that is the lesson of two
    review rounds.** R1-2 gated this on a bare primitive argument and so released
    ``Pass<int>``; R2-1 then shipped the same inversion one spelling over and
    released ``Pass<Phrase>``, ``Auth<Token>`` and ``Pass<Vec<u8>>`` whole, with no
    hit. Any later widening of the ARGUMENT grammar must not be able to re-open this
    class, which is what putting the refusal on the base buys.

    **The base is read as EVERY one of its ``::`` segments** (agent reviews R3-1 and
    R4-1), because the discriminating fact is the NAME the token denotes and a
    qualification hides that name behind a path: a qualified spelling whose ANY segment
    is in :data:`_CREDENTIAL_STEMS` is that credential word with a namespace attached,
    and each narrower window released a whole class with NO hit — so the value was not
    even registered for the exact-value pass.

    The windows, and what each one cost, because the series is the point:

    * the WHOLE BASE alone released the qualified class — 360 of 360 combinations of 5
      module prefixes, 12 stem leaves and 6 argument shapes (R3-1), and the
      no-argument spelling (a bare qualified path) released through the
      path-convention branch too;
    * the whole base PLUS its LEAF fixed that and still released a stem in an INTERIOR
      segment — ``foo::Pass::Word``, ``std::Secret::String<Vec<u8>>``, ``&Pass::Word``,
      504 of 504 in the round-4 grid (R4-1) — because ``startswith`` on the whole base
      can only ever match segment 0 and the leaf read takes ``rsplit("::", 1)[-1]``, so
      every segment between the two was invisible to BOTH. That is the whole reason this
      reads an extraction of the full segment set instead: the miss was a POSITION
      inside a call site the R3-1 enumeration had marked fixed, not another site.

    Either test can only ever refuse a release, so widening the window cannot trade
    containment back — which is why every segment is read rather than the two the last
    finding happened to name.

    A stem match is deliberately blunt: it only ever REFUSES a release, so the cost
    of a false hit is a masked type, which is the direction this clause trades in.
    """
    return any(
        part.lower().startswith(stem)
        for part in _type_token_segments(base)
        for stem in _CREDENTIAL_STEMS
    )


def _is_type_expression(value: str) -> bool:
    """Whether a matched value is a TYPE ANNOTATION rather than a credential.

    **Why this exists.** ``api_key: Option<String>`` is a Rust struct field, and
    the assignment rule read the generic type as the value of a credential-shaped
    name: ``api_key`` is a credential name, the type is 14 characters of opaque
    text to the value test, and the name is STRONG, so the value proof returned
    ``False`` and the type was masked. Two of those in one file escalated to a
    rotation demand that stopped a release, which is the cost this exists to
    prevent — a guard that asks an operator to rotate a credential on a type
    annotation is not one anybody can safely learn to ignore.

    **Why the test is a parse and not a shape.** The cheap discriminators — "the
    value contains an angle bracket", "the value does not contain a digit" — are
    both wrong in the dangerous direction: a passphrase is free to contain either,
    and each cheap test releases a whole class of real values with it. So the
    value is read with the grammar real annotations are written in, on the whole
    value, and it is released only when every character of it belongs to that
    grammar: a reference, a path, and balanced generic arguments that are
    themselves types.

    **The named residual, and it is accepted deliberately.** A value spelled
    exactly as ``Ident<Ident>`` — capitals on both sides, no other symbols — is
    read as a type. ``DB_PASSWORD=Pass<Word>`` is therefore released. That is the
    same residual class the neighbouring clauses already carry, and it is bounded
    by construction: no issuer's alphabet contains ``<`` or ``>`` (base64url, hex,
    JWT and UUID all exclude them), every vendor prefix is lowercase, and a
    human-chosen password must additionally be spelled with capitals on BOTH the
    base and the argument and carry **no digit, no symbol and no word break**.
    A credential that meets all of that is not distinguishable from a type by
    spelling at all, so it is recorded here rather than guessed at.

    **The confinement is ENFORCED, not just documented** (agent review R1-1, R1-2).
    Every condition the release is stated to have is a check this function runs,
    because the first implementation documented four and enforced one: a digit on
    either side of the angle brackets, a lowercase base, and a bare ``::`` path each
    released the value WHOLE with NO hit at all. The conditions, in the order they
    are checked:

    * **no symbol** — the ``_TYPE_ALPHABET`` membership test below, and it is
      necessary rather than sufficient: a symbol-less password is confined to the
      alphabet too;
    * **no digit** — :func:`_carries_a_non_primitive_digit`, which allows a digit
      only inside a primitive name, so ``Option<Vec<u8>>`` still parses and
      ``Ident<Ident7>`` does not;
    * **no word break** — the base and every argument must each be a single
      :data:`_TYPE_NAME` token, and the base's own verdict is no longer overwritten
      by the generic that follows it (``foo<Bar>`` is a word, not a type);
    * **no bare path** — a value that is a ``::`` path and NOTHING else is refused,
      so ``Sv::Secret`` is not released; only an attached argument list
      (``collections::HashMap``) is evidence enough.

    A separate release sits underneath this clause and is NOT its doing: a value
    carrying ``[``, ``]``, ``(`` or ``)`` is released earlier by the pre-existing
    expressions clause — ``DB_PASSWORD=x(y)``, ``a[b]`` and ``P@ss(w)0rd`` are
    released identically at base and head — which is the same
    "the type alphabet is not a credential's alphabet" gap and is recorded here
    rather than claimed away.

    What remains released is therefore the digit-free, symbol-free, single-token,
    application-or-bare-name spelling — and nothing wider. The price is taken in the
    safe direction: a digit-carrying type name (``Option<Sha256>``) is now masked,
    which is the false positive this clause *reduces* rather than one it eliminates.
    """
    if not value:
        return False
    if not any(char in value for char in "<:&"):
        # No type-ONLY character. A bare word or path here is indistinguishable
        # from a credential by spelling, and the CamelCase clause above already
        # releases the bare TYPE NAME spelling, so nothing is owed to this case.
        return False
    if not set(value) <= _TYPE_ALPHABET:
        return False
    if _carries_a_non_primitive_digit(value):
        return False
    base = value.split("<", 1)[0]
    if _base_is_a_credential_stem(base):
        # A credential-stem base refuses the release WHATEVER the argument is
        # (agent review R2-1). Qualifying this with a bare-primitive-argument test
        # read the discriminating fact in the wrong place, and it is the same
        # mistake R1-2 made one spelling over: the BASE is what says a person chose
        # this value, and an argument that is a CamelCase name (``Pass<Phrase>``) or
        # a nested application (``Pass<Vec<u8>>``) is no more proof of a type than
        # ``int`` was — yet every such spelling was released whole, with no hit,
        # while the qualifier stood. NO primitive-carrying base in the paired tables is
        # a stem, and that is the property this refusal has: the claim is about EVERY
        # ``::`` SEGMENT of the base (agent review R3-3 corrected this sentence once, and
        # R4-1 is the reason the correction is now about segments rather than a single
        # one — it read as a property of types, and R3-1 lived underneath exactly that
        # reading, while R4-1 lived underneath the narrower "LAST segment" one). A type's
        # own base is not spelled as a credential word in any of its segments, so
        # ``Vec<u8>``, ``Option<Vec<u8>>`` and ``Arc<Mutex<String>>`` keep their release:
        # the refusal sits on the BASE and is silent about the argument,
        # which is the direction that cannot trade containment back.
        return False
    if any(is_credential_name(part) for part in _type_token_segments(base)):
        # The BASE is a credential WORD, whatever the arguments are (agent review
        # R1-2): ``Pass<int>``, ``Pass<any>``, ``Token<void>``, ``Secret<str>``. A
        # type's base is not spelled as a credential word in the paired tables —
        # ``Vec``, ``Option``, ``HashMap``, ``String`` and every custom type name are not
        # (the R3-3 correction applies to this sentence too, and R4-1 widens it: the
        # property is about every ``::`` SEGMENT of the base, not its leaf) — so this rejects
        # the class the argument grammar alone cannot, and it does it on the base
        # rather than on the argument, which is what keeps a real annotation over a
        # primitive (``Vec<u8>``, ``Option<Vec<u8>>``) released.
        # EVERY segment is read through the same helper as the stem test above (agent
        # reviews R3-1 and R4-1): these are the two release-side extractions of the SAME
        # slice, and passing a NARROWER window to one of them is what left the qualified
        # class, and then the interior-segment one, released. ``base`` is deliberately
        # reused rather than re-split so the two cannot drift apart again, and the helper
        # returns the full segment set so a positional gap cannot be introduced at
        # either site.
        return False
    path = _TYPE_PATH_RE.fullmatch(value)
    if path:
        # A qualified path and NOTHING else: ``Sv::Secret``, ``collections::HashMap``.
        # The conditions above do not reach this spelling (no digit, one token per
        # segment, a type-shaped leaf), and a person writing a credential with a path
        # separator reaches for exactly it, so the path must obey the MODULE-PATH
        # CONVENTION to be a type: every segment but the leaf is lowercase (
        # ``std::collections::HashMap``), because a namespace segment is never
        # CamelCase. ``Sv::Secret`` and ``Camel::Word9`` violate it and mask
        # (agent review R1-1); ``std::collections::HashMap`` keeps its corpus row.
        segments = value.split("::")
        if any(seg != seg.lower() for seg in segments[:-1]):
            return False
    parsed, index, is_a_type_name = _parse_type_expression(value, 0, len(value), 0)
    return parsed and index == len(value) and is_a_type_name


#: A snake_case WORD: lowercase letters, digits and underscores, carrying at least
#: one underscore. Deliberately narrower than "identifier-shaped", which is what the
#: first cut of this refusal used and what agent review round 1 (R1-1) caught: a
#: 32-character hex key (`AES_KEY=abcdef0123456789…`) IS identifier-shaped, so the
#: broad form refused it outright — masked=False, registered=False — i.e. a real
#: credential left in the clear, conditioned on the key's first character. The
#: underscore is the discriminator: it marks a compound NAME (`bucket_v4`,
#: `schema_registry`) rather than an opaque token, and no hex or base64 blob the
#: table cares about carries one in that position.
_WORD_SHAPED_VALUE = re.compile(r"[a-z][a-z0-9_]*_[a-z0-9_]*")

#: How many digit characters a word-shaped value may carry and still be read as a
#: name. A version suffix (`_v4`) has one; a hex digest of the same alphabet has
#: many, which is the second half of the R1-1 exclusion.
_WORD_SHAPED_MAX_DIGITS = 2

#: And how long it may be. Names are short; opaque secrets are not.
_WORD_SHAPED_MAX_LEN = 32

#: The same declared class on its OTHER join: lowercase words joined by hyphens,
#: carrying at least one (``some-kebab-flag``, ``is-clm-2-enabled``). A lowercase
#: hyphenated phrase is how a readable IDENTIFIER is spelled on the surface this
#: pass reads most — a LaunchDarkly flag key, a kebab-case slug, an item id in a
#: URL — and under an AMBIGUOUS name it is a NAME for the same reason the
#: underscore spelling is: the separator marks a compound name rather than an
#: opaque token, and no hex or base64 blob the table cares about carries one in
#: that position. The anchors mirror :data:`_WORD_SHAPED_VALUE` deliberately —
#: a lowercase letter first (``2fa-backup-codes`` keeps its mask), the same
#: alphabet — so the two joins cannot drift into two classes.
_WORD_SHAPED_VALUE_HYPHEN = re.compile(r"[a-z][a-z0-9-]*-[a-z0-9-]*")


def _is_readable_hyphen_phrase(value: str) -> bool:
    """The declared readable hyphen phrase class, caps included, as ONE judgement.

    WHY A FUNCTION rather than the inline spelling the underscore clause uses:
    THREE sites release on this class — the weak-name value proof, the query
    guard, and the assignment rule's deference to a query spelling — and the
    boundary has to be one predicate so a widening cannot move one site without
    the others. The released set is MEASURED, not listed (``_RELEASED_WORD_SHAPED``
    in the secrets tests freezes it over a declared corpus in both directions):
    a loosening releases a probe and reds, a tightening masks one and reds.

    An ISSUER-PREFIXED value is refused even when its spelling satisfies the
    class: ``key=glpat-<name>`` and ``key=sk-<name>`` were measured moving
    masked->released when the class was judged on spelling alone (agent review
    R1-2), and those values are the vendor rule's to handle. The refusal reuses
    the vendor rule's OWN pattern rather than a retyped prefix list, so the two
    cannot drift about what a prefix is.
    """
    return (
        _VENDOR_PATTERN.search(value) is None
        and len(value) <= _WORD_SHAPED_MAX_LEN
        and sum(char.isdigit() for char in value) <= _WORD_SHAPED_MAX_DIGITS
        and _WORD_SHAPED_VALUE_HYPHEN.fullmatch(value) is not None
    )


#: Programming-language keywords and literals. A value exactly equal to one of
#: these is CODE, never a credential value, whatever credential word sits beside it.
#:
#: MEASURED FAILURE (session 6ccea512c372, 2026-10-21): the table read
#: ``if s.get("type")=="kubernetes.io/service-account-token": continue`` as an
#: assignment on the name ``service-account-token``, masked the value ``continue``,
#: and REGISTERED it — so every later occurrence of the keyword in that session was
#: rewritten: the replayed transcript of the bash call, the new ``bash``/``eval``
#: calls the model wrote from that corrupted history, and the MCP arguments built
#: from it. The executed cells died with ``NameError: name 'redacted' is not
#: defined``, and the transcript no longer showed what had really run. That damage
#: outlives the line that caused it, which is why the release is on the VALUE (the
#: rule that masked it is irrelevant) and why :func:`is_registerable_component`
#: refuses the same class independently of which rule matched.
#:
#: ACCEPTED RESIDUAL, stated rather than implied: a real credential whose ENTIRE
#: value is literally one of these words (``PASSWORD=return``) is no longer masked
#: by a name-driven rule. Every rule that recognises a credential by its own
#: spelling (DSN, bearer, PEM, vendor-prefixed) is untouched, and the exact-value
#: pass still masks the value once the session knows it. The cost of the other
#: direction is the incident above: a keyword deleted from every later line of code.
_CODE_KEYWORD_VALUES = frozenset(
    {
        "break",
        "continue",
        "pass",
        "return",
        "raise",
        "yield",
        "else",
        "elif",
        "try",
        "finally",
        "except",
        "None",
        "True",
        "False",
        "null",
        "nil",
        "undefined",
        "await",
        "lambda",
        "assert",
        "global",
        "nonlocal",
        "del",
        "import",
        "from",
        "as",
        "with",
        "def",
        "class",
        "func",
        "not",
        "and",
        "or",
        "in",
        "is",
    }
)

#: The DNS-1123 label cap, in ONE place: the label pattern below is built from it
#: and :func:`_is_dns_name` checks its hyphenated segments against it. Kubernetes
#: spells object names in this grammar, and a Secrets Manager key path uses it per
#: segment, so a lowercase run with a 70-character segment is not a name even
#: though it carries no character a name cannot (QA round 2, Q2-1).
_DNS_LABEL_MAX_CHARS = 63

#: One DNS-1123 label: lowercase alphanumerics with interior hyphens, at most
#: :data:`_DNS_LABEL_MAX_CHARS` characters, never opening or closing with a hyphen.
_DNS_LABEL = rf"[a-z0-9](?:[a-z0-9-]{{0,{_DNS_LABEL_MAX_CHARS - 2}}}[a-z0-9])?"

#: An identifier joined by PATH or DOT separators: ``user-dashboard/secrets-qa``,
#: ``auth-svc.cluster.local``. A slash or a dot is structure no passphrase carries.
_DNS_PATH_SHAPED = re.compile(rf"{_DNS_LABEL}(?:[./]{_DNS_LABEL})+")

#: The same grammar joined by hyphens alone, written as RUNS of ``[a-z0-9]+``
#: rather than as ``_DNS_LABEL`` segments. ``-`` is BOTH the separator and a legal
#: interior character of a label, so the label form made every hyphen of a failing
#: ``fullmatch`` an ambiguous split point and backtracked exponentially: measured
#: 0.30s at 37 characters, 3.1s at 45, no return at 60 — on a pass that scans
#: arbitrary tool output, where a fetched page or a read file supplies the token.
#: A run cannot consume the separator, so each hyphen is crossed exactly once and
#: the match is linear. The per-label cap is NOT in this pattern either — adding it
#: back as ``_DNS_LABEL`` segments reintroduces the ambiguity — so
#: :func:`_is_dns_name` checks the segments the run produced against
#: :data:`_DNS_LABEL_MAX_CHARS` after the match. Kubernetes caps the whole object
#: name at 253 characters; a SINGLE label is capped at 63, and a value with a
#: longer segment is a credential (or a phrase) that merely looks like a name.
_DNS_HYPHENATED = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")

#: The segments that make a hyphenated identifier a RESOURCE name rather than a
#: readable phrase: workload and environment qualifiers. This set IS the deviation
#: from the brief's ``three or more hyphens`` boundary, and the measurement forced
#: it: a hyphen count cannot separate a Kubernetes name from the passphrase-shaped
#: corpus positive (``api_key=<a three-hyphen readable phrase>``) that must keep
#: masking, while the reported false positives — ``auth-svc-qa``,
#: ``risk-assessment-svc-qa``, ``auth-svc-user-directory-dashboard-secret`` — all
#: carry one of these segments. The qualifier is what an operator means by "that is
#: the name of a thing in the cluster", and it is measured against the corpus in
#: both directions in ``tests/unit/secrets/test_redaction_code_safety.py``.
_K8S_QUALIFIER_SEGMENTS = frozenset(
    {
        "blue",
        "canary",
        "cm",
        "config",
        "configmap",
        "deploy",
        "deployment",
        "dev",
        "gateway",
        "green",
        "ingress",
        "job",
        "ns",
        "pod",
        "pods",
        "prod",
        "qa",
        "sa",
        "secret",
        "secrets",
        "service",
        "staging",
        "svc",
        "test",
    }
)


#: A canonical lowercase UUID. This is the ONE shape excluded from
#: :func:`_is_dns_name`, and it is excluded because the module already holds the line
#: the other way: a UUID is an opaque CREDENTIAL value, not a name, and the readable
#: class's digit cap exists precisely so UUIDs stay masked and contained (see the
#: ``_is_readable_hyphen_phrase`` clauses). It satisfies the hyphenated DNS grammar
#: exactly — ``550e8400-e29b-41d4-a716-446655440000`` is even a legal Kubernetes name —
#: so a grammar-only refusal would silently stop containing every UUID password in
#: the corpus (pinned by ``test_a_weak_name_still_masks_an_opaque_value``).
_UUID_SHAPED = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _is_dns_name(value: str) -> bool:
    """Whether ``value`` is spelled in the DNS-1123 NAME grammar in ANY form.

    PURE grammar, with NO qualifier judgement and NO credential carve-out: a PATH
    or DOTTED identifier, or a hyphen-joined run whose every segment is a legal
    label (at most :data:`_DNS_LABEL_MAX_CHARS` characters). This is the
    REGISTRATION refusal's predicate (:func:`is_registerable_component`), and it
    is wider than :func:`_is_identifier_shaped_name` on purpose.

    The qualifier vocabulary only decides whether the MASK is released in place.
    Containment is the other direction and cannot depend on it: a name-driven rule
    fires on ``secret: <object name>`` for every Secret in a cluster, and a name
    outside the vocabulary promoted here was session-wide — the amplifier this
    release exists to remove, reproducing for ten of nineteen realistic names
    before this clause.

    The VENDOR and UUID carve-outs this predicate used to carry are gone, and the
    reason is that they answered a different question than the one this function
    asks. Both shapes are OPEN-ENDED — ``glpat-<name>`` and a canonical UUID
    satisfy this grammar — and both must keep their containment, but that is a
    judgement about the value's EVIDENCE, not about how it is spelled. Held here,
    the carve-out made the grammar answer ``False`` for a vendor-shaped NAME
    (``npm-registry``, ``hf-access-token``, ``sk-learn-model``), so the
    registration gate read "not a name" and PROMOTED it: the same session-wide
    amplifier the whole clause exists to remove, still open for every Secret whose
    name opens with a vendor prefix (agent review R2-1). The gates now decide, and
    both exclusions live in them, stated where they are applied:

    * :func:`is_registerable_component` refuses a DNS-shaped value from a
      name-driven rule unless the EVIDENCE says otherwise: a vendor TOKEN (the
      vendor rule's own judgement, which releases a spelled prefix followed by a
      NAME — see :func:`_is_vendor_token`), a canonical UUID, or a vendor SPELLING
      the rule's match ASSIGNED rather than referenced (an ``=`` operator types a
      token, a ``:`` label names an object — see
      :func:`_carries_assignment_operator`);
    * :func:`_is_identifier_shaped_name` keeps both exclusions, so a vendor token
      stays masked in place and a UUID stays contained.

    The LABEL CAP is checked on the split rather than in the pattern: spelling the
    hyphen form as ``_DNS_LABEL(?:-_DNS_LABEL)+`` makes every hyphen of a FAILING
    ``fullmatch`` an ambiguous split point (0.30 s at 37 characters, no return at
    60 — the R1-2 hazard), so the linear run form matches first and the cap is a
    linear pass over the segments it already produced.
    """
    if not value:
        return False
    if _DNS_PATH_SHAPED.fullmatch(value) is not None:
        return True
    if _DNS_HYPHENATED.fullmatch(value) is None:
        return False
    return all(len(segment) <= _DNS_LABEL_MAX_CHARS for segment in value.split("-"))


def _is_code_keyword_value(value: str) -> bool:
    """Whether ``value`` is a programming-language keyword or literal.

    ONE predicate for the masking release and the registration gate, because the
    incident was the pair: the keyword was masked, then promoted to a session-wide
    redaction, and only the second step made it survive into later turns.
    """
    return value in _CODE_KEYWORD_VALUES


def _is_identifier_shaped_name(value: str) -> bool:
    """Whether ``value`` is spelled as a DNS-1123 NAME rather than a credential.

    Two spellings qualify, both carrying structure a passphrase does not:

    * a PATH or DOTTED identifier (a slash or a dot joins the segments), which is
      how a Secrets Manager key path (``user-dashboard/secrets-qa``) and a cluster
      hostname are spelled;
    * a HYPHEN-joined identifier carrying a workload/environment qualifier
      segment, which is how Kubernetes object names are spelled
      (``auth-svc-qa``, ``auth-svc-user-directory-dashboard-secret``).

    Deliberately NOT released: a single lowercase word (``swordfish``), an
    underscore-joined phrase, and a hyphenated phrase with no qualifier — the
    passphrase-shaped corpus positives that spell such a phrase after ``DB_PASSWORD``
    or ``api_key`` stay masked. Issuer-prefixed values are
    refused here too: ``glpat-<name>`` satisfies the DNS grammar, and it belongs to
    the vendor rule, which knows what it is.

    ACCEPTED RESIDUAL: a real credential spelled as an identifier with a qualifier
    segment (a password that is literally ``prod-secret``) is read as a name and
    released by name-driven rules. It is still masked by every spelling-evidence
    rule (DSN, bearer, PEM, vendor) and is masked by exact value once known. The
    opposite cost — deleting the k8s Secret name an agent needed, and registering
    it so every later line lost it too — is the incident this clause exists for.

    This predicate releases the MASK only, and only inside the qualifier
    vocabulary. CONTAINMENT is the other gate (:func:`is_registerable_component`),
    which refuses a DNS-shaped value from a name-driven rule: a Secret name with no
    qualifier segment is still masked IN PLACE by the name-driven assignment rule
    that fires on ``secret: <name>``, but it is never registered, so the marker
    never becomes the session's word for that name and every later occurrence is
    readable again. The two OPEN-ENDED shapes the grammar accepts keep their
    containment through that gate's own exclusions — :func:`_is_vendor_token`
    (a vendor PREFIX alone is not enough; ``npm-registry`` is a name) and
    :data:`_UUID_SHAPED` — and the exclusions are repeated here because a released
    vendor token would be published, while a vendor-shaped NAME released here costs
    one masked line.
    """
    if not _is_dns_name(value):
        return False
    # A vendor SPELLING is never a name here, whatever its tail reads like: the
    # in-place release deletes a VALUE the agent needed to read, and a value that
    # opens with an issuer prefix satisfies the grammar while being a credential
    # (``glpat-<name>``). The token/name split the CONTAINMENT gate draws is
    # deliberately not repeated: masking a vendor-shaped name in place once is
    # recoverable, publishing a released vendor token is not.
    if _VENDOR_PATTERN.search(value) is not None:
        return False
    # A UUID is an opaque credential, never a name — see :data:`_UUID_SHAPED`.
    if _UUID_SHAPED.fullmatch(value) is not None:
        return False
    if _DNS_PATH_SHAPED.fullmatch(value) is not None:
        return True
    return bool(set(value.split("-")) & _K8S_QUALIFIER_SEGMENTS)


def _value_is_not_a_credential(value: str, *, name: str, strong: bool) -> bool:
    """Whether a matched value must NOT be masked, and why.

    ``strong`` relaxes the DIGIT-shaped clauses only (see
    :func:`is_strong_credential_name`); everything that identifies an
    expression, a reference or a path applies to every name.

    These are the shapes ordinary code puts on the right of ``=``: a call
    (``_tokens(query)``), a subscript (``started["token"]``), a tuple/collection
    literal (``("a", "b")``), a private reference (``_node_order``), a dotted
    attribute path, a value that repeats the name it is assigned to. None of them
    is a credential, and masking one mangles the line the agent is reading.
    """
    if is_placeholder_component(value):
        return True
    # CODE and NAMES first: the two clauses below are the measured releases for the
    # session-poisoning incident (a keyword registered as a credential, and k8s /
    # Secrets Manager names deleted from later output). They sit before every
    # name-strength arm because neither judgement is about the name: a keyword is
    # not a credential value under ANY name, and an identifier-shaped name is not a
    # secret under any name either. See each predicate for the measurement and the
    # residual it accepts.
    if _is_code_keyword_value(value):
        return True
    if _is_identifier_shaped_name(value):
        return True
    if any(char in value for char in _EXPRESSION_CHARS):
        return True
    # A token spelled the way a stored secret's NAME is spelled (caps, digits and at
    # least one underscore) is a NAME under ANY credential word, weak or strong. This
    # sits BEFORE the ``strong`` arms below on purpose: ``strong`` relaxes the
    # digit-shaped clauses, and a name is not a digit-shaped value.
    #
    # The measured failure: the secret-sink refusal prints a ``secret:`` line naming the
    # store entry it refused, which is a ``credential-assignment`` under the strong name
    # ``secret``. The line was masked, and — worse — the name was REGISTERED, so the
    # store name was deleted from every later occurrence in the session (transcripts,
    # tool echoes, later tool calls, shell interpolations of the variable) and agents
    # copied the mask marker as if it were the name. Consistent with
    # :func:`_is_a_name_in_the_store_grammar`, whose reading the flag arms already take.
    #
    # ACCEPTED RESIDUAL, the same one those arms state: a real credential spelled
    # all-caps-and-underscore is read as a NAME and released here, on every ASSIGNMENT
    # spelling (plain ``=``, ``:``, quoted, JSON) and not only after a flag. It is still
    # masked by every rule that does not consult this predicate (vendor prefixes, DSNs,
    # PEM, bearer, query, headers), and the cost of the other direction — deleting a
    # store name the operator must be able to read — is the incident above. The released
    # class is pinned as corpus negatives (R1-1) so it cannot widen silently.
    #
    # THE BOUNDARY IS CASE: a lowercase or mixed-case store name (the store keeps case)
    # is NOT released — it is indistinguishable from a passphrase, and the lowercase
    # corpus positives pin that — so a ``secret:`` line naming one still masks and
    # registers exactly as it did before this change (QA Q1; not a regression).
    if _is_a_name_in_the_store_grammar(value):
        return True
    if value.startswith("_") and not strong:
        # A generated secret may START with ``_`` (base64url), so the leading
        # underscore is evidence of code only when the name is ambiguous.
        return True
    if value[0] in ".,;:'\"`" or value[-1] in ".,;:'\"`":
        return True
    # A bare filesystem path is not a credential. This is what keeps
    # ``PWD=/Users/example/project`` — and every ``env`` dump's cwd — readable:
    # ``pwd`` is a legitimate credential tail word (``pwd=…`` is how several
    # client CLIs spell one, and ``?pwd=`` how a URL does), so the exclusion
    # belongs on the VALUE rather than on the name.
    if value.startswith("/"):
        return True
    if _repeats_its_own_name(value, name):
        return True
    # A bare URL is not a credential. ``AUTH_CLAIM_KEY = "https://api.openai.com/
    # auth"`` is a claim NAME; the value proves itself the same way a ``*_URL``
    # name's does — userinfo password or credential-shaped query parameter.
    if _URL_LIKE.match(value):
        # ...except an incoming-webhook URL, whose PATH is the bearer secret: the
        # name already says so, and no userinfo or query parameter ever will.
        if is_webhook_credential_name(name):
            return False
        return not _url_contains_credential(value)
    # A dotted attribute path is a REFERENCE to a credential, not one:
    # ``key="providers.anthropic.cache_ttl_1h_min_context_tokens"``. Digits in a
    # path are ordinary (``cache_ttl_1h``), so this clause does not depend on
    # them; a JWT — the one credential that looks dotted — is caught by its own
    # bare-token rule rather than by a name-driven one.
    if _DOTTED_PATH.fullmatch(value):
        return True
    # A snake_case WORD is a NAME, not a secret, and this clause is what keeps one out
    # of the session-wide registration set. The name beside it says only that a
    # credential COULD sit there; the value says none did.
    #
    # Measured, and the failure it exists for: a read carrying ``BUCKET_KEY=bucket_v4``
    # made ``bucket_v4`` a registered redaction, so EVERY later occurrence in that
    # session was masked — including inside a Go struct tag. An agent reading its own
    # file back saw ``bson:"[redacted],omitempty"`` where two DISTINCT field names had
    # been, took the marker for a display quirk, and wrote it into source
    # (radient-ml/agent-server #52): the two tags came out byte-identical, Mongo index
    # creation failed at boot with no error, and only a byte hash showed it. The damage
    # outlives the line that caused it, which is why the refusal belongs on the VALUE
    # rather than on any one rule's name list.
    #
    # NARROW ON PURPOSE, and the width is review-driven. The first cut refused any
    # bare identifier and agent review round 1 (R1-1) measured the hole that made:
    # ``AES_KEY=<32 hex chars>``, ``HASH_KEY=<sha256>`` and a mixed-case token all
    # stopped being masked AND registered, so a real key escaped — intermittently,
    # because whether it escaped depended on the first character. The underscore and
    # the digit cap are what separate a name from an opaque token; a hex digest fails
    # both tests and keeps its mask.
    #
    # WEAK names only, deliberately: a STRONG name (``password``, ``api_key``,
    # ``…_token``) must keep masking any opaque value, which is the split ``strong``
    # already encodes and the reason the corpus positives — ``PASSWORD=swordfish``,
    # ``token=abcdefghijklmnop`` — stay caught.
    #
    # THE TRADE THIS MAKES, stated because it is a posture and not an accident
    # (agent review round 2, R2-2, and the operator's ruling on it). A word-shaped
    # VALUE under a weak name is no longer masked AT ALL — not in place, not by
    # containment — so every corpus value whose shape this refuses now reads in the
    # clear where the table used to hide it: resource identifiers (`bucket_v4`,
    # `ca_central_1`) and, because the value alone cannot tell them apart, some
    # name-like strings a reader would call credential-ish. The operator's ruling
    # is the reason that cost is acceptable: a value stored in something
    # credential-shaped is not thereby a secret, and only keys and passwords need
    # masking.
    #
    # The released class is MEASURED, not listed — `_RELEASED_WORD_SHAPED` in the
    # secrets tests freezes it over a declared corpus in both directions, so a
    # widening of this clause releases a probe and reds and a narrowing masks one and
    # reds. It reds only for the rules a probe straddles, so the corpus carries one
    # inside each cap's own band rather than values merely near it.
    #
    # Do not add an example of a released credential to this comment: agent review
    # round 3 (R3-2) caught the first version of it publishing a
    # realistic-looking passphrase in the clear, and the point can be made without
    # one.
    #
    # Nothing in this table can have both. The damage being fixed is a value that
    # was masked in a FILE READ and transcribed back as the marker; any value still
    # masked there is a value an agent can still copy back. So the choice is between
    # masking low-confidence words (and corrupting files) and releasing them (and
    # leaving them readable), and the operator ruled for the second, which is
    # consistent with the standing instruction to keep "automatic redactions of HIGH
    # CONFIDENCE credential shapes". Every high-confidence shape is untouched: hex
    # and base64 keys, prefixed tokens, DSNs, strong-named assignments.
    if (
        not strong
        and len(value) <= _WORD_SHAPED_MAX_LEN
        and sum(char.isdigit() for char in value) <= _WORD_SHAPED_MAX_DIGITS
        and _WORD_SHAPED_VALUE.fullmatch(value)
    ):
        return True
    # The same declared class above, on its OTHER join — and the omission here
    # was a gap with the same tail the underscore spelling was fixed for. A
    # readable hyphen phrase cleared every clause the underscore spelling clears
    # EXCEPT the shape test itself, so under an ambiguous name it masked as soon
    # as it escaped the short-value clause below (>=20 characters, or the one or
    # two digits a flag name like ``is-clm-2-enabled`` carries), and the masked
    # value was REGISTERED — registration is session-wide, so the phrase came
    # back as the marker in every later result AND in the agent's own later
    # arguments. Measured on a flag-list read (2026-09-28): the read's ``key``
    # field was masked, the agent sent the marker as the flag key, and the next
    # operation failed on it. The operator's ruling recorded above is the reason
    # this is a release and not a widening: a readable word under an ambiguous
    # name is a NAME on this join for the same reason it is on the underscore
    # one. Strong names are untouched (``not strong``), so the hyphenated
    # password positives and the identifier arm's hyphen neighbour keep masking;
    # every opaque value keeps its mask through the caps this class SHARES with
    # the underscore spelling — the digit cap refuses hex, base64 and UUIDs,
    # the start anchor refuses a digit-led phrase, the alphabet refuses case.
    if not strong and _is_readable_hyphen_phrase(value):
        return True
    # A lowercase hyphenated word-phrase under a CODE-ish name is a NAME, not a
    # secret (``_PUBLIC_LISTING_TOKEN = "public-catalogue-read"``). The
    # underscore-led spelling is the discriminator: ``DB_PASSWORD=correct-horse-battery``
    # is a credential and is in the original corpus, and so is
    # ``SECRET_KEY=django-insecure-…``.
    if name.startswith("_") and re.fullmatch(r"[a-z]+(?:-[a-z]+)+", value):
        return True
    # A CLASS or TYPE name is a reference, whatever the name beside it says:
    # ``refresh_token: RefreshFn | None = None``, ``_store:
    # AuthStore``, ``reasoning_tokens: SafeCount``, ``refresh_token:
    # SecretStr``. CamelCase and single-capital identifiers are how a TYPE is
    # spelled; a credential value is lowercase or random, and the mixed-case
    # secrets that do exist carry a symbol (``wJalrXUtnFEMI/K7MDENG``).
    if re.fullmatch(r"[A-Z][A-Za-z0-9]*|[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*", value) and not any(
        char.isdigit() for char in value
    ):
        # ...and no digit: ``FwoGZXIvYXdzEBYaDExampleTokenValue1234567890`` is a
        # real AWS session token and is in the original corpus, while every type
        # name in this tree is digit-free.
        return True
    # A TYPE APPLICATION is a reference too, and this is the clause that covers
    # the annotations the clause above cannot: ``api_key: Option<String>``,
    # ``Vec<String>``, ``HashMap<String, String>``, ``Result<String, Error>``,
    # ``Arc<Mutex<String>>``, ``Box<dyn Trait>``, ``std::string::String``,
    # ``&SomeVeryLongEnumName``. The bare-name clause above is a single-identifier
    # test, so a GENERIC gone through it is not a type at all — it is 14 characters
    # of opaque text beside a credential-shaped name, on a STRONG name, which is
    # why the value proof returned ``False`` and the type was masked.
    #
    # Measured: reading three real source files put two of these in a transcript
    # (``api_key: Option<String>`` twice, in one file), both of them masked, one
    # family of them ESCALATED, and the escalation stopped a release pending a
    # rotation verdict for a type annotation. That is the cost this clause exists
    # to prevent, and it is the reason the release is a PARSE of the whole value
    # rather than a shape test — see :func:`_is_type_expression` for the grammar,
    # the confinement check, and the residual this deliberately accepts.
    if _is_type_expression(value):
        return True
    # A bare ``_``-led identifier with no digit is a reference, even under a strong
    # name: ``get_api_key=_oauth_api_key``. Restored unchanged from ``origin/main``
    # when the arm below was narrowed: this clause never released a credential name
    # (agent review R1-1).
    if (
        strong
        and value.startswith("_")
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
        and not any(char.isdigit() for char in value)
    ):
        return True
    # A USAGE COUNTER's value is the name of another local, and this arm is scoped
    # to the names that makes true for. Measured 2026-09-21 on a ``read`` of
    # ``local_operator/providers/clients.py``: ``reasoning_tokens=<other-counter>``
    # and ``extra_native_tokens=<other-counter>`` are counters whose TAIL is a
    # credential word, so :func:`is_count_shaped` does not cover them — the tail is a
    # QUANTITY noun, which is a different test from that arm's first-segment
    # vocabulary — and the identifier on the right was read as a credential and
    # ESCALATED to a rotation demand for a variable name.
    #
    # **The arm used to be "any multi-segment identifier" and that was a leak**
    # (agent review R1-1). Through both modules in one process: a credential-named
    # assignment whose value is a digit-free underscore-joined phrase — the shape a
    # person writing a passphrase reaches for — went from MASKED to NO HIT AT ALL
    # under a database-password name, a bare password name, a Postgres password
    # name, a Mongo password name, an API token name and the AWS secret access
    # key name, in the ``export``-prefixed and
    # docker-compose spellings and inside JSON, while the HYPHENATED and
    # digit-carrying spellings of the identical value stayed masked. Nothing was
    # registered either, so the later exact-value pass could not contain it. The
    # class is pinned in the POSITIVE half of the corpus now, which is where it
    # should have been from the start.
    #
    # So the scope is the names the two reports actually share: a tail that is a
    # QUANTITY NOUN, which is what ``_COUNT_TAIL_NOUNS`` holds. The boundary that
    # leaves is real, and it is pinned in the NEGATIVE half rather than left to a
    # paragraph — a passphrase spelled with underscores under a ``…_TOKENS`` name is
    # read as a NAME. Every other credential name keeps masking it.
    #
    # The digit floor is not negotiable: every issuer-prefixed key, every AWS key id,
    # and every hex, base64 and UUID-shaped value carries one and stays masked — none
    # of them is spelled as a phrase. Hyphenated phrases are untouched here for the
    # same reason the corpus pins a hyphenated multi-word password: a hyphen is a
    # separator a person writing a password reaches for, an underscore is not.
    # The issuer clause keeps the vendor rules' own cases: a value that OPENS with an
    # issuer prefix is judged by ``vendor-prefixed-token``, which knows the alphabet
    # and the tail each one really carries. Without it the two rules contradict each
    # other on the same string — an npm token's own spelling is a lowercase
    # underscore-joined run — and the corpus's ``.npmrc`` rows measured exactly that:
    # the mask stayed, and the credential reading silently dropped to a duplicate hit
    # on the rule beside it.
    if (
        strong
        and _tail_is_a_quantity_noun(name)
        and value.count("_")
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
        and not any(char.isdigit() for char in value)
        and not _VENDOR_PATTERN.match(value)
    ):
        return True
    if strong:
        return False
    # --- the digit-shaped clauses, for ambiguous names only ------------------
    # A WORD: ``never one shared token: revocation`` in a docstring, ``part of
    # the key: ``max_recommendations`` in a comment.
    if not _CREDENTIALISH.search(value) and len(value) < 20:
        return True
    # ``key: raise/replace`` — two words, and the only signal is the slash.
    if value.count("/") and not any(char.isdigit() for char in value) and len(value) < 16:
        return True
    # A bare IDENTIFIER with no digit is a NAME, not a token:
    # ``env_keys="OPENAI_API_KEY"``, ``key="model_name"``.
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) and not any(char.isdigit() for char in value):
        return True
    return False


def _is_keyword_argument(match: Match[str]) -> bool:
    """Whether ``NAME=`` here is a call's keyword argument rather than an env var.

    ``sorted(roots, key=_node_order)`` is not an assignment to a credential
    named ``key``; it is one argument of a call. The signal is the nearest
    non-space character before the name: ``(`` or ``,`` opens an argument list
    that this name is inside.
    """
    # ``match.string`` is the text the pattern was searched in — the whole tool
    # result or line — which is what the look-back has to walk.
    text = match.string
    index = match.start(1) - 1
    while index >= 0 and text[index] in " \t":
        index -= 1
    if index < 0 or text[index] not in "(,":
        return False
    # ...and the ``(``/``,`` has to be INSIDE an open call. ``host=db,password=pw``
    # and ``git commit,password=pw`` are comma-separated data: the comma is at
    # paren depth 0, so the name is an assignment and the value is masked. The
    # call case (``run(password=…)``) is at depth ≥ 1.
    before = text[: index + 1]
    return before.count("(") > before.count(")")


def _base64_value_guard(match: Match[str]) -> bool:
    """Reject a bare ``Basic <word>``: base64 has case, padding or a symbol."""
    value = match.group(2)
    if any(char in value for char in "+/="):
        return True
    return any(char.isupper() for char in value) and any(char.islower() for char in value)


#: The NAME FORM of a vendor tail — the NEGATIVE SPACE of the real one, and the
#: only half of that judgement a regex can spell: lowercase words joined by ``_``
#: or ``-``, optionally with an ``=value`` assignment appended. A real tail is ONE
#: unbroken base64-ish run (the npm and PyPI cases in the corpus carry seven
#: capitals each), while a string made only of lowercase letters and separators is
#: a NAME someone wrote down, and ``docker_compose_build_args``,
#: ``npm_config_update_notifier`` and
#: ``npm_config_manage_package_manager_versions=false`` are all the same thing.
#:
#: **What runs here is that NEGATIVE test, and the distinction is the whole of
#: agent review R1-1.** The positive reading — "a real tail carries mixed case or a
#: digit" — is true only in the direction that such a tail can never be a NAME; as
#: a statement of the predicate it is false, because an issuer tail is a random run
#: that USUALLY carries case or a digit rather than one that must. Only the
#: negative form is what the code enforces, so only the negative form is written
#: down here.
#:
#: **The ``=value`` arm is what the underscore-only rule missed, and the omission
#: was expensive.** An environment variable written in PROSE carries its
#: assignment, so the matched tail is the name AND the value: the old rule
#: fullmatched ``[a-z]+(?:_[a-z]+)+`` against the whole tail, failed on the ``=``,
#: and announced the pair as an npm token. On 2026-09-21 that produced an
#: ESCALATED rotation notice (session ``78e6409f2ba1``, the second firing of this
#: class — the first is the ``--secret`` argument case on :func:`_flag_value_guard`).
#: The escalation, not the mask, is what made it an incident: the tail is 48
#: characters, ``_FRAGMENT_WINDOW`` is 6, and six-character fragments of an
#: ordinary name (``config``, ``manage``, ``_versi``) are all over the prose
#: around it, so ``_credential_fragments_survive`` graded the mask EXPOSED and the
#: operator was asked to rotate a package-manager toggle. A guard that admits a
#: name does not merely under-mask: it manufactures a false compromise.
#:
#: The two joins are ONE form, not two: ``-`` is the same name spelled the other
#: way (``npm-config-manage-package-manager-versions``), and both spellings are
#: already how every prefix in the table is written. The value half is deliberately
#: character-agnostic (``\S*``) because a value may hold digits, dots and slashes
#: (``npm_config_cache=/Users/…``) — the arm is anchored on the NAME half, which is
#: the half that decides.
#:
#: **The rule's cost is one class of token, and it is accepted deliberately.** A
#: tail that is lowercase words joined by separators is a NAME whatever separator
#: joins it, so an issuer tail spelled that way (``sk-lowercase-words-here``) is
#: left readable, where the underscore-only rule masked the dash-joined spelling of
#: it. Measured against ``origin/main``, 29 of the 42 lowercase-word spellings
#: across both prefix tables change verdict this way — 21 dash-joined, because the
#: old rule knew only underscores, and 8 underscore-joined under the FIXED table,
#: whose own ``_`` defeated its own NAME rule — while 0 tails carrying a digit or an
#: uppercase letter do. That second set is every real issuer token the corpus
#: knows, and no all-lowercase separator-carrying issuer tail has been observed
#: anywhere. The trade is taken because the alternative is the false-positive class
#: above, whose cost is not a missing mask but a manufactured compromise.
#: ``glpat-lowercase-token-value`` in the corpus pins this boundary, so a real
#: token of this shape would break a row rather than pass silently.
#:
#: A run of lowercase letters with NO separator is untouched by any of this: round
#: 1's own repro (``pk-`` plus sixteen letters) still masks.
#:
#: **One residual is recorded rather than closed, and it is narrower still.** The
#: ``\S*`` value arm takes anything after the ``=``, so a credential spelled
#: ``<prefix>-<lowercase words>=<secret>`` survives where the underscore-only rule
#: masked it. Measured: 0 occurrences across 2.6 GB of the fleet's transcripts, and
#: a tail carrying mixed case or a digit cannot reach the form. Closing it needs a
#: predicate on the VALUE half — a wider rule than this fix, with the same
#: false-positive risk on the other side (QA round 1, Q8).
#:
#: **``/`` is a separator here for the same reason ``-`` is, and it was measured.**
#: A path is a name spelled with slashes, and a vendor-looking prefix in front of one
#: is the commonest spelling of a repo slug. Measured 2026-09-21 against
#: ``origin/main``: the prose tail of a docstring in ``local_operator/providers/clients.py``
#: (line 2298) — an issuer prefix, then a lowercase org/repo path — was the one
#: string the pass masked in that whole file, and it is what a ``read`` of the file
#: reported as ``vendor-prefixed-token``, escalating a rotation demand for a
#: docstring mention of a model name on a call that read a source file. The tail
#: after the prefix is a lowercase name joined by a separator; ``/`` was simply
#: missing from the separator class, so the SAME slug survived when its separator
#: was written ``_`` or ``-`` — both already in the class — and masked only in the
#: slash spelling, which is the one a path is actually written with. The cost is the
#: class the two existing separator arms already accept: an issuer tail spelled as
#: all-lowercase words joined by ``/`` is left readable, and a real one would have
#: to be a run carrying no uppercase letter and no digit while containing a slash.
#: ``glpat-lowercase-token-value`` pins that boundary for the same reason.
#:
#: A tail ending in a DIGIT is still a token here (``xai``-prefixed org and repo
#: names that end in a version number included): the charset witnesses a token's
#: alphabet, and dropping the digit discriminator is the change this table already
#: measured and refused (see ``_VENDOR_TAIL``). That residual is recorded, not
#: closed.
#:
#: A single trailing ``/`` on an all-lowercase separator-joined path or route
#: (e.g. ``fixtures/npm-ab/cdab/``, ``services/fal-my-route/``) is still a NAME,
#: just like the same path without the trailing slash. Keeping ``/`` and
#: ``=\S*`` mutually exclusive preserves masking for ``<path>/=<value>``;
#: uppercase letters, digits, base64 ``+``, doubled ``//``, and 16+ letter
#: unbroken words all stay masked.
_VENDOR_TAIL_IS_A_NAME = re.compile(r"[a-z]+(?:[-_/][a-z]+)+(?:/|=\S*)?")

#: A SINGLE lowercase word of 8-15 letters is a NAME too. Sixteen or more letters is outside
#: this form and keeps its mask: the corpus pins an ``pk-`` prefix plus sixteen letters,
#: ``whsec_``/``shpat_`` plus sixteen, and ``npm_``/``sk-`` plus twenty-six.
#:
#: **Why the form exists (2026-10-09, session ``565245718d90``).** ``xai_`` plus nine
#: lowercase letters is an ordinary snake_case identifier (a boolean probe, a
#: ``def`` name), and ``_VENDOR_TAIL_IS_A_NAME`` only releases tails of TWO or more
#: words, so a one-word identifier was masked whole. The mask is not cosmetic: a
#: ``read``/``grep``/``bash`` result shows the model the redaction marker where the
#: symbol is, and so does the model's own earlier tool call (history is stored and
#: replayed scrubbed, deliberately), so a model that copies what it saw writes the
#: MARKER into source and ``edit`` writes exactly the bytes it is handed. The writers
#: are not at fault; the rule manufactured the text the model then reproduced. #1911
#: settled the principle (a NAME is not a credential, only a value is); this is the
#: same principle applied to the one-word spelling.
#:
#: **Why a length ceiling, and why it is a probability argument rather than a taste.**
#: Issuer tails are random base62 (or hex) and every one in the corpus is 20+ characters
#: (Stripe 24+, GitLab 20, Tavily 32, Hugging Face 34, npm 36, Groq 52, Anthropic 95).
#: The chance that a random base62 run is lowercase LETTERS ONLY is ``(26/62)**n``:
#: about 4e-4 at 9 characters, 5e-7 at 16, 1e-8 at 20+. A real credential is therefore
#: essentially never a short all-lowercase single word, while an English word is exactly
#: that. 16 is the corpus's own smallest letters-only POSITIVE (the round-1 ``pk-``
#: repro), so the ceiling releases nothing the corpus asserts is a credential; it is a
#: data-fit at the margin and is stated as such (a row on each side pins it).
#:
#: **Name-agnostic by construction.** Nothing here consults the prefix: the judgement is
#: on the tail's SHAPE after the prefix is stripped, for both prefix tables. A real
#: ``xai-``/``sk-``/``gsk_`` key (mixed case, a digit, or 16+ characters) is untouched.
#:
#: **The BARE word only, deliberately NOT the ``=value`` spelling (agent review R1).** The
#: two-word form above carries an ``(?:=\S*)?`` arm because an environment variable in
#: prose arrives with its assignment. Mirroring it here would release the VALUE of a
#: ``<prefix>_<word>=<secret>`` pair (``\S*`` takes anything), and unlike the two-word form
#: there is no measured false-positive class to pay for it: the matched tail swallows the
#: ``=`` and the value, so a one-word name followed by ``=`` fails this fullmatch and is
#: masked whole, exactly as it was before this form existed. Cost, recorded: a keyword
#: argument or assignment written WITHOUT spaces (``f(<prefix>_<word>=True)``) is still
#: masked and so still carries the copy-the-mask risk; the spaced spelling
#: (``<prefix>_<word> = True``) and every other position are released.
#:
#: **One exception to "masked whole", measured (QA round 2, Q-5).** When the glued VALUE
#: contains a dot (``1.2.3``, ``a.b.c``, ``host.example.com``), the vendor pattern's
#: ``(?![A-Za-z0-9.])`` lookahead makes the match BACKTRACK to just the bare word, which
#: this form then releases: the NAME half is readable and ``f(<prefix>_<word>=1.5)`` is
#: released. No exposure is added: such a value is never part of the match and is
#: visible on ``origin/main`` too (there the NAME half was the part masked).
#:
#: **Accepted residuals, recorded rather than closed.** (1) A real credential that is
#: genuinely 8-15 lowercase letters (``sk-`` plus a short English word) is now readable by
#: this rule. Every such string in this repo and in the sibling checkouts surveyed
#: (``~/minervaai``, ``~/pergamon-labs``, the omp fork) is a synthetic fixture, and a value
#: that was REGISTERED (stored secret, env credential, typed into ``secret``) is scrubbed
#: by value regardless of this shape. (2) An identifier that is one word of 16+ letters,
#: carries a digit, or is camelCase is still masked: the same "case or a digit makes it a
#: token" bet #1399 took, with the same feedback-loop risk, now covered by the
#: marker-introduction note in ``edit``/``write``.
_VENDOR_TAIL_IS_ONE_WORD = re.compile(r"[a-z]{8,15}")
#: Rolling source context retained for the vendor guard's open-call check.
_SHAPE_LINE_CONTEXT_CHARS = 16 * 1024


def _has_open_call_context(prefix: str) -> bool:
    """Whether ``prefix`` leaves an unmatched ``(`` open in Python tokens."""
    if "(" not in prefix:
        return False
    import io
    import tokenize

    depth = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(prefix).readline):
            if token.type == tokenize.OP:
                if token.string == "(":
                    depth += 1
                elif token.string == ")":
                    depth = max(0, depth - 1)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return depth > 0


def _is_vendor_identifier_keyword_argument(match: Match[str]) -> bool:
    """Whether the match is a Python keyword argument whose value is a reference.

    Field case (2026-12-22, session 7cbba8fd9620): a seven-character Python
    keyword name starts with a vendor prefix and its value is a bare local
    variable, so the pair contains no literal credential. ``_VENDOR_PATTERN``
    allows ``=`` in the tail to catch env assignments, so it read the keyword
    pair as one token and blocked unrelated commits and reads of source.

    Release only identifier-to-identifier pairs in unambiguous call syntax: a
    same-line argument after an opening parenthesis or comma inside an open
    call, a multiline argument line whose only prefix is indentation and whose
    value is followed by its comma while an earlier line leaves a call open, or
    an identical self-assignment. A real env value or a non-call assignment has
    no verified open call and stays masked; quoted values are outside the pattern
    and still handled by the assignment rules.
    """
    token = match.group(0)
    if "=" not in token:
        return False
    name, _, value = token.partition("=")
    if not (name.isidentifier() and value.isidentifier()):
        return False
    if name == value:
        return True
    text = match.string
    start = match.start()
    end = match.end()
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end]
    start -= line_start
    end -= line_start
    index = start - 1
    while index >= 0 and line[index] in " \t":
        index -= 1
    if (
        index >= 0
        and line[index] in "(,"
        and line[: index + 1].count("(") > line[: index + 1].count(")")
    ):
        return True
    before = line[:start]
    after = line[end:]
    return (
        before.strip() == ""
        and bool(before)
        and before[0] in " \t"
        and after.lstrip().startswith(",")
        and _has_open_call_context(text[:line_start])
    )


def _vendor_tail_guard(match: Match[str]) -> bool:
    """Reject an issuer-looking prefix followed by an ordinary NAME.

    ``npm_config_update_notifier`` and ``docker_compose_build_args`` are
    environment variables: lowercase words joined by underscores. A real issuer
    tail is one unbroken run (``npm_<base64>``, ``docker_pat_…``), so what a NAME
    looks like is its negative space — ``_VENDOR_TAIL_IS_A_NAME`` is the predicate
    actually applied, and the token/name judgement is stated there rather than
    restated here. The rule's pattern cannot express a phrase without a
    variable-width look-behind, and a guard costs nothing on text the gate has
    already skipped.

    Both prefix tables strip their own separators before the test, because
    ``whsec``/``lin_api``/``pat_`` spell the separator INSIDE the prefix while
    ``npm``/``pypi`` spell it in the pattern: a name is a name under either, and
    the fixed table was the same defect left half-fixed.
    """
    if _is_vendor_identifier_keyword_argument(match):
        return False
    tail = match.group(0)
    for prefix in _VENDOR_SEPARATED_PREFIXES:
        if tail.lower().startswith(prefix.lower()):
            tail = tail[len(prefix) :]
            break
    else:
        for prefix in _VENDOR_FIXED_PREFIXES:
            if tail.lower().startswith(prefix.lower()):
                tail = tail[len(prefix) :]
                break
    tail = tail.lstrip("_-")
    return not (_VENDOR_TAIL_IS_A_NAME.fullmatch(tail) or _VENDOR_TAIL_IS_ONE_WORD.fullmatch(tail))


def _is_vendor_token(value: str) -> bool:
    """Whether ``value`` is a vendor-issued TOKEN, not merely vendor-prefixed.

    The distinction the containment gate needs (:func:`is_registerable_component`),
    and it is the vendor rule's own: :data:`_VENDOR_PATTERN` finds the prefix, and
    :func:`_vendor_tail_guard` decides whether the tail is opaque (a token) or an
    ordinary lowercase word or phrase (a NAME — ``npm-registry``,
    ``hf-access-token``, ``sk-learn-model``, ``pypi-index-config``).

    Asking only ``_VENDOR_PATTERN.search(value)`` promotes a NAME whose first
    segment happens to be a vendor prefix, which is the session-wide amplifier
    agent review R2-1 measured for exactly those four names; asking the guard as
    well keeps a real token contained (a mixed-case or digit-bearing tail, or a
    long unbroken run) and lets the vendor-shaped NAME be refused like any other
    name.

    Derived from the vendor rule's own predicates rather than a retyped prefix or
    tail list, because two tables that both claim to know what a vendor token is
    drift: this one cannot disagree with the rule that does the masking.
    """
    match = _VENDOR_PATTERN.search(value)
    return match is not None and _vendor_tail_guard(match)


def is_vendor_prefixed_token(value: str) -> bool:
    """Whether ``value`` contains a vendor-issued token (prefix + opaque tail)."""
    return _is_vendor_token(value)


#: An ENVIRONMENT-VARIABLE (or secret-store NAME) spelling: capitals, digits and
#: underscores, no lower case. ``OS_PROD2_ADMIN_PASSWORD``, ``API_KEY``.
_ENV_NAME_SHAPED = re.compile(r"[A-Z][A-Z0-9_]*")


#: What ends an argument on a command line: whitespace, and the shell's separators.
#: Used to read the TOKEN an assignment sits inside, for the flag-argument check in
#: :func:`_is_a_credential_flags_argument`.
_ARGUMENT_BOUNDARIES = frozenset(" \t\r\n|;&")

#: The flag names that carry a credential, in ONE place. Three readers depend
#: on this vocabulary — the ``cli-credential-flag`` shape's own pattern, the
#: flag-before-an-argument check and the ``--flag=VALUE`` check — and three
#: copies of it drift, so a spelling added to one and not the others is a hole
#: nobody is looking at.
_CREDENTIAL_FLAG_WORDS = (
    r"(?:password|passwd|pwd|token|api[-_]?key|apikey|secret|"
    r"client[-_]?secret|auth[-_]?token|access[-_]?token)"
)

#: The one flag in that vocabulary whose argument is a store ENTRY NAME rather than
#: a credential VALUE, and the two hooks that have to agree about it: the argument
#: pass (:func:`_is_typed_credential_assignment`) and the containment gate
#: (:func:`_carries_assignment_operator`) both reach it through
#: :func:`_flag_is_typed`, so a name after ``--secret`` is released in a command and
#: never promoted to a session redaction — while ``--password``/``--token`` keep
#: masking their argument, which is what ``main`` did and what R3-1 restored.
_STORE_ENTRY_FLAG = "--secret"

#: The flag rule's group holding the flag TOGETHER with its binder (a space or an
#: ``=``): the hooks strip the binder to read which flag bound the value.
_FLAG_GROUP = "flag"

#: A credential FLAG immediately before the argument under test, built from the flag
#: rule's own vocabulary rather than retyped, in either separator spelling. The
#: joined spelling is deliberately absent: it puts the whole argument inside the flag
#: token, so an assignment can never begin inside it.
_CLI_CREDENTIAL_FLAG_BEFORE = re.compile(r"(?:^|[\s|;&])(?i:--" + _CREDENTIAL_FLAG_WORDS + r")\s+$")

#: The same flag read as an ASSIGNMENT's NAME. The ``--secret`` flag set with ``=``
#: binds the flag to its argument, so the assignment rules read ``--secret`` as the name
#: and the store's entry as the value; recognising the flag there is what gives the
#: ``=`` spelling the verdict the space spelling gets from
#: :func:`_flag_value_guard`.
_CLI_CREDENTIAL_FLAG_NAME = re.compile(r"(?i)^--" + _CREDENTIAL_FLAG_WORDS + r"$")


#: The word the harness's own help text and refusal footer put where a stored secret's
#: name goes. Built from parts for the reason the corpus gives: this source is read
#: through the pass it configures.
_REFERENCE_PLACEHOLDER = "NA" + "ME"


def _is_a_name_in_the_store_grammar(token: str) -> bool:
    """Whether ``token`` is spelled the way a stored secret's NAME is spelled.

    Caps, digits and underscores, with **at least one underscore**. That is the spelling
    :func:`local_operator.variables.normalize_credential_key` collapses a MULTI-WORD
    operator-typed key to — ``github token``, ``github-token`` and ``GITHUB_TOKEN`` are
    one entry named ``GITHUB_TOKEN`` — and the spelling ``lop secret run`` exports into a
    child's environment.

    **A ONE-WORD store name is left masked, and that residual is stated rather than
    implied** (agent review R1-4). ``normalize_credential_key("prod")`` is ``PROD``: one
    word collapses to a single run of capitals, which is exactly the spelling the next
    paragraph refuses, so ``lop secret run`` with a one-word entry name is still masked,
    and the operator who names an entry with one word does not get the release this
    change is for. ``PROD`` is pinned in the corpus as that residual, in the half that
    asserts the
    MASK, so a later round narrowing or widening it has a row to argue against. Case
    does not rescue it: a lower-case ``prod`` is refused for the separate reason below,
    and admitting a bare run of capitals released the five real credential values in
    this paragraph's next sentence.

    **The underscore is the measured floor, not a stylistic preference.** A single run
    of capitals is a credential someone chose, and agent review R1-1 measured that
    dropping the separator released the ``--password``, ``--token`` and
    ``--api-key`` flags, and ``--secret`` — silently,
    with no mask and no notice, because no hit means no labels and no exposure.

    Lower case is deliberately NOT admitted, and that is the arm this judgement refuses
    to widen: ``PASSWORD=correct_horse_battery`` is pinned in the corpus as a credential
    that must stay masked (the identifier arm's R1-1 class), and a lowercase identifier
    in a flag position is not distinguishable from it. The cost is a false positive on a
    store entry named in lower case — the store permits one, because
    :func:`local_operator.secrets.crypto.normalize_name` keeps case so ``token`` and
    ``TOKEN`` can coexist — and masking it is the direction this pass errs in.
    """
    return "_" in token and _ENV_NAME_SHAPED.fullmatch(token) is not None


def _is_reference_name(value: str) -> bool:
    """Whether a flag/assignment argument is a NAME-shaped reference.

    The release for ``--secret`` must not become a release for every lowercase
    word: a single lowercase argument is indistinguishable from a password typed
    into the wrong flag. A reference has NAME STRUCTURE — the
    store's caps/underscore grammar, or a dotted/hyphenated DNS-1123 identifier
    (``wire.slash.credential``, ``mda-internal-contribution-delivery``). A bare
    lowercase word is left to the mask; that is the same residual
    :func:`_is_a_name_in_the_store_grammar` already states for one-word entries.
    """
    if _is_a_name_in_the_store_grammar(value):
        return True
    # A digit in a hyphenated/dotted name is the cheapest evidence of an opaque
    # token (``my-api-key-123``, ``hunter2-prod-eu``), so it keeps the mask. The
    # dotted catalogue keys this release exists for (``wire.slash.credential``)
    # and the camel-free project slugs carry no digits.
    return (
        _is_dns_name(value)
        and ("." in value or "-" in value)
        and not any(char.isdigit() for char in value)
    )


def _value_is_a_reference_to_a_credential(value: str) -> bool:
    """Whether a flag's argument is the NAME of a stored credential, not one.

    Two spellings, both of them a NAME: the store's own
    (``--secret OS_PROD2_ADMIN_PASSWORD``) and the two-part one ``guide://credentials``
    teaches for handing that secret to a child
    under a different name (``--secret NPM_TOKEN=NODE_AUTH_TOKEN``).

    **Why a NAME no longer has to END in a credential word.** The previous predicate
    asked for that, and it is the defect this function no longer has. The judgement
    belongs to the argument's POSITION, not to the name's last word:
    :func:`local_operator.secrets.handlers._run` reads every token after ``--secret``
    as a key in the store (``retrieve_secret(name)`` is the lookup,
    ``environment[variable or name]`` the exported variable), and an operator names a
    store entry after the SYSTEM it belongs to rather than after the credential word —
    ``MINERVA_UI_NPROD_USERNAME`` names an account whose password lives elsewhere. Requiring
    ``PASSWORD``/``TOKEN``/``KEY`` at the tail masked that name in every tool result,
    and the masked text is what an agent copies: the operator authored a publish script
    from the displayed output and the script asked the store for a secret literally
    named ``[redacted]`` (2026-09-22, the reported failure; the guide's own command is
    pinned in the corpus's negative half).

    **The two-part form's right half is a NAME for the same reason.** The flag's grammar
    is ``NAME[=VAR]`` (``secrets/cli.py``'s ``metavar``), so both halves are references
    and neither has to end in a credential word. The halves are judged by the env-name
    SHAPE alone rather than by :func:`_is_a_name_in_the_store_grammar`, because a
    run-together name is the conventional spelling of the CHILD's variable — ``--secret
    OS_PROD2_ADMIN_PASSWORD=PGPASSWORD`` hands the store's entry to a ``pg_dump`` under the one name
    that tool reads.

    **One predicate, two rules** (agent review R1-1). It is factored out because the
    assignment rule sees the same text from inside: a ``--secret`` two-part name argument
    is also an assignment whose name is ``NPM_TOKEN`` and whose value is the other NAME, and a mask
    there files an ESCALATED rotation demand for the guide's own documentation.
    Whichever rule sees it must reach the same verdict, so they share the clause rather
    than each carrying a copy.

    **What this keeps masked, and the residual it accepts.** A real issuer token after
    the flag (``--secret ghp_…``) carries lower case and stays masked; a value with no
    separator (``--password hunter2xyz``) stays masked; a single run of capitals
    (``--secret DBPASSWORD``) stays masked; and the digit-free lowercase phrase R1-1
    pinned stays masked. The residual is a real credential spelled all-caps and
    underscore-separated (``--token ABC_123_XYZ``-shaped): that spelling IS what a store
    entry looks like and this arm cannot tell the two apart, so it is read as a NAME,
    released, and pinned as a corpus negative carrying that reason rather than left to a
    differential to discover.

    **The two-part residual is WIDER than that one, and it is pinned too** (agent review
    R1-3). Because the halves are read by the env-name shape ALONE, the two-part spelling
    does not need a separator in either half: the two-part ``--token`` spelling was masked before
    this change and is released by it, where the one-part ``--token`` spelling is still
    masked for want of an underscore. That asymmetry is the grammar rather than an
    accident — the left half is a store entry's name, which need not carry a separator
    (``prod`` is a legal entry), and the right half is the child's variable, which
    conventionally does not (``PGPASSWORD``) — so it is stated and pinned as two corpus
    negatives, one with a separator in each half and one with none, instead of being
    narrowed into breaking a ``--secret`` argument that is a name=name pair.
    """
    # The harness's own reference placeholder is a reference by construction. It has no
    # underscore, so the store-grammar test below cannot see it. Measured 2026-10-01:
    # the secret-sink refusal footer and the credentials help text write
    # the ``secret`` flag's reference slot where a store name goes, the shape layer masked
    # that word, and agents copied the marker as if it were a name, so the lookup failed
    # with a "no secret named <marker>" error (an operator-visible incident).
    #
    # EXACT and case-sensitive, and deliberately NOT a ``_PLACEHOLDER_WORDS`` entry:
    # that set is consulted by every masking and registration path, and it already holds
    # ``password``/``token``/``secret``, which is why routing this through
    # :func:`is_placeholder_component` released the pinned corpus positives for the
    # capitalised ``password`` and ``token`` words in a flag's value position (the R1-1
    # class). Judged here, in the shared predicate, so the flag rule and the assignment
    # rule's reading of the equals spelling (:func:`_is_a_credential_flags_argument`)
    # keep ONE verdict. Residual: the four-letter literal after ANY credential flag
    # reads as a reference.
    if value == _REFERENCE_PLACEHOLDER:
        return True
    if _is_a_name_in_the_store_grammar(value):
        return True
    left, sep, right = value.partition("=")
    return bool(sep and _ENV_NAME_SHAPED.fullmatch(left) and _ENV_NAME_SHAPED.fullmatch(right))


def _is_a_credential_flags_argument(match: Match[str]) -> bool:
    """Whether this assignment is the NAME=VAR argument of a credential flag.

    ``lop secret run --secret NPM_TOKEN=NODE_AUTH_TOKEN -- <command>`` is the
    documented way to hand a stored secret to a child under a second name, and the
    assignment grammar sees the middle of it as an assignment. The flag rule already
    judges that argument a REFERENCE; this is how that verdict reaches the rule that
    would otherwise mask it, because a rejected span is re-scanned from one character
    in (see :func:`_apply_guarded`) and the second reading is an assignment.

    Measured 2026-09-21: without this, narrowing the identifier arm for R1-1 put the
    mask back on the guide's own example, and because ``_TOKEN`` is a six-character
    window of the neighbouring NAME the hit graded ``exposed`` — an ESCALATED
    rotation demand for a variable name, through a rule nobody had pointed at it.
    """
    text = match.string
    left = match.start(0)
    while left and text[left - 1] not in _ARGUMENT_BOUNDARIES:
        left -= 1
    right = match.end(0)
    while right < len(text) and text[right] not in _ARGUMENT_BOUNDARIES:
        right += 1
    if not _value_is_a_reference_to_a_credential(text[left:right]):
        return False
    return _CLI_CREDENTIAL_FLAG_BEFORE.search(text[:left]) is not None


def _flag_value_guard(match: Match[str]) -> bool:
    """A ``--flag VALUE`` pair, unless the value is syntax or a NAME.

    The syntax half is the original rule: a value carrying brackets or parentheses
    is a usage-string placeholder, not a secret.

    **The NAME half is measured, not hypothetical.** ``lop secret run --secret
    OS_PROD2_ADMIN_PASSWORD -- <command>`` is the documented way to hand a stored
    secret to a child, and the token after that flag is the secret's NAME in the
    store — the one thing the operator needs to be able to read. On 2026-09-19 a
    watch-log entry that QUOTED that command set this rule off, which filed a
    rotation ticket in a production transcript for a credential that was not in
    the text at all (the second firing of this class). A value that is spelled as
    an environment variable AND ends in a credential word is a reference to a
    credential, never one — the same judgement this rule already made for the
    ``NAME[=VAR]`` form.

    **The bracket in that form was load-bearing, and it was not honoured.** The
    clause used to test the value as a SINGLE token, so the two-part spelling
    fell straight through it and was masked — the harness's own
    ``guide://credentials`` teaches that spelling as the way to rename a stored
    secret for a child, so following the documentation filed an incident.
    Measured 2026-09-21: a ``read`` of that guide masked the guide's own example
    and filed an ESCALATED rotation demand naming no shape at all.

    **The SEPARATOR is required, and that is the whole of the narrowing.** Capitals
    alone is not enough: it also describes exactly the values this rule exists to catch
    — the ``--password``, ``--token`` and ``--api-key``
    flags — and a first cut that omitted the underscore
    stopped masking all five (agent review R1, reproduced through the session hook: the
    values came back byte-identical with no mask and no notice at all).

    **The credential-word TAIL is no longer required, and that requirement was the
    reported failure.** It masked an entry name following ``--secret`` in every tool result — a
    name that ends in the SYSTEM it belongs to rather than in a credential word — and
    the masked text is what an agent then copies: the operator authored a publish script
    from the displayed output and the script asked the store for a secret literally
    named ``[redacted]`` (2026-09-22). See
    :func:`_value_is_a_reference_to_a_credential` for the judgement that replaces it,
    for the value-side cases it keeps masked, and for the residual it accepts.
    """
    # Group 3 is the VALUE. Group 2 is the optional opening quote the quoted
    # carrier added, so the guard judges the inner value and never the quote
    # bytes (both the placeholder clause and the NAME clause read this value).
    value = match.group(3)
    if _is_structural_placeholder_reference(value):
        return False
    if any(char in value for char in _EXPRESSION_CHARS):
        return False
    if _value_is_a_reference_to_a_credential(value):
        return False
    # ``--secret`` is the ONE flag whose argument is a store ENTRY NAME rather
    # than a credential value (``secrets/cli.py``'s ``NAME[=VAR]`` metavar). Its
    # argument may therefore be any DNS-1123 name — including a dotted catalogue
    # key such as ``wire.slash.credential`` — and masking it makes the documented
    # lookup impossible. ``--password``/``--token``/``--api-key`` keep masking
    # their argument: those flags bind a VALUE, and a name-shaped value there is
    # a passphrase typed into the command.
    if _is_store_entry_flag(match.group(_FLAG_GROUP)) and _is_reference_name(value):
        return False
    return True


def _BARE_SCHEME_REPLACEMENT(match: Match[str]) -> str:
    """Keep the ``bearer `` keyword; mask the value."""
    return match.group(0)[: match.start(2) - match.start(0)] + REDACTION_MARKER


#: The letters an escape leaves glued to the front of a NAME (agent review R1-3/R1-4).
#: ``json.dumps`` is the live renderer (``local_operator/harness/redaction.py``): it
#: writes the two-character spellings for a newline, a carriage return, a tab, a
#: backspace and a form feed, and ``\uXXXX`` for everything outside ASCII — so a
#: payload carrying a raw U+2028, which ``str.splitlines`` treats as a break too,
#: arrives as its own six-character spelling rather than as itself. ``\xNN`` is the
#: same spelling at byte width, which a decoded-at-the-wrong-width payload carries.
#:
#: **A named assumption, not a closed set** (agent review R1-4). A renderer that
#: spelled a break some other way — percent-encoding, say — would reproduce the false
#: positive these helpers close, and it is recorded rather than guessed at because the
#: surfaces this pass runs on are both JSON: a tool call's arguments and a tool result.
_ESCAPE_LETTERS = re.compile(r"u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|[nrtbf]")
#: The grouping is load-bearing: concatenation binds tighter than ``|``, so an
#: unparenthesised alternation would carry the backslash on its FIRST alternative
#: only and the rest would match a bare letter anywhere in the run.
_ESCAPED_BREAK = re.compile(r"\\(" + _ESCAPE_LETTERS.pattern + r")")


def _name_after_an_escape(match: Match[str]) -> str:
    """The name to judge, with the escape before it detached from its front.

    An assignment is scrubbed on more than one surface, and one of them is a
    RENDERING: a tool call is journaled as its JSON payload, where every newline
    inside a string arrives as the two characters ``\\`` and ``n``. The name group's
    class is ``[A-Za-z0-9_.\\-]``, so ``n`` is a name character to it, and a name
    that begins immediately after an escaped newline is therefore matched WITH the
    newline's own letter glued on. That is not a cosmetic difference: the count-trap
    exclusion (:func:`is_count_shaped`) keys on the FIRST segment of the name, so a
    count name arrives as itself with a stray ``n`` in front of it, the first
    segment stops being the count word, and the exclusion stops applying to exactly
    the construct it exists for.

    Measured 2026-09-21, and it is why this function exists: a ``write`` of ordinary
    Python source was flagged as carrying a credential, its value graded READABLE,
    and an escalated rotation notice filed for an assignment of a small integer
    constant, the file on disk holding no shape at all.

    **Only an ESCAPE's letters are detached, and only when the backslash is not
    itself escaped** (agent review R1-3, R2-F2). The first revision of this helper
    detached whatever followed a backslash, so a literal backslash before a
    single-segment credential name ate the name's own first letter, the name stopped
    being credential-shaped, and the mask was lost where ``origin/main`` had kept it.
    :data:`_ESCAPE_LETTERS` accepts only the escape spellings above, so a backslash
    that is not one changes nothing.

    The R1-3 answer left the other half of the same reading open, and R2-F2 measured
    it: a rendering writes a LITERAL backslash as TWO of them, so the character
    before the name is still a backslash and ``t`` is an escape letter — the strip
    ate it, ``oken`` is not a credential name, and the mask was gone with no hit and
    nothing registered, so no later exact-value pass could contain it either.
    Measured 2026-09-21: ``"\\\\" + "token=" + <value>`` was masked at
    ``origin/main`` and came back READABLE here. A doubled backslash is the one
    spelling where this reading is DECIDABLE — a backslash with a backslash before it
    is an escaped literal, and the letter after it is the name's own — so it is the
    one spelling where the answer may not be guessed.

    What stays undecidable is stated rather than smoothed over: an UNDOUBLED
    backslash before a name whose first letter is an escape letter IS that escape's
    spelling on the surfaces this pass reads (a tool call's arguments and a tool
    result are both JSON), so the name really does begin after it and the mask is
    correctly absent — the same reading that spares ``C:\\tokens``, where the
    pre-escape grammar masked a path segment. On a surface where such a backslash is
    a literal (a shell word) that is a loss, and it is the residual this helper
    cannot settle from the bytes at hand.

    The letters are read off the NAME rather than off the text before it, because the
    name group starts INSIDE the escape: its first character is the escape's own
    letter, and the backslash is the character before the match.

    An escape's letters belong to the escape, so they are removed before the name is
    judged. The mask does not move: only the VERDICT depends on the name, and for
    every name that is not count-shaped the stripped reading and the matched one
    agree.
    """
    name = match.group(1)
    start = match.start(1)
    # ``start < 2 or match.string[start - 2] != "\\"`` is the "the backslash is not
    # ITSELF escaped" half of the docstring's rule (agent review R2-F2): a doubled
    # backslash is how a rendering writes a literal one, so the name after it
    # follows a literal backslash and the letter at its front is its own.
    if start and match.string[start - 1] == "\\" and (start < 2 or match.string[start - 2] != "\\"):
        letters = _ESCAPE_LETTERS.match(name)
        if letters is not None:
            return name[len(letters.group(0)) :]
    return name


def _value_before_an_escape(value: str) -> str:
    """The value the JUDGEMENT reads: the run before the rendering's first break.

    The mirror of :func:`_name_after_an_escape`, and the division of labour between
    the judgement and the mask is the whole of it (agent review R1-2). The MASK
    keeps the entire run — the grammar runs across an escaped break, because a value
    whose own bytes carry one is a value the rendering only re-spelled, and
    stopping the mask there published its tail while the hit still graded
    ``complete=True``, and published it with no hit at all when the run before the
    break was shorter than the floor. The JUDGEMENT reads the run before the break,
    because that is the value as the operator wrote it: on a surface where newlines
    are newlines the same assignment's value stops at the same place, so the two
    surfaces agree on what the value IS, and the rendered one masks strictly more.

    Measured against ``origin/main``, in one process over the whole corpus: this
    releases nothing the truncated reading did not already release — the run before
    the break IS the value that reading judged — and it masks everything that
    reading masked, plus the tail it had left readable. 0 of the 346 pre-existing
    rows move.

    **Below the rule's own floor the escape is not a break this rule may trust.**
    A run shorter than :data:`_ASSIGNED_VALUE_MIN_CHARS` is not a value at all (it
    is EMPTY when the value opens with an escape), and the mask's floor is the
    evidence that what follows the escape is part of the value rather than the next
    line — the grammar could not have matched otherwise. So the whole run is judged,
    which is what ``origin/main`` did, and a value that opens with an escape keeps
    its mask.
    """
    before = _ESCAPED_BREAK.split(value, maxsplit=1)[0]
    if len(before) >= _ASSIGNED_VALUE_MIN_CHARS:
        return before
    return value


def _is_an_ambiguous_query_param(match: Match[str]) -> bool:
    """Whether an assignment match is a URL query parameter of an ambiguous name.

    ``?key=…`` / ``&api_key=…`` — the character before the name is the query
    separator, and the name is one of the spellings the query table entry judges
    with the value proof (:data:`_AMBIGUOUS_QUERY_PARAM_NAMES`). The query entry
    runs EARLIER in the table and masks every value it can match, so the
    deferral below (:func:`_assignment_value_guard`) is for the class that entry
    RELEASES: a readable hyphen phrase under one of these names is a released
    value here too, and without this predicate the strong-name reading of
    ``api_key`` would take the query surface's own release straight back.
    """
    index = match.start(1) - 1
    if index < 0 or match.string[index] not in "?&":
        return False
    return match.group(1).lower() in _AMBIGUOUS_QUERY_PARAM_NAMES


#: The characters the query entry's value class stops at, spelled ONCE: its
#: pattern carries ``[^&\s\"'#]`` and the assignment rule's deference below has
#: to read the value to the same boundary (agent review R1-1).
_QUERY_VALUE_STOP = re.compile(r"[&\s\"'#]")


def _query_value_prefix(run: str) -> str:
    """The run as the QUERY entry reads it: everything up to its value boundary.

    WHY this and not the assignment rule's own value: that rule's run is
    ``[^\\s]{4,200}``, so ``key=<phrase>&env=prod`` matched as ONE span — the
    deference was judged over the whole compound, missed the release, and this
    rule then masked ``&env=prod``, which ``origin/main`` had kept (agent review
    R1-1). The query surface's value ENDS at the first ``&``, ``#``, quote or
    whitespace, and so does the judgement.
    """
    return _QUERY_VALUE_STOP.split(run, maxsplit=1)[0]


#: A client word (the ``client-inline-password`` alternation) or ``kubectl``,
#: as a command word. Used to decide which of them OWNS a ``-p`` flag.
_CLIENT_OR_KUBECTL_WORD = re.compile(
    r"(?i)(?<![A-Za-z0-9_.\-])(mysql|mysqldump|psql|pg_dump|pg_restore|mongo|mongosh|"
    r"clickhouse-client|redis-cli|influx|kubectl)(?=[ \t])"
)


def _client_inline_password_guard(match: Match[str]) -> bool:
    """Refuse a ``-p`` that belongs to ``kubectl``, not to the database client.

    ``kubectl logs -p`` means "previous container", and its argument is a pod
    name. The rule's 200-character gap let a client word earlier on the line (a
    ``psql`` in a wake message, then ``kubectl logs -p`` and a pod) claim the
    flag. The flag belongs to the LAST command word before it, so a ``kubectl``
    there releases it, while a client named after the ``kubectl`` (``kubectl
    exec … -- mysql …``) still owns its flag. PR #3789 review R4.
    """
    words = _CLIENT_OR_KUBECTL_WORD.findall(match.group(1))
    if match.group(1).rstrip()[-2:] not in ("-p", "-P") or not words:
        return True
    return words[-1].lower() != "kubectl"


#: Strong issuer-prefixed credential token patterns checked against lookup keys
#: inside :func:`is_program_auth_lookup` so a literal key passed to a helper call
#: or subscript still stays masked and blocked.
_AUTH_LOOKUP_STRONG_PREFIX_RE = re.compile(
    r"^(?:"
    r"AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|"
    r"sk-ant-[A-Za-z0-9_\-]{12,}|sk-proj-[A-Za-z0-9_\-]{12,}|"
    r"sk-or-v1-[A-Za-z0-9_\-]{16,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_\-]{16,}|"
    r"xox[baprs]-[A-Za-z0-9\-]{16,}|"
    r"AIza[0-9A-Za-z_\-]{30,}|"
    r"wandb_v1_[A-Za-z0-9_\-]{20,}"
    r")$"
)
_AUTH_LOOKUP_PLAIN_SLUG_RE = re.compile(r"^[a-z]+(?:[-_][a-z]+)+$")
_AUTH_LOOKUP_REPEATED_FILLER_RE = re.compile(r"^[xX*._0-9\-]+$")
_AUTH_LOOKUP_LONG_HEX_RE = re.compile(r"^[0-9a-fA-F]{32,}$")

# ``npmrc-auth-token`` also sees the suffix of longer identifiers in source code
# (for instance ``vault_auth`` assigned a config lookup). Only discount a
# complete single-key call or subscript lookup ending on the same line (LF or
# CRLF), never a literal, a non-empty fallback, or a prefix of a run that might
# carry another credential without whitespace.
_AUTH_LOOKUP_RE = re.compile(
    r"""[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*(?:(?P<call>\()|\[)"""
    r"""(?P<quote>['"])(?P<key>[a-zA-Z_][\w.-]*)(?P=quote)(?(call)\)|\])"""
    # A literal fallback can follow the first whitespace. Require the end of
    # the line/expression, allowing only an empty default and an optional next
    # keyword argument in a separate run (so the scanner still sees it).
    r"(?:[ \t]+or[ \t]+\{\})?\)*"
    r"(?:,?[ \t]*(?:\r?\n|$)|,(?=[ \t]+[a-zA-Z_]\w*[ \t]*=(?!=)))"
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _auth_lookup_key_looks_like_secret_literal(value: str) -> bool:
    """Whether an auth-lookup key string itself resembles a secret literal."""
    if _AUTH_LOOKUP_STRONG_PREFIX_RE.match(value) or is_vendor_prefixed_token(value):
        return True
    if len(value) < 16:
        return False
    if _AUTH_LOOKUP_PLAIN_SLUG_RE.match(value):
        return False
    lowered = value.lower()
    if (
        len(set(lowered)) <= 3
        or (_AUTH_LOOKUP_REPEATED_FILLER_RE.match(value) and len(set(lowered)) <= 4)
        or "xxx" in lowered
        or "***" in value
    ):
        return False
    if _AUTH_LOOKUP_LONG_HEX_RE.match(value) and _shannon_entropy(value) >= 2.8:
        return True
    has_lower = any(c.islower() for c in value)
    has_upper = any(c.isupper() for c in value)
    has_digit = any(c.isdigit() for c in value)
    has_symbol = any(not c.isalnum() for c in value)
    classes = sum((has_lower, has_upper, has_digit, has_symbol))
    entropy = _shannon_entropy(value)
    if has_digit and classes >= 2 and entropy >= 3.2:
        return True
    if len(value) >= 20 and has_lower and has_upper and entropy >= 3.5:
        return True
    return False


def is_program_auth_lookup(match: Match[str]) -> bool:
    """Whether an ``npmrc-auth-token`` match is a benign program lookup expression.

    Shared across ``redaction_shapes``, ``guardrails.git_secrets``, and
    ``harness.artifact_integrity`` so all three surfaces agree on program
    lookups while keeping bare ``_auth`` and registry-scoped ``_authToken``
    entries, literal fallbacks, and secret-shaped lookup keys masked & blocked.
    """
    start = match.start()
    if not start or not (match.string[start - 1].isalnum() or match.string[start - 1] == "_"):
        return False  # Bare and registry-scoped keys remain authoritative.
    # The shared shape's value (group 2) stops at whitespace; inspect the rest
    # of the same line from that exact offset rather than trusting a truncated
    # expression.
    lookup = _AUTH_LOOKUP_RE.match(match.string, match.start(2))
    if not lookup:
        return False
    return not _auth_lookup_key_looks_like_secret_literal(lookup.group("key"))


#: HTTP ``Authorization`` schemes. A ``Basic <base64>`` or ``Bearer <token>`` value
#: is quoted and has whitespace, yet its SECOND word is the credential, so a
#: scheme-led value is never released by :func:`is_quoted_multiword_auth_value`.
_HTTP_AUTH_SCHEMES = frozenset(
    {"basic", "bearer", "token", "digest", "bot", "negotiate", "ntlm", "apikey", "hoba"}
)
#: Splits a quoted ``*_AUTH`` value into the tokens judged one by one: whitespace,
#: the ``=``/``:`` of ``key=value``/``key: value`` pairs, ``,``/``;``, quotes,
#: braces, brackets and parentheses (round-1 review on PR #5399, R1-1: the
#: credential is usually the 2nd or 3rd word, or the value of an inner pair).
_AUTH_VALUE_SPLIT_RE = re.compile(r"[\s=:,;'\"`{}\[\]()<>]+")
#: Inner quoted strings are ALSO judged whole, so base64 padding survives
#: (``{"auth":"dXNl…=="}``) where the ``=`` split would cut it off.
_AUTH_VALUE_INNER_QUOTED_RE = re.compile(r"\"([^\"\s]+)\"|'([^'\s]+)'")
#: An opaque run (base64/base64url/hex/random token) of 20+ characters.
_AUTH_VALUE_OPAQUE_RE = re.compile(r"[A-Za-z0-9+/_\-]{20,}={0,2}")
#: Padded base64 of any length (``dXNlcjpwYXNz==`` is a short ``user:pass``).
_AUTH_VALUE_PADDED_B64_RE = re.compile(r"[A-Za-z0-9+/]{4,}={1,2}")
_AUTH_VALUE_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
#: A separator-free run mixing letters and digits (``hunter2pass``). Runs split
#: by ``-``/``.``/``_`` (``acme-prod-123456``, ISO timestamps) are not one run.
_AUTH_VALUE_MIXED_RUN_RE = re.compile(
    r"(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{8,}"
)
#: A dotted field path (``protoPayload.authenticationInfo.principalEmail``): each
#: segment is judged on its own, as a long camelCase path otherwise reads as a
#: high-entropy mixed-case literal.
_AUTH_VALUE_FIELD_PATH_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
#: Service-account principals appear in exactly these audit-log filters.
_AUTH_VALUE_SA_EMAIL_RE = re.compile(r"[\w.-]+@[\w.-]+\.iam\.gserviceaccount\.com")
#: Words that make a value read as prose or a query rather than a credential pair.
_AUTH_VALUE_PLAIN_WORD_RE = re.compile(r"[a-z]+(?:[A-Z][a-z]+)*|[A-Z][a-z]+(?:[A-Z][a-z]+)*")
_AUTH_VALUE_QUERY_OPERATORS = frozenset({"AND", "OR", "NOT"})


def _auth_value_token_is_credential(token: str) -> bool:
    """Whether one token of a quoted ``*_AUTH`` value looks like a credential."""
    if _AUTH_VALUE_SA_EMAIL_RE.fullmatch(token):
        return False
    if _AUTH_VALUE_FIELD_PATH_RE.fullmatch(token):
        return any(_auth_value_token_is_credential(part) for part in token.split("."))
    return bool(
        _AUTH_LOOKUP_STRONG_PREFIX_RE.match(token)
        or is_vendor_prefixed_token(token)
        or _AUTH_VALUE_UUID_RE.fullmatch(token)
        or _AUTH_VALUE_OPAQUE_RE.fullmatch(token)
        or _AUTH_VALUE_PADDED_B64_RE.fullmatch(token)
        or _AUTH_VALUE_MIXED_RUN_RE.search(token)
        or _auth_lookup_key_looks_like_secret_literal(token)
    )


def is_quoted_multiword_auth_value(match: Match[str]) -> bool:
    """Whether an ``npmrc-auth-token`` match is a quoted multi-word ``*_AUTH`` value.

    Field case 2026-12-17 (session 3d8c6adca31b, guard 0.126.5): a runbook line
    assigning ``GAT_AUTH`` a single-quoted Cloud Logging filter
    (``resource.type="service_account" AND protoPayload.methodName=…``)
    was refused by ``pre-push-secret-leak`` and masked by redaction. npm's
    ``_auth``/``_authToken`` value is base64 or an opaque token and never holds
    whitespace, so a match is released only when ALL hold:

    - a SUFFIX of a longer identifier (``FOO_AUTH=``), never the bare ``_auth=``
      or registry-scoped ``//host/:_authToken=`` npm spellings, and never an npm
      config identifier (``NPM_AUTH``, ``NPM_CONFIG__AUTH``);
    - the value opens with a quote that closes on the SAME line;
    - the quoted text holds at least two whitespace-separated words, the first
      not an HTTP auth scheme (``Bearer``/``Basic``/…);
    - NO token (split on whitespace, ``=``, ``:``, ``,``, quotes, braces and
      brackets) is credential-shaped, i.e. a strong-prefix or vendor token, UUID,
      20+ character opaque run, padded base64, a letter+digit run, or anything
      :func:`_auth_lookup_key_looks_like_secret_literal` flags;
    - at least one token is a plain word or a query operator (``AND``/``OR``/
      ``NOT``, or an ``=`` comparison).

    Round-1 review on PR #5399 (R1-1) measured 21 credential lines released by
    the first, word-shape-only version (``"Splunk <uuid>"``, ``"default <pw>"``,
    ``"host=db password=<tok>"``, docker ``auths`` JSON, ...); every token is now
    judged, so the credential in the 2nd or 3rd position keeps the line blocked.
    Shared by redaction, ``guardrails.git_secrets`` and
    ``harness.artifact_integrity`` through the shape's guard.
    """
    text = match.string
    start = match.start()
    if not start or not (text[start - 1].isalnum() or text[start - 1] == "_"):
        return False
    ident_start = start
    while ident_start > 0 and (text[ident_start - 1].isalnum() or text[ident_start - 1] == "_"):
        ident_start -= 1
    if "npm" in text[ident_start:start].lower():
        return False
    value_start = match.start(2)
    quote = text[value_start]
    if quote not in ("'", '"'):
        return False
    close = text.find(quote, value_start + 1)
    line_ends = [
        pos for pos in (text.find("\n", value_start), text.find("\r", value_start)) if pos >= 0
    ]
    if close < 0 or (line_ends and close > min(line_ends)):
        return False
    content = text[value_start + 1 : close]
    words = content.split()
    if len(words) < 2:
        return False
    if words[0].strip("\"'`()[]{}<>,;:=").lower() in _HTTP_AUTH_SCHEMES:
        return False
    if is_vendor_prefixed_token(content):
        return False
    tokens = [token for token in _AUTH_VALUE_SPLIT_RE.split(content) if token]
    quoted = [a or b for a, b in _AUTH_VALUE_INNER_QUOTED_RE.findall(content)]
    if any(_auth_value_token_is_credential(token) for token in (*tokens, *quoted)):
        return False
    return "=" in content or any(
        token in _AUTH_VALUE_QUERY_OPERATORS or _AUTH_VALUE_PLAIN_WORD_RE.fullmatch(token)
        for token in tokens
    )


def _npmrc_auth_token_guard(match: Match[str]) -> bool:
    """Keep real ``.npmrc`` auth tokens masked; release program lookups and prose values."""
    return not (is_program_auth_lookup(match) or is_quoted_multiword_auth_value(match))


#: The assignment scanner reads a colon inside a raw workflow check as a binding
#: and can register the entire regex tail. Prove the *literal*, not just a word
#: or a credential-shaped key: only the fixed GitHub Actions permission and a
#: closed set of anchors, whitespace and boundaries, between matching quotes.
_PERMISSION_PREFIX = re.compile(
    r"(?<![^\s(,=])r(?P<quote>[\"'])(?:\(\?m\))?(?:\^|\\A)(?:\\s[*+?]?)?(?:\\b)?id-token\Z"
)
_LONGEST_PERMISSION_PREFIX = len(r'r"(?m)\A\s*\bid-token')
_PERMISSION_VALUE = re.compile(r"(?:\\s[*+?]?)?write(?:\\b|(?:\\b)?(?:\\s[*+?]?)?(?:\$|\\Z))")


def _is_permission_pattern(match: Match[str]) -> bool:
    """Recognize a complete source expression, never a prefix of the greedy value."""
    if match.group("separator") != ":" or match.group(3):
        return False
    if not _PERMISSION_VALUE.fullmatch(match.group(4)):
        return False
    # An escape like \A or \b can glue its letter to the scanner's name. Prove
    # the exact key back from the colon instead, keeping the lookbehind on the
    # original string so an identifier or 'fr' cannot supply the raw prefix.
    colon = match.end("name")
    text = match.string
    prefix = _PERMISSION_PREFIX.search(text, max(0, colon - _LONGEST_PERMISSION_PREFIX), colon)
    if prefix is None:
        return False
    end = match.end(4)
    return text.startswith(prefix["quote"], end) and (
        end + 1 == len(text) or text[end + 1] in ",) \t\r\n"
    )


def _assignment_value_guard(match: Match[str]) -> bool:
    """The checks both spellings of the named-assignment rule share.

    The marker check is the "do not mask twice" half: rules run in order, so a
    DSN inside ``MONGO_DSN=`` is masked by the DSN rule first — password gone,
    user and host kept readable — and this rule would otherwise match the same
    value again and swallow the whole thing, taking back the host it had just
    preserved and splitting the marker on the ``]`` the value class stops at.
    Measured while building the table: the unguarded pair produced
    ``MONGO_DSN=[redacted]]@host``.

    The rest is the name/value judgement, and none of it depends on which
    spelling matched: a credential NAME that is not a count, a value that looks
    like a credential rather than an expression, and not a keyword argument.
    Everything below the name check is a false positive that rewrites ordinary
    code (see ``_looks_like_an_expression`` for the census that forced it).
    """
    if REDACTION_MARKER in match.group(4):
        return False
    name = _name_after_an_escape(match)
    if not is_credential_name(name) or is_count_shaped(name):
        return False
    # ...and a NAME sitting in a credential FLAG's argument is the FLAG rule's
    # judgement, not this one's: both rules look at the same bytes, and the second
    # reading of a span the flag rule rejected is an assignment (agent review R1-1,
    # see :func:`_is_a_credential_flags_argument`).
    if _is_a_credential_flags_argument(match):
        return False
    # ...and a credential FLAG's argument is a NAME this rule must not judge: on
    # the ``--secret`` flag set with ``=``, the text left of the ``=`` is the flag itself,
    # so this rule reads ``--secret`` as the assignment's NAME and the store's entry as its VALUE.
    # Refusing here — and only when the value is name-shaped — hands the ``=``
    # spelling the verdict :func:`_flag_value_guard` reaches for the space spelling
    # (one verdict per argument, whichever character binds it) and keeps a
    # VALUE-shaped argument on this rule's own path, which is why a token after
    # ``--token=`` still masks and still carries the flag rule's label. See
    # :func:`_value_is_a_reference_to_a_credential` for the failure that motivated it.
    if _CLI_CREDENTIAL_FLAG_NAME.match(name):
        # The ``=`` spelling of ``--secret`` binds a store ENTRY NAME, so the
        # same DNS-1123 release the space spelling gets in
        # :func:`_flag_value_guard` applies here. Kept on the store-entry flag
        # only: ``--token=`` still binds a value and still masks.
        if _is_store_entry_flag(name) and _is_reference_name(match.group(4)):
            return False
        if _value_is_a_reference_to_a_credential(match.group(4)):
            return False
    if _is_permission_pattern(match):
        return False
    # The VALUE is read the way the NAME is: the rendering's line breaks are line
    # breaks for the judgement too, so what is judged is the run before the first
    # of them while the mask covers the whole run (see
    # :func:`_value_before_an_escape`).
    #
    # ...and a QUERY-PARAMETER spelling of an ambiguous name defers to the query
    # entry's value proof for the class that entry releases: ``?key=…`` and
    # ``?api_key=…`` are how a public item identifier travels, and the query
    # entry (earlier in the table) releases the readable hyphen phrase there.
    # Without this clause the STRONG reading of ``api_key`` would take that
    # release straight back — the query rule releases ``?api_key=…`` and
    # this rule, which cannot see the ``?``, would immediately re-mask it. Every
    # other value keeps this rule's verdict.
    #
    # The judgement reads the phrase over the QUERY entry's OWN value boundary
    # (first ``&``, ``#``, quote or whitespace — :func:`_query_value_prefix`),
    # not this rule's greedy run: judging the run whole missed the release on
    # ``key=<phrase>&env=prod`` and then masked the trailing parameter that
    # ``origin/main`` had kept (agent review R1-1), and nothing past the
    # boundary may sit inside a mask.
    if _is_an_ambiguous_query_param(match) and _is_readable_hyphen_phrase(
        _query_value_prefix(_value_before_an_escape(match.group(4)))
    ):
        return False
    if _value_is_not_a_credential(
        _value_before_an_escape(match.group(4)),
        name=name,
        strong=is_strong_credential_name(name),
    ):
        return False
    return not _is_keyword_argument(match)


def _assignment_guard(match: Match[str]) -> bool:
    """The guard of the UNQUOTED spelling: a quoted value is never this rule's.

    The delegation is the fix for the over-masking measured on the operator's own
    transcripts (2026-09-20). This grammar's value class is greedy to a delimiter
    and a quote IS a delimiter, so on compact JSON the run crossed the closing
    quote into the NEXT FIELD: an ``access_token``/``refresh_token`` pair in one
    object matched the first value PLUS the neighbouring key and value, which
    masked the neighbour's KEY (over-masking, the defect the negative half of the
    corpus exists to prevent) and then, quite correctly for that match, graded a
    fragment of the swallowed text as exposed and filed a rotation demand for a
    credential that had been covered whole.

    A quoted value therefore belongs to the QUOTED spelling of this same rule
    (the second ``credential-assignment`` entry in the table), which is the only
    one of the two that can find where a quoted value ENDS. The
    unquoted spelling keeps this grammar unchanged: a value with no delimiter to
    stop at must keep the length bound and the terminating-delimiter rule, and
    narrowing it would publish the tail of a credential containing a quote — the
    corpus case whose reason is "a quote inside an unquoted value".
    """
    if match.group(3):
        return False
    return _assignment_value_guard(match)


#: Field names whose quoted value may be an IDENTIFIER: the NAME of a setting
#: or variable in a ``{"key": …, "value": …}`` / ``{"name": …}`` record. ``key``
#: ends in a credential word, so the quoted rule masked ``"key": "setting_1042"``
#: (2,900 of 3,000 rows in PR #3789 QA's fixture) because its four digits put it
#: past the word-shaped release (``_WORD_SHAPED_MAX_DIGITS``): a name redacted,
#: which the redaction policy forbids. The credential in such a record sits
#: under ``value`` and is judged by the indirect-name rule through this name.
_IDENTIFIER_FIELD_NAMES = frozenset({"key", "name"})

#: A word-led compound NAME: a 2+-letter word, then segments that are each ALL
#: letters or ALL digits (``setting_1042``, ``release-20261111``, ``app.v.2``).
#: The per-segment purity is the discriminator against an opaque value under a
#: bare ``key``, which the corpus pins as masked (``test_a_weak_name_still_
#: masks_an_opaque_value``): a UUID starts with a hex run that mixes digits and
#: letters, a hex/base64 key carries no separator, and a random token's
#: segments mix both.
_IDENTIFIER_FIELD_VALUE = re.compile(r"[A-Za-z]{2,}(?:[_.\-](?:[A-Za-z]+|[0-9]+))+")


def _is_identifier_field_value(match: Match[str]) -> bool:
    """Whether a quoted ``"key"``/``"name"`` field holds a word-led NAME."""
    if match.group("name").lower() not in _IDENTIFIER_FIELD_NAMES:
        return False
    value = match.group(4)
    return (
        len(value) <= 64
        and _VENDOR_PATTERN.search(value) is None
        and _IDENTIFIER_FIELD_VALUE.fullmatch(value) is not None
    )


def _assignment_guard_quoted(match: Match[str]) -> bool:
    """The guard of the QUOTED spelling: group 3 is the delimiter, not a refusal.

    Written out rather than aliased to ``_assignment_guard`` because the
    delegation there is exactly what must not happen here — every match of this
    rule has a non-empty group 3 by construction, so the shared body is the whole
    of the judgement.
    """
    if _is_identifier_field_value(match):
        return False
    return _assignment_value_guard(match)


def _url_contains_credential(value: str) -> bool:
    """Keep URL guards consistent with the DSN's structural-reference decision.

    Releasing only the DSN component is insufficient: the named-URL rule and
    assignment fallback would immediately mask the same example again. Judge
    only the exact userinfo component recognized by their existing patterns;
    query credentials and opaque userinfo keys retain their independent proof.
    Do not URL-decode a percent-encoded password into apparent reference syntax.
    """
    for pattern in (_URL_USERINFO_PASSWORD, _URL_USERINFO_PASSWORD_PLAIN):
        for match in pattern.finditer(value):
            # Both existing patterns start at :// and end at @. Split on the
            # first colon only: later colons are part of a genuine password.
            password = match.group(0)[3:-1].partition(":")[2]
            if not _is_structural_placeholder_reference(password):
                return True
    return bool(_URL_CRED_QUERY.search(value) or _URL_KEY_USERINFO.search(value))


def _url_value_guard(match: Match[str]) -> bool:
    """A ``*_URL``/``*_URI``/``*_DSN`` name whose VALUE carries a credential.

    See :data:`CREDENTIAL_SHAPES` for why the value has to prove itself: masking
    every endpoint URL would blind the agent to ordinary output.
    """
    name = match.group(1).lower()
    if not any(hint in name for hint in _URL_NAME_HINTS):
        return False
    return _url_contains_credential(match.group(4))


#: The query-parameter names whose VALUE gets the ambiguous-name value proof,
#: and the boundary of that release: ``key`` and its ``api[-_]?key`` spellings
#: are how a PUBLIC item identifier travels in a URL (a LaunchDarkly flag read
#: is one), while ``token``, ``password``, ``secret``, ``sig`` and the rest of
#: the rule's names have no reading but a credential and keep masking any value.
#: Deliberately a NAME LIST rather than ``not is_strong_credential_name``: the
#: line here is the SURFACE (a query string names an item) rather than the
#: name's spelling, and ``apikey`` is strong by the key-qualifier test.
_AMBIGUOUS_QUERY_PARAM_NAMES = frozenset({"key", "apikey", "api_key", "api-key"})


def _query_param_guard(match: Match[str]) -> bool:
    """Whether a credential query parameter's value must be masked.

    Every parameter but the ambiguous names above is masked whatever it carries —
    that is what this rule has always done. For the ambiguous ones the value is
    judged the way the assignment rule judges a weak name's, and by the SAME
    predicate (:func:`_is_readable_hyphen_phrase`): a readable lowercase hyphen
    phrase is the NAME of the item the URL addresses, while an opaque value —
    hex, base64, a UUID — keeps its mask through the class's caps.
    """
    name = match.group(1).lstrip("?&").rstrip("=").lower()
    if name not in _AMBIGUOUS_QUERY_PARAM_NAMES:
        return True
    return not _is_readable_hyphen_phrase(match.group(2))


#: The credential SHAPES, as ``(label, pattern, replacement, secret_group)``.
#:
#: ORDER IS LOAD-BEARING and runs most-specific first:
#:
#: * the PEM block precedes the name rules, because a ``"private_key"``
#:   assignment would otherwise mask the bare PEM header alone and leave
#:   the key material readable;
#: * the DSN password precedes the ``*_URL`` rule, so ``MONGO_DSN=`` keeps its
#:   user and host readable instead of being masked wholesale;
#: * the named rules precede the bare issuer prefixes, so a value keeps the
#:   label that explains WHY it was masked.
#:
#: Every rule needs a credential to be spelled in a way its issuer spells one.
#: A high-entropy fragment with none of these around it is left alone, and that
#: is a decision, not an oversight: an entropy heuristic on this surface would
#: rewrite build ids, content hashes, model names and base64 thumbnails — text
#: the agent must read — while still missing every secret that is a command's
#: own choice of words (see the module docstring's residual note).
#: Character classes for a credential VALUE. A value runs to its real end and a
#: quote INSIDE it is part of it: excluding the quote characters from a class is
#: how three separate rules came to mask a prefix and publish the tail under a
#: notice that claimed the whole credential was masked. Use these (with a floor
#: lookahead) for every opaque token; keep a wrapping quote out with a lookahead
#: where the spelling allows one.
_MIXED_CLASS = r"[A-Za-z0-9._~+/=-]"
_B64_CLASS = r"[A-Za-z0-9+/=]"


def _tolerant(token_class: str) -> str:
    """A token-shaped value that may contain quotes."""
    return token_class + r"+(?:\x27\x22" + token_class + r"+)*"


#: The PEM header phrase, as a compiled test rather than a substring: `"BEGIN"` alone
#: matches prose (`"private_key": "BEGINNER guide"`) and the file's own marker words.
_PEM_HEADER_PHRASE = re.compile(r"-{1,4}[\x27\x22]?-{1,4}BEGIN [A-Z0-9 ]*PRIVATE KEY")

#: Openers of the MULTI-LINE secret shapes: a shape that matches only once its
#: closing line is in view, so a scrub over a bounded head of the text misses it
#: when the close falls past that head. A bounded scrubber that still finds one of
#: these in its scrubbed output must rescan the whole text (security review r4,
#: S-9, ``notifications.compose._scrubbed_snippet``). Searched against UPPER-CASED
#: text, as :data:`_PEM_HEADER_PHRASE` is elsewhere in this module. Extend this
#: tuple when a new multi-line shape lands, and every bounded scrubber follows.
MULTI_LINE_SECRET_OPENERS: tuple[re.Pattern[str], ...] = (_PEM_HEADER_PHRASE,)


#: One NUMBERED unit of a tool's line numbering: an optional opening bracket, the digit
#: run, an optional closing bracket, whitespace, and an optional separator.
#:
#: It is a NAMED fragment rather than inline text because the `-open` rule needs a second
#: spelling of this unit (`_PEM_PREFIX_UNIT_MAX`, below), and a second hand-written copy
#: of a grammar fragment is exactly how the shape table and the pipe's classifier drift
#: apart — the defect Q9-F1/Q10-F1 recorded above, one level down.
_PEM_PREFIX_UNIT = r"\[?\d+\]?[ \t]*(?:(?:[.)\]]|\.\]|->|[|:>-])[ \t]*)?"

#: bat's boxed numbering (`│ 12 │`). Its digit run is delimited on BOTH sides, so it has
#: no partial form to spell: no unit and no content can extend into it.
_PEM_PREFIX_BOX_UNIT = r"\u2502[ \t]*\d+[ \t]*\u2502[ \t]*"

#: The line-number prefix tools actually emit, as ONE definition shared by the shape
#: table and the pipe's own body classifier (``tools/builtin.py`` imports these). A second
#: hand-written allowance is what published the body for `cat -n` output after the shape
#: rule had been fixed (Q10-F1): the pipe masks BEFORE the table ever runs, so a divergence
#: between the two is a silent leak rather than a missed match.
#:
#: Covered: `12|`, `12:`, `12>`, `12->`, `12)`, `12.]`, `[12]`, `12<TAB>` (cat -n), bat's
#: `│ 12 │`, any of them repeated (`3| 4| …`), with spaces or a TAB around the separator,
#: and it is built from the two units above so that a third spelling (this rule's maximal
#: one) cannot be written by hand beside it.
LINE_PREFIX = (
    r"[ \t]*(?:(?:"
    # THE SEPARATOR'S TRAILING WHITESPACE LIVES INSIDE THE OPTIONAL GROUP, and that
    # is the difference from `[ \t]*(?:SEP)?[ \t]*`. Both accept exactly the same
    # strings (`[ \t]*` | `[ \t]*SEP[ \t]*`), but this one consumes a run of
    # whitespace in ONE place per unit instead of two, and that removes a whole
    # family of partition paths: the old spelling could split a gap between two
    # digit runs across the trailing and the leading `[ \t]*`, so 2**k paths for
    # k digit runs on a line. Measured on the released fragment: one 65-character
    # numeric table row (`%8d`-padded columns, i.e. a numpy row or a padded column
    # dump) cost 1.34 s in `PEM_HEADER_LINE_RE.search` and 1.74 s in
    # `PEM_BODY_LINE_RE.match`; 48 characters of space-separated 2-digit runs did
    # not return in 190 s. This spelling: 12 ms and 14 ms for the same 65
    # characters.
    #
    # IT DOES NOT REMOVE THE EXPONENTIAL, and the comment says so because the next
    # reader will otherwise "simplify" one of two things back. The remaining paths
    # are the DIGIT runs: a unit may end in the middle of `\d+` (nothing forbids it
    # when no separator follows), and every split is live, so the engine still
    # walks 2**k for k digit runs. THREE OTHER language-preserving spellings were
    # measured alongside this one — whitespace made maximal with a `(?![ \t])`
    # assertion, possessive `[ \t]*+`, and both together — and all four still grow
    # by a factor per digit run. Two narrower spellings are NOT available: making `\d+`
    # possessive or forbidding a unit to end before a digit both DROP matches
    # (`12 34 MIIEowIBAAKCA` is a doubly-numbered body line that the second loses
    # outright), and a dropped body line is a published key, which is the one
    # failure this grammar must not have. The cost is therefore bounded by a
    # number of partitions INHERENT to the language, and the fix for a caller that
    # runs it over arbitrary text is a guard or a linear matcher, not a cheaper
    # fragment: `local_operator/tools/builtin.py` shields its two hot call sites
    # with necessary-condition gates and records the residual.
    + _PEM_PREFIX_UNIT
    + r"|"
    + _PEM_PREFIX_BOX_UNIT
    + r")+)?"
)

#: A line separator in either spelling: escaped (inside a JSON value) or real, CRLF
#: included.
LINE_SEP = r"(?:\\r\\n|\\n|\r\n|\n|\r)"

#: The body grammar's FLOOR: how many class characters a body line needs to stand on its
#: own. It is a NAME because three readers ask three different questions of it — the body
#: grammar accepts at exactly this width, `tools/builtin.py` HOLDS a cap-forced cut back
#: to the line boundary by at most `PEM_BODY_FLOOR - 1` bytes when a release can end in
#: the MIDDLE of a line, and this branch's linear deciders
#: (`pem_body_line` / `pem_end_line` / `pem_header_line_end`) read it for both arms of
#: the grammar they decide. `#1445` landed the constant and the hold (#1445's own comment
#: carried the note that this branch would be the third reader, spelling an `8` / `7`
#: pair by hand); the deciders read `PEM_BODY_FLOOR` and `PEM_BODY_FLOOR - 1` now, because
#: a decider a byte BELOW the hold's floor under-holds — the fragment is then read as
#: PROSE, which closes the block and publishes what follows, which is the leak direction.
PEM_BODY_FLOOR = 8

#: The floor's two spellings, as the regexes need them and built from the number above:
#: a MINIMUM run (a line that stands on its own) and a run bounded one below it (the
#: truncated-line allowance). Not restated as a literal anywhere below.
_PEM_FLOOR_MIN_RUN = "{" + str(PEM_BODY_FLOOR) + ",}"
_PEM_FLOOR_SUB_RUN = "{1," + str(PEM_BODY_FLOOR - 1) + "}"

#: One PEM body line with that prefix. `PEM_BODY_FLOOR` characters is the floor for a
#: line that stands on its own; a SHORTER line counts only when a full one follows it (a
#: truncated run) or when it is the block's last line before the closing quote or the end
#: of the text — inside an open block nothing may be published, which is the block's
#: whole point (Q10-F2: a sub-eight-character line in the MIDDLE published everything
#: after it, and a short FINAL line published where the previous head masked).
_PEM_FULL_LINE = r"[A-Za-z0-9+/=]" + _PEM_FLOOR_MIN_RUN + r",?[ \t]*"
_PEM_SHORT_MID_LINE = (
    r"[A-Za-z0-9+/=]"
    + _PEM_FLOOR_SUB_RUN
    + r",?[ \t]*(?="
    + LINE_SEP
    + LINE_PREFIX
    + r"[A-Za-z0-9+/=]"
    + _PEM_FLOOR_MIN_RUN
    + r")"
)
#: A short line is a body line when a full one FOLLOWS it, and the run may end with one
#: short line. A lone short line — `12| done`, `12| 42` — is numbered PROSE and must
#: survive, which is why the end-of-run allowance is not a free-standing alternative.
_PEM_LINE_CONTENT = _PEM_FULL_LINE + r"|" + _PEM_SHORT_MID_LINE

#: The `-open` rule's OWN body grammar: the two fragments above with every digit run
#: required to be MAXIMAL (`\d+(?!\d)`).
#:
#: WHY IT EXISTS. This is the one rule in the table that runs the prefix fragment
#: over text nobody shaped — a tool result, a grep hit, a README quoting a banner —
#: and `LINE_PREFIX`'s digit runs are ambiguous BY CONSTRUCTION (see the fragment's
#: own comment: `12` is one unit or two, and every split is a live path). For the
#: pipe's classifiers that ambiguity is bounded by the linear deciders; inside a
#: PATTERN it is a backtracking walk of 2**(digits-1) paths per digit run, and the
#: walk is EXHAUSTED rather than pruned whenever a body line does not parse — so the
#: cost is not a constant factor away, it is unbounded in the input. Measured
#: through the real `_PipeRedactor` (QA round 2, Q3 on #1427): an anchored
#: `"private_key": ` spelling plus a header phrase plus ONE `%8d` row of four-digit
#: columns costs 23 s of CPU at six columns and runs past a 60 s cap at eight, and
#: the 140-row payload that `_release_point` hands this rule once a read exceeds the
#: deferral cap is past 60 s at `bdf3b6cd` (past 45 s at the base revision, so the
#: worst of it is pre-existing rather than this branch's). Nothing is masked in that
#: shape, so the whole cost is pure.
#:
#: WHY IT SPELLS THE SAME LANGUAGE, which is the obligation a second spelling of a
#: language takes on. A split inside a CONTIGUOUS digit run always has an equivalent
#: one-unit parse: the characters between the two chunks are the unit's own `\]`,
#: whitespace and separator, and all three are epsilon exactly when the next
#: character is still a digit — so extending the run by one digit and re-parsing
#: leaves the rest of the line untouched, and by induction every split collapses to
#: the maximal run. What DOES drop strings is a restriction on the unit END (the
#: fragment's comment cites `12 34 MIIEowIBAAKCA`, which needs a unit to end
#: immediately before `34`), and that is a different change. Both directions are
#: enumerated rather than argued:
#: `test_the_digit_maximal_prefix_spells_the_released_fragment_language` sweeps the
#: two fragment languages against each other in both directions, and
#: `test_the_open_rule_matches_its_released_spelling_on_every_fixture` compares the
#: two RULES' matches (start, end, group 1, group 2) over the corpus, the dense
#: payloads and a generated sweep — a divergence either way is a released mask or a
#: published body line, so neither direction may be sampled.
#:
#: SCOPE, and it is deliberately narrow: THIS rule only. `LINE_PREFIX` itself and the
#: three `PEM_*_RE` patterns keep the released spelling, because the pipe's deciders
#: (`_pem_prefix_end_flags`, and the three classifiers built on it) mirror THAT
#: fragment and are pinned against those patterns, while those three patterns are
#: the DEFINITION of their languages rather than a hot path — the deciders decide
#: them. The other two block rules (`pem-private-key`, `gcp-service-account-key`) do
#: not embed the fragment at all, and the fragment alone decides nothing here: it is
#: the ambiguity's combination with this rule's unbounded body run that made the
#: engine walk 2**(digits-1) partitions per digit run.
#: The two units above with every digit run required to be MAXIMAL.
#:
#: The box unit is maximalised only for symmetry with the fragment it mirrors: its run is
#: delimited by `│` on both sides, so it can never be split and the predicate changes
#: nothing it matches.
_PEM_PREFIX_UNIT_MAX = _PEM_PREFIX_UNIT.replace(r"\d+", r"\d+(?!\d)")
_PEM_PREFIX_BOX_UNIT_MAX = _PEM_PREFIX_BOX_UNIT.replace(r"\d+", r"\d+(?!\d)")

#: The `-open` rule's prefix: maximal units, THEN AT MOST ONE RELEASED UNIT — and that
#: trailing unit is what makes this spelling the released LANGUAGE rather than a subset
#: of it (agent review R3-1 on #1427).
#:
#: WHY A UNIT MUST BE ALLOWED TO STOP MID-RUN. `\d+(?!\d)` on EVERY unit is not the same
#: language, because the released grammar lets a unit's tail be epsilon — `\]?`, the
#: whitespace and the separator are all optional — exactly when the next character is
#: still a digit, and the BODY CONTENT may then consume the rest of that run. The witness
#: is a body line of `[` followed by nine `1`s under an anchored header: `origin/main`
#: parses it as the unit `[1` plus the content `11111111` and masks the line (span
#: `(0, 54)`); a fully maximal spelling must eat all nine digits as the unit's run, leaves
#: no eight-character content behind it, and PUBLISHES the line — measured `(0, 43)`, i.e.
#: a released mask lost, which is the one direction this table may never move.
#:
#: WHY EXACTLY ONE, AND WHY LAST. Any split of a CONTIGUOUS run into several units is
#: redundant — collapsing it into one unit does not move where the prefix ENDS — so the
#: only split that can matter is the one that decides where the content begins, and that
#: split is by definition in the LAST unit's run: the released parse's prefix end is
#: either a maximal-run end (those are `*` above) or a position strictly inside the run
#: that the content immediately follows (this trailing unit). Allowing the released unit
#: ONCE, at the END, is therefore the whole difference — and it is what keeps the walk
#: linear: per run the engine has one maximal unit to try, and the trailing unit adds a
#: bounded walk of the FINAL run only, instead of a partition of every run.
#:
#: The full enumeration of both directions is pinned by
#: `test_the_open_rule_restores_the_released_rules_bracket_family` (the witness class and
#: its neighbours, against the independently rebuilt released rule) and by
#: `test_the_open_rule_matches_its_released_spelling_on_every_fixture` (the corpus and a
#: generated sweep, whose alphabet carries `[`).
_PEM_DIGIT_MAX_PREFIX = (
    r"[ \t]*(?:(?:"
    + _PEM_PREFIX_UNIT_MAX
    + r"|"
    + _PEM_PREFIX_BOX_UNIT_MAX
    + r")*(?:"
    + _PEM_PREFIX_UNIT
    + r")?)?"
)
_PEM_DIGIT_MAX_LINE_CONTENT = (
    _PEM_FULL_LINE + r"|" + _PEM_SHORT_MID_LINE.replace(LINE_PREFIX, _PEM_DIGIT_MAX_PREFIX)
)
#: NIT-2 (agent review round 3): UNREFERENCED AT RUNTIME — this is the pipe's pre-decider
#: block spelling, and the deciders (`pem_body_line` / `pem_end_line` / `pem_header_line_end`)
#: replaced every caller, so nothing reaches it. Kept rather than deleted, and recorded
#: rather than left implicit: #1445 rewrites the `{1,7}` in its last line, so a deletion
#: here is a merge surface for no gain. Deleting it is a follow-up once both land.
_PEM_RUN = (
    r"(?:" + LINE_PREFIX + r"(?:" + _PEM_LINE_CONTENT + r")"
    r"|" + LINE_PREFIX + r"(?:" + _PEM_LINE_CONTENT + r")?)*"
    r"(?:" + LINE_PREFIX + r"[A-Za-z0-9+/=]" + _PEM_FLOOR_SUB_RUN + r",?)?"
)
PEM_BODY_LINE_RE = re.compile(r"^" + LINE_PREFIX + r"(?:" + _PEM_LINE_CONTENT + r")$", re.MULTILINE)
#: The ARMOUR TAIL: what may follow the closing run of dashes on a BEGIN/END armour
#: line. Trailing space or TAB (an editor's, a wiki's, a CRLF file's carriage return),
#: then that line's own end — the carriage return of a CRLF or bare-CR terminator, the
#: line feed, or the end of the text.
#:
#: ONE DEFINITION, READ BY BOTH THE PATTERN AND THE DECIDER — and that is not tidiness.
#: `#1445` landed this tail on the pattern (`$` alone cannot match in front of a `\r`, so a
#: CRLF, bare-CR or trailing-whitespace armour line was not a header at all); this branch
#: owns the DECIDER, and while a decider models a tail by hand the two can answer the same
#: question differently — which is exactly what happened when the pattern widened and the
#: decider kept `$`: the pipe then PUBLISHED the block's body (measured on the previous
#: head through the real filter: 3 of 3 body lines out, no marker, for an unterminated CRLF
#: block and for a trailing-whitespace one). A documentary obligation ("keep the tail in
#: step with the pattern's") is what failed there, so the decider DECODES its two halves
#: from this text below rather than restating them, and
#: `test_the_header_deciders_tail_is_the_patterns_tail` holds the composition together.
_PEM_ARMOUR_TAIL_RUN_TEXT = r" \t"
_PEM_ARMOUR_TAIL_TERMINATOR_TEXT = (r"\r", r"\n")
_PEM_ARMOUR_TAIL = (
    "[" + _PEM_ARMOUR_TAIL_RUN_TEXT + "]*(?=" + "|".join(_PEM_ARMOUR_TAIL_TERMINATOR_TEXT) + "|$)"
)
#: The same two halves as the CHARACTERS the linear decider scans for, decoded from the
#: text above — so a decider that could disagree with the pattern is not something a reader
#: has to notice, it is something they would have to construct.
_PEM_ARMOUR_TAIL_RUN = codecs.decode(_PEM_ARMOUR_TAIL_RUN_TEXT, "unicode_escape")
_PEM_ARMOUR_TAIL_TERMINATORS = "".join(
    codecs.decode(spelling, "unicode_escape") for spelling in _PEM_ARMOUR_TAIL_TERMINATOR_TEXT
)

PEM_HEADER_LINE_RE = re.compile(
    r"^" + LINE_PREFIX + r"-{1,4}[\x27\x22]?-{1,4}BEGIN [A-Z0-9 ]*PRIVATE KEY"
    # The NAMED tail below is the CRLF / CR / trailing-whitespace spelling
    # of the armour line, and it is not cosmetic either: ``$`` alone cannot match in
    # front of a ``\r``, so ``...KEY-----\r\n`` — an ordinary key file written on
    # Windows, or quoted by a wiki, or left with a trailing space by an editor — was not
    # a header here at all. The shape table's ``pem-private-key`` needs a COMPLETE
    # BEGIN … END, so for an unterminated view the pipe's mask is the only layer that can
    # hide the body, and for that spelling it never engaged: measured through the real
    # tool, ``head -n 6`` on a complete CRLF key published 5 of its 25 body lines, and an
    # unterminated CRLF block published 137 body lines on the transcript, 200 in the raw
    # spill and 129 over ``read spill://`` (identical at the base — pre-existing, and
    # this fix closes it for the ordinary spelling rather than licensing it).
    #
    # The terminator is TOLERATED BY LOOKAHEAD rather than consumed, which is the
    # spelling that covers all three of them: a bare CR line ending (a key file that
    # came off an old Mac, or through a filter that normalised to CR) satisfies ``\r``
    # with nothing after it, where ``\r?$`` could not — the optional CR is backtracked
    # away and ``$`` then has no ``\n`` to sit in front of. Leaving the terminator
    # outside the match is also what the mask wants: its caller hands the bytes after
    # the match to ``_PEM_LINE_BREAK``, which emits the separator verbatim.
    #
    # Widening the TAIL is the whole of the change, and it cannot open a block on text
    # that is not an armour line: the phrase (``BEGIN `` … ``PRIVATE KEY``) and both
    # dash runs are untouched, a line still has to be that WHOLE line (trailing prose
    # after the dashes does not match), and the prefix grammar is unchanged. That is
    # why the over-mask cost of this decision is measured at ZERO rather than asserted:
    # across the 423-case shape corpus and all 648 of the repository's source and docs
    # files, NOT ONE line is newly classified as a header (the corpus's own armour lines
    # matched under the old tail too, and no repository file carries one at all), so no
    # text changes its pipe output. The decision was still made in the mask-more
    # direction — a real key file with CRLF endings masks now, and it published its body
    # before.
    r"-{1,4}[\x27\x22]?-{1,4}" + _PEM_ARMOUR_TAIL,
    # MULTILINE, and that is not cosmetic: the pipe layer SEARCHES a multi-line read for
    # this header, so without the flag it matched only when the read was exactly one
    # header line — which the release point's hold makes impossible — and the entire
    # body-masking path was unreachable (R11-1: `head -n 6 key.pem` published 5 of 25
    # body lines through the real tool call while the unit suite stayed green).
    re.MULTILINE,
)
PEM_END_LINE_RE = re.compile(r"^" + LINE_PREFIX + r"-{1,4}[\x27\x22]?-{1,4}END ", re.MULTILINE)


# --- the LINEAR decision procedures for the three patterns above -------------
#
# WHY THESE EXIST — and it is the one part of the pipe filter's cost that no
# necessary-condition guard can reach. `LINE_PREFIX` is AMBIGUOUS BY
# CONSTRUCTION: a unit's `\d+` may end in the middle of a digit run (`12` is one
# unit or two, and every split is a live path), so a line with k digit runs
# walks 2**k partitions, and `re` has no memoisation to cut them down. Measured
# on this tree at the classifier call sites in `tools/builtin.py`: ONE
# 65-character `%8d` table row (`%8d`-padded columns — a numpy row, a padded
# column dump) costs 6.7 s in `PEM_BODY_LINE_RE.match` and 3.9 s in
# `PEM_HEADER_LINE_RE.search`; a 3.3 KB read that merely QUOTES a banner costs
# 1.86 s, of which 1814 ms is the body classifier; a 6.5 KB read runs past
# 120 s. `tools/builtin.py` gates what it can, and the gates are what make
# ordinary output free, but they cannot reach this: a read that carries the
# literals OPENS the state, and the body classifier is then asked about lines it
# genuinely MATCHES — `10000000 10000001` is a numbered body line — so no
# cheaper test rejects the pathological line.
#
# WHAT THEY ARE. The same three languages, decided by an explicit mode-set
# simulation of the prefix grammar — the modes are positions in the grammar, one
# character moves the whole set on, and nothing is ever revisited — followed by
# the rigid literal tail each pattern requires, whose candidate offsets are
# ENUMERATED (the tail is at most nine characters, so there are at most a
# handful) instead of searched. Cost is O(len) per call with a small constant,
# for every input shape.
#
# THE EQUIVALENCE OBLIGATION, stated plainly because it is the whole risk of a
# second spelling of a language that was already written once. A divergence has
# two directions and only one of them survives review: a decider that ACCEPTS
# where the pattern does not masks text the agent needed to read (a defect, per
# the module docstring), while a decider that REJECTS where the pattern accepts
# DROPS A BODY LINE — a published key, silently, because the line loop also
# closes the state on it. So the deciders are pinned against the patterns
# THEMSELVES rather than against hand-written expectations:
# `tests/unit/secrets/test_credential_shapes.py` sweeps every character-KIND
# sequence up to a bounded length (these languages are functions of the
# character kind, which is what lets a bounded sweep stand for longer strings,
# and one arm there pins that digit predicate against `\d` over the whole code
# space) and then fuzzes the shapes a caller actually sees. `PEM_BODY_LINE_RE`,
# `PEM_HEADER_LINE_RE` and `PEM_END_LINE_RE` REMAIN THE DEFINITION of the
# language; the functions below are how the hot path decides it.

_PFX_BETWEEN = 1 << 0  # between units: a unit may start, whitespace may run, the prefix may END
_PFX_OPEN = 1 << 1  # after the `[` of a unit: a digit must follow
_PFX_DIGITS = 1 << 2  # inside a unit's digit run
_PFX_CLOSED = 1 << 3  # after digits + the closing `]`
_PFX_DIGITS_WS = 1 << 4  # after digits (+ `]`) + whitespace
_PFX_SEP = 1 << 5  # after a separator (and any whitespace that followed it)
_PFX_SEP_DOT = 1 << 6  # after a `.` separator: `]` may extend it (the `.\]` spelling)
_PFX_SEP_DASH = 1 << 7  # after a `-` separator: `>` may extend it (the `->` spelling)
_PFX_BOX_OPEN = 1 << 8  # after the opening `│` of `│ 12 │`
_PFX_BOX_WS = 1 << 9  # after `│` + whitespace
_PFX_BOX_DIGITS = 1 << 10  # inside the box form's digit run
_PFX_BOX_DIGITS_WS = 1 << 11  # after the box form's digits + whitespace
_PFX_BOX_CLOSED = 1 << 12  # after the box form's closing `│`

#: Modes in which a UNIT HAS JUST COMPLETED. From any of them the grammar allows
#: the prefix to end, and it also allows a new unit to start on the very next
#: character (`12` is two units as readily as one) — the epsilon edge that
#: `_pem_prefix_end_flags` applies after every step, which is why the machine
#: needs no separate "between units" transition per mode.
_PFX_COMPLETE = (
    _PFX_DIGITS
    | _PFX_CLOSED
    | _PFX_DIGITS_WS
    | _PFX_SEP
    | _PFX_SEP_DOT
    | _PFX_SEP_DASH
    | _PFX_BOX_CLOSED
)

#: THE MACHINE, as data: for each character kind, the `(mode, mode-after-it)`
#: pairs. Written from the fragment rather than derived from it, and that is the
#: point — a derivation would be the same expression rewritten, which is what
#: the algebraic rewrites in this file's history were, and three of them were
#: language-changing. `tools/builtin.py` does not use this machine; the patterns
#: above stay the definition, and the test file pins the two together.
_PFX_STEP_WS = (
    (_PFX_BETWEEN, _PFX_BETWEEN),
    (_PFX_DIGITS, _PFX_DIGITS_WS),
    (_PFX_CLOSED, _PFX_DIGITS_WS),
    (_PFX_DIGITS_WS, _PFX_DIGITS_WS),
    (_PFX_SEP, _PFX_SEP),
    (_PFX_SEP_DOT, _PFX_SEP),
    (_PFX_SEP_DASH, _PFX_SEP),
    (_PFX_BOX_OPEN, _PFX_BOX_WS),
    (_PFX_BOX_WS, _PFX_BOX_WS),
    (_PFX_BOX_DIGITS, _PFX_BOX_DIGITS_WS),
    (_PFX_BOX_DIGITS_WS, _PFX_BOX_DIGITS_WS),
    (_PFX_BOX_CLOSED, _PFX_BOX_CLOSED),
)
_PFX_STEP_DIGIT = (
    (_PFX_BETWEEN, _PFX_DIGITS),
    (_PFX_OPEN, _PFX_DIGITS),
    (_PFX_DIGITS, _PFX_DIGITS),
    (_PFX_BOX_OPEN, _PFX_BOX_DIGITS),
    (_PFX_BOX_WS, _PFX_BOX_DIGITS),
    (_PFX_BOX_DIGITS, _PFX_BOX_DIGITS),
)
_PFX_STEP_OPEN = ((_PFX_BETWEEN, _PFX_OPEN),)
#: `]` is both the unit's closing bracket and one of the separators, so it lands
#: in both (`1]2` is a bracketed unit then a new one, `1]` a unit whose separator
#: is `]`), and it is the second half of the `.\]` spelling.
_PFX_STEP_CLOSE = (
    (_PFX_DIGITS, _PFX_CLOSED | _PFX_SEP),
    (_PFX_CLOSED, _PFX_SEP),
    (_PFX_DIGITS_WS, _PFX_SEP),
    (_PFX_SEP_DOT, _PFX_SEP),
)
#: `.` and `-` carry their longer spelling as well as themselves: `1.]` and `1->2`
#: are real, and the spelling that dropped them measured 146/1140 lost strings.
_PFX_STEP_DOT = (
    (_PFX_DIGITS, _PFX_SEP | _PFX_SEP_DOT),
    (_PFX_CLOSED, _PFX_SEP | _PFX_SEP_DOT),
    (_PFX_DIGITS_WS, _PFX_SEP | _PFX_SEP_DOT),
)
_PFX_STEP_DASH = (
    (_PFX_DIGITS, _PFX_SEP | _PFX_SEP_DASH),
    (_PFX_CLOSED, _PFX_SEP | _PFX_SEP_DASH),
    (_PFX_DIGITS_WS, _PFX_SEP | _PFX_SEP_DASH),
)
#: `)`, `|` and `:` have no longer spelling; `>` has one, only after `-`.
_PFX_STEP_SEP = (
    (_PFX_DIGITS, _PFX_SEP),
    (_PFX_CLOSED, _PFX_SEP),
    (_PFX_DIGITS_WS, _PFX_SEP),
)
_PFX_STEP_GT = _PFX_STEP_SEP + ((_PFX_SEP_DASH, _PFX_SEP),)
#: The box form has no separator and its digits are optional only in the sense
#: that `│` may be followed by whitespace: `│ 12 │`, `│12│` and `│ 12│` all read.
_PFX_STEP_BOX = (
    (_PFX_BETWEEN, _PFX_BOX_OPEN),
    (_PFX_BOX_DIGITS, _PFX_BOX_CLOSED),
    (_PFX_BOX_DIGITS_WS, _PFX_BOX_CLOSED),
)
_PFX_WS = " \t"
_PFX_SINGLE_SEP = ")|:"

#: The two character classes the deciders check by name, spelled once here. They
#: are the patterns' own classes (`[A-Za-z0-9+/=]` for a body token, `[A-Z0-9 ]`
#: between a header's literals); a change to either pattern that this does not
#: follow shows up as a divergence in the differential arms rather than as a
#: quietly different answer on the hot path.
_PEM_TOKEN_CLASS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
_PEM_HEADER_CLASS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
_PEM_BEGIN = "BEGIN "
_PEM_KEY = "PRIVATE KEY"
_PEM_END = "END "


def _pem_prefix_end_flags(text: str) -> bytearray:
    """`flags[i]` is 1 exactly when `text[:i]` is in the `LINE_PREFIX` language.

    The whole decision in one left-to-right pass: `modes` is the set of grammar
    positions the prefix could be in after `i` characters, and the prefix is in
    the language exactly when `_PFX_BETWEEN` is in that set — nothing is pending,
    so what was consumed is `[ \\t]*` followed by a complete `(unit)+`.

    AN EMPTY MODE SET IS FINAL, which is what makes this cheap on ordinary text:
    nothing in the fragment consumes a newline, a letter or a `#`, so a prose
    line kills the set within a few characters and the loop stops — the flags
    beyond that point are already zero. That is also why the flags array is
    written by index instead of built positionally.
    """
    flags = bytearray(len(text) + 1)
    modes = _PFX_BETWEEN
    flags[0] = 1
    for index, char in enumerate(text):
        if char in _PFX_WS:
            steps = _PFX_STEP_WS
        elif char.isdecimal():
            # `\d`, not `[0-9]`: the fragment's class is Unicode-decimal, and a
            # hand-written ASCII class here would reject a body line the pattern
            # accepts. `isdecimal()` is the same predicate `\d` uses (the test
            # file checks the two against each other over the whole code space).
            steps = _PFX_STEP_DIGIT
        elif char == "]":
            steps = _PFX_STEP_CLOSE
        elif char == ".":
            steps = _PFX_STEP_DOT
        elif char == "-":
            steps = _PFX_STEP_DASH
        elif char == "\u2502":
            steps = _PFX_STEP_BOX
        elif char == ">":
            steps = _PFX_STEP_GT
        elif char == "[":
            steps = _PFX_STEP_OPEN
        elif char in _PFX_SINGLE_SEP:
            steps = _PFX_STEP_SEP
        else:
            break
        reached = 0
        for mode, after in steps:
            if modes & mode:
                reached |= after
        if reached & _PFX_COMPLETE:
            reached |= _PFX_BETWEEN
        modes = reached
        if not modes:
            break
        if modes & _PFX_BETWEEN:
            flags[index + 1] = 1
    return flags


def _pem_rigid_end_lengths(text: str, end: int) -> set[int]:
    """Lengths 2..9 with which `-{1,4}['\\"]?-{1,4}` can END at `end`.

    An enumeration rather than a scan, because the structure is a literal: four
    dashes at most, an optional quote, four dashes at most, so every spelling is
    nine characters or fewer and the candidate offsets of a header or END line
    are a handful. `end` is exclusive and the structure must begin inside
    `text`, so a caller passing a region that starts mid-string cannot be told
    the region matched something in front of it.
    """
    lengths: set[int] = set()
    dashes = 0
    index = end - 1
    while index >= 0 and dashes < 4 and text[index] == "-":
        dashes += 1
        index -= 1
    for head in range(1, dashes + 1):
        start = end - head
        if start >= 1 and text[start - 1] in "\x27\x22":
            quoted = 0
            index = start - 2
            while index >= 0 and quoted < 4 and text[index] == "-":
                quoted += 1
                index -= 1
            lengths.update(head + 1 + tail for tail in range(1, quoted + 1) if head + 1 + tail <= 9)
        closing = 0
        index = start - 1
        while index >= 0 and closing < 4 and text[index] == "-":
            closing += 1
            index -= 1
        lengths.update(head + tail for tail in range(1, closing + 1) if head + tail <= 9)
    return lengths


def _pem_body_arm_span(piece: str, floor: int, ceiling: int | None) -> tuple[int, int] | None:
    """Offsets a body line's base64 token may start at, as a low/high span.

    The token is the piece's trailing run of `[A-Za-z0-9+/=]`, optionally
    followed by one `,` and then whitespace to the piece end. Its width is a
    RANGE rather than one number in both arms — the full arm is floored at
    `PEM_BODY_FLOOR`, the short arm is a ceiling — and the PREFIX may enter the run as
    well as start before
    it, which is why this returns a span: `[112345678` is a prefix of `[1` with a
    token of `12345678`. No span means no offset can work, and the common case —
    `%8d` columns end in a short digit run, prose ends in a word — stops here
    without touching the machine.

    `floor` and `ceiling` are the width bounds of the arm being asked about;
    `ceiling=None` is the full arm, whose token may take the whole run.
    """
    trimmed = piece.rstrip(" \t")
    if trimmed.endswith(","):
        trimmed = trimmed[:-1]
    end = len(trimmed)
    run = end - len(trimmed.rstrip(_PEM_TOKEN_CLASS))
    if run < floor:
        return None
    low = max(0, end - (run if ceiling is None else min(run, ceiling)))
    high = end - floor
    if low > high:
        return None
    return low, high


def _pem_prefix_leads_a_token(piece: str) -> bool:
    """Is some prefix end in `piece` followed by eight body characters?

    The short arm's lookahead, read the other way round: the separator is
    consumed, a `LINE_PREFIX` follows it, and a full token must sit immediately
    behind that prefix. Read this way the lookahead is an ordinary linear
    question — every prefix end of the piece is already known from the flags, and
    the eight characters behind each one are a slice.
    """
    flags = _pem_prefix_end_flags(piece)
    for start in range(len(piece) - 7):
        if flags[start] and all(char in _PEM_TOKEN_CLASS for char in piece[start : start + 8]):
            return True
    return False


def pem_body_line(line: str) -> bool:
    """`PEM_BODY_LINE_RE.match(line)`, in linear time, for any string.

    `match` is ANCHORED AT POSITION 0, so the question is about the string's FIRST
    line: neither the prefix nor a token can contain a newline, so no match can
    start anywhere else, and the only thing the pattern reads past the first line
    is the short arm's lookahead. That is why this asks the first piece, and the
    second one only when the short arm is live — a run over every piece would
    answer `search`'s question instead, which is a different question and is how
    this decider first over-accepted a table row that follows a banner.

    `$` under `MULTILINE` means "the end, or just before a newline", so each arm
    ends at its piece's end: the full arm is a `PEM_BODY_FLOOR`-character token, and the
    short arm is a sub-floor token (one to `PEM_BODY_FLOOR - 1` characters) followed by
    a separator and then a full token behind a prefix. Both widths are read from
    `PEM_BODY_FLOOR` and not restated, because this decider's floor and the pipe's own
    hold are the same number on purpose — a decider a byte below the hold's floor
    under-holds, and under-holding publishes (see the constant). The caller is the
    pipe's line loop (`tools/builtin.py`),
    which passes one line with its terminator stripped — where the short arm can
    never fire — and this is exact for that input and for a whole multi-line read
    alike, because the arms are the pattern's own rather than an in-domain
    approximation of them.
    """
    pieces = line.split("\n", 1)
    piece = pieces[0]
    full = _pem_body_arm_span(piece, PEM_BODY_FLOOR, None)
    short = _pem_body_arm_span(piece, 1, PEM_BODY_FLOOR - 1) if len(pieces) > 1 else None
    if full is None and short is None:
        return False
    flags = _pem_prefix_end_flags(piece)
    if full is not None and any(flags[full[0] : full[1] + 1]):
        return True
    return bool(
        short is not None
        and any(flags[short[0] : short[1] + 1])
        and _pem_prefix_leads_a_token(pieces[1])
    )


def pem_end_line(line: str) -> bool:
    """`PEM_END_LINE_RE.match(line)`, in linear time.

    The pattern is not end-anchored: the line only has to START with the prefix
    grammar and then `-{1,4}['\\"]?-{1,4}END `, so the decision is "is any
    enumerated structure start also a prefix end". The enumeration is over the
    occurrences of the literal `END `, which is a necessary condition of the
    pattern itself, and this is exact for any string rather than only for a
    single line: a separator or a newline outside the fragment's character set
    empties the mode set, so a candidate after it can never be a prefix end.
    """
    if _PEM_END not in line:
        return False
    flags = _pem_prefix_end_flags(line)
    offset = 0
    while True:
        at = line.find(_PEM_END, offset)
        if at < 0:
            return False
        offset = at + 1
        for length in _pem_rigid_end_lengths(line, at):
            start = at - length
            if start >= 0 and flags[start]:
                return True


def pem_header_line_end(text: str) -> int | None:
    """Where `PEM_HEADER_LINE_RE.search(text)` ends, or None, in linear time.

    Returns the offset the caller needs (`match.end()`) rather than a match:
    the pipe uses it to split the read at the header's line end and re-enter the
    body loop on the remainder, and that offset is what releases the output
    ahead of the header.

    The search is modelled as the pattern's own `MULTILINE` anchors: `^` matches
    at the start of the text and after every `\\n`, `$` at the end and before
    every `\\n` — so the text is cut at its `\\n`s and each piece is asked the
    end-anchored question. A piece keeps any `\\r` of a CRLF terminator, and THAT is
    where the tail matters rather than where it can be ignored: the pattern's tail is
    `_PEM_ARMOUR_TAIL` (`[ \\t]*(?=\\r|\\n|$)`, read here as its two halves), so a
    CRLF, bare-CR or trailing-whitespace header line matches BOTH the pattern and this
    decider, and the offset returned is the position of that `\\r` — the same `end()`
    the pattern's own lookahead gives. An earlier revision modelled the tail as `$`
    alone and returned the piece's length, so it answered `None` for those spellings
    while the widened pattern matched them — which on the pipe means the block's whole
    body published.
    `test_the_header_deciders_tail_is_the_patterns_tail` and the armour-spelling
    differential beside it are what hold the two together now.

    Both literals the tail needs are required before any of the work below, and
    they are necessary conditions of the pattern (the fragment cannot consume a
    letter, so the tail's own `BEGIN ` and `PRIVATE KEY` cannot be assembled out
    of prefix characters).
    """
    offset = 0
    for piece in text.split("\n"):
        end = _pem_header_piece_end(piece)
        if end is not None:
            return offset + end
        offset += len(piece) + 1
    return None


def _pem_armour_tail_stops(piece: str) -> list[tuple[int, set[int]]]:
    """Every position the armour tail may end at, each with the rigid ends that reach it.

    `_PEM_ARMOUR_TAIL` is `[ \\t]*(?=\\r|\\n|$)`: after the closing dashes there may be
    trailing whitespace, and then that line's own end — a `\\r` (the CR of a CRLF file,
    or a bare CR used as the terminator) or the end of the piece (the `\\n` was the
    split). So a stop's rigid end is any position from which the tail's own run class,
    `_PEM_ARMOUR_TAIL_RUN`, leads to that stop, and the terminators are read from
    `_PEM_ARMOUR_TAIL_TERMINATORS` — both halves are the constants the PATTERN is built
    from, so the pattern and this decider cannot drift apart (which is what #1445's
    widening of the pattern did to the previous, `$`-only, model).

    Ordered, and in the pattern's own order: the terminator stops by position, then the
    piece's end. Bounded by the piece and allocation-free per candidate: a stop's run is
    walked back over the run class only, so this is O(len(piece)).
    """
    stops = [index for index, char in enumerate(piece) if char in _PEM_ARMOUR_TAIL_TERMINATORS]
    stops.append(len(piece))
    out: list[tuple[int, set[int]]] = []
    for stop in stops:
        start = stop
        while start > 0 and piece[start - 1] in _PEM_ARMOUR_TAIL_RUN:
            start -= 1
        out.append((stop, set(range(start, stop + 1))))
    return out


def _pem_header_piece_end(piece: str) -> int | None:
    """One `^…$` line of `pem_header_line_end`: `LINE_PREFIX` + the whole tail.

    Returns the offset the pattern's match would END at inside this piece, or None. The
    tail is
    `-{1,4}['\\"]?-{1,4}BEGIN [A-Z0-9 ]*PRIVATE KEY-{1,4}['\\"]?-{1,4}` + the
    armour tail, and every piece of it is local: a rigid structure, the `BEGIN `
    literal, a run of `[A-Z0-9 ]`, the `PRIVATE KEY` literal, a rigid structure whose
    end is pinned by the tail. So the candidates are enumerated from the literals and
    each one is a constant-time question against the prefix machine's flags — no
    search, and no partition to walk.

    The answer is the EARLIEST stop an accepted structure can reach — the pattern's own
    priority on the stops — and the scan below keeps that by taking the minimum over the
    accepted candidates rather than returning from a loop. The tail's `[ \\t]*` is greedy,
    so after the rigid structure it consumes the trailing whitespace and the lookahead
    must hold THERE: the earliest reachable terminator, and the piece's end only when no
    terminator precedes it. That is also why the returned offset is the stop and not the
    piece's length: the pattern's lookahead does not consume its `\\r`.

    The scan is hoisted out of the stop loop and the flags conjunct out of the per-key
    test (`PR1427 D1`), because as written the two mechanisms MULTIPLIED: measured on this
    box, a 40 KB line of `BEGIN ` literals cost 3.34 s of CPU and a 46 KB line of CR
    terminators 2.71 s, against 2.1 ms and 6.3 ms after the correction. No answer moves:
    the conjunct is independent of the key and a necessary condition of every acceptance
    through its `at`, so asking it once per BEGIN only skips candidates that could not
    have been accepted anyway.
    """
    if _PEM_BEGIN not in piece or _PEM_KEY not in piece:
        return None
    length = len(piece)
    # (1) The endings map, built from the STOPS side: ONE O(len(piece)) walk, instead of a
    # whole BEGIN/KEY scan per stop. A candidate's tail stop is the greedy run's own end,
    # and where two stops could offer the same `key_end` the SMALLEST stop wins — that is
    # what the ascending stop loop returned.
    stop_of: dict[int, int] = {}
    for stop, rigid_ends in _pem_armour_tail_stops(piece):
        for end in rigid_ends:
            for rigid in _pem_rigid_end_lengths(piece, end):
                key_end = end - rigid
                if key_end >= 0:
                    previous = stop_of.get(key_end)
                    if previous is None or stop < previous:
                        stop_of[key_end] = stop
    if not stop_of:
        return None
    flags = _pem_prefix_end_flags(piece)
    best: int | None = None
    at = piece.find(_PEM_BEGIN)
    while at >= 0:
        # (3) The flags conjunct is independent of the key and necessary for every
        # acceptance through this `at`, so asking it here — before the run walk and the KEY
        # window — cannot change an answer, and it keeps both off every BEGIN occurrence
        # that cannot accept at all.
        if any(
            at - rigid >= 0 and flags[at - rigid] for rigid in _pem_rigid_end_lengths(piece, at)
        ):
            body = at + len(_PEM_BEGIN)
            # The `[A-Z0-9 ]*` between the literals is a run, so its end bounds where
            # `PRIVATE KEY` may begin — and a `PRIVATE KEY` that starts inside it and
            # ends past it is still a match, which is why the search window is the
            # run's end plus the literal's own length.
            bound = body
            while bound < length and piece[bound] in _PEM_HEADER_CLASS:
                bound += 1
            key = piece.find(_PEM_KEY, body, bound + len(_PEM_KEY))
            while 0 <= key <= bound:
                stop = stop_of.get(key + len(_PEM_KEY))
                if stop is not None and (best is None or stop < best):
                    best = stop
                key = piece.find(_PEM_KEY, key + 1, bound + len(_PEM_KEY))
        at = piece.find(_PEM_BEGIN, at + 1)
    return best


def _anchored_key_value_guard(match: Match[str]) -> bool:
    """Only a value that CARRIES a PEM header phrase is a key, not every `private_key`."""
    return _PEM_HEADER_PHRASE.search(match.group(2).upper()) is not None


#: The two rule labels whose matches carry CONTEXT the hooks have to read, spelled
#: once here so the table and the hooks cannot drift apart.
#:
#: ``credential-assignment`` is shared by TWO rules — the unquoted and the quoted
#: spelling — deliberately (one operator-facing shape, two value bounds), and both
#: lay their groups out identically. That shared layout is what lets
#: :func:`_is_typed_credential_assignment` and :func:`_carries_assignment_operator`
#: read a group by NAME under this label alone, instead of keying on the group's
#: POSITION under a label another rule could one day reuse with a different layout
#: (agent review R3-5).
#:
#: ``cli-credential-flag`` is the one rule whose match puts no operator between the
#: flag and its argument, and whose own guard has already judged that argument
#: (:func:`_flag_value_guard` releases a store NAME and usage-string syntax): a hit
#: therefore means a credential TYPED into a command, so it must keep its mask in
#: the argument pass where the value's spelling is name-shaped (agent review R3-1).
#: The one exception is read from the FLAG itself (:func:`_flag_is_typed`):
#: ``--secret`` binds a store ENTRY NAME, so a name-shaped argument after it stays a
#: reference — the reviewer's own fix direction for R3-1.
_ASSIGNMENT_LABEL = "credential-assignment"
_CREDENTIAL_FLAG_LABEL = "cli-credential-flag"


CREDENTIAL_SHAPES: tuple[Shape, ...] = (
    # --- key material, before anything that could take it apart ---------------
    Shape(
        "pem-private-key",
        re.compile(
            r"-{1,4}[\x27\x22]?-{1,4}BEGIN (?:[A-Z0-9 ]*?)PRIVATE KEY-{1,4}[\x27\x22]?-{1,4}"
            r"[\s\S]*?-----END (?:[A-Z0-9 ]*?)PRIVATE KEY-----"
        ),
        REDACTION_MARKER,
    ),
    # ``"private_key"`` set to a JSON string that opens a PEM PRIVATE KEY header
    # service-account form. The escaped ``\n`` sequences sit inside the JSON
    # string, so the PEM rule above spans them too and this rule only has to
    # catch the header when the body was truncated before an END line arrived.
    Shape(
        "gcp-service-account-value",
        # The ANCHORED spelling — a JSON key followed by a PEM header — is masked to the
        # VALUE's closing quote, which is a real, bounded delimiter, instead of to a
        # line boundary. The line-bounded iteration is what round 6 broke: a body line
        # whose padding is followed by more base64 (`…, note`) or by an ANSI reset
        # failed the first iteration, the alternation collapsed to the header, and the
        # ENTIRE body was published with nothing flagged complete (M6-1) — silently,
        # because a withheld claim means no notice either. The two obvious remedies are
        # wrong and measurably so: `[^\r\n]*` reopens B4-1's eaten anchor, and a
        # `{16,}` run floor leaks a short truncated final line. Masking to the closing
        # quote cannot run away (the quote bounds it) and cannot eat a neighbouring
        # line's anchor (it never crosses the value).
        #
        # The guard is what keeps it narrow: the value must actually carry a BEGIN
        # marker, so an ordinary `"private_key": "projects/x/keys/k1"` stays readable.
        # An unterminated string masks to the end of the input and its claim is
        # withheld by ``_is_truncated_pem`` (no END marker to find).
        # The CLOSING QUOTE is required here, and that is load-bearing: without it the
        # value group ran to the end of the input and swallowed whatever followed —
        # `…<BODY>\nNORMAL, more text\n` lost that line (M6-2, returned as an over-mask).
        # The unquoted/truncated spelling is the next rule's job, and it stops at the
        # first non-credential line.
        re.compile(r'(?i)("?private[_-]?key"?\s*:\s*")([^"]*)"'),
        None,
        2,
        guard=_anchored_key_value_guard,
    ),
    Shape(
        "gcp-service-account-value-open",
        # The anchored spelling with NO closing quote — a truncated JSON string, how a
        # tool prints a value it cut off. Masking "the remainder" was wrong and the
        # manager's round-7 direction said so: the remainder is not all credential, and
        # `…<BODY>\nNORMAL, more text\n` lost that whole line (M6-2 returned as an
        # over-mask). This rule masks the maximal run of CREDENTIAL-SHAPED lines and
        # stops before the first line that is not one. As the pattern writes it — not as
        # "stripped", which it does not do — a line is credential-shaped when it is an
        # optional `N| ` line-number prefix, then optional spaces/tabs, then either
        # nothing, a PEM header/footer, or solely `[A-Za-z0-9+/=]` with at most one
        # trailing comma, then optional trailing spaces/tabs. The prefix and the padding
        # are load-bearing: without them a body line that is indented, tab-prefixed, or
        # rendered by this product's own `read` tool as `2| MIIE…` ended the run and every
        # line after it was published silently (R8-1 / QA's N7-1). `NORMAL, more text`,
        # `", "other": "value"}` and prose are not credential-shaped and survive
        # byte-identical.
        #
        # KNOWN EDGE, recorded rather than patched: a line whose content is a single
        # bare word, or shorter than eight characters, is NOT masked — measured on
        # `done`, `INFO` (both stay readable) and `NORMAL,` (readable; the comma is
        # stripped by the class and the six remaining characters are under the floor).
        # A length floor is what keeps numbered PROSE alive (`12| done`, `12| 42`), and
        # the price is measured in both directions: a run that has not started cannot be
        # begun by a short line (prose survives), and TWO consecutive short lines publish
        # the second one. Both are stated here because the earlier wording claimed only
        # the over-mask direction, which is not what the measurements show.
        #
        # The prefix spelling above is general on purpose (see the block comment); the
        # trailing `[ \t]*` before it is part of that spelling.
        #
        # RECORDED, with the SCOPE QA measured — wider than "the final line": a
        # sub-floor line publishes on the plain bash pipe path whether it is LAST or in
        # the MIDDLE, up to seven base64 characters per event (<=5 bytes of a ~1.7 KB
        # key: real key bytes, not usable material), a `head -c` cut publishes a
        # 5-character residue, and the total is unbounded across lines (60 characters
        # over ten lines measured). A SHORT FINAL line
        # (`…<BODY>\nMIIEo`, and the second of two consecutive short lines) still
        # publishes. It cannot be distinguished from numbered PROSE — `…<BODY>\n12| done`
        # is the same shape, and the prose case is a requirement (a log line must survive),
        # so the two demands are mutually exclusive for a word-shaped final line. What IS
        # implemented is the shape QA measured: a short line in the MIDDLE, with a full
        # line after it, masks. Reported as `deferred — short final line, indistinguishable
        # from numbered prose, recorded on the unterminated-block follow-up`.
        # `INFO` and `NORMAL,` all stay READABLE — they are under the floor and start no
        # run. (An earlier comment said the opposite; the measurement is the source.)
        #
        # Not "stop at the first newline": that would publish the rest of a key whose
        # body is bare newline-separated base64, which is every real PEM.
        re.compile(
            r'(?i)("?private[_-]?key"?\s*:\s*")'
            r"(-{1,4}[\x27\x22]?-{1,4}BEGIN [A-Z0-9 ]*PRIVATE KEY-{1,4}[\x27\x22]?-{1,4}"
            r"(?:"
            r"(?:\\r\\n|\\n|\r\n|\n|\r)"
            # A body line, from the SHARED grammar (`LINE_PREFIX` / `_PEM_LINE_CONTENT`)
            # so the shape table and the pipe's classifier can never drift apart. The
            # prefix is optional and repeated because every way a tool numbers a line has
            # to be covered — `read` of a `cat -n` file writes `number<TAB>`, `grep -n`
            # writes `number:`, bat writes `│ 12 │`, and a file already numbered doubles
            # it. A one-spelling allowance published the whole body for the rest
            # (Q9-F1, then Q10-F1 in the pipe layer).
            # At least ONE full (or short-followed-by-full) line, then an optional
            # short line to close the block. Requiring the first line is what keeps a
            # lone short line — `12| done`, `12| 42` — readable: numbered PROSE has no
            # full body line before it, so the run never starts.
            # The BODY RUN, as one expression: one or more body lines, each behind its
            # separator, then an optional SHORT closing line — also behind a separator,
            # which is what the previous spelling omitted, leaving that allowance unable
            # to fire and a short FINAL line published (R11-3).
            # The outer group already supplies the separator for each repeated line; the
            # optional SHORT closing line carries its own, which is what the previous
            # spelling omitted, leaving that allowance unable to fire (R11-3).
            # The FIRST line must be a full one: that is what keeps numbered PROSE
            # (`12| done`, `12| 42`) readable — prose has no full body line before it, so
            # the run never starts — while a run that HAS started may end with a short
            # line (R11-3: the allowance had no separator and could never fire).
            # Each element may be a full line or a short one WITH A FULL LINE AFTER IT —
            # the SHORT-MID shape QA measured (`3| Qw9z` then `4| MIIE…`) — which also
            # keeps numbered prose safe: a prose line has no full body line after it, so
            # it can neither start nor continue the run.
            # THE DIGIT-MAXIMAL FRAGMENTS, not `LINE_PREFIX` / `_PEM_LINE_CONTENT`:
            # this rule is the table's one unbounded walk over unshaped text, and the
            # released fragment makes it exponential in the digits of a dense row (Q3
            # on #1427). Both are substituted — the body unit AND the short arm's
            # lookahead — because they carry the same ambiguity. Why that is the same
            # language, why a restriction on the unit END is not, and what pins the
            # equivalence: `_PEM_DIGIT_MAX_PREFIX` above.
            r"(?:" + _PEM_DIGIT_MAX_PREFIX + r"(?:" + _PEM_DIGIT_MAX_LINE_CONTENT + r")[ \t]*)+"
            r"(?=" + LINE_SEP + r"|[\x27\x22]|$)"
            r")*)"
        ),
        None,
        2,
        guard=_anchored_key_value_guard,
    ),
    Shape(
        "gcp-service-account-key",
        # The masked group is the WHOLE BLOCK, not the BEGIN marker: masking the
        # marker alone published the entire key body while the hit still filed as
        # complete, so a "credential was masked, rotate it" row was queued over a
        # live private key (the reviewer recovered it with `openssl pkey`). The body
        # is base64 lines, each preceded by an escaped or a real newline, optionally
        # closed by the END marker — bounded, because a `\s`-run without a bound
        # would walk to the end of the document.
        re.compile(
            r"(?i)(\"?private[_-]?key\"?\s*:\s*\"?)"
            r"(-{1,4}[\x27\x22]?-{1,4}BEGIN [A-Z0-9 ]*PRIVATE KEY"
            r"-{1,4}[\x27\x22]?-{1,4}"
            r"(?:"
            # A body LINE, and it must reach its own line end: the run is required
            # to be followed by a separator (escaped or real, CRLF included), a
            # closing quote or the end of the text. Without that the loop consumed
            # the leading run of the NEXT line and stopped mid-line, eating the
            # anchor a following rule needed — `password = hunter2hunter2` after a
            # block kept 6 of 7 surfaces readable, `ghp_…` on the next line lost its
            # prefix, and unrelated text came back truncated (`deployment` →
            # `-finished`). The match is bounded by the BLOCK's own extent rather
            # than by a fixed line count — a real key body is ~100 lines, and a
            # cap would release key material beyond it, which is the one thing this
            # rule exists to prevent. The pass is linear in the input: 7.9 s for a
            # 4.44 MB unterminated body, with the whole block masked.
            r"(?:\\r\\n|\\n|\r\n|\n|\r)"
            # The terminator may sit after NON-BASE64 padding (`,`, a trailing
            # space) — `MIIE…,\n` is a body line with a comma on it, and requiring
            # the base64 run to touch the terminator made the whole block unmasked
            # where the previous head masked it (R5-1). What must NOT happen is the
            # run continuing into the next line's base64, and `[^A-Za-z0-9+/=]*`
            # stops exactly there — which is what keeps B4-1 closed.
            r"(?:[A-Za-z0-9+/=]{2,}(?=[^A-Za-z0-9+/=]*(?:\\r\\n|\\n|\r\n|\n|\r|[\x27\x22]|$))"
            r"|-{1,4}[\x27\x22]?-{1,4}END [A-Z0-9 ]*PRIVATE KEY-{1,4}[\x27\x22]?-{1,4})"
            r")*)"
        ),
        r"\1" + REDACTION_MARKER,
        2,
    ),
    # --- connection strings / DSNs ------------------------------------------
    # ``scheme://user:pass@host``. The scheme IS the context, and the shape is
    # credential-carrying by construction: the pattern requires a ``:secret@``
    # before it fires at all. Only the PASSWORD is masked, so the user and host
    # stay readable — that is what lets an operator act on the line (which host,
    # which user) without the credential in hand.
    Shape(
        "dsn-password",
        _DSN_PATTERN,
        None,  # guarded path preserves the user/host and masks only group 2
        2,
        guard=lambda match: not (
            _is_structural_placeholder_reference(match.group(2))
            or _is_complete_brace_reference(match.group(2))
        ),
    ),
    Shape(
        "dsn-password-plain",
        _DSN_PATTERN_PLAIN,
        None,  # guarded path preserves the user/host and masks only group 2
        2,
        guard=lambda match: not (
            _is_structural_placeholder_reference(match.group(2))
            or _is_complete_brace_reference(match.group(2))
        ),
    ),
    # A connection string CUT BEFORE ITS HOST: the userinfo is complete and the
    # ``@host`` tail the rules above require is simply gone. Same guarded path as
    # its neighbours — the scheme and userinfo stay, only the password goes.
    # The pattern's own docstring carries the false-positive boundary (a port is
    # digits, so a numeric tail is a host:port and not a credential) and the
    # ambiguous ``x:y`` class this rule deliberately leaves undecided.
    Shape(
        "dsn-password-truncated",
        _DSN_TRUNCATED_PATTERN,
        None,  # guarded path preserves the scheme/user and masks only group 2
        2,
        guard=lambda match: not (
            _is_structural_placeholder_reference(match.group(2))
            or _is_complete_brace_reference(match.group(2))
        ),
    ),
    # A named URL/URI/endpoint value that CARRIES a credential: a userinfo
    # password, or a credential-shaped query parameter.
    #
    # **Why the value has to prove itself here.** ``*_URI``/``*_URL``/
    # ``*_ENDPOINT`` names are the ones an environment is full of, and almost
    # all of them are ordinary endpoints (``SERVICE_URL=https://api.example.com``,
    # ``CALLBACK_REDIRECT_URI=http://localhost:8080/cb``). Masking every one of
    # them would blind the agent to the output it is reading. Requiring the value
    # to carry a credential keeps those readable and still catches the one that
    # matters — including the schemes the DSN rule above does not enumerate
    # (``SMTP_URL=smtp://user:pw@host``).
    #
    # The ``(?!\[redacted\])`` guard keeps this from masking a value the DSN rule
    # already masked: without it, a DSN that survived the first pass would be
    # swallowed whole by this one, taking the readable host with it.
    Shape(
        "credential-url-value",
        re.compile(
            r"(?<![A-Za-z0-9_.\-])([A-Za-z0-9_.\-]{2,48})"
            r"([\"']?\s*[:=]\s*)([\"']?)"
            rf"({_ASSIGNED_VALUE})"
        ),
        None,  # rendered by the guarded path; the guard owns the name and value checks
        4,
        guard=lambda match: _url_value_guard(match),
    ),
    # A credential in a query string — how several of these services accept one
    # and therefore how one comes back in a URL that a log or an upstream quotes.
    # The value judgement is the guard's: the ambiguous ``key``/``apikey``
    # spellings release a readable hyphen phrase (the same class and predicate
    # the assignment rule's weak-name proof uses), and every other name here
    # keeps masking any value it carries.
    Shape(
        "credential-query-param",
        re.compile(
            r"(?i)([?&](?:api[-_]?key|apikey|key|token|access[-_]?token|secret|"
            r"password|passwd|pwd|sig|signature|auth)=)([^&\s\"'#]{4,})"
        ),
        None,  # rendered by the guarded path; the guard owns the value judgement
        2,
        guard=_query_param_guard,
    ),
    # --- named assignments ---------------------------------------------------
    # ``AWS_SECRET_ACCESS_KEY=…``, ``"api_key": "…"``, ``DB_PASSWORD=…``,
    # ``GITHUB_TOKEN=…``, ``MONGO_DSN=…`` — an assignment to a name that ends in
    # a credential word, with ``=`` or ``:`` and optional quotes.
    #
    # The 8-character floor is what keeps ordinary prose out of it: ``"secret":
    # "missing"`` and ``token=<none>`` stay readable while a key of real length is
    # masked. It is a floor on the VALUE only — a short value under a
    # credential-shaped name is a placeholder or a word, not a credential.
    Shape(
        _ASSIGNMENT_LABEL,
        re.compile(
            # NAMED, not positional (agent review R3-4/R3-5): the context hooks read
            # the name and the separator, and a group NAME cannot drift the way an
            # index can when a rule's layout is edited — the same argument the
            # quoted spelling's ``(?P<quote>…)`` carries below.
            r"(?<![A-Za-z0-9_.\-])(?P<name>[A-Za-z0-9_.\-]{2,48})"
            # ``[\"']?`` before the separator so a QUOTED name is one of these:
            # ``"api_key": "…"`` is how JSON spells every one of them, and a
            # pattern that only accepts the bare ``name: value`` form misses the
            # whole shape on the most common surface there is.
            # Group 3 is the opening quote when the value is quoted, and this rule
            # must not match such a value at all: the guard below refuses it and
            # hands it to the QUOTED spelling below, which is the only rule that
            # can find where a quoted value ENDS (see
            # :data:`_QUOTED_ASSIGNED_VALUE_GROUP` for the over-masking that cost
            # the operator a neighbouring KEY). The refusal is in the guard rather
            # than in this pattern because that is where every other rule in this
            # table states its refusals, and because a pattern-level lookahead
            # buys nothing measurable here: interleaved best-of-7 ``process_time``
            # on credential-dense text (4000 compact lines) put the guard form and
            # the lookahead form at 1.637x and 1.636x of the previous rule's cost,
            # so the second mechanism would be cost with no benefit.
            # ``:=`` is ONE operator, matched whole. ``[:=]`` alone left the ``=``
            # to be swallowed by the value (``DB_PASSWORD:=…`` registered
            # ``=<value>``, which no later occurrence matches) and left the spaced
            # spelling ``DB_PASSWORD := …`` matching nothing at all — while both
            # docstrings promised the two-character operator (agent review R3-4).
            r"(?P<separator>[\"']?\s*(?::=|:|=)\s*)([\"']?)"
            rf"{_ASSIGNED_VALUE_GROUP}"
        ),
        # Keep the name, the separator and the opening quote; mask only the
        # value. Rendered by the guarded path, which knows the value group.
        None,
        4,
        guard=_assignment_guard,
    ),
    # The QUOTED spelling of the same assignment — `"api_key": "…"` — which is
    # how JSON, Python reprs and every provider's token response spell one. A
    # separate rule rather than a branch in the one above because the value's END
    # is knowable only when the opening quote is part of the match: see
    # :data:`_QUOTED_ASSIGNED_VALUE_GROUP` for the measured defect the greedy run
    # produced on compact JSON, and `_assignment_guard` for the delegation that
    # keeps the two from fighting (a quoted match is this rule's, never the
    # unquoted rule's).
    # ONE LABEL for both spellings, deliberately (agent review R1, finding 5): a
    # shape label is operator-facing text — it is rendered into the notice's
    # ``(shapes)`` list and into the journal row — and the two rules are one
    # shape to whoever reads that line. The rules stay separate because the
    # VALUE's bound differs, which is an implementation fact, not something an
    # operator triaging a notice can act on differently.
    Shape(
        _ASSIGNMENT_LABEL,
        re.compile(
            r"(?<![A-Za-z0-9_.\-])(?P<name>[A-Za-z0-9_.\-]{2,48})"
            # The SAME two named groups as the unquoted spelling: the two rules share
            # this label, so a hook reading them under it must find one layout.
            r"(?P<separator>[\"']?\s*(?::=|:|=)\s*)"
            # NAMED, not positional. The value group below stops at the delimiter
            # this group captures, and a positional backreference would silently
            # start bounding against a different group the day a group is added or
            # reordered above it — an over-reaching mask again, with nothing
            # failing (agent review R1, finding 6). A group NAME cannot drift.
            r"(?P<quote>[\"'])"
            rf"{_QUOTED_ASSIGNED_VALUE_GROUP}"
        ),
        None,
        4,
        guard=_assignment_guard_quoted,
    ),
    # ``.netrc``: a machine/login/password line. A
    # whitespace-separated assignment, so the ``[:=]`` rules above never see it.
    # Anchored on the ``machine … login`` pair rather than on the bare word,
    # because "the password was rotated today" is ordinary prose and must not be
    # rewritten.
    Shape(
        "netrc-password",
        re.compile(r"(?i)(\bmachine\s+\S+\s+login\s+\S+\s+password\s+)(\S{4,})"),
        r"\1" + REDACTION_MARKER,
        2,
    ),
    # --- headers -------------------------------------------------------------
    # ``Authorization: Bearer <token>``, in every casing. The scheme keyword IS
    # the credential context; the 4-character floor keeps a dangling
    # ``Authorization: Bearer`` (no value) from being rewritten.
    Shape(
        "authorization-bearer",
        # The HEADER, not the word: a bare ``Bearer`` matched ordinary English
        # ("# Bearer serves both API keys and OAuth tokens on this wire"), and
        # because a match registers its value for the session that false hit then
        # masked the word in every later result and queued a rotation incident
        # for a credential that does not exist. The scheme keyword must be the
        # start of an ``Authorization``/``Proxy-Authorization`` header value, or
        # be preceded by a ``-H``/`` --header`` style argument.
        re.compile(
            # The header NAME, in every spelling a header reaches a transcript
            # in: the wire form (``Authorization:``), the quoted JSON/Python-repr
            # form (``{"Authorization": "Bearer …"}``), the dict form
            # (``'authorization': 'bearer …'``), the assignment form
            # (``authorization="Bearer …"``), the env-var form
            # (``HTTP_AUTHORIZATION="…"``) and a HAR dump, where the name and the
            # value are separate JSON keys (``{"name": "Authorization", "value":
            # "Bearer …"}``). Round 1's fix required the literal wire form and
            # published the opaque token in all of the others — a JSON log line or
            # a HAR file is ordinary tool output, and 71ebb68e handled it.
            r"(?i)((?:(?:proxy-|http_)?authorization)[\"']?\s*"
            r"(?:,\s*[\"']value[\"']\s*:|[:=]\s*)\s*[\"']?\s*"
            r"|(?:-H|--header)\s+\S{0,2})"
            r"(?i:(bearer)\s+)(?=" + _MIXED_CLASS + r"{8})(" + _tolerant(_MIXED_CLASS) + r")"
        ),
        _HEADER_SCHEME_REPLACEMENT,
        3,
    ),
    Shape(
        "authorization-basic",
        # Same treatment, and the value floor is a base64 blob's, not a word's:
        # ``Basic authentication is required`` was masked and the word
        # ``authentication`` registered as a session credential.
        re.compile(
            r"(?i)((?:(?:proxy-|http_)?authorization)[\"']?\s*"
            r"(?:,\s*[\"']value[\"']\s*:|[:=]\s*)\s*[\"']?\s*"
            r"|(?:-H|--header)\s+\S{0,2})"
            r"(?i:(basic)\s+)(?=" + _B64_CLASS + r"{8})(" + _tolerant(_B64_CLASS) + r")"
        ),
        _HEADER_SCHEME_REPLACEMENT,
        3,
    ),
    Shape(
        "authorization-bearer-bare",
        # The bare keyword with a TOKEN-SHAPED value and no header name — an
        # original corpus case. The floor (16) is what keeps it off prose:
        # ``# Bearer serves both API keys and OAuth access tokens on this wire``
        # has a six-letter English word after the keyword, and a real bearer
        # credential is a long opaque run.
        re.compile(
            r"(?i)\b(bearer\s+)(?=" + _MIXED_CLASS + r"{16})(" + _tolerant(_MIXED_CLASS) + r")"
        ),
        _BARE_SCHEME_REPLACEMENT,
        2,
    ),
    Shape(
        "authorization-basic-bare",
        # The bare keyword with a BASE64-shaped value and no header name, which is
        # how a scrubbed log or a `curl -v` blob often shows it
        # (``Basic`` followed by a base64 blob is a user:password pair). The guard is what keeps the
        # prose safe: ``Basic authentication`` is a word, and base64 carries case
        # or an explicit ``+``/``/``/``=``.
        re.compile(
            r"(?i)\b(basic\s+)((?=[A-Za-z0-9+/=]{8})[A-Za-z0-9+/=]+(?:\x27\x22[A-Za-z0-9+/=]+)*)"
        ),
        None,
        2,
        guard=_base64_value_guard,
    ),
    # A session cookie is a credential and the value is opaque by design, so the
    # whole header value goes. ``Set-Cookie`` is the response half, ``Cookie``
    # the request half, and both reach a transcript through an echoing debug
    # line or a ``curl -v`` far more often than anyone expects.
    Shape(
        "cookie-header",
        re.compile(r"(?i)\b(set-cookie|cookie)\s*:\s*([^\r\n]{4,})"),
        r"\1: " + REDACTION_MARKER,
        2,
    ),
    # --- CLI / ecosystem shapes ---------------------------------------------
    # the ``--password`` flag with an ``=`` value or a spaced one, the ``--token`` flag — how a CLI
    # that takes a credential as a flag spells it. The flag name is the context
    # and the ``-``/whitespace after it is required, so ``--token-ttl=3600``
    # (a duration) is not one of these.
    Shape(
        _CREDENTIAL_FLAG_LABEL,
        # ``--secret NAME[=VAR]`` in a usage string is a PLACEHOLDER: a value
        # carrying brackets or parentheses is syntax, not a secret, and masking
        # it rewrites the help text the agent is reading. The pattern stays
        # simple and the guard does the judging, which keeps the gate's anchors
        # easy to keep honest.
        #
        # The guard's NAME clause extends that judgement to the spelling real
        # commands use — an entry name after ``--secret``, where the token after the
        # flag is the NAME of a stored secret rather than a value. See
        # ``_flag_value_guard`` and ``_value_is_a_reference_to_a_credential`` for the
        # production incident that measured it.
        #
        # **The quoted carrier admits the OTHER quote, and an UNTERMINATED run is
        # bounded to a single token** (R1/R2 follow-on, narrowed by QA round 1).
        # ``[^"'\n]`` refused both quote bytes, so a quoted value whose own bytes
        # carry the opposite quote ended the run there and matched nothing — an
        # interior ``"`` in a shell- or JSON-recorded command line whose value
        # contains a ``'`` (and the mirror) was published in full with no hit and no
        # notice. And the closer was a REQUIRED conditional, so an unterminated run —
        # a truncated echo or a cut-off log tail — failed it and was published too.
        #
        # The value group is an alternation that keeps the two halves' bounds
        # separate, because they have different referents:
        #   * CLOSED (a matching closer is present): the run is temperated by that
        #     closer alone (``(?!\1)`` over ``[^\n]``), so it carries the OTHER
        #     quote and spaces freely and stops at the first matching closer, which
        #     is then consumed.
        #   * UNTERMINATED (no closer): the run is bounded to a SINGLE
        #     non-whitespace token of >=3 chars. There is no closer, so there is no
        #     knowable end to a value — bounding to end of line masked ordinary
        #     PROSE whenever a credential flag was followed by an opening quote and
        #     no value was ever opened (``usage: tool --token "  the api token to
        #     send``): QA round 1 measured that as a MAJOR over-mask, the "a mask
        #     the operator learns to distrust" class, and it is worse than the
        #     residual it closed. **A multi-word UNTERMINATED value is a DOCUMENTED
        #     RESIDUAL** — left readable rather than chased, because no rule can
        #     know where such a value ends without a delimiter.
        # Both runs are ATOMIC (``{3,}`` inside ``(?>...)``): a greedy class with a
        # trailing optional backreference is exactly the shape that let the engine
        # backtrack to a shorter run and re-cut the mask (the Q2 class), and an
        # atomic run removes that path entirely. The quote bytes still sit OUTSIDE
        # group 3, so ``--token "[redacted]"`` keeps its quotes. The floors are
        # untouched: the quoted branches still need three characters each, so
        # ``""`` and ``'Zx'`` stay unmasked.
        re.compile(
            # Group 1 (``flag``) is the flag AND its binder, named because the
            # argument pass reads the flag to tell a VALUE carrier from a NAME carrier
            # (:func:`_flag_is_typed`); group 3 is the value.
            r"(?i)(?P<flag>--"
            + _CREDENTIAL_FLAG_WORDS
            + r"(?:=|\s+)(?P<q>\"|')?)"
            + r"(?P<v>(?(q)(?:"
            + r"(?>(?:(?!(?P=q))[^\n]){3,})(?=(?P=q))"
            + r"|(?>(?:(?!(?P=q))[^\s]){3,})"
            + r")|[^\s\"']{3,}))"
            + r"(?P=q)?"
        ),
        None,
        3,
        guard=_flag_value_guard,
    ),
    # ``mysql``/``psql`` with an inline password on ``-p``. Anchored on the client binary
    # because ``-p`` is a PORT on almost everything else (``docker run -p
    # 8080:80``, ``ssh -p 2222``) and masking a port would be both unhelpful and
    # wrong. The binary name is the only thing that distinguishes the two, which
    # is why this rule exists at all rather than a bare ``-p`` pattern.
    #
    # **The anchor must be an INVOCATION, not a filename stem** (operator-reported
    # 2026-10-16). ``\b`` treats the dot in a Rust module path as a boundary, so the
    # old anchor fired on a SOURCE-FILE NAME — the prose of a coder session's own
    # reasoning — and then masked whatever package-style flag sat within 200
    # characters of it. Measured (session ``19b15d6e369d``): one such line masked
    # the crate NAME and REGISTERED it, after which crate paths, ``cargo test -p
    # <crate>``, ``git add`` pathspecs and a later ``project`` tool ``name:``
    # argument all came back as the marker. The reported symptom was a cargo
    # command whose package argument had become the marker and which failed with
    # "package pattern(s) … not found in workspace".
    #
    # The invocation reading is what the rule always MEANT (see "the client
    # binary" above): the name must not be a FRAGMENT of a longer token, and it
    # must be followed by whitespace. The negative lookbehind states the first
    # half — the name may not be preceded by a word character, a dot or a hyphen,
    # which is what "a NAME" means here — and the `(?=[ \t])` lookahead states the
    # second, which is what "being INVOKED" means: `<name>.rs`, `<name>/main.rs`,
    # `<name>-driver` and `login-<name>` are all fragments, and none of them can
    # anchor the rule any more.
    #
    # The lookbehind replaces an ENUMERATED leading class (`^`, space, tab, and
    # the shell separators) that leaked, twice, in review round 1: a client at the
    # start of a line inside a multi-line result (`\n` missing) and one inside a
    # BACKTICK substitution both stopped masking, each measured as a true positive
    # the old anchor caught. Enumerating the ways a command can be reached is a
    # losing game — the separators are unbounded — so the class is now stated as
    # the NEGATIVE space instead (everything that is not a fragment continues to
    # work: `$(`, `|`, `&&`, `;`, a backtick, `--`, `exec(`, a quote, an absolute
    # path, and the string start).
    #
    # Every true positive keeps its mask: the inline-password spellings pinned in
    # the corpus for each client (mysql, mysqldump, psql, pg_dump, mongosh,
    # redis-cli, clickhouse-client, influx) match the anchored form, and the
    # published-port negatives (``docker run -p``, ``ssh -p``) were never in this
    # alternation.
    #
    # RESIDUAL (QA round 1, Q1 — deliberately NOT closed here). The flag still has
    # to belong to the CLIENT, and a bare client WORD in ordinary prose satisfies
    # this anchor: `the <client> driver … <another tool> -p <token>` inside 200
    # characters still masks the token and registers it, which reaches the same
    # operator-visible failure through a prose trigger. Closing it needs the
    # flag's OWNER to be decided (candidate measured by the manager: refuse a gap
    # that names a build/test tool — closes the class at zero true-positive cost,
    # 0 lost / 0 new corpus negatives, but it ENUMERATES tool names, which is the
    # losing bet this rule's own review round already made twice). That is its own
    # change with its own round, not a widening of this one.
    Shape(
        "client-inline-password",
        re.compile(
            r"(?i)((?<![A-Za-z0-9_.\-])(?:mysql|mysqldump|psql|pg_dump|pg_restore|"
            r"mongo|mongosh|clickhouse-client|redis-cli|influx)"
            r"(?=[ \t])"
            # ``-p`` followed by an all-digit or UUID-shaped run is a PORT
            # (psql/pg_dump/pg_restore/redis-cli ``-p 5432``, mysql ``-P``
            # under ``(?i)``) or a resource id, never a password: the lazy gap
            # moves on to the next ``-p`` instead (PR #3789 review R4).
            r"[^\n]{0,200}?\s-(?:a|p(?!\s*(?:\d+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
            r"[0-9a-f]{4}-[0-9a-f]{12})(?!\S)))(?:\s+)?)(\S{2,})"
        ),
        None,
        2,
        guard=_client_inline_password_guard,
    ),
    # ``.npmrc``: its registry key with an ``_authToken`` entry.
    Shape(
        "npmrc-auth-token",
        re.compile(
            # A quote INSIDE the token does not end it (round 3's partial-mask class).
            r"(?i)(_auth(?:token)?=)(?=[^\s]{6})([^\s]+(?:[\x27\x22][^\s]+)*)"
        ),
        None,
        2,
        guard=_npmrc_auth_token_guard,
    ),
    # ``docker login`` with a password on ``-p``. Anchored on ``docker login``
    # because ``-p`` is a PORT on ``docker run`` — the published-port case is in
    # the negative corpus, and one pattern cannot serve both.
    Shape(
        "docker-login-password",
        re.compile(r"(?i)(\bdocker\s+login\b[^\n]{0,200}?\s-p\s?)(\S{4,})"),
        r"\1" + REDACTION_MARKER,
        2,
    ),
    # ``curl`` with a userinfo credential on ``-u`` — the credential is the userinfo of a
    # flag rather than of a URL, so the DSN rule cannot see it. Anchored on the
    # curl binary for the same reason as ``-p`` above: ``-u`` means other things
    # to other programs.
    Shape(
        "curl-user-credential",
        # The password runs to the END OF THE ARGUMENT (whitespace or end), so a
        # quote inside it is consumed rather than ending the match. The old
        # `[^'"\s]+` paused at the first quote and published the rest of the
        # password in the same line while the hit was STILL RECORDED — a masked
        # prefix beside a readable tail, under a notice saying it was masked. The
        # trailing `(?=['"]?(?:\s|$))` keeps a WRAPPING quote out of the match.
        re.compile(
            r"(?i)(\bcurl\b[^\n]{0,200}?\s-u\s+['\"]?[^:'\"\s]+:)" r"([^\s]*?)(?=['\"]?(?:\s|$))"
        ),
        r"\1" + REDACTION_MARKER,
        2,
    ),
    # ``openssl`` with a ``-passin``/``-passout`` passphrase. The flag IS the
    # context; a bare ``pass:`` would be prose.
    Shape(
        "openssl-pass-phrase",
        # The FLAG, with its argument: ``-passw``/``-passphrase``/``-passin`` and
        # friends are how openssl takes a passphrase, and a bare ``-pass``
        # followed by any word matched prose ("the post-pass occupancy").
        # Every spelling ``openssl`` takes, including the bare ``-pass`` form that
        # ``openssl enc --help`` documents. Prose protection is the LOOK-BEHIND,
        # not a narrower alternation: ``post-pass occupancy`` and ``pre-pass
        # usage`` are hyphenated nouns, where ``-pass`` follows a word character.
        re.compile(r"(?i)((?<![\w-])-pass(?:in|out|phrase|wd|wdin|wdout)?\s+)(?:pass:)?(\S{4,})"),
        r"\1" + REDACTION_MARKER,
        2,
    ),
    # A Slack incoming-webhook URL: the HOST is the context and the path IS the
    # credential — anyone holding it can post to the channel.
    Shape(
        "slack-webhook-url",
        re.compile(r"https://hooks\.slack\.com/services/[A-Z0-9]+/[A-Z0-9]+/[A-Za-z0-9]{10,}"),
        REDACTION_MARKER,
    ),
    # ``{"auths": {... "auth": "dXNlcjpwYXNz"}}`` — the docker config.json form.
    Shape(
        "docker-config-auth",
        re.compile(r"(?i)([\"']auth[\"']\s*:\s*[\"'])([A-Za-z0-9+/=]{16,})([\"'])"),
        r"\1" + REDACTION_MARKER + r"\3",
        2,
    ),
    # --- bare tokens, by the prefix their issuer gives them -------------------
    # The shape left over when a header value is quoted without its header, or a
    # CLI prints the token alone. These are issuer PREFIXES, not a general
    # "looks random" heuristic — each one is a string no other issuer uses.
    Shape(
        "stripe-key",
        re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{10,}\b"),
        REDACTION_MARKER,
    ),
    Shape(
        "sendgrid-key",
        re.compile(r"\bSG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}\b"),
        REDACTION_MARKER,
    ),
    Shape(
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}\b"),
        REDACTION_MARKER,
    ),
    Shape(
        "google-oauth-token",
        # ``ya29.`` — the prefix Google's OAuth access tokens carry. It is
        # dotted rather than dashed, so the generic prefix rule below never saw
        # them: measured, ``ya29.a0AfH6…`` came back unmasked.
        re.compile(r"\bya29\.[A-Za-z0-9._\-]{20,}\b"),
        REDACTION_MARKER,
    ),
    Shape(
        "vendor-prefixed-token",
        # Prefixes and their anchors come from ONE table (`_VENDOR_TOKENS`), which
        # is a correctness requirement rather than tidiness: the anchors gate this
        # pass, so a prefix spelled with a separator the anchor list does not
        # carry is a token this rule can match and the gate will skip. That was a
        # real defect — `pk-`, `rk-`, `hf-` and `npm-` were published verbatim
        # while the rule itself masked them, and the corpus had no `-` variant to
        # notice. The suffix must also look like a token: at least 8 characters,
        # no dot, and no digit requirement — the dot is what keeps
        # `pypi-local-operator.json` (a filename, 159 such lines in this repo) readable.
        _VENDOR_PATTERN,
        None,
        0,
        guard=_vendor_tail_guard,
    ),
    # GitHub tokens, by prefix. The family carries every prefix GitHub's token
    # documentation lists (`ghp_` classic PATs, `gho_` OAuth, `ghu_`
    # user-to-server, `ghs_` installation/server-to-server, `ghr_` refresh;
    # fine-grained PATs are the sibling `github-pat` rule below), and it is
    # widened by FORMAT rather than by entropy, because a format change here
    # does not fail — it goes QUIET. That is measured, not hypothetical: from
    # 2026-04-27 GitHub began minting installation tokens in a stateless
    # format, `ghs_<APPID>_<JWT>` — ~520 characters, an internal `_` after the
    # app id, and a dotted JWT tail — and the grammar below silently stopped
    # covering the whole token while nothing reddened, because no corpus case
    # spelled the new format (the 2026-04-24 notice changelog; rollout
    # complete 2026-10-02). Each format this rule covers now has a corpus row
    # in `credential_shape_corpus`; the next change adds its row rather than
    # assuming an arm here covers it.
    Shape(
        "github-token",
        re.compile(
            # The legacy formats, unchanged. Base62 tails of 36 for freshly
            # minted tokens; 20 is the pre-existing tolerance. `ghs_` stays in
            # this leg for tokens minted before the rollout, which keep working
            # until they expire.
            r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{20,}\b"
            # The stateless installation format, `ghs_<APPID>_<JWT>`: exactly
            # THREE base64url segments of 20+ characters — real ones measure 36
            # (a minimal header) to 342 (an RS256 signature) — ending greedily at
            # the first character that cannot continue a segment, which keeps a
            # trailing `-` or `_` inside the mask while a sentence's own `.`
            # stays outside it. Two guards hold the over-match boundary: the
            # segment COUNT (a JWS has three; anything beyond a third segment
            # would leave its tail readable — so the corpus row is where such a
            # format lands, not a silent widening here) and the 20-character FLOOR
            # (dotted artifact names must survive; `_VENDOR_TAIL`'s "no dot"
            # rule cannot apply because this format IS dotted, so the floor does
            # that duty instead).
            r"|\bghs_[0-9A-Za-z]+_[A-Za-z0-9_\-]{20,}\."
            r"[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])"
            # Refresh tokens (`ghr_`), absent from the family before this change
            # — found by the same audit that found the stateless gap, and
            # covered now because a refresh token is a long-lived credential
            # (six months) whose whole purpose is minting new access tokens.
            r"|\bghr_[A-Za-z0-9]{20,}\b"
        ),
        REDACTION_MARKER,
    ),
    Shape(
        "github-pat",
        re.compile(
            # A quote injected anywhere in the prefix must not orphan it: the whole
            # `github_pat_…` run is the credential, prefix included.
            r"\bgithub[_\x27\x22]?p[_\x27\x22]?at[_\x27\x22]?"
            r"[A-Za-z0-9_]{19,}(?:[\x27\x22][A-Za-z0-9_]+)*\b"
        ),
        REDACTION_MARKER,
    ),
    Shape(
        "aws-access-key-id",
        re.compile(r"\bA(?:[\x27\x22])?(?:KIA|SIA)[0-9A-Z]+(?:[\x27\x22][0-9A-Z]+)*\b"),
        REDACTION_MARKER,
    ),
    Shape(
        "google-api-key",
        re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
        REDACTION_MARKER,
    ),
    Shape(
        "slack-token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
        REDACTION_MARKER,
    ),
    Shape(
        "minerva-api-key",
        # Minerva application keys (auth-svc ``application_key_format.go``): one of
        # four exact display prefixes, then ``base64.RawURLEncoding`` of 32 random
        # bytes (43 chars) or, when the RNG fails, a UUID (36). The 32-char floor
        # covers both and keeps the bare prefix readable where docs and code name
        # it (``"mrva-live-"``, ``mrva-unknown``) — the prefix is not the secret.
        re.compile(r"\bmrva-(?:qa-)?(?:live|dev)-[A-Za-z0-9_\-]{32,}(?![A-Za-z0-9_\-])"),
        REDACTION_MARKER,
    ),
)

#: Shortest matched value worth registering as a session redaction. Below this a
#: value cannot be told apart from ordinary text, and registering it would
#: rewrite unrelated output for the rest of the session — the failure measured
#: on ``mcp.redaction``'s three-character value (see that module's
#: ``MIN_SCRUBBED_LENGTH``, which draws the same line for the same reason).
_MIN_REGISTERABLE_SECRET = 8


#: The shared floor for a component worth scrubbing or registering. Derived from the
#: masking floor above so ``mcp/redaction.MIN_SCRUBBED_LENGTH`` and this module
#: cannot drift apart (round 2, §4 of the handover: one floor, two users).
DETECTED_COMPONENT_FLOOR = _MIN_REGISTERABLE_SECRET


#: An ORDINARY WORD or a plain identifier built from them: ASCII letters in one case
#: (``internal``, ``Internal``, ``INTERNAL``), optionally joined by ``-``/``_`` into
#: lowercase compounds (``alert-key``, ``read_only``). No digit, no mixed case inside
#: a part, no other symbol — none of the characters that make a string read as a
#: credential.
_ORDINARY_WORD_VALUE = re.compile(r"[a-z]+(?:[-_][a-z]+)*|[A-Z][a-z]+|[A-Z]+")

#: Longest ordinary-word value that is refused session-wide containment. Above it a
#: letters-only value is a passphrase more often than a vocabulary word, so it keeps
#: the old containment. MEASURED, not chosen: see the PR's false-positive section and
#: ``docs/security/redaction-policy.md`` ("Ordinary words are never promoted").
_ORDINARY_WORD_MAX_LEN = 16


def is_ordinary_word_value(value: str) -> bool:
    """Whether ``value`` is vocabulary or a plain identifier, never a session-wide mask.

    **Why (2026-11-13, minervaai core-svc d20e5acb).** A name-driven rule matched an
    ordinary eight-letter word as the value of a ``token`` key (the rule is
    right to mask THAT occurrence in place), and :meth:`VariableStore.
    _register_shape_hits` promoted the word to a session-wide redaction. The
    exact-value pass then masked it everywhere, including INSIDE a protocol
    identifier, because :func:`_word_pattern` treats ``-`` as a word boundary:
    ``x-alert-disposition-<word>-key`` was shown to the agent with the marker in
    the middle, the agent copied that header name into a test rig, and the rig's
    34-byte header got a 401 where the real client sends 32 bytes. No secret was
    involved; a protocol identifier was corrupted on disk.

    The operator's invariant (``docs/security/redaction-policy.md``): only
    credential-looking VALUES are masked; key names, header names, identifiers and
    ordinary words survive. A one-case letters-only word carries none of a
    credential's characters, so promoting it can only ever rewrite vocabulary.

    **What stays masked.** The occurrence the rule matched is still masked IN PLACE
    (this gates registration only). Values the session KNOWS are secrets — injected
    session credentials, broker retrievals (``lop secret get``), the eval ledger —
    do not pass through here and keep their exact-value mask whatever their shape.
    The accepted residual: a weak password that is a single dictionary word (a
    ``--password`` flag given one word) is masked where a rule sees it but is no longer
    contained in a later bare occurrence; mixed case, digits or symbols restore
    containment, and so does a value longer than :data:`_ORDINARY_WORD_MAX_LEN`.
    """
    return (
        len(value) <= _ORDINARY_WORD_MAX_LEN and _ORDINARY_WORD_VALUE.fullmatch(value) is not None
    )


def is_registerable_component(
    value: str, *, label: str | None = None, assigned: bool = False
) -> bool:
    """Whether a matched value may become a session-wide redaction.

    ``label`` is the rule that produced the hit. It matters because the identifier
    refusal below is about NAME-driven hits: a rule in
    :data:`_ARGUMENT_EVIDENCE_LABELS` recognises a credential by its own SPELLING
    (a DSN's ``user:password@``, a ``Bearer`` token, a vendor prefix), so its value
    is a credential even when it is also spelled like an identifier —
    ``mongodb://user:<pw>@host/db`` must stay contained session-wide. Omitting the
    label keeps the SAFE default: the hit is treated as name-driven and the
    identifier refusal applies. ``assigned`` is the CONTEXT half of that refusal —
    whether the rule TYPED the value (an operator that binds one, or a credential
    flag whose argument is a value: :attr:`ShapeHit.assigned`) — because a vendor
    spelling reads as a token when it is typed and as a NAME when it is referenced.

    Registration is a PROMOTION: the value is masked in every later result for
    the rest of the session, so a false positive here outlives the line that
    caused it (``Basic authentication`` was registered as a credential once, and
    the word was then masked in every subsequent result). What remains is the
    LENGTH floor (:data:`DETECTED_COMPONENT_FLOOR`) plus the refusals below —
    a placeholder, a store-grammar name, a code keyword, a DNS-grammar name. The
    word-shape refusal this rule once carried was removed deliberately: it left a
    word-shaped credential that a real rule had masked free to reappear in the next
    result (the body comment records the measurement), and such a value is now
    masked as a WORD rather than a substring (see :func:`_word_pattern`).

    **Only genuine secret VALUES can enter a redaction set** (operator directive): a
    token spelled the way a stored secret's NAME is spelled
    (:func:`_is_a_name_in_the_store_grammar`) is never registered, whichever rule
    masked it. This is the amplifier's gate: a rule firing on a name-bearing token
    (a query parameter named for a secret, or a refusal's own line naming the entry it
    refused) used to promote the token here, and a promoted name is deleted from every
    later result in the session.

    The accepted tradeoff: a real value spelled all-caps-and-underscore stops being
    contained session-wide. It is still masked IN PLACE wherever a rule that does not
    consult the value proof fires (DSN, bearer, query, header, vendor); the assignment
    and flag spellings read it as a reference and release it, as the clause in
    :func:`_value_is_not_a_credential` states — the same read the flag arms already
    take for a credential flag's one-part argument.

    The same tradeoff applies to a DNS-shaped value from a name-driven rule: a
    passphrase spelled as a hyphen phrase is masked in place but no longer
    contained session-wide, because the identifier refusal cannot tell it from a
    Kubernetes object name and the other direction is the incident.

    The gate is the GRAMMAR (:func:`_is_dns_name`), and the two shapes the grammar
    cannot distinguish from a name are decided HERE rather than in the grammar,
    because they are judgements about the value's EVIDENCE and not about how it is
    spelled:

    * a vendor TOKEN — the vendor rule's own token/name split, see
      :func:`_is_vendor_token` — still registers, so an issuer token typed under
      ``PASSWORD=`` is contained session-wide;
    * a canonical UUID registers too — it is an opaque credential the grammar
      swallows (:data:`_UUID_SHAPED`), and the alternative is a UUID readable in
      every later result;
    * a vendor SPELLING whose tail is an ordinary lowercase word or phrase
      registers only when the rule's match ASSIGNED it — an ``=`` operator before the
      value, ``assigned`` in :func:`_carries_assignment_operator`.
      ``key=glpat-<kebab phrase>`` is an issuer-prefixed token being typed and keeps
      its containment (the round-1 measurement that made the prefix evidence at
      all), while a ``secret:`` label is a REFERENCE to an object: the
      prefix ALONE used to be enough for it too, which kept the promotion this
      clause exists to stop alive for every Secret whose name opens with a vendor
      prefix (agent review R2-1). A vendor-shaped NAME under an assignment is much
      rarer than the reverse, and the two readings cannot be told apart from the
      value: the match's own name and separator can tell them apart.
    """
    # Length only. The word-shape refusal was added to stop ``Basic
    # authentication`` poisoning a session, and the header rules now need their
    # context to fire at all; keeping it refused the REGISTRATION of a
    # word-shaped credential a real rule had masked (``--password`` with a word value,
    # `-pswordfish`, a DSN whose password is a word) — masked in place, then free
    # to reappear in the next result.
    if is_placeholder_component(value):
        return False
    if _is_a_name_in_the_store_grammar(value):
        return False
    # CODE values never become session-wide redactions, whichever rule matched
    # matched them. This gate is INDEPENDENT of the rule on purpose: the incident
    # (session 6ccea512c372) was not that one rule misfired, it was that the
    # misfire was PROMOTED — the Python keyword ``continue`` and a Kubernetes
    # Secret name were registered here, and registration is what rewrote them in
    # every later transcript, every replayed request and every new tool call the
    # model wrote from that corrupted history (``NameError: name 'redacted' is not
    # defined`` in the executed cells). Masking in place is recoverable — the next
    # read shows the marker once; promoting is not, because the marker becomes the
    # session's own vocabulary for the word. The masking release in
    # :func:`_value_is_not_a_credential` makes a hit of this class rare already;
    # this gate is what holds when another rule fires first and its value reaches
    # the store by a path that has no name context to consult.
    if _is_code_keyword_value(value):
        return False
    # ORDINARY WORDS never become session-wide redactions, whichever rule matched
    # them — evidence labels included, because the promotion is what corrupts and
    # a word carries no credential character for the evidence to vouch for. See
    # :func:`is_ordinary_word_value` for the incident and the stated residual.
    if is_ordinary_word_value(value):
        return False
    # NAME values, over the WHOLE DNS grammar and not only the qualifier vocabulary
    # the in-place release uses: the qualifier is what an operator means by "that is
    # the name of a thing in the cluster", but a name-driven rule fires on
    # ``secret: <name>`` for EVERY Secret, and the ones outside the vocabulary were
    # still promoted here — the incident reproduced end-to-end for ten of nineteen
    # realistic names. A name may be masked in place once; it must never become the
    # session's word for it. Spelling-evidence rules are exempt: ``label`` names the
    # rule, and one of those recognised a credential rather than guessing from a
    # name.
    #
    # The OPEN-ENDED shapes the grammar also accepts are exempt on their EVIDENCE,
    # not on their spelling: a vendor TOKEN and a canonical UUID are credentials
    # however name-like they read, and refusing them here would leave a real one
    # free to reappear once its line scrolled away. The vendor test is the vendor
    # rule's OWN token/name split (a spelled prefix followed by an ordinary
    # lowercase word or phrase is a name). A vendor SPELLING with a name-shaped tail
    # is the one case the value cannot settle: ``key=glpat-<phrase>`` assigns a
    # token, ``secret: <phrase>`` references a name, and the hit's own match says
    # which (``assigned``). Reading the prefix alone as evidence is what kept agent
    # review R2-1 open; reading the tail alone loses the R1-2 rows.
    if (
        label not in _ARGUMENT_EVIDENCE_LABELS
        and _is_dns_name(value)
        and not _is_vendor_token(value)
        and _UUID_SHAPED.fullmatch(value) is None
        and not (assigned and _VENDOR_PATTERN.search(value) is not None)
    ):
        return False
    return len(value) >= DETECTED_COMPONENT_FLOOR


@dataclass(frozen=True)
class ShapeHit:
    """One shape that fired: its label, and the credential it matched.

    ``value`` is the credential itself — never logged, never rendered. It exists
    so the caller can register it for exact-value scrubbing for the rest of the
    session, which is what stops the same secret reappearing later in a form
    this table does not know (a bare paste, a concatenation, a piece of another
    command's output).
    """

    label: str
    value: str
    #: The text the rule MATCHED. For a DSN that is the whole ``scheme://…``
    #: authority, which is what the completeness check has to prove gone — the
    #: value alone (the password group) is a fragment of the credential, and a
    #: partial mask leaves the rest of the authority behind it.
    window: str = ""
    #: Whether the ENTIRE credential is gone from the scrubbed text. A hit with
    #: ``complete=False`` still registers (containment of what can be contained)
    #: but may not be announced AS CONTAINED: the containment notice tells the
    #: operator the value was masked, and that claim has to be true.
    complete: bool = True
    #: Whether the rule TYPED the value it matched — an ``=`` operator that binds
    #: a value to a name (``=``, ``:=``), or a credential flag whose argument is a
    #: value rather than a store entry's NAME (:func:`_flag_is_typed`). The
    #: CONTAINMENT gate reads it because the value's spelling cannot separate a
    #: vendor token being ASSIGNED from a vendor-shaped NAME being REFERENCED, and
    #: the two go opposite ways (:func:`is_registerable_component`). It is answered
    #: by the RULE (:func:`_carries_assignment_operator`) and never by the match
    #: text: only a rule that captured its own separator can say what its prefix
    #: means, and a query-parameter carrier is a reference however many ``=`` its
    #: name group contains (agent review R3-2). Defaults to ``False``: a hit built
    #: by hand, or by a rule with no name group, reads as a reference.
    assigned: bool = False
    #: Whether READABLE credential material survived the mask in this text.
    #:
    #: This is the whole severity classification, and it is deliberately a
    #: separate fact from ``complete``: ``complete`` says whether the mask may be
    #: CLAIMED (a truncated PEM is fully masked and still unclaimable, because
    #: nothing proves the rest of the key is not further down), while ``exposed``
    #: says whether anything readable is left in the text the model is about to
    #: read. Only ``exposed`` is a compromise: a value in the model's context may
    #: be in training data, which is the one exposure this harness cannot undo, so
    #: it is the one that asks the operator for a rotation. Everything else the
    #: table catches — masked whole in a command's `argv`, in a tool result, in a
    #: file on disk — is contained before the model sees it.
    exposed: bool = False


@dataclass(frozen=True)
class ShapeReport:
    """One run of the table over one piece of text: what it contained, and what escaped.

    The pair every consumer needs, and the reason it is one object rather than two
    return values: the two facts have to travel together, because the notice's
    SEVERITY (see :attr:`ShapeHit.exposed`) is decided by the second while its
    wording is decided by the first, and a caller that reads one without the other
    either loses a real compromise or announces a containment it cannot prove.

    ``labels`` are shape NAMES, never values — a report that carried the credential
    would be the leak it exists to describe. Only hits whose mask may be CLAIMED
    appear in it, so it is exactly the set of shapes the contained notice may name.

    ``reached_model`` is true when any hit left readable credential material in the
    text the model reads. A text can produce both — one rule masks a DSN whole while
    another leaves a fragment of a different credential behind — and the louder fact
    wins, which is why this is a single boolean on the pair rather than a per-label
    flag.
    """

    labels: tuple[str, ...] = ()
    reached_model: bool = False


def shape_report(hits: Sequence[ShapeHit]) -> ShapeReport:
    """Summarise one run's hits: the claimable labels, and whether anything escaped.

    The single place that decides which hits may be named in a notice, so the
    contained notice and the escalated one can never disagree about what the table
    found: containment takes every hit (values are registered elsewhere, by
    :meth:`local_operator.variables.VariableStore._register_shape_hits`), the
    ANNOUNCEMENT takes only the claimable ones, and the escalation takes any hit
    that left something readable.
    """
    ordered: dict[str, None] = {}
    for hit in hits:
        if hit.complete:
            ordered.setdefault(hit.label, None)
    return ShapeReport(
        labels=tuple(ordered),
        reached_model=any(hit.exposed for hit in hits),
    )


# --- recognised credential STRUCTURES and ENCODED credentials -----------------
#
# WHY THIS EXISTS (2026-11, `kubectl get secret internal-jobs-sc -o yaml`): an
# agent dumped a Kubernetes Secret and the transcript kept a Mongo Atlas DSN
# password and a GCP service-account key. Every rule in the table above reads
# PLAINTEXT, and a Secret's ``data:`` values are base64 — so the DSN and the key
# went through as opaque base64 that no rule could see into. The same blind spot
# covered a URL-encoded DSN (``mongodb%2Bsrv%3A%2F%2F`` then the userinfo with
# ``%3A`` and ``%40``), a JSON-escaped one (``:\/\/`` for ``://``) and the 40-hex
# ``private_key_id`` beside a service-account key's (already masked) PEM.
#
# THE CONSTRAINT (operator, binding): close exactly that class and nothing more.
# So this section recognises STRUCTURES and DECODINGS, never "looks random":
#
# * a Kubernetes ``kind: Secret`` object's ``data``/``stringData`` VALUES — the
#   one place where every value is a secret by the object's own declaration. Key
#   names stay readable (they are how the agent learns what the Secret holds),
#   and a ``ConfigMap``'s identical-looking block is never touched;
# * a base64 / hex / %xx / JSON-escaped token that DECODES to text an existing
#   rule already masks. The decoded text has to carry real credential evidence
#   (a DSN's ``user:password@``, a PEM block, a docker ``auth``...) — a token that
#   merely decodes is left alone, so digests, git SHAs, image layers and
#   base64 of ordinary text keep their bytes;
# * ``private_key_id`` inside service-account JSON.
#
# There is deliberately no entropy or keyword heuristic here (see the note on
# :data:`CREDENTIAL_SHAPES` and docs/security/redaction-policy.md): such a rule
# cannot tell a credential from a build id. The false-positive gate for this
# section was measured on real session transcripts before it shipped (PR body).

#: Labels for hits produced here. Only ``data:`` (base64) values become hits a
#: session may REGISTER for exact-value masking; a ``stringData`` value is plain
#: text (``production``, ``info``) and registering it would mask that word in
#: every later result, so it is masked in place and never promoted. Of the
#: three, only :data:`GCP_KEY_ID_LABEL` joins :data:`_ARGUMENT_EVIDENCE_LABELS`:
#: the structure rules do not run on arguments at all (see
#: :func:`_scrub_all_with_hits`), and an encoded credential is judged there by
#: the decoded text's own labels.
K8S_SECRET_DATA_LABEL = "k8s-secret-data"
ENCODED_CREDENTIAL_LABEL = "encoded-credential"
GCP_KEY_ID_LABEL = "gcp-service-account-key-id"

#: How deep an encoded token may nest inside another (a docker config's ``auth``
#: is base64 inside a Secret's base64 ``.dockerconfigjson``: two levels). A
#: third level has no real-world spelling we know of and only costs time.
_DECODE_MAX_DEPTH = 2
#: Per-call work bounds for the decode pass, so a multi-megabyte result cannot
#: turn the pass into a stall. Sized above the measured maximum: over 1,511,507
#: unique transcript strings from the 200 most recent sessions on the author's
#: machine (2026-11-10), the most base64 candidates in one text was 6,925, so the
#: caps bind only on pathological
#: input — where the pass stops decoding (fails OPEN for that remainder) rather
#: than holding the result path hostage. The Kubernetes rules are not capped.
_DECODE_MAX_CANDIDATES = 20000
_DECODE_MAX_BYTES = 4 * 1024 * 1024
#: A token shorter than this cannot decode to a credential the table recognises
#: (the shortest, ``a://u:pw@h``, is 10 bytes = 16 base64 characters).
_DECODE_MIN_TOKEN = 16

_B64_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{"
    + str(_DECODE_MIN_TOKEN)
    + r",}={0,2}(?![A-Za-z0-9+/_=-])"
)
_HEX_TOKEN_RE = re.compile(r"[0-9A-Fa-f]+")
#: A run of URL characters carrying at least one %xx escape. ``=``, ``&``, ``?``
#: and quotes END a run, so a query parameter's value is one run and its name and
#: the rest of the URL stay readable.
#:
#: Both run patterns start ONLY at a run boundary (the lookbehind) and never
#: backtrack inside a run (possessive quantifiers): without that, a search
#: restarted at every character of a long unbroken run and rescanned it, which
#: measured 8.8 s on one 442,791-character transcript string.
_PCT_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9._~+:/@%-])[A-Za-z0-9._~+:/@-]*+" r"(?:%[0-9A-Fa-f]{2}[A-Za-z0-9._~+:/@-]*+)++"
)
#: A run of JSON string content carrying at least one ``\/`` or ``\uXXXX`` escape.
_JSON_ESCAPED_RUN_RE = re.compile(
    r"(?<![^\s\"'])(?=[^\s\"'\\]*+(?:\\[^/u\s][^\s\"'\\]*+)*+\\(?:/|u[0-9A-Fa-f]{4}))"
    r"(?:[^\s\"'\\]|\\(?:u[0-9A-Fa-f]{4}|[\\/bfnrt]))*+"
)

#: ``private_key_id`` of a service-account key: 40 hex today, bounded loosely.
#: Optional backslashes cover the same JSON carried as an escaped string.
_SA_KEY_ID_RE = re.compile(r'(\\?"private_key_id\\?"[ \t]*:[ \t]*\\?")([0-9A-Fa-f]{16,64})(?=\\?")')
_SA_CONTEXT_MARKERS = ("service_account", "client_email", 'private_key"', 'private_key\\"')


def _printable_text(raw: bytes) -> Optional[str]:
    """``raw`` as text when it IS text; ``None`` for binary (the common case)."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    stripped = decoded.replace("\n", "").replace("\r", "").replace("\t", "")
    if not stripped or not stripped.isprintable():
        return None
    return decoded


#: Base64 of ASCII text starts every 4-character group with a sextet below 32
#: (the group's first byte is < 0x80), i.e. one of these characters. Checking
#: the group leads is a slice and a set test, and it rejects a random digest or
#: an image in a few groups. Measured on a 9,000-line sha256/sha512 listing
#: (18,000 candidates, loaded machine): the whole decode pass took 2.55 s without
#: this check and 0.30 s with it (~140 µs -> ~17 µs per candidate). A credential the
#: table recognises is ASCII, so nothing this pass is for is filtered out.
_B64_ASCII_LEADS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef")
#: Hex of printable ASCII: every byte's high nibble is 2-7.
_HEX_ASCII_LEADS = frozenset("234567")


def _decode_b64_token(token: str) -> Optional[str]:
    if not _B64_ASCII_LEADS.issuperset(token[::4]):
        return None
    body = token.rstrip("=")
    if len(body) % 4 == 1:
        return None  # not a length any base64 encoder emits
    padded = body + "=" * (-len(body) % 4)
    try:
        if "-" in body or "_" in body:
            if "+" in body or "/" in body:
                return None  # mixed alphabets: not base64 of anything
            raw = base64.urlsafe_b64decode(padded)
        else:
            raw = base64.b64decode(padded, validate=True)
    except ValueError:
        return None
    return _printable_text(raw)


def _decode_hex_token(token: str) -> Optional[str]:
    if len(token) < 2 * 10 or len(token) % 2 or not _HEX_ASCII_LEADS.issuperset(token[::2]):
        return None
    if not _HEX_TOKEN_RE.fullmatch(token):
        return None
    try:
        return _printable_text(bytes.fromhex(token))
    except ValueError:  # pragma: no cover - fullmatch above guarantees hex
        return None


def _decode_json_run(run: str) -> Optional[str]:
    try:
        decoded = json.loads('"' + run + '"')
    except ValueError:
        return None
    return decoded if isinstance(decoded, str) else None


class _DecodeBudget:
    """The per-call bound on the decode pass (see :data:`_DECODE_MAX_CANDIDATES`)."""

    __slots__ = ("candidates", "bytes")

    def __init__(self) -> None:
        self.candidates = _DECODE_MAX_CANDIDATES
        self.bytes = _DECODE_MAX_BYTES

    def take(self, size: int) -> bool:
        if self.candidates <= 0 or self.bytes < size:
            return False
        self.candidates -= 1
        self.bytes -= size
        return True


def _decoded_carries_credential(
    decoded: str,
    reject: "Callable[[str, str, Match[str]], bool] | None",
    depth: int,
    budget: _DecodeBudget,
) -> bool:
    """Whether the full pass MASKS something in ``decoded`` — i.e. it holds a credential.

    Counted in markers rather than read as "the text changed": the table also
    normalises an already-masked spelling (closing a partial ``[redacted``), and a
    hex-encoded snippet of code that merely CONTAINS the marker was masked whole
    on that difference in the false-positive measurement (session da52de3240bb).
    """
    scrubbed, _ = _scrub_all_with_hits(decoded, reject, depth + 1, budget)
    return scrubbed.count(REDACTION_MARKER) > decoded.count(REDACTION_MARKER)


def _scrub_encoded_credentials(
    text: str,
    hits: list[ShapeHit],
    reject: "Callable[[str, str, Match[str]], bool] | None",
    depth: int,
    budget: _DecodeBudget,
) -> str:
    """Mask a base64/hex/%xx/JSON-escaped token whose DECODING carries a credential.

    The WHOLE token goes: an encoding has no readable "user" or "host" part to
    keep, and a half-masked base64 token decodes to a half-masked credential.
    A %xx / JSON-escaped run whose RAW spelling the table already masks is left to
    the table, which keeps a DSN's user and host readable; this pass only takes
    what the table could not see.
    """
    if depth >= _DECODE_MAX_DEPTH:
        return text

    def _replace(
        pattern: Pattern[str], decode: "Callable[[str], Optional[str]]", raw_check: bool
    ) -> None:
        nonlocal text
        pieces: list[str] = []
        cursor = 0
        for match in pattern.finditer(text):
            token = match.group(0)
            if not budget.take(len(token)):
                break
            decoded = decode(token)
            if decoded is None or decoded == token:
                continue
            if not _decoded_carries_credential(decoded, reject, depth, budget):
                continue
            if raw_check and _scrub_table_with_hits(token, reject)[0] != token:
                continue  # the table masks this spelling itself, more precisely
            pieces.append(text[cursor : match.start()])
            pieces.append(REDACTION_MARKER)
            cursor = match.end()
            hits.append(ShapeHit(ENCODED_CREDENTIAL_LABEL, token, window=token))
        if pieces:
            pieces.append(text[cursor:])
            text = "".join(pieces)

    def _b64_or_hex(token: str) -> Optional[str]:
        return _decode_b64_token(token) or _decode_hex_token(token)

    _replace(_B64_TOKEN_RE, _b64_or_hex, raw_check=False)
    if "%" in text:
        _replace(_PCT_RUN_RE, urllib.parse.unquote, raw_check=True)
    if "\\/" in text or "\\u" in text:
        _replace(_JSON_ESCAPED_RUN_RE, _decode_json_run, raw_check=True)
    return text


#: A JSON string token on one line; the escaped-JSON pass below reads only the
#: ones carrying ``\\"`` (JSON inside a JSON string).
_JSON_STRING_TOKEN_RE = re.compile(r'"(?:[^"\\\n]|\\.)*+"')


def _scrub_escaped_json_strings(
    text: str,
    hits: list[ShapeHit],
    reject: "Callable[[str, str, Match[str]], bool] | None",
    depth: int,
    budget: _DecodeBudget,
) -> str:
    """Run the whole pass INSIDE a JSON string that itself holds JSON (QA round 1, Q5).

    ``aws secretsmanager get-secret-value`` prints ``"SecretString":
    "{\\"password\\":\\"…\\"}"``: the key-name rules match ``"password": "…"``,
    and in the escaped spelling every quote is ``\\"``, so nothing matched. The
    string is decoded, the EXISTING rules run on it (no new keywords), and only
    a string they mask is re-encoded — every other token keeps its bytes.
    """
    if depth >= _DECODE_MAX_DEPTH or '\\"' not in text:
        return text
    pieces: list[str] = []
    cursor = 0
    for match in _JSON_STRING_TOKEN_RE.finditer(text):
        token = match.group(0)
        # Only a string that IS JSON (``{…}``/``[…]``). A shell command or code
        # inside a tool call's raw arguments also carries ``\\"``, and the
        # measurement found 428 such strings the rules would newly rewrite —
        # ``-u "$USER:$PASS"`` references, prose — none a credential. Checked
        # on the raw token, before the budget, so those strings cost nothing.
        if '\\"' not in token or token[1:-1].lstrip()[:1] not in ("{", "["):
            continue
        if not budget.take(len(token)):
            break
        inner = _decode_json_run(token[1:-1])
        if inner is None:
            continue
        scrubbed, found = _scrub_all_with_hits(inner, reject, depth + 1, budget)
        if scrubbed.count(REDACTION_MARKER) <= inner.count(REDACTION_MARKER):
            continue
        pieces.append(text[cursor : match.start()])
        pieces.append(json.dumps(scrubbed, ensure_ascii=False))
        cursor = match.end()
        hits.extend(found)
    if not pieces:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _scrub_service_account_key_id(text: str, hits: list[ShapeHit]) -> str:
    """Mask ``private_key_id`` in service-account JSON; keep ``client_email``/``project_id``.

    The PEM ``private_key`` was already masked by the table; the id beside it is
    the handle that names WHICH key leaked to anyone holding the project, so it is
    masked too. ``client_email`` and ``project_id`` are identifiers the agent
    needs and stay (operator: identifiers are never redacted).
    """
    if "private_key_id" not in text or not any(m in text for m in _SA_CONTEXT_MARKERS):
        return text

    def _mask(match: Match[str]) -> str:
        hits.append(ShapeHit(GCP_KEY_ID_LABEL, match.group(2), window=match.group(0)))
        return match.group(1) + REDACTION_MARKER

    return _SA_KEY_ID_RE.sub(_mask, text)


# --- Kubernetes Secret objects ---------------------------------------------------
#
# Both rules below produce SPANS rather than a rewritten text, so the live
# stream can run them over already-released text plus the new release and apply
# only what lands in the new part (:func:`scrub_credential_structures_in_context`,
# round-1 review R1/Q3): a Secret's ``kind`` line and its ``data:`` block often
# arrive in different reads, and a rule that needs both in one string missed
# every key order but kubectl's.

_K8S_DATA_KEYS = frozenset({"data", "stringData"})
#: The ``read`` tool's line-number gutter (``  9| ``), right-aligned to ONE width
#: per result. A Secret manifest read as a file carries it on every line, and the
#: YAML rule used to see `` 9| stringData:`` as no key at all (QA round 1, Q4).
#: Each line is read after its gutter; the width is constant within a result,
#: so indentation still compares as in the file.
_READ_GUTTER_RE = re.compile(r"[ ]*+[0-9]++\| ")
_K8S_YAML_KIND_SECRET_RE = re.compile(
    r"^(?:[ ]*+[0-9]++\| )?[ \t]*+(?:-[ \t]++)?kind:[ \t]*+[\"']?Secret[\"']?[ \t]*+$",
    re.MULTILINE,
)
_K8S_JSON_KIND_SECRET_RE = re.compile(r'\\?"kind\\?"\s*:\s*\\?"Secret\\?"')
#: One YAML mapping line (after any gutter): indent, optional list-item dash,
#: key, optional value. Every quantifier is possessive: the lazy key and value
#: of the first version backtracked over a whitespace run at every position,
#: and one 200,000-space line under ``kind: Secret`` did not finish in 118 s
#: (round-1 review, R3). The key cannot contain ``:``, so possessive is exact.
_YAML_KEY_LINE_RE = re.compile(
    r"(?P<indent>[ \t]*+)(?P<dash>-[ \t]++)?(?P<key>[^\s:#\"'][^:]*+|\"[^\"]*+\"|'[^']*+')"
    r"[ \t]*+:(?:[ \t]++(?P<value>.*+))?$"
)
_YAML_BLOCK_SCALAR_RE = re.compile(r"^[|>][+-]?[0-9]?$")
_JSON_TOKEN_RE = re.compile(r'"(?:[^"\\\n]|\\.)*"|[{}\[\]:,]')
#: A whole-value environment/command reference (``${SENTRY_DSN}``, ``$(cat f)``).
_WHOLE_REFERENCE_RE = re.compile(r"\$\{[^}\s]*\}|\$\([^)\n]*\)")

#: ``(start, end, replacement, hits)``: one rewrite of the text a rule scanned,
#: with the hits that rewrite is evidence for — reported only if it is applied.
_Span = tuple[int, int, str, list[ShapeHit]]


class _YamlKey(NamedTuple):
    indent: int  # after the gutter
    column: int  # the key's own column (indent + list dash)
    key: str
    value: str  # trailing blanks dropped
    value_start: int  # offset of ``value`` in the line, gutter included


def _gutter_width(line: str) -> int:
    match = _READ_GUTTER_RE.match(line)
    return match.end() if match is not None else 0


def _yaml_content(line: str) -> str:
    """``line`` without its read gutter and line terminator."""
    body = line.rstrip("\r\n")
    return body[_gutter_width(body) :]


def _yaml_key(line: str) -> Optional[_YamlKey]:
    """The YAML key on ``line`` (gutter tolerated), else ``None``."""
    body = line.rstrip("\r\n")
    match = _YAML_KEY_LINE_RE.match(body, _gutter_width(body))
    if match is None:
        return None
    indent = len(match.group("indent"))
    raw_value = match.group("value") or ""
    value = raw_value.rstrip(" \t")
    return _YamlKey(
        indent,
        indent + len(match.group("dash") or ""),
        match.group("key").strip("\"'"),
        value,
        match.start("value") if match.group("value") is not None else len(body),
    )


def _line_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _is_template_value(value: str) -> bool:
    """A Helm/Go template or a shell/env reference, not a value (round-1 review, R2).

    A chart's ``templates/secret.yaml`` spells its data as ``{{ .Values.x | b64enc }}``;
    masking that showed an agent ``[redacted]`` where the code is, and an ``edit``
    built from the read could not match or wrote the marker back into the chart.
    """
    bare = value.strip().strip("\"'")
    return "{{" in bare or _WHOLE_REFERENCE_RE.fullmatch(bare) is not None


def _yaml_mapping_is_secret(
    contents: list[str], parsed: list[Optional[_YamlKey]], header: int, column: int
) -> bool:
    """Whether the mapping that owns line ``header`` (keys at ``column``) has ``kind: Secret``.

    BOUNDED TO THAT ONE OBJECT (QA round 1, Q1/Q2). The first version walked
    along the column until a ``---`` or a parent, so in ``cat cm.yaml secret.yaml``
    (no separator) the Secret's ``kind`` claimed the ConfigMap's ``data:`` and
    masked its package names and image ids; and it re-walked the whole run once
    per header, which made 2,000 concatenated ConfigMaps take over 600 s. An
    object ends at its ``apiVersion`` line (every manifest and every kubectl
    order prints it first) or at a key repeated at the same column (a second
    object with no separator), so each scan covers its own object only and the
    whole rule is linear in the text.
    """

    def _is_secret_kind(entry: _YamlKey) -> bool:
        return entry.value.strip("\"'") == "Secret"

    first = parsed[header]
    seen = {first.key} if first is not None else set()
    # The header line itself may open the item (``- data:``): then upward is a
    # previous item and must not be read.
    if first is not None and first.indent < first.column:
        upward: range = range(0)
    else:
        upward = range(header - 1, -1, -1)
    for index in upward:
        content = contents[index]
        if not content.strip() or content.lstrip().startswith("#"):
            continue
        if content.startswith("---"):
            break
        entry = parsed[index]
        if entry is None:
            if _line_indent(content) < column:
                break
            continue
        if entry.column == column:
            if entry.key == "kind":
                return _is_secret_kind(entry)
            if entry.key in seen:
                break  # the previous object, concatenated without ``---``
            seen.add(entry.key)
            if entry.key == "apiVersion" or entry.indent < column:
                break  # this object's first line, or the ``- key:`` that opens the item
            continue
        if entry.indent < column:
            break  # a parent
    for index in range(header + 1, len(contents)):
        content = contents[index]
        if not content.strip() or content.lstrip().startswith("#"):
            continue
        if content.startswith("---"):
            break
        if _line_indent(content) > column:
            continue
        entry = parsed[index]
        if entry is None or entry.column != column or entry.indent < column:
            break  # a parent, a new list item, or not a mapping line
        if entry.key == "kind":
            return _is_secret_kind(entry)
        if entry.key in seen or entry.key == "apiVersion":
            break  # the next object
        seen.add(entry.key)
    return False


def _k8s_secret_yaml_spans(text: str) -> list[_Span]:
    """Spans masking ``data``/``stringData`` values of every YAML ``kind: Secret`` object."""
    if not _K8S_YAML_KIND_SECRET_RE.search(text):
        return []
    lines = text.splitlines(keepends=True)
    contents = [_yaml_content(line) for line in lines]
    parsed = [_yaml_key(line) for line in lines]
    offsets: list[int] = []
    position = 0
    for line in lines:
        offsets.append(position)
        position += len(line)
    spans: list[_Span] = []
    for header, entry in enumerate(parsed):
        if entry is None or entry.key not in _K8S_DATA_KEYS or entry.value:
            continue
        column = entry.column
        if not _yaml_mapping_is_secret(contents, parsed, header, column):
            continue
        child_column: Optional[int] = None
        for index in range(header + 1, len(lines)):
            content = contents[index]
            if not content.strip():
                continue
            indent = _line_indent(content)
            if indent <= column:
                break
            child = parsed[index]
            if child_column is None:
                child_column = indent
            if indent == child_column and child is not None:
                value = child.value
                if (
                    value
                    and not _YAML_BLOCK_SCALAR_RE.match(value)
                    and value != REDACTION_MARKER
                    and not _is_template_value(value)
                ):
                    start = offsets[index] + child.value_start
                    found = (
                        [ShapeHit(K8S_SECRET_DATA_LABEL, value.strip("\"'"), window=value)]
                        if entry.key == "data"
                        else []
                    )
                    spans.append((start, start + len(value), REDACTION_MARKER, found))
            elif indent > child_column:
                # Continuation of a block scalar (``key: |``) or a folded value:
                # the value's own text, so the whole line goes.
                stripped = content.strip()
                if stripped != REDACTION_MARKER and "{{" not in stripped:
                    body = lines[index].rstrip("\r\n")
                    start = offsets[index] + len(body) - len(content.lstrip(" \t"))
                    end = offsets[index] + len(body.rstrip(" \t"))
                    spans.append((start, end, REDACTION_MARKER, []))
    return spans


def _k8s_secret_json_spans(text: str) -> list[_Span]:
    """Spans masking ``data``/``stringData`` string values of every JSON ``"kind": "Secret"``.

    A small token walk rather than :func:`json.loads`: tool output wraps the JSON in
    other text (a ``List``, a log prefix, a YAML ``last-applied-configuration``
    annotation), and the rewrite must keep every other byte as it was. A JSON
    STRING that itself carries an escaped Secret (``-o json``'s annotation) is
    decoded, walked and re-encoded.

    An object still OPEN when the text ends is judged on what it has shown: the
    live stream releases a Secret's ``data`` and ``kind`` before its closing
    brace (the hold waits for ``kind``, not for the end), so frames are settled
    at the end of the scan as well as on pop.
    """
    if not _K8S_JSON_KIND_SECRET_RE.search(text):
        return []
    replacements: list[_Span] = []
    # frame: [type, key, expecting_value, is_secret, value_spans, is_data_block]
    stack: list[list[Any]] = []

    def _settle(frame: list[Any], parent: Optional[list[Any]]) -> None:
        if frame[0] != "o":
            return
        if frame[5] and parent is not None:
            parent[4].extend(frame[4])
        elif frame[3]:
            replacements.extend(frame[4])

    for match in _JSON_TOKEN_RE.finditer(text):
        token = match.group(0)
        top = stack[-1] if stack else None
        if token == "{":
            # The data block's KEY (``data``/``stringData``), or "" for any other object.
            is_data = (
                top[1]
                if top is not None and top[0] == "o" and top[2] and top[1] in _K8S_DATA_KEYS
                else ""
            )
            stack.append(["o", None, False, False, [], is_data])
        elif token == "[":
            stack.append(["a", None, False, False, [], ""])
        elif token in "}]":
            if not stack:
                continue
            frame = stack.pop()
            parent = stack[-1] if stack else None
            _settle(frame, parent)
            if parent is not None and parent[0] == "o":
                parent[2] = False
        elif token == ":":
            if top is not None and top[0] == "o":
                top[2] = True
        elif token == ",":
            if top is not None and top[0] == "o":
                top[2] = False
        else:  # a string
            if top is not None and top[0] == "o" and not top[2]:
                top[1] = token[1:-1]
                continue
            if top is not None and top[0] == "o" and top[5]:
                value = token[1:-1]
                if value and value != REDACTION_MARKER and not _is_template_value(value):
                    found = (
                        [ShapeHit(K8S_SECRET_DATA_LABEL, value, window=value)]
                        if top[5] == "data"
                        else []
                    )
                    top[4].append((match.start() + 1, match.end() - 1, REDACTION_MARKER, found))
            elif top is not None and top[0] == "o" and top[1] == "kind" and token == '"Secret"':
                top[3] = True
            elif '\\"Secret\\"' in token and "kind" in token:
                inner = _decode_json_run(token[1:-1])
                if inner is not None:
                    inner_hits: list[ShapeHit] = []
                    scrubbed = _apply_spans(inner, _k8s_secret_json_spans(inner), 0, inner_hits)
                    if scrubbed != inner:
                        replacements.append(
                            (
                                match.start(),
                                match.end(),
                                json.dumps(scrubbed, ensure_ascii=False),
                                inner_hits,
                            )
                        )
    while stack:
        frame = stack.pop()
        _settle(frame, stack[-1] if stack else None)
    return replacements


def _apply_spans(text: str, spans: list[_Span], floor: int, hits: list[ShapeHit]) -> str:
    """``text[floor:]`` with every non-overlapping span at or after ``floor`` applied.

    ``floor`` is where the caller's own text begins inside a longer scanned text
    (the live stream's lookbehind): a span before it is already published and
    cannot be rewritten, so it is skipped rather than half-applied.
    """
    if not spans:
        return text[floor:]
    pieces: list[str] = []
    cursor = floor
    for start, end, new, found in sorted(spans, key=lambda span: (span[0], span[1])):
        if start < cursor:
            continue
        pieces.append(text[cursor:start])
        pieces.append(new)
        hits.extend(found)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


# --- Kubernetes Secret printed as a Go map ---------------------------------------
#
# WHY (2026-11 post-mortem, the literal incident output): ``kubectl get secret X
# -o go-template='{{index .data "K" | base64decode}}'`` on a missing key fails
# with ``raw data was: {JSON}`` (masked by the JSON rule) and then ``object given
# to template engine was: map[apiVersion:v1 data:map[K1:<b64> K2:<b64>] kind:Secret
# metadata:map[…]]`` — Go's ``fmt`` rendering of the object, which no JSON/YAML
# rule reads. Keys are sorted, so ``kind:Secret`` comes AFTER ``data:``; entries
# are space-separated ``key:value``. Only a ``data:map[``/``stringData:map[``
# whose OWN enclosing map says ``kind:Secret`` is masked (values only, keys kept):
# a ConfigMap's ``data:map[`` is left alone.

_GOMAP_DATA_RE = re.compile(r"(?<![\w.-])(data|stringData):map\[")
_GOMAP_ENTRY_RE = re.compile(r"(?:(?<=\[)|(?<= ))([A-Za-z0-9_.-]+):")


#: One token stream per line: brackets, and a ``kind:Secret`` entry (preceded
#: by a space or its map's ``[``, followed by a space or its map's ``]``).
_GOMAP_TOKEN_RE = re.compile(r"[\[\]]|(?<=[ \[])kind:Secret(?=[ \]])")


def _gomap_line_brackets(
    text: str, start: int, end: int
) -> tuple[dict[int, int], dict[int, int], set[int]]:
    """Bracket structure of the line ``text[start:end]`` in ONE pass.

    Returns ``(close_of, parent_of, secret)``: the ``]`` pairing each ``[``
    (unclosed ones are absent), the ``[`` directly enclosing each ``[``, and
    the ``[`` offsets whose OWN level holds ``kind:Secret``.

    WHY one stack pass (round-3 review R3-1): the first cut walked forward to
    the close and back to the owner for every ``data:map[`` and re-walked the
    owner for ``kind:Secret`` per sibling, so crafted input such as
    ``map[kind:Secret `` + ``data:map[a:b] ``*n took 18 s at 54 KB and an
    unclosed ``data:map[ ``*n never finished at 200 KB — on the path of every
    tool result. Pairing once makes every lookup O(1); a stray ``]`` with
    nothing open is ignored, as the backward walk ignored it.
    """
    close_of: dict[int, int] = {}
    parent_of: dict[int, int] = {}
    secret: set[int] = set()
    stack: list[int] = []
    for token in _GOMAP_TOKEN_RE.finditer(text, start, end):
        char = token.group(0)
        if char == "[":
            if stack:
                parent_of[token.start()] = stack[-1]
            stack.append(token.start())
        elif char == "]":
            if stack:
                close_of[stack.pop()] = token.start()
        elif stack:
            secret.add(stack[-1])
    return close_of, parent_of, secret


def _k8s_secret_gomap_spans(text: str) -> list[_Span]:
    if "map[" not in text or "kind:Secret" not in text:
        return []
    spans: list[_Span] = []
    # fmt prints a map on one line, so the structure is computed once per line
    # holding a ``data:map[`` and reused by every match on it.
    line_start = line_end = -1
    close_of: dict[int, int] = {}
    parent_of: dict[int, int] = {}
    secret: set[int] = set()
    #: End of the last masked data map: a ``data:map[`` nested inside it is
    #: already covered by that map's values, and re-reading its body per nesting
    #: level would make a crafted ``data:map[kind:Secret data:map[`` chain quadratic.
    covered = -1
    for match in _GOMAP_DATA_RE.finditer(text):
        if match.start() < covered:
            continue
        if match.start() >= line_end:
            line_start = text.rfind("\n", 0, match.start()) + 1
            line_end = text.find("\n", match.start())
            if line_end < 0:
                line_end = len(text)
            close_of, parent_of, secret = _gomap_line_brackets(text, line_start, line_end)
        body = match.end()
        close = close_of.get(body - 1, -1)
        owner_bracket = parent_of.get(body - 1, -1)
        if close < 0 or owner_bracket < 0 or not text.endswith("map", 0, owner_bracket):
            continue
        if owner_bracket not in close_of or owner_bracket not in secret:
            continue
        covered = close
        keys = list(_GOMAP_ENTRY_RE.finditer(text, body, close))
        for index, key in enumerate(keys):
            value_end = keys[index + 1].start() - 1 if index + 1 < len(keys) else close
            value = text[key.end() : value_end]
            if value and value != REDACTION_MARKER:
                found = (
                    [ShapeHit(K8S_SECRET_DATA_LABEL, value, window=value)]
                    if match.group(1) == "data"
                    else []
                )
                spans.append((key.end(), value_end, REDACTION_MARKER, found))
    return spans


def _scrub_k8s_secret_gomap(text: str, hits: list[ShapeHit]) -> str:
    return _apply_spans(text, _k8s_secret_gomap_spans(text), 0, hits)


def _scrub_k8s_secret_yaml(text: str, hits: list[ShapeHit]) -> str:
    return _apply_spans(text, _k8s_secret_yaml_spans(text), 0, hits)


def _scrub_k8s_secret_json(text: str, hits: list[ShapeHit]) -> str:
    return _apply_spans(text, _k8s_secret_json_spans(text), 0, hits)


def scrub_credential_structures_in_context(context: str, text: str) -> tuple[str, list[ShapeHit]]:
    """Mask Secret ``data`` in ``text``, reading ``context`` (released earlier) as lookbehind.

    The live stream's half of the structure rules (round-1 review R1, QA Q3).
    A manifest prints ``kind: Secret`` long before ``data:``; ``-o json`` prints
    the object's opening brace in an earlier read than its ``"data"``. Scanning
    ``context + text`` lets the rule see the owning object, and only spans
    inside ``text`` are applied — the context is already on screen.
    """
    if not text or ("Secret" not in text and "Secret" not in context):
        return text, []
    combined = context + text
    spans = (
        _k8s_secret_json_spans(combined)
        + _k8s_secret_yaml_spans(combined)
        + _k8s_secret_gomap_spans(combined)
    )
    hits: list[ShapeHit] = []
    return _apply_spans(combined, spans, len(context), hits), hits


# --- Terraform plan JSON ---------------------------------------------------------
#
# WHY (2026-11, second incident): an agent read Terraform Cloud's
# ``/api/v2/plans/<id>/json-output`` — the full ``terraform show -json`` plan,
# where values the configuration marks ``sensitive`` are printed in clear (the
# ``json-output-redacted`` endpoint nulls them). The plan DECLARES which values
# are sensitive (``before_sensitive``/``after_sensitive``, ``sensitive_values``,
# a variable's ``sensitive: true``), so this masks exactly those paths and
# nothing else: keys, resource addresses, types and names stay readable, and
# every other value is left to the ordinary rules. A text that does not parse as
# one whole plan object (truncated, partial) is not guessed at — the plaintext
# rules still run over it.

#: Larger texts are not parsed (memory and time); the plaintext rules still run.
_TF_PLAN_MAX_CHARS = 32 * 1024 * 1024
_TF_PLAN_ANCHORS = ('"resource_changes"', '"planned_values"', '"prior_state"', '"variables"')
_TF_PLAN_MARKERS = ('"after_sensitive"', '"before_sensitive"', '"sensitive_values"', '"sensitive"')


def _tf_mask(value: Any, mask: Any) -> tuple[Any, bool]:
    """``value`` with every leaf ``mask`` marks ``true`` replaced by the marker.

    ``mask`` mirrors ``value``'s shape (Terraform's sensitivity encoding): ``true``
    masks the whole subtree, an object or list recurses, anything else keeps it.
    A ``null`` value stays ``null`` — there is nothing to hide, and the marker
    would claim there was.
    """
    if mask is True:
        if value is None:
            return value, False
        return REDACTION_MARKER, True
    if isinstance(mask, dict) and isinstance(value, dict):
        changed = False
        out = dict(value)
        for key, sub in mask.items():
            if key in out:
                out[key], did = _tf_mask(out[key], sub)
                changed = changed or did
        return out, changed
    if isinstance(mask, list) and isinstance(value, list):
        changed = False
        out_list = list(value)
        for index, sub in enumerate(mask[: len(out_list)]):
            out_list[index], did = _tf_mask(out_list[index], sub)
            changed = changed or did
        return out_list, changed
    return value, False


def _tf_mask_change(change: Any) -> bool:
    if not isinstance(change, dict):
        return False
    changed = False
    for side in ("before", "after"):
        if side in change:
            change[side], did = _tf_mask(change[side], change.get(side + "_sensitive"))
            changed = changed or did
    return changed


def _tf_mask_module(module: Any) -> bool:
    """``planned_values``/``prior_state.values`` modules: ``values`` by ``sensitive_values``."""
    if not isinstance(module, dict):
        return False
    changed = False
    for resource in module.get("resources") or ():
        if isinstance(resource, dict) and "values" in resource:
            resource["values"], did = _tf_mask(resource["values"], resource.get("sensitive_values"))
            changed = changed or did
    for child in module.get("child_modules") or ():
        changed = _tf_mask_module(child) or changed
    return changed


def _tf_mask_outputs(outputs: Any) -> bool:
    changed = False
    if isinstance(outputs, dict):
        for output in outputs.values():
            if isinstance(output, dict) and output.get("sensitive") is True:
                if output.get("value") is not None:
                    output["value"] = REDACTION_MARKER
                    changed = True
    return changed


def _tf_mask_plan(plan: dict[str, Any]) -> bool:
    changed = False
    for key in ("resource_changes", "resource_drift"):
        for entry in plan.get(key) or ():
            if isinstance(entry, dict):
                changed = _tf_mask_change(entry.get("change")) or changed
    output_changes = plan.get("output_changes")
    if isinstance(output_changes, dict):
        for change in output_changes.values():
            changed = _tf_mask_change(change) or changed
    planned = plan.get("planned_values")
    if isinstance(planned, dict):
        changed = _tf_mask_module(planned.get("root_module")) or changed
        changed = _tf_mask_outputs(planned.get("outputs")) or changed
    prior = plan.get("prior_state")
    if isinstance(prior, dict) and isinstance(prior.get("values"), dict):
        changed = _tf_mask_module(prior["values"].get("root_module")) or changed
        changed = _tf_mask_outputs(prior["values"].get("outputs")) or changed
    # Input variables carry no sensitivity of their own in the plan: the
    # configuration's declaration (``sensitive = true``) is where it lives.
    variables = plan.get("variables")
    configuration = plan.get("configuration")
    root = configuration.get("root_module") if isinstance(configuration, dict) else None
    declared = root.get("variables") if isinstance(root, dict) else None
    if isinstance(variables, dict) and isinstance(declared, dict):
        for name, declaration in declared.items():
            entry = variables.get(name)
            if (
                isinstance(declaration, dict)
                and declaration.get("sensitive") is True
                and isinstance(entry, dict)
                and entry.get("value") is not None
            ):
                entry["value"] = REDACTION_MARKER
                changed = True
    # A variable set marked sensitive in HCP Terraform is NOT declared sensitive
    # in the configuration, so the plan prints it in clear with no marker at all
    # (2026-11-09 exposure: ``AWS_ACCESS_KEY``/``AWS_SECRET_KEY`` in a saved plan
    # JSON). The variable's NAME is the one signal left, judged by the same
    # ``is_credential_name`` every other surface uses: no new keyword list, and
    # ``region``/``bucket`` stay readable.
    if isinstance(variables, dict):
        for name, entry in variables.items():
            if (
                isinstance(name, str)
                and isinstance(entry, dict)
                and entry.get("value") not in (None, "", REDACTION_MARKER)
                and is_credential_name(name)
            ):
                entry["value"] = REDACTION_MARKER
                changed = True
    return changed


_JSON_INDENT_RE = re.compile(r"\n([ \t]+)\S")


def _render_like(plan: dict[str, Any], original: str) -> str:
    """``plan`` re-serialised in ``original``'s layout (round-1 review, N2).

    The plan is masked as parsed data, so it has to be re-rendered; matching the
    original's indent (jq's 2, a 4-space ``json.tool``, tabs) and its compact
    separators (``terraform show -json`` prints no spaces) keeps the rewrite to
    the masked values plus whatever whitespace :func:`json.dumps` normalises
    INSIDE a line (key order and string escapes are preserved, ``ensure_ascii``
    is off). A byte-exact in-place rewrite would need a span-tracking JSON
    parser for a rule that fires a few times a month.
    """
    if "\n" not in original:
        compact = '": ' not in original and ", " not in original
        return json.dumps(plan, ensure_ascii=False, separators=(",", ":") if compact else None)
    match = _JSON_INDENT_RE.search(original)
    indent: Union[int, str] = 2
    if match is not None:
        unit = match.group(1)
        indent = unit if "\t" in unit else len(unit)
    return json.dumps(plan, ensure_ascii=False, indent=indent)


def _scrub_terraform_plan_json(text: str) -> str:
    """Mask the values a Terraform plan JSON marks sensitive; see the section note.

    A plan read through the ``read`` tool carries its line-number gutter on
    every line, which no JSON parser accepts, so a pretty plan read as a file
    was never masked (2026-11-09 exposure). The gutter is stripped for the
    parse and put back on the same lines afterwards — the same tolerance the
    Secret YAML rule has (round-1 QA Q4).
    """
    if len(text) > _TF_PLAN_MAX_CHARS or not any(a in text for a in _TF_PLAN_ANCHORS):
        return text
    # ``"variables"`` counts as a marker: a credential-named variable needs no
    # sensitivity marker to be masked (see ``_tf_mask_plan``).
    if not any(m in text for m in _TF_PLAN_MARKERS) and '"variables"' not in text:
        return text
    if "| " in text and _READ_GUTTER_RE.match(text, text.find("\n") + 1):
        guttered = _scrub_guttered_plan(text)
        if guttered is not None:
            return guttered
    return _scrub_plain_terraform_plan_json(text)


def _scrub_guttered_plan(text: str) -> Optional[str]:
    """The plan rule over ``read``-gutter lines, gutters restored; ``None`` if unchanged."""
    lines = text.splitlines(keepends=True)
    gutters = [line[: _gutter_width(line)] for line in lines]
    if sum(1 for gutter in gutters if gutter) < 2:
        return None
    stripped_lines = [line[len(gutter) :] for line, gutter in zip(lines, gutters)]
    stripped = "".join(stripped_lines)
    masked = _scrub_plain_terraform_plan_json(stripped)
    if masked == stripped:
        return None
    new_lines = masked.splitlines(keepends=True)
    # Same line count: the mask rewrote lines in place, so the zip IS the
    # alignment and the line diff below would only spend its budget proving it
    # (PR #3789 review R5).
    if len(new_lines) == len(lines):
        return "".join(gutter + line for gutter, line in zip(gutters, new_lines))
    blocks = _changed_line_blocks(stripped_lines, new_lines)
    if blocks is not None:
        laid = _lay_blocks(lines, new_lines, blocks)
        return "".join(gutter + line for gutter, line in zip(gutters, laid))
    # Fallback past the diff budget (see ``_DIFF_MAX_EDITS``). The re-render
    # changed the line count (a masked multi-line value collapses to one
    # marker; a source-inline array expands). Every line keeps its ORIGINAL
    # gutter and the output keeps the original line count (round-3 review
    # R3-3). Unchanged lines are aligned from both ends; the changed middle is
    # laid onto the original middle's slots — padded with empty lines when it
    # shrank, its overflow joined onto the last slot when it grew.
    lead = 0
    limit = min(len(new_lines), len(lines))
    while lead < limit and new_lines[lead] == stripped_lines[lead]:
        lead += 1
    tail = 0
    while (
        tail < limit - lead
        and new_lines[len(new_lines) - 1 - tail] == stripped_lines[len(lines) - 1 - tail]
    ):
        tail += 1
    middle = new_lines[lead : len(new_lines) - tail]
    slots = len(lines) - tail - lead
    if slots <= 0:
        return None  # nothing to lay the change onto; leave it to the plain rules
    middle = [line.rstrip("\r\n") for line in middle]
    if len(middle) > slots:
        middle = middle[: slots - 1] + [" ".join(line.strip() for line in middle[slots - 1 :])]
    else:
        middle = middle + [""] * (slots - len(middle))
    # Each slot keeps its original line ending (the last line may have none).
    middle = [
        line + lines[lead + index][len(lines[lead + index].rstrip("\r\n")) :]
        for index, line in enumerate(middle)
    ]
    laid = new_lines[:lead] + middle + new_lines[len(new_lines) - tail :]
    return "".join(gutter + line for gutter, line in zip(gutters, laid))


#: Edit budget for :func:`_changed_line_blocks`. Masking a plan changes only the
#: lines of its masked values (a 3-line list collapsing to one marker line is 4
#: edits), so a real plan read sits far below this; past it the cost (O(D²)
#: steps, D² trace entries) is not worth paying and the coarser two-ended
#: alignment above is used instead — the behaviour before this budget existed.
_DIFF_MAX_EDITS = 1000


def _changed_line_blocks(
    old: list[str], new: list[str]
) -> Optional[list[tuple[int, int, int, int]]]:
    """The non-equal ``(i1, i2, j1, j2)`` blocks between two line lists, or ``None``.

    WHY (PR #3756 QA Q11): the two-ended alignment treated EVERYTHING between the
    first and last changed line as one block, so with two masked multi-line
    values the unchanged lines between them slid up by the first block's shrink
    and a range ``read`` or a line-numbered ``edit`` landed on the wrong line.
    Each block is laid onto its OWN original lines here, so every unchanged line
    keeps its original line number. Myers' O((N+M)·D) diff over the middle left
    after trimming the common prefix and suffix; ``None`` past
    :data:`_DIFF_MAX_EDITS`.
    """
    lead = 0
    limit = min(len(old), len(new))
    while lead < limit and old[lead] == new[lead]:
        lead += 1
    tail = 0
    while tail < limit - lead and old[len(old) - 1 - tail] == new[len(new) - 1 - tail]:
        tail += 1
    a, b = old[lead : len(old) - tail], new[lead : len(new) - tail]
    n, m = len(a), len(b)
    if n + m == 0:
        return []
    span = _DIFF_MAX_EDITS + 1
    frontier = [0] * (2 * span + 1)  # furthest x on diagonal k, at index k + span
    trace: list[list[int]] = []
    found = False
    for d in range(_DIFF_MAX_EDITS + 1):
        trace.append(frontier[span - d - 1 : span + d + 2])
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and frontier[span + k - 1] < frontier[span + k + 1]):
                x = frontier[span + k + 1]
            else:
                x = frontier[span + k - 1] + 1
            y = x - k
            while x < n and y < m and a[x] == b[y]:
                x += 1
                y += 1
            frontier[span + k] = x
            if x >= n and y >= m:
                found = True
                break
        if found:
            break
    if not found:
        return None
    # Walk back through the trace collecting the matched (equal) line pairs.
    pairs: list[tuple[int, int]] = []
    x, y = n, m
    for d in range(len(trace) - 1, -1, -1):
        saved = trace[d]  # frontier before step d, diagonals -d-1 .. d+1
        k = x - y
        at = lambda diagonal: saved[diagonal + d + 1]  # noqa: E731 - local index shim
        if k == -d or (k != d and at(k - 1) < at(k + 1)):
            previous_k = k + 1
        else:
            previous_k = k - 1
        previous_x = at(previous_k) if d > 0 else 0
        previous_y = previous_x - previous_k if d > 0 else 0
        while x > previous_x and y > previous_y:
            x -= 1
            y -= 1
            pairs.append((x, y))
        x, y = previous_x, previous_y
    pairs.reverse()
    blocks: list[tuple[int, int, int, int]] = []
    i = j = 0
    for pi, pj in pairs + [(n, m)]:
        if pi > i or pj > j:
            blocks.append((lead + i, lead + pi, lead + j, lead + pj))
        i, j = pi + 1, pj + 1
    return blocks


def _lay_blocks(
    lines: list[str], new_lines: list[str], blocks: list[tuple[int, int, int, int]]
) -> list[str]:
    """``new_lines`` laid onto ``lines``' slots: one output line per original line.

    Equal lines map one-to-one. A changed block takes its own original slots —
    padded with empty lines when it shrank, its overflow joined onto its last
    slot when it grew, and joined onto the line before it when it has no slot at
    all (a pure insertion). Each slot keeps its original line ending.
    """

    def ending(index: int) -> str:
        return lines[index][len(lines[index].rstrip("\r\n")) :]

    laid = list(lines)
    leading = ""  # a pure insertion before line 1, joined onto it at the end
    i = j = 0
    for i1, i2, j1, j2 in blocks + [(len(lines), len(lines), len(new_lines), len(new_lines))]:
        while i < i1:
            laid[i] = new_lines[j].rstrip("\r\n") + ending(i)
            i += 1
            j += 1
        chunk = [line.rstrip("\r\n") for line in new_lines[j1:j2]]
        slots = i2 - i1
        if slots == 0:
            if chunk:
                joined = " ".join(line.strip() for line in chunk)
                if i1 > 0:
                    laid[i1 - 1] = laid[i1 - 1].rstrip("\r\n") + " " + joined + ending(i1 - 1)
                else:
                    leading = joined + " "
        else:
            if len(chunk) > slots:
                chunk = chunk[: slots - 1] + [" ".join(line.strip() for line in chunk[slots - 1 :])]
            else:
                chunk = chunk + [""] * (slots - len(chunk))
            for offset, line in enumerate(chunk):
                laid[i1 + offset] = line + ending(i1 + offset)
        i, j = i2, j2
    if leading and laid:
        laid[0] = leading + laid[0]
    return laid


def _scrub_plain_terraform_plan_json(text: str) -> str:
    start = text.find("{")
    while start >= 0:
        try:
            plan, end = json.JSONDecoder().raw_decode(text, start)
        except (ValueError, RecursionError):
            # RecursionError: a 100k-deep ``[[[…`` next to a plan anchor reached the
            # settled result path as an exception (round-1 review, R4).
            plan, end = None, -1
        if isinstance(plan, dict) and any(
            key in plan for key in ("resource_changes", "planned_values", "prior_state")
        ):
            try:
                masked = _tf_mask_plan(plan)
            except RecursionError:
                masked = False
            if masked:
                # Keep going: ``for ws in …; do terraform show -json …; done``
                # prints several plans, and each is judged on its own (round-3
                # review R3-4 — the first cut returned after the first plan).
                rendered = _render_like(plan, text[start:end])
                text = text[:start] + rendered + text[end:]
                end = start + len(rendered)
        if end > start:
            start = text.find("{", end)  # a whole object that is not a plan: skip it
        else:
            # Not parseable from here (truncated or not JSON): only a LATER
            # top-level ``{`` can start a plan; do not guess at this one.
            next_line = text.find("\n{", start)
            start = next_line + 1 if next_line >= 0 else -1
    return text


# --- a credential NAME held one step away from its VALUE ---------------------------
#
# WHY (2026-11 follow-up to PR #3756): every name-driven rule reads ``NAME = VALUE``
# or ``"NAME": "VALUE"``, so a value whose name sits in a SIBLING field or in the
# PARENT key was published whole:
#
# * ``{"key": "AWS_SECRET_KEY", "value": "<secret>"}`` — HCP Terraform's vars API
#   (``data[].attributes.{key,value}``), GitLab's CI variables API, and every
#   generic key/value array (``{"name": "DB_PASSWORD", "value": …}``, Kubernetes
#   ``env:`` entries in YAML);
# * ``{"AWS_SECRET_KEY": {"value": "<secret>"}}`` — the Terraform-variables shape
#   outside a plan (the plan rule above only reads a whole plan object).
#
# The fix applies the EXISTING judgement (:func:`is_credential_name`, the count
# guard, and the same value proof the assignment rule uses) to that one-step-away
# name, and masks the VALUE only — keys, names and every other field stay
# readable (operator constraint: names are never redacted). Like the plan rule
# the mask is in place and NOT registered: the value proof is the assignment
# rule's, but a value judged through a sibling field has less context than an
# ``=`` binding, and a session-wide registration would multiply any miss.

_INDIRECT_NAME_FIELDS = frozenset({"key", "name"})
_INDIRECT_NAME_SHAPE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]{0,127}")
#: Live-stream lookbehind for this rule (see :func:`scrub_indirect_names_in_context`).
_INDIRECT_CONTEXT_CHARS = 4096
#: How many lines either side of a YAML ``value:`` its sibling name may sit. A COST
#: bound, not a reach: without it a log of ``value: N`` lines at one column walked
#: the whole text per line (20,000 lines: 58 s, measured). The spellings this rule
#: exists for put the name on the adjacent line (k8s ``env``, GitLab/HCP
#: variables: 1 line; with ``variable_type``/``protected`` beside it, 2-4).
_INDIRECT_YAML_WINDOW = 64
_INDIRECT_VALUE_FIELD = "value"
_INDIRECT_JSON_HINT = re.compile(r'"value"\s*:\s*"')


def _indirect_value_is_credential(name: Optional[str], value: str) -> bool:
    """Whether ``value``, named ``name`` one step away, is masked (see the section note)."""
    # The assignment rule's own value floor: below it a value is a word or a
    # flag (``"x"``, ``"true"``), and masking it hides data while protecting nothing.
    if not name or len(value) < _ASSIGNED_VALUE_MIN_CHARS or REDACTION_MARKER in value:
        return False
    # The assignment rule's own value CLASS (``_ASSIGNED_VALUE`` and the quoted
    # group are runs of non-whitespace): a value with a space is prose — a form
    # label (``In Progress Review``), a description (``Please set via env
    # var``), a passphrase example — and ``NAME=<it>`` never masks it. Without
    # this the sibling spelling masked what the direct one keeps (PR #3789
    # review R2).
    if any(char.isspace() for char in value):
        return False
    # The name must be a VARIABLE name: every spelling this rule exists for (HCP
    # and GitLab variables, ``env:`` entries) holds an identifier. A path such as
    # ``opensearch/opensearch-admin-credentials`` names a Secret RESOURCE, and the
    # ``value`` beside it in the FP pass was a sentinel phrase, not a credential.
    if not _INDIRECT_NAME_SHAPE.fullmatch(name):
        return False
    if not is_credential_name(name) or is_count_shaped(name):
        return False
    if _is_template_value(value):
        return False
    # A URL's credential is the DSN/URL rules' (they mask the password and keep
    # user and host readable, and register it); masking the whole URL here would
    # take that back. A chat webhook's URL IS the secret, so it stays this rule's.
    if _URL_LIKE.match(value) and not is_webhook_credential_name(name):
        return False
    return not _value_is_not_a_credential(
        _value_before_an_escape(value), name=name, strong=is_strong_credential_name(name)
    )


def _indirect_name_json_spans(text: str) -> list[_Span]:
    """Spans masking a JSON ``"value"`` string named by its sibling ``key``/``name``
    field or, when it has no such sibling, by its parent object's key.

    The same token walk as :func:`_k8s_secret_json_spans`, for the same reasons:
    the JSON may sit inside other text (a ``read`` gutter, a log prefix) and every
    other byte must stay as it was. Field order is free: a sibling seen after the
    value still names it, because the judgement is made when the object closes.
    """
    if not _INDIRECT_JSON_HINT.search(text):
        return []
    spans: list[_Span] = []
    # frame: [type, key, expecting_value, sibling_name, value_span, parent_key]
    stack: list[list[Any]] = []
    for match in _JSON_TOKEN_RE.finditer(text):
        token = match.group(0)
        top = stack[-1] if stack else None
        if token == "{":
            parent = top[1] if top is not None and top[0] == "o" and top[2] else None
            stack.append(["o", None, False, None, None, parent])
        elif token == "[":
            stack.append(["a", None, False, None, None, None])
        elif token in "}]":
            if not stack:
                continue
            frame = stack.pop()
            if frame[0] == "o" and frame[4] is not None:
                name = frame[3] if frame[3] is not None else frame[5]
                start, end, value = frame[4]
                if _indirect_value_is_credential(name, value):
                    spans.append((start, end, REDACTION_MARKER, []))
            parent_frame = stack[-1] if stack else None
            if parent_frame is not None and parent_frame[0] == "o":
                parent_frame[2] = False
        elif token == ":":
            if top is not None and top[0] == "o":
                top[2] = True
        elif token == ",":
            if top is not None and top[0] == "o":
                top[2] = False
        elif top is not None and top[0] == "o":
            if not top[2]:
                top[1] = token[1:-1]
            elif top[1] in _INDIRECT_NAME_FIELDS:
                top[3] = token[1:-1]
            elif top[1] == _INDIRECT_VALUE_FIELD:
                top[4] = (match.start() + 1, match.end() - 1, token[1:-1])
    return spans


def _yaml_scalar_span(line: str, key: _YamlKey) -> Optional[tuple[int, int]]:
    """``(start, end)`` of a plain or quoted scalar value inside ``line``, else ``None``."""
    raw = key.value
    if not raw or _YAML_BLOCK_SCALAR_RE.match(raw) or raw[0] in "{[&*!|>":
        return None
    start = key.value_start
    if raw[0] in "\"'":
        close = raw.find(raw[0], 1)
        if close <= 1:
            return None
        return start + 1, start + close
    comment = raw.find(" #")
    inner = raw[:comment].rstrip(" \t") if comment >= 0 else raw
    return (start, start + len(inner)) if inner else None


def _indirect_name_yaml_spans(text: str) -> list[_Span]:
    """The YAML spelling: ``- key: NAME`` / ``name: NAME`` beside ``value: V``, or
    ``NAME:`` whose child mapping holds ``value: V`` (read gutter tolerated)."""
    if "value:" not in text:
        return []
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    position = 0
    for line in lines:
        offsets.append(position)
        position += len(line)
    parsed = [_yaml_key(line) if ":" in line else None for line in lines]
    indents = [
        _line_indent(content) if content.strip() and not content.lstrip().startswith("#") else None
        for content in (_yaml_content(line) for line in lines)
    ]
    spans: list[_Span] = []
    for index, key in enumerate(parsed):
        if key is None or key.key != _INDIRECT_VALUE_FIELD or not key.value:
            continue
        column = key.column
        sibling: Optional[str] = None
        parent: Optional[str] = None
        if key.indent == column:  # not itself a list item's first line: look up
            for above in range(index - 1, max(-1, index - 1 - _INDIRECT_YAML_WINDOW), -1):
                indent, other = indents[above], parsed[above]
                if indent is None:
                    continue
                if other is None:
                    if indent < column:
                        break
                    continue
                if other.column > column:
                    continue
                if other.column == column:
                    if other.key == _INDIRECT_VALUE_FIELD:
                        break  # another record's ``value``: one mapping has one
                    if other.key in _INDIRECT_NAME_FIELDS and sibling is None:
                        sibling = other.value.strip("\"'")
                    if other.indent < column:
                        break  # the ``- `` line that opens this list item
                    continue
                if not other.value:
                    parent = other.key
                break
        for below in range(index + 1, min(len(lines), index + 1 + _INDIRECT_YAML_WINDOW)):
            indent, other = indents[below], parsed[below]
            if indent is None:
                continue
            if indent < column:
                break  # the parent's level, or the next ``- `` item
            if other is not None and other.column == column and other.key == _INDIRECT_VALUE_FIELD:
                break  # another record's ``value``
            if (
                other is not None
                and other.indent == column
                and other.key in _INDIRECT_NAME_FIELDS
                and sibling is None
            ):
                sibling = other.value.strip("\"'")
        span = _yaml_scalar_span(lines[index].rstrip("\r\n"), key)
        if span is None:
            continue
        value = lines[index][span[0] : span[1]]
        if _indirect_value_is_credential(sibling if sibling is not None else parent, value):
            base = offsets[index]
            spans.append((base + span[0], base + span[1], REDACTION_MARKER, []))
    return spans


def scrub_indirect_names_in_context(context: str, text: str) -> str:
    """The live stream's half of the indirect-name rule: ``context`` is lookbehind.

    A pipe releases at line boundaries, so ``"key": "DB_PASSWORD",`` can go out in
    one release and its ``"value"`` line in the next; the whole-text rule would then
    see a value with no name beside it and the spill file (written from the
    released stream) kept it, readable through ``read spill://…?q=``. Only spans
    inside ``text`` are applied — the context is already on screen. A name printed
    AFTER its value in a later release is the known residual: the value has left.
    """
    # The name is ONE step away — a sibling field or the parent key, a few lines
    # up — so a short tail of the lookbehind is enough, and it keeps a stream that
    # releases line by line linear (the full 256 KiB lookbehind re-walked per
    # release would be quadratic). Cut back to a line start so YAML indents hold.
    if len(context) > _INDIRECT_CONTEXT_CHARS:
        context = context[-_INDIRECT_CONTEXT_CHARS:]
        newline = context.find("\n")
        context = context[newline + 1 :] if newline >= 0 else ""
    combined = context + text
    spans = _indirect_name_json_spans(combined) + _indirect_name_yaml_spans(combined)
    if not spans:
        return text
    return _apply_spans(combined, spans, len(context), [])


def _scrub_indirect_credential_names(text: str, hits: list[ShapeHit]) -> str:
    spans = _indirect_name_json_spans(text) + _indirect_name_yaml_spans(text)
    return _apply_spans(text, spans, 0, hits) if spans else text


def _scrub_credential_structures(text: str, hits: list[ShapeHit]) -> str:
    # Terraform plan values are masked in place and never registered: a
    # sensitive attribute is often a short ordinary word or number, and
    # promoting it would mask that word in every later result.
    text = _scrub_terraform_plan_json(text)
    text = _scrub_indirect_credential_names(text, hits)
    if "Secret" in text:
        text = _scrub_k8s_secret_json(text, hits)
        text = _scrub_k8s_secret_yaml(text, hits)
        text = _scrub_k8s_secret_gomap(text, hits)
    return _scrub_service_account_key_id(text, hits)


# --- the live stream: holding and lookbehind for the structure rules ------------
#
# WHY (round-1 review R1, QA Q3): the structure rules need the whole object, and
# a pipe releases at every newline. The first version held a ``data:`` block only
# until its next sibling line, which covered kubectl's sorted YAML and nothing
# else: a manifest (``kind`` first, ``data`` last), ``-o json`` split across reads
# (the opening brace went out earlier; the ``},`` closing ``data`` counted as a
# sibling), and any Terraform plan over the 8 KiB cap all painted live — into
# the card, ``jobs`` peek and the checkpoint's ``output_tail``. The guard below
# keeps three things per stream:
#
# * a LOOKBEHIND of already-released text, so a release holding a ``data:``
#   block is judged with its object's ``kind`` and opening brace in view
#   (:func:`scrub_credential_structures_in_context`);
# * a HOLD on a ``data:``/``stringData:`` block until its object's ``kind`` line
#   or the object's end has arrived — only once ``apiVersion`` has appeared,
#   which every Kubernetes object prints and ordinary JSON ``"data"`` rarely does;
# * a HOLD on a Terraform plan object (``{"format_version": …,
#   "terraform_version": …, "variables"``, or ``planned_values``/
#   ``resource_changes``/``prior_state`` third) until its closing brace, so the
#   whole-plan rule sees one parseable plan.
#
# The data hold is bounded by :data:`STRUCTURE_HOLD_LIMIT`. Past it the block is
# WITHHELD — dropped with a one-line notice — rather than released unchecked: a
# value painted live cannot be taken back, and no real Secret is that large (the
# API server caps one at 1 MiB). Output with no ``apiVersion`` and no plan
# opener is released exactly as before.
#
# The PLAN hold is different (round-2 review R2-1, QA Q8), because a plan has no
# size cap and the stream sink IS the settled result: withholding a 6 MiB plan
# left the agent a 164-char notice where base kept a 2 MiB head + 2 MiB tail
# (``_BashOutput``), including for already-redacted plans and for
# ``terraform show -json`` STATE, which the plan rule never masks. So:
#
# * the opener requires the third key to be one the plan rule acts on, so state
#   JSON (``"values"`` third — Terraform marshals ``jsonplan.Plan`` and
#   ``jsonstate.State`` in struct order) is never held at all;
# * a held plan is PARKED in this guard (:meth:`StructureStreamGuard.park`) and
#   each later read scans only its own bytes. Kept in the redactor's
#   ``pending`` it was re-joined and re-searched on every read (``-----BEGIN``,
#   ``apiVersion``), quadratic in the plan: 4.92 MiB took 2.54 s and 12.3 MiB
#   11.48 s;
# * at its closing brace the WHOLE plan is released in one piece, so the
#   settled rule masks it before the sink's head/tail cut — the result keeps
#   base's shape with sensitive values masked. Only the live view waits;
# * past :data:`STREAM_PLAN_HOLD_LIMIT` (the settled rule's own parse bound)
#   nothing could mask it anyway, so the held bytes are released to the
#   ordinary rules — base behaviour — with a one-line notice. Never dropped.

#: Already-released characters kept as lookbehind (cut back to a line start).
_STRUCTURE_CONTEXT_CHARS = 256 * 1024
#: The most one held data block may grow before it is withheld (see above).
STRUCTURE_HOLD_LIMIT = 4 * 1024 * 1024
#: The most one parked plan may grow before it is released unchecked. Equal to
#: the settled rule's parse bound: a larger plan is not masked by it either, so
#: holding longer would only delay the same bytes.
#: Measured 2026-11-10 (64 KiB reads into the real ``_BashOutput`` sink, one
#: sensitive value, 3 runs each, median / max): 4.97 MiB 1.49 / 2.83 s, 134 MB
#: peak RSS; 9.97 MiB 3.37 / 3.66 s, 217 MB; 19.97 MiB 8.71 / 8.74 s, 350 MB
#: (peak includes the probe's own fixture). Unguarded control at 15.24 MiB:
#: 4.36 s median. Linear at ~0.43 s/MiB, so the bound costs ~14 s of live
#: silence at worst — only for a plan nobody can read whole anyway.
STREAM_PLAN_HOLD_LIMIT = _TF_PLAN_MAX_CHARS
# "output withheld", not "live output withheld": the sink is the settled result,
# so the block is gone from both (round-2 QA nit).
_WITHHELD_SECRET_BLOCK = (
    "[output withheld: a Kubernetes data block over 4 MiB cannot be checked "
    "for Secret values while streaming; select keys with jsonpath]\n"
)
# Never recommends ``json-output-redacted``: past this bound nothing is known
# about the plan's sensitivity, and an agent may already be reading that
# endpoint (round-2 review R2-1 (c)).
_UNCHECKED_PLAN = (
    "[a Terraform plan JSON over 32 MiB was too large to check for sensitive "
    "values; select fields with jq, e.g. `.resource_changes[].address`]\n"
)

_SECRET_DATA_HEADER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<dash>-[ \t]+)?\"?(?:data|stringData)\"?[ \t]*:[ \t]*\{?[ \t]*\r?$",
    re.MULTILINE,
)
_STREAM_KEY_RE = re.compile(r"(?:-[ \t]+)?\"?([A-Za-z_][\w.-]*+)\"?[ \t]*:")
_JSON_CLOSERS = frozenset({"}", "},", "]", "],"})
_TF_PLAN_OPEN_RE = re.compile(
    r'\{[ \t\r\n]*"format_version"[ \t]*:[ \t]*"[^"\n]*"[ \t\r\n]*,[ \t\r\n]*"terraform_version"'
    r'[ \t]*:[ \t]*"[^"\n]*"[ \t\r\n]*,[ \t\r\n]*'
    r'"(?:variables|planned_values|resource_changes|prior_state)"'
)
_TF_PLAN_HEAD = '{"format_version":"'
_TF_PLAN_NEXT = ',"terraform_version":"'
#: The keys the plan rule acts on that may follow ``terraform_version`` (the
#: same set as ``_TF_PLAN_ANCHORS``, which the opener regex spells out).
_TF_PLAN_THIRD = tuple("," + anchor for anchor in _TF_PLAN_ANCHORS)
_JSON_PLAIN_RUN_RE = re.compile(r'[^"{}]*+')
_JSON_STRING_RUN_RE = re.compile(r'(?:[^"\\]|\\.)*+')


def _could_open_a_plan(fragment: str) -> bool:
    """Whether ``fragment`` (from a line-start ``{``) may still become a plan opener."""
    rest = "".join(fragment.split())
    # Two ``"key":"<version>"`` pairs, then a third key the plan rule acts on.
    for literal in (_TF_PLAN_HEAD, _TF_PLAN_NEXT):
        if len(rest) <= len(literal):
            return literal.startswith(rest)
        if not rest.startswith(literal):
            return False
        rest = rest[len(literal) :]
        quote = rest.find('"')
        if quote < 0:
            return len(rest) <= 32  # still inside the version string
        rest = rest[quote + 1 :]
    return any(third.startswith(rest) for third in _TF_PLAN_THIRD)


def _json_scan(text: str, pos: int, depth: int, state: int) -> tuple[int, int, int, int]:
    """Advance a brace counter over ``text``: ``(end, pos, depth, state)``.

    ``end`` is the offset just past the brace that closes the object, or -1 while
    it is open (then ``pos`` is ``len(text)``); ``state`` is 0 outside a string,
    1 inside one, 2 inside one right after a backslash that ended the read. One
    step per string or brace, never a rescan — a 4 MiB plan is read once.
    """
    size = len(text)
    while pos < size:
        if state:
            if state == 2:
                pos += 1  # the escaped character the previous read ended before
            pos = _JSON_STRING_RUN_RE.match(text, pos).end()  # type: ignore[union-attr]
            if pos >= size:
                return -1, size, depth, 1
            if text[pos] != '"':  # a backslash, last in the read
                return -1, size, depth, 2
            state = 0
            pos += 1
            continue
        pos = _JSON_PLAIN_RUN_RE.match(text, pos).end()  # type: ignore[union-attr]
        if pos >= size:
            break
        char = text[pos]
        pos += 1
        if char == '"':
            state = 1
        elif char == "{":
            depth += 1
        else:
            depth -= 1
            if depth <= 0:
                return pos, pos, 0, 0
    return -1, size, depth, state


def _data_block_resolution(text: str, column: int, pos: int, limit: int) -> tuple[bool, int]:
    """Scan whole lines from ``pos`` (ending before ``limit``) for a data block's resolution.

    Resolved at the owning object's ``kind``/``apiVersion`` line, at a line left
    of the block (the object ended), at ``---``, or at a non-key line in the
    block's column. A JSON closer at the column is the ``},`` of the block
    itself, and any other sibling key leaves the object open. Returns
    ``(resolved, offset)``: the resolving line's start, or where to resume.
    """
    while True:
        line_end = text.find("\n", pos)
        if line_end < 0 or line_end >= limit:
            return False, pos
        line = text[pos:line_end]
        stripped = line.strip()
        if stripped:
            if line.startswith("---"):
                return True, pos
            indent = _line_indent(line)
            if indent < column:
                return True, pos
            if indent == column and stripped not in _JSON_CLOSERS:
                key = _STREAM_KEY_RE.match(stripped)
                if key is None or key.group(1) in ("kind", "apiVersion"):
                    return True, pos
        pos = line_end + 1


class StructureStreamGuard:
    """Per-stream state for the structure rules on a live pipe (see the section note).

    Used by ``tools/builtin._PipeRedactor``: :meth:`discard` first (a withheld
    structure still streaming), then :meth:`hold` on the release point, then
    :meth:`scrub_release` on the released text. Offsets are relative to the
    text of the current read, and :meth:`hold` rebases them on the cut it returns.
    """

    __slots__ = (
        "context",
        "_plan",
        "_plan_search",
        "_data",
        "_data_search",
        "_drop",
        "_notice",
        "_parked",
        "_parked_chars",
    )

    def __init__(self) -> None:
        self.context = ""
        #: ``[start, scan, depth, in_string, end]`` of a held plan (``end`` -1 while open).
        self._plan: Optional[list[Any]] = None
        self._plan_search = 0
        #: ``[start, column, scan, search_after]`` of the first unresolved data block.
        self._data: Optional[list[int]] = None
        self._data_search = 0
        #: A data block being withheld from offset ``start``:
        #: ``("data", [start, column, unfinished_line, resume_offset])``.
        #: Bytes before ``start`` are not part of it and are kept.
        self._drop: Optional[tuple[str, list[Any]]] = None
        #: The one-line notice owed for a structure just withheld or released unchecked.
        self._notice = ""
        #: The bytes of an open plan moved out of the redactor's ``pending`` (see
        #: :meth:`park`); while non-empty, ``self._plan`` holds the scan state.
        self._parked: list[str] = []
        self._parked_chars = 0

    @property
    def parked(self) -> bool:
        """Whether an open plan is parked here (the live view is waiting on it)."""
        return bool(self._parked)

    @property
    def parked_chars(self) -> int:
        return self._parked_chars

    @property
    def withholding(self) -> bool:
        return self._drop is not None

    def withheld_notice(self) -> str:
        """The notice for a structure withheld since the last call, once; else ``""``."""
        notice, self._notice = self._notice, ""
        return notice

    def discard(self, text: str, *, final: bool) -> str:
        """``text`` without the withheld structure's bytes (all of them on ``final``)."""
        if self._drop is None:
            return text
        _, state = self._drop
        start = state[0]
        keep = text[:start]
        if final:
            self._drop = None
            return keep
        # The block is judged line by line, so its unfinished last line is kept
        # here (never in ``pending``, where a cap could release it) — capped,
        # since only a line's head decides whether it resolves the block.
        rest = state[2] + text[start:]
        resolved, pos = _data_block_resolution(rest, state[1], state[3], len(rest))
        if resolved:
            self._drop = None
            return keep + rest[pos:]
        tail = rest[pos:]
        self._drop = ("data", [start, state[1], tail[:4096] if len(tail) > 65536 else tail, 0])
        return keep

    def hold(self, text: str, cut: int, *, final: bool) -> int:
        """The cut, moved back before a structure that is still open; rebases state on it."""
        if final:
            self._plan = self._data = None
            self._plan_search = self._data_search = 0
            return cut
        cut, plan_start = self._hold_plan(text, cut)
        if self._drop is None:
            cut = self._hold_data(text, cut, plan_start)
            cut = self._hold_gomap_line(text, cut)
        self._rebase(cut)
        return cut

    @staticmethod
    def _hold_gomap_line(text: str, cut: int) -> int:
        """Never cut inside a line holding a Go-map ``data:map[`` (see that rule).

        ``fmt`` prints the whole object on ONE line, and ``kind:Secret`` sorts
        after ``data:``, so the 8 KiB cap splitting a long line released the data
        before the rule could see the kind. Bounded like the data hold; a line
        past it is released as before.
        """
        if cut <= 0 or cut >= len(text) or text[cut - 1] == "\n":
            return cut
        line_start = text.rfind("\n", 0, cut) + 1
        if len(text) - line_start > STRUCTURE_HOLD_LIMIT:
            return cut
        if text.find("map[", line_start, cut) < 0:
            return cut
        if _GOMAP_DATA_RE.search(text, line_start, cut) is None:
            return cut
        return line_start

    def _hold_plan(self, text: str, cut: int) -> tuple[int, int]:
        # A loop, not recursion: one read can carry hundreds of small plans.
        while True:
            held = self._hold_plan_once(text, cut)
            if held[1] >= 0:
                return held
            cut = held[0]

    def _hold_plan_once(self, text: str, cut: int) -> tuple[int, int]:
        """One step of :meth:`_hold_plan`; ``(cut, -1)`` asks it to look again."""
        if self._plan is None and '"terraform_version"' in text:
            match = _TF_PLAN_OPEN_RE.search(text, self._plan_search)
            if match is not None:
                self._plan = [match.start(), match.start(), 0, 0, -1]
        if self._plan is None:
            # A pretty plan's ``{`` line can arrive a read before its
            # ``"format_version"``; once released, no later read can parse the plan.
            # Never inside a plan just released (``_plan_search`` is its end).
            brace = text.rfind("{", max(self._plan_search, cut - 160), cut)
            if brace >= 0 and (brace == 0 or text[brace - 1] == "\n"):
                if _could_open_a_plan(text[brace:cut]):
                    return brace, len(text)
            return cut, len(text)
        start, scan, depth, in_string, end = self._plan
        if end < 0:
            end, scan, depth, in_string = _json_scan(text, scan, depth, in_string)
            self._plan = [start, scan, depth, in_string, end]
        if end >= 0:
            if cut <= start:
                return cut, start
            # The plan is whole: release it whole (a cut inside it moves to its
            # end — the only place this guard releases MORE than it was offered).
            self._plan = None
            self._plan_search = end
            # Re-arm at once (round-3 review R3-4): a second plan right behind
            # this one in the same read would otherwise ride out inside the
            # release before any later read could hold it. The search starts
            # past this plan, so the loop ends after the last plan.
            return max(cut, end), -1
        return min(cut, start), start

    def park(self, pending: str) -> str:
        """Move an open plan out of ``pending``; return what stays there.

        Called right after the release, once offsets are rebased on the cut, so
        ``self._plan[0]`` is the plan's brace in ``pending`` and the scan has
        reached ``pending``'s end. Bytes before the brace stay in ``pending``:
        they are older than the plan and must still go out first.
        """
        if self._plan is None or self._plan[4] >= 0 or self._parked:
            return pending
        start = self._plan[0]
        self._parked = [pending[start:]]
        self._parked_chars = len(pending) - start
        return pending[:start]

    def absorb(self, pending: str, text: str, *, final: bool) -> Optional[str]:
        """Feed a read into the parked plan: ``None`` while it is open, else the whole text.

        Each read is scanned once, from where the last one stopped, so holding a
        plan costs linear time in it (see the section note). The returned text is
        ``pending`` + plan + the read, with the plan's state set so :meth:`hold`
        releases it whole; past the bound or at end of stream it is returned
        with no plan state, for the ordinary rules.
        """
        assert self._plan is not None
        _, _, depth, in_string, _ = self._plan
        end = -1
        if not final:
            end, _, depth, in_string = _json_scan(text, 0, depth, in_string)
        if end < 0 and not final and self._parked_chars + len(text) <= STREAM_PLAN_HOLD_LIMIT:
            self._parked.append(text)
            self._parked_chars += len(text)
            self._plan[2], self._plan[3] = depth, in_string
            return None
        start = len(pending)
        whole = pending + "".join(self._parked) + text
        if end >= 0:
            plan_end = start + self._parked_chars + end
            self._plan = [start, plan_end, 0, 0, plan_end]
        else:
            # Over the bound, or the stream ended inside the plan: no rule can
            # parse it, so it goes to the plaintext rules (base behaviour), and
            # the opener is skipped so it is not held again.
            self._plan = None
            self._plan_search = start + 1
            if not final:
                self._notice = _UNCHECKED_PLAN
        self._parked = []
        self._parked_chars = 0
        return whole

    def _hold_data(self, text: str, cut: int, plan_start: int) -> int:
        limit = min(cut, plan_start)
        if self._data is None and "apiVersion" not in text and "apiVersion" not in self.context:
            self._data_search = max(0, text.rfind("\n", 0, limit) + 1)
            return cut
        while True:
            if self._data is None:
                match = _SECRET_DATA_HEADER_RE.search(text, self._data_search, limit)
                if match is None:
                    self._data_search = max(self._data_search, text.rfind("\n", 0, limit) + 1)
                    return cut
                column = len(match.group("indent")) + len(match.group("dash") or "")
                self._data = [match.start(), column, match.end() + 1, match.end()]
            start, column, scan, after = self._data
            resolved, scan = _data_block_resolution(text, column, scan, cut)
            if resolved:
                # Later headers are looked for from just after THIS header: a
                # ``stringData:`` sibling inside the same object needs its own hold.
                self._data = None
                self._data_search = after
                continue
            self._data[2] = scan
            if len(text) - start > STRUCTURE_HOLD_LIMIT:
                self._data = None
                # Resume after the lines already judged (never the header itself:
                # a ``- data:`` header sits left of its own column).
                self._drop = ("data", [start, column, "", scan - start])
                self._notice = _WITHHELD_SECRET_BLOCK
            return min(cut, start)

    def _rebase(self, cut: int) -> None:
        if self._plan is not None:
            self._plan[0] -= cut
            self._plan[1] -= cut
            if self._plan[4] >= 0:
                self._plan[4] -= cut
        if self._data is not None:
            self._data = [
                self._data[0] - cut,
                self._data[1],
                self._data[2] - cut,
                self._data[3] - cut,
            ]
        self._plan_search = max(0, self._plan_search - cut)
        self._data_search = max(0, self._data_search - cut)
        if self._drop is not None:
            self._drop[1][0] -= cut  # the cut never passes a withheld structure's start

    def scrub_release(self, ready: str) -> tuple[str, list[ShapeHit]]:
        """Mask Secret data in ``ready`` with the lookbehind in view; extend the lookbehind."""
        hits: list[ShapeHit] = []
        if ready and _SECRET_DATA_HEADER_RE.search(ready):
            ready, hits = scrub_credential_structures_in_context(self.context, ready)
        if ready and ("value" in ready):
            ready = scrub_indirect_names_in_context(self.context, ready)
        context = self.context + ready
        if len(context) > _STRUCTURE_CONTEXT_CHARS:
            context = context[-_STRUCTURE_CONTEXT_CHARS:]
            newline = context.find("\n")
            context = context[newline + 1 :] if newline >= 0 else ""
        self.context = context
        return ready, hits


def scrub_shapes_with_hits(
    text: str, *, reject: "Callable[[str, str, Match[str]], bool] | None" = None
) -> tuple[str, list[ShapeHit]]:
    """Scrub ``text`` and report every shape that fired.

    The one place the table is run. :func:`scrub_shapes` and
    :func:`match_shape_names` are both views onto this, so a surface cannot
    inspect shapes without the same rules being applied to the text.

    ``reject`` is the CONFIDENCE FLOOR a caller can impose on a hit, as
    ``(label, value, match) -> bool``: a rejected hit leaves its match BYTE-IDENTICAL
    and records nothing. It is threaded into the same scan that renders the mask, so
    a rejected span is simply the original text (``match.group(0)``) — there is no
    second table and no un-masking pass. :func:`scrub_shapes_for_arguments` is its
    one caller, and the reason it exists: text that is CODE must not be rewritten by
    a low-confidence, name-driven judgement.

    The MATCH goes to the hook because the confidence is not always a property of the
    value: a lower-case hyphen phrase is a Secret NAME on the right of ``secret:`` and
    a passphrase on the right of a ``--password`` flag, and only the matched name and
    separator tell them apart (:func:`_is_typed_credential_assignment`). A hook that
    sees the value alone has to choose one reading for both.
    """
    return _scrub_all_with_hits(text, reject, 0, _DecodeBudget())


def _scrub_all_with_hits(
    text: str,
    reject: "Callable[[str, str, Match[str]], bool] | None",
    depth: int,
    budget: "_DecodeBudget",
) -> tuple[str, list[ShapeHit]]:
    """Structures, then encodings, then the table — the whole pass, at a decode depth.

    The structure and decode passes run BEFORE the anchor gate because what they
    find carries no anchor by construction: base64 of a DSN has no ``://``.

    The Kubernetes Secret and Terraform plan rules are skipped under a ``reject``
    hook. That hook is a caller saying "this text is CODE or a guard's probe, mask only on spelling
    evidence" (:func:`scrub_shapes_for_arguments`, the team-bridge guard): a
    Secret manifest an agent writes may carry a non-credential value (``info``)
    that must not be rewritten in its own replayed program. The decode pass still
    runs there — a token decoding to a credential IS spelling evidence — with the
    same hook applied to the decoded text.
    """
    if not text:
        return text, []
    found: list[ShapeHit] = []
    if reject is None:
        text = _scrub_credential_structures(text, found)
    else:
        text = _scrub_service_account_key_id(text, found)
    text = _scrub_escaped_json_strings(text, found, reject, depth, budget)
    text = _scrub_encoded_credentials(text, found, reject, depth, budget)
    scrubbed, hits = _scrub_table_with_hits(text, reject)
    return scrubbed, found + hits


def _scrub_table_with_hits(
    text: str, reject: "Callable[[str, str, Match[str]], bool] | None"
) -> tuple[str, list[ShapeHit]]:
    """The shape TABLE pass of :func:`scrub_shapes_with_hits` (anchor-gated)."""
    hits: list[ShapeHit] = []
    if not text or not has_shape_anchor(text):
        # Nothing in here can match any rule — see :data:`_SHAPE_ANCHORS`.
        return text, hits
    # Key material first: a PEM body spans lines, so it is the one pass that has
    # to see the whole text, and it must run before anything takes it apart.
    # Every multiline rule requires either the PEM label ``PRIVATE KEY`` or
    # a JSON private-key field. Search only those fixed-width anchors in
    # bounded windows first, with overlap for a label straddling a window.
    # The expensive patterns still see whole text when an anchor is present;
    # PEM/JSON values spanning lines are never independently redacted chunks.
    if _has_multiline_shape_anchor(text):
        text = _run_shapes(_MULTILINE_SHAPES, text, hits, reject)
    else:
        text = _close_partial_masks(text)
    if len(_LINE_SHAPES) == 0:  # pragma: no cover - the table would be empty
        return text, hits
    # Then line by line, gated per line: the rules that remain are line-anchored
    # by construction, and ordinary lines never reach them.
    scrubbed_lines: list[str] = []
    context = ""
    for line in text.splitlines(keepends=True):
        if not has_shape_anchor(line):
            scrubbed_lines.append(line)
            context = (context + line)[-_SHAPE_LINE_CONTEXT_CHARS:]
            continue
        line_hits: list[ShapeHit] = []
        scrubbed_lines.append(_run_shapes(_LINE_SHAPES, line, line_hits, reject, context=context))
        hits.extend(line_hits)
        context = (context + line)[-_SHAPE_LINE_CONTEXT_CHARS:]
    text = "".join(scrubbed_lines)
    return text, _only_fully_masked(hits, text)


def _carries_assignment_operator(shape: Shape, match: Match[str]) -> bool:
    """Whether this rule put an ASSIGNMENT OPERATOR before the value it matched.

    The CONTEXT the containment gate needs (:func:`is_registerable_component`), and
    it is answered by the RULE that knows its own layout, never by scanning the
    match text for an ``=`` (agent review R3-2). A query parameter's NAME group
    always carries the ``=`` that binds it to its value, so that scan read an
    operator inside a parameter's NAME as an assignment and promoted a
    vendor-shaped NAME to a session redaction — the amplifier R2-1 closed for
    name-driven assignments, which a URL carrier then walked straight back past.

    Two rules can answer yes, and each by its own evidence:

    * ``credential-assignment`` — its separator group, captured by the rule, holds
      the operator. ``=`` types a token, a ``:`` labels an object, and ``:=`` is
      the two-character operator both spellings document. A name that IS the
      store-entry flag is the exception (:func:`_is_store_entry_flag`): the ``=``
      spelling of that flag's argument binds a store entry's NAME, not a value, so
      it carries no assignment.
    * ``cli-credential-flag`` — its guard has already judged the argument
      (:func:`_flag_value_guard` releases a store NAME and usage-string syntax), so
      a hit means a credential was bound to the flag, and only WHITESPACE — not an
      ``=`` — binds it. :func:`_flag_is_typed` reads the FLAG itself and answers
      ``False`` for ``--secret``, whose argument is a store entry's NAME rather
      than a value, so that hit reads as a reference like any other name.

    Every other rule answers ``False``: it either has no separator to read or
    knows nothing about what its prefix means, and the safe reading is the one
    the gate started with — a reference, not an assignment.
    """
    if shape.label == _CREDENTIAL_FLAG_LABEL:
        return _flag_is_typed(match)
    if shape.label != _ASSIGNMENT_LABEL:
        return False
    if _is_store_entry_flag(match.group(_ASSIGNMENT_NAME_GROUP) or ""):
        return False
    return "=" in (match.group(_ASSIGNMENT_SEPARATOR_GROUP) or "")


def _is_store_entry_flag(flag: str) -> bool:
    """Whether ``flag`` is the store-entry flag, in ANY spelling the table sees.

    The token reaches the judgement with its binder and, for a quoted argument, the
    carrier's OPENING QUOTE still attached — the flag rule's group 1 is the flag AND
    its binder, while the quoted ``credential-assignment`` rule's name group is the
    flag alone:

    * ``--secret `` — the space spelling, as the flag rule captures it;
    * ``--secret "`` / ``--secret '`` — the same spelling with a quoted argument,
      which that same rule matches and which the quoted assignment rule reads as a
      name;
    * ``--secret=`` / ``--secret="`` — the ``=`` spelling of both readings.

    All of them are ONE flag, and that is what R4-1 measured: trimming only the ``=``
    left ``--secret "`` in hand, so a QUOTED name was read as a typed VALUE — masked
    in the retained copy where the bare spelling was released, and promoted as an
    assignment in the result pass. The binder and the quote are TRIMMED rather than
    compared literally because they are punctuation the carrier added, not part of
    the flag.
    """
    return flag.split(maxsplit=1)[0].rstrip("=\"'").lower() == _STORE_ENTRY_FLAG


def _flag_is_typed(match: Match[str]) -> bool:
    """Whether a ``cli-credential-flag`` match bound a credential VALUE, not a NAME.

    The flag's guard has judged the argument already (:func:`_flag_value_guard`
    refuses syntax and a store-grammar NAME), and what it cannot judge is the FLAG's
    own grammar — that is what this reads, from group 1:

    * ``--secret`` binds a store ENTRY NAME (``secrets/cli.py``'s ``NAME[=VAR]``
      metavar, and the documented way to hand a stored secret to a child), so its
      argument is a REFERENCE: a kebab name after it must stay byte-identical in the
      retained copy, which is the reading the result pass already gives it ("a
      Secret name is masked at most, never contained");
    * every other flag in the vocabulary — ``--password``, ``--token``,
      ``--api-key`` and the rest — binds a VALUE, so a name-shaped or hyphen-phrase
      argument after it is a passphrase TYPED into the command.

    The flag is matched case-insensitively by its pattern, so it is lowered by
    :func:`_is_store_entry_flag`; the binder (a space or an ``=``) and the carrier's
    opening quote are trimmed there, because every spelling reaches this hook with
    them attached (`_flag_value_guard` for the space, the re-scan of the inner
    assignment for the ``=``). Leaving the opening quote on was the R4-1 defect: a
    QUOTED name read as a typed VALUE — masked in the retained copy where the bare
    spelling was released, and promoted as an assignment in the result pass — one
    verdict per spelling of one argument. Both quote characters and both binders go
    through the same trim.
    """
    return not _is_store_entry_flag(match.group(_FLAG_GROUP))


def _make_hit(shape: Shape, match: Match[str], value: str) -> ShapeHit:
    """One hit, carrying the region the completeness check has to prove gone.

    The region is the USERINFO of a connection string (everything between the
    scheme and the ``@`` that introduces the host) or the value itself. Not the
    whole match: a mask deliberately keeps the NAME and, for a DSN, the user and
    the host readable, so a whole-match check would call every correct mask
    incomplete. And not the
    value alone either: the password GROUP is a fragment of the credential, and a
    mask that stopped at the first ``@`` inside it left the rest of the userinfo
    in the transcript while the value itself disappeared.
    """
    region = value
    whole = match.group(0)
    if "://" in whole and shape.secret_group:
        # From the CREDENTIAL's own start to the ``@`` that introduces the host:
        # the user is deliberately kept readable, so including it would call every
        # correct mask incomplete (``svc_us`` survives in ``svc_user:…``), while
        # stopping at the value misses exactly the leak this check exists for (a
        # password masked to its first ``@``, with the rest of the userinfo left
        # in the transcript).
        offset = match.start(shape.secret_group) - match.start(0)
        region = whole[offset:]
        if "@" in region:
            region = region.rsplit("@", 1)[0]
    return ShapeHit(
        label=shape.label,
        value=value,
        window=region,
        assigned=_carries_assignment_operator(shape, match),
    )


#: The shortest run of a credential worth calling a leak. Short enough that a
#: partial mask cannot hide behind it, long enough not to fire on ordinary text.
_FRAGMENT_WINDOW = 6

#: The two costs every question below chooses between, in nanoseconds per byte of
#: the text: one C-level ``str`` search (``value in text``, ``window in text``),
#: and one gated pass over the text, which is one Python-level step per character.
#:
#: Measured on this host (CPython 3.12.13, best of three, on 1.3-1.8 MB of
#: credential-dense text — a large tool result or transcript body carrying a
#: credential row every few hundred bytes, which is the shape this pass is
#: expensive on):
#:
#: * the search is **~1 ns per byte PER KEY**, and the negative case — the common
#:   one, the value or window that was masked — has to walk the whole text;
#: * the pass is **~25-190 ns per byte whatever the key count**, set by how much
#:   of the text its gate admits (2 keys that start on rare characters: 25 ns;
#:   the 49 windows of two credentials in text that is full of them: 190 ns).
#:
#: So a question with a handful of keys is answered by one search each — 2 keys
#: cost 2 ms against 44 ms for the pass on the same text — and a question with
#: thousands of them is answered by the pass, because at that end the searches are
#: exactly the shape the freeze came in: 6000 keys cost 8.9 s of searches against
#: 44 ms. Both arms answer the same question byte for byte (a test pins them
#: against each other on the corpus and on the incident's own shape), so which one
#: runs is a cost decision and never a behaviour one.
#:
#: The pass's span is quoted at both ends because it is the arm with the flat
#: cost; the crossover uses the upper end, so a question near it errs toward the
#: arm whose cost does not depend on the answer.
_SEARCH_NS_PER_BYTE = 1.0
_PASS_NS_PER_BYTE = 190.0


def _searches_are_cheaper(keys: int) -> bool:
    """Whether ``keys`` C-level searches beat one gated pass over the text.

    The whole decision, in one place, from the two measured terms above: the
    searches are linear in the KEY count and the pass is not, so this is the same
    comparison for both questions the index asks.
    """
    return keys * _SEARCH_NS_PER_BYTE <= _PASS_NS_PER_BYTE


class _SurvivalIndex:
    """Whether readable material survived in one model-visible text, for every hit.

    **The defect this replaces.** The check was ``value in text`` per hit, and
    ``_only_fully_masked`` asks it once per hit, so the pass cost ``hits x bytes``.
    Five session runtimes on this machine were found frozen for 1.5 to 7.2 hours
    with 100% of their event-loop main thread sampled inside the C-level search of
    this pass (``_sre_SRE_Pattern_search`` -> ``sre_search`` -> ``sre_ucs1_match`` /
    ``sre_ucs2_match``) while heartbeats went stale for hours, and one stall dump
    landed exactly here: ``redaction_shapes.py:1963`` in the revision it ran (the
    pre-change line number of ``if value in text``), with ~5.4 G byte-scans for
    0.86 MB of text carrying 6,270 hits. The session
    runtime's heartbeat is an asyncio task on that same loop, so an occupation past
    its 45 s timeout is indistinguishable from a dead runtime and every control call
    refuses without ``--force``.

    **Why 6.4 s of scan is a freeze and not a slowdown.** Cost per byte RISES with
    size, because the hits rise with it: at a fixed hit density the grading half
    measured 1.19 / 1.45 / 1.82 / 2.63 microseconds per byte at 64 / 128 / 256 /
    512 KB. A text big enough to matter is therefore the text this pass cannot
    finish inside a heartbeat — which is the loop occupancy #1363 bounds and this
    change removes.

    **Two questions, both unchanged.** A hit is EXPOSED when the whole VALUE is in
    the text as delivered, or when the value is at least a window long and one of
    its six-character windows is in the text WITH THE MARKER STRIPPED. The
    judgement is the one :func:`_credential_fragments_survive` documents at
    length — anchored on the credential's own characters, the marker never
    material — and this index changes only how the two questions are asked.

    **Each question is asked once for the whole call, over its own keys.** The
    keys are per credential, not per hit, and there are only two of them: the
    distinct VALUES (the whole-value half) and the distinct six-character WINDOWS
    of those values (the partial-mask half). A text with 6270 hits over two
    credentials asks two questions of two keys and 49 windows, and reads the text
    by whichever of the two arms :func:`_searches_are_cheaper` picks — one C-level
    search per key while the keys are few, one gated pass when they are not. That
    is the whole of the change: the text is read a BOUNDED number of times per
    call, and the number of hits does not appear in the cost.

    **The two arms are not interchangeable, and the difference is where the
    marker is read.** The whole-value half reads the text AS DELIVERED, marker
    included, because a credential that is (or contains) the marker survives only
    if its own bytes are in there — the limit pinned by
    ``test_a_marker_inside_the_credentials_own_value_is_a_recorded_limit``, where
    a wholly surviving ``tok[redacted]tail`` must escalate. The window half reads
    it with the marker stripped, because the marker is what a mask WRITES and a run
    straddling one would otherwise match a credential whose own value IS the
    marker (the two ``.npmrc`` spellings and the cookie-header case QA round 1
    found escalating on nothing readable at all). Stripping it also makes the two
    characters either side of a removed marker adjacent, which is what lets a mask
    that stopped inside a credential be seen at all — the case the floor exists
    for.

    **Nothing is built unless a hit needs it, and the ordinary result pays
    nothing.** ``scrub_shapes_with_hits`` returns before this class is constructed
    when the text carries no anchor, and each half is built on its first question,
    so a text whose hits never reach the fragment half never pays for the windows.
    Most results are also far too small for either arm to matter: every text in the
    credential corpus is under 200 characters.

    **What this bounds, and what it does not.** The transient set the previous
    index built (one six-character run per text position, ~100 bytes per byte of
    text, 101.7 MB measured for a 1 MB text) is GONE: both arms are keyed on the
    credentials, so the memory follows the values (~100 bytes per value character)
    rather than the text: those values are substrings of the text, so the length of
    the text remains the bound in the pathological case where every hit is a
    distinct multi-kilobyte value, and the credentials are the bound in the
    ordinary one. The cost that remains is at most ``_PASS_NS_PER_BYTE``
    per byte plus ``_SEARCH_NS_PER_BYTE`` per key per byte, i.e. linear in the text
    with a bound that does not contain the hit count — measured at 0.03-0.21
    microseconds per byte on the shapes that froze a runtime, against 4.3-4.7
    microseconds per byte before, flat as the hit count grows. The memory follows
    the credentials too: on the 1 MB of high-entropy hex text the previous index's
    disclosure was measured against, one credential row now adds **1.0 MB** of peak
    RSS where it added **24.5 MB** (one process per reading, `ru_maxrss` delta
    around a single ``scrub_shapes_with_hits``).
    """

    __slots__ = (
        "_text",
        "_values",
        "_whole_done",
        "_whole_found",
        "_windows",
        "_readable",
        "_windows_done",
        "_windows_found",
    )

    def __init__(self, text: str, values: Iterable[str]) -> None:
        self._text = text
        # Distinct VALUES, and the marker is never one of them: the two questions
        # are per credential, so a text with 6270 hits over two credentials asks
        # two questions, and a value that IS the marker is not a survivor.
        self._values = tuple(
            value for value in dict.fromkeys(values) if value and value != REDACTION_MARKER
        )
        self._whole_done = False
        self._whole_found: set[str] = set()
        self._windows_done = False
        self._windows: dict[str, tuple[str, ...]] = {}
        self._readable: Optional[str] = None
        self._windows_found: set[str] = set()

    def whole_survives(self, value: str) -> bool:
        """Whether the whole value occurs in the text as the model reads it."""
        if not self._whole_done:
            self._scan_whole()
        return value in self._whole_found

    def window_survives(self, value: str) -> bool:
        """Whether any six-character window of the value survived in the text."""
        if not self._windows_done:
            self._scan_windows()
        return value in self._windows_found

    def _scan_whole(self) -> None:
        """Decide every distinct value's presence, by the cheaper of the two arms.

        Both arms are the same predicate — an occurrence of the value in the text
        — so which one runs cannot change an answer, only the cost.
        """
        self._whole_done = True
        if not self._values:
            return
        if _searches_are_cheaper(len(self._values)):
            self._whole_found.update(value for value in self._values if value in self._text)
            return
        self._whole_found.update(_present_heads(self._text, self._values))

    def _scan_windows(self) -> None:
        """Decide which values kept a window, by the cheaper of the two arms."""
        self._windows_done = True
        self._windows = _value_windows(self._values)
        if not self._windows:
            return
        readable = self._readable_text()
        if _searches_are_cheaper(len(self._windows)):
            for window, carriers in self._windows.items():
                if window in readable:
                    self._windows_found.update(carriers)
            return
        self._windows_found = _present_windows(readable, self._windows)

    def _readable_text(self) -> str:
        """The text with the marker stripped, built once, and only when asked for.

        The strip is skipped when there is no marker to strip: on that text the two
        readings ARE the same string, and a copy of a multi-megabyte result to
        change nothing in it is pure cost.
        """
        if self._readable is None:
            self._readable = (
                self._text.replace(REDACTION_MARKER, "")
                if REDACTION_MARKER in self._text
                else self._text
            )
        return self._readable


def _value_windows(values: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Every six-character window of every value, mapped back to the values holding it.

    Keyed by the WINDOW rather than by the value because the pass below reads the
    text once and asks "which values does this position speak for?" — the reverse
    direction would have to hold a position list per window, which is the whole
    text again. A value shorter than a window has none and so can never survive
    this half, which is the floor's own behaviour (the check this replaces
    returned there without reading the text at all).
    """
    grouped: dict[str, list[str]] = {}
    for value in values:
        for start in range(len(value) - _FRAGMENT_WINDOW + 1):
            grouped.setdefault(value[start : start + _FRAGMENT_WINDOW], []).append(value)
    return {window: tuple(carriers) for window, carriers in grouped.items()}


def _present_windows(readable: str, windows: Mapping[str, tuple[str, ...]]) -> set[str]:
    """Which values have a window in ``readable``, in ONE pass over it.

    One step per character, gated on the first character of the needed windows, so
    the per-character work is a set lookup and a window is only ever compared where
    it could start. The gate is what keeps this arm's cost near the floor rather
    than at one dict lookup per character of a multi-megabyte text.
    """
    gate = {window[0] for window in windows}
    found: set[str] = set()
    for position, char in enumerate(readable):
        if char in gate:
            carriers = windows.get(readable[position : position + _FRAGMENT_WINDOW])
            if carriers is not None:
                found.update(carriers)
    return found


def _present_heads(text: str, values: Sequence[str]) -> set[str]:
    """Which of ``values`` occur in ``text``, in ONE pass over it.

    The arm for a question with too many keys for one search each, where those
    searches are what the freeze was made of. Two structural facts make it exact
    rather than approximate, and both matter:

    * the head is the value's own first ``_FRAGMENT_WINDOW`` characters, so any
      occurrence of the value starts on one of them — the pass cannot miss one;
    * the head is only a CANDIDATE: the characters after it are checked against
      the whole value, because a text can carry the head without carrying the
      credential (a shorter value that prefixes a longer one, a name that starts
      like a token). Nothing enters the answer that was not verified in full.

    A value shorter than the window is looked up at its own length, which is why
    the keys carry widths: a five-character password is a real hit (``dsn-password``
    on the ``amqp`` case, which is the one escalating positive the corpus pins), and
    it must be found by its own five characters rather than by a window it does not
    have.
    """
    by_width: dict[int, dict[str, list[str]]] = {}
    for value in values:
        if not value:
            # An empty value has no character to key on and no occurrence to find,
            # and its own width-0 key would be indexed at 0 below. Both callers
            # filter it out today (``_SurvivalIndex`` drops it, and
            # ``_credential_fragments_survive`` returns before the index), so this
            # keeps the helper total over its declared input rather than relying on
            # both of them to stay that way.
            continue
        width = min(len(value), _FRAGMENT_WINDOW)
        by_width.setdefault(width, {}).setdefault(value[:width], []).append(value)
    # First character -> the widths whose keys can start there, so the common
    # position pays one comparison and one lookup rather than one per width.
    widths_of: dict[str, tuple[int, ...]] = {}
    for width, heads in by_width.items():
        for head in heads:
            known = widths_of.get(head[0], ())
            if width not in known:
                widths_of[head[0]] = known + (width,)

    found: set[str] = set()
    for position, char in enumerate(text):
        widths = widths_of.get(char)
        if widths is None:
            continue
        for width in widths:
            candidates = by_width[width].get(text[position : position + width])
            if candidates is None:
                continue
            for value in candidates:
                if value not in found and text[position : position + len(value)] == value:
                    found.add(value)
    return found


#: A bare English word: letters only, all lower case. What ordinary prose leaves in a
#: credential flag's argument position, and the one class whose letters cannot be told
#: from prose anywhere in the text (see :func:`_is_prose_after_a_flag`).
_BARE_WORD = re.compile(r"[a-z]+")

#: The LONGEST bare lowercase run in a flag's argument position that is still read as
#: prose. Four, because that is the width of the two specimens the refusal was measured
#: for (``when``, and the three-character word the suite pins) — and NO wider.
#:
#: It deliberately does not borrow :data:`_ASSIGNED_VALUE_MIN_CHARS` (eight), which it
#: used to: that floor answers a different question (is a short value under a
#: credential-shaped NAME a placeholder?), and borrowing it swallowed the escalation for
#: every five-, six- and seven-character value printed a second time in the clear — the
#: canonical short weak passwords, which is the case the survival question exists to
#: catch (agent review R1-1). Measured: the 439-row corpus grades identically for every
#: bound at or above four (four, five, six, seven, eight, eleven and fifteen were run),
#: and differently only at three — so the wider bound bought nothing.
_FLAG_PROSE_MAX_CHARS = 4


def _is_prose_after_a_flag(hit: ShapeHit) -> bool:
    """Whether this hit is the flag rule's over-mask of an English word.

    **Measured 2026-09-22, on a documentation read.** A ``read`` of a project's
    ``AGENTS.md`` — 33 KB of ordinary prose — escalated to a "rotate it" demand on ONE
    hit: the sentence ``It also accepts --api-key [redacted] you need to override the
    env-backed credential`` puts ``when`` in a credential flag's argument position, the
    flag rule masked that word (deliberately, see
    ``test_prose_after_a_flag_can_match_but_may_never_demand_a_rotation``), and the
    exposure question then answered YES — because a four-character English word occurs
    again somewhere in 33 KB of prose. The rotation demand named the word ``when``.

    **Why the MASK stays and the CLAIM goes.** Masking a word-shaped argument is a
    deliberate over-mask: the cost is one unreadable English word, and the alternative —
    letting a flag whose value really is a short word through — is unrecoverable. The
    ESCALATION was never deliberate, and the module's own test says so in its name: this
    shape "may never demand a rotation".

    **Why the question cannot be answered rather than answered differently.** A value
    that cannot be told from prose cannot be told from prose ANYWHERE in the text: the
    whole-value half of :func:`_credential_fragments_survive` asks whether those letters
    are present, and for a word the answer is yes for reasons that have nothing to do
    with this mask. No amount of reading the text distinguishes the second ``when`` from
    the first, so the claim is REFUSED rather than downgraded — the mask is complete,
    which is what ``complete`` means, and ``exposed`` is the half that cannot be read
    here. The ``vendor-prefixed-token`` arm took the same judgement in the other
    direction (:data:`_VENDOR_TAIL_IS_A_NAME`: there the match is refused); keeping the
    mask and refusing the claim is the protective half of that trade.

    **The class, and the length bound on it.** A bare run of lowercase letters, no
    longer than :data:`_FLAG_PROSE_MAX_CHARS` (four). The bound is the width of the two
    specimens this refusal was written for — the four-character ``when`` above, and the
    three-character word the suite pins — not the module's own masked-value floor it
    first borrowed. :data:`_ASSIGNED_VALUE_MIN_CHARS` (eight) answers a DIFFERENT
    question: whether a short value under a credential-shaped NAME is a placeholder or a
    word. Applied here it read a judgement nobody made, and cost the escalation for
    every five-, six- and seven-character value — the canonical short weak passwords,
    printed twice in the text the model reads, which is the case the survival question
    exists to catch (agent review R1-1). Measured on the 439-row corpus: the grading is
    identical for every bound at or above four, so the wider bound bought nothing.
    Nothing with a digit, a separator, a symbol or any upper-case letter is this class at
    all.

    **The stated limit, narrowed to four characters.** A credential-shaped value of
    three or four lowercase characters that really IS printed a second time in the clear
    is still graded contained, so it files no rotation demand: at that width a word
    cannot be told from a credential ANYWHERE in the text, which is the whole of the
    refusal, and it is the price of not manufacturing a rotation demand for every English
    word that recurs in ordinary prose. It is pinned on BOTH sides of the boundary — the
    four-character ``when`` row in the corpus has to stay contained, and the five-, six-
    and seven-character cases in
    ``test_the_flag_prose_refusal_stops_at_four_characters`` have to escalate again —
    rather than left for a differential to find.
    """
    return (
        hit.label == _CREDENTIAL_FLAG_LABEL
        and len(hit.value) <= _FLAG_PROSE_MAX_CHARS
        and _BARE_WORD.fullmatch(hit.value) is not None
    )


def _credential_fragments_survive(hit: ShapeHit, index: _SurvivalIndex) -> bool:
    """Whether a readable piece of the CREDENTIAL survived in the masked text.

    **Anchored on the credential's own characters, never on the matched region**,
    and that is the whole of the judgement (QA round 1, Q1). The region is not all
    secret: a DSN rule keeps ``amqp://user:`` and ``@host`` readable BY DESIGN, so a
    region-wide window search graded a fully-masked ``amqp://guest:guest@host`` as
    exposed — the surviving window was the USERNAME — and filed a rotation demand
    for a value that never left the tool. Four corpus hits were affected, three of
    the four because the "survivor" was the redaction MARKER itself. So:

    * the marker is not material (the window half reads the text with it stripped,
      and a value that IS the marker is never a survivor);
    * the whole VALUE present in the text is a leak: the rule's group was narrower
      than the credential, or this copy was never masked;
    * a window OF THE VALUE present is a partial leak — the mask stopped inside the
      credential, which is the case the floor exists for and what a truncating rule
      (a PEM without its END line, a base64 body) produces.

    Reading the VALUE rather than the region means material a rule deliberately
    preserves can never be counted as a survivor.

    **The questions are asked of an index, not of the text.** The order is
    deliberate and load-bearing: readable material is checked FIRST, so a
    truncated-PEM hit cannot have an exposure swallowed by the caller's other
    branch. Neither question scans the text once per hit — that is what held a
    runtime's event loop for hours (:class:`_SurvivalIndex`).

    **A stated limit, not an oversight.** Because the window half reads the text
    with the marker stripped, a credential whose own value literally contains
    ``[redacted]`` and survives only PARTIALLY is unrepresentable: the fragment
    still in the text is spelled exactly like the marker a mask would have written,
    and no reading of the text can tell them apart. That identity is what makes the
    ``.npmrc`` and cookie false positives above impossible to grade correctly by
    inspection, so it is not closable here — only the wholly-surviving copy of such
    a value is still caught, by the whole-value half. Reaching it needs an operator
    secret that itself contains the harness's marker string, which is why the limit
    is recorded rather than paid for.
    """
    value = hit.value
    if not value or value == REDACTION_MARKER:
        return False
    if _is_prose_after_a_flag(hit):
        # Not a downgrade of the answer but a refusal to ask: for a value that cannot
        # be told from prose, the question has no discriminating power. See
        # :func:`_is_prose_after_a_flag` for the measured escalation this refuses and
        # for the limit it states.
        return False
    if index.whole_survives(value):
        return True
    return index.window_survives(value)


def _is_truncated_pem(hit: ShapeHit) -> bool:
    """Whether a PEM-shaped match has no END marker for its BEGIN.

    The completeness check scores a hit against its credential region, and for a
    ``private_key`` the region is the whole block. A block that was cut short — the
    spelling a service-account file takes when a tool truncates it, and the shape
    the reviewer recovered a live key from — has no END, so the region's extent is
    unknown and no masking claim may be made about it.
    """
    upper = hit.value.upper()
    if "BEGIN" not in upper or "PRIVATE KEY" not in upper:
        return False
    # The END of the SAME KIND of key, matched as a phrase: ``END PRIVATE KEY`` is
    # the PKCS#8 spelling only, so keying on that literal string withheld the claim
    # for `RSA`/`OPENSSH`/`EC` blocks — the most common spellings — and the rotation
    # notice never fired for them (round 5, R5-2). ``END`` alone is the opposite
    # error: a base64 body spells those three letters often, and the substring test
    # then reported a completed mask over readable key material (M4-1).
    return re.search(r"END [A-Z0-9 ]*PRIVATE KEY", upper) is None


#: The shortest matched value whose own characters may be CLAIMED as readable
#: credential material — the floor under the exposure judgement.
#:
#: **Why a floor at all.** ``exposed`` is the whole severity classification: it is
#: what raises the rotation notice, and it was computed for a match of ANY length.
#: Below this width the claim is not supportable, because a fragment that short is
#: not credential material and its characters are all but certain to reappear in
#: the same text for innocent reasons. Measured on the module's own source: two
#: two-character and one four-character ``dsn-password-plain`` match read their own
#: characters back out of ordinary prose — the Python keyword ``pass`` among them —
#: and the session escalated with ``labels=()``, announcing "a credential the shape
#: table could not name". A match that short WAS masked in the text (the rule
#: matched it and replaced it), so whatever is left is text the mask did not write,
#: not a readable credential.
#:
#: **The number, and what it costs in each direction.** Both bounds land on five,
#: which is why it is five rather than a tuning knob:
#:
#: * DOWNWARD it is bounded by the module's own shortest real credential. The
#:   corpus's one escalating case (``amqp DSN``) carries a FIVE-character password
#:   that survives deliberately in the userinfo, and :func:`_run_shapes` records a
#:   seven-character ``-pass`` value as real in the same breath; both must keep
#:   escalating, so the floor cannot sit above five. The flag refusal's own boundary
#:   (:data:`_FLAG_PROSE_MAX_CHARS`, with its test pinning five, six and seven
#:   characters as escalating again) is the same edge approached from the other side.
#: * UPWARD it is the width below which a match cannot be told from ordinary text
#:   ANYWHERE in the text — the judgement :data:`_FLAG_PROSE_MAX_CHARS` already makes
#:   for this class — so one past that width is the first at which the survival
#:   question has any discriminating power.
#:
#: The cost, stated the way the module states its other floors: a credential-shaped
#: value of ONE to FOUR characters really printed twice in the clear is graded
#: CONTAINED and files no rotation demand. At that width it cannot be distinguished
#: from the prose around it, which is the whole of the reason — and the MASK is
#: untouched by this floor, so the text is rewritten exactly as it was; only the
#: severity claim is withheld, and ``complete`` still says what that mask may claim.
_EXPOSURE_MIN_VALUE_LEN = _FLAG_PROSE_MAX_CHARS + 1


def _value_may_be_claimed_exposed(value: str) -> bool:
    """Whether a matched value's own characters may be CLAIMED as readable material.

    Two refusals, and they answer different questions, so both are needed:

    * WIDTH (:data:`_EXPOSURE_MIN_VALUE_LEN`) — below it a match cannot be told
      from ordinary text anywhere in the text, so the survival question has no
      discriminating power and the claim is refused rather than answered.
    * SUBSTANCE (:func:`_value_is_not_a_credential`) — the judgement the MASKING
      floor (:func:`_assignment_value_guard`) already makes, reused rather than
      restated so a second reading of ``is this a credential`` cannot drift from
      it. The REGISTRATION floor (:func:`is_registerable_component`) is NOT a
      second caller of the whole predicate: it consults only its placeholder half
      (:func:`is_placeholder_component`) plus its own length floor, exactly as it
      did before this change, and it is byte-identical across it. It subsumes the
      placeholder consult this site used to make on its own, and it reaches the
      cases no word list can: a value that is an expression, a reference, a type
      name or a path is not credential material in either direction.

    ``name=""`` because the exposure judgement is anchored on the VALUE's own
    characters, not on a name: the name-driven clauses of that predicate excuse a
    value that is a REFERENCE to a name (:func:`_repeats_its_own_name`,
    ``name.startswith("_")``), and a value that reached a mask was already judged
    under its real name at the masking floor. An empty name makes exactly those
    clauses inert and leaves the value's own shape doing the work.

    ``strong=True`` is the CONSERVATIVE arm for a hit whose name is unknown here:
    it refuses the claim only for values that are code, references, placeholders or
    paths whatever a name says, and leaves ambiguous values their exposure. The
    other arm relaxes in the wrong direction — under it the corpus's own
    five-character ``amqp`` password stops escalating, which is a silent missed
    leak, and a missed leak is not recoverable where a spurious rotation is.
    """
    if len(value) < _EXPOSURE_MIN_VALUE_LEN:
        return False
    if REDACTION_MARKER in value:
        # A value carrying the harness's OWN marker is not ordinary text and cannot be
        # read as code: the marker is text a mask wrote, so the expression/reference
        # clauses of the predicate (which is where ``[`` and ``]`` land) would refuse a
        # claim for a reason that has nothing to do with the value's own spelling. The
        # survival question decides it instead, which is the documented limit
        # :func:`_credential_fragments_survive` records: a value containing the marker
        # that survives WHOLLY still escalates, and a partial survivor is ungradeable
        # and stays refused — its surviving fragment is spelled exactly like a mask.
        return True
    return not _value_is_not_a_credential(value, name="", strong=True)


def _only_fully_masked(hits: list[ShapeHit], text: str) -> list[ShapeHit]:
    """Grade every hit: contained, contained-but-unclaimable, or EXPOSED.

    **A notice may never announce a masking that did not happen.** The row the
    operator is asked to act on says the value "was masked before you saw it", and
    a claim like that is worse than silence when it is false: it is the difference
    between rotating a credential and believing you already have. This was a real
    defect — a DSN password containing ``@`` was masked only to the first ``@``
    while the incident row still promised the whole thing was gone, and the tail
    was in the transcript.

    Two flags come out of here, and they are different facts:

    * ``exposed`` — readable credential material is still in ``text``. That text
      is what the model reads, so this hit has reached the context window and is
      the one case that asks for a rotation.
    * ``complete`` — the mask may be CLAIMED as whole. A truncated PEM is fully
      masked (nothing readable survives) and still unclaimable, because nothing
      proves the rest of the key is not further down a transcript we have not
      read. Withholding the claim is the honest half of that fix, and such a hit
      is neither announced as contained nor escalated: no claim of any kind is
      made about it.

    A hit that is neither exposed nor unclaimable is CONTAINED, and that is the
    ordinary outcome: the value was masked whole before the model could read it,
    whatever surface it arrived on.

    The check asks two questions of the credential's own characters — is the
    whole VALUE still in the text, or is one of its six-character windows — and it
    is a backstop rather than a proof: it catches a value that survives whole (the
    group was narrower than the credential) and one that survives in fragments.
    Fixing the patterns is the real work; this is what stops the false claim if one
    slips through again. Neither question scans the text once per hit: the index
    reads it once for all of them, which is what a runtime wedged inside this pass
    paid for.
    """
    marked: list[ShapeHit] = []
    # One index for the text, shared by every hit, holding the values of all of
    # them: the two questions are per-credential and the text is the same for all
    # of them, so the reading is done once (see :class:`_SurvivalIndex`).
    index = _SurvivalIndex(text, (hit.value for hit in hits))
    for hit in hits:
        # Readable material is checked FIRST, so the truncated-PEM branch below
        # cannot swallow an exposure: a block that was masked is contained, and
        # one that left a fragment readable is not.
        #
        # The survival question is asked LAST, because it is the expensive half and
        # it is the half with no discriminating power for a value that is not
        # credential material to begin with. Two refusals run in front of it, and
        # they are the whole of the false-positive fix rather than a wording change:
        #
        # * WIDTH — :data:`_EXPOSURE_MIN_VALUE_LEN`. This is the floor the exposed
        #   path was missing, and it is what stops a two-to-four character ordinary
        #   word being claimed as readable credential material: at that width the
        #   characters reappear in the same text for innocent reasons, so the
        #   fragment test returns True for prose (the Python keyword ``pass``, read
        #   out of this module's own source, was one such escalation).
        # * SUBSTANCE — :func:`_value_is_not_a_credential`, the predicate the
        #   MASKING floor (:func:`_assignment_value_guard`) already consults and
        #   this site did not. (The REGISTRATION floor
        #   (:func:`is_registerable_component`) does not consult the whole
        #   predicate — only its placeholder half, plus its own length floor — so
        #   this site is that predicate's SECOND caller, not its third.) It
        #   subsumes the placeholder consult that used to sit here: the DSN rule
        #   masks the copy INSIDE a URL and deliberately leaves a bare second mention
        #   READABLE, because the value
        #   is a ``$VAR`` reference — and the fragment test then found that
        #   deliberately-readable survivor under the hit's own value and read it as a
        #   partial mask, so ``postgres://u:$VAR@host`` plus a later ``$VAR`` filed a
        #   rotation demand for a value that was never credential material, while the
        #   same line without the second mention did not. No word-list change could
        #   reach that, because the value is correctly on the list already.
        #
        # The conservative direction is unchanged for every real value: a genuinely
        # half-masked SECRET (or a duplicate of one) still escalates, because its own
        # characters are genuinely readable. The floor sits below the module's own
        # shortest real credential for that reason, and what
        # ``test_a_short_but_real_credential_keeps_its_escalation`` pins is the two
        # routes by which a short value still survives it: the ``amqp`` DSN — whose
        # userinfo username, equal to the password, stays readable by the DSN rule's
        # own design rather than by this floor — and a seven-character ``-pass`` value
        # printed twice in the clear. A FULLY-MASKED five-character value is not one
        # of them: it files nothing at either revision, so no masked case can pin this
        # floor's lower edge.
        exposed = _value_may_be_claimed_exposed(hit.value) and _credential_fragments_survive(
            hit, index
        )
        if _is_truncated_pem(hit) or exposed:
            # A BEGIN with no END is a key whose LENGTH we cannot see: everything
            # visible is masked, and the claim is still withheld, because nothing
            # proves the rest of the key is not further down a transcript we have
            # not read. The hit is kept for CONTAINMENT either way — the value is
            # registered for the rest of the session — and the honest thing to
            # withhold is the claim, not the protection.
            #
            # A hit graded this way therefore files NO notice at all, and that is a
            # stated limit rather than an oversight: both notice texts make a
            # containment claim ("nothing entered your context" / "it was contained
            # at the tool"), and the reason the claim is withheld here is that the
            # key's extent is unknown — so neither text would be true. Raising it
            # needs a third, claim-free wording, which is a product decision rather
            # than something to bolt onto this change (agent review R1, finding 3).
            marked.append(replace(hit, complete=False, exposed=exposed))
        else:
            marked.append(hit)
    return marked


#: A mask followed by a QUOTE and more credential-shaped characters is an
#: INCOMPLETE mask: the rule's value class stopped at the quote while the credential
#: continued, so the rest of the credential stayed readable under a notice that said
#: it had been masked. Three review rounds found this in a different rule each time,
#: which is why it is closed STRUCTURALLY rather than by widening one more class:
#:
#: **A credential does not end at a quote.** The tail is masked too, and the
#: lookahead requires a real delimiter after it (whitespace or one of
#: `,;:)]}&?=<>|`), so a quote that genuinely delimits a value
#: (`password: "[redacted]"`) is left where it is and nothing else is touched.
_INCOMPLETE_MASK_RE = re.compile(
    # The run is CREDENTIAL MATERIAL, not punctuation: `"}` after a mask is a JSON
    # closing quote and brace, and masking it damaged a body the client hands to a
    # human (measured on `test_error_body_redaction`). Only word characters and the
    # symbols a credential is spelled with may extend a mask.
    r"\[redacted\](['\"])(?:,[\w.~+/=@%$!:-]+)?([\w.~+/=@%$!:-]+(?:['\"][\w.~+/=@%$!:-]+)*)"
    r"(?=['\"]?(?:[\s,;:)\]}&?=<>|]|$))"
)


#: The mirror case: a mask whose LEFT side is a readable run followed by a quote
#: (``_authToken=`` then a readable run and a closing quote). The run is credential
#: material the rule could not see, and it is masked for the same reason as the tail.
_INCOMPLETE_MASK_LEFT_RE = re.compile(
    # `^` as well as a delimiter: a credential at the start of a line has nothing
    # before it, and that is where a prefix-orphaning split lands most often.
    # The run must not be an assignment NAME: `AWS_ACCESS_KEY_ID='AKIA…'` is a name
    # the operator (and this session's own notice) needs to see, and swallowing it
    # also left the quoting unbalanced. An env-var-style name — capitals, digits and
    # underscores — is excluded; a token prefix like `github` or `dckr_` is not.
    r"(?:(?<=[\s,;:(\[=])|^)(?![A-Z][A-Z0-9_]*\b)([\w.~+/=@%$!:-]+)(['\"])\[redacted\]"
)


def _close_partial_masks(text: str) -> str:
    """Close partial masks without a long GIL-held scan of an ordinary paste.

    Both patterns REQUIRE the literal marker. Skipping a marker-free string
    is therefore equivalent, not a heuristic credential filter. This matters
    to Saver's off-loop projection: the old left-pattern scan held the GIL for
    48 ms on a 1.1 MiB paste even when no mask existed, stalling the loop from
    its worker thread (PR #3078, S-1 follow-up).

    For a long masked paste, only this cleanup is split at LF boundaries.
    Neither pattern consumes LF: their material classes exclude it, and the
    only whitespace tests are lookarounds. At a cut, ``^`` is equivalent to
    the original preceding LF, and the right delimiter still sees that LF
    because it stays in the chunk. The multiline credential rules still run
    on WHOLE text before this function; chunking those would leak split keys.
    A single long line is deliberately not split: its mask can span any
    arbitrary byte boundary, so there is no correctness-preserving hard cap.
    """
    if REDACTION_MARKER not in text:
        return text
    if len(text) <= 64 * 1024:
        return _close_partial_mask_chunk(text)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = text.find("\n", start + 64 * 1024)
        end = len(text) if end < 0 else end + 1
        chunks.append(_close_partial_mask_chunk(text[start:end]))
        start = end
    return "".join(chunks)


def _close_partial_mask_chunk(text: str) -> str:
    if REDACTION_MARKER not in text:
        return text
    for _ in range(3):
        closed = _INCOMPLETE_MASK_RE.sub(REDACTION_MARKER, text)
        closed = _INCOMPLETE_MASK_LEFT_RE.sub(REDACTION_MARKER, closed)
        if closed == text:
            break
        text = closed
    return text


def _mask_with_recorded_hit(
    shape: Shape,
    match: Match[str],
    hits: list[ShapeHit],
    reject: "Callable[[str, str, Match[str]], bool] | None" = None,
) -> str:
    """Record one match's hit and render its mask — the two halves ONE scan drives.

    **Why one pass and not two.** ``_run_shapes`` used to run ``finditer`` to collect a
    rule's hits and then ``sub`` to apply the same rule: two full scans of the text per
    unguarded rule, so an anchored line paid 30 rules x 2 passes + the guarded rules'
    own scans. Measured on an anchored line, the ``sub`` half that survives here is
    52.1% of the pair's regex work (27.52 us of 52.85 us), and the removed half found
    exactly the matches the surviving one finds.

    **Hit ORDER is load-bearing, and this is why the merge is not a rewrite.** The
    recorded order decides WHICH credentials are contained, not merely how they are
    listed: ``VariableStore._register_shape_hits`` walks ``hits`` in order and stops
    registering distinct values at ``MAX_DETECTED_REGISTRATIONS``, so a reordered hit
    list registers a different set of secrets for the rest of the session. It also
    fixes the label order of the containment notice (``shape_report`` keeps first
    appearance) and the value order the survival index grades. ``re.sub`` invokes a
    callback left to right over the non-overlapping matches of ONE scan of the
    original string, which is the order ``finditer`` yields over that same string — so
    the two are the same sequence by construction, and the string the matches describe
    is the same one, immutably, because the substitution has not been applied yet.
    ``tests/unit/secrets/test_shape_scan_equivalence.py`` asserts the text AND every
    hit's bytes and order against the two-pass implementation.

    The mask itself is rendered exactly as ``sub`` rendered it before: a template goes
    through ``match.expand`` (the same expansion ``sub`` applies to a string
    replacement), and rules whose replacement is a CALLABLE keep calling it.
    """
    value = _hit_value(shape, match)
    if value and reject is not None and reject(shape.label, value, match):
        # A rejected match is NOT a mask and NOT a hit: the span keeps its own
        # bytes, which is what makes the confidence floor safe for text that is
        # CODE (see :func:`scrub_shapes_for_arguments`).
        return match.group(0)
    if value:
        hits.append(_make_hit(shape, match, value))
    # A hit is recorded for every mask, whatever the value's length: the FLOOR
    # decides what is worth registering, not what is worth REPORTING. Gating the
    # record on it silenced the notice for a short-but-real credential (a
    # 5-character DSN password, a 7-character `-pass` value): masked in the text,
    # no hit, no row, no containment — the silent half of this whole PR.
    replacement = shape.replacement
    if callable(replacement):
        return replacement(match)
    # ``replacement`` is ``Callable | str``; the type checker cannot carry the
    # ``callable`` narrowing through to here, so the assertion states what the
    # branch above already established — the same shape ``_run_shapes`` uses for
    # ``shape.replacement is not None``.
    assert isinstance(replacement, str)
    return match.expand(replacement)


def _run_shapes(
    shapes: tuple[Shape, ...],
    text: str,
    hits: list[ShapeHit],
    reject: "Callable[[str, str, Match[str]], bool] | None" = None,
    context: str = "",
) -> str:
    """Apply one group of rules, in table order."""
    for shape in shapes:
        if shape.guard is not None:
            shape_context = context if shape.label == "vendor-prefixed-token" else ""
            text = _apply_guarded(shape, text, hits, reject, context=shape_context)
            continue
        # ``__post_init__`` guarantees one of the two is present; the checker
        # cannot see through that, so the assertion states it here as well.
        assert shape.replacement is not None
        # The callback is bound to this rule and this hit list for the length of one
        # ``sub``, which is synchronous — so the loop variable cannot be rebound
        # under it, and the default argument is belt and braces for a later edit that
        # defers the call. One closure per rule per TEXT, not per line: `_run_shapes`
        # runs once per anchored line of a tool result.
        text = shape.pattern.sub(_recorder(shape, hits, reject), text)
    return _close_partial_masks(text)


def _recorder(
    shape: Shape,
    hits: list[ShapeHit],
    reject: "Callable[[str, str, Match[str]], bool] | None" = None,
) -> Callable[[Match[str]], str]:
    """The ``re.sub`` callback for one rule: record the hit, return the mask.

    A factory rather than a nested ``def`` in the loop above so that the closure is
    built in one place and the rule/``hits`` binding is explicit rather than captured
    from a loop variable. ``reject`` carries the caller's confidence floor through to
    the callback — with the MATCH that produced the value, since the floor can depend
    on the matched name and separator — and a rejected match returns its own bytes.
    """

    def record(match: Match[str]) -> str:
        return _mask_with_recorded_hit(shape, match, hits, reject)

    return record


#: Cheap necessary conditions for the whole table, as lowercase substrings.
#:
#: **Why a gate at all.** Every rule is a full scan of the text, and CPython's
#: regex engine costs ~30 ns per character scanned: twenty-three ungated rules
#: measure 1.3 µs per input byte — 5 s of loop-thread CPU for a 4 MB tool result,
#: and more than the live pipe's whole CPU budget for a 64 KB chunk. The gate is
#: one compiled alternation, so ordinary text (a build log, a directory listing,
#: a JSON payload) pays ~0.03 µs per byte and none of the table runs.
#:
#: A SUBSET is not enough — a missing anchor would silently stop a rule from
#: firing — so ``test_every_positive_case_trips_the_gate`` asserts that every
#: positive corpus case carries at least one anchor, and adding a rule without
#: one fails loudly there rather than in production.
_SHAPE_ANCHORS: tuple[str, ...] = (
    "://",
    "-----begin",
    "key",
    "token",
    "secret",
    "password",
    "passwd",
    "pwd",
    "credential",
    "dsn",
    "bearer",
    "basic",
    "cookie",
    "machine",
    "sig",
    "auth",
    "curl",
    "docker",
    "-pass",
    "mysql",
    "psql",
    "pg_dump",
    "pg_restore",
    "mongo",
    "clickhouse-client",
    "redis-cli",
    "influx",
    "hooks.slack.com",
    # The compound credential NAMES of ``_is_compound_credential_name`` that carry
    # none of the words above (``\u2026_CREDENTIALS_JSON`` is gated by ``credential``).
    "account_json",
    "account-json",
    "webhook",
    "mrva-",  # minerva-api-key
    # Bare issuer tokens, whose rules have no name to anchor on. Each group
    # names the rule it gates; a prefix added to one of those patterns without a
    # line here is the defect `_VENDOR_ANCHORS` was derived to make impossible
    # for the vendor rule (B-1), and the corpus test
    # `test_every_rule_that_fires_trips_the_gate` catches the rest.
    "ghp_",  # github-token
    "gho_",  # github-token
    "ghs_",  # github-token
    "ghu_",  # github-token
    "ghr_",  # github-token
    "github_pat_",  # github fine-grained token
    "akia",  # aws-access-key-id
    "asia",  # aws temporary access key id
    "aiza",  # google-api-key
    "ya29",  # google-oauth-token
    "eyj",  # jwt
    "xox",  # slack-token
    "sg.",  # sendgrid-key
) + _VENDOR_ANCHORS


#: Answers "could anything in the table match?" — cheaply, and that is the whole
#: design constraint. The obvious form, one compiled alternation of the anchors,
#: is the WRONG shape here: CPython's ``re`` has no multi-literal fast path, so an
#: alternation of 61 literals costs one attempt per alternative AT EVERY
#: POSITION — measured at 1.7 s for 730 KB of ordinary log text, i.e. worse than
#: the table it was meant to skip. ``str.__contains__`` is the C-level search the
#: engine does not do for us: 61 of them cost ~25 ms for the same text — the
#: count the alternation was measured against, and the tuple has since grown to
#: 75, which scales both sides of that comparison together and does not reopen
#: the choice. A MISS reaches the end of the table, which is the case worth
#: shaping the loop around; see the note under the signature for its cost.
def has_shape_anchor(text: str) -> bool:
    lowered = text.lower()
    # An explicit loop, not the equivalent ``any(anchor in lowered for anchor in
    # _SHAPE_ANCHORS)``: the generator spends a Python frame per anchor, and a CLEAN
    # line — every line of a build log, a directory listing, a JSON payload — tests
    # all 75 of them, so the frame is paid 75 times per line for a scan that finds
    # nothing. Measured over 20,000 clean log lines: 85.33 ms as a generator against
    # 49.19 ms here (1.73x), which is ~26 ms per MB of tool result on a pass that runs
    # on every one of them. The semantics are the ones `any` already had — stop at the
    # first anchor present, answer True — so the saving is the frames, not the order.
    for anchor in _SHAPE_ANCHORS:
        if anchor in lowered:
            return True
    return False


#: Rules whose shape can only be complete on one line, and the ones that can span
#: lines. Splitting them is what lets the gate run per line: a 40-line log with
#: one candidate line pays the table for that line only.
#: Blocks and anchored values are MULTILINE rules because their match spans a line by
#: construction (escaped newlines included). `gcp-service-account-value` must be here and
#: FIRST in the table: the marker rule matching the same value first would consume the
#: BEGIN marker and leave the value rule's guard looking at a value with no key material
#: in it, which is how the whole body stayed published after the rule was added (M6-1).
_MULTILINE_LABELS = frozenset(
    {
        "pem-private-key",
        "gcp-service-account-key",
        "gcp-service-account-value",
        "gcp-service-account-value-open",
    }
)
_MULTILINE_SHAPES = tuple(s for s in CREDENTIAL_SHAPES if s.label in _MULTILINE_LABELS)
_LINE_SHAPES = tuple(s for s in CREDENTIAL_SHAPES if s.label not in _MULTILINE_LABELS)

# A necessary condition, not a substitute for the patterns: PEM requires the
# case-sensitive label, while all three service-account patterns require the
# case-insensitive field name. Preserve Python re.I's Unicode case folding,
# including dotted/dotless I; lowercasing and a literal search is NOT equivalent.
_MULTILINE_ANCHOR_RE = re.compile(r"PRIVATE KEY|(?i:private[_-]?key)")


def _has_multiline_shape_anchor(text: str) -> bool:
    """Bound each GIL-held anchor scan; never truncate the eventual match.

    The longest anchor is eleven characters. Twelve characters of overlap is
    enough to recognise an anchor at every cut without changing its spelling.
    This removed three 15–19 ms full-paste scans from Saver's cold projection
    (S-1), in addition to the partial-mask cleanup's 48 ms no-op scan.
    """
    window = 64 * 1024
    return any(
        _MULTILINE_ANCHOR_RE.search(text, start, min(len(text), start + window + 12))
        for start in range(0, len(text), window)
    )


def _apply_guarded(
    shape: Shape,
    text: str,
    hits: list[ShapeHit],
    reject: "Callable[[str, str, Match[str]], bool] | None" = None,
    context: str = "",
) -> str:
    """Run one guarded rule: the pattern proposes, the guard decides.

    The guard runs only where the pattern matched, so a rule whose condition
    cannot be expressed cheaply (does this identifier END in a credential word?
    does this URL actually carry a credential?) costs nothing on the ordinary
    text that makes up almost every result. See :attr:`Shape.guard`.

    A rejected span is re-scanned from ONE CHARACTER IN, not past its end, and
    that is not a detail: the cheap name pattern happily matches a name that is
    really somebody else's argument — ``--from-literal=password=hunter2`` matches
    with the name ``--from-literal`` and the value ``password=hunter2`` — and
    resuming past it would swallow the genuine assignment sitting inside the
    span. Measured: the corpus's ``--from-literal=password=…`` and
    ``vault kv get …: password=…`` cases both stopped masking.
    """
    guard = shape.guard
    group = shape.secret_group
    assert guard is not None and group is not None  # guarded rules only

    pieces: list[str] = []
    cursor = 0
    base = len(context)
    haystack = context + text
    search_from = base
    matched = False
    while True:
        match = shape.pattern.search(haystack, search_from)
        if match is None or match.start() >= base + len(text):
            break
        if not guard(match):
            search_from = match.start() + 1
            continue
        value = _hit_value(shape, match)
        if value and reject is not None and reject(shape.label, value, match):
            # Re-scan from ONE CHARACTER IN, exactly like a guard rejection below:
            # the rejected span may still CONTAIN a genuine assignment (the cheap
            # name pattern's greedy reach is the same hazard), and resuming past the
            # whole match would swallow it.
            search_from = match.start() + 1
            continue
        if value:
            hits.append(_make_hit(shape, match, value))
        # Keep everything before the credential, mask the credential: an
        # assignment keeps its name and separator, a URL-valued name keeps the
        # name, and the credential inside the value is what goes.
        start = match.start() - base
        end = match.end() - base
        pieces.append(text[cursor:start])
        # Keep the text AFTER the credential too: a rule may end its match on a
        # delimiter it must not eat (the closing quote of a JSON value). Dropping it
        # silently unquoted the output (`…[redacted], "other": "value"}`).
        matched = match.group(0)
        pieces.append(
            matched[: match.start(group) - match.start(0)]
            + REDACTION_MARKER
            + matched[match.end(group) - match.start(0) :]
        )
        cursor = end
        search_from = match.end()
        matched = True
    if not matched:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _hit_value(shape: Shape, match: "re.Match[str]") -> str:
    """The credential a match carries, for registration as a session redaction.

    ``secret_group`` where the table names one, the whole match otherwise — and
    the whole match is the credential exactly for the rules that exist to find a
    bare token or a PEM block. A group that the pattern does not have is a table
    typo, not a runtime state, and yields "" (nothing registered) rather than an
    exception: this pass runs on the result path, where raising turns a tool
    result into a tool crash.
    """
    if shape.secret_group is None:
        return match.group(0)
    try:
        return match.group(shape.secret_group) or ""
    except IndexError:  # pragma: no cover - a table typo, not a runtime state
        return ""


def scrub_shapes(text: str) -> str:
    """Mask every credential-shaped value in ``text``. Patterns only.

    The pattern pass alone, for callers that have no value list to offer (a
    command's own arguments, a notice line). See :func:`scrub_secrets` for the
    composed pass, which is what a tool result should go through.
    """
    scrubbed, _ = scrub_shapes_with_hits(text)
    return scrubbed


def scrub_secrets(text: str, values: Iterable[Optional[str]] = ()) -> str:
    """Remove known credential VALUES, then credential SHAPES, from ``text``.

    The composed pass, and the one every model-visible surface should use.

    Exact values first, longest first, so a value that is a prefix of another
    cannot leave a tail behind; empty and ``None`` entries are skipped, because
    replacing the empty string would insert the marker between every character.
    Then the shapes, which catch what the session was never told — the case this
    module exists for (see the module docstring).
    """
    return scrub_secrets_with_hits(text, values)[0]


def scrub_secrets_with_hits(
    text: str, values: Iterable[Optional[str]] = ()
) -> tuple[str, list[ShapeHit]]:
    """
    :func:`scrub_secrets`, plus the shapes that fired.

    The caller that needs the labels (a session reporting WHY a tool result was
    rewritten) and the caller that needs the matched VALUES (a store registering
    them for containment) both read this, so neither can observe a mask without
    the same rule having produced it.
    """
    return scrub_shapes_with_hits(scrub_values(text, values))


#: Rules whose match is evidence of a credential BY ITS OWN SPELLING — a DSN's
#: ``user:password@``, a ``Bearer`` token, a PEM block, a vendor prefix — with no
#: name-driven guess involved. A hit from one of these keeps its mask in the
#: ARGUMENT pass regardless of the confidence floor below: the rule already knows
#: what it is looking at, and the floor exists only to stop guesses.
_ARGUMENT_EVIDENCE_LABELS = frozenset(
    {
        "authorization-basic",
        "authorization-basic-bare",
        "authorization-bearer",
        "authorization-bearer-bare",
        "aws-access-key-id",
        "client-inline-password",
        "cookie-header",
        "curl-user-credential",
        "docker-config-auth",
        "docker-login-password",
        "dsn-password",
        "dsn-password-plain",
        "dsn-password-truncated",
        "gcp-service-account-key",
        "gcp-service-account-key-id",
        "gcp-service-account-value",
        "gcp-service-account-value-open",
        "github-pat",
        "github-token",
        "google-api-key",
        "google-oauth-token",
        "jwt",
        "netrc-password",
        "npmrc-auth-token",
        "openssl-pass-phrase",
        "pem-private-key",
        "sendgrid-key",
        "slack-token",
        "slack-webhook-url",
        "stripe-key",
        "vendor-prefixed-token",
    }
)


def _carries_credential_evidence(value: str) -> bool:
    """Whether a matched value at least LOOKS like a credential, not like a word.

    The floor the ARGUMENT pass adds on top of the releases: a credential almost
    always carries an uppercase letter, a digit or a symbol, or is long. A bare
    lowercase word (``swordfish``, a flag value, a mode name) does not — and in
    text that is CODE, masking one is a rewrite of the program.

    Deliberately conservative in the failing direction: a real credential that is a
    short lowercase word is not masked by this pass. It is still masked by the
    exact-value pass once the session knows it, and by every spelling-evidence rule.
    """
    if len(value) >= 20:
        return True
    return any(char.isupper() or char.isdigit() or not char.isalnum() for char in value)


#: The NAMES of the two groups both ``credential-assignment`` spellings capture:
#: the assigned NAME and the SEPARATOR (with any quote before it). The table states
#: the layout where the two rules are defined — name, separator, opening quote,
#: value — and the hooks read it by NAME under this label, so a rule that reused the
#: label with a different layout fails loudly at its first match (``IndexError`` on
#: a group the match does not have) instead of reading the wrong bytes and silently
#: releasing a credential (agent review R3-5).
_ASSIGNMENT_NAME_GROUP = "name"
_ASSIGNMENT_SEPARATOR_GROUP = "separator"


def _is_typed_credential_assignment(label: str, match: Match[str]) -> bool:
    """Whether this match TYPED a credential into the command rather than naming one.

    The distinction the argument pass has to draw between a NAME and a CREDENTIAL
    TYPED INTO A COMMAND, taken from the match the rule made rather than from the
    value, because the value cannot carry it: a Secret name and a passphrase are
    both a lowercase hyphen phrase on the right of a name-driven rule, and the two
    must go opposite ways.

    What decides it is the rule's own context:

    * ``cli-credential-flag`` — the flag's guard ALREADY judged the argument
      (:func:`_flag_value_guard` releases a store NAME, a ``NAME[=VAR]``
      placeholder and usage-string syntax), so a hit is a credential typed after
      the flag and only WHITESPACE binds it. Reading a separator here would say
      "no operator" and hand the passphrase to the DNS release (agent review
      R3-1: the three space-separated rows — mysql's ``--password``, psql's
      ``--password`` and ``lop secret run --token`` — were published in the
      retained copy where ``main`` masked all three, while the ``=`` spelling
      stayed masked because its re-scan reaches an inner assignment). The
      ``--secret`` store-NAME readings are untouched: the env-name spelling never
      reaches this hook at all (the guard releases the value, so there is no hit),
      and a kebab name is read as a reference by :func:`_flag_is_typed`;
    * ``credential-assignment`` — the ASSIGNMENT OPERATOR plus the name beside it:
      an operator carrying ``=`` (``=``, ``:=``) TYPES a value into the command — an
      environment assignment, a CLI flag, a ``--from-literal=...`` — and under a
      STRONG name (:func:`is_strong_credential_name`) that value is a credential and
      stays masked; a ``:`` operator LABELS an entry (a dict field, a YAML key, the
      ``secret:`` line the secret sink prints), which is a REFERENCE the agent has
      to be able to read and re-run.

    The flag forms arrive here by a RE-SCAN, not by a different rule:
    ``--from-literal=password=<value>`` first matches with the name
    ``--from-literal``, that rule's guard refuses it as a name with no credential
    reading, and the scan resumes one character in on ``password=<value>`` — so the
    name and separator read here are the INNER assignment's, which is the one that
    types the credential.
    """
    if label == _CREDENTIAL_FLAG_LABEL:
        return _flag_is_typed(match)
    if label != _ASSIGNMENT_LABEL:
        return False
    name = match.group(_ASSIGNMENT_NAME_GROUP) or ""
    separator = match.group(_ASSIGNMENT_SEPARATOR_GROUP) or ""
    if _is_store_entry_flag(name):
        # The QUOTED spelling of this rule is what matches the ``=`` form, and
        # ``--secret`` on its own is a strong credential name — so without this the
        # operator spelling of the argument :func:`_flag_is_typed` releases was
        # masked and promoted here, one verdict per binder rather than per argument
        # (agent review R4-1).
        return False
    return "=" in separator and is_strong_credential_name(name)


def _reject_argument_shape_hit(label: str, value: str, match: Match[str]) -> bool:
    """Whether a shape hit must be left BYTE-IDENTICAL in text that is CODE.

    The argument pass's one judgement, applied through
    :func:`scrub_shapes_with_hits`'s ``reject`` hook. It releases, in order:

    1. a code keyword or an identifier-shaped name — a value the table read as a
       credential only because a credential word sat beside it;
    2. for a rule in :data:`_ARGUMENT_EVIDENCE_LABELS`, nothing else: its own
       spelling is the evidence, so a JWT (which also parses as a dotted path), a
       short DSN password or a lowercase vendor tail is still masked;
    3. otherwise any value :func:`_value_is_not_a_credential` releases for itself
       (an expression, a path, a type name, a word under a weak name);
    4. a value spelled in the full DNS grammar — a name, not a credential — UNLESS
       the MATCH shows a credential typed into the command
       (:func:`_is_typed_credential_assignment`). A hyphen is STRUCTURE in a name,
       not the credential alphabet, so ``secret: <object name>`` is left
       byte-identical in arguments; without this the hyphen counted as evidence and
       the command the agent was about to run was rewritten. The value's own shape
       cannot make that call: the round that released the whole grammar also
       released ``export DB_PASSWORD=``, ``mysql --password=`` and
       ``--from-literal=password=`` — a real credential left in the retained
       copy and in every replayed request, where the parent masked it (agent review
       R2-2). Execution safety is no justification: the executed call keeps its own
       object either way, so that release only put plaintext at rest;
    5. otherwise, for a NAME-DRIVEN rule, a value that carries no credential
       evidence — the bare lowercase word the brief names, which in a command is far
       more often a mode, a branch or a flag value than a secret.

    ACCEPTED RESIDUAL, of the same family as the one
    :func:`_is_identifier_shaped_name` states: a DNS-shaped value in a ``:``
    context is released even under a strong name, because a colon LABELS an entry
    rather than binding one. That carrier is not only a file the agent edits — a
    JSON/JSON-ish body typed into a command is in the same class, and it is the one
    place a credential typed into a command is still kept verbatim:
    ``curl -d '{"password": "<hyphen phrase>"}'`` retains its value in the copy
    the transcript persists while the result pass masks the same text (agent
    review R3-3). Narrowing that needs a JSON-aware rule: the ``:`` is genuinely
    ambiguous between an entry's key and a body's field, and the value's spelling
    does not separate them. The released value is still masked by the result pass
    and by every spelling-evidence rule, and the exact-value pass contains it once
    the session knows it.
    """
    if not value:
        return False
    if _is_code_keyword_value(value) or _is_identifier_shaped_name(value):
        return True
    if label in _ARGUMENT_EVIDENCE_LABELS:
        return False
    if _value_is_not_a_credential(value, name="", strong=True):
        return True
    # The WHOLE DNS grammar, not only the qualifier vocabulary the release in
    # :func:`_is_identifier_shaped_name` uses: that vocabulary is about a MASK in a
    # result, where a Secret name outside it may still be masked once. This pass
    # rewrites the program the harness executes, so the narrower question — can this
    # be a credential at all? — has to be answered for every name, and
    # ``_carries_credential_evidence`` answers it wrong: every hyphen in a k8s
    # Secret name reads as a credential symbol. The MATCH is what separates the two
    # readings; see :func:`_is_typed_credential_assignment`.
    if _is_dns_name(value):
        return not _is_typed_credential_assignment(label, match)
    return not _carries_credential_evidence(value)


def scrub_shapes_for_arguments(text: str) -> str:
    """The shape pass with a VALUE-level confidence floor, for text that is CODE.

    WHY THIS EXISTS (session 6ccea512c372, 2026-10-21): tool-call ARGUMENTS are
    executed. They are not prose and not tool output — they are the program the
    agent wrote, and the retained copy of them is what the transcript persists and
    what every later provider request replays. Running the tool-result pass over
    them let one false positive (a Python keyword read as an assignment
    value) rewrite the assistant's own code: the loop replayed the masked call and
    the model then wrote NEW cells copying the marker, which died with
    ``NameError: name 'redacted' is not defined``.

    So the heuristic judgements that are acceptable on a RESULT are not acceptable
    here: a keyword or a name-shaped value is left alone, a name-driven rule must
    also show a credential alphabet, and only the spelling-evidence rules mask on
    their own. What still masks is a credential TYPED INTO a command — a DSN, a
    ``Bearer`` header, a PEM block, a vendor token, ``-p<secret>`` — because those
    rules recognise the credential's spelling rather than guessing from a name.

    The table is not duplicated: this runs :func:`scrub_shapes_with_hits` with the
    rejection hook, and a rejected span is re-rendered from its own match bytes.
    """
    scrubbed, _ = scrub_shapes_with_hits(text, reject=_reject_argument_shape_hit)
    return scrubbed


# --- the exact-VALUE pass: WHICH SPELLINGS of a known value are masked ---------
#
# A known value used to be masked by its own bytes, and the incident this
# section was written for is why that is not enough: an agent that could not
# read a hostname the mask kept replacing printed it REVERSED
# (``moc.avrenimog.aq.ppa-aq``) and the reversal walked straight past the mask.
# The control here is an output FILTER, so transforming the value before
# printing it defeats the filter for exactly as long as the filter knows one
# spelling of it.
#
# The fix is a CLOSED SET OF SPELLINGS per value — the cheap transforms, each
# one deterministic and reversible by inspection — and deliberately not an
# entropy or "looks random" heuristic. See the note on :data:`CREDENTIAL_SHAPES`:
# such a rule cannot tell a credential from a build id, and a mask that eats
# build ids is one the operator learns to distrust.
#
# WHAT THIS DOES NOT COVER, stated rather than implied. This is a spelling list,
# not a decoder. A value put through a transform the list does not enumerate
# (rot13, a double base64, a byte-wise Caesar shift, an escape form nobody
# prints) still passes, and a value SHORTER than the floor below gets its
# permutations skipped entirely (its JSON escaping is still enumerated, under
# the second and separate SPELLING-length bound — see
# :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN`). Both residuals have the same shape as
# the shape table's own (see the module docstring): the pass narrows the gap, it
# does not close it.

#: The shortest value whose TRANSFORMED spellings are masked at all.
#:
#: A floor, not a tuning knob, and it comes from the other direction of this
#: same policy: over-masking is a defect. Every family below is a permutation of
#: the value, so the shorter the value, the likelier its permutation is a string
#: ordinary output already contains — the reversal of an eight-character value
#: is a real English word often enough (``atled``/``delta``), and a two-byte hex
#: spelling is a plausible run in any hex dump. Masking those by accident blinds
#: the agent to ordinary tool output, which is the failure this module's
#: negative corpus exists to prevent.
#:
#: 12 is chosen against what a credential LOOKS like rather than against a
#: computed probability: the shortest real API key, session token or password
#: worth registering is far longer. What the floor costs is bounded and
#: understood — a six-character registered value still has its verbatim spelling
#: masked by the pre-existing rule, unchanged; only its permutations are
#: skipped, so a value under the floor keeps its permutations unenumerated. One
#: family is NOT a permutation and is enumerated for it anyway, under a separate
#: bound: the JSON escaping of the value — see
#: :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN` for that bound and for why the two
#: cannot be one number.
_TRANSFORM_MIN_VALUE_LEN = 12

#: The shortest JSON-ESCAPED spelling a value BELOW the floor above may contribute.
#:
#: A second bound rather than a lowering of the first, because it answers a
#: different question. ``_TRANSFORM_MIN_VALUE_LEN`` is about a PERMUTATION of the
#: value colliding with ordinary output; this one is about how much escaped text a
#: collision would have to be before it is a plausible run in someone else's
#: document. One escape is a plausible run inside any JSON body (``\\u00e9`` is six
#: characters), so it never qualifies on its own; twelve characters is two escapes
#: at minimum, which is the shortest and weakest spelling this admits.
#:
#: **A bound is not a guarantee, and the risk it leaves is real rather than a
#: rounding-off.** These are VALUE-SPECIFIC sequences, so a collision means
#: ordinary output that happens to carry THIS value's escaping. Whether that
#: happens is a property of the corpus being read and of how short the needle is,
#: so no zero-collision claim is made at any length, and the shortest spelling this
#: bound admits is the one most likely to collide by construction. It is reachable
#: on the real path — a two-character registered value masked an unrelated escaped
#: document, one marker where the unpatched base produced none. The consequence is
#: OVER-masking, never a release, and it is strictly narrower than what the same
#: value already had: its verbatim spelling has no floor at all, so two adjacent
#: characters of ordinary text were already being rewritten before this family
#: existed. The sampled rates behind that reading are review evidence on the pull
#: request, deliberately not restated here — a product comment quoting a
#: simulation figure invites it to be read as a probability guarantee.
#:
#: The bound is on the SPELLING, not on the value, and the two are far apart: an
#: eight-character CJK value escapes to forty-eight characters. The COVERAGE
#: residual it leaves is stated rather than implied: a value whose escaping is
#: shorter than this keeps its verbatim spelling alone, so a one-character CJK
#: value (``\\u79d8``, six characters) is still unclosed here. The OVER-MASKING
#: residual is the at-the-bound collision above.
_SHORT_ESCAPE_MIN_SPELLING_LEN = 12

#: The separators a "characters spread out" spelling may be built from.
#:
#: ``sed 's/./& /g'``-style evasion inserts ONE uniform separator between every
#: character of the value, which is deterministically decidable — one spelling
#: per separator, and the set is closed and short. A MIXED run (a space after
#: one character, a dot after the next) is deliberately NOT in the set:
#: enumerating separator combinations is exponential in the value's length,
#: which is the shape a bounded policy has to refuse.
_SEPARATOR_RUN_SEPARATORS = (" ", "-", ".", ":", "\n")

#: A percent-escape and a ``\\uXXXX`` escape, for the case-swapped spellings.
#: Anchored on the escape's own introducer so the substitution can only ever
#: touch digits INSIDE an escape — an ordinary character of the value is left
#: exactly as the encoder wrote it (see :func:`_lowered_escape_digits`).
_PERCENT_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_UNICODE_ESCAPE_RE = re.compile(r"\\u[0-9A-Fa-f]{4}")

#: The same escape with its introducer and its four hex digits in separate groups,
#: for the one rewrite that has to touch the digits and leave the ``\u`` alone —
#: see :func:`_uppercased_json_escape_digits` for what uppercasing the whole match
#: produces (it is not a JSON escape).
_UNICODE_ESCAPE_DIGITS_RE = re.compile(r"(\\u)([0-9A-Fa-f]{4})")


def _lowered_escape_digits(text: str) -> str:
    """``text`` with every escape's HEX DIGITS lowercased, and nothing else.

    Only the digits: a percent-encoded spelling carries ordinary characters of
    the value beside its escapes (``quote`` leaves unreserved bytes alone), and
    lowercasing those would produce a string that is not a spelling of the value
    at all — over-masking a different string, which is a defect in this module.
    """
    return _PERCENT_ESCAPE_RE.sub(lambda match: match.group(0).lower(), text)


def _uppered_unicode_digits(text: str) -> str:
    """``text`` with every ``\\uXXXX`` escape uppercased, introducer included.

    The same discipline as :func:`_lowered_escape_digits` and for the same
    reason: ``json.dumps`` writes ``\\n``, ``\\"`` and ``\\\\`` with lowercase
    letters that are part of the escape's SPELLING, and uppercasing those would
    yield a string no encoder emits.

    **It uppercases the ``\\u`` as well as the digits, so what it returns is not a
    JSON escape** (``\\u00e9`` becomes ``\\U00E9``, which a decoder refuses). The
    family list below carries that string as a needle and is deliberately left as
    it is — those spellings are the floor's own and must not move — while the
    below-floor family, whose candidates have to decode back to their value, uses
    :func:`_uppercased_json_escape_digits` instead.

    **A TEXTUAL rule, so it is correct only where the ``\\u`` introducers it sees
    are real escapes.** A value carrying a LITERAL backslash-u sequence is escaped
    by ``json.dumps`` to ``\\\\uXXXX``, and the introducer this regex then finds is
    the SECOND backslash — the rewrite yields the escape of a different scalar.
    """
    return _UNICODE_ESCAPE_RE.sub(lambda match: match.group(0).upper(), text)


def _uppercased_json_escape_digits(text: str) -> str:
    """``text`` with every ``\\uXXXX`` escape's HEX DIGITS uppercased, ``\\u`` intact.

    The sibling of :func:`_uppered_unicode_digits`, and the reason it exists
    rather than that one being reused: that helper uppercases the whole match, so
    it rewrites the introducer too and emits ``\\U00E9`` — which is not a JSON
    escape, so no decoder accepts it and it is not a spelling of the value it was
    derived from. No encoder in this tree produces that form either, so where it
    is already used it is a needle that can only match text already carrying it;
    the floor's family list keeps it, because those spellings must not move, while
    the below-floor family — whose candidates have to decode back to their value —
    uses this function instead.
    """
    return _UNICODE_ESCAPE_DIGITS_RE.sub(
        lambda match: match.group(1) + match.group(2).upper(), text
    )


def _decodes_to_value(candidate: str, value: str) -> bool:
    """Whether ``candidate`` is a JSON string BODY that decodes to ``value``.

    The guard that stops a TEXTUAL rewrite being trusted as a spelling:
    ``json.loads`` is the decoder a reader of that output would use, so asking it
    is the same question the mask is answering. A candidate it refuses (a form no
    encoder produces) is not a spelling, and neither is one that decodes to a
    different string — masking that would rewrite text no session registered.
    """
    try:
        return json.loads('"' + candidate + '"') == value
    except ValueError:  # a candidate the decoder refuses is not a spelling
        return False


def _json_escape_spellings(value: str) -> list[str]:
    """The JSON-string spellings of ``value``, each verified to decode back to it.

    Both spellings an encoder emits for one scalar: the default ASCII-escaped
    interior (``json.dumps`` writes everything outside ASCII as ``\\uXXXX``) and
    the same with every escape's hex digits uppercased, which is what a
    hand-rolled encoder or an upper-casing tool leaves behind and is the same
    scalar either way (``\\u00E9`` and ``\\u00e9`` decode identically).

    The uppercased candidate is offered only when it SURVIVES the round trip.
    Two ways it can fail, both textual-rule failures rather than decoder ones:
    :func:`_uppercased_json_escape_digits` only ever rewrites digits, but a value
    carrying a LITERAL backslash-u sequence has that sequence rewritten instead of
    an escape (``json.dumps`` escapes the value's own backslash first, so the
    ``\\u`` the regex finds is content, not an introducer), which yields the
    escape of a DIFFERENT scalar; and the decoder refuses anything that is not an
    escape at all. Either would be a needle for text this session never
    registered — masking it is the over-masking defect — so a candidate that does
    not decode to ``value`` is dropped.

    Deliberately narrower than the family list at or over the floor: the
    ``ensure_ascii=False`` interior is not here (for a value needing no escaping
    it IS the value, and for one that does it is a spelling no producer in this
    tree emits), nor are the reversal, base64, hex, percent or separator-spread
    families, whose PERMUTATIONS stay behind the value floor.
    """
    escaped = json.dumps(value)[1:-1]
    candidates = [escaped, _uppercased_json_escape_digits(escaped)]
    return [candidate for candidate in candidates if _decodes_to_value(candidate, value)]


def _below_floor_forms(value: str) -> tuple[str, ...]:
    """The spellings a value BELOW the transform floor gets, longest first.

    Every family behind the floor stays skipped — a short value's reversal,
    base64, hex, percent and spread spellings are strings ordinary output already
    contains, which is the whole reason the floor exists. ONE family is a
    different kind of thing and is enumerated anyway: the JSON ESCAPING of the
    value, which is not a permutation but the value's own bytes written the way
    every JSON producer writes them. It is the case the floor left open where a
    short value still travels — a multi-byte value (CJK, Cyrillic, Devanagari), a
    newline, a quote — arriving in a tool result as a ``\\uXXXX`` run while the
    session holds only the verbatim bytes.

    Two bounds hold that widening back, neither of them a guarantee: only a
    spelling of at least :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN` characters is
    offered, and each one must decode back to the value
    (:func:`_json_escape_spellings`). What the spelling bound still admits — an
    unrelated document carrying this value's escaping — is measured beside that
    constant rather than claimed away. The verbatim spelling is always masked,
    unchanged.
    """
    forms = [value]
    forms += [
        spelling
        for spelling in _json_escape_spellings(value)
        if len(spelling) >= _SHORT_ESCAPE_MIN_SPELLING_LEN
    ]
    # The same de-duplication and longest-first rule as the full family list
    # below, for the same reasons (a shorter spelling that is a prefix of a longer
    # one must not run first and leave the longer one's tail on screen).
    unique = dict.fromkeys(form for form in forms if form)
    return tuple(sorted(unique, key=len, reverse=True))


def credential_forms(value: str) -> tuple[str, ...]:
    """Every spelling of ``value`` the exact-VALUE pass masks, longest first.

    The list is CLOSED and bounded, and both properties are load-bearing: this
    runs over every settled tool result, so a policy whose cost grows with the
    text it is handed is one review rejects (see :func:`scrub_values` for the
    measurement and the bound).

    **Longest spelling first**, which is the same rule the value list itself
    carries one level up: a shorter spelling that happens to be a prefix of a
    longer one must not run first and leave the longer one's tail on screen.

    The families, and why each is a SPELLING rather than a guess:

    * the verbatim value and its REVERSAL — the evasion measured in production;
    * base64 in all four spellings a command may produce: standard and URL-safe,
      each padded and unpadded;
    * hex, lower and upper case;
    * the three SPACED hex spellings the dump tools actually print — single-space
      byte pairs (``hexdump -C``, ``' '.join(f'{b:02x}' …)``), double-space byte
      pairs (``od -An -tx1``'s column layout) and ``xxd``'s DEFAULT 2-byte
      grouping. ``xxd -p`` is the contiguous form above; plain ``xxd`` is not,
      and a dump is a real accident path (``lop secret get X | xxd``);
    * hex behind a backslash escape (``\\x71``, ``\\x7A``), which is what
      ``repr``, ``xxd -p | sed`` and a shell ``printf`` leave behind;
    * percent-encoding, both the path form (``%20``) and the form-value form
      (``+``), each also with its escape digits lowercased (``%2f`` — the two
      cases are the same encoding, and which one a command emits is a librarian
      choice: ``urllib`` uses upper, hand-rolled encoders use lower);
    * JSON string escaping, both the ASCII-escaped form (``\\u00e9``) and the
      raw-Unicode form, the first also with its digits uppercased;
    * the characters of the value spread by one uniform separator;
    * **below the floor, only the JSON ESCAPING of the value** — the families
      above stay behind the floor, and that one is enumerated under the separate
      SPELLING-length bound (:data:`_SHORT_ESCAPE_MIN_SPELLING_LEN`).

    A value shorter than :data:`_TRANSFORM_MIN_VALUE_LEN` gets its verbatim
    spelling, plus its JSON escaping when that escaping is at least
    :data:`_SHORT_ESCAPE_MIN_SPELLING_LEN` characters and decodes back to the
    value — see both constants for why the two bounds are separate numbers.

    **What the families still do not reach, stated rather than implied.** A hex
    dump of a value longer than one ``xxd`` line (16 bytes) is broken by the
    tool's own line wrap — a newline plus an 8-digit offset prefix every 16
    bytes — so no contiguous needle spans it; and MIXED-case hex digits inside
    one escape (``\\x71Ab``) are not enumerated, because enumerating them is
    2**k forms, which is the exponential shape this policy refuses. The pure
    lower and upper spellings, which is what encoders emit, are covered.
    """
    if not value:
        # The empty value has no spelling; returning ``("",)`` here would let a
        # direct caller put the marker between every character of every text.
        return ()
    if len(value) < _TRANSFORM_MIN_VALUE_LEN:
        return _below_floor_forms(value)
    raw = value.encode("utf-8")
    forms = [value, value[::-1]]
    standard = base64.b64encode(raw).decode("ascii")
    urlsafe = base64.urlsafe_b64encode(raw).decode("ascii")
    forms += [standard, standard.rstrip("="), urlsafe, urlsafe.rstrip("=")]
    hex_lower = raw.hex()
    forms += [hex_lower, hex_lower.upper()]
    pairs = [f"{byte:02x}" for byte in raw]
    forms += [
        " ".join(pairs),
        "  ".join(pairs),
        " ".join("".join(pairs[index : index + 2]) for index in range(0, len(pairs), 2)),
    ]
    forms += [
        "".join(f"\\x{byte:02x}" for byte in raw),
        "".join(f"\\x{byte:02X}" for byte in raw),
    ]
    quoted = urllib.parse.quote(value, safe="")
    quoted_plus = urllib.parse.quote_plus(value, safe="")
    forms += [quoted, quoted_plus, _lowered_escape_digits(quoted)]
    forms += [quoted_plus, _lowered_escape_digits(quoted_plus)]
    escaped_json = json.dumps(value)[1:-1]
    forms += [
        escaped_json,
        _uppered_unicode_digits(escaped_json),
        json.dumps(value, ensure_ascii=False)[1:-1],
    ]
    forms += [separator.join(value) for separator in _SEPARATOR_RUN_SEPARATORS]
    forms += _requoted_forms(value)
    # De-duplicated first: an alphanumeric value's URL-safe spelling IS its
    # standard one and its percent-encoded spelling IS itself, so without the
    # dedupe a plain value pays several whole-text searches for spellings it has
    # already tried. ``dict.fromkeys`` keeps insertion order, so the sort below
    # is deterministic for ties.
    unique = dict.fromkeys(form for form in forms if form)
    return tuple(sorted(unique, key=len, reverse=True))


def _requoted_forms(value: str) -> list[str]:
    """The spellings shells and Python print a value in when they RE-QUOTE it.

    Why: the bash and eval tools let a verbatim print of a stored value run
    masked (``harness/secret_sinks.py``), and `export -p`, `declare -p`,
    `set -x` xtrace and `repr()` print the value escaped whenever it holds a
    quote, `$`, a backslash or a backtick — most generated passwords and
    every JSON secret. The exact value no longer matched, so the whole value
    reached the result (QA round 1, Q1). Measured on this host for a
    printable-ASCII value: bash 3.2 and 5 `declare -p`/`export -p` (and
    `sh`'s `export -p`) use the double-quote escaping below, bash/zsh xtrace
    and zsh `export -p` the `'\\''` splice, dash the `'"'"'` splice, and
    `repr` its own. Only the INNER text is listed: the delimiters are not the
    value. A value with a newline, a tab or non-ASCII bytes gets ANSI-C
    `$'…'` quoting that differs between shell versions; that case is not
    enumerated here, and the bash tool refuses a re-quoting printer of such a
    value instead (``tools/builtin.py`` ``_preregister_printed_secrets``).
    """
    double_quoted = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
    )
    return [
        double_quoted,
        value.replace("'", "'\\''"),
        value.replace("'", "'\"'\"'"),
        repr(value)[1:-1],
    ]


def longest_redaction_form(values: Iterable[Optional[str]]) -> int:
    """The longest spelling any of ``values`` can be published as, in characters.

    For a caller that PUBLISHES a stream in chunks, this is the size of the tail
    it has to keep in hand: a spelling that straddles a cut begins no further
    back than this from the cut, so a chunker that retains this much can always
    find the straddling spelling and move the cut off it (:class:`StreamMasker`).
    It is a property of the VALUE SET, not of the text, which is what makes the
    window bounded by what the session knows rather than by what a command
    prints.

    It is NOT a whole-buffer bound and must not be described as one: the retained
    tail is this much PLUS the spelling it is holding off (window plus needle), so
    a value of N characters whose escaped spelling is 4N holds up to 4N plus the
    window. See :func:`stream_hold_window` for the window itself and
    :data:`_STREAM_HOLD_LIMIT` for the cap on the first term only.
    """
    longest = 0
    for value in values:
        if isinstance(value, str) and value:
            longest = max(longest, max(len(form) for form in credential_forms(value)))
    return longest


#: The cap on the WINDOW a chunker holds back (not on its buffer — see
#: :func:`stream_hold_window`).
#:
#: A bound on the first term of ``window + needle``, deliberately NOT a
#: value-length bound. A registered value is otherwise unbounded (a session can
#: register a pasted blob), and a chunker whose window grew with it would be one
#: a caller can wedge by registering a large one. 64 KiB is far above the longest
#: spelling a real credential has — a 32-character secret's backslash-escaped
#: form is 128 characters — and far below the retention caps the rest of the
#: pipeline uses.
_STREAM_HOLD_LIMIT = 65536


def stream_hold_window(values: Iterable[Optional[str]]) -> int:
    """How many characters a chunker must hold back for ``values``.

    ``min(longest_redaction_form(values), _STREAM_HOLD_LIMIT)`` — one function
    rather than the expression twice, because BOTH chunked surfaces must agree on
    the number: :class:`StreamMasker` for the eval worker's frames and
    ``tools/builtin._PipeRedactor`` for the bash live stream and the peekable job
    tail. A surface that holds a different amount publishes a spelling the other
    one would have held, which is how the bash pipe came to publish a multi-line
    registered value one line at a time (the round-1 blocker: 0 held windows on
    that side against a spelling that contains its own line terminator).

    The number this returns is the WINDOW, not the whole buffer: the buffer a
    caller needs is the window plus the spelling it is holding off.
    """
    return min(longest_redaction_form(values), _STREAM_HOLD_LIMIT)


def straddling_form_start(text: str, cut: int, forms: Sequence[str]) -> int:
    """The start offset of a spelling that straddles ``cut``, or ``-1``.

    A spelling that straddles a cut STARTS in ``[cut - len(form) + 1, cut)`` —
    it begins before the cut and ends after it — so the search is confined to
    that window plus the spelling's own length instead of scanning the buffer to
    its end. That confinement is what makes the rule affordable on an oversized
    registered value, where the unbounded scan dominated the per-read cost
    (round-1 review, F5).

    Returns the EARLIEST straddling start found, and the caller moves its cut
    there and re-checks: moving a cut back can put it inside a spelling that was
    previously clear, so both callers (``StreamMasker._safe_cut`` and
    ``tools/builtin._PipeRedactor._release_point``) run this to a fixed point.

    A one-character spelling is skipped: it cannot straddle a position. Neither
    can an empty one, which :func:`credential_forms` no longer produces.
    """
    for form in forms:
        length = len(form)
        if length <= 1:
            continue
        window_start = max(cut - length + 1, 0)
        # `end` is the last offset a whole match may END at, so it is
        # `cut - 1 + length`: a match starting one character before the cut needs
        # exactly that much room. `str.find` needs the whole needle inside
        # `[start, end)`, so passing anything less would hide the very match the
        # rule exists to find.
        window_end = cut + length - 1
        start = text.find(form, window_start, window_end)
        while start != -1 and start < cut:
            if start + length > cut:
                return start
            start = text.find(form, start + 1, window_end)
    return -1


class StreamMasker:
    """Mask known VALUES across a stream of chunks, without ever splitting one.

    **Why a window and not a per-chunk pass.** :func:`scrub_values` is a
    WHOLE-TEXT pass, and a stream is not one text. Mask each write independently
    and a value split across two writes is present in NEITHER half — no
    ``replace`` fires in either — so both halves are published and whatever reads
    them as one document has the value back. That is not hypothetical: the eval
    worker emits one frame per ``write``, the parent appends each frame to a
    background job's tail, and ``jobs(op='peek')`` JOINS them back into the one
    string the model reads.

    **The hold is a window and the cut is moved off a spelling.** Only the first
    ``len(pending) - hold`` characters are candidates for publication, where
    ``hold`` is :func:`longest_redaction_form` of the values currently
    registered, and the cut is then moved back to the start of any spelling that
    would straddle it — so a spelling is published whole and masked, or held
    whole, and never in two halves.

    ``hold`` alone is NOT sufficient, and this class does not pretend otherwise:
    a cut is a POSITION, so a spelling that begins before it and ends after it is
    split however much text is held back. The window is what bounds the search
    that moves the cut, and what bounds the buffer: ``pending`` never exceeds
    ``hold`` plus the longest spelling, and both terms come from what the SESSION
    knows rather than from what a caller writes. The bound is
    :data:`_STREAM_HOLD_LIMIT` characters at most, and the residual is the other
    side of it — a value whose longest spelling exceeds the limit is held by the
    limit and no further, so a spelling longer than that can still be split. The
    limit is a bound on the BUFFER, deliberately not a value-length bound, so a
    caller that needs an exact guarantee for one enormous value has to bound its
    own input instead.

    With no values registered the hold is zero and NOTHING is delayed: a stream
    that has touched no secret behaves exactly as it did before this class
    existed, which is the property that keeps it off the latency of ordinary
    output.

    Publication is DELAYED, never lost: ``push(..., final=True)`` releases the
    held tail, and a caller that drops it loses only streamed liveliness, because
    the settled text is scrubbed whole by :func:`scrub_values`.

    Deliberately values-only. The shapes pass is line-anchored and is not
    reachable from every process that streams a value (the eval worker has no
    session store), so a caller that HAS shapes should use the pipe filter in
    ``tools/builtin`` instead — this class is for the surfaces whose whole
    vocabulary is the values they registered.
    """

    def __init__(self, values: Iterable[Optional[str]] = ()) -> None:
        #: The registered values, longest first. Re-read per chunk by the caller
        #: (``refresh``), because a value can be registered DURING the stream.
        self.values: list[str] = []
        #: Every spelling of every registered value, longest first — the needles
        #: the cut rule is checked against. Derived here rather than per push so
        #: a stream pays for the spelling list once per registration change.
        self._forms: tuple[str, ...] = ()
        self._hold = 0
        self._pending = ""
        self.refresh(values)

    def refresh(self, values: Iterable[Optional[str]]) -> None:
        """Adopt a widened value set mid-stream.

        The hold can only GROW here, never shrink below what is already held
        back, for the same reason the bash pipe filter's can: ``pending`` is
        untouched, and a value that arrives at the same moment as the bytes it
        has to mask is resolved on the next ``push`` rather than released
        unmasked now.
        """
        current = sorted(
            {value for value in values if isinstance(value, str) and value},
            key=len,
            reverse=True,
        )
        if current == self.values:
            return
        self.values = current
        self._forms = tuple(
            sorted(
                {form for value in current for form in credential_forms(value)},
                key=len,
                reverse=True,
            )
        )
        # The SAME window the bash pipe filter sizes its hold from, through the
        # one function that computes it: two surfaces that disagree here publish
        # what the other one holds.
        self._hold = stream_hold_window(current)

    def push(self, text: str, *, final: bool = False) -> str:
        """Mask what may be published now; hold the rest until it is decidable."""
        self._pending += text
        if final:
            ready, self._pending = self._pending, ""
            return scrub_values(ready, self.values)
        cut = self._safe_cut()
        if cut <= 0:
            return ""
        ready, self._pending = self._pending[:cut], self._pending[cut:]
        return scrub_values(ready, self.values)

    def _safe_cut(self) -> int:
        """The largest prefix that cannot contain part of a spelling.

        The window is where the cut STARTS, not what makes it safe — see the
        class docstring — so the candidate is moved back to the start of any
        spelling that would straddle it. The same rule the bash pipe filter
        applies to a released chunk (``_PipeRedactor._release_point``), with the
        same fixed-point loop: moving the cut can put it inside a spelling that
        was previously clear, so the check is repeated until the cut stops
        moving.

        Nothing is cut when the hold already covers the whole buffer, and nothing
        is cut at all when no value is registered — the empty case is the one
        that must cost no latency.
        """
        if self._hold <= 0:
            return len(self._pending)
        cut = len(self._pending) - self._hold
        if cut <= 0:
            return 0
        while True:
            start = straddling_form_start(self._pending, cut, self._forms)
            if start < 0:
                return cut
            cut = start

    @property
    def withheld(self) -> int:
        """Characters held back right now — the live card's 'pending' reading."""
        return len(self._pending)


#: The letters a word-like value is delimited by. ASCII only, on purpose, on BOTH
#: sides of the decision (see :func:`_is_word_like`).
_ASCII_LETTER_CLASS = "A-Za-z"


def _is_word_like(value: str) -> bool:
    """Whether ``value`` is a plain ASCII word: letters only, no digit, symbol or space.

    **Why the exact-value pass distinguishes these at all (2026-10-09, the display
    half of the edit-corruption loop).** A registered value is matched as a
    SUBSTRING, which is right for anything with a digit, a symbol or mixed shape:
    such a string is a credential wherever it appears, including glued into a
    longer token. A plain word is the opposite case. ``PASSWORD=synthetic`` is
    registered (:func:`is_registerable_component` needs only length), and a
    substring match then rewrote ordinary prose — ``a synthetic store`` became
    ``a [mask] store`` and ``unsynthetically`` became ``un[mask]ally`` — in tool
    output the model reads and copies back into source files, which is how a
    mask ends up on disk. Matching a word-like value on WORD BOUNDARIES
    (:func:`_word_pattern`) keeps it masked wherever it stands alone and stops it
    mangling larger words.

    **The accepted residual, stated here and pinned in the tests:** a plain-word
    secret embedded INSIDE a longer run of letters is no longer masked
    (``unsynthetically`` keeps the word). Such a string is indistinguishable from
    ordinary vocabulary, and mangling vocabulary is the worse failure — it blinds
    the model and corrupts files. A word glued to a digit, an underscore or any
    symbol is NOT a longer run of letters and is still masked
    (``synthetic1``, ``my_synthetic``, ``synthetic.``). A backslash ESCAPE is a
    boundary too, not its last letter: in raw provider JSON a value at the start of a
    line sits after ``\\n`` (or after a ``\\uXXXX`` whose last hex digit is a letter),
    and the token must stay masked there — :func:`_word_pattern` carries the why and
    the regression it fixes.

    ASCII only, deliberately: a boundary is the edge of a run of letters, and
    scripts that are written without spaces (CJK) have no such edge, so a
    boundary rule over them would leave a secret unmasked beside any neighbouring
    character. Those values keep the substring match, which fails toward masking.

    Applied to the two spellings of a word-like value that are themselves a run of
    letters a reader can meet in prose: the verbatim value and its reversal — a
    letters-only value reverses to letters-only, so the reversal is the same case
    whenever it exists. It exists only at or over ``_TRANSFORM_MIN_VALUE_LEN``:
    a letters-only value's JSON escaping IS the value (``json.dumps`` escapes no
    ASCII letter) and every other family stays behind the floor, so below it
    ``credential_forms`` offers no spelling beside the verbatim one and the stock
    pair (``stressed``/``desserts``, 8 letters each) illustrates the shape without
    being reachable. Every ENCODED spelling (base64, hex, percent, escaped,
    separator-spread) keeps the substring match even when it happens to be all
    letters: it is an opaque string that is not ordinary vocabulary, and a base64
    spelling glued into a longer base64 blob is a leak, so that side fails toward
    masking.

    **Chunked surfaces over-mask, never under-mask, at a cut.** A stream cut can
    leave the word at the very edge of a chunk, where the missing neighbour reads as
    a boundary: ``synthetic`` | ``ally`` published as two chunks masks the first
    half. That errs toward masking, and only at a chunk edge; the cut rules in
    :class:`StreamMasker` and the bash pipe filter are unchanged and still never
    publish a spelling in two halves.
    """
    return value.isascii() and value.isalpha()


@functools.lru_cache(maxsize=2048)
def _word_pattern(form: str) -> Pattern[str]:
    """``form`` as a pattern that refuses to match inside a longer run of letters.

    Lookarounds, not ``\\b``: ``\\b`` treats an underscore and a digit as part of a
    word, so ``my_synthetic`` and ``synthetic1`` would escape the mask, and those
    are exactly the spellings a credential is glued into. Cached because the pass
    runs over every settled tool result; the key set is bounded by the session's
    registration cap times the (closed) spelling list.

    **A backslash escape is the boundary, not its last letter** (QA round 1, Q-1).
    The pass runs over RAW provider JSON as well as prose: ``raw_arguments`` is what
    the transcript persists and the wire replays, and there a value at the start of
    a line or after a tab sits immediately after ``\\n``, ``\\t`` ... — whose last
    character is a letter — or after the fourth hex digit of a ``\\uXXXX`` when that
    digit is ``a``-``f``. Reading that character as an ordinary letter released the
    token on this surface while the parsed ``arguments`` stayed masked: a leak, not
    prose protection, and one ``origin/main`` did not have (its substring match
    masked there). So ``\\`` + letter and ``\\uXXXX`` count as separators; a letter
    run that is NOT an escape still suppresses the match, so ``un<word>ally`` stays
    readable. The extra alternatives are fixed-width, which bounds the KIND of the
    cost and not its magnitude: the three-branch scan measures ~3x the
    one-lookbehind pattern it replaced (agent review round 2, R6 — best of seven:
    22.6 vs 7.6 ms per 1 MB here, 37.3 vs 12.4 ms on the review host; the ratio is
    the claim, the absolute figure tracks the host). It is the same class of cost
    the ``guard`` field comment records for a fixed-width assertion at every
    character position.
    """
    letters = _ASCII_LETTER_CLASS
    return re.compile(
        f"(?:(?<![{letters}])|(?<=\\\\[{letters}])|(?<=\\\\u[0-9A-Fa-f]{{4}}))"
        f"{re.escape(form)}(?![{letters}])"
    )


def scrub_values(text: str, values: Iterable[Optional[str]]) -> str:
    """Mask every known value in ``text``, in every spelling it may be printed in.

    The exact-value half of :func:`scrub_secrets`, published so the surfaces that
    mask VALUES ALONE (the eval worker's frames, a bare ledger with no session
    store behind it, an MCP diagnostic line) read one policy instead of keeping
    their own copy of the loop.

    Values LONGEST FIRST, so a value that is a prefix of another cannot leave the
    longer one's tail behind; and inside one value, its longest spelling first,
    for the same reason one level down. Empties are skipped — replacing the empty
    string would insert the marker between every character — and a non-``str``
    entry (a bug in whatever built the list) is skipped rather than raised on,
    because a redaction failure that raises turns a tool result into a tool
    crash.

    **Bounded, and measured rather than assumed.** The pass costs one C-level
    ``str.find``/``str.replace`` per spelling, the spelling count per value is
    closed (:func:`credential_forms` — 13 for a 26-character value) and the value
    set is bounded by the session's registration cap. Measured on this host (M3
    Max, CPython 3.12, best of seven, a 1 MB ordinary-log text): ~7.4 ms with five
    registered values, ~1.0 ms of which the verbatim-only loop cost before this
    change, and ~0.0 ms with no values at all — against ~83 ms for the SHAPE pass
    that runs over the same text immediately afterwards, i.e. the mask is an order
    of magnitude cheaper than the table it sits beside. The dominant new term is
    the spelling count, not the value count, which is why the count is what the
    policy bounds and what a test pins.

    **One term is NOT cheap, and it is the feature's own case: a PRESENT word form.**
    A letters-only value's form is matched with the boundary regex
    (:func:`_word_pattern`), which scans the whole text, so the numbers above hold
    while no registered word form occurs in it. One present form costs ~3x the
    round-1 single-lookbehind pattern after the escape alternatives were added:
    ~37 ms per present word form per 1 MB on the review host, ~23 ms here, linear in
    the text, against ~0.4-0.9 ms for the substring pass it replaced (agent review
    rounds 1-2, R2/R6 — best of five/seven; the RATIO is the claim, the absolute
    figure tracks the host). Absent forms add nothing: the ``str.find`` gate skips
    the scan entirely (measured 0.23 vs 0.00 ms per 1 MB here). A typical tool
    result is a few hundred KB and presents a form once at most, so the added cost
    is ≲ 15 ms there; the term to watch is linear, not quadratic.
    """
    result = text
    # The `str` filter is in the GENERATOR, not a guard inside the loop: `key=len`
    # is applied by `sorted` while it builds the list, so a truthy non-`str` entry
    # (a bug in whatever built the list) would raise `TypeError` from `len()`
    # before any guard could skip it — turning a tool result into a tool crash,
    # which is the one failure a redaction pass must never have.
    ordered = sorted(
        (value for value in values if isinstance(value, str) and value),
        key=len,
        reverse=True,
    )
    for value in ordered:
        word_like = _is_word_like(value)
        for form in credential_forms(value):
            if form not in result:
                continue
            if word_like and (form == value or form == value[::-1]):
                result = _word_pattern(form).sub(REDACTION_MARKER, result)
            else:
                result = result.replace(form, REDACTION_MARKER)
    return result


# Consume an entire quoted token, including escaped pairs and an unterminated
# tail, before asking the JSON decoder whether it is valid. Consuming the tail
# prevents retrying each escaped quote in a malformed suffix (quadratic work),
# and never recovers a valid-looking token from inside an invalid escape.
_JSON_QUOTED_VALUE = re.compile(r'"(?:[^"\\]|\\.)*(?:"|\\?\Z)', re.DOTALL)
_JSON_VALUE_KEY_SUFFIX = re.compile(r"\s*:")


def scrub_known_json_string_values(text: str, values: Iterable[Optional[str]]) -> str:
    """Mask known literals in valid escaped JSON scalars, then serialize the copy.

    This is ADDITIVE, after the original composed shape/value pass: masking a
    short known substring first could destroy an unknown credential's shape and
    release its remainder. No decoded shape judgement belongs here. The existing
    shape pass and its containment learning must see the original text.

    A JSON scalar denotes characters, not a permutation of them. Judge those
    characters with the existing literal-value boundaries, without lowering the
    unrelated transformed-spelling floor. Validate complete tokens strictly;
    malformed escapes, keys, and unchanged spellings keep their exact bytes.
    This does not infer semantic name spans inside tool-result prose: a name
    byte-identical to an independently registered secret value stays masked.
    Normal noncolliding names remain readable; names never exempt value text.
    """
    if "\\" not in text:
        return text
    ordered = sorted(
        {value for value in values if isinstance(value, str) and value},
        key=lambda value: (-len(value), value),
    )
    if not ordered:
        return text
    # Compile once per value, not once per scalar. The walk has the same linear
    # value-count factor as the existing literal pass; it enumerates no encodings.
    literals = [
        (value, _word_pattern(value) if _is_word_like(value) else None) for value in ordered
    ]

    def judge(match: Match[str]) -> str:
        token = match.group(0)
        if "\\" not in token or _JSON_VALUE_KEY_SUFFIX.match(text, match.end()):
            return token
        try:
            decoded = json.loads(token)
        except ValueError:
            return token
        masked = decoded
        for value, pattern in literals:
            if value in masked:
                masked = (
                    pattern.sub(REDACTION_MARKER, masked)
                    if pattern is not None
                    else masked.replace(value, REDACTION_MARKER)
                )
        return token if masked == decoded else json.dumps(masked)

    return _JSON_QUOTED_VALUE.sub(judge, text)


def match_shape_names(text: str) -> list[str]:
    """The LABELS of the shapes present in ``text`` — never the values.

    For the notice path, which has to say WHY a result was rewritten without
    putting the credential back on screen.
    """
    _, hits = scrub_shapes_with_hits(text)
    # De-duplicated, insertion-ordered: a rule that fires five times in one
    # result is one fact about the result, not five.
    seen: dict[str, None] = {}
    for hit in hits:
        seen.setdefault(hit.label, None)
    return list(seen)


# --- credential-printing CLI detection ---------------------------------------
#
# The second half of "detect more": the shape pass masks a value that is already
# in the output, and this table catches the COMMAND about to produce one. The
# two are complementary rather than redundant — a command that prints a secret
# the table has no shape for is still worth a warning, and the warning reaches
# the model BEFORE it repeats the mistake in a different form.
#
# The notice is ADVISORY and must never fire on ordinary work: ``npm list``,
# ``kubectl get pods``, ``docker ps``, ``env -i HOME=… cmd`` and ``printenv
# PATH`` are all ordinary, and a guard that nags on them is one the agent (and
# the operator) learns to ignore — which costs more than the guard is worth.
# Every rule below is therefore anchored on the verb/flag combination that
# PRINTS a value, not on the tool name.


@dataclass(frozen=True)
class DumpShape:
    """A command shape that prints credentials, the safer form to suggest, and
    any spelling of the same command that is already safe.

    ``excluded`` is what keeps a notice honest: the table recommends a safer
    form in its own text, so a rule that then fires on that form is warning
    about the thing it just told the agent to do.
    """

    label: str
    pattern: Pattern[str]
    safer: str
    excluded: Optional[Pattern[str]] = None


#: How far after the reading verb the credential FILENAME may sit, and how long
#: the path-shaped token naming it may be. Bounds on COST, sized from the spellings
#: that have to keep working rather than picked for round numbers: over 39,111
#: harvested real commands, the largest gap any firing needed was 71 characters and
#: the longest path token 79, so both bounds clear the real work with headroom.
#: They are also what makes the rule's cost independent of the line's length — see
#: the rule's own comment for the measurement that forced them.
#:
#: THE CUT IS DELIBERATE, and these are the measured edges of it (agent review
#: R1/E3, reproduced here so the next reader does not have to re-derive them):
#: ``cat `` + N×``x`` + `` .env`` fires at N=94 — a 96-character gap, the two
#: spaces included, which is the whole of :data:`_FILE_GAP_CHARS` — and is silent
#: at N=95 (97). ``cat /`` + N×``d`` + ``.pem`` fires at N=222 — 224 characters
#: between the verb and the suffix, i.e. the two windows summed — and is silent
#: at N=223 (225). Both are a shade INSIDE the nominal windows (a real read whose
#: path is longer than that gets no advisory where the unbounded rule advised),
#: and that is the trade for turning a quadratic scan linear — a deep path is
#: rare, a 140 KB line cost 142 s. The residual is named here rather than left to
#: be discovered.
#: One more measurement, from QA round 1 (Q-3), sizes the population that sits
#: outside those edges: taking EVERY harvested line that carries both a read verb
#: and a credential filename — firing or not — the gap reaches 664 characters at
#: its extreme and 48 at its median. Those extremes are prose that happens to hold
#: a verb and a filename rather than read commands, which is why the bound still
#: clears the real work (largest gap a firing command needed: 71); they are named
#: here because the exemption they describe is exactly what the cut gives up, and
#: raising it is one constant if a real spelling beyond it turns up.
_FILE_GAP_CHARS = 96
_FILE_PATH_CHARS = 128


#: What counts as a COMMAND POSITION for a dump rule: the start of the command, or
#: the word that follows a shell separator.
#:
#: ``(`` is an arm of its own here, and it requires WHITESPACE after it, because a
#: bare ``(`` is not lexical evidence of anything. Measured 2026-09-21 on a peer
#: session's own count-only scan: ``where=collections.defaultdict(set)`` — a Python
#: expression — drew ``[credential guard] env: print names, not values``, because the
#: ``(`` opened a "command position" and ``set`` is the shell builtin that dumps
#: variables. The command held no ``env``, no ``printenv``, no ``cut``, and no dump of
#: any kind: the guard was matching the shape of the SEARCH QUERY the agent had just
#: written, which is the circular case — an agent cannot audit its own detector
#: without writing the pattern that trips it. A shell subshell is written ``( env`` or
#: ``(env``; only the spaced spelling survives, and that is the recorded cost. An
#: advisory is all this rule produces, so a missing one is cheap next to a false one
#: naming an idiom the command never used.
#:
#: ``$(`` keeps its zero-width arm deliberately: ``x=$(set)`` IS a dump, and a command
#: substitution has no other spelling.
_COMMAND_POSITION = r"[;&|]\s*|\(\s+|\$\(\s*"


DUMP_SHAPES: tuple[DumpShape, ...] = (
    # A bare ``env`` / ``printenv`` / ``set`` prints every value in the
    # environment — this is the incident's own shape. The command has to be at a
    # command position and be IMMEDIATELY followed by a separator or the end of
    # the command: ``env -i HOME=… cmd`` runs a command (and is how a clean
    # environment is built), ``printenv PATH`` asks for one harmless name, and
    # neither is a dump.
    DumpShape(
        "environment-dump",
        re.compile(r"(?:^|" + _COMMAND_POSITION + r")(?:env|printenv|set)\s*(?=[|;&)]|$)"),
        "print names, not values: `env | cut -d= -f1`; or use the value inside the "
        "command that needs it, e.g. `$(lop secret get NAME)`",
    ),
    # ``printenv MONGO_DSN`` — a single VARIABLE whose name says it is a
    # credential. Narrow on purpose: ``printenv PATH`` must stay ordinary.
    DumpShape(
        "named-variable-dump",
        re.compile(
            r"(?i)(?:^|" + _COMMAND_POSITION + rf")printenv\s+{_COUNT_PREFIXES}{_CREDENTIAL_NAME}"
        ),
        "print only the part you need, or read the value inside the command that "
        "needs it, e.g. `$(lop secret get NAME)`",
    ),
    DumpShape(
        "kubectl-exec-env",
        re.compile(
            # ``(?<![A-Za-z0-9_.\-])`` rather than a space: env is reached as
            # ``-- env``, as ``-c 'env'`` inside a quoted shell, and as the first
            # word of a sh -c string, and only the word boundary is common to
            # all three. It also keeps ``.env`` (a file) and ``printenv``
            # (matched by the ``env`` alternative) out of it.
            r"(?i)\bkubectl\s+(?:exec|run)\b[^\n]*?"
            r"(?<![A-Za-z0-9_.\-])(?:env|printenv)\s*(?=[|;&)\"'`]|$)"
        ),
        "print names only inside the pod: `kubectl exec … -- sh -c 'env | cut -d= -f1'`",
    ),
    DumpShape(
        "kubectl-secret-read",
        # Fires on the spellings that DUMP: every secret in the namespace, a
        # secret rendered as yaml/json, or a describe. The one-key jsonpath form
        # is in ``excluded`` because it is the safer form this table recommends.
        re.compile(
            # Global flags may sit between ``kubectl`` and the verb of a VALUE
            # dump (``kubectl --context prod -n jobs get secret X -o json``) —
            # the false-positive measurement found 20 such real dumps the old
            # spelling missed. ``-oyaml``, ``-o json``, ``--output=yaml`` and
            # ``--output json`` are one flag to kubectl.
            r"(?i)\bkubectl(?:\s+-[^\s]+(?:\s+[^\s-][^\s]*)?)*?\s+"
            r"get\s+secrets?\b[^\n]*?\s(?:-o\s*|--output(?:=|\s+))(?:yaml|json|wide)\b"
            # The name-listing spellings keep their original, flag-free reach:
            # through global flags they fired on name listings (``get secrets |
            # head``) that print no value, measured as six steers with no dump.
            r"|\bkubectl\s+(?:get\s+secrets\b|describe\s+secrets?\b)"
        ),
        # A steer, never a block (operator, 2026-11): the agent learns what a
        # Secret holds from its KEY NAMES, and a value goes straight into the
        # command that consumes it rather than through the transcript.
        "list key names: `kubectl get secret NAME -o jsonpath='{.data}' | jq 'keys'`; "
        "pipe one key into its consumer, never echo it: "
        "`kubectl get secret NAME -o jsonpath='{.data.KEY}' | base64 -d | <consumer>`",
        excluded=re.compile(
            r"(?i)(?:-o\s*|--output(?:=|\s+))(?:jsonpath|go-template|custom-columns)"
        ),
    ),
    DumpShape(
        "kubectl-secret-decode",
        # 2026-11 post-mortem: ``-o go-template='{{index .data "K" |
        # base64decode}}'`` (or ``-o jsonpath='{.data.K}' | base64 -d``) at the
        # END of the pipeline prints the decoded value into the transcript — and
        # on a missing key kubectl dumps the whole object. Fires only when nothing
        # consumes the output: a further ``|`` or a ``>`` redirect (other than
        # stderr into stdout / ``/dev/null``) is the safe form and stays quiet.
        re.compile(
            r"(?i)\bkubectl\b[^\n;|]*?\bget\s+secrets?\b[^\n;|]*?"
            r"(?:-o\s*|--output(?:=|\s+))"
            r"(?:go-template(?:=|\s+)(?:'[^'\n]*\bbase64decode\b[^'\n]*'"
            r"|\"[^\"\n]*\bbase64decode\b[^\"\n]*\")"
            r"|(?:jsonpath|go-template)\S*(?:\s+[^\s|;&>]+)*?\s*\|\s*base64\s+(?:-d|--decode|-D)\b)"
            r"(?:\s+[^\s|;&>]+)*?"
            r"(?:\s+(?:[0-9]?>&[0-9]|2>\s*/dev/null))*\s*(?=$|;|&&|\|\||\n)"
        ),
        "check the key exists first: `kubectl get secret NAME -o jsonpath='{.data}' | "
        "jq 'keys'`; pipe the decoded value into its consumer, never to the terminal",
    ),
    DumpShape(
        "docker-inspect",
        re.compile(r"(?i)\bdocker\s+inspect\b"),
        "select the field you need: `docker inspect --format '{{.State.Status}}' NAME`",
    ),
    DumpShape(
        "docker-exec-env",
        re.compile(
            r"(?i)\bdocker\s+(?:exec|run)\b[^\n]*?"
            r"(?<![A-Za-z0-9_.\-])(?:env|printenv)\s*(?=[|;&)\"'`]|$)"
        ),
        "print names only: `docker exec … env | cut -d= -f1`",
    ),
    DumpShape(
        "docker-compose-config",
        re.compile(r"(?i)\bdocker\s+compose\s+config\b"),
        "read the one service or key you need: `docker compose config --services`",
        # ``config --services`` (and the other SELECTOR flags) print names, not
        # resolved values, and this table recommends exactly that form.
        excluded=re.compile(r"(?i)--(?:services|images|hash|volumes|profiles|networks|list)\b"),
    ),
    DumpShape(
        # Ahead of ``aws-credentials-read``, which also matches it: a stored
        # secret's VALUE is better steered to its name or to its consumer than
        # to a temporary credential (operator, 2026-11).
        "aws-secret-value",
        # Fires only when the value reaches the terminal (round-3 QA Q9: 55 of 62
        # real fires already redirected, piped or captured it, one session got
        # 51 identical notices). Same quiet rule as ``kubectl-secret-decode``: a
        # further ``|``, a ``>`` redirect (other than stderr into stdout or
        # ``/dev/null``) or a ``$( )`` capture is the safe form this hint
        # recommends. ``)`` is not an argument character, so a capture never
        # reaches the end-of-command lookahead.
        # Global options may precede the service (``aws --region X --profile P
        # secretsmanager …``), the same allowance the kubectl rules make; a
        # backtick capture is a capture like ``$( )`` (#3756 deferred N4-1), so
        # the backtick is not an argument character either.
        re.compile(
            r"(?i)\baws(?:\s+--?[A-Za-z][\w-]*(?:=[^\s|;&>)`]*|\s+[^\s|;&>)`-][^\s|;&>)`]*)?)*?"
            r"\s+secretsmanager\s+get-secret-value\b"
            r"(?:\s+[^\s|;&>)`]+)*?"
            r"(?:\s+(?:[0-9]?>&[0-9]|2>\s*/dev/null))*\s*(?=$|;|&&|\|\||\n)"
        ),
        "check it exists by name: `aws secretsmanager describe-secret --secret-id NAME`; "
        "pipe the value straight into its consumer, never echo it: "
        "`$(aws secretsmanager get-secret-value --secret-id NAME --query SecretString "
        "--output text)`",
    ),
    DumpShape(
        "aws-credentials-read",
        # The token-ISSUING reads, plus reading the stored credential itself.
        # ``aws sts get-caller-identity`` is deliberately NOT here: it prints an
        # account id and an ARN, which is identity rather than a credential, and
        # the safer-form column for it would be noise.
        re.compile(
            r"(?i)\baws\s+(?:configure\s+(?:list|get)(?:\s|$)|"
            # ``secretsmanager get-secret-value`` is ``aws-secret-value``'s alone:
            # left here it would steer the redirected/captured safe form that
            # rule deliberately keeps quiet (round-3 QA Q9).
            r"sts\s+get-(?:session|federation|delegation)-token|"
            r"iam\s+list-access-keys|"
            r"configure\s+export-credentials)\b"
        ),
        "use the credential inside the command that needs it, or read one field: "
        "`aws secretsmanager get-secret-value --query SecretString --output text` "
        "still prints it — prefer a scoped temporary credential",
    ),
    DumpShape(
        "gcloud-token",
        re.compile(
            r"(?i)\bgcloud\s+(?:auth\s+print-[a-z\-]*token|secrets\s+versions\s+access|"
            r"auth\s+application-default\s+print-access-token)\b"
        ),
        "use the token inside the command that needs it, e.g. "
        '`curl -H "Authorization: Bearer $(gcloud auth print-access-token)"`',
    ),
    DumpShape(
        "github-auth-token",
        re.compile(r"(?i)\bgh\s+auth\s+token\b"),
        "use it inside the command that needs it: "
        '`gh api -H "Authorization: token $(gh auth token)"`',
    ),
    DumpShape(
        "gitlab-auth-token",
        re.compile(r"(?i)\bglab\s+auth\s+(?:status|token)\b[^\n]*\s(?:-t|--show-token)\b"),
        "drop `-t`: `glab auth status` reports the login without printing the token",
    ),
    DumpShape(
        "vault-read",
        re.compile(r"(?i)\bvault\s+kv\s+(?:get|read)\b"),
        "select one field inside the command that needs it: "
        "`vault kv get -field=KEY secret/name`",
    ),
    DumpShape(
        "heroku-config",
        re.compile(r"(?i)\bheroku\s+config(?::get)?\b"),
        "read one key: `heroku config:get KEY -a APP`",
    ),
    DumpShape(
        # Terraform Cloud/Enterprise's full plan JSON prints values the
        # configuration marks sensitive; ``json-output-redacted`` nulls them.
        "terraform-plan-json",
        re.compile(r"(?i)/plans/[^/\s'\"]+/json-output(?![-\w])"),
        "read `/api/v2/plans/<id>/json-output-redacted`, which nulls sensitive values",
    ),
    DumpShape(
        # ``terraform show -json`` prints sensitive values in clear; the human
        # view prints ``(sensitive value)`` instead.
        "terraform-show-json",
        re.compile(r"(?i)\bterraform\s+show\b[^\n|;&]*?\s-json\b"),
        "use the human view, which masks sensitive values: `terraform show PLANFILE`, "
        "or `jq` to the key paths you need",
        # Stdout thrown away (``>/dev/null``, checking only for warnings) prints
        # nothing: measured as all three real fires before this exclusion.
        excluded=re.compile(
            r"(?i)\bterraform\s+show\b[^\n|;&]*?\s-json\b[^\n|;]*?(?<!2)1?>\s*/dev/null"
        ),
    ),
    DumpShape(
        "terraform-output",
        re.compile(r"(?i)\bterraform\s+(?:output|state\s+show)\b"),
        "read one output by name: `terraform output name`, and mark secrets "
        "`sensitive = true` so they are not printed at all",
        # `terraform output NAME` IS the safer form; the rule is for the bare
        # `terraform output` (every output, secrets included) and for
        # `state show`. Flagging the command the notice recommends is how a
        # guard teaches the model to ignore it.
        excluded=re.compile(r"(?i)\bterraform\s+output\s+(?:-json\s+)?[A-Za-z_]\w*"),
    ),
    DumpShape(
        "npm-token-list",
        re.compile(r"(?i)\bnpm\s+token\s+(?:list|ls|create)\b"),
        "`npm token list` prints the tokens themselves; revoke the unused one "
        "and mint a fresh one when you need it",
    ),
    DumpShape(
        "credential-file-read",
        # THE GAP IS BOUNDED AND SEPARATOR-FREE, and both halves are load-bearing:
        #
        # * BOUNDED, because an unbounded lazy gap followed by an unbounded
        #   ``[^\s]*`` is quadratic in the line's length — the engine retries the
        #   path alternatives at every gap length, and a failing ``[^\s]*\.pem``
        #   walks the rest of the line at each one. Measured on a 140,005-character
        #   single line: 114.4 s of CPU for ONE ``search``, against 0.0009 s here;
        #   on a line of 28,000 verb words, 171.6 s against 0.24 s, so the cost went
        #   from quadratic to linear. Real commands reach 30,849 characters (p99
        #   4.9 KB over 39,111 harvested commands), so the blowup was latent rather
        #   than live — and latent is not safe: the same class of unbounded run had
        #   frozen six sessions on this fleet hours earlier.
        # * SEPARATOR-FREE, because the rule means "a command that READS a
        #   credential file", and the filename has to be an argument OF the verb
        #   for that to be true. ``[^\n]*`` let the two halves sit in different
        #   commands on one line, in a comment, or in a heredoc body — measured
        #   over the same corpus, 47 of the 74 firings were exactly that (``head -30;
        #   echo ---; ls -la .env`` and ``cat /tmp/x); cd ... && cp .env``), i.e.
        #   ordinary reads and unrelated commands nagged about a token they merely
        #   MENTION. ``#`` is in the class for the same reason: a comment is not a
        #   read, and the cost is one unreachable spelling (``cat file#1.env``).
        re.compile(
            r"(?i)\b(?:cat|less|more|head|tail|bat|strings|xxd|base64)\b"
            rf"[^;&|#\n]{{0,{_FILE_GAP_CHARS}}}?"
            r"(?:\.netrc\b|\.npmrc\b|\.docker/config\.json\b|\.kube/config\b|"
            r"mcp\.json\b|credentials\.env\b|\.env\b|"
            rf"[^\s]{{0,{_FILE_PATH_CHARS}}}\.pem\b|"
            rf"[^\s]{{0,{_FILE_PATH_CHARS}}}service-account"
            rf"[^\s]{{0,{_FILE_PATH_CHARS}}}\.json\b)"
        ),
        "read the one field you need (e.g. `grep -c .`, `jq '.client_email'`), or "
        "use the value inside the command that needs it, e.g. `$(lop secret get NAME)`",
        # An EXAMPLE file is explicitly not a secret: `cat .env.example` is how
        # a newcomer reads the shape of the config, and nagging about it is
        # noise the operator learns to skip.
        excluded=re.compile(r"(?i)\.env\.(?:example|sample|template|dist|example\.[a-z]+)\b"),
    ),
    # A third-party secret CLI printing a raw value to this result: `op read`
    # and `security find-generic-password -w` emit the secret on stdout, and
    # unlike `lop secret get` nothing registers it with the mask, so only a
    # recognised SHAPE would hide it. Steer, never block (operators asked that
    # secret work stay autonomous): the piped/captured spellings are the
    # sanctioned consumer forms and do not fire — the segment after the verb
    # must reach the end of its command with no `|` or `>`, and `$(op read …)`
    # is not a command position here.
    DumpShape(
        "secret-cli-read",
        re.compile(
            r"(?i)(?:^|[;&]\s*|\(\s+)"
            r"(?:op\s+read\b|security\s+find-(?:generic|internet)-password\b[^;&|>\n]*\s-w\b)"
            r"[^;&|>\n]*(?=$|[;&\n])"
        ),
        "pipe the value into the command that needs it, e.g. "
        "`op read op://vault/item/field | docker login --password-stdin`, or capture it "
        "with `$(op read …)` inside that command",
        excluded=re.compile(r"(?i)\bop\s+read\b[^;&|\n]*\s(?:--out-file|-o)\s"),
    ),
    # Staging or committing a credential FILE by name: the classic irreversible
    # mistake (a pushed secret has to be rotated). A steer, not a refusal: a
    # repo may legitimately track an encrypted or example file, and a new block
    # would need a new mechanism nobody asked for. Only an unquoted path
    # argument counts, so `git commit -m "drop .env"` (a message) stays quiet;
    # `.env.example`/`.sample`/`.template`/`.dist` and `*.pub` are not secrets.
    # `*.env` counts as well as `.env`: `prod.env`/`f.env` are the same file.
    DumpShape(
        "git-add-credential-file",
        re.compile(
            r"(?i)\bgit\s+(?:add|commit)\b(?:\s+[^\s'\";&|]+)*?\s+(?:[^\s'\";&|]*/)?"
            r"(?:[^\s'\";&|/]*\.env(?:\.(?!example\b|sample\b|template\b|dist\b)[\w-]+)?"
            r"|[^\s'\";&|/]*\.(?:pem|p12|pfx|key)"
            r"|id_(?:rsa|ed25519|ecdsa|dsa)"
            r"|[^\s'\";&|/]*service-account[^\s'\";&|/]*\.json"
            r"|credentials(?:\.json)?|\.netrc|\.npmrc)"
            r"(?=$|[\s;&|)])"
        ),
        "keep credential files out of git: add the file to `.gitignore`, unstage it "
        "with `git rm --cached FILE`, and rotate any value that was ever pushed",
    ),
)

#: A pipeline that prints only NAMES is the form the notice itself recommends,
#: so it must not trigger the notice. Kept as one pattern rather than a flag on
#: every rule: what makes a pipeline name-only is the extractor at its end.
_NAME_ONLY_PIPELINE = re.compile(
    r"(?i)^\s*\|?\s*(?:(?:cut\s+-d\s*=)|(?:awk\s+-F\s*=)|(?:sed\s+-E?\s*\"?'?s/=))"
)


#: The BRIEF form of each rule's advice, which is what the notice emits.
#:
#: Why a second, shorter string rather than the table's ``safer`` text: the
#: notice lands at the END of a result the operator reads through the tool card,
#: which renders one row per line, ellipsised at the row width (92 cells at a
#: 100-column frame) and cropped to the first 40 lines — so the full advice
#: (120-282 cells, measured across all sixteen rules) was unreadable at every
#: width and absent entirely on a long result. A notice the operator cannot read
#: is not a notice. ``test_every_notice_fits_one_narrow_card_row`` pins the
#: budget; ``safer`` keeps the long form for the module documentation.
_BRIEF_ADVICE: dict[str, str] = {
    "environment-dump": "print names, not values: `env | cut -d= -f1`",
    "named-variable-dump": "use it in place: `$(lop secret get NAME)`",
    "kubectl-exec-env": "print names in the pod: `env | cut -d= -f1`",
    "kubectl-secret-read": "keys only: `-o jsonpath='{.data}' | jq keys`; never echo",
    "kubectl-secret-decode": "pipe to consumer or `lop secret inspect`; `jq keys`",
    "docker-inspect": "select a field: `--format '{{.State.Status}}'`",
    "docker-exec-env": "print names only: `env | cut -d= -f1`",
    "docker-compose-config": "read one part: `compose config --services`",
    "aws-secret-value": "use `describe-secret` or pipe to `lop secret inspect`",
    "aws-credentials-read": "prefer `aws sso login` and a scoped role",
    "gcloud-token": "use: `$(gcloud auth print-access-token)`",
    "github-auth-token": "use it in place: `$(gh auth token)`",
    "gitlab-auth-token": "drop `-t`: `glab auth status`",
    "vault-read": "select one field: `-field=KEY`",
    "heroku-config": "read one key: `heroku config:get KEY -a APP`",
    "terraform-plan-json": "read `/json-output-redacted` instead",
    "terraform-show-json": "human view masks: `terraform show PLANFILE`",
    "terraform-output": "read one output: `terraform output <name>`",
    "npm-token-list": "revoke unused tokens: `npm token revoke <id>`",
    "credential-file-read": "read one field: `grep -c .`, `jq .field`",
    "secret-cli-read": "pipe it: `op read … | cmd --password-stdin`",
    "git-add-credential-file": "keep it out: .gitignore, `git rm --cached`",
}


#: What the notice calls each rule. Short because the card's inner measure at 80
#: columns is 74 cells and the ADVISORY is the point of the line: the rule's own
#: label (``docker-compose-config``) spends a third of the row on internal
#: vocabulary, and round 2 measured the advice clipped mid-command at the most
#: common terminal width.
_BRIEF_LABEL: dict[str, str] = {
    "environment-dump": "env",
    "named-variable-dump": "variable",
    "kubectl-exec-env": "k8s env",
    "kubectl-secret-read": "k8s secret",
    "kubectl-secret-decode": "k8s decode",
    "docker-inspect": "docker",
    "docker-exec-env": "docker env",
    "docker-compose-config": "compose",
    "aws-secret-value": "aws secret",
    "aws-credentials-read": "aws",
    "gcloud-token": "gcloud",
    "github-auth-token": "gh",
    "gitlab-auth-token": "glab",
    "vault-read": "vault",
    "heroku-config": "heroku",
    "terraform-plan-json": "tf plan",
    "terraform-show-json": "tf plan",
    "terraform-output": "terraform",
    "npm-token-list": "npm",
    "credential-file-read": "file",
    "secret-cli-read": "secret cli",
    "git-add-credential-file": "git",
}


def credential_dump_notice(command: str) -> Optional[str]:
    """One advisory line when ``command`` is shaped like a credential dump.

    ``None`` when the command is ordinary — which is the common case and the
    one the table is written to protect (see :data:`DUMP_SHAPES`). The returned
    text never contains a value from the command: it names what was detected and
    the safer form, because a notice is not the place to repeat the mistake it
    is warning about.
    """
    if not command:
        return None
    for shape in DUMP_SHAPES:
        match = shape.pattern.search(command)
        if match is None:
            continue
        if shape.excluded is not None and shape.excluded.search(command):
            continue
        if _is_name_only_pipeline(command, match):
            continue
        brief = _BRIEF_ADVICE.get(shape.label, shape.safer)
        label = _BRIEF_LABEL.get(shape.label, shape.label)
        return f"[credential guard] {label}: {brief}"
    return None


#: A ``jq`` program whose LAST step is ``keys``: it prints key names, never
#: values — the very form the kubectl steer recommends, so steering it is noise
#: (measured: four real ``… -o json | jq -r '.data | keys[]'`` commands). An
#: optional stderr redirect may sit before the pipe.
#: The program may not print anything else first (round-1 review, R5): a comma
#: (``'.data.PASSWORD, keys'``) emits a value before the keys, and a path into
#: one entry (``.data.KEY``, ``.data["KEY"]``) is a value however it ends.
_KEYS_ONLY_PIPELINE = re.compile(
    r"^(?:\s*2>\S+)?\s*\|\s*(?:\S*/)?jq\s+(?:-[A-Za-z]+\s+)*"
    r"(['\"])(?![^'\"\n]*(?:,|\.(?:data|stringData)\s*(?:\.[\w\"]|\[\s*[\\\"\w])))"
    r"[^'\"\n]*\bkeys(?:\[\])?\s*\1(?=\s*(?:$|[|;&)\n]))"
)


def _is_name_only_pipeline(command: str, match: Match[str]) -> bool:
    """Whether the dump is piped straight into a names-only extractor."""
    rest = command[match.end() :]
    return bool(_NAME_ONLY_PIPELINE.match(rest) or _KEYS_ONLY_PIPELINE.match(rest))
