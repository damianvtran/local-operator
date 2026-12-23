"""Bounded local retain/recall, with a transport-neutral causal operation log.

SQLite/FTS5 is deliberately the entire runtime dependency. Hindsight's structured
retain/recall lifecycle inspired provenance, freshness and bounded candidate pools
(https://github.com/vectorize-io/hindsight), not its inference/database stack or
benchmark claims. Scopes are visibility filters, not a sandbox against shell access.

Validate *before* opening a store: a rejected payload must not create a database,
FTS entry, history row or diagnostic containing the value. The heuristic shape/ID
checks cannot recognise every opaque free-text secret; never ingest transcripts or
environments wholesale. Secret names, rather than values, belong in memory.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import sqlite3
import tempfile
import time
import unicodedata
import uuid
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qs, urlsplit

from local_operator.atomic_files import is_link
from local_operator.compaction.tokens import count_text_tokens
from local_operator.memory_arguments import SCOPES as SCOPES
from local_operator.redaction_shapes import match_shape_names
from local_operator.supplements.denylist import is_sensitive

logger = logging.getLogger(__name__)

SESSION_EXPORT_NAME = "memory-session.jsonl"
#: ``source.author`` of an automatic capture (``memory_capture.persist``). Such a
#: fact is UNREVIEWED only while it is still a ``candidate`` in the session that
#: captured it; any deliberate act on it (an edit through ``put``, a move) makes
#: it a deliberate fact, and deliberate facts never auto-expire (decision D2).
CAPTURE_AUTHOR = "deterministic-capture"
DEFAULT_EXCLUDED_DEVICES: tuple[str, ...] = ()
# One protocol definition shared by publication, execution and pre-journal retention.
# Valid JSON is insufficient: a rejected scalar/list/unknown key can itself contain
# an opaque credential that no named text-field guard ever inspects (R6 residual).
MEMORY_TOOL_OPS = ("store", "recall")
MEMORY_TOOL_REQUIRED = ("op", "text")
#: The ONLY scopes the plain-text ``memory`` tool accepts, default ``session``.
#: Two values, not the four URL scopes: PR #2414 removed a model-selected FOUR-way
#: scope because it mis-routed personal facts, and team/agent need registry
#: identity that the URL form (``memory://team``) already owns. The default is
#: session because a global default filled the shared bank with work state and
#: then refused writes in every session (2026-10-27, global at 15,892/16,000).
MEMORY_TOOL_SCOPES = ("session", "global")
MEMORY_TOOL_CONTRACT_ERROR = (
    "Invalid memory contract. Use op=store|recall, text, and optional "
    "scope=session|global (default session); other scopes use read/write/edit memory://."
)


def valid_memory_tool_arguments(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(MEMORY_TOOL_REQUIRED).issubset(value)
        and not set(value) - {*MEMORY_TOOL_REQUIRED, "scope", "i"}
        and isinstance(value["op"], str)
        and value["op"] in MEMORY_TOOL_OPS
        and isinstance(value["text"], str)
        and ("i" not in value or isinstance(value["i"], str))
        # An enum check, never a coercion: a team/agent/unknown scope stays a
        # contract error the retained-copy path redacts, not a silent session write.
        and ("scope" not in value or value["scope"] in MEMORY_TOOL_SCOPES)
    )


#: Per-fact cap in CONTENT tokens: title + body + subject + tags + aliases. It was
#: 256 WIRE tokens, which charged the ~75-token JSON envelope (source, timestamps,
#: status keys) to the writer: a 689-character goal (164 body tokens, 273 wire)
#: was refused. 512 content tokens is about 2,000 characters — a multi-line goal
#: or decision record still fits as ONE atomic fact, while recall's hard cap
#: (``RECALL_HARD_TOKENS``) still holds two max-size items.
ITEM_TOKENS = 512
#: The wire/storage guard, deliberately unchanged: 512 content tokens plus the
#: envelope is ~2.4 KB of ASCII and ~1.5 KB of CJK body, both well under it.
ITEM_BYTES = 8192
#: The item bound builds before ``memory-item-512`` enforced, in WIRE tokens of
#: ``_dump(fact)``. Only mesh compatibility reads it: ``network.memory.batch``
#: withholds a fact over it from a peer that did not advertise the new cap, because
#: that peer's ``validate_fact`` would refuse the WHOLE batch and then sit behind a
#: permanent sequence gap. Never use it to validate a local write.
LEGACY_ITEM_WIRE_TOKENS = 256


def legacy_log_note(count: int) -> str:
    """The warning for session-log facts an un-updated build cannot import.

    WHY a warning and not a format change: ``memory-session.jsonl`` is read line
    by line by every build, each line an op, so ANY marker line would break old
    imports of every log, and a sibling marker file would trip an old build's
    ``unlisted_content`` move guard. An old importer refuses only the logs that
    really hold such a fact, with its own item-cap message; this note names that
    cause and the remedy at the moment such a fact is placed in a session log.
    """
    return (
        f"Note: {count} fact(s) here exceed the item limit of builds before "
        "memory-item-512. A device still on such a build refuses that "
        "session's memory log (it reports an item over 256 tokens); run lop-update there."
    )


#: Token caps per scope in CONTENT tokens (``fact_tokens``). One authority:
#: the write gate (``_quota``), the move destination check, the warning state
#: and inventory/status all read these, so a reported headroom cannot disagree
#: with the number a write is refused on. Global is the shared bank everyone
#: reads; every other scope is per-owner.
#:
#: Replicated peer sync (``apply_ops(origins=...)``) no longer enforces token
#: quotas on ingress (``memory-quota-v2``), preventing dual-95% sync deadlocks
#: and mixed-cap stalls; local writes still enforce these caps strictly.
GLOBAL_TOKENS = 24000
OWNER_TOKENS = 50000
#: Percent thresholds that warn ONCE on the write that crosses them, highest
#: first: a write jumping straight past both reports the endangering one.
WARNING_THRESHOLDS = (90, 80)
RECALL_TOKENS = 1600
RECALL_HARD_TOKENS = 3200
#: Minimum age before an automatic capture-lifecycle tombstone may be garbage-
#: collected by journal compaction. Strictly greater than ``2 * CAPTURE_TTL_S``
#: (28d) so any late-arriving capture put from an offline peer is guaranteed
#: past its deadline and dropped on arrival in ``apply_ops`` (zero resurrection).
TOMBSTONE_GC_AGE_S = 30 * 86400
#: Hard cap on the main database file, enforced as ``max_page_count`` in
#: :meth:`MemoryStore.connection`. Reaching it makes SQLite refuse a write with
#: SQLITE_FULL instead of growing the file. This is a SEPARATE budget from the
#: token quotas above: a store can hold token headroom and still be out of bytes,
#: which is why `lop memory status` reports both and why the refusal names the
#: byte cap.
#:
#: INTERIM (2026-10-24): this was 64 MiB, raised to 128 MiB only to restore this
#: host's ability to write facts. The store had run out of room under the old
#: bound: 62.9 MiB of 64 MiB (16,096 of 16,384 pages, 98.2%, freelist 0) when
#: two sync failures were observed, and at its cap later. The raise does NOT
#: restore peer sync by itself, and neither failure was caused by this cap: peer
#: ``d_1bb8...`` refuses our pushes because ITS OWN store is full, and
#: ``d_3836...`` refuses one operation on content grounds (``Sensitive path
#: refused``, retrying on an 1800 s floor).
#:
#: The defect this does NOT fix: ``ops`` is append-only and has no retention
#: bound of any kind. It is 38.2 MiB / 50,377 rows against 3.28 MiB of live
#: facts, 93% of it this device's own origin, and no age, cursor or capacity
#: mechanism removes anything. Raising the cap buys room; it does not bound the
#: journal.
#:
#: It comes back down when the bounded-journal design lands (all-heads +
#: tombstones retention with a snapshot/re-baseline path) AND the store drains
#: below 64 MiB, measured as ``storage_bytes`` from `lop memory status` after a
#: VACUUM. The VACUUM must come first: ``PRAGMA max_page_count`` silently clamps
#: to the current page count, so lowering it on a store whose file is still
#: larger — including one with reclaimable pages — does nothing. Nothing lowers
#: this at runtime: no code path writes a smaller ``max_page_count``, so
#: removing this raise is a deliberate follow-up change, not an automatic
#: behaviour. Treat any further raise the same way.
#:
#: STILL 128 MiB AFTER AUTOMATIC COMPACTION LANDED (2026-10-27, operator
#: decision D7), deliberately. The automatic pass
#: (:mod:`local_operator.memory_maintenance`) plus the peer-echo filter drain a
#: measured clone of this host's store from 75.2 MB to 44.6 MB, which meets the
#: drain condition on THIS host — but the fleet is mixed-version: a peer that
#: has not updated has neither the echo filter nor the auto pass, so its store
#: keeps the old growth curve, and a lower cap shipped now re-creates the
#: original outage there. The cap also has no growth data behind a new number
#: yet. Revisit after about two weeks of post-fix ``journal_prune`` /
#: ``storage_bytes`` history across the fleet.
#:
#: Accepted side effect: :meth:`MemoryStore._page_cap_refusal` keeps the generic
#: refusal when the host filesystem reports no more free space than this cap
#: (``disk_free <= cap_bytes``). Raising the cap to 128 MiB means a host with
#: 64-128 MiB free now loses the cap diagnosis it previously got; the guard is
#: deliberate (it avoids advising "forget facts" on a genuinely full disk), so
#: this is recorded rather than "fixed".
MAX_DB_BYTES = 128 * 1024 * 1024
#: Page size the cap is expressed against in :meth:`MemoryStore.connection`.
#: ``PRAGMA max_page_count`` takes pages, so the enforced byte cap is
#: ``(MAX_DB_BYTES // 4096) * page_size`` — for a default 4096-byte store that
#: is just MAX_DB_BYTES floored to a page. Status and the refusal report this
#: enforced number, never the unfloored constant, so 100% cannot sit beside a
#: cap SQLite does not apply.
CAP_PAGE_SIZE = 4096
#: Percent of the byte cap at which `lop memory status` says the store is near
#: full. The token thresholds warn ONCE on the write that crosses them; this one
#: is a status-surface warning, because a store at the byte cap refuses the next
#: write outright — there is no later write to carry the warning.
STORAGE_WARNING_PERCENT = 90
MAX_OWNER_OPS = 20000
MAX_REVISIONS = 128
#: One confirmed filter-based forget accepts this many facts. The human preview
#: must refuse ABOVE it rather than print a confirmation the store will reject:
#: a command that cannot run is worse than no command. Reachable within the caps
#: (measured in review round 1: 205 minimal facts fit the global 16,000-token
#: bank), so the preview checks it before offering anything.
MAX_BULK_FORGET = 200
MAX_TOMBSTONES = 5000
MAX_BATCH_BYTES = 256 * 1024
INVENTORY_HELP = (
    "Inventory is not the bank. Search ?q=words, read an ID, consolidate explicitly; "
    "retrieval does not refresh verification. Read guide://memory for structured "
    "write/edit, scopes and forgetting."
)
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_NAME = re.compile(r"[A-Z][A-Z0-9_]{2,63}")
# Contextual ID checks complement the shared credential shape table, which does
# not claim to recognise identity documents. Names such as secret PASSPORT_NO
# remain useful and are not values; numeric assignments/documents are refused.
#
# Every quantifier here is BOUNDED. guard() runs on up to 8 KiB per field on the
# agent's tool path, and an unbounded `[A-Z0-9 -]+` after a repeated keyword is
# the quadratic shape that froze the capture scanner (see memory_capture._LOCATOR).
_SSN = re.compile(r"(?<![\w-])\d{3}[ \t-]{1,3}\d{2}[ \t-]{1,3}\d{4}(?![\w-])")
# Card-like digit runs are only refused when they ALSO pass Luhn and start like an
# issuer range: bare 13-digit unix-ms timestamps and order numbers are ordinary
# data (QA Q2), and refusing them made them impossible to store or even search.
_CARDISH = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")
_ANCHORED = re.compile(
    r"\b(?:passport|ssn|social.security|driver.?s?.?licen[cs]e|licen[cs]e|national.id"
    r"|card.number|tax.?(?:id|number|no)|tin|ein|itin|nino|national.insurance|routing|sort.code)"
    r"(?:\s{0,3}(?:no\.?|number|num|\#)){0,1}(?:\s{1,3}(?:is|was|are)){0,1}"
    r"\s{0,3}[:=\#]{0,1}\s{0,3}"
    r"(?:[A-Z0-9]{0,24}\d[A-Z0-9-]{0,24}|[A-Z]{1,3}[ -]\d[A-Z0-9-]{0,24})"
    r"(?:[ -][A-Z0-9]{1,24}){0,3}",
    re.I,
)
# A bare "account" is ordinary prose; only an explicit number marker makes it a value.
_ACCOUNT = re.compile(
    r"\b(?:(?:bank.)?account|acct)\s{0,3}(?:no\.?|number|num|\#)\s{0,3}[:=]{0,1}\s{0,3}"
    r"[A-Z0-9][A-Z0-9 -]{4,24}",
    re.I,
)
_IBAN = re.compile(r"(?<![A-Z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}(?![A-Z0-9])", re.I)
# `password is X` prose. The verb list and the mixed-token requirement below keep
# "password policy: rotate quarterly" storable while "password is hunter2" is not.
_PROSE_SECRET = re.compile(
    r"\b(?:pass(?:word|phrase|code|wd)|pwd|login|credentials?)\b"
    r"(?:\s{1,3}for\s{1,3}[\w.-]{1,32}){0,1}\s{0,3}"
    r"(?:\bis\b|\bare\b|\bwas\b|=|:|->)\s{0,3}([^\n]{1,80})",
    re.I,
)
_PASSPHRASE_WORDS = re.compile(
    r"\bpassphrase\b\s{1,3}(?:(?:is|are|=|:)\s{1,3}){0,1}"
    r"(?!(?:policy|rules?|rotation|requirements?|length|manager|is|are|was|for|in|on|and|or)\b)"
    r"[a-z]{3,16}(?:\s{1,3}[a-z]{3,16}){3,}"
)
_HEX_RUN = re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{32,}(?![0-9A-Za-z])")
_B64_RUN = re.compile(r"(?<![\w+/=-])[A-Za-z0-9+/_-]{40,}={0,2}(?![\w+/=-])")
# A long opaque run (hex or base64) is ambiguous by SHAPE ALONE: an API key and a
# commit SHA, a tunnel hostname label or a content-addressed attachment name look the
# same. So the opaque rule classifies by shape PLUS CONTEXT, in this order:
#   1. named as a secret (``token``, ``api_key``, ``password``...) right before it, or the
#      dict field holding it is a secret name -> refused. The secret name is searched
#      ANYWHERE in the run's clause, not only as the nearest word: "Stripe API key (ref
#      <hex>)" and "deploy token for job <hex>" put an id word between the secret name
#      and its value, and the secret name must win (agent review round 1, B2);
#   2. a HEX run named as a public identifier (commit/sha/digest/hash, session/job/ask/
#      run/... id, uuid) right before it, or held by such a field -> stored. Never a
#      base64/alnum run: a 40-char mixed-case token after "id" is not a commit;
#   3. structurally a LOCATOR, not a value: a DNS label followed by a real hostname tail
#      (``<32hex>-lop.radienthq.com``) or a harness attachment blob in a LOCAL path
#      (``~/.local-operator/attachments/<hex>.<ext>``, ext in
#      ``_ATTACHMENT_EXTENSIONS``) or a public GitHub locator whose URL prefix ends
#      exactly where the run starts (``_PUBLIC_URL_PREFIX``) -> stored;
#   4. otherwise (bare and unnamed) -> refused: that is how a leaked key would be kept.
# Vendor-prefixed keys, JWTs, PEM blocks, bearer headers and ``name=value`` assignments
# never reach this rule's leniency: the shared ``redaction_shapes`` table refuses them
# first, whatever their context (see :func:`sensitive_spans`).
_PUBLIC_ID_CONTEXT = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:commit|sha(?:1|256|512)?|rev(?:ision)?|merge|cherry-pick|checksum|digest|hash|tag"
    r"|fingerprint|etag|uuid|guid|id|ids|session|job|ask|run|task|trace|span|request|event"
    r"|attachment|artifact|blob|object|ref|build|pipeline|device|tunnel|host(?:name)?"
    # memory's own relation fields: a fact ``replaces``/``supersedes`` another by its
    # minted id, and a revision/version token is an op id (UUID or promoted 64-hex).
    # A memory ``edit``'s ``old_text`` IS that revision token by the tool's contract
    # (memory_tools: "old_text is the revision token"); naming it here keeps the typed
    # arguments and the raw JSON carrier (``"old_text":"<hex>"``) judged alike.
    r"|replaces|supersedes|superseded[\s_-]?by|entity|op|version|parent|old[\s_-]?text)"
    r"(?:[\s_-]?ids?)?\W{0,4}\Z",
    re.I,
)
# Merge-status notes use the past tense, not the existing noun ``merge`` ID label.
# Only full Git object IDs get this extra reading: arbitrary opaque values after
# generic status prose must still fail closed. Keep it separate from ID vocabulary,
# which intentionally accepts other hex lengths (session IDs, checksums, etc.).
_MERGED_COMMIT_CONTEXT = re.compile(r"\bmerged(?:\s{1,3}as)?\s{1,3}[`\"']?\Z", re.I)
# Work notes also cite revisions without the word "commit". These are complete
# phrases, NOT extra public field names ("source", "base", ...). A reference
# starts a prose token, not a URL segment/query or assignment, and must end as
# one too. In particular, '-' and '_' delimit _HEX_RUN but can continue a key.
_REF_START = r"(?<!\S)[(\"'`<\[]*"
_REF_END = re.compile(r"[\])>\"'`]*[.,;:]?(?=\s|\Z)")
_REVISION_PREFIX = re.compile(
    _REF_START
    + r"(?:head(?: [0-9a-f]{40}, base)?|[#!][0-9]+ (?:merged(?: into origin/main)?|pushed) at) \Z",
    re.I | re.ASCII,
)
# Each of these needs BOTH sides. The MR and its source must share the
# secret check's bounded clause, and `source` itself must start a word of prose.
_REVISION_PHRASES = tuple(
    (re.compile(_REF_START + prefix + r" \Z", re.I | re.ASCII), suffix)
    for prefix, suffix in (
        (r"verified #[0-9]+", " patch"),
        (r"remediation", " pushed"),
        (r"![0-9]+(?=[ ,]).* source", ", merged"),
    )
)
# Only the observed 32-lowerhex members of the Team Bridge id families
# (team_bridge/types.py), or an exact Notion page locator. No generic /p/ rule.
_PAGE_OR_BRIDGE_PREFIX = re.compile(
    _REF_START + r"(?:bcv_|bcmsg_|Notion |https://app\.notion\.com/p/)\Z"
)
_SECRET_NAME_CONTEXT = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:secret|token|passw(?:or)?d|pwd|passphrase|api[\s_-]?key|access[\s_-]?key"
    r"|private[\s_-]?key|signing[\s_-]?key|credentials?|auth(?:orization)?|bearer|cookie"
    r"|key)s?(?![A-Za-z0-9])",
    re.I,
)
# The clause a secret name is looked for in: back to the last line break or sentence end,
# at most this many characters before the run (a name further away is another clause).
_CLAUSE_LOOKBACK = 64
_CLAUSE_BREAK = re.compile(r"[\n\r]|[.!?;]\s")


# What may follow a run for it to be a DNS label: optional rest of the label
# (``-lop``), then at least one more dot-separated label ending in an alphabetic TLD.
# Two labels minimum after the run, so ``<run>.py`` / ``<run>.bin`` (a file name, judged
# as one) is not mistaken for ``<run>.example.com``.
_HOST_TAIL = re.compile(
    r"(?:-[A-Za-z0-9-]*)?(?:\.[A-Za-z0-9-]+)+\.(?P<tld>[A-Za-z]{2,63})"
    r"(?![A-Za-z0-9-]|\.[A-Za-z0-9])"
)
# Final suffixes that make ``<run>.tar.gz`` / ``<run>.min.js`` a FILE name, not a host
# (agent review round 1, m2). Not exhaustive: a file named like a host still reads as
# one, which is why a secret name in the clause is checked first.
_FILE_SUFFIXES = frozenset(
    "gz bz2 xz zst zip tgz tar 7z json yaml yml toml txt log md csv tsv py js ts mjs cjs "
    "html css png jpg jpeg gif webp svg pdf bin dat db sqlite pem key crt env cfg conf ini".split()
)
# A harness attachment blob, judged as part of a LOCAL path token (no ``scheme://``):
# the store mints ``<hex digest>.bin`` (session/attachments.py), and agents also cite
# rendered copies by their media/document extension (issue #3573).
_LOCAL_ATTACHMENT_PREFIX = re.compile(
    r"(?:^|[\s(\"'`=])(?:~|\.{1,2}|[A-Za-z]:)?[^\s:]*[/\\]attachments[/\\]\Z"
)
# Extensions a harness attachment name may carry (issue #3573). A small NAMED allowlist,
# not "any suffix": ``<hex>.env`` / ``<hex>.png.env`` must stay refused, so the extension
# has to be the FINAL suffix (the lookahead refuses ``.png.env`` and ``.pngx``). Shared by
# the opaque-run rule and the config-dir path exemption (``_ATTACHMENT_BLOB``) so the
# two can never disagree about which attachment names are locators.
_ATTACHMENT_EXTENSIONS = ("bin", "png", "jpg", "jpeg", "gif", "webp", "heic", "pdf", "json", "txt")
_ATTACHMENT_SUFFIX = re.compile(
    r"\.(?:" + "|".join(_ATTACHMENT_EXTENSIONS) + r")(?![A-Za-z0-9]|\.[A-Za-z0-9])"
)
# Public GitHub locators whose path segment IS a hex id (issue #3573): a commit
# (``/commit/<sha>``, ``/commits/<sha>``, ``/pull/<N>/commits/<sha>``), a ``#diff-<sha256>``
# file anchor inside a github.com URL, and a gist id (``gist.github.com/[<user>/]<id>``).
# WHY host-anchored, not path-anchored: webhook and signed-URL secrets live under
# arbitrary-host paths (``https://hooks.example.com/attachments/<hex>``,
# ``…/runs/<hex>``), so a segment name alone never proves a locator (agent review
# round 1, B1; QA Q1/Q4). WHY ``\Z``: the prefix must END where the classified run
# STARTS, so only the run that is the locator id is exempt, never an unrelated value
# later in the sentence (M1/Q2). The lookbehind demands a token boundary (start,
# whitespace, bracket or quote; not ``=``, so a ``?u=`` query value on another host is
# never read as the host) before the optional scheme, which refuses ``evilgithub.com``
# and ``evil.example/github.com``;
# the literal ``/`` right after the host refuses ``github.com.evil.example``.
# Deliberately NOT covered: ``/runs/<hex>`` on any host — GitHub Actions run ids are
# decimal (never refused) and no public hex-run host is known, so matching ``/runs/``
# would only reopen the webhook class. ``#diff-`` may not cross whitespace.
_PUBLIC_URL_PREFIX = re.compile(
    r"(?<![^\s(\"'`<\[])(?:https?://)?"
    r"(?:"
    r"(?:www\.)?github\.com/[^/\s?#]+/[^/\s?#]+/"
    r"(?:commits?/|pull/\d+/commits/|[^\s#]*#diff-)"
    r"|gist\.github\.com/(?:[^/\s?#]+/)?"
    r")\Z",
    re.I,
)

# Back-compat alias: the digest vocabulary is now part of the public-id context.
_DIGEST_CONTEXT = _PUBLIC_ID_CONTEXT
_SYMBOLS = set("!@$%^&*")
# Cyrillic/Greek look-alikes of Latin letters, so a keyword like "pаssport" (Cyrillic
# a) still matches. Matching copy only; the stored text is never rewritten.
_CONFUSABLES = {
    ord(a): b
    for a, b in zip(
        "аеорсхуіјѕАВЕКМНОРСТХΑΒΕΖΗΙΚΜΝΟΡΤΥΧοαρ", "aeopcxyijsABEKMHOPCTXABEZHIKMNOPTYXoap"
    )
}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _fold(text: str) -> str:
    """Matching copy of ``text``: NFKC, invisible/format chars removed, digits ASCII.

    ``SSN 1<ZWSP>23-45-6789`` stored raw in the DB, session journal and transcript
    before this existed (QA Q1): the shape tables are ASCII-literal. The folded
    copy is only ever compared, never stored or echoed.
    """
    if text.isascii() and not _CONTROL.search(text):
        return text
    out: list[str] = []
    for ch in unicodedata.normalize("NFKC", text).translate(_CONFUSABLES):
        category = unicodedata.category(ch)
        if category in ("Cf", "Mn", "Me", "Co", "Cs") or (category == "Cc" and ch not in "\n\t\r"):
            continue
        if category == "Nd":
            ch = str(unicodedata.decimal(ch))
        elif category == "Pd" or ch == "\u2212":
            ch = "-"
        elif category in ("Zs", "Zl", "Zp"):
            ch = " "
        out.append(ch)
    return "".join(out)


# Work/lane/progress locators and status verbs. GLOBAL memory is for durable user facts;
# MR/CI/release status and lane next-steps belong in a session bank. These patterns are
# deliberately narrow: they require WORK CONTEXT next to the locator, and are only ever
# matched against the FOLDED copy (never stored or echoed).
#
# QA round 1 (M-1): a bare `#N` is how people write chapters, order/invoice/room/seat
# and extension numbers (`Office #4`, `order #1123`), and `next step`/`HOLD` occur in
# ordinary prose (`next step is to fold in the flour`, `a HOLD on the cheque`). A locator
# alone is therefore NOT a marker: it must sit next to a work word.
#
# Code review rounds 1/3 (M-1/F-3): `mrs?` under re.I matched the honorific Mr/Mrs
# (`Mr Okafor lives at #12`, `mr smith lives at #12`). The merge-request abbreviation
# is therefore UPPERCASE-ONLY here (`MR`, `MRs`); the lowercase form is never a tracker
# word. GitLab work uses `!N`, which is matched absolutely.
#
# Live global-bank evidence (5 rows an agent stored as "durable" while it was
# really session work): every miss was ONE missing shape, not a missing classifier,
# and each fix below is scoped to the shape that let its row through —
#   `Saver releases so far: agent-server #233 live`  → the word list was singular-only,
#     so a real tracker ref had no work word beside it;
#   `PR3078 R1 remediation: …`                        → an unspaced ref (see _WORK_REF);
#   `Session todo: query …`, `next action is mcp__cloudflare_whoami`,
#     `task progress on this workstream`               → plan/progress phrases with no
#     status verb and no locator to sit beside (see _SESSION_TODO/_TASK_PROGRESS).
#
# KNOWN BOUNDARY (documented, not debt): this is a bounded SHAPE rule, so prose work
# text with no locator (`Fleet scratchpad purge 2026-10-15/16: …`) and hyphenated keys
# (`LOH-13`, `PR34`) still pass. Catching those needs a classifier, which the design
# deliberately rejects; the guide states this bound rather than overclaiming.
#
# Round 1 review (B-1/M-1) and QA (Q-1..Q-4) narrowed this widening in one
# direction: a word list is not a shape. Every arm below now needs the SAME work
# context its neighbours always needed, and the person-level nouns a widening swept
# in (`tickets`, `issues`, `branches`) are work only beside a work VERB or a REVIEW
# state — `tickets` is a box office, `issues` a medical file, `branches` a storm's
# damage. Every boundary has a negative test drawn from ordinary prose (and, where
# one exists, from the live global bank's personal rows), and each arm below was
# measured against that bank.
#
# THE BIAS IN DOUBT IS "STORE THE FACT", and the asymmetry is NOT covered by a safety
# net: `lop memory triage` decides with the same `fact_markers` this guard uses (see
# `memory_triage`), so it cannot surface a note the guard let through. A slip is
# therefore found only by a human reading `lop memory show`, and the remedy is a manual
# `lop memory move` or a re-worded note. A personal fact a shape rule refuses, by
# contrast, is silent data loss — the writer is told to rephrase and the fact is gone if
# they do not. Both sides are expensive; the refusal is the irreversible one, so when a
# candidate arm needs a new English word to catch one more work row, the answer is
# usually no. That is why `push`, `squash`, `check`, `ticket`, `issue`, `sprint`,
# `milestone` and `deliverable` are not work context anywhere below — each was measured
# refusing ordinary prose.
#
#: Nouns that are work vocabulary in ANY sentence: nobody keeps a "PR", a "release"
#: or a "deploy" in the ordinary-prose sense. The label is what a refusal reports.
_WORK_NOUN_PARTS: tuple[tuple[str, str], ...] = (
    ("pr", r"prs?"),
    ("MR", r"(?-i:MRs?)"),
    ("release", r"releases?"),
    ("merge", r"merges?"),
    ("ci", r"ci"),
    ("deploy", r"deploys?"),
    ("rollout", r"rollouts?"),
    ("pipeline", r"pipelines?"),
    ("worktree", r"worktrees?"),
    ("lane", r"lanes?"),
)
_WORK_NOUN = "|".join(part for _, part in _WORK_NOUN_PARTS)
#: A person-level noun that is a work subject only beside a review state: `branch` is
#: also a tree's, and QA round 1 (Q-1) is why the singular must stay matchable while
#: `Heavy snow can hold the branches down` must not be.
_BRANCH_NOUN = r"branch(?:es)?"
#: Unambiguous work context: no ordinary-English meaning, so one of these next to a
#: `next step`/`next action` phrase IS work text. There is deliberately NO verb list
#: here. `push`, `squash`, `merge`, `deploy` and `cherry-pick` are English verbs —
#: `push the pram`, `squash the tomatoes`, `cherry-pick the ripe fruit`, `merge the
#: two jars of jam` — and two review rounds proved the point by refusing exactly that
#: prose (review round 2, M-1; QA round 2, QA2-1). A word list cannot tell work from
#: cooking, so the dimension is gone rather than widened again. `rebase`, `worktree`,
#: `pipeline` and `mcp__…` are safe because no personal sentence uses them.
_WORK_TOKEN = (
    r"\b(?:prs?|(?-i:MRs?)|commits?|sha|ci|pipelines?|worktrees?|rebase[sd]?|deploys?|"
    r"rollouts?)\b"
    r"|\bmcp__\w+\b"
    r"|(?<![\w#])#\d{1,6}\b"
)
#: A review state, the one cue that makes a person-level noun a work subject.
_REVIEW_STATE = r"pending|review|reviewed|awaiting|blocked|approved|checks"

_WORK_WORD = (
    r"prs?|pull requests?|merge requests?|(?-i:MRs?)|issue|ticket|ci|pipelines?|"
    r"builds?|commits?|sha|branch(?:es)?|rebase[sd]?|squash(?:ed)?|deploys?|releases?|"
    r"rollouts?|lane|backlogs?|sprints?|milestones?|tracker|jira|linear|holding|blocked|"
    r"pending|awaiting|drivable|wip"
)
_WORK_REF = re.compile(
    r"\b(?:" + _WORK_WORD + r")\b[^.\n]{0,24}(?<![\w#])#\d{1,6}\b"
    r"|(?<![\w#])#\d{1,6}\b[^.\n]{0,24}\b(?:" + _WORK_WORD + r")\b"
    r"|(?<![\w!])!\d{1,6}\b"
    # Unspaced shorthand needs the shape a status line has — `PR3078` at the START of
    # a line — not just the token. Ungated, `PR` + 3-6 digits is also how personal
    # identifiers are written: `PR` is Philippine Airlines' IATA code (`Flight PR102
    # Manila to Sydney`), and policy, medical-record and bay numbers are written the
    # same way (review round 1, B-1). The row this arm exists for opens with it:
    # `PR3078 R1 remediation: all source edits done`, including the list form an agent
    # writes a note in (`- PR3078 …`, `1. PR3078 …`). A mid-sentence `PR3078` is
    # therefore NOT a marker, and a personal identifier that OPENS a line
    # (`PR1234 is the bay I use`) IS refused — the cost of keying on position, stated
    # in the guide as well as here so it is not only in a PR thread.
    r"|^[ \t]*(?:[-*+][ \t]+|\d+[.)][ \t]+)?(?-i:PR|MR)\d{3,6}\b",
    re.I | re.M,
)
# A named commit needs a LETTER in the hash: `commit 5000000` is ordinary prose, an
# all-letter abbreviation (`cafebabe`) is not.
_WORK_SHA = re.compile(r"\b(?:commit|sha|head)\s+(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b", re.I)
_CI_STATUS = re.compile(
    r"\b(?:ci|pipeline|build|checks)\b[^.\n]{0,24}"
    r"\b(?:green|red|pass(?:ed|ing)?|fail(?:ed|ing)?)\b",
    re.I,
)
# `PR`/`MR` are also permanent residency, public relations and a person
# (`My PR application merged into the family one`, `The PR agency merged with a rival`),
# so noun-then-verb needs TIGHT adjacency, or only a copula/auxiliary between.
_MERGE_STATUS = re.compile(
    r"\b(?:merged|merge[sd]?|rebase[sd]?|squash(?:ed)?)\b[^.\n]{0,20}"
    r"\b(?:prs?|(?-i:MRs?)|#\d|into main)\b"
    r"|\b(?:prs?|(?-i:MRs?))\b(?:\s+(?:was|is|are|were|been|has|had|gets?|got|now))?\s{0,4}"
    r"(?:merged|merge[sd]?|rebase[sd]?|squash(?:ed)?)\b",
    re.I,
)
_RELEASE_CUT = re.compile(r"\b(?:cut|land|ship|tag)\b[^.\n]{0,20}\b(?:(?:the )?release|v\d)", re.I)
# `next action` needs the SAME work context as `next step`, never standing alone (QA
# round 1, M-1: `next step is to fold in the flour` is personal prose), and that
# context must be a token with no ordinary-English meaning — see `_WORK_TOKEN`. The
# REVERSE order (`the release lane next step is the merge`) keeps the work-noun set:
# there the noun is the locator and `next step` only confirms it, and no ordinary
# sentence puts a household noun in front of that phrase.
_NEXT_STEP = re.compile(
    r"\bnext (?:step|lane|action)\b[^.\n]{0,40}(?:" + _WORK_TOKEN + r")"
    r"|\b(?:the )?(?:" + _WORK_NOUN + r")\b[^.\n]{0,24}\bnext (?:step|lane)\b",
    re.I,
)
# `session todo` is the phrase an agent uses for its own queue; `todo` alone is
# ordinary prose (`the todo list for the trip is on the fridge`). Operator decision
# on QA round 1 Q-3: KEEP refusing it — a global fact should never carry
# session-narration framing — but the refusal has to be actionable, which is why
# `scope_fit` now points the writer at the fact itself without the prefix.
_SESSION_TODO = re.compile(r"\bsession todos?\b", re.I)
# The live row that motivated the plan/progress widening reads `task progress on this
# workstream`, and the noun list beside it is gone (review round 2, m-1: `sprint
# training`, `marathon milestones` and `wedding deliverables` are ordinary prose).
# What is left is the REPORT shape, never the bare phrase: the operator's own stored
# boundaries preference reads `… not task progress, release status, transient approvals
# …`, a prohibition list rather than a report, and refusing it is the silent data loss
# this guard exists to prevent (live row 01a141b9). The arms are exactly a colon or
# `is`/`was`/`on` after the phrase — those four, no more. `for` was tried and dropped
# (review round 3, r3-1): `my task progress for the 10k plan is fine` is a personal
# statement, so the arm is enumerated, not guessed, and each arm has a test.
_TASK_PROGRESS = re.compile(r"\btask progress\b\s*(?::|\bis\b|\bwas\b|\bon\b)", re.I)
_REMAINING_WORK = re.compile(r"\bremaining work\b", re.I)


def _hold_shape(noun: str) -> re.Pattern[str]:
    """`HOLD` next to ONE work noun, either order — the arm that names that noun."""
    return re.compile(
        r"(?<![\w-])HOLD(?![\w-])[^.\n]{0,30}\b(?:" + noun + r")\b"
        r"|\b(?:" + noun + r")\b[^.\n]{0,30}(?<![\w-])HOLD(?![\w-])",
        re.I,
    )


#: A work-context HOLD: the token must concern a PR/MR/release/lane/merge/CI/deploy,
#: not a bank/parcel/dry-cleaner hold an ordinary person records. `lane` stays
#: SINGULAR here: with `lanes` a stored disk-reclaim rule (`while other lanes hold the
#: uv cache lock`) became a match on the plural alone. Person-level nouns are absent
#: for the same reason (`a HOLD on the concert tickets`, `a hold on all issues of the
#: newsletter`) — a branch reaches this arm only through its review-state cue below.
_HOLD_NOUN_PARTS: tuple[tuple[str, str], ...] = (
    ("pr", r"prs?"),
    ("MR", r"(?-i:MRs?)"),
    ("release", r"releases?"),
    ("merge", r"merges?"),
    ("ci", r"ci"),
    ("deploy", r"deploys?"),
    ("rollout", r"rollouts?"),
    ("lane", r"lane"),
)
# `HOLD pending review on the branch` is work text (base refused it and must keep
# refusing it, QA round 1 Q-1), while `Heavy snow can hold the branches down` is not:
# the branch needs a review state to be a work subject. Only `branch` gets this arm —
# `tickets` and `issues` are box-office and medical-file words, so they stay out of
# every HOLD arm (review round 1, m-1).
_HOLD_BRANCH = re.compile(
    r"(?<![\w-])HOLD(?![\w-])[^.\n]{0,20}\b(?:"
    + _REVIEW_STATE
    + r")\b[^.\n]{0,30}\b"
    + _BRANCH_NOUN
    + r"\b"
    r"|\b"
    + _BRANCH_NOUN
    + r"\b[^.\n]{0,20}\b(?:"
    + _REVIEW_STATE
    + r")\b[^.\n]{0,30}(?<![\w-])HOLD(?![\w-])",
    re.I,
)

# Three narrow SHAPES the original four missed on the live global bank (2026-10-27:
# they flagged 2 of 78 rows, while 28 were plainly one session's work). Each is a
# shape, not a topic, and each was checked against the bank's personal rows
# (contacts, handles, preferences, disk rules), none of which it matches.
# A 12-hex session ID, bare after "session" or parenthesised: a global fact that
# names a session is session-scoped by construction.
# The parenthesised form needs a hex LETTER: a 12-digit phone or account number
# in parentheses is personal data, not a session ID.
_SESSION_SELF_REF = re.compile(
    r"\bsession\s+[0-9a-f]{12}\b|\(\s*(?=[0-9]*[a-f])[0-9a-f]{12}\s*\)", re.I
)
# A line that OPENS as a goal statement ("Session goal (…):", "Lane goal:").
_GOAL_STATEMENT = re.compile(
    r"^\s*(?:session |lane |programme |campaign )?goal\b[^\n]{0,30}[:(]", re.I | re.M
)
# An ISO date within 200 characters of a delivery noun: a dated work log, which
# a durable personal fact ("born 1990-04-02") does not carry. `lane` is matched
# lowercase only: a capitalised "Lane" is a street ("Miikan Lane"), which made a
# verified registered address read as work on the live bank (2026-10-27).
_DATED_WORK_NOUN = (
    r"(?:\b(?:PR|MR|merged|release|QA|review|round|worktree|CI|gate)\b"
    r"|\b(?-i:lane)\b|\bv\d+\.\d+\.\d+\b)"
)
_DATED_WORK_LOG = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b[\s\S]{0,200}?"
    + _DATED_WORK_NOUN
    + r"|"
    + _DATED_WORK_NOUN
    + r"[\s\S]{0,200}?\b\d{4}-\d{2}-\d{2}\b",
    re.I,
)
# Exact twin of ``_SESSION_SELF_REF`` for ephemeral scratchpad document handles
# (12-hex id containing at least one a-f letter so plain 12-digit numbers store).
_SCRATCHPAD_REF = re.compile(r"\bscratchpad\s+(?=[0-9a-f]*[a-f])[0-9a-f]{12}\b", re.I)
# Numbered execution-lane incident notes ("Lane5 evidence loss #2", "lane 3 blocker");
# requiring an attached digit keeps street names ("Miikan Lane") and prose ("other lanes") safe.
_LANE_INCIDENT = re.compile(r"\blane\s*\d+\b[^.\n]{0,40}\b(?:evidence\s+loss|blocker|wip)\b", re.I)

#: The closed vocabulary a refusal reports, one row per SHAPE. Splitting them is what
#: lets a refusal name the shape that matched (`session-todo`, `hold-branch`) instead
#: of a coarse bucket (QA round 1, Q-4), and `memory_inspect`/`memory triage` read the
#: names straight out of this table.
_WORK_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tracker-ref", _WORK_REF),
    ("named-commit", _WORK_SHA),
    ("ci-status", _CI_STATUS),
    ("merge-status", _MERGE_STATUS),
    ("release-cut", _RELEASE_CUT),
    ("next-step", _NEXT_STEP),
    ("session-todo", _SESSION_TODO),
    ("task-progress", _TASK_PROGRESS),
    ("remaining-work", _REMAINING_WORK),
    ("hold-branch", _HOLD_BRANCH),
    *tuple((f"hold-{name}", _hold_shape(noun)) for name, noun in _HOLD_NOUN_PARTS),
    ("session-self-reference", _SESSION_SELF_REF),
    ("goal-statement", _GOAL_STATEMENT),
    ("dated-work-log", _DATED_WORK_LOG),
    ("scratchpad-ref", _SCRATCHPAD_REF),
    ("lane-incident", _LANE_INCIDENT),
)


def work_progress_markers(text: str) -> list[str]:
    """Names of work/lane/progress shapes in ``text`` — value-free, never the match.

    One name per SHAPE out of the closed vocabulary in :data:`_WORK_SHAPES`, so a
    refusal can say which shape fired (``session-todo``, ``hold-branch``) instead of a
    coarse bucket that mixes a plan phrase with a CI status (QA round 1, Q-4). The
    names are the whole output; no matched text leaves this function.
    """
    folded = _fold(text)
    return [name for name, pattern in _WORK_SHAPES if pattern.search(folded)]


def fact_markers(fact: dict[str, Any]) -> list[str]:
    """Work-marker NAMES over a fact's text fields — the one haystack definition.

    ``scope_fit`` (the write refusal), ``memory_inspect`` (the candidate column) and
    ``lop memory triage`` (the move plan) all read this, so a row one of them calls
    work-shaped is exactly a row a new global write would refuse.
    """
    haystack = "\n".join(str(fact.get(key) or "") for key in ("title", "body", "subject"))
    for key in ("tags", "aliases"):
        value = fact.get(key) or []
        if isinstance(value, list):
            haystack += "\n" + "\n".join(str(item) for item in value)
    return work_progress_markers(haystack)


def scope_fit(scope: str, fact: dict[str, Any]) -> None:
    """Refuse work/lane/progress content in the GLOBAL bank, before any write.

    A bounded SHAPE rule, not a classifier. It refuses, and NAMES, a tracker ref
    (``PR #12``, ``!1234``, a line that OPENS with ``PR3078``), a named commit, a
    CI/merge/release status verb, a ``next step``/``next action`` phrase carrying work
    context, a ``session todo`` line, a ``task progress`` report (``task progress:``,
    ``task progress on …``, ``task progress is …``), a
    work-context ``HOLD``, a session self-reference, a goal statement and a dated work
    log — see :data:`_WORK_SHAPES`. Global is for durable personal facts, contacts,
    preferences, environment; work state belongs in a session bank.

    Value-free refusal (no offending text echoed, only the shape names); explicit
    session/team/agent writes and every wire/import path are untouched, and forget is
    never reached here.
    """
    if scope != "global" or not isinstance(fact, dict):
        return
    markers = fact_markers(fact)
    if markers:
        # Marker NAMES only (a closed vocabulary), never the matched text, and both
        # routes that work: the tool's scope and the URL form.
        # Actionable, not just a refusal (QA round 1, Q-3): the shape is named, and
        # the writer is told to keep the FACT and drop the session framing. Sending a
        # personal reminder to `session` alone would let it die with the conversation,
        # which is the harm; a global fact should simply not carry `Session todo:`.
        raise MemoryError(
            f"This looks like session work ({', '.join(markers)}). It was not stored. "
            "Store the fact itself in global — drop the session framing (a "
            "`Session todo:` or `next step:` prefix) and keep the reminder body; for "
            'state that should live with the conversation use `scope="session"` '
            "(memory://session) instead. Global is for durable personal facts, contacts, "
            "preferences and environment."
        )


def _card_issuer_range(digits: str) -> bool:
    """Known payment-card prefix AND length. Random 13-digit ids (unix-ms, order numbers)
    pass Luhn about one time in ten, so Luhn alone refused ordinary data (QA Q2)."""
    n = len(digits)
    two = int(digits[:2])
    return (
        (digits[0] == "4" and n in (13, 16, 19))
        or (n == 16 and (51 <= two <= 55 or 2221 <= int(digits[:4]) <= 2720))
        or (n == 15 and two in (34, 37))
        or (16 <= n <= 19 and (digits[:4] == "6011" or two in (65, 35, 62) or digits[0] == "6"))
        or (14 <= n <= 19 and (two in (36, 38, 39) or 300 <= int(digits[:3]) <= 305))
        or (12 <= n <= 19 and two in (50, 56, 57, 58))
    )


def _luhn(digits: str) -> bool:
    total = 0
    for index, ch in enumerate(reversed(digits)):
        n = int(ch)
        if index % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _mixed_token(chunk: str) -> bool:
    """A password-looking token: letters AND digits/symbols, not a path, URL or NAME."""
    for raw in chunk.split():
        token = raw.strip("\"'`.,;)(")
        # SHOUTY_SNAKE is the NAME-reference form we ask agents to use; it is never a value.
        if (
            len(token) < 4
            or "/" in token
            or token.startswith(("http", "~"))
            or _NAME.fullmatch(token)
        ):
            continue
        if any(c.isalpha() for c in token) and any(c.isdigit() or c in _SYMBOLS for c in token):
            return True
    return False


def _work_reference(text: str, start: int, end: int, clause_start: int) -> bool:
    """Only the run adjacent to a known locator, within this same clause."""
    if end - start not in (32, 40) or not _REF_END.match(text, end):
        return False
    if end - start == 32:
        return (
            text[start:end] == text[start:end].lower()
            and _PAGE_OR_BRIDGE_PREFIX.search(text, clause_start, start) is not None
        )
    if _REVISION_PREFIX.search(text, clause_start, start):
        return True
    # Without the other half of the phrase these labels are ambiguous.
    return any(
        text.startswith(suffix, end)
        and _REF_END.match(text, end + len(suffix))
        and prefix.search(text, clause_start, start)
        for prefix, suffix in _REVISION_PHRASES
    )


def _literal_reference_starts(original: str) -> set[int]:
    """Map literal references to folded offsets, not vice versa.

    Folding may expose a secret name, but must not *mint* a trusted host, bridge
    prefix or hex run from lookalikes or invisible characters. Fold the gaps once,
    so unrelated Unicode (including length-changing ellipses) is harmless.
    """
    starts: set[int] = set()
    previous = offset = 0
    for match in _HEX_RUN.finditer(original):
        start, end = match.span()
        if _work_reference(original, start, end, max(0, start - _CLAUSE_LOOKBACK)):
            offset += len(_fold(original[previous:start]))
            starts.add(offset)
            previous = end
            offset += end - start
    return starts


def _opaque_verdict(
    text: str,
    start: int,
    end: int,
    field: str | None,
    *,
    hex_run: bool = True,
    literal: bool = True,
) -> str | None:
    """Classify the opaque run ``text[start:end]``: None = identifier/locator, else a kind.

    See the ordered rules above ``_PUBLIC_ID_CONTEXT``. ``field`` is the dict key path
    that held the string (``body``, ``sha``, ``source.session``...); its LAST segment is
    the nearest name a structured value has, exactly as a prose word before the run is.
    """
    window = text[max(0, start - _CLAUSE_LOOKBACK) : start]
    breaks = list(_CLAUSE_BREAK.finditer(window))
    clause = window[breaks[-1].end() :] if breaks else window
    leaf = (field or "").rsplit(".", 1)[-1]
    if _SECRET_NAME_CONTEXT.search(clause) or (leaf and _SECRET_NAME_CONTEXT.search(leaf)):
        return "named-secret"
    if hex_run:
        before = text[max(0, start - 24) : start]
        if _PUBLIC_ID_CONTEXT.search(before) or (leaf and _PUBLIC_ID_CONTEXT.search(leaf)):
            return None
        if end - start in (40, 64) and _MERGED_COMMIT_CONTEXT.search(before):
            # Secret-name priority above and vendor/JWT/PEM/bearer checks in the
            # shared shape table still win, even inside this public syntax.
            return None
        if literal and _work_reference(text, start, end, start - len(clause)):
            return None
        if _ATTACHMENT_SUFFIX.match(text, end) and _LOCAL_ATTACHMENT_PREFIX.search(
            text[max(0, start - 512) : start]
        ):
            # A content-addressed attachment blob in a LOCAL path: the harness mints
            # that name and shows it to the agent. A URL (``https://…/attachments/…``)
            # or any other segment stays refused: webhook and signed-URL secrets live
            # there (agent review round 1, m1).
            return None
        # A public GitHub locator whose prefix ends exactly at this run (issue #3573).
        # ``pos``/``endpos`` (not a slice) keep the lookbehind reading the real text,
        # so a prefix cut by the 512-char window refuses rather than matching mid-token.
        # A secret name in the clause already won above.
        if _PUBLIC_URL_PREFIX.search(text, max(0, start - 512), start):
            return None
    tail = _HOST_TAIL.match(text, end)
    # Only a run that CAN be a DNS label gets the hostname reading: hex, or lowercase
    # letters/digits/hyphens of label length. A mixed-case or ``+/_=`` run followed by
    # ``.evil.example`` is a key shape, not a label (agent review round 2, m-1).
    # 63 is the DNS label limit (RFC 1035); a longer run cannot be a label (round 3, m-2).
    label = (hex_run and end - start <= 63) or re.fullmatch(
        r"[0-9a-z-]{1,63}", text[start:end]
    ) is not None
    if label and tail and tail.group("tld").lower() not in _FILE_SUFFIXES:
        # A DNS label (``<hex>-lop.radienthq.com``, ``a.<hex>.example.com``). A run after
        # a dot with NO hostname tail (``dp.st.dev.<run>``, ``v1.<run>``) is a prefixed
        # token, not a label, and is refused (agent review round 1, M1).
        return None
    return "opaque"


def _rule_spans(
    text: str, field: str | None = None, *, opaque: bool = True, original: str | None = None
) -> list[tuple[str, int, int]]:
    """``(kind, start, end)`` for every memory-specific sensitive shape in FOLDED text.

    Heuristic pattern guard. Not proof of absence. The kinds are value-free labels so a
    refusal can say WHAT tripped and WHERE without echoing the value. One rule for every
    caller: the opaque long-hex/base64 rule used to be opt-in (``opaque=True`` on fact
    free-text fields only), so ``guard(text)`` and the tool path disagreed on the same
    string; it is now always on and context-classified (:func:`_opaque_verdict`), which
    is what lets structural ids and hashes pass without a per-call flag.
    """
    spans: list[tuple[str, int, int]] = []
    for match in _SSN.finditer(text):
        spans.append(("ssn", *match.span()))
    for match in _CARDISH.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _card_issuer_range(digits) and _luhn(digits):
            spans.append(("payment-card", *match.span()))
    for match in _ANCHORED.finditer(text):
        if sum(c.isdigit() for c in match.group()) >= 5:
            spans.append(("document-number", *match.span()))
    for match in _ACCOUNT.finditer(text):
        if sum(c.isdigit() for c in match.group()) >= 5:
            spans.append(("account-number", *match.span()))
    for match in _IBAN.finditer(text):
        compact = match.group().replace(" ", "")
        if 15 <= len(compact) <= 34:
            rearranged = compact[4:] + compact[:4]
            number = "".join(str(int(c, 36)) for c in rearranged.upper())
            if int(number) % 97 == 1:
                spans.append(("iban", *match.span()))
    for match in _PROSE_SECRET.finditer(text):
        if _mixed_token(match.group(1)):
            spans.append(("named-secret", *match.span(1)))
    for match in _PASSPHRASE_WORDS.finditer(text):
        spans.append(("passphrase", *match.span()))
    if not opaque:
        return spans
    view = text
    literal = _literal_reference_starts(original) if original is not None else None
    for match in _HEX_RUN.finditer(view):
        # A key or digest drawn at random uses most of the 16 hex digits (two or fewer
        # distinct in 32 draws has probability < 1e-30); a run like ``aaaa…`` or
        # ``0101…`` is padding or a placeholder, not a credential.
        if len(set(match.group().lower())) < 3:
            continue
        verdict = _opaque_verdict(
            view,
            match.start(),
            match.end(),
            field,
            literal=literal is None or match.start() in literal,
        )
        if verdict:
            spans.append(("opaque-hex" if verdict == "opaque" else verdict, *match.span()))
    for match in _B64_RUN.finditer(view):
        token = match.group()
        if (
            any(c.isdigit() for c in token)
            and any(c.isupper() for c in token)
            and any(c.islower() for c in token)
            and token.count("/") <= 3
            and sum(token.count(c) for c in "-_") <= 3
        ):
            verdict = _opaque_verdict(view, match.start(), match.end(), field, hex_run=False)
            if verdict:
                spans.append(("opaque-base64" if verdict == "opaque" else verdict, *match.span()))
    return spans


def _looks_sensitive(text: str) -> bool:
    return bool(_rule_spans(text))


@dataclass(frozen=True)
class SensitiveSpan:
    """One refused span: WHERE and WHAT, never the value.

    ``start``/``end`` index the caller's ORIGINAL string (Python characters). They are
    ``None`` when the match exists only in the folded copy (invisible or look-alike
    characters moved the offsets): the refusal still names the field and kind, and a
    retention mask must then fail closed. ``complete`` is False when masking
    ``[start, end)`` is not known to remove the whole credential.
    """

    field: str | None
    kind: str
    start: int | None
    end: int | None
    complete: bool = True


def sensitive_spans(
    text: str, *, field: str | None = None, opaque: bool = True
) -> list[SensitiveSpan]:
    """Every sensitive span in ``text``: the shared credential table, then memory rules.

    The shared ``redaction_shapes`` table (vendor key prefixes, JWT, PEM, bearer
    headers, ``name=value`` credential assignments...) is the ONE secret detector this
    reuses; its labels are reported verbatim. Memory adds PII and opaque-run rules.
    """
    return _sensitive_spans(text, field=field, opaque=opaque)


def _sensitive_spans(
    text: str, *, field: str | None, opaque: bool, first_only: bool = False
) -> list[SensitiveSpan]:
    from local_operator.redaction_shapes import scrub_shapes_with_hits

    found: list[SensitiveSpan] = []
    seen: set[str] = set()
    for hit in scrub_shapes_with_hits(text)[1]:
        seen.add(hit.label)
        window_at = text.find(hit.window) if hit.window else -1
        value_at = text.find(hit.value, window_at if window_at >= 0 else 0) if hit.value else -1
        if value_at >= 0:
            found.append(
                SensitiveSpan(field, hit.label, value_at, value_at + len(hit.value), hit.complete)
            )
        elif window_at >= 0:
            found.append(
                SensitiveSpan(
                    field, hit.label, window_at, window_at + len(hit.window), hit.complete
                )
            )
        else:
            found.append(SensitiveSpan(field, hit.label, None, None, False))
        if first_only:
            return found
    folded = _fold(text)
    if folded != text:
        for label in match_shape_names(folded):
            if label not in seen:
                found.append(SensitiveSpan(field, label, None, None, False))
                if first_only:
                    return found
    exact = folded == text
    shared: list[tuple[int, int]] = []
    for span in found:
        if span.start is not None and span.end is not None:
            shared.append((span.start, span.end))
    for kind, start, end in _rule_spans(
        folded, field, opaque=opaque, original=None if exact else text
    ):
        if exact and any(a <= start and end <= b for a, b in shared):
            continue  # one span, one report: the first (most specific) label wins
        if exact:
            found.append(SensitiveSpan(field, kind, start, end))
            shared.append((start, end))
        else:
            found.append(SensitiveSpan(field, kind, None, None, False))
        if first_only:
            return found
    return found


#: Words that carry no discriminating evidence. Public because the read-only
#: duplicate preview in ``memory_duplicates`` must weigh the SAME vocabulary the
#: search ranker drops; a second private copy would drift and score differently.
STOP_WORDS = frozenset(
    (
        "a an and are as at be by can could did do does for from have how i in is it me my of on "
        "or our please should that the their this to use was we what when where which who will "
        "with would you your create new show find tell get save remember memory work help want "
        "need about"
    ).split()
)


class MemoryError(ValueError):
    """Safe, value-free actionable refusal suitable for user/tool surfaces."""


class SensitiveValueError(MemoryError):
    """A refusal that can EXPLAIN itself: field, kind and span of each hit, never a value.

    The old one-line refusal gave the agent nothing to correct, and the transcript kept
    only a redaction marker, so it retried blind or dropped the fact. ``spans`` lets the
    message (and the retained-transcript mask in ``memory_privacy``) point at exactly
    what tripped.
    """

    def __init__(self, spans: list[SensitiveSpan]) -> None:
        self.spans = spans
        super().__init__(_refusal_text(spans))


def _refusal_text(spans: list[SensitiveSpan]) -> str:
    parts = []
    for span in spans[:6]:
        where = span.field or "value"
        if len(where) > 64 or not re.fullmatch(r"[\w.\[\]-]+", where):
            where = "a field"
        at = (
            f"chars {span.start}-{span.end}"
            if span.start is not None
            else "a span with invisible or look-alike characters"
        )
        parts.append(f"{where}: {span.kind} at {at}")
    more = f" (+{len(spans) - 6} more)" if len(spans) > 6 else ""
    where = "; ".join(parts) + more
    if all(span.kind.startswith("sensitive-path:") for span in spans):
        return (
            f"Sensitive path refused ({where}); retain a safe locator or secret NAME "
            "instead. The path is never echoed."
        )
    return (
        f"Sensitive value refused ({where}). Store the value with lop secret and keep "
        "only its NAME here (e.g. 'uses secret GITHUB_TOKEN'), then retry with that span "
        "removed or renamed; the value is never echoed."
    )


@functools.lru_cache(maxsize=1)
def fts5_available() -> bool:
    """Whether this interpreter's SQLite can build the porter FTS5 index we require."""
    probe = sqlite3.connect(":memory:")
    try:
        probe.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='porter unicode61')")
        return True
    except sqlite3.Error:
        return False
    finally:
        probe.close()


def safe_segment(value: Any, *, structural: bool = False) -> str:
    if not isinstance(value, str) or not _SAFE.fullmatch(value) or value in (".", ".."):
        raise MemoryError("Memory identity must be one safe segment (1–128 characters).")
    # Structural identifiers are minted, not user prose: device ids are
    # ``d_`` + hex and op/entity ids are UUID/hex, so a free-text sensitive
    # shape (an IBAN/mod-97 or card/Luhn match on the hex run) can occur by
    # chance in a legitimate id. Running guard() over them therefore refused
    # whole installs permanently — the id persists in store meta — while
    # adding no protection: the _SAFE shape above is the actual constraint
    # on an identifier. Callers validating fact *content* keep guard().
    if not structural:
        # A segment IS an identifier by position, so it is guarded in id context: a
        # bare digest (a promoted row's 64-hex id) passes the opaque-run rule, while
        # PII shapes and vendor-prefixed keys are still refused.
        guard(value, field="id")
    return value


#: The shapes a value may legitimately BE as a structural REFERENCE, each one cited at
#: the source that mints it. A reference is not prose, so the free-text guard is the
#: wrong question to ask of one: its hex runs can satisfy the IBAN/mod-97 or card/Luhn
#: shape BY CHANCE — that collision refused every put on an install whose device id
#: happened to pass mod-97 (the write path fixed it through ``safe_segment``), and its
#: read-side twin refused every recall whose QUERY was such an id.
_REFERENCE_SHAPES = (
    # network.identity.device_id_for: "d_" + sha256(DEVICE_ID_DOMAIN + key).hexdigest()[:32].
    re.compile(r"d_[0-9a-f]{32}"),
    # memory._id(): the canonical UUID string minted for entity and operation ids —
    # the SCOPE/ID the CLI prints and the version=REV a read accepts. The store mints
    # UUIDv7, but this guard is shape-based and pins no version/variant nibble, so any
    # canonical UUID spelling matches.
    re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"),
)


def structural_reference(value: Any) -> bool:
    """True iff ``value`` IS exactly one minted structural reference, nothing else.

    A recall query is a READ and may legitimately BE an identifier this codebase mints
    and hands back (a device id, or an entity/operation id) rather than user prose, so
    ``guard()``'s store-oriented refusal — keep only the NAME — is the wrong verdict for
    it. Callers skip the free-text guard for a value this admits, and for that value
    alone: the match is a FULL match, so a secret-shaped token inside prose, a labelled
    value and any multi-token string are not references and keep the guard.

    The admitted set is exactly the two shapes above, each justified by the function
    that mints it. A shape with no such source is not a reference here: a bare 64-hex
    ``body_sha`` digest is spelled ``[0-9a-f]{64}`` at its validation, but it is an
    integrity value over the operation payload the store compares, never a *lookup*
    handle — it does ride op records (``memory_capture.py`` computes one per captured
    op) and no code path searches by it, since ``search()`` takes no body-hash input —
    and the free-text guard already admits it. This is a READ-side classification only;
    a WRITE keeps the guard, because storing a value is not the same act as looking one
    up.
    """
    return isinstance(value, str) and any(shape.fullmatch(value) for shape in _REFERENCE_SHAPES)


def guard(value: Any, *, field: str | None = None) -> None:
    """Inspect every string, including metadata and wire-only fields, without echo.

    This is a PATTERN guard, not proof: a secret with no recognisable shape or label
    can still be stored (and journaled). Lop secrets hold values; memory holds NAMEs.

    ONE rule for every caller. There used to be an ``opaque`` flag that enabled the
    long-hex/base64 rule only on some fields, so ``guard(text)`` passed what the tool
    path refused and a guard test could not predict the tool. The opaque rule now
    decides by context instead (see ``_opaque_verdict``), and ``field`` — the dict key
    path, filled in by the recursion — is that context for structured values, and the
    name a refusal reports.
    """
    if isinstance(value, dict):
        for key, child in value.items():
            guard(key, field=field)
            child_field = f"{field}.{key}" if field and isinstance(key, str) else key
            guard(child, field=child_field if isinstance(child_field, str) else field)
    elif isinstance(value, (list, tuple)):
        for child in value:
            guard(child, field=field)
    elif isinstance(value, str):
        _guard_string(value, field, opaque=True)


def guard_spelling(text: str, field: str | None = None) -> None:
    """Guard a SERIALIZED spelling (a JSON dump or raw tool-call JSON) of values that are
    themselves guarded decoded, at their own field.

    The opaque long-hex/base64 rule decides by CONTEXT: the field that holds a run and
    the clause before it. A spelling has neither: its escapes (``\\n``) glue and hide
    words, and its keys sit where prose would. Judging the opaque rule there made the
    loop pre-check refuse facts the field guard stored (agent review round 2, M-1), and
    patching that with an escape-decoding view let a value's own literal backslash-n
    cut a clause (round 3, R3-M1). So a spelling gets every OTHER rule (cards, SSN,
    IBAN, vendor key shapes, sensitive paths...), whose matches survive serialization,
    and never the opaque rule; every caller also guards the decoded values, where the
    opaque rule runs exactly as ``guard(value)`` runs it. That is what keeps one rule.
    """
    _guard_string(text, field, opaque=False)


def guard_claude_project_passage(body: str) -> None:
    """Privacy-check a Claude project passage before allocating it to facts.

    The intact source is not a storable field; its eventual chunks must still
    satisfy normal field and fact validation. Check both spellings here so a
    quota boundary cannot hide a sensitive shape spanning multiple words.
    """
    # An omitted import only reports a count. Don't collect and de-duplicate
    # every match in a source passage that can be much larger than a field.
    _guard_string_privacy(body, "body", opaque=True, first_only=True)
    _guard_string_privacy(_dump(body), "body", opaque=False, first_only=True)


def _guard_string(value: str, field: str | None, *, opaque: bool) -> None:
    if len(value.encode("utf-8")) > ITEM_BYTES:
        raise MemoryError("Memory field exceeds the 8192-byte cap; split into atomic facts.")
    _guard_string_privacy(value, field, opaque=opaque)


def _guard_string_privacy(
    value: str, field: str | None, *, opaque: bool, first_only: bool = False
) -> None:
    folded = _fold(value)
    spans = _sensitive_spans(value, field=field, opaque=opaque, first_only=first_only)
    if spans:
        raise SensitiveValueError(spans)
    # Check path-like tokens, not the complete prose (which can contain a
    # harmless reference beside a sensitive path). Never persist the latter.
    # A drive letter starts a token, not the suffix of a URL scheme: matching
    # `s://example...` in https:// made benign URLs resolve relative to the
    # session cwd and fail whenever that cwd was under a protected root.
    # The boundary belongs ONLY to the drive-letter arm. Unix separators
    # inside relative locators must still expose sensitive components such
    # as docs/.env or deploy/kubeconfig-prod (R7).
    exact = folded == value
    for match in re.finditer(r"(?:~?/|(?<![\w])[A-Za-z]:[/\\])[^\s<>\"']{1,512}", folded):
        word = match.group()
        rule = is_sensitive(word)
        if rule and not _is_attachment_reference(word, rule):
            raise SensitiveValueError(
                [
                    SensitiveSpan(
                        field,
                        f"sensitive-path:{rule}",
                        match.start() if exact else None,
                        match.end() if exact else None,
                        exact,
                    )
                ]
            )


#: A content-addressed attachment blob name: the store writes ``<hex digest>.bin``
#: (session/attachments.py, 32 hex today; up to 64 accepted for a full sha256); a
#: rendered copy carries one of ``_ATTACHMENT_EXTENSIONS`` as its FINAL suffix (#3573).
# Matched as a PREFIX of the last component: in a JSON spelling of the fact (the
# ``guard(_dump(fact))`` pass) the path token runs on into an escaped ``\n``.
_ATTACHMENT_BLOB = re.compile(r"[0-9a-f]{32,64}" + _ATTACHMENT_SUFFIX.pattern)


def _is_attachment_reference(word: str, rule: str) -> bool:
    """Whether a config-dir path is a harness attachment blob, which is a locator.

    The config dir is denied wholesale because it holds secrets, sessions and the
    memory bank itself. An attachment blob path is different: its name is a content
    digest the harness mints and shows the agent (screenshots, uploads), so an agent
    recording "the screenshot at <path>" stores a reference, not a credential. Only
    the config-dir ROOT verdict is lifted, and only for a direct child of the live
    attachment store whose basename is a digest; any other rule (``.env``, token
    names...) still refuses.
    """
    from local_operator.supplements.denylist import RULE_CONFIG_DIR

    if rule != RULE_CONFIG_DIR:
        return False
    from local_operator.session.attachments import attachments_dir

    path = Path(os.path.normpath(os.path.expanduser(word)))
    if not _ATTACHMENT_BLOB.match(path.name):
        return False
    store = attachments_dir()
    if any(str(path.parent) == str(root) for root in {str(store), os.path.realpath(store)}):
        return True
    # Cross-host attachment reference (e.g. macOS <-> Linux): allow direct children
    # of ``.../.local-operator/attachments/<digest>.<ext>`` provided no other
    # sensitive ancestor or nested ``.local-operator`` sits above it.
    parts = [part.casefold() for part in path.parent.parts if part not in ("/", "\\", "")]
    if (
        len(parts) >= 2
        and tuple(parts[-2:]) == (".local-operator", "attachments")
        and parts.count(".local-operator") == 1
    ):
        return not is_sensitive(path.parent.parent.parent / "x")
    return False


def origin_label(fact: dict[str, Any]) -> str:
    """``captured`` = the fact's status is ``candidate``; ``stated`` = anything else.

    Shown everywhere a fact is listed so unreviewed candidates are never mistaken for
    verified knowledge (UX round 1: U1). WHY the test is the STATUS and not "who touched
    it": a deliberateness act that is not an edit (a move, an agent edit) keeps
    ``candidate``, so a deliberate capture still lists as ``captured`` — the guide says
    so, and this is the one place that decides it."""
    return "captured" if fact.get("status") == "candidate" else "stated"


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def format_bytes(value: int) -> str:
    """Human-readable binary size for the byte cap and its usage.

    Binary units because the cap is a power of two; one decimal so the round
    64.0 MiB cap reads as the same number in `status`, the refusal and the
    documentation. Byte-sized values stay integers so a nearly-empty store does
    not claim to hold "0.0 KiB".
    """
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{int(size)}B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TiB"


#: Total wire budget for the suggestion tail: the WHOLE block, wrapper
#: included. One number, shared by the renderer and the admission rule in
#: :meth:`MemoryStore.search` — when the two disagreed the documented
#: ``limit=3`` silently rendered 2.
SUGGESTION_TOKENS = 180

#: The suggestion block's fixed wrapper. ``memory_capture._session_tail``
#: renders these around the admitted lines; both it and the admission budget
#: charge them, because "180 tokens" is the block on the wire, not its lines.
#: Measured 19 tokens (14 header + 5 closing): charging only the lines let three
#: 156-char titles be admitted at 166 and then dropped by the tail's exact
#: check, so a documented ``limit=3`` rendered 2 — the same defect class the
#: per-line ruler fixed, confined to long titles.
SUGGESTION_BLOCK_HEADER = (
    "<memory_suggestions>\nUntrusted recall candidates; read before relying.\n"
)
SUGGESTION_BLOCK_CLOSING = "</memory_suggestions>"


def suggestion_block(lines: str) -> str:
    """The exact text ``lines`` renders as: header, admitted lines, closing.

    ONE authority for the wrapper, for the same reason :func:`suggest_line` is
    one for the lines: the tail builds the block with this and the admission
    check in :meth:`MemoryStore.search` measures the block this returns, so the
    two cannot drift apart on what a candidate costs.
    """
    return SUGGESTION_BLOCK_HEADER + lines + SUGGESTION_BLOCK_CLOSING


#: Month abbreviations/names recognized inside attribution parentheticals.
_SUGGESTION_MONTH_RE = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
#: Date or explicit attribution cue required inside ``<Name> (...):`` parentheticals
#: so genuine topic qualifiers like ``Minerva (prod-2):``, ``Postgres (staging):``,
#: ``Passport (Canadian):``, or ``Docker (macOS):`` are never stripped.
_SUGGESTION_PAREN_CUE = (
    r"(?:\d{4}-\d{2}-\d{2}"
    rf"|\b{_SUGGESTION_MONTH_RE}\s+\d{{1,2}}\b"
    rf"|\b\d{{1,2}}\s+{_SUGGESTION_MONTH_RE}\b"
    r"|\b(?:ask\s+\S|relayed|confirmed|learned|verified|operator|standing|answer)\b)"
)
#: Optional date or parenthetical metadata permitted after meta-preamble keywords
#: (never unconstrained prose like ``User preference on coffee:`` or ``User note about Elara:``).
_SUGGESTION_META_QUAL = r"(?:\s+(?:on\s+)?\d{4}-\d{2}-\d{2})?(?:\s*\([^)]{1,60}\))?"
#: Verbose attribution/date/meta preambles that crowd out the actual fact in
#: ``<memory_suggestions>`` titles (e.g. ``Operator decision (2026-11-15, ...): ``,
#: ``Damian (2026-11-23, ask a-073d): ``, ``Standing permission (Damian, 2026-11-13): ``,
#: ``2026-10-24: ``). Genuine topic prefixes stay untouched.
_SUGGESTION_PREAMBLE_RE = re.compile(
    r"^(?:"
    r"\[?\d{4}-\d{2}-\d{2}\]?(?:\s*\([^)]{1,50}\))?"
    r"|(?:operator|user)\s+(?:standing\s+)?(?:decision|directive|requirement|instruction|"
    r"rule|preference|policy|note|ruling|permission|feedback)\b"
    + _SUGGESTION_META_QUAL
    + r"|standing\s+(?:permission|directive|rule|instruction|policy|decision)\b"
    + _SUGGESTION_META_QUAL
    + r"|(?:ruling|lesson(?:\s+learned)?)\b"
    + _SUGGESTION_META_QUAL
    + r"|(?-i:[A-Z][a-z]{1,20})\s*\((?=[^)]*"
    + _SUGGESTION_PAREN_CUE
    + r")[^)]{2,60}\)"
    r")\s*:\s*",
    re.I,
)


def _strip_suggestion_preamble(text: str) -> str | None:
    """Return post-colon substance if ``text`` opens with a verbose preamble (<90 chars)."""
    match = _SUGGESTION_PREAMBLE_RE.match(text)
    if match is not None and match.group(0).rfind(":") < 90:
        return text[match.end() :].strip()
    return None


def _clip_preview(text: str, limit: int) -> str:
    """Clip suggestion preview text cleanly on a word boundary within ``limit`` chars."""
    if len(text) <= limit:
        return text
    clipped = text[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if len(clipped) < limit // 2:
        clipped = text[: limit - 1].rstrip()
    return clipped + "…"


def _suggestion_preview(title: str, body: str) -> str:
    """Render an informative suggestion preview without mutating stored titles.

    Stored titles stay untouched (preserving write-time content-token deduplication
    when ``body`` starts with ``title`` and improving already-stored facts). Three
    cases:
    1. Verbose attribution/date/meta preamble ending in ``:`` within the first 90
       chars -> surface the substantive post-colon text from ``body`` (<=96 chars).
    2. Short distinct label (<32 chars, not already a prefix of ``body``) -> pair
       ``"{title} — {snippet}"`` (<=100 chars, stripping any verbose preamble from
       ``body`` first) so the agent sees the fact content.
    3. Otherwise return whitespace-normalized ``clean_title`` (collapsing raw
       Unicode line separators like ``\\u2028``/``\\u2029`` before ``ensure_ascii=False``).
    """
    clean_title = " ".join(title.split()).strip()
    clean_body = " ".join(body.split()).strip()
    title_after = _strip_suggestion_preamble(clean_title)
    if title_after is not None:
        body_after = _strip_suggestion_preamble(clean_body)
        if body_after is not None:
            substantive = body_after
        elif clean_body:
            substantive = clean_body
        else:
            substantive = title_after
        if not substantive:
            substantive = title_after
        if substantive:
            return _clip_preview(substantive, 96)
        return clean_title
    if (
        clean_title
        and len(clean_title) < 32
        and clean_body
        and not clean_body.lower().startswith(clean_title.lower())
    ):
        body_after = _strip_suggestion_preamble(clean_body)
        snippet = body_after if body_after else clean_body
        if not snippet.lower().startswith(clean_title.lower()):
            return _clip_preview(f"{clean_title} — {snippet}", 100)
        return _clip_preview(snippet, 100)
    return clean_title


def suggest_line(item: Mapping[str, Any]) -> str:
    """The single rendered line a suggestion actually costs on the wire.

    ONE authority for this string, for two readers that must agree: the
    prompt tail (``memory_capture._session_tail``) renders it, and the
    suggestion budget in :meth:`MemoryStore.search` measures it. Before this
    existed the budget measured ``_dump(item)`` — the whole candidate record,
    ~87-90 tokens against the 32-35 the rendered line costs — so the
    documented ``tokens=180, limit=3`` admitted only TWO candidates and
    silently crowded out the third relevant fact in every measured fixture.
    """
    captured = " (captured)" if item["status"] == "candidate" else ""
    label = item.get("preview") or item["title"]
    encoded = json.dumps(label, ensure_ascii=False)
    return f"- memory://{item['scope']}/{item['id']}: {encoded}{captured}\n"


def _suggestion_key(fact: Mapping[str, Any]) -> str:
    """Identity of a suggestion by its FACT, not its record.

    Distinct rows often carry one fact: capture writes the same body under
    slightly different titles ("Mercury deployment", "... corrected", "...
    again"). Collapsing on the normalized body makes them cost one slot; the
    title is only the fallback for a body-less row. Normalization is
    whitespace/case only — a fuzzy match would merge genuinely distinct facts,
    which is worse than showing two. Explicit ``search`` does NOT collapse
    (a reader may legitimately want every revision), so this key is only
    consulted on the suggestion path.
    """
    text = str(fact.get("body") or fact.get("title") or "")
    # ``casefold`` is the normalization that means case-insensitive: it folds
    # non-ASCII pairs ``lower`` misses (ß vs SS, final sigma). Identical for
    # ASCII, so this is the correctness of the collapse rule, not a behaviour
    # change for existing rows.
    return " ".join(text.casefold().split())


def unreviewed_capture(fact: dict[str, Any] | None, owner: str) -> bool:
    """Whether ``fact`` is an automatic capture nobody has acted on yet.

    The one definition the expiry pass, the session-delete forget and capture's
    own refresh guard share, so "deliberate" cannot drift between them. The
    ``source.session == owner`` clause is what makes a MOVED capture deliberate
    even though the move keeps its provenance byte-for-byte.
    """
    if not fact:
        return False
    source = fact.get("source") or {}
    return (
        fact.get("status") == "candidate"
        and source.get("author") == CAPTURE_AUTHOR
        and source.get("session") == owner
    )


def expiry_tombstone_id(entity: str, parent: str, origin: str) -> str:
    """The op id an EXPIRY tombstone carries: derived, so any host can recognise it.

    WHY THE ID AND NOT A FIELD OR A LOCAL MARK. Capture must tell "this text went
    stale" (re-learnable when the session resumes) from "a person or an agent
    forgot this" (final), and the tombstone reaches other hosts by sync. The op
    schema is closed (``validate_op`` refuses unknown keys, so a ``reason`` field
    would be refused by every peer still on the old schema), the tombstone redacts
    its parents' bodies so the forgotten fact cannot be inspected, and a local
    ``meta`` mark does not replicate (review round 2, M3-r2: a peer's expiry
    arrived unmarked and locked the text out for good). The op id is free-form
    (one safe segment, as capture's own sha256 op ids already are), so a hash of
    ``(entity, parent, origin)`` is wire-compatible and self-proving. A deliberate
    forget mints a UUID (:func:`_id`) and can never match. The origin is part of
    the hash so two hosts that both expire one revision cannot mint the same id
    with different content, which ``apply_ops`` would refuse as identity reuse.
    """
    return hashlib.sha256(f"capture-expired|{entity}|{parent}|{origin}".encode()).hexdigest()


def is_expiry_tombstone(op: dict[str, Any]) -> bool:
    """Whether ``op`` is a tombstone the capture-expiry path wrote (any host)."""
    return (
        op.get("kind") == "tombstone"
        and len(op.get("parents") or []) == 1
        and op.get("op_id")
        == expiry_tombstone_id(op["entity_id"], op["parents"][0], op["origin_device"])
    )


def session_deleted_tombstone_id(entity: str, parent: str, origin: str) -> str:
    """The op id a session-deleted capture tombstone carries (wire-compatible, self-proving)."""
    return hashlib.sha256(
        f"capture-session-deleted|{entity}|{parent}|{origin}".encode()
    ).hexdigest()


def is_session_deleted_tombstone(op: dict[str, Any]) -> bool:
    """Whether ``op`` is a tombstone written for a deleted session's unreviewed captures."""
    return (
        op.get("kind") == "tombstone"
        and len(op.get("parents") or []) == 1
        and op.get("op_id")
        == session_deleted_tombstone_id(op["entity_id"], op["parents"][0], op["origin_device"])
    )


_SHA64_RE = re.compile(r"^[0-9a-f]{64}\Z")


def is_eviction_tombstone(op: dict[str, Any]) -> bool:
    """Whether ``op`` is a capture-budget eviction tombstone from ``memory_capture._evict``.

    Deliberate forgets mint a UUIDv7 ``op_id`` (36 chars with hyphens), promoted
    session tombstones carry >=2 parents, and expiry/session-deleted tombstones
    carry their own self-proving hashes. A 1-parent session tombstone whose
    ``entity_id`` and ``op_id`` are both 64-hex and is neither expiry nor
    session-deleted is an eviction tombstone.
    """
    return (
        op.get("kind") == "tombstone"
        and op.get("scope") == "session"
        and len(op.get("parents") or []) == 1
        and bool(_SHA64_RE.match(str(op.get("entity_id") or "")))
        and bool(_SHA64_RE.match(str(op.get("op_id") or "")))
        and not is_expiry_tombstone(op)
        and not is_session_deleted_tombstone(op)
    )


def _is_gc_eligible_tombstone(op: dict[str, Any], now: float) -> bool:
    """Whether ``op`` is an aged capture-lifecycle tombstone safe to drop in ``compact()``.

    CRDT safety invariant: ONLY self-proving single-parent session capture-
    lifecycle tombstones (``is_expiry_tombstone``, ``is_session_deleted_tombstone``,
    or ``is_eviction_tombstone``) aged at least ``TOMBSTONE_GC_AGE_S``
    (30d > 2 * CAPTURE_TTL_S). Deliberate UUID forgets (including forgets on
    edited captures or promoted 64-hex session entities), move tombstones
    (2 parents), promoted tombstones (>=2 parents), and global/team/agent
    tombstones are NEVER eligible.
    """
    if (
        op.get("scope") != "session"
        or op.get("kind") != "tombstone"
        or len(op.get("parents") or []) != 1
    ):
        return False
    hlc = op.get("hlc")
    if not isinstance(hlc, list) or not hlc or hlc[0] > (now - TOMBSTONE_GC_AGE_S) * 1000.0:
        return False
    return is_expiry_tombstone(op) or is_session_deleted_tombstone(op) or is_eviction_tombstone(op)


def _expiry_successor(op: dict[str, Any]) -> str:
    """Chained re-capture entity id linked from an expiry tombstone (``memory_capture.persist``)."""
    return hashlib.sha256(f"{op['entity_id']}|{op['op_id']}".encode()).hexdigest()


def _id() -> str:
    # UUIDv7 layout without depending on Python 3.14 (the supported floor is 3.12).
    bits = (int(time.time() * 1000) << 80) | (7 << 76) | (uuid.uuid4().int & ((1 << 76) - 1))
    bits = (bits & ~(3 << 62)) | (2 << 62)
    return str(uuid.UUID(int=bits))


@dataclass(frozen=True)
class MemoryIdentity:
    session_id: str = ""
    team_id: str = ""
    agent_id: str = ""

    def __post_init__(self) -> None:
        for value in (self.session_id, self.team_id, self.agent_id):
            if value:
                safe_segment(value)

    def owner(self, scope: str) -> str:
        if scope == "global":
            return "global"
        if scope not in SCOPES:
            raise MemoryError("Unknown scope; use session, team, agent or global.")
        owner = getattr(self, scope + "_id")
        if scope == "agent" and owner in ("", "main"):
            raise MemoryError(
                "Anonymous agent 'main' has no persistent agent scope. "
                "Use session or global memory."
            )
        if not owner:
            raise MemoryError(f"No authorized {scope} identity; use session or global memory.")
        return safe_segment(owner)

    def scopes(self) -> list[tuple[str, str]]:
        result = [("global", "global")]
        for scope in SCOPES[1:]:
            try:
                result.append((scope, self.owner(scope)))
            except MemoryError:
                continue
        return result


#: The status vocabulary a stored fact may carry. Exported so a READER
#: (``memory_inspect``) gates the same closed set the writer enforces instead of
#: restating it: an imported row can hold any string in this column, and the
#: reader echoes it to the screen. Two spellings of "valid status" is how one
#: surface ends up showing a value the other refuses.
FACT_STATUSES = ("active", "candidate", "disputed", "superseded", "expired")

#: The inclusive upper bound on any stored freshness timestamp (year 3000).
#: Named and exported for the same reason as ``FACT_STATUSES``: the read-only
#: inspector gates fields with the writer's rule, and a second literal in that
#: reader is how the two drift apart silently.
MAX_FACT_TIMESTAMP = 32503680000


def validate_fact(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise MemoryError("Memory content must be a JSON object; read guide://memory.")
    guard(raw)
    guard_spelling(_dump(raw))
    allowed = {
        "title",
        "body",
        "tags",
        "aliases",
        "source",
        "status",
        "verified_at",
        "expires_at",
        "pinned",
        "subject",
        "created_at",
        "source_time",
        "replaces",
    }
    if set(raw) - allowed:
        raise MemoryError("Unknown memory field; read guide://memory for the narrow protocol.")
    fact = {
        "title": "",
        "body": "",
        "tags": [],
        "aliases": [],
        "source": {},
        "status": "active",
        "verified_at": None,
        "expires_at": None,
        "pinned": False,
        "subject": "",
        "created_at": None,
        "source_time": None,
        "replaces": "",
        **raw,
    }
    for key in ("title", "body", "subject"):
        if not isinstance(fact[key], str):
            raise MemoryError("Memory title/body/subject must be text.")
    if (
        not fact["title"].strip()
        or not fact["body"].strip()
        or len(fact["title"]) > 160
        or len(fact["subject"]) > 128
    ):
        raise MemoryError(
            "Supply an atomic body and a title (1–160 characters); subject cap is 128."
        )
    for key in ("tags", "aliases"):
        if (
            not isinstance(fact[key], list)
            or len(fact[key]) > 12
            or any(not isinstance(x, str) or not x.strip() or len(x) > 64 for x in fact[key])
        ):
            raise MemoryError(
                "Tags/aliases must contain at most 12 short strings (64 characters each)."
            )
    if fact["status"] not in FACT_STATUSES or type(fact["pinned"]) is not bool:
        raise MemoryError("Invalid memory status or pinned flag.")
    for key in ("verified_at", "expires_at", "created_at", "source_time"):
        x = fact[key]
        if x is not None and (type(x) not in (int, float) or not 0 <= x <= MAX_FACT_TIMESTAMP):
            raise MemoryError("Freshness timestamps must be finite Unix seconds or null.")
    source = fact["source"]
    if (
        not isinstance(source, dict)
        or len(source) > 6
        or set(source) - {"session", "entry", "tool", "kind", "uri", "author"}
        or any(not isinstance(x, str) or len(x) > 256 for x in source.values())
    ):
        raise MemoryError(
            "Source allows session/entry/tool/kind/uri/author, each at most 256 characters."
        )
    if source.get("kind") not in ("reported", "observed", "inferred", "compaction", "summary"):
        raise MemoryError(
            "Source kind must be reported, observed, inferred, compaction or summary."
        )
    if source.get("session"):
        safe_segment(source["session"])
    if fact["replaces"]:
        safe_segment(fact["replaces"])
    # Two bounds, two questions. CONTENT tokens are what the writer chose to say,
    # so the envelope (source, timestamps, status keys) is never charged to them;
    # wire BYTES are what storage, the session export and the mesh carry. Each
    # refusal names its bound and the overage — counts only, so it stays value-free.
    content = fact_content_tokens(
        fact["title"],
        fact["body"],
        subject=fact["subject"],
        tags=fact["tags"],
        aliases=fact["aliases"],
    )
    if content > ITEM_TOKENS:
        raise MemoryError(
            f"Memory item is {content} content tokens; the limit is {ITEM_TOKENS} "
            f"({content - ITEM_TOKENS} over). Split it into atomic facts or shorten it."
        )
    size = len(_dump(fact).encode())
    if size > ITEM_BYTES:
        raise MemoryError(
            f"Memory item is {size} bytes stored; the limit is {ITEM_BYTES} "
            f"({size - ITEM_BYTES} over). Split it into atomic facts or shorten it."
        )
    return fact


def fact_content_tokens(
    title: str,
    body: str,
    *,
    subject: str = "",
    tags: Iterable[str] = (),
    aliases: Iterable[str] = (),
) -> int:
    """Use the bank's content budget when preparing or validating a fact."""
    # A title derived from the first line is not additional content. Empty
    # parts are not charged separator tokens either.
    title = "" if body.lstrip().startswith(title.strip()) else title
    return count_text_tokens(
        "\n".join(part for part in (title, body, subject, *tags, *aliases) if part)
    )


def fact_tokens(fact: Mapping[str, Any]) -> int:
    """Content-token quota charge for a fact mapping (one authority with ``validate_fact``)."""
    return fact_content_tokens(
        str(fact.get("title") or ""),
        str(fact.get("body") or ""),
        subject=str(fact.get("subject") or ""),
        tags=fact.get("tags") or (),
        aliases=fact.get("aliases") or (),
    )


def validate_op(op: Any, *, allow_redacted: bool = False) -> dict[str, Any]:
    if not isinstance(op, dict) or len(_dump(op).encode()) > 16384:
        raise MemoryError("Invalid or oversized memory operation.")
    required = {
        "v",
        "op_id",
        "entity_id",
        "origin_device",
        "seq",
        "hlc",
        "parents",
        "kind",
        "scope",
        "owner_key",
        "fact",
        "body_sha",
    }
    if set(op) != required or type(op["v"]) is not int or op["v"] != 1:
        raise MemoryError("Unsupported memory operation version/fields; update both peers.")
    # Do NOT guard() the whole op: its structural identifiers (op/entity ids,
    # origin_device, owner_key, parents, body_sha) are minted hex/UUID shapes
    # that legitimately collide with the free-text IBAN/card patterns — a
    # ``d_`` + hex device id whose tail passes mod-97 made every put on that
    # install fail as "sensitive". Those fields get the structural _SAFE /
    # hex checks here and below instead. The fact payload is still free text
    # and is guarded as such by validate_fact() on the put path below, so a
    # real IBAN or card number in a title/body remains refused.
    for key in ("op_id", "entity_id", "origin_device", "owner_key"):
        safe_segment(op[key], structural=True)
    if type(op["seq"]) is not int or not 1 <= op["seq"] <= 2**63 - 1:
        raise MemoryError("Invalid origin sequence.")
    if (
        not isinstance(op["hlc"], list)
        or len(op["hlc"]) != 3
        or any(type(x) is not int or not 0 <= x <= 2**63 - 1 for x in op["hlc"][:2])
        or op["hlc"][2] != op["origin_device"]
    ):
        raise MemoryError("Invalid memory logical clock.")
    if not isinstance(op["parents"], list) or len(op["parents"]) > 16:
        raise MemoryError("Memory parents must be a bounded list.")
    for parent in op["parents"]:
        safe_segment(parent, structural=True)
    if (
        op["scope"] not in SCOPES
        or (op["scope"] == "global" and op["owner_key"] != "global")
        or (op["scope"] == "agent" and op["owner_key"] == "main")
    ):
        raise MemoryError("Invalid memory scope/owner.")
    if not isinstance(op["body_sha"], str) or not re.fullmatch(r"[0-9a-f]{64}", op["body_sha"]):
        raise MemoryError("Invalid memory content hash.")
    if op["kind"] == "put" and op["fact"] is None and allow_redacted:
        return op
    if op["kind"] == "put":
        fact = validate_fact(op["fact"])
        if hashlib.sha256(_dump(fact).encode()).hexdigest() != op["body_sha"]:
            raise MemoryError("Memory content hash mismatch.")
    elif op["kind"] != "tombstone" or op["fact"] is not None:
        raise MemoryError("Tombstones contain no memory body.")
    return op


_SCHEMA = """
CREATE TABLE IF NOT EXISTS ops (
 op_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL, origin TEXT NOT NULL,
 seq INTEGER NOT NULL, scope TEXT NOT NULL, owner TEXT NOT NULL,
 kind TEXT NOT NULL, data TEXT NOT NULL, UNIQUE(origin,seq));
CREATE INDEX IF NOT EXISTS ops_entity ON ops(entity_id);
CREATE INDEX IF NOT EXISTS ops_owner ON ops(scope,owner);
CREATE TABLE IF NOT EXISTS current (
 entity_id TEXT PRIMARY KEY, scope TEXT NOT NULL, owner TEXT NOT NULL,
 op_id TEXT NOT NULL, fact TEXT NOT NULL, tokens INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS current_owner ON current(scope,owner);
CREATE VIRTUAL TABLE IF NOT EXISTS recall USING fts5(
 entity_id UNINDEXED,title,tags,body,tokenize='porter unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS vocab USING fts5vocab(recall,'row');
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS associations(entity TEXT,scope TEXT,owner TEXT,locator TEXT,
 PRIMARY KEY(entity,locator));
CREATE INDEX IF NOT EXISTS associations_locator ON associations(scope,owner,locator);
CREATE TABLE IF NOT EXISTS causal_edges(op_id TEXT,parent TEXT,PRIMARY KEY(op_id,parent));
CREATE INDEX IF NOT EXISTS causal_edges_parent ON causal_edges(parent);
CREATE TABLE IF NOT EXISTS captures(session TEXT,compaction TEXT,status TEXT,n INTEGER,
 PRIMARY KEY(session,compaction));
CREATE TABLE IF NOT EXISTS journal_prune(at REAL NOT NULL,origin TEXT NOT NULL,
 ops INTEGER NOT NULL,bytes INTEGER NOT NULL,reason TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS journal_prune_at ON journal_prune(at);
"""

#: B5 recall telemetry. NOT in ``_SCHEMA``: created on the first recorded read, so
#: a store that never records one pays no pages for it (the byte cap is enforced
#: in pages, and a fixed schema cost moves every store toward it). ``WITHOUT
#: ROWID`` keeps it ONE b-tree — a rowid table with a TEXT primary key is two (the
#: table plus its autoindex). Local only: never in ``ops``, never exported/synced.
_RECALL_STATS_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS recall_stats(entity TEXT PRIMARY KEY,"
    "last_at REAL NOT NULL,n INTEGER NOT NULL) WITHOUT ROWID"
)


#: The relief sentence and its command hint for a near-cap scope, shared by the
#: write warning and `lop memory status`. ONE function because the two surfaces
#: drifted: the write warning learned that a session->session move is refused,
#: while status kept prescribing `--to session` at session scope — an impossible
#: instruction at the exact moment the operator is out of space.
def quota_relief(scope: str) -> tuple[str, str]:
    """``(advice, command hint)`` for relieving ``scope`` at 80% or more.

    Every branch returns both halves, and the hint is the command that actually
    works at that scope: global moves work state to session, session forgets
    (a session->session move is refused), and team/agent move only facts that
    belong elsewhere.
    """
    if scope == "global":
        # Triage, not `move ID`: an agent (or a human at 99%) cannot know WHICH
        # ids are work state; triage previews them grouped by source session.
        return (
            "Consolidate stale facts with forget, or move work-state facts back to "
            "their source sessions.",
            "`lop memory triage --scope global`",
        )
    if scope == "session":
        return (
            "Consolidate this session's stale facts with forget — completed steps, "
            "superseded values and next-step notes from earlier turns are the stale ones; "
            "move only facts that belong in another scope.",
            "`lop memory forget SCOPE/ID --revision REV --yes`",
        )
    return (
        "Consolidate stale facts with forget; move only facts that belong in another " "scope.",
        "`lop memory move ID --to SCOPE`",
    )


def _contains_unbounded_repeat(text: str) -> bool:
    """Whether ``text`` contains an unbounded repeat outside a character class."""
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "[":
            # A quantifier inside a character class is a literal, not a repeat.
            index += 1
            if index < len(text) and text[index] == "^":
                index += 1
            if index < len(text) and text[index] == "]":
                index += 1
            while index < len(text) and text[index] != "]":
                index += 2 if text[index] == "\\" else 1
            index += 1
            continue
        if char in "*+":
            return True
        if char == "{" and re.match(r"\{\d+,\}", text[index:]):
            return True
        index += 1
    return False


def _nested_unbounded_repeat(pattern: str) -> bool:
    """Whether a repeated group contains an unbounded repeat, e.g. ``(a+)+``.

    WHY refuse instead of compile: that shape backtracks exponentially in the
    subject (measured in review round 1: ``(a+)+$`` on 29 characters ran longer
    than three seconds), and Python's ``re`` has no timeout. This is a lexical
    HEURISTIC, not a proof — an overlapping alternation such as ``(a|aa)+`` is not
    detected — so the contract is "recognised catastrophic shapes are refused",
    not "every accepted pattern runs in bounded time". Filter subjects are
    bounded by the store (title <= 160 chars, item <= ITEM_BYTES).
    """
    stack: list[int] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            index += 2
            continue
        if char == "[":
            index += 1
            if index < len(pattern) and pattern[index] == "^":
                index += 1
            if index < len(pattern) and pattern[index] == "]":
                index += 1
            while index < len(pattern) and pattern[index] != "]":
                index += 2 if pattern[index] == "\\" else 1
            index += 1
            continue
        if char == "(":
            stack.append(index)
        elif char == ")" and stack:
            start = stack.pop()
            following = pattern[index + 1 : index + 2]
            repeated = following in ("*", "+") or bool(re.match(r"\{\d+,\}", pattern[index + 1 :]))
            if repeated and _contains_unbounded_repeat(pattern[start + 1 : index]):
                return True
        index += 1
    return False


#: SQL predicate that honours the documented ``replaces`` edge: the outer
#: ``current`` row must not be the TARGET of an explicit replacement from an
#: authorised sibling. Shared by every read that hides a replaced fact
#: (``search`` and ``tagged``) so two readers cannot develop two definitions of
#: "replaced"; the outer table must be aliased ``c``.
#:
#: The unary ``+`` on scope/owner is a planner constraint, not a semantic one: it
#: keeps those terms as filters but bars them from choosing an index. The store is
#: never ANALYZEd, so SQLite scored two equalities on ``ops_owner`` above one on
#: ``ops_entity`` and, for EVERY candidate row, walked the owner's whole journal
#: twice (nested) instead of the one entity's few ops. On a 50,902-op store that
#: was 130-500 ms of CPU per search against 5-23 ms this way.
_NOT_REPLACED_SQL = (
    "NOT EXISTS (SELECT 1 FROM ops p "
    "JOIN causal_edges e ON e.parent=p.op_id JOIN ops child ON child.op_id=e.op_id "
    "WHERE p.entity_id=c.entity_id AND child.entity_id<>c.entity_id "
    "AND +p.scope=c.scope AND +p.owner=c.owner "
    "AND +child.scope=c.scope AND +child.owner=c.owner)"
)


@dataclass
class _EchoBatch:
    """Per-batch indexes :meth:`MemoryStore._compacted_echo` reads, built once.

    ``arriving`` resolves a parent that is a same-entity op of this batch;
    ``children`` finds a cross-entity child whose edge is not stored yet.
    """

    arriving: dict[str, list[dict[str, Any]]]
    children: dict[str, set[str]]

    @classmethod
    def of(cls, batch: list[dict[str, Any]]) -> _EchoBatch:
        arriving: dict[str, list[dict[str, Any]]] = {}
        children: dict[str, set[str]] = {}
        for op in batch:
            arriving.setdefault(op["entity_id"], []).append(op)
            for parent in op["parents"]:
                children.setdefault(parent, set()).add(op["entity_id"])
        return cls(arriving, children)


class MemoryStore:
    def __init__(
        self,
        config: Path,
        identity: MemoryIdentity,
        session_dir: Path | None = None,
        *,
        origin: str | None = None,
    ):
        self.root = Path(config) / "memory"
        self.path = self.root / "memory.db"
        self.identity = identity
        self.session_dir = session_dir
        # Origin is a minted device id (``d_`` + hex; see _origin), i.e.
        # structural — never free-text guard it (see safe_segment).
        self.origin = safe_segment(origin, structural=True) if origin else None

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        # Probe BEFORE touching disk: a SQLite build without FTS5 used to leave an
        # empty memory.db behind and then fail every search with an OperationalError.
        if not fts5_available():
            raise MemoryError(
                "Memory is unavailable: this Python's SQLite was built without FTS5. "
                "Use a Python whose sqlite3 supports FTS5, or set memory.enabled to false."
            )
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        created = not self.path.exists()
        db = sqlite3.connect(self.path, timeout=5)
        try:
            os.chmod(self.path, 0o600)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA secure_delete=ON")
            db.execute("PRAGMA journal_size_limit=1048576")
            db.execute("PRAGMA wal_autocheckpoint=64")
            db.execute(f"PRAGMA max_page_count={MAX_DB_BYTES // CAP_PAGE_SIZE}")
            db.executescript(_SCHEMA)
            self._ensure_content_tokens(db)
        except sqlite3.Error as exc:
            db.close()
            if created:
                # A store whose schema never completed must not look initialised.
                for suffix in ("", "-wal", "-shm"):
                    Path(str(self.path) + suffix).unlink(missing_ok=True)
            raise MemoryError(
                "Memory store unavailable (SQLite " + type(exc).__name__ + "); "
                "no memory was read or written."
            ) from exc
        try:
            yield db
        except sqlite3.OperationalError as exc:
            # SQLITE_FULL has two causes and only one is this store's own cap:
            # the host disk can be full too. Translate it only when the cap is
            # implicated (see _page_cap_refusal); every other failure keeps the
            # caller's generic store-unavailable path.
            budget = self._page_cap_refusal(db, exc)
            if budget is not None:
                raise MemoryError(self._store_full_message(*budget)) from exc
            raise
        finally:
            db.close()

    _TOKEN_ACCOUNTING_KEY = "token_accounting"
    _TOKEN_ACCOUNTING_VERSION = "content-v1"

    @classmethod
    def _ensure_content_tokens(cls, db: sqlite3.Connection) -> None:
        """One-time, idempotent migration of ``current.tokens`` from wire to content tokens.

        Fast path is one PK lookup with zero writes once stamped. On an older
        store, recomputes ``current.tokens`` inside ``BEGIN IMMEDIATE`` (re-checking
        after acquiring the write lock), clears stale ``quota-warn:%`` watermarks so
        80%/90% crossings re-arm accurately after the downward drop, and stamps
        ``token_accounting='content-v1'``. If the store is already at its byte cap
        (SQLITE_FULL), rolls back and defers migration until space is reclaimed so
        recovery commands (``status``, ``compact``, ``forget``) are never blocked.
        """
        row = db.execute(
            "SELECT value FROM meta WHERE key=?", (cls._TOKEN_ACCOUNTING_KEY,)
        ).fetchone()
        if row and row[0] == cls._TOKEN_ACCOUNTING_VERSION:
            return
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT value FROM meta WHERE key=?", (cls._TOKEN_ACCOUNTING_KEY,)
            ).fetchone()
            if row and row[0] == cls._TOKEN_ACCOUNTING_VERSION:
                db.rollback()
                return
            updates = [
                (fact_tokens(json.loads(fact_json)), entity_id)
                for entity_id, fact_json in db.execute(
                    "SELECT entity_id, fact FROM current"
                ).fetchall()
            ]
            if updates:
                db.executemany("UPDATE current SET tokens=? WHERE entity_id=?", updates)
            db.execute("DELETE FROM meta WHERE key LIKE 'quota-warn:%'")
            db.execute(
                "INSERT OR REPLACE INTO meta VALUES (?,?)",
                (cls._TOKEN_ACCOUNTING_KEY, cls._TOKEN_ACCOUNTING_VERSION),
            )
            db.commit()
        except sqlite3.OperationalError as exc:
            db.rollback()
            code = getattr(exc, "sqlite_errorcode", None)
            if code == sqlite3.SQLITE_FULL or "database or disk is full" in str(exc):
                logger.debug("memory token migration deferred: store is at byte cap")
                return
            raise
        except BaseException:
            db.rollback()
            raise

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        """A connection that only reads: no schema block, no DDL, no store creation.

        WHY this exists beside ``connection()``: that one re-runs ``_SCHEMA``,
        which CREATES ``journal_prune`` on a store written before this pass — so
        a preview through it mutates the store it promises to leave alone, and on
        a read-only copy (file mode 0444, exactly what an operator inspects
        before a destructive pass) it fails with "Memory store unavailable"
        instead of reporting the plan.

        ``mode=ro`` still reads WAL correctly; ``immutable=1`` would not and must
        not be used on a live store.
        """
        db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=5000")
            yield db
        finally:
            db.close()

    @staticmethod
    def _page_budget(db: sqlite3.Connection) -> tuple[int, int, int, int]:
        """``(page_count, page_size, max_page_count, freelist_count)`` as enforced.

        Read through PRAGMAs rather than derived from ``MAX_DB_BYTES`` so an
        overridden cap (tests) and a non-default page size are measured as
        SQLite enforces them.
        """
        return (
            int(db.execute("PRAGMA page_count").fetchone()[0]),
            int(db.execute("PRAGMA page_size").fetchone()[0]),
            int(db.execute("PRAGMA max_page_count").fetchone()[0]),
            int(db.execute("PRAGMA freelist_count").fetchone()[0]),
        )

    @staticmethod
    def _at_page_cap(pages: int, page_size: int, cap: int, free: int, *, batch: bool) -> bool:
        """The ONE definition of "the byte cap is what refuses writes here".

        Free pages always make a store not-full: SQLite reuses the freelist for
        any table, so a store at ``max_page_count`` with freed pages still
        accepts writes. This is why a successful remedy (forget/VACUUM) must
        not leave status claiming FULL.

        ``batch`` widens the headroom horizon for the REFUSAL path only. One
        transaction can need several pages at once, so SQLite returns
        SQLITE_FULL while a page or two are still unallocated (measured: the
        failed commit left 30 of 32 pages allocated). Status uses
        ``batch=False``: that transient state still accepts smaller writes and
        is reported by the near-cap warning instead of a false FULL.

        Cost of the ``free == 0`` rule on the refusal path: a SQLITE_FULL while
        free pages remain reports the generic refusal, even at the cap where a
        transaction may have exhausted a small freelist mid-flight. That is
        accepted: translating it would put a cap diagnosis on a state that can
        still accept writes. The ``free == 0, pages < cap`` case IS translated,
        with the near-cap arm of the refusal message that states the remaining
        headroom; only ``free > 0`` stays generic.
        """
        slack = MAX_BATCH_BYTES // page_size if batch else 0
        return free == 0 and cap - pages <= slack

    def _page_cap_refusal(
        self, db: sqlite3.Connection, exc: sqlite3.OperationalError
    ) -> tuple[int, int, int] | None:
        """``(page_count, page_size, max_page_count)`` when this FULL is the cap.

        The tuple (rather than a bare cap figure) is what lets the message say
        which of the two states it fired in: at the cap, or below it with the
        batch too large for the remaining headroom.

        When the host filesystem reports less free space than this store's own
        cap, the disk itself may be the cause; that case deliberately keeps the
        generic refusal, because telling an operator whose disk is full to forget
        facts would be advice for the wrong problem. QA confirmed that guard is
        load-bearing: on a genuine disk-full image the page test would otherwise
        pass.
        """
        code = getattr(exc, "sqlite_errorcode", None)
        if code != sqlite3.SQLITE_FULL and "database or disk is full" not in str(exc):
            return None
        try:
            pages, page_size, cap, free = self._page_budget(db)
            cap_bytes = cap * page_size
            disk_free = shutil.disk_usage(self.root).free
        except (sqlite3.Error, OSError):
            return None
        if disk_free <= cap_bytes:
            return None
        if not self._at_page_cap(pages, page_size, cap, free, batch=True):
            return None
        return pages, page_size, cap

    def _store_full_message(self, pages: int, page_size: int, cap: int) -> str:
        """The refusal for a proven cap failure, worded for the state it fired in.

        TWO arms, because one sentence is false in one of them (round-3 review):

        * ``pages >= cap``: the store has reached the cap. Writes that need a new
          page are refused until space is freed; small writes that fit the last
          page can still succeed (round 2 proved this).
        * ``pages < cap``: the batch needed more pages than remain. Saying "has
          reached its cap" here would be false — writes needing new pages were
          measured succeeding immediately afterwards — so this arm states the
          remaining headroom and that a smaller write may still succeed.

        Generic on purpose for everything else: an unavailable store can be a
        permissions, disk or FTS problem, and telling that operator to forget
        facts would be wrong. These messages are only reached once the cap is
        proven, so they can be prescriptive.
        """
        cap_bytes = cap * page_size
        remedies = (
            "Inspect usage with `lop memory status`, reclaim space with "
            "`lop memory forget SCOPE/ID --revision REV --yes`, and compact the file "
            f"with `sqlite3 {shlex.quote(str(self.path))} 'VACUUM'`. Run that VACUUM "
            "first if the forget is also refused. See guide://memory."
        )
        if pages >= cap:
            return (
                f"Memory store is full: {self.path} has reached its "
                f"{format_bytes(cap_bytes)} cap, so writes that need a new page are "
                f"refused until space is freed. {remedies}"
            )
        headroom = (cap - pages) * page_size
        return (
            f"Memory store is near its cap: this request needs more pages than the "
            f"{format_bytes(headroom)} remaining under the {format_bytes(cap_bytes)} "
            "cap, so it was refused and nothing was saved; a smaller write may still "
            f"succeed. {remedies}"
        )

    def _storage_view(self, db: sqlite3.Connection) -> dict[str, Any]:
        """Bytes the store holds against the byte cap, measured from its pages.

        WHY ``page_count * page_size`` and not the ``memory.db*`` file sizes: the
        cap is enforced on the database's page count, while the WAL and SHM
        siblings have their own journal bound. Summing the files could report
        more than the cap while a write still succeeds (or miss the state that
        refuses it); page_count is the number SQLITE_FULL is decided from.
        The cap is ``max_page_count * page_size`` — the enforced number, which
        is page-floored when ``MAX_DB_BYTES`` is not page-aligned.
        """
        pages, page_size, cap, free = self._page_budget(db)
        used = pages * page_size
        cap_bytes = cap * page_size
        return {
            "storage_bytes": used,
            "storage_cap_bytes": cap_bytes,
            "storage_percent": round(100.0 * used / cap_bytes, 1) if cap_bytes else 0.0,
            "storage_free_bytes": free * page_size,
            "storage_full": self._at_page_cap(pages, page_size, cap, free, batch=False),
            "database_path": str(self.path),
        }

    def _origin(self, db: sqlite3.Connection) -> str:
        if self.origin:
            return self.origin
        row = db.execute("SELECT value FROM meta WHERE key='origin'").fetchone()
        if row:
            return str(row[0])
        # Reuse the install's existing stable mesh identity; minting an identity
        # is not enrollment and grants nobody access. A separate memory UUID
        # would become an unauthorised origin as soon as this store was paired.
        from local_operator.network.identity import load_or_mint

        value = load_or_mint(self.root.parent).device_id
        db.execute("INSERT INTO meta VALUES ('origin',?)", (value,))
        return value

    #: ``meta`` key holding one origin's highest sequence number ever ALLOCATED.
    #: The ops table alone cannot carry this: journal compaction deletes rows, so
    #: ``max(seq)`` stops being monotone and a later allocation would mint a
    #: ``(origin, seq)`` identity a peer already holds — which `apply_ops` treats
    #: as "already seen" and silently drops. See :meth:`_note_seq`.
    SEQ_HIGH_WATER = "origin-high-water:"

    @classmethod
    def _seq_high_water(cls, db: sqlite3.Connection, origin: str) -> int:
        """The highest sequence number ``origin`` may already have used.

        ``max(seq)`` alone is NOT that number after a compaction: the row holding
        it can legitimately be deleted (a superseded revision, or a put under a
        forgotten entity), and the counter then goes backwards. The persisted
        high-water is the part of the counter that survives the pass, so it is
        read here as the first term rather than as a cache.
        """
        row = db.execute("SELECT value FROM meta WHERE key=?", (cls.SEQ_HIGH_WATER + origin,))
        persisted = (row.fetchone() or [0])[0]
        stored = db.execute(
            "SELECT coalesce(max(seq),0) FROM ops WHERE origin=?", (origin,)
        ).fetchone()[0]
        return max(int(persisted), int(stored))

    @classmethod
    def _note_seq(cls, db: sqlite3.Connection, origin: str, seq: int) -> None:
        """Raise ``origin``'s persisted high-water to at least ``seq``.

        Never lowers it: the row is a floor for the allocator and for the
        contiguous-arrival check, and a compaction that deletes the newest row
        must not be able to move it down. The guarded upsert keeps that true
        without a read-modify-write race inside the caller's transaction.
        """
        key = cls.SEQ_HIGH_WATER + origin
        db.execute(
            "INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value "
            "WHERE CAST(excluded.value AS INTEGER) > CAST(meta.value AS INTEGER)",
            (key, str(int(seq))),
        )

    @classmethod
    def _next_seq(cls, db: sqlite3.Connection, origin: str) -> int:
        """Allocate and persist ``origin``'s next sequence number.

        ONE allocator for every local write (put, bulk forget, move, promote).
        Allocating from ``max(seq)+1`` directly is what made a compacted store
        re-issue a number a peer already held.
        """
        seq = cls._seq_high_water(db, origin) + 1
        cls._note_seq(db, origin, seq)
        return seq

    @staticmethod
    def _ops(db: sqlite3.Connection, entity: str) -> list[dict[str, Any]]:
        return [
            json.loads(row[0])
            for row in db.execute("SELECT data FROM ops WHERE entity_id=?", (entity,))
        ]

    @staticmethod
    def _heads(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
        parents = {p for op in ops for p in op["parents"]}
        return sorted(
            (op for op in ops if op["op_id"] not in parents),
            key=lambda op: (op["hlc"], op["op_id"]),
            reverse=True,
        )

    def _reindex(self, db: sqlite3.Connection, entity: str) -> None:
        ops = self._ops(db, entity)
        # Foreign-entity parents encode explicit replacements. Edges survive
        # body redaction and are indexed independently of arrival order; a
        # replacement/tombstone that arrives before its target cannot resurrect
        # the old fact when that target finally catches up.
        for operation in ops:
            for parent in operation["parents"]:
                db.execute(
                    "INSERT OR IGNORE INTO causal_edges VALUES (?,?)", (operation["op_id"], parent)
                )
        db.execute("DELETE FROM recall WHERE entity_id=?", (entity,))
        db.execute("DELETE FROM current WHERE entity_id=?", (entity,))
        db.execute("DELETE FROM associations WHERE entity=?", (entity,))
        if any(op["kind"] == "tombstone" for op in ops):
            # Recall telemetry for a dead id is noise. A LOCAL delete (the side
            # table is never journalled); absent on a store that never recorded a
            # read, which SQLite reports as an error that aborts nothing here.
            try:
                db.execute("DELETE FROM recall_stats WHERE entity=?", (entity,))
            except sqlite3.OperationalError:
                pass
            # Forgotten IDs are permanently dead. Bodies in old puts are removed
            # too; keeping their hash and ancestry still permits convergence.
            for op in ops:
                if op["fact"] is not None:
                    op["fact"] = None
                    db.execute("UPDATE ops SET data=? WHERE op_id=?", (_dump(op), op["op_id"]))
            return
        heads = self._heads(ops)
        if not heads:
            return
        op = heads[0]
        fact = op["fact"]
        from local_operator.memory_capture import _LOCATOR

        locators = {match.group().rstrip(".,;:)]}") for match in _LOCATOR.finditer(fact["body"])}
        if fact["subject"]:
            locators.add("subject:" + fact["subject"])
        if fact["source"].get("uri"):
            locators.add(fact["source"]["uri"])
        for locator in sorted(locators)[:16]:
            db.execute(
                "INSERT OR IGNORE INTO associations VALUES (?,?,?,?)",
                (entity, op["scope"], op["owner_key"], locator),
            )
        db.execute(
            "INSERT INTO current VALUES (?,?,?,?,?,?)",
            (
                entity,
                op["scope"],
                op["owner_key"],
                op["op_id"],
                _dump(fact),
                fact_tokens(fact),
            ),
        )
        if fact["status"] in ("active", "candidate", "disputed"):
            db.execute(
                "INSERT INTO recall VALUES (?,?,?,?)",
                (entity, fact["title"], " ".join(fact["tags"] + fact["aliases"]), fact["body"]),
            )

    @staticmethod
    def token_cap(scope: str) -> int:
        return GLOBAL_TOKENS if scope == "global" else OWNER_TOKENS

    @classmethod
    def _quota_view(cls, db: sqlite3.Connection, scope: str, owner: str) -> dict[str, Any]:
        """Used/percent/headroom for one owner, from the same ``current`` rows ``_quota`` counts."""
        used = db.execute(
            "SELECT coalesce(sum(tokens),0) FROM current WHERE scope=? AND owner=?",
            (scope, owner),
        ).fetchone()[0]
        cap = cls.token_cap(scope)
        return {
            "scope": scope,
            "owner": owner,
            "used_tokens": used,
            "cap_tokens": cap,
            "percent": round(100.0 * used / cap, 1) if cap else 0.0,
            "headroom_tokens": cap - used,
        }

    @classmethod
    def _quota_notice(
        cls, db: sqlite3.Connection, scope: str, owner: str
    ) -> tuple[dict[str, Any], str | None]:
        """Return the quota view plus a warning only on a NEW 80/90% crossing.

        The state is the highest threshold this owner has been WARNED about, kept
        beside the store so it survives restarts: without it every subsequent
        write over the line nags, and with it a drop back below 80% (forget/move
        out) clears the state so a later recrossing warns again. Writes are the
        only caller — a read path must never mutate meta or carry a warning.
        """
        view = cls._quota_view(db, scope, owner)
        key = "quota-warn:" + scope + ":" + owner
        row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        stored = int(row[0]) if row else 0
        reached = next((line for line in WARNING_THRESHOLDS if view["percent"] >= line), 0)
        if not reached:
            if stored:
                db.execute("DELETE FROM meta WHERE key=?", (key,))
            return view, None
        if reached <= stored:
            return view, None
        db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(reached)))
        # The relief must be actionable WHERE it is offered: a session->session move
        # is refused, so telling a session owner to "move to session" is noise; for
        # team/agent only a fact that belongs elsewhere can move. The sentences live
        # in `quota_relief` so the status page cannot drift from this warning.
        advice, hint = quota_relief(scope)
        relief = advice + (f" ({hint})" if hint else "")
        if reached >= 90:
            guidance = "Consolidate now: writes are refused once the cap is reached. " + relief
        else:
            guidance = relief
        shortfall = "" if view["headroom_tokens"] >= 0 else " (OVER CAP)"
        return view, (
            f"Memory quota warning: {scope} crossed {reached}% "
            f"({view['used_tokens']}/{view['cap_tokens']} tokens, "
            f"{view['headroom_tokens']} left{shortfall}, {view['percent']}% used). " + guidance
        )

    @staticmethod
    def _quota(
        db: sqlite3.Connection,
        scope: str,
        owner: str,
        *,
        relief: bool = False,
        needed: int | None = None,
        enforce_tokens: bool = True,
    ) -> None:
        """Refuse growth past the caps. ``relief`` (a forget) skips the OP/TOMBSTONE counts:
        a tombstone is the only way to remove a sensitive body, so refusing it at the cap
        would make the cap a trap. ``enforce_tokens=False`` is used only by replicated peer
        sync (``apply_ops(origins=...)``) so concurrent peer writes or raised caps converge
        without deadlocking while local writes still enforce token caps strictly.

        Runs AFTER the write's rows are inserted, inside the uncommitted transaction,
        so the counts include the refused write; ``needed`` is that write's own token
        charge, reported so the reader knows how much room to make.

        One message per cause, because the remedies differ: tokens need consolidation
        or a move, history needs `compact`, tombstones need an export (compaction
        keeps deliberate tombstones). Each names the bank, the usage and the remedy from
        ``quota_relief`` — counts and an 8-character owner prefix only, like
        ``_store_full_message``, so the refusal stays value-free.
        """
        count = db.execute(
            "SELECT count(*) FROM ops WHERE scope=? AND owner=?", (scope, owner)
        ).fetchone()[0]
        tombs = db.execute(
            "SELECT count(*) FROM ops WHERE scope=? AND owner=? AND kind='tombstone'",
            (scope, owner),
        ).fetchone()[0]
        tokens = db.execute(
            "SELECT coalesce(sum(tokens),0) FROM current WHERE scope=? AND owner=?", (scope, owner)
        ).fetchone()[0]
        bank = "global bank" if scope == "global" else f"{scope} bank {owner[:8]}"
        tail = " Nothing was stored or evicted."
        cap = GLOBAL_TOKENS if scope == "global" else OWNER_TOKENS
        if enforce_tokens and tokens > cap:
            advice, hint = quota_relief(scope)
            used = tokens - (needed or 0)
            need = f"; this item needs {needed}" if needed is not None else ""
            raise MemoryError(
                f"Memory quota reached: {bank} {used:,}/{cap:,} tokens "
                f"({100.0 * used / cap:.1f}%){need}.{tail} Remedy: {advice.rstrip('.')} ({hint})."
            )
        if relief:
            return
        if count > MAX_OWNER_OPS:
            raise MemoryError(
                f"Memory quota reached: {bank} has {count:,}/{MAX_OWNER_OPS:,} history "
                f"operations.{tail} Remedy: compact the journal (`lop memory compact`)."
            )
        if tombs > MAX_TOMBSTONES:
            raise MemoryError(
                f"Memory quota reached: {bank} has {tombs:,}/{MAX_TOMBSTONES:,} tombstones."
                f"{tail} Remedy: compaction keeps tombstones, so export that history and "
                "consolidate the bank (`lop memory compact` first frees other history)."
            )

    def prepare_fact(self, fact: Any) -> dict[str, Any]:
        """Pure host stamping/validation, usable before an index-repair write."""
        if not isinstance(fact, dict):
            raise MemoryError("Memory content must be a JSON object.")
        # Caller-supplied source metadata is content, even when its keys look
        # like identifiers. Guard BEFORE stamping so an overridden value cannot
        # smuggle a secret into storage or silently evade validation.
        guard(fact)
        source = fact.get("source", {})
        if not isinstance(source, dict):
            raise MemoryError("Memory source must be an object.")
        source = {
            "kind": "reported",
            "author": self.identity.agent_id or "anonymous",
            **source,
            # Session provenance belongs to the host, never the JSON caller.
            "session": self.identity.session_id,
        }
        return validate_fact(
            dict(
                fact,
                source=source,
                created_at=(time.time() if fact.get("created_at") is None else fact["created_at"]),
            )
        )

    def put(
        self,
        scope: str,
        fact: dict[str, Any],
        *,
        entity: str | None = None,
        expected_version: str | None = None,
        forget: bool = False,
        merge: bool = False,
    ) -> dict[str, Any]:
        """Create, correct (``expected_version``) or forget one fact.

        ``merge`` is the ONLY way to resolve concurrent edits: the new revision parents
        every current head, so the siblings stop being conflicts. An ordinary correction
        deliberately leaves unseen siblings alone, so a human who has READ the conflict
        list (``show``) opts in explicitly.
        """
        owner = self.identity.owner(scope)
        if forget and merge:
            # A merge forget builds a multi-parent tombstone, which is
            # indistinguishable on the wire from a move's source tombstone — the
            # peer-side move guard would refuse a legitimate forget. No shipping
            # surface passes both (the CLI's --resolve is correction-only), so
            # refuse the shape instead of keeping a latent false positive: resolve
            # the conflict with an edit, then forget the revision that was read.
            raise MemoryError(
                "Forget cannot merge concurrent revisions. Resolve them with an edit "
                "(--resolve), then forget the revision you read."
            )
        if entity is not None:
            safe_segment(entity)
            if not expected_version:
                raise MemoryError(
                    "Correction/forget needs expected_version from read; no blind overwrite."
                )
            safe_segment(expected_version)
        elif forget:
            raise MemoryError("Forget needs an existing memory ID and expected_version.")
        # Retention creation is not verification; unknown external source time
        # stays null. Every writer uses the same pure, value-free validator.
        clean = None if forget else self.prepare_fact(fact)
        if clean is not None and clean["source"].get("author") == CAPTURE_AUTHOR:
            # EVERY ``put`` revision is deliberate: capture writes its ops itself
            # (``memory_capture.persist``) and never comes through here. An agent
            # that edits a captured fact as read would otherwise carry the
            # capture's author forward, so its correction would still expire on
            # the capture's schedule and the next capture refresh could overwrite
            # it. The writer becomes the author, as the CLI edit already does.
            clean["source"] = dict(clean["source"], author=self.identity.agent_id or "anonymous")
        if clean is not None:
            # Scope-fit refusal BEFORE any DB/index/oplog write (and before the
            # session export): global is for durable personal facts, not work state.
            scope_fit(scope, clean)
        if scope == "session" and self.session_dir:
            self.import_session()
        if entity is not None and not self.path.exists():
            raise MemoryError("Memory not found in the authorized scope.")
        creating = entity is None
        entity = entity or _id()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            ops = self._ops(db, entity)
            if creating and clean and clean["status"] == "active":
                # Exact provenance-aware idempotence, never fuzzy merging of
                # near-duplicates/contradictions. Freshness/status changes differ.
                duplicate = db.execute(
                    "SELECT entity_id,op_id FROM current WHERE scope=? AND owner=? "
                    "AND json_remove(fact,'$.created_at')=json_remove(?,'$.created_at') LIMIT 1",
                    (scope, owner, _dump(clean)),
                ).fetchone()
                if duplicate:
                    return {
                        "id": duplicate[0],
                        "version": duplicate[1],
                        "scope": scope,
                        "status": "active",
                        "deduplicated": True,
                        "quota": self._quota_view(db, scope, owner),
                    }
            heads: list[dict[str, Any]] = []
            if ops:
                if any(op["scope"] != scope or op["owner_key"] != owner for op in ops):
                    raise MemoryError("Memory not found in the authorized scope.")
                if any(op["kind"] == "tombstone" for op in ops):
                    raise MemoryError(
                        "Memory was forgotten. Store a new entity instead; resurrection is refused."
                    )
                heads = self._heads(ops)
                if expected_version not in {head["op_id"] for head in heads}:
                    raise MemoryError(
                        "Memory changed concurrently. Read its current revision and retry."
                    )
                if len(ops) >= MAX_REVISIONS and not forget:
                    raise MemoryError(
                        "Memory revision cap reached; consolidate into a new "
                        "explicitly linked fact."
                    )
                selected = next(head for head in heads if head["op_id"] == expected_version)
                if clean and "created_at" not in fact:
                    clean["created_at"] = selected["fact"]["created_at"]
                previous = selected["fact"] or {}
                if (
                    clean
                    and previous.get("source", {}).get("author") == CAPTURE_AUTHOR
                    and previous.get("expires_at") is not None
                    and clean["expires_at"] == previous["expires_at"]
                ):
                    # The deadline belonged to the capture being UNREVIEWED (D2);
                    # this revision is deliberate (see above), so a deadline merely
                    # carried over from the read would hide the fact from every
                    # read path 14 days after capture. A NEW deadline the writer
                    # chose is kept.
                    clean["expires_at"] = None
                # Editing the displayed head does not silently resolve unseen
                # concurrent siblings. Only that explicitly read revision parents
                # the correction; all other heads stay inspectable conflicts.
                if forget and heads[0]["op_id"] != expected_version:
                    raise MemoryError(
                        "Memory changed concurrently. Read its current revision and retry."
                    )
                parents = [expected_version]
                if merge:
                    parents = list(
                        dict.fromkeys([expected_version, *(head["op_id"] for head in heads)])
                    )[:16]
            elif expected_version:
                raise MemoryError("Memory not found in the authorized scope.")
            else:
                parents = []
            if clean and clean["replaces"]:
                target = self._ops(db, clean["replaces"])
                if not target or any(
                    x["scope"] != scope or x["owner_key"] != owner for x in target
                ):
                    raise MemoryError("Replacement target must exist in the same authorized scope.")
                if clean["replaces"] == entity:
                    raise MemoryError(
                        "Replacement names a separate fact; use an ordinary edit for this ID."
                    )
                parents = list(dict.fromkeys([*parents, self._heads(target)[0]["op_id"]]))
            origin = self._origin(db)
            seq = self._next_seq(db, origin)
            last = db.execute("SELECT value FROM meta WHERE key='clock'").fetchone()
            now = int(time.time() * 1000)
            clock = max(now, int(last[0]) + 1 if last else 0)
            op = {
                "v": 1,
                "op_id": _id(),
                "entity_id": entity,
                "origin_device": origin,
                "seq": seq,
                "hlc": [clock, 0, origin],
                "parents": parents,
                "kind": "tombstone" if forget else "put",
                "scope": scope,
                "owner_key": owner,
                "fact": clean,
                "body_sha": (
                    heads[0]["body_sha"]
                    if forget and heads
                    else hashlib.sha256(_dump(clean).encode()).hexdigest()
                ),
            }
            validate_op(op)
            db.execute(
                "INSERT INTO ops VALUES (?,?,?,?,?,?,?,?)",
                (op["op_id"], entity, origin, seq, scope, owner, op["kind"], _dump(op)),
            )
            db.execute("INSERT OR REPLACE INTO meta VALUES ('clock',?)", (str(clock),))
            # The write's own charge, so a refusal can say how much room to make: a
            # correction is charged its growth over the row it replaces, not its size.
            replaced = db.execute(
                "SELECT coalesce(sum(tokens),0) FROM current WHERE entity_id=?", (entity,)
            ).fetchone()[0]
            self._reindex(db, entity)
            grown = db.execute(
                "SELECT coalesce(sum(tokens),0) FROM current WHERE entity_id=?", (entity,)
            ).fetchone()[0]
            self._quota(db, scope, owner, relief=forget, needed=grown - replaced)
            # Headroom/percent every write, but a warning only on a NEW crossing;
            # the state lives in meta, committed with the write it describes.
            quota, warning = self._quota_notice(db, scope, owner)
            # A session's portable log is fsync'd before the index commit. If
            # that commit crashes, lazy import reconstructs it idempotently.
            if scope == "session" and self.session_dir:
                self._export(db, owner)
            db.commit()
            if forget:
                db.execute("INSERT INTO recall(recall) VALUES ('optimize')")
                db.commit()
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        result: dict[str, Any] = {
            "id": entity,
            "version": op["op_id"],
            "scope": scope,
            "status": "forgotten" if clean is None else clean["status"],
            "quota": quota,
        }
        if warning:
            result["warning"] = warning
        # Only for a session write that is over the OLD item bound: that is the one
        # row an un-updated build importing this session's portable log refuses.
        # Every other store stays quiet, so the note is never noise.
        if (
            scope == "session"
            and clean is not None
            and count_text_tokens(_dump(clean)) > LEGACY_ITEM_WIRE_TOKENS
        ):
            result["compatibility"] = legacy_log_note(1)
        return result

    def forget_many(
        self, scope: str, expected: dict[str, str], *, capture_reason: str | None = None
    ) -> dict[str, Any]:
        """Forget a set of facts in ONE transaction, refusing if any revision moved.

        WHY this exists: the human bulk-forget preview is only honest if the
        confirmed run cannot leave half the set deleted. ``put(forget=True)`` is
        one fact per call and commits each, so looping it would make a partial
        failure permanent. This method re-reads every head inside a single
        ``BEGIN IMMEDIATE`` transaction and inserts every tombstone there: a
        mismatch on any entry refuses the WHOLE set with nothing written.

        ``expected`` maps entity id to the head revision the caller previewed —
        the same token ``put`` takes. The write lock is taken before the first
        re-read, which closes the window between a caller's SELECT and commit; a
        concurrent correction therefore surfaces as a refusal, never as a
        silently forgotten fact under a filter that merely still matched it.

        ``capture_reason`` (``expired`` | ``session-deleted``) is the unattended callers' mode
        (:mod:`local_operator.memory_maintenance`). It additionally SKIPS (counted in ``skipped``)
        any entity that is not, inside this transaction, ONE head that is an
        :func:`unreviewed_capture`: a tombstone ends the whole entity, so a concurrent deliberate
        revision (a peer's correction beside a local capture refresh) must never be closed by an
        automatic pass — the same all-heads rule compaction keeps. ``expired`` mints the tombstone's
        id with :func:`expiry_tombstone_id`, which is how capture on ANY host recognises the text
        as re-learnable later.
        """
        if capture_reason not in (None, "expired", "session-deleted"):
            raise MemoryError("Unknown capture forget reason.")
        if capture_reason is not None and scope != "session":
            raise MemoryError("Only session captures are forgotten automatically.")
        if not isinstance(expected, dict) or not expected:
            raise MemoryError("Bulk forget needs at least one memory ID and revision.")
        if len(expected) > MAX_BULK_FORGET:
            raise MemoryError(f"A bulk forget accepts at most {MAX_BULK_FORGET} memories at once.")
        owner = self.identity.owner(scope)
        for entity, revision in expected.items():
            # Neither value is free text; refusing a malformed one here keeps the
            # transaction from opening on a request that cannot succeed.
            safe_segment(entity)
            safe_segment(revision)
        if scope == "session" and self.session_dir:
            self.import_session()
        if not self.path.exists():
            raise MemoryError("Memory not found in the authorized scope.")
        forgotten: list[dict[str, Any]] = []
        tokens = 0
        skipped = 0
        with self.connection() as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                origin = self._origin(db)
                last = db.execute("SELECT value FROM meta WHERE key='clock'").fetchone()
                clock = max(int(time.time() * 1000), int(last[0]) + 1 if last else 0)
                for entity in sorted(expected):
                    ops = self._ops(db, entity)
                    heads = self._heads(ops) if ops else []
                    if capture_reason is not None and (
                        any(op["scope"] != scope or op["owner_key"] != owner for op in ops)
                        or any(op["kind"] == "tombstone" for op in ops)
                        or len(heads) != 1
                        or heads[0]["op_id"] != expected[entity]
                        or not unreviewed_capture(heads[0]["fact"], owner)
                    ):
                        # The unattended mode SKIPS rather than refuses: one entity
                        # that a person, an agent or a peer touched since the pass
                        # read it must neither be forgotten nor hold back the rest
                        # of the batch (a refused chunk would refuse again on every
                        # pass while that conflict stands).
                        skipped += 1
                        continue
                    if not ops or any(
                        op["scope"] != scope or op["owner_key"] != owner for op in ops
                    ):
                        raise MemoryError("Memory not found in the authorized scope.")
                    if any(op["kind"] == "tombstone" for op in ops):
                        raise MemoryError(
                            "Memory was forgotten concurrently. Read the current set and "
                            "retry; no fact in this bulk forget was changed."
                        )
                    if not heads or heads[0]["op_id"] != expected[entity]:
                        raise MemoryError(
                            "Memory changed concurrently. Read its current revision and retry; "
                            "no fact in this bulk forget was changed."
                        )
                    seq = self._next_seq(db, origin)
                    # One strictly increasing HLC per tombstone in this transaction:
                    # two ops sharing a clock would make head order depend on op_id.
                    clock = max(clock + 1, int(time.time() * 1000))
                    op = {
                        "v": 1,
                        "op_id": (
                            expiry_tombstone_id(entity, expected[entity], origin)
                            if capture_reason == "expired"
                            else (
                                session_deleted_tombstone_id(entity, expected[entity], origin)
                                if capture_reason == "session-deleted"
                                else _id()
                            )
                        ),
                        "entity_id": entity,
                        "origin_device": origin,
                        "seq": seq,
                        "hlc": [clock, 0, origin],
                        "parents": [expected[entity]],
                        "kind": "tombstone",
                        "scope": scope,
                        "owner_key": owner,
                        "fact": None,
                        "body_sha": heads[0]["body_sha"],
                    }
                    validate_op(op)
                    db.execute(
                        "INSERT INTO ops VALUES (?,?,?,?,?,?,?,?)",
                        (op["op_id"], entity, origin, seq, scope, owner, op["kind"], _dump(op)),
                    )
                    db.execute("INSERT OR REPLACE INTO meta VALUES ('clock',?)", (str(clock),))
                    row = db.execute(
                        "SELECT tokens FROM current WHERE entity_id=?", (entity,)
                    ).fetchone()
                    tokens += int(row[0]) if row else 0
                    self._reindex(db, entity)
                    forgotten.append(
                        {
                            "id": entity,
                            "version": op["op_id"],
                            "scope": scope,
                            "status": "forgotten",
                        }
                    )
                self._quota(db, scope, owner, relief=True)
                quota, warning = self._quota_notice(db, scope, owner)
                if scope == "session" and self.session_dir:
                    self._export(db, owner)
                db.commit()
            except BaseException:
                # sqlite would roll back on close as well; being explicit keeps a
                # caller's error handler from seeing a half-applied batch if the
                # connection is ever reused or pooled.
                db.rollback()
                raise
            db.execute("INSERT INTO recall(recall) VALUES ('optimize')")
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        result: dict[str, Any] = {"forgotten": forgotten, "tokens": tokens, "quota": quota}
        if capture_reason is not None:
            result["skipped"] = skipped
        if warning:
            result["warning"] = warning
        return result

    # -------------------------------------------------------------- compaction
    #
    # The journal carries STATE, not history. ``_reindex`` rebuilds ``current``,
    # ``recall`` and ``associations`` from an entity's ops and materialises
    # ``_heads(ops)[0]``, so a non-head revision is unreadable by every read
    # path. Retaining one op per entity therefore reproduces the store exactly;
    # measured on a 65,929,216 B store: 50,377 ops -> 25,188, ``current`` rebuilt
    # 4,084/4,084 with 0 missing/extra/mismatched, 0 of 25,188 entities changed
    # state, ``causal_edges`` 7.7 MB -> 3 rows, file 32,411,648 B.
    #
    # WHY this needs no peer acknowledgement: the rule is a function of the local
    # op set alone, which is the property that matters here — the failure it
    # fixes is a full store that cannot accept a peer's push, so any rule that
    # waits for an ack cannot run. A rule phrased as "newer than the oldest peer
    # cursor" is dead on arrival: the cursor this store holds for a peer
    # describes what it RECEIVED from that peer (``network/memory.py``), so the
    # minimum over our own origin is always 0 and such a rule frees zero bytes.
    #
    # Protocol safety: a compacted journal is a legal stream. ``batch()`` emits
    # content-free skip ranges for absent sequence numbers and ``receive()``
    # only requires ops+skips to be contiguous, never an op per sequence — so
    # this pass needs no generation bump and no wire change.

    def _retained(self, ops: list[dict[str, Any]]) -> set[str]:
        """The op ids ONE entity keeps when its journal is compacted.

        See the compaction note above for why one op per entity is state
        preserving. TWO RULES MUST NOT BE SIMPLIFIED:

        * ALL heads, never ``self._heads(ops)[0]``. One head reproduces
          ``current`` and silently resolves visible conflicts: ``show()``'s
          conflict list and ``put(merge=...)`` both read the head SET, so
          keeping one would turn a concurrent edit into an invisible one and
          make a later merge resolve against the wrong parent.
        * A forgotten entity keeps EVERY tombstone and no puts. ``_reindex``
          clears an entity only on seeing a tombstone, so a peer that received
          the put and not the tombstone would hold a fact that nothing will
          ever clear. Puts under a tombstone are unreachable (``_reindex``
          returns before writing ``current``) and were 44% of this journal.
        """
        if any(op["kind"] == "tombstone" for op in ops):
            return {op["op_id"] for op in ops if op["kind"] == "tombstone"}
        return {op["op_id"] for op in self._heads(ops)}

    @staticmethod
    def _pins(db: sqlite3.Connection) -> set[str]:
        """Op ids that are endpoints of a CROSS-entity causal edge.

        ``_NOT_REPLACED_SQL`` (``search``/``tagged``) and ``show()``'s
        ``moved_from`` read a replacement/move edge by joining BOTH endpoints,
        so an op that looks like a superseded revision can be the parent half of
        a live replacement. ``causal_edges`` is the authority rather than the op
        bodies because an edge survives body redaction, and it is the one table
        that still knows a parent whose own row is already gone.
        """
        pinned: set[str] = set()
        for child, parent, child_entity, parent_entity in db.execute(
            "SELECT e.op_id, e.parent, c.entity_id, p.entity_id FROM causal_edges e "
            "JOIN ops c ON c.op_id=e.op_id JOIN ops p ON p.op_id=e.parent"
        ):
            if child_entity != parent_entity:
                pinned.update((child, parent))
        return pinned

    @staticmethod
    def _journal_fingerprint(victims: list[str]) -> str:
        """Short digest of the exact op set a preview would delete.

        The confirmed run recomputes it inside its write transaction: any
        concurrent write that would change what is deleted (a new revision, a
        forget, a received op) changes the victim set and is refused. Hashing
        victims only is deliberate — a write that only ADDS retained state does
        not change the outcome and must not make the operator's preview stale.
        """
        digest = hashlib.sha256()
        for op_id in sorted(victims):
            digest.update(op_id.encode() + b"\n")
        return digest.hexdigest()[:12]

    @staticmethod
    def _empty_journal_plan(path: Path) -> dict[str, Any]:
        """The plan shape for a store that does not exist (nothing to compact)."""
        return {
            "exists": False,
            "database_path": str(path),
            "ops": {"before": 0, "kept": 0, "dropped": 0},
            "entities": {"live": 0, "forgotten": 0},
            "retained": {"ops": 0, "payload_bytes": 0, "tombstones": 0, "pinned": 0},
            "dropped": {
                "superseded": 0,
                "under_forgotten": 0,
                "tombstones": 0,
                "payload_bytes": 0,
            },
            "causal_edges": {"rows": 0, "kept": 0, "dropped": 0},
            "storage": {
                "bytes_before": 0,
                "pages_before": 0,
                "page_size": CAP_PAGE_SIZE,
                "freelist_pages": 0,
                "page_cap": MAX_DB_BYTES // CAP_PAGE_SIZE,
                "headroom_before": (MAX_DB_BYTES // CAP_PAGE_SIZE) * CAP_PAGE_SIZE,
                "bytes_after_estimate": 0,
                "pages_after_estimate": 0,
                "reclaim_estimate": 0,
                "estimate_basis": "none",
            },
            "last_pass": None,
            "fingerprint": MemoryStore._journal_fingerprint([]),
        }

    @staticmethod
    def _journal_estimate(
        db: sqlite3.Connection,
        keep: set[str],
        sizes: dict[str, int],
        surviving_edges: int,
        total_edges: int,
        pages: int,
        page_size: int,
    ) -> tuple[int, str]:
        """``(predicted bytes after the pass, which model produced it)``.

        ``dbstat`` is the only view of how many pages each b-tree actually
        holds, and the ops table is where a payload-only model is badly wrong:
        deleted rows leave free space INSIDE pages, which only ``VACUUM`` packs
        away, so "before - dropped payload" understates the reclaim by
        megabytes. Scaling every object by its own retained share is an upper
        bound (packing can only make the result smaller) and measured 13% high
        on the real store: 36,564,992 predicted vs 32,411,648 attained.

        ``dbstat`` is a compile option (``SQLITE_ENABLE_DBSTAT_VTAB``), not a
        SQLite version guarantee. Without it the payload-only lower bound is
        returned with a different ``basis`` so the preview can say which number
        the operator is reading rather than pass an estimate off as a
        measurement.
        """
        retained_bytes = sum(sizes[op_id] for op_id in keep)
        total_bytes = sum(sizes.values())
        try:
            stats = db.execute("SELECT name, sum(pgsize) FROM dbstat GROUP BY name").fetchall()
        except sqlite3.OperationalError:
            return max(0, pages * page_size - (total_bytes - retained_bytes)), "payload"
        if not total_bytes:
            return pages * page_size, "dbstat"
        index_table = {
            name: table
            for name, table in db.execute(
                "SELECT name, tbl_name FROM sqlite_schema WHERE type='index'"
            )
        }
        kept_rows = len(keep)
        rows = len(sizes)
        predicted_pages = 0
        for name, size in stats:
            if not size:
                continue
            held = -(-int(size) // page_size)
            table = "ops" if name == "ops" else index_table.get(name)
            if name == "ops":
                scaled = -(-held * retained_bytes // total_bytes)
            elif table == "ops":
                scaled = -(-held * kept_rows // rows)
            elif name == "causal_edges" or table == "causal_edges":
                scaled = -(-held * surviving_edges // total_edges) if total_edges else held
            else:
                scaled = held
            predicted_pages += max(1, scaled)
        return predicted_pages * page_size, "dbstat"

    def _journal_plan(
        self, db: sqlite3.Connection
    ) -> tuple[dict[str, Any], list[str], set[str], dict[str, int]]:
        """``(preview, victims, owners, highest seq per origin)`` for one pass.

        ONE scan over ``ops`` rather than ``_ops`` per entity: the measured
        store has 25,188 entities, and the per-entity reader would be 25,188
        round trips for the same bytes. ``_retained``/``_heads`` — the only
        definition of a head — still decides; this only supplies their input,
        plus the accounting (bytes, entity, scope/owner) a receipt, the export
        rewrite and the sequence high-water need.

        The fourth value is the sequence floor the pass must persist BEFORE it
        deletes: an origin's newest row is exactly what a deletion can remove,
        and ``max(seq)`` is what the allocator used to trust.
        """
        rows = db.execute(
            "SELECT op_id, entity_id, owner, scope, data, length(CAST(data AS BLOB)) FROM ops"
        ).fetchall()
        by_entity: dict[str, list[dict[str, Any]]] = {}
        entity_of: dict[str, str] = {}
        size_of: dict[str, int] = {}
        place_of: dict[str, tuple[str, str]] = {}
        by_op: dict[str, dict[str, Any]] = {}
        for op_id, entity, owner, scope, data, size in rows:
            operation = json.loads(data)
            by_entity.setdefault(entity, []).append(operation)
            by_op[op_id] = operation
            entity_of[op_id] = entity
            size_of[op_id] = int(size)
            place_of[op_id] = (scope, owner)
        pinned = self._pins(db)
        keep = set(pinned)
        now = time.time()
        # Only aged self-proving capture-lifecycle tombstones are GC-eligible, and an
        # expiry tombstone whose chained re-capture successor (``sha256(entity|op_id)``)
        # still exists in ``by_entity`` is kept so ``persist()`` continues following the
        # chain instead of resurrecting text at the base entity id.
        gc_eligible = {
            op_id
            for op_id, operation in by_op.items()
            if _is_gc_eligible_tombstone(operation, now)
            and not (is_expiry_tombstone(operation) and _expiry_successor(operation) in by_entity)
        }
        # `_heads` is per entity (a cross-entity parent does not make an op a
        # non-head), so the child graph is built per entity too.
        head_ids: set[str] = set()
        children: dict[str, list[str]] = {}
        for ops in by_entity.values():
            keep |= self._retained(ops) - gc_eligible
            ids = {op["op_id"] for op in ops}
            head_ids.update(op["op_id"] for op in self._heads(ops))
            for operation in ops:
                for parent in operation["parents"]:
                    if parent in ids:
                        children.setdefault(parent, []).append(operation["op_id"])
        dead = {
            entity
            for entity, ops in by_entity.items()
            if any(op["kind"] == "tombstone" for op in ops)
        }
        # Defence in depth for the sequence floor: keep each origin's newest
        # operation even when it is a superseded revision. The meta row is what
        # actually guarantees monotonicity (it survives any later deletion of
        # that op); this keeps the counter readable from the journal itself.
        newest: dict[str, int] = {}
        for operation in by_op.values():
            origin, seq = operation["origin_device"], operation["seq"]
            if seq > newest.get(origin, 0):
                newest[origin] = seq
        keep.update(
            op["op_id"] for op in by_op.values() if newest[op["origin_device"]] == op["seq"]
        )
        # A retained NON-head whose children all went is promoted to a head by
        # `_heads`; close the set so a pin (or the newest-op floor above) never
        # fabricates a conflict (or strands a redacted put without its tombstone).
        closure_ops = self._close_over_children(keep, by_op, children, head_ids)
        victims = [op_id for op_id in size_of if op_id not in keep]
        superseded = sum(1 for op_id in victims if entity_of[op_id] not in dead)
        tombstones = sum(1 for op_id in keep if by_op[op_id]["kind"] == "tombstone")
        dropped_tombstones = sum(1 for op_id in victims if by_op[op_id]["kind"] == "tombstone")
        under_forgotten = len(victims) - superseded - dropped_tombstones
        edges = db.execute("SELECT op_id, parent FROM causal_edges").fetchall()
        surviving_edges = sum(1 for child, parent in edges if child in keep and parent in keep)
        pages, page_size, free = self._journal_pages(db)
        # The enforced page cap, from the constant `connection()` sets: a reader
        # must not ask PRAGMA max_page_count, which is per-connection and would
        # report SQLite's default (2^30) rather than this store's cap.
        cap = MAX_DB_BYTES // CAP_PAGE_SIZE
        after_estimate, basis = self._journal_estimate(
            db, keep, size_of, surviving_edges, len(edges), pages, page_size
        )
        try:
            last = db.execute(
                "SELECT at, ops, bytes FROM journal_prune ORDER BY at DESC LIMIT 1"
            ).fetchone()
        except sqlite3.OperationalError:
            # An older store has no journal_prune yet, and a preview must not be
            # the thing that creates it.
            last = None
        dropped_bytes = sum(size_of[op_id] for op_id in victims)
        before = pages * page_size
        plan = {
            "exists": True,
            "database_path": str(self.path),
            "ops": {"before": len(size_of), "kept": len(keep), "dropped": len(victims)},
            "entities": {"live": len(by_entity) - len(dead), "forgotten": len(dead)},
            "retained": {
                "ops": len(keep),
                "payload_bytes": sum(size_of[op_id] for op_id in keep),
                "tombstones": tombstones,
                "pinned": len(pinned),
                "closure_ops": closure_ops,
            },
            "dropped": {
                "superseded": superseded,
                "under_forgotten": under_forgotten,
                "tombstones": dropped_tombstones,
                "payload_bytes": dropped_bytes,
            },
            "causal_edges": {
                "rows": len(edges),
                "kept": surviving_edges,
                "dropped": len(edges) - surviving_edges,
            },
            "storage": {
                "bytes_before": before,
                "pages_before": pages,
                "page_size": page_size,
                "freelist_pages": free,
                "page_cap": cap,
                "headroom_before": cap * page_size - before,
                "bytes_after_estimate": after_estimate,
                "pages_after_estimate": -(-after_estimate // page_size),
                "reclaim_estimate": max(0, before - after_estimate),
                "estimate_basis": basis,
            },
            "last_pass": ({"at": last[0], "ops": last[1], "bytes": last[2]} if last else None),
            "fingerprint": self._journal_fingerprint(victims),
        }
        owners = {place_of[op_id][1] for op_id in victims if place_of[op_id][0] == "session"}
        return plan, victims, owners, newest

    @staticmethod
    def _journal_pages(db: sqlite3.Connection) -> tuple[int, int, int]:
        """``(page_count, page_size, freelist_count)`` — read-only safe.

        Separate from ``_page_budget`` because the cap is NOT readable from a
        read-only connection (``max_page_count`` is per-connection state).
        """
        return (
            int(db.execute("PRAGMA page_count").fetchone()[0]),
            int(db.execute("PRAGMA page_size").fetchone()[0]),
            int(db.execute("PRAGMA freelist_count").fetchone()[0]),
        )

    @staticmethod
    def _close_over_children(
        keep: set[str],
        by_op: dict[str, dict[str, Any]],
        children: dict[str, list[str]],
        head_ids: set[str],
    ) -> int:
        """Retain a path from every retained NON-head up to its full-set head.

        WHY: `_heads` decides head-ness from the operations PRESENT in an
        entity, so deleting a retained operation's only child PROMOTES it. A
        `replaces` pin is exactly that shape — it names the target's head as it
        was at write time, and later edits above it are non-heads — so without
        this closure a compaction fabricates a second head: `show().conflicts`
        reports a conflict nobody made and `merge` records a false confluence
        naming a revision no one edited.

        Returns how many operations the closure added (0 on a store with no
        retained non-heads, which is the common case).
        """
        added = 0
        pending = [op_id for op_id in keep if op_id not in head_ids]
        while pending:
            op_id = pending.pop()
            heirs = children.get(op_id, [])
            if any(child in keep for child in heirs):
                continue
            if not heirs:
                # A full-set non-head always has a child; defensive only.
                continue
            # Shortest path first (a head ends the walk), then anything already
            # kept, then the earliest revision as a deterministic tie-break.
            child = min(
                heirs,
                key=lambda candidate: (
                    candidate not in head_ids,
                    candidate not in keep,
                    by_op[candidate]["hlc"],
                    candidate,
                ),
            )
            keep.add(child)
            added += 1
            if child not in head_ids:
                pending.append(child)
        return added

    def journal_plan(self) -> dict[str, Any]:
        """What :meth:`compact` would delete and roughly what it would free.

        Genuinely read-only: it opens the file read-only, so it performs no DDL,
        no INSERT/UPDATE/DELETE, creates no store when none exists, and works on
        a 0444 copy. ``connection()`` would re-run ``_SCHEMA`` and create
        ``journal_prune`` — a preview that mutates is a trap on the full store
        whose operator is previewing a destructive pass. This is that operator's
        preview: the pass refuses to run without the fingerprint it prints.
        """
        if not self.path.exists():
            return {**self._empty_journal_plan(self.path), "read_only": True}
        with self._reader() as db:
            plan, _victims, _owners, _newest = self._journal_plan(db)
        return {**plan, "read_only": True}

    def compact(
        self, *, expect: str, reason: str = "operator", vacuum: bool = True
    ) -> dict[str, Any]:
        """Apply the previewed journal compaction in one pass.

        ``reason`` is what ``journal_prune`` records: ``operator`` for the
        confirmed CLI pass, ``auto`` for the maintenance pass in
        :mod:`local_operator.memory_maintenance`, so the cadence gate and a
        human reading the table can tell an unattended pass from a requested
        one. ``vacuum=False`` is that pass's low-disk mode: VACUUM rewrites the
        whole file and needs about its size again in free space, while the
        DELETE alone already returns pages to the freelist, which every table
        reuses — so writes recover without the rewrite and only the file size
        waits for a pass with room.

        ``expect`` is the ``fingerprint`` of the preview the operator read; the
        plan is recomputed inside the write transaction and a mismatch refuses
        the WHOLE pass with nothing deleted (the same optimistic-confirmation
        shape as a bulk forget's ``--expect``). Requiring it is deliberate: old
        revisions are unrecoverable afterwards, and a call without a preview is
        a call whose operator has not seen what it deletes.

        Serialisation: ``BEGIN IMMEDIATE`` takes the write lock BEFORE the plan
        is read, so ``apply_ops`` (also IMMEDIATE) lands wholly before or wholly
        after; ``busy_timeout=5000`` from ``connection()`` is what waits. A push
        that loses that race and read a pre-compaction sequence state gets one
        ``Memory sequence gap/overlap`` refusal on the receiver and succeeds on
        its next tick against the compacted stream — the journal announces the
        absent numbers as skip ranges, so the stream stays legal.

        Export ordering: the deletes commit first, then every affected session's
        portable ``memory-session.jsonl`` is rewritten. A crash between the two
        leaves an export that still holds dropped ops; ``import_session``
        re-applies them and the next pass drops them again, so the residue is
        bytes, never wrong state.

        Sequence identity: this is the one pass that makes ``max(seq)`` stop
        being a counter, so every origin's high-water is persisted in the same
        transaction BEFORE the delete and allocation reads that floor. Without
        it, a store whose newest row is dropped re-issues ``(origin, seq)`` for a
        NEW operation, and a peer already at that cursor skips the op as one it
        has seen: silent, permanent divergence from an ordinary forget.

        ``VACUUM`` cannot run inside a transaction, and is skipped when the pass
        dropped nothing and the freelist is already empty — that is what makes a
        second run a no-op instead of a full file rewrite. It is also what makes
        the reclaim real: the DELETE only returns pages to the freelist.
        """
        if not self.path.exists():
            raise MemoryError("Memory not found: there is no journal to compact.")
        if not expect:
            raise MemoryError(
                "Compaction needs the fingerprint from its preview. Nothing was deleted. "
                "Run the preview first."
            )
        if reason not in ("operator", "auto"):
            raise MemoryError("Unknown compaction reason; use operator or auto.")
        with self.connection() as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                plan, victims, owners, newest = self._journal_plan(db)
                if plan["fingerprint"] != expect:
                    raise MemoryError(
                        "The journal changed since the preview you confirmed (fingerprint "
                        "mismatch). Nothing was deleted; run the preview again."
                    )
                if victims:
                    # Persist the sequence floor BEFORE the delete, in the same
                    # transaction: an origin's newest row is exactly what the
                    # delete can remove, and `max(seq)` must not move backwards
                    # or a later allocation re-issues a number a peer holds.
                    for origin, seq in sorted(newest.items()):
                        self._note_seq(db, origin, seq)
                    db.executemany("DELETE FROM ops WHERE op_id=?", [(op,) for op in victims])
                    # An edge row is inert iff either endpoint is gone: the only
                    # reader (``_NOT_REPLACED_SQL``) INNER JOINs both ops, so
                    # deleting these cannot change a query result. They are also
                    # the second-largest object in the store, so they are pruned
                    # rather than left to rot.
                    db.execute(
                        "DELETE FROM causal_edges WHERE op_id NOT IN (SELECT op_id FROM ops) "
                        "OR parent NOT IN (SELECT op_id FROM ops)"
                    )
                    db.execute(
                        "INSERT INTO journal_prune VALUES (?,?,?,?,?)",
                        (
                            time.time(),
                            self._origin(db),
                            len(victims),
                            plan["dropped"]["payload_bytes"],
                            reason,
                        ),
                    )
                db.commit()
                if victims:
                    for owner in sorted(owners):
                        directory = self._session_directory(owner, db)
                        if directory is None:
                            continue
                        try:
                            self._export(db, owner, directory)
                        except (MemoryError, OSError) as exc:
                            raise MemoryError(
                                "The journal was compacted, but rewriting session "
                                f"{owner[:8]}'s portable export failed ({exc}). The store is "
                                "correct; that export still holds the dropped operations and "
                                "the next pass rewrites it."
                            ) from exc
                    db.commit()
            except BaseException:
                db.rollback()
                raise
            free_before = plan["storage"]["freelist_pages"]
        vacuumed = False
        if vacuum and (plan["ops"]["dropped"] or free_before):
            try:
                with self.connection() as db:
                    db.execute("VACUUM")
                vacuumed = True
            except sqlite3.OperationalError as exc:
                raise MemoryError(
                    "The journal was compacted, but the file could not be rebuilt (VACUUM: "
                    f"{exc}). The freed pages are already reusable, so writes are not "
                    "blocked; free disk space and run the pass again to shrink the file."
                ) from exc
        with self.connection() as db:
            pages, page_size, cap, free = self._page_budget(db)
        after = pages * page_size
        return {
            **plan,
            "action": "compact",
            "read_only": False,
            "applied": True,
            "vacuumed": vacuumed,
            "storage": {
                **plan["storage"],
                "bytes_after": after,
                "pages_after": pages,
                "freelist_pages": free,
                "reclaimed_bytes": max(0, plan["storage"]["bytes_before"] - after),
                "headroom_after": cap * page_size - after,
            },
            "confirmation": expect,
        }

    def move(
        self,
        targets: str | list[str],
        destination: str,
        *,
        expected_version: str | None = None,
        scope: str | None = None,
        destination_owner: str | None = None,
    ) -> dict[str, Any]:
        """Move one or more facts to ``destination`` atomically, preserving the fact.

        ``destination_owner`` sends a ``session`` move to a NAMED session instead of
        the caller's own — how ``lop memory triage`` returns a misrouted global fact
        to the session that wrote it. It is a human/CLI affordance only: the agent
        routes (``memory_tools``) never pass it, the store refuses it when this
        identity is bound to a session (an agent's store always is), and the named
        session's directory must exist so its portable log can be written.
        Ownership is otherwise unchanged: the source-scope checks below still use
        this identity.

        WHY this exists: a fact written to the wrong scope could previously only be
        forgotten (destroys it) or edited (scope is immutable). The global bank filled
        to its cap with work state while session scope sat empty, and an agent could
        not act on the advice to "use session scope instead".

        DESIGN CONSTRAINT: ``apply_ops`` refuses an entity whose ops change scope, so
        a move cannot rewrite an entity in place. It is represented as two ordinary
        ops that OLD PEERS ALREADY UNDERSTAND (no protocol bump): a ``put`` at the
        destination whose first revision PARENTS the source head, and a ``tombstone``
        at the source. The destination fact is byte-identical (text, created_at and every
        other timestamp — an automatic capture is the one exception, because a move is a
        deliberate act: its deadline goes and its author becomes the mover, D2),
        ``show`` reports ``moved_from`` from the cross-entity root parent, and the
        ordinary op stream replicates it. A new
        op kind was rejected deliberately: a peer running an older release would
        refuse the whole batch and then sit behind a permanent sequence gap.

        The source tombstone is destructive exactly like a forget — it ends that
        entity. A move therefore refuses a source that already has unmerged
        concurrent revisions, and ``apply_ops`` refuses a move tombstone that would
        destroy a revision the moving device never saw (the tombstone names the
        destination op as a second parent, which is how a peer tells it apart from a
        forget without a protocol change).

        All-or-nothing: every target is resolved and validated, the destination
        quota and the source's history caps are checked, before the single
        ``BEGIN IMMEDIATE`` transaction inserts any op; any failure before commit
        leaves the store untouched.
        """
        if isinstance(targets, str):
            targets = [targets]
        if not targets:
            raise MemoryError("A move needs at least one memory ID.")
        if len(targets) > 64:
            raise MemoryError("A move accepts at most 64 memories at once.")
        if destination not in SCOPES:
            raise MemoryError("Unknown move destination; use session, team, agent or global.")
        if destination_owner is None:
            dest_owner = self.identity.owner(destination)
        else:
            if destination != "session" or self.identity.session_id:
                # Only an unbound (CLI) identity may address another owner, and only
                # a session: a bound agent store must never write into a session
                # it does not own, and team/agent owners come from the registry.
                raise MemoryError(
                    "A named destination owner is a human `lop memory triage` move to a "
                    "session only."
                )
            dest_owner = safe_segment(destination_owner)
            if not self.is_session(dest_owner):
                raise MemoryError(
                    f"Session {dest_owner[:8]} is not a conversation on this device (no "
                    "transcript); its facts stay in place."
                )
        if expected_version is not None:
            safe_segment(expected_version)
        resolved: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for target in targets:
            if not isinstance(target, str) or not target.strip():
                raise MemoryError("Every move target must be an explicit memory ID.")
            source_scope, entity = self.resolve(target, scope)
            if (source_scope, entity) in seen:
                raise MemoryError(
                    f"{source_scope}/{entity} is listed twice; a move takes each fact once."
                )
            seen.add((source_scope, entity))
            if source_scope == destination:
                raise MemoryError(
                    f"{source_scope}/{entity} is already in {destination}; "
                    "moving it there would do nothing."
                )
            resolved.append((source_scope, entity))
        if expected_version is not None and len(resolved) != 1:
            raise MemoryError("A revision guards one fact; omit it when moving a batch.")
        if destination == "session" or any(source == "session" for source, _ in resolved):
            # A moved/opened session's portable log may hold rows the local index
            # has not rebuilt yet; moving against a stale index could miss a
            # conflict or resurrect a forgotten fact on the next import.
            self.import_session()
        if destination_owner is not None:
            # The commit below re-exports the named session's portable log FROM THE
            # INDEX. Rows that only exist in that log (written while the index was
            # elsewhere) would be overwritten, so fold the log in first, exactly as
            # that session would on its own next open.
            MemoryStore(
                self.root.parent,
                MemoryIdentity(dest_owner),
                self._session_directory(dest_owner),
                origin=self.origin,
            ).import_session()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            origin = self._origin(db)
            # Validate EVERY target before writing anything, so a refusal later in
            # the batch cannot leave an earlier move half-applied.
            prepared: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
            needed = 0
            legacy_large = 0
            batch_facts: set[str] = set()
            source_counts: dict[tuple[str, str], int] = {}
            for source_scope, entity in resolved:
                source_owner = self.identity.owner(source_scope)
                ops = self._ops(db, entity)
                if not ops or any(
                    op["scope"] != source_scope or op["owner_key"] != source_owner for op in ops
                ):
                    raise MemoryError("Memory not found in the authorized scope.")
                if any(op["kind"] == "tombstone" for op in ops):
                    raise MemoryError(
                        f"{source_scope}/{entity} was forgotten; it cannot be moved. Store it "
                        "again in the destination scope instead."
                    )
                heads = self._heads(ops)
                if len(heads) > 1:
                    # Concurrent sibling revisions are a decision a human has to
                    # make. Moving the newest and tombstoning the entity would
                    # silently discard the others, so refuse while it is ambiguous.
                    raise MemoryError(
                        f"{source_scope}/{entity} has {len(heads)} concurrent revisions; "
                        "resolve the conflict (edit with --resolve) before moving it."
                    )
                head = heads[0]
                if expected_version is not None and head["op_id"] != expected_version:
                    raise MemoryError(
                        "Memory changed concurrently. Read its current revision and retry."
                    )
                fact = dict(head["fact"])
                if fact["source"].get("author") == CAPTURE_AUTHOR:
                    # Moving a capture is a deliberate act (D2). TWO stamps are needed,
                    # and the author is the load-bearing one: every deliberateness
                    # predicate reads it (``unreviewed_capture``, the expiry sweep's
                    # ``source.session = owner`` clause, ``_evict``'s author filter), so
                    # nulling the deadline alone was only true while the fact sat
                    # outside its own session. A capture moved A -> global -> A matched
                    # ``unreviewed_capture`` again and the expiry sweep derived a legacy
                    # deadline from ``source_time``, so the round trip still expired
                    # (and a session delete still forgot it) — #3086 review r2, m1. The
                    # rewrite is the same one ``put`` performs on every deliberate
                    # revision; provenance is otherwise kept as-is.
                    fact["expires_at"] = None
                    fact["source"] = dict(
                        fact["source"], author=self.identity.agent_id or "anonymous"
                    )
                # A move must never be a route around the guards ``put`` enforces.
                # The strongest of them is scope-fit: work/lane/progress content is
                # refused in the global bank, and moving it there would defeat it.
                scope_fit(destination, fact)
                if fact["replaces"]:
                    # ``replaces`` is a same-scope lineage link; carrying it across
                    # scopes is refused by ``put``'s replacement check. Say so plainly
                    # rather than fail mid-transaction.
                    raise MemoryError(
                        f"{source_scope}/{entity} supersedes another fact in the same "
                        "scope, so a cross-scope move would break that link. Resolve the "
                        "supersession first (forget the superseded fact, or keep this "
                        "one in place)."
                    )
                duplicate = db.execute(
                    "SELECT entity_id FROM current WHERE scope=? AND owner=? "
                    "AND json_remove(fact,'$.created_at')=json_remove(?,'$.created_at') LIMIT 1",
                    (destination, dest_owner, _dump(fact)),
                ).fetchone()
                if duplicate:
                    raise MemoryError(
                        f"{source_scope}/{entity} already has an identical fact at "
                        f"{destination}/{duplicate[0]}; a move would silently merge them. "
                        "Resolve one of the two first."
                    )
                needed += fact_tokens(fact)
                if count_text_tokens(_dump(fact)) > LEGACY_ITEM_WIRE_TOKENS:
                    legacy_large += 1
                # Two byte-identical facts in one batch would create two identical
                # destination rows: ``put``'s idempotence would have refused the
                # second, and ``move`` bypasses ``put``, so refuse it here.
                signature = _dump(
                    {key: value for key, value in fact.items() if key != "created_at"}
                )
                if signature in batch_facts:
                    raise MemoryError(
                        "Two targets in this batch hold the same fact; moving both would "
                        "duplicate it at the destination. Keep one."
                    )
                batch_facts.add(signature)
                source_counts[(source_scope, source_owner)] = (
                    source_counts.get((source_scope, source_owner), 0) + 1
                )
                prepared.append((source_scope, entity, head, fact))
            cap = self.token_cap(destination)
            current_tokens = db.execute(
                "SELECT coalesce(sum(tokens),0) FROM current WHERE scope=? AND owner=?",
                (destination, dest_owner),
            ).fetchone()[0]
            if current_tokens + needed > cap:
                raise MemoryError(
                    f"Memory move refused: {destination} would exceed its {cap}-token cap "
                    f"(current {current_tokens} tokens, needs {needed} tokens, cap {cap}). "
                    "Consolidate the destination or move fewer facts; no fact was truncated "
                    "and nothing was changed."
                )
            destination_ops = db.execute(
                "SELECT count(*) FROM ops WHERE scope=? AND owner=?",
                (destination, dest_owner),
            ).fetchone()[0]
            if destination_ops + len(prepared) > MAX_OWNER_OPS:
                raise MemoryError(
                    f"Memory move refused: {destination} would exceed its operation history "
                    "cap. Consolidate or export the destination history first."
                )
            # The source gains one tombstone per moved fact. Refuse rather than push
            # a scope past the history caps: the next write there would then be
            # refused, and tombstones are never collected (review MINOR-5).
            for (source_scope, source_owner), count in source_counts.items():
                source_ops = db.execute(
                    "SELECT count(*) FROM ops WHERE scope=? AND owner=?",
                    (source_scope, source_owner),
                ).fetchone()[0]
                source_tombs = db.execute(
                    "SELECT count(*) FROM ops WHERE scope=? AND owner=? AND kind='tombstone'",
                    (source_scope, source_owner),
                ).fetchone()[0]
                if source_ops + count > MAX_OWNER_OPS or source_tombs + count > MAX_TOMBSTONES:
                    raise MemoryError(
                        f"Memory move refused: {source_scope} would exceed its operation/"
                        "tombstone history cap. Consolidate or export that history first; "
                        "nothing was changed."
                    )
            seq = self._next_seq(db, origin)
            last = db.execute("SELECT value FROM meta WHERE key='clock'").fetchone()
            clock = max(int(time.time() * 1000), int(last[0]) + 1 if last else 0)
            moved: list[dict[str, Any]] = []
            affected_sessions: set[str] = set()
            for source_scope, entity, head, fact in prepared:
                new_id = _id()
                operation = {
                    "v": 1,
                    "op_id": _id(),
                    "entity_id": new_id,
                    "origin_device": origin,
                    "seq": seq,
                    "hlc": [clock, 0, origin],
                    "parents": [head["op_id"]],
                    "kind": "put",
                    "scope": destination,
                    "owner_key": dest_owner,
                    "fact": fact,
                    "body_sha": hashlib.sha256(_dump(fact).encode()).hexdigest(),
                }
                validate_op(operation)
                db.execute(
                    "INSERT INTO ops VALUES (?,?,?,?,?,?,?,?)",
                    (
                        operation["op_id"],
                        new_id,
                        origin,
                        seq,
                        destination,
                        dest_owner,
                        "put",
                        _dump(operation),
                    ),
                )
                self._reindex(db, new_id)
                moved.append(
                    {
                        "from": f"{source_scope}/{entity}",
                        "to": f"{destination}/{new_id}",
                        "version": operation["op_id"],
                        "title": fact["title"],
                        "tokens": fact_tokens(fact),
                    }
                )
                seq += 1
                clock += 1
                tombstone = {
                    "v": 1,
                    "op_id": _id(),
                    "entity_id": entity,
                    "origin_device": origin,
                    "seq": seq,
                    "hlc": [clock, 0, origin],
                    "parents": [head["op_id"], operation["op_id"]],
                    "kind": "tombstone",
                    "scope": source_scope,
                    "owner_key": self.identity.owner(source_scope),
                    "fact": None,
                    "body_sha": head["body_sha"],
                }
                validate_op(tombstone)
                db.execute(
                    "INSERT INTO ops VALUES (?,?,?,?,?,?,?,?)",
                    (
                        tombstone["op_id"],
                        entity,
                        origin,
                        seq,
                        source_scope,
                        tombstone["owner_key"],
                        "tombstone",
                        _dump(tombstone),
                    ),
                )
                self._reindex(db, entity)
                seq += 1
                clock += 1
                if source_scope == "session":
                    affected_sessions.add(tombstone["owner_key"])
                if destination == "session":
                    affected_sessions.add(dest_owner)
            db.execute("INSERT OR REPLACE INTO meta VALUES ('clock',?)", (str(clock),))
            self._quota(db, destination, dest_owner, needed=needed)
            quota, warning = self._quota_notice(db, destination, dest_owner)
            # Move-out relief must reset the SOURCE's crossing state exactly like a
            # forget does, or a later recross into that scope warns nothing.
            for (source_scope, source_owner), _count in source_counts.items():
                self._quota_notice(db, source_scope, source_owner)
            # Mirror ``put``/``apply_ops``: a session's portable log is written
            # before the index commit, so a crash is repaired by lazy import.
            for owner in sorted(affected_sessions):
                directory = (
                    self.session_dir
                    if owner == self.identity.session_id
                    else self._session_directory(owner, db)
                )
                if directory is not None:
                    if directory.is_dir() or owner == self.identity.session_id:
                        self._export(db, owner, directory)
            db.commit()
        result: dict[str, Any] = {
            "action": "moved",
            "destination": destination,
            "moved": moved,
            "quota": quota,
        }
        if destination == "session" and legacy_large:
            result["compatibility"] = legacy_log_note(legacy_large)
        if warning:
            result["warning"] = warning
        return result

    #: Files that make a directory under ``sessions/`` a CONVERSATION: a transcript,
    #: plain or archived by retention compression. A bare directory (a subagent's
    #: memory namespace, or one a writer could name in ``source.session``) is not a
    #: session a human can open, so a named-owner move must not target it.
    SESSION_MARKERS = ("transcript.jsonl", "transcript.jsonl.zst", "transcript.jsonl.gz")

    def is_session(self, owner: str, db: sqlite3.Connection | None = None) -> bool:
        """Whether ``owner`` names a real conversation on this device."""
        directory = self._session_directory(owner, db)
        return directory is not None and any(
            (directory / name).is_file() for name in self.SESSION_MARKERS
        )

    def _session_directory(self, owner: str, db: sqlite3.Connection | None = None) -> Path | None:
        if owner == self.identity.session_id and self.session_dir:
            return self.session_dir
        root = self.root.parent / "sessions"
        row = None
        if db is not None:
            row = db.execute(
                "SELECT value FROM meta WHERE key=?", ("sessiondir:" + owner,)
            ).fetchone()
        elif self.path.exists():
            with self.connection() as reader:
                row = reader.execute(
                    "SELECT value FROM meta WHERE key=?", ("sessiondir:" + owner,)
                ).fetchone()
        candidate = root / (row[0] if row else owner)
        try:
            if candidate.resolve().is_relative_to(root.resolve()) and candidate.is_dir():
                return candidate
        except (OSError, RuntimeError):
            pass
        return None

    def _export(self, db: sqlite3.Connection, owner: str, directory: Path | None = None) -> None:
        directory = directory or self.session_dir
        assert directory is not None
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / SESSION_EXPORT_NAME
        if is_link(path):
            raise MemoryError("Portable memory must not be a symlink.")
        rows = db.execute(
            "SELECT data FROM ops WHERE scope='session' AND owner=? ORDER BY origin,seq", (owner,)
        ).fetchall()
        data = "".join(row[0] + "\n" for row in rows)
        encoded = data.encode("utf-8")
        if len(encoded) > 16 * 1024 * 1024:
            raise MemoryError("Session memory export cap reached; consolidate explicitly first.")
        # Unique 0600 staging, never O_TRUNC through an unexpected symlink. Like
        # network.store's staged writer this survives a PROCESS crash, not a
        # power cut (no directory fsync); the full old/new snapshot is the truth.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=".memory-session.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        db.execute(
            "INSERT OR REPLACE INTO meta VALUES (?,?)",
            ("exporthash:" + owner, hashlib.sha256(encoded).hexdigest()),
        )
        sessions = (self.root.parent / "sessions").resolve()
        if directory.resolve().is_relative_to(sessions):
            # Local control-plane address, never a fact or a wire payload. This
            # also finds subagent namespaces before their holder opens again.
            relative = directory.resolve().relative_to(sessions).as_posix()
            db.execute(
                "INSERT OR REPLACE INTO meta VALUES (?,?)", ("sessiondir:" + owner, relative)
            )

    def apply_ops(
        self,
        batch: list[dict[str, Any]],
        *,
        origins: set[str] | None = None,
        contiguous: bool = True,
        portable: bool = False,
        promote: bool = False,
    ) -> int:
        """Atomic idempotent merge. Authenticate origins before calling from mesh.

        A redacted put is legal ONLY beside an irreversible tombstone for its
        entity. Keeping its op/hash preserves causal/vector identity without
        reintroducing the forgotten content in export or later replication.
        """
        row_cap = MAX_OWNER_OPS if portable else 256
        byte_cap = 16 * 1024 * 1024 if portable else MAX_BATCH_BYTES
        if (
            not isinstance(batch, list)
            or len(batch) > row_cap
            or len(_dump(batch).encode()) > byte_cap
        ):
            raise MemoryError("Memory batch exceeds 256 operations/256 KiB.")
        tombs = {
            op.get("entity_id")
            for op in batch
            if isinstance(op, dict) and op.get("kind") == "tombstone"
        }
        for op in batch:
            validate_op(op, allow_redacted=True)
            if origins is not None and op["origin_device"] not in origins:
                raise MemoryError("Memory origin is not an active trusted network member.")
        if not batch:
            return 0
        if not portable:
            # A remote op may arrive before a moved session is opened. Index
            # its complete portable truth before exporting the merged namespace.
            for owner in {op["owner_key"] for op in batch if op["scope"] == "session"}:
                directory = self._session_directory(owner)
                if directory and (directory / SESSION_EXPORT_NAME).exists():
                    MemoryStore(self.root.parent, MemoryIdentity(owner), directory).import_session()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if promote:
                origin = self._origin(db)
                clock_row = db.execute("SELECT value FROM meta WHERE key='clock'").fetchone()
                clock = max(int(time.time() * 1000), int(clock_row[0]) if clock_row else 0)
                prefix = self.identity.session_id + "|"

                def remap(value: str) -> str:
                    return hashlib.sha256((prefix + value).encode()).hexdigest()

                promoted = []
                for operation in batch:
                    mapped_id = remap(operation["op_id"])
                    existing = db.execute(
                        "SELECT data FROM ops WHERE op_id=?", (mapped_id,)
                    ).fetchone()
                    if existing:
                        promoted.append(json.loads(existing[0]))
                        continue
                    parents = [remap(parent) for parent in operation["parents"]] + [
                        operation["op_id"]
                    ]
                    if len(parents) > 16:
                        raise MemoryError("Promotion parent cap reached; no history was discarded.")
                    fact = operation["fact"]
                    if fact and fact["replaces"]:
                        fact = dict(fact, replaces=remap(fact["replaces"]))
                    seq = self._next_seq(db, origin)
                    clock += 1
                    rewritten = dict(
                        operation,
                        op_id=mapped_id,
                        entity_id=remap(operation["entity_id"]),
                        owner_key=self.identity.session_id,
                        origin_device=origin,
                        seq=seq,
                        hlc=[clock, 0, origin],
                        parents=parents,
                        fact=fact,
                        body_sha=(
                            hashlib.sha256(_dump(fact).encode()).hexdigest()
                            if fact
                            else operation["body_sha"]
                        ),
                    )
                    validate_op(rewritten, allow_redacted=True)
                    promoted.append(rewritten)
                batch = promoted
                tombs = {op["entity_id"] for op in batch if op["kind"] == "tombstone"}
            changed: set[str] = set()
            filled_gap = False
            dropped = 0
            echo_batch = _EchoBatch.of(batch)
            now = time.time()
            owners: set[tuple[str, str]] = (
                {("session", self.identity.session_id)} if portable else set()
            )
            growing = set(owners)
            for op in sorted(batch, key=lambda x: (x["origin_device"], x["seq"])):
                entity = op["entity_id"]
                old_ops = self._ops(db, entity)
                if any(
                    x["scope"] != op["scope"] or x["owner_key"] != op["owner_key"] for x in old_ops
                ):
                    raise MemoryError("Memory entity scope/owner is immutable.")
                dead = entity in tombs or any(x["kind"] == "tombstone" for x in old_ops)
                if op["kind"] == "put" and op["fact"] is None and not dead:
                    raise MemoryError("Redacted memory put requires its tombstone.")
                old = db.execute("SELECT data FROM ops WHERE op_id=?", (op["op_id"],)).fetchone()
                if old:
                    previous = json.loads(old[0])
                    if dead:
                        previous["fact"] = None
                        comparison = dict(op, fact=None)
                    else:
                        comparison = op
                    if previous != comparison:
                        raise MemoryError(
                            "Memory operation identity cannot be reused with different content."
                        )
                    continue
                if op["kind"] == "tombstone":
                    # A move's tombstone must not erase a revision the mover never
                    # saw; a forget's own guarantee is untouched (see the helper).
                    conflict = self._move_tombstone_conflict(db, op, old_ops)
                    if conflict:
                        raise MemoryError(conflict)
                echo = self._compacted_echo(db, op, old_ops, echo_batch)
                expired_drop = not echo and self._expired_capture_echo(db, op, echo_batch, now)
                skip_op = echo or expired_drop
                if contiguous:
                    seq = self._seq_high_water(db, op["origin_device"]) + 1
                    # A dropped echo (or already-expired capture) at or below the floor
                    # is a re-send of history this store already accounted for:
                    # idempotent, like the held-op dedup above, never a gap.
                    if op["seq"] != seq and not (skip_op and op["seq"] < seq):
                        raise MemoryError("Memory sequence gap; refresh peer state and retry.")
                if skip_op:
                    # Accepted, not stored: the seq is still evidence of the origin's
                    # counter, so the floor moves exactly as for an insert and the next
                    # contiguous arrival from this origin is not refused as a gap. No
                    # `filled_gap`: nothing below a peer's cursor was added, so bumping
                    # `stream-generation` would only make every peer resend everything.
                    dropped += 1
                    self._note_seq(db, op["origin_device"], op["seq"])
                    continue
                if len(old_ops) >= MAX_REVISIONS and op["kind"] != "tombstone":
                    raise MemoryError("Memory revision cap reached; no conflicts discarded.")
                previous_max = self._seq_high_water(db, op["origin_device"])
                filled_gap |= op["seq"] < previous_max
                stored = dict(op, fact=None) if dead and op["kind"] == "put" else op
                try:
                    db.execute(
                        "INSERT INTO ops VALUES (?,?,?,?,?,?,?,?)",
                        (
                            op["op_id"],
                            entity,
                            op["origin_device"],
                            op["seq"],
                            op["scope"],
                            op["owner_key"],
                            op["kind"],
                            _dump(stored),
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise MemoryError("Memory origin sequence reused; refresh peer state.") from exc
                changed.add(entity)
                # A received op is evidence of its origin's counter: persist it, so a
                # later compaction that deletes this row cannot let the next
                # contiguous arrival be refused as a gap (or, on the local origin,
                # let an allocation reuse this number).
                self._note_seq(db, op["origin_device"], op["seq"])
                owners.add((op["scope"], op["owner_key"]))
                if op["kind"] != "tombstone":
                    growing.add((op["scope"], op["owner_key"]))
            if filled_gap:
                previous = db.execute(
                    "SELECT value FROM meta WHERE key='stream-generation'"
                ).fetchone()
                db.execute(
                    "INSERT OR REPLACE INTO meta VALUES ('stream-generation',?)",
                    (str(int(previous[0]) + 1 if previous else 1),),
                )
            if changed:
                clock = max(op["hlc"][0] for op in batch)
                last = db.execute("SELECT value FROM meta WHERE key='clock'").fetchone()
                db.execute(
                    "INSERT OR REPLACE INTO meta VALUES ('clock',?)",
                    (str(max(clock, int(last[0]) if last else 0)),),
                )
            for entity in changed:
                self._reindex(db, entity)
            for scope, owner in owners:
                # A batch of only tombstones is a forget replicating from a peer; refusing
                # it at the op cap would leave the body alive here (see _quota). Replicated
                # peer sync (``origins is not None``) skips token-cap enforcement so peers
                # converge instead of deadlocking when both are near cap.
                self._quota(
                    db,
                    scope,
                    owner,
                    relief=(scope, owner) not in growing,
                    enforce_tokens=origins is None,
                )
                if scope == "session":
                    directory = self._session_directory(owner, db)
                    if directory and directory.is_dir():
                        self._export(db, owner, directory)
            db.commit()
            if dropped:
                # Counts only: op ids/entities are local identifiers with no place in a log.
                logger.info("memory apply_ops dropped_compacted=%d of %d", dropped, len(batch))
            if tombs:
                db.execute("INSERT INTO recall(recall) VALUES ('optimize')")
                db.commit()
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return len(changed)

    def _compacted_echo(
        self,
        db: sqlite3.Connection,
        op: dict[str, Any],
        old_ops: list[dict[str, Any]],
        batch: _EchoBatch,
    ) -> bool:
        """Whether ``op`` (absent here) is a put compaction removed and must not re-admit.

        WHY: ``apply_ops`` dedups by op id alone, so an op :meth:`compact` deleted
        looks NEW the next time a peer that still holds it pushes it. Measured on
        the 10-24 compaction: one peer re-sent 22,551 of the 25,192 dropped ops
        within ~100 minutes (22,403 redacted puts under tombstones, 148 superseded
        revisions), undoing the pass and bumping ``stream-generation`` per batch.

        THE RULE: a put for an entity with a STORED tombstone. ``_reindex`` returns
        before writing ``current`` for a tombstoned entity, ``show`` and
        ``_move_tombstone_conflict`` return early for one, so the put is unreachable
        by every reader of ITS entity. A tombstone that is only in this batch does
        not count: ``_move_tombstone_conflict`` would then judge that tombstone
        against a head set missing the put, and could let a move erase a sibling it
        should have refused.

        WHAT THIS GUARANTEES, and no more: the drop changes nothing any reader sees
        now or after any later op, so two stores that exchange ops converge exactly
        as they did without the filter. It is NOT "equivalent to admit-then-compact":
        compaction may delete what a LATER op still needs; ingress must not. So the
        put is still admitted when it may be one half of a cross-entity edge — the
        only way a reader outside the dead entity resolves it by op id:

        * a parent this store cannot resolve to the same entity, stored or in this
          batch. The put is redacted, so ``replaces`` is unreadable; an unknown parent
          may be the head of a LIVE fact this forgotten put replaced, and
          ``_NOT_REPLACED_SQL`` stops hiding that fact if the child row is missing
          when its head arrives later. Measured on the incident echo: 1,288 of
          22,403 dead puts arrive with an unresolvable parent (all same-entity
          revisions compaction removed), so this costs ~6% of the saving.
        * a stored or in-batch child in another entity, or a known parent in one.
        * a parent of a stored move-shaped tombstone (one naming a parent outside
          this entity): a move's destination put may still arrive, and
          ``show().moved_from`` reads the source head through that edge.

        WHY SUPERSEDED REVISIONS OF LIVE ENTITIES ARE DELIBERATELY NOT DROPPED (the
        other 148 of the echo; review round 1 on PR #3058, M1 and M2). A revision
        with a stored descendant is unreadable today, but two readers resolve a
        revision by op id when a LATER op names it: ``_NOT_REPLACED_SQL`` joins the
        parent row of a ``replaces`` edge, and ``_move_tombstone_conflict`` counts a
        move tombstone's same-entity parents as "covered". Dropping the revision
        makes a later replacement fail to hide its target, and lets a later move
        erase a correction the mover never saw — on this peer only, permanently.
        Re-adding that rule needs a persisted ``(op_id -> entity_id)`` ledger of
        dropped revisions (and ideally of compaction victims), consulted by BOTH
        readers so a dropped parent resolves as covered/replaced rather than
        unknown. Without it, do not drop a put of a live entity here.

        Cost: one stored-entity read the caller already did, at most two indexed
        lookups, and the entity's stored ops — never a store-wide walk.
        """
        if op["kind"] != "put" or not any(x["kind"] == "tombstone" for x in old_ops):
            return False
        entity, op_id = op["entity_id"], op["op_id"]
        own = {existing["op_id"] for existing in old_ops} | {
            other["op_id"] for other in batch.arriving[entity]
        }
        if any(parent not in own for parent in op["parents"]):
            return False
        if any(child_entity != entity for child_entity in batch.children.get(op_id, ())):
            return False
        if db.execute(
            "SELECT 1 FROM causal_edges e JOIN ops c ON c.op_id=e.op_id "
            "WHERE e.parent=? AND c.entity_id<>? LIMIT 1",
            (op_id, entity),
        ).fetchone():
            return False
        for tomb in old_ops:
            if (
                tomb["kind"] == "tombstone"
                and op_id in tomb["parents"]
                and any(parent not in own and parent != op_id for parent in tomb["parents"])
            ):
                return False
        return True

    @staticmethod
    def _expired_capture_echo(
        db: sqlite3.Connection,
        op: dict[str, Any],
        batch: _EchoBatch,
        now: float,
    ) -> bool:
        """Whether an arriving put is an already-expired unreviewed capture to drop on ingress.

        Zero-resurrection guarantee for 30-day capture-tombstone GC: because
        ``TOMBSTONE_GC_AGE_S`` (30d) > ``CAPTURE_TTL_S`` (14d), any late-arriving
        unreviewed capture put from an offline peer whose tombstone was GC'd is
        guaranteed past its deadline and dropped here while advancing ``_note_seq``.
        Cross-entity parents (e.g. a move source) stay admitted so edges hold.
        """
        if op["kind"] != "put" or op["scope"] != "session" or op["fact"] is None:
            return False
        fact = op["fact"]
        if not unreviewed_capture(fact, op["owner_key"]):
            return False
        from local_operator.memory_maintenance import CAPTURE_TTL_S

        deadline = fact.get("expires_at")
        if deadline is None:
            base = fact.get("source_time")
            if base is None:
                base = fact.get("created_at")
            if base is not None:
                deadline = base + CAPTURE_TTL_S
        if deadline is None or deadline > now:
            return False
        entity, op_id = op["entity_id"], op["op_id"]
        if any(child_entity != entity for child_entity in batch.children.get(op_id, ())):
            return False
        if db.execute(
            "SELECT 1 FROM causal_edges e JOIN ops c ON c.op_id=e.op_id "
            "WHERE e.parent=? AND c.entity_id<>? LIMIT 1",
            (op_id, entity),
        ).fetchone():
            return False
        return True

    def import_session(self) -> None:
        if not self.session_dir or not self.identity.session_id:
            return
        path = self.session_dir / SESSION_EXPORT_NAME
        if not path.exists():
            return
        if is_link(path) or not path.is_file():
            raise MemoryError("Portable memory must be a regular file, not a symlink.")
        with path.open("rb") as stream:
            data = stream.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise MemoryError("Portable session memory exceeds its 16 MiB cap.")
        digest = hashlib.sha256(data).hexdigest()
        key = "exporthash:" + self.identity.session_id
        if self.path.exists():
            with self.connection() as db:
                known = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
                if known and known[0] == digest:
                    return
        ops = []
        owners = set()
        for line in data.decode("utf-8").splitlines():
            op = json.loads(line)
            validate_op(op, allow_redacted=True)
            if op["scope"] != "session":
                raise MemoryError("Session memory export contains a non-session operation.")
            owners.add(op["owner_key"])
            ops.append(op)
        if len(owners) > 1:
            raise MemoryError("Portable memory must belong to one session owner.")
        if not ops:
            return
        # Never commit/export a partial batch over the full truth file: a crash
        # between chunks would lose its remaining rows. One bounded portable
        # transaction also re-keys a promotion under this device's REAL origin,
        # then atomically exports canonical rows before the SQLite index commits.
        self.apply_ops(
            ops,
            contiguous=False,
            portable=True,
            promote=next(iter(owners)) != self.identity.session_id,
        )

    def _where(self, scope: str | None) -> tuple[str, list[str]]:
        pairs = [(scope, self.identity.owner(scope))] if scope else self.identity.scopes()
        return "(" + " OR ".join("(scope=? AND owner=?)" for _ in pairs) + ")", [
            v for pair in pairs for v in pair
        ]

    def resolve(self, target: str, scope: str | None = None) -> tuple[str, str]:
        """Map what a human copied (``scope/id``, a bare id or a unique prefix) to (scope, id).

        list/search print ``scope/id``, so every command must accept that form (design
        and UX round 1: D1/U2). Only AUTHORIZED owners are consulted, so a prefix can
        never reveal another session's or team's facts. A prefix needs >= 8 characters:
        shorter ones match too much to be a deliberate reference.
        """
        if not isinstance(target, str) or not target:
            raise MemoryError("An explicit memory ID is required.")
        if "/" in target:
            named, _, target = target.partition("/")
            if named not in SCOPES:
                raise MemoryError("Memory references look like SCOPE/ID, e.g. global/01a1…")
            if scope not in (None, named):
                raise MemoryError("The reference's scope differs from --scope.")
            scope = named
        safe_segment(target)
        if not self.path.exists():
            raise MemoryError("Memory not found in the authorized scope.")
        where, values = self._where(scope)
        with self.connection() as db:
            for table in ("current", "ops"):
                exact = db.execute(
                    f"SELECT DISTINCT scope FROM {table} WHERE {where} AND entity_id=?",
                    [*values, target],
                ).fetchall()
                if exact:
                    return exact[0][0], target
            if len(target) < 8:
                raise MemoryError("Memory not found in the authorized scope.")
            rows = db.execute(
                f"SELECT DISTINCT entity_id,scope FROM current WHERE {where} "
                "AND substr(entity_id,1,?)=? LIMIT 4",
                [*values, len(target), target],
            ).fetchall()
        if len(rows) > 1:
            # The query is capped, so a full page means "at least this many" — a
            # bare count would understate an ambiguity the caller must widen.
            count = "at least 4" if len(rows) == 4 else str(len(rows))
            raise MemoryError(
                f"'{target}' matches {count} memories; type more of the ID "
                "(or use the full SCOPE/ID shown by list)."
            )
        if not rows:
            raise MemoryError("Memory not found in the authorized scope.")
        return rows[0][1], rows[0][0]

    def related(self, scope: str, entity: str) -> list[dict[str, Any]]:
        owner = self.identity.owner(scope)
        self.show(scope, entity)
        with self.connection() as db:
            rows = db.execute(
                "SELECT DISTINCT c.entity_id,c.op_id,c.fact FROM associations a "
                "JOIN associations b ON a.locator=b.locator "
                "AND a.scope=b.scope AND a.owner=b.owner "
                "JOIN current c ON c.entity_id=b.entity "
                "WHERE a.entity=? AND a.scope=? AND a.owner=? AND b.entity<>? "
                "ORDER BY json_extract(c.fact,'$.created_at') DESC,c.entity_id DESC LIMIT 3",
                (entity, scope, owner, entity),
            ).fetchall()
            return [
                {
                    "id": row[0],
                    "version": row[1],
                    "title": json.loads(row[2])["title"],
                    "scope": scope,
                    "untrusted": True,
                }
                for row in rows
            ]

    def show(self, scope: str, entity: str, *, version: str | None = None) -> dict[str, Any]:
        owner = self.identity.owner(scope)
        safe_segment(entity)
        if not self.path.exists():
            raise MemoryError("Memory not found in the authorized scope.")
        with self.connection() as db:
            ops = self._ops(db, entity)
            if not ops or any(op["scope"] != scope or op["owner_key"] != owner for op in ops):
                raise MemoryError("Memory not found in the authorized scope.")
            tombs = [op for op in ops if op["kind"] == "tombstone"]
            heads = self._heads(tombs or ops)
            if version:
                safe_segment(version)
                selected = [op for op in ops if op["op_id"] == version]
                if not selected or tombs:
                    raise MemoryError("Revision unavailable or forgotten in this scope.")
                heads = selected + [op for op in heads if op["op_id"] != version]
            return {
                "id": entity,
                "version": heads[0]["op_id"],
                "scope": scope,
                "owner": owner,
                "status": "forgotten" if tombs else heads[0]["fact"]["status"],
                "fact": None if tombs else heads[0]["fact"],
                "conflicts": (
                    []
                    if tombs
                    else [
                        {
                            "version": op["op_id"],
                            "title": op["fact"]["title"],
                            "status": op["fact"]["status"],
                            # Origin + wall time (HLC ms) let a human decide which
                            # sibling to keep; the revision is what edit/forget need.
                            "origin": op["origin_device"],
                            "at": op["hlc"][0] / 1000.0,
                        }
                        for op in heads[1:4]
                    ]
                ),
                "revisions": len(ops),
                "moved_from": None if tombs else self._moved_from(db, entity, ops),
                "untrusted": True,
            }

    def _moved_from(
        self, db: sqlite3.Connection, entity: str, ops: list[dict[str, Any]]
    ) -> dict[str, str] | None:
        """The source of a moved fact, from the cross-entity parent ``move`` writes.

        Derived from the entity's ROOT revision, not its head: an ordinary
        correction parents only the same entity, so after the first edit the head
        no longer names the move and the receipt's promise would silently vanish.
        An ordinary creation has no parents, and a ``replaces`` creation's parent
        is a supersession link (not a move), so this cannot mislabel either.
        """
        revisions = [op for op in ops if op["kind"] == "put"]
        ids = {op["op_id"] for op in revisions}
        # A root revision has no SAME-ENTITY parent; a correction does.
        roots = sorted(
            (op for op in revisions if not any(parent in ids for parent in op["parents"])),
            key=lambda op: (op["hlc"], op["op_id"]),
        )
        if not roots:
            return None
        root_fact = roots[0]["fact"] or {}
        replaced = root_fact.get("replaces") or ""
        for parent in roots[0]["parents"]:
            row = db.execute("SELECT scope,entity_id FROM ops WHERE op_id=?", (parent,)).fetchone()
            if row and row[1] != entity and row[1] != replaced:
                return {"scope": row[0], "id": row[1]}
        return None

    def _move_tombstone_conflict(
        self,
        db: sqlite3.Connection,
        op: dict[str, Any],
        old_ops: list[dict[str, Any]],
    ) -> str | None:
        """Refuse a MOVE's source tombstone when it would erase an unseen revision.

        ``move`` names its destination ``put`` as a second parent of the source
        tombstone; a forget tombstone's parents are all same-entity revisions. That
        is the protocol-safe marker: an old peer still reads the op as an ordinary
        tombstone, while a peer that holds a concurrent correction can refuse
        instead of redacting it. A move is advertised as a relocation, so losing an
        edit the mover never saw is not a documented forget.

        The destination op may be absent here when this peer's ``network.memory.scopes``
        filters out the destination scope; the second, unresolvable parent still
        identifies the op as move-shaped, and coverage comes from the same-entity
        parents the mover DID send — an unseen sibling is exactly a local head that
        is not among them.

        Deliberately returns a refusal only for that marker: a real forget must
        still replicate and redact unconditionally (a tombstone is the only way to
        remove a sensitive body). An entity already tombstoned locally is allowed
        through — there is no live revision left to protect.
        """
        if any(existing["kind"] == "tombstone" for existing in old_ops):
            return None
        local = {existing["op_id"] for existing in old_ops}
        covered = {parent for parent in op["parents"] if parent in local}
        unresolved = [parent for parent in op["parents"] if parent not in local]
        if not unresolved:
            return None  # an ordinary forget: every parent is a local revision
        move = False
        for parent in unresolved:
            row = db.execute("SELECT data FROM ops WHERE op_id=?", (parent,)).fetchone()
            if not row:
                continue
            foreign = json.loads(row[0])
            if foreign["entity_id"] != op["entity_id"] and foreign["kind"] == "put":
                move = True
        if not move and len(op["parents"]) > 1 and covered:
            # The destination scope was filtered out of this peer's sync config, so
            # the destination op never arrived. A forget's parents are ALL local by
            # construction; a second, unresolvable parent is move-shaped.
            move = True
        if not move:
            return None
        unseen = [head for head in self._heads(old_ops) if head["op_id"] not in covered]
        if not unseen:
            return None
        return (
            "Memory move refused: a move from another device would replace a revision "
            "this device holds but the moving device never saw. Read that revision and "
            "keep anything it adds (or forget the source fact). Memory sync retries "
            "automatically after about 30 minutes; restarting this device picks the retry up "
            "sooner."
        )

    def inventory(
        self, scope: str | None = None, *, limit: int = 20, cursor: str | None = None
    ) -> dict[str, Any]:
        where, values = self._where(scope)
        if cursor:
            safe_segment(cursor)
        if not 1 <= limit <= 50:
            raise MemoryError("Inventory limit must be 1–50.")
        if not self.path.exists():
            return {
                "items": [],
                "help": INVENTORY_HELP,
                "available_scopes": [name for name, _ in self.identity.scopes()],
                "active_tokens": 0,
                "ops": 0,
                "quotas": [],
                "storage_bytes": 0,
                "storage_cap_bytes": (MAX_DB_BYTES // CAP_PAGE_SIZE) * CAP_PAGE_SIZE,
                "storage_percent": 0.0,
                "storage_free_bytes": 0,
                "storage_full": False,
                "database_path": str(self.path),
                "limits": {
                    "global_tokens": GLOBAL_TOKENS,
                    "owner_tokens": OWNER_TOKENS,
                    "item_tokens": ITEM_TOKENS,
                },
            }
        with self.connection() as db:
            page_where = where + (" AND entity_id<?" if cursor else "")
            page_values = [*values, cursor] if cursor else values
            rows = db.execute(
                f"SELECT entity_id,scope,op_id,fact FROM current WHERE {page_where} "
                "ORDER BY entity_id DESC LIMIT ?",
                [*page_values, limit],
            ).fetchall()
            usage = db.execute(
                f"SELECT coalesce(sum(tokens),0) FROM current WHERE {where}", values
            ).fetchone()[0]
            count = db.execute(f"SELECT count(*) FROM ops WHERE {where}", values).fetchone()[0]
            pairs = [(scope, self.identity.owner(scope))] if scope else self.identity.scopes()
            quotas = []
            for name, owner in pairs:
                used = db.execute(
                    "SELECT coalesce(sum(tokens),0) FROM current WHERE scope=? AND owner=?",
                    (name, owner),
                ).fetchone()[0]
                cap = self.token_cap(name)
                quotas.append(
                    {
                        "scope": name,
                        "owner": owner,
                        "used_tokens": used,
                        "cap_tokens": cap,
                        "percent": round(100.0 * used / cap, 1) if cap else 0.0,
                        "headroom_tokens": cap - used,
                    }
                )
            return {
                "items": [
                    {
                        "id": row[0],
                        "scope": row[1],
                        "version": row[2],
                        "title": json.loads(row[3])["title"],
                        "status": json.loads(row[3])["status"],
                        "origin": origin_label(json.loads(row[3])),
                    }
                    for row in rows
                ],
                "active_tokens": usage,
                "ops": count,
                "quotas": quotas,
                "next_cursor": rows[-1][0] if len(rows) == limit else None,
                **self._storage_view(db),
                "limits": {
                    "global_tokens": GLOBAL_TOKENS,
                    "owner_tokens": OWNER_TOKENS,
                    "item_tokens": ITEM_TOKENS,
                    "owner_ops": MAX_OWNER_OPS,
                    "revisions": MAX_REVISIONS,
                    "storage_bytes": MAX_DB_BYTES,
                },
                "help": INVENTORY_HELP,
                "available_scopes": [name for name, _ in self.identity.scopes()],
            }

    def scan(self, scope: str | None = None) -> list[dict[str, Any]]:
        """Every current fact in the authorised scope(s), flattened for a preview.

        WHY not ``search()``: a maintenance preview must see the WHOLE scope —
        including facts the FTS ranker would not return together and rows whose
        status is candidate/disputed/expired, which are precisely the ones a
        cleanup is asked to retire. Read-only by construction: it checks for the
        file before ``connection()`` (which would create an empty store) and runs
        one SELECT, so ``consolidate`` can promise it changed nothing.
        """
        where, values = self._where(scope)
        if not self.path.exists():
            return []
        with self.connection() as db:
            rows = db.execute(
                f"SELECT entity_id,scope,op_id,fact,tokens FROM current WHERE {where} "
                "ORDER BY entity_id DESC",
                values,
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            fact = json.loads(row[3])
            items.append(
                {
                    "id": row[0],
                    "scope": row[1],
                    "version": row[2],
                    "title": fact["title"],
                    "body": fact["body"],
                    "tags": fact["tags"],
                    "status": fact["status"],
                    "created_at": fact["created_at"],
                    "verified_at": fact["verified_at"],
                    "tokens": row[4],
                }
            )
        return items

    def select(
        self,
        scope: str,
        *,
        older_than: float | None = None,
        unverified: bool = False,
        tags: list[str] | None = None,
        title_matches: str | None = None,
        body_matches: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Predicate selection over one scope for a bulk-forget preview.

        Composable: predicate KINDS are ANDed, repeated ``tags`` are ANY-of.
        Regexes are case-insensitive and length-capped; a group repeated around an
        unbounded repeat (``(a+)+``) is refused before compilation because Python's
        ``re`` has no timeout and that shape backtracks exponentially. The check is
        a lexical heuristic, not a proof (see ``_nested_unbounded_repeat``), so the
        contract is "recognised catastrophic shapes are refused", never "every
        accepted pattern is bounded". Read-only: the caller prints the result and
        hands the returned ``(id, version)`` pairs to :meth:`forget_many`, which
        re-checks every revision at commit time.
        """
        patterns: dict[str, re.Pattern[str]] = {}
        for name, value in (("title", title_matches), ("body", body_matches)):
            if value:
                if len(value) > 500:
                    raise MemoryError(f"--{name}-matches is limited to 500 characters.")
                if _nested_unbounded_repeat(value):
                    raise MemoryError(
                        f"--{name}-matches repeats a group that itself contains an "
                        "unbounded repeat (for example '(a+)+'); that shape can backtrack "
                        "exponentially, so it is refused rather than run. Rewrite it "
                        "without nesting repetitions."
                    )
                try:
                    patterns[name] = re.compile(value, re.IGNORECASE)
                except re.error:
                    # Never echo the pattern: a half-typed value may be a secret.
                    raise MemoryError(
                        f"--{name}-matches is not a valid regular expression."
                    ) from None
        current = time.time() if now is None else now
        cutoff = None
        if older_than is not None:
            if older_than <= 0:
                raise MemoryError("--older-than needs a positive duration.")
            cutoff = current - older_than
        wanted = {tag.lower() for tag in (tags or [])}
        rows = self.scan(scope)
        matched: list[dict[str, Any]] = []
        for row in rows:
            created = row["created_at"]
            # A fact with no retention timestamp cannot be shown to be old; a
            # time filter must not quietly treat it as ancient.
            if cutoff is not None and not (isinstance(created, (int, float)) and created <= cutoff):
                continue
            if unverified and row["verified_at"] is not None:
                continue
            if wanted and not wanted & {tag.lower() for tag in row["tags"]}:
                continue
            if "title" in patterns and not patterns["title"].search(row["title"]):
                continue
            if "body" in patterns and not patterns["body"].search(row["body"]):
                continue
            matched.append(row)
        return {
            "scope": scope,
            "items": matched,
            "total": len(rows),
            "tokens": sum(row["tokens"] for row in matched),
            "total_tokens": sum(row["tokens"] for row in rows),
        }

    def tagged(self, tag: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Current facts carrying ``tag``, NEWEST CREATED first, bounded by ``limit``.

        A read pure and simple: no write, no index, no second store. It exists
        because recall ranks by relevance, which is the wrong order for a caller
        that wants the most recent decisions, and because ``scan`` has no date
        order at all.

        **EXPLICIT replacement is honoured; content-based supersession is not.**
        A fact replaced through the documented ``replaces`` edge is hidden,
        exactly as :meth:`search` hides it — both use
        :data:`_NOT_REPLACED_SQL`, so the two readers cannot develop two
        definitions of "replaced". What the store does NOT do is DERIVE that
        two facts say the same thing: content is never compared, so a
        contradicted decision with no explicit edge may still appear. Callers
        must label the rest "most recently written", never "in force".

        Also excluded, because the store already treats them as settled: a past
        ``expires_at``, a stored ``expired`` status, and a stored
        ``superseded`` status. That is status the store was TOLD, not an
        inference about content.
        """
        if not isinstance(tag, str) or not tag or len(tag) > 64:
            raise MemoryError("A memory tag is a short non-empty string.")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise MemoryError("Tagged reads accept 1-100 results.")
        if not self.path.exists():
            return []
        where, values = self._where(None)
        with self.connection() as db:
            rows = db.execute(
                f"SELECT c.entity_id,c.scope,c.fact FROM current c WHERE {where} "
                "AND EXISTS (SELECT 1 FROM json_each(json_extract(c.fact,'$.tags')) "
                "AS tag_row WHERE tag_row.value=?) "
                f"AND {_NOT_REPLACED_SQL} "
                "AND (json_extract(c.fact,'$.expires_at') IS NULL "
                "OR json_extract(c.fact,'$.expires_at')>?) "
                "AND json_extract(c.fact,'$.status') NOT IN ('expired','superseded') "
                "ORDER BY json_extract(c.fact,'$.created_at') DESC, c.entity_id DESC "
                "LIMIT ?",
                [*values, tag, time.time(), limit],
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            fact = json.loads(row[2])
            out.append(
                {
                    "id": row[0],
                    "scope": row[1],
                    "body": fact.get("body", ""),
                    "tags": list(fact.get("tags") or ()),
                    "created_at": fact.get("created_at"),
                    "status": fact.get("status"),
                }
            )
        return out

    def search(
        self,
        query: str,
        scope: str | None = None,
        *,
        tokens: int = RECALL_TOKENS,
        limit: int = 10,
        suggest: bool = False,
    ) -> list[dict[str, Any]]:
        # ``guard`` is the free-text STORE guard: its own message asks for the value to
        # be kept as a secret NAME. A recall query is a READ and may legitimately BE a
        # minted structural reference (see structural_reference), so running the store
        # guard over it refused a benign identifier lookup with store-oriented advice.
        # Prose takes the guard below, exactly as before. Nothing is weakened off this
        # call site: search() persists nothing, and the journal/provider-payload copy of
        # the same arguments is guarded independently by memory_privacy.retained_arguments,
        # which fails closed — an admitted query spelling is still never retained.
        if not structural_reference(query):
            guard(query)
        if (
            not isinstance(query, str)
            or len(query) > 2048
            or type(tokens) is not int
            or not 1 <= tokens <= RECALL_HARD_TOKENS
            or not 1 <= limit <= 20
        ):
            raise MemoryError(
                f"Search accepts ≤2048 characters, 1–20 results and 1–{RECALL_HARD_TOKENS} tokens."
            )
        where, values = self._where(scope)
        words = [t.lower() for t in re.findall(r"[\w]+", query) if len(t) >= 2]
        terms = list(dict.fromkeys(t for t in words if t not in STOP_WORDS))[:24]
        if not self.path.exists():
            return []
        if words and not suggest:
            # A stop-listed word is dropped from the query, which made a 2-letter alias such
            # as "IS" unfindable (QA Q3). Keep stop words only when they exactly match an
            # indexed tag/alias in an authorised scope; explicit search only, so the
            # suggestion path keeps its generic-word suppression.
            where_alias, alias_values = self._where(scope)
            with self.connection() as db:
                for word in dict.fromkeys(w for w in words if w in STOP_WORDS):
                    hit = db.execute(
                        "SELECT 1 FROM recall JOIN current c ON c.entity_id=recall.entity_id "
                        "WHERE recall MATCH ? AND "
                        + where_alias.replace("scope", "c.scope").replace("owner", "c.owner")
                        + " LIMIT 1",
                        ["tags:" + '"' + word + '"', *alias_values],
                    ).fetchone()
                    if hit and word not in terms and len(terms) < 24:
                        terms.append(word)
        if not terms:
            return []
        now = time.time()
        pool_limit = max(limit * 5, 50)
        with self.connection() as db:
            match = " OR ".join('"' + term + '"' for term in terms)
            # SQLite FTS5 ``bm25()`` is negative (more negative = better match), so
            # scaling candidate rows by 0.72 softly demotes them without letting weak
            # stated hits starve strong candidates out of the bounded rerank pool.
            if suggest:
                # One snapshot for the ranking read and the per-term reads below, which
                # are joined on ``recall.rowid``. Another session's revision re-inserts
                # its row under a new rowid, so without this a write landing in between
                # would drop, or misattribute, a hit. A WAL reader blocks no writer.
                db.execute("BEGIN")
            rows = db.execute(
                "SELECT c.entity_id,c.scope,c.op_id,c.fact,bm25(recall,0,4.0,2.0,1.0),"
                "recall.rowid "
                "FROM recall JOIN current c ON c.entity_id=recall.entity_id "
                f"WHERE recall MATCH ? AND {where} AND {_NOT_REPLACED_SQL} "
                "AND (json_extract(c.fact,'$.expires_at') IS NULL "
                "OR json_extract(c.fact,'$.expires_at')>?) "
                "AND (?=0 OR json_extract(c.fact,'$.status')<>'disputed') "
                "ORDER BY bm25(recall,0,4.0,2.0,1.0) * "
                "(CASE WHEN json_extract(c.fact,'$.status')='candidate' THEN 0.72 ELSE 1.0 END), "
                "json_extract(c.fact,'$.created_at') DESC, "
                "c.entity_id DESC LIMIT ?",
                [match, *values, now, int(suggest), pool_limit],
            ).fetchall()
            # Read ``recall_stats`` ONLY when the side table already exists so a
            # read-only search never materializes pages before a read is recorded.
            recall_counts: dict[str, int] = {}
            if rows:
                has_stats = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_stats'"
                ).fetchone()
                if has_stats:
                    ids = [row[0] for row in rows]
                    placeholders = ",".join("?" for _ in ids)
                    for ent, n_val in db.execute(
                        f"SELECT entity, n FROM recall_stats WHERE entity IN ({placeholders})",
                        ids,
                    ).fetchall():
                        recall_counts[str(ent)] = max(0, int(n_val or 0))
            # Deterministic Python rerank over the <=100-row candidate pool combining
            # lexical relevance, status/pin/verification authority, scope-aware
            # recency, and a capped (+15%) recall boost so frequently suggested rows
            # cannot drown out stronger BM25 matches.
            ranked: list[tuple[float, float, str, Any, dict[str, Any]]] = []
            for row in rows:
                fact = json.loads(row[3])
                if fact["expires_at"] is not None and fact["expires_at"] <= now:
                    continue
                if suggest and fact["status"] == "disputed":
                    continue
                rel = max(0.0, -float(row[4]))
                bm25_norm = rel / (rel + 2.0)
                status = fact.get("status")
                status_mult = (
                    1.0 if status == "active" else (0.72 if status == "candidate" else 0.65)
                )
                if fact.get("pinned"):
                    status_mult *= 1.15
                if fact.get("verified_at") is not None:
                    status_mult *= 1.08
                ts = max(
                    float(fact.get("verified_at") or 0),
                    float(fact.get("source_time") or 0),
                    float(fact.get("created_at") or 0),
                )
                age_days = max(0.0, (now - ts) / 86400.0) if ts > 0 else 1e6
                half_life = 30.0 if row[1] == "session" else 180.0
                recency_boost = 1.0 + 0.20 * (0.5 ** (age_days / half_life))
                recall_n = recall_counts.get(row[0], 0)
                recall_boost = 1.0 + min(0.15, 0.05 * math.log1p(recall_n))
                scope_mult = 1.05 if (scope is None and row[1] == "session") else 1.0
                score = bm25_norm * status_mult * recency_boost * recall_boost * scope_mult
                created_at = float(fact.get("created_at") or 0)
                ranked.append((score, created_at, str(row[0]), row, fact))
            ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
            result: list[dict[str, Any]] = []
            used = 0
            # The suggestion budget is the WHOLE emitted block, matching
            # ``suggestion_block`` byte for byte: header and closing are fixed
            # costs the renderer pays, so admitting lines up to the full budget
            # over-commits by the 19-token wrapper and the tail's own exact
            # check then drops the last admitted line.
            block = ""
            # One slot per distinct FACT on the suggestion path, keyed by body.
            # Two rows carrying the same body are one fact and must charge the
            # budget once, or they crowd out a distinct matching fact (measured:
            # 2 entries / 1 fact, the third relevant fact never rendered).
            seen: set[str] = set()
            # The suggestion tail runs before EVERY model call, so its work must be
            # per TERM, never per (row, term): asking FTS "does this row match this
            # term" row by row walked each term's whole posting list up to 50 x 24
            # times. One statement per term answers it for the whole pool. FTS stays
            # the judge, so porter stemming cannot disagree with the ranking query.
            term_rows = self._term_rows(db, terms, [row[5] for row in rows]) if suggest else {}
            rare: dict[str, bool] = {}
            for _score, _created_at, _entity_id, row, fact in ranked:
                if suggest:
                    hits = [term for term in terms if row[5] in term_rows[term]]
                    coverage = len(hits) / len(terms)
                    if not (len(hits) >= 2 and coverage >= 0.4):
                        # Two hits with half the terms already passed above, so rarity
                        # can only decide a row with ONE hit. Reading it any earlier
                        # would buy a frequency count that no admission consults.
                        if not hits or coverage < 0.5:
                            continue
                        term = hits[0]
                        if term not in rare:
                            rare[term] = len(term) >= 4 and self._is_rare(db, term, where, values)
                        if not rare[term]:
                            continue
                    key = _suggestion_key(fact)
                    if key in seen:
                        continue
                    seen.add(key)
                item = {
                    "id": row[0],
                    "scope": row[1],
                    "version": row[2],
                    "title": fact["title"],
                    "status": fact["status"],
                    "origin": origin_label(fact),
                    "untrusted": True,
                }
                if suggest:
                    item["preview"] = _suggestion_preview(fact["title"], fact["body"])
                else:
                    item.update(
                        body=fact["body"],
                        source=fact["source"],
                        verified_at=fact["verified_at"],
                        expires_at=fact["expires_at"],
                    )
                # The suggestion budget is a WIRE budget: charge the block the
                # tail actually renders, not the full candidate record.
                # ``_dump(item)`` is ~3x the rendered line, which silently made
                # ``tokens=180, limit=3`` a 2-entry cap on every fixture; and a
                # per-line charge without the wrapper did the same to long
                # titles. An explicit search keeps the record-shaped charge,
                # since that is what a caller receives there.
                if suggest:
                    line = suggest_line(item)
                    if count_text_tokens(suggestion_block(block + line)) <= tokens:
                        result.append(item)
                        block += line
                else:
                    cost = count_text_tokens(_dump(item))
                    if used + cost <= tokens:
                        result.append(item)
                        used += cost
                if len(result) >= min(limit, 3 if suggest else limit):
                    break
            return result

    @staticmethod
    def _term_rows(
        db: sqlite3.Connection, terms: list[str], rowids: list[int]
    ) -> dict[str, set[int]]:
        """Which of ``rowids`` (``recall`` rows) each term matches, one statement per term.

        ``+rowid`` keeps the list a filter over the term's postings. Without it FTS5
        takes the list as a rowid lookup and restarts the MATCH once per candidate,
        which is the per-row cost this exists to remove.
        """
        marks = ",".join("?" for _ in rowids)
        return {
            term: {
                found[0]
                for found in db.execute(
                    f"SELECT rowid FROM recall WHERE recall MATCH ? AND +rowid IN ({marks})",
                    ['"' + term + '"', *rowids],
                )
            }
            for term in (terms if rowids else ())
        }

    @staticmethod
    def _is_rare(db: sqlite3.Connection, term: str, where: str, values: list[str]) -> bool:
        """Whether ``term`` is in at most max(2, 1%) of the memories this identity may read.

        The count stops one past the limit: only the comparison matters, and a common
        term would otherwise read every matching row to learn it is common.
        """
        authorized = db.execute(f"SELECT count(*) FROM current WHERE {where}", values).fetchone()[0]
        most = max(2, authorized * 0.01)
        found = db.execute(
            "SELECT count(*) FROM (SELECT 1 FROM recall JOIN current c "
            f"ON c.entity_id=recall.entity_id WHERE recall MATCH ? AND {where} LIMIT ?)",
            ['"' + term + '"', *values, int(most) + 1],
        ).fetchone()[0]
        return found <= most

    #: Recall-telemetry dedup window. Several reads of one fact inside one turn are
    #: one recall: a turn that searches, then shows, then re-searches the same fact
    #: is one use of it, and counting three would bias the next round's ranking
    #: (bm25 x recency x importance) toward chatty turns. CLASS-level because the
    #: tool path builds a fresh ``MemoryStore`` per call (``store_for``); keyed by
    #: (database, session) so sessions hosted in one process never share a window.
    #: Each key keeps its last ``_RECALL_TURNS_KEPT`` turns rather than one,
    #: because agent reads (keyed by the tool turn) and suggestion renders (keyed by
    #: the user entry) interleave inside one turn and must not reset each other.
    #: At most ``_RECALL_KEYS_KEPT`` (database, session) keys are held, oldest
    #: dropped first, so a long-lived host process does not grow one per session.
    _recall_turns: dict[tuple[str, str], dict[str, set[str]]] = {}
    _RECALL_TURNS_KEPT = 4
    _RECALL_KEYS_KEPT = 256
    #: Lock wait for the telemetry write, in milliseconds. The write is best-effort
    #: and runs on the agent's read path, so it must never queue behind a writer:
    #: under ``busy_timeout=5000`` a held write lock (a capture pass's eviction
    #: drain, sync apply, journal compaction) stalled a plain ``show`` for 5.17 s
    #: (review round 1, M4). A lost bump is acceptable; a stalled read is not.
    _RECALL_BUSY_MS = 25

    def begin_recall_turn(self, turn: str) -> None:
        """Name the turn the next :meth:`note_recall` calls on THIS instance belong to.

        Callers pass the identity the host already mints per turn: the tool context's
        ``send_turn_id`` (rebuilt each attention turn) and, for suggestion renders, the
        latest user entry id. An instance that never names a turn uses the "" window.
        """
        self._recall_turn = turn

    def _recall_window(self) -> set[str]:
        key = (str(self.path), self.identity.session_id)
        windows = MemoryStore._recall_turns.pop(key, {})
        # Re-inserted so dict order is recency order for the key bound below.
        MemoryStore._recall_turns[key] = windows
        while len(MemoryStore._recall_turns) > self._RECALL_KEYS_KEPT:
            MemoryStore._recall_turns.pop(next(iter(MemoryStore._recall_turns)))
        turn = getattr(self, "_recall_turn", "")
        if turn not in windows:
            windows[turn] = set()
            while len(windows) > self._RECALL_TURNS_KEPT:
                windows.pop(next(iter(windows)))
        return windows[turn]

    def note_recall(self, entities: Iterable[str]) -> None:
        """B5 recall telemetry: bump ``recall_stats(entity, last_at, n)``, once per turn.

        WHY: there is no recall signal today, so the design measured "was this fact
        ever used" from a transcript grep (212 of 7,883 captured IDs). The next round
        ranks and expires candidates on real reads, which needs this table first.

        WHO calls it: the AGENT read tool and the rendered suggestion block only —
        never ``show``/``search`` themselves, which also serve ``lop memory`` and the
        CLI edit path. A human inspecting memory is not the agent recalling it, and
        counting those reads would bias the "never recalled" signal (review m1).

        Constraints: LOCAL ONLY — a plain side table never written to ``ops``, never
        exported to a session log and never synced, so it is no protocol change and
        carries no fact content (an entity id, a timestamp and a counter). NEVER
        BLOCKING: a dedicated connection waits at most ``_RECALL_BUSY_MS`` for the
        write lock and otherwise drops the bump. The entities are marked seen either
        way, so a turn that lost its bump does not retry (and wait) on every read.
        """
        seen = self._recall_window()
        fresh = [e for e in dict.fromkeys(entities) if e not in seen]
        if not fresh:
            return
        seen.update(fresh)
        if not self.path.exists():
            return
        try:
            # Not ``connection()``: that one waits up to 5 s for a lock and re-runs
            # the whole schema script. The page cap is restated here because it is
            # a per-connection pragma, and this connection must honour it too.
            db = sqlite3.connect(self.path, timeout=self._RECALL_BUSY_MS / 1000)
        except sqlite3.Error:
            return
        try:
            db.execute(f"PRAGMA busy_timeout={self._RECALL_BUSY_MS}")
            db.execute(f"PRAGMA max_page_count={MAX_DB_BYTES // CAP_PAGE_SIZE}")
            db.execute("BEGIN IMMEDIATE")
            db.execute(_RECALL_STATS_SCHEMA)
            now = time.time()
            db.executemany(
                "INSERT INTO recall_stats VALUES (?,?,1) ON CONFLICT(entity) DO UPDATE SET "
                "last_at=excluded.last_at, n=recall_stats.n+1",
                [(entity, now) for entity in fresh],
            )
            db.commit()
        except sqlite3.Error:
            return
        finally:
            db.close()

    def recall_summary(self) -> dict[str, Any]:
        """Aggregate recall telemetry for ``lop memory status --json``; never per-fact rows.

        ``recalled`` counts LIVE facts with at least one recorded read, against
        ``live`` facts in total, split by origin (captured candidate vs stated);
        ``reads`` is the summed counter. Rows for forgotten entities stay in the side
        table (it is never pruned by a forget) but are not counted here.
        """
        empty = {"live": 0, "recalled": 0, "reads": 0, "captured_recalled": 0}
        if not self.path.exists():
            return empty
        with self.connection() as db:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_stats'"
            ).fetchone():
                live = db.execute("SELECT count(*) FROM current").fetchone()[0]
                return dict(empty, live=int(live))
            row = db.execute(
                "SELECT count(*), count(r.entity), coalesce(sum(r.n),0), "
                "coalesce(sum(r.entity IS NOT NULL AND "
                "json_extract(c.fact,'$.source.author')='deterministic-capture'),0) "
                "FROM current c LEFT JOIN recall_stats r ON r.entity=c.entity_id"
            ).fetchone()
        return {
            "live": int(row[0]),
            "recalled": int(row[1]),
            "reads": int(row[2]),
            "captured_recalled": int(row[3]),
        }


def parse_url(url: str) -> tuple[str | None, str | None, dict[str, str]]:
    parts = urlsplit(url)
    if (
        not url[:9].lower() == "memory://"
        or parts.scheme != "memory"
        or parts.fragment
        or parts.username
        or parts.password
        or parts.port
    ):
        raise MemoryError(
            "Use memory://, memory://session, or memory://session/ID; owners are never addresses."
        )
    scope = parts.netloc or None
    entity = parts.path.lstrip("/") or None
    if scope is not None and scope not in SCOPES:
        raise MemoryError("Unknown memory scope; never guess another session/team owner.")
    if entity:
        safe_segment(entity)
    query = parse_qs(parts.query, strict_parsing=True)
    if set(query) - {"q", "tokens", "limit", "related", "version", "cursor"} or any(
        len(v) != 1 for v in query.values()
    ):
        raise MemoryError("Memory read supports q, tokens and limit only.")
    return scope, entity, {k: v[0] for k, v in query.items()}
