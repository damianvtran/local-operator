"""One visible, searchable name for an import, independent of its identity."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime, timezone

from local_operator.harness_import.redact import redact_text

TITLE_MAX = 120
SOURCE_LABELS = {
    "claude": "Claude Code",
    "codex": "Codex",
    "omp": "omp (oh-my-pi)",
    "opencode": "OpenCode",
    "pi": "Pi",
    "antigravity": "Antigravity",
    "chatgpt": "ChatGPT",
    "grokbot": "Grok Bot",
}
_UUID = re.compile(r"(?:[a-z]+:)?[0-9a-f]{8}(?:-?[0-9a-f]{4}){3}-?[0-9a-f]{12}", re.I)


def _single_line(text: str) -> str:
    # Controls are boundaries, not a reason to join words. Scrub again after
    # removing formatting which might have disguised a credential assignment.
    clean = "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)
    folded = " ".join(clean.split())
    return folded if folded == text else redact_text(folded)[0]


def normalise_title(text: str | None) -> str:
    # Redact before truncation or line folding can split a token or defeat an
    # anchored assignment. Keep explicit names intact up to the native limit.
    return _single_line(redact_text(text)[0])[:TITLE_MAX].rstrip() if text else ""


def _is_id(title: str, source_id: str) -> bool:
    return title.casefold() == source_id[:TITLE_MAX].casefold() or bool(_UUID.fullmatch(title))


def usable_title(text: str | None, source_id: str) -> str:
    title = normalise_title(text)
    return "" if _is_id(title, source_id) else title


def topic_title(text: str | None, source_id: str) -> str:
    """Only the heading of a visible turn, never the remainder of a pasted body."""
    if not text:
        return ""
    # Redact the whole turn first: a credential can span several lines.
    clean, _ = redact_text(text)
    heading = _single_line(re.split(r"[\r\n\x85\u2028\u2029]", clean.strip(), maxsplit=1)[0])
    if _is_id(heading[:TITLE_MAX], source_id) or heading.startswith(
        ("<", "```", "{", "# AGENTS.md instructions", "[opencode_history:")
    ):
        return ""
    if len(heading) <= TITLE_MAX:
        return heading
    # Prefer whole words, but keep useful context for a long identifier or a
    # language without spaces rather than returning just an opening word.
    stop = heading.rfind(" ", TITLE_MAX // 2, TITLE_MAX)
    return heading[: stop if stop >= 0 else TITLE_MAX - 1].rstrip() + "…"


def fallback_title(source: str, source_id: str, timestamp: float) -> str:
    # Page-local ordinals would change on a filtered page or a selection check.
    # A short digest also avoids displaying paths embedded in unreadable IDs.
    parts = [SOURCE_LABELS[source]]
    if source == "antigravity" and not timestamp:
        # A missing journal has no file timestamp. The product root is still
        # known, even if the same conversation UUID occurs in several roots.
        variant = source_id.partition(":")[0]
        if variant in ("app", "cli", "ide"):
            parts.append(variant.upper())
    if timestamp:
        try:
            parts.append(
                datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            )
        except (ValueError, OverflowError, OSError):
            pass  # A foreign timestamp need not fit the platform's calendar.
    if source == "grokbot":
        # Already a public digest; keep the existing diagnostic handle ahead
        # of the date so that it remains visible in narrow terminal pickers.
        parts.insert(1, source_id[:8])
    else:
        parts.append(hashlib.sha256(source_id.encode("utf-8", "surrogatepass")).hexdigest()[:8])
    return " · ".join(parts)
