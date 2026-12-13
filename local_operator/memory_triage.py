"""`lop memory triage --scope global`: return misrouted work state to its session.

WHY this exists: until the plain-text ``memory`` tool defaulted to session scope,
every ``memory(op="store")`` wrote the GLOBAL bank, so the one bank every session
shares filled with one session's goals, lanes and dated work logs (2026-10-27: 78
facts, 15,892/16,000 tokens, 25 from a single session) and then refused writes
everywhere. A fact's ``source.session`` names the session that wrote it, so the
natural home of a misrouted fact is known; what is NOT known automatically is
which facts are misrouted. The marker scan (``memory.fact_markers``) is a shape
rule with false negatives, so this command PREVIEWS a plan and a human confirms
it — the same preview/fingerprint/confirm contract as a filter-based forget and
``compact``.

Constraints, each deliberate:

* **Preview is read-only** — the inspect module's ``mode=ro``/``query_only``
  connection, no import, no reindex, no export.
* **Apply never deletes.** It runs ``MemoryStore.move`` (a put parented to the
  source head plus a source tombstone, the shape old peers already understand)
  with ``destination_owner`` set to the fact's SOURCE session, never the caller's.
* **Human path only.** Apply opens an UNBOUND store: ``move`` refuses
  ``destination_owner`` from any identity bound to a session, which every agent
  store is, so the agent tool routes cannot reach it.
* A fact with no marker stays unless the human names it (``--include``); a fact
  whose source session is not a conversation here (no transcript) stays, and so
  does one whose head revision another device wrote: ``source.session`` is
  writer-asserted, so it is only trusted for this device's own writes.
* Groups apply independently and each ``move`` is all-or-nothing, so one refused
  group (a conflict, a supersession link, a full bank) never half-moves another.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from local_operator.compaction.tokens import count_text_tokens
from local_operator.memory import (
    LEGACY_ITEM_WIRE_TOKENS,
    MemoryError,
    MemoryIdentity,
    MemoryStore,
    _dump,
    fact_markers,
    fact_tokens,
    legacy_log_note,
)
from local_operator.memory_inspect import _exportable, _read_only_connection

#: ``MemoryStore.move`` accepts at most this many targets per call.
_MOVE_BATCH = 64
#: Preview title clip: enough to recognise a row; ``lop memory show`` reads it whole.
_TITLE_CHARS = 72
#: Global facts older than this without verification or recent recall are surfaced
#: in the read-only ``stale`` review list (never auto-moved or auto-deleted).
STALE_AGE_S = 30 * 86400
STALE_RECALL_WINDOW_S = 14 * 86400


def _fingerprint(rows: list[tuple[str, str, str]]) -> str:
    """Digest of the planned ``(entity, revision, destination)`` set.

    A fact edited, forgotten or newly matched between preview and confirmation
    changes it, and the confirmed run is refused before anything moves.
    """
    digest = hashlib.sha256()
    for entity, revision, destination in sorted(rows):
        digest.update(f"{entity}:{revision}:{destination}\n".encode())
    return digest.hexdigest()[:12]


def _session_name(directory: Path | None) -> str:
    if directory is None:
        return ""
    from local_operator.resume import read_title_state

    state = read_title_state(directory)
    name = state.text if state else ""
    return name if _exportable(name) else ""


def plan(
    root: Path,
    *,
    only: list[str] | None = None,
    include: list[str] | None = None,
) -> dict[str, Any]:
    """The read-only triage plan for the global bank, grouped by source session."""
    store = MemoryStore(root, MemoryIdentity())
    only_set = set(only or [])
    wanted = list(include or [])
    groups: dict[str, dict[str, Any]] = {}
    kept = {"facts": 0, "tokens": 0}
    stranded = {"facts": 0, "tokens": 0}
    foreign = {"facts": 0, "tokens": 0}
    total = {"facts": 0, "tokens": 0}
    planned: list[tuple[str, str, str]] = []
    stale: list[dict[str, Any]] = []
    matched_includes: set[str] = set()
    now = time.time()
    if store.path.exists():
        with _read_only_connection(store.path) as db:
            rows = db.execute(
                "SELECT c.entity_id,c.op_id,c.fact,c.tokens,o.origin FROM current c "
                "JOIN ops o ON o.op_id=c.op_id WHERE c.scope='global' ORDER BY c.entity_id"
            ).fetchall()
            local = db.execute("SELECT value FROM meta WHERE key='origin'").fetchone()
            local_origin = str(local[0]) if local else ""
            # Query ``recall_stats`` only if the lazy side table already exists so
            # read-only previews work on stores that have never recorded a read.
            recall_info: dict[str, tuple[float, int]] = {}
            if (
                rows
                and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recall_stats'"
                ).fetchone()
            ):
                for ent, last_at, n_val in db.execute(
                    "SELECT r.entity, r.last_at, r.n FROM recall_stats r "
                    "JOIN current c ON c.entity_id=r.entity WHERE c.scope='global'"
                ).fetchall():
                    recall_info[str(ent)] = (float(last_at or 0), max(0, int(n_val or 0)))

            def _record_stale(
                entity_id: str, rev: str, row_fact: dict[str, Any], row_tokens: int
            ) -> None:
                # Only rows staying in global (not already queued in ``groups`` to move)
                # are surfaced as stale review candidates, avoiding double-listing.
                created_at = row_fact.get("created_at")
                if (
                    row_fact.get("verified_at") is None
                    and not row_fact.get("pinned")
                    and isinstance(created_at, (int, float))
                    and not isinstance(created_at, bool)
                    and 0 < created_at <= now - STALE_AGE_S
                ):
                    last_at, recall_n = recall_info.get(entity_id, (0.0, 0))
                    if recall_n == 0 or last_at <= now - STALE_RECALL_WINDOW_S:
                        raw_title = row_fact.get("title")
                        stale.append(
                            {
                                "id": entity_id,
                                "revision": rev,
                                "age_days": int((now - float(created_at)) // 86400),
                                "tokens": row_tokens,
                                "recalls": recall_n,
                                "title": (
                                    str(raw_title)[:_TITLE_CHARS]
                                    if _exportable(raw_title)
                                    else "[withheld]"
                                ),
                            }
                        )

            for row in rows:
                entity, revision = row["entity_id"], row["op_id"]
                fact = json.loads(row["fact"])
                # Recompute content tokens from the fact JSON rather than trusting
                # ``c.tokens`` so a read-only preview on an unmigrated 0444 snapshot
                # reports the exact same quota charge as an upgraded store.
                tokens = fact_tokens(fact)
                total["facts"] += 1
                total["tokens"] += tokens
                markers = fact_markers(fact)
                named = [ref for ref in wanted if len(ref) >= 8 and entity.startswith(ref)]
                matched_includes.update(named)
                if not markers and not named:
                    kept["facts"] += 1
                    kept["tokens"] += tokens
                    _record_stale(entity, revision, fact, tokens)
                    continue
                source = (fact.get("source") or {}).get("session") or ""
                if only_set and source not in only_set:
                    kept["facts"] += 1
                    kept["tokens"] += tokens
                    _record_stale(entity, revision, fact, tokens)
                    continue
                # ``source.session`` is WRITER-ASSERTED (``prepare_fact`` lets a
                # caller's source override the host stamp), so it is trusted only for
                # a revision THIS device wrote: a synced fact can name any session ID,
                # and moving it would place it in a bank its writer never had.
                if row["origin"] != local_origin:
                    foreign["facts"] += 1
                    foreign["tokens"] += tokens
                    _record_stale(entity, revision, fact, tokens)
                    continue
                # A real conversation (it has a transcript), not merely a directory.
                directory = store._session_directory(source, db) if source else None
                if directory is None or not store.is_session(source, db):
                    stranded["facts"] += 1
                    stranded["tokens"] += tokens
                    _record_stale(entity, revision, fact, tokens)
                    continue
                group = groups.setdefault(
                    source,
                    {
                        "session": source,
                        "name": _session_name(directory),
                        "destination": f"session:{source}",
                        "facts": [],
                        "tokens": 0,
                        "markers": [],
                        "legacy_large": 0,
                    },
                )
                # A fact an un-updated build would refuse inside this session's
                # portable log (see ``MemoryStore.move``'s compatibility warning).
                if count_text_tokens(_dump(fact)) > LEGACY_ITEM_WIRE_TOKENS:
                    group["legacy_large"] += 1
                title = fact.get("title")
                group["facts"].append(
                    {
                        "id": entity,
                        "revision": revision,
                        "tokens": tokens,
                        "markers": markers or ["included"],
                        "title": (
                            str(title)[:_TITLE_CHARS] if _exportable(title) else "[withheld]"
                        ),
                    }
                )
                group["tokens"] += tokens
                for name in markers or ["included"]:
                    if name not in group["markers"]:
                        group["markers"].append(name)
                planned.append((entity, revision, source))
    unmatched = [ref for ref in wanted if ref not in matched_includes]
    if unmatched:
        raise MemoryError(
            f"--include names {len(unmatched)} ID(s) that match no global fact (a prefix needs "
            "at least 8 characters). Nothing was moved."
        )
    ordered = sorted(groups.values(), key=lambda item: (-item["tokens"], item["session"]))
    stale.sort(key=lambda item: (-item["age_days"], -item["tokens"], item["id"]))
    moving = sum(len(group["facts"]) for group in ordered)
    moving_tokens = sum(group["tokens"] for group in ordered)
    return {
        "action": "triage-preview",
        "scope": "global",
        "groups": ordered,
        "moving": {"facts": moving, "tokens": moving_tokens},
        "kept": kept,
        "stranded": stranded,
        "foreign": foreign,
        "total": total,
        "stale": stale,
        "cap_tokens": MemoryStore.token_cap("global"),
        "fingerprint": _fingerprint(planned),
        # Echoed so the printed apply command reproduces THIS selection exactly.
        "only": sorted(only_set),
        "include": wanted,
        "read_only": True,
    }


def apply(
    root: Path,
    *,
    expect: str,
    only: list[str] | None = None,
    include: list[str] | None = None,
) -> dict[str, Any]:
    """Move the previewed plan, refusing a stale fingerprint before anything moves."""
    current = plan(root, only=only, include=include)
    if expect != current["fingerprint"]:
        raise MemoryError(
            "The global bank changed since the preview you confirmed (fingerprint mismatch). "
            "Nothing was moved. Run the preview again and confirm its new fingerprint."
        )
    # Unbound on purpose: ``move`` honours ``destination_owner`` only from an
    # identity bound to no session (see the module docstring). A fact edited in the
    # instant between this re-plan and its group's move moves at its new revision:
    # ``move`` takes no per-fact revision for a batch, and the fingerprint above is
    # the same set-level guard `compact` gives. It still never deletes a fact.
    store = MemoryStore(root, MemoryIdentity())
    results: list[dict[str, Any]] = []
    for group in current["groups"]:
        ids = [f"global/{fact['id']}" for fact in group["facts"]]
        moved: list[dict[str, Any]] = []
        refused = ""
        for start in range(0, len(ids), _MOVE_BATCH):
            try:
                receipt = store.move(
                    ids[start : start + _MOVE_BATCH],
                    "session",
                    scope="global",
                    destination_owner=group["session"],
                )
            except MemoryError as exc:
                # The store's refusals are value-free by construction; the group
                # stays in place and the next group still runs.
                refused = str(exc)
                break
            moved.extend(receipt["moved"])
        results.append(
            {
                "session": group["session"],
                "name": group["name"],
                "moved": len(moved),
                "tokens": sum(row["tokens"] for row in moved),
                "planned": len(ids),
                "refused": refused,
                # Moves re-mint the entity ID; the old one no longer resolves, so
                # the receipt is where the human finds each fact's new reference.
                "moves": [{"from": row["from"], "to": row["to"]} for row in moved],
                "legacy_large": group["legacy_large"],
            }
        )
    with _read_only_connection(store.path) as db:
        used = sum(
            fact_tokens(json.loads(row[0]))
            for row in db.execute("SELECT fact FROM current WHERE scope='global'")
        )
    return {
        "action": "triaged",
        "scope": "global",
        "groups": results,
        "global_tokens": used,
        "cap_tokens": current["cap_tokens"],
    }


def render(value: dict[str, Any], prefix: str) -> list[str]:
    """Human lines for a preview or an applied receipt (``--json`` keeps the payload)."""
    cap = value["cap_tokens"]
    if value["action"] == "triaged":
        lines = []
        for group in value["groups"]:
            label = group["session"] + (f" ({group['name']})" if group["name"] else "")
            if group["refused"]:
                lines.append(
                    f"{label}: moved {group['moved']}/{group['planned']} — {group['refused']}"
                )
            else:
                lines.append(f"{label}: moved {group['moved']} fact(s), {group['tokens']:,} tokens")
            for move in group.get("moves", []):
                lines.append(f"    {move['from']} → {move['to']}")
        if not lines:
            lines.append("Nothing to move.")
        lines.append(f"Global bank now {value['global_tokens']:,}/{cap:,} tokens.")
        large = sum(group.get("legacy_large", 0) for group in value["groups"] if group["moved"])
        if large:
            lines.append(legacy_log_note(large))
        return lines
    total, moving = value["total"], value["moving"]
    lines = [
        f"Global bank: {total['facts']} facts, {total['tokens']:,}/{cap:,} tokens. Read-only "
        "preview — nothing has moved.",
    ]
    for group in value["groups"]:
        label = group["session"] + (f" ({group['name']})" if group["name"] else "")
        lines.append(
            f"→ session:{label}: {len(group['facts'])} fact(s), {group['tokens']:,} tokens "
            f"[{', '.join(group['markers'])}]"
        )
        for fact in group["facts"]:
            lines.append(f"    {fact['id'][:13]}  {fact['tokens']:>4}  {fact['title']}")
    after = total["tokens"] - moving["tokens"]
    lines.append(
        f"Would move {moving['facts']} fact(s), {moving['tokens']:,} tokens; global would hold "
        f"{after:,}/{cap:,} ({100.0 * after / cap:.0f}%)."
    )
    if value["foreign"]["facts"]:
        lines.append(
            f"{value['foreign']['facts']} work-shaped fact(s) stay: another device wrote them, "
            "so their recorded session is not trusted here."
        )
    large = sum(group["legacy_large"] for group in value["groups"])
    if large:
        lines.append(legacy_log_note(large))
    if value["stranded"]["facts"]:
        lines.append(
            f"{value['stranded']['facts']} work-shaped fact(s) stay: their source session is "
            "not a conversation on this device (move one by hand: "
            "`move global/ID --to session --session LIVE_ID`)."
        )
    lines.append(
        f"{value['kept']['facts']} fact(s) stay in global (no work marker); name one with "
        "--include ID to move it to its source session."
    )
    if moving["facts"]:
        lines.append(
            f"Apply: {prefix} triage --scope global --apply --expect {value['fingerprint']}"
            + "".join(f" --only {group}" for group in value.get("only", []))
            + "".join(f" --include {ref}" for ref in value.get("include", []))
        )
    stale = value.get("stale") or []
    if stale:
        stale_tokens = sum(item["tokens"] for item in stale)
        lines.append("")
        lines.append(
            f"Stale review candidates (unverified, >30d old): {len(stale)} fact(s), "
            f"{stale_tokens:,} tokens — read-only, never auto-moved or deleted:"
        )
        for item in stale:
            lines.append(
                f"    {item['id'][:13]}  {item['age_days']:>3}d  {item['tokens']:>4} tok  "
                f"rec={item['recalls']}  {item['title']}"
            )
        sample = stale[0]
        lines.append(f"  Inspect: {prefix} show global/{sample['id']}")
        lines.append(
            f"  Keep:    {prefix} edit global/{sample['id']} "
            f"--revision {sample['revision']} --verified"
        )
        lines.append(
            f"  Retire:  {prefix} forget global/{sample['id']} "
            f"--revision {sample['revision']} --yes"
        )
    return lines
