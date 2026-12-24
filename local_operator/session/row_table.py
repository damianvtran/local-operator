"""Packed per-row storage for the transcript index.

WHY. ``TranscriptIndex.source_projection_facts`` was one dict per journal row
and ``journal_ranges`` one ``(start, end)`` tuple per id, so a 36,600-row history
held 21 MB in two containers alone (measured: 459 B per fact dict + 118 B per
range, about 0.85 KB per row for the whole index). Every process that opens the
session pays it, and the desktop server holds several sessions at once.

A row only needs its id, ordinal, byte span, class and flags. The rest — call
ids, the result call, a prune target, compaction extras — is carried by a few
hundred rows. :class:`RowTable` keeps the common part in packed arrays (an
8-byte start offset per row with the end being the next start, one class code
byte, a 2-byte flag mask) and one pointer per row to the id string (already
owned by ``journal_rows``), with sparse dicts for the extras.

The old views stay available and cheap to use: :class:`FactTable` renders the
old ``dict`` shape for one row on demand (validation, delta frames and
``views.by_id`` readers keep their code), and :class:`JournalRanges` turns the
offsets back into the ``id -> (start, end)`` mapping.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

#: ``source_projection_fact``'s ``source_class`` vocabulary, by stored code.
SOURCE_CLASSES: tuple[str, ...] = (
    "plain_message",
    "custom_message",
    "prune",
    "compaction",
    "bookkeeping",
    "opaque",
    "invalid",
)
_CLASS_CODES = {name: code for code, name in enumerate(SOURCE_CLASSES)}
#: Flag names in the alphabetical order ``source_projection_fact`` emits.
FLAG_NAMES: tuple[str, ...] = (
    "ask",
    "global_unknown",
    "hidden",
    "incomplete",
    "injection",
    "opaque_causal",
)
_FLAG_BITS = {name: 1 << index for index, name in enumerate(FLAG_NAMES)}
FLAG_ASK = _FLAG_BITS["ask"]
FLAG_GLOBAL_UNKNOWN = _FLAG_BITS["global_unknown"]
FLAG_HIDDEN = _FLAG_BITS["hidden"]
FLAG_INCOMPLETE = _FLAG_BITS["incomplete"]
FLAG_INJECTION = _FLAG_BITS["injection"]
FLAG_OPAQUE_CAUSAL = _FLAG_BITS["opaque_causal"]

#: Keys a fact dict may hold besides the four every row has.
_EXTRA_KEYS = (
    "call_ids",
    "result_call_id",
    "prune_target",
    "first_kept_entry_id",
    "preserved_candidate_ids",
)
_ALLOWED_KEYS = frozenset(("id", "seq", "source_class", "flags", *_EXTRA_KEYS))
#: Flag mask of a row whose fact could not be encoded (kept verbatim instead).
_UNENCODED = 0xFFFF
CODE_PLAIN = _CLASS_CODES["plain_message"]
CODE_CUSTOM = _CLASS_CODES["custom_message"]
CODE_PRUNE = _CLASS_CODES["prune"]
CODE_COMPACTION = _CLASS_CODES["compaction"]
_CODE_PRUNE = CODE_PRUNE
_CODE_COMPACTION = CODE_COMPACTION


def _flags_mask(flags: Any) -> int | None:
    if not isinstance(flags, list):
        return None
    mask = 0
    for flag in flags:
        bit = _FLAG_BITS.get(flag) if isinstance(flag, str) else None
        if bit is None:
            return None
        mask |= bit
    return mask


def _flag_names(mask: int) -> list[str]:
    return [name for index, name in enumerate(FLAG_NAMES) if mask & (1 << index)]


def _encodable(fact: Any, seq: int) -> bool:
    """Whether ``fact`` fits the packed columns and the sparse side maps exactly."""
    if not isinstance(fact, dict) or set(fact) - _ALLOWED_KEYS:
        return False
    if type(fact.get("seq")) is not int or fact["seq"] != seq:
        return False
    if not isinstance(fact.get("id"), str) or not isinstance(fact.get("source_class"), str):
        return False
    if fact["source_class"] not in _CLASS_CODES or _flags_mask(fact.get("flags")) is None:
        return False
    for key in ("call_ids", "preserved_candidate_ids"):
        if key in fact and (
            not isinstance(fact[key], list)
            or any(not isinstance(value, str) for value in fact[key])
        ):
            return False
    for key in ("result_call_id", "prune_target", "first_kept_entry_id"):
        if key in fact and fact[key] is not None and not isinstance(fact[key], str):
            return False
    return True


class RowTableBuilder:
    """Grow a :class:`RowTable` one row at a time (the scan paths' writer)."""

    __slots__ = (
        "_starts",
        "_ends",
        "_classes",
        "_flags",
        "_ids",
        "_call_ids",
        "_results",
        "_prunes",
        "_compactions",
        "_extra",
    )

    def __init__(self) -> None:
        self._starts: list[int | None] = []
        self._ends: list[int | None] = []
        self._classes = bytearray()
        self._flags = array("H")
        self._ids: list[str] = []
        self._call_ids: dict[int, tuple[str, ...]] = {}
        self._results: dict[int, str] = {}
        self._prunes: dict[int, str] = {}
        self._compactions: dict[int, dict[str, Any]] = {}
        self._extra: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._ids)

    def seed(self, table: "RowTable", count: int | None = None) -> None:
        """Start from the first ``count`` rows of ``table`` (its exact spans)."""
        limit = table.n if count is None else count
        if not 0 <= limit <= table.n:
            raise ValueError("seed beyond the table")
        for i in range(limit):
            self._starts.append(table.offsets[i])
            end = table.ends.get(i)
            self._ends.append(end if end is not None else table.offsets[i + 1])
        self._classes.extend(table.classes[:limit])
        self._flags.extend(table.flags[:limit])
        self._ids.extend(table.ids[:limit])
        self._call_ids.update({k: v for k, v in table.call_ids.items() if k < limit})
        self._results.update({k: v for k, v in table.results.items() if k < limit})
        self._prunes.update({k: v for k, v in table.prunes.items() if k < limit})
        self._compactions.update({k: v for k, v in table.compactions.items() if k < limit})
        self._extra.update({k: v for k, v in table.extra.items() if k < limit})

    def append(self, fact: dict[str, Any], start: int | None, end: int | None) -> None:
        """Add the row for ordinal ``len(self)``; ``start``/``end`` may be unknown."""
        seq = len(self._ids)
        if not _encodable(fact, seq):
            if not isinstance(fact, dict) or fact.get("seq") != seq:
                raise ValueError(f"fact out of ordinal order at {seq}")
            self._starts.append(start)
            self._ends.append(end)
            self._classes.append(0)
            self._flags.append(_UNENCODED)
            raw_id = fact.get("id")
            self._ids.append(raw_id if isinstance(raw_id, str) else "")
            self._extra[seq] = fact
            return
        self._starts.append(start)
        self._ends.append(end)
        self._classes.append(_CLASS_CODES[fact["source_class"]])
        self._flags.append(_flags_mask(fact["flags"]) or 0)
        self._ids.append(fact["id"])
        if "call_ids" in fact:
            self._call_ids[seq] = tuple(fact["call_ids"])
        if fact.get("result_call_id"):
            self._results[seq] = fact["result_call_id"]
        if fact.get("prune_target"):
            self._prunes[seq] = fact["prune_target"]
        extras = {
            key: fact[key]
            for key in ("first_kept_entry_id", "preserved_candidate_ids")
            if key in fact
        }
        if extras:
            self._compactions[seq] = extras

    def build(self) -> "RowTable":
        n = len(self._ids)
        offsets = array("Q", [0]) * (n + 1)
        ends: dict[int, int] = {}
        running = 0
        resolved_ends: list[int] = []
        for i in range(n):
            start = self._starts[i]
            if start is None:
                start = running if i else 0
            elif i and running != start:
                # The previous row ends where this one starts unless its recorded
                # end says otherwise; an unknown previous end takes this start.
                pass
            offsets[i] = start
            end = self._ends[i]
            if end is None:
                end = start
            resolved_ends.append(end)
            running = end
        offsets[n] = resolved_ends[-1] if n else 0
        # End of a row is the next start only where that is actually true; any row
        # with a known end that differs (unnamed or duplicated rows whose span the
        # cache never stored) keeps its own end in the sparse override map.
        for i in range(n):
            canonical = offsets[i + 1] if i + 1 <= n else offsets[n]
            if resolved_ends[i] != canonical:
                ends[i] = resolved_ends[i]
        return RowTable(
            n=n,
            offsets=offsets,
            ends=ends,
            classes=bytes(self._classes),
            flags=array("H", self._flags),
            ids=self._ids,
            call_ids=self._call_ids,
            results=self._results,
            prunes=self._prunes,
            compactions=self._compactions,
            extra=self._extra,
        )


class RowTable:
    """Packed per-row columns of one transcript index (+ sparse side maps)."""

    __slots__ = (
        "n",
        "offsets",
        "ends",
        "classes",
        "flags",
        "ids",
        "call_ids",
        "results",
        "prunes",
        "compactions",
        "extra",
    )

    def __init__(
        self,
        *,
        n: int,
        offsets: array[int],
        ends: dict[int, int],
        classes: Any,
        flags: array[int],
        ids: list[str],
        call_ids: dict[int, tuple[str, ...]],
        results: dict[int, str],
        prunes: dict[int, str],
        compactions: dict[int, dict[str, Any]],
        extra: dict[int, dict[str, Any]],
    ) -> None:
        self.n = n
        self.offsets = offsets
        self.ends = ends
        self.classes = classes
        self.flags = flags
        self.ids = ids
        self.call_ids = call_ids
        self.results = results
        self.prunes = prunes
        self.compactions = compactions
        self.extra = extra

    @classmethod
    def empty(cls) -> "RowTable":
        return RowTableBuilder().build()

    def builder(self, count: int | None = None) -> RowTableBuilder:
        out = RowTableBuilder()
        out.seed(self, count)
        return out

    def end_of(self, seq: int) -> int:
        end = self.ends.get(seq)
        return end if end is not None else self.offsets[seq + 1]

    def span_of(self, seq: int) -> tuple[int, int]:
        return (self.offsets[seq], self.end_of(seq))

    def fact(self, seq: int) -> dict[str, Any]:
        """The ``source_projection_fact`` dict for one ordinal, built on demand.

        FLAGS ARE CANONICALIZED. The packed column stores a bitmask, so this
        returns flag names sorted and without duplicates -- exactly what
        ``source_projection_fact`` emits (``sorted(set(...))``) and what every
        reader compares by membership. A hand-authored document that wrote the
        same flag set in another order or repeated a flag loads to the canonical
        form; the set of flags is preserved.
        """
        if seq < 0:
            seq += self.n
        if not 0 <= seq < self.n:
            raise IndexError(seq)
        verbatim = self.extra.get(seq)
        if verbatim is not None:
            return dict(verbatim)
        fact: dict[str, Any] = {
            "id": self.ids[seq],
            "seq": seq,
            "source_class": SOURCE_CLASSES[self.classes[seq]],
            "flags": _flag_names(self.flags[seq]),
        }
        if self.flags[seq] == _UNENCODED:
            # Unencodable rows never reach here (``extra`` holds them); kept as a guard.
            fact["flags"] = []
        calls = self.call_ids.get(seq)
        if calls is not None:
            fact["call_ids"] = list(calls)
        result = self.results.get(seq)
        if result is not None:
            fact["result_call_id"] = result
        prune = self.prunes.get(seq)
        if prune is not None:
            fact["prune_target"] = prune
        extras = self.compactions.get(seq)
        if extras is not None:
            for key, value in extras.items():
                fact[key] = value
        return fact

    def prefix(self, count: int) -> "RowTable":
        return self.builder(count).build()

    def facts_equal_range(self, other: "RowTable", start: int, stop: int) -> bool:
        """Whether ordinals ``[start, stop)`` hold equal facts in both tables."""
        if stop > self.n or stop > other.n or start < 0:
            return False
        if start >= stop:
            return True
        if (self.extra and any(seq in self.extra for seq in range(start, stop))) or (
            other.extra and any(seq in other.extra for seq in range(start, stop))
        ):
            return all(self.fact(seq) == other.fact(seq) for seq in range(start, stop))
        if self.ids[start:stop] != other.ids[start:stop]:
            return False
        if self.classes[start:stop] != other.classes[start:stop]:
            return False
        if self.flags[start:stop] != other.flags[start:stop]:
            return False
        for name in ("call_ids", "results", "prunes", "compactions"):
            mine = getattr(self, name)
            theirs = getattr(other, name)
            if mine is theirs:
                continue
            left = {k: v for k, v in mine.items() if start <= k < stop}
            right = {k: v for k, v in theirs.items() if start <= k < stop}
            if left != right:
                return False
        return True

    def common_fact_prefix(self, other: "RowTable") -> int:
        """Length of the shared leading facts (the old ``_common_prefix``, on columns)."""
        limit = min(self.n, other.n)
        if limit == 0:
            return 0
        diff = limit
        # Packed columns compare in C; only a mismatch falls back to a row loop.
        if self.ids[:limit] != other.ids[:limit]:
            for i in range(limit):
                if self.ids[i] != other.ids[i]:
                    diff = i
                    break
        if diff == limit and self.classes[:limit] != other.classes[:limit]:
            for i in range(limit):
                if self.classes[i] != other.classes[i]:
                    diff = i
                    break
        if diff == limit and self.flags[:limit] != other.flags[:limit]:
            for i in range(limit):
                if self.flags[i] != other.flags[i]:
                    diff = i
                    break
        # Sparse side maps are keyed by ascending ordinal; merge the two streams up
        # to ``diff`` and stop at the first ordinal either side spells differently.
        for name in ("call_ids", "results", "prunes", "compactions"):
            if diff == 0:
                break
            mine = [item for item in getattr(self, name).items() if item[0] < diff]
            theirs = [item for item in getattr(other, name).items() if item[0] < diff]
            i = j = 0
            while i < len(mine) or j < len(theirs):
                left = mine[i] if i < len(mine) else None
                right = theirs[j] if j < len(theirs) else None
                if left is not None and (right is None or left[0] < right[0]):
                    diff = min(diff, left[0])
                    break
                if right is not None and (left is None or right[0] < left[0]):
                    diff = min(diff, right[0])
                    break
                assert left is not None and right is not None
                if left[1] != right[1]:
                    diff = min(diff, left[0])
                    break
                i += 1
                j += 1
        if self.extra or other.extra:
            for seq in range(diff):
                if (seq in self.extra or seq in other.extra) and self.fact(seq) != other.fact(seq):
                    diff = seq
                    break
        return diff

    def copy(self) -> "RowTable":
        return self.builder().build()

    def __eq__(self, other: object) -> bool:
        """Equal when every row's FACT is equal; byte spans are JournalRanges' business.

        A published document keeps only the last span per id, so a reloaded table
        has no span for an earlier duplicate or an unnamed row while the scan that
        wrote it knew one. Those are not fact differences.
        """
        if not isinstance(other, RowTable):
            return NotImplemented
        if self is other:
            return True
        return (
            self.n == other.n
            and self.classes == other.classes
            and self.flags == other.flags
            and self.ids == other.ids
            and self.call_ids == other.call_ids
            and self.results == other.results
            and self.prunes == other.prunes
            and self.compactions == other.compactions
            and self.extra == other.extra
        )

    @classmethod
    def from_facts(
        cls,
        facts: Sequence[dict[str, Any]],
        spans_by_id: Mapping[str, Any] | None,
        journal_rows: Mapping[str, int],
    ) -> "RowTable":
        """Build from the decoded document's fact list and journal range map."""
        spans = spans_by_id if isinstance(spans_by_id, Mapping) else {}
        builder = cls.empty().builder()
        for seq, fact in enumerate(facts):
            row_id = fact.get("id") if isinstance(fact, dict) else None
            span: tuple[int, int] | None = None
            if isinstance(row_id, str) and row_id and journal_rows.get(row_id) == seq:
                try:
                    raw_span = spans.get(row_id)
                except (KeyError, TypeError):
                    raw_span = None
                if (
                    isinstance(raw_span, (list, tuple))
                    and len(raw_span) == 2
                    and all(type(n) is int for n in raw_span)
                ):
                    span = (raw_span[0], raw_span[1])
            builder.append(fact, span[0] if span else None, span[1] if span else None)
        return builder.build()


class FactsById(Mapping[str, dict[str, Any]]):
    """``id -> fact dict`` over an ``{id: last ordinal}`` map and a :class:`RowTable`.

    The old ``views.by_id`` stored one fact dict per id, which kept every decoded
    dict alive (the whole table, 459 B per row). Here only the ordinal is stored
    and the dict is built on demand: readers that ask for one id pay one dict.
    """

    __slots__ = ("_rows", "_ordinals")

    def __init__(self, rows: RowTable, ordinals: dict[str, int]) -> None:
        self._rows = rows
        self._ordinals = ordinals

    def __getitem__(self, key: str) -> dict[str, Any]:
        seq = self._ordinals.get(key)
        if seq is None:
            raise KeyError(key)
        return self._rows.fact(seq)

    def get(self, key: str, default: Any = None) -> Any:
        seq = self._ordinals.get(key)
        return default if seq is None else self._rows.fact(seq)

    def __contains__(self, key: object) -> bool:
        return key in self._ordinals

    def __iter__(self) -> Iterator[str]:
        return iter(self._ordinals)

    def __len__(self) -> int:
        return len(self._ordinals)


class FactTable(Sequence[dict[str, Any]]):
    """The old ``list[dict]`` facts surface over a :class:`RowTable`.

    Slices return plain dict lists so the existing frame, validation and read
    code keeps working; iteration builds one dict per row and keeps none.
    """

    __slots__ = ("rows",)

    def __init__(self, rows: RowTable) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return self.rows.n

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return [self.rows.fact(i) for i in range(*index.indices(self.rows.n))]
        return self.rows.fact(index)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(self.rows.n):
            yield self.rows.fact(i)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FactTable):
            return self.rows == other.rows
        if isinstance(other, (list, tuple)):
            return list(self) == list(other)
        return NotImplemented


class JournalRanges(Mapping[str, tuple[int, int]]):
    """``id -> (start, end)`` over a :class:`RowTable` and its ``journal_rows``."""

    __slots__ = ("rows", "journal_rows")

    def __init__(self, rows: RowTable, journal_rows: Mapping[str, int]) -> None:
        self.rows = rows
        self.journal_rows = journal_rows

    def __getitem__(self, key: str) -> tuple[int, int]:
        seq = self.journal_rows.get(key)
        if seq is None or not 0 <= seq < self.rows.n:
            raise KeyError(key)
        return self.rows.span_of(seq)

    def __iter__(self) -> Iterator[str]:
        return iter(self.journal_rows)

    def __len__(self) -> int:
        return len(self.journal_rows)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, JournalRanges):
            if self.rows is other.rows and self.journal_rows == other.journal_rows:
                return True
            return len(self) == len(other) and all(
                self.get(key) == other.get(key) for key in self.journal_rows
            )
        if isinstance(other, Mapping):
            return len(self) == len(other) and all(
                self.get(key) == value for key, value in other.items()
            )
        return NotImplemented

    __hash__ = None
