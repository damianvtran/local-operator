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
from itertools import islice
from typing import Any, cast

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
    if type(flags) is not list:
        if not isinstance(flags, list):
            return None
    if not flags:
        return 0
    if len(flags) == 1:
        flag = flags[0]
        if type(flag) is not str and not isinstance(flag, str):
            return None
        return _FLAG_BITS.get(flag)
    mask = 0
    get = _FLAG_BITS.get
    for flag in flags:
        if type(flag) is not str and not isinstance(flag, str):
            return None
        bit = get(flag)
        if bit is None:
            return None
        mask |= bit
    return mask


def _flag_names(mask: int) -> list[str]:
    if not mask:
        return []
    return [name for index, name in enumerate(FLAG_NAMES) if mask & (1 << index)]


def _extras_encodable(fact: dict[str, Any]) -> bool:
    """Whether ``fact``'s sparse extra keys fit the side maps verbatim."""
    for key in ("call_ids", "preserved_candidate_ids"):
        if key in fact:
            values = fact[key]
            if not isinstance(values, list):
                return False
            for value in values:
                if not isinstance(value, str):
                    return False
    for key in ("result_call_id", "prune_target", "first_kept_entry_id"):
        if key in fact:
            value = fact[key]
            if value is not None and not isinstance(value, str):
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
        """Add the row for ordinal ``len(self)``; ``start``/``end`` may be unknown.

        The packable case is the whole hot path (296k rows on the largest live
        session), so the encodability contract is checked and applied in one
        read of the dict: a plain dict with only allowed keys, a matching
        ordinal, a known class, a valid flag list and string-typed extras. Any
        fact that does not fit falls back to the verbatim ``_extra`` row.
        """
        seq = len(self._ids)
        if (
            isinstance(fact, dict)
            and fact.keys() <= _ALLOWED_KEYS
            and type(fact.get("seq")) is int
            and fact["seq"] == seq
        ):
            source_class = fact.get("source_class")
            row_id = fact.get("id")
            mask = _flags_mask(fact.get("flags"))
            if (
                isinstance(row_id, str)
                and isinstance(source_class, str)
                and source_class in _CLASS_CODES
                and mask is not None
            ):
                code = _CLASS_CODES[source_class]
                extras_ok = True
                if len(fact) > 4:
                    extras_ok = _extras_encodable(fact)
                if extras_ok:
                    self._starts.append(start)
                    self._ends.append(end)
                    self._classes.append(code)
                    self._flags.append(mask)
                    self._ids.append(row_id)
                    if len(fact) > 4:
                        if "call_ids" in fact:
                            self._call_ids[seq] = tuple(fact["call_ids"])
                        result = fact.get("result_call_id")
                        if result:
                            self._results[seq] = result
                        prune = fact.get("prune_target")
                        if prune:
                            self._prunes[seq] = prune
                        if "first_kept_entry_id" in fact or "preserved_candidate_ids" in fact:
                            self._compactions[seq] = {
                                key: fact[key]
                                for key in ("first_kept_entry_id", "preserved_candidate_ids")
                                if key in fact
                            }
                    return
        if not isinstance(fact, dict) or fact.get("seq") != seq:
            raise ValueError(f"fact out of ordinal order at {seq}")
        self._starts.append(start)
        self._ends.append(end)
        self._classes.append(0)
        self._flags.append(_UNENCODED)
        raw_id = fact.get("id")
        self._ids.append(raw_id if isinstance(raw_id, str) else "")
        self._extra[seq] = fact

    def build(self) -> "RowTable":
        n = len(self._ids)
        raw_starts = self._starts
        raw_ends = self._ends
        if n == 0:
            return RowTable(
                n=0,
                offsets=array("Q", [0]),
                ends={},
                classes=bytes(self._classes),
                flags=array("H", self._flags),
                ids=self._ids,
                call_ids=self._call_ids,
                results=self._results,
                prunes=self._prunes,
                compactions=self._compactions,
                extra=self._extra,
            )
        starts: list[int]
        ends_src: list[int]
        if None in raw_starts or None in raw_ends:
            # Unknown spans resolve against the previous row's end.
            resolved_starts = [0] * n
            resolved_ends = [0] * n
            running = 0
            for i in range(n):
                start = raw_starts[i]
                if start is None:
                    start = running if i else 0
                resolved_starts[i] = start
                end = raw_ends[i]
                if end is None:
                    end = start
                resolved_ends[i] = end
                running = end
            starts, ends_src = resolved_starts, resolved_ends
        else:
            starts = cast("list[int]", raw_starts)
            ends_src = cast("list[int]", raw_ends)
        # Offsets are the starts plus the final row's end. A row ends where the
        # next one starts unless its recorded end says otherwise; only that
        # exception is kept in the sparse override map, and the last row can
        # never be one (its end IS the table's trailing offset).
        offsets = array("Q", starts)
        offsets.append(ends_src[-1])
        ends = {
            i: end
            for i, (end, next_start) in enumerate(zip(ends_src, islice(starts, 1, None)))
            if end != next_start
        }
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
        """Build from the decoded document's fact list and journal range map.

        The row's span is only consulted for the ordinal its id is recorded at
        (``journal_rows``), and every lookup is bound once: this loop runs once
        per journal row on every cold index hydration.
        """
        spans = spans_by_id if isinstance(spans_by_id, Mapping) else {}
        builder = cls.empty().builder()
        append = builder.append
        rows_get = journal_rows.get
        spans_get = spans.get
        for seq, fact in enumerate(facts):
            if isinstance(fact, dict):
                row_id = fact.get("id")
                if isinstance(row_id, str) and row_id and rows_get(row_id) == seq:
                    try:
                        raw_span = spans_get(row_id)
                    except (KeyError, TypeError):
                        raw_span = None
                    if isinstance(raw_span, (list, tuple)) and len(raw_span) == 2:
                        first, last = raw_span
                        if type(first) is int and type(last) is int:
                            append(fact, first, last)
                            continue
            append(fact, None, None)
        return builder.build()

    @classmethod
    def from_validated_facts(
        cls,
        facts: Sequence[dict[str, Any]],
        spans_by_id: Mapping[str, Any],
        journal_rows: Mapping[str, int],
    ) -> "RowTable":
        """Build the same table as :meth:`from_facts` from VALIDATED facts.

        ``facts`` must be what ``valid_source_projection_facts`` just accepted
        and ``spans_by_id`` the validated ``id -> (start, end)`` ranges: that
        validator proves every fact's keys, ordinal, class, flags and string
        fields fit the packed columns and side maps (its class and flag
        vocabularies ARE ``_CLASS_CODES`` and ``_FLAG_BITS``), so the per-row
        encoding checks :meth:`RowTableBuilder.append` must make for arbitrary
        input are not asked a second time. Anything not validated at the
        document boundary goes through :meth:`from_facts` instead.
        """
        builder = cls.empty().builder()
        starts = builder._starts
        ends = builder._ends
        classes = builder._classes
        flags = builder._flags
        ids = builder._ids
        rows_get = journal_rows.get
        spans_get = spans_by_id.get
        class_codes = _CLASS_CODES
        flag_bits = _FLAG_BITS
        for seq, fact in enumerate(facts):
            row_id = fact["id"]
            start: int | None = None
            end: int | None = None
            if row_id and rows_get(row_id) == seq:
                raw_span = spans_get(row_id)
                if raw_span is not None and len(raw_span) == 2:
                    start, end = raw_span[0], raw_span[1]
            starts.append(start)
            ends.append(end)
            classes.append(class_codes[fact["source_class"]])
            flag_list = fact["flags"]
            if not flag_list:
                mask = 0
            elif len(flag_list) == 1:
                mask = flag_bits[flag_list[0]]
            else:
                mask = 0
                for flag in flag_list:
                    mask |= flag_bits[flag]
            flags.append(mask)
            ids.append(row_id)
            if len(fact) > 4:
                if "call_ids" in fact:
                    builder._call_ids[seq] = tuple(fact["call_ids"])
                result = fact.get("result_call_id")
                if result:
                    builder._results[seq] = result
                prune = fact.get("prune_target")
                if prune:
                    builder._prunes[seq] = prune
                if "first_kept_entry_id" in fact or "preserved_candidate_ids" in fact:
                    builder._compactions[seq] = {
                        key: fact[key]
                        for key in ("first_kept_entry_id", "preserved_candidate_ids")
                        if key in fact
                    }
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
