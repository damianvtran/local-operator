"""Source-local relationships, never paths or search hits supplied by the caller."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable
from typing import TypeVar

_Key = TypeVar("_Key", bound=Hashable)


def acyclic(links: dict[str, str]) -> dict[str, str]:
    """Discard contradictory ancestry (including descendants of cycles), in O(n)."""
    valid: dict[str, bool] = {}
    for child in links:
        seen: set[str] = set()
        cursor = child
        while cursor in links and cursor not in seen and cursor not in valid:
            seen.add(cursor)
            cursor = links[cursor]
        valid.update(dict.fromkeys(seen, cursor not in seen and valid.get(cursor, True)))
    return {child: parent for child, parent in links.items() if valid[child]}


def linked_ids(roots: Iterable[_Key], links: dict[_Key, _Key]) -> list[_Key]:
    """Stable, deduplicated transitive closure, including explicitly chosen children."""
    children: dict[_Key, list[_Key]] = defaultdict(list)
    for child, parent in links.items():
        children[parent].append(child)
    chosen = dict.fromkeys(roots)
    queue = list(chosen)
    for parent in queue:
        for child in children.get(parent, ()):
            if child not in chosen:
                chosen[child] = None
                queue.append(child)
    return queue
