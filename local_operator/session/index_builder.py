"""Child process: bring one session's published transcript index up to date.

``python -m local_operator.session.index_builder <config root> <session id>``

Started by :class:`local_operator.session.journal_order.IndexKeeper`. It runs the
same ``refresh_index`` and read-model publication a resident refresh does, under
the same cross-process build lock, then exits and returns the memory.

ONE AT A TIME on the machine: a build peaks at a few hundred MB and dozens of
sessions can go quiet together. A second one gives up at once, because every
reader can catch up from the journal without it.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

#: Another build holds the machine-wide lock.
EXIT_BUSY = 3


def build(root: str, session_id: str) -> bool:
    """Refresh and publish; ``False`` when the session has no journal."""
    from local_operator.session import index_read_model, transcript_index

    index = transcript_index.refresh_index(root, session_id)
    if index is None:
        return False
    try:
        index_read_model.publish(root, session_id, index)
    except Exception:  # noqa: BLE001 - the read model is a cache over the index above
        logger.warning("read model for %s was not published", session_id, exc_info=True)
    return True


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        return 2
    if hasattr(os, "nice"):
        os.nice(10)  # Sessions come first.
    from local_operator.session import transcript_index

    root, session_id = argv
    lock = Path(root) / "cache" / "transcript-index-builder.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with transcript_index._build_lock(lock, 0.0) as alone:
        if not alone:
            return EXIT_BUSY
        return 0 if build(root, session_id) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
