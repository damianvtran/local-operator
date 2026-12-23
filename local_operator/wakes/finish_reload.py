"""``python -m local_operator.wakes.finish_reload <store>``: see ``install.finish_reload``.

A module of its own so the detached process does not run ``install`` as ``__main__``
beside the copy the rest of the package imports.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from local_operator.wakes import install


def main(argv: list[str] | None = None) -> int:
    store = Path((sys.argv[1:] if argv is None else argv)[0])
    try:
        # The supervisor's own log: it is where someone looks when wakes stop.
        logging.basicConfig(
            filename=install.log_path(store),
            level=logging.WARNING,
            format="%(asctime)s - %(levelname)s - %(message)s",
        )
    except OSError:
        pass  # loading the supervisor matters more than saying so
    return install.finish_reload(store)


if __name__ == "__main__":
    sys.exit(main())
