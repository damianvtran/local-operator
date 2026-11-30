"""Module entrypoint for ``python -m local_operator.vpn``."""

from __future__ import annotations

import sys

from local_operator.vpn.service import main

if __name__ == "__main__":
    sys.exit(main())
