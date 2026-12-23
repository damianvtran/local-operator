"""What every short-lived ``httpx.AsyncClient`` on an event loop would redo.

A client is often opened per call, and each one costs the loop twice:

* **TLS roots.** ``httpx.AsyncClient()`` parses the whole CA bundle: about 9 ms
  of loop time, measured idle. :func:`tls_options` hands it one parsed copy.
* **A module that is not there.** httpcore runs ``import sniffio`` up to nine
  times per request to ask which async library is running. Python caches a
  found module but not a missing one, so each try searches ``sys.path`` again.
  Every ``stat`` in that search gives up the GIL, and with one busy worker
  thread each may wait a switch interval (5 ms) to get it back.
  :func:`remember_missing_sniffio` makes the miss as cheap as a hit.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import ssl


@lru_cache(maxsize=1)
def bundled_ssl_context() -> ssl.SSLContext:
    # A worker can outlive its immutable install generation. Keep its verified
    # roots in memory, not a path to certifi that the next update may remove.
    # Never capture a caller's environment override in the process-wide default.
    import httpx  # lazy: the server's routes import this module but not httpx

    return httpx.create_ssl_context(trust_env=False)


def tls_options() -> dict[str, Any]:
    """``AsyncClient`` keywords giving httpx's default trust without re-reading it.

    Empty when the environment names its own CA: httpx then reads it per client,
    so a changed override keeps applying at once.
    """
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return {}
    return {"verify": bundled_ssl_context()}


def remember_missing_sniffio() -> None:
    """Make ``import sniffio`` fail from ``sys.modules`` when it is not installed.

    ``None`` there is Python's own way to say so: the import still raises
    ``ModuleNotFoundError``, which httpcore reads as "asyncio", as before.
    """
    if "sniffio" not in sys.modules and importlib.util.find_spec("sniffio") is None:
        sys.modules["sniffio"] = None  # type: ignore[assignment]
