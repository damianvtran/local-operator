"""Pure-stdlib leaf owning the ``@path`` references kill switch.

Why this leaf exists separately from :mod:`local_operator.references`:
``GET /v1/capabilities`` (:func:`local_operator.server.features.live_feature_flags`)
must evaluate :func:`at_references_enabled` on every call without importing
:mod:`local_operator.references`, whose top-level closure pulls in
:mod:`local_operator.tools.builtin` (multiple seconds on cold server startup).

:mod:`local_operator.references` re-exports both names from here so every
existing caller resolves to the exact same objects and single reader.
"""

from __future__ import annotations

import os

#: Kill switch, read PER CALL and never cached at import. Two precedents, and
#: both are deliberate: ``LOCAL_OPERATOR_CONTEXT_FILES``
#: (``context_files.py:404``) supplies the exact string vocabulary matched
#: below, and ``_internal_read_limit`` (``builtin.py:2638-2654``) supplies the
#: per-call discipline — its docstring says why, "so the override can be set
#: after this module is imported". Env-only by design: neither precedent is in
#: the ``/settings`` registry, and that rule governs config keys.
AT_REFERENCES_ENV = "LOCAL_OPERATOR_AT_REFERENCES"


def at_references_enabled() -> bool:
    """Whether ``@`` expansion runs at all.

    Read per call. See :data:`AT_REFERENCES_ENV` for both precedents and why
    caching this at import would be wrong.
    """
    return os.environ.get(AT_REFERENCES_ENV, "1").strip() not in ("0", "false", "no")


__all__ = ["AT_REFERENCES_ENV", "at_references_enabled"]
