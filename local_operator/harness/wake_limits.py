"""Stdlib-only wake limits shared by the CLI parser and :mod:`wake_types`.

Kept separate from :mod:`local_operator.harness.wake_types` so
:func:`local_operator.cli.build_cli_parser` can read :data:`MAX_WAKE_MESSAGE_CHARS`
for ``lop wake create --help`` without importing ``pydantic`` or compiling the
wake Pydantic models on every CLI invocation. :mod:`wake_types` re-exports
these constants so there remains a single source of truth.
"""

from __future__ import annotations

#: A wake starts a full turn; sub-minute starves the user and floods the
#: scheduler with an unobserved exception. Invalid rows are dropped with a
#: warning in load().
MIN_WAKE_INTERVAL_MS = 60_000

#: The cap on a wake's self-prompt, enforced by ``build_wake_schedule``.
MAX_WAKE_MESSAGE_CHARS = 2_000

#: How many schedules one session may hold.
MAX_WAKE_SCHEDULES = 16

__all__ = [
    "MAX_WAKE_MESSAGE_CHARS",
    "MAX_WAKE_SCHEDULES",
    "MIN_WAKE_INTERVAL_MS",
]
