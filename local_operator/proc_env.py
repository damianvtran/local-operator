"""Child-process environment filter for run-scoped credentials (R-I3b).

WHY AT THE SPAWN SITE. ``shell_environment.mode: allowlist`` filters the
``bash`` and ``eval`` tools' own children, but host probes spawned directly by
``group_reaper``, ``memory_guard``, ``guardrails/provenance`` and ``helpers``
(``ps``, ``lsof``, shell ``PATH`` probes, ``git``/``gh`` probes) historically
passed ``os.environ`` straight through. On a cloud runner the session process
holds ``RADIENT_API_KEY`` (the run token) in ``os.environ`` so its model client
authenticates — a ``ps`` or ``sh`` child that inherited that environment would
publish the token to anything that can read the short-lived process table.

SCOPE IS DELIBERATELY NARROW. This helper strips ONLY the run-scoped model
credential names from diagnostic/probe subprocess environments. It is NEVER
applied to the ``lop`` session-runtime child (``mobile/daemon.py`` builds that
environment with ``dict(os.environ)`` + ``without_daemon_bearer(env)``), which
needs ``RADIENT_API_KEY`` and ``RADIENT_API_BASE_URL`` to call Radient Pass.
"""

from __future__ import annotations

from collections.abc import Mapping

#: Environment names carrying run-scoped bearer credentials that no host probe
#: (``ps``, ``lsof``, ``git``, ``which``, shell PATH lookup) ever needs.
RUN_CREDENTIAL_ENV_NAMES: frozenset[str] = frozenset({"RADIENT_API_KEY", "LOP_RUN_TOKEN"})


def strip_run_credentials(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``env`` without run-token credential variables.

    Copies rather than mutating ``env`` because callers pass ``os.environ``
    directly; mutating it would strip the supervisor's own model client on the
    next request.
    """
    return {k: v for k, v in env.items() if k not in RUN_CREDENTIAL_ENV_NAMES}
