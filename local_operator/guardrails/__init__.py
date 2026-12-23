"""Pre-execution guardrails for tool calls (see ``check.py`` for the entry point).

Added after the 2026-11-04 incident in which an unattended, auto-approved
session's shell call removed the whole state root through an empty command
substitution. Approval tiers are moot under auto approval, so this package is a
SECOND pre-execution checkpoint that understands what a call would destroy.

The two exports resolve on first access (PEP 562). Importing ANY submodule runs
this file first, so importing ``check`` here made its whole closure (skills, the
httpx provider clients, ``cryptography``) the price of every small helper in the
package. A waiting ``lop services heavy run`` reads one ``origin.json`` through
``provenance`` and paid about 35 MB and 0.7 s of CPU for it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names ``__getattr__`` serves, for type checkers only
    from local_operator.guardrails.check import GuardOutcome, check_tool_call

__all__ = ["GuardOutcome", "check_tool_call"]


def __getattr__(name: str) -> Any:
    """Load ``check`` for one of its re-exports, then keep the value here."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from local_operator.guardrails import check

    value = getattr(check, name)
    globals()[name] = value
    return value
