"""The one refusal type of the forge workers, and its closed list of codes."""

from __future__ import annotations

from typing import Any

#: Closed on purpose: the borrower's commands and copy switch on these strings.
REFUSAL_CODES: frozenset[str] = frozenset(
    {
        # access and scope
        "access_off",
        "wrong_org",
        "mac_only",  # merge, approve and every verb the owner does not serve
        "mac_offline",  # raised on the borrower: the owner did not answer
        # push rules
        "protected_branch",
        "branches_only",
        "no_delete",
        "no_force",
        "author_not_bot",
        "branch_not_ours",
        "auto_merge_on",
        "workflow_file",
        # requests
        "quick_action",
        "not_ours",
        # limits, malformed input and forge or owner faults
        "too_large",
        "forge_error",
    }
)


class ForgeRefusal(Exception):
    """An operation the owner did not run.

    ``message`` and ``params`` travel to the borrower: never put a secret, a minted token
    or a secret's NAME in either.
    """

    def __init__(self, code: str, message: str, **params: Any) -> None:
        if code not in REFUSAL_CODES:
            raise ValueError(f"unknown forge refusal code {code!r}")
        super().__init__(message)
        self.code = code
        self.message = message
        self.params = params

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"

    def to_detail(self) -> dict[str, Any]:
        """The ``net_broker`` reply detail; same ``kind``/``code``/``message`` as the broker's."""
        detail: dict[str, Any] = {"kind": "error", "code": self.code, "message": self.message}
        if self.params:
            detail["params"] = dict(self.params)
        return detail


class ForgeConfigError(ForgeRefusal):
    """The owner's worker configuration is malformed, so no worker runs at all.

    Its message is for the OWNER (command output, log). A borrower is told only that the
    owner's configuration needs attention; see ``dispatch``.
    """

    def __init__(self, message: str) -> None:
        super().__init__("forge_error", message)
