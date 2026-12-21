"""Opt-in admission for an owning session tree's logical model requests."""

from __future__ import annotations

from collections.abc import Callable


class RequestAdmissionRefused(Exception):
    """A host policy declined dispatch, not a provider error or a retry signal."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class ScopedRequestBudgetExceeded(RequestAdmissionRefused):
    """A scoped request budget (e.g. repair turn or subagent subtree) was exhausted.

    Subclasses :class:`RequestAdmissionRefused` so the agent loop's existing
    pre-dispatch refusal arm terminates cleanly without retrying or painting a
    provider error, while callers can distinguish scoped budgets from root spend
    caps without installing a second root admission policy.
    """

    def __init__(self, reason: str, *, scope: str, used: int, limit: int) -> None:
        self.scope = scope
        self.used = used
        self.limit = limit
        super().__init__(reason)


class ScopedRequestBudget:
    """Atomic, descendant-inherited request counter for one bounded scope.

    WHY SEPARATE FROM ROOT ADMISSION. ``SessionStreamFn.install_request_admission``
    deliberately allows at most one root policy per session tree (spend/USD cap)
    so no subtree can replace or shadow the tree's spend authority. Bounded
    repair passes and opt-in subagent subtrees need their own request ceilings
    that compose *underneath* the root policy: root spend and wall-clock limits
    always run first and stay dominant, while a scoped budget stops runaway tool
    loops in one turn or delegated subtree and propagates across ``fork()`` to
    every descendant spawned inside that scope.
    """

    def __init__(self, max_requests: int, *, scope: str) -> None:
        if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 1:
            raise ValueError("max_requests must be a positive integer")
        self.max_requests = max_requests
        self.scope = scope
        self.used = 0
        self.in_flight = 0
        self.exhausted = False
        self.tool_calls_refused = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_requests - self.used)

    def reserve_final_handoff_reached(self) -> bool:
        """True once tool calls should stop so the final request returns a handoff.

        For caps >= 3 we reserve the final request (``used >= max_requests - 1``)
        so the model receives a clear cue and spends its last request writing a
        concise handoff rather than launching another tool step. For caps 1-2 we
        avoid starving single-step tool work and gate tools once ``used >= max_requests``
        so no tool side effect runs when zero requests remain to read its output.
        """
        if self.used >= self.max_requests:
            return True
        return self.max_requests >= 3 and self.used >= self.max_requests - 1

    def tool_refusal_message(self) -> str | None:
        """Cue returned by ``LoopConfig.tool_gate`` when tool calls must stop."""
        if not self.reserve_final_handoff_reached():
            return None
        self.tool_calls_refused += 1
        if self.scope.startswith("verifier-repair"):
            return (
                f"Repair request budget reached ({self.used} of {self.max_requests} "
                "requests used): stop calling tools and concisely report what you fixed "
                "and verified."
            )
        if self.scope.startswith("verifier-unverified"):
            return (
                f"Verification check request budget reached ({self.used} of {self.max_requests} "
                "requests used): stop calling tools and concisely summarize your verified "
                "findings and any targeted fixes for the listed unverified items."
            )
        if self.scope.startswith("self-confession-fix"):
            return (
                f"Self-fix request budget reached ({self.used} of {self.max_requests} "
                "requests used): stop calling tools and concisely summarize what you fixed "
                "and verified."
            )
        if self.scope.startswith("warm-adversarial-verify"):
            return (
                f"Warm adversarial verification request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and present your "
                "concise final summary now."
            )
        if self.scope.startswith("artifact-integrity-gate"):
            return (
                f"Artifact integrity repair request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and present your "
                "concise final summary now."
            )
        if self.scope.startswith("visual-inspection-gate"):
            return (
                f"Visual inspection request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and present your "
                "concise final summary now."
            )
        if self.scope.startswith("post-mutation-verify-gate"):
            return (
                f"Post-mutation verification request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and present your "
                "concise final summary now."
            )
        if self.scope.startswith("skipped-verification-gate"):
            return (
                f"Skipped-verification check request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and present your "
                "concise final summary now."
            )
        return (
            f"Subagent request budget reached ({self.used} of {self.max_requests} "
            "requests used): stop calling tools and return your final concise handoff "
            "now from what you have already completed or found."
        )

    def admit(self, request_id: str) -> tuple[Callable[[], None], Callable[[], None]]:
        """Charge one request atomically before dispatch.

        Returns ``(finish, rollback)``:
        * ``finish`` decrements ``in_flight`` once the request settles or cancels
          (leaving ``used`` charged because a provider call was admitted).
        * ``rollback`` undoes both ``used`` and ``in_flight`` ONLY when a
          subsequent scoped budget in the same pre-dispatch check refuses before
          the provider request is ever dispatched.
        """
        del request_id
        if self.used >= self.max_requests:
            self.exhausted = True
            raise ScopedRequestBudgetExceeded(
                f"{self.scope} request budget exhausted ({self.used}/{self.max_requests})",
                scope=self.scope,
                used=self.used,
                limit=self.max_requests,
            )
        self.used += 1
        self.in_flight += 1
        settled = False

        def finish() -> None:
            nonlocal settled
            if not settled:
                settled = True
                self.in_flight = max(0, self.in_flight - 1)

        def rollback() -> None:
            nonlocal settled
            if not settled:
                settled = True
                self.used = max(0, self.used - 1)
                self.in_flight = max(0, self.in_flight - 1)

        return finish, rollback


# Called synchronously before account selection with the ID that will appear
# in request-final observation. Raise RequestAdmissionRefused to decline, or
# return an optional synchronous cleanup callback (must not raise). Cleanup runs
# even on a local preparation failure or cancellation that yields no final row.
# Neither callback may await or do I/O on the model loop.
RequestAdmission = Callable[[str], Callable[[], None] | None]
