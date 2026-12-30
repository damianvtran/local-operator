"""Opt-in admission for an owning session tree's logical model requests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

#: Maximum per-budget +1 request extensions while polling a live soft-detached
#: background render/build PID inside an enforced completion-gate repair scope.
SOFT_DETACH_POLL_MAX_EXTENSIONS = 12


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

    def __init__(
        self, reason: str, *, scope: str, used: int, limit: int, graceful: bool = False
    ) -> None:
        self.scope = scope
        self.used = used
        self.limit = limit
        #: The budget that refused declared this refusal the END OF ITS OWN
        #: BOUNDED CHECK (``ScopedRequestBudget.graceful_stop``), not a failed
        #: or stopped turn: the loop ends the run as a clean completion with no
        #: assistant message committed.
        self.graceful = graceful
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

    ``enforced=False`` makes the budget a pure counter: requests are still
    charged so telemetry stays truthful, but it never refuses a request or a
    tool call, never asks the model to wrap up, and never reads as spent. The
    session uses it for automatic completion checks on runs nobody capped.
    """

    def __init__(
        self,
        max_requests: int,
        *,
        scope: str,
        enforced: bool = True,
        inheritable: bool = True,
        graceful_stop: bool = False,
    ) -> None:
        if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 1:
            raise ValueError("max_requests must be a positive integer")
        self.max_requests = max_requests
        self.scope = scope
        self.enforced = enforced
        #: Whether a stream ``fork()``'d while this budget is active inherits
        #: it. Enforced budgets normally do (a bounded repair turn or budgeted
        #: subagent shares one atomic cap with its descendants), and a child
        #: keeps the list for life. The warm-evidence-verify gate's budget is
        #: the exception: it caps the parent turn's own gate rounds, so a
        #: subagent spawned during the gate would start with the gate's
        #: already-spent ``used`` and be refused on its first request.
        self.inheritable = inheritable
        #: Whether a refusal by this budget ends its bounded check GRACEFULLY:
        #: the agent loop then completes the run normally (``stop``, no
        #: assistant message committed) instead of its aborted terminal, which
        #: would persist an empty ``stop_reason="aborted"`` row every transcript
        #: fold paints as an interrupted, user-stopped turn. The in-session
        #: WEV gate's enforced round cap sets it; every other budget keeps the
        #: aborted terminal.
        self.graceful_stop = graceful_stop
        self.used = 0
        self.in_flight = 0
        self.exhausted = False
        self.tool_calls_refused = 0
        self._wrapup_notice_sent = False
        self._save_commit_grace_used = False
        self._repair_progress_grace_used = False
        self._soft_detach_poll_extensions = 0

    @property
    def remaining(self) -> int:
        # An unenforced budget never runs down: report the full allowance so no
        # caller can mistake a high request count for a spent budget.
        if not self.enforced:
            return self.max_requests
        return max(0, self.max_requests - self.used)

    @property
    def remaining_tool_requests(self) -> int:
        """Remaining requests in this scope allowed to execute tools before handoff lock.

        :meth:`reserve_final_handoff_reached` refuses tools once
        ``used >= max_requests - 1`` (for ``max_requests >= 3``) so the last
        request can emit a clean summary without hitting
        :class:`ScopedRequestBudgetExceeded`. Consequently, requests
        ``1 .. max_requests - 2`` may execute tools (request 1 for cap 2; 0 for cap 1).
        """
        if self.max_requests >= 3:
            tool_cap = self.max_requests - 2
        elif self.max_requests == 2:
            tool_cap = 1
        else:
            tool_cap = 0
        if not self.enforced:
            return tool_cap
        return max(0, tool_cap - self.used)

    def consume_wrapup_notice(self) -> str | None:
        """Return a one-shot wrap-up notice before the tool-executing budget ends.

        Fires at most once per budget instance after at least one request has
        run (``used >= 1``):
        * For ``max_requests >= 5``: fires when ``remaining_tool_requests == 2``
          (giving the model 1 step to save/commit and 1 step to verify/recover
          from a transient error before tools lock).
        * For ``max_requests == 4``: preserves firing at
          ``remaining_tool_requests == 1``.

        Never fires before request 1, on budgets with ``max_requests < 4``,
        after the budget hits 0, or more than once per budget instance. An
        unenforced budget has no final request to warn about, so it never fires.
        """
        if not self.enforced or self._wrapup_notice_sent:
            return None
        if self.used < 1 or self.max_requests < 4:
            return None
        target_remaining = 2 if self.max_requests >= 5 else 1
        if self.remaining_tool_requests != target_remaining:
            return None
        self._wrapup_notice_sent = True
        if target_remaining == 2:
            if self.scope == "subagent":
                return (  # i18n: ignore model-facing prompt
                    "[Request budget notice: 2 tool requests remaining in this pass — "
                    "finish your final tool steps now, then return your concise handoff.]"
                )
            return (  # i18n: ignore model-facing prompt
                "[Verification budget notice: 2 tool requests remaining in this pass — "
                "finalize/save any completed fix to its target path now, "
                "then verify and summarize.]"
            )
        if self.scope == "subagent":
            return (  # i18n: ignore model-facing prompt
                "[Request budget notice: 1 tool request remaining in this pass — "
                "finish your final tool step now, then return your concise handoff.]"
            )
        return (  # i18n: ignore model-facing prompt
            "[Verification budget notice: 1 tool request remaining in this pass — "
            "finalize/save any completed fix to its target path now, then summarize.]"
        )

    def grant_save_commit_grace(self, extra_requests: int = 2) -> bool:
        """Grant a bounded one-time save-commit grace on an enforced budget.

        Strictly a no-op returning ``False`` on unenforced budgets (#5622) or
        after grace has already been granted once on this budget instance.
        """
        if (
            not self.enforced
            or self._save_commit_grace_used
            or isinstance(extra_requests, bool)
            or not isinstance(extra_requests, int)
            or extra_requests < 1
        ):
            return False
        self.max_requests += extra_requests
        self._save_commit_grace_used = True
        return True

    def grant_repair_progress_grace(
        self,
        extra_requests: int = 4,
        *,
        max_cap: int = 16,
    ) -> int:
        """Grant a bounded one-shot active-progress grace on an enforced repair budget.

        Strictly returns ``0`` (no-op) on unenforced (#5622) budgets, once used,
        when ``max_requests >= max_cap``, or for invalid ``extra_requests``.
        """
        if (
            not self.enforced
            or self._repair_progress_grace_used
            or isinstance(extra_requests, bool)
            or not isinstance(extra_requests, int)
            or extra_requests < 1
            or isinstance(max_cap, bool)
            or not isinstance(max_cap, int)
            or self.max_requests >= max_cap
        ):
            return 0
        grant = min(extra_requests, max_cap - self.max_requests)
        if grant < 1:
            return 0
        self.max_requests += grant
        self._repair_progress_grace_used = True
        # Re-arm the one-shot wrap-up notice so the extended budget warns cleanly
        # before tools lock on the higher ceiling (e.g., adaptive WEV 4 -> 8).
        self._wrapup_notice_sent = False
        return grant

    def repair_progress_grace_notice(self, extra_requests: int) -> str:
        """Model-facing reminder injected once after granting repair progress grace."""
        return (  # i18n: ignore model-facing prompt
            f"[Repair progress grace (+{extra_requests} requests): active progress "
            "detected — complete the final commit/checkout/verification step now and "
            "summarize.]"
        )

    def grant_soft_detach_poll_extension(
        self, max_extensions: int = SOFT_DETACH_POLL_MAX_EXTENSIONS
    ) -> bool:
        """Refund 1 request while polling a live soft-detached background render.

        No-op on unenforced (#5622) budgets or once ``max_extensions`` is reached
        so root wall/USD limits remain dominant and infinite polling cannot spin.
        """
        if (
            not self.enforced
            or isinstance(max_extensions, bool)
            or not isinstance(max_extensions, int)
            or max_extensions < 1
            or self._soft_detach_poll_extensions >= max_extensions
        ):
            return False
        self.max_requests += 1
        self._soft_detach_poll_extensions += 1
        return True

    def publish_now_notice(
        self,
        remaining_tool_requests: int,
        *,
        scratch_rel: str,
        target_rel: str,
    ) -> str:
        """Model-facing Publish-Now reminder when a staged deliverable sits in scratchpad."""
        return (  # i18n: ignore model-facing prompt
            f"[Verification budget notice — PUBLISH NOW: {remaining_tool_requests} tool "
            f"request(s) remaining. Newer staged candidate {scratch_rel} has "
            f"NOT replaced target {target_rel} yet. Copy/publish "
            f"{scratch_rel} to {target_rel} and confirm it on disk NOW "
            "before running any further diagnostic scripts.]"
        )

    def save_commit_grace_notice(
        self,
        extra_requests: int = 2,
        *,
        reason: Literal["error_stranded", "stranded", "finalization"] = "error_stranded",
        scratch_rel: str | None = None,
        target_rel: str | None = None,
    ) -> str:
        """Model-facing reminder injected once after granting save-commit grace."""
        if reason == "finalization":
            return (  # i18n: ignore model-facing prompt
                f"[Finalization grace (+{extra_requests} requests): target deliverable "
                "published — run one quick on-disk verification check and summarize.]"
            )
        if reason == "stranded":
            if scratch_rel and target_rel:
                return (  # i18n: ignore model-facing prompt
                    f"[Save-commit grace (+{extra_requests} requests): newer staged file "
                    f"{scratch_rel} has not replaced {target_rel} yet — copy/publish "
                    f"{scratch_rel} to {target_rel}, confirm it on disk, and summarize.]"
                )
            return (  # i18n: ignore model-facing prompt
                f"[Save-commit grace (+{extra_requests} requests): a newer staged file "
                "sits in scratchpad — save/publish it to the target path, confirm it on "
                "disk, and summarize.]"
            )
        return (  # i18n: ignore model-facing prompt
            f"[Save-commit grace (+{extra_requests} requests): your last tool step errored "
            "while a newer file sits in scratchpad — save it to the target "
            "path now, then summarize.]"
        )

    def reserve_final_handoff_reached(self) -> bool:
        """True once tool calls should stop so the final request returns a handoff.

        For caps >= 3 we reserve the final request (``used >= max_requests - 1``)
        so the model receives a clear cue and spends its last request writing a
        concise handoff rather than launching another tool step. For caps 1-2 we
        avoid starving single-step tool work and gate tools once ``used >= max_requests``
        so no tool side effect runs when zero requests remain to read its output.
        """
        if not self.enforced:
            return False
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
        if self.scope.startswith("warm-evidence-verify"):
            return (
                f"Final verification request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and reply "
                "with your 1-2 sentence verification delta now."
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
        if self.scope.startswith("contract-verify-repair"):
            return (
                f"Contract verification repair request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and present your "
                "concise final summary now."
            )
        if self.scope.startswith("contract-verify-recheck"):
            return (
                f"Contract verification re-check request budget reached ({self.used} of "
                f"{self.max_requests} requests used): stop calling tools and present your "
                "concise final summary now."
            )
        if self.scope.startswith("skipped-verification-gate") or self.scope.startswith(
            "pre-cv-abandoned-tx"
        ):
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
        if self.enforced and self.used >= self.max_requests:
            self.exhausted = True
            raise ScopedRequestBudgetExceeded(
                f"{self.scope} request budget exhausted ({self.used}/{self.max_requests})",
                scope=self.scope,
                used=self.used,
                limit=self.max_requests,
                graceful=bool(getattr(self, "graceful_stop", False)),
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
