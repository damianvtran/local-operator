"""Local Operator Computer native companion integration (``proto: 1``).

Provides:
* :mod:`state`: Atomic ``0700``/``0600`` ``host.json`` discovery and liveness.
* :mod:`protocol`: Strict ``proto: 1`` wire envelopes, actions, and exact
  ``FrameGeometry`` coordinate mapping.
* :mod:`backend`: Authenticated loopback HTTP/1.1 client with no-replay safety.
* :mod:`policy`: Default-deny signed per-app approvals, hard non-overridable
  security deny-list, and V7 voice-never-approves enforcement.
* :mod:`trajectory`: Append-only redacted JSONL trajectory store without base64.
* :mod:`worker`: ``run_subagent``-backed steerable ``ComputerUseWorkerController``.
* :mod:`tool`: Builtin ``computer`` tool with per-action Guardrails verification.
* :mod:`cli`: ``lop computer`` subcommand group.
"""

from __future__ import annotations

from local_operator.computer_use.backend import (
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
    ComputerPreDeliveryFailure,
    default_staged_companion_path,
    release_session_lease_best_effort,
    verify_staged_companion,
)
from local_operator.computer_use.policy import (
    AppApprovalGrant,
    ComputerPolicyStore,
    PolicyDecision,
    PolicyError,
    VoiceApprovalForbiddenError,
    is_hard_denied_app,
    is_hard_denied_node,
)
from local_operator.computer_use.protocol import (
    PROTO_VERSION,
    ErrorCode,
    FrameGeometry,
    Observation,
    Receipt,
    Target,
    canonical_computer_key,
    map_model_visible_axis,
)
from local_operator.computer_use.state import (
    ComputerHostState,
    Liveness,
    advertisable,
    available,
    liveness,
    publish,
    read,
    remove,
    state_path,
)
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.trajectory import (
    ScreenshotArtifactRef,
    TrajectoryEvent,
    TrajectoryQueryResult,
    TrajectoryStore,
)
from local_operator.computer_use.worker import (
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)

__all__ = [
    "PROTO_VERSION",
    "AppApprovalGrant",
    "ComputerHostClient",
    "ComputerHostError",
    "ComputerHostState",
    "ComputerHostUnreachable",
    "ComputerPolicyStore",
    "ComputerPreDeliveryFailure",
    "ComputerUseWorkerController",
    "ComputerUseWorkerRecord",
    "ErrorCode",
    "FrameGeometry",
    "Liveness",
    "Observation",
    "PolicyDecision",
    "PolicyError",
    "Receipt",
    "ScreenshotArtifactRef",
    "Target",
    "TrajectoryEvent",
    "TrajectoryQueryResult",
    "TrajectoryStore",
    "VoiceApprovalForbiddenError",
    "advertisable",
    "available",
    "build_computer_tool",
    "canonical_computer_key",
    "default_staged_companion_path",
    "is_hard_denied_app",
    "is_hard_denied_node",
    "liveness",
    "map_model_visible_axis",
    "publish",
    "read",
    "release_session_lease_best_effort",
    "remove",
    "state_path",
    "verify_staged_companion",
]
