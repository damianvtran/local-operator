"""Local Operator Computer native companion integration (``proto: 1``).

Provides:
* :mod:`state`: Atomic ``0700``/``0600`` ``host.json`` discovery and liveness.
* :mod:`protocol`: Strict ``proto: 1`` wire envelopes, actions, and exact
  ``FrameGeometry`` coordinate mapping.
* :mod:`backend`: Authenticated loopback HTTP/1.1 client with no-replay safety.
* :mod:`policy`: Blanket app access with user-managed app block list,
  companion self-protection, secure-field redaction, and V7
  voice-never-modifies-policy enforcement.
* :mod:`trajectory`: Append-only redacted JSONL trajectory store without base64.
* :mod:`worker`: ``run_subagent``-backed steerable ``ComputerUseWorkerController``.
* :mod:`tool`: Builtin ``computer`` tool with per-action Guardrails verification.
* :mod:`cli`: ``lop computer`` subcommand group.

Exports are resolved lazily via PEP 562 ``__getattr__`` so importing lightweight
submodules (such as ``local_operator.computer_use.cli`` during CLI parser setup)
never pulls ``pydantic``, ``httpx``, or ``harness.types`` onto the startup path.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from local_operator.computer_use.backend import (  # noqa: F401
        ComputerHostClient,
        ComputerHostError,
        ComputerHostUnreachable,
        ComputerPreDeliveryFailure,
        default_staged_companion_path,
        discover_companion_path,
        release_session_lease_best_effort,
        verify_staged_companion,
    )
    from local_operator.computer_use.policy import (  # noqa: F401
        ComputerPolicyStore,
        PolicyDecision,
        PolicyError,
        VoiceApprovalForbiddenError,
        VoicePolicyForbiddenError,
        is_hard_denied_app,
        is_hard_denied_node,
    )
    from local_operator.computer_use.protocol import (  # noqa: F401
        PROTO_VERSION,
        CursorMode,
        CursorStateParams,
        DirectEvent,
        DirectEventKind,
        DirectEventsParams,
        ErrorCode,
        FrameGeometry,
        Observation,
        Receipt,
        Target,
        VoiceLatencyMetrics,
        canonical_computer_key,
        map_model_visible_axis,
        remap_action_for_host_space,
    )
    from local_operator.computer_use.state import (  # noqa: F401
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
    from local_operator.computer_use.system1 import (  # noqa: F401
        ActionVetResult,
        NormalizedBox,
        System1VisualAdapter,
        VisualGroundingResult,
    )
    from local_operator.computer_use.tool import build_computer_tool  # noqa: F401
    from local_operator.computer_use.trajectory import (  # noqa: F401
        ScreenshotArtifactRef,
        TrajectoryEvent,
        TrajectoryQueryResult,
        TrajectoryStore,
    )
    from local_operator.computer_use.worker import (  # noqa: F401
        ComputerUseWorkerController,
        ComputerUseWorkerRecord,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "ComputerHostClient": ("local_operator.computer_use.backend", "ComputerHostClient"),
    "ComputerHostError": ("local_operator.computer_use.backend", "ComputerHostError"),
    "ComputerHostUnreachable": ("local_operator.computer_use.backend", "ComputerHostUnreachable"),
    "ComputerPreDeliveryFailure": (
        "local_operator.computer_use.backend",
        "ComputerPreDeliveryFailure",
    ),
    "default_staged_companion_path": (
        "local_operator.computer_use.backend",
        "default_staged_companion_path",
    ),
    "discover_companion_path": (
        "local_operator.computer_use.backend",
        "discover_companion_path",
    ),
    "release_session_lease_best_effort": (
        "local_operator.computer_use.backend",
        "release_session_lease_best_effort",
    ),
    "verify_staged_companion": ("local_operator.computer_use.backend", "verify_staged_companion"),
    "ComputerPolicyStore": ("local_operator.computer_use.policy", "ComputerPolicyStore"),
    "PolicyDecision": ("local_operator.computer_use.policy", "PolicyDecision"),
    "PolicyError": ("local_operator.computer_use.policy", "PolicyError"),
    "VoiceApprovalForbiddenError": (
        "local_operator.computer_use.policy",
        "VoiceApprovalForbiddenError",
    ),
    "VoicePolicyForbiddenError": (
        "local_operator.computer_use.policy",
        "VoicePolicyForbiddenError",
    ),
    "is_hard_denied_app": ("local_operator.computer_use.policy", "is_hard_denied_app"),
    "is_hard_denied_node": ("local_operator.computer_use.policy", "is_hard_denied_node"),
    "PROTO_VERSION": ("local_operator.computer_use.protocol", "PROTO_VERSION"),
    "CursorMode": ("local_operator.computer_use.protocol", "CursorMode"),
    "CursorStateParams": ("local_operator.computer_use.protocol", "CursorStateParams"),
    "DirectEvent": ("local_operator.computer_use.protocol", "DirectEvent"),
    "DirectEventKind": ("local_operator.computer_use.protocol", "DirectEventKind"),
    "DirectEventsParams": ("local_operator.computer_use.protocol", "DirectEventsParams"),
    "ErrorCode": ("local_operator.computer_use.protocol", "ErrorCode"),
    "FrameGeometry": ("local_operator.computer_use.protocol", "FrameGeometry"),
    "Observation": ("local_operator.computer_use.protocol", "Observation"),
    "Receipt": ("local_operator.computer_use.protocol", "Receipt"),
    "Target": ("local_operator.computer_use.protocol", "Target"),
    "VoiceLatencyMetrics": ("local_operator.computer_use.protocol", "VoiceLatencyMetrics"),
    "canonical_computer_key": ("local_operator.computer_use.protocol", "canonical_computer_key"),
    "map_model_visible_axis": ("local_operator.computer_use.protocol", "map_model_visible_axis"),
    "remap_action_for_host_space": (
        "local_operator.computer_use.protocol",
        "remap_action_for_host_space",
    ),
    "ActionVetResult": ("local_operator.computer_use.system1", "ActionVetResult"),
    "NormalizedBox": ("local_operator.computer_use.system1", "NormalizedBox"),
    "System1VisualAdapter": ("local_operator.computer_use.system1", "System1VisualAdapter"),
    "VisualGroundingResult": ("local_operator.computer_use.system1", "VisualGroundingResult"),
    "ComputerHostState": ("local_operator.computer_use.state", "ComputerHostState"),
    "Liveness": ("local_operator.computer_use.state", "Liveness"),
    "advertisable": ("local_operator.computer_use.state", "advertisable"),
    "available": ("local_operator.computer_use.state", "available"),
    "liveness": ("local_operator.computer_use.state", "liveness"),
    "publish": ("local_operator.computer_use.state", "publish"),
    "read": ("local_operator.computer_use.state", "read"),
    "remove": ("local_operator.computer_use.state", "remove"),
    "state_path": ("local_operator.computer_use.state", "state_path"),
    "build_computer_tool": ("local_operator.computer_use.tool", "build_computer_tool"),
    "ScreenshotArtifactRef": ("local_operator.computer_use.trajectory", "ScreenshotArtifactRef"),
    "TrajectoryEvent": ("local_operator.computer_use.trajectory", "TrajectoryEvent"),
    "TrajectoryQueryResult": ("local_operator.computer_use.trajectory", "TrajectoryQueryResult"),
    "TrajectoryStore": ("local_operator.computer_use.trajectory", "TrajectoryStore"),
    "ComputerUseWorkerController": (
        "local_operator.computer_use.worker",
        "ComputerUseWorkerController",
    ),
    "ComputerUseWorkerRecord": ("local_operator.computer_use.worker", "ComputerUseWorkerRecord"),
}

__all__ = [
    "PROTO_VERSION",
    "ActionVetResult",
    "ComputerHostClient",
    "ComputerHostError",
    "ComputerHostState",
    "ComputerHostUnreachable",
    "ComputerPolicyStore",
    "ComputerPreDeliveryFailure",
    "ComputerUseWorkerController",
    "ComputerUseWorkerRecord",
    "CursorMode",
    "CursorStateParams",
    "DirectEvent",
    "DirectEventKind",
    "DirectEventsParams",
    "ErrorCode",
    "FrameGeometry",
    "Liveness",
    "NormalizedBox",
    "Observation",
    "PolicyDecision",
    "PolicyError",
    "Receipt",
    "ScreenshotArtifactRef",
    "System1VisualAdapter",
    "Target",
    "TrajectoryEvent",
    "TrajectoryQueryResult",
    "TrajectoryStore",
    "VisualGroundingResult",
    "VoiceApprovalForbiddenError",
    "VoiceLatencyMetrics",
    "VoicePolicyForbiddenError",
    "advertisable",
    "available",
    "build_computer_tool",
    "canonical_computer_key",
    "default_staged_companion_path",
    "discover_companion_path",
    "is_hard_denied_app",
    "is_hard_denied_node",
    "liveness",
    "map_model_visible_axis",
    "publish",
    "read",
    "release_session_lease_best_effort",
    "remap_action_for_host_space",
    "remove",
    "state_path",
    "verify_staged_companion",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
