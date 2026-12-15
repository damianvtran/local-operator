"""Bounded MCP connection evidence for desktop, independent of retry/auth policy."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class ConnectionFailure:
    kind: Literal["provider", "network"]
    http_status: int | None = None

    @classmethod
    def from_http(cls, status: object) -> ConnectionFailure | None:
        if type(status) is int and (status in (408, 429) or 500 <= status <= 599):
            return cls("provider", status)
        return None

    @classmethod
    def from_wire(cls, value: object) -> ConnectionFailure | None:
        # A session overlay comes from another process. Rebuild it; never forward
        # a reason phrase, response body, endpoint or arbitrary extra fields.
        if not isinstance(value, dict) or value.get("kind") not in ("provider", "network"):
            return None
        if "http_status" in value:
            return cls.from_http(value["http_status"]) if value["kind"] == "provider" else None
        return cls(value["kind"])


def failure_for(manager: Any, name: str) -> ConnectionFailure | None:
    """Older/reduced hosts without the diagnostic still return the original shape."""
    read = getattr(manager, "connection_failure", None)
    failure = read(name) if callable(read) else None
    return failure if isinstance(failure, ConnectionFailure) else None


def failure_fields(failure: ConnectionFailure | None) -> dict[str, dict[str, str | int]]:
    if failure is None:
        return {}
    fields: dict[str, str | int] = {"kind": failure.kind}
    if failure.http_status is not None:
        fields["http_status"] = failure.http_status
    return {"connection_failure": fields}


@dataclass
class ConnectObservation:
    """Shared only by the tasks of one dial, including httpx and OAuth children.

    The SDK can replace the real error with a bare cancellation. Capture evidence
    before that boundary, not by scraping the exception or keying it by URL (two
    concurrent sessions can dial the same URL). Publish only at the failed exit.
    """

    endpoint_status: int | None = None
    refresh: ConnectionFailure | None = None
    recovery: ConnectionFailure | None = None
    local_failure: bool = False
    sse: bool = False

    def tracks(self, request: Any) -> bool:
        # SSE connects via GET; streamable HTTP dials and lists tools via POST.
        method = getattr(request, "method", None)
        return method == "POST" or (self.sse and method == "GET")


CONNECT_OBSERVATION: ContextVar[ConnectObservation | None] = ContextVar(
    "mcp_connect_observation", default=None
)
