"""Test helper: a System1 adapter whose ONE vision call is scripted (no network).

System 1 is now a single provider-agnostic vision call resolved through the
user's fast model tier. Tests that exercise the ``computer`` tool's
ground/vet paths script that call instead of a vendor HTTP endpoint.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from local_operator.computer_use.system1 import System1VisualAdapter


class FakeVisionSpec:
    """The resolved fast-tier model the adapter would call."""

    provider = "test"
    model_id = "fast-vision"


def stub_adapter(
    reply: Any,
    *,
    config_dir: Any = None,
    session_id: str | None = None,
) -> System1VisualAdapter:
    """An adapter returning ``reply`` (a dict, or a zero-arg callable) from its vision call."""
    adapter = System1VisualAdapter(config_dir=config_dir, session_id=session_id)
    adapter._vision_model_spec = lambda: FakeVisionSpec()  # type: ignore[method-assign]

    async def _fake_run_vision_json(
        *,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], float | None, str | None]:
        del system_prompt, user_prompt, image_bytes, mime_type, timeout_s
        payload = reply() if isinstance(reply, Callable) else reply
        return payload, [{"vendor": FakeVisionSpec.provider}], None, None

    adapter._run_vision_json = _fake_run_vision_json  # type: ignore[method-assign]
    return adapter
