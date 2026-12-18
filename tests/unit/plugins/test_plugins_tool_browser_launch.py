"""The native-plugin launcher opens its service's URL; the MCP URL policy is not its business.

``plugins_tool._open_browser`` is handed the loopback ``/launch`` alias a plugin
sign-in service publishes (no OAuth query data) and shares ``open_browser_quietly``
with the MCP login flow. The URL policy for MCP authorization launches lives in
``open_authorization_url_quietly``, so this launcher must keep the generic
helper's behaviour: open what it is given, in the quiet child (it passes
``force_quiet``), with no authorization policy applied.

The real helper stays in place and only the operating-system side effects are
faked. The suite's other plugin tests replace ``_open_browser`` wholesale, which
is why a refusal added to the helper underneath it was invisible to them.
"""

from __future__ import annotations

import pytest

from local_operator.tools import plugins_tool
from tests.unit.mcp.browser_launch_recorder import record_launches


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        # The shape the service really publishes. Both policies admit it, so on
        # its own it cannot tell "no policy" from "policy applied".
        pytest.param("http://127.0.0.1:41233/launch", id="loopback-launch-alias"),
        # What can tell them apart: plain http to a non-loopback host, which the
        # MCP authorization policy refuses and a generic launcher must not.
        pytest.param("http://example.com/launch", id="non-loopback-http"),
    ],
)
async def test_native_plugin_launcher_opens_its_url_without_an_authorization_policy(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = record_launches(monkeypatch, silenced=False)

    assert await plugins_tool._open_browser(url) is True
    assert recorder.spawned == [url], "the quiet child was not handed the URL"
    assert recorder.in_process == []
