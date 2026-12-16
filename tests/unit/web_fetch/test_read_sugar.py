"""``read <url>`` sugar and its regression guard on file/spill/skill reads.

The sugar must delegate a URL to the SAME engine web_fetch uses while leaving
every existing ``read`` behaviour (file, ``spill://``, ``skill://``) untouched —
the new branch sits between the spill branch and the internal-URL branch and
must not shadow either.
"""

from __future__ import annotations

import httpx
import pytest

from local_operator.harness.types import ToolContext
from local_operator.tools import spill
from local_operator.tools.builtin import execute_read
from local_operator.web_fetch import service, tool


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv(spill.SPILL_MAX_BYTES_ENV, raising=False)
    monkeypatch.setattr(service, "_resolve_host_ips", lambda host: ["93.184.216.34"])


@pytest.fixture
def context(tmp_path) -> ToolContext:
    return ToolContext(cwd=str(tmp_path), session_id="read-sugar")


@pytest.mark.asyncio
async def test_read_url_delegates_to_fetch_engine(
    context: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``read https://…`` returns the same shape web_fetch does.

    The engine is stubbed so the test asserts the wiring (the URL reaches
    ``run_fetch`` and its result flows back through ``read``), independent of a
    live network.
    """
    called: dict[str, object] = {}

    async def _fake_run_fetch(url: str, **kwargs):
        called["url"] = url
        called["tool_name"] = kwargs.get("tool_name")
        return ("[200] https://example.com\n\nhello world", {"url": url, "cache": "miss"}, False)

    monkeypatch.setattr(tool, "run_fetch", _fake_run_fetch)
    # execute_read imports run_fetch lazily from the tool module, so patching the
    # attribute there is what the sugar branch resolves.
    result = await execute_read("t1", {"path": "https://example.com"}, None, None, context)
    assert result.is_error is False
    assert "hello world" in result.text
    assert called["url"] == "https://example.com"
    assert called["tool_name"] == "read"


@pytest.mark.asyncio
async def test_read_url_real_engine_end_to_end(
    context: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sugar drives the real engine when a transport is available — proven
    by monkeypatching the service default to disable enrichment and using a
    transport-injected run_fetch via the tool module's own path."""

    page = "<html><body><h1>Doc</h1><p>Readable content that is long enough.</p></body></html>"
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, text=page, headers={"content-type": "text/html"})
    )

    orig = tool.run_fetch

    async def _run_with_transport(url: str, **kwargs):
        kwargs.setdefault("transport", transport)
        return await orig(url, **kwargs)

    monkeypatch.setattr(tool, "run_fetch", _run_with_transport)
    monkeypatch.setattr(
        service,
        "DEFAULT_WEB_FETCH_CONFIG",
        {**service.DEFAULT_WEB_FETCH_CONFIG, "enrich": False},
    )
    result = await execute_read("t1", {"path": "https://example.com/doc"}, None, None, context)
    assert result.is_error is False
    assert "Doc" in result.text


@pytest.mark.asyncio
async def test_read_url_non_2xx_is_error_and_keeps_details(
    context: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: ``read <url>`` of a 403 comes back is_error=True AND keeps the fetch
    details (final_url/status/http_error) so the card can render the error
    treatment — the sugar's error path must not drop the structured payload."""
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            403, text="<html><body>Forbidden</body></html>", headers={"content-type": "text/html"}
        )
    )
    orig = tool.run_fetch

    async def _run_with_transport(url: str, **kwargs):
        kwargs.setdefault("transport", transport)
        return await orig(url, **kwargs)

    monkeypatch.setattr(tool, "run_fetch", _run_with_transport)
    monkeypatch.setattr(
        service,
        "DEFAULT_WEB_FETCH_CONFIG",
        {**service.DEFAULT_WEB_FETCH_CONFIG, "enrich": False},
    )
    result = await execute_read("t1", {"path": "https://walled.example/x"}, None, None, context)
    assert result.is_error is True
    assert result.text.startswith("⚠ HTTP 403 Forbidden")
    # Details survive on the error result so the card renders the error treatment.
    assert result.details is not None
    assert result.details["http_error"] is True
    assert result.details["status"] == 403


@pytest.mark.asyncio
async def test_read_file_still_works(context: ToolContext, tmp_path) -> None:
    """Regression guard: a plain file read is unaffected by the URL branch."""
    target = tmp_path / "note.txt"
    target.write_text("file body line one\nfile body line two\n", encoding="utf-8")
    result = await execute_read("t1", {"path": str(target)}, None, None, context)
    assert result.is_error is False
    assert "file body line one" in result.text


@pytest.mark.asyncio
async def test_read_spill_still_works(context: ToolContext) -> None:
    """Regression guard: ``read spill://…`` still resolves through its own path,
    not the URL branch."""
    meta = spill.get_store().write("x" * 20000, tool_name="bash", session_id="read-sugar")
    assert meta is not None
    result = await execute_read("t1", {"path": meta.handle, "range": "1-1"}, None, None, context)
    assert result.is_error is False


@pytest.mark.asyncio
async def test_read_skill_url_still_resolves(context: ToolContext) -> None:
    """Regression guard: a ``skill://`` URL routes to the internal resolver, not
    the fetch engine."""
    resolved: dict[str, str] = {}

    def _resolver(target: str) -> str:
        resolved["target"] = target
        return "skill body content"

    ctx = ToolContext(
        cwd=context.cwd,
        session_id="read-sugar",
        resolve_internal_url=_resolver,
    )
    result = await execute_read("t1", {"path": "skill://demo"}, None, None, ctx)
    assert result.is_error is False
    assert "skill body content" in result.text
    assert resolved["target"] == "skill://demo"


@pytest.mark.asyncio
async def test_read_scratchpad_url_never_reaches_the_resolver(
    context: ToolContext, tmp_path
) -> None:
    """``scratchpad://`` is served by the read tool itself, and the assertion is a
    COUNT: a test that only asserted the file's content would pass with the
    branch below the catch-all if the resolver were also made scratchpad-aware."""
    calls: list[str] = []

    def _resolver(target: str) -> str | None:
        calls.append(target)
        return "resolver body"

    pad = tmp_path / "sessions" / "s" / "scratchpad"
    ctx = ToolContext(
        cwd=context.cwd,
        session_id="read-sugar",
        scratchpad_dir=str(pad),
        resolve_internal_url=_resolver,
    )
    result = await execute_read("t1", {"path": "scratchpad://"}, None, None, ctx)
    assert result.is_error is False
    assert "0 entries" in result.text
    assert calls == []


@pytest.mark.asyncio
async def test_read_spill_wins_over_every_other_scheme(context: ToolContext) -> None:
    """Regression guard for the branch ORDER: a spill handle is expanded by this
    module even when a host also claims the scheme, because a handle's whole
    value is that it answers a RANGE — which a resolver's one-string contract
    cannot."""
    calls: list[str] = []

    def _resolver(target: str) -> str | None:
        calls.append(target)
        return "resolver body"

    meta = spill.get_store().write("y" * 20000, tool_name="bash", session_id="read-sugar")
    assert meta is not None
    ctx = ToolContext(
        cwd=context.cwd,
        session_id="read-sugar",
        resolve_internal_url=_resolver,
    )
    result = await execute_read("t1", {"path": meta.handle, "range": "1-1"}, None, None, ctx)
    assert result.is_error is False
    assert calls == []


@pytest.mark.asyncio
async def test_read_url_is_refused_when_web_fetch_is_disabled(
    context: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sugar has no createIf gate of its own, so before the per-call check
    in ``run_fetch`` a user who turned fetching OFF still had every URL
    fetched through ``read``. "Disabled" now means no fetching through any
    spelling, and the refusal is the same sentence ``web_fetch`` gives."""
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    service.set_fetch_enabled(ConfigManager(config_dir()), False)
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, text="<p>never</p>", headers={"content-type": "text/html"})
    )
    orig = tool.run_fetch

    async def _run_with_transport(url: str, **kwargs):
        kwargs.setdefault("transport", transport)
        return await orig(url, **kwargs)

    monkeypatch.setattr(tool, "run_fetch", _run_with_transport)
    result = await execute_read("t1", {"path": "https://example.com"}, None, None, context)
    assert result.is_error is True
    assert result.text == tool.WEB_FETCH_DISABLED_MESSAGE


@pytest.mark.asyncio
async def test_read_url_refused_when_web_fetch_omitted_from_inventory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``read http(s)://...`` must refuse when ``allow_web_fetch=False`` (i.e.
    ``web_fetch`` is not in the session's active tool inventory) without ever
    invoking ``run_fetch``, while normal file, spill, scratchpad, and skill
    reads keep working."""

    async def _boom(*_args, **_kwargs):
        raise AssertionError("run_fetch must not be called when web_fetch is excluded")

    monkeypatch.setattr(tool, "run_fetch", _boom)

    pad = tmp_path / "sessions" / "s" / "scratchpad"
    ctx = ToolContext(
        cwd=str(tmp_path),
        session_id="read-no-fetch",
        allow_web_fetch=False,
        scratchpad_dir=str(pad),
        resolve_internal_url=lambda target: "skill content" if target == "skill://demo" else None,
    )

    for url in ("https://example.com", "http://example.com/path", "HTTPS://example.com/upper"):
        result = await execute_read("t-refuse", {"path": url}, None, None, ctx)
        assert result.is_error is True, url
        assert "web_fetch" in result.text
        assert result.details is None

    # Local file read still succeeds.
    note = tmp_path / "local.txt"
    note.write_text("local file ok\n", encoding="utf-8")
    file_res = await execute_read("t-file", {"path": str(note)}, None, None, ctx)
    assert file_res.is_error is False
    assert "local file ok" in file_res.text

    # Spill, scratchpad, and skill reads still succeed.
    meta = spill.get_store().write("z" * 20000, tool_name="bash", session_id="read-no-fetch")
    assert meta is not None
    spill_res = await execute_read(
        "t-spill", {"path": meta.handle, "range": "1-1"}, None, None, ctx
    )
    assert spill_res.is_error is False

    pad_res = await execute_read("t-pad", {"path": "scratchpad://"}, None, None, ctx)
    assert pad_res.is_error is False

    skill_res = await execute_read("t-skill", {"path": "skill://demo"}, None, None, ctx)
    assert skill_res.is_error is False
    assert "skill content" in skill_res.text


@pytest.mark.asyncio
async def test_session_tools_inventory_guards_read_url_sugar(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end through ``sdk.open_session`` (the same ``set_tool_inventory``
    enforcement ``--tools`` uses): omitting ``web_fetch`` refuses ``read <url>``
    while keeping file reads working; including ``web_fetch`` allows it."""
    from typing import Any, cast

    from local_operator import agent_shell, sdk
    from local_operator.session.spec import ApprovalPolicy, SessionRoots, SessionSpec

    home = tmp_path / "home"
    cfg_dir = home / ".local-operator"
    agent_home = home / "local-operator-home"
    workspace = home / "ws"
    for directory in (cfg_dir, agent_home, workspace):
        directory.mkdir(parents=True, exist_ok=True)
    sample = workspace / "hello.txt"
    sample.write_text("workspace content\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(agent_shell.AGENT_SHELL_ENV, raising=False)
    monkeypatch.delenv(agent_shell.MAY_DELEGATE_ENV, raising=False)
    monkeypatch.delenv(agent_shell.ALLOW_NESTED_SESSION_ENV, raising=False)
    roots = SessionRoots(
        config_dir=cfg_dir,
        agent_home=agent_home,
        cwd=workspace,
        allow_volatile=True,
    )
    monkeypatch.setattr(
        "local_operator.mcp.config.load_all_mcp_configs",
        lambda cwd, boundary=None: ({}, {}),
    )

    called_urls: list[str] = []

    async def _fake_run_fetch(url: str, **kwargs):
        called_urls.append(url)
        return (f"[200] {url}\n\nfetched ok", {"url": url, "cache": "miss"}, False)

    monkeypatch.setattr(tool, "run_fetch", _fake_run_fetch)

    # Restricted session: --tools read,edit,write,grep,glob (omits web_fetch).
    async with sdk.open_session(
        SessionSpec(
            hosting="test",
            model="mock",
            tools=("read", "edit", "write", "grep", "glob"),
            approvals=ApprovalPolicy.auto(),
        ),
        roots=roots,
    ) as restricted:
        sess = cast(Any, restricted)
        assert "web_fetch" not in {t.name for t in sess._tools}
        ctx = sess._build_tool_context()
        assert ctx.allow_web_fetch is False

        read_tool = next(t for t in sess._tools if t.name == "read")
        refused = await read_tool.execute("r-url", {"path": "https://example.com"}, None, None, ctx)
        assert refused.is_error is True
        assert "web_fetch" in refused.text
        assert called_urls == []

        allowed_file = await read_tool.execute("r-file", {"path": str(sample)}, None, None, ctx)
        assert allowed_file.is_error is False
        assert "workspace content" in allowed_file.text

    # Session WITH web_fetch in its active inventory still allows read <url>.
    async with sdk.open_session(
        SessionSpec(
            hosting="test",
            model="mock",
            tools=("read", "web_fetch"),
            approvals=ApprovalPolicy.auto(),
        ),
        roots=roots,
    ) as with_fetch:
        sess_ok = cast(Any, with_fetch)
        assert "web_fetch" in {t.name for t in sess_ok._tools}
        ctx_ok = sess_ok._build_tool_context()
        assert ctx_ok.allow_web_fetch is True

        read_tool_ok = next(t for t in sess_ok._tools if t.name == "read")
        fetched = await read_tool_ok.execute(
            "r-url-ok", {"path": "https://example.com/ok"}, None, None, ctx_ok
        )
        assert fetched.is_error is False
        assert "fetched ok" in fetched.text
        assert called_urls == ["https://example.com/ok"]
