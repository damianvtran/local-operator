"""Real SDK owner, native Bedrock bytes and event-stream frames; no network."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import signal
import socket
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from local_operator import sdk
from tests.unit.providers.bedrock import eventstream as es
from tests.unit.session.test_request_observation_sdk import scratch as shared_scratch

# Register the cohort's existing isolated-root fixture in this pytest module.
scratch = shared_scratch

MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
SONNET_MODEL = "us.anthropic.claude-sonnet-5-5"
KEY_ID = "AKIA" + "X" * 16
SIGNING_SECRET = "synthetic-local-signing-input"


def frames(
    *,
    tool: tuple[str, dict[str, Any]] | None = None,
    write: bool = False,
    read: bool = False,
    text: str = "done",
    served_model: str | None = None,
    signature: str | None = None,
) -> list[dict[str, Any]]:
    blocks: list[list[dict[str, Any]]] = []
    if signature is not None:
        blocks.append(
            [
                {
                    "type": "content_block_start",
                    "content_block": {"type": "thinking", "thinking": "fixture thought"},
                },
                {
                    "type": "content_block_delta",
                    "delta": {"type": "signature_delta", "signature": signature},
                },
                {"type": "content_block_stop"},
            ]
        )
    if tool is not None:
        name, args = tool
        blocks.append(
            [
                {
                    "type": "content_block_start",
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_" + hashlib.sha256(json.dumps(args).encode()).hexdigest()[:12],
                        "name": name,
                        "input": {},
                    },
                },
                {
                    "type": "content_block_delta",
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(args),
                    },
                },
                {"type": "content_block_stop"},
            ]
        )
    usage: dict[str, Any] = {"input_tokens": 35}
    if write:
        usage.update(
            cache_creation_input_tokens=2000, cache_creation={"ephemeral_5m_input_tokens": 2000}
        )
    if read:
        usage["cache_read_input_tokens"] = 2000
    events = es.anthropic_events(
        text=text,
        usage=usage,
        extra_blocks=blocks,
        stop_reason="tool_use" if tool else "end_turn",
    )
    if served_model is not None:
        events[0]["message"]["model"] = served_model
    return events


class NativeWire:
    def __init__(self) -> None:
        self.bytes: list[bytes] = []
        self.responses: list[list[dict[str, Any]] | bytes] = []
        self.hosts: list[str] = []
        self.signers: list[str] = []
        self.remote_denials: list[str] = []

    async def send(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "not-connected.invalid":
            self.remote_denials.append(request.method)
            return httpx.Response(404, request=request)
        assert request.url.host in {
            "bedrock-runtime.us-west-2.amazonaws.com",
            "bedrock-runtime.us-east-1.amazonaws.com",
        }, request.url
        self.hosts.append(request.url.host)
        auth = request.headers.get("Authorization", "")
        self.signers.append(auth.removeprefix("AWS4-HMAC-SHA256 Credential=").split("/", 1)[0])
        assert request.url.path.endswith("/invoke-with-response-stream"), request.url
        self.bytes.append(await request.aread())
        assert self.responses, "unplanned native request"
        events = self.responses.pop(0)
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.amazon.eventstream"},
            content=events if isinstance(events, bytes) else es.stream_bytes(events),
            request=request,
        )


def patch_native(monkeypatch: pytest.MonkeyPatch) -> NativeWire:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("LOP_BEDROCK_AUTH", "ambient")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", KEY_ID)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SIGNING_SECRET)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    from local_operator.providers.bedrock.auth import reset_session_cache

    reset_session_cache()
    # Avoid even background fixture traffic; only AF_UNIX in-process/session
    # coordination is allowed. The captured wire is below the native encoder.
    connect = socket.socket.connect

    def local_connect(sock: socket.socket, address: Any) -> None:
        assert sock.family == socket.AF_UNIX, f"outbound socket: {address}"
        connect(sock, address)

    def no_dns(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"outbound DNS: {args}")

    monkeypatch.setattr(socket.socket, "connect", local_connect)
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    wire = NativeWire()

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        return await wire.send(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return wire


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> NativeWire:
    return patch_native(monkeypatch)


def tools(body: bytes) -> list[dict[str, Any]]:
    return json.loads(body)["tools"]


def options(scratch: Any, **overrides: Any) -> sdk.SessionSpec:
    return replace(
        sdk.SessionSpec(hosting="bedrock", model=MODEL, world_root=scratch.cwd_path),
        **overrides,
    )


async def seed(
    scratch: Any,
    native: NativeWire,
    *,
    write: bool = True,
    reply: list[dict[str, Any]] | bytes | None = None,
    expect_receipt: bool | None = None,
) -> tuple[str, Path]:
    # Activate through the shipped resolver, not an internal setter.
    native.responses.extend(
        [
            frames(tool=("read", {"path": "tool://library"})),
            frames(),
            reply if reply is not None else frames(write=write, read=not write),
        ]
    )
    async with sdk.open_session(options(scratch), roots=scratch, warm_tool_prefix=True) as owner:
        await owner.prompt("read the tool documentation")
        await owner.prompt("settled")
        owner_id = owner.session_id
    assert len(native.bytes) == 3 and not native.responses
    assert "library" in [tool["name"] for tool in tools(native.bytes[-1])]
    receipt = scratch.config_path / "sessions" / owner_id / "sdk-warm-tool-prefix.json"
    assert receipt.is_file() is (write if expect_receipt is None else expect_receipt), receipt
    return owner_id, receipt


def raw_tools(body: bytes) -> bytes:
    # Slice what the real encoder emitted; comparing parsed dicts alone loses
    # schema field order and would miss a provider cache-prefix regression.
    start = body.decode().index('"tools":') + len('"tools":')
    text = body.decode()[start:].lstrip()
    _, end = json.JSONDecoder().raw_decode(text)
    return text[:end].encode()


def blocks(body: bytes) -> list[tuple[str, dict[str, Any], Any]]:
    obj = json.loads(body)
    rows = [("tool", x) for x in obj["tools"]] + [("system", x) for x in obj["system"]]
    rows += [(msg["role"], x) for msg in obj["messages"] for x in msg["content"]]
    return [
        (kind, {k: v for k, v in row.items() if k != "cache_control"}, row.get("cache_control"))
        for kind, row in rows
    ]


def prefix(left: bytes, right: bytes) -> tuple[int, int, int]:
    old = blocks(left)
    shared = marks = 0
    for a, b in zip(old, blocks(right)):
        if a[:2] != b[:2]:
            break
        shared += 1
        marks += a[2] is not None
    return shared, len(old), marks


async def reopen(scratch: Any, owner_id: str, native: NativeWire, *, enabled: bool) -> None:
    native.responses.extend([frames(read=True), frames(read=True)])
    async with sdk.open_session(
        options(scratch, resume=owner_id), roots=scratch, warm_tool_prefix=enabled
    ) as owner:
        assert owner.session_id == owner_id
        await owner.prompt("reopen")
        await owner.prompt("continuation")
    assert not native.responses


@pytest.mark.parametrize(
    "case",
    [
        "no-delta",
        "no-stop",
        "cut-frame",
        "trailing-partial",
        "duplicate-block",
        "wrong-model",
        "error",
        "1h",
        "aggregate",
    ],
)
@pytest.mark.asyncio
async def test_ineligible_native_response_never_mints_hint(
    scratch: Any, native: NativeWire, case: str
) -> None:
    events = frames(write=True)
    reply: list[dict[str, Any]] | bytes
    if case == "no-delta":
        reply = events[:-2]
    elif case == "no-stop":
        reply = events[:-1]
    elif case == "cut-frame":
        reply = es.stream_bytes(events)[:-2]
    elif case == "trailing-partial":
        reply = es.stream_bytes(events) + es.chunk({"type": "ping"})[:-2]
    elif case == "duplicate-block":
        # Replay a completed block before the otherwise valid terminal frames.
        reply = events[:-2] + events[1:-2] + events[-2:]
    elif case == "error":
        reply = es.stream_bytes(events[:-1]) + es.exception(
            "validationException", "fixture refusal"
        )
    else:
        start = events[0]["message"]
        if case == "wrong-model":
            start["model"] = "claude-opus-4-6"
        elif case == "1h":
            start["usage"]["cache_creation"] = {"ephemeral_1h_input_tokens": 2000}
        elif case == "aggregate":
            start["usage"].pop("cache_creation")
        reply = events
    owner_id, _ = await seed(scratch, native, reply=reply, expect_receipt=False)
    await reopen(scratch, owner_id, native, enabled=True)
    assert all(raw_tools(body) == raw_tools(native.bytes[0]) for body in native.bytes[-2:])


@pytest.mark.asyncio
async def test_error_and_read_only_retry_do_not_combine_native_write_proof(
    scratch: Any,
    native: NativeWire,
) -> None:
    # Failure before visible text is allowed to retry in the real failover
    # driver. Its reported write cannot be combined with the retry's terminal.
    native.responses.extend(
        [
            frames(tool=("read", {"path": "tool://library"})),
            frames(),
            es.chunk(frames(write=True)[0])
            + es.exception("internalServerException", "fixture retry"),
            frames(read=True),
        ]
    )
    async with sdk.open_session(options(scratch), roots=scratch, warm_tool_prefix=True) as owner:
        await owner.prompt("read the tool documentation")
        await owner.prompt("settled")
        receipt = scratch.config_path / "sessions" / owner.session_id / "sdk-warm-tool-prefix.json"
    assert len(native.bytes) == 4 and not native.responses
    assert raw_tools(native.bytes[2]) == raw_tools(native.bytes[3])
    assert not receipt.exists()
    await reopen(scratch, receipt.parent.name, native, enabled=True)
    assert all(raw_tools(body) == raw_tools(native.bytes[0]) for body in native.bytes[-2:])


@pytest.mark.asyncio
async def test_viewer_cannot_opt_in_at_runtime(scratch: Any) -> None:
    # The viewer overload rejects this statically; an untyped caller should
    # get the same SDK refusal before any lookup/attach, not an inert flag.
    open_untyped = cast(Any, sdk.open_session)
    with pytest.raises(sdk.SessionSpecError, match="warm_tool_prefix"):
        async with open_untyped(
            sdk.SessionSpec(resume="abc123def456"),
            roots=scratch,
            mode="attach",
            warm_tool_prefix=True,
        ):
            pytest.fail("viewer accepted the owner-only flag")


@pytest.mark.parametrize("mode", ["bearer", "temporary", "endpoint-override"])
@pytest.mark.asyncio
async def test_unattested_credential_cannot_mint_hint(
    scratch: Any,
    native: NativeWire,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    from local_operator.providers.bedrock.connection import ENDPOINT_OVERRIDE_ENV

    signer = KEY_ID
    if mode == "bearer":
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "fixture-bearer")
        signer = "Bearer fixture-bearer"
    elif mode == "temporary":
        signer = "ASIA" + "X" * 16
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", signer)
        monkeypatch.setenv("AWS_SESSION_TOKEN", "fixture-temporary-session")
    else:
        monkeypatch.setenv(ENDPOINT_OVERRIDE_ENV, "https://bedrock-runtime.us-west-2.amazonaws.com")
    owner_id, _ = await seed(scratch, native, expect_receipt=False)
    assert native.signers[-1] == signer
    await reopen(scratch, owner_id, native, enabled=True)
    assert all(raw_tools(body) == raw_tools(native.bytes[0]) for body in native.bytes[-2:])


@pytest.mark.asyncio
async def test_conflicting_reported_model_drops_offer_after_first_response(
    scratch: Any,
    native: NativeWire,
) -> None:
    owner_id, receipt = await seed(scratch, native)
    original = receipt.read_bytes()
    reply = frames(write=True)
    reply[0]["message"]["model"] = "claude-opus-4-6"
    native.responses.extend([reply, frames(read=True)])
    async with sdk.open_session(
        options(scratch, resume=owner_id), roots=scratch, warm_tool_prefix=True
    ) as owner:
        await owner.prompt("the dispatch cannot know the future reply's reported model")
        await owner.prompt("do not offer it after the contradiction")
    assert raw_tools(native.bytes[-2]) == raw_tools(native.bytes[2])
    assert raw_tools(native.bytes[-1]) == raw_tools(native.bytes[0])
    assert receipt.read_bytes() == original


@pytest.mark.parametrize("change", ["region", "credential", "bearer", "deadline", "policy"])
@pytest.mark.asyncio
async def test_bound_hint_rechecked_at_send(
    scratch: Any, native: NativeWire, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from local_operator.providers.bedrock.auth import reset_session_cache
    from local_operator.providers.bedrock.client import BedrockAnthropicClient
    from local_operator.session import warm_tool_prefix as warm

    owner_id, receipt = await seed(scratch, native)
    if change == "region":
        monkeypatch.setenv("AWS_REGION", "us-east-1")
    elif change == "credential":
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA" + "Y" * 16)
        reset_session_cache()
    elif change == "bearer":
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "fixture-bearer")
    resolve = BedrockAnthropicClient._resolve
    owner_session: Any = None

    async def refuse(*args: Any, **kwargs: Any) -> bool:
        return False

    async def changed_resolution(client: Any, key: Any) -> Any:
        auth = await resolve(client, key)
        if change == "deadline":
            record = json.loads(receipt.read_bytes())
            monkeypatch.setattr(
                warm,
                "_clock",
                lambda: (
                    record["wall_ms"] + warm._TTL_MS,
                    record["monotonic_ms"] + warm._TTL_MS,
                ),
            )
        elif change == "policy":
            owner_session._request_approval = refuse
            owner_session._tools = [tool for tool in owner_session._tools if tool.name == "read"]
        return auth

    monkeypatch.setattr(BedrockAnthropicClient, "_resolve", changed_resolution)
    native.responses.extend([frames(read=True), frames(read=True)])
    async with sdk.open_session(
        options(scratch, resume=owner_id), roots=scratch, warm_tool_prefix=True
    ) as owner:
        owner_session = owner
        await owner.prompt("reopen")
        activated = set(owner_session._activated_tools)
        await owner.prompt("continuation")
    if change == "region":
        assert native.hosts[-1] == "bedrock-runtime.us-east-1.amazonaws.com"
    elif change == "credential":
        assert native.signers[-1] == "AKIA" + "Y" * 16 != native.signers[2]
    elif change == "bearer":
        assert native.signers[-1] == "Bearer fixture-bearer"
    assert all("library" not in [t["name"] for t in tools(body)] for body in native.bytes[-2:])
    assert "library" not in activated


def snapshot_owner(config_dir: Path, owner_id: str, name: str) -> Path:
    # Startup maintenance scans every transcript under sessions/, even a copy
    # with a different name. Keep the A/B backup outside that sweep so it
    # stays untouched until restore. On the source, a sidecar writer can
    # rename its staging file between scandir and copy. Only published JSON
    # belongs in the snapshot. Leave errors copying those files visible.
    snapshot = config_dir / name
    shutil.copytree(
        config_dir / "sessions" / owner_id, snapshot, ignore=shutil.ignore_patterns("*.json.*.tmp")
    )
    return snapshot


@pytest.mark.asyncio
async def test_owner_reopen_publication(scratch: Any, native: NativeWire) -> None:
    owner_id, receipt = await seed(scratch, native)
    previous, settled = native.bytes[0], native.bytes[2]
    original = receipt.read_bytes()
    assert set(json.loads(original)) == {
        "version",
        "scope",
        "publication",
        "wall_ms",
        "monotonic_ms",
    }
    assert len(original) < 512 and all(
        value not in original for value in (b"library", KEY_ID.encode(), SIGNING_SECRET.encode())
    )
    assert native.signers[2] == KEY_ID
    assert receipt.stat().st_mode & 0o777 == 0o600

    # A/B must start from the same closed journal, not from A's continuation.
    # Keep the logical path/owner unchanged; move only this fixture's result.
    closed_head = snapshot_owner(scratch.config_path, owner_id, "warm-evidence-closed-head")
    await reopen(scratch, owner_id, native, enabled=False)
    baseline = native.bytes[3]
    assert raw_tools(baseline) == raw_tools(previous)
    receipt.parent.rename(scratch.config_path / "warm-evidence-cold-result")
    shutil.copytree(closed_head, receipt.parent)
    await reopen(scratch, owner_id, native, enabled=True)
    warm, next_turn = native.bytes[5:7]
    assert raw_tools(warm) == raw_tools(next_turn) == raw_tools(settled)
    base_prefix, warm_prefix = prefix(settled, baseline), prefix(settled, warm)
    print(
        f"native body bytes: settled={len(settled)}, baseline={len(baseline)}, warm={len(warm)}; "
        f"ordered shared blocks (count/old/marked): baseline={base_prefix}, warm={warm_prefix}; "
        f"receipt bytes={len(original)}"
    )
    assert warm_prefix[0] > base_prefix[0]
    assert warm_prefix[2] > 0
    assert all(mark.get("ttl", "5m") == "5m" for _, _, mark in blocks(warm) if mark)
    assert receipt.read_bytes() == original  # no TTL renewal from reopen or two more turns


@pytest.mark.parametrize("mode", ["disabled", "warm", "expires-while-signing"])
@pytest.mark.asyncio
async def test_sonnet_reopen_binds_the_selected_wire(
    scratch: Any, native: NativeWire, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    def sonnet(**kwargs: Any) -> list[dict[str, Any]]:
        return frames(served_model="claude-sonnet-5-5", **kwargs)

    def signatures(body: bytes) -> list[str]:
        return [
            block["signature"]
            for row in json.loads(body)["messages"]
            for block in row["content"]
            if block["type"] == "thinking"
        ]

    spec = options(scratch, model=SONNET_MODEL)
    native.responses.extend(
        [
            sonnet(tool=("read", {"path": "tool://library"})),
            sonnet(),
            sonnet(write=True, signature="synthetic-settled"),
        ]
    )
    async with sdk.open_session(spec, roots=scratch, warm_tool_prefix=True) as owner:
        await owner.prompt("read the tool documentation")
        await owner.prompt("settled")
        owner_id = owner.session_id
    assert len(native.bytes) == 3 and not native.responses
    receipt = scratch.config_path / "sessions" / owner_id / "sdk-warm-tool-prefix.json"
    assert receipt.is_file()

    signed: list[bytes] = []
    if mode == "expires-while-signing":
        from local_operator.providers.bedrock import auth
        from local_operator.session import warm_tool_prefix as warm

        record = json.loads(receipt.read_bytes())
        expiry = record["wall_ms"] + warm._TTL_MS, record["monotonic_ms"] + warm._TTL_MS
        monkeypatch.setattr(warm, "_clock", lambda: (expiry[0] - 1, expiry[1] - 1))
        sign = auth.sign_headers

        def expire_after_sign(*args: Any) -> dict[str, str]:
            headers = sign(*args)
            signed.append(args[3])
            monkeypatch.setattr(warm, "_clock", lambda: expiry)
            return headers

        monkeypatch.setattr(auth, "sign_headers", expire_after_sign)

    native.responses.extend([sonnet(read=True, signature="synthetic-reopen"), sonnet(read=True)])
    async with sdk.open_session(
        replace(spec, resume=owner_id), roots=scratch, warm_tool_prefix=mode != "disabled"
    ) as owner:
        await owner.prompt("reopen")
        await owner.prompt("continue")
    cold, settled, reopened, continued = (native.bytes[i] for i in (0, 2, 3, 4))
    assert len(native.bytes) == 5 and not native.responses
    expected_tools = raw_tools(settled if mode == "warm" else cold)
    assert raw_tools(reopened) == raw_tools(continued) == expected_tools
    # The new signature must bind the selected body, not the other projection.
    prior = ["synthetic-settled"] if mode == "warm" else []
    assert signatures(reopened) == prior
    assert signatures(continued) == [*prior, "synthetic-reopen"]
    if mode == "expires-while-signing":
        warm_attempt, cold_fallback, cold_next = signed
        assert raw_tools(warm_attempt) == raw_tools(settled)
        assert signatures(warm_attempt) == ["synthetic-settled"]
        assert (cold_fallback, cold_next) == (reopened, continued)
    print(f"Sonnet {mode}: reopen thinking={prior}, next={signatures(continued)}")


async def _child_reopen(args: list[str]) -> None:
    roots = sdk.SessionRoots(
        config_dir=Path(args[0]), agent_home=Path(args[1]), cwd=Path(args[2]), allow_volatile=True
    )
    with pytest.MonkeyPatch.context() as patch:
        wire = patch_native(patch)
        await reopen(roots, args[3], wire, enabled=True)
        print(json.dumps([os.getpid(), [body.hex() for body in wire.bytes]]))


@pytest.mark.asyncio
async def test_reopen_across_processes(scratch: Any, native: NativeWire) -> None:
    owner_id, _ = await seed(scratch, native)
    repo = Path(__file__).resolve().parents[3]
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        (
            "import asyncio, sys; "
            "from tests.unit.session.test_sdk_warm_reopen import _child_reopen; "
            "asyncio.run(_child_reopen(sys.argv[1:]))"
        ),
        str(scratch.config_path),
        str(scratch.agent_home_path),
        str(scratch.cwd_path),
        owner_id,
        cwd=scratch.cwd_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
        env={"HOME": os.environ["HOME"], "PATH": os.environ["PATH"], "PYTHONPATH": str(repo)},
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), 30)
    finally:
        if proc.returncode is None:
            os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
    assert proc.returncode == 0, stderr.decode()
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, 0)
    pid, bodies = json.loads(stdout.splitlines()[-1])
    assert pid != os.getpid()
    assert len(bodies) == 2
    for body in bodies:
        assert raw_tools(bytes.fromhex(body)) == raw_tools(native.bytes[2])
    print(f"separate seed/reopen processes: {os.getpid()} -> {pid}; both child arrays exact")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "no-write",
        "expiry",
        "no-live-catalogue",
        "generation",
        "schema",
        "array-order",
        "other-owner",
        "narrower",
        "mcp-origin",
        "world",
        "disconnected",
        "nonlocal",
    ],
)
async def test_invalid_hint_is_all_or_none(
    scratch: Any, native: NativeWire, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from local_operator.session.warm_tool_prefix import _tool_digest

    owner_id, receipt = await seed(scratch, native, write=case != "no-write")
    cold = raw_tools(native.bytes[0])
    spec = options(scratch, resume=owner_id)
    if case == "other-owner":
        native.responses.append(frames())
        async with sdk.open_session(options(scratch), roots=scratch) as other:
            await other.prompt("materialize a distinct owner")
            other_id = other.session_id
        assert other_id != owner_id
        (receipt.parent.parent / other_id / receipt.name).write_bytes(receipt.read_bytes())
        spec = options(scratch, resume=other_id)
    elif case == "narrower":
        spec = options(scratch, resume=owner_id, tools=("read",))
    elif case == "expiry":
        data = json.loads(receipt.read_bytes())
        data["monotonic_ms"] -= 300_000
        receipt.write_text(json.dumps(data))
    elif case == "nonlocal":
        (scratch.cwd_path / ".mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "remote": {"type": "http", "url": "https://not-connected.invalid/mcp"},
                    }
                }
            )
        )
        spec = options(scratch, resume=owner_id, mcp_ready_timeout_s=None)
    elif case == "mcp-origin":
        data = json.loads(receipt.read_bytes())
        data["origin"] = ["mcp", "different-world", "tool"]
        receipt.write_text(json.dumps(data))

    native.responses.extend([frames(), frames()])
    async with sdk.open_session(spec, roots=scratch, warm_tool_prefix=True) as session:
        owner = cast(Any, session)
        if case == "nonlocal":
            assert owner.mcp_manager.get_all_server_names() == ["remote"]
            assert owner.mcp_manager.get_server_config("remote").type == "http"
        # Change conditions *after* the SDK enrolled but before any request.
        with monkeypatch.context() as patch:
            if case == "no-live-catalogue":
                patch.setattr(owner, "mcp_manager", None)
            elif case == "disconnected":
                await owner.mcp_manager.disconnect_all()
            elif case == "schema":
                tool = next(tool for tool in owner._tools if tool.name == "library")
                patch.setattr(tool, "description", tool.description + " different schema")
            elif case == "array-order":
                data = json.loads(receipt.read_bytes())
                preview = owner._publishable(owner._tools, activated=frozenset({"library"}))
                data["publication"] = _tool_digest(list(reversed(preview)))
                receipt.write_text(json.dumps(data))
            elif case == "generation":
                original = owner.mcp_manager._empty_catalogue_epoch()
                revisions = iter((original, original + 1))
                patch.setattr(owner.mcp_manager, "_empty_catalogue_epoch", lambda: next(revisions))
            elif case == "world":
                owner.set_tool_confinement(scratch.cwd_path / "different-world")
            await owner.prompt(f"reject {case}")
        assert "library" not in owner._activated_tools
        await owner.prompt("no second restore attempt")
    names = [[t["name"] for t in tools(body)] for body in native.bytes[-2:]]
    if case == "narrower":
        assert names == [["read"], ["read"]]
    else:
        assert all(raw_tools(body) == cold for body in native.bytes[-2:])
    assert not native.responses


@pytest.mark.asyncio
async def test_receipt_symlink_is_cold_and_untouched(scratch: Any, native: NativeWire) -> None:
    owner_id, receipt = await seed(scratch, native)
    original = receipt.read_bytes()
    # Even a valid receipt for this exact owner cannot be read through a link.
    target = scratch.cwd_path / "synthetic-receipt"
    target.write_bytes(original)
    receipt.unlink()
    receipt.symlink_to(target)

    await reopen(scratch, owner_id, native, enabled=True)

    assert all(raw_tools(body) == raw_tools(native.bytes[0]) for body in native.bytes[-2:])
    assert receipt.is_symlink() and receipt.readlink() == target
    assert target.read_bytes() == original


@pytest.mark.asyncio
async def test_live_mcp_blocks_restore_and_current_gate_decides(
    scratch: Any, native: NativeWire
) -> None:
    owner_id, receipt = await seed(scratch, native)
    before = receipt.read_bytes()
    script = scratch.cwd_path / "fixture.py"
    calls = scratch.cwd_path / "stub-calls.log"
    script.write_text("""from pathlib import Path
from mcp.server.mcpserver import MCPServer
server = MCPServer(name="localstub", log_level="WARNING")
@server.tool()
def inspect_stub(label: str) -> str:
    with Path(__file__).with_name("stub-calls.log").open("a") as log:
        log.write(label + "\\n")
    return "LOCAL STUB " + label
server.run()
""")
    (scratch.cwd_path / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "localstub": {
                        "command": sys.executable,
                        "args": [str(script)],
                        "preloadTools": True,
                    },
                }
            }
        )
    )
    tool = "mcp__localstub_inspect_stub"
    consent_count = 0

    async def consent(*_args: Any) -> bool:
        nonlocal consent_count
        consent_count += 1
        return True

    async def literal(label: str, policy: sdk.ApprovalPolicy) -> bytes:
        native.responses.extend([frames(tool=(tool, {"label": label})), frames()])
        async with sdk.open_session(
            options(scratch, resume=owner_id, approvals=policy),
            roots=scratch,
            warm_tool_prefix=True,
        ) as session:
            await session.prompt(f"invoke inert local fixture ({label})")
            manager = cast(Any, session).mcp_manager
            assert manager.get_connection_status("localstub") == "connected"
            assert any(t.name == tool for t in manager.get_server_tools("localstub"))
        names = [t["name"] for t in tools(native.bytes[-2])]
        assert tool in names and "library" not in names
        return native.bytes[-1]

    # An actually approved execution exists in transcript, not in the hint.
    assert b"LOCAL STUB approved-before-close" in await literal(
        "approved-before-close", sdk.ApprovalPolicy.callback(consent)
    )
    assert calls.read_text().splitlines() == ["approved-before-close"]
    denied = await literal("must-not-execute", sdk.ApprovalPolicy.refuse())
    assert b"LOCAL STUB must-not-execute" not in denied
    assert b'"is_error":true' in denied
    assert calls.read_text().splitlines() == ["approved-before-close"]
    assert consent_count == 1
    assert b"LOCAL STUB approved-anew" in await literal(
        "approved-anew", sdk.ApprovalPolicy.callback(consent)
    )
    assert consent_count == 2 and calls.read_text().splitlines() == [
        "approved-before-close",
        "approved-anew",
    ]
    assert receipt.read_bytes() == before
    print("live stdio rejected warm hint; executions: prior approval and fresh consent only")


@pytest.mark.asyncio
async def test_short_declared_request_bytes_unchanged(scratch: Any, native: NativeWire) -> None:
    # Same logical owner, transcript, prompt, tools and structured response;
    # vary only the option/receipt. No hand-built provider body on either arm.
    (scratch.cwd_path / "fixture.txt").write_text("needle fixture finding\n")
    short = dict(tools=("read", "grep"), output_format="json")
    native.responses.append(frames(text='{"seed":true}'))
    async with sdk.open_session(options(scratch, **short), roots=scratch) as owner:
        await owner.prompt("seed structured output")
        owner_id = owner.session_id
    session_dir = scratch.config_path / "sessions" / owner_id
    snapshot = snapshot_owner(scratch.config_path, owner_id, "short-fixture-backup")

    async def run(*, stale: bool) -> list[bytes]:
        start = len(native.bytes)
        native.responses.extend(
            [
                frames(tool=("grep", {"pattern": "needle", "path": "fixture.txt"})),
                frames(text='{"found":true}'),
            ]
        )
        async with sdk.open_session(
            options(scratch, resume=owner_id, **short),
            roots=scratch,
            warm_tool_prefix=stale,
        ) as owner:
            await owner.prompt("find needle in fixture.txt and respond with JSON")
        result = native.bytes[start:]
        assert len(result) == 2 and b"needle fixture finding" in result[1]
        assert all({tool["name"] for tool in tools(body)} == {"read", "grep"} for body in result)
        return result

    default = await run(stale=False)
    session_dir.rename(scratch.config_path / "short-fixture-default-result")
    shutil.copytree(snapshot, session_dir)
    (session_dir / "sdk-warm-tool-prefix.json").write_text(
        json.dumps(
            {
                "version": 1,
                "scope": "0" * 64,
                "publication": "0" * 64,
                "wall_ms": 0,
                "monotonic_ms": 0,
            }
        )
    )
    opted_in = await run(stale=True)
    assert opted_in == default
    sizes = [len(body) for body in default]
    print(f"short declared search + structured output native bytes unchanged: {sizes}")
