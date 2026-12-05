"""Isolated batch homes and identical stdio services; never use client-reported fetch history."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

from .corpus import FIELDS, Row, canonical
from .pricing import TOKENS, acceptable_served_models
from .prompt import OUTPUT_SCHEMA

PROFILE_FLAG = "--aws-profile"
ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(__file__).with_name("mcp_server.py")


def config(audit: Path, lop: bool = False) -> Row:
    server: Row = dict(command=sys.executable, args=[str(SERVER), "--audit-log", str(audit)])
    if lop:
        server.update(preloadTools=True, enabledTools=["search", "fetch"])
    return {"mcpServers": {"catalog": server}}


def isolated(home: Path, opts: Namespace) -> dict[str, str]:
    env = {
        k: os.environ[k]
        for k in ("PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")
        if k in os.environ
    }
    cfg = home / ".local-operator"
    cfg.mkdir(exist_ok=True, parents=True)
    env.update(
        HOME=str(home),
        LOCAL_OPERATOR_CONFIG_DIR=str(cfg),
        LOCAL_OPERATOR_HOME=str(cfg / "agents"),
        CLAUDE_CONFIG_DIR=str(home / ".claude"),
        ENABLE_TOOL_SEARCH="false",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        CLAUDE_CODE_MAX_OUTPUT_TOKENS="128000",
    )
    if opts.provider == "bedrock":
        # Neither SDK uses AWS_CONFIG_FILE to locate its SSO cache. Keep the
        # rest of the home private, and avoid opening caches for static keys.
        if not os.environ.get("AWS_ACCESS_KEY_ID"):
            for name in ("sso", "cli"):
                source = Path.home() / ".aws" / name
                target = home / ".aws" / name
                if source.is_dir() and not os.path.lexists(target):
                    target.parent.mkdir(mode=0o700, exist_ok=True)
                    target.symlink_to(source, target_is_directory=True)
        env.update({k: v for k, v in os.environ.items() if k.startswith("AWS_")})
        env.setdefault("AWS_CONFIG_FILE", str(Path.home() / ".aws/config"))
        env.setdefault("AWS_SHARED_CREDENTIALS_FILE", str(Path.home() / ".aws/credentials"))
        env.update(
            CLAUDE_CODE_USE_BEDROCK="1",
            LOP_BEDROCK_AUTH="ambient",
            AWS_REGION=opts.region,
            AWS_DEFAULT_REGION=opts.region,
        )
        if opts.profile:
            env[PROFILE_FLAG.removeprefix("--").replace("-", "_").upper()] = opts.profile
    elif "ANTHROPIC_API_KEY" in os.environ:
        env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    return env


def child(
    cmd: list[str], cwd: Path, env: dict[str, str], data: str, timeout: float
) -> tuple[int, str, str]:
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(data, timeout=timeout)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    return proc.returncode, stdout, stderr


def diagnostic(stderr: str, env: dict[str, str]) -> str:
    """Redact before truncation: a tail must never expose a suffix of a key."""
    names = (
        r"(?:AWS_(?:SECRET_\w+|ACCESS_KEY_ID|SESSION_TOKEN|SECURITY_TOKEN|BEARER_TOKEN_\w+)"
        r"|ANTHROPIC_API_KEY)"
    )
    for value in sorted(
        {v for k, v in env.items() if re.fullmatch(names, k) and v}, key=len, reverse=True
    ):
        stderr = stderr.replace(value, "<hidden>")
    stderr = re.sub(
        rf"(?i)({names})[\"']?\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)", r"\1=<hidden>", stderr
    )
    return " ".join("".join(c if c.isprintable() else " " for c in stderr).split())[-400:]


def probe_lop_version(python: str, cwd: Path, env: dict[str, str]) -> str:
    # Launch the same worker as a real record so the probe cannot report another install.
    rc, text, stderr = child(
        [python, str(SERVER.with_name("_lop_worker.py")), "--version"], cwd, env, "", 30
    )
    if rc:
        raise ValueError("SDK version probe failed: " + diagnostic(stderr, env))
    return text.strip()


def reconcile_cc_usage(turns: list[Row], report: Row) -> None:
    for k, source in [
        ("input_tokens", "inputTokens"),
        ("output_tokens", "outputTokens"),
        ("cache_read_tokens", "cacheReadInputTokens"),
        ("cache_write_tokens", "cacheCreationInputTokens"),
    ]:
        if type(report[source]) is not int or sum(t[k] for t in turns) != report[source]:
            raise ValueError("modelUsage mismatch: " + source)
    for ttl in ("5m", "1h"):
        total = sum(t[f"cache_write_{ttl}_tokens"] for t in turns)
        ephemeral = f"ephemeral_{ttl}_input_tokens"
        # Different CLI versions have emitted nested and flat totals. Validate
        # every spelling present; a matching alias cannot excuse a conflicting one.
        for source, key in (
            (report.get("cache_creation", {}), ephemeral),
            (report, ephemeral),
            (report, f"cacheCreation{ttl}InputTokens"),
            (report, f"cacheCreationEphemeral{ttl}InputTokens"),
        ):
            if key in source and (type(source[key]) is not int or source[key] != total):
                raise ValueError("modelUsage mismatch: " + key)


def parse_cc(text: str, model: str, *, structured_output: bool = False) -> Row:
    messages: dict[str, Row] = {}
    allowed = acceptable_served_models(model)
    served: dict[str, str] = {}
    # Claude emits each assistant content block before the final message_delta.
    # The snapshot's output_tokens can still be the start count. Use the actual
    # terminal wire usage for that same id; never allocate an aggregate by guess.
    terminal: dict[str, Row] = {}
    current = None
    declared = None
    result = None
    calls: dict[str, str] = {}
    for line in text.splitlines():
        event = json.loads(line)
        if event.get("type") == "system" and event.get("subtype") == "init":
            declared = set(event["tools"])
            if event["model"] != model:
                raise ValueError("unexpected selected model")
        elif event.get("type") == "stream_event":
            part = event["event"]
            if part["type"] == "message_start":
                current = part["message"]["id"]
            elif part["type"] == "message_delta" and current:
                terminal.setdefault(current, {}).update(part.get("usage", {}))
            elif part["type"] == "message_stop":
                current = None
        elif event.get("type") == "assistant":
            msg = event["message"]
            if msg["model"] not in allowed:
                raise ValueError("unexpected assistant model: " + msg["model"])
            served[msg["id"]] = msg["model"]
            messages[msg["id"]] = msg["usage"]
            for block in msg["content"]:
                if block["type"] == "tool_use":
                    calls[block["id"]] = block["name"]
        elif event.get("type") == "result":
            result = event
    expected = {"mcp__catalog__search", "mcp__catalog__fetch"}
    if structured_output:
        expected.add("StructuredOutput")
    if declared != expected or not set(calls.values()) <= expected:
        raise ValueError("unexpected Claude tool surface")
    if not result or not messages or set(result["modelUsage"]) != {model}:
        raise ValueError("missing result, usage, or unexpected billed model; stop before next pair")
    turns = []
    for mid, snapshot in messages.items():
        u = {**snapshot, **terminal.get(mid, {})}
        cache = u.get("cache_creation") or {}
        turns.append(
            dict(
                input_tokens=u["input_tokens"],
                output_tokens=u["output_tokens"],
                cache_read_tokens=u["cache_read_input_tokens"],
                cache_write_tokens=u["cache_creation_input_tokens"],
                cache_write_5m_tokens=cache.get("ephemeral_5m_input_tokens", 0),
                cache_write_1h_tokens=cache.get("ephemeral_1h_input_tokens", 0),
            )
        )
    report = result["modelUsage"][model]
    reconcile_cc_usage(turns, report)
    return dict(
        raw=(
            canonical(result["structured_output"])
            if structured_output and "structured_output" in result
            else result.get("result", "")
        ),
        turns=turns,
        tool_calls=[name for name in calls.values() if name != "StructuredOutput"],
        structured_output_calls=sum(name == "StructuredOutput" for name in calls.values()),
        ok=result["subtype"] == "success" and not result.get("is_error"),
        model_usage=report,
        served_models=list(served.values()),
    )


def run_claude_code_record(opts: Namespace, home: Path, cwd: Path, audit: Path, task: str) -> Row:
    env = isolated(home, opts)
    mcp = cwd / "catalog.json"
    mcp.write_text(canonical(config(audit)))
    cmd = [
        opts.claude_bin,
        "--print",
        "--model",
        opts.model,
        "--effort",
        opts.effort,
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        str(mcp),
        "--permission-mode",
        "bypassPermissions",
        "--no-session-persistence",
        "--max-turns",
        str(opts.max_turns),
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    start = time.monotonic()
    if opts.structured_output:
        cmd.extend(["--json-schema", canonical(OUTPUT_SCHEMA)])
    rc, text, stderr = child(cmd, cwd, env, task, opts.timeout_s)
    try:
        row = parse_cc(text, opts.model, structured_output=opts.structured_output)
    except (ValueError, KeyError, TypeError) as exc:
        detail = diagnostic(f"{exc}; {stderr}", env)
        raise ValueError(f"claude exited {rc}; unusable receipt: {detail}") from None
    if rc:
        # A usable receipt is still billable on failure. Preserve it for the scorer.
        row["diagnostic"] = diagnostic(stderr, env)
    row.update(exit_status=rc, wall_s=time.monotonic() - start)
    row["ok"] = row["ok"] and rc == 0
    return row


def run_lop_record(opts: Namespace, home: Path, cwd: Path, audit: Path, task: str) -> Row:
    env = isolated(home, opts)
    (Path(env["LOCAL_OPERATOR_CONFIG_DIR"]) / "mcp.json").write_text(canonical(config(audit, True)))
    start = time.monotonic()
    rc, text, stderr = child(
        [opts.lop_python, str(SERVER.with_name("_lop_worker.py"))],
        cwd,
        env,
        canonical(
            dict(
                task=task,
                structured_output=opts.structured_output,
                model=opts.model,
                provider=opts.provider,
                effort=opts.effort,
                max_turns=opts.max_turns,
            )
        ),
        opts.timeout_s,
    )
    if rc:
        raise RuntimeError(
            f"lop worker exited {rc}; spend unknown, stop before next pair: "
            f"{diagnostic(stderr, env)}"
        )
    row = json.loads(text.splitlines()[-1])
    row.update(exit_status=rc, wall_s=time.monotonic() - start)
    return row


def mock(record: Row, audit: Path) -> Row:
    """Read the portal's labeled entries over the wire, without consulting its answer key."""
    labels = (
        "Project",
        "Directory category",
        "Distribution license",
        "Implementation",
        "Current tag",
        "Publication date",
        "First published",
        "Stewardship model",
        "Accepting active development",
        "Lifecycle",
        "Maintained by",
        "Security mailbox",
        "Tested platforms",
        "Recommended replacement",
    )
    mapping = dict(zip(labels, FIELDS, strict=True))
    obj: Row = dict.fromkeys(FIELDS)
    refs: Row = {}
    start = time.monotonic()
    names = []
    with subprocess.Popen(
        [sys.executable, str(SERVER), "--audit-log", str(audit)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as p:
        assert p.stdin and p.stdout
        writer, reader = p.stdin, p.stdout

        def rpc(method: str, params: Row) -> Any:
            writer.write(canonical(dict(jsonrpc="2.0", id=1, method=method, params=params)) + "\n")
            writer.flush()
            return json.loads(reader.readline())["result"]

        def call(name: str, **args: Any) -> Row:
            names.append(name)
            return json.loads(
                rpc("tools/call", dict(name=name, arguments=args))["content"][0]["text"]
            )

        try:
            rpc(
                "initialize",
                dict(
                    protocolVersion="2024-11-05",
                    capabilities={},
                    clientInfo={"name": "offline", "version": "1"},
                ),
            )
            writer.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
            writer.flush()
            root = "/projects/" + record["slug"]
            queue = [
                hit["url"]
                for hit in call("search", query=record["name"])["results"]
                if hit["url"].endswith(root)
            ]
            while queue:
                page = call("fetch", url=queue.pop(0))
                if page["url"].endswith(root):
                    queue.extend(
                        dict.fromkeys(
                            re.findall(
                                rf"\]\(({re.escape(root)}/governance)\)",
                                page["content"],
                            )
                        )
                    )
                    queue.extend(re.findall(r"\[Registry manifest\]\(([^)]+)\)", page["content"]))
                if page["content_type"] == "application/json":
                    manifest = json.loads(page["content"])
                    for key, attr in (
                        ("license_spdx", "license"),
                        ("supported_platforms", "targets"),
                    ):
                        if manifest.get(attr) is not None:
                            obj[key] = manifest[attr]
                            refs[key] = [page["url"]]
                for label, val in re.findall(r"^- ([^:\n]+): (.+)$", page["content"], re.M):
                    if label not in mapping:
                        continue
                    key = mapping[label]
                    obj[key] = (
                        int(val)
                        if key == "initial_release_year"
                        else (
                            val == "true"
                            if key == "is_actively_maintained"
                            else val.split(", ") if key == "supported_platforms" else val
                        )
                    )
                    refs[key] = [page["url"]]
        finally:
            writer.close()
            p.wait(timeout=5)
    return dict(
        raw=canonical(dict(**obj, field_sources=refs)),
        turns=[dict.fromkeys((*TOKENS, "cache_write_tokens"), 0)],
        tool_calls=names,
        ok=p.returncode == 0,
        exit_status=p.returncode,
        wall_s=time.monotonic() - start,
    )
