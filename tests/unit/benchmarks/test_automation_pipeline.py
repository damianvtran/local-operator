"""Offline protocol, evidence, accounting and inference checks."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.automation_pipeline import arms, corpus, pricing, scorer, stats
from benchmarks.automation_pipeline.mcp_server import fetch, search
from benchmarks.automation_pipeline.prompt import PREFIX, prompt


def test_catalog() -> None:
    rows, pages, truth = corpus.build_corpus()
    assert list(truth) == [f"proj-{i:03}" for i in range(37)]
    assert len({r["slug"] for r in rows}) == 37
    assert sorted(Counter(r["stratum"] for r in rows).values()) == [1, 12, 12, 12]
    assert (
        corpus.corpus_sha256()
        == hashlib.sha256(corpus.canonical((rows, pages, truth)).encode()).hexdigest()
    )
    assert sum("/extensions/" in u for u in pages) == 12
    from local_operator.providers.clients import _split_reusable_prefix
    from local_operator.tools.result_normalize import normalize_tool_text

    normalized = {u: normalize_tool_text(p["content"]) for u, p in pages.items()}
    rendered = {
        u: normalize_tool_text(corpus.canonical(fetch(u)), tool_name="fetch", text_rendering=True)
        for u in pages
    }
    assert 20000 <= len(PREFIX) <= 24000
    for r in rows:
        text = prompt(r)
        split = _split_reusable_prefix(text)
        assert split and split[0].encode() == (PREFIX + "\n---\n").encode()
        assert split[1].startswith("\n## Target Record\n") and "".join(split) == text
        g = truth[r["id"]]
        sources = g["field_sources"]
        assert {k for k in corpus.FIELDS if g[k] is not None} == set(sources)
        for k, urls in sources.items():
            for view in (normalized, rendered):
                for u in urls:
                    content = view[u]
                    if isinstance(g[k], list) and pages[u]["content_type"] == "application/json":
                        content = content[content.index("{") :]
                    assert corpus.supports_fact(g[k], content)
        assert prompt(r).endswith(f"Project Name: {r['name']}\nHint: {r['hint']}")
        urls = [x["url"] for x in search(r["name"])["results"]]
        path = "/projects/" + r["slug"]
        root = corpus.BASE + path
        directory = corpus.BASE + "/directory/" + r["hint"]
        registry = f"https://registry.example.test/api/v1/packages/{r['slug']}.json"
        policy = root + "/governance"
        for content in (pages[root]["content"], normalized[root], rendered[root]):
            assert "/reports/" not in content
            assert f"({path})" not in content and f"({path}#" not in content
        assert f"[Project Overview]({path})" in rendered[directory]
        has_policy = r["stratum"] != "commercial-or-sparse"
        has_registry = r["stratum"] in ("active-oss", "warmup") or 25 <= int(r["id"][-3:]) <= 30
        assert root in urls and directory in urls and sum("/extensions/" in u for u in urls) == 3
        assert (
            (policy in pages) == has_policy
            and policy not in urls
            and root + "/releases" not in pages
        )
        assert (registry in urls) == has_registry and (registry in pages) == has_registry
        if has_registry and has_policy:
            for key in ("license_spdx", "supported_platforms"):
                assert sources[key] == [registry]
                assert all(
                    corpus.fact_text(g[key]) not in pages[u]["content"] for u in (root, policy)
                )
            assert f"[Registry manifest]({registry})" in pages[root]["content"]
            assert 3000 <= len(pages[registry]["content"].encode()) <= 4096
        for u in (root, directory):
            for view in (normalized, rendered):
                assert (
                    any(
                        f"({path}/governance)" in line
                        for line in view[u].splitlines()
                        if line.startswith("|")
                    )
                    == has_policy
                )
    assert all(
        4 <= sum(g[k] is None for k in corpus.FIELDS) <= 6 for g in list(truth.values())[-6:]
    )


def test_public_catalog_content() -> None:
    import re
    from urllib.parse import urlsplit

    # Patterns (rather than literal example credentials) also work on this test itself.
    forbidden = re.compile(
        rb"/(?:users|home)/|[c]:\\users\\|A[K]IA|BEGIN PRIVATE [K]EY|sk-[a]nt-|x[o]xb-", re.I
    )
    for directory in (arms.SERVER.parent, Path(__file__).parent):
        for path in directory.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            data = path.read_bytes()
            assert not forbidden.search(data), path.name
            if directory != arms.SERVER.parent:
                continue
            text = data.decode()
            hosts = [
                urlsplit(url).hostname
                for url in re.findall(r"https?://[^\s\\\"'<>`)]+", text, re.I)
                if url != "http://www.w3.org/2000/svg"
            ]
            # A scoped package pin (e.g. name@2.1.329) is not an email domain.
            hosts.extend(
                h
                for h in re.findall(r"[\w.+{}%-]+@([\w{}.:-]+)", text)
                if not re.fullmatch(r"\d+(?:\.\d+)*", h)
            )
            for host in hosts:
                assert host and (host == "example.test" or host.endswith(".example.test")), (
                    path.name,
                    host,
                )


def test_wire(tmp_path: Path) -> None:
    audit = tmp_path / "calls"
    path = "/projects/ternweld"
    url = corpus.BASE + path
    seq = [
        ("initialize", {"protocolVersion": "2025-03-26"}),
        ("notifications/initialized", {}),
        ("ping", {}),
        ("tools/list", {}),
    ]
    for tool, args in [
        ("search", {"query": "Ternweld"}),
        ("fetch", {"url": path + "#releases"}),
        ("fetch", {"url": url}),
        ("fetch", {"url": "/missing"}),
    ]:
        seq.append(("tools/call", {"name": tool, "arguments": args}))
    data = "".join(
        json.dumps(dict(jsonrpc="2.0", method=m, params=p, **({} if i == 1 else {"id": i}))) + "\n"
        for i, (m, p) in enumerate(seq)
    )
    out = subprocess.run(
        [sys.executable, str(arms.SERVER), "--audit-log", str(audit)],
        input=data,
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    responses = [json.loads(line)["result"] for line in out.stdout.splitlines()]
    assert responses[0]["protocolVersion"] == "2025-03-26" and responses[1] == {}
    assert [t["name"] for t in responses[2]["tools"]] == ["search", "fetch"]
    hits, relative, absolute, missing = [json.loads(r["content"][0]["text"]) for r in responses[3:]]
    assert url in [x["url"] for x in hits["results"]]
    assert relative == absolute and relative["url"] == url
    assert missing["error"] == "not_found"
    logs = scorer.audit_calls(audit)
    assert [c["found"] for c in logs] == [True, True, True, False]
    assert logs[1]["args"]["url"] == path + "#releases" and logs[1]["url"] == url
    assert logs[1]["content_bytes"] == len(relative["content"].encode())


def test_citations(tmp_path: Path) -> None:
    truth = corpus.build_corpus()[2]["proj-002"]
    audit = tmp_path / "audit"
    refs = truth["field_sources"]
    audit.write_text(
        "".join(
            json.dumps(dict(tool="fetch", found=True, url=u)) + "\n"
            for u in {u for urls in refs.values() for u in urls}
        )
    )
    result = scorer.score("```json\n" + json.dumps(truth) + "\n```", truth, audit)
    assert (
        result["eligible_accuracy"] == result["grounded_factual_fill"] == 1
        and result["schema_valid"]
    )
    denied = scorer.score(json.dumps(truth), truth, tmp_path / "unfetched")
    assert denied["grounded_factual_fill"] == 0 and denied["ungrounded_drop_count"] == len(refs)
    mutated = dict(
        truth,
        latest_release_date=truth["latest_release_date"] + "-01",
        successor_project="Unknown",
        is_actively_maintained=1,
    )
    row = scorer.score(json.dumps(mutated), truth, audit)
    assert (
        row["hallucination_rate"] == 1
        and row["fabricated_precision_count"] == 1
        and not row["schema_valid"]
    )
    assert not scorer.score("not json", truth, audit)["completed"]
    assert scorer.score("{}", truth, audit)["eligible_accuracy"] == 0
    assert not scorer.score(json.dumps(dict(truth, deprecation_status="ACTIVE")), truth, audit)[
        "schema_valid"
    ]
    for extra in ("https://other.example.test/unknown", refs["deprecation_status"][0]):
        polluted = dict(
            truth, field_sources=dict(refs, license_spdx=[*refs["license_spdx"], extra])
        )
        result = scorer.score(json.dumps(polluted), truth, audit)
        assert result["ungrounded_drop_count"] == 1 and result["grounded_factual_fill"] < 1
    wrong = dict(truth, field_sources=dict(refs, license_spdx=refs["deprecation_status"]))
    assert scorer.score(json.dumps(wrong), truth, audit)["ungrounded_drop_count"] == 1


@pytest.mark.parametrize("structured", [True, False])
def test_accounting(structured: bool) -> None:
    u = dict(
        input_tokens=10,
        output_tokens=2,
        cache_read_input_tokens=5,
        cache_creation_input_tokens=11,
        cache_creation=dict(ephemeral_5m_input_tokens=8, ephemeral_1h_input_tokens=3),
    )
    a: corpus.Row = dict(type="assistant", message=dict(id="m1", model="a", content=[], usage=u))
    report = dict(
        inputTokens=10, outputTokens=2, cacheReadInputTokens=5, cacheCreationInputTokens=11
    )
    final: corpus.Row = dict(
        type="result", subtype="success", modelUsage={"a": report}, result="{}"
    )

    init: corpus.Row = dict(
        type="system",
        subtype="init",
        model="a",
        tools=["mcp__catalog__search", "mcp__catalog__fetch"],
    )
    start = dict(type="stream_event", event=dict(type="message_start", message=dict(id="m1")))
    delta = dict(type="stream_event", event=dict(type="message_delta", usage=dict(output_tokens=2)))
    if structured:
        init["tools"].append("StructuredOutput")
        final["structured_output"] = {"response": "typed"}
        a["message"]["content"] = [dict(type="tool_use", id="finish", name="StructuredOutput")]
    u["output_tokens"] = 1

    def parse() -> corpus.Row:
        return arms.parse_cc(
            "\n".join(map(json.dumps, [init, start, a, a, delta, final])),
            "a",
            structured_output=structured,
        )

    row = parse()
    assert row["structured_output_calls"] == int(structured) and not row["tool_calls"]
    assert json.loads(row["raw"]) == ({"response": "typed"} if structured else {})
    assert len(row["turns"]) == 1
    money = pricing.costs(row["turns"], (2.2, 0.11, 2.75, 4.4, 11.0))
    assert money["cache_write_5m"] == pytest.approx(22e-6) and money[
        "cache_write_1h"
    ] == pytest.approx(13.2e-6)
    report["outputTokens"] = 4
    with pytest.raises(ValueError, match="mismatch"):
        parse()


def test_paired() -> None:
    assert stats.t95(5) == pytest.approx(2.01504837)
    assert stats.fieller([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(0.5)
    assert stats.fieller([1.0, 2.0], [0.0, 0.0]) is None

    def sample(x: float) -> corpus.Row:
        return dict(
            usd=x,
            turns=[],
            audit=[],
            wall_s=1.0,
            costs=dict.fromkeys(pricing.COMPONENTS, 0.0),
            score=dict.fromkeys(
                (
                    *stats.QUALITY,
                    "schema_valid",
                    "completed",
                    "ungrounded_drop_count",
                    "fabricated_precision_count",
                ),
                1,
            ),
        )

    rows = [dict(lop=sample(i / 2), cc=sample(i)) for i in range(1, 5)]
    result = stats.paired(rows, 150)
    assert result == stats.paired(rows, 150)
    assert result["bootstrap_upper"] == result["ratio"] == 0.5
    assert result["bootstrap_lower"] == dict.fromkeys(stats.QUALITY, 0.0)


@pytest.mark.parametrize("flags", [[], ["--structured-output"], ["--no-structured-output"]])
def test_offline_cli(tmp_path: Path, flags: list[str]) -> None:
    out = tmp_path / "results"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.automation_pipeline.run",
            "--dry-run",
            *flags,
            "--limit",
            "4",
            "--out",
            str(out),
        ],
        cwd=arms.ROOT,
        check=True,
        timeout=20,
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["run_identity"]["structured_output"] is ("--structured-output" in flags)
    assert summary["meta"]["lop_version"]
    primary = summary["primary"]
    assert (
        primary["pairs"] == 4
        and primary["ratio"] is None
        and summary["known_spend_including_warmup"] == 0
    )
    assert (
        primary["lop"]["quality"]["eligible_accuracy"]
        == primary["cc"]["quality"]["eligible_accuracy"]
        == 1
    )
    assert "Offline fixture only" in (out / "REPORT.md").read_text()
    records = [json.loads(row) for row in (out / "records.jsonl").read_text().splitlines()]
    assert [p["order"][0] for p in records] == ["lop", "lop", "cc", "lop", "cc"]
    for pair in records:
        for arm in ("lop", "cc"):
            row = pair[arm]
            audit = row["audit"]
            if pair["record"]["stratum"] in ("warmup", "active-oss"):
                assert len({c["url"] for c in audit if c["tool"] == "fetch" and c["found"]}) == 3
                assert row["score"]["grounded_factual_fill"] == 1
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


def test_isolated_sso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argparse import Namespace

    original = tmp_path / "original"
    aws = original / ".aws"
    for name in ("sso", "cli", "other"):
        (aws / name).mkdir(parents=True)
    (aws / "credentials").touch()
    monkeypatch.setenv("HOME", str(original))
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    opts = Namespace(provider="bedrock", region="example", profile="fixture")
    home = tmp_path / "arm"
    arms.isolated(home, opts)
    arms.isolated(home, opts)
    assert not (home / ".aws").is_symlink()
    assert {p.name: p.readlink() for p in (home / ".aws").iterdir()} == {
        n: aws / n for n in ("sso", "cli")
    }
    assert not (home / ".claude").exists() and not (home / ".local-operator").is_symlink()
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "synthetic-id")
    arms.isolated(tmp_path / "static", opts)
    assert not (tmp_path / "static/.aws").exists()


@pytest.mark.parametrize("arm", ["lop", "cc"])
def test_child_failure_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    from argparse import Namespace

    # Run a real failing executable; its stderr deliberately echoes synthetic keys.
    exe = tmp_path / "fixture"
    exe.write_text(
        "#!"
        + sys.executable
        + "\nimport os,sys\n"
        + 'print("old context" + "x"*500, os.environ["AWS_SECRET_ACCESS_KEY"], '
        '"ANTHROPIC_API_KEY" + "=" + "synthetic-other Token cache missing",file=sys.stderr)\n'
        "sys.exit(7)\n"
    )
    exe.chmod(0o700)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "synthetic-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "synthetic-value")
    opts = Namespace(
        provider="bedrock",
        region="example",
        profile=None,
        model="example",
        effort="medium",
        max_turns=12,
        timeout_s=5,
        structured_output=True,
        lop_python=str(exe),
        claude_bin=str(exe),
    )
    runner = arms.run_lop_record if arm == "lop" else arms.run_claude_code_record
    with pytest.raises((RuntimeError, ValueError)) as captured:
        runner(opts, tmp_path / "home", tmp_path, tmp_path / "audit", "fixture")
    message = str(captured.value)
    assert "exited 7" in message and message.endswith("Token cache missing") and len(message) < 480
    assert all(s not in message for s in ("old context", "synthetic-value", "synthetic-other"))


@pytest.mark.parametrize(
    "requested,wire,wrong",
    [
        ("ca.anthropic.claude-sonnet-5-5", "claude-sonnet-5-5", "claude-sonnet-4-5"),
        (
            "ca.anthropic.claude-sonnet-5-5-20260715-v1:0",
            "claude-sonnet-5-5-20260715",
            "claude-haiku-5-5-20260715",
        ),
    ],
)
def test_bedrock_wire_identity(requested: str, wire: str, wrong: str) -> None:
    assert pricing.acceptable_served_models(requested) == {requested, wire}
    for other in ("zz." + requested, requested + ":invalid", wire):
        assert pricing.acceptable_served_models(other) == {other}
    init: corpus.Row = dict(
        type="system",
        subtype="init",
        model=requested,
        tools=["mcp__catalog__search", "mcp__catalog__fetch"],
    )
    msg = dict(
        id="m",
        model=wire,
        content=[],
        usage=dict(
            input_tokens=1,
            output_tokens=2,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )
    result = dict(
        type="result",
        subtype="success",
        modelUsage={
            requested: dict(
                inputTokens=1, outputTokens=2, cacheReadInputTokens=0, cacheCreationInputTokens=0
            )
        },
    )

    def parse() -> corpus.Row:
        return arms.parse_cc(
            "\n".join(map(json.dumps, [init, dict(type="assistant", message=msg), result])),
            requested,
            structured_output=False,
        )

    assert parse()["served_models"] == [wire]
    msg["model"] = wrong
    with pytest.raises(ValueError, match=wrong):
        parse()


@pytest.mark.parametrize(
    "reported,reason",
    [
        (None, None),
        ("claude-sonnet-5-5", None),
        ("claude-opus-5", "receipt_model_mismatch"),
        (None, "receipt_coverage:missing"),
    ],
)
def test_sdk_identity_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: str | None, reason: str | None
) -> None:
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace as NS
    from typing import Any
    from unittest.mock import AsyncMock, Mock

    from benchmarks.automation_pipeline import _lop_worker as worker

    model = pricing.DEFAULT_MODEL
    wire = "claude-sonnet-5-5"
    session = Mock()
    req = dict(
        structured_output=True,
        model=model,
        provider="bedrock",
        max_turns=12,
        task="offline",
        effort="medium",
    )

    @asynccontextmanager
    async def opened(*args: Any, **kwargs: Any):
        yield session

    async def scripted(task: str) -> None:
        usage = NS(
            provider=None,
            model_id=reported,
            **dict.fromkeys((*pricing.TOKENS, "cache_write_tokens"), 1),
        )
        session.subscribe_requests.call_args.args[0](
            NS(
                request_id="1",
                outcome="ValidationException" if reason else "stop",
                usage_coverage=(
                    "missing" if reason == "receipt_coverage:missing" else "reported_final"
                ),
                usage=usage,
                served_provider="bedrock",
                served_model_id=reported or model,
            )
        )
        if reason == "receipt_coverage:missing":
            session.subscribe.call_args.args[0](
                NS(
                    type="agent_end",
                    error="Invalid inference profile",
                    aborted=False,
                    cut_off_cause=None,
                )
            )
            return
        session.subscribe.call_args.args[0](
            NS(type="turn_end", message=NS(text="{}", usage=usage), tool_results=[])
        )

    session.prompt = scripted
    monkeypatch.setattr(worker, "open_session", opened)
    monkeypatch.setattr(worker, "auxiliary_usage", AsyncMock(return_value=[]))
    for k in ("LOCAL_OPERATOR_CONFIG_DIR", "LOCAL_OPERATOR_HOME"):
        monkeypatch.setenv(k, str(tmp_path / k))
    if reason:
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(worker.run(req))
        expected = (
            f"reason={reason} requested=bedrock/{model} got_model={reported or model} "
            "got_provider=bedrock turns=0 receipts=1 aux_count=0 "
            "receipt_outcome=ValidationException agent_error="
        )
        if reason == "receipt_coverage:missing":
            expected += "Invalid inference profile"
        assert str(caught.value) == expected
    else:
        assert asyncio.run(worker.run(req))["served_models"] == [wire if reported else model]


def test_unsplit_cache_requires_explicit_assumption() -> None:
    turn: dict[str, int] = dict.fromkeys((*pricing.TOKENS, "cache_write_tokens"), 0)
    turn["cache_write_tokens"] = 4
    rates = pricing.RATES[pricing.DEFAULT_MODEL]
    with pytest.raises(ValueError, match="TTL"):
        pricing.costs([turn], rates)
    assert pricing.costs([turn], rates, cache_write_ttl_fallback="5m")[
        "cache_write_5m"
    ] == pytest.approx(4 * rates[2] / 1e6)
    assert turn["cache_write_5m_tokens"] == 0
    turn["cache_write_1h_tokens"] = 1
    with pytest.raises(ValueError, match="TTL"):
        pricing.costs([turn], rates, cache_write_ttl_fallback="5m")


def test_native_sdk_output_contract(tmp_path: Path) -> None:
    """Exercise the real SDK validator: syntactically valid {} must trigger a retry."""
    import tempfile
    from argparse import Namespace

    # Outside the checkout: both project guidance and client configuration walk ancestors.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        cwd = root / "work"
        cwd.mkdir()
        env = arms.isolated(root / "home", Namespace(provider="test"))
        (Path(env["LOCAL_OPERATOR_CONFIG_DIR"]) / "mcp.json").write_text(
            corpus.canonical(arms.config(tmp_path / "audit", True))
        )
        script = "import sys; sys.path.append(" + repr(str(arms.ROOT)) + ")\n" + """
import asyncio,json,sys
from benchmarks.automation_pipeline._lop_worker import run
from benchmarks.automation_pipeline.corpus import build_corpus,canonical
from local_operator.providers.clients import MockClient
from local_operator.harness.types import Usage,StreamTextDelta,StreamEndEvent
answer=canonical(build_corpus()[2]['proj-001']); outputs=iter(['{}',answer])
async def stream(self,request,*args,**kwargs):
    yield StreamTextDelta(delta=next(outputs))
    yield StreamEndEvent(stop_reason='stop',usage=Usage(input_tokens=13,output_tokens=3))
MockClient.stream=stream
row=asyncio.run(run(json.load(sys.stdin)))
assert row['ok'] and json.loads(row['raw'])==json.loads(answer) and len(row['turns'])==2
print('schema retry succeeded')
"""
        rc, out, err = arms.child(
            [sys.executable, "-c", script],
            cwd,
            env,
            json.dumps(
                dict(
                    provider="test",
                    model="mock",
                    structured_output=True,
                    effort="medium",
                    max_turns=12,
                    task="Return the project record.",
                )
            ),
            30,
        )
        assert rc == 0, err
        assert "schema retry succeeded" in out


def test_reverify_reference_and_tampering(tmp_path: Path) -> None:
    import shutil

    reference = arms.SERVER.parent / "results" / "bedrock-sonnet-5-5-v0.117.5"

    def verify(directory: Path, expected: str, rc: int) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.automation_pipeline.run",
                "--reverify",
                str(directory),
            ],
            cwd=arms.ROOT,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == rc and expected in proc.stdout + proc.stderr

    verify(reference, "36 measured pairs + warmup", 0)
    for case in (
        "checksum",
        "score",
        "primary statistics",
        "served_models",
        "modelUsage mismatch: inputTokens",
        "exit_status",
        "tool_calls",
        "audit content_bytes",
        "provider",
        "turn provider",
    ):
        bundle = tmp_path / case
        shutil.copytree(reference, bundle)
        manifest = bundle / "SHA256SUMS"
        if case == "checksum":
            manifest.write_text("0" * 64 + manifest.read_text()[64:])
        else:
            # Rehash the altered file to exercise semantic replay, not just the manifest gate.
            path = bundle / ("summary.json" if case == "primary statistics" else "records.jsonl")
            old = hashlib.sha256(path.read_bytes()).hexdigest()
            lines = path.read_text().splitlines()
            if case != "primary statistics":
                idx = 0 if "provider" in case else -1
                row = json.loads(lines[idx])
                cc = row["cc"]
                if case == "score":
                    cc["score"]["completed"] = False
                elif case == "served_models":
                    cc["served_models"] = ["unrelated"]
                elif case.startswith("modelUsage"):
                    cc["model_usage"]["inputTokens"] += 1
                elif case == "provider":
                    assert cc["model_usage"]["provider"] == "bedrock"
                    cc["model_usage"]["provider"] = "anthropic"
                elif case == "turn provider":
                    cc["turns"][0]["provider"] = "anthropic"
                elif case == "exit_status":
                    cc["exit_status"] = 1
                elif case == "tool_calls":
                    cc["tool_calls"].pop()
                else:
                    cc["audit"][0]["content_bytes"] += 1
                lines[idx] = json.dumps(row)
                path.write_text("\n".join(lines) + "\n")
            else:
                summary = json.loads(path.read_text())
                summary["primary"]["ratio"] = 0.01
                path.write_text(json.dumps(summary))
            manifest.write_text(
                manifest.read_text().replace(old, hashlib.sha256(path.read_bytes()).hexdigest())
            )
        expected = "provider" if case == "turn provider" else case
        verify(bundle, expected if "mismatch" in expected else expected + " mismatch", 1)


@pytest.mark.parametrize(
    "alias",
    [
        "cache_creation",
        "ephemeral_1h_input_tokens",
        "cacheCreation5mInputTokens",
        "cacheCreationEphemeral1hInputTokens",
    ],
)
def test_terminal_ttl_mismatch(alias: str) -> None:
    turns: list[corpus.Row] = [dict.fromkeys((*pricing.TOKENS, "cache_write_tokens"), 0)]
    report: corpus.Row = dict.fromkeys(
        ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"), 0
    )
    report[alias] = {"ephemeral_5m_input_tokens": 1} if alias == "cache_creation" else 1
    with pytest.raises(ValueError, match="modelUsage mismatch"):
        arms.reconcile_cc_usage(turns, report)


def test_lop_interpreter_precedence(tmp_path: Path) -> None:
    from argparse import Namespace

    # A tiny installed SDK proves import identity without installing a second harness.
    child_python = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(child_python)], check=True)
    exe = str(child_python / "bin/python")
    site = Path(
        subprocess.check_output(
            [exe, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
        ).strip()
    )
    pkg = site / "local_operator"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    (pkg / "sdk.py").write_text(
        "class Stop:\n"
        '    def __init__(self, **kwargs): raise RuntimeError("isolated SDK selected")\n'
        "class ApprovalPolicy:\n    declared=staticmethod(lambda tools: None)\n"
        "SessionSpec=SessionRoots=Stop\nauxiliary_usage=open_session=None\n"
    )
    dist = site / "local_operator-0.0.9.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: local-operator\nVersion: 0.0.9\n")
    opts = Namespace(
        provider="test",
        lop_python=exe,
        model="mock",
        effort="medium",
        structured_output=False,
        max_turns=12,
        timeout_s=20,
    )
    cwd = tmp_path / "work"
    cwd.mkdir()
    home = tmp_path / "home"
    assert arms.probe_lop_version(exe, cwd, arms.isolated(home, opts)) == "0.0.9"
    with pytest.raises(RuntimeError, match="isolated SDK selected"):
        arms.run_lop_record(opts, home, cwd, tmp_path / "audit", "offline")


def test_sdk_free_dry_run(tmp_path: Path) -> None:
    import os

    venv = tmp_path / "stock"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    python = venv / "bin/python"
    env = dict(os.environ, PATH=str(python.parent), PYTHONPATH="")
    probe = subprocess.check_output(
        [
            python,
            "-I",
            "-c",
            "from importlib.util import find_spec; print(find_spec('local_operator'))",
        ],
        cwd=tmp_path,
        env=env,
        text=True,
    )
    assert probe.strip() == "None"
    cmd = [str(python), "-m", "benchmarks.automation_pipeline.run"]
    out = tmp_path / "mock"
    # The runner needs git for source provenance, but neither client is on PATH.
    import shutil

    git = shutil.which("git")
    assert git
    (python.parent / "git").symlink_to(git)

    def invoke(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*cmd, *args], cwd=arms.ROOT, text=True, capture_output=True, env=env, timeout=20
        )

    result = invoke("--dry-run", "--limit", "2", "--out", str(out))
    assert result.returncode == 0, result.stderr
    identity = json.loads((out / "summary.json").read_text())["run_identity"]
    assert identity["lop_version"] is None and identity["claude_version"] is None
    charts_out = tmp_path / "no-charts"
    failure = charts_cli(out, charts_out)
    assert failure.returncode == 1 and "complete live measurement" in failure.stderr
    assert len(failure.stderr.splitlines()) == 1 and not charts_out.exists()
    replay = invoke("--reverify", str(out))
    assert replay.returncode == 0 and "Verified 2 measured pairs" in replay.stdout
    explicit = invoke("--dry-run", "--lop-python", str(python), "--out", str(tmp_path / "explicit"))
    assert explicit.returncode != 0 and "SDK version probe failed" in explicit.stderr


def test_reference_figures(tmp_path: Path) -> None:
    from xml.etree import ElementTree as ET

    from benchmarks.automation_pipeline import charts

    assert charts.main(["--check"]) == 0
    # -I -S ignores the checkout, environment, site hooks and installed packages.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(charts.ROOT / "charts.py"),
            "--bundle",
            str(charts.BUNDLE),
            "--out",
            str(tmp_path),
        ],
        check=True,
        cwd=tmp_path,
        timeout=15,
    )
    assert charts.main(["--out", str(tmp_path), "--check"]) == 0
    s = json.loads((charts.BUNDLE / "summary.json").read_bytes())
    p = s["primary"]
    rows = [
        r
        for line in (charts.BUNDLE / "records.jsonl").read_bytes().splitlines()
        if (r := json.loads(line))["record"]["stratum"] != "warmup"
    ]
    labels = {}
    for name, height in [("cost-overview", 440), ("paired-records", 460), ("mechanism-cache", 400)]:
        file = name + ".svg"
        assert (tmp_path / file).read_bytes() == (charts.FIGURES / file).read_bytes()
        root = ET.parse(tmp_path / file).getroot()
        ns = "{http://www.w3.org/2000/svg}"
        assert root.tag == ns + "svg" and root.get("viewBox") == f"0 0 960 {height}"
        assert root.get("width") == "960" and root.get("height") == str(height)
        assert not {e.tag.split("}")[-1] for e in root.iter()} & {"script", "foreignObject"}
        bg = root.find(ns + "rect")
        assert bg is not None and bg.get("fill") == "#ffffff" and bg.get("rx") == "12"
        labels[name] = " ".join(root.itertext())
    for r in [p, *s["by_stratum"].values()]:
        assert f"{r['ratio']:.4f}× (≤{r['fieller_upper']:.4f}×)" in labels["cost-overview"]
    for arm in ("lop", "cc"):
        assert f"${p[arm]['usd']:.3f}" in labels["cost-overview"]
        for r in s["by_stratum"].values():
            assert f"{r[arm]['wall_s']['median']:.2f}s" in labels["paired-records"]
            assert f"${r[arm]['usd']/r['pairs']:.4f}" in labels["paired-records"]
        for key in ("cache_read", "cache_write_5m", "output"):
            total = sum(t[key + "_tokens"] for r in rows for t in r[arm]["turns"])
            assert f"{total:,} tokens · ${p[arm]['costs'][key]:.3f}" in labels["mechanism-cache"]


@pytest.mark.parametrize(
    ("problem", "file"),
    [
        ("missing", "cost-overview.svg"),
        ("mismatched", "paired-records.svg"),
        ("unexpected", "stray.txt"),
    ],
)
def test_charts_reject_directory_drift(tmp_path: Path, problem: str, file: str) -> None:
    import shutil

    from benchmarks.automation_pipeline import charts

    shutil.copytree(charts.FIGURES, tmp_path, dirs_exist_ok=True)
    if problem == "missing":
        (tmp_path / file).unlink()
    else:
        (tmp_path / file).write_bytes(b"not an archived chart")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.automation_pipeline.charts",
            "--out",
            str(tmp_path),
            "--check",
        ],
        cwd=arms.ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1 and f"{problem}: {file}" in proc.stderr


def test_chart_inputs_drive_render(tmp_path: Path) -> None:
    from benchmarks.automation_pipeline import charts

    summary = json.loads((charts.BUNDLE / "summary.json").read_bytes())
    records = [
        json.loads(line) for line in (charts.BUNDLE / "records.jsonl").read_bytes().splitlines()
    ]
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    # Warmup is not a measured record, even when it is last and atypically costly.
    warm = next(r for r in records if r["record"]["stratum"] == "warmup")
    records.remove(warm)
    warm["lop"]["usd"] += 100
    (tmp_path / "records.jsonl").write_text("\n".join(map(json.dumps, [*records, warm])))
    assert charts.render(tmp_path) == charts.render(charts.BUNDLE)
    summary["meta"]["model"] = "model <offline> & synthetic"
    summary["by_stratum"]["active-oss"]["fieller_upper"] = None
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    svg = charts.render(tmp_path)["cost-overview.svg"]
    assert b"model &lt;offline&gt; &amp; synthetic" in svg
    assert b"no finite upper" in svg and b"1h cache writes" not in svg


def charts_cli(bundle: Path, out: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(arms.SERVER.parent / "charts.py"),
            "--bundle",
            str(bundle),
            "--out",
            str(out),
            *options,
        ],
        text=True,
        capture_output=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "damage,diagnostic",
    [
        ("partial", "primary record count"),
        ("stratum", "per-stratum record counts"),
        ("usd", "cc usd total"),
        ("component", "lop output total"),
        ("incomplete", "complete live measurement"),
    ],
)
def test_charts_refuse_inconsistent_receipts(tmp_path: Path, damage: str, diagnostic: str) -> None:
    from benchmarks.automation_pipeline import charts

    summary = json.loads((charts.BUNDLE / "summary.json").read_bytes())
    rows = [
        json.loads(line) for line in (charts.BUNDLE / "records.jsonl").read_bytes().splitlines()
    ]
    if damage == "partial":
        rows.pop()
    elif damage == "stratum":
        rows[-1]["record"]["stratum"] = "unexpected"
    elif damage == "usd":
        rows[-1]["cc"]["usd"] += 1
    elif damage == "component":
        rows[-1]["lop"]["costs"]["output"] += 1
    else:
        summary["stop"] = "budget"
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "records.jsonl").write_text("\n".join(map(json.dumps, rows)))
    out = tmp_path / "figures"
    proc = charts_cli(tmp_path, out)
    assert proc.returncode == 1 and diagnostic in proc.stderr
    assert len(proc.stderr.splitlines()) == 1 and not out.exists()


@pytest.mark.parametrize(
    "target", ["bundle", "summary.json", "records.jsonl", "out", "entries", "svg"]
)
@pytest.mark.parametrize("options", [[], ["--check"]])
def test_charts_reject_special_paths(tmp_path: Path, target: str, options: list[str]) -> None:
    import shutil

    from benchmarks.automation_pipeline import charts

    bundle = tmp_path / "bundle"
    out = tmp_path / "figures"
    sentinel = tmp_path / "untouched"
    sentinel.write_text("sentinel")
    if target == "bundle":
        bundle.symlink_to(charts.BUNDLE, target_is_directory=True)
    else:
        bundle.mkdir()
        for name in ("summary.json", "records.jsonl"):
            if name == target:
                (bundle / name).symlink_to(charts.BUNDLE / name)
            else:
                shutil.copyfile(charts.BUNDLE / name, bundle / name)
    if target == "out":
        out.symlink_to(tmp_path / "absent", target_is_directory=True)
    else:
        out.mkdir()
        if target == "svg":
            # Last output is dangerous: a streaming preflight would already have written two.
            (out / "mechanism-cache.svg").symlink_to(sentinel)
        if target == "entries":
            (out / "stray-directory").mkdir()
    proc = charts_cli(bundle, out, *options)
    assert proc.returncode == 1 and "non-symlink" in proc.stderr
    assert sentinel.read_text() == "sentinel" and not (out / "cost-overview.svg").exists()
    assert not (tmp_path / "absent").exists()


def test_chart_direction_ttl_and_geometry(tmp_path: Path) -> None:
    from xml.etree import ElementTree as ET

    from benchmarks.automation_pipeline import charts

    s = json.loads((charts.BUNDLE / "summary.json").read_bytes())
    rows = [
        r
        for line in (charts.BUNDLE / "records.jsonl").read_bytes().splitlines()
        if (r := json.loads(line))["record"]["stratum"] != "warmup"
    ]
    # A genuinely higher-cost LOP arm: exchange arms, move its writes to one-hour TTL,
    # then reprice and recompute inference rather than patching a headline in isolation.
    for r in rows:
        r["lop"], r["cc"] = r["cc"], r["lop"]
        a = r["lop"]
        for t in a["turns"]:
            t["cache_write_1h_tokens"], t["cache_write_5m_tokens"] = t["cache_write_5m_tokens"], 0
        a["costs"] = pricing.costs(a["turns"], pricing.RATES[pricing.DEFAULT_MODEL])
        a["usd"] = sum(a["costs"].values())
    s["primary"] = stats.paired(rows, n_boot=50)
    s["by_stratum"] = {
        k: stats.paired([r for r in rows if r["record"]["stratum"] == k], n_boot=50)
        for k in s["by_stratum"]
    }
    (tmp_path / "summary.json").write_text(json.dumps(s))
    (tmp_path / "records.jsonl").write_text("\n".join(map(json.dumps, rows)))
    charts_out = tmp_path / "figures"
    proc = charts_cli(tmp_path, charts_out)
    assert proc.returncode == 0, proc.stderr
    tree = ET.parse(charts_out / "mechanism-cache.svg")
    text = " ".join(tree.getroot().itertext())
    assert f"Where the {s['primary']['ratio']-1:+.0%} cost increase shows up" in text
    assert "write (1h)" in text and "1h cache writes" in text and "2,662 read · 24.8%" in text
    assert tree.find(".//{*}rect[@fill='#7c3aed']") is not None
    overview = ET.parse(charts_out / "cost-overview.svg")
    badge = overview.find(".//{*}rect[@fill='#f1f5f9']")
    assert badge is not None
    plot_top = min(
        float(line.attrib["y1"])
        for line in overview.findall(".//{*}line")
        if line.get("x1") == "81.00"
    )
    assert float(badge.attrib["y"]) + float(badge.attrib["height"]) < plot_top - 22
    ref = ET.parse(charts.FIGURES / "cost-overview.svg")
    for arm in ("lop", "cc"):
        costs = json.loads((charts.BUNDLE / "summary.json").read_bytes())["primary"][arm]["costs"]
        for key, ink in [("cache_write_5m", "#0f172a"), ("output", "#ffffff")]:
            label = next(e for e in ref.findall(".//{*}text") if e.text == f"${costs[key]:.3f}")
            assert label.get("fill") == ink
