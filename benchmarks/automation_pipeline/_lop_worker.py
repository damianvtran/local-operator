"""Fresh SDK session for one record. Only the isolated arm home survives the record."""

import asyncio
import json
import os
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any

import local_operator
from local_operator.sdk import (
    ApprovalPolicy,
    SessionRoots,
    SessionSpec,
    auxiliary_usage,
    open_session,
)

# Select the interpreter's SDK *before* making the benchmark checkout importable.
if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    __package__ = "benchmarks.automation_pipeline"

from .arms import diagnostic
from .corpus import Row, canonical
from .pricing import TOKENS, acceptable_served_models
from .prompt import OUTPUT_SCHEMA


async def run(req: Row) -> Row:
    tools = ("mcp__catalog_search", "mcp__catalog_fetch")
    spec = SessionSpec(
        hosting=req["provider"],
        model=req["model"],
        birth_effort=req["effort"],
        tools=tools,
        approvals=ApprovalPolicy.declared(tools),
        mcp_ready_timeout_s=30.0,
        output_format="json" if req["structured_output"] else None,
        output_schema=OUTPUT_SCHEMA if req["structured_output"] else None,
        output_retries=2 if req["structured_output"] else None,
    )
    roots = SessionRoots(
        os.environ["LOCAL_OPERATOR_CONFIG_DIR"],
        os.environ["LOCAL_OPERATOR_HOME"],
        Path.cwd(),
        allow_volatile=True,
    )
    turns = []
    calls = []
    raw = ""
    ok = False
    agent_error = ""
    outcome = ""
    allowed = acceptable_served_models(req["model"])
    failures: list[tuple[str, str | None, str | None]] = []
    identities: dict[str, tuple[str | None, str | None]] = {}
    receipts: dict[str, dict[str, int]] = {}
    async with open_session(spec, roots=roots) as session:

        def receive(event: Any) -> None:
            nonlocal raw, ok, agent_error
            if event.type == "turn_end" and event.message is not None:
                msg = event.message
                u = msg.usage
                reason = (
                    "turn_usage_missing"
                    if u is None
                    else (
                        "turn_model_mismatch"
                        if u.model_id is not None and u.model_id not in allowed
                        else (
                            "turn_provider_mismatch"
                            if u.provider not in (None, req["provider"])
                            else None
                        )
                    )
                )
                if reason:
                    failures.append(
                        (reason, getattr(u, "model_id", None), getattr(u, "provider", None))
                    )
                    session.abort()
                    return
                turns.append({k: getattr(u, k) for k in (*TOKENS, "cache_write_tokens")})
                raw = msg.text
                if event.tool_results and len(turns) >= req["max_turns"]:
                    session.abort()
            elif event.type == "tool_execution_start":
                calls.append(event.tool_name)
            elif event.type == "agent_end":
                agent_error = str(event.error or "")
                ok = not (event.error or event.aborted or event.cut_off_cause)

        def observe(receipt: Any) -> None:
            nonlocal outcome
            if not failures or receipt.usage_coverage != "reported_final":
                outcome = receipt.outcome
            model, provider = receipt.served_model_id, receipt.served_provider
            identities[receipt.request_id] = (model, provider)
            reason = (
                f"receipt_coverage:{receipt.usage_coverage}"
                if receipt.usage_coverage != "reported_final"
                else (
                    "receipt_usage_missing"
                    if receipt.usage is None
                    else (
                        "receipt_provider_mismatch"
                        if provider != req["provider"]
                        else "receipt_model_mismatch" if model not in allowed else None
                    )
                )
            )
            if reason:
                failures.append((reason, model, provider))
                session.abort()
                return
            receipts[receipt.request_id] = {
                k: getattr(receipt.usage, k) for k in (*TOKENS, "cache_write_tokens")
            }

        unsubscribe = session.subscribe_requests(observe)
        remove = session.subscribe(receive)
        try:
            await session.prompt(req["task"])
        finally:
            remove()
            unsubscribe()
        aux_count = len(await auxiliary_usage(session))
        reason = (
            "no_turns"
            if not turns
            else (
                "turn_cap_exceeded"
                if len(turns) > req["max_turns"]
                else (
                    "turn_receipt_mismatch"
                    if list(receipts.values()) != turns
                    else "auxiliary_usage" if aux_count else None
                )
            )
        )
        if reason or failures:
            model, provider = next(reversed(identities.values()), (None, None))
            if failures:
                reason, model, provider = failures[0]
            details = ""
            if not turns or any(f[0].startswith("receipt_coverage:") for f in failures):
                # Keep provider diagnostics bounded and scrubbed before they leave this process.
                env = dict(os.environ)
                details = (
                    f" receipt_outcome={diagnostic(outcome, env)[:80]}"
                    f" agent_error={diagnostic(agent_error, env)[-150:]}"
                )
            raise RuntimeError(
                f"reason={reason} requested={req['provider']}/{req['model']} "
                f"got_model={model} got_provider={provider} turns={len(turns)} "
                f"receipts={len(identities)} aux_count={aux_count}{details}"
            )
    return dict(
        raw=raw,
        turns=turns,
        tool_calls=calls,
        ok=ok,
        served_models=[model for model, _ in identities.values()],
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--version"]:
        config = Path(local_operator.__file__).resolve().parents[1] / "pyproject.toml"
        project = tomllib.loads(config.read_text()).get("project", {}) if config.is_file() else {}
        print(
            project["version"]
            if project.get("name") == "local-operator"
            else version("local-operator")
        )
    else:
        print(canonical(asyncio.run(run(json.load(sys.stdin)))))
