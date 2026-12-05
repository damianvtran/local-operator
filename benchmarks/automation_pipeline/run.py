"""Run counterbalanced pairs; write a self-describing evidence bundle even on an audited stop."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from .arms import (
    PROFILE_FLAG,
    ROOT,
    child,
    isolated,
    mock,
    probe_lop_version,
    reconcile_cc_usage,
    run_claude_code_record,
    run_lop_record,
)
from .corpus import Row, build_corpus, canonical, corpus_sha256
from .pricing import COMPONENTS, DEFAULT_MODEL, RATES, acceptable_served_models, costs
from .prompt import PREFIX, prompt
from .scorer import audit_calls, score, score_receipt
from .stats import paired

STRATA = ("active-oss", "legacy-archived", "commercial-or-sparse")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reverify(bundle: Path) -> str:
    """Replay completed pairs only; verify files before interpreting any receipt."""
    from .mcp_server import audit_result, fetch, search

    files = {"REPORT.md", "summary.json", "records.jsonl"}
    entries = list(bundle.iterdir())
    if {p.name for p in entries} != files | {"SHA256SUMS"} or any(
        p.is_symlink() or not p.is_file() for p in entries
    ):
        raise ValueError("unexpected bundle inventory")
    expected = {f"{sha((bundle / name).read_bytes())}  {name}" for name in files}
    lines = (bundle / "SHA256SUMS").read_text().splitlines()
    if len(lines) != len(files) or set(lines) != expected:
        raise ValueError("checksum mismatch or incomplete manifest")

    def check(actual: object, stored: object, label: str) -> None:
        # Canonical JSON distinguishes booleans from numbers and checks every nested metric.
        if canonical(actual) != canonical(stored):
            raise ValueError(f"{label} mismatch")

    summary = json.loads((bundle / "summary.json").read_text())
    identity = summary["run_identity"]
    if identity["mode"] == "live" and not (
        isinstance(identity.get("lop_version"), str) and identity["lop_version"].strip()
    ):
        raise ValueError("missing live SDK version")
    check(identity, summary["meta"], "run identity")
    check(corpus_sha256(), identity["corpus_sha256"], "corpus hash")
    check(sha(PREFIX.encode()), identity["prefix_sha256"], "prefix hash")
    check("complete", summary["stop"], "completion")
    records, _, truth = build_corpus()
    strata = identity["strata"]
    groups = [[r for r in records if r["stratum"] == s] for s in strata]
    targets = [
        records[0],
        *[r for cohort in zip(*groups, strict=True) for r in cohort][: identity["limit"]],
    ]
    pairs = [json.loads(line) for line in (bundle / "records.jsonl").read_text().splitlines()]
    rates = tuple(identity["rates"][k] for k in COMPONENTS)
    total = 0.0
    for i, (pair, record) in enumerate(zip(pairs, targets, strict=True)):
        rid = record["id"]
        check(record, pair["record"], f"{rid} target")
        check(identity, pair["meta"], f"{rid} identity")
        check(sha(prompt(record).encode()), pair["prompt_sha256"], f"{rid} prompt")
        order = ["cc", "lop"] if i and (i - 1) % 2 else ["lop", "cc"]
        check(order, pair["order"], f"{rid} arm order")
        for arm in order:
            row = pair[arm]
            label = f"{rid}/{arm}"
            live = identity["mode"] == "live"
            if identity["mode"] not in ("offline", "dry_run", "live"):
                raise ValueError("unknown receipt mode")
            if live:
                for receipt in [*row["turns"], row.get("model_usage", {})]:
                    if "provider" in receipt:
                        check(identity["provider"], receipt["provider"], label + " provider")
                models = row["served_models"]
                if (
                    len(models) != len(row["turns"])
                    or not models
                    or not set(models) <= acceptable_served_models(identity["model"])
                ):
                    raise ValueError(label + " served_models mismatch")
            if "model_usage" in row or (live and arm == "cc"):
                report = row["model_usage"]
                if "canonicalModel" in report and report[
                    "canonicalModel"
                ] not in acceptable_served_models(identity["model"]):
                    raise ValueError(label + " canonicalModel mismatch")
                reconcile_cc_usage(row["turns"], report)
            if (
                type(row["ok"]) is not bool
                or type(row["exit_status"]) is not int
                or (row["ok"] and row["exit_status"] != 0)
            ):
                raise ValueError(label + " exit_status mismatch")
            if row["ok"] and not row["score"]["completed"]:
                raise ValueError(label + " score mismatch: incomplete successful row")
            check(
                sum(
                    t["cache_write_tokens"]
                    for t in row["turns"]
                    if not (t["cache_write_5m_tokens"] or t["cache_write_1h_tokens"])
                ),
                row["unsplit_cache_write_tokens"],
                label + " unsplit cache write",
            )
            prefix = ("mcp__catalog_" if arm == "lop" else "mcp__catalog__") if live else ""
            # Concurrent tool calls may reach stdio in a different order from model dispatch.
            check(
                sorted(row["tool_calls"]),
                sorted(prefix + call["tool"] for call in row["audit"]),
                label + " tool_calls",
            )
            for call in row["audit"]:
                if call["tool"] not in ("search", "fetch"):
                    raise ValueError(label + " unexpected audit tool")
                data = (fetch if call["tool"] == "fetch" else search)(**call["args"])
                for key, value in audit_result(data).items():
                    check(value, call[key], label + " audit " + key)
            components = costs(
                row["turns"], rates, cache_write_ttl_fallback=identity["cache_write_ttl_fallback"]
            )
            check(components, row["costs"], label + " costs")
            usd = sum(components.values())
            check(usd, row["usd"], label + " usd")
            total += usd
            check(
                score_receipt(row["raw"], truth[rid], row["audit"], row["ok"]),
                row["score"],
                label + " score",
            )
    check(total, summary["known_spend_including_warmup"], "total spend")
    measured = pairs[1:]
    primary = paired(measured)
    check(primary, summary["primary"], "primary statistics")
    check(
        {s: paired([p for p in measured if p["record"]["stratum"] == s]) for s in strata},
        summary["by_stratum"],
        "stratum statistics",
    )
    ratio = primary.get("ratio")
    formatted = f"{ratio:.4f}x" if ratio is not None else "undefined"
    return (
        f"Verified {len(measured)} measured pairs + warmup: checksums, scores, costs "
        f"and statistics agree; ratio {formatted}. No model calls."
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--structured-output", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--reverify",
        type=Path,
        metavar="BUNDLE_DIR",
        help="Recompute a complete saved batch offline",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--provider", choices=("anthropic", "bedrock"), default="bedrock")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--region", default="ca-central-1")
    p.add_argument(PROFILE_FLAG, dest="profile")
    p.add_argument("--effort", choices=["medium"], default="medium")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--timeout-s", type=float, default=180)
    p.add_argument("--limit", type=int, default=36)
    p.add_argument("--strata", default=",".join(STRATA))
    p.add_argument("--budget-usd", type=float, default=None)
    p.add_argument("--lop-python")
    p.add_argument("--claude-bin", default=shutil.which("claude"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--cache-write-ttl-fallback",
        choices=["5m"],
        help="Explicit assumption for entirely unsplit writes on both arms",
    )
    p.add_argument("--custom-rates", help="Comma-separated USD/M tokens: " + ",".join(COMPONENTS))
    o = p.parse_args()
    if o.reverify is not None:
        try:
            print(reverify(o.reverify))
        except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
            p.exit(1, f"Verification failed: {exc}\n")
        return 0
    if (
        not 1 <= o.limit <= 36
        or not (o.max_turns > 0 and 0 < o.timeout_s < math.inf)
        or (o.budget_usd is not None and not 0 <= o.budget_usd < math.inf)
    ):
        p.error("invalid limits")
    strata = o.strata.split(",")
    if set(strata) - set(STRATA) or len(set(strata)) != len(strata):
        p.error("invalid strata")
    if not o.dry_run and not o.claude_bin:
        p.error("claude executable required")
    try:
        rates = tuple(map(float, o.custom_rates.split(","))) if o.custom_rates else RATES[o.model]
        costs([], rates)
    except (ValueError, KeyError) as exc:
        p.error(str(exc) + "; provide --custom-rates")
    out = (o.out or Path(tempfile.mkdtemp(prefix="automation-report-"))).resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        p.error("--out must be empty")
    records, _, truth = build_corpus()
    groups = [[r for r in records if r["stratum"] == s] for s in strata]
    targets = [records[0], *[r for cohort in zip(*groups, strict=True) for r in cohort][: o.limit]]
    pairs: list[Row] = []
    total = 0.0
    stop = "complete"
    errors = False
    with tempfile.TemporaryDirectory(prefix="automation-arms-") as temp:
        base = Path(temp).resolve()
        # Both clients walk ancestors for instructions. Refuse a customized TMPDIR
        # beneath a checkout or a real arm home rather than measure that hidden input.
        if any(
            any(
                (d / f).exists()
                for f in ("CLAUDE.md", "AGENTS.md", ".git", ".local-operator", ".claude")
            )
            for d in base.parents
        ):
            p.error("choose a clean TMPDIR outside project and home directories")
        env = isolated(base / "versions", o)

        def version(cmd: list[str]) -> str:
            rc, text, _ = child(cmd, base, env, "", 30)
            if rc:
                raise ValueError("version check failed: " + Path(cmd[0]).name)
            return text.strip()

        optional_sdk = o.dry_run and o.lop_python is None
        o.lop_python = o.lop_python or sys.executable
        # Check in the selected interpreter and isolated cwd, not in the kit process
        # (where the checkout itself is importable). Only absence is optional:
        # a present but broken SDK must still fail its normal version probe.
        sdk_absent = (
            optional_sdk
            and version(
                [
                    o.lop_python,
                    "-c",
                    "import importlib.util as u; print(u.find_spec('local_operator') is None)",
                ]
            )
            == "True"
        )
        meta = dict(
            structured_output=o.structured_output,
            mode="offline" if o.dry_run else "live",
            provider=o.provider,
            model=o.model,
            region=o.region if o.provider == "bedrock" else None,
            effort=o.effort,
            max_turns=o.max_turns,
            timeout_s=o.timeout_s,
            limit=o.limit,
            strata=strata,
            budget_usd=o.budget_usd,
            git_sha=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            source_version=tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
                "version"
            ],
            corpus_sha256=corpus_sha256(),
            prefix_sha256=sha(PREFIX.encode()),
            runner_sha256=sha(
                b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")))
            ),
            rates=dict(zip(COMPONENTS, rates, strict=True)),
            cache_write_ttl_fallback=o.cache_write_ttl_fallback,
            lop_version=None if sdk_absent else probe_lop_version(o.lop_python, base, env),
            claude_version=version([o.claude_bin, "--version"]) if o.claude_bin else None,
        )
        with (out / "records.jsonl").open("x") as stream:
            for i, r in enumerate(targets):
                if o.budget_usd is not None and total >= o.budget_usd:
                    stop = "pre-pair budget"
                    break
                order = ("cc", "lop") if i > 0 and (i - 1) % 2 else ("lop", "cc")
                pair: Row = dict(
                    record=r, order=order, meta=meta, prompt_sha256=sha(prompt(r).encode())
                )
                for arm in order:
                    root = base / arm
                    cwd = root / "work"
                    cwd.mkdir(parents=True, exist_ok=True)
                    audit = root / (r["id"] + ".jsonl")
                    try:
                        runner = run_lop_record if arm == "lop" else run_claude_code_record
                        row = (
                            mock(r, audit)
                            if o.dry_run
                            else runner(o, root / "home", cwd, audit, prompt(r))
                        )
                        row["unsplit_cache_write_tokens"] = sum(
                            t["cache_write_tokens"]
                            for t in row["turns"]
                            if not (t["cache_write_5m_tokens"] or t["cache_write_1h_tokens"])
                        )
                        row["costs"] = costs(
                            row["turns"], rates, cache_write_ttl_fallback=o.cache_write_ttl_fallback
                        )
                        row["usd"] = sum(row["costs"].values())
                        total += row["usd"]
                        row["score"] = score(row["raw"], truth[r["id"]], audit, row["ok"])
                        pair[arm] = row
                    except (
                        ValueError,
                        RuntimeError,
                        OSError,
                        subprocess.SubprocessError,
                        KeyError,
                    ) as exc:
                        detail = re.sub(r"/(?:Users|home)/[^\s\"\x27]+", "<local-path>", str(exc))
                        stop = f'{arm} {r["id"]}: {type(exc).__name__}: {detail}'
                        errors = True
                        pair[arm] = {"error": stop}
                    pair[arm]["audit"] = audit_calls(audit)
                    if errors:
                        break
                print(canonical(pair), file=stream, flush=True)
                if errors:
                    break
                if i:
                    pairs.append(pair)
    aggregate = paired(pairs)
    by = {s: paired([p for p in pairs if p["record"]["stratum"] == s]) for s in strata}
    summary = dict(
        run_identity=meta,
        meta=meta,
        primary=aggregate,
        by_stratum=by,
        stop=stop,
        known_spend_including_warmup=total,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    verdict = "Offline fixture only; no model ran." if o.dry_run else "Not established."
    if (
        not o.dry_run
        and len(pairs) == 36
        and all(
            aggregate[k] is not None and aggregate[k] <= 0.5
            for k in ("fieller_upper", "bootstrap_upper")
        )
        and all(
            aggregate["bootstrap_lower"][k] >= 0
            for k in ("eligible_accuracy", "grounded_factual_fill")
        )
        and aggregate["hallucination_delta_upper"] <= 0
        and all(
            aggregate[a]["counts"]["completed"] == aggregate[a]["counts"]["schema_valid"] == 36
            for a in ("lop", "cc")
        )
    ):
        verdict = "Full paired run meets the cost and primary quality bounds."
    (out / "REPORT.md").write_text(
        f"# Automation pipeline benchmark\n\n{verdict}\n\n"
        f"Measured pairs: {len(pairs)}. Stop: {stop}. "
        f"Known spend including warmup: ${total:.6f}.\n\n"
        f"## Run identity\n```json\n{json.dumps(meta, indent=2)}\n```\n\n## Paired measurements\n"
        f"```json\n{json.dumps(aggregate, indent=2)}\n```\n\n"
        "See summary.json for stratum estimates.\n"
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(f.read_bytes())}  {f.name}\n" for f in sorted(out.iterdir()))
    )
    print(f"{len(pairs)} primary pairs; {stop}; {out}")
    return int(errors)


if __name__ == "__main__":
    raise SystemExit(main())
