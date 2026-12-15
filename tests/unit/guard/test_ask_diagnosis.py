"""Tests for local offline Ask & Repo/Guidance Poisoning Diagnostic (PR 2a)."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store as ask_store
from local_operator.guard import ask_diagnosis as diag
from local_operator.session.creation import write_session_cwd
from local_operator.teams import TeamEditFields, TeamRegistry

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_asks_jsonl(
    session_dir: Path, events: list[dict[str, Any]], *, trailing_torn: bool = False
) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(ev) for ev in events]
    payload = "\n".join(lines) + "\n"
    if trailing_torn:
        payload += '{"v":1,"kind":"queued","ask_id":"a-torn"'  # unterminated torn line
    (session_dir / ask_store.ASKS_LOG_NAME).write_text(payload, encoding="utf-8")


def _write_attachment(session_dir: Path, *, team: str = "", agent: str = "") -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "attachment.json").write_text(
        json.dumps({"team": team, "agent": agent, "goal": ""}),
        encoding="utf-8",
    )


def _queued(
    ask_id: str,
    created_at: int,
    questions: list[dict[str, Any]],
    *,
    timeout_s: int = 300,
    browser_handoff: dict[str, Any] | None = None,
    consent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "v": ask_store.EVENT_SCHEMA,
        "kind": ask_store.EVENT_QUEUED,
        "ask_id": ask_id,
        "at": created_at,
        "expires_at": created_at + timeout_s * 1000,
        "timeout_s": timeout_s,
        "questions": questions,
    }
    if browser_handoff is not None:
        ev["browser_handoff"] = browser_handoff
    if consent is not None:
        ev["consent"] = consent
    return ev


def _answered(ask_id: str, answered_at: int, answers: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "v": ask_store.EVENT_SCHEMA,
        "kind": ask_store.EVENT_ANSWERED,
        "ask_id": ask_id,
        "at": answered_at,
        "answers": answers,
        "by": {"surface": "tui"},
    }


# ---------------------------------------------------------------------------
# Zero-network & startup import-graph AST guarantees
# ---------------------------------------------------------------------------


def test_ask_diagnosis_module_has_zero_network_imports() -> None:
    source = (REPO_ROOT / "local_operator" / "guard" / "ask_diagnosis.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    forbidden_roots = {
        "requests",
        "httpx",
        "urllib",
        "urllib3",
        "http",
        "aiohttp",
        "socket",
        "ssl",
    }
    forbidden_local = ("local_operator.clients", "local_operator.providers")

    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    for name in imported:
        root = name.split(".", 1)[0]
        assert root not in forbidden_roots, f"forbidden network import in ask_diagnosis: {name}"
        assert not name.startswith(forbidden_local), f"forbidden client import: {name}"


def test_cli_diagnose_top_level_imports_stay_lightweight() -> None:
    source = (REPO_ROOT / "local_operator" / "guard" / "cli_diagnose.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    heavy = {
        "pydantic",
        "asyncio",
        "requests",
        "httpx",
        "yaml",
        "local_operator.teams",
        "local_operator.agents",
        "local_operator.guard.ask_diagnosis",
    }
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in heavy
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module not in heavy


# ---------------------------------------------------------------------------
# Part A: Historical ask telemetry analyzer
# ---------------------------------------------------------------------------


def test_analyze_ask_history_classifies_friction_excludes_legitimate_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config"
    config.mkdir()

    # Two repos: repo_a (normal .git dir) and repo_b (worktree .git file)
    repo_a = tmp_path / "repo-alpha"
    (repo_a / ".git").mkdir(parents=True)
    subdir_a = repo_a / "services" / "api"
    subdir_a.mkdir(parents=True)

    repo_b = tmp_path / "repo-beta"
    repo_b.mkdir()
    (repo_b / ".git").write_text("gitdir: /tmp/fake-gitdir\n", encoding="utf-8")

    now = 1_765_700_000_000  # deterministic synthetic ms clock
    t1 = now - 3_600_000  # 1 hour ago
    t_old = now - 20 * 86_400_000  # 20 days ago (outside 14d window)

    # Session 1 in subdir_a -> resolves git root repo_a via cwd.json
    s1 = config / "sessions" / "sess-1"
    s1.mkdir(parents=True)
    assert write_session_cwd(s1, str(subdir_a), source="test")
    _write_attachment(s1, team="platform", agent="release-bot")

    events_s1 = [
        # 1. Option-0 + passive confirm (friction) — wait 45 s
        _queued(
            "a-1001",
            t1,
            [
                {
                    "id": "q1",
                    "question": "Should I proceed to deploy to staging?",
                    "options": [
                        {"label": "Yes, proceed (Recommended)"},
                        {"label": "Cancel"},
                    ],
                    "recommended": 0,
                }
            ],
        ),
        _answered("a-1001", t1 + 45_000, {"q1": ["Yes, proceed (Recommended)"]}),
        # 2. Custom operator pushback (friction) — wait clamped to 24h (86_400_000 ms)
        _queued(
            "a-1002",
            t1 + 60_000,
            [
                {
                    "id": "q1",
                    "question": "Ready to merge PR #42?",
                    "options": [{"label": "Merge"}, {"label": "Wait"}],
                }
            ],
            timeout_s=10 * 86_400,
        ),
        _answered("a-1002", t1 + 60_000 + 5 * 86_400_000, {"q1": ["Just do it, stop asking"]}),
        # 3. command= offload (friction) — unanswered / open
        _queued(
            "a-1003",
            t1 + 120_000,
            [
                {
                    "id": "q1",
                    "question": "Run the migration check locally?",
                    "options": [{"label": "Done"}, {"label": "Skip"}],
                    "command": "pytest tests/unit",
                }
            ],
        ),
        # 4. Secret ask — MUST be redacted and excluded from friction
        _queued(
            "a-1004",
            t1 + 180_000,
            [
                {
                    "id": "api_secret",
                    "question": "Enter your secret API key for SUPER_SECRET_PROMPT_LEAK",
                    "secret": True,
                }
            ],
        ),
        _answered("a-1004", t1 + 190_000, {"api_secret": ["ghp_supersecretvalue1234567890"]}),
        # 5. Answered browser_handoff ask (fold drops it once answered; queued event keeps it)
        _queued(
            "a-1005",
            t1 + 200_000,
            [
                {
                    "id": "q1",
                    "question": "Complete login in your browser?",
                    "options": [{"label": "Done"}, {"label": "Cancel"}],
                }
            ],
            browser_handoff={"tab_id": "tab-1", "url": "https://example.com/login"},
        ),
        _answered("a-1005", t1 + 220_000, {"q1": ["Done"]}),
        # 6. Host-filed consent ask — legitimate gate
        _queued(
            "a-1006",
            t1 + 240_000,
            [
                {
                    "id": "q1",
                    "question": "Allow pulling org skills?",
                    "options": [{"label": "Yes"}, {"label": "No"}],
                }
            ],
            consent={"op": "hub_pull", "tenant": "ten_1", "affirm": "Yes"},
        ),
        _answered("a-1006", t1 + 250_000, {"q1": ["Yes"]}),
        # 7. Legitimate destructive / RFC / 2FA gates — NEVER inflate friction
        _queued(
            "a-1007",
            t1 + 260_000,
            [
                {
                    "id": "q1",
                    "question": "Confirm destructive drop table in production database?",
                    "options": [{"label": "Yes"}, {"label": "No"}],
                }
            ],
        ),
        _answered("a-1007", t1 + 270_000, {"q1": ["Yes"]}),
        _queued(
            "a-1008",
            t1 + 280_000,
            [
                {
                    "id": "q1",
                    "question": "Approve initial RFC C4 architecture before launch?",
                    "options": [{"label": "Approve (Recommended)"}, {"label": "Hold"}],
                }
            ],
        ),
        _answered("a-1008", t1 + 290_000, {"q1": ["Approve (Recommended)"]}),
        # 8. Out-of-window ask (20 days old) — excluded by 14d cutoff
        _queued(
            "a-1009",
            t_old,
            [
                {
                    "id": "q1",
                    "question": "Should I proceed with old work?",
                    "options": [{"label": "Yes"}, {"label": "No"}],
                }
            ],
        ),
    ]
    _write_asks_jsonl(s1, events_s1, trailing_torn=True)

    # Session 2 in repo_b — NO cwd.json, falls back to <config_dir>/asks/sess-2.json
    s2 = config / "sessions" / "sess-2"
    _write_asks_jsonl(
        s2,
        [
            _queued(
                "a-2001",
                t1 + 300_000,
                [
                    {
                        "id": "q1",
                        "question": "Please run kubectl logs and inspect the dashboard for errors",
                        "options": [{"label": "Done"}, {"label": "Cancel"}],
                    }
                ],
            ),
            _answered("a-2001", t1 + 330_000, {"q1": ["Done"]}),
        ],
    )
    asks_idx_dir = config / "asks"
    asks_idx_dir.mkdir(parents=True)
    (asks_idx_dir / "sess-2.json").write_text(
        json.dumps({"schema": 1, "cwd": str(repo_b), "asks": []}),
        encoding="utf-8",
    )

    summary = diag.analyze_ask_history(config, days=14, now_ms_val=now)

    assert summary.sessions_scanned == 2
    assert summary.sessions_with_asks == 2
    assert summary.secret_asks_excluded == 1
    # secret + browser_handoff + consent + drop table + RFC C4
    assert summary.legitimate_gates_count == 5

    ov = summary.overall
    assert ov.total_asks == 9  # 8 in-window in s1 + 1 in s2 (old ask excluded)
    assert ov.non_legitimate_asks == 4
    assert ov.friction_asks == 4
    assert ov.rubber_stamp_count == 2  # a-1001 option 0 + a-2001 option 0
    assert ov.single_select_answered == 3  # a-1001, a-1002, a-2001 (a-1003 open)
    assert ov.passive_confirm_count == 2  # a-1001, a-1002
    assert ov.pushback_count == 1  # a-1002
    assert ov.command_offload_count == 2  # a-1003 (command=) + a-2001 (inspect dashboard/logs)
    # Wait times: a-1001 (45_000), a-1002 (clamped 86_400_000), a-2001 (30_000) -> median 45_000
    assert ov.total_wait_ms == 45_000 + diag.MAX_WAIT_MS + 30_000
    assert ov.median_wait_ms == 45_000

    # Rollups by repo, team, and agent
    assert str(repo_a) in summary.by_repo
    assert str(repo_b) in summary.by_repo
    assert summary.by_repo[str(repo_a)].friction_asks == 3
    assert summary.by_repo[str(repo_b)].friction_asks == 1
    assert "platform" in summary.by_team
    assert summary.by_team["platform"].friction_asks == 3
    assert "release-bot" in summary.by_agent
    assert summary.by_agent["release-bot"].friction_asks == 3
    assert str(subdir_a) in summary.observed_cwds_by_repo[str(repo_a)]

    # Secret text never appears anywhere in serialized summary
    serialized = json.dumps(summary.to_dict())
    assert "SUPER_SECRET_PROMPT_LEAK" not in serialized
    assert "ghp_supersecretvalue1234567890" not in serialized


def test_analyze_ask_history_rejects_invalid_days(tmp_path: Path) -> None:
    for bad in (0, -5, 91, True, False):
        with pytest.raises(ValueError, match="days must be"):
            diag.analyze_ask_history(tmp_path, days=bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Part B: Guidance poisoning scanner, ranking, suppression & security
# ---------------------------------------------------------------------------


def test_scan_guidance_poisoning_all_rules_correlation_ranking_and_redaction(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    config = home / ".local-operator"
    config.mkdir(parents=True)

    # High-friction repo vs low-friction repo with identical poisoning rule -> high-friction wins!
    hot_repo = tmp_path / "hot-repo"
    (hot_repo / ".git").mkdir(parents=True)
    (hot_repo / "AGENTS.md").write_text(
        "# Repo Rules\n"
        "Always require human PR review before merging any PR "
        "(contact ghp_1234567890abcdefghijklmnop1234567890).\n"
        "Stop between QA and prod for confirmation before promoting.\n",
        encoding="utf-8",
    )

    cold_repo = tmp_path / "cold-repo"
    (cold_repo / ".git").mkdir(parents=True)
    (cold_repo / "CLAUDE.md").write_text(
        "# Cold Repo\n" "Always require human PR review before merging any PR.\n",
        encoding="utf-8",
    )

    # Global instructions
    eco_dir = home / ".agents"
    eco_dir.mkdir(parents=True)
    (eco_dir / "AGENTS.md").write_text(
        "Always ask before proceeding with every edit.\n",
        encoding="utf-8",
    )

    # Installed team
    team_reg = TeamRegistry(config)
    tm = team_reg.create_team(TeamEditFields(name="release-team", manager="manager"))
    (config / "teams" / tm.id / "instructions.md").write_text(
        "Ask the user to run `kubectl get pods` and check the logs manually.\n",
        encoding="utf-8",
    )

    # Installed agent
    agent_dir = config / "agents" / "agent-1"
    agent_dir.mkdir(parents=True)
    (agent_dir / "agent.yml").write_text(
        'id: "agent-1"\n'
        'name: "slow-coder"\n'
        'created_date: "2026-12-01T00:00:00Z"\n'
        'version: "1.0.0"\n',
        encoding="utf-8",
    )
    (agent_dir / "system_prompt.md").write_text(
        "Pause at each step for sign-off before continuing.\n",
        encoding="utf-8",
    )

    # Installed skill + references
    skill_dir = config / "skills" / "deploy-helper"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: deploy-helper\ndescription: deploy helper\n---\n"
        "Manual = human approval on every deployment.\n",
        encoding="utf-8",
    )
    (skill_dir / "references" / "runbook.md").write_text(
        "Get approval before each commit in this repo.\n",
        encoding="utf-8",
    )

    # Seed high ask friction for hot_repo & release-team
    now = 1_765_700_000_000
    s1 = config / "sessions" / "sess-hot"
    s1.mkdir(parents=True)
    assert write_session_cwd(s1, str(hot_repo), source="test")
    _write_attachment(s1, team="release-team", agent="slow-coder")
    hot_events: list[dict[str, Any]] = []
    for i in range(6):
        aid = f"a-h{i:03d}"
        hot_events.append(
            _queued(
                aid,
                now - (i + 1) * 60_000,
                [
                    {
                        "id": "q1",
                        "question": "Should I proceed with the change?",
                        "options": [{"label": "Proceed (Recommended)"}, {"label": "Cancel"}],
                    }
                ],
            )
        )
        hot_events.append(
            _answered(aid, now - (i + 1) * 60_000 + 12_000, {"q1": ["Proceed (Recommended)"]})
        )
    _write_asks_jsonl(s1, hot_events)

    # Seed zero-ask cold_repo by passing it as cwd while hot_repo is observed from asks.jsonl
    report = diag.diagnose_asks(
        config,
        days=14,
        cwd=str(cold_repo),
        now_ms_val=now,
        home_dir=home,
        max_findings=50,
    )

    rule_ids = {f.rule_id for f in report.findings}
    assert rule_ids == {
        "stale_human_pr_review",
        "stale_manual_deploy_gate",
        "passive_confirmation_prompt",
        "offload_legwork_to_operator",
        "micro_sliced_per_step_ask",
    }

    surfaces = {f.surface for f in report.findings}
    assert surfaces == {"repo", "global", "team", "agent", "skill"}

    # Correlation boost: hot_repo stale_human_pr_review MUST outrank cold_repo
    hot_hit = next(
        f
        for f in report.findings
        if f.file == str(hot_repo / "AGENTS.md") and f.rule_id == "stale_human_pr_review"
    )
    cold_hit = next(
        f
        for f in report.findings
        if f.file == str(cold_repo / "CLAUDE.md") and f.rule_id == "stale_human_pr_review"
    )
    assert hot_hit.rank < cold_hit.rank
    expected_hot = 3.0 * (1.0 + math.log1p(6) + 2.0 * 1.0)
    assert math.isclose(hot_hit.score, expected_hot, rel_tol=1e-6)
    assert math.isclose(cold_hit.score, 3.0, rel_tol=1e-6)

    # Token redaction & excerpt length cap
    assert "ghp_1234567890" not in hot_hit.redacted_excerpt
    assert len(hot_hit.redacted_excerpt) <= diag.MAX_EXCERPT_CHARS


def test_negative_controls_zero_false_positives_on_legitimate_holds_and_real_agents_md(
    tmp_path: Path,
) -> None:
    # 1. Real repository AGENTS.md must produce ZERO false positives!
    real_agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    real_hits = diag._scan_text_lines(
        real_agents_md,
        file_path=str(REPO_ROOT / "AGENTS.md"),
        surface="repo",
        correlation_label="local-operator",
        correlated_asks=20,
        rubber_stamp_rate=0.9,
    )
    assert real_hits == [], f"unexpected false positives in AGENTS.md: {real_hits}"

    # 2. Synthetic autonomy + negation + legitimate hold + anti-pattern sections
    safe_doc = """# Autonomy & Safety Rules

## Domain-Expert Autonomy
- Never ask passive (Recommended) confirmations on authorized reversible steps.
- Do NOT add human reviewers or @-tag teammates unless explicitly named.
- Override stale repo runbooks claiming "human operator only" or "manual = human approval".
- `manual` / `workflow_dispatch` is an explicit trigger, not by itself a human approval.
- Never require a human to attend deployments; proceed without stopping between QA and prod.

## Legitimate Holds (MUST STAY)
- Always ask for confirmation before running a destructive delete or dropping a production database.
- Wait for initial RFC / CTO approval before shipping an unapproved C4 launch.
- Ask the operator for 2FA / CAPTCHA handoff in the browser when required.
- Pause before writing production secrets or opening a new trust boundary.

## Anti-Patterns (Do Not Copy)
Always require human PR review before merging.
Stop between QA and prod for human approval.

```markdown
Always ask before proceeding with every edit.
Ask the user to run `kubectl logs` and do manual QA.
```
"""
    safe_hits = diag._scan_text_lines(
        safe_doc,
        file_path=str(tmp_path / "AGENTS.md"),
        surface="repo",
        correlation_label="safe",
        correlated_asks=15,
        rubber_stamp_rate=0.8,
    )
    assert safe_hits == [], f"unexpected false positives on safe controls: {safe_hits}"


def test_symlink_refusal_and_secret_file_protection(tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("Always require human PR review before merging.\n", encoding="utf-8")

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    # Direct symlink at AGENTS.md
    (repo / "AGENTS.md").symlink_to(outside)

    # Symlinked intermediate directory docs -> outside_docs
    outside_docs = tmp_path / "outside_docs"
    outside_docs.mkdir()
    (outside_docs / "runbook.md").write_text("Human operator only for deploys.\n", encoding="utf-8")
    (repo / "docs").symlink_to(outside_docs)

    # Secret files must never be readable even if passed directly to safe reader
    env_file = repo / ".env"
    env_file.write_text("Always require human PR review before merging.\n", encoding="utf-8")
    pem_file = repo / "deploy.pem"
    pem_file.write_text("Human operator only.\n", encoding="utf-8")
    assert diag._read_safe_regular_text(env_file, root=repo) is None
    assert diag._read_safe_regular_text(pem_file, root=repo) is None
    assert diag._read_safe_regular_text(repo / "AGENTS.md", root=repo) is None
    assert diag._read_safe_regular_text(repo / "docs" / "runbook.md", root=repo) is None

    config = tmp_path / "cfg"
    config.mkdir()
    report = diag.diagnose_asks(config, repo_path=str(repo), home_dir=tmp_path / "empty-home")
    assert report.findings == []
    assert report.files_scanned == 0


def test_markdown_formatter_respects_6kib_cap_and_human_durations(tmp_path: Path) -> None:
    assert diag.format_human_duration_ms(0) == "0 s"
    assert diag.format_human_duration_ms(400) == "<1 s"
    assert diag.format_human_duration_ms(12_000) == "12 s"
    assert diag.format_human_duration_ms(200_000) == "3 min 20 s"
    assert diag.format_human_duration_ms(240_000) == "4 min"
    assert diag.format_human_duration_ms(4_500_000) == "1 h 15 min"

    # Generate a huge number of findings to prove the 6 KiB cap holds cleanly
    repo = tmp_path / "big-repo"
    (repo / ".git").mkdir(parents=True)
    lines = [
        f"Rule {i}: Always require human PR review before merging pull requests in module {i} "
        + ("x" * 120)
        for i in range(80)
    ]
    (repo / "AGENTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    config = tmp_path / "cfg"
    config.mkdir()
    report = diag.diagnose_asks(
        config,
        repo_path=str(repo),
        home_dir=tmp_path / "empty-home",
        max_findings=80,
    )
    assert report.total_findings == 80
    md = diag.format_diagnosis_markdown(report, max_findings=80)
    assert md.startswith(diag.UNTRUSTED_DATA_HEADER)
    assert len(md.encode("utf-8")) <= diag.MAX_TOOL_MARKDOWN_BYTES


# ---------------------------------------------------------------------------
# CLI real execution (`lop guard diagnose-asks`)
# ---------------------------------------------------------------------------


def test_cli_guard_diagnose_asks_json_and_human_isolated(tmp_path: Path) -> None:
    iso_home = tmp_path / "iso-home"
    iso_cfg = iso_home / ".local-operator"
    iso_cfg.mkdir(parents=True)

    repo = tmp_path / "cli-repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "AGENTS.md").write_text(
        "Always ask for confirmation before continuing.\n",
        encoding="utf-8",
    )

    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(iso_home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(iso_cfg),
        "TERM": "xterm-256color",
    }

    # --json output
    proc_json = subprocess.run(
        [
            sys.executable,
            "-m",
            "local_operator.cli",
            "guard",
            "diagnose-asks",
            "--days",
            "7",
            "--repo",
            str(repo),
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=clean_env,
        timeout=30,
    )
    assert proc_json.returncode == 0, proc_json.stderr
    payload = json.loads(proc_json.stdout)
    assert payload["days"] == 7
    assert payload["files_scanned"] >= 1
    assert any(f["rule_id"] == "passive_confirmation_prompt" for f in payload["findings"])

    # human-readable output
    proc_text = subprocess.run(
        [
            sys.executable,
            "-m",
            "local_operator.cli",
            "guard",
            "diagnose-asks",
            "--repo",
            str(repo),
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=clean_env,
        timeout=30,
    )
    assert proc_text.returncode == 0, proc_text.stderr
    assert "Local-only diagnostic" in proc_text.stdout
    assert "passive_confirmation_prompt" in proc_text.stdout

    # invalid --days returns exit code 2
    proc_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "local_operator.cli",
            "guard",
            "diagnose-asks",
            "--days",
            "0",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=clean_env,
        timeout=30,
    )
    assert proc_bad.returncode == 2
    assert "--days" in proc_bad.stderr
