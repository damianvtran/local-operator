"""Unit and real-path tests for ``local_operator.harness.artifact_ledger``."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from local_operator.harness.artifact_ledger import (
    DEFAULT_MANIFEST_MAX_CHARS,
    MAX_COMMAND_SUMMARY_CHARS,
    MAX_MUTATING_COMMANDS,
    MAX_SOURCE_FILES_READ,
    ExecutionArtifactLedger,
)


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
    }
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_pure_readonly_session_has_zero_mutations(tmp_path: Path) -> None:
    ledger = ExecutionArtifactLedger(cwd=tmp_path)

    ledger.record_tool_execution("read", {"path": "data/sales.csv"}, "a,b\n1,2", False)
    ledger.record_tool_execution(
        "grep", {"path": "docs/spec.md", "pattern": "total"}, "line 1", False
    )
    ledger.record_tool_execution("glob", {"pattern": "**/*.py"}, "main.py", False)
    ledger.record_tool_execution("todo", {"op": "init", "items": ["check"]}, "ok", False)
    ledger.record_tool_execution("list", {"path": "."}, "sales.csv", False)
    ledger.record_tool_execution("web_search", {"query": "python docs"}, "results", False)
    ledger.record_tool_execution("web_fetch", {"url": "https://example.com"}, "ok", False)
    ledger.record_tool_execution("mcp__catalog_search", {"query": "x"}, "ok", False)
    ledger.record_tool_execution("mcp__catalog_fetch", {"id": "1"}, "ok", False)
    ledger.record_tool_execution("mcp__desktop_ui_tree", {}, "tree", False)
    ledger.record_tool_execution("browser", {"action": "screenshot"}, "img", False)
    ledger.record_tool_execution(
        "bash", {"command": "ls -la && git status && cat data/sales.csv"}, "ok", False
    )
    ledger.record_tool_execution("eval", {"code": "print(sum([1, 2, 3]))"}, "6", False)

    assert ledger.mutation_count == 0
    assert ledger.mutated_files == ()
    assert ledger.mutating_commands == ()
    assert ledger.source_files_read == ("data/sales.csv", "docs/spec.md")


def test_source_files_prioritize_primary_formats_and_skip_sensitive_paths(tmp_path: Path) -> None:
    ledger = ExecutionArtifactLedger(cwd=tmp_path)

    # Sensitive files must never enter the manifest.
    for sensitive in (
        ".env",
        ".env.production",
        "config/credentials.json",
        "keys/id_rsa",
        "certs/server.pem",
        "certs/private.key",
        ".ssh/config",
        ".aws/credentials",
        "gcp-service-account.json",
        "auth_store.sqlite",
    ):
        ledger.record_tool_execution("read", {"path": sensitive}, "secret", False)

    # Failed read must also be ignored.
    ledger.record_tool_execution("read", {"path": "missing.csv"}, "not found", True)

    # Benign example env + primary source files + 20 non-primary files.
    ledger.record_tool_execution("read", {"path": ".env.example"}, "FOO=bar", False)
    primary = [f"inputs/file_{i}.csv" for i in range(6)] + [
        "inputs/report.xlsx",
        "inputs/brief.pdf",
        "inputs/notes.docx",
        "inputs/config.yaml",
    ]
    for path in primary:
        ledger.record_tool_execution("read", {"path": path}, "content", False)
    for i in range(20):
        ledger.record_tool_execution("read", {"path": f"assets/blob_{i}.bin"}, "bytes", False)

    sources = ledger.source_files_read
    assert len(sources) == MAX_SOURCE_FILES_READ
    # Every primary data/source file survives eviction despite 20 later non-primary reads.
    for path in primary:
        assert path in sources
    assert ".env" not in sources
    assert "config/credentials.json" not in sources
    assert "keys/id_rsa" not in sources
    assert "gcp-service-account.json" not in sources


def test_explicit_mutations_commands_gui_and_git_push_tracking(tmp_path: Path) -> None:
    secret = "sk-ant-super-secret-value-99999"
    ledger = ExecutionArtifactLedger(cwd=tmp_path, secrets=(secret,))

    # Failed write is not added to mutated_files.
    ledger.record_tool_execution("write", {"path": "failed.txt"}, "EACCES", True)
    assert ledger.mutated_files == ()
    assert ledger.mutation_count == 0

    # Successful explicit file mutations.
    ledger.record_tool_execution("write", {"path": "out/summary.md"}, "wrote", False)
    ledger.record_tool_execution(
        "edit",
        {"path": "raw.py"},
        "edited",
        False,
        details={"path": str(tmp_path / "src/app.py")},
    )
    ledger.record_tool_execution("generate_image", {"output_path": "out/hero.png"}, "ok", False)

    # GUI / browser state-changing tools increment mutation_count.
    ledger.record_tool_execution(
        "mcp__desktop_actions", {"actions": [{"kind": "click"}]}, "ok", False
    )
    ledger.record_tool_execution("browser", {"action": "click", "selector": "#submit"}, "ok", False)

    # 10 mutating bash/eval commands -> only last 8 retained, each <= 160 chars & scrubbed.
    for idx in range(10):
        long_arg = "x" * 220
        ledger.record_tool_execution(
            "bash",
            {"command": f"python3 build.py --step={idx} --token={secret} --pad={long_arg}"},
            f"exit_code: {idx % 2}\nstdout:\nok",
            is_error=(idx % 2 == 1),
        )

    ledger.record_tool_execution(
        "eval",
        {"code": "Path('out/chart.png').write_bytes(data)"},
        "exit_code: 0",
        False,
    )
    ledger.record_tool_execution(
        "bash",
        {"command": f"git push -u https://user:{secret}@github.com/org/repo.git feat/demo"},
        "exit_code: 0",
        False,
    )

    assert "out/summary.md" in ledger.mutated_files
    assert "src/app.py" in ledger.mutated_files
    assert "out/hero.png" in ledger.mutated_files
    assert ledger.visual_deliverables == ("out/hero.png",)
    assert len(ledger.mutating_commands) == MAX_MUTATING_COMMANDS
    for cmd in ledger.mutating_commands:
        assert len(cmd.summary) <= MAX_COMMAND_SUMMARY_CHARS
        assert secret not in cmd.summary
    assert len(ledger.git_pushed_refs) == 1
    assert secret not in ledger.git_pushed_refs[0]
    assert "feat/demo" in ledger.git_pushed_refs[0]
    # 3 explicit file mutations + 2 GUI/browser + 10 bash + 1 eval + 1 git push = 17
    assert ledger.mutation_count == 17


def test_real_git_repo_and_workspace_delta_scan(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    extra = tmp_path / "Downloads"
    extra.mkdir()

    # Create pre-existing files before turn start.
    (repo / "old.txt").write_text("before\n", encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "add", "old.txt")
    _git(repo, "commit", "-m", "initial commit")
    start_head = _git(repo, "rev-parse", "HEAD")

    # Excluded heavy/trash directories created before/during turn must be skipped.
    for ignored_rel in (
        "node_modules/pkg/index.js",
        ".venv/lib/site.py",
        "__pycache__/mod.pyc",
        ".cache/temp.dat",
        ".local/share/Trash/files/deleted.pdf",
    ):
        p = repo / ignored_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ignored\n", encoding="utf-8")

    # Small sleep to ensure new files have strictly newer mtime_ns than turn_start_ns.
    time.sleep(0.02)
    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    # Simulate bash/GUI/browser-created files after turn start.
    committed = repo / "reports" / "quarterly.pdf"
    committed.parent.mkdir(parents=True, exist_ok=True)
    committed.write_bytes(b"%PDF-1.4\n")
    _git(repo, "add", "reports/quarterly.pdf")
    _git(repo, "commit", "-m", "add quarterly report")

    dirty_slide = repo / "deck.pptx"
    dirty_slide.write_bytes(b"PK\x03\x04")
    downloaded_chart = extra / "chart.png"
    downloaded_chart.write_bytes(b"\x89PNG\r\n\x1a\n")
    # Sensitive file created during turn must never leak into manifest.
    (repo / ".env").write_text("API_KEY=sk-ant-leak-1234567890\n", encoding="utf-8")

    ledger = ExecutionArtifactLedger(cwd=repo)
    ledger.record_tool_execution("read", {"path": str(repo / "old.txt")}, "before", False)
    delta = ledger.snapshot_workspace_delta(
        repo,
        turn_start_ns=turn_start_ns,
        extra_roots=(extra,),
        git_start_head=start_head,
    )

    assert delta.git is not None
    assert delta.git.branch == "main"
    assert any("add quarterly report" in c for c in delta.git.commits)
    assert "deck.pptx" in delta.git.dirty_files
    assert "reports/quarterly.pdf" in ledger.mutated_files
    assert "deck.pptx" in ledger.mutated_files
    assert str(downloaded_chart.resolve()) in ledger.mutated_files
    assert ".env" not in ledger.mutated_files
    assert not any(
        "node_modules" in p or "__pycache__" in p or "Trash" in p for p in ledger.mutated_files
    )
    assert "reports/quarterly.pdf" in ledger.visual_deliverables
    assert "deck.pptx" in ledger.visual_deliverables
    assert str(downloaded_chart.resolve()) in ledger.visual_deliverables
    assert delta.elapsed_ms < 2000.0

    manifest = ledger.render_manifest(todo_state="- [x] Build report\n- [x] Export slides")
    assert len(manifest) <= DEFAULT_MANIFEST_MAX_CHARS
    assert "Source files read:" in manifest
    assert "old.txt" in manifest
    assert "Files created/modified:" in manifest
    assert "Visual deliverables" in manifest
    assert "Git activity:" in manifest
    assert "add quarterly report" in manifest
    assert "Todo state:" in manifest
    assert ".env" not in manifest


def test_render_manifest_enforces_strict_bounds_and_scrubs_credential_shapes(
    tmp_path: Path,
) -> None:
    explicit_secret = "my-custom-runtime-token-778899"
    dsn = "postgres://admin:SuperSecretPass99@db.example.com:5432/prod"
    ledger = ExecutionArtifactLedger(cwd=tmp_path)

    for i in range(25):
        ledger.record_tool_execution(
            "write", {"path": f"outputs/deliverable_{i:02d}_" + "a" * 80 + ".pdf"}, "ok", False
        )
    ledger.record_tool_execution(
        "bash",
        {"command": f"psql '{dsn}' -c 'INSERT INTO t VALUES (1)' # {explicit_secret}"},
        "exit_code: 0",
        False,
    )

    manifest = ledger.render_manifest(max_chars=3000, secrets=(explicit_secret,))
    assert len(manifest) <= 3000
    assert explicit_secret not in manifest
    assert "SuperSecretPass99" not in manifest
    assert "[redacted]" in manifest

    tight = ledger.render_manifest(max_chars=240, secrets=(explicit_secret,))
    assert len(tight) <= 240
    assert tight.endswith("[... truncated]")


def test_workspace_delta_respects_dentry_cap(tmp_path: Path) -> None:
    turn_start_ns = time.time_ns() - 10_000_000_000
    for i in range(40):
        (tmp_path / f"f_{i:02d}.txt").write_text("x", encoding="utf-8")

    ledger = ExecutionArtifactLedger(cwd=tmp_path)
    delta = ledger.snapshot_workspace_delta(
        tmp_path,
        turn_start_ns=turn_start_ns,
        max_dentries=10,
    )
    assert delta.truncated is True
    assert delta.scanned_dentries <= 11
