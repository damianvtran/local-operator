"""Unit and real-path tests for ``local_operator.harness.artifact_ledger``."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from local_operator.harness.artifact_ledger import (
    _SKIP_HOME_RUNTIME_DIRS,
    _SKIP_RUNTIME_SUBPATHS,
    DEFAULT_MANIFEST_MAX_CHARS,
    DEFAULT_SCAN_MAX_DENTRIES,
    MAX_COMMAND_SUMMARY_CHARS,
    MAX_GIT_DIFF_STAT_CHARS,
    MAX_GUARDRAIL_BLOCKS,
    MAX_MUTATING_COMMANDS,
    MAX_REFERENCED_URLS,
    MAX_SOURCE_FILES_READ,
    MAX_TAB_TITLE_DISPLAY_CHARS,
    MAX_TAB_URL_DISPLAY_CHARS,
    MAX_URL_DISPLAY_CHARS,
    PRIMARY_SOURCE_EXTENSIONS,
    SKIP_DIR_NAMES,
    VISUAL_DELIVERABLE_EXTENSIONS,
    ExecutionArtifactLedger,
    _detect_gui_app_launch,
    _extract_bash_path_candidates,
    _extract_git_push_refs,
    _is_ephemeral_or_lock_filename,
    _is_mutating_eval_code,
    _is_mutating_shell_command,
    _is_skipped_runtime_dir,
    _is_xdg_template_path,
    capture_workspace_baseline,
    is_ephemeral_or_lock_filename,
    is_xdg_template_path,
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

    base_stats, _ = capture_workspace_baseline(repo)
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

    # Pre-existing dirty tracked file (mtime 1h before turn): reported in git
    # metadata ONLY, never in mtime-proven passive discoveries. Exclude its
    # post-turn mtime change via old mtime_ns (outside the turn window).
    pre_dirty = repo / "old.txt"
    old_ns = time.time_ns() - 3600 * 10**9
    pre_dirty.write_text("pre-existing dirty change\n", encoding="utf-8")
    os.utime(pre_dirty, ns=(old_ns, old_ns))

    ledger = ExecutionArtifactLedger(cwd=repo)
    ledger.record_tool_execution("read", {"path": str(repo / "old.txt")}, "before", False)
    delta = ledger.snapshot_workspace_delta(
        repo,
        turn_start_ns=turn_start_ns,
        extra_roots=(extra,),
        git_start_head=start_head,
        baseline_stats=base_stats,
    )
    assert delta.git is not None
    assert "old.txt" in delta.git.dirty_files
    assert "old.txt" not in delta.discovered_files

    # Snapshots are pure (never mutate ledger files as a side effect); callers
    # explicitly merge validated discoveries via ``record_discovered_files``.
    assert ledger.mutated_files == ()
    assert "reports/quarterly.pdf" in delta.discovered_files
    assert "deck.pptx" in delta.discovered_files
    assert str(downloaded_chart.resolve()) in delta.discovered_files
    ledger.record_discovered_files(delta.discovered_files)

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


@pytest.mark.parametrize(
    "command",
    [
        "grep -E 'foo|bar' notes.txt",
        "jq '.items | length' data.json",
        "awk '{x=1; print x}' data.txt",
        'echo "hello; world"',
        "awk '$3 > 5' data.csv",
        "awk '{if ($3 > 5) print ($1 > 0)}' data.csv",
        "echo '$(literal)'",
        "echo '>'",
        "git branch",
        "git branch -a",
        "git branch -r",
        "git branch -vv",
        "git branch --show-current",
        "git branch --list 'feat/*'",
        "git branch 2>/dev/null",
        "git tag",
        "git tag -l 'v*'",
        "git tag --verify v1.0.0",
    ],
)
def test_quote_aware_readonly_shell_classification(command: str) -> None:
    assert _is_mutating_shell_command(command) is False, command


@pytest.mark.parametrize(
    "command",
    [
        "echo $(touch pwn)",
        "echo `touch pwn`",
        'echo "prefix $(id > /tmp/out)"',
        "awk '{print > \"out.txt\"}' data.csv",
        'awk \'{printf "%s\\n", $1 >> "out.txt"}\' data.csv',
        "awk 'BEGIN { system(\"touch x\") }'",
        "git branch new-feature",
        "git branch -d old-feature",
        "git branch -D old-feature",
        "git branch -m old new",
        "git tag v1.0.0",
        "git tag -a v1.0.0 -m release",
        "git tag -d v1.0.0",
    ],
)
def test_quote_aware_mutating_shell_classification(command: str) -> None:
    assert _is_mutating_shell_command(command) is True, command


def test_quoted_git_push_string_is_not_recorded_as_pushed_ref() -> None:
    assert _extract_git_push_refs('echo "foo && git push origin main"') == []
    assert _extract_git_push_refs("git status && git push origin feat/x") == ["origin feat/x"]


def test_runtime_secret_straddling_160_char_boundary_is_scrubbed_before_truncation(
    tmp_path: Path,
) -> None:
    runtime_secret = "CANARY_SECRET_STRADDLING_BOUNDARY_987654321"

    # Case 1: Secret starts at char 145 and straddles the 160-char ceiling -> scrubbed to
    # full ``[redacted]`` with zero plaintext leakage.
    prefix_145 = "python3 build.py --note=" + ("a" * 121)
    cmd_145 = f"{prefix_145}{runtime_secret} --done"
    assert cmd_145.index(runtime_secret) == 145

    ledger = ExecutionArtifactLedger(cwd=tmp_path)
    ledger.record_tool_execution("bash", {"command": cmd_145}, "exit_code: 0", False)
    manifest_145 = ledger.render_manifest(secrets=(runtime_secret,))
    assert runtime_secret not in manifest_145
    assert runtime_secret[:6] not in manifest_145
    assert "[redacted]" in manifest_145

    # Case 2: Secret starts at char 155 and straddles the 157-char truncation cut ->
    # scrubbed before truncation so zero plaintext prefix leaks and marker is not sliced.
    prefix_155 = "python3 build.py --note=" + ("b" * 131)
    cmd_155 = f"{prefix_155}{runtime_secret} --done"
    assert cmd_155.index(runtime_secret) == 155

    ledger2 = ExecutionArtifactLedger(cwd=tmp_path)
    ledger2.record_tool_execution("bash", {"command": cmd_155}, "exit_code: 0", False)
    manifest_155 = ledger2.render_manifest(secrets=(runtime_secret,))
    assert runtime_secret not in manifest_155
    assert runtime_secret[:4] not in manifest_155
    assert "[re..." not in manifest_155


def test_symlinks_pointing_to_sensitive_targets_are_filtered_everywhere(tmp_path: Path) -> None:
    outside_env = tmp_path / ".env"
    outside_env.write_text("SECRET_KEY=top-secret-value\n", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "readme.md").write_text("hello\n", encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "add", "readme.md")
    _git(repo, "commit", "-m", "init")
    start_head = _git(repo, "rev-parse", "HEAD")

    time.sleep(0.02)
    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    # Create a benign-named symlink pointing at ../.env (untracked first, plus a committed one).
    dirty_link = repo / "notes.txt"
    dirty_link.symlink_to("../.env")

    committed_link = repo / "committed_notes.txt"
    committed_link.symlink_to("../.env")
    _git(repo, "add", "committed_notes.txt")
    _git(repo, "commit", "-m", "add symlink")

    benign_file = repo / "report.md"
    benign_file.write_text("clean report\n", encoding="utf-8")

    ledger = ExecutionArtifactLedger(cwd=repo)
    ledger.record_tool_execution("read", {"path": "notes.txt"}, "ignored", False)
    ledger.record_tool_execution("write", {"path": "notes.txt"}, "ignored", False)
    delta = ledger.snapshot_workspace_delta(
        repo,
        turn_start_ns=turn_start_ns,
        git_start_head=start_head,
    )
    assert "report.md" in delta.discovered_files
    assert "notes.txt" not in delta.discovered_files
    ledger.record_discovered_files(delta.discovered_files)

    assert "notes.txt" not in ledger.source_files_read
    assert "notes.txt" not in ledger.mutated_files
    assert "committed_notes.txt" not in ledger.mutated_files
    assert delta.git is not None
    assert "notes.txt" not in delta.git.dirty_files
    assert "committed_notes.txt" not in delta.git.dirty_files
    assert "report.md" in ledger.mutated_files
    manifest = ledger.render_manifest()
    assert "notes.txt" not in manifest
    assert "committed_notes.txt" not in manifest


def test_symlinked_cwd_deduplicates_relative_and_absolute_paths(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_workspace"
    real_dir.mkdir()
    alias_dir = tmp_path / "alias_workspace"
    alias_dir.symlink_to(real_dir)

    ledger = ExecutionArtifactLedger(cwd=alias_dir)
    ledger.record_tool_execution("write", {"path": "out.txt"}, "ok", False)
    ledger.record_tool_execution("write", {"path": str(alias_dir / "out.txt")}, "ok", False)
    ledger.record_tool_execution("write", {"path": str(real_dir / "out.txt")}, "ok", False)

    assert ledger.mutated_files == ("out.txt",)


def test_gui_tool_calls_and_gui_mutation_count_track_desktop_and_browser_activity(
    tmp_path: Path,
) -> None:
    ledger = ExecutionArtifactLedger(cwd=tmp_path)
    # Read-only desktop screenshot & browser snapshot record GUI presence without mutation.
    ledger.record_tool_execution("mcp__desktop_screenshot", {}, "captured", False)
    ledger.record_tool_execution("browser", {"action": "snapshot"}, "dom", False)
    assert ledger.gui_tool_calls == 2
    assert ledger.gui_mutation_count == 0
    assert ledger.mutation_count == 0

    # Mutating browser/desktop actions increment both gui_mutation_count and mutation_count.
    ledger.record_tool_execution("browser", {"action": "click", "ref": "e12"}, "ok", False)
    ledger.record_tool_execution("mcp__desktop_click", {"x": 100, "y": 200}, "ok", False)
    assert ledger.gui_tool_calls == 4
    assert ledger.gui_mutation_count == 2
    assert ledger.mutation_count == 2


def test_gen10_bash_eval_source_reads_out_of_cwd_writes_and_symlink_filtering(
    tmp_path: Path,
) -> None:
    """Gen 10: ``bash`` and ``eval`` extract non-sensitive primary sources and
    out-of-cwd writes, classify via redirects & mtime, enforce the 12-path cap,
    and never leak ``.env`` or symlinks to sensitive targets."""
    # Verify extended source & visual deliverable extensions.
    for ext in (
        ".mlt",
        ".kdenlive",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".pptx",
        ".odt",
        ".ods",
        ".odp",
        ".html",
        ".htm",
        ".srt",
        ".vtt",
    ):
        assert ext in PRIMARY_SOURCE_EXTENSIONS
    for ext in (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"):
        assert ext in VISUAL_DELIVERABLE_EXTENSIONS

    workspace = tmp_path / "work"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    # Pre-existing primary source files & sensitive file + symlink-to-env created before turn start.
    pre_db = workspace / "analytics.sqlite3"
    pre_db.write_bytes(b"sqlite")
    pre_mlt = outside / "timeline.mlt"
    pre_mlt.write_text("<mlt/>", encoding="utf-8")
    pre_csv = outside / "inputs.csv"
    pre_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    secret_env = tmp_path / ".env"
    secret_env.write_text("API_KEY=secret\n", encoding="utf-8")
    symlink_env = workspace / "innocent.csv"
    symlink_env.symlink_to("../.env")

    time.sleep(0.02)
    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    # Files created/modified during turn (including out-of-cwd video deliverable).
    out_video = outside / "final_cut.mp4"
    out_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    out_slides = outside / "deck.pptx"
    out_slides.write_bytes(b"PK\x03\x04")

    ledger = ExecutionArtifactLedger(cwd=workspace, turn_start_ns=turn_start_ns)

    # 1) bash: reads pre-existing sqlite3/mlt, writes redirect + -o + cp dest + video output,
    #    and touches sensitive/symlink/skipped/glob tokens that MUST be filtered out.
    ledger.record_tool_execution(
        "bash",
        {
            "command": (
                f"sqlite3 analytics.sqlite3 'SELECT 1' && "
                f"cat {pre_mlt} innocent.csv .env ~/.ssh/id_rsa node_modules/pkg/a.json '*.csv' && "
                f"echo ok > summary.html && "
                f"ffmpeg -i {pre_mlt} -o {out_video} && "
                f"cp {pre_csv} copied.csv"
            )
        },
        "ok",
        False,
    )

    # 2) eval: reads pre-existing CSV, writes out-of-cwd pptx (mtime >= turn_start_ns),
    #    attempts symlink-to-env and skipped dir (filtered).
    ledger.record_tool_execution(
        "eval",
        {
            "code": (
                f"a = open({str(pre_csv)!r}).read()\n"
                f"b = open({str(out_slides)!r}, 'wb')\n"
                "c = open('innocent.csv').read()\n"
                "d = open('node_modules/pkg/index.html').read()\n"
            )
        },
        "ok",
        False,
    )

    assert "analytics.sqlite3" in ledger.source_files_read
    assert str(pre_mlt.resolve()) in ledger.source_files_read
    assert str(pre_csv.resolve()) in ledger.source_files_read
    assert "summary.html" in ledger.mutated_files
    assert "copied.csv" in ledger.mutated_files
    assert str(out_video.resolve()) in ledger.mutated_files
    assert str(out_video.resolve()) in ledger.visual_deliverables
    assert str(out_slides.resolve()) in ledger.mutated_files
    assert str(out_slides.resolve()) in ledger.visual_deliverables

    # Sensitive files, symlink-to-.env, skipped dirs, and globs NEVER enter ledger.
    all_recorded = set(ledger.source_files_read) | set(ledger.mutated_files)
    for forbidden in ("innocent.csv", ".env", "id_rsa", "node_modules", "*.csv"):
        assert not any(forbidden in item for item in all_recorded), (forbidden, all_recorded)

    # 3) Per-call 12-candidate cap on bash & eval.
    cap_ledger = ExecutionArtifactLedger(cwd=workspace, turn_start_ns=turn_start_ns)
    many_files = " ".join(f"item_{i:02d}.csv" for i in range(20))
    cap_ledger.record_tool_execution("bash", {"command": f"cat {many_files}"}, "ok", False)
    assert len(cap_ledger.source_files_read) == 12


def test_gen10_urls_gui_launch_read_checks_guardrail_blocks_and_manifest_tabs(
    tmp_path: Path,
) -> None:
    """Gen 10: URL scrubbing + localhost flag + 8-URL cap, GUI app launch detection
    (excluding ``--headless``), post-mutation read checks, guardrail block recording,
    and ``render_manifest(open_browser_tabs=...)`` formatting & budget enforcement."""
    secret = "live-api-token-99887766"
    ledger = ExecutionArtifactLedger(cwd=tmp_path)

    # Read before any mutation does NOT increment post_mutation_read_checks.
    ledger.record_tool_execution("read", {"path": "docs/spec.md"}, "spec", False)
    assert ledger.post_mutation_read_checks == 0
    assert ledger.has_gui_app_launch is False
    assert ledger.has_localhost_url is False

    # Headless soffice & blender -b do NOT count as GUI desktop launches.
    ledger.record_tool_execution(
        "bash",
        {"command": "soffice --headless --convert-to pdf report.docx && blender -b scene.blend"},
        "ok",
        False,
    )
    assert ledger.has_gui_app_launch is False

    # Launching an interactive GUI app (bash or start_service) sets has_gui_app_launch.
    ledger.record_tool_execution(
        "start_service",
        {"name": "editor", "cwd": str(tmp_path), "command": "nohup gimp poster.png &"},
        "started",
        False,
    )
    assert ledger.has_gui_app_launch is True

    # Post-mutation read checks increment on successful read/readonly-bash/eval/browser/web_fetch,
    # NOT on failed reads or todo/ask.
    ledger.record_tool_execution("read", {"path": "docs/spec.md"}, "spec", False)
    ledger.record_tool_execution("bash", {"command": "cat docs/spec.md"}, "spec", False)
    ledger.record_tool_execution("eval", {"code": "print(1 + 1)"}, "2", False)
    ledger.record_tool_execution("browser", {"action": "snapshot"}, "dom", False)
    ledger.record_tool_execution("read", {"path": "missing.md"}, "ENOENT", True)
    ledger.record_tool_execution("todo", {"op": "list"}, "ok", False)
    assert ledger.post_mutation_read_checks == 4

    # URL extraction & scrubbing across bash, eval, web_fetch, web_read, browser (capped at 8).
    ledger.record_tool_execution(
        "web_fetch",
        {"url": f"https://u:pw123@api.example.com/v1?token={secret}&page=1"},
        "ok",
        False,
    )
    ledger.record_tool_execution(
        "web_read",
        {"url": "http://localhost:3000/dashboard?api_key=rawkey99&tab=main"},
        "ok",
        False,
    )
    ledger.record_tool_execution(
        "browser",
        {"action": "goto", "url": "http://127.0.0.1:8080/items#access_token=fragtok"},
        "ok",
        False,
    )
    ledger.record_tool_execution(
        "bash",
        {"command": "curl -s https://service.example.org/status?auth=secretauth"},
        "ok",
        False,
    )
    ledger.record_tool_execution(
        "eval",
        {"code": 'u = "https://data.example.net/feed?secret=topsec&fmt=json"'},
        "ok",
        False,
    )
    for idx in range(6):
        ledger.record_tool_execution(
            "web_fetch", {"url": f"https://extra.example.com/p/{idx}"}, "ok", False
        )
    assert ledger.has_localhost_url is True
    assert len(ledger.referenced_urls) == MAX_REFERENCED_URLS
    for url in ledger.referenced_urls:
        assert secret not in url
        assert "pw123" not in url
        assert "rawkey99" not in url
        assert "fragtok" not in url
        assert "secretauth" not in url
        assert "topsec" not in url

    # Guardrail block tracking: capped at 4, deduplicated, secret-scrubbed.
    ledger.record_guardrail_block("pre-push-secret-leak", f"run.py token={secret}")
    ledger.record_guardrail_block("pre-push-secret-leak", f"run.py token={secret}")
    for idx in range(5):
        ledger.record_guardrail_block(f"rule-{idx}", f"target-{idx}")
    assert len(ledger.guardrail_blocks) == MAX_GUARDRAIL_BLOCKS

    # Render manifest with open_browser_tabs (filters blank tabs, scrubs secrets, enforces budget).
    manifest = ledger.render_manifest(
        secrets=(secret,),
        open_browser_tabs=[
            {"index": "0", "title": "Blank", "url": "about:blank"},
            {
                "index": "1",
                "title": f"TeamChat {secret}",
                "url": f"http://localhost:3000/chat?token={secret}&chan=eng",
            },
            {
                "index": "2",
                "title": "W&B Runs",
                "url": "http://127.0.0.1:8080/runs",
            },
        ],
    )
    assert len(manifest) <= DEFAULT_MANIFEST_MAX_CHARS
    assert secret not in manifest
    assert "Referenced URLs:" in manifest
    assert "Open browser tabs (inspect directly via browser_inspect=<idx>):" in manifest
    assert "[1] TeamChat" in manifest
    assert "chan=eng" in manifest
    assert "[2] W&B Runs — http://127.0.0.1:8080/runs" in manifest
    assert "about:blank" not in manifest
    assert "Guardrail blocks encountered (verify clean recovery):" in manifest
    assert "[pre-push-secret-leak]" in manifest


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Headless / batch CLI invocations -> False.
        ("soffice -headless -convert-to pdf report.docx", False),
        ("libreoffice --convert-to pdf report.docx", False),
        ("google-chrome --headless=new --print-to-pdf=out.pdf https://example.com", False),
        ("chromium --print-to-pdf https://example.com", False),
        ("gimp -i -b '(batch-resize \"*.png\")' -b '(gimp-quit 0)'", False),
        ("gimp -idf -b '(gimp-quit 0)'", False),
        ("inkscape --export-type=pdf --export-filename=out.pdf drawing.svg", False),
        ("inkscape --batch-process drawing.svg", False),
        # Wrapped interactive GUI launches -> True.
        ("env -u DISPLAY libreoffice report.docx", True),
        ("nice -n 5 gimp poster.png", True),
        ("timeout -s TERM 10 gimp poster.png", True),
        ('xvfb-run -a -s "-screen 0 1280x720x24" libreoffice doc.odt', True),
        ("nohup setsid env -u FOO nice -n 10 kdenlive project.kdenlive &", True),
    ],
)
def test_wave1_major1_gui_app_launch_headless_and_wrapper_flags(
    command: str, expected: bool
) -> None:
    """PR #5258 MAJOR-1: single-dash/prefix headless flags stay False while
    value-taking wrapper flags (env -u, nice -n, timeout, xvfb-run) peel cleanly."""
    assert _detect_gui_app_launch(command) is expected, command


def test_wave1_major2_readonly_dash_o_never_marks_mutated_file(tmp_path: Path) -> None:
    """PR #5258 MAJOR-2: read-only ``-o`` flags (grep/rg/ps/stat/lsof/mount/findmnt)
    must never classify the matched pattern or token as a mutated file."""
    ledger = ExecutionArtifactLedger(cwd=tmp_path)
    ledger.record_tool_execution(
        "bash", {"command": "grep -o 'sales.csv' notes.txt"}, "sales.csv", False
    )
    ledger.record_tool_execution(
        "bash", {"command": "rg -o 'budget.xlsx' notes.txt"}, "budget.xlsx", False
    )
    ledger.record_tool_execution("bash", {"command": "ps -o cmd"}, "python3", False)
    assert ledger.mutated_files == ()
    assert ledger.mutation_count == 0

    # Even inside a compound mutating command, grep -o stays non-mutating while > writes.
    ledger.record_tool_execution(
        "bash",
        {"command": "grep -o 'sales.csv' notes.txt && echo ok > report.md"},
        "ok",
        False,
    )
    assert "sales.csv" not in ledger.mutated_files
    assert "report.md" in ledger.mutated_files

    # Real output -o on mutating commands (curl -o) still marks the destination mutated.
    ledger.record_tool_execution(
        "bash",
        {"command": "curl -sS -o fetched.json https://example.com/data.json"},
        "ok",
        False,
    )
    assert "fetched.json" in ledger.mutated_files


def test_wave1_major3_manifest_caps_long_urls_and_preserves_sources_and_mutations(
    tmp_path: Path,
) -> None:
    """PR #5258 MAJOR-3 + MINOR-2: long scrubbed URLs/tab entries are capped per
    entry and secondary sections compact BEFORE halving source/mutated file lists;
    guardrail block summaries also scrub embedded URL query secrets."""
    ledger = ExecutionArtifactLedger(cwd=tmp_path)
    for i in range(14):
        ledger.record_tool_execution("read", {"path": f"inputs/source_{i:02d}.csv"}, "ok", False)
    for i in range(12):
        ledger.record_tool_execution(
            "write", {"path": f"outputs/deliverable_{i:02d}.md"}, "ok", False
        )
    # 1,600-char URL plus several extra long URLs.
    huge_url = "https://example.com/search?q=" + ("a" * 1600) + "&token=secret-long-tok"
    ledger.record_tool_execution("web_fetch", {"url": huge_url}, "ok", False)
    for i in range(5):
        ledger.record_tool_execution(
            "web_fetch",
            {"url": f"https://docs.example.org/long/{i}/" + ("x" * 240)},
            "ok",
            False,
        )
    # MINOR-2: embedded short URL query secret inside guardrail block target is redacted.
    ledger.record_guardrail_block(
        "irreversible-verb-mismatch",
        "curl https://api.local/v1?api_key=k99&page=1",
    )
    assert "k99" not in ledger.guardrail_blocks[0]
    assert "page=1" in ledger.guardrail_blocks[0]

    long_tabs = [
        {
            "index": str(i),
            "title": f"Tab {i} " + ("T" * 160),
            "url": f"http://127.0.0.1:3000/view/{i}/" + ("p" * 240) + "?api_key=tabsec99",
        }
        for i in range(8)
    ]
    manifest = ledger.render_manifest(open_browser_tabs=long_tabs)
    assert len(manifest) <= DEFAULT_MANIFEST_MAX_CHARS
    assert "[... truncated]" not in manifest
    assert "secret-long-tok" not in manifest
    assert "tabsec99" not in manifest
    assert "k99" not in manifest
    # Every single one of the 14 sources and 12 mutated files survives intact!
    for i in range(14):
        assert f"inputs/source_{i:02d}.csv" in manifest
    for i in range(12):
        assert f"outputs/deliverable_{i:02d}.md" in manifest
    # Verify per-entry display length bounds on rendered URL & tab lines.
    for line in manifest.splitlines():
        if line.startswith("- https://"):
            assert len(line) <= 2 + MAX_URL_DISPLAY_CHARS
        if line.startswith("- [") and " — " in line:
            prefix_title, rendered_url = line.split(" — ", 1)
            assert len(rendered_url) <= MAX_TAB_URL_DISPLAY_CHARS
            title_only = prefix_title.split("] ", 1)[1]
            assert len(title_only) <= MAX_TAB_TITLE_DISPLAY_CHARS


def test_gen11_skip_dirs_two_tier_bfs_and_manifest_sizes_read_checks_git_diff_stat(
    tmp_path: Path,
) -> None:
    # 1) Expanded SKIP_DIR_NAMES & raised DEFAULT_SCAN_MAX_DENTRIES.
    assert DEFAULT_SCAN_MAX_DENTRIES == 5_000
    expected_skips = {
        ".mozilla",
        ".thunderbird",
        ".npm",
        ".yarn",
        ".pnpm-store",
        ".cargo",
        ".rustup",
        ".conda",
        ".pyenv",
        ".nvm",
        ".gradle",
        ".m2",
        ".docker",
        ".var",
        ".snap",
        ".thumbnails",
        ".nv",
        "venv",
        "site-packages",
        "__MACOSX",
    }
    assert expected_skips <= SKIP_DIR_NAMES

    # 2) Two-tier BFS: drains user dirs (Desktop/Documents) BEFORE dot-dirs (.config/.local)
    #    even when .config holds far more files than max_dentries.
    home = tmp_path / "home_sim"
    home.mkdir()
    time.sleep(0.02)
    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    dot_cfg = home / ".config" / "noisy_app"
    dot_cfg.mkdir(parents=True)
    for i in range(250):
        (dot_cfg / f"state_{i:03d}.dat").write_text("noise", encoding="utf-8")
    # Skipped browser cache must never be scanned or discovered.
    moz = home / ".mozilla" / "firefox"
    moz.mkdir(parents=True)
    (moz / "places.sqlite").write_text("db", encoding="utf-8")

    desktop = home / "Desktop"
    desktop.mkdir()
    (desktop / "report.pdf").write_bytes(b"%PDF-1.4\n12345")
    docs = home / "Documents"
    docs.mkdir()
    (docs / "summary.xlsx").write_bytes(b"PK\x03\x04abcdef")

    bfs_ledger = ExecutionArtifactLedger(cwd=home)
    # Shared BFS helper yields Desktop/Documents ahead of .config dot-dir noise.
    from local_operator.harness.artifact_ledger import (
        _normalize_path_str,
        _walk_workspace_files_bfs,
        _WorkspaceBfsState,
    )

    bfs_state = _WorkspaceBfsState()
    yielded_rel = [
        _normalize_path_str(e.path, home)
        for e in _walk_workspace_files_bfs(
            [home],
            cwd=home,
            deadline=time.monotonic() + 5.0,
            dentry_limit=60,
            state=bfs_state,
        )
    ]
    assert bfs_state.truncated is True
    assert "Desktop/report.pdf" in yielded_rel
    assert "Documents/summary.xlsx" in yielded_rel
    assert not any(".mozilla" in p for p in yielded_rel)
    first_noise_idx = next(i for i, p in enumerate(yielded_rel) if p.startswith(".config/"))
    assert yielded_rel.index("Documents/summary.xlsx") < first_noise_idx

    # A truncated delta walk fails closed: ``discovered_files`` is empty and the
    # snapshot never mutates ``ledger.mutated_files`` as a side effect.
    delta = bfs_ledger.snapshot_workspace_delta(
        home,
        turn_start_ns=turn_start_ns,
        max_dentries=60,
    )
    assert delta.truncated is True
    assert delta.discovered_files == ()
    assert bfs_ledger.mutated_files == ()

    # A complete (non-truncated) walk discovers the real deliverables.
    full_delta = bfs_ledger.snapshot_workspace_delta(
        home,
        turn_start_ns=turn_start_ns,
        max_dentries=5_000,
    )
    assert full_delta.truncated is False
    assert "Desktop/report.pdf" in full_delta.discovered_files
    assert "Documents/summary.xlsx" in full_delta.discovered_files
    assert not any(".mozilla" in p for p in full_delta.discovered_files)

    # 3) render_manifest: appends byte sizes (N B), renders post-mutation read checks,
    #    and includes bounded git diff --stat (<= 400 chars) inside a git repo.
    repo = tmp_path / "repo_stat"
    repo.mkdir()
    src_file = repo / "input.csv"
    src_file.write_text("a,b\n1,2\n", encoding="utf-8")
    tracked = repo / "app.py"
    tracked.write_text("x = 1\n", encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "add", "input.csv", "app.py")
    _git(repo, "commit", "-m", "init")
    start_head = _git(repo, "rev-parse", "HEAD")

    time.sleep(0.02)
    repo_start_ns = time.time_ns()
    time.sleep(0.02)

    tracked.write_text("x = 1\ny = 2\nz = 3\n", encoding="utf-8")
    out_file = repo / "result.txt"
    out_file.write_text("total=42\n", encoding="utf-8")

    ledger = ExecutionArtifactLedger(cwd=repo)
    ledger.record_tool_execution("read", {"path": "input.csv"}, "a,b\n1,2\n", False)
    ledger.record_tool_execution("write", {"path": "result.txt"}, "ok", False)
    ledger.record_tool_execution("read", {"path": "result.txt"}, "total=42\n", False)
    ledger.record_tool_execution("bash", {"command": "cat result.txt"}, "total=42\n", False)
    ledger.snapshot_workspace_delta(
        repo,
        turn_start_ns=repo_start_ns,
        git_start_head=start_head,
    )
    manifest = ledger.render_manifest()
    assert f"- input.csv ({src_file.stat().st_size} B)" in manifest
    assert f"- result.txt ({out_file.stat().st_size} B)" in manifest
    assert "Worker post-mutation read checks: 2" in manifest
    assert "- diff stat:" in manifest
    assert "app.py" in manifest
    assert ledger.git_activity is not None
    assert ledger.git_activity.diff_stat is not None
    assert len(ledger.git_activity.diff_stat) <= MAX_GIT_DIFF_STAT_CHARS

    # Outside a git repo, render_manifest includes sizes & read checks but NO Git activity.
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    plain_f = non_git / "out.txt"
    plain_f.write_text("hello", encoding="utf-8")
    plain_ledger = ExecutionArtifactLedger(cwd=non_git)
    plain_ledger.record_tool_execution("write", {"path": "out.txt"}, "ok", False)
    plain_manifest = plain_ledger.render_manifest()
    assert "- out.txt (5 B)" in plain_manifest
    assert "Worker post-mutation read checks: 0" in plain_manifest
    assert "Git activity:" not in plain_manifest


def test_git_diff_stat_filters_sensitive_paths_across_git_renames(tmp_path: Path) -> None:
    """Round-1 MINOR-1 regression: ``git mv .env safe.txt`` and braced renames
    ``config/{.env => safe.txt}`` must never leak sensitive source paths into
    ``diff_stat`` or ``render_manifest()``, while safe renames remain visible."""
    repo = tmp_path / "repo_rename"
    repo.mkdir()
    (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (repo / "config").mkdir()
    (repo / "config" / ".env").write_text("SECRET2=456\n", encoding="utf-8")
    (repo / "old_mod.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "add", ".env", "config/.env", "old_mod.py")
    _git(repo, "commit", "-m", "init")
    start_head = _git(repo, "rev-parse", "HEAD")

    time.sleep(0.02)
    start_ns = time.time_ns()
    time.sleep(0.02)

    _git(repo, "mv", ".env", "safe.txt")
    _git(repo, "mv", "config/.env", "config/safe.txt")
    _git(repo, "mv", "old_mod.py", "new_mod.py")

    ledger = ExecutionArtifactLedger(cwd=repo)
    ledger.snapshot_workspace_delta(
        repo,
        turn_start_ns=start_ns,
        git_start_head=start_head,
    )
    assert ledger.git_activity is not None
    diff_stat = ledger.git_activity.diff_stat or ""
    assert ".env" not in diff_stat
    assert "safe.txt" not in diff_stat
    assert "old_mod.py => new_mod.py" in diff_stat
    manifest = ledger.render_manifest()
    assert ".env" not in manifest
    assert "old_mod.py => new_mod.py" in manifest


@pytest.mark.parametrize(
    "code",
    [
        # Bare str.replace / non-Path replace calls must NOT flag as mutations.
        's = "hello world".replace("world", "python")',
        'cleaned = text.replace("\\r\\n", "\\n")',
        'short = text.replace("a", "b", 1)',
        'out = Path("notes.txt").read_text().replace("old", "new")',
        'df2 = df.replace({"a": "b"})',
        "dt2 = dt.replace(year=2026, month=1)",
        # Read-only SQLite / DB queries (including comments, CRLF, CTEs, EXPLAIN, query PRAGMA).
        'conn.execute("SELECT * FROM bookmarks WHERE id = ?", (1,))',
        'conn.execute("SELECT\\r\\n* FROM items")',
        'conn.execute("WITH\\r\\ncte AS (SELECT 1) SELECT * FROM cte")',
        'conn.execute("EXPLAIN\\r\\nQUERY PLAN SELECT * FROM items")',
        "conn.execute(\"PRAGMA\\r\\ntable_info('bookmarks')\")",
        'conn.execute("PRAGMA integrity_check(10)")',
        'cur.execute("  -- check count\\n/* block */\\nselect count(*) from items;")',
        "cur.execute(\"SELECT ';' FROM items\")",
        "cur.execute(\"SELECT 'into' FROM items\")",
        'cur.execute("EXPLAIN QUERY PLAN SELECT * FROM items")',
        "cur.execute(\"PRAGMA table_info('bookmarks')\")",
        'cur.execute("PRAGMA database_list")',
        (
            "cur.execute(\"WITH cte AS (SELECT id, replace(url, 'http://', 'https://') "
            'FROM urls) SELECT * FROM cte")'
        ),
        # Mutating tokens inside comments or string literals must NOT match.
        (
            '# os.remove("a.txt"); Path("b.txt").write_text("x")\n'
            "msg = \"shutil.rmtree('tmp') open('a', 'w')\"\n"
            "print(msg)"
        ),
        # Read-only file opens, image/tarfile/shelve/dbm opens, read-only subprocess,
        # GET HTTP clients, ast.literal_eval, non-HTTP queue.put, stdout.
        'with open("data.csv", "r") as f:\n    rows = f.read()',
        'data = open("data.csv").read()',
        'raw = Path("data.csv").open("rb").read()',
        'raw = Path("data.csv").open("r", -1).read()',
        'raw = Path("data.csv").open().read()',
        'img = Image.open("raw_chart.png")',
        'tar = tarfile.open("a.tar.gz", "r|gz")',
        'db = shelve.open("store", "r")',
        'db = shelve.open("store", flag="r")',
        'db = dbm.open("store", "r")',
        'subprocess.run(["ls", "-la"], capture_output=True)',
        'subprocess.run(["ls"], stdout=-1)',
        'subprocess.Popen(["ls"], -1, None, None, subprocess.PIPE, subprocess.DEVNULL)',
        'subprocess.check_output(["git", "status"])',
        'subprocess.run(["curl", "-sS", "http://127.0.0.1:8080/health"])',
        'urllib.request.urlopen("http://127.0.0.1:8080/api")',
        'requests.get("https://example.com/data.json")',
        "import requests\ns = requests.Session()\ns.get(url)",
        'import requests\ns = requests.Session()\ns.request("GET", url)',
        (
            "import http.client\n"
            'conn = http.client.HTTPConnection("localhost", 8080)\n'
            'conn.request("GET", "/items")'
        ),
        "queue.put(item)",
        'parsed = ast.literal_eval("{\\"a\\": 1}")',
        'sys.stdout.write("hello\\n")',
        'payload = json.dumps({"ok": True})',
        # SyntaxError fallback must also avoid false positives on bare str.replace.
        'def broken(\ns.replace("a", "b")',
    ],
)
def test_gen13_eval_ast_classifier_readonly_cases(code: str) -> None:
    assert _is_mutating_eval_code(code) is False, code


@pytest.mark.parametrize(
    "code",
    [
        # File/Path replace and OS mutations.
        'os.replace("a.txt", "b.txt")',
        'from os import replace\nreplace("a.txt", "b.txt")',
        'import os as _os\n_os.replace("a.txt", "b.txt")',
        'Path("a.txt").replace("b.txt")',
        "p.replace(dst)",
        "p.replace(target=dst)",
        # SQL DML / DDL / mutating PRAGMA / multi-statement / dynamic SQL.
        'conn.execute("INSERT INTO items VALUES (1)")',
        "conn.execute(\"UPDATE items SET name = 'x'\")",
        'conn.execute("DELETE FROM items WHERE id = 1")',
        'conn.execute("CREATE TABLE t (id INT)")',
        'conn.execute("DROP TABLE items")',
        'conn.execute("ALTER TABLE items ADD COLUMN x INT")',
        'conn.execute("REPLACE INTO items VALUES (1)")',
        'conn.execute("VACUUM")',
        "conn.execute(\"ATTACH DATABASE 'other.db' AS o\")",
        'conn.execute("PRAGMA foreign_keys = ON")',
        'conn.execute("PRAGMA journal_mode(WAL)")',
        'conn.execute("PRAGMA user_version(42)")',
        'conn.execute("PRAGMA foreign_keys(1)")',
        'conn.execute("PRAGMA main.user_version(42)")',
        'conn.execute("SELECT * INTO new_table FROM old_table")',
        "conn.execute(\"SELECT * INTO OUTFILE '/tmp/x.csv' FROM t\")",
        "conn.execute(\"SELECT * INTO DUMPFILE '/tmp/x.bin' FROM t\")",
        'conn.execute("WITH cte AS (SELECT 1) SELECT * INTO new_t FROM cte")',
        'conn.execute("SELECT 1; DROP TABLE items")',
        (
            'conn.execute("WITH cte AS (SELECT id FROM items) '
            'DELETE FROM items WHERE id IN (SELECT id FROM cte)")'
        ),
        'conn.execute("EXPLAIN ANALYZE DELETE FROM items")',
        "conn.execute(dynamic_sql)",
        'conn.execute(f"SELECT * FROM {table_name}")',
        'conn.executemany("INSERT INTO t VALUES (?)", [(1,)])',
        'conn.executescript("SELECT 1")',
        "conn.commit()",
        # File opens & writes, shelve/dbm, tarfile streaming, OS/subprocess/eval/HTTP mutations.
        'open("out.txt", "w").write("hi")',
        'open("out.txt", mode="a")',
        'open("out.txt", "r+")',
        'open("out.txt", **opts)',
        'tarfile.open("a.tar.gz", "w|gz")',
        'shelve.open("store")',
        'shelve.open("store", "c")',
        'shelve.open("store", flag="w")',
        'dbm.open("store", "n")',
        'dbm.open("store")',
        'shelve.open("store", mode_var)',
        'shelve.open("store", **opts)',
        'Path("out.txt").open("wb")',
        'Path("out.txt").open(mode_var)',
        'Path("out.txt").open(**opts)',
        'Path("out.txt").write_text("hi")',
        'Path("out.txt").write_bytes(b"hi")',
        'Path("out.txt").unlink()',
        'Path("out_dir").mkdir()',
        'Path("a.txt").rename("b.txt")',
        'Path("a.txt").touch()',
        'Path("a.txt").chmod(0o644)',
        'shutil.copy("a.txt", "b.txt")',
        'shutil.move("a.txt", "b.txt")',
        'shutil.rmtree("build")',
        'os.remove("a.txt")',
        'os.makedirs("a/b", exist_ok=True)',
        'os.symlink("a.txt", "b.txt")',
        'os.system("touch x")',
        "eval(\"open('x', 'w').write('hi')\")",
        "builtins.eval(expr)",
        'subprocess.run(["rm", "-f", "a.txt"])',
        "subprocess.run(dynamic_cmd)",
        'subprocess.run(["ls"], stdout=out_fp)',
        'subprocess.run(["ls", "foo"], executable="/bin/rm")',
        'subprocess.run(["ls"], **kw)',
        'subprocess.Popen(["ls"], -1, "/bin/rm")',
        'subprocess.Popen(["ls"], -1, None, None, out_fp)',
        'subprocess.Popen(["ls"], -1, None, None, None, err_fp)',
        'subprocess.run(["ls"], stdout=-0)',
        'subprocess.run(["ls"], stdout=-False)',
        'subprocess.run(["ls"], stderr=-True)',
        'requests.post("http://127.0.0.1:8080/items", json={"a": 1})',
        'httpx.delete("http://127.0.0.1:8080/items/1")',
        'import requests\ns = requests.Session()\ns.post(url, json={"a": 1})',
        "import requests\ns = requests.Session()\ns.post(url)",
        'import requests\ns = requests.Session()\ns.post(f"{base}/items", json={"a": 1})',
        's.post(url="http://localhost:8080/items", json={"a": 1})',
        "s.post(url=endpoint)",
        's.post(f"http://localhost:8080/{item}")',
        's.patch(url, headers={"Authorization": "Bearer tok"})',
        's.put(url, files={"file": fh})',
        's.delete(url, cookies={"sid": "1"})',
        's.post(url, auth=("u", "p"))',
        "s.post(url, timeout=5)",
        "import httpx\nwith httpx.Client() as c:\n    c.post(url, json=data)",
        "import httpx\nwith httpx.Client() as c:\n    c.post(url)",
        (
            "import httpx\nasync def f():\n"
            "    async with httpx.AsyncClient() as c:\n"
            "        await c.delete(url)"
        ),
        (
            "import aiohttp\nasync def f():\n"
            "    async with aiohttp.ClientSession() as s:\n"
            "        await s.put(url)"
        ),
        'import urllib3\npm = urllib3.PoolManager()\npm.request("POST", url)',
        (
            "import urllib3\n"
            'pool = urllib3.HTTPConnectionPool("localhost", 8080)\n'
            'pool.request("DELETE", "/items/1")'
        ),
        (
            "import urllib3\n"
            'pool = urllib3.HTTPSConnectionPool("example.com")\n'
            'pool.request("POST", "/items")'
        ),
        'import requests\ns = requests.Session()\ns.request("POST", url)',
        "import requests\ns = requests.Session()\ns.request(verb, url)",
        's.request("POST", url, headers={"X-Test": "1"})',
        "s.request(verb, url, timeout=5)",
        (
            "import http.client\n"
            'conn = http.client.HTTPConnection("localhost", 8080)\n'
            'conn.request("POST", "/items", b"x=1")'
        ),
        (
            "import http.client\n"
            'conn = http.client.HTTPSConnection("example.com")\n'
            'conn.request("PUT", "/items/1", b"x=1")'
        ),
        "requests.Session().post(url)",
        'urllib.request.urlopen("http://127.0.0.1:8080/items", data=b"x=1")',
        'urllib.request.urlretrieve("http://127.0.0.1:8080/a.png", "a.png")',
        'img.save("out.png")',
        'cv2.imwrite("out.png", img)',
        'from cv2 import imwrite\nimwrite("out.png", img)',
        'plt.imsave("out.png", arr)',
        'imageio.imwrite("out.png", arr)',
        'np.savetxt("out.csv", arr)',
        'np.savez("out.npz", a=arr)',
        'np.savez_compressed("out.npz", a=arr)',
        'doc.ez_save("out.pdf")',
        'df.to_csv("out.csv")',
        'df.to_excel("out.xlsx")',
        "json.dump(obj, fh)",
        "yaml.safe_dump(obj, fp)",
        "yaml.dump_all(docs, fp)",
        "yaml.safe_dump_all(docs, fp)",
        # SyntaxError fallback still catches real file writes.
        'def broken(\nPath("out.txt").write_text("x")',
    ],
)
def test_gen13_eval_ast_classifier_mutating_cases(code: str) -> None:
    assert _is_mutating_eval_code(code) is True, code


def test_gen13_desktop_actions_readonly_vs_mutating_and_file_mutation_count(
    tmp_path: Path,
) -> None:
    ledger = ExecutionArtifactLedger(cwd=tmp_path)

    # Pure read-only desktop_actions batches must NOT increment mutation counts.
    ledger.record_tool_execution(
        "mcp__desktop_actions",
        {"actions": [{"type": "screenshot"}]},
        "ok",
        False,
    )
    ledger.record_tool_execution(
        "desktop_actions",
        {
            "actions": [
                {"type": "move", "x": 100, "y": 200},
                {"type": "scroll", "dy": -3},
                {"type": "wait", "seconds": 0.5},
                {"type": "SCREENSHOT"},
            ]
        },
        "ok",
        False,
    )
    assert ledger.gui_tool_calls == 2
    assert ledger.gui_mutation_count == 0
    assert ledger.file_mutation_count == 0
    assert ledger.mutation_count == 0
    assert ledger.post_mutation_read_checks == 0

    # Real file mutation increments file_mutation_count and mutation_count (not gui_mutation_count).
    ledger.record_tool_execution("write", {"path": "out/report.md"}, "ok", False)
    assert ledger.file_mutation_count == 1
    assert ledger.gui_mutation_count == 0
    assert ledger.mutation_count == 1

    # Read-only desktop_actions after a mutation counts as a post-mutation read check.
    ledger.record_tool_execution(
        "mcp__desktop_actions",
        {"actions": [{"type": "screenshot"}]},
        "ok",
        False,
    )
    assert ledger.gui_tool_calls == 3
    assert ledger.gui_mutation_count == 0
    assert ledger.file_mutation_count == 1
    assert ledger.mutation_count == 1
    assert ledger.post_mutation_read_checks == 1

    # Errored read-only batch does NOT count as a post-mutation read check or mutation.
    ledger.record_tool_execution(
        "mcp__desktop_actions",
        {"actions": [{"type": "wait", "seconds": 1}]},
        "timeout",
        True,
    )
    assert ledger.gui_mutation_count == 0
    assert ledger.post_mutation_read_checks == 1

    # Mutating, mixed, empty, missing, or malformed actions increment gui_mutation_count only.
    for args in (
        {"actions": [{"type": "click", "x": 50, "y": 60}]},
        {"actions": [{"type": "move", "x": 10, "y": 10}, {"type": "type", "text": "hi"}]},
        {"actions": []},
        {},
        {"actions": ["screenshot"]},
        {"actions": [{"kind": "click"}]},
    ):
        ledger.record_tool_execution("mcp__desktop_actions", args, "ok", False)

    assert ledger.gui_mutation_count == 6
    assert ledger.file_mutation_count == 1
    assert ledger.mutation_count == ledger.file_mutation_count + ledger.gui_mutation_count == 7

    # Wave 1 MINOR-3: _is_readonly_desktop_actions must ONLY exempt desktop_actions
    # tools with no explicit mutating ``action`` — never browser/computer/other tools.
    ledger.record_tool_execution(
        "browser",
        {"action": "click", "actions": [{"type": "screenshot"}]},
        "ok",
        False,
    )
    ledger.record_tool_execution(
        "computer",
        {"actions": [{"type": "screenshot"}]},
        "ok",
        False,
    )
    ledger.record_tool_execution(
        "mcp__desktop_click",
        {"actions": [{"type": "screenshot"}]},
        "ok",
        False,
    )
    assert ledger.gui_mutation_count == 9
    assert ledger.file_mutation_count == 1
    assert ledger.mutation_count == 10


@pytest.mark.parametrize(
    "command",
    [
        "curl https://example.com/data.json",
        "curl -sS -L http://127.0.0.1:8080/api/status",
        'curl -sS -H "Accept: application/json" -X GET http://localhost:3000/items | jq "."',
        "curl -I https://example.com",
        "curl --request HEAD https://example.com",
        "curl --request=GET https://example.com",
        "curl -sSXGET http://localhost:8000/health",
        'curl --expand-header "Authorization: Bearer {{TOK}}" https://example.com/data.json',
    ],
)
def test_gen13_curl_get_is_readonly_shell_command(command: str) -> None:
    assert _is_mutating_shell_command(command) is False, command


@pytest.mark.parametrize(
    "command",
    [
        "curl -X POST http://localhost:8000/items",
        "curl -XPOST http://localhost:8000/items",
        "curl --request DELETE http://localhost:8000/items/1",
        "curl --request=PUT http://localhost:8000/items/1",
        "curl -d '{\"a\": 1}' http://localhost:8000/items",
        'curl --data-raw "x=1" http://localhost:8000/items',
        "curl --json '{\"a\": 1}' http://localhost:8000/items",
        "curl -F file=@chart.png http://localhost:8000/upload",
        "curl --form name=demo http://localhost:8000/upload",
        "curl -T report.pdf http://localhost:8000/upload",
        "curl --upload-file report.pdf http://localhost:8000/upload",
        "curl -o out.json https://example.com/data.json",
        "curl -sSo out.json https://example.com/data.json",
        "curl --output out.json https://example.com/data.json",
        "curl -O https://example.com/data.json",
        "curl --remote-name https://example.com/data.json",
        "curl https://example.com/data.json > out.json",
        "curl https://example.com/data.json | tee out.json",
        # Wave 1 MINOR-2: file-writing, SMTP, and curl 8.3+ --expand-* mutating flags.
        "curl --stderr err.log https://example.com/data.json",
        "curl --etag-save etag.txt https://example.com/data.json",
        "curl --hsts hsts.txt https://example.com/data.json",
        "curl --alt-svc altsvc.txt https://example.com/data.json",
        "curl --mail-from a@example.com smtp://mail.example.com",
        "curl --mail-rcpt b@example.com smtp://mail.example.com",
        'curl --expand-data "x={{y}}" http://localhost:8000/items',
        'curl --expand-data-raw "x={{y}}" http://localhost:8000/items',
        'curl --expand-form "file=@{{path}}" http://localhost:8000/upload',
        'curl --expand-json \'{"a":"{{b}}"}\' http://localhost:8000/items',
        'curl --expand-output "{{out}}" https://example.com/data.json',
        'curl --expand-request "{{METHOD}}" https://example.com/data.json',
    ],
)
def test_gen13_curl_mutating_flags_and_redirects_stay_mutating(command: str) -> None:
    assert _is_mutating_shell_command(command) is True, command


def test_gen13_skip_runtime_subpaths_in_workspace_delta_preserves_explicit_edits(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    time.sleep(0.02)
    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    # Ambient desktop/browser runtime writes across every _SKIP_RUNTIME_SUBPATHS entry.
    for subpath in _SKIP_RUNTIME_SUBPATHS:
        target = home / subpath / "ambient_preview.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\x89PNG\r\n\x1a\n")

    # Genuine deliverables and non-skipped config files must still be discovered.
    real_doc = home / "Desktop" / "quarterly.pdf"
    real_doc.parent.mkdir(parents=True, exist_ok=True)
    real_doc.write_bytes(b"%PDF-1.4\n")
    custom_cfg = home / ".config" / "custom_app" / "settings.ini"
    custom_cfg.parent.mkdir(parents=True, exist_ok=True)
    custom_cfg.write_text("[ui]\ntheme=dark\n", encoding="utf-8")

    # Explicit worker edits to real config files (even under .config/Code) remain tracked!
    vscode_settings = home / ".config" / "Code" / "User" / "settings.json"
    vscode_settings.parent.mkdir(parents=True, exist_ok=True)
    vscode_settings.write_text('{"editor.tabSize": 2}\n', encoding="utf-8")

    ledger = ExecutionArtifactLedger(cwd=home, turn_start_ns=turn_start_ns)
    ledger.record_tool_execution(
        "edit",
        {"path": ".config/Code/User/settings.json"},
        "edited",
        False,
    )
    delta = ledger.snapshot_workspace_delta(home, turn_start_ns=turn_start_ns)
    assert ledger.mutated_files == (".config/Code/User/settings.json",)
    ledger.record_discovered_files(delta.discovered_files)

    assert "Desktop/quarterly.pdf" in ledger.mutated_files
    assert ".config/custom_app/settings.ini" in ledger.mutated_files
    # Explicit edit survives tool tracking while ambient runtime files are excluded.
    assert ".config/Code/User/settings.json" in ledger.mutated_files
    assert not any(p.endswith("ambient_preview.png") for p in delta.discovered_files)
    assert not any(p.endswith("ambient_preview.png") for p in ledger.mutated_files)


def test_gen13_1_snap_skipped_and_explicit_vs_passive_mutated_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 13.1 Fix #6 + Wave 1 MAJOR-1: ``$HOME/snap`` (and ONLY ``$HOME/snap``)
    is skipped in passive delta scans, legitimate project/test ``snap/``
    directories are always discovered, and ``explicit_mutated_files``
    distinguishes direct worker tool writes from passive mtime-discovered files."""
    assert "snap" not in _SKIP_RUNTIME_SUBPATHS
    assert "snap" in _SKIP_HOME_RUNTIME_DIRS
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    time.sleep(0.02)
    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    # Ambient $HOME/snap browser file + passive screenshot + genuine GUI export + explicit file.
    snap_shot = home / "snap" / "firefox" / "common" / "preview.png"
    snap_shot.parent.mkdir(parents=True)
    snap_shot.write_bytes(b"\x89PNG\r\n\x1a\n")

    # Legitimate project and test directories named "snap" must NEVER be skipped!
    # Gen 27 bounds passive home-CWD discovery to HOME_PASSIVE_DISCOVERY_DIRS
    # (Desktop/Documents/Pictures/Videos/Downloads), so place home-CWD deliverables
    # under Desktop/ while also verifying home/projects/myapp directly below.
    project_snap = home / "projects" / "myapp" / "snap" / "diagram.png"
    project_snap.parent.mkdir(parents=True)
    project_snap.write_bytes(b"\x89PNG\r\n\x1a\n")

    desktop_project_snap = home / "Desktop" / "projects" / "myapp" / "snap" / "diagram.png"
    desktop_project_snap.parent.mkdir(parents=True)
    desktop_project_snap.write_bytes(b"\x89PNG\r\n\x1a\n")

    tests_snap = home / "Desktop" / "tests" / "snap" / "snapshot_out.txt"
    tests_snap.parent.mkdir(parents=True)
    tests_snap.write_text("expected snapshot\n", encoding="utf-8")

    ambient_shot = home / "Desktop" / "screenshot.png"
    ambient_shot.write_bytes(b"\x89PNG\r\n\x1a\n")

    gui_export = home / "Desktop" / "group_photo_2022_modified.jpg"
    gui_export.write_bytes(b"\xff\xd8\xff\xe0")

    explicit_file = home / "chart.png"
    explicit_file.write_bytes(b"\x89PNG\r\n\x1a\n")

    assert _is_skipped_runtime_dir(home / "snap") is True
    assert _is_skipped_runtime_dir(home / "snap" / "firefox") is True
    assert _is_skipped_runtime_dir(project_snap.parent) is False
    assert _is_skipped_runtime_dir(desktop_project_snap.parent) is False
    assert _is_skipped_runtime_dir(tests_snap.parent) is False

    ledger = ExecutionArtifactLedger(cwd=home, turn_start_ns=turn_start_ns)
    ledger.record_tool_execution("write", {"path": "chart.png"}, "wrote", False)
    delta_home = ledger.snapshot_workspace_delta(home, turn_start_ns=turn_start_ns)
    assert ledger.mutated_files == ("chart.png",)
    ledger.record_discovered_files(delta_home.discovered_files)

    assert "snap/firefox/common/preview.png" not in ledger.mutated_files
    assert "Desktop/projects/myapp/snap/diagram.png" in ledger.mutated_files
    assert "Desktop/tests/snap/snapshot_out.txt" in ledger.mutated_files
    assert "Desktop/screenshot.png" in ledger.mutated_files
    assert "Desktop/group_photo_2022_modified.jpg" in ledger.mutated_files
    assert "chart.png" in ledger.mutated_files

    # Scanning directly inside a project workspace also discovers snap/ deliverables.
    proj_root = home / "projects" / "myapp"
    proj_tests_snap = proj_root / "tests" / "snap" / "snapshot_out.txt"
    proj_tests_snap.parent.mkdir(parents=True)
    proj_tests_snap.write_text("unit snapshot\n", encoding="utf-8")
    proj_ledger = ExecutionArtifactLedger(cwd=proj_root, turn_start_ns=turn_start_ns)
    proj_delta = proj_ledger.snapshot_workspace_delta(proj_root, turn_start_ns=turn_start_ns)
    assert proj_ledger.mutated_files == ()
    proj_ledger.record_discovered_files(proj_delta.discovered_files)
    assert "snap/diagram.png" in proj_delta.discovered_files
    assert "tests/snap/snapshot_out.txt" in proj_delta.discovered_files
    assert "snap/diagram.png" in proj_ledger.mutated_files
    assert "tests/snap/snapshot_out.txt" in proj_ledger.mutated_files

    # Only direct tool writes belong in explicit_mutated_files (and survive passive rescan).
    assert ledger.explicit_mutated_files == ("chart.png",)
    assert "Desktop/screenshot.png" not in ledger.explicit_mutated_files
    assert "Desktop/group_photo_2022_modified.jpg" not in ledger.explicit_mutated_files


def test_gen15_ephemeral_lock_and_xdg_template_filters() -> None:
    """Lockfiles, dot-filenames, temp/swap files, and XDG ``Templates/`` are excluded."""
    for lock_name in (
        ".~q1_board_deck.pptx",
        ".~FY26_GTM_Planning_Model_Broken.xlsx",
        ".~lock.report.docx#",
        "~$budget.xlsx",
        ".#notes.tex",
        ".DS_Store",
        "draft.tmp",
        "download.part",
        "video.crdownload",
        "notes.swp",
        "notes.swo",
        "report.bak",
        "file~",
        "#autosave#",
        "service.lock",
    ):
        assert _is_ephemeral_or_lock_filename(lock_name) is True, lock_name
        assert is_ephemeral_or_lock_filename(lock_name) is True
        assert ExecutionArtifactLedger.is_ephemeral_or_lock_filename(lock_name) is True

    for normal_name in ("q1_board_deck.pptx", "budget.xlsx", "report.docx", "paper.tex", "app.py"):
        assert _is_ephemeral_or_lock_filename(normal_name) is False, normal_name

    for xdg_path in (
        "Templates",
        "Templates/PPTX Presentation.pptx",
        "/Templates/Spreadsheet.xlsx",
        "./Templates/Document.docx",
    ):
        assert _is_xdg_template_path(xdg_path) is True, xdg_path
        assert is_xdg_template_path(xdg_path) is True
        assert ExecutionArtifactLedger.is_xdg_template_path(xdg_path) is True

    # Ordinary lowercase project `templates/` directories MUST NOT be excluded!
    for normal_path in ("templates/index.html", "src/Templates/card.html", "Desktop/report.pptx"):
        assert _is_xdg_template_path(normal_path) is False, normal_path


def test_gen15_workspace_baseline_clock_skew_locks_templates_and_uid_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4-layer zero-FP delta scan: immune to VM clock skew, unchanged baseline files,
    Office/WPS lockfiles, XDG ``Templates/``, and foreign-UID OS image files while
    catching genuine newly written deliverables."""
    home = tmp_path / "home"
    home.mkdir()
    desktop = home / "Desktop"
    desktop.mkdir()
    xdg_templates = home / "Templates"
    xdg_templates.mkdir()
    # Use a nested project `templates/` directory so the test runs identically on
    # both case-sensitive (Linux ext4) and case-insensitive (macOS APFS) filesystems.
    web_templates = home / "webapp" / "templates"
    web_templates.mkdir(parents=True)

    # Pre-existing files before turn start.
    untouched = desktop / "existing_notes.txt"
    untouched.write_text("unchanged\n", encoding="utf-8")
    tex_template = desktop / "report.tex"
    tex_template.write_text(
        r"\begin{itemize}\item A\end{itemize}"
        r"\begin{tabular}{cc} X & --- \\ Y & TBD \\ \end{tabular}",
        encoding="utf-8",
    )
    os_template = xdg_templates / "PPTX Presentation.pptx"
    os_template.write_bytes(b"PK\x03\x04stub")

    # Capture turn-start baseline (includes tex_template fingerprint, skips Templates/).
    baseline_stats, initial_fps = capture_workspace_baseline(home)
    assert "Desktop/existing_notes.txt" in baseline_stats
    assert "Desktop/report.tex" in baseline_stats
    assert "Templates/PPTX Presentation.pptx" not in baseline_stats
    assert "Desktop/report.tex" in initial_fps
    assert initial_fps["Desktop/report.tex"].kind == "tex"
    assert initial_fps["Desktop/report.tex"].placeholder_count == 2

    # Simulate VM clock skew: turn_start_ns backdated to 2025-08-01, while a prebuilt
    # image file carries a future mtime (now + 30 days).
    turn_start_2025_ns = 1_754_006_400 * 1_000_000_000  # 2025-08-01T00:00:00Z
    future_mtime_s = time.time() + 30 * 86400
    future_image_file = desktop / "future_os_fixture.pptx"
    future_image_file.write_bytes(b"PK\x03\x04future")
    os.utime(future_image_file, (future_mtime_s, future_mtime_s))

    # Create ephemeral/lock files during the turn (must all be skipped!).
    (desktop / ".~q1_board_deck.pptx").write_bytes(b"corrupt lock")
    (desktop / "~$report.docx").write_bytes(b"owner lock")
    (desktop / ".DS_Store").write_bytes(b"finder")
    (desktop / "scratch.tmp").write_text("temp\n", encoding="utf-8")

    # Create genuine deliverables during the turn (must be discovered!).
    new_deck = desktop / "q1_board_deck.pptx"
    new_deck.write_bytes(b"PK\x03\x04real")
    new_html = web_templates / "index.html"
    new_html.write_text("<h1>OK</h1>\n", encoding="utf-8")

    # Also test unchanged baseline file explicitly (its mtime is >= 2025 turn_start_ns!).
    ledger = ExecutionArtifactLedger(
        cwd=home,
        turn_start_ns=turn_start_2025_ns,
        baseline_stats=baseline_stats,
        initial_fingerprints=initial_fps,
    )
    delta = ledger.snapshot_workspace_delta(home, turn_start_ns=turn_start_2025_ns)

    assert "Desktop/q1_board_deck.pptx" in delta.discovered_files
    assert "webapp/templates/index.html" in delta.discovered_files
    # All 4 false-positive classes excluded!
    assert "Desktop/existing_notes.txt" not in delta.discovered_files
    assert "Desktop/report.tex" not in delta.discovered_files
    assert "Desktop/future_os_fixture.pptx" not in delta.discovered_files
    assert "Templates/PPTX Presentation.pptx" not in delta.discovered_files
    assert "Desktop/.~q1_board_deck.pptx" not in delta.discovered_files
    assert "Desktop/~$report.docx" not in delta.discovered_files
    assert "Desktop/.DS_Store" not in delta.discovered_files
    assert "Desktop/scratch.tmp" not in delta.discovered_files

    # POSIX UID guard: when current euid != 0 and file st_uid != euid, skip passively!
    if hasattr(os, "geteuid"):
        fake_euid = os.geteuid() + 12345
        monkeypatch.setattr(os, "geteuid", lambda: fake_euid)
        uid_ledger = ExecutionArtifactLedger(cwd=home, turn_start_ns=turn_start_2025_ns)
        uid_delta = uid_ledger.snapshot_workspace_delta(home, turn_start_ns=turn_start_2025_ns)
        assert uid_delta.discovered_files == ()


def test_gen15_lazy_pre_mutation_fingerprints_and_git_write_activity(tmp_path: Path) -> None:
    """Ledger lazily fingerprints structured files on FIRST read (never clobbered by
    later mutations) and tracks git write activity (add/commit/push) separately from
    read-only git status/diff."""
    tex = tmp_path / "draft.tex"
    tex.write_text(
        r"\begin{itemize}\item One\end{itemize}"
        r"\begin{tabular}{cc} A & --- \\ B & TBD \\ \end{tabular}",
        encoding="utf-8",
    )

    ledger = ExecutionArtifactLedger(cwd=tmp_path, git_start_head="abc1234")
    assert ledger.git_start_head == "abc1234"
    assert ledger.has_git_write_activity is False
    assert ledger.pre_mutation_fingerprints == {}

    # 1. Read captures lazy pre-mutation fingerprint.
    ledger.record_tool_execution("read", {"path": "draft.tex"}, "content", False)
    assert "draft.tex" in ledger.pre_mutation_fingerprints
    assert ledger.pre_mutation_fingerprints["draft.tex"].placeholder_count == 2
    assert dict(ledger.pre_mutation_fingerprints["draft.tex"].env_counts)["itemize"] == 1

    # 2. Mutating and re-reading MUST NOT overwrite the pre-mutation fingerprint!
    tex.write_text("Plain prose without itemize or placeholders.\n", encoding="utf-8")
    ledger.record_tool_execution("write", {"path": "draft.tex"}, "ok", False)
    ledger.record_tool_execution("read", {"path": "draft.tex"}, "Plain prose", False)
    assert ledger.pre_mutation_fingerprints["draft.tex"].placeholder_count == 2
    assert dict(ledger.pre_mutation_fingerprints["draft.tex"].env_counts)["itemize"] == 1

    # 3. Read-only git commands do NOT set has_git_write_activity.
    ledger.record_tool_execution("bash", {"command": "git status && git diff"}, "ok", False)
    assert ledger.has_git_write_activity is False

    # 4. git add / git commit / git push DO set has_git_write_activity.
    ledger.record_tool_execution(
        "bash", {"command": "git add draft.tex && git commit -m 'update'"}, "ok", False
    )
    assert ledger.has_git_write_activity is True
    assert ledger.git_pushed_refs == ()

    ledger.record_tool_execution("bash", {"command": "git push origin main"}, "ok", False)
    assert ledger.git_pushed_refs == ("origin main",)

    # 5. set_workspace_baseline preserves prior pre-mutation fingerprints while attaching baseline.
    ledger.set_workspace_baseline({"other.txt": (123, 45)}, git_start_head="def5678")
    assert ledger.baseline_stats == {"other.txt": (123, 45)}
    assert ledger.git_start_head == "def5678"
    assert ledger.pre_mutation_fingerprints["draft.tex"].placeholder_count == 2


def test_gen15_workspace_baseline_prioritizes_desktop_and_documents_over_noisy_downloads(
    tmp_path: Path,
) -> None:
    """MAJOR-3 regression: under the 500-entry budget, a 600-file ``Downloads/``
    sibling and macOS ``Library/`` root directory never starve ``Desktop/`` or
    ``Documents/`` deliverables from ``baseline_stats`` or ``initial_fingerprints``."""
    import zipfile

    home = tmp_path / "home"
    home.mkdir()

    # Populate noisy Downloads/ (600 files) and macOS Library/ BEFORE Desktop/Documents.
    downloads = home / "Downloads"
    downloads.mkdir()
    for idx in range(600):
        (downloads / f"archive_{idx:04d}.txt").write_text("noise\n", encoding="utf-8")

    library = home / "Library" / "Caches"
    library.mkdir(parents=True)
    for idx in range(200):
        (library / f"cache_{idx:04d}.dat").write_text("os-cache\n", encoding="utf-8")

    desktop = home / "Desktop"
    desktop.mkdir()
    pptx_path = desktop / "q1_board_deck.pptx"
    with zipfile.ZipFile(pptx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "ppt/presentation.xml",
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
            ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>',
        )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1"'
            ' Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide"'
            ' Target="slides/slide1.xml"/></Relationships>',
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
            ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree>"
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            "<p:grpSpPr/>"
            "<p:sp>"
            '<p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            "<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>"
            "<a:p><a:r><a:t>Q1 Board Deck</a:t></a:r></a:p>"
            "</p:txBody></p:sp>"
            "</p:spTree></p:cSld></p:sld>",
        )

    documents = home / "Documents"
    documents.mkdir()
    doc_tex = documents / "summary.tex"
    doc_tex.write_text(
        r"\begin{itemize}\item Revenue up\end{itemize}",
        encoding="utf-8",
    )

    baseline_stats, fps = capture_workspace_baseline(home, max_entries=500, max_wall_ms=500.0)

    assert "Desktop/q1_board_deck.pptx" in baseline_stats
    assert "Desktop/q1_board_deck.pptx" in fps
    assert fps["Desktop/q1_board_deck.pptx"].kind == "pptx"
    assert fps["Desktop/q1_board_deck.pptx"].slide_count == 1
    assert "Documents/summary.tex" in baseline_stats
    assert "Documents/summary.tex" in fps
    assert fps["Documents/summary.tex"].kind == "tex"
    assert not any(rel.startswith("Library/") for rel in baseline_stats)


def test_detect_git_write_activity_multiline_continuations_and_heredoc() -> None:
    """PR #5328 MAJOR-2 regression: newline-separated shell scripts split cleanly
    into per-command segments without misclassifying comments or heredoc bodies."""
    from local_operator.harness.artifact_ledger import (
        _detect_git_write_activity,
        _extract_git_push_refs,
        _is_mutating_shell_command,
    )

    assert _detect_git_write_activity(
        "set -e\ncd Desktop/repoA && git add train.py && git commit -m 'add'"
    )
    assert _detect_git_write_activity("cd Desktop/repoA\ngit add train.py\ngit commit -m 'add'")
    assert _detect_git_write_activity("git \\\n  commit -m 'add'")
    assert _extract_git_push_refs("cd Desktop/repoA\ngit push origin main") == ["origin main"]

    # Read-only multiline script with a commented git commit must stay False.
    assert not _detect_git_write_activity(
        "cd Desktop/repoA\ngit status\n# git commit -m 'not executed'\ngit diff"
    )
    # Heredoc body containing literal ``git commit`` text must NOT trigger git write.
    heredoc_doc = "cat <<'EOF' > README.md\ncd Desktop/repoA\ngit commit -m 'example'\nEOF\n"
    assert not _detect_git_write_activity(heredoc_doc)
    assert _is_mutating_shell_command(heredoc_doc)
    # Quoted multiline strings and here-strings stay non-git.
    assert not _detect_git_write_activity('echo "cd Desktop/repoA\ngit commit -m fake"')
    assert not _detect_git_write_activity('grep commit <<< "git commit"')
    # Real mutation on line 2 after a read-only line 1 is detected.
    assert _is_mutating_shell_command("ls -la\nrm -f scratch.tmp")


def test_readonly_inspection_after_external_mtime_bump_does_not_retrigger_step230(
    tmp_path: Path,
) -> None:
    """Causal write provenance for bash/eval paths:
    - A read-only ``bash``/``eval`` check referencing an already-tracked deliverable
      after an external GUI ``Ctrl+S`` mtime bump updates ``_mutated_file_mtimes``
      without bumping ``mutated_file_seqs`` (Steps 1–4).
    - A brand-new file merely OBSERVED via read-only ``ls`` (Step 5) is NOT this
      session's deliverable: ``mtime >= turn_start_ns`` + path mention is correlation
      with another process's write, not write authorship, so it lands in
      ``source_files_read`` and NEVER in ``mutated_files``/``mutated_file_seqs``.
    - A real post-inspection mutating edit proven by before/after ``pre_step_stats``
      change during THIS command (Step 6) still bumps ``mutated_file_seqs``."""
    model_xlsx = tmp_path / "model.xlsx"
    turn_start_ns = time.time_ns()
    time.sleep(0.02)
    model_xlsx.write_bytes(b"v1")

    ledger = ExecutionArtifactLedger(cwd=tmp_path, turn_start_ns=turn_start_ns)

    # Step 1: mutating bash writes model.xlsx -> mutated_file_seqs == 1.
    ledger.record_tool_execution("bash", {"command": "python3 build.py -o model.xlsx"}, "ok", False)
    assert ledger.mutated_file_seqs["model.xlsx"] == 1

    # Step 2: visual inspection via eval show_image -> last_image_inspection_seq == 2.
    ledger.record_tool_execution(
        "eval",
        {"code": "show_image('preview.png')"},
        "rendered",
        False,
        has_image_content=True,
    )
    assert ledger.last_image_inspection_seq == 2

    # External GUI Ctrl+S bumps mtime on disk without a tool write.
    bumped_ns = model_xlsx.stat().st_mtime_ns + 5_000_000_000
    os.utime(model_xlsx, ns=(bumped_ns, bumped_ns))

    # Step 3 & 4: read-only bash & read-only eval referencing model.xlsx MUST NOT bump seq!
    ledger.record_tool_execution("bash", {"command": "ls -la model.xlsx"}, "ok", False)
    ledger.record_tool_execution(
        "eval", {"code": "print(open('model.xlsx', 'rb').read(4))"}, "b'v1'", False
    )
    assert ledger.mutated_file_seqs["model.xlsx"] == 1
    assert ledger.mutated_file_seqs["model.xlsx"] <= ledger.last_image_inspection_seq
    assert ledger._mutated_file_mtimes["model.xlsx"] == bumped_ns

    # Step 5: a NEW file created externally and merely listed via read-only bash
    # is a source read, NOT a session mutation (non-leakage contract).
    from local_operator.harness.artifact_ledger import capture_pre_step_path_stats

    new_png = tmp_path / "new_chart.png"
    new_png.write_bytes(b"\x89PNG")
    ls_pre_stats = capture_pre_step_path_stats(["new_chart.png"], tmp_path)
    ledger.record_tool_execution(
        "bash",
        {"command": "ls -la new_chart.png"},
        "ok",
        False,
        pre_step_stats=ls_pre_stats,
    )
    assert "new_chart.png" not in ledger.mutated_files
    assert "new_chart.png" not in ledger.explicit_mutated_files
    assert "new_chart.png" not in ledger.mutated_file_seqs
    assert "new_chart.png" in ledger.source_files_read

    # Step 6: a real post-inspection mutating bash edit whose on-disk state changed
    # during THIS command (measured via pre_step_stats) DOES bump seq to 7!
    pre_patch_stats = capture_pre_step_path_stats(["model.xlsx"], tmp_path)
    bumped_again_ns = bumped_ns + 5_000_000_000
    os.utime(model_xlsx, ns=(bumped_again_ns, bumped_again_ns))
    ledger.record_tool_execution(
        "bash",
        {"command": "python3 patch.py model.xlsx"},
        "patched",
        False,
        pre_step_stats=pre_patch_stats,
    )
    assert ledger.mutated_file_seqs["model.xlsx"] == 6
    assert ledger.mutated_file_seqs["model.xlsx"] > ledger.last_image_inspection_seq


def _write_minimal_pptx(path: Path, title: str = "Deck") -> Path:
    import zipfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
            "</p:presentation>",
        )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            'Target="slides/slide1.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree>"
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            "<p:grpSpPr/>"
            "<p:sp>"
            '<p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            "<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>"
            f"<a:p><a:r><a:t>{title}</a:t></a:r></a:p>"
            "</p:txBody></p:sp>"
            "</p:spTree></p:cSld></p:sld>",
        )
    return path


def test_pre_mutation_ooxml_backups_bounded_collision_free_and_cleaned_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 17 Pillar 1: pre-mutation OOXML backups live strictly under
    ``<scratchpad_dir>/.pre_mutation_backups``, never in workspace/Desktop, are
    capped at 4 files & <=25 MiB, avoid same-basename collisions across subdirs,
    swallow OSError cleanly, and are removed by ``ledger.clear()``."""
    import shutil

    from local_operator.harness.artifact_ledger import (
        PRE_MUTATION_BACKUP_DIRNAME,
        PRE_MUTATION_BACKUP_MAX_COUNT,
    )

    ws = tmp_path / "workspace"
    ws.mkdir()
    scratchpad = tmp_path / "sessions" / "sess-1" / "scratchpad"
    scratchpad.mkdir(parents=True)

    # 1a. Collision-free identical-basename backup across subdirs (strictly within
    #     the 4-file cap so traversal order on Linux ext4 vs macOS APFS never drops
    #     either file before testing collision freedom).
    deck_a = _write_minimal_pptx(ws / "Desktop" / "deck.pptx", "Deck A")
    deck_b = _write_minimal_pptx(ws / "Documents" / "deck.pptx", "Deck B")
    tex_file = ws / "Documents" / "paper.tex"
    tex_file.write_text(r"\begin{itemize}\item One\end{itemize}", encoding="utf-8")

    collision_out: dict[str, Path] = {}
    collision_dir = scratchpad / "collision_check" / PRE_MUTATION_BACKUP_DIRNAME
    _stats_c, fps_c = capture_workspace_baseline(
        ws,
        max_entries=500,
        max_wall_ms=500.0,
        backup_dir=collision_dir,
        backups_out=collision_out,
    )
    assert len(fps_c) == 3
    assert len(collision_out) == 2
    assert not any(k.endswith(".tex") for k in collision_out)
    canon_a = os.path.realpath(str(deck_a))
    canon_b = os.path.realpath(str(deck_b))
    assert canon_a in collision_out and canon_b in collision_out
    assert collision_out[canon_a] != collision_out[canon_b]
    assert collision_out[canon_a].read_bytes() == deck_a.read_bytes()
    assert collision_out[canon_b].read_bytes() == deck_b.read_bytes()
    assert collision_out[canon_a].parent == collision_dir
    assert not (ws / PRE_MUTATION_BACKUP_DIRNAME).exists()

    # 1b. Per-turn 4-file backup cap when >4 OOXML files exist in workspace.
    deck_c = _write_minimal_pptx(ws / "Documents" / "deck_c.pptx", "Deck C")
    deck_d = _write_minimal_pptx(ws / "Documents" / "deck_d.pptx", "Deck D")
    deck_e = _write_minimal_pptx(ws / "Documents" / "deck_e.pptx", "Deck E")

    backups_out: dict[str, Path] = {}
    backup_dir = scratchpad / PRE_MUTATION_BACKUP_DIRNAME
    _stats, fps = capture_workspace_baseline(
        ws,
        max_entries=500,
        max_wall_ms=500.0,
        backup_dir=backup_dir,
        backups_out=backups_out,
    )
    assert len(fps) == 6
    assert len(backups_out) == PRE_MUTATION_BACKUP_MAX_COUNT == 4
    assert not any(k.endswith(".tex") for k in backups_out)
    assert all(p.parent == backup_dir and p.is_file() for p in backups_out.values())
    assert len(set(backups_out.values())) == 4
    assert not (ws / PRE_MUTATION_BACKUP_DIRNAME).exists()

    # 2. Size guard: files exceeding max_backup_bytes are skipped cleanly.
    oversized_out: dict[str, Path] = {}
    capture_workspace_baseline(
        ws,
        max_entries=500,
        max_wall_ms=500.0,
        backup_dir=scratchpad / "tiny_check" / PRE_MUTATION_BACKUP_DIRNAME,
        backups_out=oversized_out,
        max_backup_bytes=10,
    )
    assert oversized_out == {}

    # 3. ExecutionArtifactLedger with scratchpad_dir=None NEVER creates backups.
    no_pad_ledger = ExecutionArtifactLedger(cwd=ws, scratchpad_dir=None)
    assert no_pad_ledger.capture_pre_mutation_fingerprint("Desktop/deck.pptx") is not None
    assert no_pad_ledger.pre_mutation_backups == {}
    assert not (ws / PRE_MUTATION_BACKUP_DIRNAME).exists()

    # 4. Lazy capture via ExecutionArtifactLedger deduplicates, enforces cap=4,
    #    and clears cleanly on ledger.clear() while leaving scratchpad itself intact.
    ledger = ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratchpad)
    for rel in (
        "Desktop/deck.pptx",
        "Desktop/deck.pptx",  # duplicate -> skipped
        "Documents/deck.pptx",
        "Documents/deck_c.pptx",
        "Documents/deck_d.pptx",
        "Documents/deck_e.pptx",  # 5th -> skipped due to cap=4
    ):
        ledger.capture_pre_mutation_fingerprint(rel)
    assert len(ledger.pre_mutation_backups) == 4
    assert os.path.realpath(str(deck_e)) not in ledger.pre_mutation_backups
    assert backup_dir.is_dir()

    ledger.clear()
    assert ledger.pre_mutation_backups == {}
    assert not backup_dir.exists()
    assert scratchpad.is_dir()
    assert deck_a.is_file() and deck_c.is_file() and deck_d.is_file()

    # 5. Disk copy OSError is swallowed cleanly without breaking fingerprinting.
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise OSError("simulated disk full")

    monkeypatch.setattr(shutil, "copyfile", _boom)
    err_ledger = ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratchpad)
    fp = err_ledger.capture_pre_mutation_fingerprint("Desktop/deck.pptx")
    assert fp is not None and fp.kind == "pptx"
    assert err_ledger.pre_mutation_backups == {}


def test_pre_mutation_backups_excluded_from_home_delta_scan_dangling_symlink_readonly_and_docx(
    tmp_path: Path,
) -> None:
    """Gen 17 Wave 1 MAJOR-2, MINOR-1, MINOR-4 regressions:
    1. ``PRE_MUTATION_BACKUP_DIRNAME`` is in ``SKIP_DIR_NAMES``, so under a
       ``$HOME``-cwd layout ``snapshot_workspace_delta`` excludes
       ``<cwd>/.local-operator/sessions/<id>/scratchpad/.pre_mutation_backups/*``
       from both ``delta.discovered_files`` and ``ledger.mutated_files``, and
       ``capture_pre_mutation_fingerprint`` skips files inside ``_backup_dir``.
    2. Dangling symlinks inside ``backup_dir`` are never followed, and read-only
       ``0o444`` source files produce writable backups (keeping Windows ``rmtree``
       clean).
    3. ``PRE_MUTATION_BACKUP_EXTENSIONS`` is restricted to ``.pptx``/``.xlsx``/``.xlsm``
       so ``.docx`` files never consume the 4-file per-turn backup cap."""
    import hashlib
    import stat
    import zipfile

    from local_operator.harness.artifact_ledger import (
        PRE_MUTATION_BACKUP_DIRNAME,
        PRE_MUTATION_BACKUP_EXTENSIONS,
    )

    assert PRE_MUTATION_BACKUP_DIRNAME in SKIP_DIR_NAMES
    assert PRE_MUTATION_BACKUP_EXTENSIONS == frozenset(
        {".pptx", ".xlsx", ".xlsm", ".docx", ".odp", ".ods", ".odt"}
    )

    # 1. $HOME-cwd layout: .pre_mutation_backups with in-turn mtime never leaks
    #    into snapshot_workspace_delta or ledger.mutated_files.
    fake_home = tmp_path / "fake_home"
    scratchpad = fake_home / ".local-operator" / "sessions" / "sess-live-1" / "scratchpad"
    scratchpad.mkdir(parents=True)
    turn_start_ns = time.time_ns() - 5_000_000_000

    new_deck = _write_minimal_pptx(fake_home / "Desktop" / "new_deck.pptx", "Live Deck")
    now_ns = time.time_ns()
    os.utime(new_deck, ns=(now_ns, now_ns))

    ledger = ExecutionArtifactLedger(cwd=fake_home, scratchpad_dir=scratchpad)
    fp = ledger.capture_pre_mutation_fingerprint("Desktop/new_deck.pptx")
    assert fp is not None
    assert len(ledger.pre_mutation_backups) == 1
    backup_file = next(iter(ledger.pre_mutation_backups.values()))
    assert backup_file.is_file()
    os.utime(backup_file, ns=(now_ns, now_ns))

    delta = ledger.snapshot_workspace_delta(fake_home, turn_start_ns=turn_start_ns)
    assert "Desktop/new_deck.pptx" in delta.discovered_files
    assert not any(PRE_MUTATION_BACKUP_DIRNAME in p for p in delta.discovered_files)
    assert not any(PRE_MUTATION_BACKUP_DIRNAME in p for p in ledger.mutated_files)

    # Fingerprinting a file already inside backup_dir is a no-op (never re-backed-up).
    assert ledger.capture_pre_mutation_fingerprint(backup_file) is None
    assert len(ledger.pre_mutation_backups) == 1

    # 2. Dangling symlink at deterministic dest is NEVER followed; read-only
    #    source file produces a writable backup copy.
    ws2 = tmp_path / "ws_hygiene"
    pad2 = tmp_path / "pad_hygiene"
    backup_dir2 = pad2 / PRE_MUTATION_BACKUP_DIRNAME
    backup_dir2.mkdir(parents=True)
    ro_deck = _write_minimal_pptx(ws2 / "Desktop" / "ro_deck.pptx", "ReadOnly")
    canon_ro = os.path.realpath(str(ro_deck))
    sha8 = hashlib.sha256(canon_ro.encode("utf-8", errors="replace")).hexdigest()[:8]
    outside_victim = tmp_path / "outside_victim.txt"
    dangling_link = backup_dir2 / f"{sha8}_ro_deck.pptx"
    dangling_link.symlink_to(outside_victim)
    ro_deck.chmod(0o444)
    try:
        hygiene_ledger = ExecutionArtifactLedger(cwd=ws2, scratchpad_dir=pad2)
        assert hygiene_ledger.capture_pre_mutation_fingerprint("Desktop/ro_deck.pptx") is not None
        assert not outside_victim.exists()
        ro_backup = hygiene_ledger.pre_mutation_backups[canon_ro]
        assert ro_backup != dangling_link
        assert ro_backup.read_bytes() == ro_deck.read_bytes()
        assert bool(ro_backup.stat().st_mode & stat.S_IWUSR)
        hygiene_ledger.clear()
        assert not backup_dir2.exists()
    finally:
        ro_deck.chmod(0o644)

    # 3. Gen 28: .docx files ARE backed up for differential integrity subtraction
    #    (while non-archive text files like .md are still excluded from backups).
    docx_path = ws2 / "Documents" / "memo.docx"
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>",
        )
    docx_ledger = ExecutionArtifactLedger(cwd=ws2, scratchpad_dir=pad2)
    docx_fp = docx_ledger.capture_pre_mutation_fingerprint("Documents/memo.docx")
    assert docx_fp is not None and docx_fp.kind == "docx"
    assert len(docx_ledger.pre_mutation_backups) == 1
    docx_ledger.clear()
    assert not backup_dir2.exists()

    md_path = ws2 / "Documents" / "notes.md"
    md_path.write_text("# Notes\n", encoding="utf-8")
    md_ledger = ExecutionArtifactLedger(cwd=ws2, scratchpad_dir=pad2)
    assert md_ledger.capture_pre_mutation_fingerprint("Documents/notes.md") is not None
    assert md_ledger.pre_mutation_backups == {}
    assert not backup_dir2.exists()


# ---------------------------------------------------------------------------
# Shell redirect fd digits vs positional write-target classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command,expected_dst",
    [
        ("cp src.png dst.png 2>/dev/null", "dst.png"),
        ("cp src.png dst.png 2>&1", "dst.png"),
        ("mv old.png new.png 2>&1", "new.png"),
        ("ffmpeg -i in.mlt -o out.mp4 2>/dev/null", "out.mp4"),
        ("cp src.png dst.png 2>err.log 1>&2", "dst.png"),
        ("mv 2 dst.png 2>/dev/null", "dst.png"),
    ],
)
def test_bash_redirect_fd_digits_not_treated_as_positionals(
    command: str, expected_dst: str
) -> None:
    candidates = dict(_extract_bash_path_candidates(command))
    assert candidates.get(expected_dst) is True
    # Numeric fd operands of redirects never appear as candidate paths.
    assert "1" not in candidates and "2" not in candidates


def test_grep_numeric_arg_remains_positional_and_not_write_target() -> None:
    pairs = _extract_bash_path_candidates("grep 2 file.txt")
    candidates = dict(pairs)
    assert candidates.get("file.txt") is False
    assert all(not is_write for _raw, is_write in pairs)
