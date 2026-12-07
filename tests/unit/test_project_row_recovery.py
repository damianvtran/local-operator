"""Exercise recovery of a project row written outside the registry."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator import projects
from local_operator.harness.types import ToolContext
from local_operator.projects import (
    PROGRESS_MAX,
    PROJECT_SCHEMA,
    Project,
    ProjectEdit,
    ProjectNameConflictError,
    ProjectRegistry,
    ProjectSchemaGuardError,
    migrate_coordination_links,
)
from local_operator.tools.project_tool import execute_project

PROJECT_ID = "0123456789abcdef0123456789abcdef"
SESSION_ID = "4e92693767fa"
EXTERNAL_REPORTER = "antigravity:12345678-1234-4abc-8def-123456789abc"


@pytest.fixture()
def out_of_schema_row(tmp_path: Path) -> tuple[ProjectRegistry, Path, dict[str, Any]]:
    store = ProjectRegistry(tmp_path)
    store.projects_dir.mkdir()
    path = store.projects_dir / f"{PROJECT_ID}.json"
    # Match the shape, not the contents, of the externally rewritten row.
    row = {
        "schema": PROJECT_SCHEMA,
        "id": PROJECT_ID,
        "name": "outside-writer",
        "status": "active",
        "progress": "synthetic current progress ".ljust(3012, "x"),
        "progress_updated_at": 2.0,
        "progress_reported_by": EXTERNAL_REPORTER,
        "sessions": [SESSION_ID],
        "updates": [
            {"at": "2026-01-01T00:00:00Z", "text": f"report {index}", "by": SESSION_ID}
            for index in range(511)
        ]
        + [
            {
                "at": "2026-01-01T00:01:00Z",
                "text": f"external report {index}",
                "by": EXTERNAL_REPORTER,
            }
            for index in range(2)
        ],
    }
    path.write_text(json.dumps(row), encoding="utf-8")
    return store, path, row


def test_external_row_is_readable_without_rewriting_it(out_of_schema_row, caplog):
    store, path, row = out_of_schema_row
    original = path.read_bytes()
    newest = ProjectRegistry(store.config_dir, lazy=True).newest_projects(1)
    assert [project.id for project in newest] == [PROJECT_ID]
    assert [project.id for project in store.list_projects()] == [PROJECT_ID]
    project = store.get_project(PROJECT_ID)
    assert store.get_project_by_name(row["name"]) == project
    assert newest == [project]
    assert store.projects_for_session(SESSION_ID) == [project]
    assert store.page_counts.refused == 0
    assert project.progress.startswith("synthetic current progress ")
    assert len(project.progress) <= PROGRESS_MAX
    assert project.progress.endswith("…")
    assert project.progress_reported_by == ""  # not a local session or operator
    assert not any("degradation" in field for field in project.model_dump())
    assert [entry.by for entry in project.updates[-2:]] == [EXTERNAL_REPORTER] * 2
    assert len(project.updates) == 513
    assert project.updates[-1].text == "external report 1"
    assert project.sessions == [SESSION_ID]
    assert path.read_bytes() == original
    assert not caplog.records


def test_off_page_id_name_and_link_lookup_recover_the_row(out_of_schema_row, monkeypatch):
    store, path, row = out_of_schema_row
    decoy = store.create_project(ProjectEdit(name="newer-unlinked"))
    os.utime(path, (1, 1))
    monkeypatch.setattr(projects, "_MAX_ROWS", 1)
    store = ProjectRegistry(store.config_dir)
    assert [project.id for project in store.list_projects()] == [decoy.id]
    addressed = store.get_project(PROJECT_ID)
    assert store.get_project_by_name(row["name"]) == addressed
    assert store.projects_linked_off_page(SESSION_ID) == [addressed]
    with pytest.raises(ProjectNameConflictError):
        store.create_project(ProjectEdit(name=row["name"]))


@pytest.mark.parametrize("bad_field", ["id", "name", "schema", "json", "filename", "links"])
def test_recovery_does_not_hide_identity_or_schema_errors(out_of_schema_row, bad_field, caplog):
    store, path, row = out_of_schema_row
    if bad_field == "filename":
        row["id"] = "f" * 32
    elif bad_field == "links":
        row["coordination_sessions"] = row["sessions"]
    else:
        row[bad_field] = "not a valid value"
    path.write_text("{bad json" if bad_field == "json" else json.dumps(row), encoding="utf-8")
    assert store.list_projects() == []
    assert store.page_counts.refused == 1
    assert store.get_project_by_name(row["name"]) is None
    assert "synthetic current" not in caplog.text
    assert EXTERNAL_REPORTER not in caplog.text
    with pytest.raises(KeyError):
        store.get_project(PROJECT_ID)


def test_unrelated_write_refuses_but_explicit_progress_replacement_preserves_history(
    out_of_schema_row,
):
    store, path, row = out_of_schema_row
    original = path.read_bytes()
    with pytest.raises(ValueError, match="replace.*progress"):
        store.update_project(PROJECT_ID, ProjectEdit(description="unrelated"))
    with pytest.raises(ValueError, match="replace.*progress"):
        store.link_session(PROJECT_ID, "f" * 12)
    with pytest.raises(ValueError, match="replace.*progress"):
        store.refresh_project(PROJECT_ID, reporter=SESSION_ID)
    with pytest.raises(ValueError, match="replace.*progress"):
        store.update_project(
            PROJECT_ID,
            ProjectEdit(description="unrelated", progress=store.get_project(PROJECT_ID).progress),
        )
    assert path.read_bytes() == original
    assert store.get_project(PROJECT_ID).read_degradation is not None

    # The disk projection is scrubbed, but live output still needs the submitted
    # text to produce its own redaction report, even on a recovery write.
    synthetic_token = ("ab" + "01") * 8
    description = f"token: {synthetic_token}"
    result = store.update_project(
        PROJECT_ID,
        ProjectEdit(progress="Replacement", description=description),
        reporter=SESSION_ID,
    )
    assert result.changed and result.dropped == 0
    assert result.project.read_degradation is None
    assert result.project.description == description
    cached = store.get_project(PROJECT_ID)
    assert cached.read_degradation is None
    assert cached.description == description
    saved = json.loads(path.read_bytes())
    assert synthetic_token not in saved["description"]
    assert saved["progress"] == "Replacement"
    assert saved["progress_reported_by"] == SESSION_ID
    assert saved["updates"][:-1] == [dict(entry, attachments=[]) for entry in row["updates"]]
    assert saved["sessions"] == [SESSION_ID]
    Project.model_validate(saved)
    assert store.update_project(PROJECT_ID, ProjectEdit(description="now writable")).changed


def test_explicit_replacement_cannot_bypass_newer_schema_guard(out_of_schema_row):
    store, path, row = out_of_schema_row
    row["schema"] = PROJECT_SCHEMA + 1
    original = json.dumps(row).encode()
    path.write_bytes(original)
    assert store.get_project(PROJECT_ID).schema_version == PROJECT_SCHEMA + 1
    with pytest.raises(ProjectSchemaGuardError):
        store.update_project(PROJECT_ID, ProjectEdit(progress="Replacement"), reporter=SESSION_ID)
    assert path.read_bytes() == original


def test_startup_migration_skips_recovered_row_without_blocking_valid_rows(out_of_schema_row):
    store, path, row = out_of_schema_row
    workers = [SESSION_ID, "f" * 12]
    row.update(schema=1, sessions=workers)
    original = json.dumps(row).encode()
    path.write_bytes(original)
    healthy = Project(id="1" * 32, name="normal-schema-one", schema_version=1, sessions=workers)
    healthy_path = store.projects_dir / f"{healthy.id}.json"
    healthy_path.write_text(healthy.model_dump_json(by_alias=True), encoding="utf-8")

    plan = migrate_coordination_links(
        store.config_dir, cos_session_id=SESSION_ID, cos_display_name="Synthetic CoS"
    )
    assert [(entry["id"], entry["decision"]) for entry in plan] == [(healthy.id, "demote")]
    assert path.read_bytes() == original
    assert json.loads(healthy_path.read_bytes())["coordination_sessions"] == [SESSION_ID]


def test_new_report_cannot_use_external_identity(out_of_schema_row):
    store, path, _row = out_of_schema_row
    original = path.read_bytes()
    with pytest.raises(ValueError, match="progress_reported_by"):
        store.update_project(
            PROJECT_ID, ProjectEdit(progress="Replacement"), reporter=EXTERNAL_REPORTER
        )
    assert path.read_bytes() == original


def test_final_write_payload_is_validated_before_replacing_row(tmp_path, monkeypatch):
    store = ProjectRegistry(tmp_path)
    project = store.create_project(ProjectEdit(name="normal", progress="original"))
    path = store.projects_dir / f"{project.id}.json"
    original = path.read_bytes()
    scrub = projects._scrub_free_text

    def corrupt_final_payload(payload):
        scrub(payload)
        payload["progress_reported_by"] = EXTERNAL_REPORTER

    # Inject after normal input validation through a public mutation: a corrupt
    # final representation must never get as far as the atomic row replacement.
    monkeypatch.setattr(projects, "_scrub_free_text", corrupt_final_payload)
    with pytest.raises(ValueError, match="progress_reported_by") as caught:
        store.link_session(project.id, SESSION_ID)
    assert EXTERNAL_REPORTER not in str(caught.value)
    assert path.read_bytes() == original
    assert store.get_project(project.id).sessions == []


@pytest.mark.asyncio
async def test_project_tool_explains_recovery_once_in_show(out_of_schema_row, caplog):
    store, path, row = out_of_schema_row
    original = path.read_bytes()
    context = ToolContext(cwd=str(store.config_dir), session_id=SESSION_ID, project_registry=store)

    async def call(**params):
        return (await execute_project("tc", params, None, None, context)).text

    listed = await call(op="list")
    shown = await call(op="show", name=row["name"], history=0)
    assert row["name"] in listed and "1 working session" in listed
    assert row["name"] in shown and "synthetic current progress" in shown
    assert shown.count("progress truncated") == 1
    assert shown.count(f"external harness reporter: {EXTERNAL_REPORTER}") == 1
    assert "input_value" not in shown
    assert "stored progress recovered" not in listed
    assert path.read_bytes() == original
    assert not caplog.records


@pytest.mark.asyncio
async def test_unrecognized_reporter_and_non_text_progress_are_not_echoed(
    out_of_schema_row,
):
    store, path, row = out_of_schema_row
    row["progress"] = {"data": "do not print"}
    row["progress_reported_by"] = EXTERNAL_REPORTER + "\nnot a reporter label"
    original = json.dumps(row).encode()
    path.write_bytes(original)
    context = ToolContext(cwd=str(store.config_dir), project_registry=store)
    result = await execute_project(
        "tc", {"op": "show", "name": row["name"], "history": 0}, None, None, context
    )
    assert "progress was not text; invalid reporter omitted" in result.text
    assert EXTERNAL_REPORTER not in result.text
    assert "do not print" not in result.text
    assert path.read_bytes() == original


def test_sessions_cli_does_not_emit_recovery_diagnostic(out_of_schema_row):
    from local_operator.aida.state import write_state

    store, path, row = out_of_schema_row
    original = path.read_bytes()
    # Startup inspects the projects store for coordination migration only on
    # installs with a chief of staff. Seed that prerequisite with a test id.
    write_state(store.config_dir, {"session_id": SESSION_ID})
    source_root = Path(projects.__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-m", "local_operator", "sessions", "--json"],
        cwd=store.config_dir,
        env={
            "HOME": str(store.config_dir),
            "LOCAL_OPERATOR_CONFIG_DIR": str(store.config_dir),
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(source_root),
            "TERM": "xterm-256color",
        },
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    assert json.loads(result.stdout) == []
    assert row["name"] not in result.stderr
    assert "project row" not in result.stderr
    assert "progress" not in result.stderr
    assert EXTERNAL_REPORTER not in result.stderr
    assert path.read_bytes() == original
