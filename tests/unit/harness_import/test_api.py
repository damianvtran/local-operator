"""Desktop import routes: sources, sessions, preview, job polling and cancel."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from local_operator.i18n import resolve
from local_operator.i18n.keys import wire_harness_import_detail as details
from local_operator.i18n.messages import render
from local_operator.server.app import app


def _client(monkeypatch, config):
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setattr(
        app.state, "config_manager", SimpleNamespace(config_dir=config), raising=False
    )
    monkeypatch.setattr(app.state, "harness_import_service", None, raising=False)
    import local_operator.server.routes.desktop_imports as route

    route._JOBS.clear()
    return TestClient(app, headers={"Host": "127.0.0.1:1111"})


@pytest.mark.usefixtures("claude_store")
@pytest.mark.parametrize("batch", [False, True], ids=["legacy", "source-scoped"])
def test_import_routes_end_to_end(omp_store, monkeypatch, batch):
    _, config = omp_store
    session_ids = {"omp": ["omp-synthetic"]}
    if batch:
        session_ids["claude"] = ["sess-claude"]
    body: dict[str, object] = {"sources": list(session_ids), "session_ids": session_ids}
    if batch:
        body["require_source_scoped_batches"] = True
    expected = {(source, source_id) for source, ids in session_ids.items() for source_id in ids}

    with _client(monkeypatch, config) as client:
        headers = {"Authorization": "Bearer token"}
        sources = client.get("/v1/desktop/imports/sources", headers=headers)
        assert sources.status_code == 200
        result = sources.json()["result"]
        assert result["supports_source_scoped_batches"] is True
        assert set(session_ids) <= {row["source"] for row in result["sources"] if row["detected"]}

        sessions = client.get("/v1/desktop/imports/sessions?source=omp", headers=headers)
        assert sessions.status_code == 200
        rows = sessions.json()["result"]["sessions"]
        assert [row["source_id"] for row in rows] == ["omp-synthetic"]

        preview = client.post(
            "/v1/desktop/imports/preview",
            json=body,
            headers=headers,
        )
        assert preview.status_code == 200
        projected = preview.json()["result"]
        assert projected["total_sessions"] == len(expected)
        assert {(row["source"], row["source_id"]) for row in projected["sessions"]} == expected
        projected_targets = {row["target_session_id"] for row in projected["sessions"]}
        assert not any(
            (config / "sessions" / target / "transcript.jsonl").exists()
            for target in projected_targets
        )

        started = client.post(
            "/v1/desktop/imports/jobs",
            json=body,
            headers=headers,
        )
        assert started.status_code == 200
        job_id = started.json()["result"]["job_id"]
        payload = {}
        deadline = time.time() + 10
        while time.time() < deadline:
            polled = client.get(f"/v1/desktop/imports/jobs/{job_id}", headers=headers)
            assert polled.status_code == 200
            payload = polled.json()["result"]
            if payload["state"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.02)
        assert payload["state"] == "done"
        imported = payload["result"]["sessions"]
        assert {(row["source"], row["source_id"]) for row in imported} == expected
        assert all(row["outcome"] == "imported" for row in imported)
        targets = {row["target_session_id"] for row in imported}
        assert len(targets) == len(expected)
        assert targets == projected_targets
        assert all(
            (config / "sessions" / target / "transcript.jsonl").stat().st_size > 0
            for target in targets
        )

        settled = client.delete(f"/v1/desktop/imports/jobs/{job_id}", headers=headers)
        assert settled.status_code == 200
        assert settled.json()["result"]["job_id"] == job_id


def test_chatgpt_desktop_lists_hostile_unicode_and_localizes_warning_details(isolated, monkeypatch):
    _, config = isolated
    # Exercise the real locale resolver and catalogue, independently of which
    # audited locales this build makes selectable.
    monkeypatch.setattr(resolve, "shipped_locales", lambda: ("en", "es"))
    monkeypatch.setenv("LOP_LANG", "es")
    assert resolve.resolve_language() == "es"
    fixture = Path(__file__).parent / "fixtures" / "chatgpt" / "conversations-000.json"
    records = json.loads(fixture.read_bytes())
    records[0]["title"] = "Lone high \ud800 next to real emoji 😀"
    inbox = config / "imports" / "inbox" / "chatgpt"
    inbox.mkdir(parents=True)
    (inbox / fixture.name).write_text(json.dumps(records), encoding="utf-8")
    bad_name = "conversations-999.json"
    (inbox / bad_name).write_text('[{"title":"SYNTHETIC_PARSE_CONTEXT"', encoding="utf-8")
    base = "/v1/desktop/imports"
    headers = {"Authorization": "Bearer token"}
    body = {"sources": ["chatgpt"], "all": True, "include_memory": False}

    warning = details.chatgpt_archive_unreadable(file=bad_name)
    archive_copy = render(warning.code, warning.params, locale="es")
    assert archive_copy != render(warning.code, warning.params, locale="en")
    unicode_warning = details.chatgpt_malformed_unicode()
    unicode_copy = render(unicode_warning.code, unicode_warning.params, locale="es")
    with _client(monkeypatch, config) as client:
        assert client.get(f"{base}/sessions?source=chatgpt").status_code == 401
        sources = client.get(f"{base}/sources", headers=headers)
        assert sources.status_code == 200 and bad_name not in sources.text
        chatgpt_source = next(
            row for row in sources.json()["result"]["sources"] if row["source"] == "chatgpt"
        )
        assert chatgpt_source["root"] == "imports/inbox/chatgpt"
        sessions = client.get(f"{base}/sessions?source=chatgpt", headers=headers)
        assert sessions.status_code == 200
        rows = {row["source_id"]: row for row in sessions.json()["result"]["sessions"]}
        assert rows["paper-fold"]["title"] == "Lone high � next to real emoji 😀"
        assert rows["paper-cut"]["title"] == "Paper shapes"
        assert all(row["path"] == f"imports/inbox/chatgpt/{fixture.name}" for row in rows.values())
        assert unicode_copy in rows["paper-fold"]["warnings"]
        sessions_before = set((config / "sessions").glob("*"))
        preview = client.post(f"{base}/preview", json=body, headers=headers)
        assert preview.status_code == 200
        # Server startup may create the directory, not any imported session.
        assert set((config / "sessions").glob("*")) == sessions_before
        report = preview.json()["result"]
        assert report["total_sessions"] == 2
        assert archive_copy in [row["message"] for row in report["warnings"]]
        assert "SYNTHETIC_PARSE_CONTEXT" not in preview.text
        assert "snapshot_digest" not in sessions.text and "snapshot_identities" not in preview.text

        started = client.post(f"{base}/jobs", json=body, headers=headers)
        assert started.status_code == 200
        job_path = f"{base}/jobs/{started.json()['result']['job_id']}"
        deadline = time.monotonic() + 10
        while True:
            polled = client.get(job_path, headers=headers)
            assert polled.status_code == 200
            outcome = polled.json()["result"]
            if outcome["state"] in ("done", "failed", "cancelled"):
                break
            assert time.monotonic() < deadline, f"Import did not finish: {outcome['state']}"
            time.sleep(0.02)
        assert outcome["state"] == "done"
        assert archive_copy in [row["message"] for row in outcome["result"]["warnings"]]
        assert any(unicode_copy in row["warnings"] for row in outcome["result"]["sessions"])


def test_import_routes_reject_invalid_batch_marker_and_wrong_bearer(isolated, monkeypatch):
    _, config = isolated
    base = "/v1/desktop/imports"
    authorized = {"Authorization": "Bearer token"}
    wrong = {"Authorization": "Bearer wrong"}
    with _client(monkeypatch, config) as client:
        assert client.get(f"{base}/sources", headers=wrong).status_code == 401
        for path in (f"{base}/preview", f"{base}/jobs"):
            for marker in (False, "true", 1, 1.0):
                response = client.post(
                    path, json={"require_source_scoped_batches": marker}, headers=authorized
                )
                assert response.status_code == 422, (path, marker, response.text)

            response = client.post(path, json={"unknown_batch_field": True}, headers=authorized)
            assert response.status_code == 422
            response = client.post(
                path, json={"require_source_scoped_batches": True}, headers=wrong
            )
            assert response.status_code == 401

        # Refused requests must not even reach the import service.
        assert app.state.harness_import_service is None
