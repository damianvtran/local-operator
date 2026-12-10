"""Desktop import routes: sources, sessions, preview, job polling and cancel."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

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
