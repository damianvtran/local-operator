"""``/v1/desktop/projects*`` on the wire: CRUD, links, milestones, refusals.

An isolated ``HOME``/config root and a sub-app carrying only the routers under
test, mirroring ``test_desktop_profiles``: these assertions are about what a
renderer is told (status codes, machine codes, the composed view's shape), not
about the store — that has its own suite.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.projects import (
    DESCRIPTION_MAX,
    PROJECT_ROW_CAP,
    PROJECT_SCHEMA,
    ProjectRegistry,
)
from local_operator.server.routes import capabilities, desktop_projects

pytestmark = pytest.mark.asyncio

TOKEN = "projects-desktop-token"
SESSION_A = "4e92693767fa"


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("CMUX_") or name.startswith("LOP_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.include_router(desktop_projects.router)
    app.include_router(capabilities.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, tmp_path


async def test_empty_listing_and_the_capability_gate(api) -> None:
    client, _root = api
    listed = await client.get("/v1/desktop/projects")
    assert listed.status_code == 200
    # The page declaration is additive: a whole-looking page says 0/0/false.
    assert listed.json()["result"] == {
        "projects": [],
        "total_rows": 0,
        "loaded_rows": 0,
        "truncated": False,
    }

    caps = await client.get("/v1/capabilities")
    assert caps.status_code == 200
    # 2 = the CRUD surface plus the derived search/timeline reads (additive).
    assert caps.json()["result"]["features"]["projects"] == 2


async def test_create_read_patch_delete_round_trip(api) -> None:
    client, root = api
    created = await client.post(
        "/v1/desktop/projects",
        json={"name": "payments-migration", "description": "Payments", "tags": ["q4"]},
    )
    assert created.status_code == 200
    summary = created.json()["result"]
    assert summary["status"] == "active" and summary["progress_stale"] is False
    assert summary["sessions"] == 0
    project_id = summary["id"]

    # The store is the row on disk, not a cache in the route.
    on_disk = json.loads((root / "projects" / f"{project_id}.json").read_text())
    assert on_disk["name"] == "payments-migration" and on_disk["schema"] == PROJECT_SCHEMA

    by_name = await client.get("/v1/desktop/projects/payments-migration")
    assert by_name.status_code == 200
    assert by_name.json()["result"]["project"]["id"] == project_id

    patched = await client.patch(
        f"/v1/desktop/projects/{project_id}",
        json={"status": "done", "progress": "cutover done"},
    )
    assert patched.status_code == 200
    result = patched.json()["result"]
    assert result["status"] == "done"
    # status -> done with completed_at omitted stamps today (the one convenience).
    assert result["completed_at"] is not None
    assert result["progress_stale"] is False

    detail = await client.get(f"/v1/desktop/projects/{project_id}")
    payload = detail.json()["result"]
    assert payload["project"]["progress_stale"] is False
    assert payload["project"]["progress_updated_at"] is not None
    assert payload["links"] == []

    refused = await client.request(
        "DELETE", f"/v1/desktop/projects/{project_id}", json={"confirm": "not-the-name"}
    )
    assert refused.status_code == 422
    assert refused.json()["detail"]["code"] == "project_confirm_mismatch"

    deleted = await client.request(
        "DELETE", f"/v1/desktop/projects/{project_id}", json={"confirm": "Payments-Migration"}
    )
    assert deleted.status_code == 200 and deleted.json()["result"] == {"deleted": True}
    missing = await client.get(f"/v1/desktop/projects/{project_id}")
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "project_not_found"


async def test_a_taken_name_is_a_409_and_invalid_values_are_422(api) -> None:
    client, _root = api
    await client.post("/v1/desktop/projects", json={"name": "alpha"})
    duplicate = await client.post("/v1/desktop/projects", json={"name": "ALPHA"})
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["code"] == "project_name_exists"

    created = await client.post("/v1/desktop/projects", json={"name": "beta"})
    beta = created.json()["result"]["id"]
    for body in (
        {"tags": ["Q4!"]},
        {"estimate": 0},
        {"start_date": "2026-10-10", "target_date": "2026-10-01"},
        {"status": "sideways"},
        {"milestones": [{"name": "x"}, {"name": "X"}]},
    ):
        bad = await client.patch(f"/v1/desktop/projects/{beta}", json=body)
        assert bad.status_code == 422, body
    shape = await client.post("/v1/desktop/projects", json={"name": "x" * 65})
    assert shape.status_code == 422


async def test_the_description_cap_is_2000_on_the_wire(api) -> None:
    """Issue #1815: the wire model enforces the SAME raised cap as the tool —
    at the cap accepted, one past it refused naming the limit."""
    client, _root = api
    at_cap = await client.post(
        "/v1/desktop/projects", json={"name": "at-cap", "description": "d" * 2000}
    )
    assert at_cap.status_code == 200
    over = await client.post(
        "/v1/desktop/projects", json={"name": "over-cap", "description": "d" * 2001}
    )
    assert over.status_code == 422
    assert "2000 characters" in json.dumps(over.json())


async def test_the_listing_clamps_the_description_but_the_detail_does_not(api) -> None:
    """QA round 1, Q1: raising the description cap to 2000 put full markdown
    plans in every LISTING row (20 rows went 13,605 -> 48,805 chars). The
    listing row is a scan surface, so it carries the same 160-cell clamp the
    TUI's list rows and the tool's ``op='list'`` use; the EDIT and the DETAIL
    read are the full-text surfaces, from a separate model."""
    client, _root = api
    long_description = "d" * DESCRIPTION_MAX
    created = await client.post(
        "/v1/desktop/projects", json={"name": "clamped", "description": long_description}
    )
    assert created.status_code == 200
    project_id = created.json()["result"]["id"]

    listed = (await client.get("/v1/desktop/projects")).json()["result"]["projects"][0]
    # 160 ASCII cells: the clamp keeps the first 159 and marks the cut.
    assert listed["description"] == "d" * (PROJECT_ROW_CAP - 1) + "\u2026"

    detail = (await client.get(f"/v1/desktop/projects/{project_id}")).json()["result"]
    assert detail["project"]["description"] == long_description


async def test_milestone_routes_report_derived_status_and_refuse_unknowns(api) -> None:
    client, _root = api
    created = await client.post("/v1/desktop/projects", json={"name": "alpha"})
    project_id = created.json()["result"]["id"]

    # FAR-FUTURE, not a fixed near date: ``status`` is DERIVED from
    # ``target_date`` against the local today, so a fixture pinned to a date
    # that arrives rots — 2026-10-01 read "upcoming" only while it was today or
    # later, then flipped to "overdue" the next day and reddened every PR. 2099
    # is this file's established convention for the upcoming arm (see the
    # timeline test below); the "audit" row keeps the overdue arm honest.
    added = await client.post(
        f"/v1/desktop/projects/{project_id}/milestones",
        json={"name": "beta cut", "target_date": "2099-01-01"},
    )
    assert added.status_code == 200
    (milestone,) = added.json()["result"]["milestones"]
    assert milestone == {
        "name": "beta cut",
        "target_date": "2099-01-01",
        "completed_at": None,
        "status": "upcoming",
    }

    overdue = await client.post(
        f"/v1/desktop/projects/{project_id}/milestones",
        json={"name": "audit", "target_date": "2020-01-01"},
    )
    overdue_row = next(m for m in overdue.json()["result"]["milestones"] if m["name"] == "audit")
    assert overdue_row["status"] == "overdue"

    completed = await client.post(
        f"/v1/desktop/projects/{project_id}/milestones",
        json={"name": "Beta Cut", "completed": True},
    )
    # Add-or-update is keyed by name, CASE-INSENSITIVELY — and the stored
    # spelling is the one the row was created with: renaming is remove + add.
    done_row = next(
        m for m in completed.json()["result"]["milestones"] if m["name"].casefold() == "beta cut"
    )
    assert done_row["status"] == "completed" and done_row["completed_at"] is not None

    removed = await client.delete(f"/v1/desktop/projects/{project_id}/milestones/beta%20cut")
    assert removed.status_code == 200
    assert [m["name"] for m in removed.json()["result"]["milestones"]] == ["audit"]

    missing = await client.delete(f"/v1/desktop/projects/{project_id}/milestones/ghost")
    assert missing.status_code == 422
    # E2a: the sentence rides `text` on the message envelope.
    assert "no milestone named 'ghost'" in missing.json()["detail"]["text"]


async def test_links_round_trip_and_the_view_counts_live_sessions(api) -> None:
    client, root = api
    created = await client.post("/v1/desktop/projects", json={"name": "alpha"})
    project_id = created.json()["result"]["id"]

    # A live-looking record for the session we are about to link: pid = ours.
    run_dir = root / "run" / "mobile"
    run_dir.mkdir(parents=True)
    (run_dir / f"{os.getpid()}.json").write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "kind": "tui",
                "session_id": SESSION_A,
                "conversation_name": "x",
                "cwd": str(root),
                "model_label": "m",
                "control_port": 1,
                "control_key": "0" * 16,
                "heartbeat_at": time.time(),
                "busy": False,
            }
        )
    )

    linked = await client.post(
        f"/v1/desktop/projects/{project_id}/links", json={"session_id": SESSION_A}
    )
    assert linked.status_code == 200
    assert linked.json()["result"]["sessions"] == 1
    assert linked.json()["result"]["live_sessions"] == 1

    detail = await client.get(f"/v1/desktop/projects/{project_id}")
    (link,) = detail.json()["result"]["links"]
    assert link["session_id"] == SESSION_A
    assert link["runtime"]["state"] == "live"
    assert link["exists"] is False and link["todos"] is None and link["subagents"] is None

    bad = await client.post(f"/v1/desktop/projects/{project_id}/links", json={"session_id": "nope"})
    assert bad.status_code == 422

    unlinked = await client.delete(f"/v1/desktop/projects/{project_id}/links/{SESSION_A}")
    assert unlinked.status_code == 200
    assert unlinked.json()["result"]["sessions"] == 0


async def test_the_listing_is_sorted_by_status_then_freshness(api) -> None:
    client, _root = api
    for name, status in (
        ("archived-one", "archived"),
        ("active-old", "active"),
        ("paused", "paused"),
    ):
        await client.post("/v1/desktop/projects", json={"name": name, "status": status})
    # A later edit makes one active row fresher than the other.
    await client.patch("/v1/desktop/projects/active-old", json={"description": "touched"})
    listed = await client.get("/v1/desktop/projects")
    rows = [row["name"] for row in listed.json()["result"]["projects"]]
    assert rows == ["active-old", "paused", "archived-one"]


async def test_a_row_from_a_newer_build_is_readable_but_refuses_mutation(api) -> None:
    client, root = api
    created = await client.post("/v1/desktop/projects", json={"name": "alpha"})
    project_id = created.json()["result"]["id"]
    path = root / "projects" / f"{project_id}.json"
    payload = json.loads(path.read_text())
    payload["schema"] = PROJECT_SCHEMA + 1
    payload["future_field"] = True
    # A linked session, so the unlink route reaches the mutation (and therefore
    # the guard) rather than stopping at its membership check.
    payload["sessions"] = [SESSION_A]
    path.write_text(json.dumps(payload))

    read = await client.get(f"/v1/desktop/projects/{project_id}")
    assert read.status_code == 200  # reads stay lenient

    write = await client.patch(f"/v1/desktop/projects/{project_id}", json={"description": "x"})
    assert write.status_code == 409
    assert write.json()["detail"]["code"] == "project_schema_newer"
    assert "update this build" in write.json()["detail"]["text"]

    # EVERY mutating route answers the same way. These three used to fall
    # through to `errors()`'s generic RuntimeError arm — the guard subclasses
    # RuntimeError — and told the client `503 runtime_unreachable`, a reconnect
    # remedy that can never work (QA round 1, Q1; agent review M1).
    for response in (
        await client.post(
            f"/v1/desktop/projects/{project_id}/links", json={"session_id": "abcdef012345"}
        ),
        await client.delete(f"/v1/desktop/projects/{project_id}/links/{SESSION_A}"),
        await client.request(
            "DELETE", f"/v1/desktop/projects/{project_id}", json={"confirm": "alpha"}
        ),
    ):
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "project_schema_newer", detail
        assert "update this build" in detail["text"]

    # ... and none of them wrote: the row still exists, still at the newer schema.
    still_there = json.loads(path.read_text())
    assert still_there["schema"] == PROJECT_SCHEMA + 1 and still_there["sessions"] == [SESSION_A]


async def test_lock_contention_answers_503(api, monkeypatch) -> None:
    from local_operator.projects import ProjectRegistry, ProjectRegistryLockTimeout

    client, _root = api
    created = await client.post("/v1/desktop/projects", json={"name": "alpha"})
    project_id = created.json()["result"]["id"]

    def refuse(self, *args: Any, **kwargs: Any):
        raise ProjectRegistryLockTimeout("Timed out waiting for the projects registry lock")

    monkeypatch.setattr(ProjectRegistry, "update_project", refuse)
    busy = await client.patch(f"/v1/desktop/projects/{project_id}", json={"description": "x"})
    assert busy.status_code == 503
    assert busy.json()["detail"]["code"] == "project_store_busy"


async def test_requests_without_the_desktop_token_are_refused(api) -> None:
    client, _root = api
    anonymous = await client.get(
        "/v1/desktop/projects",
        headers={"Authorization": f"Bearer {uuid4().hex}"},
    )
    assert anonymous.status_code in (401, 403)


async def test_owner_team_and_title_flow_through_listing_and_detail(api) -> None:
    client, _root = api
    created = await client.post("/v1/desktop/projects", json={"name": "gamma"})
    project_id = created.json()["result"]["id"]

    patched = await client.patch(
        f"/v1/desktop/projects/{project_id}",
        json={"owner": "Damian", "team": "Platform", "title": "Gamma Stream"},
    )
    assert patched.status_code == 200
    result = patched.json()["result"]
    assert (result["owner"], result["team"], result["title"]) == (
        "Damian",
        "Platform",
        "Gamma Stream",
    )

    listed = (await client.get("/v1/desktop/projects")).json()["result"]["projects"][0]
    assert listed["owner"] == "Damian" and listed["title"] == "Gamma Stream"

    detail = (await client.get(f"/v1/desktop/projects/{project_id}")).json()["result"]
    assert detail["project"]["owner"] == "Damian"
    assert detail["project"]["title"] == "Gamma Stream"
    assert detail["project"]["updates"] == []

    cleared = await client.patch(f"/v1/desktop/projects/{project_id}", json={"owner": ""})
    assert cleared.json()["result"]["owner"] is None


async def test_first_update_grace_on_create_detail_and_list(api) -> None:
    from local_operator.projects import stale_after_s

    client, root = api
    created = await client.post("/v1/desktop/projects", json={"name": "new-project"})
    assert created.status_code == 200, created.text
    result = created.json()["result"]
    project_id = result["id"]
    assert result["progress_stale"] is False
    assert result["progress_updated_at"] is None

    async def assert_freshness(stale: bool) -> None:
        detail = await client.get(f"/v1/desktop/projects/{project_id}")
        assert detail.status_code == 200
        project = detail.json()["result"]["project"]
        listing = await client.get("/v1/desktop/projects")
        assert listing.status_code == 200
        summary = listing.json()["result"]["projects"][0]
        for row in (project, summary):
            assert row["id"] == project_id
            assert row["progress_stale"] is stale
            assert row["progress_updated_at"] is None
        assert project["updates"] == []

    await assert_freshness(False)
    path = root / "projects" / f"{project_id}.json"
    stored = json.loads(path.read_text())
    assert stored["created_at"] > 0
    stored["created_at"] = time.time() - stale_after_s(root) - 60
    path.write_text(json.dumps(stored))
    await assert_freshness(True)


async def test_a_progress_write_appends_history_and_settled_rows_never_read_stale(api) -> None:
    client, root = api
    created = await client.post("/v1/desktop/projects", json={"name": "delta"})
    project_id = created.json()["result"]["id"]

    patched = await client.patch(
        f"/v1/desktop/projects/{project_id}", json={"progress": "first", "status": "done"}
    )
    assert patched.json()["result"]["progress_stale"] is False
    row = json.loads((root / "projects" / f"{project_id}.json").read_text())
    assert [update["text"] for update in row["updates"]] == ["first"]
    assert row["updates"][0]["by"] == "operator"
    assert row["updates"][0]["at"].endswith("Z")

    # A settled row never reads stale even once its one line ages out.
    aged = json.loads((root / "projects" / f"{project_id}.json").read_text())
    aged["progress_updated_at"] = 0.0
    (root / "projects" / f"{project_id}.json").write_text(json.dumps(aged))
    summary = (await client.get("/v1/desktop/projects")).json()["result"]["projects"][0]
    assert summary["progress_stale"] is False
    detail = (await client.get(f"/v1/desktop/projects/{project_id}")).json()["result"]
    assert detail["project"]["progress_stale"] is False
    # The history survives the aging — it is the log, not the freshness pair.
    assert [update["text"] for update in detail["project"]["updates"]] == ["first"]


async def test_a_row_written_before_the_new_fields_reads_with_nulls(api) -> None:
    client, root = api
    created = await client.post("/v1/desktop/projects", json={"name": "legacy"})
    project_id = created.json()["result"]["id"]
    path = root / "projects" / f"{project_id}.json"
    payload = json.loads(path.read_text())
    for key in ("owner", "team", "title", "updates"):
        payload.pop(key, None)
    path.write_text(json.dumps(payload))

    detail = await client.get(f"/v1/desktop/projects/{project_id}")
    assert detail.status_code == 200
    project = detail.json()["result"]["project"]
    assert project["owner"] is None and project["team"] is None and project["title"] is None
    assert project["updates"] == []
    listed = (await client.get("/v1/desktop/projects")).json()["result"]["projects"][0]
    assert listed["owner"] is None and listed["title"] is None


def test_status_rank_covers_the_lifecycle_in_order() -> None:
    from local_operator.server.models.desktop_projects import STATUS_RANK

    ordered = [key for key, _ in sorted(STATUS_RANK.items(), key=lambda kv: kv[1])]
    assert ordered == [
        "planning",
        "active",
        "qa",
        "validation",
        "paused",
        "done",
        "archived",
    ]


async def test_the_wire_counts_work_only_and_carries_the_filing_and_refresh(api) -> None:
    """Schema 2 on the wire: the summary's ``sessions``/``live_sessions`` are the
    WORK set (a filing gets its own count), the view carries the ids and each
    link's ``role``, and the refreshed pair crosses while ``progress_stale``
    keeps the content clock's truth (a refresh never clears the badge)."""
    from local_operator.projects import ProjectEdit, ProjectRegistry

    client, root = api
    session_b = "abcdef012345"
    created = await client.post("/v1/desktop/projects", json={"name": "alpha"})
    project_id = created.json()["result"]["id"]

    store = ProjectRegistry(root)
    store.link_session(project_id, SESSION_A)
    store.link_session(project_id, session_b, role="coordination")
    store.update_project(project_id, ProjectEdit(progress="still true"), reporter="operator")
    path = root / "projects" / f"{project_id}.json"
    payload = json.loads(path.read_text())
    payload["progress_updated_at"] = time.time() - 5 * 3600
    path.write_text(json.dumps(payload))
    store = ProjectRegistry(root)  # a fresh reader sees the backdate
    store.refresh_project(project_id, reporter=session_b)

    listed = (await client.get("/v1/desktop/projects")).json()["result"]["projects"]
    summary = next(row for row in listed if row["id"] == project_id)
    assert summary["sessions"] == 1 and summary["live_sessions"] == 0
    assert summary["coordination_sessions"] == 1
    assert summary["progress_stale"] is True
    assert summary["progress_refreshed_at"] is not None
    assert summary["progress_refreshed_by"] == session_b

    detail = (await client.get(f"/v1/desktop/projects/{project_id}")).json()["result"]
    assert detail["project"]["sessions"] == [SESSION_A]
    assert detail["project"]["coordination_sessions"] == [session_b]
    links = {row["session_id"]: row for row in detail["links"]}
    assert links[SESSION_A]["role"] == "work"
    filed = links[session_b]
    assert filed["role"] == "coordination"
    assert filed["runtime"] is None and filed["subagents"] is None and filed["todos"] is None


async def test_search_ranks_echoes_and_stays_ahead_of_a_project_named_search(api) -> None:
    client, _root = api
    await client.post(
        "/v1/desktop/projects", json={"name": "alpha", "description": "payment pipeline"}
    )
    gamma = (await client.post("/v1/desktop/projects", json={"name": "gamma"})).json()["result"][
        "id"
    ]
    await client.patch(
        f"/v1/desktop/projects/{gamma}", json={"title": "Improve ADM Classifier Throughput"}
    )
    # A project NAMED "search" must not swallow the static sibling: the sibling
    # is declared before ``/{key}``, which is the load-bearing order.
    await client.post("/v1/desktop/projects", json={"name": "search"})

    answer = await client.get("/v1/desktop/projects/search", params={"q": "Throughput classifer"})
    assert answer.status_code == 200
    result = answer.json()["result"]
    assert result["query"] == "Throughput classifer"  # the echo the client checks
    assert result["count"] == len(result["projects"]) == 1
    (hit,) = result["projects"]
    assert hit["id"] == gamma and hit["fields"] == ["name"]
    assert hit["name"] == "Improve ADM Classifier Throughput"  # the display name
    assert hit["score"] == 16.0  # 2 tokens x 8; the phrase is not contiguous


async def test_search_bounds_echo_and_the_empty_query_pass_through(api) -> None:
    client, _root = api
    await client.post("/v1/desktop/projects", json={"name": "alpha"})
    await client.post("/v1/desktop/projects", json={"name": "beta"})

    too_long = await client.get("/v1/desktop/projects/search", params={"q": "x" * 257})
    assert too_long.status_code == 422
    low = await client.get("/v1/desktop/projects/search", params={"limit": 0})
    assert low.status_code == 422
    high = await client.get("/v1/desktop/projects/search", params={"limit": 201})
    assert high.status_code == 422
    edge = await client.get("/v1/desktop/projects/search", params={"q": "x", "limit": 200})
    assert edge.status_code == 200

    empty = (await client.get("/v1/desktop/projects/search", params={"q": "  "})).json()["result"]
    listing = (await client.get("/v1/desktop/projects")).json()["result"]["projects"]
    # The empty box is not a search: every row, in the LISTING's own order.
    assert [hit["id"] for hit in empty["projects"]] == [row["id"] for row in listing]
    assert empty["query"] == "  "
    assert all(hit["score"] == 0.0 and hit["fields"] == [] for hit in empty["projects"])


async def test_search_limit_truncates_after_ranking(api) -> None:
    client, _root = api
    for index in range(4):
        await client.post(
            "/v1/desktop/projects", json={"name": f"proj-{index}", "description": "keyword"}
        )
    result = (
        await client.get("/v1/desktop/projects/search", params={"q": "keyword", "limit": 2})
    ).json()["result"]
    assert result["count"] == len(result["projects"]) == 2


async def test_timeline_is_one_document_with_derived_statuses(api) -> None:
    client, _root = api
    alpha = (await client.post("/v1/desktop/projects", json={"name": "alpha"})).json()["result"][
        "id"
    ]
    beta = (await client.post("/v1/desktop/projects", json={"name": "beta"})).json()["result"]["id"]
    for body in (
        {"name": "beta cut", "target_date": "2099-01-01"},
        {"name": "audit", "target_date": "2020-01-01"},
        {"name": "ship", "completed": True},
    ):
        added = await client.post(f"/v1/desktop/projects/{alpha}/milestones", json=body)
        assert added.status_code == 200

    doc = (await client.get("/v1/desktop/projects/timeline")).json()["result"]
    entries = {entry["id"]: entry for entry in doc["projects"]}
    assert set(entries) == {alpha, beta}
    assert entries[beta]["milestones"] == []  # every row appears, empty list included
    statuses = {m["name"]: m["status"] for m in entries[alpha]["milestones"]}
    assert statuses == {"beta cut": "upcoming", "audit": "overdue", "ship": "completed"}

    listing = (await client.get("/v1/desktop/projects")).json()["result"]["projects"]
    assert [entry["id"] for entry in doc["projects"]] == [row["id"] for row in listing]

    # The same derived status the milestone routes answer with: one rule.
    detail = (await client.get(f"/v1/desktop/projects/{alpha}")).json()["result"]["project"]
    detail_status = {m["name"]: m["status"] for m in detail["milestones"]}
    assert detail_status["audit"] == statuses["audit"] == "overdue"


async def test_the_two_new_reads_run_off_the_event_loop(api, monkeypatch) -> None:
    """Structural, not timing: both handlers hand store work to ``to_thread``.

    Records the thread inside the real call each route makes and asserts it is
    never the loop thread — the same shape as the repo's maintenance-callback
    spy; it fails deterministically the day a handler drops its
    ``asyncio.to_thread``.
    """

    client, _root = api
    await client.post("/v1/desktop/projects", json={"name": "alpha", "description": "keyword"})

    loop_thread = threading.get_ident()
    search_threads: list[int] = []
    timeline_threads: list[int] = []
    real_search = desktop_projects.search_projects
    real_entry = desktop_projects.project_timeline_entry

    def spy_search(rows, query, *, limit=None):
        search_threads.append(threading.get_ident())
        return real_search(rows, query, limit=limit)

    def spy_entry(project):
        timeline_threads.append(threading.get_ident())
        return real_entry(project)

    monkeypatch.setattr(desktop_projects, "search_projects", spy_search)
    monkeypatch.setattr(desktop_projects, "project_timeline_entry", spy_entry)

    search = await client.get("/v1/desktop/projects/search", params={"q": "keyword"})
    timeline = await client.get("/v1/desktop/projects/timeline")
    assert search.status_code == 200 and timeline.status_code == 200
    # Per route: each spy must have run, and each must have run off the loop —
    # a bare ``assert seen`` would let one route carry the other.
    assert search_threads, "the search route stopped calling search_projects"
    assert timeline_threads, "the timeline route stopped calling project_timeline_entry"
    assert all(ident != loop_thread for ident in search_threads)
    assert all(ident != loop_thread for ident in timeline_threads)


# ---------------------------------------------------------------------------
# The deliberate force-close door: `force_done` on PATCH and the dedicated
# `project_done_incomplete` refusal. Before it, the done gate's sentence told the
# caller to "pass force_done=true" while `ProjectPatch` (extra="forbid") 422'd
# that very field, so no desktop client could ever close over open milestones.
# ---------------------------------------------------------------------------

OPEN_MILESTONE_SENTENCE = (
    "cannot set status 'done': 1 milestone still incomplete ('open ms') — "
    "complete them, or pass force_done=true to close with them open"
)


async def _project_with_open_milestone(client, name: str = "closing") -> str:
    """A project holding one OPEN, overdue milestone and one completed one."""
    created = await client.post("/v1/desktop/projects", json={"name": name})
    project_id = created.json()["result"]["id"]
    for body in (
        {"name": "open ms", "target_date": "2020-01-01"},
        {"name": "shipped ms", "completed": True},
    ):
        added = await client.post(f"/v1/desktop/projects/{project_id}/milestones", json=body)
        assert added.status_code == 200
    return project_id


async def test_done_over_open_milestones_is_the_dedicated_422(api) -> None:
    client, root = api
    project_id = await _project_with_open_milestone(client)

    refused = await client.patch(f"/v1/desktop/projects/{project_id}", json={"status": "done"})

    assert refused.status_code == 422
    # The machine code, the byte-identical sentence, and the names to list.
    # E2a: the sentence rides `text` on the message envelope.
    body = refused.json()["detail"]
    assert body["code"] == "project_done_incomplete"
    assert body["text"] == OPEN_MILESTONE_SENTENCE
    assert body["incomplete"] == ["open ms"]
    # Refused means refused: nothing was written.
    row = json.loads((root / "projects" / f"{project_id}.json").read_text())
    assert row["status"] == "active" and row["completed_at"] is None


async def test_force_done_closes_over_open_milestones_and_says_so(api) -> None:
    client, root = api
    project_id = await _project_with_open_milestone(client)

    forced = await client.patch(
        f"/v1/desktop/projects/{project_id}", json={"status": "done", "force_done": True}
    )

    assert forced.status_code == 200
    result = forced.json()["result"]
    assert result["status"] == "done"
    assert result["completed_at"] is not None
    assert result["milestones_total"] == 2 and result["milestones_completed"] == 1
    # The store records nothing about a forced close; this flag is the client's
    # only trace of it (see ProjectPatched).
    assert result["forced_done"] is True

    # The side effect on disk: closed, stamped, milestones STILL open, and the
    # request flag was never persisted as a row field.
    row = json.loads((root / "projects" / f"{project_id}.json").read_text())
    assert row["status"] == "done" and row["completed_at"] == result["completed_at"]
    by_name = {m["name"]: m for m in row["milestones"]}
    assert by_name["open ms"].get("completed_at") is None
    assert by_name["shipped ms"]["completed_at"] is not None
    assert "force_done" not in row and "forced_done" not in row


async def test_force_done_is_a_no_op_unless_it_actually_forced(api) -> None:
    client, _root = api
    project_id = await _project_with_open_milestone(client)

    # Not a done transition: the flag does nothing and is not an error.
    other = await client.patch(
        f"/v1/desktop/projects/{project_id}", json={"status": "paused", "force_done": True}
    )
    assert other.status_code == 200
    assert other.json()["result"]["status"] == "paused"
    assert other.json()["result"]["forced_done"] is False

    # An explicit false is the default: the gate still refuses.
    off = await client.patch(
        f"/v1/desktop/projects/{project_id}", json={"status": "done", "force_done": False}
    )
    assert off.status_code == 422
    assert off.json()["detail"]["code"] == "project_done_incomplete"

    # Nothing open: force_done is harmless and the close is NOT reported forced.
    clean = await client.post("/v1/desktop/projects", json={"name": "all-shipped"})
    clean_id = clean.json()["result"]["id"]
    await client.post(
        f"/v1/desktop/projects/{clean_id}/milestones", json={"name": "m", "completed": True}
    )
    closed = await client.patch(
        f"/v1/desktop/projects/{clean_id}", json={"status": "done", "force_done": True}
    )
    assert closed.status_code == 200
    assert closed.json()["result"]["status"] == "done"
    assert closed.json()["result"]["forced_done"] is False


async def test_done_without_the_flag_is_untouched_when_nothing_is_open(api) -> None:
    client, _root = api
    bare = await client.post("/v1/desktop/projects", json={"name": "no-plan"})
    bare_id = bare.json()["result"]["id"]
    closed = await client.patch(f"/v1/desktop/projects/{bare_id}", json={"status": "done"})
    assert closed.status_code == 200
    assert closed.json()["result"]["forced_done"] is False

    complete = await client.post("/v1/desktop/projects", json={"name": "complete-plan"})
    complete_id = complete.json()["result"]["id"]
    await client.post(
        f"/v1/desktop/projects/{complete_id}/milestones", json={"name": "m", "completed": True}
    )
    closed = await client.patch(f"/v1/desktop/projects/{complete_id}", json={"status": "done"})
    assert closed.status_code == 200 and closed.json()["result"]["status"] == "done"


@pytest.mark.parametrize("bad", ["yes", "true", 1, None, []])
async def test_force_done_must_be_a_real_boolean(api, bad) -> None:
    """The flag overrides a safety check, so only a JSON boolean arms it."""
    client, root = api
    project_id = await _project_with_open_milestone(client)
    refused = await client.patch(
        f"/v1/desktop/projects/{project_id}", json={"status": "done", "force_done": bad}
    )
    assert refused.status_code == 422
    row = json.loads((root / "projects" / f"{project_id}.json").read_text())
    assert row["status"] == "active"


async def test_unknown_patch_fields_are_still_refused(api) -> None:
    client, _root = api
    project_id = await _project_with_open_milestone(client)
    refused = await client.patch(
        f"/v1/desktop/projects/{project_id}", json={"status": "done", "forced": True}
    )
    assert refused.status_code == 422


async def test_the_force_done_capability_is_its_own_key(api) -> None:
    client, _root = api
    caps = await client.get("/v1/capabilities")
    features: dict[str, Any] = caps.json()["result"]["features"]
    assert features["projects_force_done"] == 1
    # Not a bump of `projects`: an older renderer must keep reading 2.
    assert features["projects"] == 2


async def test_the_listing_rows_do_not_grow_the_patch_only_flag(api) -> None:
    client, _root = api
    project_id = await _project_with_open_milestone(client)
    await client.patch(
        f"/v1/desktop/projects/{project_id}", json={"status": "done", "force_done": True}
    )
    row = (await client.get("/v1/desktop/projects")).json()["result"]["projects"][0]
    assert "forced_done" not in row


async def test_forced_done_is_true_only_for_the_call_that_made_the_transition(api) -> None:
    """Review F1 / QA Q1: `forced_done` means "THIS call closed the project over
    open work". A re-send, a double-click, or a flag riding an unrelated edit on
    an already-closed row must answer false, or a client toasting "closed with N
    open" would repeat the notice on every later edit."""
    client, _root = api
    project_id = await _project_with_open_milestone(client)
    url = f"/v1/desktop/projects/{project_id}"

    first = await client.patch(url, json={"status": "done", "force_done": True})
    assert first.json()["result"]["forced_done"] is True

    for body in (
        {"status": "done", "force_done": True},  # re-send / double-click
        {"force_done": True},  # the flag alone
        {"progress": "wrapped up", "force_done": True},  # an unrelated edit
    ):
        again = await client.patch(url, json=body)
        assert again.status_code == 200, body
        result = again.json()["result"]
        assert result["status"] == "done" and result["forced_done"] is False, body

    # Reopen and close over the same open milestone again: a NEW transition, so
    # the force is real again.
    assert (await client.patch(url, json={"status": "paused"})).json()["result"]["status"] == (
        "paused"
    )
    reclosed = await client.patch(url, json={"status": "done", "force_done": True})
    assert reclosed.json()["result"]["forced_done"] is True


def _write_paged_row(
    root: Path, project_id: str, name: str, *, stamp_ns: int, **fields: Any
) -> None:
    """Write one valid row straight into the route's store with a stated mtime."""
    from local_operator.projects import Project

    projects_dir = root / "projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
    row = Project(id=project_id, name=name, **fields)
    path = projects_dir / f"{project_id}.json"
    path.write_text(json.dumps(row.model_dump(mode="json", by_alias=True)))
    os.utime(path, ns=(stamp_ns, stamp_ns))


async def test_a_paged_store_is_declared_and_every_row_stays_addressable(api, monkeypatch) -> None:
    """M1: listing/search/timeline declare the page; ``show`` resolves past it.

    The desktop client is told the set is partial (``total_rows`` / ``loaded_rows``
    / ``truncated``) AND that a row it cannot see is still reachable: the detail
    route resolves through the disk-backed by-id/by-name lookups.
    """
    from local_operator import projects as projects_module

    client, root = api
    monkeypatch.setattr(projects_module, "_MAX_ROWS", 1)
    _write_paged_row(root, "aaa-dormant", "dormant-row", stamp_ns=1_700_000_000_000_000_000)
    _write_paged_row(root, "zzz-live", "live-row", stamp_ns=1_700_000_001_000_000_000)

    listed = (await client.get("/v1/desktop/projects")).json()["result"]
    assert [row["id"] for row in listed["projects"]] == ["zzz-live"]
    assert (listed["total_rows"], listed["loaded_rows"], listed["truncated"]) == (2, 1, True)

    by_name = await client.get("/v1/desktop/projects/dormant-row")
    assert by_name.status_code == 200
    assert by_name.json()["result"]["project"]["id"] == "aaa-dormant"
    by_id = await client.get("/v1/desktop/projects/aaa-dormant")
    assert by_id.status_code == 200

    # An EXACT name past the page is still found: the ranking is page-scoped, the
    # by-name lookup is not, so this is the false absence the PR exists to end.
    searched = (
        await client.get("/v1/desktop/projects/search", params={"q": "dormant-row"})
    ).json()["result"]
    assert searched["count"] == 1
    assert [row["id"] for row in searched["projects"]] == ["aaa-dormant"]
    assert (searched["total_rows"], searched["loaded_rows"], searched["truncated"]) == (2, 1, True)

    # A query that matches nothing on the page still declares the page it ranked.
    missed = (
        await client.get("/v1/desktop/projects/search", params={"q": "no-such-project"})
    ).json()["result"]
    assert missed["count"] == 0
    assert (missed["total_rows"], missed["loaded_rows"], missed["truncated"]) == (2, 1, True)

    timeline = (await client.get("/v1/desktop/projects/timeline")).json()["result"]
    assert [row["id"] for row in timeline["projects"]] == ["zzz-live"]
    assert (timeline["total_rows"], timeline["loaded_rows"], timeline["truncated"]) == (2, 1, True)


async def test_a_page_fuzzy_hit_does_not_hide_an_exact_name_past_the_page(api, monkeypatch) -> None:
    """M3: searching "hiring" must not return only "hiring-2026".

    A page fuzzy hit used to suppress the disk-backed exact-name arm entirely, so
    the row the user actually named stayed invisible precisely when the page
    held a near neighbour.
    """
    from local_operator import projects as projects_module

    client, root = api
    monkeypatch.setattr(projects_module, "_MAX_ROWS", 1)
    _write_paged_row(root, "aaa-dormant", "hiring", stamp_ns=1_700_000_000_000_000_000)
    _write_paged_row(root, "zzz-live", "hiring-2026", stamp_ns=1_700_000_001_000_000_000)

    searched = (await client.get("/v1/desktop/projects/search", params={"q": "hiring"})).json()[
        "result"
    ]

    assert [row["id"] for row in searched["projects"]][0] == "aaa-dormant"
    assert {row["id"] for row in searched["projects"]} == {"aaa-dormant", "zzz-live"}
    assert searched["truncated"] is True


async def test_a_whole_store_search_does_not_scan_the_disk_for_a_miss(api, monkeypatch) -> None:
    """M4: on a whole store the by-name scan can never add a hit, so skip it."""
    client, _root = api
    await client.post("/v1/desktop/projects", json={"name": "alpha"})
    calls: list[str] = []
    original = ProjectRegistry.get_project_by_name

    def probe(self: ProjectRegistry, name: str) -> Any:
        calls.append(name)
        return original(self, name)

    monkeypatch.setattr(ProjectRegistry, "get_project_by_name", probe)
    missed = await client.get("/v1/desktop/projects/search", params={"q": "nothing-here"})

    assert missed.json()["result"]["count"] == 0
    assert missed.json()["result"]["truncated"] is False
    assert calls == []


# ---------------------------------------------------------------------------
# GET /v1/desktop/sessions/{session_id}/projects — the chat view's reverse
# lookup. Rows must be the listing's own shape and order (the tab opens the
# same detail view the board does), membership is either link list, and a
# session the store has never seen is "no projects", not an error.
# ---------------------------------------------------------------------------

SESSION_B = "0123456789ab"


async def test_session_projects_lists_linked_rows_in_listing_order(api) -> None:
    client, root = api
    ids: dict[str, str] = {}
    for name in ("done-one", "active-one", "unlinked-one", "filed-one"):
        created = await client.post("/v1/desktop/projects", json={"name": name})
        ids[name] = created.json()["result"]["id"]
    await client.patch(f"/v1/desktop/projects/{ids['done-one']}", json={"status": "done"})
    await client.patch(f"/v1/desktop/projects/{ids['active-one']}", json={"status": "active"})
    for name in ("done-one", "active-one"):
        linked = await client.post(
            f"/v1/desktop/projects/{ids[name]}/links", json={"session_id": SESSION_A}
        )
        assert linked.status_code == 200
    # A coordination ("filed by") link is still membership for this read.
    ProjectRegistry(root).link_session(ids["filed-one"], SESSION_A, role="coordination")

    answer = await client.get(f"/v1/desktop/sessions/{SESSION_A}/projects")
    assert answer.status_code == 200
    result = answer.json()["result"]
    assert result["session_id"] == SESSION_A
    names = [row["name"] for row in result["projects"]]
    assert "unlinked-one" not in names
    # Exactly the listing's order, restricted to the linked rows.
    listing = await client.get("/v1/desktop/projects")
    listing_rows = listing.json()["result"]["projects"]
    expected = [row for row in listing_rows if row["name"] != "unlinked-one"]
    assert result["projects"] == expected
    assert names.index("active-one") < names.index("done-one")


async def test_session_projects_is_empty_for_unlinked_and_unknown_sessions(api) -> None:
    client, _root = api
    created = await client.post("/v1/desktop/projects", json={"name": "alpha"})
    project_id = created.json()["result"]["id"]
    await client.post(f"/v1/desktop/projects/{project_id}/links", json={"session_id": SESSION_A})

    for session_id in (SESSION_B, "ffffffffffff"):
        answer = await client.get(f"/v1/desktop/sessions/{session_id}/projects")
        assert answer.status_code == 200
        assert answer.json()["result"] == {
            "session_id": session_id,
            "projects": [],
            "total_rows": 1,
            "loaded_rows": 1,
            "truncated": False,
        }

    # Unlinking empties it again: the read is live, not a cached index.
    await client.delete(f"/v1/desktop/projects/{project_id}/links/{SESSION_A}")
    after = await client.get(f"/v1/desktop/sessions/{SESSION_A}/projects")
    assert after.json()["result"]["projects"] == []


@pytest.mark.parametrize("bad", ["nope", "ABCDEF012345", "0123456789abc"])
async def test_session_projects_refuses_malformed_ids(api, bad: str) -> None:
    """A single path segment that only the pattern can refuse is exactly a 422."""
    client, _root = api
    refused = await client.get(f"/v1/desktop/sessions/{bad}/projects")
    assert refused.status_code == 422
    assert refused.json().get("result") is None


@pytest.mark.parametrize("bad", ["..%2F..%2Fetc", "0123456789a%2F"])
async def test_session_projects_refuses_traversal_shaped_ids(api, bad: str) -> None:
    # An encoded slash may decode before routing and fail to match the route at
    # all (404) rather than reach the pattern (422). Either way no handler ran
    # and nothing was read for that id.
    client, _root = api
    refused = await client.get(f"/v1/desktop/sessions/{bad}/projects")
    assert refused.status_code in (404, 422)
    assert refused.json().get("result") is None


async def test_session_projects_returns_links_past_the_recency_page(api, monkeypatch) -> None:
    """Q1: a linked row that aged off the page is still in the chat's tab.

    The board is page-scoped by design; the chat tab's contract is ANY linked
    project. Two dormant rows are linked (one work link, one coordination
    link), one dormant row only MENTIONS the id in its description (the
    substring prefilter must not admit it), and newer rows fill the page.
    """
    from local_operator import projects as projects_module

    client, root = api
    monkeypatch.setattr(projects_module, "_MAX_ROWS", 2)
    base = 1_700_000_000_000_000_000
    _write_paged_row(
        root, "old-work", "old-work", stamp_ns=base, sessions=[SESSION_A], updated_at=1.0
    )
    _write_paged_row(
        root,
        "old-filed",
        "old-filed",
        stamp_ns=base + 1,
        coordination_sessions=[SESSION_A],
        updated_at=2.0,
    )
    _write_paged_row(
        root, "old-mention", "old-mention", stamp_ns=base + 2, description=f"see {SESSION_A}"
    )
    _write_paged_row(
        root, "new-linked", "new-linked", stamp_ns=base + 10, sessions=[SESSION_A], updated_at=3.0
    )
    _write_paged_row(root, "new-other", "new-other", stamp_ns=base + 11, sessions=[SESSION_B])

    listed = (await client.get("/v1/desktop/projects")).json()["result"]
    assert {row["id"] for row in listed["projects"]} == {"new-linked", "new-other"}

    answer = await client.get(f"/v1/desktop/sessions/{SESSION_A}/projects")
    assert answer.status_code == 200
    result = answer.json()["result"]
    ids = [row["id"] for row in result["projects"]]
    assert sorted(ids) == ["new-linked", "old-filed", "old-work"]
    # Listing order (status rank, then newest first) across page and off-page.
    assert ids == ["new-linked", "old-filed", "old-work"]
    assert (result["total_rows"], result["loaded_rows"], result["truncated"]) == (5, 2, True)

    # The other session's only link is on the page; nothing off-page leaks in.
    other = (await client.get(f"/v1/desktop/sessions/{SESSION_B}/projects")).json()["result"]
    assert [row["id"] for row in other["projects"]] == ["new-other"]


async def test_session_projects_requires_the_desktop_token(api) -> None:
    client, _root = api
    refused = await client.get(
        f"/v1/desktop/sessions/{SESSION_A}/projects", headers={"Authorization": "Bearer wrong"}
    )
    assert refused.status_code in (401, 403)


async def test_the_projects_by_session_capability_is_desktop_only(api) -> None:
    from local_operator.server.features import DESKTOP_ONLY_FEATURES

    client, _root = api
    caps = await client.get("/v1/capabilities")
    features: dict[str, Any] = caps.json()["result"]["features"]
    assert features["projects_by_session"] == 1
    assert features["projects"] == 2
    # The phone relay serves no per-session lookup, so it must not republish it.
    assert "projects_by_session" in DESKTOP_ONLY_FEATURES
