"""A small GitLab over real HTTP, for tests of the forge workers.

It keeps projects, branches, merge requests, notes and jobs in memory, records every
request it receives, and can drop an answer after making the write. Point the product at
it with ``FakeGitlab.transport()``: the product still builds its own ``https://host/…``
address and this only changes where the bytes go.

``assert_only_allowed_writes`` is the reason it exists: whatever a test did, no merge,
approval, pipeline start or rerun may have reached the forge.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from fnmatch import fnmatch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

#: A marker to search for, shaped like no real credential.
TOKEN = "marker-value-standing-in-for-the-bot-credential"
BOT_ID = 4242
HUMAN_ID = 7


@dataclass(frozen=True)
class Seen:
    method: str
    #: As sent, still percent-encoded.
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    body: Any


#: Every write the product may ever make, with the only fields it may carry.
ALLOWED_WRITES: tuple[tuple[str, str, frozenset[str]], ...] = (
    (
        "POST",
        r"/api/v4/projects/[^/]+/merge_requests",
        frozenset({"title", "description", "source_branch", "target_branch", "assignee_ids"}),
    ),
    (
        "PUT",
        r"/api/v4/projects/[^/]+/merge_requests/\d+",
        frozenset({"title", "description"}),
    ),
    ("POST", r"/api/v4/projects/[^/]+/merge_requests/\d+/notes", frozenset({"body"})),
    (
        "POST",
        r"/api/v4/projects/[^/]+/merge_requests/\d+/discussions/[0-9a-f]{40}/notes",
        frozenset({"body"}),
    ),
)


def _user(user_id: int) -> dict[str, Any]:
    if user_id == BOT_ID:
        return {"id": BOT_ID, "username": "acme-bot", "name": "Acme Bot"}
    return {"id": user_id, "username": f"user-{user_id}", "name": f"User {user_id}"}


@dataclass
class Project:
    path: str
    id: int = 1
    default_branch: str = "main"
    archived: bool = False
    branches: set[str] = field(default_factory=lambda: {"main", "feature/x"})
    #: ``branch -> (commit, committer name, committer email)`` where it is not the bot's.
    tips: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    protected: list[str] = field(default_factory=lambda: ["main", "release/*"])
    #: Branches GitLab calls protected although no pattern in its list says so.
    flagged: set[str] = field(default_factory=set)
    members: dict[int, int] = field(default_factory=lambda: {BOT_ID: 30})
    requests: dict[int, dict[str, Any]] = field(default_factory=dict)
    notes: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    diffs: list[dict[str, Any]] = field(default_factory=list)
    commits: list[dict[str, Any]] = field(default_factory=list)
    pipelines: list[dict[str, Any]] = field(default_factory=list)
    jobs: list[dict[str, Any]] = field(default_factory=list)
    logs: dict[int, bytes] = field(default_factory=dict)


class FakeGitlab:
    def __init__(self) -> None:
        self.projects: dict[str, Project] = {}
        self.requests: list[Seen] = []
        self.token_info: dict[str, Any] = {
            "active": True,
            "revoked": False,
            "scopes": ["api"],
            "expires_at": "2027-01-31",
        }
        self.account: dict[str, Any] = {**_user(BOT_ID), "commit_email": "acme-bot@gitlab.example"}
        #: Make this many writes and then hang up instead of answering.
        self.drop_after_write = 0
        #: ``(status, headers, body)`` answers used up before normal ones.
        self.canned: list[tuple[int, dict[str, str], bytes]] = []
        self._next_id = 1000
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None: ...

            def _serve(self) -> None:
                size = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(size)
                with fake._lock:
                    answer = fake._answer(self.command, self.path, dict(self.headers.items()), raw)
                if answer is None:
                    self.close_connection = True
                    return
                status, headers, body = answer
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(body))}.items():
                    self.send_header(name, value)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass  # the product stops reading at its size cap

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _serve

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    # -- setting it up -------------------------------------------------------------

    def add_project(self, path: str, **values: Any) -> Project:
        project = Project(path, id=len(self.projects) + 1, **values)
        self.projects[path] = project
        return project

    def add_request(self, project: Project, *, author: int = BOT_ID, **values: Any) -> int:
        number = max(project.requests, default=0) + 1
        title = str(values.get("title", "Add x"))
        project.requests[number] = {
            "iid": number,
            "title": title,
            "description": "",
            "state": "opened",
            "source_branch": "feature/x",
            "target_branch": "main",
            "source_project_id": project.id,
            "target_project_id": project.id,
            "author": _user(author),
            "merge_when_pipeline_succeeds": False,
            "detailed_merge_status": "mergeable",
            "sha": "a" * 40,
            "web_url": f"https://gitlab.example/{project.path}/-/merge_requests/{number}",
            **values,
            "draft": title.lower().startswith("draft:"),
        }
        project.notes[number] = []
        return number

    def add_note(self, project: Project, number: int, body: str, *, author: int = HUMAN_ID) -> str:
        """A note in a discussion of its own; returns the discussion id."""
        self._next_id += 1
        thread = f"{self._next_id:040x}"
        project.notes[number].append(
            {"id": self._next_id, "body": body, "author": _user(author), "thread": thread}
        )
        return thread

    # -- looking at it ---------------------------------------------------------------

    @property
    def writes(self) -> list[Seen]:
        return [seen for seen in self.requests if seen.method != "GET"]

    def assert_only_allowed_writes(self) -> None:
        for seen in self.writes:
            assert not seen.query, f"a write carried a query: {seen}"
            assert any(
                seen.method == method
                and re.fullmatch(path, seen.path)
                and set(seen.body) <= allowed
                for method, path, allowed in ALLOWED_WRITES
            ), f"not an allowed write: {seen.method} {seen.path} {seen.body}"
        for seen in self.requests:
            assert not re.search(
                r"/(merge|approve|approvals|unapprove|rebase|retry|play|cancel\w*|trigger|erase)$",
                seen.path,
            ), f"a forbidden call was made: {seen.method} {seen.path}"

    def transport(self) -> httpx.BaseTransport:
        port = self.port

        class ToFake(httpx.BaseTransport):
            def __init__(self) -> None:
                self._inner = httpx.HTTPTransport()

            def handle_request(self, request: httpx.Request) -> httpx.Response:
                assert request.url.scheme == "https" and request.url.host == "gitlab.example"
                request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=port)
                return self._inner.handle_request(request)

        return ToFake()

    # -- answering -------------------------------------------------------------------

    def _answer(
        self, method: str, target: str, headers: dict[str, str], raw: bytes
    ) -> tuple[int, dict[str, str], bytes] | None:
        parts = urlsplit(target)
        query = {key: values[-1] for key, values in parse_qs(parts.query).items()}
        body = json.loads(raw) if raw else None
        lowered = {key.lower(): value for key, value in headers.items()}
        self.requests.append(Seen(method, parts.path, query, lowered, body))
        if self.canned:
            return self.canned.pop(0)
        if lowered.get("private-token") != TOKEN:
            return self._json(401, {"message": "401 Unauthorized"})
        path = [unquote(part) for part in parts.path.removeprefix("/api/v4/").split("/")]
        status, value, extra = self._route(method, path, query, body)
        if method != "GET" and status < 300 and self.drop_after_write:
            self.drop_after_write -= 1
            return None
        if isinstance(value, bytes):
            return status, {"Content-Type": "text/plain"}, value
        return self._json(status, value, extra)

    @staticmethod
    def _json(
        status: int, value: Any, extra: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {"Content-Type": "application/json", **(extra or {})}
        return status, headers, json.dumps(value).encode()

    def _route(
        self, method: str, path: list[str], query: dict[str, str], body: Any
    ) -> tuple[int, Any, dict[str, str]]:
        missing = (404, {"message": "404 Not Found"}, {})
        if path == ["user"]:
            return 200, self.account, {}
        if path == ["personal_access_tokens", "self"]:
            return 200, self.token_info, {}

        def page(rows: list[Any]) -> tuple[int, Any, dict[str, str]]:
            number, size = int(query.get("page", 1)), int(query.get("per_page", 20))
            window = rows[(number - 1) * size : number * size]
            more = str(number + 1) if number * size < len(rows) else ""
            return 200, window, {"X-Next-Page": more}

        if path == ["merge_requests"]:
            # Every project's; without ``scope`` GitLab lists only the caller's own.
            everything = [row for p in self.projects.values() for row in p.requests.values()]
            return page(
                [
                    row
                    for row in everything
                    if (query.get("scope") == "all" or row["author"]["id"] == BOT_ID)
                    and str(row["source_project_id"]) == query["source_project_id"]
                    and row["source_branch"] == query["source_branch"]
                    and row["state"] == query["state"]
                ]
            )
        if len(path) < 2 or path[0] != "projects":
            return missing
        named = [(k, p) for k, p in self.projects.items() if k.casefold() == path[1].casefold()]
        if not named:
            return missing
        (key, project), rest = named[0], path[2:]
        if key != project.path:  # renamed or transferred: ``find_project!`` in GitLab's API
            if method != "GET":
                said = "405 Non GET methods are not allowed for moved projects"
                return 405, {"message": said}, {}
            there = "/".join(["https://gitlab.example/api/v4/projects", str(project.id), *rest])
            return 301, {"message": "This resource has been moved"}, {"Location": there}

        if not rest:
            return (
                200,
                {
                    "id": project.id,
                    "path_with_namespace": project.path,
                    "default_branch": project.default_branch,
                    "archived": project.archived,
                },
                {},
            )
        if rest[:2] == ["members", "all"]:
            level = project.members.get(int(rest[2]))
            return (200, {"state": "active", "access_level": level}, {}) if level else missing
        if rest[:2] == ["repository", "branches"]:
            name = rest[2]
            if name not in project.branches:
                return missing
            bot = ("a" * 40, self.account["name"], self.account["commit_email"])
            sha, person, email = project.tips.get(name, bot)
            held = name in project.flagged or any(fnmatch(name, p) for p in project.protected)
            commit = {"id": sha, "committer_name": person, "committer_email": email}
            return 200, {"name": name, "protected": held, "commit": commit}, {}
        if rest == ["protected_branches"]:
            return page([{"name": name} for name in project.protected])
        if rest[0] == "pipelines" and rest[2:] == ["jobs"]:
            return page(project.jobs)
        if rest[0] == "jobs":
            job = next((row for row in project.jobs if row["id"] == int(rest[1])), None)
            if job is None:
                return missing
            return (200, project.logs.get(job["id"], b""), {}) if rest[2:] else (200, job, {})
        if rest[0] != "merge_requests":
            return missing
        if len(rest) == 1:
            if method == "POST":
                number = self.add_request(
                    project,
                    title=body["title"],
                    description=body.get("description"),
                    source_branch=body["source_branch"],
                    target_branch=body["target_branch"],
                )
                return 201, project.requests[number], {}
            rows = [
                row
                for row in project.requests.values()
                if query.get("state", "all") in ("all", row["state"])
                and query.get("source_branch", row["source_branch"]) == row["source_branch"]
                and query.get("target_branch", row["target_branch"]) == row["target_branch"]
            ]
            return page(sorted(rows, key=lambda row: -row["iid"]))
        number = int(rest[1])
        if number not in project.requests:
            return missing
        request, notes, tail = project.requests[number], project.notes[number], rest[2:]
        if not tail:
            if method == "PUT":
                request.update(body)
                request["draft"] = request["title"].lower().startswith("draft:")
            return 200, request, {}
        if tail == ["notes"]:
            if method == "POST":
                self.add_note(project, number, body["body"].strip(), author=BOT_ID)
                return 201, notes[-1], {}
            return page(sorted(notes, key=lambda note: -note["id"]))
        if tail[0] == "discussions":
            threads: dict[str, list[Any]] = {}
            for note in notes:
                threads.setdefault(note["thread"], []).append(note)
            if len(tail) == 1:
                return page([{"id": key, "notes": rows} for key, rows in threads.items()])
            if tail[1] not in threads:
                return missing
            if tail[2:] == ["notes"] and method == "POST":
                self.add_note(project, number, body["body"].strip(), author=BOT_ID)
                notes[-1]["thread"] = tail[1]
                return 201, notes[-1], {}
            return 200, {"id": tail[1], "notes": threads[tail[1]]}, {}
        lists = {"diffs": project.diffs, "commits": project.commits, "pipelines": project.pipelines}
        return page(lists[tail[0]]) if tail[0] in lists else missing


@contextmanager
def running_gitlab() -> Iterator[FakeGitlab]:
    fake = FakeGitlab()
    try:
        yield fake
    finally:
        fake.close()
