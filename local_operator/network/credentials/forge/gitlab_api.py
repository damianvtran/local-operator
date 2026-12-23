"""GitLab as one worker sees it: the fixed calls behind the request verbs.

Every method here is one named operation with its method, path and body written out.
There is deliberately no call that merges, approves, cancels or sets auto-merge, starts
or retries a pipeline, or changes a request's state, so no caller can reach one.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.network.credentials.forge import facts, workers
from local_operator.network.credentials.forge.api import ForgeHttp, StatusRefusal
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.gate import canonical_repo

if TYPE_CHECKING:
    import httpx

    from local_operator.network.credentials.forge.workers import ForgeWorker

#: GitLab's access levels: Developer may push branches and open requests.
DEVELOPER = 30

#: List calls whose whole answer is needed stop here and refuse: a rule decided on part
#: of a list is a rule that can be passed by making the list longer.
_COMPLETE_PAGES = 20
_FULL_PAGE = 100

#: The prefixes GitLab reads as "draft"; its API has no separate field to write.
_DRAFT = re.compile(r"\s*(?:(?:\[draft\]|\(draft\)|draft:)\s*)+", re.IGNORECASE)

#: Tests point this at a local fake; ``None`` is httpx's own certificate-checking default.
TRANSPORT: httpx.BaseTransport | None = None


def without_draft(title: str) -> str:
    return _DRAFT.sub("", title, count=1) if _DRAFT.match(title) else title


def _unreadable() -> ForgeRefusal:
    return ForgeRefusal("forge_error", "the forge's answer could not be read")


def _record(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _unreadable()
    return value


def user_id(request: dict[str, Any]) -> int | None:
    """The numeric author id; a login can be renamed and then taken by someone else."""
    author = request.get("author")
    found = author.get("id") if isinstance(author, dict) else None
    return found if isinstance(found, int) else None


def is_auto_merge(request: dict[str, Any]) -> bool:
    """Whether the request is set to merge by itself.

    GitLab reports it under the older name only. A missing member refuses rather than
    reading as "off".
    """
    value = request.get("merge_when_pipeline_succeeds")
    if not isinstance(value, bool):
        raise _unreadable()
    return value


def _never_write() -> None:
    raise ForgeRefusal("forge_error", "this operation only reads")


def connect(
    worker: ForgeWorker,
    *,
    root: Path | None = None,
    before_write: Callable[[], object] = _never_write,
) -> ForgeHttp:
    """HTTPS to ``worker``'s GitLab. A caller that only reads cannot write by mistake."""
    return ForgeHttp(
        worker,
        prefix="/api/v4",
        headers=lambda token: {"PRIVATE-TOKEN": token},
        read_token=lambda: workers.read_secret(worker, root),
        before_write=before_write,
        transport=TRANSPORT,
    )


def bot_account(http: ForgeHttp, worker: ForgeWorker) -> dict[str, Any]:
    """The account behind the credential, refused unless it is the configured bot.

    This is what catches a personal token stored under a worker's secret name.
    """
    account = _record(http.get("user"))
    if account.get("id") != worker.bot_id:
        raise ForgeRefusal(
            "forge_error",
            f"the credential of the {worker.name} worker belongs to a different account",
        )
    return account


class Gitlab:
    """One project on GitLab, as one worker, for the length of one operation."""

    def __init__(self, http: ForgeHttp, worker: ForgeWorker, repo: str) -> None:
        self.worker = worker
        self.http = self._http = http
        wanted = canonical_repo(worker, repo)
        self.project = _record(http.get("projects", wanted))
        reported = self.project.get("path_with_namespace")
        if not isinstance(reported, str):
            raise _unreadable()
        # Case may differ (GitLab ignores it in paths); anything else means the project
        # moved, possibly out of this worker's group.
        if canonical_repo(worker, reported).casefold() != wanted.casefold():
            raise ForgeRefusal(
                "wrong_org", f"{wanted} is not the project's current path. Nothing was sent."
            )
        self.path = reported

    # -- facts -----------------------------------------------------------------

    def everything(self, *segments: str | int, **query: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        page: int | None = 1
        for _ in range(_COMPLETE_PAGES):
            batch, page = self._http.page(
                "projects", self.path, *segments, page=page or 1, per_page=_FULL_PAGE, **query
            )
            rows += [_record(row) for row in batch]
            if page is None:
                return rows
        raise ForgeRefusal("forge_error", "the forge's list is too long to check completely")

    def default_branch(self) -> str:
        name = self.project.get("default_branch")
        if not isinstance(name, str) or not name:
            raise _unreadable()
        return name

    def protected_patterns(self) -> tuple[str, ...]:
        names = [row.get("name") for row in self.everything("protected_branches")]
        if not all(isinstance(name, str) and name for name in names):
            raise _unreadable()
        return tuple(str(name) for name in names)

    def open_requests(self, branch: str) -> list[dict[str, Any]]:
        """Open requests whose source is ``branch`` of THIS project (not of a fork)."""
        return [
            row
            for row in self.everything("merge_requests", state="opened", source_branch=branch)
            if row.get("source_branch") == branch
            and row.get("source_project_id") == self.project.get("id")
        ]

    def token_facts(self) -> dict[str, Any]:
        return _record(self._http.get("personal_access_tokens", "self"))

    def bot_access(self) -> int:
        """The bot's level on this project, inherited membership included; 0 if none."""
        try:
            member = _record(
                self._http.get("projects", self.path, "members", "all", self.worker.bot_id)
            )
        except StatusRefusal as refusal:
            if refusal.status == 404:
                return 0
            raise
        level = member.get("access_level")
        return level if isinstance(level, int) and member.get("state") == "active" else 0

    def has_branch(self, branch: str) -> bool:
        """Whether the project has exactly this branch."""
        try:
            found = self._http.get("projects", self.path, "repository", "branches", branch)
        except StatusRefusal as refusal:
            if refusal.status == 404:
                return False
            raise
        return _record(found).get("name") == branch

    # -- reads -----------------------------------------------------------------

    def request(self, number: int) -> dict[str, Any]:
        return _record(self._http.get("projects", self.path, "merge_requests", number))

    def page(self, *segments: str | int, page: int, per_page: int) -> tuple[list[Any], int | None]:
        return self._http.page("projects", self.path, *segments, page=page, per_page=per_page)

    def job(self, job_id: int) -> dict[str, Any]:
        return _record(self._http.get("projects", self.path, "jobs", job_id))

    def job_log(self, job_id: int, offset: int | None) -> dict[str, Any]:
        return self._http.text_window("projects", self.path, "jobs", job_id, "trace", offset=offset)

    # -- finding a write whose answer was lost -----------------------------------

    def newest_request(self) -> int:
        rows, _ = self._http.page(
            "projects",
            self.path,
            "merge_requests",
            page=1,
            per_page=1,
            state="all",
            order_by="created_at",
            sort="desc",
        )
        return int(_record(rows[0])["iid"]) if rows else 0

    def requests_since(self, mark: int, source: str, target: str) -> list[dict[str, Any]]:
        rows = self.everything(
            "merge_requests", state="all", source_branch=source, target_branch=target
        )
        return [row for row in rows if int(row.get("iid") or 0) > mark]

    def newest_note(self, number: int) -> int:
        rows, _ = self._http.page(
            *self._notes(number), page=1, per_page=1, order_by="created_at", sort="desc"
        )
        return int(_record(rows[0])["id"]) if rows else 0

    def notes_since(self, mark: int, number: int) -> list[dict[str, Any]]:
        """Notes on the request newer than ``mark``, newest first."""
        found: list[dict[str, Any]] = []
        page: int | None = 1
        while page is not None:
            rows, page = self._http.page(
                *self._notes(number),
                page=page,
                per_page=_FULL_PAGE,
                order_by="created_at",
                sort="desc",
            )
            newer = [_record(row) for row in rows if int(_record(row).get("id") or 0) > mark]
            found += newer
            if len(newer) < len(rows):
                break
        return found

    def replies_since(self, mark: int, number: int, discussion: str) -> list[dict[str, Any]]:
        thread = _record(
            self._http.get(
                "projects", self.path, "merge_requests", number, "discussions", discussion
            )
        )
        notes = [_record(note) for note in thread.get("notes") or []]
        return [note for note in notes if int(note.get("id") or 0) > mark]

    def _notes(self, number: int) -> tuple[str | int, ...]:
        return ("projects", self.path, "merge_requests", number, "notes")

    # -- the four writes ---------------------------------------------------------

    def create_request(
        self, *, title: str, description: str, source: str, target: str
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "title": title,
            "description": description,
            "source_branch": source,
            "target_branch": target,
        }
        if self.worker.assignee_id:
            body["assignee_ids"] = [int(self.worker.assignee_id)]
        return self._http.write("POST", "projects", self.path, "merge_requests", body=body)

    def update_request(self, number: int, changes: dict[str, str]) -> dict[str, Any]:
        """Title and description only, whatever a caller passes."""
        body = {key: changes[key] for key in ("title", "description") if key in changes}
        return self._http.write("PUT", "projects", self.path, "merge_requests", number, body=body)

    def create_note(self, number: int, text: str) -> dict[str, Any]:
        """A plain comment, not a thread: an open thread can block the request's merge."""
        return self._http.write("POST", *self._notes(number), body={"body": text})

    def create_reply(self, number: int, discussion: str, text: str) -> dict[str, Any]:
        return self._http.write(
            "POST",
            "projects",
            self.path,
            "merge_requests",
            number,
            "discussions",
            discussion,
            "notes",
            body={"body": text},
        )


# -- what the push rules ask -----------------------------------------------------


class GitlabFacts:
    """``facts.ForgeFacts`` for GitLab: read fresh, and complete or refused."""

    def repository(self, worker: ForgeWorker, repo: str, *, root: Path) -> facts.RepoFacts:
        project = Gitlab(connect(worker, root=root), worker, repo)
        return facts.RepoFacts(
            canonical_path=project.path,
            default_branch=project.default_branch(),
            protected=project.protected_patterns(),
        )

    def open_requests(
        self, worker: ForgeWorker, repo: str, branch: str, *, root: Path
    ) -> list[facts.RequestFacts]:
        return [
            facts.RequestFacts(by_bot=user_id(row) == worker.bot_id, auto_merge=is_auto_merge(row))
            for row in Gitlab(connect(worker, root=root), worker, repo).open_requests(branch)
        ]

    def identity(self, worker: ForgeWorker, *, root: Path) -> facts.BotIdentity:
        account = bot_account(connect(worker, root=root), worker)
        name, email = account.get("name"), account.get("commit_email")
        if not (isinstance(name, str) and name.strip() and isinstance(email, str) and email):
            raise ForgeRefusal(
                "forge_error", "the forge gave no name or commit email for this worker"
            )
        return facts.BotIdentity(name=name, email=email)
