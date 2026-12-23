"""GitLab as one worker sees it: the fixed calls behind the request verbs.

Every method here is one named operation with its method, path and body written out.
There is deliberately no call that merges, approves, cancels or sets auto-merge, starts
or retries a pipeline, or changes a request's state, so no caller can reach one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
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

#: Where GitLab's own word for a list differs from the verb's.
_LISTS = {"diff": "diffs"}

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
        base=f"https://{worker.host}/api/v4",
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
        self.http = http
        wanted = self.path = canonical_repo(worker, repo)
        self.project = _record(self._on_project(http.get))
        reported = self.project.get("path_with_namespace")
        if not isinstance(reported, str):
            raise _unreadable()
        # Case may differ (GitLab ignores it in paths); anything else means the project
        # moved, possibly out of this worker's group.
        if canonical_repo(worker, reported).casefold() != wanted.casefold():
            raise self._moved()
        self.path = reported

    def _moved(self) -> ForgeRefusal:
        return ForgeRefusal(
            "wrong_org",
            f"{self.path} has moved on {self.worker.host}. Point the remote at its new path.",
        )

    def _on_project(self, call: Callable[..., Any], *segments: str | int, **options: Any) -> Any:
        """``call`` on something inside this project.

        For a project that was renamed or transferred GitLab answers a read on the old path
        with a redirect and a write with 405. It may have left this worker's group, so neither
        is followed.
        """
        try:
            return call("projects", self.path, *segments, **options)
        except StatusRefusal as refusal:
            if 300 <= refusal.status < 400 or refusal.status == 405:
                raise self._moved() from None
            raise

    # -- facts -----------------------------------------------------------------

    def everything(self, *segments: str | int, **query: Any) -> list[dict[str, Any]]:
        return self._every(partial(self._on_project, self.http.page), *segments, **query)

    @staticmethod
    def _every(
        call: Callable[..., Any], *segments: str | int, **query: Any
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        page: int | None = 1
        for _ in range(_COMPLETE_PAGES):
            batch, page = call(*segments, page=page or 1, per_page=_FULL_PAGE, **query)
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

    def branch(self, name: str) -> dict[str, Any] | None:
        """Exactly this branch; ``None`` when the project has none."""
        try:
            found = _record(self._on_project(self.http.get, "repository", "branches", name))
        except StatusRefusal as refusal:
            if refusal.status == 404:
                return None
            raise
        return found if found.get("name") == name else None

    def is_protected(self, name: str) -> bool:
        """GitLab's own answer for one branch, wildcards and group rules included.

        A branch that does not exist yet has none; there the patterns decide alone.
        """
        found = self.branch(name)
        if found is None:
            return False
        if not isinstance(found.get("protected"), bool):
            raise _unreadable()
        return bool(found["protected"])

    def branch_tip(self, name: str) -> facts.BranchTip | None:
        """The newest commit of exactly this branch, and who committed it."""
        found = self.branch(name)
        if found is None:
            return None
        commit = _record(found.get("commit"))
        parts = [commit.get(key) for key in ("id", "committer_name", "committer_email")]
        if not all(isinstance(part, str) and part for part in parts):
            raise _unreadable()
        return facts.BranchTip(*(str(part) for part in parts))

    def open_requests(self, branch: str) -> list[dict[str, Any]]:
        """Open requests whose source is ``branch`` of THIS project (not of a fork).

        Those into another project (a fork's into its parent) are listed there, so they are
        asked for separately: the bot sees only those of projects it can read.
        """
        ours = self.project.get("id")
        if not isinstance(ours, int):
            raise _unreadable()
        wanted = {"state": "opened", "source_branch": branch}
        rows = self.everything("merge_requests", **wanted)
        rows += [
            row
            for row in self._every(
                self.http.page, "merge_requests", scope="all", source_project_id=ours, **wanted
            )
            if row.get("target_project_id") != ours
        ]
        return [
            row
            for row in rows
            if row.get("source_branch") == branch and row.get("source_project_id") == ours
        ]

    def check(self) -> dict[str, Any]:
        """What ``check`` reports; refused when the bot could not do its work here."""
        bot_account(self.http, self.worker)
        token = self.token_facts()
        scopes = [str(scope) for scope in token.get("scopes") or []]
        access, login = self.bot_access(), self.worker.login
        problem = ""
        if self.project.get("archived") is not False:
            problem = f"{self.path} is archived"
        elif access < DEVELOPER:
            problem = f"{login} is not a Developer on {self.path}"
        elif "api" not in scopes or token.get("active") is not True:
            problem = f"the credential of {login} is not active with the api scope"
        if problem:
            raise ForgeRefusal("forge_error", problem)
        return {"scopes": scopes, "expires": token.get("expires_at"), "access_level": access}

    def token_facts(self) -> dict[str, Any]:
        return _record(self.http.get("personal_access_tokens", "self"))

    def bot_access(self) -> int:
        """The bot's level on this project, inherited membership included; 0 if none."""
        try:
            member = _record(self._on_project(self.http.get, "members", "all", self.worker.bot_id))
        except StatusRefusal as refusal:
            if refusal.status == 404:
                return 0
            raise
        level = member.get("access_level")
        return level if isinstance(level, int) and member.get("state") == "active" else 0

    # -- reads -----------------------------------------------------------------

    def request(self, number: int) -> dict[str, Any]:
        return _record(self._on_project(self.http.get, "merge_requests", number))

    def listing(
        self, what: str, number: int, *, page: int, per_page: int
    ) -> tuple[list[Any], int | None]:
        """One page of ``what`` of a request, or of the jobs of pipeline ``number``."""
        path: tuple[str | int, ...] = ("merge_requests", number, _LISTS.get(what, what))
        if what == "jobs":
            path = ("pipelines", number, "jobs")
        return self._on_project(self.http.page, *path, page=page, per_page=per_page)

    def job(self, job_id: int) -> dict[str, Any]:
        return _record(self._on_project(self.http.get, "jobs", job_id))

    def job_log(self, job_id: int, offset: int | None) -> dict[str, Any]:
        return self._on_project(self.http.text_window, "jobs", job_id, "trace", offset=offset)

    # -- finding a write whose answer was lost -----------------------------------

    def newest_request(self) -> int:
        rows, _ = self._on_project(
            self.http.page,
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

    def newest_note(self, number: int, _discussion: str = "") -> int:
        rows, _ = self._on_project(
            self.http.page,
            *self._notes(number),
            page=1,
            per_page=1,
            order_by="created_at",
            sort="desc",
        )
        return int(_record(rows[0])["id"]) if rows else 0

    def notes_since(self, mark: int, number: int) -> list[dict[str, Any]]:
        """Notes on the request newer than ``mark``, newest first."""
        found: list[dict[str, Any]] = []
        page: int | None = 1
        while page is not None:
            rows, page = self._on_project(
                self.http.page,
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
            self._on_project(self.http.get, "merge_requests", number, "discussions", discussion)
        )
        notes = [_record(note) for note in thread.get("notes") or []]
        return [note for note in notes if int(note.get("id") or 0) > mark]

    def _notes(self, number: int) -> tuple[str | int, ...]:
        return ("merge_requests", number, "notes")

    # -- the four writes ---------------------------------------------------------

    def _write(self, method: str, *segments: str | int, body: dict[str, Any]) -> dict[str, Any]:
        return self._on_project(partial(self.http.write, method), *segments, body=body)

    def create_request(
        self, *, title: str, description: str, source: str, target: str, draft: bool
    ) -> dict[str, Any]:
        """``draft`` is already in the title here (:meth:`draft_title`)."""
        body: dict[str, Any] = {
            "title": title,
            "description": description,
            "source_branch": source,
            "target_branch": target,
        }
        if self.worker.assignee_id:
            body["assignee_ids"] = [int(self.worker.assignee_id)]
        return self._write("POST", "merge_requests", body=body)

    def update_request(self, number: int, changes: dict[str, str]) -> dict[str, Any]:
        """Title and description only, whatever a caller passes."""
        body = {key: changes[key] for key in ("title", "description") if key in changes}
        return self._write("PUT", "merge_requests", number, body=body)

    def draft_title(self, title: str) -> str:
        """GitLab keeps "draft" in the title, so a plain new title would mark it ready."""
        return title if _DRAFT.match(title) else f"Draft: {title}"

    def mark_ready(self, row: Mapping[str, Any]) -> dict[str, Any]:
        return self.update_request(int(row["iid"]), {"title": without_draft(str(row["title"]))})

    def note_url(self, number: int, note: Mapping[str, Any]) -> str:
        base = self.link(number)
        return f"{base}#note_{note['id']}" if note.get("id") else base

    def link(self, number: int | None) -> str:
        """Where a person looks at a request, or at the list of them."""
        base = f"https://{self.worker.host}/{self.path}/-/merge_requests"
        return f"{base}/{number}" if number else base

    def create_note(self, number: int, text: str) -> dict[str, Any]:
        """A plain comment, not a thread: an open thread can block the request's merge."""
        return self._write("POST", *self._notes(number), body={"body": text})

    def create_reply(self, number: int, discussion: str, text: str) -> dict[str, Any]:
        thread = ("merge_requests", number, "discussions", discussion, "notes")
        return self._write("POST", *thread, body={"body": text})


# -- what the push rules ask -----------------------------------------------------


class GitlabFacts:
    """``facts.ForgeFacts`` for GitLab: read fresh, and complete or refused."""

    def repository(
        self, worker: ForgeWorker, repo: str, *, root: Path, branches: Sequence[str] = ()
    ) -> facts.RepoFacts:
        """``branches`` are about to be pushed: those that exist are looked up by name too, in
        case a rule covers one without its pattern being in the list."""
        project = Gitlab(connect(worker, root=root), worker, repo)
        named = tuple(name for name in branches if project.is_protected(name))
        return facts.RepoFacts(
            canonical_path=project.path,
            default_branch=project.default_branch(),
            protected=(*project.protected_patterns(), *named),
        )

    def open_requests(
        self, worker: ForgeWorker, repo: str, branch: str, *, root: Path
    ) -> list[facts.RequestFacts]:
        project = Gitlab(connect(worker, root=root), worker, repo)
        ours = project.project.get("id")
        return [
            facts.RequestFacts(
                # One into another project was not opened by these verbs, so it proves nothing.
                by_bot=user_id(row) == worker.bot_id and row.get("target_project_id") == ours,
                auto_merge=is_auto_merge(row),
            )
            for row in project.open_requests(branch)
        ]

    def identity(self, worker: ForgeWorker, *, root: Path) -> facts.BotIdentity:
        account = bot_account(connect(worker, root=root), worker)
        name, email = account.get("name"), account.get("commit_email")
        if not (isinstance(name, str) and name.strip() and isinstance(email, str) and email):
            raise ForgeRefusal(
                "forge_error", "the forge gave no name or commit email for this worker"
            )
        return facts.BotIdentity(name=name, email=email)
