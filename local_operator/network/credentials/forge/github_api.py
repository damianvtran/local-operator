"""GitHub as one worker sees it: the same operations as :mod:`gitlab_api`, for pull requests.

Every method is one named operation with its method, path and body written out. There is
no call that merges, submits a review, turns on auto-merge, dispatches a workflow or reruns
one. That matters more here than on GitLab: a GitHub token that may push may also merge, and
one that may open a pull request may also approve one, so this file is what keeps the two
apart. The one GraphQL call is a fixed text, because GitHub has no other way to end a draft.

Rows are handed on in GitLab's field names, the one shape ``requests`` reads.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from local_operator.network.credentials.forge import facts, github_tokens
from local_operator.network.credentials.forge.api import (
    ForgeHttp,
    StatusRefusal,
    UnconfirmedWrite,
    one_line,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.gate import canonical_repo
from local_operator.network.credentials.forge.workers import ForgeWorker

_COMPLETE_PAGES = 20
_FULL_PAGE = 100

_READ = {"contents": "read", "pull_requests": "read"}
_WRITE = {"contents": "read", "pull_requests": "write"}

#: What each verb's token may do. An App that was not given one of these gets no token.
PERMISSIONS: dict[str, dict[str, str]] = {
    "check": _READ,
    "open": _WRITE,
    "comment": _WRITE,
    "reply": _WRITE,
    "edit": _WRITE,
    "ready": _READ,  # the one call that ends the draft has a token of its own, below
    "request": _READ,
    "diff": _READ,
    "discussions": _READ,
    "commits": _READ,
    "pipelines": {**_READ, "actions": "read"},
    "jobs": {"actions": "read"},
    "job_log": {"actions": "read"},
}
#: THE STRONGEST TOKEN HERE: it could also merge, push, approve, publish a release and set off
#: workflows that listen for ``repository_dispatch``. GitHub
#: ends a draft only for a token that can write contents; with less it answers "Resource not
#: accessible by integration" (reported in cli/cli#8910 and by others; GitHub's docs name no
#: permission for it, and its REST API cannot end a draft at all). So it is made after every
#: check, used for that one fixed call, and deleted right after it.
END_DRAFT = {"contents": "write", "pull_requests": "write"}
GIT_FETCH = {"contents": "read"}
#: Without ``workflows``, so GitHub refuses workflow files too, besides the check in ``push``.
GIT_PUSH = {"contents": "write"}

#: Ruleset rules that keep a push away: only some may update the branch, or changes have to
#: come through a pull request. ``creation`` does the same for a branch that is not there yet.
_BLOCKING_RULES = frozenset({"update", "pull_request", "merge_queue"})
#: Every other rule GitHub documents. They forbid what is refused here anyway, or say what a
#: push must look like, and GitHub enforces those itself. They are often set on every branch.
#: A rule in neither list is one nobody has judged yet, so it blocks.
_OTHER_RULES = frozenset(
    {
        "creation",
        "deletion",
        "non_fast_forward",
        "required_linear_history",
        "required_signatures",
        "required_deployments",
        "required_status_checks",
        "commit_message_pattern",
        "commit_author_email_pattern",
        "committer_email_pattern",
        "branch_name_pattern",
        "tag_name_pattern",
        "file_path_restriction",
        "max_file_path_length",
        "file_extension_restriction",
        "max_file_size",
        "workflows",
        "code_scanning",
        "code_quality",
        "code_coverage",
        "copilot_code_review",
        "license_compliance_scanning",
    }
)
#: Protected branches whose rule is looked up for one push. More refuse a new branch.
_MOST_CLASSIC = 100

_READY = (
    "mutation($id: ID!) { markPullRequestReadyForReview(input: {pullRequestId: $id}) "
    "{ pullRequest { number isDraft } } }"
)


def _unreadable() -> ForgeRefusal:
    return ForgeRefusal("forge_error", "the forge's answer could not be read")


def _record(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _unreadable()
    return value


def _has_classic_rule(branch: Mapping[str, Any]) -> bool:
    """Whether a classic branch protection rule covers this existing branch.

    ``protected`` is true for a ruleset as well; then ``protection.enabled`` is false. An
    answer without that member is read as a classic rule.
    """
    protected = branch.get("protected")
    if not isinstance(protected, bool):
        raise _unreadable()
    detail = branch.get("protection")
    return protected and not (isinstance(detail, dict) and detail.get("enabled") is False)


def _never_write() -> None:
    raise ForgeRefusal("forge_error", "this operation only reads")


def git_token(worker: ForgeWorker, root: Path | None, repo: str, *, write: bool) -> str:
    return github_tokens.token(worker, root, repo, GIT_PUSH if write else GIT_FETCH).value


# -- the bot ---------------------------------------------------------------------------


def app_login(worker: ForgeWorker, root: Path | None) -> str:
    """The bot's login, from the App behind the stored key; refused unless it is this worker's."""
    app = _record(github_tokens.as_app(worker, root).get("app"))
    login = f"{app.get('slug')}[bot]"
    if app.get("id") != worker.app_id or login.casefold() != worker.login.casefold():
        raise ForgeRefusal(
            "forge_error",
            f"the credential of the {worker.name} worker belongs to a different App",
        )
    return login


def _confirm_bot_id(http: ForgeHttp, worker: ForgeWorker) -> None:
    """Refuse unless GitHub knows the worker's login under the configured numeric id."""
    account = _record(http.get("users", worker.login))
    if account.get("id") != worker.bot_id or account.get("type") != "Bot":
        raise ForgeRefusal(
            "forge_error", f"bot_id of the {worker.name} worker is not the id of its login"
        )


# -- rows ------------------------------------------------------------------------------


def _person(row: Mapping[str, Any]) -> dict[str, Any]:
    user = row.get("user")
    user = user if isinstance(user, dict) else {}
    return {"id": user.get("id"), "username": user.get("login")}


def _request_row(row: Any) -> dict[str, Any]:
    row = _record(row)
    head, base = _record(row.get("head")), _record(row.get("base"))
    if "auto_merge" not in row:
        raise _unreadable()  # "not said" must not read as "off"
    state = (
        "merged" if row.get("merged_at") else "opened" if row.get("state") == "open" else "closed"
    )
    return {
        "iid": row.get("number"),
        "node_id": row.get("node_id"),
        "title": row.get("title"),
        "description": row.get("body") or "",
        "state": state,
        "draft": row.get("draft") is True,
        "author": _person(row),
        "source_branch": head.get("ref"),
        "target_branch": base.get("ref"),
        "sha": head.get("sha"),
        "web_url": row.get("html_url"),
        "detailed_merge_status": row.get("mergeable_state"),
        "merge_when_pipeline_succeeds": row["auto_merge"] is not None,
        # A fork that was deleted leaves ``repo`` empty.
        "source_project_id": (head.get("repo") or {}).get("id"),
        "target_project_id": (base.get("repo") or {}).get("id"),
    }


def _note_row(row: Any) -> dict[str, Any]:
    row = _record(row)
    note = {
        "id": row.get("id"),
        "author": _person(row),
        "body": row.get("body") or "",
        "created_at": row.get("created_at") or row.get("submitted_at"),
        "url": row.get("html_url"),
    }
    if row.get("path"):
        note["position"] = {
            "old_path": row.get("path"),
            "new_path": row.get("path"),
            "old_line": row.get("line") if row.get("side") == "LEFT" else None,
            "new_line": row.get("line") if row.get("side") != "LEFT" else None,
        }
    return note


def _file_row(row: Any) -> dict[str, Any]:
    row = _record(row)
    status = row.get("status")
    return {
        "old_path": row.get("previous_filename") or row.get("filename"),
        "new_path": row.get("filename"),
        "new_file": status == "added",
        "renamed_file": status == "renamed",
        "deleted_file": status == "removed",
        "diff": row.get("patch") or "",
        # GitHub leaves ``patch`` out for binary files and for changes it finds too large.
        "too_large": "patch" not in row and bool(row.get("changes")),
    }


def _commit_row(row: Any) -> dict[str, Any]:
    row = _record(row)
    commit = _record(row.get("commit"))
    author, committer = commit.get("author") or {}, commit.get("committer") or {}
    return {
        "id": row.get("sha"),
        "title": str(commit.get("message") or "").partition("\n")[0],
        "author_name": author.get("name"),
        "author_email": author.get("email"),
        "committer_name": committer.get("name"),
        "committer_email": committer.get("email"),
        "created_at": author.get("date"),
    }


def _result(row: Mapping[str, Any]) -> Any:
    """What happened, once it is over; until then where it stands."""
    return row.get("conclusion") or row.get("status")


def _run_row(row: Any) -> dict[str, Any]:
    row = _record(row)
    return {
        "id": row.get("id"),
        "name": row.get("name"),
        "status": _result(row),
        "ref": row.get("head_branch"),
        "sha": row.get("head_sha"),
        "source": row.get("event"),
        "web_url": row.get("html_url"),
    }


def _job_row(row: Any) -> dict[str, Any]:
    row = _record(row)
    steps = [step for step in row.get("steps") or [] if isinstance(step, dict)]
    return {
        "id": row.get("id"),
        "name": row.get("name"),
        "stage": row.get("workflow_name"),
        "status": _result(row),
        "web_url": row.get("html_url"),
        "failed_steps": [
            step.get("name") for step in steps if step.get("conclusion") in ("failure", "timed_out")
        ],
    }


# -- one repository ----------------------------------------------------------------------


class Github:
    """One repository on GitHub, as one worker, for the length of one operation."""

    def __init__(
        self,
        worker: ForgeWorker,
        root: Path | None,
        repo: str,
        permissions: Mapping[str, str],
        *,
        before_write: Callable[[], object] = _never_write,
    ) -> None:
        self.worker = worker
        self._root = root
        self._before_write = before_write
        wanted = self.path = canonical_repo(worker, repo)
        self._repo: tuple[str, ...] = ("repos", *wanted.split("/"))
        self.http = github_tokens.connect(
            worker, partial(self._token, permissions), before_write=before_write
        )
        self._read_token = partial(self._token, permissions)
        self.project = _record(self._on_repo(self.http.get))
        reported = self.project.get("full_name")
        if not isinstance(reported, str):
            raise _unreadable()
        if canonical_repo(worker, reported).casefold() != wanted.casefold():
            raise self._moved()
        self.path = reported
        self._repo = ("repos", *reported.split("/"))

    def _token(self, permissions: Mapping[str, str]) -> str:
        return github_tokens.token(self.worker, self._root, self.path, permissions).value

    def _moved(self) -> ForgeRefusal:
        return ForgeRefusal(
            "wrong_org",
            f"{self.path} has moved on {self.worker.host}. Point the remote at its new path.",
        )

    def _on_repo(self, call: Callable[..., Any], *segments: str | int, **options: Any) -> Any:
        """``call`` on something inside this repository.

        GitHub answers for a renamed or transferred repository with a redirect to where it
        went. That may be outside this worker's organization, so it is not followed.
        """
        try:
            return call(*self._repo, *segments, **options)
        except StatusRefusal as refusal:
            if 300 <= refusal.status < 400:
                raise self._moved() from None
            raise

    def _write(
        self,
        view: Callable[[Any], dict[str, Any]],
        method: str,
        *segments: str | int,
        body: Mapping[str, Any],
    ) -> dict[str, Any]:
        """One write, and ``view`` of what GitHub answered.

        An answer that cannot be read comes after a write that happened, so it is "unknown".
        """
        answer = self._on_repo(partial(self.http.write, method), *segments, body=body)
        try:
            return view(answer)
        except ForgeRefusal as unreadable:
            raise UnconfirmedWrite(unreadable.code, unreadable.message) from None

    # -- facts -----------------------------------------------------------------

    def _all(self, *segments: str | int, **query: Any) -> list[Any]:
        return self._every(partial(self._on_repo, self.http.page), *segments, **query)

    @staticmethod
    def _every(call: Callable[..., Any], *segments: str | int, **query: Any) -> list[Any]:
        rows: list[Any] = []
        page: int | None = 1
        for _ in range(_COMPLETE_PAGES):
            batch, page = call(*segments, page=page or 1, per_page=_FULL_PAGE, **query)
            rows += batch
            if page is None:
                return rows
        raise ForgeRefusal("forge_error", "the forge's list is too long to check completely")

    def default_branch(self) -> str:
        name = self.project.get("default_branch")
        if not isinstance(name, str) or not name:
            raise _unreadable()
        return name

    def branch(self, name: str) -> dict[str, Any] | None:
        """Exactly this branch; ``None`` when the repository has none."""
        try:
            found = _record(self.http.get(*self._repo, "branches", name))
        except StatusRefusal as refusal:
            if 300 <= refusal.status < 400:
                # A renamed branch redirects, and there is none under this name. So does
                # everything in a repository that has just moved; that is told apart here.
                self._on_repo(self.http.get)
            elif refusal.status != 404:
                raise
            return None
        return found if found.get("name") == name else None

    def branch_tip(self, name: str) -> facts.BranchTip | None:
        """The newest commit of exactly this branch, and who committed it."""
        found = self.branch(name)
        if found is None:
            return None
        commit = _record(found.get("commit"))
        person = _record(_record(commit.get("commit")).get("committer"))
        parts = [commit.get("sha"), person.get("name"), person.get("email")]
        if not all(isinstance(part, str) and part for part in parts):
            raise _unreadable()
        return facts.BranchTip(*(str(part) for part in parts))

    def protected_among(self, branches: Sequence[str]) -> tuple[str, ...]:
        """Which of ``branches`` a bot may not push to, as names and patterns.

        GitHub has two kinds of protection. RULESETS answer for any branch name, also one that
        does not exist. A CLASSIC rule shows only on branches that exist, so for a new branch
        the rules of the existing ones are matched against its name.
        """
        found: list[str] = []
        new: list[str] = []
        for branch in branches:
            current = self.branch(branch)
            if current is None:
                new.append(branch)
            blocking = _BLOCKING_RULES | ({"creation"} if current is None else set())
            rules = {_record(row).get("type") for row in self._all("rules", "branches", branch)}
            if (
                (current is not None and _has_classic_rule(current))
                or rules & blocking
                or rules - _OTHER_RULES - _BLOCKING_RULES
            ):
                found.append(branch)
        return (*found, *self._classic_patterns(new))

    def _classic_patterns(self, new: Sequence[str]) -> list[str]:
        """The patterns of the classic rules that show on existing branches.

        One that covers no existing branch shows nowhere without the right to administer the
        repository. GitHub still applies it to the push itself.

        Creating the branch and reading its ``protected`` flag would settle it, but is not
        safe: workflows already run for the new name, a protected branch could not be removed
        again, and it takes a token that writes before the checks are through.
        """
        if not new:
            return []
        rows = [_record(row) for row in self._all("branches", protected="true")]
        names = [str(row.get("name")) for row in rows if _has_classic_rule(row)]
        patterns = self._patterns_of(names) if names else {}
        default = self.default_branch()
        for name in names:
            pattern = patterns.get(name) or ""
            if not pattern and name == default:
                # The usual single rule on the default branch, and that branch is refused
                # by name in any case.
                patterns[name] = name
            elif not pattern or set(pattern) & set("[]{}\\"):
                raise ForgeRefusal(
                    "protected_branch",
                    f"GitHub does not say whether the rule that protects {name} also covers "
                    f"{new[0]}. Create that branch from the owner device, then push to it.",
                    branch=new[0],
                )
        return list(patterns.values())

    def _patterns_of(self, names: Sequence[str]) -> dict[str, str]:
        """The rule pattern of each branch, for those GitHub gives one for."""
        if len(names) > _MOST_CLASSIC:
            return {}
        given = ", ".join(f"$b{at}: String!" for at in range(len(names)))
        asked = " ".join(
            f"b{at}: ref(qualifiedName: $b{at}) {{ refUpdateRule {{ pattern }} }}"
            for at in range(len(names))
        )
        owner, _, name = self.path.partition("/")
        ask = partial(self._graphql, before_write=github_tokens.unchecked)
        answer = ask(
            f"query($owner: String!, $name: String!, {given}) "
            f"{{ repository(owner: $owner, name: $name) {{ {asked} }} }}",
            {
                "owner": owner,
                "name": name,
                **{f"b{at}": f"refs/heads/{one}" for at, one in enumerate(names)},
            },
        )
        data = answer.get("data")
        found = data.get("repository") if isinstance(data, dict) else None
        patterns: dict[str, str] = {}
        for at, one in enumerate(names):
            ref = found.get(f"b{at}") if isinstance(found, dict) else None
            rule = ref.get("refUpdateRule") if isinstance(ref, dict) else None
            pattern = rule.get("pattern") if isinstance(rule, dict) else None
            if isinstance(pattern, str) and pattern:
                patterns[one] = pattern
        return patterns

    def _graphql(
        self,
        text: str,
        variables: Mapping[str, Any],
        *,
        before_write: Callable[[], object],
        read_token: Callable[[], str] | None = None,
    ) -> dict[str, Any]:
        """One of the two fixed texts in this file; values travel as variables only."""
        host = self.worker.host
        graphql = github_tokens.connect(
            self.worker,
            read_token or self._read_token,
            before_write=before_write,
            api="" if host == "github.com" else f"https://{host}/api",
        )
        return graphql.write("POST", "graphql", body={"query": text, "variables": dict(variables)})

    def open_requests(self, branch: str) -> list[dict[str, Any]]:
        """Open requests whose source is ``branch`` of THIS repository (not of a fork).

        If this repository is itself a fork, its requests into the ones it came from are listed
        there. Those the token cannot read are left out: GitHub turns auto-merge off by itself
        when somebody without write access there pushes to such a branch.
        """
        ours = self.project.get("id")
        wanted = {"state": "open", "head": f"{self.path.partition('/')[0]}:{branch}"}
        rows = [_request_row(row) for row in self._all("pulls", **wanted)]
        found = [self._with_queue(row) for row in rows if row["source_project_id"] == ours]
        if self.project.get("fork"):
            origins = [self.project.get(name) for name in ("parent", "source")]
            names = {str(row.get("full_name")) for row in origins if isinstance(row, dict)}
            for name in sorted(names):
                try:
                    more = self._every(self.http.page, "repos", *name.split("/"), "pulls", **wanted)
                except StatusRefusal as refusal:
                    if refusal.status in (401, 403, 404) or 300 <= refusal.status < 400:
                        continue
                    raise
                found += [_request_row(row) for row in more]
        return [
            row
            for row in found
            if row["source_branch"] == branch and row["source_project_id"] == ours
        ]

    def check(self) -> dict[str, Any]:
        """What ``check`` reports; refused when the bot could not do its work here."""
        login = app_login(self.worker, self._root)
        _confirm_bot_id(self.http, self.worker)
        found = _record(
            github_tokens.as_app(self.worker, self._root).get(
                "app", "installations", int(self.worker.installation_id or 0)
            )
        )
        granted = found.get("permissions")
        granted = granted if isinstance(granted, dict) else {}
        missing = [name for name in ("contents", "pull_requests") if granted.get(name) != "write"]
        if self.project.get("archived") is not False:
            raise ForgeRefusal("forge_error", f"{self.path} is archived")
        if missing:
            raise ForgeRefusal(
                "forge_error", f"{login} was not given write access to {' and '.join(missing)}"
            )
        return {
            "scopes": sorted(f"{name}:{level}" for name, level in granted.items()),
            # Of the token this check ran on; every operation gets one of its own.
            "expires": github_tokens.token(self.worker, self._root, self.path, _READ).expires_at,
        }

    # -- reads -----------------------------------------------------------------

    def request(self, number: int) -> dict[str, Any]:
        return self._with_queue(self._pull(number))

    def _pull(self, number: int) -> dict[str, Any]:
        return _request_row(self._on_repo(self.http.get, "pulls", number))

    def _with_queue(self, row: dict[str, Any]) -> dict[str, Any]:
        """``row``, set to merge by itself also while it waits in a merge queue.

        The queue's own fields want a permission the bot is not asked to have ("Merge
        queues"). Its comings and goings are in the timeline, which ``pull_requests: read``
        covers, oldest first.
        """
        if row["state"] != "opened" or row["merge_when_pipeline_succeeds"]:
            return row
        moves = [
            event
            for item in self._all("issues", int(row["iid"]), "timeline")
            if (event := _record(item).get("event"))
            in ("added_to_merge_queue", "removed_from_merge_queue")
        ]
        queued = moves[-1:] == ["added_to_merge_queue"]
        return {**row, "merge_when_pipeline_succeeds": queued}

    def listing(
        self, what: str, number: int, *, page: int, per_page: int
    ) -> tuple[list[dict[str, Any]], int | None]:
        at: dict[str, Any] = {"page": page, "per_page": per_page}
        if what == "discussions":
            return self._discussions(number, **at)
        if what == "pipelines":
            rows, following = self._on_repo(
                self.http.page,
                "actions",
                "runs",
                rows_in="workflow_runs",
                head_sha=str(self._pull(number)["sha"]),
                **at,
            )
            return [_run_row(row) for row in rows], following
        if what == "jobs":
            rows, following = self._on_repo(
                self.http.page, "actions", "runs", number, "jobs", rows_in="jobs", **at
            )
            return [_job_row(row) for row in rows], following
        name, view = {"diff": ("files", _file_row), "commits": ("commits", _commit_row)}[what]
        rows, following = self._on_repo(self.http.page, "pulls", number, name, **at)
        return [view(row) for row in rows], following

    def _discussions(
        self, number: int, *, page: int, per_page: int
    ) -> tuple[list[dict[str, Any]], int | None]:
        """Page ``page`` of the three lists GitHub keeps apart: threads, comments, reviews.

        Only a review thread has an id, because only there GitHub has replies. One that spans
        two pages appears on both under the same id.
        """
        at: dict[str, Any] = {"page": page, "per_page": per_page}
        inline, more_inline = self._on_repo(self.http.page, "pulls", number, "comments", **at)
        plain, more_plain = self._on_repo(self.http.page, "issues", number, "comments", **at)
        reviews, more_reviews = self._on_repo(self.http.page, "pulls", number, "reviews", **at)
        threads: dict[Any, list[dict[str, Any]]] = {}
        for row in inline:
            row = _record(row)
            threads.setdefault(row.get("in_reply_to_id") or row.get("id"), []).append(
                _note_row(row)
            )
        found = [{"id": str(root), "notes": notes} for root, notes in threads.items()]
        found += [{"id": None, "notes": [_note_row(row)]} for row in plain]
        for row in reviews:
            row = _record(row)
            found.append({"id": None, "notes": [{**_note_row(row), "review": row.get("state")}]})
        following = more_inline or more_plain or more_reviews
        return found, following

    def job(self, job_id: int) -> dict[str, Any]:
        return _job_row(self._on_repo(self.http.get, "actions", "jobs", job_id))

    def job_log(self, job_id: int, offset: int | None) -> dict[str, Any]:
        # A redirect is the normal answer here, so it cannot mean "moved"; the project was
        # read under this name just before.
        return self.http.handed_out_text(
            *self._repo, "actions", "jobs", job_id, "logs", offset=offset
        )

    # -- finding a write whose answer was lost -----------------------------------

    def newest_request(self) -> int:
        rows, _ = self._on_repo(
            self.http.page,
            "pulls",
            page=1,
            per_page=1,
            state="all",
            sort="created",
            direction="desc",
        )
        return int(_record(rows[0])["number"]) if rows else 0

    def requests_since(self, mark: int, source: str, target: str) -> list[dict[str, Any]]:
        owner = self.path.partition("/")[0]
        rows = self._all("pulls", state="all", head=f"{owner}:{source}", base=target)
        return [row for row in map(_request_row, rows) if int(row["iid"] or 0) > mark]

    def newest_note(self, number: int, discussion: str = "") -> int:
        """The newest comment of the kind about to be written.

        GitHub counts conversation comments and review comments separately, so an id of one
        kind says nothing about the other.

        Reading the pull request first also refuses the number of a plain issue, which GitHub
        would accept a comment on just the same.
        """
        self._pull(number)
        notes = self._replies(number) if discussion else self._comments(number)
        if discussion and discussion not in {str(note["id"]) for note in notes}:
            raise ForgeRefusal("forge_error", f"request {number} has no discussion {discussion}")
        return max((int(note["id"] or 0) for note in notes), default=0)

    def _comments(self, number: int) -> list[dict[str, Any]]:
        return [_note_row(row) for row in self._all("issues", number, "comments")]

    def _replies(self, number: int, thread: str = "") -> list[dict[str, Any]]:
        rows = [_record(row) for row in self._all("pulls", number, "comments")]
        return [
            _note_row(row) for row in rows if not thread or str(row.get("in_reply_to_id")) == thread
        ]

    def notes_since(self, mark: int, number: int) -> list[dict[str, Any]]:
        return [note for note in self._comments(number) if int(note["id"] or 0) > mark]

    def replies_since(self, mark: int, number: int, discussion: str) -> list[dict[str, Any]]:
        return [note for note in self._replies(number, discussion) if int(note["id"] or 0) > mark]

    # -- the writes --------------------------------------------------------------

    def create_request(
        self, *, title: str, description: str, source: str, target: str, draft: bool
    ) -> dict[str, Any]:
        body = {
            "title": title,
            "body": description,
            "head": source,
            "base": target,
            "draft": draft,
        }
        made = self._write(_request_row, "POST", "pulls", body=body)
        if self.worker.assignee_id:
            made["assigned"] = self._assign(int(made["iid"] or 0))
        return made

    def _assign(self, number: int) -> bool:
        """Set the configured assignee, which GitHub takes in a second call and by login.

        The request exists by now, so a failure here is reported and not raised: raising
        would tell the node that nothing was opened.
        """
        try:
            login = _record(self.http.get("user", int(self.worker.assignee_id or 0))).get("login")
            if not isinstance(login, str) or not login:
                return False
            self._write(_record, "POST", "issues", number, "assignees", body={"assignees": [login]})
        except ForgeRefusal:
            return False
        return True

    def update_request(self, number: int, changes: Mapping[str, str]) -> dict[str, Any]:
        """Title and body only, whatever a caller passes."""
        names = {"title": "title", "description": "body"}
        body = {names[key]: changes[key] for key in names if key in changes}
        return self._write(_request_row, "PATCH", "pulls", number, body=body)

    def draft_title(self, title: str) -> str:
        """The title to store for a draft; on GitHub a draft is a state and no part of it."""
        return title

    def mark_ready(self, row: Mapping[str, Any]) -> dict[str, Any]:
        node = row.get("node_id")
        if not isinstance(node, str) or not node:
            raise ForgeRefusal("forge_error", "the forge gave no usable id for this request")

        def strong() -> str:
            return github_tokens.token(self.worker, self._root, self.path, END_DRAFT).value

        try:
            answer = self._graphql(
                _READY, {"id": node}, before_write=self._before_write, read_token=strong
            )
        finally:
            github_tokens.end(self.worker, self.path, END_DRAFT)
        # GraphQL reports a refusal inside a successful answer.
        errors = answer.get("errors")
        if errors:
            first = errors[0] if isinstance(errors, list) else {}
            said = one_line(str(first.get("message") or "")) if isinstance(first, dict) else ""
            raise ForgeRefusal(
                "forge_error", "the forge refused to end the draft" + (f": {said}" if said else "")
            )
        now: Any = answer
        for name in ("data", "markPullRequestReadyForReview", "pullRequest", "isDraft"):
            now = now.get(name) if isinstance(now, dict) else None
        if now is not False:
            raise UnconfirmedWrite("forge_error", "the forge's answer could not be read")
        return {**row, "draft": False}

    def note_url(self, number: int, note: Mapping[str, Any]) -> str:
        return str(note.get("url") or self.link(number))

    def link(self, number: int | None) -> str:
        """Where a person looks at a request, or at the list of them."""
        base = f"https://{self.worker.host}/{self.path}"
        return f"{base}/pull/{number}" if number else f"{base}/pulls"

    def create_note(self, number: int, text: str) -> dict[str, Any]:
        """A comment on the conversation. GitHub files those under "issues" for both kinds."""
        return self._write(_note_row, "POST", "issues", number, "comments", body={"body": text})

    def create_reply(self, number: int, discussion: str, text: str) -> dict[str, Any]:
        """A reply in a review thread, by the endpoint that takes a text and nothing else.

        The one for reviews takes an ``event``, and that is how a review is approved.
        """
        thread = ("pulls", number, "comments", int(discussion), "replies")
        return self._write(_note_row, "POST", *thread, body={"body": text})


# -- what the push rules ask -----------------------------------------------------------


class GithubFacts:
    """``facts.ForgeFacts`` for GitHub: read fresh, and complete or refused."""

    def repository(
        self, worker: ForgeWorker, repo: str, *, root: Path, branches: Sequence[str] = ()
    ) -> facts.RepoFacts:
        with github_tokens.scope(worker.name):
            project = Github(worker, root, repo, GIT_FETCH)
            _confirm_bot_id(project.http, worker)
            default = project.default_branch()
            return facts.RepoFacts(
                canonical_path=project.path,
                # GitHub names a default branch before there is one.
                default_branch=default if project.branch(default) is not None else "",
                protected=project.protected_among(branches) if branches else (),
            )

    def open_requests(
        self, worker: ForgeWorker, repo: str, branch: str, *, root: Path
    ) -> list[facts.RequestFacts]:
        with github_tokens.scope(worker.name):
            project = Github(worker, root, repo, _READ)
            ours = project.project.get("id")
            return [
                facts.RequestFacts(
                    # One into another repository was not opened by these verbs, so it proves
                    # nothing.
                    by_bot=row["author"]["id"] == worker.bot_id
                    and row["target_project_id"] == ours,
                    auto_merge=row["merge_when_pipeline_succeeds"],
                )
                for row in project.open_requests(branch)
            ]

    def identity(self, worker: ForgeWorker, *, root: Path) -> facts.BotIdentity:
        """``<slug>[bot]`` and its noreply address, the pair GitHub shows as the App.

        No call returns them, so they are put together the way GitHub documents it. The slug
        comes from the App itself; ``repository`` checks the numeric id.
        """
        login = app_login(worker, root)
        return facts.BotIdentity(
            name=login, email=f"{worker.bot_id}+{login}@users.noreply.{worker.host}"
        )
