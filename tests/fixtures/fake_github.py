"""A small GitHub over real HTTP, for tests of the forge workers.

It has one App with one installation, makes tokens as GitHub does and holds every call to the
permissions of the token it came with, so a call the product makes with too little fails here
as it would there. ``logs.example`` is the other host a job's log is handed out from.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from tests.fixtures.fake_forge import FakeForge, Seen

APP_ID = 77
INSTALLATION_ID = 88
BOT_ID = 5151
HUMAN_ID = 7
LOGIN = "acme-app[bot]"
#: Every token made starts with this, so that a test can search for all of them at once.
MINTED = "minted-marker"
LOG_QUERY = "signature-marker"

_READY = re.compile(
    r"mutation\(\$id: ID!\) \{ markPullRequestReadyForReview\(input: \{pullRequestId: \$id\}\) "
    r"\{ pullRequest \{ number isDraft \} \} \}"
)
_RULES = re.compile(
    r"query\(\$owner: String!, \$name: String!(, \$b\d+: String!)+\) \{ repository\(owner: "
    r"\$owner, name: \$name\) \{( b\d+: ref\(qualifiedName: \$b\d+\) \{ refUpdateRule "
    r"\{ pattern \} \})+ \} \}"
)

_REPO = r"/repos/[^/]+/[^/]+"
ALLOWED_WRITES: tuple[tuple[str, str, frozenset[str]], ...] = (
    (
        "POST",
        rf"/app/installations/{INSTALLATION_ID}/access_tokens",
        frozenset({"repositories", "permissions"}),
    ),
    ("DELETE", "/installation/token", frozenset()),
    ("POST", "/graphql", frozenset({"query", "variables"})),
    ("POST", rf"{_REPO}/pulls", frozenset({"title", "body", "head", "base", "draft"})),
    ("PATCH", rf"{_REPO}/pulls/\d+", frozenset({"title", "body"})),
    ("POST", rf"{_REPO}/issues/\d+/comments", frozenset({"body"})),
    ("POST", rf"{_REPO}/issues/\d+/assignees", frozenset({"assignees"})),
    ("POST", rf"{_REPO}/pulls/\d+/comments/\d+/replies", frozenset({"body"})),
)


@lru_cache
def app_key() -> tuple[str, Any]:
    """The App's private key as GitHub hands it out, and its public half."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
    return pem.decode(), key.public_key()


def _user(user_id: int) -> dict[str, Any]:
    if user_id == BOT_ID:
        return {"id": BOT_ID, "login": LOGIN, "type": "Bot"}
    return {"id": user_id, "login": f"user-{user_id}", "type": "User"}


def _matches(name: str, pattern: str) -> bool:
    """GitHub's way: ``*`` stays inside one part of the name."""
    parts, wanted = name.split("/"), pattern.split("/")
    return len(parts) == len(wanted) and all(map(fnmatch.fnmatchcase, parts, wanted))


@dataclass
class Repo:
    path: str
    id: int = 1
    default_branch: str = "main"
    archived: bool = False
    branches: set[str] = field(default_factory=lambda: {"main", "feature/x"})
    #: ``branch -> (commit, committer name, committer email)`` where it is not the bot's.
    tips: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    #: Patterns of the classic branch protection rules.
    classic: list[str] = field(default_factory=lambda: ["main"])
    #: ``pattern -> rule types`` of the rulesets.
    rulesets: dict[str, list[str]] = field(default_factory=dict)
    pulls: dict[int, dict[str, Any]] = field(default_factory=dict)
    comments: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    replies: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    reviews: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    #: The names of what happened to a pull request, oldest first.
    timeline: dict[int, list[str]] = field(default_factory=dict)
    files: list[dict[str, Any]] = field(default_factory=list)
    commits: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    jobs: list[dict[str, Any]] = field(default_factory=list)
    logs: dict[int, bytes] = field(default_factory=dict)


@dataclass
class Minted:
    repo: str
    permissions: dict[str, str]
    ended: bool = False


class Denied(Exception):
    pass


class FakeGithub(FakeForge):
    # The address is the one ``ip`` below; the product connects to what it looked up.
    ip = "93.184.216.34"
    hosts = frozenset({"api.github.com", ip})
    allowed_writes = ALLOWED_WRITES

    def __init__(self) -> None:
        super().__init__()
        self.repos: dict[str, Repo] = {}
        #: Old path -> where it went.
        self.moved: dict[str, str] = {}
        self.app: dict[str, Any] = {"id": APP_ID, "slug": "acme-app"}
        self.bot = _user(BOT_ID)
        self.granted = {
            "actions": "read",
            "contents": "write",
            "metadata": "read",
            "pull_requests": "write",
        }
        self.tokens: dict[str, Minted] = {}
        #: Changes to the next mint answers.
        self.mint_answer: dict[str, Any] = {}
        #: The owner the App is installed on, with a slash; empty for any.
        self.installed_on = ""
        #: Paths answered with 403 whatever the token.
        self.deny = ""
        #: Paths answered with a redirect.
        self.redirect = ""
        #: Whether a bot is told the pattern of a classic rule.
        self.tells_patterns = True
        #: Where the log of a job is handed out from.
        self.log_url = f"https://logs.example/signed/log?sig={LOG_QUERY}"
        self.log_answer: tuple[int, dict[str, str]] = (200, {})

    # -- setting it up -------------------------------------------------------------

    def add_repo(self, path: str, **values: Any) -> Repo:
        repo = Repo(path, id=len(self.repos) + 1, **values)
        self.repos[path] = repo
        return repo

    def add_pull(self, repo: Repo, *, author: int = BOT_ID, **values: Any) -> int:
        number = max(repo.pulls, default=0) + 1
        head = values.pop("head", "feature/x")
        base = values.pop("base", "main")
        repo.pulls[number] = {
            "number": number,
            "node_id": f"PR_{repo.id}_{number}",
            "title": "Add x",
            "body": None,
            "state": "open",
            "draft": False,
            "merged_at": None,
            "user": _user(author),
            "head": {"ref": head, "sha": "a" * 40, "repo": {"id": repo.id}},
            "base": {"ref": base, "sha": "b" * 40, "repo": {"id": repo.id}},
            "auto_merge": None,
            "mergeable_state": "clean",
            "html_url": f"https://github.com/{repo.path}/pull/{number}",
            **values,
        }
        for notes in (repo.comments, repo.replies, repo.reviews):
            notes[number] = []
        repo.timeline[number] = ["committed"]
        return number

    def note(self, body: str, author: int = HUMAN_ID, **values: Any) -> dict[str, Any]:
        self._next_id += 1
        return {"id": self._next_id, "body": body, "user": _user(author), **values}

    # -- looking at it ---------------------------------------------------------------

    @property
    def forge_writes(self) -> list[Seen]:
        """The writes that change something, so without tokens and questions."""
        return [
            seen
            for seen in self.writes
            if not seen.path.startswith(("/app/", "/installation/"))
            and not (seen.path == "/graphql" and seen.body["query"].startswith("query("))
        ]

    @property
    def live_tokens(self) -> list[Minted]:
        return [token for token in self.tokens.values() if not token.ended]

    def assert_only_allowed_writes(self) -> None:
        super().assert_only_allowed_writes()
        for seen in self.requests:
            assert "/reviews/" not in seen.path, seen.path
            if seen.path == "/graphql":
                text = seen.body["query"]
                assert _READY.fullmatch(text) or _RULES.fullmatch(text), text

    # -- answering -------------------------------------------------------------------

    def _answer(self, method: str, target: str, headers: dict[str, str], raw: bytes) -> Any:
        parts = urlsplit(target)
        query = {key: values[-1] for key, values in parse_qs(parts.query).items()}
        body = json.loads(raw) if raw else None
        lowered = {key.lower(): value for key, value in headers.items()}
        self.requests.append(Seen(method, parts.path, query, lowered, body))
        if lowered["x-fake-host"] == self.ip:
            status, extra = self.log_answer
            return status, extra, self.repos_log
        if self.canned:
            return self.canned.pop(0)
        try:
            status, value, extra = self._route(
                method,
                [unquote(part) for part in parts.path.strip("/").split("/")],
                query,
                body,
                lowered.get("authorization", "").removeprefix("Bearer "),
            )
        except Denied:
            return self._json(403, {"message": "Resource not accessible by integration"})
        if self.drop_after_write and method in ("POST", "PATCH") and path_changes(parts.path):
            self.drop_after_write -= 1
            return None
        return self._json(status, value, extra)

    @property
    def repos_log(self) -> bytes:
        return next((log for repo in self.repos.values() for log in repo.logs.values()), b"")

    def _as_app(self, token: str) -> bool:
        try:
            claims = jwt.decode(token, app_key()[1], algorithms=["RS256"])
        except jwt.PyJWTError:
            return False
        return claims["iss"] == str(APP_ID)

    def _route(
        self, method: str, path: list[str], query: dict[str, str], body: Any, token: str
    ) -> tuple[int, Any, dict[str, str]]:
        missing: tuple[int, Any, dict[str, str]] = (404, {"message": "Not Found"}, {})
        unknown: tuple[int, Any, dict[str, str]] = (401, {"message": "Bad credentials"}, {})
        if self.deny and re.search(self.deny, "/".join(path)):
            raise Denied
        if self.redirect and re.search(self.redirect, "/".join(path)):
            return 302, {}, {"Location": "https://logs.example/x"}
        if path[0] == "app":
            return self._app(method, path, body) if self._as_app(token) else unknown
        mine = self.tokens.get(token)
        if mine is None or mine.ended:
            return unknown
        if (method, path) == ("DELETE", ["installation", "token"]):
            mine.ended = True
            return 204, None, {}
        if path[0] == "users":
            return (200, self.bot, {}) if path[1] == LOGIN else missing
        if path[0] == "user":
            return 200, _user(int(path[1])), {}

        def need(**wanted: str) -> None:
            for name, level in wanted.items():
                if mine.permissions.get(name) not in ("write", level):
                    raise Denied

        if path == ["graphql"]:
            return self._graphql(body, mine)
        if path[0] != "repos" or len(path) < 3:
            return missing
        named = "/".join(path[1:3])
        if named in self.moved:
            # The documented pair: 301 for a read, 307 for anything else.
            status = 301 if method == "GET" else 307
            return status, {"message": "Moved"}, {"Location": "https://api.github.com/r/1"}
        repo = next(
            (r for key, r in self.repos.items() if key.casefold() == named.casefold()), None
        )
        if repo is None or repo.path.casefold() != mine.repo.casefold():
            return missing
        rest = path[3:]

        def page(rows: list[Any], within: str = "") -> tuple[int, Any, dict[str, str]]:
            number, size = int(query.get("page", 1)), int(query.get("per_page", 30))
            window = rows[(number - 1) * size : number * size]
            more = {"Link": '<https://api.github.com/x?page=9>; rel="next"'}
            shown = {"total_count": len(rows), within: window} if within else window
            return 200, shown, more if number * size < len(rows) else {}

        if not rest:
            return (
                200,
                {
                    "id": repo.id,
                    "full_name": repo.path,
                    "default_branch": repo.default_branch,
                    "archived": repo.archived,
                },
                {},
            )
        if rest[0] == "branches":
            need(contents="read")
            if len(rest) == 1:
                rows = [self._branch(repo, name) for name in sorted(repo.branches)]
                return page([row for row in rows if row["protected"]])
            return (200, self._branch(repo, rest[1]), {}) if rest[1] in repo.branches else missing
        if rest[:2] == ["rules", "branches"]:
            return page([{"type": rule} for rule in self._rules(repo, rest[2])])
        if rest[0] == "actions":
            need(actions="read")
            if rest[1] == "runs":
                return page(repo.jobs, "jobs") if rest[3:] else page(repo.runs, "workflow_runs")
            job = next((row for row in repo.jobs if row["id"] == int(rest[2])), None)
            if job is None:
                return missing
            return (302, "", {"Location": self.log_url}) if rest[3:] else (200, job, {})
        need(pull_requests="read" if method == "GET" else "write")
        if rest == ["pulls"]:
            if method == "POST":
                number = self.add_pull(repo, **body)
                return 201, repo.pulls[number], {}
            rows = [
                row
                for row in repo.pulls.values()
                if query.get("state", "open") in ("all", row["state"])
                and query.get("head", f":{row['head']['ref']}").endswith(f":{row['head']['ref']}")
                and query.get("base", row["base"]["ref"]) == row["base"]["ref"]
            ]
            return page(sorted(rows, key=lambda row: -row["number"]))
        number = int(rest[1])
        if number not in repo.pulls:
            return missing
        pull, tail = repo.pulls[number], rest[2:]
        if rest[0] == "issues":
            if tail == ["assignees"]:
                pull["assignees"] = body["assignees"]
                return 201, {}, {}
            if tail == ["comments"]:
                if method == "POST":
                    repo.comments[number].append(self.note(body["body"], BOT_ID))
                    return 201, repo.comments[number][-1], {}
                return page(repo.comments[number])
            if tail == ["timeline"]:
                return page([{"event": name} for name in repo.timeline[number]])
            return missing
        if not tail:
            if method == "PATCH":
                pull.update(body)
            return 200, pull, {}
        if tail == ["comments"]:
            return page(repo.replies[number])
        if tail[0] == "comments" and tail[2:] == ["replies"] and method == "POST":
            note = self.note(body["body"], BOT_ID, in_reply_to_id=int(tail[1]))
            repo.replies[number].append(note)
            return 201, note, {}
        lists = {"files": repo.files, "commits": repo.commits, "reviews": repo.reviews[number]}
        return page(lists[tail[0]]) if tail[0] in lists else missing

    def _app(self, method: str, path: list[str], body: Any) -> tuple[int, Any, dict[str, str]]:
        if len(path) == 1:
            return 200, self.app, {}
        if path[2] != str(INSTALLATION_ID):
            return 404, {"message": "Not Found"}, {}
        if len(path) == 3:
            return 200, {"id": INSTALLATION_ID, "permissions": self.granted}, {}
        assert method == "POST" and path[3] == "access_tokens"
        repo = next(
            (
                one
                for one in self.repos.values()
                if one.path.partition("/")[2] == body["repositories"][0]
                and one.path.startswith(self.installed_on)
            ),
            None,
        )
        levels = {"read": 1, "write": 2}
        if repo is None or any(
            levels[level] > levels.get(self.granted.get(name, ""), 0)
            for name, level in body["permissions"].items()
        ):
            return 422, {"message": "The permissions requested are not granted"}, {}
        value = f"{MINTED}-{len(self.tokens)}"
        given = {"metadata": "read", **body["permissions"]}
        self.tokens[value] = Minted(repo.path, given)
        answer = {
            "token": value,
            "expires_at": "2027-01-31T10:00:00Z",
            "permissions": given,
            "repositories": [{"full_name": repo.path}],
        }
        return 201, {**answer, **self.mint_answer}, {}

    def _graphql(self, body: Any, mine: Minted) -> tuple[int, Any, dict[str, str]]:
        values = body["variables"]
        if _READY.fullmatch(body["query"]):
            for repo in self.repos.values():
                for pull in repo.pulls.values():
                    if pull["node_id"] == values["id"] and repo.path == mine.repo:
                        if [mine.permissions.get(n) for n in ("contents", "pull_requests")] == [
                            "write",
                            "write",
                        ]:
                            pull["draft"] = False
                            shown = {"number": pull["number"], "isDraft": False}
                            done = {"markPullRequestReadyForReview": {"pullRequest": shown}}
                            return 200, {"data": done}, {}
            said = "Resource not accessible by integration"
            return 200, {"data": None, "errors": [{"message": said}]}, {}
        repo = self.repos[f"{values['owner']}/{values['name']}"]
        assert repo.path == mine.repo and _RULES.fullmatch(body["query"])
        found: dict[str, Any] = {}
        for key, ref in values.items():
            if key[1:].isdecimal():
                name = ref.removeprefix("refs/heads/")
                rule = next((one for one in repo.classic if _matches(name, one)), None)
                shown = {"pattern": rule} if rule and self.tells_patterns else None
                found[key] = {"refUpdateRule": shown}
        return 200, {"data": {"repository": found}}, {}

    def _rules(self, repo: Repo, name: str) -> list[str]:
        return [
            rule
            for pattern, rules in repo.rulesets.items()
            if pattern == "~ALL" or _matches(name, pattern)
            for rule in rules
        ]

    def _branch(self, repo: Repo, name: str) -> dict[str, Any]:
        classic = any(_matches(name, pattern) for pattern in repo.classic)
        bot = ("a" * 40, LOGIN, f"{BOT_ID}+{LOGIN}@users.noreply.github.com")
        sha, person, email = repo.tips.get(name, bot)
        return {
            "name": name,
            "commit": {"sha": sha, "commit": {"committer": {"name": person, "email": email}}},
            "protected": classic or bool(self._rules(repo, name)),
            "protection": {"enabled": classic},
        }


def path_changes(path: str) -> bool:
    """Whether a POST or PATCH to ``path`` changes a repository."""
    return path.startswith("/repos/")


@contextmanager
def running_github() -> Iterator[FakeGithub]:
    fake = FakeGithub()
    try:
        yield fake
    finally:
        fake.close()
