"""The merge-request verbs the owner device runs for a node.

A node sends a verb and fields. Both are looked up in the table at the end of this file:
a verb that is not there is refused (``mac_only``), and so is a field its verb does not
list. That table is the whole authority. Merging, approving, closing, labels, reviewers,
auto-merge and starting a pipeline are not refused one by one; they were never written.

Every field value is checked before the first call to the forge, so refused text sends
nothing at all.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator import atomic_files
from local_operator.network import store as network_store
from local_operator.network.credentials.forge import facts, gitlab_api, mirror
from local_operator.network.credentials.forge.api import (
    CALL_DEADLINE_S,
    REPLY_TEXT_BYTES,
    UnconfirmedWrite,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.gate import canonical_repo
from local_operator.network.credentials.forge.gitlab_api import Gitlab
from local_operator.network.credentials.forge.quick_action import (
    find_quick_action,
    has_control_character,
)

logger = logging.getLogger(__name__)

facts.register_facts("gitlab", gitlab_api.GitlabFacts())

MAX_TEXT_CHARS = 100_000
_NOTE_CHARS = 16_000
#: The most of a name, a path or a title. With the limits above it keeps any one item of a
#: list far below what a mesh record holds (8 MiB), whatever the forge has stored.
_NAME_CHARS = 1000
_TITLE_CHARS = 255
_DEFAULT_PER_PAGE = 20

# -- fields ----------------------------------------------------------------------


def _bad(name: str, why: str) -> ForgeRefusal:
    return ForgeRefusal("forge_error", f"{name} {why}. Nothing was sent.")


def _whole(low: int, high: int) -> Callable[[str, Any], int]:
    def check(name: str, value: Any) -> int:
        # bool is an int in Python, and True would become request number 1.
        if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
            raise _bad(name, f"must be a whole number from {low} to {high}")
        return value

    return check


def _matching(pattern: str, what: str) -> Callable[[str, Any], str]:
    compiled = re.compile(pattern)

    def check(name: str, value: Any) -> str:
        if not isinstance(value, str) or not compiled.fullmatch(value):
            raise _bad(name, f"must be {what}")
        return value

    return check


def _branch(name: str, value: Any) -> str:
    """A branch name git itself would accept (``git check-ref-format``)."""
    if (
        not isinstance(value, str)
        or not 0 < len(value) <= 255
        or re.search(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{|//|/\.|\.lock(?:/|$)", value)
        or value[0] in "-/."
        or value[-1] in "/."
        or value == "@"
        or not value.isprintable()
    ):
        raise _bad(name, "is not a branch name")
    return value


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise _bad(name, "must be text")
    if len(value) > MAX_TEXT_CHARS:
        raise ForgeRefusal(
            "too_large", f"{name} is longer than {MAX_TEXT_CHARS} characters. Nothing was sent."
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _bad(name, "is not valid text") from None
    if has_control_character(value):
        raise _bad(name, "has a control character other than tab and line breaks")
    found = find_quick_action(value)
    if found is not None:
        shown = found if len(found) <= 60 else found[:59] + "…"
        raise ForgeRefusal(
            "quick_action",
            f'The line "{shown}" in {name} would run as a command on the forge. Put a word '
            "before the slash. Nothing was sent.",
            field=name,
        )
    return value


def _body(name: str, value: Any) -> str:
    text = _text(name, value)
    if not text.strip():
        raise _bad(name, "is empty")
    return text


def _title(name: str, value: Any) -> str:
    text = _body(name, value)
    if len(text) > _TITLE_CHARS or not text.isprintable():
        raise _bad(name, f"must be one line of at most {_TITLE_CHARS} printable characters")
    # A draft marker in front must not hide what the title starts with once it is removed.
    _text(name, gitlab_api.without_draft(text))
    return text


def _as_draft(title: str) -> str:
    """``title`` as GitLab stores it for a draft: the mark is part of the title there."""
    if gitlab_api.without_draft(title) != title:
        return title
    marked = f"Draft: {title}"
    if len(marked) > _TITLE_CHARS:
        room = _TITLE_CHARS - len(marked) + len(title)
        raise _bad("title", f"of a draft must be at most {room} characters")
    return marked


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise _bad(name, "must be true or false")
    return value


_ID = _whole(1, 2**53)
_REQUEST_ID = _matching(r"[A-Za-z0-9_-]{8,128}", "8 to 128 letters, digits, - or _")

# -- replays -----------------------------------------------------------------------

#: How long after a write whose answer was lost before "the forge does not show it" is
#: believed: the forge may still be finishing it. Longer than one whole call.
SETTLE_S = CALL_DEADLINE_S + 30
#: Records kept per device; the oldest go first. Each device has its own folder, so one
#: device cannot push out another's.
_KEEP = 1000

_LOCKS = [threading.Lock() for _ in range(64)]


class ReplayStore:
    """The first result of each write, kept on disk so that a retry never writes twice.

    A record is written BEFORE the forge is called. One that still says ``sent`` therefore
    means the answer was lost, by the network or by a relay that stopped, and the forge is
    asked whether the write is there before anything is sent again.
    """

    def __init__(self, root: Path, device_id: str) -> None:
        self._folder = (
            network_store.network_root(root) / "forge-requests" / _digest([device_id])[:32]
        )

    def once(
        self,
        *,
        request_id: str,
        binding: list[Any],
        mark: Callable[[], int],
        find: Callable[[int], dict[str, Any] | None],
        send: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """The recorded result of ``request_id``, or that of ``send``.

        ``mark`` is the newest item before the write and ``find`` looks for this write among
        items newer than that, so an identical older comment is never mistaken for it.
        """
        name = _digest([request_id])
        with _LOCKS[int(name[:8], 16) % len(_LOCKS)]:
            path = self._folder / f"{name}.json"
            digest = _digest(binding)
            earlier = self._load(path)
            if earlier is None:
                since = mark()
            else:
                if earlier.get("digest") != digest:
                    raise ForgeRefusal(
                        "forge_error",
                        "this request id was already used for something else. Nothing was sent.",
                    )
                if earlier["state"] == "done":
                    return dict(earlier["result"])
                since = int(earlier["mark"])
                try:
                    found = find(since)
                except ForgeRefusal as refusal:
                    raise UnconfirmedWrite(refusal.code, refusal.message) from None
                if found is not None:
                    self._save(path, {**earlier, "state": "done", "result": found})
                    return found
                if abs(time.time() - float(earlier["at"])) < SETTLE_S:
                    raise UnconfirmedWrite(
                        "forge_error",
                        "the forge does not show this yet; give it two minutes",
                    )
            record = {"digest": digest, "state": "sent", "mark": since, "at": time.time()}
            self._save(path, record)
            try:
                result = send()
            except UnconfirmedWrite:
                raise
            except ForgeRefusal:
                # Certainly not written this time. An earlier try may still have been.
                if earlier is None:
                    path.unlink(missing_ok=True)
                else:
                    self._save(path, earlier)
                raise
            try:
                self._save(path, {**record, "state": "done", "result": result})
            except OSError as exc:
                # It was written, so say so. The record still says ``sent``: a retry looks.
                logger.warning("forge: a result was not recorded (%s)", type(exc).__name__)
            return result

    def _load(self, path: Path) -> dict[str, Any] | None:
        try:
            raw = path.read_text("utf-8")
        except FileNotFoundError:
            return None
        try:
            record = json.loads(raw)
            if record["state"] == "done":
                return {**record, "result": dict(record["result"])}
            return {**record, "mark": int(record["mark"]), "at": float(record["at"])}
        except (ValueError, KeyError, TypeError):
            # Guessing "never sent" from a damaged record is how a second write happens.
            raise ForgeRefusal(
                "forge_error",
                "the record of this request cannot be read, so it was not sent again. Check "
                "the forge for it.",
            ) from None

    def _save(self, path: Path, record: dict[str, Any]) -> None:
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        fresh = not path.exists()
        atomic_files.atomic_write_text(path, json.dumps(record), mode=0o600, fsync=True)
        if fresh:
            self._prune()

    def _prune(self) -> None:
        records = []
        for path in self._folder.glob("*.json"):
            try:
                records.append((path.stat().st_mtime, path))
            except FileNotFoundError:
                continue
        for _, path in sorted(records, key=lambda row: row[0])[:-_KEEP]:
            path.unlink(missing_ok=True)


def _digest(parts: list[Any]) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


# -- what a node is shown ------------------------------------------------------------


def _short(value: Any) -> Any:
    """A name, number or flag of the forge's, cut to a sane length; nothing nested."""
    if isinstance(value, str) and len(value) > _NAME_CHARS:
        return value[: _NAME_CHARS - 1] + "…"
    return value if isinstance(value, str | int | float) else None


def _pick(row: Mapping[str, Any], *names: str) -> dict[str, Any]:
    return {name: _short(row.get(name)) for name in names}


def _login(row: Mapping[str, Any]) -> Any:
    author = row.get("author")
    return _short(author.get("username")) if isinstance(author, dict) else None


def _long(row: Mapping[str, Any], name: str, limit: int) -> dict[str, Any]:
    """A text field, with ``<name>_cut`` beside it when it did not fit."""
    text = row.get(name)
    if not isinstance(text, str):
        return {name: None}
    return {name: text[:limit], **({f"{name}_cut": True} if len(text) > limit else {})}


def _request_view(row: dict[str, Any]) -> dict[str, Any]:
    pipeline = row.get("head_pipeline")
    return {
        "number": _short(row.get("iid")),
        **_pick(row, "title", "state", "draft", "source_branch", "target_branch", "sha"),
        "author": _login(row),
        "url": _short(row.get("web_url")),
        "merge_status": _short(row.get("detailed_merge_status")),
        "auto_merge": _short(row.get("merge_when_pipeline_succeeds")),
        "pipeline": _pick(pipeline, "id", "status") if isinstance(pipeline, dict) else None,
        **_long(row, "description", MAX_TEXT_CHARS),
    }


def _written(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": _short(row.get("iid")),
        "url": _short(row.get("web_url")),
        **_pick(row, "title", "draft"),
    }


def _note_view(note: dict[str, Any]) -> dict[str, Any]:
    position = note.get("position")
    view = {
        "author": _login(note),
        **_pick(note, "id", "created_at", "system", "resolvable", "resolved"),
        **_long(note, "body", _NOTE_CHARS),
    }
    if isinstance(position, dict):
        view["position"] = _pick(position, "old_path", "old_line", "new_path", "new_line")
    return view


def _thread_view(thread: dict[str, Any]) -> dict[str, Any]:
    notes = [_note_view(note) for note in thread.get("notes") or []]
    kept = _fit(notes)
    view = {"id": _short(thread.get("id")), "notes": kept}
    if len(kept) < len(notes):
        view["notes_omitted"] = len(notes) - len(kept)
    return view


def _diff_view(row: dict[str, Any]) -> dict[str, Any]:
    view = {
        **_pick(row, "old_path", "new_path", "new_file", "renamed_file", "deleted_file"),
        **_long(row, "diff", REPLY_TEXT_BYTES // 2),
    }
    if row.get("too_large") or row.get("collapsed"):
        # The forge itself left the text out; an empty diff must not read as "no change".
        view["diff_cut"] = True
    return view


def _commit_view(row: dict[str, Any]) -> dict[str, Any]:
    names = ("id", "title", "author_name", "author_email", "committer_name", "committer_email")
    return _pick(row, *names, "created_at")


def _fit(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The leading items that fit one reply; always at least one."""
    room = REPLY_TEXT_BYTES
    kept: list[dict[str, Any]] = []
    for item in items:
        room -= len(json.dumps(item))
        if kept and room < 0:
            break
        kept.append(item)
    return kept


# -- the verbs -----------------------------------------------------------------------


@dataclass
class _Call:
    """One checked operation: the caller's context, the project and the fields."""

    ctx: Any
    verb: str
    fields: dict[str, Any]
    api: Gitlab

    def once(
        self,
        *,
        mark: Callable[[], int],
        find: Callable[[int], dict[str, Any] | None],
        send: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        return ReplayStore(self.ctx.server.root, self.ctx.device_id).once(
            request_id=self.ctx.job.request_id,
            binding=[self.ctx.worker.name, self.verb, self.fields],
            mark=mark,
            find=find,
            send=send,
        )

    def link(self) -> str:
        """Where a person looks at what this call is about."""
        requests = f"https://{self.ctx.worker.host}/{self.api.path}/-/merge_requests"
        number = self.fields.get("number")
        return f"{requests}/{number}" if number else requests

    def own_request(self) -> dict[str, Any]:
        """The request, refused unless the bot wrote it and nothing will merge it.

        Auto-merge matters here as much as for a push: GitLab merges such a request the
        moment its last check passes, and "is not a draft" is one of the checks.
        """
        row = self.api.request(self.fields["number"])
        if gitlab_api.user_id(row) != self.ctx.worker.bot_id:
            raise ForgeRefusal(
                "not_ours",
                f"Request {self.fields['number']} was not opened by {self.ctx.worker.login}. "
                "Nothing was changed.",
            )
        if gitlab_api.is_auto_merge(row):
            raise ForgeRefusal(
                "auto_merge_on",
                f"Request {self.fields['number']} is set to merge by itself, and this change "
                "could set that off. Nothing was changed.",
            )
        return row


def _check(call: _Call) -> dict[str, Any]:
    worker, api = call.ctx.worker, call.api
    gitlab_api.bot_account(api.http, worker)
    token = api.token_facts()
    scopes = [str(scope) for scope in token.get("scopes") or []]
    access = api.bot_access()
    problem = ""
    if api.project.get("archived") is not False:
        problem = f"{api.path} is archived"
    elif access < gitlab_api.DEVELOPER:
        problem = f"{worker.login} is not a Developer on {api.path}"
    elif "api" not in scopes or token.get("active") is not True:
        problem = f"the credential of {worker.login} is not active with the api scope"
    if problem:
        raise ForgeRefusal("forge_error", problem)
    return {
        "worker": worker.login,
        "id": worker.bot_id,
        "repo": api.path,
        "scopes": scopes,
        "expires": token.get("expires_at"),
        "access_level": access,
        "archived": False,
    }


def _check_branches(call: _Call) -> None:
    """Both branches exist, and the source is one the bot may push to.

    The push rules let the bot push where it has an open request. So a request opened from
    somebody else's branch would hand that branch over, whoever else has one open from it.
    """
    api, ctx = call.api, call.ctx
    source, target = call.fields["source"], call.fields["target"]
    tip = api.branch_tip(source)
    for name, there in ((source, tip is not None), (target, api.branch(target) is not None)):
        if not there:
            raise ForgeRefusal("forge_error", f"{api.path} has no branch {name}. Nothing was sent.")
    assert tip is not None
    ref = f"refs/heads/{source}"
    facts.require_bot_branch(
        ref=ref,
        tip=tip,
        bot=facts.identity(ctx.worker, ctx.server.root),
        made=mirror.was_made_by_bot(ctx, api.path, ref, tip.sha),
    )


def _open(call: _Call) -> dict[str, Any]:
    f, api = call.fields, call.api
    source, target = f["source"], f["target"]
    if source == target:
        raise _bad("target", "must differ from source")
    title = _as_draft(f["title"]) if f.get("draft") else f["title"]

    def find(since: int) -> dict[str, Any] | None:
        for row in api.requests_since(since, source, target):
            if gitlab_api.user_id(row) == call.ctx.worker.bot_id:
                return _written(row)
        return None

    def send() -> dict[str, Any]:
        _check_branches(call)  # here, so that a later try is checked again
        return _written(
            api.create_request(
                title=title, description=f.get("description", ""), source=source, target=target
            )
        )

    return call.once(mark=api.newest_request, find=find, send=send)


def _say(call: _Call) -> dict[str, Any]:
    """``comment`` and ``reply``: one note, on the request or in one of its threads."""
    f, api = call.fields, call.api
    number, body, thread = f["number"], f["body"], f.get("discussion")

    def shown(note: dict[str, Any]) -> dict[str, Any]:
        base, note_id = call.link(), _short(note.get("id"))
        url = f"{base}#note_{note_id}" if note_id else base
        return {"number": number, "note": note_id, "url": url}

    def find(since: int) -> dict[str, Any] | None:
        newer = (
            api.replies_since(since, number, thread) if thread else api.notes_since(since, number)
        )
        for note in newer:
            if gitlab_api.user_id(note) == call.ctx.worker.bot_id and _same(note.get("body"), body):
                return shown(note)
        return None

    return call.once(
        mark=lambda: api.newest_note(number),
        find=find,
        send=lambda: shown(
            api.create_reply(number, thread, body) if thread else api.create_note(number, body)
        ),
    )


def _same(stored: Any, sent: str) -> bool:
    """Whether a stored note is the text that was sent; GitLab drops CRs and outer space."""
    return isinstance(stored, str) and (
        stored.replace("\r", "").strip() == sent.replace("\r", "").strip()
    )


def _change(call: _Call, row: dict[str, Any], changes: dict[str, str]) -> dict[str, Any]:
    """Update the bot's own request. Writing the same values twice changes nothing, so a
    lost answer needs no search: the retry just writes them again.

    GitLab reads the STORED description for commands again on any update, as the bot. It
    removes them when it stores one, so there should be none; one that is there all the same
    is not set off from here.
    """
    number = call.fields["number"]
    stored = row.get("description")
    if "description" not in changes and isinstance(stored, str) and find_quick_action(stored):
        raise ForgeRefusal(
            "quick_action",
            f"The description of request {number} has a line that would run as a command on "
            "the forge. Edit the description first. Nothing was changed.",
            field="description",
        )
    return _written(call.api.update_request(number, changes))


def _edit(call: _Call) -> dict[str, Any]:
    changes = {key: call.fields[key] for key in ("title", "description") if key in call.fields}
    if not changes:
        raise _bad("edit", "needs a title or a description")
    row = call.own_request()
    title = changes.get("title")
    if title and row.get("draft"):
        # GitLab keeps "draft" in the title, so a plain new title would mark it ready.
        changes["title"] = _as_draft(title)
    return _change(call, row, changes)


def _ready(call: _Call) -> dict[str, Any]:
    row = call.own_request()
    if not row.get("draft"):
        return _written(row)
    title = _title("title", gitlab_api.without_draft(str(row.get("title") or "")))
    return _change(call, row, {"title": title})


def _listing(
    view: Callable[[dict[str, Any]], dict[str, Any]], *path: str
) -> Callable[[_Call], dict[str, Any]]:
    """A paged read; ``number`` or ``pipeline`` in ``path`` stands for that field."""

    def read(call: _Call) -> dict[str, Any]:
        page = call.fields.get("page", 1)
        rows, following = call.api.page(
            *(call.fields.get(part, part) for part in path),
            page=page,
            per_page=call.fields.get("per_page", _DEFAULT_PER_PAGE),
        )
        items = [view(row) for row in rows]
        kept = _fit(items)
        return {
            "items": kept,
            "page": page,
            "next_page": following,
            # Left out of THIS page for size; a smaller per_page reaches them.
            "omitted": len(items) - len(kept),
        }

    return read


def _job_log(call: _Call) -> dict[str, Any]:
    job = call.api.job(call.fields["job"])
    return {
        **_pick(job, "id", "name", "status"),
        **call.api.job_log(call.fields["job"], call.fields.get("offset")),
    }


@dataclass(frozen=True)
class _Verb:
    run: Callable[[_Call], dict[str, Any]]
    needs: Mapping[str, Callable[[str, Any], Any]]
    may: Mapping[str, Callable[[str, Any], Any]]
    #: Creates something, so it goes through :class:`ReplayStore`.
    once: bool = False


_PAGING = {"page": _whole(1, 100_000), "per_page": _whole(1, 100)}
_NUMBER = {"number": _ID}
_THREAD = {"discussion": _matching(r"[0-9a-f]{40}", "a 40-character discussion id")}

_VERBS: dict[str, _Verb] = {
    "check": _Verb(_check, {}, {}),
    "open": _Verb(
        _open,
        {"title": _title, "source": _branch, "target": _branch},
        {"description": _text, "draft": _flag},
        once=True,
    ),
    "comment": _Verb(_say, {**_NUMBER, "body": _body}, {}, once=True),
    "reply": _Verb(_say, {**_NUMBER, **_THREAD, "body": _body}, {}, once=True),
    "edit": _Verb(_edit, _NUMBER, {"title": _title, "description": _text}),
    "ready": _Verb(_ready, _NUMBER, {}),
    "request": _Verb(
        lambda call: _request_view(call.api.request(call.fields["number"])), _NUMBER, {}
    ),
    "diff": _Verb(_listing(_diff_view, "merge_requests", "number", "diffs"), _NUMBER, _PAGING),
    "discussions": _Verb(
        _listing(_thread_view, "merge_requests", "number", "discussions"), _NUMBER, _PAGING
    ),
    "commits": _Verb(
        _listing(_commit_view, "merge_requests", "number", "commits"), _NUMBER, _PAGING
    ),
    "pipelines": _Verb(
        _listing(
            lambda row: _pick(row, "id", "status", "ref", "sha", "source", "web_url"),
            "merge_requests",
            "number",
            "pipelines",
        ),
        _NUMBER,
        _PAGING,
    ),
    "jobs": _Verb(
        _listing(
            lambda row: _pick(row, "id", "name", "stage", "status", "web_url"),
            "pipelines",
            "pipeline",
            "jobs",
        ),
        {"pipeline": _ID},
        _PAGING,
    ),
    "job_log": _Verb(_job_log, {"job": _ID}, {"offset": _whole(0, 2**40)}),
}


def handle(ctx: Any, verb: str, fields: Any) -> dict[str, Any]:
    """Check everything a node sent, then run one verb."""
    spec = _VERBS.get(verb) if isinstance(verb, str) else None
    if spec is None:
        raise ForgeRefusal(
            "mac_only",
            "Only the listed operations run for this device. Merging, approving and starting "
            "pipelines happen on the owner device: ask the manager session there.",
        )
    if not isinstance(fields, dict):
        raise _bad("fields", "must be an object")
    known = {
        "repo": lambda _name, value: canonical_repo(ctx.worker, value),
        **spec.needs,
        **spec.may,
    }
    unknown = [name for name in fields if name not in known]
    if unknown:
        # Counted, not quoted: the names are whatever the sender made up.
        raise _bad(verb, f"does not take {len(unknown)} of the fields it was given")
    missing = [name for name in ("repo", *spec.needs) if name not in fields]
    if missing:
        raise _bad(verb, f"needs {', '.join(missing)}")
    checked = {name: known[name](name, value) for name, value in fields.items()}
    if ctx.worker.kind != "gitlab":
        raise ForgeRefusal("forge_error", f"requests on {ctx.worker.host} are not available yet")
    if spec.once:
        # Without an id a retry could not be told from a second request.
        _REQUEST_ID("request_id", ctx.job.request_id)

    def before_write() -> None:
        ctx.job.check()  # raises once the job was cancelled or cut off
        ctx.recheck()
        # From here on the answer counts, also when the job is ended before it comes.
        ctx.job.settled = True

    http = gitlab_api.connect(ctx.worker, root=ctx.server.root, before_write=before_write)
    api = Gitlab(http, ctx.worker, checked["repo"])
    call = _Call(ctx, verb, checked, api)
    try:
        return spec.run(call)
    except UnconfirmedWrite as lost:
        done = "posted" if spec.once else "saved"
        raise UnconfirmedWrite(
            lost.code,
            f"{lost.message}. It may have been {done}: look at {call.link()}. Running the same "
            "command again is safe; it is not written twice.",
        ) from None


def _handler(verb: str) -> Callable[[Any, dict[str, Any]], dict[str, Any]]:
    return lambda ctx, fields: handle(ctx, verb, fields)


#: What ``dispatch`` registers.
HANDLERS: dict[str, Callable[[Any, dict[str, Any]], dict[str, Any]]] = {
    verb: _handler(verb) for verb in _VERBS
}
