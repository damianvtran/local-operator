"""``forge-agent``: the bot's git and merge-request commands on a borrowing device.

It holds no credential and decides nothing. Each command is one verb and its fields, sent
through this device's relay to the device that owns the bot, which applies every rule
again; what is checked here only gives a quicker answer. ``commit`` and ``push`` are git
itself with the bot's identity.

Results go to stdout. A refusal is one ``[code] sentence`` on stderr with exit status 1; the
code is the same in every language, and so are the ``check`` line and the JSON results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from local_operator import atomic_files
from local_operator.i18n.boot import activate_resolved_locale
from local_operator.i18n.keys import cli_forge_agent as copy
from local_operator.i18n.text import tr
from local_operator.network.credentials.forge import node_env
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.refusal_text import refusal_line

_t = tr("cli.forge_agent")

#: How long one command waits for its result.
WAIT_S = 180.0
#: How long an unanswered write keeps its request id.
_PENDING_S = 24 * 3600.0


#: The verbs that change something on the forge.
_WRITES = frozenset({"open", "comment", "reply", "edit", "ready"})


def run_verb(
    key: str, verb: str, fields: Mapping[str, Any], *, request_id: str = ""
) -> dict[str, Any]:
    return node_env.run_job(
        key, verb, fields, request_id=request_id, budget_s=WAIT_S, writes=verb in _WRITES
    )


# -- small files on this device ----------------------------------------------------------


def _pending_file(*request: Any) -> Path:
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    return node_env.node_dir() / "pending" / f"{digest[:40]}.json"


def _read_state(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _write_state(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    atomic_files.atomic_write_text(path, json.dumps(value), mode=0o600)


def write_once(key: str, verb: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """A write that can be repeated after a lost answer without happening twice.

    The request id is kept until an answer arrives, so running the same command again asks
    for the same request. After an answer, the same words are a new request.
    """
    path = _pending_file(key, verb, dict(fields))
    kept = _read_state(path)
    age = time.time() - float(kept.get("at") or 0)
    fresh = not kept.get("request_id") or not 0 <= age < _PENDING_S
    if fresh:
        kept = {"request_id": node_env.new_request_id(), "at": time.time()}
        _write_state(path, kept)
    try:
        result = run_verb(key, verb, fields, request_id=str(kept["request_id"]))
    except ForgeRefusal as refusal:
        # These can hide a write that did happen; anything else means "not written" by THIS try.
        # One before it, under the same id, may still have been.
        unknown = refusal.params.get("outcome") == "unknown"
        if fresh and not unknown and refusal.code not in ("mac_offline", "forge_error"):
            path.unlink(missing_ok=True)
        raise
    path.unlink(missing_ok=True)
    return result


# -- which repository, which bot -----------------------------------------------------------

_REMOTE = re.compile(
    r"(?P<before>https?://(?:[^@/]+@)?|ssh://(?:[^@/]+@)?|(?:[^@/:]+@)?)"
    r"(?P<host>[^/:@]+(?::\d+(?=/))?)(?P<between>[:/])(?P<path>[^:].*?)/?"
)


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


def _origin() -> str:
    # Not ``git remote get-url``: that applies the rewrite to the bot's remote helper.
    return _git("config", "--get", "remote.origin.url")


def split_remote(url: str) -> tuple[str, str]:
    """``(host, path)`` of a remote, both empty when it is not a forge address."""
    match = _REMOTE.fullmatch(url)
    if match is None or "://" in match["host"] + match["path"]:
        return "", ""
    return match["host"].lower(), match["path"].removesuffix(".git").strip("/")


def _covers(worker: Mapping[str, Any], host: str, path: str) -> bool:
    owner = str(worker.get("owner") or "").casefold()
    return (
        worker.get("host") == host and bool(owner) and f"{path.casefold()}/".startswith(f"{owner}/")
    )


def locate(repo: str | None, device: str | None = None) -> tuple[dict[str, Any], str]:
    """The bot for ``repo`` (or this checkout's ``origin``) and the repository's path.

    ``device`` settles which one when several devices lend a bot for it, by name or by id.
    """
    if repo:
        host, path = split_remote(repo) if "://" in repo or "@" in repo else ("", repo.strip("/"))
    else:
        host, path = split_remote(_origin())
        if not path:
            raise ForgeRefusal("forge_error", _t(copy.reason_no_repository()))
    found = [
        worker
        for worker in node_env.known_workers(every=True)
        if _covers(worker, host or str(worker.get("host")), path)
    ]
    where = f"{host}/{path}" if host else path
    if not found:
        said = _t(copy.reason_no_bot(where=where))
        ignored = [
            worker
            for worker in node_env.ignored_workers()
            if _covers(worker, host or str(worker.get("host")), path)
        ]
        if device is not None:
            wanted = device.casefold()
            ignored = [
                worker
                for worker in ignored
                if wanted in (str(worker["device_id"]).casefold(), str(worker["device"]).casefold())
            ]
        if ignored:
            # i18n: ignore — the refusal's sentence is translated; this detail stays English
            why = " ".join(
                f"The lend from {one['device']} is ignored: {one['reason']}." for one in ignored
            )
            said = f"{said} {why}"
        raise ForgeRefusal("wrong_org", said)
    lenders = {str(worker["device_id"]): str(worker["device"]) for worker in found}
    if device is not None:
        wanted = {
            one
            for one, name in lenders.items()
            if device == one or device.casefold() == name.casefold()
        }
        found = [worker for worker in found if worker["device_id"] in wanted]
        chosen = len(wanted) == 1
    else:
        chosen = len(lenders) == 1
    if not chosen:
        names = [name.casefold() for name in lenders.values()]
        # Two devices can have the same name; their ids differ.
        shown = [
            name if names.count(name.casefold()) == 1 else f"{name} ({one})"
            for one, name in lenders.items()
        ]
        raise ForgeRefusal(
            "forge_error",
            # i18n: ignore the refusal's own sentence is translated; this detail stays English
            f"Choose which device's bot to use for {where}: add --device with one of "
            f"{', '.join(sorted(shown))}. Nothing was sent.",
        )
    if len(found) != 1:
        raise ForgeRefusal("forge_error", _t(copy.reason_many_bots(where=where)))
    return dict(found[0]), path


def _leading_device(args: list[str]) -> tuple[str | None, list[str]]:
    """``--device NAME`` right after ``commit`` or ``push``; everything else there is git's."""
    if args[:1] == ["--device"] and len(args) > 1:
        return args[1], args[2:]
    if args and args[0].startswith("--device="):
        return args[0].partition("=")[2], args[1:]
    return None, args


# -- commit and push ------------------------------------------------------------------------


def normalise_origin(worker: Mapping[str, Any]) -> None:
    """Spell ``origin``'s host and owner the way the bot's git settings do.

    Forges ignore case there and git's URL matching does not, so ``Acme/app`` would clone
    fine and then miss both the bot's identity and its remote helper. The checkout's own
    setting is corrected, which makes plain ``git`` work in it as well.
    """
    url = _origin()
    match = _REMOTE.fullmatch(url)
    if match is None:
        return
    owner = str(worker["owner"])
    path = owner + match["path"][len(owner) :]
    wanted = f"{match['before']}{worker['host']}{match['between']}{path}"
    if wanted != url.rstrip("/") and wanted.casefold() == url.rstrip("/").casefold():
        subprocess.run(["git", "remote", "set-url", "origin", wanted], check=True)
        _note(_t(copy.note_origin_now(address=_printable("/".join(split_remote(wanted))))))


def identity(view: Mapping[str, Any]) -> tuple[str, str]:
    """The bot's commit name and email, from this device's copy when there is one.

    A commit is local work and must go on while the owner device sleeps; the owner checks
    the author of every pushed commit anyway.
    """
    told = view.get("identity") or run_verb(str(view["key"]), "git_identity", {})
    name, email = str(told.get("name") or ""), str(told.get("email") or "")
    if not name or not email or re.search(r"[<>\x00-\x1f\x7f]", name + email):
        raise ForgeRefusal("forge_error", _t(copy.reason_no_identity()))
    return name, email


def _commit(args: list[str]) -> int:
    device, args = _leading_device(args)
    if any(arg == "--author" or arg.startswith("--author=") for arg in args):
        raise ForgeRefusal("author_not_bot", _t(copy.reason_author_option()))
    view, _repo = locate(None, device)
    normalise_origin(view)
    name, email = identity(view)
    env = {**os.environ}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"], env[f"GIT_{role}_EMAIL"] = name, email
    # --amend and -C keep the old author whatever the environment says; git does not take
    # --author together with --reset-author, which does the same job.
    author = [] if "--reset-author" in args else [f"--author={name} <{email}>"]
    return subprocess.run(["git", "commit", *author, *args], env=env, check=False).returncode


def _push(args: list[str]) -> int:
    device, args = _leading_device(args)
    view, _repo = locate(None, device)
    normalise_origin(view)
    # An address the session's git settings do not cover (one with a user name in it, say)
    # would go out with whatever personal login this device has.
    urls = _git("remote", "get-url", "--push", "--all", "origin").splitlines()
    if not urls or not all(url.startswith(f"{node_env.TRANSPORT}::") for url in urls):
        raise ForgeRefusal(
            "forge_error",
            _t(copy.reason_origin_elsewhere(address=f"https://{view['host']}/{view['owner']}/...")),
        )
    env = {**os.environ, node_env.DEVICE_ENV: str(view["device_id"])}
    return subprocess.run(["git", "push", *args], env=env, check=False).returncode


# -- requests -------------------------------------------------------------------------------


#: Colours and cursor moves. They carry digits only, so no words go with them. A title or a link
#: (``ESC ]``) does carry words, so it stays, and just its control characters are shown.
_TERMINAL_CODE = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
#: Characters that show nothing although Python counts them as printable.
_BLANK = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\U000e0100-\U000e01ef]"
)


def _printable(text: str, *, exact: bool = False) -> str:
    """Other people's text, safe for a terminal and with nothing in it hidden.

    A character that would move the cursor, change the reading order or show nothing is written
    as its escape (``\\u202e``). Terminal codes and carriage returns are noise in a log and are
    left out, unless ``exact``: in a diff they are part of what changed.
    """
    if not exact:
        text = _TERMINAL_CODE.sub("", text).replace("\r", "")

    def seen(ch: str) -> str:
        shown = ch in "\n\t" or ch.isprintable() or unicodedata.category(ch) == "Zs"
        return ch if shown and not _BLANK.match(ch) else json.dumps(ch)[1:-1]

    return "".join(map(seen, text))


def _show(value: Any) -> None:
    print(_printable(json.dumps(value, indent=2, ensure_ascii=False)))


def _note(text: str) -> None:
    print(text, file=sys.stderr)


def _show_page(verb: str, result: dict[str, Any]) -> None:
    items = result.get("items") or []
    if verb == "diff":
        for item in items:
            print(f"--- {_printable(str(item.get('old_path')))}")
            print(f"+++ {_printable(str(item.get('new_path')))}")
            print(_printable(str(item.get("diff") or ""), exact=True))
            if item.get("diff_cut"):
                _note(_t(copy.note_diff_cut(path=_printable(str(item.get("new_path"))))))
    else:
        _show(items)
    if result.get("omitted"):
        _note(_t(copy.note_page_cut(count=int(result["omitted"]))))
    if result.get("next_page"):
        _note(_t(copy.note_next_page(page=str(result["next_page"]))))


def _show_log(result: dict[str, Any]) -> None:
    print(_printable(str(result.get("text") or "")))
    if result.get("cut"):
        said = copy.note_log_cut if result.get("size_is_total") else copy.note_log_cut_open
        # As text: these are typed back after --offset, so no language may group the digits.
        start, end, total = (str(result.get(name)) for name in ("offset", "end", "size"))
        _note(_t(said(start=start, end=end, total=total)))


def _from_file(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text("utf-8")


#: Asked for often enough to deserve the real answer instead of a usage error.
_ELSEWHERE = ("merge", "approve", "unapprove", "auto-merge", "rerun", "retry", "close")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forge-agent", description=_t(copy.help_about()))
    commands = parser.add_subparsers(dest="verb", required=True, metavar="COMMAND")

    def command(name: str, text: str, *positional: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        for field in positional:
            sub.add_argument(field, type=str if field == "discussion" else int)
        if name != "check":
            sub.add_argument("--repo", help=_t(copy.help_repo()))
        sub.add_argument("--device", metavar="NAME")
        return sub

    def words(sub: argparse.ArgumentParser, name: str, *, required: bool) -> None:
        either = sub.add_mutually_exclusive_group(required=required)
        either.add_argument(f"--{name}")
        either.add_argument(f"--{name}-file", metavar="PATH", help=_t(copy.help_from_file()))

    command("check", _t(copy.help_check())).add_argument("repo", nargs="?")
    commands.add_parser("commit", help=_t(copy.help_commit()))
    commands.add_parser("push", help=_t(copy.help_push()))
    sub = command("open", _t(copy.help_open()))
    sub.add_argument("--source", help=_t(copy.help_source()))
    sub.add_argument("--target", required=True)
    sub.add_argument("--title", required=True)
    sub.add_argument("--draft", action="store_true")
    words(sub, "description", required=False)
    words(command("comment", _t(copy.help_comment()), "number"), "body", required=True)
    words(command("reply", _t(copy.help_reply()), "number", "discussion"), "body", required=True)
    sub = command("edit", _t(copy.help_edit()), "number")
    sub.add_argument("--title")
    words(sub, "description", required=False)
    command("ready", _t(copy.help_ready()), "number")
    command("request", _t(copy.help_request()), "number")
    for name, text, field in (
        ("diff", _t(copy.help_diff()), "number"),
        ("discussions", _t(copy.help_discussions()), "number"),
        ("commits", _t(copy.help_commits()), "number"),
        ("pipelines", _t(copy.help_pipelines()), "number"),
        ("jobs", _t(copy.help_jobs()), "pipeline"),
    ):
        sub = command(name, text, field)
        sub.add_argument("--page", type=int)
        sub.add_argument("--per-page", type=int)
    command("job-log", _t(copy.help_job_log()), "job").add_argument("--offset", type=int)
    return parser


def _current_branch(host: str, repo: str) -> str:
    """This checkout's branch, if it is a checkout of ``repo``: any other has nothing to say."""
    here, path = split_remote(_origin())
    branch = _git("symbolic-ref", "--short", "HEAD")
    if not branch or (here, path.casefold()) != (host, repo.casefold()):
        raise ForgeRefusal(
            "forge_error",
            # i18n: ignore the refusal's own sentence is translated; this detail stays English
            f"This folder is not on a branch of {repo}. Name the branch with --source. "
            "Nothing was sent.",
        )
    return branch


def _request(argv: list[str]) -> int:
    given = {
        key: value for key, value in vars(_parser().parse_args(argv)).items() if value is not None
    }
    verb = given.pop("verb").replace("-", "_")
    for name in [name for name in given if name.endswith("_file")]:
        given[name.removesuffix("_file")] = _from_file(given.pop(name))
    view, repo = locate(given.pop("repo", None), given.pop("device", None))
    if verb == "open" and "source" not in given:
        given["source"] = _current_branch(str(view["host"]), repo)
    fields = {**given, "repo": repo}
    key = str(view["key"])
    if verb in ("open", "comment", "reply"):
        result = write_once(key, verb, fields)
    else:
        result = run_verb(key, verb, fields)
    if verb == "check":
        expires = result.get("expires") or "never"
        print(
            f"worker={result.get('worker')} id={result.get('id')} repo={result.get('repo')} "
            f"expires={expires}"
        )
    elif verb == "job_log":
        _show_log(result)
    elif "items" in result:
        _show_page(verb, result)
    else:
        _show(result)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    activate_resolved_locale()
    try:
        if args[:1] == ["commit"]:
            return _commit(args[1:])
        if args[:1] == ["push"]:
            return _push(args[1:])
        if args[:1] and args[0] in _ELSEWHERE:
            raise ForgeRefusal("mac_only", _t(copy.reason_not_here(command=args[0])))
        return _request(args)
    except ForgeRefusal as refusal:
        _note(refusal_line(refusal))
        return 1
    except (OSError, UnicodeDecodeError) as error:
        _note(f"forge-agent: {_printable(str(error))}")  # i18n: ignore the system's own words
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
