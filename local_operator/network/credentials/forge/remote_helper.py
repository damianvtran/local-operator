"""``git-remote-lop-forge``: git's transport for repositories a worker serves.

Speaks git's remote-helper protocol on stdin/stdout and turns each command into one operation
on the owner device. It has no credential and makes no decision: what it sends is checked there.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlsplit

from local_operator.i18n.boot import activate_resolved_locale
from local_operator.network.credentials.forge import node_env
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.refusal_text import refusal_line

#: The owner's limits per request (``mirror.MAX_WANTS``, ``mirror.MAX_HAVES``), kept in step by
#: a test. A clone with more refs than this takes several requests.
WANTS_PER_FETCH = 5000
MAX_HAVES = 5000
REFS_PER_FETCH = 200
#: Recent commits offered besides ref tips, so a branch that was never pushed still shares its
#: history with the forge.
RECENT_COMMITS = 256
MAX_PACK_BYTES = 256 * 1024 * 1024
_NOT_IN_REF = re.compile(r"[\x00-\x20\x7f]")


class Helper:
    def __init__(self, url: str, source: TextIO, sink: TextIO) -> None:
        parts = urlsplit(url)
        path = parts.path.strip("/")
        view = node_env.worker_for_url(parts.netloc, path)
        if view is None:
            raise ForgeRefusal("access_off", f"no device lends a bot for {parts.netloc}/{path}")
        self.key: str = view["key"]
        self.repo = path
        self.source = source
        self.sink = sink
        self.dry_run = False
        self.remote: dict[str, str] = {}

    def serve(self) -> None:
        for line in self._lines():
            command, _, rest = line.partition(" ")
            if command == "capabilities":
                self._say("option", "fetch", "push", "")
            elif command == "option":
                self._say(self._option(*rest.partition(" ")[::2]))
            elif command == "list":
                self._list()
            elif command == "fetch":
                self._fetch([rest, *self._batch("fetch ")])
            elif command == "push":
                self._push([rest, *self._batch("push ")])
            elif command:
                raise ForgeRefusal("forge_error", f"git asked for {command!r}, which is unknown")
            else:
                return

    # -- protocol ------------------------------------------------------------

    def _lines(self) -> Iterator[str]:
        while line := self.source.readline():
            yield line.rstrip("\n")

    def _batch(self, prefix: str) -> Iterator[str]:
        for line in self._lines():
            if not line:
                return
            yield line.removeprefix(prefix)

    def _say(self, *lines: str) -> None:
        self.sink.write("".join(f"{line}\n" for line in lines))
        self.sink.flush()

    def _option(self, name: str, value: str) -> str:
        if name == "dry-run":
            self.dry_run = value == "true"
            return "ok"
        # A push of several branches is all or nothing on the owner in any case.
        return "ok" if name in ("verbosity", "progress", "atomic") else "unsupported"

    # -- commands ------------------------------------------------------------

    def _list(self) -> None:
        with _scratch() as folder:
            node_env.run_job(self.key, "git_refs", {"repo": self.repo}, download=folder / "refs")
            text = (folder / "refs").read_text("utf-8", "surrogateescape")
        out = []
        head = ""
        self.remote = {}
        # Not ``splitlines``: a branch name may hold what Unicode calls a line end.
        for line in text.split("\n"):
            value, _, name = line.partition("\t")
            if _NOT_IN_REF.search(name):
                # Git would read it as something else, or stop. The others still work.
                print(
                    f"lop: skipped a branch with an unusable name: {node_env._printable(name)}",
                    file=sys.stderr,
                )  # i18n: ignore git output
                continue
            if value.startswith("ref: "):
                if name == "HEAD":
                    head = value[5:]
            elif name and not name.endswith("^{}"):
                self.remote[name] = value
                if name != "HEAD":
                    out.append(f"{value} {name}")
        if head in self.remote:
            out.append(f"@{head} HEAD")
        elif "HEAD" in self.remote:
            out.append(f"{self.remote['HEAD']} HEAD")
        self._say(*out, "")

    def _fetch(self, batch: list[str]) -> None:
        wanted = {}
        for item in batch:
            sha, _, name = item.partition(" ")
            wanted[sha] = name
        haves = self._haves()
        named = {
            sha: ref
            for sha, ref in wanted.items()
            if ref.startswith("refs/") and not ref.startswith(("refs/heads/", "refs/tags/"))
        }
        # The owner fetches these (merge request heads) one by one, so fewer fit in a request.
        requests = [(part, [named[sha] for sha in part]) for part in _split(named, REFS_PER_FETCH)]
        plain = [sha for sha in wanted if sha not in named]
        requests += [(part, []) for part in _split(plain, WANTS_PER_FETCH)]
        for wants, refs in requests:
            self._fetch_pack(wants, haves, refs)
            haves = [*wants, *haves][:MAX_HAVES]
        self._say("")

    def _fetch_pack(self, wants: list[str], haves: list[str], refs: list[str]) -> None:
        with _scratch() as folder:
            pack = folder / "pack"
            node_env.run_job(
                self.key,
                "git_fetch",
                {"repo": self.repo, "wants": wants, "haves": haves, "refs": refs},
                download=pack,
            )
            with open(pack, "rb") as handle:
                done = _git("index-pack", "--stdin", "--fix-thin", "--keep=lop-forge", stdin=handle)
        # Git removes the .keep file once its refs point at the new objects.
        kind, _, name = done.strip().partition("\t")
        if kind == "keep":
            objects = _git("rev-parse", "--git-path", "objects/pack").strip()
            self._say(f"lock {os.path.abspath(objects)}/pack-{name}.keep")

    def _haves(self) -> list[str]:
        """Commits here the owner can leave out of the pack.

        None from a shallow clone: having a commit there does not mean having its history, and
        the pack would silently miss it.
        """
        if _git("rev-parse", "--is-shallow-repository").strip() == "true":
            return []
        tips = _git("for-each-ref", "--format=%(objectname)").split()
        recent = _git("rev-list", "--all", f"--max-count={RECENT_COMMITS}").split()
        return list(dict.fromkeys([*tips, *recent]))[:MAX_HAVES]

    def _push(self, batch: list[str]) -> None:
        updates = []
        for item in batch:
            source, _, ref = item.removeprefix("+").partition(":")
            sha = (
                _git("rev-parse", "--verify", "--end-of-options", source).strip() if source else ""
            )
            updates.append({"ref": ref, "sha": sha})
        try:
            with _scratch() as folder:
                pack, size = self._build_pack(folder, [item["sha"] for item in updates])
                result = node_env.run_job(
                    self.key,
                    "git_push",
                    {
                        "repo": self.repo,
                        "updates": updates,
                        "pack_size": size,
                        "dry_run": self.dry_run,
                    },
                    upload=pack if size else None,
                    writes=True,
                )
        except ForgeRefusal as exc:
            # All or nothing on the owner, so every branch of the batch gets the reason.
            unknown = exc.params.get("outcome") == "unknown"
            print(f"lop: {refusal_line(exc)}", file=sys.stderr)  # i18n: ignore command prefix
            if unknown:
                print(
                    "lop: result unknown, run git fetch to see", file=sys.stderr
                )  # i18n: ignore git output
            # Git's own word for "nobody said": it then prints "remote failure", not "rejected".
            why = "expecting report" if unknown else exc.code
            self._say(*(f"error {item['ref']} {why}" for item in updates), "")
            return
        for line in result.get("remote") or []:
            print(
                f"remote: {node_env._printable(line)}", file=sys.stderr
            )  # i18n: ignore git output prefix
        self._say(*(f"ok {item['ref']}" for item in updates), "")

    def _build_pack(self, folder: Path, shas: list[str]) -> tuple[Path, int]:
        """The objects the forge lacks. No pack at all when it already has every commit."""
        path = folder / "pack"
        new = [sha for sha in shas if sha]
        known = [f"^{sha}" for sha in self._present(set(self.remote.values()))]
        revs = "".join(f"{item}\n" for item in [*new, *known])
        if not new or not _git("rev-list", "--stdin", "--max-count=1", text=revs).strip():
            return path, 0
        shallow = _git("rev-parse", "--is-shallow-repository").strip() == "true"
        with open(path, "wb") as handle:
            _git(
                "pack-objects",
                "--revs",
                "--stdout",
                "--thin",
                "--delta-base-offset",
                "-q",
                *(["--shallow"] if shallow else []),
                text=revs,
                stdout=handle,
            )
        size = path.stat().st_size
        if size > MAX_PACK_BYTES:
            raise ForgeRefusal(
                "too_large", f"this push is over the {MAX_PACK_BYTES // (1024 * 1024)} MiB limit"
            )
        return path, size

    def _present(self, shas: set[str]) -> list[str]:
        listed = _git("cat-file", "--batch-check", text="".join(f"{sha}\n" for sha in shas))
        return [line.split()[0] for line in listed.splitlines() if not line.endswith(" missing")]


def _split(items: Iterable[str], size: int) -> Iterator[list[str]]:
    rest = list(items)
    for start in range(0, len(rest), size):
        yield rest[start : start + size]


@contextlib.contextmanager
def _scratch() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="lop-forge-") as folder:
        yield Path(folder)


def _git(*args: str, text: str | None = None, stdin: Any = None, stdout: Any = None) -> str:
    """Git in the repository git called us from (``GIT_DIR`` is set by it)."""
    cmd = ["git", *args]
    if os.name != "nt":
        # Git speaks bytes; keep non-Latin names exact even in a Latin-1 locale.
        cmd = [part.encode("utf-8", "surrogateescape") for part in cmd]
    done = subprocess.run(
        cmd,
        input=None if text is None else text.encode("utf-8", "surrogateescape"),
        stdin=(stdin or subprocess.DEVNULL) if text is None else None,
        stdout=stdout or subprocess.PIPE,
        check=False,
    )
    if done.returncode:
        raise ForgeRefusal("forge_error", f"git {args[0]} failed on this device")
    return (done.stdout or b"").decode("utf-8", "surrogateescape")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv

    def stop(_signum: int, _frame: Any) -> None:
        # Once: git's own signal often follows the terminal's, and must not cut off the
        # ``finally`` that tells the owner to stop too.
        for each in (signal.SIGINT, signal.SIGTERM):
            signal.signal(each, signal.SIG_IGN)
        raise KeyboardInterrupt

    for each in (signal.SIGINT, signal.SIGTERM):
        signal.signal(each, stop)
    for stream in (sys.stdin, sys.stdout):
        # Git speaks bytes. In any locale, a name must come out as it went in.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="surrogateescape", newline="\n")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    if os.name != "nt":
        # A signal to git alone closes our stdin, but run_job may be waiting on the owner.
        parent = os.getppid()

        def watch_parent() -> None:
            while os.getppid() == parent:
                time.sleep(0.2)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=watch_parent, name="parent-watch", daemon=True).start()
    activate_resolved_locale()
    try:
        if len(argv) < 2:
            print(
                f"usage: git-remote-{node_env.TRANSPORT} <remote> <url>", file=sys.stderr
            )  # i18n: ignore command usage
            return 2
        Helper(argv[1], sys.stdin, sys.stdout).serve()
        return 0
    except ForgeRefusal as exc:
        print(f"lop: {refusal_line(exc)}", file=sys.stderr)  # i18n: ignore command prefix
        return 128
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
