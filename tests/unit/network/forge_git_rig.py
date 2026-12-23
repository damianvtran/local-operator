"""One owner, one borrower and a forge made of local bare repositories, in one process.

Git is the real program on both sides. The borrower's git starts the real remote helper, whose
frames cross a unix socket into this process and reach the real job table and verb handlers.
Only the relay link, the switch and the forge's web API are stand-ins.
"""

from __future__ import annotations

import base64
import http.server
import json
import os
import shlex
import socketserver
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import local_operator
from local_operator.network.credentials.forge import (
    facts,
    gitexec,
    github_tokens,
    mirror,
    node_env,
    push,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.jobs import ForgeJobs
from local_operator.network.credentials.forge.workers import ForgeWorker

TOKEN = "marker-token-7f3a91"
BOT = ("Acme Bot", "42-acme-bot@users.noreply.gitlab.example")
HUMAN = ("Ada Human", "ada@example.test")
WORKER = ForgeWorker(
    name="acme",
    host="gitlab.example",
    owner="acme",
    login="acme-bot",
    bot_id=42,
    secret="ACME_BOT_SECRET_NAME",
)
DEVICE = "d" * 64
KEY = "forge:acme"
REPO = "acme/widget"
HANDLERS = {**mirror.HANDLERS, **push.HANDLERS}


def clean_env(home: Path) -> dict[str, str]:
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONPATH": str(Path(local_operator.__file__).parents[1]),
    }


@dataclass
class FakeFacts:
    """The forge's web API. Attributes are what it answers next."""

    default_branch: str = "main"
    protected: tuple[str, ...] = ()
    canonical_path: str = REPO
    requests: dict[str, list[facts.RequestFacts]] = field(default_factory=dict)
    bot: Any = facts.BotIdentity(*BOT)
    fail: set[str] = field(default_factory=set)
    roots: list[Path] = field(default_factory=list)
    #: Protected only by the forge's answer about that one branch, not by a listed rule.
    protected_by_name: set[str] = field(default_factory=set)
    asked: list[tuple[str, ...]] = field(default_factory=list)

    def _answer(self, name: str, value: Any) -> Any:
        if name in self.fail:
            raise ConnectionError(f"could not connect with {TOKEN}")
        return value

    def repository(
        self, worker: ForgeWorker, repo: str, *, root: Path, branches: Sequence[str] = ()
    ) -> facts.RepoFacts:
        self.roots.append(root)
        self.asked.append(tuple(branches))
        named = tuple(name for name in branches if name in self.protected_by_name)
        return self._answer(
            "repository",
            facts.RepoFacts(self.canonical_path, self.default_branch, self.protected + named),
        )

    def open_requests(
        self, worker: ForgeWorker, repo: str, branch: str, *, root: Path
    ) -> list[facts.RequestFacts]:
        self.roots.append(root)
        return self._answer("open_requests", self.requests.get(branch, []))

    def identity(self, worker: ForgeWorker, *, root: Path) -> facts.BotIdentity:
        self.roots.append(root)
        return self._answer("identity", self.bot)


class Rig:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.home = base / "home"
        self.forge = base / "forge"
        self.root = base / "owner"
        self.node_root = base / "node"
        for path in (self.home, self.forge, self.root, self.node_root):
            path.mkdir()
        self.server = SimpleNamespace(root=self.root, identity=SimpleNamespace(name="the-owner"))
        self.jobs = ForgeJobs(self.server)
        self.facts = FakeFacts()
        self.worker = WORKER
        self.open = True
        self.rechecks = 0
        #: Called by the handler's ``recheck``, the instant before a push.
        self.before_write: Any = None
        self.frames: list[str] = []
        self.make_repo(REPO)

    # -- the forge -----------------------------------------------------------

    def git(self, *args: str, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd or self.base,
            env={**clean_env(self.home), **(env or {})},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def bare(self, repo: str = REPO) -> Path:
        return self.forge / f"{repo}.git"

    def make_repo(self, repo: str) -> None:
        """A repository on the forge with one commit by a person on ``main``."""
        bare = self.bare(repo)
        self.git("init", "-q", "--bare", "-b", "main", str(bare))
        seed = self.base / f"seed-{repo.replace('/', '-')}"
        self.git("init", "-q", "-b", "main", str(seed))
        self.commit(seed, "one", HUMAN)
        self.git("push", "-q", str(bare), "main", cwd=seed)

    def seed(self, repo: str = REPO) -> Path:
        return self.base / f"seed-{repo.replace('/', '-')}"

    def commit(
        self, where: Path, text: str, who: tuple[str, str], committer: tuple[str, str] | None = None
    ) -> str:
        by = committer or who
        (where / "file.txt").write_text(text)
        self.git("add", "-A", cwd=where)
        return self.commit_index(where, text, who, by)

    def commit_index(
        self, where: Path, text: str, who: tuple[str, str], committer: tuple[str, str] | None = None
    ) -> str:
        by = committer or who
        self.git(
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            text,
            cwd=where,
            env={
                "GIT_AUTHOR_NAME": who[0],
                "GIT_AUTHOR_EMAIL": who[1],
                "GIT_COMMITTER_NAME": by[0],
                "GIT_COMMITTER_EMAIL": by[1],
            },
        )
        return self.git("rev-parse", "HEAD", cwd=where)

    def on_forge(self, ref: str, repo: str = REPO) -> str:
        """The commit ``ref`` has on the forge, or an empty string."""
        return self.git("for-each-ref", "--format=%(objectname)", ref, cwd=self.bare(repo))

    # -- raw calls, as a hostile borrower makes them ---------------------------

    def context(self, job: Any, device: str = DEVICE) -> Any:
        def recheck() -> None:
            self.rechecks += 1
            if self.before_write is not None:
                self.before_write(job)
            if not self.open:
                raise ForgeRefusal("access_off", "acme access is off for this device.")

        return SimpleNamespace(
            server=self.server, worker=self.worker, device_id=device, job=job, recheck=recheck
        )

    def start(self, verb: str, fields: dict[str, Any], request_id: str = "") -> str:
        def run(job: Any) -> dict[str, Any]:
            with github_tokens.scope(self.worker.name, DEVICE):  # as ``dispatch`` does
                return HANDLERS[verb](self.context(job), fields)

        return self.jobs.start(self.worker, DEVICE, verb, run, request_id)["job"]

    def finish(self, job: str, timeout: float = 30.0) -> dict[str, Any]:
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            view = self.jobs.poll(job, DEVICE)
            if view["state"] in ("done", "failed"):
                return view
            time.sleep(0.01)
        raise AssertionError("the job did not finish")

    def upload(self, job: str, data: bytes) -> None:
        self.until(lambda: self.jobs.poll(job, DEVICE)["receiving"])
        self.jobs.chunk_put(job, DEVICE, 0, data)

    @staticmethod
    def until(check: Any, timeout: float = 15.0) -> None:
        end = time.monotonic() + timeout
        while not check():
            assert time.monotonic() < end, "timed out"
            time.sleep(0.005)

    def pack(self, where: Path, *shas: str, without: tuple[str, ...] = ()) -> bytes:
        revs = "".join(f"{sha}\n" for sha in [*shas, *(f"^{sha}" for sha in without)])
        return subprocess.run(
            ["git", "pack-objects", "--revs", "--stdout", "--thin", "-q"],
            cwd=where,
            env=clean_env(self.home),
            input=revs.encode(),
            capture_output=True,
            check=True,
        ).stdout

    def raw_push(
        self, where: Path, updates: dict[str, str], *, pack: bytes | None = None, **more: Any
    ) -> dict[str, Any]:
        """One ``git_push`` without the helper: returns the job's final view."""
        if pack is None:
            real = [sha for sha in updates.values() if sha.strip("0")]
            pack = self.pack(where, *real) if real else b""
        fields = {
            "repo": REPO,
            "updates": [{"ref": ref, "sha": sha} for ref, sha in updates.items()],
            "pack_size": len(pack),
            **more,
        }
        job = self.start("git_push", fields)
        if pack:
            self.until(
                lambda: (view := self.jobs.poll(job, DEVICE))["receiving"]
                or view["state"] == "failed"
            )
            if self.jobs.poll(job, DEVICE)["state"] != "failed":
                self.jobs.chunk_put(job, DEVICE, 0, pack)
        return self.finish(job)

    # -- the borrower ----------------------------------------------------------

    def answer(self, frame: dict[str, Any]) -> dict[str, Any]:
        """What dispatch does with one frame, with ``self.open`` as the switch."""
        kind, body = frame["kind"], frame["body"]
        try:
            if frame["key"] != KEY or not self.open:
                raise ForgeRefusal("access_off", "acme access is off for this device.")
            if kind == "forge_describe":
                view = {"name": "acme", "host": WORKER.host, "owner": WORKER.owner}
                return {"kind": "forge", "workers": [view]}
            if kind == "forge_start":
                reply: dict[str, Any] = {
                    "job": self.start(body["verb"], body["fields"], body["request_id"])
                }
            elif kind == "forge_poll":
                reply = self.jobs.poll(body["job"], DEVICE)
            elif kind == "forge_cancel":
                reply = self.jobs.cancel(body["job"], DEVICE)
            elif kind == "forge_chunk_put":
                data = base64.b64decode(body["data"])
                reply = self.jobs.chunk_put(body["job"], DEVICE, body["offset"], data)
            else:
                reply = self.jobs.chunk_get(body["job"], DEVICE, body["offset"], body["limit"])
            return {"kind": "forge", **reply}
        except ForgeRefusal as exc:
            return exc.to_detail()

    def serve(self) -> None:
        """Listen for the helper processes' frames."""
        rig = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                line = self.rfile.readline().decode()
                reply = json.dumps(rig.answer(json.loads(line)))
                rig.frames += [line, reply]
                self.wfile.write(reply.encode())

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        self.socket = self.base / "s"
        self.listener = Server(str(self.socket), Handler)
        threading.Thread(target=self.listener.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.jobs.close()
        if hasattr(self, "listener"):
            self.listener.shutdown()
            self.listener.server_close()

    def session(self, base: dict[str, str] | None = None) -> dict[str, str]:
        """A borrower shell's environment, from the product's own ``session_env``.

        The launcher is replaced by one that swaps the relay for this rig's socket.
        """
        self.serve()
        base = {**clean_env(self.home), **(base or {})}
        env = {**base, **node_env.session_env(base, root=self.node_root)}
        driver = self.base / "driver.py"
        driver.write_text(
            DRIVER.format(
                socket=str(self.socket),
                view=str(node_env.node_dir(self.node_root) / "view.json"),
            )
        )
        launcher = Path(env["PATH"].split(os.pathsep)[0]) / f"git-remote-{node_env.TRANSPORT}"
        assert launcher.exists()
        launcher.write_text(
            f"#!/bin/sh\nLOCAL_OPERATOR_CONFIG_DIR={shlex.quote(str(self.node_root))}\n"
            "export LOCAL_OPERATOR_CONFIG_DIR\n"
            f'exec {shlex.join([sys.executable, str(driver)])} "$@"\n'
        )
        return env

    def user_git(
        self, *args: str, cwd: Path, env: dict[str, str], ok: bool = True
    ) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(
            ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=90
        )
        assert (done.returncode == 0) is ok, done.stderr
        return done


DRIVER = """
import json, socket, sys, time
from local_operator.network.credentials.forge import node_env, remote_helper
from local_operator.network.credentials.forge.errors import ForgeRefusal

def ask(key, kind, fields=None, *, root=None, timeout=60.0):
    if kind == "forge_cancel":
        time.sleep(0.3)  # a real relay takes time, in which a second signal can arrive
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect({socket!r})
        frame = {{"key": key, "kind": kind, "body": dict(fields or {{}})}}
        sock.sendall(json.dumps(frame).encode() + b"\\n")
        reply = json.loads(sock.makefile().read())
    if reply["kind"] == "error":
        raise ForgeRefusal(reply["code"], reply["message"])
    return reply

node_env.ask = ask
node_env.known_workers = lambda root=None, refresh=True: [json.load(open({view!r}))]
raise SystemExit(remote_helper.main())
"""


def install(rig: Rig, monkeypatch: Any) -> None:
    """Point the owner's git at the local forge and its facts at the fake one."""
    monkeypatch.setattr(gitexec, "ALLOWED_PROTOCOLS", ("file",))
    monkeypatch.setattr(gitexec, "remote_url", lambda worker, repo: f"file://{rig.bare(repo)}")
    monkeypatch.setitem(gitexec.TOKEN_SOURCES, "gitlab", lambda *_, **__: TOKEN)
    monkeypatch.setitem(facts._sources, "gitlab", rig.facts)
    view = {
        "name": "acme",
        "host": WORKER.host,
        "owner": WORKER.owner,
        "key": KEY,
        "identity": {"name": BOT[0], "email": BOT[1]},
    }
    monkeypatch.setattr(node_env, "known_workers", lambda root=None, refresh=True: [view])
    # The helper is another process: it reads the view from the borrower's files.
    path = rig.node_root / "network" / "forge-node"
    path.mkdir(parents=True)
    (path / "view.json").write_text(json.dumps(view))


def tls_forge(folder: Path) -> tuple[str, list[str], Callable[[], None]]:
    """An HTTPS server that knows nothing and writes down what it is asked.

    Returns its ``host:port``, the requested paths, and what stops it. ``folder`` gets its
    certificate as ``cert.pem``.
    """
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2"]
        + ["-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"]
        + ["-keyout", str(key), "-out", str(cert)],
        check=True,
        capture_output=True,
    )
    asked: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("localhost", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(
        server.socket, server_side=True, do_handshake_on_connect=False
    )
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()

    def stop() -> None:
        server.shutdown()
        server.server_close()
        thread.join()

    return f"localhost:{server.server_port}", asked, stop
