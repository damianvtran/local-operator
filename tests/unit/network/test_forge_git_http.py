"""The bot token, over real HTTP with a password check: it reaches the forge and nothing else."""

from __future__ import annotations

import base64
import http.server
import os
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.network.credentials.forge import gitexec
from local_operator.network.credentials.forge import jobs as jobs_mod
from local_operator.network.credentials.forge import mirror
from tests.unit.network import forge_git_rig as rig_mod
from tests.unit.network.forge_git_rig import BOT, REPO, TOKEN, WORKER, Rig


class _Forge(http.server.BaseHTTPRequestHandler):
    """``git http-backend`` behind Basic authentication, as a forge presents it."""

    root: Path
    seen: list[tuple[str, str]]
    redirect_to = ""

    def accepts(self, auth: str) -> bool:
        return auth == "Basic " + base64.b64encode(f"oauth2:{TOKEN}".encode()).decode()

    def _serve(self) -> None:
        auth = self.headers.get("Authorization", "")
        type(self).seen.append((self.path, auth))
        if self.redirect_to:
            self.send_response(301)
            self.send_header("Location", self.redirect_to + self.path)
            self.end_headers()
            return
        if not self.accepts(auth):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="forge"')
            self.end_headers()
            return
        path, _, query = self.path.partition("?")
        if self.headers.get("Transfer-Encoding") == "chunked":
            body = b""
            while size := int(self.rfile.readline(), 16):
                body += self.rfile.read(size)
                self.rfile.readline()
        else:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        done = subprocess.run(
            ["git", "http-backend"],
            input=body,
            capture_output=True,
            env={
                "PATH": os.environ["PATH"],
                "GIT_PROJECT_ROOT": str(self.root),
                "GIT_HTTP_EXPORT_ALL": "1",
                "GIT_CONFIG_NOSYSTEM": "1",
                "REMOTE_USER": "bot",
                "REQUEST_METHOD": self.command,
                "PATH_INFO": path,
                "QUERY_STRING": query,
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(len(body)),
                "HTTP_CONTENT_ENCODING": self.headers.get("Content-Encoding", ""),
                "GIT_PROTOCOL": self.headers.get("Git-Protocol", ""),
            },
        )
        head, _, content = done.stdout.partition(b"\r\n\r\n")
        fields = [line.split(": ", 1) for line in head.decode().split("\r\n") if line]
        status = next((value for name, value in fields if name == "Status"), "200 OK")
        self.send_response(int(status.split()[0]))
        for name, value in fields:
            if name != "Status":
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    do_GET = do_POST = _serve

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture()
def forge(tmp_path: Path) -> Iterator[type[_Forge]]:
    handler = type("Forge", (_Forge,), {"root": tmp_path / "forge", "seen": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    handler.base = f"http://127.0.0.1:{server.server_port}"  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    yield handler
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture()
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forge: Any) -> Iterator[Rig]:
    made = Rig(tmp_path)
    rig_mod.install(made, monkeypatch)
    made.git("config", "http.receivepack", "true", cwd=made.bare())
    monkeypatch.setattr(gitexec, "ALLOWED_PROTOCOLS", ("http",))
    monkeypatch.setattr(gitexec, "remote_base", lambda worker: forge.base)
    monkeypatch.setattr(gitexec, "remote_url", lambda worker, repo: f"{forge.base}/{repo}.git")
    yield made
    made.close()


def test_the_token_signs_in_and_shows_up_nowhere(
    rig: Rig, forge: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    argvs: list[str] = []
    real = subprocess.Popen

    class Recorded(real):  # type: ignore[type-arg,valid-type,misc]
        def __init__(self, argv: Any, *args: Any, **kwargs: Any) -> None:
            argvs.append(repr(argv))
            super().__init__(argv, *args, **kwargs)

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", Recorded)
    env = rig.session()
    done = [
        rig.user_git("clone", "https://gitlab.example/acme/widget.git", "w", cwd=rig.base, env=env)
    ]
    work = rig.base / "w"
    done.append(rig.user_git("switch", "-c", "feat/a", cwd=work, env=env))
    rig.commit(work, "by the bot", BOT)
    done.append(rig.user_git("push", "origin", "feat/a", cwd=work, env=env))
    assert rig.on_forge("refs/heads/feat/a") == rig.git("rev-parse", "HEAD", cwd=work)
    # Errors too: the forge refuses this one, and says so with the request's own words.
    hook = rig.bare() / "hooks" / "pre-receive"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text(f"#!/bin/sh\necho 'denied for {TOKEN}' >&2\nexit 1\n")
    hook.chmod(0o755)
    rig.commit(work, "again", BOT)
    done.append(rig.user_git("push", "origin", "feat/a", cwd=work, env=env, ok=False))
    assert "denied for" in done[-1].stderr

    assert any(auth for _path, auth in forge.seen)  # the forge did get it
    assert any("push" in argv for argv in argvs)
    told = [*argvs, *rig.frames, caplog.text, *(item.stdout + item.stderr for item in done)]
    assert not [text for text in told if TOKEN in text or WORKER.secret in text]
    for base in (rig.root, rig.node_root, work, rig.home):
        for path in base.rglob("*"):
            if path.is_file():
                assert TOKEN.encode() not in path.read_bytes(), path
    config = (mirror.mirror_path(rig.root, WORKER, REPO) / "config").read_text()
    assert "credential" not in config and "url" not in config


def test_a_redirect_is_not_followed(rig: Rig, forge: Any, tmp_path: Path) -> None:
    other = type("Other", (_Forge,), {"root": tmp_path / "forge", "seen": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), other)
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        forge.redirect_to = f"http://127.0.0.1:{server.server_port}"
        view = rig.finish(rig.start("git_refs", {"repo": REPO}))
        assert view["error"]["code"] == "forge_error"
        assert forge.seen and not other.seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
