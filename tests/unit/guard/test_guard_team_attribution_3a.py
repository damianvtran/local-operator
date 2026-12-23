"""C4 step 3a -- Local Operator queue / signer / dispatch with team names DISABLED.

Approved amendment (Notion 42ef0efb926681489fdfe435b7d5198d, approved 2026-12-06),
"3a + 1b -- queue, wire and stop" and "downgrade contract". What these tests pin:

* NAMES CANNOT SEND. No shipped path can look up, store, sign or send a team
  name, and the single seam that reaches the enabled branch (``team_names._ENABLED``)
  is referenced by no shipped module. Every enabled-branch test flips it
  explicitly; every disabled-branch test proves the lookups never even run.
* LEGACY ROWS DRAIN BYTE-IDENTICALLY. A queue written by a REAL 0.118.14/0.118.16
  client (``git archive`` of the release tag, run out of process) drains through
  this build to the same signed bytes the real 0.118.16 client sends, with no
  name, and ``consent.sqlite3`` / ``work_scope.sqlite3`` keep their schema.
* UNNAMED TRAFFIC IS UNTOUCHED. An envelope that carries no team name (every
  batch and trace the shipped build can sign) is sent exactly as before this
  change on EVERY platform: no gate, no re-check, no handoff transport, so a
  platform or filesystem without ``flock`` never strands existing uploads.
* A NAMED ENVELOPE'S CUT IS RE-READ AT DISPATCH, ACROSS PROCESSES. Named sends
  are unreachable in 3a, so these run through the test-only seam. Two real OS
  processes, a barrier after signing, a local receiver: a full revoke before
  dispatch means no POST, a names-only cut means a valid unnamed POST, and a
  Stop that lands after the re-check (made before connect) is reported as
  already dispatching, never retried. Without cross-process exclusion a named
  envelope is not sent at all.

Real legacy trees are optional locally (``TA3A_LEGACY_TREE_14`` / ``_16`` or the
release tags in the checkout); tests that need them skip, never pass vacuously.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import errno
import hashlib
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from local_operator import procstate
from local_operator.guard import consent as C
from local_operator.guard import decisions as gd
from local_operator.guard import dispatch_gate, ingest, team_names
from local_operator.guard import v2_queue as V2Q
from local_operator.guard import work_runtime as WR
from local_operator.guard import work_scope as WS
from tests.unit.guard._prompt_login import synthetic_guard_login  # noqa: F401 - autouse
from tests.unit.guard._ta3a_child import FileKeyStore
from tests.unit.guard.test_guard_work_only_launch import (
    ACCOUNT,
    ORG_A,
    ORG_B,
    _create_session_dir,
    _create_team,
    _grant_org,
    _GuardV2Server,
    _offer_dict,
    _write_org_hub_record,
)

REPO = Path(__file__).resolve().parents[3]
CHILD = Path(__file__).with_name("_ta3a_child.py")
TODAY = datetime.now(UTC).date().isoformat()
HANDLE = "e1." + "a1" * 16  # the server's team_grant handle shape: [a-z0-9]{1,16}.[0-9a-f]{32}
OUTCOMES = ("block", "warn", "allow", "pass")
_SIX_KEYS = {"record_id", "schema", "day", "outcome", "rule_class", "tool_class"}
_BATCH_KEYS = {
    "schema",
    "tenant",
    "install_id",
    "collection_rev",
    "revocation_gen",
    "nonce",
    "ts",
    "decisions",
    "batch_id",
    "namespace_epoch",
}
RULE_CLASSES = ("dangerous_delete", "policy_write", "custom", "guard_error")


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def srv() -> Iterator[_GuardV2Server]:
    server = _GuardV2Server()
    try:
        yield server
    finally:
        server.close()


_EXTRA_SERVERS: list[_GuardV2Server] = []


@pytest.fixture(autouse=True)
def _clean_runtime_state() -> Iterator[None]:
    yield
    while _EXTRA_SERVERS:
        _EXTRA_SERVERS.pop().close()
    WR.discard_all_buffers()
    gd.set_decision_sink(None)


@dataclass
class Dest:
    root: Path
    keys: str
    install_id: str
    team_id: str
    policy_gen: int
    host: Any
    org_owned: bool = False


def _destination(
    tmp_path: Path,
    srv: _GuardV2Server,
    monkeypatch: pytest.MonkeyPatch | None = None,
    *,
    org_owned: bool = False,
    name: str = "cfg",
    team_name: str = "Alpha",
) -> Dest:
    """A real granted org + selected team + session in an isolated config dir."""

    root = tmp_path / name
    root.mkdir()
    keys = str(tmp_path / f"{name}-keys.json")
    if srv.offers:
        # The fixture server already granted an org to another install: a second
        # destination needs its own server to see a first-enrollment offer.
        srv = _GuardV2Server()
        _EXTRA_SERVERS.append(srv)
    _write_org_hub_record(root, [(ORG_A, "Org Alpha", "member")])
    # ``_grant_org`` is annotated for the in-memory store; any load/store/delete store works,
    # and only a file-backed one can be shared with the out-of-process senders.
    store: Any = FileKeyStore(keys)
    host = _grant_org(root, srv, store, ORG_A, "Org Alpha", ["decisions", "trace_detail"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(root, team_name)
    if org_owned:
        assert monkeypatch is not None
        monkeypatch.setattr(
            WS, "_load_verified_team_org_owners", lambda _r: ({team_id: ORG_A}, set(), False)
        )
    pol = WS.WorkScopeStore(root).set_selected_teams(ACCOUNT, ORG_A, [team_id])
    _create_session_dir(root, "sess_a", [{"id": "m1", "role": "user", "content": "x"}])
    return Dest(root, keys, install_id, team_id, pol.policy_gen, host, org_owned)


def _dec(
    outcome: str = "block",
    rule_class: str = "custom",
    *,
    label: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "record_id": uuid.uuid4().hex,
        "schema": gd.DECISION_SCHEMA,
        "day": TODAY,
        "outcome": outcome,
        "rule_class": rule_class,
        "tool_class": "shell",
    }
    if label is not None:
        rec["team_label"] = label
    rec.update(extra or {})
    return rec


def _enriched(label: str | None) -> dict[str, Any]:
    """The optional keys a real client queues beside the six-key core (incl. captured name)."""

    extra: dict[str, Any] = {
        "harness": "local-operator",
        "client_version": "0.118.16",
        "guardrails_enabled": True,
    }
    if label is not None:
        extra["team_label"] = label
    return extra


def _promote(dest: Dest, decisions: list[dict[str, Any]]) -> int:
    return V2Q.GuardV2Queue(dest.root).promote(
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=dest.install_id,
        team_id=dest.team_id,
        policy_gen=dest.policy_gen,
        session_id="sess_a",
        decisions=decisions,
    )


def _pending(dest: Dest) -> list[V2Q.QueuedV2Row]:
    return V2Q.GuardV2Queue(dest.root).pending_for_destination(
        ACCOUNT, ORG_A, dest.install_id, "decisions"
    )


def _snapshot(path: Path) -> dict[str, Any]:
    """Schema-level identity of one SQLite store: generation, tables and DDL, counts, bytes."""

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {
            r[0]: r[1]
            for r in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'")
            if not r[0].startswith("sqlite_")
        }
        return {
            "user_version": conn.execute("PRAGMA user_version").fetchone()[0],
            "tables": tables,
            "counts": {
                t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]  # noqa: S608
                for t in tables
            },
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    finally:
        conn.close()


def _stores(root: Path) -> dict[str, dict[str, Any]]:
    return {
        name: _snapshot(root / "guard" / name) for name in ("consent.sqlite3", "work_scope.sqlite3")
    }


class _Receiver:
    """A loopback Guard ingest endpoint with controllable misbehaviour.

    ``mode``: ``ok`` | ``reject_named`` (400 guard_invalid_request on any
    ``team_label``) | ``hold`` (read the whole body, then wait) | ``stall``
    (read headers only, never the body) | ``slowdrip`` (read the body in small
    paced chunks).
    """

    def __init__(self, *, capability: bool = False, mode: str = "ok") -> None:
        self.capability = capability
        self.mode = mode
        self.posts: list[dict[str, Any]] = []
        self.arrived = threading.Event()
        self.release = threading.Event()
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reply(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                result: dict[str, Any] = {"status": "sharing"}
                if owner.capability:
                    result["observability_enrichment_v1"] = True
                self._reply(200, {"result": result})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    self._post()
                except (BrokenPipeError, ConnectionResetError):
                    return  # the sender was killed mid-request: nothing left to answer

            def _post(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if owner.mode == "stall":
                    owner.arrived.set()
                    owner.release.wait(30)
                    return
                if owner.mode == "slowdrip":
                    chunks: list[bytes] = []
                    got = 0
                    while got < length:
                        piece = self.rfile.read(min(2048, length - got))
                        if not piece:
                            return
                        chunks.append(piece)
                        got += len(piece)
                        owner.arrived.set()
                        time.sleep(0.05)
                    raw = b"".join(chunks)
                else:
                    raw = self.rfile.read(length)
                    owner.arrived.set()
                body = json.loads(raw)
                if owner.mode == "hold":
                    owner.release.wait(30)
                payload = body["payload"]
                owner.posts.append({"path": self.path, "body": body, "raw": raw.decode()})
                named = any("team_label" in d for d in payload.get("decisions", ()))
                if owner.mode == "reject_named" and named:
                    self._reply(400, {"code": "guard_invalid_request", "error": "bad wire"})
                    return
                if self.path.endswith("/traces"):
                    result = {
                        "batch_id": payload["batch_id"],
                        "accepted": len(payload["traces"]),
                        "rejected": [],
                    }
                else:
                    result = {
                        "batch_id": payload["batch_id"],
                        "replayed": False,
                        "accepted": True,
                        "refused_fields": [],
                    }
                self._reply(200, {"result": result})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def close(self) -> None:
        self.release.set()
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture()
def receivers() -> Iterator[list[_Receiver]]:
    made: list[_Receiver] = []
    yield made
    for r in made:
        r.close()


def _receiver(made: list[_Receiver], **kw: Any) -> _Receiver:
    r = _Receiver(**kw)
    made.append(r)
    return r


def _child_env(tree: Path | str, home: Path) -> dict[str, str]:
    # No LOP_* / CMUX_* inheritance, a scratch HOME, and ONLY the tree under test.
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "PYTHONPATH": str(tree),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _spawn(tree: Path | str, cfg: dict[str, Any], home: Path) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, str(CHILD), json.dumps(cfg)],
        env=_child_env(tree, home),
        cwd=str(home),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _collect(proc: subprocess.Popen[str], timeout: float = 120) -> dict[str, Any]:
    out, err = proc.communicate(timeout=timeout)
    assert proc.returncode == 0, f"child failed rc={proc.returncode}\n{err[-3000:]}"
    line = next(ln for ln in out.splitlines() if ln.startswith("CHILD_JSON "))
    return json.loads(line[len("CHILD_JSON ") :])


def _run(tree: Path | str, cfg: dict[str, Any], home: Path) -> dict[str, Any]:
    return _collect(_spawn(tree, cfg, home))


def _flush_cfg(dest: Dest, base_url: str, **extra: Any) -> dict[str, Any]:
    return {
        "mode": "flush",
        "config_dir": str(dest.root),
        "base_url": base_url,
        "key_file": dest.keys,
        "account": ACCOUNT,
        "tenant": ORG_A,
        "install": dest.install_id,
        # The child cannot share this process's monkeypatch: tell it which team the
        # (patched) provenance record says this org owns.
        **({"org_team_id": dest.team_id} if dest.org_owned else {}),
        **extra,
    }


def _seed_cfg(dest: Dest, decisions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "mode": "seed",
        "config_dir": str(dest.root),
        "now": time.time(),
        "batches": [
            {
                "account_id": ACCOUNT,
                "tenant_id": ORG_A,
                "install_id": dest.install_id,
                "team_id": dest.team_id,
                "policy_gen": dest.policy_gen,
                "session_id": "sess_a",
                "decisions": decisions,
            }
        ],
    }


def _legacy_tree(tag: str, key: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The REAL released client: ``git archive <tag>`` extracted, or skip (never vacuous)."""

    preset = os.environ.get(key)
    if preset and (Path(preset) / "local_operator").is_dir():
        return Path(preset)
    probe = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip(f"release tag {tag} not available in this checkout; set {key}")
    dest = tmp_path_factory.mktemp(f"legacy-{tag}")
    archive = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "archive",
            tag,
            "--",
            ":(glob)local_operator/**/*.py",
            ":(glob)local_operator/**/*.json",
        ],
        capture_output=True,
        check=True,
    )
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)
    return dest


@pytest.fixture(scope="session")
def tree14(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _legacy_tree("v0.118.14", "TA3A_LEGACY_TREE_14", tmp_path_factory)


@pytest.fixture(scope="session")
def tree16(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _legacy_tree("v0.118.16", "TA3A_LEGACY_TREE_16", tmp_path_factory)


class _WireError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status_code = status
        self.code = code


class _FakeClient:
    """In-process transport double; no handoff hook, so the gate is held until the call returns."""

    def __init__(self, *, capability: bool, reject_named: bool = False) -> None:
        self.capability = capability
        self.reject_named = reject_named
        self.ingests: list[dict[str, Any]] = []

    def guard_status(self, tenant_id: str, *, install_id: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"status": "sharing"}
        if self.capability:
            out["observability_enrichment_v1"] = True
        return out

    def guard_ingest(self, envelope: dict[str, Any]) -> dict[str, Any]:
        self.ingests.append(envelope)
        if self.reject_named and any("team_label" in d for d in envelope["payload"]["decisions"]):
            raise _WireError(400, "guard_invalid_request")
        return {
            "batch_id": envelope["payload"]["batch_id"],
            "accepted": True,
            "refused_fields": [],
        }


def _uploader(dest: Dest, client: Any, **kw: Any) -> WR.WorkV2Uploader:
    return WR.WorkV2Uploader(
        dest.root,
        transport_factory=lambda: (client, ACCOUNT),
        key_store=FileKeyStore(dest.keys),
        **kw,
    )


def _enable_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """TEST-ONLY: the sole route to the enabled branch (pinned unreachable below)."""

    monkeypatch.setattr(team_names, "_ENABLED", True)
    monkeypatch.setattr(WR.WorkV2Uploader, "_names_permitted", staticmethod(lambda c: True))


def _bind_names(dest: Dest, name: str = "Alpha") -> int:
    queue = V2Q.GuardV2Queue(dest.root)
    bound = 0
    for row in _pending(dest):
        bound += queue.put_team_name(
            row.id,
            account_id=ACCOUNT,
            tenant_id=ORG_A,
            install_id=dest.install_id,
            team_id=dest.team_id,
            policy_gen=dest.policy_gen,
            grant_handle=HANDLE,
            team_name=name,
        )
    return bound


def _named_dest(
    tmp_path: Path,
    srv: _GuardV2Server,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[dict[str, Any]] | None = None,
    **kw: Any,
) -> Dest:
    """A destination whose queued rows carry a bound team name (test-only seam; 3a ships none)."""

    dest = _destination(tmp_path, srv, monkeypatch, org_owned=True, **kw)
    rows = rows if rows is not None else [_dec("block", extra=_enriched("Alpha"))]
    _promote(dest, rows)
    _enable_names(monkeypatch)
    assert _bind_names(dest) == len(rows)
    return dest


def _no_exclusion(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """Make this process look like one that cannot give cross-process exclusion.

    ``no_fcntl`` is Windows (``import fcntl`` fails); the ``flock_*`` cases are a filesystem
    that refuses the lock. Apply it AFTER the fixture setup: only dispatch should feel it.
    """

    if how == "no_fcntl":
        # The harness imports ``tests.ci_test_cache`` lazily (the real-store descriptor guard)
        # and captures ``fcntl.fcntl`` at import. Load it BEFORE hiding fcntl: imported inside
        # the window it would capture ``None`` and every later temp-dir cleanup in this process
        # would fail closed ("cannot verify directory descriptor").
        import tests.ci_test_cache  # noqa: F401

        monkeypatch.setitem(sys.modules, "fcntl", None)
        return
    import fcntl

    code = {"flock_enolck": errno.ENOLCK, "flock_enotsup": errno.ENOTSUP}[how]

    def refuse(fd: int, op: int) -> None:
        raise OSError(code, "locking is not available here")

    monkeypatch.setattr(fcntl, "flock", refuse)


NO_EXCLUSION = ["no_fcntl", "flock_enolck", "flock_enotsup"]


def _open_fds() -> int:
    return len(os.listdir("/dev/fd"))


def _names_the_seam(source: str) -> list[int]:
    """Lines at which ``source`` names the ``_ENABLED`` switch in any spelling that matters.

    Not a substring heuristic: a plain name, an attribute (``team_names._ENABLED = True``), an
    aliased import (``from ...team_names import _ENABLED``) and a ``getattr``/``setattr`` string
    literal all count, while an unrelated ``FEATURE_ENABLED`` does not.
    """

    hits = []
    for node in ast.walk(ast.parse(source)):
        if (
            (isinstance(node, ast.Name) and node.id == "_ENABLED")
            or (isinstance(node, ast.Attribute) and node.attr == "_ENABLED")
            or (isinstance(node, ast.alias) and node.name == "_ENABLED")
            or (isinstance(node, ast.Constant) and node.value == "_ENABLED")
        ):
            hits.append(getattr(node, "lineno", 0))
    return hits


# ---------------------------------------------------------------------------
# 1. Disabled BY CONSTRUCTION
# ---------------------------------------------------------------------------


def test_names_are_disabled_by_construction_and_no_shipped_module_reaches_the_seam() -> None:
    assert team_names._ENABLED is False
    assert team_names.names_enabled() is False
    assert team_names.prove_bound_name("Alpha", "Alpha", HANDLE) is None
    assert team_names.team_name_wire_fields(team_names.NameProof("Alpha", HANDLE)) == {}

    # The switch reads no environment, file, consent or server answer.
    source = (REPO / "local_operator/guard/team_names.py").read_text()
    tree = ast.parse(source)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
    }
    assert not names & {"environ", "getenv", "open", "read_text", "load", "loads", "connect"}

    # No other shipped module assigns or even names the seam (tests live under tests/). The
    # text prefilter only skips files that cannot contain the identifier; the AST decides.
    offenders = []
    for path in (REPO / "local_operator").rglob("*.py"):
        if path.name == "team_names.py" and path.parent.name == "guard":
            continue
        text = path.read_text(errors="ignore")
        if "_ENABLED" in text:
            offenders += [f"{path.relative_to(REPO)}:{n}" for n in _names_the_seam(text)]
    assert offenders == []


@pytest.mark.parametrize(
    "snippet",
    [
        "from local_operator.guard.team_names import _ENABLED\n",
        "from local_operator.guard import team_names\nteam_names._ENABLED = True\n",
        "import local_operator.guard.team_names as t\nsetattr(t, '_ENABLED', True)\n",
        "_ENABLED = True\n",
    ],
)
def test_the_seam_scan_catches_every_spelling_a_substring_check_would_miss(snippet: str) -> None:
    assert _names_the_seam(snippet)
    assert _names_the_seam("FEATURE_ENABLED = True\nx = obj.GUARD_ENABLED\n") == []


def test_sidecar_refuses_every_write_and_creates_nothing_while_names_are_disabled(
    tmp_path: Path, srv: _GuardV2Server
) -> None:
    dest = _destination(tmp_path, srv)
    _promote(dest, [_dec("block", label="Alpha")])
    queue_path = V2Q.guard_v2_queue_path(dest.root)
    before = _snapshot(queue_path)
    assert _bind_names(dest) == 0
    assert V2Q.GuardV2Queue(dest.root).team_names_for(_pending(dest)) == {}
    assert V2Q.GuardV2Queue(dest.root).purge_team_names(ACCOUNT, ORG_A) == 0
    assert _snapshot(queue_path) == before  # no table, no row, not one byte


@pytest.mark.parametrize(
    "candidate,valid",
    [
        ("platform", True),
        ("Platform Team", True),
        ("ml.core", True),
        ("a", True),
        ("z" * 64, True),
        ("team_1-b", True),
        ("team " + "bearer" + " x", False),  # bearer segment
        ("a/b", False),  # slash
        ("a:b", False),  # colon
        ("z" * 65, False),  # 65 chars
        ("deadbeef" * 4, False),  # hex run
        ("QWxhZGRpbjpvcGVuU2VzYW1lMTIzNDU2Nzg5MA", False),  # base64-like
        ("platf\u00f3rm", False),  # non-ASCII
        ("plat\u0007form", False),  # control
        ("a\nb", False),
        ("   ", False),
        ("", False),
        ("<b>", False),
        ("sk-" + "a" * 12, False),  # token prefix
    ],
)
def test_team_name_grammar_vectors_match_the_server_grammar(candidate: str, valid: bool) -> None:
    assert team_names.valid_team_name(candidate) is valid


# The set the producer treats as a security event: warn/block (warn is an ask, not a new enum)
# or any guard_error. Everything else is a normal allow/pass and may never look a name up.
_CLASSIFIABLE = {
    (o, r) for o in OUTCOMES for r in RULE_CLASSES if o in ("block", "warn") or r == "guard_error"
}


def test_classification_matrix_is_four_outcomes_by_four_rule_classes() -> None:
    got = {
        (o, r)
        for o in OUTCOMES
        for r in RULE_CLASSES
        if team_names.qualifies_as_security_event(o, r)
    }
    assert got == _CLASSIFIABLE and len(got) == 10
    assert not team_names.qualifies_as_security_event("block", "unknown_class")
    assert not team_names.qualifies_as_security_event("deny", "custom")


def _matrix_rows() -> list[dict[str, Any]]:
    return [_dec(o, r, extra=_enriched("Alpha")) for o in OUTCOMES for r in RULE_CLASSES]


def test_disabled_flush_never_looks_a_name_up_for_any_of_the_sixteen_classes(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _destination(tmp_path, srv, monkeypatch, org_owned=True)
    rows = _matrix_rows()
    assert _promote(dest, rows) == 16
    calls: list[str] = []
    monkeypatch.setattr(
        V2Q.GuardV2Queue, "team_names_for", lambda *a, **k: calls.append("sidecar") or {}
    )
    monkeypatch.setattr(
        WS.WorkScopeStore, "team_binding", lambda *a, **k: calls.append("binding") or (False,)
    )
    client = _FakeClient(capability=True)
    report = _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    assert report.sent_batches == 1 and calls == []
    sent = client.ingests[0]["payload"]["decisions"]
    assert {d["record_id"] for d in sent} == {r["record_id"] for r in rows}
    assert all("team_label" not in d and "team_grant" not in d for d in sent)
    assert not ingest.carries_team_name(client.ingests[0]["payload"])


def test_enabled_seam_looks_up_only_classifiable_cases_and_names_only_those(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _destination(tmp_path, srv, monkeypatch, org_owned=True)
    rows = _matrix_rows()
    _promote(dest, rows)
    _enable_names(monkeypatch)
    assert _bind_names(dest) == 16
    looked_up: list[list[int]] = []
    real = V2Q.GuardV2Queue.team_names_for

    def spy(self: V2Q.GuardV2Queue, asked: Any) -> Any:
        looked_up.append([r.id for r in asked])
        return real(self, asked)

    monkeypatch.setattr(V2Q.GuardV2Queue, "team_names_for", spy)
    client = _FakeClient(capability=True)
    _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    payload = client.ingests[0]["payload"]
    named = {d["record_id"] for d in payload["decisions"] if "team_label" in d}
    expect = {r["record_id"] for r in rows if (r["outcome"], r["rule_class"]) in _CLASSIFIABLE}
    assert named == expect and len(named) == 10
    # Two reads, each over ONLY the ten classifiable rows: one while preparing the batch and
    # one under the dispatch gate (the re-read). The six normal allow/pass rows never reach it.
    assert len(looked_up) == 2 and all(len(ids) == 10 for ids in looked_up)
    assert set(looked_up[0]) == set(looked_up[1])
    for d in payload["decisions"]:
        if "team_label" in d:
            assert (d["team_label"], d["team_grant"]) == ("Alpha", HANDLE)


def test_named_projection_keeps_record_ids_and_distinct_receipts_across_the_ladder() -> None:
    rec = _dec("block", extra=_enriched("Alpha"))
    proof = {rec["record_id"]: team_names.NameProof("Alpha", HANDLE)}

    def build(**kw: Any) -> dict[str, Any]:
        return ingest.build_payload(
            tenant=ORG_A,
            install_id="i" * 32,
            collection_rev=1,
            revocation_gen=0,
            families={"decisions": [rec]},
            ts=1_795_000_000,
            nonce="ab" * 16,
            **kw,
        )

    legacy = build()
    enriched = build(observability_enrichment=True)
    # Disabled: even a proof handed in changes nothing (byte-identical enriched projection).
    assert build(observability_enrichment=True, team_names=proof) == enriched
    assert ingest.carries_team_name(enriched) is False
    assert set(legacy["decisions"][0]) == _SIX_KEYS
    assert "team_label" not in enriched["decisions"][0]


def test_named_ladder_with_seam_named_enriched_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(team_names, "_ENABLED", True)
    rec = _dec("warn", extra=_enriched("Alpha"))
    allow = _dec("allow", extra=_enriched("Alpha"))
    proof = {
        rec["record_id"]: team_names.NameProof("Alpha", HANDLE),
        allow["record_id"]: team_names.NameProof("Alpha", HANDLE),
    }

    def build(**kw: Any) -> dict[str, Any]:
        return ingest.build_payload(
            tenant=ORG_A,
            install_id="i" * 32,
            collection_rev=1,
            revocation_gen=0,
            families={"decisions": [rec, allow]},
            ts=1_795_000_000,
            nonce="ab" * 16,
            **kw,
        )

    named = build(observability_enrichment=True, team_names=proof)
    enriched = build(observability_enrichment=True)
    legacy = build()
    by_id = {d["record_id"]: d for d in named["decisions"]}
    assert by_id[rec["record_id"]]["team_label"] == "Alpha"
    assert by_id[rec["record_id"]]["team_grant"] == HANDLE
    # A normal allow is never named even with a proof in hand.
    assert "team_label" not in by_id[allow["record_id"]]
    ids = [[d["record_id"] for d in p["decisions"]] for p in (named, enriched, legacy)]
    assert ids[0] == ids[1] == ids[2]  # stable record IDs across the three projections
    assert len({named["batch_id"], enriched["batch_id"], legacy["batch_id"]}) == 3
    # No named wire at all without the enriched capability.
    assert not ingest.carries_team_name(build(team_names=proof))


def test_signer_discards_captured_text_unless_equal_to_the_bound_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prove = team_names.prove_bound_name
    assert prove("Alpha", "Alpha", HANDLE) is None  # disabled: nothing is ever proven
    monkeypatch.setattr(team_names, "_ENABLED", True)
    assert prove("Alpha", "Alpha", HANDLE) == team_names.NameProof("Alpha", HANDLE)
    assert prove("Alpha", "beta", HANDLE) is None  # renamed since capture
    assert prove(None, "Alpha", HANDLE) is None  # nothing captured
    assert prove("Alpha", "Alpha", "nope") is None  # no usable grant handle
    assert prove("a/b", "a/b", HANDLE) is None  # grammar-invalid even when equal
    assert prove("a  b", "a b", HANDLE) == team_names.NameProof("a b", HANDLE)


def test_is_team_eligible_keeps_its_arity_and_the_sibling_adds_the_verified_source(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = _destination(tmp_path, srv, name="local")
    store = WS.WorkScopeStore(local.root)
    legacy = store.is_team_eligible(ACCOUNT, ORG_A, local.team_id)
    assert len(legacy) == 3 and legacy[0] is True
    full = store.team_binding(ACCOUNT, ORG_A, local.team_id)
    assert full[:3] == legacy and full[3] == WS.TEAM_SOURCE_LOCAL
    org = _destination(tmp_path, srv, monkeypatch, org_owned=True, name="org")
    org_full = WS.WorkScopeStore(org.root).team_binding(ACCOUNT, ORG_A, org.team_id)
    assert org_full[0] is True and org_full[3] == WS.TEAM_SOURCE_ORG
    gone = store.team_binding(ACCOUNT, ORG_A, "no-such-team")
    assert gone == (False, gone[1], "", "")
    assert store.is_team_eligible(ACCOUNT, ORG_A, "no-such-team") == gone[:3]


# ---------------------------------------------------------------------------
# 2. Sidecar (additive, same queue file, never-reused row id)
# ---------------------------------------------------------------------------


def test_sidecar_is_additive_bound_and_never_inherited_through_a_reused_id(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _destination(tmp_path, srv)
    queue = V2Q.GuardV2Queue(dest.root)
    _promote(
        dest, [_dec("block", extra=_enriched("Alpha")), _dec("warn", extra=_enriched("Alpha"))]
    )
    qpath = V2Q.guard_v2_queue_path(dest.root)
    base = _snapshot(qpath)
    _enable_names(monkeypatch)
    assert _bind_names(dest) == 2
    after = _snapshot(qpath)
    # Additive: same generation, `queued_records` DDL and rows untouched, one new table.
    assert after["user_version"] == base["user_version"] == V2Q.V2_QUEUE_SCHEMA_VERSION
    assert after["tables"]["queued_records"] == base["tables"]["queued_records"]
    assert set(after["tables"]) - set(base["tables"]) == {"queued_record_team_names"}
    rows = _pending(dest)
    found = queue.team_names_for(rows)
    assert {f.team_name for f in found.values()} == {"Alpha"} and len(found) == 2

    # Bound to the row's own binding: a different work generation / team / install = omitted.
    for field_name, value in (("policy_gen", 99), ("team_id", "other"), ("install_id", "other")):
        tampered = [V2Q.QueuedV2Row(**{**r.__dict__, field_name: value}) for r in rows]
        assert queue.team_names_for(tampered) == {}, field_name

    # Bad grammar / handle never reach disk.
    assert not queue.put_team_name(
        rows[0].id,
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=dest.install_id,
        team_id=dest.team_id,
        policy_gen=dest.policy_gen,
        grant_handle=HANDLE,
        team_name="a/b",
    )

    # An OLDER client deletes the parent row by id and knows nothing of the sidecar. A later
    # row can never inherit the orphan because AUTOINCREMENT never reuses an id.
    conn = sqlite3.connect(qpath)
    conn.execute("DELETE FROM queued_records WHERE id = ?", (rows[0].id,))
    conn.commit()
    conn.close()
    _promote(dest, [_dec("block", extra=_enriched("Alpha"))])
    fresh = [r for r in _pending(dest) if r.id not in {x.id for x in rows}]
    assert fresh and fresh[0].id > rows[1].id
    assert queue.team_names_for(fresh) == {}
    # The new build's next delete sweeps the orphan; mark_sent also drops names for sent rows.
    queue.delete_rows([rows[1].id])
    conn = sqlite3.connect(qpath)
    assert conn.execute("SELECT COUNT(*) FROM queued_record_team_names").fetchone()[0] == 0
    conn.close()

    # Names-only cut: durable, drops names, keeps the rows queued.
    _bind_names(dest)
    assert queue.purge_team_names(ACCOUNT, ORG_A) == 1
    assert queue.team_names_for(_pending(dest)) == {} and len(_pending(dest)) == 1


def test_sidecar_refuses_a_row_that_predates_the_bind_or_is_not_pending(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _destination(tmp_path, srv)
    _promote(dest, [_dec("block")])
    _enable_names(monkeypatch)
    row = _pending(dest)[0]
    queue = V2Q.GuardV2Queue(dest.root)
    queue.mark_sent([row.id])
    assert _bind_names(dest) == 0  # no grant-stamp backfill onto delivered/old rows
    ok = queue.put_team_name(
        row.id,
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=dest.install_id,
        team_id=dest.team_id,
        policy_gen=dest.policy_gen,
        grant_handle=HANDLE,
        team_name="Alpha",
    )
    assert ok is False


# ---------------------------------------------------------------------------
# 3. Real legacy clients: byte-identical drain, A/B + A/A rows, downgrade, .16 <-> new queue
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("capability", [False, True], ids=["legacy_wire", "enriched_wire"])
def test_real_legacy_rows_drain_byte_identically_to_0_118_16_with_no_name(
    tmp_path: Path,
    srv: _GuardV2Server,
    receivers: list[_Receiver],
    tree14: Path,
    tree16: Path,
    capability: bool,
) -> None:
    dest = _destination(tmp_path, srv)
    # Real 0.118.14 writes A/B and A/A rows (two teams / the same team twice) into the queue.
    rows = [
        _dec("block", "custom", extra=_enriched("Alpha")),  # A
        _dec("warn", "dangerous_delete", extra=_enriched("beta")),  # B
        _dec("allow", "policy_write", extra=_enriched("Alpha")),  # A
        _dec("pass", "guard_error", extra=_enriched("Alpha")),  # A (A/A)
    ]
    assert _run(tree14, _seed_cfg(dest, rows), tmp_path)["inserted"] == 4
    d16, dnew = tmp_path / "d16", tmp_path / "dnew"
    shutil.copytree(dest.root, d16)
    shutil.copytree(dest.root, dnew)
    before = _stores(dnew)
    fixed = int(time.time())
    r16 = _receiver(receivers, capability=capability)
    rnew = _receiver(receivers, capability=capability)
    dest16, destnew = dataclasses.replace(dest, root=d16), dataclasses.replace(dest, root=dnew)
    out16 = _run(tree16, _flush_cfg(dest16, r16.base_url, fixed_ts=fixed), tmp_path)
    outnew = _run(REPO, _flush_cfg(destnew, rnew.base_url, fixed_ts=fixed), tmp_path)
    assert out16["sent_batches"] == outnew["sent_batches"] == 1
    assert len(r16.posts) == len(rnew.posts) == 1
    # Same signed bytes: the Ed25519 signature is deterministic, so equal means equal.
    assert rnew.posts[0]["body"] == r16.posts[0]["body"]
    sent = rnew.posts[0]["body"]["payload"]["decisions"]
    assert {d["record_id"] for d in sent} == {r["record_id"] for r in rows}
    raw = rnew.posts[0]["raw"]
    assert "team_label" not in raw and "team_grant" not in raw
    assert "Alpha" not in raw and "beta" not in raw
    assert set(rnew.posts[0]["body"]["payload"]) <= _BATCH_KEYS
    # Nothing widened: scopes in the live consent are exactly what they were, stores untouched.
    assert _stores(dnew) == before
    assert _stores(d16)["consent.sqlite3"]["tables"] == before["consent.sqlite3"]["tables"]
    q16 = _snapshot(V2Q.guard_v2_queue_path(d16))
    qnew = _snapshot(V2Q.guard_v2_queue_path(dnew))
    assert qnew["user_version"] == q16["user_version"] == V2Q.V2_QUEUE_SCHEMA_VERSION
    assert qnew["tables"] == q16["tables"] and "queued_record_team_names" not in qnew["tables"]
    assert qnew["counts"] == q16["counts"]


def test_older_clients_open_a_queue_the_new_build_wrote_and_vice_versa(
    tmp_path: Path,
    srv: _GuardV2Server,
    receivers: list[_Receiver],
    tree16: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest = _destination(tmp_path, srv, monkeypatch, org_owned=True)
    _promote(
        dest, [_dec("block", extra=_enriched("Alpha")), _dec("warn", extra=_enriched("Alpha"))]
    )
    plain = tmp_path / "plain"
    shutil.copytree(dest.root, plain)
    _enable_names(monkeypatch)
    assert _bind_names(dest) == 2  # a queue WITH the new sidecar table and rows in it
    qpath = V2Q.guard_v2_queue_path(dest.root)
    assert "queued_record_team_names" in _snapshot(qpath)["tables"]
    fixed = int(time.time())
    r_plain = _receiver(receivers)
    r_side = _receiver(receivers)
    plain_dest = dataclasses.replace(dest, root=plain)
    _run(tree16, _flush_cfg(plain_dest, r_plain.base_url, fixed_ts=fixed), tmp_path)
    # Real 0.118.16 opens, drains and deletes rows of the queue this build wrote.
    out = _run(tree16, _flush_cfg(dest, r_side.base_url, fixed_ts=fixed), tmp_path)
    assert out["sent_batches"] == 1
    assert r_side.posts[0]["body"] == r_plain.posts[0]["body"]
    assert "team_label" not in r_side.posts[0]["raw"]
    # The older client left an orphan sidecar row; the new build sweeps it on its next write.
    V2Q.GuardV2Queue(dest.root).prune()
    conn = sqlite3.connect(qpath)
    assert conn.execute("SELECT COUNT(*) FROM queued_record_team_names").fetchone()[0] == 0
    conn.close()
    # And the new build opens a queue the older client had already marked sent/emptied.
    assert V2Q.GuardV2Queue(dest.root).pending_count() == 0


def test_real_0_118_16_can_read_decline_and_fully_revoke_a_store_this_build_wrote(
    tmp_path: Path, srv: _GuardV2Server, receivers: list[_Receiver], tree16: Path
) -> None:
    dest = _destination(tmp_path, srv)
    _promote(dest, [_dec("block", extra=_enriched("Alpha"))])
    # The new build drains once (so every store has been written by THIS build's code).
    recv = _receiver(receivers)
    _run(REPO, _flush_cfg(dest, recv.base_url), tmp_path)
    assert len(recv.posts) == 1
    _promote(dest, [_dec("warn", extra=_enriched("Alpha"))])
    before = _stores(dest.root)
    ops = {
        "mode": "consent_ops",
        "config_dir": str(dest.root),
        "key_file": dest.keys,
        "tenant": ORG_A,
        "decline_offer": _offer_dict(ORG_B, "Org Beta", ["decisions"]),
        "revoke": True,
    }
    out = _run(tree16, ops, tmp_path)
    assert out["live_before"] == [ORG_A] and out["declined"]
    # The revoke POST has nowhere to go (no transport): ``failed`` is the HTTP leg, while the
    # local Stop is what matters and is committed first (nothing is live afterwards).
    assert out["live_after"] == []
    # Same schema generations and table keys before and after the older client wrote.
    after = _stores(dest.root)
    for name in before:
        assert after[name]["user_version"] == before[name]["user_version"]
        assert set(after[name]["tables"]) == set(before[name]["tables"])
    # Re-upgrade: the new build neither sees the old consent nor sends the queued row.
    assert C.GuardConsentHost(dest.root, transport=None, mirror=False).live_consents() == []
    again = _receiver(receivers)
    _run(REPO, _flush_cfg(dest, again.base_url), tmp_path)
    assert again.posts == []


# ---------------------------------------------------------------------------
# 4. Dispatch gate: fail closed, cross-process exclusion, Stop never waits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("how", NO_EXCLUSION)
def test_unnamed_sends_never_depend_on_cross_process_exclusion(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The baseline: with no ``fcntl`` (Windows) or a refused ``flock`` an unnamed batch sends."""

    dest = _destination(tmp_path, srv)
    rows = [_dec("block", extra=_enriched("Alpha")), _dec("warn", extra=_enriched("Alpha"))]
    _promote(dest, rows)
    _no_exclusion(monkeypatch, how)
    client = _FakeClient(capability=True)
    report = _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    assert len(client.ingests) == 1 and report.sent_batches == 1  # exactly one POST
    assert "guard_dispatch_exclusion_unavailable" not in report.results
    assert not ingest.carries_team_name(client.ingests[0]["payload"])
    assert _pending(dest) == []  # delivered, not left queued to age out
    # Main's path: no gate directory is even created for an unnamed send.
    assert not (dest.root / "guard" / "dispatch").exists()


@pytest.mark.parametrize("is_trace", [False, True], ids=["events", "traces"])
def test_unnamed_envelopes_reach_the_sender_with_the_raw_client_and_no_gate(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch, is_trace: bool
) -> None:
    """``_dispatch`` decides from the SIGNED envelope: a trace never carries a name either."""

    dest = _destination(tmp_path, srv)
    _no_exclusion(monkeypatch, "no_fcntl")
    payload = {"traces": [{"trace_id": "t"}]} if is_trace else {"decisions": [{"record_id": "r"}]}
    seen: list[Any] = []

    def send(client: Any, envelope: Any) -> ingest.IngestResult:
        seen.append(client)
        return ingest.IngestResult("accepted")

    client = object()
    nothing: Any = None  # the re-check inputs: an unnamed envelope must not touch them
    out = _uploader(dest, client)._dispatch(
        client=client,
        send=send,
        envelope={"payload": payload},
        rows=[],
        host=nothing,
        queue=nothing,
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=dest.install_id,
        is_trace=is_trace,
    )
    assert out.kind == "accepted"
    assert len(seen) == 1 and seen[0] is client  # not wrapped in the handoff transport
    assert not (dest.root / "guard" / "dispatch").exists()


@pytest.mark.parametrize("how", NO_EXCLUSION)
def test_named_sends_fail_closed_without_cross_process_exclusion_and_rows_stay_queued(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    dest = _named_dest(tmp_path, srv, monkeypatch)
    _no_exclusion(monkeypatch, how)
    client = _FakeClient(capability=True)
    report = _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    assert client.ingests == [] and report.sent_batches == 0  # not one byte went out
    assert "guard_dispatch_exclusion_unavailable" in report.results
    assert len(_pending(dest)) == 1  # queued, not dropped


def test_a_named_send_with_cross_process_exclusion_posts_once_and_releases_the_gate(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _named_dest(tmp_path, srv, monkeypatch)
    client = _FakeClient(capability=True)
    report = _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    assert len(client.ingests) == 1 and report.sent_batches == 1
    assert ingest.carries_team_name(client.ingests[0]["payload"])
    assert _pending(dest) == []
    assert dispatch_gate.dispatch_in_progress(dest.root, ACCOUNT, ORG_A, dest.install_id) is None


@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
def test_a_gate_directory_that_cannot_be_created_fails_closed_only_for_named_sends(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    if named:
        dest = _named_dest(tmp_path, srv, monkeypatch)
    else:
        dest = _destination(tmp_path, srv)
        _promote(dest, [_dec("block", extra=_enriched("Alpha"))])
    (dest.root / "guard" / "dispatch").write_text("a regular file where the gate directory goes")
    client = _FakeClient(capability=True)
    before = _open_fds()
    # Must RETURN a result: the synchronous callers of flush_destination do not guard it.
    report = _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    assert _open_fds() == before
    if named:
        assert client.ingests == [] and report.sent_batches == 0
        assert "guard_dispatch_exclusion_unavailable" in report.results
        assert len(_pending(dest)) == 1
    else:
        assert len(client.ingests) == 1 and report.sent_batches == 1  # main sends
        assert _pending(dest) == []


@pytest.mark.parametrize("how", ["parent_is_a_file", "lock_path_is_a_directory", "fchmod_refused"])
def test_an_unusable_gate_path_is_unavailable_not_an_exception_and_leaks_no_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    path = dispatch_gate.gate_path(tmp_path, "a", "t", "i")
    if how == "parent_is_a_file":
        path.parent.parent.mkdir(parents=True)
        path.parent.write_text("not a directory")
    elif how == "lock_path_is_a_directory":
        path.mkdir(parents=True)
    else:

        def refuse(fd: int, mode: int) -> None:
            raise OSError(errno.EPERM, "operation not permitted")

        monkeypatch.setattr(os, "fchmod", refuse)
    before = _open_fds()
    for _ in range(25):  # a leak would show as +25 here (the reviewer measured 25 of 25)
        with pytest.raises(dispatch_gate.DispatchGateUnavailable):
            with dispatch_gate.acquire(tmp_path, "a", "t", "i", wait_s=0.05):
                pytest.fail("a gate was granted on an unusable path")
    assert _open_fds() == before


def test_windows_refuses_the_gate_before_any_posix_only_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hiding ``fcntl`` alone would not show this: the os.* names must not be reached either.
    path = dispatch_gate.gate_path(tmp_path, ACCOUNT, ORG_A, "install")
    with monkeypatch.context() as windows:
        windows.setattr(procstate, "is_windows", lambda: True)
        for name in ("O_NOFOLLOW", "O_CLOEXEC", "fchmod", "pread", "pwrite"):
            windows.delattr(os, name)
        with pytest.raises(dispatch_gate.DispatchGateUnavailable):
            with dispatch_gate.acquire(tmp_path, ACCOUNT, ORG_A, "install"):
                pytest.fail("a gate was granted without cross-process exclusion")
        with pytest.raises(dispatch_gate.DispatchGateUnavailable):
            dispatch_gate._open_lock(path)
        assert not path.parent.exists()
        path.parent.mkdir(parents=True)
        path.touch()
        assert dispatch_gate.dispatch_in_progress(tmp_path, ACCOUNT, ORG_A, "install") is None


def test_a_symlink_planted_at_the_lock_path_is_not_followed(tmp_path: Path) -> None:
    import fcntl

    path = dispatch_gate.gate_path(tmp_path, "a", "t", "i")
    path.parent.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    path.symlink_to(victim)
    before = _open_fds()
    with pytest.raises(dispatch_gate.DispatchGateUnavailable):
        with dispatch_gate.acquire(tmp_path, "a", "t", "i", wait_s=0.05):
            pytest.fail("a gate was granted through a symlink")
    assert victim.read_text() == "precious"  # the pid write never reached the target
    assert _open_fds() == before
    assert dispatch_gate.dispatch_in_progress(tmp_path, "a", "t", "i") is None  # nor the probe
    # A normal gate is close-on-exec: it never leaks into a child this process spawns.
    path.unlink()
    with dispatch_gate.acquire(tmp_path, "a", "t", "i", wait_s=0.05) as gate:
        assert gate._fd is not None
        assert fcntl.fcntl(gate._fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC


def test_a_filesystem_that_refuses_flock_is_not_downgraded_to_a_process_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    def refuse(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setattr(fcntl, "flock", refuse)
    with pytest.raises(dispatch_gate.DispatchGateUnavailable):
        with dispatch_gate.acquire(tmp_path, "a", "t", "i", wait_s=0.05):
            pytest.fail("a gate was granted without cross-process exclusion")


def test_the_gate_serializes_real_processes_and_reports_who_is_dispatching(tmp_path: Path) -> None:
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys,time\n"
                "from local_operator.guard import dispatch_gate as g\n"
                "with g.acquire(sys.argv[1],'a','t','i') as gate:\n"
                "    print('HELD',flush=True); time.sleep(3)\n"
            ),
            str(tmp_path),
        ],
        env=_child_env(REPO, tmp_path),
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "HELD"
        seen = dispatch_gate.dispatch_in_progress(tmp_path, "a", "t", "i")
        assert seen is not None and seen.pid == holder.pid
        start = time.monotonic()
        with pytest.raises(dispatch_gate.DispatchGateBusy):
            with dispatch_gate.acquire(tmp_path, "a", "t", "i", wait_s=0.2):
                pytest.fail("two processes held one destination gate")
        assert 0.15 < time.monotonic() - start < 1.5
        # Another destination is independent.
        with dispatch_gate.acquire(tmp_path, "a", "t", "other", wait_s=0.2):
            pass
    finally:
        holder.wait(timeout=15)
    assert dispatch_gate.dispatch_in_progress(tmp_path, "a", "t", "i") is None


# ---------------------------------------------------------------------------
# 5. Real multiprocess barrier after signing
# ---------------------------------------------------------------------------


def _await(path: Path, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"timed out waiting for {path}"
        time.sleep(0.01)


def test_barrier_full_revoke_before_dispatch_means_no_post(
    tmp_path: Path, srv: _GuardV2Server, receivers: list[_Receiver], monkeypatch: pytest.MonkeyPatch
) -> None:
    # NAMED rows: only a named envelope is gated and re-checked (unnamed sends go straight out).
    dest = _named_dest(tmp_path, srv, monkeypatch)
    recv = _receiver(receivers, capability=True)
    park = tmp_path / "park"
    park.mkdir()
    cfg = _flush_cfg(dest, recv.base_url, park_dir=str(park), enable_names=True)
    proc = _spawn(REPO, cfg, tmp_path)
    try:
        _await(park / "parked")  # signed, parked before the gate
        started = time.monotonic()
        dest.host.revoke(ORG_A)
        assert dest.host.live_consents() == []  # the local cut is committed before any HTTP
        stop_s = time.monotonic() - started
        (park / "go").write_text("1")
        out = _collect(proc)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert recv.posts == []  # the parked signature was not a permit
    assert out["sent_batches"] == 0
    assert "guard_dispatch_cut_no_live_consent" in out["results"]
    assert V2Q.GuardV2Queue(dest.root).pending_count(tenant_id=ORG_A) == 0
    assert stop_s < 5


def test_barrier_names_only_cut_before_dispatch_sends_a_valid_unnamed_post(
    tmp_path: Path, srv: _GuardV2Server, receivers: list[_Receiver], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _destination(tmp_path, srv, monkeypatch, org_owned=True)
    rows = [_dec("block", extra=_enriched("Alpha")), _dec("warn", extra=_enriched("Alpha"))]
    _promote(dest, rows)
    _enable_names(monkeypatch)
    assert _bind_names(dest) == 2
    recv = _receiver(receivers, capability=True)
    park = tmp_path / "park"
    park.mkdir()
    cfg = _flush_cfg(
        dest, recv.base_url, park_dir=str(park), enable_names=True, org_team_id=dest.team_id
    )
    proc = _spawn(REPO, cfg, tmp_path)
    try:
        _await(park / "parked")
        # The decision is still authorized; only the name is cut (durable, cross-process).
        assert V2Q.GuardV2Queue(dest.root).purge_team_names(ACCOUNT, ORG_A) == 2
        (park / "go").write_text("1")
        out = _collect(proc)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert out["sent_batches"] == 1 and "guard_dispatch_names_cut" in out["results"]
    assert len(recv.posts) == 1  # the named signature was NOT sent; its replacement was
    sent = recv.posts[0]["body"]["payload"]["decisions"]
    assert {d["record_id"] for d in sent} == {r["record_id"] for r in rows}
    assert "team_label" not in recv.posts[0]["raw"] and "team_grant" not in recv.posts[0]["raw"]
    assert ingest.validate_record("decisions", sent[0])


def test_barrier_inverse_race_reports_already_in_progress_and_never_retries_signed_bytes(
    tmp_path: Path, srv: _GuardV2Server, receivers: list[_Receiver], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _named_dest(tmp_path, srv, monkeypatch)  # named: the only gated class
    recv = _receiver(receivers, capability=True, mode="hold")
    proc = _spawn(REPO, _flush_cfg(dest, recv.base_url, enable_names=True), tmp_path)
    try:
        assert recv.arrived.wait(60), "the body never reached the receiver"
        # The gate is already released (body handed off); a response is still outstanding.
        holder = dispatch_gate.dispatch_in_progress(dest.root, ACCOUNT, ORG_A, dest.install_id)
        assert holder is None
        started = time.monotonic()
        dest.host.revoke(ORG_A)
        assert dest.host.live_consents() == []  # the local cut is committed before any HTTP
        stop_s = time.monotonic() - started
        recv.release.set()
        out = _collect(proc)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert len(recv.posts) == 1  # delivered once: not cancelled, not retried
    assert "guard_dispatch_already_in_progress" in out["results"]
    assert stop_s < 5  # Stop did not wait on the held response


# ---------------------------------------------------------------------------
# 6. Wire ladder: one fresh unnamed retry, no loop, no stale-capability naming
# ---------------------------------------------------------------------------


def test_named_wire_rejection_gets_exactly_one_fresh_unnamed_retry_and_never_loops(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _destination(tmp_path, srv, monkeypatch, org_owned=True)
    rows = [_dec("block", extra=_enriched("Alpha"))]
    _promote(dest, rows)
    _enable_names(monkeypatch)
    _bind_names(dest)
    client = _FakeClient(capability=True, reject_named=True)
    report = _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    assert len(client.ingests) == 2  # named (rejected) then ONE fresh unnamed; no third send
    first, second = (e["payload"] for e in client.ingests)
    assert ingest.carries_team_name(first) and not ingest.carries_team_name(second)
    assert first["decisions"][0]["record_id"] == second["decisions"][0]["record_id"]
    assert first["nonce"] != second["nonce"] and first["batch_id"] != second["batch_id"]
    assert report.sent_batches == 1


def test_new_client_against_a_legacy_server_never_attempts_a_name(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _destination(tmp_path, srv, monkeypatch, org_owned=True)
    _promote(dest, [_dec("block", extra=_enriched("Alpha"))])
    _enable_names(monkeypatch)
    _bind_names(dest)
    looked_up: list[str] = []
    monkeypatch.setattr(
        V2Q.GuardV2Queue, "team_names_for", lambda *a, **k: looked_up.append("x") or {}
    )
    client = _FakeClient(capability=False)  # no observability_enrichment_v1: legacy projection
    _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
    sent = client.ingests[0]["payload"]["decisions"][0]
    assert set(sent) == {"record_id", "schema", "day", "outcome", "rule_class", "tool_class"}
    assert looked_up == []  # an unnamed wire never even consults the sidecar


def test_a_stale_signature_is_replaced_not_sent_after_a_revision_or_scope_change(
    tmp_path: Path, srv: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = _named_dest(tmp_path, srv, monkeypatch)  # named: an unnamed send is never re-checked
    sent_revs: list[int] = []

    class Spy(_FakeClient):
        def guard_ingest(self, envelope: dict[str, Any]) -> dict[str, Any]:
            sent_revs.append(envelope["payload"]["collection_rev"])
            return super().guard_ingest(envelope)

    class Parked(WR.WorkV2Uploader):
        bumped = False

        def _before_dispatch(self) -> None:
            # A live consent change AFTER signing (once): the signed revision goes stale.
            if self.bumped:
                return
            self.bumped = True
            conn = sqlite3.connect(dest.root / "guard" / "consent.sqlite3")
            conn.execute("UPDATE consents SET collection_rev = collection_rev + 1")
            conn.execute("UPDATE prompts SET collection_rev = collection_rev + 1")
            conn.commit()
            conn.close()

    up = Parked(
        dest.root,
        transport_factory=lambda: (Spy(capability=True), ACCOUNT),
        key_store=FileKeyStore(dest.keys),
    )
    report = up.flush_destination(ACCOUNT, ORG_A, dest.install_id)
    assert "guard_dispatch_stale_signature" in report.results
    live = [c["collection_rev"] for c in dest.host.live_consents()]
    assert sent_revs and set(sent_revs) <= set(live)  # never the parked (old) revision


# ---------------------------------------------------------------------------
# 7. Measurements (printed as MEASURE lines for the PR evidence; bounds are generous)
# ---------------------------------------------------------------------------


def _stats(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "median_ms": round(statistics.median(values) * 1000, 2),
        "max_ms": round(max(values) * 1000, 2),
    }


@pytest.mark.parametrize("mode", ["stall", "slowdrip"])
def test_stop_latency_is_independent_of_a_stalled_or_slow_drip_receiver(
    tmp_path: Path,
    srv: _GuardV2Server,
    receivers: list[_Receiver],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    samples: list[float] = []
    gate_held: list[bool] = []
    for i in range(10):
        big = [_dec("block", extra=_enriched("Alpha")) for _ in range(500)]
        dest = _named_dest(tmp_path, srv, monkeypatch, big, name=f"cfg{i}")  # named: gated
        recv = _receiver(receivers, capability=True, mode=mode)
        proc = _spawn(REPO, _flush_cfg(dest, recv.base_url, enable_names=True), tmp_path)
        try:
            assert recv.arrived.wait(60)
            time.sleep(0.3)  # the sender is now blocked in (or past) its body write
            gate_held.append(
                dispatch_gate.dispatch_in_progress(dest.root, ACCOUNT, ORG_A, dest.install_id)
                is not None
            )
            started = time.monotonic()
            dest.host.revoke(ORG_A)
            samples.append(time.monotonic() - started)
            assert dest.host.live_consents() == []  # the local cut is committed before any HTTP
            assert proc.poll() is None or mode == "slowdrip"  # sender still stuck on the receiver
        finally:
            recv.release.set()
            proc.kill()
            proc.wait(timeout=15)
    print("MEASURE", json.dumps({"stop_latency": mode, **_stats(samples), "gate_held": gate_held}))
    assert max(samples) < 2.0  # Stop commits locally; it never waits on the receiver


def test_named_gate_hold_is_measured_and_split_into_recheck_and_handoff(
    tmp_path: Path, srv: _GuardV2Server, receivers: list[_Receiver], monkeypatch: pytest.MonkeyPatch
) -> None:
    """How long a NAMED sender holds the gate: acquire -> re-check -> connect -> body handed over.

    ``gate.released_at`` is stamped when the body is handed to the transport, NOT when the
    response arrives, so this is the interval a second sender has to outwait. The re-check
    under the gate re-proves every queued name, one ``team_binding`` store read per row, so it
    is timed apart. Measured, NOT bounded: the re-check dominates and grows with the number of
    rows and with machine load, so no ``GATE_WAIT_S`` is claimed to be justified here (see the
    PR's "Deferred to 3b"). Stop never takes this gate, so none of this delays a Stop's cut.
    """

    held: list[float] = []
    rechecked: list[float] = []
    real = dispatch_gate.acquire
    real_recheck = WR.WorkV2Uploader._recheck_cut

    @contextlib.contextmanager
    def timed(*a: Any, **k: Any) -> Iterator[Any]:
        t0 = time.time()  # the same wall clock the gate stamps released_at with
        with real(*a, **k) as gate:
            yield gate
            if gate.released_at is not None:
                held.append(gate.released_at - t0)

    def timed_recheck(self: WR.WorkV2Uploader, **kw: Any) -> Any:
        t0 = time.monotonic()
        try:
            return real_recheck(self, **kw)
        finally:
            rechecked.append(time.monotonic() - t0)

    monkeypatch.setattr(dispatch_gate, "acquire", timed)
    monkeypatch.setattr(WR.WorkV2Uploader, "_recheck_cut", timed_recheck)
    recv = _receiver(receivers, capability=True)
    from pydantic import SecretStr

    from local_operator.clients.radient import RadientClient

    for i in range(10):
        big = [_dec("block", extra=_enriched("Alpha")) for _ in range(500)]
        dest = _named_dest(tmp_path, srv, monkeypatch, big, name=f"h{i}")  # named: gated
        client = RadientClient(api_key=SecretStr("b"), base_url=recv.base_url)
        report = _uploader(dest, client).flush_destination(ACCOUNT, ORG_A, dest.install_id)
        assert report.sent_batches == 1
    print(
        "MEASURE",
        json.dumps(
            {
                "gate_hold_to_body_handoff": "500 named decisions",
                **_stats(held),
                "recheck_under_gate": _stats(rechecked),
            }
        ),
    )
    assert len(held) == len(rechecked) == 10
    assert all(h > 0 for h in held)  # every send released the gate at body handoff
