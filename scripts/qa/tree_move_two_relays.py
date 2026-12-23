#!/usr/bin/env python3
"""Real-path rig: ``lop sessions move`` carries a whole subagent TREE between two relays.

Usage (from the worktree root)::

    .venv/bin/python scripts/qa/tree_move_two_relays.py [--only move,fault,running,old]
                                                       [--keep-scratch] [--big-mb 50]

WHAT IT PROVES (``docs/design/mesh-session-mobility.md`` §11.3 rows 1 + 12, extended to
trees by ``local_operator/network/tree_move.py``). Two isolated devices A and B on one
host — two config roots, two HOMEs, two relays on unique loopback ports, both running
THIS worktree's ``lop`` — are paired through the real ``lop network init / invite /
join / confirm`` ceremony; B's row on A holds exactly :data:`NODE_RIGHTS`. Each
scenario seeds its OWN synthetic tree on A (so a scenario that goes wrong cannot poison the next):

* parent P + child ``big`` (≥50 MB scratchpad) + child ``lead`` with a NESTED
  grandchild ``nested`` + child ``plain`` (deliberately stopped: a stop receipt).

Scenarios:

``move``    forward move A → B: dry-run preview, the move, receipt; per-member
            ``sync.copy_content_digest`` on A before == on B after; A holds no member
            dir, B holds all of them under the same ids; on B the roster's
            ``session_dir`` points into B's store; hub list / peek (the real
            ``SubagentComms`` restore + peek code against B's roster) and hub resume
            (the desktop route ``POST …/children/{child}/messages {resume: true}``,
            which is ``admit_child_input(resume=True)`` → comms resume) on a settled child.
``fault``   the copy dies on the second child, after its bytes landed (shim below): the
            move fails, A's raw product digests are unchanged, B holds no member dir
            and no staging residue under ``network/staging``.
``running`` a child holds a LIVE transcript lease (a helper process calling
            ``session_lease.acquire_session_lease``): the move without ``--queue`` is
            refused with reason ``running``; nothing changes on either device.
``large``   67 small settled children, 65 in the roster (2 reachable only by a ledger
            receipt in the parent dir), moved for real; digests compared on both sides.
``role``    KNOWN-DEPENDENCY (reported, never sets the exit code): parent bound to a
            real team, children to a real role (``lop exec --team`` / ``--profile``);
            move, stop every session process, edit the role on A through the desktop
            profiles route, ``lop network definitions push``, then peek + resume a
            settled child on B.
``old``     B's relay restarted WITHOUT ``wire.SESSION_MOVE_TREE_V1`` in its link
            capabilities (a shim that edits ``wire.LINK_CAPABILITIES`` before the
            CLI runs — no product flag): refused ``destination_too_old`` before
            anything moves.

ASSUMPTIONS / HOOKS THIS RIG DEPENDS ON (name them in review if they change):

1. No fault switch ships in the product. ``fault`` starts B's relay through
   :func:`stage_fault_shim`, which wraps two module attributes the destination looks up
   at call time: ``tree_move.stage_members`` (to know a call is inside the tree
   staging) and ``sync.sync_from`` (the per-child copy it makes). If either is renamed or
   bound at import, the shim never fires and the scenario FAILS saying so.
2. ``lop sessions move --dry-run --json`` returns the preview; ``--yes --json`` the
   receipt (``ok``, ``code``, ``message``). The tree half is expected to add
   ``members`` / ``subagents_left`` (counts) to both; the rig prints them when present.
3. ``old`` must answer ``destination_too_old``; ``running`` answers ``busy`` or
   ``viewed_elsewhere`` (the parent's own codes) with the running child named in the text.
4. The capability is advertised in ``wire.LINK_CAPABILITIES``.
5. Settled children look like real ones: their lane receipt is WITHDRAWN on settle
   (``harness/subagent.py``), so only the stopped child carries a ledger receipt; the
   tree is discoverable through the parent's roster (absolute ``session_dir``), and
   every child has ``origin.json`` = ``subagent`` with ``parent=<launcher id>``.

ISOLATION (AGENTS.md "Isolating a run"). This orchestrator never imports
``local_operator``: every product call is a subprocess with ``env`` built from scratch
(HOME, LOCAL_OPERATOR_CONFIG_DIR, cwd all under :func:`rig_root`; no
``LOP_*`` / ``CMUX_*`` inherited). Every long-lived child starts its own process group;
teardown kills each group by exact pgid and then sweeps any process carrying this run's
unguessable owner stamp (``/proc/<pid>/environ``), so a runtime a resume spawned dies too.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from smoke_team_session_upgrade import OWNER_ENV, reap_owned  # noqa: E402
from smoke_wheel import _free_loopback_port, _reap, _tail  # noqa: E402

PYTHON = REPO / ".venv" / "bin" / "python"
LOP = REPO / ".venv" / "bin" / "lop"
TIMEOUT = 120
TREE_CAP = "session-move-tree-v1"  # == wire.SESSION_MOVE_TREE_V1 / tree_move.TREE_MOVE_CAPABILITY


class RigError(Exception):
    pass


def require(cond: Any, detail: str) -> None:
    if not cond:
        raise RigError(detail)


def until(label: str, check: Callable[[], Any], timeout: float = TIMEOUT) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.2)
    raise RigError(f"{label} did not settle within {timeout:.0f}s")


def banner(text: str) -> None:
    print(f"\n=== {text}", flush=True)


# ----------------------------------------------------------------------------- device


#: Printed by the fault shim into B's relay log; the scenario reads them back.
FAULT_ARMED = "RIG-FAULT armed"
FAULT_FIRED = "RIG-FAULT fired"


def stage_fault_shim(after: int) -> str:
    """Python run in B's relay before the CLI: the copy of child ``after`` + 1 fails.

    The failing child is REALLY copied first, then the copy raises, so staging holds
    the parent, ``after`` finished children and one more: the most residue a mid-tree
    failure can leave. The parent's own ``sync_from`` runs outside ``stage_members``
    and is never touched; the scope is per thread because each move runs on its own.
    """
    return f"""
import sys, threading
from local_operator.network import sync as _sync, tree_move as _tree
_scope = threading.local()
_real_stage, _real_copy = _tree.stage_members, _sync.sync_from
def _stage(*args, **kwargs):
    _scope.copied = 0
    try:
        return _real_stage(*args, **kwargs)
    finally:
        _scope.copied = None
def _copy(*args, **kwargs):
    result = _real_copy(*args, **kwargs)
    copied = getattr(_scope, "copied", None)
    if copied is None:
        return result
    if copied >= {after}:
        names = sorted(p.name for p in kwargs["into"].parent.iterdir())
        print("{FAULT_FIRED} staging=" + ",".join(names), file=sys.stderr, flush=True)
        raise OSError("rig: injected copy failure after {after} children")
    _scope.copied = copied + 1
    return result
_tree.stage_members, _sync.sync_from = _stage, _copy
print("{FAULT_ARMED}", file=sys.stderr, flush=True)
"""


#: An "old destination" without an old wheel: drop the capability from the tuple the
#: handshake reads (relay.py reads ``wire.LINK_CAPABILITIES`` per handshake).
OLD_DESTINATION_SHIM = f"""
import local_operator.network.wire as _wire
_wire.LINK_CAPABILITIES = tuple(c for c in _wire.LINK_CAPABILITIES if c != {TREE_CAP!r})
"""

#: The real CLI entry point, run in the interpreter a shim has just patched.
RELAY_MAIN = """
import sys
from local_operator.cli import main
sys.argv = ["lop", "network", "serve", "--no-launchd"]
sys.exit(main())
"""


class Device:
    """One isolated install: its own HOME, config root, relay port and owner stamp."""

    def __init__(self, scratch: Path, name: str, owner: str) -> None:
        self.name = name
        self.root = scratch / name
        self.home = self.root / "home"
        self.config = self.root / "config"
        self.home.mkdir(parents=True)
        self.config.mkdir(parents=True)
        self.relay_port = _free_loopback_port()
        self.relay_proc: subprocess.Popen[bytes] | None = None
        self.device_id = ""
        # Built from nothing, never from os.environ: an agent shell exports the
        # operator's LOCAL_OPERATOR_CONFIG_DIR and LOP_*/CMUX_* that steer a child.
        self.env = {
            "PATH": f"{REPO / '.venv' / 'bin'}:{os.defpath}",
            "HOME": str(self.home),
            "LOCAL_OPERATOR_CONFIG_DIR": str(self.config),
            "LOCAL_OPERATOR_NO_NOTIFICATIONS": "1",
            "TERM": "xterm-256color",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            OWNER_ENV: owner,
        }
        config_yml = self.config / "config.yml"
        config_yml.write_text(
            "values:\n  hosting: test\n  model_name: mock-model\n"
            f"  network:\n    listen_address: 127.0.0.1\n    port: {self.relay_port}\n",
            encoding="utf-8",
        )
        # Printed so a reader can confirm no fixture touched the live config.
        print(f"[{name}] config={config_yml} relay=127.0.0.1:{self.relay_port}")

    @property
    def sessions(self) -> Path:
        return self.config / "sessions"

    def run(
        self, *argv: str, extra_env: dict[str, str] | None = None, stdin: str = "", ok: bool = True
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            list(argv),
            env={**self.env, **(extra_env or {})},
            cwd=self.root,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
        if ok:
            require(
                result.returncode == 0,
                f"[{self.name}] {' '.join(argv[1:4])}: exit {result.returncode}\n"
                f"{_tail(result.stdout)}\n{_tail(result.stderr)}",
            )
        return result

    def lop(self, *args: str, **kw: Any) -> subprocess.CompletedProcess[str]:
        return self.run(str(LOP), *args, **kw)

    def py(self, code: str, *args: str, **kw: Any) -> Any:
        """Run a product snippet under THIS device's isolation; it prints one JSON line."""
        out = self.run(str(PYTHON), "-c", textwrap.dedent(code), *args, **kw).stdout
        return json.loads(out.strip().splitlines()[-1])

    def spawn(self, label: str, argv: list[str], extra_env: dict[str, str] | None = None):
        log = (self.root / f"{label}.log").open("ab")
        proc = subprocess.Popen(
            argv,
            env={**self.env, **(extra_env or {})},
            cwd=self.root,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own group: reaped by exact pgid
        )
        print(f"[{self.name}] started {label} pgid={proc.pid}")
        return proc

    # -- relay
    def start_relay(self, shim: str = "") -> None:
        """(Re)start this device's relay; ``shim`` patches its process before the CLI runs."""
        self.stop_relay()
        if shim:
            argv = [str(PYTHON), "-c", shim + RELAY_MAIN]
        else:
            argv = [str(LOP), "network", "serve", "--no-launchd"]
        self.relay_proc = self.spawn("relay", argv)

        def answering() -> bool:
            require(
                self.relay_proc is not None and self.relay_proc.poll() is None,
                f"[{self.name}] relay exited",
            )
            status = self.lop("network", "status", "--json", ok=False)
            try:
                return bool(json.loads(status.stdout).get("relay_answering"))
            except json.JSONDecodeError:
                return False

        until(f"{self.name} relay", answering)

    def stop_relay(self) -> None:
        if self.relay_proc is not None:
            _reap(self.relay_proc)
            self.relay_proc = None


# ----------------------------------------------------------------------------- pairing


#: The rights a real node holds on the source (manager brief, 2026-12-23).
NODE_RIGHTS = ("broker_credential", "list", "move", "prompt", "steer", "view")


def pair(a: Device, b: Device) -> str:
    """Real ceremony: init on A, invite, automated join on B, A confirms the code."""
    net = json.loads(a.lop("network", "init", "treelab", "--no-start", "--json").stdout)
    a.device_id = net["device_id"]
    network_id = str(net.get("network_id") or net.get("network") or "treelab")
    a.start_relay()
    # ``drive`` like a real node; its row on A is then narrowed/widened to exactly
    # NODE_RIGHTS below. (A forward move needs no right on B, so B grants nothing.)
    invite = json.loads(
        a.lop("network", "invite", "--role", "drive", "--no-credential-offers", "--json").stdout
    )
    join = b.spawn(
        "join",
        [
            str(LOP),
            "network",
            "join",
            f"@{invite['path']}",
            "--host",
            f"127.0.0.1:{a.relay_port}",
            "--automated",
            "--name",
            "device-b",
            "--json",
        ],
    )
    try:

        def pending() -> Any:
            require(join.poll() is None, f"join exited early: {join.returncode}")
            rows = json.loads(a.lop("network", "confirm", "--list", "--json").stdout)["pending"]
            return next((r for r in rows if r["invite_id"] == invite["invite_id"]), None)

        row = until("pairing comparison", pending)
        require(row["transcribed"] == row["sas"], "devices derived different codes")
        a.lop(
            "network",
            "confirm",
            invite["invite_id"],
            "--sas-stdin",
            "--json",
            extra_env={"LOP_NETWORK_TEST_MODE": "1"},
            stdin="yes\n",
        )
        require(join.wait(timeout=TIMEOUT) == 0, "join did not complete")
    finally:
        _reap(join)
    b.device_id = json.loads(b.lop("network", "identity", "show", "--json").stdout)["device_id"]
    b.start_relay()
    # Every pull frame is authorised on the SOURCE against the destination's member
    # row, so B's row on A is set to EXACTLY the rights a real node holds there. If
    # the tree move needs anything else, the move refuses and that is a finding.
    row = json.loads(
        a.lop("network", "member", "grant", network_id, b.device_id, *NODE_RIGHTS, "--json").stdout
    )
    extra = sorted(set(row.get("capabilities") or []) - set(NODE_RIGHTS))
    if extra:
        row = json.loads(
            a.lop("network", "member", "revoke", network_id, b.device_id, *extra, "--json").stdout
        )
    held = sorted(row.get("capabilities") or [])
    require(held == sorted(NODE_RIGHTS), f"B's row on A is {held}, wanted {sorted(NODE_RIGHTS)}")
    print(f"B's rights on A: {held} (revoked from drive: {extra})")

    def linked() -> bool:
        peers = a.lop("network", "peers", "--json", ok=False).stdout
        return b.device_id in peers

    until("A sees B as a peer", linked)
    print(f"MESH paired: A={a.device_id} B={b.device_id} network={network_id}")
    return network_id


# ----------------------------------------------------------------------------- seeding


def exec_session(dev: Device, prompt: str, *flags: str) -> str:
    """A REAL session (mock provider): real transcript, title, cwd sidecars."""
    out = dev.lop("exec", "--json", *flags, prompt).stdout
    for line in reversed(out.strip().splitlines()):
        with contextlib.suppress(json.JSONDecodeError):
            sid = json.loads(line).get("session_id")
            if sid:
                return str(sid)
    raise RigError(f"no session id in lop exec output: {_tail(out)}")


SEED = r"""
import json, os, sys, time
from pathlib import Path
from local_operator.harness.comms import SubagentComms
from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
from local_operator.session import subagent_ledger as ledger
from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR, read_roster_sidecar
from local_operator.session.session import (
    _compact_subagent_record,
    _write_roster_sidecar_if_changed,
)
from tests.unit.harness.test_comms import FakeChild, FakeJobs, FakeParent

spec = json.loads(sys.argv[1])
sessions = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"]) / "sessions"
parent = spec["parent"]
jobs = FakeJobs()
comms = SubagentComms(FakeParent(jobs))
import shutil
for child in spec["children"]:
    cdir = sessions / child["id"]
    if child.get("clone_from"):
        # Cheap synthetic child for the LARGE tree: a real exec session's bytes under
        # a fresh id (locks and run-scoped sidecars are not copied).
        shutil.copytree(sessions / child["clone_from"], cdir,
                        ignore=shutil.ignore_patterns(".*", "tail-anchor.v1.json"))
    # The launcher's own writer and shape (harness/subagent.py).
    mark_session_origin(cdir, ORIGIN_SUBAGENT, label=child["label"], agent=child["role"],
                        parent=child["launched_by"])
    if child["big_mb"]:
        pad = cdir / "scratchpad"; pad.mkdir(exist_ok=True)
        with open(pad / "dataset.bin", "wb") as fh:
            for _ in range(child["big_mb"]):
                fh.write(os.urandom(1024 * 1024))
        (pad / "notes.md").write_text("findings\n", encoding="utf-8")
    jid = child["job_id"]
    if not child.get("in_roster", True):
        # A child the roster never listed: only its own marker (``origin.json``) proves it
        # belongs here (``tree_move.read_tree``), so it moves and is counted as unlisted.
        ledger.write_stop_receipt(sessions / parent, ledger.build_stop_payload(
            job_id=jid, label=child["label"], child_session_id=child["id"],
            parent_session_id=parent, deliberate=True, actor="parent",
            mechanism="hub-cancel", reason="receipt-only child"))
        continue
    jobs.add(jid, status="running")
    comms.record_launch(jid, child["label"], prompt=f"Do the {child['label']} work.",
                        launch_message_id=f"subagent-launch:{jid}",
                        **({"parent_job_id": child["parent_job"]} if child["parent_job"] else {}))
    comms.attach(jid, FakeChild(), cdir)
    comms.record_outcome(jid, child["outcome"])
    comms.detach(jid)
    jobs.jobs[jid].status = child["outcome"]
    if child["outcome"] == "cancelled":
        # A deliberate stop leaves its receipt in the CHILD dir naming the child.
        ledger.write_stop_receipt(cdir, ledger.build_stop_payload(
            job_id=jid, label=child["label"], child_session_id=child["id"],
            parent_session_id=child["launched_by"], deliberate=True, actor="parent",
            mechanism="hub-cancel", reason="no longer needed"))
records = [_compact_subagent_record(r) for r in comms.snapshot()]
payload = {"version": 1, "generation": 1, "jobs": [], "records": records, "accounting": []}
path = sessions / parent / SUBAGENT_ROSTER_SIDECAR
_write_roster_sidecar_if_changed(path, payload, None)
back = read_roster_sidecar(path)
expected = sum(1 for c in spec["children"] if c.get("in_roster", True))
assert back and len(back["records"]) == expected, (len(back["records"]), expected)
print(json.dumps({"roster": str(path), "records": len(back["records"])}))
"""


def seed_tree(dev: Device, tag: str, big_mb: int) -> dict[str, Any]:
    parent = exec_session(dev, f"[{tag}] parent: coordinate the work")
    ids = {k: exec_session(dev, f"[{tag}] {k} child") for k in ("big", "lead", "nested", "plain")}
    jobs = {k: f"job-{tag}-{k}" for k in ids}
    children = [
        {
            "key": "big",
            "label": "big-scratch",
            "role": "scout",
            "outcome": "completed",
            "big_mb": big_mb,
            "launched_by": parent,
            "parent_job": None,
        },
        {
            "key": "lead",
            "label": "pod-lead",
            "role": "manager",
            "outcome": "completed",
            "big_mb": 0,
            "launched_by": parent,
            "parent_job": None,
        },
        # NESTED: launched BY the lead (origin parent = lead's session; parent_job_id
        # = lead's job) but recorded in the top-level comms roster, as real pods are.
        {
            "key": "nested",
            "label": "nested-coder",
            "role": "coder",
            "outcome": "completed",
            "big_mb": 0,
            "launched_by": ids["lead"],
            "parent_job": jobs["lead"],
        },
        {
            "key": "plain",
            "label": "plain-reviewer",
            "role": "reviewer",
            "outcome": "cancelled",
            "big_mb": 0,
            "launched_by": parent,
            "parent_job": None,
        },
    ]
    for c in children:
        c["id"] = ids[c["key"]]
        c["job_id"] = jobs[c["key"]]
    seeded = dev.py(
        SEED,
        json.dumps({"parent": parent, "children": children}),
        extra_env={"PYTHONPATH": str(REPO)},
    )
    tree = {
        "parent": parent,
        "children": {c["key"]: c for c in children},
        "members": [parent] + [ids[k] for k in ("big", "lead", "plain", "nested")],
    }
    print(
        f"[{dev.name}] seeded tree {tag}: parent={parent} "
        + " ".join(f"{k}={v}" for k, v in ids.items())
        + f" roster_records={seeded['records']}"
    )
    return tree


def seed_large_tree(dev: Device, tag: str, n_children: int, n_roster: int) -> dict[str, Any]:
    """A WIDE tree: ``n_children`` small settled children, ``n_roster`` in the roster.

    Sized from the manager brief (a real parent with 65 roster records and 67
    children). The two beyond the roster are reachable only by a ledger receipt in the
    parent's directory, so both halves of member enumeration are exercised at scale.
    """
    parent = exec_session(dev, f"[{tag}] parent: coordinate a wide fan-out")
    template = exec_session(dev, f"[{tag}] child template")
    ids = [template] + [secrets.token_hex(6) for _ in range(n_children - 1)]
    children = [
        {
            "key": f"c{i:02d}",
            "label": f"worker-{i:02d}",
            "role": "coder",
            "outcome": "completed",
            "big_mb": 0,
            "launched_by": parent,
            "parent_job": None,
            "id": sid,
            "job_id": f"job-{tag}-{i:02d}",
            "clone_from": template if i else "",
            "in_roster": i < n_roster,
        }
        for i, sid in enumerate(ids)
    ]
    seeded = dev.py(
        SEED,
        json.dumps({"parent": parent, "children": children}),
        extra_env={"PYTHONPATH": str(REPO)},
    )
    print(
        f"[{dev.name}] seeded wide tree {tag}: parent={parent} children={len(children)} "
        f"roster_records={seeded['records']}"
    )
    return {
        "parent": parent,
        "children": {c["key"]: c for c in children},
        "members": [parent] + ids,
    }


# ----------------------------------------------------------------------------- reads


DIGESTS = r"""
import json, os, shutil, sys, tempfile
from pathlib import Path
from local_operator.network import sync
root = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
adopted = set(json.loads(sys.argv[2]))
out = {}
for sid in json.loads(sys.argv[1]):
    d = root / "sessions" / sid
    if not d.is_dir():
        out[sid] = None; continue
    size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    raw = sync.copy_content_digest(d, sid, root / "attachments")
    # Same digest over a hard-linked view minus the names an ARRIVAL legitimately
    # rewrites (see ARRIVAL_REWRITTEN), so "the bytes that travelled" compare equal.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        view = Path(tmp) / sid
        shutil.copytree(d, view, copy_function=os.link,
                        ignore=lambda _dir, names: [n for n in names if n in adopted])
        cmp = sync.copy_content_digest(view, sid, root / "attachments")
    out[sid] = {"digest": cmp, "raw": raw, "bytes": size}
print(json.dumps(out))
"""

#: Names a move's ARRIVAL rewrites on the destination by design, left out when A-before
#: is compared with B-after: ``cwd.json`` is remapped or blanked for this home
#: (``network/carry.py`` ``contained_cwd``) and ``attachment.json`` gains the skill
#: manifest pin (``mobility.py`` ``record_session_skill_manifest``). MEASURED on this rig
#: (2026-12-23, parent move at 3e837543fa, per-file diff of A's pre-move copy vs B):
#: every other copy-set entry was byte-equal. Never excused when A is compared with
#: itself (see ``digest_table``).
ARRIVAL_REWRITTEN = ("cwd.json", "attachment.json")


def digests(dev: Device, members: list[str]) -> dict[str, Any]:
    return dev.py(DIGESTS, json.dumps(members), json.dumps(ARRIVAL_REWRITTEN))


def digest_table(
    tree: dict[str, Any], before: dict[str, Any], after: dict[str, Any], after_label: str
) -> bool:
    names = {tree["parent"]: "parent"} | {c["id"]: k for k, c in tree["children"].items()}
    print(
        f"  {'member':<8} {'session':<14} {'MB':>6}  {'A before':<18} "
        f"{after_label + ' after':<18} eq"
    )
    # ARRIVAL_REWRITTEN is excused only for a member that ARRIVED. A compared with itself
    # uses the raw product digest, or a source edit to those files would pass unseen.
    key = "digest" if after_label == "B" else "raw"
    good = True
    for sid in tree["members"]:
        b, a = before.get(sid), after.get(sid)
        eq = bool(b and a and b[key] == a[key])
        good &= eq
        verdict = ("OK" if eq else "DIFF") if after else ""
        mb = f"{(b or a or {}).get('bytes', 0) / 1e6:.1f}"
        print(
            f"  {names[sid]:<8} {sid:<14} {mb:>6}  {(b or {}).get(key, '-')[:16]:<18} "
            f"{(a or {}).get(key, '-')[:16]:<18} {verdict}"
        )
    return good


def staging_residue(dev: Device) -> list[str]:
    staging = dev.config / "network" / "staging"
    return sorted(p.name for p in staging.iterdir()) if staging.is_dir() else []


def present(dev: Device, members: list[str]) -> list[str]:
    return [sid for sid in members if (dev.sessions / sid).is_dir()]


def move(a: Device, b: Device, parent: str, *flags: str) -> dict[str, Any]:
    """One ``lop sessions move`` on A; a real move binds the preview's consent digest.

    The CLI refuses ``working_set_unconfirmed`` until the plan the user saw is
    confirmed, even for 0 worktrees (measured on this rig), so a committing call
    first runs the dry run and passes its ``working_set.scope_digest`` back through
    ``--confirm-working-set`` — the documented two-step a user follows.
    """
    flags = tuple(flags)
    if "--dry-run" not in flags:
        preview = _move_once(a, b, parent, ("--dry-run",))
        block = preview.get("working_set")
        digest = str(block.get("scope_digest") or "") if isinstance(block, dict) else ""
        flags = tuple(f for f in flags if f != "--yes")
        flags += ("--confirm-working-set", digest) if digest else ("--without-working-set",)
    return _move_once(a, b, parent, flags)


def _move_once(a: Device, b: Device, parent: str, flags: tuple[str, ...]) -> dict[str, Any]:
    result = a.lop("sessions", "move", parent, "--to", b.device_id, "--json", *flags, ok=False)
    try:
        body = json.loads(result.stdout)
    except json.JSONDecodeError:
        body = {"ok": False, "code": "unparsed", "stdout": _tail(result.stdout)}
    body["_exit"] = result.returncode
    body["_stderr"] = _tail(result.stderr)
    return body


def summarize(label: str, body: dict[str, Any]) -> None:
    keys = ("ok", "code", "message", "phase_reached", "changed", "_exit")
    print(f"  {label}: " + json.dumps({k: body.get(k) for k in keys if k in body}))
    print(f"    keys: {sorted(k for k in body if not k.startswith('_'))}")
    block = body.get("working_set")
    if isinstance(block, dict):
        brief = {k: block.get(k) for k in ("scope_digest", "carries_files") if k in block}
        print(f"    working_set: {json.dumps(brief)}")
    if "subagents" in body:
        print(f"    subagents: {json.dumps(body['subagents'])[:600]}")
    notice = (body.get("carry") or {}).get("subagents_notice")
    if notice:
        print(f"    subagents_notice: {notice[:600]}")
    if not body.get("ok") and body.get("_stderr"):
        print(f"    stderr: {body['_stderr'][:600]}")


# ----------------------------------------------------------------------------- hub on B


HUB_READ = r"""
import asyncio, json, os, sys
from pathlib import Path
from local_operator.harness.comms import SubagentComms
from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR, read_roster_sidecar
from tests.unit.harness.test_comms import FakeJobs, FakeParent
root = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
parent, peek_job = sys.argv[1], sys.argv[2]
roster = read_roster_sidecar(root / "sessions" / parent / SUBAGENT_ROSTER_SIDECAR) or {}
# The SAME restore a resumed parent runs (Session._load_subagent_roster -> comms.restore),
# so session_dir is used verbatim exactly as hub list/peek/resume will use it.
comms = SubagentComms(FakeParent(FakeJobs()))
comms.restore(list(roster.get("records") or []))
rows = [{"job_id": r.job_id, "label": r.label, "status": r.status, "resumable": r.resumable,
         "session_id": r.session_id} for r in comms.roster()]
window = asyncio.run(comms.peek(peek_job))
print(json.dumps({
    "session_dirs": [r.get("session_dir") for r in roster.get("records") or []],
    "list": rows,
    "peek": {"error": window.error, "status": window.status, "total": window.total,
             "steps": [s.heading for s in window.steps][:6]},
}))
"""


def hub_on(dev: Device, tree: dict[str, Any], child_key: str) -> dict[str, Any]:
    child = tree["children"][child_key]
    return dev.py(HUB_READ, tree["parent"], child["job_id"], extra_env={"PYTHONPATH": str(REPO)})


@contextlib.contextmanager
def desktop_server(dev: Device) -> Iterator[tuple[int, str]]:
    port, token = _free_loopback_port(), secrets.token_urlsafe(32)
    proc = dev.spawn(
        "serve",
        [str(LOP), "serve", "--host", "127.0.0.1", "--port", str(port)],
        {"LOCAL_OPERATOR_DESKTOP_TOKEN": token},
    )
    try:

        def healthy() -> bool:
            require(proc.poll() is None, "lop serve exited")
            with contextlib.suppress(urllib.error.URLError, OSError):
                return http(port, token, "/health")[0] == 200
            return False

        until("lop serve health", healthy)
        yield port, token
    finally:
        _reap(proc)


def http(
    port: int, token: str, path: str, body: Any = None, method: str | None = None
) -> tuple[int, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        resp = opener.open(req, timeout=TIMEOUT)
    except urllib.error.HTTPError as err:
        resp = err
    with resp:
        return resp.code, json.load(resp)


def hub_resume_on(dev: Device, tree: dict[str, Any], child_key: str) -> dict[str, Any]:
    """``hub resume`` as the desktop user does it: message a settled child with resume.

    The two child routes take DIFFERENT ids: ``/messages`` hands its id to
    ``admit_child_input``, which looks up a roster JOB id (a session id answers 404
    ``unknown_job``), while ``/transcript`` contains a SESSION directory.
    """
    child = tree["children"][child_key]
    text = f"rig follow-up {uuid4().hex[:8]}"
    transcript = dev.sessions / child["id"] / "transcript.jsonl"
    before = transcript.stat().st_size
    with desktop_server(dev) as (port, token):
        status, body = http(
            port,
            token,
            f"/v1/desktop/sessions/{tree['parent']}/children/{child['job_id']}/messages",
            {"request_id": str(uuid4()), "text": text, "resume": True},
        )
        print(
            f"  hub resume (desktop child message, resume=true): HTTP {status} "
            f"{json.dumps(body)[:400]}"
        )
        detail = (body.get("detail") if isinstance(body, dict) else None) or {}
        code = detail.get("code") if isinstance(detail, dict) else detail
        log = (dev.root / "serve.log").read_text(errors="replace").splitlines()
        cause = next((ln for ln in reversed(log) if "engage failed" in ln), "")
        require(status == 200, f"resume refused: HTTP {status} {code} {cause[cause.find(': ') :]}")
        until(
            "resumed child wrote the follow-up",
            lambda: (
                text in transcript.read_text(encoding="utf-8", errors="replace")[before:]
                if transcript.stat().st_size > before
                else False
            ),
        )
        status, page = http(
            port,
            token,
            f"/v1/desktop/sessions/{tree['parent']}/children/" f"{child['id']}/transcript?limit=5",
        )
        result = (page.get("result") if isinstance(page, dict) else None) or {}
        rows = result.get("entries") or []
        print(
            f"  hub peek (desktop child transcript): HTTP {status} "
            f"state={result.get('state')} entries={len(rows)}"
        )
        require(status == 200 and rows, f"child transcript unreadable: HTTP {status}")
    return {"status": status}


# ----------------------------------------------------------------------------- scenarios


def snapshot_members(dev: Device, members: list[str]) -> Path:
    """Copy each member as it stands right before the move, for diagnosing a DIFF.

    Files are COPIED (a transcript is appended in place, so a hard link would follow
    the source's later writes); only files over 1 MB (the seeded scratchpad blob,
    written once) are hard-linked to keep the 50 MB child cheap.
    """
    target = dev.root / "pre-move"

    def copy(src: str, dst: str) -> object:
        if os.path.getsize(src) > 1_000_000:
            return os.link(src, dst)
        return shutil.copy2(src, dst)

    for sid in members:
        source = dev.sessions / sid
        if source.is_dir():
            shutil.copytree(source, target / sid, copy_function=copy, dirs_exist_ok=True)
    return target


def explain_diff(snapshot: Path, dev: Device, members: list[str]) -> None:
    """Name the files that differ between A's pre-move copy and the destination."""
    import hashlib

    def files(root: Path) -> dict[str, str]:
        if not root.is_dir():
            return {}
        return {
            str(q.relative_to(root)): hashlib.sha256(q.read_bytes()).hexdigest()[:12]
            for q in root.rglob("*")
            if q.is_file()
        }

    for sid in members:
        before, after = files(snapshot / sid), files(dev.sessions / sid)
        if not after:
            continue
        changed = sorted(n for n in before.keys() & after.keys() if before[n] != after[n])
        print(
            f"    {sid}: changed={changed} only_on_A={sorted(before.keys() - after.keys())} "
            f"only_on_{dev.name}={sorted(after.keys() - before.keys())}"
        )


def scenario_move(a: Device, b: Device, args: argparse.Namespace) -> None:
    tree = seed_tree(a, "mv", args.big_mb)
    before = digests(a, tree["members"])
    print("  digests on A BEFORE:")
    digest_table(tree, before, {}, "B")
    hub_a = hub_on(a, tree, "nested")
    print(f"  baseline hub list on A: {len(hub_a['list'])} rows; peek nested: {hub_a['peek']}")
    require(
        len(hub_a["list"]) == 4 and not hub_a["peek"]["error"],
        "seeded tree does not restore through comms on A (rig bug)",
    )

    preview = move(a, b, tree["parent"], "--dry-run")
    summarize("preview (--dry-run)", preview)
    require(preview.get("ok"), f"preview refused: {preview.get('code')}: {preview.get('message')}")

    snapshot = snapshot_members(a, tree["members"])
    receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
    summarize("receipt", receipt)
    require(receipt.get("ok"), f"MOVE FAILED: {receipt.get('code')}: {receipt.get('message')}")

    after = digests(b, tree["members"])
    print("  digests A before vs B after:")
    same = digest_table(tree, before, after, "B")
    if not same:
        explain_diff(snapshot, b, tree["members"])
    left_on_a = present(a, tree["members"])
    missing_on_b = [s for s in tree["members"] if s not in present(b, tree["members"])]
    require(not left_on_a, f"A still holds member dirs: {left_on_a}")
    require(not missing_on_b, f"B lacks member dirs: {missing_on_b}")
    require(same, "member digests differ between A before and B after")
    require(not staging_residue(b), f"B staging residue: {staging_residue(b)}")
    origin = json.loads((b.sessions / tree["children"]["nested"]["id"] / "origin.json").read_text())
    require(origin.get("origin") == "subagent", f"child origin rewritten: {origin}")

    hub_b = hub_on(b, tree, "nested")
    print(f"  hub list on B: {json.dumps(hub_b['list'])}")
    print(f"  hub peek on B (nested): {hub_b['peek']}")
    bad_dirs = [d for d in hub_b["session_dirs"] if not str(d).startswith(str(b.sessions))]
    require(not bad_dirs, f"roster session_dir not rewritten to B's store: {bad_dirs}")
    require(
        len(hub_b["list"]) == 4 and all(r["resumable"] for r in hub_b["list"]),
        "hub list on B lost children or marks them unresumable",
    )
    require(not hub_b["peek"]["error"], f"hub peek on B failed: {hub_b['peek']['error']}")
    hub_resume_on(b, tree, "nested")


def scenario_large(a: Device, b: Device, args: argparse.Namespace) -> None:
    tree = seed_large_tree(a, "lg", n_children=67, n_roster=65)
    before = digests(a, tree["members"])
    receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
    summarize("receipt (67 children, 65 roster records)", receipt)
    require(receipt.get("ok"), f"MOVE FAILED: {receipt.get('code')}: {receipt.get('message')}")
    after = digests(b, tree["members"])
    rows = [
        s
        for s in tree["members"]
        if (before.get(s) or {}).get("digest") != (after.get(s) or {}).get("digest")
    ]
    total = len(tree["members"])
    print(f"  digests compared on both sides: {total - len(rows)}/{total} equal")
    left_on_a = present(a, tree["members"])
    require(not left_on_a, f"A still holds {len(left_on_a)} member dirs, e.g. {left_on_a[:3]}")
    require(not rows, f"{len(rows)} member digests differ, e.g. {rows[:3]}")
    require(not staging_residue(b), f"B staging residue: {staging_residue(b)}")


def scenario_fault(a: Device, b: Device, args: argparse.Namespace) -> None:
    tree = seed_tree(a, "ft", args.big_mb)
    before = digests(a, tree["members"])
    b.start_relay(stage_fault_shim(after=1))
    try:
        receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
        summarize("receipt (fault after 1 staged child)", receipt)
    finally:
        b.start_relay()
    require(not receipt.get("ok"), "move succeeded although the destination fault was armed")
    # A refusal before staging (consent, busy, capability) would leave A and B
    # untouched too and pass every check below vacuously: prove the fault FIRED, and
    # that it fired with a half-staged tree on B's disk.
    relay_log = (b.root / "relay.log").read_text(errors="replace")
    require(FAULT_ARMED in relay_log, "the fault shim never loaded in B's relay")
    fired = [line for line in relay_log.splitlines() if FAULT_FIRED in line]
    require(fired, f"the armed fault never fired (receipt code {receipt.get('code')!r})")
    print(f"  {fired[-1]}")
    staged = [c["id"] for c in tree["children"].values() if c["id"] in fired[-1]]
    require(len(staged) == 2, f"fault fired with {len(staged)} children staged, wanted 2")
    after = digests(a, tree["members"])
    require(digest_table(tree, before, after, "A"), "A changed after a failed tree move")
    require(not present(b, tree["members"]), f"B holds member dirs: {present(b, tree['members'])}")
    require(not staging_residue(b), f"B staging residue: {staging_residue(b)}")


LEASE_HOLDER = r"""
import os, sys, time
from pathlib import Path
from local_operator.session_lease import acquire_session_lease
root = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
lease = acquire_session_lease(root / "sessions" / sys.argv[1])
print("held", flush=True)
time.sleep(3600)
"""


def scenario_running(a: Device, b: Device, args: argparse.Namespace) -> None:
    tree = seed_tree(a, "rn", 1)
    child = tree["children"]["lead"]["id"]
    holder = a.spawn("lease-holder", [str(PYTHON), "-c", LEASE_HOLDER, child])
    try:
        until("child lease held", lambda: "held" in (a.root / "lease-holder.log").read_text())
        before = digests(a, tree["members"])
        receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
        summarize("receipt (child lease held, no --queue)", receipt)
        require(not receipt.get("ok"), "move succeeded while a child held its lease")
        # The product reports ``tree_move.REASON_RUNNING`` with the parent's own busy
        # codes: ``busy`` for a published runtime, ``viewed_elsewhere`` for a lease
        # holder with no runtime record, which is what this helper process is.
        code, said = receipt.get("code"), str(receipt.get("message"))
        require(code in ("busy", "viewed_elsewhere"), f"unexpected refusal code {code!r}")
        require(
            child in said and "could not be paused" in said,
            f"refusal does not name the child: {said}",
        )
        require(digest_table(tree, before, digests(a, tree["members"]), "A"), "A changed")
        require(not present(b, tree["members"]), "B gained member dirs")
    finally:
        _reap(holder)


def scenario_old(a: Device, b: Device, args: argparse.Namespace) -> None:
    tree = seed_tree(a, "od", 1)
    before = digests(a, tree["members"])
    b.start_relay(OLD_DESTINATION_SHIM)
    try:
        # Reconnect so A's link records the narrowed capability set.
        time.sleep(2)
        receipt = move(a, b, tree["parent"], "--yes", "--no-engage-on-arrival")
        summarize("receipt (destination without session-move-tree-v1)", receipt)
    finally:
        b.start_relay()
    require(not receipt.get("ok"), "move proceeded to a destination lacking the capability")
    require(
        receipt.get("code") == "destination_too_old", "refusal does not name destination_too_old"
    )
    require(digest_table(tree, before, digests(a, tree["members"]), "A"), "A changed")
    require(not present(b, tree["members"]), "B gained member dirs")


def rig_root() -> Path:
    """A scratch root NO ``.local-operator`` directory sits above.

    WHY NOT ALWAYS ``$LOCAL_OPERATOR_SCRATCHPAD``: it lives inside the operator's REAL
    ``~/.local-operator``, and skill (``skills/api.default_skill_roots``) and MCP
    discovery walk UP from the cwd collecting every ``<ancestor>/.local-operator`` —
    an isolated ``HOME`` does not stop that walk. Measured on this rig's first run:
    B's arrival pinned the operator's real ``minerva-support-workspace`` skill into the
    moved session's ``attachment.json``. So the scratchpad is used only when it is
    clean of such ancestors; otherwise the system temp dir (what AGENTS.md's own
    isolation examples use), and the choice is printed.
    """
    stamp = f"tree-move-rig-{time.strftime('%H%M%S')}-{secrets.token_hex(3)}"
    candidates = [os.environ.get("LOCAL_OPERATOR_SCRATCHPAD", ""), tempfile.gettempdir()]
    for base in filter(None, candidates):
        resolved = Path(base).resolve()
        leaks = [p for p in (resolved, *resolved.parents) if (p / ".local-operator").exists()]
        if not leaks:
            return resolved / stamp
        print(f"rig root: skipping {resolved} (config ancestor {leaks[0] / '.local-operator'})")
    raise RigError("no scratch root free of .local-operator ancestors")


ROLE = "rigrole"
TEAM = "rigteam"


def role_profile(dev: Device, instructions: str, *, create: bool) -> None:
    """Create or edit a role the way the desktop Agents editor does (its HTTP route)."""
    with desktop_server(dev) as (port, token):
        if create:
            body = {
                "request_id": str(uuid4()),
                "name": ROLE,
                "kind": "role",
                "description": "tree-move rig role",
                "instructions": instructions,
            }
            status, reply = http(port, token, "/v1/desktop/profiles", body)
        else:
            body = {"request_id": str(uuid4()), "instructions": instructions}
            status, reply = http(port, token, f"/v1/desktop/profiles/{ROLE}", body, "PATCH")
    require(status == 200, f"role {'create' if create else 'edit'}: HTTP {status} {reply}")


def stop_all_sessions(dev: Device) -> int:
    """``lop stop`` every live session on the device, idle ones too, and prove it.

    The relay stays up. An idle runtime still holds its loaded definitions in memory, so
    leaving one would let the role case pass without re-reading anything from disk.
    """

    def live() -> list[dict[str, Any]]:
        rows = json.loads(dev.lop("sessions", "--json", ok=False).stdout or "[]")
        rows = rows.get("sessions", []) if isinstance(rows, dict) else rows
        return [r for r in rows if r.get("pid") and r.get("state") != "stale"]

    rows = live()
    for row in rows:
        dev.lop("stop", str(row["session_id"]), "--json", ok=False)
    until(f"{dev.name} has no live session process", lambda: not live())
    return len(rows)


def role_tree(a: Device, tag: str) -> dict[str, Any]:
    """A team-bound parent with two settled role-bound children, seeded on A."""
    parent = exec_session(a, f"[{tag}] parent with a team", "--team", TEAM)
    kids = {k: exec_session(a, f"[{tag}] {k} child", "--profile", ROLE) for k in ("one", "two")}
    children = [
        {
            "key": k,
            "label": f"role-{k}",
            "role": ROLE,
            "outcome": "completed",
            "big_mb": 0,
            "launched_by": parent,
            "parent_job": None,
            "id": sid,
            "job_id": f"job-{tag}-{k}",
        }
        for k, sid in kids.items()
    ]
    a.py(
        SEED,
        json.dumps({"parent": parent, "children": children}),
        extra_env={"PYTHONPATH": str(REPO)},
    )
    return {
        "parent": parent,
        "children": {c["key"]: c for c in children},
        "members": [parent, *kids.values()],
    }


def scenario_role(a: Device, b: Device, args: argparse.Namespace) -> None:
    """KNOWN-DEPENDENCY: a role edited + synced after the move; resume a child on B.

    Children carry a REAL role binding (created by ``lop exec --profile rigrole``)
    under a parent bound to a real team (``lop exec --team rigteam``). The parent
    version of this bug is fixed separately (move_team.py / session.py), so this
    case reports its real result on its own line and never sets the exit code.

    A CONTROL tree is moved and resumed the same way BEFORE the edit, so a failure
    can be pinned on the edit rather than on moving a team-bound tree at all.
    """
    role_profile(a, "You are the rig role. Version one.", create=True)
    a.lop("teams", "create", TEAM, "--manager", "manager", "--member", ROLE)
    a.lop("network", "definitions", "push", "--peer", b.device_id, "--json")
    control, tree = role_tree(a, "rc"), role_tree(a, "rl")
    for name, moved in (("control", control), ("edited", tree)):
        receipt = move(a, b, moved["parent"], "--yes", "--no-engage-on-arrival")
        summarize(f"receipt (team/role tree, {name})", receipt)
        require(receipt.get("ok"), f"MOVE FAILED: {receipt.get('code')}: {receipt.get('message')}")
    print(f"  stopped session processes: A={stop_all_sessions(a)} B={stop_all_sessions(b)}")
    try:
        print("  CONTROL (no role edit):")
        hub_resume_on(b, control, "one")
        print("  CONTROL: PASS")
    except RigError as err:
        print(f"  CONTROL: FAIL {err}")
    role_profile(a, "You are the rig role. Version TWO, edited after the move.", create=False)
    a.lop("network", "definitions", "push", "--peer", b.device_id, "--json")
    print(f"  stopped session processes: A={stop_all_sessions(a)} B={stop_all_sessions(b)}")
    hub_b = hub_on(b, tree, "one")
    print(f"  hub peek on B after role edit: {hub_b['peek']}")
    require(not hub_b["peek"]["error"], f"peek failed: {hub_b['peek']['error']}")
    hub_resume_on(b, tree, "one")


#: Cases whose result is reported but never sets the exit code (manager brief).
KNOWN_DEPENDENCY = {"role"}


SCENARIOS = {
    "move": scenario_move,
    "large": scenario_large,
    "fault": scenario_fault,
    "running": scenario_running,
    "old": scenario_old,
    "role": scenario_role,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--only", default=",".join(SCENARIOS))
    parser.add_argument("--big-mb", type=int, default=50)
    parser.add_argument("--keep-scratch", action="store_true")
    args = parser.parse_args()
    chosen = [s.strip() for s in args.only.split(",") if s.strip()]
    require(all(s in SCENARIOS for s in chosen), f"unknown scenario in {chosen}")
    scratch = rig_root()
    owner = secrets.token_hex(16)
    print(f"rig scratch={scratch} lop={LOP}")
    results: list[tuple[str, str, str]] = []
    devices: list[Device] = []
    try:
        banner("setup: two isolated devices, real pairing")
        a, b = Device(scratch, "A", owner), Device(scratch, "B", owner)
        devices = [a, b]
        check = a.run(str(PYTHON), "-c", "import local_operator;print(local_operator.__file__)")
        require(check.stdout.strip().startswith(str(REPO)), f"wrong product: {check.stdout}")
        pair(a, b)
        results.append(("setup", "PASS", ""))
        for name in chosen:
            banner(f"scenario: {name}")
            try:
                SCENARIOS[name](a, b, args)
                verdict = "PASS"
                why = ""
            except RigError as err:
                print(f"  FAIL: {err}")
                verdict, why = "FAIL", str(err).splitlines()[0][:420]
            if name in KNOWN_DEPENDENCY:
                verdict = f"KNOWN-DEPENDENCY: {verdict}"
            results.append((name, verdict, why))
    except RigError as err:
        print(f"SETUP FAIL: {err}")
        results.append(("setup", "FAIL", str(err).splitlines()[0][:420]))
    finally:
        for dev in devices:
            dev.stop_relay()
        reap_owned(owner)  # anything a resume or join spawned, by owner stamp
        if not args.keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    banner("summary")
    for name, verdict, why in results:
        print(f"  {name:<8} {verdict:<4} {why}")
    failed = [r for r in results if r[1] != "PASS" and r[0] not in KNOWN_DEPENDENCY]
    print("RESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
